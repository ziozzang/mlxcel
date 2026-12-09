// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Simple, non-invasive L2 NVMe/disk prompt-cache offload tier.
//!
//! Designed as a clean drop-in backing tier behind `PromptCacheStore` without
//! disturbing upstream L1 RAM storage, radix trie, or scheduler internals:
//!
//! - **Opt-in via environment variables** (zero overhead when unset):
//!   - `MLXCEL_DISK_CACHE_DIR`: directory for `.mcxsnap` / `.mcxdense` files
//!   - `MLXCEL_DISK_CACHE_MAX_BYTES`: byte budget (default `16G`, accepts `K`/`M`/`G`/`T`)
//!   - `MLXCEL_DISK_CACHE_MODE`: `writethrough` (default: async background spill
//!     on insert + eviction so restarts also stay warm) or `evict` (spill on L1 eviction only)
//! - **Supports both**:
//!   - Hybrid / SSM / model-owned `ModelSnapshotEntry` (`MCXS0001`: Qwen4, Qwen3.5,
//!     Gemma3/4, DeepSeek-V4, Mamba, RWKV, etc.)
//!   - Dense FP16/BF16 `DetachedCacheSet` (`MCXD0001`: Llama, Qwen2/3, Mistral, Phi, etc.)
//! - **Raw contiguous binary tensor payload** (no JSON array/base64 bloat),
//!   atomic temp-file rename, bounded non-blocking background writer, startup
//!   header-only index recovery, and LRU disk-budget eviction.
//! - Structured around a minimal `L2BlobStore` trait so a future multi-node
//!   grid / peer-pull / Redis / S3 cache fabric can plug into the exact same
//!   controller without changing `PromptCacheStore`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use mlxcel_core::cache::{
    DetachedCacheSet, DetachedKVCache, KVCache, KVCacheMode, SequenceId, SequenceStateBackend,
};
use mlxcel_core::generate::ModelStateSnapshot;
use serde::{Deserialize, Serialize};

use crate::server::prompt_cache::entry::{
    CacheEntry, DetachedKvSet, ModelSnapshotEntry, SnapshotOrigin,
};
use crate::server::prompt_cache::key::{PromptCacheKey, PromptCacheKeyDigest};
use crate::server::prompt_cache::BucketKey;

const SNAPSHOT_MAGIC: &[u8; 8] = b"MCXS0001";
const DENSE_MAGIC: &[u8; 8] = b"MCXD0001";
const DEFAULT_MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB
const WRITER_QUEUE_BOUND: usize = 64;

/// When L2 spills occur relative to L1 RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiskCacheMode {
    /// Persist asynchronously on L1 insert AND on L1 eviction (survives restarts).
    WriteThrough,
    /// Persist only when evicted from L1 RAM under memory pressure.
    EvictOnly,
}

/// Bucket identity persisted inside each L2 cache file header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskBucketMeta {
    pub model_id: String,
    pub lora_id: Option<String>,
    pub template_sig: String,
    pub mm_digest_hex: String,
    pub rope_regime: Option<u8>,
    pub session_key: Option<String>,
}

impl DiskBucketMeta {
    pub fn from_bucket(bucket: &BucketKey) -> Self {
        Self {
            model_id: bucket.model_id.clone(),
            lora_id: bucket.lora_id.clone(),
            template_sig: bucket.template_sig.clone(),
            mm_digest_hex: bucket.mm_digest.to_hex(),
            rope_regime: bucket.rope_regime,
            session_key: bucket.session_key.clone(),
        }
    }

    fn matches_sessionless(&self, key: &PromptCacheKey<'_>) -> bool {
        self.model_id == key.model_id
            && self.lora_id.as_deref() == key.lora_id
            && self.template_sig == key.template_sig
            && self.rope_regime == key.rope_regime
            && self.mm_digest_hex == key.mm_digest.to_hex()
    }

    fn matches_session(&self, session_key: Option<&str>) -> bool {
        match (self.session_key.as_deref(), session_key) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DiskSnapshotOrigin {
    Completion,
    Boundary,
    SystemRoot,
    Checkpoint,
}

impl From<SnapshotOrigin> for DiskSnapshotOrigin {
    fn from(o: SnapshotOrigin) -> Self {
        match o {
            SnapshotOrigin::Completion => Self::Completion,
            SnapshotOrigin::Boundary => Self::Boundary,
            SnapshotOrigin::SystemRoot => Self::SystemRoot,
            SnapshotOrigin::Checkpoint => Self::Checkpoint,
        }
    }
}

impl From<DiskSnapshotOrigin> for SnapshotOrigin {
    fn from(o: DiskSnapshotOrigin) -> Self {
        match o {
            DiskSnapshotOrigin::Completion => Self::Completion,
            DiskSnapshotOrigin::Boundary => Self::Boundary,
            DiskSnapshotOrigin::SystemRoot => Self::SystemRoot,
            DiskSnapshotOrigin::Checkpoint => Self::Checkpoint,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorDesc {
    name: String,
    shape: Vec<i32>,
    dtype: i32,
    byte_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnapshotFileHeader {
    digest_hex: String,
    bucket: DiskBucketMeta,
    origin: DiskSnapshotOrigin,
    family: String,
    token_len: usize,
    tokens: Vec<i32>,
    tensors: Vec<TensorDesc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DenseLayerDesc {
    offset: i32,
    has_kv: bool,
    k_shape: Vec<i32>,
    k_dtype: i32,
    k_bytes: usize,
    v_shape: Vec<i32>,
    v_dtype: i32,
    v_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DenseFileHeader {
    digest_hex: String,
    bucket: DiskBucketMeta,
    prompt_len: usize,
    current_offset: i32,
    tokens: Vec<i32>,
    layers: Vec<DenseLayerDesc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiskEntryKind {
    Snapshot,
    Dense,
}

#[derive(Debug, Clone)]
struct DiskIndexEntry {
    kind: DiskEntryKind,
    bucket: DiskBucketMeta,
    tokens: Vec<i32>,
    file_name: String,
    file_bytes: u64,
    last_used_unix_ms: u64,
}

/// Minimal L2 blob storage abstraction so a future multi-node grid / peer-pull
/// backend can replace or wrap [`LocalDiskBlobStore`] without changing callers.
pub trait L2BlobStore: Send + Sync {
    fn write_blob(&self, file_name: &str, bytes: &[u8]) -> Result<u64>;
    fn read_blob(&self, file_name: &str) -> Result<Vec<u8>>;
    fn delete_blob(&self, file_name: &str) -> Result<()>;
    fn blob_path(&self, file_name: &str) -> PathBuf;
    fn list_files(&self) -> Result<Vec<(String, u64, u64)>>;
}

struct LocalDiskBlobStore {
    root: PathBuf,
}

impl LocalDiskBlobStore {
    fn new(root: PathBuf) -> Result<Self> {
        fs::create_dir_all(&root)
            .with_context(|| format!("failed to create disk cache dir {}", root.display()))?;
        Ok(Self { root })
    }
}

impl L2BlobStore for LocalDiskBlobStore {
    fn write_blob(&self, file_name: &str, bytes: &[u8]) -> Result<u64> {
        let final_path = self.root.join(file_name);
        let tmp_path = self.root.join(format!("{file_name}.tmp"));
        {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            writer.write_all(bytes)?;
            writer.flush()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        Ok(bytes.len() as u64)
    }

    fn read_blob(&self, file_name: &str) -> Result<Vec<u8>> {
        let path = self.root.join(file_name);
        fs::read(&path).with_context(|| format!("failed to read disk cache {}", path.display()))
    }

    fn delete_blob(&self, file_name: &str) -> Result<()> {
        let path = self.root.join(file_name);
        if path.exists() {
            fs::remove_file(&path)?;
        }
        Ok(())
    }

    fn blob_path(&self, file_name: &str) -> PathBuf {
        self.root.join(file_name)
    }

    fn list_files(&self) -> Result<Vec<(String, u64, u64)>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !(name.ends_with(".mcxsnap") || name.ends_with(".mcxdense")) {
                continue;
            }
            let meta = entry.metadata()?;
            let mtime_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            out.push((name.to_string(), meta.len(), mtime_ms));
        }
        Ok(out)
    }
}

struct SpillJob {
    kind: DiskEntryKind,
    digest_hex: String,
    bucket: DiskBucketMeta,
    tokens: Vec<i32>,
    file_name: String,
    payload: Vec<u8>,
}

#[derive(Default)]
struct IndexState {
    entries: HashMap<String, DiskIndexEntry>,
    used_bytes: u64,
}

#[derive(Default)]
struct DiskMetrics {
    spills_queued: AtomicU64,
    spills_dropped: AtomicU64,
    spills_written: AtomicU64,
    disk_hits: AtomicU64,
    disk_misses: AtomicU64,
    disk_evictions: AtomicU64,
    bytes_written: AtomicU64,
    bytes_read: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiskCacheStats {
    pub enabled: bool,
    pub dir: Option<String>,
    pub mode: DiskCacheMode,
    pub max_bytes: u64,
    pub used_bytes: u64,
    pub entry_count: usize,
    pub snapshot_count: usize,
    pub dense_count: usize,
    pub spills_queued: u64,
    pub spills_dropped: u64,
    pub spills_written: u64,
    pub disk_hits: u64,
    pub disk_misses: u64,
    pub disk_evictions: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
}

/// Process-wide L2 disk prompt-cache controller.
pub struct DiskCacheController {
    dir: PathBuf,
    mode: DiskCacheMode,
    max_bytes: u64,
    store: Arc<dyn L2BlobStore>,
    index: Arc<RwLock<IndexState>>,
    metrics: Arc<DiskMetrics>,
    writer_tx: SyncSender<SpillJob>,
}

static GLOBAL_DISK_CACHE: OnceLock<Option<Arc<DiskCacheController>>> = OnceLock::new();

/// Access the process-wide L2 disk cache if `MLXCEL_DISK_CACHE_DIR` is set.
/// Returns `None` with zero overhead when disabled.
pub fn global_disk_cache() -> Option<&'static Arc<DiskCacheController>> {
    GLOBAL_DISK_CACHE
        .get_or_init(|| {
            let dir_str = std::env::var("MLXCEL_DISK_CACHE_DIR").ok()?;
            let dir_trimmed = dir_str.trim();
            if dir_trimmed.is_empty() {
                return None;
            }
            let max_bytes = std::env::var("MLXCEL_DISK_CACHE_MAX_BYTES")
                .ok()
                .and_then(|s| parse_byte_size(&s))
                .unwrap_or(DEFAULT_MAX_BYTES);
            let mode = match std::env::var("MLXCEL_DISK_CACHE_MODE")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("evict") | Some("evict_only") => DiskCacheMode::EvictOnly,
                _ => DiskCacheMode::WriteThrough,
            };
            match DiskCacheController::new(PathBuf::from(dir_trimmed), max_bytes, mode) {
                Ok(ctrl) => {
                    let st = ctrl.stats();
                    tracing::info!(
                        dir = %ctrl.dir.display(),
                        mode = ?ctrl.mode,
                        max_bytes = ctrl.max_bytes,
                        recovered_entries = st.entry_count,
                        recovered_bytes = st.used_bytes,
                        "initialized L2 disk prompt cache"
                    );
                    Some(Arc::new(ctrl))
                }
                Err(err) => {
                    tracing::warn!(
                        dir = %dir_trimmed,
                        "failed to initialize L2 disk prompt cache; continuing RAM-only: {err}"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Snapshot L2 disk cache statistics (safe to call even when disabled).
pub fn global_disk_cache_stats() -> DiskCacheStats {
    match global_disk_cache() {
        Some(ctrl) => ctrl.stats(),
        None => DiskCacheStats {
            enabled: false,
            dir: None,
            mode: DiskCacheMode::WriteThrough,
            max_bytes: 0,
            used_bytes: 0,
            entry_count: 0,
            snapshot_count: 0,
            dense_count: 0,
            spills_queued: 0,
            spills_dropped: 0,
            spills_written: 0,
            disk_hits: 0,
            disk_misses: 0,
            disk_evictions: 0,
            bytes_written: 0,
            bytes_read: 0,
        },
    }
}

impl DiskCacheController {
    pub fn new(dir: PathBuf, max_bytes: u64, mode: DiskCacheMode) -> Result<Self> {
        let store: Arc<dyn L2BlobStore> = Arc::new(LocalDiskBlobStore::new(dir.clone())?);
        let index = Arc::new(RwLock::new(IndexState::default()));
        let metrics = Arc::new(DiskMetrics::default());

        // Recover warm index from existing disk files (header-only scan).
        recover_index(store.as_ref(), &index);

        let (tx, rx) = mpsc::sync_channel::<SpillJob>(WRITER_QUEUE_BOUND);
        let bg_store = Arc::clone(&store);
        let bg_index = Arc::clone(&index);
        let bg_metrics = Arc::clone(&metrics);
        let bg_max_bytes = max_bytes;

        std::thread::Builder::new()
            .name("mlxcel-l2-disk-writer".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    if job.payload.len() as u64 > bg_max_bytes {
                        continue;
                    }
                    match bg_store.write_blob(&job.file_name, &job.payload) {
                        Ok(written) => {
                            bg_metrics.spills_written.fetch_add(1, Ordering::Relaxed);
                            bg_metrics
                                .bytes_written
                                .fetch_add(written, Ordering::Relaxed);
                            let now_ms = unix_now_ms();
                            let key = index_key(job.kind, &job.digest_hex);
                            if let Ok(mut guard) = bg_index.write() {
                                if let Some(prev) = guard.entries.remove(&key) {
                                    guard.used_bytes =
                                        guard.used_bytes.saturating_sub(prev.file_bytes);
                                }
                                guard.used_bytes = guard.used_bytes.saturating_add(written);
                                guard.entries.insert(
                                    key,
                                    DiskIndexEntry {
                                        kind: job.kind,
                                        bucket: job.bucket,
                                        tokens: job.tokens,
                                        file_name: job.file_name,
                                        file_bytes: written,
                                        last_used_unix_ms: now_ms,
                                    },
                                );
                                enforce_disk_budget(
                                    &mut guard,
                                    bg_store.as_ref(),
                                    bg_max_bytes,
                                    &bg_metrics,
                                );
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                file = %job.file_name,
                                "L2 disk cache spill write failed: {err}"
                            );
                        }
                    }
                }
            })
            .context("failed to spawn L2 disk cache writer thread")?;

        Ok(Self {
            dir,
            mode,
            max_bytes,
            store,
            index,
            metrics,
            writer_tx: tx,
        })
    }

    pub fn mode(&self) -> DiskCacheMode {
        self.mode
    }

    pub fn contains_snapshot(&self, digest: PromptCacheKeyDigest) -> bool {
        let key = index_key(DiskEntryKind::Snapshot, &digest.to_hex());
        self.index
            .read()
            .map(|g| g.entries.contains_key(&key))
            .unwrap_or(false)
    }

    pub fn contains_dense(&self, digest: PromptCacheKeyDigest) -> bool {
        let key = index_key(DiskEntryKind::Dense, &digest.to_hex());
        self.index
            .read()
            .map(|g| g.entries.contains_key(&key))
            .unwrap_or(false)
    }

    /// Extract raw tensor bytes from `entry` and enqueue a non-blocking L2 disk write.
    pub fn spill_snapshot(
        &self,
        digest: PromptCacheKeyDigest,
        bucket: &BucketKey,
        entry: &ModelSnapshotEntry,
    ) {
        if entry.size_bytes == 0 || entry.size_bytes as u64 > self.max_bytes {
            return;
        }
        if self.contains_snapshot(digest) {
            return;
        }
        let digest_hex = digest.to_hex();
        let disk_bucket = DiskBucketMeta::from_bucket(bucket);
        let payload = entry.with_snapshot(|snap| {
            encode_snapshot_blob(
                &digest_hex,
                &disk_bucket,
                entry.origin,
                &entry.tokens,
                snap,
            )
        });
        let Ok(payload) = payload else {
            return;
        };
        let job = SpillJob {
            kind: DiskEntryKind::Snapshot,
            file_name: format!("{digest_hex}.mcxsnap"),
            digest_hex,
            bucket: disk_bucket,
            tokens: entry.tokens.clone(),
            payload,
        };
        match self.writer_tx.try_send(job) {
            Ok(()) => {
                self.metrics.spills_queued.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.metrics.spills_dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Extract raw tensor bytes from a Dense FP16 `CacheEntry` and enqueue an L2 write.
    pub fn spill_dense(
        &self,
        digest: PromptCacheKeyDigest,
        bucket: &BucketKey,
        entry: &CacheEntry,
    ) {
        if entry.size_bytes == 0 || entry.size_bytes as u64 > self.max_bytes {
            return;
        }
        if self.contains_dense(digest) {
            return;
        }
        let digest_hex = digest.to_hex();
        let disk_bucket = DiskBucketMeta::from_bucket(bucket);
        let encoded = entry.with_detached(|detached| match detached {
            DetachedKvSet::Dense(dense) => {
                encode_dense_blob(&digest_hex, &disk_bucket, &entry.tokens, dense).ok()
            }
            DetachedKvSet::Paged(_) => None,
        });
        let Some(Some(payload)) = encoded else {
            return;
        };
        let job = SpillJob {
            kind: DiskEntryKind::Dense,
            file_name: format!("{digest_hex}.mcxdense"),
            digest_hex,
            bucket: disk_bucket,
            tokens: entry.tokens.clone(),
            payload,
        };
        match self.writer_tx.try_send(job) {
            Ok(()) => {
                self.metrics.spills_queued.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.metrics.spills_dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Look up the longest exact-prefix `ModelSnapshotEntry` on L2 disk matching
    /// `key` and `tokens`, load raw bytes into MLX arrays, and return `(entry, matched_len)`.
    pub fn load_matching_snapshot(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
        min_len: usize,
    ) -> Option<(ModelSnapshotEntry, usize)> {
        let candidate = {
            let guard = self.index.read().ok()?;
            let mut best: Option<(String, String, usize, u64)> = None;
            for (idx_key, meta) in &guard.entries {
                if meta.kind != DiskEntryKind::Snapshot {
                    continue;
                }
                if !meta.bucket.matches_sessionless(key)
                    || !meta.bucket.matches_session(key.session_key)
                {
                    continue;
                }
                let len = meta.tokens.len();
                if len < min_len || len > tokens.len() || meta.tokens.as_slice() != &tokens[..len] {
                    continue;
                }
                let replace = match &best {
                    None => true,
                    Some((_, _, best_len, best_ts)) => {
                        len > *best_len || (len == *best_len && meta.last_used_unix_ms > *best_ts)
                    }
                };
                if replace {
                    best = Some((
                        idx_key.clone(),
                        meta.file_name.clone(),
                        len,
                        meta.last_used_unix_ms,
                    ));
                }
            }
            best
        };

        let Some((idx_key, file_name, matched_len, _)) = candidate else {
            self.metrics.disk_misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        let raw = match self.store.read_blob(&file_name) {
            Ok(b) => b,
            Err(err) => {
                tracing::warn!(file = %file_name, "L2 disk snapshot read failed: {err}");
                self.remove_stale_index_entry(&idx_key);
                self.metrics.disk_misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        self.metrics
            .bytes_read
            .fetch_add(raw.len() as u64, Ordering::Relaxed);

        match decode_snapshot_blob(&raw) {
            Ok(entry) => {
                if let Ok(mut guard) = self.index.write()
                    && let Some(meta) = guard.entries.get_mut(&idx_key)
                {
                    meta.last_used_unix_ms = unix_now_ms();
                }
                self.metrics.disk_hits.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    file = %file_name,
                    matched_tokens = matched_len,
                    bytes = raw.len(),
                    "L2 disk cache HIT (snapshot promoted to L1)"
                );
                Some((entry, matched_len))
            }
            Err(err) => {
                tracing::warn!(file = %file_name, "L2 disk snapshot decode failed: {err}");
                let _ = self.store.delete_blob(&file_name);
                self.remove_stale_index_entry(&idx_key);
                self.metrics.disk_misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Look up the longest exact-prefix Dense KV `CacheEntry` on L2 disk.
    pub fn load_matching_dense(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
        min_len: usize,
    ) -> Option<(CacheEntry, usize)> {
        let candidate = {
            let guard = self.index.read().ok()?;
            let mut best: Option<(String, String, usize, bool, u64)> = None;
            for (idx_key, meta) in &guard.entries {
                if meta.kind != DiskEntryKind::Dense {
                    continue;
                }
                if !meta.bucket.matches_sessionless(key) {
                    continue;
                }
                let len = meta.tokens.len();
                if len < min_len || len > tokens.len() || meta.tokens.as_slice() != &tokens[..len] {
                    continue;
                }
                let same_sess = meta.bucket.matches_session(key.session_key);
                let replace = match &best {
                    None => true,
                    Some((_, _, best_len, best_same, best_ts)) => {
                        len > *best_len
                            || (len == *best_len && same_sess && !*best_same)
                            || (len == *best_len
                                && same_sess == *best_same
                                && meta.last_used_unix_ms > *best_ts)
                    }
                };
                if replace {
                    best = Some((
                        idx_key.clone(),
                        meta.file_name.clone(),
                        len,
                        same_sess,
                        meta.last_used_unix_ms,
                    ));
                }
            }
            best
        };

        let Some((idx_key, file_name, matched_len, _, _)) = candidate else {
            self.metrics.disk_misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        let raw = match self.store.read_blob(&file_name) {
            Ok(b) => b,
            Err(err) => {
                tracing::warn!(file = %file_name, "L2 disk dense KV read failed: {err}");
                self.remove_stale_index_entry(&idx_key);
                self.metrics.disk_misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        self.metrics
            .bytes_read
            .fetch_add(raw.len() as u64, Ordering::Relaxed);

        match decode_dense_blob(&raw) {
            Ok(entry) => {
                if let Ok(mut guard) = self.index.write()
                    && let Some(meta) = guard.entries.get_mut(&idx_key)
                {
                    meta.last_used_unix_ms = unix_now_ms();
                }
                self.metrics.disk_hits.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    file = %file_name,
                    matched_tokens = matched_len,
                    bytes = raw.len(),
                    "L2 disk cache HIT (dense KV restored)"
                );
                Some((entry, matched_len))
            }
            Err(err) => {
                tracing::warn!(file = %file_name, "L2 disk dense KV decode failed: {err}");
                let _ = self.store.delete_blob(&file_name);
                self.remove_stale_index_entry(&idx_key);
                self.metrics.disk_misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Clear all L2 disk cache entries and files live.
    pub fn clear(&self) -> Result<usize> {
        let files: Vec<String> = {
            let mut guard = self
                .index
                .write()
                .map_err(|_| anyhow::anyhow!("disk cache index poisoned"))?;
            let list = guard
                .entries
                .values()
                .map(|e| e.file_name.clone())
                .collect();
            guard.entries.clear();
            guard.used_bytes = 0;
            list
        };
        let count = files.len();
        for f in files {
            let _ = self.store.delete_blob(&f);
        }
        Ok(count)
    }

    pub fn stats(&self) -> DiskCacheStats {
        let (used_bytes, entry_count, snapshot_count, dense_count) = self
            .index
            .read()
            .map(|g| {
                let snap = g
                    .entries
                    .values()
                    .filter(|e| e.kind == DiskEntryKind::Snapshot)
                    .count();
                let dense = g.entries.len().saturating_sub(snap);
                (g.used_bytes, g.entries.len(), snap, dense)
            })
            .unwrap_or((0, 0, 0, 0));

        DiskCacheStats {
            enabled: true,
            dir: Some(self.dir.to_string_lossy().to_string()),
            mode: self.mode,
            max_bytes: self.max_bytes,
            used_bytes,
            entry_count,
            snapshot_count,
            dense_count,
            spills_queued: self.metrics.spills_queued.load(Ordering::Relaxed),
            spills_dropped: self.metrics.spills_dropped.load(Ordering::Relaxed),
            spills_written: self.metrics.spills_written.load(Ordering::Relaxed),
            disk_hits: self.metrics.disk_hits.load(Ordering::Relaxed),
            disk_misses: self.metrics.disk_misses.load(Ordering::Relaxed),
            disk_evictions: self.metrics.disk_evictions.load(Ordering::Relaxed),
            bytes_written: self.metrics.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.metrics.bytes_read.load(Ordering::Relaxed),
        }
    }

    fn remove_stale_index_entry(&self, idx_key: &str) {
        if let Ok(mut guard) = self.index.write()
            && let Some(prev) = guard.entries.remove(idx_key)
        {
            guard.used_bytes = guard.used_bytes.saturating_sub(prev.file_bytes);
        }
    }
}

fn index_key(kind: DiskEntryKind, digest_hex: &str) -> String {
    match kind {
        DiskEntryKind::Snapshot => format!("s:{digest_hex}"),
        DiskEntryKind::Dense => format!("d:{digest_hex}"),
    }
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn enforce_disk_budget(
    state: &mut IndexState,
    store: &dyn L2BlobStore,
    max_bytes: u64,
    metrics: &DiskMetrics,
) {
    while state.used_bytes > max_bytes {
        let oldest = state
            .entries
            .iter()
            .min_by_key(|(k, v)| (v.last_used_unix_ms, k.as_str()))
            .map(|(k, _)| k.clone());
        let Some(victim_key) = oldest else {
            break;
        };
        if let Some(victim) = state.entries.remove(&victim_key) {
            state.used_bytes = state.used_bytes.saturating_sub(victim.file_bytes);
            let _ = store.delete_blob(&victim.file_name);
            metrics.disk_evictions.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn recover_index(store: &dyn L2BlobStore, index: &RwLock<IndexState>) {
    let Ok(files) = store.list_files() else {
        return;
    };
    let Ok(mut guard) = index.write() else {
        return;
    };
    for (file_name, file_bytes, mtime_ms) in files {
        let path = store.blob_path(&file_name);
        match read_header_only(&path) {
            Ok((kind, digest_hex, bucket, tokens)) => {
                let key = index_key(kind, &digest_hex);
                guard.used_bytes = guard.used_bytes.saturating_add(file_bytes);
                guard.entries.insert(
                    key,
                    DiskIndexEntry {
                        kind,
                        bucket,
                        tokens,
                        file_name,
                        file_bytes,
                        last_used_unix_ms: mtime_ms,
                    },
                );
            }
            Err(err) => {
                tracing::warn!(file = %file_name, "ignoring corrupt L2 cache file: {err}");
            }
        }
    }
}

fn read_header_only(path: &Path) -> Result<(DiskEntryKind, String, DiskBucketMeta, Vec<i32>)> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let header_len = u32::from_le_bytes(len_buf) as usize;
    if header_len > 64 * 1024 * 1024 {
        bail!("header_len too large: {header_len}");
    }
    let mut header_bytes = vec![0u8; header_len];
    reader.read_exact(&mut header_bytes)?;

    if &magic == SNAPSHOT_MAGIC {
        let hdr: SnapshotFileHeader = serde_json::from_slice(&header_bytes)?;
        Ok((DiskEntryKind::Snapshot, hdr.digest_hex, hdr.bucket, hdr.tokens))
    } else if &magic == DENSE_MAGIC {
        let hdr: DenseFileHeader = serde_json::from_slice(&header_bytes)?;
        Ok((DiskEntryKind::Dense, hdr.digest_hex, hdr.bucket, hdr.tokens))
    } else {
        bail!("unrecognized L2 cache magic")
    }
}

fn encode_snapshot_blob(
    digest_hex: &str,
    bucket: &DiskBucketMeta,
    origin: SnapshotOrigin,
    tokens: &[i32],
    snap: &ModelStateSnapshot,
) -> Result<Vec<u8>> {
    let mut descs = Vec::new();
    let mut raw_chunks: Vec<Vec<u8>> = Vec::new();
    let mut total_payload = 0usize;

    for name in snap.tensor_names() {
        let Some(arr) = snap.tensor(name) else {
            continue;
        };
        let shape = mlxcel_core::array_shape(arr);
        let dtype = mlxcel_core::array_dtype(arr);
        let bytes = mlxcel_core::array_to_raw_bytes(arr);
        total_payload = total_payload.saturating_add(bytes.len());
        descs.push(TensorDesc {
            name: name.to_string(),
            shape,
            dtype,
            byte_len: bytes.len(),
        });
        raw_chunks.push(bytes);
    }

    let hdr = SnapshotFileHeader {
        digest_hex: digest_hex.to_string(),
        bucket: bucket.clone(),
        origin: origin.into(),
        family: snap.family().to_string(),
        token_len: snap.token_len(),
        tokens: tokens.to_vec(),
        tensors: descs,
    };
    let hdr_bytes = serde_json::to_vec(&hdr)?;
    let hdr_len = u32::try_from(hdr_bytes.len())?;

    let mut out = Vec::with_capacity(12 + hdr_bytes.len() + total_payload);
    out.extend_from_slice(SNAPSHOT_MAGIC);
    out.extend_from_slice(&hdr_len.to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    for chunk in raw_chunks {
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

fn decode_snapshot_blob(raw: &[u8]) -> Result<ModelSnapshotEntry> {
    if raw.len() < 12 || &raw[..8] != SNAPSHOT_MAGIC {
        bail!("invalid snapshot magic or truncated header");
    }
    let hdr_len = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
    let payload_start = 12usize.checked_add(hdr_len).context("header overflow")?;
    if raw.len() < payload_start {
        bail!("truncated snapshot header");
    }
    let hdr: SnapshotFileHeader = serde_json::from_slice(&raw[12..payload_start])?;
    let mut snap = ModelStateSnapshot::new(hdr.family, hdr.token_len);
    let mut cursor = payload_start;

    for desc in &hdr.tensors {
        let end = cursor
            .checked_add(desc.byte_len)
            .context("tensor byte overflow")?;
        if end > raw.len() {
            bail!("truncated tensor payload for {}", desc.name);
        }
        let arr = mlxcel_core::from_bytes(&raw[cursor..end], &desc.shape, desc.dtype);
        mlxcel_core::eval(&arr);
        snap.push_tensor(&desc.name, &arr);
        cursor = end;
    }

    Ok(ModelSnapshotEntry::new(hdr.tokens, snap).with_origin(hdr.origin.into()))
}

fn encode_dense_blob(
    digest_hex: &str,
    bucket: &DiskBucketMeta,
    tokens: &[i32],
    dense: &DetachedCacheSet,
) -> Result<Vec<u8>> {
    // Only offload standard Fp16/Bf16/Fp32 dense KV caches cleanly without
    // touching mlxcel-core internal sidecars.
    if dense.caches.iter().any(|c| c.mode() != KVCacheMode::Fp16) {
        bail!("dense disk offload currently supports KVCacheMode::Fp16 only");
    }

    let mut layer_descs = Vec::with_capacity(dense.caches.len());
    let mut raw_chunks: Vec<Vec<u8>> = Vec::with_capacity(dense.caches.len() * 2);
    let mut total_payload = 0usize;

    for layer in &dense.caches {
        let offset = layer.seq_len();
        match (layer.keys(), layer.values()) {
            (Some(keys), Some(values)) if offset > 0 => {
                let ks = mlxcel_core::array_shape(keys);
                let vs = mlxcel_core::array_shape(values);
                if ks.len() != 4 || vs.len() != 4 || offset > ks[2] || offset > vs[2] {
                    bail!("unexpected dense KV tensor shape");
                }
                let fk = mlxcel_core::slice(keys, &[0, 0, 0, 0], &[ks[0], ks[1], offset, ks[3]]);
                let fv = mlxcel_core::slice(values, &[0, 0, 0, 0], &[vs[0], vs[1], offset, vs[3]]);
                let k_shape = mlxcel_core::array_shape(&fk);
                let k_dtype = mlxcel_core::array_dtype(&fk);
                let k_bytes = mlxcel_core::array_to_raw_bytes(&fk);
                let v_shape = mlxcel_core::array_shape(&fv);
                let v_dtype = mlxcel_core::array_dtype(&fv);
                let v_bytes = mlxcel_core::array_to_raw_bytes(&fv);
                total_payload = total_payload
                    .saturating_add(k_bytes.len())
                    .saturating_add(v_bytes.len());
                layer_descs.push(DenseLayerDesc {
                    offset,
                    has_kv: true,
                    k_shape,
                    k_dtype,
                    k_bytes: k_bytes.len(),
                    v_shape,
                    v_dtype,
                    v_bytes: v_bytes.len(),
                });
                raw_chunks.push(k_bytes);
                raw_chunks.push(v_bytes);
            }
            _ => {
                layer_descs.push(DenseLayerDesc {
                    offset,
                    has_kv: false,
                    k_shape: Vec::new(),
                    k_dtype: 0,
                    k_bytes: 0,
                    v_shape: Vec::new(),
                    v_dtype: 0,
                    v_bytes: 0,
                });
            }
        }
    }

    let hdr = DenseFileHeader {
        digest_hex: digest_hex.to_string(),
        bucket: bucket.clone(),
        prompt_len: dense.prompt_len,
        current_offset: dense.current_offset,
        tokens: tokens.to_vec(),
        layers: layer_descs,
    };
    let hdr_bytes = serde_json::to_vec(&hdr)?;
    let hdr_len = u32::try_from(hdr_bytes.len())?;

    let mut out = Vec::with_capacity(12 + hdr_bytes.len() + total_payload);
    out.extend_from_slice(DENSE_MAGIC);
    out.extend_from_slice(&hdr_len.to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    for chunk in raw_chunks {
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

fn decode_dense_blob(raw: &[u8]) -> Result<CacheEntry> {
    if raw.len() < 12 || &raw[..8] != DENSE_MAGIC {
        bail!("invalid dense KV magic or truncated header");
    }
    let hdr_len = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
    let payload_start = 12usize.checked_add(hdr_len).context("header overflow")?;
    if raw.len() < payload_start {
        bail!("truncated dense KV header");
    }
    let hdr: DenseFileHeader = serde_json::from_slice(&raw[12..payload_start])?;
    let mut caches: Vec<DetachedKVCache> = Vec::with_capacity(hdr.layers.len());
    let mut cursor = payload_start;

    for layer in &hdr.layers {
        let mut kv = KVCache::new();
        if layer.has_kv {
            let k_end = cursor.checked_add(layer.k_bytes).context("k overflow")?;
            let v_end = k_end.checked_add(layer.v_bytes).context("v overflow")?;
            if v_end > raw.len() {
                bail!("truncated dense KV layer payload");
            }
            let k = mlxcel_core::from_bytes(&raw[cursor..k_end], &layer.k_shape, layer.k_dtype);
            let v = mlxcel_core::from_bytes(&raw[k_end..v_end], &layer.v_shape, layer.v_dtype);
            mlxcel_core::eval(&k);
            mlxcel_core::eval(&v);
            kv.keys = Some(k);
            kv.values = Some(v);
            kv.offset = layer.offset;
            cursor = v_end;
        }
        caches.push(kv.clone_handle());
    }

    let now = Instant::now();
    let detached = DetachedCacheSet {
        caches,
        backend: SequenceStateBackend::DenseKvCache,
        prompt_len: hdr.prompt_len,
        current_offset: hdr.current_offset,
        created_at: now,
        detached_at: now,
        origin_seq_id: SequenceId::from_raw(0),
    };
    Ok(CacheEntry::new(hdr.tokens, DetachedKvSet::Dense(detached)))
}

/// Parse human-readable byte sizes (`16G`, `512M`, `1024K`, or plain bytes).
pub fn parse_byte_size(raw: &str) -> Option<u64> {
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return None;
    }
    let (num_part, mult) = if let Some(n) = s.strip_suffix("TB").or_else(|| s.strip_suffix('T')) {
        (n, 1024u64.pow(4))
    } else if let Some(n) = s.strip_suffix("GB").or_else(|| s.strip_suffix('G')) {
        (n, 1024u64.pow(3))
    } else if let Some(n) = s.strip_suffix("MB").or_else(|| s.strip_suffix('M')) {
        (n, 1024u64.pow(2))
    } else if let Some(n) = s.strip_suffix("KB").or_else(|| s.strip_suffix('K')) {
        (n, 1024u64)
    } else {
        (s.as_str(), 1u64)
    };
    num_part.trim().parse::<u64>().ok()?.checked_mul(mult)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_byte_size_handles_units() {
        assert_eq!(parse_byte_size("1024"), Some(1024));
        assert_eq!(parse_byte_size("64K"), Some(64 * 1024));
        assert_eq!(parse_byte_size("512MB"), Some(512 * 1024 * 1024));
        assert_eq!(parse_byte_size("16G"), Some(16 * 1024 * 1024 * 1024));
    }
}
