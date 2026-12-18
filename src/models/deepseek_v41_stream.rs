// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Zero-copy Metal SSD expert streaming for DeepSeek-V4.1 (`deepseek_v41`).
//!
//! Combines `omlx`'s V4.1 MoE offload design (zero-conversion support for both
//! official per-expert `layers.L.ffn.experts.E.w{1,3,2}.{weight,scale}` MXFP4/8
//! shards and converted stacked `switch_mlp` shards, decayed-frequency eviction
//! with `EVICTION_HALF_LIFE = 64`, and resident-first prefill expert grouping)
//! with `mlxcel`'s 16 KiB page-aligned zero-copy Metal arena (`from_bytes_nocopy`
//! + multi-threaded `F_NOCACHE` positional `pread`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::Instant;

use mlxcel_core::host_memory::{AvailabilityGate, HostMemoryStatus, host_memory_status};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

use crate::models::deepseek_v4::moe::LimitedSwitchGlu;
use crate::models::qwen4_exp::stream::{EXPERT_ARENA_ENV, EXPERT_STREAM_ENV, StreamRequest, should_stream};
use crate::models::switch_layers::prepare_gather_indices;

use super::moe::expert_activation;

/// Optional fraction `(0.0, 1.0]` of `n_routed_experts` kept resident per layer
/// (matches `omlx`'s `moe_expert_offload_resident_fraction`).
pub const MOE_RESIDENT_FRACTION_ENV: &str = "MLXCEL_MOE_RESIDENT_FRACTION";

/// Slot rounding granularity per layer.
const SLOT_GRANULARITY: usize = 4;
/// Minimum resident slots per layer on real checkpoints.
const MIN_SLOTS: usize = 32;
/// Extra headroom reserved for KV caches, activations, and transient buffers
/// on top of `HostMemoryStatus::usable_bytes()`'s 15% macOS system reserve.
/// DeepSeek-V4.1's CSA2 + SWA (`window = 128`) KV cache uses ~890 B/token.
const ARENA_HEADROOM_BYTES: u64 = 3 << 30;
/// Exponential half-life (in layer residency updates) for decayed-frequency
/// eviction, ported from `omlx/patches/deepseek_v41/moe_offload.py`.
const EVICTION_HALF_LIFE: f64 = 64.0;
/// Concurrent positional reader threads filling missed expert slots.
const READ_THREADS: usize = 16;
const MAX_LAYERS: usize = 1024;
const NONE: u32 = u32::MAX;

/// Canonical projection names expected by `V41Moe` / `SwitchLinear`.
const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// One streamed tensor field of a layer (`gate_proj.weight`, `gate_proj.scales`, ...).
#[derive(Debug, Clone)]
pub(crate) struct V41ExpertPlane {
    /// Canonical suffix under `switch_mlp.` (e.g. `"gate_proj.weight"`).
    pub(crate) suffix: String,
    /// `(file_index, byte_offset)` for each expert `0..num_experts`.
    pub(crate) locations: Vec<(usize, u64)>,
    /// Bytes stored per expert on disk.
    pub(crate) disk_row_bytes: usize,
    /// Bytes occupied per expert slot in the resident Metal arena.
    pub(crate) slot_row_bytes: usize,
    /// `[out, cols]` shape of one expert inside the resident `[num_slots, out, cols]` array.
    pub(crate) slot_shape: [i32; 2],
    /// MLX dtype of the resident slot array.
    pub(crate) slot_dtype: i32,
    /// Row-repeat factor applied when unpacking tile scales (`32` for 32x32 FP8 scales, `1` for direct copy).
    pub(crate) repeat_rows: usize,
}

#[derive(Debug)]
pub struct V41ExpertSource {
    pub(crate) files: Vec<File>,
    /// Per-layer list of planes (`6` for mxfp4/mxfp8, `9` for affine, `3` for dense).
    pub(crate) layers: Vec<Vec<V41ExpertPlane>>,
    pub(crate) num_experts: usize,
}

#[derive(Debug, Default)]
pub struct V41StreamStats {
    pub(crate) windows: AtomicU64,
    pub(crate) hits: AtomicU64,
    pub(crate) misses: AtomicU64,
    pub(crate) bytes_read: AtomicU64,
    pub(crate) io_ns: AtomicU64,
    pub(crate) sync_ns: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct V41StreamStatsSnapshot {
    pub arena_bytes: u64,
    pub slots: u64,
    pub windows: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub io_ns: u64,
    pub sync_ns: u64,
}

impl V41StreamStatsSnapshot {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 * 100.0 / total as f64
        }
    }
}

#[derive(Debug)]
pub struct V41ExpertStream {
    pub(crate) source: V41ExpertSource,
    pub(crate) slots: Vec<usize>,
    pub(crate) stats: V41StreamStats,
}

static ACTIVE_V41: Mutex<Weak<V41ExpertStream>> = Mutex::new(Weak::new());
static LAST_V41_SNAPSHOT: Mutex<Option<V41StreamStatsSnapshot>> = Mutex::new(None);

impl V41ExpertStream {
    pub fn snapshot(&self) -> V41StreamStatsSnapshot {
        let arena_bytes: u64 = self
            .slots
            .iter()
            .enumerate()
            .map(|(l, &s)| s as u64 * self.source.expert_slot_bytes(l))
            .sum();
        let slots: u64 = self.slots.iter().map(|&s| s as u64).sum();
        V41StreamStatsSnapshot {
            arena_bytes,
            slots,
            windows: self.stats.windows.load(Ordering::Relaxed),
            hits: self.stats.hits.load(Ordering::Relaxed),
            misses: self.stats.misses.load(Ordering::Relaxed),
            bytes_read: self.stats.bytes_read.load(Ordering::Relaxed),
            io_ns: self.stats.io_ns.load(Ordering::Relaxed),
            sync_ns: self.stats.sync_ns.load(Ordering::Relaxed),
        }
    }
}

impl Drop for V41ExpertStream {
    fn drop(&mut self) {
        if let Ok(mut last) = LAST_V41_SNAPSHOT.lock() {
            *last = Some(self.snapshot());
        }
    }
}

pub fn active_stream_stats() -> Option<V41StreamStatsSnapshot> {
    ACTIVE_V41.lock().ok()?.upgrade().map(|s| s.snapshot())
}

pub fn expert_stream_stats_line() -> Option<String> {
    let s = active_stream_stats().or_else(|| *LAST_V41_SNAPSHOT.lock().ok()?)?;
    let io_s = s.io_ns as f64 / 1e9;
    let gbps = if io_s > 0.0 {
        (s.bytes_read as f64 / (1_u64 << 30) as f64) / io_s
    } else {
        0.0
    };
    Some(format!(
        "[DeepSeek-V4.1 expert arena: {:.2} GiB, {} slots, {:.1}% hit, {} misses, {:.2} GiB read @ {:.2} GiB/s ({:.1} ms I/O, {:.1} ms router sync, {} windows)]",
        s.arena_bytes as f64 / (1_u64 << 30) as f64,
        s.slots,
        s.hit_rate(),
        s.misses,
        s.bytes_read as f64 / (1_u64 << 30) as f64,
        gbps,
        s.io_ns as f64 / 1e6,
        s.sync_ns as f64 / 1e6,
        s.windows,
    ))
}

// Persistent worker pool so 40 layers/token never incur `pthread_create`/`pthread_join`.
struct PersistentIoPool {
    txs: Vec<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>,
    rr: AtomicUsize,
}

static IO_POOL: OnceLock<PersistentIoPool> = OnceLock::new();

fn global_io_pool() -> &'static PersistentIoPool {
    IO_POOL.get_or_init(|| {
        let mut txs = Vec::with_capacity(READ_THREADS);
        for idx in 0..READ_THREADS {
            let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
            std::thread::Builder::new()
                .name(format!("v41-io-{idx}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        job();
                    }
                })
                .expect("spawn v41-io worker");
            txs.push(tx);
        }
        PersistentIoPool {
            txs,
            rr: AtomicUsize::new(0),
        }
    })
}

/// Partition `0..total_items` across up to `max_workers` persistent I/O threads and block until done.
pub(crate) fn run_parallel_io<F>(total_items: usize, max_workers: usize, body: F)
where
    F: Fn(usize, usize) + Send + Sync,
{
    if total_items == 0 {
        return;
    }
    let workers = max_workers.min(READ_THREADS).min(total_items).max(1);
    if workers == 1 {
        body(0, total_items);
        return;
    }
    let pool = global_io_pool();
    let chunk = total_items.div_ceil(workers);
    let mut actual_jobs = 0_usize;
    let mut ranges = Vec::with_capacity(workers);
    let mut cur = 0_usize;
    while cur < total_items {
        let end = (cur + chunk).min(total_items);
        ranges.push((cur, end));
        actual_jobs += 1;
        cur = end;
    }

    struct Latch {
        rem: Mutex<usize>,
        cv: Condvar,
    }
    let latch = Arc::new(Latch {
        rem: Mutex::new(actual_jobs),
        cv: Condvar::new(),
    });
    let body_ptr = &body as *const F as usize;
    let base_worker = pool.rr.fetch_add(actual_jobs, Ordering::Relaxed);
    for (i, (start, end)) in ranges.into_iter().enumerate() {
        let latch_cl = Arc::clone(&latch);
        let worker_idx = (base_worker + i) % pool.txs.len();
        pool.txs[worker_idx]
            .send(Box::new(move || {
                // SAFETY: `latch` below blocks the caller frame until every job decrements `rem` to 0,
                // so `&body` on the caller stack outlives every worker closure invocation.
                unsafe {
                    let f = &*(body_ptr as *const F);
                    f(start, end);
                }
                let mut rem = latch_cl.rem.lock().unwrap();
                *rem -= 1;
                if *rem == 0 {
                    latch_cl.cv.notify_one();
                }
            }))
            .expect("v41-io worker alive");
    }
    let mut rem = latch.rem.lock().unwrap();
    while *rem > 0 {
        rem = latch.cv.wait(rem).unwrap();
    }
}

fn open_uncached(path: &Path) -> Result<File, String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` is a live file descriptor; `F_NOCACHE` takes an integer flag.
        unsafe {
            libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
    }
    Ok(file)
}

#[cfg(unix)]
fn pread_exact(file: &File, dst: &mut [u8], offset: u64) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(dst, offset)
        .map_err(|e| format!("expert pread at offset {offset}: {e}"))
}

#[cfg(not(unix))]
fn pread_exact(file: &File, dst: &mut [u8], offset: u64) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};
    let mut clone = file
        .try_clone()
        .map_err(|e| format!("clone expert shard fd: {e}"))?;
    clone
        .seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek expert shard: {e}"))?;
    clone
        .read_exact(dst)
        .map_err(|e| format!("read expert shard: {e}"))
}

fn safe_shard_path(model_dir: &Path, shard: &str) -> Result<PathBuf, String> {
    let rel = Path::new(shard);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(format!(
            "safetensors shard {shard:?} escapes {}",
            model_dir.display()
        ));
    }
    Ok(model_dir.join(rel))
}

fn parse_safetensors_header(path: &Path) -> Result<(u64, serde_json::Map<String, Value>, u64), String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    let mut len_buf = [0_u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len {}: {e}", path.display()))?;
    let hlen = u64::from_le_bytes(len_buf);
    if hlen == 0 || hlen > 512 * 1024 * 1024 {
        return Err(format!("{}: invalid safetensors header length {hlen}", path.display()));
    }
    let data_start = 8_u64
        .checked_add(hlen)
        .filter(|&end| end <= file_len)
        .ok_or_else(|| format!("{}: header exceeds file size", path.display()))?;
    let mut hbytes = vec![0_u8; hlen as usize];
    file.read_exact(&mut hbytes)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let val: Value = serde_json::from_slice(&hbytes)
        .map_err(|e| format!("parse header {}: {e}", path.display()))?;
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{}: safetensors header is not a JSON object", path.display()))?
        .clone();
    Ok((data_start, obj, file_len))
}

/// Returns `true` if `key` is a routed-expert tensor (`layers.L.ffn.experts.E.*`
/// or `*layers.L.(mlp|ffn).(experts.)?switch_mlp.*`), never matching `shared_experts`
/// or `mtp.*`.
pub fn is_routed_expert_key(key: &str) -> bool {
    let stripped = key
        .strip_prefix("language_model.")
        .or_else(|| key.strip_prefix("model."))
        .unwrap_or(key);
    if !stripped.starts_with("layers.") || stripped.contains("shared_expert") {
        return false;
    }
    parse_native_expert_key(key).is_some() || parse_stacked_expert_key(key).is_some()
}

/// Parses `(language_model.|model.)?layers.{L}.ffn.experts.{E}.w{1,2,3}.{weight|scale|scales|biases}`.
fn parse_native_expert_key(key: &str) -> Option<(usize, usize, &'static str, &'static str)> {
    let stripped = key
        .strip_prefix("language_model.")
        .or_else(|| key.strip_prefix("model."))
        .unwrap_or(key);
    let rest = stripped.strip_prefix("layers.")?;
    let (layer_s, rest) = rest.split_once(".ffn.experts.")?;
    let layer: usize = layer_s.parse().ok()?;
    let (expert_s, rest) = rest.split_once('.')?;
    let expert: usize = expert_s.parse().ok()?;
    let (proj_s, kind_s) = rest.split_once('.')?;
    let proj = match proj_s {
        "w1" => "gate_proj",
        "w2" => "down_proj",
        "w3" => "up_proj",
        _ => return None,
    };
    let kind = match kind_s {
        "weight" => "weight",
        "scale" => "scale",
        "scales" => "scales",
        "biases" => "biases",
        _ => return None,
    };
    Some((layer, expert, proj, kind))
}

/// Parses `(language_model.|model.)?layers.{L}.(mlp|ffn).(experts.)?switch_mlp.{gate_proj|up_proj|down_proj}.{weight|scales|biases}`.
fn parse_stacked_expert_key(key: &str) -> Option<(usize, &'static str, &'static str)> {
    let stripped = key
        .strip_prefix("language_model.")
        .or_else(|| key.strip_prefix("model."))
        .unwrap_or(key);
    let rest = stripped.strip_prefix("layers.")?;
    let (layer_s, rest) = rest.split_once('.')?;
    let layer: usize = layer_s.parse().ok()?;
    let rest = rest
        .strip_prefix("mlp.experts.switch_mlp.")
        .or_else(|| rest.strip_prefix("mlp.switch_mlp."))
        .or_else(|| rest.strip_prefix("ffn.experts.switch_mlp."))
        .or_else(|| rest.strip_prefix("ffn.switch_mlp."))?;
    let (proj_s, kind_s) = rest.split_once('.')?;
    let proj = match proj_s {
        "gate_proj" => "gate_proj",
        "up_proj" => "up_proj",
        "down_proj" => "down_proj",
        _ => return None,
    };
    let kind = match kind_s {
        "weight" => "weight",
        "scales" => "scales",
        "biases" => "biases",
        _ => return None,
    };
    Some((layer, proj, kind))
}

fn st_dtype_info(dt: &str) -> Option<(i32, usize)> {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32, UINT8, UINT16, UINT32};
    Some(match dt {
        "F32" => (FLOAT32, 4),
        "F16" => (FLOAT16, 2),
        "BF16" => (BFLOAT16, 2),
        "U32" => (UINT32, 4),
        "U16" => (UINT16, 2),
        "U8" | "I8" | "F8_E4M3" | "F8_E8M0" | "F8_E4M3FN" | "F8_E8M0FNU" => (UINT8, 1),
        _ => return None,
    })
}

#[derive(Clone)]
struct RawTensorEntry {
    file_idx: usize,
    offset: u64,
    nbytes: usize,
    dtype_str: String,
    shape: Vec<i32>,
}

fn parse_raw_entry(
    key: &str,
    info: &Value,
    file_idx: usize,
    data_start: u64,
    file_len: u64,
) -> Result<RawTensorEntry, String> {
    let dtype_str = info
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{key}: missing dtype"))?
        .to_string();
    let (_, elem_bytes) =
        st_dtype_info(&dtype_str).ok_or_else(|| format!("{key}: unsupported dtype {dtype_str}"))?;
    let shape_arr = info
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key}: missing shape"))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    let mut numel: usize = 1;
    for dim_v in shape_arr {
        let d = dim_v
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("{key}: invalid shape dimension {dim_v}"))?;
        numel = numel
            .checked_mul(d as usize)
            .ok_or_else(|| format!("{key}: shape product overflow"))?;
        shape.push(d);
    }
    let offs = info
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key}: missing data_offsets"))?;
    if offs.len() != 2 {
        return Err(format!("{key}: bad data_offsets"));
    }
    let start = offs[0]
        .as_u64()
        .ok_or_else(|| format!("{key}: bad start offset"))?;
    let end = offs[1]
        .as_u64()
        .ok_or_else(|| format!("{key}: bad end offset"))?;
    if end < start {
        return Err(format!("{key}: end < start"));
    }
    let nbytes = usize::try_from(end - start).map_err(|_| format!("{key}: byte span overflow"))?;
    let expected = numel
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("{key}: byte size overflow"))?;
    if nbytes != expected {
        return Err(format!(
            "{key}: byte span {nbytes} != shape*itemsize {expected}"
        ));
    }
    let abs_offset = data_start
        .checked_add(start)
        .ok_or_else(|| format!("{key}: offset overflow"))?;
    let abs_end = data_start
        .checked_add(end)
        .ok_or_else(|| format!("{key}: end overflow"))?;
    if abs_end > file_len {
        return Err(format!(
            "{key}: data ends at {abs_end} past shard length {file_len}"
        ));
    }
    Ok(RawTensorEntry {
        file_idx,
        offset: abs_offset,
        nbytes,
        dtype_str,
        shape,
    })
}

impl V41ExpertSource {
    pub fn open(model_dir: &Path, num_layers: usize, num_experts: usize) -> Result<Self, String> {
        if num_layers == 0 || num_layers > MAX_LAYERS {
            return Err(format!(
                "V4.1 expert streaming: invalid layer count {num_layers}"
            ));
        }
        if num_experts == 0 {
            return Err("V4.1 expert streaming: num_experts must be > 0".into());
        }

        let index_path = model_dir.join("model.safetensors.index.json");
        let expert_shards: Vec<String> = if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("{}: {e}", index_path.display()))?;
            let val: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("{}: {e}", index_path.display()))?;
            let map = val
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("{}: missing weight_map", index_path.display()))?;
            let mut shards: Vec<String> = map
                .iter()
                .filter(|(k, _)| is_routed_expert_key(k))
                .filter_map(|(_, v)| v.as_str().map(str::to_string))
                .collect();
            shards.sort();
            shards.dedup();
            shards
        } else if model_dir.join("model.safetensors").exists() {
            vec!["model.safetensors".to_string()]
        } else {
            return Err(format!(
                "{}: missing model.safetensors.index.json or model.safetensors",
                model_dir.display()
            ));
        };

        if expert_shards.is_empty() {
            return Err(format!(
                "{}: index lists no routed-expert shards",
                model_dir.display()
            ));
        }

        let mut files = Vec::with_capacity(expert_shards.len());
        // Native layout: (layer, proj, kind) -> BTreeMap<expert, RawTensorEntry>
        let mut native_map: HashMap<(usize, &'static str, &'static str), BTreeMap<usize, RawTensorEntry>> =
            HashMap::new();
        // Stacked layout: (layer, proj, kind) -> RawTensorEntry
        let mut stacked_map: HashMap<(usize, &'static str, &'static str), RawTensorEntry> =
            HashMap::new();

        for (file_idx, shard_name) in expert_shards.iter().enumerate() {
            let path = safe_shard_path(model_dir, shard_name)?;
            let (data_start, header, file_len) = parse_safetensors_header(&path)?;
            for (key, info) in &header {
                if key == "__metadata__" {
                    continue;
                }
                if let Some((layer, expert, proj, kind)) = parse_native_expert_key(key) {
                    if layer < num_layers {
                        let entry = parse_raw_entry(key, info, file_idx, data_start, file_len)?;
                        native_map
                            .entry((layer, proj, kind))
                            .or_default()
                            .insert(expert, entry);
                    }
                } else if let Some((layer, proj, kind)) = parse_stacked_expert_key(key)
                    && layer < num_layers
                {
                    let entry = parse_raw_entry(key, info, file_idx, data_start, file_len)?;
                    stacked_map.insert((layer, proj, kind), entry);
                }
            }
            files.push(open_uncached(&path)?);
        }

        let mut layers = Vec::with_capacity(num_layers);
        if !stacked_map.is_empty() {
            for layer in 0..num_layers {
                let mut layer_planes = Vec::new();
                for proj in PROJECTIONS {
                    let w = stacked_map
                        .get(&(layer, proj, "weight"))
                        .ok_or_else(|| format!("layer {layer} missing stacked {proj}.weight"))?;
                    layer_planes.push(build_stacked_plane(
                        &format!("{proj}.weight"),
                        w,
                        num_experts,
                    )?);
                    if let Some(s) = stacked_map.get(&(layer, proj, "scales")) {
                        layer_planes.push(build_stacked_plane(
                            &format!("{proj}.scales"),
                            s,
                            num_experts,
                        )?);
                    }
                    if let Some(b) = stacked_map.get(&(layer, proj, "biases")) {
                        layer_planes.push(build_stacked_plane(
                            &format!("{proj}.biases"),
                            b,
                            num_experts,
                        )?);
                    }
                }
                layers.push(layer_planes);
            }
        } else {
            for layer in 0..num_layers {
                let mut layer_planes = Vec::new();
                for proj in PROJECTIONS {
                    let w_map = native_map
                        .get(&(layer, proj, "weight"))
                        .ok_or_else(|| format!("layer {layer} missing native {proj}.weight"))?;
                    let w_first = validate_native_group(layer, proj, "weight", w_map, num_experts)?;
                    let w_locations: Vec<(usize, u64)> =
                        w_map.values().map(|e| (e.file_idx, e.offset)).collect();
                    let w_rows = w_first.shape[0];
                    let w_cols = w_first.shape[1];

                    let scale_opt = native_map
                        .get(&(layer, proj, "scale"))
                        .map(|m| ("scale", m))
                        .or_else(|| {
                            native_map
                                .get(&(layer, proj, "scales"))
                                .map(|m| ("scales", m))
                        });

                    if let Some((skind, s_map)) = scale_opt {
                        let s_first =
                            validate_native_group(layer, proj, skind, s_map, num_experts)?;
                        let s_locations: Vec<(usize, u64)> =
                            s_map.values().map(|e| (e.file_idx, e.offset)).collect();

                        // Native byte-packed MXFP4 (`I8`/`U8` weight + `F8_E8M0` scale) or MXFP8 (`F8_E4M3` + `F8_E8M0`)
                        let (slot_w_dtype, slot_w_cols) = if w_first.dtype_str == "U32" {
                            (mlxcel_core::dtype::UINT32, w_cols)
                        } else if matches!(
                            w_first.dtype_str.as_str(),
                            "I8" | "U8" | "F8_E4M3" | "F8_E4M3FN"
                        ) {
                            if w_cols % 4 != 0 {
                                return Err(format!(
                                    "layer {layer} {proj}.weight columns {w_cols} not divisible by 4"
                                ));
                            }
                            (mlxcel_core::dtype::UINT32, w_cols / 4)
                        } else {
                            return Err(format!(
                                "layer {layer} {proj}.weight unsupported quantized dtype {}",
                                w_first.dtype_str
                            ));
                        };

                        layer_planes.push(V41ExpertPlane {
                            suffix: format!("{proj}.weight"),
                            locations: w_locations,
                            disk_row_bytes: w_first.nbytes,
                            slot_row_bytes: w_first.nbytes,
                            slot_shape: [w_rows, slot_w_cols],
                            slot_dtype: slot_w_dtype,
                            repeat_rows: 1,
                        });

                        let (s_mlx_dtype, s_elem) = st_dtype_info(&s_first.dtype_str)
                            .ok_or_else(|| format!("unsupported scale dtype {}", s_first.dtype_str))?;
                        let s_rows = s_first.shape[0];
                        let s_cols = s_first.shape[1];
                        let (slot_s_rows, repeat_rows, slot_s_bytes) = if s_rows == w_rows {
                            (s_rows, 1, s_first.nbytes)
                        } else if s_rows * 32 >= w_rows {
                            // 32x32 FP8 tile scales expand to one scale per output row in MLX mxfp8.
                            (
                                w_rows,
                                32,
                                (w_rows as usize) * (s_cols as usize) * s_elem,
                            )
                        } else {
                            return Err(format!(
                                "layer {layer} {proj}.{skind} shape {:?} incompatible with weight rows {w_rows}",
                                s_first.shape
                            ));
                        };

                        layer_planes.push(V41ExpertPlane {
                            suffix: format!("{proj}.scales"),
                            locations: s_locations,
                            disk_row_bytes: s_first.nbytes,
                            slot_row_bytes: slot_s_bytes,
                            slot_shape: [slot_s_rows, s_cols],
                            slot_dtype: s_mlx_dtype,
                            repeat_rows,
                        });

                        if let Some(b_map) = native_map.get(&(layer, proj, "biases")) {
                            let b_first =
                                validate_native_group(layer, proj, "biases", b_map, num_experts)?;
                            let (b_dtype, _) = st_dtype_info(&b_first.dtype_str).unwrap();
                            let b_locations =
                                b_map.values().map(|e| (e.file_idx, e.offset)).collect();
                            layer_planes.push(V41ExpertPlane {
                                suffix: format!("{proj}.biases"),
                                locations: b_locations,
                                disk_row_bytes: b_first.nbytes,
                                slot_row_bytes: b_first.nbytes,
                                slot_shape: [b_first.shape[0], b_first.shape[1]],
                                slot_dtype: b_dtype,
                                repeat_rows: 1,
                            });
                        }
                    } else {
                        // Unquantized floating-point expert plane.
                        let (w_dtype, _) = st_dtype_info(&w_first.dtype_str).unwrap();
                        layer_planes.push(V41ExpertPlane {
                            suffix: format!("{proj}.weight"),
                            locations: w_locations,
                            disk_row_bytes: w_first.nbytes,
                            slot_row_bytes: w_first.nbytes,
                            slot_shape: [w_rows, w_cols],
                            slot_dtype: w_dtype,
                            repeat_rows: 1,
                        });
                    }
                }
                layers.push(layer_planes);
            }
        }

        Ok(Self {
            files,
            layers,
            num_experts,
        })
    }

    pub(crate) fn expert_slot_bytes(&self, layer: usize) -> u64 {
        self.layers[layer]
            .iter()
            .map(|p| p.slot_row_bytes as u64)
            .sum()
    }

    pub(crate) fn expert_disk_bytes(&self, layer: usize) -> u64 {
        self.layers[layer]
            .iter()
            .map(|p| p.disk_row_bytes as u64)
            .sum()
    }

    pub fn total_expert_slot_bytes(&self) -> u64 {
        (0..self.layers.len())
            .map(|l| self.expert_slot_bytes(l) * self.num_experts as u64)
            .sum()
    }

    pub fn total_expert_disk_bytes(&self) -> u64 {
        (0..self.layers.len())
            .map(|l| self.expert_disk_bytes(l) * self.num_experts as u64)
            .sum()
    }

    /// Read one expert's slabs directly into `dest` (`1` mutable slice per plane),
    /// coalescing contiguous same-shard planes (e.g. `[w1, w2, w3]` = 17.7 MiB and
    /// `[s1, s2, s3]` = 1.1 MiB) into scatter-gather `preadv` NVMe DMA transfers.
    pub(crate) fn read_expert(
        &self,
        layer: usize,
        expert: usize,
        dest: &mut [&mut [u8]],
    ) -> Result<u64, String> {
        let planes = &self.layers[layer];
        let mut read_bytes = 0_u64;

        #[cfg(unix)]
        {
            let mut direct: Vec<(usize, u64, *mut u8, usize)> = Vec::with_capacity(planes.len());
            for (plane, out) in planes.iter().zip(dest.iter_mut()) {
                let (file_idx, offset) = plane.locations[expert];
                if plane.repeat_rows == 1 {
                    direct.push((file_idx, offset, out.as_mut_ptr(), out.len()));
                } else {
                    let mut tmp = vec![0_u8; plane.disk_row_bytes];
                    pread_exact(&self.files[file_idx], &mut tmp, offset)?;
                    let out_rows = plane.slot_shape[0] as usize;
                    let row_stride = plane.slot_row_bytes / out_rows;
                    let tile_rows = plane.disk_row_bytes / row_stride;
                    for r in 0..out_rows {
                        let src_r = (r / plane.repeat_rows).min(tile_rows.saturating_sub(1));
                        out[r * row_stride..(r + 1) * row_stride]
                            .copy_from_slice(&tmp[src_r * row_stride..(src_r + 1) * row_stride]);
                    }
                    read_bytes += plane.disk_row_bytes as u64;
                }
            }
            direct.sort_unstable_by_key(|&(f, off, _, _)| (f, off));
            let mut i = 0;
            while i < direct.len() {
                let file_idx = direct[i].0;
                let base_off = direct[i].1;
                let mut end_off = base_off + direct[i].3 as u64;
                let mut j = i + 1;
                while j < direct.len() && direct[j].0 == file_idx && direct[j].1 == end_off {
                    end_off += direct[j].3 as u64;
                    j += 1;
                }
                preadv_exact(&self.files[file_idx], &direct[i..j], base_off)?;
                read_bytes += end_off - base_off;
                i = j;
            }
            return Ok(read_bytes);
        }

        #[cfg(not(unix))]
        {
            for (plane, out) in planes.iter().zip(dest.iter_mut()) {
                let (file_idx, offset) = plane.locations[expert];
                if plane.repeat_rows == 1 {
                    pread_exact(&self.files[file_idx], out, offset)?;
                } else {
                    let mut tmp = vec![0_u8; plane.disk_row_bytes];
                    pread_exact(&self.files[file_idx], &mut tmp, offset)?;
                    let out_rows = plane.slot_shape[0] as usize;
                    let row_stride = plane.slot_row_bytes / out_rows;
                    let tile_rows = plane.disk_row_bytes / row_stride;
                    for r in 0..out_rows {
                        let src_r = (r / plane.repeat_rows).min(tile_rows.saturating_sub(1));
                        out[r * row_stride..(r + 1) * row_stride]
                            .copy_from_slice(&tmp[src_r * row_stride..(src_r + 1) * row_stride]);
                    }
                }
                read_bytes += plane.disk_row_bytes as u64;
            }
            Ok(read_bytes)
        }
    }
}

#[cfg(unix)]
fn preadv_exact(
    file: &File,
    segs: &[(usize, u64, *mut u8, usize)],
    base_offset: u64,
) -> Result<(), String> {
    use std::os::fd::AsRawFd;
    if segs.len() == 1 {
        // SAFETY: caller holds exclusive mutable borrow of `dest` for the duration of `read_expert`.
        let slice = unsafe { std::slice::from_raw_parts_mut(segs[0].2, segs[0].3) };
        return pread_exact(file, slice, base_offset);
    }
    let total: usize = segs.iter().map(|s| s.3).sum();
    let mut done = 0_usize;
    let mut iovecs: Vec<libc::iovec> = Vec::with_capacity(segs.len());
    while done < total {
        iovecs.clear();
        let mut skip = done;
        for &(_, _, ptr, len) in segs {
            if skip >= len {
                skip -= len;
                continue;
            }
            iovecs.push(libc::iovec {
                // SAFETY: `skip < len` stays within this segment's exclusive buffer.
                iov_base: unsafe { ptr.add(skip) } as *mut libc::c_void,
                iov_len: len - skip,
            });
            skip = 0;
        }
        // SAFETY: `file` is open and `iovecs` point to disjoint writable slot slices.
        let n = unsafe {
            libc::preadv(
                file.as_raw_fd(),
                iovecs.as_ptr(),
                iovecs.len() as libc::c_int,
                (base_offset + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("expert preadv failed at offset {}: {err}", base_offset + done as u64));
        }
        if n == 0 {
            return Err(format!("expert preadv hit unexpected EOF at offset {}", base_offset + done as u64));
        }
        done += n as usize;
    }
    Ok(())
}

fn validate_native_group<'a>(
    layer: usize,
    proj: &str,
    kind: &str,
    map: &'a BTreeMap<usize, RawTensorEntry>,
    num_experts: usize,
) -> Result<&'a RawTensorEntry, String> {
    if map.len() != num_experts || map.keys().copied().ne(0..num_experts) {
        return Err(format!(
            "layer {layer} {proj}.{kind}: expected {num_experts} experts 0..{num_experts}, found {}",
            map.len()
        ));
    }
    let first = map.get(&0).expect("non-empty expert map");
    if first.shape.len() != 2 {
        return Err(format!(
            "layer {layer} {proj}.{kind}: expected 2D plane, got {:?}",
            first.shape
        ));
    }
    for (e, item) in map {
        if item.shape != first.shape || item.dtype_str != first.dtype_str || item.nbytes != first.nbytes {
            return Err(format!(
                "layer {layer} expert {e} {proj}.{kind} disagrees with expert 0 layout"
            ));
        }
    }
    Ok(first)
}

fn build_stacked_plane(
    suffix: &str,
    entry: &RawTensorEntry,
    num_experts: usize,
) -> Result<V41ExpertPlane, String> {
    if entry.shape.len() != 3 || entry.shape[0] as usize != num_experts {
        return Err(format!(
            "stacked {suffix}: expected [{num_experts}, out, cols], got {:?}",
            entry.shape
        ));
    }
    let (slot_dtype, _) = st_dtype_info(&entry.dtype_str)
        .ok_or_else(|| format!("stacked {suffix}: unsupported dtype {}", entry.dtype_str))?;
    let row_bytes = entry.nbytes / num_experts;
    let locations = (0..num_experts)
        .map(|e| (entry.file_idx, entry.offset + (e * row_bytes) as u64))
        .collect();
    Ok(V41ExpertPlane {
        suffix: suffix.to_string(),
        locations,
        disk_row_bytes: row_bytes,
        slot_row_bytes: row_bytes,
        slot_shape: [entry.shape[1], entry.shape[2]],
        slot_dtype,
        repeat_rows: 1,
    })
}

fn slots_per_layer(
    arena_bytes: u64,
    layers: usize,
    layer_expert_bytes: u64,
    num_experts: usize,
    top_k: usize,
) -> usize {
    let per_layer = arena_bytes / (layers.max(1) as u64);
    let raw_slots = (per_layer / layer_expert_bytes.max(1)) as usize;
    let gran = if num_experts >= SLOT_GRANULARITY {
        SLOT_GRANULARITY
    } else {
        1
    };
    let rounded = (raw_slots / gran) * gran;
    let floor = MIN_SLOTS.min(num_experts).max(top_k.min(num_experts));
    let floor_aligned = if gran > 1 {
        floor.next_multiple_of(gran).min(num_experts)
    } else {
        floor
    };
    rounded.clamp(floor_aligned, num_experts)
}

fn compute_arena_budget(
    status: Option<&HostMemoryStatus>,
    working_set: u64,
    non_expert_bytes: u64,
    expert_bytes: u64,
) -> u64 {
    let host_cap = status.map(|s| {
        s.usable_bytes()
            .saturating_sub(non_expert_bytes)
            .saturating_sub(ARENA_HEADROOM_BYTES)
    });
    let metal_cap = (working_set > 0).then(|| {
        working_set
            .saturating_sub(non_expert_bytes)
            .saturating_sub(ARENA_HEADROOM_BYTES)
    });
    let budget = match (host_cap, metal_cap) {
        (Some(h), Some(m)) => h.min(m),
        (Some(h), None) => h,
        (None, Some(m)) => m,
        (None, None) => expert_bytes,
    };
    budget.min(expert_bytes)
}

/// Computes `(total_bytes, engram_bytes, mtp_bytes, expert_bytes)` from the
/// safetensors index headers without materializing any tensor data.
pub fn scan_checkpoint_byte_breakdown(model_dir: &Path) -> Option<(u64, u64, u64, u64)> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let shard_files: Vec<PathBuf> = if index_path.exists() {
        let txt = std::fs::read_to_string(&index_path).ok()?;
        let val: Value = serde_json::from_str(&txt).ok()?;
        let map = val.get("weight_map")?.as_object()?;
        let mut names: Vec<String> = map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        names.sort();
        names.dedup();
        names
            .into_iter()
            .map(|n| safe_shard_path(model_dir, &n).ok())
            .collect::<Option<Vec<_>>>()?
    } else {
        let single = model_dir.join("model.safetensors");
        if !single.exists() {
            return None;
        }
        vec![single]
    };

    let mut total = 0_u64;
    let mut engram = 0_u64;
    let mut mtp = 0_u64;
    let mut experts = 0_u64;
    for path in shard_files {
        let (_, header, _) = parse_safetensors_header(&path).ok()?;
        for (key, info) in &header {
            if key == "__metadata__" {
                continue;
            }
            let offs = info.get("data_offsets")?.as_array()?;
            let s = offs.first()?.as_u64()?;
            let e = offs.get(1)?.as_u64()?;
            let b = e.checked_sub(s)?;
            total = total.saturating_add(b);
            let stripped = key.strip_prefix("language_model.").unwrap_or(key);
            if stripped.starts_with("mtp.") {
                mtp = mtp.saturating_add(b);
            } else if stripped.contains(".engram.embed.") {
                engram = engram.saturating_add(b);
            } else if is_routed_expert_key(key) {
                experts = experts.saturating_add(b);
            }
        }
    }
    Some((total, engram, mtp, experts))
}

impl V41ExpertStream {
    pub fn resolve(
        model_dir: &Path,
        layers: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<Option<Arc<Self>>, String> {
        let request = StreamRequest::parse(std::env::var(EXPERT_STREAM_ENV).ok().as_deref())?;
        let fraction_override = match std::env::var(MOE_RESIDENT_FRACTION_ENV) {
            Ok(raw) if !raw.trim().is_empty() => {
                let f: f64 = raw.trim().parse().map_err(|e| {
                    format!("{MOE_RESIDENT_FRACTION_ENV}: expected float in (0, 1], got {raw:?}: {e}")
                })?;
                if !(f > 0.0 && f <= 1.0) {
                    return Err(format!(
                        "{MOE_RESIDENT_FRACTION_ENV}: fraction must be in (0, 1], got {f}"
                    ));
                }
                Some(f)
            }
            _ => None,
        };

        let effective_request = if fraction_override.is_some() && request == StreamRequest::Auto {
            StreamRequest::On
        } else {
            request
        };
        if effective_request == StreamRequest::Off {
            return Ok(None);
        }
        if !cfg!(target_os = "macos") {
            return match effective_request {
                StreamRequest::On => Err(format!(
                    "{EXPERT_STREAM_ENV}=1: V4.1 expert streaming requires macOS Metal"
                )),
                _ => Ok(None),
            };
        }

        let source = match (
            V41ExpertSource::open(model_dir, layers, num_experts),
            effective_request,
        ) {
            (Ok(s), _) => s,
            (Err(e), StreamRequest::On) => return Err(e),
            (Err(_), _) => return Ok(None),
        };

        let expert_bytes = source.total_expert_slot_bytes();
        let working_set = mlxcel_core::get_wired_limit() as u64;
        let status = host_memory_status();
        let effective_ws = if working_set > 0 {
            working_set
        } else {
            status.as_ref().map_or(0, |s| s.usable_bytes())
        };
        if !should_stream(effective_request, expert_bytes, effective_ws) {
            return Ok(None);
        }

        let non_expert = scan_checkpoint_byte_breakdown(model_dir)
            .map(|(tot, eng, mtp, exp)| {
                tot.saturating_sub(eng)
                    .saturating_sub(mtp)
                    .saturating_sub(exp)
            })
            .unwrap_or(4 << 30);

        let arena = if let Some(frac) = fraction_override {
            ((expert_bytes as f64) * frac) as u64
        } else if let Ok(raw) = std::env::var(EXPERT_ARENA_ENV) {
            raw.trim().parse::<u64>().map_err(|e| {
                format!("{EXPERT_ARENA_ENV}: expected byte count, got {raw:?}: {e}")
            })?
        } else {
            compute_arena_budget(status.as_ref(), working_set, non_expert, expert_bytes)
        };

        let gate = AvailabilityGate::new();
        let mut slots = Vec::with_capacity(layers);
        for layer in 0..layers {
            let per_exp = source.expert_slot_bytes(layer);
            let wanted = slots_per_layer(arena, layers, per_exp, num_experts, top_k);
            let floor = slots_per_layer(0, layers, per_exp, num_experts, top_k);
            let granted = if gate.allows_step(wanted as u64 * per_exp) {
                wanted
            } else if gate.allows_step(floor as u64 * per_exp) {
                eprintln!(
                    "DeepSeek-V4.1 expert arena: layer {layer} reduced to {floor} slots due to memory pressure."
                );
                floor
            } else {
                wanted
            };
            slots.push(granted);
        }

        let total_arena_bytes: u64 = slots
            .iter()
            .enumerate()
            .map(|(l, &s)| s as u64 * source.expert_slot_bytes(l))
            .sum();
        let total_slots: usize = slots.iter().sum();
        eprintln!(
            "DeepSeek-V4.1 expert streaming on: arena {:.2} GiB ({} slots across {layers} layers, {}/{} per layer) for {:.2} GiB of routed experts.",
            total_arena_bytes as f64 / (1_u64 << 30) as f64,
            total_slots,
            slots.first().copied().unwrap_or(0),
            num_experts,
            expert_bytes as f64 / (1_u64 << 30) as f64,
        );

        let plan = Arc::new(Self {
            source,
            slots,
            stats: V41StreamStats::default(),
        });
        if let Ok(mut active) = ACTIVE_V41.lock() {
            *active = Arc::downgrade(&plan);
        }
        Ok(Some(plan))
    }
}

/// Memory-preflight hook for `execution::memory_estimate::resolve_weight_bytes`.
pub fn preflight_resident_bytes(model_dir: &Path) -> Option<u64> {
    let cfg_bytes = std::fs::read(model_dir.join("config.json")).ok()?;
    let cfg: Value = serde_json::from_slice(&cfg_bytes).ok()?;
    let model_type = cfg.get("model_type").and_then(Value::as_str)?;
    if model_type != "deepseek_v41" && model_type != "deepseek_v41_text" {
        return None;
    }
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let layers = text.get("num_hidden_layers").and_then(Value::as_u64)? as usize;
    let num_experts = text.get("n_routed_experts").and_then(Value::as_u64)? as usize;
    let top_k = text
        .get("num_experts_per_tok")
        .and_then(Value::as_u64)
        .unwrap_or(6) as usize;

    let (tot, eng, mtp, exp) = scan_checkpoint_byte_breakdown(model_dir)?;
    let non_expert = tot
        .saturating_sub(eng)
        .saturating_sub(mtp)
        .saturating_sub(exp);

    let request = StreamRequest::parse(std::env::var(EXPERT_STREAM_ENV).ok().as_deref()).ok()?;
    let frac_override = std::env::var(MOE_RESIDENT_FRACTION_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|&f| f > 0.0 && f <= 1.0);
    let effective_req = if frac_override.is_some() && request == StreamRequest::Auto {
        StreamRequest::On
    } else {
        request
    };

    let status = host_memory_status();
    let ws = {
        let w = mlxcel_core::get_wired_limit() as u64;
        if w > 0 {
            w
        } else {
            status.as_ref().map_or(0, |s| s.usable_bytes())
        }
    };

    if effective_req != StreamRequest::Off && should_stream(effective_req, exp, ws) {
        let source = V41ExpertSource::open(model_dir, layers, num_experts).ok()?;
        let slot_exp_total = source.total_expert_slot_bytes();
        let arena = if let Some(frac) = frac_override {
            ((slot_exp_total as f64) * frac) as u64
        } else if let Ok(raw) = std::env::var(EXPERT_ARENA_ENV) {
            raw.trim().parse::<u64>().ok()?
        } else {
            compute_arena_budget(status.as_ref(), ws, non_expert, slot_exp_total)
        };
        let allocated: u64 = (0..layers)
            .map(|l| {
                let per_exp = source.expert_slot_bytes(l);
                slots_per_layer(arena, layers, per_exp, num_experts, top_k) as u64 * per_exp
            })
            .sum();
        return Some(non_expert.saturating_add(allocated));
    }

    // Even when experts fit resident, an auto-offloaded engram checkpoint drops engram + mtp.
    if eng > 0 && super::should_offload_engram_bytes(eng, tot.saturating_sub(mtp), ws) {
        return Some(tot.saturating_sub(eng).saturating_sub(mtp));
    }
    None
}

// ==============================================================================
// Decayed-Frequency Slot Table (`omlx` EVICTION_HALF_LIFE = 64 + LRU tie-break)
// ==============================================================================
#[derive(Debug)]
pub(crate) struct V41WindowMapping {
    pub(crate) slots: Vec<u32>,
    pub(crate) misses: Vec<(u32, u32)>,
    pub(crate) hits: usize,
}

#[derive(Debug)]
pub(crate) struct V41LayerSlots {
    expert_to_slot: Vec<u32>,
    slot_to_expert: Vec<u32>,
    /// Last window stamp when a slot was touched (0 = empty).
    last_touch: Vec<u64>,
    /// Per-expert `(decayed_count, last_scored_clock)`.
    uses: Vec<(f64, u64)>,
    clock: u64,
}

impl V41LayerSlots {
    pub(crate) fn new(num_experts: usize, num_slots: usize) -> Self {
        Self {
            expert_to_slot: vec![NONE; num_experts],
            slot_to_expert: vec![NONE; num_slots],
            last_touch: vec![0; num_slots],
            uses: vec![(0.0, 0); num_experts],
            clock: 0,
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.slot_to_expert.len()
    }

    pub(crate) fn is_resident(&self, expert: u32) -> bool {
        self.expert_to_slot
            .get(expert as usize)
            .is_some_and(|&s| s != NONE)
    }

    fn hotness(&self, expert: u32, decay: f64) -> f64 {
        let (count, then) = self.uses[expert as usize];
        count.max(1e-12).ln() + decay * (then as f64)
    }

    pub(crate) fn map_window(&mut self, experts: &[u32]) -> Option<V41WindowMapping> {
        self.clock += 1;
        let now = self.clock;
        let decay = std::f64::consts::LN_2 / EVICTION_HALF_LIFE;

        let mut distinct = experts.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() > self.capacity() {
            return None;
        }

        for &e in &distinct {
            let (count, then) = self.uses[e as usize];
            let updated = if count == 0.0 {
                1.0
            } else {
                count * (-decay * ((now - then) as f64)).exp() + 1.0
            };
            self.uses[e as usize] = (updated, now);
        }

        let mut hits = 0;
        for &e in &distinct {
            let slot = self.expert_to_slot[e as usize];
            if slot != NONE {
                self.last_touch[slot as usize] = now;
                hits += 1;
            }
        }

        let mut misses = Vec::new();
        for &e in &distinct {
            if self.expert_to_slot[e as usize] != NONE {
                continue;
            }
            let victim = self.pick_victim(now, decay);
            let prev = self.slot_to_expert[victim];
            if prev != NONE {
                self.expert_to_slot[prev as usize] = NONE;
            }
            self.slot_to_expert[victim] = e;
            self.expert_to_slot[e as usize] = victim as u32;
            self.last_touch[victim] = now;
            misses.push((e, victim as u32));
        }

        let slots = experts
            .iter()
            .map(|&e| self.expert_to_slot[e as usize])
            .collect();
        Some(V41WindowMapping {
            slots,
            misses,
            hits,
        })
    }

    fn pick_victim(&self, protected_stamp: u64, decay: f64) -> usize {
        // Prefer any unused slot first.
        if let Some((slot, _)) = self
            .slot_to_expert
            .iter()
            .enumerate()
            .find(|&(_, &e)| e == NONE)
        {
            return slot;
        }
        self.slot_to_expert
            .iter()
            .enumerate()
            .filter(|&(slot, _)| self.last_touch[slot] != protected_stamp)
            .min_by(|&(s_a, &e_a), &(s_b, &e_b)| {
                let h_a = self.hotness(e_a, decay);
                let h_b = self.hotness(e_b, decay);
                h_a.total_cmp(&h_b)
                    .then_with(|| self.last_touch[s_a].cmp(&self.last_touch[s_b]))
            })
            .map(|(slot, _)| slot)
            .expect("distinct window fits capacity, so an unprotected victim exists")
    }
}

// ==============================================================================
// Metal-Wired Zero-Copy Unified Memory Arena Plane & Layer Runner
// ==============================================================================
struct PlaneBuffer {
    ptr: *mut u8,
    active_bytes: usize,
    row_bytes: usize,
    /// Owns the underlying Metal-allocated wired `MTLBuffer` for the lifetime of the layer.
    _backing: UniquePtr<MlxArray>,
}

unsafe impl Send for PlaneBuffer {}
unsafe impl Sync for PlaneBuffer {}

impl PlaneBuffer {
    /// Allocate a permanently Metal-wired Unified Memory tensor (`MTLDevice::newBuffer`
    /// attached to MLX's `MTLResidencySet`) and expose its raw host/GPU pointer for
    /// zero-copy `preadv` slot fills (avoiding `newBufferWithBytesNoCopy` per-command-buffer
    /// `IOGPU` user-VM wiring overhead on macOS).
    fn new_wired(
        slots: usize,
        slot_shape: [i32; 2],
        slot_dtype: i32,
        row_bytes: usize,
    ) -> Result<(Self, UniquePtr<MlxArray>), String> {
        let active_bytes = slots
            .checked_mul(row_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| "expert arena plane size overflow or zero".to_string())?;
        let shape = [slots as i32, slot_shape[0], slot_shape[1]];
        // Materialize contiguous storage on the Metal allocator (otherwise `zeros` stays a
        // 1-element scalar broadcast) and run a 1-element GPU reduction so the new buffer
        // attaches to MLX's `MTLResidencySet` once at load time.
        let backing = mlxcel_core::contiguous(&mlxcel_core::zeros(&shape, slot_dtype), false);
        mlxcel_core::eval(&backing);
        let corner = mlxcel_core::slice(&backing, &[0, 0, 0], &[1, 1, 1]);
        let touch = mlxcel_core::sum_axis(
            &mlxcel_core::astype(&corner, mlxcel_core::dtype::FLOAT32),
            0,
            false,
        );
        mlxcel_core::eval(&touch);

        let nbytes = mlxcel_core::array_nbytes(&backing);
        if nbytes != active_bytes {
            return Err(format!(
                "DeepSeek-V4.1 wired arena plane byte mismatch: expected {active_bytes}, got {nbytes}"
            ));
        }
        let addr = mlxcel_core::array_data_address(&backing);
        if addr == 0 {
            return Err("DeepSeek-V4.1 wired arena plane returned null data address".to_string());
        }
        let view = mlxcel_core::copy(&backing);
        Ok((
            Self {
                ptr: addr as *mut u8,
                active_bytes,
                row_bytes,
                _backing: backing,
            },
            view,
        ))
    }

    #[allow(clippy::mut_from_ref)]
    fn slot_mut(&self, slot: u32) -> &mut [u8] {
        let start = slot as usize * self.row_bytes;
        assert!(start + self.row_bytes <= self.active_bytes);
        // SAFETY: concurrent reader threads write disjoint slots while holding the layer lock
        // after draining any pending GPU command that read this arena.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), self.row_bytes) }
    }
}

struct V41LayerState {
    slots: V41LayerSlots,
    pending: Option<UniquePtr<MlxArray>>,
}

impl V41LayerState {
    fn remember(&mut self, output: &MlxArray) {
        if let Some(prev) = self.pending.take() {
            mlxcel_core::eval(&prev);
        }
        self.pending = Some(mlxcel_core::array_handle_clone(output));
    }
}

pub(crate) struct V41LayerStream {
    layer: usize,
    stream: Arc<V41ExpertStream>,
    state: Mutex<V41LayerState>,
    buffers: Vec<PlaneBuffer>,
}

impl V41LayerStream {
    pub(crate) fn new(
        stream: Arc<V41ExpertStream>,
        layer: usize,
        experts_prefix: &str,
    ) -> Result<(Self, WeightMap), String> {
        let num_slots = stream.slots[layer];
        let planes = &stream.source.layers[layer];
        let mut buffers = Vec::with_capacity(planes.len());
        let mut weights = WeightMap::new();

        for plane in planes {
            let (buf, array) = PlaneBuffer::new_wired(
                num_slots,
                plane.slot_shape,
                plane.slot_dtype,
                plane.slot_row_bytes,
            )?;
            weights.insert(format!("{experts_prefix}.{}", plane.suffix), array);
            buffers.push(buf);
        }

        let num_experts = stream.source.num_experts;
        let this = Self {
            layer,
            stream,
            state: Mutex::new(V41LayerState {
                slots: V41LayerSlots::new(num_experts, num_slots),
                pending: None,
            }),
            buffers,
        };
        Ok((this, weights))
    }

    fn run_routed_chunk(
        &self,
        experts: &LimitedSwitchGlu,
        flat_fp8: &MlxArray,
        slot_indices: &MlxArray,
        weights: &MlxArray,
        reduce_topk: bool,
    ) -> UniquePtr<MlxArray> {
        let inputs = mlxcel_core::expand_dims_multi(flat_fp8, &[-3, -2]);
        let gather = prepare_gather_indices(&inputs, slot_indices);
        let gate =
            experts
                .gate_proj
                .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let up =
            experts
                .up_proj
                .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let activated = expert_activation(&gate, &up, experts.limit, Some(weights));
        let routed = experts
            .down_proj
            .forward_indexed(&activated, None, &gather.rhs, false);
        let routed = mlxcel_core::squeeze_axis(&routed, -2);
        let routed_f32 = mlxcel_core::astype(&routed, mlxcel_core::dtype::FLOAT32);
        if reduce_topk {
            mlxcel_core::sum_axis(&routed_f32, -2, false)
        } else {
            // `[M, 1, dim] -> [M, dim]`
            mlxcel_core::squeeze_axis(&routed_f32, -2)
        }
    }

    pub(crate) fn forward(
        &self,
        experts: &LimitedSwitchGlu,
        flat_fp8: &MlxArray,
        indices: &MlxArray,
        weights: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let stats = &self.stream.stats;
        let sync_t0 = Instant::now();
        let topk_u32 = mlxcel_core::astype(indices, mlxcel_core::dtype::UINT32);
        mlxcel_core::eval(&topk_u32);
        stats
            .sync_ns
            .fetch_add(sync_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let ids: Vec<u32> = mlxcel_core::array_to_raw_bytes(&topk_u32)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let shape = mlxcel_core::array_shape(&topk_u32);
        let (rows, k) = (shape[0] as usize, shape[1] as usize);
        let dim = *mlxcel_core::array_shape(flat_fp8)
            .last()
            .expect("flat_fp8 last dim");

        if rows == 0 || k == 0 {
            return mlxcel_core::zeros(&[rows as i32, dim], mlxcel_core::dtype::FLOAT32);
        }

        let mut state = self.state.lock().expect("V41 expert arena lock poisoned");

        // Fast single-window path (every decode step and any prefill chunk whose
        // distinct experts fit in the layer's slot bank).
        if let Some(mapping) = state.slots.map_window(&ids) {
            stats.windows.fetch_add(1, Ordering::Relaxed);
            stats.hits.fetch_add(mapping.hits as u64, Ordering::Relaxed);
            stats
                .misses
                .fetch_add(mapping.misses.len() as u64, Ordering::Relaxed);
            if !mapping.misses.is_empty() {
                if let Some(pending) = state.pending.take() {
                    mlxcel_core::eval(&pending);
                }
                self.fill(&mapping.misses);
            }
            let slot_bytes: Vec<u8> = mapping
                .slots
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let slot_indices = mlxcel_core::from_bytes(
                &slot_bytes,
                &[rows as i32, k as i32],
                mlxcel_core::dtype::UINT32,
            );
            let out = self.run_routed_chunk(experts, flat_fp8, &slot_indices, weights, true);
            state.remember(&out);
            return out;
        }

        // Wide prefill path (`omlx` resident-first expert-group schedule):
        // Run all currently resident experts first (0 disk reads, before any miss
        // can evict them), then partition remaining misses into `capacity`-sized
        // expert groups so each missed expert is read from SSD at most once per
        // layer and exact `[rows, k, dim]` reduction order is preserved.
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let capacity = state.slots.capacity();
        let mut hit_experts = Vec::new();
        let mut miss_experts = Vec::new();
        for e in distinct {
            if state.slots.is_resident(e) {
                hit_experts.push(e);
            } else {
                miss_experts.push(e);
            }
        }
        let mut groups: Vec<Vec<u32>> = Vec::new();
        for chunk in hit_experts.chunks(capacity) {
            groups.push(chunk.to_vec());
        }
        for chunk in miss_experts.chunks(capacity) {
            groups.push(chunk.to_vec());
        }

        let flat_weights_1d = mlxcel_core::reshape(weights, &[(rows * k) as i32]);
        let mut route_pieces: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(groups.len());
        let mut route_positions: Vec<usize> = Vec::with_capacity(ids.len());

        for group in &groups {
            let group_set: std::collections::HashSet<u32> = group.iter().copied().collect();
            let mut pos_list = Vec::new();
            let mut token_rows = Vec::new();
            let mut group_eids = Vec::new();
            for (pos, &eid) in ids.iter().enumerate() {
                if group_set.contains(&eid) {
                    pos_list.push(pos);
                    token_rows.push((pos / k) as i32);
                    group_eids.push(eid);
                }
            }
            if pos_list.is_empty() {
                continue;
            }
            let mapping = state
                .slots
                .map_window(&group_eids)
                .expect("each expert group has <= capacity distinct experts");
            stats.windows.fetch_add(1, Ordering::Relaxed);
            stats.hits.fetch_add(mapping.hits as u64, Ordering::Relaxed);
            stats
                .misses
                .fetch_add(mapping.misses.len() as u64, Ordering::Relaxed);
            if !mapping.misses.is_empty() {
                if let Some(pending) = state.pending.take() {
                    mlxcel_core::eval(&pending);
                }
                self.fill(&mapping.misses);
            }

            let m = pos_list.len() as i32;
            let rows_arr = mlxcel_core::from_slice_i32(&token_rows, &[m]);
            let pos_i32: Vec<i32> = pos_list.iter().map(|&p| p as i32).collect();
            let pos_arr = mlxcel_core::from_slice_i32(&pos_i32, &[m]);

            let x_piece = mlxcel_core::take(flat_fp8, &rows_arr, 0);
            let w_piece_1d = mlxcel_core::take(&flat_weights_1d, &pos_arr, 0);
            let w_piece = mlxcel_core::reshape(&w_piece_1d, &[m, 1]);
            let slot_bytes: Vec<u8> = mapping
                .slots
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let slot_indices =
                mlxcel_core::from_bytes(&slot_bytes, &[m, 1], mlxcel_core::dtype::UINT32);

            let piece = self.run_routed_chunk(experts, &x_piece, &slot_indices, &w_piece, false);
            mlxcel_core::eval(&piece);
            route_pieces.push(piece);
            route_positions.extend(pos_list);
        }

        let refs: Vec<&MlxArray> = route_pieces
            .iter()
            .map(|p| p.as_ref().expect("live piece"))
            .collect();
        let all_routes = mlxcel_core::concatenate_many(&refs, 0);
        let mut inv_perm = vec![0_i32; ids.len()];
        for (cat_idx, &orig_pos) in route_positions.iter().enumerate() {
            inv_perm[orig_pos] = cat_idx as i32;
        }
        let inv_arr = mlxcel_core::from_slice_i32(&inv_perm, &[ids.len() as i32]);
        let restored = mlxcel_core::take(&all_routes, &inv_arr, 0);
        let restored_3d = mlxcel_core::reshape(&restored, &[rows as i32, k as i32, dim]);
        let out = mlxcel_core::sum_axis(&restored_3d, -2, false);
        state.remember(&out);
        out
    }

    fn fill(&self, misses: &[(u32, u32)]) {
        let t0 = Instant::now();
        let (buffers, source, layer) = (&self.buffers, &self.stream.source, self.layer);
        let bytes = AtomicU64::new(0);
        run_parallel_io(misses.len(), READ_THREADS, |start, end| {
            let mut sum = 0_u64;
            for &(expert, slot) in &misses[start..end] {
                let mut dest: Vec<&mut [u8]> = buffers.iter().map(|b| b.slot_mut(slot)).collect();
                sum += source
                    .read_expert(layer, expert as usize, &mut dest)
                    .unwrap_or_else(|err| {
                        panic!(
                            "DeepSeek-V4.1 expert stream read failed (layer {layer}, expert {expert}): {err}"
                        )
                    });
            }
            bytes.fetch_add(sum, Ordering::Relaxed);
        });
        self.stream
            .stats
            .bytes_read
            .fetch_add(bytes.into_inner(), Ordering::Relaxed);
        self.stream
            .stats
            .io_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

impl Drop for V41LayerStream {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
        if let Some(pending) = state.pending.take() {
            mlxcel_core::eval(&pending);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decayed_eviction_keeps_frequently_used_expert_over_one_shot_sweep() {
        let mut slots = V41LayerSlots::new(8, 3);
        // Warm expert 0 repeatedly so its decayed count is high.
        for _ in 0..6 {
            let m = slots.map_window(&[0, 1]).unwrap();
            assert!(m.slots.len() == 2);
        }
        // Touch expert 2 (fills the 3rd free slot).
        slots.map_window(&[2]).unwrap();
        assert!(slots.is_resident(0));
        assert!(slots.is_resident(1));
        assert!(slots.is_resident(2));

        // Now request expert 3 alone: expert 2 (count=1) must be evicted before hot expert 0 (count~6).
        let m = slots.map_window(&[3]).unwrap();
        assert_eq!(m.misses.len(), 1);
        assert!(slots.is_resident(0), "hot expert 0 must survive one-shot sweep");
        assert!(!slots.is_resident(2), "coldest expert 2 must be evicted first");
    }

    #[test]
    fn routed_expert_key_predicate_distinguishes_routed_from_shared_and_mtp() {
        assert!(is_routed_expert_key("layers.0.ffn.experts.0.w1.weight"));
        assert!(is_routed_expert_key("layers.39.ffn.experts.383.w2.scale"));
        assert!(is_routed_expert_key(
            "model.layers.5.mlp.experts.switch_mlp.gate_proj.weight"
        ));
        assert!(!is_routed_expert_key(
            "layers.0.ffn.shared_experts.w1.weight"
        ));
        assert!(!is_routed_expert_key("mtp.0.ffn.experts.0.w1.weight"));
        assert!(!is_routed_expert_key("layers.1.engram.embed.weight"));
    }

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header_map = serde_json::Map::new();
        let mut offset = 0_usize;
        for &(name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header_map.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        for &(_, _, _, bytes) in tensors {
            file_bytes.extend_from_slice(bytes);
        }
        std::fs::write(path, file_bytes).unwrap();
    }

    #[test]
    fn streamed_native_mxfp4_moe_matches_resident_moe_across_decode_and_wide_prefill() {
        let tmp = tempfile::tempdir().unwrap();
        let shard_path = tmp.path().join("model.safetensors");

        // hidden = 64 (2 groups of 32 -> 32 packed FP4 bytes = 8 u32s, 2 UE8M0 scale bytes)
        // moe_inter = 64
        let n_experts = 6_usize;
        let hidden = 64_usize;
        let inter = 64_usize;

        let mut owned_entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut raw_map = WeightMap::new();

        for e in 0..n_experts {
            for (w_name, rows, in_dim) in [("w1", inter, hidden), ("w3", inter, hidden), ("w2", hidden, inter)] {
                let w_cols = in_dim / 2; // packed FP4 bytes (I8)
                let s_cols = in_dim / 32; // UE8M0 scales (F8_E8M0)
                let mut w_bytes = vec![0_u8; rows * w_cols];
                for (i, b) in w_bytes.iter_mut().enumerate() {
                    *b = ((e * 37 + i * 13 + rows) & 0x77) as u8;
                }
                // Exponent 125..=127 (~0.25..1.0) so activations stay well-scaled
                let s_bytes = vec![125_u8 + (e % 3) as u8; rows * s_cols];

                let w_key = format!("layers.0.ffn.experts.{e}.{w_name}.weight");
                let s_key = format!("layers.0.ffn.experts.{e}.{w_name}.scale");
                raw_map.insert(
                    w_key.clone(),
                    mlxcel_core::from_bytes(&w_bytes, &[rows as i32, w_cols as i32], mlxcel_core::dtype::INT8),
                );
                raw_map.insert(
                    s_key.clone(),
                    mlxcel_core::from_bytes(&s_bytes, &[rows as i32, s_cols as i32], mlxcel_core::dtype::UINT8),
                );
                owned_entries.push((w_key, "I8", vec![rows, w_cols], w_bytes));
                owned_entries.push((s_key, "F8_E8M0", vec![rows, s_cols], s_bytes));
            }
        }

        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned_entries
            .iter()
            .map(|(k, d, s, b)| (k.as_str(), *d, s.as_slice(), b.as_slice()))
            .collect();
        write_test_safetensors(&shard_path, &refs);

        // Add router and shared_experts in dense BF16/FP32 so sanitize_weights builds full layer 0.
        let mut gate_w = Vec::with_capacity(n_experts * hidden);
        for i in 0..(n_experts * hidden) {
            gate_w.push(((i as f32 * 0.17).sin()) * 0.5);
        }
        raw_map.insert(
            "layers.0.ffn.gate.weight".to_string(),
            mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&gate_w, &[n_experts as i32, hidden as i32]),
                mlxcel_core::dtype::BFLOAT16,
            ),
        );
        raw_map.insert(
            "layers.0.ffn.gate.bias".to_string(),
            mlxcel_core::zeros(&[n_experts as i32], mlxcel_core::dtype::FLOAT32),
        );
        for (w_name, r, c) in [("w1", inter, hidden), ("w3", inter, hidden), ("w2", hidden, inter)] {
            raw_map.insert(
                format!("layers.0.ffn.shared_experts.{w_name}.weight"),
                mlxcel_core::astype(
                    &mlxcel_core::full_f32(&[r as i32, c as i32], 0.02, mlxcel_core::dtype::FLOAT32),
                    mlxcel_core::dtype::BFLOAT16,
                ),
            );
        }

        let cfg_json = serde_json::json!({
            "model_type": "deepseek_v41_text",
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "moe_intermediate_size": inter,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "quantization_config": {
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [32, 32],
                "expert_dtype": "fp4"
            }
        });
        let args: super::super::ModelArgs = serde_json::from_value(cfg_json).unwrap();
        let args = args.normalized().unwrap();
        let sanitized = super::super::sanitize::sanitize_weights(&raw_map, &args).unwrap();

        let resident_moe =
            super::super::moe::V41Moe::from_weights(&sanitized, &args, "model.layers.0.mlp")
                .unwrap();

        // Streamed MoE with only 2 slots (< 6 experts!): forces misses/evictions AND wide-prefill grouping!
        let source = V41ExpertSource::open(tmp.path(), 1, n_experts).unwrap();
        let plan = Arc::new(V41ExpertStream {
            source,
            slots: vec![2],
            stats: V41StreamStats::default(),
        });
        let streamed_moe = super::super::moe::V41Moe::from_weights_with_stream(
            &sanitized,
            &args,
            "model.layers.0.mlp",
            0,
            Some(&plan),
        )
        .unwrap();

        // 1) Wide prefill (12 tokens -> touches >2 distinct experts, exercising resident-first group scheduling)
        let mut x_vals = Vec::with_capacity(12 * hidden);
        for i in 0..(12 * hidden) {
            x_vals.push(((i as f32 * 0.31).cos()) * 0.8);
        }
        let x_prefill = mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&x_vals, &[1, 12, hidden as i32]),
            mlxcel_core::dtype::BFLOAT16,
        );
        let y_res = mlxcel_core::astype(&resident_moe.forward(&x_prefill, None), mlxcel_core::dtype::FLOAT32);
        let y_str = mlxcel_core::astype(&streamed_moe.forward(&x_prefill, None), mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&y_res);
        mlxcel_core::eval(&y_str);
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::allclose(&y_res, &y_str, 1e-5, 1e-5)),
            "wide prefill streamed V41Moe must match resident V41Moe"
        );

        // 2) Single-token decode steps (1 token -> top_k = 2 <= 2 slots, exercising fast single-window path + evictions)
        for step in 0..4 {
            let slice = mlxcel_core::utils::slice_axis(&x_prefill, 1, step, step + 1);
            let d_res = mlxcel_core::astype(&resident_moe.forward(&slice, None), mlxcel_core::dtype::FLOAT32);
            let d_str = mlxcel_core::astype(&streamed_moe.forward(&slice, None), mlxcel_core::dtype::FLOAT32);
            mlxcel_core::eval(&d_res);
            mlxcel_core::eval(&d_str);
            assert!(
                mlxcel_core::item_bool(&mlxcel_core::allclose(&d_res, &d_str, 1e-5, 1e-5)),
                "decode step {step} streamed V41Moe must match resident V41Moe"
            );
        }
        assert!(plan.stats.misses.load(Ordering::Relaxed) >= n_experts as u64);
    }
}
