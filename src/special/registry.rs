// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Config-driven & live hot-reloadable registry of reusable attachable adapters
//! and dynamic virtual model profiles (supporting multi-adapter mingling).

use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Supported lightweight attachable module kinds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterKind {
    PleOverlay,
    Rank2Diff,
    PersonaCartridge,
}

/// One named attachable module stored on disk (either dedicated to a single
/// model or shared/mingled across multiple virtual models).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterEntry {
    pub kind: AdapterKind,
    pub path: String,
    #[serde(default)]
    pub description: Option<String>,
    /// Default alpha scale for `rank2_diff` adapters (overridable per profile).
    #[serde(default)]
    pub default_alpha: Option<f32>,
    /// Default CAA steering strength for `persona_cartridge` adapters.
    #[serde(default)]
    pub gamma: Option<f32>,
    /// Default refusal text for 0-token OOS/Jailbreak blocking.
    #[serde(default)]
    pub refusal_text: Option<String>,
}

/// Reference to a Rank-2 diff adapter inside a virtual model profile with its
/// own mixing weight `alpha` (enabling continuous sliding and multi-adapter mingling).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rank2Binding {
    pub name: String,
    #[serde(default = "default_one_f32")]
    pub alpha: f32,
}

fn default_one_f32() -> f32 {
    1.0
}

/// Declarative definition of one virtual model name exposed via `/v1/models`
/// and routed on `/v1/chat/completions` & `/v1/completions`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileSpec {
    #[serde(default)]
    pub description: Option<String>,
    /// Ordered list of `ple_overlay` adapter names (or direct `.ple` file paths)
    /// to mingle in priority order (later entries override earlier ones on row collision).
    #[serde(default)]
    pub ple_overlays: Vec<String>,
    /// List of `rank2_diff` adapters mingled linearly on output projections.
    #[serde(default)]
    pub rank2_adapters: Vec<Rank2Binding>,
    /// Optional `persona_cartridge` adapter name (or direct file path).
    #[serde(default)]
    pub persona_cartridge: Option<String>,
    /// Optional override of `gamma` for the bound persona cartridge.
    #[serde(default)]
    pub persona_gamma: Option<f32>,
    /// Optional override of 0-token refusal message.
    #[serde(default)]
    pub refusal_text: Option<String>,
}

/// Top-level JSON config schema (`special_profiles.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpecialConfigFile {
    /// Reusable attachable weight/activation adapter modules.
    #[serde(default)]
    pub adapters: BTreeMap<String, AdapterEntry>,
    /// Dynamic virtual model profiles (adapter mingling).
    #[serde(default)]
    pub profiles: BTreeMap<String, ProfileSpec>,
}

/// Immutable, pre-resolved runtime snapshot of one virtual model profile.
#[derive(Debug, Clone)]
pub struct ResolvedProfile {
    pub name: String,
    pub revision: u64,
    /// Cache/batch discriminator derived **solely** from attached weight/activation
    /// adapters (`None` when the profile mounts no adapters, allowing full KV
    /// sharing and batching with the base model).
    pub adapter_cache_salt: Option<String>,
    pub spec: ProfileSpec,
    /// Resolved `.ple` overlay file paths in mingle order.
    pub resolved_ple_paths: Vec<PathBuf>,
    /// Resolved `(path, alpha)` pairs for mingled Rank-2 diff adapters.
    pub resolved_rank2: Vec<(PathBuf, f32)>,
    /// Resolved `(path, gamma, refusal_text)` for the Persona Cartridge, if any.
    pub resolved_persona: Option<(PathBuf, f32, String)>,
}

struct RegistryState {
    config: SpecialConfigFile,
    resolved: BTreeMap<String, Arc<ResolvedProfile>>,
}

/// Live hot-reloadable registry of adapters and virtual model profiles.
pub struct SpecialRegistry {
    config_path: RwLock<Option<PathBuf>>,
    revision: AtomicU64,
    state: RwLock<RegistryState>,
}

impl SpecialRegistry {
    pub fn new(config_path: Option<PathBuf>) -> Self {
        Self {
            config_path: RwLock::new(config_path),
            revision: AtomicU64::new(0),
            state: RwLock::new(RegistryState {
                config: SpecialConfigFile::default(),
                resolved: BTreeMap::new(),
            }),
        }
    }

    pub fn config_path(&self) -> Option<PathBuf> {
        self.config_path.read().ok().and_then(|g| g.clone())
    }

    pub fn set_config_path(&self, path: PathBuf) {
        if let Ok(mut g) = self.config_path.write() {
            *g = Some(path);
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// Resolve a virtual model name to its live immutable snapshot, or `None`
    /// if the name refers to the base model.
    pub fn resolve(&self, model_name: &str) -> Option<Arc<ResolvedProfile>> {
        self.state.read().ok()?.resolved.get(model_name).cloned()
    }

    /// List all registered virtual model profiles.
    pub fn list_profiles(&self) -> Vec<Arc<ResolvedProfile>> {
        self.state
            .read()
            .map(|s| s.resolved.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Snapshot the full JSON config for inspection endpoints.
    pub fn config_snapshot(&self) -> SpecialConfigFile {
        self.state
            .read()
            .map(|s| s.config.clone())
            .unwrap_or_default()
    }

    /// Reload config from disk (if a config path is configured and exists),
    /// rebuilding all resolved profiles.
    pub fn reload_from_disk(&self) -> Result<u64> {
        let Some(path) = self.config_path() else {
            return Ok(self.revision());
        };
        if !path.exists() {
            tracing::info!(
                "special profile config {} does not exist yet; starting with empty registry",
                path.display()
            );
            return Ok(self.revision());
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read special profiles config {}", path.display()))?;
        let parsed: SpecialConfigFile = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse special profiles JSON {}", path.display()))?;
        let rev = self.apply_config(parsed)?;
        tracing::info!(
            revision = rev,
            path = %path.display(),
            "reloaded special model profiles"
        );
        Ok(rev)
    }

    /// Register or update a single named adapter, re-resolve all profiles that
    /// reference it, persist to disk (if configured), and bump revision.
    pub fn upsert_adapter(&self, name: String, entry: AdapterEntry) -> Result<u64> {
        let mut cfg = self.config_snapshot();
        cfg.adapters.insert(name, entry);
        let rev = self.apply_config(cfg.clone())?;
        self.persist_if_configured(&cfg)?;
        Ok(rev)
    }

    /// Register or update a virtual model profile (with any mingled adapters),
    /// persist to disk (if configured), and bump revision.
    pub fn upsert_profile(&self, name: String, spec: ProfileSpec) -> Result<u64> {
        let mut cfg = self.config_snapshot();
        cfg.profiles.insert(name, spec);
        let rev = self.apply_config(cfg.clone())?;
        self.persist_if_configured(&cfg)?;
        Ok(rev)
    }

    /// Remove a virtual model profile live.
    pub fn delete_profile(&self, name: &str) -> Result<bool> {
        let mut cfg = self.config_snapshot();
        let removed = cfg.profiles.remove(name).is_some();
        if removed {
            self.apply_config(cfg.clone())?;
            self.persist_if_configured(&cfg)?;
        }
        Ok(removed)
    }

    fn apply_config(&self, config: SpecialConfigFile) -> Result<u64> {
        let rev = self.revision.fetch_add(1, Ordering::AcqRel) + 1;
        let resolved = resolve_all(&config, rev);
        let mut guard = self
            .state
            .write()
            .map_err(|_| anyhow::anyhow!("special registry lock poisoned"))?;
        guard.config = config;
        guard.resolved = resolved;
        Ok(rev)
    }

    fn persist_if_configured(&self, config: &SpecialConfigFile) -> Result<()> {
        let Some(path) = self.config_path() else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        let body = serde_json::to_string_pretty(config)?;
        std::fs::write(&tmp, format!("{body}\n"))?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }
}

fn compute_adapter_cache_salt(
    ple_paths: &[PathBuf],
    rank2: &[(PathBuf, f32)],
    persona: Option<&(PathBuf, f32, String)>,
) -> Option<String> {
    if ple_paths.is_empty() && rank2.is_empty() && persona.is_none() {
        return None;
    }
    let mut hasher = DefaultHasher::new();
    let hash_file_sig = |h: &mut DefaultHasher, p: &PathBuf| {
        p.hash(h);
        if let Ok(meta) = std::fs::metadata(p) {
            meta.len().hash(h);
            if let Ok(mtime) = meta.modified()
                && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
            {
                dur.as_nanos().hash(h);
            }
        }
    };

    "ple".hash(&mut hasher);
    for p in ple_paths {
        hash_file_sig(&mut hasher, p);
    }
    "rank2".hash(&mut hasher);
    for (p, alpha) in rank2 {
        hash_file_sig(&mut hasher, p);
        alpha.to_bits().hash(&mut hasher);
    }
    "persona".hash(&mut hasher);
    if let Some((p, gamma, _)) = persona {
        hash_file_sig(&mut hasher, p);
        gamma.to_bits().hash(&mut hasher);
    }
    Some(format!("adapters:{:016x}", hasher.finish()))
}

fn resolve_all(config: &SpecialConfigFile, revision: u64) -> BTreeMap<String, Arc<ResolvedProfile>> {
    let mut out = BTreeMap::new();
    for (name, spec) in &config.profiles {
        let mut ple_paths = Vec::new();
        for item in &spec.ple_overlays {
            if let Some(entry) = config.adapters.get(item) {
                if entry.kind == AdapterKind::PleOverlay {
                    ple_paths.push(PathBuf::from(&entry.path));
                }
            } else {
                ple_paths.push(PathBuf::from(item));
            }
        }

        let mut rank2 = Vec::new();
        for binding in &spec.rank2_adapters {
            if let Some(entry) = config.adapters.get(&binding.name) {
                if entry.kind == AdapterKind::Rank2Diff {
                    rank2.push((PathBuf::from(&entry.path), binding.alpha));
                }
            } else {
                rank2.push((PathBuf::from(&binding.name), binding.alpha));
            }
        }

        let persona = spec.persona_cartridge.as_ref().map(|item| {
            if let Some(entry) = config.adapters.get(item) {
                let gamma = spec.persona_gamma.or(entry.gamma).unwrap_or(0.35);
                let refusal = spec
                    .refusal_text
                    .clone()
                    .or_else(|| entry.refusal_text.clone())
                    .unwrap_or_else(|| {
                        "죄송합니다. 요청하신 내용은 현재 지정된 페르소나/업무 범위를 벗어납니다."
                            .to_string()
                    });
                (PathBuf::from(&entry.path), gamma, refusal)
            } else {
                let gamma = spec.persona_gamma.unwrap_or(0.35);
                let refusal = spec.refusal_text.clone().unwrap_or_else(|| {
                    "죄송합니다. 요청하신 내용은 현재 지정된 페르소나/업무 범위를 벗어납니다."
                        .to_string()
                });
                (PathBuf::from(item), gamma, refusal)
            }
        });

        let adapter_cache_salt = compute_adapter_cache_salt(&ple_paths, &rank2, persona.as_ref());
        out.insert(
            name.clone(),
            Arc::new(ResolvedProfile {
                name: name.clone(),
                revision,
                adapter_cache_salt,
                spec: spec.clone(),
                resolved_ple_paths: ple_paths,
                resolved_rank2: rank2,
                resolved_persona: persona,
            }),
        );
    }
    out
}
