// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Dynamic model-name profile registry, model-agnostic decoding policies,
//! adapter mingling, and hot-reload runtime.
//!
//! Isolated under `src/special/` to minimize upstream merge surface and allow
//! each feature to be submitted as an independent PR.

pub mod analyze;
pub mod compiler;
pub mod control_graph;
pub mod decoding_policy;
pub mod deepseek_qwen4_engram_graft;
pub mod disk_cache;
pub mod dynamics;
pub mod encoder_probe;
pub mod external_engram;
pub mod finetune;
pub mod gemma4_12b_ngram_lora_port;
pub mod gemma4_ngram_ple;
pub mod heretic_trainer;
pub mod intervene;
pub mod layer_embed;
pub mod micro_compute;
pub mod moderation;
pub mod moe_dormant_expert_lora;
pub mod moe_router;
pub mod monitor;
pub mod ngram_bank;
pub mod param_id;
pub mod persona_cartridge;
pub mod ple_overlay;
pub mod ple_trainer;
pub mod probe_suite;
pub mod pseudo_mhc;
pub mod quality_explorer;
pub mod qwen4_canonical_ple;
pub mod qwen4_compute_reflex_lora;
pub mod thought_boundary_drafter;
pub mod ttl_ontology_engram;
pub mod universal_cross_lingual_ngram;
pub mod universal_reflex_lora;
pub mod universal_zero_retrain_ngram_port;
pub mod rank2_adapter;
pub mod registry;
pub mod routes;
pub mod scanner;
pub mod stats;
pub mod virtual_engram;
pub mod virtual_python_vm;
pub mod vision_tap;
pub mod whitebox_cls_kv_harvester;
pub mod whitebox_deep_ft_scenarios;
pub mod whitebox_minimal_compute_ft;
pub mod whitebox_opd_rsi_diffusion;
pub mod whitebox_probe_jev_ft;

use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

pub use decoding_policy::{DecodingPolicySpec, DualTempSpec, ScriptMaskSpec};
pub use monitor::{MonitorAction, MonitorBinding, MonitorParamEntry, MonitorResult};
pub use param_id::{ModelGeometry, ParamId, ParamPatchOp, ParamPatchSpec};
pub use registry::{
    AdapterEntry, AdapterKind, AdaptiveLoopRule, LayerLoopSpec, ProfileSpec, Rank2Binding,
    ResolvedProfile, SpecialConfigFile, SpecialRegistry, expand_layer_loops,
};

static GLOBAL_REGISTRY: OnceLock<Arc<SpecialRegistry>> = OnceLock::new();

/// Process-wide special profile & decoding-policy registry, initialized lazily
/// from `MLXCEL_SPECIAL_PROFILES` if set (or an empty live-mutable registry).
pub fn global_registry() -> &'static Arc<SpecialRegistry> {
    GLOBAL_REGISTRY.get_or_init(|| {
        let path = std::env::var("MLXCEL_SPECIAL_PROFILES")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from);
        let reg = SpecialRegistry::new(path);
        if let Err(err) = reg.reload_from_disk() {
            tracing::warn!("special profile registry initial load failed: {err}");
        }
        Arc::new(reg)
    })
}

thread_local! {
    static ACTIVE_PROFILE: RefCell<Option<Arc<ResolvedProfile>>> = const { RefCell::new(None) };
    static LAYER_LOOPS_OVERRIDE: RefCell<Option<Arc<Vec<LayerLoopSpec>>>> = const { RefCell::new(None) };
}

/// Bind `profile` as the active special profile on the current worker thread.
pub fn set_active_profile(profile: Option<Arc<ResolvedProfile>>) {
    ACTIVE_PROFILE.with(|slot| {
        *slot.borrow_mut() = profile;
    });
}

/// Read the active special profile on the current worker thread, if any.
pub fn current_profile() -> Option<Arc<ResolvedProfile>> {
    ACTIVE_PROFILE.with(|slot| slot.borrow().clone())
}

/// RAII guard overriding active `layer_loops` on the current thread (used by the
/// in-server Heretic trainer when training an adapter directly for a looped schedule).
pub struct LayerLoopsOverrideGuard {
    prev: Option<Arc<Vec<LayerLoopSpec>>>,
}

impl Drop for LayerLoopsOverrideGuard {
    fn drop(&mut self) {
        LAYER_LOOPS_OVERRIDE.with(|slot| {
            *slot.borrow_mut() = self.prev.take();
        });
    }
}

pub fn enter_layer_loops_override(loops: Option<Arc<Vec<LayerLoopSpec>>>) -> LayerLoopsOverrideGuard {
    let prev = LAYER_LOOPS_OVERRIDE.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), loops));
    LayerLoopsOverrideGuard { prev }
}

/// Return the active thread's declarative `LayerLoopSpec` list, if any.
pub fn active_layer_loop_specs() -> Option<Arc<Vec<LayerLoopSpec>>> {
    let overridden = LAYER_LOOPS_OVERRIDE.with(|slot| slot.borrow().clone());
    if overridden.is_some() {
        return overridden;
    }
    ACTIVE_PROFILE.with(|slot| {
        let borrow = slot.borrow();
        let prof = borrow.as_ref()?;
        if prof.has_layer_loops() {
            Some(Arc::clone(&prof.layer_loops))
        } else {
            None
        }
    })
}

/// Resolve the active dynamic virtual layer schedule for a model with `physical_layers`
/// layers. Returns `None` on unlooped requests (zero allocation fast path).
pub fn active_layer_schedule(physical_layers: usize) -> Option<Vec<usize>> {
    let overridden = LAYER_LOOPS_OVERRIDE.with(|slot| slot.borrow().clone());
    if let Some(specs) = overridden {
        return expand_layer_loops(&specs, physical_layers);
    }
    ACTIVE_PROFILE.with(|slot| {
        let borrow = slot.borrow();
        let prof = borrow.as_ref()?;
        if !prof.has_layer_loops() {
            return None;
        }
        prof.expand_layer_schedule(physical_layers)
    })
}

/// Compare two optional resolved profiles for scheduler batch compatibility.
///
/// Only differences in **weight/activation adapter bindings** (`adapter_cache_salt`)
/// separate forward passes; model-agnostic decoding policies (`dual_temp`,
/// `script_mask`, `default_reasoning_effort`) never split batches or invalidate KV.
pub fn profiles_batch_compatible(
    a: Option<&Arc<ResolvedProfile>>,
    b: Option<&Arc<ResolvedProfile>>,
) -> bool {
    let salt_a = a.and_then(|p| p.adapter_cache_salt.as_deref());
    let salt_b = b.and_then(|p| p.adapter_cache_salt.as_deref());
    salt_a == salt_b
}

/// Lock-free check polled by `BatchScheduler::run` on idle ticks for any native
/// in-server background training or parameter-scanning work.
#[inline]
pub fn has_pending_background_training() -> bool {
    moderation::has_pending_work()
        || scanner::has_pending_work()
        || ple_trainer::has_pending_work()
        || heretic_trainer::has_pending_work()
}

/// Execute one time-sliced micro-tick of native in-server scanning or training
/// (prioritizing interactive moderation & scanner queries, then alternating fairly between
/// Heretic contrast jobs and N-gram PLE jobs when both are queued).
pub fn run_one_background_training_tick(
    model: &crate::LoadedModel,
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static TURN_HERETIC: AtomicBool = AtomicBool::new(false);

    if moderation::has_pending_work() {
        moderation::run_one_tick(model, tokenizer);
        return;
    }

    if scanner::has_pending_work() {
        scanner::run_one_tick(model, tokenizer);
        return;
    }

    let ple = ple_trainer::has_pending_work();
    let her = heretic_trainer::has_pending_work();
    match (ple, her) {
        (true, true) => {
            let pick_her = TURN_HERETIC.fetch_xor(true, Ordering::Relaxed);
            if pick_her {
                heretic_trainer::run_one_tick(model, tokenizer);
            } else {
                ple_trainer::run_one_step(model, tokenizer);
            }
        }
        (true, false) => ple_trainer::run_one_step(model, tokenizer),
        (false, true) => heretic_trainer::run_one_tick(model, tokenizer),
        (false, false) => {}
    }
}

static SPECIAL_REMOTE_AUTO_DISABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn env_flag_truthy(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Auto-disable `/v1/special/*` management routes when binding a non-loopback `--host`
/// without `--api-key` (unless `MLXCEL_ALLOW_REMOTE_SPECIAL_API=1` is explicitly set).
pub fn configure_special_api_for_listener(local_only: bool, has_api_keys: bool, host: &str) {
    use std::sync::atomic::Ordering;
    let auto_disable =
        !local_only && !has_api_keys && !env_flag_truthy("MLXCEL_ALLOW_REMOTE_SPECIAL_API");
    SPECIAL_REMOTE_AUTO_DISABLED.store(auto_disable, Ordering::Release);
    if auto_disable && !env_flag_truthy("MLXCEL_DISABLE_SPECIAL_API") {
        tracing::warn!(
            "/v1/special/* white-box management API is auto-disabled because --host {host:?} is \
             not loopback and no --api-key is configured. Configure --api-key, bind to 127.0.0.1 / \
             localhost, or set MLXCEL_ALLOW_REMOTE_SPECIAL_API=1 to expose it."
        );
    }
}

/// Returns `true` when `MLXCEL_DISABLE_SPECIAL_API=1` is set OR when the listener
/// auto-disabled `/v1/special/*` on an unauthenticated non-loopback interface.
pub fn is_special_api_disabled() -> bool {
    use std::sync::atomic::Ordering;
    env_flag_truthy("MLXCEL_DISABLE_SPECIAL_API")
        || SPECIAL_REMOTE_AUTO_DISABLED.load(Ordering::Acquire)
}

/// Validate a user-supplied adapter or artifact basename (no directory separators,
/// no `..`, no leading `.`, and restricted to `[A-Za-z0-9._-]`).
pub fn sanitize_adapter_basename(raw: &str) -> anyhow::Result<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("adapter_name must not be empty");
    }
    if trimmed.len() > 128 {
        anyhow::bail!("adapter_name exceeds 128 characters");
    }
    if trimmed.starts_with('.') || trimmed.contains("..") {
        anyhow::bail!("invalid adapter_name '{trimmed}': leading '.' and '..' are forbidden");
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        anyhow::bail!(
            "invalid adapter_name '{trimmed}': only ASCII alphanumeric, '_', '-', and '.' are allowed"
        );
    }
    Ok(trimmed)
}

/// Validate a user-supplied output dump file path from `/v1/special/*` endpoints,
/// rejecting `..` parent-directory traversal, NUL bytes, hidden dotfile/dotdir segments
/// (`.ssh`, `.git`, `.env`, etc.), system directories, and paths outside
/// `MLXCEL_SPECIAL_OUTPUT_DIR` when that root is configured.
pub fn validate_special_output_path(raw: &str) -> anyhow::Result<std::path::PathBuf> {
    use std::path::{Component, Path, PathBuf};

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("output path must not be empty");
    }
    if trimmed.contains('\0') {
        anyhow::bail!("output path contains NUL byte");
    }
    let path = Path::new(trimmed);
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                anyhow::bail!("path traversal ('..') is forbidden in special output path '{trimmed}'");
            }
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s.starts_with('.') {
                    anyhow::bail!(
                        "hidden dotfile/dotdir segment '{s}' is forbidden in special output path"
                    );
                }
            }
            _ => {}
        }
    }

    let resolved: PathBuf = if path.is_absolute() {
        path.to_path_buf()
    } else if path.parent().is_none_or(|p| p.as_os_str().is_empty()) {
        finetune::adapters_output_dir().join(path)
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };

    const FORBIDDEN_PREFIXES: &[&str] = &[
        "/etc", "/bin", "/sbin", "/usr", "/System", "/Library", "/boot", "/proc", "/sys", "/dev",
        "/root", "/private/etc",
    ];
    let resolved_str = resolved.to_string_lossy();
    for prefix in FORBIDDEN_PREFIXES {
        if resolved_str == *prefix
            || resolved_str
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('/'))
        {
            anyhow::bail!("writing under system directory '{prefix}' is forbidden");
        }
    }

    if let Ok(allowed_root) = std::env::var("MLXCEL_SPECIAL_OUTPUT_DIR") {
        let root_trim = allowed_root.trim();
        if !root_trim.is_empty() {
            let root = std::fs::canonicalize(root_trim)
                .unwrap_or_else(|_| PathBuf::from(root_trim));
            let check_parent = resolved
                .parent()
                .and_then(|p| std::fs::canonicalize(p).ok())
                .unwrap_or_else(|| {
                    resolved
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .to_path_buf()
                });
            if !check_parent.starts_with(&root) {
                anyhow::bail!(
                    "output path '{}' is outside configured MLXCEL_SPECIAL_OUTPUT_DIR '{}'",
                    resolved.display(),
                    root.display()
                );
            }
        }
    }

    Ok(resolved)
}

#[cfg(test)]
mod path_security_tests {
    use super::{sanitize_adapter_basename, validate_special_output_path};

    #[test]
    fn rejects_traversal_and_separators_in_adapter_basename() {
        assert!(sanitize_adapter_basename("clean_adapter-v1.2").is_ok());
        assert!(sanitize_adapter_basename("").is_err());
        assert!(sanitize_adapter_basename("../escape").is_err());
        assert!(sanitize_adapter_basename("a/../b").is_err());
        assert!(sanitize_adapter_basename("sub/name").is_err());
        assert!(sanitize_adapter_basename("sub\\name").is_err());
        assert!(sanitize_adapter_basename(".hidden").is_err());
    }

    #[test]
    fn rejects_parent_traversal_dotfiles_and_system_dirs_in_output_paths() {
        assert!(validate_special_output_path("/tmp/mlxcel_probe_out.bin").is_ok());
        assert!(validate_special_output_path("probe_dump.bin").is_ok());
        assert!(validate_special_output_path("../escape.bin").is_err());
        assert!(validate_special_output_path("/tmp/../etc/passwd").is_err());
        assert!(validate_special_output_path("/tmp/.ssh/authorized_keys").is_err());
        assert!(validate_special_output_path("/etc/hosts").is_err());
        assert!(validate_special_output_path("/usr/local/bin/pwn").is_err());
    }
}
