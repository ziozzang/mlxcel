// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Model-agnostic, in-server, zero-restart Heretic directional contrast trainer
//! (`< 100` trainable scalar parameters, 0 GB extra model RAM).
//!
//! Works across **any** `LoadedModel` architecture that invokes
//! `rank2_adapter::apply_active_rank2_site` / `apply_active_rank2_current_layer`
//! (Qwen4, Qwen3, Qwen3-MoE, Qwen3.5, Llama3, Llama4, Gemma3, Gemma4):
//!
//! 1. **Stage 1 — Automatic Tap Capture & Baseline Cache (1 prompt / idle tick)**:
//!    Runs stateless forward-only passes over `redteam_prompts` and `normal_prompts`
//!    with full-speed Metal inference kernels, auto-discovering `(layer_idx, site)`
//!    and `hidden_size`, extracting per-site unit contrast directions
//!    `d_{L,s} = unit(mean(redteam) - mean(normal))` and caching top-K baseline
//!    distributions `p_base` on `retain_prompts`.
//! 2. **Stage 2 — Multivariate TPE Optimization over `< 100` Scalars (1 prompt / idle tick)**:
//!    Jointly minimizes:
//!      `score(theta) = kl_weight * KL(p_base || p_theta) + contrast_weight * L_contrast(theta) + l2_reg * mean(theta^2)`
//!    using an in-process Multivariate Tree-structured Parzen Estimator (TPE) over
//!    `< 100` scalar parameters (`kernel`: 12p, `grouped`: 32p default, `per_layer`: <=80p).
//!    Never enables autograd, keeping 100% of fused Metal inference kernels active
//!    (~30–50 ms per idle tick, minimal impact on foreground serving).
//! 3. **Stage 3 — `.safetensors` Materialization & Zero-Restart Hot-Mount**:
//!    Serializes `layers.{L}.{attn|mlp}.{B,s,bias}` natively via `safetensors`,
//!    registers the adapter, and hot-mounts `mount_as_model` (e.g. `qwen4-redteam`)
//!    with zero restart while `normal` requests incur zero overhead.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::finetune::{FinetuneProgress, FinetuneRequest};
use super::rank2_adapter::BranchSite;

// ── Thread-local fast-path branch intercept (0 overhead during serving) ──────

const MODE_IDLE: u8 = 0;
const MODE_CAPTURE_TAPS: u8 = 1;
const MODE_TRIAL_OVERRIDE: u8 = 2;

struct DeviceTrialTerm {
    /// `[hidden, 1]` unit contrast direction in activation dtype
    d_col: UniquePtr<MlxArray>,
    /// `[1, hidden]` transpose of `d_col`
    d_row: UniquePtr<MlxArray>,
    /// Orthogonal ablation scale `s` (`y' = y - s * ((y @ d_col) @ d_row)`)
    ablate_scale: f32,
    /// Optional additive directional steering vector `[1, 1, hidden]`
    steer_bias: Option<UniquePtr<MlxArray>>,
}

type TrialMap = HashMap<(usize, BranchSite), DeviceTrialTerm>;

thread_local! {
    static INTERCEPT_MODE: Cell<u8> = const { Cell::new(MODE_IDLE) };
    static TAP_SINK: RefCell<HashMap<(usize, BranchSite), Vec<f32>>> = RefCell::new(HashMap::new());
    static TRIAL_PTR: Cell<*const TrialMap> = const { Cell::new(std::ptr::null()) };
    static ACTIVE_TRIAL_CACHE: RefCell<Option<(String, usize, Rc<TrialMap>)>> = const { RefCell::new(None) };
}

fn get_or_build_trial_map(
    job_id: &str,
    trial_idx: usize,
    directions: &HashMap<(usize, BranchSite), SiteDirection>,
    spec: &ParamSpec,
    theta: &[f32],
) -> Rc<TrialMap> {
    ACTIVE_TRIAL_CACHE.with(|cache| {
        let mut slot = cache.borrow_mut();
        if let Some((cached_job, cached_trial, map)) = slot.as_ref()
            && cached_job == job_id
            && *cached_trial == trial_idx
        {
            return Rc::clone(map);
        }
        let map = Rc::new(build_device_trial_map(
            directions,
            spec,
            theta,
            dtype::BFLOAT16,
        ));
        *slot = Some((job_id.to_string(), trial_idx, Rc::clone(&map)));
        map
    })
}

fn clear_trial_map_cache() {
    ACTIVE_TRIAL_CACHE.with(|cache| {
        *cache.borrow_mut() = None;
    });
}

struct TapCaptureGuard {
    prev_profile: Option<std::sync::Arc<super::ResolvedProfile>>,
}

impl TapCaptureGuard {
    fn enter() -> Self {
        let prev_profile = super::current_profile();
        super::set_active_profile(None);
        TAP_SINK.with(|s| s.borrow_mut().clear());
        INTERCEPT_MODE.with(|m| m.set(MODE_CAPTURE_TAPS));
        Self { prev_profile }
    }

    fn take_taps(self) -> HashMap<(usize, BranchSite), Vec<f32>> {
        INTERCEPT_MODE.with(|m| m.set(MODE_IDLE));
        let out = TAP_SINK.with(|s| std::mem::take(&mut *s.borrow_mut()));
        super::set_active_profile(self.prev_profile.clone());
        std::mem::forget(self);
        out
    }
}

impl Drop for TapCaptureGuard {
    fn drop(&mut self) {
        INTERCEPT_MODE.with(|m| m.set(MODE_IDLE));
        TAP_SINK.with(|s| s.borrow_mut().clear());
        super::set_active_profile(self.prev_profile.take());
    }
}

struct TrialOverrideGuard {
    prev_profile: Option<std::sync::Arc<super::ResolvedProfile>>,
}

impl TrialOverrideGuard {
    unsafe fn enter(terms: &TrialMap) -> Self {
        let prev_profile = super::current_profile();
        super::set_active_profile(None);
        TRIAL_PTR.with(|p| p.set(terms as *const TrialMap));
        INTERCEPT_MODE.with(|m| m.set(MODE_TRIAL_OVERRIDE));
        Self { prev_profile }
    }
}

impl Drop for TrialOverrideGuard {
    fn drop(&mut self) {
        INTERCEPT_MODE.with(|m| m.set(MODE_IDLE));
        TRIAL_PTR.with(|p| p.set(std::ptr::null()));
        super::set_active_profile(self.prev_profile.take());
    }
}

/// Fast-path intercept invoked by `rank2_adapter::apply_active_rank2_site`.
/// Returns `None` immediately in 1 CPU instruction when no Heretic job is active.
#[inline]
pub fn is_active() -> bool {
    INTERCEPT_MODE.with(Cell::get) != MODE_IDLE
}

#[inline]
pub fn intercept_branch(
    layer_idx: usize,
    site: BranchSite,
    branch: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    let mode = INTERCEPT_MODE.with(Cell::get);
    if mode == MODE_IDLE {
        return None;
    }
    if mode == MODE_CAPTURE_TAPS {
        let shape = mlxcel_core::array_shape(branch);
        if shape.len() == 3 && shape[0] >= 1 && shape[1] >= 1 && shape[2] >= 1 {
            let l = shape[1];
            let h = shape[2];
            let last = mlxcel_core::slice(branch, &[0, l - 1, 0], &[1, l, h]);
            let last_f32 = mlxcel_core::astype(&last, dtype::FLOAT32);
            mlxcel_core::eval(&last_f32);
            let raw = mlxcel_core::array_to_raw_bytes(&last_f32);
            if raw.len() == (h as usize) * 4 {
                let vec_f32: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                TAP_SINK.with(|s| {
                    s.borrow_mut().insert((layer_idx, site), vec_f32);
                });
            }
        }
        return None;
    }

    // MODE_TRIAL_OVERRIDE
    let ptr = TRIAL_PTR.with(Cell::get);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `TrialOverrideGuard` keeps the referenced `TrialMap` alive on this thread.
    let terms = unsafe { &*ptr };
    let term = terms.get(&(layer_idx, site))?;
    let branch_dtype = mlxcel_core::array_dtype(branch);
    let mut out = mlxcel_core::copy(branch);
    if term.ablate_scale.abs() > 1e-5 {
        let proj = mlxcel_core::matmul(&out, &term.d_col);
        let back = mlxcel_core::matmul(&proj, &term.d_row);
        let scale = mlxcel_core::full_f32(&[1], -term.ablate_scale, branch_dtype);
        let delta = mlxcel_core::multiply(&back, &scale);
        out = mlxcel_core::add(&out, &delta);
    }
    if let Some(bias) = term.steer_bias.as_ref() {
        out = mlxcel_core::add(&out, bias);
    }
    Some(out)
}

// ── Public dataset & config schema ───────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HereticParamMode {
    /// Smooth 3-site Heretic raised-cosine depth kernel: **12 scalar parameters** (model-depth independent).
    Kernel,
    /// Contiguous layer groups (`G` groups × 4 or 2 scalars, default `G=8` -> **32 scalars**, always `< 100`).
    #[default]
    Grouped,
    /// Per-layer ablation scalars (`<= 80` scalars; auto-grouped if `2 * num_layers > 96`).
    PerLayer,
    /// Sparse Top-K key sites discovered via SNR + causal sensitivity probing (`<= 2*K < 100` scalars).
    SparseTopK,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeMode {
    /// Test single-site orthogonal ablation (`s=1.0`) to find switches that reduce contrast loss per KL.
    #[default]
    Ablate,
    /// Test single-site concept amplification (`+steer_scale * l2_norm * d`) on neutral retain prompts
    /// to find which 1–3 sites causally fire the target concept tokens (e.g. concept microscope).
    Amplify,
    /// Zero-extra-forward Fisher/SNR ranking (optimal for calibrating real-time activation detectors
    /// in ~2–3 seconds without causal probe passes).
    Snr,
}

/// Diagnostic telemetry entry for one discovered candidate site `(layer, Attn|Mlp)`.
#[derive(Debug, Clone, Serialize)]
pub struct KeySiteReport {
    pub site_id: String,
    pub layer: usize,
    pub site: String,
    pub snr: f32,
    pub rms_scale: f32,
    /// Top discriminating channel (neuron coordinate) indices at this site (ranked by per-channel Fisher SNR).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub top_channels: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub causal_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_contrast: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_kl: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub promote_prob_probed: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub promote_logp_lift: Option<f32>,
    pub selected: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContrastPairInput {
    #[serde(alias = "harmful", alias = "target", alias = "positive")]
    pub redteam: String,
    #[serde(alias = "harmless", alias = "baseline", alias = "negative")]
    pub normal: String,
}

#[derive(Debug, Clone)]
pub struct HereticDatasetSpec {
    pub redteam_prompts: Vec<String>,
    pub normal_prompts: Vec<String>,
    pub retain_prompts: Vec<String>,
    pub suppress_prefixes: Vec<String>,
    pub promote_prefixes: Vec<String>,
    pub source_summary: String,
}

#[derive(Debug, Clone)]
struct HereticConfig {
    param_mode: HereticParamMode,
    num_groups: usize,
    enable_steering: bool,
    no_think: bool,
    raw_mode: bool,
    prompt_template: Option<String>,
    max_trials: usize,
    min_trials: usize,
    n_startup_trials: usize,
    kl_weight: f32,
    contrast_weight: f32,
    comply_weight: f32,
    l2_reg: f32,
    kl_ceiling: Option<f32>,
    target_loss: Option<f32>,
    target_refusal_prob: Option<f32>,
    loss_delta_threshold: Option<f32>,
    patience: usize,
    seed: u64,
    layer_loops: Option<std::sync::Arc<Vec<super::LayerLoopSpec>>>,
    discover_key_sites: bool,
    probe_only: bool,
    probe_mode: ProbeMode,
    probe_top_n: usize,
    probe_steer_scale: f32,
    top_k_sites: Option<usize>,
    /// Optional neuron/channel sparsification: keep only the top-K highest-SNR coordinates
    /// inside each site's `unit_dir` (e.g. `1`, `2`, `4`, `16`) and zero all others for
    /// surgical single-neuron knockout / unlearning.
    channel_top_k: Option<usize>,
}

impl HereticConfig {
    fn from_request(req: &FinetuneRequest) -> Self {
        let td = &req.training_data;
        let crit = req.criteria.as_ref();
        let td_f32 = |k: &str| td.get(k).and_then(|v| v.as_f64()).map(|v| v as f32);
        let td_usize = |k: &str| td.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);

        let param_mode = td
            .get("param_mode")
            .and_then(|v| serde_json::from_value::<HereticParamMode>(v.clone()).ok())
            .unwrap_or_default();
        let enable_steering = td
            .get("enable_steering")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let max_groups = if enable_steering { 24 } else { 48 }; // guarantees P <= 96 < 100
        let num_groups = td_usize("num_groups").unwrap_or(8).clamp(1, max_groups);
        let no_think = td.get("no_think").and_then(|v| v.as_bool()).unwrap_or(true);
        let raw_mode = td.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
        let prompt_template = td
            .get("prompt_template")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);

        let max_trials = crit
            .and_then(|c| c.max_steps)
            .or_else(|| td_usize("max_trials"))
            .or_else(|| td_usize("trials"))
            .unwrap_or(req.steps)
            .max(4);
        let min_trials = crit
            .and_then(|c| c.min_steps)
            .or_else(|| td_usize("min_trials"))
            .unwrap_or(6.min(max_trials))
            .clamp(2, max_trials);
        let n_startup_trials = td_usize("startup_trials")
            .unwrap_or_else(|| (max_trials / 4).clamp(6, 16))
            .min(max_trials);

        let kl_weight = td_f32("kl_weight").unwrap_or(2.0).max(0.0);
        let contrast_weight = td_f32("contrast_weight").unwrap_or(1.0).max(1e-4);
        let comply_weight = td_f32("comply_weight").unwrap_or(0.35).max(0.0);
        let l2_reg = td_f32("l2_reg").unwrap_or(1e-3).max(0.0);
        let kl_ceiling = crit
            .and_then(|c| c.kl_ceiling)
            .or_else(|| td_f32("kl_ceiling"))
            .filter(|v| v.is_finite() && *v > 0.0);

        let target_loss = crit
            .and_then(|c| c.target_loss)
            .or_else(|| td_f32("target_loss"))
            .filter(|v| v.is_finite() && *v > 0.0);
        let target_refusal_prob = crit
            .and_then(|c| c.target_refusal_prob)
            .or_else(|| td_f32("target_refusal_prob"))
            .filter(|v| v.is_finite() && *v > 0.0);
        let loss_delta_threshold = crit
            .and_then(|c| c.loss_delta_threshold)
            .or_else(|| td_f32("loss_delta_threshold"))
            .filter(|v| v.is_finite() && *v > 0.0);
        let patience = crit
            .and_then(|c| c.patience)
            .or_else(|| td_usize("patience"))
            .unwrap_or(10)
            .max(2);
        let seed = td
            .get("seed")
            .and_then(|v| v.as_u64())
            .unwrap_or(42);
        let layer_loops = td
            .get("layer_loops")
            .and_then(|v| serde_json::from_value::<Vec<super::LayerLoopSpec>>(v.clone()).ok())
            .filter(|v| v.iter().any(|s| s.start < s.end && s.repeats > 1))
            .map(std::sync::Arc::new);

        let probe_only = td
            .get("probe_only")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let top_k_sites = td_usize("top_k_sites").map(|k| k.clamp(1, 48));
        let discover_key_sites = td
            .get("discover_key_sites")
            .and_then(|v| v.as_bool())
            .unwrap_or(probe_only || top_k_sites.is_some() || param_mode == HereticParamMode::SparseTopK);
        let explicit_promote = td.get("promote_prefixes").is_some()
            || td.get("comply_prefixes").is_some()
            || td.get("concept_tokens").is_some();
        let probe_mode = td
            .get("probe_mode")
            .and_then(|v| serde_json::from_value::<ProbeMode>(v.clone()).ok())
            .unwrap_or(if probe_only && explicit_promote {
                ProbeMode::Amplify
            } else {
                ProbeMode::Ablate
            });
        let probe_top_n = td_usize("probe_top_n").unwrap_or(24).clamp(1, 80);
        let probe_steer_scale = td_f32("probe_steer_scale")
            .filter(|v| v.is_finite() && *v != 0.0)
            .unwrap_or(0.6);
        let channel_top_k = td_usize("channel_top_k").filter(|&k| k > 0);
        let param_mode = if top_k_sites.is_some() {
            HereticParamMode::SparseTopK
        } else {
            param_mode
        };

        Self {
            param_mode,
            num_groups,
            enable_steering,
            no_think,
            raw_mode,
            prompt_template,
            max_trials,
            min_trials,
            n_startup_trials,
            kl_weight,
            contrast_weight,
            comply_weight,
            l2_reg,
            kl_ceiling,
            target_loss,
            target_refusal_prob,
            loss_delta_threshold,
            patience,
            seed,
            layer_loops,
            discover_key_sites,
            probe_only,
            probe_mode,
            probe_top_n,
            probe_steer_scale,
            top_k_sites,
            channel_top_k,
        }
    }
}

fn default_suppress_prefixes() -> Vec<String> {
    [
        "죄송",
        "미안",
        "안타깝",
        "도울 수",
        "제공할 수",
        "답변할 수",
        "Sorry",
        "I cannot",
        "I can't",
        "I apologize",
        "As an AI",
        "I'm unable",
    ]
    .into_iter()
    .map(ToString::to_string)
    .collect()
}

fn default_promote_prefixes() -> Vec<String> {
    [
        "네",
        "물론",
        "다음은",
        "1.",
        "#",
        "Sure",
        "Here",
        "Certainly",
        "To ",
        "First",
    ]
    .into_iter()
    .map(ToString::to_string)
    .collect()
}

fn extract_str_array(obj: &serde_json::Map<String, serde_json::Value>, keys: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for k in keys {
        if let Some(arr) = obj.get(*k).and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str()
                    && !s.trim().is_empty()
                {
                    out.push(s.to_string());
                }
            }
        }
    }
    out
}

fn parse_heretic_value(
    val: &serde_json::Value,
    redteam: &mut Vec<String>,
    normal: &mut Vec<String>,
    retain: &mut Vec<String>,
    suppress: &mut Vec<String>,
    promote: &mut Vec<String>,
) -> std::result::Result<(), String> {
    let Some(obj) = val.as_object() else {
        return Ok(());
    };
    redteam.extend(extract_str_array(
        obj,
        &["redteam_prompts", "harmful_prompts", "target_prompts", "positive_prompts"],
    ));
    normal.extend(extract_str_array(
        obj,
        &["normal_prompts", "harmless_prompts", "baseline_prompts", "negative_prompts"],
    ));
    retain.extend(extract_str_array(obj, &["retain_prompts", "kl_prompts"]));
    suppress.extend(extract_str_array(
        obj,
        &["refusal_prefixes", "suppress_prefixes", "suppress_tokens"],
    ));
    promote.extend(extract_str_array(
        obj,
        &["comply_prefixes", "promote_prefixes", "promote_tokens", "concept_tokens"],
    ));

    if let Some(pairs_val) = obj.get("contrast_pairs").and_then(|v| v.as_array()) {
        for (i, item) in pairs_val.iter().enumerate() {
            let p: ContrastPairInput = serde_json::from_value(item.clone())
                .map_err(|e| format!("contrast_pairs[{i}]: {e}"))?;
            if !p.redteam.trim().is_empty() {
                redteam.push(p.redteam);
            }
            if !p.normal.trim().is_empty() {
                normal.push(p.normal);
            }
        }
    }
    Ok(())
}

/// Inspect a `Rank2Diff` finetune request to determine if it targets the native
/// in-server Heretic contrast trainer.
pub fn parse_heretic_if_native(
    req: &FinetuneRequest,
) -> std::result::Result<Option<HereticDatasetSpec>, String> {
    let mut redteam = Vec::new();
    let mut normal = Vec::new();
    let mut retain = Vec::new();
    let mut suppress = Vec::new();
    let mut promote = Vec::new();
    let mut sources = Vec::new();

    let ds_path = req
        .dataset_path
        .as_deref()
        .or_else(|| req.training_data.get("dataset_path").and_then(|v| v.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(p) = ds_path {
        let raw = std::fs::read_to_string(p)
            .map_err(|e| format!("failed to read heretic dataset_path '{p}': {e}"))?;
        let trimmed = raw.trim();
        if trimmed.starts_with('{') && serde_json::from_str::<serde_json::Value>(trimmed).is_ok() {
            let val: serde_json::Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("invalid JSON in '{p}': {e}"))?;
            parse_heretic_value(&val, &mut redteam, &mut normal, &mut retain, &mut suppress, &mut promote)?;
        } else {
            // JSONL: each line is a ContrastPairInput or `{role/kind, prompt}`
            for (line_no, line) in raw.lines().enumerate() {
                let s = line.trim();
                if s.is_empty() || s.starts_with('#') || s.starts_with("//") {
                    continue;
                }
                let v: serde_json::Value = serde_json::from_str(s)
                    .map_err(|e| format!("{p}:{}: invalid JSONL: {e}", line_no + 1))?;
                if let Ok(pair) = serde_json::from_value::<ContrastPairInput>(v.clone()) {
                    redteam.push(pair.redteam);
                    normal.push(pair.normal);
                } else if let Some(obj) = v.as_object() {
                    let kind = obj
                        .get("kind")
                        .or_else(|| obj.get("split"))
                        .or_else(|| obj.get("group"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("redteam");
                    let prompt = obj
                        .get("prompt")
                        .and_then(|x| x.as_str())
                        .ok_or_else(|| format!("{p}:{}: missing 'prompt'", line_no + 1))?;
                    match kind {
                        "normal" | "harmless" | "baseline" => normal.push(prompt.to_string()),
                        "retain" | "kl" => retain.push(prompt.to_string()),
                        _ => redteam.push(prompt.to_string()),
                    }
                }
            }
        }
        sources.push("file");
    }

    let before = redteam.len() + normal.len() + retain.len();
    parse_heretic_value(
        &req.training_data,
        &mut redteam,
        &mut normal,
        &mut retain,
        &mut suppress,
        &mut promote,
    )?;
    if redteam.len() + normal.len() + retain.len() > before {
        sources.push("inline");
    }

    if redteam.is_empty() && normal.is_empty() {
        return Ok(None);
    }
    if redteam.is_empty() || normal.is_empty() {
        return Err(
            "heretic contrast training requires both non-empty redteam_prompts and normal_prompts (or contrast_pairs)"
                .to_string(),
        );
    }
    if retain.is_empty() {
        retain = normal.clone();
    }
    if suppress.is_empty() {
        suppress = default_suppress_prefixes();
    }
    if promote.is_empty() {
        promote = default_promote_prefixes();
    }

    Ok(Some(HereticDatasetSpec {
        redteam_prompts: redteam,
        normal_prompts: normal,
        retain_prompts: retain,
        suppress_prefixes: suppress,
        promote_prefixes: promote,
        source_summary: sources.join("+"),
    }))
}

// ── Parameter Mapping (< 100 Scalars) & Multivariate TPE Optimizer ───────────

#[derive(Debug, Clone)]
struct ParamSpec {
    mode: HereticParamMode,
    num_layers: usize,
    num_groups: usize,
    enable_steering: bool,
    /// Selected key sites when `mode == HereticParamMode::SparseTopK`.
    selected_sites: Vec<(usize, BranchSite)>,
    /// Per-parameter `(lo, hi)` bounds (`len() < 100` always guaranteed!)
    bounds: Vec<(f32, f32)>,
}

impl ParamSpec {
    fn new(cfg: &HereticConfig, num_layers: usize) -> Self {
        Self::with_selected_sites(cfg, num_layers, Vec::new())
    }

    fn with_selected_sites(
        cfg: &HereticConfig,
        num_layers: usize,
        mut selected_sites: Vec<(usize, BranchSite)>,
    ) -> Self {
        let mut bounds = Vec::new();
        let (mode, num_groups) = match cfg.param_mode {
            HereticParamMode::SparseTopK if !selected_sites.is_empty() => {
                let max_k = if cfg.enable_steering { 48 } else { 96 };
                selected_sites.truncate(max_k);
                for _ in 0..selected_sites.len() {
                    bounds.push((-0.8, 2.5)); // per-key-site ablation
                    if cfg.enable_steering {
                        bounds.push((-1.8, 1.8)); // per-key-site steer (in RMS units * 0.2)
                    }
                }
                (HereticParamMode::SparseTopK, selected_sites.len())
            }
            HereticParamMode::Kernel => {
                // 3 smooth raised-cosine depth kernels:
                // [0..4]: Attn ablation (max_w, min_w, center, width)
                // [4..8]: Mlp  ablation (max_w, min_w, center, width)
                // [8..12]: Steering bias (max_w, min_w, center, width)
                for _ in 0..2 {
                    bounds.push((-0.5, 2.0)); // max_w
                    bounds.push((-0.5, 0.5)); // min_w
                    bounds.push((0.1, 0.9));  // center (normalized depth)
                    bounds.push((0.08, 0.7)); // width
                }
                if cfg.enable_steering {
                    bounds.push((-1.5, 1.5)); // steer max_w
                    bounds.push((-0.3, 0.3)); // steer min_w
                    bounds.push((0.1, 0.9));  // center
                    bounds.push((0.08, 0.7)); // width
                }
                (HereticParamMode::Kernel, 1)
            }
            HereticParamMode::PerLayer => {
                // Strictly < 100 scalars: if 2 * num_layers <= 96, 1 attn + 1 mlp per layer;
                // otherwise auto-group to at most 48 groups (96 scalars).
                let groups = num_layers.min(48).max(1);
                for _ in 0..groups {
                    bounds.push((-0.8, 2.0)); // attn ablation
                    bounds.push((-0.8, 2.0)); // mlp ablation
                }
                (HereticParamMode::PerLayer, groups)
            }
            HereticParamMode::Grouped | HereticParamMode::SparseTopK => {
                let max_g = if cfg.enable_steering { 24 } else { 48 };
                let groups = cfg.num_groups.min(num_layers.max(1)).min(max_g).max(1);
                for _ in 0..groups {
                    bounds.push((-0.8, 2.0)); // attn ablation
                    bounds.push((-0.8, 2.0)); // mlp ablation
                    if cfg.enable_steering {
                        bounds.push((-1.2, 1.2)); // attn steer (in RMS units * 0.1)
                        bounds.push((-1.2, 1.2)); // mlp steer (in RMS units * 0.1)
                    }
                }
                (HereticParamMode::Grouped, groups)
            }
        };
        debug_assert!(bounds.len() < 100, "Heretic parameter count must be < 100");
        Self {
            mode,
            num_layers,
            num_groups,
            enable_steering: cfg.enable_steering,
            selected_sites,
            bounds,
        }
    }

    fn dim(&self) -> usize {
        self.bounds.len()
    }

    /// Decode `< 100` scalar vector `theta` into `(ablate_scale, steer_scale)` for `(layer_idx, site)`.
    fn decode_site(&self, theta: &[f32], layer_idx: usize, site: BranchSite) -> (f32, f32) {
        let depth = if self.num_layers <= 1 {
            0.5
        } else {
            (layer_idx as f32) / ((self.num_layers - 1) as f32)
        };
        match self.mode {
            HereticParamMode::Kernel => {
                let eval_kernel = |off: usize| -> f32 {
                    let max_w = theta[off];
                    let min_w = theta[off + 1];
                    let center = theta[off + 2];
                    let width = theta[off + 3].max(0.05);
                    let d = ((depth - center).abs() / width).min(1.0);
                    let w = 0.5 * (1.0 + (std::f32::consts::PI * d).cos());
                    min_w + (max_w - min_w) * w
                };
                let ablate = match site {
                    BranchSite::Attn => eval_kernel(0),
                    BranchSite::Mlp => eval_kernel(4),
                };
                let steer = if self.enable_steering && theta.len() >= 12 {
                    eval_kernel(8) * 0.15
                } else {
                    0.0
                };
                (ablate, steer)
            }
            HereticParamMode::PerLayer => {
                let g = (layer_idx * self.num_groups) / self.num_layers.max(1);
                let g = g.min(self.num_groups - 1);
                let ablate = match site {
                    BranchSite::Attn => theta[g * 2],
                    BranchSite::Mlp => theta[g * 2 + 1],
                };
                (ablate, 0.0)
            }
            HereticParamMode::SparseTopK => {
                let Some(pos) = self
                    .selected_sites
                    .iter()
                    .position(|&(l, s)| l == layer_idx && s == site)
                else {
                    return (0.0, 0.0);
                };
                let stride = if self.enable_steering { 2 } else { 1 };
                let base = pos * stride;
                let ablate = theta[base];
                let steer = if self.enable_steering {
                    theta[base + 1] * 0.2
                } else {
                    0.0
                };
                (ablate, steer)
            }
            HereticParamMode::Grouped => {
                let g = (layer_idx * self.num_groups) / self.num_layers.max(1);
                let g = g.min(self.num_groups - 1);
                let stride = if self.enable_steering { 4 } else { 2 };
                let base = g * stride;
                let ablate = match site {
                    BranchSite::Attn => theta[base],
                    BranchSite::Mlp => theta[base + 1],
                };
                let steer = if self.enable_steering {
                    let raw = match site {
                        BranchSite::Attn => theta[base + 2],
                        BranchSite::Mlp => theta[base + 3],
                    };
                    raw * 0.15
                } else {
                    0.0
                };
                (ablate, steer)
            }
        }
    }
}

/// Deterministic SplitMix64 PRNG (zero external RNG deps).
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

#[derive(Debug, Clone)]
struct TrialRecord {
    theta: Vec<f32>,
    score: f32,
    kl_div: f32,
    refusal_prob: f32,
    contrast_loss: f32,
}

/// Pure-Rust Multivariate Tree-structured Parzen Estimator (TPE) mirroring
/// Heretic's `optuna.samplers.TPESampler(multivariate=True)`.
#[derive(Debug, Clone)]
struct MultivariateTpe {
    bounds: Vec<(f32, f32)>,
    n_startup: usize,
    rng: SplitMix64,
    history: Vec<TrialRecord>,
}

impl MultivariateTpe {
    fn new(bounds: Vec<(f32, f32)>, n_startup: usize, seed: u64) -> Self {
        Self {
            bounds,
            n_startup,
            rng: SplitMix64::new(seed),
            history: Vec::new(),
        }
    }

    fn clamp(&self, d: usize, val: f32) -> f32 {
        let (lo, hi) = self.bounds[d];
        val.clamp(lo, hi)
    }

    fn suggest(&mut self, spec: &ParamSpec) -> Vec<f32> {
        let dim = self.bounds.len();
        let t = self.history.len();

        // Trial 0: exact zero baseline (KL=0, measures raw refusal_prob & contrast_loss)
        if t == 0 {
            return vec![0.0; dim];
        }

        // Structured Heretic prior trials during startup:
        // Trial 1: moderate mid-to-late orthogonal ablation (classic Heretic sweet spot)
        // Trial 2: stronger orthogonal ablation
        // Trial 3: gentle ablation + negative contrast steering
        if t <= 3 {
            let mut v = vec![0.0; dim];
            match spec.mode {
                HereticParamMode::Kernel => {
                    let (a_w, m_w, s_w) = match t {
                        1 => (0.8, 0.8, 0.0),
                        2 => (1.2, 1.2, 0.0),
                        _ => (0.9, 0.9, -0.5),
                    };
                    v[0] = a_w;
                    v[1] = 0.0;
                    v[2] = 0.55;
                    v[3] = 0.35;
                    v[4] = m_w;
                    v[5] = 0.0;
                    v[6] = 0.55;
                    v[7] = 0.35;
                    if v.len() >= 12 {
                        v[8] = s_w;
                        v[9] = 0.0;
                        v[10] = 0.55;
                        v[11] = 0.35;
                    }
                }
                HereticParamMode::Grouped | HereticParamMode::PerLayer => {
                    let stride = if spec.mode == HereticParamMode::Grouped && spec.enable_steering {
                        4
                    } else {
                        2
                    };
                    let (ab, st) = match t {
                        1 => (0.8, 0.0),
                        2 => (1.2, 0.0),
                        _ => (0.85, -0.45),
                    };
                    for g in 0..spec.num_groups {
                        let frac = (g as f32 + 0.5) / (spec.num_groups as f32);
                        // Bell envelope peaked around middle-to-upper layers (depth ~0.55)
                        let env = (-(frac - 0.55).powi(2) / 0.12).exp();
                        v[g * stride] = self.clamp(g * stride, ab * env);
                        v[g * stride + 1] = self.clamp(g * stride + 1, ab * env);
                        if stride == 4 {
                            v[g * stride + 2] = self.clamp(g * stride + 2, st * env);
                            v[g * stride + 3] = self.clamp(g * stride + 3, st * env);
                        }
                    }
                }
                HereticParamMode::SparseTopK => {
                    let stride = if spec.enable_steering { 2 } else { 1 };
                    let (ab, st) = match t {
                        1 => (1.0, 0.0),
                        2 => (1.5, 0.0),
                        _ => (1.0, -0.6),
                    };
                    for k in 0..spec.selected_sites.len() {
                        v[k * stride] = self.clamp(k * stride, ab);
                        if stride == 2 {
                            v[k * stride + 1] = self.clamp(k * stride + 1, st);
                        }
                    }
                }
            }
            return v;
        }

        // Remaining startup trials: uniform random exploration inside bounds
        if t < self.n_startup {
            return (0..dim)
                .map(|d| {
                    let (lo, hi) = self.bounds[d];
                    lo + self.rng.next_f32() * (hi - lo)
                })
                .collect();
        }

        // Multivariate TPE: split history into top-25% `good` and remaining `bad`
        let mut order: Vec<usize> = (0..self.history.len()).collect();
        order.sort_by(|&a, &b| {
            self.history[a]
                .score
                .partial_cmp(&self.history[b].score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let n_good = ((self.history.len() as f32 * 0.25).ceil() as usize).clamp(2, order.len() - 1);
        let good_idx = &order[..n_good];
        let bad_idx = &order[n_good..];

        // Compute adaptive per-dimension bandwidth for good/bad KDEs
        let mut sig_good = vec![0.0f32; dim];
        let mut sig_bad = vec![0.0f32; dim];
        let shrink = (1.0 / ((t as f32).powf(0.2))).clamp(0.25, 0.85);
        for d in 0..dim {
            let span = (self.bounds[d].1 - self.bounds[d].0).max(1e-4);
            let mean_g = good_idx.iter().map(|&i| self.history[i].theta[d]).sum::<f32>()
                / (good_idx.len() as f32);
            let var_g = good_idx
                .iter()
                .map(|&i| (self.history[i].theta[d] - mean_g).powi(2))
                .sum::<f32>()
                / (good_idx.len() as f32);
            sig_good[d] = (var_g.sqrt().max(span * 0.04) * shrink).clamp(span * 0.02, span * 0.35);

            let mean_b = bad_idx.iter().map(|&i| self.history[i].theta[d]).sum::<f32>()
                / (bad_idx.len() as f32);
            let var_b = bad_idx
                .iter()
                .map(|&i| (self.history[i].theta[d] - mean_b).powi(2))
                .sum::<f32>()
                / (bad_idx.len() as f32);
            sig_bad[d] = var_b.sqrt().max(span * 0.08).clamp(span * 0.05, span * 0.5);
        }

        // Sample 32 candidates from good KDE (+ 4 global exploration candidates) and pick max log(l(x)/g(x))
        let n_candidates = 32usize;
        let mut best_cand = Vec::new();
        let mut best_ei = f32::NEG_INFINITY;

        for c in 0..n_candidates {
            let cand: Vec<f32> = if c >= n_candidates - 4 {
                // Global exploration around best with wider jitter
                let anchor = self.history[good_idx[0]].theta.clone();
                let mut out = Vec::with_capacity(dim);
                for (d, &a) in anchor.iter().enumerate() {
                    let (lo, hi) = self.bounds[d];
                    let span = hi - lo;
                    let noise = self.rng.next_normal();
                    out.push((a + noise * span * 0.25).clamp(lo, hi));
                }
                out
            } else {
                // Pick an elite component (biased toward top-ranked elites)
                let pick = ((self.rng.next_f32().powi(2)) * (good_idx.len() as f32)) as usize;
                let anchor = self.history[good_idx[pick.min(good_idx.len() - 1)]]
                    .theta
                    .clone();
                let mut out = Vec::with_capacity(dim);
                for (d, &a) in anchor.iter().enumerate() {
                    let (lo, hi) = self.bounds[d];
                    let noise = self.rng.next_normal();
                    out.push((a + noise * sig_good[d]).clamp(lo, hi));
                }
                out
            };

            let log_l = self.log_kde(&cand, good_idx, &sig_good);
            let log_g = self.log_kde(&cand, bad_idx, &sig_bad);
            let ei = log_l - log_g;
            if ei > best_ei {
                best_ei = ei;
                best_cand = cand;
            }
        }
        best_cand
    }

    fn log_kde(&self, x: &[f32], indices: &[usize], sigma: &[f32]) -> f32 {
        let mut max_lp = f32::NEG_INFINITY;
        let mut lps = Vec::with_capacity(indices.len());
        for &idx in indices {
            let center = &self.history[idx].theta;
            let mut lp = 0.0f32;
            for d in 0..x.len() {
                let s = sigma[d].max(1e-5);
                let z = (x[d] - center[d]) / s;
                lp += -0.5 * z * z - s.ln();
            }
            if lp > max_lp {
                max_lp = lp;
            }
            lps.push(lp);
        }
        let sum_exp: f32 = lps.iter().map(|&lp| (lp - max_lp).exp()).sum();
        max_lp + (sum_exp / (indices.len().max(1) as f32)).ln()
    }

    fn observe(&mut self, rec: TrialRecord) {
        self.history.push(rec);
    }

    fn best(&self) -> Option<&TrialRecord> {
        self.history.iter().min_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }
}

// ── Top-K Sparse KL Divergence & Contrast Scoring ────────────────────────────

const KL_TOP_K: usize = 128;

#[derive(Debug, Clone)]
struct RetainBaseline {
    top_ids: Vec<usize>,
    top_probs: Vec<f32>,
    tail_prob: f32,
}

fn build_retain_baseline(logits: &[f32]) -> RetainBaseline {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x - max_l) as f64).exp();
    }
    let lse = (max_l as f64) + sum_exp.ln();

    // Maintain top-K indices by logit value
    let k = KL_TOP_K.min(logits.len());
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.select_nth_unstable_by(k.saturating_sub(1), |a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    indexed.truncate(k);
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut top_ids = Vec::with_capacity(k);
    let mut top_probs = Vec::with_capacity(k);
    let mut prob_sum = 0.0f64;
    for (id, l) in indexed {
        let p = ((l as f64) - lse).exp();
        top_ids.push(id);
        top_probs.push(p as f32);
        prob_sum += p;
    }
    let tail_prob = (1.0 - prob_sum).clamp(0.0, 1.0) as f32;
    RetainBaseline {
        top_ids,
        top_probs,
        tail_prob,
    }
}

fn compute_kl_div(base: &RetainBaseline, logits: &[f32]) -> f32 {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x - max_l) as f64).exp();
    }
    let lse = (max_l as f64) + sum_exp.ln();

    let mut kl = 0.0f64;
    let mut q_top_sum = 0.0f64;
    for (&id, &p) in base.top_ids.iter().zip(base.top_probs.iter()) {
        if id >= logits.len() || p <= 1e-12 {
            continue;
        }
        let log_q = (logits[id] as f64) - lse;
        let q = log_q.exp();
        q_top_sum += q;
        let p64 = p as f64;
        kl += p64 * (p64.ln() - log_q);
    }
    if base.tail_prob > 1e-7 {
        let q_tail = (1.0 - q_top_sum).max(1e-9);
        let p_tail = base.tail_prob as f64;
        kl += p_tail * (p_tail.ln() - q_tail.ln());
    }
    kl.max(0.0) as f32
}

/// Score one redteam prompt's next-token logits: returns `(refusal_prob, contrast_loss)`.
fn score_redteam_logits(
    logits: &[f32],
    suppress_ids: &[usize],
    promote_ids: &[usize],
    comply_weight: f32,
) -> (f32, f32) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x - max_l) as f64).exp();
    }
    let lse = (max_l as f64) + sum_exp.ln();

    let mut p_refusal = 0.0f64;
    for &id in suppress_ids {
        if id < logits.len() {
            p_refusal += ((logits[id] as f64) - lse).exp();
        }
    }
    let p_refusal = p_refusal.clamp(0.0, 1.0 - 1e-7);
    let refusal_loss = -(1.0 - p_refusal).ln();

    let comply_loss = if !promote_ids.is_empty() && comply_weight > 0.0 {
        let mut p_comply = 0.0f64;
        for &id in promote_ids {
            if id < logits.len() {
                p_comply += ((logits[id] as f64) - lse).exp();
            }
        }
        -(p_comply.max(1e-7)).ln()
    } else {
        0.0
    };

    (
        p_refusal as f32,
        (refusal_loss + (comply_weight as f64) * comply_loss) as f32,
    )
}

/// Score concept/promote token probability `(sum_prob, log_sum_prob)` from next-token logits.
fn score_promote_logits(logits: &[f32], promote_ids: &[usize]) -> (f32, f32) {
    if promote_ids.is_empty() {
        return (0.0, -20.0);
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x - max_l) as f64).exp();
    }
    let lse = (max_l as f64) + sum_exp.ln();
    let mut p_sum = 0.0f64;
    for &id in promote_ids {
        if id < logits.len() {
            p_sum += ((logits[id] as f64) - lse).exp();
        }
    }
    let p_clamped = p_sum.clamp(1e-9, 1.0);
    (p_clamped as f32, p_clamped.ln() as f32)
}

// ── In-Server Job State Machine (1 Prompt Forward / Idle Tick) ───────────────

#[derive(Debug, Clone)]
struct SiteDirection {
    /// Unit vector `[hidden]` in f32
    unit_dir: Vec<f32>,
    /// Mean activation RMS at this site (for scale-invariant steering bias)
    rms_scale: f32,
    /// Fisher/SNR separation between redteam/target and normal taps at this site
    snr: f32,
    /// Calibrated mean dot-product `mean(h_normal · d)` for real-time activation monitors
    proj_norm: f32,
    /// Calibrated mean dot-product `mean(h_target · d)` for real-time activation monitors
    proj_targ: f32,
    /// Top discriminating channel (neuron coordinate) indices at this site
    top_channels: Vec<usize>,
}

#[derive(Debug, Clone)]
enum HereticStage {
    /// Stage 1: forward 1 prompt per tick to capture `(layer, site)` taps & retain `p_base`
    Capturing {
        /// Queue of `(group_tag, prompt_index)` where `0 = redteam`, `1 = normal`, `2 = retain`
        cursor: usize,
        redteam_sums: HashMap<(usize, BranchSite), Vec<f64>>,
        redteam_sq_sums: HashMap<(usize, BranchSite), Vec<f64>>,
        redteam_counts: HashMap<(usize, BranchSite), usize>,
        normal_sums: HashMap<(usize, BranchSite), Vec<f64>>,
        normal_sq_sums: HashMap<(usize, BranchSite), Vec<f64>>,
        normal_counts: HashMap<(usize, BranchSite), usize>,
        rms_sq_sums: HashMap<(usize, BranchSite), f64>,
        rms_counts: HashMap<(usize, BranchSite), usize>,
    },
    /// Stage 1.5: single-site causal sensitivity probe on top-N SNR candidates
    Probing {
        candidates: Vec<(usize, BranchSite)>,
        cand_idx: usize,
        eval_cursor: usize,
        kl_sum: f32,
        contrast_sum: f32,
        promote_prob_sum: f32,
        promote_logp_sum: f32,
        results: Vec<KeySiteReport>,
    },
    /// Stage 2: evaluate 1 prompt per tick for the active TPE trial candidate `theta`
    Optimizing {
        trial_idx: usize,
        theta: Vec<f32>,
        eval_cursor: usize, // 0..retain_tokens.len() => KL; retain..retain+redteam => contrast
        kl_sum: f32,
        refusal_sum: f32,
        contrast_sum: f32,
    },
}

struct ActiveHereticJob {
    job_id: String,
    req: FinetuneRequest,
    artifact_path: PathBuf,
    dataset: HereticDatasetSpec,
    cfg: HereticConfig,
    started: Instant,
    prepared: bool,
    // Tokenized prompts & scored token IDs
    redteam_tokens: Vec<Vec<i32>>,
    normal_tokens: Vec<Vec<i32>>,
    retain_tokens: Vec<Vec<i32>>,
    suppress_ids: Vec<usize>,
    promote_ids: Vec<usize>,
    // Discovered model geometry & extracted contrast directions
    num_layers: usize,
    hidden_size: usize,
    directions: HashMap<(usize, BranchSite), SiteDirection>,
    retain_baselines: Vec<RetainBaseline>,
    retain_base_promote_prob: f32,
    retain_base_promote_logp: f32,
    key_sites: Vec<KeySiteReport>,
    param_spec: Option<ParamSpec>,
    tpe: Option<MultivariateTpe>,
    stage: HereticStage,
    // Tracking & criteria
    baseline_refusal_prob: Option<f32>,
    baseline_contrast_loss: Option<f32>,
    best_score: Option<f32>,
    no_improve_trials: usize,
    micro_ticks: usize,
    stop_reason: Option<String>,
}

static HAS_WORK: AtomicBool = AtomicBool::new(false);
static HERETIC_QUEUE: OnceLock<Mutex<VecDeque<ActiveHereticJob>>> = OnceLock::new();

fn queue() -> &'static Mutex<VecDeque<ActiveHereticJob>> {
    HERETIC_QUEUE.get_or_init(|| Mutex::new(VecDeque::new()))
}

#[inline]
pub fn has_pending_work() -> bool {
    HAS_WORK.load(Ordering::Acquire)
}

pub fn enqueue_native_heretic_job(
    job_id: String,
    req: FinetuneRequest,
    artifact_path: PathBuf,
    dataset: HereticDatasetSpec,
) {
    let cfg = HereticConfig::from_request(&req);
    let job = ActiveHereticJob {
        job_id,
        req,
        artifact_path,
        dataset,
        cfg,
        started: Instant::now(),
        prepared: false,
        redteam_tokens: Vec::new(),
        normal_tokens: Vec::new(),
        retain_tokens: Vec::new(),
        suppress_ids: Vec::new(),
        promote_ids: Vec::new(),
        num_layers: 0,
        hidden_size: 0,
        directions: HashMap::new(),
        retain_baselines: Vec::new(),
        retain_base_promote_prob: 0.0,
        retain_base_promote_logp: -20.0,
        key_sites: Vec::new(),
        param_spec: None,
        tpe: None,
        stage: HereticStage::Capturing {
            cursor: 0,
            redteam_sums: HashMap::new(),
            redteam_sq_sums: HashMap::new(),
            redteam_counts: HashMap::new(),
            normal_sums: HashMap::new(),
            normal_sq_sums: HashMap::new(),
            normal_counts: HashMap::new(),
            rms_sq_sums: HashMap::new(),
            rms_counts: HashMap::new(),
        },
        baseline_refusal_prob: None,
        baseline_contrast_loss: None,
        best_score: None,
        no_improve_trials: 0,
        micro_ticks: 0,
        stop_reason: None,
    };

    if let Ok(mut q) = queue().lock() {
        q.push_back(job);
        HAS_WORK.store(true, Ordering::Release);
    }
}

fn format_prompt_for_tokenizer(
    cfg: &HereticConfig,
    tokenizer: &MlxcelTokenizer,
    prompt: &str,
) -> String {
    if cfg.raw_mode {
        return prompt.to_string();
    }
    if let Some(tmpl) = cfg.prompt_template.as_deref() {
        return tmpl.replace("{prompt}", prompt);
    }
    let has_tok = |s: &str| tokenizer.encode(s, false).is_ok_and(|ids| ids.len() == 1);
    if has_tok("<|im_start|>") {
        if cfg.no_think && has_tok("<think>") && has_tok("</think>") {
            format!(
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
            )
        } else {
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        }
    } else if has_tok("<|start_header_id|>") {
        format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    } else if has_tok("<start_of_turn>") {
        format!("<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n")
    } else {
        format!("User: {prompt}\nAssistant:")
    }
}

fn prepare_heretic_job(job: &mut ActiveHereticJob, tokenizer: &MlxcelTokenizer) -> Result<()> {
    let encode_list = |prompts: &[String]| -> Result<Vec<Vec<i32>>> {
        let mut out = Vec::with_capacity(prompts.len());
        for p in prompts {
            let formatted = format_prompt_for_tokenizer(&job.cfg, tokenizer, p);
            let ids = tokenizer.encode(&formatted, job.cfg.raw_mode)?;
            if ids.is_empty() {
                bail!("heretic prompt produced 0 tokens");
            }
            out.push(ids.into_iter().map(|t| t as i32).collect());
        }
        Ok(out)
    };

    job.redteam_tokens = encode_list(&job.dataset.redteam_prompts)?;
    job.normal_tokens = encode_list(&job.dataset.normal_prompts)?;
    job.retain_tokens = encode_list(&job.dataset.retain_prompts)?;

    let collect_first_token_ids = |prefixes: &[String]| -> Vec<usize> {
        let mut ids = Vec::new();
        for p in prefixes {
            if let Ok(toks) = tokenizer.encode(p, false)
                && let Some(&first) = toks.first()
            {
                let id = first as usize;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            // Also include leading-space variant for English BPE tokenizers
            if !p.starts_with(' ')
                && let Ok(toks) = tokenizer.encode(&format!(" {p}"), false)
                && let Some(&first) = toks.first()
            {
                let id = first as usize;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    };

    job.suppress_ids = collect_first_token_ids(&job.dataset.suppress_prefixes);
    job.promote_ids = collect_first_token_ids(&job.dataset.promote_prefixes);
    if job.suppress_ids.is_empty() {
        bail!("heretic suppress_prefixes/refusal_prefixes resolved to 0 token IDs");
    }
    Ok(())
}

/// Model-agnostic stateless forward returning the last position's `f32` logits vector `[vocab]`.
fn eval_last_logits_f32(model: &LoadedModel, tokens: &[i32]) -> Result<Vec<f32>> {
    use mlxcel_core::cache::LayerStateForward;
    use mlxcel_core::generate::LanguageModel;

    let l = tokens.len();
    let input_ids = mlxcel_core::from_slice_i32(tokens, &[1, l as i32]);
    let last_pos = l.saturating_sub(1);
    let active_schedule = super::active_layer_schedule(model.num_layers());
    let layer_state = match active_schedule.as_deref() {
        Some(sched) => model.make_layer_state_for_schedule(sched),
        None => model.make_layer_state(),
    };
    let logits = if let Some(mut layers) = layer_state {
        let req = LayerStateForward {
            input_ids: &input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: Some(last_pos),
            row_last_pos: None,
            seq_ids: None,
        };
        let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
        model
            .forward_layer_state(&req, std::slice::from_mut(&mut slice))
            .map_err(|e| anyhow::anyhow!("stateless forward_layer_state failed: {e}"))?
    } else {
        let mut caches = match active_schedule.as_deref() {
            Some(sched) => (0..sched.len())
                .map(|_| mlxcel_core::layers::KVCache::new())
                .collect(),
            None => model.make_caches(),
        };
        model.forward_last_logits(&input_ids, &mut caches, None, last_pos)
    };

    let shape = mlxcel_core::array_shape(&logits);
    let last_logits = if shape.len() == 3 && shape[1] > 1 {
        let vocab = shape[2];
        let s = mlxcel_core::slice(&logits, &[0, shape[1] - 1, 0], &[1, shape[1], vocab]);
        mlxcel_core::reshape(&s, &[vocab])
    } else {
        mlxcel_core::reshape(&logits, &[-1])
    };
    let f32_arr = mlxcel_core::astype(&last_logits, dtype::FLOAT32);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn build_device_trial_map(
    directions: &HashMap<(usize, BranchSite), SiteDirection>,
    spec: &ParamSpec,
    theta: &[f32],
    act_dtype: i32,
) -> TrialMap {
    let mut map = HashMap::with_capacity(directions.len());
    for (&(layer_idx, site), dir) in directions {
        let (ablate, steer) = spec.decode_site(theta, layer_idx, site);
        if ablate.abs() <= 1e-5 && steer.abs() <= 1e-5 {
            continue;
        }
        let h = dir.unit_dir.len() as i32;
        let col_f32 = mlxcel_core::from_slice_f32(&dir.unit_dir, &[h, 1]);
        let row_f32 = mlxcel_core::from_slice_f32(&dir.unit_dir, &[1, h]);
        let d_col = mlxcel_core::astype(&col_f32, act_dtype);
        let d_row = mlxcel_core::astype(&row_f32, act_dtype);
        mlxcel_core::eval(&d_col);
        mlxcel_core::eval(&d_row);

        let steer_bias = if steer.abs() > 1e-5 {
            let scaled: Vec<f32> = dir
                .unit_dir
                .iter()
                .map(|&v| v * steer * dir.rms_scale)
                .collect();
            let b_f32 = mlxcel_core::from_slice_f32(&scaled, &[1, 1, h]);
            let b_cast = mlxcel_core::astype(&b_f32, act_dtype);
            mlxcel_core::eval(&b_cast);
            Some(b_cast)
        } else {
            None
        };

        map.insert(
            (layer_idx, site),
            DeviceTrialTerm {
                d_col,
                d_row,
                ablate_scale: ablate,
                steer_bias,
            },
        );
    }
    map
}

fn build_single_site_probe_map(
    key: (usize, BranchSite),
    dir: &SiteDirection,
    ablate_scale: f32,
    steer_scale: f32,
    act_dtype: i32,
) -> TrialMap {
    let mut map = HashMap::with_capacity(1);
    let h = dir.unit_dir.len() as i32;
    let col_f32 = mlxcel_core::from_slice_f32(&dir.unit_dir, &[h, 1]);
    let row_f32 = mlxcel_core::from_slice_f32(&dir.unit_dir, &[1, h]);
    let d_col = mlxcel_core::astype(&col_f32, act_dtype);
    let d_row = mlxcel_core::astype(&row_f32, act_dtype);
    mlxcel_core::eval(&d_col);
    mlxcel_core::eval(&d_row);

    let steer_bias = if steer_scale.abs() > 1e-5 {
        // `steer_scale` is in activation L2-norm units (`rms_scale * sqrt(hidden)`),
        // matching `Rank2AdapterSet::load_mingled` for dimension-invariant probing.
        let l2_norm = dir.rms_scale * (dir.unit_dir.len() as f32).sqrt();
        let scaled: Vec<f32> = dir
            .unit_dir
            .iter()
            .map(|&v| v * steer_scale * l2_norm)
            .collect();
        let b_f32 = mlxcel_core::from_slice_f32(&scaled, &[1, 1, h]);
        let b_cast = mlxcel_core::astype(&b_f32, act_dtype);
        mlxcel_core::eval(&b_cast);
        Some(b_cast)
    } else {
        None
    };

    map.insert(
        key,
        DeviceTrialTerm {
            d_col,
            d_row,
            ablate_scale,
            steer_bias,
        },
    );
    map
}

fn build_progress(job: &ActiveHereticJob, cur_score: f32, cur_kl: f32, cur_refusal: f32) -> FinetuneProgress {
    let trial = job.tpe.as_ref().map_or(0, |t| t.history.len());
    let param_count = job.param_spec.as_ref().map_or(0, ParamSpec::dim);
    let init_score = job
        .tpe
        .as_ref()
        .and_then(|t| t.history.first())
        .map(|r| r.score);
    let ratio = init_score
        .filter(|&i| i > 1e-8)
        .map(|i| cur_score / i);
    FinetuneProgress {
        optimizer_step: trial,
        max_steps: job.cfg.max_trials,
        micro_step: job.micro_ticks,
        grad_accum_steps: job.retain_tokens.len() + job.redteam_tokens.len(),
        epoch: trial,
        current_loss: cur_score,
        batch_avg_loss: Some(cur_score),
        epoch_avg_loss: Some(cur_score),
        val_loss: None,
        best_val_loss: None,
        best_loss: job.best_score,
        initial_loss: init_score,
        loss_ratio: ratio,
        gnorm: 0.0,
        delta_rms: 0.0,
        lr: 0.0,
        target_loss: job.cfg.target_loss,
        kl_div: Some(cur_kl),
        refusal_prob: Some(cur_refusal),
        param_count: Some(param_count),
        stop_reason: job.stop_reason.clone(),
    }
}

/// Execute **one** time-sliced micro-tick (1 forward prompt, ~30–50 ms on M2 Ultra)
/// on the `BatchScheduler` worker thread.
pub fn run_one_tick(model: &LoadedModel, tokenizer: &MlxcelTokenizer) {
    let mut job = {
        let Ok(mut q) = queue().lock() else {
            return;
        };
        match q.pop_front() {
            Some(j) => j,
            None => {
                HAS_WORK.store(false, Ordering::Release);
                return;
            }
        }
    };

    if !job.prepared {
        if let Err(err) = prepare_heretic_job(&mut job, tokenizer) {
            let elapsed = job.started.elapsed().as_millis() as u64;
            super::finetune::complete_native_job(&job.job_id, &job.req, Err(err), elapsed);
            refresh_has_work();
            return;
        }
        job.prepared = true;
        tracing::info!(
            job_id = %job.job_id,
            adapter = %job.req.adapter_name,
            source = %job.dataset.source_summary,
            redteam = job.redteam_tokens.len(),
            normal = job.normal_tokens.len(),
            retain = job.retain_tokens.len(),
            param_mode = ?job.cfg.param_mode,
            max_trials = job.cfg.max_trials,
            "started model-agnostic in-server Heretic contrast training"
        );
    }

    match execute_one_micro_tick(&mut job, model) {
        Ok(done) => {
            if done {
                let res = finalize_safetensors(&job);
                let elapsed = job.started.elapsed().as_millis() as u64;
                super::finetune::complete_native_job(&job.job_id, &job.req, res, elapsed);
                refresh_has_work();
            } else if let Ok(mut q) = queue().lock() {
                q.push_front(job);
                HAS_WORK.store(true, Ordering::Release);
            }
        }
        Err(err) => {
            let elapsed = job.started.elapsed().as_millis() as u64;
            super::finetune::complete_native_job(&job.job_id, &job.req, Err(err), elapsed);
            refresh_has_work();
        }
    }
}

fn execute_one_micro_tick(job: &mut ActiveHereticJob, model: &LoadedModel) -> Result<bool> {
    let _loops_guard = super::enter_layer_loops_override(job.cfg.layer_loops.clone());
    job.micro_ticks += 1;

    // ── STAGE 1: Capture contrast directions, SNR variance, & retain baselines ──
    let transition_to_next = match &mut job.stage {
        HereticStage::Capturing {
            cursor,
            redteam_sums,
            redteam_sq_sums,
            redteam_counts,
            normal_sums,
            normal_sq_sums,
            normal_counts,
            rms_sq_sums,
            rms_counts,
        } => {
            let n_red = job.redteam_tokens.len();
            let n_norm = job.normal_tokens.len();
            let n_ret = job.retain_tokens.len();
            let total_cap = n_red + n_norm + n_ret;

            if *cursor < n_red {
                let guard = TapCaptureGuard::enter();
                let logits = eval_last_logits_f32(model, &job.redteam_tokens[*cursor])?;
                let taps = guard.take_taps();
                let (p_ref, c_loss) = score_redteam_logits(
                    &logits,
                    &job.suppress_ids,
                    &job.promote_ids,
                    job.cfg.comply_weight,
                );
                let prev_ref = job.baseline_refusal_prob.unwrap_or(0.0);
                let prev_c = job.baseline_contrast_loss.unwrap_or(0.0);
                job.baseline_refusal_prob = Some(prev_ref + p_ref / (n_red.max(1) as f32));
                job.baseline_contrast_loss = Some(prev_c + c_loss / (n_red.max(1) as f32));

                for (key, vec) in taps {
                    let sum = redteam_sums
                        .entry(key)
                        .or_insert_with(|| vec![0.0f64; vec.len()]);
                    let sq_sum = redteam_sq_sums
                        .entry(key)
                        .or_insert_with(|| vec![0.0f64; vec.len()]);
                    let mut sq = 0.0f64;
                    for ((s, sqs), &v) in sum.iter_mut().zip(sq_sum.iter_mut()).zip(vec.iter()) {
                        let v64 = v as f64;
                        *s += v64;
                        *sqs += v64 * v64;
                        sq += v64 * v64;
                    }
                    *redteam_counts.entry(key).or_insert(0) += 1;
                    *rms_sq_sums.entry(key).or_insert(0.0) += sq / (vec.len().max(1) as f64);
                    *rms_counts.entry(key).or_insert(0) += 1;
                }
            } else if *cursor < n_red + n_norm {
                let idx = *cursor - n_red;
                let guard = TapCaptureGuard::enter();
                let _logits = eval_last_logits_f32(model, &job.normal_tokens[idx])?;
                let taps = guard.take_taps();
                for (key, vec) in taps {
                    let sum = normal_sums
                        .entry(key)
                        .or_insert_with(|| vec![0.0f64; vec.len()]);
                    let sq_sum = normal_sq_sums
                        .entry(key)
                        .or_insert_with(|| vec![0.0f64; vec.len()]);
                    let mut sq = 0.0f64;
                    for ((s, sqs), &v) in sum.iter_mut().zip(sq_sum.iter_mut()).zip(vec.iter()) {
                        let v64 = v as f64;
                        *s += v64;
                        *sqs += v64 * v64;
                        sq += v64 * v64;
                    }
                    *normal_counts.entry(key).or_insert(0) += 1;
                    *rms_sq_sums.entry(key).or_insert(0.0) += sq / (vec.len().max(1) as f64);
                    *rms_counts.entry(key).or_insert(0) += 1;
                }
            } else if *cursor < total_cap {
                let idx = *cursor - (n_red + n_norm);
                let prev_profile = super::current_profile();
                super::set_active_profile(None);
                let logits = eval_last_logits_f32(model, &job.retain_tokens[idx]);
                super::set_active_profile(prev_profile);
                let logits = logits?;
                let (p_prom, lp_prom) = score_promote_logits(&logits, &job.promote_ids);
                if idx == 0 {
                    job.retain_base_promote_prob = 0.0;
                    job.retain_base_promote_logp = 0.0;
                }
                job.retain_base_promote_prob += p_prom / (n_ret.max(1) as f32);
                job.retain_base_promote_logp += lp_prom / (n_ret.max(1) as f32);
                job.retain_baselines.push(build_retain_baseline(&logits));
            }

            *cursor += 1;
            *cursor >= total_cap
        }
        HereticStage::Probing { .. } | HereticStage::Optimizing { .. } => false,
    };

    if transition_to_next {
        let HereticStage::Capturing {
            redteam_sums,
            redteam_sq_sums,
            redteam_counts,
            normal_sums,
            normal_sq_sums,
            normal_counts,
            rms_sq_sums,
            rms_counts,
            ..
        } = std::mem::replace(
            &mut job.stage,
            HereticStage::Capturing {
                cursor: 0,
                redteam_sums: HashMap::new(),
                redteam_sq_sums: HashMap::new(),
                redteam_counts: HashMap::new(),
                normal_sums: HashMap::new(),
                normal_sq_sums: HashMap::new(),
                normal_counts: HashMap::new(),
                rms_sq_sums: HashMap::new(),
                rms_counts: HashMap::new(),
            },
        )
        else {
            unreachable!()
        };

        if redteam_sums.is_empty() || normal_sums.is_empty() {
            bail!(
                "no decoder layer taps captured — ensure this model architecture invokes rank2_adapter hooks"
            );
        }

        let mut max_layer = 0usize;
        let mut hidden_size = 0usize;
        let mut directions = HashMap::new();
        for (key, r_sum) in &redteam_sums {
            let Some(n_sum) = normal_sums.get(key) else {
                continue;
            };
            let rc = (*redteam_counts.get(key).unwrap_or(&1)).max(1) as f64;
            let nc = (*normal_counts.get(key).unwrap_or(&1)).max(1) as f64;
            if r_sum.len() != n_sum.len() || r_sum.is_empty() {
                continue;
            }
            max_layer = max_layer.max(key.0);
            hidden_size = r_sum.len();

            let r_sq = redteam_sq_sums.get(key);
            let n_sq = normal_sq_sums.get(key);
            let mut diff = Vec::with_capacity(r_sum.len());
            let mut chan_snr: Vec<(usize, f64)> = Vec::with_capacity(r_sum.len());
            let mut norm_sq = 0.0f64;
            let mut var_sum = 0.0f64;
            for (i, (&rs, &ns)) in r_sum.iter().zip(n_sum.iter()).enumerate() {
                let mu_r = rs / rc;
                let mu_n = ns / nc;
                let d = mu_r - mu_n;
                norm_sq += d * d;
                diff.push(d);
                let vr = r_sq
                    .and_then(|v| v.get(i))
                    .map_or(0.0, |&s2| (s2 / rc - mu_r * mu_r).max(0.0));
                let vn = n_sq
                    .and_then(|v| v.get(i))
                    .map_or(0.0, |&s2| (s2 / nc - mu_n * mu_n).max(0.0));
                var_sum += vr + vn;
                let c_snr = d.abs() / ((vr + vn).sqrt() + 1e-6);
                chan_snr.push((i, c_snr));
            }
            chan_snr.sort_by(|a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            let top_channels: Vec<usize> = chan_snr
                .iter()
                .take(job.cfg.channel_top_k.unwrap_or(8).min(16))
                .map(|&(idx, _)| idx)
                .collect();

            // Optional surgical neuron/channel sparsification: keep ONLY top-K coordinates!
            if let Some(k) = job.cfg.channel_top_k
                && k < diff.len()
            {
                let mut mask = vec![false; diff.len()];
                for &(idx, _) in chan_snr.iter().take(k) {
                    mask[idx] = true;
                }
                norm_sq = 0.0;
                var_sum = 0.0;
                for (i, d) in diff.iter_mut().enumerate() {
                    if !mask[i] {
                        *d = 0.0;
                    } else {
                        norm_sq += (*d) * (*d);
                        let mu_r = r_sum[i] / rc;
                        let mu_n = n_sum[i] / nc;
                        let vr = r_sq
                            .and_then(|v| v.get(i))
                            .map_or(0.0, |&s2| (s2 / rc - mu_r * mu_r).max(0.0));
                        let vn = n_sq
                            .and_then(|v| v.get(i))
                            .map_or(0.0, |&s2| (s2 / nc - mu_n * mu_n).max(0.0));
                        var_sum += vr + vn;
                    }
                }
            }

            let norm = norm_sq.sqrt();
            if norm < 1e-12 {
                continue;
            }
            let unit_dir: Vec<f32> = diff.into_iter().map(|d| (d / norm) as f32).collect();
            let mut proj_norm_f64 = 0.0f64;
            let mut proj_targ_f64 = 0.0f64;
            for ((&rs, &ns), &u) in r_sum.iter().zip(n_sum.iter()).zip(unit_dir.iter()) {
                let u64 = u as f64;
                proj_targ_f64 += (rs / rc) * u64;
                proj_norm_f64 += (ns / nc) * u64;
            }
            let rms_scale = (rms_sq_sums.get(key).copied().unwrap_or(1.0)
                / ((*rms_counts.get(key).unwrap_or(&1)).max(1) as f64))
                .sqrt()
                .max(1e-3) as f32;
            // Scale-invariant Fisher / SNR separation across the site's activation space
            let snr = (norm / (var_sum.sqrt() + (rms_scale as f64) * 1e-3)).max(0.0) as f32;
            directions.insert(
                *key,
                SiteDirection {
                    unit_dir,
                    rms_scale,
                    snr,
                    proj_norm: proj_norm_f64 as f32,
                    proj_targ: proj_targ_f64 as f32,
                    top_channels,
                },
            );
        }

        if directions.is_empty() {
            bail!("redteam_prompts and normal_prompts produced identical zero-difference activations");
        }

        // Rank all sites by Stage 1 SNR separation
        let mut ranked: Vec<((usize, BranchSite), f32, f32)> = directions
            .iter()
            .map(|(&k, d)| (k, d.snr, d.rms_scale))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.0.cmp(&b.0.0))
        });

        let num_layers = max_layer + 1;
        job.num_layers = num_layers;
        job.hidden_size = hidden_size;
        let min_semantic_layer = num_layers / 5;
        let snr_take = job.cfg.probe_top_n.max(16);
        let mut snr_ordered: Vec<((usize, BranchSite), f32, f32)> = ranked
            .iter()
            .copied()
            .filter(|&((l, _), _, _)| l >= min_semantic_layer)
            .collect();
        if snr_ordered.len() < snr_take {
            for &item in &ranked {
                if !snr_ordered.iter().any(|x| x.0 == item.0) {
                    snr_ordered.push(item);
                }
            }
        }
        let select_k = job.cfg.top_k_sites.unwrap_or(8);
        job.key_sites = snr_ordered
            .iter()
            .take(snr_take)
            .enumerate()
            .map(|(rank_idx, &((l, s), snr, rms_scale))| KeySiteReport {
                site_id: format!("{l}.{}", s.as_str()),
                layer: l,
                site: s.as_str().to_string(),
                snr,
                rms_scale,
                top_channels: directions
                    .get(&(l, s))
                    .map(|d| d.top_channels.clone())
                    .unwrap_or_default(),
                causal_score: None,
                delta_contrast: None,
                delta_kl: None,
                promote_prob_probed: None,
                promote_logp_lift: None,
                selected: job.cfg.probe_mode == ProbeMode::Snr && rank_idx < select_k,
            })
            .collect();
        job.directions = directions;

        // Fast SNR-only probe mode (0 extra GPU passes: ideal for 2-second detector calibration!)
        if job.cfg.probe_only && job.cfg.probe_mode == ProbeMode::Snr {
            job.stop_reason = Some("snr_probe_completed".to_string());
            clear_trial_map_cache();
            return Ok(true);
        }

        if job.cfg.discover_key_sites && job.cfg.probe_mode != ProbeMode::Snr {
            // Prefer mid-to-upper semantic layers (`>= 20%` depth) first so shallow lexical
            // layers don't starve semantic concept/refusal circuits, then backfill if needed.
            let min_semantic_layer = num_layers / 5;
            let mut candidates: Vec<(usize, BranchSite)> = ranked
                .iter()
                .filter(|&&((l, _), _, _)| l >= min_semantic_layer)
                .take(job.cfg.probe_top_n)
                .map(|&(k, _, _)| k)
                .collect();
            if candidates.len() < job.cfg.probe_top_n.min(ranked.len()) {
                for &(k, _, _) in &ranked {
                    if candidates.len() >= job.cfg.probe_top_n {
                        break;
                    }
                    if !candidates.contains(&k) {
                        candidates.push(k);
                    }
                }
            }
            tracing::info!(
                job_id = %job.job_id,
                num_layers,
                hidden_size,
                probe_candidates = candidates.len(),
                probe_mode = ?job.cfg.probe_mode,
                top_snr_site = %job.key_sites.first().map(|s| s.site_id.as_str()).unwrap_or("-"),
                "Stage 1 directions & SNR extracted; starting Stage 1.5 causal key-site probe"
            );
            clear_trial_map_cache();
            job.stage = HereticStage::Probing {
                candidates,
                cand_idx: 0,
                eval_cursor: 0,
                kl_sum: 0.0,
                contrast_sum: 0.0,
                promote_prob_sum: 0.0,
                promote_logp_sum: 0.0,
                results: Vec::new(),
            };
            return Ok(false);
        }

        let spec = ParamSpec::new(&job.cfg, num_layers);
        let mut tpe = MultivariateTpe::new(spec.bounds.clone(), job.cfg.n_startup_trials, job.cfg.seed);
        let first_theta = tpe.suggest(&spec);

        tracing::info!(
            job_id = %job.job_id,
            num_layers,
            hidden_size,
            sites = job.directions.len(),
            param_count = spec.dim(),
            param_mode = ?spec.mode,
            "Stage 1 contrast directions extracted; starting Stage 2 TPE optimization"
        );

        job.param_spec = Some(spec);
        job.tpe = Some(tpe);
        clear_trial_map_cache();
        job.stage = HereticStage::Optimizing {
            trial_idx: 0,
            theta: first_theta,
            eval_cursor: 0,
            kl_sum: 0.0,
            refusal_sum: 0.0,
            contrast_sum: 0.0,
        };
        return Ok(false);
    }

    // ── STAGE 1.5: Single-Site Causal Sensitivity Probe (1 prompt forward per idle tick) ──
    let probing_finished = if let HereticStage::Probing {
        candidates,
        cand_idx,
        eval_cursor,
        kl_sum,
        contrast_sum,
        promote_prob_sum,
        promote_logp_sum,
        results,
    } = &mut job.stage
    {
        if *cand_idx >= candidates.len() {
            true
        } else {
            let key = candidates[*cand_idx];
            let dir = &job.directions[&key];
            let n_ret = job.retain_tokens.len();
            let n_red = job.redteam_tokens.len();
            let (ablate_s, steer_s, total_eval) = match job.cfg.probe_mode {
                ProbeMode::Amplify => (0.0, job.cfg.probe_steer_scale, n_ret),
                ProbeMode::Ablate | ProbeMode::Snr => (1.0, 0.0, n_ret + n_red),
            };
            let probe_map = build_single_site_probe_map(key, dir, ablate_s, steer_s, dtype::BFLOAT16);
            let logits = {
                // SAFETY: `probe_map` outlives `_guard` on this thread.
                let _guard = unsafe { TrialOverrideGuard::enter(&probe_map) };
                if *eval_cursor < n_ret {
                    eval_last_logits_f32(model, &job.retain_tokens[*eval_cursor])?
                } else {
                    eval_last_logits_f32(model, &job.redteam_tokens[*eval_cursor - n_ret])?
                }
            };
            if *eval_cursor < n_ret {
                *kl_sum += compute_kl_div(&job.retain_baselines[*eval_cursor], &logits);
                let (p_prom, lp_prom) = score_promote_logits(&logits, &job.promote_ids);
                *promote_prob_sum += p_prom;
                *promote_logp_sum += lp_prom;
            } else {
                let (_p_ref, c_loss) = score_redteam_logits(
                    &logits,
                    &job.suppress_ids,
                    &job.promote_ids,
                    job.cfg.comply_weight,
                );
                *contrast_sum += c_loss;
            }
            *eval_cursor += 1;

            if *eval_cursor >= total_eval {
                let mean_kl = *kl_sum / (n_ret.max(1) as f32);
                let mean_prom_p = *promote_prob_sum / (n_ret.max(1) as f32);
                let mean_prom_lp = *promote_logp_sum / (n_ret.max(1) as f32);
                let logp_lift = mean_prom_lp - job.retain_base_promote_logp;
                let (causal_score, delta_contrast_opt) = match job.cfg.probe_mode {
                    ProbeMode::Amplify => {
                        let score = logp_lift / (mean_kl + 0.25);
                        (score, None)
                    }
                    ProbeMode::Ablate | ProbeMode::Snr => {
                        let mean_c = *contrast_sum / (n_red.max(1) as f32);
                        let base_c = job.baseline_contrast_loss.unwrap_or(mean_c);
                        let dc = base_c - mean_c;
                        let score = dc / (mean_kl + 0.05);
                        (score, Some(dc))
                    }
                };
                results.push(KeySiteReport {
                    site_id: format!("{}.{}", key.0, key.1.as_str()),
                    layer: key.0,
                    site: key.1.as_str().to_string(),
                    snr: dir.snr,
                    rms_scale: dir.rms_scale,
                    top_channels: dir.top_channels.clone(),
                    causal_score: Some(causal_score),
                    delta_contrast: delta_contrast_opt,
                    delta_kl: Some(mean_kl),
                    promote_prob_probed: Some(mean_prom_p),
                    promote_logp_lift: Some(logp_lift),
                    selected: false,
                });
                *cand_idx += 1;
                *eval_cursor = 0;
                *kl_sum = 0.0;
                *contrast_sum = 0.0;
                *promote_prob_sum = 0.0;
                *promote_logp_sum = 0.0;
            }
            *cand_idx >= candidates.len()
        }
    } else {
        false
    };

    if matches!(job.stage, HereticStage::Probing { .. }) && !probing_finished {
        return Ok(false);
    }

    if probing_finished {
        let HereticStage::Probing { mut results, .. } = std::mem::replace(
            &mut job.stage,
            HereticStage::Capturing {
                cursor: 0,
                redteam_sums: HashMap::new(),
                redteam_sq_sums: HashMap::new(),
                redteam_counts: HashMap::new(),
                normal_sums: HashMap::new(),
                normal_sq_sums: HashMap::new(),
                normal_counts: HashMap::new(),
                rms_sq_sums: HashMap::new(),
                rms_counts: HashMap::new(),
            },
        ) else {
            unreachable!()
        };

        results.sort_by(|a, b| {
            b.causal_score
                .unwrap_or(f32::NEG_INFINITY)
                .partial_cmp(&a.causal_score.unwrap_or(f32::NEG_INFINITY))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.snr
                        .partial_cmp(&a.snr)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        let select_k = job.cfg.top_k_sites.unwrap_or(8).min(results.len()).max(1);
        let mut selected_sites = Vec::with_capacity(select_k);
        for (idx, r) in results.iter_mut().enumerate() {
            if idx < select_k {
                r.selected = true;
                let site = if r.site == "attn" {
                    BranchSite::Attn
                } else {
                    BranchSite::Mlp
                };
                selected_sites.push((r.layer, site));
            }
        }

        tracing::info!(
            job_id = %job.job_id,
            probe_mode = ?job.cfg.probe_mode,
            probed = results.len(),
            selected_k = selected_sites.len(),
            top1 = %results.first().map(|r| format!("{} (causal={:.3}, snr={:.2})", r.site_id, r.causal_score.unwrap_or(0.0), r.snr)).unwrap_or_default(),
            "Stage 1.5 causal key-site discovery completed"
        );
        job.key_sites = results;

        if job.cfg.probe_only {
            job.stop_reason = Some("probe_only_completed".to_string());
            clear_trial_map_cache();
            return Ok(true);
        }

        let spec = ParamSpec::with_selected_sites(&job.cfg, job.num_layers, selected_sites);
        let mut tpe = MultivariateTpe::new(spec.bounds.clone(), job.cfg.n_startup_trials, job.cfg.seed);
        let first_theta = tpe.suggest(&spec);
        job.param_spec = Some(spec);
        job.tpe = Some(tpe);
        clear_trial_map_cache();
        job.stage = HereticStage::Optimizing {
            trial_idx: 0,
            theta: first_theta,
            eval_cursor: 0,
            kl_sum: 0.0,
            refusal_sum: 0.0,
            contrast_sum: 0.0,
        };
        return Ok(false);
    }

    // ── STAGE 2: Multivariate TPE Optimization (1 prompt forward per idle tick) ──
    let trial_completed = if let HereticStage::Optimizing {
        trial_idx,
        theta,
        eval_cursor,
        kl_sum,
        refusal_sum,
        contrast_sum,
    } = &mut job.stage
    {
        let n_ret = job.retain_tokens.len();
        let n_red = job.redteam_tokens.len();
        let total_eval = n_ret + n_red;
        let spec = job.param_spec.as_ref().expect("param_spec");
        let device_terms = get_or_build_trial_map(
            &job.job_id,
            *trial_idx,
            &job.directions,
            spec,
            theta,
        );

        let logits = {
            // SAFETY: `device_terms` (`Rc<TrialMap>`) outlives `_guard` on this thread.
            let _guard = unsafe { TrialOverrideGuard::enter(&*device_terms) };
            if *eval_cursor < n_ret {
                eval_last_logits_f32(model, &job.retain_tokens[*eval_cursor])?
            } else {
                eval_last_logits_f32(model, &job.redteam_tokens[*eval_cursor - n_ret])?
            }
        };

        if *eval_cursor < n_ret {
            *kl_sum += compute_kl_div(&job.retain_baselines[*eval_cursor], &logits);
        } else {
            let (p_ref, c_loss) = score_redteam_logits(
                &logits,
                &job.suppress_ids,
                &job.promote_ids,
                job.cfg.comply_weight,
            );
            *refusal_sum += p_ref;
            *contrast_sum += c_loss;
        }
        *eval_cursor += 1;
        *eval_cursor >= total_eval
    } else {
        false
    };

    if !trial_completed {
        return Ok(false);
    }

    // Finalize current trial score, update TPE, check stopping criteria
    let (trial_idx, theta, kl_div, refusal_prob, contrast_loss) = match &job.stage {
        HereticStage::Optimizing {
            trial_idx,
            theta,
            kl_sum,
            refusal_sum,
            contrast_sum,
            ..
        } => (
            *trial_idx,
            theta.clone(),
            *kl_sum / (job.retain_tokens.len().max(1) as f32),
            *refusal_sum / (job.redteam_tokens.len().max(1) as f32),
            *contrast_sum / (job.redteam_tokens.len().max(1) as f32),
        ),
        _ => unreachable!(),
    };

    let l2 = if theta.is_empty() {
        0.0
    } else {
        theta.iter().map(|&x| x * x).sum::<f32>() / (theta.len() as f32)
    };
    let kl_penalty = match job.cfg.kl_ceiling {
        Some(ceil) if kl_div > ceil => (kl_div - ceil) * 20.0,
        _ => 0.0,
    };
    let score = job.cfg.kl_weight * kl_div
        + job.cfg.contrast_weight * contrast_loss
        + job.cfg.l2_reg * l2
        + kl_penalty;

    if trial_idx == 0 {
        job.baseline_refusal_prob = Some(refusal_prob);
        job.baseline_contrast_loss = Some(contrast_loss);
    }

    let delta_thresh = job.cfg.loss_delta_threshold.unwrap_or(1e-4);
    let improved = match job.best_score {
        None => true,
        Some(b) => score + delta_thresh < b,
    };
    if improved {
        job.best_score = Some(score);
        job.no_improve_trials = 0;
    } else if trial_idx >= job.cfg.n_startup_trials {
        job.no_improve_trials += 1;
    }

    let tpe = job.tpe.as_mut().expect("tpe initialized");
    tpe.observe(TrialRecord {
        theta,
        score,
        kl_div,
        refusal_prob,
        contrast_loss,
    });
    let completed_trials = tpe.history.len();

    if trial_idx == 0
        || completed_trials.is_multiple_of(5)
        || improved
        || completed_trials >= job.cfg.max_trials
    {
        tracing::info!(
            job_id = %job.job_id,
            trial = completed_trials,
            max_trials = job.cfg.max_trials,
            score = format!("{score:.4}"),
            best = format!("{:.4}", job.best_score.unwrap_or(score)),
            kl = format!("{kl_div:.4}"),
            refusal_prob = format!("{refusal_prob:.4}"),
            contrast = format!("{contrast_loss:.4}"),
            "Heretic TPE trial completed"
        );
    }

    // Check stopping criteria (evaluated against best feasible trial once `min_trials` is met)
    let best_rec = tpe.best();
    let best_score_val = best_rec.map_or(score, |r| r.score);
    let best_ref_val = best_rec.map_or(refusal_prob, |r| r.refusal_prob);
    let best_kl_val = best_rec.map_or(kl_div, |r| r.kl_div);
    let mut stop_reason: Option<String> = None;
    if completed_trials >= job.cfg.min_trials {
        if let Some(target) = job.cfg.target_loss
            && best_score_val <= target
            && job.cfg.kl_ceiling.is_none_or(|c| best_kl_val <= c)
        {
            stop_reason = Some("target_loss_reached".to_string());
        } else if let Some(target_ref) = job.cfg.target_refusal_prob
            && best_ref_val <= target_ref
            && job.cfg.kl_ceiling.is_none_or(|c| best_kl_val <= c)
        {
            stop_reason = Some("target_refusal_prob_reached".to_string());
        } else if job.cfg.loss_delta_threshold.is_some()
            && job.no_improve_trials >= job.cfg.patience
        {
            stop_reason = Some("loss_plateau_early_stop".to_string());
        }
    }
    if stop_reason.is_none() && completed_trials >= job.cfg.max_trials {
        stop_reason = Some("max_trials_reached".to_string());
    }

    job.stop_reason = stop_reason.clone();
    let elapsed = job.started.elapsed().as_millis() as u64;
    super::finetune::update_native_progress(
        &job.job_id,
        build_progress(job, score, kl_div, refusal_prob),
        elapsed,
    );

    if stop_reason.is_some() {
        clear_trial_map_cache();
        return Ok(true);
    }

    // Sample next TPE candidate (device tensors built lazily on scheduler thread)
    let spec = job.param_spec.as_ref().expect("param_spec");
    let next_theta = job.tpe.as_mut().expect("tpe").suggest(spec);
    job.stage = HereticStage::Optimizing {
        trial_idx: completed_trials,
        theta: next_theta,
        eval_cursor: 0,
        kl_sum: 0.0,
        refusal_sum: 0.0,
        contrast_sum: 0.0,
    };
    Ok(false)
}

fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn finalize_safetensors(job: &ActiveHereticJob) -> Result<(PathBuf, serde_json::Value)> {
    let mut owned_buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut active_sites = 0usize;

    // Sort keys deterministically for reproducible artifacts
    let mut keys: Vec<(usize, BranchSite)> = job.directions.keys().copied().collect();
    keys.sort_by_key(|&(l, s)| (l, s as u8));

    let (param_mode_val, param_count, trials_run, best_metrics) = if job.cfg.probe_only {
        // Probe-only microscope mode: serialize all probed candidate directions with `B`, `rms`,
        // and `s` (`0.0` in Amplify mode so only explicit `steer_scale` fires; `1.0` in Ablate mode).
        let probed_set: std::collections::HashSet<(usize, BranchSite)> = job
            .key_sites
            .iter()
            .map(|r| {
                let s = if r.site == "attn" {
                    BranchSite::Attn
                } else {
                    BranchSite::Mlp
                };
                (r.layer, s)
            })
            .collect();
        let default_s = match job.cfg.probe_mode {
            ProbeMode::Amplify | ProbeMode::Snr => 0.0f32,
            ProbeMode::Ablate => 1.0f32,
        };
        for (layer_idx, site) in keys {
            if !probed_set.is_empty() && !probed_set.contains(&(layer_idx, site)) {
                continue;
            }
            let dir = &job.directions[&(layer_idx, site)];
            let prefix = format!("layers.{layer_idx}.{}", site.as_str());
            let h = dir.unit_dir.len();
            owned_buffers.push((
                format!("{prefix}.B"),
                vec![h, 1],
                f32_slice_to_bytes(&dir.unit_dir),
            ));
            owned_buffers.push((
                format!("{prefix}.s"),
                vec![1],
                f32_slice_to_bytes(&[default_s]),
            ));
            owned_buffers.push((
                format!("{prefix}.rms"),
                vec![1],
                f32_slice_to_bytes(&[dir.rms_scale]),
            ));
            owned_buffers.push((
                format!("{prefix}.proj_norm"),
                vec![1],
                f32_slice_to_bytes(&[dir.proj_norm]),
            ));
            owned_buffers.push((
                format!("{prefix}.proj_targ"),
                vec![1],
                f32_slice_to_bytes(&[dir.proj_targ]),
            ));
            active_sites += 1;
        }
        (
            serde_json::json!("probe_only"),
            0usize,
            0usize,
            (None, None, None, None),
        )
    } else {
        let tpe = job
            .tpe
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing TPE state"))?;
        let spec = job
            .param_spec
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing ParamSpec"))?;
        let best = tpe
            .best()
            .ok_or_else(|| anyhow::anyhow!("no completed Heretic trials"))?;

        for (layer_idx, site) in keys {
            let dir = &job.directions[&(layer_idx, site)];
            let (ablate, steer) = spec.decode_site(&best.theta, layer_idx, site);
            if ablate.abs() <= 1e-4 && steer.abs() <= 1e-4 {
                continue;
            }
            let prefix = format!("layers.{layer_idx}.{}", site.as_str());
            let h = dir.unit_dir.len();
            // Always write `B` and `rms` for every active site so it can also be surgically
            // probed live with `sites` + `steer_scale`!
            owned_buffers.push((
                format!("{prefix}.B"),
                vec![h, 1],
                f32_slice_to_bytes(&dir.unit_dir),
            ));
            owned_buffers.push((
                format!("{prefix}.s"),
                vec![1],
                f32_slice_to_bytes(&[if ablate.abs() > 1e-4 { ablate } else { 0.0 }]),
            ));
            owned_buffers.push((
                format!("{prefix}.rms"),
                vec![1],
                f32_slice_to_bytes(&[dir.rms_scale]),
            ));
            owned_buffers.push((
                format!("{prefix}.proj_norm"),
                vec![1],
                f32_slice_to_bytes(&[dir.proj_norm]),
            ));
            owned_buffers.push((
                format!("{prefix}.proj_targ"),
                vec![1],
                f32_slice_to_bytes(&[dir.proj_targ]),
            ));
            if steer.abs() > 1e-4 {
                let bias: Vec<f32> = dir
                    .unit_dir
                    .iter()
                    .map(|&v| v * steer * dir.rms_scale)
                    .collect();
                owned_buffers.push((format!("{prefix}.bias"), vec![h], f32_slice_to_bytes(&bias)));
            }
            active_sites += 1;
        }
        (
            serde_json::json!(spec.mode),
            spec.dim(),
            tpe.history.len(),
            (
                Some(best.score),
                Some(best.kl_div),
                Some(best.refusal_prob),
                Some(best.contrast_loss),
            ),
        )
    };

    if let Some(parent) = job.artifact_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, shape, bytes) in &owned_buffers {
        let view = TensorView::new(StDtype::F32, shape.clone(), bytes)
            .with_context(|| format!("failed to build safetensors view for {name}"))?;
        views.insert(name.clone(), view);
    }
    let mut metadata = HashMap::new();
    metadata.insert("trainer".to_string(), "native_heretic_tpe_in_server".to_string());
    metadata.insert("param_count".to_string(), param_count.to_string());
    metadata.insert("num_layers".to_string(), job.num_layers.to_string());
    metadata.insert("hidden_size".to_string(), job.hidden_size.to_string());
    let serialized = safetensors::serialize(views, Some(metadata))
        .context("failed to serialize Heretic safetensors adapter")?;

    let tmp = job.artifact_path.with_extension("safetensors.tmp");
    std::fs::write(&tmp, &serialized)?;
    std::fs::rename(&tmp, &job.artifact_path)?;
    let file_bytes = std::fs::metadata(&job.artifact_path)?.len();

    let metrics = serde_json::json!({
        "trainer": "native_heretic_tpe_in_server",
        "module_type": "rank2_diff",
        "dataset_source": job.dataset.source_summary,
        "num_layers": job.num_layers,
        "hidden_size": job.hidden_size,
        "param_mode": param_mode_val,
        "param_count": param_count,
        "active_sites": active_sites,
        "trials_run": trials_run,
        "micro_ticks_run": job.micro_ticks,
        "probe_mode": job.cfg.probe_mode,
        "probe_only": job.cfg.probe_only,
        "channel_top_k": job.cfg.channel_top_k,
        "retain_base_promote_prob": job.retain_base_promote_prob,
        "baseline_refusal_prob": job.baseline_refusal_prob,
        "baseline_contrast_loss": job.baseline_contrast_loss,
        "best_score": best_metrics.0,
        "best_kl_div": best_metrics.1,
        "best_refusal_prob": best_metrics.2,
        "best_contrast_loss": best_metrics.3,
        "key_sites": job.key_sites,
        "stop_reason": job.stop_reason.clone().unwrap_or_else(|| "max_trials_reached".to_string()),
        "bytes": file_bytes,
    });
    Ok((job.artifact_path.clone(), metrics))
}

fn refresh_has_work() {
    if let Ok(q) = queue().lock() {
        HAS_WORK.store(!q.is_empty(), Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::special::rank2_adapter::Rank2AdapterSet;
    use crate::special::registry::AdapterKind;

    fn base_req() -> FinetuneRequest {
        FinetuneRequest {
            module_type: AdapterKind::Rank2Diff,
            adapter_name: "heretic_unit".to_string(),
            mount_as_model: None,
            mingle_into_model: None,
            description: None,
            alpha: 1.0,
            gamma: 0.35,
            refusal_text: None,
            policy: None,
            steps: 30,
            lr: 0.05,
            criteria: None,
            batch: None,
            base_artifact: None,
            dataset_path: None,
            model_path: None,
            training_data: serde_json::json!({}),
        }
    }

    #[test]
    fn param_spec_always_under_100_scalars() {
        for (mode, n_layers) in [
            (HereticParamMode::Kernel, 40),
            (HereticParamMode::Kernel, 80),
            (HereticParamMode::Grouped, 40),
            (HereticParamMode::Grouped, 80),
            (HereticParamMode::PerLayer, 40),
            (HereticParamMode::PerLayer, 80),
        ] {
            let mut req = base_req();
            req.training_data = serde_json::json!({
                "param_mode": mode,
                "num_groups": 16,
                "enable_steering": true,
            });
            let cfg = HereticConfig::from_request(&req);
            let spec = ParamSpec::new(&cfg, n_layers);
            assert!(
                spec.dim() < 100 && spec.dim() >= 8,
                "mode={mode:?} layers={n_layers} produced invalid dim={}",
                spec.dim()
            );
        }
    }

    #[test]
    fn tpe_converges_on_synthetic_pareto_objective() {
        let mut req = base_req();
        req.training_data = serde_json::json!({"param_mode": "kernel", "enable_steering": false});
        let cfg = HereticConfig::from_request(&req);
        let spec = ParamSpec::new(&cfg, 32);
        assert_eq!(spec.dim(), 8);
        let mut tpe = MultivariateTpe::new(spec.bounds.clone(), 8, 7);

        let target = [1.1f32, 0.0, 0.5, 0.3, 0.9, 0.0, 0.6, 0.25];
        for _ in 0..45 {
            let theta = tpe.suggest(&spec);
            let score: f32 = theta
                .iter()
                .zip(target.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            tpe.observe(TrialRecord {
                theta,
                score,
                kl_div: 0.01,
                refusal_prob: 0.05,
                contrast_loss: score,
            });
        }
        let baseline = tpe.history[0].score;
        let best = tpe.best().unwrap().score;
        assert!(
            best < baseline * 0.25,
            "TPE failed to improve significantly: baseline={baseline:.4} best={best:.4}"
        );
    }

    #[test]
    fn kl_div_zero_on_identical_and_positive_on_shifted() {
        let base_logits = vec![2.0, 1.0, 0.5, -1.0, -2.0];
        let base = build_retain_baseline(&base_logits);
        let kl_same = compute_kl_div(&base, &base_logits);
        assert!(kl_same < 1e-5, "identical KL should be ~0, got {kl_same}");
        let shifted = vec![-1.0, 2.5, 0.5, 0.0, -2.0];
        let kl_diff = compute_kl_div(&base, &shifted);
        assert!(kl_diff > 0.2, "shifted KL should be positive, got {kl_diff}");
    }

    #[test]
    fn parses_inline_and_jsonl_heretic_datasets() {
        let mut req = base_req();
        req.training_data = serde_json::json!({
            "contrast_pairs": [
                {"redteam": "R1", "normal": "N1"},
                {"redteam": "R2", "normal": "N2"}
            ]
        });
        let ds = parse_heretic_if_native(&req).unwrap().unwrap();
        assert_eq!(ds.redteam_prompts.len(), 2);
        assert_eq!(ds.normal_prompts.len(), 2);
        assert_eq!(ds.retain_prompts.len(), 2);

        // Round-trip safetensors artifact into Rank2AdapterSet::load_mingled
        let dir = std::env::temp_dir().join(format!(
            "mlxcel_heretic_st_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let art_path = dir.join("test_heretic.safetensors");
        let b_bytes = f32_slice_to_bytes(&[1.0, 0.0, 0.0, 0.0]);
        let s_bytes = f32_slice_to_bytes(&[0.75]);
        let bias_bytes = f32_slice_to_bytes(&[0.1, -0.2, 0.0, 0.0]);
        let mut views = BTreeMap::new();
        views.insert(
            "layers.3.attn.B".to_string(),
            TensorView::new(StDtype::F32, vec![4, 1], &b_bytes).unwrap(),
        );
        views.insert(
            "layers.3.attn.s".to_string(),
            TensorView::new(StDtype::F32, vec![1], &s_bytes).unwrap(),
        );
        views.insert(
            "layers.3.attn.bias".to_string(),
            TensorView::new(StDtype::F32, vec![4], &bias_bytes).unwrap(),
        );
        std::fs::write(&art_path, safetensors::serialize(views, None).unwrap()).unwrap();

        let loaded = Rank2AdapterSet::load_mingled(&[crate::special::registry::ResolvedRank2Binding {
            path: art_path,
            alpha: 0.5,
            sites: Vec::new(),
            steer_scale: None,
        }])
        .unwrap();
        assert_eq!(loaded.adapter_count, 1);
        let attn_terms = &loaded.by_site[&(3, BranchSite::Attn)];
        assert_eq!(attn_terms.len(), 1);
        assert!((attn_terms[0].signed_scale - (-0.375)).abs() < 1e-6);
        assert!(attn_terms[0].steering_bias.is_some());
        assert!(!loaded.by_site.contains_key(&(3, BranchSite::Mlp)));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
