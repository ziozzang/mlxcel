// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Native MoE Router Semantic / Task / Format Sensor & Variable-Expert Dynamic Loop Controller.
//!
//! Works across all MoE families in `mlxcel`:
//! - `Qwen4ExpMoeBlock` (`qwen4_exp_moe.rs`, e.g. `Qwen4-35B-A3B` `40L × 256E`, top-8 + shared expert)
//! - `SparseMoeBlock` (`qwen3_next.rs`, top-k + shared expert)
//! - `gemma4::Router` (`gemma4.rs`, e.g. `MedGemma-2-26B-A4B` `30L × 128E`, top-8 + per_expert_scale)
//! - `Inkling2Moe` (`inkling2/moe.rs`, e.g. `Inkling-2-Mini` `24L -> 48` looped visits `× 128E`, sigmoid + load-balance bias)
//!
//! Capabilities:
//! 1. `POST /v1/special/moe/probe`: 0-token prefill router tomography extracting per-visit
//!    router probability simplexes, routing Shannon entropy (`H` and normalized `H / ln(E)`),
//!    shared-expert gate activations, pass-by-pass (`Pass 1 -> Pass 2 -> Pass 3`) routing
//!    sharpening/turnover, contrastive specialist `ExpertId` (`"<layer>.expert#<id>"`) rankings,
//!    Leave-One-Out (`LOOCV`) MoE-router task classification accuracy, and live domain prototype
//!    enrollment for 0ms prefill-time N-gram / profile switching.
//! 2. `ProfileSpec.moe_overrides`: Per-layer and **per-loop-pass** (`"all"`, `"pass1_only"`,
//!    `"loop_refine_only"`, `"pass2_only"`, `"pass3_only"`) router temperature sharpening,
//!    additive expert logit biases (`+delta` recruitment or `-1e4` causal expert lesioning),
//!    multiplicative post-top-k expert weight scaling, and shared-expert gate scaling.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::collections::hash_map::DefaultHasher;
use std::hash::Hash;
use std::sync::{Arc, RwLock, OnceLock};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::param_id::current_model_fingerprint;
use super::rank2_adapter::current_layer_visit_info;
use super::registry::{LayerLoopSpec, ProfileSpec};
use super::scanner::encode_prompt;

fn default_pass_scope() -> String {
    "all".to_string()
}

fn default_top_k_specialists() -> usize {
    16
}

fn default_true() -> bool {
    true
}

fn default_pool_mode() -> String {
    "hybrid".to_string()
}

/// Declarative per-layer / per-pass MoE expert routing & weighting override attached to `ProfileSpec.moe_overrides`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MoeExpertOverrideSpec {
    /// Physical layer allowlist (empty = applies to all MoE layers).
    #[serde(default)]
    pub layers: Vec<usize>,
    /// Optional virtual visit index allowlist (empty = applies to any visit matching `layers` + `pass_scope`).
    #[serde(default)]
    pub visits: Vec<usize>,
    /// Loop-pass selector:
    /// - `"all"` (default): all visits (`rep_idx >= 0`)
    /// - `"pass1_only"`: initial pass only (`rep_idx == 0`)
    /// - `"loop_refine_only"`: looped refinement passes only (`rep_idx >= 1`)
    /// - `"pass2_only"`: second visit only (`rep_idx == 1`)
    /// - `"pass3_only"`: third visit only (`rep_idx == 2`)
    #[serde(default = "default_pass_scope")]
    pub pass_scope: String,
    /// Optional router temperature `T > 0` (`logits <- logits / T` before softmax/sigmoid; `T < 1` sharpens specialists).
    #[serde(default)]
    pub router_temp: Option<f32>,
    /// Additive pre-selection logit biases `[(expert_id, delta_logit), ...]`.
    /// Use positive `delta_logit` (e.g. `+1.5..+4.0`) to recruit specialist experts,
    /// or `-1e4` to causally lesion/ablate specific experts from top-k selection.
    #[serde(default)]
    pub expert_logit_biases: Vec<(usize, f32)>,
    /// Multiplicative post-selection expert weight scales `[(expert_id, multiplier), ...]`.
    #[serde(default)]
    pub expert_weight_scales: Vec<(usize, f32)>,
    /// When `true`, re-normalizes post-scaled top-k weights so their sum matches the unscaled sum.
    /// When `false` (default), allows true amplitude amplification/attenuation of selected experts.
    #[serde(default)]
    pub renormalize_after_scale: bool,
    /// Optional multiplier on the shared expert gate (`Qwen4` / `Qwen3Next`).
    #[serde(default)]
    pub shared_expert_scale: Option<f32>,
}

impl MoeExpertOverrideSpec {
    #[inline]
    pub fn matches_visit(&self, visit_idx: usize, phys_idx: usize, rep_idx: usize) -> bool {
        if !self.layers.is_empty() && !self.layers.contains(&phys_idx) {
            return false;
        }
        if !self.visits.is_empty() && !self.visits.contains(&visit_idx) {
            return false;
        }
        match self.pass_scope.trim().to_ascii_lowercase().as_str() {
            "" | "all" | "*" => true,
            "pass1" | "pass1_only" | "anchor_only" => rep_idx == 0,
            "loop_refine_only" | "refine_only" | "loop_only" | "pass2_plus" => rep_idx >= 1,
            "pass2" | "pass2_only" => rep_idx == 1,
            "pass3" | "pass3_only" => rep_idx == 2,
            _ => true,
        }
    }

    pub fn hash_into(&self, h: &mut DefaultHasher) {
        self.layers.hash(h);
        self.visits.hash(h);
        self.pass_scope.hash(h);
        self.router_temp.map(f32::to_bits).hash(h);
        for &(e, b) in &self.expert_logit_biases {
            e.hash(h);
            b.to_bits().hash(h);
        }
        for &(e, s) in &self.expert_weight_scales {
            e.hash(h);
            s.to_bits().hash(h);
        }
        self.renormalize_after_scale.hash(h);
        self.shared_expert_scale.map(f32::to_bits).hash(h);
    }
}

/// Captured per-MoE-visit router summary for one forward pass on the current worker thread.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerRouterObservation {
    pub visit_idx: usize,
    pub phys_idx: usize,
    pub rep_idx: usize,
    pub num_tokens: usize,
    pub num_experts: usize,
    pub top_k: usize,
    /// Mean probability distribution across prompt tokens (`len == num_experts`, sums to ~1).
    pub mean_probs: Vec<f32>,
    /// Probability distribution at the final prompt token (`len == num_experts`, sums to ~1).
    pub last_probs: Vec<f32>,
    /// Shannon entropy `H(mean_probs)` in nats.
    pub mean_entropy: f32,
    /// Shannon entropy `H(last_probs)` in nats.
    pub last_entropy: f32,
    /// Scale-free normalized entropy `H(mean_probs) / ln(num_experts)` in `[0, 1]`.
    pub normalized_mean_entropy: f32,
    /// Scale-free normalized entropy `H(last_probs) / ln(num_experts)` in `[0, 1]`.
    pub normalized_last_entropy: f32,
    /// Optional mean shared-expert sigmoid gate across tokens (`Qwen4` / `Qwen3Next`).
    pub shared_gate_mean: Option<f32>,
}

thread_local! {
    static MOE_CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static MOE_CAPTURED_VISITS: RefCell<Vec<LayerRouterObservation>> = const { RefCell::new(Vec::new()) };
}

/// RAII guard enabling MoE router observation on the current worker thread.
pub struct MoeCaptureGuard {
    prev: bool,
}

impl Drop for MoeCaptureGuard {
    fn drop(&mut self) {
        MOE_CAPTURE_ACTIVE.with(|c| c.set(self.prev));
    }
}

/// Begin capturing MoE router distributions for the next forward pass on this thread.
pub fn enter_moe_capture() -> MoeCaptureGuard {
    MOE_CAPTURED_VISITS.with(|v| v.borrow_mut().clear());
    let prev = MOE_CAPTURE_ACTIVE.with(|c| c.replace(true));
    MoeCaptureGuard { prev }
}

/// Drain the captured MoE router observations from the last forward pass.
pub fn take_captured_moe_visits() -> Vec<LayerRouterObservation> {
    MOE_CAPTURED_VISITS.with(|v| std::mem::take(&mut *v.borrow_mut()))
}

/// Returns `true` if either router observation capture or `profile.spec.moe_overrides` is active.
/// Zero-cost thread-local check on the standard hot path.
#[inline]
pub fn is_moe_hook_active() -> bool {
    if MOE_CAPTURE_ACTIVE.with(|c| c.get()) {
        return true;
    }
    super::current_profile().is_some_and(|p| !p.spec.moe_overrides.is_empty())
}

#[inline]
pub fn is_moe_capture_active() -> bool {
    MOE_CAPTURE_ACTIVE.with(|c| c.get())
}

fn current_visit_triple() -> (usize, usize, usize) {
    match current_layer_visit_info() {
        Some((v, p, _, r)) => (v, p, r),
        None => (0, 0, 0),
    }
}

/// Apply matching `router_temp` and `expert_logit_biases` to 2D (`[N, E]`) or 3D (`[B, S, E]`) router logits.
pub fn apply_pre_router_overrides(logits: UniquePtr<MlxArray>, n_experts: usize) -> UniquePtr<MlxArray> {
    let Some(prof) = super::current_profile() else {
        return logits;
    };
    if prof.spec.moe_overrides.is_empty() || n_experts == 0 {
        return logits;
    }
    let (visit_idx, phys_idx, rep_idx) = current_visit_triple();
    let mut inv_temp = 1.0f32;
    let mut has_temp = false;
    let mut bias_vec: Option<Vec<f32>> = None;

    for ov in &prof.spec.moe_overrides {
        if !ov.matches_visit(visit_idx, phys_idx, rep_idx) {
            continue;
        }
        if let Some(t) = ov.router_temp
            && t.is_finite()
            && t > 1e-4
            && (t - 1.0).abs() > 1e-6
        {
            inv_temp /= t;
            has_temp = true;
        }
        if !ov.expert_logit_biases.is_empty() {
            let bv = bias_vec.get_or_insert_with(|| vec![0.0f32; n_experts]);
            for &(e, delta) in &ov.expert_logit_biases {
                if e < n_experts && delta.is_finite() {
                    bv[e] += delta;
                }
            }
        }
    }

    if !has_temp && bias_vec.is_none() {
        return logits;
    }

    let orig_dtype = mlxcel_core::array_dtype(&logits);
    let shape = mlxcel_core::array_shape(&logits);
    let mut work = mlxcel_core::astype(&logits, dtype::FLOAT32);
    if has_temp {
        work = mlxcel_core::multiply_scalar(&work, inv_temp);
    }
    if let Some(bv) = bias_vec {
        let b_shape: Vec<i32> = if shape.len() == 3 {
            vec![1, 1, n_experts as i32]
        } else {
            vec![1, n_experts as i32]
        };
        let b_arr = mlxcel_core::from_slice_f32(&bv, &b_shape);
        work = mlxcel_core::add(&work, &b_arr);
    }
    mlxcel_core::astype(&work, orig_dtype)
}

/// For `Inkling2Moe::route`, returns an optional `[1, n_experts]` f32 selection bias tensor
/// so large negative lesioning (`-1e4`) or positive recruitment biases override load-balancing
/// `self.bias` during `argpartition` after `sigmoid`.
pub fn inkling_selection_bias_override(n_experts: usize) -> Option<UniquePtr<MlxArray>> {
    let prof = super::current_profile()?;
    if prof.spec.moe_overrides.is_empty() || n_experts == 0 {
        return None;
    }
    let (visit_idx, phys_idx, rep_idx) = current_visit_triple();
    let mut sel_bias: Option<Vec<f32>> = None;
    for ov in &prof.spec.moe_overrides {
        if !ov.matches_visit(visit_idx, phys_idx, rep_idx) || ov.expert_logit_biases.is_empty() {
            continue;
        }
        let sb = sel_bias.get_or_insert_with(|| vec![0.0f32; n_experts]);
        for &(e, delta) in &ov.expert_logit_biases {
            if e < n_experts && delta.is_finite() {
                if delta <= -50.0 {
                    sb[e] += delta;
                } else if delta.abs() > 0.0 {
                    // Sigmoid derivative near 0.5 is 0.25; add smooth selection nudge so top-k reflects +delta.
                    sb[e] += 0.25 * delta;
                }
            }
        }
    }
    sel_bias.map(|v| mlxcel_core::from_slice_f32(&v, &[1, n_experts as i32]))
}

/// Apply matching `expert_weight_scales` to selected top-k weights (`[N, k]` or `[B, S, k]`).
pub fn apply_post_topk_overrides(
    topk_indices: &MlxArray,
    topk_weights: UniquePtr<MlxArray>,
    n_experts: usize,
) -> UniquePtr<MlxArray> {
    let Some(prof) = super::current_profile() else {
        return topk_weights;
    };
    if prof.spec.moe_overrides.is_empty() || n_experts == 0 {
        return topk_weights;
    }
    let (visit_idx, phys_idx, rep_idx) = current_visit_triple();
    let mut scales: Option<Vec<f32>> = None;
    let mut renorm = false;

    for ov in &prof.spec.moe_overrides {
        if !ov.matches_visit(visit_idx, phys_idx, rep_idx) || ov.expert_weight_scales.is_empty() {
            continue;
        }
        let sv = scales.get_or_insert_with(|| vec![1.0f32; n_experts]);
        for &(e, mult) in &ov.expert_weight_scales {
            if e < n_experts && mult.is_finite() {
                sv[e] *= mult;
            }
        }
        if ov.renormalize_after_scale {
            renorm = true;
        }
    }

    let Some(sv) = scales else {
        return topk_weights;
    };

    let orig_dtype = mlxcel_core::array_dtype(&topk_weights);
    let w_f32 = mlxcel_core::astype(&topk_weights, dtype::FLOAT32);
    let scale_table = mlxcel_core::from_slice_f32(&sv, &[n_experts as i32]);
    let picked_scales = mlxcel_core::take(&scale_table, topk_indices, 0);
    let mut scaled = mlxcel_core::multiply(&w_f32, &picked_scales);
    if renorm {
        let orig_sum = mlxcel_core::sum_axis(&w_f32, -1, true);
        let new_sum = mlxcel_core::add(
            &mlxcel_core::sum_axis(&scaled, -1, true),
            &mlxcel_core::from_slice_f32(&[1e-12], &[1]),
        );
        scaled = mlxcel_core::multiply(&mlxcel_core::divide(&scaled, &new_sum), &orig_sum);
    }
    mlxcel_core::astype(&scaled, orig_dtype)
}

/// Optional shared-expert gate multiplier on the current `(visit_idx, phys_idx, rep_idx)`.
pub fn apply_shared_gate_override(shared_gate: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    let Some(prof) = super::current_profile() else {
        return shared_gate;
    };
    if prof.spec.moe_overrides.is_empty() {
        return shared_gate;
    }
    let (visit_idx, phys_idx, rep_idx) = current_visit_triple();
    let mut mult = 1.0f32;
    let mut active = false;
    for ov in &prof.spec.moe_overrides {
        if ov.matches_visit(visit_idx, phys_idx, rep_idx)
            && let Some(s) = ov.shared_expert_scale
            && s.is_finite()
            && (s - 1.0).abs() > 1e-6
        {
            mult *= s;
            active = true;
        }
    }
    if !active {
        return shared_gate;
    }
    let orig_dtype = mlxcel_core::array_dtype(&shared_gate);
    let scaled = mlxcel_core::multiply_scalar(&mlxcel_core::astype(&shared_gate, dtype::FLOAT32), mult);
    mlxcel_core::astype(&scaled, orig_dtype)
}

fn shannon_entropy(probs: &[f32]) -> f32 {
    let sum: f64 = probs.iter().map(|&p| (p.max(0.0)) as f64).sum();
    if sum <= 1e-12 {
        return 0.0;
    }
    let mut h = 0.0f64;
    for &p in probs {
        let q = (p.max(0.0) as f64) / sum;
        if q > 1e-12 {
            h -= q * q.ln();
        }
    }
    h as f32
}

fn array_1d_to_f32(arr: &MlxArray) -> Vec<f32> {
    let f32_arr = mlxcel_core::astype(arr, dtype::FLOAT32);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Record router probability distributions `[tokens, n_experts]` when `MOE_CAPTURE_ACTIVE` is enabled.
/// `probs_are_normalized` should be `true` when rows already sum to 1 (`softmax`), or `false`
/// for unnormalized positive scores (`Inkling-2` `sigmoid`), which are row-normalized here.
pub fn observe_router_probabilities(
    probs_or_scores: &MlxArray,
    top_k: usize,
    probs_are_normalized: bool,
    shared_gate: Option<&MlxArray>,
) {
    if !MOE_CAPTURE_ACTIVE.with(|c| c.get()) {
        return;
    }
    let shape = mlxcel_core::array_shape(probs_or_scores);
    if shape.len() < 2 {
        return;
    }
    let n_experts = *shape.last().unwrap_or(&0);
    let tokens: i32 = shape[..shape.len() - 1].iter().product();
    if tokens <= 0 || n_experts <= 1 {
        return;
    }
    let flat_f32 = mlxcel_core::reshape(
        &mlxcel_core::astype(probs_or_scores, dtype::FLOAT32),
        &[tokens, n_experts],
    );
    let probs_2d = if probs_are_normalized {
        flat_f32
    } else {
        let row_sum = mlxcel_core::add(
            &mlxcel_core::sum_axis(&flat_f32, -1, true),
            &mlxcel_core::from_slice_f32(&[1e-12], &[1]),
        );
        mlxcel_core::divide(&flat_f32, &row_sum)
    };

    let last_slice = mlxcel_core::slice(&probs_2d, &[tokens - 1, 0], &[tokens, n_experts]);
    let last_1d = mlxcel_core::reshape(&last_slice, &[n_experts]);
    // For prompt-mean pooling, skip token 0 (`<bos>` / `<|im_start|>`) when `tokens > 2` so the
    // mean reflects semantic prompt tokens rather than the universal BOS spike.
    let mean_1d = if tokens > 2 {
        let content = mlxcel_core::slice(&probs_2d, &[1, 0], &[tokens, n_experts]);
        let s = mlxcel_core::sum_axis(&content, 0, false);
        mlxcel_core::multiply_scalar(&s, 1.0 / ((tokens - 1) as f32))
    } else if tokens == 2 {
        let s = mlxcel_core::sum_axis(&probs_2d, 0, false);
        mlxcel_core::multiply_scalar(&s, 0.5)
    } else {
        mlxcel_core::reshape(&probs_2d, &[n_experts])
    };

    let mean_probs = array_1d_to_f32(&mean_1d);
    let last_probs = array_1d_to_f32(&last_1d);
    if mean_probs.len() != n_experts as usize || last_probs.len() != n_experts as usize {
        return;
    }

    let shared_gate_mean = shared_gate.and_then(|sg| {
        let sg_flat = mlxcel_core::reshape(&mlxcel_core::astype(sg, dtype::FLOAT32), &[tokens]);
        let sg_m = mlxcel_core::multiply_scalar(
            &mlxcel_core::sum_axis(&sg_flat, 0, false),
            1.0 / (tokens as f32),
        );
        array_1d_to_f32(&sg_m).first().copied()
    });

    let max_h = (n_experts as f32).ln().max(1e-6);
    let mean_entropy = shannon_entropy(&mean_probs);
    let last_entropy = shannon_entropy(&last_probs);
    let (visit_idx, phys_idx, rep_idx) = current_visit_triple();

    let obs = LayerRouterObservation {
        visit_idx,
        phys_idx,
        rep_idx,
        num_tokens: tokens as usize,
        num_experts: n_experts as usize,
        top_k,
        mean_probs,
        last_probs,
        mean_entropy,
        last_entropy,
        normalized_mean_entropy: mean_entropy / max_h,
        normalized_last_entropy: last_entropy / max_h,
        shared_gate_mean,
    };

    MOE_CAPTURED_VISITS.with(|v| v.borrow_mut().push(obs));
}

/// Observe raw pre-softmax 2D/3D router logits (`gemma4::Router`, which runs top-k before softmax).
pub fn observe_router_raw_logits(raw_logits: &MlxArray, top_k: usize) {
    if !MOE_CAPTURE_ACTIVE.with(|c| c.get()) {
        return;
    }
    let logits_f32 = mlxcel_core::astype(raw_logits, dtype::FLOAT32);
    let full_probs = mlxcel_core::softmax(&logits_f32, -1);
    observe_router_probabilities(&full_probs, top_k, true, None);
}

// ── Enrolled Global Domain Router Prototypes & Dispatch Telemetry ────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrolledMoePrototypeSet {
    pub model_fingerprint: String,
    pub pool_mode: String,
    pub visit_indices: Vec<usize>,
    pub num_experts: usize,
    pub feature_dim: usize,
    /// Per-feature mean across enrolled training prompts for Z-standardization.
    pub feature_mean: Vec<f32>,
    /// Per-feature std across enrolled training prompts for Z-standardization.
    pub feature_std: Vec<f32>,
    /// Map `domain_label -> L2-normalized Z-score centroid vector [feature_dim]`.
    pub domain_centroids: BTreeMap<String, Vec<f32>>,
    /// Number of enrolled prompts per domain.
    pub domain_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeDispatchRecord {
    pub seq_id: u64,
    pub winning_domain: Option<String>,
    pub winning_cosine: f32,
    pub runner_up_domain: Option<String>,
    pub runner_up_cosine: f32,
    pub cosine_margin: f32,
    pub domain_scores: BTreeMap<String, f32>,
    pub mean_normalized_entropy: f32,
    pub selected_ngram_bank: Option<String>,
    pub promoted_profile: Option<String>,
    pub speculative_drafted_rounds: Option<usize>,
    pub speculative_proposed_tokens: Option<usize>,
    pub speculative_accepted_tokens: Option<usize>,
}

static MOE_PROTOTYPES: OnceLock<RwLock<Option<Arc<EnrolledMoePrototypeSet>>>> = OnceLock::new();
static MOE_DISPATCH_HISTORY: OnceLock<RwLock<Vec<MoeDispatchRecord>>> = OnceLock::new();

fn prototype_store() -> &'static RwLock<Option<Arc<EnrolledMoePrototypeSet>>> {
    MOE_PROTOTYPES.get_or_init(|| RwLock::new(None))
}

fn dispatch_store() -> &'static RwLock<Vec<MoeDispatchRecord>> {
    MOE_DISPATCH_HISTORY.get_or_init(|| RwLock::new(Vec::new()))
}

pub fn current_prototypes() -> Option<Arc<EnrolledMoePrototypeSet>> {
    prototype_store().read().ok().and_then(|g| g.clone())
}

pub fn clear_prototypes() {
    if let Ok(mut g) = prototype_store().write() {
        *g = None;
    }
}

pub fn prototypes_status_json() -> serde_json::Value {
    match current_prototypes() {
        Some(p) => serde_json::json!({
            "enrolled": true,
            "model_fingerprint": p.model_fingerprint,
            "pool_mode": p.pool_mode,
            "visit_indices": p.visit_indices,
            "num_experts": p.num_experts,
            "feature_dim": p.feature_dim,
            "domains": p.domain_counts,
        }),
        None => serde_json::json!({
            "enrolled": false,
            "model_fingerprint": current_model_fingerprint(),
            "domains": {},
        }),
    }
}

pub fn record_dispatch(rec: MoeDispatchRecord) {
    if let Ok(mut hist) = dispatch_store().write() {
        hist.push(rec);
        if hist.len() > 128 {
            let drain = hist.len() - 128;
            hist.drain(0..drain);
        }
    }
}

pub fn update_dispatch_speculative(
    seq_id: u64,
    drafted_rounds: usize,
    proposed_tokens: usize,
    accepted_tokens: usize,
) {
    if let Ok(mut hist) = dispatch_store().write() {
        if let Some(rec) = hist.iter_mut().rev().find(|r| r.seq_id == seq_id) {
            rec.speculative_drafted_rounds = Some(drafted_rounds);
            rec.speculative_proposed_tokens = Some(proposed_tokens);
            rec.speculative_accepted_tokens = Some(accepted_tokens);
        } else {
            hist.push(MoeDispatchRecord {
                seq_id,
                winning_domain: None,
                winning_cosine: 0.0,
                runner_up_domain: None,
                runner_up_cosine: 0.0,
                cosine_margin: 0.0,
                domain_scores: BTreeMap::new(),
                mean_normalized_entropy: 0.0,
                selected_ngram_bank: None,
                promoted_profile: None,
                speculative_drafted_rounds: Some(drafted_rounds),
                speculative_proposed_tokens: Some(proposed_tokens),
                speculative_accepted_tokens: Some(accepted_tokens),
            });
            if hist.len() > 128 {
                let drain = hist.len() - 128;
                hist.drain(0..drain);
            }
        }
    }
}

pub fn last_dispatch_json() -> serde_json::Value {
    let Ok(hist) = dispatch_store().read() else {
        return serde_json::json!({ "last": null, "recent": [] });
    };
    let last = hist.last().cloned();
    let recent: Vec<MoeDispatchRecord> = hist.iter().rev().take(16).cloned().collect();
    serde_json::json!({
        "count": hist.len(),
        "last": last,
        "recent": recent,
    })
}

pub fn clear_dispatch_history() {
    if let Ok(mut hist) = dispatch_store().write() {
        hist.clear();
    }
}

fn pooled_visit_probs(obs: &LayerRouterObservation, pool_mode: &str) -> Vec<f32> {
    match pool_mode {
        "prompt_mean" | "mean" => obs.mean_probs.clone(),
        "last_token" | "last" => obs.last_probs.clone(),
        _ => {
            // `"hybrid"`: 0.65 * content-token prompt mean + 0.35 * final-position summary
            obs.mean_probs
                .iter()
                .zip(obs.last_probs.iter())
                .map(|(&m, &l)| 0.65 * m + 0.35 * l)
                .collect()
        }
    }
}

fn extract_feature_vector(
    visits: &[LayerRouterObservation],
    selected_visits: &[usize],
    num_experts: usize,
    pool_mode: &str,
) -> Vec<f32> {
    let mut by_visit: HashMap<usize, &LayerRouterObservation> = HashMap::with_capacity(visits.len());
    for v in visits {
        by_visit.insert(v.visit_idx, v);
    }
    let mut feat = Vec::with_capacity(selected_visits.len() * num_experts);
    for &vid in selected_visits {
        if let Some(obs) = by_visit.get(&vid)
            && obs.num_experts == num_experts
        {
            // Square-root Hellinger map `sqrt(p_e)` turns simplex probabilities into unit-sphere
            // points where inner product equals Bhattacharyya affinity!
            for p in pooled_visit_probs(obs, pool_mode) {
                feat.push(p.max(0.0).sqrt());
            }
        } else {
            feat.extend(std::iter::repeat_n(0.0, num_experts));
        }
    }
    feat
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-9 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn dot_cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum::<f64>() as f32
}

/// Classify a freshly captured prefill's MoE router observations against enrolled prototypes.
pub fn classify_captured_visits(
    visits: &[LayerRouterObservation],
) -> Option<(String, f32, Option<String>, f32, BTreeMap<String, f32>)> {
    let protos = current_prototypes()?;
    if visits.is_empty() || protos.domain_centroids.is_empty() {
        return None;
    }
    let raw = extract_feature_vector(
        visits,
        &protos.visit_indices,
        protos.num_experts,
        &protos.pool_mode,
    );
    if raw.len() != protos.feature_dim {
        return None;
    }
    let mut z: Vec<f32> = raw
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let sd = protos.feature_std[i];
            if sd > 1e-6 {
                (x - protos.feature_mean[i]) / sd
            } else {
                0.0
            }
        })
        .collect();
    l2_normalize(&mut z);

    let mut scores = BTreeMap::new();
    let mut ranked: Vec<(String, f32)> = Vec::with_capacity(protos.domain_centroids.len());
    for (dom, cent) in &protos.domain_centroids {
        let c = dot_cos(&z, cent);
        scores.insert(dom.clone(), (c * 10000.0).round() / 10000.0);
        ranked.push((dom.clone(), c));
    }
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let (win_dom, win_cos) = ranked.first()?.clone();
    let (run_dom, run_cos) = match ranked.get(1) {
        Some((d, c)) => (Some(d.clone()), *c),
        None => (None, 0.0),
    };
    Some((win_dom, win_cos, run_dom, run_cos, scores))
}

// ── `POST /v1/special/moe/probe` Schemas & Worker Executor ───────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct MoeProbeRequest {
    pub prompts: Vec<String>,
    /// Optional domain/task/format labels parallel to `prompts` (enables specialist `ExpertId`
    /// contrast discovery, LOOCV classification accuracy, and optional prototype enrollment).
    #[serde(default)]
    pub labels: Vec<String>,
    /// Pooling mode over prompt token router distributions: `"hybrid"` (default), `"prompt_mean"`, or `"last_token"`.
    #[serde(default = "default_pool_mode")]
    pub pool_mode: String,
    /// Optional virtual-visit range `[start_visit, end_visit)` used for prototype feature vectors.
    /// When omitted, defaults to `[V / 6, V)` (skipping only the shallowest lexical-tokenization MoE layers).
    #[serde(default)]
    pub visit_band: Option<(usize, usize)>,
    /// Number of top specialist `ExpertId`s (`"<layer>.expert#<id>"`) to return per domain (default `16`).
    #[serde(default = "default_top_k_specialists")]
    pub top_k_specialists: usize,
    /// Enroll domain prototypes into the live server for automatic prefill-time N-gram / profile switching.
    #[serde(default)]
    pub enroll_prototypes: bool,
    /// Clear existing prototypes before enrolling (default `false`; merges/overwrites when `true` or fresh).
    #[serde(default)]
    pub clear_existing_prototypes: bool,
    /// Include per-visit top-4 expert lists for every prompt in the response (default `true`).
    #[serde(default = "default_true")]
    pub include_per_visit_trace: bool,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub prompt_template: Option<String>,
    #[serde(default)]
    pub raw_mode: bool,
    /// Optional `moe_overrides` active during this probe (e.g. to verify expert lesioning/recruitment shifts).
    #[serde(default)]
    pub moe_overrides: Vec<MoeExpertOverrideSpec>,
    /// Optional dynamic `layer_loops` active during this probe (e.g. to inspect Pass 1 vs Pass 2 routing).
    #[serde(default)]
    pub layer_loops: Vec<LayerLoopSpec>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompactVisitTrace {
    pub visit_idx: usize,
    pub phys_idx: usize,
    pub rep_idx: usize,
    pub mean_entropy: f32,
    pub last_entropy: f32,
    pub normalized_mean_entropy: f32,
    pub shared_gate_mean: Option<f32>,
    pub top_experts: Vec<(usize, f32)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptMoeSummary {
    pub prompt_index: usize,
    pub label: Option<String>,
    pub num_tokens: usize,
    pub mean_entropy: f32,
    pub last_entropy: f32,
    pub normalized_mean_entropy: f32,
    pub normalized_last_entropy: f32,
    pub mean_shared_gate: Option<f32>,
    pub predicted_domain: Option<String>,
    pub predicted_cosine: Option<f32>,
    pub domain_scores: BTreeMap<String, f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub visits: Vec<CompactVisitTrace>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PassRoutingSummary {
    pub rep_idx: usize,
    pub num_visits: usize,
    pub physical_layers: Vec<usize>,
    pub mean_entropy: f32,
    pub normalized_mean_entropy: f32,
    pub last_entropy: f32,
    pub normalized_last_entropy: f32,
    /// Mean cosine similarity of expert probability distributions vs Pass 1 (`rep_idx == 0`) on the same `phys_idx`.
    pub cosine_vs_pass1_same_phys: Option<f32>,
    /// Mean top-8 expert Jaccard overlap vs Pass 1 (`rep_idx == 0`) on the same `phys_idx`.
    pub top8_jaccard_vs_pass1_same_phys: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExpertSpecialistEntry {
    /// Canonical MoE Expert ID (`"<phys_idx>.expert#<expert>"` on Pass 1, or `"v<visit_idx>(L<phys_idx>.p<rep+1>).expert#<expert>"` on multi-pass).
    pub expert_id: String,
    pub visit_idx: usize,
    pub phys_idx: usize,
    pub rep_idx: usize,
    pub expert: usize,
    pub domain_mean_prob: f32,
    pub rest_mean_prob: f32,
    pub prob_ratio: f32,
    pub welch_t_snr: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct DomainRoutingAnalysis {
    pub visit_indices_used: Vec<usize>,
    pub feature_dim: usize,
    pub loocv_correct: usize,
    pub loocv_total: usize,
    pub loocv_accuracy: f32,
    pub confusion_matrix: BTreeMap<String, BTreeMap<String, usize>>,
    pub inter_domain_centroid_cosine: BTreeMap<String, BTreeMap<String, f32>>,
    pub domain_specialists: BTreeMap<String, Vec<ExpertSpecialistEntry>>,
    /// Ready-to-paste `moe_overrides` (`expert_logit_biases` = `-1e4`) for causal top-specialist lesioning per domain.
    pub suggested_lesion_overrides: BTreeMap<String, Vec<MoeExpertOverrideSpec>>,
    /// Ready-to-paste `moe_overrides` (`pass_scope: "loop_refine_only"`) for variable-expert Pass-2 specialist amplification.
    pub suggested_loop_amplify_overrides: BTreeMap<String, Vec<MoeExpertOverrideSpec>>,
    pub enrolled_prototypes: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MoeProbeReport {
    pub model_fingerprint: String,
    pub is_moe_model: bool,
    pub num_moe_visits: usize,
    pub num_physical_moe_layers: usize,
    pub num_experts: usize,
    pub top_k_per_tok: usize,
    pub pool_mode: String,
    pub elapsed_ms: u64,
    pub pass_progression: Vec<PassRoutingSummary>,
    pub per_prompt: Vec<PromptMoeSummary>,
    pub domain_analysis: Option<DomainRoutingAnalysis>,
}

fn run_single_prefill_for_moe(
    model: &LoadedModel,
    tokens: &[i32],
    temp_profile: Option<Arc<super::ResolvedProfile>>,
) -> Result<Vec<LayerRouterObservation>> {
    use mlxcel_core::cache::LayerStateForward;
    use mlxcel_core::generate::LanguageModel;

    let prev_prof = super::current_profile();
    super::set_active_profile(temp_profile);
    let _cap = enter_moe_capture();

    let res = (|| -> Result<()> {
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
                .map_err(|e| anyhow::anyhow!("moe probe forward_layer_state failed: {e}"))?
        } else {
            let mut caches = match active_schedule.as_deref() {
                Some(sched) => (0..sched.len())
                    .map(|_| mlxcel_core::layers::KVCache::new())
                    .collect(),
                None => model.make_caches(),
            };
            model.forward_last_logits(&input_ids, &mut caches, None, last_pos)
        };
        mlxcel_core::eval(&logits);
        Ok(())
    })();

    let visits = take_captured_moe_visits();
    super::set_active_profile(prev_prof);
    mlxcel_core::clear_memory_cache();
    res?;
    Ok(visits)
}

fn build_ephemeral_probe_profile(
    moe_overrides: &[MoeExpertOverrideSpec],
    layer_loops: &[LayerLoopSpec],
) -> Option<Arc<super::ResolvedProfile>> {
    if moe_overrides.is_empty() && layer_loops.is_empty() {
        return None;
    }
    let mut spec = ProfileSpec::default();
    spec.moe_overrides = moe_overrides.to_vec();
    spec.layer_loops = layer_loops.to_vec();
    Some(Arc::new(super::ResolvedProfile {
        name: "__ephemeral_moe_probe__".to_string(),
        revision: 0,
        adapter_cache_salt: Some("ephemeral_moe_probe".to_string()),
        spec,
        decoding_policy: Arc::new(super::DecodingPolicySpec::default()),
        resolved_ple_paths: Vec::new(),
        ple_overlay: None,
        resolved_rank2: Vec::new(),
        rank2_adapters: None,
        resolved_persona: None,
        persona_cartridge: None,
        layer_loops: Arc::new(layer_loops.to_vec()),
        adaptive_loops: Arc::new(Vec::new()),
        monitors: None,
        param_patches: None,
        decode_dynamics: None,
    }))
}

fn top_m_experts(probs: &[f32], m: usize) -> Vec<(usize, f32)> {
    let mut idx_val: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    idx_val.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    idx_val.truncate(m);
    for item in &mut idx_val {
        item.1 = (item.1 * 10000.0).round() / 10000.0;
    }
    idx_val
}

pub fn execute_moe_probe(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &MoeProbeRequest,
) -> Result<MoeProbeReport> {
    if req.prompts.is_empty() {
        bail!("'prompts' must contain at least one prompt");
    }
    if !req.labels.is_empty() && req.labels.len() != req.prompts.len() {
        bail!(
            "'labels' length ({}) must match 'prompts' length ({}) or be empty",
            req.labels.len(),
            req.prompts.len()
        );
    }

    let t0 = Instant::now();
    let temp_prof = build_ephemeral_probe_profile(&req.moe_overrides, &req.layer_loops);
    let mut all_visits: Vec<Vec<LayerRouterObservation>> = Vec::with_capacity(req.prompts.len());
    let mut token_counts: Vec<usize> = Vec::with_capacity(req.prompts.len());

    let mut encoded_seqs: Vec<Vec<i32>> = Vec::with_capacity(req.prompts.len());
    for prompt in &req.prompts {
        let tokens = encode_prompt(
            tokenizer,
            prompt,
            req.no_think,
            req.prompt_template.as_deref(),
            req.raw_mode,
        )?;
        token_counts.push(tokens.len());
        encoded_seqs.push(tokens);
    }

    if temp_prof.is_none()
        && let LoadedModel::HyV4(hy) = model
        && let Some(flash) = hy.as_flash()
    {
        use mlxcel_core::generate::LanguageModel;
        static MOE_OBS_CACHE: OnceLock<
            RwLock<(String, HashMap<Vec<i32>, Vec<LayerRouterObservation>>)>,
        > = OnceLock::new();
        let cache_lock =
            MOE_OBS_CACHE.get_or_init(|| RwLock::new((String::new(), HashMap::new())));
        let fp = format!(
            "{}|{:?}",
            current_model_fingerprint(),
            super::active_layer_schedule(model.num_layers())
        );

        let mut missing_seqs: Vec<Vec<i32>> = Vec::new();
        {
            let mut g = cache_lock.write().unwrap();
            if g.0 != fp {
                g.0 = fp.clone();
                g.1.clear();
            }
            for toks in &encoded_seqs {
                if !g.1.contains_key(toks) && !missing_seqs.contains(toks) {
                    missing_seqs.push(toks.clone());
                }
            }
        }
        if !missing_seqs.is_empty() {
            let prev_prof = super::current_profile();
            super::set_active_profile(None);
            let computed = flash.collect_multi_prompt_moe_router(&missing_seqs);
            super::set_active_profile(prev_prof);
            let mut g = cache_lock.write().unwrap();
            if g.1.len() + computed.len() > 1024 {
                g.1.clear();
            }
            for (seq, obs) in missing_seqs.into_iter().zip(computed) {
                g.1.insert(seq, obs);
            }
        }
        let g = cache_lock.read().unwrap();
        for toks in &encoded_seqs {
            all_visits.push(g.1.get(toks).cloned().unwrap_or_default());
        }
    } else {
        for tokens in &encoded_seqs {
            let visits = run_single_prefill_for_moe(model, tokens, temp_prof.clone())?;
            all_visits.push(visits);
        }
    }

    let first_visits = &all_visits[0];
    if first_visits.is_empty() {
        return Ok(MoeProbeReport {
            model_fingerprint: current_model_fingerprint(),
            is_moe_model: false,
            num_moe_visits: 0,
            num_physical_moe_layers: 0,
            num_experts: 0,
            top_k_per_tok: 0,
            pool_mode: req.pool_mode.clone(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            pass_progression: Vec::new(),
            per_prompt: Vec::new(),
            domain_analysis: None,
        });
    }

    let num_moe_visits = first_visits.len();
    let num_experts = first_visits[0].num_experts;
    let top_k_per_tok = first_visits[0].top_k;
    let mut phys_set: Vec<usize> = first_visits.iter().map(|v| v.phys_idx).collect();
    phys_set.sort_unstable();
    phys_set.dedup();
    let num_physical_moe_layers = phys_set.len();
    let has_multi_pass = first_visits.iter().any(|v| v.rep_idx > 0);

    // 1. Pass-by-pass progression (`rep_idx = 0, 1, 2...`)
    let max_rep = first_visits.iter().map(|v| v.rep_idx).max().unwrap_or(0);
    let mut pass_progression = Vec::with_capacity(max_rep + 1);
    for rep in 0..=max_rep {
        let mut h_mean_sum = 0.0f64;
        let mut h_last_sum = 0.0f64;
        let mut nh_mean_sum = 0.0f64;
        let mut nh_last_sum = 0.0f64;
        let mut cnt = 0usize;
        let mut cos_sum = 0.0f64;
        let mut jac_sum = 0.0f64;
        let mut cmp_cnt = 0usize;
        let mut rep_phys = Vec::new();

        for p_visits in &all_visits {
            let mut pass1_by_phys: HashMap<usize, &LayerRouterObservation> = HashMap::new();
            for v in p_visits {
                if v.rep_idx == 0 {
                    pass1_by_phys.insert(v.phys_idx, v);
                }
            }
            for v in p_visits.iter().filter(|v| v.rep_idx == rep) {
                if !rep_phys.contains(&v.phys_idx) {
                    rep_phys.push(v.phys_idx);
                }
                h_mean_sum += v.mean_entropy as f64;
                h_last_sum += v.last_entropy as f64;
                nh_mean_sum += v.normalized_mean_entropy as f64;
                nh_last_sum += v.normalized_last_entropy as f64;
                cnt += 1;

                if rep > 0
                    && let Some(p1) = pass1_by_phys.get(&v.phys_idx)
                {
                    let mut a = pooled_visit_probs(p1, &req.pool_mode);
                    let mut b = pooled_visit_probs(v, &req.pool_mode);
                    let top_a: Vec<usize> = top_m_experts(&a, 8).into_iter().map(|x| x.0).collect();
                    let top_b: Vec<usize> = top_m_experts(&b, 8).into_iter().map(|x| x.0).collect();
                    let inter = top_a.iter().filter(|x| top_b.contains(x)).count();
                    let union = (top_a.len() + top_b.len() - inter).max(1);
                    jac_sum += (inter as f64) / (union as f64);
                    l2_normalize(&mut a);
                    l2_normalize(&mut b);
                    cos_sum += dot_cos(&a, &b) as f64;
                    cmp_cnt += 1;
                }
            }
        }
        if cnt > 0 {
            rep_phys.sort_unstable();
            let inv = 1.0 / (cnt as f64);
            pass_progression.push(PassRoutingSummary {
                rep_idx: rep,
                num_visits: cnt / all_visits.len().max(1),
                physical_layers: rep_phys,
                mean_entropy: ((h_mean_sum * inv) * 10000.0).round() as f32 / 10000.0,
                normalized_mean_entropy: ((nh_mean_sum * inv) * 10000.0).round() as f32 / 10000.0,
                last_entropy: ((h_last_sum * inv) * 10000.0).round() as f32 / 10000.0,
                normalized_last_entropy: ((nh_last_sum * inv) * 10000.0).round() as f32 / 10000.0,
                cosine_vs_pass1_same_phys: (cmp_cnt > 0)
                    .then(|| ((cos_sum / cmp_cnt as f64) * 10000.0).round() as f32 / 10000.0),
                top8_jaccard_vs_pass1_same_phys: (cmp_cnt > 0)
                    .then(|| ((jac_sum / cmp_cnt as f64) * 10000.0).round() as f32 / 10000.0),
            });
        }
    }

    // 2. Domain specialist discovery, LOOCV, and optional prototype enrollment
    let mut loocv_preds: Vec<Option<(String, f32, BTreeMap<String, f32>)>> =
        vec![None; req.prompts.len()];

    let domain_analysis = if !req.labels.is_empty() {
        let all_vids: Vec<usize> = first_visits.iter().map(|v| v.visit_idx).collect();
        let (b_start, b_end) = req.visit_band.unwrap_or_else(|| {
            let max_v = all_vids.iter().copied().max().unwrap_or(0) + 1;
            // Skip the bottom ~15% shallow lexical MoE layers so prototypes capture task/concept routing!
            (max_v / 6, max_v)
        });
        let mut selected_visits: Vec<usize> = all_vids
            .iter()
            .copied()
            .filter(|&v| v >= b_start && v < b_end)
            .collect();
        if selected_visits.is_empty() {
            selected_visits = all_vids;
        }
        let feat_dim = selected_visits.len() * num_experts;
        let n_prompts = req.prompts.len();

        let raw_feats: Vec<Vec<f32>> = all_visits
            .iter()
            .map(|vis| extract_feature_vector(vis, &selected_visits, num_experts, &req.pool_mode))
            .collect();

        // Global Z-standardization stats
        let mut feat_mean = vec![0.0f32; feat_dim];
        let mut feat_std = vec![0.0f32; feat_dim];
        for d in 0..feat_dim {
            let m = raw_feats.iter().map(|r| r[d] as f64).sum::<f64>() / (n_prompts as f64);
            let var = raw_feats
                .iter()
                .map(|r| {
                    let diff = (r[d] as f64) - m;
                    diff * diff
                })
                .sum::<f64>()
                / ((n_prompts.max(2) - 1) as f64);
            feat_mean[d] = m as f32;
            feat_std[d] = var.sqrt() as f32;
        }

        let mut unique_domains: Vec<String> = req.labels.clone();
        unique_domains.sort();
        unique_domains.dedup();

        // Strictly leak-free Leave-One-Out Cross-Validation (mean/std & centroids recomputed on N-1!)
        let mut loocv_correct = 0usize;
        let mut loocv_total = 0usize;
        let mut confusion: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        for dom in &unique_domains {
            let mut row = BTreeMap::new();
            for d2 in &unique_domains {
                row.insert(d2.clone(), 0);
            }
            confusion.insert(dom.clone(), row);
        }

        if unique_domains.len() >= 2 && n_prompts >= unique_domains.len() + 1 {
            for hold in 0..n_prompts {
                let n_train = (n_prompts - 1) as f64;
                let mut tr_mean = vec![0.0f32; feat_dim];
                let mut tr_std = vec![0.0f32; feat_dim];
                for d in 0..feat_dim {
                    let mut s = 0.0f64;
                    for (i, r) in raw_feats.iter().enumerate() {
                        if i != hold {
                            s += r[d] as f64;
                        }
                    }
                    let m = s / n_train;
                    let mut v = 0.0f64;
                    for (i, r) in raw_feats.iter().enumerate() {
                        if i != hold {
                            let diff = (r[d] as f64) - m;
                            v += diff * diff;
                        }
                    }
                    tr_mean[d] = m as f32;
                    tr_std[d] = (v / (n_train - 1.0).max(1.0)).sqrt() as f32;
                }

                let z_vec = |raw: &[f32]| -> Vec<f32> {
                    let mut z: Vec<f32> = raw
                        .iter()
                        .enumerate()
                        .map(|(d, &x)| {
                            if tr_std[d] > 1e-6 {
                                (x - tr_mean[d]) / tr_std[d]
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    l2_normalize(&mut z);
                    z
                };

                let mut cents: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                for (i, r) in raw_feats.iter().enumerate() {
                    if i == hold {
                        continue;
                    }
                    let zi = z_vec(r);
                    let entry = cents
                        .entry(req.labels[i].clone())
                        .or_insert_with(|| vec![0.0f32; feat_dim]);
                    for d in 0..feat_dim {
                        entry[d] += zi[d];
                    }
                    *counts.entry(req.labels[i].clone()).or_insert(0) += 1;
                }
                for cent in cents.values_mut() {
                    l2_normalize(cent);
                }

                if counts.get(&req.labels[hold]).copied().unwrap_or(0) > 0 {
                    let zh = z_vec(&raw_feats[hold]);
                    let mut sc_map = BTreeMap::new();
                    let mut best_dom = String::new();
                    let mut best_cos = f32::NEG_INFINITY;
                    for (dom, cent) in &cents {
                        let c = dot_cos(&zh, cent);
                        sc_map.insert(dom.clone(), (c * 10000.0).round() / 10000.0);
                        if c > best_cos {
                            best_cos = c;
                            best_dom = dom.clone();
                        }
                    }
                    loocv_total += 1;
                    if best_dom == req.labels[hold] {
                        loocv_correct += 1;
                    }
                    if let Some(r) = confusion.get_mut(&req.labels[hold])
                        && let Some(cell) = r.get_mut(&best_dom)
                    {
                        *cell += 1;
                    }
                    loocv_preds[hold] = Some((
                        best_dom,
                        (best_cos * 10000.0).round() / 10000.0,
                        sc_map,
                    ));
                }
            }
        }

        // Full-dataset centroids + specialist Welch-t discovery
        let mut full_centroids: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (i, r) in raw_feats.iter().enumerate() {
            let mut z: Vec<f32> = r
                .iter()
                .enumerate()
                .map(|(d, &x)| {
                    if feat_std[d] > 1e-6 {
                        (x - feat_mean[d]) / feat_std[d]
                    } else {
                        0.0
                    }
                })
                .collect();
            l2_normalize(&mut z);
            let entry = full_centroids
                .entry(req.labels[i].clone())
                .or_insert_with(|| vec![0.0f32; feat_dim]);
            for d in 0..feat_dim {
                entry[d] += z[d];
            }
            *domain_counts.entry(req.labels[i].clone()).or_insert(0) += 1;
        }
        for cent in full_centroids.values_mut() {
            l2_normalize(cent);
        }

        let mut inter_cos: BTreeMap<String, BTreeMap<String, f32>> = BTreeMap::new();
        for (d1, c1) in &full_centroids {
            let mut row = BTreeMap::new();
            for (d2, c2) in &full_centroids {
                row.insert(d2.clone(), (dot_cos(c1, c2) * 10000.0).round() / 10000.0);
            }
            inter_cos.insert(d1.clone(), row);
        }

        // Contrastive specialist ExpertId ranking across all MoE visits
        let mut domain_specialists: BTreeMap<String, Vec<ExpertSpecialistEntry>> = BTreeMap::new();
        let mut suggested_lesion: BTreeMap<String, Vec<MoeExpertOverrideSpec>> = BTreeMap::new();
        let mut suggested_amplify: BTreeMap<String, Vec<MoeExpertOverrideSpec>> = BTreeMap::new();

        // Pre-pool `[prompt_idx][visit_pos][expert]`
        let pooled_all: Vec<Vec<Vec<f32>>> = all_visits
            .iter()
            .map(|vis| {
                vis.iter()
                    .map(|obs| pooled_visit_probs(obs, &req.pool_mode))
                    .collect()
            })
            .collect();

        for dom in &unique_domains {
            let pos_idx: Vec<usize> = req
                .labels
                .iter()
                .enumerate()
                .filter_map(|(i, l)| (l == dom).then_some(i))
                .collect();
            let neg_idx: Vec<usize> = req
                .labels
                .iter()
                .enumerate()
                .filter_map(|(i, l)| (l != dom).then_some(i))
                .collect();
            if pos_idx.is_empty() || neg_idx.is_empty() {
                continue;
            }
            let mut candidates: Vec<ExpertSpecialistEntry> = Vec::new();
            for (v_pos, v_meta) in first_visits.iter().enumerate() {
                // Focus specialist ranking on mid-to-deep visits (`selected_visits`)
                if !selected_visits.contains(&v_meta.visit_idx) {
                    continue;
                }
                for e in 0..num_experts {
                    let n_p = pos_idx.len() as f64;
                    let n_n = neg_idx.len() as f64;
                    let mp = pos_idx
                        .iter()
                        .map(|&i| pooled_all[i].get(v_pos).and_then(|vv| vv.get(e)).copied().unwrap_or(0.0) as f64)
                        .sum::<f64>()
                        / n_p;
                    let mn = neg_idx
                        .iter()
                        .map(|&i| pooled_all[i].get(v_pos).and_then(|vv| vv.get(e)).copied().unwrap_or(0.0) as f64)
                        .sum::<f64>()
                        / n_n;
                    if mp <= mn + 1e-5 {
                        continue;
                    }
                    let vp = if pos_idx.len() > 1 {
                        pos_idx
                            .iter()
                            .map(|&i| {
                                let x = pooled_all[i][v_pos][e] as f64 - mp;
                                x * x
                            })
                            .sum::<f64>()
                            / (n_p - 1.0)
                    } else {
                        1e-6
                    };
                    let vn = if neg_idx.len() > 1 {
                        neg_idx
                            .iter()
                            .map(|&i| {
                                let x = pooled_all[i][v_pos][e] as f64 - mn;
                                x * x
                            })
                            .sum::<f64>()
                            / (n_n - 1.0)
                    } else {
                        1e-6
                    };
                    let se = ((vp / n_p) + (vn / n_n)).sqrt().max(1e-5);
                    let t_snr = ((mp - mn) / se) as f32;
                    let ratio = ((mp + 1e-4) / (mn + 1e-4)) as f32;
                    let expert_id = if has_multi_pass {
                        format!(
                            "v{}(L{}.p{}).expert#{}",
                            v_meta.visit_idx,
                            v_meta.phys_idx,
                            v_meta.rep_idx + 1,
                            e
                        )
                    } else {
                        format!("{}.expert#{}", v_meta.phys_idx, e)
                    };
                    candidates.push(ExpertSpecialistEntry {
                        expert_id,
                        visit_idx: v_meta.visit_idx,
                        phys_idx: v_meta.phys_idx,
                        rep_idx: v_meta.rep_idx,
                        expert: e,
                        domain_mean_prob: (mp * 10000.0).round() as f32 / 10000.0,
                        rest_mean_prob: (mn * 10000.0).round() as f32 / 10000.0,
                        prob_ratio: (ratio * 100.0).round() / 100.0,
                        welch_t_snr: (t_snr * 100.0).round() / 100.0,
                    });
                }
            }
            candidates.sort_by(|a, b| {
                b.welch_t_snr
                    .partial_cmp(&a.welch_t_snr)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            candidates.truncate(req.top_k_specialists.max(1));

            // Group top specialists by `phys_idx` to emit ready-to-use lesion & variable-loop overrides!
            let mut by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for sp in &candidates {
                let list = by_layer.entry(sp.phys_idx).or_default();
                if !list.contains(&sp.expert) {
                    list.push(sp.expert);
                }
            }
            let lesion_specs: Vec<MoeExpertOverrideSpec> = by_layer
                .iter()
                .map(|(&layer, exps)| MoeExpertOverrideSpec {
                    layers: vec![layer],
                    visits: Vec::new(),
                    pass_scope: "all".to_string(),
                    router_temp: None,
                    expert_logit_biases: exps.iter().map(|&e| (e, -10000.0)).collect(),
                    expert_weight_scales: Vec::new(),
                    renormalize_after_scale: false,
                    shared_expert_scale: None,
                })
                .collect();
            let amplify_specs: Vec<MoeExpertOverrideSpec> = by_layer
                .iter()
                .map(|(&layer, exps)| MoeExpertOverrideSpec {
                    layers: vec![layer],
                    visits: Vec::new(),
                    pass_scope: "loop_refine_only".to_string(),
                    router_temp: Some(0.75),
                    expert_logit_biases: exps.iter().map(|&e| (e, 1.5)).collect(),
                    expert_weight_scales: exps.iter().map(|&e| (e, 1.35)).collect(),
                    renormalize_after_scale: false,
                    shared_expert_scale: None,
                })
                .collect();

            suggested_lesion.insert(dom.clone(), lesion_specs);
            suggested_amplify.insert(dom.clone(), amplify_specs);
            domain_specialists.insert(dom.clone(), candidates);
        }

        if req.enroll_prototypes {
            if req.clear_existing_prototypes {
                clear_prototypes();
            }
            let set = EnrolledMoePrototypeSet {
                model_fingerprint: current_model_fingerprint(),
                pool_mode: req.pool_mode.clone(),
                visit_indices: selected_visits.clone(),
                num_experts,
                feature_dim: feat_dim,
                feature_mean: feat_mean,
                feature_std: feat_std,
                domain_centroids: full_centroids,
                domain_counts,
            };
            if let Ok(mut g) = prototype_store().write() {
                *g = Some(Arc::new(set));
            }
        }

        let loocv_acc = if loocv_total > 0 {
            ((loocv_correct as f64 / loocv_total as f64) * 10000.0).round() as f32 / 10000.0
        } else {
            0.0
        };

        Some(DomainRoutingAnalysis {
            visit_indices_used: selected_visits,
            feature_dim: feat_dim,
            loocv_correct,
            loocv_total,
            loocv_accuracy: loocv_acc,
            confusion_matrix: confusion,
            inter_domain_centroid_cosine: inter_cos,
            domain_specialists,
            suggested_lesion_overrides: suggested_lesion,
            suggested_loop_amplify_overrides: suggested_amplify,
            enrolled_prototypes: req.enroll_prototypes,
        })
    } else {
        // Unlabeled probe: if global prototypes are already enrolled, classify every prompt!
        for (i, vis) in all_visits.iter().enumerate() {
            if let Some((win_dom, win_cos, _, _, scores)) = classify_captured_visits(vis) {
                loocv_preds[i] = Some((win_dom, (win_cos * 10000.0).round() / 10000.0, scores));
            }
        }
        None
    };

    // 3. Build per-prompt summaries
    let mut per_prompt = Vec::with_capacity(req.prompts.len());
    for (idx, vis) in all_visits.iter().enumerate() {
        let nv = vis.len().max(1) as f32;
        let mean_entropy = vis.iter().map(|v| v.mean_entropy).sum::<f32>() / nv;
        let last_entropy = vis.iter().map(|v| v.last_entropy).sum::<f32>() / nv;
        let norm_mean_h = vis.iter().map(|v| v.normalized_mean_entropy).sum::<f32>() / nv;
        let norm_last_h = vis.iter().map(|v| v.normalized_last_entropy).sum::<f32>() / nv;
        let sg_vals: Vec<f32> = vis.iter().filter_map(|v| v.shared_gate_mean).collect();
        let mean_sg = (!sg_vals.is_empty()).then(|| {
            let m = sg_vals.iter().sum::<f32>() / (sg_vals.len() as f32);
            (m * 10000.0).round() / 10000.0
        });

        let traces = if req.include_per_visit_trace {
            vis.iter()
                .map(|v| {
                    let pooled = pooled_visit_probs(v, &req.pool_mode);
                    CompactVisitTrace {
                        visit_idx: v.visit_idx,
                        phys_idx: v.phys_idx,
                        rep_idx: v.rep_idx,
                        mean_entropy: (v.mean_entropy * 10000.0).round() / 10000.0,
                        last_entropy: (v.last_entropy * 10000.0).round() / 10000.0,
                        normalized_mean_entropy: (v.normalized_mean_entropy * 10000.0).round()
                            / 10000.0,
                        shared_gate_mean: v
                            .shared_gate_mean
                            .map(|s| (s * 10000.0).round() / 10000.0),
                        top_experts: top_m_experts(&pooled, 4),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let (pred_dom, pred_cos, dom_scores) = match loocv_preds[idx].clone() {
            Some((d, c, s)) => (Some(d), Some(c), s),
            None => (None, None, BTreeMap::new()),
        };

        per_prompt.push(PromptMoeSummary {
            prompt_index: idx,
            label: req.labels.get(idx).cloned(),
            num_tokens: token_counts[idx],
            mean_entropy: (mean_entropy * 10000.0).round() / 10000.0,
            last_entropy: (last_entropy * 10000.0).round() / 10000.0,
            normalized_mean_entropy: (norm_mean_h * 10000.0).round() / 10000.0,
            normalized_last_entropy: (norm_last_h * 10000.0).round() / 10000.0,
            mean_shared_gate: mean_sg,
            predicted_domain: pred_dom,
            predicted_cosine: pred_cos,
            domain_scores: dom_scores,
            visits: traces,
        });
    }

    Ok(MoeProbeReport {
        model_fingerprint: current_model_fingerprint(),
        is_moe_model: true,
        num_moe_visits,
        num_physical_moe_layers,
        num_experts,
        top_k_per_tok,
        pool_mode: req.pool_mode.clone(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        pass_progression,
        per_prompt,
        domain_analysis,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_scope_matching_distinguishes_pass1_and_refine_passes() {
        let mut ov = MoeExpertOverrideSpec {
            layers: vec![12, 16],
            visits: Vec::new(),
            pass_scope: "loop_refine_only".to_string(),
            ..Default::default()
        };
        assert!(!ov.matches_visit(12, 12, 0));
        assert!(ov.matches_visit(20, 12, 1));
        assert!(ov.matches_visit(28, 16, 2));
        assert!(!ov.matches_visit(21, 13, 1));

        ov.pass_scope = "pass1_only".to_string();
        assert!(ov.matches_visit(12, 12, 0));
        assert!(!ov.matches_visit(20, 12, 1));
    }

    #[test]
    fn entropy_and_hellinger_cosine_behave_cleanly() {
        let uniform = vec![0.25f32; 4];
        assert!((shannon_entropy(&uniform) - (4.0f32).ln()).abs() < 1e-4);
        let one_hot = vec![1.0f32, 0.0, 0.0, 0.0];
        assert!(shannon_entropy(&one_hot).abs() < 1e-6);
    }
}
