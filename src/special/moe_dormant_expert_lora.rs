// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Sparse Dormant-Expert Specialization & Contrastive Top-K Margin Router Tuning
//! (`moe_dormant_expert_lora.rs`).
//!
//! Works across heterogeneous MoE Transformers (`Inkling-2-Mini` `128E` Top-`4` Sigmoid MoE
//! and `Qwen4-35B-A3B` `256E` Top-`8` Renormalized-Softmax MoE) while modifying `0` bytes of
//! any original checkpoint:
//! 1. **Empirical Sparsity Profiler**: Measures exact per-expert Top-`K` utilization on a
//!    general retain corpus, identifying the **most sparse / dormant expert `e*_cold`**
//!    (vs hottest workhorse expert `e_hot` and median expert).
//! 2. **Frozen-Sibling Single-Expert Specialist (`E - 1` Experts `100%` Frozen)**:
//!    Adapts ONLY `1` single router column `w_route[e*]` (`H + 1` floats) and `1` single
//!    expert SwiGLU low-rank specialist `Delta_exp[e*]` (`3 * H * r` floats).
//! 3. **Top-K Partition-Function Cancellation & Zero-Collateral Law**:
//!    Under Top-`K` renormalization (`norm_topk_prob = true` softmax on `Qwen4` and sigmoid
//!    Top-`K` renormalization on `Inkling-2`), whenever `z'_{e*} < z_{(K)}` (`e* notin TopK`),
//!    all `K` selected frozen sibling experts retain their exact normalized mixture weights
//!    (`KL = 0.00000000` and `0` extra expert FLOPs on general queries!).
//! 4. **Contrastive Top-K Margin Router Tuning**:
//!    Resolves both the **Top-K Dead-Zone** (`e* notin TopK => grad L_LM == 0` under naive
//!    LM-only backprop) and **Router Hijacking Collapse** (unconstrained positive boost without
//!    general negative margin).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use super::ple_trainer::AutogradGuard;
use super::universal_reflex_lora::EncodedTrajectory;

static DORMANT_MOE_ACTIVE: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn is_dormant_moe_active() -> bool {
    DORMANT_MOE_ACTIVE.load(Ordering::Relaxed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerExpertSparsityProfile {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub total_tokens_profiled: usize,
    pub coldest_expert_id: usize,
    pub coldest_hits: usize,
    pub coldest_freq_pct: f64,
    pub median_freq_pct: f64,
    pub hottest_expert_id: usize,
    pub hottest_hits: usize,
    pub hottest_freq_pct: f64,
    pub zero_hit_experts_count: usize,
    pub sub_0_2pct_dormant_count: usize,
    pub gini_coefficient: f64,
}

#[derive(Debug, Clone)]
pub struct SingleExpertLayerSpec {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub target_expert_id: usize,
    pub domain_slot: usize,
    pub w_route_offset: usize, // `[H, 1]`
    pub b_route_offset: usize, // `[1]`
    pub a_gate_offset: usize,  // `[H, r]`
    pub a_up_offset: usize,    // `[H, r]`
    pub b_down_offset: usize,  // `[r, H]`
}

#[derive(Debug, Clone)]
pub struct DormantMoeLayout {
    pub hidden_size: usize,
    pub expert_rank: usize,
    pub expert_scale: f32,
    pub is_geglu: bool,
    pub num_domain_slots: usize,
    pub layers: Vec<SingleExpertLayerSpec>,
    pub total_params: usize,
}

impl DormantMoeLayout {
    pub fn new(
        hidden_size: usize,
        expert_rank: usize,
        expert_scale: f32,
        layer_targets: &[(usize, usize, usize)], // `(layer_idx, num_experts, target_expert_id)`
    ) -> Self {
        let multi: Vec<(usize, usize, usize, usize)> = layer_targets
            .iter()
            .map(|&(l, ne, te)| (l, ne, te, 0usize))
            .collect();
        Self::new_multi_specialist(hidden_size, expert_rank, expert_scale, false, &multi)
    }

    pub fn new_geglu(
        hidden_size: usize,
        expert_rank: usize,
        expert_scale: f32,
        layer_targets: &[(usize, usize, usize)],
    ) -> Self {
        let multi: Vec<(usize, usize, usize, usize)> = layer_targets
            .iter()
            .map(|&(l, ne, te)| (l, ne, te, 0usize))
            .collect();
        Self::new_multi_specialist(hidden_size, expert_rank, expert_scale, true, &multi)
    }

    /// Supports co-hosting `1, 2, ...` orthogonal dormant specialists simultaneously in the same MoE layers!
    /// Each tuple is `(layer_idx, num_experts, target_expert_id, domain_slot)`.
    pub fn new_multi_specialist(
        hidden_size: usize,
        expert_rank: usize,
        expert_scale: f32,
        is_geglu: bool,
        specs: &[(usize, usize, usize, usize)],
    ) -> Self {
        let mut off = 0usize;
        let mut layers = Vec::with_capacity(specs.len());
        let hr = hidden_size * expert_rank;
        let mut max_slot = 0usize;
        for &(layer_idx, num_experts, target_expert_id, domain_slot) in specs {
            max_slot = max_slot.max(domain_slot);
            let w_route_offset = off;
            off += hidden_size;
            let b_route_offset = off;
            off += 1;
            let a_gate_offset = off;
            off += hr;
            let a_up_offset = off;
            off += hr;
            let b_down_offset = off;
            off += hr;
            layers.push(SingleExpertLayerSpec {
                layer_idx,
                num_experts,
                target_expert_id,
                domain_slot,
                w_route_offset,
                b_route_offset,
                a_gate_offset,
                a_up_offset,
                b_down_offset,
            });
        }
        Self {
            hidden_size,
            expert_rank,
            expert_scale,
            is_geglu,
            num_domain_slots: if specs.is_empty() { 0 } else { max_slot + 1 },
            layers,
            total_params: off,
        }
    }

    pub fn bf16_bytes(&self) -> usize {
        self.total_params * 2
    }

    /// Initializes `w_route = 0, b_route = 0`, `A_gate / A_up` Kaiming `1/sqrt(H)`, and `B_down = 0`
    /// so Step-0 is bit-identical to the unmodified frozen MoE!
    pub fn init_theta(&self, seed: u64) -> Vec<f32> {
        let mut flat = vec![0.0f32; self.total_params];
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_norm = || -> f32 {
            let mut sm = || -> f64 {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
            };
            let u1 = sm().clamp(1e-12, 1.0 - 1e-12);
            let u2 = sm();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };
        let std = 1.0f32 / (self.hidden_size as f32).sqrt();
        let hr = self.hidden_size * self.expert_rank;
        for l in &self.layers {
            for k in 0..hr {
                flat[l.a_gate_offset + k] = next_norm() * std;
                flat[l.a_up_offset + k] = next_norm() * std;
            }
        }
        flat
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RouterTuningHyperparams {
    pub freeze_router: bool,
    pub pos_margin_weight: f32,
    pub neg_margin_weight: f32,
    pub pos_margin_tau: f32,
    pub neg_margin_tau: f32,
    pub warm_bridge_max_alpha: f32,
    pub warm_bridge_steps: usize,
    /// When `true` on bias-balanced sigmoid routers (`Inkling-2-Mini` / `DeepSeek-V3`),
    /// evaluates contrastive margins in post-bias sigmoid selection space
    /// `(sigmoid(z_target) + bias_target) - (sigmoid(z_base) + bias)_{(K)}` (`Theorem 16A.3`)!
    pub use_post_bias_sigmoid_margin: bool,
}

impl RouterTuningHyperparams {
    pub const fn standard(
        freeze_router: bool,
        pos_margin_weight: f32,
        neg_margin_weight: f32,
        pos_margin_tau: f32,
        neg_margin_tau: f32,
        warm_bridge_max_alpha: f32,
        warm_bridge_steps: usize,
    ) -> Self {
        Self {
            freeze_router,
            pos_margin_weight,
            neg_margin_weight,
            pos_margin_tau,
            neg_margin_tau,
            warm_bridge_max_alpha,
            warm_bridge_steps,
            use_post_bias_sigmoid_margin: false,
        }
    }
}

enum DormantMoeMode {
    Profiler {
        watched_layers: Vec<usize>,
        histograms: BTreeMap<usize, (usize, Vec<usize>)>, // `layer -> (total_tokens, per_expert_hits)`
    },
    ActiveAdapter {
        theta_ptr: *const MlxArray,
        layout: DormantMoeLayout,
        freeze_router: bool,
        warm_bridge_alpha: f32,
        /// Optional margin loss accumulator during VJP: `(active_domain_slot, pos_w, neg_w, pos_tau, neg_tau, use_post_bias)`
        vjp_margin_cfg: Option<(Option<usize>, f32, f32, f32, f32, bool)>,
        vjp_margin_terms: Vec<UniquePtr<MlxArray>>,
        /// Live audit counters per `(domain_slot, layer_idx)`: `(total_tokens, target_selected_tokens)`
        target_route_audit: BTreeMap<(usize, usize), (usize, usize)>,
        record_audit: bool,
    },
}

thread_local! {
    static MOE_MODE: RefCell<Option<DormantMoeMode>> = const { RefCell::new(None) };
}

pub struct DormantMoeGuard {
    prev_active: bool,
}

impl Drop for DormantMoeGuard {
    fn drop(&mut self) {
        MOE_MODE.with(|c| *c.borrow_mut() = None);
        DORMANT_MOE_ACTIVE.store(self.prev_active, Ordering::Relaxed);
    }
}

pub fn enter_moe_sparsity_profiler(watched_layers: Vec<usize>) -> DormantMoeGuard {
    let prev = DORMANT_MOE_ACTIVE.swap(true, Ordering::Relaxed);
    MOE_MODE.with(|c| {
        *c.borrow_mut() = Some(DormantMoeMode::Profiler {
            watched_layers,
            histograms: BTreeMap::new(),
        });
    });
    DormantMoeGuard { prev_active: prev }
}

pub fn finish_moe_sparsity_profiles(top_k: usize) -> Vec<LayerExpertSparsityProfile> {
    MOE_MODE.with(|c| {
        let Some(DormantMoeMode::Profiler { histograms, .. }) = c.borrow_mut().take() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (layer_idx, (total_toks, counts)) in histograms {
            if counts.is_empty() || total_toks == 0 {
                continue;
            }
            let n_exp = counts.len();
            let mut indexed: Vec<(usize, usize)> = counts.iter().copied().enumerate().collect();
            indexed.sort_by_key(|&(_, h)| h);
            let (cold_id, cold_hits) = indexed[0];
            let (hot_id, hot_hits) = *indexed.last().unwrap();
            let med_hits = indexed[n_exp / 2].1;
            let denom = total_toks as f64;
            let zero_cnt = counts.iter().filter(|&&h| h == 0).count();
            let sub_0_2_cnt = counts
                .iter()
                .filter(|&&h| (100.0 * (h as f64) / denom) < 0.20)
                .count();

            // Exact Gini coefficient over sorted expert hit counts
            let sum_all: f64 = indexed.iter().map(|&(_, h)| h as f64).sum();
            let gini = if sum_all > 0.0 {
                let mut weighted_idx_sum = 0.0f64;
                for (rank_0, &(_, h)) in indexed.iter().enumerate() {
                    weighted_idx_sum += ((rank_0 + 1) as f64) * (h as f64);
                }
                ((2.0 * weighted_idx_sum) / ((n_exp as f64) * sum_all))
                    - (((n_exp + 1) as f64) / (n_exp as f64))
            } else {
                0.0
            };

            out.push(LayerExpertSparsityProfile {
                layer_idx,
                num_experts: n_exp,
                top_k,
                total_tokens_profiled: total_toks,
                coldest_expert_id: cold_id,
                coldest_hits: cold_hits,
                coldest_freq_pct: 100.0 * (cold_hits as f64) / denom,
                median_freq_pct: 100.0 * (med_hits as f64) / denom,
                hottest_expert_id: hot_id,
                hottest_hits: hot_hits,
                hottest_freq_pct: 100.0 * (hot_hits as f64) / denom,
                zero_hit_experts_count: zero_cnt,
                sub_0_2pct_dormant_count: sub_0_2_cnt,
                gini_coefficient: gini.clamp(0.0, 1.0),
            });
        }
        out
    })
}

pub unsafe fn enter_dormant_moe_inference(
    trained_theta: &MlxArray,
    layout: &DormantMoeLayout,
    freeze_router: bool,
    record_audit: bool,
) -> DormantMoeGuard {
    let prev = DORMANT_MOE_ACTIVE.swap(true, Ordering::Relaxed);
    MOE_MODE.with(|c| {
        *c.borrow_mut() = Some(DormantMoeMode::ActiveAdapter {
            theta_ptr: trained_theta as *const MlxArray,
            layout: layout.clone(),
            freeze_router,
            warm_bridge_alpha: 0.0,
            vjp_margin_cfg: None,
            vjp_margin_terms: Vec::new(),
            target_route_audit: BTreeMap::new(),
            record_audit,
        });
    });
    DormantMoeGuard { prev_active: prev }
}

pub fn read_and_reset_target_route_rate_pct() -> f64 {
    let slots = read_and_reset_per_slot_route_rates_pct();
    slots.first().copied().unwrap_or(0.0)
}

pub fn read_and_reset_per_slot_route_rates_pct() -> Vec<f64> {
    MOE_MODE.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(DormantMoeMode::ActiveAdapter {
            layout,
            target_route_audit,
            ..
        }) = borrow.as_mut()
        else {
            return Vec::new();
        };
        let n_slots = layout.num_domain_slots.max(1);
        let mut out = vec![0.0f64; n_slots];
        for slot in 0..n_slots {
            let mut tot = 0usize;
            let mut hits = 0usize;
            for (&(s, _), &(t, h)) in target_route_audit.iter() {
                if s == slot {
                    tot += t;
                    hits += h;
                }
            }
            out[slot] = if tot == 0 {
                0.0
            } else {
                100.0 * (hits as f64) / (tot as f64)
            };
        }
        target_route_audit.clear();
        out
    })
}

unsafe fn enter_dormant_moe_vjp_example_slot(
    traced_theta: &MlxArray,
    layout: &DormantMoeLayout,
    freeze_router: bool,
    warm_bridge_alpha: f32,
    active_domain_slot: Option<usize>,
    hp: &RouterTuningHyperparams,
) -> DormantMoeGuard {
    let prev = DORMANT_MOE_ACTIVE.swap(true, Ordering::Relaxed);
    MOE_MODE.with(|c| {
        *c.borrow_mut() = Some(DormantMoeMode::ActiveAdapter {
            theta_ptr: traced_theta as *const MlxArray,
            layout: layout.clone(),
            freeze_router,
            warm_bridge_alpha,
            vjp_margin_cfg: Some((
                active_domain_slot,
                hp.pos_margin_weight,
                hp.neg_margin_weight,
                hp.pos_margin_tau,
                hp.neg_margin_tau,
                hp.use_post_bias_sigmoid_margin,
            )),
            vjp_margin_terms: Vec::new(),
            target_route_audit: BTreeMap::new(),
            record_audit: false,
        });
    });
    DormantMoeGuard { prev_active: prev }
}

fn take_vjp_margin_loss() -> Option<UniquePtr<MlxArray>> {
    MOE_MODE.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(DormantMoeMode::ActiveAdapter {
            vjp_margin_terms, ..
        }) = borrow.as_mut()
        else {
            return None;
        };
        let terms = std::mem::take(vjp_margin_terms);
        if terms.is_empty() {
            return None;
        }
        let n = terms.len() as f32;
        let mut acc: Option<UniquePtr<MlxArray>> = None;
        for t in terms {
            acc = Some(match acc {
                None => t,
                Some(prev) => mlxcel_core::add(&prev, &t),
            });
        }
        Some(mlxcel_core::multiply_scalar(&acc.unwrap(), 1.0 / n))
    })
}

/// Hook 1: Records Top-K selections in `Profiler` or `record_audit` inference mode.
pub fn observe_selected_topk(layer_idx: usize, topk_indices: &MlxArray, n_experts: usize) {
    if !is_dormant_moe_active() {
        return;
    }
    MOE_MODE.with(|c| {
        let mut borrow = c.borrow_mut();
        match borrow.as_mut() {
            Some(DormantMoeMode::Profiler {
                watched_layers,
                histograms,
            }) => {
                if !watched_layers.is_empty() && !watched_layers.contains(&layer_idx) {
                    return;
                }
                let i32_arr = mlxcel_core::astype(topk_indices, dtype::INT32);
                mlxcel_core::eval(&i32_arr);
                let sh = mlxcel_core::array_shape(&i32_arr);
                let n_tok = sh.first().copied().unwrap_or(0).max(0) as usize;
                let entry = histograms
                    .entry(layer_idx)
                    .or_insert_with(|| (0usize, vec![0usize; n_experts]));
                entry.0 += n_tok;
                for ch in mlxcel_core::array_to_raw_bytes(&i32_arr).chunks_exact(4) {
                    let eid = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as usize;
                    if eid < entry.1.len() {
                        entry.1[eid] += 1;
                    }
                }
            }
            Some(DormantMoeMode::ActiveAdapter {
                layout,
                target_route_audit,
                record_audit,
                ..
            }) if *record_audit => {
                let specs: Vec<(usize, usize)> = layout
                    .layers
                    .iter()
                    .filter(|l| l.layer_idx == layer_idx)
                    .map(|l| (l.domain_slot, l.target_expert_id))
                    .collect();
                if specs.is_empty() {
                    return;
                }
                let i32_arr = mlxcel_core::astype(topk_indices, dtype::INT32);
                mlxcel_core::eval(&i32_arr);
                let sh = mlxcel_core::array_shape(&i32_arr);
                if sh.len() != 2 {
                    return;
                }
                let n_tok = sh[0] as usize;
                let k_cols = sh[1] as usize;
                let raw = mlxcel_core::array_to_raw_bytes(&i32_arr);
                for (dom_slot, tgt_eid) in specs {
                    let mut hit_toks = 0usize;
                    for row in 0..n_tok {
                        let mut hit = false;
                        for col in 0..k_cols {
                            let off = (row * k_cols + col) * 4;
                            let eid = i32::from_le_bytes([
                                raw[off],
                                raw[off + 1],
                                raw[off + 2],
                                raw[off + 3],
                            ]) as usize;
                            if eid == tgt_eid {
                                hit = true;
                                break;
                            }
                        }
                        if hit {
                            hit_toks += 1;
                        }
                    }
                    let ent = target_route_audit
                        .entry((dom_slot, layer_idx))
                        .or_insert((0, 0));
                    ent.0 += n_tok;
                    ent.1 += hit_toks;
                }
            }
            _ => {}
        }
    });
}

pub fn apply_router_delta_and_record(
    layer_idx: usize,
    x_flat: &MlxArray,
    logits: UniquePtr<MlxArray>,
    n_experts: usize,
    top_k: usize,
    is_sigmoid_router: bool,
) -> UniquePtr<MlxArray> {
    apply_router_delta_and_record_with_bias(
        layer_idx,
        x_flat,
        logits,
        n_experts,
        top_k,
        is_sigmoid_router,
        None,
    )
}

/// Adds differentiable single-column router deltas `x_flat @ w_route + b_route` ONLY to the
/// claimed dormant specialist column(s) at `layer_idx` (all `E - m` sibling router columns stay
/// bit-identical!) and records Contrastive Top-K Margin Loss terms during VJP (including
/// post-bias sigmoid selection margin for `Inkling-2-Mini` and mutual repulsion for co-hosted specialists).
pub fn apply_router_delta_and_record_with_bias(
    layer_idx: usize,
    x_flat: &MlxArray,
    logits: UniquePtr<MlxArray>,
    n_experts: usize,
    top_k: usize,
    is_sigmoid_router: bool,
    selection_bias: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    if !is_dormant_moe_active() {
        return logits;
    }
    MOE_MODE.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(DormantMoeMode::ActiveAdapter {
            theta_ptr,
            layout,
            freeze_router,
            vjp_margin_cfg,
            vjp_margin_terms,
            ..
        }) = borrow.as_mut()
        else {
            return logits;
        };
        let specs: Vec<SingleExpertLayerSpec> = layout
            .layers
            .iter()
            .filter(|l| l.layer_idx == layer_idx)
            .cloned()
            .collect();
        if specs.is_empty() || *freeze_router {
            return logits;
        }
        let theta = unsafe { &**theta_ptr };
        let h_dim = layout.hidden_size as i32;
        let tokens = mlxcel_core::array_shape(x_flat)[0];
        let x_f32 = mlxcel_core::astype(x_flat, dtype::FLOAT32);

        let base_f32 = mlxcel_core::astype(&logits, dtype::FLOAT32);
        let mut updated_f32 = mlxcel_core::copy(&base_f32);

        for spec in &specs {
            let w_col = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    theta,
                    &[spec.w_route_offset as i32],
                    &[(spec.w_route_offset + layout.hidden_size) as i32],
                ),
                &[h_dim, 1],
            );
            let b_sc = mlxcel_core::slice(
                theta,
                &[spec.b_route_offset as i32],
                &[(spec.b_route_offset + 1) as i32],
            );
            let delta_col = mlxcel_core::add(&mlxcel_core::matmul(&x_f32, &w_col), &b_sc);
            let mut one_hot = vec![0.0f32; n_experts];
            if spec.target_expert_id < n_experts {
                one_hot[spec.target_expert_id] = 1.0;
            }
            let oh_arr = mlxcel_core::from_slice_f32(&one_hot, &[1, n_experts as i32]);
            let delta_full = mlxcel_core::multiply(&delta_col, &oh_arr);
            updated_f32 = mlxcel_core::add(&updated_f32, &delta_full);
        }

        if let Some((active_dom_opt, pos_w, neg_w, pos_tau, neg_tau, use_post_bias)) =
            *vjp_margin_cfg
            && top_k >= 1
            && top_k < n_experts
        {
            let base_det = mlxcel_core::stop_gradient(&base_f32);
            let post_bias_mode = is_sigmoid_router && use_post_bias && selection_bias.is_some();

            // Compute detached `K`-th largest threshold either in post-bias sigmoid selection space
            // (`sigmoid(z_base) + bias`) or raw logit space (`z_base`)!
            let (sel_kth_det, bias_f32_opt) = if post_bias_mode {
                let b_f32 = mlxcel_core::stop_gradient(&mlxcel_core::reshape(
                    &mlxcel_core::astype(selection_bias.unwrap(), dtype::FLOAT32),
                    &[1, n_experts as i32],
                ));
                let base_sel = mlxcel_core::add(&mlxcel_core::sigmoid(&base_det), &b_f32);
                let ord = mlxcel_core::argpartition(
                    &mlxcel_core::negative(&base_sel),
                    (top_k - 1) as i32,
                    -1,
                );
                let kth_idx =
                    mlxcel_core::slice(&ord, &[0, (top_k - 1) as i32], &[tokens, top_k as i32]);
                let kth = mlxcel_core::stop_gradient(&mlxcel_core::take_along_axis(
                    &base_sel, &kth_idx, -1,
                ));
                (kth, Some(b_f32))
            } else {
                let ord = mlxcel_core::argpartition(
                    &mlxcel_core::negative(&base_det),
                    (top_k - 1) as i32,
                    -1,
                );
                let kth_idx =
                    mlxcel_core::slice(&ord, &[0, (top_k - 1) as i32], &[tokens, top_k as i32]);
                let kth = mlxcel_core::stop_gradient(&mlxcel_core::take_along_axis(
                    &base_det, &kth_idx, -1,
                ));
                (kth, None)
            };

            let zero = mlxcel_core::from_slice_f32(&[0.0], &[1]);
            let one = mlxcel_core::from_slice_f32(&[1.0], &[1]);
            for spec in &specs {
                if spec.target_expert_id >= n_experts {
                    continue;
                }
                let is_pos_for_spec = active_dom_opt == Some(spec.domain_slot);
                let active_w = if is_pos_for_spec { pos_w } else { neg_w };
                if active_w <= 0.0 {
                    continue;
                }
                let z_target = mlxcel_core::slice(
                    &updated_f32,
                    &[0, spec.target_expert_id as i32],
                    &[tokens, (spec.target_expert_id + 1) as i32],
                );
                let (gap, scale_mult) = if let Some(ref b_f32) = bias_f32_opt {
                    let b_tgt = mlxcel_core::slice(
                        b_f32,
                        &[0, spec.target_expert_id as i32],
                        &[1, (spec.target_expert_id + 1) as i32],
                    );
                    let sel_tgt = mlxcel_core::add(&mlxcel_core::sigmoid(&z_target), &b_tgt);
                    // Scale probability-space margin (`~0.08`) to O(1) softplus range (`x 10.0`)
                    (mlxcel_core::subtract(&sel_tgt, &sel_kth_det), 10.0f32)
                } else {
                    (mlxcel_core::subtract(&z_target, &sel_kth_det), 1.0f32)
                };
                let arg = if is_pos_for_spec {
                    let tau_arr = mlxcel_core::from_slice_f32(&[pos_tau], &[1]);
                    mlxcel_core::multiply_scalar(&mlxcel_core::subtract(&tau_arr, &gap), scale_mult)
                } else {
                    let tau_arr = mlxcel_core::from_slice_f32(&[neg_tau], &[1]);
                    mlxcel_core::multiply_scalar(&mlxcel_core::add(&gap, &tau_arr), scale_mult)
                };
                let relu = mlxcel_core::maximum(&arg, &zero);
                let abs_a = mlxcel_core::abs(&arg);
                let sp = mlxcel_core::add(
                    &relu,
                    &mlxcel_core::log(&mlxcel_core::add(
                        &one,
                        &mlxcel_core::exp(&mlxcel_core::negative(&abs_a)),
                    )),
                );
                let mean_sp = mlxcel_core::reshape(&mlxcel_core::mean_axis(&sp, 0, false), &[]);
                vjp_margin_terms.push(mlxcel_core::multiply_scalar(&mean_sp, active_w));
            }
        }

        mlxcel_core::astype(&updated_f32, mlxcel_core::array_dtype(&logits))
    })
}

/// Hook 3: Adds the single target expert's SwiGLU LoRA delta `Delta_exp(x_flat)` weighted by its
/// exact Top-K gate weight (`0.0` whenever `target_expert_id notin TopK`, preserving bit-exact
/// zero collateral drift across all `E - 1` frozen sibling experts!).
pub fn apply_single_expert_routed_delta(
    layer_idx: usize,
    x_flat: &MlxArray,
    topk_indices: &MlxArray,
    scores_3d: &MlxArray,
    updated_logits: &MlxArray,
    top_k: usize,
    routed_out: UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    if !is_dormant_moe_active() {
        return routed_out;
    }
    MOE_MODE.with(|c| {
        let borrow = c.borrow();
        let Some(DormantMoeMode::ActiveAdapter {
            theta_ptr,
            layout,
            warm_bridge_alpha,
            ..
        }) = borrow.as_ref()
        else {
            return routed_out;
        };
        let specs: Vec<SingleExpertLayerSpec> = layout
            .layers
            .iter()
            .filter(|l| l.layer_idx == layer_idx)
            .cloned()
            .collect();
        if specs.is_empty() {
            return routed_out;
        }

        let tokens = mlxcel_core::array_shape(x_flat)[0];
        let topk_i32 = mlxcel_core::astype(topk_indices, dtype::INT32);
        let scores_f32 = mlxcel_core::astype(scores_3d, dtype::FLOAT32);
        let theta = unsafe { &**theta_ptr };
        let h_dim = layout.hidden_size as i32;
        let r_dim = layout.expert_rank as i32;
        let hr = layout.hidden_size * layout.expert_rank;
        let out_dtype = mlxcel_core::array_dtype(&routed_out);
        let mut acc_f32 = mlxcel_core::astype(&routed_out, dtype::FLOAT32);
        let x_f32 = mlxcel_core::astype(x_flat, dtype::FLOAT32);
        let in_vjp = super::ple_trainer::is_autograd_active();

        for spec in &specs {
            let target_sc = mlxcel_core::from_slice_i32(&[spec.target_expert_id as i32], &[1, 1]);
            let eq_mask_2d =
                mlxcel_core::astype(&mlxcel_core::equal(&topk_i32, &target_sc), dtype::FLOAT32);

            if *warm_bridge_alpha <= 0.0 && !in_vjp {
                let sum_hits = mlxcel_core::sum_axis(
                    &mlxcel_core::reshape(&eq_mask_2d, &[tokens * (top_k as i32)]),
                    0,
                    false,
                );
                mlxcel_core::eval(&sum_hits);
                if mlxcel_core::item_f32(&sum_hits) == 0.0 {
                    continue;
                }
            }

            let eq_mask_3d = mlxcel_core::expand_dims(&eq_mask_2d, -1);
            let matched_gate = mlxcel_core::reshape(
                &mlxcel_core::sum_axis(&mlxcel_core::multiply(&eq_mask_3d, &scores_f32), 1, false),
                &[tokens, 1],
            );

            let eff_gate =
                if *warm_bridge_alpha > 0.0 && spec.target_expert_id < spec.num_experts {
                    let lg_f32 = mlxcel_core::astype(updated_logits, dtype::FLOAT32);
                    let det = mlxcel_core::stop_gradient(&lg_f32);
                    let ord = mlxcel_core::argpartition(
                        &mlxcel_core::negative(&det),
                        (top_k - 1) as i32,
                        -1,
                    );
                    let kth_idx =
                        mlxcel_core::slice(&ord, &[0, (top_k - 1) as i32], &[tokens, top_k as i32]);
                    let z_kth = mlxcel_core::stop_gradient(&mlxcel_core::take_along_axis(
                        &det, &kth_idx, -1,
                    ));
                    let z_tgt = mlxcel_core::slice(
                        &lg_f32,
                        &[0, spec.target_expert_id as i32],
                        &[tokens, (spec.target_expert_id + 1) as i32],
                    );
                    let soft_bridge = mlxcel_core::multiply_scalar(
                        &mlxcel_core::sigmoid(&mlxcel_core::subtract(&z_tgt, &z_kth)),
                        *warm_bridge_alpha,
                    );
                    mlxcel_core::add(&matched_gate, &soft_bridge)
                } else {
                    matched_gate
                };

            let a_gate = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    theta,
                    &[spec.a_gate_offset as i32],
                    &[(spec.a_gate_offset + hr) as i32],
                ),
                &[h_dim, r_dim],
            );
            let a_up = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    theta,
                    &[spec.a_up_offset as i32],
                    &[(spec.a_up_offset + hr) as i32],
                ),
                &[h_dim, r_dim],
            );
            let b_down = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    theta,
                    &[spec.b_down_offset as i32],
                    &[(spec.b_down_offset + hr) as i32],
                ),
                &[r_dim, h_dim],
            );

            let g_proj = mlxcel_core::matmul(&x_f32, &a_gate);
            let u_proj = mlxcel_core::matmul(&x_f32, &a_up);
            let gated_hidden = if layout.is_geglu {
                let lo = mlxcel_core::from_slice_f32(&[-12.0], &[1]);
                let hi = mlxcel_core::from_slice_f32(&[12.0], &[1]);
                let gc = mlxcel_core::minimum(&mlxcel_core::maximum(&g_proj, &lo), &hi);
                let g3 = mlxcel_core::multiply(&mlxcel_core::multiply(&gc, &gc), &gc);
                let inner = mlxcel_core::multiply_scalar(
                    &mlxcel_core::add(&gc, &mlxcel_core::multiply_scalar(&g3, 0.044715)),
                    0.797_884_6,
                );
                let one = mlxcel_core::from_slice_f32(&[1.0], &[1]);
                let gelu = mlxcel_core::multiply_scalar(
                    &mlxcel_core::multiply(&g_proj, &mlxcel_core::add(&one, &mlxcel_core::tanh(&inner))),
                    0.5,
                );
                mlxcel_core::multiply(&gelu, &u_proj)
            } else {
                let silu_g = mlxcel_core::multiply(&g_proj, &mlxcel_core::sigmoid(&g_proj));
                mlxcel_core::multiply(&silu_g, &u_proj)
            };
            let exp_delta = mlxcel_core::multiply_scalar(
                &mlxcel_core::matmul(&gated_hidden, &b_down),
                layout.expert_scale,
            );
            let gated_delta = mlxcel_core::multiply(&eff_gate, &exp_delta);
            acc_f32 = mlxcel_core::add(&acc_f32, &gated_delta);
        }

        mlxcel_core::astype(&acc_f32, out_dtype)
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DormantMoeTrainMetrics {
    pub regime_name: String,
    pub adapted_layers: Vec<usize>,
    pub selected_expert_ids: Vec<usize>,
    pub frozen_sibling_experts_per_layer: usize,
    pub total_experts_per_layer: usize,
    pub frozen_expert_pct: f64,
    pub trainable_router_params: usize,
    pub trainable_expert_params: usize,
    pub total_bf16_bytes: usize,
    pub steps: usize,
    pub step1_grad_norm: f64,
    pub initial_lm_loss: f32,
    pub final_lm_loss: f32,
    pub prefix_cache_sec: f64,
    pub train_vjp_sec: f64,
}

enum CachedMoePrefix {
    Inkling2 {
        split_visit: usize,
        x_prefix: UniquePtr<MlxArray>,
        blocks_prefix: Vec<UniquePtr<MlxArray>>,
    },
    Qwen4 {
        split_layer: usize,
        streams: UniquePtr<MlxArray>,
        host_tokens: Option<Vec<Vec<i64>>>,
    },
    Gemma4(crate::models::gemma4::Gemma4CachedTrunk),
}

struct CachedMoeItem {
    active_domain_slot: Option<usize>,
    prefix: CachedMoePrefix,
    sup_pos_arr: UniquePtr<MlxArray>,
    tgt_col_arr: UniquePtr<MlxArray>,
    n_sup: i32,
}

pub fn train_dormant_moe_specialist(
    model: &LoadedModel,
    regime_name: &str,
    layout: &DormantMoeLayout,
    hp: &RouterTuningHyperparams,
    domain_trajs: &[EncodedTrajectory],
    general_retain_trajs: &[EncodedTrajectory],
    steps: usize,
    batch_size: usize,
    lr_router: f32,
    lr_expert: f32,
    seed: u64,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, DormantMoeTrainMetrics)> {
    train_multi_domain_dormant_moe_specialists(
        model,
        regime_name,
        layout,
        hp,
        &[domain_trajs],
        general_retain_trajs,
        steps,
        batch_size,
        lr_router,
        lr_expert,
        seed,
    )
}

/// Trains `1, 2, ...` orthogonal dormant specialists + their router columns across `Inkling-2-Mini` (`128E`),
/// `Qwen4-35B-A3B` (`256E`), and `Gemma-4-26B-A4B-it` / `MedGemma-2-26B-A4B-it` (`128E`)!
pub fn train_multi_domain_dormant_moe_specialists(
    model: &LoadedModel,
    regime_name: &str,
    layout: &DormantMoeLayout,
    hp: &RouterTuningHyperparams,
    domain_traj_sets: &[&[EncodedTrajectory]],
    general_retain_trajs: &[EncodedTrajectory],
    steps: usize,
    batch_size: usize,
    lr_router: f32,
    lr_expert: f32,
    seed: u64,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, DormantMoeTrainMetrics)> {
    let min_layer = layout
        .layers
        .iter()
        .map(|l| l.layer_idx)
        .min()
        .ok_or_else(|| anyhow::anyhow!("empty DormantMoeLayout"))?;

    DORMANT_MOE_ACTIVE.store(false, Ordering::Relaxed);
    let t_pre = Instant::now();
    let total_dom_ex: usize = domain_traj_sets.iter().map(|s| s.len()).sum();
    let mut items = Vec::with_capacity(total_dom_ex + general_retain_trajs.len());

    let cache_one =
        |ex: &EncodedTrajectory, active_domain_slot: Option<usize>| -> Result<CachedMoeItem> {
            let in_arr =
                mlxcel_core::from_slice_i32(&ex.token_ids, &[1, ex.token_ids.len() as i32]);
            let prefix = match model {
                LoadedModel::Inkling2VLM(vlm) => {
                    let split_visit = 42 + min_layer.saturating_sub(18);
                    let (xp, blks) = vlm
                        .text
                        .forward_postlude_prefix_frozen(&in_arr, split_visit);
                    CachedMoePrefix::Inkling2 {
                        split_visit,
                        x_prefix: xp,
                        blocks_prefix: blks,
                    }
                }
                LoadedModel::Qwen4ExpVLM(vlm) => {
                    let (streams, host_tokens) = vlm
                        .text_model
                        .forward_prefix_streams_frozen(&in_arr, min_layer);
                    CachedMoePrefix::Qwen4 {
                        split_layer: min_layer,
                        streams,
                        host_tokens,
                    }
                }
                LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
                    let w = super::gemma4_ngram_ple::extract_gemma4_wrapper(model)
                        .ok_or_else(|| anyhow::anyhow!("not Gemma4"))?;
                    CachedMoePrefix::Gemma4(
                        w.inner_text_model()
                            .precompute_trunk_for_ngram_graft(&in_arr, min_layer),
                    )
                }
                _ => bail!(
                    "train_multi_domain_dormant_moe_specialists supports Inkling2, Qwen4, and Gemma4 MoE"
                ),
            };
            let sup_i32: Vec<i32> = ex.sup_input_positions.iter().map(|&p| p as i32).collect();
            let tgt_i32: Vec<i32> = ex
                .sup_input_positions
                .iter()
                .map(|&p| ex.token_ids[p + 1])
                .collect();
            let n_sup = sup_i32.len() as i32;
            let sup_pos_arr = mlxcel_core::from_slice_i32(&sup_i32, &[n_sup]);
            let tgt_col_arr = mlxcel_core::from_slice_i32(&tgt_i32, &[n_sup, 1]);
            mlxcel_core::eval(&sup_pos_arr);
            mlxcel_core::eval(&tgt_col_arr);
            Ok(CachedMoeItem {
                active_domain_slot,
                prefix,
                sup_pos_arr,
                tgt_col_arr,
                n_sup,
            })
        };

    // Interleave round-robin across `domain_traj_sets` + `1` general retain example per cycle!
    let mut dom_cursors = vec![0usize; domain_traj_sets.len()];
    let mut g_i = 0usize;
    while dom_cursors
        .iter()
        .enumerate()
        .any(|(si, &c)| c < domain_traj_sets[si].len())
        || g_i < general_retain_trajs.len()
    {
        for si in 0..domain_traj_sets.len() {
            let reps = if domain_traj_sets.len() == 1 { 3 } else { 2 };
            for _ in 0..reps {
                if dom_cursors[si] < domain_traj_sets[si].len() {
                    items.push(cache_one(
                        &domain_traj_sets[si][dom_cursors[si]],
                        Some(si),
                    )?);
                    dom_cursors[si] += 1;
                }
            }
        }
        if g_i < general_retain_trajs.len() {
            items.push(cache_one(&general_retain_trajs[g_i], None)?);
            g_i += 1;
        }
    }
    let prefix_cache_sec = t_pre.elapsed().as_secs_f64();

    // Compact sub-vocab readout on `Qwen4` (`V = 248K`) and `Gemma4` (`V = 262K`)!
    let compact_subvocab: Option<(UniquePtr<MlxArray>, Vec<UniquePtr<MlxArray>>)> = match model {
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let mut vset = std::collections::BTreeSet::new();
            for s_id in (0..248_000i32).step_by(512) {
                vset.insert(s_id);
            }
            for set in domain_traj_sets {
                for ex in *set {
                    for &p in &ex.sup_input_positions {
                        vset.insert(ex.token_ids[p + 1]);
                    }
                }
            }
            for ex in general_retain_trajs {
                for &p in &ex.sup_input_positions {
                    vset.insert(ex.token_ids[p + 1]);
                }
            }
            for s_id in 0..128i32 {
                vset.insert(s_id);
            }
            let sub_ids: Vec<i32> = vset.into_iter().collect();
            let raw_to_sub: std::collections::HashMap<i32, i32> = sub_ids
                .iter()
                .enumerate()
                .map(|(si, &rid)| (rid, si as i32))
                .collect();
            let h_dim = layout.hidden_size as i32;
            let eye = mlxcel_core::reshape(
                &mlxcel_core::eye(h_dim, h_dim, 0, dtype::FLOAT32),
                &[1, h_dim, h_dim],
            );
            let full_t = mlxcel_core::astype(&vlm.text_model.logits(&eye), dtype::FLOAT32);
            let ids_arr = mlxcel_core::from_slice_i32(&sub_ids, &[sub_ids.len() as i32]);
            let w_sub_t = mlxcel_core::reshape(
                &mlxcel_core::take(&full_t, &ids_arr, 2),
                &[h_dim, sub_ids.len() as i32],
            );
            mlxcel_core::eval(&w_sub_t);
            let mut mapped_tgts = Vec::with_capacity(items.len());
            for it in &items {
                let raw = mlxcel_core::array_to_raw_bytes(&it.tgt_col_arr);
                let mut m = Vec::with_capacity(it.n_sup as usize);
                for ch in raw.chunks_exact(4) {
                    let rid = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    m.push(*raw_to_sub.get(&rid).expect("subvocab target"));
                }
                let arr = mlxcel_core::from_slice_i32(&m, &[it.n_sup, 1]);
                mlxcel_core::eval(&arr);
                mapped_tgts.push(arr);
            }
            Some((w_sub_t, mapped_tgts))
        }
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            let w = super::gemma4_ngram_ple::extract_gemma4_wrapper(model).unwrap();
            let tm = w.inner_text_model();
            let mut vset = std::collections::BTreeSet::new();
            for s_id in (0..262_144i32).step_by(512) {
                vset.insert(s_id);
            }
            for set in domain_traj_sets {
                for ex in *set {
                    for &p in &ex.sup_input_positions {
                        vset.insert(ex.token_ids[p + 1]);
                    }
                }
            }
            for ex in general_retain_trajs {
                for &p in &ex.sup_input_positions {
                    vset.insert(ex.token_ids[p + 1]);
                }
            }
            for s_id in 0..256i32 {
                vset.insert(s_id);
            }
            let sub_ids: Vec<i32> = vset.into_iter().filter(|&x| x >= 0 && x < 262_144).collect();
            let raw_to_sub: std::collections::HashMap<i32, i32> = sub_ids
                .iter()
                .enumerate()
                .map(|(si, &rid)| (rid, si as i32))
                .collect();
            let w_sub_t = tm.build_subvocab_head_weight_t(&sub_ids);
            let mut mapped_tgts = Vec::with_capacity(items.len());
            for it in &items {
                let raw = mlxcel_core::array_to_raw_bytes(&it.tgt_col_arr);
                let mut m = Vec::with_capacity(it.n_sup as usize);
                for ch in raw.chunks_exact(4) {
                    let rid = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    m.push(*raw_to_sub.get(&rid).expect("gemma4 subvocab target"));
                }
                let arr = mlxcel_core::from_slice_i32(&m, &[it.n_sup, 1]);
                mlxcel_core::eval(&arr);
                mapped_tgts.push(arr);
            }
            Some((w_sub_t, mapped_tgts))
        }
        _ => None,
    };

    let mut theta = layout.init_theta(seed);
    let total_len = theta.len();
    let mut m_adam = vec![0.0f32; total_len];
    let mut v_adam = vec![0.0f32; total_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let mut is_router_param = vec![false; total_len];
    for l in &layout.layers {
        for idx in l.w_route_offset..=l.b_route_offset {
            is_router_param[idx] = true;
        }
    }

    let n_ex = items.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut step1_gnorm = 0.0f64;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }

        let bridge_alpha = if hp.warm_bridge_max_alpha > 0.0 && step <= hp.warm_bridge_steps {
            hp.warm_bridge_max_alpha
                * (1.0 - ((step - 1) as f32 / (hp.warm_bridge_steps.max(1) as f32)))
        } else {
            0.0
        };

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
            let _tg = unsafe { mlxcel_core::runtime_lora::TracedLoraThetaGuard::enter(traced) };
            let mut sum_total: Option<UniquePtr<MlxArray>> = None;
            for &bi in &batch_indices {
                let it = &items[bi];
                let _mg = unsafe {
                    enter_dormant_moe_vjp_example_slot(
                        traced,
                        layout,
                        hp.freeze_router,
                        bridge_alpha,
                        it.active_domain_slot,
                        hp,
                    )
                };
                let (logits_2d, tgt_arr_ref): (UniquePtr<MlxArray>, &MlxArray) =
                    match (model, &it.prefix) {
                        (
                            LoadedModel::Inkling2VLM(vlm),
                            CachedMoePrefix::Inkling2 {
                                split_visit,
                                x_prefix,
                                blocks_prefix,
                            },
                        ) => {
                            let pre = vlm.text.forward_postlude_suffix_pre_norm(
                                x_prefix,
                                blocks_prefix,
                                *split_visit,
                            );
                            let s = mlxcel_core::array_shape(&pre);
                            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                            let g = mlxcel_core::reshape(
                                &mlxcel_core::take(&flat, &it.sup_pos_arr, 0),
                                &[1, it.n_sup, s[2]],
                            );
                            let lg = vlm.text.logits_from_pre_norm(&g);
                            let vocab = mlxcel_core::array_shape(&lg)[2];
                            (mlxcel_core::reshape(&lg, &[it.n_sup, vocab]), &it.tgt_col_arr)
                        }
                        (
                            LoadedModel::Qwen4ExpVLM(vlm),
                            CachedMoePrefix::Qwen4 {
                                split_layer,
                                streams,
                                host_tokens,
                            },
                        ) => {
                            let hidden = vlm.text_model.forward_suffix_hidden_from_streams(
                                streams,
                                host_tokens.as_deref(),
                                *split_layer,
                            );
                            let s = mlxcel_core::array_shape(&hidden);
                            let flat = mlxcel_core::reshape(&hidden, &[s[1], s[2]]);
                            let g = mlxcel_core::astype(
                                &mlxcel_core::take(&flat, &it.sup_pos_arr, 0),
                                dtype::FLOAT32,
                            );
                            let (w_sub_t, mapped_tgts) = compact_subvocab.as_ref().unwrap();
                            let lg = mlxcel_core::matmul(&g, w_sub_t);
                            (lg, &mapped_tgts[bi])
                        }
                        (_, CachedMoePrefix::Gemma4(trunk)) => {
                            let w = super::gemma4_ngram_ple::extract_gemma4_wrapper(model).unwrap();
                            let tm = w.inner_text_model();
                            let softcap = w.final_logit_softcapping();
                            let pre =
                                tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
                            let s = mlxcel_core::array_shape(&pre);
                            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                            let g_pre = mlxcel_core::take(&flat, &it.sup_pos_arr, 0);
                            let (w_sub_t, mapped_tgts) = compact_subvocab.as_ref().unwrap();
                            let lg = mlxcel_core::astype(
                                &tm.differentiable_norm_and_subvocab_head(&g_pre, w_sub_t, softcap),
                                dtype::FLOAT32,
                            );
                            let n_sub = mlxcel_core::array_shape(w_sub_t)[1];
                            (mlxcel_core::reshape(&lg, &[it.n_sup, n_sub]), &mapped_tgts[bi])
                        }
                        _ => unreachable!(),
                    };

                // Only apply LM loss on domain examples (`it.active_domain_slot.is_some()`); on general retain examples,
                // ONLY the negative router margin acts so frozen experts keep their native distribution!
                let mut ex_loss: Option<UniquePtr<MlxArray>> = None;
                if it.active_domain_slot.is_some() {
                    let lg_f32 = mlxcel_core::astype(&logits_2d, dtype::FLOAT32);
                    let max_l = mlxcel_core::max_axis(&lg_f32, -1, true);
                    let shifted = mlxcel_core::subtract(&lg_f32, &max_l);
                    let lse = mlxcel_core::add(
                        &max_l,
                        &mlxcel_core::log(&mlxcel_core::sum_axis(
                            &mlxcel_core::exp(&shifted),
                            -1,
                            true,
                        )),
                    );
                    let tgt_l = mlxcel_core::take_along_axis(&lg_f32, tgt_arr_ref, -1);
                    let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[it.n_sup]);
                    ex_loss = Some(mlxcel_core::reshape(
                        &mlxcel_core::mean_axis(&nll, 0, false),
                        &[],
                    ));
                }
                if let Some(m_loss) = take_vjp_margin_loss() {
                    ex_loss = Some(match ex_loss {
                        None => m_loss,
                        Some(l) => mlxcel_core::add(&l, &m_loss),
                    });
                }
                if let Some(li) = ex_loss {
                    sum_total = Some(match sum_total {
                        None => li,
                        Some(acc) => mlxcel_core::add(&acc, &li),
                    });
                }
            }
            match sum_total {
                Some(s) => mlxcel_core::reshape(
                    &mlxcel_core::multiply_scalar(&s, 1.0 / (batch_indices.len() as f32)),
                    &[],
                ),
                None => mlxcel_core::reshape(&mlxcel_core::from_slice_f32(&[0.0], &[1]), &[]),
            }
        })
        .map_err(|e| anyhow::anyhow!("DormantMoE VJP failed: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&grad_arr);
        mlxcel_core::eval(&loss_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        if step == 1 {
            init_loss = lv;
        }
        final_loss = lv;

        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);
        let mut norm_sq = 0.0f64;
        for idx in 0..total_len {
            if hp.freeze_router && is_router_param[idx] {
                continue;
            }
            let b0 = idx * 4;
            let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            if g.is_finite() {
                norm_sq += (g as f64) * (g as f64);
            }
        }
        let gnorm = norm_sq.sqrt();
        if step == 1 {
            step1_gnorm = gnorm;
        }
        let clip = if gnorm > 3.0 { (3.0 / gnorm) as f32 } else { 1.0 };
        let sched = if step <= 4 {
            step as f32 / 4.0
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for idx in 0..total_len {
            if hp.freeze_router && is_router_param[idx] {
                continue;
            }
            let b0 = idx * 4;
            let raw = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            let g = if raw.is_finite() { raw * clip } else { 0.0 };
            m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
            v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[idx] / bc1;
            let v_hat = v_adam[idx] / bc2;
            let base_lr = if is_router_param[idx] {
                lr_router
            } else {
                lr_expert
            };
            let lr_t = base_lr * sched;
            theta[idx] = theta[idx] * (1.0 - lr_t * 1e-2) - lr_t * m_hat / (v_hat.sqrt() + eps);
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
    mlxcel_core::eval(&theta_arr);
    drop(items);
    mlxcel_core::memory::clear_cache();

    let n_exp = layout.layers[0].num_experts;
    let distinct_layers: std::collections::BTreeSet<usize> =
        layout.layers.iter().map(|l| l.layer_idx).collect();
    let specs_per_layer = (layout.layers.len() / distinct_layers.len().max(1)).max(1);
    let frozen_sib = n_exp.saturating_sub(specs_per_layer);
    let router_params = if hp.freeze_router {
        0
    } else {
        layout.layers.len() * (layout.hidden_size + 1)
    };
    let expert_params = layout.layers.len() * 3 * layout.hidden_size * layout.expert_rank;

    Ok((
        theta,
        theta_arr,
        DormantMoeTrainMetrics {
            regime_name: regime_name.to_string(),
            adapted_layers: distinct_layers.into_iter().collect(),
            selected_expert_ids: layout.layers.iter().map(|l| l.target_expert_id).collect(),
            frozen_sibling_experts_per_layer: frozen_sib,
            total_experts_per_layer: n_exp,
            frozen_expert_pct: 100.0 * (frozen_sib as f64) / (n_exp as f64),
            trainable_router_params: router_params,
            trainable_expert_params: expert_params,
            total_bf16_bytes: (router_params + expert_params) * 2,
            steps,
            step1_grad_norm: step1_gnorm,
            initial_lm_loss: init_loss,
            final_lm_loss: final_loss,
            prefix_cache_sec,
            train_vjp_sec,
        },
    ))
}

/// Exports the single-expert + single-row router cartridge (`BF16`) to disk without touching source models.
pub fn export_dormant_moe_cartridge(
    out_dir: &Path,
    base_model_id: &str,
    layout: &DormantMoeLayout,
    theta: &[f32],
) -> Result<PathBuf> {
    std::fs::create_dir_all(out_dir)?;
    let cfg = serde_json::json!({
        "base_model": base_model_id,
        "architecture": "SingleDormantExpert_ContrastiveMarginRouter_LoRA",
        "hidden_size": layout.hidden_size,
        "expert_rank": layout.expert_rank,
        "expert_scale": layout.expert_scale,
        "layers": layout.layers.iter().map(|l| serde_json::json!({
            "layer_idx": l.layer_idx,
            "num_experts": l.num_experts,
            "target_expert_id": l.target_expert_id,
            "frozen_sibling_experts": l.num_experts.saturating_sub(1),
        })).collect::<Vec<_>>(),
        "total_bf16_bytes": layout.bf16_bytes(),
    });
    std::fs::write(
        out_dir.join("dormant_moe_config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;
    let st_path = out_dir.join("dormant_expert_adapter.bin");
    let mut raw = Vec::with_capacity(theta.len() * 4);
    for &v in theta {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&st_path, raw)?;
    Ok(st_path)
}
