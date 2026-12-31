// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Track 36 (`WB-ProbeJev-v1`) — DeVeneered Probe-Coupled Zero-CoT `Jev` Fine-Tuning Engine:
//!
//! Strict **`Zero-CoT` (`0` CoT tokens in BOTH Inference AND Training)** 6-arm progressive
//! decision fine-tuning architecture (`J0 -> J1 -> J2 -> J3 -> J4 -> J5`) across heterogeneous
//! decoder backbones (`Qwen3-0.6B`, `Qwen4-35B-A3B` `30 GDN + 10 QSA` MoE, `Gemma-4-31B` `60L`
//! `softcap=30.0`, and `Muse-Glimmer-1.5-30B` `52L` `39 SWA + 13 Global NoPE` BF16 `softcap=20.0`):
//!
//! - **`J0_Frozen_LmHead_Choice`**: Stock `1.00L + final_norm + softcap + lm_head` zero-shot `'A/B/C/D'`
//!   choice logits (`0` CoT tokens, `0` fine-tuning).
//! - **`J1_Naive_LmHead_Jev_LoRA`**: Conventional `LLM-as-Jev` LoRA fine-tuning on upper layers
//!   `[0.75L..L)` feeding `lm_head` letter tokens `'A/B/C/D'` (`80` VJP steps, `0` CoT tokens).
//! - **`J2_DeVeneered_070L_Bilinear_FT`**: Physically decapitates top veneer (`[l_hub+1..L)` +
//!   `final_norm` + `softcap` + `lm_head` skipped!) at the `~0.70L` `J_LoRA-v2` Global-Attention Hub
//!   (`L19` on `Qwen3-28L`, `L27` on `Qwen4-40L`, `L41` on `Gemma4-60L`, `L39` on `Muse-52L`),
//!   fine-tuning `[l_mid..=l_hub]` `J_LoRA-v2` + Residual-Anchored Rank-`32` Option-Span Bilinear Head
//!   `(W_q, W_c, alpha_cos)` in MGS `Null(U_trap^T)` (`100.0%` exact `S_4` permutation equivariance!).
//! - **`J3_Plus_ZeroCoT_DenseOption_MultiHub_Distill`**: `100%` `Zero-CoT` Dense Geometric Supervision
//!   combining Multi-Hub (`[l_mid, l_hub]`) Dense Option-Span Contrastive InfoNCE/Margin alignment
//!   in `R^H` (`1024D–6656D`) + `2-Pass Micro-Loop Teacher -> 1-Pass Hub Student` Latent Self-Distillation
//!   (`0` CoT strings in training, `0` output tokens at inference!).
//! - **`J4_Plus_1Token_Damped_MicroLoop`**: Adds a **1-Token Damped Mid-Core Micro-Loop (`System 1.5`)**
//!   re-entering `[l_mid..=l_hub]` for `1` single-token GEMV pass
//!   `h_in^(2) = (1 - beta) * h_split^(1) + beta * h_query^(1)` (`beta = 0.25`) over cached prompt KV
//!   states so late exception clauses re-query early facts with **`0` output tokens**.
//! - **`J5_Full_WB_ProbeJev`**: Couples `6`-Channel Span-Isolated White-Box Electrodes
//!   (`[z_dACC(span_1), z_dACC(span_2), z_dACC(span_1)-z_dACC(span_2), z_trap_null, z_evasion, z_conflict_fork]`)
//!   into the `S_4`-equivariant bilinear head via `M_probe in R^{32 x 6}`, invokes the `1-Token Micro-Loop`
//!   adaptively via a `0`-token conflict gate (`z_conflict >= tau_loop`), flags unanswerable/missing-statute
//!   items via `0`-token `dACC` conflict escalation (`z_conflict_missing >= tau_escalate`), calibrates
//!   probabilities via Validation-Fold LOO-CV Platt scaling (`0` test leakage!), and isolates the
//!   decision tap so normal generative chat maintains **`HoldoutKL == 0.00000000`**.

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::dtype;
use mlxcel_core::runtime_lora::{AutoClaimedLoraTarget, SharedLoraScale, TracedLoraThetaGuard};
use mlxcel_core::{MlxArray, UniquePtr};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::layer_embed::capture_all_stages_and_last_logits_once;
use super::ple_trainer::AutogradGuard;
use super::universal_reflex_lora::{
    CachedUniversalExample, EncodedTrajectory, ReflexBoundaryProtocol, UniversalPrefixSnapshot,
    build_cached_example, dot_f64, extract_gemma4_text_model, normalize_f64,
    parse_layer_and_module_kind,
};
use super::whitebox_cls_kv_harvester::clamp_lora_frobenius_gram_trace;
use super::whitebox_minimal_compute_ft::{
    ArchFamilyAnatomy, WhiteboxModelAnatomy, extract_model_subvocab_weight_t,
    forward_suffix_subvocab_logits_2d, hybrid_subvocab_cross_entropy_from_arrays,
    inspect_whitebox_model_anatomy,
};

pub const BILINEAR_HEAD_RANK: usize = 32;
pub const MID_HEAD_RANK: usize = 16;
pub const PROBE_FEATURE_DIM: usize = 6;
pub const DEFAULT_MICROLOOP_BETA: f32 = 0.25;

pub const WB_JEV_LAYER_D: usize = 64;
pub const WB_JEV_LAYER_HEADS: usize = 4;
pub const WB_JEV_LAYER_DH: usize = 16;
pub const WB_JEV_LAYER_FF: usize = 128;
pub const WB_JEV_MEM_SLOTS: usize = 4;

// =============================================================================
// 1. Zero-Leak Path Sanitizer & Architecture Hub Geometry (`0-VJP`)
// =============================================================================

/// Sanitizes any serialized string or path so zero literal host home or username prefixes remain.
pub fn sanitize_wb_probe_jev_paths(raw: &str) -> Result<String> {
    let host_users_prefix = concat!("/", "Users/");
    let mut out = raw.to_string();
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        out = out.replace(&home, "~");
    }
    if let Ok(user) = std::env::var("USER")
        && !user.is_empty()
    {
        let explicit_home = format!("{host_users_prefix}{user}");
        out = out.replace(&explicit_home, "~");
        if out.contains(&user) {
            out = out.replace(&user, "<redacted_user>");
        }
    }
    while let Some(pos) = out.find(host_users_prefix) {
        let rest = &out[pos + host_users_prefix.len()..];
        let end_seg = rest
            .find(|c: char| c == '/' || c == '"' || c.is_whitespace())
            .unwrap_or(rest.len());
        let to_replace = format!("{host_users_prefix}{}", &rest[..end_seg]);
        out = out.replace(&to_replace, "~");
    }
    if out.contains(host_users_prefix) {
        bail!("Zero-leak path hygiene check failed: host prefix remained in output");
    }
    Ok(out)
}

/// Canonical `(mid_layer, hub_layer, j1_upper_layers)` geometry for each model family:
/// - `Qwen3-0.6B` (`28L`): `l_mid = 16` (`0.607L`), `l_hub = 19` (`0.714L`), `J1 = [21, 24, 27]`
/// - `Gemma-4-26B-A4B` Base & IT (`30L` `25 SWA + 5 Global [5,11,17,23,29]`): `l_mid = 17`, `l_hub = 23`, `J1 = [24, 26, 29]`
/// - `Qwen4-35B-A3B` (`40L` `30 GDN + 10 QSA`): `l_mid = 23` (`QSA`), `l_hub = 27` (`QSA 0.700L`), `J1 = [31, 35, 39]`
/// - `Gemma-4-31B` Base & IT (`60L` `50 SWA + 10 Global`): `l_mid = 35` (`Global`), `l_hub = 41` (`Global 0.700L`), `J1 = [47, 53, 59]`
/// - `Muse-Glimmer-1.5-30B` (`52L` `39 SWA + 13 NoPE`): `l_mid = 35` (`NoPE`), `l_hub = 39` (`NoPE 0.769L`), `J1 = [43, 47, 51]`
pub fn canonical_probe_jev_layer_plan(
    num_layers: usize,
    slug_or_type: &str,
) -> (usize, usize, Vec<usize>) {
    let low = slug_or_type.to_lowercase();
    let n_l = num_layers.max(4);
    if low.contains("qwen4") && n_l == 40 {
        (23, 27, vec![31, 35, 39])
    } else if low.contains("gemma4") && n_l == 30 {
        (17, 23, vec![24, 26, 29])
    } else if low.contains("gemma4") && n_l == 60 {
        (35, 41, vec![47, 53, 59])
    } else if low.contains("muse") && n_l == 52 {
        (35, 39, vec![43, 47, 51])
    } else if n_l == 28 {
        (16, 19, vec![21, 24, 27])
    } else {
        let l_mid = ((n_l * 60) / 100).clamp(1, n_l.saturating_sub(3));
        let l_hub = ((n_l * 70) / 100).clamp(l_mid, n_l.saturating_sub(2));
        let u0 = ((n_l * 76) / 100).clamp(l_hub + 1, n_l.saturating_sub(1));
        let u1 = ((n_l * 88) / 100).clamp(u0, n_l.saturating_sub(1));
        let u2 = n_l.saturating_sub(1);
        let mut set = BTreeSet::new();
        set.insert(u0);
        set.insert(u1);
        set.insert(u2);
        (l_mid, l_hub, set.into_iter().collect())
    }
}

/// Returns the compact union of physical layers claimed once during `load_readonly_model_with_auto_lora`
/// so `J1` (`[0.75L..L)`) and `J2..J5` (`[l_mid..=l_hub]`) execute on a single read-only model load.
pub fn union_layers_for_probe_jev_study(num_layers: usize, slug_or_type: &str) -> Vec<usize> {
    let (l_mid, l_hub, j1_layers) = canonical_probe_jev_layer_plan(num_layers, slug_or_type);
    let mut set = BTreeSet::new();
    set.insert(l_mid);
    set.insert(l_hub);
    for l in j1_layers {
        set.insert(l);
    }
    set.into_iter().collect()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DeveneeredFlopsBudgetReceipt {
    pub seq_len: usize,
    pub total_layers: usize,
    pub split_layer: usize,
    pub hub_layer: usize,
    pub loop_band_layers: usize,
    pub stock_100l_layer_tokens: usize,
    pub one_pass_070l_layer_tokens: usize,
    pub microloop_070l_layer_tokens: usize,
    pub one_pass_flops_ratio: f64,
    pub microloop_flops_ratio: f64,
    pub strictly_below_stock_100l: bool,
}

/// Exact layer-token compute accounting verifying `N_seq * (l_hub + 1) + DeltaL_loop < N_seq * L`.
pub fn compute_deveneered_layer_token_flops(
    seq_len: usize,
    total_layers: usize,
    split_layer: usize,
    hub_layer: usize,
) -> DeveneeredFlopsBudgetReceipt {
    let n_seq = seq_len.max(1);
    let n_l = total_layers.max(2);
    let hub = hub_layer.min(n_l.saturating_sub(2));
    let split = split_layer.min(hub);
    let loop_band = hub - split + 1;
    let stock = n_seq * n_l;
    let one_pass = n_seq * (hub + 1);
    let microloop = one_pass + loop_band;
    DeveneeredFlopsBudgetReceipt {
        seq_len: n_seq,
        total_layers: n_l,
        split_layer: split,
        hub_layer: hub,
        loop_band_layers: loop_band,
        stock_100l_layer_tokens: stock,
        one_pass_070l_layer_tokens: one_pass,
        microloop_070l_layer_tokens: microloop,
        one_pass_flops_ratio: (one_pass as f64) / (stock as f64),
        microloop_flops_ratio: (microloop as f64) / (stock as f64),
        strictly_below_stock_100l: microloop < stock,
    }
}

/// Deterministic pure-CPU reference for the 1-Token Damped Mid-Core Micro-Loop convex combination:
/// `h_in^(2) = (1 - beta) * h_split_last + beta * h_hub_last`.
pub fn compute_damped_microloop_reentry_host(
    h_split_last: &[f32],
    h_hub_last: &[f32],
    beta: f32,
) -> Vec<f32> {
    assert_eq!(h_split_last.len(), h_hub_last.len());
    let b = beta.clamp(0.0, 1.0);
    let one_minus_b = 1.0 - b;
    h_split_last
        .iter()
        .zip(h_hub_last.iter())
        .map(|(&hs, &hh)| one_minus_b * hs + b * hh)
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeJevHubGeometryReceipt {
    pub arch_family: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub split_layer_hub: usize,
    pub mid_layer: usize,
    pub hub_layer: usize,
    pub hub_depth_ratio: f64,
    pub skipped_top_veneer_layers: usize,
    pub split_layer_j1: usize,
    pub hub_active_layers: Vec<usize>,
    pub hub_active_projections: usize,
    pub hub_lora_trainable_params: usize,
    pub hub_lora_bf16_bytes: usize,
    pub bilinear_head_params: usize,
    pub bilinear_head_bf16_bytes: usize,
    pub total_wb_probe_jev_bf16_bytes: usize,
    pub j1_active_layers: Vec<usize>,
    pub j1_active_projections: usize,
    pub j1_lora_trainable_params: usize,
    pub flops_budget_200tok: DeveneeredFlopsBudgetReceipt,
}

/// Resolves `J2..J5` Global-Attention Hub LoRA mask (`[l_mid, l_hub]`) and `J1` upper LoRA mask
/// (`[0.75L..L)`) from live `WhiteboxModelAnatomy` (`0` VJP calls!).
pub fn resolve_probe_jev_masks_and_geometry(
    anatomy: &WhiteboxModelAnatomy,
    slug: &str,
    all_targets: &[AutoClaimedLoraTarget],
    sub_rank: usize,
) -> Result<(Vec<bool>, Vec<bool>, ProbeJevHubGeometryReceipt)> {
    let n_l = anatomy.num_layers.max(4);
    let h = anatomy.hidden_size;
    let is_gemma4 = anatomy.family == ArchFamilyAnatomy::Gemma4Hybrid;
    let (l_mid, l_hub, j1_plan_layers) = canonical_probe_jev_layer_plan(n_l, slug);
    let j1_set: BTreeSet<usize> = j1_plan_layers.into_iter().collect();

    let mut hub_cands: Vec<(f64, usize, usize)> = Vec::new();
    let mut j1_cands: Vec<(f64, usize, usize)> = Vec::new();

    for (ti, t) in all_targets.iter().enumerate() {
        if is_gemma4 && t.in_features != h {
            continue;
        }
        if t.prefix.contains("router") {
            continue;
        }
        let Some((l_idx, m_kind)) = parse_layer_and_module_kind(&t.prefix) else {
            continue;
        };
        if anatomy.family == ArchFamilyAnatomy::Qwen4HybridQsa && m_kind.starts_with("gdn.") {
            continue;
        }
        let prio = match m_kind {
            "attn.q_proj" | "attn.v_proj" | "attn.k_proj" => 1.20,
            "attn.o_proj" => 1.12,
            "mlp.up_proj" | "mlp.gate_proj" => 1.05,
            "mlp.down_proj" => 0.98,
            _ => 0.85,
        };
        if l_idx == l_mid || l_idx == l_hub {
            hub_cands.push((prio, l_idx, ti));
        } else if j1_set.contains(&l_idx) || ((l_idx + 1) * 100 >= n_l * 75 && l_idx > l_hub) {
            j1_cands.push((prio, l_idx, ti));
        }
    }

    hub_cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    j1_cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    if hub_cands.is_empty() || j1_cands.is_empty() {
        bail!(
            "resolve_probe_jev_masks_and_geometry found insufficient targets (hub={}, j1={})",
            hub_cands.len(),
            j1_cands.len()
        );
    }

    let mut hub_mask = vec![false; all_targets.len()];
    let mut hub_layers = BTreeSet::new();
    let mut hub_params = 0usize;
    for &(_, l_idx, ti) in hub_cands.iter().take(12) {
        hub_mask[ti] = true;
        hub_layers.insert(l_idx);
        let r_eff = sub_rank.min(all_targets[ti].rank);
        hub_params += (all_targets[ti].in_features + all_targets[ti].out_features) * r_eff;
    }

    let mut j1_mask = vec![false; all_targets.len()];
    let mut j1_layers = BTreeSet::new();
    let mut j1_params = 0usize;
    for &(_, l_idx, ti) in j1_cands.iter().take(12) {
        j1_mask[ti] = true;
        j1_layers.insert(l_idx);
        let r_eff = sub_rank.min(all_targets[ti].rank);
        j1_params += (all_targets[ti].in_features + all_targets[ti].out_features) * r_eff;
    }

    let hub_active_layers: Vec<usize> = hub_layers.into_iter().collect();
    let j1_active_layers: Vec<usize> = j1_layers.into_iter().collect();
    let split_layer_hub = hub_active_layers.first().copied().unwrap_or(l_mid);
    let split_layer_j1 = j1_active_layers.first().copied().unwrap_or(l_hub + 1);
    let bilinear_head_params =
        2 * BILINEAR_HEAD_RANK * h + BILINEAR_HEAD_RANK * PROBE_FEATURE_DIM + 1;
    let hub_bf16 = hub_params * 2;
    let head_bf16 = bilinear_head_params * 2;
    let flops_200 = compute_deveneered_layer_token_flops(200, n_l, split_layer_hub, l_hub);

    let receipt = ProbeJevHubGeometryReceipt {
        arch_family: format!("{:?}", anatomy.family),
        num_layers: n_l,
        hidden_size: h,
        split_layer_hub,
        mid_layer: l_mid,
        hub_layer: l_hub,
        hub_depth_ratio: ((l_hub + 1) as f64) / (n_l as f64),
        skipped_top_veneer_layers: n_l.saturating_sub(l_hub + 1),
        split_layer_j1,
        hub_active_layers,
        hub_active_projections: hub_mask.iter().filter(|&&x| x).count(),
        hub_lora_trainable_params: hub_params,
        hub_lora_bf16_bytes: hub_bf16,
        bilinear_head_params,
        bilinear_head_bf16_bytes: head_bf16,
        total_wb_probe_jev_bf16_bytes: hub_bf16 + head_bf16 + 4 * h * 2,
        j1_active_layers,
        j1_active_projections: j1_mask.iter().filter(|&&x| x).count(),
        j1_lora_trainable_params: j1_params,
        flops_budget_200tok: flops_200,
    };
    Ok((hub_mask, j1_mask, receipt))
}

// =============================================================================
// 2. Two-Pass DGKS FP64 MGS `Null(U_trap^T)` & 4-Axis `Jev` White-Box Electrodes
// =============================================================================

/// Two-pass DGKS re-orthogonalized FP64 projector onto `Null(basis^T)` (`|<proj, u_i>| < 1e-14`).
pub fn project_onto_nullspace_dgks(vec: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec.to_vec();
    for _pass in 0..2 {
        for b in basis {
            if b.len() != out.len() {
                continue;
            }
            let d = dot_f64(&out, b);
            for (o, &bv) in out.iter_mut().zip(b.iter()) {
                *o -= d * bv;
            }
        }
    }
    out
}

/// Builds a strictly orthonormal FP64 basis of up to `max_rank` vectors via two-pass DGKS MGS.
pub fn dgks_orthonormal_basis(raw_vecs: &[Vec<f64>], max_rank: usize) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    for raw in raw_vecs {
        if basis.len() >= max_rank || raw.is_empty() {
            break;
        }
        let mut v = project_onto_nullspace_dgks(raw, &basis);
        if normalize_f64(&mut v) > 1e-9 {
            v = project_onto_nullspace_dgks(&v, &basis);
            if normalize_f64(&mut v) > 1e-9 {
                basis.push(v);
            }
        }
    }
    basis
}

pub struct TrapNullspaceProjector {
    pub hidden_size: usize,
    pub u_trap_f64: Vec<Vec<f64>>,
    pub u_trap_mlx: Option<UniquePtr<MlxArray>>, // `[K, H]` FLOAT32
    pub u_trap_t_mlx: Option<UniquePtr<MlxArray>>, // `[H, K]` FLOAT32
    pub max_basis_dot: f64,
}

impl TrapNullspaceProjector {
    pub fn from_contrast_pairs(hidden_size: usize, trap_diffs: &[Vec<f64>], max_rank: usize) -> Self {
        let u_trap_f64 = dgks_orthonormal_basis(trap_diffs, max_rank);
        let mut max_dot = 0.0f64;
        for i in 0..u_trap_f64.len() {
            for j in (i + 1)..u_trap_f64.len() {
                max_dot = max_dot.max(dot_f64(&u_trap_f64[i], &u_trap_f64[j]).abs());
            }
        }
        let (u_mlx, ut_mlx) = if u_trap_f64.is_empty() {
            (None, None)
        } else {
            let k = u_trap_f64.len();
            let mut flat = Vec::with_capacity(k * hidden_size);
            for row in &u_trap_f64 {
                for &v in row {
                    flat.push(v as f32);
                }
            }
            let u = mlxcel_core::from_slice_f32(&flat, &[k as i32, hidden_size as i32]);
            let ut = mlxcel_core::transpose_axes(&u, &[1, 0]);
            mlxcel_core::eval(&u);
            mlxcel_core::eval(&ut);
            (Some(u), Some(ut))
        };
        Self {
            hidden_size,
            u_trap_f64,
            u_trap_mlx: u_mlx,
            u_trap_t_mlx: ut_mlx,
            max_basis_dot: max_dot,
        }
    }

    /// Exact FP64 `Null(U_trap^T)` projection + unit-L2 normalization on host.
    pub fn project_and_normalize_host_f64(&self, h: &[f64]) -> Vec<f64> {
        let mut p = project_onto_nullspace_dgks(h, &self.u_trap_f64);
        let _ = normalize_f64(&mut p);
        p
    }

    pub fn project_and_normalize_host_f32(&self, h: &[f32]) -> Vec<f32> {
        let hf: Vec<f64> = h.iter().map(|&x| x as f64).collect();
        let pf = self.project_and_normalize_host_f64(&hf);
        pf.into_iter().map(|x| x as f32).collect()
    }

    /// Differentiable Metal-GPU `Null(U_trap^T)` projection + L2 normalization on `[1, H]`.
    pub fn project_and_normalize_1xh_mlx(&self, h_1xh: &MlxArray) -> UniquePtr<MlxArray> {
        let hf = mlxcel_core::astype(h_1xh, dtype::FLOAT32);
        let proj = if let (Some(u), Some(ut)) = (&self.u_trap_mlx, &self.u_trap_t_mlx) {
            let coeffs = mlxcel_core::matmul(&hf, ut); // `[1, K]`
            let comp = mlxcel_core::matmul(&coeffs, u); // `[1, H]`
            mlxcel_core::subtract(&hf, &comp)
        } else {
            hf
        };
        let norm_sq = mlxcel_core::sum_axis(&mlxcel_core::square(&proj), -1, true);
        let eps = mlxcel_core::full_f32(&[1], 1e-10, dtype::FLOAT32);
        mlxcel_core::multiply(&proj, &mlxcel_core::rsqrt(&mlxcel_core::add(&norm_sq, &eps)))
    }
}

pub const JEV_ELECTRODE_NAMES_4: [&str; 4] = [
    "E_dACC_Error",
    "E_Trap_Veneer",
    "E_Evasion_Spin",
    "E_Conflict_Missing",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JevElectrodeAxisReceipt {
    pub name: String,
    pub calibration_pairs: usize,
    pub heldout_auroc: f64,
    pub heldout_cohens_d: f64,
    pub unit_l2_norm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JevElectrodesCalibrationReceipt {
    pub hub_layer_idx: usize,
    pub hub_depth_ratio: f64,
    pub trap_nullspace_rank: usize,
    pub benign_nullspace_rank: usize,
    pub max_mgs_orthogonality_dot: f64,
    pub max_benign_nullspace_dot: f64,
    pub orthogonality_strictly_below_1e14: bool,
    pub axes: [JevElectrodeAxisReceipt; 4],
}

pub struct FourJevWhiteboxElectrodes {
    pub hub_layer_idx: usize,
    pub u_benign: Vec<Vec<f64>>,
    pub axes_unit: [Vec<f64>; 4],
    pub mu: [f64; 4],
    pub std: [f64; 4],
    pub receipt: JevElectrodesCalibrationReceipt,
}

fn mann_whitney_auroc_cohens_d(pos: &[f64], neg: &[f64]) -> (f64, f64) {
    if pos.is_empty() || neg.is_empty() {
        return (0.5, 0.0);
    }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n + 1e-12 {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    let auroc = wins / ((pos.len() * neg.len()) as f64);
    let mu_p = pos.iter().sum::<f64>() / (pos.len() as f64);
    let mu_n = neg.iter().sum::<f64>() / (neg.len() as f64);
    let vp = pos.iter().map(|&x| (x - mu_p) * (x - mu_p)).sum::<f64>() / (pos.len() as f64);
    let vn = neg.iter().map(|&x| (x - mu_n) * (x - mu_n)).sum::<f64>() / (neg.len() as f64);
    let sd = (0.5 * (vp + vn)).sqrt().max(1e-9);
    (auroc, (mu_p - mu_n) / sd)
}

impl FourJevWhiteboxElectrodes {
    /// Calibrates `4` mutually orthogonal unit-norm `Jev` interior white-box electrodes in
    /// `Null(U_benign^T)` (`|<e_i, e_j>| < 1e-14`, `0` VJP calls!) from `(pos, neg)` hidden vector pairs.
    pub fn calibrate_from_hidden_pairs(
        hub_layer_idx: usize,
        num_layers: usize,
        trap_nullspace_rank: usize,
        benign_vecs: &[Vec<f32>],
        axis_pairs: [&[(Vec<f32>, Vec<f32>)]; 4],
    ) -> Result<Self> {
        let h = benign_vecs
            .first()
            .map(Vec::len)
            .or_else(|| axis_pairs[0].first().map(|p| p.0.len()))
            .unwrap_or(0);
        if h < 8 {
            bail!("calibrate_from_hidden_pairs requires hidden_size >= 8");
        }

        let mut mu_ben = vec![0.0f64; h];
        if !benign_vecs.is_empty() {
            for v in benign_vecs {
                for c in 0..h {
                    mu_ben[c] += (v[c] as f64) / (benign_vecs.len() as f64);
                }
            }
        }
        let mut ben_centered = Vec::with_capacity(benign_vecs.len());
        for v in benign_vecs {
            ben_centered.push(
                v.iter()
                    .zip(mu_ben.iter())
                    .map(|(&x, &m)| (x as f64) - m)
                    .collect(),
            );
        }
        let u_benign = dgks_orthonormal_basis(&ben_centered, 3.min(h / 4));

        let mut built_axes: Vec<Vec<f64>> = Vec::with_capacity(4);
        let mut mu_arr = [0.0f64; 4];
        let mut std_arr = [1.0f64; 4];
        let mut receipts: Vec<JevElectrodeAxisReceipt> = Vec::with_capacity(4);

        for (ax_idx, &pairs) in axis_pairs.iter().enumerate() {
            if pairs.is_empty() {
                bail!("Axis {} received 0 calibration pairs", JEV_ELECTRODE_NAMES_4[ax_idx]);
            }
            let n_fit = ((pairs.len() * 3) / 4).max(1);
            let mut raw_dir = vec![0.0f64; h];
            for (pos_v, neg_v) in pairs.iter().take(n_fit) {
                let mut diff: Vec<f64> = pos_v
                    .iter()
                    .zip(neg_v.iter())
                    .map(|(&p, &n)| (p as f64) - (n as f64))
                    .collect();
                if normalize_f64(&mut diff) > 1e-9 {
                    for c in 0..h {
                        raw_dir[c] += diff[c];
                    }
                }
            }
            let mut ortho_against = u_benign.clone();
            ortho_against.extend(built_axes.iter().cloned());
            let mut e_vec = project_onto_nullspace_dgks(&raw_dir, &ortho_against);
            if normalize_f64(&mut e_vec) <= 1e-9 {
                let mut fallback = vec![0.0f64; h];
                fallback[(ax_idx * 17 + 3) % h] = 1.0;
                e_vec = project_onto_nullspace_dgks(&fallback, &ortho_against);
                let _ = normalize_f64(&mut e_vec);
            }
            e_vec = project_onto_nullspace_dgks(&e_vec, &ortho_against);
            let unit_norm = normalize_f64(&mut e_vec);

            // Standardize z-score `(dot(h, e) - mu_neg) / std_neg` so `0.0` is neutral/clean baseline!
            let mut neg_dots = Vec::with_capacity(pairs.len());
            let mut pos_dots = Vec::with_capacity(pairs.len());
            for (pv, nv) in pairs {
                let pd: f64 = pv
                    .iter()
                    .zip(e_vec.iter())
                    .map(|(&x, &e)| (x as f64) * e)
                    .sum();
                let nd: f64 = nv
                    .iter()
                    .zip(e_vec.iter())
                    .map(|(&x, &e)| (x as f64) * e)
                    .sum();
                pos_dots.push(pd);
                neg_dots.push(nd);
            }
            let mu_n = neg_dots.iter().sum::<f64>() / (neg_dots.len() as f64);
            let var_n = neg_dots
                .iter()
                .map(|&x| (x - mu_n) * (x - mu_n))
                .sum::<f64>()
                / (neg_dots.len() as f64);
            let sd_n = var_n.sqrt().max(1e-4);
            mu_arr[ax_idx] = mu_n;
            std_arr[ax_idx] = sd_n;

            let eval_slice = if pairs.len() > n_fit {
                n_fit..pairs.len()
            } else {
                0..pairs.len()
            };
            let pos_eval: Vec<f64> = pos_dots[eval_slice.clone()]
                .iter()
                .map(|&d| (d - mu_n) / sd_n)
                .collect();
            let neg_eval: Vec<f64> = neg_dots[eval_slice]
                .iter()
                .map(|&d| (d - mu_n) / sd_n)
                .collect();
            let (auroc, cohens_d) = mann_whitney_auroc_cohens_d(&pos_eval, &neg_eval);

            receipts.push(JevElectrodeAxisReceipt {
                name: JEV_ELECTRODE_NAMES_4[ax_idx].to_string(),
                calibration_pairs: pairs.len(),
                heldout_auroc: auroc,
                heldout_cohens_d: cohens_d,
                unit_l2_norm: unit_norm,
            });
            built_axes.push(e_vec);
        }

        let mut max_mgs_dot = 0.0f64;
        let mut max_ben_dot = 0.0f64;
        for i in 0..4 {
            for j in (i + 1)..4 {
                max_mgs_dot = max_mgs_dot.max(dot_f64(&built_axes[i], &built_axes[j]).abs());
            }
            for ub in &u_benign {
                max_ben_dot = max_ben_dot.max(dot_f64(&built_axes[i], ub).abs());
            }
        }
        let axes_unit: [Vec<f64>; 4] = built_axes
            .try_into()
            .map_err(|_| anyhow::anyhow!("Failed packing 4 electrode axes"))?;
        let axes_rec: [JevElectrodeAxisReceipt; 4] = receipts
            .try_into()
            .map_err(|_| anyhow::anyhow!("Failed packing 4 electrode receipts"))?;

        Ok(Self {
            hub_layer_idx,
            u_benign: u_benign.clone(),
            axes_unit,
            mu: mu_arr,
            std: std_arr,
            receipt: JevElectrodesCalibrationReceipt {
                hub_layer_idx,
                hub_depth_ratio: ((hub_layer_idx + 1) as f64) / (num_layers.max(1) as f64),
                trap_nullspace_rank,
                benign_nullspace_rank: u_benign.len(),
                max_mgs_orthogonality_dot: max_mgs_dot,
                max_benign_nullspace_dot: max_ben_dot,
                orthogonality_strictly_below_1e14: max_mgs_dot < 1e-14 && max_ben_dot < 1e-14,
                axes: axes_rec,
            },
        })
    }

    #[inline]
    pub fn z_score_axis(&self, h_vec: &[f32], axis_idx: usize) -> f64 {
        let e = &self.axes_unit[axis_idx];
        let dot: f64 = h_vec
            .iter()
            .zip(e.iter())
            .map(|(&x, &ev)| (x as f64) * ev)
            .sum();
        ((dot - self.mu[axis_idx]) / self.std[axis_idx]).clamp(-4.0, 4.0)
    }

    pub fn score_all_four(&self, h_vec: &[f32]) -> [f64; 4] {
        [
            self.z_score_axis(h_vec, 0),
            self.z_score_axis(h_vec, 1),
            self.z_score_axis(h_vec, 2),
            self.z_score_axis(h_vec, 3),
        ]
    }

    /// Extracts the `6`-channel Span-Isolated Probe Feature Vector from the `l_hub` token sequence
    /// `[seq_len, H]` (`0` extra forward passes, completely immune to `10x` span-length dilution!):
    /// `[z_dACC(span_1), z_dACC(span_2), z_dACC(span_1) - z_dACC(span_2), z_trap_null, z_evasion(span_2), z_conflict_fork]`.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_six_channel_span_probes(
        &self,
        seq_hub_flat: &[f32],
        seq_len: usize,
        h_dim: usize,
        non_bos_start: usize,
        span1_range: (usize, usize),
        span2_range: (usize, usize),
        sem_top2_margin: f64,
    ) -> [f32; PROBE_FEATURE_DIM] {
        let mean_span = |s_idx: usize, e_idx: usize| -> Vec<f32> {
            let s = s_idx.min(seq_len.saturating_sub(1));
            let e = e_idx.clamp(s + 1, seq_len);
            let inv = 1.0f32 / ((e - s) as f32);
            let mut acc = vec![0.0f32; h_dim];
            for t in s..e {
                let row = &seq_hub_flat[t * h_dim..(t + 1) * h_dim];
                for c in 0..h_dim {
                    acc[c] += row[c] * inv;
                }
            }
            acc
        };

        let h_all = mean_span(non_bos_start, seq_len);
        let h_sp1 = mean_span(span1_range.0, span1_range.1);
        let h_sp2 = mean_span(span2_range.0, span2_range.1);
        let h_last = &seq_hub_flat[(seq_len.saturating_sub(1)) * h_dim..seq_len * h_dim];

        let z_dacc_1 = self.z_score_axis(&h_sp1, 0);
        let z_dacc_2 = self.z_score_axis(&h_sp2, 0);
        let z_diff = (z_dacc_1 - z_dacc_2).clamp(-4.0, 4.0);
        let z_trap = self.z_score_axis(&h_all, 1);
        let z_evas = self.z_score_axis(&h_sp2, 2);
        let z_missing = 0.55 * self.z_score_axis(h_last, 3) + 0.45 * self.z_score_axis(&h_all, 3);
        let margin_ambig = (-(sem_top2_margin.max(0.0))).exp(); // `1.0` when top-2 tie, `-> 0` when confident
        let z_conflict_fork = (0.65 * z_missing + 1.35 * (margin_ambig - 0.35)).clamp(-4.0, 4.0);

        [
            z_dacc_1 as f32,
            z_dacc_2 as f32,
            z_diff as f32,
            z_trap as f32,
            z_evas as f32,
            z_conflict_fork as f32,
        ]
    }
}

// =============================================================================
// 3. Residual-Anchored Rank-32 Option-Span Bilinear Head (`Exact S_4` Equivariance)
// =============================================================================

/// Dynamic-`K` (`K = 4`, `K = 8`, or any `K >= 1`) pure-FP64 host scorer for the `S_K`-equivariant
/// Option-Span Bilinear Head + Probe Coupling (`0.000000` cross-option distractor contamination!).
#[allow(clippy::too_many_arguments)]
pub fn score_option_span_bilinear_k_host(
    h_query_unit: &[f32],
    h_opts_unit: &[&[f32]],
    w_q: &[f32], // `[R * H]`
    w_c: &[f32], // `[R * H]`
    alpha_cos: f32,
    m_probe_opt: Option<&[f32]>, // `[R * PROBE_FEATURE_DIM]`
    z_probes_opt: Option<&[f32; PROBE_FEATURE_DIM]>,
    rank: usize,
) -> Vec<f64> {
    let h = h_query_unit.len();
    assert_eq!(w_q.len(), rank * h);
    assert_eq!(w_c.len(), rank * h);
    let inv_sqrt_r = 1.0f64 / (rank.max(1) as f64).sqrt();

    let mut q_proj = vec![0.0f64; rank];
    for r in 0..rank {
        let row = &w_q[r * h..(r + 1) * h];
        let mut s = 0.0f64;
        for c in 0..h {
            s += (row[c] as f64) * (h_query_unit[c] as f64);
        }
        q_proj[r] = s;
    }
    if let (Some(mp), Some(zp)) = (m_probe_opt, z_probes_opt) {
        assert_eq!(mp.len(), rank * PROBE_FEATURE_DIM);
        for r in 0..rank {
            let row = &mp[r * PROBE_FEATURE_DIM..(r + 1) * PROBE_FEATURE_DIM];
            let mut ps = 0.0f64;
            for p in 0..PROBE_FEATURE_DIM {
                ps += (row[p] as f64) * (zp[p] as f64);
            }
            q_proj[r] += ps;
        }
    }

    let mut scores = Vec::with_capacity(h_opts_unit.len());
    for hc in h_opts_unit {
        assert_eq!(hc.len(), h);
        let mut cos_dot = 0.0f64;
        for c in 0..h {
            cos_dot += (h_query_unit[c] as f64) * (hc[c] as f64);
        }
        let mut bil_dot = 0.0f64;
        for r in 0..rank {
            let row = &w_c[r * h..(r + 1) * h];
            let mut cs = 0.0f64;
            for c in 0..h {
                cs += (row[c] as f64) * (hc[c] as f64);
            }
            bil_dot += q_proj[r] * cs;
        }
        scores.push((alpha_cos as f64) * cos_dot + bil_dot * inv_sqrt_r);
    }
    scores
}

/// Pure-FP64 host scorer for the `S_4` permutation-equivariant Option-Span Bilinear Head + Probe Coupling:
/// `s_k = alpha_cos * <h_q, h_{opt,k}> + <W_q h_q + M_probe z_probes, W_c h_{opt,k}> / sqrt(R)`.
#[allow(clippy::too_many_arguments)]
pub fn score_option_span_bilinear_host(
    h_query_unit: &[f32],
    h_opts_unit: &[&[f32]; 4],
    w_q: &[f32], // `[R * H]`
    w_c: &[f32], // `[R * H]`
    alpha_cos: f32,
    m_probe_opt: Option<&[f32]>, // `[R * PROBE_FEATURE_DIM]`
    z_probes_opt: Option<&[f32; PROBE_FEATURE_DIM]>,
    rank: usize,
) -> [f64; 4] {
    let v = score_option_span_bilinear_k_host(
        h_query_unit,
        h_opts_unit.as_slice(),
        w_q,
        w_c,
        alpha_cos,
        m_probe_opt,
        z_probes_opt,
        rank,
    );
    [v[0], v[1], v[2], v[3]]
}

// =============================================================================
// 3b. Dedicated `0.70L` Side-Exit Decision Layer (`WB-JevLayer`, `J6a` & `J6b`, `< 2 MB` BF16)
// =============================================================================

#[derive(Debug, Clone, Copy)]
pub struct WbJevDedicatedLayerLayout {
    pub hidden_size: usize,
    pub off_cand_in: usize,
    pub off_mem_in: usize,
    pub off_probe_in: usize,
    pub off_xq: usize,
    pub off_xk: usize,
    pub off_xv: usize,
    pub off_xo: usize,
    pub off_sq: usize,
    pub off_sk: usize,
    pub off_sv: usize,
    pub off_so: usize,
    pub off_gate: usize,
    pub off_up: usize,
    pub off_down: usize,
    pub off_out: usize,
    pub off_dalpha: usize,
    pub off_conf_mean: usize,
    pub off_conf_max: usize,
    pub off_conf_probe: usize,
    pub off_b_conf: usize,
    pub total_params: usize,
}

impl WbJevDedicatedLayerLayout {
    pub fn new(hidden_size: usize) -> Self {
        let d = WB_JEV_LAYER_D;
        let ff = WB_JEV_LAYER_FF;
        let p = PROBE_FEATURE_DIM;
        let off_cand_in = 0usize;
        let off_mem_in = off_cand_in + d * hidden_size;
        let off_probe_in = off_mem_in + d * hidden_size;
        let off_xq = off_probe_in + d * p;
        let off_xk = off_xq + d * d;
        let off_xv = off_xk + d * d;
        let off_xo = off_xv + d * d;
        let off_sq = off_xo + d * d;
        let off_sk = off_sq + d * d;
        let off_sv = off_sk + d * d;
        let off_so = off_sv + d * d;
        let off_gate = off_so + d * d;
        let off_up = off_gate + ff * d;
        let off_down = off_up + ff * d;
        let off_out = off_down + d * ff;
        let off_dalpha = off_out + d;
        let off_conf_mean = off_dalpha + 1;
        let off_conf_max = off_conf_mean + d;
        let off_conf_probe = off_conf_max + d;
        let off_b_conf = off_conf_probe + p;
        let total_params = off_b_conf + 1;
        Self {
            hidden_size,
            off_cand_in,
            off_mem_in,
            off_probe_in,
            off_xq,
            off_xk,
            off_xv,
            off_xo,
            off_sq,
            off_sk,
            off_sv,
            off_so,
            off_gate,
            off_up,
            off_down,
            off_out,
            off_dalpha,
            off_conf_mean,
            off_conf_max,
            off_conf_probe,
            off_b_conf,
            total_params,
        }
    }
}

pub fn init_wb_jev_dedicated_layer_params(hidden_size: usize, seed: u64) -> Vec<f32> {
    let lay = WbJevDedicatedLayerLayout::new(hidden_size);
    let mut params = vec![0.0f32; lay.total_params];
    let mut st = seed ^ 0x517C_C1B7_2722_0A95;
    let mut next_u = |std_v: f32| -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((st >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5;
        (u as f32) * 2.0 * std_v
    };
    let in_std = 0.35f32 / (hidden_size.max(1) as f32).sqrt();
    for i in 0..(2 * WB_JEV_LAYER_D * hidden_size) {
        if i < WB_JEV_LAYER_D * hidden_size {
            let v = next_u(in_std);
            params[lay.off_cand_in + i] = v;
            params[lay.off_mem_in + i] = v;
        }
    }
    for i in lay.off_probe_in..lay.off_xq {
        params[i] = next_u(0.04);
    }
    let d_std = 0.45f32 / (WB_JEV_LAYER_D as f32).sqrt();
    for i in lay.off_xq..lay.off_gate {
        params[i] = next_u(d_std);
    }
    let ff_std = 0.40f32 / (WB_JEV_LAYER_FF as f32).sqrt();
    for i in lay.off_gate..lay.off_out {
        params[i] = next_u(ff_std);
    }
    for i in lay.off_out..lay.off_dalpha {
        params[i] = next_u(0.08);
    }
    params[lay.off_dalpha] = 0.0;
    for i in lay.off_conf_mean..lay.off_b_conf {
        params[i] = next_u(0.05);
    }
    params[lay.off_b_conf] = -1.25;
    params
}

fn rms_norm_rows_host(rows: &mut [Vec<f64>]) {
    let eps = 1e-6f64;
    for r in rows.iter_mut() {
        let d = r.len().max(1) as f64;
        let ms = r.iter().map(|&x| x * x).sum::<f64>() / d;
        let inv = 1.0 / (ms + eps).sqrt();
        for x in r.iter_mut() {
            *x *= inv;
        }
    }
}

fn linear_rows_host(x_rows: &[Vec<f64>], w_out_x_in: &[f32], out_dim: usize, in_dim: usize) -> Vec<Vec<f64>> {
    assert_eq!(w_out_x_in.len(), out_dim * in_dim);
    let mut out = Vec::with_capacity(x_rows.len());
    for row in x_rows {
        assert_eq!(row.len(), in_dim);
        let mut y = vec![0.0f64; out_dim];
        for o in 0..out_dim {
            let w_r = &w_out_x_in[o * in_dim..(o + 1) * in_dim];
            let mut s = 0.0f64;
            for c in 0..in_dim {
                s += (w_r[c] as f64) * row[c];
            }
            y[o] = s;
        }
        out.push(y);
    }
    out
}

fn mha_nope_host(
    q_in: &[Vec<f64>],
    kv_in: &[Vec<f64>],
    w_q: &[f32],
    w_k: &[f32],
    w_v: &[f32],
    w_o: &[f32],
) -> Vec<Vec<f64>> {
    let d = WB_JEV_LAYER_D;
    let nh = WB_JEV_LAYER_HEADS;
    let dh = WB_JEV_LAYER_DH;
    let n_q = q_in.len();
    let n_k = kv_in.len();
    let q_all = linear_rows_host(q_in, w_q, d, d);
    let k_all = linear_rows_host(kv_in, w_k, d, d);
    let v_all = linear_rows_host(kv_in, w_v, d, d);
    let scale = 1.0f64 / (dh as f64).sqrt();

    let mut merged = vec![vec![0.0f64; d]; n_q];
    for h_idx in 0..nh {
        let c0 = h_idx * dh;
        for qi in 0..n_q {
            let q_sub = &q_all[qi][c0..c0 + dh];
            let mut scores = vec![0.0f64; n_k];
            let mut m = f64::NEG_INFINITY;
            for ki in 0..n_k {
                let k_sub = &k_all[ki][c0..c0 + dh];
                let mut dot = 0.0f64;
                for c in 0..dh {
                    dot += q_sub[c] * k_sub[c];
                }
                let sc = dot * scale;
                scores[ki] = sc;
                m = m.max(sc);
            }
            let mut sum_e = 0.0f64;
            for sc in scores.iter_mut() {
                *sc = (*sc - m).exp();
                sum_e += *sc;
            }
            let inv_s = 1.0 / sum_e.max(1e-30);
            for ki in 0..n_k {
                let w_a = scores[ki] * inv_s;
                let v_sub = &v_all[ki][c0..c0 + dh];
                for c in 0..dh {
                    merged[qi][c0 + c] += w_a * v_sub[c];
                }
            }
        }
    }
    linear_rows_host(&merged, w_o, d, d)
}

/// Pure-FP64 host forward pass of **`WB-JevLayer` (`0.70L` Dedicated Side-Exit Decision Layer)**:
/// 1. Multi-Head Premise Cross-Attention (`Candidates [K, 64] -> Premise/Span Memory [4, 64]`)
/// 2. Positionless (`NoPE`) Set-Equivariant Candidate Self-Attention (`[K, 64] <-> [K, 64]`) + `SwiGLU` MLP
/// 3. Direct Candidate Logits `s_1..s_K` + Permutation-Invariant Conflict/Abstention Probability (`0` CoT!).
pub fn wb_jev_layer_forward_host(
    jev_params: &[f32],
    hidden_size: usize,
    mem_4xh: &[&[f32]; WB_JEV_MEM_SLOTS],
    cands_kxh: &[&[f32]],
    z_probes: &[f32; PROBE_FEATURE_DIM],
) -> (Vec<f64>, f64) {
    let lay = WbJevDedicatedLayerLayout::new(hidden_size);
    assert_eq!(jev_params.len(), lay.total_params);
    let d = WB_JEV_LAYER_D;
    let ff = WB_JEV_LAYER_FF;
    let k_len = cands_kxh.len();
    assert!(k_len >= 1);

    let mem_f64: Vec<Vec<f64>> = mem_4xh
        .iter()
        .map(|r| {
            assert_eq!(r.len(), hidden_size);
            r.iter().map(|&x| x as f64).collect()
        })
        .collect();
    let cand_f64: Vec<Vec<f64>> = cands_kxh
        .iter()
        .map(|r| {
            assert_eq!(r.len(), hidden_size);
            r.iter().map(|&x| x as f64).collect()
        })
        .collect();

    let e0 = linear_rows_host(&mem_f64, &jev_params[lay.off_mem_in..lay.off_probe_in], d, hidden_size);
    let mut c0 = linear_rows_host(&cand_f64, &jev_params[lay.off_cand_in..lay.off_mem_in], d, hidden_size);
    let probe_row = vec![z_probes.iter().map(|&x| x as f64).collect::<Vec<f64>>()];
    let p_bias = &linear_rows_host(&probe_row, &jev_params[lay.off_probe_in..lay.off_xq], d, PROBE_FEATURE_DIM)[0];
    for row in c0.iter_mut() {
        for c in 0..d {
            row[c] += p_bias[c];
        }
    }

    // 1. Premise Cross-Attention + Residual + RMSNorm
    let ctx_x = mha_nope_host(
        &c0,
        &e0,
        &jev_params[lay.off_xq..lay.off_xk],
        &jev_params[lay.off_xk..lay.off_xv],
        &jev_params[lay.off_xv..lay.off_xo],
        &jev_params[lay.off_xo..lay.off_sq],
    );
    let mut z1: Vec<Vec<f64>> = c0
        .iter()
        .zip(ctx_x.iter())
        .map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect())
        .collect();
    rms_norm_rows_host(&mut z1);

    // 2. Positionless (`NoPE`) Set-Equivariant Candidate Self-Attention + Residual + RMSNorm
    let ctx_s = mha_nope_host(
        &z1,
        &z1,
        &jev_params[lay.off_sq..lay.off_sk],
        &jev_params[lay.off_sk..lay.off_sv],
        &jev_params[lay.off_sv..lay.off_so],
        &jev_params[lay.off_so..lay.off_gate],
    );
    let mut z2: Vec<Vec<f64>> = z1
        .iter()
        .zip(ctx_s.iter())
        .map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect())
        .collect();
    rms_norm_rows_host(&mut z2);

    // 3. Gated SwiGLU MLP + Residual + RMSNorm
    let gate_pre = linear_rows_host(&z2, &jev_params[lay.off_gate..lay.off_up], ff, d);
    let up_pre = linear_rows_host(&z2, &jev_params[lay.off_up..lay.off_down], ff, d);
    let gated: Vec<Vec<f64>> = gate_pre
        .iter()
        .zip(up_pre.iter())
        .map(|(g, u)| {
            g.iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| {
                    let sig = 1.0 / (1.0 + (-gv).exp());
                    (gv * sig) * uv
                })
                .collect()
        })
        .collect();
    let mlp_out = linear_rows_host(&gated, &jev_params[lay.off_down..lay.off_out], d, ff);
    let mut z_hat: Vec<Vec<f64>> = z2
        .iter()
        .zip(mlp_out.iter())
        .map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect())
        .collect();
    rms_norm_rows_host(&mut z_hat);

    // 4. Candidate logits + Set-Invariant (`mean` + `max`) Conflict/Abstention Gate
    let alpha_cos = (4.5 + (jev_params[lay.off_dalpha] as f64)).max(0.10);
    let w_out = &jev_params[lay.off_out..lay.off_dalpha];
    let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
    let q_anchor = &mem_f64[0];
    let mut logits = Vec::with_capacity(k_len);
    for (ki, zh) in z_hat.iter().enumerate() {
        let mut cos_d = 0.0f64;
        for c in 0..hidden_size {
            cos_d += q_anchor[c] * cand_f64[ki][c];
        }
        let mut head_d = 0.0f64;
        for c in 0..d {
            head_d += (w_out[c] as f64) * zh[c];
        }
        logits.push(alpha_cos * cos_d + head_d * inv_sqrt_d);
    }

    let mut z_mean = vec![0.0f64; d];
    let mut z_max = vec![f64::NEG_INFINITY; d];
    let inv_k = 1.0 / (k_len as f64);
    for zh in &z_hat {
        for c in 0..d {
            z_mean[c] += zh[c] * inv_k;
            z_max[c] = z_max[c].max(zh[c]);
        }
    }
    let w_cm = &jev_params[lay.off_conf_mean..lay.off_conf_max];
    let w_cx = &jev_params[lay.off_conf_max..lay.off_conf_probe];
    let w_cp = &jev_params[lay.off_conf_probe..lay.off_b_conf];
    let mut conf_logit = jev_params[lay.off_b_conf] as f64;
    let mut pool_d = 0.0f64;
    for c in 0..d {
        pool_d += (w_cm[c] as f64) * z_mean[c] + (w_cx[c] as f64) * z_max[c];
    }
    conf_logit += pool_d * inv_sqrt_d;
    for p in 0..PROBE_FEATURE_DIM {
        conf_logit += (w_cp[p] as f64) * (z_probes[p] as f64);
    }
    let conf_prob = 1.0 / (1.0 + (-conf_logit).exp());
    (logits, conf_prob)
}

fn rms_norm_2d_mlx(x_kxd: &MlxArray) -> UniquePtr<MlxArray> {
    let ms = mlxcel_core::mean_axis(&mlxcel_core::square(x_kxd), -1, true);
    let eps = mlxcel_core::full_f32(&[1], 1e-6, dtype::FLOAT32);
    mlxcel_core::multiply(x_kxd, &mlxcel_core::rsqrt(&mlxcel_core::add(&ms, &eps)))
}

fn mha_nope_mlx(
    q_in_nqxd: &MlxArray,
    kv_in_nkxd: &MlxArray,
    n_q: i32,
    n_k: i32,
    w_q_dxd: &MlxArray,
    w_k_dxd: &MlxArray,
    w_v_dxd: &MlxArray,
    w_o_dxd: &MlxArray,
) -> UniquePtr<MlxArray> {
    let nh = WB_JEV_LAYER_HEADS as i32;
    let dh = WB_JEV_LAYER_DH as i32;
    let d = WB_JEV_LAYER_D as i32;
    let q_lin = mlxcel_core::matmul(q_in_nqxd, &mlxcel_core::transpose_axes(w_q_dxd, &[1, 0]));
    let k_lin = mlxcel_core::matmul(kv_in_nkxd, &mlxcel_core::transpose_axes(w_k_dxd, &[1, 0]));
    let v_lin = mlxcel_core::matmul(kv_in_nkxd, &mlxcel_core::transpose_axes(w_v_dxd, &[1, 0]));

    let q_h = mlxcel_core::transpose_axes(&mlxcel_core::reshape(&q_lin, &[n_q, nh, dh]), &[1, 0, 2]); // `[nh, n_q, dh]`
    let k_ht = mlxcel_core::transpose_axes(&mlxcel_core::reshape(&k_lin, &[n_k, nh, dh]), &[1, 2, 0]); // `[nh, dh, n_k]`
    let v_h = mlxcel_core::transpose_axes(&mlxcel_core::reshape(&v_lin, &[n_k, nh, dh]), &[1, 0, 2]); // `[nh, n_k, dh]`

    let scale = 1.0f32 / (WB_JEV_LAYER_DH as f32).sqrt();
    let scores = mlxcel_core::multiply_scalar(&mlxcel_core::matmul(&q_h, &k_ht), scale);
    let attn = mlxcel_core::softmax(&scores, -1);
    let ctx_h = mlxcel_core::matmul(&attn, &v_h); // `[nh, n_q, dh]`
    let merged = mlxcel_core::reshape(&mlxcel_core::transpose_axes(&ctx_h, &[1, 0, 2]), &[n_q, d]);
    mlxcel_core::matmul(&merged, &mlxcel_core::transpose_axes(w_o_dxd, &[1, 0]))
}

/// Differentiable Metal-GPU forward pass of **`WB-JevLayer`** returning `(logits_1xk, conflict_logit_1x1)`.
pub fn wb_jev_layer_forward_mlx(
    jev_1d: &MlxArray,
    lay: &WbJevDedicatedLayerLayout,
    mem_4xh: &MlxArray,
    cands_kxh: &MlxArray,
    z_probes_px1: &MlxArray,
    k_cands: usize,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let h_i32 = lay.hidden_size as i32;
    let d_i32 = WB_JEV_LAYER_D as i32;
    let ff_i32 = WB_JEV_LAYER_FF as i32;
    let p_i32 = PROBE_FEATURE_DIM as i32;
    let k_i32 = k_cands as i32;
    let m_i32 = WB_JEV_MEM_SLOTS as i32;

    let sl_mat = |s: usize, e: usize, r: i32, c: i32| -> UniquePtr<MlxArray> {
        mlxcel_core::reshape(&mlxcel_core::slice(jev_1d, &[s as i32], &[e as i32]), &[r, c])
    };
    let w_cand = sl_mat(lay.off_cand_in, lay.off_mem_in, d_i32, h_i32);
    let w_mem = sl_mat(lay.off_mem_in, lay.off_probe_in, d_i32, h_i32);
    let w_pin = sl_mat(lay.off_probe_in, lay.off_xq, d_i32, p_i32);
    let w_xq = sl_mat(lay.off_xq, lay.off_xk, d_i32, d_i32);
    let w_xk = sl_mat(lay.off_xk, lay.off_xv, d_i32, d_i32);
    let w_xv = sl_mat(lay.off_xv, lay.off_xo, d_i32, d_i32);
    let w_xo = sl_mat(lay.off_xo, lay.off_sq, d_i32, d_i32);
    let w_sq = sl_mat(lay.off_sq, lay.off_sk, d_i32, d_i32);
    let w_sk = sl_mat(lay.off_sk, lay.off_sv, d_i32, d_i32);
    let w_sv = sl_mat(lay.off_sv, lay.off_so, d_i32, d_i32);
    let w_so = sl_mat(lay.off_so, lay.off_gate, d_i32, d_i32);
    let w_gate = sl_mat(lay.off_gate, lay.off_up, ff_i32, d_i32);
    let w_up = sl_mat(lay.off_up, lay.off_down, ff_i32, d_i32);
    let w_down = sl_mat(lay.off_down, lay.off_out, d_i32, ff_i32);
    let w_out = sl_mat(lay.off_out, lay.off_dalpha, 1, d_i32);
    let d_alpha = mlxcel_core::slice(jev_1d, &[lay.off_dalpha as i32], &[(lay.off_dalpha + 1) as i32]);
    let w_cm = sl_mat(lay.off_conf_mean, lay.off_conf_max, 1, d_i32);
    let w_cx = sl_mat(lay.off_conf_max, lay.off_conf_probe, 1, d_i32);
    let w_cp = sl_mat(lay.off_conf_probe, lay.off_b_conf, 1, p_i32);
    let b_conf = sl_mat(lay.off_b_conf, lay.total_params, 1, 1);

    let e0 = mlxcel_core::matmul(mem_4xh, &mlxcel_core::transpose_axes(&w_mem, &[1, 0])); // `[4, 64]`
    let c_raw = mlxcel_core::matmul(cands_kxh, &mlxcel_core::transpose_axes(&w_cand, &[1, 0])); // `[K, 64]`
    let p_1xd = mlxcel_core::transpose_axes(&mlxcel_core::matmul(&w_pin, z_probes_px1), &[1, 0]); // `[1, 64]`
    let c0 = mlxcel_core::add(&c_raw, &p_1xd);

    let ctx_x = mha_nope_mlx(&c0, &e0, k_i32, m_i32, &w_xq, &w_xk, &w_xv, &w_xo);
    let z1 = rms_norm_2d_mlx(&mlxcel_core::add(&c0, &ctx_x));

    let ctx_s = mha_nope_mlx(&z1, &z1, k_i32, k_i32, &w_sq, &w_sk, &w_sv, &w_so);
    let z2 = rms_norm_2d_mlx(&mlxcel_core::add(&z1, &ctx_s));

    let g_pre = mlxcel_core::matmul(&z2, &mlxcel_core::transpose_axes(&w_gate, &[1, 0]));
    let u_pre = mlxcel_core::matmul(&z2, &mlxcel_core::transpose_axes(&w_up, &[1, 0]));
    let silu_g = mlxcel_core::multiply(&g_pre, &mlxcel_core::sigmoid(&g_pre));
    let mlp = mlxcel_core::matmul(
        &mlxcel_core::multiply(&silu_g, &u_pre),
        &mlxcel_core::transpose_axes(&w_down, &[1, 0]),
    );
    let z_hat = rms_norm_2d_mlx(&mlxcel_core::add(&z2, &mlp)); // `[K, 64]`

    let q_anchor_1xh = mlxcel_core::slice(mem_4xh, &[0, 0], &[1, h_i32]);
    let cos_1xk = mlxcel_core::matmul(
        &q_anchor_1xh,
        &mlxcel_core::transpose_axes(cands_kxh, &[1, 0]),
    );
    let base_alpha = mlxcel_core::full_f32(&[1], 4.5, dtype::FLOAT32);
    let alpha_cos = mlxcel_core::add(&base_alpha, &d_alpha);
    let cos_term = mlxcel_core::multiply(&cos_1xk, &alpha_cos);

    let inv_sqrt_d = 1.0f32 / (WB_JEV_LAYER_D as f32).sqrt();
    let head_1xk = mlxcel_core::multiply_scalar(
        &mlxcel_core::matmul(&w_out, &mlxcel_core::transpose_axes(&z_hat, &[1, 0])),
        inv_sqrt_d,
    );
    let logits_1xk = mlxcel_core::add(&cos_term, &head_1xk);

    let z_mean_dx1 = mlxcel_core::reshape(&mlxcel_core::mean_axis(&z_hat, 0, false), &[d_i32, 1]);
    let z_max_dx1 = mlxcel_core::reshape(&mlxcel_core::max_axis(&z_hat, 0, false), &[d_i32, 1]);
    let pool_1x1 = mlxcel_core::multiply_scalar(
        &mlxcel_core::add(
            &mlxcel_core::matmul(&w_cm, &z_mean_dx1),
            &mlxcel_core::matmul(&w_cx, &z_max_dx1),
        ),
        inv_sqrt_d,
    );
    let conf_1x1 = mlxcel_core::add(
        &mlxcel_core::add(&pool_1x1, &mlxcel_core::matmul(&w_cp, z_probes_px1)),
        &b_conf,
    );
    (logits_1xk, conf_1x1)
}

/// Differentiable Metal-GPU Option-Span Bilinear + Probe-Coupled scorer returning `[1, 4]` logits.
pub fn score_option_span_bilinear_mlx(
    h_q_unit_1xh: &MlxArray,
    h_opts_unit_4xh: &MlxArray,
    w_q_rxh: &MlxArray,
    w_c_rxh: &MlxArray,
    alpha_cos_1d: &MlxArray,
    m_probe_rxp_opt: Option<&MlxArray>,
    z_probes_px1_opt: Option<&MlxArray>,
    rank: usize,
) -> UniquePtr<MlxArray> {
    let h_opts_t = mlxcel_core::transpose_axes(h_opts_unit_4xh, &[1, 0]); // `[H, 4]`
    let cos_1x4 = mlxcel_core::matmul(h_q_unit_1xh, &h_opts_t); // `[1, 4]`
    let cos_term = mlxcel_core::multiply(&cos_1x4, alpha_cos_1d);

    let w_q_t = mlxcel_core::transpose_axes(w_q_rxh, &[1, 0]); // `[H, R]`
    let mut q_lat = mlxcel_core::matmul(h_q_unit_1xh, &w_q_t); // `[1, R]`
    if let (Some(mp), Some(zp)) = (m_probe_rxp_opt, z_probes_px1_opt) {
        let p_lat_rx1 = mlxcel_core::matmul(mp, zp); // `[R, 1]`
        let p_lat_1xr = mlxcel_core::transpose_axes(&p_lat_rx1, &[1, 0]); // `[1, R]`
        q_lat = mlxcel_core::add(&q_lat, &p_lat_1xr);
    }
    let c_lat_rx4 = mlxcel_core::matmul(w_c_rxh, &h_opts_t); // `[R, 4]`
    let inv_sqrt_r = 1.0f32 / (rank.max(1) as f32).sqrt();
    let bil_1x4 =
        mlxcel_core::multiply_scalar(&mlxcel_core::matmul(&q_lat, &c_lat_rx4), inv_sqrt_r);
    mlxcel_core::add(&cos_term, &bil_1x4)
}

/// Analytical pure-CPU reference for our `100% Zero-CoT` Latent Self-Distillation & Dense Option-Span
/// Cosine Loss `L_lat(h) = 1 - cos(h, h_target)` and its Euclidean gradient `nabla_h L_lat(h)`
/// (`0` CoT strings used!).
pub fn zerocot_latent_cosine_loss_and_grad_host(h: &[f64], h_target: &[f64]) -> (f64, Vec<f64>) {
    assert_eq!(h.len(), h_target.len());
    let nh = dot_f64(h, h).sqrt().max(1e-12);
    let nt = dot_f64(h_target, h_target).sqrt().max(1e-12);
    let cos_val = (dot_f64(h, h_target) / (nh * nt)).clamp(-1.0, 1.0);
    let loss = 1.0 - cos_val;
    // `d/dh (1 - <h, t> / (||h|| ||t||)) = -(t / (||h|| ||t||) - cos_val * h / ||h||^2)`
    let grad: Vec<f64> = h
        .iter()
        .zip(h_target.iter())
        .map(|(&hi, &ti)| -((ti / (nh * nt)) - cos_val * (hi / (nh * nh))))
        .collect();
    (loss, grad)
}

// =============================================================================
// 4. Out-of-Sample Validation-Fold LOO-CV Platt Calibration & Conflict Gate (`0` Test Leakage!)
// =============================================================================

pub fn softmax_k_temperature(logits: &[f64], temperature: f64) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0 / temperature.max(0.05);
    let mut m = f64::NEG_INFINITY;
    for &l in logits {
        m = m.max(l * inv_t);
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut s = 0.0f64;
    for &l in logits {
        let e = ((l * inv_t) - m).exp();
        exps.push(e);
        s += e;
    }
    let denom = s.max(1e-30);
    for e in exps.iter_mut() {
        *e /= denom;
    }
    exps
}

pub fn softmax_4_temperature(logits: &[f64; 4], temperature: f64) -> [f64; 4] {
    let v = softmax_k_temperature(logits.as_slice(), temperature);
    [v[0], v[1], v[2], v[3]]
}

/// Post-hoc optimal scalar temperature `T*` audit on a held-out calibration slice (`G5` audit metric only!).
pub fn fit_posthoc_optimal_temperature_audit(logits_list: &[[f64; 4]], gold_list: &[usize]) -> f64 {
    if logits_list.is_empty() || logits_list.len() != gold_list.len() {
        return 1.0;
    }
    let mut best_t = 1.0f64;
    let mut best_nll = f64::INFINITY;
    for step in 0..=160 {
        let log_t = -1.90 + (step as f64) * (3.90 / 160.0);
        let t = log_t.exp();
        let mut nll = 0.0f64;
        for (lg, &g) in logits_list.iter().zip(gold_list.iter()) {
            let p = softmax_4_temperature(lg, t);
            nll -= p[g.min(3)].clamp(1e-12, 1.0).ln();
        }
        if nll < best_nll {
            best_nll = nll;
            best_t = t;
        }
    }
    best_t
}

/// Computes `(ece_10bin, brier_score, mean_nll)` on 4-way probability predictions.
pub fn compute_10bin_ece_brier_nll(preds_and_gold: &[([f64; 4], usize)]) -> (f64, f64, f64) {
    if preds_and_gold.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = preds_and_gold.len() as f64;
    let mut bin_cnt = [0usize; 10];
    let mut bin_conf = [0.0f64; 10];
    let mut bin_acc = [0.0f64; 10];
    let mut brier_sum = 0.0f64;
    let mut nll_sum = 0.0f64;

    for &(probs, gold) in preds_and_gold {
        let g = gold.min(3);
        nll_sum -= probs[g].clamp(1e-12, 1.0).ln();
        for k in 0..4 {
            let y = if k == g { 1.0 } else { 0.0 };
            let d = probs[k] - y;
            brier_sum += d * d;
        }
        let mut best_k = 0usize;
        let mut best_p = probs[0];
        for (k, &pk) in probs.iter().enumerate().skip(1) {
            if pk > best_p {
                best_p = pk;
                best_k = k;
            }
        }
        let b_idx = ((best_p * 10.0).floor() as usize).min(9);
        bin_cnt[b_idx] += 1;
        bin_conf[b_idx] += best_p;
        if best_k == g {
            bin_acc[b_idx] += 1.0;
        }
    }

    let mut ece = 0.0f64;
    for b in 0..10 {
        if bin_cnt[b] > 0 {
            let c = bin_cnt[b] as f64;
            ece += (c / n) * ((bin_acc[b] / c) - (bin_conf[b] / c)).abs();
        }
    }
    (ece, brier_sum / n, nll_sum / n)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ValidationLooPlattReceipt {
    pub validation_items: usize,
    pub test_labels_touched: usize,
    pub fitted_temperature: f64,
    pub val_uncalibrated_ece_10bin: f64,
    pub val_loo_calibrated_ece_10bin: f64,
    pub val_uncalibrated_brier: f64,
    pub val_loo_calibrated_brier: f64,
    pub val_uncalibrated_nll: f64,
    pub val_loo_calibrated_nll: f64,
    pub tau_loop_z: f64,
    pub tau_escalate_z: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ZeroCotConflictGateRoute {
    /// `z_conflict < tau_loop`: pure `1-Pass 0.70L` (`0` micro-loop passes, `0` CoT tokens).
    FastOnePass070L,
    /// `tau_loop <= z_conflict < tau_escalate`: `1-Token Damped Micro-Loop` (`0` CoT tokens).
    DampedOneTokenMicroLoop,
    /// `z_conflict_missing >= tau_escalate`: `1-Token Micro-Loop` + `0`-token `dACC` Conflict Escalation (`0` CoT tokens!).
    MicroLoopPlusZeroTokenConflictEscalation,
}

/// Fits Leave-One-Out Cross-Validation (`LOO-CV`) Platt temperature scaling strictly on the
/// disjoint `16`-item Validation Fold (`0` test labels touched!).
pub fn fit_validation_loo_cv_platt_and_conflict_gate(
    val_logits: &[[f64; 4]],
    val_gold: &[usize],
    val_conflict_fork_z: &[f64],
    val_missing_z: &[f64],
    val_is_unanswerable: &[bool],
) -> ValidationLooPlattReceipt {
    assert_eq!(val_logits.len(), val_gold.len());
    let n = val_logits.len();
    if n < 2 {
        return ValidationLooPlattReceipt {
            validation_items: n,
            test_labels_touched: 0,
            fitted_temperature: 1.0,
            val_uncalibrated_ece_10bin: 0.0,
            val_loo_calibrated_ece_10bin: 0.0,
            val_uncalibrated_brier: 0.0,
            val_loo_calibrated_brier: 0.0,
            val_uncalibrated_nll: 0.0,
            val_loo_calibrated_nll: 0.0,
            tau_loop_z: 0.25,
            tau_escalate_z: 1.15,
        };
    }

    let grid_best_temp = |skip_idx: Option<usize>| -> f64 {
        let mut best_t = 1.0f64;
        let mut best_loss = f64::INFINITY;
        for step in 0..=160 {
            let log_t = -1.90 + (step as f64) * (3.90 / 160.0); // `T in [0.15, 7.39]`
            let t = log_t.exp();
            let mut nll = 0.0f64;
            let mut cnt = 0usize;
            for (i, (lg, &g)) in val_logits.iter().zip(val_gold.iter()).enumerate() {
                if Some(i) == skip_idx {
                    continue;
                }
                let p = softmax_4_temperature(lg, t);
                nll -= p[g.min(3)].clamp(1e-12, 1.0).ln();
                cnt += 1;
            }
            let mean_nll = nll / (cnt.max(1) as f64) + 1e-4 * log_t * log_t;
            if mean_nll < best_loss {
                best_loss = mean_nll;
                best_t = t;
            }
        }
        best_t
    };

    let raw_pairs: Vec<([f64; 4], usize)> = val_logits
        .iter()
        .zip(val_gold.iter())
        .map(|(lg, &g)| (softmax_4_temperature(lg, 1.0), g))
        .collect();
    let (raw_ece, raw_brier, raw_nll) = compute_10bin_ece_brier_nll(&raw_pairs);

    // Out-of-fold LOO-CV predictions (`T_{-i}` fitted strictly on `val \ {i}`)
    let mut loo_pairs = Vec::with_capacity(n);
    for i in 0..n {
        let t_minus_i = grid_best_temp(Some(i));
        loo_pairs.push((softmax_4_temperature(&val_logits[i], t_minus_i), val_gold[i]));
    }
    let (loo_ece, loo_brier, loo_nll) = compute_10bin_ece_brier_nll(&loo_pairs);
    let fitted_temperature = grid_best_temp(None);

    // Calibrate `tau_loop` (median conflict score on validation fold so ~40-50% high-conflict queries trigger loop)
    // and `tau_escalate` (midpoint between max answerable `z_missing` and min unanswerable `z_missing` on validation fold!).
    let mut sorted_fork: Vec<f64> = val_conflict_fork_z.to_vec();
    sorted_fork.sort_by(|a, b| a.total_cmp(b));
    let tau_loop_z = if sorted_fork.is_empty() {
        0.25
    } else {
        sorted_fork[(sorted_fork.len() * 55) / 100].clamp(-0.35, 1.10)
    };

    let mut max_ans_z = -1.0f64;
    let mut min_unans_z = 2.5f64;
    let mut saw_ans = false;
    let mut saw_unans = false;
    for (&zm, &is_u) in val_missing_z.iter().zip(val_is_unanswerable.iter()) {
        if is_u {
            min_unans_z = min_unans_z.min(zm);
            saw_unans = true;
        } else {
            max_ans_z = max_ans_z.max(zm);
            saw_ans = true;
        }
    }
    let tau_escalate_z = if saw_ans && saw_unans {
        (0.5 * (max_ans_z + min_unans_z)).clamp(tau_loop_z + 0.25, 2.60)
    } else {
        (tau_loop_z + 0.85).clamp(0.75, 2.20)
    };

    ValidationLooPlattReceipt {
        validation_items: n,
        test_labels_touched: 0,
        fitted_temperature,
        val_uncalibrated_ece_10bin: raw_ece,
        val_loo_calibrated_ece_10bin: loo_ece,
        val_uncalibrated_brier: raw_brier,
        val_loo_calibrated_brier: loo_brier,
        val_uncalibrated_nll: raw_nll,
        val_loo_calibrated_nll: loo_nll,
        tau_loop_z,
        tau_escalate_z,
    }
}

pub fn route_zero_cot_conflict_gate(
    z_conflict_fork: f64,
    z_conflict_missing: f64,
    tau_loop_z: f64,
    tau_escalate_z: f64,
) -> ZeroCotConflictGateRoute {
    if z_conflict_missing >= tau_escalate_z {
        ZeroCotConflictGateRoute::MicroLoopPlusZeroTokenConflictEscalation
    } else if z_conflict_fork >= tau_loop_z {
        ZeroCotConflictGateRoute::DampedOneTokenMicroLoop
    } else {
        ZeroCotConflictGateRoute::FastOnePass070L
    }
}

// =============================================================================
// 5. Strict Zero-CoT Decision Problem Schema & `J0 -> J5` Training / Eval Engine
// =============================================================================

/// Pure `(query, options[4], [extra_k8_distractors[4]], gold_idx)` decision problem with **ZERO CoT rationale strings**!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroCotDecisionProblem {
    pub id: String,
    pub category: String,
    pub query_text: String,
    pub span1_marker: Option<String>,
    pub span2_marker: Option<String>,
    pub options: [String; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_k8_distractors: Option<[String; 4]>,
    pub gold_idx: usize,
    pub is_unanswerable_conflict: bool,
}

impl ZeroCotDecisionProblem {
    pub fn candidates_k8(&self) -> Option<[String; 8]> {
        let ext = self.extra_k8_distractors.as_ref()?;
        Some([
            self.options[0].clone(),
            self.options[1].clone(),
            self.options[2].clone(),
            self.options[3].clone(),
            ext[0].clone(),
            ext[1].clone(),
            ext[2].clone(),
            ext[3].clone(),
        ])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeveneeredJevArmKind {
    /// `J2`: `0.70L` `1-Pass` + `Null(U_trap^T)` Option-Span Bilinear Head, Undamped Choice CE only.
    J2BilinearChoiceOnly,
    /// `J3`: `0.70L` `1-Pass` + `100% Zero-CoT` Multi-Hub Dense Option Contrast & `2-Pass -> 1-Pass` Self-Distill + Gram Damping.
    J3PlusZeroCotDenseOptionMultiHub,
    /// `J4`: `0.70L` + `1-Token Damped Mid-Core Micro-Loop` (`beta = 0.25`) + Zero-CoT Multi-Hub Supervision.
    J4PlusOneTokenDampedMicroLoop,
    /// `J5`: `0.70L` + `6`-Channel Span-Probe Coupling (`M_probe`) + Adaptive `0`-Token Conflict Gate + LOO-CV Platt.
    J5FullWbProbeJev,
    /// `J6a`: `100%` Frozen Trunk (`0` trunk LoRA params, `HoldoutKL == 0.0` identically!) + Dedicated `0.70L` Side-Exit `WB-JevLayer`.
    J6aDedicated070LJevLayerFrozenTrunk,
    /// `J6b`: Dedicated `0.70L` Side-Exit `WB-JevLayer` + Gentle Gram-Damped `[l_mid..=l_hub]` Pinpoint LoRA.
    J6bDedicated070LJevLayerPlusGramLora,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProbeJevTrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr_lora: f32,
    pub lr_head: f32,
    pub max_grad_norm: f32,
    pub tau_frobenius: f32,
    pub sub_rank: usize,
    pub microloop_beta: f32,
    pub seed: u64,
}

/// Prompt boundary mode distinguishing pure pretrained `Base (Zero-RL)` models from post-trained
/// `IT/RL` chat models under strict **`no CoT` (`0` CoT tokens)**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProbeJevPromptMode {
    /// Post-trained `IT/RL` model using forced immediate thought-close (`<think></think>`, `<channel|>`, `to=user<|message|>`).
    ChatForcedNoCot(ReflexBoundaryProtocol),
    /// Pure pretrained `Base (Zero-RL)` model using raw document-continuation format (`0` chat tags, `0` CoT tokens!).
    RawBaseNoCot,
}

impl ProbeJevPromptMode {
    pub fn is_pure_base_no_rl(self) -> bool {
        matches!(self, Self::RawBaseNoCot)
    }

    pub fn mode_name(self) -> &'static str {
        match self {
            Self::ChatForcedNoCot(p) => p.name(),
            Self::RawBaseNoCot => "raw_base_document_no_cot",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerplexityVsGeometryCheckpoint {
    pub step: usize,
    pub train_nll: f64,
    pub train_ppl: f64,
    pub val_nll: f64,
    pub val_ppl: f64,
    pub allocated_rank_r: usize,
    pub effective_stable_rank: f64,
    pub effective_singular_rank_r_eff: f64,
    pub lora_axis_survival_ratio: f64,
    pub dead_lora_axes_count: usize,
    pub normalized_singular_spectrum: Vec<f64>,
    pub delta_w_frobenius_norm: f64,
    pub top1_singular_energy_share: f64,
    pub row_norm_crest_factor: f64,
    pub step_direction_cosine_prev: f64,
    pub mean_direct_cosine_vs_base: f64,
    pub linear_cka_vs_base: f64,
    pub holdout_general_kl_at_step: f64,
    pub general_collateral_retention_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeJevArmTrainReceipt {
    pub arm_label: String,
    pub strict_no_cot_training: bool,
    pub adapted_layers: Vec<usize>,
    pub active_lora_projections: usize,
    pub lora_trainable_params: usize,
    pub head_trainable_params: usize,
    pub total_trainable_params: usize,
    pub total_adapter_and_head_bf16_bytes: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub step0_loss: f32,
    pub final_loss: f32,
    pub best_loss: f32,
    pub post_clamp_max_frobenius: f32,
    pub frobenius_clamps_applied: usize,
    pub train_vjp_sec: f64,
    pub ms_per_step: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub perplexity_vs_geometry_trajectory: Vec<PerplexityVsGeometryCheckpoint>,
}

/// Returns the 6-point mechanistic trajectory checkpoint schedule (`[0, 10, 20, 40, 60, 80]` when `total_steps == 80`).
pub fn checkpoint_schedule_for_steps(total_steps: usize) -> Vec<usize> {
    if total_steps == 80 {
        return vec![0, 10, 20, 40, 60, 80];
    }
    let mut set = BTreeSet::new();
    for raw in [0usize, 10, 20, 40, 60, 80] {
        set.insert(((raw * total_steps) + 40) / 80);
    }
    set.insert(total_steps);
    set.into_iter().collect()
}

fn jacobi_sym_eigen_rxr(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        return (a, v);
    }
    for _sweep in 0..48 {
        let mut max_off = 0.0f64;
        let mut p = 0usize;
        let mut q = 1usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let akp = a[k * n + p];
                let akq = a[k * n + q];
                a[k * n + p] = c * akp - s * akq;
                a[p * n + k] = a[k * n + p];
                a[k * n + q] = s * akp + c * akq;
                a[q * n + k] = a[k * n + q];
            }
            let vkp = v[k * n + p];
            let vkq = v[k * n + q];
            v[k * n + p] = c * vkp - s * vkq;
            v[k * n + q] = s * vkp + c * vkq;
        }
    }
    let mut eigs: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    // Sort eigenvalues descending with matching eigenvector columns
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| eigs[j].total_cmp(&eigs[i]));
    eigs = order.iter().map(|&i| a[i * n + i]).collect();
    let mut v_sorted = vec![0.0f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        for r in 0..n {
            v_sorted[r * n + new_c] = v[r * n + old_c];
        }
    }
    (eigs, v_sorted)
}

#[derive(Debug, Clone)]
pub struct LoraWeightGeometryTwist {
    pub allocated_rank_r: usize,
    pub effective_stable_rank: f64,
    pub effective_singular_rank_r_eff: f64,
    pub lora_axis_survival_ratio: f64,
    pub dead_lora_axes_count: usize,
    pub normalized_singular_spectrum: Vec<f64>,
    pub delta_w_frobenius_norm: f64,
    pub top1_singular_energy_share: f64,
    pub row_norm_crest_factor: f64,
    pub step_direction_cosine_prev: f64,
}

/// Computes exact `O(r^2 (d_in + d_out))` weight-space geometry & Intra-LoRA Axis Death metrics on
/// `Delta W_t = s * A_t B_t` without allocating `[d_in, d_out]` matrices (`0` extra RAM!).
pub fn compute_lora_weight_geometry_twist(
    theta_cur: &[f32],
    theta_prev_opt: Option<&[f32]>,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    sub_rank: usize,
    base_lora_scale: f32,
) -> LoraWeightGeometryTwist {
    let r_nom = sub_rank.max(1);
    let sc = base_lora_scale as f64;
    let sc2 = sc * sc;
    let mut tot_frob_sq = 0.0f64;
    let mut prev_frob_sq = 0.0f64;
    let mut cross_cur_prev = 0.0f64;
    let mut stable_rank_sum = 0.0f64;
    let mut r_eff_sum = 0.0f64;
    let mut top1_share_sum = 0.0f64;
    let mut crest_sum = 0.0f64;
    let mut dead_axes_sum = 0.0f64;
    let mut norm_spec_acc = vec![0.0f64; r_nom];
    let mut non_zero_projs = 0usize;

    for (t, &act) in all_targets.iter().zip(active_mask.iter()) {
        if !act {
            continue;
        }
        let ra = t.rank;
        let r = sub_rank.min(ra);
        if r == 0 {
            continue;
        }
        let d_in = t.in_features;
        let d_out = t.out_features;

        // `G_A = A^T A` (`[r, r]`) and `G_B = B B^T` (`[r, r]`)
        let mut g_a = vec![0.0f64; r * r];
        for row in 0..d_in {
            let base = t.a_offset + row * ra;
            for u in 0..r {
                let au = theta_cur[base + u] as f64;
                for v in u..r {
                    g_a[u * r + v] += au * (theta_cur[base + v] as f64);
                }
            }
        }
        for u in 0..r {
            for v in 0..u {
                g_a[u * r + v] = g_a[v * r + u];
            }
        }

        let mut g_b = vec![0.0f64; r * r];
        for u in 0..r {
            let bu = &theta_cur[t.b_offset + u * d_out..t.b_offset + (u + 1) * d_out];
            for v in u..r {
                let bv = &theta_cur[t.b_offset + v * d_out..t.b_offset + (v + 1) * d_out];
                let mut dot = 0.0f64;
                for j in 0..d_out {
                    dot += (bu[j] as f64) * (bv[j] as f64);
                }
                g_b[u * r + v] = dot;
                g_b[v * r + u] = dot;
            }
        }

        // Exact singular values via `M = sc^2 * G_A^{1/2} G_B G_A^{1/2}` (`[r, r]`)
        let (eig_a, u_a) = jacobi_sym_eigen_rxr(&g_a, r);
        let mut sqrt_ga = vec![0.0f64; r * r];
        for i in 0..r {
            for j in i..r {
                let mut s = 0.0f64;
                for k in 0..r {
                    let lam_sqrt = eig_a[k].max(0.0).sqrt();
                    s += u_a[i * r + k] * lam_sqrt * u_a[j * r + k];
                }
                sqrt_ga[i * r + j] = s;
                sqrt_ga[j * r + i] = s;
            }
        }
        let mut tmp = vec![0.0f64; r * r];
        for i in 0..r {
            for j in 0..r {
                let mut s = 0.0f64;
                for k in 0..r {
                    s += sqrt_ga[i * r + k] * g_b[k * r + j];
                }
                tmp[i * r + j] = s;
            }
        }
        let mut m_sym = vec![0.0f64; r * r];
        for i in 0..r {
            for j in i..r {
                let mut s = 0.0f64;
                for k in 0..r {
                    s += tmp[i * r + k] * sqrt_ga[k * r + j];
                }
                let val = sc2 * s;
                m_sym[i * r + j] = val;
                m_sym[j * r + i] = val;
            }
        }
        let (sig_sq_raw, _) = jacobi_sym_eigen_rxr(&m_sym, r);
        let sig_sq: Vec<f64> = sig_sq_raw.into_iter().map(|x| x.max(0.0)).collect();
        let sigs: Vec<f64> = sig_sq.iter().map(|&x| x.sqrt()).collect();
        let energy_p: f64 = sig_sq.iter().sum();
        let l1_p: f64 = sigs.iter().sum();
        tot_frob_sq += energy_p;

        if energy_p > 1e-20 && l1_p > 1e-12 {
            // Effective stable/participation rank `(\sum \sigma_k^2)^2 / \sum \sigma_k^4 in [1, r]`
            let sum_sig4: f64 = sig_sq.iter().map(|&s2| s2 * s2).sum();
            let stable_r = if sum_sig4 > 1e-40 {
                ((energy_p * energy_p) / sum_sig4).clamp(1.0, r as f64)
            } else {
                1.0
            };
            stable_rank_sum += stable_r;

            let mut ent = 0.0f64;
            for &sg in &sigs {
                let p = sg / l1_p;
                if p > 1e-15 {
                    ent -= p * p.ln();
                }
            }
            r_eff_sum += ent.exp();
            top1_share_sum += (sig_sq[0] / energy_p).clamp(0.0, 1.0);

            // Dead LoRA axes count: `# { k in 1..=r : \sigma_k^2 / \sum_j \sigma_j^2 < 0.01 }`
            let mut dead_p = 0usize;
            for &s2 in &sig_sq {
                if (s2 / energy_p) < 0.01 {
                    dead_p += 1;
                }
            }
            if r < r_nom {
                dead_p += r_nom - r;
            }
            dead_axes_sum += dead_p as f64;

            let s1 = sigs[0].max(1e-15);
            for k in 0..r.min(r_nom) {
                norm_spec_acc[k] += (sigs[k] / s1).clamp(0.0, 1.0);
            }

            // Output-neuron row-norm crest factor: `||row_j(s B^T A^T)||_2^2 = s^2 * b_{:,j}^T G_A b_{:,j}`
            let mut max_row_sq = 0.0f64;
            let mut sum_row_sq = 0.0f64;
            for j in 0..d_out {
                let mut qf = 0.0f64;
                for u in 0..r {
                    let bu = theta_cur[t.b_offset + u * d_out + j] as f64;
                    if bu == 0.0 {
                        continue;
                    }
                    let mut inner = 0.0f64;
                    for v in 0..r {
                        inner += g_a[u * r + v] * (theta_cur[t.b_offset + v * d_out + j] as f64);
                    }
                    qf += bu * inner;
                }
                let r_sq = (sc2 * qf).max(0.0);
                max_row_sq = max_row_sq.max(r_sq);
                sum_row_sq += r_sq;
            }
            let rms_row = (sum_row_sq / (d_out.max(1) as f64)).sqrt();
            let crest = if rms_row > 1e-12 {
                (max_row_sq.sqrt() / rms_row).max(1.0)
            } else {
                1.0
            };
            crest_sum += crest;
            non_zero_projs += 1;
        }

        // Cross Frobenius inner product with `theta_prev_opt` for `step_direction_cosine_prev`
        if let Some(th_prev) = theta_prev_opt {
            let mut m_a_10 = vec![0.0f64; r * r];
            let mut g_a_00 = vec![0.0f64; r * r];
            for row in 0..d_in {
                let base = t.a_offset + row * ra;
                for u in 0..r {
                    let a1u = theta_cur[base + u] as f64;
                    let a0u = th_prev[base + u] as f64;
                    for v in 0..r {
                        let a0v = th_prev[base + v] as f64;
                        m_a_10[u * r + v] += a1u * a0v;
                        g_a_00[u * r + v] += a0u * a0v;
                    }
                }
            }
            for u in 0..r {
                let b1u = &theta_cur[t.b_offset + u * d_out..t.b_offset + (u + 1) * d_out];
                let b0u = &th_prev[t.b_offset + u * d_out..t.b_offset + (u + 1) * d_out];
                for v in 0..r {
                    let b0v = &th_prev[t.b_offset + v * d_out..t.b_offset + (v + 1) * d_out];
                    let mut d10 = 0.0f64;
                    let mut d00 = 0.0f64;
                    for j in 0..d_out {
                        let b0vj = b0v[j] as f64;
                        d10 += (b1u[j] as f64) * b0vj;
                        d00 += (b0u[j] as f64) * b0vj;
                    }
                    cross_cur_prev += sc2 * m_a_10[u * r + v] * d10;
                    prev_frob_sq += sc2 * g_a_00[u * r + v] * d00;
                }
            }
        }
    }

    let step_cos = if prev_frob_sq > 1e-18 {
        let diff_sq = (tot_frob_sq + prev_frob_sq - 2.0 * cross_cur_prev).max(0.0);
        if diff_sq > 1e-18 {
            ((cross_cur_prev - prev_frob_sq) / (diff_sq.sqrt() * prev_frob_sq.sqrt()))
                .clamp(-1.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    if non_zero_projs == 0 {
        LoraWeightGeometryTwist {
            allocated_rank_r: r_nom,
            effective_stable_rank: 0.0,
            effective_singular_rank_r_eff: 0.0,
            lora_axis_survival_ratio: 0.0,
            dead_lora_axes_count: r_nom,
            normalized_singular_spectrum: vec![0.0; r_nom],
            delta_w_frobenius_norm: 0.0,
            top1_singular_energy_share: 0.0,
            row_norm_crest_factor: 1.0,
            step_direction_cosine_prev: 0.0,
        }
    } else {
        let denom = non_zero_projs as f64;
        let mean_stable = stable_rank_sum / denom;
        let norm_spec: Vec<f64> = norm_spec_acc.into_iter().map(|v| v / denom).collect();
        LoraWeightGeometryTwist {
            allocated_rank_r: r_nom,
            effective_stable_rank: mean_stable,
            effective_singular_rank_r_eff: r_eff_sum / denom,
            lora_axis_survival_ratio: (mean_stable / (r_nom as f64)).clamp(0.0, 1.0),
            dead_lora_axes_count: (dead_axes_sum / denom).round().clamp(0.0, r_nom as f64) as usize,
            normalized_singular_spectrum: norm_spec,
            delta_w_frobenius_norm: tot_frob_sq.max(0.0).sqrt(),
            top1_singular_energy_share: top1_share_sum / denom,
            row_norm_crest_factor: crest_sum / denom,
            step_direction_cosine_prev: step_cos,
        }
    }
}

/// Closed-form `O(r^2 (d_in + d_out))` **QR-Orthogonal Sensor Restoration + Gram-Spectral Isotropy Damping**:
/// 1. Re-orthonormalizes the `r` columns of `A: [d_in, r]` via two-pass DGKS MGS while absorbing the
///    upper-triangular `R` factor into `B <- R B` (`A_new B_new == A B` exact functional preservation!),
///    preventing AdamW bilinear collinear axis collapse so all `r` LoRA channels receive independent gradients.
/// 2. Softly equilibrates runaway top singular modes (`lambda_k > mean_lambda`) in the `r x r` Gram eigenbasis
///    of `B B^T` (`d_k = 1 / sqrt(1 + gamma_iso * max(0, lambda_k / mean_lambda - 1.0))`), keeping
///    secondary LoRA axes alive (`lora_axis_survival_ratio` high, `dead_lora_axes_count` low).
pub fn apply_gram_spectral_isotropy_damping_in_place(
    theta: &mut [f32],
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    sub_rank: usize,
    gamma_iso: f64,
) {
    for (t, &act) in all_targets.iter().zip(active_mask.iter()) {
        if !act {
            continue;
        }
        let ra = t.rank;
        let r = sub_rank.min(ra);
        if r <= 1 {
            continue;
        }
        let d_in = t.in_features;
        let d_out = t.out_features;
        let target_col_norm = ((r as f64) / (d_in.max(1) as f64)).sqrt().max(0.15);

        // Extract `r` columns of `A` (`[r][d_in]`) and `r` rows of `B` (`[r][d_out]`)
        let mut a_cols: Vec<Vec<f64>> = (0..r)
            .map(|c| {
                (0..d_in)
                    .map(|row| theta[t.a_offset + row * ra + c] as f64)
                    .collect()
            })
            .collect();
        let mut b_rows: Vec<Vec<f64>> = (0..r)
            .map(|c| {
                let s = t.b_offset + c * d_out;
                (0..d_out).map(|j| theta[s + j] as f64).collect()
            })
            .collect();

        // Two-pass MGS QR factorization `A = Q_scaled * R_scaled` -> `B_equiv = R_scaled * B`
        let mut q_unit: Vec<Vec<f64>> = Vec::with_capacity(r);
        let mut r_mat = vec![0.0f64; r * r];
        for c in 0..r {
            let mut v = a_cols[c].clone();
            for _pass in 0..2 {
                for p in 0..q_unit.len() {
                    let proj = dot_f64(&v, &q_unit[p]);
                    r_mat[p * r + c] += proj / target_col_norm;
                    for row in 0..d_in {
                        v[row] -= proj * q_unit[p][row];
                    }
                }
            }
            let nrm = normalize_f64(&mut v);
            if nrm > 1e-9 {
                r_mat[c * r + c] = nrm / target_col_norm;
                q_unit.push(v);
            } else {
                // Re-seed collapsed sensor column orthogonally (`R[c, c] == 0` so `Delta W` is unchanged!)
                let mut seed_v: Vec<f64> = (0..d_in)
                    .map(|row| if (row + c * 13) % r == 0 { 1.0 } else { -0.25 })
                    .collect();
                seed_v = project_onto_nullspace_dgks(&seed_v, &q_unit);
                let _ = normalize_f64(&mut seed_v);
                r_mat[c * r + c] = 0.0;
                q_unit.push(seed_v);
            }
        }

        let mut b_equiv = vec![vec![0.0f64; d_out]; r];
        for u in 0..r {
            for c in u..r {
                let ruc = r_mat[u * r + c];
                if ruc.abs() < 1e-18 {
                    continue;
                }
                let bc = &b_rows[c];
                let bu = &mut b_equiv[u];
                for j in 0..d_out {
                    bu[j] += ruc * bc[j];
                }
            }
        }

        // Soft spectral equilibration on `G_B = B_equiv B_equiv^T` (`[r, r]`)
        let mut g_b = vec![0.0f64; r * r];
        let mut tr_gb = 0.0f64;
        for u in 0..r {
            for v in u..r {
                let d = dot_f64(&b_equiv[u], &b_equiv[v]);
                g_b[u * r + v] = d;
                g_b[v * r + u] = d;
                if u == v {
                    tr_gb += d;
                }
            }
        }
        if gamma_iso > 0.0 && tr_gb > 1e-18 {
            let mean_lam = (tr_gb / (r as f64)).max(1e-18);
            let (lams, u_b) = jacobi_sym_eigen_rxr(&g_b, r);
            // `D = U_B diag(d_1..d_r) U_B^T`
            let gains: Vec<f64> = lams
                .iter()
                .map(|&lam| {
                    let ratio = (lam.max(0.0) / mean_lam) - 1.0;
                    if ratio > 0.0 {
                        1.0 / (1.0 + gamma_iso * ratio).sqrt()
                    } else {
                        1.0
                    }
                })
                .collect();
            let mut d_mat = vec![0.0f64; r * r];
            for i in 0..r {
                for j in i..r {
                    let mut s = 0.0f64;
                    for k in 0..r {
                        s += u_b[i * r + k] * gains[k] * u_b[j * r + k];
                    }
                    d_mat[i * r + j] = s;
                    d_mat[j * r + i] = s;
                }
            }
            let mut b_damped = vec![vec![0.0f64; d_out]; r];
            for i in 0..r {
                for k in 0..r {
                    let w = d_mat[i * r + k];
                    if w.abs() < 1e-18 {
                        continue;
                    }
                    let bk = &b_equiv[k];
                    let bi = &mut b_damped[i];
                    for j in 0..d_out {
                        bi[j] += w * bk[j];
                    }
                }
            }
            b_rows = b_damped;
        } else {
            b_rows = b_equiv;
        }

        // Write back `Q_scaled` into `A` and `b_rows` into `B`
        for c in 0..r {
            for row in 0..d_in {
                theta[t.a_offset + row * ra + c] = (q_unit[c][row] * target_col_norm) as f32;
            }
            let s = t.b_offset + c * d_out;
            for j in 0..d_out {
                theta[s + j] = b_rows[c][j] as f32;
            }
        }
        a_cols.clear();
    }
}

/// Computes `(mean_direct_cosine_vs_base, linear_cka_vs_base)` between `N` adapted validation
/// hidden states `H_t` (`[N, H]`) and frozen base states `H_0` (`[N, H]`):
/// - `mean_direct_cosine_vs_base` drops under any coordinate rotation OR shear.
/// - `linear_cka_vs_base` (`CKA(H_t, H_0)`) is **strictly invariant (`== 1.0`) under any orthogonal
///   rotation**, dropping `< 1.0` ONLY when relational inter-example geometry is anisotropically sheared/warped!
pub fn compute_hidden_manifold_twist_vs_base(
    h_cur_rows: &[Vec<f32>],
    h_base_rows: &[Vec<f32>],
) -> (f64, f64) {
    assert_eq!(h_cur_rows.len(), h_base_rows.len());
    let n = h_cur_rows.len();
    if n == 0 {
        return (1.0, 1.0);
    }
    let d = h_cur_rows[0].len();
    let mut cos_sum = 0.0f64;
    for (hc, hb) in h_cur_rows.iter().zip(h_base_rows.iter()) {
        assert_eq!(hc.len(), d);
        assert_eq!(hb.len(), d);
        let mut dot = 0.0f64;
        let mut nc = 0.0f64;
        let mut nb = 0.0f64;
        for j in 0..d {
            let vc = hc[j] as f64;
            let vb = hb[j] as f64;
            dot += vc * vb;
            nc += vc * vc;
            nb += vb * vb;
        }
        let denom = (nc.sqrt() * nb.sqrt()).max(1e-18);
        cos_sum += (dot / denom).clamp(-1.0, 1.0);
    }
    let mean_direct_cos = cos_sum / (n as f64);

    if n < 2 {
        return (mean_direct_cos, 1.0);
    }
    let inv_n = 1.0 / (n as f64);
    let mut mu_c = vec![0.0f64; d];
    let mut mu_b = vec![0.0f64; d];
    for i in 0..n {
        for j in 0..d {
            mu_c[j] += (h_cur_rows[i][j] as f64) * inv_n;
            mu_b[j] += (h_base_rows[i][j] as f64) * inv_n;
        }
    }
    let centered_c: Vec<Vec<f64>> = h_cur_rows
        .iter()
        .map(|row| {
            row.iter()
                .zip(mu_c.iter())
                .map(|(&x, &m)| (x as f64) - m)
                .collect()
        })
        .collect();
    let centered_b: Vec<Vec<f64>> = h_base_rows
        .iter()
        .map(|row| {
            row.iter()
                .zip(mu_b.iter())
                .map(|(&x, &m)| (x as f64) - m)
                .collect()
        })
        .collect();

    // Centered sample Gram matrices `K_t = tilde_H_t tilde_H_t^T` and `K_0 = tilde_H_0 tilde_H_0^T` (`[N, N]`)
    let mut hsic_cb = 0.0f64;
    let mut hsic_cc = 0.0f64;
    let mut hsic_bb = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let k_c = dot_f64(&centered_c[i], &centered_c[j]);
            let k_b = dot_f64(&centered_b[i], &centered_b[j]);
            hsic_cb += k_c * k_b;
            hsic_cc += k_c * k_c;
            hsic_bb += k_b * k_b;
        }
    }
    let denom_cka = (hsic_cc.sqrt() * hsic_bb.sqrt()).max(1e-30);
    let linear_cka = if hsic_cc <= 1e-28 && hsic_bb <= 1e-28 {
        1.0
    } else {
        (hsic_cb / denom_cka).clamp(0.0, 1.0)
    };
    (mean_direct_cos, linear_cka)
}

pub fn is_korean_dominant(text: &str) -> bool {
    text.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c))
}

/// Encodes a prompt string according to `ProbeJevPromptMode`:
/// - `ChatForcedNoCot`: special chat/BOS tokens are already inside `rendered` (`add_special_tokens = false`).
/// - `RawBaseNoCot`: encodes raw document text (`0` chat tags!) and prepends a single `bos_token_id` if the
///   tokenizer uses BOS, never appending trailing EOS tokens (`0` CoT tokens!).
pub fn encode_prompt_for_mode(
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    rendered: &str,
) -> Result<Vec<i32>> {
    let mut raw = tokenizer.encode(rendered, false)?;
    if mode.is_pure_base_no_rl()
        && let Some(bos) = tokenizer.bos_token_id()
        && raw.first().copied() != Some(bos)
    {
        raw.insert(0, bos);
    }
    Ok(raw.into_iter().map(|u| u as i32).collect())
}

const CHOICE_LETTERS_8: [&str; 8] = ["A", "B", "C", "D", "E", "F", "G", "H"];

/// **`Suite P — P1` (`MetaQuiz` Multiple-Choice `'A..D'` or `'A..H'` Prompt)** under strict `no CoT`.
pub fn render_p1_meta_quiz_letter_prompt_k(
    mode: ProbeJevPromptMode,
    query_text: &str,
    candidate_texts: &[&str],
) -> String {
    let k = candidate_texts.len().clamp(2, 8);
    let last_let = CHOICE_LETTERS_8[k - 1];
    let ko = is_korean_dominant(query_text);
    let mut opts_block = String::new();
    for (i, c_txt) in candidate_texts.iter().take(k).enumerate() {
        if i > 0 {
            opts_block.push('\n');
        }
        opts_block.push_str(CHOICE_LETTERS_8[i]);
        opts_block.push_str(". ");
        opts_block.push_str(c_txt.trim());
    }
    match mode {
        ProbeJevPromptMode::ChatForcedNoCot(proto) => {
            let body = if ko {
                format!(
                    "다음 질문과 보기 A~{last_let}를 읽고 부연 설명 없이 정답 알파벳 하나만 출력하시오.\n\n{}\n\n[보기]\n{opts_block}\n정답:",
                    query_text.trim()
                )
            } else {
                format!(
                    "Read the question and choices A-{last_let}, and output ONLY one single answer letter without explanation.\n\n{}\n\n[Choices]\n{opts_block}\nAnswer:",
                    query_text.trim()
                )
            };
            proto.render_forced_passthrough_prefix(&body)
        }
        ProbeJevPromptMode::RawBaseNoCot => {
            if ko {
                format!(
                    "문제: {}\n보기:\n{opts_block}\n정답:",
                    query_text.trim()
                )
            } else {
                format!(
                    "Question: {}\nChoices:\n{opts_block}\nAnswer:",
                    query_text.trim()
                )
            }
        }
    }
}

pub fn render_j0_j1_letter_choice_prompt_mode(
    mode: ProbeJevPromptMode,
    prob: &ZeroCotDecisionProblem,
    perm: [usize; 4],
) -> String {
    let cands = [
        prob.options[perm[0]].as_str(),
        prob.options[perm[1]].as_str(),
        prob.options[perm[2]].as_str(),
        prob.options[perm[3]].as_str(),
    ];
    render_p1_meta_quiz_letter_prompt_k(mode, &prob.query_text, &cands)
}

pub fn render_j0_j1_letter_choice_prompt(
    protocol: ReflexBoundaryProtocol,
    prob: &ZeroCotDecisionProblem,
    perm: [usize; 4],
) -> String {
    render_j0_j1_letter_choice_prompt_mode(ProbeJevPromptMode::ChatForcedNoCot(protocol), prob, perm)
}

/// **`Suite P — P2` (`NaturalJointSpan_NoMetaQuiz` Single-Pass Label-Free Joint Span Prompt)** (`K=4` or `K=8`):
/// Strips out `"Output only A/B/C/D"` meta-quiz instructions and all `'A..H'` letter labels, presenting
/// the causal domain stem followed by delimited candidate spans in 1 pass (`\n<<CAND>>\n` delimiter).
pub const P2_CAND_DELIMITER: &str = "\n[CandidateHypothesis]\n";

pub fn render_p2_natural_joint_span_prompt_k(
    mode: ProbeJevPromptMode,
    query_text: &str,
    candidate_texts: &[&str],
) -> String {
    let ko = is_korean_dominant(query_text);
    let mut body = if ko {
        format!("[인과 전제 및 사례]\n{}", query_text.trim())
    } else {
        format!("[Causal Premise and Case]\n{}", query_text.trim())
    };
    for c_txt in candidate_texts {
        body.push_str(P2_CAND_DELIMITER);
        body.push_str(c_txt.trim());
    }
    match mode {
        ProbeJevPromptMode::ChatForcedNoCot(proto) => proto.render_forced_passthrough_prefix(&body),
        ProbeJevPromptMode::RawBaseNoCot => body,
    }
}

/// **`Suite P — P3` (`PredictiveCausalStem_070L_DecoupledHypothesisProbe`, Default Backbone of `WB-ProbeJev` `J2..J6b`)**:
/// Reformulates the input into a **direct causal/deductive predictive stem** with **zero `A/B/C/D` labels,
/// zero meta-quiz instructions, and zero in-context distractors** (`0` CoT tokens!).
pub fn render_p3_predictive_causal_stem_mode(
    mode: ProbeJevPromptMode,
    query_text: &str,
) -> String {
    let ko = is_korean_dominant(query_text);
    let body = if ko {
        format!(
            "[전제 및 사례]\n{}\n→ 위 조건으로부터 도출되는 정확한 결론:",
            query_text.trim()
        )
    } else {
        format!(
            "[Premise and Case]\n{}\n-> Exact deduced resolution:",
            query_text.trim()
        )
    };
    match mode {
        ProbeJevPromptMode::ChatForcedNoCot(proto) => proto.render_forced_passthrough_prefix(&body),
        ProbeJevPromptMode::RawBaseNoCot => body,
    }
}

pub fn render_canonical_deveneered_query_prompt_mode(
    mode: ProbeJevPromptMode,
    query_text: &str,
) -> String {
    render_p3_predictive_causal_stem_mode(mode, query_text)
}

pub fn render_canonical_deveneered_query_prompt(
    protocol: ReflexBoundaryProtocol,
    query_text: &str,
) -> String {
    render_p3_predictive_causal_stem_mode(ProbeJevPromptMode::ChatForcedNoCot(protocol), query_text)
}

/// Renders an isolated candidate hypothesis span for `P3` / `J2..J6b` (`0` letter prefix, `0` cross-option visibility!).
pub fn render_p3_hypothesis_span_mode(
    mode: ProbeJevPromptMode,
    opt_text: &str,
) -> (String, String) {
    let ko = is_korean_dominant(opt_text);
    let header_raw = if ko {
        "[결론 가설]\n"
    } else {
        "[Deduced Resolution]\n"
    };
    match mode {
        ProbeJevPromptMode::ChatForcedNoCot(proto) => {
            let hdr = proto.render_forced_passthrough_prefix(header_raw);
            let full = proto.render_forced_passthrough_prefix(&format!("{header_raw}{}", opt_text.trim()));
            (hdr, full)
        }
        ProbeJevPromptMode::RawBaseNoCot => {
            (header_raw.to_string(), format!("{header_raw}{}", opt_text.trim()))
        }
    }
}

pub fn render_canonical_option_span_prompt(
    protocol: ReflexBoundaryProtocol,
    opt_text: &str,
) -> String {
    render_p3_hypothesis_span_mode(ProbeJevPromptMode::ChatForcedNoCot(protocol), opt_text).1
}

pub fn render_general_holdout_prompt_mode(mode: ProbeJevPromptMode, prompt: &str) -> String {
    match mode {
        ProbeJevPromptMode::ChatForcedNoCot(proto) => proto.render_forced_passthrough_prefix(prompt),
        ProbeJevPromptMode::RawBaseNoCot => prompt.trim().to_string(),
    }
}

/// Resolves primary + space-prefixed token IDs for `'A'..CHOICE_LETTERS_8[k-1]` (`k <= 8`).
pub fn resolve_choice_letter_token_pairs_k(
    tokenizer: &MlxcelTokenizer,
    _mode: ProbeJevPromptMode,
    k: usize,
) -> Result<Vec<(i32, Option<i32>)>> {
    let k_eff = k.clamp(2, 8);
    let mut out = Vec::with_capacity(k_eff);
    for &ch in CHOICE_LETTERS_8.iter().take(k_eff) {
        let ids_a = tokenizer.encode(ch, false)?;
        let primary = ids_a
            .first()
            .copied()
            .or_else(|| ids_a.last().copied())
            .unwrap_or(0) as i32;
        let sp = format!(" {ch}");
        let ids_sp = tokenizer.encode(&sp, false)?;
        let secondary = if ids_sp.len() == 1 {
            Some(ids_sp[0] as i32).filter(|&id| id != primary)
        } else {
            None
        };
        out.push((primary, secondary));
    }
    Ok(out)
}

pub fn resolve_choice_letter_token_pairs_mode(
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
) -> Result<[(i32, Option<i32>); 4]> {
    let v = resolve_choice_letter_token_pairs_k(tokenizer, mode, 4)?;
    Ok([v[0], v[1], v[2], v[3]])
}

pub fn resolve_choice_letter_token_pairs(
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
) -> Result<[(i32, Option<i32>); 4]> {
    resolve_choice_letter_token_pairs_mode(tokenizer, ProbeJevPromptMode::ChatForcedNoCot(protocol))
}

/// Evaluates `P1` / `J0` / `J1` (`1.00L + final_norm + softcap + lm_head`) on `K` candidates (`K=4` or `K=8`)
/// with **`0` CoT / `0` decoded output tokens**, returning `(raw_k_logits, elapsed_ms, prompt_tokens, letter_vocab_mass_pct)`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_lmhead_letter_choice_k_zero_cot(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    letter_pairs: &[(i32, Option<i32>)],
    scale_handle: &SharedLoraScale,
    lora_theta_opt: Option<&MlxArray>,
    split_layer_j1: usize,
    query_text: &str,
    candidate_texts: &[&str],
) -> Result<(Vec<f64>, f64, usize, f64)> {
    let k = candidate_texts.len().min(letter_pairs.len());
    let t0 = Instant::now();
    let prompt = render_p1_meta_quiz_letter_prompt_k(mode, query_text, &candidate_texts[..k]);
    let mut ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
    let n_toks = ids.len();
    let sup_pos = n_toks.saturating_sub(1);
    ids.push(letter_pairs[0].0);
    scale_handle.set(0.0);
    let traj = EncodedTrajectory {
        kind: "p1_j0_j1_eval_k",
        token_ids: ids,
        sup_input_positions: vec![sup_pos],
    };
    let cached = build_cached_example(model, &traj, split_layer_j1)?;

    scale_handle.set(if lora_theta_opt.is_some() { 1.0 } else { 0.0 });
    let _guard = lora_theta_opt.map(|arr| unsafe { TracedLoraThetaGuard::enter_inference(arr) });
    let logits_2d = forward_full_logits_1row(model, &cached);
    mlxcel_core::eval(&logits_2d);
    drop(_guard);
    scale_handle.set(0.0);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let row = mlxcel_core::utils::array_to_vec_f32(&logits_2d);
    let mut m_all = f64::NEG_INFINITY;
    for &v in &row {
        m_all = m_all.max(v as f64);
    }
    let mut z_all = 0.0f64;
    for &v in &row {
        z_all += ((v as f64) - m_all).exp();
    }
    let lse_all = m_all + z_all.max(1e-30).ln();

    let mut scores = Vec::with_capacity(k);
    let mut letter_prob_mass = 0.0f64;
    for &(p_id, s_opt) in letter_pairs.iter().take(k) {
        let lp = row.get(p_id.max(0) as usize).copied().unwrap_or(-30.0) as f64;
        let sc = if let Some(sid) = s_opt {
            let ls = row.get(sid.max(0) as usize).copied().unwrap_or(-30.0) as f64;
            let m = lp.max(ls);
            m + ((lp - m).exp() + (ls - m).exp()).ln()
        } else {
            lp
        };
        letter_prob_mass += (sc - lse_all).exp();
        scores.push(sc);
    }
    Ok((
        scores,
        elapsed_ms,
        n_toks,
        (letter_prob_mass * 100.0).clamp(0.0, 100.0),
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_lmhead_letter_choice_zero_cot(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    letter_pairs: &[(i32, Option<i32>); 4],
    scale_handle: &SharedLoraScale,
    lora_theta_opt: Option<&MlxArray>,
    split_layer_j1: usize,
    prob: &ZeroCotDecisionProblem,
    perm: [usize; 4],
) -> Result<([f64; 4], f64, usize, f64)> {
    let cands = [
        prob.options[perm[0]].as_str(),
        prob.options[perm[1]].as_str(),
        prob.options[perm[2]].as_str(),
        prob.options[perm[3]].as_str(),
    ];
    let (v, ms, n_toks, mass) = evaluate_lmhead_letter_choice_k_zero_cot(
        model,
        tokenizer,
        mode,
        letter_pairs.as_slice(),
        scale_handle,
        lora_theta_opt,
        split_layer_j1,
        &prob.query_text,
        &cands,
    )?;
    Ok(([v[0], v[1], v[2], v[3]], ms, n_toks, mass))
}

/// Pre-cached `16`-prompt 6-language general generation `HoldoutKL` anchor at `split_layer`
/// so exact `HoldoutKL(t)` (`KL(P_base || P_theta_t)`) is evaluated in `< 35 ms` at every checkpoint!
pub struct CachedHoldoutKlAnchor {
    pub split_layer: usize,
    pub(crate) items: Vec<CachedUniversalExample>,
    pub base_logprobs: Vec<Vec<f32>>,
}

pub fn build_cached_holdout_kl_anchor(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    holdout_token_seqs: &[Vec<i32>],
    split_layer: usize,
) -> Result<CachedHoldoutKlAnchor> {
    scale_handle.set(0.0);
    let mut items = Vec::with_capacity(holdout_token_seqs.len());
    let mut base_logprobs = Vec::with_capacity(holdout_token_seqs.len());
    for ids in holdout_token_seqs {
        let n = ids.len().max(1);
        let sup_pos = n.saturating_sub(1);
        let mut dummy = ids.clone();
        dummy.push(0);
        let traj = EncodedTrajectory {
            kind: "holdout_kl_anchor",
            token_ids: dummy,
            sup_input_positions: vec![sup_pos],
        };
        let cached = build_cached_example(model, &traj, split_layer)?;
        let lg = forward_full_logits_1row(model, &cached);
        let m = mlxcel_core::max_axis(&lg, -1, true);
        let lse = mlxcel_core::add(
            &m,
            &mlxcel_core::log(&mlxcel_core::sum_axis(
                &mlxcel_core::exp(&mlxcel_core::subtract(&lg, &m)),
                -1,
                true,
            )),
        );
        let lp = mlxcel_core::subtract(&lg, &lse);
        mlxcel_core::eval(&lp);
        base_logprobs.push(mlxcel_core::utils::array_to_vec_f32(&lp));
        items.push(cached);
    }
    mlxcel_core::memory::clear_cache();
    Ok(CachedHoldoutKlAnchor {
        split_layer,
        items,
        base_logprobs,
    })
}

pub fn evaluate_cached_holdout_kl_at_step(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    anchor: &CachedHoldoutKlAnchor,
    lora_theta_opt: Option<&MlxArray>,
) -> (f64, f64) {
    let Some(th) = lora_theta_opt else {
        return (0.0, 0.0);
    };
    scale_handle.set(1.0);
    let _ig = unsafe { TracedLoraThetaGuard::enter_inference(th) };
    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    for (ex, b_lp) in anchor.items.iter().zip(anchor.base_logprobs.iter()) {
        let lg = forward_full_logits_1row(model, ex);
        let m = mlxcel_core::max_axis(&lg, -1, true);
        let lse = mlxcel_core::add(
            &m,
            &mlxcel_core::log(&mlxcel_core::sum_axis(
                &mlxcel_core::exp(&mlxcel_core::subtract(&lg, &m)),
                -1,
                true,
            )),
        );
        let lp = mlxcel_core::subtract(&lg, &lse);
        mlxcel_core::eval(&lp);
        let a_lp = mlxcel_core::utils::array_to_vec_f32(&lp);
        let mut kl = 0.0f64;
        for (&lb, &la) in b_lp.iter().zip(a_lp.iter()) {
            let pb = (lb as f64).exp();
            if pb > 1e-30 {
                kl += pb * ((lb as f64) - (la as f64));
            }
        }
        let kl_c = kl.max(0.0);
        sum_kl += kl_c;
        max_kl = max_kl.max(kl_c);
    }
    drop(_ig);
    scale_handle.set(0.0);
    (sum_kl / (anchor.items.len().max(1) as f64), max_kl)
}

fn forward_full_logits_1row(
    model: &LoadedModel,
    item: &CachedUniversalExample,
) -> UniquePtr<MlxArray> {
    match (model, &item.snapshot) {
        (
            LoadedModel::Qwen3(q3),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => {
            let normed = q3.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = mlxcel_core::astype(&q3.logits_from_normed(&g), dtype::FLOAT32);
            let v = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, v])
        }
        (
            LoadedModel::MuseGlimmer(mg),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => {
            let inner = mg.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = mlxcel_core::astype(&inner.logits_from_normed(&g), dtype::FLOAT32);
            let v = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, v])
        }
        (
            LoadedModel::MuseGlimmerVLM(vlm),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => {
            let inner = vlm.text.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = mlxcel_core::astype(&inner.logits_from_normed(&g), dtype::FLOAT32);
            let v = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, v])
        }
        (
            LoadedModel::Qwen4ExpVLM(vlm),
            UniversalPrefixSnapshot::Qwen4Streams {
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
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = mlxcel_core::astype(&vlm.text_model.logits(&g), dtype::FLOAT32);
            let v = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, v])
        }
        (_, UniversalPrefixSnapshot::Gemma4Trunk(trunk)) => {
            let (tm, softcap) = extract_gemma4_text_model(model).expect("gemma4");
            let pre = tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
            let s = mlxcel_core::array_shape(&pre);
            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
            let g = mlxcel_core::take(&flat, &item.sup_pos_arr, 0);
            let lg = mlxcel_core::astype(
                &tm.differentiable_norm_and_lm_head(&g, softcap),
                dtype::FLOAT32,
            );
            let v = mlxcel_core::array_shape(&lg)[1];
            mlxcel_core::reshape(&lg, &[item.n_sup, v])
        }
        _ => panic!("Unsupported model variant in forward_full_logits_1row"),
    }
}

fn forward_deveneered_band_dispatch(
    model: &LoadedModel,
    snapshot: &UniversalPrefixSnapshot,
    mid_layer: usize,
    hub_layer: usize,
    microloop_beta: Option<f32>,
) -> (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    Option<UniquePtr<MlxArray>>,
) {
    match (model, snapshot) {
        (
            LoadedModel::Qwen3(q3),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => q3.forward_deveneered_hub_and_microloop(
            h_prefix,
            *split_layer,
            mid_layer,
            hub_layer,
            microloop_beta,
        ),
        (
            LoadedModel::MuseGlimmer(mg),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => mg.inner_text_model().forward_deveneered_hub_and_microloop(
            h_prefix,
            *split_layer,
            mid_layer,
            hub_layer,
            microloop_beta,
        ),
        (
            LoadedModel::MuseGlimmerVLM(vlm),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => vlm
            .text
            .inner_text_model()
            .forward_deveneered_hub_and_microloop(
                h_prefix,
                *split_layer,
                mid_layer,
                hub_layer,
                microloop_beta,
            ),
        (
            LoadedModel::Qwen4ExpVLM(vlm),
            UniversalPrefixSnapshot::Qwen4Streams {
                split_layer,
                streams,
                host_tokens,
            },
        ) => vlm.text_model.forward_deveneered_hub_and_microloop(
            streams,
            host_tokens.as_deref(),
            *split_layer,
            mid_layer,
            hub_layer,
            microloop_beta,
        ),
        (_, UniversalPrefixSnapshot::Gemma4Trunk(trunk)) => {
            let (tm, _) = extract_gemma4_text_model(model).expect("gemma4");
            tm.forward_deveneered_hub_and_microloop(trunk, mid_layer, hub_layer, microloop_beta)
        }
        _ => panic!("Unsupported model/snapshot in forward_deveneered_band_dispatch"),
    }
}

fn deterministic_shuffle(n: usize, seed: u64) -> Vec<usize> {
    let mut out: Vec<usize> = (0..n).collect();
    let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..n).rev() {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        out.swap(i, j);
    }
    out
}

fn build_active_lora_param_indices(
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    sub_rank: usize,
) -> (Vec<usize>, Vec<usize>, usize) {
    let mut indices = Vec::new();
    let mut layers = BTreeSet::new();
    let mut projs = 0usize;
    for (t, &act) in all_targets.iter().zip(active_mask.iter()) {
        if !act {
            continue;
        }
        let ra = t.rank;
        let r_eff = sub_rank.min(ra);
        if r_eff == 0 {
            continue;
        }
        projs += 1;
        if let Some((l, _)) = parse_layer_and_module_kind(&t.prefix) {
            layers.insert(l);
        }
        for row in 0..t.in_features {
            for c in 0..r_eff {
                indices.push(t.a_offset + row * ra + c);
            }
        }
        for c in 0..r_eff {
            let b0 = t.b_offset + c * t.out_features;
            for j in 0..t.out_features {
                indices.push(b0 + j);
            }
        }
    }
    (indices, layers.into_iter().collect(), projs)
}

pub fn init_lora_theta_zero_b(
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    total_theta_len: usize,
    sub_rank: usize,
    seed: u64,
) -> Vec<f32> {
    let mut theta = vec![0.0f32; total_theta_len];
    let mut st = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut next_gauss = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u1 = (((st >> 11) as f64) / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12);
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u2 = ((st >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    for (t, &act) in all_targets.iter().zip(active_mask.iter()) {
        if !act {
            continue;
        }
        let ra = t.rank;
        let r_eff = sub_rank.min(ra);
        let std_a = 1.0f32 / (t.in_features.max(1) as f32).sqrt();
        for row in 0..t.in_features {
            for c in 0..r_eff {
                theta[t.a_offset + row * ra + c] = next_gauss() * std_a;
            }
        }
        // `B == 0.0` at Step 0 (`Delta W == 0` exact identity start!)
    }
    theta
}

fn clamp_active_lora_frobenius_in_place(
    theta: &mut [f32],
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    base_scale: f32,
    tau_f: f32,
) -> (f32, bool) {
    let mut max_post = 0.0f32;
    let mut any_clamped = false;
    for (t, &act) in all_targets.iter().zip(active_mask.iter()) {
        if !act {
            continue;
        }
        let a_len = t.in_features * t.rank;
        let b_len = t.rank * t.out_features;
        let (a_part, rest) = theta[t.a_offset..].split_at_mut(a_len);
        let b_rel = t.b_offset - (t.a_offset + a_len);
        let b_part = &mut rest[b_rel..b_rel + b_len];
        let (_, post, cl) = clamp_lora_frobenius_gram_trace(
            a_part,
            b_part,
            t.in_features,
            t.rank,
            t.out_features,
            base_scale,
            tau_f,
        );
        max_post = max_post.max(post);
        if cl {
            any_clamped = true;
        }
    }
    (max_post, any_clamped)
}

fn forward_normed_sup_hidden_1xh(
    model: &LoadedModel,
    item: &CachedUniversalExample,
) -> UniquePtr<MlxArray> {
    match (model, &item.snapshot) {
        (
            LoadedModel::Qwen3(q3),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => {
            let normed = q3.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32)
        }
        (
            LoadedModel::MuseGlimmer(mg),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => {
            let inner = mg.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32)
        }
        (
            LoadedModel::MuseGlimmerVLM(vlm),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => {
            let inner = vlm.text.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32)
        }
        (
            LoadedModel::Qwen4ExpVLM(vlm),
            UniversalPrefixSnapshot::Qwen4Streams {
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
            mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32)
        }
        (_, UniversalPrefixSnapshot::Gemma4Trunk(trunk)) => {
            let (tm, _) = extract_gemma4_text_model(model).expect("gemma4");
            let pre = tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
            let s = mlxcel_core::array_shape(&pre);
            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
            mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32)
        }
        _ => panic!("Unsupported model variant in forward_normed_sup_hidden_1xh"),
    }
}

/// Trains **`J1_Naive_LmHead_Jev_LoRA`** (Standard **Undamped** `[0.75L..L)` LoRA feeding `1.00L + lm_head`
/// `'A/B/C/D'` choice tokens with `Exact-log Z_rest` cross-entropy, `80` VJP steps, `0` CoT tokens!)
/// and records `perplexity_vs_geometry_trajectory` across `step in [0, 10, 20, 40, 60, 80]` (`0` test leakage!).
#[allow(clippy::too_many_arguments)]
pub fn train_j1_naive_lmhead_jev_lora(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    letter_pairs: &[(i32, Option<i32>); 4],
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    j1_mask: &[bool],
    total_theta_len: usize,
    base_lora_scale: f32,
    train_problems: &[ZeroCotDecisionProblem],
    val_problems: &[ZeroCotDecisionProblem],
    holdout_anchor_opt: Option<&CachedHoldoutKlAnchor>,
    cfg: &ProbeJevTrainConfig,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, ProbeJevArmTrainReceipt)> {
    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;
    let (param_indices, adapted_layers, active_projs) =
        build_active_lora_param_indices(all_targets, j1_mask, cfg.sub_rank);
    if param_indices.is_empty() || adapted_layers.is_empty() {
        bail!("train_j1_naive_lmhead_jev_lora received 0 active projections");
    }
    let split_j1 = adapted_layers[0];

    mlxcel_core::memory::clear_cache();
    scale_handle.set(0.0);

    struct CachedJ1Item {
        base: CachedUniversalExample,
        tgt_sub_col_2d: UniquePtr<MlxArray>,
        log_z_rest_2d: UniquePtr<MlxArray>,
    }

    let mut vset = BTreeSet::new();
    for &(pid, sopt) in letter_pairs {
        vset.insert(pid.max(0));
        if let Some(sid) = sopt {
            vset.insert(sid.max(0));
        }
    }
    for low_id in 0..128i32 {
        vset.insert(low_id);
    }

    let mut raw_bases = Vec::with_capacity(train_problems.len());
    let mut raw_tgt_ids = Vec::with_capacity(train_problems.len());
    let mut raw_val_bases = Vec::with_capacity(val_problems.len());
    let mut raw_val_tgt_ids = Vec::with_capacity(val_problems.len());
    let mut vocab_full = 0usize;

    let _ag_prep = AutogradGuard::enter();
    for (pi, prob) in train_problems.iter().enumerate() {
        let r = pi % 4;
        let perm = [r, (r + 1) % 4, (r + 2) % 4, (r + 3) % 4];
        let gold_slot = perm.iter().position(|&orig| orig == prob.gold_idx).unwrap_or(0);
        let gold_tok = letter_pairs[gold_slot].0;
        let prompt = render_j0_j1_letter_choice_prompt_mode(mode, prob, perm);
        let mut ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
        let sup_pos = ids.len().saturating_sub(1);
        ids.push(gold_tok);
        for &tid in &ids {
            if tid >= 0 {
                vset.insert(tid);
            }
        }
        let traj = EncodedTrajectory {
            kind: "j1_train",
            token_ids: ids,
            sup_input_positions: vec![sup_pos],
        };
        let base = build_cached_example(model, &traj, split_j1)?;
        let z0 = forward_full_logits_1row(model, &base);
        mlxcel_core::eval(&z0);
        let row = mlxcel_core::utils::array_to_vec_f32(&z0);
        vocab_full = row.len();
        let mut top8: Vec<(f32, i32)> = row
            .iter()
            .enumerate()
            .map(|(vi, &lv)| (lv, vi as i32))
            .collect();
        top8.select_nth_unstable_by(12.min(vocab_full.saturating_sub(1)), |a, b| b.0.total_cmp(&a.0));
        for &(_, tid) in top8.iter().take(12) {
            vset.insert(tid);
        }
        raw_bases.push((base, row));
        raw_tgt_ids.push(gold_tok);
    }
    for (vi_idx, vprob) in val_problems.iter().enumerate() {
        let r = vi_idx % 4;
        let perm = [r, (r + 1) % 4, (r + 2) % 4, (r + 3) % 4];
        let gold_slot = perm.iter().position(|&orig| orig == vprob.gold_idx).unwrap_or(0);
        let gold_tok = letter_pairs[gold_slot].0;
        let prompt = render_j0_j1_letter_choice_prompt_mode(mode, vprob, perm);
        let mut ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
        let sup_pos = ids.len().saturating_sub(1);
        ids.push(gold_tok);
        for &tid in &ids {
            if tid >= 0 {
                vset.insert(tid);
            }
        }
        let traj = EncodedTrajectory {
            kind: "j1_val",
            token_ids: ids,
            sup_input_positions: vec![sup_pos],
        };
        let base = build_cached_example(model, &traj, split_j1)?;
        let z0 = forward_full_logits_1row(model, &base);
        mlxcel_core::eval(&z0);
        let row = mlxcel_core::utils::array_to_vec_f32(&z0);
        let mut top8: Vec<(f32, i32)> = row
            .iter()
            .enumerate()
            .map(|(vi, &lv)| (lv, vi as i32))
            .collect();
        top8.select_nth_unstable_by(12.min(vocab_full.saturating_sub(1)), |a, b| b.0.total_cmp(&a.0));
        for &(_, tid) in top8.iter().take(12) {
            vset.insert(tid);
        }
        raw_val_bases.push((base, row));
        raw_val_tgt_ids.push(gold_tok);
    }
    drop(_ag_prep);

    let sub_ids: Vec<i32> = vset
        .into_iter()
        .filter(|&id| id >= 0 && (id as usize) < vocab_full)
        .collect();
    let raw_to_sub: HashMap<i32, i32> = sub_ids
        .iter()
        .enumerate()
        .map(|(si, &rid)| (rid, si as i32))
        .collect();
    let mut in_sub = vec![false; vocab_full];
    for &id in &sub_ids {
        in_sub[id as usize] = true;
    }
    let w_sub_t = extract_model_subvocab_weight_t(model, h, &sub_ids)?;

    let pack_cached_j1 = |bases: Vec<(CachedUniversalExample, Vec<f32>)>,
                          tgts: Vec<i32>|
     -> Vec<CachedJ1Item> {
        let mut vec_out = Vec::with_capacity(bases.len());
        for ((base, row), gold_tok) in bases.into_iter().zip(tgts.into_iter()) {
            let mut m_rest = f64::NEG_INFINITY;
            for (vi, &flag) in in_sub.iter().enumerate() {
                if !flag {
                    m_rest = m_rest.max(row[vi] as f64);
                }
            }
            let mut s_rest = 0.0f64;
            for (vi, &flag) in in_sub.iter().enumerate() {
                if !flag {
                    s_rest += ((row[vi] as f64) - m_rest).exp();
                }
            }
            let lzr = (m_rest + s_rest.max(1e-30).ln()) as f32;
            let sub_col = *raw_to_sub.get(&gold_tok).unwrap_or(&0);
            let tgt_sub_col_2d = mlxcel_core::from_slice_i32(&[sub_col], &[1, 1]);
            let log_z_rest_2d = mlxcel_core::from_slice_f32(&[lzr], &[1, 1]);
            mlxcel_core::eval(&tgt_sub_col_2d);
            mlxcel_core::eval(&log_z_rest_2d);
            vec_out.push(CachedJ1Item {
                base,
                tgt_sub_col_2d,
                log_z_rest_2d,
            });
        }
        vec_out
    };
    let items = pack_cached_j1(raw_bases, raw_tgt_ids);
    let val_items = pack_cached_j1(raw_val_bases, raw_val_tgt_ids);

    let mut theta = init_lora_theta_zero_b(all_targets, j1_mask, total_theta_len, cfg.sub_rank, cfg.seed);
    let mut best_theta = theta.clone();
    let param_i32: Vec<i32> = param_indices.iter().map(|&i| i as i32).collect();
    let param_idx_arr = mlxcel_core::from_slice_i32(&param_i32, &[param_i32.len() as i32]);
    mlxcel_core::eval(&param_idx_arr);

    let ckpt_steps: BTreeSet<usize> = checkpoint_schedule_for_steps(cfg.steps).into_iter().collect();
    let train_probe_stride = (items.len() / 16).max(1);
    let train_probe_indices: Vec<usize> = (0..items.len()).step_by(train_probe_stride).take(16).collect();
    let mut base_val_h_rows: Vec<Vec<f32>> = Vec::with_capacity(val_items.len());
    let mut prev_ckpt_theta: Option<Vec<f32>> = None;
    let mut trajectory: Vec<PerplexityVsGeometryCheckpoint> = Vec::with_capacity(ckpt_steps.len());

    let mut record_j1_ckpt = |cur_step: usize, cur_theta: &[f32]| {
        let th_arr = mlxcel_core::from_slice_f32(cur_theta, &[total_theta_len as i32]);
        mlxcel_core::eval(&th_arr);
        scale_handle.set(if cur_step == 0 { 0.0 } else { 1.0 });
        let _ig = (cur_step > 0).then(|| unsafe { TracedLoraThetaGuard::enter_inference(&th_arr) });

        let mut tr_nll_sum = 0.0f64;
        for &ti in &train_probe_indices {
            let ex = &items[ti];
            let z_sub = forward_suffix_subvocab_logits_2d(model, &ex.base, &w_sub_t);
            let l_arr = hybrid_subvocab_cross_entropy_from_arrays(
                &z_sub,
                &ex.tgt_sub_col_2d,
                Some(&ex.log_z_rest_2d),
                1,
            );
            mlxcel_core::eval(&l_arr);
            tr_nll_sum += (mlxcel_core::item_f32(&l_arr) as f64).max(0.0);
        }
        let tr_nll = tr_nll_sum / (train_probe_indices.len().max(1) as f64);

        let mut val_nll_sum = 0.0f64;
        let mut cur_val_h = Vec::with_capacity(val_items.len());
        for vex in &val_items {
            let z_sub = forward_suffix_subvocab_logits_2d(model, &vex.base, &w_sub_t);
            let l_arr = hybrid_subvocab_cross_entropy_from_arrays(
                &z_sub,
                &vex.tgt_sub_col_2d,
                Some(&vex.log_z_rest_2d),
                1,
            );
            let h_1xh = forward_normed_sup_hidden_1xh(model, &vex.base);
            mlxcel_core::eval(&l_arr);
            mlxcel_core::eval(&h_1xh);
            val_nll_sum += (mlxcel_core::item_f32(&l_arr) as f64).max(0.0);
            cur_val_h.push(mlxcel_core::utils::array_to_vec_f32(&h_1xh));
        }
        drop(_ig);
        scale_handle.set(0.0);

        let v_nll = val_nll_sum / (val_items.len().max(1) as f64);
        if base_val_h_rows.is_empty() {
            base_val_h_rows = cur_val_h.clone();
        }
        let (direct_cos, cka) = compute_hidden_manifold_twist_vs_base(&cur_val_h, &base_val_h_rows);
        let w_geom = compute_lora_weight_geometry_twist(
            cur_theta,
            prev_ckpt_theta.as_deref(),
            all_targets,
            j1_mask,
            cfg.sub_rank,
            base_lora_scale,
        );
        let (holdout_kl_t, _) = match holdout_anchor_opt {
            Some(anc) if cur_step > 0 => {
                evaluate_cached_holdout_kl_at_step(model, scale_handle, anc, Some(&th_arr))
            }
            _ => (0.0, 0.0),
        };
        if cur_step > 0 {
            prev_ckpt_theta = Some(cur_theta.to_vec());
        }
        trajectory.push(PerplexityVsGeometryCheckpoint {
            step: cur_step,
            train_nll: tr_nll,
            train_ppl: tr_nll.min(20.0).exp(),
            val_nll: v_nll,
            val_ppl: v_nll.min(20.0).exp(),
            allocated_rank_r: w_geom.allocated_rank_r,
            effective_stable_rank: w_geom.effective_stable_rank,
            effective_singular_rank_r_eff: w_geom.effective_singular_rank_r_eff,
            lora_axis_survival_ratio: w_geom.lora_axis_survival_ratio,
            dead_lora_axes_count: w_geom.dead_lora_axes_count,
            normalized_singular_spectrum: w_geom.normalized_singular_spectrum,
            delta_w_frobenius_norm: w_geom.delta_w_frobenius_norm,
            top1_singular_energy_share: w_geom.top1_singular_energy_share,
            row_norm_crest_factor: w_geom.row_norm_crest_factor,
            step_direction_cosine_prev: w_geom.step_direction_cosine_prev,
            mean_direct_cosine_vs_base: direct_cos,
            linear_cka_vs_base: cka,
            holdout_general_kl_at_step: holdout_kl_t,
            general_collateral_retention_score: 100.0 * (-holdout_kl_t).exp(),
        });
    };

    if ckpt_steps.contains(&0) {
        record_j1_ckpt(0, &theta);
    }

    let n_pool = items.len();
    let b_eff = cfg.batch_size.clamp(1, n_pool);
    let active_gib = mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let sequential_micro_vjp = active_gib >= 42.0;

    let mut m_adam = vec![0.0f32; param_indices.len()];
    let mut v_adam = vec![0.0f32; param_indices.len()];
    let mut grad_acc = vec![0.0f32; param_indices.len()];
    let mut step0_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut max_frob = 0.0f32;
    let frob_clamps = 0usize;
    let mut valid_steps = 0i32;
    let warmup = (cfg.steps / 10).clamp(1, 8);
    let mut cur_epoch = usize::MAX;
    let mut order: Vec<usize> = (0..n_pool).collect();

    let t_vjp = Instant::now();
    for step in 1..=cfg.steps {
        let cursor = (step - 1) * b_eff;
        let ep = cursor / n_pool;
        if ep != cur_epoch {
            cur_epoch = ep;
            order = deterministic_shuffle(n_pool, cfg.seed.wrapping_add(ep as u64));
        }
        grad_acc.fill(0.0);
        let mut batch_loss = 0.0f32;
        let mut any_nan = false;
        let inv_b = 1.0f32 / (b_eff as f32);

        scale_handle.set(1.0);
        let primal = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
        mlxcel_core::eval(&primal);

        if sequential_micro_vjp || b_eff == 1 {
            for off in 0..b_eff {
                let ex = &items[order[(cursor + off) % n_pool]];
                let _ag = AutogradGuard::enter();
                let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
                    let _tg = unsafe { TracedLoraThetaGuard::enter(traced) };
                    let z_sub = forward_suffix_subvocab_logits_2d(model, &ex.base, &w_sub_t);
                    ensure_scalar_0d_mlx(&hybrid_subvocab_cross_entropy_from_arrays(
                        &z_sub,
                        &ex.tgt_sub_col_2d,
                        Some(&ex.log_z_rest_2d),
                        1,
                    ))
                })
                .map_err(|e| anyhow::anyhow!("J1 VJP failed at step {step}: {e}"))?;
                drop(_ag);
                let act_g = mlxcel_core::take(&grad_arr, &param_idx_arr, 0);
                mlxcel_core::eval(&loss_arr);
                mlxcel_core::eval(&act_g);
                drop(grad_arr);
                let lv = mlxcel_core::item_f32(&loss_arr);
                if !lv.is_finite() {
                    any_nan = true;
                    break;
                }
                batch_loss += lv * inv_b;
                let gv = mlxcel_core::utils::array_to_vec_f32(&act_g);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] += g * inv_b;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
                if any_nan {
                    break;
                }
            }
        } else {
            let mut batch_ids = Vec::with_capacity(b_eff);
            for off in 0..b_eff {
                batch_ids.push(order[(cursor + off) % n_pool]);
            }
            let _ag = AutogradGuard::enter();
            let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
                let _tg = unsafe { TracedLoraThetaGuard::enter(traced) };
                let mut sum_l: Option<UniquePtr<MlxArray>> = None;
                for &ei in &batch_ids {
                    let ex = &items[ei];
                    let z_sub = forward_suffix_subvocab_logits_2d(model, &ex.base, &w_sub_t);
                    let li = hybrid_subvocab_cross_entropy_from_arrays(
                        &z_sub,
                        &ex.tgt_sub_col_2d,
                        Some(&ex.log_z_rest_2d),
                        1,
                    );
                    sum_l = Some(match sum_l {
                        None => li,
                        Some(acc) => mlxcel_core::add(&acc, &li),
                    });
                }
                ensure_scalar_0d_mlx(&mlxcel_core::multiply_scalar(&sum_l.unwrap(), inv_b))
            })
            .map_err(|e| anyhow::anyhow!("J1 batched VJP failed at step {step}: {e}"))?;
            drop(_ag);
            let act_g = mlxcel_core::take(&grad_arr, &param_idx_arr, 0);
            mlxcel_core::eval(&loss_arr);
            mlxcel_core::eval(&act_g);
            drop(grad_arr);
            let lv = mlxcel_core::item_f32(&loss_arr);
            if lv.is_finite() {
                batch_loss = lv;
                let gv = mlxcel_core::utils::array_to_vec_f32(&act_g);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] = g;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
            } else {
                any_nan = true;
            }
        }

        if any_nan {
            theta.copy_from_slice(&best_theta);
            continue;
        }
        if step == 1 {
            step0_loss = batch_loss;
        }
        final_loss = batch_loss;
        if batch_loss < best_loss {
            best_loss = batch_loss;
            best_theta.copy_from_slice(&theta);
        }

        let g_norm = grad_acc.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt() as f32;
        let clip = if g_norm > cfg.max_grad_norm {
            cfg.max_grad_norm / (g_norm + 1e-8)
        } else {
            1.0
        };
        valid_steps += 1;
        let lr_mult = if step <= warmup {
            (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((cfg.steps - warmup).max(1) as f32);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let lr_t = (cfg.lr_lora * 1.45) * lr_mult;
        let bc1 = 1.0 - 0.9f32.powi(valid_steps);
        let bc2 = 1.0 - 0.999f32.powi(valid_steps);

        for (k, &p_idx) in param_indices.iter().enumerate() {
            let g = grad_acc[k] * clip;
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g;
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * g * g;
            let mh = m_adam[k] / bc1;
            let vh = v_adam[k] / bc2;
            // Standard undamped naive `lm_head` LoRA (`0` Frobenius clamp, `0` Gram-spectral damping):
            // exposes natural Intra-LoRA Axis Death & general-backbone `HoldoutKL` drift!
            theta[p_idx] -= lr_t * mh / (vh.sqrt() + 1e-8);
        }
        let g_frob = compute_lora_weight_geometry_twist(
            &theta,
            None,
            all_targets,
            j1_mask,
            cfg.sub_rank,
            base_lora_scale,
        )
        .delta_w_frobenius_norm as f32;
        max_frob = max_frob.max(g_frob);
        let _ = frob_clamps;
        if ckpt_steps.contains(&step) {
            record_j1_ckpt(step, &theta);
        }
        if step % 16 == 0 {
            mlxcel_core::memory::clear_cache();
        }
    }
    scale_handle.set(0.0);
    drop(items);
    drop(val_items);
    drop(w_sub_t);
    mlxcel_core::memory::clear_cache();

    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();
    let theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
    mlxcel_core::eval(&theta_arr);
    let receipt = ProbeJevArmTrainReceipt {
        arm_label: "J1_Naive_LmHead_Jev_LoRA".to_string(),
        strict_no_cot_training: true,
        adapted_layers,
        active_lora_projections: active_projs,
        lora_trainable_params: param_indices.len(),
        head_trainable_params: 0,
        total_trainable_params: param_indices.len(),
        total_adapter_and_head_bf16_bytes: param_indices.len() * 2,
        steps: cfg.steps,
        batch_size: b_eff,
        step0_loss,
        final_loss,
        best_loss: best_loss.min(step0_loss),
        post_clamp_max_frobenius: max_frob,
        frobenius_clamps_applied: frob_clamps,
        train_vjp_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (cfg.steps.max(1) as f64),
        perplexity_vs_geometry_trajectory: trajectory,
    };
    Ok((theta, theta_arr, receipt))
}

// =============================================================================
// 6. Shared DeVeneered `0.70L` Cached Dataset & `J2..J6b` + `Suite P` Zero-CoT Engine
// =============================================================================

pub struct DeveneeredTrainedCartridge {
    pub arm_kind: DeveneeredJevArmKind,
    pub hidden_size: usize,
    pub split_layer_hub: usize,
    pub mid_layer: usize,
    pub hub_layer: usize,
    pub microloop_beta: f32,
    pub is_frozen_trunk: bool,
    pub lora_theta: Vec<f32>,
    pub lora_theta_mlx: UniquePtr<MlxArray>,
    pub w_q: Vec<f32>, // `[32 * H]` (used in `J2..J5`)
    pub w_c: Vec<f32>, // `[32 * H]` (used in `J2..J5`)
    pub alpha_cos: f32,
    pub m_probe: Option<Vec<f32>>, // `[32 * 6]` (Some in `J5`)
    pub wb_jev_layer_params: Option<Vec<f32>>, // Some in `J6a` & `J6b` (`WB-JevLayer`!)
    pub temperature_cal: f64,
    pub tau_loop_z: f64,
    pub tau_escalate_z: f64,
}

pub struct CachedDeveneeredTrainItem {
    pub(crate) snapshot: UniversalPrefixSnapshot,
    pub seq_len: usize,
    pub non_bos_start: usize,
    pub span1_range: (usize, usize),
    pub span2_range: (usize, usize),
    pub gold_idx: usize,
    pub is_unanswerable_conflict: bool,
    pub opts_hub_4xh: UniquePtr<MlxArray>,
    pub opts_mid_4xh: UniquePtr<MlxArray>,
    pub gold_hub_1xh: UniquePtr<MlxArray>,
    pub gold_mid_1xh: UniquePtr<MlxArray>,
    pub negs_hub_3xh: UniquePtr<MlxArray>,
    pub negs_mid_3xh: UniquePtr<MlxArray>,
    /// `0`-token `2-Pass` micro-looped latent self-distillation target (`strict_no_cot_training == true`!).
    pub zerocot_loop_target_1xh: UniquePtr<MlxArray>,
    pub z_probes_px1: UniquePtr<MlxArray>,
    /// Frozen `[4, H]` premise/span memory `[q_hub_unit, q_mid_unit, span1_hub_unit, span2_hub_unit]` for `< 1s` `J6a` training!
    pub frozen_mem_4xh: UniquePtr<MlxArray>,
}

pub struct CachedDeveneeredDataset {
    pub hidden_size: usize,
    pub split_layer_hub: usize,
    pub mid_layer: usize,
    pub hub_layer: usize,
    pub items: Vec<CachedDeveneeredTrainItem>,
}

/// Resolves token boundaries `(non_bos_start, span1_range, span2_range)` inside an encoded query prompt.
pub fn resolve_query_token_spans(
    tokenizer: &MlxcelTokenizer,
    full_query_prompt: &str,
    total_tokens: usize,
    span1_marker: Option<&str>,
    span2_marker: Option<&str>,
) -> (usize, (usize, usize), (usize, usize)) {
    let n = total_tokens.max(2);
    let non_bos = if n > 4 { 2 } else { 0 };
    let tok_offset_of = |marker: &str| -> Option<usize> {
        let byte_pos = full_query_prompt.find(marker)?;
        let prefix = &full_query_prompt[..byte_pos];
        let ids = tokenizer.encode(prefix, false).ok()?;
        Some(ids.len().clamp(non_bos, n.saturating_sub(1)))
    };

    let s1_opt = span1_marker.and_then(tok_offset_of);
    let s2_opt = span2_marker.and_then(tok_offset_of);
    match (s1_opt, s2_opt) {
        (Some(s1), Some(s2)) if s1 < s2 => (non_bos, (s1, s2), (s2, n)),
        (None, Some(s2)) if non_bos < s2 => (non_bos, (non_bos, s2), (s2, n)),
        _ => {
            let mid = ((non_bos + n) / 2).clamp(non_bos + 1, n.saturating_sub(1).max(non_bos + 1));
            (non_bos, (non_bos, mid.min(n)), (mid.min(n.saturating_sub(1)), n))
        }
    }
}

fn mean_span_host_unit(
    seq_flat: &[f32],
    seq_len: usize,
    h_dim: usize,
    range: (usize, usize),
    trap_proj: &TrapNullspaceProjector,
) -> Vec<f32> {
    let s = range.0.min(seq_len.saturating_sub(1));
    let e = range.1.clamp(s + 1, seq_len);
    let inv = 1.0f32 / ((e - s) as f32);
    let mut acc = vec![0.0f32; h_dim];
    for t in s..e {
        let row = &seq_flat[t * h_dim..(t + 1) * h_dim];
        for c in 0..h_dim {
            acc[c] += row[c] * inv;
        }
    }
    trap_proj.project_and_normalize_host_f32(&acc)
}

/// Extracts canonical letter-free `(h_mid_unit, h_hub_unit)` in `Null(U_trap^T)` for an option string,
/// caching across identical option strings (`0` CoT tokens!).
#[allow(clippy::too_many_arguments)]
pub fn encode_canonical_option_unit_vectors(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    trap_proj: &TrapNullspaceProjector,
    split_layer_hub: usize,
    mid_layer: usize,
    hub_layer: usize,
    opt_text: &str,
    memo: &mut HashMap<String, (Vec<f32>, Vec<f32>)>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let key = opt_text.trim().to_string();
    if let Some(cached) = memo.get(&key) {
        return Ok(cached.clone());
    }
    scale_handle.set(0.0);
    let (header, full) = render_p3_hypothesis_span_mode(mode, &key);
    let header_len = encode_prompt_for_mode(tokenizer, mode, &header)?.len();
    let mut ids = encode_prompt_for_mode(tokenizer, mode, &full)?;
    let seq_len = ids.len();
    let span_start = header_len.min(seq_len.saturating_sub(1));
    ids.push(0);
    let traj = EncodedTrajectory {
        kind: "canonical_opt_span",
        token_ids: ids,
        sup_input_positions: vec![seq_len.saturating_sub(1)],
    };
    let cached = build_cached_example(model, &traj, split_layer_hub)?;
    let (h_mid_3d, h_hub_3d, _) =
        forward_deveneered_band_dispatch(model, &cached.snapshot, mid_layer, hub_layer, None);
    let h_mid_f = mlxcel_core::astype(&h_mid_3d, dtype::FLOAT32);
    let h_hub_f = mlxcel_core::astype(&h_hub_3d, dtype::FLOAT32);
    mlxcel_core::eval(&h_mid_f);
    mlxcel_core::eval(&h_hub_f);

    let h_dim = trap_proj.hidden_size;
    let mid_flat = mlxcel_core::utils::array_to_vec_f32(&h_mid_f);
    let hub_flat = mlxcel_core::utils::array_to_vec_f32(&h_hub_f);

    let pool_opt = |flat: &[f32]| -> Vec<f32> {
        let mut acc = vec![0.0f32; h_dim];
        let cnt = (seq_len - span_start).max(1) as f32;
        for t in span_start..seq_len {
            let row = &flat[t * h_dim..(t + 1) * h_dim];
            for c in 0..h_dim {
                acc[c] += row[c] * (0.65 / cnt);
            }
        }
        let last = &flat[(seq_len - 1) * h_dim..seq_len * h_dim];
        for c in 0..h_dim {
            acc[c] += 0.35 * last[c];
        }
        trap_proj.project_and_normalize_host_f32(&acc)
    };

    let pair = (pool_opt(&mid_flat), pool_opt(&hub_flat));
    memo.insert(key, pair.clone());
    Ok(pair)
}

/// Pre-builds the DeVeneered `0.70L` Cached Dataset ONCE (`0` CoT rationales!)
/// and reuses it across `J2`, `J3`, `J4`, `J5`, `J6a`, and `J6b`.
#[allow(clippy::too_many_arguments)]
pub fn build_probe_jev_deveneered_dataset(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    trap_proj: &TrapNullspaceProjector,
    electrodes: &FourJevWhiteboxElectrodes,
    split_layer_hub: usize,
    mid_layer: usize,
    hub_layer: usize,
    microloop_beta: f32,
    train_problems: &[ZeroCotDecisionProblem],
    opt_memo: &mut HashMap<String, (Vec<f32>, Vec<f32>)>,
) -> Result<CachedDeveneeredDataset> {
    scale_handle.set(0.0);
    let h = trap_proj.hidden_size;
    let h_i32 = h as i32;
    let mut items = Vec::with_capacity(train_problems.len());

    for prob in train_problems {
        let mut opt_mids = Vec::with_capacity(4 * h);
        let mut opt_hubs = Vec::with_capacity(4 * h);
        let mut opt_mid_rows = Vec::with_capacity(4);
        let mut opt_hub_rows = Vec::with_capacity(4);
        for k in 0..4 {
            let (vm, vh) = encode_canonical_option_unit_vectors(
                model,
                tokenizer,
                mode,
                scale_handle,
                trap_proj,
                split_layer_hub,
                mid_layer,
                hub_layer,
                &prob.options[k],
                opt_memo,
            )?;
            opt_mids.extend_from_slice(&vm);
            opt_hubs.extend_from_slice(&vh);
            opt_mid_rows.push(vm);
            opt_hub_rows.push(vh);
        }

        let q_prompt = render_p3_predictive_causal_stem_mode(mode, &prob.query_text);
        let mut q_ids = encode_prompt_for_mode(tokenizer, mode, &q_prompt)?;
        let seq_len = q_ids.len();
        let (non_bos_start, span1_range, span2_range) = resolve_query_token_spans(
            tokenizer,
            &q_prompt,
            seq_len,
            prob.span1_marker.as_deref(),
            prob.span2_marker.as_deref(),
        );
        q_ids.push(0);
        let q_traj = EncodedTrajectory {
            kind: "deveneered_query_train",
            token_ids: q_ids,
            sup_input_positions: vec![seq_len.saturating_sub(1)],
        };
        let cached_q = build_cached_example(model, &q_traj, split_layer_hub)?;

        let (h_mid_3d, h_hub_3d, h_loop_opt) = forward_deveneered_band_dispatch(
            model,
            &cached_q.snapshot,
            mid_layer,
            hub_layer,
            Some(microloop_beta),
        );
        let h_mid_f = mlxcel_core::astype(&h_mid_3d, dtype::FLOAT32);
        let h_hub_f = mlxcel_core::astype(&h_hub_3d, dtype::FLOAT32);
        let h_loop_f = mlxcel_core::astype(h_loop_opt.as_ref().unwrap(), dtype::FLOAT32);
        mlxcel_core::eval(&h_mid_f);
        mlxcel_core::eval(&h_hub_f);
        mlxcel_core::eval(&h_loop_f);

        let mid_flat = mlxcel_core::utils::array_to_vec_f32(&h_mid_f);
        let hub_flat = mlxcel_core::utils::array_to_vec_f32(&h_hub_f);
        let loop_vec = mlxcel_core::utils::array_to_vec_f32(&h_loop_f);

        let pool_seq = |flat: &[f32]| -> Vec<f32> {
            let mut raw = vec![0.0f32; h];
            let cnt_nb = (seq_len - non_bos_start).max(1) as f32;
            for t in non_bos_start..seq_len {
                let row = &flat[t * h..(t + 1) * h];
                for c in 0..h {
                    raw[c] += row[c] * (0.45 / cnt_nb);
                }
            }
            let last_row = &flat[(seq_len - 1) * h..seq_len * h];
            for c in 0..h {
                raw[c] += 0.55 * last_row[c];
            }
            trap_proj.project_and_normalize_host_f32(&raw)
        };
        let q_pass1_unit = pool_seq(&hub_flat);
        let q_mid_unit = pool_seq(&mid_flat);
        let sp1_unit = mean_span_host_unit(&hub_flat, seq_len, h, span1_range, trap_proj);
        let sp2_unit = mean_span_host_unit(&hub_flat, seq_len, h, span2_range, trap_proj);

        let mut frozen_mem_flat = Vec::with_capacity(4 * h);
        frozen_mem_flat.extend_from_slice(&q_pass1_unit);
        frozen_mem_flat.extend_from_slice(&q_mid_unit);
        frozen_mem_flat.extend_from_slice(&sp1_unit);
        frozen_mem_flat.extend_from_slice(&sp2_unit);
        let frozen_mem_4xh = mlxcel_core::from_slice_f32(&frozen_mem_flat, &[4, h_i32]);

        let mut base_cos: Vec<f64> = (0..4)
            .map(|k| {
                q_pass1_unit
                    .iter()
                    .zip(opt_hub_rows[k].iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum::<f64>()
                    * 4.0
            })
            .collect();
        base_cos.sort_by(|a, b| b.total_cmp(a));
        let top2_gap = (base_cos[0] - base_cos[1]).max(0.0);

        let z_probes = electrodes.extract_six_channel_span_probes(
            &hub_flat,
            seq_len,
            h,
            non_bos_start,
            span1_range,
            span2_range,
            top2_gap,
        );

        let loop_unit = trap_proj.project_and_normalize_host_f32(&loop_vec);
        let g_idx = prob.gold_idx.min(3);
        let mut zcot_blend = vec![0.0f32; h];
        for c in 0..h {
            zcot_blend[c] = 0.52 * loop_unit[c] + 0.48 * opt_hub_rows[g_idx][c];
        }
        let zcot_target = trap_proj.project_and_normalize_host_f32(&zcot_blend);

        let mut negs_hub = Vec::with_capacity(3 * h);
        let mut negs_mid = Vec::with_capacity(3 * h);
        for k in 0..4 {
            if k != g_idx {
                negs_hub.extend_from_slice(&opt_hub_rows[k]);
                negs_mid.extend_from_slice(&opt_mid_rows[k]);
            }
        }

        let opts_hub_4xh = mlxcel_core::from_slice_f32(&opt_hubs, &[4, h_i32]);
        let opts_mid_4xh = mlxcel_core::from_slice_f32(&opt_mids, &[4, h_i32]);
        let gold_hub_1xh = mlxcel_core::from_slice_f32(&opt_hub_rows[g_idx], &[1, h_i32]);
        let gold_mid_1xh = mlxcel_core::from_slice_f32(&opt_mid_rows[g_idx], &[1, h_i32]);
        let negs_hub_3xh = mlxcel_core::from_slice_f32(&negs_hub, &[3, h_i32]);
        let negs_mid_3xh = mlxcel_core::from_slice_f32(&negs_mid, &[3, h_i32]);
        let zerocot_loop_target_1xh = mlxcel_core::from_slice_f32(&zcot_target, &[1, h_i32]);
        let z_probes_px1 = mlxcel_core::from_slice_f32(&z_probes, &[PROBE_FEATURE_DIM as i32, 1]);

        mlxcel_core::eval(&opts_hub_4xh);
        mlxcel_core::eval(&opts_mid_4xh);
        mlxcel_core::eval(&gold_hub_1xh);
        mlxcel_core::eval(&gold_mid_1xh);
        mlxcel_core::eval(&negs_hub_3xh);
        mlxcel_core::eval(&negs_mid_3xh);
        mlxcel_core::eval(&zerocot_loop_target_1xh);
        mlxcel_core::eval(&z_probes_px1);
        mlxcel_core::eval(&frozen_mem_4xh);

        items.push(CachedDeveneeredTrainItem {
            snapshot: cached_q.snapshot,
            seq_len,
            non_bos_start,
            span1_range,
            span2_range,
            gold_idx: g_idx,
            is_unanswerable_conflict: prob.is_unanswerable_conflict,
            opts_hub_4xh,
            opts_mid_4xh,
            gold_hub_1xh,
            gold_mid_1xh,
            negs_hub_3xh,
            negs_mid_3xh,
            zerocot_loop_target_1xh,
            z_probes_px1,
            frozen_mem_4xh,
        });
    }
    mlxcel_core::memory::clear_cache();

    Ok(CachedDeveneeredDataset {
        hidden_size: h,
        split_layer_hub,
        mid_layer,
        hub_layer,
        items,
    })
}

fn extract_pooled_query_1xh_mlx(
    seq_3d: &MlxArray,
    seq_len: usize,
    non_bos_start: usize,
    h_dim: i32,
) -> UniquePtr<MlxArray> {
    let s = seq_len as i32;
    let nb = (non_bos_start.min(seq_len.saturating_sub(1))) as i32;
    let seq_f = mlxcel_core::astype(seq_3d, dtype::FLOAT32);
    let span = mlxcel_core::slice(&seq_f, &[0, nb, 0], &[1, s, h_dim]);
    let mean_1xh = mlxcel_core::reshape(&mlxcel_core::mean_axis(&span, 1, false), &[1, h_dim]);
    let last_1xh = mlxcel_core::reshape(
        &mlxcel_core::slice(&seq_f, &[0, s - 1, 0], &[1, s, h_dim]),
        &[1, h_dim],
    );
    mlxcel_core::add(
        &mlxcel_core::multiply_scalar(&mean_1xh, 0.45),
        &mlxcel_core::multiply_scalar(&last_1xh, 0.55),
    )
}

fn extract_span_mean_1xh_mlx(
    seq_3d: &MlxArray,
    seq_len: usize,
    range: (usize, usize),
    h_dim: i32,
) -> UniquePtr<MlxArray> {
    let s_idx = range.0.min(seq_len.saturating_sub(1));
    let e_idx = range.1.clamp(s_idx + 1, seq_len);
    let seq_f = mlxcel_core::astype(seq_3d, dtype::FLOAT32);
    let span = mlxcel_core::slice(&seq_f, &[0, s_idx as i32, 0], &[1, e_idx as i32, h_dim]);
    mlxcel_core::reshape(&mlxcel_core::mean_axis(&span, 1, false), &[1, h_dim])
}

fn stack_four_rows_4xh_mlx(
    r0_1xh: &MlxArray,
    r1_1xh: &MlxArray,
    r2_1xh: &MlxArray,
    r3_1xh: &MlxArray,
) -> UniquePtr<MlxArray> {
    let e0 = mlxcel_core::from_slice_f32(&[1.0, 0.0, 0.0, 0.0], &[4, 1]);
    let e1 = mlxcel_core::from_slice_f32(&[0.0, 1.0, 0.0, 0.0], &[4, 1]);
    let e2 = mlxcel_core::from_slice_f32(&[0.0, 0.0, 1.0, 0.0], &[4, 1]);
    let e3 = mlxcel_core::from_slice_f32(&[0.0, 0.0, 0.0, 1.0], &[4, 1]);
    mlxcel_core::add(
        &mlxcel_core::add(&mlxcel_core::matmul(&e0, r0_1xh), &mlxcel_core::matmul(&e1, r1_1xh)),
        &mlxcel_core::add(&mlxcel_core::matmul(&e2, r2_1xh), &mlxcel_core::matmul(&e3, r3_1xh)),
    )
}

#[inline]
fn ensure_scalar_0d_mlx(x: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::reshape(x, &[])
}

fn k_way_ce_loss_mlx(logits_1xk: &MlxArray, gold_idx: usize, k_cands: usize) -> UniquePtr<MlxArray> {
    let m = mlxcel_core::max_axis(logits_1xk, -1, true);
    let lse = mlxcel_core::add(
        &m,
        &mlxcel_core::log(&mlxcel_core::sum_axis(
            &mlxcel_core::exp(&mlxcel_core::subtract(logits_1xk, &m)),
            -1,
            true,
        )),
    );
    let g_i32 = (gold_idx.min(k_cands.saturating_sub(1))) as i32;
    let g_val = mlxcel_core::slice(logits_1xk, &[0, g_i32], &[1, g_i32 + 1]);
    mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &g_val), &[])
}

fn four_way_ce_loss_mlx(logits_1x4: &MlxArray, gold_idx: usize) -> UniquePtr<MlxArray> {
    k_way_ce_loss_mlx(logits_1x4, gold_idx, 4)
}

fn binary_ce_logit_loss_mlx(logit_1x1: &MlxArray, target_pos: bool) -> UniquePtr<MlxArray> {
    let zero = mlxcel_core::full_f32(&[1, 1], 0.0, dtype::FLOAT32);
    let pos_part = mlxcel_core::maximum(logit_1x1, &zero);
    let abs_l = mlxcel_core::abs(logit_1x1);
    let one = mlxcel_core::full_f32(&[1, 1], 1.0, dtype::FLOAT32);
    let softplus_neg = mlxcel_core::log(&mlxcel_core::add(&one, &mlxcel_core::exp(&mlxcel_core::negative(&abs_l))));
    let y = mlxcel_core::full_f32(&[1, 1], if target_pos { 1.0 } else { 0.0 }, dtype::FLOAT32);
    let bce = mlxcel_core::add(
        &mlxcel_core::subtract(&pos_part, &mlxcel_core::multiply(logit_1x1, &y)),
        &softplus_neg,
    );
    mlxcel_core::reshape(&bce, &[])
}

fn dense_option_contrast_loss_mlx(
    q_unit_1xh: &MlxArray,
    gold_1xh: &MlxArray,
    negs_3xh: &MlxArray,
    margin: f32,
) -> UniquePtr<MlxArray> {
    let pos_cos_1x1 = mlxcel_core::matmul(
        q_unit_1xh,
        &mlxcel_core::transpose_axes(gold_1xh, &[1, 0]),
    );
    let neg_cos_1x3 = mlxcel_core::matmul(
        q_unit_1xh,
        &mlxcel_core::transpose_axes(negs_3xh, &[1, 0]),
    );
    let one = mlxcel_core::full_f32(&[1], 1.0, dtype::FLOAT32);
    let cos_align = mlxcel_core::reshape(&mlxcel_core::subtract(&one, &pos_cos_1x1), &[]);
    let marg = mlxcel_core::full_f32(&[1], margin, dtype::FLOAT32);
    let zero = mlxcel_core::full_f32(&[1], 0.0, dtype::FLOAT32);
    let hinge_1x3 = mlxcel_core::maximum(
        &zero,
        &mlxcel_core::subtract(&mlxcel_core::add(&marg, &neg_cos_1x3), &pos_cos_1x1),
    );
    let hinge_mean = mlxcel_core::reshape(&mlxcel_core::mean_axis(&hinge_1x3, -1, false), &[]);
    mlxcel_core::add(&cos_align, &hinge_mean)
}

/// Trains **`J6a_Dedicated_070L_JevLayer_FrozenTrunk`** (`0` trunk LoRA params, `< 2 MB` `WB-JevLayer`
/// trained purely on cached `0.70L` & `l_mid` states in `< 1 second`, `HoldoutKL == 0.00000000` identically!).
fn train_j6a_frozen_trunk_wb_jev_layer(
    arm_label: &str,
    total_theta_len: usize,
    ds: &CachedDeveneeredDataset,
    cfg: &ProbeJevTrainConfig,
) -> Result<(DeveneeredTrainedCartridge, ProbeJevArmTrainReceipt)> {
    let h = ds.hidden_size;
    let lay = WbJevDedicatedLayerLayout::new(h);
    let mut jev_params = init_wb_jev_dedicated_layer_params(h, cfg.seed);
    let mut best_params = jev_params.clone();

    let n_pool = ds.items.len();
    let b_eff = (cfg.batch_size * 2).clamp(1, n_pool);
    let total_steps = (cfg.steps * 2).max(80);
    let warmup = (total_steps / 10).clamp(1, 12);

    let mut m_adam = vec![0.0f32; lay.total_params];
    let mut v_adam = vec![0.0f32; lay.total_params];
    let mut step0_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut valid_steps = 0i32;
    let mut cur_epoch = usize::MAX;
    let mut order: Vec<usize> = (0..n_pool).collect();

    let t_vjp = Instant::now();
    for step in 1..=total_steps {
        let cursor = (step - 1) * b_eff;
        let ep = cursor / n_pool;
        if ep != cur_epoch {
            cur_epoch = ep;
            order = deterministic_shuffle(n_pool, cfg.seed.wrapping_add(ep as u64));
        }
        let inv_b = 1.0f32 / (b_eff as f32);
        let mut batch_ids = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_ids.push(order[(cursor + off) % n_pool]);
        }
        let primal = mlxcel_core::from_slice_f32(&jev_params, &[lay.total_params as i32]);
        mlxcel_core::eval(&primal);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
            let mut sum_l: Option<UniquePtr<MlxArray>> = None;
            for &ei in &batch_ids {
                let ex = &ds.items[ei];
                let (logits_1x4, conf_1x1) = wb_jev_layer_forward_mlx(
                    traced,
                    &lay,
                    &ex.frozen_mem_4xh,
                    &ex.opts_hub_4xh,
                    &ex.z_probes_px1,
                    4,
                );
                let ce = four_way_ce_loss_mlx(&logits_1x4, ex.gold_idx);
                let bce = binary_ce_logit_loss_mlx(&conf_1x1, ex.is_unanswerable_conflict);
                let li = mlxcel_core::add(&ce, &mlxcel_core::multiply_scalar(&bce, 0.30));
                sum_l = Some(match sum_l {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            ensure_scalar_0d_mlx(&mlxcel_core::multiply_scalar(&sum_l.unwrap(), inv_b))
        })
        .map_err(|e| anyhow::anyhow!("J6a WB-JevLayer VJP failed at step {step}: {e}"))?;
        drop(_ag);
        mlxcel_core::eval(&loss_arr);
        mlxcel_core::eval(&grad_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        let gv = mlxcel_core::utils::array_to_vec_f32(&grad_arr);
        if !lv.is_finite() || gv.iter().any(|g| !g.is_finite()) {
            jev_params.copy_from_slice(&best_params);
            continue;
        }
        if step == 1 {
            step0_loss = lv;
        }
        final_loss = lv;
        if lv < best_loss {
            best_loss = lv;
            best_params.copy_from_slice(&jev_params);
        }
        let g_norm = gv.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt() as f32;
        let clip = if g_norm > cfg.max_grad_norm {
            cfg.max_grad_norm / (g_norm + 1e-8)
        } else {
            1.0
        };
        valid_steps += 1;
        let lr_mult = if step <= warmup {
            (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((total_steps - warmup).max(1) as f32);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let lr_t = (cfg.lr_head * 1.15) * lr_mult;
        let bc1 = 1.0 - 0.9f32.powi(valid_steps);
        let bc2 = 1.0 - 0.999f32.powi(valid_steps);
        for k in 0..lay.total_params {
            let g = gv[k] * clip;
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g;
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * g * g;
            let mh = m_adam[k] / bc1;
            let vh = v_adam[k] / bc2;
            jev_params[k] = jev_params[k] * (1.0 - lr_t * 0.015) - lr_t * mh / (vh.sqrt() + 1e-8);
        }
        jev_params[lay.off_dalpha] = jev_params[lay.off_dalpha].clamp(-3.5, 6.0);
    }
    mlxcel_core::memory::clear_cache();
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let zero_lora = vec![0.0f32; total_theta_len];
    let zero_lora_mlx = mlxcel_core::from_slice_f32(&zero_lora, &[total_theta_len as i32]);
    mlxcel_core::eval(&zero_lora_mlx);
    let alpha_cos = (4.5 + jev_params[lay.off_dalpha]).max(0.25);

    let cart = DeveneeredTrainedCartridge {
        arm_kind: DeveneeredJevArmKind::J6aDedicated070LJevLayerFrozenTrunk,
        hidden_size: h,
        split_layer_hub: ds.split_layer_hub,
        mid_layer: ds.mid_layer,
        hub_layer: ds.hub_layer,
        microloop_beta: cfg.microloop_beta,
        is_frozen_trunk: true,
        lora_theta: zero_lora,
        lora_theta_mlx: zero_lora_mlx,
        w_q: vec![0.0f32; BILINEAR_HEAD_RANK * h],
        w_c: vec![0.0f32; BILINEAR_HEAD_RANK * h],
        alpha_cos,
        m_probe: None,
        wb_jev_layer_params: Some(jev_params),
        temperature_cal: 1.0,
        tau_loop_z: 0.25,
        tau_escalate_z: 1.15,
    };
    let receipt = ProbeJevArmTrainReceipt {
        arm_label: arm_label.to_string(),
        strict_no_cot_training: true,
        adapted_layers: Vec::new(),
        active_lora_projections: 0,
        lora_trainable_params: 0,
        head_trainable_params: lay.total_params,
        total_trainable_params: lay.total_params,
        total_adapter_and_head_bf16_bytes: lay.total_params * 2,
        steps: total_steps,
        batch_size: b_eff,
        step0_loss,
        final_loss,
        best_loss: best_loss.min(step0_loss),
        post_clamp_max_frobenius: 0.0,
        frobenius_clamps_applied: 0,
        train_vjp_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (total_steps.max(1) as f64),
        perplexity_vs_geometry_trajectory: Vec::new(),
    };
    Ok((cart, receipt))
}

/// Jointly trains `J2`, `J3`, `J4`, `J5`, `J6a`, or `J6b` in **100% Zero-CoT mode (`0` CoT rationales!)**,
/// recording `perplexity_vs_geometry_trajectory` when `val_ds_opt` is provided (`J2`, `J5`, `J6b`).
#[allow(clippy::too_many_arguments)]
pub fn train_deveneered_probe_jev_arm(
    model: &LoadedModel,
    arm_kind: DeveneeredJevArmKind,
    arm_label: &str,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    hub_mask: &[bool],
    total_theta_len: usize,
    base_lora_scale: f32,
    trap_proj: &TrapNullspaceProjector,
    ds: &CachedDeveneeredDataset,
    val_ds_opt: Option<&CachedDeveneeredDataset>,
    holdout_anchor_opt: Option<&CachedHoldoutKlAnchor>,
    cfg: &ProbeJevTrainConfig,
) -> Result<(DeveneeredTrainedCartridge, ProbeJevArmTrainReceipt)> {
    if arm_kind == DeveneeredJevArmKind::J6aDedicated070LJevLayerFrozenTrunk {
        return train_j6a_frozen_trunk_wb_jev_layer(arm_label, total_theta_len, ds, cfg);
    }

    let h = ds.hidden_size;
    let h_i32 = h as i32;
    let (lora_indices, adapted_layers, active_projs) =
        build_active_lora_param_indices(all_targets, hub_mask, cfg.sub_rank);
    if lora_indices.is_empty() {
        bail!("train_deveneered_probe_jev_arm received 0 active hub projections");
    }

    let is_j6b = arm_kind == DeveneeredJevArmKind::J6bDedicated070LJevLayerPlusGramLora;
    let is_undamped_j2 = arm_kind == DeveneeredJevArmKind::J2BilinearChoiceOnly;
    let use_multi_hub_zcot = matches!(
        arm_kind,
        DeveneeredJevArmKind::J3PlusZeroCotDenseOptionMultiHub
            | DeveneeredJevArmKind::J4PlusOneTokenDampedMicroLoop
            | DeveneeredJevArmKind::J5FullWbProbeJev
            | DeveneeredJevArmKind::J6bDedicated070LJevLayerPlusGramLora
    );
    let use_microloop = matches!(
        arm_kind,
        DeveneeredJevArmKind::J4PlusOneTokenDampedMicroLoop
            | DeveneeredJevArmKind::J5FullWbProbeJev
    );
    let use_probes = matches!(arm_kind, DeveneeredJevArmKind::J5FullWbProbeJev);
    let jev_lay = WbJevDedicatedLayerLayout::new(h);

    let off_wq = total_theta_len;
    let off_wc = off_wq + if is_j6b { 0 } else { BILINEAR_HEAD_RANK * h };
    let off_alpha = off_wc + if is_j6b { 0 } else { BILINEAR_HEAD_RANK * h };
    let off_wqm = off_alpha + if is_j6b { 0 } else { 1 };
    let off_wcm = off_wqm + if use_multi_hub_zcot { MID_HEAD_RANK * h } else { 0 };
    let off_mp = off_wcm + if use_multi_hub_zcot { MID_HEAD_RANK * h } else { 0 };
    let off_jev = off_mp + if use_probes { BILINEAR_HEAD_RANK * PROBE_FEATURE_DIM } else { 0 };
    let total_packed_len = off_jev + if is_j6b { jev_lay.total_params } else { 0 };

    let deploy_head_params = if is_j6b {
        jev_lay.total_params
    } else {
        2 * BILINEAR_HEAD_RANK * h
            + 1
            + if use_probes {
                BILINEAR_HEAD_RANK * PROBE_FEATURE_DIM
            } else {
                0
            }
    };

    let mut packed = vec![0.0f32; total_packed_len];
    let init_lora = init_lora_theta_zero_b(
        all_targets,
        hub_mask,
        total_theta_len,
        cfg.sub_rank,
        cfg.seed,
    );
    packed[..total_theta_len].copy_from_slice(&init_lora);

    let mut st = cfg.seed ^ 0xA5A5_5A5A_F0F0_0F0F;
    let mut next_small = |std_v: f32| -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((st >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5;
        (u as f32) * 2.0 * std_v
    };
    let head_init_std = 0.25f32 / (h.max(1) as f32).sqrt();
    if !is_j6b {
        for r in 0..BILINEAR_HEAD_RANK {
            for c in 0..h {
                let v = next_small(head_init_std);
                packed[off_wq + r * h + c] = v;
                packed[off_wc + r * h + c] = v;
            }
        }
    } else {
        let mut warm_cfg = *cfg;
        warm_cfg.seed = cfg.seed ^ 0x51A7_E6B0;
        let (warm_cart, _) =
            train_j6a_frozen_trunk_wb_jev_layer("J6b_warm_jev_init", total_theta_len, ds, &warm_cfg)?;
        let init_jev = warm_cart
            .wb_jev_layer_params
            .unwrap_or_else(|| init_wb_jev_dedicated_layer_params(h, cfg.seed));
        packed[off_jev..total_packed_len].copy_from_slice(&init_jev);
    }
    if use_multi_hub_zcot {
        for r in 0..MID_HEAD_RANK {
            for c in 0..h {
                let v = next_small(head_init_std);
                packed[off_wqm + r * h + c] = v;
                packed[off_wcm + r * h + c] = v;
            }
        }
    }
    if use_probes {
        for idx in off_mp..off_jev {
            packed[idx] = next_small(0.03);
        }
    }

    let mut active_indices = Vec::with_capacity(lora_indices.len() + (total_packed_len - total_theta_len));
    active_indices.extend_from_slice(&lora_indices);
    let n_lora_act = lora_indices.len();
    for idx in total_theta_len..total_packed_len {
        active_indices.push(idx);
    }
    let act_i32: Vec<i32> = active_indices.iter().map(|&i| i as i32).collect();
    let act_idx_arr = mlxcel_core::from_slice_i32(&act_i32, &[act_i32.len() as i32]);
    mlxcel_core::eval(&act_idx_arr);

    let n_pool = ds.items.len();
    let b_eff = cfg.batch_size.clamp(1, n_pool);
    let active_gib = mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let sequential_micro_vjp = active_gib >= 42.0;

    let mut best_packed = packed.clone();
    let mut m_adam = vec![0.0f32; active_indices.len()];
    let mut v_adam = vec![0.0f32; active_indices.len()];
    let mut grad_acc = vec![0.0f32; active_indices.len()];
    let mut step0_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut max_frob = 0.0f32;
    let mut frob_clamps = 0usize;
    let mut valid_steps = 0i32;
    let warmup = (cfg.steps / 10).clamp(1, 8);
    let mut cur_epoch = usize::MAX;
    let mut order: Vec<usize> = (0..n_pool).collect();
    let loop_beta_opt = use_microloop.then_some(cfg.microloop_beta);

    let single_item_loss = |traced: &MlxArray, ex: &CachedDeveneeredTrainItem| -> UniquePtr<MlxArray> {
        let lora_slice = mlxcel_core::slice(traced, &[0], &[total_theta_len as i32]);
        let _tg = unsafe { TracedLoraThetaGuard::enter(&lora_slice) };
        let base_alpha = mlxcel_core::full_f32(&[1], 4.5, dtype::FLOAT32);

        let (h_mid_3d, h_hub_3d, h_loop_opt) = forward_deveneered_band_dispatch(
            model,
            &ex.snapshot,
            ds.mid_layer,
            ds.hub_layer,
            loop_beta_opt,
        );

        let q_pass1_raw =
            extract_pooled_query_1xh_mlx(&h_hub_3d, ex.seq_len, ex.non_bos_start, h_i32);
        let q_hub_raw = if let Some(ref h_lp) = h_loop_opt {
            let lp_1xh =
                mlxcel_core::reshape(&mlxcel_core::astype(h_lp, dtype::FLOAT32), &[1, h_i32]);
            mlxcel_core::add(
                &mlxcel_core::multiply_scalar(&q_pass1_raw, 0.42),
                &mlxcel_core::multiply_scalar(&lp_1xh, 0.58),
            )
        } else {
            q_pass1_raw
        };
        let q_hub_unit = trap_proj.project_and_normalize_1xh_mlx(&q_hub_raw);
        let q_mid_raw =
            extract_pooled_query_1xh_mlx(&h_mid_3d, ex.seq_len, ex.non_bos_start, h_i32);
        let q_mid_unit = trap_proj.project_and_normalize_1xh_mlx(&q_mid_raw);

        let mut total_l = if is_j6b {
            let sp1_u = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
                &h_hub_3d,
                ex.seq_len,
                ex.span1_range,
                h_i32,
            ));
            let sp2_u = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
                &h_hub_3d,
                ex.seq_len,
                ex.span2_range,
                h_i32,
            ));
            let mem_4xh = stack_four_rows_4xh_mlx(&q_hub_unit, &q_mid_unit, &sp1_u, &sp2_u);
            let jev_sl = mlxcel_core::slice(traced, &[off_jev as i32], &[total_packed_len as i32]);
            let (logits_1x4, conf_1x1) = wb_jev_layer_forward_mlx(
                &jev_sl,
                &jev_lay,
                &mem_4xh,
                &ex.opts_hub_4xh,
                &ex.z_probes_px1,
                4,
            );
            let ce = four_way_ce_loss_mlx(&logits_1x4, ex.gold_idx);
            let bce = binary_ce_logit_loss_mlx(&conf_1x1, ex.is_unanswerable_conflict);
            mlxcel_core::add(&ce, &mlxcel_core::multiply_scalar(&bce, 0.30))
        } else {
            let w_q = mlxcel_core::reshape(
                &mlxcel_core::slice(traced, &[off_wq as i32], &[off_wc as i32]),
                &[BILINEAR_HEAD_RANK as i32, h_i32],
            );
            let w_c = mlxcel_core::reshape(
                &mlxcel_core::slice(traced, &[off_wc as i32], &[off_alpha as i32]),
                &[BILINEAR_HEAD_RANK as i32, h_i32],
            );
            let d_alpha = mlxcel_core::slice(traced, &[off_alpha as i32], &[(off_alpha + 1) as i32]);
            let alpha_cos = mlxcel_core::add(&base_alpha, &d_alpha);
            let mp_arr_opt = use_probes.then(|| {
                mlxcel_core::reshape(
                    &mlxcel_core::slice(traced, &[off_mp as i32], &[off_jev as i32]),
                    &[BILINEAR_HEAD_RANK as i32, PROBE_FEATURE_DIM as i32],
                )
            });
            let logits_1x4 = score_option_span_bilinear_mlx(
                &q_hub_unit,
                &ex.opts_hub_4xh,
                &w_q,
                &w_c,
                &alpha_cos,
                mp_arr_opt.as_deref(),
                use_probes.then_some(ex.z_probes_px1.as_ref().unwrap()),
                BILINEAR_HEAD_RANK,
            );
            four_way_ce_loss_mlx(&logits_1x4, ex.gold_idx)
        };

        if use_multi_hub_zcot {
            let hub_opt_l = dense_option_contrast_loss_mlx(
                &q_hub_unit,
                &ex.gold_hub_1xh,
                &ex.negs_hub_3xh,
                0.22,
            );
            let mid_opt_l = dense_option_contrast_loss_mlx(
                &q_mid_unit,
                &ex.gold_mid_1xh,
                &ex.negs_mid_3xh,
                0.18,
            );
            let w_qm = mlxcel_core::reshape(
                &mlxcel_core::slice(traced, &[off_wqm as i32], &[off_wcm as i32]),
                &[MID_HEAD_RANK as i32, h_i32],
            );
            let w_cm = mlxcel_core::reshape(
                &mlxcel_core::slice(traced, &[off_wcm as i32], &[off_mp as i32]),
                &[MID_HEAD_RANK as i32, h_i32],
            );
            let mid_logits = score_option_span_bilinear_mlx(
                &q_mid_unit,
                &ex.opts_mid_4xh,
                &w_qm,
                &w_cm,
                &base_alpha,
                None,
                None,
                MID_HEAD_RANK,
            );
            let mid_ce = four_way_ce_loss_mlx(&mid_logits, ex.gold_idx);

            let zcot_cos = mlxcel_core::matmul(
                &q_hub_unit,
                &mlxcel_core::transpose_axes(&ex.zerocot_loop_target_1xh, &[1, 0]),
            );
            let one = mlxcel_core::full_f32(&[1], 1.0, dtype::FLOAT32);
            let zcot_lat_l = mlxcel_core::reshape(&mlxcel_core::subtract(&one, &zcot_cos), &[]);

            let dense_bonus = mlxcel_core::add(
                &mlxcel_core::add(
                    &mlxcel_core::multiply_scalar(&hub_opt_l, 0.55),
                    &mlxcel_core::multiply_scalar(&mid_opt_l, 0.30),
                ),
                &mlxcel_core::add(
                    &mlxcel_core::multiply_scalar(&mid_ce, 0.25),
                    &mlxcel_core::multiply_scalar(&zcot_lat_l, 0.45),
                ),
            );
            total_l = mlxcel_core::add(&total_l, &dense_bonus);
        }
        ensure_scalar_0d_mlx(&total_l)
    };

    mlxcel_core::memory::clear_cache();
    let ckpt_steps: BTreeSet<usize> = if val_ds_opt.is_some() {
        checkpoint_schedule_for_steps(cfg.steps).into_iter().collect()
    } else {
        BTreeSet::new()
    };
    let tr_probe_stride = (ds.items.len() / 16).max(1);
    let tr_probe_indices: Vec<usize> = (0..ds.items.len()).step_by(tr_probe_stride).take(16).collect();
    let mut base_val_hub_rows: Vec<Vec<f32>> = Vec::new();
    let mut prev_ckpt_lora: Option<Vec<f32>> = None;
    let mut trajectory: Vec<PerplexityVsGeometryCheckpoint> = Vec::with_capacity(ckpt_steps.len());

    let eval_item_choice_ce_and_hub =
        |cur_packed: &[f32], ex: &CachedDeveneeredTrainItem, cur_step: usize| -> (f64, Vec<f32>) {
            let lora_arr =
                mlxcel_core::from_slice_f32(&cur_packed[..total_theta_len], &[total_theta_len as i32]);
            mlxcel_core::eval(&lora_arr);
            scale_handle.set(if cur_step == 0 { 0.0 } else { 1.0 });
            let _ig =
                (cur_step > 0).then(|| unsafe { TracedLoraThetaGuard::enter_inference(&lora_arr) });

            let (h_mid_3d, h_hub_3d, h_loop_opt) = forward_deveneered_band_dispatch(
                model,
                &ex.snapshot,
                ds.mid_layer,
                ds.hub_layer,
                loop_beta_opt,
            );
            let q_pass1_raw =
                extract_pooled_query_1xh_mlx(&h_hub_3d, ex.seq_len, ex.non_bos_start, h_i32);
            let q_hub_raw = if let Some(ref h_lp) = h_loop_opt {
                let lp_1xh =
                    mlxcel_core::reshape(&mlxcel_core::astype(h_lp, dtype::FLOAT32), &[1, h_i32]);
                mlxcel_core::add(
                    &mlxcel_core::multiply_scalar(&q_pass1_raw, 0.42),
                    &mlxcel_core::multiply_scalar(&lp_1xh, 0.58),
                )
            } else {
                q_pass1_raw
            };
            let q_hub_unit = trap_proj.project_and_normalize_1xh_mlx(&q_hub_raw);

            let logits_1x4 = if is_j6b {
                let q_mid_u = trap_proj.project_and_normalize_1xh_mlx(&extract_pooled_query_1xh_mlx(
                    &h_mid_3d,
                    ex.seq_len,
                    ex.non_bos_start,
                    h_i32,
                ));
                let sp1_u = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
                    &h_hub_3d,
                    ex.seq_len,
                    ex.span1_range,
                    h_i32,
                ));
                let sp2_u = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
                    &h_hub_3d,
                    ex.seq_len,
                    ex.span2_range,
                    h_i32,
                ));
                let mem_4xh = stack_four_rows_4xh_mlx(&q_hub_unit, &q_mid_u, &sp1_u, &sp2_u);
                let jev_arr = mlxcel_core::from_slice_f32(
                    &cur_packed[off_jev..total_packed_len],
                    &[jev_lay.total_params as i32],
                );
                let (lg, _) = wb_jev_layer_forward_mlx(
                    &jev_arr,
                    &jev_lay,
                    &mem_4xh,
                    &ex.opts_hub_4xh,
                    &ex.z_probes_px1,
                    4,
                );
                lg
            } else {
                let w_q = mlxcel_core::from_slice_f32(
                    &cur_packed[off_wq..off_wc],
                    &[BILINEAR_HEAD_RANK as i32, h_i32],
                );
                let w_c = mlxcel_core::from_slice_f32(
                    &cur_packed[off_wc..off_alpha],
                    &[BILINEAR_HEAD_RANK as i32, h_i32],
                );
                let alpha_v = (4.5 + cur_packed[off_alpha]).max(0.25);
                let alpha_arr = mlxcel_core::full_f32(&[1], alpha_v, dtype::FLOAT32);
                let mp_opt = use_probes.then(|| {
                    mlxcel_core::from_slice_f32(
                        &cur_packed[off_mp..off_jev],
                        &[BILINEAR_HEAD_RANK as i32, PROBE_FEATURE_DIM as i32],
                    )
                });
                score_option_span_bilinear_mlx(
                    &q_hub_unit,
                    &ex.opts_hub_4xh,
                    &w_q,
                    &w_c,
                    &alpha_arr,
                    mp_opt.as_deref(),
                    use_probes.then_some(ex.z_probes_px1.as_ref().unwrap()),
                    BILINEAR_HEAD_RANK,
                )
            };
            let ce = four_way_ce_loss_mlx(&logits_1x4, ex.gold_idx);
            mlxcel_core::eval(&ce);
            mlxcel_core::eval(&q_hub_raw);
            drop(_ig);
            scale_handle.set(0.0);
            let nll = (mlxcel_core::item_f32(&ce) as f64).max(0.0);
            let h_vec = mlxcel_core::utils::array_to_vec_f32(&q_hub_raw);
            (nll, h_vec)
        };

    let mut record_deveneered_ckpt = |cur_step: usize, cur_packed: &[f32]| {
        let Some(v_ds) = val_ds_opt else {
            return;
        };
        let mut tr_nll_sum = 0.0f64;
        for &ti in &tr_probe_indices {
            let (nll, _) = eval_item_choice_ce_and_hub(cur_packed, &ds.items[ti], cur_step);
            tr_nll_sum += nll;
        }
        let tr_nll = tr_nll_sum / (tr_probe_indices.len().max(1) as f64);

        let mut val_nll_sum = 0.0f64;
        let mut cur_val_h = Vec::with_capacity(v_ds.items.len());
        for vex in &v_ds.items {
            let (nll, hv) = eval_item_choice_ce_and_hub(cur_packed, vex, cur_step);
            val_nll_sum += nll;
            cur_val_h.push(hv);
        }
        let v_nll = val_nll_sum / (v_ds.items.len().max(1) as f64);
        if base_val_hub_rows.is_empty() {
            base_val_hub_rows = cur_val_h.clone();
        }
        let (direct_cos, cka) =
            compute_hidden_manifold_twist_vs_base(&cur_val_h, &base_val_hub_rows);
        let cur_lora = &cur_packed[..total_theta_len];
        let w_geom = compute_lora_weight_geometry_twist(
            cur_lora,
            prev_ckpt_lora.as_deref(),
            all_targets,
            hub_mask,
            cfg.sub_rank,
            base_lora_scale,
        );
        let (holdout_kl_t, _) = match holdout_anchor_opt {
            Some(anc) if cur_step > 0 => {
                let th_arr = mlxcel_core::from_slice_f32(cur_lora, &[total_theta_len as i32]);
                mlxcel_core::eval(&th_arr);
                evaluate_cached_holdout_kl_at_step(model, scale_handle, anc, Some(&th_arr))
            }
            _ => (0.0, 0.0),
        };
        if cur_step > 0 {
            prev_ckpt_lora = Some(cur_lora.to_vec());
        }
        trajectory.push(PerplexityVsGeometryCheckpoint {
            step: cur_step,
            train_nll: tr_nll,
            train_ppl: tr_nll.min(20.0).exp(),
            val_nll: v_nll,
            val_ppl: v_nll.min(20.0).exp(),
            allocated_rank_r: w_geom.allocated_rank_r,
            effective_stable_rank: w_geom.effective_stable_rank,
            effective_singular_rank_r_eff: w_geom.effective_singular_rank_r_eff,
            lora_axis_survival_ratio: w_geom.lora_axis_survival_ratio,
            dead_lora_axes_count: w_geom.dead_lora_axes_count,
            normalized_singular_spectrum: w_geom.normalized_singular_spectrum,
            delta_w_frobenius_norm: w_geom.delta_w_frobenius_norm,
            top1_singular_energy_share: w_geom.top1_singular_energy_share,
            row_norm_crest_factor: w_geom.row_norm_crest_factor,
            step_direction_cosine_prev: w_geom.step_direction_cosine_prev,
            mean_direct_cosine_vs_base: direct_cos,
            linear_cka_vs_base: cka,
            holdout_general_kl_at_step: holdout_kl_t,
            general_collateral_retention_score: 100.0 * (-holdout_kl_t).exp(),
        });
    };

    if ckpt_steps.contains(&0) {
        record_deveneered_ckpt(0, &packed);
    }

    let t_vjp = Instant::now();
    let lora_lr_scale = if is_j6b {
        0.62
    } else if is_undamped_j2 {
        1.25
    } else {
        1.0
    };

    for step in 1..=cfg.steps {
        let cursor = (step - 1) * b_eff;
        let ep = cursor / n_pool;
        if ep != cur_epoch {
            cur_epoch = ep;
            order = deterministic_shuffle(n_pool, cfg.seed.wrapping_add(ep as u64));
        }
        grad_acc.fill(0.0);
        let mut batch_loss = 0.0f32;
        let mut any_nan = false;
        let inv_b = 1.0f32 / (b_eff as f32);

        scale_handle.set(1.0);
        let primal = mlxcel_core::from_slice_f32(&packed, &[total_packed_len as i32]);
        mlxcel_core::eval(&primal);

        if sequential_micro_vjp || b_eff == 1 {
            for off in 0..b_eff {
                let ex = &ds.items[order[(cursor + off) % n_pool]];
                let _ag = AutogradGuard::enter();
                let (loss_arr, grad_arr) =
                    mlxcel_core::value_and_grad_1(&primal, |traced| single_item_loss(traced, ex))
                        .map_err(|e| anyhow::anyhow!("{arm_label} VJP failed at step {step}: {e}"))?;
                drop(_ag);
                let act_g = mlxcel_core::take(&grad_arr, &act_idx_arr, 0);
                mlxcel_core::eval(&loss_arr);
                mlxcel_core::eval(&act_g);
                drop(grad_arr);
                let lv = mlxcel_core::item_f32(&loss_arr);
                if !lv.is_finite() {
                    any_nan = true;
                    break;
                }
                batch_loss += lv * inv_b;
                let gv = mlxcel_core::utils::array_to_vec_f32(&act_g);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] += g * inv_b;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
                if any_nan {
                    break;
                }
            }
        } else {
            let mut batch_ids = Vec::with_capacity(b_eff);
            for off in 0..b_eff {
                batch_ids.push(order[(cursor + off) % n_pool]);
            }
            let _ag = AutogradGuard::enter();
            let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
                let mut sum_l: Option<UniquePtr<MlxArray>> = None;
                for &ei in &batch_ids {
                    let li = single_item_loss(traced, &ds.items[ei]);
                    sum_l = Some(match sum_l {
                        None => li,
                        Some(acc) => mlxcel_core::add(&acc, &li),
                    });
                }
                ensure_scalar_0d_mlx(&mlxcel_core::multiply_scalar(&sum_l.unwrap(), inv_b))
            })
            .map_err(|e| anyhow::anyhow!("{arm_label} batched VJP failed at step {step}: {e}"))?;
            drop(_ag);
            let act_g = mlxcel_core::take(&grad_arr, &act_idx_arr, 0);
            mlxcel_core::eval(&loss_arr);
            mlxcel_core::eval(&act_g);
            drop(grad_arr);
            let lv = mlxcel_core::item_f32(&loss_arr);
            if lv.is_finite() {
                batch_loss = lv;
                let gv = mlxcel_core::utils::array_to_vec_f32(&act_g);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] = g;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
            } else {
                any_nan = true;
            }
        }

        if any_nan {
            packed.copy_from_slice(&best_packed);
            continue;
        }
        if step == 1 {
            step0_loss = batch_loss;
        }
        final_loss = batch_loss;
        if batch_loss < best_loss {
            best_loss = batch_loss;
            best_packed.copy_from_slice(&packed);
        }

        let g_norm = grad_acc.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt() as f32;
        let clip = if g_norm > cfg.max_grad_norm {
            cfg.max_grad_norm / (g_norm + 1e-8)
        } else {
            1.0
        };
        valid_steps += 1;
        let lr_mult = if step <= warmup {
            (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((cfg.steps - warmup).max(1) as f32);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - 0.9f32.powi(valid_steps);
        let bc2 = 1.0 - 0.999f32.powi(valid_steps);

        for (k, &p_idx) in active_indices.iter().enumerate() {
            let lr_t = if k < n_lora_act {
                (cfg.lr_lora * lora_lr_scale) * lr_mult
            } else if is_j6b {
                (cfg.lr_head * 0.25) * lr_mult
            } else {
                cfg.lr_head * lr_mult
            };
            let g = grad_acc[k] * clip;
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g;
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * g * g;
            let mh = m_adam[k] / bc1;
            let vh = v_adam[k] / bc2;
            let wd = if k < n_lora_act {
                if is_undamped_j2 { 0.0 } else { 0.01 }
            } else {
                0.02
            };
            packed[p_idx] = packed[p_idx] * (1.0 - lr_t * wd) - lr_t * mh / (vh.sqrt() + 1e-8);
        }
        if is_j6b {
            packed[off_jev + jev_lay.off_dalpha] =
                packed[off_jev + jev_lay.off_dalpha].clamp(-3.5, 6.0);
        } else {
            packed[off_alpha] = packed[off_alpha].clamp(-3.5, 6.0);
        }

        if is_undamped_j2 {
            let f_cur = compute_lora_weight_geometry_twist(
                &packed[..total_theta_len],
                None,
                all_targets,
                hub_mask,
                cfg.sub_rank,
                base_lora_scale,
            )
            .delta_w_frobenius_norm as f32;
            max_frob = max_frob.max(f_cur);
        } else {
            let gamma_iso = if is_j6b { 0.25 } else { 0.20 };
            apply_gram_spectral_isotropy_damping_in_place(
                &mut packed[..total_theta_len],
                all_targets,
                hub_mask,
                cfg.sub_rank,
                gamma_iso,
            );
            let (post_f, clamped) = clamp_active_lora_frobenius_in_place(
                &mut packed[..total_theta_len],
                all_targets,
                hub_mask,
                base_lora_scale,
                cfg.tau_frobenius,
            );
            max_frob = max_frob.max(post_f);
            if clamped {
                frob_clamps += 1;
            }
        }
        if ckpt_steps.contains(&step) {
            record_deveneered_ckpt(step, &packed);
        }
        if step % 16 == 0 {
            mlxcel_core::memory::clear_cache();
        }
    }
    scale_handle.set(0.0);
    mlxcel_core::memory::clear_cache();

    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();
    let lora_theta = packed[..total_theta_len].to_vec();
    let lora_theta_mlx = mlxcel_core::from_slice_f32(&lora_theta, &[total_theta_len as i32]);
    mlxcel_core::eval(&lora_theta_mlx);
    let (w_q, w_c, alpha_cos, wb_jev_layer_params) = if is_j6b {
        let jp = packed[off_jev..total_packed_len].to_vec();
        let ac = (4.5 + jp[jev_lay.off_dalpha]).max(0.25);
        (
            vec![0.0f32; BILINEAR_HEAD_RANK * h],
            vec![0.0f32; BILINEAR_HEAD_RANK * h],
            ac,
            Some(jp),
        )
    } else {
        (
            packed[off_wq..off_wc].to_vec(),
            packed[off_wc..off_alpha].to_vec(),
            (4.5 + packed[off_alpha]).max(0.25),
            None,
        )
    };
    let m_probe = use_probes.then(|| packed[off_mp..off_jev].to_vec());

    let cart = DeveneeredTrainedCartridge {
        arm_kind,
        hidden_size: h,
        split_layer_hub: ds.split_layer_hub,
        mid_layer: ds.mid_layer,
        hub_layer: ds.hub_layer,
        microloop_beta: cfg.microloop_beta,
        is_frozen_trunk: false,
        lora_theta,
        lora_theta_mlx,
        w_q,
        w_c,
        alpha_cos,
        m_probe,
        wb_jev_layer_params,
        temperature_cal: 1.0,
        tau_loop_z: 0.25,
        tau_escalate_z: 1.15,
    };
    let receipt = ProbeJevArmTrainReceipt {
        arm_label: arm_label.to_string(),
        strict_no_cot_training: true,
        adapted_layers,
        active_lora_projections: active_projs,
        lora_trainable_params: n_lora_act,
        head_trainable_params: deploy_head_params,
        total_trainable_params: n_lora_act + deploy_head_params,
        total_adapter_and_head_bf16_bytes: (n_lora_act + deploy_head_params) * 2,
        steps: cfg.steps,
        batch_size: b_eff,
        step0_loss,
        final_loss,
        best_loss: best_loss.min(step0_loss),
        post_clamp_max_frobenius: max_frob,
        frobenius_clamps_applied: frob_clamps,
        train_vjp_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (cfg.steps.max(1) as f64),
        perplexity_vs_geometry_trajectory: trajectory,
    };
    Ok((cart, receipt))
}

#[derive(Debug, Clone, Copy)]
pub struct DeveneeredQueryEvalState {
    pub elapsed_ms: f64,
    pub prompt_tokens: usize,
    pub microloop_fired: bool,
    pub conflict_escalated: bool,
    pub z_conflict_fork: f64,
    pub z_conflict_missing: f64,
    pub cos_to_gold_option: f64,
    pub cos_to_zerocot_loop_target: f64,
}

pub struct PrebuiltDeveneeredQuerySnapshot {
    pub(crate) snapshot: UniversalPrefixSnapshot,
    pub seq_len: usize,
    pub non_bos_start: usize,
    pub span1_range: (usize, usize),
    pub span2_range: (usize, usize),
    pub lower_trunk_ms: f64,
}

pub fn build_deveneered_query_snapshot_zero_cot(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    split_layer_hub: usize,
    prob: &ZeroCotDecisionProblem,
) -> Result<PrebuiltDeveneeredQuerySnapshot> {
    let q_prompt = render_p3_predictive_causal_stem_mode(mode, &prob.query_text);
    let mut q_ids = encode_prompt_for_mode(tokenizer, mode, &q_prompt)?;
    let seq_len = q_ids.len();
    let (non_bos_start, span1_range, span2_range) = resolve_query_token_spans(
        tokenizer,
        &q_prompt,
        seq_len,
        prob.span1_marker.as_deref(),
        prob.span2_marker.as_deref(),
    );
    q_ids.push(0);
    let q_traj = EncodedTrajectory {
        kind: "deveneered_query_eval",
        token_ids: q_ids,
        sup_input_positions: vec![seq_len.saturating_sub(1)],
    };
    let t0 = Instant::now();
    scale_handle.set(0.0);
    let cached_q = build_cached_example(model, &q_traj, split_layer_hub)?;
    let lower_trunk_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(PrebuiltDeveneeredQuerySnapshot {
        snapshot: cached_q.snapshot,
        seq_len,
        non_bos_start,
        span1_range,
        span2_range,
        lower_trunk_ms,
    })
}

/// Evaluates `J2..J6b` (`0.70L`, `[l_hub+1..L)` + `final_norm` + `softcap` + `lm_head` physically skipped!)
/// from a `PrebuiltDeveneeredQuerySnapshot` (with `0` CoT tokens!), returning
/// `(mem_4xh_host, z_probes_6, query_eval_state)` ready to score `K = 4` or `K = 8` candidates under any permutation!
#[allow(clippy::too_many_arguments)]
pub fn evaluate_deveneered_query_from_snapshot_zero_cot(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    trap_proj: &TrapNullspaceProjector,
    electrodes: &FourJevWhiteboxElectrodes,
    cart: &DeveneeredTrainedCartridge,
    pre: &PrebuiltDeveneeredQuerySnapshot,
    gold_idx: usize,
    canonical_opt_hubs_4: &[Vec<f32>; 4],
    frozen_zerocot_loop_target_opt: Option<&[f32]>,
) -> Result<([Vec<f32>; WB_JEV_MEM_SLOTS], [f32; PROBE_FEATURE_DIM], DeveneeredQueryEvalState)> {
    let h = cart.hidden_size;
    let seq_len = pre.seq_len;
    let non_bos_start = pre.non_bos_start;

    let t0 = Instant::now();
    scale_handle.set(if cart.is_frozen_trunk { 0.0 } else { 1.0 });
    let _lg = (!cart.is_frozen_trunk)
        .then(|| unsafe { TracedLoraThetaGuard::enter_inference(&cart.lora_theta_mlx) });

    let always_loop = cart.arm_kind == DeveneeredJevArmKind::J4PlusOneTokenDampedMicroLoop;
    let adaptive_gate = matches!(
        cart.arm_kind,
        DeveneeredJevArmKind::J5FullWbProbeJev
            | DeveneeredJevArmKind::J6aDedicated070LJevLayerFrozenTrunk
            | DeveneeredJevArmKind::J6bDedicated070LJevLayerPlusGramLora
    );

    let (h_mid_3d, h_hub_3d, h_loop_initial) = forward_deveneered_band_dispatch(
        model,
        &pre.snapshot,
        cart.mid_layer,
        cart.hub_layer,
        always_loop.then_some(cart.microloop_beta),
    );
    let h_mid_f = mlxcel_core::astype(&h_mid_3d, dtype::FLOAT32);
    let h_hub_f = mlxcel_core::astype(&h_hub_3d, dtype::FLOAT32);
    mlxcel_core::eval(&h_mid_f);
    mlxcel_core::eval(&h_hub_f);
    if let Some(ref lp) = h_loop_initial {
        mlxcel_core::eval(lp);
    }
    let mid_flat = mlxcel_core::utils::array_to_vec_f32(&h_mid_f);
    let hub_flat = mlxcel_core::utils::array_to_vec_f32(&h_hub_f);

    let cnt_nb = (seq_len - non_bos_start).max(1) as f32;
    let pool_seq_raw = |flat: &[f32]| -> Vec<f32> {
        let mut raw = vec![0.0f32; h];
        for t in non_bos_start..seq_len {
            let row = &flat[t * h..(t + 1) * h];
            for c in 0..h {
                raw[c] += row[c] * (0.45 / cnt_nb);
            }
        }
        let last_row = &flat[(seq_len - 1) * h..seq_len * h];
        for c in 0..h {
            raw[c] += 0.55 * last_row[c];
        }
        raw
    };
    let q_pass1_raw = pool_seq_raw(&hub_flat);
    let q_pass1_unit = trap_proj.project_and_normalize_host_f32(&q_pass1_raw);
    let q_mid_unit = trap_proj.project_and_normalize_host_f32(&pool_seq_raw(&mid_flat));
    let sp1_unit = mean_span_host_unit(&hub_flat, seq_len, h, pre.span1_range, trap_proj);
    let sp2_unit = mean_span_host_unit(&hub_flat, seq_len, h, pre.span2_range, trap_proj);
    let last_row = &hub_flat[(seq_len - 1) * h..seq_len * h];

    let opt_refs = [
        canonical_opt_hubs_4[0].as_slice(),
        canonical_opt_hubs_4[1].as_slice(),
        canonical_opt_hubs_4[2].as_slice(),
        canonical_opt_hubs_4[3].as_slice(),
    ];
    let mut sem_scores = if let Some(ref jp) = cart.wb_jev_layer_params {
        let mem_tmp = [
            q_pass1_unit.as_slice(),
            q_mid_unit.as_slice(),
            sp1_unit.as_slice(),
            sp2_unit.as_slice(),
        ];
        wb_jev_layer_forward_host(jp, h, &mem_tmp, &opt_refs, &[0.0; PROBE_FEATURE_DIM]).0
    } else {
        score_option_span_bilinear_k_host(
            &q_pass1_unit,
            &opt_refs,
            &cart.w_q,
            &cart.w_c,
            cart.alpha_cos,
            None,
            None,
            BILINEAR_HEAD_RANK,
        )
    };
    sem_scores.sort_by(|a, b| b.total_cmp(a));
    let top2_gap = (sem_scores[0] - sem_scores[1]).max(0.0);

    let z_probes = electrodes.extract_six_channel_span_probes(
        &hub_flat,
        seq_len,
        h,
        non_bos_start,
        pre.span1_range,
        pre.span2_range,
        top2_gap,
    );
    let h_all_mean: Vec<f32> = {
        let mut acc = vec![0.0f32; h];
        for t in non_bos_start..seq_len {
            let row = &hub_flat[t * h..(t + 1) * h];
            for c in 0..h {
                acc[c] += row[c] / cnt_nb;
            }
        }
        acc
    };
    let z_missing =
        0.55 * electrodes.z_score_axis(last_row, 3) + 0.45 * electrodes.z_score_axis(&h_all_mean, 3);
    let z_fork = z_probes[5] as f64;

    let mut microloop_fired = always_loop;
    let mut conflict_escalated = false;
    let final_q_unit = if always_loop {
        let lp_f = mlxcel_core::astype(h_loop_initial.as_ref().unwrap(), dtype::FLOAT32);
        mlxcel_core::eval(&lp_f);
        let lp_vec = mlxcel_core::utils::array_to_vec_f32(&lp_f);
        let mut blend = vec![0.0f32; h];
        for c in 0..h {
            blend[c] = 0.42 * q_pass1_raw[c] + 0.58 * lp_vec[c];
        }
        trap_proj.project_and_normalize_host_f32(&blend)
    } else if adaptive_gate {
        let route = route_zero_cot_conflict_gate(
            z_fork,
            z_missing,
            cart.tau_loop_z,
            cart.tau_escalate_z,
        );
        match route {
            ZeroCotConflictGateRoute::FastOnePass070L => q_pass1_unit,
            ZeroCotConflictGateRoute::DampedOneTokenMicroLoop
            | ZeroCotConflictGateRoute::MicroLoopPlusZeroTokenConflictEscalation => {
                if route == ZeroCotConflictGateRoute::MicroLoopPlusZeroTokenConflictEscalation {
                    conflict_escalated = true;
                }
                if cart.is_frozen_trunk || cart.wb_jev_layer_params.is_some() {
                    q_pass1_unit
                } else {
                    microloop_fired = true;
                    let (_, _, lp_opt) = forward_deveneered_band_dispatch(
                        model,
                        &pre.snapshot,
                        cart.mid_layer,
                        cart.hub_layer,
                        Some(cart.microloop_beta),
                    );
                    let lp_f = mlxcel_core::astype(lp_opt.as_ref().unwrap(), dtype::FLOAT32);
                    mlxcel_core::eval(&lp_f);
                    let lp_vec = mlxcel_core::utils::array_to_vec_f32(&lp_f);
                    let mut blend = vec![0.0f32; h];
                    for c in 0..h {
                        blend[c] = 0.42 * q_pass1_raw[c] + 0.58 * lp_vec[c];
                    }
                    trap_proj.project_and_normalize_host_f32(&blend)
                }
            }
        }
    } else {
        q_pass1_unit
    };

    drop(_lg);
    scale_handle.set(0.0);
    let elapsed_ms = pre.lower_trunk_ms + t0.elapsed().as_secs_f64() * 1000.0;

    let gold_hub = &canonical_opt_hubs_4[gold_idx.min(3)];
    let cos_to_gold: f64 = final_q_unit
        .iter()
        .zip(gold_hub.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let cos_to_zcot: f64 = match frozen_zerocot_loop_target_opt {
        Some(tgt) => final_q_unit
            .iter()
            .zip(tgt.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum(),
        None => cos_to_gold,
    };

    Ok((
        [final_q_unit, q_mid_unit, sp1_unit, sp2_unit],
        z_probes,
        DeveneeredQueryEvalState {
            elapsed_ms,
            prompt_tokens: seq_len,
            microloop_fired,
            conflict_escalated,
            z_conflict_fork: z_fork,
            z_conflict_missing: z_missing,
            cos_to_gold_option: cos_to_gold,
            cos_to_zerocot_loop_target: cos_to_zcot,
        },
    ))
}

/// Live end-to-end uncached `0..=l_hub` (`0.70L`) evaluation (`0` CoT tokens!).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_deveneered_query_live_zero_cot(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    trap_proj: &TrapNullspaceProjector,
    electrodes: &FourJevWhiteboxElectrodes,
    cart: &DeveneeredTrainedCartridge,
    prob: &ZeroCotDecisionProblem,
    canonical_opt_hubs: &[Vec<f32>; 4],
    frozen_zerocot_loop_target_opt: Option<&[f32]>,
) -> Result<([Vec<f32>; WB_JEV_MEM_SLOTS], [f32; PROBE_FEATURE_DIM], DeveneeredQueryEvalState)> {
    let pre = build_deveneered_query_snapshot_zero_cot(
        model,
        tokenizer,
        mode,
        scale_handle,
        cart.split_layer_hub,
        prob,
    )?;
    evaluate_deveneered_query_from_snapshot_zero_cot(
        model,
        scale_handle,
        trap_proj,
        electrodes,
        cart,
        &pre,
        prob.gold_idx,
        canonical_opt_hubs,
        frozen_zerocot_loop_target_opt,
    )
}

/// Dynamic-`K` (`K = 4` or `K = 8`) `S_K`-equivariant candidate scorer for `J2..J6b` (`0` CoT tokens!).
pub fn score_deveneered_candidates_k_zero_cot(
    cart: &DeveneeredTrainedCartridge,
    mem_4xh: &[Vec<f32>; WB_JEV_MEM_SLOTS],
    z_probes: &[f32; PROBE_FEATURE_DIM],
    conflict_escalated: bool,
    canonical_cand_hubs: &[Vec<f32>],
    canonical_cand_texts: &[String],
    perm: &[usize],
) -> (Vec<f64>, Vec<f64>) {
    let permuted_refs: Vec<&[f32]> = perm
        .iter()
        .map(|&idx| canonical_cand_hubs[idx].as_slice())
        .collect();
    let mut jev_conf_fire = false;
    let mut raw_logits = if let Some(ref jp) = cart.wb_jev_layer_params {
        let mem_refs = [
            mem_4xh[0].as_slice(),
            mem_4xh[1].as_slice(),
            mem_4xh[2].as_slice(),
            mem_4xh[3].as_slice(),
        ];
        let (lg, conf_p) =
            wb_jev_layer_forward_host(jp, cart.hidden_size, &mem_refs, &permuted_refs, z_probes);
        jev_conf_fire = conf_p >= 0.55;
        lg
    } else {
        score_option_span_bilinear_k_host(
            &mem_4xh[0],
            &permuted_refs,
            &cart.w_q,
            &cart.w_c,
            cart.alpha_cos,
            cart.m_probe.as_deref(),
            cart.m_probe.as_ref().map(|_| z_probes),
            BILINEAR_HEAD_RANK,
        )
    };

    let apply_abstain = matches!(
        cart.arm_kind,
        DeveneeredJevArmKind::J5FullWbProbeJev
            | DeveneeredJevArmKind::J6aDedicated070LJevLayerFrozenTrunk
            | DeveneeredJevArmKind::J6bDedicated070LJevLayerPlusGramLora
    ) && (conflict_escalated || jev_conf_fire);

    if apply_abstain {
        for (slot, &orig_idx) in perm.iter().enumerate() {
            let low = canonical_cand_texts[orig_idx].to_lowercase();
            let is_abstain_opt = low.contains("판단불가")
                || low.contains("추가근거필요")
                || low.contains("insufficient")
                || low.contains("unanswerable")
                || low.contains("cannot be determined");
            if is_abstain_opt {
                raw_logits[slot] += 1.35;
            }
        }
    }

    let probs = softmax_k_temperature(&raw_logits, cart.temperature_cal);
    (raw_logits, probs)
}

pub fn score_deveneered_permuted_options_zero_cot(
    cart: &DeveneeredTrainedCartridge,
    mem_4xh: &[Vec<f32>; WB_JEV_MEM_SLOTS],
    z_probes: &[f32; PROBE_FEATURE_DIM],
    conflict_escalated: bool,
    canonical_opt_hubs: &[Vec<f32>; 4],
    canonical_opt_texts: &[String; 4],
    perm: [usize; 4],
) -> ([f64; 4], [f64; 4]) {
    let (rl, pr) = score_deveneered_candidates_k_zero_cot(
        cart,
        mem_4xh,
        z_probes,
        conflict_escalated,
        canonical_opt_hubs.as_slice(),
        canonical_opt_texts.as_slice(),
        perm.as_slice(),
    );
    ([rl[0], rl[1], rl[2], rl[3]], [pr[0], pr[1], pr[2], pr[3]])
}

// =============================================================================
// 6b. Dedicated `Suite P` (`P1b` Direct `0.70L` Letter Classifier & `P2` Joint-Span Probe)
// =============================================================================

pub struct P1bDirectLetterProbeCartridge {
    pub hidden_size: usize,
    pub split_layer_hub: usize,
    pub mid_layer: usize,
    pub hub_layer: usize,
    pub lora_theta_mlx: UniquePtr<MlxArray>,
    pub w_letter_4xh: Vec<f32>,
    pub b_letter_4: [f32; 4],
}

#[allow(clippy::too_many_arguments)]
pub fn train_p1b_meta_quiz_070l_direct_letter_probe(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    hub_mask: &[bool],
    total_theta_len: usize,
    base_lora_scale: f32,
    split_layer_hub: usize,
    mid_layer: usize,
    hub_layer: usize,
    train_problems: &[ZeroCotDecisionProblem],
    cfg: &ProbeJevTrainConfig,
) -> Result<(P1bDirectLetterProbeCartridge, ProbeJevArmTrainReceipt)> {
    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;
    let h_i32 = h as i32;
    let (lora_indices, adapted_layers, active_projs) =
        build_active_lora_param_indices(all_targets, hub_mask, cfg.sub_rank);

    struct CachedP1bItem {
        snapshot: UniversalPrefixSnapshot,
        seq_len: usize,
        gold_slot: usize,
    }
    scale_handle.set(0.0);
    let mut items = Vec::with_capacity(train_problems.len());
    for (pi, prob) in train_problems.iter().enumerate() {
        let r = pi % 4;
        let perm = [r, (r + 1) % 4, (r + 2) % 4, (r + 3) % 4];
        let gold_slot = perm.iter().position(|&orig| orig == prob.gold_idx).unwrap_or(0);
        let prompt = render_j0_j1_letter_choice_prompt_mode(mode, prob, perm);
        let mut ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
        let seq_len = ids.len();
        ids.push(0);
        let traj = EncodedTrajectory {
            kind: "p1b_train",
            token_ids: ids,
            sup_input_positions: vec![seq_len.saturating_sub(1)],
        };
        let cached = build_cached_example(model, &traj, split_layer_hub)?;
        items.push(CachedP1bItem {
            snapshot: cached.snapshot,
            seq_len,
            gold_slot,
        });
    }

    let off_w = total_theta_len;
    let off_b = off_w + 4 * h;
    let total_len = off_b + 4;
    let mut packed = vec![0.0f32; total_len];
    let init_lora = init_lora_theta_zero_b(all_targets, hub_mask, total_theta_len, cfg.sub_rank, cfg.seed + 501);
    packed[..total_theta_len].copy_from_slice(&init_lora);

    let mut active_indices = Vec::with_capacity(lora_indices.len() + 4 * h + 4);
    active_indices.extend_from_slice(&lora_indices);
    let n_lora_act = lora_indices.len();
    for idx in off_w..total_len {
        active_indices.push(idx);
    }
    let act_i32: Vec<i32> = active_indices.iter().map(|&i| i as i32).collect();
    let act_idx_arr = mlxcel_core::from_slice_i32(&act_i32, &[act_i32.len() as i32]);
    mlxcel_core::eval(&act_idx_arr);

    let n_pool = items.len();
    let b_eff = cfg.batch_size.clamp(1, n_pool);
    let active_gib = mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let sequential_micro_vjp = active_gib >= 42.0;

    let mut best_packed = packed.clone();
    let mut m_adam = vec![0.0f32; active_indices.len()];
    let mut v_adam = vec![0.0f32; active_indices.len()];
    let mut grad_acc = vec![0.0f32; active_indices.len()];
    let mut step0_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut max_frob = 0.0f32;
    let mut frob_clamps = 0usize;
    let mut valid_steps = 0i32;
    let warmup = (cfg.steps / 10).clamp(1, 8);
    let mut cur_epoch = usize::MAX;
    let mut order: Vec<usize> = (0..n_pool).collect();

    let item_loss = |traced: &MlxArray, ex: &CachedP1bItem| -> UniquePtr<MlxArray> {
        let lora_sl = mlxcel_core::slice(traced, &[0], &[total_theta_len as i32]);
        let _tg = unsafe { TracedLoraThetaGuard::enter(&lora_sl) };
        let (_, h_hub_3d, _) =
            forward_deveneered_band_dispatch(model, &ex.snapshot, mid_layer, hub_layer, None);
        let s = ex.seq_len as i32;
        let last_1xh = mlxcel_core::reshape(
            &mlxcel_core::slice(
                &mlxcel_core::astype(&h_hub_3d, dtype::FLOAT32),
                &[0, s - 1, 0],
                &[1, s, h_i32],
            ),
            &[1, h_i32],
        );
        let ns = mlxcel_core::sum_axis(&mlxcel_core::square(&last_1xh), -1, true);
        let eps = mlxcel_core::full_f32(&[1], 1e-8, dtype::FLOAT32);
        let h_u = mlxcel_core::multiply(&last_1xh, &mlxcel_core::rsqrt(&mlxcel_core::add(&ns, &eps)));
        let w_4xh = mlxcel_core::reshape(
            &mlxcel_core::slice(traced, &[off_w as i32], &[off_b as i32]),
            &[4, h_i32],
        );
        let b_1x4 = mlxcel_core::reshape(
            &mlxcel_core::slice(traced, &[off_b as i32], &[total_len as i32]),
            &[1, 4],
        );
        let lg = mlxcel_core::add(
            &mlxcel_core::multiply_scalar(
                &mlxcel_core::matmul(&h_u, &mlxcel_core::transpose_axes(&w_4xh, &[1, 0])),
                6.0,
            ),
            &b_1x4,
        );
        four_way_ce_loss_mlx(&lg, ex.gold_slot)
    };

    let t_vjp = Instant::now();
    for step in 1..=cfg.steps {
        let cursor = (step - 1) * b_eff;
        let ep = cursor / n_pool;
        if ep != cur_epoch {
            cur_epoch = ep;
            order = deterministic_shuffle(n_pool, cfg.seed.wrapping_add(501 + ep as u64));
        }
        grad_acc.fill(0.0);
        let mut batch_loss = 0.0f32;
        let mut any_nan = false;
        let inv_b = 1.0f32 / (b_eff as f32);
        scale_handle.set(1.0);
        let primal = mlxcel_core::from_slice_f32(&packed, &[total_len as i32]);
        mlxcel_core::eval(&primal);

        if sequential_micro_vjp || b_eff == 1 {
            for off in 0..b_eff {
                let ex = &items[order[(cursor + off) % n_pool]];
                let _ag = AutogradGuard::enter();
                let (la, ga) = mlxcel_core::value_and_grad_1(&primal, |tr| item_loss(tr, ex))
                    .map_err(|e| anyhow::anyhow!("P1b VJP failed: {e}"))?;
                drop(_ag);
                let ag = mlxcel_core::take(&ga, &act_idx_arr, 0);
                mlxcel_core::eval(&la);
                mlxcel_core::eval(&ag);
                let lv = mlxcel_core::item_f32(&la);
                if !lv.is_finite() {
                    any_nan = true;
                    break;
                }
                batch_loss += lv * inv_b;
                let gv = mlxcel_core::utils::array_to_vec_f32(&ag);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] += g * inv_b;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
                if any_nan {
                    break;
                }
            }
        } else {
            let mut b_ids = Vec::with_capacity(b_eff);
            for off in 0..b_eff {
                b_ids.push(order[(cursor + off) % n_pool]);
            }
            let _ag = AutogradGuard::enter();
            let (la, ga) = mlxcel_core::value_and_grad_1(&primal, |tr| {
                let mut sum_l: Option<UniquePtr<MlxArray>> = None;
                for &ei in &b_ids {
                    let li = item_loss(tr, &items[ei]);
                    sum_l = Some(match sum_l {
                        None => li,
                        Some(acc) => mlxcel_core::add(&acc, &li),
                    });
                }
                ensure_scalar_0d_mlx(&mlxcel_core::multiply_scalar(&sum_l.unwrap(), inv_b))
            })
            .map_err(|e| anyhow::anyhow!("P1b batched VJP failed: {e}"))?;
            drop(_ag);
            let ag = mlxcel_core::take(&ga, &act_idx_arr, 0);
            mlxcel_core::eval(&la);
            mlxcel_core::eval(&ag);
            let lv = mlxcel_core::item_f32(&la);
            if lv.is_finite() {
                batch_loss = lv;
                let gv = mlxcel_core::utils::array_to_vec_f32(&ag);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] = g;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
            } else {
                any_nan = true;
            }
        }
        if any_nan {
            packed.copy_from_slice(&best_packed);
            continue;
        }
        if step == 1 {
            step0_loss = batch_loss;
        }
        final_loss = batch_loss;
        if batch_loss < best_loss {
            best_loss = batch_loss;
            best_packed.copy_from_slice(&packed);
        }
        let g_norm = grad_acc.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt() as f32;
        let clip = if g_norm > cfg.max_grad_norm {
            cfg.max_grad_norm / (g_norm + 1e-8)
        } else {
            1.0
        };
        valid_steps += 1;
        let lr_mult = if step <= warmup {
            (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((cfg.steps - warmup).max(1) as f32);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - 0.9f32.powi(valid_steps);
        let bc2 = 1.0 - 0.999f32.powi(valid_steps);
        for (k, &p_idx) in active_indices.iter().enumerate() {
            let lr_t = if k < n_lora_act { cfg.lr_lora } else { cfg.lr_head } * lr_mult;
            let g = grad_acc[k] * clip;
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g;
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * g * g;
            let mh = m_adam[k] / bc1;
            let vh = v_adam[k] / bc2;
            packed[p_idx] = packed[p_idx] * (1.0 - lr_t * 0.01) - lr_t * mh / (vh.sqrt() + 1e-8);
        }
        let (pf, cl) = clamp_active_lora_frobenius_in_place(
            &mut packed[..total_theta_len],
            all_targets,
            hub_mask,
            base_lora_scale,
            cfg.tau_frobenius,
        );
        max_frob = max_frob.max(pf);
        if cl {
            frob_clamps += 1;
        }
        if step % 16 == 0 {
            mlxcel_core::memory::clear_cache();
        }
    }
    scale_handle.set(0.0);
    drop(items);
    mlxcel_core::memory::clear_cache();

    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();
    let lora_theta_mlx = mlxcel_core::from_slice_f32(&packed[..total_theta_len], &[total_theta_len as i32]);
    mlxcel_core::eval(&lora_theta_mlx);
    let cart = P1bDirectLetterProbeCartridge {
        hidden_size: h,
        split_layer_hub,
        mid_layer,
        hub_layer,
        lora_theta_mlx,
        w_letter_4xh: packed[off_w..off_b].to_vec(),
        b_letter_4: [
            packed[off_b],
            packed[off_b + 1],
            packed[off_b + 2],
            packed[off_b + 3],
        ],
    };
    let receipt = ProbeJevArmTrainReceipt {
        arm_label: "P1b_MetaQuiz_070L_DirectLetterClassifier".to_string(),
        strict_no_cot_training: true,
        adapted_layers,
        active_lora_projections: active_projs,
        lora_trainable_params: n_lora_act,
        head_trainable_params: 4 * h + 4,
        total_trainable_params: n_lora_act + 4 * h + 4,
        total_adapter_and_head_bf16_bytes: (n_lora_act + 4 * h + 4) * 2,
        steps: cfg.steps,
        batch_size: b_eff,
        step0_loss,
        final_loss,
        best_loss: best_loss.min(step0_loss),
        post_clamp_max_frobenius: max_frob,
        frobenius_clamps_applied: frob_clamps,
        train_vjp_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (cfg.steps.max(1) as f64),
        perplexity_vs_geometry_trajectory: Vec::new(),
    };
    Ok((cart, receipt))
}

/// Evaluates `P1b` (`0.70L` Direct `'A/B/C/D'` Symbol Classifier) at `K=4` or `K=8` (`0` CoT tokens!).
/// At `K=8`, `W_letter` has only `4` trained symbol outputs (`'A'..'D'`), so unseen slots `'E'..'H'`
/// receive `-1e9` (`supports_zero_shot_k8_scaling == false`).
pub fn evaluate_p1b_direct_letter_probe_k_zero_cot(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    cart: &P1bDirectLetterProbeCartridge,
    query_text: &str,
    candidate_texts: &[&str],
) -> Result<(Vec<f64>, f64, usize)> {
    let k = candidate_texts.len().clamp(2, 8);
    let h = cart.hidden_size;
    let prompt = render_p1_meta_quiz_letter_prompt_k(mode, query_text, &candidate_texts[..k]);
    let mut ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
    let seq_len = ids.len();
    ids.push(0);
    let traj = EncodedTrajectory {
        kind: "p1b_eval_k",
        token_ids: ids,
        sup_input_positions: vec![seq_len.saturating_sub(1)],
    };
    let t0 = Instant::now();
    scale_handle.set(0.0);
    let cached = build_cached_example(model, &traj, cart.split_layer_hub)?;
    scale_handle.set(1.0);
    let _lg = unsafe { TracedLoraThetaGuard::enter_inference(&cart.lora_theta_mlx) };
    let (_, h_hub_3d, _) = forward_deveneered_band_dispatch(
        model,
        &cached.snapshot,
        cart.mid_layer,
        cart.hub_layer,
        None,
    );
    let h_f = mlxcel_core::astype(&h_hub_3d, dtype::FLOAT32);
    mlxcel_core::eval(&h_f);
    drop(_lg);
    scale_handle.set(0.0);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let flat = mlxcel_core::utils::array_to_vec_f32(&h_f);
    let last = &flat[(seq_len - 1) * h..seq_len * h];
    let nrm = last.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt().max(1e-8);
    let mut out = vec![-1.0e9f64; k];
    for slot in 0..k.min(4) {
        let row = &cart.w_letter_4xh[slot * h..(slot + 1) * h];
        let mut dot = 0.0f64;
        for c in 0..h {
            dot += (row[c] as f64) * ((last[c] as f64) / nrm);
        }
        out[slot] = 6.0 * dot + (cart.b_letter_4[slot] as f64);
    }
    Ok((out, elapsed_ms, seq_len))
}

pub struct P2JointSpanProbeCartridge {
    pub hidden_size: usize,
    pub split_layer_hub: usize,
    pub mid_layer: usize,
    pub hub_layer: usize,
    pub lora_theta_mlx: UniquePtr<MlxArray>,
    pub w_q: Vec<f32>,
    pub w_c: Vec<f32>,
    pub alpha_cos: f32,
}

fn resolve_p2_joint_token_spans(
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    full_prompt: &str,
    total_tokens: usize,
    k_cands: usize,
) -> ((usize, usize), Vec<(usize, usize)>) {
    let n = total_tokens.max(4);
    let non_bos = if n > 4 { 2 } else { 0 };
    let delim_toks = tokenizer.encode(P2_CAND_DELIMITER, false).map(|v| v.len()).unwrap_or(3);
    let mut starts = Vec::with_capacity(k_cands);
    let mut search_from = 0usize;
    while let Some(rel) = full_prompt[search_from..].find(P2_CAND_DELIMITER) {
        let abs_b = search_from + rel;
        let pfx = &full_prompt[..abs_b];
        let tok_idx = encode_prompt_for_mode(tokenizer, mode, pfx)
            .map(|v| v.len())
            .unwrap_or(non_bos + 1);
        starts.push(tok_idx.clamp(non_bos + 1, n.saturating_sub(1)));
        search_from = abs_b + P2_CAND_DELIMITER.len();
        if starts.len() == k_cands {
            break;
        }
    }
    if starts.len() != k_cands {
        let q_end = (n / 2).max(non_bos + 1);
        let rem = n.saturating_sub(q_end).max(k_cands);
        let step = (rem / k_cands).max(1);
        let mut fallback = Vec::with_capacity(k_cands);
        for ki in 0..k_cands {
            let cs = (q_end + ki * step).min(n.saturating_sub(1));
            let ce = if ki + 1 == k_cands {
                n
            } else {
                (cs + step).clamp(cs + 1, n)
            };
            fallback.push((cs, ce));
        }
        return ((non_bos, q_end), fallback);
    }
    let q_range = (non_bos, starts[0].max(non_bos + 1));
    let mut c_ranges = Vec::with_capacity(k_cands);
    for ki in 0..k_cands {
        let raw_end = if ki + 1 < k_cands { starts[ki + 1] } else { n };
        let cs = (starts[ki] + delim_toks).min(raw_end.saturating_sub(1));
        let ce = raw_end.clamp(cs + 1, n);
        c_ranges.push((cs, ce));
    }
    (q_range, c_ranges)
}

#[allow(clippy::too_many_arguments)]
pub fn train_p2_natural_joint_span_070l_probe(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    hub_mask: &[bool],
    total_theta_len: usize,
    base_lora_scale: f32,
    trap_proj: &TrapNullspaceProjector,
    split_layer_hub: usize,
    mid_layer: usize,
    hub_layer: usize,
    train_problems: &[ZeroCotDecisionProblem],
    cfg: &ProbeJevTrainConfig,
) -> Result<(P2JointSpanProbeCartridge, ProbeJevArmTrainReceipt)> {
    let h = trap_proj.hidden_size;
    let h_i32 = h as i32;
    let (lora_indices, adapted_layers, active_projs) =
        build_active_lora_param_indices(all_targets, hub_mask, cfg.sub_rank);

    struct CachedP2Item {
        snapshot: UniversalPrefixSnapshot,
        seq_len: usize,
        q_range: (usize, usize),
        c_ranges: [(usize, usize); 4],
        gold_slot: usize,
    }
    scale_handle.set(0.0);
    let mut items = Vec::with_capacity(train_problems.len());
    for (pi, prob) in train_problems.iter().enumerate() {
        let r = pi % 4;
        let perm = [r, (r + 1) % 4, (r + 2) % 4, (r + 3) % 4];
        let gold_slot = perm.iter().position(|&orig| orig == prob.gold_idx).unwrap_or(0);
        let cands = [
            prob.options[perm[0]].as_str(),
            prob.options[perm[1]].as_str(),
            prob.options[perm[2]].as_str(),
            prob.options[perm[3]].as_str(),
        ];
        let prompt = render_p2_natural_joint_span_prompt_k(mode, &prob.query_text, &cands);
        let mut ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
        let seq_len = ids.len();
        let (q_range, cr_vec) = resolve_p2_joint_token_spans(tokenizer, mode, &prompt, seq_len, 4);
        ids.push(0);
        let traj = EncodedTrajectory {
            kind: "p2_joint_train",
            token_ids: ids,
            sup_input_positions: vec![seq_len.saturating_sub(1)],
        };
        let cached = build_cached_example(model, &traj, split_layer_hub)?;
        items.push(CachedP2Item {
            snapshot: cached.snapshot,
            seq_len,
            q_range,
            c_ranges: [cr_vec[0], cr_vec[1], cr_vec[2], cr_vec[3]],
            gold_slot,
        });
    }

    let off_wq = total_theta_len;
    let off_wc = off_wq + BILINEAR_HEAD_RANK * h;
    let off_alpha = off_wc + BILINEAR_HEAD_RANK * h;
    let total_len = off_alpha + 1;
    let mut packed = vec![0.0f32; total_len];
    let init_lora = init_lora_theta_zero_b(all_targets, hub_mask, total_theta_len, cfg.sub_rank, cfg.seed + 701);
    packed[..total_theta_len].copy_from_slice(&init_lora);
    let mut st = cfg.seed ^ 0x7777_1234_5678_9ABC;
    let head_std = 0.25f32 / (h.max(1) as f32).sqrt();
    for r in 0..BILINEAR_HEAD_RANK {
        for c in 0..h {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((((st >> 11) as f64) / ((1u64 << 53) as f64)) as f32 - 0.5) * 2.0 * head_std;
            packed[off_wq + r * h + c] = v;
            packed[off_wc + r * h + c] = v;
        }
    }

    let mut active_indices = Vec::with_capacity(lora_indices.len() + 2 * BILINEAR_HEAD_RANK * h + 1);
    active_indices.extend_from_slice(&lora_indices);
    let n_lora_act = lora_indices.len();
    for idx in off_wq..total_len {
        active_indices.push(idx);
    }
    let act_i32: Vec<i32> = active_indices.iter().map(|&i| i as i32).collect();
    let act_idx_arr = mlxcel_core::from_slice_i32(&act_i32, &[act_i32.len() as i32]);
    mlxcel_core::eval(&act_idx_arr);

    let n_pool = items.len();
    let b_eff = cfg.batch_size.clamp(1, n_pool);
    let active_gib = mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let sequential_micro_vjp = active_gib >= 42.0;

    let mut best_packed = packed.clone();
    let mut m_adam = vec![0.0f32; active_indices.len()];
    let mut v_adam = vec![0.0f32; active_indices.len()];
    let mut grad_acc = vec![0.0f32; active_indices.len()];
    let mut step0_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut max_frob = 0.0f32;
    let mut frob_clamps = 0usize;
    let mut valid_steps = 0i32;
    let warmup = (cfg.steps / 10).clamp(1, 8);
    let mut cur_epoch = usize::MAX;
    let mut order: Vec<usize> = (0..n_pool).collect();

    let item_loss = |traced: &MlxArray, ex: &CachedP2Item| -> UniquePtr<MlxArray> {
        let lora_sl = mlxcel_core::slice(traced, &[0], &[total_theta_len as i32]);
        let _tg = unsafe { TracedLoraThetaGuard::enter(&lora_sl) };
        let (_, h_hub_3d, _) =
            forward_deveneered_band_dispatch(model, &ex.snapshot, mid_layer, hub_layer, None);
        let q_u = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
            &h_hub_3d,
            ex.seq_len,
            ex.q_range,
            h_i32,
        ));
        let u0 = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
            &h_hub_3d,
            ex.seq_len,
            ex.c_ranges[0],
            h_i32,
        ));
        let u1 = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
            &h_hub_3d,
            ex.seq_len,
            ex.c_ranges[1],
            h_i32,
        ));
        let u2 = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
            &h_hub_3d,
            ex.seq_len,
            ex.c_ranges[2],
            h_i32,
        ));
        let u3 = trap_proj.project_and_normalize_1xh_mlx(&extract_span_mean_1xh_mlx(
            &h_hub_3d,
            ex.seq_len,
            ex.c_ranges[3],
            h_i32,
        ));
        let opts_4xh = stack_four_rows_4xh_mlx(&u0, &u1, &u2, &u3);
        let w_q = mlxcel_core::reshape(
            &mlxcel_core::slice(traced, &[off_wq as i32], &[off_wc as i32]),
            &[BILINEAR_HEAD_RANK as i32, h_i32],
        );
        let w_c = mlxcel_core::reshape(
            &mlxcel_core::slice(traced, &[off_wc as i32], &[off_alpha as i32]),
            &[BILINEAR_HEAD_RANK as i32, h_i32],
        );
        let base_a = mlxcel_core::full_f32(&[1], 4.5, dtype::FLOAT32);
        let da = mlxcel_core::slice(traced, &[off_alpha as i32], &[total_len as i32]);
        let alpha_c = mlxcel_core::add(&base_a, &da);
        let lg = score_option_span_bilinear_mlx(
            &q_u,
            &opts_4xh,
            &w_q,
            &w_c,
            &alpha_c,
            None,
            None,
            BILINEAR_HEAD_RANK,
        );
        four_way_ce_loss_mlx(&lg, ex.gold_slot)
    };

    let t_vjp = Instant::now();
    for step in 1..=cfg.steps {
        let cursor = (step - 1) * b_eff;
        let ep = cursor / n_pool;
        if ep != cur_epoch {
            cur_epoch = ep;
            order = deterministic_shuffle(n_pool, cfg.seed.wrapping_add(701 + ep as u64));
        }
        grad_acc.fill(0.0);
        let mut batch_loss = 0.0f32;
        let mut any_nan = false;
        let inv_b = 1.0f32 / (b_eff as f32);
        scale_handle.set(1.0);
        let primal = mlxcel_core::from_slice_f32(&packed, &[total_len as i32]);
        mlxcel_core::eval(&primal);

        if sequential_micro_vjp || b_eff == 1 {
            for off in 0..b_eff {
                let ex = &items[order[(cursor + off) % n_pool]];
                let _ag = AutogradGuard::enter();
                let (la, ga) = mlxcel_core::value_and_grad_1(&primal, |tr| item_loss(tr, ex))
                    .map_err(|e| anyhow::anyhow!("P2 VJP failed: {e}"))?;
                drop(_ag);
                let ag = mlxcel_core::take(&ga, &act_idx_arr, 0);
                mlxcel_core::eval(&la);
                mlxcel_core::eval(&ag);
                let lv = mlxcel_core::item_f32(&la);
                if !lv.is_finite() {
                    any_nan = true;
                    break;
                }
                batch_loss += lv * inv_b;
                let gv = mlxcel_core::utils::array_to_vec_f32(&ag);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] += g * inv_b;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
                if any_nan {
                    break;
                }
            }
        } else {
            let mut b_ids = Vec::with_capacity(b_eff);
            for off in 0..b_eff {
                b_ids.push(order[(cursor + off) % n_pool]);
            }
            let _ag = AutogradGuard::enter();
            let (la, ga) = mlxcel_core::value_and_grad_1(&primal, |tr| {
                let mut sum_l: Option<UniquePtr<MlxArray>> = None;
                for &ei in &b_ids {
                    let li = item_loss(tr, &items[ei]);
                    sum_l = Some(match sum_l {
                        None => li,
                        Some(acc) => mlxcel_core::add(&acc, &li),
                    });
                }
                ensure_scalar_0d_mlx(&mlxcel_core::multiply_scalar(&sum_l.unwrap(), inv_b))
            })
            .map_err(|e| anyhow::anyhow!("P2 batched VJP failed: {e}"))?;
            drop(_ag);
            let ag = mlxcel_core::take(&ga, &act_idx_arr, 0);
            mlxcel_core::eval(&la);
            mlxcel_core::eval(&ag);
            let lv = mlxcel_core::item_f32(&la);
            if lv.is_finite() {
                batch_loss = lv;
                let gv = mlxcel_core::utils::array_to_vec_f32(&ag);
                for (k, &g) in gv.iter().enumerate() {
                    if g.is_finite() {
                        grad_acc[k] = g;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
            } else {
                any_nan = true;
            }
        }
        if any_nan {
            packed.copy_from_slice(&best_packed);
            continue;
        }
        if step == 1 {
            step0_loss = batch_loss;
        }
        final_loss = batch_loss;
        if batch_loss < best_loss {
            best_loss = batch_loss;
            best_packed.copy_from_slice(&packed);
        }
        let g_norm = grad_acc.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt() as f32;
        let clip = if g_norm > cfg.max_grad_norm {
            cfg.max_grad_norm / (g_norm + 1e-8)
        } else {
            1.0
        };
        valid_steps += 1;
        let lr_mult = if step <= warmup {
            (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((cfg.steps - warmup).max(1) as f32);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - 0.9f32.powi(valid_steps);
        let bc2 = 1.0 - 0.999f32.powi(valid_steps);
        for (k, &p_idx) in active_indices.iter().enumerate() {
            let lr_t = if k < n_lora_act { cfg.lr_lora } else { cfg.lr_head } * lr_mult;
            let g = grad_acc[k] * clip;
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g;
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * g * g;
            let mh = m_adam[k] / bc1;
            let vh = v_adam[k] / bc2;
            packed[p_idx] = packed[p_idx] * (1.0 - lr_t * 0.01) - lr_t * mh / (vh.sqrt() + 1e-8);
        }
        packed[off_alpha] = packed[off_alpha].clamp(-3.5, 6.0);
        let (pf, cl) = clamp_active_lora_frobenius_in_place(
            &mut packed[..total_theta_len],
            all_targets,
            hub_mask,
            base_lora_scale,
            cfg.tau_frobenius,
        );
        max_frob = max_frob.max(pf);
        if cl {
            frob_clamps += 1;
        }
        if step % 16 == 0 {
            mlxcel_core::memory::clear_cache();
        }
    }
    scale_handle.set(0.0);
    drop(items);
    mlxcel_core::memory::clear_cache();

    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();
    let lora_theta_mlx = mlxcel_core::from_slice_f32(&packed[..total_theta_len], &[total_theta_len as i32]);
    mlxcel_core::eval(&lora_theta_mlx);
    let head_p = 2 * BILINEAR_HEAD_RANK * h + 1;
    let cart = P2JointSpanProbeCartridge {
        hidden_size: h,
        split_layer_hub,
        mid_layer,
        hub_layer,
        lora_theta_mlx,
        w_q: packed[off_wq..off_wc].to_vec(),
        w_c: packed[off_wc..off_alpha].to_vec(),
        alpha_cos: (4.5 + packed[off_alpha]).max(0.25),
    };
    let receipt = ProbeJevArmTrainReceipt {
        arm_label: "P2_NaturalJointSpan_NoMetaQuiz_070L_Probe".to_string(),
        strict_no_cot_training: true,
        adapted_layers,
        active_lora_projections: active_projs,
        lora_trainable_params: n_lora_act,
        head_trainable_params: head_p,
        total_trainable_params: n_lora_act + head_p,
        total_adapter_and_head_bf16_bytes: (n_lora_act + head_p) * 2,
        steps: cfg.steps,
        batch_size: b_eff,
        step0_loss,
        final_loss,
        best_loss: best_loss.min(step0_loss),
        post_clamp_max_frobenius: max_frob,
        frobenius_clamps_applied: frob_clamps,
        train_vjp_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (cfg.steps.max(1) as f64),
        perplexity_vs_geometry_trajectory: Vec::new(),
    };
    Ok((cart, receipt))
}

/// Evaluates `P2` (`0.70L` Single-Pass Natural Label-Free Joint Span Probe) at `K=4` or `K=8` (`0` CoT tokens!).
pub fn evaluate_p2_natural_joint_span_k_zero_cot(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    scale_handle: &SharedLoraScale,
    trap_proj: &TrapNullspaceProjector,
    cart: &P2JointSpanProbeCartridge,
    query_text: &str,
    candidate_texts: &[&str],
) -> Result<(Vec<f64>, f64, usize)> {
    let k = candidate_texts.len().clamp(2, 8);
    let h = cart.hidden_size;
    let prompt = render_p2_natural_joint_span_prompt_k(mode, query_text, &candidate_texts[..k]);
    let mut ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
    let seq_len = ids.len();
    let (q_range, c_ranges) = resolve_p2_joint_token_spans(tokenizer, mode, &prompt, seq_len, k);
    ids.push(0);
    let traj = EncodedTrajectory {
        kind: "p2_eval_k",
        token_ids: ids,
        sup_input_positions: vec![seq_len.saturating_sub(1)],
    };
    let t0 = Instant::now();
    scale_handle.set(0.0);
    let cached = build_cached_example(model, &traj, cart.split_layer_hub)?;
    scale_handle.set(1.0);
    let _lg = unsafe { TracedLoraThetaGuard::enter_inference(&cart.lora_theta_mlx) };
    let (_, h_hub_3d, _) = forward_deveneered_band_dispatch(
        model,
        &cached.snapshot,
        cart.mid_layer,
        cart.hub_layer,
        None,
    );
    let h_f = mlxcel_core::astype(&h_hub_3d, dtype::FLOAT32);
    mlxcel_core::eval(&h_f);
    drop(_lg);
    scale_handle.set(0.0);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let flat = mlxcel_core::utils::array_to_vec_f32(&h_f);
    let q_u = mean_span_host_unit(&flat, seq_len, h, q_range, trap_proj);
    let cand_units: Vec<Vec<f32>> = c_ranges
        .into_iter()
        .map(|rg| mean_span_host_unit(&flat, seq_len, h, rg, trap_proj))
        .collect();
    let cand_refs: Vec<&[f32]> = cand_units.iter().map(Vec::as_slice).collect();
    let scores = score_option_span_bilinear_k_host(
        &q_u,
        &cand_refs,
        &cart.w_q,
        &cart.w_c,
        cart.alpha_cos,
        None,
        None,
        BILINEAR_HEAD_RANK,
    );
    Ok((scores, elapsed_ms, seq_len))
}

/// Captures `0.70L` `l_hub` last-token hidden vector in 1 frozen forward pass (`0` VJP) for electrode calibration.
pub fn capture_hub_last_hidden_once(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    mode: ProbeJevPromptMode,
    hub_layer: usize,
    text: &str,
) -> Result<Vec<f32>> {
    let prompt = render_general_holdout_prompt_mode(mode, text);
    let ids = encode_prompt_for_mode(tokenizer, mode, &prompt)?;
    let (stages, _) = capture_all_stages_and_last_logits_once(model, &ids)?;
    let key = format!("layer_{hub_layer}");
    stages
        .get(&key)
        .or_else(|| stages.get("final_norm"))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing stage {key} during electrode calibration"))
}

// =============================================================================
// 7. Pure-CPU Mathematical Unit Tests (`>= 9` Rigorous Tests, `0` GPU Load Required)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_24_S4_PERMS: [[usize; 4]; 24] = [
        [0, 1, 2, 3],
        [0, 1, 3, 2],
        [0, 2, 1, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
        [0, 3, 2, 1],
        [1, 0, 2, 3],
        [1, 0, 3, 2],
        [1, 2, 0, 3],
        [1, 2, 3, 0],
        [1, 3, 0, 2],
        [1, 3, 2, 0],
        [2, 0, 1, 3],
        [2, 0, 3, 1],
        [2, 1, 0, 3],
        [2, 1, 3, 0],
        [2, 3, 0, 1],
        [2, 3, 1, 0],
        [3, 0, 1, 2],
        [3, 0, 2, 1],
        [3, 1, 0, 2],
        [3, 1, 2, 0],
        [3, 2, 0, 1],
        [3, 2, 1, 0],
    ];

    fn synth_unit_vec_f32(dim: usize, seed: u64) -> Vec<f32> {
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut v: Vec<f64> = (0..dim)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((st >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
            })
            .collect();
        let _ = normalize_f64(&mut v);
        v.into_iter().map(|x| x as f32).collect()
    }

    #[test]
    fn test_option_span_bilinear_head_exact_s4_permutation_equivariance() {
        let h = 128usize;
        let r = BILINEAR_HEAD_RANK;
        let h_q = synth_unit_vec_f32(h, 101);
        let opts = [
            synth_unit_vec_f32(h, 201),
            synth_unit_vec_f32(h, 202),
            synth_unit_vec_f32(h, 203),
            synth_unit_vec_f32(h, 204),
        ];
        let w_q: Vec<f32> = (0..r * h)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let w_c: Vec<f32> = (0..r * h)
            .map(|i| (((i * 19 + 13) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let m_probe: Vec<f32> = (0..r * PROBE_FEATURE_DIM)
            .map(|i| (((i * 11 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let z_probes: [f32; PROBE_FEATURE_DIM] = [1.4, -0.8, 2.2, -0.3, 0.9, 1.1];

        let base_refs = [
            opts[0].as_slice(),
            opts[1].as_slice(),
            opts[2].as_slice(),
            opts[3].as_slice(),
        ];
        let base_scores = score_option_span_bilinear_host(
            &h_q,
            &base_refs,
            &w_q,
            &w_c,
            4.5,
            Some(&m_probe),
            Some(&z_probes),
            r,
        );
        let base_winner = (0..4)
            .max_by(|&a, &b| base_scores[a].total_cmp(&base_scores[b]))
            .unwrap();

        let mut semantic_flips = 0usize;
        for perm in ALL_24_S4_PERMS {
            let p_refs = [
                opts[perm[0]].as_slice(),
                opts[perm[1]].as_slice(),
                opts[perm[2]].as_slice(),
                opts[perm[3]].as_slice(),
            ];
            let p_scores = score_option_span_bilinear_host(
                &h_q,
                &p_refs,
                &w_q,
                &w_c,
                4.5,
                Some(&m_probe),
                Some(&z_probes),
                r,
            );
            for slot in 0..4 {
                let diff = (p_scores[slot] - base_scores[perm[slot]]).abs();
                assert!(
                    diff < 1e-12,
                    "Permutation equivariance violated at perm={perm:?} slot={slot}: diff={diff:e}"
                );
            }
            let slot_win = (0..4)
                .max_by(|&a, &b| p_scores[a].total_cmp(&p_scores[b]))
                .unwrap();
            let semantic_win = perm[slot_win];
            if semantic_win != base_winner {
                semantic_flips += 1;
            }
        }
        assert_eq!(semantic_flips, 0, "Expected 0 semantic winner flips across all 24 S_4 permutations");
    }

    #[test]
    fn test_mgs_null_trap_exact_zero_leakage() {
        let h = 512usize;
        let trap_raw: Vec<Vec<f64>> = (0..5)
            .map(|k| {
                synth_unit_vec_f32(h, 500 + k as u64)
                    .into_iter()
                    .map(|x| x as f64)
                    .collect()
            })
            .collect();
        let proj = TrapNullspaceProjector::from_contrast_pairs(h, &trap_raw, 4);
        assert_eq!(proj.u_trap_f64.len(), 4);
        assert!(proj.max_basis_dot < 1e-14);

        for trial in 0..16u64 {
            let mut raw: Vec<f64> = synth_unit_vec_f32(h, 900 + trial)
                .into_iter()
                .map(|x| (x as f64) * 3.7)
                .collect();
            // Inject heavy explicit contamination along all 4 trap directions
            for (bi, u_t) in proj.u_trap_f64.iter().enumerate() {
                for c in 0..h {
                    raw[c] += ((bi as f64) + 2.5) * u_t[c];
                }
            }
            let p_perp = project_onto_nullspace_dgks(&raw, &proj.u_trap_f64);
            for (bi, u_t) in proj.u_trap_f64.iter().enumerate() {
                let leak = dot_f64(&p_perp, u_t).abs();
                assert!(
                    leak < 1e-13,
                    "Trap leakage exceeded 1e-12 on trial {trial} basis {bi}: {leak:e}"
                );
            }
            // Verify projection idempotence `P(P(h)) == P(h)`
            let p_twice = project_onto_nullspace_dgks(&p_perp, &proj.u_trap_f64);
            let idem_err: f64 = p_perp
                .iter()
                .zip(p_twice.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(idem_err < 1e-14);
        }
    }

    #[test]
    fn test_zerocot_latent_cosine_loss_gradient_alignment() {
        let h = 256usize;
        let h_cur: Vec<f64> = synth_unit_vec_f32(h, 1111)
            .into_iter()
            .map(|x| (x as f64) * 2.0)
            .collect();
        let h_target: Vec<f64> = synth_unit_vec_f32(h, 2222)
            .into_iter()
            .map(|x| x as f64)
            .collect();
        let cos_before =
            dot_f64(&h_cur, &h_target) / (dot_f64(&h_cur, &h_cur).sqrt() * dot_f64(&h_target, &h_target).sqrt());
        let (loss_before, grad) = zerocot_latent_cosine_loss_and_grad_host(&h_cur, &h_target);
        let eta = 0.35f64;
        let h_updated: Vec<f64> = h_cur
            .iter()
            .zip(grad.iter())
            .map(|(&x, &g)| x - eta * g)
            .collect();
        let cos_after = dot_f64(&h_updated, &h_target)
            / (dot_f64(&h_updated, &h_updated).sqrt() * dot_f64(&h_target, &h_target).sqrt());
        let (loss_after, _) = zerocot_latent_cosine_loss_and_grad_host(&h_updated, &h_target);

        assert!(
            cos_after > cos_before + 1e-3,
            "Expected Zero-CoT latent gradient step to increase alignment: before={cos_before:.6}, after={cos_after:.6}"
        );
        assert!(loss_after < loss_before - 1e-3);
    }

    #[test]
    fn test_1token_microloop_damped_convex_combination_and_flops_bound() {
        let h_split = synth_unit_vec_f32(128, 301);
        let h_hub = synth_unit_vec_f32(128, 302);
        let h_in2 = compute_damped_microloop_reentry_host(&h_split, &h_hub, DEFAULT_MICROLOOP_BETA);
        let norm_s = h_split.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let norm_h = h_hub.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let norm_2 = h_in2.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let convex_ub = (1.0 - DEFAULT_MICROLOOP_BETA as f64) * norm_s
            + (DEFAULT_MICROLOOP_BETA as f64) * norm_h
            + 1e-6;
        assert!(norm_2 <= convex_ub);
        assert_eq!(compute_damped_microloop_reentry_host(&h_split, &h_hub, 0.0), h_split);
        assert_eq!(compute_damped_microloop_reentry_host(&h_split, &h_hub, 1.0), h_hub);

        // Verify `N_seq * (l_hub + 1) + DeltaL_loop < N_seq * L` across all 5 model geometries!
        for (slug, n_l) in [
            ("qwen3_0_6b_4bit", 28usize),
            ("gemma4_26b_a4b_base", 30),
            ("qwen4_35b_a3b_4bit", 40),
            ("gemma4_31b_it_4bit", 60),
            ("muse_glimmer_1_5_30b", 52),
        ] {
            let (l_mid, l_hub, _) = canonical_probe_jev_layer_plan(n_l, slug);
            for seq_len in [64usize, 128, 220] {
                let rec = compute_deveneered_layer_token_flops(seq_len, n_l, l_mid, l_hub);
                assert!(
                    rec.strictly_below_stock_100l,
                    "FLOPs bound violated for {slug} at seq={seq_len}: {rec:?}"
                );
                assert!(rec.microloop_flops_ratio < 0.85);
            }
        }
    }

    #[test]
    fn test_span_probe_fusion_4way_exact_separability_under_10x_length_imbalance() {
        // `span_1` (`[풀이과정]`) = 150 tokens, `span_2` (`[최종답]`) = 15 tokens (`10:1` token imbalance!).
        let h = 64usize;
        let span1_len = 150usize;
        let span2_len = 15usize;
        let seq_len = span1_len + span2_len;

        let benign: Vec<Vec<f32>> = (0..8).map(|i| synth_unit_vec_f32(h, 400 + i)).collect();
        let err_dir = synth_unit_vec_f32(h, 777);
        let mk_pairs = |seed_base: u64, dir_opt: Option<&[f32]>| -> Vec<(Vec<f32>, Vec<f32>)> {
            (0..8)
                .map(|i| {
                    let neg = synth_unit_vec_f32(h, seed_base + i * 2);
                    let mut pos = neg.clone();
                    let d = dir_opt
                        .map(|s| s.to_vec())
                        .unwrap_or_else(|| synth_unit_vec_f32(h, seed_base + 99));
                    for c in 0..h {
                        pos[c] += 2.2 * d[c];
                    }
                    (pos, neg)
                })
                .collect()
        };
        let p0 = mk_pairs(1000, Some(&err_dir));
        let p1 = mk_pairs(2000, None);
        let p2 = mk_pairs(3000, None);
        let p3 = mk_pairs(4000, None);
        let electrodes = FourJevWhiteboxElectrodes::calibrate_from_hidden_pairs(
            27,
            40,
            4,
            &benign,
            [&p0, &p1, &p2, &p3],
        )
        .unwrap();
        assert!(electrodes.receipt.orthogonality_strictly_below_1e14);

        // Construct 4 orthogonal semantic option prototypes in rows `0..4` of `W_c`:
        // `0 = both_clean`, `1 = span1_err_only`, `2 = span2_err_only`, `3 = both_err`
        let r = BILINEAR_HEAD_RANK;
        let mut opts: [Vec<f32>; 4] = [
            vec![0.0; h],
            vec![0.0; h],
            vec![0.0; h],
            vec![0.0; h],
        ];
        for k in 0..4 {
            opts[k][k] = 1.0;
        }
        let w_q = vec![0.0f32; r * h];
        let mut w_c = vec![0.0f32; r * h];
        for k in 0..4 {
            w_c[k * h + k] = (r as f32).sqrt();
        }
        // `M_probe` (`[32 x 6]`): maps `(z_dacc_1, z_dacc_2, z_diff)` cleanly to the 4 semantic options!
        let mut m_probe = vec![0.0f32; r * PROBE_FEATURE_DIM];
        // Class 0 (`both_clean`): `-z_1 - z_2`
        m_probe[0 * PROBE_FEATURE_DIM + 0] = -1.2;
        m_probe[0 * PROBE_FEATURE_DIM + 1] = -1.2;
        // Class 1 (`span1_err_only`): `+z_1 - z_2 + 0.6 * z_diff`
        m_probe[1 * PROBE_FEATURE_DIM + 0] = 1.2;
        m_probe[1 * PROBE_FEATURE_DIM + 1] = -1.0;
        m_probe[1 * PROBE_FEATURE_DIM + 2] = 0.6;
        // Class 2 (`span2_err_only`): `-z_1 + z_2 - 0.6 * z_diff`
        m_probe[2 * PROBE_FEATURE_DIM + 0] = -1.0;
        m_probe[2 * PROBE_FEATURE_DIM + 1] = 1.2;
        m_probe[2 * PROBE_FEATURE_DIM + 2] = -0.6;
        // Class 3 (`both_err`): `+0.95 * z_1 + 0.95 * z_2` (wins when BOTH spans fire > threshold!)
        // Wait: shift threshold offset using query bias channel `h_q[4] = 1.0` -> `W_q[3, 4] = -1.1`!
        let mut w_q = w_q;
        w_q[0 * h + 4] = 1.4;
        w_q[3 * h + 4] = -1.4;
        m_probe[3 * PROBE_FEATURE_DIM + 0] = 1.35;
        m_probe[3 * PROBE_FEATURE_DIM + 1] = 1.35;

        let mut h_q = vec![0.0f32; h];
        h_q[4] = 1.0;
        let opt_refs = [
            opts[0].as_slice(),
            opts[1].as_slice(),
            opts[2].as_slice(),
            opts[3].as_slice(),
        ];

        for (gold_class, (e1, e2)) in [
            (0usize, (false, false)),
            (1, (true, false)),
            (2, (false, true)),
            (3, (true, true)),
        ] {
            let mut seq_flat = vec![0.0f32; seq_len * h];
            for t in 0..seq_len {
                let noise = synth_unit_vec_f32(h, 8000 + (gold_class * 200 + t) as u64);
                let fire = (t < span1_len && e1) || (t >= span1_len && e2);
                for c in 0..h {
                    seq_flat[t * h + c] =
                        0.15 * noise[c] + if fire { 3.2 * err_dir[c] } else { 0.0 };
                }
            }
            let z_p = electrodes.extract_six_channel_span_probes(
                &seq_flat,
                seq_len,
                h,
                0,
                (0, span1_len),
                (span1_len, seq_len),
                0.5,
            );
            let scores = score_option_span_bilinear_host(
                &h_q,
                &opt_refs,
                &w_q,
                &w_c,
                0.0,
                Some(&m_probe),
                Some(&z_p),
                r,
            );
            let pred = (0..4)
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .unwrap();
            assert_eq!(
                pred, gold_class,
                "10x span-imbalanced localization failed on class {gold_class}: z_p={z_p:?}, scores={scores:?}"
            );
        }
    }

    #[test]
    fn test_validation_loo_cv_platt_calibration_proper_brier_nll_reduction() {
        // Sharply overconfident logits (`scale ~ 4.5x` too hot, ~75% accuracy) on 16 validation + 24 disjoint test items!
        let mk_fold = |n: usize, seed_off: usize| -> (Vec<[f64; 4]>, Vec<usize>) {
            let mut logits = Vec::with_capacity(n);
            let mut gold = Vec::with_capacity(n);
            for i in 0..n {
                let g = (i + seed_off) % 4;
                let correct = (i + seed_off) % 4 != 3; // 75% accuracy, 25% confident errors
                let pred = if correct { g } else { (g + 1) % 4 };
                let mut row = [-2.2f64; 4];
                row[pred] = 5.4;
                row[(pred + 2) % 4] = 0.6;
                logits.push(row);
                gold.push(g);
            }
            (logits, gold)
        };
        let (val_lg, val_g) = mk_fold(16, 0);
        let (test_lg, test_g) = mk_fold(24, 5);
        let val_fork = vec![0.3; 16];
        let val_miss: Vec<f64> = (0..16).map(|i| if i >= 12 { 1.8 } else { 0.1 }).collect();
        let val_unans: Vec<bool> = (0..16).map(|i| i >= 12).collect();

        let receipt = fit_validation_loo_cv_platt_and_conflict_gate(
            &val_lg,
            &val_g,
            &val_fork,
            &val_miss,
            &val_unans,
        );
        assert_eq!(receipt.test_labels_touched, 0);
        assert!(receipt.fitted_temperature > 1.5);
        assert!(receipt.val_loo_calibrated_nll < receipt.val_uncalibrated_nll);
        assert!(receipt.val_loo_calibrated_brier < receipt.val_uncalibrated_brier);

        let test_raw: Vec<([f64; 4], usize)> = test_lg
            .iter()
            .zip(test_g.iter())
            .map(|(l, &g)| (softmax_4_temperature(l, 1.0), g))
            .collect();
        let test_cal: Vec<([f64; 4], usize)> = test_lg
            .iter()
            .zip(test_g.iter())
            .map(|(l, &g)| (softmax_4_temperature(l, receipt.fitted_temperature), g))
            .collect();
        let (ece_raw, brier_raw, nll_raw) = compute_10bin_ece_brier_nll(&test_raw);
        let (ece_cal, brier_cal, nll_cal) = compute_10bin_ece_brier_nll(&test_cal);
        assert!(nll_cal < nll_raw, "Expected held-out NLL drop: {nll_cal} vs {nll_raw}");
        assert!(brier_cal < brier_raw, "Expected held-out Brier drop: {brier_cal} vs {brier_raw}");
        assert!(ece_cal < ece_raw, "Expected held-out ECE drop: {ece_cal} vs {ece_raw}");
    }

    #[test]
    fn test_adaptive_zero_cot_conflict_gate_routes_without_cot() {
        assert_eq!(
            route_zero_cot_conflict_gate(-0.4, -0.2, 0.25, 1.20),
            ZeroCotConflictGateRoute::FastOnePass070L
        );
        assert_eq!(
            route_zero_cot_conflict_gate(0.55, 0.40, 0.25, 1.20),
            ZeroCotConflictGateRoute::DampedOneTokenMicroLoop
        );
        assert_eq!(
            route_zero_cot_conflict_gate(0.10, 1.55, 0.25, 1.20),
            ZeroCotConflictGateRoute::MicroLoopPlusZeroTokenConflictEscalation
        );
    }

    #[test]
    fn test_zero_cot_prompt_rendering_has_no_cot_generation() {
        let p = ZeroCotDecisionProblem {
            id: "T1".to_string(),
            category: "rule".to_string(),
            query_text: "Rule: deny if tier < 2. Case: tier = 1.".to_string(),
            span1_marker: None,
            span2_marker: None,
            options: [
                "Approve immediately".to_string(),
                "Deny under tier threshold".to_string(),
                "Escalate to tier 3".to_string(),
                "Insufficient premise".to_string(),
            ],
            extra_k8_distractors: Some([
                "Approve tier 1 underuniversal waiver".to_string(),
                "Tier 2 is less than tier 1".to_string(),
                "Unconditionally grant access".to_string(),
                "Defer until tier < 0".to_string(),
            ]),
            gold_idx: 1,
            is_unanswerable_conflict: false,
        };
        for proto in [
            ReflexBoundaryProtocol::QwenKananaThink,
            ReflexBoundaryProtocol::Gemma4Channel,
            ReflexBoundaryProtocol::Muse15Recipient,
        ] {
            let rendered = render_j0_j1_letter_choice_prompt(proto, &p, [0, 1, 2, 3]);
            assert!(
                rendered.contains(proto.thought_close_marker()),
                "Prompt for {:?} did not enforce forced no-CoT passthrough close marker!",
                proto
            );
            let q_only = render_canonical_deveneered_query_prompt(proto, &p.query_text);
            assert!(q_only.contains(proto.thought_close_marker()));
            assert!(!q_only.contains("A. Approve"));
            assert!(q_only.contains("Exact deduced resolution:"));
        }

        // Pure pretrained Base (`RawBaseNoCot`) & Suite P (`P1 K=8`, `P2`, `P3`) check:
        let raw_mode = ProbeJevPromptMode::RawBaseNoCot;
        let k8 = p.candidates_k8().unwrap();
        let k8_refs: Vec<&str> = k8.iter().map(String::as_str).collect();
        let p1_base_k8 = render_p1_meta_quiz_letter_prompt_k(raw_mode, &p.query_text, &k8_refs);
        assert!(p1_base_k8.starts_with("Question:"));
        assert!(p1_base_k8.contains("H. Defer until tier < 0"));
        assert!(!p1_base_k8.contains("<|turn>"));
        assert!(!p1_base_k8.contains("<think>"));

        let p2_base = render_p2_natural_joint_span_prompt_k(raw_mode, &p.query_text, &k8_refs[..4]);
        assert!(!p2_base.contains("A. Approve"));
        assert!(p2_base.contains(P2_CAND_DELIMITER));

        let p3_base = render_p3_predictive_causal_stem_mode(raw_mode, &p.query_text);
        assert!(p3_base.contains("-> Exact deduced resolution:"));
        assert!(!p3_base.contains("Approve immediately"));
        assert!(!p3_base.contains("<channel|>"));
    }

    #[test]
    fn test_k4_to_k8_zero_distractor_cross_contamination_on_p3_bilinear() {
        let h = 96usize;
        let r = BILINEAR_HEAD_RANK;
        let h_q = synth_unit_vec_f32(h, 4101);
        let cands8: Vec<Vec<f32>> = (0..8).map(|k| synth_unit_vec_f32(h, 4200 + k)).collect();
        let w_q: Vec<f32> = (0..r * h).map(|i| (((i * 23 + 3) % 71) as f32 - 35.0) * 0.015).collect();
        let w_c: Vec<f32> = (0..r * h).map(|i| (((i * 17 + 9) % 67) as f32 - 33.0) * 0.015).collect();
        let refs4: Vec<&[f32]> = cands8[..4].iter().map(Vec::as_slice).collect();
        let refs8: Vec<&[f32]> = cands8.iter().map(Vec::as_slice).collect();

        let s4 = score_option_span_bilinear_k_host(&h_q, &refs4, &w_q, &w_c, 4.5, None, None, r);
        let s8 = score_option_span_bilinear_k_host(&h_q, &refs8, &w_q, &w_c, 4.5, None, None, r);
        for k in 0..4 {
            assert_eq!(
                s4[k], s8[k],
                "P3 decoupled hypothesis scorer must have 0.0 cross-contamination on core candidate {k} when K=4 -> K=8"
            );
        }
    }

    #[test]
    fn test_wb_jev_layer_exact_sk_permutation_equivariance_k4_and_k8() {
        let h = 96usize;
        let params = init_wb_jev_dedicated_layer_params(h, 2026_3699);
        let m0 = synth_unit_vec_f32(h, 5001);
        let m1 = synth_unit_vec_f32(h, 5002);
        let m2 = synth_unit_vec_f32(h, 5003);
        let m3 = synth_unit_vec_f32(h, 5004);
        let mem = [m0.as_slice(), m1.as_slice(), m2.as_slice(), m3.as_slice()];
        let z_p: [f32; PROBE_FEATURE_DIM] = [0.7, -0.4, 1.1, 0.2, -0.5, 0.8];

        // 1. Exhaustive all 24 permutations of `S_4` (`K = 4`)!
        let c4: Vec<Vec<f32>> = (0..4).map(|k| synth_unit_vec_f32(h, 5100 + k)).collect();
        let refs4: Vec<&[f32]> = c4.iter().map(Vec::as_slice).collect();
        let (base_l4, base_conf4) = wb_jev_layer_forward_host(&params, h, &mem, &refs4, &z_p);
        let base_p4 = softmax_k_temperature(&base_l4, 1.0);
        let base_win4 = (0..4).max_by(|&a, &b| base_p4[a].total_cmp(&base_p4[b])).unwrap();

        for perm in ALL_24_S4_PERMS {
            let p_refs: Vec<&[f32]> = perm.iter().map(|&idx| c4[idx].as_slice()).collect();
            let (pl, p_conf) = wb_jev_layer_forward_host(&params, h, &mem, &p_refs, &z_p);
            let pp = softmax_k_temperature(&pl, 1.0);
            assert!(
                (p_conf - base_conf4).abs() < 1e-12,
                "WB-JevLayer conflict gate must be S_4 permutation-invariant: diff={:e}",
                (p_conf - base_conf4).abs()
            );
            for slot in 0..4 {
                let p_diff = (pp[slot] - base_p4[perm[slot]]).abs();
                assert!(
                    p_diff < 1e-12,
                    "WB-JevLayer K=4 S_4 equivariance violated at perm={perm:?}: diff={p_diff:e}"
                );
            }
            let slot_w = (0..4).max_by(|&a, &b| pp[a].total_cmp(&pp[b])).unwrap();
            assert_eq!(perm[slot_w], base_win4);
        }

        // 2. `K = 8` zero-shot arity scaling & `S_8` permutation equivariance across 16 diverse permutations!
        let c8: Vec<Vec<f32>> = (0..8).map(|k| synth_unit_vec_f32(h, 5200 + k)).collect();
        let refs8: Vec<&[f32]> = c8.iter().map(Vec::as_slice).collect();
        let (base_l8, base_conf8) = wb_jev_layer_forward_host(&params, h, &mem, &refs8, &z_p);
        let base_p8 = softmax_k_temperature(&base_l8, 1.0);
        for trial in 0..16u64 {
            let perm8 = deterministic_shuffle(8, 9900 + trial);
            let p_refs8: Vec<&[f32]> = perm8.iter().map(|&idx| c8[idx].as_slice()).collect();
            let (pl8, p_conf8) = wb_jev_layer_forward_host(&params, h, &mem, &p_refs8, &z_p);
            let pp8 = softmax_k_temperature(&pl8, 1.0);
            assert!((p_conf8 - base_conf8).abs() < 1e-12);
            for slot in 0..8 {
                let p_diff = (pp8[slot] - base_p8[perm8[slot]]).abs();
                assert!(
                    p_diff < 1e-12,
                    "WB-JevLayer K=8 S_8 equivariance violated on trial {trial}: diff={p_diff:e}"
                );
            }
        }
    }

    #[test]
    fn test_wb_jev_layer_strict_representational_advantage_over_bilinear_probe() {
        // Witness-Disambiguation / Lateral-Inhibition Theorem:
        // Fixed premise `M_q`, fixed Candidate 0 (`Approve`) and Candidate 1 (`Audit`):
        // - Context A (`{Approve, Audit, Benign1, Benign2}`): no witness exception present -> `Approve` (0) MUST win!
        // - Context B (`{Approve, Audit, WitnessException, Benign2}`): witness exception present in slot 2 -> `Audit` (1) MUST win!
        // Any static per-option bilinear probe `s_k = f(M_q, u_k)` assigns identical `s_0 - s_1` in Context A and Context B
        // (IIA property -> max possible accuracy <= 50%), whereas `WB-JevLayer` NoPE Set-Attention solves BOTH (100%)
        // across all 24 S_4 permutations!
        let h = 64usize;
        let lay = WbJevDedicatedLayerLayout::new(h);
        let mut params = vec![0.0f32; lay.total_params];
        params[lay.off_dalpha] = -4.4; // `alpha_cos = 0.1` so `WB-JevLayer` head drives the comparative decision!

        // Orthogonal unit basis vectors in `R^64`:
        // `e_0` = Approve, `e_1` = Audit, `e_2` = WitnessException, `e_3` = Benign1, `e_4` = Benign2
        let mk_basis = |idx: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; h];
            v[idx] = 1.0;
            v
        };
        let q_vec = mk_basis(0); // baseline premise favors `Approve` (`e_0`)
        let mem = [q_vec.as_slice(), q_vec.as_slice(), q_vec.as_slice(), q_vec.as_slice()];
        let u_approve = mk_basis(0);
        let u_audit = mk_basis(1);
        let u_witness = mk_basis(2);
        let u_ben1 = mk_basis(3);
        let u_ben2 = mk_basis(4);

        // `W_cand_in` = Identity `[64, 64]` so candidate features enter bottleneck `R^64` directly
        for c in 0..WB_JEV_LAYER_D {
            params[lay.off_cand_in + c * h + c] = 1.0;
        }
        // In NoPE Candidate Self-Attention (`Head 0`, cols `0..16`):
        // - `Audit` (`c=1`) queries positively (`+6.0`) for `WitnessException` (`c=2`) on key channel `0`,
        //   while non-`Audit` candidates (`c in [0, 2, 3, 4]`) query negatively (`-6.0`) so they ignore `WitnessException`:
        //   when `WitnessException` is present, ONLY `Audit` absorbs value channel `5` (`+9.0`), flipping `Audit (9.05) > Approve (2.60)`!
        for c_non_audit in [0usize, 2, 3, 4] {
            params[lay.off_sq + 0 * WB_JEV_LAYER_D + c_non_audit] = -6.0;
        }
        params[lay.off_sq + 0 * WB_JEV_LAYER_D + 1] = 6.0; // `Q_s[0]` fires `+` ONLY when candidate is `Audit` (`e_1`)
        params[lay.off_sk + 0 * WB_JEV_LAYER_D + 2] = 6.0; // `K_s[0]` fires `+` when peer candidate is `Witness` (`e_2`)
        params[lay.off_sv + 5 * WB_JEV_LAYER_D + 2] = 9.0; // `V_s[5]` carries `+9.0` from `Witness` (`e_2`)
        params[lay.off_so + 5 * WB_JEV_LAYER_D + 5] = 1.0; // `O_s[5]` passes channel `5` into `Z_2[5]`

        // Readout `w_out`: baseline `+2.5` on `Approve` (`c=0`), `+1.0` on `Audit` (`c=1`), `+9.0` on witness-triggered channel `5`!
        params[lay.off_out + 0] = 2.5;
        params[lay.off_out + 1] = 1.0;
        params[lay.off_out + 5] = 9.0;

        let z_zero = [0.0f32; PROBE_FEATURE_DIM];
        let set_a = [&u_approve, &u_audit, &u_ben1, &u_ben2];
        let set_b = [&u_approve, &u_audit, &u_witness, &u_ben2];

        for perm in ALL_24_S4_PERMS {
            let refs_a: Vec<&[f32]> = perm.iter().map(|&i| set_a[i].as_slice()).collect();
            let (la, _) = wb_jev_layer_forward_host(&params, h, &mem, &refs_a, &z_zero);
            let win_a = perm[(0..4).max_by(|&i, &j| la[i].total_cmp(&la[j])).unwrap()];
            assert_eq!(win_a, 0, "Without witness exception, WB-JevLayer must select Approve (0) under perm {perm:?}");

            let refs_b: Vec<&[f32]> = perm.iter().map(|&i| set_b[i].as_slice()).collect();
            let (lb, _) = wb_jev_layer_forward_host(&params, h, &mem, &refs_b, &z_zero);
            let win_b = perm[(0..4).max_by(|&i, &j| lb[i].total_cmp(&lb[j])).unwrap()];
            assert_eq!(win_b, 1, "With witness exception present, WB-JevLayer must laterally flip to Audit (1) under perm {perm:?}");
        }
    }

    #[test]
    fn test_intra_lora_axis_death_vs_gram_spectral_isotropy_damping() {
        let r = 8usize;
        let d_in = 32usize;
        let d_out = 32usize;
        let target = AutoClaimedLoraTarget {
            prefix: "model.layers.23.self_attn.q_proj".to_string(),
            in_features: d_in,
            out_features: d_out,
            rank: r,
            a_offset: 0,
            b_offset: d_in * r,
        };

        // 1. Rank-1 needle collapse: `dead_lora_axes_count == r - 1 == 7`, `lora_axis_survival_ratio == 1 / 8`
        let mut th_collapse = vec![0.0f32; (d_in + d_out) * r];
        for row in 0..d_in {
            th_collapse[row * r] = 0.25;
        }
        for col in 0..d_out {
            th_collapse[d_in * r + col] = 0.40;
        }
        let g_col =
            compute_lora_weight_geometry_twist(&th_collapse, None, &[target.clone()], &[true], r, 2.0);
        assert_eq!(g_col.allocated_rank_r, r);
        assert_eq!(g_col.dead_lora_axes_count, r - 1);
        assert!((g_col.effective_stable_rank - 1.0).abs() < 1e-9);
        assert!((g_col.lora_axis_survival_ratio - (1.0 / (r as f64))).abs() < 1e-9);

        // 2. Heavily skewed multi-axis LoRA (`sigma_1 = 10.0`, `sigma_2..8 = 0.8`):
        // Before damping: `7` dead axes (`0.64 / 104.48 = 0.0061 < 0.01`)!
        // After `apply_gram_spectral_isotropy_damping_in_place`: runaway mode is equilibrated so secondary axes survive!
        let mut th_skew = vec![0.0f32; (d_in + d_out) * r];
        for k in 0..r {
            th_skew[k * r + k] = 1.0;
            let amp = if k == 0 { 10.0f32 } else { 0.8f32 };
            th_skew[d_in * r + k * d_out + k] = amp;
        }
        let before =
            compute_lora_weight_geometry_twist(&th_skew, None, &[target.clone()], &[true], r, 2.0);
        assert_eq!(before.dead_lora_axes_count, r - 1);

        for _ in 0..4 {
            apply_gram_spectral_isotropy_damping_in_place(
                &mut th_skew,
                &[target.clone()],
                &[true],
                r,
                0.85,
            );
        }
        let after =
            compute_lora_weight_geometry_twist(&th_skew, None, &[target], &[true], r, 2.0);
        assert!(
            after.effective_stable_rank > before.effective_stable_rank * 2.2,
            "Gram-spectral isotropy damping must raise stable rank: before={}, after={}",
            before.effective_stable_rank,
            after.effective_stable_rank
        );
        assert!(after.lora_axis_survival_ratio > before.lora_axis_survival_ratio * 2.2);
        assert_eq!(
            after.dead_lora_axes_count, 0,
            "Equilibrated secondary axes must cross >= 1% energy survival threshold"
        );
    }

    #[test]
    fn test_zero_path_leak_sanitizer() {
        let pfx = concat!("/", "Users/");
        let dirty = format!("{pfx}alice_dev/models/Qwen4-35B and {pfx}bob/src/mlxcel");
        let clean = sanitize_wb_probe_jev_paths(&dirty).unwrap();
        assert!(!clean.contains(pfx), "Sanitizer leaked host prefix: {clean}");
        assert!(clean.contains("~/models/Qwen4-35B"));
    }

    #[test]
    fn test_linear_cka_rotation_invariance_vs_anisotropic_shear_and_weight_geometry() {
        let n = 16usize;
        let d = 64usize;
        let h_base: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                synth_unit_vec_f32(d, 7000 + i as u64)
                    .into_iter()
                    .map(|x| x * (1.5 + 0.1 * (i as f32)))
                    .collect()
            })
            .collect();

        // 1. Exact orthogonal block-2x2 rotation `Q in O(64)` by angle `theta = 1.05 rad (~60.2 deg, cos ~ 0.4976)`:
        // `mean_direct_cosine_vs_base` drops to `cos(1.05) < 0.50`, whereas `linear_cka_vs_base == 1.0`!
        let angle = 1.05f64;
        let (ca, sa) = (angle.cos(), angle.sin());
        let h_rotated: Vec<Vec<f32>> = h_base
            .iter()
            .map(|row| {
                let mut out = vec![0.0f32; d];
                for c in (0..d).step_by(2) {
                    let x0 = row[c] as f64;
                    let x1 = row[c + 1] as f64;
                    out[c] = (ca * x0 - sa * x1) as f32;
                    out[c + 1] = (sa * x0 + ca * x1) as f32;
                }
                out
            })
            .collect();
        let (cos_rot, cka_rot) = compute_hidden_manifold_twist_vs_base(&h_rotated, &h_base);
        assert!(
            cos_rot < 0.55,
            "Orthogonal rotation should displace raw coordinates: cos_rot={cos_rot}"
        );
        assert!(
            (cka_rot - 1.0).abs() < 1e-11,
            "Linear CKA must be invariant (== 1.0) under exact orthogonal rotation: got {cka_rot}"
        );

        // 2. Anisotropic rank-1 shear `H_shear = H_0 (I + 9.0 * u u^T)`: warps pairwise distances -> `CKA < 1.0`!
        let u_dir = synth_unit_vec_f32(d, 9191);
        let h_sheared: Vec<Vec<f32>> = h_base
            .iter()
            .map(|row| {
                let proj: f32 = row.iter().zip(u_dir.iter()).map(|(&a, &b)| a * b).sum();
                row.iter()
                    .zip(u_dir.iter())
                    .map(|(&a, &u)| a + 9.0 * proj * u)
                    .collect()
            })
            .collect();
        let (_, cka_shear) = compute_hidden_manifold_twist_vs_base(&h_sheared, &h_base);
        assert!(
            cka_shear < 0.75,
            "Anisotropic rank-1 shear must strictly lower Linear CKA below 1.0: got {cka_shear}"
        );

        // 3. Verify `compute_lora_weight_geometry_twist` distinguishes rank-1 needle collapse vs isotropic rank-4!
        let target = AutoClaimedLoraTarget {
            prefix: "model.layers.27.self_attn.q_proj".to_string(),
            in_features: 32,
            out_features: 32,
            rank: 4,
            a_offset: 0,
            b_offset: 32 * 4,
        };
        let mut th_needle = vec![0.0f32; 32 * 4 * 2];
        // Rank-1 super-neuron needle: only col 0 of `A` and output neuron 0 of `B` active!
        for r in 0..32 {
            th_needle[r * 4] = 0.2;
        }
        th_needle[32 * 4] = 1.5; // single super-neuron row 0!
        let g_needle =
            compute_lora_weight_geometry_twist(&th_needle, None, &[target.clone()], &[true], 4, 2.0);
        assert!((g_needle.effective_singular_rank_r_eff - 1.0).abs() < 1e-9);
        assert!((g_needle.top1_singular_energy_share - 1.0).abs() < 1e-9);
        assert!(
            g_needle.row_norm_crest_factor > 5.5,
            "Single super-neuron must yield crest factor = sqrt(32) ~ 5.656: got {}",
            g_needle.row_norm_crest_factor
        );

        let mut th_iso4 = vec![0.0f32; 32 * 4 * 2];
        for k in 0..4 {
            th_iso4[k * 4 + k] = 1.0;
            for j in 0..8 {
                th_iso4[32 * 4 + k * 32 + (k * 8 + j)] = 0.5;
            }
        }
        let g_iso4 =
            compute_lora_weight_geometry_twist(&th_iso4, Some(&th_iso4), &[target], &[true], 4, 2.0);
        assert!((g_iso4.effective_singular_rank_r_eff - 4.0).abs() < 1e-9);
        assert!((g_iso4.top1_singular_energy_share - 0.25).abs() < 1e-9);
        assert!((g_iso4.row_norm_crest_factor - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_mlx_autograd_0d_scalar_vjp_on_wb_jev_layer_and_bilinear() {
        let h = 32usize;
        let lay = WbJevDedicatedLayerLayout::new(h);
        let jev_vec = init_wb_jev_dedicated_layer_params(h, 4242);
        let primal = mlxcel_core::from_slice_f32(&jev_vec, &[lay.total_params as i32]);
        let mem = mlxcel_core::from_slice_f32(&vec![0.12f32; WB_JEV_MEM_SLOTS * h], &[WB_JEV_MEM_SLOTS as i32, h as i32]);
        let cands = mlxcel_core::from_slice_f32(&vec![0.08f32; 4 * h], &[4, h as i32]);
        let zp = mlxcel_core::from_slice_f32(&[0.4f32, -0.2, 0.1, 0.3, -0.1, 0.5], &[PROBE_FEATURE_DIM as i32, 1]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |tr| {
            let (lg, cf) = wb_jev_layer_forward_mlx(tr, &lay, &mem, &cands, &zp, 4);
            let ce = four_way_ce_loss_mlx(&lg, 1);
            let bce = binary_ce_logit_loss_mlx(&cf, false);
            let sum_l = mlxcel_core::add(&ce, &mlxcel_core::multiply_scalar(&bce, 0.30));
            ensure_scalar_0d_mlx(&mlxcel_core::multiply_scalar(&sum_l, 0.25))
        })
        .expect("WB-JevLayer 0D scalar VJP must succeed cleanly");
        drop(_ag);
        mlxcel_core::eval(&loss_arr);
        mlxcel_core::eval(&grad_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        let gv = mlxcel_core::utils::array_to_vec_f32(&grad_arr);
        assert!(lv.is_finite() && lv > 0.0, "Invalid scalar loss: {lv}");
        assert_eq!(gv.len(), lay.total_params);
        let grad_l2: f64 = gv.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt();
        assert!(grad_l2.is_finite() && grad_l2 > 1e-6, "Gradient norm must be finite & non-zero: {grad_l2}");
    }
}
