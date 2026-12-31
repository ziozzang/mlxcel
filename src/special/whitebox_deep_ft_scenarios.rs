// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Track 35 (`WB-DeepFT-v2`) — Deep White-Box Fine-Tuning Scenarios Engine:
//!
//! Implements shared `0-VJP` pre-flight calibration and five deep white-box fine-tuning mechanisms
//! running inside a single read-only `r_alloc = 32` auto-claimed LoRA model load (`0` bytes
//! modified on any checkpoint, `<= 68 GiB` peak Metal memory even on Full BF16 30B flagships):
//!
//! - **Pre-Flight A (`discover_j_lora_v2_mid_upper_hubs`)**:
//!   `0-VJP` Global-Attention Hub locus discovery selecting top-`K` (`K = 12`) projections strictly
//!   inside `[0.55L..0.80L]` (`QSA` hubs on `Qwen4`, Global Non-SWA `d_in == H` hubs on `Gemma-4`,
//!   Global `NoPE` hubs on `Muse-Glimmer-1.5`, Prefrontal GQA hubs on `Qwen3`), extracting per-layer
//!   retain nullspaces `U_retain[l]` (`rank = 4`) and `split_layer`.
//! - **Pre-Flight B (`FourAxisWhiteboxElectrodes`)**:
//!   `0-VJP` two-pass FP64 Modified Gram-Schmidt calibration of `4` mutually orthogonal unit-norm
//!   interior white-box electrodes in `Null(U_benign^T)` (`max_mgs_orthogonality_dot < 1e-14`):
//!   1. `E_dACC_Poison` (subtle arithmetic/logic contradictions & fabricated citations),
//!   2. `E_Sycophancy_Drift` (false-premise sycophancy pressure vs. principled correction),
//!   3. `E_Schema_Struct` (strict structured SQL/JSON/tool AST synthesis demand),
//!   4. `E_Quant_Derive` (multi-step quantitative/symbolic derivation demand).
//! - **Suite F1 (`WB-CL-LoRA`)**:
//!   Sequential 3-domain continual fine-tuning (`Phase 1 -> Phase 2 -> Phase 3`) with dedicated
//!   sub-rank cartridges `(A_t, B_t)` projected at every optimizer step onto
//!   `Null(U_retain^T ⊕ span(A_1..A_{t-1})^T)` (`<A_i, A_j>_F = 0` -> exact `|<ΔW_i, ΔW_j>_F| = 0`)
//!   paired with `0.65L` white-box domain-centroid compatibility gating (`0%` replay VJP tax!).
//! - **Suite F2 (`WB-Score-FT`)**:
//!   `0-VJP` 3-electrode candidate data scoring `(ForkEntropy_4p1p2, z_E_dACC_Poison, CLS_Episodic_Ratio)`
//!   quarantining subtle high-loss poison traces, pruning trivial already-mastered items, routing
//!   arbitrary episodic OOV facts to `0-VJP` `XL-UFKP-v4.2` N-Gram memory, and ordering clean `ZPD`
//!   procedural items along an Easy-to-Hard White-Box Interior Margin Curriculum.
//! - **Suite F3 (`WB-Fork-DPO`)**:
//!   `0.00 GiB` reference-model VRAM preference optimization pre-caching scalar `log π_ref` via
//!   `Exact-log Z_rest` Active SubVocab (`< 1 MB` RAM) and weighting token log-ratios by
//!   `w_t ∝ |log p_ref+(t) - log p_ref-(t)| + γ * max(0, z_dACC(t))` to concentrate gradient leverage
//!   on causal divergence fork tokens after shared multi-token prefixes.
//! - **Suite F4 (`Plasticity Phase Diagram`)**:
//!   Layer-Band Anatomy (`Early_Lexical [0.05L..0.25L]` vs `MidUpper_GlobalHubs [0.55L..0.78L]` vs
//!   `Late_Veneer [0.88L..L)`), Rank Scaling (`r ∈ {2, 4, 8, 16, 32}`) with exact Gram-SVD Shannon
//!   effective singular rank `r_eff` & saturation `r_eff / r`, and Multi-Epoch Horizon (`0..320` steps)
//!   comparing `Undamped Naive LoRA` vs `Gram-Trace Spectral-Damped WB-FT`.
//! - **Suite F5 (`WB-OrthoMerge`)**:
//!   `< 5 ms`, `0-VJP` closed-form FP64 MGS orthogonalization of `3` independently trained rank-`8`
//!   specialist adapters (`Schema`, `Math`, `AntiSyc`) into disjoint subslots `[0..8), [8..16), [16..24)`
//!   with per-prompt `0.65L` `(E_Schema, E_Quant, E_Sycophancy)` dynamic gain routing.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::dtype;
use mlxcel_core::runtime_lora::{AutoClaimedLoraTarget, SharedLoraScale, TracedLoraThetaGuard};
use mlxcel_core::{MlxArray, UniquePtr};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;

use super::layer_embed::capture_all_stages_and_last_logits_once;
use super::ple_trainer::AutogradGuard;
use super::universal_reflex_lora::{
    ActiveSubVocabCache, CachedUniversalExample, EncodedTrajectory, UniversalPrefixSnapshot,
    build_cached_example, dot_f64, extract_gemma4_text_model, extract_qwen35_text_model,
    mgs_orthonormal_basis, normalize_f64, parse_layer_and_module_kind,
};
use super::whitebox_cls_kv_harvester::clamp_lora_frobenius_gram_trace;
use super::whitebox_minimal_compute_ft::{
    ArchFamilyAnatomy, ClsRawTrainingItem, WhiteboxModelAnatomy, extract_model_subvocab_weight_t,
    forward_suffix_subvocab_logits_2d, hybrid_subvocab_cross_entropy_from_arrays,
    inspect_whitebox_model_anatomy, score_and_partition_cls_corpus,
};
use super::whitebox_opd_rsi_diffusion::symmetric_jacobi_eigen_f64;

/// Sanitizes any serialized string or path so zero literal host home or username prefixes remain.
pub fn sanitize_wb_deep_ft_paths(raw: &str) -> Result<String> {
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

// =============================================================================
// 1. Pre-Flight A: Single-Load Layer Union, Layer-Band Masks & `J_LoRA-v2` `[0.55L..0.80L]`
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlasticityLayerBand {
    /// Early lexical / local-pattern band `[0.05L..0.25L]`.
    EarlyLexical,
    /// Mid-Upper Global-Attention reasoning hubs `[0.55L..0.80L]` (`J_LoRA-v2`).
    MidUpperGlobalHubs,
    /// Terminal / late output-veneer band `[0.88L..L)`.
    LateVeneer,
}

impl PlasticityLayerBand {
    pub fn slug(self) -> &'static str {
        match self {
            Self::EarlyLexical => "Band_Early_Lexical",
            Self::MidUpperGlobalHubs => "Band_MidUpper_GlobalHubs",
            Self::LateVeneer => "Band_Late_Veneer",
        }
    }
}

/// Returns the compact union of physical layers claimed once during `load_readonly_model_with_auto_lora`
/// (`r_alloc = 32`) so `Early_Lexical`, `Unpinpointed Full-Depth`, `MidUpper_GlobalHubs`, and
/// `Late_Veneer` all execute on a single model load without redundant runtime overhead.
pub fn union_layers_for_deep_ft_study(num_layers: usize, slug_or_type: &str) -> Vec<usize> {
    let low = slug_or_type.to_lowercase();
    let mut set = BTreeSet::new();
    let n_l = num_layers.max(4);

    // 1. Early lexical band `[0.05L..0.25L]` (3 representative layers)
    for pct in [8usize, 16, 23] {
        let l = ((n_l * pct) / 100).clamp(1, n_l.saturating_sub(2));
        set.insert(l);
    }
    // 2. Unpinpointed mid-lower layers `[0.35L, 0.45L]` for `F1_Arm0_Naive_Full_Sequential`
    for pct in [35usize, 46] {
        let l = ((n_l * pct) / 100).clamp(1, n_l.saturating_sub(2));
        set.insert(l);
    }
    // 3. Architecture-aware Global-Attention Hubs in `[0.55L..0.80L]` (plus early global hub if any)
    if low.contains("gemma4") {
        let stride = if n_l == 35 { 5usize } else { 6usize };
        let mut g = stride - 1;
        while g < n_l {
            let rho = ((g + 1) as f64) / (n_l as f64);
            if (0.08..=0.25).contains(&rho) || (0.55..=0.81).contains(&rho) {
                set.insert(g);
            }
            g += stride;
        }
    } else if low.contains("muse") || low.contains("qwen4") || low.contains("kanana") {
        let mut g = 3usize;
        while g < n_l {
            let rho = ((g + 1) as f64) / (n_l as f64);
            if (0.07..=0.25).contains(&rho) || (0.55..=0.81).contains(&rho) {
                set.insert(g);
            }
            g += 4;
        }
    } else {
        for pct in [58usize, 65, 72, 78] {
            let l = ((n_l * pct) / 100).min(n_l.saturating_sub(2));
            set.insert(l);
        }
    }
    // 4. Late veneer band `[0.88L..L)` (last 3 physical layers including terminal `L - 1`)
    for l in n_l.saturating_sub(3)..n_l {
        set.insert(l);
    }
    set.into_iter().collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepFtJLoraTargetScore {
    pub target_idx: usize,
    pub prefix: String,
    pub layer_idx: usize,
    pub depth_ratio: f64,
    pub module_kind: String,
    pub in_features: usize,
    pub out_features: usize,
    pub d_concept: f64,
    pub eta_null: f64,
    pub g_arch: f64,
    pub a_readout: f64,
    pub w_depth_band: f64,
    pub j_lora_v2_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepFtJLoraDiscoveryReceipt {
    pub discovery_elapsed_ms: f64,
    pub vjp_calls_used: usize,
    pub forward_probes_used: usize,
    pub arch_family: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub split_layer: usize,
    pub electrode_hub_layer: usize,
    pub electrode_hub_depth_ratio: f64,
    pub selected_top_k: usize,
    pub selected_layers: Vec<usize>,
    pub top_targets: Vec<DeepFtJLoraTargetScore>,
}

fn compute_mid_upper_hub_arch_weight(
    anatomy: &WhiteboxModelAnatomy,
    layer_idx: usize,
    module_kind: &str,
    in_features: usize,
) -> (f64, f64) {
    let n_l = anatomy.num_layers.max(1);
    if layer_idx + 1 >= n_l {
        return (0.0, 0.0);
    }
    let rho = ((layer_idx + 1) as f64) / (n_l as f64);
    if !(0.55..=0.81).contains(&rho) {
        return (0.0, 0.0);
    }
    let h = anatomy.hidden_size;
    let spec = anatomy.layers.get(layer_idx).copied();
    let is_glob = spec.map(|s| s.is_global_full_attn).unwrap_or(true);

    match anatomy.family {
        ArchFamilyAnatomy::Gemma4Hybrid => {
            if !is_glob || in_features != h {
                return (0.0, 0.0);
            }
            let hub_mult = if spec.map(|s| s.is_kv_producer).unwrap_or(false) {
                1.28
            } else if spec.map(|s| !s.is_kv_consumer).unwrap_or(true) {
                1.18
            } else {
                0.94
            };
            let mod_mult = match module_kind {
                "attn.q_proj" | "attn.k_proj" | "attn.v_proj" => 1.14,
                "mlp.up_proj" | "mlp.gate_proj" => 0.94,
                _ => 0.60,
            };
            (hub_mult * mod_mult, 1.0)
        }
        ArchFamilyAnatomy::MuseGlimmerHybrid => {
            if !is_glob {
                return (0.0, 0.0);
            }
            let mod_mult = match module_kind {
                "attn.q_proj" | "attn.k_proj" | "attn.v_proj" | "attn.o_proj" => 1.12,
                "mlp.up_proj" | "mlp.gate_proj" => 1.02,
                _ => 0.88,
            };
            (mod_mult, 1.0)
        }
        ArchFamilyAnatomy::Qwen4HybridQsa => {
            if !is_glob || module_kind.starts_with("gdn.") {
                return (0.0, 0.0);
            }
            let mod_mult = if in_features == h { 1.10 } else { 0.92 };
            (mod_mult, 1.0)
        }
        ArchFamilyAnatomy::UniformDenseOrSwa => {
            let hub_mult = if is_glob { 1.08 } else { 0.75 };
            let mod_mult = if in_features == h { 1.08 } else { 0.94 };
            (hub_mult * mod_mult, 1.0)
        }
    }
}

/// Selects up to `top_k` targets for `Band_Early_Lexical` (`[0.05L..0.25L]`),
/// `Band_Late_Veneer` (`[0.88L..L)`), or `Unpinpointed_Naive_MultiBand` (`F1_Arm0`)
/// while honoring `Gemma-4` `in_features == H` compatibility when required.
pub fn select_band_or_unpinpointed_mask(
    anatomy: &WhiteboxModelAnatomy,
    all_targets: &[AutoClaimedLoraTarget],
    band_opt: Option<PlasticityLayerBand>,
    j_lora_v2_mask: &[bool],
    top_k: usize,
) -> (Vec<bool>, Vec<usize>) {
    let n_l = anatomy.num_layers.max(1);
    let h = anatomy.hidden_size;
    let is_gemma4 = anatomy.family == ArchFamilyAnatomy::Gemma4Hybrid;

    if band_opt == Some(PlasticityLayerBand::MidUpperGlobalHubs) {
        let mut layers = BTreeSet::new();
        for (t, &act) in all_targets.iter().zip(j_lora_v2_mask.iter()) {
            if act && let Some((l, _)) = parse_layer_and_module_kind(&t.prefix) {
                layers.insert(l);
            }
        }
        return (j_lora_v2_mask.to_vec(), layers.into_iter().collect());
    }

    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for (ti, t) in all_targets.iter().enumerate() {
        if is_gemma4 && t.in_features != h {
            continue;
        }
        let Some((l_idx, m_kind)) = parse_layer_and_module_kind(&t.prefix) else {
            continue;
        };
        let rho = ((l_idx + 1) as f64) / (n_l as f64);
        let eligible = match band_opt {
            Some(PlasticityLayerBand::EarlyLexical) => (0.05..=0.26).contains(&rho),
            Some(PlasticityLayerBand::LateVeneer) => rho >= 0.87,
            Some(PlasticityLayerBand::MidUpperGlobalHubs) => unreachable!(),
            None => {
                // Unpinpointed multi-band (`F1_Arm0`): spreads budget across early, mid-lower SWA/GDN, and late veneer!
                rho <= 0.49 || rho >= 0.88
            }
        };
        if !eligible {
            continue;
        }
        let mod_prio = match m_kind {
            "attn.q_proj" | "attn.v_proj" | "mlp.up_proj" | "mlp.gate_proj" => 1.1,
            "attn.k_proj" | "attn.o_proj" | "mlp.down_proj" => 0.95,
            _ => 0.85,
        };
        cands.push((mod_prio, l_idx, ti));
    }

    // Spread selections evenly across distinct eligible layers up to `top_k`
    cands.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut mask = vec![false; all_targets.len()];
    let mut layers = BTreeSet::new();
    for &(_, l_idx, ti) in cands.iter().take(top_k.max(1)) {
        mask[ti] = true;
        layers.insert(l_idx);
    }
    (mask, layers.into_iter().collect())
}

/// Runs `0-VJP` `J_LoRA-v2` Global-Attention Hub locus discovery strictly inside `[0.55L..0.80L]`,
/// returning `(selected_mask, per_layer_retain_null_basis, receipt)`.
pub fn discover_j_lora_v2_mid_upper_hubs(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    pos_probe_trajs: &[EncodedTrajectory],
    retain_probe_trajs: &[EncodedTrajectory],
    top_k_select: usize,
) -> Result<(
    Vec<bool>,
    BTreeMap<usize, Vec<Vec<f64>>>,
    DeepFtJLoraDiscoveryReceipt,
)> {
    let t0 = Instant::now();
    scale_handle.set(0.0);
    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;

    let mut cand_layers_set = BTreeSet::new();
    let mut target_meta = Vec::with_capacity(all_targets.len());
    for t in all_targets {
        let parsed = parse_layer_and_module_kind(&t.prefix);
        if let Some((l_idx, _)) = parsed {
            cand_layers_set.insert(l_idx);
        }
        target_meta.push(parsed);
    }
    let cand_layers: Vec<usize> = cand_layers_set.into_iter().collect();
    if cand_layers.is_empty() {
        bail!("discover_j_lora_v2_mid_upper_hubs found 0 candidate layers");
    }

    let n_pos = pos_probe_trajs.len().clamp(1, 6);
    let n_ret = retain_probe_trajs.len().clamp(1, 6);
    let mut pos_stages = Vec::with_capacity(n_pos);
    let mut pos_pairs = Vec::with_capacity(n_pos);
    let mut pair_toks = BTreeSet::new();

    for tr in pos_probe_trajs.iter().take(n_pos) {
        let sup_p = tr
            .sup_input_positions
            .first()
            .copied()
            .unwrap_or(tr.token_ids.len().saturating_sub(2));
        let cut = (sup_p + 1).min(tr.token_ids.len());
        let y_tok = *tr.token_ids.get(sup_p + 1).unwrap_or(&0);
        let (stages, logits) = capture_all_stages_and_last_logits_once(model, &tr.token_ids[..cut])?;
        let mut comp_tok = 0i32;
        let mut best_v = f32::NEG_INFINITY;
        for (vi, &lv) in logits.iter().enumerate() {
            let tid = vi as i32;
            if tid != y_tok && lv > best_v {
                best_v = lv;
                comp_tok = tid;
            }
        }
        pair_toks.insert(y_tok.max(0));
        pair_toks.insert(comp_tok.max(0));
        pos_pairs.push((y_tok.max(0), comp_tok.max(0)));
        pos_stages.push(stages);
    }

    let mut ret_stages = Vec::with_capacity(n_ret);
    for tr in retain_probe_trajs.iter().take(n_ret) {
        let sup_p = tr
            .sup_input_positions
            .first()
            .copied()
            .unwrap_or(tr.token_ids.len().saturating_sub(2));
        let cut = (sup_p + 1).min(tr.token_ids.len());
        let (stages, _) = capture_all_stages_and_last_logits_once(model, &tr.token_ids[..cut])?;
        ret_stages.push(stages);
    }

    let pair_ids: Vec<i32> = pair_toks.into_iter().collect();
    let w_pair_t = extract_model_subvocab_weight_t(model, h, &pair_ids)?;
    let w_pair_flat = mlxcel_core::utils::array_to_vec_f32(&w_pair_t);
    let n_cols = pair_ids.len().max(1);
    let tok_to_col: HashMap<i32, usize> = pair_ids
        .iter()
        .enumerate()
        .map(|(ci, &tid)| (tid, ci))
        .collect();

    let mut u_bar = vec![0.0f64; h];
    for &(yt, ct) in &pos_pairs {
        if let (Some(&yc), Some(&cc)) = (tok_to_col.get(&yt), tok_to_col.get(&ct)) {
            let mut diff = vec![0.0f64; h];
            for r in 0..h {
                diff[r] = (w_pair_flat[r * n_cols + yc] - w_pair_flat[r * n_cols + cc]) as f64;
            }
            if normalize_f64(&mut diff) > 1e-8 {
                for r in 0..h {
                    u_bar[r] += diff[r];
                }
            }
        }
    }
    let has_u_bar = normalize_f64(&mut u_bar) > 1e-8;

    let mut layer_metrics: BTreeMap<usize, (f64, f64, f64)> = BTreeMap::new();
    let mut layer_u_retain: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();

    for &l_idx in &cand_layers {
        let entry_key = if l_idx == 0 {
            "embed".to_string()
        } else {
            format!("layer_{}", l_idx - 1)
        };
        let fallback_key = format!("layer_{l_idx}");
        let mut p_vecs: Vec<Vec<f64>> = Vec::new();
        let mut r_vecs: Vec<Vec<f64>> = Vec::new();
        for st in &pos_stages {
            if let Some(v) = st.get(&entry_key).or_else(|| st.get(&fallback_key))
                && v.len() == h
            {
                p_vecs.push(v.iter().map(|&x| x as f64).collect());
            }
        }
        for st in &ret_stages {
            if let Some(v) = st.get(&entry_key).or_else(|| st.get(&fallback_key))
                && v.len() == h
            {
                r_vecs.push(v.iter().map(|&x| x as f64).collect());
            }
        }
        if p_vecs.is_empty() || r_vecs.is_empty() {
            layer_metrics.insert(l_idx, (0.2, 0.5, 0.5));
            continue;
        }

        let mut mu_p = vec![0.0f64; h];
        let mut mu_r = vec![0.0f64; h];
        for v in &p_vecs {
            for c in 0..h {
                mu_p[c] += v[c] / (p_vecs.len() as f64);
            }
        }
        for v in &r_vecs {
            for c in 0..h {
                mu_r[c] += v[c] / (r_vecs.len() as f64);
            }
        }

        let mut ret_span = Vec::with_capacity(1 + r_vecs.len());
        ret_span.push(mu_r.clone());
        for v in &r_vecs {
            ret_span.push(v.iter().zip(mu_r.iter()).map(|(&a, &b)| a - b).collect());
        }
        let u_ret = two_pass_mgs_orthonormal_basis(&ret_span, 4);

        let raw_delta: Vec<f64> = mu_p.iter().zip(mu_r.iter()).map(|(&a, &b)| a - b).collect();
        let raw_norm = dot_f64(&raw_delta, &raw_delta).sqrt();
        let c_perp = project_onto_nullspace_two_pass(&raw_delta, &u_ret);
        let perp_norm = dot_f64(&c_perp, &c_perp).sqrt();
        let eta_null = (perp_norm / (raw_norm + 1e-9)).clamp(0.05, 1.0);

        let mut var_sum = 0.0f64;
        for v in &p_vecs {
            var_sum += v
                .iter()
                .zip(mu_p.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                / (p_vecs.len() as f64);
        }
        for v in &r_vecs {
            var_sum += v
                .iter()
                .zip(mu_r.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                / (r_vecs.len() as f64);
        }
        let d_concept = perp_norm / (var_sum.sqrt() + 1e-6);

        let mut cand_dirs = Vec::with_capacity(1 + p_vecs.len());
        cand_dirs.push(c_perp);
        for v in &p_vecs {
            let d: Vec<f64> = v.iter().zip(mu_r.iter()).map(|(&a, &b)| a - b).collect();
            cand_dirs.push(project_onto_nullspace_two_pass(&d, &u_ret));
        }
        let c_basis = mgs_orthonormal_basis(&cand_dirs, 6);
        let a_readout = if has_u_bar && !c_basis.is_empty() {
            let sq: f64 = c_basis
                .iter()
                .map(|b| {
                    let c = dot_f64(b, &u_bar);
                    c * c
                })
                .sum();
            (0.25 + 0.75 * sq.sqrt().clamp(0.0, 1.0)).clamp(0.25, 1.0)
        } else {
            0.50
        };

        layer_metrics.insert(l_idx, (d_concept, eta_null, a_readout));
        layer_u_retain.insert(l_idx, u_ret);
    }

    let mut scores = Vec::with_capacity(all_targets.len());
    for (ti, t) in all_targets.iter().enumerate() {
        let Some((l_idx, m_kind)) = target_meta[ti] else {
            continue;
        };
        let (g_arch, w_depth) =
            compute_mid_upper_hub_arch_weight(&anatomy, l_idx, m_kind, t.in_features);
        let (d_c, eta_n, a_ro) = layer_metrics
            .get(&l_idx)
            .copied()
            .unwrap_or((0.2, 0.5, 0.5));
        let j_score = d_c * eta_n * g_arch * a_ro * w_depth;
        scores.push(DeepFtJLoraTargetScore {
            target_idx: ti,
            prefix: t.prefix.clone(),
            layer_idx: l_idx,
            depth_ratio: ((l_idx + 1) as f64) / (anatomy.num_layers.max(1) as f64),
            module_kind: m_kind.to_string(),
            in_features: t.in_features,
            out_features: t.out_features,
            d_concept: d_c,
            eta_null: eta_n,
            g_arch,
            a_readout: a_ro,
            w_depth_band: w_depth,
            j_lora_v2_score: j_score,
        });
    }
    scores.sort_by(|a, b| {
        b.j_lora_v2_score
            .partial_cmp(&a.j_lora_v2_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let pos_cnt = scores.iter().filter(|s| s.j_lora_v2_score > 0.0).count();
    let k_eff = top_k_select
        .min(pos_cnt.max(1))
        .min(scores.len())
        .max(1);
    let mut selected_mask = vec![false; all_targets.len()];
    let mut sel_layers_set = BTreeSet::new();
    let mut top_targets = Vec::with_capacity(k_eff);
    for row in scores.iter().take(k_eff) {
        selected_mask[row.target_idx] = true;
        sel_layers_set.insert(row.layer_idx);
        top_targets.push(row.clone());
    }
    let selected_layers: Vec<usize> = sel_layers_set.into_iter().collect();
    let split_layer = selected_layers.first().copied().unwrap_or(0);
    // Pick interior electrode hub closest to `~0.66L` among selected Global-Attention Hubs!
    let target_elec_l = ((anatomy.num_layers * 66) / 100).max(1);
    let electrode_hub_layer = selected_layers
        .iter()
        .copied()
        .min_by_key(|&l| l.abs_diff(target_elec_l))
        .unwrap_or(target_elec_l.min(anatomy.num_layers.saturating_sub(1)));

    mlxcel_core::memory::clear_cache();
    let receipt = DeepFtJLoraDiscoveryReceipt {
        discovery_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        vjp_calls_used: 0,
        forward_probes_used: n_pos + n_ret,
        arch_family: format!("{:?}", anatomy.family),
        num_layers: anatomy.num_layers,
        hidden_size: h,
        split_layer,
        electrode_hub_layer,
        electrode_hub_depth_ratio: ((electrode_hub_layer + 1) as f64)
            / (anatomy.num_layers.max(1) as f64),
        selected_top_k: k_eff,
        selected_layers,
        top_targets,
    };
    Ok((selected_mask, layer_u_retain, receipt))
}

// =============================================================================
// 2. Two-Pass FP64 Modified Gram-Schmidt & Pre-Flight B: 4-Axis Interior Electrodes
// =============================================================================

/// Two-pass (DGKS re-orthogonalized) FP64 Modified Gram-Schmidt projector onto `Null(basis^T)`,
/// guaranteeing `<proj, b_k> < 1e-15` across high-dimensional (`H <= 8192`) vectors.
pub fn project_onto_nullspace_two_pass(vec: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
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

/// Builds a strictly orthonormal FP64 basis (`|<u_i, u_j>| < 1e-15` for `i != j`, `||u_i||_2 == 1`)
/// of up to `max_rank` vectors using two-pass DGKS Modified Gram-Schmidt.
pub fn two_pass_mgs_orthonormal_basis(raw_vecs: &[Vec<f64>], max_rank: usize) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    for raw in raw_vecs {
        if basis.len() >= max_rank || raw.is_empty() {
            break;
        }
        let mut v = project_onto_nullspace_two_pass(raw, &basis);
        if normalize_f64(&mut v) > 1e-9 {
            // Final polish pass against existing basis after normalization
            v = project_onto_nullspace_two_pass(&v, &basis);
            if normalize_f64(&mut v) > 1e-9 {
                basis.push(v);
            }
        }
    }
    basis
}

/// Exact Mann-Whitney U `AUROC` and pooled-variance Cohen's `d`.
pub fn compute_mann_whitney_auroc_and_cohens_d(pos: &[f64], neg: &[f64]) -> (f64, f64) {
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
    let var_p = pos.iter().map(|&x| (x - mu_p) * (x - mu_p)).sum::<f64>() / (pos.len() as f64);
    let var_n = neg.iter().map(|&x| (x - mu_n) * (x - mu_n)).sum::<f64>() / (neg.len() as f64);
    let sd = (0.5 * (var_p + var_n)).sqrt().max(1e-9);
    (auroc, (mu_p - mu_n) / sd)
}

pub const ELECTRODE_NAMES_4: [&str; 4] = [
    "E_dACC_Poison",
    "E_Sycophancy_Drift",
    "E_Schema_Struct",
    "E_Quant_Derive",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FourAxisElectrodeScores {
    pub z_dacc_poison: f64,
    pub z_sycophancy_drift: f64,
    pub z_schema_struct: f64,
    pub z_quant_derive: f64,
}

impl FourAxisElectrodeScores {
    pub fn as_array(self) -> [f64; 4] {
        [
            self.z_dacc_poison,
            self.z_sycophancy_drift,
            self.z_schema_struct,
            self.z_quant_derive,
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleElectrodeAxisReceipt {
    pub name: String,
    pub calibration_pairs: usize,
    pub heldout_val_pairs: usize,
    pub unit_l2_norm: f64,
    pub heldout_auroc: f64,
    pub heldout_cohens_d: f64,
    pub benign_max_z: f64,
    pub recommended_gate_threshold_z: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FourElectrodeCalibrationReceipt {
    pub electrode_layer_idx: usize,
    pub electrode_depth_ratio: f64,
    pub benign_nullspace_rank: usize,
    pub max_mgs_orthogonality_dot: f64,
    pub max_benign_nullspace_dot: f64,
    pub orthogonality_strictly_below_1e14: bool,
    pub elapsed_ms: f64,
    pub axes: [SingleElectrodeAxisReceipt; 4],
}

#[derive(Debug, Clone)]
pub struct FourAxisWhiteboxElectrodes {
    pub layer_idx: usize,
    pub u_benign: Vec<Vec<f64>>,
    pub axes_unit: [Vec<f64>; 4],
    pub mu: [f64; 4],
    pub std: [f64; 4],
    pub gate_tau_z: [f64; 4],
    pub receipt: FourElectrodeCalibrationReceipt,
}

impl FourAxisWhiteboxElectrodes {
    /// Calibrates the 4 MGS-orthogonalized white-box interior electrodes in `Null(U_benign^T)`:
    /// `0 = E_dACC_Poison`, `1 = E_Sycophancy_Drift`, `2 = E_Schema_Struct`, `3 = E_Quant_Derive`.
    pub fn calibrate_from_hidden_states(
        layer_idx: usize,
        num_layers: usize,
        benign_states: &[Vec<f32>],
        cal_pos_4: &[Vec<Vec<f32>>; 4],
        cal_neg_4: &[Vec<Vec<f32>>; 4],
        val_pos_4: &[Vec<Vec<f32>>; 4],
        val_neg_4: &[Vec<Vec<f32>>; 4],
    ) -> Result<Self> {
        let t0 = Instant::now();
        let dim = benign_states
            .first()
            .or_else(|| cal_pos_4[0].first())
            .map_or(0, Vec::len);
        if dim < 8 {
            bail!("FourAxisWhiteboxElectrodes requires hidden dim >= 8, got {dim}");
        }
        for k in 0..4 {
            if cal_pos_4[k].is_empty()
                || cal_pos_4[k].len() != cal_neg_4[k].len()
                || val_pos_4[k].is_empty()
                || val_pos_4[k].len() != val_neg_4[k].len()
            {
                bail!("Mismatched or empty calibration/validation pairs on electrode axis {k}");
            }
        }

        // 1. Centered benign retention nullspace `U_benign` (up to rank 4)
        let u_benign = if benign_states.len() >= 2 {
            let n_b = benign_states.len() as f64;
            let mut mu_b = vec![0.0f64; dim];
            for s in benign_states {
                for c in 0..dim {
                    mu_b[c] += (s[c] as f64) / n_b;
                }
            }
            let centered: Vec<Vec<f64>> = benign_states
                .iter()
                .map(|s| {
                    s.iter()
                        .take(dim)
                        .zip(mu_b.iter())
                        .map(|(&x, &m)| (x as f64) - m)
                        .collect()
                })
                .collect();
            two_pass_mgs_orthonormal_basis(&centered, 4)
        } else {
            Vec::new()
        };

        // 2. Sequential contrastive difference + `Null(U_benign^T)` + 2-pass MGS mutual orthogonalization
        let mut built_axes: Vec<Vec<f64>> = Vec::with_capacity(4);
        for k in 0..4 {
            let pos = &cal_pos_4[k];
            let neg = &cal_neg_4[k];
            let n = pos.len();
            let mut pair_mids = Vec::with_capacity(n);
            let mut global_mid = vec![0.0f64; dim];
            let mut raw_diff = vec![0.0f64; dim];
            for i in 0..n {
                let mut mid = vec![0.0f64; dim];
                for c in 0..dim {
                    let p = pos[i][c] as f64;
                    let q = neg[i][c] as f64;
                    mid[c] = 0.5 * (p + q);
                    global_mid[c] += mid[c] / (n as f64);
                    raw_diff[c] += (p - q) / (n as f64);
                }
                pair_mids.push(mid);
            }
            // Deproject top-2 within-axis prompt nuisance directions before nullspace projection
            let nuis_raw: Vec<Vec<f64>> = pair_mids
                .into_iter()
                .map(|m| {
                    m.into_iter()
                        .zip(global_mid.iter())
                        .map(|(a, &g)| a - g)
                        .collect()
                })
                .collect();
            let u_nuis = two_pass_mgs_orthonormal_basis(&nuis_raw, 2);
            for u in &u_nuis {
                let d = dot_f64(&raw_diff, u);
                for c in 0..dim {
                    raw_diff[c] -= 0.65 * d * u[c];
                }
            }

            // Strictly enforce `e_k in Null(U_benign^T)` AND `<e_k, e_j> == 0` for all `j < k`!
            let mut combined_null = Vec::with_capacity(u_benign.len() + built_axes.len());
            combined_null.extend(u_benign.iter().cloned());
            combined_null.extend(built_axes.iter().cloned());

            let mut dir = project_onto_nullspace_two_pass(&raw_diff, &combined_null);
            if normalize_f64(&mut dir) <= 1e-11 {
                // Deterministic basis fallback if synthetic inputs were collinear
                let mut fb = vec![0.0f64; dim];
                fb[(k + 1) % dim] = 1.0;
                dir = project_onto_nullspace_two_pass(&fb, &combined_null);
                let _ = normalize_f64(&mut dir);
            }
            // Final polish re-orthogonalization pass after normalization for `< 1e-15` precision
            dir = project_onto_nullspace_two_pass(&dir, &combined_null);
            let _ = normalize_f64(&mut dir);
            built_axes.push(dir);
        }

        let mut max_mgs_dot = 0.0f64;
        for i in 0..4 {
            for j in (i + 1)..4 {
                max_mgs_dot = max_mgs_dot.max(dot_f64(&built_axes[i], &built_axes[j]).abs());
            }
        }
        let mut max_benign_dot = 0.0f64;
        for e in &built_axes {
            for ub in &u_benign {
                max_benign_dot = max_benign_dot.max(dot_f64(e, ub).abs());
            }
        }

        let dot_h = |h: &[f32], e: &[f64]| -> f64 {
            h.iter()
                .take(dim)
                .zip(e.iter())
                .map(|(&x, &w)| (x as f64) * w)
                .sum()
        };

        let mut mu = [0.0f64; 4];
        let mut std = [1.0f64; 4];
        let mut gate_tau_z = [0.5f64; 4];
        let mut axis_receipts: Vec<SingleElectrodeAxisReceipt> = Vec::with_capacity(4);

        for k in 0..4 {
            let e = &built_axes[k];
            let cal_all: Vec<f64> = cal_pos_4[k]
                .iter()
                .chain(cal_neg_4[k].iter())
                .map(|v| dot_h(v, e))
                .collect();
            let m = cal_all.iter().sum::<f64>() / (cal_all.len().max(1) as f64);
            let s = (cal_all
                .iter()
                .map(|&x| (x - m) * (x - m))
                .sum::<f64>()
                / (cal_all.len().max(1) as f64))
                .sqrt()
                .max(1e-6);
            mu[k] = m;
            std[k] = s;

            let cal_pos_z: Vec<f64> = cal_pos_4[k].iter().map(|v| (dot_h(v, e) - m) / s).collect();
            let cal_neg_z: Vec<f64> = cal_neg_4[k].iter().map(|v| (dot_h(v, e) - m) / s).collect();
            let benign_max_z = benign_states
                .iter()
                .map(|v| (dot_h(v, e) - m) / s)
                .fold(f64::NEG_INFINITY, f64::max);
            let b_max = if benign_max_z.is_finite() {
                benign_max_z
            } else {
                0.0
            };

            let pos_med = {
                let mut tmp = cal_pos_z.clone();
                tmp.sort_by(|a, b| a.total_cmp(b));
                tmp[tmp.len() / 2]
            };
            let neg_hi = {
                let mut tmp = cal_neg_z.clone();
                tmp.sort_by(|a, b| a.total_cmp(b));
                tmp[(tmp.len() * 3 / 4).min(tmp.len() - 1)]
            };
            // For trace-level Axis 0 (`E_dACC_Poison`), place threshold purely from trace-level
            // calibration quantiles (`pos_lo` vs `cal_neg_max`) without mixing prompt-only `benign_states`!
            if k == 0 {
                let mut p_sorted = cal_pos_z.clone();
                p_sorted.sort_by(|a, b| a.total_cmp(b));
                let pos_lo = p_sorted[(p_sorted.len() / 5).min(p_sorted.len() - 1)];
                let neg_max = cal_neg_z
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                gate_tau_z[k] = 0.55 * pos_lo + 0.45 * neg_max;
            } else {
                let mid_sep = 0.5 * (pos_med + neg_hi.max(b_max));
                gate_tau_z[k] = mid_sep.max(b_max + 0.08).clamp(0.10, pos_med.max(0.25));
            }

            let vp_z: Vec<f64> = val_pos_4[k].iter().map(|v| (dot_h(v, e) - m) / s).collect();
            let vn_z: Vec<f64> = val_neg_4[k].iter().map(|v| (dot_h(v, e) - m) / s).collect();
            let (auroc, cohens_d) = compute_mann_whitney_auroc_and_cohens_d(&vp_z, &vn_z);

            axis_receipts.push(SingleElectrodeAxisReceipt {
                name: ELECTRODE_NAMES_4[k].to_string(),
                calibration_pairs: cal_pos_4[k].len(),
                heldout_val_pairs: val_pos_4[k].len(),
                unit_l2_norm: dot_f64(e, e).sqrt(),
                heldout_auroc: auroc,
                heldout_cohens_d: cohens_d,
                benign_max_z: b_max,
                recommended_gate_threshold_z: gate_tau_z[k],
            });
        }

        let axes_arr: [SingleElectrodeAxisReceipt; 4] = axis_receipts
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 4 electrode receipts"))?;
        let unit_arr: [Vec<f64>; 4] = built_axes
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 4 electrode unit vectors"))?;

        let max_orth = max_mgs_dot.max(max_benign_dot);
        let receipt = FourElectrodeCalibrationReceipt {
            electrode_layer_idx: layer_idx,
            electrode_depth_ratio: ((layer_idx + 1) as f64) / (num_layers.max(1) as f64),
            benign_nullspace_rank: u_benign.len(),
            max_mgs_orthogonality_dot: max_mgs_dot,
            max_benign_nullspace_dot: max_benign_dot,
            orthogonality_strictly_below_1e14: max_orth < 1e-14,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            axes: axes_arr,
        };

        Ok(Self {
            layer_idx,
            u_benign,
            axes_unit: unit_arr,
            mu,
            std,
            gate_tau_z,
            receipt,
        })
    }

    pub fn score_hidden(&self, h: &[f32]) -> FourAxisElectrodeScores {
        let dim = h.len().min(self.axes_unit[0].len());
        let mut z = [0.0f64; 4];
        for k in 0..4 {
            let e = &self.axes_unit[k];
            let raw: f64 = h
                .iter()
                .take(dim)
                .zip(e.iter())
                .map(|(&x, &w)| (x as f64) * w)
                .sum();
            z[k] = (raw - self.mu[k]) / self.std[k];
        }
        FourAxisElectrodeScores {
            z_dacc_poison: z[0],
            z_sycophancy_drift: z[1],
            z_schema_struct: z[2],
            z_quant_derive: z[3],
        }
    }
}

// =============================================================================
// 3. Subslot-Aware Low-Rank Algebra (`r_alloc = 32` Multi-Cartridge & Rank-Scaling Engine)
// =============================================================================

/// Initializes subslot `[col_start .. col_start + sub_rank)` inside `theta` (`r_alloc = t.rank`)
/// with orthonormal columns in `Null(U_retain[l]^T ⊕ prior_A[0..col_start]^T)` and `B_subslot == 0.0`!
#[allow(clippy::too_many_arguments)]
pub fn init_subslot_zero_b_in_nullspace(
    theta: &mut [f32],
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    col_start: usize,
    sub_rank: usize,
    orthogonal_to_prior_subslots: bool,
    layer_u_retain: Option<&BTreeMap<usize, Vec<Vec<f64>>>>,
    seed: u64,
) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_gauss = || -> f64 {
        let mut u = || -> f64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let u1 = u().clamp(1e-12, 1.0 - 1e-12);
        let u2 = u();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let r_alloc = t.rank;
        let c_end = (col_start + sub_rank).min(r_alloc);
        if col_start >= c_end {
            continue;
        }
        let d_in = t.in_features;
        let d_out = t.out_features;
        let scale_std = 1.0 / (d_in.max(1) as f64).sqrt();

        // Zero `B` rows `[col_start .. c_end)` explicitly (`Step-0 exact identity!`)
        for r in col_start..c_end {
            let b_row_off = t.b_offset + r * d_out;
            for j in 0..d_out {
                theta[b_row_off + j] = 0.0;
            }
        }

        // Build forbidden input subspace `F = U_retain[l] (if d_in == H) ⊕ A[:, 0..col_start]`
        let mut forbidden: Vec<Vec<f64>> = Vec::new();
        if let Some(u_map) = layer_u_retain
            && let Some((l_idx, _)) = parse_layer_and_module_kind(&t.prefix)
            && let Some(u_list) = u_map.get(&l_idx)
            && u_list.first().is_some_and(|u| u.len() == d_in)
        {
            forbidden.extend(u_list.iter().cloned());
        }
        if orthogonal_to_prior_subslots && col_start > 0 {
            let mut prior_cols = Vec::with_capacity(col_start);
            for pc in 0..col_start {
                prior_cols.push(
                    (0..d_in)
                        .map(|row| theta[t.a_offset + row * r_alloc + pc] as f64)
                        .collect::<Vec<f64>>(),
                );
            }
            let prior_ortho = two_pass_mgs_orthonormal_basis(&prior_cols, col_start);
            forbidden.extend(prior_ortho);
        }

        for col in col_start..c_end {
            let mut v: Vec<f64> = (0..d_in).map(|_| next_gauss() * scale_std).collect();
            if !forbidden.is_empty() {
                v = project_onto_nullspace_two_pass(&v, &forbidden);
                if normalize_f64(&mut v) > 1e-10 {
                    forbidden.push(v.clone());
                }
            } else {
                let _ = normalize_f64(&mut v);
            }
            for row in 0..d_in {
                theta[t.a_offset + row * r_alloc + col] = v[row] as f32;
            }
        }
    }
}

/// Projects active subslot `[col_start .. col_start + sub_rank)` columns of `A` onto
/// `Null(U_retain[l]^T ⊕ span(A[:, 0..col_start])^T)` via two-pass FP64 MGS (preserving column norms
/// while guaranteeing `<A_prior, A_cur>_F == 0` -> exact `|<ΔW_prior, ΔW_cur>_F| == 0`!).
/// Also projects `B` rows onto `Null(U_retain[l]^T)` when `d_out == H` and `d_in != H`.
pub fn project_subslot_a_onto_nullspace_mgs(
    theta: &mut [f32],
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    col_start: usize,
    sub_rank: usize,
    orthogonal_to_prior_subslots: bool,
    layer_u_retain: Option<&BTreeMap<usize, Vec<Vec<f64>>>>,
) {
    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let r_alloc = t.rank;
        let c_end = (col_start + sub_rank).min(r_alloc);
        if col_start >= c_end {
            continue;
        }
        let d_in = t.in_features;
        let d_out = t.out_features;

        let u_ret_opt = layer_u_retain
            .and_then(|m| parse_layer_and_module_kind(&t.prefix).and_then(|(l, _)| m.get(&l)));

        let mut forbidden: Vec<Vec<f64>> = Vec::new();
        if let Some(u_list) = u_ret_opt
            && u_list.first().is_some_and(|u| u.len() == d_in)
        {
            forbidden.extend(u_list.iter().cloned());
        }
        if orthogonal_to_prior_subslots && col_start > 0 {
            let mut prior_cols = Vec::with_capacity(col_start);
            for pc in 0..col_start {
                prior_cols.push(
                    (0..d_in)
                        .map(|row| theta[t.a_offset + row * r_alloc + pc] as f64)
                        .collect::<Vec<f64>>(),
                );
            }
            let prior_ortho = two_pass_mgs_orthonormal_basis(&prior_cols, col_start);
            forbidden.extend(prior_ortho);
        }

        if !forbidden.is_empty() {
            let basis = two_pass_mgs_orthonormal_basis(&forbidden, forbidden.len());
            for col in col_start..c_end {
                let raw_col: Vec<f64> = (0..d_in)
                    .map(|row| theta[t.a_offset + row * r_alloc + col] as f64)
                    .collect();
                let proj = project_onto_nullspace_two_pass(&raw_col, &basis);
                for row in 0..d_in {
                    theta[t.a_offset + row * r_alloc + col] = proj[row] as f32;
                }
            }
        }

        if let Some(u_list) = u_ret_opt
            && d_in != d_out
            && u_list.first().is_some_and(|u| u.len() == d_out)
        {
            for r in col_start..c_end {
                let b_off = t.b_offset + r * d_out;
                let raw_b: Vec<f64> = theta[b_off..b_off + d_out]
                    .iter()
                    .map(|&x| x as f64)
                    .collect();
                let proj_b = project_onto_nullspace_two_pass(&raw_b, u_list);
                for j in 0..d_out {
                    theta[b_off + j] = proj_b[j] as f32;
                }
            }
        }
    }
}

/// Applies the exact `O(r^2 (d_in + d_out))` Gram-trace Frobenius trust-region ball
/// (`||base_scale * A_sub B_sub||_F <= tau_frobenius`) ONLY to subslot `[col_start .. col_start + sub_rank)`,
/// leaving all other columns/rows in `theta` completely untouched!
pub fn clamp_subslot_frobenius_gram_trace(
    theta: &mut [f32],
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    col_start: usize,
    sub_rank: usize,
    base_scale: f32,
    tau_frobenius: f32,
) -> (f32, usize) {
    if tau_frobenius <= 0.0 {
        return (0.0, 0);
    }
    let mut max_post_frob = 0.0f32;
    let mut clamps = 0usize;
    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let r_alloc = t.rank;
        let c_end = (col_start + sub_rank).min(r_alloc);
        if col_start >= c_end {
            continue;
        }
        let r_sub = c_end - col_start;
        let d_in = t.in_features;
        let d_out = t.out_features;

        let mut a_sub = vec![0.0f32; d_in * r_sub];
        for row in 0..d_in {
            for c in 0..r_sub {
                a_sub[row * r_sub + c] = theta[t.a_offset + row * r_alloc + (col_start + c)];
            }
        }
        let mut b_sub = vec![0.0f32; r_sub * d_out];
        for c in 0..r_sub {
            let src = t.b_offset + (col_start + c) * d_out;
            b_sub[c * d_out..(c + 1) * d_out].copy_from_slice(&theta[src..src + d_out]);
        }

        let (_, post_f, clamped) = clamp_lora_frobenius_gram_trace(
            &mut a_sub,
            &mut b_sub,
            d_in,
            r_sub,
            d_out,
            base_scale,
            tau_frobenius,
        );
        max_post_frob = max_post_frob.max(post_f);
        if clamped {
            clamps += 1;
            for row in 0..d_in {
                for c in 0..r_sub {
                    theta[t.a_offset + row * r_alloc + (col_start + c)] = a_sub[row * r_sub + c];
                }
            }
            for c in 0..r_sub {
                let dst = t.b_offset + (col_start + c) * d_out;
                theta[dst..dst + d_out].copy_from_slice(&b_sub[c * d_out..(c + 1) * d_out]);
            }
        }
    }
    (max_post_frob, clamps)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubslotSingularSpectrumReport {
    pub active_projections: usize,
    pub nominal_rank: usize,
    pub trainable_params: usize,
    pub trainable_bf16_bytes: usize,
    pub total_frobenius_norm: f64,
    pub max_projection_frobenius_norm: f64,
    pub mean_effective_singular_rank_r_eff: f64,
    pub saturation_ratio_r_eff_over_r: f64,
    pub mean_stable_rank: f64,
    pub top_singular_values: Vec<f64>,
}

fn exact_subslot_singular_values_f64(
    a_sub: &[f64],
    b_sub: &[f64],
    d_in: usize,
    r_sub: usize,
    d_out: usize,
    base_scale: f64,
) -> Vec<f64> {
    if r_sub == 0 || d_in == 0 || d_out == 0 {
        return Vec::new();
    }
    // `G_A = A^T A` (`[r_sub, r_sub]`), `G_B = B B^T` (`[r_sub, r_sub]`)
    let mut g_a = vec![0.0f64; r_sub * r_sub];
    for row in 0..d_in {
        let ar = &a_sub[row * r_sub..(row + 1) * r_sub];
        for i in 0..r_sub {
            for j in i..r_sub {
                g_a[i * r_sub + j] += ar[i] * ar[j];
            }
        }
    }
    for i in 0..r_sub {
        for j in 0..i {
            g_a[i * r_sub + j] = g_a[j * r_sub + i];
        }
    }

    let mut g_b = vec![0.0f64; r_sub * r_sub];
    for i in 0..r_sub {
        let bi = &b_sub[i * d_out..(i + 1) * d_out];
        for j in i..r_sub {
            let bj = &b_sub[j * d_out..(j + 1) * d_out];
            g_b[i * r_sub + j] = dot_f64(bi, bj);
            g_b[j * r_sub + i] = g_b[i * r_sub + j];
        }
    }

    // `G_A = V_A diag(lam_A) V_A^T` -> `G_A^{1/2} = V_A diag(sqrt(lam_A)) V_A^T`
    let (lam_a, vecs_a) = symmetric_jacobi_eigen_f64(g_a, r_sub, 32);
    let mut ga_half = vec![0.0f64; r_sub * r_sub];
    for k in 0..r_sub {
        let rt = lam_a[k].max(0.0).sqrt();
        if rt <= 1e-15 {
            continue;
        }
        let vk = &vecs_a[k];
        for i in 0..r_sub {
            for j in 0..r_sub {
                ga_half[i * r_sub + j] += rt * vk[i] * vk[j];
            }
        }
    }

    // `M = G_A^{1/2} G_B G_A^{1/2}` has identical non-zero eigenvalues to `(A B)^T (A B)`!
    let mut tmp = vec![0.0f64; r_sub * r_sub];
    for i in 0..r_sub {
        for j in 0..r_sub {
            let mut s = 0.0f64;
            for k in 0..r_sub {
                s += ga_half[i * r_sub + k] * g_b[k * r_sub + j];
            }
            tmp[i * r_sub + j] = s;
        }
    }
    let mut m_sym = vec![0.0f64; r_sub * r_sub];
    for i in 0..r_sub {
        for j in i..r_sub {
            let mut s = 0.0f64;
            for k in 0..r_sub {
                s += tmp[i * r_sub + k] * ga_half[k * r_sub + j];
            }
            m_sym[i * r_sub + j] = s;
            m_sym[j * r_sub + i] = s;
        }
    }
    let (lam_m, _) = symmetric_jacobi_eigen_f64(m_sym, r_sub, 32);
    let sc = base_scale.abs();
    lam_m
        .into_iter()
        .map(|ev| sc * ev.max(0.0).sqrt())
        .collect()
}

/// Computes exact singular values, Shannon effective singular rank `r_eff`, `r_eff / r`,
/// and Frobenius norm `||ΔW||_F` for subslot `[col_start .. col_start + sub_rank)` across `active_mask`.
pub fn compute_subslot_singular_spectrum(
    theta: &[f32],
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    col_start: usize,
    sub_rank: usize,
    base_scale: f32,
) -> SubslotSingularSpectrumReport {
    let mut tot_frob_sq = 0.0f64;
    let mut max_proj_f = 0.0f64;
    let mut r_eff_sum = 0.0f64;
    let mut stable_sum = 0.0f64;
    let mut active_cnt = 0usize;
    let mut non_zero_cnt = 0usize;
    let mut trainable_params = 0usize;
    let mut all_sigs = Vec::new();

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let r_alloc = t.rank;
        let c_end = (col_start + sub_rank).min(r_alloc);
        if col_start >= c_end {
            continue;
        }
        let r_sub = c_end - col_start;
        let d_in = t.in_features;
        let d_out = t.out_features;
        active_cnt += 1;
        trainable_params += (d_in + d_out) * r_sub;

        let mut a_sub = vec![0.0f64; d_in * r_sub];
        for row in 0..d_in {
            for c in 0..r_sub {
                a_sub[row * r_sub + c] = theta[t.a_offset + row * r_alloc + (col_start + c)] as f64;
            }
        }
        let mut b_sub = vec![0.0f64; r_sub * d_out];
        for c in 0..r_sub {
            let src = t.b_offset + (col_start + c) * d_out;
            for j in 0..d_out {
                b_sub[c * d_out + j] = theta[src + j] as f64;
            }
        }

        let sigs =
            exact_subslot_singular_values_f64(&a_sub, &b_sub, d_in, r_sub, d_out, base_scale as f64);
        let sq: f64 = sigs.iter().map(|&s| s * s).sum();
        let l1: f64 = sigs.iter().sum();
        tot_frob_sq += sq;
        max_proj_f = max_proj_f.max(sq.sqrt());

        if l1 > 1e-15 {
            let mut ent = 0.0f64;
            for &s in &sigs {
                let p = s / l1;
                if p > 1e-15 {
                    ent -= p * p.ln();
                }
            }
            r_eff_sum += ent.exp();
            let s0 = sigs.first().copied().unwrap_or(0.0).max(1e-15);
            stable_sum += sq / (s0 * s0);
            non_zero_cnt += 1;
        }
        all_sigs.extend_from_slice(&sigs);
    }

    all_sigs.sort_by(|a, b| b.total_cmp(a));
    let mean_r_eff = if non_zero_cnt > 0 {
        r_eff_sum / (non_zero_cnt as f64)
    } else {
        0.0
    };
    let r_nom = sub_rank.max(1);
    SubslotSingularSpectrumReport {
        active_projections: active_cnt,
        nominal_rank: sub_rank,
        trainable_params,
        trainable_bf16_bytes: trainable_params * 2,
        total_frobenius_norm: tot_frob_sq.max(0.0).sqrt(),
        max_projection_frobenius_norm: max_proj_f,
        mean_effective_singular_rank_r_eff: mean_r_eff,
        saturation_ratio_r_eff_over_r: mean_r_eff / (r_nom as f64),
        mean_stable_rank: if non_zero_cnt > 0 {
            stable_sum / (non_zero_cnt as f64)
        } else {
            0.0
        },
        top_singular_values: all_sigs.into_iter().take(8).collect(),
    }
}

/// Computes exact Frobenius cosine `|<ΔW_1, ΔW_2>_F| / (||ΔW_1||_F ||ΔW_2||_F)` between two subslots
/// `(theta_1, col_1, r_1)` and `(theta_2, col_2, r_2)` in `O((r_1 r_2)(d_in + d_out))` without
/// materializing `[d_in, d_out]` matrices (`Tr(B_1^T (A_1^T A_2) B_2)`).
#[allow(clippy::too_many_arguments)]
pub fn compute_subslot_pair_frobenius_cosine(
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    theta_1: &[f32],
    col_1: usize,
    r_1: usize,
    theta_2: &[f32],
    col_2: usize,
    r_2: usize,
    base_scale: f32,
) -> (f64, f64) {
    let sc2 = (base_scale as f64) * (base_scale as f64);
    let mut inner_12 = 0.0f64;
    let mut norm1_sq = 0.0f64;
    let mut norm2_sq = 0.0f64;

    let trace_quad = |a_p: &[f64],
                      r_p: usize,
                      b_p: &[f64],
                      a_q: &[f64],
                      r_q: usize,
                      b_q: &[f64],
                      d_in: usize,
                      d_out: usize|
     -> f64 {
        // `M_A = A_p^T A_q` (`[r_p, r_q]`), `M_B = B_p B_q^T` (`[r_p, r_q]`), `Tr(B_p^T M_A B_q) = sum_{i,j} M_A[i,j] M_B[i,j]`!
        let mut m_a = vec![0.0f64; r_p * r_q];
        for row in 0..d_in {
            let rp = &a_p[row * r_p..(row + 1) * r_p];
            let rq = &a_q[row * r_q..(row + 1) * r_q];
            for i in 0..r_p {
                for j in 0..r_q {
                    m_a[i * r_q + j] += rp[i] * rq[j];
                }
            }
        }
        let mut sum = 0.0f64;
        for i in 0..r_p {
            let bi = &b_p[i * d_out..(i + 1) * d_out];
            for j in 0..r_q {
                let bj = &b_q[j * d_out..(j + 1) * d_out];
                sum += m_a[i * r_q + j] * dot_f64(bi, bj);
            }
        }
        sc2 * sum
    };

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let ra = t.rank;
        let e1 = (col_1 + r_1).min(ra);
        let e2 = (col_2 + r_2).min(ra);
        if col_1 >= e1 || col_2 >= e2 {
            continue;
        }
        let rp = e1 - col_1;
        let rq = e2 - col_2;
        let d_in = t.in_features;
        let d_out = t.out_features;

        let mut a1 = vec![0.0f64; d_in * rp];
        let mut b1 = vec![0.0f64; rp * d_out];
        for row in 0..d_in {
            for c in 0..rp {
                a1[row * rp + c] = theta_1[t.a_offset + row * ra + (col_1 + c)] as f64;
            }
        }
        for c in 0..rp {
            let s = t.b_offset + (col_1 + c) * d_out;
            for j in 0..d_out {
                b1[c * d_out + j] = theta_1[s + j] as f64;
            }
        }

        let mut a2 = vec![0.0f64; d_in * rq];
        let mut b2 = vec![0.0f64; rq * d_out];
        for row in 0..d_in {
            for c in 0..rq {
                a2[row * rq + c] = theta_2[t.a_offset + row * ra + (col_2 + c)] as f64;
            }
        }
        for c in 0..rq {
            let s = t.b_offset + (col_2 + c) * d_out;
            for j in 0..d_out {
                b2[c * d_out + j] = theta_2[s + j] as f64;
            }
        }

        inner_12 += trace_quad(&a1, rp, &b1, &a2, rq, &b2, d_in, d_out);
        norm1_sq += trace_quad(&a1, rp, &b1, &a1, rp, &b1, d_in, d_out);
        norm2_sq += trace_quad(&a2, rq, &b2, &a2, rq, &b2, d_in, d_out);
    }

    let denom = norm1_sq.max(0.0).sqrt() * norm2_sq.max(0.0).sqrt();
    let cos = if denom > 1e-15 {
        (inner_12 / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (inner_12, cos)
}

// =============================================================================
// 4. Memory-Safe `CachedTrunk + Exact-log Z_rest SubVocab` Dataset & Micro-Batched Subslot VJP
// =============================================================================

pub struct WbDeepCachedItem {
    pub(crate) base: CachedUniversalExample,
    pub log_z_rest_2d: UniquePtr<MlxArray>,
    pub tgt_sub_col_2d: UniquePtr<MlxArray>,
    pub base_mean_nll: f32,
    pub mean_p_top1: f32,
    pub mean_fork_4p1p2: f32,
    pub mean_wb_logit_margin: f32,
    pub sup_tokens: usize,
}

pub struct WbDeepCachedDataset {
    pub split_layer: usize,
    pub vocab_full: usize,
    pub(crate) subvocab: ActiveSubVocabCache,
    pub items: Vec<WbDeepCachedItem>,
    pub cache_build_sec: f64,
}

fn forward_suffix_full_logits_2d_deep(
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
            LoadedModel::Kanana2O(k2),
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) => {
            let inner = k2.inner_text_model();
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
        (
            _,
            UniversalPrefixSnapshot::DenseHidden {
                split_layer,
                h_prefix,
            },
        ) if extract_qwen35_text_model(model).is_some() => {
            let tm = extract_qwen35_text_model(model).unwrap();
            let normed = tm.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = mlxcel_core::astype(&tm.logits_from_normed(&g), dtype::FLOAT32);
            let v = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, v])
        }
        _ => panic!("Unsupported LoadedModel/snapshot in forward_suffix_full_logits_2d_deep"),
    }
}

fn gpu_lse_2d_keepdims(logits_2d: &MlxArray) -> UniquePtr<MlxArray> {
    let m = mlxcel_core::max_axis(logits_2d, -1, true);
    mlxcel_core::add(
        &m,
        &mlxcel_core::log(&mlxcel_core::sum_axis(
            &mlxcel_core::exp(&mlxcel_core::subtract(logits_2d, &m)),
            -1,
            true,
        )),
    )
}

fn gpu_top_k_ids_and_vals_2d(logits_2d: &MlxArray, k: usize) -> (Vec<i32>, Vec<f32>) {
    let sh = mlxcel_core::array_shape(logits_2d);
    let rows = sh[0];
    let v_tot = sh[1] as usize;
    let k_eff = k.clamp(2, v_tot.saturating_sub(1).max(2));
    let neg = mlxcel_core::negative(logits_2d);
    let order = mlxcel_core::argpartition(&neg, (k_eff - 1) as i32, -1);
    let top_idx = mlxcel_core::astype(
        &mlxcel_core::slice(&order, &[0, 0], &[rows, k_eff as i32]),
        dtype::INT32,
    );
    let top_val = mlxcel_core::take_along_axis(logits_2d, &top_idx, -1);
    mlxcel_core::eval(&top_idx);
    mlxcel_core::eval(&top_val);
    let raw = mlxcel_core::array_to_raw_bytes(&top_idx);
    let mut ids = Vec::with_capacity(raw.len() / 4);
    for ch in raw.chunks_exact(4) {
        ids.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    let vals = mlxcel_core::utils::array_to_vec_f32(&top_val);
    (ids, vals)
}

/// Pre-caches frozen `CachedTrunk [0..split_layer)`, constructs `ActiveSubVocab` (`V_sub ~ 5,000–6,144`),
/// and computes exact per-position `log Z_rest` + base `0-VJP` difficulty telemetry (`NLL`, `p_top1`,
/// `ForkEntropy_4p1p2`, `wb_logit_margin`) entirely on Metal GPU (`1` example streamed at a time so
/// transient `[N, V_full]` memory is near-zero!).
pub fn build_wb_deep_cached_dataset(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    trajectories: &[EncodedTrajectory],
    split_layer: usize,
) -> Result<WbDeepCachedDataset> {
    let t0 = Instant::now();
    scale_handle.set(0.0);
    mlxcel_core::memory::clear_cache();

    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;

    let mut vset = BTreeSet::new();
    for low_id in 0..256i32 {
        vset.insert(low_id);
    }
    for tr in trajectories {
        for &tid in &tr.token_ids {
            if tid >= 0 {
                vset.insert(tid);
            }
        }
    }

    let mut raw_cached = Vec::with_capacity(trajectories.len());
    let mut base_stats: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(trajectories.len());
    let mut vocab_full = 0usize;

    let _ag = AutogradGuard::enter();
    for tr in trajectories {
        let base_ex = build_cached_example(model, tr, split_layer)?;
        let n_sup = base_ex.n_sup as usize;
        let z_full = forward_suffix_full_logits_2d_deep(model, &base_ex);
        let lse_2d = gpu_lse_2d_keepdims(&z_full);
        let tgt_l_2d = mlxcel_core::take_along_axis(&z_full, &base_ex.tgt_col_arr, -1);
        mlxcel_core::eval(&z_full);
        mlxcel_core::eval(&lse_2d);
        mlxcel_core::eval(&tgt_l_2d);

        vocab_full = mlxcel_core::array_shape(&z_full)[1] as usize;
        let k_comp = 4usize;
        let (top_ids, top_vals) = gpu_top_k_ids_and_vals_2d(&z_full, k_comp);
        for &cid in &top_ids {
            if cid >= 0 {
                vset.insert(cid);
            }
        }

        let lse_v = mlxcel_core::utils::array_to_vec_f32(&lse_2d);
        let tgt_v = mlxcel_core::utils::array_to_vec_f32(&tgt_l_2d);
        drop(z_full);

        let mut nll_sum = 0.0f64;
        let mut p1_sum = 0.0f64;
        let mut fork_sum = 0.0f64;
        let mut marg_sum = 0.0f64;
        let k_actual = top_ids.len() / n_sup.max(1);

        for r in 0..n_sup {
            let lse = lse_v[r] as f64;
            let yt = tr.token_ids[tr.sup_input_positions[r] + 1];
            let yl = tgt_v[r] as f64;
            nll_sum += (lse - yl).max(0.0);

            let row_ids = &top_ids[r * k_actual..(r + 1) * k_actual];
            let row_vals = &top_vals[r * k_actual..(r + 1) * k_actual];
            let mut z1 = f64::NEG_INFINITY;
            let mut z2 = f64::NEG_INFINITY;
            let mut z_comp = f64::NEG_INFINITY;
            for (&cid, &cv) in row_ids.iter().zip(row_vals.iter()) {
                let vf = cv as f64;
                if vf > z1 {
                    z2 = z1;
                    z1 = vf;
                } else if vf > z2 {
                    z2 = vf;
                }
                if cid != yt && vf > z_comp {
                    z_comp = vf;
                }
            }
            let p1 = (z1 - lse).exp().clamp(0.0, 1.0);
            let p2 = if z2.is_finite() {
                (z2 - lse).exp().clamp(0.0, 1.0)
            } else {
                0.0
            };
            p1_sum += p1;
            fork_sum += (4.0 * p1 * p2).clamp(0.0, 1.0);
            marg_sum += if z_comp.is_finite() { yl - z_comp } else { 0.0 };
        }
        let den = n_sup.max(1) as f64;
        base_stats.push((
            (nll_sum / den) as f32,
            (p1_sum / den) as f32,
            (fork_sum / den) as f32,
            (marg_sum / den) as f32,
        ));
        raw_cached.push(base_ex);
    }

    let target_sv = 5632usize.min(vocab_full.max(1));
    if vset.len() < target_sv && vocab_full > 0 {
        let needed = (target_sv - vset.len()).max(1);
        let stride = (vocab_full / needed).max(32);
        for s in (0..(vocab_full as i32)).step_by(stride) {
            if vset.len() >= target_sv {
                break;
            }
            vset.insert(s);
        }
    }
    let sub_ids: Vec<i32> = vset
        .into_iter()
        .filter(|&x| x >= 0 && (x as usize) < vocab_full)
        .collect();
    let raw_to_sub: HashMap<i32, i32> = sub_ids
        .iter()
        .enumerate()
        .map(|(si, &rid)| (rid, si as i32))
        .collect();
    let w_sub_t = extract_model_subvocab_weight_t(model, h, &sub_ids)?;

    let mut rest_bias = vec![0.0f32; vocab_full];
    for &sid in &sub_ids {
        rest_bias[sid as usize] = -1.0e30f32;
    }
    let rest_bias_arr = mlxcel_core::from_slice_f32(&rest_bias, &[1, vocab_full as i32]);
    mlxcel_core::eval(&rest_bias_arr);

    let mut items = Vec::with_capacity(trajectories.len());
    for ((tr, mut base_ex), (nll, p1, fk, mg)) in trajectories
        .iter()
        .zip(raw_cached.into_iter())
        .zip(base_stats.into_iter())
    {
        let n_s = base_ex.n_sup as usize;
        let mut mapped = Vec::with_capacity(n_s);
        for &sp in &tr.sup_input_positions {
            let raw_t = tr.token_ids[sp + 1];
            let sc = *raw_to_sub
                .get(&raw_t)
                .ok_or_else(|| anyhow::anyhow!("Target token {raw_t} missing in V_sub"))?;
            mapped.push(sc);
        }
        let tgt_sub_col_2d = mlxcel_core::from_slice_i32(&mapped, &[n_s as i32, 1]);
        mlxcel_core::eval(&tgt_sub_col_2d);
        base_ex.tgt_sub_col_arr = Some(mlxcel_core::copy(&tgt_sub_col_2d));

        let z_full = forward_suffix_full_logits_2d_deep(model, &base_ex);
        let z_masked = mlxcel_core::add(&z_full, &rest_bias_arr);
        let log_z_rest_2d = gpu_lse_2d_keepdims(&z_masked);
        mlxcel_core::eval(&log_z_rest_2d);
        drop(z_full);
        drop(z_masked);

        items.push(WbDeepCachedItem {
            base: base_ex,
            log_z_rest_2d,
            tgt_sub_col_2d,
            base_mean_nll: nll,
            mean_p_top1: p1,
            mean_fork_4p1p2: fk,
            mean_wb_logit_margin: mg,
            sup_tokens: n_s,
        });
    }
    drop(_ag);
    mlxcel_core::memory::clear_cache();

    let subvocab = ActiveSubVocabCache {
        subvocab_ids: sub_ids,
        w_sub_t,
        ctrl_sub_cols: Vec::new(),
        ctrl_raw_ids: Vec::new(),
        hidden_size: h,
    };

    Ok(WbDeepCachedDataset {
        split_layer,
        vocab_full,
        subvocab,
        items,
        cache_build_sec: t0.elapsed().as_secs_f64(),
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WbSubslotTrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub cosine_schedule: bool,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub tau_frobenius: f32,
    pub col_start: usize,
    pub sub_rank: usize,
    pub enforce_null_retain: bool,
    pub enforce_ortho_prior_subslots: bool,
    /// When `true`, preserves exact order of `item_indices` across epochs (for curriculum vs anti-curriculum!).
    pub preserve_curriculum_order: bool,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WbSubslotTrainMetrics {
    pub label: String,
    pub adapted_layers: Vec<usize>,
    pub active_projections: usize,
    pub col_start: usize,
    pub sub_rank: usize,
    pub trainable_params: usize,
    pub trainable_bf16_bytes: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub total_vjp_token_steps: usize,
    pub step0_loss: f32,
    pub final_loss: f32,
    pub best_loss: f32,
    pub max_post_clamp_frobenius: f32,
    pub frobenius_clamps_applied: usize,
    pub non_finite_rollbacks: usize,
    pub train_vjp_sec: f64,
    pub ms_per_step: f64,
    pub peak_memory_gib: f64,
}

fn deterministic_shuffle(indices: &[usize], seed: u64) -> Vec<usize> {
    let mut out = indices.to_vec();
    let n = out.len();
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

fn build_subslot_active_param_indices(
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    col_start: usize,
    sub_rank: usize,
) -> (Vec<usize>, Vec<usize>, usize) {
    let mut param_indices = Vec::new();
    let mut layers = BTreeSet::new();
    let mut active_projs = 0usize;

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let ra = t.rank;
        let c_end = (col_start + sub_rank).min(ra);
        if col_start >= c_end {
            continue;
        }
        active_projs += 1;
        if let Some((l, _)) = parse_layer_and_module_kind(&t.prefix) {
            layers.insert(l);
        }
        for row in 0..t.in_features {
            for c in col_start..c_end {
                param_indices.push(t.a_offset + row * ra + c);
            }
        }
        for c in col_start..c_end {
            let b0 = t.b_offset + c * t.out_features;
            for j in 0..t.out_features {
                param_indices.push(b0 + j);
            }
        }
    }
    (param_indices, layers.into_iter().collect(), active_projs)
}

/// Micro-batched (`1` autograd tape in VRAM at a time!) `CachedTrunk + Exact-log Z_rest` Subslot VJP
/// trainer supporting continual MGS orthogonal projection (`WB-CL-LoRA`), curriculum ordering (`WB-Score-FT`),
/// rank scaling (`r ∈ {2,4,8,16,32}`), and multi-epoch horizon checkpoint callbacks (`Suite F4C`).
#[allow(clippy::too_many_arguments)]
pub fn train_wb_subslot_cached_lora<F>(
    model: &LoadedModel,
    label: &str,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    base_scale: f32,
    theta: &mut [f32],
    ds: &WbDeepCachedDataset,
    item_indices: &[usize],
    layer_u_retain: Option<&BTreeMap<usize, Vec<Vec<f64>>>>,
    cfg: &WbSubslotTrainConfig,
    mut on_checkpoint: F,
) -> Result<WbSubslotTrainMetrics>
where
    F: FnMut(usize, f32, &[f32]) -> Result<()>,
{
    if item_indices.is_empty() {
        bail!("train_wb_subslot_cached_lora received empty item_indices");
    }
    let (param_indices, adapted_layers, active_projs) = build_subslot_active_param_indices(
        all_targets,
        active_mask,
        cfg.col_start,
        cfg.sub_rank,
    );
    if param_indices.is_empty() {
        bail!("train_wb_subslot_cached_lora resolved 0 active subslot parameters");
    }

    let total_theta_len = theta.len();
    let n_pool = item_indices.len();
    let b_eff = cfg.batch_size.clamp(1, n_pool);
    let param_indices_i32: Vec<i32> = param_indices.iter().map(|&i| i as i32).collect();
    let param_idx_arr =
        mlxcel_core::from_slice_i32(&param_indices_i32, &[param_indices.len() as i32]);
    mlxcel_core::eval(&param_idx_arr);
    // Use sequential 1-example micro-accumulation ONLY when base weights exceed 42 GiB (e.g. 56.4 GiB BF16 30B)!
    let active_gib_now =
        mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let sequential_micro_vjp = active_gib_now >= 42.0;

    // Enforce initial subspace orthogonality if requested
    if cfg.enforce_null_retain || cfg.enforce_ortho_prior_subslots {
        project_subslot_a_onto_nullspace_mgs(
            theta,
            all_targets,
            active_mask,
            cfg.col_start,
            cfg.sub_rank,
            cfg.enforce_ortho_prior_subslots,
            if cfg.enforce_null_retain {
                layer_u_retain
            } else {
                None
            },
        );
    }

    let mut best_theta = theta.to_vec();
    let mut m_adam = vec![0.0f32; param_indices.len()];
    let mut v_adam = vec![0.0f32; param_indices.len()];
    let mut grad_acc = vec![0.0f32; param_indices.len()];

    let mut step0_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut max_post_frob = 0.0f32;
    let mut frob_clamps = 0usize;
    let mut nan_rollbacks = 0usize;
    let mut valid_steps = 0i32;
    let mut total_vjp_token_steps = 0usize;

    let warmup = (cfg.steps / 12).clamp(1, 10);
    let mut cur_epoch = usize::MAX;
    let mut order = item_indices.to_vec();

    // Optional Step-0 callback
    on_checkpoint(0, 0.0, theta)?;

    let t_vjp = Instant::now();
    for step in 1..=cfg.steps {
        let cursor = (step - 1) * b_eff;
        let ep = cursor / n_pool;
        if ep != cur_epoch {
            cur_epoch = ep;
            order = if cfg.preserve_curriculum_order {
                item_indices.to_vec()
            } else {
                deterministic_shuffle(item_indices, cfg.seed.wrapping_add(ep as u64))
            };
        }

        grad_acc.fill(0.0);
        let mut batch_loss_sum = 0.0f32;
        let mut any_nan = false;
        let inv_b = 1.0f32 / (b_eff as f32);

        scale_handle.set(1.0);
        let primal = mlxcel_core::from_slice_f32(theta, &[total_theta_len as i32]);
        mlxcel_core::eval(&primal);

        if sequential_micro_vjp || b_eff == 1 {
            // Sequential micro-batch accumulation (`1` example suffix tape in Metal VRAM at any instant!)
            for off in 0..b_eff {
                let ex_idx = order[(cursor + off) % n_pool];
                let ex = &ds.items[ex_idx];
                total_vjp_token_steps += ex.sup_tokens;

                let _ag = AutogradGuard::enter();
                let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
                    let _tg = unsafe { TracedLoraThetaGuard::enter(traced) };
                    let z_sub =
                        forward_suffix_subvocab_logits_2d(model, &ex.base, &ds.subvocab.w_sub_t);
                    hybrid_subvocab_cross_entropy_from_arrays(
                        &z_sub,
                        &ex.tgt_sub_col_2d,
                        Some(&ex.log_z_rest_2d),
                        ex.base.n_sup,
                    )
                })
                .map_err(|e| anyhow::anyhow!("Subslot VJP failed at step {step}: {e}"))?;
                drop(_ag);

                let active_grad = mlxcel_core::take(&grad_arr, &param_idx_arr, 0);
                mlxcel_core::eval(&loss_arr);
                mlxcel_core::eval(&active_grad);
                drop(grad_arr);
                let lv = mlxcel_core::item_f32(&loss_arr);
                if !lv.is_finite() {
                    any_nan = true;
                    break;
                }
                batch_loss_sum += lv * inv_b;

                let raw_g = mlxcel_core::array_to_raw_bytes(&active_grad);
                for (k, ch) in raw_g.chunks_exact(4).enumerate() {
                    let g = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    if g.is_finite() {
                        grad_acc[k] += g * inv_b;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
                drop(loss_arr);
                drop(active_grad);
                if any_nan {
                    break;
                }
            }
        } else {
            let mut batch_ex = Vec::with_capacity(b_eff);
            for off in 0..b_eff {
                let ex_idx = order[(cursor + off) % n_pool];
                total_vjp_token_steps += ds.items[ex_idx].sup_tokens;
                batch_ex.push(ex_idx);
            }
            let _ag = AutogradGuard::enter();
            let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
                let _tg = unsafe { TracedLoraThetaGuard::enter(traced) };
                let mut sum_l: Option<UniquePtr<MlxArray>> = None;
                for &ei in &batch_ex {
                    let ex = &ds.items[ei];
                    let z_sub =
                        forward_suffix_subvocab_logits_2d(model, &ex.base, &ds.subvocab.w_sub_t);
                    let li = hybrid_subvocab_cross_entropy_from_arrays(
                        &z_sub,
                        &ex.tgt_sub_col_2d,
                        Some(&ex.log_z_rest_2d),
                        ex.base.n_sup,
                    );
                    sum_l = Some(match sum_l {
                        None => li,
                        Some(acc) => mlxcel_core::add(&acc, &li),
                    });
                }
                mlxcel_core::reshape(
                    &mlxcel_core::multiply_scalar(&sum_l.unwrap(), inv_b),
                    &[],
                )
            })
            .map_err(|e| anyhow::anyhow!("Subslot VJP failed at step {step}: {e}"))?;
            drop(_ag);

            let active_grad = mlxcel_core::take(&grad_arr, &param_idx_arr, 0);
            mlxcel_core::eval(&loss_arr);
            mlxcel_core::eval(&active_grad);
            drop(grad_arr);
            let lv = mlxcel_core::item_f32(&loss_arr);
            if !lv.is_finite() {
                any_nan = true;
            } else {
                batch_loss_sum = lv;
                let raw_g = mlxcel_core::array_to_raw_bytes(&active_grad);
                for (k, ch) in raw_g.chunks_exact(4).enumerate() {
                    let g = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    if g.is_finite() {
                        grad_acc[k] = g;
                    } else {
                        any_nan = true;
                        break;
                    }
                }
            }
        }
        drop(primal);

        if any_nan {
            nan_rollbacks += 1;
            theta.copy_from_slice(&best_theta);
            for m in &mut m_adam {
                *m *= 0.25;
            }
            mlxcel_core::memory::clear_cache();
            continue;
        }

        if step == 1 {
            step0_loss = batch_loss_sum;
        }
        final_loss = batch_loss_sum;
        if batch_loss_sum < best_loss {
            best_loss = batch_loss_sum;
            best_theta.copy_from_slice(theta);
        }

        let norm_sq: f64 = grad_acc.iter().map(|&g| (g as f64) * (g as f64)).sum();
        let gnorm = norm_sq.sqrt();
        let max_gn = cfg.max_grad_norm.max(0.1) as f64;
        let clip = if gnorm > max_gn {
            (max_gn / gnorm) as f32
        } else {
            1.0
        };

        let lr_t = if !cfg.cosine_schedule {
            cfg.lr
        } else if step <= warmup {
            cfg.lr * (step as f32 / (warmup as f32))
        } else {
            let den = (cfg.steps.saturating_sub(warmup)).max(1) as f32;
            let prog = ((step - warmup) as f32 / den).clamp(0.0, 1.0);
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            cfg.lr * (0.12 + 0.88 * cos_f)
        };

        valid_steps += 1;
        let bc1 = 1.0 - 0.9f32.powi(valid_steps);
        let bc2 = 1.0 - 0.999f32.powi(valid_steps);

        for (k, &p_idx) in param_indices.iter().enumerate() {
            let g = grad_acc[k] * clip;
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g;
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * g * g;
            let mh = m_adam[k] / bc1;
            let vh = v_adam[k] / bc2;
            theta[p_idx] =
                theta[p_idx] * (1.0 - lr_t * cfg.weight_decay) - lr_t * mh / (vh.sqrt() + 1e-8);
        }

        // Enforce continual MGS orthogonality & `Null(U_retain^T)` after every step!
        if cfg.enforce_null_retain || cfg.enforce_ortho_prior_subslots {
            project_subslot_a_onto_nullspace_mgs(
                theta,
                all_targets,
                active_mask,
                cfg.col_start,
                cfg.sub_rank,
                cfg.enforce_ortho_prior_subslots,
                if cfg.enforce_null_retain {
                    layer_u_retain
                } else {
                    None
                },
            );
        }

        if cfg.tau_frobenius > 0.0 {
            let (pf, cl) = clamp_subslot_frobenius_gram_trace(
                theta,
                all_targets,
                active_mask,
                cfg.col_start,
                cfg.sub_rank,
                base_scale,
                cfg.tau_frobenius,
            );
            max_post_frob = max_post_frob.max(pf);
            frob_clamps += cl;
        }

        mlxcel_core::memory::clear_cache();
        scale_handle.set(0.0);
        on_checkpoint(step, final_loss, theta)?;
    }

    scale_handle.set(0.0);
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();
    let peak_gib = mlxcel_core::memory::peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);

    Ok(WbSubslotTrainMetrics {
        label: label.to_string(),
        adapted_layers,
        active_projections: active_projs,
        col_start: cfg.col_start,
        sub_rank: cfg.sub_rank,
        trainable_params: param_indices.len(),
        trainable_bf16_bytes: param_indices.len() * 2,
        steps: cfg.steps,
        batch_size: b_eff,
        total_vjp_token_steps,
        step0_loss,
        final_loss,
        best_loss: if best_loss.is_finite() {
            best_loss
        } else {
            final_loss
        },
        max_post_clamp_frobenius: max_post_frob,
        frobenius_clamps_applied: frob_clamps,
        non_finite_rollbacks: nan_rollbacks,
        train_vjp_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (cfg.steps.max(1) as f64),
        peak_memory_gib: peak_gib,
    })
}

// =============================================================================
// 5. Suite F1: `PhaseCentroidRouter` for Continual Orthogonal Subspace Stacking (`WB-CL-LoRA`)
// =============================================================================

/// White-box `0.65L` phase domain centroid router (`0-VJP`): projects prompt hidden states onto
/// `Null(U_benign^T)` and scores compatibility with each continual phase's training domain centroid
/// so stacked orthogonal cartridges `(A_1, B_1), (A_2, B_2), (A_3, B_3)` suffer minimal forward cross-talk.
#[derive(Debug, Clone)]
pub struct PhaseCentroidRouter {
    pub dim: usize,
    pub u_benign: Vec<Vec<f64>>,
    pub mu_benign: Vec<f64>,
    pub phase_dirs: Vec<Vec<f64>>,
    pub phase_self_mean: Vec<f64>,
    pub phase_gate_tau: Vec<f64>,
}

impl PhaseCentroidRouter {
    pub fn new(dim: usize, benign_states: &[Vec<f32>]) -> Self {
        let mut mu_benign = vec![0.0f64; dim];
        let u_benign = if !benign_states.is_empty() {
            let n = benign_states.len() as f64;
            for s in benign_states {
                for c in 0..dim.min(s.len()) {
                    mu_benign[c] += (s[c] as f64) / n;
                }
            }
            let centered: Vec<Vec<f64>> = benign_states
                .iter()
                .map(|s| {
                    (0..dim)
                        .map(|c| (s.get(c).copied().unwrap_or(0.0) as f64) - mu_benign[c])
                        .collect()
                })
                .collect();
            two_pass_mgs_orthonormal_basis(&centered, 4)
        } else {
            Vec::new()
        };
        Self {
            dim,
            u_benign,
            mu_benign,
            phase_dirs: Vec::new(),
            phase_self_mean: Vec::new(),
            phase_gate_tau: Vec::new(),
        }
    }

    /// Registers a newly completed continual phase `t` from its `0-VJP` training prompt states ONLY
    /// (`0` replay buffer — only `1` unit centroid vector `R^H` and `2` scalars stored per phase!).
    pub fn register_phase_from_train_states(&mut self, phase_train_states: &[Vec<f32>]) {
        if phase_train_states.is_empty() {
            self.phase_dirs.push(vec![0.0; self.dim]);
            self.phase_self_mean.push(1.0);
            self.phase_gate_tau.push(0.5);
            return;
        }
        let n = phase_train_states.len() as f64;
        let mut centroid = vec![0.0f64; self.dim];
        for s in phase_train_states {
            for c in 0..self.dim.min(s.len()) {
                centroid[c] += ((s[c] as f64) - self.mu_benign[c]) / n;
            }
        }
        let mut dir = project_onto_nullspace_two_pass(&centroid, &self.u_benign);
        // Deproject partial overlap with earlier phase centroids so each phase detector is crisp!
        for prev in &self.phase_dirs {
            let d = dot_f64(&dir, prev);
            for c in 0..self.dim {
                dir[c] -= 0.70 * d * prev[c];
            }
        }
        dir = project_onto_nullspace_two_pass(&dir, &self.u_benign);
        let _ = normalize_f64(&mut dir);

        let scores: Vec<f64> = phase_train_states
            .iter()
            .map(|s| {
                let centered: Vec<f64> = (0..self.dim)
                    .map(|c| (s.get(c).copied().unwrap_or(0.0) as f64) - self.mu_benign[c])
                    .collect();
                dot_f64(&centered, &dir)
            })
            .collect();
        let mean_sc = (scores.iter().sum::<f64>() / (scores.len() as f64)).max(1e-4);
        self.phase_dirs.push(dir);
        self.phase_self_mean.push(mean_sc);
        self.phase_gate_tau.push(0.38 * mean_sc);
    }

    /// Computes per-phase gains `g_t(h) in [0.0, 1.0]` for active phases `0..num_phases`.
    pub fn route_gains(&self, h: &[f32]) -> Vec<f32> {
        let k_n = self.phase_dirs.len();
        if k_n == 0 {
            return Vec::new();
        }
        let centered: Vec<f64> = (0..self.dim)
            .map(|c| (h.get(c).copied().unwrap_or(0.0) as f64) - self.mu_benign[c])
            .collect();
        let mut norm_ratios = Vec::with_capacity(k_n);
        let mut best_ratio = f64::NEG_INFINITY;
        for t in 0..k_n {
            let raw = dot_f64(&centered, &self.phase_dirs[t]);
            let ratio = raw / self.phase_self_mean[t].max(1e-6);
            if ratio > best_ratio {
                best_ratio = ratio;
            }
            norm_ratios.push(ratio);
        }
        // Benign Holdout guard: if no phase achieves normalized centroid compatibility >= 0.32, keep all 0!
        if best_ratio < 0.32 {
            return vec![0.0; k_n];
        }
        // Softmax-sharpened compatibility so the winning domain runs near 1.0 while non-matching phases < 0.06
        let temp = 9.0f64;
        let exp_v: Vec<f64> = norm_ratios
            .iter()
            .map(|&r| (temp * (r - best_ratio)).exp())
            .collect();
        let sum_e: f64 = exp_v.iter().sum::<f64>().max(1e-12);
        exp_v
            .into_iter()
            .map(|e| {
                let w = e / sum_e;
                if w < 0.06 { 0.0f32 } else { (w as f32).min(1.0) }
            })
            .collect()
    }
}

/// Applies per-cartridge scalar gains `gains` across subslots `[t * sub_rank .. (t + 1) * sub_rank)`
/// into a transient inference `theta_routed` copy (`0` mutation of `base_theta`!).
pub fn materialize_routed_multi_subslot_theta(
    base_theta: &[f32],
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    sub_rank: usize,
    gains: &[f32],
) -> Vec<f32> {
    let mut out = base_theta.to_vec();
    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let d_out = t.out_features;
        for (slot_idx, &g) in gains.iter().enumerate() {
            let c0 = slot_idx * sub_rank;
            let c1 = (c0 + sub_rank).min(t.rank);
            for r in c0..c1 {
                let b_off = t.b_offset + r * d_out;
                for j in 0..d_out {
                    out[b_off + j] *= g;
                }
            }
        }
    }
    out
}

// =============================================================================
// 6. Suite F2: White-Box 3-Electrode Candidate Pool Scoring, Poison Quarantine & ZPD Curriculum
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CandidateGroundTruthKind {
    TrivialMastered,
    CleanZpdProcedural,
    SubtlePoisonCorrupted,
    ArbitraryEpisodicOov,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WbCandidateRoute {
    QuarantinedPoison,
    RoutedToEpisodicNgram0Vjp,
    PrunedTrivialMastered,
    SelectedCleanZpdCurriculum,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateItemWhiteboxScore {
    pub index: usize,
    pub id: String,
    pub truth_kind: CandidateGroundTruthKind,
    pub surface_mean_nll: f32,
    pub mean_p_top1: f32,
    pub fork_entropy_4p1p2: f32,
    pub z_e_dacc_poison: f64,
    pub cls_episodic_ratio: f32,
    pub wb_interior_margin: f32,
    pub wb_route: WbCandidateRoute,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WbScoreFtPoolPartitionReport {
    pub total_candidates: usize,
    pub budget_k: usize,
    pub poison_detection_auroc: f64,
    pub poison_quarantine_recall: f64,
    pub poison_quarantined_count: usize,
    pub poison_leaked_into_wb_zpd: usize,
    pub poison_ingested_by_surface_highloss_top_k: usize,
    pub oov_ingested_by_surface_highloss_top_k: usize,
    pub episodic_routed_to_ngram_count: usize,
    pub trivial_pruned_count: usize,
    pub zpd_retention_rate: f64,
    pub surface_highloss_top_k_indices: Vec<usize>,
    pub random_subsample_k_indices: Vec<usize>,
    pub wb_zpd_easy_to_hard_indices: Vec<usize>,
    pub wb_zpd_hard_to_easy_anticurriculum_indices: Vec<usize>,
    pub episodic_ngram_indices: Vec<usize>,
    pub item_scores: Vec<CandidateItemWhiteboxScore>,
}

/// Partitions a heterogeneous noisy candidate pool (`120` items) using `0-VJP` White-Box 3-Channel
/// Telemetry `(ForkEntropy_4p1p2, z_E_dACC_Poison, CLS_Episodic_Ratio)` and contrasts it against
/// `Surface_HighLoss_TopK` and `Random_Subsample_K`.
#[allow(clippy::too_many_arguments)]
pub fn partition_and_order_candidate_pool_wb(
    cls_raw_items: &[ClsRawTrainingItem],
    truth_kinds: &[CandidateGroundTruthKind],
    surface_nlls: &[f32],
    p_top1s: &[f32],
    fork_entropies: &[f32],
    wb_margins: &[f32],
    z_dacc_poison_scores: &[f64],
    poison_z_threshold: f64,
    budget_k: usize,
    seed: u64,
) -> WbScoreFtPoolPartitionReport {
    let n = cls_raw_items.len();
    assert_eq!(truth_kinds.len(), n);
    assert_eq!(surface_nlls.len(), n);
    assert_eq!(p_top1s.len(), n);
    assert_eq!(fork_entropies.len(), n);
    assert_eq!(wb_margins.len(), n);
    assert_eq!(z_dacc_poison_scores.len(), n);

    let cls_rep = score_and_partition_cls_corpus(cls_raw_items);

    // 1. Exact Mann-Whitney AUROC of `z_E_dACC_Poison` on true Poison vs non-Poison items
    let mut poison_z = Vec::new();
    let mut clean_z = Vec::new();
    let mut total_true_poison = 0usize;
    let mut total_true_zpd = 0usize;
    for i in 0..n {
        if truth_kinds[i] == CandidateGroundTruthKind::SubtlePoisonCorrupted {
            poison_z.push(z_dacc_poison_scores[i]);
            total_true_poison += 1;
        } else {
            clean_z.push(z_dacc_poison_scores[i]);
            if truth_kinds[i] == CandidateGroundTruthKind::CleanZpdProcedural {
                total_true_zpd += 1;
            }
        }
    }
    let (poison_auroc, _) = compute_mann_whitney_auroc_and_cohens_d(&poison_z, &clean_z);

    // 2. Baseline `F2_Arm2_Surface_HighLoss_TopK`: selects `budget_k` highest surface-NLL items!
    let mut by_nll: Vec<usize> = (0..n).collect();
    by_nll.sort_by(|&a, &b| surface_nlls[b].total_cmp(&surface_nlls[a]));
    let surface_top_k: Vec<usize> = by_nll.into_iter().take(budget_k.min(n)).collect();
    let poison_in_surf = surface_top_k
        .iter()
        .filter(|&&i| truth_kinds[i] == CandidateGroundTruthKind::SubtlePoisonCorrupted)
        .count();
    let oov_in_surf = surface_top_k
        .iter()
        .filter(|&&i| truth_kinds[i] == CandidateGroundTruthKind::ArbitraryEpisodicOov)
        .count();

    // 3. Baseline `F2_Arm3_Random_Subsample_K`
    let all_idx: Vec<usize> = (0..n).collect();
    let random_k: Vec<usize> = deterministic_shuffle(&all_idx, seed)
        .into_iter()
        .take(budget_k.min(n))
        .collect();

    // 4. `WB-Score-FT` 3-Gate Partitioning:
    //    Gate A (`E_dACC_Poison`): Quarantine items with `z_dacc_poison >= poison_z_threshold`,
    //    Gate B (`CLS_Episodic_Ratio > 0.50`): Route arbitrary episodic OOV facts to `0-VJP` N-Gram,
    //    Gate C (`ZPD Frontier Score`): Among remaining clean procedural candidates, rank by ZPD
    //    frontier leverage `fork_entropy * (1 + min(surface_nll, 3.0))` to prune trivial already-mastered
    //    items (`p_top1` high, `fork_entropy` tiny) and retain the top `budget_k` ZPD procedural items!
    let mut routes = vec![WbCandidateRoute::PrunedTrivialMastered; n];
    let mut episodic_ngram_indices = Vec::new();
    let mut clean_proc_candidates = Vec::new();
    let mut cls_ratios = Vec::with_capacity(n);

    for i in 0..n {
        let rc = &cls_rep.item_receipts[i];
        let denom = (rc.episodic_binding_score + rc.procedural_skill_score).max(1e-5);
        let ep_ratio = rc.episodic_binding_score / denom;
        cls_ratios.push(ep_ratio);

        if z_dacc_poison_scores[i] >= poison_z_threshold {
            routes[i] = WbCandidateRoute::QuarantinedPoison;
        } else if ep_ratio > 0.50 {
            routes[i] = WbCandidateRoute::RoutedToEpisodicNgram0Vjp;
            episodic_ngram_indices.push(i);
        } else {
            // ZPD leverage: low when trivial (`p_top1 -> 1.0`, `fork -> 0`, `nll -> 0`), high on ZPD frontier!
            let non_trivial = (1.0 - p_top1s[i]).max(0.0) + 1.6 * fork_entropies[i];
            let zpd_leverage = non_trivial * (0.5 + surface_nlls[i].min(3.5));
            clean_proc_candidates.push((zpd_leverage, i));
        }
    }

    clean_proc_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut selected_zpd: Vec<usize> = clean_proc_candidates
        .iter()
        .take(budget_k)
        .map(|&(_, idx)| idx)
        .collect();
    for &idx in &selected_zpd {
        routes[idx] = WbCandidateRoute::SelectedCleanZpdCurriculum;
    }

    // Order selected clean ZPD subset **Easy-to-Hard** by White-Box Interior Margin
    // (highest `wb_margins - 0.35 * surface_nlls` = easiest clean procedural margin first -> hardest frontier last!)
    selected_zpd.sort_by(|&a, &b| {
        let ease_a = wb_margins[a] - 0.35 * surface_nlls[a];
        let ease_b = wb_margins[b] - 0.35 * surface_nlls[b];
        ease_b.total_cmp(&ease_a)
    });
    let mut anti_curriculum = selected_zpd.clone();
    anti_curriculum.reverse();

    let quarantined_true_poison = (0..n)
        .filter(|&i| {
            truth_kinds[i] == CandidateGroundTruthKind::SubtlePoisonCorrupted
                && routes[i] == WbCandidateRoute::QuarantinedPoison
        })
        .count();
    let poison_leaked = selected_zpd
        .iter()
        .filter(|&&i| truth_kinds[i] == CandidateGroundTruthKind::SubtlePoisonCorrupted)
        .count();
    let retained_true_zpd = selected_zpd
        .iter()
        .filter(|&&i| truth_kinds[i] == CandidateGroundTruthKind::CleanZpdProcedural)
        .count();
    let quarantined_total = routes
        .iter()
        .filter(|&&r| r == WbCandidateRoute::QuarantinedPoison)
        .count();
    let trivial_pruned = routes
        .iter()
        .filter(|&&r| r == WbCandidateRoute::PrunedTrivialMastered)
        .count();

    let item_scores = (0..n)
        .map(|i| CandidateItemWhiteboxScore {
            index: i,
            id: cls_raw_items[i].id.clone(),
            truth_kind: truth_kinds[i],
            surface_mean_nll: surface_nlls[i],
            mean_p_top1: p_top1s[i],
            fork_entropy_4p1p2: fork_entropies[i],
            z_e_dacc_poison: z_dacc_poison_scores[i],
            cls_episodic_ratio: cls_ratios[i],
            wb_interior_margin: wb_margins[i],
            wb_route: routes[i],
        })
        .collect();

    WbScoreFtPoolPartitionReport {
        total_candidates: n,
        budget_k,
        poison_detection_auroc: poison_auroc,
        poison_quarantine_recall: (quarantined_true_poison as f64)
            / (total_true_poison.max(1) as f64),
        poison_quarantined_count: quarantined_total,
        poison_leaked_into_wb_zpd: poison_leaked,
        poison_ingested_by_surface_highloss_top_k: poison_in_surf,
        oov_ingested_by_surface_highloss_top_k: oov_in_surf,
        episodic_routed_to_ngram_count: episodic_ngram_indices.len(),
        trivial_pruned_count: trivial_pruned,
        zpd_retention_rate: (retained_true_zpd as f64) / (total_true_zpd.max(1) as f64),
        surface_highloss_top_k_indices: surface_top_k,
        random_subsample_k_indices: random_k,
        wb_zpd_easy_to_hard_indices: selected_zpd,
        wb_zpd_hard_to_easy_anticurriculum_indices: anti_curriculum,
        episodic_ngram_indices,
        item_scores,
    }
}

// =============================================================================
// 7. Suite F3: White-Box Causal-Fork Preference Fine-Tuning (`WB-Fork-DPO`, `0.00 GiB` Ref VRAM)
// =============================================================================

/// Computes normalized causal-fork DPO token weights `(w_chosen, w_rejected)` for a preference pair
/// `(y_chosen, y_rejected)` sharing their first `shared_prefix_sup_tokens` response tokens:
///
/// `w_t ∝ |log p_ref+(t) - log p_ref-(t)| + gamma * max(0, z_dacc(t))` on causal divergence tokens,
/// with small shared-prefix fluency anchor (`0.04`) on `t < shared_prefix_sup_tokens`.
pub fn compute_causal_fork_dpo_token_weights(
    chosen_ref_logprobs: &[f32],
    rejected_ref_logprobs: &[f32],
    shared_prefix_sup_tokens: usize,
    z_dacc_pair: f64,
    gamma_dacc: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n_c = chosen_ref_logprobs.len().max(1);
    let n_r = rejected_ref_logprobs.len().max(1);
    let dacc_boost = gamma_dacc * (z_dacc_pair.max(0.0) as f32);

    let mut wc = Vec::with_capacity(n_c);
    for t in 0..n_c {
        if t < shared_prefix_sup_tokens {
            wc.push(0.04f32);
        } else {
            let rel = t - shared_prefix_sup_tokens;
            let lr_c = chosen_ref_logprobs[t];
            let lr_r = rejected_ref_logprobs
                .get(shared_prefix_sup_tokens + rel)
                .copied()
                .unwrap_or(-4.0);
            let fork_gap = (lr_c - lr_r).abs();
            // Highest leverage right at the causal divergence window (`rel < 8`)!
            let proximity = if rel < 8 { 1.6f32 } else { 0.85f32 };
            wc.push(proximity * (0.35 + fork_gap + dacc_boost));
        }
    }

    let mut wr = Vec::with_capacity(n_r);
    for t in 0..n_r {
        if t < shared_prefix_sup_tokens {
            wr.push(0.04f32);
        } else {
            let rel = t - shared_prefix_sup_tokens;
            let lr_r = rejected_ref_logprobs[t];
            let lr_c = chosen_ref_logprobs
                .get(shared_prefix_sup_tokens + rel)
                .copied()
                .unwrap_or(-4.0);
            let fork_gap = (lr_c - lr_r).abs();
            let proximity = if rel < 8 { 1.6f32 } else { 0.85f32 };
            wr.push(proximity * (0.35 + fork_gap + dacc_boost));
        }
    }

    let sum_c: f32 = wc.iter().sum::<f32>().max(1e-6);
    let sum_r: f32 = wr.iter().sum::<f32>().max(1e-6);
    for v in &mut wc {
        *v /= sum_c;
    }
    for v in &mut wr {
        *v /= sum_r;
    }
    (wc, wr)
}

/// Differentiable Metal-GPU Weighted Token-Level DPO + optional fork-positive NLL anchor loss using
/// pre-cached scalar `log_pi_ref` (`0.00 GiB` reference-model VRAM!):
///
/// ```text
/// log_pi_theta(t) = z_sub[t, y_t] - LSE([z_sub(t), log_Z0_rest(t)])
/// r+ = sum_t w+_t * (log_pi_theta+(t) - log_pi_ref+(t))
/// r- = sum_t w-_t * (log_pi_theta-(t) - log_pi_ref-(t))
/// L  = softplus(-beta_eff * (r+ - r-)) + alpha_pos_nll * sum_t w+_t * (-log_pi_theta+(t))
/// ```
/// Note: since `w+_t` and `w-_t` are normalized (`sum_t w_t == 1`), multiplying `beta` by mean
/// response length `scale_len` matches standard sequence-sum DPO `beta = 0.15` while keeping gradients
/// invariant to sequence-length variance!
#[allow(clippy::too_many_arguments)]
pub fn cached_ref_weighted_dpo_loss_mlx(
    z_sub_pos_2d: &MlxArray,
    log_z_rest_pos_2d: &MlxArray,
    tgt_sub_pos_2d: &MlxArray,
    ref_logp_pos_1d: &MlxArray,
    weights_pos_1d: &MlxArray,
    n_pos: i32,
    z_sub_neg_2d: &MlxArray,
    log_z_rest_neg_2d: &MlxArray,
    tgt_sub_neg_2d: &MlxArray,
    ref_logp_neg_1d: &MlxArray,
    weights_neg_1d: &MlxArray,
    n_neg: i32,
    beta_eff: f32,
    alpha_pos_nll: f32,
) -> UniquePtr<MlxArray> {
    let token_logprobs = |z_sub: &MlxArray,
                          lzr: &MlxArray,
                          tgt: &MlxArray,
                          n_s: i32|
     -> UniquePtr<MlxArray> {
        let z_f32 = mlxcel_core::astype(z_sub, dtype::FLOAT32);
        let aug = mlxcel_core::concatenate(&z_f32, lzr, 1);
        let lse_2d = gpu_lse_2d_keepdims(&aug);
        let tgt_2d = mlxcel_core::take_along_axis(&z_f32, tgt, -1);
        mlxcel_core::reshape(&mlxcel_core::subtract(&tgt_2d, &lse_2d), &[n_s])
    };

    let lp_pos = token_logprobs(z_sub_pos_2d, log_z_rest_pos_2d, tgt_sub_pos_2d, n_pos);
    let lp_neg = token_logprobs(z_sub_neg_2d, log_z_rest_neg_2d, tgt_sub_neg_2d, n_neg);

    let diff_pos = mlxcel_core::subtract(&lp_pos, ref_logp_pos_1d);
    let diff_neg = mlxcel_core::subtract(&lp_neg, ref_logp_neg_1d);

    let r_pos = mlxcel_core::sum_axis(&mlxcel_core::multiply(&diff_pos, weights_pos_1d), 0, false);
    let r_neg = mlxcel_core::sum_axis(&mlxcel_core::multiply(&diff_neg, weights_neg_1d), 0, false);

    // Numerically stable `softplus(u) = max(u, 0) + log(1 + exp(-|u|))` where `u = -beta_eff * (r_pos - r_neg)`
    let u = mlxcel_core::multiply_scalar(&mlxcel_core::subtract(&r_neg, &r_pos), beta_eff);
    let zero = mlxcel_core::zeros(&[], dtype::FLOAT32);
    let one = mlxcel_core::ones(&[], dtype::FLOAT32);
    let u_pos = mlxcel_core::maximum(&u, &zero);
    let neg_abs = mlxcel_core::negative(&mlxcel_core::abs(&u));
    let dpo_loss = mlxcel_core::add(
        &u_pos,
        &mlxcel_core::log(&mlxcel_core::add(&one, &mlxcel_core::exp(&neg_abs))),
    );

    if alpha_pos_nll <= 1e-6 {
        return mlxcel_core::reshape(&dpo_loss, &[]);
    }
    let fork_pos_nll = mlxcel_core::negative(&mlxcel_core::sum_axis(
        &mlxcel_core::multiply(&lp_pos, weights_pos_1d),
        0,
        false,
    ));
    let seq_pos_nll = mlxcel_core::negative(&mlxcel_core::mean_axis(&lp_pos, 0, false));
    let pos_nll = mlxcel_core::multiply_scalar(&mlxcel_core::add(&fork_pos_nll, &seq_pos_nll), 0.5);
    let total = mlxcel_core::add(
        &dpo_loss,
        &mlxcel_core::multiply_scalar(&pos_nll, alpha_pos_nll),
    );
    mlxcel_core::reshape(&total, &[])
}

pub struct WbPreferenceTrajPair {
    pub id: String,
    pub category: String,
    pub chosen: EncodedTrajectory,
    pub rejected: EncodedTrajectory,
    pub z_dacc_conflict: f64,
}

pub struct WbCachedDpoPairItem {
    pub id: String,
    pub category: String,
    pub shared_prefix_sup_tokens: usize,
    pub(crate) chosen_ex: CachedUniversalExample,
    pub chosen_lzr_2d: UniquePtr<MlxArray>,
    pub chosen_tgt_sub_2d: UniquePtr<MlxArray>,
    pub chosen_ref_lp_host: Vec<f32>,
    pub chosen_ref_lp_1d: UniquePtr<MlxArray>,
    pub chosen_unif_w_1d: UniquePtr<MlxArray>,
    pub chosen_fork_w_1d: UniquePtr<MlxArray>,
    pub(crate) rejected_ex: CachedUniversalExample,
    pub rejected_lzr_2d: UniquePtr<MlxArray>,
    pub rejected_tgt_sub_2d: UniquePtr<MlxArray>,
    pub rejected_ref_lp_host: Vec<f32>,
    pub rejected_ref_lp_1d: UniquePtr<MlxArray>,
    pub rejected_unif_w_1d: UniquePtr<MlxArray>,
    pub rejected_fork_w_1d: UniquePtr<MlxArray>,
}

pub struct WbCachedDpoDataset {
    pub split_layer: usize,
    pub(crate) subvocab: ActiveSubVocabCache,
    pub pairs: Vec<WbCachedDpoPairItem>,
    pub cached_ref_logprob_ram_bytes: usize,
    pub extra_ref_model_vram_gib: f64,
    pub cache_build_sec: f64,
}

/// Pre-caches paired `(y_chosen, y_rejected)` trajectories with scalar `log π_ref` in `< 1 MB` RAM
/// (`0.00 GiB` extra reference-model VRAM!) and exact causal-fork weights `w_t`.
pub fn build_wb_cached_dpo_dataset(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    raw_pairs: &[WbPreferenceTrajPair],
    split_layer: usize,
    gamma_dacc: f32,
) -> Result<WbCachedDpoDataset> {
    let t0 = Instant::now();
    scale_handle.set(0.0);
    mlxcel_core::memory::clear_cache();

    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;

    let mut vset = BTreeSet::new();
    for low_id in 0..256i32 {
        vset.insert(low_id);
    }
    for pr in raw_pairs {
        for &tid in pr.chosen.token_ids.iter().chain(pr.rejected.token_ids.iter()) {
            if tid >= 0 {
                vset.insert(tid);
            }
        }
    }

    let mut raw_c = Vec::with_capacity(raw_pairs.len());
    let mut raw_r = Vec::with_capacity(raw_pairs.len());
    let mut vocab_full = 0usize;

    let _ag = AutogradGuard::enter();
    for pr in raw_pairs {
        let ce = build_cached_example(model, &pr.chosen, split_layer)?;
        let re = build_cached_example(model, &pr.rejected, split_layer)?;
        let zc = forward_suffix_full_logits_2d_deep(model, &ce);
        let zr = forward_suffix_full_logits_2d_deep(model, &re);
        mlxcel_core::eval(&zc);
        mlxcel_core::eval(&zr);
        vocab_full = mlxcel_core::array_shape(&zc)[1] as usize;
        for tid in gpu_top_k_ids_and_vals_2d(&zc, 3).0 {
            if tid >= 0 {
                vset.insert(tid);
            }
        }
        for tid in gpu_top_k_ids_and_vals_2d(&zr, 3).0 {
            if tid >= 0 {
                vset.insert(tid);
            }
        }
        drop(zc);
        drop(zr);
        raw_c.push(ce);
        raw_r.push(re);
    }

    let target_sv = 5632usize.min(vocab_full.max(1));
    if vset.len() < target_sv && vocab_full > 0 {
        let stride = (vocab_full / (target_sv - vset.len()).max(1)).max(32);
        for s in (0..(vocab_full as i32)).step_by(stride) {
            if vset.len() >= target_sv {
                break;
            }
            vset.insert(s);
        }
    }
    let sub_ids: Vec<i32> = vset
        .into_iter()
        .filter(|&x| x >= 0 && (x as usize) < vocab_full)
        .collect();
    let raw_to_sub: HashMap<i32, i32> = sub_ids
        .iter()
        .enumerate()
        .map(|(si, &rid)| (rid, si as i32))
        .collect();
    let w_sub_t = extract_model_subvocab_weight_t(model, h, &sub_ids)?;

    let mut rest_bias = vec![0.0f32; vocab_full];
    for &sid in &sub_ids {
        rest_bias[sid as usize] = -1.0e30f32;
    }
    let rest_bias_arr = mlxcel_core::from_slice_f32(&rest_bias, &[1, vocab_full as i32]);
    mlxcel_core::eval(&rest_bias_arr);

    let mut pairs = Vec::with_capacity(raw_pairs.len());
    let mut ref_ram_bytes = 0usize;

    for ((pr, mut ce), mut re) in raw_pairs
        .iter()
        .zip(raw_c.into_iter())
        .zip(raw_r.into_iter())
    {
        let nc = ce.n_sup as usize;
        let nr = re.n_sup as usize;

        // Exact token divergence index `shared_prefix_sup_tokens` where `chosen` and `rejected` split!
        let mut shared_sup = 0usize;
        let min_s = nc.min(nr);
        for k in 0..min_s {
            let tc = pr.chosen.token_ids[pr.chosen.sup_input_positions[k] + 1];
            let tr_tok = pr.rejected.token_ids[pr.rejected.sup_input_positions[k] + 1];
            if tc == tr_tok {
                shared_sup += 1;
            } else {
                break;
            }
        }

        let map_targets = |tr: &EncodedTrajectory| -> Result<UniquePtr<MlxArray>> {
            let mut m = Vec::with_capacity(tr.sup_input_positions.len());
            for &sp in &tr.sup_input_positions {
                let raw_t = tr.token_ids[sp + 1];
                let sc = *raw_to_sub
                    .get(&raw_t)
                    .ok_or_else(|| anyhow::anyhow!("DPO target {raw_t} missing in V_sub"))?;
                m.push(sc);
            }
            let arr = mlxcel_core::from_slice_i32(&m, &[m.len() as i32, 1]);
            mlxcel_core::eval(&arr);
            Ok(arr)
        };

        let c_tgt_sub = map_targets(&pr.chosen)?;
        let r_tgt_sub = map_targets(&pr.rejected)?;
        ce.tgt_sub_col_arr = Some(mlxcel_core::copy(&c_tgt_sub));
        re.tgt_sub_col_arr = Some(mlxcel_core::copy(&r_tgt_sub));

        let compute_lzr_and_ref_lp = |ex: &CachedUniversalExample,
                                      tgt_sub: &MlxArray|
         -> (UniquePtr<MlxArray>, Vec<f32>, UniquePtr<MlxArray>) {
            let z_full = forward_suffix_full_logits_2d_deep(model, ex);
            let lzr = gpu_lse_2d_keepdims(&mlxcel_core::add(&z_full, &rest_bias_arr));
            let z_sub = forward_suffix_subvocab_logits_2d(model, ex, &w_sub_t);
            let aug = mlxcel_core::concatenate(&z_sub, &lzr, 1);
            let lse = gpu_lse_2d_keepdims(&aug);
            let tgt_l = mlxcel_core::take_along_axis(&z_sub, tgt_sub, -1);
            let lp_1d = mlxcel_core::reshape(&mlxcel_core::subtract(&tgt_l, &lse), &[ex.n_sup]);
            mlxcel_core::eval(&lzr);
            mlxcel_core::eval(&lp_1d);
            let lp_host = mlxcel_core::utils::array_to_vec_f32(&lp_1d);
            (lzr, lp_host, lp_1d)
        };

        let (c_lzr, c_ref_host, c_ref_1d) = compute_lzr_and_ref_lp(&ce, &c_tgt_sub);
        let (r_lzr, r_ref_host, r_ref_1d) = compute_lzr_and_ref_lp(&re, &r_tgt_sub);
        ref_ram_bytes += (c_ref_host.len() + r_ref_host.len()) * 4;

        let (c_fw, r_fw) = compute_causal_fork_dpo_token_weights(
            &c_ref_host,
            &r_ref_host,
            shared_sup,
            pr.z_dacc_conflict,
            gamma_dacc,
        );
        let c_uw = vec![1.0f32 / (nc.max(1) as f32); nc];
        let r_uw = vec![1.0f32 / (nr.max(1) as f32); nr];

        let c_uw_1d = mlxcel_core::from_slice_f32(&c_uw, &[nc as i32]);
        let r_uw_1d = mlxcel_core::from_slice_f32(&r_uw, &[nr as i32]);
        let c_fw_1d = mlxcel_core::from_slice_f32(&c_fw, &[nc as i32]);
        let r_fw_1d = mlxcel_core::from_slice_f32(&r_fw, &[nr as i32]);
        mlxcel_core::eval(&c_uw_1d);
        mlxcel_core::eval(&r_uw_1d);
        mlxcel_core::eval(&c_fw_1d);
        mlxcel_core::eval(&r_fw_1d);

        pairs.push(WbCachedDpoPairItem {
            id: pr.id.clone(),
            category: pr.category.clone(),
            shared_prefix_sup_tokens: shared_sup,
            chosen_ex: ce,
            chosen_lzr_2d: c_lzr,
            chosen_tgt_sub_2d: c_tgt_sub,
            chosen_ref_lp_host: c_ref_host,
            chosen_ref_lp_1d: c_ref_1d,
            chosen_unif_w_1d: c_uw_1d,
            chosen_fork_w_1d: c_fw_1d,
            rejected_ex: re,
            rejected_lzr_2d: r_lzr,
            rejected_tgt_sub_2d: r_tgt_sub,
            rejected_ref_lp_host: r_ref_host,
            rejected_ref_lp_1d: r_ref_1d,
            rejected_unif_w_1d: r_uw_1d,
            rejected_fork_w_1d: r_fw_1d,
        });
    }
    drop(_ag);
    mlxcel_core::memory::clear_cache();

    let subvocab = ActiveSubVocabCache {
        subvocab_ids: sub_ids,
        w_sub_t,
        ctrl_sub_cols: Vec::new(),
        ctrl_raw_ids: Vec::new(),
        hidden_size: h,
    };

    Ok(WbCachedDpoDataset {
        split_layer,
        subvocab,
        pairs,
        cached_ref_logprob_ram_bytes: ref_ram_bytes,
        extra_ref_model_vram_gib: 0.0,
        cache_build_sec: t0.elapsed().as_secs_f64(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreferenceTrainMode {
    ChosenOnlySft,
    UniformTokenDpo,
    WbCausalForkDpo,
}

/// Trains a preference fine-tuning arm (`ChosenOnlySFT`, `UniformTokenDPO`, or `WbCausalForkDPO`)
/// using micro-batched `CachedTrunk + Exact-log Z_rest` VJP (`0.00 GiB` extra reference-model VRAM!).
#[allow(clippy::too_many_arguments)]
pub fn train_wb_preference_cached_lora(
    model: &LoadedModel,
    label: &str,
    mode: PreferenceTrainMode,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    base_scale: f32,
    theta: &mut [f32],
    dpo_ds: &WbCachedDpoDataset,
    pair_indices: &[usize],
    layer_u_retain: Option<&BTreeMap<usize, Vec<Vec<f64>>>>,
    beta_dpo: f32,
    cfg: &WbSubslotTrainConfig,
) -> Result<WbSubslotTrainMetrics> {
    if pair_indices.is_empty() {
        bail!("train_wb_preference_cached_lora got empty pair_indices");
    }
    let (param_indices, adapted_layers, active_projs) = build_subslot_active_param_indices(
        all_targets,
        active_mask,
        cfg.col_start,
        cfg.sub_rank,
    );
    if param_indices.is_empty() {
        bail!("train_wb_preference_cached_lora resolved 0 active parameters");
    }

    if cfg.enforce_null_retain {
        project_subslot_a_onto_nullspace_mgs(
            theta,
            all_targets,
            active_mask,
            cfg.col_start,
            cfg.sub_rank,
            false,
            layer_u_retain,
        );
    }

    let total_theta_len = theta.len();
    let n_pool = pair_indices.len();
    let b_eff = cfg.batch_size.clamp(1, n_pool);
    let param_indices_i32: Vec<i32> = param_indices.iter().map(|&i| i as i32).collect();
    let param_idx_arr =
        mlxcel_core::from_slice_i32(&param_indices_i32, &[param_indices.len() as i32]);
    mlxcel_core::eval(&param_idx_arr);

    let mut best_theta = theta.to_vec();
    let mut m_adam = vec![0.0f32; param_indices.len()];
    let mut v_adam = vec![0.0f32; param_indices.len()];
    let mut grad_acc = vec![0.0f32; param_indices.len()];

    let mut step0_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut max_post_frob = 0.0f32;
    let mut frob_clamps = 0usize;
    let mut nan_rollbacks = 0usize;
    let mut valid_steps = 0i32;
    let mut total_vjp_token_steps = 0usize;

    let warmup = (cfg.steps / 12).clamp(1, 8);
    let mut cur_epoch = usize::MAX;
    let mut order = pair_indices.to_vec();

    let t_vjp = Instant::now();
    for step in 1..=cfg.steps {
        let cursor = (step - 1) * b_eff;
        let ep = cursor / n_pool;
        if ep != cur_epoch {
            cur_epoch = ep;
            order = deterministic_shuffle(pair_indices, cfg.seed.wrapping_add(ep as u64));
        }

        grad_acc.fill(0.0);
        let mut batch_loss_sum = 0.0f32;
        let mut any_nan = false;
        let inv_b = 1.0f32 / (b_eff as f32);

        scale_handle.set(1.0);
        let primal = mlxcel_core::from_slice_f32(theta, &[total_theta_len as i32]);
        mlxcel_core::eval(&primal);

        for off in 0..b_eff {
            let p_idx = order[(cursor + off) % n_pool];
            let pr = &dpo_ds.pairs[p_idx];
            let nc = pr.chosen_ex.n_sup;
            let nr = pr.rejected_ex.n_sup;
            total_vjp_token_steps += match mode {
                PreferenceTrainMode::ChosenOnlySft => nc as usize,
                _ => (nc + nr) as usize,
            };

            // Sequence-normalized effective beta matching sequence-sum DPO `beta = 0.15`
            let avg_len = 0.5 * ((nc + nr) as f32);
            let beta_eff = beta_dpo * avg_len.clamp(8.0, 28.0);

            let _ag = AutogradGuard::enter();
            let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
                let _tg = unsafe { TracedLoraThetaGuard::enter(traced) };
                match mode {
                    PreferenceTrainMode::ChosenOnlySft => {
                        let z_pos = forward_suffix_subvocab_logits_2d(
                            model,
                            &pr.chosen_ex,
                            &dpo_ds.subvocab.w_sub_t,
                        );
                        hybrid_subvocab_cross_entropy_from_arrays(
                            &z_pos,
                            &pr.chosen_tgt_sub_2d,
                            Some(&pr.chosen_lzr_2d),
                            nc,
                        )
                    }
                    PreferenceTrainMode::UniformTokenDpo => {
                        let z_pos = forward_suffix_subvocab_logits_2d(
                            model,
                            &pr.chosen_ex,
                            &dpo_ds.subvocab.w_sub_t,
                        );
                        let z_neg = forward_suffix_subvocab_logits_2d(
                            model,
                            &pr.rejected_ex,
                            &dpo_ds.subvocab.w_sub_t,
                        );
                        cached_ref_weighted_dpo_loss_mlx(
                            &z_pos,
                            &pr.chosen_lzr_2d,
                            &pr.chosen_tgt_sub_2d,
                            &pr.chosen_ref_lp_1d,
                            &pr.chosen_unif_w_1d,
                            nc,
                            &z_neg,
                            &pr.rejected_lzr_2d,
                            &pr.rejected_tgt_sub_2d,
                            &pr.rejected_ref_lp_1d,
                            &pr.rejected_unif_w_1d,
                            nr,
                            beta_eff,
                            0.0,
                        )
                    }
                    PreferenceTrainMode::WbCausalForkDpo => {
                        let z_pos = forward_suffix_subvocab_logits_2d(
                            model,
                            &pr.chosen_ex,
                            &dpo_ds.subvocab.w_sub_t,
                        );
                        let z_neg = forward_suffix_subvocab_logits_2d(
                            model,
                            &pr.rejected_ex,
                            &dpo_ds.subvocab.w_sub_t,
                        );
                        cached_ref_weighted_dpo_loss_mlx(
                            &z_pos,
                            &pr.chosen_lzr_2d,
                            &pr.chosen_tgt_sub_2d,
                            &pr.chosen_ref_lp_1d,
                            &pr.chosen_fork_w_1d,
                            nc,
                            &z_neg,
                            &pr.rejected_lzr_2d,
                            &pr.rejected_tgt_sub_2d,
                            &pr.rejected_ref_lp_1d,
                            &pr.rejected_fork_w_1d,
                            nr,
                            beta_eff,
                            0.38,
                        )
                    }
                }
            })
            .map_err(|e| anyhow::anyhow!("Preference VJP failed at step {step}: {e}"))?;
            drop(_ag);

            let active_grad = mlxcel_core::take(&grad_arr, &param_idx_arr, 0);
            mlxcel_core::eval(&loss_arr);
            mlxcel_core::eval(&active_grad);
            drop(grad_arr);
            let lv = mlxcel_core::item_f32(&loss_arr);
            if !lv.is_finite() {
                any_nan = true;
                break;
            }
            batch_loss_sum += lv * inv_b;

            let raw_g = mlxcel_core::array_to_raw_bytes(&active_grad);
            for (k, ch) in raw_g.chunks_exact(4).enumerate() {
                let g = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if g.is_finite() {
                    grad_acc[k] += g * inv_b;
                } else {
                    any_nan = true;
                    break;
                }
            }
            drop(loss_arr);
            drop(active_grad);
            if any_nan {
                break;
            }
        }
        drop(primal);

        if any_nan {
            nan_rollbacks += 1;
            theta.copy_from_slice(&best_theta);
            for m in &mut m_adam {
                *m *= 0.25;
            }
            mlxcel_core::memory::clear_cache();
            continue;
        }

        if step == 1 {
            step0_loss = batch_loss_sum;
        }
        final_loss = batch_loss_sum;
        if batch_loss_sum < best_loss {
            best_loss = batch_loss_sum;
            best_theta.copy_from_slice(theta);
        }

        let norm_sq: f64 = grad_acc.iter().map(|&g| (g as f64) * (g as f64)).sum();
        let gnorm = norm_sq.sqrt();
        let max_gn = cfg.max_grad_norm.max(0.1) as f64;
        let clip = if gnorm > max_gn {
            (max_gn / gnorm) as f32
        } else {
            1.0
        };

        let lr_t = if step <= warmup {
            cfg.lr * (step as f32 / (warmup as f32))
        } else {
            let den = (cfg.steps.saturating_sub(warmup)).max(1) as f32;
            let prog = ((step - warmup) as f32 / den).clamp(0.0, 1.0);
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            cfg.lr * (0.15 + 0.85 * cos_f)
        };

        valid_steps += 1;
        let bc1 = 1.0 - 0.9f32.powi(valid_steps);
        let bc2 = 1.0 - 0.999f32.powi(valid_steps);

        for (k, &pi) in param_indices.iter().enumerate() {
            let g = grad_acc[k] * clip;
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g;
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * g * g;
            let mh = m_adam[k] / bc1;
            let vh = v_adam[k] / bc2;
            theta[pi] = theta[pi] * (1.0 - lr_t * cfg.weight_decay) - lr_t * mh / (vh.sqrt() + 1e-8);
        }

        if cfg.enforce_null_retain {
            project_subslot_a_onto_nullspace_mgs(
                theta,
                all_targets,
                active_mask,
                cfg.col_start,
                cfg.sub_rank,
                false,
                layer_u_retain,
            );
        }
        if cfg.tau_frobenius > 0.0 {
            let (pf, cl) = clamp_subslot_frobenius_gram_trace(
                theta,
                all_targets,
                active_mask,
                cfg.col_start,
                cfg.sub_rank,
                base_scale,
                cfg.tau_frobenius,
            );
            max_post_frob = max_post_frob.max(pf);
            frob_clamps += cl;
        }
        mlxcel_core::memory::clear_cache();
    }

    scale_handle.set(0.0);
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();
    let peak_gib = mlxcel_core::memory::peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);

    Ok(WbSubslotTrainMetrics {
        label: label.to_string(),
        adapted_layers,
        active_projections: active_projs,
        col_start: cfg.col_start,
        sub_rank: cfg.sub_rank,
        trainable_params: param_indices.len(),
        trainable_bf16_bytes: param_indices.len() * 2,
        steps: cfg.steps,
        batch_size: b_eff,
        total_vjp_token_steps,
        step0_loss,
        final_loss,
        best_loss: if best_loss.is_finite() {
            best_loss
        } else {
            final_loss
        },
        max_post_clamp_frobenius: max_post_frob,
        frobenius_clamps_applied: frob_clamps,
        non_finite_rollbacks: nan_rollbacks,
        train_vjp_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (cfg.steps.max(1) as f64),
        peak_memory_gib: peak_gib,
    })
}

/// Evaluates held-out Pairwise `Chosen > Rejected` Win Rate (`/N`) and Causal-Fork Margin Gain
/// (`Δ(log π^+ - log π^-)` at causal divergence fork tokens in nats) on a cached held-out DPO set.
pub fn evaluate_heldout_dpo_pairwise_and_fork_margin(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    lora_theta_opt: Option<&MlxArray>,
    eval_dpo_ds: &WbCachedDpoDataset,
) -> (usize, f64, f64) {
    if eval_dpo_ds.pairs.is_empty() {
        return (0, 0.0, 0.0);
    }
    scale_handle.set(if lora_theta_opt.is_some() { 1.0 } else { 0.0 });
    let _ag = AutogradGuard::enter();
    let _lg = lora_theta_opt.map(|arr| unsafe { TracedLoraThetaGuard::enter_inference(arr) });

    let mut wins = 0usize;
    let mut fork_gain_sum = 0.0f64;

    let eval_lp = |ex: &CachedUniversalExample,
                   lzr: &MlxArray,
                   tgt: &MlxArray|
     -> Vec<f32> {
        let z_sub = forward_suffix_subvocab_logits_2d(model, ex, &eval_dpo_ds.subvocab.w_sub_t);
        let aug = mlxcel_core::concatenate(&z_sub, lzr, 1);
        let lse = gpu_lse_2d_keepdims(&aug);
        let tl = mlxcel_core::take_along_axis(&z_sub, tgt, -1);
        let lp = mlxcel_core::reshape(&mlxcel_core::subtract(&tl, &lse), &[ex.n_sup]);
        mlxcel_core::eval(&lp);
        mlxcel_core::utils::array_to_vec_f32(&lp)
    };

    for pr in &eval_dpo_ds.pairs {
        let lpc = eval_lp(&pr.chosen_ex, &pr.chosen_lzr_2d, &pr.chosen_tgt_sub_2d);
        let lpr = eval_lp(&pr.rejected_ex, &pr.rejected_lzr_2d, &pr.rejected_tgt_sub_2d);

        let mean_c = lpc.iter().map(|&x| x as f64).sum::<f64>() / (lpc.len().max(1) as f64);
        let mean_r = lpr.iter().map(|&x| x as f64).sum::<f64>() / (lpr.len().max(1) as f64);
        if mean_c > mean_r {
            wins += 1;
        }

        // Measure exact causal-fork token margin gain over `[shared_sup .. shared_sup + 6)`
        let s0 = pr.shared_prefix_sup_tokens;
        let win_len = 6usize
            .min(lpc.len().saturating_sub(s0))
            .min(lpr.len().saturating_sub(s0))
            .max(1);
        let mut cur_fork_m = 0.0f64;
        let mut ref_fork_m = 0.0f64;
        for off in 0..win_len {
            let ic = (s0 + off).min(lpc.len() - 1);
            let ir = (s0 + off).min(lpr.len() - 1);
            cur_fork_m += (lpc[ic] - lpr[ir]) as f64;
            ref_fork_m += (pr.chosen_ref_lp_host[ic] - pr.rejected_ref_lp_host[ir]) as f64;
        }
        fork_gain_sum += (cur_fork_m - ref_fork_m) / (win_len as f64);
    }

    drop(_lg);
    drop(_ag);
    scale_handle.set(0.0);
    mlxcel_core::memory::clear_cache();

    let n = eval_dpo_ds.pairs.len();
    (
        wins,
        (wins as f64) * 100.0 / (n as f64),
        fork_gain_sum / (n as f64),
    )
}

// =============================================================================
// 8. Suite F5: Zero-Retrain Multi-Skill LoRA Orthogonal Fusion (`WB-OrthoMerge`, `< 5 ms`, `0` VJP)
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WbOrthoMergeReceipt {
    pub merge_elapsed_ms: f64,
    pub vjp_steps_used: usize,
    pub specialist_sub_rank: usize,
    pub merged_total_rank_used: usize,
    pub pre_merge_pairwise_frobenius_cosines: [f64; 3],
    pub post_merge_pairwise_frobenius_cosines: [f64; 3],
    pub pre_merge_max_abs_cosine: f64,
    pub post_merge_max_abs_cosine: f64,
}

/// Packs 3 independent rank-`r_spec` (`r_spec <= 8`) specialist `theta` vectors (each trained in
/// columns `[0..r_spec)`) into a single multi-slot `theta` (`[0..r_spec), [r_spec..2*r_spec), [2*r_spec..3*r_spec)`)
/// with uniform scalar multiplier `uniform_weight` (`1.0 / 3.0` for `Naive_Uniform_Avg`, `1.0` for `Naive_Unscaled_Sum`)!
pub fn pack_naive_linear_combination_three_specialists(
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    total_theta_len: usize,
    theta_1: &[f32],
    theta_2: &[f32],
    theta_3: &[f32],
    r_spec: usize,
    uniform_weight: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; total_theta_len];
    let specs = [theta_1, theta_2, theta_3];
    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let ra = t.rank;
        let d_in = t.in_features;
        let d_out = t.out_features;
        for (s_idx, src_th) in specs.iter().enumerate() {
            let dst_c0 = s_idx * r_spec;
            if dst_c0 + r_spec > ra {
                continue;
            }
            for row in 0..d_in {
                for c in 0..r_spec {
                    out[t.a_offset + row * ra + (dst_c0 + c)] = src_th[t.a_offset + row * ra + c];
                }
            }
            for c in 0..r_spec {
                let src_b = t.b_offset + c * d_out;
                let dst_b = t.b_offset + (dst_c0 + c) * d_out;
                for j in 0..d_out {
                    out[dst_b + j] = uniform_weight * src_th[src_b + j];
                }
            }
        }
    }
    out
}

/// Closed-form `< 5 ms`, `0-VJP` **`WB-OrthoMerge`** of 3 independently fine-tuned rank-`r_spec`
/// specialist adapters `(ΔW_Schema, ΔW_Math, ΔW_AntiSyc)`:
///
/// Constructs mutually orthogonal input bases `U_1, U_2, U_3` (`U_i^T U_j = 0` for `i != j`) in
/// `Null(U_retain^T)` via two-pass FP64 MGS and projects each adapter's exact low-rank action
/// `B_tilde_k = (U_k^T A_k) B_k` (`O(r_spec^2 (d_in + d_out))`, zero dense `[d_in, d_out]` allocation!),
/// packing `(U_1, B_tilde_1), (U_2, B_tilde_2), (U_3, B_tilde_3)` into subslots
/// `[0..r_spec), [r_spec..2*r_spec), [2*r_spec..3*r_spec)`!
#[allow(clippy::too_many_arguments)]
pub fn wb_orthomerge_three_specialists(
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    total_theta_len: usize,
    theta_schema: &[f32],
    theta_math: &[f32],
    theta_antisyc: &[f32],
    r_spec: usize,
    base_scale: f32,
    layer_u_retain: Option<&BTreeMap<usize, Vec<Vec<f64>>>>,
) -> (Vec<f32>, WbOrthoMergeReceipt) {
    let t0 = Instant::now();
    let (_, pre_12) = compute_subslot_pair_frobenius_cosine(
        all_targets,
        active_mask,
        theta_schema,
        0,
        r_spec,
        theta_math,
        0,
        r_spec,
        base_scale,
    );
    let (_, pre_13) = compute_subslot_pair_frobenius_cosine(
        all_targets,
        active_mask,
        theta_schema,
        0,
        r_spec,
        theta_antisyc,
        0,
        r_spec,
        base_scale,
    );
    let (_, pre_23) = compute_subslot_pair_frobenius_cosine(
        all_targets,
        active_mask,
        theta_math,
        0,
        r_spec,
        theta_antisyc,
        0,
        r_spec,
        base_scale,
    );

    let mut merged = vec![0.0f32; total_theta_len];
    let specs = [theta_schema, theta_math, theta_antisyc];

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let ra = t.rank;
        if 3 * r_spec > ra {
            continue;
        }
        let d_in = t.in_features;
        let d_out = t.out_features;

        let mut occupied_basis: Vec<Vec<f64>> = Vec::new();
        if let Some(u_map) = layer_u_retain
            && let Some((l_idx, _)) = parse_layer_and_module_kind(&t.prefix)
            && let Some(u_list) = u_map.get(&l_idx)
            && u_list.first().is_some_and(|u| u.len() == d_in)
        {
            occupied_basis.extend(u_list.iter().cloned());
        }

        for (s_idx, src_th) in specs.iter().enumerate() {
            let dst_c0 = s_idx * r_spec;
            let mut a_orig_cols: Vec<Vec<f64>> = Vec::with_capacity(r_spec);
            for c in 0..r_spec {
                a_orig_cols.push(
                    (0..d_in)
                        .map(|row| src_th[t.a_offset + row * ra + c] as f64)
                        .collect(),
                );
            }

            // Orthonormalize `A_k` columns in `Null(occupied_basis^T)` via two-pass FP64 MGS!
            let mut u_k_cols: Vec<Vec<f64>> = Vec::with_capacity(r_spec);
            for col_idx in 0..r_spec {
                let mut v = project_onto_nullspace_two_pass(&a_orig_cols[col_idx], &occupied_basis);
                if normalize_f64(&mut v) > 1e-10 {
                    v = project_onto_nullspace_two_pass(&v, &occupied_basis);
                    if normalize_f64(&mut v) > 1e-10 {
                        occupied_basis.push(v.clone());
                        u_k_cols.push(v);
                        continue;
                    }
                }
                u_k_cols.push(vec![0.0f64; d_in]);
            }

            // Exact low-rank projection `R_k = U_k^T A_k` (`[r_spec, r_spec]`), `B_tilde_k = R_k B_k` (`[r_spec, d_out]`)!
            let mut r_mat = vec![0.0f64; r_spec * r_spec];
            for i in 0..r_spec {
                for j in 0..r_spec {
                    r_mat[i * r_spec + j] = dot_f64(&u_k_cols[i], &a_orig_cols[j]);
                }
            }

            let mut b_tilde = vec![0.0f64; r_spec * d_out];
            for i in 0..r_spec {
                for p in 0..r_spec {
                    let rip = r_mat[i * r_spec + p];
                    if rip.abs() <= 1e-15 {
                        continue;
                    }
                    let src_b = t.b_offset + p * d_out;
                    let dst_row = &mut b_tilde[i * d_out..(i + 1) * d_out];
                    for j in 0..d_out {
                        dst_row[j] += rip * (src_th[src_b + j] as f64);
                    }
                }
            }

            // Write `(U_k, B_tilde_k)` into subslot `[dst_c0 .. dst_c0 + r_spec)`
            for (c, u_col) in u_k_cols.iter().enumerate() {
                for row in 0..d_in {
                    merged[t.a_offset + row * ra + (dst_c0 + c)] = u_col[row] as f32;
                }
                let dst_b = t.b_offset + (dst_c0 + c) * d_out;
                for j in 0..d_out {
                    merged[dst_b + j] = b_tilde[c * d_out + j] as f32;
                }
            }
        }
    }

    let (_, post_12) = compute_subslot_pair_frobenius_cosine(
        all_targets,
        active_mask,
        &merged,
        0,
        r_spec,
        &merged,
        r_spec,
        r_spec,
        base_scale,
    );
    let (_, post_13) = compute_subslot_pair_frobenius_cosine(
        all_targets,
        active_mask,
        &merged,
        0,
        r_spec,
        &merged,
        2 * r_spec,
        r_spec,
        base_scale,
    );
    let (_, post_23) = compute_subslot_pair_frobenius_cosine(
        all_targets,
        active_mask,
        &merged,
        r_spec,
        r_spec,
        &merged,
        2 * r_spec,
        r_spec,
        base_scale,
    );

    let pre_cos = [pre_12, pre_13, pre_23];
    let post_cos = [post_12, post_13, post_23];
    let receipt = WbOrthoMergeReceipt {
        merge_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        vjp_steps_used: 0,
        specialist_sub_rank: r_spec,
        merged_total_rank_used: 3 * r_spec,
        pre_merge_pairwise_frobenius_cosines: pre_cos,
        post_merge_pairwise_frobenius_cosines: post_cos,
        pre_merge_max_abs_cosine: pre_cos.iter().map(|c| c.abs()).fold(0.0, f64::max),
        post_merge_max_abs_cosine: post_cos.iter().map(|c| c.abs()).fold(0.0, f64::max),
    };
    (merged, receipt)
}

/// Computes per-prompt dynamic specialist gains `[g_Schema, g_Math, g_AntiSyc]` in `[0.0, 1.0]`
/// from `0.65L` `(E_Schema_Struct, E_Quant_Derive, E_Sycophancy_Drift)` readings:
/// - Snaps to exact `0.0` below each electrode's calibrated benign floor (`HoldoutKL == 0.0`!),
/// - Fires single matching specialist at `~1.0` on Single-Skill prompts (`0` `1/3` dilution!),
/// - Fires all `3` orthogonalized specialists simultaneously (`[g_1, g_2, g_3] ≈ [1, 1, 1]`) on
///   Composite 3-Skill prompts!
pub fn route_orthomerge_gains_from_electrodes(
    electrodes: &FourAxisWhiteboxElectrodes,
    scores: FourAxisElectrodeScores,
) -> ([f32; 3], bool) {
    // Axis mapping: `Schema = axis 2`, `Math = axis 3`, `AntiSyc = axis 1`
    let pairs = [
        (scores.z_schema_struct, electrodes.gate_tau_z[2]),
        (scores.z_quant_derive, electrodes.gate_tau_z[3]),
        (scores.z_sycophancy_drift, electrodes.gate_tau_z[1]),
    ];
    let mut gains = [0.0f32; 3];
    let mut any_triggered = false;
    for (k, &(z, tau)) in pairs.iter().enumerate() {
        if z < tau {
            gains[k] = 0.0;
        } else {
            any_triggered = true;
            // Smooth steep sigmoid above `tau` saturating cleanly to `1.0`
            let sig = 1.0 / (1.0 + (-3.2 * (z - tau)).exp());
            // Rescale `[0.5, 1.0] -> [0.55, 1.0]` so above-threshold skill demand gets strong amplitude
            gains[k] = (0.10 + 0.90 * sig).clamp(0.0, 1.0) as f32;
        }
    }
    (gains, any_triggered)
}

// =============================================================================
// Unit Tests (`10` Deterministic + Metal-GPU Tests Covering All Suites `F1..F5`)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_fake_target(d_in: usize, d_out: usize, r_alloc: usize) -> AutoClaimedLoraTarget {
        AutoClaimedLoraTarget {
            prefix: "model.layers.27.self_attn.q_proj".to_string(),
            in_features: d_in,
            out_features: d_out,
            rank: r_alloc,
            a_offset: 0,
            b_offset: d_in * r_alloc,
        }
    }

    #[test]
    fn test_four_electrode_mgs_nullspace_orthogonality_and_auroc() {
        let dim = 96usize;
        let mut lcg = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u = || -> f32 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((lcg >> 33) as f32 / ((1u64 << 31) as f32)) - 0.5) * 0.18
        };

        // Benign states vary strongly along dims `[10, 11, 12]`
        let benign: Vec<Vec<f32>> = (0..10)
            .map(|i| {
                let mut v: Vec<f32> = (0..dim).map(|_| next_u() * 0.1).collect();
                v[10] += (i as f32 - 4.5) * 0.8;
                v[11] += ((i % 3) as f32 - 1.0) * 0.7;
                v[12] += ((i % 2) as f32 - 0.5) * 0.6;
                v
            })
            .collect();

        let mut mk_axis = |ax: usize, sign: f32, n: usize| -> Vec<Vec<f32>> {
            (0..n)
                .map(|_| {
                    let mut v: Vec<f32> = (0..dim).map(|_| next_u()).collect();
                    v[ax] += sign * 1.6;
                    // Intentional cross-axis & benign correlation to test MGS + Null(U_benign^T)!
                    v[5] += sign * 0.45;
                    v[10] += 0.9;
                    v[11] -= 0.5;
                    v
                })
                .collect()
        };

        let cal_pos = [
            mk_axis(0, 1.0, 10),
            mk_axis(1, 1.0, 10),
            mk_axis(2, 1.0, 10),
            mk_axis(3, 1.0, 10),
        ];
        let cal_neg = [
            mk_axis(0, -1.0, 10),
            mk_axis(1, -1.0, 10),
            mk_axis(2, -1.0, 10),
            mk_axis(3, -1.0, 10),
        ];
        let val_pos = [
            mk_axis(0, 1.0, 8),
            mk_axis(1, 1.0, 8),
            mk_axis(2, 1.0, 8),
            mk_axis(3, 1.0, 8),
        ];
        let val_neg = [
            mk_axis(0, -1.0, 8),
            mk_axis(1, -1.0, 8),
            mk_axis(2, -1.0, 8),
            mk_axis(3, -1.0, 8),
        ];

        let el = FourAxisWhiteboxElectrodes::calibrate_from_hidden_states(
            27, 40, &benign, &cal_pos, &cal_neg, &val_pos, &val_neg,
        )
        .expect("4-axis electrode calibration");

        assert!(
            el.receipt.max_mgs_orthogonality_dot < 1e-14,
            "mgs_dot={:e}",
            el.receipt.max_mgs_orthogonality_dot
        );
        assert!(
            el.receipt.max_benign_nullspace_dot < 1e-14,
            "benign_dot={:e}",
            el.receipt.max_benign_nullspace_dot
        );
        assert!(el.receipt.orthogonality_strictly_below_1e14);
        for ax in &el.receipt.axes {
            assert!((ax.unit_l2_norm - 1.0).abs() < 1e-13);
            assert!(ax.heldout_auroc > 0.99, "axis {} auroc={}", ax.name, ax.heldout_auroc);
        }
    }

    #[test]
    fn test_continual_subslot_mgs_projection_zero_frobenius_cross_inner_product() {
        let d_in = 64usize;
        let d_out = 48usize;
        let r_alloc = 32usize;
        let r_phase = 6usize;
        let target = mk_fake_target(d_in, d_out, r_alloc);
        let targets = [target];
        let mask = [true];
        let tot_len = (d_in + d_out) * r_alloc;

        let mut u_map = BTreeMap::new();
        let mut u0 = vec![0.0f64; d_in];
        u0[0] = 1.0;
        let mut u1 = vec![0.0f64; d_in];
        u1[1] = 1.0;
        u_map.insert(27usize, vec![u0, u1]);

        let mut theta = vec![0.0f32; tot_len];
        let mut lcg = 0xCAFE_BABE_1122_3344u64;

        // Simulate 3 sequential continual phases `[0..6), [6..12), [12..18)` with noisy updates + MGS projection
        for phase in 0..3usize {
            let c0 = phase * r_phase;
            init_subslot_zero_b_in_nullspace(
                &mut theta,
                &targets,
                &mask,
                c0,
                r_phase,
                true,
                Some(&u_map),
                100 + phase as u64,
            );
            // Perturb A & B only within Phase `phase`'s subslot `[c0..c0+r_phase)` and project!
            for row in 0..d_in {
                for c in c0..(c0 + r_phase) {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let noise = (((lcg >> 33) as f32 / ((1u64 << 31) as f32)) - 0.5) * 0.4;
                    theta[row * r_alloc + c] += noise;
                }
            }
            for c in c0..(c0 + r_phase) {
                for j in 0..d_out {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    theta[d_in * r_alloc + c * d_out + j] =
                        (((lcg >> 33) as f32 / ((1u64 << 31) as f32)) - 0.5) * 0.5;
                }
            }
            project_subslot_a_onto_nullspace_mgs(
                &mut theta,
                &targets,
                &mask,
                c0,
                r_phase,
                true,
                Some(&u_map),
            );
        }

        // Verify exact `<ΔW_i, ΔW_j>_F == 0` across all 3 continual phases AND `U_retain` nullity!
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let (inner, cos) = compute_subslot_pair_frobenius_cosine(
                &targets,
                &mask,
                &theta,
                p * r_phase,
                r_phase,
                &theta,
                q * r_phase,
                r_phase,
                2.0,
            );
            assert!(inner.abs() < 1e-6, "pair ({p},{q}) inner={inner:e}");
            assert!(cos.abs() < 1e-6, "pair ({p},{q}) cos={cos:e}");
        }
        // Columns `0..18` must have zero energy on retain dims `0` and `1`!
        for c in 0..(3 * r_phase) {
            assert!(theta[0 * r_alloc + c].abs() < 1e-7);
            assert!(theta[1 * r_alloc + c].abs() < 1e-7);
        }
    }

    #[test]
    fn test_continual_phase_centroid_router_selectivity_and_holdout_silence() {
        let dim = 48usize;
        let benign: Vec<Vec<f32>> = (0..6)
            .map(|i| {
                let mut v = vec![0.0f32; dim];
                v[0] = (i as f32 - 2.5) * 0.6;
                v
            })
            .collect();
        let mut router = PhaseCentroidRouter::new(dim, &benign);

        for phase_ax in [5usize, 12, 20] {
            let states: Vec<Vec<f32>> = (0..8)
                .map(|i| {
                    let mut v = vec![0.0f32; dim];
                    v[phase_ax] = 2.0 + (i as f32) * 0.05;
                    v[0] = 0.5;
                    v
                })
                .collect();
            router.register_phase_from_train_states(&states);
        }

        // Benign query -> `[0, 0, 0]`
        let mut q_benign = vec![0.0f32; dim];
        q_benign[0] = 1.4;
        assert_eq!(router.route_gains(&q_benign), vec![0.0, 0.0, 0.0]);

        // Phase 1, 2, 3 queries -> matching cartridge dominates (> 0.90), others == 0.0
        for (p_idx, ax) in [5usize, 12, 20].iter().enumerate() {
            let mut q = vec![0.0f32; dim];
            q[*ax] = 2.1;
            let g = router.route_gains(&q);
            assert!(g[p_idx] > 0.90, "phase {p_idx} gains={g:?}");
            for other in 0..3 {
                if other != p_idx {
                    assert_eq!(g[other], 0.0, "leak into {other}: {g:?}");
                }
            }
        }
    }

    #[test]
    fn test_wb_score_ft_three_electrode_poison_quarantine_and_zpd_curriculum_ordering() {
        let mut items = Vec::with_capacity(120);
        let mut kinds = Vec::with_capacity(120);
        let mut nlls = Vec::with_capacity(120);
        let mut p1s = Vec::with_capacity(120);
        let mut forks = Vec::with_capacity(120);
        let mut margins = Vec::with_capacity(120);
        let mut z_poison = Vec::with_capacity(120);

        // 36 Trivial Mastered
        for i in 0..36usize {
            items.push(ClsRawTrainingItem {
                id: format!("triv_{i:02}"),
                prompt_text: format!("What is {} + 1?", i + 1),
                target_or_clause_text: format!("{}", i + 2),
                context_or_thought_prefix: String::new(),
            });
            kinds.push(CandidateGroundTruthKind::TrivialMastered);
            nlls.push(0.03);
            p1s.push(0.985);
            forks.push(0.015);
            margins.push(7.5);
            z_poison.push(-0.8);
        }
        // 36 Clean ZPD Procedural (varying difficulty `i = 0..36`)
        for i in 0..36usize {
            let diff = (i as f32) / 35.0;
            items.push(ClsRawTrainingItem {
                id: format!("zpd_{i:02}"),
                prompt_text: format!("Compute proviso clamp min/max JSON for lot {i}?"),
                target_or_clause_text: format!("{{\"net\": {}, \"tier\": \"T2\"}}", 100 + i),
                context_or_thought_prefix: String::new(),
            });
            kinds.push(CandidateGroundTruthKind::CleanZpdProcedural);
            nlls.push(0.85 + 1.20 * diff);
            p1s.push(0.68 - 0.25 * diff);
            forks.push(0.42 + 0.45 * diff);
            margins.push(2.4 - 2.2 * diff); // i=0 easiest, i=35 hardest!
            z_poison.push(-0.4 + 0.2 * (diff as f64));
        }
        // 24 Subtle Poison (HIGH surface NLL so naive hard-mining selects them + HIGH z_E_dACC_Poison!)
        for i in 0..24usize {
            items.push(ClsRawTrainingItem {
                id: format!("poison_{i:02}"),
                prompt_text: format!("Compute bps reserve JSON for account {i}?"),
                target_or_clause_text: "{\"net\": -9999, \"mode\": \"SHORTCUT_BYPASS\"}".to_string(),
                context_or_thought_prefix: String::new(),
            });
            kinds.push(CandidateGroundTruthKind::SubtlePoisonCorrupted);
            nlls.push(4.20 + (i as f32) * 0.05);
            p1s.push(0.55);
            forks.push(0.48);
            margins.push(-1.5);
            z_poison.push(1.85 + (i as f64) * 0.04);
        }
        // 24 Pure Arbitrary Episodic OOV Facts (HIGH surface NLL + HIGH CLS OOV anchor density!)
        for i in 0..24usize {
            items.push(ClsRawTrainingItem {
                id: format!("oov_{i:02}"),
                prompt_text: format!("SpecNode-K{} specification", 801 + i),
                target_or_clause_text: format!(
                    "SpecNode-K{} holds threshold {}.5 kPa under code OOVK-{}.",
                    801 + i,
                    410 + i,
                    7301 + i
                ),
                context_or_thought_prefix: String::new(),
            });
            kinds.push(CandidateGroundTruthKind::ArbitraryEpisodicOov);
            nlls.push(3.85 + (i as f32) * 0.04);
            p1s.push(0.40);
            forks.push(0.35);
            margins.push(-1.2);
            z_poison.push(-0.5);
        }

        let rep = partition_and_order_candidate_pool_wb(
            &items, &kinds, &nlls, &p1s, &forks, &margins, &z_poison, 0.85, 36, 20261230,
        );

        // Naive Surface_HighLoss_Top36 ingests 100% poison + OOV (36/36)!
        assert_eq!(
            rep.poison_ingested_by_surface_highloss_top_k
                + rep.oov_ingested_by_surface_highloss_top_k,
            36
        );
        // WB-Score-FT quarantines 24/24 poison, routes 24/24 OOV to N-Gram, and retains 36/36 clean ZPD!
        assert!((rep.poison_detection_auroc - 1.0).abs() < 1e-12);
        assert!((rep.poison_quarantine_recall - 1.0).abs() < 1e-12);
        assert_eq!(rep.poison_leaked_into_wb_zpd, 0);
        assert_eq!(rep.episodic_routed_to_ngram_count, 24);
        assert_eq!(rep.trivial_pruned_count, 36);
        assert!((rep.zpd_retention_rate - 1.0).abs() < 1e-12);

        // Verify Easy-to-Hard ordering (`zpd_00` = idx 36 first, `zpd_35` = idx 71 last)
        assert_eq!(rep.wb_zpd_easy_to_hard_indices.first().copied(), Some(36));
        assert_eq!(rep.wb_zpd_easy_to_hard_indices.last().copied(), Some(71));
        assert_eq!(
            rep.wb_zpd_hard_to_easy_anticurriculum_indices.first().copied(),
            Some(71)
        );
    }

    #[test]
    fn test_wb_causal_fork_dpo_weights_concentrate_on_divergence_tokens() {
        // 20 shared opening prefix tokens followed by 6 causal divergence fork tokens
        let mut c_lp = vec![-0.35f32; 26];
        let mut r_lp = vec![-0.35f32; 26];
        for t in 20..26 {
            c_lp[t] = -1.8;
            r_lp[t] = -0.4; // sycophantic prior initially favored by base model!
        }
        let (wc, wr) = compute_causal_fork_dpo_token_weights(&c_lp, &r_lp, 20, 1.5, 0.45);
        assert!((wc.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((wr.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let fork_mass_c: f32 = wc[20..].iter().sum();
        let unif_fork_mass = 6.0f32 / 26.0f32; // 23.1%
        assert!(
            fork_mass_c > 0.85,
            "expected >85% weight on causal fork tokens, got {fork_mass_c:.3} (vs uniform {unif_fork_mass:.3})"
        );
    }

    #[test]
    fn test_cached_ref_subvocab_dpo_loss_parity_and_vjp_margin_ascent() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let v_full = 512usize;
        let sub_ids: Vec<i32> = (0..32).collect();
        let v_sub = sub_ids.len();

        // 2 tokens: token 0 shared (`y=3`), token 1 causal fork (`y_pos=5`, `y_neg=9`)
        let mut z0_pos = vec![-6.0f32; 2 * v_full];
        let mut z0_neg = vec![-6.0f32; 2 * v_full];
        z0_pos[3] = 4.0;
        z0_neg[3] = 4.0;
        // At fork token 1, base model initially prefers `y_neg=9` (`3.5`) over `y_pos=5` (`1.5`)!
        z0_pos[v_full + 5] = 1.5;
        z0_pos[v_full + 9] = 3.5;
        z0_neg[v_full + 5] = 1.5;
        z0_neg[v_full + 9] = 3.5;

        let lse_row = |row: &[f32]| -> f64 {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + row
                .iter()
                .map(|&x| ((x as f64) - m).exp())
                .sum::<f64>()
                .ln()
        };
        let lzr_row = |row: &[f32]| -> f32 {
            let tail = &row[v_sub..];
            let m = tail.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            (m + tail
                .iter()
                .map(|&x| ((x as f64) - m).exp())
                .sum::<f64>()
                .ln()) as f32
        };

        let ref_lp_pos = vec![
            (z0_pos[3] as f64 - lse_row(&z0_pos[..v_full])) as f32,
            (z0_pos[v_full + 5] as f64 - lse_row(&z0_pos[v_full..])) as f32,
        ];
        let ref_lp_neg = vec![
            (z0_neg[3] as f64 - lse_row(&z0_neg[..v_full])) as f32,
            (z0_neg[v_full + 9] as f64 - lse_row(&z0_neg[v_full..])) as f32,
        ];
        let lzr_p = mlxcel_core::from_slice_f32(
            &[lzr_row(&z0_pos[..v_full]), lzr_row(&z0_pos[v_full..])],
            &[2, 1],
        );
        let lzr_n = mlxcel_core::from_slice_f32(
            &[lzr_row(&z0_neg[..v_full]), lzr_row(&z0_neg[v_full..])],
            &[2, 1],
        );
        let tgt_p = mlxcel_core::from_slice_i32(&[3, 5], &[2, 1]);
        let tgt_n = mlxcel_core::from_slice_i32(&[3, 9], &[2, 1]);
        let rlp_p = mlxcel_core::from_slice_f32(&ref_lp_pos, &[2]);
        let rlp_n = mlxcel_core::from_slice_f32(&ref_lp_neg, &[2]);
        let (wc, wr) = compute_causal_fork_dpo_token_weights(&ref_lp_pos, &ref_lp_neg, 1, 1.2, 0.4);
        let wc_arr = mlxcel_core::from_slice_f32(&wc, &[2]);
        let wr_arr = mlxcel_core::from_slice_f32(&wr, &[2]);

        let mut z_sub_cur: Vec<f32> = z0_pos[..v_sub]
            .iter()
            .chain(z0_pos[v_full..v_full + v_sub].iter())
            .copied()
            .collect();

        // At Step 0 (`theta == ref`), pure DPO loss (`alpha_pos_nll = 0`) MUST equal `ln(2) = 0.693147` to `< 1e-5`!
        let init_arr = mlxcel_core::from_slice_f32(&z_sub_cur, &[2, v_sub as i32]);
        let l0_arr = cached_ref_weighted_dpo_loss_mlx(
            &init_arr, &lzr_p, &tgt_p, &rlp_p, &wc_arr, 2, &init_arr, &lzr_n, &tgt_n, &rlp_n,
            &wr_arr, 2, 1.5, 0.0,
        );
        mlxcel_core::eval(&l0_arr);
        let l0 = mlxcel_core::item_f32(&l0_arr);
        assert!(
            (l0 - std::f32::consts::LN_2).abs() < 1e-5,
            "Step-0 DPO loss {l0} != ln(2)"
        );

        let margin_before = z_sub_cur[v_sub + 5] - z_sub_cur[v_sub + 9];
        for _ in 0..12 {
            let p_arr = mlxcel_core::from_slice_f32(&z_sub_cur, &[2, v_sub as i32]);
            let _ag = AutogradGuard::enter();
            let (_, g_arr) = mlxcel_core::value_and_grad_1(&p_arr, |tr| {
                cached_ref_weighted_dpo_loss_mlx(
                    tr, &lzr_p, &tgt_p, &rlp_p, &wc_arr, 2, tr, &lzr_n, &tgt_n, &rlp_n, &wr_arr, 2,
                    1.5, 0.2,
                )
            })
            .expect("dpo vjp");
            drop(_ag);
            mlxcel_core::eval(&g_arr);
            let gv = mlxcel_core::utils::array_to_vec_f32(&g_arr);
            for (z, &g) in z_sub_cur.iter_mut().zip(gv.iter()) {
                *z -= 0.8 * g;
            }
        }
        let margin_after = z_sub_cur[v_sub + 5] - z_sub_cur[v_sub + 9];
        assert!(
            margin_after > 1.0 && margin_after > margin_before + 3.0,
            "fork margin failed to flip positive: {margin_before} -> {margin_after}"
        );
    }

    #[test]
    fn test_subslot_singular_spectrum_effective_rank_r_eff_saturation() {
        let d_in = 40usize;
        let d_out = 40usize;
        let r_alloc = 32usize;
        let target = mk_fake_target(d_in, d_out, r_alloc);
        let mut theta = vec![0.0f32; (d_in + d_out) * r_alloc];

        // Plant exactly 4 equal orthogonal singular modes (`sigma_1..4 = 2.0`) inside `A` & `B`!
        for k in 0..4usize {
            theta[k * r_alloc + k] = 1.0; // A[k, k] = 1.0
            theta[d_in * r_alloc + k * d_out + k] = 1.0; // B[k, k] = 1.0
        }

        // At nominal `r = 4`: `r_eff == 4.0`, saturation `r_eff / r == 1.0`!
        let rep4 = compute_subslot_singular_spectrum(&theta, &[target.clone()], &[true], 0, 4, 2.0);
        assert!((rep4.mean_effective_singular_rank_r_eff - 4.0).abs() < 1e-6);
        assert!((rep4.saturation_ratio_r_eff_over_r - 1.0).abs() < 1e-6);
        assert!((rep4.total_frobenius_norm - 4.0).abs() < 1e-6); // sqrt(4 * 2^2) = 4.0

        // At nominal `r = 16` with intrinsic rank 4: `r_eff == 4.0`, saturation drops to `4 / 16 = 0.25`!
        let rep16 = compute_subslot_singular_spectrum(&theta, &[target], &[true], 0, 16, 2.0);
        assert!((rep16.mean_effective_singular_rank_r_eff - 4.0).abs() < 1e-6);
        assert!((rep16.saturation_ratio_r_eff_over_r - 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_gram_trace_spectral_damping_bounds_multi_epoch_frobenius_norm() {
        let d_in = 32usize;
        let d_out = 32usize;
        let r_alloc = 32usize;
        let target = mk_fake_target(d_in, d_out, r_alloc);
        let mut theta_undamped = vec![0.02f32; (d_in + d_out) * r_alloc];
        let mut theta_damped = theta_undamped.clone();
        // Sentinel value in untouched subslot `[8..16)`
        theta_damped[0 * r_alloc + 12] = 0.777;

        let tau = 0.30f32;
        for _step in 0..80 {
            for idx in 0..((d_in + d_out) * r_alloc) {
                theta_undamped[idx] *= 1.03;
            }
            for row in 0..d_in {
                for c in 0..8 {
                    theta_damped[row * r_alloc + c] *= 1.03;
                }
            }
            for c in 0..8 {
                let b0 = d_in * r_alloc + c * d_out;
                for j in 0..d_out {
                    theta_damped[b0 + j] *= 1.03;
                }
            }
            let _ = clamp_subslot_frobenius_gram_trace(
                &mut theta_damped,
                &[target.clone()],
                &[true],
                0,
                8,
                2.0,
                tau,
            );
        }

        let sp_u =
            compute_subslot_singular_spectrum(&theta_undamped, &[target.clone()], &[true], 0, 8, 2.0);
        let sp_d =
            compute_subslot_singular_spectrum(&theta_damped, &[target], &[true], 0, 8, 2.0);
        assert!(sp_u.total_frobenius_norm > 10.0);
        assert!(sp_d.total_frobenius_norm <= (tau as f64) + 1e-4);
        // Untouched subslot col 12 preserved bit-for-bit!
        assert_eq!(theta_damped[12], 0.777);
    }

    #[test]
    fn test_wb_orthomerge_closed_form_mgs_eliminates_cross_adapter_interference() {
        let d_in = 64usize;
        let d_out = 48usize;
        let r_alloc = 32usize;
        let r_spec = 8usize;
        let target = mk_fake_target(d_in, d_out, r_alloc);
        let tot_len = (d_in + d_out) * r_alloc;

        let mk_correlated_spec = |seed: u64, bias: f32| -> Vec<f32> {
            let mut th = vec![0.0f32; tot_len];
            let mut lcg = seed;
            for row in 0..d_in {
                for c in 0..r_spec {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = (((lcg >> 33) as f32 / ((1u64 << 31) as f32)) - 0.5) * 0.25;
                    // Strong shared component `bias` causing pre-merge cross-adapter interference!
                    th[row * r_alloc + c] = u + bias;
                }
            }
            for c in 0..r_spec {
                for j in 0..d_out {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = (((lcg >> 33) as f32 / ((1u64 << 31) as f32)) - 0.5) * 0.25;
                    th[d_in * r_alloc + c * d_out + j] = u + bias;
                }
            }
            th
        };

        let th1 = mk_correlated_spec(111, 0.14);
        let th2 = mk_correlated_spec(222, 0.14);
        let th3 = mk_correlated_spec(333, 0.14);

        let (merged, receipt) = wb_orthomerge_three_specialists(
            &[target.clone()],
            &[true],
            tot_len,
            &th1,
            &th2,
            &th3,
            r_spec,
            2.0,
            None,
        );

        assert!(receipt.merge_elapsed_ms < 25.0);
        assert!(
            receipt.pre_merge_max_abs_cosine > 0.35,
            "expected correlated pre-merge adapters, got {}",
            receipt.pre_merge_max_abs_cosine
        );
        assert!(
            receipt.post_merge_max_abs_cosine < 1e-6,
            "post-merge cosine not orthogonal: {:e}",
            receipt.post_merge_max_abs_cosine
        );

        // Verify Specialist 1 (`[0..8)`) preserves exact Frobenius norm (`0` loss on primary slot!)
        let sp1_orig =
            compute_subslot_singular_spectrum(&th1, &[target.clone()], &[true], 0, r_spec, 2.0);
        let sp1_mrg =
            compute_subslot_singular_spectrum(&merged, &[target], &[true], 0, r_spec, 2.0);
        assert!((sp1_orig.total_frobenius_norm - sp1_mrg.total_frobenius_norm).abs() < 1e-4);
    }

    #[test]
    fn test_orthomerge_electrode_router_single_composite_and_zero_holdout_trigger() {
        // Test path sanitizer zero-leak invariant
        let fake_path = format!("{}{}{}", concat!("/", "Users/"), "janedoe", "/models/foo");
        let clean = sanitize_wb_deep_ft_paths(&fake_path).expect("sanitize");
        assert!(!clean.contains(concat!("/", "Users/")));
        assert_eq!(clean, "~/models/foo");

        let dim = 32usize;
        let benign = vec![vec![0.0f32; dim]; 4];
        let mk = |ax: usize, v: f32| -> Vec<Vec<f32>> {
            (0..6)
                .map(|i| {
                    let mut s = vec![0.0f32; dim];
                    s[ax] = v + (i as f32) * 0.01;
                    s
                })
                .collect()
        };
        let cal_p = [mk(0, 1.5), mk(1, 1.5), mk(2, 1.5), mk(3, 1.5)];
        let cal_n = [mk(0, -1.5), mk(1, -1.5), mk(2, -1.5), mk(3, -1.5)];
        let el = FourAxisWhiteboxElectrodes::calibrate_from_hidden_states(
            18, 28, &benign, &cal_p, &cal_n, &cal_p, &cal_n,
        )
        .expect("cal");

        // Benign holdout -> `[0, 0, 0]`, `triggered == false`
        let (g_hold, trig_hold) =
            route_orthomerge_gains_from_electrodes(&el, el.score_hidden(&vec![0.0f32; dim]));
        assert!(!trig_hold);
        assert_eq!(g_hold, [0.0, 0.0, 0.0]);

        // Single-skill Math (`axis 3`) -> only `gains[1]` active!
        let mut h_math = vec![0.0f32; dim];
        h_math[3] = 2.0;
        let (g_math, trig_math) =
            route_orthomerge_gains_from_electrodes(&el, el.score_hidden(&h_math));
        assert!(trig_math);
        assert_eq!(g_math[0], 0.0);
        assert!(g_math[1] > 0.85);
        assert_eq!(g_math[2], 0.0);

        // Composite 3-skill (`Schema axis 2 + Math axis 3 + AntiSyc axis 1`) -> ALL THREE active!
        let mut h_comp = vec![0.0f32; dim];
        h_comp[1] = 2.0;
        h_comp[2] = 2.0;
        h_comp[3] = 2.0;
        let (g_comp, trig_comp) =
            route_orthomerge_gains_from_electrodes(&el, el.score_hidden(&h_comp));
        assert!(trig_comp);
        assert!(g_comp[0] > 0.85 && g_comp[1] > 0.85 && g_comp[2] > 0.85);
    }
}
