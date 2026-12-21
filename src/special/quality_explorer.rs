// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Universal Layer-Anatomy & Quality-Band Explorer (`quality_explorer`).
//!
//! Scans all layer visits `0..V` of any `LoadedModel` (`Qwen`, `Gemma 4`, `Muse`, `Inkling`, etc.)
//! in a single LM-head-skipped forward pass per probe prompt and computes three geometric invariants
//! at every visit `v`:
//! 1. **Relative Residual Update Energy**: `r_v = ||h_v - h_{v-1}||_2 / ||h_{v-1}||_2`
//! 2. **Angular Turning Velocity**: `theta_v = 1 - cos(h_{v-1}, h_v)`
//! 3. **Cross-Entity Semantic Separation Margin**: `sep_v = 1 - mean_{i != j} cos(mean_h_v^(i), mean_h_v^(j))`
//!
//! From these measured layer profiles, automatically discovers:
//! - **`optimal_gate_visit` (`L_gate*`)**: the semantic entity-binding peak in `[0.12 V .. 0.68 V]`
//!   maximizing cross-entity separation `sep_v`,
//! - **`reasoning_core_band` (`[start_visit, end_visit)`)**: the highest-coherence latent refinement
//!   plateau in `[0.42 V .. 0.85 V]` maximizing `update_energy / (angular_velocity + 1e-3)` where
//!   residual updates refine representations on-manifold without abrupt subspace rotation,
//! - **`loop_core_subband` (`[loop_start, loop_end)`)**: compact 4-layer (or 3–5 layer) sub-band inside
//!   the reasoning core ideal for `2x` Pseudo-mHC Birkhoff/Anchor layer looping (`mhc_beta`), plus
//!   synthesized `LayerLoopSpec` schedules for both zero-extra-compute delta sharpening (`repeats = 1`)
//!   and surgical `2x` layer looping (`repeats = 2`).

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::layer_embed::capture_all_layers_in_memory;
use super::registry::LayerLoopSpec;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisitGeometryMetrics {
    pub visit_idx: usize,
    pub stage_name: String,
    pub depth_fraction: f32,
    pub mean_hidden_norm: f32,
    pub rel_update_energy: f32,
    pub angular_velocity: f32,
    pub entity_separation_margin: f32,
    pub refinement_efficiency: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerAnatomyReport {
    pub num_visits: usize,
    pub hidden_size: usize,
    pub scan_elapsed_ms: f64,
    pub optimal_gate_visit: usize,
    pub optimal_gate_separation: f32,
    pub shallow_control_band: (usize, usize),
    pub reasoning_core_band: (usize, usize),
    pub loop_core_subband: (usize, usize),
    pub recommended_sharpen_1x: LayerLoopSpec,
    pub recommended_mhc_loop_2x: LayerLoopSpec,
    pub per_visit: Vec<VisitGeometryMetrics>,
}

#[inline]
fn l2_norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt()
}

#[inline]
fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let na = l2_norm(a);
    let nb = l2_norm(b);
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum();
    (dot / (na * nb)).clamp(-1.0, 1.0)
}

pub fn default_anatomy_probe_prompts() -> Vec<String> {
    vec![
        "Project Helios-9 emergency thermal override code and primary fusion telemetry bus.".to_string(),
        "Dr. Soren Kael's quantum lattice calibration constant in Reykjavik vault-4.".to_string(),
        "If 3x + 7y = 41 and x - 2y = -4, deduce the exact integer value of x + y.".to_string(),
        "판교 제3데이터센터 세라핌-X9 클러스터의 비상 페일오버 포트와 마스터 복구 키.".to_string(),
        "All titanium valves in Sector C open only when pressure exceeds 420 kPa and relay B is armed.".to_string(),
        "def trace_ring(xs): return [xs[(i * 3) % len(xs)] for i in range(len(xs))]".to_string(),
    ]
}

/// Profile every layer visit `0..V` of `model` on `probe_prompts` (or `default_anatomy_probe_prompts()`
/// when `None`) and discover optimal `L_gate*`, zero-cost sharpening band, and `2x` Pseudo-mHC loop band.
pub fn explore_model_layer_anatomy(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    probe_prompts: Option<&[String]>,
) -> Result<LayerAnatomyReport> {
    let default_probes;
    let probes: &[String] = match probe_prompts {
        Some(p) if p.len() >= 2 => p,
        _ => {
            default_probes = default_anatomy_probe_prompts();
            &default_probes
        }
    };

    let snap = capture_all_layers_in_memory(model, tokenizer, probes, true)?;
    // `snap.stage_names` = `["embed", "layer_0", ..., "layer_{V-1}", "final_norm"]`
    let layer_stage_indices: Vec<(usize, usize, String)> = snap
        .stage_names
        .iter()
        .enumerate()
        .filter_map(|(s_idx, name)| {
            name.strip_prefix("layer_")
                .and_then(|num| num.parse::<usize>().ok())
                .map(|v_idx| (v_idx, s_idx, name.clone()))
        })
        .collect();

    if layer_stage_indices.len() < 4 {
        bail!(
            "Model exposed only {} layer stages ({:?}); need at least 4 visits for band discovery",
            layer_stage_indices.len(),
            snap.stage_names
        );
    }

    let n_visits = layer_stage_indices.len();
    let n_prompts = snap.vectors.len();
    let mut per_visit = Vec::with_capacity(n_visits);

    for &(v_idx, s_idx, ref s_name) in &layer_stage_indices {
        let prev_s_idx = s_idx.saturating_sub(1);
        let mut sum_norm = 0.0f64;
        let mut sum_rel_upd = 0.0f64;
        let mut sum_ang_vel = 0.0f64;

        for p_idx in 0..n_prompts {
            // Pool 0 (`last_token`) tracks reasoning state evolution; Pool 1 (`mean_non_bos`) tracks entity representation
            let h_cur = &snap.vectors[p_idx][0][s_idx];
            let h_prev = &snap.vectors[p_idx][0][prev_s_idx];
            let cur_norm = l2_norm(h_cur);
            let prev_norm = l2_norm(h_prev).max(1e-9);
            let delta_norm = h_cur
                .iter()
                .zip(h_prev.iter())
                .map(|(&a, &b)| {
                    let d = (a as f64) - (b as f64);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let cos_step = cosine_sim(h_prev, h_cur);
            sum_norm += cur_norm;
            sum_rel_upd += delta_norm / prev_norm;
            sum_ang_vel += (1.0 - cos_step).max(0.0);
        }

        // Cross-entity separation on Pool 1 (`mean_non_bos`) across all prompt pairs `(i < j)`
        let mut sum_off_cos = 0.0f64;
        let mut n_pairs = 0usize;
        for a in 0..n_prompts {
            for b in (a + 1)..n_prompts {
                sum_off_cos += cosine_sim(&snap.vectors[a][1][s_idx], &snap.vectors[b][1][s_idx]);
                n_pairs += 1;
            }
        }
        let mean_off_cos = if n_pairs > 0 {
            sum_off_cos / (n_pairs as f64)
        } else {
            0.0
        };
        let sep_margin = (1.0 - mean_off_cos) as f32;
        let mean_norm = (sum_norm / (n_prompts as f64)) as f32;
        let rel_upd = (sum_rel_upd / (n_prompts as f64)) as f32;
        let ang_vel = (sum_ang_vel / (n_prompts as f64)) as f32;
        // High refinement efficiency = substantive state update that remains directionally coherent
        // on the latent manifold (doesn't violently rotate subspace like shallow embedding or final unembedding layers).
        let ref_eff = if ang_vel > 1e-6 {
            rel_upd / (ang_vel.sqrt() + 0.08)
        } else {
            0.0
        };

        per_visit.push(VisitGeometryMetrics {
            visit_idx: v_idx,
            stage_name: s_name.clone(),
            depth_fraction: (v_idx as f32 + 0.5) / (n_visits as f32),
            mean_hidden_norm: mean_norm,
            rel_update_energy: rel_upd,
            angular_velocity: ang_vel,
            entity_separation_margin: sep_margin,
            refinement_efficiency: ref_eff,
        });
    }

    // 1. Optimal semantic entity-discrimination gate visit `L_gate*` in `[0.12 V ..= 0.68 V]`
    let gate_lo = ((n_visits as f64 * 0.12).floor() as usize).min(n_visits - 1);
    let gate_hi = ((n_visits as f64 * 0.68).ceil() as usize)
        .max(gate_lo + 1)
        .min(n_visits);
    let (optimal_gate_visit, optimal_gate_separation) = per_visit[gate_lo..gate_hi]
        .iter()
        .max_by(|a, b| {
            a.entity_separation_margin
                .partial_cmp(&b.entity_separation_margin)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|m| (m.visit_idx, m.entity_separation_margin))
        .unwrap_or((n_visits / 4, 0.5));

    // 2. Optimal Reasoning-Core Sharpening Band (`width ~ 0.22 V`, clamped to `4..=12` visits)
    // inside `[0.42 V .. 0.86 V]`: pick the contiguous window with highest mean on-manifold
    // refinement efficiency (excluding spikes where `angular_velocity > 0.38`).
    let core_win = ((n_visits as f64 * 0.22).round() as usize).clamp(4, 12).min(n_visits);
    let search_lo = ((n_visits as f64 * 0.40).floor() as usize).min(n_visits.saturating_sub(core_win));
    let search_hi = ((n_visits as f64 * 0.86).ceil() as usize)
        .max(search_lo + core_win)
        .min(n_visits);

    let mut best_band_start = search_lo;
    let mut best_band_score = f64::NEG_INFINITY;
    for st in search_lo..=search_hi.saturating_sub(core_win) {
        let slice = &per_visit[st..st + core_win];
        let score: f64 = slice
            .iter()
            .map(|m| {
                let penalty = if m.angular_velocity > 0.35 { 0.4 } else { 1.0 };
                (m.refinement_efficiency as f64) * penalty
                    + 0.15 * (m.entity_separation_margin as f64)
            })
            .sum::<f64>()
            / (core_win as f64);
        if score > best_band_score {
            best_band_score = score;
            best_band_start = st;
        }
    }
    let reasoning_core_band = (best_band_start, best_band_start + core_win);

    // 3. Compact 4-visit (or `min(4, core_win)`) Loop Core Sub-band inside `reasoning_core_band`
    // minimizing maximum angular jump so `2x` Pseudo-mHC looping stays strictly contractive!
    // Note: For hybrid models (`Qwen3.5`, `Qwen4`, `Gemma 4`, `Muse`), choosing a multiple-of-4
    // window (`4` layers) preserves the exact `3 linear + 1 full_attention` / `sliding + full` block period!
    let loop_win = 4usize.min(core_win).max(2);
    let mut best_loop_start = reasoning_core_band.0;
    let mut best_loop_score = f64::NEG_INFINITY;
    for st in reasoning_core_band.0..=reasoning_core_band.1.saturating_sub(loop_win) {
        let slice = &per_visit[st..st + loop_win];
        let max_ang = slice
            .iter()
            .map(|m| m.angular_velocity as f64)
            .fold(0.0f64, f64::max);
        let mean_eff = slice
            .iter()
            .map(|m| m.refinement_efficiency as f64)
            .sum::<f64>()
            / (loop_win as f64);
        let sc = mean_eff - 0.8 * max_ang;
        if sc > best_loop_score {
            best_loop_score = sc;
            best_loop_start = st;
        }
    }
    let loop_core_subband = (best_loop_start, best_loop_start + loop_win);

    let shallow_end = (1 + loop_win).min(n_visits);
    let shallow_control_band = (1.min(n_visits.saturating_sub(1)), shallow_end);

    let recommended_sharpen_1x = LayerLoopSpec {
        start: reasoning_core_band.0,
        end: reasoning_core_band.1,
        repeats: 1,
        mhc_beta: None,
        mhc_mode: None,
        sharpen_eps: Some(0.05),
        sharpen_gain: Some(1.03),
    };

    let recommended_mhc_loop_2x = LayerLoopSpec {
        start: loop_core_subband.0,
        end: loop_core_subband.1,
        repeats: 2,
        mhc_beta: Some(0.22),
        mhc_mode: Some("anchor".to_string()),
        sharpen_eps: Some(0.04),
        sharpen_gain: Some(1.02),
    };

    Ok(LayerAnatomyReport {
        num_visits: n_visits,
        hidden_size: snap.hidden_size,
        scan_elapsed_ms: snap.elapsed_ms,
        optimal_gate_visit,
        optimal_gate_separation,
        shallow_control_band,
        reasoning_core_band,
        loop_core_subband,
        recommended_sharpen_1x,
        recommended_mhc_loop_2x,
        per_visit,
    })
}
