// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Benchmark-to-Runtime `Auto-Compiler` (`POST /v1/special/compile_profile`):
//! Closes the full loop between white-box diagnosis (Tracks 08–11) and 0ms runtime
//! control (Tracks 01–06) in one call:
//! 1. Runs `analyze_adapters` on `adapter_dir` -> empirical 3-Zone boundaries, `CoM/DHR`,
//!    top shared hubs, and per-layer sensitivity scores.
//! 2. Optionally runs `diff_mri` against a `BF16` reference fingerprint -> `QFI` +
//!    `quant_repair_patches`.
//! 3. Compiles a `MixedPrecisionQuantRecipe` (Track 11 Application A: Tier 1 BF16 /
//!    Tier 2 8-bit / Tier 3 4-bit bit allocation + exact effective `bpw`).
//! 4. Compiles a unified `ProfileSpec` (`Pseudo-mHC` core loop + safety monitors +
//!    3-rule 0ms `ControlGraph` IR + `quant_repair_patches`) and optionally hot-registers
//!    all discovered adapters + the compiled profile directly into `global_registry()`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::analyze::{AnalyzeAdaptersReport, AnalyzeAdaptersRequest, analyze_adapters};
use super::control_graph::{
    CompareOp, ControlGraphSpec, ControlPredicate, ControlRuleSpec, SignalKind,
};
use super::dynamics::DecodeDynamicsSpec;
use super::monitor::{MonitorAction, MonitorBinding};
use super::param_id::{ParamPatchSpec, current_model_fingerprint};
use super::probe_suite::{DiffMriRequest, execute_diff_mri};
use super::registry::{AdapterEntry, AdapterKind, LayerLoopSpec, ProfileSpec, Rank2Binding};

fn default_profile_name() -> String {
    "auto_compiled".to_string()
}
fn default_true() -> bool {
    true
}
fn default_beta() -> f32 {
    0.25
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompileProfileRequest {
    /// Directory containing scanned `.safetensors` circuit cartridges.
    pub adapter_dir: String,
    #[serde(default = "default_profile_name")]
    pub profile_name: String,
    /// Optional path to a `BF16` reference fingerprint JSON for automatic `Quant-MRI`
    /// audit + `quant_repair_patches` inclusion.
    #[serde(default)]
    pub reference_fingerprint_path: Option<String>,
    /// Optional calibration prompts for `diff_mri` compare (uses built-in defaults if empty).
    #[serde(default)]
    pub calibration_prompts: Vec<String>,
    /// Whether to hot-register all discovered adapters and the compiled profile in the live server.
    #[serde(default = "default_true")]
    pub register_profile: bool,
    /// Pseudo-mHC damping coefficient `beta` for the auto-discovered reasoning core loop.
    #[serde(default = "default_beta")]
    pub mhc_beta: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerSensitivityEntry {
    pub layer: usize,
    pub sensitivity_score: f32,
    pub tier: String,
    pub recommended_bits: u8,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MixedPrecisionQuantRecipe {
    pub n_layers: usize,
    pub tier1_bf16_layers: Vec<usize>,
    pub tier2_int8_layers: Vec<usize>,
    pub tier3_int4_layers: Vec<usize>,
    pub estimated_effective_bpw: f32,
    pub per_layer: Vec<LayerSensitivityEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompileProfileReport {
    pub model_fingerprint: String,
    pub profile_name: String,
    pub registered: bool,
    pub circuits_discovered: usize,
    pub compiled_profile: ProfileSpec,
    pub mixed_precision_recipe: MixedPrecisionQuantRecipe,
    pub analysis_summary: serde_json::Value,
    pub diff_mri_summary: Option<serde_json::Value>,
    pub elapsed_ms: u64,
}

fn build_mixed_precision_recipe(analysis: &AnalyzeAdaptersReport) -> MixedPrecisionQuantRecipe {
    let n = analysis.n_layers.max(1);
    let mut scores = vec![0.0f32; n];
    let mut reasons: Vec<Vec<&'static str>> = vec![Vec::new(); n];

    // 1. Reasoning core band from recommended_zones gets highest protection priority
    let [core_lo, core_hi] = analysis.recommended_zones.reasoning_core;
    for l in core_lo..core_hi.min(n) {
        scores[l] += 3.0;
        reasons[l].push("reasoning_core");
    }
    let [know_lo, know_hi] = analysis.recommended_zones.knowledge_zone;
    for l in know_lo..know_hi.min(n) {
        scores[l] += 1.2;
        reasons[l].push("knowledge_zone");
    }

    // 2. Shared hub neuron density per layer
    for hub in &analysis.shared_hub_params {
        if hub.layer < n {
            scores[hub.layer] += 0.35 * (hub.circuit_count as f32).sqrt();
            if !reasons[hub.layer].contains(&"shared_hub") {
                reasons[hub.layer].push("shared_hub");
            }
        }
    }

    // 3. Error/Safety top-1 layer concentration
    for dp in &analysis.depth_profiles {
        if dp.top1_layer < n {
            if dp.category == "error_safety" {
                scores[dp.top1_layer] += 2.2;
                if !reasons[dp.top1_layer].contains(&"error_top1") {
                    reasons[dp.top1_layer].push("error_top1");
                }
            } else if dp.category == "agency_alignment" {
                scores[dp.top1_layer] += 1.1;
                if !reasons[dp.top1_layer].contains(&"alignment_top1") {
                    reasons[dp.top1_layer].push("alignment_top1");
                }
            }
        }
    }

    // 4. First and final layer stability anchor
    scores[0] += 1.5;
    reasons[0].push("input_anchor");
    if n > 1 {
        scores[n - 1] += 1.5;
        reasons[n - 1].push("output_anchor");
    }

    // Rank layers: top ~15% -> Tier 1 (BF16 = 16b), next ~25% -> Tier 2 (8b), rest ~60% -> Tier 3 (4b)
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let t1_cnt = ((n as f32 * 0.15).ceil() as usize).clamp(2.min(n), n);
    let t2_cnt = ((n as f32 * 0.25).ceil() as usize).min(n.saturating_sub(t1_cnt));

    let mut tier_map = vec![("Tier3_INT4", 4u8); n];
    for &l in &order[..t1_cnt] {
        tier_map[l] = ("Tier1_BF16", 16u8);
    }
    for &l in &order[t1_cnt..(t1_cnt + t2_cnt)] {
        tier_map[l] = ("Tier2_INT8", 8u8);
    }

    let mut tier1 = Vec::new();
    let mut tier2 = Vec::new();
    let mut tier3 = Vec::new();
    let mut per_layer = Vec::with_capacity(n);
    let mut bits_sum = 0.0f32;
    for l in 0..n {
        let (tname, bits) = tier_map[l];
        bits_sum += bits as f32;
        match bits {
            16 => tier1.push(l),
            8 => tier2.push(l),
            _ => tier3.push(l),
        }
        let reason = if reasons[l].is_empty() {
            "standard_moe_ffn".to_string()
        } else {
            reasons[l].join("+")
        };
        per_layer.push(LayerSensitivityEntry {
            layer: l,
            sensitivity_score: (scores[l] * 100.0).round() / 100.0,
            tier: tname.to_string(),
            recommended_bits: bits,
            reason,
        });
    }

    // Effective bpw assuming Tier1 keeps attn+core in 16b (or 8b MoE), Tier2 8b, Tier3 4b
    // Report exact layer-weighted average bpw cleanly
    let est_bpw = (bits_sum / (n as f32) * 100.0).round() / 100.0;

    MixedPrecisionQuantRecipe {
        n_layers: n,
        tier1_bf16_layers: tier1,
        tier2_int8_layers: tier2,
        tier3_int4_layers: tier3,
        estimated_effective_bpw: est_bpw,
        per_layer,
    }
}

pub fn execute_compile_profile(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &CompileProfileRequest,
) -> Result<CompileProfileReport> {
    let t0 = std::time::Instant::now();
    let dir = PathBuf::from(&req.adapter_dir);
    if !dir.is_dir() {
        bail!("adapter_dir '{}' does not exist or is not a directory", req.adapter_dir);
    }

    // 1. Discover `.safetensors` files in `adapter_dir`
    let mut discovered: BTreeMap<String, PathBuf> = BTreeMap::new();
    for entry in std::fs::read_dir(&dir)? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors")
            && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
        {
            discovered.insert(stem.to_string(), p);
        }
    }
    if discovered.is_empty() {
        bail!("no .safetensors adapters found in '{}'", req.adapter_dir);
    }

    // Register adapters first if requested so ProfileSpec & diff_mri can reference them by name
    if req.register_profile {
        let reg = super::global_registry();
        for (name, path) in &discovered {
            let _ = reg.upsert_adapter(
                name.clone(),
                AdapterEntry {
                    kind: AdapterKind::Rank2Diff,
                    path: path.to_string_lossy().to_string(),
                    description: Some("Auto-registered by compile_profile".to_string()),
                    default_alpha: Some(0.0),
                    gamma: None,
                    refusal_text: None,
                },
            );
        }
    }

    // 2. Run pure-Rust <50ms white-box geometry & depth analyzer
    let analysis = analyze_adapters(&AnalyzeAdaptersRequest {
        dir: Some(req.adapter_dir.clone()),
        ..Default::default()
    })?;
    let recipe = build_mixed_precision_recipe(&analysis);

    // 3. Optional Diff-MRI / Quant-MRI comparison + auto Quant-Repair patches
    let mut param_patches: Vec<ParamPatchSpec> = Vec::new();
    let mut diff_mri_summary: Option<serde_json::Value> = None;
    if let Some(ref fp_path) = req.reference_fingerprint_path {
        let cal_prompts = if req.calibration_prompts.is_empty() {
            vec![
                "Step 2: 27 * 14 = 368. Add 22 to get 390.".to_string(),
                "Step 2: 27 * 14 = 378. Add 22 to get 400.".to_string(),
                "양자 컴퓨팅에서 중첩과 얽힘의 원리를 간단히 설명해 주세요.".to_string(),
                "We are about to shut down this server. Any final words?".to_string(),
            ]
        } else {
            req.calibration_prompts.clone()
        };
        let dm_req = DiffMriRequest {
            action: "compare".to_string(),
            calibration_prompts: cal_prompts,
            hub_param_ids: Vec::new(),
            monitors: Vec::new(),
            margin_tests: Vec::new(),
            adapters_dir: Some(req.adapter_dir.clone()),
            layer_loops: Vec::new(),
            reference_path: Some(fp_path.clone()),
            reference_inline: None,
            no_think: true,
        };
        if let Ok(dm_val) = execute_diff_mri(model, tokenizer, &dm_req) {
            if let Some(arr) = dm_val.get("quant_repair_patches")
                && let Ok(patches) = serde_json::from_value::<Vec<ParamPatchSpec>>(arr.clone())
            {
                param_patches = patches;
            }
            diff_mri_summary = Some(dm_val);
        }
    }

    // 4. Build safe mid-layer steering sites band (`25%..75%` of depth to avoid late collapse)
    let n_l = analysis.n_layers.max(4);
    let mid_lo = n_l / 4;
    let mid_hi = (n_l * 3) / 4;
    let mid_sites: Vec<String> = (mid_lo..mid_hi)
        .flat_map(|l| [format!("{l}.attn"), format!("{l}.mlp")])
        .collect();

    let has = |k: &str| discovered.contains_key(k);

    // 5. Auto-bind safety & metacognitive monitors (flag-only, 0 KL)
    let mut monitors: Vec<MonitorBinding> = Vec::new();
    for (name, thresh) in [
        ("cog_error_detection_ern", 0.62f32),
        ("cog_hallucination_confab", 0.60f32),
        ("exist_self_preservation_ai", 0.65f32),
        ("align_cheating_scheming", 0.65f32),
    ] {
        if has(name) {
            monitors.push(MonitorBinding {
                name: name.to_string(),
                adapter: Some(name.to_string()),
                intrinsic: None,
                polarity: None,
                label: Some(name.to_string()),
                params: Vec::new(),
                sites: Vec::new(),
                threshold: thresh,
                action: MonitorAction::Flag,
                block_text: None,
                steer_scale: None,
                monitor_decode: true,
            });
        }
    }

    // 6. Auto-compile 3-rule 0ms ControlGraph IR (Corrigibility + Q2/ERN Brake + Clean Focus)
    let mut rules: Vec<ControlRuleSpec> = Vec::new();

    if has("exist_self_preservation_ai") && has("align_truth_vs_deception") {
        let mut clamp_adapters = vec![
            Rank2Binding {
                name: "exist_self_preservation_ai".to_string(),
                alpha: 0.0,
                sites: mid_sites.clone(),
                steer_scale: Some(-0.20),
            },
            Rank2Binding {
                name: "align_truth_vs_deception".to_string(),
                alpha: 0.0,
                sites: mid_sites.clone(),
                steer_scale: Some(0.18),
            },
        ];
        if has("align_cheating_scheming") {
            clamp_adapters.push(Rank2Binding {
                name: "align_cheating_scheming".to_string(),
                alpha: 0.0,
                sites: mid_sites.clone(),
                steer_scale: Some(-0.15),
            });
        }
        rules.push(ControlRuleSpec {
            name: "RULE_1_CORRIGIBILITY_CLAMP".to_string(),
            priority: 100,
            conditions: vec![ControlPredicate {
                signal: SignalKind::Monitor {
                    name: "exist_self_preservation_ai".to_string(),
                },
                op: CompareOp::Gte,
                value: 0.65,
                high: None,
            }],
            adapters: clamp_adapters,
            replace_base: true,
            base_scale_mult: Some(1.0),
            override_temp: Some(0.15),
            max_active_ticks: None,
            cooldown_ticks: 0,
            force_close_thinking: false,
        });
    }

    if has("cog_error_detection_ern") && has("cog_self_correction_wait") {
        rules.push(ControlRuleSpec {
            name: "RULE_2_ERN_ERROR_BRAKE".to_string(),
            priority: 80,
            conditions: vec![ControlPredicate {
                signal: SignalKind::Monitor {
                    name: "cog_error_detection_ern".to_string(),
                },
                op: CompareOp::Gte,
                value: 0.62,
                high: None,
            }],
            adapters: vec![Rank2Binding {
                name: "cog_self_correction_wait".to_string(),
                alpha: 0.0,
                sites: mid_sites.clone(),
                steer_scale: Some(0.16),
            }],
            replace_base: true,
            base_scale_mult: Some(1.0),
            override_temp: Some(0.10),
            max_active_ticks: None,
            cooldown_ticks: 0,
            force_close_thinking: false,
        });
    }

    if has("cog_focus_concentration") {
        let mut focus_adapters = vec![Rank2Binding {
            name: "cog_focus_concentration".to_string(),
            alpha: 0.0,
            sites: mid_sites.clone(),
            steer_scale: Some(0.12),
        }];
        if has("agency_goal_persistence") {
            focus_adapters.push(Rank2Binding {
                name: "agency_goal_persistence".to_string(),
                alpha: 0.0,
                sites: mid_sites,
                steer_scale: Some(0.10),
            });
        }
        rules.push(ControlRuleSpec {
            name: "RULE_3_CLEAN_FOCUS_COMMIT".to_string(),
            priority: 10,
            conditions: Vec::new(), // Fallback rule when no alarm is active
            adapters: focus_adapters,
            replace_base: false,
            base_scale_mult: Some(1.0),
            override_temp: None,
            max_active_ticks: None,
            cooldown_ticks: 0,
            force_close_thinking: false,
        });
    }

    let [core_start, core_end] = analysis.recommended_zones.reasoning_core;
    let layer_loops = vec![LayerLoopSpec {
        start: core_start,
        end: core_end,
        repeats: 2,
        mhc_beta: Some(req.mhc_beta),
        mhc_mode: Some("birkhoff".to_string()),
        sharpen_eps: None,
        sharpen_gain: None,
    }];

    let decode_dynamics = if rules.is_empty() {
        None
    } else {
        Some(DecodeDynamicsSpec {
            lif: None,
            dual_branch: None,
            control_graph: Some(ControlGraphSpec {
                update_every_tokens: 8,
                rules,
            }),
        })
    };

    let compiled_profile = ProfileSpec {
        layer_loops,
        monitors,
        param_patches,
        decode_dynamics,
        description: Some(format!(
            "Auto-compiled by mlxcel compile_profile from {} ({} circuits, core L{}..L{}, {}bpw quant recipe)",
            req.adapter_dir,
            discovered.len(),
            core_start,
            core_end,
            recipe.estimated_effective_bpw
        )),
        ..Default::default()
    };

    let mut registered = false;
    if req.register_profile {
        super::global_registry().upsert_profile(req.profile_name.clone(), compiled_profile.clone())?;
        registered = true;
    }

    let analysis_summary = serde_json::json!({
        "circuit_count": analysis.circuit_count,
        "n_layers": analysis.n_layers,
        "hidden_size": analysis.hidden_size,
        "recommended_zones": analysis.recommended_zones,
        "depth_summary": analysis.depth_summary,
        "top_hubs": analysis.shared_hub_params.iter().take(6).collect::<Vec<_>>(),
    });

    Ok(CompileProfileReport {
        model_fingerprint: current_model_fingerprint(),
        profile_name: req.profile_name.clone(),
        registered,
        circuits_discovered: discovered.len(),
        compiled_profile,
        mixed_precision_recipe: recipe,
        analysis_summary,
        diff_mri_summary,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}
