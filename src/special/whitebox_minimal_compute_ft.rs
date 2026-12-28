// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Track 33 — White-Box Minimal-Compute Heavy Fine-Tuning & Tri-Lobe Cognitive Engine (`WB-FT-v1`).
//!
//! Pairs with the `XL-UFKP-v4.2` Cross-Lingual N-Gram Backbone (`0` VJP/fact, `Holdout MaxKL == 0.0`)
//! and implements five pure-Rust / MLX white-box mechanisms:
//!
//! - **A. White-Box CLS Memory-vs-Skill Data Scorer (`score_and_partition_cls_corpus`)**:
//!   Zero-backward (`0-VJP`) morphological & operator-fork complexity scorer partitioning a mixed
//!   training corpus into `EpisodicNgramFacts` (`0`-step N-Gram compilation) vs
//!   `ProceduralSkillTrajectories` (routed to Pinpoint Prefrontal LoRA fine-tuning).
//! - **B. `J_LoRA-v2` Zero-Backward (`0-VJP`) White-Box Locus Scorer (`discover_j_lora_v2_zero_vjp`)**:
//!   Scores candidate `(layer, module)` targets in **1 frozen forward pass per probe (`0` `value_and_grad` calls)**:
//!   `J_LoRA^(2)(l, m) = D_concept(l) * eta_null(l) * G_arch(l, m) * A_readout(l) * W_depth_safe(l)`
//!   using live `LoadedModel` anatomy inspection (`Gemma4` Global Full-Attention Non-SWA hubs with `d_in == H`
//!   and `mid [16..32)` suppression; `MuseGlimmer` Global `NoPE` hubs; `Qwen4` Full-Attention `QSA` hubs;
//!   Dense `[0.64L..0.90L]` excluding terminal `L - 1`) and `Null(U_nb^T)` Concept-Init (`B = 0` at Step 0).
//! - **C. `M1` — `0-VJP` Closed-Form FP64 Cholesky Ridge / Gauss-Newton Prefrontal LoRA Solver
//!   (`solve_zero_vjp_closed_form_ridge_lora`)**:
//!   Computes target post-norm margin corrections `Delta H*` in `Null(U_nb^T)` and solves the `r x r`
//!   symmetric positive-definite ridge system in FP64 Cholesky (`< 5 ms`, `0` autograd!) + monotonic
//!   forward damping & Gram-trace Frobenius trust-region projection.
//! - **D. `M2 + M3` — Exact-`log Z_rest` Active-SubVocab + `3`-Channel Fork-Token Sparse Cached-Trunk
//!   Heavy VJP Trainer (`train_wb_minimal_compute_heavy_lora`)**:
//!   Caches frozen trunk `[0 .. l_min - 1]` ONCE across `N` epochs, projects only onto active `W_sub_t: [H, V_sub]`
//!   augmented with frozen exact background partition `log_z_rest` (`loss_exact_subvocab == loss_full_vocab`
//!   to `< 1e-5` at `theta = 0`), and retains only high-value `3`-channel fork/uncertain/wrong/numeric/JSON
//!   tokens (`score(t) >= tau_fork`), enabling `180-240` heavy multi-epoch optimizer steps in seconds.
//! - **E. `BallparkAndMicroComputeEngine` (`IPS` Intraparietal Sulcus `어림셈 / 어림수` Ballpark Estimator
//!   + `10x` Fermi Magnitude-Error Gate + `< 20 us` Live Subvocal `[Calc: ... =` Micro-Compute ALU)**.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::runtime_lora::{AutoClaimedLoraTarget, SharedLoraScale, TracedLoraThetaGuard};
use mlxcel_core::{MlxArray, UniquePtr};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;

use super::layer_embed::capture_all_stages_and_last_logits_once;
use super::ple_trainer::AutogradGuard;
use super::universal_reflex_lora::{
    ActiveSubVocabCache, CachedUniversalExample, EncodedTrajectory, UniversalPrefixSnapshot,
    build_cached_example, dot_f64, export_universal_dual_cartridge, extract_gemma4_text_model,
    extract_qwen35_text_model, init_zero_b_theta_for_active_targets, mgs_orthonormal_basis,
    normalize_f64, parse_layer_and_module_kind, project_onto_nullspace,
};
use super::whitebox_cls_kv_harvester::{
    clamp_lora_frobenius_gram_trace, is_tier1_specific_entity_anchor,
};

fn sanitize_home_path_internal(s: &str) -> String {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return s.replace(&home, "~");
    }
    s.to_string()
}

// =============================================================================
// A. White-Box CLS Memory-vs-Skill Data Scorer (`0` VJP / `0` Backward FLOPs)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClsRouteDecision {
    /// Declarative episodic / cross-lingual entity-constant-code binding -> `XL-UFKP-v4.2` (`0` VJP).
    EpisodicNgramFact,
    /// Compositional synthesis / proviso / JSON / base-retain trajectory -> Prefrontal LoRA fine-tuning.
    ProceduralSkillTrajectory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClsRawTrainingItem {
    pub id: String,
    pub prompt_text: String,
    pub target_or_clause_text: String,
    /// Optional `<think>` / recalled context prefix if formatted as a trajectory.
    pub context_or_thought_prefix: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClsItemScoreReceipt {
    pub id: String,
    pub episodic_binding_score: f32,
    pub procedural_skill_score: f32,
    pub specific_anchor_tokens: usize,
    pub oov_code_tokens: usize,
    pub operator_and_proviso_markers: usize,
    pub decision: ClsRouteDecision,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClsCorpusPartitionReport {
    pub total_items: usize,
    pub episodic_ngram_count: usize,
    pub procedural_skill_count: usize,
    pub backward_vjp_flops_used: usize,
    pub elapsed_ms: f64,
    pub episodic_indices: Vec<usize>,
    pub procedural_indices: Vec<usize>,
    pub item_receipts: Vec<ClsItemScoreReceipt>,
}

fn looks_like_oov_alnum_code(tok: &str) -> bool {
    let t = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
    if t.len() < 4 {
        return false;
    }
    let has_digit = t.chars().any(|c| c.is_ascii_digit());
    let has_alpha = t.chars().any(|c| c.is_ascii_alphabetic());
    let has_sep_or_upper = t.contains('-')
        || t.contains('_')
        || t.starts_with("0x")
        || t.chars().filter(|c| c.is_ascii_uppercase()).count() >= 2;
    has_digit && has_alpha && has_sep_or_upper
}

/// Scores and partitions a mixed raw training corpus into `EpisodicNgramFacts` (`0` gradient steps)
/// vs `ProceduralSkillTrajectories` (Prefrontal LoRA SFT + retain) using zero backward passes.
pub fn score_and_partition_cls_corpus(items: &[ClsRawTrainingItem]) -> ClsCorpusPartitionReport {
    let t0 = Instant::now();
    let mut episodic_indices = Vec::with_capacity(items.len());
    let mut procedural_indices = Vec::with_capacity(items.len());
    let mut receipts = Vec::with_capacity(items.len());

    let proviso_and_op_keywords: &[&str] = &[
        "[verified record",
        "[ballpark:",
        "[calc:",
        "[scratchpad]",
        "min(",
        "max(",
        "clamp(",
        "mod(",
        "provided that",
        "override",
        "proviso",
        "exception",
        "unless",
        "however",
        "sum ",
        "difference",
        "ratio",
        "combined",
        "json",
        "unregistered",
        "abstain",
        "단,",
        "다만",
        "예외",
        "상한",
        "하한",
        "합산",
        "차이",
        "비율",
        "반면",
        "기록 없음",
        "ただし",
        "例外",
        "上限",
        "下限",
        "合計",
        "差分",
        "未登録",
        "但",
        "除非",
        "总和",
        "差值",
        "未注册",
        "def ",
        "select ",
        "return ",
    ];

    let general_discourse_prompts: &[&str] = &[
        "explain ",
        "summarize ",
        "write a ",
        "why does ",
        "compare ",
        "describe ",
        "how does ",
        "state ",
        "설명하",
        "요약하",
        "작성하",
        "이유를",
        "원리를",
        "차이를",
        "説明し",
        "要約し",
        "解释",
        "简述",
    ];

    for (idx, item) in items.iter().enumerate() {
        let combined = format!(
            "{} {} {}",
            item.prompt_text, item.context_or_thought_prefix, item.target_or_clause_text
        );
        let low = combined.to_lowercase();
        let prompt_low = item.prompt_text.to_lowercase();
        let target_trim = item.target_or_clause_text.trim();

        let mut specific_anchors = 0usize;
        let mut oov_codes = 0usize;
        let mut numeric_bindings = 0usize;

        for raw_w in combined.split_whitespace() {
            if is_tier1_specific_entity_anchor(raw_w) {
                specific_anchors += 1;
            }
            if looks_like_oov_alnum_code(raw_w) {
                oov_codes += 1;
            }
            let clean_n = raw_w.trim_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != '-');
            if !clean_n.is_empty()
                && clean_n.chars().any(|c| c.is_ascii_digit())
                && clean_n.parse::<f64>().is_ok()
            {
                numeric_bindings += 1;
            }
        }
        // Also detect CJK/Hangul unspaced OOV code spans (`ABC-1234`) embedded inside particles
        let bytes = combined.as_bytes();
        let mut bi = 0usize;
        while bi < bytes.len() {
            if bytes[bi].is_ascii_alphanumeric() {
                let s = bi;
                while bi < bytes.len()
                    && (bytes[bi].is_ascii_alphanumeric() || bytes[bi] == b'-' || bytes[bi] == b'_')
                {
                    bi += 1;
                }
                if let Ok(sub) = std::str::from_utf8(&bytes[s..bi])
                    && looks_like_oov_alnum_code(sub)
                    && oov_codes == 0
                {
                    oov_codes += 1;
                }
            } else {
                bi += 1;
            }
        }

        let mut op_markers = 0usize;
        for &kw in proviso_and_op_keywords {
            if low.contains(kw) {
                op_markers += 1;
            }
        }
        let has_json_schema = (target_trim.starts_with('{') && target_trim.ends_with('}'))
            || (target_trim.contains("\":") && target_trim.contains('{'));
        if has_json_schema {
            op_markers += 3;
        }
        let has_arith_eq = item.context_or_thought_prefix.contains('=')
            || (target_trim.contains('=')
                && (target_trim.contains('+')
                    || target_trim.contains('*')
                    || target_trim.contains('/')));
        if has_arith_eq {
            op_markers += 2;
        }
        let has_thought_replay = !item.context_or_thought_prefix.trim().is_empty();
        if has_thought_replay {
            op_markers += 4;
        }
        let is_interrogative_or_imperative = prompt_low.contains('?')
            || prompt_low.contains('？')
            || prompt_low.contains("ください")
            || prompt_low.contains("하세요")
            || prompt_low.contains("답하")
            || prompt_low.contains("说明")
            || prompt_low.contains("请")
            || prompt_low.contains("convert ")
            || prompt_low.contains("compute ")
            || prompt_low.contains("reply ");
        let is_general_open_qa = oov_codes == 0
            && (is_interrogative_or_imperative
                || general_discourse_prompts
                    .iter()
                    .any(|&gp| prompt_low.contains(gp)));
        if is_general_open_qa {
            op_markers += 4;
        }

        let is_single_declarative_spec = !has_thought_replay
            && !has_json_schema
            && !is_interrogative_or_imperative
            && oov_codes >= 1
            && numeric_bindings >= 1
            && op_markers == 0;

        let episodic_score = (oov_codes as f32) * 2.6
            + (specific_anchors.min(4) as f32) * 1.1
            + (numeric_bindings.min(3) as f32) * 0.9
            + if is_single_declarative_spec { 3.5 } else { 0.0 };

        let procedural_score = (op_markers as f32) * 2.4
            + if has_json_schema { 3.0 } else { 0.0 }
            + if has_thought_replay { 4.0 } else { 0.0 }
            + if is_general_open_qa { 4.5 } else { 0.0 }
            + if oov_codes == 0 { 4.2 } else { 0.0 };

        let decision = if episodic_score > procedural_score {
            episodic_indices.push(idx);
            ClsRouteDecision::EpisodicNgramFact
        } else {
            procedural_indices.push(idx);
            ClsRouteDecision::ProceduralSkillTrajectory
        };

        receipts.push(ClsItemScoreReceipt {
            id: item.id.clone(),
            episodic_binding_score: episodic_score,
            procedural_skill_score: procedural_score,
            specific_anchor_tokens: specific_anchors,
            oov_code_tokens: oov_codes,
            operator_and_proviso_markers: op_markers,
            decision,
        });
    }

    ClsCorpusPartitionReport {
        total_items: items.len(),
        episodic_ngram_count: episodic_indices.len(),
        procedural_skill_count: procedural_indices.len(),
        backward_vjp_flops_used: 0,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        episodic_indices,
        procedural_indices,
        item_receipts: receipts,
    }
}

// =============================================================================
// B. `J_LoRA-v2`: Zero-Backward (`0-VJP`) White-Box Anatomy & Locus Scorer
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArchFamilyAnatomy {
    Gemma4Hybrid,
    MuseGlimmerHybrid,
    Qwen4HybridQsa,
    UniformDenseOrSwa,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LayerAnatomySpec {
    pub layer_idx: usize,
    pub is_global_full_attn: bool,
    pub is_kv_consumer: bool,
    pub is_kv_producer: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhiteboxModelAnatomy {
    pub family: ArchFamilyAnatomy,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub layers: Vec<LayerAnatomySpec>,
}

/// Pure arithmetic anatomy scorer `G_arch(l, m) * W_depth_safe(l)` exposed for both live
/// `LoadedModel` inspection and deterministic cross-architecture unit testing.
pub fn compute_g_arch_and_depth_safe(
    anatomy: &WhiteboxModelAnatomy,
    layer_idx: usize,
    module_kind: &str,
    in_features: usize,
    out_features: usize,
) -> (f64, f64) {
    let n_l = anatomy.num_layers.max(1);
    // Expressly exclude terminal `final_norm`-adjacent layer `L - 1` across ALL architectures
    // so frozen `XL-UFKP-v4.2` terminal N-gram replay remains 100% orthogonal!
    if layer_idx + 1 >= n_l {
        return (0.0, 0.0);
    }
    let rho = ((layer_idx + 1) as f64) / (n_l as f64);
    let h = anatomy.hidden_size;
    let spec = anatomy
        .layers
        .get(layer_idx)
        .copied()
        .unwrap_or(LayerAnatomySpec {
            layer_idx,
            is_global_full_attn: true,
            is_kv_consumer: false,
            is_kv_producer: false,
        });

    match anatomy.family {
        ArchFamilyAnatomy::Gemma4Hybrid => {
            // 1. Strictly reject SWA layers (`!is_global_full_attn`, preventing Paper 29's `31B` `[41,45,50,55]` regression!)
            if !spec.is_global_full_attn {
                return (0.0, 0.0);
            }
            // 2. Enforce `in_features == H` (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`) where wide-head
            // `o_proj`/`down_proj` have `d_in != H`, guaranteeing `Null(U_nb^T)` Concept-Init compatibility!
            if in_features != h {
                return (0.0, 0.0);
            }
            // 3. Depth safety: suppress early `[0..0.52L)` AND Paper 32 Suite E6b's `48L 12B` `mid [16..32)` collapse band!
            let w_depth = if n_l == 48 && (16..32).contains(&layer_idx) {
                0.02
            } else if rho < 0.48 {
                0.0
            } else if (0.55..=0.92).contains(&rho) {
                1.0
            } else if rho >= 0.48 && rho < 0.55 {
                0.55
            } else {
                0.70
            };
            // Prefer Non-KV-consumer / KV-producer Global Hubs first (`23` on `42L E4B`, `[35,41]` on `12B`,
            // `[17,23]` on `30L 26B`, `[35,41,47,53]` on `60L 31B`), while keeping KV-shared global `q_proj`/MLP
            // hubs (`29, 35` on `42L E4B`) eligible right behind `23`!
            let hub_mult = if spec.is_kv_producer {
                1.30
            } else if !spec.is_kv_consumer {
                1.18
            } else {
                0.92
            };
            let mod_mult = match module_kind {
                "attn.q_proj" | "attn.k_proj" | "attn.v_proj" => 1.12,
                "mlp.up_proj" | "mlp.gate_proj" => 0.90,
                _ => {
                    let _ = out_features;
                    0.50
                }
            };
            (hub_mult * mod_mult, w_depth)
        }
        ArchFamilyAnatomy::MuseGlimmerHybrid => {
            // `52L` (`39` SWA + `13` Global `NoPE` `(l + 1) % 4 == 0`): strictly select interior Global `NoPE` hubs
            // (e.g. `[35, 39, 43, 47]`), excluding SWA layers and terminal `51`!
            if !spec.is_global_full_attn {
                return (0.0, 0.0);
            }
            let w_depth = if (0.64..=0.93).contains(&rho) {
                1.0
            } else if (0.52..0.64).contains(&rho) {
                0.35
            } else {
                0.0
            };
            let mod_mult = if in_features == h {
                match module_kind {
                    "attn.q_proj" | "attn.k_proj" | "attn.v_proj" | "mlp.up_proj"
                    | "mlp.gate_proj" => 1.05,
                    _ => 0.90,
                }
            } else {
                0.85
            };
            (mod_mult, w_depth)
        }
        ArchFamilyAnatomy::Qwen4HybridQsa => {
            // `40L` (`30` GDN + `10` Full-Attn QSA `l % 4 == 3`): strictly select upper-middle QSA hubs `[23, 27, 31, 35]`!
            if !spec.is_global_full_attn || module_kind.starts_with("gdn.") {
                return (0.0, 0.0);
            }
            let w_depth = if (0.56..=0.92).contains(&rho) {
                1.0
            } else if (0.45..0.56).contains(&rho) {
                0.25
            } else {
                0.0
            };
            let mod_mult = if in_features == h { 1.08 } else { 0.88 };
            (mod_mult, w_depth)
        }
        ArchFamilyAnatomy::UniformDenseOrSwa => {
            // Uniform Dense (`Qwen3`, `Kanana2O`): upper-middle prefrontal band `[0.64L .. 0.90L]`, excluding `L - 1`!
            let w_depth = if (0.64..=0.91).contains(&rho) {
                1.0
            } else if (0.55..0.64).contains(&rho) || (rho > 0.91 && layer_idx + 1 < n_l) {
                0.30
            } else {
                0.0
            };
            let hub_mult = if spec.is_global_full_attn { 1.05 } else { 0.80 };
            let mod_mult = if in_features == h { 1.05 } else { 0.92 };
            (hub_mult * mod_mult, w_depth)
        }
    }
}

/// Inspects a live `LoadedModel` to build its exact `WhiteboxModelAnatomy` (`0` forward passes!).
pub fn inspect_whitebox_model_anatomy(model: &LoadedModel) -> Result<WhiteboxModelAnatomy> {
    if let Ok((tm, _)) = extract_gemma4_text_model(model) {
        let n_l = tm.layers.len();
        let h = tm.config.hidden_size;
        let kv_src = tm.kv_sharing_source_layers();
        let mut layers = Vec::with_capacity(n_l);
        for l in 0..n_l {
            let is_glob = tm
                .config
                .layer_types
                .get(l)
                .map(|s| s == "full_attention")
                .unwrap_or(l % 6 == 5);
            let is_consumer = tm.config.num_kv_shared_layers > 0
                && l >= tm.config.first_kv_shared_layer_idx();
            let is_producer = kv_src
                .map(|(sl, fl)| sl == l || fl == l)
                .unwrap_or(false);
            layers.push(LayerAnatomySpec {
                layer_idx: l,
                is_global_full_attn: is_glob,
                is_kv_consumer: is_consumer,
                is_kv_producer: is_producer,
            });
        }
        return Ok(WhiteboxModelAnatomy {
            family: ArchFamilyAnatomy::Gemma4Hybrid,
            num_layers: n_l,
            hidden_size: h,
            layers,
        });
    }

    match model {
        LoadedModel::MuseGlimmer(mg) => {
            let (h, globs) = mg.inner_text_model().whitebox_anatomy();
            let n_l = globs.len();
            let layers = globs
                .into_iter()
                .enumerate()
                .map(|(l, g)| LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: g,
                    is_kv_consumer: false,
                    is_kv_producer: false,
                })
                .collect();
            Ok(WhiteboxModelAnatomy {
                family: ArchFamilyAnatomy::MuseGlimmerHybrid,
                num_layers: n_l,
                hidden_size: h,
                layers,
            })
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            let (h, globs) = vlm.text.inner_text_model().whitebox_anatomy();
            let n_l = globs.len();
            let layers = globs
                .into_iter()
                .enumerate()
                .map(|(l, g)| LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: g,
                    is_kv_consumer: false,
                    is_kv_producer: false,
                })
                .collect();
            Ok(WhiteboxModelAnatomy {
                family: ArchFamilyAnatomy::MuseGlimmerHybrid,
                num_layers: n_l,
                hidden_size: h,
                layers,
            })
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let n_l = model.num_layers();
            let qcfg = vlm.text_model.config();
            let h = qcfg.raw.hidden_size;
            let interval = qcfg.raw.full_attention_interval.max(1);
            let mut layers = Vec::with_capacity(n_l);
            for l in 0..n_l {
                let is_glob = if let Some(ref lt) = qcfg.raw.layer_types
                    && let Some(t) = lt.get(l)
                {
                    t.contains("full") || t == "attention"
                } else {
                    (l + 1) % interval == 0
                };
                layers.push(LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: is_glob,
                    is_kv_consumer: false,
                    is_kv_producer: false,
                });
            }
            Ok(WhiteboxModelAnatomy {
                family: ArchFamilyAnatomy::Qwen4HybridQsa,
                num_layers: n_l,
                hidden_size: h,
                layers,
            })
        }
        _ => {
            let n_l = model.num_layers();
            // Infer `H` via a 1-token `layer_embed` capture if needed
            let (stages, _) = capture_all_stages_and_last_logits_once(model, &[1])?;
            let h = stages
                .get("final_norm")
                .or_else(|| stages.values().next())
                .map(|v| v.len())
                .unwrap_or(1024);
            let is_kanana = matches!(model, LoadedModel::Kanana2O(_));
            let layers = (0..n_l)
                .map(|l| LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: if is_kanana { (l + 1) % 4 == 0 } else { true },
                    is_kv_consumer: false,
                    is_kv_producer: false,
                })
                .collect();
            Ok(WhiteboxModelAnatomy {
                family: ArchFamilyAnatomy::UniformDenseOrSwa,
                num_layers: n_l,
                hidden_size: h,
                layers,
            })
        }
    }
}

/// Returns candidate union layers to claim during `load_readonly_model_with_auto_lora` so a
/// single model load supports `Arm 2` (full-depth multi-band LoRA), `J_LoRA-v1`, `J_LoRA-v2`,
/// `Arm 3` (`M1` Ridge), and `Arm 4 / Arm 5` (`WB-FT-v1`).
pub fn union_candidate_layers_for_arch(num_layers: usize, slug_or_type: &str) -> Vec<usize> {
    let low = slug_or_type.to_lowercase();
    let mut set = BTreeSet::new();
    // Representative early + mid layers for `Arm 2` full-depth uncached LoRA & `J_LoRA` depth curve:
    for pct in [15usize, 35, 50] {
        let l = ((num_layers * pct) / 100).min(num_layers.saturating_sub(1));
        set.insert(l);
    }
    if low.contains("gemma4") {
        let stride = if num_layers == 35 { 5usize } else { 6usize };
        let mut g = stride - 1;
        while g < num_layers {
            set.insert(g);
            g += stride;
        }
        // Include late SWA candidates too so `J_LoRA-v1` vs `J_LoRA-v2` directly contrasts SWA vs Global Hubs!
        for l in num_layers.saturating_sub(5)..num_layers {
            set.insert(l);
        }
    } else if low.contains("muse") || low.contains("kanana") {
        let mut g = 3usize;
        while g < num_layers {
            set.insert(g);
            g += 4;
        }
        for l in num_layers.saturating_sub(4)..num_layers {
            set.insert(l);
        }
    } else if low.contains("qwen4") {
        let mut g = 3usize;
        while g < num_layers {
            set.insert(g);
            g += 4;
        }
        for l in num_layers.saturating_sub(4)..num_layers {
            set.insert(l);
        }
    } else {
        for l in ((num_layers * 60) / 100)..num_layers {
            set.insert(l);
        }
    }
    set.into_iter().collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JLoraV2TargetScore {
    pub target_idx: usize,
    pub prefix: String,
    pub layer_idx: usize,
    pub depth_ratio: f64,
    pub module_kind: String,
    pub in_features: usize,
    pub out_features: usize,
    pub params: usize,
    pub d_concept: f64,
    pub eta_null: f64,
    pub g_arch: f64,
    pub a_readout: f64,
    pub w_depth_safe: f64,
    pub j_lora_v2_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JLoraV2DiscoveryReport {
    pub scan_elapsed_ms: f64,
    pub vjp_calls_used: usize,
    pub forward_probes_used: usize,
    pub arch_family: String,
    pub num_candidate_projections: usize,
    pub selected_top_k: usize,
    pub selected_layers: Vec<usize>,
    pub selected_trainable_params: usize,
    pub selected_bf16_bytes: usize,
    pub step0_b_is_exact_zero: bool,
    pub top_selected_targets: Vec<JLoraV2TargetScore>,
}

/// Extracts a compact `[H, V_sub]` FP32 readout matrix across all supported `LoadedModel` variants.
pub(crate) fn extract_model_subvocab_weight_t(
    model: &LoadedModel,
    hidden_size: usize,
    subvocab_ids: &[i32],
) -> Result<UniquePtr<MlxArray>> {
    if let Ok((tm, _)) = extract_gemma4_text_model(model) {
        return Ok(mlxcel_core::astype(
            &tm.build_subvocab_head_weight_t(subvocab_ids),
            dtype::FLOAT32,
        ));
    }
    match model {
        LoadedModel::MuseGlimmer(mg) => Ok(mg.inner_text_model().build_subvocab_head_weight_t(subvocab_ids)),
        LoadedModel::MuseGlimmerVLM(vlm) => {
            Ok(vlm.text.inner_text_model().build_subvocab_head_weight_t(subvocab_ids))
        }
        LoadedModel::Qwen3(q3) => {
            let h_i32 = hidden_size as i32;
            let eye = mlxcel_core::reshape(
                &mlxcel_core::eye(h_i32, h_i32, 0, dtype::FLOAT32),
                &[1, h_i32, h_i32],
            );
            let full_t = mlxcel_core::astype(&q3.logits_from_normed(&eye), dtype::FLOAT32);
            let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[subvocab_ids.len() as i32]);
            let wt = mlxcel_core::reshape(
                &mlxcel_core::take(&full_t, &ids_arr, 2),
                &[h_i32, subvocab_ids.len() as i32],
            );
            mlxcel_core::eval(&wt);
            Ok(wt)
        }
        LoadedModel::Kanana2O(k2) => {
            let inner = k2.inner_text_model();
            let h_i32 = hidden_size as i32;
            let eye = mlxcel_core::reshape(
                &mlxcel_core::eye(h_i32, h_i32, 0, dtype::FLOAT32),
                &[1, h_i32, h_i32],
            );
            let full_t = mlxcel_core::astype(&inner.logits_from_normed(&eye), dtype::FLOAT32);
            let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[subvocab_ids.len() as i32]);
            let wt = mlxcel_core::reshape(
                &mlxcel_core::take(&full_t, &ids_arr, 2),
                &[h_i32, subvocab_ids.len() as i32],
            );
            mlxcel_core::eval(&wt);
            Ok(wt)
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let h_i32 = hidden_size as i32;
            let eye = mlxcel_core::reshape(
                &mlxcel_core::eye(h_i32, h_i32, 0, dtype::FLOAT32),
                &[1, h_i32, h_i32],
            );
            let full_t = mlxcel_core::astype(&vlm.text_model.logits(&eye), dtype::FLOAT32);
            let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[subvocab_ids.len() as i32]);
            let wt = mlxcel_core::reshape(
                &mlxcel_core::take(&full_t, &ids_arr, 2),
                &[h_i32, subvocab_ids.len() as i32],
            );
            mlxcel_core::eval(&wt);
            Ok(wt)
        }
        _ if extract_qwen35_text_model(model).is_some() => {
            let tm = extract_qwen35_text_model(model).unwrap();
            Ok(tm.build_subvocab_head_weight_t(subvocab_ids))
        }
        _ => bail!("Unsupported LoadedModel variant for extract_model_subvocab_weight_t"),
    }
}

/// Runs **`J_LoRA-v2`: Zero-Backward (`0-VJP`) White-Box Locus Scorer** in `1` frozen forward pass
/// per probe (`0` `value_and_grad` calls!), returning `(selected_mask, theta_concept_zero_b, report)`.
pub fn discover_j_lora_v2_zero_vjp(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    total_theta_len: usize,
    pos_probe_trajs: &[EncodedTrajectory],
    neighbor_probe_trajs: &[EncodedTrajectory],
    top_k_select: usize,
    seed: u64,
) -> Result<(Vec<bool>, Vec<f32>, JLoraV2DiscoveryReport)> {
    let t0 = Instant::now();
    scale_handle.set(0.0);

    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;

    let mut cand_layers_set = BTreeSet::new();
    let mut target_meta: Vec<Option<(usize, &'static str)>> = Vec::with_capacity(all_targets.len());
    for t in all_targets {
        let parsed = parse_layer_and_module_kind(&t.prefix);
        if let Some((l_idx, _)) = parsed {
            cand_layers_set.insert(l_idx);
        }
        target_meta.push(parsed);
    }
    let cand_layers: Vec<usize> = cand_layers_set.into_iter().collect();
    if cand_layers.is_empty() {
        bail!("discover_j_lora_v2_zero_vjp found 0 layer targets");
    }

    // 1. Single frozen forward pass per probe (`0` VJP!) capturing ALL layer stages + final logits!
    let n_pos = pos_probe_trajs.len().clamp(1, 6);
    let n_nb = neighbor_probe_trajs.len().clamp(1, 6);

    let mut pos_stages: Vec<BTreeMap<String, Vec<f32>>> = Vec::with_capacity(n_pos);
    let mut pos_target_comp_pairs: Vec<(i32, i32)> = Vec::with_capacity(n_pos);
    let mut readout_pair_toks = BTreeSet::new();

    for tr in pos_probe_trajs.iter().take(n_pos) {
        let sup_p = tr
            .sup_input_positions
            .first()
            .copied()
            .unwrap_or(tr.token_ids.len().saturating_sub(2));
        let cut = (sup_p + 1).min(tr.token_ids.len());
        let tgt_tok = *tr.token_ids.get(sup_p + 1).unwrap_or(&0);
        let (stages, logits) = capture_all_stages_and_last_logits_once(model, &tr.token_ids[..cut])?;
        let mut comp_tok = 0i32;
        let mut best_v = f32::NEG_INFINITY;
        for (vi, &lv) in logits.iter().enumerate() {
            let tid = vi as i32;
            if tid != tgt_tok && lv > best_v {
                best_v = lv;
                comp_tok = tid;
            }
        }
        readout_pair_toks.insert(tgt_tok.max(0));
        readout_pair_toks.insert(comp_tok.max(0));
        pos_target_comp_pairs.push((tgt_tok.max(0), comp_tok.max(0)));
        pos_stages.push(stages);
    }

    let mut nb_stages: Vec<BTreeMap<String, Vec<f32>>> = Vec::with_capacity(n_nb);
    for tr in neighbor_probe_trajs.iter().take(n_nb) {
        let sup_p = tr
            .sup_input_positions
            .first()
            .copied()
            .unwrap_or(tr.token_ids.len().saturating_sub(2));
        let cut = (sup_p + 1).min(tr.token_ids.len());
        let (stages, _) = capture_all_stages_and_last_logits_once(model, &tr.token_ids[..cut])?;
        nb_stages.push(stages);
    }

    // 2. Build normalized target-vs-competitor unembedding contrast `u_bar in R^H` (`0` VJP!)
    let pair_ids: Vec<i32> = readout_pair_toks.into_iter().collect();
    let w_pair_t = extract_model_subvocab_weight_t(model, h, &pair_ids)?;
    let w_pair_flat = mlxcel_core::utils::array_to_vec_f32(&w_pair_t);
    let n_pair_cols = pair_ids.len();
    let tok_to_col: HashMap<i32, usize> = pair_ids
        .iter()
        .enumerate()
        .map(|(ci, &tid)| (tid, ci))
        .collect();

    let mut u_bar = vec![0.0f64; h];
    for &(yt, ct) in &pos_target_comp_pairs {
        if let (Some(&yc), Some(&cc)) = (tok_to_col.get(&yt), tok_to_col.get(&ct)) {
            let mut diff = vec![0.0f64; h];
            for r in 0..h {
                let wy = w_pair_flat[r * n_pair_cols + yc] as f64;
                let wc = w_pair_flat[r * n_pair_cols + cc] as f64;
                diff[r] = wy - wc;
            }
            if normalize_f64(&mut diff) > 1e-8 {
                for r in 0..h {
                    u_bar[r] += diff[r];
                }
            }
        }
    }
    let has_u_bar = normalize_f64(&mut u_bar) > 1e-8;

    // 3. Compute `D_concept(l)`, `eta_null(l)`, `A_readout(l)`, and `Null(U_nb^T)` basis per candidate layer!
    let stage_key_for_layer_entry = |l_idx: usize| -> String {
        if l_idx == 0 {
            "embed".to_string()
        } else {
            format!("layer_{}", l_idx - 1)
        }
    };

    let mut layer_metrics: BTreeMap<usize, (f64, f64, f64)> = BTreeMap::new();
    let mut layer_concept_basis: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    let mut layer_null_basis: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();

    for &l_idx in &cand_layers {
        let skey = stage_key_for_layer_entry(l_idx);
        let fallback_key = format!("layer_{l_idx}");
        let mut p_vecs: Vec<Vec<f64>> = Vec::new();
        let mut n_vecs: Vec<Vec<f64>> = Vec::new();
        for st in &pos_stages {
            if let Some(v) = st.get(&skey).or_else(|| st.get(&fallback_key))
                && v.len() == h
            {
                p_vecs.push(v.iter().map(|&x| x as f64).collect());
            }
        }
        for st in &nb_stages {
            if let Some(v) = st.get(&skey).or_else(|| st.get(&fallback_key))
                && v.len() == h
            {
                n_vecs.push(v.iter().map(|&x| x as f64).collect());
            }
        }
        if p_vecs.is_empty() || n_vecs.is_empty() {
            layer_metrics.insert(l_idx, (0.1, 0.5, 0.5));
            continue;
        }

        let mut mu_p = vec![0.0f64; h];
        let mut mu_n = vec![0.0f64; h];
        for v in &p_vecs {
            for r in 0..h {
                mu_p[r] += v[r] / (p_vecs.len() as f64);
            }
        }
        for v in &n_vecs {
            for r in 0..h {
                mu_n[r] += v[r] / (n_vecs.len() as f64);
            }
        }

        let mut nb_span_raw = Vec::with_capacity(1 + n_vecs.len());
        nb_span_raw.push(mu_n.clone());
        for v in &n_vecs {
            nb_span_raw.push(v.iter().zip(mu_n.iter()).map(|(&a, &b)| a - b).collect());
        }
        let u_nb = mgs_orthonormal_basis(&nb_span_raw, 4);

        let raw_delta: Vec<f64> = mu_p.iter().zip(mu_n.iter()).map(|(&a, &b)| a - b).collect();
        let raw_norm = dot_f64(&raw_delta, &raw_delta).sqrt();
        let c_perp = project_onto_nullspace(&raw_delta, &u_nb);
        let perp_norm = dot_f64(&c_perp, &c_perp).sqrt();

        let eta_null = (perp_norm / (raw_norm + 1e-9)).clamp(0.05, 1.0);

        let mut var_sum = 0.0f64;
        for v in &p_vecs {
            let d: f64 = v
                .iter()
                .zip(mu_p.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            var_sum += d / (p_vecs.len() as f64);
        }
        for v in &n_vecs {
            let d: f64 = v
                .iter()
                .zip(mu_n.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            var_sum += d / (n_vecs.len() as f64);
        }
        let d_concept = perp_norm / (var_sum.sqrt() + 1e-6);

        let mut cand_dirs = Vec::with_capacity(1 + p_vecs.len());
        cand_dirs.push(c_perp);
        for v in &p_vecs {
            let d: Vec<f64> = v.iter().zip(mu_n.iter()).map(|(&a, &b)| a - b).collect();
            cand_dirs.push(project_onto_nullspace(&d, &u_nb));
        }
        let c_basis = mgs_orthonormal_basis(&cand_dirs, 8);

        let a_readout = if has_u_bar && !c_basis.is_empty() {
            let mut sq = 0.0f64;
            for bvec in &c_basis {
                let c = dot_f64(bvec, &u_bar);
                sq += c * c;
            }
            (0.25 + 0.75 * sq.sqrt().clamp(0.0, 1.0)).clamp(0.25, 1.0)
        } else {
            0.50
        };

        layer_metrics.insert(l_idx, (d_concept, eta_null, a_readout));
        layer_concept_basis.insert(l_idx, c_basis);
        layer_null_basis.insert(l_idx, u_nb);
    }

    // 4. Score all candidate `(l, m)` projections using `J_LoRA-v2`!
    let mut scores: Vec<JLoraV2TargetScore> = Vec::with_capacity(all_targets.len());
    for (ti, t) in all_targets.iter().enumerate() {
        let Some((l_idx, m_kind)) = target_meta[ti] else {
            continue;
        };
        let (g_arch, w_depth) =
            compute_g_arch_and_depth_safe(&anatomy, l_idx, m_kind, t.in_features, t.out_features);
        let (d_c, eta_n, a_ro) = layer_metrics
            .get(&l_idx)
            .copied()
            .unwrap_or((0.1, 0.5, 0.5));
        let j_v2 = d_c * eta_n * g_arch * a_ro * w_depth;
        let params = (t.in_features + t.out_features) * t.rank;
        scores.push(JLoraV2TargetScore {
            target_idx: ti,
            prefix: t.prefix.clone(),
            layer_idx: l_idx,
            depth_ratio: ((l_idx + 1) as f64) / (anatomy.num_layers.max(1) as f64),
            module_kind: m_kind.to_string(),
            in_features: t.in_features,
            out_features: t.out_features,
            params,
            d_concept: d_c,
            eta_null: eta_n,
            g_arch,
            a_readout: a_ro,
            w_depth_safe: w_depth,
            j_lora_v2_score: j_v2,
        });
    }

    scores.sort_by(|a, b| {
        b.j_lora_v2_score
            .partial_cmp(&a.j_lora_v2_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let positive_cnt = scores.iter().filter(|s| s.j_lora_v2_score > 0.0).count();
    let k_eff = top_k_select
        .min(positive_cnt.max(1))
        .min(scores.len())
        .max(1);
    let mut selected_mask = vec![false; all_targets.len()];
    let mut selected_layers_set = BTreeSet::new();
    let mut sel_params = 0usize;
    let mut top_selected = Vec::with_capacity(k_eff);

    for row in scores.iter().take(k_eff) {
        selected_mask[row.target_idx] = true;
        selected_layers_set.insert(row.layer_idx);
        sel_params += row.params;
        top_selected.push(row.clone());
    }

    // 5. Initialize `A` in `Null(U_nb^T)` (`B = 0` exact identity at Step 0 -> `KL == 0.0`)!
    let mut theta_concept =
        init_zero_b_theta_for_active_targets(all_targets, total_theta_len, &selected_mask, seed);

    for (ti, t) in all_targets.iter().enumerate() {
        if !selected_mask[ti] {
            continue;
        }
        // Guarantee `B == 0.0` explicitly
        for k in 0..(t.rank * t.out_features) {
            theta_concept[t.b_offset + k] = 0.0;
        }
        let Some((l_idx, _)) = target_meta[ti] else {
            continue;
        };
        if t.in_features != h {
            continue;
        }
        let Some(c_basis) = layer_concept_basis.get(&l_idx) else {
            continue;
        };
        let u_nb_empty = Vec::new();
        let u_nb = layer_null_basis.get(&l_idx).unwrap_or(&u_nb_empty);

        let n_seed = c_basis.len().min(t.rank);
        let mut placed_cols: Vec<Vec<f64>> = Vec::with_capacity(t.rank);
        for col in 0..n_seed {
            let dir = &c_basis[col];
            for row in 0..t.in_features {
                theta_concept[t.a_offset + row * t.rank + col] = dir[row] as f32;
            }
            placed_cols.push(dir.clone());
        }
        for col in n_seed..t.rank {
            let mut v: Vec<f64> = (0..t.in_features)
                .map(|row| theta_concept[t.a_offset + row * t.rank + col] as f64)
                .collect();
            v = project_onto_nullspace(&v, u_nb);
            for prev in &placed_cols {
                let p = dot_f64(&v, prev);
                for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                    *vi -= p * pi;
                }
            }
            if normalize_f64(&mut v) > 1e-7 {
                for row in 0..t.in_features {
                    theta_concept[t.a_offset + row * t.rank + col] = v[row] as f32;
                }
                placed_cols.push(v);
            }
        }
    }

    let step0_b_zero = all_targets.iter().enumerate().all(|(ti, t)| {
        !selected_mask[ti]
            || theta_concept[t.b_offset..t.b_offset + t.rank * t.out_features]
                .iter()
                .all(|&x| x == 0.0)
    });

    mlxcel_core::memory::clear_cache();
    let report = JLoraV2DiscoveryReport {
        scan_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        vjp_calls_used: 0,
        forward_probes_used: n_pos + n_nb,
        arch_family: format!("{:?}", anatomy.family),
        num_candidate_projections: scores.len(),
        selected_top_k: k_eff,
        selected_layers: selected_layers_set.into_iter().collect(),
        selected_trainable_params: sel_params,
        selected_bf16_bytes: sel_params * 2,
        step0_b_is_exact_zero: step0_b_zero,
        top_selected_targets: top_selected,
    };

    Ok((selected_mask, theta_concept, report))
}

// =============================================================================
// C. `M1` — `0-VJP` Closed-Form FP64 Cholesky Ridge Prefrontal LoRA Solver
// =============================================================================

/// Exact pure-Rust FP64 Cholesky solver (`L L^T X = R`) for an `r x r` symmetric
/// positive-definite matrix `g_spd` (`row-major [r * r]`) and right-hand side `rhs`
/// (`row-major [r * cols]`), returning `X` (`row-major [r * cols]`).
pub fn solve_spd_cholesky_f64(g_spd: &[f64], rhs: &[f64], r: usize, cols: usize) -> Result<Vec<f64>> {
    if g_spd.len() != r * r || rhs.len() != r * cols {
        bail!("solve_spd_cholesky_f64 dimension mismatch");
    }
    let mut l_mat = vec![0.0f64; r * r];
    for i in 0..r {
        for j in 0..=i {
            let mut sum = g_spd[i * r + j];
            for k in 0..j {
                sum -= l_mat[i * r + k] * l_mat[j * r + k];
            }
            if i == j {
                let diag = if sum > 1e-12 { sum } else { 1e-12 };
                l_mat[i * r + i] = diag.sqrt();
            } else {
                l_mat[i * r + j] = sum / l_mat[j * r + j];
            }
        }
    }

    // Forward substitution: `L Y = R`
    let mut y_mat = vec![0.0f64; r * cols];
    for i in 0..r {
        let diag = l_mat[i * r + i];
        for c in 0..cols {
            let mut sum = rhs[i * cols + c];
            for k in 0..i {
                sum -= l_mat[i * r + k] * y_mat[k * cols + c];
            }
            y_mat[i * cols + c] = sum / diag;
        }
    }

    // Backward substitution: `L^T X = Y`
    let mut x_mat = vec![0.0f64; r * cols];
    for i_rev in 0..r {
        let i = r - 1 - i_rev;
        let diag = l_mat[i * r + i];
        for c in 0..cols {
            let mut sum = y_mat[i * cols + c];
            for k in (i + 1)..r {
                sum -= l_mat[k * r + i] * x_mat[k * cols + c];
            }
            x_mat[i * cols + c] = sum / diag;
        }
    }
    Ok(x_mat)
}

/// Core pure-FP64 `0-VJP` Ridge / Gauss-Newton solver given basis activations
/// `z_pos: [n_pos, r]`, `z_nb: [n_nb, r]`, target residual shifts `delta_h_star: [n_pos, d_out]`,
/// optional neighbor confounder orthonormal basis `u_nb` in `R^{d_out}`, LoRA scale `s = alpha / r`,
/// neighbor penalty `mu`, and Tikhonov regularization `lambda`.
#[allow(clippy::too_many_arguments)]
pub fn solve_ridge_lora_b_closed_form_f64(
    z_pos: &[f64],
    n_pos: usize,
    z_nb: &[f64],
    n_nb: usize,
    delta_h_star: &[f64],
    rank: usize,
    d_out: usize,
    lora_scale: f64,
    mu_neighbor: f64,
    lambda_ridge: f64,
    u_nb_out: &[Vec<f64>],
) -> Result<(Vec<f32>, f64)> {
    let t_chol = Instant::now();
    if n_pos == 0 || rank == 0 || d_out == 0 {
        bail!("solve_ridge_lora_b_closed_form_f64 got empty dimensions");
    }
    let s2_pos = (lora_scale * lora_scale) / (n_pos as f64);
    let s2_nb = if n_nb > 0 {
        mu_neighbor * (lora_scale * lora_scale) / (n_nb as f64)
    } else {
        0.0
    };
    let s_rhs = lora_scale / (n_pos as f64);

    let mut g_spd = vec![0.0f64; rank * rank];
    for p in 0..n_pos {
        let row = &z_pos[p * rank..(p + 1) * rank];
        for i in 0..rank {
            for j in i..rank {
                g_spd[i * rank + j] += s2_pos * row[i] * row[j];
            }
        }
    }
    for q in 0..n_nb {
        let row = &z_nb[q * rank..(q + 1) * rank];
        for i in 0..rank {
            for j in i..rank {
                g_spd[i * rank + j] += s2_nb * row[i] * row[j];
            }
        }
    }
    for i in 0..rank {
        g_spd[i * rank + i] += lambda_ridge.max(1e-8);
        for j in 0..i {
            g_spd[i * rank + j] = g_spd[j * rank + i];
        }
    }

    let mut rhs = vec![0.0f64; rank * d_out];
    for p in 0..n_pos {
        let z_row = &z_pos[p * rank..(p + 1) * rank];
        let dh_row = &delta_h_star[p * d_out..(p + 1) * d_out];
        for k in 0..rank {
            let zk = s_rhs * z_row[k];
            let r_slice = &mut rhs[k * d_out..(k + 1) * d_out];
            for c in 0..d_out {
                r_slice[c] += zk * dh_row[c];
            }
        }
    }

    let mut b_f64 = solve_spd_cholesky_f64(&g_spd, &rhs, rank, d_out)?;

    // Deproject every row of `B` onto `Null(U_nb^T)` when `u_nb_out` lives in `R^{d_out}`!
    if !u_nb_out.is_empty() && u_nb_out[0].len() == d_out {
        for k in 0..rank {
            let row = &b_f64[k * d_out..(k + 1) * d_out];
            let proj = project_onto_nullspace(row, u_nb_out);
            b_f64[k * d_out..(k + 1) * d_out].copy_from_slice(&proj);
        }
    }

    let solve_ms = t_chol.elapsed().as_secs_f64() * 1000.0;
    let b_f32: Vec<f32> = b_f64
        .into_iter()
        .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
        .collect();
    Ok((b_f32, solve_ms))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroVjpRidgeMetrics {
    pub solved_target_prefix: String,
    pub solved_layer_idx: usize,
    pub rank: usize,
    pub vjp_calls_used: usize,
    pub cholesky_solve_ms: f64,
    pub total_elapsed_ms: f64,
    pub calibration_fork_tokens: usize,
    pub calibration_neighbor_tokens: usize,
    pub base_cal_loss: f32,
    pub solved_cal_loss: f32,
    pub selected_damping_eta: f32,
    pub frobenius_norm_post_clamp: f32,
}

/// Runs **`M1` — `0-VJP` Closed-Form FP64 Ridge / Gauss-Newton Prefrontal LoRA Solver** on the
/// peak upper-middle prefrontal residual-output hub (`down_proj` / `o_proj` with `d_out == H`),
/// returning `(active_mask_m1, theta_m1, theta_m1_arr, metrics)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_zero_vjp_closed_form_ridge_lora(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    total_theta_len: usize,
    preferred_hub_layers: &[usize],
    rank: usize,
    lora_alpha: f32,
    pos_trajs: &[EncodedTrajectory],
    neighbor_trajs: &[EncodedTrajectory],
    mu_neighbor: f64,
    lambda_ridge: f64,
    tau_frobenius: f32,
    seed: u64,
) -> Result<(Vec<bool>, Vec<f32>, UniquePtr<MlxArray>, ZeroVjpRidgeMetrics)> {
    let t0 = Instant::now();
    scale_handle.set(0.0);
    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;
    let lora_scale = lora_alpha / (rank.max(1) as f32);

    // Pick peak upper-middle prefrontal hub target with `out_features == H` (`mlp.down_proj` preferred, else `attn.o_proj`)
    let mut best_ti: Option<(usize, usize, i32)> = None;
    for (ti, t) in all_targets.iter().enumerate() {
        if t.out_features != h {
            continue;
        }
        let Some((l_idx, m_kind)) = parse_layer_and_module_kind(&t.prefix) else {
            continue;
        };
        if l_idx + 1 >= anatomy.num_layers {
            continue;
        }
        let in_pref = preferred_hub_layers.contains(&l_idx);
        let is_glob = anatomy
            .layers
            .get(l_idx)
            .map(|s| s.is_global_full_attn)
            .unwrap_or(true);
        if !is_glob && !preferred_hub_layers.is_empty() {
            continue;
        }
        let prio = (if in_pref { 100 } else { 0 })
            + (if is_glob { 40 } else { 0 })
            + (if m_kind == "mlp.down_proj" {
                20
            } else if m_kind == "attn.o_proj" {
                15
            } else {
                5
            })
            + (l_idx as i32);
        if best_ti.is_none_or(|(_, _, prev_p)| prio > prev_p) {
            best_ti = Some((ti, l_idx, prio));
        }
    }
    let (hub_ti, hub_layer, _) = best_ti.ok_or_else(|| {
        anyhow::anyhow!("No residual-output (`out_features == H`) LoRA target found for M1 solver")
    })?;
    let hub_target = &all_targets[hub_ti];

    let mut active_mask = vec![false; all_targets.len()];
    active_mask[hub_ti] = true;
    let mut theta = init_zero_b_theta_for_active_targets(all_targets, total_theta_len, &active_mask, seed);

    // Orthonormalize columns of `A` (`[d_in, r]`) to unit norm so `Z = X A` is well-conditioned
    let d_in = hub_target.in_features;
    let mut raw_cols = Vec::with_capacity(rank);
    for col in 0..rank {
        raw_cols.push(
            (0..d_in)
                .map(|row| theta[hub_target.a_offset + row * rank + col] as f64)
                .collect::<Vec<f64>>(),
        );
    }
    let ortho_cols = mgs_orthonormal_basis(&raw_cols, rank);
    for (col, dir) in ortho_cols.iter().enumerate() {
        for row in 0..d_in {
            theta[hub_target.a_offset + row * rank + col] = dir[row] as f32;
        }
    }

    // 1. Single frozen forward pass (`scale = 0.0`) on calibration slice (`<= 20` pos + `<= 8` nb)
    let n_pos_ex = pos_trajs.len().clamp(1, 20);
    let n_nb_ex = neighbor_trajs.len().clamp(1, 8);
    let mut cal_trajs: Vec<EncodedTrajectory> = Vec::with_capacity(n_pos_ex + n_nb_ex);
    for ex in pos_trajs.iter().take(n_pos_ex) {
        // Keep first 3 sharpest decision positions per calibration example for ultra-fast basis scan
        let kept_pos: Vec<usize> = ex.sup_input_positions.iter().copied().take(3).collect();
        cal_trajs.push(EncodedTrajectory {
            kind: ex.kind,
            token_ids: ex.token_ids.clone(),
            sup_input_positions: kept_pos,
        });
    }
    for ex in neighbor_trajs.iter().take(n_nb_ex) {
        let kept_pos: Vec<usize> = ex.sup_input_positions.iter().copied().take(3).collect();
        cal_trajs.push(EncodedTrajectory {
            kind: ex.kind,
            token_ids: ex.token_ids.clone(),
            sup_input_positions: kept_pos,
        });
    }

    let mut wb_items = build_wb_cached_dataset(
        model,
        &cal_trajs,
        hub_layer,
        true,
        true,
        false,
        0.0,
    )?;
    let sv = wb_items
        .subvocab
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Subvocab required for M1 closed-form ridge solver"))?;
    let v_sub = sv.subvocab_ids.len();
    let w_sub_flat = mlxcel_core::utils::array_to_vec_f32(&sv.w_sub_t);

    // Evaluate base (`B = 0`) subvocab logits `[N_i, V_sub]` & base calibration loss (`0` VJP!)
    let mut base_logits_per_ex: Vec<Vec<f32>> = Vec::with_capacity(wb_items.examples.len());
    let mut base_loss_sum = 0.0f64;
    for it in &wb_items.examples {
        let lg = forward_suffix_subvocab_logits_2d(model, &it.base, &sv.w_sub_t);
        let loss_arr = compute_hybrid_subvocab_ce_loss(&lg, it, true);
        mlxcel_core::eval(&lg);
        mlxcel_core::eval(&loss_arr);
        base_loss_sum += mlxcel_core::item_f32(&loss_arr) as f64;
        base_logits_per_ex.push(mlxcel_core::utils::array_to_vec_f32(&lg));
    }
    let base_cal_loss = (base_loss_sum / (wb_items.examples.len() as f64)) as f32;

    // Build neighbor confounder readout basis `U_nb` from neighbor examples' top predicted directions
    let mut nb_dirs_raw: Vec<Vec<f64>> = Vec::new();
    for ei in n_pos_ex..wb_items.examples.len() {
        let lg_flat = &base_logits_per_ex[ei];
        let n_s = wb_items.examples[ei].base.n_sup as usize;
        for si in 0..n_s {
            let row = &lg_flat[si * v_sub..(si + 1) * v_sub];
            let mut top_c = 0usize;
            let mut top_v = f32::NEG_INFINITY;
            for (ci, &val) in row.iter().enumerate() {
                if val > top_v {
                    top_v = val;
                    top_c = ci;
                }
            }
            let mut d = vec![0.0f64; h];
            for r in 0..h {
                d[r] = w_sub_flat[r * v_sub + top_c] as f64;
            }
            nb_dirs_raw.push(d);
        }
    }
    let u_nb_out = mgs_orthonormal_basis(&nb_dirs_raw, 4);

    // Construct target post-norm shifts `Delta H*` (`[N_pos_tok, H]`) at positive decision tokens
    let mut delta_h_rows: Vec<Vec<f64>> = Vec::new();
    let mut u_probe = vec![0.0f64; h];
    let mut pos_tok_coords: Vec<(usize, usize)> = Vec::new();
    let mut nb_tok_coords: Vec<(usize, usize)> = Vec::new();

    for ei in 0..n_pos_ex {
        let it = &wb_items.examples[ei];
        let tgt_sub_vec = it.tgt_sub_cols_host.as_slice();
        let lg_flat = &base_logits_per_ex[ei];
        let n_s = it.base.n_sup as usize;
        for si in 0..n_s {
            let y_col = tgt_sub_vec[si] as usize;
            let row = &lg_flat[si * v_sub..(si + 1) * v_sub];
            let y_logit = row[y_col];
            let mut c_col = 0usize;
            let mut c_logit = f32::NEG_INFINITY;
            for (ci, &val) in row.iter().enumerate() {
                if ci != y_col && val > c_logit {
                    c_logit = val;
                    c_col = ci;
                }
            }
            let margin = (y_logit - c_logit) as f64;
            let raw_u: Vec<f64> = (0..h)
                .map(|r| (w_sub_flat[r * v_sub + y_col] - w_sub_flat[r * v_sub + c_col]) as f64)
                .collect();
            let u_perp = project_onto_nullspace(&raw_u, &u_nb_out);
            let u_norm_sq = dot_f64(&u_perp, &u_perp);
            let deficit = (2.0 - margin).clamp(0.0, 3.0);
            let gain = if u_norm_sq > 1e-8 {
                deficit / (u_norm_sq + 1e-2)
            } else {
                0.0
            };
            let dh: Vec<f64> = u_perp.iter().map(|&x| gain * x).collect();
            for r in 0..h {
                u_probe[r] += dh[r];
            }
            delta_h_rows.push(dh);
            pos_tok_coords.push((ei, si));
        }
    }
    for ei in n_pos_ex..wb_items.examples.len() {
        let n_s = wb_items.examples[ei].base.n_sup as usize;
        for si in 0..n_s {
            nb_tok_coords.push((ei, si));
        }
    }

    if normalize_f64(&mut u_probe) <= 1e-9 {
        u_probe[0] = 1.0;
    }

    // Readout probe vector `q = W_sub^T u_probe` in `R^{V_sub}`
    let mut q_sub = vec![0.0f64; v_sub];
    for r in 0..h {
        let ur = u_probe[r];
        let w_row = &w_sub_flat[r * v_sub..(r + 1) * v_sub];
        for c in 0..v_sub {
            q_sub[c] += ur * (w_row[c] as f64);
        }
    }
    let q_norm_sq = dot_f64(&q_sub, &q_sub).max(1e-6);

    // Measure `Z_+` (`[N_pos_tok, r]`) & `Z_nb` (`[N_nb_tok, r]`) via `r` forward-only inference suffix calls (`0` VJP!)
    let eps_probe = 0.05f64;
    let denom = (lora_scale as f64) * eps_probe * q_norm_sq;
    let n_pos_tok = pos_tok_coords.len();
    let n_nb_tok = nb_tok_coords.len();
    let mut z_pos = vec![0.0f64; n_pos_tok * rank];
    let mut z_nb = vec![0.0f64; n_nb_tok * rank];

    scale_handle.set(1.0);
    for k in 0..rank {
        for r_out in 0..(rank * h) {
            theta[hub_target.b_offset + r_out] = 0.0;
        }
        for c in 0..h {
            theta[hub_target.b_offset + k * h + c] = (eps_probe * u_probe[c]) as f32;
        }
        let probe_arr = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
        mlxcel_core::eval(&probe_arr);
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&probe_arr) };

        let mut pert_logits: Vec<Vec<f32>> = Vec::with_capacity(wb_items.examples.len());
        for it in &wb_items.examples {
            let lg = forward_suffix_subvocab_logits_2d(model, &it.base, &sv.w_sub_t);
            mlxcel_core::eval(&lg);
            pert_logits.push(mlxcel_core::utils::array_to_vec_f32(&lg));
        }
        drop(_ig);

        for (pi, &(ei, si)) in pos_tok_coords.iter().enumerate() {
            let b_row = &base_logits_per_ex[ei][si * v_sub..(si + 1) * v_sub];
            let p_row = &pert_logits[ei][si * v_sub..(si + 1) * v_sub];
            let mut dot_q = 0.0f64;
            for c in 0..v_sub {
                dot_q += ((p_row[c] - b_row[c]) as f64) * q_sub[c];
            }
            z_pos[pi * rank + k] = dot_q / denom;
        }
        for (ni, &(ei, si)) in nb_tok_coords.iter().enumerate() {
            let b_row = &base_logits_per_ex[ei][si * v_sub..(si + 1) * v_sub];
            let p_row = &pert_logits[ei][si * v_sub..(si + 1) * v_sub];
            let mut dot_q = 0.0f64;
            for c in 0..v_sub {
                dot_q += ((p_row[c] - b_row[c]) as f64) * q_sub[c];
            }
            z_nb[ni * rank + k] = dot_q / denom;
        }
    }

    let mut delta_h_flat = Vec::with_capacity(n_pos_tok * h);
    for row in &delta_h_rows {
        delta_h_flat.extend_from_slice(row);
    }

    let (b_solved, chol_ms) = solve_ridge_lora_b_closed_form_f64(
        &z_pos,
        n_pos_tok,
        &z_nb,
        n_nb_tok,
        &delta_h_flat,
        rank,
        h,
        lora_scale as f64,
        mu_neighbor,
        lambda_ridge,
        &u_nb_out,
    )?;

    // Copy `b_solved` & apply Gram-trace Frobenius trust-region cap (`tau_frobenius`)
    let mut a_base = theta[hub_target.a_offset..hub_target.a_offset + d_in * rank].to_vec();
    let mut b_capped = b_solved;
    let (_, post_frob, _) = clamp_lora_frobenius_gram_trace(
        &mut a_base,
        &mut b_capped,
        d_in,
        rank,
        h,
        lora_scale,
        tau_frobenius,
    );

    // Monotonic forward damping line search (`0` VJP!) guaranteeing `solved_cal_loss <= base_cal_loss`!
    let mut best_eta = 0.0f32;
    let mut best_cal_loss = base_cal_loss;
    for &eta in &[1.0f32, 0.5, 0.25, 0.1, 0.04, 0.015] {
        theta[hub_target.a_offset..hub_target.a_offset + d_in * rank].copy_from_slice(&a_base);
        for (i, &bv) in b_capped.iter().enumerate() {
            theta[hub_target.b_offset + i] = eta * bv;
        }
        let cand_arr = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
        mlxcel_core::eval(&cand_arr);
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&cand_arr) };
        let mut l_sum = 0.0f64;
        let mut all_fin = true;
        for it in &wb_items.examples {
            let lg = forward_suffix_subvocab_logits_2d(model, &it.base, &sv.w_sub_t);
            let la = compute_hybrid_subvocab_ce_loss(&lg, it, true);
            mlxcel_core::eval(&la);
            let v = mlxcel_core::item_f32(&la);
            if !v.is_finite() {
                all_fin = false;
                break;
            }
            l_sum += v as f64;
        }
        drop(_ig);
        if all_fin {
            let cand_loss = (l_sum / (wb_items.examples.len() as f64)) as f32;
            if cand_loss <= best_cal_loss {
                best_cal_loss = cand_loss;
                best_eta = eta;
            }
        }
    }

    theta[hub_target.a_offset..hub_target.a_offset + d_in * rank].copy_from_slice(&a_base);
    for (i, &bv) in b_capped.iter().enumerate() {
        theta[hub_target.b_offset + i] = best_eta * bv;
    }
    scale_handle.set(0.0);

    let final_arr = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
    mlxcel_core::eval(&final_arr);
    wb_items.examples.clear();
    mlxcel_core::memory::clear_cache();

    let metrics = ZeroVjpRidgeMetrics {
        solved_target_prefix: hub_target.prefix.clone(),
        solved_layer_idx: hub_layer,
        rank,
        vjp_calls_used: 0,
        cholesky_solve_ms: chol_ms,
        total_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        calibration_fork_tokens: n_pos_tok,
        calibration_neighbor_tokens: n_nb_tok,
        base_cal_loss,
        solved_cal_loss: best_cal_loss,
        selected_damping_eta: best_eta,
        frobenius_norm_post_clamp: post_frob * best_eta,
    };

    Ok((active_mask, theta, final_arr, metrics))
}

// =============================================================================
// D. `M2 + M3`: Exact-`log Z_rest` Active-SubVocab + 3-Channel Fork-Token Sparse
//    Cached-Trunk Heavy Multi-Epoch VJP Trainer
// =============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ForkTokenScoreInput {
    pub sup_pos: usize,
    pub target_tok: i32,
    pub p_target: f32,
    pub p_top1: f32,
    pub p_top2: f32,
    pub arg_top1: i32,
    pub is_structural_digit_or_json: bool,
}

/// Computes the `M3` 3-Channel Fork-Token Score:
/// `score(t) = -ln(max(p_target, 1e-12)) + 2.0 * (4.0 * p_top1 * p_top2) + 1.5 * I[arg_top1 != target]`
#[inline]
pub fn compute_fork_token_3channel_score(inp: &ForkTokenScoreInput) -> f32 {
    let p_t = inp.p_target.clamp(1e-12, 1.0);
    let nll = -p_t.ln();
    let fork = 4.0 * inp.p_top1 * inp.p_top2;
    let err_ind = if inp.arg_top1 != inp.target_tok {
        1.5
    } else {
        0.0
    };
    let struct_bonus = if inp.is_structural_digit_or_json && p_t < 0.985 {
        0.20
    } else {
        0.0
    };
    nll + 2.0 * fork + err_ind + struct_bonus
}

/// Selects high-value supervised positions (`score(t) >= tau_fork` and drops already-mastered
/// connector tokens where `p_target > 0.94` and low fork), always retaining at least
/// `min_keep_per_example.min(inputs.len())` positions sorted in ascending sequence order!
pub fn select_fork_sparse_supervised_indices(
    inputs: &[ForkTokenScoreInput],
    tau_fork: f32,
    min_keep_per_example: usize,
) -> Vec<usize> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let min_keep = min_keep_per_example.max(1).min(inputs.len());
    let mut scored: Vec<(usize, f32, bool)> = inputs
        .iter()
        .enumerate()
        .map(|(idx, inp)| {
            let sc = compute_fork_token_3channel_score(inp);
            let trivial_mastered = inp.p_target > 0.94
                && inp.arg_top1 == inp.target_tok
                && (4.0 * inp.p_top1 * inp.p_top2) < 0.08
                && !inp.is_structural_digit_or_json;
            let keep = !trivial_mastered && sc >= tau_fork;
            (idx, sc, keep)
        })
        .collect();

    let mut chosen: BTreeSet<usize> = scored
        .iter()
        .filter(|&&(_, _, keep)| keep)
        .map(|&(idx, _, _)| idx)
        .collect();

    // Always retain the final turn-end token if uncertain or to preserve clean stopping
    let last_idx = inputs.len() - 1;
    if inputs[last_idx].p_target < 0.97 {
        chosen.insert(last_idx);
    }

    if chosen.len() < min_keep {
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for &(idx, _, _) in &scored {
            chosen.insert(idx);
            if chosen.len() >= min_keep {
                break;
            }
        }
    }
    chosen.into_iter().collect()
}

/// Computes exact frozen background log-partition `log_z_rest[i] = ln(sum_{v not in V_sub} exp(z_base[i, v]))`
/// in numerically stable FP64 for each row `i in 0..n_rows` of `z_base_flat: [n_rows, v_full]`.
pub fn precompute_exact_log_z_rest_rows(
    z_base_flat: &[f32],
    n_rows: usize,
    v_full: usize,
    subvocab_sorted_ids: &[i32],
) -> Vec<f32> {
    let mut is_in_sub = vec![false; v_full];
    for &sid in subvocab_sorted_ids {
        if sid >= 0 && (sid as usize) < v_full {
            is_in_sub[sid as usize] = true;
        }
    }
    let has_rest = is_in_sub.iter().any(|&b| !b);
    if !has_rest {
        return vec![-80.0f32; n_rows];
    }

    let mut out = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let row = &z_base_flat[r * v_full..(r + 1) * v_full];
        let mut m_rest = f64::NEG_INFINITY;
        for (v, &in_s) in is_in_sub.iter().enumerate() {
            if !in_s {
                let val = row[v] as f64;
                if val > m_rest {
                    m_rest = val;
                }
            }
        }
        if !m_rest.is_finite() {
            out.push(-80.0);
            continue;
        }
        let mut sum_exp = 0.0f64;
        for (v, &in_s) in is_in_sub.iter().enumerate() {
            if !in_s {
                sum_exp += ((row[v] as f64) - m_rest).exp();
            }
        }
        let lzr = m_rest + sum_exp.max(1e-30).ln();
        out.push(lzr as f32);
    }
    out
}

/// Pure-MLX differentiable hybrid sub-vocabulary cross-entropy loss:
/// - When `use_exact_z_rest == true`: `logsumexp(concat(z_sub, log_z_rest)) - z_sub[target_sub]`,
///   matching exact full-vocabulary cross-entropy to `< 1e-5` at `theta = 0`!
/// - When `use_exact_z_rest == false`: naive truncated `logsumexp(z_sub) - z_sub[target_sub]`.
pub fn hybrid_subvocab_cross_entropy_from_arrays(
    z_sub_2d: &MlxArray,
    tgt_sub_col_2d: &MlxArray,
    log_z_rest_2d: Option<&MlxArray>,
    n_sup: i32,
) -> UniquePtr<MlxArray> {
    let z_f32 = mlxcel_core::astype(z_sub_2d, dtype::FLOAT32);
    let denom_logits = match log_z_rest_2d {
        Some(lzr) => mlxcel_core::concatenate(&z_f32, lzr, 1),
        None => mlxcel_core::copy(&z_f32),
    };
    let max_l = mlxcel_core::max_axis(&denom_logits, -1, true);
    let shifted = mlxcel_core::subtract(&denom_logits, &max_l);
    let lse = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
    );
    let tgt_l = mlxcel_core::take_along_axis(&z_f32, tgt_sub_col_2d, -1);
    let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_sup]);
    mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
}

pub(crate) struct WbCachedExample {
    pub(crate) base: CachedUniversalExample,
    pub(crate) token_ids_arr: UniquePtr<MlxArray>,
    pub(crate) log_z_rest_arr: Option<UniquePtr<MlxArray>>,
    pub(crate) tgt_sub_cols_host: Vec<i32>,
}

pub(crate) struct WbCachedDataset {
    pub(crate) examples: Vec<WbCachedExample>,
    pub(crate) subvocab: Option<ActiveSubVocabCache>,
    pub(crate) vocab_full: usize,
    pub(crate) total_sup_raw: usize,
    pub(crate) kept_sup_tokens: usize,
}

fn forward_suffix_full_logits_2d(
    model: &LoadedModel,
    item: &CachedUniversalExample,
) -> UniquePtr<MlxArray> {
    match (model, &item.snapshot) {
        (LoadedModel::Qwen3(q3), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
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
        (LoadedModel::Kanana2O(k2), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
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
        (LoadedModel::MuseGlimmer(mg), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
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
        (LoadedModel::MuseGlimmerVLM(vlm), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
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
        (_, UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix })
            if extract_qwen35_text_model(model).is_some() =>
        {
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
        _ => panic!("Unsupported model/snapshot pair in forward_suffix_full_logits_2d"),
    }
}

pub(crate) fn forward_suffix_subvocab_logits_2d(
    model: &LoadedModel,
    item: &CachedUniversalExample,
    w_sub_t: &MlxArray,
) -> UniquePtr<MlxArray> {
    let v_sub = mlxcel_core::array_shape(w_sub_t)[1];
    match (model, &item.snapshot) {
        (LoadedModel::Qwen3(q3), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
            let normed = q3.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
            mlxcel_core::matmul(&g, w_sub_t)
        }
        (LoadedModel::Kanana2O(k2), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
            let inner = k2.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
            mlxcel_core::matmul(&g, w_sub_t)
        }
        (LoadedModel::MuseGlimmer(mg), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
            let inner = mg.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
            inner.subvocab_logits_from_normed(&g, w_sub_t, None)
        }
        (LoadedModel::MuseGlimmerVLM(vlm), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
            let inner = vlm.text.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
            inner.subvocab_logits_from_normed(&g, w_sub_t, None)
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
            let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
            mlxcel_core::matmul(&g, w_sub_t)
        }
        (_, UniversalPrefixSnapshot::Gemma4Trunk(trunk)) => {
            let (tm, softcap) = extract_gemma4_text_model(model).expect("gemma4");
            let pre = tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
            let s = mlxcel_core::array_shape(&pre);
            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
            let g_pre = mlxcel_core::take(&flat, &item.sup_pos_arr, 0);
            let lg = mlxcel_core::astype(
                &tm.differentiable_norm_and_subvocab_head(&g_pre, w_sub_t, softcap),
                dtype::FLOAT32,
            );
            mlxcel_core::reshape(&lg, &[item.n_sup, v_sub])
        }
        (_, UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix })
            if extract_qwen35_text_model(model).is_some() =>
        {
            let tm = extract_qwen35_text_model(model).unwrap();
            let normed = tm.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
            mlxcel_core::matmul(&g, w_sub_t)
        }
        _ => panic!("Unsupported model/snapshot pair in forward_suffix_subvocab_logits_2d"),
    }
}

fn forward_full_depth_uncached_loss(
    model: &LoadedModel,
    ex: &WbCachedExample,
) -> UniquePtr<MlxArray> {
    let n_sup = ex.base.n_sup;
    let logits_2d = if let Ok((tm, softcap)) = extract_gemma4_text_model(model) {
        let mut caches = tm.make_caches();
        let pre = tm.forward_pre_norm_for_autograd(&ex.token_ids_arr, &mut caches);
        let s = mlxcel_core::array_shape(&pre);
        let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
        let g = mlxcel_core::take(&flat, &ex.base.sup_pos_arr, 0);
        let lg = mlxcel_core::astype(&tm.differentiable_norm_and_lm_head(&g, softcap), dtype::FLOAT32);
        let v = mlxcel_core::array_shape(&lg)[1];
        mlxcel_core::reshape(&lg, &[n_sup, v])
    } else {
        match model {
            LoadedModel::Qwen3(q3) => {
                let h0 = q3.forward_prefix_frozen(&ex.token_ids_arr, 0);
                let normed = q3.forward_suffix_normed(&h0, 0);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::reshape(
                    &mlxcel_core::take(&flat, &ex.base.sup_pos_arr, 0),
                    &[1, n_sup, s[2]],
                );
                let lg = mlxcel_core::astype(&q3.logits_from_normed(&g), dtype::FLOAT32);
                let v = mlxcel_core::array_shape(&lg)[2];
                mlxcel_core::reshape(&lg, &[n_sup, v])
            }
            LoadedModel::Kanana2O(k2) => {
                let inner = k2.inner_text_model();
                let h0 = inner.forward_prefix_frozen(&ex.token_ids_arr, 0);
                let normed = inner.forward_suffix_normed(&h0, 0);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::reshape(
                    &mlxcel_core::take(&flat, &ex.base.sup_pos_arr, 0),
                    &[1, n_sup, s[2]],
                );
                let lg = mlxcel_core::astype(&inner.logits_from_normed(&g), dtype::FLOAT32);
                let v = mlxcel_core::array_shape(&lg)[2];
                mlxcel_core::reshape(&lg, &[n_sup, v])
            }
            LoadedModel::MuseGlimmer(mg) => {
                let inner = mg.inner_text_model();
                let h0 = inner.forward_prefix_frozen(&ex.token_ids_arr, 0);
                let normed = inner.forward_suffix_normed(&h0, 0);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::reshape(
                    &mlxcel_core::take(&flat, &ex.base.sup_pos_arr, 0),
                    &[1, n_sup, s[2]],
                );
                let lg = mlxcel_core::astype(&inner.logits_from_normed(&g), dtype::FLOAT32);
                let v = mlxcel_core::array_shape(&lg)[2];
                mlxcel_core::reshape(&lg, &[n_sup, v])
            }
            LoadedModel::MuseGlimmerVLM(vlm) => {
                let inner = vlm.text.inner_text_model();
                let h0 = inner.forward_prefix_frozen(&ex.token_ids_arr, 0);
                let normed = inner.forward_suffix_normed(&h0, 0);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::reshape(
                    &mlxcel_core::take(&flat, &ex.base.sup_pos_arr, 0),
                    &[1, n_sup, s[2]],
                );
                let lg = mlxcel_core::astype(&inner.logits_from_normed(&g), dtype::FLOAT32);
                let v = mlxcel_core::array_shape(&lg)[2];
                mlxcel_core::reshape(&lg, &[n_sup, v])
            }
            LoadedModel::Qwen4ExpVLM(vlm) => {
                let hidden = vlm.text_model.forward_hidden_for_training(&ex.token_ids_arr);
                let s = mlxcel_core::array_shape(&hidden);
                let flat = mlxcel_core::reshape(&hidden, &[s[1], s[2]]);
                let g = mlxcel_core::reshape(
                    &mlxcel_core::take(&flat, &ex.base.sup_pos_arr, 0),
                    &[1, n_sup, s[2]],
                );
                let lg = mlxcel_core::astype(&vlm.text_model.logits(&g), dtype::FLOAT32);
                let v = mlxcel_core::array_shape(&lg)[2];
                mlxcel_core::reshape(&lg, &[n_sup, v])
            }
            _ if extract_qwen35_text_model(model).is_some() => {
                let tm = extract_qwen35_text_model(model).unwrap();
                let h0 = tm.forward_prefix_frozen(&ex.token_ids_arr, 0);
                let normed = tm.forward_suffix_normed(&h0, 0);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::reshape(
                    &mlxcel_core::take(&flat, &ex.base.sup_pos_arr, 0),
                    &[1, n_sup, s[2]],
                );
                let lg = mlxcel_core::astype(&tm.logits_from_normed(&g), dtype::FLOAT32);
                let v = mlxcel_core::array_shape(&lg)[2];
                mlxcel_core::reshape(&lg, &[n_sup, v])
            }
            _ => panic!("Unsupported LoadedModel in forward_full_depth_uncached_loss"),
        }
    };

    let max_l = mlxcel_core::max_axis(&logits_2d, -1, true);
    let shifted = mlxcel_core::subtract(&logits_2d, &max_l);
    let lse = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
    );
    let tgt_l = mlxcel_core::take_along_axis(&logits_2d, &ex.base.tgt_col_arr, -1);
    let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_sup]);
    mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
}

pub(crate) fn compute_hybrid_subvocab_ce_loss(
    z_sub_2d: &MlxArray,
    ex: &WbCachedExample,
    use_exact_z_rest: bool,
) -> UniquePtr<MlxArray> {
    let tgt_sub = ex
        .base
        .tgt_sub_col_arr
        .as_ref()
        .expect("tgt_sub_col_arr present");
    let lzr_opt = if use_exact_z_rest {
        ex.log_z_rest_arr.as_deref()
    } else {
        None
    };
    hybrid_subvocab_cross_entropy_from_arrays(z_sub_2d, tgt_sub, lzr_opt, ex.base.n_sup)
}

/// Builds the frozen trunk cache (`[0 .. split_idx - 1]`), runs the 1-time base suffix readout
/// (`theta = 0`), performs `M3` 3-channel fork-token sparse selection (if `use_fork_sparse`),
/// and precomputes `M2` active sub-vocabulary `W_sub_t` + exact per-position `log_z_rest`!
pub(crate) fn build_wb_cached_dataset(
    model: &LoadedModel,
    trajectories: &[EncodedTrajectory],
    split_idx: usize,
    use_active_subvocab: bool,
    use_exact_z_rest: bool,
    use_fork_sparse: bool,
    tau_fork: f32,
) -> Result<WbCachedDataset> {
    let anatomy = inspect_whitebox_model_anatomy(model)?;
    let h = anatomy.hidden_size;

    let mut raw_cached: Vec<CachedUniversalExample> = Vec::with_capacity(trajectories.len());
    for tr in trajectories {
        raw_cached.push(build_cached_example(model, tr, split_idx)?);
    }

    let mut vset = BTreeSet::new();
    for tr in trajectories {
        for &tid in &tr.token_ids {
            if tid >= 0 {
                vset.insert(tid);
            }
        }
    }
    for low_id in 0..256i32 {
        vset.insert(low_id);
    }

    let mut total_sup_raw = 0usize;
    let mut kept_sup_tokens = 0usize;
    let mut vocab_full = 0usize;

    // Store kept rows' full-vocab base logits ONLY when `use_active_subvocab && use_exact_z_rest`
    // (`160 * ~20 kept tokens * 256k * 4B` streamed one example at a time if we first collect top-4
    // competitors or keep compact kept rows!). Even cleaner: keep `z_base_kept` (`~3,200` rows total across
    // 160 examples -> `~3200 * 150k * 4B` transient, freed immediately after `log_z_rest` loop!).
    let need_base_scan = use_active_subvocab || use_fork_sparse;
    let mut final_examples: Vec<WbCachedExample> = Vec::with_capacity(trajectories.len());

    // Enter `AutogradGuard` during 1-time `Z_base` evaluation (`0` `value_and_grad`, forward-only!)
    // so `Gemma-4` `differentiable_softcap` matches VJP `z_sub` bit-for-bit (`< 1e-6` loss equivalence!).
    let _ag_match = AutogradGuard::enter();

    for (tr, mut base_ex) in trajectories.iter().zip(raw_cached.into_iter()) {
        let n_raw = base_ex.n_sup as usize;
        total_sup_raw += n_raw;
        let seq_len = tr.token_ids.len() as i32;
        let token_ids_arr = mlxcel_core::from_slice_i32(&tr.token_ids, &[1, seq_len]);
        mlxcel_core::eval(&token_ids_arr);

        if !need_base_scan {
            kept_sup_tokens += n_raw;
            final_examples.push(WbCachedExample {
                base: base_ex,
                token_ids_arr,
                log_z_rest_arr: None,
                tgt_sub_cols_host: Vec::new(),
            });
            continue;
        }

        let z_full_2d = forward_suffix_full_logits_2d(model, &base_ex);
        let max_l_2d = mlxcel_core::max_axis(&z_full_2d, -1, true);
        let lse_2d = mlxcel_core::add(
            &max_l_2d,
            &mlxcel_core::log(&mlxcel_core::sum_axis(
                &mlxcel_core::exp(&mlxcel_core::subtract(&z_full_2d, &max_l_2d)),
                -1,
                true,
            )),
        );
        mlxcel_core::eval(&z_full_2d);
        mlxcel_core::eval(&lse_2d);
        let sh = mlxcel_core::array_shape(&z_full_2d);
        let v_tot = sh[1] as usize;
        vocab_full = v_tot;
        let z_flat = mlxcel_core::utils::array_to_vec_f32(&z_full_2d);
        let lse_flat = mlxcel_core::utils::array_to_vec_f32(&lse_2d);

        // Scan per-position top-4 competitor IDs (pure float compare, `0` CPU `exp()` loops!)
        let mut fork_inputs = Vec::with_capacity(n_raw);
        for k in 0..n_raw {
            let p_in = tr.sup_input_positions[k];
            let y_tok = tr.token_ids[p_in + 1];
            let row = &z_flat[k * v_tot..(k + 1) * v_tot];

            let mut top4 = [(f32::NEG_INFINITY, 0i32); 4];
            for (vi, &lv) in row.iter().enumerate() {
                if lv > top4[3].0 {
                    top4[3] = (lv, vi as i32);
                    let mut j = 3usize;
                    while j > 0 && top4[j].0 > top4[j - 1].0 {
                        top4.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            for &(_, cid) in &top4 {
                vset.insert(cid);
            }

            let lse = lse_flat[k] as f64;
            let y_logit = row.get(y_tok.max(0) as usize).copied().unwrap_or(top4[0].0) as f64;
            let p_target = (y_logit - lse).exp().clamp(1e-12, 1.0) as f32;
            let p_top1 = ((top4[0].0 as f64) - lse).exp().clamp(0.0, 1.0) as f32;
            let p_top2 = ((top4[1].0 as f64) - lse).exp().clamp(0.0, 1.0) as f32;

            fork_inputs.push(ForkTokenScoreInput {
                sup_pos: p_in,
                target_tok: y_tok,
                p_target,
                p_top1,
                p_top2,
                arg_top1: top4[0].1,
                is_structural_digit_or_json: false,
            });
        }

        let kept_rel_indices: Vec<usize> = if use_fork_sparse {
            select_fork_sparse_supervised_indices(&fork_inputs, tau_fork, 4)
        } else {
            (0..n_raw).collect()
        };

        let n_kept = kept_rel_indices.len();
        kept_sup_tokens += n_kept;

        let sup_kept_i32: Vec<i32> = kept_rel_indices
            .iter()
            .map(|&ri| tr.sup_input_positions[ri] as i32)
            .collect();
        let tgt_kept_i32: Vec<i32> = kept_rel_indices
            .iter()
            .map(|&ri| tr.token_ids[tr.sup_input_positions[ri] + 1])
            .collect();

        base_ex.n_sup = n_kept as i32;
        base_ex.sup_pos_arr = mlxcel_core::from_slice_i32(&sup_kept_i32, &[n_kept as i32]);
        base_ex.tgt_col_arr = mlxcel_core::from_slice_i32(&tgt_kept_i32, &[n_kept as i32, 1]);
        mlxcel_core::eval(&base_ex.sup_pos_arr);
        mlxcel_core::eval(&base_ex.tgt_col_arr);

        final_examples.push(WbCachedExample {
            base: base_ex,
            token_ids_arr,
            log_z_rest_arr: None,
            tgt_sub_cols_host: tgt_kept_i32,
        });
    }
    drop(_ag_match);

    let subvocab = if use_active_subvocab && vocab_full > 0 {
        let grid_stride = (vocab_full / 512).max(96);
        for s in (0..(vocab_full as i32)).step_by(grid_stride) {
            vset.insert(s);
        }
        if vocab_full >= 260_000 {
            for sp_id in (255_990..256_020).chain(258_875..258_900) {
                if (sp_id as usize) < vocab_full {
                    vset.insert(sp_id);
                }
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

        let rest_bias_opt = if use_exact_z_rest {
            let mut bias = vec![0.0f32; vocab_full];
            for &sid in &sub_ids {
                if sid >= 0 && (sid as usize) < vocab_full {
                    bias[sid as usize] = -1.0e30f32;
                }
            }
            let arr = mlxcel_core::from_slice_f32(&bias, &[1, vocab_full as i32]);
            mlxcel_core::eval(&arr);
            Some(arr)
        } else {
            None
        };

        let _ag_lzr = AutogradGuard::enter();
        for ex_item in final_examples.iter_mut() {
            let n_s = ex_item.base.n_sup as usize;
            let mut mapped = Vec::with_capacity(n_s);
            for &raw_tid in &ex_item.tgt_sub_cols_host {
                let sc = *raw_to_sub
                    .get(&raw_tid)
                    .ok_or_else(|| anyhow::anyhow!("Target token {raw_tid} missing in V_sub"))?;
                mapped.push(sc);
            }
            let sub_arr = mlxcel_core::from_slice_i32(&mapped, &[n_s as i32, 1]);
            mlxcel_core::eval(&sub_arr);
            ex_item.base.tgt_sub_col_arr = Some(sub_arr);
            ex_item.tgt_sub_cols_host = mapped;

            if let Some(ref rest_bias_arr) = rest_bias_opt {
                let z_kept_2d = forward_suffix_full_logits_2d(model, &ex_item.base);
                let z_masked = mlxcel_core::add(&z_kept_2d, rest_bias_arr);
                let m_rest = mlxcel_core::max_axis(&z_masked, -1, true);
                let lzr_arr = mlxcel_core::add(
                    &m_rest,
                    &mlxcel_core::log(&mlxcel_core::sum_axis(
                        &mlxcel_core::exp(&mlxcel_core::subtract(&z_masked, &m_rest)),
                        -1,
                        true,
                    )),
                );
                mlxcel_core::eval(&lzr_arr);
                ex_item.log_z_rest_arr = Some(lzr_arr);
            }
        }
        drop(_ag_lzr);

        Some(ActiveSubVocabCache {
            subvocab_ids: sub_ids,
            w_sub_t,
            ctrl_sub_cols: Vec::new(),
            ctrl_raw_ids: Vec::new(),
            hidden_size: h,
        })
    } else {
        None
    };

    mlxcel_core::memory::clear_cache();
    Ok(WbCachedDataset {
        examples: final_examples,
        subvocab,
        vocab_full,
        total_sup_raw,
        kept_sup_tokens,
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WbHeavyFtConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub max_grad_norm: f32,
    pub tau_frobenius: f32,
    pub use_cached_trunk: bool,
    pub use_active_subvocab: bool,
    pub use_exact_z_rest: bool,
    pub use_fork_sparse_tokens: bool,
    pub tau_fork: f32,
    pub seed: u64,
}

impl Default for WbHeavyFtConfig {
    fn default() -> Self {
        Self {
            steps: 240,
            batch_size: 4,
            lr: 2.2e-4,
            max_grad_norm: 1.5,
            tau_frobenius: 0.28,
            use_cached_trunk: true,
            use_active_subvocab: true,
            use_exact_z_rest: true,
            use_fork_sparse_tokens: true,
            tau_fork: 0.24,
            seed: 20261228,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WbHeavyFtMetrics {
    pub label: String,
    pub adapted_layers: Vec<usize>,
    pub active_projections: usize,
    pub trainable_params: usize,
    pub adapter_bf16_bytes: usize,
    pub rank: usize,
    pub lora_alpha: f32,
    pub curriculum_examples: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub epochs_completed: f64,
    pub use_cached_trunk: bool,
    pub use_active_subvocab: bool,
    pub use_exact_z_rest: bool,
    pub use_fork_sparse_tokens: bool,
    pub vocab_full: usize,
    pub vocab_active_sub: usize,
    pub vocab_reduction_ratio: f64,
    pub total_sup_tokens_raw: usize,
    pub kept_fork_tokens: usize,
    pub fork_token_keep_ratio: f64,
    pub token_reduction_ratio: f64,
    pub total_model_layers: usize,
    pub cached_prefix_layers: usize,
    pub active_suffix_layers: usize,
    pub estimated_active_flops_reduction_ratio: f64,
    pub step0_loss: f32,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub best_loss: f32,
    pub prefix_cache_sec: f64,
    pub train_vjp_sec: f64,
    pub total_wall_sec: f64,
    pub ms_per_step: f64,
    pub peak_memory_gib: f64,
    pub active_memory_gib: f64,
    pub frobenius_clamps_applied: usize,
    pub non_finite_rollbacks: usize,
    pub mlx_dir: String,
    pub peft_dir: String,
}

fn deterministic_epoch_permutation(n: usize, epoch_seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut st = epoch_seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..n).rev() {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx
}

/// Runs **`M2 + M3` Heavy Multi-Epoch Fine-Tuning (`train_wb_minimal_compute_heavy_lora`)**
/// (and also supports clean `ComputeAblation` toggles for `FullDepth`, `FullVocab`, `AllTokens`),
/// optionally exporting dual `MLX` + `PEFT` `.safetensors` cartridges if `cartridge_out_dir` is `Some`.
#[allow(clippy::too_many_arguments)]
pub fn train_wb_minimal_compute_heavy_lora(
    model: &LoadedModel,
    base_model_id: &str,
    cartridge_out_dir: Option<&Path>,
    label: &str,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    init_theta: &[f32],
    rank: usize,
    lora_alpha: f32,
    trajectories: &[EncodedTrajectory],
    cfg: &WbHeavyFtConfig,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, WbHeavyFtMetrics)> {
    let t_total = Instant::now();
    let total_theta_len = init_theta.len();
    let total_layers = model.num_layers().max(1);
    let lora_scale = lora_alpha / (rank.max(1) as f32);

    let mut adapted_set = BTreeSet::new();
    let mut active_target_indices = Vec::new();
    let mut active_ranges = Vec::new();
    let mut trainable_params = 0usize;

    for (ti, (t, &is_act)) in all_targets.iter().zip(active_mask.iter()).enumerate() {
        if !is_act {
            continue;
        }
        active_target_indices.push(ti);
        let len = (t.in_features + t.out_features) * t.rank;
        active_ranges.push((t.a_offset, t.a_offset + len));
        trainable_params += len;
        if let Some((l_idx, _)) = parse_layer_and_module_kind(&t.prefix) {
            adapted_set.insert(l_idx);
        }
    }
    if active_target_indices.is_empty() || adapted_set.is_empty() {
        bail!("train_wb_minimal_compute_heavy_lora got 0 active targets");
    }
    let adapted_layers: Vec<usize> = adapted_set.into_iter().collect();
    let min_phys = adapted_layers[0];
    let split_idx = if cfg.use_cached_trunk { min_phys } else { 0 };

    mlxcel_core::memory::clear_cache();
    mlxcel_core::memory::reset_peak_memory();

    // 1. Pre-cache frozen trunk `[0 .. split_idx - 1]` ONCE + `M2` Exact-`log Z_rest` + `M3` Fork-Sparse
    scale_handle.set(0.0);
    let t_cache = Instant::now();
    let mut ds = build_wb_cached_dataset(
        model,
        trajectories,
        split_idx,
        cfg.use_cached_trunk && cfg.use_active_subvocab,
        cfg.use_exact_z_rest,
        cfg.use_cached_trunk && cfg.use_fork_sparse_tokens,
        cfg.tau_fork,
    )?;
    let prefix_cache_sec = if cfg.use_cached_trunk {
        t_cache.elapsed().as_secs_f64()
    } else {
        0.0
    };

    let n_ex = ds.examples.len();
    let b_eff = cfg.batch_size.clamp(1, n_ex);
    let mut theta = init_theta.to_vec();
    let mut best_theta = theta.clone();
    let mut m_adam = vec![0.0f32; total_theta_len];
    let mut v_adam = vec![0.0f32; total_theta_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let wd = 1e-2f32;

    scale_handle.set(1.0);
    let t_vjp = Instant::now();
    let mut step0_loss = 0.0f32;
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut best_loss = f32::INFINITY;
    let mut frob_clamps = 0usize;
    let mut nan_rollbacks = 0usize;
    let mut valid_steps = 0i32;

    let warmup_steps = (cfg.steps / 12).clamp(2, 12);
    let mut cur_epoch = usize::MAX;
    let mut perm: Vec<usize> = (0..n_ex).collect();

    for step in 1..=cfg.steps {
        let global_cursor = (step - 1) * b_eff;
        let epoch_idx = global_cursor / n_ex;
        if epoch_idx != cur_epoch {
            cur_epoch = epoch_idx;
            perm = deterministic_epoch_permutation(n_ex, cfg.seed.wrapping_add(epoch_idx as u64));
        }
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push(perm[(global_cursor + off) % n_ex]);
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_theta| {
            let _tg = unsafe { TracedLoraThetaGuard::enter(traced_theta) };
            let mut sum_loss: Option<UniquePtr<MlxArray>> = None;
            for &bi in &batch_indices {
                let ex = &ds.examples[bi];
                let li = if !cfg.use_cached_trunk {
                    forward_full_depth_uncached_loss(model, ex)
                } else if let Some(ref sv) = ds.subvocab {
                    let z_sub = forward_suffix_subvocab_logits_2d(model, &ex.base, &sv.w_sub_t);
                    compute_hybrid_subvocab_ce_loss(&z_sub, ex, cfg.use_exact_z_rest)
                } else {
                    let z_full = forward_suffix_full_logits_2d(model, &ex.base);
                    let max_l = mlxcel_core::max_axis(&z_full, -1, true);
                    let shifted = mlxcel_core::subtract(&z_full, &max_l);
                    let lse = mlxcel_core::add(
                        &max_l,
                        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
                    );
                    let tgt_l = mlxcel_core::take_along_axis(&z_full, &ex.base.tgt_col_arr, -1);
                    let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[ex.base.n_sup]);
                    mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
                };
                sum_loss = Some(match sum_loss {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            let sc = mlxcel_core::multiply_scalar(
                &sum_loss.expect("non-empty batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&sc, &[])
        })
        .map_err(|e| anyhow::anyhow!("WB-FT-v1 VJP failed at step {step}: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&grad_arr);
        mlxcel_core::eval(&loss_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);

        let mut norm_sq = 0.0f64;
        let mut any_nan = !lv.is_finite();
        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                if g.is_finite() {
                    norm_sq += (g as f64) * (g as f64);
                } else {
                    any_nan = true;
                }
            }
        }

        if any_nan {
            nan_rollbacks += 1;
            theta.copy_from_slice(&best_theta);
            for &(s_off, e_off) in &active_ranges {
                for idx in s_off..e_off {
                    m_adam[idx] *= 0.25;
                }
            }
            mlxcel_core::memory::clear_cache();
            continue;
        }

        if step == 1 {
            step0_loss = lv;
            init_loss = lv;
        }
        final_loss = lv;
        if lv < best_loss {
            best_loss = lv;
            best_theta.copy_from_slice(&theta);
        }

        let gnorm = norm_sq.sqrt();
        let max_gn = cfg.max_grad_norm.max(0.1) as f64;
        let clip = if gnorm > max_gn {
            (max_gn / gnorm) as f32
        } else {
            1.0
        };
        let lr_t = if step <= warmup_steps {
            cfg.lr * (step as f32 / (warmup_steps as f32))
        } else {
            let denom = (cfg.steps.saturating_sub(warmup_steps)).max(1) as f32;
            let prog = ((step - warmup_steps) as f32 / denom).clamp(0.0, 1.0);
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            cfg.lr * (0.12 + 0.88 * cos_f)
        };

        valid_steps += 1;
        let bc1 = 1.0 - beta1.powi(valid_steps);
        let bc2 = 1.0 - beta2.powi(valid_steps);

        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let raw = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                let g = raw * clip;
                m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
                v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
                let m_hat = m_adam[idx] / bc1;
                let v_hat = v_adam[idx] / bc2;
                theta[idx] = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
            }
        }

        // Apply exact `O(r^2 (d_in + d_out))` Gram-trace Frobenius trust-region ball per target!
        if cfg.tau_frobenius > 0.0 {
            for &ti in &active_target_indices {
                let t = &all_targets[ti];
                let a_len = t.in_features * t.rank;
                let b_len = t.rank * t.out_features;
                let mut a_buf = theta[t.a_offset..t.a_offset + a_len].to_vec();
                let mut b_buf = theta[t.b_offset..t.b_offset + b_len].to_vec();
                let (_, _, clamped) = clamp_lora_frobenius_gram_trace(
                    &mut a_buf,
                    &mut b_buf,
                    t.in_features,
                    t.rank,
                    t.out_features,
                    lora_scale,
                    cfg.tau_frobenius,
                );
                if clamped {
                    frob_clamps += 1;
                    theta[t.a_offset..t.a_offset + a_len].copy_from_slice(&a_buf);
                    theta[t.b_offset..t.b_offset + b_len].copy_from_slice(&b_buf);
                }
            }
        }

        if step % 8 == 0 {
            mlxcel_core::memory::clear_cache();
        }
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();
    let total_wall_sec = t_total.elapsed().as_secs_f64();
    scale_handle.set(0.0);

    let peak_gib = mlxcel_core::memory::peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let active_gib = mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);

    let (mlx_dir_s, peft_dir_s, bf16_bytes) = if let Some(out_dir) = cartridge_out_dir {
        let (md, pd, bbytes) = export_universal_dual_cartridge(
            out_dir,
            base_model_id,
            all_targets,
            active_mask,
            &theta,
            rank,
            lora_alpha,
            cfg.steps,
        )?;
        (
            sanitize_home_path_internal(&md.display().to_string()),
            sanitize_home_path_internal(&pd.display().to_string()),
            bbytes,
        )
    } else {
        (String::new(), String::new(), trainable_params * 2)
    };

    let vocab_full = ds.vocab_full.max(1);
    let vocab_sub = ds
        .subvocab
        .as_ref()
        .map(|s| s.subvocab_ids.len())
        .unwrap_or(vocab_full);
    let vocab_red = (vocab_full as f64) / (vocab_sub.max(1) as f64);
    let sup_raw = ds.total_sup_raw.max(1);
    let sup_kept = ds.kept_sup_tokens.max(1);
    let keep_ratio = (sup_kept as f64) / (sup_raw as f64);
    let tok_red = (sup_raw as f64) / (sup_kept as f64);
    let cached_layers = if cfg.use_cached_trunk { split_idx } else { 0 };
    let active_layers = total_layers.saturating_sub(cached_layers).max(1);
    let epochs = ((cfg.steps * b_eff) as f64) / (n_ex.max(1) as f64);
    // Honest per-step backward+forward active FLOPs ratio vs uncached full-depth + full-vocab readout:
    let full_step_cost = (total_layers as f64) + 0.35 * ((vocab_full as f64) / 32_768.0);
    let wb_step_cost = (active_layers as f64)
        + 0.35 * ((vocab_sub as f64) / 32_768.0) * keep_ratio
        + if cfg.use_cached_trunk && epochs > 0.0 {
            (cached_layers as f64) / (3.0 * epochs)
        } else {
            0.0
        };
    let flops_red = (full_step_cost / wb_step_cost.max(1e-6)).max(1.0);

    let trained_arr = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
    mlxcel_core::eval(&trained_arr);
    ds.examples.clear();
    ds.subvocab = None;
    mlxcel_core::memory::clear_cache();

    let metrics = WbHeavyFtMetrics {
        label: label.to_string(),
        adapted_layers,
        active_projections: active_target_indices.len(),
        trainable_params,
        adapter_bf16_bytes: bf16_bytes,
        rank,
        lora_alpha,
        curriculum_examples: n_ex,
        steps: cfg.steps,
        batch_size: b_eff,
        epochs_completed: epochs,
        use_cached_trunk: cfg.use_cached_trunk,
        use_active_subvocab: cfg.use_cached_trunk && cfg.use_active_subvocab,
        use_exact_z_rest: cfg.use_exact_z_rest,
        use_fork_sparse_tokens: cfg.use_cached_trunk && cfg.use_fork_sparse_tokens,
        vocab_full,
        vocab_active_sub: vocab_sub,
        vocab_reduction_ratio: vocab_red,
        total_sup_tokens_raw: sup_raw,
        kept_fork_tokens: sup_kept,
        fork_token_keep_ratio: keep_ratio,
        token_reduction_ratio: tok_red,
        total_model_layers: total_layers,
        cached_prefix_layers: cached_layers,
        active_suffix_layers: active_layers,
        estimated_active_flops_reduction_ratio: flops_red,
        step0_loss,
        initial_loss: init_loss,
        final_loss,
        best_loss: if best_loss.is_finite() {
            best_loss
        } else {
            final_loss
        },
        prefix_cache_sec,
        train_vjp_sec,
        total_wall_sec,
        ms_per_step: (train_vjp_sec * 1000.0) / (cfg.steps.max(1) as f64),
        peak_memory_gib: peak_gib,
        active_memory_gib: active_gib,
        frobenius_clamps_applied: frob_clamps,
        non_finite_rollbacks: nan_rollbacks,
        mlx_dir: mlx_dir_s,
        peft_dir: peft_dir_s,
    };

    Ok((theta, trained_arr, metrics))
}

// =============================================================================
// E. Intraparietal Sulcus (`IPS`): `BallparkAndMicroComputeEngine`
//    (`어림셈 / 어림수` Order-of-Magnitude Estimator + `10x` Fermi Gate + `< 20 us` Subvocal ALU)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BallparkEstimate {
    pub sign: i8,
    pub log10_abs: f64,
    pub exponent_10: i32,
    pub mantissa_2sig: f64,
    pub approx_value: f64,
    pub compact_tag: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FermiGateVerdict {
    WithinBallpark {
        log10_error: f64,
        rel_error_pct: f64,
    },
    OrderOfMagnitudeTrap {
        log10_error: f64,
        scale_ratio: f64,
        probable_power_of_10_shift: i32,
    },
    SignFlipError {
        candidate: f64,
        ballpark_ref: f64,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SubvocalMicroComputeEngine {
    pub splices_applied: usize,
    pub fermi_traps_caught: usize,
    pub total_eval_us: f64,
}

/// Formats an `f64` cleanly without floating-point representation artifacts (`42.0 -> "42"`,
/// `285.60000000000002 -> "285.6"`).
pub fn format_clean_decimal(val: f64) -> String {
    if !val.is_finite() {
        return "0".to_string();
    }
    let rounded_int = val.round();
    if (val - rounded_int).abs() < 1e-9 && rounded_int.abs() < 1e15 {
        return format!("{}", rounded_int as i64);
    }
    // Round to 6 decimal places and strip trailing zeros
    let s = format!("{val:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Normalizes Korean/CJK/SI unit-scaled quantities (`만`/`만 원` = `1e4`, `억`/`억 원` = `1e8`,
/// `조` = `1e12`, `k` = `1e3`, `M` = `1e6`, `B` = `1e9`, `%` = `1e-2`, `bps` = `1e-4`).
pub fn normalize_unit_scaled_quantity(val: f64, unit: &str) -> f64 {
    let u = unit.trim();
    let mult = if u.starts_with("조") || u == "T" {
        1e12
    } else if u == "B" || u.eq_ignore_ascii_case("billion") {
        1e9
    } else if u.starts_with("억") || u.starts_with("億") || u.starts_with("亿") {
        1e8
    } else if u == "M" || u.eq_ignore_ascii_case("million") {
        1e6
    } else if u.starts_with("만") || u.starts_with("万") {
        1e4
    } else if u == "k" || u == "K" || u.eq_ignore_ascii_case("thousand") || u.starts_with("천") {
        1e3
    } else if u == "%" || u.eq_ignore_ascii_case("pct") || u.eq_ignore_ascii_case("percent") {
        1e-2
    } else if u.eq_ignore_ascii_case("bps") {
        1e-4
    } else {
        1.0
    };
    val * mult
}

#[derive(Clone, Debug)]
enum SubvocalTok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    Comma,
    LParen,
    RParen,
}

fn tokenize_proviso_expr(src: &str) -> Option<Vec<SubvocalTok>> {
    let cleaned = src
        .replace("\\times", "*")
        .replace("\\cdot", "*")
        .replace('×', "*")
        .replace('÷', "/")
        .replace('−', "-");
    let chars: Vec<char> = cleaned.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() || c == '_' {
            i += 1;
            continue;
        }
        // Skip thousands-separator comma ONLY when directly between digits (`1,250` vs `min(1, 250)`)
        if c == ','
            && i > 0
            && i + 3 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
            && chars[i + 2].is_ascii_digit()
            && chars[i + 3].is_ascii_digit()
            && (i + 4 >= chars.len() || !chars[i + 4].is_ascii_digit())
        {
            // Check whether we are inside a function call like `min(a,b)` — if an unclosed `Ident(` is active, treat `,` as argument separator!
            let in_fn_args = toks.iter().any(|t| matches!(t, SubvocalTok::Ident(_)));
            if !in_fn_args {
                i += 1;
                continue;
            }
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) {
            let s0 = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            // Scientific notation `1.5e3` / `2e-4`
            if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                let mut j = i + 1;
                if j < chars.len() && (chars[j] == '+' || chars[j] == '-') {
                    j += 1;
                }
                if j < chars.len() && chars[j].is_ascii_digit() {
                    i = j + 1;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let num_s: String = chars[s0..i].iter().collect();
            let v: f64 = num_s.parse().ok()?;
            toks.push(SubvocalTok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() {
            let s0 = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[s0..i].iter().collect::<String>().to_ascii_lowercase();
            match ident.as_str() {
                "pi" => toks.push(SubvocalTok::Num(std::f64::consts::PI)),
                "e" => toks.push(SubvocalTok::Num(std::f64::consts::E)),
                _ => toks.push(SubvocalTok::Ident(ident)),
            }
            continue;
        }
        match c {
            '+' => toks.push(SubvocalTok::Plus),
            '-' => toks.push(SubvocalTok::Minus),
            '*' => toks.push(SubvocalTok::Star),
            '/' => toks.push(SubvocalTok::Slash),
            '%' => toks.push(SubvocalTok::Percent),
            '^' => toks.push(SubvocalTok::Caret),
            ',' => toks.push(SubvocalTok::Comma),
            '(' => toks.push(SubvocalTok::LParen),
            ')' => toks.push(SubvocalTok::RParen),
            _ => return None,
        }
        i += 1;
    }
    (!toks.is_empty()).then_some(toks)
}

struct ProvisoExprParser<'a> {
    toks: &'a [SubvocalTok],
    pos: usize,
}

impl<'a> ProvisoExprParser<'a> {
    fn peek(&self) -> Option<&'a SubvocalTok> {
        self.toks.get(self.pos)
    }

    fn parse_add(&mut self) -> Option<f64> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = self.peek() {
            match op {
                SubvocalTok::Plus => {
                    self.pos += 1;
                    lhs += self.parse_mul()?;
                }
                SubvocalTok::Minus => {
                    self.pos += 1;
                    lhs -= self.parse_mul()?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_mul(&mut self) -> Option<f64> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek() {
            match op {
                SubvocalTok::Star => {
                    self.pos += 1;
                    lhs *= self.parse_unary()?;
                }
                SubvocalTok::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs.abs() < 1e-18 {
                        return None;
                    }
                    lhs /= rhs;
                }
                SubvocalTok::Percent => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs.abs() < 1e-18 {
                        return None;
                    }
                    lhs = lhs.rem_euclid(rhs);
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<f64> {
        match self.peek()? {
            SubvocalTok::Plus => {
                self.pos += 1;
                self.parse_unary()
            }
            SubvocalTok::Minus => {
                self.pos += 1;
                Some(-self.parse_unary()?)
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Option<f64> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(SubvocalTok::Caret)) {
            self.pos += 1;
            let exp = self.parse_unary()?;
            Some(base.powf(exp))
        } else {
            Some(base)
        }
    }

    fn parse_primary(&mut self) -> Option<f64> {
        match self.peek()?.clone() {
            SubvocalTok::Num(v) => {
                self.pos += 1;
                Some(v)
            }
            SubvocalTok::LParen => {
                self.pos += 1;
                let v = self.parse_add()?;
                if !matches!(self.peek(), Some(SubvocalTok::RParen)) {
                    return None;
                }
                self.pos += 1;
                Some(v)
            }
            SubvocalTok::Ident(name) => {
                self.pos += 1;
                if !matches!(self.peek(), Some(SubvocalTok::LParen)) {
                    return None;
                }
                self.pos += 1;
                let mut args = Vec::with_capacity(4);
                args.push(self.parse_add()?);
                while matches!(self.peek(), Some(SubvocalTok::Comma)) {
                    self.pos += 1;
                    args.push(self.parse_add()?);
                }
                if !matches!(self.peek(), Some(SubvocalTok::RParen)) {
                    return None;
                }
                self.pos += 1;
                match name.as_str() {
                    "min" if !args.is_empty() => {
                        Some(args.into_iter().fold(f64::INFINITY, f64::min))
                    }
                    "max" if !args.is_empty() => {
                        Some(args.into_iter().fold(f64::NEG_INFINITY, f64::max))
                    }
                    "clamp" if args.len() == 3 => Some(args[0].max(args[1]).min(args[2])),
                    "mod" if args.len() == 2 && args[1].abs() >= 1e-18 => {
                        Some(args[0].rem_euclid(args[1]))
                    }
                    "abs" if args.len() == 1 => Some(args[0].abs()),
                    "floor" if args.len() == 1 => Some(args[0].floor()),
                    "ceil" if args.len() == 1 => Some(args[0].ceil()),
                    "sqrt" if args.len() == 1 && args[0] >= 0.0 => Some(args[0].sqrt()),
                    "ln" | "log" if args.len() == 1 && args[0] > 0.0 => Some(args[0].ln()),
                    "log10" if args.len() == 1 && args[0] > 0.0 => Some(args[0].log10()),
                    "exp" if args.len() == 1 => Some(args[0].exp()),
                    "round" if args.len() == 1 => Some(args[0].round()),
                    "round" if args.len() == 2 => {
                        let p = 10f64.powi(args[1].round() as i32);
                        Some((args[0] * p).round() / p)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

pub struct BallparkAndMicroComputeEngine;

impl BallparkAndMicroComputeEngine {
    /// Computes the `IPS` Approximate-Number-System (`어림셈 / 어림수`) `log10` order-of-magnitude
    /// and 2-significant-figure Fermi representation of `x`.
    pub fn estimate_value(x: f64) -> BallparkEstimate {
        if !x.is_finite() || x.abs() < 1e-18 {
            return BallparkEstimate {
                sign: 0,
                log10_abs: f64::NEG_INFINITY,
                exponent_10: 0,
                mantissa_2sig: 0.0,
                approx_value: 0.0,
                compact_tag: "~0".to_string(),
            };
        }
        let sign = if x < 0.0 { -1 } else { 1 };
        let ax = x.abs();
        let log10_abs = ax.log10();
        let mut exp10 = log10_abs.floor() as i32;
        let scale = 10f64.powi(exp10);
        let mut mant = ((ax / scale) * 10.0).round() / 10.0;
        if mant >= 10.0 {
            mant /= 10.0;
            exp10 += 1;
        }
        let approx = (sign as f64) * mant * 10f64.powi(exp10);
        let sgn_prefix = if sign < 0 { "-" } else { "" };
        let compact_tag = format!(
            "~{sgn_prefix}{mant:.1}e{exp10} (≈{})",
            format_clean_decimal(approx)
        );
        BallparkEstimate {
            sign,
            log10_abs,
            exponent_10: exp10,
            mantissa_2sig: mant,
            approx_value: approx,
            compact_tag,
        }
    }

    /// Evaluates deterministic multi-digit decimal arithmetic + statutory proviso `min/max/clamp/mod`
    /// expressions in `< 15 us` (delegating pure integral/trig expressions to `super::micro_compute`).
    pub fn eval_expr(expr: &str) -> Option<f64> {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(toks) = tokenize_proviso_expr(trimmed) {
            let mut parser = ProvisoExprParser {
                toks: &toks,
                pos: 0,
            };
            if let Some(val) = parser.parse_add()
                && parser.pos == toks.len()
                && val.is_finite()
            {
                return Some(val);
            }
        }
        super::micro_compute::eval_closed_math_expr(trimmed)
    }

    /// Evaluates an expression and returns `(BallparkEstimate, exact_f64)`.
    pub fn estimate_and_eval_expr(expr: &str) -> Option<(BallparkEstimate, f64)> {
        let exact = Self::eval_expr(expr)?;
        Some((Self::estimate_value(exact), exact))
    }

    /// Fermi Magnitude-Error Gate (`default max_log10_err = 0.30103`, i.e., `2x` factor):
    /// Catches `10x` decimal-point shifts, `만 원 <-> 억 원` (`10,000x`) unit-scale traps,
    /// `% <-> ratio` (`100x`) errors, and sign flips before emission!
    pub fn check_fermi_magnitude_gate(
        candidate: f64,
        ballpark_ref: f64,
        max_log10_err: f64,
    ) -> FermiGateVerdict {
        if !candidate.is_finite() || !ballpark_ref.is_finite() {
            return FermiGateVerdict::OrderOfMagnitudeTrap {
                log10_error: f64::INFINITY,
                scale_ratio: f64::INFINITY,
                probable_power_of_10_shift: 99,
            };
        }
        if candidate.abs() < 1e-12 && ballpark_ref.abs() < 1e-12 {
            return FermiGateVerdict::WithinBallpark {
                log10_error: 0.0,
                rel_error_pct: 0.0,
            };
        }
        if (candidate > 1e-12 && ballpark_ref < -1e-12)
            || (candidate < -1e-12 && ballpark_ref > 1e-12)
        {
            return FermiGateVerdict::SignFlipError {
                candidate,
                ballpark_ref,
            };
        }
        if candidate.abs() < 1e-12 || ballpark_ref.abs() < 1e-12 {
            return FermiGateVerdict::OrderOfMagnitudeTrap {
                log10_error: 12.0,
                scale_ratio: 1e12,
                probable_power_of_10_shift: 12,
            };
        }
        let ratio = candidate.abs() / ballpark_ref.abs();
        let log10_err = ratio.log10().abs();
        if log10_err > max_log10_err {
            let pow_shift = ratio.log10().round() as i32;
            FermiGateVerdict::OrderOfMagnitudeTrap {
                log10_error: log10_err,
                scale_ratio: ratio,
                probable_power_of_10_shift: pow_shift,
            }
        } else {
            let rel_pct = ((candidate - ballpark_ref).abs() / ballpark_ref.abs()) * 100.0;
            FermiGateVerdict::WithinBallpark {
                log10_error: log10_err,
                rel_error_pct: rel_pct,
            }
        }
    }

    /// Checks whether a model's numerical prediction is within `+-15%` (` 어림셈` ballpark)
    /// AND within the exact `10^k` order of magnitude (`|log10(|cand|/|truth|)| <= 0.30103`).
    pub fn check_ballpark_and_order_of_magnitude(candidate: f64, truth: f64) -> (bool, bool) {
        if !candidate.is_finite() || !truth.is_finite() {
            return (false, false);
        }
        if truth.abs() < 1e-9 {
            let ok = candidate.abs() < 1e-6;
            return (ok, ok);
        }
        if candidate * truth <= 0.0 {
            return (false, false);
        }
        let rel_err = (candidate - truth).abs() / truth.abs();
        let log10_err = (candidate.abs() / truth.abs()).log10().abs();
        (rel_err <= 0.15, log10_err <= 0.301_03)
    }

    /// Extracts any preceding `[Ballpark: ~<number>...]` estimate inside `thought_so_far`.
    fn extract_recent_ballpark_estimate(thought_so_far: &str) -> Option<f64> {
        let idx = thought_so_far.rfind("[Ballpark:")?;
        let after = &thought_so_far[idx + "[Ballpark:".len()..];
        let close = after.find(']').unwrap_or(after.len());
        let inner = after[..close].trim().trim_start_matches('~').trim_start_matches('≈').trim();
        let token_end = inner
            .find(|c: char| {
                !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E'
            })
            .unwrap_or(inner.len());
        inner[..token_end].parse::<f64>().ok()
    }

    /// Subvocal `<think>` live `=` / `[Calc: <expr> =` interceptor (`< 20 us` latency, `0` action
    /// outside arithmetic triggers so normal chat has `Holdout KL == 0.0`!).
    /// Returns `Some((new_cursor, splice_text, exact_value, elapsed_us))`.
    pub fn intercept_subvocal_thought_tail(
        state: &mut SubvocalMicroComputeEngine,
        thought_so_far: &str,
        cursor: usize,
    ) -> Option<(usize, String, f64, f64)> {
        if cursor >= thought_so_far.len() {
            return None;
        }
        let tail = &thought_so_far[cursor..];
        let trimmed = tail.trim_end_matches([' ', '\t']);
        if !trimmed.ends_with('=') {
            return None;
        }
        let bytes = trimmed.as_bytes();
        let prev = if bytes.len() >= 2 {
            bytes[bytes.len() - 2]
        } else {
            0
        };
        if matches!(prev, b'=' | b'!' | b'<' | b'>' | b':') {
            return None;
        }

        let t0 = Instant::now();
        let before_eq = &trimmed[..trimmed.len() - 1];

        // Prefer `[Calc: <expr>` bracketed trigger; fall back to current line arithmetic after `:` or newline!
        let (expr_cand, closes_bracket) = if let Some(c_pos) = before_eq.rfind("[Calc:") {
            let sub = &before_eq[c_pos + "[Calc:".len()..];
            if sub.contains(']') {
                return None;
            }
            (sub.trim(), true)
        } else if let Some(c_pos) = before_eq.rfind("[calc:") {
            let sub = &before_eq[c_pos + "[calc:".len()..];
            if sub.contains(']') {
                return None;
            }
            (sub.trim(), true)
        } else {
            let line_start = before_eq
                .rfind(['\n', ';', ']'])
                .map(|p| p + 1)
                .unwrap_or(0);
            let mut line = &before_eq[line_start..];
            if let Some(colon_p) = line.rfind(':') {
                line = &line[colon_p + 1..];
            }
            if let Some(eq_p) = line.rfind('=') {
                line = &line[eq_p + 1..];
            }
            (line.trim(), false)
        };

        // Require at least one binary operator or function call so `x =` variable bindings don't false-trigger
        let has_op = expr_cand.contains('+')
            || expr_cand.contains('*')
            || expr_cand.contains('/')
            || expr_cand.contains('%')
            || expr_cand.contains('^')
            || expr_cand.contains('(')
            || expr_cand.chars().skip(1).any(|c| c == '-');
        if !has_op {
            return None;
        }

        let exact_val = Self::eval_expr(expr_cand)?;
        let clean_num = format_clean_decimal(exact_val);
        let bp = Self::estimate_value(exact_val);

        if let Some(model_bp) = Self::extract_recent_ballpark_estimate(thought_so_far)
            && !matches!(
                Self::check_fermi_magnitude_gate(model_bp, exact_val, 0.301_03),
                FermiGateVerdict::WithinBallpark { .. }
            )
        {
            state.fermi_traps_caught += 1;
        }

        let splice = if closes_bracket {
            format!(" {clean_num} ({})]", bp.compact_tag)
        } else {
            format!(" {clean_num}")
        };
        let us = t0.elapsed().as_secs_f64() * 1e6;
        state.splices_applied += 1;
        state.total_eval_us += us;

        Some((thought_so_far.len(), splice, exact_val, us))
    }
}

// =============================================================================
// Unit Tests (`cargo test --release --lib special::whitebox_minimal_compute_ft`)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cls_memory_vs_skill_corpus_partition_accuracy() {
        let items = vec![
            // 4 Episodic N-Gram Fact Specifications (`EN/KO/JA/ZH`)
            ClsRawTrainingItem {
                id: "ep_01".to_string(),
                prompt_text: "Documented specification for CryoValve-X91".to_string(),
                context_or_thought_prefix: String::new(),
                target_or_clause_text:
                    "CryoValve-X91 maintains maximum relief pressure 412.5 kPa under code CVX-9104."
                        .to_string(),
            },
            ClsRawTrainingItem {
                id: "ep_02".to_string(),
                prompt_text: "해저중계기-MK7 기술 사양".to_string(),
                context_or_thought_prefix: String::new(),
                target_or_clause_text:
                    "해저중계기-MK7의 정격 펌프 전류는 580.0 mA이며 검증 코드는 MK7-4412입니다."
                        .to_string(),
            },
            ClsRawTrainingItem {
                id: "ep_03".to_string(),
                prompt_text: "量子中継器-QZ8 仕様記録".to_string(),
                context_or_thought_prefix: String::new(),
                target_or_clause_text:
                    "量子中継器-QZ8の最大誤り率閾値は 3.85 %、認証コードは QZ8-7731 です。"
                        .to_string(),
            },
            ClsRawTrainingItem {
                id: "ep_04".to_string(),
                prompt_text: "深海阀门-DV6 档案记录".to_string(),
                context_or_thought_prefix: String::new(),
                target_or_clause_text:
                    "深海阀门-DV6的额定耐压上限为 925.0 bar，档案代码为 DV6-3318。"
                        .to_string(),
            },
            // 4 Procedural Synthesis + General Passthrough Retain Trajectories
            ClsRawTrainingItem {
                id: "proc_01".to_string(),
                prompt_text:
                    "Return ONLY a valid JSON object with combined_pressure and codes for NodeA and NodeB."
                        .to_string(),
                context_or_thought_prefix:
                    "[Verified Record | NodeA]: 120 kPa, NDA-11.\n[Scratchpad] [Ballpark: ~3.0e2] [Calc: 120 + 185 = 305]"
                        .to_string(),
                target_or_clause_text:
                    "{\"code_a\": \"NDA-11\", \"code_b\": \"NDB-22\", \"combined_pressure\": 305}"
                        .to_string(),
            },
            ClsRawTrainingItem {
                id: "proc_02".to_string(),
                prompt_text:
                    "산정액이 480만 원일 때 단서 조항의 상한·하한을 적용한 최종 부담금과 적용 코드를 답하세요."
                        .to_string(),
                context_or_thought_prefix:
                    "[Verified Record | Tariff-K4]: 기본 480, 단 상한 320 하한 150 적용 시 OVR-K42."
                        .to_string(),
                target_or_clause_text:
                    "{\"effective_fee\": 320, \"active_code\": \"OVR-K42\"}".to_string(),
            },
            ClsRawTrainingItem {
                id: "retain_01".to_string(),
                prompt_text: "Explain why binary search runs in O(log n) time in two sentences."
                    .to_string(),
                context_or_thought_prefix: String::new(),
                target_or_clause_text:
                    "Binary search halves the sorted search interval at every comparison."
                        .to_string(),
            },
            ClsRawTrainingItem {
                id: "retain_02".to_string(),
                prompt_text: "운영체제에서 프로세스와 스레드의 메모리 공유 차이를 설명하세요."
                    .to_string(),
                context_or_thought_prefix: String::new(),
                target_or_clause_text:
                    "프로세스는 독립된 주소 공간을 가지지만 스레드는 코드와 힙을 공유합니다."
                        .to_string(),
            },
        ];

        let rep = score_and_partition_cls_corpus(&items);
        assert_eq!(rep.backward_vjp_flops_used, 0);
        assert_eq!(rep.episodic_ngram_count, 4);
        assert_eq!(rep.procedural_skill_count, 4);
        assert_eq!(rep.episodic_indices, vec![0, 1, 2, 3]);
        assert_eq!(rep.procedural_indices, vec![4, 5, 6, 7]);
    }

    #[test]
    fn test_exact_log_z_rest_subvocab_loss_and_vjp_grad_equivalence() {
        // Synthetic `[N_sup = 8, H = 32]` hidden state and `[H = 32, V_full = 4096]` readout head,
        // comparing full-vocab CE vs `M2` (`|V_sub| = 128`, `32x` smaller!) at `theta = 0` inside `value_and_grad_1`!
        let n_sup = 8usize;
        let h = 32usize;
        let v_full = 4096usize;
        let v_sub = 128usize;

        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 33) as f64) / ((1u64 << 31) as f64) - 0.5) as f32
        };

        let h_base: Vec<f32> = (0..(n_sup * h)).map(|_| next_f32() * 0.8).collect();
        let w_full: Vec<f32> = (0..(h * v_full)).map(|_| next_f32() * 0.9).collect();

        // Sub-vocabulary: pick 128 strided token IDs across `0..4096`
        let sub_ids: Vec<i32> = (0..v_sub).map(|i| (i * 31) as i32).collect();
        let targets_sub: Vec<i32> = (0..n_sup).map(|i| ((i * 13 + 5) % v_sub) as i32).collect();
        let targets_raw: Vec<i32> = targets_sub.iter().map(|&si| sub_ids[si as usize]).collect();

        let mut w_sub = vec![0.0f32; h * v_sub];
        for r in 0..h {
            for (ci, &vid) in sub_ids.iter().enumerate() {
                w_sub[r * v_sub + ci] = w_full[r * v_full + (vid as usize)];
            }
        }

        let h_arr = mlxcel_core::from_slice_f32(&h_base, &[n_sup as i32, h as i32]);
        let w_full_arr = mlxcel_core::from_slice_f32(&w_full, &[h as i32, v_full as i32]);
        let w_sub_arr = mlxcel_core::from_slice_f32(&w_sub, &[h as i32, v_sub as i32]);
        let tgt_raw_arr = mlxcel_core::from_slice_i32(&targets_raw, &[n_sup as i32, 1]);
        let tgt_sub_arr = mlxcel_core::from_slice_i32(&targets_sub, &[n_sup as i32, 1]);

        let z_base_arr = mlxcel_core::matmul(&h_arr, &w_full_arr);
        mlxcel_core::eval(&z_base_arr);
        let z_base_flat = mlxcel_core::utils::array_to_vec_f32(&z_base_arr);
        let lzr_vec = precompute_exact_log_z_rest_rows(&z_base_flat, n_sup, v_full, &sub_ids);
        let lzr_arr = mlxcel_core::from_slice_f32(&lzr_vec, &[n_sup as i32, 1]);
        mlxcel_core::eval(&lzr_arr);

        // Perturbation parameter `delta_h: [N_sup * H]` evaluated at `theta = 0`!
        let zero_theta = mlxcel_core::zeros(&[(n_sup * h) as i32], dtype::FLOAT32);

        // 1. Exact Full-Vocab loss & gradient wrt `delta_h` at `theta = 0`
        let (l_full_arr, g_full_arr) = mlxcel_core::value_and_grad_1(&zero_theta, |dh_flat| {
            let dh = mlxcel_core::reshape(dh_flat, &[n_sup as i32, h as i32]);
            let h_cur = mlxcel_core::add(&h_arr, &dh);
            let z = mlxcel_core::matmul(&h_cur, &w_full_arr);
            let mx = mlxcel_core::max_axis(&z, -1, true);
            let lse = mlxcel_core::add(
                &mx,
                &mlxcel_core::log(&mlxcel_core::sum_axis(
                    &mlxcel_core::exp(&mlxcel_core::subtract(&z, &mx)),
                    -1,
                    true,
                )),
            );
            let tl = mlxcel_core::take_along_axis(&z, &tgt_raw_arr, -1);
            let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tl), &[n_sup as i32]);
            mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
        })
        .expect("full vocab VJP");

        // 2. `M2` Exact-`log Z_rest` Sub-Vocab (`use_exact_z_rest = true`) loss & gradient at `theta = 0`
        let (l_exact_sv_arr, g_exact_sv_arr) =
            mlxcel_core::value_and_grad_1(&zero_theta, |dh_flat| {
                let dh = mlxcel_core::reshape(dh_flat, &[n_sup as i32, h as i32]);
                let h_cur = mlxcel_core::add(&h_arr, &dh);
                let z_sub = mlxcel_core::matmul(&h_cur, &w_sub_arr);
                hybrid_subvocab_cross_entropy_from_arrays(
                    &z_sub,
                    &tgt_sub_arr,
                    Some(&lzr_arr),
                    n_sup as i32,
                )
            })
            .expect("exact subvocab VJP");

        // 3. Naive Sub-Vocab (`use_exact_z_rest = false`) loss at `theta = 0`
        let z_sub_0 = mlxcel_core::matmul(&h_arr, &w_sub_arr);
        let l_naive_sv_arr = hybrid_subvocab_cross_entropy_from_arrays(
            &z_sub_0,
            &tgt_sub_arr,
            None,
            n_sup as i32,
        );

        mlxcel_core::eval(&l_full_arr);
        mlxcel_core::eval(&l_exact_sv_arr);
        mlxcel_core::eval(&l_naive_sv_arr);
        mlxcel_core::eval(&g_full_arr);
        mlxcel_core::eval(&g_exact_sv_arr);

        let l_full = mlxcel_core::item_f32(&l_full_arr);
        let l_exact_sv = mlxcel_core::item_f32(&l_exact_sv_arr);
        let l_naive_sv = mlxcel_core::item_f32(&l_naive_sv_arr);
        let loss_diff = (l_exact_sv - l_full).abs();
        let naive_diff = (l_naive_sv - l_full).abs();

        println!(
            "[M2 Unit Test] l_full={l_full:.6} | l_exact_subvocab={l_exact_sv:.6} (|diff|={loss_diff:.2e}) | l_naive_subvocab={l_naive_sv:.6} (|diff|={naive_diff:.3})"
        );
        assert!(
            loss_diff < 1e-5,
            "Exact-log Z_rest subvocab loss must match full vocab to < 1e-5, got {loss_diff}"
        );
        assert!(
            naive_diff > 1.0,
            "Naive truncated subvocab without Z_rest should deviate substantially (> 1.0 nat), got {naive_diff}"
        );

        let g_full = mlxcel_core::utils::array_to_vec_f32(&g_full_arr);
        let g_exact = mlxcel_core::utils::array_to_vec_f32(&g_exact_sv_arr);
        // Note: at `theta = 0`, `dL_full/dh` includes `-sum_{v not in V_sub} p_v w_v`, whereas wrt `z_sub`
        // `dL_hybrid/dz_sub[j] = exp(z_j)/(Z_sub + Z_rest) - I[j=y]` is exact on all active subvocab logits!
        // Verify directly wrt `z_sub` logits too:
        let z_sub_primal = mlxcel_core::from_slice_f32(
            &mlxcel_core::utils::array_to_vec_f32(&z_sub_0),
            &[n_sup as i32, v_sub as i32],
        );
        let (_, gz_sub_arr) = mlxcel_core::value_and_grad_1(&z_sub_primal, |zs| {
            hybrid_subvocab_cross_entropy_from_arrays(zs, &tgt_sub_arr, Some(&lzr_arr), n_sup as i32)
        })
        .expect("grad wrt z_sub");
        let z_full_primal = mlxcel_core::from_slice_f32(&z_base_flat, &[n_sup as i32, v_full as i32]);
        let (_, gz_full_arr) = mlxcel_core::value_and_grad_1(&z_full_primal, |zf| {
            let mx = mlxcel_core::max_axis(zf, -1, true);
            let lse = mlxcel_core::add(
                &mx,
                &mlxcel_core::log(&mlxcel_core::sum_axis(
                    &mlxcel_core::exp(&mlxcel_core::subtract(zf, &mx)),
                    -1,
                    true,
                )),
            );
            let tl = mlxcel_core::take_along_axis(zf, &tgt_raw_arr, -1);
            let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tl), &[n_sup as i32]);
            mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
        })
        .expect("grad wrt z_full");
        mlxcel_core::eval(&gz_sub_arr);
        mlxcel_core::eval(&gz_full_arr);
        let gz_sub = mlxcel_core::utils::array_to_vec_f32(&gz_sub_arr);
        let gz_full = mlxcel_core::utils::array_to_vec_f32(&gz_full_arr);
        let mut max_logit_grad_err = 0.0f32;
        for r in 0..n_sup {
            for (ci, &vid) in sub_ids.iter().enumerate() {
                let err = (gz_sub[r * v_sub + ci] - gz_full[r * v_full + (vid as usize)]).abs();
                max_logit_grad_err = max_logit_grad_err.max(err);
            }
        }
        assert!(
            max_logit_grad_err < 1e-6,
            "Exact-Z_rest VJP logit gradients must match full-vocab VJP to < 1e-6, got {max_logit_grad_err}"
        );
        assert!(g_full.iter().all(|x| x.is_finite()) && g_exact.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_fork_token_3channel_sparse_selector() {
        // Build 20 supervised tokens: 6 wrong/fork/numeric decision tokens + 14 mastered boilerplate tokens (`p > 0.96`)
        let mut inputs = Vec::with_capacity(20);
        for i in 0..20 {
            if i == 2 {
                // Wrong top-1 prediction (`arg_top1 != target`)
                inputs.push(ForkTokenScoreInput {
                    sup_pos: i,
                    target_tok: 42,
                    p_target: 0.25,
                    p_top1: 0.65,
                    p_top2: 0.25,
                    arg_top1: 99,
                    is_structural_digit_or_json: true,
                });
            } else if i == 5 || i == 9 || i == 13 || i == 17 {
                // High decision fork (`p1 = 0.52, p2 = 0.44`)
                inputs.push(ForkTokenScoreInput {
                    sup_pos: i,
                    target_tok: 50 + i as i32,
                    p_target: 0.52,
                    p_top1: 0.52,
                    p_top2: 0.44,
                    arg_top1: 50 + i as i32,
                    is_structural_digit_or_json: false,
                });
            } else if i == 19 {
                // Uncertain turn-end token
                inputs.push(ForkTokenScoreInput {
                    sup_pos: i,
                    target_tok: 2,
                    p_target: 0.78,
                    p_top1: 0.78,
                    p_top2: 0.15,
                    arg_top1: 2,
                    is_structural_digit_or_json: false,
                });
            } else {
                // Trivial already-mastered connector token (`p_target = 0.985`)
                inputs.push(ForkTokenScoreInput {
                    sup_pos: i,
                    target_tok: 10,
                    p_target: 0.985,
                    p_top1: 0.985,
                    p_top2: 0.005,
                    arg_top1: 10,
                    is_structural_digit_or_json: false,
                });
            }
        }
        let kept = select_fork_sparse_supervised_indices(&inputs, 0.24, 4);
        assert_eq!(kept, vec![2, 5, 9, 13, 17, 19]);
        let ratio = (kept.len() as f64) / (inputs.len() as f64);
        assert!((0.25..=0.40).contains(&ratio));

        // Even if ALL tokens are mastered (`p_target = 0.999`), enforces `min_keep = 4`!
        let all_easy: Vec<ForkTokenScoreInput> = (0..10)
            .map(|i| ForkTokenScoreInput {
                sup_pos: i,
                target_tok: 7,
                p_target: 0.999,
                p_top1: 0.999,
                p_top2: 0.0005,
                arg_top1: 7,
                is_structural_digit_or_json: false,
            })
            .collect();
        let kept_easy = select_fork_sparse_supervised_indices(&all_easy, 0.24, 4);
        assert_eq!(kept_easy.len(), 4);
    }

    #[test]
    fn test_zero_vjp_fp64_cholesky_ridge_solver_and_trust_region() {
        let rank = 8usize;
        let d_out = 64usize;
        let n_pos = 24usize;
        let n_nb = 12usize;

        // Verify pure Cholesky SPD residual `< 1e-11` in `< 5 ms`
        let mut g = vec![0.0f64; rank * rank];
        for i in 0..rank {
            for j in 0..rank {
                g[i * rank + j] = if i == j {
                    4.0 + (i as f64) * 0.5
                } else {
                    0.35 / ((i.abs_diff(j) + 1) as f64)
                };
            }
        }
        let rhs: Vec<f64> = (0..(rank * d_out))
            .map(|k| ((k as f64) * 0.13).sin())
            .collect();
        let t0 = Instant::now();
        let x = solve_spd_cholesky_f64(&g, &rhs, rank, d_out).expect("Cholesky SPD solve");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(elapsed_ms < 5.0, "Cholesky 8x8 solve must take < 5 ms, took {elapsed_ms} ms");

        let mut max_res = 0.0f64;
        for i in 0..rank {
            for c in 0..d_out {
                let mut gx = 0.0f64;
                for k in 0..rank {
                    gx += g[i * rank + k] * x[k * d_out + c];
                }
                max_res = max_res.max((gx - rhs[i * d_out + c]).abs());
            }
        }
        assert!(max_res < 1e-11, "FP64 Cholesky residual must be < 1e-11, got {max_res}");

        // Verify closed-form ridge solver nullspace projection + neighbor penalty + Frobenius cap
        let z_pos: Vec<f64> = (0..(n_pos * rank))
            .map(|k| ((k as f64) * 0.37).cos())
            .collect();
        let z_nb: Vec<f64> = (0..(n_nb * rank))
            .map(|k| ((k as f64) * 0.51).sin())
            .collect();
        let delta_h: Vec<f64> = (0..(n_pos * d_out))
            .map(|k| 0.4 * ((k as f64) * 0.19).sin())
            .collect();
        let mut nb_dir = vec![0.0f64; d_out];
        nb_dir[0] = 1.0;
        let u_nb = vec![nb_dir];

        let (mut b_f32, solve_ms) = solve_ridge_lora_b_closed_form_f64(
            &z_pos,
            n_pos,
            &z_nb,
            n_nb,
            &delta_h,
            rank,
            d_out,
            2.0,
            4.0,
            1e-2,
            &u_nb,
        )
        .expect("ridge lora solve");
        assert!(solve_ms < 5.0);
        // Column 0 of `B` must be strictly orthogonal (`0.0`) to `u_nb = e_0`!
        for k in 0..rank {
            assert!(
                b_f32[k * d_out].abs() < 1e-7,
                "Row {k} of B must lie in Null(U_nb^T)"
            );
        }
        let mut a_f32 = vec![0.2f32; 32 * rank];
        let (_, post_frob, _) =
            clamp_lora_frobenius_gram_trace(&mut a_f32, &mut b_f32, 32, rank, d_out, 2.0, 0.15);
        assert!(post_frob <= 0.15 + 1e-4);
    }

    #[test]
    fn test_j_lora_v2_whitebox_anatomy_gates_across_architectures() {
        // 1. Gemma-4-31B (`60L`, `5376H`, Global hubs `l % 6 == 5` `[5,11,17,23,29,35,41,47,53,59]`):
        // SWA layers `[45, 50, 55]` and terminal `59` and `o_proj` (`d_in != H`) MUST score `0.0`!
        let g31_anatomy = WhiteboxModelAnatomy {
            family: ArchFamilyAnatomy::Gemma4Hybrid,
            num_layers: 60,
            hidden_size: 5376,
            layers: (0..60)
                .map(|l| LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: l % 6 == 5,
                    is_kv_consumer: false,
                    is_kv_producer: false,
                })
                .collect(),
        };
        for swa_l in [45usize, 50, 55] {
            let (g, w) =
                compute_g_arch_and_depth_safe(&g31_anatomy, swa_l, "attn.q_proj", 5376, 8192);
            assert_eq!(g * w, 0.0, "Gemma4-31B SWA layer {swa_l} must be strictly excluded");
        }
        let (g_term, w_term) =
            compute_g_arch_and_depth_safe(&g31_anatomy, 59, "attn.q_proj", 5376, 8192);
        assert_eq!(g_term * w_term, 0.0, "Terminal layer L-1=59 must be excluded");
        let (g_wide, _) =
            compute_g_arch_and_depth_safe(&g31_anatomy, 47, "attn.o_proj", 8192, 5376);
        assert_eq!(g_wide, 0.0, "Wide-head o_proj with d_in != H must be excluded from Concept-Init");
        for hub_l in [35usize, 41, 47, 53] {
            let (g, w) =
                compute_g_arch_and_depth_safe(&g31_anatomy, hub_l, "attn.q_proj", 5376, 8192);
            assert!(g * w > 1.0, "Global hub {hub_l} q_proj must score > 1.0");
        }

        // 2. Gemma-4-12B (`48L`, `3840H`): `mid [16..32)` (`17, 23, 29`) suppressed relative to `[35, 41]`!
        let g12_anatomy = WhiteboxModelAnatomy {
            family: ArchFamilyAnatomy::Gemma4Hybrid,
            num_layers: 48,
            hidden_size: 3840,
            layers: (0..48)
                .map(|l| LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: l % 6 == 5,
                    is_kv_consumer: false,
                    is_kv_producer: false,
                })
                .collect(),
        };
        let (_, w_mid29) =
            compute_g_arch_and_depth_safe(&g12_anatomy, 29, "attn.q_proj", 3840, 4096);
        let (_, w_late35) =
            compute_g_arch_and_depth_safe(&g12_anatomy, 35, "attn.q_proj", 3840, 4096);
        assert!(w_late35 > 10.0 * w_mid29, "Gemma4-12B must strongly suppress mid [16..32) vs [35, 41]");

        // 3. Muse-Glimmer-1.5 (`52L`, Global NoPE `(l+1)%4 == 0`): selects `[35, 39, 43, 47]`, rejects SWA & `51`!
        let muse_anatomy = WhiteboxModelAnatomy {
            family: ArchFamilyAnatomy::MuseGlimmerHybrid,
            num_layers: 52,
            hidden_size: 6656,
            layers: (0..52)
                .map(|l| LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: (l + 1) % 4 == 0,
                    is_kv_consumer: false,
                    is_kv_producer: false,
                })
                .collect(),
        };
        for l in [35usize, 39, 43, 47] {
            let (g, w) = compute_g_arch_and_depth_safe(&muse_anatomy, l, "attn.q_proj", 6656, 6656);
            assert!(g * w > 0.9);
        }
        assert_eq!(
            compute_g_arch_and_depth_safe(&muse_anatomy, 36, "attn.q_proj", 6656, 6656).0,
            0.0
        );
        assert_eq!(
            compute_g_arch_and_depth_safe(&muse_anatomy, 51, "attn.q_proj", 6656, 6656).1,
            0.0
        );

        // 4. Qwen4-35B (`40L`, QSA `l%4 == 3`): selects `[23, 27, 31, 35]`, rejects GDN & `39`!
        let qwen4_anatomy = WhiteboxModelAnatomy {
            family: ArchFamilyAnatomy::Qwen4HybridQsa,
            num_layers: 40,
            hidden_size: 2048,
            layers: (0..40)
                .map(|l| LayerAnatomySpec {
                    layer_idx: l,
                    is_global_full_attn: l % 4 == 3,
                    is_kv_consumer: false,
                    is_kv_producer: false,
                })
                .collect(),
        };
        for l in [23usize, 27, 31, 35] {
            let (g, w) =
                compute_g_arch_and_depth_safe(&qwen4_anatomy, l, "attn.q_proj", 2048, 2048);
            assert!(g * w > 0.9);
        }
        assert_eq!(
            compute_g_arch_and_depth_safe(&qwen4_anatomy, 24, "gdn.in_proj_qkv", 2048, 6144).0,
            0.0
        );
        assert_eq!(
            compute_g_arch_and_depth_safe(&qwen4_anatomy, 39, "attn.q_proj", 2048, 2048).1,
            0.0
        );
    }

    #[test]
    fn test_ballpark_and_micro_compute_engine_fermi_and_subvocal_splice() {
        // 1. `log10` Order-of-Magnitude & 2-sig-fig mantissa (`어림셈 / 어림수`)
        let bp = BallparkAndMicroComputeEngine::estimate_value(347.6);
        assert_eq!(bp.sign, 1);
        assert_eq!(bp.exponent_10, 2);
        assert!((bp.mantissa_2sig - 3.5).abs() < 1e-9);
        assert!((bp.approx_value - 350.0).abs() < 1e-6);

        // 2. Unit-scale normalization (`480만 원` == `0.048억 원` == `4,800,000`) & `10x` Fermi Trap detection!
        let krw_man = normalize_unit_scaled_quantity(480.0, "만 원");
        let krw_wrong_eok = normalize_unit_scaled_quantity(480.0, "억 원");
        assert!((krw_man - 4_800_000.0).abs() < 1e-3);
        let verdict_trap =
            BallparkAndMicroComputeEngine::check_fermi_magnitude_gate(krw_wrong_eok, krw_man, 0.301);
        assert!(matches!(
            verdict_trap,
            FermiGateVerdict::OrderOfMagnitudeTrap {
                probable_power_of_10_shift: 4,
                ..
            }
        ));
        // `10x` decimal-shift trap (`34.76` vs `347.6`) caught immediately:
        assert!(matches!(
            BallparkAndMicroComputeEngine::check_fermi_magnitude_gate(34.76, 347.6, 0.301),
            FermiGateVerdict::OrderOfMagnitudeTrap {
                probable_power_of_10_shift: -1,
                ..
            }
        ));
        // Clean ballpark match (`350` vs `347.6`) passes:
        assert!(matches!(
            BallparkAndMicroComputeEngine::check_fermi_magnitude_gate(350.0, 347.6, 0.301),
            FermiGateVerdict::WithinBallpark { .. }
        ));

        // 3. Statutory `min`/`max`/`clamp`/`mod` proviso expression evaluation
        let clamped = BallparkAndMicroComputeEngine::eval_expr("max(min(185 * 2.4, 360), 150)")
            .expect("proviso clamp");
        assert!((clamped - 360.0).abs() < 1e-9);
        let csum =
            BallparkAndMicroComputeEngine::eval_expr("mod(3 * 17 + 5 * 29, 97)").expect("checksum");
        assert!((csum - 2.0).abs() < 1e-9);

        // 4. `< 50 us` Subvocal `[Calc: ... =` splice + automatic Fermi trap counter on bad prior `[Ballpark: ...]`!
        let mut eng = SubvocalMicroComputeEngine::default();
        let thought =
            "[Verified Record | NodeA]: 185.5 * 2.4\n[Scratchpad] [Ballpark: ~4.5e1] [Calc: 185.5 * 2.4 =";
        let (new_cur, splice, exact, us) =
            BallparkAndMicroComputeEngine::intercept_subvocal_thought_tail(&mut eng, thought, 0)
                .expect("must intercept [Calc: ... =");
        assert_eq!(new_cur, thought.len());
        assert!((exact - 445.2).abs() < 1e-9);
        assert!(splice.starts_with(" 445.2 (") && splice.ends_with(']'));
        assert_eq!(eng.splices_applied, 1);
        assert_eq!(
            eng.fermi_traps_caught, 1,
            "Must catch the 10x ballpark underestimate ~4.5e1 vs 445.2!"
        );
        assert!(
            us < 500.0,
            "Subvocal splice took {us:.2} us (expected microseconds)"
        );
    }
}
