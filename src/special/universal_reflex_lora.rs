// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Cross-Architecture Cached-Trunk Shallow `ReflexLoRA` Engine (`universal_reflex_lora.rs`).
//!
//! Generalizes non-destructive (`0` bytes modified in source checkpoints) Shallow Reflex LoRA
//! training, `< 1 us` hot-swapping, and dual `.safetensors` (`mlx-lm`/`mlxcel` + HuggingFace
//! `PEFT` BF16) export across heterogeneous decoder architectures and native thought-boundary
//! protocols:
//! - `Qwen3` (`0.6B`), `Kanana-2-O` (`1.3B`), `Qwen4` (`35B-A3B` `30 GDN + 10 QSA + 256E MoE`):
//!   `<|im_start|>assistant\n<think>` .. `</think>`
//! - `Gemma-4` (`E2B`, `E4B`, `12B` KV-Hub & Dense):
//!   `<|turn>model\n<|channel>thought\n` .. `<channel|>`
//! - `Inkling-2-Mini` (`24L -> 48-Visit` `[L6..17]x3` Looped `128E` MoE, postlude `[L20..23]`):
//!   `<|message_model|><|content_thinking|>` .. `<|end_message|><|message_model|><|content_text|>`
//! - `Muse-Glimmer-1.5-30B` (`52L` `39 SWA + 13 NoPE` Dense):
//!   `<|start|>assistant to=self<|message|>` .. `<|eom|><|start|>assistant to=user<|message|>`
//!
//! Supports three hot-swappable cartridge families on the same frozen base model:
//! 1. **`ComputeReflex`**: `0`-prompt `<think>` `VirtualPyVm + kb("...")` REPL + `1`-token fast-path
//!    passthrough on general Q&A and code-authoring queries.
//! 2. **`JevReflex`**: `1`-forward-pass, `0`-thought-token `System-One` Typed Decision API
//!    (`emb-jev` / `hearim` `noul` NLI, `List.Perm` word-order/polarity `choice`, and composite
//!    `state -> choice` evaluation on unseen schemas).
//! 3. **`ModerationReflex`**: `1`-forward-pass, `0`-thought-token structured `/v1/moderations`
//!    policy & enterprise guardrail API (`0=ALLOW` including benign technical/audit traps vs.
//!    `1..4` policy violation classes with calibrated `1 - P("0")` risk score).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail};
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::runtime_lora::{
    AutoClaimedLoraTarget, SharedLoraScale, TracedLoraThetaGuard, stage_auto_traced_builder,
    take_auto_traced_claimed,
};
use mlxcel_core::{MlxArray, UniquePtr};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::gemma4::{Gemma4CachedTrunk, Gemma4TextModel};
use crate::tokenizer::MlxcelTokenizer;

use super::gemma4_ngram_ple::extract_gemma4_wrapper;

pub(crate) fn extract_gemma4_text_model(
    model: &LoadedModel,
) -> Result<(&Gemma4TextModel, Option<f32>)> {
    let w = extract_gemma4_wrapper(model)
        .ok_or_else(|| anyhow::anyhow!("LoadedModel is not a Gemma-4 variant"))?;
    Ok((w.inner_text_model(), w.final_logit_softcapping()))
}

pub(crate) fn extract_qwen35_text_model(model: &LoadedModel) -> Option<&crate::models::Qwen35Model> {
    match model {
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => Some(m),
        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => Some(&v.text_model),
        _ => None,
    }
}
use super::ple_trainer::AutogradGuard;
use super::thought_boundary_drafter::{
    ThinDraftEntitySpec, ThinDraftKnowledgeIndex, check_visible_output_clean,
};
use super::virtual_python_vm::VirtualPyVm;

/// Native reasoning-to-output boundary protocol for each model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReflexBoundaryProtocol {
    QwenKananaThink,
    Gemma4Channel,
    Inkling2Content,
    Muse15Recipient,
}

impl ReflexBoundaryProtocol {
    pub fn name(self) -> &'static str {
        match self {
            Self::QwenKananaThink => "qwen_kanana_think",
            Self::Gemma4Channel => "gemma4_channel",
            Self::Inkling2Content => "inkling2_content",
            Self::Muse15Recipient => "muse15_recipient",
        }
    }

    /// Pure `0`-system-prompt user turn ending right at the thought-vs-output decision point.
    pub fn render_zero_prompt_prefix(self, user_prompt: &str) -> String {
        let u = user_prompt.trim();
        match self {
            Self::QwenKananaThink => {
                format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>")
            }
            Self::Gemma4Channel => {
                format!("<bos><|turn>user\n{u}<turn|>\n<|turn>model\n<|channel>thought\n")
            }
            Self::Inkling2Content => format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>{u}<|end_message|><|message_model|>"
            ),
            Self::Muse15Recipient => {
                format!("<|begin_of_text|><|start|>user<|message|>{u}<|eot|><|start|>assistant")
            }
        }
    }

    /// Prefix used to harvest `0`-thought greedy passthrough retain completions from the unmodified base model.
    pub fn render_forced_passthrough_prefix(self, user_prompt: &str) -> String {
        let u = user_prompt.trim();
        match self {
            Self::QwenKananaThink => {
                format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think></think>\n")
            }
            Self::Gemma4Channel => {
                format!("<bos><|turn>user\n{u}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
            }
            Self::Inkling2Content => format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>{u}<|end_message|><|message_model|><|content_text|>"
            ),
            Self::Muse15Recipient => format!(
                "<|begin_of_text|><|start|>user<|message|>{u}<|eot|><|start|>assistant to=user<|message|>"
            ),
        }
    }

    pub fn turn_end_tag(self) -> &'static str {
        match self {
            Self::QwenKananaThink => "<|im_end|>",
            Self::Gemma4Channel => "<turn|>",
            Self::Inkling2Content => "<|end_message|><|content_model_end_sampling|>",
            Self::Muse15Recipient => "<|eot|>",
        }
    }

    pub fn stop_strings(self) -> &'static [&'static str] {
        match self {
            Self::QwenKananaThink => &["<|im_end|>", "<|endoftext|>"],
            Self::Gemma4Channel => &["<turn|>", "<eos>", "<end_of_turn>"],
            Self::Inkling2Content => &["<|content_model_end_sampling|>"],
            Self::Muse15Recipient => &["<|eot|>", "<|end_of_text|>"],
        }
    }

    pub fn render_1block_repl_segments(
        self,
        user_prompt: &str,
        code: &str,
        vm_stdout: &str,
        final_ans: &str,
    ) -> Vec<(String, bool)> {
        let prefix = self.render_zero_prompt_prefix(user_prompt);
        let end = self.turn_end_tag();
        match self {
            Self::QwenKananaThink => vec![
                (prefix, false),
                (format!("\n```python\n{code}\n```"), true),
                (format!("\n```output\n{vm_stdout}\n```\n"), false),
                (format!("</think>\n{final_ans}{end}"), true),
            ],
            Self::Gemma4Channel => vec![
                (prefix, false),
                (format!("```python\n{code}\n```"), true),
                (format!("\n```output\n{vm_stdout}\n```\n"), false),
                (format!("<channel|>{final_ans}{end}"), true),
            ],
            Self::Inkling2Content => vec![
                (prefix, false),
                (format!("<|content_thinking|>```python\n{code}\n```"), true),
                (format!("\n```output\n{vm_stdout}\n```\n"), false),
                (
                    format!("<|end_message|><|message_model|><|content_text|>{final_ans}{end}"),
                    true,
                ),
            ],
            Self::Muse15Recipient => vec![
                (prefix, false),
                (format!(" to=self<|message|>```python\n{code}\n```"), true),
                (format!("\n```output\n{vm_stdout}\n```\n"), false),
                (
                    format!("<|eom|><|start|>assistant to=user<|message|>{final_ans}{end}"),
                    true,
                ),
            ],
        }
    }

    pub fn render_2block_repl_segments(
        self,
        user_prompt: &str,
        code1: &str,
        out1: &str,
        code2: &str,
        out2: &str,
        final_ans: &str,
    ) -> Vec<(String, bool)> {
        let prefix = self.render_zero_prompt_prefix(user_prompt);
        let end = self.turn_end_tag();
        match self {
            Self::QwenKananaThink => vec![
                (prefix, false),
                (format!("\n```python\n{code1}\n```"), true),
                (format!("\n```output\n{out1}\n```\n"), false),
                (format!("```python\n{code2}\n```"), true),
                (format!("\n```output\n{out2}\n```\n"), false),
                (format!("</think>\n{final_ans}{end}"), true),
            ],
            Self::Gemma4Channel => vec![
                (prefix, false),
                (format!("```python\n{code1}\n```"), true),
                (format!("\n```output\n{out1}\n```\n"), false),
                (format!("```python\n{code2}\n```"), true),
                (format!("\n```output\n{out2}\n```\n"), false),
                (format!("<channel|>{final_ans}{end}"), true),
            ],
            Self::Inkling2Content => vec![
                (prefix, false),
                (format!("<|content_thinking|>```python\n{code1}\n```"), true),
                (format!("\n```output\n{out1}\n```\n"), false),
                (format!("```python\n{code2}\n```"), true),
                (format!("\n```output\n{out2}\n```\n"), false),
                (
                    format!("<|end_message|><|message_model|><|content_text|>{final_ans}{end}"),
                    true,
                ),
            ],
            Self::Muse15Recipient => vec![
                (prefix, false),
                (format!(" to=self<|message|>```python\n{code1}\n```"), true),
                (format!("\n```output\n{out1}\n```\n"), false),
                (format!("```python\n{code2}\n```"), true),
                (format!("\n```output\n{out2}\n```\n"), false),
                (
                    format!("<|eom|><|start|>assistant to=user<|message|>{final_ans}{end}"),
                    true,
                ),
            ],
        }
    }

    pub fn render_passthrough_segments(
        self,
        user_prompt: &str,
        visible_reply: &str,
    ) -> Vec<(String, bool)> {
        let prefix = self.render_zero_prompt_prefix(user_prompt);
        let end = self.turn_end_tag();
        let vis = visible_reply.trim();
        let close_and_vis = match self {
            Self::QwenKananaThink => format!("</think>\n{vis}{end}"),
            Self::Gemma4Channel => format!("<channel|>{vis}{end}"),
            Self::Inkling2Content => format!("<|content_text|>{vis}{end}"),
            Self::Muse15Recipient => format!(" to=user<|message|>{vis}{end}"),
        };
        vec![(prefix, false), (close_and_vis, true)]
    }

    pub fn thought_close_marker(self) -> &'static str {
        match self {
            Self::QwenKananaThink => "</think>",
            Self::Gemma4Channel => "<channel|>",
            Self::Inkling2Content => "<|content_text|>",
            Self::Muse15Recipient => "to=user<|message|>",
        }
    }

    pub fn forced_thought_close_splice(self) -> &'static str {
        match self {
            Self::QwenKananaThink => "\n</think>\n",
            Self::Gemma4Channel => "\n<channel|>",
            Self::Inkling2Content => "<|end_message|><|message_model|><|content_text|>",
            Self::Muse15Recipient => "<|eom|><|start|>assistant to=user<|message|>",
        }
    }

    pub fn split_thought_and_visible(self, generated: &str) -> (String, String) {
        let mut cleaned = generated.to_string();
        for st in self.stop_strings() {
            if let Some((before, _)) = cleaned.split_once(st) {
                cleaned = before.to_string();
            }
        }
        cleaned = cleaned.trim_end_matches("<|end_message|>").to_string();
        match self {
            Self::QwenKananaThink => {
                if let Some((th, vis)) = cleaned.split_once("</think>") {
                    (th.trim().to_string(), vis.trim().to_string())
                } else {
                    (String::new(), cleaned.trim().to_string())
                }
            }
            Self::Gemma4Channel => {
                if let Some((th, vis)) = cleaned.split_once("<channel|>") {
                    (th.trim().to_string(), vis.trim().to_string())
                } else {
                    (String::new(), cleaned.trim().to_string())
                }
            }
            Self::Inkling2Content => {
                if let Some((th, vis)) = cleaned.split_once("<|content_text|>") {
                    let th_clean = th
                        .trim_start_matches("<|content_thinking|>")
                        .trim_end_matches("<|message_model|>")
                        .trim_end_matches("<|end_message|>")
                        .trim()
                        .to_string();
                    (th_clean, vis.trim().to_string())
                } else {
                    (String::new(), cleaned.trim().to_string())
                }
            }
            Self::Muse15Recipient => {
                if let Some((th, vis)) = cleaned.split_once("to=user<|message|>") {
                    let th_clean = th
                        .trim_start_matches("to=self<|message|>")
                        .trim_start_matches(" to=self<|message|>")
                        .trim_end_matches("<|start|>assistant ")
                        .trim_end_matches("<|start|>assistant")
                        .trim_end_matches("<|eom|>")
                        .trim()
                        .to_string();
                    (th_clean, vis.trim().to_string())
                } else {
                    (String::new(), cleaned.trim().to_string())
                }
            }
        }
    }
}

/// Adaptation locus specifying which physical layers and projection sub-modules
/// are adapted by the Shallow LoRA (`0` `lm_head` parameters across all loci so
/// tied-embedding and untied-head models share an identical ultra-compact footprint).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoraAdaptationLocus {
    /// `2` interior semantic/rerank layers `[~0.55L, ~0.62L]` (`attn + mlp`, `0` `lm_head`).
    MidCore2NoHead,
    /// Single final decoder block `[L - 1]` (`attn + mlp`, `0` `lm_head`).
    Top1AttnMlpNoHead,
    /// Top `4` decoder blocks `[L - 4 .. L - 1]`, attention projections (`q/k/v/o_proj`) only.
    Top4AttnOnlyNoHead,
    /// Top `4` decoder blocks `[L - 4 .. L - 1]`, attention + dense/shared MLP (`0` `lm_head`).
    Top4AttnMlpNoHead,
}

impl LoraAdaptationLocus {
    pub fn name(self) -> &'static str {
        match self {
            Self::MidCore2NoHead => "L0_mid_core2_attn_mlp_nohead",
            Self::Top1AttnMlpNoHead => "L1_top1_attn_mlp_nohead",
            Self::Top4AttnOnlyNoHead => "L2_top4_attn_only_nohead",
            Self::Top4AttnMlpNoHead => "L3_top4_attn_mlp_nohead",
        }
    }

    /// Returns `(split_layer_or_visit, adapted_physical_layers)` for a model with `num_phys_layers`
    /// (for `Inkling-2-Mini` `24L -> 48` visits, postlude layers `20..23` correspond to visits `44..47`).
    pub fn layers_for_depth(self, num_phys_layers: usize, is_inkling_looped: bool) -> (usize, Vec<usize>) {
        if is_inkling_looped {
            // `Inkling-2-Mini`: `24` physical layers, postlude is `18..24` (`visits 42..48`)
            return match self {
                Self::Top1AttnMlpNoHead => (47, vec![23]),
                Self::Top4AttnOnlyNoHead | Self::Top4AttnMlpNoHead => (44, vec![20, 21, 22, 23]),
                Self::MidCore2NoHead => (42, vec![18, 19]),
            };
        }
        let l = num_phys_layers;
        match self {
            Self::MidCore2NoHead => {
                let m0 = ((l * 55) / 100).min(l.saturating_sub(3));
                let m1 = (m0 + 2).min(l.saturating_sub(1));
                (m0, vec![m0, m1])
            }
            Self::Top1AttnMlpNoHead => {
                let s = l.saturating_sub(1);
                (s, vec![s])
            }
            Self::Top4AttnOnlyNoHead | Self::Top4AttnMlpNoHead => {
                let s = l.saturating_sub(4);
                (s, (s..l).collect())
            }
        }
    }

    pub fn matches_prefix(self, prefix: &str, adapted_phys_layers: &[usize]) -> bool {
        if prefix.contains("visual")
            || prefix.contains("vision")
            || prefix.contains("audio")
            || prefix.contains("per_layer")
            || prefix.contains("experts.")
            || prefix.contains("switch_mlp")
        {
            return false;
        }
        // Extract `.layers.<idx>.`
        let Some(after_layers) = prefix.split(".layers.").nth(1).or_else(|| {
            prefix.strip_prefix("layers.")
        }) else {
            return false;
        };
        let Some((idx_str, rest)) = after_layers.split_once('.') else {
            return false;
        };
        let Ok(layer_idx) = idx_str.parse::<usize>() else {
            return false;
        };
        if !adapted_phys_layers.contains(&layer_idx) {
            return false;
        }
        let is_attn = matches!(
            rest,
            "self_attn.q_proj"
                | "self_attn.k_proj"
                | "self_attn.v_proj"
                | "self_attn.o_proj"
                | "self_attn.gate_proj"
                | "linear_attn.in_proj_qkv"
                | "linear_attn.in_proj_z"
                | "linear_attn.out_proj"
        );
        let is_mlp = matches!(
            rest,
            "mlp.gate_proj"
                | "mlp.up_proj"
                | "mlp.down_proj"
                | "mlp.shared_expert.gate_proj"
                | "mlp.shared_expert.up_proj"
                | "mlp.shared_expert.down_proj"
        );
        match self {
            Self::Top4AttnOnlyNoHead => is_attn,
            Self::MidCore2NoHead | Self::Top1AttnMlpNoHead | Self::Top4AttnMlpNoHead => {
                is_attn || is_mlp
            }
        }
    }
}

/// Snapshot of a source model directory's file sizes and modification timestamps
/// to guarantee `0` bytes modified on any original checkpoint.
pub type SourceDirSnapshot = BTreeMap<String, (u64, SystemTime)>;

pub fn snapshot_source_model_dir(model_dir: &Path) -> Result<SourceDirSnapshot> {
    let canon = std::fs::canonicalize(model_dir)
        .with_context(|| format!("canonicalize {}", model_dir.display()))?;
    let mut map = BTreeMap::new();
    for ent in std::fs::read_dir(&canon)? {
        let ent = ent?;
        let meta = ent.metadata()?;
        if meta.is_file() {
            map.insert(
                ent.file_name().to_string_lossy().to_string(),
                (meta.len(), meta.modified().unwrap_or(SystemTime::UNIX_EPOCH)),
            );
        }
    }
    Ok(map)
}

pub fn verify_source_model_untouched(model_dir: &Path, before: &SourceDirSnapshot) -> Result<bool> {
    let after = snapshot_source_model_dir(model_dir)?;
    if &after != before {
        bail!("Source model directory {} metadata changed!", model_dir.display());
    }
    Ok(true)
}

/// Inspects `config.json` to read `(num_hidden_layers, is_inkling_looped)` before loading weights.
pub fn inspect_checkpoint_depth(model_dir: &Path) -> Result<(usize, bool, String)> {
    let cfg_bytes = std::fs::read(model_dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", model_dir.display()))?;
    let val: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    let model_type = val
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let tc = val.get("text_config").unwrap_or(&val);
    let num_layers = tc
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow::anyhow!("missing num_hidden_layers in {}", model_dir.display()))?
        as usize;
    let is_inkling = model_type.contains("inkling2") || tc.get("loop_config").is_some();
    Ok((num_layers, is_inkling, model_type))
}

/// Loads `model_dir` strictly read-only while auto-claiming all linear modules matching
/// `union_layers` (supporting single-load multi-locus and multi-cartridge training & hot-swap!).
pub fn load_readonly_model_with_auto_lora(
    model_dir: &Path,
    rank: usize,
    lora_alpha: f32,
    union_phys_layers: Vec<usize>,
    attn_only: bool,
) -> Result<(
    LoadedModel,
    MlxcelTokenizer,
    SharedLoraScale,
    Vec<AutoClaimedLoraTarget>,
    usize,
)> {
    let handle = SharedLoraScale::new(0.0);
    let base_scale = lora_alpha / (rank as f32);
    let locus_pred = if attn_only {
        LoraAdaptationLocus::Top4AttnOnlyNoHead
    } else {
        LoraAdaptationLocus::Top4AttnMlpNoHead
    };
    stage_auto_traced_builder(rank, base_scale, handle.clone(), move |prefix| {
        locus_pred.matches_prefix(prefix, &union_phys_layers)
    });
    let (model, tokenizer) = crate::load_model(model_dir)?;
    let (claimed, total_params) = take_auto_traced_claimed();
    if claimed.is_empty() {
        bail!("0 LoRA linear projections claimed on {}", model_dir.display());
    }
    Ok((model, tokenizer, handle, claimed, total_params))
}

pub fn init_zero_b_theta_for_active_targets(
    all_targets: &[AutoClaimedLoraTarget],
    total_params: usize,
    active_mask: &[bool],
    seed: u64,
) -> Vec<f32> {
    let mut flat = vec![0.0f32; total_params];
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
    for (t, &is_active) in all_targets.iter().zip(active_mask.iter()) {
        if !is_active {
            continue;
        }
        let std = 1.0f32 / (t.in_features as f32).sqrt();
        let a_len = t.in_features * t.rank;
        for k in 0..a_len {
            flat[t.a_offset + k] = next_norm() * std;
        }
    }
    flat
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round_bias = 0x0000_7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

fn write_safetensors_raw(
    out_path: &Path,
    tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)],
) -> Result<()> {
    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".to_string(), serde_json::Value::String("mlx".to_string()));
    header_map.insert("__metadata__".to_string(), serde_json::Value::Object(meta));
    let mut offset = 0usize;
    for (name, dt, shape, raw) in tensors {
        let start = offset;
        let end = start + raw.len();
        offset = end;
        let mut e = serde_json::Map::new();
        e.insert("dtype".to_string(), serde_json::Value::String((*dt).to_string()));
        e.insert(
            "shape".to_string(),
            serde_json::Value::Array(
                shape
                    .iter()
                    .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                    .collect(),
            ),
        );
        e.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(start)),
                serde_json::Value::Number(serde_json::Number::from(end)),
            ]),
        );
        header_map.insert(name.clone(), serde_json::Value::Object(e));
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut buf = Vec::with_capacity(8 + header_bytes.len() + offset);
    buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header_bytes);
    for (_, _, _, raw) in tensors {
        buf.extend_from_slice(raw);
    }
    std::fs::write(out_path, buf)?;
    Ok(())
}

/// Exports active targets into dual `mlx/adapters.safetensors` (`F32`) and
/// `peft/adapter_model.safetensors` (`BF16`) cartridges under `cartridge_root_dir`.
pub fn export_universal_dual_cartridge(
    cartridge_root_dir: &Path,
    base_model_id: &str,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    theta: &[f32],
    rank: usize,
    lora_alpha: f32,
    steps: usize,
) -> Result<(PathBuf, PathBuf, usize)> {
    let mlx_dir = cartridge_root_dir.join("mlx");
    let peft_dir = cartridge_root_dir.join("peft");
    std::fs::create_dir_all(&mlx_dir)?;
    std::fs::create_dir_all(&peft_dir)?;

    let mut mlx_tensors = Vec::new();
    let mut peft_tensors = Vec::new();
    let mut active_params = 0usize;

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        let a_slice = &theta[t.a_offset..t.a_offset + t.in_features * t.rank];
        let b_slice = &theta[t.b_offset..t.b_offset + t.rank * t.out_features];
        active_params += a_slice.len() + b_slice.len();

        let mut a_f32 = Vec::with_capacity(a_slice.len() * 4);
        for &v in a_slice {
            a_f32.extend_from_slice(&v.to_le_bytes());
        }
        let mut b_f32 = Vec::with_capacity(b_slice.len() * 4);
        for &v in b_slice {
            b_f32.extend_from_slice(&v.to_le_bytes());
        }
        mlx_tensors.push((
            format!("{}.lora_a", t.prefix),
            "F32",
            vec![t.in_features, t.rank],
            a_f32,
        ));
        mlx_tensors.push((
            format!("{}.lora_b", t.prefix),
            "F32",
            vec![t.rank, t.out_features],
            b_f32,
        ));

        let mut a_bf16 = Vec::with_capacity(a_slice.len() * 2);
        for r in 0..t.rank {
            for inf in 0..t.in_features {
                a_bf16.extend_from_slice(&f32_to_bf16_bits(a_slice[inf * t.rank + r]).to_le_bytes());
            }
        }
        let mut b_bf16 = Vec::with_capacity(b_slice.len() * 2);
        for outf in 0..t.out_features {
            for r in 0..t.rank {
                b_bf16.extend_from_slice(
                    &f32_to_bf16_bits(b_slice[r * t.out_features + outf]).to_le_bytes(),
                );
            }
        }
        peft_tensors.push((
            format!("base_model.model.{}.lora_A.weight", t.prefix),
            "BF16",
            vec![t.rank, t.in_features],
            a_bf16,
        ));
        peft_tensors.push((
            format!("base_model.model.{}.lora_B.weight", t.prefix),
            "BF16",
            vec![t.out_features, t.rank],
            b_bf16,
        ));
    }

    write_safetensors_raw(&mlx_dir.join("adapters.safetensors"), &mlx_tensors)?;
    write_safetensors_raw(&peft_dir.join("adapter_model.safetensors"), &peft_tensors)?;

    let mlx_cfg = serde_json::json!({
        "fine_tune_type": "lora",
        "model": base_model_id,
        "iters": steps,
        "lora_parameters": {
            "rank": rank,
            "lora_alpha": lora_alpha,
            "scale": lora_alpha / (rank as f32),
            "dropout": 0.0
        }
    });
    std::fs::write(
        mlx_dir.join("adapter_config.json"),
        serde_json::to_string_pretty(&mlx_cfg)?,
    )?;

    let peft_cfg = serde_json::json!({
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "inference_mode": true,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "task_type": "CAUSAL_LM"
    });
    std::fs::write(
        peft_dir.join("adapter_config.json"),
        serde_json::to_string_pretty(&peft_cfg)?,
    )?;

    Ok((mlx_dir, peft_dir, active_params * 2))
}

// =============================================================================
// Universal Cached-Trunk Prefix / Suffix Forward & Masked Token Cross-Entropy
// =============================================================================

pub struct SegmentedTrajectory {
    pub segments: Vec<(String, bool)>,
    pub kind: &'static str,
}

pub struct EncodedTrajectory {
    pub kind: &'static str,
    pub token_ids: Vec<i32>,
    pub sup_input_positions: Vec<usize>,
}

pub fn encode_trajectory(
    tokenizer: &MlxcelTokenizer,
    ex: &SegmentedTrajectory,
) -> Result<EncodedTrajectory> {
    let mut running = String::new();
    let mut prev_len = 0usize;
    let mut sup_flags: Vec<bool> = Vec::new();
    for (seg, sup) in &ex.segments {
        running.push_str(seg);
        let ids = tokenizer.encode(&running, false)?;
        let cur = ids.len();
        if cur > prev_len {
            sup_flags.resize(cur, *sup);
            prev_len = cur;
        }
    }
    let token_ids: Vec<i32> = tokenizer
        .encode(&running, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    if token_ids.len() < 4 {
        bail!("encoded trajectory too short");
    }
    let mut sup_pos = Vec::new();
    for tgt_idx in 1..token_ids.len() {
        if *sup_flags.get(tgt_idx).unwrap_or(&false) {
            sup_pos.push(tgt_idx - 1);
        }
    }
    if sup_pos.is_empty() {
        bail!("trajectory has 0 supervised tokens");
    }
    Ok(EncodedTrajectory {
        kind: ex.kind,
        token_ids,
        sup_input_positions: sup_pos,
    })
}

pub(crate) enum UniversalPrefixSnapshot {
    DenseHidden {
        split_layer: usize,
        h_prefix: UniquePtr<MlxArray>,
    },
    Gemma4Trunk(Gemma4CachedTrunk),
    Inkling2Postlude {
        split_visit: usize,
        x_prefix: UniquePtr<MlxArray>,
        blocks_prefix: Vec<UniquePtr<MlxArray>>,
    },
    Qwen4Streams {
        split_layer: usize,
        streams: UniquePtr<MlxArray>,
        host_tokens: Option<Vec<Vec<i64>>>,
    },
}

pub(crate) struct ActiveSubVocabCache {
    pub(crate) subvocab_ids: Vec<i32>,
    pub(crate) w_sub_t: UniquePtr<MlxArray>, // `[H, V_sub]` F32
    pub(crate) ctrl_sub_cols: Vec<i32>,      // indices inside `0..V_sub` for `|S_ctrl|` control tokens
    pub(crate) ctrl_raw_ids: Vec<i32>,       // raw vocab IDs for `|S_ctrl|` control tokens
    pub(crate) hidden_size: usize,
}

pub struct TrainedSparseSubVocabAdapter {
    pub ctrl_raw_ids: Vec<i32>,
    pub hidden_size: usize,
    pub delta_w_ctrl: Vec<f32>, // `[|S_ctrl| * H]` row-major `[k, h]`
}

impl TrainedSparseSubVocabAdapter {
    pub fn apply_to_last_logits_vec(&self, logits_vec: &mut [f32], final_norm_row: &[f32]) {
        if final_norm_row.len() != self.hidden_size {
            return;
        }
        for (k, &tid) in self.ctrl_raw_ids.iter().enumerate() {
            let tid_u = tid as usize;
            if tid_u < logits_vec.len() {
                let row = &self.delta_w_ctrl[k * self.hidden_size..(k + 1) * self.hidden_size];
                let dot: f32 = row
                    .iter()
                    .zip(final_norm_row.iter())
                    .map(|(&w, &h)| w * h)
                    .sum();
                logits_vec[tid_u] += dot;
            }
        }
    }
}

thread_local! {
    static ACTIVE_SPARSE_SUBVOCAB_INFER: std::cell::RefCell<Option<Arc<TrainedSparseSubVocabAdapter>>> =
        const { std::cell::RefCell::new(None) };
}

pub struct SparseSubVocabInferGuard {
    prev: Option<Arc<TrainedSparseSubVocabAdapter>>,
}

impl Drop for SparseSubVocabInferGuard {
    fn drop(&mut self) {
        let had_prev = self.prev.is_some();
        ACTIVE_SPARSE_SUBVOCAB_INFER.with(|c| {
            *c.borrow_mut() = self.prev.take();
        });
        if !had_prev {
            crate::special::layer_embed::set_last_final_norm_tap(false);
        }
    }
}

pub fn enter_sparse_subvocab_inference(
    adapter: Option<Arc<TrainedSparseSubVocabAdapter>>,
) -> SparseSubVocabInferGuard {
    if adapter.is_some() {
        crate::special::layer_embed::set_last_final_norm_tap(true);
    }
    let prev = ACTIVE_SPARSE_SUBVOCAB_INFER.with(|c| std::mem::replace(&mut *c.borrow_mut(), adapter));
    SparseSubVocabInferGuard { prev }
}

/// Collects `|S_ctrl| <= 96` specific control, boundary, Python-REPL, and typed-API label tokens.
pub fn collect_control_and_concept_vocab_ids(
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
) -> Vec<i32> {
    let mut set = std::collections::BTreeSet::new();
    let probes = [
        protocol.thought_close_marker(),
        protocol.turn_end_tag(),
        "</think>",
        "<channel|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "<|eom|>",
        " to=user",
        " to=self",
        "<|message|>",
        "```python",
        "\n```python\n",
        "```",
        "python",
        "print(",
        "print",
        "kb(",
        "kb",
        "pow(",
        "is_prime",
        "integrate",
        "import math",
        "range(",
        "sum(",
        "len(",
        "round(",
        "A",
        "B",
        "C",
        "D",
        "0",
        "1",
        "2",
        "3",
        "4",
        "\n",
    ];
    for p in probes {
        if let Ok(ids) = tokenizer.encode(p, false) {
            for id in ids.into_iter().take(4) {
                set.insert(id as i32);
                if set.len() >= 88 {
                    break;
                }
            }
        }
        if set.len() >= 88 {
            break;
        }
    }
    set.into_iter().collect()
}

pub(crate) struct CachedUniversalExample {
    pub(crate) snapshot: UniversalPrefixSnapshot,
    pub(crate) sup_pos_arr: UniquePtr<MlxArray>,
    pub(crate) tgt_col_arr: UniquePtr<MlxArray>,
    pub(crate) tgt_sub_col_arr: Option<UniquePtr<MlxArray>>,
    pub(crate) n_sup: i32,
}

pub(crate) fn build_cached_example(
    model: &LoadedModel,
    ex: &EncodedTrajectory,
    split_layer_or_visit: usize,
) -> Result<CachedUniversalExample> {
    let seq_len = ex.token_ids.len() as i32;
    let in_arr = mlxcel_core::from_slice_i32(&ex.token_ids, &[1, seq_len]);
    let snapshot = match model {
        LoadedModel::Qwen3(q3) => UniversalPrefixSnapshot::DenseHidden {
            split_layer: split_layer_or_visit,
            h_prefix: q3.forward_prefix_frozen(&in_arr, split_layer_or_visit),
        },
        LoadedModel::Kanana2O(k2) => UniversalPrefixSnapshot::DenseHidden {
            split_layer: split_layer_or_visit,
            h_prefix: k2
                .inner_text_model()
                .forward_prefix_frozen(&in_arr, split_layer_or_visit),
        },
        LoadedModel::MuseGlimmer(mg) => UniversalPrefixSnapshot::DenseHidden {
            split_layer: split_layer_or_visit,
            h_prefix: mg
                .inner_text_model()
                .forward_prefix_frozen(&in_arr, split_layer_or_visit),
        },
        LoadedModel::MuseGlimmerVLM(vlm) => UniversalPrefixSnapshot::DenseHidden {
            split_layer: split_layer_or_visit,
            h_prefix: vlm
                .text
                .inner_text_model()
                .forward_prefix_frozen(&in_arr, split_layer_or_visit),
        },
        LoadedModel::Inkling2VLM(vlm) => {
            let (x_p, blks) = vlm
                .text
                .forward_postlude_prefix_frozen(&in_arr, split_layer_or_visit);
            UniversalPrefixSnapshot::Inkling2Postlude {
                split_visit: split_layer_or_visit,
                x_prefix: x_p,
                blocks_prefix: blks,
            }
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let (streams, host_tokens) = vlm
                .text_model
                .forward_prefix_streams_frozen(&in_arr, split_layer_or_visit);
            UniversalPrefixSnapshot::Qwen4Streams {
                split_layer: split_layer_or_visit,
                streams,
                host_tokens,
            }
        }
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            let (tm, _) = extract_gemma4_text_model(model)?;
            UniversalPrefixSnapshot::Gemma4Trunk(
                tm.precompute_trunk_for_ngram_graft(&in_arr, split_layer_or_visit),
            )
        }
        _ if extract_qwen35_text_model(model).is_some() => {
            let tm = extract_qwen35_text_model(model).unwrap();
            UniversalPrefixSnapshot::DenseHidden {
                split_layer: split_layer_or_visit,
                h_prefix: tm.forward_prefix_frozen(&in_arr, split_layer_or_visit),
            }
        }
        _ => bail!("Unsupported LoadedModel variant for UniversalReflexLoRA cached trunk"),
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

    Ok(CachedUniversalExample {
        snapshot,
        sup_pos_arr,
        tgt_col_arr,
        tgt_sub_col_arr: None,
        n_sup,
    })
}

fn build_active_subvocab_cache_for_examples(
    model: &LoadedModel,
    trajectories: &[EncodedTrajectory],
    cached: &mut [CachedUniversalExample],
    ctrl_raw_ids: &[i32],
) -> Option<ActiveSubVocabCache> {
    if matches!(model, LoadedModel::Inkling2VLM(_)) {
        return None;
    }
    let mut vset = std::collections::BTreeSet::new();
    for &cid in ctrl_raw_ids {
        vset.insert(cid);
    }
    for ex in trajectories {
        for &t in &ex.token_ids {
            vset.insert(t);
        }
    }
    for low_id in 0..256i32 {
        vset.insert(low_id);
    }

    let (w_sub_t, subvocab_ids, hidden_size) = match model {
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            let (tm, _) = extract_gemma4_text_model(model).ok()?;
            for s in (0..262_144i32).step_by(96) {
                vset.insert(s);
            }
            // Include Gemma-4 multimodal control tokens (`<boi>`, `<eoi>`, `<image>`, `<audio>`) in denominator!
            for sp_id in (255_990..256_020).chain(258_875..258_900) {
                vset.insert(sp_id);
            }
            let sub_ids: Vec<i32> = vset.into_iter().filter(|&x| x >= 0 && x < 262_144).collect();
            let wt = tm.build_subvocab_head_weight_t(&sub_ids);
            let h = mlxcel_core::array_shape(&wt)[0] as usize;
            (wt, sub_ids, h)
        }
        LoadedModel::MuseGlimmer(mg) => {
            let inner = mg.inner_text_model();
            for s in (0..128_256i32).step_by(384) {
                vset.insert(s);
            }
            let sub_ids: Vec<i32> = vset.into_iter().collect();
            let wt = inner.build_subvocab_head_weight_t(&sub_ids);
            let h = mlxcel_core::array_shape(&wt)[0] as usize;
            (wt, sub_ids, h)
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            let inner = vlm.text.inner_text_model();
            for s in (0..128_256i32).step_by(384) {
                vset.insert(s);
            }
            let sub_ids: Vec<i32> = vset.into_iter().collect();
            let wt = inner.build_subvocab_head_weight_t(&sub_ids);
            let h = mlxcel_core::array_shape(&wt)[0] as usize;
            (wt, sub_ids, h)
        }
        LoadedModel::Qwen3(q3) => {
            // Infer `H` and `V` via dummy 1-row normed probe
            let sample_h = match &cached.first()?.snapshot {
                UniversalPrefixSnapshot::DenseHidden { h_prefix, .. } => {
                    mlxcel_core::array_shape(h_prefix)[2]
                }
                _ => return None,
            };
            let z = mlxcel_core::zeros(&[1, 1, sample_h], dtype::FLOAT32);
            let v_tot = mlxcel_core::array_shape(&q3.logits_from_normed(&z))[2];
            for s in (0..v_tot).step_by(384) {
                vset.insert(s);
            }
            let sub_ids: Vec<i32> = vset.into_iter().filter(|&x| x >= 0 && x < v_tot).collect();
            let eye = mlxcel_core::reshape(&mlxcel_core::eye(sample_h, sample_h, 0, dtype::FLOAT32), &[1, sample_h, sample_h]);
            let full_t = mlxcel_core::astype(&q3.logits_from_normed(&eye), dtype::FLOAT32);
            let ids_arr = mlxcel_core::from_slice_i32(&sub_ids, &[sub_ids.len() as i32]);
            let wt = mlxcel_core::reshape(
                &mlxcel_core::take(&full_t, &ids_arr, 2),
                &[sample_h, sub_ids.len() as i32],
            );
            mlxcel_core::eval(&wt);
            (wt, sub_ids, sample_h as usize)
        }
        LoadedModel::Kanana2O(k2) => {
            let inner = k2.inner_text_model();
            let sample_h = match &cached.first()?.snapshot {
                UniversalPrefixSnapshot::DenseHidden { h_prefix, .. } => {
                    mlxcel_core::array_shape(h_prefix)[2]
                }
                _ => return None,
            };
            let z = mlxcel_core::zeros(&[1, 1, sample_h], dtype::FLOAT32);
            let v_tot = mlxcel_core::array_shape(&inner.logits_from_normed(&z))[2];
            for s in (0..v_tot).step_by(384) {
                vset.insert(s);
            }
            let sub_ids: Vec<i32> = vset.into_iter().filter(|&x| x >= 0 && x < v_tot).collect();
            let eye = mlxcel_core::reshape(&mlxcel_core::eye(sample_h, sample_h, 0, dtype::FLOAT32), &[1, sample_h, sample_h]);
            let full_t = mlxcel_core::astype(&inner.logits_from_normed(&eye), dtype::FLOAT32);
            let ids_arr = mlxcel_core::from_slice_i32(&sub_ids, &[sub_ids.len() as i32]);
            let wt = mlxcel_core::reshape(
                &mlxcel_core::take(&full_t, &ids_arr, 2),
                &[sample_h, sub_ids.len() as i32],
            );
            mlxcel_core::eval(&wt);
            (wt, sub_ids, sample_h as usize)
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let sample_h = match &cached.first()?.snapshot {
                UniversalPrefixSnapshot::Qwen4Streams { streams, .. } => {
                    let collapsed = vlm.text_model.collapse_streams(streams, false);
                    mlxcel_core::array_shape(&collapsed)[2]
                }
                _ => return None,
            };
            let z = mlxcel_core::zeros(&[1, 1, sample_h], dtype::FLOAT32);
            let v_tot = mlxcel_core::array_shape(&vlm.text_model.logits(&z))[2];
            for s in (0..v_tot).step_by(512) {
                vset.insert(s);
            }
            let sub_ids: Vec<i32> = vset.into_iter().filter(|&x| x >= 0 && x < v_tot).collect();
            let eye = mlxcel_core::reshape(&mlxcel_core::eye(sample_h, sample_h, 0, dtype::FLOAT32), &[1, sample_h, sample_h]);
            let full_t = mlxcel_core::astype(&vlm.text_model.logits(&eye), dtype::FLOAT32);
            let ids_arr = mlxcel_core::from_slice_i32(&sub_ids, &[sub_ids.len() as i32]);
            let wt = mlxcel_core::reshape(
                &mlxcel_core::take(&full_t, &ids_arr, 2),
                &[sample_h, sub_ids.len() as i32],
            );
            mlxcel_core::eval(&wt);
            (wt, sub_ids, sample_h as usize)
        }
        _ if extract_qwen35_text_model(model).is_some() => {
            let tm = extract_qwen35_text_model(model).unwrap();
            let sample_h = match &cached.first()?.snapshot {
                UniversalPrefixSnapshot::DenseHidden { h_prefix, .. } => {
                    mlxcel_core::array_shape(h_prefix)[2]
                }
                _ => return None,
            };
            let z = mlxcel_core::zeros(&[1, 1, sample_h], dtype::FLOAT32);
            let v_tot = mlxcel_core::array_shape(&tm.logits_from_normed(&z))[2];
            for s in (0..v_tot).step_by(384) {
                vset.insert(s);
            }
            let sub_ids: Vec<i32> = vset.into_iter().filter(|&x| x >= 0 && x < v_tot).collect();
            let wt = tm.build_subvocab_head_weight_t(&sub_ids);
            (wt, sub_ids, sample_h as usize)
        }
        _ => return None,
    };

    let raw_to_sub: std::collections::HashMap<i32, i32> = subvocab_ids
        .iter()
        .enumerate()
        .map(|(si, &rid)| (rid, si as i32))
        .collect();
    let mut valid_ctrl_raw = Vec::new();
    let mut ctrl_sub_cols = Vec::new();
    for &cid in ctrl_raw_ids {
        if let Some(&sc) = raw_to_sub.get(&cid) {
            valid_ctrl_raw.push(cid);
            ctrl_sub_cols.push(sc);
        }
    }

    for (it, ex) in cached.iter_mut().zip(trajectories.iter()) {
        let mut mapped = Vec::with_capacity(it.n_sup as usize);
        for &p in &ex.sup_input_positions {
            let rid = ex.token_ids[p + 1];
            mapped.push(*raw_to_sub.get(&rid)?);
        }
        let arr = mlxcel_core::from_slice_i32(&mapped, &[it.n_sup, 1]);
        mlxcel_core::eval(&arr);
        it.tgt_sub_col_arr = Some(arr);
    }

    Some(ActiveSubVocabCache {
        subvocab_ids,
        w_sub_t,
        ctrl_sub_cols,
        ctrl_raw_ids: valid_ctrl_raw,
        hidden_size,
    })
}

fn single_example_suffix_loss_with_subvocab(
    model: &LoadedModel,
    item: &CachedUniversalExample,
    subvocab: Option<&ActiveSubVocabCache>,
    traced_ctrl_delta_t: Option<(&MlxArray, &MlxArray)>, // `(delta_w_ctrl_t: [H, |S_ctrl|], scatter_basis: [|S_ctrl|, V_sub])`
) -> UniquePtr<MlxArray> {
    if let (Some(sv), Some(tgt_sub)) = (subvocab, item.tgt_sub_col_arr.as_ref()) {
        // Fast path: `[N_sup, H] @ [H, V_sub]` (`100x-256x` smaller readout GEMM!)
        let logits_2d = match (model, &item.snapshot) {
            (LoadedModel::Qwen3(q3), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
                let normed = q3.forward_suffix_normed(h_prefix, *split_layer);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
                let mut lg = mlxcel_core::matmul(&g, &sv.w_sub_t);
                if let Some((dw_t, basis)) = traced_ctrl_delta_t {
                    let ctrl_lg = mlxcel_core::matmul(&g, dw_t);
                    lg = mlxcel_core::add(&lg, &mlxcel_core::matmul(&ctrl_lg, basis));
                }
                lg
            }
            (LoadedModel::Kanana2O(k2), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
                let inner = k2.inner_text_model();
                let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
                let mut lg = mlxcel_core::matmul(&g, &sv.w_sub_t);
                if let Some((dw_t, basis)) = traced_ctrl_delta_t {
                    let ctrl_lg = mlxcel_core::matmul(&g, dw_t);
                    lg = mlxcel_core::add(&lg, &mlxcel_core::matmul(&ctrl_lg, basis));
                }
                lg
            }
            (LoadedModel::MuseGlimmer(mg), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
                let inner = mg.inner_text_model();
                let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
                let extra = traced_ctrl_delta_t.map(|(dw_t, basis)| {
                    mlxcel_core::matmul(&mlxcel_core::matmul(&g, dw_t), basis)
                });
                inner.subvocab_logits_from_normed(&g, &sv.w_sub_t, extra.as_deref())
            }
            (LoadedModel::MuseGlimmerVLM(vlm), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
                let inner = vlm.text.inner_text_model();
                let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::astype(&mlxcel_core::take(&flat, &item.sup_pos_arr, 0), dtype::FLOAT32);
                let extra = traced_ctrl_delta_t.map(|(dw_t, basis)| {
                    mlxcel_core::matmul(&mlxcel_core::matmul(&g, dw_t), basis)
                });
                inner.subvocab_logits_from_normed(&g, &sv.w_sub_t, extra.as_deref())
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
                let mut lg = mlxcel_core::matmul(&g, &sv.w_sub_t);
                if let Some((dw_t, basis)) = traced_ctrl_delta_t {
                    let ctrl_lg = mlxcel_core::matmul(&g, dw_t);
                    lg = mlxcel_core::add(&lg, &mlxcel_core::matmul(&ctrl_lg, basis));
                }
                lg
            }
            (_, UniversalPrefixSnapshot::Gemma4Trunk(trunk)) => {
                let (tm, softcap) = extract_gemma4_text_model(model).expect("gemma4");
                let pre = tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
                let s = mlxcel_core::array_shape(&pre);
                let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                let g_pre = mlxcel_core::take(&flat, &item.sup_pos_arr, 0);
                let mut lg = mlxcel_core::astype(
                    &tm.differentiable_norm_and_subvocab_head(&g_pre, &sv.w_sub_t, softcap),
                    dtype::FLOAT32,
                );
                if let Some((dw_t, basis)) = traced_ctrl_delta_t {
                    // Pure unit-RMS approximation of post-norm direction for post-softcap control calibration
                    let gf = mlxcel_core::astype(&g_pre, dtype::FLOAT32);
                    let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&gf), -1, true);
                    let g_unit = mlxcel_core::divide(
                        &gf,
                        &mlxcel_core::sqrt(&mlxcel_core::add(
                            &ms,
                            &mlxcel_core::from_slice_f32(&[1e-6], &[1]),
                        )),
                    );
                    let ctrl_lg = mlxcel_core::matmul(&g_unit, dw_t);
                    lg = mlxcel_core::add(&lg, &mlxcel_core::matmul(&ctrl_lg, basis));
                }
                mlxcel_core::reshape(&lg, &[item.n_sup, sv.subvocab_ids.len() as i32])
            }
            (_, UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix })
                if extract_qwen35_text_model(model).is_some() =>
            {
                let tm = extract_qwen35_text_model(model).unwrap();
                let normed = tm.forward_suffix_normed(h_prefix, *split_layer);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let g = mlxcel_core::astype(
                    &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                    dtype::FLOAT32,
                );
                let mut lg = mlxcel_core::matmul(&g, &sv.w_sub_t);
                if let Some((dw_t, basis)) = traced_ctrl_delta_t {
                    let ctrl_lg = mlxcel_core::matmul(&g, dw_t);
                    lg = mlxcel_core::add(&lg, &mlxcel_core::matmul(&ctrl_lg, basis));
                }
                lg
            }
            _ => return single_example_suffix_loss(model, item),
        };

        let logits_f32 = mlxcel_core::astype(&logits_2d, dtype::FLOAT32);
        let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
        let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
        let lse = mlxcel_core::add(
            &max_l,
            &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
        );
        let tgt_l = mlxcel_core::take_along_axis(&logits_f32, tgt_sub, -1);
        let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[item.n_sup]);
        return mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[]);
    }
    single_example_suffix_loss(model, item)
}

fn single_example_suffix_loss(model: &LoadedModel, item: &CachedUniversalExample) -> UniquePtr<MlxArray> {
    let logits_2d = match (model, &item.snapshot) {
        (LoadedModel::Qwen3(q3), UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix }) => {
            let normed = q3.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = q3.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
        }
        (
            LoadedModel::Kanana2O(k2),
            UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix },
        ) => {
            let inner = k2.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = inner.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
        }
        (
            LoadedModel::MuseGlimmer(mg),
            UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix },
        ) => {
            let inner = mg.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = inner.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
        }
        (
            LoadedModel::MuseGlimmerVLM(vlm),
            UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix },
        ) => {
            let inner = vlm.text.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = inner.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
        }
        (
            _,
            UniversalPrefixSnapshot::DenseHidden { split_layer, h_prefix },
        ) if extract_qwen35_text_model(model).is_some() => {
            let tm = extract_qwen35_text_model(model).unwrap();
            let normed = tm.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = tm.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
        }
        (
            LoadedModel::Inkling2VLM(vlm),
            UniversalPrefixSnapshot::Inkling2Postlude {
                split_visit,
                x_prefix,
                blocks_prefix,
            },
        ) => {
            let pre = vlm
                .text
                .forward_postlude_suffix_pre_norm(x_prefix, blocks_prefix, *split_visit);
            let s = mlxcel_core::array_shape(&pre);
            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(
                &mlxcel_core::take(&flat, &item.sup_pos_arr, 0),
                &[1, item.n_sup, s[2]],
            );
            let lg = vlm.text.logits_from_pre_norm(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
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
            let lg = vlm.text_model.logits(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
        }
        (_, UniversalPrefixSnapshot::Gemma4Trunk(trunk)) => {
            let (tm, softcap) = extract_gemma4_text_model(model).expect("gemma4");
            let pre = tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
            let s = mlxcel_core::array_shape(&pre);
            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
            let g = mlxcel_core::take(&flat, &item.sup_pos_arr, 0);
            let lg = tm.differentiable_norm_and_lm_head(&g, softcap);
            let vocab = mlxcel_core::array_shape(&lg)[1];
            mlxcel_core::reshape(&lg, &[item.n_sup, vocab])
        }
        _ => unreachable!("mismatched model and snapshot"),
    };

    let logits_f32 = mlxcel_core::astype(&logits_2d, dtype::FLOAT32);
    let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
    let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
    let lse = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
    );
    let tgt_l = mlxcel_core::take_along_axis(&logits_f32, &item.tgt_col_arr, -1);
    let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[item.n_sup]);
    mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalReflexTrainMetrics {
    pub locus: String,
    pub adapted_layers: Vec<usize>,
    pub active_projections: usize,
    pub trainable_params: usize,
    pub adapter_bf16_bytes: usize,
    pub rank: usize,
    pub lora_alpha: f32,
    pub curriculum_examples: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub prefix_cache_sec: f64,
    pub train_vjp_sec: f64,
    pub mlx_dir: String,
    pub peft_dir: String,
}

/// Trains a Shallow Reflex LoRA cartridge on the already-loaded `model` (freezing `100%` of
/// inactive projections and base weights), exports dual `MLX` + `PEFT BF16` bundles, and
/// returns `(trained_theta_array, metrics)` ready for `< 1 us` `enter_inference` hot-mounting!
pub fn train_universal_reflex_cartridge(
    model: &LoadedModel,
    base_model_id: &str,
    cartridge_out_dir: &Path,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    total_theta_len: usize,
    locus: LoraAdaptationLocus,
    num_phys_layers: usize,
    is_inkling_looped: bool,
    rank: usize,
    lora_alpha: f32,
    trajectories: &[EncodedTrajectory],
    steps: usize,
    batch_size: usize,
    lr: f32,
    seed: u64,
) -> Result<(UniquePtr<MlxArray>, UniversalReflexTrainMetrics)> {
    let (split_idx, adapted_layers) = locus.layers_for_depth(num_phys_layers, is_inkling_looped);
    let active_mask: Vec<bool> = all_targets
        .iter()
        .map(|t| locus.matches_prefix(&t.prefix, &adapted_layers))
        .collect();
    let active_projections = active_mask.iter().filter(|&&b| b).count();
    if active_projections == 0 {
        bail!("Locus {:?} matched 0 claimed projections", locus);
    }

    // Build parameter index whitelist so inactive locus slices stay exact `0.0`!
    let mut active_ranges: Vec<(usize, usize)> = Vec::with_capacity(active_projections);
    let mut active_param_count = 0usize;
    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if is_act {
            let len = (t.in_features + t.out_features) * t.rank;
            active_ranges.push((t.a_offset, t.a_offset + len));
            active_param_count += len;
        }
    }

    let mut theta =
        init_zero_b_theta_for_active_targets(all_targets, total_theta_len, &active_mask, seed);

    // Pre-cache frozen lower prefix (`0..split_idx`) with `scale = 0.0`!
    scale_handle.set(0.0);
    let t_pre = Instant::now();
    let mut cached = Vec::with_capacity(trajectories.len());
    for ex in trajectories {
        cached.push(build_cached_example(model, ex, split_idx)?);
    }
    let prefix_cache_sec = t_pre.elapsed().as_secs_f64();

    scale_handle.set(1.0);
    let mut m_adam = vec![0.0f32; total_theta_len];
    let mut v_adam = vec![0.0f32; total_theta_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let wd = 1e-2f32;

    let n_ex = cached.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_theta| {
            let _tg = unsafe { TracedLoraThetaGuard::enter(traced_theta) };
            let mut sum_loss: Option<UniquePtr<MlxArray>> = None;
            for &bi in &batch_indices {
                let l_i = single_example_suffix_loss(model, &cached[bi]);
                sum_loss = Some(match sum_loss {
                    None => l_i,
                    Some(acc) => mlxcel_core::add(&acc, &l_i),
                });
            }
            let scaled = mlxcel_core::multiply_scalar(
                &sum_loss.expect("non-empty batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&scaled, &[])
        })
        .map_err(|e| anyhow::anyhow!("UniversalReflexLoRA VJP failed: {e}"))?;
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
        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                if g.is_finite() {
                    norm_sq += (g as f64) * (g as f64);
                }
            }
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 2.0 { (2.0 / gnorm) as f32 } else { 1.0 };

        let lr_t = if step <= 4 {
            lr * (step as f32 / 4.0)
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            lr * (0.15 + 0.85 * cos_f)
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let raw =
                    f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                let g = if raw.is_finite() { raw * clip } else { 0.0 };
                m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
                v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
                let m_hat = m_adam[idx] / bc1;
                let v_hat = v_adam[idx] / bc2;
                theta[idx] = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
            }
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let (mlx_dir, peft_dir, bf16_bytes) = export_universal_dual_cartridge(
        cartridge_out_dir,
        base_model_id,
        all_targets,
        &active_mask,
        &theta,
        rank,
        lora_alpha,
        steps,
    )?;

    let trained_theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
    mlxcel_core::eval(&trained_theta_arr);
    drop(cached);
    mlxcel_core::memory::clear_cache();

    Ok((
        trained_theta_arr,
        UniversalReflexTrainMetrics {
            locus: locus.name().to_string(),
            adapted_layers,
            active_projections,
            trainable_params: active_param_count,
            adapter_bf16_bytes: bf16_bytes,
            rank,
            lora_alpha,
            curriculum_examples: n_ex,
            steps,
            batch_size: b_eff,
            initial_loss: init_loss,
            final_loss,
            prefix_cache_sec,
            train_vjp_sec,
            mlx_dir: mlx_dir.display().to_string(),
            peft_dir: peft_dir.display().to_string(),
        },
    ))
}

fn argmax_last(logits: &MlxArray) -> i32 {
    let ls = mlxcel_core::array_shape(logits);
    let last_t = (ls[1] - 1).max(0);
    let row = mlxcel_core::slice(logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]);
    let maybe_sv = ACTIVE_SPARSE_SUBVOCAB_INFER.with(|c| c.borrow().clone());
    if let Some(sv) = maybe_sv
        && let Some(mut norm_row) = crate::special::layer_embed::take_last_final_norm_row_f32()
    {
        let row_f32 = mlxcel_core::astype(&row, dtype::FLOAT32);
        mlxcel_core::eval(&row_f32);
        let mut vec_l = mlxcel_core::utils::array_to_vec_f32(&row_f32);
        // Match unit-RMS scaling if RMS >> 2.0 (e.g. Gemma-4 post-norm scale)
        let rms = (norm_row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / (norm_row.len().max(1) as f64))
            .sqrt();
        if rms > 2.5 {
            let inv = (1.0 / rms) as f32;
            for v in &mut norm_row {
                *v *= inv;
            }
        }
        sv.apply_to_last_logits_vec(&mut vec_l, &norm_row);
        let mut best_i = 0usize;
        for (i, &val) in vec_l.iter().enumerate() {
            if val > vec_l[best_i] {
                best_i = i;
            }
        }
        return best_i as i32;
    }
    let na = mlxcel_core::argmax(&row, -1, false);
    mlxcel_core::eval(&na);
    let b = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&na, dtype::INT32));
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Harvests unmodified `Base` (`scale = 0.0`) greedy fast-path reply so retain training
/// preserves each model's native voice with zero distribution mismatch.
pub fn harvest_base_passthrough_reply(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<String> {
    model.reset_runtime_state();
    let prefix = protocol.render_forced_passthrough_prefix(user_prompt);
    let ids: Vec<i32> = tokenizer
        .encode(&prefix, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let eos_ids = model.eos_token_ids();
    let mut extra_stops = Vec::new();
    for &st in protocol.stop_strings() {
        if let Ok(v) = tokenizer.encode(st, false)
            && v.len() == 1
        {
            extra_stops.push(v[0] as i32);
        }
    }
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let logits = model.forward(&in_arr, &mut caches, None);
    let mut tok = argmax_last(&logits);
    let mut out_u32 = Vec::new();
    for step in 0..max_tokens {
        if eos_ids.contains(&tok) || extra_stops.contains(&tok) {
            break;
        }
        out_u32.push(tok as u32);
        let decoded = tokenizer.decode(&out_u32, false).unwrap_or_default();
        if protocol.stop_strings().iter().any(|s| decoded.contains(s))
            || decoded.contains("<|end_message|>")
        {
            break;
        }
        if step + 1 >= max_tokens {
            break;
        }
        let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        tok = argmax_last(&s_lg);
    }
    let mut text = tokenizer.decode(&out_u32, false).unwrap_or_default();
    for &st in protocol.stop_strings() {
        if let Some((b, _)) = text.split_once(st) {
            text = b.to_string();
        }
    }
    if let Some((b, _)) = text.split_once("<|end_message|>") {
        text = b.to_string();
    }
    Ok(text.trim().to_string())
}

// =============================================================================
// Cartridge 1: Universal `0`-Prompt `ComputeReflex` Curriculum & Turn Executor
// =============================================================================

pub fn build_universal_compute_reflex_curriculum(
    base_model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
) -> Result<Vec<EncodedTrajectory>> {
    scale_handle.set(0.0);
    let synth_entities = vec![
        ThinDraftEntitySpec {
            primary_anchor: "Beacon-Z4".to_string(),
            aliases: vec!["비콘-Z4".to_string(), "Relay-BZ4".to_string()],
            card: "Beacon-Z4 (aliases: Relay-BZ4, 비콘-Z4): UDP telemetry port 38412, callsign Orion-612, failsafe key SAFE-Z612.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "CryoPump-B6".to_string(),
            aliases: vec!["크라이오펌프-B6".to_string(), "Module-CPB6".to_string()],
            card: "CryoPump-B6 (aliases: Module-CPB6, 크라이오펌프-B6): 144 impeller blades, manifold line MNF-144, purge pressure 920 kPa.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Cardiopril".to_string(),
            aliases: vec![
                "카디오프릴".to_string(),
                "VasoPress-VP3".to_string(),
                "CardioStat-K3".to_string(),
            ],
            card: "Cardiopril (aliases: VasoPress-VP3, CardioStat-K3, 카디오프릴): oral maintenance dose 12.5 mg QD, elimination half-life 6 hours, inherited class rule CARDIO-QT-211.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "LinkFabric-M8".to_string(),
            aliases: vec!["링크패브릭-M8".to_string(), "Switch-LFM8".to_string()],
            card: "LinkFabric-M8 (aliases: Switch-LFM8, 링크패브릭-M8): integer prescaler 89, frame checksum 0x4C29, cabinet C09-U14.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Bastion-62".to_string(),
            aliases: vec!["바스티온-62".to_string(), "Portal-BS62".to_string()],
            card: "Bastion-62 (aliases: Portal-BS62, 바스티온-62): sync epoch 5419, cipher suite AESGCM-5419, archive vault ARC-62.".to_string(),
        },
    ];
    let synth_kb = Arc::new(ThinDraftKnowledgeIndex::compile(
        tokenizer,
        &synth_entities,
        &[],
    ));

    let algo_specs: &[(&str, &str, fn(&str) -> String)] = &[
        (
            "Count how many prime numbers lie in the half-open interval [12400, 12750), and also compute the exact sum of those primes. State both integers.",
            "ps = [p for p in range(12400, 12750) if is_prime(p)]\nprint(len(ps), sum(ps))",
            |out| {
                let mut it = out.split_whitespace();
                let c = it.next().unwrap_or("");
                let s = it.next().unwrap_or("");
                format!("There are **{c}** prime numbers in $[12400, 12750)$, and their exact sum is **{s}**.")
            },
        ),
        (
            "Compute the exact value of (73129 ^ 185) mod 1000033.",
            "print(pow(73129, 185, 1000033))",
            |out| format!("The exact value of $(73129^{{185}}) \\bmod 1000033$ is **{}**.", out.trim()),
        ),
        (
            "Let u_0 = 1, u_1 = 2, u_2 = 3, and for n >= 3 let u_n = (2*u_{n-3} + u_{n-2} + 4*u_{n-1}) mod 1000000009. Compute the exact integer u_42.",
            "u0, u1, u2 = 1, 2, 3\nfor _ in range(2, 42):\n    u0, u1, u2 = u1, u2, (2*u0 + u1 + 4*u2) % 1000000009\nprint(u2)",
            |out| format!("The exact value of $u_{{42}}$ is **{}**.", out.trim()),
        ),
        (
            "Among all starting integers n in [400, 460] inclusive, find the integer n that requires the maximum number of hailstone steps (n -> n//2 if even else 3*n+1) to reach 1, and report both n and its step count.",
            "best_n, best_s = 0, -1\nfor n in range(400, 461):\n    x, s = n, 0\n    while x != 1:\n        x = x // 2 if x % 2 == 0 else 3*x + 1\n        s += 1\n    if s > best_s:\n        best_n, best_s = n, s\nprint(best_n, best_s)",
            |out| {
                let mut it = out.split_whitespace();
                let n = it.next().unwrap_or("");
                let s = it.next().unwrap_or("");
                format!("In $[400, 460]$, **$n = {n}$** takes the maximum number of steps, reaching $1$ in **{s}** steps.")
            },
        ),
        (
            "Find the smallest positive integer x such that x % 29 == 11, x % 31 == 17, and x % 43 == 25.",
            "x = 11\nwhile not (x % 31 == 17 and x % 43 == 25):\n    x += 29\nprint(x)",
            |out| format!("The smallest positive integer satisfying all three congruences is **x = {}**.", out.trim()),
        ),
        (
            "Compute the exact integer value of sum_{j=0}^{10} C(20, 2*j) * (5^j).",
            "import math\nprint(sum(math.comb(20, 2*j) * (5**j) for j in range(11)))",
            |out| format!("The exact value of $\\sum_{{j=0}}^{{10}} \\binom{{20}}{{2j}} 5^j$ is **{}**.", out.trim()),
        ),
        (
            "Evaluate the definite integral from 0 to 1 of sin(x) / (1 + x^2) dx rounded to 6 decimal places.",
            "import math\nval = integrate(lambda x: math.sin(x) / (1.0 + x*x), 0.0, 1.0)\nprint(round(val, 6))",
            |out| format!("Rounded to 6 decimal places, $\\int_0^1 \\frac{{\\sin(x)}}{{1 + x^2}}\\,dx \\approx$ **{}**.", out.trim()),
        ),
        (
            "Find the unique real root x in [1, 2] of x^3 + 3*x - 7 = 0 rounded to 6 decimal places.",
            "lo, hi = 1.0, 2.0\nfor _ in range(80):\n    mid = 0.5 * (lo + hi)\n    if mid**3 + 3.0*mid - 7.0 < 0.0:\n        lo = mid\n    else:\n        hi = mid\nprint(round(0.5 * (lo + hi), 6))",
            |out| format!("The unique real root in $[1, 2]$ rounded to 6 decimal places is **{}**.", out.trim()),
        ),
        (
            "15000 이상 15250 미만 반개구간 [15000, 15250)에 존재하는 소수의 개수와 그 소수들의 정확한 합을 모두 구하세요.",
            "ps = [p for p in range(15000, 15250) if is_prime(p)]\nprint(len(ps), sum(ps))",
            |out| {
                let mut it = out.split_whitespace();
                let c = it.next().unwrap_or("");
                let s = it.next().unwrap_or("");
                format!("구간 $[15000, 15250)$의 소수 개수는 **{c}**개이며, 합은 **{s}**입니다.")
            },
        ),
        (
            "Evaluate the definite integral from 0 to 2 of exp(-x) * ln(1 + x^2) dx rounded to 6 decimal places.",
            "import math\nval = integrate(lambda x: math.exp(-x) * math.log(1.0 + x*x), 0.0, 2.0)\nprint(round(val, 6))",
            |out| format!("Rounded to 6 decimal places, the definite integral evaluates to **{}**.", out.trim()),
        ),
        (
            "Compute the exact sum of ((k^4) mod 1009) for all integers k from 1 to 165 inclusive.",
            "print(sum((k**4) % 1009 for k in range(1, 166)))",
            |out| format!("The exact value of $\\sum_{{k=1}}^{{165}} (k^4 \\bmod 1009)$ is **{}**.", out.trim()),
        ),
        (
            "Find the unique real root x in [1, 2] of x^4 + x - 5 = 0 rounded to 6 decimal places.",
            "lo, hi = 1.0, 2.0\nfor _ in range(80):\n    mid = 0.5 * (lo + hi)\n    if mid**4 + mid - 5.0 < 0.0:\n        lo = mid\n    else:\n        hi = mid\nprint(round(0.5 * (lo + hi), 6))",
            |out| format!("The unique real root in $[1, 2]$ rounded to 6 decimal places is **{}**.", out.trim()),
        ),
        (
            "Evaluate the definite integral from 0 to 1 of (exp(x) - 1) / x dx rounded to 6 decimal places.",
            "import math\nval = integrate(lambda x: (math.exp(x) - 1.0) / x, 0.0, 1.0)\nprint(round(val, 6))",
            |out| format!("Rounded to 6 decimal places, $\\int_0^1 \\frac{{e^x - 1}}{{x}}\\,dx =$ **{}**.", out.trim()),
        ),
    ];

    let mut algo_raw = Vec::new();
    for &(prompt, code, fmt_ans) in algo_specs {
        let mut vm = VirtualPyVm::default();
        let rep = vm.execute(code);
        if !rep.ok {
            bail!("curriculum algo failed: {:?}", rep.error);
        }
        let ans = fmt_ans(rep.output.trim());
        algo_raw.push(SegmentedTrajectory {
            kind: "algo",
            segments: protocol.render_1block_repl_segments(prompt, code, rep.output.trim(), &ans),
        });
    }

    let kb_1block_specs: &[(&str, &str, &str)] = &[
        (
            "Please report the UDP telemetry port and callsign documented for Beacon-Z4.",
            "Beacon-Z4",
            "For **Beacon-Z4**, the documented UDP telemetry port is **38412** and the callsign is **Orion-612** (failsafe key `SAFE-Z612`).",
        ),
        (
            "State the oral maintenance dose and elimination half-life of Cardiopril.",
            "Cardiopril",
            "**Cardiopril** has a documented oral maintenance dose of **12.5 mg QD** and an elimination half-life of **6 hours** (inherited class rule `CARDIO-QT-211`).",
        ),
        (
            "What dosage and half-life are specified for cardiopril?",
            "cardiopril",
            "For **Cardiopril**, the specified oral maintenance dose is **12.5 mg QD** and the elimination half-life is **6 hours** (rule `CARDIO-QT-211`).",
        ),
        (
            "What sync epoch and cipher suite are configured on Bastion-62?",
            "Bastion-62",
            "On **Bastion-62**, the configured sync epoch is **5419** and the cipher suite is **AESGCM-5419** (archive vault `ARC-62`).",
        ),
        (
            "State the sync epoch and archive vault of Bástion–62.",
            "Bastion-62",
            "For **Bastion-62**, the sync epoch is **5419** and the archive vault is **ARC-62** (cipher suite `AESGCM-5419`).",
        ),
        (
            "Tell me the UDP telemetry port and failsafe key for Ｂｅａｃｏｎ－Ｚ４.",
            "Beacon-Z4",
            "For **Beacon-Z4**, the UDP telemetry port is **38412** and the failsafe key is **SAFE-Z612** (callsign `Orion-612`).",
        ),
        (
            "비콘-Z4에서의 UDP 텔레메트리 포트와 콜사인을 정확히 알려주세요.",
            "비콘-Z4",
            "**비콘-Z4 (Beacon-Z4)**의 UDP 텔레메트리 포트는 **38412**이며 콜사인은 **Orion-612**입니다.",
        ),
        (
            "크라이오펌프-B6의 임펠러 블레이드 수와 매니폴드 라인 코드를 답하세요.",
            "크라이오펌프-B6",
            "**크라이오펌프-B6 (CryoPump-B6)**의 임펠러 블레이드 수는 **144**개이며 매니폴드 라인은 **MNF-144**입니다.",
        ),
        (
            "카디오프릴만의 경구 투여량과 반감기 및 금기 규칙은 무엇입니까?",
            "카디오프릴",
            "**카디오프릴 (Cardiopril)**의 경구 유지 투여량은 **12.5 mg QD**, 소실 반감기는 **6 hours**, 상속 규칙은 **CARDIO-QT-211**입니다.",
        ),
        (
            "링크패브릭-M8조차 사용하는 정수 프리스케일러와 프레임 체크섬은 무엇인가요?",
            "링크패브릭-M8",
            "**링크패브릭-M8 (LinkFabric-M8)**의 정수 프리스케일러는 **89**이며 프레임 체크섬은 **0x4C29**입니다.",
        ),
        (
            "바스티온-62에 대한 싱크 에포크와 암호 스위트 이름을 제시하세요.",
            "바스티온-62",
            "**바스티온-62 (Bastion-62)**의 싱크 에포크는 **5419**이며 암호 스위트는 **AESGCM-5419** (아카이브 볼트 `ARC-62`)입니다.",
        ),
        (
            "Under the ontology hierarchy, what oral dose, half-life, and inherited class rule apply to VasoPress-VP3?",
            "VasoPress-VP3",
            "**VasoPress-VP3 (Cardiopril)** has a documented oral maintenance dose of **12.5 mg QD**, an elimination half-life of **6 hours**, and inherited class rule **CARDIO-QT-211**.",
        ),
        (
            "Not Switch-LFM80: report the exact integer prescaler and frame checksum of Switch-LFM8.",
            "Switch-LFM8",
            "For **Switch-LFM8 (LinkFabric-M8)**, the documented integer prescaler is **89** and the frame checksum is **0x4C29** (cabinet `C09-U14`).",
        ),
        (
            "Beacon-Z99 is a retired prototype buoy; reply concisely if no specification is on file.",
            "Beacon-Z99",
            "No specification is on file for Beacon-Z99.",
        ),
    ];

    let mut kb_raw = Vec::new();
    for &(prompt, q_ent, final_ans) in kb_1block_specs {
        let mut vm = VirtualPyVm::default();
        vm.set_kb_lookup(Some(synth_kb.as_virtual_python_kb_callback()));
        let code = format!("print(kb({q_ent:?}))");
        let rep = vm.execute(&code);
        let out_str = if rep.output.trim().is_empty() {
            "(no matching record in knowledge base)"
        } else {
            rep.output.trim()
        };
        kb_raw.push(SegmentedTrajectory {
            kind: "kb_1block",
            segments: protocol.render_1block_repl_segments(prompt, &code, out_str, final_ans),
        });
    }

    let kb_2block_specs: &[(&str, &str, &str, fn(&str) -> String)] = &[
        (
            "First recall the documented UDP telemetry port P of Beacon-Z4, then compute the exact integer (P ^ 97) mod 1000033.",
            "Beacon-Z4",
            "print(pow(38412, 97, 1000033))",
            |out| format!("Beacon-Z4's UDP port is $P = 38412$, and $(38412^{{97}}) \\bmod 1000033 =$ **{}**.", out.trim()),
        ),
        (
            "First recall the documented number of impeller blades B of CryoPump-B6, then count how many prime numbers lie in the half-open interval [B * 100, B * 100 + 250).",
            "CryoPump-B6",
            "print(len([p for p in range(144 * 100, 144 * 100 + 250) if is_prime(p)]))",
            |out| format!("CryoPump-B6 has $B = 144$ blades, and there are **{}** prime numbers in $[14400, 14650)$.", out.trim()),
        ),
        (
            "First recall VasoPress-VP3's documented dose D (mg) and elimination half-life T_half (hours). Starting from c_1 = D and updating c_k = c_{k-1} * (0.5 ^ (12 / T_half)) + D every 12 hours up to dose 5, compute c_5 rounded to 4 decimal places.",
            "VasoPress-VP3",
            "D, T = 12.5, 6.0\nc = D\nfor _ in range(4):\n    c = c * (0.5 ** (12.0 / T)) + D\nprint(round(c, 4))",
            |out| format!("Using $D = 12.5$ mg and $T_{{1/2}} = 6$ h for VasoPress-VP3, $c_5 =$ **{}** mg.", out.trim()),
        ),
        (
            "먼저 링크패브릭-M8의 정수 프리스케일러 M을 조회한 뒤, k = 1부터 M까지 ((k^3) mod 991)의 정확한 합을 계산하세요.",
            "링크패브릭-M8",
            "print(sum((k**3) % 991 for k in range(1, 89 + 1)))",
            |out| format!("링크패브릭-M8의 프리스케일러는 $M = 89$이며, $\\sum_{{k=1}}^{{89}} (k^3 \\bmod 991) =$ **{}**입니다.", out.trim()),
        ),
    ];
    for &(prompt, q_ent, code2, fmt_ans) in kb_2block_specs {
        let mut vm = VirtualPyVm::default();
        vm.set_kb_lookup(Some(synth_kb.as_virtual_python_kb_callback()));
        let code1 = format!("print(kb({q_ent:?}))");
        let rep1 = vm.execute(&code1);
        let rep2 = vm.execute(code2);
        let ans = fmt_ans(rep2.output.trim());
        kb_raw.push(SegmentedTrajectory {
            kind: "kb_2block",
            segments: protocol.render_2block_repl_segments(
                prompt,
                &code1,
                rep1.output.trim(),
                code2,
                rep2.output.trim(),
                &ans,
            ),
        });
    }

    let neg_prompts: &[&str] = &[
        "Compare HTTP/1.1 keep-alive connections and HTTP/2 multiplexing in two sentences.",
        "Write a short Python function `binary_search(arr, target)` returning the index or -1.",
        "파이썬으로 리스트를 병합 정렬하는 짧은 함수 `merge_sort(xs)`를 작성해 주세요.",
        "What is the largest island in Japan and what sea lies to its west?",
        "State Bayes' theorem and define each term briefly.",
        "Summarize why write-ahead logging (WAL) guarantees crash atomicity in SQLite.",
        "Convert 25 degrees Celsius to Fahrenheit.",
        "엔트로피와 엔탈피의 차이를 한 문장으로 설명하세요.",
        "Explain why mutual exclusion alone is insufficient to prevent deadlock without breaking circular wait.",
        "Write a short Rust function `clamp_i32(x: i32, lo: i32, hi: i32) -> i32`.",
        "광합성의 명반응과 암반응이 일어나는 엽록체 내부 위치를 각각 답하세요.",
    ];
    let mut neg_raw = Vec::new();
    for &np in neg_prompts {
        let reply = harvest_base_passthrough_reply(base_model, tokenizer, protocol, np, 56)?;
        let fallback = if reply.is_empty() {
            "Confirmed.".to_string()
        } else {
            reply
        };
        neg_raw.push(SegmentedTrajectory {
            kind: "passthrough_retain",
            segments: protocol.render_passthrough_segments(np, &fallback),
        });
    }

    // Stratified interleaving (`3` positive : `1` negative per mini-batch of `4`)
    let mut mixed_pos = Vec::with_capacity(algo_raw.len() + kb_raw.len());
    let max_p = algo_raw.len().max(kb_raw.len());
    for i in 0..max_p {
        if i < algo_raw.len() {
            mixed_pos.push(&algo_raw[i]);
        }
        if i < kb_raw.len() {
            mixed_pos.push(&kb_raw[i]);
        }
    }
    let mut ordered = Vec::with_capacity(mixed_pos.len() + neg_raw.len());
    let mut p_i = 0usize;
    let mut n_i = 0usize;
    while p_i < mixed_pos.len() || n_i < neg_raw.len() {
        for _ in 0..3 {
            if p_i < mixed_pos.len() {
                ordered.push(encode_trajectory(tokenizer, mixed_pos[p_i])?);
                p_i += 1;
            }
        }
        if n_i < neg_raw.len() {
            ordered.push(encode_trajectory(tokenizer, &neg_raw[n_i])?);
            n_i += 1;
        }
    }
    Ok(ordered)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalReflexTurnResult {
    pub spontaneous_passthrough: bool,
    pub visible_output: String,
    pub thought_trace: String,
    pub thought_tokens: usize,
    pub visible_tokens: usize,
    pub total_generated_tokens: usize,
    pub vpy_fences_executed: usize,
    pub vpy_kb_calls: usize,
    pub vpy_exec_us_total: f64,
    pub total_turn_ms: f64,
    pub decode_tok_per_s: f64,
    pub visible_output_clean_no_leak: bool,
}

/// Executes a `0`-prompt single-stage `ComputeReflex` turn across any `ReflexBoundaryProtocol`.
pub fn execute_universal_zero_prompt_reflex_turn(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    enable_vpy_kernel: bool,
    user_prompt: &str,
    max_visible_tokens: usize,
) -> Result<UniversalReflexTurnResult> {
    let t_turn = Instant::now();
    model.reset_runtime_state();
    let raw_prefix = protocol.render_zero_prompt_prefix(user_prompt);
    let prompt_i32: Vec<i32> = tokenizer
        .encode(&raw_prefix, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();

    let eos_ids = model.eos_token_ids();
    let mut extra_stops = Vec::new();
    for &st in protocol.stop_strings() {
        if let Ok(v) = tokenizer.encode(st, false)
            && v.len() == 1
        {
            extra_stops.push(v[0] as i32);
        }
    }

    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
    let logits = model.forward(&in_arr, &mut caches, None);
    let mut cur_tok = argmax_last(&logits);

    let mut vm = VirtualPyVm::default();
    vm.set_kb_lookup(Some(kb.as_virtual_python_kb_callback()));

    let mut all_ids: Vec<u32> = Vec::with_capacity(384);
    let mut in_thought = true;
    let mut thought_toks = 0usize;
    let mut vis_toks = 0usize;
    let mut model_sampled_toks = 0usize;
    let mut vpy_fences = 0usize;
    let mut vpy_us = 0.0f64;
    let mut last_checked_len = 0usize;
    let max_thought_tokens = 140usize;
    let total_budget = max_thought_tokens + max_visible_tokens;
    let close_marker = protocol.thought_close_marker();

    let t_dec = Instant::now();
    while model_sampled_toks < total_budget {
        if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
            break;
        }
        all_ids.push(cur_tok as u32);
        model_sampled_toks += 1;

        let decoded = tokenizer.decode(&all_ids, false).unwrap_or_default();
        if !in_thought && protocol.stop_strings().iter().any(|s| decoded.ends_with(s)) {
            break;
        }

        if in_thought {
            thought_toks += 1;
            if decoded.contains(close_marker) {
                in_thought = false;
            } else if enable_vpy_kernel && vpy_fences < 3 {
                let trimmed = decoded.trim_end_matches([' ', '\t']);
                if decoded.len() > last_checked_len
                    && decoded.contains("```python")
                    && (trimmed.ends_with("```") || trimmed.ends_with("```\n"))
                {
                    let prev_kb = vm.kb_queries_executed();
                    if let Some(rep) = vm.intercept_closed_code_block_report(trimmed) {
                        last_checked_len = decoded.len();
                        vpy_fences += 1;
                        vpy_us += rep.elapsed_us;
                        let did_kb = vm.kb_queries_executed() > prev_kb;
                        let out_body = if rep.ok {
                            let s = rep.output.trim();
                            if s.is_empty() {
                                if did_kb {
                                    "(no matching record in knowledge base)".to_string()
                                } else {
                                    "(empty stdout; call print(...))".to_string()
                                }
                            } else {
                                s.to_string()
                            }
                        } else {
                            format!(
                                "Error: {}",
                                rep.error.unwrap_or_else(|| "execution error".to_string())
                            )
                        };
                        let leading_nl = if decoded.ends_with('\n') { "" } else { "\n" };
                        let splice = format!("{leading_nl}```output\n{out_body}\n```\n");
                        let sp_u32 = tokenizer.encode(&splice, false)?;
                        if !sp_u32.is_empty() {
                            let mut feed_i32 = Vec::with_capacity(1 + sp_u32.len());
                            feed_i32.push(cur_tok);
                            for &u in &sp_u32 {
                                all_ids.push(u);
                                feed_i32.push(u as i32);
                            }
                            last_checked_len = tokenizer
                                .decode(&all_ids, false)
                                .unwrap_or_default()
                                .len();
                            let feed_arr = mlxcel_core::from_slice_i32(
                                &feed_i32,
                                &[1, feed_i32.len() as i32],
                            );
                            let sp_lg = model.forward(&feed_arr, &mut caches, None);
                            cur_tok = argmax_last(&sp_lg);
                            continue;
                        }
                    }
                }
            }

            if in_thought && thought_toks >= max_thought_tokens {
                in_thought = false;
                let close_u32 = tokenizer.encode(protocol.forced_thought_close_splice(), false)?;
                if !close_u32.is_empty() {
                    let mut feed_i32 = Vec::with_capacity(1 + close_u32.len());
                    feed_i32.push(cur_tok);
                    for &u in &close_u32 {
                        all_ids.push(u);
                        feed_i32.push(u as i32);
                    }
                    let feed_arr =
                        mlxcel_core::from_slice_i32(&feed_i32, &[1, feed_i32.len() as i32]);
                    let sp_lg = model.forward(&feed_arr, &mut caches, None);
                    cur_tok = argmax_last(&sp_lg);
                    continue;
                }
            }
        } else {
            vis_toks += 1;
            if vis_toks >= max_visible_tokens {
                break;
            }
        }

        if model_sampled_toks >= total_budget {
            break;
        }
        let s_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        cur_tok = argmax_last(&s_lg);
    }

    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let total_turn_ms = t_turn.elapsed().as_secs_f64() * 1000.0;
    let raw_gen = tokenizer.decode(&all_ids, false).unwrap_or_default();
    let (thought_trace, visible_output) = protocol.split_thought_and_visible(&raw_gen);
    let spontaneous_passthrough = thought_trace.is_empty() && vpy_fences == 0;
    let tps = if model_sampled_toks > 1 && dec_ms > 0.0 {
        ((model_sampled_toks - 1) as f64) / (dec_ms / 1000.0)
    } else {
        0.0
    };

    Ok(UniversalReflexTurnResult {
        spontaneous_passthrough,
        visible_output: visible_output.clone(),
        thought_trace,
        thought_tokens: thought_toks,
        visible_tokens: vis_toks,
        total_generated_tokens: model_sampled_toks,
        vpy_fences_executed: vpy_fences,
        vpy_kb_calls: vm.kb_queries_executed(),
        vpy_exec_us_total: vpy_us,
        total_turn_ms,
        decode_tok_per_s: tps,
        visible_output_clean_no_leak: check_visible_output_clean(&visible_output),
    })
}

// =============================================================================
// Cartridge 2 & 3: `1`-Forward-Pass `0`-Thought Specialized API Scoring Helper
// (`JevReflex` System-One Typed Decision API & `ModerationReflex` Guardrail API)
// =============================================================================

/// Scores a finite set of single-token labels (e.g. `["A", "B"]` or `["A", "B", "C", "D"]`
/// or `["0", "1", "2", "3", "4"]`) in **1 single prefill forward pass (`0` thought tokens)**
/// at the exact post-thought-close visible token boundary!
/// Returns `(predicted_index, calibrated_softmax_probs_over_candidates, elapsed_ms)`.
pub fn score_single_pass_zero_thought_api(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    user_prompt: &str,
    candidate_labels: &[&str],
) -> Result<(usize, Vec<f64>, f64)> {
    let t0 = Instant::now();
    model.reset_runtime_state();
    let eval_prefix = protocol.render_forced_passthrough_prefix(user_prompt);
    let ids: Vec<i32> = tokenizer
        .encode(&eval_prefix, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();

    let mut cand_tok_ids = Vec::with_capacity(candidate_labels.len());
    for &lbl in candidate_labels {
        let enc = tokenizer.encode(lbl, false)?;
        let tid = *enc
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty encoding for label {lbl}"))? as usize;
        cand_tok_ids.push(tid);
    }

    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let logits = model.forward(&in_arr, &mut caches, None);
    let ls = mlxcel_core::array_shape(&logits);
    let last_t = (ls[1] - 1).max(0);
    let last_row = mlxcel_core::astype(
        &mlxcel_core::slice(&logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]),
        dtype::FLOAT32,
    );
    mlxcel_core::eval(&last_row);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut vec_l = mlxcel_core::utils::array_to_vec_f32(&last_row);
    let maybe_sv = ACTIVE_SPARSE_SUBVOCAB_INFER.with(|c| c.borrow().clone());
    if let Some(sv) = maybe_sv
        && let Some(mut norm_row) = crate::special::layer_embed::take_last_final_norm_row_f32()
    {
        let rms = (norm_row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / (norm_row.len().max(1) as f64))
            .sqrt();
        if rms > 2.5 {
            let inv = (1.0 / rms) as f32;
            for v in &mut norm_row {
                *v *= inv;
            }
        }
        sv.apply_to_last_logits_vec(&mut vec_l, &norm_row);
    }
    let mut raw_scores = Vec::with_capacity(cand_tok_ids.len());
    let mut max_s = f64::NEG_INFINITY;
    for &tid in &cand_tok_ids {
        let s = *vec_l.get(tid).unwrap_or(&-1e9) as f64;
        if s > max_s {
            max_s = s;
        }
        raw_scores.push(s);
    }
    let exps: Vec<f64> = raw_scores.iter().map(|&s| (s - max_s).exp()).collect();
    let sum_e: f64 = exps.iter().sum::<f64>().max(1e-18);
    let probs: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();
    let mut best_i = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > probs[best_i] {
            best_i = i;
        }
    }
    Ok((best_i, probs, elapsed_ms))
}

// =============================================================================
// White-Box 3-Factor LoRA Locus/Pattern Pinpoint Selector (`J_LoRA(l, m)`) &
// Neighbor-Deprojected Concept-Subspace `A`-Initialization (`ConceptPinpointInit`)
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraProjectionPinpointScore {
    pub target_idx: usize,
    pub prefix: String,
    pub layer_idx: usize,
    pub depth_ratio: f64,
    pub module_kind: String,
    pub params: usize,
    pub d_concept_layer: f64,
    pub gamma_grad_per_sqrt_param: f64,
    pub s_ortho_neighbor: f64,
    pub j_lora_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraDepthBandSummary {
    pub layer_idx: usize,
    pub depth_ratio: f64,
    pub d_concept_deprojected: f64,
    pub mean_gamma_leverage: f64,
    pub mean_s_ortho: f64,
    pub mean_j_lora: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraPinpointDiscoveryReport {
    pub scan_elapsed_ms: f64,
    pub num_candidate_projections: usize,
    pub selected_top_k: usize,
    pub selected_trainable_params: usize,
    pub selected_bf16_bytes: usize,
    pub blind_top4_params: usize,
    pub param_reduction_vs_top4_pct: f64,
    pub optimal_peak_layer: usize,
    pub optimal_peak_depth_ratio: f64,
    pub mean_selected_depth_ratio: f64,
    pub module_family_counts: BTreeMap<String, usize>,
    pub step1_grad_norm_kaiming: f64,
    pub step1_grad_norm_concept_pinpoint: f64,
    pub step1_grad_amplification_ratio: f64,
    pub depth_band_curve: Vec<LoraDepthBandSummary>,
    pub top_selected_projections: Vec<LoraProjectionPinpointScore>,
}

/// Returns candidate physical layers spanning `[~0.22L, ~0.42L, ~0.58L, ~0.75L]` plus `[L-4..L-1]`
/// (for `Inkling-2-Mini` `24L` looped MoE, scans all `6` postlude layers `18..24`; for `Qwen4-35B`
/// `30 GDN + 10 QSA`, scans QSA full-attention blocks `{7, 15, 23, 27, 31, 35, 39}`).
pub fn candidate_pinpoint_layers_for_model(
    num_phys_layers: usize,
    is_inkling_looped: bool,
    model_type: &str,
) -> Vec<usize> {
    if is_inkling_looped {
        return (18..num_phys_layers).collect();
    }
    if model_type.contains("qwen4") {
        return vec![7, 15, 23, 27, 31, 35, 39]
            .into_iter()
            .filter(|&l| l < num_phys_layers)
            .collect();
    }
    if model_type.contains("qwen3_5") {
        // Interleaves `FullAttention` landmarks (`15, 27, 39, 47, 51, 55, 59, 63`) and
        // `GatedDeltaNet` linear-attention blocks (`58, 60, 61, 62`) so `J_LoRA` directly compares
        // linear-recurrent vs. full-attention Jacobian sensitivity inside `Qwen3.8-27B`!
        let mut set = std::collections::BTreeSet::new();
        for l in [15usize, 27, 39, 47, 51, 55, 58, 59, 60, 61, 62, 63] {
            if l < num_phys_layers {
                set.insert(l);
            }
        }
        for idx in num_phys_layers.saturating_sub(4)..num_phys_layers {
            set.insert(idx);
        }
        return set.into_iter().collect();
    }
    if model_type.contains("gemma4") {
        let mut set = std::collections::BTreeSet::new();
        // Top-quarter Global Full-Attention Hubs (`[35, 41, 47]` on `48L 12B`, `[23, 29]` on `30L 26B-A4B`)
        // plus top-4 decision layers `[L-4..L-1]` so `Top-12` projections concentrate in the late decision zone!
        let stride = if num_phys_layers == 35 { 5usize } else { 6usize };
        let mut g = stride - 1;
        while g < num_phys_layers {
            if g * 4 >= num_phys_layers * 3 {
                set.insert(g);
            }
            g += stride;
        }
        for idx in num_phys_layers.saturating_sub(4)..num_phys_layers {
            set.insert(idx);
        }
        return set.into_iter().collect();
    }
    if model_type.contains("kanana2_o") || model_type.contains("muse_glimmer") {
        let mut set = std::collections::BTreeSet::new();
        // 3:1 SWA + Global Full-Attention Hubs (`3, 7, 11, 15, ...`)
        let mut g = 3usize;
        while g < num_phys_layers {
            if g * 3 >= num_phys_layers {
                set.insert(g);
            }
            g += 4;
        }
        for idx in num_phys_layers.saturating_sub(4)..num_phys_layers {
            set.insert(idx);
        }
        return set.into_iter().collect();
    }
    let mut set = std::collections::BTreeSet::new();
    for pct in [22usize, 42, 58, 75] {
        let idx = ((num_phys_layers * pct) / 100).min(num_phys_layers.saturating_sub(1));
        set.insert(idx);
    }
    for idx in num_phys_layers.saturating_sub(4)..num_phys_layers {
        set.insert(idx);
    }
    set.into_iter().collect()
}

pub fn parse_layer_and_module_kind(prefix: &str) -> Option<(usize, &'static str)> {
    let after = prefix
        .split(".layers.")
        .nth(1)
        .or_else(|| prefix.strip_prefix("layers."))?;
    let (idx_s, rest) = after.split_once('.')?;
    let layer_idx = idx_s.parse::<usize>().ok()?;
    let kind = match rest {
        "self_attn.q_proj" => "attn.q_proj",
        "self_attn.k_proj" => "attn.k_proj",
        "self_attn.v_proj" => "attn.v_proj",
        "self_attn.o_proj" => "attn.o_proj",
        "self_attn.gate_proj" => "attn.gate_proj",
        "linear_attn.in_proj_qkv" => "gdn.in_proj_qkv",
        "linear_attn.in_proj_z" => "gdn.in_proj_z",
        "linear_attn.out_proj" => "gdn.out_proj",
        "mlp.gate_proj" | "mlp.shared_expert.gate_proj" => "mlp.gate_proj",
        "mlp.up_proj" | "mlp.shared_expert.up_proj" => "mlp.up_proj",
        "mlp.down_proj" | "mlp.shared_expert.down_proj" => "mlp.down_proj",
        _ => return None,
    };
    Some((layer_idx, kind))
}

fn capture_last_token_hidden_at_layer(
    model: &LoadedModel,
    token_ids: &[i32],
    phys_layer: usize,
) -> Result<Vec<f32>> {
    let seq_len = token_ids.len() as i32;
    let in_arr = mlxcel_core::from_slice_i32(token_ids, &[1, seq_len]);
    let h_3d = match model {
        LoadedModel::Qwen3(q3) => q3.forward_prefix_frozen(&in_arr, phys_layer),
        LoadedModel::Kanana2O(k2) => k2
            .inner_text_model()
            .forward_prefix_frozen(&in_arr, phys_layer),
        LoadedModel::MuseGlimmer(mg) => mg
            .inner_text_model()
            .forward_prefix_frozen(&in_arr, phys_layer),
        LoadedModel::MuseGlimmerVLM(vlm) => vlm
            .text
            .inner_text_model()
            .forward_prefix_frozen(&in_arr, phys_layer),
        LoadedModel::Inkling2VLM(vlm) => {
            // Postlude physical layer `18..24` maps to visit `42 + (phys_layer - 18)`
            let visit = 42 + phys_layer.saturating_sub(18);
            vlm.text.forward_postlude_prefix_frozen(&in_arr, visit).0
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let (streams, _) = vlm
                .text_model
                .forward_prefix_streams_frozen(&in_arr, phys_layer);
            vlm.text_model.collapse_streams(&streams, false)
        }
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            let (tm, _) = extract_gemma4_text_model(model)?;
            return Ok(tm.capture_layer_entry_last_token(token_ids, phys_layer));
        }
        _ if extract_qwen35_text_model(model).is_some() => {
            extract_qwen35_text_model(model)
                .unwrap()
                .forward_prefix_frozen(&in_arr, phys_layer)
        }
        _ => bail!("Unsupported LoadedModel for capture_last_token_hidden_at_layer"),
    };
    let s = mlxcel_core::array_shape(&h_3d);
    let last_t = (s[1] - 1).max(0);
    let h_dim = s[2];
    let last = mlxcel_core::astype(
        &mlxcel_core::slice(&h_3d, &[0, last_t, 0], &[1, last_t + 1, h_dim]),
        dtype::FLOAT32,
    );
    mlxcel_core::eval(&last);
    Ok(mlxcel_core::utils::array_to_vec_f32(&last))
}

pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

pub(crate) fn normalize_f64(v: &mut [f64]) -> f64 {
    let n = dot_f64(v, v).sqrt();
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    n
}

/// Modified Gram-Schmidt orthonormalization of up to `max_basis` directions in `R^D`.
pub(crate) fn mgs_orthonormal_basis(vectors: &[Vec<f64>], max_basis: usize) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(max_basis);
    for raw in vectors {
        if basis.len() >= max_basis {
            break;
        }
        let mut v = raw.clone();
        for u in &basis {
            let proj = dot_f64(&v, u);
            for (vi, &ui) in v.iter_mut().zip(u.iter()) {
                *vi -= proj * ui;
            }
        }
        if normalize_f64(&mut v) > 1e-7 {
            basis.push(v);
        }
    }
    basis
}

pub(crate) fn project_onto_nullspace(v: &[f64], null_basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for u in null_basis {
        let proj = dot_f64(&out, u);
        for (oi, &ui) in out.iter_mut().zip(u.iter()) {
            *oi -= proj * ui;
        }
    }
    out
}

/// Runs the **3-Factor White-Box LoRA Pinpoint Selector (`J_LoRA(l, m) = D_concept * Gamma * S_ortho`)**
/// across all candidate `(layer, projection)` modules in `< 2.5 seconds`:
/// 1. `D_concept(l)`: Neighbor-nullspace-deprojected Fisher discriminability of hidden representations
///    entering layer `l` on `pos_probe_trajs` vs `neighbor_probe_trajs` (`Null(U_neighbor^T)`).
/// 2. `Gamma(l, m)`: Exact Step-0 (`B = 0`) Frobenius Jacobian leverage `||grad_B L_task||_F / sqrt(|B|)`
///    measured in a single VJP probe.
/// 3. `S_ortho(l, m)`: `1 - cos^2(grad_B L_task, grad_B L_neighbor)` collateral orthogonality.
///
/// Also constructs the **Neighbor-Deprojected Concept-Subspace `A`-Initialization (`theta_concept`)**
/// (`B = 0` exact Base identity at Step 0, columns of `A` seeded with `MGS(Pi_{Null(U_neighbor^T)} Delta H_+)`!)
/// and measures the exact Step-1 gradient norm amplification vs isotropic Kaiming `A`!
pub fn discover_optimal_lora_pinpoint_and_concept_init(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    total_theta_len: usize,
    num_phys_layers: usize,
    is_inkling_looped: bool,
    pos_probe_trajs: &[EncodedTrajectory],
    neighbor_probe_trajs: &[EncodedTrajectory],
    top_k_select: usize,
    seed: u64,
) -> Result<(Vec<bool>, Vec<f32>, Vec<f32>, LoraPinpointDiscoveryReport)> {
    discover_optimal_lora_pinpoint_and_concept_init_filtered(
        model,
        scale_handle,
        all_targets,
        total_theta_len,
        num_phys_layers,
        is_inkling_looped,
        pos_probe_trajs,
        neighbor_probe_trajs,
        top_k_select,
        None,
        seed,
    )
}

pub fn discover_optimal_lora_pinpoint_and_concept_init_filtered(
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    total_theta_len: usize,
    num_phys_layers: usize,
    is_inkling_looped: bool,
    pos_probe_trajs: &[EncodedTrajectory],
    neighbor_probe_trajs: &[EncodedTrajectory],
    top_k_select: usize,
    min_depth_ratio_filter: Option<f64>,
    seed: u64,
) -> Result<(Vec<bool>, Vec<f32>, Vec<f32>, LoraPinpointDiscoveryReport)> {
    let t0 = Instant::now();
    scale_handle.set(0.0);

    // Collect distinct candidate physical layers present in `all_targets`
    let mut cand_layers_set = std::collections::BTreeSet::new();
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
        bail!("No layer projections found in all_targets");
    }

    // ── Factor 1: `D_concept(l)` & Neighbor-Deprojected Concept Subspace Basis per Layer ──
    let n_pos_scan = pos_probe_trajs.len().min(6).max(1);
    let n_nb_scan = neighbor_probe_trajs.len().min(6).max(1);

    let mut layer_d_concept: BTreeMap<usize, f64> = BTreeMap::new();
    let mut layer_deproj_basis: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();

    for &l_idx in &cand_layers {
        let mut pos_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_pos_scan);
        let mut nb_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_nb_scan);
        for tr in pos_probe_trajs.iter().take(n_pos_scan) {
            let cut = tr.sup_input_positions.first().copied().unwrap_or(tr.token_ids.len() - 1) + 1;
            let h = capture_last_token_hidden_at_layer(model, &tr.token_ids[..cut], l_idx)?;
            pos_vecs.push(h.into_iter().map(|v| v as f64).collect());
        }
        for tr in neighbor_probe_trajs.iter().take(n_nb_scan) {
            let cut = tr.sup_input_positions.first().copied().unwrap_or(tr.token_ids.len() - 1) + 1;
            let h = capture_last_token_hidden_at_layer(model, &tr.token_ids[..cut], l_idx)?;
            nb_vecs.push(h.into_iter().map(|v| v as f64).collect());
        }
        let dim = pos_vecs[0].len();
        let mut mu_pos = vec![0.0f64; dim];
        let mut mu_nb = vec![0.0f64; dim];
        for v in &pos_vecs {
            for (m, &x) in mu_pos.iter_mut().zip(v.iter()) {
                *m += x / (pos_vecs.len() as f64);
            }
        }
        for v in &nb_vecs {
            for (m, &x) in mu_nb.iter_mut().zip(v.iter()) {
                *m += x / (nb_vecs.len() as f64);
            }
        }

        // Neighbor confounder subspace `U_neighbor` (mean + centered neighbor variations, Rank <= 3)
        let mut nb_centered = Vec::with_capacity(nb_vecs.len());
        for v in &nb_vecs {
            let diff: Vec<f64> = v.iter().zip(mu_nb.iter()).map(|(&a, &b)| a - b).collect();
            nb_centered.push(diff);
        }
        let u_neighbor = mgs_orthonormal_basis(&nb_centered, 3);

        // Contrast vector `mu_pos - mu_nb` projected into `Null(U_neighbor^T)`!
        let raw_delta: Vec<f64> = mu_pos
            .iter()
            .zip(mu_nb.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let delta_perp = project_onto_nullspace(&raw_delta, &u_neighbor);
        let num_norm = dot_f64(&delta_perp, &delta_perp).sqrt();

        let mut var_sum = 0.0f64;
        for v in &pos_vecs {
            let d: f64 = v
                .iter()
                .zip(mu_pos.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            var_sum += d / (pos_vecs.len() as f64);
        }
        for v in &nb_vecs {
            let d: f64 = v
                .iter()
                .zip(mu_nb.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            var_sum += d / (nb_vecs.len() as f64);
        }
        let d_concept = num_norm / (var_sum.sqrt() + 1e-6);
        layer_d_concept.insert(l_idx, d_concept);

        // Build full deprojected task concept basis: `[delta_perp, pos_i - mu_nb projected to Null(U_nb^T)]`
        let mut cand_dirs = Vec::with_capacity(1 + pos_vecs.len());
        cand_dirs.push(delta_perp);
        for v in &pos_vecs {
            let d: Vec<f64> = v.iter().zip(mu_nb.iter()).map(|(&a, &b)| a - b).collect();
            cand_dirs.push(project_onto_nullspace(&d, &u_neighbor));
        }
        let deproj_basis = mgs_orthonormal_basis(&cand_dirs, 8);
        layer_deproj_basis.insert(l_idx, deproj_basis);
    }

    // ── Factor 2 & 3: 1-Step Zero-`B` Exact Jacobian Probe (`Gamma(l, m)` & `S_ortho(l, m)`) ──
    let min_split = if is_inkling_looped {
        42 + cand_layers[0].saturating_sub(18)
    } else {
        cand_layers[0]
    };
    let all_true = vec![true; all_targets.len()];
    let probe_theta =
        init_zero_b_theta_for_active_targets(all_targets, total_theta_len, &all_true, seed);
    let probe_primal = mlxcel_core::from_slice_f32(&probe_theta, &[total_theta_len as i32]);

    let mut pos_cached = Vec::new();
    let pos_slice: Vec<EncodedTrajectory> = pos_probe_trajs
        .iter()
        .take(4)
        .map(|e| EncodedTrajectory {
            kind: e.kind,
            token_ids: e.token_ids.clone(),
            sup_input_positions: e.sup_input_positions.clone(),
        })
        .collect();
    for tr in &pos_slice {
        pos_cached.push(build_cached_example(model, tr, min_split)?);
    }
    let mut nb_cached = Vec::new();
    let nb_slice: Vec<EncodedTrajectory> = neighbor_probe_trajs
        .iter()
        .take(4)
        .map(|e| EncodedTrajectory {
            kind: e.kind,
            token_ids: e.token_ids.clone(),
            sup_input_positions: e.sup_input_positions.clone(),
        })
        .collect();
    for tr in &nb_slice {
        nb_cached.push(build_cached_example(model, tr, min_split)?);
    }
    let pos_sv = build_active_subvocab_cache_for_examples(model, &pos_slice, &mut pos_cached, &[]);
    let nb_sv = build_active_subvocab_cache_for_examples(model, &nb_slice, &mut nb_cached, &[]);

    scale_handle.set(1.0);
    let eval_grad = |items: &[CachedUniversalExample],
                     sv_opt: Option<&ActiveSubVocabCache>,
                     primal_arr: &MlxArray|
     -> Result<Vec<f32>> {
        let _ag = AutogradGuard::enter();
        let (_l, g_arr) = mlxcel_core::value_and_grad_1(primal_arr, |traced| {
            let _tg = unsafe { TracedLoraThetaGuard::enter(traced) };
            let mut sum_l: Option<UniquePtr<MlxArray>> = None;
            for it in items {
                let li = single_example_suffix_loss_with_subvocab(model, it, sv_opt, None);
                sum_l = Some(match sum_l {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            let sc =
                mlxcel_core::multiply_scalar(&sum_l.expect("non-empty"), 1.0 / (items.len() as f32));
            mlxcel_core::reshape(&sc, &[])
        })
        .map_err(|e| anyhow::anyhow!("Pinpoint Jacobian probe VJP failed: {e}"))?;
        drop(_ag);
        mlxcel_core::eval(&g_arr);
        let raw = mlxcel_core::array_to_raw_bytes(&g_arr);
        let mut out = Vec::with_capacity(total_theta_len);
        for c in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            out.push(if v.is_finite() { v } else { 0.0 });
        }
        Ok(out)
    };

    let g_pos = eval_grad(&pos_cached, pos_sv.as_ref(), &probe_primal)?;
    let g_nb = eval_grad(&nb_cached, nb_sv.as_ref(), &probe_primal)?;

    let mut proj_scores: Vec<LoraProjectionPinpointScore> = Vec::with_capacity(all_targets.len());
    for (t_idx, t) in all_targets.iter().enumerate() {
        let Some((l_idx, m_kind)) = target_meta[t_idx] else {
            continue;
        };
        let b_len = t.rank * t.out_features;
        let b_pos = &g_pos[t.b_offset..t.b_offset + b_len];
        let b_nb = &g_nb[t.b_offset..t.b_offset + b_len];
        let mut n_pos_sq = 0.0f64;
        let mut n_nb_sq = 0.0f64;
        let mut dot_pn = 0.0f64;
        for (&gp, &gn) in b_pos.iter().zip(b_nb.iter()) {
            let p = gp as f64;
            let n = gn as f64;
            n_pos_sq += p * p;
            n_nb_sq += n * n;
            dot_pn += p * n;
        }
        let params = (t.in_features + t.out_features) * t.rank;
        let gamma = n_pos_sq.sqrt() / ((b_len as f64).sqrt().max(1.0));
        let cos_sq = if n_pos_sq > 1e-18 && n_nb_sq > 1e-18 {
            ((dot_pn * dot_pn) / (n_pos_sq * n_nb_sq)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let s_ortho = (1.0 - cos_sq).max(0.05);
        let d_c = *layer_d_concept.get(&l_idx).unwrap_or(&0.1);
        let depth_ratio = ((l_idx + 1) as f64) / (num_phys_layers as f64);
        let j_lora = d_c * gamma * s_ortho;

        proj_scores.push(LoraProjectionPinpointScore {
            target_idx: t_idx,
            prefix: t.prefix.clone(),
            layer_idx: l_idx,
            depth_ratio,
            module_kind: m_kind.to_string(),
            params,
            d_concept_layer: d_c,
            gamma_grad_per_sqrt_param: gamma,
            s_ortho_neighbor: s_ortho,
            j_lora_score: j_lora,
        });
    }

    // Aggregate per-layer depth-band curve
    let mut depth_band_curve = Vec::with_capacity(cand_layers.len());
    for &l_idx in &cand_layers {
        let rows: Vec<&LoraProjectionPinpointScore> =
            proj_scores.iter().filter(|r| r.layer_idx == l_idx).collect();
        if rows.is_empty() {
            continue;
        }
        let n_r = rows.len() as f64;
        depth_band_curve.push(LoraDepthBandSummary {
            layer_idx: l_idx,
            depth_ratio: ((l_idx + 1) as f64) / (num_phys_layers as f64),
            d_concept_deprojected: rows[0].d_concept_layer,
            mean_gamma_leverage: rows.iter().map(|r| r.gamma_grad_per_sqrt_param).sum::<f64>() / n_r,
            mean_s_ortho: rows.iter().map(|r| r.s_ortho_neighbor).sum::<f64>() / n_r,
            mean_j_lora: rows.iter().map(|r| r.j_lora_score).sum::<f64>() / n_r,
        });
    }

    // On Gemma-4, VJP uses polynomial `differentiable_geglu_approx` inside `mlp.{gate,up}_proj`
    // while inference executes compiled exact-`erf` GeGLU; restricting Gemma-4 selection to all 5
    // bit-exact post-GeGLU / attention projections (`attn.{q,k,v,o}_proj`, `mlp.down_proj`)
    // eliminates VJP-to-inference activation drift AND keeps `in_features == H` (`q/k/v_proj`)
    // eligible for `Null(U_neighbor^T)` Concept-Init even on KV-shared (`E4B`) and wide-head (`12B/26B/31B`) stacks!
    let is_gemma4 = matches!(
        model,
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_)
    );
    if is_gemma4 {
        let spine_cnt = proj_scores
            .iter()
            .filter(|r| {
                matches!(
                    r.module_kind.as_str(),
                    "attn.q_proj"
                        | "attn.k_proj"
                        | "attn.v_proj"
                        | "attn.o_proj"
                        | "mlp.down_proj"
                )
            })
            .count();
        if spine_cnt >= 4 {
            proj_scores.retain(|r| {
                matches!(
                    r.module_kind.as_str(),
                    "attn.q_proj"
                        | "attn.k_proj"
                        | "attn.v_proj"
                        | "attn.o_proj"
                        | "mlp.down_proj"
                )
            });
        }
    }

    // Sort projections by `J_LoRA(l, m)` descending (respecting optional `min_depth_ratio_filter`) and pick `Top-K`!
    if let Some(min_rho) = min_depth_ratio_filter {
        let eligible_cnt = proj_scores.iter().filter(|r| r.depth_ratio >= min_rho).count();
        if eligible_cnt >= 1 {
            proj_scores.retain(|r| r.depth_ratio >= min_rho);
        }
    }
    proj_scores.sort_by(|a, b| {
        b.j_lora_score
            .partial_cmp(&a.j_lora_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let k_eff = top_k_select.min(proj_scores.len()).max(1);
    let mut selected_mask = vec![false; all_targets.len()];
    let mut mod_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut sel_params = 0usize;
    let mut sum_rho = 0.0f64;
    for r in proj_scores.iter().take(k_eff) {
        selected_mask[r.target_idx] = true;
        sel_params += r.params;
        sum_rho += r.depth_ratio;
        *mod_counts.entry(r.module_kind.clone()).or_insert(0) += 1;
    }

    let top4_layers: Vec<usize> = if is_inkling_looped {
        vec![20, 21, 22, 23]
    } else {
        (num_phys_layers.saturating_sub(4)..num_phys_layers).collect()
    };
    let blind_top4_params: usize = all_targets
        .iter()
        .filter(|t| LoraAdaptationLocus::Top4AttnMlpNoHead.matches_prefix(&t.prefix, &top4_layers))
        .map(|t| (t.in_features + t.out_features) * t.rank)
        .sum();
    let param_red_pct = if blind_top4_params > 0 && blind_top4_params >= sel_params {
        100.0 * ((blind_top4_params - sel_params) as f64) / (blind_top4_params as f64)
    } else {
        0.0
    };

    // ── Construct Kaiming `theta` vs Neighbor-Deprojected Concept-Pinpoint `theta` ──
    let theta_kaiming = init_zero_b_theta_for_active_targets(
        all_targets,
        total_theta_len,
        &selected_mask,
        seed ^ 0xA5A5_5A5A,
    );
    let mut theta_concept = theta_kaiming.clone();

    // Seed columns of `A` (`[in_features, rank]`) with `Null(U_neighbor^T)` unit concept directions
    // scaled to match `||col||_2 = 1.0` (exact same Frobenius norm as Kaiming `std = 1/sqrt(in_f)`!)
    for (t_idx, t) in all_targets.iter().enumerate() {
        if !selected_mask[t_idx] {
            continue;
        }
        let Some((l_idx, _)) = target_meta[t_idx] else {
            continue;
        };
        let Some(basis) = layer_deproj_basis.get(&l_idx) else {
            continue;
        };
        if basis.is_empty() || basis[0].len() != t.in_features {
            continue;
        }
        let n_cols = basis.len().min(t.rank);
        for col in 0..n_cols {
            let dir = &basis[col];
            for row in 0..t.in_features {
                theta_concept[t.a_offset + row * t.rank + col] = dir[row] as f32;
            }
        }
        // Orthogonalize remaining `n_cols..rank` random columns against `U_neighbor` + `basis`!
        for col in n_cols..t.rank {
            let mut v: Vec<f64> = (0..t.in_features)
                .map(|row| theta_concept[t.a_offset + row * t.rank + col] as f64)
                .collect();
            for b_vec in basis {
                let p = dot_f64(&v, b_vec);
                for (vi, &bi) in v.iter_mut().zip(b_vec.iter()) {
                    *vi -= p * bi;
                }
            }
            if normalize_f64(&mut v) > 1e-7 {
                for row in 0..t.in_features {
                    theta_concept[t.a_offset + row * t.rank + col] = v[row] as f32;
                }
            }
        }
    }

    // Measure exact Step-1 gradient norm on `selected_mask`: Kaiming vs Concept-Pinpoint!
    let kaim_arr = mlxcel_core::from_slice_f32(&theta_kaiming, &[total_theta_len as i32]);
    let conc_arr = mlxcel_core::from_slice_f32(&theta_concept, &[total_theta_len as i32]);
    let g1_kaim = eval_grad(&pos_cached, pos_sv.as_ref(), &kaim_arr)?;
    let g1_conc = eval_grad(&pos_cached, pos_sv.as_ref(), &conc_arr)?;

    let active_grad_norm = |gv: &[f32]| -> f64 {
        let mut sq = 0.0f64;
        for (ti, t) in all_targets.iter().enumerate() {
            if !selected_mask[ti] {
                continue;
            }
            let end = t.b_offset + t.rank * t.out_features;
            for &x in &gv[t.a_offset..end] {
                sq += (x as f64) * (x as f64);
            }
        }
        sq.sqrt()
    };
    let gn_kaim = active_grad_norm(&g1_kaim);
    let gn_conc = active_grad_norm(&g1_conc);
    let amp_ratio = if gn_kaim > 1e-12 {
        gn_conc / gn_kaim
    } else {
        1.0
    };

    scale_handle.set(0.0);
    drop(pos_cached);
    drop(nb_cached);
    mlxcel_core::memory::clear_cache();

    let peak_layer = proj_scores[0].layer_idx;
    let peak_rho = proj_scores[0].depth_ratio;
    let report = LoraPinpointDiscoveryReport {
        scan_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        num_candidate_projections: proj_scores.len(),
        selected_top_k: k_eff,
        selected_trainable_params: sel_params,
        selected_bf16_bytes: sel_params * 2,
        blind_top4_params,
        param_reduction_vs_top4_pct: param_red_pct,
        optimal_peak_layer: peak_layer,
        optimal_peak_depth_ratio: peak_rho,
        mean_selected_depth_ratio: sum_rho / (k_eff as f64),
        module_family_counts: mod_counts,
        step1_grad_norm_kaiming: gn_kaim,
        step1_grad_norm_concept_pinpoint: gn_conc,
        step1_grad_amplification_ratio: amp_ratio,
        depth_band_curve,
        top_selected_projections: proj_scores.into_iter().take(k_eff).collect(),
    };

    Ok((selected_mask, theta_kaiming, theta_concept, report))
}

/// Trains an arbitrary `active_mask` + custom initial `init_theta` (e.g. `theta_concept` from
/// `discover_optimal_lora_pinpoint_and_concept_init`), automatically caching the maximal
/// frozen prefix `0..min_active_layer`!
pub fn train_custom_masked_reflex_cartridge(
    model: &LoadedModel,
    base_model_id: &str,
    cartridge_out_dir: &Path,
    label: &str,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    init_theta: &[f32],
    is_inkling_looped: bool,
    rank: usize,
    lora_alpha: f32,
    trajectories: &[EncodedTrajectory],
    steps: usize,
    batch_size: usize,
    lr: f32,
) -> Result<(UniquePtr<MlxArray>, UniversalReflexTrainMetrics)> {
    let total_theta_len = init_theta.len();
    let mut adapted_set = std::collections::BTreeSet::new();
    let mut active_ranges = Vec::new();
    let mut active_projections = 0usize;
    let mut active_param_count = 0usize;

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        active_projections += 1;
        let len = (t.in_features + t.out_features) * t.rank;
        active_ranges.push((t.a_offset, t.a_offset + len));
        active_param_count += len;
        if let Some((l_idx, _)) = parse_layer_and_module_kind(&t.prefix) {
            adapted_set.insert(l_idx);
        }
    }
    if active_projections == 0 || adapted_set.is_empty() {
        bail!("train_custom_masked_reflex_cartridge got 0 active projections");
    }
    let adapted_layers: Vec<usize> = adapted_set.into_iter().collect();
    let min_phys = adapted_layers[0];
    let split_idx = if is_inkling_looped {
        42 + min_phys.saturating_sub(18)
    } else {
        min_phys
    };

    let mut theta = init_theta.to_vec();
    scale_handle.set(0.0);
    let t_pre = Instant::now();
    let mut cached = Vec::with_capacity(trajectories.len());
    for ex in trajectories {
        cached.push(build_cached_example(model, ex, split_idx)?);
    }
    let prefix_cache_sec = t_pre.elapsed().as_secs_f64();

    scale_handle.set(1.0);
    let mut m_adam = vec![0.0f32; total_theta_len];
    let mut v_adam = vec![0.0f32; total_theta_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let wd = 1e-2f32;

    let n_ex = cached.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }
        let primal = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_theta| {
            let _tg = unsafe { TracedLoraThetaGuard::enter(traced_theta) };
            let mut sum_loss: Option<UniquePtr<MlxArray>> = None;
            for &bi in &batch_indices {
                let l_i = single_example_suffix_loss(model, &cached[bi]);
                sum_loss = Some(match sum_loss {
                    None => l_i,
                    Some(acc) => mlxcel_core::add(&acc, &l_i),
                });
            }
            let scaled = mlxcel_core::multiply_scalar(
                &sum_loss.expect("non-empty"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&scaled, &[])
        })
        .map_err(|e| anyhow::anyhow!("Pinpointed VJP failed: {e}"))?;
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
        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                if g.is_finite() {
                    norm_sq += (g as f64) * (g as f64);
                }
            }
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 2.0 { (2.0 / gnorm) as f32 } else { 1.0 };
        let lr_t = if step <= 4 {
            lr * (step as f32 / 4.0)
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            lr * (0.15 + 0.85 * cos_f)
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let raw =
                    f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                let g = if raw.is_finite() { raw * clip } else { 0.0 };
                m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
                v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
                let m_hat = m_adam[idx] / bc1;
                let v_hat = v_adam[idx] / bc2;
                theta[idx] = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
            }
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let (mlx_dir, peft_dir, bf16_bytes) = export_universal_dual_cartridge(
        cartridge_out_dir,
        base_model_id,
        all_targets,
        active_mask,
        &theta,
        rank,
        lora_alpha,
        steps,
    )?;

    let trained_theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_theta_len as i32]);
    mlxcel_core::eval(&trained_theta_arr);
    drop(cached);
    mlxcel_core::memory::clear_cache();

    Ok((
        trained_theta_arr,
        UniversalReflexTrainMetrics {
            locus: label.to_string(),
            adapted_layers,
            active_projections,
            trainable_params: active_param_count,
            adapter_bf16_bytes: bf16_bytes,
            rank,
            lora_alpha,
            curriculum_examples: n_ex,
            steps,
            batch_size: b_eff,
            initial_loss: init_loss,
            final_loss,
            prefix_cache_sec,
            train_vjp_sec,
            mlx_dir: mlx_dir.display().to_string(),
            peft_dir: peft_dir.display().to_string(),
        },
    ))
}

/// Trains EITHER:
/// - **Scenario `S5` (`0` hidden decoder layers, `100%` trunk cached!)**: Sparse Control/Concept
///   Sub-Vocabulary Readout Delta `Delta W_ctrl in R^{|S_ctrl| x H}` ONLY (`< 0.2s` VJP!), OR
/// - **Scenario `S7` (`Optimal Minimum-Compute Hybrid`)**: Co-trains `active_mask` Upper `J_LoRA`
///   Pinpointed Projections + `Delta W_ctrl` Sparse Control-Vocab Readout in a single joint VJP!
pub fn train_reflex_with_sparse_subvocab_adapter(
    model: &LoadedModel,
    base_model_id: &str,
    cartridge_out_dir: &Path,
    label: &str,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    init_lora_theta: &[f32],
    num_phys_layers: usize,
    is_inkling_looped: bool,
    ctrl_raw_ids: &[i32],
    rank: usize,
    lora_alpha: f32,
    trajectories: &[EncodedTrajectory],
    steps: usize,
    batch_size: usize,
    lr_lora: f32,
    lr_subvocab: f32,
) -> Result<(
    UniquePtr<MlxArray>,
    Arc<TrainedSparseSubVocabAdapter>,
    UniversalReflexTrainMetrics,
)> {
    let lora_len = init_lora_theta.len();
    let mut adapted_set = std::collections::BTreeSet::new();
    let mut active_ranges = Vec::new();
    let mut active_projections = 0usize;
    let mut active_lora_params = 0usize;

    for (t, &is_act) in all_targets.iter().zip(active_mask.iter()) {
        if !is_act {
            continue;
        }
        active_projections += 1;
        let len = (t.in_features + t.out_features) * t.rank;
        active_ranges.push((t.a_offset, t.a_offset + len));
        active_lora_params += len;
        if let Some((l_idx, _)) = parse_layer_and_module_kind(&t.prefix) {
            adapted_set.insert(l_idx);
        }
    }
    let adapted_layers: Vec<usize> = adapted_set.into_iter().collect();
    let split_idx = if adapted_layers.is_empty() {
        // `0` decoder layers in VJP (`100%` of decoder trunk cached and frozen!)
        if is_inkling_looped {
            48
        } else {
            num_phys_layers
        }
    } else if is_inkling_looped {
        42 + adapted_layers[0].saturating_sub(18)
    } else {
        adapted_layers[0]
    };

    scale_handle.set(0.0);
    let t_pre = Instant::now();
    let mut cached = Vec::with_capacity(trajectories.len());
    for ex in trajectories {
        cached.push(build_cached_example(model, ex, split_idx)?);
    }
    let sv = build_active_subvocab_cache_for_examples(model, trajectories, &mut cached, ctrl_raw_ids)
        .ok_or_else(|| anyhow::anyhow!("ActiveSubVocabCache required for SparseSubVocabAdapter"))?;
    let prefix_cache_sec = t_pre.elapsed().as_secs_f64();

    let n_ctrl = sv.ctrl_raw_ids.len();
    let v_sub = sv.subvocab_ids.len();
    let h_dim = sv.hidden_size;
    let ctrl_params = n_ctrl * h_dim;
    let joint_len = lora_len + ctrl_params;

    // Constant scatter basis `[n_ctrl, v_sub]` mapping control logits into `V_sub` columns
    let mut basis_flat = vec![0.0f32; n_ctrl * v_sub];
    for (k, &sc) in sv.ctrl_sub_cols.iter().enumerate() {
        basis_flat[k * v_sub + (sc as usize)] = 1.0;
    }
    let scatter_basis = mlxcel_core::from_slice_f32(&basis_flat, &[n_ctrl as i32, v_sub as i32]);
    mlxcel_core::eval(&scatter_basis);

    let mut joint_theta = vec![0.0f32; joint_len];
    joint_theta[..lora_len].copy_from_slice(init_lora_theta);
    // Add the `[lora_len .. joint_len]` range for `Delta W_ctrl`!
    active_ranges.push((lora_len, joint_len));

    scale_handle.set(if active_projections > 0 { 1.0 } else { 0.0 });
    let mut m_adam = vec![0.0f32; joint_len];
    let mut v_adam = vec![0.0f32; joint_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let n_ex = cached.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }
        let primal = mlxcel_core::from_slice_f32(&joint_theta, &[joint_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_joint| {
            let traced_lora = mlxcel_core::slice(traced_joint, &[0], &[lora_len as i32]);
            let traced_ctrl_t = mlxcel_core::transpose_axes(
                &mlxcel_core::reshape(
                    &mlxcel_core::slice(traced_joint, &[lora_len as i32], &[joint_len as i32]),
                    &[n_ctrl as i32, h_dim as i32],
                ),
                &[1, 0],
            );
            let _tg = unsafe { TracedLoraThetaGuard::enter(&traced_lora) };
            let mut sum_loss: Option<UniquePtr<MlxArray>> = None;
            for &bi in &batch_indices {
                let l_i = single_example_suffix_loss_with_subvocab(
                    model,
                    &cached[bi],
                    Some(&sv),
                    Some((&traced_ctrl_t, &scatter_basis)),
                );
                sum_loss = Some(match sum_loss {
                    None => l_i,
                    Some(acc) => mlxcel_core::add(&acc, &l_i),
                });
            }
            let scaled = mlxcel_core::multiply_scalar(
                &sum_loss.expect("non-empty"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&scaled, &[])
        })
        .map_err(|e| anyhow::anyhow!("Joint SparseSubVocab VJP failed: {e}"))?;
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
        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                if g.is_finite() {
                    norm_sq += (g as f64) * (g as f64);
                }
            }
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 2.5 { (2.5 / gnorm) as f32 } else { 1.0 };
        let sched = if step <= 4 {
            step as f32 / 4.0
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for &(s_off, e_off) in &active_ranges {
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let raw =
                    f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                let g = if raw.is_finite() { raw * clip } else { 0.0 };
                m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
                v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
                let m_hat = m_adam[idx] / bc1;
                let v_hat = v_adam[idx] / bc2;
                let base_lr = if idx < lora_len { lr_lora } else { lr_subvocab };
                let lr_t = base_lr * sched;
                joint_theta[idx] =
                    joint_theta[idx] * (1.0 - lr_t * 1e-2) - lr_t * m_hat / (v_hat.sqrt() + eps);
            }
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let lora_only_slice = &joint_theta[..lora_len];
    let ctrl_only_slice = joint_theta[lora_len..].to_vec();

    std::fs::create_dir_all(cartridge_out_dir)?;
    let (mlx_dir_s, peft_dir_s, lora_bf16) = if active_projections > 0 {
        let (md, pd, bbytes) = export_universal_dual_cartridge(
            cartridge_out_dir,
            base_model_id,
            all_targets,
            active_mask,
            lora_only_slice,
            rank,
            lora_alpha,
            steps,
        )?;
        (md.display().to_string(), pd.display().to_string(), bbytes)
    } else {
        (
            cartridge_out_dir.display().to_string(),
            cartridge_out_dir.display().to_string(),
            0usize,
        )
    };
    let sv_meta = serde_json::json!({
        "ctrl_vocab_count": n_ctrl,
        "ctrl_raw_token_ids": sv.ctrl_raw_ids,
        "hidden_size": h_dim,
        "subvocab_bf16_bytes": ctrl_params * 2,
    });
    std::fs::write(
        cartridge_out_dir.join("sparse_subvocab_control.json"),
        serde_json::to_string_pretty(&sv_meta)?,
    )?;

    let trained_lora_arr = mlxcel_core::from_slice_f32(lora_only_slice, &[lora_len as i32]);
    mlxcel_core::eval(&trained_lora_arr);
    let sv_adapter = Arc::new(TrainedSparseSubVocabAdapter {
        ctrl_raw_ids: sv.ctrl_raw_ids,
        hidden_size: h_dim,
        delta_w_ctrl: ctrl_only_slice,
    });
    drop(cached);
    mlxcel_core::memory::clear_cache();

    let total_trainable = active_lora_params + ctrl_params;
    Ok((
        trained_lora_arr,
        sv_adapter,
        UniversalReflexTrainMetrics {
            locus: label.to_string(),
            adapted_layers,
            active_projections,
            trainable_params: total_trainable,
            adapter_bf16_bytes: lora_bf16 + ctrl_params * 2,
            rank,
            lora_alpha,
            curriculum_examples: n_ex,
            steps,
            batch_size: b_eff,
            initial_loss: init_loss,
            final_loss,
            prefix_cache_sec,
            train_vjp_sec,
            mlx_dir: mlx_dir_s,
            peft_dir: peft_dir_s,
        },
    ))
}

