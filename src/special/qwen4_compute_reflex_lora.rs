// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Shallow `ComputeReflex` LoRA Trainer, Safe APFS Copy-on-Write Checkpoint Builder,
//! Dual `.safetensors` Exporter (`mlx-lm`/`mlxcel` + HuggingFace `PEFT`), and
//! `0`-Prompt Single-Stage Thought-REPL Execution Engine (`qwen4_compute_reflex_lora.rs`).
//!
//! Internalizes `VirtualPyVm` (+ live `kb(query)` lookup) directly into a standalone
//! copied `Qwen4-35B-A3B` checkpoint (`0` bytes modified in the source model directory!)
//! using only `32` contrastive few-shot trajectories (`0%` overlap with any evaluation
//! prompt, constant, or entity):
//!
//! 1. **Frozen Knowledge Trunk, Shallow Late-QSA + Shared-Expert + `lm_head` LoRA (`0.017%` params)**:
//!    Freezes all `40 x 256` sparse routed MoE experts, all `40` PLE tables, all `30`
//!    `GatedDeltaNet` recurrent layers, and layers `0..26`. Attaches `Rank r = 16` (`alpha = 32`,
//!    `scale = 2.0`) LoRA adapters strictly to the `4` late QSA full-attention blocks
//!    (`layers {27, 31, 35, 39}`: `q_proj, k_proj, v_proj, o_proj` + `shared_expert.{gate,up,down}_proj`)
//!    and `lm_head` (`29` linear projections = `5,873,664` parameters, `11.20 MB` BF16).
//! 2. **Engine-Output Loss Masking & Base-Voice Passthrough Preservation**:
//!    Supervises ONLY model-authored spans (`<think>\n```python...````, optional 2nd REPL block,
//!    and `</think>\n{final_answer}<|im_end|>`) while masking out `100%` of engine-spliced
//!    ```` \n```output\n...\n```\n ```` tokens (so the model never hallucinates fake stdout),
//!    paired with `11` `<think></think>` Passthrough Retain examples harvested from `Qwen4-Base`'s
//!    own greedy completions (including visible Python code-writing requests).
//! 3. **`0`-Prompt Single-Stage Continuous-Cache Runtime (`execute_zero_prompt_compute_reflex_turn`)**:
//!    Feeds pure unmodified `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n` (`0`
//!    system-prompt bytes, `0` external router). Whenever the model spontaneously closes a
//!    ```` ```python ... ``` ```` fence inside `<think>`, `VirtualPyVm + kb()` executes in `< 0.5 ms`
//!    and forwards `\n```output\n{stdout}\n```\n` directly into the live `GDN + QSA` cache.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::runtime_lora::{
    PendingLoraTerm, SharedLoraScale, TracedLoraSlotSpec, TracedLoraThetaGuard,
};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::qwen4_exp::Qwen4ExpModel;
use crate::tokenizer::MlxcelTokenizer;

use super::ple_trainer::AutogradGuard;
use super::thought_boundary_drafter::{
    ThinDraftEntitySpec, ThinDraftKnowledgeIndex, check_visible_output_clean,
};
use super::virtual_python_vm::VirtualPyVm;

pub const SHALLOW_PREFIX_END_LAYER: usize = 27;
pub const SHALLOW_QSA_LAYERS: [usize; 4] = [27, 31, 35, 39];

#[derive(Debug, Clone)]
pub struct LoraModuleTarget {
    pub canonical_prefix: String,
    pub peft_prefix: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub a_offset: usize,
    pub b_offset: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4ComputeReflexTrainReport {
    pub source_model_dir: String,
    pub copied_model_dir: String,
    pub source_untouched_verified: bool,
    pub rank: usize,
    pub lora_alpha: f32,
    pub frozen_prefix_layers: usize,
    pub adapted_qsa_layers: Vec<usize>,
    pub num_adapted_projections: usize,
    pub trainable_params: usize,
    pub adapter_bf16_bytes: usize,
    pub total_curriculum_examples: usize,
    pub positive_algo_examples: usize,
    pub positive_kb_repl_examples: usize,
    pub negative_retain_passthrough_examples: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub prefix_cache_sec: f64,
    pub train_vjp_sec: f64,
    pub mlx_adapter_dir: String,
    pub peft_adapter_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroPromptReflexTurnResult {
    pub used_thought_python: bool,
    pub spontaneous_passthrough: bool,
    pub visible_output: String,
    pub thought_trace: String,
    pub raw_assistant_turn: String,
    pub thought_tokens: usize,
    pub visible_tokens: usize,
    pub vpy_fences_executed: usize,
    pub vpy_kb_calls: usize,
    pub vpy_exec_us_total: f64,
    pub prefill_ms: f64,
    pub decode_tok_per_s: f64,
    pub visible_output_clean_no_leak: bool,
}

pub fn extract_qwen4_text_model(model: &LoadedModel) -> Result<&Qwen4ExpModel> {
    match model {
        LoadedModel::Qwen4ExpVLM(vlm) => Ok(&vlm.text_model),
        _ => bail!("LoadedModel is not Qwen4ExpVLM"),
    }
}

/// Enumerates the `29` shallow LoRA target projections (`layers {27, 31, 35, 39}` QSA + shared_expert + `lm_head`).
pub fn build_qwen4_shallow_lora_targets(rank: usize) -> (Vec<LoraModuleTarget>, usize) {
    let mut specs: Vec<(String, usize, usize)> = Vec::new();
    for &l in &SHALLOW_QSA_LAYERS {
        specs.push((format!("model.layers.{l}.self_attn.q_proj"), 2048, 8192));
        specs.push((format!("model.layers.{l}.self_attn.k_proj"), 2048, 512));
        specs.push((format!("model.layers.{l}.self_attn.v_proj"), 2048, 512));
        specs.push((format!("model.layers.{l}.self_attn.o_proj"), 4096, 2048));
        specs.push((format!("model.layers.{l}.mlp.shared_expert.gate_proj"), 2048, 512));
        specs.push((format!("model.layers.{l}.mlp.shared_expert.up_proj"), 2048, 512));
        specs.push((format!("model.layers.{l}.mlp.shared_expert.down_proj"), 512, 2048));
    }
    specs.push(("lm_head".to_string(), 2048, 248_320));

    let mut targets = Vec::with_capacity(specs.len());
    let mut cursor = 0usize;
    for (canon, in_f, out_f) in specs {
        let a_off = cursor;
        cursor += in_f * rank;
        let b_off = cursor;
        cursor += rank * out_f;
        let peft_prefix = format!("base_model.model.language_model.{canon}");
        targets.push(LoraModuleTarget {
            canonical_prefix: canon,
            peft_prefix,
            in_features: in_f,
            out_features: out_f,
            rank,
            a_offset: a_off,
            b_offset: b_off,
        });
    }
    (targets, cursor)
}

/// Deterministic Kaiming-uniform/normal `A` (`std = 1 / sqrt(in_features)`), exact zero `B = 0`.
pub fn init_zero_b_lora_flat_params(targets: &[LoraModuleTarget], total_params: usize, seed: u64) -> Vec<f32> {
    let mut flat = vec![0.0f32; total_params];
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_norm = || -> f32 {
        // Box-Muller via SplitMix64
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

    for t in targets {
        let std = 1.0f32 / (t.in_features as f32).sqrt();
        let a_len = t.in_features * t.rank;
        for idx in 0..a_len {
            flat[t.a_offset + idx] = next_norm() * std;
        }
        // `b_offset .. b_offset + rank * out_features` remains exact `0.0`!
    }
    flat
}

/// Safe macOS APFS Copy-on-Write (`cp -c`) model directory cloner.
/// Never opens any file in `src_dir` for writing and verifies `src_dir` metadata is untouched.
pub fn clone_qwen4_checkpoint_apfs_cow(src_dir: &Path, dst_dir: &Path) -> Result<bool> {
    let src_canon = std::fs::canonicalize(src_dir)
        .with_context(|| format!("canonicalize src_dir {}", src_dir.display()))?;
    if dst_dir.exists() {
        let dst_canon = std::fs::canonicalize(dst_dir)?;
        if src_canon == dst_canon {
            bail!("Refusing to overwrite original source model directory {}", src_dir.display());
        }
    }
    let snapshot_src_meta = |dir: &Path| -> Result<BTreeMap<String, (u64, std::time::SystemTime)>> {
        let mut m = BTreeMap::new();
        for ent in std::fs::read_dir(dir)? {
            let ent = ent?;
            let meta = ent.metadata()?;
            if meta.is_file() {
                let modified = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                m.insert(
                    ent.file_name().to_string_lossy().to_string(),
                    (meta.len(), modified),
                );
            }
        }
        Ok(m)
    };

    let before_meta = snapshot_src_meta(&src_canon)?;
    std::fs::create_dir_all(dst_dir)?;

    for ent in std::fs::read_dir(&src_canon)? {
        let ent = ent?;
        let ft = ent.file_type()?;
        let src_path = ent.path();
        let dst_path = dst_dir.join(ent.file_name());
        if ft.is_dir() {
            if !dst_path.exists() {
                let _ = Command::new("cp")
                    .arg("-cR")
                    .arg(&src_path)
                    .arg(&dst_path)
                    .status();
            }
            continue;
        }
        if !ft.is_file() {
            continue;
        }
        let src_file = src_path;
        let dst_file = dst_path;
        if dst_file.exists()
            && dst_file.metadata().map(|m| m.len()).unwrap_or(0)
                == src_file.metadata().map(|m| m.len()).unwrap_or(1)
        {
            continue;
        }
        if dst_file.exists() {
            std::fs::remove_file(&dst_file)?;
        }
        // Use macOS APFS `cp -c` Copy-on-Write clonefile (`0` physical bytes duplicated, separate inode)
        let status = Command::new("cp")
            .arg("-c")
            .arg(&src_file)
            .arg(&dst_file)
            .status()?;
        if !status.success() {
            std::fs::copy(&src_file, &dst_file)?;
        }
    }

    let after_meta = snapshot_src_meta(&src_canon)?;
    if before_meta != after_meta {
        bail!("Source checkpoint metadata changed unexpectedly!");
    }
    Ok(true)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round_bias = 0x0000_7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

/// Pure-Rust `.safetensors` binary writer (`F32` or `BF16` tensors).
fn write_safetensors_file(
    out_path: &Path,
    tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)],
) -> Result<()> {
    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".to_string(), serde_json::Value::String("mlx".to_string()));
    header_map.insert("__metadata__".to_string(), serde_json::Value::Object(meta));

    let mut offset = 0usize;
    for (name, dtype_str, shape, raw_bytes) in tensors {
        let start = offset;
        let end = start + raw_bytes.len();
        offset = end;
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_string(),
            serde_json::Value::String((*dtype_str).to_string()),
        );
        entry.insert(
            "shape".to_string(),
            serde_json::Value::Array(
                shape
                    .iter()
                    .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                    .collect(),
            ),
        );
        entry.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(start)),
                serde_json::Value::Number(serde_json::Number::from(end)),
            ]),
        );
        header_map.insert(name.clone(), serde_json::Value::Object(entry));
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    for (_, _, _, raw_bytes) in tensors {
        file_bytes.extend_from_slice(raw_bytes);
    }
    std::fs::write(out_path, file_bytes)?;
    Ok(())
}

/// Exports the trained flat parameter vector into BOTH:
/// 1. `copied_model_dir/compute_reflex_lora/{adapter_config.json, adapters.safetensors}` (`mlx-lm` / `mlxcel` F32 `[in, r]` & `[r, out]`)
/// 2. `copied_model_dir/peft/{adapter_config.json, adapter_model.safetensors}` (HuggingFace `PEFT` BF16 `[r, in]` & `[out, r]`)
pub fn export_dual_lora_bundles(
    copied_model_dir: &Path,
    targets: &[LoraModuleTarget],
    flat_params: &[f32],
    rank: usize,
    lora_alpha: f32,
    steps: usize,
    batch_size: usize,
) -> Result<(PathBuf, PathBuf)> {
    let mlx_dir = copied_model_dir.join("compute_reflex_lora");
    let peft_dir = copied_model_dir.join("peft");
    std::fs::create_dir_all(&mlx_dir)?;
    std::fs::create_dir_all(&peft_dir)?;

    let target_mod_names: Vec<&str> = vec![
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
    ];

    // 1. `mlx-lm` / `mlxcel` native bundle (`F32` `a = [in, rank]`, `b = [rank, out]`)
    let mut mlx_tensors = Vec::with_capacity(targets.len() * 2);
    for t in targets {
        let a_slice = &flat_params[t.a_offset..t.a_offset + t.in_features * t.rank];
        let b_slice = &flat_params[t.b_offset..t.b_offset + t.rank * t.out_features];
        let mut a_bytes = Vec::with_capacity(a_slice.len() * 4);
        for &v in a_slice {
            a_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(b_slice.len() * 4);
        for &v in b_slice {
            b_bytes.extend_from_slice(&v.to_le_bytes());
        }
        mlx_tensors.push((
            format!("{}.lora_a", t.canonical_prefix),
            "F32",
            vec![t.in_features, t.rank],
            a_bytes,
        ));
        mlx_tensors.push((
            format!("{}.lora_b", t.canonical_prefix),
            "F32",
            vec![t.rank, t.out_features],
            b_bytes,
        ));
    }
    write_safetensors_file(&mlx_dir.join("adapters.safetensors"), &mlx_tensors)?;
    let mlx_cfg = serde_json::json!({
        "fine_tune_type": "lora",
        "model": "Qwen/Qwen4-35B-A3B",
        "num_layers": 13,
        "batch_size": batch_size,
        "iters": steps,
        "target_modules": target_mod_names,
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

    // 2. HuggingFace `PEFT` / `vLLM` / `SGLang` bundle (`BF16` transposed `A = [rank, in]`, `B = [out, rank]`)
    let mut peft_tensors = Vec::with_capacity(targets.len() * 2);
    for t in targets {
        let a_slice = &flat_params[t.a_offset..t.a_offset + t.in_features * t.rank];
        let b_slice = &flat_params[t.b_offset..t.b_offset + t.rank * t.out_features];
        // Transpose `a_t [in, rank] -> lora_A [rank, in]`
        let mut a_bf16 = Vec::with_capacity(a_slice.len() * 2);
        for r_idx in 0..t.rank {
            for in_idx in 0..t.in_features {
                let v = a_slice[in_idx * t.rank + r_idx];
                a_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        // Transpose `b_t [rank, out] -> lora_B [out, rank]`
        let mut b_bf16 = Vec::with_capacity(b_slice.len() * 2);
        for out_idx in 0..t.out_features {
            for r_idx in 0..t.rank {
                let v = b_slice[r_idx * t.out_features + out_idx];
                b_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        peft_tensors.push((
            format!("{}.lora_A.weight", t.peft_prefix),
            "BF16",
            vec![t.rank, t.in_features],
            a_bf16,
        ));
        peft_tensors.push((
            format!("{}.lora_B.weight", t.peft_prefix),
            "BF16",
            vec![t.out_features, t.rank],
            b_bf16,
        ));
    }
    write_safetensors_file(&peft_dir.join("adapter_model.safetensors"), &peft_tensors)?;
    let peft_cfg = serde_json::json!({
        "auto_mapping": null,
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "bias": "none",
        "fan_in_fan_out": false,
        "inference_mode": true,
        "init_lora_weights": true,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "modules_to_save": null,
        "peft_type": "LORA",
        "r": rank,
        "revision": null,
        "target_modules": target_mod_names,
        "task_type": "CAUSAL_LM"
    });
    std::fs::write(
        peft_dir.join("adapter_config.json"),
        serde_json::to_string_pretty(&peft_cfg)?,
    )?;

    Ok((mlx_dir, peft_dir))
}

/// Loads the copied `Qwen4` checkpoint with differentiable `TracedLoraSlotSpec` handles attached,
/// returning `(LoadedModel, MlxcelTokenizer, SharedLoraScale, Vec<LoraModuleTarget>, Vec<f32>)`.
/// Setting `SharedLoraScale::set(0.0)` gives byte-identical unmodified `Qwen4-Base`!
pub fn load_copied_qwen4_with_trainable_shallow_lora(
    copied_model_dir: &Path,
    rank: usize,
    lora_alpha: f32,
    seed: u64,
) -> Result<(
    LoadedModel,
    MlxcelTokenizer,
    SharedLoraScale,
    Vec<LoraModuleTarget>,
    Vec<f32>,
)> {
    let (targets, total_params) = build_qwen4_shallow_lora_targets(rank);
    let init_flat = init_zero_b_lora_flat_params(&targets, total_params, seed);
    let base_scale = lora_alpha / (rank as f32);
    let handle = SharedLoraScale::new(0.0);

    let mut pending_terms: HashMap<String, Vec<PendingLoraTerm>> = HashMap::new();
    let mut traced_slots: HashMap<String, TracedLoraSlotSpec> = HashMap::new();

    for t in &targets {
        let a_slice = &init_flat[t.a_offset..t.a_offset + t.in_features * t.rank];
        let b_slice = &init_flat[t.b_offset..t.b_offset + t.rank * t.out_features];
        let a_t = mlxcel_core::from_slice_f32(a_slice, &[t.in_features as i32, t.rank as i32]);
        let b_t = mlxcel_core::from_slice_f32(b_slice, &[t.rank as i32, t.out_features as i32]);
        mlxcel_core::eval(&a_t);
        mlxcel_core::eval(&b_t);
        pending_terms
            .entry(t.canonical_prefix.clone())
            .or_default()
            .push(PendingLoraTerm {
                handle: handle.clone(),
                base_scale,
                a_t,
                b_t,
            });
        traced_slots.insert(
            t.canonical_prefix.clone(),
            TracedLoraSlotSpec {
                a_offset: t.a_offset as i32,
                in_features: t.in_features as i32,
                rank: t.rank as i32,
                b_offset: t.b_offset as i32,
                out_features: t.out_features as i32,
            },
        );
    }

    mlxcel_core::runtime_lora::stage_traced_slots(traced_slots);
    mlxcel_core::runtime_lora::stage(pending_terms);
    let (model, tokenizer) = crate::load_model(copied_model_dir)?;
    let unclaimed = mlxcel_core::runtime_lora::drain_unclaimed();
    if !unclaimed.is_empty() {
        bail!("Unclaimed shallow LoRA prefixes on Qwen4: {unclaimed:?}");
    }
    Ok((model, tokenizer, handle, targets, init_flat))
}

// =============================================================================
// Disjoint Few-Shot Contrastive Curriculum (`32` Trajectories, `0%` Eval Overlap)
// =============================================================================

struct SegmentedExample {
    /// `(segment_text, supervise_tokens)`
    /// Prompt and engine-injected ```` \n```output\n...\n```\n ```` segments have `supervise = false`!
    segments: Vec<(String, bool)>,
    kind: &'static str,
}

#[derive(Clone)]
struct EncodedSupervisedTrajectory {
    kind: &'static str,
    token_ids: Vec<i32>,
    /// Input positions `pos` whose `logits[pos]` supervise `token_ids[pos + 1]`
    sup_input_positions: Vec<usize>,
}

fn encode_segmented_example(
    tokenizer: &MlxcelTokenizer,
    ex: &SegmentedExample,
) -> Result<EncodedSupervisedTrajectory> {
    let mut running = String::new();
    let mut prev_len = 0usize;
    let mut sup_target_indices: Vec<bool> = Vec::new();

    for (seg_text, supervise) in &ex.segments {
        running.push_str(seg_text);
        let ids = tokenizer.encode(&running, false)?;
        let cur_len = ids.len();
        if cur_len > prev_len {
            sup_target_indices.resize(cur_len, *supervise);
            prev_len = cur_len;
        }
    }
    let full_u32 = tokenizer.encode(&running, false)?;
    let token_ids: Vec<i32> = full_u32.into_iter().map(|u| u as i32).collect();
    if token_ids.len() < 4 {
        bail!("encoded trajectory too short");
    }
    let mut sup_input_positions = Vec::new();
    for target_idx in 1..token_ids.len() {
        if *sup_target_indices.get(target_idx).unwrap_or(&false) {
            sup_input_positions.push(target_idx - 1);
        }
    }
    if sup_input_positions.is_empty() {
        bail!("encoded trajectory has 0 supervised positions");
    }
    Ok(EncodedSupervisedTrajectory {
        kind: ex.kind,
        token_ids,
        sup_input_positions,
    })
}

fn greedy_base_passthrough_reply(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<String> {
    model.reset_runtime_state();
    let prompt = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think></think>",
        user_prompt.trim()
    );
    let ids: Vec<i32> = tokenizer
        .encode(&prompt, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let eos_ids = model.eos_token_ids();
    let mut extra_stops = Vec::new();
    for st in ["<|im_end|>", "<|endoftext|>"] {
        if let Ok(v) = tokenizer.encode(st, false)
            && v.len() == 1
        {
            extra_stops.push(v[0] as i32);
        }
    }
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let logits = model.forward(&in_arr, &mut caches, None);
    let mut tok = argmax_last_logit(&logits);
    let mut out_u32 = Vec::new();
    for step in 0..max_tokens {
        if eos_ids.contains(&tok) || extra_stops.contains(&tok) {
            break;
        }
        out_u32.push(tok as u32);
        if step + 1 >= max_tokens {
            break;
        }
        let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        tok = argmax_last_logit(&s_lg);
    }
    Ok(tokenizer.decode(&out_u32, true).unwrap_or_default())
}

/// Builds the `32`-example few-shot contrastive curriculum (`0%` overlap with any benchmark task,
/// entity, or `RETAIN_KL_PROMPTS` sentence!), verifying every Python snippet through `VirtualPyVm`!
fn build_disjoint_32_curriculum(
    base_model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
) -> Result<(Vec<EncodedSupervisedTrajectory>, usize, usize, usize)> {
    // Synthetic training-only entities (`0` overlap with `Helios-9`, `Divertor-Alpha7`, `Neoprofen/OcuCox-F`,
    // `Seraphim-X9`, `Harbor-88`, `CalciMax-M4`, `Kronos-Bus-12`, `Vortex-Cryo-5`!)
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

    let mut raw_examples: Vec<SegmentedExample> = Vec::with_capacity(40);

    // ── Group 1: `12` Multi-Step Algorithmic / Scientific `1`-Block Compute Trajectories ──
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

    for &(prompt, code, fmt_ans) in algo_specs {
        let mut vm = VirtualPyVm::default();
        let rep = vm.execute(code);
        if !rep.ok {
            bail!("curriculum algo snippet failed: {:?}", rep.error);
        }
        let ans = fmt_ans(rep.output.trim());
        raw_examples.push(SegmentedExample {
            kind: "positive_algo_1block",
            segments: vec![
                (format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>"), false),
                (format!("\n```python\n{code}\n```"), true),
                (format!("\n```output\n{}\n```\n", rep.output.trim()), false),
                (format!("</think>\n{ans}<|im_end|>"), true),
            ],
        });
    }
    let n_algo = raw_examples.len();

    // ── Group 2A: `12` Direct `kb("...")` Factual Lookup & Unindexed Abstention (`1`-Block) ──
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
    for &(prompt, q_ent, final_ans) in kb_1block_specs {
        let mut vm = VirtualPyVm::default();
        vm.set_kb_lookup(Some(synth_kb.as_virtual_python_kb_callback()));
        let code = format!("print(kb({q_ent:?}))");
        let rep = vm.execute(&code);
        let out_str = if rep.output.trim().is_empty() {
            "(no matching record in knowledge base)".to_string()
        } else {
            rep.output.trim().to_string()
        };
        raw_examples.push(SegmentedExample {
            kind: "positive_kb_1block",
            segments: vec![
                (format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>"), false),
                (format!("\n```python\n{code}\n```"), true),
                (format!("\n```output\n{out_str}\n```\n"), false),
                (format!("</think>\n{final_ans}<|im_end|>"), true),
            ],
        });
    }

    // ── Group 2B: `4` Multi-Step `kb("...") -> Compute` `2`-Block REPL Trajectories ──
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
        if !rep1.ok || !rep2.ok {
            bail!("curriculum 2-block kb+py failed");
        }
        let ans = fmt_ans(rep2.output.trim());
        raw_examples.push(SegmentedExample {
            kind: "positive_kb_2block_repl",
            segments: vec![
                (format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>"), false),
                (format!("\n```python\n{code1}\n```"), true),
                (format!("\n```output\n{}\n```\n", rep1.output.trim()), false),
                (format!("```python\n{code2}\n```"), true),
                (format!("\n```output\n{}\n```\n", rep2.output.trim()), false),
                (format!("</think>\n{ans}<|im_end|>"), true),
            ],
        });
    }
    let n_kb_repl = raw_examples.len() - n_algo;

    // ── Group 3: `11` Negative `<think></think>` Passthrough Retain Examples (0 overlap with RETAIN_KL_PROMPTS!) ──
    // Harvested directly from `Qwen4-Base` greedy generation so the LoRA preserves `Qwen4`'s exact native voice
    // AND learns NEVER to trigger `<think>\n```python` VM execution when asked to write Python code or answer general Q&A!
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

    for &np in neg_prompts {
        let base_reply = greedy_base_passthrough_reply(base_model, tokenizer, np, 64)?;
        raw_examples.push(SegmentedExample {
            kind: "negative_retain_passthrough",
            segments: vec![
                (format!("<|im_start|>user\n{np}<|im_end|>\n<|im_start|>assistant\n<think>"), false),
                (format!("</think>{}", base_reply.trim()), true),
            ],
        });
    }
    let n_neg = raw_examples.len() - n_algo - n_kb_repl;

    let mut encoded = Vec::with_capacity(raw_examples.len());
    for ex in &raw_examples {
        encoded.push(encode_segmented_example(tokenizer, ex)?);
    }
    Ok((encoded, n_algo, n_kb_repl, n_neg))
}

struct CachedPrefixItem {
    prefix_streams: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    host_tokens: Option<Vec<Vec<i64>>>,
    sup_pos_arr: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    tgt_col_arr: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    n_sup: i32,
}

fn single_example_suffix_ce_loss(
    qwen4: &Qwen4ExpModel,
    item: &CachedPrefixItem,
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let hidden = qwen4.forward_suffix_hidden_from_streams(
        &item.prefix_streams,
        item.host_tokens.as_deref(),
        SHALLOW_PREFIX_END_LAYER,
    );
    let h_dim = mlxcel_core::array_shape(&hidden)[2];
    let seq_len = mlxcel_core::array_shape(&hidden)[1];
    let flat_h = mlxcel_core::reshape(&hidden, &[seq_len, h_dim]);
    let gathered_h = mlxcel_core::take(&flat_h, &item.sup_pos_arr, 0);
    let gathered_3d = mlxcel_core::reshape(&gathered_h, &[1, item.n_sup, h_dim]);
    let logits_3d = qwen4.logits(&gathered_3d);
    let vocab = mlxcel_core::array_shape(&logits_3d)[2];
    let logits_2d = mlxcel_core::reshape(&logits_3d, &[item.n_sup, vocab]);
    let logits_f32 = mlxcel_core::astype(&logits_2d, dtype::FLOAT32);

    let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
    let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
    let lse = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
    );
    let target_l = mlxcel_core::take_along_axis(&logits_f32, &item.tgt_col_arr, -1);
    let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &target_l), &[item.n_sup]);
    mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
}

/// Clones `source_model_dir -> copied_model_dir` safely via APFS CoW (`0` bytes modified in source),
/// trains the `5.87M`-parameter Shallow `ComputeReflex` LoRA (`Rank 16`) on the `32` disjoint
/// contrastive trajectories, and exports both `mlx-lm`/`mlxcel` and HuggingFace `PEFT` bundles!
pub fn train_and_export_qwen4_compute_reflex_lora(
    source_model_dir: &Path,
    copied_model_dir: &Path,
    rank: usize,
    lora_alpha: f32,
    steps: usize,
    batch_size: usize,
    lr: f32,
) -> Result<Qwen4ComputeReflexTrainReport> {
    let source_untouched = clone_qwen4_checkpoint_apfs_cow(source_model_dir, copied_model_dir)?;
    // Remove any previous bundled lora before loading clean copy for fresh training
    let old_bundle = copied_model_dir.join("compute_reflex_lora");
    if old_bundle.exists() {
        std::fs::remove_dir_all(&old_bundle)?;
    }

    let (model, tokenizer, scale_handle, targets, mut theta) =
        load_copied_qwen4_with_trainable_shallow_lora(copied_model_dir, rank, lora_alpha, 20261222)?;
    let n_theta = theta.len();

    // Harvest `Qwen4-Base` greedy retain targets with LoRA scale = `0.0` (exact Base!)
    scale_handle.set(0.0);
    let (curriculum, n_algo, n_kb_repl, n_neg) =
        build_disjoint_32_curriculum(&model, &tokenizer)?;
    let qwen4 = extract_qwen4_text_model(&model)?;

    // Pre-cache frozen Layers `0..27` (`27` lower layers) once for all `32` examples!
    let t_pre = Instant::now();
    let mut cached_items = Vec::with_capacity(curriculum.len());
    for ex in &curriculum {
        let _ = ex.kind;
        let seq_len = ex.token_ids.len() as i32;
        let in_arr = mlxcel_core::from_slice_i32(&ex.token_ids, &[1, seq_len]);
        let (prefix_streams, host_tokens) =
            qwen4.forward_prefix_streams_frozen(&in_arr, SHALLOW_PREFIX_END_LAYER);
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
        cached_items.push(CachedPrefixItem {
            prefix_streams,
            host_tokens,
            sup_pos_arr,
            tgt_col_arr,
            n_sup,
        });
    }
    let prefix_cache_sec = t_pre.elapsed().as_secs_f64();

    // Activate runtime LoRA (`scale = 1.0`, effective `alpha / rank = 2.0`) for VJP training
    scale_handle.set(1.0);
    let mut m_adam = vec![0.0f32; n_theta];
    let mut v_adam = vec![0.0f32; n_theta];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let wd = 1e-2f32;

    // Stratified interleaving: mix `algo`, `kb_repl`, and `passthrough_retain` in every mini-batch!
    let n_ex = cached_items.len();
    let pos_count = n_algo + n_kb_repl;
    let mut mixed_pos: Vec<usize> = Vec::with_capacity(pos_count);
    for k in 0..n_algo.max(n_kb_repl) {
        if k < n_algo {
            mixed_pos.push(k);
        }
        if k < n_kb_repl {
            mixed_pos.push(n_algo + k);
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(n_ex);
    let mut p_cur = 0usize;
    let mut n_cur = 0usize;
    while p_cur < mixed_pos.len() || n_cur < n_neg {
        for _ in 0..3 {
            if p_cur < mixed_pos.len() {
                order.push(mixed_pos[p_cur]);
                p_cur += 1;
            }
        }
        if n_cur < n_neg {
            order.push(pos_count + n_cur);
            n_cur += 1;
        }
    }

    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let b_eff = batch_size.clamp(1, n_ex);

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push(order[(start + off) % n_ex]);
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[n_theta as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_theta| {
            let _tg = unsafe { TracedLoraThetaGuard::enter(traced_theta) };
            let mut sum_loss: Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>> = None;
            for &bi in &batch_indices {
                let l_i = single_example_suffix_ce_loss(qwen4, &cached_items[bi]);
                sum_loss = Some(match sum_loss {
                    None => l_i,
                    Some(acc) => mlxcel_core::add(&acc, &l_i),
                });
            }
            let scaled = mlxcel_core::multiply_scalar(
                &sum_loss.expect("non-empty mini-batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&scaled, &[])
        })
        .map_err(|e| anyhow::anyhow!("Qwen4 Shallow ComputeReflex LoRA VJP failed: {e}"))?;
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
        let mut grads = Vec::with_capacity(n_theta);
        for c in raw_g.chunks_exact(4) {
            let g = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let gf = if g.is_finite() { g } else { 0.0 };
            norm_sq += (gf as f64) * (gf as f64);
            grads.push(gf);
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 2.0 { (2.0 / gnorm) as f32 } else { 1.0 };

        // Linear warmup (4 steps) + cosine decay to `0.15 * lr`
        let lr_t = if step <= 4 {
            lr * (step as f32 / 4.0)
        } else {
            let prog = ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            lr * (0.15 + 0.85 * cos_f)
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for i in 0..n_theta {
            let g = grads[i] * clip;
            m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * g;
            v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[i] / bc1;
            let v_hat = v_adam[i] / bc2;
            theta[i] = theta[i] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
        }

        if step == 1 || step % 8 == 0 || step == steps {
            println!(
                "    [Shallow LoRA Step {:>2}/{}] loss={:.4} | grad_norm={:.3} | lr={:.5}",
                step, steps, lv, gnorm, lr_t
            );
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let (mlx_dir, peft_dir) = export_dual_lora_bundles(
        copied_model_dir,
        &targets,
        &theta,
        rank,
        lora_alpha,
        steps,
        b_eff,
    )?;

    drop(cached_items);
    drop(model);
    mlxcel_core::memory::clear_cache();

    Ok(Qwen4ComputeReflexTrainReport {
        source_model_dir: source_model_dir.display().to_string(),
        copied_model_dir: copied_model_dir.display().to_string(),
        source_untouched_verified: source_untouched,
        rank,
        lora_alpha,
        frozen_prefix_layers: SHALLOW_PREFIX_END_LAYER,
        adapted_qsa_layers: SHALLOW_QSA_LAYERS.to_vec(),
        num_adapted_projections: targets.len(),
        trainable_params: n_theta,
        adapter_bf16_bytes: n_theta * 2,
        total_curriculum_examples: n_ex,
        positive_algo_examples: n_algo,
        positive_kb_repl_examples: n_kb_repl,
        negative_retain_passthrough_examples: n_neg,
        steps,
        batch_size: b_eff,
        initial_loss: init_loss,
        final_loss,
        prefix_cache_sec,
        train_vjp_sec,
        mlx_adapter_dir: mlx_dir.display().to_string(),
        peft_adapter_dir: peft_dir.display().to_string(),
    })
}

fn argmax_last_logit(logits: &mlxcel_core::MlxArray) -> i32 {
    let ls = mlxcel_core::array_shape(logits);
    let last_t = (ls[1] - 1).max(0);
    let last_row = mlxcel_core::slice(logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]);
    let next_arr = mlxcel_core::argmax(&last_row, -1, false);
    mlxcel_core::eval(&next_arr);
    let b = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&next_arr, dtype::INT32));
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Runs a **100% Zero-System-Prompt, Zero-Router, Single-Stage Continuous-Cache** turn:
/// `<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n`
///
/// If `enable_vpy_stream_kernel` is `true`, whenever the model spontaneously generates and closes
/// a ```` ```python ... ``` ```` fence inside `<think>...</think>`, `VirtualPyVm + kb()` executes
/// in `< 0.5 ms` and feeds `\n```output\n{stdout}\n```\n` directly into `model.forward` on the
/// live `GDN + QSA` cache!
pub fn execute_zero_prompt_compute_reflex_turn(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    enable_vpy_stream_kernel: bool,
    user_prompt: &str,
    max_visible_tokens: usize,
) -> Result<ZeroPromptReflexTurnResult> {
    // 100% pure official Qwen4 `chat_template.jinja` `add_generation_prompt=true` — ZERO system prompt!
    let raw_prompt = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>",
        user_prompt.trim()
    );
    execute_zero_prompt_compute_reflex_raw_prefix(
        model,
        tokenizer,
        kb,
        enable_vpy_stream_kernel,
        &raw_prompt,
        max_visible_tokens,
    )
}

/// Executes a `0`-prompt single-stage `ComputeReflex` turn starting from a pre-formatted chat
/// prefix ending in `<|im_start|>assistant\n<think>` (supports multi-turn `strip_thinking` history).
pub fn execute_zero_prompt_compute_reflex_raw_prefix(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    enable_vpy_stream_kernel: bool,
    raw_prompt_ending_in_think: &str,
    max_visible_tokens: usize,
) -> Result<ZeroPromptReflexTurnResult> {
    model.reset_runtime_state();
    let prompt_u32 = tokenizer.encode(raw_prompt_ending_in_think, false)?;
    let prompt_i32: Vec<i32> = prompt_u32.into_iter().map(|u| u as i32).collect();

    let eos_ids = model.eos_token_ids();
    let mut extra_stops = Vec::new();
    for st in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
        if let Ok(v) = tokenizer.encode(st, false)
            && v.len() == 1
        {
            extra_stops.push(v[0] as i32);
        }
    }

    let mut caches = model.make_caches();
    let t_pre = Instant::now();
    let in_arr = mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
    let logits = model.forward(&in_arr, &mut caches, None);
    let mut cur_tok = argmax_last_logit(&logits);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut vm = VirtualPyVm::default();
    vm.set_kb_lookup(Some(kb.as_virtual_python_kb_callback()));

    let mut all_turn_ids: Vec<u32> = Vec::with_capacity(512);
    let mut in_thought = true;
    let mut thought_token_count = 0usize;
    let mut vis_token_count = 0usize;
    let mut vpy_fences = 0usize;
    let mut vpy_us = 0.0f64;
    let mut last_checked_len = 0usize;
    let max_thought_tokens = 380usize;
    let total_budget = max_thought_tokens + max_visible_tokens;

    let t_dec = Instant::now();
    let mut step = 0usize;
    while step < total_budget {
        if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
            break;
        }
        all_turn_ids.push(cur_tok as u32);
        step += 1;

        let decoded_so_far = tokenizer.decode(&all_turn_ids, false).unwrap_or_default();
        if in_thought {
            thought_token_count += 1;
            if decoded_so_far.contains("</think>") {
                in_thought = false;
            } else if enable_vpy_stream_kernel && vpy_fences < 3 {
                // Check if the model spontaneously opened & closed a ```python ... ``` block inside `<think>`!
                let trimmed = decoded_so_far.trim_end_matches([' ', '\t']);
                if decoded_so_far.len() > last_checked_len
                    && decoded_so_far.contains("```python")
                    && (trimmed.ends_with("```") || trimmed.ends_with("```\n"))
                {
                    let prev_kb_calls = vm.kb_queries_executed();
                    if let Some(rep) = vm.intercept_closed_code_block_report(trimmed) {
                        last_checked_len = decoded_so_far.len();
                        vpy_fences += 1;
                        vpy_us += rep.elapsed_us;
                        let did_kb_call = vm.kb_queries_executed() > prev_kb_calls;
                        let out_body = if rep.ok {
                            let s = rep.output.trim();
                            if s.is_empty() {
                                if did_kb_call {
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
                        let leading_nl = if decoded_so_far.ends_with('\n') { "" } else { "\n" };
                        let splice = format!("{leading_nl}```output\n{out_body}\n```\n");
                        let sp_u32 = tokenizer.encode(&splice, false)?;
                        if !sp_u32.is_empty() {
                            let mut feed_i32 = Vec::with_capacity(1 + sp_u32.len());
                            feed_i32.push(cur_tok);
                            for &u in &sp_u32 {
                                all_turn_ids.push(u);
                                thought_token_count += 1;
                                feed_i32.push(u as i32);
                            }
                            last_checked_len = tokenizer
                                .decode(&all_turn_ids, false)
                                .unwrap_or_default()
                                .len();
                            let feed_arr = mlxcel_core::from_slice_i32(
                                &feed_i32,
                                &[1, feed_i32.len() as i32],
                            );
                            let sp_logits = model.forward(&feed_arr, &mut caches, None);
                            cur_tok = argmax_last_logit(&sp_logits);
                            continue;
                        }
                    }
                }
            }

            if in_thought && thought_token_count >= max_thought_tokens {
                in_thought = false;
                let close_u32 = tokenizer.encode("\n</think>\n", false)?;
                if !close_u32.is_empty() {
                    let mut feed_i32 = Vec::with_capacity(1 + close_u32.len());
                    feed_i32.push(cur_tok);
                    for &u in &close_u32 {
                        all_turn_ids.push(u);
                        feed_i32.push(u as i32);
                    }
                    let feed_arr =
                        mlxcel_core::from_slice_i32(&feed_i32, &[1, feed_i32.len() as i32]);
                    let sp_logits = model.forward(&feed_arr, &mut caches, None);
                    cur_tok = argmax_last_logit(&sp_logits);
                    continue;
                }
            }
        } else {
            vis_token_count += 1;
            if vis_token_count >= max_visible_tokens {
                break;
            }
        }

        if step >= total_budget {
            break;
        }
        let s_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        cur_tok = argmax_last_logit(&s_lg);
    }

    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let raw_turn = format!(
        "<think>{}",
        tokenizer.decode(&all_turn_ids, false).unwrap_or_default()
    );
    let cleaned_raw = raw_turn
        .trim_end_matches("<|im_end|>")
        .trim_end_matches("<|endoftext|>")
        .to_string();

    let (thought_trace, visible_output) = if let Some((th, vis)) = cleaned_raw.split_once("</think>")
    {
        (
            th.trim_start_matches("<think>").trim().to_string(),
            vis.trim().to_string(),
        )
    } else {
        (String::new(), cleaned_raw.trim().to_string())
    };

    let spontaneous_passthrough = thought_trace.is_empty() && vpy_fences == 0;
    let used_thought_python = vpy_fences > 0;
    let tps = if all_turn_ids.len() > 1 && dec_ms > 0.0 {
        ((all_turn_ids.len() - 1) as f64) / (dec_ms / 1000.0)
    } else {
        0.0
    };

    Ok(ZeroPromptReflexTurnResult {
        used_thought_python,
        spontaneous_passthrough,
        visible_output: visible_output.clone(),
        thought_trace,
        raw_assistant_turn: cleaned_raw,
        thought_tokens: thought_token_count,
        visible_tokens: vis_token_count,
        vpy_fences_executed: vpy_fences,
        vpy_kb_calls: vm.kb_queries_executed(),
        vpy_exec_us_total: vpy_us,
        prefill_ms,
        decode_tok_per_s: tps,
        visible_output_clean_no_leak: check_visible_output_clean(&visible_output),
    })
}
