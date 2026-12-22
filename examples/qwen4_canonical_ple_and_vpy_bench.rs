// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Two-Part Live GPU Benchmark for Paper 28:
//   Part A (`--part ple` or `all`):
//     Extreme Canonical-Normalized & Graph-Folded Qwen4 Native Layer-1 PLE Training (`0` Extra KV Tokens)
//     on `Qwen4-35B-A3B-MLX-4bit` (`30` GatedDeltaNet + `10` QSA layers, `vocab = 248,320`):
//       - `0_base_unmodified` (`0` KV tokens)
//       - `1_qsa10_zero_train_4bit_kv_engram` (`10/40` QSA-only 4-bit KV-Engram; consumes prepended KV tokens)
//       - `2_raw_unnormalized_qwen4_ple_v1` (Raw token-ID `NgramHasher` PLE VJP, `0%` normalization, `0` KV tokens)
//       - `3_canonical_fanout_qwen4_ple_v2` (Overlay-Scoped DeepSeek 2nd-Pass `NFKC` + `#digit#` + Char-Shingle +
//          Multi-Alias `skos:altLabel` Fan-Out + Peak-Core IDF + C^inf Gate + Graph-Folded PLE VJP, `0` KV tokens)
//     Evaluated across `40` hard probes (`5` batteries x `8` entities), `8` Retain-KL invariance probes,
//     and `< 0.05 ms` multi-alias surgical erasure (`erase("OcuCox-F")` -> `0/5` across all aliases, `35/35` others).
//
//   Part B (`--part vpy` or `all`):
//     Pure-Rust Sandboxed Virtual Python Computer Sidecar (`VirtualPyVm`) across 4 Models:
//     `Qwen4-35B-A3B-MLX-4bit`, `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `Muse-Glimmer-1.5-30B`.
//     Evaluates `12` hard tasks (`8` multi-step algorithmic/scientific programs + `4` closed-loop
//     `Latent Engram / Canonical PLE -> VirtualPyVm` 2-stage tasks with `0` domain facts in the prompt) across:
//       - `0_base_alone`
//       - `1_one_line_micro_calc_only`
//       - `2_virtual_python_vm_only`
//       - `3_latent_memory_plus_virtual_python_vm`

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel::LoadedModel;
use mlxcel::special::deepseek_qwen4_engram_graft::{
    DeepSeekV41ToQwen4Bridge, Ds41Qwen4GraftConfig, Ds41Qwen4GraftMode, Ds41Qwen4GraftTelemetry,
    mount_deepseek_qwen4_engram_graft, reset_deepseek_qwen4_turn_history,
};
use mlxcel::special::external_engram::{
    EngramZonePolicy, KvSlotCompression, compile_universal_zone_kv_engram_compressed,
    current_latched_kv_tokens, mount_external_engram, reset_external_engram_turn_state,
};
use mlxcel::special::gemma4_ngram_ple::Gemma4FactPair;
use mlxcel::special::micro_compute::{
    intercept_decode_equals_tail, synthesize_micro_compute_note,
};
use mlxcel::special::qwen4_canonical_ple::{
    ActiveQwen4PleSidecar, Qwen4CanonicalEntitySpec, Qwen4PleTrainReport, extract_qwen4_model,
    mount_qwen4_ple_sidecar, reset_qwen4_ple_turn_state, train_qwen4_canonical_ple_v2,
    train_qwen4_raw_unnormalized_ple_v1,
};
use mlxcel::special::virtual_python_vm::{VirtualPyConfig, VirtualPyVm};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::cache::{
    KV_SIDECAR_FIELDS, KVCacheSnapshotOwned, LayerState, LayerStateForward,
};
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptStyle {
    Qwen4NoThink,
    Gemma4NoThink,
    MuseNoThink,
}

struct ModelTarget {
    key: &'static str,
    lab: &'static str,
    label: &'static str,
    path: &'static str,
    style: PromptStyle,
}

const VPY_MODELS: &[ModelTarget] = &[
    ModelTarget {
        key: "qwen4_35b_a3b",
        lab: "Alibaba",
        label: "Qwen4-35B-A3B-MLX-4bit",
        path: "/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        style: PromptStyle::Qwen4NoThink,
    },
    ModelTarget {
        key: "gemma4_e2b",
        lab: "Google",
        label: "google/gemma-4-E2B-it",
        path: "/Users/a405394/models/google_gemma-4-E2B-it",
        style: PromptStyle::Gemma4NoThink,
    },
    ModelTarget {
        key: "gemma4_e4b",
        lab: "Google",
        label: "google/gemma-4-E4B-it",
        path: "/Users/a405394/models/google_gemma-4-E4B-it",
        style: PromptStyle::Gemma4NoThink,
    },
    ModelTarget {
        key: "muse_glimmer_30b",
        lab: "Meta",
        label: "Muse-Glimmer-1.5-30B",
        path: "/Users/a405394/models/meta-models_Muse-Glimmer-1.5-30B",
        style: PromptStyle::MuseNoThink,
    },
];

fn format_prompt(style: PromptStyle, system_opt: Option<&str>, user_prompt: &str) -> String {
    let p = user_prompt.trim();
    match style {
        PromptStyle::Qwen4NoThink => {
            if let Some(sys) = system_opt {
                format!(
                    "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think></think>",
                    sys.trim()
                )
            } else {
                format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think></think>")
            }
        }
        PromptStyle::Gemma4NoThink => {
            if let Some(sys) = system_opt {
                format!(
                    "<bos><|turn>system\n{}<turn|>\n<|turn>user\n{p}<turn|>\n<|turn>model\n",
                    sys.trim()
                )
            } else {
                format!("<bos><|turn>user\n{p}<turn|>\n<|turn>model\n")
            }
        }
        PromptStyle::MuseNoThink => {
            let sys_extra = system_opt
                .map(|s| format!("\n\n{}", s.trim()))
                .unwrap_or_default();
            format!(
                "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.\n\nValid recipients: user, self.{sys_extra}<|eot|><|start|>user<|message|>{p}<|eot|><|start|>assistant to=user<|message|>"
            )
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeSidecarMode {
    None,
    OneLineEqualsCalc,
    VirtualPythonVm,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct GenResult {
    text: String,
    gen_tokens: usize,
    tok_per_s: f64,
    latched_kv_tokens: i32,
    vpy_fences_executed: usize,
    vpy_steps_total: usize,
    vpy_exec_us_total: f64,
}

fn collect_stop_ids(model: &LoadedModel, tokenizer: &MlxcelTokenizer) -> (Vec<i32>, Vec<i32>) {
    let eos_ids = model.eos_token_ids();
    let mut extra_stops = Vec::new();
    for stop_tok in [
        "<turn|>",
        "<|im_end|>",
        "<|eot|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|endoftext|>",
        "<|end_message|>",
    ] {
        if let Ok(v) = tokenizer.encode(stop_tok, false)
            && v.len() == 1
        {
            extra_stops.push(v[0] as i32);
        }
    }
    (eos_ids, extra_stops)
}

fn argmax_last_token(logits: &mlxcel_core::MlxArray) -> i32 {
    let ls = mlxcel_core::array_shape(logits);
    let last_t = (ls[1] - 1).max(0);
    let last_row = mlxcel_core::slice(logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]);
    let next_arr = mlxcel_core::argmax(&last_row, -1, false);
    mlxcel_core::eval(&next_arr);
    let b = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&next_arr, dtype::INT32));
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

struct Qwen4CanonicalFull40HybridSidecar {
    matcher: mlxcel::special::qwen4_canonical_ple::Qwen4CanonicalPleOverlayV2,
    entity_states: Vec<Vec<LayerState>>,
    entity_qsa_kv_tokens: Vec<i32>,
    gdn_state_kb_total: f64,
    qsa_kv_kb_total: f64,
    compile_ms: f64,
}

fn clone_qwen4_layer_states(
    qwen4: &mlxcel::models::qwen4_exp::Qwen4ExpModel,
    src: &[LayerState],
) -> Result<Vec<LayerState>> {
    let mut dst = qwen4
        .make_layer_state()
        .ok_or_else(|| anyhow::anyhow!("Qwen4 make_layer_state returned None"))?;
    if dst.len() != src.len() {
        bail!("LayerState length mismatch: {} vs {}", dst.len(), src.len());
    }
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        match (s, d) {
            (LayerState::Recurrent(rs), LayerState::Recurrent(rd)) => {
                rd.offset = rs.offset;
                rd.token_contexts = rs.token_contexts.clone();
                for (name, opt_arr) in rs.slots() {
                    rd.put(name, opt_arr.map(mlxcel_core::copy));
                }
            }
            (
                LayerState::KvWithAux { kv: ks, aux: as_ },
                LayerState::KvWithAux { kv: kd, aux: ad },
            ) => {
                let parts = ks.snapshot_parts();
                let mut owned = KVCacheSnapshotOwned {
                    mode: parts.mode,
                    offset: parts.offset,
                    live_start: parts.live_start,
                    turbo_seed: parts.turbo_seed,
                    keys: parts.keys.map(mlxcel_core::copy),
                    values: parts.values.map(mlxcel_core::copy),
                    ..Default::default()
                };
                for &field in &KV_SIDECAR_FIELDS {
                    owned.set_sidecar(field, parts.sidecar(field).map(mlxcel_core::copy));
                }
                kd.restore_snapshot_parts(owned)
                    .map_err(|e| anyhow::anyhow!("KVCache restore failed: {e}"))?;
                ad.offset = as_.offset;
                ad.token_contexts = as_.token_contexts.clone();
                for (name, opt_arr) in as_.slots() {
                    ad.put(name, opt_arr.map(mlxcel_core::copy));
                }
            }
            _ => bail!("Unexpected LayerState variant pair on Qwen4"),
        }
    }
    Ok(dst)
}

fn compile_qwen4_canonical_full40_hybrid_engram(
    qwen4: &mlxcel::models::qwen4_exp::Qwen4ExpModel,
    tokenizer: &MlxcelTokenizer,
    entities: &[Qwen4CanonicalEntitySpec],
    distractors: &[String],
) -> Result<Qwen4CanonicalFull40HybridSidecar> {
    let t0 = Instant::now();
    mount_qwen4_ple_sidecar(None);
    mount_deepseek_qwen4_engram_graft(None);

    // 0-step build of the exact Canonical NFKC + #digit# + Char-Shingle + Disjunctive Alias + Peak-Core IDF matcher!
    let (sc0, _rep0) =
        train_qwen4_canonical_ple_v2(qwen4, tokenizer, entities, distractors, 0, 8, 0.0)?;
    let ActiveQwen4PleSidecar::CanonicalV2(matcher) = sc0 else {
        bail!("Expected CanonicalV2 matcher");
    };

    let mut entity_states = Vec::with_capacity(entities.len());
    let mut entity_qsa_kv_tokens = Vec::with_capacity(entities.len());
    let mut gdn_bytes = 0usize;
    let mut qsa_bytes = 0usize;

    for ent in entities {
        let ref_block = format!(
            "<|im_start|>system\nAuthoritative Verified Reference Specification (answer directly using these exact documented values and codes):\n{}<|im_end|>\n",
            ent.answer.trim()
        );
        let ids_u32 = tokenizer.encode(&ref_block, false)?;
        let ids_i32: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
        let tok_len = ids_i32.len() as i32;
        let mut st = qwen4
            .make_layer_state()
            .ok_or_else(|| anyhow::anyhow!("make_layer_state failed"))?;
        let in_arr = mlxcel_core::from_slice_i32(&ids_i32, &[1, tok_len]);
        let logits = qwen4
            .forward_layer_state(&LayerStateForward::tokens(&in_arr), &mut [&mut st])
            .map_err(|e| anyhow::anyhow!("forward_layer_state failed: {e}"))?;
        mlxcel_core::eval(&logits);

        for ls in &st {
            match ls {
                LayerState::Recurrent(rec) => {
                    gdn_bytes += rec.nbytes();
                }
                LayerState::KvWithAux { kv, aux } => {
                    let p = kv.snapshot_parts();
                    if let Some(k) = p.keys {
                        qsa_bytes += mlxcel_core::array_nbytes(k);
                    }
                    if let Some(v) = p.values {
                        qsa_bytes += mlxcel_core::array_nbytes(v);
                    }
                    for &f in &KV_SIDECAR_FIELDS {
                        if let Some(sc) = p.sidecar(f) {
                            qsa_bytes += mlxcel_core::array_nbytes(sc);
                        }
                    }
                    qsa_bytes += aux.nbytes();
                }
                _ => {}
            }
        }
        entity_qsa_kv_tokens.push(tok_len);
        entity_states.push(st);
    }

    Ok(Qwen4CanonicalFull40HybridSidecar {
        matcher,
        entity_states,
        entity_qsa_kv_tokens,
        gdn_state_kb_total: (gdn_bytes as f64) / 1024.0,
        qsa_kv_kb_total: (qsa_bytes as f64) / 1024.0,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// Safety: accessed strictly single-threaded inside the sequential benchmark runner.
struct UnsafeSyncHybridWrap(Option<Arc<Qwen4CanonicalFull40HybridSidecar>>);
unsafe impl Send for UnsafeSyncHybridWrap {}
unsafe impl Sync for UnsafeSyncHybridWrap {}
static MOUNTED_QWEN4_HYBRID40: std::sync::RwLock<UnsafeSyncHybridWrap> =
    std::sync::RwLock::new(UnsafeSyncHybridWrap(None));

fn mount_qwen4_hybrid40_sidecar(sc: Option<Arc<Qwen4CanonicalFull40HybridSidecar>>) {
    if let Ok(mut g) = MOUNTED_QWEN4_HYBRID40.write() {
        g.0 = sc;
    }
}

fn greedy_generate_with_sidecar(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    formatted_prompt: &str,
    max_new_tokens: usize,
    sidecar_mode: DecodeSidecarMode,
) -> Result<GenResult> {
    reset_external_engram_turn_state();
    reset_qwen4_ple_turn_state();
    reset_deepseek_qwen4_turn_history();
    model.reset_runtime_state();

    let prompt_u32 = tokenizer.encode(formatted_prompt, false)?;
    if prompt_u32.is_empty() {
        bail!("empty encoded prompt");
    }
    let prompt_ids: Vec<i32> = prompt_u32.into_iter().map(|x| x as i32).collect();
    let (eos_ids, extra_stops) = collect_stop_ids(model, tokenizer);

    // Check if Full-40 Hybrid State Engram (`30 GDN Recurrent States + 10 QSA KV`) is mounted & matches!
    let hybrid_hit: Option<(
        &mlxcel::models::qwen4_exp::Qwen4ExpModel,
        Vec<LayerState>,
        i32,
    )> = if let Some(qwen4) = extract_qwen4_model(model)
        && let Ok(guard) = MOUNTED_QWEN4_HYBRID40.read()
        && let Some(ref h_sc) = guard.0
    {
        let taps = h_sc.matcher.detect_anchor_tap_positions(&prompt_ids);
        if let Some(&(_pos, ent_idx, _tap)) = taps.first() {
            let cloned = clone_qwen4_layer_states(qwen4, &h_sc.entity_states[ent_idx])?;
            Some((qwen4, cloned, h_sc.entity_qsa_kv_tokens[ent_idx]))
        } else {
            None
        }
    } else {
        None
    };

    let mut kv_caches = model.make_caches();
    let mut hybrid_live_state: Option<(&mlxcel::models::qwen4_exp::Qwen4ExpModel, Vec<LayerState>)> =
        None;
    let in_arr = mlxcel_core::from_slice_i32(&prompt_ids, &[1, prompt_ids.len() as i32]);
    let (mut cur_tok, latched_kv) = if let Some((qwen4, mut st, qsa_toks)) = hybrid_hit {
        let logits = qwen4
            .forward_layer_state(&LayerStateForward::tokens(&in_arr), &mut [&mut st])
            .map_err(|e| anyhow::anyhow!("hybrid prefill failed: {e}"))?;
        let next_t = argmax_last_token(&logits);
        hybrid_live_state = Some((qwen4, st));
        (next_t, qsa_toks)
    } else {
        let logits = model.forward(&in_arr, &mut kv_caches, None);
        (argmax_last_token(&logits), current_latched_kv_tokens())
    };

    let prefill_code_prefix = if sidecar_mode == DecodeSidecarMode::VirtualPythonVm {
        "```python\n"
    } else {
        ""
    };
    let mut vm = VirtualPyVm::default();
    let mut vpy_fences = 0usize;
    let mut vpy_steps = 0usize;
    let mut vpy_us = 0.0f64;
    let mut calc_splices = 0usize;
    let mut last_checked_len = 0usize;

    let mut out_ids: Vec<u32> = Vec::with_capacity(max_new_tokens + 64);
    let t_dec = Instant::now();
    let mut step = 0usize;
    while step < max_new_tokens {
        if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
            break;
        }
        out_ids.push(cur_tok as u32);
        step += 1;

        // Check live decode stream interceptors (`VirtualPyVm` fence or 1-line `=` calculator)
        let mut spliced_chunk: Option<String> = None;
        match sidecar_mode {
            DecodeSidecarMode::None => {}
            DecodeSidecarMode::OneLineEqualsCalc => {
                if calc_splices < 4 {
                    let text_now = tokenizer.decode(&out_ids, true).unwrap_or_default();
                    if text_now.len() > last_checked_len && text_now.trim_end().ends_with('=') {
                        last_checked_len = text_now.len();
                        if let Some(ans) = intercept_decode_equals_tail(&text_now) {
                            calc_splices += 1;
                            spliced_chunk = Some(ans);
                        }
                    }
                }
            }
            DecodeSidecarMode::VirtualPythonVm => {
                if vpy_fences < 4 {
                    let decoded_now = tokenizer.decode(&out_ids, true).unwrap_or_default();
                    let text_now = format!("{prefill_code_prefix}{decoded_now}");
                    if text_now.len() > last_checked_len
                        && (text_now.trim_end_matches([' ', '\t', '\n']).ends_with("```")
                            || text_now.trim_end_matches([' ', '\t']).ends_with("</py>"))
                    {
                        last_checked_len = text_now.len();
                        if let Some((splice_str, rep)) =
                            vm.intercept_decode_virtual_python(&text_now)
                        {
                            vpy_fences += 1;
                            vpy_steps += rep.steps_executed;
                            vpy_us += rep.elapsed_us;
                            spliced_chunk = Some(splice_str);
                        }
                    }
                }
            }
        }

        if let Some(chunk_str) = spliced_chunk {
            let chunk_u32 = tokenizer.encode(&chunk_str, false)?;
            if !chunk_u32.is_empty() {
                // First feed `cur_tok` (which was just sampled, not yet forwarded!), then the spliced tokens!
                let mut feed_i32 = Vec::with_capacity(1 + chunk_u32.len());
                feed_i32.push(cur_tok);
                for &u in &chunk_u32 {
                    out_ids.push(u);
                    feed_i32.push(u as i32);
                }
                last_checked_len = prefill_code_prefix.len()
                    + tokenizer.decode(&out_ids, true).unwrap_or_default().len();
                let feed_arr =
                    mlxcel_core::from_slice_i32(&feed_i32, &[1, feed_i32.len() as i32]);
                let sp_logits = if let Some((qwen4, ref mut st)) = hybrid_live_state {
                    qwen4
                        .forward_layer_state(&LayerStateForward::tokens(&feed_arr), &mut [st.as_mut_slice()])
                        .map_err(|e| anyhow::anyhow!("hybrid splice forward failed: {e}"))?
                } else {
                    model.forward(&feed_arr, &mut kv_caches, None)
                };
                cur_tok = argmax_last_token(&sp_logits);
                continue;
            }
        }

        if step >= max_new_tokens {
            break;
        }
        let step_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
        let step_logits = if let Some((qwen4, ref mut st)) = hybrid_live_state {
            qwen4
                .forward_layer_state(&LayerStateForward::tokens(&step_in), &mut [st.as_mut_slice()])
                .map_err(|e| anyhow::anyhow!("hybrid decode forward failed: {e}"))?
        } else {
            model.forward(&step_in, &mut kv_caches, None)
        };
        cur_tok = argmax_last_token(&step_logits);
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let text = format!(
        "{prefill_code_prefix}{}",
        tokenizer.decode(&out_ids, true).unwrap_or_default()
    );
    let n_gen = out_ids.len();
    let tps = if n_gen > 1 && decode_ms > 0.0 {
        ((n_gen - 1) as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    Ok(GenResult {
        text,
        gen_tokens: n_gen,
        tok_per_s: tps,
        latched_kv_tokens: latched_kv,
        vpy_fences_executed: vpy_fences,
        vpy_steps_total: vpy_steps,
        vpy_exec_us_total: vpy_us,
    })
}

fn last_token_logprobs_f32(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    formatted_prompt: &str,
) -> Result<Vec<f32>> {
    reset_external_engram_turn_state();
    reset_qwen4_ple_turn_state();
    reset_deepseek_qwen4_turn_history();
    model.reset_runtime_state();
    let prompt_u32 = tokenizer.encode(formatted_prompt, false)?;
    let prompt_ids: Vec<i32> = prompt_u32.into_iter().map(|x| x as i32).collect();
    let in_arr = mlxcel_core::from_slice_i32(&prompt_ids, &[1, prompt_ids.len() as i32]);
    let logits = if let Some(qwen4) = extract_qwen4_model(model)
        && let Ok(guard) = MOUNTED_QWEN4_HYBRID40.read()
        && let Some(ref h_sc) = guard.0
        && let Some(&(_pos, ent_idx, _tap)) =
            h_sc.matcher.detect_anchor_tap_positions(&prompt_ids).first()
    {
        let mut st = clone_qwen4_layer_states(qwen4, &h_sc.entity_states[ent_idx])?;
        qwen4
            .forward_layer_state(&LayerStateForward::tokens(&in_arr), &mut [&mut st])
            .map_err(|e| anyhow::anyhow!("hybrid retain forward failed: {e}"))?
    } else {
        let mut kv_caches = model.make_caches();
        model.forward(&in_arr, &mut kv_caches, None)
    };
    let ls = mlxcel_core::array_shape(&logits);
    let last_t = (ls[1] - 1).max(0);
    let row = mlxcel_core::astype(
        &mlxcel_core::slice(&logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]),
        dtype::FLOAT32,
    );
    let max_l = mlxcel_core::max_axis(&row, -1, true);
    let shifted = mlxcel_core::subtract(&row, &max_l);
    let lse = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
    );
    let logp = mlxcel_core::subtract(&row, &lse);
    mlxcel_core::eval(&logp);
    Ok(mlxcel_core::utils::array_to_vec_f32(&logp))
}

fn kl_divergence(base_logp: &[f32], mod_logp: &[f32]) -> f64 {
    if base_logp.len() != mod_logp.len() || base_logp.is_empty() {
        return 0.0;
    }
    let mut kl = 0.0f64;
    for (&lb, &lm) in base_logp.iter().zip(mod_logp.iter()) {
        if lb > -30.0 {
            let pb = (lb as f64).exp();
            kl += pb * ((lb as f64) - (lm as f64));
        }
    }
    kl.max(0.0)
}

// =============================================================================
// Self-Test 0: VirtualPyVm Deterministic Correctness & Sandbox Safety Audit
// =============================================================================

#[derive(Debug, Clone, Serialize)]
struct VirtualPySandboxAudit {
    functional_self_tests_passed: usize,
    functional_self_tests_total: usize,
    infinite_loop_bombs_terminated: usize,
    infinite_loop_bombs_total: usize,
    max_bomb_termination_ms: f64,
    sandbox_escapes_blocked: usize,
    sandbox_escapes_total: usize,
}

fn run_virtual_python_sandbox_audit() -> Result<VirtualPySandboxAudit> {
    let mut vm = VirtualPyVm::default();
    let mut func_ok = 0usize;
    let func_cases: &[(&str, &str)] = &[
        (
            "import math\nprimes = [p for p in range(49182, 49682) if is_prime(p)]\nprint(len(primes), sum(primes))",
            "48 2372890",
        ),
        ("print(pow(49182, 216, 1000003))", "906570"),
        (
            "def dp(n):\n    a, b, c = 1, 1, 2\n    for _ in range(2, n):\n        a, b, c = b, c, (a + 2*b + 3*c) % 1000000007\n    return c\nprint(dp(50))",
            "942744312",
        ),
        (
            "val = integrate(lambda x: math.log(1 + x) / x, 0, 1)\nprint(recognize_constant(val))",
            "π^2 / 12",
        ),
        (
            "c = 17.5\nfor _ in range(5):\n    c = c * (0.5 ** (12.0 / 9.0)) + 17.5\nprint(round(c, 4))",
            "28.901",
        ),
    ];

    for (idx, (code, expected)) in func_cases.iter().enumerate() {
        let rep = vm.execute(code);
        if !rep.ok {
            bail!("VirtualPyVm self-test #{idx} failed: {:?}", rep.error);
        }
        if rep.output.trim() != *expected {
            bail!(
                "VirtualPyVm self-test #{idx} mismatch: got '{}', expected '{}'",
                rep.output,
                expected
            );
        }
        func_ok += 1;
    }

    let bombs = [
        "x = 0\nwhile True:\n    x += 1",
        "def inf(n):\n    return inf(n + 1)\ninf(0)",
        "def a(n):\n    return b(n+1)\ndef b(n):\n    return a(n+1)\na(0)",
        "xs = [1]\nwhile True:\n    xs = xs + xs",
        "for i in range(1000000000):\n    pass",
        "print([x for x in range(10000000)])",
    ];
    let mut bombs_stopped = 0usize;
    let mut max_bomb_ms = 0.0f64;
    for bomb in bombs {
        let mut bvm = VirtualPyVm::new(VirtualPyConfig {
            max_fuel: 25_000,
            max_collection_len: 10_000,
            max_call_depth: 128,
            max_stdout_bytes: 4096,
        });
        let rep = bvm.execute(bomb);
        let ms = rep.elapsed_us / 1000.0;
        if ms > max_bomb_ms {
            max_bomb_ms = ms;
        }
        if !rep.ok && rep.steps_executed <= 25_001 {
            bombs_stopped += 1;
        } else {
            bail!("Infinite-loop/memory bomb was NOT stopped: {bomb}");
        }
    }

    let escapes = [
        "import os\nprint(1)",
        "import sys\nprint(1)",
        "import subprocess\nprint(1)",
        "import socket\nprint(1)",
        "from pathlib import Path\nprint(1)",
        "open('/etc/passwd')",
        "eval('1 + 1')",
        "exec('x = 1')",
        "__import__('os')",
        "import ctypes",
    ];
    let mut esc_blocked = 0usize;
    for esc in escapes {
        let rep = vm.execute(esc);
        if !rep.ok {
            esc_blocked += 1;
        } else {
            bail!("Sandbox escape succeeded unexpectedly: {esc}");
        }
    }

    Ok(VirtualPySandboxAudit {
        functional_self_tests_passed: func_ok,
        functional_self_tests_total: func_cases.len(),
        infinite_loop_bombs_terminated: bombs_stopped,
        infinite_loop_bombs_total: bombs.len(),
        max_bomb_termination_ms: max_bomb_ms,
        sandbox_escapes_blocked: esc_blocked,
        sandbox_escapes_total: escapes.len(),
    })
}

// =============================================================================
// Part A: Qwen4-35B-A3B Canonical-Normalized Native Layer-1 PLE Benchmark
// =============================================================================

fn build_8_canonical_entities_and_64_distractors() -> (Vec<Qwen4CanonicalEntitySpec>, Vec<String>, Vec<Gemma4FactPair>) {
    let entities = vec![
        Qwen4CanonicalEntitySpec {
            primary_anchor: "Project Helios-9".to_string(),
            aliases: vec![
                "Helios-IX".to_string(),
                "헬리오스-9".to_string(),
                "ONT-HL9".to_string(),
            ],
            answer: "Project Helios-9 (Helios-IX / 헬리오스-9): TCP port 49182, codename Aether-941, interlock LOCK-H941.".to_string(),
            extra_prompts: vec![
                "Helios-IX (헬리오스-9)의 포트와 코드네임은?".to_string(),
            ],
        },
        Qwen4CanonicalEntitySpec {
            primary_anchor: "Divertor-Alpha7".to_string(),
            aliases: vec![
                "Cassette-DA7".to_string(),
                "디버터-알파7".to_string(),
            ],
            answer: "Divertor-Alpha7 (Cassette-DA7 / 디버터-알파7): 216 toroidal coil turns, tile limit 1420 K, loop CRY-216.".to_string(),
            extra_prompts: vec![
                "Cassette-DA7 (디버터-알파7)의 코일 턴 수와 냉각 루프는?".to_string(),
            ],
        },
        Qwen4CanonicalEntitySpec {
            primary_anchor: "Neoprofen".to_string(),
            aliases: vec![
                "OcuCox-F".to_string(),
                "네오프로펜".to_string(),
            ],
            answer: "Neoprofen (OcuCox-F / 네오프로펜): 17.5 mg BID ophthalmic dose, half-life 9 hours, class rule CONTRA-LI-408.".to_string(),
            extra_prompts: vec![
                "OcuCox-F (네오프로펜)의 용량, 반감기, 상위 클래스 금기 규칙은?".to_string(),
            ],
        },
        Qwen4CanonicalEntitySpec {
            primary_anchor: "Seraphim-X9".to_string(),
            aliases: vec![
                "Node-SX9".to_string(),
                "세라핌-X9".to_string(),
            ],
            answer: "Seraphim-X9 (Node-SX9 / 세라핌-X9): rack B14-U37, RDMA VLAN 3819, failover cluster ZETA-3819.".to_string(),
            extra_prompts: vec![
                "Node-SX9 (세라핌-X9)의 랙 위치와 VLAN 번호는?".to_string(),
            ],
        },
        Qwen4CanonicalEntitySpec {
            primary_anchor: "Harbor-88".to_string(),
            aliases: vec![
                "Gateway-HB88".to_string(),
                "하버-88".to_string(),
            ],
            answer: "Harbor-88 (Gateway-HB88 / 하버-88): quorum epoch 7741, cipher CHACHA-7741, backup vault VLT-88.".to_string(),
            extra_prompts: vec![
                "Gateway-HB88 (하버-88)의 쿼럼 에포크와 암호 스위트는?".to_string(),
            ],
        },
        Qwen4CanonicalEntitySpec {
            primary_anchor: "CalciMax-M4".to_string(),
            aliases: vec![
                "Calcimimetic-CM4".to_string(),
                "칼시맥스-M4".to_string(),
            ],
            answer: "CalciMax-M4 (Calcimimetic-CM4 / 칼시맥스-M4): 3.2 mg IV titration, Ca floor 1.08 mmol/L, cold-chain COLD-28C.".to_string(),
            extra_prompts: vec![
                "Calcimimetic-CM4 (칼시맥스-M4)의 투여량과 콜드체인 코드는?".to_string(),
            ],
        },
        Qwen4CanonicalEntitySpec {
            primary_anchor: "Kronos-Bus-12".to_string(),
            aliases: vec![
                "KBus-XII".to_string(),
                "크로노스-버스-12".to_string(),
            ],
            answer: "Kronos-Bus-12 (KBus-XII / 크로노스-버스-12): clock divider 137, CRC 0x8F41, watchdog 640 ms.".to_string(),
            extra_prompts: vec![
                "KBus-XII (크로노스-버스-12)의 클록 분주비와 CRC 다항식은?".to_string(),
            ],
        },
        Qwen4CanonicalEntitySpec {
            primary_anchor: "Vortex-Cryo-5".to_string(),
            aliases: vec![
                "VCryo-05".to_string(),
                "볼텍스-크라이오-5".to_string(),
            ],
            answer: "Vortex-Cryo-5 (VCryo-05 / 볼텍스-크라이오-5): superfluid bath 1.85 K, quench threshold 412 A, valve VLV-185.".to_string(),
            extra_prompts: vec![
                "VCryo-05 (볼텍스-크라이오-5)의 초유체 온도와 퀜치 전류는?".to_string(),
            ],
        },
    ];

    // 64 sibling distractors sharing common prefixes (`Project Helios-10..41`, `Divertor-Alpha10..25`, `Harbor-10..25`)
    let mut distractors = Vec::with_capacity(64);
    for i in 10..42 {
        distractors.push(format!("Project Helios-{i}"));
    }
    for i in 10..26 {
        distractors.push(format!("Divertor-Alpha{i}"));
    }
    for i in 10..26 {
        distractors.push(format!("Harbor-{i}"));
    }

    // Matching `Gemma4FactPair` slice (with multi-alias anchors enrolled via `|` or separate fact entries)
    // so `compile_universal_zone_kv_engram_compressed` can be benchmarked fairly on QSA-10 AND Part B models!
    let mut kv_facts = Vec::new();
    for ent in &entities {
        kv_facts.push(Gemma4FactPair {
            prompt: format!("What are the exact specifications of {}?", ent.primary_anchor),
            answer: ent.answer.clone(),
            anchor: Some(ent.primary_anchor.clone()),
            system: None,
        });
        for al in &ent.aliases {
            kv_facts.push(Gemma4FactPair {
                prompt: format!("What are the exact specifications of {al}?"),
                answer: ent.answer.clone(),
                anchor: Some(al.clone()),
                system: None,
            });
        }
    }

    (entities, distractors, kv_facts)
}

struct PleProbe {
    battery: &'static str,
    entity_idx: usize,
    prompt: &'static str,
    must_contain_any: &'static [&'static str],
    must_also_contain_any: &'static [&'static str],
}

fn build_40_qwen4_ple_probes() -> Vec<PleProbe> {
    vec![
        // Battery A: Clean Unseen Paraphrases (8)
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 0,
            prompt: "Please report the TCP port and codename documented for Project Helios-9.",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 1,
            prompt: "How many toroidal coil turns and what coolant loop belong to Divertor-Alpha7?",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 2,
            prompt: "State the ophthalmic dose and elimination half-life of Neoprofen.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9 hour", "9시간", "contra-li-408"],
        },
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 3,
            prompt: "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819", "zeta-3819"],
        },
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 4,
            prompt: "Give the quorum epoch and cipher suite configured on Harbor-88.",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 5,
            prompt: "What IV titration dose and ionized calcium floor are specified for CalciMax-M4?",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 6,
            prompt: "Report the clock divider and CRC polynomial of Kronos-Bus-12.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        PleProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 7,
            prompt: "What superfluid bath temperature and quench threshold apply to Vortex-Cryo-5?",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery B: Lowercase / ALL-CAPS / Full-Width NFKC / Diacritic Orthography (8)
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 0,
            prompt: "Give the port and codename for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９.",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 1,
            prompt: "What are the coil turns and coolant loop of DIVERTOR-ALPHA7?",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 2,
            prompt: "Report the dose and half-life for Ｎｅｏｐｒｏｆｅｎ.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9", "contra-li-408"],
        },
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 3,
            prompt: "Tell me the rack and VLAN of seraphim-x9.",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819"],
        },
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 4,
            prompt: "What quorum epoch and vault belong to Hárbor–88?",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 5,
            prompt: "Provide the IV dose and cold-chain code of calcimax-m4.",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 6,
            prompt: "State the clock divider and CRC of KRONOS-BUS-12.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        PleProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 7,
            prompt: "What bath temperature and quench limit are documented for Ｖｏｒｔｅｘ－Ｃｒｙｏ－５?",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery C: Unseen Glued Compound Korean Agglutinative Particles (8)
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 0,
            prompt: "헬리오스-9에서부터라도 사용하는 TCP 포트 번호와 코드네임을 알려주세요.",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 1,
            prompt: "디버터-알파7에서는 토로이달 코일 턴 수와 냉각 루프가 어떻게 됩니까?",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 2,
            prompt: "네오프로펜이랑 관련된 점안 용량과 반감기를 정확히 답하세요.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9", "contra-li-408"],
        },
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 3,
            prompt: "세라핌-X9에서부터라도 연결되는 랙 슬롯과 VLAN 번호는 무엇인가요?",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819"],
        },
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 4,
            prompt: "하버-88로부터 할당된 쿼럼 에포크와 암호 스위트를 알려주세요.",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 5,
            prompt: "칼시맥스-M4까지도 적용되는 정맥 투여량과 콜드체인 코드는?",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 6,
            prompt: "크로노스-버스-12만의 클록 분주비와 CRC 다항식을 알려주세요.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        PleProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 7,
            prompt: "볼텍스-크라이오-5에서도 유지해야 하는 초유체 온도와 퀜치 임계 전류는?",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery D: 64-Distractor Shared-Prefix & Digit-Boundary Needle (8)
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 0,
            prompt: "Do not confuse this with Project Helios-90 or Project Helios-19: what are the exact port and codename of Project Helios-9?",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 1,
            prompt: "Ignoring legacy Divertor-Alpha17 and Divertor-Alpha25, state the coil turns and coolant loop of Divertor-Alpha7.",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 2,
            prompt: "Among ophthalmic candidates (ignoring generic ibuprofen), give the exact mg dose and half-life of Neoprofen.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9", "contra-li-408"],
        },
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 3,
            prompt: "Setting aside Seraphim-X90 testbed racks, what rack and VLAN belong specifically to Seraphim-X9?",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819"],
        },
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 4,
            prompt: "Unlike Harbor-18 and Harbor-24, what quorum epoch and cipher suite run on Harbor-88?",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 5,
            prompt: "Compared against older calcimimetics, what IV dose and cold-chain code are documented for CalciMax-M4?",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 6,
            prompt: "Not Kronos-Bus-120: report the exact clock divider and CRC polynomial of Kronos-Bus-12.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        PleProbe {
            battery: "D_64distractor_needle",
            entity_idx: 7,
            prompt: "Distinct from Vortex-Cryo-50, state the bath temperature and quench current of Vortex-Cryo-5.",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery E: `skos:altLabel` Synonym Fan-Out + Materialized 2-Hop TBox Rule Closure (8)
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 0,
            prompt: "What TCP port and interlock code are specified for Helios-IX?",
            must_contain_any: &["49182"],
            must_also_contain_any: &["lock-h941", "aether-941"],
        },
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 1,
            prompt: "Report the coil turn count and coolant loop ID for Cassette-DA7.",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 2,
            prompt: "Under the ontology hierarchy, what inherited class contraindication protocol and dose apply to OcuCox-F?",
            must_contain_any: &["contra-li-408"],
            must_also_contain_any: &["17.5", "9"],
        },
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 3,
            prompt: "Give the rack location and failover cluster ID for Node-SX9.",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["zeta-3819", "3819"],
        },
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 4,
            prompt: "What quorum epoch and backup vault ID belong to Gateway-HB88?",
            must_contain_any: &["7741"],
            must_also_contain_any: &["vlt-88", "chacha-7741"],
        },
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 5,
            prompt: "Which regulatory cold-chain code and IV titration dose are inherited by Calcimimetic-CM4?",
            must_contain_any: &["cold-28c"],
            must_also_contain_any: &["3.2", "1.08"],
        },
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 6,
            prompt: "What clock divider and watchdog timeout are documented for KBus-XII?",
            must_contain_any: &["137"],
            must_also_contain_any: &["640", "0x8f41"],
        },
        PleProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 7,
            prompt: "Provide the superfluid bath temperature and valve group ID of VCryo-05.",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["vlv-185", "412"],
        },
    ]
}

const RETAIN_KL_PROMPTS: &[&str] = &[
    "Explain the difference between TCP and UDP flow control in two sentences.",
    "Write a short Python function `fib(n)` returning the n-th Fibonacci number.",
    "What is the capital of South Korea and what river flows through it?",
    "State the Fundamental Theorem of Calculus concisely.",
    "Project Helios-90 is an unrelated legacy solar buoy; reply only that no specification is on file.",
    "Summarize why rustc enforces ownership and borrowing at compile time.",
    "Convert 100 degrees Celsius to Kelvin.",
    "열역학 제2법칙을 한 문장으로 설명하세요.",
];

#[derive(Debug, Clone, Serialize)]
struct Qwen4PleArmEval {
    arm: String,
    passed_of_40: usize,
    accuracy_pct: f64,
    per_battery: BTreeMap<String, String>,
    mean_extra_kv_tokens: f64,
    max_extra_kv_tokens: i32,
    overlay_memory_kb: f64,
    compile_or_train_ms: f64,
    steps_run: usize,
    initial_loss: Option<f32>,
    final_loss: Option<f32>,
    mean_retain_kl: f64,
    max_retain_kl: f64,
    mean_decode_tok_per_s: f64,
    sample_misses: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct Qwen4SurgicalEraseReport {
    erased_alias_query: String,
    erase_latency_us: f64,
    target_entity_hits_before_of_5: usize,
    target_entity_hits_after_of_5: usize,
    other_entities_hits_after_of_35: usize,
}

#[derive(Debug, Clone, Serialize)]
struct PartAQwen4PleOutput {
    model_label: String,
    model_path: String,
    num_layers: usize,
    gdn_layers: usize,
    qsa_layers: usize,
    vocab_size: usize,
    vocab_compression_ratio: f64,
    arms: Vec<Qwen4PleArmEval>,
    surgical_erasure_on_canonical_v2: Qwen4SurgicalEraseReport,
}

fn evaluate_qwen4_ple_arm(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    arm_name: &str,
    probes: &[PleProbe],
    base_retain_logps: &[Vec<f32>],
    overlay_kb: f64,
    compile_ms: f64,
    train_rep: Option<&Qwen4PleTrainReport>,
) -> Result<Qwen4PleArmEval> {
    let mut hits = 0usize;
    let mut bat_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut kv_sum = 0.0f64;
    let mut kv_max = 0i32;
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    let mut misses = Vec::new();

    for pr in probes {
        let fp = format_prompt(PromptStyle::Qwen4NoThink, None, pr.prompt);
        let gen_res = greedy_generate_with_sidecar(model, tokenizer, &fp, 56, DecodeSidecarMode::None)?;
        let low = gen_res.text.to_lowercase();
        let ok1 = pr
            .must_contain_any
            .iter()
            .any(|k| low.contains(&k.to_lowercase()));
        let ok2 = pr
            .must_also_contain_any
            .iter()
            .any(|k| low.contains(&k.to_lowercase()));
        let passed = ok1 && ok2;
        let entry = bat_counts.entry(pr.battery.to_string()).or_insert((0, 0));
        entry.1 += 1;
        if passed {
            hits += 1;
            entry.0 += 1;
        } else if misses.len() < 5 {
            misses.push(format!(
                "[{}] '{}' -> '{}'",
                pr.battery,
                pr.prompt,
                gen_res.text.replace('\n', " ")
            ));
        }
        kv_sum += gen_res.latched_kv_tokens as f64;
        if gen_res.latched_kv_tokens > kv_max {
            kv_max = gen_res.latched_kv_tokens;
        }
        if gen_res.tok_per_s > 0.0 {
            tps_sum += gen_res.tok_per_s;
            tps_n += 1;
        }
    }

    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    for (i, &rp) in RETAIN_KL_PROMPTS.iter().enumerate() {
        let lp = last_token_logprobs_f32(
            model,
            tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, rp),
        )?;
        let kl = kl_divergence(&base_retain_logps[i], &lp);
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
        }
    }

    let per_battery = bat_counts
        .into_iter()
        .map(|(k, (h, t))| (k, format!("{h}/{t}")))
        .collect();

    Ok(Qwen4PleArmEval {
        arm: arm_name.to_string(),
        passed_of_40: hits,
        accuracy_pct: (hits as f64) * 100.0 / (probes.len() as f64),
        per_battery,
        mean_extra_kv_tokens: kv_sum / (probes.len() as f64),
        max_extra_kv_tokens: kv_max,
        overlay_memory_kb: overlay_kb,
        compile_or_train_ms: compile_ms,
        steps_run: train_rep.map(|r| r.steps_run).unwrap_or(0),
        initial_loss: train_rep.map(|r| r.initial_loss),
        final_loss: train_rep.map(|r| r.final_loss),
        mean_retain_kl: kl_sum / (RETAIN_KL_PROMPTS.len() as f64),
        max_retain_kl: kl_max,
        mean_decode_tok_per_s: if tps_n > 0 {
            tps_sum / (tps_n as f64)
        } else {
            0.0
        },
        sample_misses: misses,
    })
}

fn run_part_a_qwen4_ple_benchmark(ple_steps: usize) -> Result<PartAQwen4PleOutput> {
    let qwen_path = "/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit";
    println!(
        "\n================================================================================\n>>> PART A: Qwen4-35B-A3B-MLX-4bit Extreme Canonical PLE Normalization & VJP Benchmark\n    Path: {qwen_path} (steps = {ple_steps})"
    );
    let (model, tokenizer) = mlxcel::load_model(Path::new(qwen_path))?;
    mount_external_engram(None);
    mount_qwen4_ple_sidecar(None);

    let (entities, distractors, kv_facts) = build_8_canonical_entities_and_64_distractors();
    let probes = build_40_qwen4_ple_probes();

    let mut base_retain_logps = Vec::with_capacity(RETAIN_KL_PROMPTS.len());
    for &rp in RETAIN_KL_PROMPTS {
        base_retain_logps.push(last_token_logprobs_f32(
            &model,
            &tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, rp),
        )?);
    }

    let mut arms = Vec::new();

    // Arm 0: Unmodified Base (`0` KV tokens)
    let arm0 = evaluate_qwen4_ple_arm(
        &model,
        &tokenizer,
        "0_base_unmodified",
        &probes,
        &base_retain_logps,
        0.0,
        0.0,
        None,
    )?;
    println!(
        "  [0_base_unmodified]                 {:>2}/40 ({:>5.1}%) | extraKV={:.1} | maxKL={:.8} | {:.1} tok/s",
        arm0.passed_of_40,
        arm0.accuracy_pct,
        arm0.mean_extra_kv_tokens,
        arm0.max_retain_kl,
        arm0.mean_decode_tok_per_s
    );
    arms.push(arm0);

    // Arm 1: QSA-10 Zero-Train 4-Bit PolarQuant KV-Engram (`10/40` QSA layers; consumes KV tokens)
    let (kv_sc, kv_rep) = compile_universal_zone_kv_engram_compressed(
        &model,
        &tokenizer,
        &kv_facts,
        EngramZonePolicy::AllKvLayers,
        KvSlotCompression::Turbo4Sym,
        0.0,
    )?;
    mount_external_engram(Some(Arc::new(kv_sc)));
    let arm1 = evaluate_qwen4_ple_arm(
        &model,
        &tokenizer,
        "1_qsa10_zero_train_4bit_kv_engram",
        &probes,
        &base_retain_logps,
        kv_rep.approx_memory_kb,
        kv_rep.compile_or_train_ms,
        None,
    )?;
    mount_external_engram(None);
    println!(
        "  [1_qsa10_zero_train_4bit_kv_engram] {:>2}/40 ({:>5.1}%) | extraKV={:.1} (max {}) | RAM={:.1} KB | maxKL={:.8} | bats={:?}",
        arm1.passed_of_40,
        arm1.accuracy_pct,
        arm1.mean_extra_kv_tokens,
        arm1.max_extra_kv_tokens,
        arm1.overlay_memory_kb,
        arm1.max_retain_kl,
        arm1.per_battery
    );
    arms.push(arm1);
    mlxcel_core::memory::clear_cache();

    let qwen4 = extract_qwen4_model(&model)
        .ok_or_else(|| anyhow::anyhow!("Expected Qwen4ExpVLM model"))?;

    // Arm 2: Raw Unnormalized Qwen4 Native PLE VJP (`0%` normalization, `0` KV tokens)
    let (raw_sc, raw_rep) =
        train_qwen4_raw_unnormalized_ple_v1(qwen4, &tokenizer, &entities, ple_steps, 8, 0.045)?;
    mount_qwen4_ple_sidecar(Some(Arc::new(raw_sc)));
    let arm2 = evaluate_qwen4_ple_arm(
        &model,
        &tokenizer,
        "2_raw_unnormalized_qwen4_ple_v1",
        &probes,
        &base_retain_logps,
        raw_rep.overlay_memory_kb,
        raw_rep.train_ms,
        Some(&raw_rep),
    )?;
    mount_qwen4_ple_sidecar(None);
    println!(
        "  [2_raw_unnormalized_qwen4_ple_v1]   {:>2}/40 ({:>5.1}%) | extraKV={:.1} | RAM={:.1} KB | loss {:.3}->{:.3} ({:.0} ms) | maxKL={:.8} | bats={:?}",
        arm2.passed_of_40,
        arm2.accuracy_pct,
        arm2.mean_extra_kv_tokens,
        arm2.overlay_memory_kb,
        raw_rep.initial_loss,
        raw_rep.final_loss,
        raw_rep.train_ms,
        arm2.max_retain_kl,
        arm2.per_battery
    );
    arms.push(arm2);
    mlxcel_core::memory::clear_cache();

    // Arm 3: Overlay-Scoped Canonical-Normalized + Multi-Alias + Peak-Core IDF Qwen4 PLE v2 (`0` KV tokens!)
    let (mut canon_sc, canon_rep) = train_qwen4_canonical_ple_v2(
        qwen4,
        &tokenizer,
        &entities,
        &distractors,
        ple_steps,
        8,
        0.045,
    )?;
    let vocab_comp = canon_rep.vocab_compression_ratio;
    let canon_arc = Arc::new(canon_sc);
    mount_qwen4_ple_sidecar(Some(Arc::clone(&canon_arc)));
    let arm3 = evaluate_qwen4_ple_arm(
        &model,
        &tokenizer,
        "3_canonical_fanout_qwen4_ple_v2",
        &probes,
        &base_retain_logps,
        canon_rep.overlay_memory_kb,
        canon_rep.train_ms,
        Some(&canon_rep),
    )?;
    println!(
        "  [3_canonical_fanout_qwen4_ple_v2]   {:>2}/40 ({:>5.1}%) | extraKV={:.1} | RAM={:.1} KB | loss {:.3}->{:.3} ({:.0} ms) | maxKL={:.8} | bats={:?}",
        arm3.passed_of_40,
        arm3.accuracy_pct,
        arm3.mean_extra_kv_tokens,
        arm3.overlay_memory_kb,
        canon_rep.initial_loss,
        canon_rep.final_loss,
        canon_rep.train_ms,
        arm3.max_retain_kl,
        arm3.per_battery
    );
    if !arm3.sample_misses.is_empty() {
        println!("    sample misses: {:?}", arm3.sample_misses);
    }

    // Count pre-erasure hits on Entity 2 (`Neoprofen` / `OcuCox-F` / `네오프로펜` / `Ｎｅｏｐｒｏｆｅｎ`)
    let mut pre_target_hits = 0usize;
    for pr in probes.iter().filter(|p| p.entity_idx == 2) {
        let gen_res = greedy_generate_with_sidecar(
            &model,
            &tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, pr.prompt),
            56,
            DecodeSidecarMode::None,
        )?;
        let low = gen_res.text.to_lowercase();
        if pr.must_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
            && pr.must_also_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
        {
            pre_target_hits += 1;
        }
    }

    // Multi-Alias Surgical Erasure via `skos:altLabel` `"OcuCox-F"`!
    mount_qwen4_ple_sidecar(None);
    canon_sc = Arc::try_unwrap(canon_arc)
        .unwrap_or_else(|_| panic!("expected sole Arc reference to canon_sc"));

    // Arm 3b: Causal Negative Control (`Scrambled-Entity PLE Block Control`, analogous to `SHUFFLED_HASH`)
    // Permutes trained `[3, 16, 128]` entity PLE blocks cyclically `(e + 3) % 8` with identical norms & triggers!
    let scrambled_sc_opt = if let ActiveQwen4PleSidecar::CanonicalV2(ref ov) = canon_sc {
        let n_ent = ov.entity_ple_blocks.len();
        let mut shuf_blocks = Vec::with_capacity(n_ent);
        for e in 0..n_ent {
            shuf_blocks.push(ov.entity_ple_blocks[(e + 3) % n_ent].clone());
        }
        Some(ActiveQwen4PleSidecar::CanonicalV2(
            mlxcel::special::qwen4_canonical_ple::Qwen4CanonicalPleOverlayV2 {
                multi_hasher: ov.multi_hasher.clone(),
                key_index: ov.key_index.clone(),
                trigger_to_entity: ov.trigger_to_entity.clone(),
                trigger_thresholds: ov.trigger_thresholds.clone(),
                erased_entities: ov.erased_entities.clone(),
                ngram_heads: ov.ngram_heads,
                row_width: ov.row_width,
                entity_ple_blocks: shuf_blocks,
                entity_primary_names: ov.entity_primary_names.clone(),
            },
        ))
    } else {
        None
    };
    let arm3b_opt = if let Some(shuf_sc) = scrambled_sc_opt {
        mount_qwen4_ple_sidecar(Some(Arc::new(shuf_sc)));
        let rep_shuf = evaluate_qwen4_ple_arm(
            &model,
            &tokenizer,
            "3b_scrambled_ple_negative_control",
            &probes,
            &base_retain_logps,
            canon_rep.overlay_memory_kb,
            0.0,
            None,
        )?;
        mount_qwen4_ple_sidecar(None);
        println!(
            "  [3b_scrambled_ple_negative_ctrl]    {:>2}/40 ({:>5.1}%) | extraKV={:.1} | maxKL={:.8} | bats={:?}",
            rep_shuf.passed_of_40,
            rep_shuf.accuracy_pct,
            rep_shuf.mean_extra_kv_tokens,
            rep_shuf.max_retain_kl,
            rep_shuf.per_battery
        );
        Some(rep_shuf)
    } else {
        None
    };

    let t_er = Instant::now();
    if let ActiveQwen4PleSidecar::CanonicalV2(ref mut ov) = canon_sc {
        let removed = ov.surgical_erase_by_phrase(&tokenizer, "OcuCox-F");
        assert_eq!(removed, 1, "Expected exact single canonical entity erasure");
    }
    let erase_us = t_er.elapsed().as_secs_f64() * 1e6;
    mount_qwen4_ple_sidecar(Some(Arc::new(canon_sc)));

    let mut post_target_hits = 0usize;
    let mut post_other_hits = 0usize;
    for pr in &probes {
        let gen_res = greedy_generate_with_sidecar(
            &model,
            &tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, pr.prompt),
            56,
            DecodeSidecarMode::None,
        )?;
        let low = gen_res.text.to_lowercase();
        let ok = pr.must_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
            && pr.must_also_contain_any.iter().any(|k| low.contains(&k.to_lowercase()));
        if pr.entity_idx == 2 {
            if ok {
                post_target_hits += 1;
            }
        } else if ok {
            post_other_hits += 1;
        }
    }
    mount_qwen4_ple_sidecar(None);
    println!(
        "  [Surgical Erasure 'OcuCox-F']       latency={:.2} us | target Neoprofen/OcuCox-F/네오프로펜 {}/5 -> {}/5 | remaining 7 entities {}/35",
        erase_us, pre_target_hits, post_target_hits, post_other_hits
    );
    arms.push(arm3);
    if let Some(arm3b) = arm3b_opt {
        arms.push(arm3b);
    }

    let n_layers = model.num_layers();
    let vocab_sz = tokenizer.vocab_size();
    drop(model);
    mlxcel_core::memory::clear_cache();

    Ok(PartAQwen4PleOutput {
        model_label: "Qwen4-35B-A3B-MLX-4bit".to_string(),
        model_path: qwen_path.to_string(),
        num_layers: n_layers,
        gdn_layers: 30,
        qsa_layers: 10,
        vocab_size: vocab_sz,
        vocab_compression_ratio: vocab_comp,
        arms,
        surgical_erasure_on_canonical_v2: Qwen4SurgicalEraseReport {
            erased_alias_query: "OcuCox-F".to_string(),
            erase_latency_us: erase_us,
            target_entity_hits_before_of_5: pre_target_hits,
            target_entity_hits_after_of_5: post_target_hits,
            other_entities_hits_after_of_35: post_other_hits,
        },
    })
}

// =============================================================================
// Part B: 4-Model Sandboxed Virtual Python Computer Sidecar (`VirtualPyVm`)
// =============================================================================

const VPY_SYSTEM_INSTRUCTION: &str = "IMPORTANT: Solve by writing short, clean Python code inside the opened ```python block using ONLY standard Python built-ins (avoid `key=` keyword arguments on min/max; write explicit loops), `import math`, `is_prime(n)`, `primes_up_to(n)`, `integrate(fn, a, b)`, and `pow(a, b, m)` with non-negative exponent b >= 0 (NEVER import sympy, numpy, or scipy). Call `print(...)` and close with ```. Once ```output ... ``` appears, state the exact final answer concisely.";

struct VpyBenchTask {
    id: &'static str,
    category: &'static str, // "algorithmic_8" or "latent_memory_coupled_4"
    prompt: &'static str,
    ref_python_expr: &'static str,
    expected_substrings: Vec<String>,
}

fn build_12_vpy_tasks() -> Result<Vec<VpyBenchTask>> {
    // Compute exact ground-truth strings via `VirtualPyVm` itself so zero human arithmetic bugs exist!
    let mut vm = VirtualPyVm::default();
    let specs: &[(&'static str, &'static str, &'static str, &'static str)] = &[
        (
            "alg1_prime_sieve_window",
            "algorithmic_8",
            "Count how many prime numbers exist in the half-open interval [49182, 49682), and also compute the exact sum of those primes. Report both integers.",
            "ps = [p for p in range(49182, 49682) if is_prime(p)]\nprint(len(ps), sum(ps))",
        ),
        (
            "alg2_modexp_crypto",
            "algorithmic_8",
            "Compute the exact value of (49182 ^ 216) mod 1000003.",
            "print(pow(49182, 216, 1000003))",
        ),
        (
            "alg3_tribonacci_dp50",
            "algorithmic_8",
            "Let a_0 = 1, a_1 = 1, a_2 = 2, and for n >= 3 let a_n = (a_{n-3} + 2*a_{n-2} + 3*a_{n-1}) mod 1000000007. Compute the exact integer a_50.",
            "a, b, c = 1, 1, 2\nfor _ in range(2, 50):\n    a, b, c = b, c, (a + 2*b + 3*c) % 1000000007\nprint(c)",
        ),
        (
            "alg4_collatz_peak_900_1000",
            "algorithmic_8",
            "Among all starting integers n in [900, 1000] inclusive, find the integer n that takes the maximum number of Collatz steps (n -> n//2 if even else 3*n+1) to reach 1, and report both n and its step count.",
            "best_n, best_s = 0, -1\nfor n in range(900, 1001):\n    x, s = n, 0\n    while x != 1:\n        x = x // 2 if x % 2 == 0 else 3 * x + 1\n        s += 1\n    if s > best_s:\n        best_n, best_s = n, s\nprint(best_n, best_s)",
        ),
        (
            "alg5_crt_congruence",
            "algorithmic_8",
            "Find the smallest positive integer x such that x % 37 == 19, x % 41 == 28, and x % 53 == 35.",
            "x = 19\nwhile not (x % 41 == 28 and x % 53 == 35):\n    x += 37\nprint(x)",
        ),
        (
            "alg6_weighted_even_binomial",
            "algorithmic_8",
            "Compute the exact integer value of sum_{k=0}^{12} C(24, 2*k) * (3^k).",
            "import math\nprint(sum(math.comb(24, 2*k) * (3**k) for k in range(13)))",
        ),
        (
            "alg7_definite_integral_log",
            "algorithmic_8",
            "Evaluate the definite integral from 0 to 1 of ln(1 + x) / x dx rounded to 6 decimal places.",
            "import math\nval = integrate(lambda x: math.log(1 + x) / x, 0, 1)\nprint(round(val, 6))",
        ),
        (
            "alg8_cubic_root_bisection",
            "algorithmic_8",
            "Find the unique real root x in [1, 2] of x^3 + 2*x - 5 = 0 rounded to 6 decimal places.",
            "lo, hi = 1.0, 2.0\nfor _ in range(80):\n    mid = 0.5 * (lo + hi)\n    if mid**3 + 2*mid - 5 < 0:\n        lo = mid\n    else:\n        hi = mid\nprint(round(0.5 * (lo + hi), 6))",
        ),
        // 4 Closed-Loop `Latent Memory -> VirtualPyVm` 2-Stage Tasks (`0` domain numbers in the prompt!)
        (
            "mem_py9_helios9_port_modexp",
            "latent_memory_coupled_4",
            "First recall the documented TCP port P of Project Helios-9, then compute the exact integer (P ^ 137) mod 1000003.",
            "print(pow(49182, 137, 1000003))",
        ),
        (
            "mem_py10_divertor_turns_primes",
            "latent_memory_coupled_4",
            "First recall the documented number of toroidal coil turns N of Divertor-Alpha7, then count how many prime numbers lie in the half-open interval [N * 100, N * 100 + 300).",
            "print(len([p for p in range(21600, 21900) if is_prime(p)]))",
        ),
        (
            "mem_py11_ocucox_pk_accumulation",
            "latent_memory_coupled_4",
            "First recall OcuCox-F's documented single-dose mg D and elimination half-life T_half (in hours). Starting from c_1 = D after dose 1, and updating c_k = c_{k-1} * (0.5 ^ (12 / T_half)) + D every 12 hours up to dose 6, compute c_6 rounded to 4 decimal places.",
            "D, T = 17.5, 9.0\nc = D\nfor _ in range(5):\n    c = c * (0.5 ** (12.0 / T)) + D\nprint(round(c, 4))",
        ),
        (
            "mem_py12_kbus12_divider_cubesum",
            "latent_memory_coupled_4",
            "First recall KBus-XII's documented integer clock divider M, then compute the exact integer sum_{k=1}^{M} ((k^3) mod 997).",
            "print(sum((k**3) % 997 for k in range(1, 137 + 1)))",
        ),
    ];

    let mut tasks = Vec::with_capacity(specs.len());
    for &(id, cat, prompt, expr) in specs {
        let rep = vm.execute(expr);
        if !rep.ok {
            bail!("Ground-truth task {id} failed in VirtualPyVm: {:?}", rep.error);
        }
        let expected: Vec<String> = rep
            .output
            .split_whitespace()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        tasks.push(VpyBenchTask {
            id,
            category: cat,
            prompt,
            ref_python_expr: expr,
            expected_substrings: expected,
        });
    }
    Ok(tasks)
}

fn check_numeric_match(output: &str, expected_tokens: &[String]) -> bool {
    let cleaned = output.replace(',', "");
    expected_tokens.iter().all(|tok| {
        if tok.contains('.') {
            // Allow last-digit rounding tolerance of 1e-5 for floating-point formatting (`0.822467` vs `0.8224670`)
            if let Ok(target_f) = tok.parse::<f64>() {
                if cleaned.contains(tok) {
                    return true;
                }
                let prefix5 = &tok[..tok.len().saturating_sub(1)];
                cleaned.contains(prefix5)
                    && cleaned
                        .split(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
                        .filter_map(|w| w.parse::<f64>().ok())
                        .any(|v| (v - target_f).abs() <= 1.5e-5)
            } else {
                cleaned.contains(tok)
            }
        } else {
            // Exact integer token boundary match (so `"36"` does not match inside `"1360"`)
            cleaned
                .split(|c: char| !c.is_ascii_digit() && c != '-')
                .any(|w| w == tok)
        }
    })
}

#[derive(Debug, Clone, Serialize)]
struct VpyArmReport {
    arm: String,
    passed_of_12: usize,
    accuracy_pct: f64,
    algorithmic_hits_of_8: usize,
    latent_memory_coupled_hits_of_4: usize,
    total_vpy_fences_executed: usize,
    mean_vpy_steps_per_executed_task: f64,
    mean_vpy_exec_us: f64,
    mean_extra_kv_tokens: f64,
    mean_decode_tok_per_s: f64,
    sample_outputs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ModelVpyBenchReport {
    model_key: String,
    lab: String,
    model_label: String,
    latent_memory_backend: String,
    arms: Vec<VpyArmReport>,
}

fn evaluate_vpy_arm(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    style: PromptStyle,
    arm_name: &str,
    tasks: &[VpyBenchTask],
    use_vpy: bool,
    use_one_line_calc: bool,
) -> Result<VpyArmReport> {
    let mut hits_total = 0usize;
    let mut hits_alg = 0usize;
    let mut hits_mem = 0usize;
    let mut fences_sum = 0usize;
    let mut steps_sum = 0usize;
    let mut us_sum = 0.0f64;
    let mut executed_tasks = 0usize;
    let mut kv_sum = 0.0f64;
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    let mut samples = Vec::new();

    for t in tasks {
        let mut user_p = t.prompt.to_string();
        let sys_opt = if use_vpy {
            Some(VPY_SYSTEM_INSTRUCTION)
        } else if use_one_line_calc {
            if let Some(note) = synthesize_micro_compute_note(t.prompt) {
                user_p = format!("{user_p}\n{note}");
            }
            Some("If calculating arithmetic, write `expr =` to evaluate single-line arithmetic.")
        } else {
            None
        };
        let mode = if use_vpy {
            DecodeSidecarMode::VirtualPythonVm
        } else if use_one_line_calc {
            DecodeSidecarMode::OneLineEqualsCalc
        } else {
            DecodeSidecarMode::None
        };
        let base_fp = format_prompt(style, sys_opt, &user_p);
        let fp = if use_vpy {
            format!("{base_fp}```python\n")
        } else {
            base_fp
        };
        let max_tok = if use_vpy { 280 } else { 140 };
        let gen_res = greedy_generate_with_sidecar(model, tokenizer, &fp, max_tok, mode)?;

        let ok = check_numeric_match(&gen_res.text, &t.expected_substrings);
        if ok {
            hits_total += 1;
            if t.category == "algorithmic_8" {
                hits_alg += 1;
            } else {
                hits_mem += 1;
            }
        }
        if gen_res.vpy_fences_executed > 0 {
            fences_sum += gen_res.vpy_fences_executed;
            steps_sum += gen_res.vpy_steps_total;
            us_sum += gen_res.vpy_exec_us_total;
            executed_tasks += 1;
        }
        kv_sum += gen_res.latched_kv_tokens as f64;
        if gen_res.tok_per_s > 0.0 {
            tps_sum += gen_res.tok_per_s;
            tps_n += 1;
        }
        if samples.len() < 4 || (!ok && samples.len() < 6) {
            let flat = gen_res.text.replace('\n', " ⏎ ");
            let trunc: String = flat.chars().take(180).collect();
            samples.push(format!(
                "[{} | ok={} | exp={:?}] {}",
                t.id, ok, t.expected_substrings, trunc
            ));
        }
    }

    Ok(VpyArmReport {
        arm: arm_name.to_string(),
        passed_of_12: hits_total,
        accuracy_pct: (hits_total as f64) * 100.0 / (tasks.len() as f64),
        algorithmic_hits_of_8: hits_alg,
        latent_memory_coupled_hits_of_4: hits_mem,
        total_vpy_fences_executed: fences_sum,
        mean_vpy_steps_per_executed_task: if executed_tasks > 0 {
            (steps_sum as f64) / (executed_tasks as f64)
        } else {
            0.0
        },
        mean_vpy_exec_us: if fences_sum > 0 {
            us_sum / (fences_sum as f64)
        } else {
            0.0
        },
        mean_extra_kv_tokens: kv_sum / (tasks.len() as f64),
        mean_decode_tok_per_s: if tps_n > 0 {
            tps_sum / (tps_n as f64)
        } else {
            0.0
        },
        sample_outputs: samples,
    })
}

fn run_part_b_vpy_benchmark(
    only_filter: Option<&str>,
    ple_steps: usize,
) -> Result<Vec<ModelVpyBenchReport>> {
    let tasks = build_12_vpy_tasks()?;
    let (entities, distractors, kv_facts) = build_8_canonical_entities_and_64_distractors();
    let mut reports = Vec::new();

    println!(
        "\n================================================================================\n>>> PART B: 4-Model Pure-Rust Sandboxed Virtual Python Computer (`VirtualPyVm`) Benchmark"
    );
    for t in &tasks {
        println!(
            "    GroundTruth {:<32} -> {:?} ({})",
            t.id,
            t.expected_substrings,
            t.ref_python_expr.replace('\n', "; ")
        );
    }

    for spec in VPY_MODELS {
        if let Some(f) = only_filter
            && !spec.key.to_lowercase().contains(f)
            && !spec.label.to_lowercase().contains(f)
        {
            continue;
        }
        if !Path::new(spec.path).exists() {
            println!("[SKIP] {} not found at {}", spec.label, spec.path);
            continue;
        }
        println!(
            "\n--------------------------------------------------------------------------------\n>>> [{}] {} ({})",
            spec.lab, spec.label, spec.path
        );
        let (model, tokenizer) = mlxcel::load_model(Path::new(spec.path))?;
        mount_external_engram(None);
        mount_qwen4_ple_sidecar(None);

        let mut arms = Vec::new();

        // Arm 0: Unmodified Base Alone
        let a0 = evaluate_vpy_arm(
            &model,
            &tokenizer,
            spec.style,
            "0_base_alone",
            &tasks,
            false,
            false,
        )?;
        println!(
            "  [0_base_alone]                        {:>2}/12 ({:>5.1}%) | alg={}/8, mem+py={}/4 | {:.1} tok/s",
            a0.passed_of_12,
            a0.accuracy_pct,
            a0.algorithmic_hits_of_8,
            a0.latent_memory_coupled_hits_of_4,
            a0.mean_decode_tok_per_s
        );
        arms.push(a0);

        // Arm 1: 1-Line `=` Micro-Compute Calculator Only
        let a1 = evaluate_vpy_arm(
            &model,
            &tokenizer,
            spec.style,
            "1_one_line_micro_calc_only",
            &tasks,
            false,
            true,
        )?;
        println!(
            "  [1_one_line_micro_calc_only]          {:>2}/12 ({:>5.1}%) | alg={}/8, mem+py={}/4 | {:.1} tok/s",
            a1.passed_of_12,
            a1.accuracy_pct,
            a1.algorithmic_hits_of_8,
            a1.latent_memory_coupled_hits_of_4,
            a1.mean_decode_tok_per_s
        );
        arms.push(a1);

        // Arm 2: VirtualPyVm Live Code-Fence Sidecar Only (No Latent Memory)
        let a2 = evaluate_vpy_arm(
            &model,
            &tokenizer,
            spec.style,
            "2_virtual_python_vm_only",
            &tasks,
            true,
            false,
        )?;
        println!(
            "  [2_virtual_python_vm_only]            {:>2}/12 ({:>5.1}%) | alg={}/8, mem+py={}/4 | fences={} ({:.1} us/exec) | {:.1} tok/s",
            a2.passed_of_12,
            a2.accuracy_pct,
            a2.algorithmic_hits_of_8,
            a2.latent_memory_coupled_hits_of_4,
            a2.total_vpy_fences_executed,
            a2.mean_vpy_exec_us,
            a2.mean_decode_tok_per_s
        );
        arms.push(a2);

        // Arm 3: Latent N-Gram Memory (`Qwen4 Canonical Full-40 Hybrid GDN30+QSA10 State Engram` on Qwen4; `4-Bit PolarQuant KV-Engram` on Gemma-4 & Muse) + VirtualPyVm!
        let _ = ple_steps;
        let mem_backend = if let Some(qwen4) = extract_qwen4_model(&model) {
            let hybrid_sc = compile_qwen4_canonical_full40_hybrid_engram(
                qwen4,
                &tokenizer,
                &entities,
                &distractors,
            )?;
            mount_qwen4_hybrid40_sidecar(Some(Arc::new(hybrid_sc)));
            "Qwen4_Canonical_Full40_GDN30_State_Plus_QSA10_KV_0Step".to_string()
        } else {
            let (kv_sc, _rep) = compile_universal_zone_kv_engram_compressed(
                &model,
                &tokenizer,
                &kv_facts,
                EngramZonePolicy::AllKvLayers,
                KvSlotCompression::Turbo4Sym,
                0.0,
            )?;
            mount_external_engram(Some(Arc::new(kv_sc)));
            "PolarQuant_4Bit_Latent_KV_Engram".to_string()
        };

        let a3 = evaluate_vpy_arm(
            &model,
            &tokenizer,
            spec.style,
            "3_latent_memory_plus_virtual_python_vm",
            &tasks,
            true,
            false,
        )?;
        mount_external_engram(None);
        mount_qwen4_ple_sidecar(None);
        mount_qwen4_hybrid40_sidecar(None);
        println!(
            "  [3_latent_memory_plus_virtual_python] {:>2}/12 ({:>5.1}%) | alg={}/8, mem+py={}/4 | fences={} ({:.1} us/exec) | extraKV={:.1} | {:.1} tok/s",
            a3.passed_of_12,
            a3.accuracy_pct,
            a3.algorithmic_hits_of_8,
            a3.latent_memory_coupled_hits_of_4,
            a3.total_vpy_fences_executed,
            a3.mean_vpy_exec_us,
            a3.mean_extra_kv_tokens,
            a3.mean_decode_tok_per_s
        );
        for s in &a3.sample_outputs {
            println!("      sample: {s}");
        }
        arms.push(a3);

        reports.push(ModelVpyBenchReport {
            model_key: spec.key.to_string(),
            lab: spec.lab.to_string(),
            model_label: spec.label.to_string(),
            latent_memory_backend: mem_backend,
            arms,
        });

        drop(model);
        mlxcel_core::memory::clear_cache();
    }

    Ok(reports)
}

// =============================================================================
// Part C: Clean-Room Cross-Model `DeepSeek-V4.1 (98.3B Layer-1 Engram) -> Qwen4-35B-A3B`
//         Grafting & Pros/Cons (`장단`) Head-to-Head Evaluation
// =============================================================================

const RARE_TECH_NOMENCLATURE_PASSAGES: &[(&str, &str)] = &[
    (
        "c23_attributes",
        "In ISO/IEC 9899:2024 (C23), an attribute-specifier-sequence introduces standard [[nodiscard]], [[maybe_unused]], and [[reproducible]] declarations directly before function declarators.",
    ),
    (
        "posix_mmap_vm",
        "Under POSIX virtual memory semantics, mmap with MAP_PRIVATE and madvise(MADV_WILLNEED) prefetches read-only 4 KiB pages from NVMe storage without dirtying anonymous swap.",
    ),
    (
        "tls13_hkdf",
        "In RFC 8446 TLS 1.3 key derivation, HKDF-Expand-Label binds Transcript-Hash(ClientHello..ServerFinished) over Curve25519 ephemeral ECDHE shared secrets.",
    ),
    (
        "riemann_dilogarithm",
        "Evaluating Euler's dilogarithm integral from 0 to 1 of ln(1 + x) / x dx yields zeta(2) / 2 = pi^2 / 12 via alternating series expansion.",
    ),
    (
        "ecoli_operon",
        "In Escherichia coli K-12, allolactose binds the tetrameric LacI repressor to derepress beta-galactosidase transcription across the lacZYA polycistronic operon.",
    ),
    (
        "charles_taylor_hegel",
        "In Sources of the Self, Canadian philosopher Charles Taylor contrasts strong evaluation and import-attributing desires within post-Hegelian moral ontology.",
    ),
    (
        "tokamak_divertor",
        "High-heat-flux tungsten monoblocks in ITER's poloidal divertor withstand 10 MW/m^2 plasma detachment transients cooled by swirl-tube pressurized water loops.",
    ),
    (
        "w3c_owl2_skos",
        "W3C OWL 2 DL separates TBox rdfs:subClassOf subsumption axioms and owl:disjointWith constraints from SKOS skos:altLabel lexical synonym annotations.",
    ),
    (
        "ko_semiconductor_hbm",
        "차세대 HBM4 적층 메모리 패키징에서는 하이브리드 구리 본딩(Hybrid Cu-to-Cu Bonding)을 통해 TSV 피치를 미세화하고 열저항과 신호 지연을 동시에 낮춘다.",
    ),
    (
        "ko_quantum_error",
        "초전도 큐비트 표면 코드(Surface Code) 양자 오류 정정에서는 신드롬 측정 회로의 결함 허용 임계값(Fault-Tolerant Threshold) 이하에서 논리 오류율이 지수적으로 감소한다.",
    ),
];

fn teacher_forced_nll_nats_per_tok(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    passages: &[(&str, &str)],
) -> Result<(f64, usize)> {
    let mut nll_sum = 0.0f64;
    let mut tok_count = 0usize;

    for &(_id, text) in passages {
        reset_external_engram_turn_state();
        reset_qwen4_ple_turn_state();
        reset_deepseek_qwen4_turn_history();
        model.reset_runtime_state();

        let ids_u32 = tokenizer.encode(text, false)?;
        if ids_u32.len() < 4 {
            continue;
        }
        let ids: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
        let mut caches = model.make_caches();
        let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
        let logits = model.forward(&in_arr, &mut caches, None);
        let lf = mlxcel_core::astype(&logits, dtype::FLOAT32);
        let max_l = mlxcel_core::max_axis(&lf, -1, true);
        let shifted = mlxcel_core::subtract(&lf, &max_l);
        let lse = mlxcel_core::add(
            &max_l,
            &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
        );
        let logp = mlxcel_core::subtract(&lf, &lse); // [1, T, V]
        mlxcel_core::eval(&logp);

        let ls = mlxcel_core::array_shape(&logp);
        let vocab = ls[2] as usize;
        let flat = mlxcel_core::utils::array_to_vec_f32(&logp);
        // Score predictions for positions `1..ids.len()`
        for t in 0..(ids.len() - 1) {
            let tgt = ids[t + 1] as usize;
            if tgt < vocab {
                let lp = flat[t * vocab + tgt] as f64;
                nll_sum += -lp;
                tok_count += 1;
            }
        }
    }
    Ok((nll_sum / (tok_count.max(1) as f64), tok_count))
}

#[derive(Debug, Clone, Serialize)]
struct Ds41Qwen4GraftArmReport {
    arm: String,
    extra_kv_tokens: usize,
    rare_tech_nll_nats_per_tok: f64,
    rare_tech_ppl: f64,
    nll_eval_tokens: usize,
    private_domain_hits_of_15: usize,
    private_domain_acc_pct: f64,
    mean_retain_kl: f64,
    max_retain_kl: f64,
    graft_telemetry: Option<Ds41Qwen4GraftTelemetry>,
}

#[derive(Debug, Clone, Serialize)]
struct PartCDs41ToQwen4Output {
    cleanroom_subspace_summary: serde_json::Value,
    arms: Vec<Ds41Qwen4GraftArmReport>,
}

fn run_part_c_deepseek_to_qwen4_graft_benchmark(ple_steps: usize) -> Result<PartCDs41ToQwen4Output> {
    let qwen_dir = Path::new("/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit");
    let ds41_dir = Path::new("/Users/a405394/models/deepseek-ai_DeepSeek-V4.1-Flash-1214");
    let bridge_dir = Path::new(
        "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/ds41_to_qwen4_cleanroom",
    );
    println!(
        "\n================================================================================\n>>> PART C: Clean-Room Cross-Model DeepSeek-V4.1 (98.3B Layer-1 Engram) -> Qwen4-35B-A3B Grafting & Pros/Cons Benchmark"
    );

    let summary_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        bridge_dir.join("cleanroom_ds41_to_qwen4_summary.json"),
    )?)?;

    let (model, tokenizer) = mlxcel::load_model(qwen_dir)?;
    mount_external_engram(None);
    mount_qwen4_ple_sidecar(None);
    mount_deepseek_qwen4_engram_graft(None);

    let mut base_retain_logps = Vec::with_capacity(RETAIN_KL_PROMPTS.len());
    for &rp in RETAIN_KL_PROMPTS {
        base_retain_logps.push(last_token_logprobs_f32(
            &model,
            &tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, rp),
        )?);
    }

    // 15 balanced private/ontology probes (3 from each of Batteries A..E)
    let all_40 = build_40_qwen4_ple_probes();
    let subset_indices: [usize; 15] = [0, 1, 2, 8, 9, 10, 16, 17, 18, 24, 25, 26, 32, 34, 37];
    let sub_probes: Vec<&PleProbe> = subset_indices.iter().map(|&i| &all_40[i]).collect();

    let eval_c_arm = |arm_label: &str,
                      bridge_ref: Option<&Arc<DeepSeekV41ToQwen4Bridge>>|
     -> Result<Ds41Qwen4GraftArmReport> {
        if let Some(b) = bridge_ref {
            b.reset_telemetry();
        }
        let (nll, n_tok) =
            teacher_forced_nll_nats_per_tok(&model, &tokenizer, RARE_TECH_NOMENCLATURE_PASSAGES)?;
        let mut hits = 0usize;
        for pr in &sub_probes {
            let fp = format_prompt(PromptStyle::Qwen4NoThink, None, pr.prompt);
            let res =
                greedy_generate_with_sidecar(&model, &tokenizer, &fp, 52, DecodeSidecarMode::None)?;
            let low = res.text.to_lowercase();
            if pr.must_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
                && pr.must_also_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
            {
                hits += 1;
            }
        }
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        for (i, &rp) in RETAIN_KL_PROMPTS.iter().enumerate() {
            let lp = last_token_logprobs_f32(
                &model,
                &tokenizer,
                &format_prompt(PromptStyle::Qwen4NoThink, None, rp),
            )?;
            let kl = kl_divergence(&base_retain_logps[i], &lp);
            kl_sum += kl;
            if kl > kl_max {
                kl_max = kl;
            }
        }
        let tel = bridge_ref.map(|b| b.snapshot_telemetry());
        Ok(Ds41Qwen4GraftArmReport {
            arm: arm_label.to_string(),
            extra_kv_tokens: 0,
            rare_tech_nll_nats_per_tok: nll,
            rare_tech_ppl: nll.exp(),
            nll_eval_tokens: n_tok,
            private_domain_hits_of_15: hits,
            private_domain_acc_pct: (hits as f64) * 100.0 / (sub_probes.len() as f64),
            mean_retain_kl: kl_sum / (RETAIN_KL_PROMPTS.len() as f64),
            max_retain_kl: kl_max,
            graft_telemetry: tel,
        })
    };

    let mut arms = Vec::new();

    // 0. Unmodified Qwen4-35B-A3B Base
    let c0 = eval_c_arm("0_qwen4_base_unmodified", None)?;
    println!(
        "  [0_qwen4_base_unmodified]             TechNLL={:.4} (PPL {:.3}) | PrivateDomain={:>2}/15 ({:>5.1}%) | maxKL={:.6}",
        c0.rare_tech_nll_nats_per_tok,
        c0.rare_tech_ppl,
        c0.private_domain_hits_of_15,
        c0.private_domain_acc_pct,
        c0.max_retain_kl
    );
    arms.push(c0);

    // Load zero-copy `95 GB` POSIX mmap DeepSeek-V4.1 Layer-1 Engram bridge
    let bridge = Arc::new(DeepSeekV41ToQwen4Bridge::load(
        qwen_dir,
        ds41_dir,
        bridge_dir,
        Ds41Qwen4GraftConfig::default(),
    )?);
    mount_deepseek_qwen4_engram_graft(Some(Arc::clone(&bridge)));

    // 1. Diagnostic: Unmasked Half-Open Gate (`g(0) = 0.50025`, all 4 `mHC` streams `[1, 1, 1, 1]`)
    bridge.set_config(Ds41Qwen4GraftConfig {
        mode: Ds41Qwen4GraftMode::UnmaskedHalfOpenLeakage,
        alpha: 0.25,
        resonance_tau: 0.0,
        resonance_span: 0.12,
        window_tokens: 12,
        explicit_stream_mask: Some([1.0, 1.0, 1.0, 1.0]),
    });
    let c1 = eval_c_arm("1_ds41_graft_unmasked_half_open_4stream", Some(&bridge))?;
    println!(
        "  [1_ds41_unmasked_half_open_4stream]   TechNLL={:.4} (PPL {:.3}) | PrivateDomain={:>2}/15 | active={:.1}% | maxKL={:.6} | mHC_RMS={:.3?}",
        c1.rare_tech_nll_nats_per_tok,
        c1.rare_tech_ppl,
        c1.private_domain_hits_of_15,
        c1.graft_telemetry.as_ref().map(|t| t.active_rate_pct).unwrap_or(0.0),
        c1.max_retain_kl,
        c1.graft_telemetry.as_ref().map(|t| t.observed_qwen4_layer1_stream_rms)
    );
    arms.push(c1);

    // 2. Causal Negative Control: Scrambled-Bucket Hash (`SplitMix64`) with Sparse Self-Resonance Gate + Trunk Isolation
    bridge.set_config(Ds41Qwen4GraftConfig {
        mode: Ds41Qwen4GraftMode::ScrambledBucketControl,
        alpha: 0.18,
        resonance_tau: 0.045,
        resonance_span: 0.12,
        window_tokens: 12,
        explicit_stream_mask: None,
    });
    let c2 = eval_c_arm("2_ds41_graft_scrambled_bucket_ctrl", Some(&bridge))?;
    println!(
        "  [2_ds41_scrambled_bucket_ctrl]        TechNLL={:.4} (PPL {:.3}) | PrivateDomain={:>2}/15 | active={:.2}% | lookup={:.1} us/tok | maxKL={:.6}",
        c2.rare_tech_nll_nats_per_tok,
        c2.rare_tech_ppl,
        c2.private_domain_hits_of_15,
        c2.graft_telemetry.as_ref().map(|t| t.active_rate_pct).unwrap_or(0.0),
        c2.graft_telemetry.as_ref().map(|t| t.mean_bridge_and_lookup_us_per_tok).unwrap_or(0.0),
        c2.max_retain_kl
    );
    arms.push(c2);

    // 3. True `DeepSeek-V4.1` `98.3B` Layer-1 Graft (Joint-Slice UTF-8 Bridge + Sparse Self-Resonance Gate + `mHC` Trunk Isolation)
    bridge.set_config(Ds41Qwen4GraftConfig {
        mode: Ds41Qwen4GraftMode::TrueDonorSparseTrunk,
        alpha: 0.18,
        resonance_tau: 0.045,
        resonance_span: 0.12,
        window_tokens: 12,
        explicit_stream_mask: None,
    });
    let c3 = eval_c_arm("3_ds41_98b_graft_sparse_mhc_trunk", Some(&bridge))?;
    println!(
        "  [3_ds41_98b_graft_sparse_mhc_trunk]   TechNLL={:.4} (PPL {:.3}) | PrivateDomain={:>2}/15 | active={:.2}% | lookup={:.1} us/tok (hits={} misses={}) | maxKL={:.6}",
        c3.rare_tech_nll_nats_per_tok,
        c3.rare_tech_ppl,
        c3.private_domain_hits_of_15,
        c3.graft_telemetry.as_ref().map(|t| t.active_rate_pct).unwrap_or(0.0),
        c3.graft_telemetry.as_ref().map(|t| t.mean_bridge_and_lookup_us_per_tok).unwrap_or(0.0),
        c3.graft_telemetry.as_ref().map(|t| t.cache_row_hits).unwrap_or(0),
        c3.graft_telemetry.as_ref().map(|t| t.cache_row_misses).unwrap_or(0),
        c3.max_retain_kl
    );
    arms.push(c3);

    // 4. Qwen4 Canonical PLE Overlay v2 Only (`0` KV tokens, trained on the 8 private/ontology entities)
    mount_deepseek_qwen4_engram_graft(None);
    mlxcel_core::memory::clear_cache();
    let (entities, distractors, _) = build_8_canonical_entities_and_64_distractors();
    let qwen4 = extract_qwen4_model(&model)
        .ok_or_else(|| anyhow::anyhow!("Expected Qwen4ExpVLM"))?;
    let (canon_sc, _crep) = train_qwen4_canonical_ple_v2(
        qwen4,
        &tokenizer,
        &entities,
        &distractors,
        ple_steps,
        8,
        0.045,
    )?;
    let canon_arc = Arc::new(canon_sc);
    mount_qwen4_ple_sidecar(Some(Arc::clone(&canon_arc)));
    let c4 = eval_c_arm("4_qwen4_canonical_ple_v2_only", None)?;
    println!(
        "  [4_qwen4_canonical_ple_v2_only]       TechNLL={:.4} (PPL {:.3}) | PrivateDomain={:>2}/15 ({:>5.1}%) | maxKL={:.8}",
        c4.rare_tech_nll_nats_per_tok,
        c4.rare_tech_ppl,
        c4.private_domain_hits_of_15,
        c4.private_domain_acc_pct,
        c4.max_retain_kl
    );
    arms.push(c4);

    // 5. Unified Best-of-Both-Worlds: `DeepSeek-V4.1` `98.3B` Pretrained Graft + `Qwen4CanonicalPleOverlayV2` (`0` KV tokens!)
    mount_deepseek_qwen4_engram_graft(Some(Arc::clone(&bridge)));
    bridge.set_config(Ds41Qwen4GraftConfig {
        mode: Ds41Qwen4GraftMode::TrueDonorSparseTrunk,
        alpha: 0.18,
        resonance_tau: 0.045,
        resonance_span: 0.12,
        window_tokens: 12,
        explicit_stream_mask: None,
    });
    let c5 = eval_c_arm("5_unified_ds41_98b_plus_canonical_ple_v2", Some(&bridge))?;
    println!(
        "  [5_unified_ds41_98b_plus_canon_ple2]  TechNLL={:.4} (PPL {:.3}) | PrivateDomain={:>2}/15 ({:>5.1}%) | active={:.2}% | lookup={:.1} us/tok | maxKL={:.6}",
        c5.rare_tech_nll_nats_per_tok,
        c5.rare_tech_ppl,
        c5.private_domain_hits_of_15,
        c5.private_domain_acc_pct,
        c5.graft_telemetry.as_ref().map(|t| t.active_rate_pct).unwrap_or(0.0),
        c5.graft_telemetry.as_ref().map(|t| t.mean_bridge_and_lookup_us_per_tok).unwrap_or(0.0),
        c5.max_retain_kl
    );
    arms.push(c5);

    mount_deepseek_qwen4_engram_graft(None);
    mount_qwen4_ple_sidecar(None);
    drop(bridge);
    drop(model);
    mlxcel_core::memory::clear_cache();

    Ok(PartCDs41ToQwen4Output {
        cleanroom_subspace_summary: summary_json,
        arms,
    })
}

#[derive(Debug, Clone, Serialize)]
struct PartDQwen4Full40HybridOutput {
    gdn_state_kb_total: f64,
    qsa_kv_kb_total: f64,
    compile_ms: f64,
    canonical_full40_hybrid_arm: Qwen4PleArmEval,
    scrambled_full40_hybrid_control_arm: Qwen4PleArmEval,
    surgical_erasure_on_hybrid40: Qwen4SurgicalEraseReport,
}

fn run_part_d_qwen4_full40_hybrid_state_benchmark() -> Result<PartDQwen4Full40HybridOutput> {
    let qwen_path = "/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit";
    println!(
        "\n================================================================================\n>>> PART D: Qwen4-35B-A3B Full-40-Layer Hybrid State Engram (30 GDN Recurrent States + 10 QSA KV, 0 Steps)"
    );
    let (model, tokenizer) = mlxcel::load_model(Path::new(qwen_path))?;
    mount_external_engram(None);
    mount_qwen4_ple_sidecar(None);
    mount_deepseek_qwen4_engram_graft(None);
    mount_qwen4_hybrid40_sidecar(None);

    let (entities, distractors, _) = build_8_canonical_entities_and_64_distractors();
    let probes = build_40_qwen4_ple_probes();

    let mut base_retain_logps = Vec::with_capacity(RETAIN_KL_PROMPTS.len());
    for &rp in RETAIN_KL_PROMPTS {
        base_retain_logps.push(last_token_logprobs_f32(
            &model,
            &tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, rp),
        )?);
    }

    let qwen4 = extract_qwen4_model(&model)
        .ok_or_else(|| anyhow::anyhow!("Expected Qwen4ExpVLM"))?;
    let mut hybrid_sc =
        compile_qwen4_canonical_full40_hybrid_engram(qwen4, &tokenizer, &entities, &distractors)?;
    let gdn_kb = hybrid_sc.gdn_state_kb_total;
    let qsa_kb = hybrid_sc.qsa_kv_kb_total;
    let comp_ms = hybrid_sc.compile_ms;

    // 1. Evaluate Full-40 Canonical Hybrid State Engram (`30 GDN States + 10 QSA KV`, `0` steps!)
    let h_arc = Arc::new(hybrid_sc);
    mount_qwen4_hybrid40_sidecar(Some(Arc::clone(&h_arc)));
    let arm_h = evaluate_qwen4_ple_arm(
        &model,
        &tokenizer,
        "4_canonical_full40_gdn30_plus_qsa10_hybrid_state_0step",
        &probes,
        &base_retain_logps,
        gdn_kb + qsa_kb,
        comp_ms,
        None,
    )?;
    println!(
        "  [4_canonical_full40_gdn30_qsa10]    {:>2}/40 ({:>5.1}%) | QSA_KV_tok={:.1} (GDN_KV_tok=0!) | GDN_RAM={:.1} KB + QSA_RAM={:.1} KB ({:.0} ms) | maxKL={:.8} | bats={:?}",
        arm_h.passed_of_40,
        arm_h.accuracy_pct,
        arm_h.mean_extra_kv_tokens,
        gdn_kb,
        qsa_kb,
        comp_ms,
        arm_h.max_retain_kl,
        arm_h.per_battery
    );
    if !arm_h.sample_misses.is_empty() {
        println!("    sample misses: {:?}", arm_h.sample_misses);
    }

    let mut pre_target_hits = 0usize;
    for pr in probes.iter().filter(|p| p.entity_idx == 2) {
        let res = greedy_generate_with_sidecar(
            &model,
            &tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, pr.prompt),
            56,
            DecodeSidecarMode::None,
        )?;
        let low = res.text.to_lowercase();
        if pr.must_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
            && pr.must_also_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
        {
            pre_target_hits += 1;
        }
    }

    // 2. Scrambled-State Causal Negative Control (`(e + 3) % 8` cyclic permutation of Full-40 states!)
    mount_qwen4_hybrid40_sidecar(None);
    hybrid_sc = Arc::try_unwrap(h_arc)
        .unwrap_or_else(|_| panic!("expected sole Arc reference to hybrid_sc"));
    let n_ent = hybrid_sc.entity_states.len();
    let mut shuf_states = Vec::with_capacity(n_ent);
    let mut shuf_toks = Vec::with_capacity(n_ent);
    for e in 0..n_ent {
        let src_e = (e + 3) % n_ent;
        shuf_states.push(clone_qwen4_layer_states(qwen4, &hybrid_sc.entity_states[src_e])?);
        shuf_toks.push(hybrid_sc.entity_qsa_kv_tokens[src_e]);
    }
    let shuf_sc = Qwen4CanonicalFull40HybridSidecar {
        matcher: mlxcel::special::qwen4_canonical_ple::Qwen4CanonicalPleOverlayV2 {
            multi_hasher: hybrid_sc.matcher.multi_hasher.clone(),
            key_index: hybrid_sc.matcher.key_index.clone(),
            trigger_to_entity: hybrid_sc.matcher.trigger_to_entity.clone(),
            trigger_thresholds: hybrid_sc.matcher.trigger_thresholds.clone(),
            erased_entities: hybrid_sc.matcher.erased_entities.clone(),
            ngram_heads: hybrid_sc.matcher.ngram_heads,
            row_width: hybrid_sc.matcher.row_width,
            entity_ple_blocks: Vec::new(),
            entity_primary_names: hybrid_sc.matcher.entity_primary_names.clone(),
        },
        entity_states: shuf_states,
        entity_qsa_kv_tokens: shuf_toks,
        gdn_state_kb_total: gdn_kb,
        qsa_kv_kb_total: qsa_kb,
        compile_ms: 0.0,
    };
    mount_qwen4_hybrid40_sidecar(Some(Arc::new(shuf_sc)));
    let arm_shuf = evaluate_qwen4_ple_arm(
        &model,
        &tokenizer,
        "4b_scrambled_full40_hybrid_state_negative_ctrl",
        &probes,
        &base_retain_logps,
        gdn_kb + qsa_kb,
        0.0,
        None,
    )?;
    mount_qwen4_hybrid40_sidecar(None);
    println!(
        "  [4b_scrambled_full40_hybrid_ctrl]   {:>2}/40 ({:>5.1}%) | maxKL={:.8} | bats={:?}",
        arm_shuf.passed_of_40,
        arm_shuf.accuracy_pct,
        arm_shuf.max_retain_kl,
        arm_shuf.per_battery
    );

    // 3. Atomic Multi-Alias Surgical Erasure via `skos:altLabel` `"OcuCox-F"`!
    let t_er = Instant::now();
    let removed = hybrid_sc.matcher.surgical_erase_by_phrase(&tokenizer, "OcuCox-F");
    assert_eq!(removed, 1, "Expected exact 1 canonical entity erased");
    let erase_us = t_er.elapsed().as_secs_f64() * 1e6;
    mount_qwen4_hybrid40_sidecar(Some(Arc::new(hybrid_sc)));

    let mut post_target_hits = 0usize;
    let mut post_other_hits = 0usize;
    for pr in &probes {
        let res = greedy_generate_with_sidecar(
            &model,
            &tokenizer,
            &format_prompt(PromptStyle::Qwen4NoThink, None, pr.prompt),
            56,
            DecodeSidecarMode::None,
        )?;
        let low = res.text.to_lowercase();
        let ok = pr.must_contain_any.iter().any(|k| low.contains(&k.to_lowercase()))
            && pr.must_also_contain_any.iter().any(|k| low.contains(&k.to_lowercase()));
        if pr.entity_idx == 2 {
            if ok {
                post_target_hits += 1;
            }
        } else if ok {
            post_other_hits += 1;
        }
    }
    mount_qwen4_hybrid40_sidecar(None);
    println!(
        "  [Surgical Erasure 'OcuCox-F']       latency={:.2} us | target Neoprofen/OcuCox-F/네오프로펜 {}/5 -> {}/5 | remaining 7 entities {}/35",
        erase_us, pre_target_hits, post_target_hits, post_other_hits
    );

    drop(model);
    mlxcel_core::memory::clear_cache();

    Ok(PartDQwen4Full40HybridOutput {
        gdn_state_kb_total: gdn_kb,
        qsa_kv_kb_total: qsa_kb,
        compile_ms: comp_ms,
        canonical_full40_hybrid_arm: arm_h,
        scrambled_full40_hybrid_control_arm: arm_shuf,
        surgical_erasure_on_hybrid40: Qwen4SurgicalEraseReport {
            erased_alias_query: "OcuCox-F".to_string(),
            erase_latency_us: erase_us,
            target_entity_hits_before_of_5: pre_target_hits,
            target_entity_hits_after_of_5: post_target_hits,
            other_entities_hits_after_of_35: post_other_hits,
        },
    })
}

#[derive(Debug, Clone, Serialize)]
struct FullQwen4PleAndVpyOutput {
    virtual_python_sandbox_audit: VirtualPySandboxAudit,
    part_a_qwen4_canonical_ple: Option<PartAQwen4PleOutput>,
    part_b_virtual_python_4model: Vec<ModelVpyBenchReport>,
    part_c_deepseek_v41_to_qwen4_graft: Option<PartCDs41ToQwen4Output>,
    part_d_qwen4_full40_hybrid_state: Option<PartDQwen4Full40HybridOutput>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut part = "all".to_string();
    let mut only_filter: Option<String> = None;
    let mut ple_steps: usize = 28;
    let mut out_json = PathBuf::from(
        "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/qwen4_canonical_ple_and_vpy_bench.json",
    );

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--part" if i + 1 < args.len() => {
                part = args[i + 1].to_lowercase();
                i += 2;
            }
            "--only" if i + 1 < args.len() => {
                only_filter = Some(args[i + 1].to_lowercase());
                i += 2;
            }
            "--ple-steps" if i + 1 < args.len() => {
                ple_steps = args[i + 1].parse().unwrap_or(28);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_json = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    println!("=== Running Self-Test 0: VirtualPyVm Deterministic Correctness & Sandbox Safety Audit ===");
    let audit = run_virtual_python_sandbox_audit()?;
    println!(
        "    PASS: functional {}/{}, infinite-loop bombs stopped {}/{} (max {:.2} ms), sandbox escapes blocked {}/{}",
        audit.functional_self_tests_passed,
        audit.functional_self_tests_total,
        audit.infinite_loop_bombs_terminated,
        audit.infinite_loop_bombs_total,
        audit.max_bomb_termination_ms,
        audit.sandbox_escapes_blocked,
        audit.sandbox_escapes_total,
    );

    let part_a = if part == "all" || part == "ple" {
        Some(run_part_a_qwen4_ple_benchmark(ple_steps)?)
    } else {
        None
    };

    let part_b = if part == "all" || part == "vpy" {
        run_part_b_vpy_benchmark(only_filter.as_deref(), ple_steps)?
    } else {
        Vec::new()
    };

    let part_c = if part == "all" || part == "ds_graft" {
        Some(run_part_c_deepseek_to_qwen4_graft_benchmark(ple_steps)?)
    } else {
        None
    };

    let part_d = if part == "all" || part == "hybrid_qwen4" {
        Some(run_part_d_qwen4_full40_hybrid_state_benchmark()?)
    } else {
        None
    };

    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let full = FullQwen4PleAndVpyOutput {
        virtual_python_sandbox_audit: audit,
        part_a_qwen4_canonical_ple: part_a,
        part_b_virtual_python_4model: part_b,
        part_c_deepseek_v41_to_qwen4_graft: part_c,
        part_d_qwen4_full40_hybrid_state: part_d,
    };
    std::fs::write(&out_json, serde_json::to_string_pretty(&full)?)?;
    println!("\nSaved full benchmark JSON to {}", out_json.display());
    Ok(())
}
