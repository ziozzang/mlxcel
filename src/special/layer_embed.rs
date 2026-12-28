// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Full-Depth Post-Layer Residual Embedding & Zero-Training Reranker Extractor
//! (`POST /v1/special/layer_embeddings`).
//!
//! 1. Single-sentence Bi-Encoder mode (`span_prefixes = None`, 100% backward-compatible):
//!    captures `embed`, `layer_0 .. layer_{T-1}`, `final_norm` across 2 pools
//!    (`[num_prompts, 2, num_stages, hidden_size]`: `0 = last_token`, `1 = mean_non_bos`).
//! 2. Cross-Encoder 4-Span Reranker mode (`span_prefixes = Some(prefixes)`):
//!    captures 4 pools (`[num_prompts, 4, num_stages, hidden_size]`):
//!      - `0 = last_token` (`h[:, T-1, :]`)
//!      - `1 = mean_non_bos` (`mean(h[:, non_bos_start..T, :])`)
//!      - `2 = query_span_mean` (`mean(h[:, non_bos_start..span_start, :])`)
//!      - `3 = candidate_span_mean` (`mean(h[:, span_start..T, :])`)
//! 3. Multi-Vector `Platonic-ColBERT` Token Sequence mode (`output_token_seq_bin_path = Some(..)`):
//!    exports `[T_non_bos, H]` float32 token matrices at `target_visit` (`stop_after_visit`, `skip_lm_head`).
//! 4. Zero-Token Full-Depth Logit/PMI Reranker mode (`compute_rerank_logits = true`):
//!    evaluates exact `candidate_span_nlls` (`nats/token` on `span_start..T`) and
//!    `yes_no_logit_margins` (`log(P(" Yes")+P("Yes")) - log(P(" No")+P("No"))` at `T-1`)
//!    in a single prefill pass (`0` decoded tokens).

use std::cell::RefCell;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::param_id::current_model_fingerprint;
use super::scanner::encode_prompt;

static LAYER_EMBED_ACTIVE: AtomicBool = AtomicBool::new(false);

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct LayerEmbedRequest {
    pub prompts: Vec<String>,
    /// Optional per-prompt query-prefix strings (`len == prompts.len()`) defining the
    /// exact token boundary `span_start` where the candidate document begins.
    /// When provided, captures 4 pools (`last_token`, `mean_non_bos`, `query_span_mean`, `candidate_span_mean`).
    #[serde(default)]
    pub span_prefixes: Option<Vec<String>>,
    /// Tokenize raw sentence text (`add_special_tokens = true`, no chat assistant wrapper)
    /// so causal LLMs receive bare text input.
    #[serde(default = "default_true")]
    pub raw_mode: bool,
    #[serde(default = "default_true")]
    pub no_think: bool,
    /// Capture `embed`, every `layer_0 .. layer_{T-1}`, and `final_norm` (when `false`,
    /// captures only `target_visit`).
    #[serde(default = "default_true")]
    pub capture_all_layers: bool,
    /// Specific layer visit index to capture when `capture_all_layers == false`
    /// (defaults to `stop_after_visit` if set).
    #[serde(default)]
    pub target_visit: Option<usize>,
    /// Optional list of specific layer visit indices (e.g. `[l_syn, l_uni]`) to capture in a
    /// single early-exited forward pass when `capture_all_layers == false` (`2-Tap Blending`).
    #[serde(default)]
    pub target_visits: Option<Vec<usize>>,
    /// Physical early-exit: break out of the decoder layer loop immediately after
    /// `visit_idx == stop_after_visit`, skipping all deeper layers.
    #[serde(default)]
    pub stop_after_visit: Option<usize>,
    /// Skip the final `lm_head` vocabulary projection (`[H -> V]`) when extracting embeddings.
    #[serde(default = "default_true")]
    pub skip_lm_head: bool,
    /// Optional binary output path writing little-endian `f32` array of shape
    /// `[num_prompts, num_pools, num_stages, hidden_size]`.
    #[serde(default)]
    pub output_bin_path: Option<String>,
    /// Optional binary output path writing variable-length token matrices at `target_visit`:
    /// repeated `[u32 n_tok, f32[n_tok * hidden_size]]` for `Zero-Training Platonic-ColBERT MaxSim`.
    #[serde(default)]
    pub output_token_seq_bin_path: Option<String>,
    /// Compute zero-token `candidate_span_nlls` and `yes_no_logit_margins` from `lm_head` logits.
    #[serde(default)]
    pub compute_rerank_logits: bool,
    /// Optional granular selector when `compute_rerank_logits = true`:
    /// `"both"` (default), `"yes_no_only"` (1-row final `log_softmax` + GPU `take`), or `"span_nll_only"` (GPU `take_along_axis` + `mean_axis`).
    #[serde(default)]
    pub rerank_logit_mode: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerEmbedReport {
    pub model_fingerprint: String,
    pub num_prompts: usize,
    pub hidden_size: usize,
    pub num_stages: usize,
    pub stage_names: Vec<String>,
    pub token_counts: Vec<usize>,
    pub non_bos_starts: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub span_starts: Option<Vec<usize>>,
    pub stop_after_visit: Option<usize>,
    pub skip_lm_head: bool,
    pub elapsed_ms: f64,
    pub prompts_per_sec: f64,
    pub output_bin_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_token_seq_bin_path: Option<String>,
    pub shape: [usize; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_span_nlls: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yes_no_logit_margins: Option<Vec<f32>>,
}

struct ActiveCaptureState {
    capture_hidden_stages: bool,
    capture_all_layers: bool,
    target_visit: Option<usize>,
    target_visits: Vec<usize>,
    stop_after_visit: Option<usize>,
    skip_lm_head: bool,
    non_bos_start: usize,
    span_start: Option<usize>,
    capture_token_seq: bool,
    stages: Vec<(String, Vec<UniquePtr<MlxArray>>)>,
    token_seq_arr: Option<UniquePtr<MlxArray>>,
}

thread_local! {
    static CAPTURE_STATE: RefCell<Option<ActiveCaptureState>> = const { RefCell::new(None) };
}

pub struct LayerEmbedGuard;

impl Drop for LayerEmbedGuard {
    fn drop(&mut self) {
        LAYER_EMBED_ACTIVE.store(false, Ordering::Release);
        CAPTURE_STATE.with(|s| {
            *s.borrow_mut() = None;
        });
    }
}

pub(crate) struct SavedCaptureState(Option<ActiveCaptureState>);

pub(crate) fn take_saved_capture_state() -> Option<SavedCaptureState> {
    CAPTURE_STATE.with(|s| s.borrow_mut().take().map( Some ).map(SavedCaptureState))
}

pub(crate) fn put_saved_capture_state(saved: Option<SavedCaptureState>) {
    CAPTURE_STATE.with(|s| {
        *s.borrow_mut() = saved.and_then(|w| w.0);
    });
    let active = CAPTURE_STATE.with(|s| s.borrow().is_some());
    LAYER_EMBED_ACTIVE.store(active, Ordering::Release);
}

#[allow(clippy::too_many_arguments)]
fn enter_prompt_capture(
    capture_hidden_stages: bool,
    capture_all_layers: bool,
    target_visit: Option<usize>,
    target_visits: Vec<usize>,
    stop_after_visit: Option<usize>,
    skip_lm_head: bool,
    non_bos_start: usize,
    span_start: Option<usize>,
    capture_token_seq: bool,
) -> LayerEmbedGuard {
    CAPTURE_STATE.with(|s| {
        *s.borrow_mut() = Some(ActiveCaptureState {
            capture_hidden_stages,
            capture_all_layers,
            target_visit,
            target_visits,
            stop_after_visit,
            skip_lm_head,
            non_bos_start,
            span_start,
            capture_token_seq,
            stages: Vec::with_capacity(72),
            token_seq_arr: None,
        });
    });
    LAYER_EMBED_ACTIVE.store(true, Ordering::Release);
    LayerEmbedGuard
}

/// Arm physical early-exit after `stop_after_visit` (`skip_lm_head = true`) without
/// copying full layer tensors to host (used by real-time white-box `/v1/moderations`).
pub(crate) fn enter_early_exit_only_scope(stop_after_visit: Option<usize>) -> LayerEmbedGuard {
    enter_prompt_capture(
        false,
        false,
        None,
        Vec::new(),
        stop_after_visit,
        true,
        0,
        None,
        false,
    )
}

/// Execute a single forward pass on `tokens` (respecting any active early-exit scope).
pub(crate) fn forward_tokens_only(model: &LoadedModel, tokens: &[i32]) -> Result<()> {
    let _ = forward_for_layer_embed(model, tokens, false, false, false, 0, &[], &[])?;
    Ok(())
}

/// Execute ONE single frozen forward pass (`0` VJP / `0` autograd!) capturing:
/// 1. `last_token` FP32 hidden vector (`[H]`) for every stage (`"embed"`, `"layer_0"`, ..., `"layer_{L-1}"`, `"final_norm"`), AND
/// 2. `last_token` FP32 full-vocabulary logits (`[V]`).
pub(crate) fn capture_all_stages_and_last_logits_once(
    model: &LoadedModel,
    tokens: &[i32],
) -> Result<(std::collections::BTreeMap<String, Vec<f32>>, Vec<f32>)> {
    if tokens.is_empty() {
        bail!("capture_all_stages_and_last_logits_once requires non-empty tokens");
    }
    model.reset_runtime_state();
    let _guard = enter_prompt_capture(
        true,
        true,
        None,
        Vec::new(),
        None,
        false,
        0,
        None,
        false,
    );
    let l = tokens.len();
    let input_ids = mlxcel_core::from_slice_i32(tokens, &[1, l as i32]);
    let active_schedule = super::active_layer_schedule(model.num_layers());
    let layer_state = match active_schedule.as_deref() {
        Some(sched) => model.make_layer_state_for_schedule(sched),
        None => model.make_layer_state(),
    };
    let out = if let Some(mut layers) = layer_state {
        let req = LayerStateForward {
            input_ids: &input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: None,
            row_last_pos: None,
            seq_ids: None,
        };
        let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
        model
            .forward_layer_state(&req, std::slice::from_mut(&mut slice))
            .map_err(|e| anyhow::anyhow!("capture_all_stages forward_layer_state failed: {e}"))?
    } else {
        let mut caches = match active_schedule.as_deref() {
            Some(sched) => (0..sched.len())
                .map(|_| mlxcel_core::layers::KVCache::new())
                .collect(),
            None => model.make_caches(),
        };
        model.forward(&input_ids, &mut caches, None)
    };

    let sh = mlxcel_core::array_shape(&out);
    if sh.len() != 3 || sh[1] < 1 {
        bail!("unexpected logits shape {sh:?} in capture_all_stages_and_last_logits_once");
    }
    let last_t = sh[1] - 1;
    let vocab = sh[2];
    let last_lg = mlxcel_core::astype(
        &mlxcel_core::reshape(
            &mlxcel_core::slice(&out, &[0, last_t, 0], &[1, last_t + 1, vocab]),
            &[vocab],
        ),
        dtype::FLOAT32,
    );
    mlxcel_core::eval(&last_lg);
    let logits_vec = mlxcel_core::utils::array_to_vec_f32(&last_lg);

    let (names, n_pools, h, raw, _) = finish_prompt_capture()?;
    let mut stage_map = std::collections::BTreeMap::new();
    if n_pools >= 1 && h > 0 {
        // Pool 0 (`last_token`) occupies the first `names.len() * h` floats in `raw`.
        for (si, name) in names.into_iter().enumerate() {
            let byte_start = si * h * 4;
            let byte_end = byte_start + h * 4;
            if byte_end <= raw.len() {
                let vec: Vec<f32> = raw[byte_start..byte_end]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                stage_map.insert(name, vec);
            }
        }
    }
    Ok((stage_map, logits_vec))
}

/// Fast single-instruction check (`Ordering::Relaxed`) for normal inference paths.
#[inline(always)]
pub fn is_active() -> bool {
    LAYER_EMBED_ACTIVE.load(Ordering::Relaxed)
}

#[inline(always)]
pub fn should_skip_lm_head() -> bool {
    if !is_active() {
        return false;
    }
    CAPTURE_STATE.with(|s| s.borrow().as_ref().is_some_and(|st| st.skip_lm_head))
}

fn mean_span_3d(h: &MlxArray, beg: i32, end: i32, dim: i32) -> UniquePtr<MlxArray> {
    let b = beg.clamp(0, (end - 1).max(0));
    let e = end.max(b + 1);
    let span_slice = mlxcel_core::slice(h, &[0, b, 0], &[1, e, dim]);
    let span_f32 = mlxcel_core::astype(&span_slice, dtype::FLOAT32);
    let mean_arr = mlxcel_core::mean_axis(&span_f32, 1, false);
    mlxcel_core::reshape(&mean_arr, &[dim])
}

fn mean_span_2d(h: &MlxArray, beg: i32, end: i32, dim: i32) -> UniquePtr<MlxArray> {
    let b = beg.clamp(0, (end - 1).max(0));
    let e = end.max(b + 1);
    let span_slice = mlxcel_core::slice(h, &[b, 0], &[e, dim]);
    let span_f32 = mlxcel_core::astype(&span_slice, dtype::FLOAT32);
    let mean_arr = mlxcel_core::mean_axis(&span_f32, 0, false);
    mlxcel_core::reshape(&mean_arr, &[dim])
}

fn slice_pools_f32(
    h: &MlxArray,
    non_bos_start: usize,
    span_start: Option<usize>,
) -> Option<Vec<UniquePtr<MlxArray>>> {
    let shape = mlxcel_core::array_shape(h);
    if shape.len() == 3 {
        let t_len = shape[1];
        let dim = shape[2];
        if t_len <= 0 || dim <= 0 {
            return None;
        }
        let last_slice = mlxcel_core::slice(h, &[0, t_len - 1, 0], &[1, t_len, dim]);
        let last_1d = mlxcel_core::astype(&mlxcel_core::reshape(&last_slice, &[dim]), dtype::FLOAT32);
        let beg = (non_bos_start as i32).clamp(0, t_len - 1);
        let mean_1d = mean_span_3d(h, beg, t_len, dim);
        if let Some(sp) = span_start {
            let sp_i = (sp as i32).clamp((beg + 1).min(t_len - 1), (t_len - 1).max(0));
            let q_end = sp_i.max(beg + 1).min(t_len);
            let q_mean_1d = mean_span_3d(h, beg, q_end, dim);
            let c_mean_1d = mean_span_3d(h, sp_i, t_len, dim);
            Some(vec![last_1d, mean_1d, q_mean_1d, c_mean_1d])
        } else {
            Some(vec![last_1d, mean_1d])
        }
    } else if shape.len() == 2 {
        let t_len = shape[0];
        let dim = shape[1];
        if t_len <= 0 || dim <= 0 {
            return None;
        }
        let last_slice = mlxcel_core::slice(h, &[t_len - 1, 0], &[t_len, dim]);
        let last_1d = mlxcel_core::astype(&mlxcel_core::reshape(&last_slice, &[dim]), dtype::FLOAT32);
        let beg = (non_bos_start as i32).clamp(0, t_len - 1);
        let mean_1d = mean_span_2d(h, beg, t_len, dim);
        if let Some(sp) = span_start {
            let sp_i = (sp as i32).clamp((beg + 1).min(t_len - 1), (t_len - 1).max(0));
            let q_end = sp_i.max(beg + 1).min(t_len);
            let q_mean_1d = mean_span_2d(h, beg, q_end, dim);
            let c_mean_1d = mean_span_2d(h, sp_i, t_len, dim);
            Some(vec![last_1d, mean_1d, q_mean_1d, c_mean_1d])
        } else {
            Some(vec![last_1d, mean_1d])
        }
    } else {
        None
    }
}

fn slice_token_seq_f32(h: &MlxArray, non_bos_start: usize) -> Option<UniquePtr<MlxArray>> {
    let shape = mlxcel_core::array_shape(h);
    if shape.len() == 3 {
        let t_len = shape[1];
        let dim = shape[2];
        if t_len <= 0 || dim <= 0 {
            return None;
        }
        let beg = (non_bos_start as i32).clamp(0, t_len - 1);
        let n_tok = t_len - beg;
        let span = mlxcel_core::slice(h, &[0, beg, 0], &[1, t_len, dim]);
        let f32_span = mlxcel_core::astype(&span, dtype::FLOAT32);
        Some(mlxcel_core::reshape(&f32_span, &[n_tok, dim]))
    } else if shape.len() == 2 {
        let t_len = shape[0];
        let dim = shape[1];
        if t_len <= 0 || dim <= 0 {
            return None;
        }
        let beg = (non_bos_start as i32).clamp(0, t_len - 1);
        let span = mlxcel_core::slice(h, &[beg, 0], &[t_len, dim]);
        Some(mlxcel_core::astype(&span, dtype::FLOAT32))
    } else {
        None
    }
}

/// Record token embedding tensor `h` (`[1, T, H]`) immediately prior to `layer_0`.
#[inline]
pub fn record_embed_input(h: &MlxArray) {
    if !is_active() {
        return;
    }
    CAPTURE_STATE.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut()
            && st.capture_hidden_stages
            && st.capture_all_layers
            && st.stages.is_empty()
            && let Some(pools) = slice_pools_f32(h, st.non_bos_start, st.span_start)
        {
            st.stages.push(("embed".to_string(), pools));
        }
    });
}

/// Record post-layer cumulative residual `h` after `visit_idx`, returning `true`
/// when the decoder should physically early-exit (`break`) after this layer.
#[inline]
pub fn after_layer_visit(visit_idx: usize, h: &MlxArray) -> bool {
    if !is_active() {
        return false;
    }
    CAPTURE_STATE.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            let want = st.capture_all_layers
                || st.target_visit == Some(visit_idx)
                || st.target_visits.contains(&visit_idx);
            if st.capture_hidden_stages
                && want
                && let Some(pools) = slice_pools_f32(h, st.non_bos_start, st.span_start)
            {
                st.stages.push((format!("layer_{visit_idx}"), pools));
            }
            if st.capture_token_seq
                && st.target_visit == Some(visit_idx)
                && st.token_seq_arr.is_none()
            {
                st.token_seq_arr = slice_token_seq_f32(h, st.non_bos_start);
            }
            st.stop_after_visit.is_some_and(|stop| visit_idx >= stop)
        } else {
            false
        }
    })
}

static LAST_FINAL_NORM_TAP_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LAST_FINAL_NORM_ROW_F32: std::cell::RefCell<Option<Vec<f32>>> = const { std::cell::RefCell::new(None) };
}

pub fn set_last_final_norm_tap(enabled: bool) {
    LAST_FINAL_NORM_TAP_ACTIVE.store(enabled, Ordering::Relaxed);
    if !enabled {
        LAST_FINAL_NORM_ROW_F32.with(|c| *c.borrow_mut() = None);
    }
}

pub fn take_last_final_norm_row_f32() -> Option<Vec<f32>> {
    LAST_FINAL_NORM_ROW_F32.with(|c| c.borrow_mut().take())
}

/// Record post-final-RMSNorm sequence hidden state `h_norm` (`[1, T, H]`) prior to `lm_head`.
#[inline]
pub fn record_final_norm(h_norm: &MlxArray) {
    if LAST_FINAL_NORM_TAP_ACTIVE.load(Ordering::Relaxed) {
        let sh = mlxcel_core::array_shape(h_norm);
        if sh.len() == 3 && sh[1] >= 1 {
            let last_t = sh[1] - 1;
            let row = mlxcel_core::astype(
                &mlxcel_core::slice(h_norm, &[0, last_t, 0], &[1, last_t + 1, sh[2]]),
                mlxcel_core::dtype::FLOAT32,
            );
            mlxcel_core::eval(&row);
            let vec = mlxcel_core::utils::array_to_vec_f32(&row);
            LAST_FINAL_NORM_ROW_F32.with(|c| *c.borrow_mut() = Some(vec));
        } else if sh.len() == 2 && sh[0] >= 1 {
            let last_t = sh[0] - 1;
            let row = mlxcel_core::astype(
                &mlxcel_core::slice(h_norm, &[last_t, 0], &[last_t + 1, sh[1]]),
                mlxcel_core::dtype::FLOAT32,
            );
            mlxcel_core::eval(&row);
            let vec = mlxcel_core::utils::array_to_vec_f32(&row);
            LAST_FINAL_NORM_ROW_F32.with(|c| *c.borrow_mut() = Some(vec));
        }
    }
    if !is_active() {
        return;
    }
    CAPTURE_STATE.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut()
            && st.capture_hidden_stages
            && st.capture_all_layers
            && st.stop_after_visit.is_none()
            && let Some(pools) = slice_pools_f32(h_norm, st.non_bos_start, st.span_start)
        {
            st.stages.push(("final_norm".to_string(), pools));
        }
    });
}

/// Materialize all captured stages (+ optional token sequence) for the current prompt.
/// Returns `(stage_names, num_pools, hidden_size, raw_pool_bytes, optional_n_tok_and_bytes)`.
fn finish_prompt_capture() -> Result<(Vec<String>, usize, usize, Vec<u8>, Option<(u32, Vec<u8>)>)> {
    let (stages, tok_seq_opt) = CAPTURE_STATE.with(|s| {
        s.borrow_mut()
            .as_mut()
            .map(|st| (std::mem::take(&mut st.stages), st.token_seq_arr.take()))
            .unwrap_or_default()
    });

    let tok_bytes_opt = if let Some(t_arr) = tok_seq_opt {
        let contig_t = mlxcel_core::contiguous(&t_arr, false);
        mlxcel_core::eval(&contig_t);
        let t_shape = mlxcel_core::array_shape(&contig_t);
        if t_shape.len() != 2 {
            bail!("unexpected token_seq shape {t_shape:?}");
        }
        let n_tok = t_shape[0] as u32;
        let raw_t = mlxcel_core::array_to_raw_bytes(&contig_t);
        Some((n_tok, raw_t))
    } else {
        None
    };

    if stages.is_empty() {
        return Ok((Vec::new(), 0, 0, Vec::new(), tok_bytes_opt));
    }

    let k = stages.len();
    let n_pools = stages[0].1.len();
    let mut names = Vec::with_capacity(k);
    let mut by_pool: Vec<Vec<UniquePtr<MlxArray>>> = (0..n_pools)
        .map(|_| Vec::with_capacity(k))
        .collect();
    for (name, pool_vecs) in stages {
        if pool_vecs.len() != n_pools {
            bail!("inconsistent pool count {} != {}", pool_vecs.len(), n_pools);
        }
        names.push(name);
        for (pi, pv) in pool_vecs.into_iter().enumerate() {
            by_pool[pi].push(pv);
        }
    }
    let mut all_vecs: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(n_pools * k);
    for pv_list in by_pool {
        all_vecs.extend(pv_list);
    }

    let stacked = mlxcel_core::stack_owned(&all_vecs, 0);
    let contig = mlxcel_core::contiguous(&stacked, false);
    mlxcel_core::eval(&contig);
    let shape = mlxcel_core::array_shape(&contig);
    if shape.len() != 2 || shape[0] as usize != n_pools * k {
        bail!("unexpected stacked layer_embed shape {shape:?} for {n_pools}x{k} stages");
    }
    let h = shape[1] as usize;
    let raw = mlxcel_core::array_to_raw_bytes(&contig);
    if raw.len() != n_pools * k * h * 4 {
        bail!(
            "unexpected raw byte len {} != {}",
            raw.len(),
            n_pools * k * h * 4
        );
    }
    Ok((names, n_pools, h, raw, tok_bytes_opt))
}

fn logaddexp_slice(logp_row: &[f32], ids: &[usize]) -> f32 {
    let mut valid = Vec::with_capacity(ids.len());
    for &id in ids {
        if id < logp_row.len() {
            let v = logp_row[id];
            if v.is_finite() {
                valid.push(v);
            }
        }
    }
    if valid.is_empty() {
        return -100.0;
    }
    let mx = valid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f64 = valid.iter().map(|&x| ((x - mx) as f64).exp()).sum();
    mx + (s.max(1e-30).ln() as f32)
}

fn collect_yes_no_token_ids(tokenizer: &MlxcelTokenizer) -> (Vec<usize>, Vec<usize>) {
    let mut yes_ids = Vec::new();
    let mut no_ids = Vec::new();
    for cand in [" Yes", "Yes", " yes", "yes"] {
        if let Ok(ids) = tokenizer.encode(cand, false)
            && !ids.is_empty()
        {
            let id = ids[0] as usize;
            if !yes_ids.contains(&id) {
                yes_ids.push(id);
            }
        }
    }
    for cand in [" No", "No", " no", "no"] {
        if let Ok(ids) = tokenizer.encode(cand, false)
            && !ids.is_empty()
        {
            let id = ids[0] as usize;
            if !no_ids.contains(&id) {
                no_ids.push(id);
            }
        }
    }
    (yes_ids, no_ids)
}

fn eval_rerank_pair_from_logits(
    out: &MlxArray,
    tokens: &[i32],
    want_span_nll: bool,
    want_yes_no: bool,
    span_start_for_nll: usize,
    yes_ids: &[usize],
    no_ids: &[usize],
) -> Result<(f32, f32)> {
    let l = tokens.len();
    let shape = mlxcel_core::array_shape(out);
    if shape.len() != 3 || (shape[1] as usize) < l {
        bail!("unexpected logits shape {shape:?} for compute_rerank_logits");
    }
    let vocab_i32 = shape[2];

    let span_nll = if want_span_nll && l >= 2 {
        let first_target = span_start_for_nll.clamp(1, l - 1);
        let pred_start = first_target - 1;
        let n_nll = l - first_target;
        let slice_nll = mlxcel_core::slice(
            out,
            &[0, pred_start as i32, 0],
            &[1, (l - 1) as i32, vocab_i32],
        );
        let f32_nll = mlxcel_core::astype(&slice_nll, dtype::FLOAT32);
        let logp_nll = mlxcel_core::log_softmax(&f32_nll, -1);
        let target_ids = mlxcel_core::from_slice_i32(
            &tokens[first_target..l],
            &[1, n_nll as i32, 1],
        );
        let picked = mlxcel_core::take_along_axis(&logp_nll, &target_ids, 2);
        let mean_lp = mlxcel_core::mean_axis(&picked, 1, false);
        let contig_lp = mlxcel_core::contiguous(&mean_lp, false);
        mlxcel_core::eval(&contig_lp);
        let raw = mlxcel_core::array_to_raw_bytes(&contig_lp);
        if raw.len() >= 4 {
            let lp = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            if lp.is_finite() { -lp } else { 0.0 }
        } else {
            0.0
        }
    } else {
        0.0
    };

    let yn_margin = if want_yes_no && (!yes_ids.is_empty() || !no_ids.is_empty()) {
        let last_slice = mlxcel_core::slice(
            out,
            &[0, (l - 1) as i32, 0],
            &[1, l as i32, vocab_i32],
        );
        let last_f32 = mlxcel_core::astype(&last_slice, dtype::FLOAT32);
        let last_logp = mlxcel_core::log_softmax(&last_f32, -1);
        let last_1d = mlxcel_core::reshape(&last_logp, &[vocab_i32]);
        let mut gather_ids: Vec<i32> = Vec::with_capacity(yes_ids.len() + no_ids.len());
        for &id in yes_ids {
            gather_ids.push(id as i32);
        }
        for &id in no_ids {
            gather_ids.push(id as i32);
        }
        let idx_arr = mlxcel_core::from_slice_i32(&gather_ids, &[gather_ids.len() as i32]);
        let picked_yn = mlxcel_core::take(&last_1d, &idx_arr, 0);
        let contig_yn = mlxcel_core::contiguous(&picked_yn, false);
        mlxcel_core::eval(&contig_yn);
        let raw = mlxcel_core::array_to_raw_bytes(&contig_yn);
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ny = yes_ids.len();
        let y_indices: Vec<usize> = (0..ny).collect();
        let n_indices: Vec<usize> = (ny..vals.len()).collect();
        logaddexp_slice(&vals, &y_indices) - logaddexp_slice(&vals, &n_indices)
    } else {
        0.0
    };

    Ok((span_nll, yn_margin))
}

fn forward_for_layer_embed(
    model: &LoadedModel,
    tokens: &[i32],
    compute_rerank_logits: bool,
    want_span_nll: bool,
    want_yes_no: bool,
    span_start_for_nll: usize,
    yes_ids: &[usize],
    no_ids: &[usize],
) -> Result<Option<(f32, f32)>> {
    let l = tokens.len();
    let input_ids = mlxcel_core::from_slice_i32(tokens, &[1, l as i32]);
    let active_schedule = super::active_layer_schedule(model.num_layers());
    let layer_state = match active_schedule.as_deref() {
        Some(sched) => model.make_layer_state_for_schedule(sched),
        None => model.make_layer_state(),
    };
    let out = if let Some(mut layers) = layer_state {
        let req = LayerStateForward {
            input_ids: &input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: None,
            row_last_pos: None,
            seq_ids: None,
        };
        let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
        model
            .forward_layer_state(&req, std::slice::from_mut(&mut slice))
            .map_err(|e| anyhow::anyhow!("layer_embed forward_layer_state failed: {e}"))?
    } else {
        let mut caches = match active_schedule.as_deref() {
            Some(sched) => (0..sched.len())
                .map(|_| mlxcel_core::layers::KVCache::new())
                .collect(),
            None => model.make_caches(),
        };
        model.forward(&input_ids, &mut caches, None)
    };

    if compute_rerank_logits {
        let pair = eval_rerank_pair_from_logits(
            &out,
            tokens,
            want_span_nll,
            want_yes_no,
            span_start_for_nll,
            yes_ids,
            no_ids,
        )?;
        return Ok(Some(pair));
    }

    if !should_skip_lm_head() {
        mlxcel_core::eval(&out);
    }
    Ok(None)
}

pub fn execute_layer_embeddings(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &LayerEmbedRequest,
) -> Result<LayerEmbedReport> {
    if req.prompts.is_empty() {
        bail!("'prompts' must contain at least one string");
    }
    if let Some(ref pfxs) = req.span_prefixes
        && pfxs.len() != req.prompts.len()
    {
        bail!(
            "span_prefixes len {} != prompts len {}",
            pfxs.len(),
            req.prompts.len()
        );
    }
    if req.compute_rerank_logits && (req.skip_lm_head || req.stop_after_visit.is_some()) {
        bail!("compute_rerank_logits=true requires skip_lm_head=false and stop_after_visit=None");
    }

    let multi_targets: Vec<usize> = req.target_visits.clone().unwrap_or_default();
    let eff_target = req
        .target_visit
        .or_else(|| multi_targets.last().copied())
        .or(req.stop_after_visit);
    let want_tok_seq = req
        .output_token_seq_bin_path
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if want_tok_seq && eff_target.is_none() {
        bail!("output_token_seq_bin_path requires target_visit or stop_after_visit");
    }
    let want_bin_stages = req
        .output_bin_path
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    // Capture hidden stages unless this is a pure `compute_rerank_logits` throughput/scoring call
    // with no `output_bin_path`.
    let capture_hidden_stages = want_bin_stages || !req.compute_rerank_logits;
    if capture_hidden_stages && !req.capture_all_layers && eff_target.is_none() && multi_targets.is_empty() {
        bail!("capture_all_layers=false requires target_visit, target_visits, or stop_after_visit");
    }

    let mode_str = req.rerank_logit_mode.as_deref().unwrap_or("both");
    let want_span_nll = req.compute_rerank_logits && (mode_str == "both" || mode_str == "span_nll_only");
    let want_yes_no = req.compute_rerank_logits && (mode_str == "both" || mode_str == "yes_no_only");
    let (yes_ids, no_ids) = if want_yes_no {
        collect_yes_no_token_ids(tokenizer)
    } else {
        (Vec::new(), Vec::new())
    };

    // Pre-tokenize outside the GPU timer, recording leading special/BOS offset and exact LCP `span_start`.
    let mut encoded: Vec<(Vec<i32>, usize, Option<usize>)> = Vec::with_capacity(req.prompts.len());
    for (idx, p) in req.prompts.iter().enumerate() {
        let toks = encode_prompt(tokenizer, p, req.no_think, None, req.raw_mode)?;
        let non_bos_start = if toks.len() > 1
            && tokenizer
                .decode(&[toks[0] as u32], true)
                .unwrap_or_default()
                .is_empty()
        {
            1
        } else {
            0
        };
        let span_start = if let Some(ref pfxs) = req.span_prefixes {
            let p_toks = encode_prompt(tokenizer, &pfxs[idx], req.no_think, None, req.raw_mode)?;
            let mut lcp = 0usize;
            let max_p = p_toks.len().min(toks.len().saturating_sub(1));
            while lcp < max_p && toks[lcp] == p_toks[lcp] {
                lcp += 1;
            }
            let sp = lcp
                .max((non_bos_start + 1).min(toks.len().saturating_sub(1)))
                .min(toks.len().saturating_sub(1).max(1));
            Some(sp)
        } else {
            None
        };
        encoded.push((toks, non_bos_start, span_start));
    }

    // 1-prompt warm-up so Metal shader compilation doesn't skew `prompts_per_sec`
    // (skip the extra warm-up pass on SSD-streamed `HyV4Flash` when running large batches).
    if !matches!(model, LoadedModel::HyV4(hy) if hy.as_flash().is_some()) {
        let (ref w_toks, w_beg, w_sp) = encoded[0];
        let _g = enter_prompt_capture(
            capture_hidden_stages,
            req.capture_all_layers,
            if multi_targets.is_empty() { eff_target } else { None },
            multi_targets.clone(),
            req.stop_after_visit,
            req.skip_lm_head,
            w_beg,
            w_sp,
            want_tok_seq,
        );
        let _ = forward_for_layer_embed(
            model,
            w_toks,
            req.compute_rerank_logits,
            want_span_nll,
            want_yes_no,
            w_sp.unwrap_or(w_beg.max(1)),
            &yes_ids,
            &no_ids,
        )?;
        let _ = finish_prompt_capture()?;
    }

    let mut bin_file = match req.output_bin_path.as_deref() {
        Some(path) if !path.trim().is_empty() => {
            let safe = super::validate_special_output_path(path)?;
            if let Some(parent) = safe.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            Some(std::io::BufWriter::new(std::fs::File::create(&safe)?))
        }
        _ => None,
    };
    let mut tok_file = match req.output_token_seq_bin_path.as_deref() {
        Some(path) if !path.trim().is_empty() => {
            let safe = super::validate_special_output_path(path)?;
            if let Some(parent) = safe.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            Some(std::io::BufWriter::new(std::fs::File::create(&safe)?))
        }
        _ => None,
    };

    let mut stage_names_out: Option<Vec<String>> = None;
    let mut num_pools_out: usize = if req.span_prefixes.is_some() { 4 } else { 2 };
    let mut hidden_size_out: usize = 0;
    let mut token_counts = Vec::with_capacity(encoded.len());
    let mut non_bos_starts = Vec::with_capacity(encoded.len());
    let mut span_starts_vec = if req.span_prefixes.is_some() {
        Some(Vec::with_capacity(encoded.len()))
    } else {
        None
    };
    let mut span_nlls_out = if req.compute_rerank_logits {
        Some(Vec::with_capacity(encoded.len()))
    } else {
        None
    };
    let mut yn_margins_out = if req.compute_rerank_logits {
        Some(Vec::with_capacity(encoded.len()))
    } else {
        None
    };

    let t0 = Instant::now();
    if let LoadedModel::HyV4(hy) = model
        && let Some(flash) = hy.as_flash()
    {
        for (toks, non_bos_start, span_start) in &encoded {
            token_counts.push(toks.len());
            non_bos_starts.push(*non_bos_start);
            if let (Some(sv), Some(sp)) = (span_starts_vec.as_mut(), *span_start) {
                sv.push(sp);
            }
        }
        let _active_guard = LayerEmbedGuard;
        flash
            .collect_multi_prompt_layer_embed(
                &encoded,
                req.stop_after_visit,
                req.skip_lm_head,
                req.compute_rerank_logits,
                |_idx, nb, sp, h0| {
                    let g = enter_prompt_capture(
                        capture_hidden_stages,
                        req.capture_all_layers,
                        if multi_targets.is_empty() { eff_target } else { None },
                        multi_targets.clone(),
                        req.stop_after_visit,
                        req.skip_lm_head,
                        nb,
                        sp,
                        want_tok_seq,
                    );
                    std::mem::forget(g);
                    record_embed_input(h0);
                },
                |_idx| {
                    let (names, n_pools, h, raw_bytes, tok_seq_opt) =
                        finish_prompt_capture().map_err(|e| e.to_string())?;
                    if capture_hidden_stages {
                        if names.is_empty() {
                            return Err("layer_embed captured 0 stages".to_string());
                        }
                        if let Some(ref prev_names) = stage_names_out {
                            if prev_names.len() != names.len()
                                || hidden_size_out != h
                                || num_pools_out != n_pools
                            {
                                return Err(format!(
                                    "inconsistent captured stage geometry {}x{}x{} vs {}x{}x{}",
                                    num_pools_out,
                                    prev_names.len(),
                                    hidden_size_out,
                                    n_pools,
                                    names.len(),
                                    h
                                ));
                            }
                        } else {
                            stage_names_out = Some(names);
                            num_pools_out = n_pools;
                            hidden_size_out = h;
                        }
                        if let Some(ref mut f) = bin_file {
                            f.write_all(&raw_bytes).map_err(|e| e.to_string())?;
                        }
                    }
                    if let Some(ref mut tf) = tok_file {
                        let (n_tok, raw_t) = tok_seq_opt
                            .ok_or_else(|| "token_seq_arr missing at target_visit".to_string())?;
                        tf.write_all(&n_tok.to_le_bytes())
                            .map_err(|e| e.to_string())?;
                        tf.write_all(&raw_t).map_err(|e| e.to_string())?;
                    }
                    Ok(())
                },
                |_idx, toks, nb, sp, logits| {
                    let (snll, ynm) = eval_rerank_pair_from_logits(
                        logits,
                        toks,
                        want_span_nll,
                        want_yes_no,
                        sp.unwrap_or(nb.max(1)),
                        &yes_ids,
                        &no_ids,
                    )
                    .map_err(|e| e.to_string())?;
                    if let Some(ref mut v) = span_nlls_out {
                        v.push(snll);
                    }
                    if let Some(ref mut v) = yn_margins_out {
                        v.push(ynm);
                    }
                    Ok(())
                },
            )
            .map_err(|e| anyhow::anyhow!(e))?;
    } else {
        for (toks, non_bos_start, span_start) in &encoded {
            token_counts.push(toks.len());
            non_bos_starts.push(*non_bos_start);
            if let (Some(sv), Some(sp)) = (span_starts_vec.as_mut(), *span_start) {
                sv.push(sp);
            }
            let _g = enter_prompt_capture(
                capture_hidden_stages,
                req.capture_all_layers,
                if multi_targets.is_empty() { eff_target } else { None },
                multi_targets.clone(),
                req.stop_after_visit,
                req.skip_lm_head,
                *non_bos_start,
                *span_start,
                want_tok_seq,
            );
            let logit_pair = forward_for_layer_embed(
                model,
                toks,
                req.compute_rerank_logits,
                want_span_nll,
                want_yes_no,
                span_start.unwrap_or((*non_bos_start).max(1)),
                &yes_ids,
                &no_ids,
            )?;
            if let Some((snll, ynm)) = logit_pair {
                if let Some(ref mut v) = span_nlls_out {
                    v.push(snll);
                }
                if let Some(ref mut v) = yn_margins_out {
                    v.push(ynm);
                }
            }
            let (names, n_pools, h, raw_bytes, tok_seq_opt) = finish_prompt_capture()?;
            if capture_hidden_stages {
                if names.is_empty() {
                    bail!("layer_embed captured 0 stages");
                }
                if let Some(ref prev_names) = stage_names_out {
                    if prev_names.len() != names.len()
                        || hidden_size_out != h
                        || num_pools_out != n_pools
                    {
                        bail!(
                            "inconsistent captured stage geometry {}x{}x{} vs {}x{}x{}",
                            num_pools_out,
                            prev_names.len(),
                            hidden_size_out,
                            n_pools,
                            names.len(),
                            h
                        );
                    }
                } else {
                    stage_names_out = Some(names);
                    num_pools_out = n_pools;
                    hidden_size_out = h;
                }
                if let Some(ref mut f) = bin_file {
                    f.write_all(&raw_bytes)?;
                }
            }
            if let Some(ref mut tf) = tok_file {
                let (n_tok, raw_t) = tok_seq_opt
                    .ok_or_else(|| anyhow::anyhow!("token_seq_arr missing at target_visit"))?;
                tf.write_all(&n_tok.to_le_bytes())?;
                tf.write_all(&raw_t)?;
            }
        }
    }
    let elapsed_sec = t0.elapsed().as_secs_f64();
    if let Some(mut f) = bin_file {
        f.flush()?;
    }
    if let Some(mut tf) = tok_file {
        tf.flush()?;
    }

    let stage_names = stage_names_out.unwrap_or_default();
    let num_stages = stage_names.len();
    let num_prompts = req.prompts.len();
    Ok(LayerEmbedReport {
        model_fingerprint: current_model_fingerprint(),
        num_prompts,
        hidden_size: hidden_size_out,
        num_stages,
        stage_names,
        token_counts,
        non_bos_starts,
        span_starts: span_starts_vec,
        stop_after_visit: req.stop_after_visit,
        skip_lm_head: req.skip_lm_head,
        elapsed_ms: elapsed_sec * 1000.0,
        prompts_per_sec: (num_prompts as f64) / elapsed_sec.max(1e-9),
        output_bin_path: req.output_bin_path.clone(),
        output_token_seq_bin_path: req.output_token_seq_bin_path.clone(),
        shape: [num_prompts, num_pools_out, num_stages, hidden_size_out],
        candidate_span_nlls: span_nlls_out,
        yes_no_logit_margins: yn_margins_out,
    })
}

/// In-memory all-visit layer embedding snapshot `[num_prompts][num_pools][num_stages][hidden_size]`
/// (`pool 0 = last_token`, `pool 1 = mean_non_bos`) with zero disk I/O.
#[derive(Debug, Clone)]
pub struct InMemoryAllLayerPools {
    pub stage_names: Vec<String>,
    pub hidden_size: usize,
    /// `[prompt_idx][pool_idx (0=last, 1=mean_non_bos)][stage_idx]` -> `Vec<f32>` of len `hidden_size`.
    pub vectors: Vec<[Vec<Vec<f32>>; 2]>,
    pub elapsed_ms: f64,
}

pub fn capture_all_layers_in_memory(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompts: &[String],
    raw_mode: bool,
) -> Result<InMemoryAllLayerPools> {
    if prompts.is_empty() {
        bail!("prompts must not be empty");
    }
    let t0 = Instant::now();
    let mut stage_names_out: Option<Vec<String>> = None;
    let mut hidden_size_out = 0usize;
    let mut vectors = Vec::with_capacity(prompts.len());
    let empty_ids: [usize; 0] = [];

    for p in prompts {
        let toks = encode_prompt(tokenizer, p, true, None, raw_mode)?;
        let non_bos_start = if toks.len() > 1
            && tokenizer
                .decode(&[toks[0] as u32], true)
                .map(|s| s.is_empty())
                .unwrap_or(false)
        {
            1usize
        } else {
            0usize
        };
        let _g = enter_prompt_capture(true, true, None, Vec::new(), None, true, non_bos_start, None, false);
        let _ = forward_for_layer_embed(model, &toks, false, false, false, 1, &empty_ids, &empty_ids)?;
        let (names, n_pools, h, raw_bytes, _) = finish_prompt_capture()?;
        if names.is_empty() || n_pools < 2 || h == 0 {
            bail!("capture_all_layers_in_memory captured insufficient stages ({}, pools={}, h={})", names.len(), n_pools, h);
        }
        let k = names.len();
        if stage_names_out.is_none() {
            stage_names_out = Some(names);
            hidden_size_out = h;
        }
        let floats: Vec<f32> = raw_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut pool0 = Vec::with_capacity(k);
        let mut pool1 = Vec::with_capacity(k);
        for s_idx in 0..k {
            let off0 = s_idx * h;
            pool0.push(floats[off0..off0 + h].to_vec());
            let off1 = (k + s_idx) * h;
            pool1.push(floats[off1..off1 + h].to_vec());
        }
        vectors.push([pool0, pool1]);
    }

    Ok(InMemoryAllLayerPools {
        stage_names: stage_names_out.unwrap_or_default(),
        hidden_size: hidden_size_out,
        vectors,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_fast_path_returns_false() {
        assert!(!is_active());
        assert!(!should_skip_lm_head());
    }

    #[test]
    fn logaddexp_combines_probabilities_cleanly() {
        let row = [-1.0f32, -1.0f32, -3.0f32];
        let v = logaddexp_slice(&row, &[0, 1]);
        assert!((v - (-1.0f32 + 2.0f32.ln())).abs() < 1e-5);
    }

    #[test]
    fn multi_tap_request_deserializes_cleanly() {
        let js = r#"{"prompts":["hello"],"capture_all_layers":false,"target_visits":[7,15],"stop_after_visit":15}"#;
        let req: LayerEmbedRequest = serde_json::from_str(js).unwrap();
        assert_eq!(req.target_visits, Some(vec![7, 15]));
        assert_eq!(req.stop_after_visit, Some(15));
        assert!(req.skip_lm_head);
    }
}
