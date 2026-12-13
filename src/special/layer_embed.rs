// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Full-Depth Post-Layer Residual Embedding Extractor & Physical Early-Exit Engine
//! (`POST /v1/special/layer_embeddings`).
//!
//! Captures true post-layer cumulative residual vectors (`embed`, `layer_0 .. layer_{T-1}`,
//! `final_norm`) for both `last_token` (`h[:, -1, :]`) and `mean_non_bos` (`mean(h[:, s.., :])`)
//! in a single GPU-fused evaluation per prompt, and supports physical early-exit truncation
//! (`stop_after_visit = Some(l_star)`, `skip_lm_head = true`) that halts decoder execution
//! immediately after visit `l_star` without executing layers `l_star + 1 .. T - 1` or `lm_head`.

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
    /// Tokenize raw sentence text (`add_special_tokens = true`, no chat assistant wrapper)
    /// so causal LLMs receive the exact same bare sentence input as dedicated embedding models.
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
    /// Physical early-exit: break out of the decoder layer loop immediately after
    /// `visit_idx == stop_after_visit`, skipping all deeper layers.
    #[serde(default)]
    pub stop_after_visit: Option<usize>,
    /// Skip the final `lm_head` vocabulary projection (`[H -> V]`) when extracting embeddings.
    #[serde(default = "default_true")]
    pub skip_lm_head: bool,
    /// Optional binary output path writing little-endian `f32` array of shape
    /// `[num_prompts, 2, num_stages, hidden_size]` (`pool 0 = last_token`, `pool 1 = mean_non_bos`).
    #[serde(default)]
    pub output_bin_path: Option<String>,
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
    pub stop_after_visit: Option<usize>,
    pub skip_lm_head: bool,
    pub elapsed_ms: f64,
    pub prompts_per_sec: f64,
    pub output_bin_path: Option<String>,
    pub shape: [usize; 4],
}

struct ActiveCaptureState {
    capture_all_layers: bool,
    target_visit: Option<usize>,
    stop_after_visit: Option<usize>,
    skip_lm_head: bool,
    non_bos_start: usize,
    stages: Vec<(String, UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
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

fn enter_prompt_capture(
    capture_all_layers: bool,
    target_visit: Option<usize>,
    stop_after_visit: Option<usize>,
    skip_lm_head: bool,
    non_bos_start: usize,
) -> LayerEmbedGuard {
    CAPTURE_STATE.with(|s| {
        *s.borrow_mut() = Some(ActiveCaptureState {
            capture_all_layers,
            target_visit,
            stop_after_visit,
            skip_lm_head,
            non_bos_start,
            stages: Vec::with_capacity(72),
        });
    });
    LAYER_EMBED_ACTIVE.store(true, Ordering::Release);
    LayerEmbedGuard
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

fn slice_last_and_mean_f32(
    h: &MlxArray,
    non_bos_start: usize,
) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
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
        let span_slice = mlxcel_core::slice(h, &[0, beg, 0], &[1, t_len, dim]);
        let span_f32 = mlxcel_core::astype(&span_slice, dtype::FLOAT32);
        let mean_arr = mlxcel_core::mean_axis(&span_f32, 1, false);
        let mean_1d = mlxcel_core::reshape(&mean_arr, &[dim]);
        Some((last_1d, mean_1d))
    } else if shape.len() == 2 {
        let t_len = shape[0];
        let dim = shape[1];
        if t_len <= 0 || dim <= 0 {
            return None;
        }
        let last_slice = mlxcel_core::slice(h, &[t_len - 1, 0], &[t_len, dim]);
        let last_1d = mlxcel_core::astype(&mlxcel_core::reshape(&last_slice, &[dim]), dtype::FLOAT32);

        let beg = (non_bos_start as i32).clamp(0, t_len - 1);
        let span_slice = mlxcel_core::slice(h, &[beg, 0], &[t_len, dim]);
        let span_f32 = mlxcel_core::astype(&span_slice, dtype::FLOAT32);
        let mean_arr = mlxcel_core::mean_axis(&span_f32, 0, false);
        let mean_1d = mlxcel_core::reshape(&mean_arr, &[dim]);
        Some((last_1d, mean_1d))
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
            && st.capture_all_layers
            && st.stages.is_empty()
            && let Some((last_v, mean_v)) = slice_last_and_mean_f32(h, st.non_bos_start)
        {
            st.stages.push(("embed".to_string(), last_v, mean_v));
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
            let want = st.capture_all_layers || st.target_visit == Some(visit_idx);
            if want && let Some((last_v, mean_v)) = slice_last_and_mean_f32(h, st.non_bos_start) {
                st.stages
                    .push((format!("layer_{visit_idx}"), last_v, mean_v));
            }
            st.stop_after_visit.is_some_and(|stop| visit_idx >= stop)
        } else {
            false
        }
    })
}

/// Record post-final-RMSNorm sequence hidden state `h_norm` (`[1, T, H]`) prior to `lm_head`.
#[inline]
pub fn record_final_norm(h_norm: &MlxArray) {
    if !is_active() {
        return;
    }
    CAPTURE_STATE.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut()
            && st.capture_all_layers
            && st.stop_after_visit.is_none()
            && let Some((last_v, mean_v)) = slice_last_and_mean_f32(h_norm, st.non_bos_start)
        {
            st.stages.push(("final_norm".to_string(), last_v, mean_v));
        }
    });
}

/// Materialize all captured stages for the current prompt in a single `mlxcel_core::eval`.
/// Returns `(stage_names, hidden_size, raw_le_f32_bytes_for_[2, num_stages, hidden_size])`.
fn finish_prompt_capture() -> Result<(Vec<String>, usize, Vec<u8>)> {
    let stages = CAPTURE_STATE.with(|s| {
        s.borrow_mut()
            .as_mut()
            .map(|st| std::mem::take(&mut st.stages))
            .unwrap_or_default()
    });
    if stages.is_empty() {
        bail!("layer_embed captured 0 stages (model decoder may not have hit layer_embed hooks)");
    }
    let k = stages.len();
    let mut names = Vec::with_capacity(k);
    let mut all_vecs: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(2 * k);
    let mut mean_vecs: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(k);
    for (name, last_v, mean_v) in stages {
        names.push(name);
        all_vecs.push(last_v);
        mean_vecs.push(mean_v);
    }
    all_vecs.extend(mean_vecs);

    let stacked = mlxcel_core::stack_owned(&all_vecs, 0);
    let contig = mlxcel_core::contiguous(&stacked, false);
    mlxcel_core::eval(&contig);
    let shape = mlxcel_core::array_shape(&contig);
    if shape.len() != 2 || shape[0] as usize != 2 * k {
        bail!("unexpected stacked layer_embed shape {shape:?} for {k} stages");
    }
    let h = shape[1] as usize;
    let raw = mlxcel_core::array_to_raw_bytes(&contig);
    if raw.len() != 2 * k * h * 4 {
        bail!(
            "unexpected raw byte len {} != {}",
            raw.len(),
            2 * k * h * 4
        );
    }
    Ok((names, h, raw))
}

fn forward_for_layer_embed(model: &LoadedModel, tokens: &[i32]) -> Result<()> {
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
    if !should_skip_lm_head() {
        mlxcel_core::eval(&out);
    }
    Ok(())
}

pub fn execute_layer_embeddings(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &LayerEmbedRequest,
) -> Result<LayerEmbedReport> {
    if req.prompts.is_empty() {
        bail!("'prompts' must contain at least one string");
    }
    let eff_target = req.target_visit.or(req.stop_after_visit);
    if !req.capture_all_layers && eff_target.is_none() {
        bail!("capture_all_layers=false requires target_visit or stop_after_visit");
    }

    // Pre-tokenize outside the GPU timer, recording leading special/BOS offset.
    let mut encoded: Vec<(Vec<i32>, usize)> = Vec::with_capacity(req.prompts.len());
    for p in &req.prompts {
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
        encoded.push((toks, non_bos_start));
    }

    // 1-prompt warm-up so Metal shader compilation doesn't skew `prompts_per_sec`.
    {
        let (ref w_toks, w_beg) = encoded[0];
        let _g = enter_prompt_capture(
            req.capture_all_layers,
            eff_target,
            req.stop_after_visit,
            req.skip_lm_head,
            w_beg,
        );
        forward_for_layer_embed(model, w_toks)?;
        let _ = finish_prompt_capture()?;
    }

    let mut bin_file = match req.output_bin_path.as_deref() {
        Some(path) if !path.trim().is_empty() => {
            if let Some(parent) = std::path::Path::new(path).parent() {
                std::fs::create_dir_all(parent)?;
            }
            Some(std::io::BufWriter::new(std::fs::File::create(path)?))
        }
        _ => None,
    };

    let mut stage_names_out: Option<Vec<String>> = None;
    let mut hidden_size_out: usize = 0;
    let mut token_counts = Vec::with_capacity(encoded.len());
    let mut non_bos_starts = Vec::with_capacity(encoded.len());

    let t0 = Instant::now();
    for (toks, non_bos_start) in &encoded {
        token_counts.push(toks.len());
        non_bos_starts.push(*non_bos_start);
        let _g = enter_prompt_capture(
            req.capture_all_layers,
            eff_target,
            req.stop_after_visit,
            req.skip_lm_head,
            *non_bos_start,
        );
        forward_for_layer_embed(model, toks)?;
        let (names, h, raw_bytes) = finish_prompt_capture()?;
        if let Some(ref prev_names) = stage_names_out {
            if prev_names.len() != names.len() || hidden_size_out != h {
                bail!(
                    "inconsistent captured stage geometry {:?}x{} vs {:?}x{}",
                    prev_names.len(),
                    hidden_size_out,
                    names.len(),
                    h
                );
            }
        } else {
            stage_names_out = Some(names);
            hidden_size_out = h;
        }
        if let Some(ref mut f) = bin_file {
            f.write_all(&raw_bytes)?;
        }
    }
    let elapsed_sec = t0.elapsed().as_secs_f64();
    if let Some(mut f) = bin_file {
        f.flush()?;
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
        stop_after_visit: req.stop_after_visit,
        skip_lm_head: req.skip_lm_head,
        elapsed_ms: elapsed_sec * 1000.0,
        prompts_per_sec: (num_prompts as f64) / elapsed_sec.max(1e-9),
        output_bin_path: req.output_bin_path.clone(),
        shape: [num_prompts, 2, num_stages, hidden_size_out],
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
}
