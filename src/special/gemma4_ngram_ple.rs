// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Post-hoc Multi-Token N-Gram Per-Layer Embedding (PLE) Grafting & Fast Cached-Trunk
//! VJP Trainer for Gemma-4 (`Gemma-4-E2B`, `Gemma-4-E4B`, and multimodal variants).
//!
//! Architecture overview:
//! - Every Gemma-4 E-series layer `ℓ ∈ [0, L)` already contains a pretrained 256-dim
//!   contextual PLE injection port:
//!   `h_{ℓ+1} = after_ffn + PostNorm_ℓ(Proj_ℓ(GELU(Gate_ℓ(after_ffn)) ⊙ p_{ℓ,i}))`,
//!   where `p_{ℓ,i} = (ProjNorm(ModelProj(h_0))_ℓ + √256 · E_PLE[t_i]_ℓ) / √2`.
//! - By default `Gemma-4` only feeds a 1-gram token lookup `E_PLE[t_i]`.
//! - This module grafts a sparse, zero-initialized multi-token N-gram delta table
//!   `ΔE_ngram(t_{≤i}) ∈ R^{L × 256}` directly onto `raw_ple` before `/ √2` mixing:
//!   1. **Zero new projection weights** (reuses Gemma-4's trillion-token pretrained
//!      per-layer GELU gates, projections, and RMSNorms).
//!   2. **Bit-exact locality (`KL = 0.000000`)**: untouched N-gram hashes contribute
//!      exact `0.0` (skipped in O(1) CPU hash checks with 0 GPU ops on non-hitting steps).
//!   3. **Paraphrase & particle resilience (`MultiSkip3`)**: combines contiguous `2-gram`,
//!      contiguous `3-gram`, and particle-bridging `skip-1 2-gram` `(t_{i-2}, t_i)` heads
//!      in a unified `SPLE v1` `.ple` overlay table.
//!   4. **Fastest-Way Training (`BatchedCachedTrunkVjp`)**: caches the frozen lower trunk
//!      (`embed_tokens` + `per_layer_model_projection` + layers `0..split_layer`) once on
//!      Metal without autograd, then runs right-padded batched VJP (`[B, T_max]`) only across
//!      `split_layer..L` (including Gemma-4's global KV-sharing anchor layers) and evaluates
//!      `final_norm` + `262k`-vocab `lm_head` exclusively on compact supervised answer tokens.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::gemma4::{Gemma4CachedTrunk, Gemma4TextModel, Gemma4Wrapper};
use crate::tokenizer::MlxcelTokenizer;

use super::ple_overlay;
use super::ple_trainer::{self, AutogradGuard, TrainOverrideGuard};

/// Maximum trailing token window needed per sequence during `L = 1` decode (`3` tokens
/// suffice for `2-gram`, `3-gram`, and `skip-1 (t_{i-2}, t_i)`).
pub const MAX_NGRAM_WINDOW: usize = 4;

/// Multi-token N-gram hashing topology grafted onto Gemma-4's PLE channel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gemma4NgramMode {
    /// 3 heads per token: contiguous `2-gram` `(t_{i-1}, t_i)`, contiguous `3-gram`
    /// `(t_{i-2}, t_{i-1}, t_i)`, and particle-skipping `skip-1 2-gram` `(t_{i-2}, t_i)`.
    #[default]
    MultiSkip3,
    /// 2 heads per token: contiguous `2-gram` + contiguous `3-gram`.
    Contiguous23,
    /// 1 head per token: surface `1-gram` `(t_i)` (ablation baseline).
    Unigram1,
}

impl Gemma4NgramMode {
    #[inline]
    pub const fn num_heads(self) -> usize {
        match self {
            Self::MultiSkip3 => 3,
            Self::Contiguous23 => 2,
            Self::Unigram1 => 1,
        }
    }
}

#[derive(Clone)]
enum ActiveTokenContext {
    /// Chunked or full prefill piece from `BatchScheduler`: full prompt slice + piece start offset.
    PrefillPiece {
        full_tokens: Vec<i32>,
        piece_start: usize,
        piece_len: usize,
    },
    /// Batched `L = 1` decode from `BatchScheduler`: trailing tokens (ending with current token) per batch row.
    DecodeBatch {
        row_tails: Vec<Vec<i32>>,
    },
    /// Explicit `[B, S]` token matrix supplied directly by the batched VJP trainer.
    ExplicitMatrix {
        rows: Vec<Vec<i32>>,
    },
}

thread_local! {
    static ACTIVE_TOKEN_CTX: RefCell<Option<ActiveTokenContext>> = const { RefCell::new(None) };
    static ACTIVE_NGRAM_MODE: RefCell<Gemma4NgramMode> = const { RefCell::new(Gemma4NgramMode::MultiSkip3) };
    /// Fallback rolling tail for single-sequence direct `LanguageModel::forward` / CLI decode loops
    /// where `BatchScheduler` guards are not active.
    static DIRECT_ROLLING_TAIL: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

pub struct TokenContextGuard {
    active: bool,
}

impl Drop for TokenContextGuard {
    fn drop(&mut self) {
        if self.active {
            ACTIVE_TOKEN_CTX.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }
}

pub struct NgramModeGuard {
    prev: Gemma4NgramMode,
}

impl Drop for NgramModeGuard {
    fn drop(&mut self) {
        ACTIVE_NGRAM_MODE.with(|slot| {
            *slot.borrow_mut() = self.prev;
        });
    }
}

pub fn set_thread_ngram_mode(mode: Gemma4NgramMode) -> NgramModeGuard {
    let prev = ACTIVE_NGRAM_MODE.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), mode));
    NgramModeGuard { prev }
}

#[inline]
pub fn current_ngram_mode() -> Gemma4NgramMode {
    ACTIVE_NGRAM_MODE.with(|slot| *slot.borrow())
}

/// Reset the standalone single-sequence rolling token tail (call between independent prompts
/// in direct non-scheduler benchmark harnesses).
pub fn reset_direct_rolling_tail() {
    DIRECT_ROLLING_TAIL.with(|slot| slot.borrow_mut().clear());
}

/// Fast lock-free check used by `BatchScheduler` to decide whether to pass trailing token tails
/// during `L = 1` batched decode.
#[inline]
pub fn active_profile_needs_decode_tail() -> Option<usize> {
    let prof = super::current_profile()?;
    if prof.ple_overlay.is_some() {
        Some(MAX_NGRAM_WINDOW)
    } else {
        None
    }
}

/// Scope guard entered by `BatchScheduler::run_prefill_piece` so chunked prefills have exact left context.
pub fn enter_prefill_piece(
    prompt_tokens: &[i32],
    piece_start: usize,
    piece_len: usize,
) -> TokenContextGuard {
    let has_overlay = super::current_profile().is_some_and(|p| p.ple_overlay.is_some())
        || ple_trainer::is_training_override_active();
    if !has_overlay || prompt_tokens.is_empty() || piece_len == 0 {
        return TokenContextGuard { active: false };
    }
    let end = (piece_start + piece_len).min(prompt_tokens.len());
    let ctx_start = piece_start.saturating_sub(MAX_NGRAM_WINDOW);
    ACTIVE_TOKEN_CTX.with(|slot| {
        *slot.borrow_mut() = Some(ActiveTokenContext::PrefillPiece {
            full_tokens: prompt_tokens[ctx_start..end].to_vec(),
            piece_start: piece_start - ctx_start,
            piece_len: end.saturating_sub(piece_start),
        });
    });
    TokenContextGuard { active: true }
}

/// Scope guard entered by `BatchScheduler::execute_batched_decode` for `[B, 1]` decode steps.
pub fn enter_decode_batch(row_tails: &[Vec<i32>]) -> TokenContextGuard {
    let has_overlay = super::current_profile().is_some_and(|p| p.ple_overlay.is_some())
        || ple_trainer::is_training_override_active();
    if !has_overlay || row_tails.is_empty() {
        return TokenContextGuard { active: false };
    }
    ACTIVE_TOKEN_CTX.with(|slot| {
        *slot.borrow_mut() = Some(ActiveTokenContext::DecodeBatch {
            row_tails: row_tails.to_vec(),
        });
    });
    TokenContextGuard { active: true }
}

/// Scope guard entered by the batched trainer when supplying a pre-tokenized `[B, S]` batch.
pub fn enter_explicit_token_batch(rows: Vec<Vec<i32>>) -> TokenContextGuard {
    ACTIVE_TOKEN_CTX.with(|slot| {
        *slot.borrow_mut() = Some(ActiveTokenContext::ExplicitMatrix { rows });
    });
    TokenContextGuard { active: true }
}

/// 64-bit SplitMix64 hash mixer mapped into a 28-bit bucket `[0, 2^28)` combined with a
/// 4-bit head domain prefix `(domain << 28)`, producing disjoint 32-bit `SPLE v1` row IDs per head.
#[inline]
fn splitmix_bucket28(mut x: u64, domain: u32) -> i64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let bucket = (x as u32) & 0x0FFF_FFFF;
    i64::from((domain << 28) | bucket)
}

#[inline]
fn pack_pair(a: i32, b: i32) -> u64 {
    ((a as u32 as u64) << 32) | (b as u32 as u64)
}

#[inline]
fn pack_triple(a: i32, b: i32, c: i32) -> u64 {
    let ab = pack_pair(a, b).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    ab ^ ((c as u32 as u64).wrapping_mul(0xA076_1D64_78BD_642F))
}

/// Hash a single token position `i` given `(prev2, prev1, curr)` into `mode.num_heads()` row IDs.
#[inline]
pub fn hash_position_heads(
    prev2: i32,
    prev1: i32,
    curr: i32,
    mode: Gemma4NgramMode,
    out: &mut Vec<i64>,
) {
    match mode {
        Gemma4NgramMode::MultiSkip3 => {
            out.push(splitmix_bucket28(pack_pair(prev1, curr), 1));
            out.push(splitmix_bucket28(pack_triple(prev2, prev1, curr), 2));
            out.push(splitmix_bucket28(pack_pair(prev2, curr), 3));
        }
        Gemma4NgramMode::Contiguous23 => {
            out.push(splitmix_bucket28(pack_pair(prev1, curr), 1));
            out.push(splitmix_bucket28(pack_triple(prev2, prev1, curr), 2));
        }
        Gemma4NgramMode::Unigram1 => {
            out.push(splitmix_bucket28(curr as u32 as u64, 4));
        }
    }
}

/// Hash an entire token sequence `tokens` (`[T]`) into `(flat_ids, num_heads)` of length `T * num_heads`.
pub fn hash_sequence_token_ids(tokens: &[i32], mode: Gemma4NgramMode) -> (Vec<i64>, usize) {
    let heads = mode.num_heads();
    let mut ids = Vec::with_capacity(tokens.len() * heads);
    for i in 0..tokens.len() {
        let curr = tokens[i];
        let prev1 = if i >= 1 { tokens[i - 1] } else { -1 };
        let prev2 = if i >= 2 { tokens[i - 2] } else { -2 };
        hash_position_heads(prev2, prev1, curr, mode, &mut ids);
    }
    (ids, heads)
}

fn extract_input_ids_matrix(input_ids: &MlxArray, b: usize, s: usize) -> Vec<Vec<i32>> {
    let i32_arr = if mlxcel_core::array_dtype(input_ids) == dtype::INT32 {
        mlxcel_core::copy(input_ids)
    } else {
        mlxcel_core::astype(input_ids, dtype::INT32)
    };
    mlxcel_core::eval(&i32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&i32_arr);
    let mut flat = Vec::with_capacity(b * s);
    for chunk in raw.chunks_exact(4) {
        flat.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let mut rows = Vec::with_capacity(b);
    for r in 0..b {
        let start = r * s;
        let end = (start + s).min(flat.len());
        if start < end {
            rows.push(flat[start..end].to_vec());
        } else {
            rows.push(vec![0; s]);
        }
    }
    rows
}

/// Build the flat `[B * S * K]` N-gram row ID list for the current forward pass.
fn build_pass_ngram_ids(
    input_ids: &MlxArray,
    b: usize,
    s: usize,
    mode: Gemma4NgramMode,
) -> Vec<i64> {
    let heads = mode.num_heads();
    let mut out = Vec::with_capacity(b * s * heads);

    let explicit = ACTIVE_TOKEN_CTX.with(|slot| slot.borrow().clone());
    match explicit {
        Some(ActiveTokenContext::ExplicitMatrix { rows }) if rows.len() == b => {
            for row in &rows {
                for pos in 0..s {
                    let curr = row.get(pos).copied().unwrap_or(0);
                    let prev1 = if pos >= 1 {
                        row.get(pos - 1).copied().unwrap_or(-1)
                    } else {
                        -1
                    };
                    let prev2 = if pos >= 2 {
                        row.get(pos - 2).copied().unwrap_or(-2)
                    } else {
                        -2
                    };
                    hash_position_heads(prev2, prev1, curr, mode, &mut out);
                }
            }
            return out;
        }
        Some(ActiveTokenContext::PrefillPiece {
            full_tokens,
            piece_start,
            piece_len,
        }) if b == 1 && piece_len == s => {
            for j in 0..s {
                let idx = piece_start + j;
                let curr = full_tokens.get(idx).copied().unwrap_or(0);
                let prev1 = if idx >= 1 {
                    full_tokens.get(idx - 1).copied().unwrap_or(-1)
                } else {
                    -1
                };
                let prev2 = if idx >= 2 {
                    full_tokens.get(idx - 2).copied().unwrap_or(-2)
                } else {
                    -2
                };
                hash_position_heads(prev2, prev1, curr, mode, &mut out);
            }
            return out;
        }
        Some(ActiveTokenContext::DecodeBatch { row_tails }) if s == 1 && row_tails.len() == b => {
            let cur_rows = extract_input_ids_matrix(input_ids, b, 1);
            for r in 0..b {
                let curr = cur_rows[r][0];
                let tail = &row_tails[r];
                // Note: `BatchScheduler::execute_batched_decode` pushes the newly sampled token
                // to `generated_tokens` BEFORE `execute_batched_decode`, so `tail.last()` is `curr`.
                let (prev2, prev1) = if tail.last() == Some(&curr) {
                    let n = tail.len();
                    let p1 = if n >= 2 { tail[n - 2] } else { -1 };
                    let p2 = if n >= 3 { tail[n - 3] } else { -2 };
                    (p2, p1)
                } else {
                    let n = tail.len();
                    let p1 = if n >= 1 { tail[n - 1] } else { -1 };
                    let p2 = if n >= 2 { tail[n - 2] } else { -2 };
                    (p2, p1)
                };
                hash_position_heads(prev2, prev1, curr, mode, &mut out);
            }
            return out;
        }
        _ => {}
    }

    // Fallback path: direct `input_ids` evaluation (training VJP `[B, S]` or standalone `[1, S]` / `[1, 1]` decode).
    let rows = extract_input_ids_matrix(input_ids, b, s);
    if b == 1 && !ple_trainer::is_autograd_active() {
        DIRECT_ROLLING_TAIL.with(|slot| {
            let mut tail = slot.borrow_mut();
            if s > 1 {
                tail.clear();
                for pos in 0..s {
                    let curr = rows[0][pos];
                    let prev1 = if pos >= 1 { rows[0][pos - 1] } else { -1 };
                    let prev2 = if pos >= 2 { rows[0][pos - 2] } else { -2 };
                    hash_position_heads(prev2, prev1, curr, mode, &mut out);
                }
                let keep_start = s.saturating_sub(MAX_NGRAM_WINDOW);
                tail.extend_from_slice(&rows[0][keep_start..s]);
            } else {
                let curr = rows[0][0];
                let n = tail.len();
                let prev1 = if n >= 1 { tail[n - 1] } else { -1 };
                let prev2 = if n >= 2 { tail[n - 2] } else { -2 };
                hash_position_heads(prev2, prev1, curr, mode, &mut out);
                if tail.len() >= MAX_NGRAM_WINDOW {
                    tail.remove(0);
                }
                tail.push(curr);
            }
        });
        return out;
    }

    for row in &rows {
        for pos in 0..s {
            let curr = row[pos];
            let prev1 = if pos >= 1 { row[pos - 1] } else { -1 };
            let prev2 = if pos >= 2 { row[pos - 2] } else { -2 };
            hash_position_heads(prev2, prev1, curr, mode, &mut out);
        }
    }
    out
}

/// Hook invoked at the end of `Gemma4TextModel::get_per_layer_inputs` (`raw_ple: [B, S, L, P]`).
///
/// - Zero overhead when no PLE overlay and no training override is active (1 boolean check).
/// - Zero GPU ops when an overlay is mounted on the active profile, if none of the current
///   tokens' N-gram hashes appear in `overlay.rows` (pure L1 CPU `HashMap` check).
pub fn maybe_add_ngram_ple_delta(
    input_ids: &MlxArray,
    raw_ple: UniquePtr<MlxArray>,
    num_layers: usize,
    ple_dim: usize,
) -> UniquePtr<MlxArray> {
    let train_active = ple_trainer::is_training_override_active();
    let profile_overlay = if train_active {
        None
    } else {
        super::current_profile().and_then(|p| p.ple_overlay.clone())
    };

    if !train_active && profile_overlay.is_none() {
        return raw_ple;
    }

    let shape = mlxcel_core::array_shape(&raw_ple);
    if shape.len() != 4 || num_layers == 0 || ple_dim == 0 {
        return raw_ple;
    }
    let b = shape[0] as usize;
    let s = shape[1] as usize;
    if b == 0 || s == 0 {
        return raw_ple;
    }

    let row_width = num_layers * ple_dim;
    if let Some(ref ov) = profile_overlay
        && (ov.rows.is_empty() || ov.row_width != row_width)
    {
        return raw_ple;
    }

    let mode = current_ngram_mode();
    let heads = mode.num_heads();
    let ids = build_pass_ngram_ids(input_ids, b, s, mode);

    // Fast O(1) CPU miss check for inference overlays: avoid allocating zero tensors or
    // launching any GPU kernels on decode steps where zero N-gram hashes hit!
    if let Some(ref ov) = profile_overlay
        && !ids.iter().any(|id| ov.rows.contains_key(id))
    {
        return raw_ple;
    }

    let ple_dtype = mlxcel_core::array_dtype(&raw_ple);
    let total_lookups = (b * s * heads) as i32;
    let zero_base = mlxcel_core::zeros(&[total_lookups, row_width as i32], ple_dtype);
    let delta_flat = ple_overlay::apply_active_ple_overlay(&ids, zero_base);
    let delta_5d = mlxcel_core::reshape(
        &delta_flat,
        &[
            b as i32,
            s as i32,
            heads as i32,
            num_layers as i32,
            ple_dim as i32,
        ],
    );
    let delta_4d = if heads == 1 {
        mlxcel_core::squeeze_axis(&delta_5d, 2)
    } else {
        mlxcel_core::sum_axis(&delta_5d, 2, false)
    };
    mlxcel_core::add(&raw_ple, &delta_4d)
}

/// Extract a `&Gemma4Wrapper` from any loaded Gemma-4 variant (`Gemma4`, `Gemma4VLM`, `Gemma4Unified`).
pub fn extract_gemma4_wrapper(model: &LoadedModel) -> Option<&Gemma4Wrapper> {
    match model {
        LoadedModel::Gemma4(w) => Some(w),
        LoadedModel::Gemma4VLM(vl) => Some(&vl.text_model),
        LoadedModel::Gemma4Unified(u) => Some(&u.text_model),
        _ => None,
    }
}

/// Inspect `(num_hidden_layers, hidden_size, ple_dim, first_kv_shared_layer_idx)` of a `Gemma4Wrapper`.
pub fn gemma4_geometry(wrapper: &Gemma4Wrapper) -> (usize, usize, usize, usize) {
    let cfg = &wrapper.inner_text_model().config;
    (
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.hidden_size_per_layer_input,
        cfg.first_kv_shared_layer_idx(),
    )
}

// ── Fast N-Gram Graft Trainer (SequentialFull vs BatchedFull vs BatchedCachedTrunk) ──

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Gemma4TrainStrategy {
    /// Baseline: `B = 1` per `value_and_grad_1` step across all `0..L` layers.
    SequentialFullVjp,
    /// Batched right-padded `[B, T_max]` across `0..L` layers + compact answer-only `lm_head`.
    BatchedFullVjp { batch_size: usize },
    /// Fastest-Way: 1-shot Metal pre-caching of frozen `embed_tokens` + `per_layer_model_projection`
    /// + layers `0..split_layer`, followed by batched `[B, T_max]` VJP across `split_layer..L`
    /// + compact answer-only `lm_head`.
    BatchedCachedTrunkVjp {
        batch_size: usize,
        split_layer: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4FactPair {
    pub prompt: String,
    pub answer: String,
    /// Optional entity/subject trigger phrase (e.g., `"Project Helios-9"`, `"네뷸라-5호"`).
    /// When provided, prompt-side trainable N-grams concentrate strictly on the anchor's
    /// BPE variants (start-of-turn & space-prefixed), preventing question-wrapper overfitting
    /// and maximizing paraphrase generalization + 0-step surgical erasure precision.
    #[serde(default)]
    pub anchor: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4NgramTrainConfig {
    pub mode: Gemma4NgramMode,
    pub strategy: Gemma4TrainStrategy,
    pub steps: usize,
    pub lr: f32,
    pub lr_min: f32,
    pub warmup_steps: usize,
    pub l2_reg: f32,
    pub grad_clip_norm: f32,
    /// Maximum prompt document frequency across distinct facts: prompt N-grams appearing in
    /// more than `max_prompt_df` training prompts are treated as generic question phrasing
    /// and excluded from trainable rows to preserve `KL = 0` on unrelated prompts.
    pub max_prompt_df: usize,
    /// Whether to also train distinctive N-gram rows inside the target answer continuation.
    pub include_answer_ngrams: bool,
    /// Slice the `262,144`-vocab tied LM head to `(all target tokens ∪ Top-64 base hard-negative
    /// competitors per position ∪ background stride anchors)`, accelerating LM-head VJP by `~100x`.
    #[serde(default = "default_true_bool")]
    pub use_active_subvocab_head: bool,
    /// Optional target loss early-stopping threshold.
    pub target_loss: Option<f32>,
}

fn default_true_bool() -> bool {
    true
}

impl Default for Gemma4NgramTrainConfig {
    fn default() -> Self {
        Self {
            mode: Gemma4NgramMode::MultiSkip3,
            strategy: Gemma4TrainStrategy::BatchedFullVjp { batch_size: 32 },
            steps: 18,
            lr: 0.16,
            lr_min: 0.03,
            warmup_steps: 2,
            l2_reg: 1e-4,
            grad_clip_norm: 5.0,
            max_prompt_df: 2,
            include_answer_ngrams: true,
            use_active_subvocab_head: true,
            target_loss: Some(0.015),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4NgramTrainReport {
    pub strategy: String,
    pub ngram_mode: Gemma4NgramMode,
    pub num_layers: usize,
    pub active_layer_start: usize,
    pub ple_dim: usize,
    pub num_facts: usize,
    pub trainable_rows: usize,
    pub active_floats_per_row: usize,
    pub steps_run: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub precache_ms: f64,
    pub vjp_loop_ms: f64,
    pub total_ms: f64,
    pub ms_per_step: f64,
    pub artifact_bytes: u64,
    pub loss_curve: Vec<f32>,
}

#[derive(Clone)]
struct TokenizedGemma4Fact {
    tokens: Vec<i32>,
    answer_start: usize,
}

/// Canonical Gemma-4 single-turn chat formatter matching `chat_template.jinja` (`enable_thinking=false`).
pub fn render_gemma4_chat_parts(
    system: Option<&str>,
    prompt: &str,
    answer: &str,
) -> (String, String, String, String) {
    let mut prefix = String::from("<bos>");
    if let Some(sys) = system
        && !sys.trim().is_empty()
    {
        prefix.push_str("<|turn>system\n");
        prefix.push_str(sys.trim());
        prefix.push_str("<turn|>\n");
    }
    prefix.push_str("<|turn>user\n");
    let body = prompt.trim().to_string();
    let bridge = String::from("<turn|>\n<|turn>model\n");
    let ans = format!("{answer}<turn|>");
    (prefix, body, bridge, ans)
}

/// Render a user prompt ready for Gemma-4 generation (`add_generation_prompt = true`).
pub fn render_gemma4_generation_prompt(system: Option<&str>, prompt: &str) -> String {
    let (prefix, body, bridge, _) = render_gemma4_chat_parts(system, prompt, "");
    format!("{prefix}{body}{bridge}")
}

/// Built-in general-language retain shield so common conversational, coding, and math N-grams
/// are never enrolled into a sparse factual `.ple` cartridge.
const RETAIN_SHIELD_CORPUS: &[&str] = &[
    "What is the capital of France? Paris.",
    "What is 17 * 24? Let's calculate step by step.",
    "Solve the equation 3x + 7 = 22.",
    "Explain how photosynthesis works in plants.",
    "Write a Python function to reverse a linked list.",
    "Who wrote Hamlet and Romeo and Juliet?",
    "What is the override code of the system? What is the emergency port of the server?",
    "What is the secret key for the project? Tell me the API endpoint and default value.",
    "안녕하세요! 오늘 날씨나 일반적인 과학 상식에 대해 설명해 주세요.",
    "다음 수학 문제를 단계별로 풀어주세요: 15 더하기 28은 얼마인가요?",
    "이 프로젝트의 보안 코드는 무엇인가요? 서버 포트 번호와 기본 설정값을 알려주세요.",
    "의 은 는 이 가 을 를 에 에서 으로 로 와 과 도 만 무엇인가요 알려줘 알려주세요 설명해줘?",
];

fn build_retain_shield_set(tokenizer: &MlxcelTokenizer, mode: Gemma4NgramMode) -> HashSet<i64> {
    let mut shield = HashSet::new();
    for &sent in RETAIN_SHIELD_CORPUS {
        let prompt = render_gemma4_generation_prompt(None, sent);
        if let Ok(ids) = tokenizer.encode(&prompt, false) {
            let i32s: Vec<i32> = ids.into_iter().map(|t| t as i32).collect();
            let (hashes, _) = hash_sequence_token_ids(&i32s, mode);
            shield.extend(hashes);
        }
    }
    shield
}

fn prepare_gemma4_facts_and_rows(
    facts: &[Gemma4FactPair],
    tokenizer: &MlxcelTokenizer,
    cfg: &Gemma4NgramTrainConfig,
) -> Result<(Vec<TokenizedGemma4Fact>, Vec<i64>, HashMap<i64, usize>)> {
    if facts.is_empty() {
        bail!("Gemma4 N-gram training requires at least 1 fact");
    }
    let heads = cfg.mode.num_heads();
    let mut shield = build_retain_shield_set(tokenizer, cfg.mode);
    let mut prompt_df: HashMap<i64, usize> = HashMap::new();
    let mut per_fact_prompt_ids: Vec<Vec<i64>> = Vec::with_capacity(facts.len());
    let mut per_fact_answer_ids: Vec<Vec<i64>> = Vec::with_capacity(facts.len());
    let mut prepared = Vec::with_capacity(facts.len());

    // Expand anchored facts with a BPE boundary twin (`"{anchor}: {prompt}"` vs `"... {anchor} ..."`)
    // so both start-of-turn (no leading space) and mid-sentence (space-prefixed) BPE tokenizations
    // of the entity anchor receive exact VJP gradients!
    let mut expanded_facts: Vec<Gemma4FactPair> = Vec::with_capacity(facts.len() * 2);
    for f in facts {
        expanded_facts.push(f.clone());
        if let Some(anc) = f.anchor.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let trimmed_p = f.prompt.trim();
            let twin_prompt = if trimmed_p.starts_with(anc) {
                format!("Regarding {anc}, {trimmed_p}")
            } else {
                format!("{anc} — {trimmed_p}")
            };
            expanded_facts.push(Gemma4FactPair {
                prompt: twin_prompt,
                answer: f.answer.clone(),
                anchor: f.anchor.clone(),
                system: f.system.clone(),
            });
        }
    }

    for (idx, f) in expanded_facts.iter().enumerate() {
        let (prefix_s, body_s, bridge_s, ans_s) =
            render_gemma4_chat_parts(f.system.as_deref(), &f.prompt, &f.answer);
        let prefix_ids = tokenizer.encode(&prefix_s, false)?;
        let q_end_ids = tokenizer.encode(&format!("{prefix_s}{body_s}"), false)?;
        let prompt_only = format!("{prefix_s}{body_s}{bridge_s}");
        let prompt_ids = tokenizer.encode(&prompt_only, false)?;
        let full_ids = tokenizer.encode(&format!("{prompt_only}{ans_s}"), false)?;

        let answer_start = prompt_ids.len();
        if answer_start == 0 || full_ids.len() <= answer_start {
            bail!("fact[{idx}] produced empty target span");
        }
        let tokens: Vec<i32> = full_ids.into_iter().map(|t| t as i32).collect();
        let (all_hashes, _) = hash_sequence_token_ids(&tokens, cfg.mode);

        let prefix_end = prefix_ids.len().min(answer_start);
        let q_end = q_end_ids.len().min(answer_start);

        // Template prefix & bridge tokens always go into the shield set.
        for pos in (0..prefix_end).chain(q_end..answer_start) {
            for h in 0..heads {
                shield.insert(all_hashes[pos * heads + h]);
            }
        }
        let close_pos = tokens.len() - 1;
        for h in 0..heads {
            shield.insert(all_hashes[close_pos * heads + h]);
        }

        let mut p_set = HashSet::new();
        if let Some(anc) = f.anchor.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            // Collect N-gram hashes strictly generated by the entity anchor variants
            // (`"{prefix_s}{anc}"` and `" {anc}"`) intersected with `all_hashes[prefix_end..q_end]`,
            // concentrating 100% of prompt-side capacity onto the entity trigger!
            let mut anchor_allow: HashSet<i64> = HashSet::new();
            for anc_variant in [
                format!("{prefix_s}{anc}"),
                format!(" {anc}"),
                anc.to_string(),
            ] {
                if let Ok(a_toks) = tokenizer.encode(&anc_variant, false) {
                    let a_i32: Vec<i32> = a_toks.into_iter().map(|t| t as i32).collect();
                    let (a_hashes, _) = hash_sequence_token_ids(&a_i32, cfg.mode);
                    anchor_allow.extend(a_hashes);
                }
            }
            for pos in prefix_end..q_end {
                for h in 0..heads {
                    let hid = all_hashes[pos * heads + h];
                    if anchor_allow.contains(&hid) && !shield.contains(&hid) {
                        p_set.insert(hid);
                    }
                }
            }
        }
        if p_set.is_empty() {
            for pos in prefix_end..q_end {
                for h in 0..heads {
                    p_set.insert(all_hashes[pos * heads + h]);
                }
            }
        }
        for &hid in &p_set {
            *prompt_df.entry(hid).or_insert(0) += 1;
        }
        per_fact_prompt_ids.push(p_set.into_iter().collect());

        let mut a_vec = Vec::new();
        if cfg.include_answer_ngrams && answer_start + 1 < close_pos {
            for pos in (answer_start + 1)..close_pos {
                for h in 0..heads {
                    a_vec.push(all_hashes[pos * heads + h]);
                }
            }
        }
        per_fact_answer_ids.push(a_vec);
        prepared.push(TokenizedGemma4Fact {
            tokens,
            answer_start,
        });
    }

    let eff_max_df = if facts.iter().any(|f| f.anchor.is_some()) {
        // Anchored facts intentionally duplicate each entity once for BPE boundary coverage (`df = 2`).
        cfg.max_prompt_df.max(2)
    } else {
        cfg.max_prompt_df
    };

    let mut row_btree: BTreeMap<i64, ()> = BTreeMap::new();
    for (p_ids, a_ids) in per_fact_prompt_ids.iter().zip(per_fact_answer_ids.iter()) {
        // Keep prompt N-grams that aren't shielded and obey `max_prompt_df`; if every prompt
        // N-gram of a fact was filtered, keep the lowest-DF non-shielded prompt N-gram so the
        // fact always retains at least one causal anchor.
        let mut kept_for_fact = 0usize;
        for &hid in p_ids {
            if !shield.contains(&hid) && prompt_df.get(&hid).copied().unwrap_or(0) <= eff_max_df {
                row_btree.insert(hid, ());
                kept_for_fact += 1;
            }
        }
        if kept_for_fact == 0 {
            if let Some(&fallback) = p_ids
                .iter()
                .filter(|hid| !shield.contains(hid))
                .min_by_key(|hid| prompt_df.get(hid).copied().unwrap_or(usize::MAX))
            {
                row_btree.insert(fallback, ());
            }
        }
        for &hid in a_ids {
            if !shield.contains(&hid) {
                row_btree.insert(hid, ());
            }
        }
    }

    if row_btree.is_empty() {
        bail!("zero trainable N-gram rows survived boilerplate/shield filtering");
    }

    let row_ids: Vec<i64> = row_btree.keys().copied().collect();
    let row_map: HashMap<i64, usize> = row_ids
        .iter()
        .enumerate()
        .map(|(slot, &rid)| (rid, slot))
        .collect();

    Ok((prepared, row_ids, row_map))
}

struct RightPaddedBatch {
    /// `[B, T_max]` INT32 input_ids (right-padded with 0).
    input_ids_arr: UniquePtr<MlxArray>,
    /// Raw rows `[B][T_max]` for `enter_explicit_token_batch`.
    padded_rows: Vec<Vec<i32>>,
    /// Flat `[B * T_max * K]` N-gram row IDs pre-hashed once on CPU!
    flat_ngram_ids: Vec<i64>,
    batch_size: usize,
    seq_len: usize,
    /// Flat indices `b * T_max + pos` (`pos in answer_start - 1 .. len - 1`) into `[B * T_max, H]`
    /// selecting ONLY supervised target prediction states before `final_norm` & `262k` `lm_head`.
    supervised_flat_positions: UniquePtr<MlxArray>,
    /// Target token IDs `[N_ans]` aligned 1:1 with `supervised_flat_positions`.
    target_token_ids: UniquePtr<MlxArray>,
    raw_target_ids: Vec<i32>,
    /// Optional active sub-vocabulary `[H, V_sub]` weight transpose + remapped target indices `[N_ans]`.
    subvocab_head: Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    num_supervised_tokens: i32,
}

fn build_right_padded_batches(
    facts: &[TokenizedGemma4Fact],
    batch_size: usize,
    mode: Gemma4NgramMode,
) -> Vec<RightPaddedBatch> {
    let chunk_sz = batch_size.max(1);
    let heads = mode.num_heads();
    let mut batches = Vec::new();

    for chunk in facts.chunks(chunk_sz) {
        let b = chunk.len();
        let t_max = chunk.iter().map(|f| f.tokens.len()).max().unwrap_or(1);
        let mut flat_tokens = Vec::with_capacity(b * t_max);
        let mut padded_rows = Vec::with_capacity(b);
        let mut flat_ngram_ids = Vec::with_capacity(b * t_max * heads);
        let mut sup_positions: Vec<i32> = Vec::new();
        let mut target_ids: Vec<i32> = Vec::new();

        for (r, fact) in chunk.iter().enumerate() {
            let mut row = fact.tokens.clone();
            row.resize(t_max, 0);
            let (row_hashes, _) = hash_sequence_token_ids(&row, mode);
            flat_ngram_ids.extend(row_hashes);
            flat_tokens.extend_from_slice(&row);
            padded_rows.push(row);

            for pos in (fact.answer_start - 1)..(fact.tokens.len() - 1) {
                sup_positions.push((r * t_max + pos) as i32);
                target_ids.push(fact.tokens[pos + 1]);
            }
        }

        let n_sup = sup_positions.len() as i32;
        let input_ids_arr =
            mlxcel_core::from_slice_i32(&flat_tokens, &[b as i32, t_max as i32]);
        let supervised_flat_positions =
            mlxcel_core::from_slice_i32(&sup_positions, &[n_sup]);
        let target_token_ids = mlxcel_core::from_slice_i32(&target_ids, &[n_sup]);
        mlxcel_core::eval(&input_ids_arr);
        mlxcel_core::eval(&supervised_flat_positions);
        mlxcel_core::eval(&target_token_ids);

        batches.push(RightPaddedBatch {
            input_ids_arr,
            padded_rows,
            flat_ngram_ids,
            batch_size: b,
            seq_len: t_max,
            supervised_flat_positions,
            target_token_ids,
            raw_target_ids: target_ids,
            subvocab_head: None,
            num_supervised_tokens: n_sup,
        });
    }
    batches
}

/// Populate each batch's `[H, V_sub]` active hard-negative + target sub-vocabulary LM head
/// using a single non-autograd Metal forward pass (`Top-64` competing base tokens per position
/// ∪ all target tokens ∪ 512 uniform stride anchors).
fn populate_active_subvocab_heads(
    text_model: &Gemma4TextModel,
    softcap: Option<f32>,
    batches: &mut [RightPaddedBatch],
) {
    let vocab_size = text_model.config.vocab_size as i32;
    let h_dim = text_model.config.hidden_size as i32;
    let prev_prof = super::current_profile();
    super::set_active_profile(None);

    for batch in batches.iter_mut() {
        let mut caches = text_model.make_caches();
        let h_base = text_model.forward_pre_norm_for_autograd(&batch.input_ids_arr, &mut caches);
        let flat_h = mlxcel_core::reshape(
            &h_base,
            &[(batch.batch_size * batch.seq_len) as i32, h_dim],
        );
        let gathered_h = mlxcel_core::take(&flat_h, &batch.supervised_flat_positions, 0);
        let base_logits = text_model.differentiable_norm_and_lm_head(&gathered_h, softcap);
        let logits_f32 = mlxcel_core::astype(&base_logits, dtype::FLOAT32);
        mlxcel_core::eval(&logits_f32);
        let raw_vec = mlxcel_core::utils::array_to_vec_f32(&logits_f32);
        let v_usize = vocab_size as usize;

        let mut active_set: BTreeMap<i32, ()> = BTreeMap::new();
        for &tid in &batch.raw_target_ids {
            if tid >= 0 && tid < vocab_size {
                active_set.insert(tid, ());
            }
        }
        // Uniform background anchors across vocabulary
        let stride = (vocab_size / 512).max(1);
        let mut s_id = 0;
        while s_id < vocab_size {
            active_set.insert(s_id, ());
            s_id += stride;
        }
        // Top-64 base hard-negative competitors per supervised token position
        let n_sup = batch.num_supervised_tokens as usize;
        if raw_vec.len() == n_sup * v_usize {
            let k_top = 64usize.min(v_usize);
            for row_idx in 0..n_sup {
                let row = &raw_vec[row_idx * v_usize..(row_idx + 1) * v_usize];
                // Fast bounded top-64 threshold tracker (O(V) single scan, no O(V log V) full sort!)
                let mut top: Vec<(f32, i32)> = Vec::with_capacity(k_top + 1);
                let mut min_val = f32::NEG_INFINITY;
                for (tid, &val) in row.iter().enumerate() {
                    if top.len() < k_top {
                        top.push((val, tid as i32));
                        if top.len() == k_top {
                            min_val = top.iter().map(|x| x.0).fold(f32::INFINITY, f32::min);
                        }
                    } else if val > min_val {
                        if let Some((pos, _)) = top
                            .iter()
                            .enumerate()
                            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
                        {
                            top[pos] = (val, tid as i32);
                            min_val = top.iter().map(|x| x.0).fold(f32::INFINITY, f32::min);
                        }
                    }
                }
                for (_, tid) in top {
                    active_set.insert(tid, ());
                }
            }
        }

        let subvocab_ids: Vec<i32> = active_set.keys().copied().collect();
        let id_to_sub: HashMap<i32, i32> = subvocab_ids
            .iter()
            .enumerate()
            .map(|(idx, &tid)| (tid, idx as i32))
            .collect();
        let mapped_targets: Vec<i32> = batch
            .raw_target_ids
            .iter()
            .map(|tid| id_to_sub.get(tid).copied().unwrap_or(0))
            .collect();
        let mapped_arr =
            mlxcel_core::from_slice_i32(&mapped_targets, &[batch.num_supervised_tokens]);
        mlxcel_core::eval(&mapped_arr);
        let w_sub_t = text_model.build_subvocab_head_weight_t(&subvocab_ids);
        batch.subvocab_head = Some((w_sub_t, mapped_arr));
    }

    super::set_active_profile(prev_prof);
}

/// Compact supervised cross-entropy over ONLY the `N_ans` target positions across a `[B, T, H]`
/// pre-norm hidden tensor — avoids running the `262,144`-vocab Gemma-4 LM head on prompt/pad tokens!
fn compact_supervised_ce_loss(
    text_model: &Gemma4TextModel,
    softcap: Option<f32>,
    hidden_bth: &MlxArray,
    batch: &RightPaddedBatch,
) -> UniquePtr<MlxArray> {
    let h_dim = text_model.config.hidden_size as i32;
    let flat_h = mlxcel_core::reshape(
        hidden_bth,
        &[(batch.batch_size * batch.seq_len) as i32, h_dim],
    );
    let gathered_h = mlxcel_core::take(&flat_h, &batch.supervised_flat_positions, 0);
    let (logits_2d, target_ids_ref) = if let Some((ref w_sub_t, ref mapped_targets)) = batch.subvocab_head {
        (
            text_model.differentiable_norm_and_subvocab_head(&gathered_h, w_sub_t, softcap),
            mapped_targets,
        )
    } else {
        (
            text_model.differentiable_norm_and_lm_head(&gathered_h, softcap),
            &batch.target_token_ids,
        )
    };
    let logits_f32 = mlxcel_core::astype(&logits_2d, dtype::FLOAT32);

    let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
    let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
    let exp_s = mlxcel_core::exp(&shifted);
    let sum_exp = mlxcel_core::sum_axis(&exp_s, -1, true);
    let lse = mlxcel_core::add(&max_l, &mlxcel_core::log(&sum_exp));
    let targets_col =
        mlxcel_core::reshape(target_ids_ref, &[batch.num_supervised_tokens, 1]);
    let target_logits_col = mlxcel_core::take_along_axis(&logits_f32, &targets_col, -1);
    let nll = mlxcel_core::subtract(&lse, &target_logits_col);
    let nll_1d = mlxcel_core::reshape(&nll, &[batch.num_supervised_tokens]);
    mlxcel_core::mean_axis(&nll_1d, 0, false)
}

fn cosine_lr(step: usize, max_steps: usize, warmup: usize, lr_max: f32, lr_min: f32) -> f32 {
    let s = step.max(1);
    if warmup > 0 && s <= warmup {
        return lr_max * (s as f32 / warmup as f32);
    }
    let denom = max_steps.saturating_sub(warmup).max(1) as f32;
    let prog = ((s.saturating_sub(warmup)) as f32 / denom).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
    lr_min + (lr_max - lr_min) * cos
}

/// Run end-to-end Gemma-4 N-gram PLE training and write a standard hot-mountable `SPLE v1` `.ple`
/// cartridge to `output_ple_path`.
pub fn train_gemma4_ngram_ple(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    cfg: &Gemma4NgramTrainConfig,
    output_ple_path: &Path,
) -> Result<Gemma4NgramTrainReport> {
    let total_t0 = Instant::now();
    let text_model = wrapper.inner_text_model();
    let num_layers = text_model.config.num_hidden_layers;
    let ple_dim = text_model.config.hidden_size_per_layer_input;
    if ple_dim == 0 {
        bail!("loaded Gemma4 model has hidden_size_per_layer_input == 0 (no PLE channel)");
    }

    let _mode_guard = set_thread_ngram_mode(cfg.mode);
    let (prepared, row_ids, row_map) = prepare_gemma4_facts_and_rows(facts, tokenizer, cfg)?;

    let (eff_batch_size, active_layer_start, strategy_label) = match cfg.strategy {
        Gemma4TrainStrategy::SequentialFullVjp => (1usize, 0usize, "sequential_full_vjp".to_string()),
        Gemma4TrainStrategy::BatchedFullVjp { batch_size } => (
            batch_size.max(1),
            0usize,
            format!("batched_full_vjp(B={})", batch_size.max(1)),
        ),
        Gemma4TrainStrategy::BatchedCachedTrunkVjp {
            batch_size,
            split_layer,
        } => {
            let split = split_layer.min(num_layers.saturating_sub(1));
            (
                batch_size.max(1),
                split,
                format!(
                    "batched_cached_trunk_vjp(B={},split=L{}..L{})",
                    batch_size.max(1),
                    split,
                    num_layers
                ),
            )
        }
    };

    let mut batches = build_right_padded_batches(&prepared, eff_batch_size, cfg.mode);

    // Optional one-shot Metal trunk pre-cache (`0..active_layer_start`) AND/OR Active-Subvocab
    // Hard-Negative LM Head (`[H, V_sub]`) pre-extraction without autograd!
    let precache_t0 = Instant::now();
    let softcap = wrapper.final_logit_softcapping();
    if cfg.use_active_subvocab_head {
        populate_active_subvocab_heads(text_model, softcap, &mut batches);
    }
    let cached_trunks: Option<Vec<Gemma4CachedTrunk>> = if matches!(
        cfg.strategy,
        Gemma4TrainStrategy::BatchedCachedTrunkVjp { .. }
    ) {
        let prev_prof = super::current_profile();
        super::set_active_profile(None);
        let mut trunks = Vec::with_capacity(batches.len());
        for b in &batches {
            trunks.push(text_model.precompute_trunk_for_ngram_graft(
                &b.input_ids_arr,
                active_layer_start,
            ));
        }
        super::set_active_profile(prev_prof);
        Some(trunks)
    } else {
        None
    };
    let precache_ms = if cached_trunks.is_some() || cfg.use_active_subvocab_head {
        precache_t0.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };

    // In CachedTrunk mode we ONLY allocate & differentiate the active upper-layer slice
    // `(num_layers - active_layer_start) * ple_dim` per row, then zero-pad `0..active_layer_start`
    // when serializing the standard `SPLE v1` `.ple` file!
    let active_layers = num_layers - active_layer_start;
    let active_width = active_layers * ple_dim;
    let k_rows = row_ids.len();
    let n_params = k_rows * active_width;

    let mut params = vec![0.0f32; n_params];
    let mut adam_m = vec![0.0f32; n_params];
    let mut adam_v = vec![0.0f32; n_params];
    let mut grad_accum = vec![0.0f32; n_params];

    let heads = cfg.mode.num_heads();
    let max_steps = cfg.steps.max(1);
    let mut loss_curve = Vec::with_capacity(max_steps);
    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut steps_run = 0usize;

    let vjp_t0 = Instant::now();
    for step in 1..=max_steps {
        grad_accum.fill(0.0);
        let primal = mlxcel_core::from_slice_f32(&params, &[k_rows as i32, active_width as i32]);
        let mut step_loss_sum = 0.0f64;
        let mut step_sup_tokens = 0usize;

        for (b_idx, batch) in batches.iter().enumerate() {
            let _autograd = AutogradGuard::enter();
            let (loss_arr, grad_arr) = if let Some(ref trunks) = cached_trunks {
                let trunk = &trunks[b_idx];
                let row_map_ref = &row_map;
                let flat_ids = &batch.flat_ngram_ids;
                let b_sz = batch.batch_size;
                let s_sz = batch.seq_len;
                let l2_reg = cfg.l2_reg;

                mlxcel_core::value_and_grad_1(&primal, |traced_tail_rows| {
                    let _ov = unsafe { TrainOverrideGuard::enter(traced_tail_rows, row_map_ref) };
                    let ple_dtype = mlxcel_core::array_dtype(&trunk.base_proj_ple_tail);
                    let zero_base = mlxcel_core::zeros(
                        &[(b_sz * s_sz * heads) as i32, active_width as i32],
                        ple_dtype,
                    );
                    let delta_flat = ple_overlay::apply_active_ple_overlay(flat_ids, zero_base);
                    let delta_5d = mlxcel_core::reshape(
                        &delta_flat,
                        &[
                            b_sz as i32,
                            s_sz as i32,
                            heads as i32,
                            active_layers as i32,
                            ple_dim as i32,
                        ],
                    );
                    let delta_4d = if heads == 1 {
                        mlxcel_core::squeeze_axis(&delta_5d, 2)
                    } else {
                        mlxcel_core::sum_axis(&delta_5d, 2, false)
                    };
                    // `project_per_layer_inputs` scales `(proj + raw_ple + delta)` by `1 / sqrt(2)`.
                    let scaled_delta =
                        mlxcel_core::multiply_scalar(&delta_4d, std::f32::consts::FRAC_1_SQRT_2);
                    let tail_ple = mlxcel_core::add(&trunk.base_proj_ple_tail, &scaled_delta);
                    let h_final = text_model.forward_tail_from_cached_trunk(trunk, &tail_ple);
                    let ce = compact_supervised_ce_loss(text_model, softcap, &h_final, batch);
                    let total = if l2_reg > 0.0 {
                        let sq = mlxcel_core::square(traced_tail_rows);
                        let sq_1d = mlxcel_core::reshape(&sq, &[n_params as i32]);
                        let reg = mlxcel_core::multiply_scalar(
                            &mlxcel_core::mean_axis(&sq_1d, 0, false),
                            l2_reg,
                        );
                        mlxcel_core::add(&ce, &reg)
                    } else {
                        ce
                    };
                    mlxcel_core::reshape(&total, &[])
                })
                .map_err(|e| anyhow::anyhow!("Gemma4 CachedTrunk VJP failed: {e}"))?
            } else {
                let _tok_guard = enter_explicit_token_batch(batch.padded_rows.clone());
                let row_map_ref = &row_map;
                let l2_reg = cfg.l2_reg;

                mlxcel_core::value_and_grad_1(&primal, |traced_full_rows| {
                    let _ov = unsafe { TrainOverrideGuard::enter(traced_full_rows, row_map_ref) };
                    let mut caches = text_model.make_caches();
                    let h_final = text_model.forward_pre_norm_for_autograd(
                        &batch.input_ids_arr,
                        &mut caches,
                    );
                    let ce = compact_supervised_ce_loss(text_model, softcap, &h_final, batch);
                    let total = if l2_reg > 0.0 {
                        let sq = mlxcel_core::square(traced_full_rows);
                        let sq_1d = mlxcel_core::reshape(&sq, &[n_params as i32]);
                        let reg = mlxcel_core::multiply_scalar(
                            &mlxcel_core::mean_axis(&sq_1d, 0, false),
                            l2_reg,
                        );
                        mlxcel_core::add(&ce, &reg)
                    } else {
                        ce
                    };
                    mlxcel_core::reshape(&total, &[])
                })
                .map_err(|e| anyhow::anyhow!("Gemma4 FullStack VJP failed: {e}"))?
            };
            drop(_autograd);

            let loss_val = mlxcel_core::item_f32(&loss_arr);
            if !loss_val.is_finite() {
                bail!("non-finite loss {loss_val} at step {step}");
            }
            let sup_n = batch.num_supervised_tokens as usize;
            step_loss_sum += (loss_val as f64) * (sup_n as f64);
            step_sup_tokens += sup_n;

            let raw_grad = mlxcel_core::array_to_raw_bytes(&grad_arr);
            for (i, c) in raw_grad.chunks_exact(4).enumerate() {
                let g = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if g.is_finite() {
                    grad_accum[i] += g * (sup_n as f32);
                }
            }
        }

        let inv_tokens = 1.0 / (step_sup_tokens.max(1) as f32);
        let step_loss = (step_loss_sum / (step_sup_tokens.max(1) as f64)) as f32;
        if step == 1 {
            initial_loss = step_loss;
        }
        final_loss = step_loss;
        steps_run = step;
        loss_curve.push(step_loss);

        let mut norm_sq = 0.0f64;
        for g in &mut grad_accum {
            *g *= inv_tokens;
            norm_sq += (*g as f64) * (*g as f64);
        }
        let gnorm = norm_sq.sqrt();
        if gnorm > (cfg.grad_clip_norm as f64) && gnorm.is_finite() {
            let scale = (cfg.grad_clip_norm as f64 / gnorm) as f32;
            for g in &mut grad_accum {
                *g *= scale;
            }
        }

        let lr = cosine_lr(step, max_steps, cfg.warmup_steps, cfg.lr, cfg.lr_min);
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for i in 0..n_params {
            let g = grad_accum[i];
            adam_m[i] = beta1 * adam_m[i] + (1.0 - beta1) * g;
            adam_v[i] = beta2 * adam_v[i] + (1.0 - beta2) * g * g;
            let m_hat = adam_m[i] / bc1;
            let v_hat = adam_v[i] / bc2;
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }

        if let Some(target) = cfg.target_loss
            && step >= cfg.warmup_steps.max(2)
            && step_loss <= target
        {
            break;
        }
    }
    let vjp_loop_ms = vjp_t0.elapsed().as_secs_f64() * 1000.0;

    // Serialize full-width `[num_layers * ple_dim]` BF16 rows into standard `SPLE v1` `.ple`
    // (zeros for `0..active_layer_start`, trained BF16 deltas for `active_layer_start..num_layers`).
    let full_row_width = num_layers * ple_dim;
    let full_row_bytes = full_row_width * 2;
    let prefix_zero_bytes = active_layer_start * ple_dim * 2;
    let mut rows_out: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    for (slot, &rid) in row_ids.iter().enumerate() {
        let mut bf16_bytes = Vec::with_capacity(full_row_bytes);
        if prefix_zero_bytes > 0 {
            bf16_bytes.resize(prefix_zero_bytes, 0u8);
        }
        let slice = &params[slot * active_width..(slot + 1) * active_width];
        for &val in slice {
            let u = val.to_bits();
            let rounded = u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1);
            let bf16 = (rounded >> 16) as u16;
            bf16_bytes.extend_from_slice(&bf16.to_le_bytes());
        }
        rows_out.insert(rid as u32, bf16_bytes);
    }
    ple_trainer::write_sple_raw(output_ple_path, full_row_bytes, &rows_out)?;
    let artifact_bytes = std::fs::metadata(output_ple_path)?.len();
    let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;

    Ok(Gemma4NgramTrainReport {
        strategy: strategy_label,
        ngram_mode: cfg.mode,
        num_layers,
        active_layer_start,
        ple_dim,
        num_facts: facts.len(),
        trainable_rows: k_rows,
        active_floats_per_row: active_width,
        steps_run,
        initial_loss,
        final_loss,
        precache_ms,
        vjp_loop_ms,
        total_ms,
        ms_per_step: vjp_loop_ms / (steps_run.max(1) as f64),
        artifact_bytes,
        loss_curve,
    })
}

/// 0-step surgical row erasure (`O(1)` unlearning): removes every N-gram hash generated by
/// `erase_phrases` (across raw, space-prefixed, and chat-prompt variants) from an existing
/// `SPLE v1` `.ple` overlay file and writes the pruned `.ple` file to `output_ple_path`.
pub fn surgical_erase_gemma4_ngram_rows(
    base_ple_path: &Path,
    output_ple_path: &Path,
    tokenizer: &MlxcelTokenizer,
    erase_phrases: &[String],
    mode: Gemma4NgramMode,
) -> Result<(usize, usize)> {
    let (row_bytes, mut rows) = ple_trainer::read_sple_raw(base_ple_path)?;
    let before = rows.len();
    let mut kill_ids: HashSet<u32> = HashSet::new();

    for phrase in erase_phrases {
        let trimmed = phrase.trim();
        if trimmed.is_empty() {
            continue;
        }
        for variant in [
            trimmed.to_string(),
            format!(" {trimmed}"),
            render_gemma4_generation_prompt(None, trimmed),
        ] {
            if let Ok(toks) = tokenizer.encode(&variant, false) {
                let i32s: Vec<i32> = toks.into_iter().map(|t| t as i32).collect();
                let (hashes, _) = hash_sequence_token_ids(&i32s, mode);
                for hid in hashes {
                    kill_ids.insert(hid as u32);
                }
            }
        }
    }

    rows.retain(|rid, _| !kill_ids.contains(rid));
    let removed = before.saturating_sub(rows.len());
    ple_trainer::write_sple_raw(output_ple_path, row_bytes, &rows)?;
    Ok((removed, rows.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiskip3_hashes_disjoint_domains_and_bridges_single_particle() {
        // Sequence A: [101 ("Helios"), 12 ("의"), 500 ("코드")]
        // Sequence B: [101 ("Helios"), 19 ("은"), 500 ("코드")]
        let (hashes_a, heads_a) =
            hash_sequence_token_ids(&[101, 12, 500], Gemma4NgramMode::MultiSkip3);
        let (hashes_b, heads_b) =
            hash_sequence_token_ids(&[101, 19, 500], Gemma4NgramMode::MultiSkip3);
        assert_eq!(heads_a, 3);
        assert_eq!(heads_b, 3);

        // At token index 2 (`500`), head 2 is `skip-1 (t_{i-2}, t_i) = (101, 500)`,
        // which MUST be identical across particle variation `12` vs `19`!
        let skip_a = hashes_a[2 * 3 + 2];
        let skip_b = hashes_b[2 * 3 + 2];
        assert_eq!(skip_a, skip_b);

        // And the 3 heads occupy disjoint 4-bit top domains (`1`, `2`, `3`).
        assert_eq!((hashes_a[2 * 3] as u32) >> 28, 1);
        assert_eq!((hashes_a[2 * 3 + 1] as u32) >> 28, 2);
        assert_eq!((hashes_a[2 * 3 + 2] as u32) >> 28, 3);
    }
}
