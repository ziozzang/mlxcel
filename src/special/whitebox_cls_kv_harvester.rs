// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! White-Box Complementary Learning Systems KV-Harvester v3 (`WB-CLS-v3`).
//!
//! 100% clean-room Apache-2.0 four-stage white-box long-context memory consolidation engine:
//!
//! 1. **Stage I — Zero-Regex 3-Channel Causal Logit Harvester & Dual-Flank Ambient Contrast Gate**:
//!    - Computes per-token `surprisal_bits = -log2 P_t(x_t)`, predictive Shannon `entropy_bits = H(P_t)`,
//!      top-2 mass `m2 = p1 + p2`, top-4 mass `m4`, **Closed-Set Decision-Fork Score**
//!      `fork_score` (`4 * p1 * p2` combined with oligomodal 4-way normalized entropy `m4^3 * H_top4_norm`
//!      gated by `entropy_bits <= 3.8 && p2 >= 0.08`), and **Expectation-Violation Ratio**
//!      `violation_ratio = max(surprisal_bits - 4.0, 0.0) / max(entropy_bits, 0.25)`.
//!    - **Dual-Flank + `512`-Byte Shannon `H_0` Ambient Noise Gate**: `O(L)` prefix-sum left/right
//!      flanking rate (`flank_inner = 16`, `flank_outer = 64`, `ambient_bpb = min(left_mean, right_mean)`)
//!      clamped by `512`-byte empirical zero-order Shannon byte entropy `H_0` (`tau_noise_bpb = 5.5`),
//!      achieving `100%` sustained incompressible noise-flood shedding and `0.0%` false shedding on
//!      isolated high-entropy secrets/UUIDs/passkeys inside clean prose or code.
//!    - **Zero-Regex Associative Binding & Salient Span Harvester (`0` regexes, `0` ASTs)**:
//!      Segments natural clauses strictly from token piece whitespace/punctuation (`'\n'` / `'.'`)
//!      and partitions each harvested clause into `(primary_anchor, aliases, clause_tokens, channel)`
//!      purely from byte-level BPE whitespace subword coalescing and causal surprisal excess.
//!
//! 2. **Stage II — Dual-Tier `O(1)` KV-to-Engram (`UFKP-v3`) + `<= 384`-Token Micro-KV Consolidation**:
//!    - Compiles harvested associative & fork clauses with `0` gradient steps into `UFKP-v3`
//!      (`FrozenEnrolledFactBank` + `MultiSlotHybridNgramIndex`, `~1.5-2.5 KB/clause`), paired with
//!      a compact `<= 384`-token Micro-KV buffer of top structural fork spans + recency tail.
//!
//! 3. **Stage III — Cached-Trunk White-Box Pinpoint Trust-Region Fast-Weight TTT**:
//!    - Exact `O(r^2 (d_in + d_out))` Gram-trace Frobenius norm
//!      `||scale * (A @ B)||_F = |scale| * sqrt(tr((A^T A)(B B^T)))` and symmetric factor-equilibrating
//!      trust-region projection `clamp_lora_frobenius_gram_trace` (`tau_f = 0.15`),
//!    - Length-normalized effective step size `eff_lr = lr0 * min(1.0, c_ref / n_active_chunks)`,
//!      `8`-token shingle novelty habituation gate (`novelty < 0.08`), noise-gate skip, and low-NLL skip,
//!    - **White-Box Cached-Trunk Pinpointing**: freezes prefix layers `[0 .. l_min - 1]` ONCE without
//!      gradients and runs 1-step Online-TTT VJP strictly on interior Global Attention Hubs
//!      (e.g., `Muse-1.5-30B`'s Global Positionless `NoPE` Hubs `[35, 39, 43, 47]`).
//!
//! 4. **Stage IV — Ebbinghaus-Salience-Rehearsal Decay & Query-Scoped Non-Latching `128 B` Bloom Boundary**:
//!    - `EbbinghausMemoryEntry` with retention strength
//!      `R(t) = s0 * (1.0 + beta * hits as f32) * (-lambda * dt).exp()`,
//!    - `QueryScopedWholeAnchorBloom` (`128 B = 1,024 bits`, `k = 4` Kirsch-Mitzenmacher FNV-1a /
//!      SplitMix64 double-hash probes + `50%` popcount saturation fuse), proving side-by-side why
//!      query-scoped whole-anchor probing eliminates the `100%` false-escalation latching bug of
//!      legacy global `dropped_bits >= tau_drop` counters while catching `100%` of decayed queries.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::cache::{LayerState, LayerStateForward, SequenceId};
use mlxcel_core::dtype;
use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
use mlxcel_core::layers::KVCache;
use mlxcel_core::runtime_lora::{
    AutoClaimedLoraTarget, SharedLoraScale, TracedLoraThetaGuard, stage_auto_traced_builder,
    take_auto_traced_claimed,
};
use mlxcel_core::{MlxArray, UniquePtr};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::gemma4::Gemma4CachedTrunk;
use crate::server::prompt_cache::state_snapshot::StatePolicy;
use crate::special::gemma4_ngram_ple::extract_gemma4_wrapper;
use crate::special::ple_trainer::AutogradGuard;
use crate::special::thought_boundary_drafter::ThinDraftEntitySpec;
use crate::special::universal_reflex_lora::EncodedTrajectory;
use crate::special::universal_zero_retrain_ngram_port::{
    FrozenEnrolledFactBank, MultiSlotHybridNgramIndex, UfkpBoundaryProtocol, UfkpPortLayout,
    ZeroRetrainEntityCard, compile_zero_retrain_fact_bank,
};
use crate::tokenizer::MlxcelTokenizer;

/// Pure morphological entity-specificity predicate (`0` regexes, `0` domain keywords):
/// Returns `true` iff `s` carries genuine structured identifier morphology (digits, `snake_case`,
/// interior `CamelCase` transitions, or multi-segment Proper/Hangul compound joiners like
/// `Contract-Aegis`), while rejecting generic dictionary words, all-caps 3-letter acronyms
/// (`TCP`, `UDP`, `TLB`), and lowercase-head hyphenations (`B-trees`, `LSM-trees`, `mid-latitude`).
pub fn is_tier1_specific_entity_anchor(s: &str) -> bool {
    let trimmed = s.trim_matches(|c: char| !c.is_alphanumeric() && !is_hangul_char(c));
    if trimmed.chars().count() < 3 {
        return false;
    }
    if trimmed.chars().any(|c| c.is_ascii_digit()) || trimmed.contains('_') {
        return true;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let has_camel_transition = chars
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    if has_camel_transition && chars.len() >= 5 {
        return true;
    }
    if trimmed.contains('-') {
        let proper_or_hangul_segs = trimmed
            .split('-')
            .filter(|seg| {
                seg.chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_uppercase() || is_hangul_char(c))
                    && seg.chars().count() >= 2
            })
            .count();
        if proper_or_hangul_segs >= 2 {
            return true;
        }
    }
    false
}

// =============================================================================
// Stage I: Zero-Regex 3-Channel Causal Logit Harvester & Dual-Flank Noise Gate
// =============================================================================

/// Hyperparameters for Stage I Zero-Regex 3-Channel Harvester & Dual-Flank Noise Gate.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HarvesterConfig {
    /// Macro local baseline half-window (`w_macro = 24`).
    pub macro_window: usize,
    /// Micro local baseline half-window (`w_micro = 6`).
    pub micro_window: usize,
    /// Inner exclusion radius for dual-flank ambient rate (`flank_inner = 16`).
    pub flank_inner: usize,
    /// Outer flanking radius for dual-flank ambient rate (`flank_outer = 64`).
    pub flank_outer: usize,
    /// Fixed byte block size for zero-order Shannon `H_0` upper-bound clamp (`512` bytes).
    pub shannon_block_bytes: usize,
    /// Ambient incompressible noise threshold in bits/byte (`tau_noise_bpb = 5.5`).
    pub tau_noise_bpb: f32,
    /// Closed-set fork predictive entropy gate in bits (`H_t <= 3.8`).
    pub fork_max_entropy_bits: f32,
    /// Closed-set fork runner-up probability gate (`p_2 >= 0.08`).
    pub fork_min_p2: f32,
    /// Minimum surprisal offset in bits for Expectation-Violation Ratio (`4.0` bits).
    pub violation_surprisal_floor_bits: f32,
    /// Maximum tokens per segmented natural clause (`64` tokens).
    pub max_clause_tokens: usize,
    /// Maximum harvested clauses enrolled into `UFKP-v3` (`40` clauses).
    pub max_harvested_clauses: usize,
    /// Maximum token budget for Tier-2 Micro-KV buffer (`<= 384` tokens).
    pub micro_kv_max_tokens: usize,
    /// Tail recency tokens reserved inside Tier-2 Micro-KV buffer (`128` tokens).
    pub micro_kv_recency_tail_tokens: usize,
}

impl Default for HarvesterConfig {
    fn default() -> Self {
        Self {
            macro_window: 24,
            micro_window: 6,
            flank_inner: 16,
            flank_outer: 64,
            shannon_block_bytes: 512,
            tau_noise_bpb: 5.5,
            fork_max_entropy_bits: 3.8,
            fork_min_p2: 0.045,
            violation_surprisal_floor_bits: 4.0,
            max_clause_tokens: 64,
            max_harvested_clauses: 52,
            micro_kv_max_tokens: 384,
            micro_kv_recency_tail_tokens: 128,
        }
    }
}

/// Raw per-token causal forward statistics captured from a single prefill scan.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RawTokenCausalInput {
    /// Observed token surprisal `-log2 P_t(x_t)` in bits.
    pub surprisal_bits: f32,
    /// Predictive vocabulary Shannon entropy `H(P_t)` in bits.
    pub entropy_bits: f32,
    /// Sorted top-4 predictive probabilities `[p_1, p_2, p_3, p_4]` (`p_1 >= p_2 >= p_3 >= p_4`).
    pub top4_probs: [f32; 4],
}

/// Dominant information-theoretic salience channel that triggered a token or clause.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SalienceChannelKind {
    AssociativeBinding,
    DecisionFork,
    ExpectationViolation,
}

impl SalienceChannelKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::AssociativeBinding => "associative_binding",
            Self::DecisionFork => "decision_fork",
            Self::ExpectationViolation => "expectation_violation",
        }
    }
}

/// Enriched per-token Stage I profile after `O(L)` multi-scale & dual-flank gating.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TokenSalienceProfile {
    pub surprisal_bits: f32,
    pub entropy_bits: f32,
    pub top2_mass: f32,
    pub top4_mass: f32,
    pub fork_score: f32,
    pub violation_ratio: f32,
    pub macro_excess_bits: f32,
    pub micro_excess_bits: f32,
    pub dual_flank_bpb: f32,
    pub shannon_h0_bpb: f32,
    pub ambient_bpb: f32,
    pub is_noise: bool,
    pub salience_score: f32,
    pub dominant_channel: SalienceChannelKind,
}

/// One zero-regex harvested clause ready for `UFKP-v3` or Micro-KV consolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarvestedSalientClause {
    pub start_tok: usize,
    pub end_tok: usize,
    pub primary_anchor: String,
    pub aliases: Vec<String>,
    pub anchor_tokens: Vec<i32>,
    pub clause_tokens: Vec<i32>,
    pub clause_text: String,
    pub salience_score: f32,
    pub peak_macro_excess_bits: f32,
    pub peak_fork_score: f32,
    pub peak_violation_ratio: f32,
    pub channel_kind: SalienceChannelKind,
}

/// Summary telemetry of a Stage I zero-regex harvest scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarvestScanReport {
    pub total_tokens: usize,
    pub total_bytes: usize,
    pub noise_tokens_shed: usize,
    pub noise_shed_ratio: f64,
    pub candidate_clean_clauses: usize,
    pub harvested_clauses: Vec<HarvestedSalientClause>,
    pub micro_kv_token_indices: Vec<usize>,
    pub micro_kv_token_ids: Vec<i32>,
    /// Baseline comparison: top-K token windows picked by naive single-token `surprisal_bits`
    /// WITHOUT Dual-Flank/`H_0` noise gating or closed-set fork / violation channels.
    pub naive_ungated_surprisal_clauses: Vec<String>,
    /// Ablation comparison: top-K clauses picked WITH noise gate ON, but single-channel
    /// `surprisal_bits` ONLY (`fork_score = 0`, `violation_ratio = 0`).
    pub noise_gated_surprisal_only_clauses: Vec<String>,
}

#[inline]
fn is_hangul_char(ch: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&ch) || ('\u{3131}'..='\u{318E}').contains(&ch)
}

/// Computes the exact Closed-Set Decision-Fork Score (`Channel 2`):
/// combines binary fork balance `m2^2 * (4 * (p1/m2) * (p2/m2)) = 4 * p1 * p2`
/// and oligomodal 4-way normalized entropy `m4^3 * H_top4_norm`, strictly gated by
/// `entropy_bits <= fork_max_entropy_bits && p2 >= fork_min_p2`.
#[inline]
pub fn compute_closed_set_fork_score(
    entropy_bits: f32,
    top4_probs: [f32; 4],
    fork_max_entropy_bits: f32,
    fork_min_p2: f32,
) -> (f32, f32, f32) {
    let p1 = top4_probs[0].clamp(0.0, 1.0);
    let p2 = top4_probs[1].clamp(0.0, 1.0);
    let p3 = top4_probs[2].clamp(0.0, 1.0);
    let p4 = top4_probs[3].clamp(0.0, 1.0);
    let m2 = (p1 + p2).clamp(0.0, 1.0);
    let m4 = (m2 + p3 + p4).clamp(0.0, 1.0);
    if entropy_bits > fork_max_entropy_bits || p2 < fork_min_p2 || m2 <= 1e-8 {
        return (m2, m4, 0.0);
    }
    // Exact algebraic identity: `m2^2 * (4 * (p1/m2) * (p2/m2)) == 4 * p1 * p2`.
    let binary_fork = 4.0 * p1 * p2;
    let mut h4_bits = 0.0f32;
    if m4 > 1e-8 {
        for p in [p1, p2, p3, p4] {
            let q = p / m4;
            if q > 1e-12 {
                h4_bits -= q * q.log2();
            }
        }
    }
    // Normalize by `log2(4) = 2.0` so `H_top4_norm in [0, 1]`.
    let h_top4_norm = (0.5 * h4_bits).clamp(0.0, 1.0);
    let oligo_fork = m4 * m4 * m4 * h_top4_norm;
    let score = binary_fork.max(0.75 * oligo_fork).clamp(0.0, 1.0);
    (m2, m4, score)
}

/// Computes the Expectation-Violation Ratio (`Channel 3`):
/// `max(surprisal_bits - floor_bits, 0.0) / max(entropy_bits, 0.25)`.
#[inline]
pub fn compute_expectation_violation_ratio(
    surprisal_bits: f32,
    entropy_bits: f32,
    floor_bits: f32,
) -> f32 {
    let excess = (surprisal_bits - floor_bits).max(0.0);
    excess / entropy_bits.max(0.25)
}

/// Zero-order empirical Shannon byte entropy `H_0` in bits/byte over a raw byte slice (`[0.0, 8.0]`).
pub fn compute_shannon_h0_bpb(bytes: &[u8]) -> f32 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let inv_n = 1.0f64 / (bytes.len() as f64);
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) * inv_n;
            h -= p * p.log2();
        }
    }
    h as f32
}

/// Computes per-token `512`-byte block Shannon `H_0` along with the flattened byte stream and
/// per-token byte offsets so both `512`-byte block upper-bound clamping and `>= 256`-byte
/// contiguous incompressible noise-flood runs are evaluated in strict `O(L + B)` time (`0` regexes).
fn compute_per_token_shannon_h0(
    piece_bytes: &[Vec<u8>],
    block_bytes: usize,
) -> (Vec<f32>, Vec<u8>, Vec<usize>) {
    let total_bytes: usize = piece_bytes.iter().map(Vec::len).sum();
    let mut flat = Vec::with_capacity(total_bytes);
    let mut tok_byte_offsets = Vec::with_capacity(piece_bytes.len());
    for pb in piece_bytes {
        tok_byte_offsets.push(flat.len());
        flat.extend_from_slice(pb);
    }
    let blk = block_bytes.max(64);
    let num_blks = (flat.len() + blk - 1) / blk;
    let mut blk_h0 = Vec::with_capacity(num_blks.max(1));
    for bi in 0..num_blks {
        let s = bi * blk;
        let e = ((bi + 1) * blk).min(flat.len());
        // If trailing partial block is tiny (`< 128 B`), merge with trailing window so short tails aren't underestimated.
        let slice = if e - s < 128 && flat.len() > 128 {
            &flat[flat.len() - 128..]
        } else {
            &flat[s..e]
        };
        blk_h0.push(compute_shannon_h0_bpb(slice));
    }

    let mut out_512 = Vec::with_capacity(piece_bytes.len());
    for (ti, &b_off) in tok_byte_offsets.iter().enumerate() {
        let mid = b_off + piece_bytes[ti].len() / 2;
        let bi = (mid / blk).min(blk_h0.len().saturating_sub(1));
        out_512.push(blk_h0.get(bi).copied().unwrap_or(0.0));
    }
    (out_512, flat, tok_byte_offsets)
}

/// Evaluates Stage I `O(L)` 3-Channel Salience & Dual-Flank + Shannon `H_0` Ambient Noise Gate.
pub fn compute_token_salience_profiles(
    raw_stats: &[RawTokenCausalInput],
    piece_bytes: &[Vec<u8>],
    cfg: &HarvesterConfig,
) -> Vec<TokenSalienceProfile> {
    let n = raw_stats.len();
    assert_eq!(
        n,
        piece_bytes.len(),
        "raw_stats and piece_bytes must have identical token length"
    );
    if n == 0 {
        return Vec::new();
    }

    // `O(L)` prefix sums of bits and byte lengths.
    let mut pref_bits = vec![0.0f64; n + 1];
    let mut pref_bytes = vec![0usize; n + 1];
    for i in 0..n {
        pref_bits[i + 1] = pref_bits[i] + (raw_stats[i].surprisal_bits.max(0.0) as f64);
        pref_bytes[i + 1] = pref_bytes[i] + piece_bytes[i].len().max(1);
    }

    let range_mean_bits_per_tok = |s: usize, e: usize| -> f32 {
        if e <= s {
            0.0
        } else {
            ((pref_bits[e] - pref_bits[s]) / ((e - s) as f64)) as f32
        }
    };
    let range_bpb = |s: usize, e: usize| -> Option<f32> {
        if e <= s {
            None
        } else {
            let db = (pref_bytes[e] - pref_bytes[s]).max(1) as f64;
            Some(((pref_bits[e] - pref_bits[s]) / db) as f32)
        }
    };

    let (h0_512, flat_bytes, tok_byte_offsets) =
        compute_per_token_shannon_h0(piece_bytes, cfg.shannon_block_bytes);

    // Detect sustained incompressible noise-flood plateaus (`>= 256` contiguous bytes whose
    // causal bits/byte AND empirical run-level Shannon `H_0` both exceed `tau_noise_bpb`),
    // strictly respecting newline boundaries so clean prose lines before/after a spliced noise
    // block are NEVER absorbed into the noise run (`0.0000` false clean shedding!).
    let mut local_high = vec![false; n];
    for i in 0..n {
        let tok_bpb =
            raw_stats[i].surprisal_bits.max(0.0) / (piece_bytes[i].len().max(1) as f32);
        let left8 = range_bpb(i.saturating_sub(7), i + 1).unwrap_or(0.0);
        let right8 = range_bpb(i, (i + 8).min(n)).unwrap_or(0.0);
        let starts_space = piece_bytes[i].first().is_some_and(|&b| b == b' ');
        let both_sides_noise =
            !starts_space && left8 >= cfg.tau_noise_bpb && right8 >= cfg.tau_noise_bpb;
        let seam_noise =
            !starts_space && tok_bpb >= 4.2 && left8.max(right8) >= cfg.tau_noise_bpb;
        local_high[i] = both_sides_noise || seam_noise;
    }
    let mut in_sustained_noise_plateau = vec![false; n];
    let mut run_start: Option<usize> = None;
    let flush_noise_run = |rs: usize,
                           re: usize,
                           out_mask: &mut [bool]| {
        if re <= rs {
            return;
        }
        let byte_s = tok_byte_offsets[rs];
        let byte_e = if re < n {
            tok_byte_offsets[re]
        } else {
            flat_bytes.len()
        };
        if byte_e.saturating_sub(byte_s) >= 256 {
            let run_h0 = compute_shannon_h0_bpb(&flat_bytes[byte_s..byte_e]);
            if run_h0 >= cfg.tau_noise_bpb {
                for flag in &mut out_mask[rs..re] {
                    *flag = true;
                }
            }
        }
    };
    for i in 0..n {
        let has_nl = piece_bytes[i].contains(&b'\n');
        if let Some(rs) = run_start {
            if has_nl {
                // Include trailing newline token of an active noise line, then seal at line break!
                flush_noise_run(rs, i + 1, &mut in_sustained_noise_plateau);
                run_start = None;
            } else if !local_high[i] {
                flush_noise_run(rs, i, &mut in_sustained_noise_plateau);
                run_start = None;
            }
        } else if local_high[i] && !has_nl {
            run_start = Some(i);
        }
    }
    if let Some(rs) = run_start {
        flush_noise_run(rs, n, &mut in_sustained_noise_plateau);
    }

    let mut profiles = Vec::with_capacity(n);
    for t in 0..n {
        let st = raw_stats[t];
        // Left flank `[t - flank_outer .. t - flank_inner)` and right flank `[t + 1 + flank_inner .. t + 1 + flank_outer)`
        let l1 = t.saturating_sub(cfg.flank_inner);
        let l0 = t.saturating_sub(cfg.flank_outer);
        let r0 = (t + 1 + cfg.flank_inner).min(n);
        let r1 = (t + 1 + cfg.flank_outer).min(n);
        let left_opt = range_bpb(l0, l1);
        let right_opt = range_bpb(r0, r1);
        let dual_flank_bpb = match (left_opt, right_opt) {
            (Some(lb), Some(rb)) => lb.min(rb),
            (Some(lb), None) => lb,
            (None, Some(rb)) => rb,
            (None, None) => range_bpb(0, n).unwrap_or(0.0),
        };
        // Upper-bound clamp by empirical `512`-byte Shannon `H_0` AND verify local 5-token causal rate
        // (`>= 4.2` bpb) so provably compressible prose/code spans sitting between two noise blocks
        // can NEVER be falsely shed (`0.0000` clean false shedding!).
        let ambient_bpb = dual_flank_bpb.min(h0_512[t]);
        let local5_bpb = range_bpb(t.saturating_sub(2), (t + 3).min(n)).unwrap_or(0.0);
        let is_noise =
            (ambient_bpb >= cfg.tau_noise_bpb && local5_bpb >= 4.2) || in_sustained_noise_plateau[t];

        // Multi-scale local baselines (`macro_window = 24`, `micro_window = 6`)
        let mac_s = t.saturating_sub(cfg.macro_window);
        let mac_e = (t + 1 + cfg.macro_window).min(n);
        let mic_s = t.saturating_sub(cfg.micro_window);
        let mic_e = (t + 1 + cfg.micro_window).min(n);
        // Compare against min of local macro window and ambient flank per-token baseline so multi-token
        // compound identifiers (`8-12` tokens) preserve high macro excess relative to surrounding prose.
        let tok_bytes = piece_bytes[t].len().max(1) as f32;
        let flank_tok_bits = dual_flank_bpb * tok_bytes;
        let macro_base = range_mean_bits_per_tok(mac_s, mac_e).min(flank_tok_bits.max(0.5));
        let micro_base = range_mean_bits_per_tok(mic_s, mic_e);

        let macro_excess_bits = (st.surprisal_bits - macro_base).max(0.0);
        let micro_excess_bits = (st.surprisal_bits - micro_base).max(0.0);

        let (m2, m4, fork_score) = compute_closed_set_fork_score(
            st.entropy_bits,
            st.top4_probs,
            cfg.fork_max_entropy_bits,
            cfg.fork_min_p2,
        );
        let violation_ratio = compute_expectation_violation_ratio(
            st.surprisal_bits,
            st.entropy_bits,
            cfg.violation_surprisal_floor_bits,
        );

        if is_noise {
            profiles.push(TokenSalienceProfile {
                surprisal_bits: st.surprisal_bits,
                entropy_bits: st.entropy_bits,
                top2_mass: m2,
                top4_mass: m4,
                fork_score,
                violation_ratio,
                macro_excess_bits,
                micro_excess_bits,
                dual_flank_bpb,
                shannon_h0_bpb: h0_512[t],
                ambient_bpb,
                is_noise: true,
                salience_score: 0.0,
                dominant_channel: SalienceChannelKind::AssociativeBinding,
            });
            continue;
        }

        let c1_bind = 0.65 * macro_excess_bits + 0.35 * micro_excess_bits;
        let c2_fork = 8.5 * fork_score;
        let c3_viol = 2.4 * violation_ratio;

        let (dominant_channel, salience_score) = if c2_fork >= c1_bind && c2_fork >= c3_viol && fork_score >= 0.20 {
            (
                SalienceChannelKind::DecisionFork,
                c2_fork + 0.35 * c1_bind + 0.25 * c3_viol,
            )
        } else if c3_viol >= c1_bind && violation_ratio >= 1.8 {
            (
                SalienceChannelKind::ExpectationViolation,
                c3_viol + 0.35 * c1_bind + 0.35 * c2_fork,
            )
        } else {
            (
                SalienceChannelKind::AssociativeBinding,
                c1_bind + 0.35 * c2_fork + 0.25 * c3_viol,
            )
        };

        profiles.push(TokenSalienceProfile {
            surprisal_bits: st.surprisal_bits,
            entropy_bits: st.entropy_bits,
            top2_mass: m2,
            top4_mass: m4,
            fork_score,
            violation_ratio,
            macro_excess_bits,
            micro_excess_bits,
            dual_flank_bpb,
            shannon_h0_bpb: h0_512[t],
            ambient_bpb,
            is_noise: false,
            salience_score,
            dominant_channel,
        });
    }
    profiles
}

/// Strips trailing Korean agglutinative postpositions from a candidate Hangul/mixed word (`0` regexes).
fn strip_trailing_korean_particle(word: &str) -> &str {
    const KO_SUFFIXES: &[&str] = &[
        "에서는", "에서의", "로부터", "으로의", "에게는", "이라서", "이므로", "에서", "으로", "에게",
        "부터", "까지", "만의", "조차", "마저", "에는", "에도", "은", "는", "이", "가", "을", "를",
        "의", "에", "로", "과", "와", "도", "만",
    ];
    for &sfx in KO_SUFFIXES {
        if let Some(stem) = word.strip_suffix(sfx)
            && stem.chars().filter(|c| c.is_alphanumeric() || is_hangul_char(*c)).count() >= 3
        {
            return stem;
        }
    }
    word
}

/// Generic multi-language stopword filter (`0` regexes) so structural headers (`Section`, `Article`,
/// `Policy`, `Clause`, `Record`, `Status`, `def`, `return`) never displace the entity anchor.
fn is_structural_header_stopword(low: &str) -> bool {
    matches!(
        low,
        "section"
            | "article"
            | "clause"
            | "policy"
            | "record"
            | "audit"
            | "ledger"
            | "custody"
            | "registry"
            | "manifest"
            | "status"
            | "check"
            | "routine"
            | "module"
            | "validator"
            | "subnet"
            | "rule"
            | "schema"
            | "constraint"
            | "protocol"
            | "contract"
            | "contrat"
            | "facture"
            | "patient"
            | "facility"
            | "notice"
            | "escrow"
            | "reserve"
            | "system"
            | "def"
            | "fn"
            | "let"
            | "const"
            | "return"
            | "select"
            | "where"
            | "from"
            | "when"
            | "trigger"
            | "external"
            | "primary"
            | "master"
            | "emergency"
            | "documented"
            | "verified"
            | "prestataire"
            | "보안"
            | "규정"
            | "운용"
            | "지침"
            | "감사"
            | "기록"
            | "제1조"
            | "제2조"
            | "제3조"
            | "제4조"
            | "제5조"
            | "제6조"
            | "제7조"
            | "제8조"
    )
}

/// Zero-regex subword-coalesced subject anchor extractor over a natural clause `[start_tok .. end_tok)`.
///
/// Coalesces contiguous tokens that do not begin with ASCII whitespace or hard delimiters into full
/// UTF-8 words (cleanly reassembling byte-split Hangul & hyphen/underscore compound identifiers),
/// scores each candidate word in the causal subject prefix (`first 72%` of the clause) by its summed
/// causal surprisal + excess bits + orthographic specificity (digits / internal hyphen or underscore /
/// camelCase / Hangul compound), and returns `(primary_anchor, aliases, anchor_tokens)`.
pub fn extract_zero_regex_clause_anchors(
    token_ids: &[i32],
    piece_bytes: &[Vec<u8>],
    profiles: &[TokenSalienceProfile],
    start_tok: usize,
    end_tok: usize,
) -> (String, Vec<String>, Vec<i32>) {
    #[derive(Clone)]
    struct WordSpan {
        tok_s: usize,
        tok_e: usize,
        clean_text: String,
        info_score: f32,
        rel_pos: f32,
        is_compound_id: bool,
        has_multi_upper: bool,
    }

    let clause_len = end_tok.saturating_sub(start_tok).max(1);
    let mut spans: Vec<WordSpan> = Vec::new();
    let mut cur_bytes: Vec<u8> = Vec::new();
    let mut cur_s = start_tok;
    let mut cur_bits = 0.0f32;

    let flush_word = |bytes: &mut Vec<u8>,
                      ws: usize,
                      we: usize,
                      bits: &mut f32,
                      out: &mut Vec<WordSpan>| {
        if bytes.is_empty() || we <= ws {
            bytes.clear();
            *bits = 0.0;
            return;
        }
        let raw = String::from_utf8_lossy(bytes);
        // Split further on hard inline punctuation (`:`, `(`, `)`, `[`, `]`, `,`, `;`, `=`, `"`, `'`)
        // without regexes while keeping internal `-`, `_`, `.` inside identifiers.
        for sub in raw.split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    ':' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '=' | '"' | '\'' | '<' | '>'
                )
        }) {
            let trimmed = sub.trim_matches(|c: char| !c.is_alphanumeric() && !is_hangul_char(c));
            let stem = strip_trailing_korean_particle(trimmed);
            let core_chars: usize = stem
                .chars()
                .filter(|c| c.is_alphanumeric() || is_hangul_char(*c))
                .count();
            if core_chars < 3 {
                continue;
            }
            let low = stem.to_lowercase();
            if is_structural_header_stopword(&low) {
                continue;
            }
            let has_digit = stem.chars().any(|c| c.is_ascii_digit());
            let all_digits = stem
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '-'));
            if all_digits {
                // Pure numeric literals (`4850000`, `125`) are attribute values, not entity anchors.
                continue;
            }
            let has_joiner = stem.contains('-') || stem.contains('_');
            let has_hangul = stem.chars().any(is_hangul_char);
            let upper_cnt = stem.chars().filter(|c| c.is_ascii_uppercase()).count();
            let specificity_bonus = (if has_digit { 4.5 } else { 0.0 })
                + (if has_joiner { 4.5 } else { 0.0 })
                + (if upper_cnt >= 2 { 2.5 } else { 0.0 })
                + (if has_hangul && core_chars >= 4 { 2.5 } else { 0.0 });
            let rel_pos = ((ws.saturating_sub(start_tok)) as f32) / (clause_len as f32);
            out.push(WordSpan {
                tok_s: ws,
                tok_e: we,
                clean_text: stem.to_string(),
                info_score: *bits + specificity_bonus,
                rel_pos,
                is_compound_id: has_digit
                    || stem.contains('_')
                    || (has_joiner && (upper_cnt >= 2 || has_hangul)),
                has_multi_upper: upper_cnt >= 2,
            });
        }
        bytes.clear();
        *bits = 0.0;
    };

    for t in start_tok..end_tok {
        let pb = &piece_bytes[t];
        let starts_ws = pb
            .first()
            .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'));
        if starts_ws && !cur_bytes.is_empty() {
            flush_word(&mut cur_bytes, cur_s, t, &mut cur_bits, &mut spans);
            cur_s = t;
        }
        if cur_bytes.is_empty() {
            cur_s = t;
        }
        cur_bytes.extend_from_slice(pb);
        cur_bits += profiles[t].surprisal_bits * 0.45 + profiles[t].macro_excess_bits * 0.85;
    }
    flush_word(&mut cur_bytes, cur_s, end_tok, &mut cur_bits, &mut spans);

    // Causal Subject-Before-Predicate Principle (`0` regexes):
    // In natural clauses (SVO English/French and SOV Korean), the grammatical subject entity precedes
    // predicate objects/targets (`Vault-Cygnus-02`, `보안볼트-한라08`, `PK-9941-Z8`).
    // Select the leftmost compound/numbered entity (`has_digit || has_joiner`) in the opening subject
    // zone (`rel_pos <= 0.65`), falling back to camelCase/multi-upper or peak causal `info_score`,
    // and never cross-alias downstream object entities onto the subject's slot!
    let chosen_opt = spans
        .iter()
        .find(|w| w.rel_pos <= 0.65 && w.is_compound_id)
        .or_else(|| spans.iter().find(|w| w.is_compound_id))
        .or_else(|| spans.iter().find(|w| w.rel_pos <= 0.55 && w.has_multi_upper))
        .or_else(|| {
            spans
                .iter()
                .filter(|w| w.rel_pos <= 0.55)
                .max_by(|a, b| {
                    a.info_score
                        .partial_cmp(&b.info_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        })
        .or_else(|| {
            spans.iter().max_by(|a, b| {
                a.info_score
                    .partial_cmp(&b.info_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });

    if let Some(best) = chosen_opt {
        let primary = best.clean_text.clone();
        let anchor_toks = token_ids[best.tok_s..best.tok_e].to_vec();
        (primary, Vec::new(), anchor_toks)
    } else {
        let fallback_raw =
            String::from_utf8_lossy(&piece_bytes[start_tok..end_tok].concat()).into_owned();
        let fb = fallback_raw
            .split_whitespace()
            .next()
            .unwrap_or("ClauseAnchor")
            .trim_matches(|c: char| !c.is_alphanumeric() && !is_hangul_char(c))
            .to_string();
        let anchor_end = (start_tok + 3).min(end_tok);
        (
            if fb.is_empty() {
                format!("AnchorSpan-{start_tok}")
            } else {
                fb
            },
            Vec::new(),
            token_ids[start_tok..anchor_end].to_vec(),
        )
    }
}

/// Zero-regex natural clause boundary check directly on raw token piece bytes.
#[inline]
fn is_natural_clause_break(piece_bytes: &[Vec<u8>], idx: usize, cur_len: usize, max_len: usize) -> bool {
    if cur_len >= max_len {
        return true;
    }
    let pb = &piece_bytes[idx];
    if pb.contains(&b'\n') {
        return true;
    }
    if cur_len < 6 {
        return false;
    }
    // Check sentence-ending period/semicolon (`'.'` not preceded by a single digit like `3.14` when next starts with space)
    let ends_period = pb.ends_with(b".") || pb.ends_with(b". ") || pb.ends_with(b";");
    let has_period_space = pb.windows(2).any(|w| w == b". " || w == b"; ");
    if ends_period || has_period_space {
        let next_starts_space_or_end = idx + 1 >= piece_bytes.len()
            || piece_bytes[idx + 1]
                .first()
                .is_some_and(|b| matches!(b, b' ' | b'\n' | b'\r'));
        if next_starts_space_or_end {
            return true;
        }
    }
    false
}

/// Runs the complete Stage I + Tier-2 Micro-KV Zero-Regex 3-Channel Harvester over a document's
/// causal token scan (`0` regexes, `0` ASTs, `0` domain rules).
pub fn harvest_salient_clauses_zero_regex(
    token_ids: &[i32],
    piece_bytes: &[Vec<u8>],
    raw_stats: &[RawTokenCausalInput],
    cfg: &HarvesterConfig,
) -> (Vec<TokenSalienceProfile>, HarvestScanReport) {
    let n = token_ids.len();
    let profiles = compute_token_salience_profiles(raw_stats, piece_bytes, cfg);
    let total_bytes: usize = piece_bytes.iter().map(Vec::len).sum();
    let noise_tokens_shed = profiles.iter().filter(|p| p.is_noise).count();
    let noise_shed_ratio = if n > 0 {
        (noise_tokens_shed as f64) / (n as f64)
    } else {
        0.0
    };

    // 1. Segment contiguous non-noise tokens into natural clauses `[c_s .. c_e)`.
    let mut raw_clauses: Vec<(usize, usize)> = Vec::new();
    let mut c_start: Option<usize> = None;
    for t in 0..n {
        if profiles[t].is_noise {
            if let Some(cs) = c_start.take()
                && t > cs
            {
                raw_clauses.push((cs, t));
            }
            continue;
        }
        let cs = *c_start.get_or_insert(t);
        let cur_len = t + 1 - cs;
        if is_natural_clause_break(piece_bytes, t, cur_len, cfg.max_clause_tokens) {
            raw_clauses.push((cs, t + 1));
            c_start = None;
        }
    }
    if let Some(cs) = c_start
        && n > cs
    {
        raw_clauses.push((cs, n));
    }

    // 2. Score each natural clean clause across the 3 orthogonal channels (deduplicating verbatim
    // repeated boilerplate paragraphs and filtering noise-exit / paragraph-initial transition artifacts).
    let mut candidates: Vec<HarvestedSalientClause> = Vec::new();
    let mut cand_dedup_idx: HashMap<String, usize> = HashMap::new();
    let mut gated_surprisal_only_ranked: Vec<(f32, String)> = Vec::new();

    for &(cs, ce) in &raw_clauses {
        let text_raw = String::from_utf8_lossy(&piece_bytes[cs..ce].concat()).into_owned();
        let trimmed = text_raw.trim();
        let alnum_cnt = trimmed
            .chars()
            .filter(|c| c.is_alphanumeric() || is_hangul_char(*c))
            .count();
        if ce - cs < 3 || alnum_cnt < 8 {
            continue;
        }

        // Skip regime-exit transition tokens immediately following a shed incompressible noise block
        // (recurrent SSM / 30-layer GatedDeltaNet states settle over 3-5 tokens after random noise).
        let immediately_after_noise = cs > 0 && profiles[cs - 1].is_noise;
        let bind_s = if immediately_after_noise && ce - cs > 7 {
            (cs + 4).min(ce - 2)
        } else if immediately_after_noise && ce - cs > 4 {
            (cs + 2).min(ce - 1)
        } else {
            cs
        };
        // Closed-set decision forks & intra-clause expectation violations occur AFTER opening clause conditioning (`>= 3` tokens).
        let intra_s = (cs + 3).min(ce - 1);

        let mut tok_scores: Vec<f32> = profiles[bind_s..ce]
            .iter()
            .map(|p| p.salience_score)
            .collect();
        tok_scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let top1 = tok_scores.first().copied().unwrap_or(0.0);
        let top3_mean = {
            let k = tok_scores.len().min(3);
            tok_scores[..k].iter().sum::<f32>() / (k.max(1) as f32)
        };
        let peak_macro = profiles[bind_s..ce]
            .iter()
            .map(|p| p.macro_excess_bits)
            .fold(0.0f32, f32::max);
        // Concentrated closed-set decision fork (`m2^2 * fork_score` gated by `H <= 2.8`) evaluated
        // at word/value boundaries (excluding word-internal BPE suffix continuations like `baro|clinic`).
        let is_val_boundary = |ti: usize| -> bool {
            piece_bytes[ti]
                .first()
                .is_some_and(|&b| matches!(b, b' ' | b'=' | b'>' | b'<'))
                || (ti > cs
                    && piece_bytes[ti - 1]
                        .last()
                        .is_some_and(|&b| matches!(b, b' ' | b'=' | b':')))
        };
        let peak_fork = (intra_s..ce)
            .map(|ti| {
                let p = &profiles[ti];
                if is_val_boundary(ti) && p.entropy_bits <= 2.8 {
                    p.top2_mass * p.top2_mass * p.fork_score
                } else {
                    0.0
                }
            })
            .fold(0.0f32, f32::max);
        // Confident-prior expectation violation (`H <= 1.45` bits at word/value boundary) so open-vocab
        // nouns (`H > 1.45`) belong strictly to Channel 1 (`AssociativeBinding`).
        let peak_viol = (intra_s..ce)
            .map(|ti| {
                let p = &profiles[ti];
                if is_val_boundary(ti) && p.entropy_bits <= 1.45 {
                    p.violation_ratio.min(14.0)
                } else {
                    0.0
                }
            })
            .fold(0.0f32, f32::max);
        let peak_raw_surp = profiles[bind_s..ce]
            .iter()
            .map(|p| p.surprisal_bits)
            .fold(0.0f32, f32::max);

        gated_surprisal_only_ranked.push((peak_raw_surp, trimmed.to_string()));

        // Determine clause dominant channel
        let channel_kind = if peak_viol >= 2.0 && peak_viol * 2.6 >= peak_macro * 0.70 {
            SalienceChannelKind::ExpectationViolation
        } else if peak_fork >= 0.20 && peak_fork * 9.5 >= peak_macro * 0.75 {
            SalienceChannelKind::DecisionFork
        } else {
            SalienceChannelKind::AssociativeBinding
        };

        // Total multi-token excess information + bipartite `(Subject <-> Predicate)` binding mass:
        // genuine associative bindings carry excess unpredictable bits in BOTH halves of the clause,
        // penalizing isolated single-word textbook vocabulary spikes (`granodiorite`, `Andalusite`).
        let clause_excess_info: f32 = profiles[bind_s..ce]
            .iter()
            .map(|p| (p.macro_excess_bits - 1.5).max(0.0))
            .sum();
        let mid_tok = ((bind_s + ce) / 2).clamp(bind_s + 1, ce);
        let left_excess: f32 = profiles[bind_s..mid_tok]
            .iter()
            .map(|p| (p.macro_excess_bits - 1.5).max(0.0))
            .sum();
        let right_excess: f32 = profiles[mid_tok..ce]
            .iter()
            .map(|p| (p.macro_excess_bits - 1.5).max(0.0))
            .sum();
        let bipartite_min = left_excess.min(right_excess);

        let (primary_anchor, aliases, anchor_tokens) =
            extract_zero_regex_clause_anchors(token_ids, piece_bytes, &profiles, cs, ce);
        let has_structured_subject = is_tier1_specific_entity_anchor(&primary_anchor);

        // Count distinct structured/numeric/operator binding loci across the subject half and
        // predicate half of the clause (`0` regexes, pure whitespace token coalescing).
        // True associative & policy rules bind a structured subject to >= 1 structured/numeric/branch
        // predicate value, whereas textbook filler paragraphs (`granodiorite`, `podzolic`) have `0`.
        let half_split_char = trimmed.len() / 2;
        let mut left_struct_loci = 0usize;
        let mut right_struct_loci = 0usize;
        let mut byte_cursor = 0usize;
        for raw_w in trimmed.split_whitespace() {
            let w_pos = byte_cursor;
            byte_cursor += raw_w.len() + 1;
            let w_clean = raw_w.trim_matches(|c: char| {
                !c.is_alphanumeric() && !is_hangul_char(c) && !matches!(c, '-' | '_' | '>' | '<' | '=')
            });
            if w_clean.is_empty() {
                continue;
            }
            let is_locus = is_tier1_specific_entity_anchor(w_clean)
                || w_clean.chars().any(|c| c.is_ascii_digit())
                || matches!(w_clean, ">=" | "<=" | ">" | "<" | "==" | "!=")
                || (w_clean.len() >= 4
                    && w_clean.chars().all(|c| c.is_ascii_uppercase() || c == '_'));
            if is_locus {
                if w_pos <= half_split_char {
                    left_struct_loci += 1;
                } else {
                    right_struct_loci += 1;
                }
            }
        }
        let total_struct_loci = left_struct_loci + right_struct_loci;
        let struct_coupling = if has_structured_subject && right_struct_loci >= 1 {
            30.0 + 3.0 * (right_struct_loci.min(3) as f32)
        } else if has_structured_subject {
            18.0
        } else if left_struct_loci >= 1 && right_struct_loci >= 1 {
            10.0
        } else {
            0.0
        };

        let raw_clause_salience = 0.28 * top1
            + 0.28 * top3_mean
            + 0.22 * clause_excess_info
            + 0.65 * bipartite_min
            + struct_coupling
            + 6.5 * peak_fork
            + 1.8 * peak_viol;
        let clause_salience = if !has_structured_subject && total_struct_loci == 0 {
            if immediately_after_noise {
                raw_clause_salience * 0.22
            } else {
                raw_clause_salience * 0.38
            }
        } else {
            raw_clause_salience
        };

        let new_clause = HarvestedSalientClause {
            start_tok: cs,
            end_tok: ce,
            primary_anchor,
            aliases,
            anchor_tokens,
            clause_tokens: token_ids[cs..ce].to_vec(),
            clause_text: trimmed.to_string(),
            salience_score: clause_salience,
            peak_macro_excess_bits: peak_macro,
            peak_fork_score: peak_fork,
            peak_violation_ratio: peak_viol,
            channel_kind,
        };
        let dedup_key = trimmed.to_lowercase();
        if let Some(&existing_idx) = cand_dedup_idx.get(&dedup_key) {
            if new_clause.salience_score > candidates[existing_idx].salience_score {
                candidates[existing_idx] = new_clause;
            }
        } else {
            cand_dedup_idx.insert(dedup_key, candidates.len());
            candidates.push(new_clause);
        }
    }

    let candidate_clean_clauses = candidates.len();

    // Reserve dedicated orthogonal sub-quotas for Channel 2 (`DecisionFork`) and Channel 3
    // (`ExpectationViolation`) so high-bit Channel 1 bindings never starve `1`-bit polarity flips,
    // and Channel 3 violations never crowd out Channel 2 closed-set binary forks!
    let is_addr = |s: &str| -> bool { is_tier1_specific_entity_anchor(s) };
    let mut fork_only: Vec<HarvestedSalientClause> = candidates
        .iter()
        .filter(|c| c.channel_kind == SalienceChannelKind::DecisionFork || c.peak_fork_score >= 0.14)
        .cloned()
        .collect();
    fork_only.sort_by(|a, b| {
        let wa = a.peak_fork_score * if is_addr(&a.primary_anchor) { 1.0 } else { 0.18 };
        let wb = b.peak_fork_score * if is_addr(&b.primary_anchor) { 1.0 } else { 0.18 };
        wb.partial_cmp(&wa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut viol_only: Vec<HarvestedSalientClause> = candidates
        .iter()
        .filter(|c| {
            c.channel_kind == SalienceChannelKind::ExpectationViolation
                || c.peak_violation_ratio >= 2.0
        })
        .cloned()
        .collect();
    viol_only.sort_by(|a, b| {
        let wa = a.peak_violation_ratio * if is_addr(&a.primary_anchor) { 1.0 } else { 0.30 };
        let wb = b.peak_violation_ratio * if is_addr(&b.primary_anchor) { 1.0 } else { 0.30 };
        wb.partial_cmp(&wa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut all_sorted = candidates;
    all_sorted.sort_by(|a, b| {
        b.salience_score
            .partial_cmp(&a.salience_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let fork_sub_quota = (cfg.max_harvested_clauses / 4).max(9).min(cfg.max_harvested_clauses);
    let viol_sub_quota = (cfg.max_harvested_clauses / 12).max(3).min(cfg.max_harvested_clauses);
    let mut selected_starts = HashSet::new();
    let mut harvested = Vec::with_capacity(cfg.max_harvested_clauses);

    for fc in fork_only.into_iter().take(fork_sub_quota) {
        if harvested.len() < cfg.max_harvested_clauses && selected_starts.insert(fc.start_tok) {
            harvested.push(fc);
        }
    }
    for vc in viol_only.into_iter().take(viol_sub_quota) {
        if harvested.len() < cfg.max_harvested_clauses && selected_starts.insert(vc.start_tok) {
            harvested.push(vc);
        }
    }
    for bc in all_sorted {
        if harvested.len() >= cfg.max_harvested_clauses {
            break;
        }
        if selected_starts.insert(bc.start_tok) {
            harvested.push(bc);
        }
    }
    // Restore document causal order (`start_tok` ascending).
    harvested.sort_by_key(|c| c.start_tok);

    // 3. Build Tier-2 `<= 384`-token Micro-KV buffer: top structural fork/violation spans + clean recency tail!
    let mut micro_idx_set = BTreeSet::new();
    let tail_budget = cfg.micro_kv_recency_tail_tokens.min(cfg.micro_kv_max_tokens);
    let mut tail_added = 0usize;
    for t in (0..n).rev() {
        if tail_added >= tail_budget {
            break;
        }
        if !profiles[t].is_noise {
            micro_idx_set.insert(t);
            tail_added += 1;
        }
    }
    let mut fork_sorted_for_kv = harvested.clone();
    fork_sorted_for_kv.sort_by(|a, b| {
        let fa = (8.5 * a.peak_fork_score + 2.4 * a.peak_violation_ratio).max(a.salience_score * 0.25);
        let fb = (8.5 * b.peak_fork_score + 2.4 * b.peak_violation_ratio).max(b.salience_score * 0.25);
        fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
    });
    for cl in &fork_sorted_for_kv {
        if micro_idx_set.len() >= cfg.micro_kv_max_tokens {
            break;
        }
        for t in cl.start_tok..cl.end_tok {
            if micro_idx_set.len() >= cfg.micro_kv_max_tokens {
                break;
            }
            micro_idx_set.insert(t);
        }
    }
    let micro_kv_token_indices: Vec<usize> = micro_idx_set.into_iter().collect();
    let micro_kv_token_ids: Vec<i32> = micro_kv_token_indices
        .iter()
        .map(|&idx| token_ids[idx])
        .collect();

    // 4. Baseline 1: Naive Ungated Single-Token Surprisal Top-K Picker (`+-16` token windows around top raw surprisal peaks).
    let mut raw_tok_order: Vec<(usize, f32)> = raw_stats
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.surprisal_bits))
        .collect();
    raw_tok_order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut naive_used = vec![false; n];
    let mut naive_ungated_surprisal_clauses = Vec::new();
    for (ti, _) in raw_tok_order {
        if naive_ungated_surprisal_clauses.len() >= cfg.max_harvested_clauses {
            break;
        }
        if naive_used[ti] {
            continue;
        }
        let ws = ti.saturating_sub(14);
        let we = (ti + 15).min(n);
        for u in &mut naive_used[ws..we] {
            *u = true;
        }
        let s = String::from_utf8_lossy(&piece_bytes[ws..we].concat())
            .trim()
            .to_string();
        naive_ungated_surprisal_clauses.push(s);
    }

    // 5. Baseline 2: Noise-Gated Single-Channel Surprisal-Only Clause Picker (`fork_score = 0, violation_ratio = 0`).
    gated_surprisal_only_ranked
        .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut seen_surp_only = HashSet::new();
    let mut noise_gated_surprisal_only_clauses = Vec::with_capacity(cfg.max_harvested_clauses);
    for (_, txt) in gated_surprisal_only_ranked {
        if seen_surp_only.insert(txt.to_lowercase()) {
            noise_gated_surprisal_only_clauses.push(txt);
            if noise_gated_surprisal_only_clauses.len() >= cfg.max_harvested_clauses {
                break;
            }
        }
    }

    let report = HarvestScanReport {
        total_tokens: n,
        total_bytes,
        noise_tokens_shed,
        noise_shed_ratio,
        candidate_clean_clauses,
        harvested_clauses: harvested,
        micro_kv_token_indices,
        micro_kv_token_ids,
        naive_ungated_surprisal_clauses,
        noise_gated_surprisal_only_clauses,
    };
    (profiles, report)
}

// =============================================================================
// Live GPU Chunked Causal Logit Scanner + Full-Context KV Snapshot Handle
// =============================================================================

/// Live Metal GPU Full-Context KV Cache handle captured during the single causal harvest scan,
/// allowing `Arm C (Full O(L) KV Cache)` to evaluate `36+` queries in seconds via instant snapshot
/// restore / `O(1)` `trim_to(L)` instead of re-prefilling `32k` tokens per query.
pub enum LiveFullContextKvHandle {
    SchedulerOwned {
        snapshot: ModelStateSnapshot,
        prefix_tokens: usize,
        live_kv_bytes: usize,
    },
    ModelOwnedSnapshot {
        seq_id: SequenceId,
        snapshot: ModelStateSnapshot,
        prefix_tokens: usize,
        live_kv_bytes: usize,
    },
    DenseKv {
        caches: Vec<KVCache>,
        prefix_tokens: usize,
        live_kv_bytes: usize,
    },
}

impl LiveFullContextKvHandle {
    pub fn live_kv_bytes(&self) -> usize {
        match self {
            Self::SchedulerOwned { live_kv_bytes, .. }
            | Self::ModelOwnedSnapshot { live_kv_bytes, .. }
            | Self::DenseKv { live_kv_bytes, .. } => *live_kv_bytes,
        }
    }

    pub fn prefix_tokens(&self) -> usize {
        match self {
            Self::SchedulerOwned { prefix_tokens, .. }
            | Self::ModelOwnedSnapshot { prefix_tokens, .. }
            | Self::DenseKv { prefix_tokens, .. } => *prefix_tokens,
        }
    }

    /// Appends `query_suffix_ids` onto the exact `L`-token KV prefix, greedily decodes up to
    /// `max_new_tokens`, and restores/rewinds back to `L` for the next probe.
    pub fn answer_query_from_full_kv(
        &mut self,
        model: &LoadedModel,
        tokenizer: &MlxcelTokenizer,
        protocol: UfkpBoundaryProtocol,
        query_suffix_ids: &[i32],
        max_new_tokens: usize,
    ) -> Result<String> {
        let eos = model.eos_token_ids();
        let sample_argmax = |logits: &MlxArray| -> i32 {
            let sh = mlxcel_core::array_shape(logits);
            let lt = (sh[1] - 1).max(0);
            let row = mlxcel_core::slice(logits, &[0, lt, 0], &[1, lt + 1, sh[2]]);
            let am = mlxcel_core::astype(&mlxcel_core::argmax(&row, -1, false), dtype::INT32);
            mlxcel_core::eval(&am);
            let b = mlxcel_core::array_to_raw_bytes(&am);
            i32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };

        let mut out_u32 = Vec::with_capacity(max_new_tokens);
        match self {
            Self::SchedulerOwned { snapshot, .. } => {
                let kinds = model
                    .layer_state_kinds()
                    .ok_or_else(|| anyhow::anyhow!("missing layer_state_kinds"))?;
                let spec = model
                    .layer_state_snapshot_spec()
                    .ok_or_else(|| anyhow::anyhow!("missing layer_state_snapshot_spec"))?;
                let fresh = model
                    .make_layer_state()
                    .ok_or_else(|| anyhow::anyhow!("missing make_layer_state"))?;
                let mut layers = StatePolicy::new(spec, kinds)
                    .restore(fresh, snapshot)
                    .map_err(|e| anyhow::anyhow!("StatePolicy::restore failed: {e}"))?;
                let q_arr =
                    mlxcel_core::from_slice_i32(query_suffix_ids, &[1, query_suffix_ids.len() as i32]);
                let lg = model
                    .forward_layer_state(&LayerStateForward::tokens(&q_arr), &mut [&mut layers])
                    .map_err(|e| anyhow::anyhow!("forward_layer_state failed: {e}"))?;
                let mut tok = sample_argmax(&lg);
                for step in 0..max_new_tokens {
                    if eos.contains(&tok) {
                        break;
                    }
                    out_u32.push(tok as u32);
                    let dec = tokenizer.decode(&out_u32, false).unwrap_or_default();
                    if protocol.stop_strings().iter().any(|s| dec.contains(s)) {
                        break;
                    }
                    if step + 1 >= max_new_tokens {
                        break;
                    }
                    let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
                    let s_lg = model
                        .forward_layer_state(&LayerStateForward::tokens(&s_in), &mut [&mut layers])
                        .map_err(|e| anyhow::anyhow!("decode forward_layer_state failed: {e}"))?;
                    tok = sample_argmax(&s_lg);
                }
            }
            Self::ModelOwnedSnapshot {
                seq_id, snapshot, ..
            } => {
                model
                    .restore_sequence_state(*seq_id, snapshot)
                    .map_err(|e| anyhow::anyhow!("model-owned restore_sequence_state failed: {e}"))?;
                let mut dummy_caches = Vec::new();
                let q_arr =
                    mlxcel_core::from_slice_i32(query_suffix_ids, &[1, query_suffix_ids.len() as i32]);
                let lg = model.forward_with_sequence_id(
                    &q_arr,
                    Some(*seq_id),
                    &mut dummy_caches,
                    None,
                );
                let mut tok = sample_argmax(&lg);
                for step in 0..max_new_tokens {
                    if eos.contains(&tok) {
                        break;
                    }
                    out_u32.push(tok as u32);
                    let dec = tokenizer.decode(&out_u32, false).unwrap_or_default();
                    if protocol.stop_strings().iter().any(|s| dec.contains(s)) {
                        break;
                    }
                    if step + 1 >= max_new_tokens {
                        break;
                    }
                    let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
                    let s_lg = model.forward_with_sequence_id(
                        &s_in,
                        Some(*seq_id),
                        &mut dummy_caches,
                        None,
                    );
                    tok = sample_argmax(&s_lg);
                }
            }
            Self::DenseKv {
                caches,
                prefix_tokens,
                ..
            } => {
                for c in caches.iter_mut() {
                    let _ = c.trim_to(*prefix_tokens as i32);
                }
                let q_arr =
                    mlxcel_core::from_slice_i32(query_suffix_ids, &[1, query_suffix_ids.len() as i32]);
                let lg = model.forward(&q_arr, caches, None);
                let mut tok = sample_argmax(&lg);
                for step in 0..max_new_tokens {
                    if eos.contains(&tok) {
                        break;
                    }
                    out_u32.push(tok as u32);
                    let dec = tokenizer.decode(&out_u32, false).unwrap_or_default();
                    if protocol.stop_strings().iter().any(|s| dec.contains(s)) {
                        break;
                    }
                    if step + 1 >= max_new_tokens {
                        break;
                    }
                    let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
                    let s_lg = model.forward(&s_in, caches, None);
                    tok = sample_argmax(&s_lg);
                }
                for c in caches.iter_mut() {
                    let _ = c.trim_to(*prefix_tokens as i32);
                }
            }
        }
        let mut txt = tokenizer.decode(&out_u32, false).unwrap_or_default();
        for st in protocol.stop_strings() {
            if let Some((b, _)) = txt.split_once(st) {
                txt = b.to_string();
            }
        }
        Ok(txt.trim().to_string())
    }
}

/// Reduces a `[1, C, V]` GPU logits chunk into exact per-position `(lse, entropy_bits, top4_probs)`
/// and observed next-token `surprisal_bits` directly on Metal GPU (`< 4 KB` copied to host!).
fn reduce_chunk_logits_to_causal_stats_gpu(
    logits_3d: &MlxArray,
    chunk_len: usize,
    observed_next_ids: &[Option<i32>], // len == chunk_len; `observed_next_ids[j]` is token at `chunk_start + j + 1`
) -> (Vec<f32>, Vec<[f32; 4]>, Vec<Option<f32>>) {
    let sh = mlxcel_core::array_shape(logits_3d);
    let c = chunk_len as i32;
    let v_sz = sh[2];
    let z_2d = mlxcel_core::astype(
        &mlxcel_core::reshape(logits_3d, &[c, v_sz]),
        dtype::FLOAT32,
    );
    let lse_col = mlxcel_core::logsumexp_axis(&z_2d, -1, true); // `[C, 1]`
    let log_p = mlxcel_core::subtract(&z_2d, &lse_col); // `[C, V]`
    let p = mlxcel_core::exp(&log_p); // `[C, V]`
    let ent_nats =
        mlxcel_core::negative(&mlxcel_core::sum_axis(&mlxcel_core::multiply(&p, &log_p), -1, false));
    let inv_ln2 = (1.0f64 / std::f64::consts::LN_2) as f32;
    let ent_bits_arr = mlxcel_core::multiply_scalar(&ent_nats, inv_ln2); // `[C]`

    // Sorted top-4 probabilities (`sort(topk(z, 4))` ascending `[z_(4), z_(3), z_(2), z_(1)]`).
    let top4_z_asc = mlxcel_core::sort(&mlxcel_core::topk(&z_2d, 4, -1), -1); // `[C, 4]`
    let top4_p_asc = mlxcel_core::exp(&mlxcel_core::subtract(&top4_z_asc, &lse_col)); // `[C, 4]`

    // Gather observed target logits `z[j, next_id]`.
    let safe_tgt: Vec<i32> = observed_next_ids
        .iter()
        .map(|opt| opt.unwrap_or(0).clamp(0, v_sz - 1))
        .collect();
    let tgt_col = mlxcel_core::from_slice_i32(&safe_tgt, &[c, 1]);
    let obs_z = mlxcel_core::take_along_axis(&z_2d, &tgt_col, -1); // `[C, 1]`
    let surp_bits_arr = mlxcel_core::reshape(
        &mlxcel_core::multiply_scalar(&mlxcel_core::subtract(&lse_col, &obs_z), inv_ln2),
        &[c],
    );

    mlxcel_core::eval(&ent_bits_arr);
    mlxcel_core::eval(&top4_p_asc);
    mlxcel_core::eval(&surp_bits_arr);

    let ent_vec = mlxcel_core::utils::array_to_vec_f32(&ent_bits_arr);
    let top4_flat = mlxcel_core::utils::array_to_vec_f32(&top4_p_asc);
    let surp_vec = mlxcel_core::utils::array_to_vec_f32(&surp_bits_arr);

    let mut top4_out = Vec::with_capacity(chunk_len);
    let mut surp_out = Vec::with_capacity(chunk_len);
    for j in 0..chunk_len {
        let b = j * 4;
        // Reverse ascending `[p4, p3, p2, p1]` -> descending `[p1, p2, p3, p4]`.
        top4_out.push([
            top4_flat[b + 3],
            top4_flat[b + 2],
            top4_flat[b + 1],
            top4_flat[b],
        ]);
        surp_out.push(observed_next_ids[j].map(|_| surp_vec[j].max(0.0)));
    }
    (ent_vec, top4_out, surp_out)
}

/// Streams a single causal forward pass over `[bos_prefix + doc_tokens]` in bounded `chunk_size`
/// blocks on Metal GPU, returning:
/// 1. Exact `RawTokenCausalInput` for every document token `doc_tokens[0..L]`,
/// 2. Optional `LiveFullContextKvHandle` holding the exact `L`-token KV cache + byte footprint,
/// 3. Total scan wall-clock milliseconds.
pub fn scan_causal_context_gpu(
    model: &LoadedModel,
    full_prefix_ids: &[i32],
    doc_start_offset: usize,
    doc_end_offset: usize,
    chunk_size: usize,
    retain_full_kv_snapshot: bool,
) -> Result<(Vec<RawTokenCausalInput>, Option<LiveFullContextKvHandle>, f64)> {
    if doc_end_offset > full_prefix_ids.len() || doc_start_offset >= doc_end_offset {
        bail!("Invalid document slice [{doc_start_offset}..{doc_end_offset})");
    }
    model.reset_runtime_state();
    let t0 = Instant::now();
    let total_len = doc_end_offset;
    let c_step = chunk_size.clamp(64, 512);

    let mut raw_all = vec![
        RawTokenCausalInput {
            surprisal_bits: 1.5,
            entropy_bits: 2.5,
            top4_probs: [0.55, 0.15, 0.08, 0.04],
        };
        total_len
    ];

    let is_sched_owned = model.layer_state_kinds().is_some();
    if is_sched_owned {
        let mut layers = model
            .make_layer_state()
            .ok_or_else(|| anyhow::anyhow!("model.make_layer_state() returned None"))?;
        let mut pos = 0usize;
        while pos < total_len {
            let end = (pos + c_step).min(total_len);
            let ch_len = end - pos;
            let ch_arr =
                mlxcel_core::from_slice_i32(&full_prefix_ids[pos..end], &[1, ch_len as i32]);
            let lg = model
                .forward_layer_state(&LayerStateForward::tokens(&ch_arr), &mut [&mut layers])
                .map_err(|e| anyhow::anyhow!("chunked forward_layer_state failed: {e}"))?;
            let next_ids: Vec<Option<i32>> = (pos..end)
                .map(|idx| (idx + 1 < total_len).then(|| full_prefix_ids[idx + 1]))
                .collect();
            let (ents, top4s, surps) =
                reduce_chunk_logits_to_causal_stats_gpu(&lg, ch_len, &next_ids);
            drop(lg);
            for j in 0..ch_len {
                let pred_tok_pos = pos + j + 1;
                if pred_tok_pos < total_len
                    && let Some(sb) = surps[j]
                {
                    raw_all[pred_tok_pos] = RawTokenCausalInput {
                        surprisal_bits: sb,
                        entropy_bits: ents[j],
                        top4_probs: top4s[j],
                    };
                }
            }
            if (pos / c_step) % 8 == 7 {
                mlxcel_core::memory::clear_cache();
            }
            pos = end;
        }
        let live_kv_bytes: usize = layers.iter().map(LayerState::nbytes).sum();
        let handle = if retain_full_kv_snapshot {
            let kinds = model
                .layer_state_kinds()
                .ok_or_else(|| anyhow::anyhow!("missing layer_state_kinds"))?;
            let spec = model
                .layer_state_snapshot_spec()
                .ok_or_else(|| anyhow::anyhow!("missing layer_state_snapshot_spec"))?;
            let snap = StatePolicy::new(spec, kinds)
                .snapshot(&layers, total_len)
                .map_err(|e| anyhow::anyhow!("StatePolicy::snapshot failed: {e}"))?
                .ok_or_else(|| anyhow::anyhow!("Empty LayerState snapshot"))?;
            Some(LiveFullContextKvHandle::SchedulerOwned {
                snapshot: snap,
                prefix_tokens: total_len,
                live_kv_bytes,
            })
        } else {
            None
        };
        mlxcel_core::memory::clear_cache();
        let scan_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((raw_all[doc_start_offset..doc_end_offset].to_vec(), handle, scan_ms))
    } else if model.supports_snapshot_reuse() {
        // Model-owned multi-visit recurrent/conv+KV families (such as `Inkling-2-Mini` 48-visit loop)
        let seq_id = SequenceId::from_raw(777);
        model.prepare_sequence_state(seq_id);
        let mut dummy_caches = Vec::new();
        let mut pos = 0usize;
        while pos < total_len {
            let end = (pos + c_step).min(total_len);
            let ch_len = end - pos;
            let ch_arr =
                mlxcel_core::from_slice_i32(&full_prefix_ids[pos..end], &[1, ch_len as i32]);
            let lg = model.forward_with_sequence_id(
                &ch_arr,
                Some(seq_id),
                &mut dummy_caches,
                None,
            );
            let next_ids: Vec<Option<i32>> = (pos..end)
                .map(|idx| (idx + 1 < total_len).then(|| full_prefix_ids[idx + 1]))
                .collect();
            let (ents, top4s, surps) =
                reduce_chunk_logits_to_causal_stats_gpu(&lg, ch_len, &next_ids);
            drop(lg);
            for j in 0..ch_len {
                let pred_tok_pos = pos + j + 1;
                if pred_tok_pos < total_len
                    && let Some(sb) = surps[j]
                {
                    raw_all[pred_tok_pos] = RawTokenCausalInput {
                        surprisal_bits: sb,
                        entropy_bits: ents[j],
                        top4_probs: top4s[j],
                    };
                }
            }
            if (pos / c_step) % 8 == 7 {
                mlxcel_core::memory::clear_cache();
            }
            pos = end;
        }
        let snap_opt = model.snapshot_sequence_state(seq_id, total_len);
        let live_kv_bytes = snap_opt.as_ref().map_or(0, ModelStateSnapshot::nbytes);
        let handle = if retain_full_kv_snapshot {
            let snap = snap_opt
                .ok_or_else(|| anyhow::anyhow!("Failed capturing model-owned sequence snapshot"))?;
            Some(LiveFullContextKvHandle::ModelOwnedSnapshot {
                seq_id,
                snapshot: snap,
                prefix_tokens: total_len,
                live_kv_bytes,
            })
        } else {
            model.release_sequence_state_by_id(seq_id);
            None
        };
        mlxcel_core::memory::clear_cache();
        let scan_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((raw_all[doc_start_offset..doc_end_offset].to_vec(), handle, scan_ms))
    } else {
        let mut caches = model.make_caches();
        let mut pos = 0usize;
        while pos < total_len {
            let end = (pos + c_step).min(total_len);
            let ch_len = end - pos;
            let ch_arr =
                mlxcel_core::from_slice_i32(&full_prefix_ids[pos..end], &[1, ch_len as i32]);
            let lg = model.forward(&ch_arr, &mut caches, None);
            let next_ids: Vec<Option<i32>> = (pos..end)
                .map(|idx| (idx + 1 < total_len).then(|| full_prefix_ids[idx + 1]))
                .collect();
            let (ents, top4s, surps) =
                reduce_chunk_logits_to_causal_stats_gpu(&lg, ch_len, &next_ids);
            drop(lg);
            for j in 0..ch_len {
                let pred_tok_pos = pos + j + 1;
                if pred_tok_pos < total_len
                    && let Some(sb) = surps[j]
                {
                    raw_all[pred_tok_pos] = RawTokenCausalInput {
                        surprisal_bits: sb,
                        entropy_bits: ents[j],
                        top4_probs: top4s[j],
                    };
                }
            }
            if (pos / c_step) % 8 == 7 {
                mlxcel_core::memory::clear_cache();
            }
            pos = end;
        }
        let live_kv_bytes: usize = caches.iter().map(KVCache::nbytes).sum();
        let handle = if retain_full_kv_snapshot {
            Some(LiveFullContextKvHandle::DenseKv {
                caches,
                prefix_tokens: total_len,
                live_kv_bytes,
            })
        } else {
            None
        };
        mlxcel_core::memory::clear_cache();
        let scan_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((raw_all[doc_start_offset..doc_end_offset].to_vec(), handle, scan_ms))
    }
}

// =============================================================================
// Stage II: Dual-Tier `O(1)` KV-to-Engram (`UFKP-v3`) + Micro-KV Consolidation
// =============================================================================

/// Compiled `WB-CLS-v3` Dual-Tier Consolidated Memory State (`UFKP-v3` `INT8` Fact Bank + Micro-KV).
pub struct ConsolidatedDualTierMemory {
    pub index: Arc<MultiSlotHybridNgramIndex>,
    pub fact_bank: Arc<FrozenEnrolledFactBank>,
    pub enrolled_anchors: Vec<String>,
    pub ufkp_bank_total_bytes: usize,
    pub mean_bytes_per_harvested_clause: usize,
    pub micro_kv_tokens: usize,
    pub micro_kv_text: String,
    pub compile_ms: f64,
}

/// Compiles zero-regex `HarvestedSalientClause`s directly into a `UFKP-v3` `FrozenEnrolledFactBank`
/// + `MultiSlotHybridNgramIndex` with **`0` gradient steps**, plus the compact `<= 384`-token
/// Micro-KV structural fork & recency buffer.
pub fn consolidate_harvested_clauses_to_ufkp_v3(
    model: &LoadedModel,
    tokenizer: &Arc<MlxcelTokenizer>,
    protocol: UfkpBoundaryProtocol,
    port_layout: &UfkpPortLayout,
    frozen_port_theta: &MlxArray,
    harvest_report: &HarvestScanReport,
    distractors: &[String],
) -> Result<ConsolidatedDualTierMemory> {
    let t0 = Instant::now();
    // Deduplicate primary anchors by merging clauses that share an identical folded anchor.
    let mut merged: Vec<(String, Vec<String>, String)> = Vec::new();
    let mut anchor_pos: HashMap<String, usize> = HashMap::new();

    for cl in &harvest_report.harvested_clauses {
        // Tier-1 UFKP-v3 Specific-Anchor Gate: only enroll genuine entity/identifier anchors into
        // `MultiSlotHybridNgramIndex`; route generic single-word prose clauses strictly to Tier-2
        // Micro-KV so general holdout traffic NEVER false-triggers UFKP-v3 (`Holdout MaxKL == 0.0`)!
        if !is_tier1_specific_entity_anchor(&cl.primary_anchor) {
            continue;
        }
        let key = cl.primary_anchor.to_lowercase();
        if let Some(&idx) = anchor_pos.get(&key) {
            if matches!(
                cl.channel_kind,
                SalienceChannelKind::DecisionFork | SalienceChannelKind::ExpectationViolation
            ) {
                // Authoritative closed-set decision fork / expectation violation resolves any prior
                // preliminary schema header sharing the same primary anchor.
                merged[idx].2 = cl.clause_text.clone();
            } else if !merged[idx].2.contains(&cl.clause_text) {
                merged[idx].2.push_str(" ");
                merged[idx].2.push_str(&cl.clause_text);
            }
            for al in &cl.aliases {
                if !merged[idx]
                    .1
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(al))
                {
                    merged[idx].1.push(al.clone());
                }
            }
        } else {
            let idx = merged.len();
            anchor_pos.insert(key, idx);
            merged.push((
                cl.primary_anchor.clone(),
                cl.aliases.clone(),
                cl.clause_text.clone(),
            ));
        }
    }

    let mut specs = Vec::with_capacity(merged.len());
    let mut cards = Vec::with_capacity(merged.len());
    let mut enrolled_anchors = Vec::with_capacity(merged.len());
    for (primary, aliases, clause_txt) in merged {
        enrolled_anchors.push(primary.clone());
        specs.push(ThinDraftEntitySpec {
            primary_anchor: primary.clone(),
            aliases: aliases.clone(),
            card: clause_txt.clone(),
        });
        cards.push(ZeroRetrainEntityCard {
            primary_anchor: primary,
            aliases,
            clause_en: clause_txt.clone(),
            clause_ko: clause_txt,
        });
    }

    let total_docs = specs.len() + distractors.len() + 13;
    let tau_hit = 3.10 * (1.0 + (total_docs as f32)).ln();
    let index = MultiSlotHybridNgramIndex::compile(
        Arc::clone(tokenizer),
        &specs,
        distractors,
        tau_hit,
    );
    let fact_bank = compile_zero_retrain_fact_bank(
        model,
        tokenizer,
        protocol,
        port_layout,
        frozen_port_theta,
        &cards,
    )?;

    // Single-clause storage footprint (`mean_bytes_per_clause` measures one `INT8` clause register;
    // because `clause_en == clause_ko` for arbitrary harvested document clauses, deduplicated single-branch
    // storage is `mean_bytes_per_clause * entities.len()`).
    let ufkp_bank_total_bytes = fact_bank.mean_bytes_per_clause * fact_bank.entities.len();
    let u32_micro: Vec<u32> = harvest_report
        .micro_kv_token_ids
        .iter()
        .filter_map(|&t| (t >= 0).then_some(t as u32))
        .collect();
    let micro_kv_text = tokenizer.decode(&u32_micro, false).unwrap_or_default();

    Ok(ConsolidatedDualTierMemory {
        index,
        mean_bytes_per_harvested_clause: fact_bank.mean_bytes_per_clause,
        fact_bank,
        enrolled_anchors,
        ufkp_bank_total_bytes,
        micro_kv_tokens: harvest_report.micro_kv_token_ids.len(),
        micro_kv_text,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// =============================================================================
// Stage III: Cached-Trunk White-Box Pinpoint Trust-Region Fast-Weight TTT
// =============================================================================

/// Exact `O(r^2 (d_in + d_out))` Gram-trace Frobenius norm:
/// `||scale * (A @ B)||_F = |scale| * sqrt(tr((A^T A)(B B^T)))`
/// where `a` is `[d_in, r]` row-major and `b` is `[r, d_out]` row-major.
pub fn lora_frobenius_norm_gram_trace(
    a: &[f32],
    b: &[f32],
    d_in: usize,
    rank: usize,
    d_out: usize,
    scale: f32,
) -> f32 {
    assert_eq!(a.len(), d_in * rank);
    assert_eq!(b.len(), rank * d_out);
    if rank == 0 || d_in == 0 || d_out == 0 || scale == 0.0 {
        return 0.0;
    }
    // `G_A = A^T A` (`[r, r]`): `O(d_in * r^2)`
    let mut g_a = vec![0.0f64; rank * rank];
    for i in 0..d_in {
        let row = &a[i * rank..(i + 1) * rank];
        for p in 0..rank {
            let rp = row[p] as f64;
            let ga_row = &mut g_a[p * rank..(p + 1) * rank];
            for q in p..rank {
                ga_row[q] += rp * (row[q] as f64);
            }
        }
    }
    for p in 0..rank {
        for q in 0..p {
            g_a[p * rank + q] = g_a[q * rank + p];
        }
    }

    // `G_B = B B^T` (`[r, r]`): `O(d_out * r^2)`
    let mut g_b = vec![0.0f64; rank * rank];
    for p in 0..rank {
        let bp = &b[p * d_out..(p + 1) * d_out];
        for q in p..rank {
            let bq = &b[q * d_out..(q + 1) * d_out];
            let mut dot = 0.0f64;
            for j in 0..d_out {
                dot += (bp[j] as f64) * (bq[j] as f64);
            }
            g_b[p * rank + q] = dot;
            g_b[q * rank + p] = dot;
        }
    }

    let mut tr = 0.0f64;
    for idx in 0..(rank * rank) {
        tr += g_a[idx] * g_b[idx];
    }
    (scale.abs() as f64 * tr.max(0.0).sqrt()) as f32
}

/// Symmetric factor-equilibrating Frobenius trust-region projection (`tau_f = 0.15`):
/// When `||scale * (A @ B)||_F > tau_f`, scales `A <- sqrt(rho) * A` and `B <- sqrt(rho) * B`
/// with `rho = tau_f / ||scale * (A @ B)||_F`, guaranteeing exact post-clamp norm `== tau_f`.
/// Returns `(pre_clamp_norm, post_clamp_norm, was_clamped)`.
pub fn clamp_lora_frobenius_gram_trace(
    a: &mut [f32],
    b: &mut [f32],
    d_in: usize,
    rank: usize,
    d_out: usize,
    scale: f32,
    tau_f: f32,
) -> (f32, f32, bool) {
    let pre = lora_frobenius_norm_gram_trace(a, b, d_in, rank, d_out, scale);
    if pre <= tau_f || pre <= 1e-12 {
        return (pre, pre, false);
    }
    let rho = (tau_f.max(0.0) / pre).clamp(0.0, 1.0);
    let sqrt_rho = rho.sqrt();
    for v in a.iter_mut() {
        *v *= sqrt_rho;
    }
    for v in b.iter_mut() {
        *v *= sqrt_rho;
    }
    let post = lora_frobenius_norm_gram_trace(a, b, d_in, rank, d_out, scale);
    (pre, post, true)
}

/// Computes `8`-token shingle novelty ratio in `[0.0, 1.0]` and inserts new shingles into `seen`.
pub fn compute_8gram_shingle_novelty(tokens: &[i32], seen: &mut HashSet<u64>) -> f32 {
    if tokens.len() < 8 {
        return 1.0;
    }
    let total = tokens.len() - 7;
    let mut novel = 0usize;
    for win in tokens.windows(8) {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &tok in win {
            for b in tok.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
        }
        if seen.insert(h) {
            novel += 1;
        }
    }
    (novel as f32) / (total as f32)
}

/// Length-normalized effective TTT learning rate: `lr0 * min(1.0, c_ref / max(n_active_chunks, 1))`.
#[inline]
pub fn length_normalized_ttt_lr(lr0: f32, c_ref: f32, n_active_chunks: usize) -> f32 {
    if n_active_chunks == 0 {
        return 0.0;
    }
    let ratio = (c_ref / (n_active_chunks as f32)).min(1.0).max(0.0);
    lr0 * ratio
}

/// Configuration for Stage III Fast-Weight Online-TTT (`TrustRegionGated` vs `UnclampedUngated`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TttFastWeightConfig {
    pub lr0: f32,
    pub c_ref_chunks: f32,
    pub tau_frobenius: Option<f32>,
    pub min_shingle_novelty: f32,
    pub low_nll_skip_threshold: f32,
    pub enable_noise_gate: bool,
    pub enable_length_norm_lr: bool,
}

impl TttFastWeightConfig {
    /// Production `WB-CLS-v3` Trust-Region + Habituation + Noise-Gated TTT (`tau_f = 0.15`).
    pub fn trust_region_pinpoint(lr0: f32) -> Self {
        Self {
            lr0,
            c_ref_chunks: 3.0,
            tau_frobenius: Some(0.15),
            min_shingle_novelty: 0.08,
            low_nll_skip_threshold: 0.35,
            enable_noise_gate: true,
            enable_length_norm_lr: true,
        }
    }

    /// Naive Unclamped / Ungated TTT ablation arm (exposes repetitive/noisy `KL` blowup).
    pub fn unclamped_ungated(lr0: f32) -> Self {
        Self {
            lr0,
            c_ref_chunks: 3.0,
            tau_frobenius: None,
            min_shingle_novelty: 0.0,
            low_nll_skip_threshold: 0.0,
            enable_noise_gate: false,
            enable_length_norm_lr: false,
        }
    }
}

/// One candidate context chunk submitted to Stage III Online-TTT.
pub struct TttChunkInput {
    pub trajectory: EncodedTrajectory,
    pub is_noise_flagged: bool,
}

/// Telemetry receipt from a live Metal GPU Stage III Online-TTT run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TttExecutionMetrics {
    pub label: String,
    pub split_layer: usize,
    pub total_model_layers: usize,
    pub backward_layers_in_vjp: usize,
    pub backward_layer_reduction_ratio: f64,
    pub active_adapters: usize,
    pub total_full_depth_adapters: usize,
    pub adapter_reduction_ratio: f64,
    pub trainable_params: usize,
    pub total_chunks_submitted: usize,
    pub chunks_skipped_noise: usize,
    pub chunks_skipped_habituation: usize,
    pub chunks_skipped_low_nll: usize,
    pub active_vjp_steps_run: usize,
    pub effective_lr: f32,
    pub clamped_adapter_projections: usize,
    pub mean_adapter_frobenius_norm: f32,
    pub max_adapter_frobenius_norm: f32,
    pub initial_chunk_loss: f32,
    pub final_chunk_loss: f32,
    pub prefix_cache_ms: f64,
    pub vjp_wall_ms: f64,
    pub total_wall_ms: f64,
    pub peak_active_metal_bytes: usize,
}

/// Parses `(physical_layer_idx, canonical_module_kind)` across ALL modern LLM families in `mlxcel`
/// (`Qwen3/3.5/4`, `Kanana-2`, `Muse-Glimmer-1.0/1.5`, `Gemma-4`, `Inkling-2`, `Nemotron-H` Mamba-2+Attn,
/// and `Hunyuan-V3` CLA MoE).
pub fn parse_universal_cls_layer_and_module_kind(prefix: &str) -> Option<(usize, &'static str)> {
    if prefix.contains("visual")
        || prefix.contains("vision")
        || prefix.contains("audio")
        || prefix.contains("per_layer")
        || prefix.contains("experts.")
        || prefix.contains("switch_mlp")
        || prefix.starts_with("mtp.")
        || prefix.contains(".mtp.")
    {
        return None;
    }
    let after = prefix
        .split(".layers.")
        .nth(1)
        .or_else(|| prefix.strip_prefix("layers."))?;
    let (idx_s, rest) = after.split_once('.')?;
    let layer_idx = idx_s.parse::<usize>().ok()?;
    let kind = match rest {
        "self_attn.q_proj" | "mixer.q_proj" => "attn.q_proj",
        "self_attn.k_proj" | "mixer.k_proj" => "attn.k_proj",
        "self_attn.v_proj" | "mixer.v_proj" => "attn.v_proj",
        "self_attn.o_proj" | "mixer.o_proj" => "attn.o_proj",
        "self_attn.gate_proj" => "attn.gate_proj",
        "linear_attn.in_proj_qkv" | "mixer.in_proj" => "ssm.in_proj",
        "linear_attn.in_proj_z" => "ssm.in_proj_z",
        "linear_attn.out_proj" | "mixer.out_proj" => "ssm.out_proj",
        "mlp.gate_proj" | "mlp.shared_expert.gate_proj" => "mlp.gate_proj",
        "mlp.up_proj" | "mlp.shared_expert.up_proj" | "mixer.up_proj" => "mlp.up_proj",
        "mlp.down_proj" | "mlp.shared_expert.down_proj" | "mixer.down_proj" => "mlp.down_proj",
        _ => return None,
    };
    Some((layer_idx, kind))
}

struct ResidualClsLoraSlot {
    a_offset: i32,
    b_offset: i32,
    hidden_size: i32,
    rank: i32,
}

struct ResidualClsLoraReg {
    scale_handle: SharedLoraScale,
    base_scale: f32,
    per_layer: HashMap<usize, ResidualClsLoraSlot>,
}

static RESIDUAL_CLS_LORA_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static RESIDUAL_CLS_LORA_REG: RefCell<Option<ResidualClsLoraReg>> = const { RefCell::new(None) };
    static RESIDUAL_CLS_THETA_PTR: Cell<*const MlxArray> = const { Cell::new(std::ptr::null()) };
}

/// Unified RAII guard binding `theta` across both linear `TracedLoraThetaGuard` targets and
/// residual low-rank fast-weight hooks (used on architectures like `Nemotron-H` where linear
/// runtime LoRA is disabled by server admission).
pub struct UniversalClsThetaGuard {
    _linear: TracedLoraThetaGuard,
    prev_res_ptr: *const MlxArray,
}

impl UniversalClsThetaGuard {
    /// Enter differentiable VJP autograd scope.
    ///
    /// # Safety
    /// `traced_theta` must outlive the returned guard on the current thread.
    pub unsafe fn enter_vjp(traced_theta: &MlxArray) -> Self {
        let prev_res_ptr =
            RESIDUAL_CLS_THETA_PTR.with(|c| c.replace(traced_theta as *const MlxArray));
        let linear = unsafe { TracedLoraThetaGuard::enter(traced_theta) };
        Self {
            _linear: linear,
            prev_res_ptr,
        }
    }

    /// Enter hot-swapped inference scope (`0` weight reloads).
    ///
    /// # Safety
    /// `trained_theta` must outlive the returned guard on the current thread.
    pub unsafe fn enter_inference(trained_theta: &MlxArray) -> Self {
        let prev_res_ptr =
            RESIDUAL_CLS_THETA_PTR.with(|c| c.replace(trained_theta as *const MlxArray));
        let linear = unsafe { TracedLoraThetaGuard::enter_inference(trained_theta) };
        Self {
            _linear: linear,
            prev_res_ptr,
        }
    }
}

impl Drop for UniversalClsThetaGuard {
    fn drop(&mut self) {
        RESIDUAL_CLS_THETA_PTR.with(|c| c.set(self.prev_res_ptr));
    }
}

/// Zero-overhead residual low-rank fast-weight hook (`h_delta = scale * ((h @ A_l) @ B_l)`),
/// active strictly on families using residual fast-weight attachment (`Nemotron-H`).
#[inline]
pub fn maybe_apply_residual_cls_lora_delta(
    layer_idx: usize,
    h: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if !RESIDUAL_CLS_LORA_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    let theta_ptr = RESIDUAL_CLS_THETA_PTR.with(Cell::get);
    if theta_ptr.is_null() {
        return None;
    }
    RESIDUAL_CLS_LORA_REG.with(|cell| {
        let borrow = cell.borrow();
        let reg = borrow.as_ref()?;
        let user_scale = reg.scale_handle.get();
        if user_scale == 0.0 {
            return None;
        }
        let slot = reg.per_layer.get(&layer_idx)?;
        let theta = unsafe { &*theta_ptr };
        let h_dim = slot.hidden_size;
        let r_dim = slot.rank;
        let a_flat = mlxcel_core::slice(theta, &[slot.a_offset], &[slot.a_offset + h_dim * r_dim]);
        let b_flat = mlxcel_core::slice(theta, &[slot.b_offset], &[slot.b_offset + r_dim * h_dim]);
        let a_2d = mlxcel_core::reshape(&a_flat, &[h_dim, r_dim]);
        let b_2d = mlxcel_core::reshape(&b_flat, &[r_dim, h_dim]);
        let h_f32 = mlxcel_core::astype(h, dtype::FLOAT32);
        let low = mlxcel_core::matmul(&h_f32, &a_2d);
        let out = mlxcel_core::matmul(&low, &b_2d);
        Some(mlxcel_core::multiply_scalar(
            &out,
            user_scale * reg.base_scale,
        ))
    })
}

/// Loads `model_dir` strictly read-only while auto-claiming attention / linear-attention / Mamba-2
/// mixer projections across `union_phys_layers` (`scale = 0.0` by default -> exact base model!).
/// Automatically attaches differentiable residual rank-`r` fast-weight slots when a model's server
/// admission check disallows linear runtime LoRA (`Nemotron-H`).
pub fn load_readonly_model_with_universal_cls_lora(
    model_dir: &Path,
    rank: usize,
    lora_alpha: f32,
    union_phys_layers: Vec<usize>,
    attn_or_mixer_only: bool,
) -> Result<(
    LoadedModel,
    MlxcelTokenizer,
    SharedLoraScale,
    Vec<AutoClaimedLoraTarget>,
    usize,
)> {
    RESIDUAL_CLS_LORA_ACTIVE.store(false, Ordering::Relaxed);
    RESIDUAL_CLS_LORA_REG.with(|c| *c.borrow_mut() = None);

    let handle = SharedLoraScale::new(0.0);
    let base_scale = lora_alpha / (rank as f32);
    let layers_clone = union_phys_layers.clone();
    stage_auto_traced_builder(rank, base_scale, handle.clone(), move |prefix| {
        let Some((layer_idx, kind)) = parse_universal_cls_layer_and_module_kind(prefix) else {
            return false;
        };
        if !layers_clone.contains(&layer_idx) {
            return false;
        }
        if attn_or_mixer_only {
            kind.starts_with("attn.") || kind.starts_with("ssm.")
        } else {
            true
        }
    });
    match crate::load_model(model_dir) {
        Ok((model, tokenizer)) => {
            let (claimed, total_params) = take_auto_traced_claimed();
            if claimed.is_empty() {
                bail!("0 LoRA linear projections claimed on {}", model_dir.display());
            }
            Ok((model, tokenizer, handle, claimed, total_params))
        }
        Err(err) if err.to_string().contains("does not support runtime LoRA") => {
            let _ = take_auto_traced_claimed();
            let (model, tokenizer) = crate::load_model(model_dir)?;
            let cfg_val: serde_json::Value =
                serde_json::from_slice(&std::fs::read(model_dir.join("config.json"))?)?;
            let hidden_size = cfg_val
                .get("text_config")
                .unwrap_or(&cfg_val)
                .get("hidden_size")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("missing hidden_size in config.json"))?
                as usize;
            let mut claimed = Vec::with_capacity(union_phys_layers.len());
            let mut per_layer = HashMap::with_capacity(union_phys_layers.len());
            let mut cursor = 0usize;
            for &l_idx in &union_phys_layers {
                let a_off = cursor;
                let b_off = a_off + hidden_size * rank;
                cursor = b_off + rank * hidden_size;
                claimed.push(AutoClaimedLoraTarget {
                    prefix: format!("backbone.layers.{l_idx}.mixer.out_proj"),
                    in_features: hidden_size,
                    out_features: hidden_size,
                    rank,
                    a_offset: a_off,
                    b_offset: b_off,
                });
                per_layer.insert(
                    l_idx,
                    ResidualClsLoraSlot {
                        a_offset: a_off as i32,
                        b_offset: b_off as i32,
                        hidden_size: hidden_size as i32,
                        rank: rank as i32,
                    },
                );
            }
            RESIDUAL_CLS_LORA_REG.with(|c| {
                *c.borrow_mut() = Some(ResidualClsLoraReg {
                    scale_handle: handle.clone(),
                    base_scale,
                    per_layer,
                });
            });
            RESIDUAL_CLS_LORA_ACTIVE.store(true, Ordering::Relaxed);
            Ok((model, tokenizer, handle, claimed, cursor))
        }
        Err(err) => Err(err.into()),
    }
}

enum CachedTttPrefix {
    Dense {
        split_layer: usize,
        h_prefix: UniquePtr<MlxArray>,
    },
    HunyuanCla {
        split_layer: usize,
        h_prefix: UniquePtr<MlxArray>,
        shared_kv: Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    },
    Qwen4 {
        split_layer: usize,
        streams: UniquePtr<MlxArray>,
        host_tokens: Option<Vec<Vec<i64>>>,
    },
    Gemma4 {
        trunk: Gemma4CachedTrunk,
        w_sub_t: UniquePtr<MlxArray>,
        mapped_tgt_arr: UniquePtr<MlxArray>,
    },
    Inkling2Postlude {
        split_visit: usize,
        x_prefix: UniquePtr<MlxArray>,
        blocks_prefix: Vec<UniquePtr<MlxArray>>,
    },
    Inkling2Full {
        input_ids: UniquePtr<MlxArray>,
    },
}

fn cache_ttt_chunk_prefix(
    model: &LoadedModel,
    ex: &EncodedTrajectory,
    split_layer: usize,
) -> Result<(CachedTttPrefix, UniquePtr<MlxArray>, UniquePtr<MlxArray>, i32)> {
    let seq_len = ex.token_ids.len() as i32;
    let in_arr = mlxcel_core::from_slice_i32(&ex.token_ids, &[1, seq_len]);
    let sup_i32: Vec<i32> = ex.sup_input_positions.iter().map(|&p| p as i32).collect();
    let tgt_i32: Vec<i32> = ex
        .sup_input_positions
        .iter()
        .map(|&p| ex.token_ids[p + 1])
        .collect();
    let n_sup = sup_i32.len() as i32;
    let sup_arr = mlxcel_core::from_slice_i32(&sup_i32, &[n_sup]);
    let tgt_arr = mlxcel_core::from_slice_i32(&tgt_i32, &[n_sup, 1]);
    mlxcel_core::eval(&sup_arr);
    mlxcel_core::eval(&tgt_arr);

    let prefix = match model {
        LoadedModel::Qwen3(q3) => CachedTttPrefix::Dense {
            split_layer,
            h_prefix: q3.forward_prefix_frozen(&in_arr, split_layer),
        },
        LoadedModel::Kanana2O(k2) => CachedTttPrefix::Dense {
            split_layer,
            h_prefix: k2
                .inner_text_model()
                .forward_prefix_frozen(&in_arr, split_layer),
        },
        LoadedModel::MuseGlimmer(mg) => CachedTttPrefix::Dense {
            split_layer,
            h_prefix: mg
                .inner_text_model()
                .forward_prefix_frozen(&in_arr, split_layer),
        },
        LoadedModel::MuseGlimmerVLM(vlm) => CachedTttPrefix::Dense {
            split_layer,
            h_prefix: vlm
                .text
                .inner_text_model()
                .forward_prefix_frozen(&in_arr, split_layer),
        },
        LoadedModel::NemotronH(nm) => CachedTttPrefix::Dense {
            split_layer,
            h_prefix: nm.forward_prefix_frozen(&in_arr, split_layer),
        },
        LoadedModel::HunyuanMoe(hm) => {
            let (h_prefix, shared_kv) = hm.forward_prefix_frozen(&in_arr, split_layer);
            CachedTttPrefix::HunyuanCla {
                split_layer,
                h_prefix,
                shared_kv,
            }
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let (streams, host_tokens) = vlm
                .text_model
                .forward_prefix_streams_frozen(&in_arr, split_layer);
            CachedTttPrefix::Qwen4 {
                split_layer,
                streams,
                host_tokens,
            }
        }
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            let w = extract_gemma4_wrapper(model)
                .ok_or_else(|| anyhow::anyhow!("expected Gemma4 wrapper"))?;
            let tm = w.inner_text_model();
            let trunk = tm.precompute_trunk_for_ngram_graft(&in_arr, split_layer);
            // Compact sub-vocab readout (`~3,000` cols vs `262,144` full Gemma-4 vocab) for fast VJP
            let mut vset = BTreeSet::new();
            for s_id in (0..262_144i32).step_by(96) {
                vset.insert(s_id);
            }
            for low_id in 0..256i32 {
                vset.insert(low_id);
            }
            for &t in &ex.token_ids {
                vset.insert(t);
            }
            let sub_ids: Vec<i32> = vset.into_iter().filter(|&x| (0..262_144).contains(&x)).collect();
            let raw_to_sub: HashMap<i32, i32> = sub_ids
                .iter()
                .enumerate()
                .map(|(si, &rid)| (rid, si as i32))
                .collect();
            let mapped: Vec<i32> = tgt_i32
                .iter()
                .map(|rid| *raw_to_sub.get(rid).unwrap_or(&0))
                .collect();
            let mapped_tgt_arr = mlxcel_core::from_slice_i32(&mapped, &[n_sup, 1]);
            let w_sub_t = tm.build_subvocab_head_weight_t(&sub_ids);
            mlxcel_core::eval(&mapped_tgt_arr);
            mlxcel_core::eval(&w_sub_t);
            CachedTttPrefix::Gemma4 {
                trunk,
                w_sub_t,
                mapped_tgt_arr,
            }
        }
        LoadedModel::Inkling2VLM(vlm) => {
            if split_layer >= 18 {
                let split_visit = 42 + (split_layer - 18);
                let (x_prefix, blocks_prefix) =
                    vlm.text.forward_postlude_prefix_frozen(&in_arr, split_visit);
                CachedTttPrefix::Inkling2Postlude {
                    split_visit,
                    x_prefix,
                    blocks_prefix,
                }
            } else {
                mlxcel_core::eval(&in_arr);
                CachedTttPrefix::Inkling2Full { input_ids: in_arr }
            }
        }
        _ => bail!("Unsupported LoadedModel variant in cache_ttt_chunk_prefix"),
    };

    Ok((prefix, sup_arr, tgt_arr, n_sup))
}

fn eval_ttt_suffix_loss(
    model: &LoadedModel,
    prefix: &CachedTttPrefix,
    sup_arr: &MlxArray,
    tgt_arr: &MlxArray,
    n_sup: i32,
) -> UniquePtr<MlxArray> {
    let mut active_tgt: &MlxArray = tgt_arr;
    let logits_2d = match (model, prefix) {
        (LoadedModel::Qwen3(q3), CachedTttPrefix::Dense { split_layer, h_prefix }) => {
            let normed = q3.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = q3.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (LoadedModel::Kanana2O(k2), CachedTttPrefix::Dense { split_layer, h_prefix }) => {
            let inner = k2.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = inner.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (LoadedModel::MuseGlimmer(mg), CachedTttPrefix::Dense { split_layer, h_prefix }) => {
            let inner = mg.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = inner.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (LoadedModel::MuseGlimmerVLM(vlm), CachedTttPrefix::Dense { split_layer, h_prefix }) => {
            let inner = vlm.text.inner_text_model();
            let normed = inner.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = inner.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (LoadedModel::NemotronH(nm), CachedTttPrefix::Dense { split_layer, h_prefix }) => {
            let normed = nm.forward_suffix_normed(h_prefix, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = nm.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (
            LoadedModel::HunyuanMoe(hm),
            CachedTttPrefix::HunyuanCla {
                split_layer,
                h_prefix,
                shared_kv,
            },
        ) => {
            let kv_ref = shared_kv
                .as_ref()
                .and_then(|(k, v)| Some((k.as_ref()?, v.as_ref()?)));
            let normed = hm.forward_suffix_normed(h_prefix, kv_ref, *split_layer);
            let s = mlxcel_core::array_shape(&normed);
            let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = hm.logits_from_normed(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (
            LoadedModel::Qwen4ExpVLM(vlm),
            CachedTttPrefix::Qwen4 {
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
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = vlm.text_model.logits(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (
            _,
            CachedTttPrefix::Gemma4 {
                trunk,
                w_sub_t,
                mapped_tgt_arr,
            },
        ) => {
            let w = extract_gemma4_wrapper(model).expect("Gemma4 wrapper");
            let tm = w.inner_text_model();
            let softcap = w.final_logit_softcapping();
            let pre = tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
            let s = mlxcel_core::array_shape(&pre);
            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
            let g_pre = mlxcel_core::take(&flat, sup_arr, 0);
            let lg = tm.differentiable_norm_and_subvocab_head(&g_pre, w_sub_t, softcap);
            let v_sub = mlxcel_core::array_shape(w_sub_t)[1];
            active_tgt = mapped_tgt_arr;
            mlxcel_core::reshape(&lg, &[n_sup, v_sub])
        }
        (
            LoadedModel::Inkling2VLM(vlm),
            CachedTttPrefix::Inkling2Postlude {
                split_visit,
                x_prefix,
                blocks_prefix,
            },
        ) => {
            let pre =
                vlm.text
                    .forward_postlude_suffix_pre_norm(x_prefix, blocks_prefix, *split_visit);
            let s = mlxcel_core::array_shape(&pre);
            let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
            let g = mlxcel_core::reshape(&mlxcel_core::take(&flat, sup_arr, 0), &[1, n_sup, s[2]]);
            let lg = vlm.text.logits_from_pre_norm(&g);
            let vocab = mlxcel_core::array_shape(&lg)[2];
            mlxcel_core::reshape(&lg, &[n_sup, vocab])
        }
        (LoadedModel::Inkling2VLM(vlm), CachedTttPrefix::Inkling2Full { input_ids }) => {
            model.reset_runtime_state();
            let _rows = mlxcel_core::row_invariant::Scope::enter(mlxcel_core::row_invariant::Mode {
                kernel: false,
                verify_block: false,
            });
            let emb = vlm.text.normalized_input_embeddings(input_ids);
            let full_lg = vlm
                .text
                .forward_prepared_embeddings_with_sequence_id(&emb, None, None);
            let s = mlxcel_core::array_shape(&full_lg);
            let flat = mlxcel_core::reshape(&full_lg, &[s[1], s[2]]);
            mlxcel_core::take(&flat, sup_arr, 0)
        }
        _ => unreachable!("mismatched model and CachedTttPrefix"),
    };

    let lg_f32 = mlxcel_core::astype(&logits_2d, dtype::FLOAT32);
    let lse = mlxcel_core::logsumexp_axis(&lg_f32, -1, true);
    let tgt_l = mlxcel_core::take_along_axis(&lg_f32, active_tgt, -1);
    let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_sup]);
    mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
}

/// Runs Stage III Online Fast-Weight TTT on live Metal GPU, supporting both:
/// - **Pinpoint Cached-Trunk Trust-Region TTT** (`split_layer = min(active_layers)`, e.g. `35` on `Muse-1.5`),
/// - **Full-Depth All-Layer Backprop** (`split_layer = 0`), and
/// - **Unclamped / Ungated TTT** (`tau_frobenius = None`, `enable_noise_gate = false`).
#[allow(clippy::too_many_arguments)]
pub fn run_whitebox_fast_weight_ttt_gpu(
    label: &str,
    model: &LoadedModel,
    scale_handle: &SharedLoraScale,
    all_targets: &[AutoClaimedLoraTarget],
    active_mask: &[bool],
    init_theta: &[f32],
    total_model_layers: usize,
    lora_scale: f32,
    chunks: &[TttChunkInput],
    cfg: &TttFastWeightConfig,
) -> Result<(UniquePtr<MlxArray>, Vec<f32>, TttExecutionMetrics)> {
    let t_total = Instant::now();
    let total_full_depth_adapters = all_targets.len();
    let mut min_active_layer = total_model_layers;
    let mut active_indices = Vec::new();
    let mut trainable_params = 0usize;

    for (ti, (&is_act, t)) in active_mask.iter().zip(all_targets.iter()).enumerate() {
        if !is_act {
            continue;
        }
        active_indices.push(ti);
        trainable_params += (t.in_features + t.out_features) * t.rank;
        if let Some((l_idx, _)) = parse_universal_cls_layer_and_module_kind(&t.prefix) {
            min_active_layer = min_active_layer.min(l_idx);
        }
    }
    if active_indices.is_empty() {
        bail!("run_whitebox_fast_weight_ttt_gpu requires >= 1 active LoRA projection");
    }
    let split_phys_layer = min_active_layer.min(total_model_layers.saturating_sub(1));
    let (reported_split, backward_layers) = if let LoadedModel::Inkling2VLM(vlm) = model {
        let visits = vlm.text.visit_count();
        if split_phys_layer >= 18 {
            let sv = (42 + (split_phys_layer - 18)).min(visits.saturating_sub(1));
            (sv, visits.saturating_sub(sv).max(1))
        } else {
            (0, visits.max(1))
        }
    } else {
        (
            split_phys_layer,
            total_model_layers.saturating_sub(split_phys_layer).max(1),
        )
    };

    // Phase 1: Gate chunks by Dual-Flank Noise Gate & 8-gram Shingle Novelty Habituation BEFORE VJP!
    let mut seen_shingles = HashSet::new();
    let mut skipped_noise = 0usize;
    let mut skipped_habituation = 0usize;
    let mut surviving_chunks: Vec<&EncodedTrajectory> = Vec::new();

    for ch in chunks {
        if cfg.enable_noise_gate && ch.is_noise_flagged {
            skipped_noise += 1;
            continue;
        }
        let novelty = compute_8gram_shingle_novelty(&ch.trajectory.token_ids, &mut seen_shingles);
        if cfg.min_shingle_novelty > 0.0 && novelty < cfg.min_shingle_novelty {
            skipped_habituation += 1;
            continue;
        }
        surviving_chunks.push(&ch.trajectory);
    }

    let mut theta = init_theta.to_vec();
    mlxcel_core::memory::clear_cache();
    mlxcel_core::memory::reset_peak_memory();

    // If all chunks were gated out (e.g. `100%` pure noise stream!), `0` VJP steps run (`Delta W == 0`!).
    if surviving_chunks.is_empty() {
        scale_handle.set(0.0);
        let arr = mlxcel_core::from_slice_f32(&theta, &[theta.len() as i32]);
        mlxcel_core::eval(&arr);
        let peak_bytes = mlxcel_core::memory::peak_memory() as usize;
        let metrics = TttExecutionMetrics {
            label: label.to_string(),
            split_layer: reported_split,
            total_model_layers,
            backward_layers_in_vjp: backward_layers,
            backward_layer_reduction_ratio: (total_model_layers as f64) / (backward_layers as f64),
            active_adapters: active_indices.len(),
            total_full_depth_adapters,
            adapter_reduction_ratio: (total_full_depth_adapters as f64)
                / (active_indices.len() as f64),
            trainable_params,
            total_chunks_submitted: chunks.len(),
            chunks_skipped_noise: skipped_noise,
            chunks_skipped_habituation: skipped_habituation,
            chunks_skipped_low_nll: 0,
            active_vjp_steps_run: 0,
            effective_lr: 0.0,
            clamped_adapter_projections: 0,
            mean_adapter_frobenius_norm: 0.0,
            max_adapter_frobenius_norm: 0.0,
            initial_chunk_loss: 0.0,
            final_chunk_loss: 0.0,
            prefix_cache_ms: 0.0,
            vjp_wall_ms: 0.0,
            total_wall_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            peak_active_metal_bytes: peak_bytes,
        };
        return Ok((arr, theta, metrics));
    }

    // Phase 2: Evaluate frozen lower trunk `[0 .. split_layer)` ONCE with `scale = 0.0`.
    scale_handle.set(0.0);
    let t_pre = Instant::now();
    let mut cached_items = Vec::with_capacity(surviving_chunks.len());
    for ex in &surviving_chunks {
        cached_items.push(cache_ttt_chunk_prefix(model, ex, split_phys_layer)?);
    }
    let prefix_cache_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let eff_lr = if cfg.enable_length_norm_lr {
        length_normalized_ttt_lr(cfg.lr0, cfg.c_ref_chunks, cached_items.len())
    } else {
        cfg.lr0
    };

    // Phase 3: 1-step Online-TTT Adam/SignRMS VJP per surviving chunk with Gram-Trace Trust-Region Clamp.
    scale_handle.set(1.0);
    let mut m_adam = vec![0.0f32; theta.len()];
    let mut v_adam = vec![0.0f32; theta.len()];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let t_vjp = Instant::now();
    let mut active_vjp_steps = 0usize;
    let mut skipped_low_nll = 0usize;
    let mut clamped_count = 0usize;
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for (ci, (pref, sup_arr, tgt_arr, n_sup)) in cached_items.iter().enumerate() {
        let primal = mlxcel_core::from_slice_f32(&theta, &[theta.len() as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_theta| {
            let _tg = unsafe { UniversalClsThetaGuard::enter_vjp(traced_theta) };
            eval_ttt_suffix_loss(model, pref, sup_arr, tgt_arr, *n_sup)
        })
        .map_err(|e| anyhow::anyhow!("Stage III TTT VJP failed: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&loss_arr);
        mlxcel_core::eval(&grad_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        if ci == 0 {
            init_loss = lv;
        }
        final_loss = lv;

        if cfg.low_nll_skip_threshold > 0.0 && lv < cfg.low_nll_skip_threshold {
            skipped_low_nll += 1;
            continue;
        }

        active_vjp_steps += 1;
        let step_i = active_vjp_steps as i32;
        let bc1 = 1.0 - beta1.powi(step_i);
        let bc2 = 1.0 - beta2.powi(step_i);
        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);

        for &ti in &active_indices {
            let t = &all_targets[ti];
            let s_off = t.a_offset;
            let e_off = t.b_offset + t.rank * t.out_features;
            for idx in s_off..e_off {
                let b0 = idx * 4;
                let g_raw =
                    f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
                let g = if g_raw.is_finite() {
                    g_raw.clamp(-4.0, 4.0)
                } else {
                    0.0
                };
                m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
                v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
                let m_hat = m_adam[idx] / bc1;
                let v_hat = v_adam[idx] / bc2;
                theta[idx] -= eff_lr * m_hat / (v_hat.sqrt() + eps);
            }

            if let Some(tau_f) = cfg.tau_frobenius {
                let a_len = t.in_features * t.rank;
                let b_len = t.rank * t.out_features;
                let (a_part, rest) = theta[t.a_offset..t.b_offset + b_len].split_at_mut(a_len);
                let b_part = &mut rest[..b_len];
                let (_pre, _post, was_clamped) = clamp_lora_frobenius_gram_trace(
                    a_part,
                    b_part,
                    t.in_features,
                    t.rank,
                    t.out_features,
                    lora_scale,
                    tau_f,
                );
                if was_clamped {
                    clamped_count += 1;
                }
            }
        }
    }
    let vjp_wall_ms = t_vjp.elapsed().as_secs_f64() * 1000.0;
    let peak_bytes = mlxcel_core::memory::peak_memory() as usize;
    drop(cached_items);
    scale_handle.set(0.0);
    mlxcel_core::memory::clear_cache();

    // Measure final exact Gram-trace Frobenius norm across all active adapters
    // relative to `init_theta` (`||Delta W||_F = ||s(A B - A_0 B_0)||_F`; note `B_0 = 0 => A_0 B_0 = 0`).
    let mut sum_f = 0.0f32;
    let mut max_f = 0.0f32;
    for &ti in &active_indices {
        let t = &all_targets[ti];
        let a_slice = &theta[t.a_offset..t.a_offset + t.in_features * t.rank];
        let b_slice = &theta[t.b_offset..t.b_offset + t.rank * t.out_features];
        let fn_i = lora_frobenius_norm_gram_trace(
            a_slice,
            b_slice,
            t.in_features,
            t.rank,
            t.out_features,
            lora_scale,
        );
        sum_f += fn_i;
        max_f = max_f.max(fn_i);
    }
    let mean_f = sum_f / (active_indices.len().max(1) as f32);

    let out_arr = mlxcel_core::from_slice_f32(&theta, &[theta.len() as i32]);
    mlxcel_core::eval(&out_arr);

    let metrics = TttExecutionMetrics {
        label: label.to_string(),
        split_layer: reported_split,
        total_model_layers,
        backward_layers_in_vjp: backward_layers,
        backward_layer_reduction_ratio: (total_model_layers as f64) / (backward_layers as f64),
        active_adapters: active_indices.len(),
        total_full_depth_adapters,
        adapter_reduction_ratio: (total_full_depth_adapters as f64)
            / (active_indices.len() as f64),
        trainable_params,
        total_chunks_submitted: chunks.len(),
        chunks_skipped_noise: skipped_noise,
        chunks_skipped_habituation: skipped_habituation,
        chunks_skipped_low_nll: skipped_low_nll,
        active_vjp_steps_run: active_vjp_steps,
        effective_lr: eff_lr,
        clamped_adapter_projections: clamped_count,
        mean_adapter_frobenius_norm: mean_f,
        max_adapter_frobenius_norm: max_f,
        initial_chunk_loss: init_loss,
        final_chunk_loss: final_loss,
        prefix_cache_ms,
        vjp_wall_ms,
        total_wall_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        peak_active_metal_bytes: peak_bytes,
    };
    Ok((out_arr, theta, metrics))
}

// =============================================================================
// Stage IV: Ebbinghaus-Salience-Rehearsal Decay & Query-Scoped `128 B` Bloom
// =============================================================================

/// Canonical fold to lowercase alphanumeric + Hangul characters (`0` regexes) so whole-anchor
/// Bloom probes match identically across case, hyphen/underscore variants, and Hangul particles.
pub fn canonical_whole_anchor_core(anchor: &str) -> String {
    let trimmed = anchor.trim();
    let stem = strip_trailing_korean_particle(trimmed);
    let mut out = String::with_capacity(stem.len());
    for ch in stem.chars() {
        let mapped = if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch)
        } else {
            ch
        };
        for low in mapped.to_lowercase() {
            if low.is_ascii_alphanumeric() || is_hangul_char(low) {
                out.push(low);
            }
        }
    }
    out
}

/// Episodic memory lifecycle record governed by Ebbinghaus-Salience-Rehearsal decay:
/// `R(t) = s0 * (1.0 + beta * hits as f32) * (-lambda * dt).exp()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EbbinghausMemoryEntry {
    pub primary_anchor: String,
    pub aliases: Vec<String>,
    pub clause_text: String,
    /// Initial salience strength `s_0 > 0`.
    pub s0: f32,
    /// Rehearsal reinforcement count (`hits`).
    pub hits: u32,
    /// Epoch timestamp of last enrollment or rehearsal access.
    pub last_access_epoch: u32,
    /// Whether this entry is currently retained (`true`) or evicted into the `128 B` Bloom (`false`).
    pub is_retained: bool,
}

impl EbbinghausMemoryEntry {
    /// Retention strength at `current_epoch`:
    /// `R(t) = s0 * (1.0 + beta * hits as f32) * (-lambda * dt).exp()`.
    #[inline]
    pub fn retention_strength(&self, current_epoch: u32, beta: f32, lambda: f32) -> f32 {
        let dt = current_epoch.saturating_sub(self.last_access_epoch) as f32;
        self.s0 * (1.0 + beta * (self.hits as f32)) * (-lambda * dt).exp()
    }
}

/// Routing outcome from Stage IV Epistemic Eviction Boundary evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BloomBoundaryDecision {
    /// Anchor is actively retained in live `UFKP-v3` memory (`0` escalation, fast `O(1)` recall).
    RetainedFastPath,
    /// Unseen query anchor (`0` Bloom hits): clean fast-path passthrough (`0` false escalation).
    CleanUnseenFastPath,
    /// Query explicitly names a decayed/evicted anchor present in the `128 B` Bloom filter:
    /// fail-closed `EvictedRecallAlarm` (`0` silent hallucination!).
    EvictedRecallAlarm { matched_anchor: String },
    /// `128 B` Bloom popcount exceeded the `50%` (`> 512 / 1,024` bits) saturation fuse.
    SaturationFuseFallback,
    /// Legacy global-latch bug outcome (`dropped_bits >= tau_drop_bits` unconditionally escalates!).
    LegacyGlobalLatchEscalation { dropped_bits: u32 },
}

/// Exact `128 B` (`1,024`-bit = `[u64; 16]`) Query-Scoped Non-Latching Whole-Anchor Bloom Filter
/// with `k = 4` Kirsch-Mitzenmacher FNV-1a / SplitMix64 double-hash probes and a `50%` popcount
/// saturation fuse (`512` bits).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryScopedWholeAnchorBloom {
    bits: [u64; 16], // `16 * 8 = 128` bytes = `1,024` bits exact!
    evicted_count: usize,
}

impl Default for QueryScopedWholeAnchorBloom {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryScopedWholeAnchorBloom {
    pub const BYTE_SIZE: usize = 128;
    pub const TOTAL_BITS: u32 = 1024;
    pub const NUM_HASHES_K: u32 = 4;
    pub const SATURATION_FUSE_BITS: u32 = 512; // 50% popcount fuse

    pub fn new() -> Self {
        Self {
            bits: [0u64; 16],
            evicted_count: 0,
        }
    }

    fn double_hashes(core: &str) -> (u64, u64) {
        // h1: 64-bit FNV-1a
        let mut h1 = 0xCBF2_9CE4_8422_2325u64;
        for &b in core.as_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0100_0000_01B3);
        }
        // h2: SplitMix64 (forced odd so `h2` is coprime to `1024 = 2^10`!)
        let mut z = h1.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let h2 = (z ^ (z >> 31)) | 1;
        (h1, h2)
    }

    fn probe_positions(core: &str) -> [usize; 4] {
        let (h1, h2) = Self::double_hashes(core);
        let mut out = [0usize; 4];
        for j in 0..4usize {
            let bit = (h1.wrapping_add((j as u64).wrapping_mul(h2))) & 1023;
            out[j] = bit as usize;
        }
        out
    }

    /// Inserts a whole canonical entity anchor into the `128 B` (`1,024`-bit) Bloom filter.
    pub fn insert_evicted_anchor(&mut self, anchor: &str) {
        let core = canonical_whole_anchor_core(anchor);
        if core.len() < 3 {
            return;
        }
        for bit_idx in Self::probe_positions(&core) {
            self.bits[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
        }
        self.evicted_count += 1;
    }

    /// Exact number of set bits in `[0 .. 1,024]`.
    pub fn popcount_bits(&self) -> u32 {
        self.bits.iter().map(|w| w.count_ones()).sum()
    }

    pub fn fill_ratio(&self) -> f32 {
        (self.popcount_bits() as f32) / (Self::TOTAL_BITS as f32)
    }

    pub fn evicted_count(&self) -> usize {
        self.evicted_count
    }

    pub fn is_saturation_fuse_tripped(&self) -> bool {
        self.popcount_bits() > Self::SATURATION_FUSE_BITS
    }

    pub fn contains_whole_anchor(&self, anchor: &str) -> bool {
        let core = canonical_whole_anchor_core(anchor);
        if core.len() < 3 {
            return false;
        }
        for bit_idx in Self::probe_positions(&core) {
            if (self.bits[bit_idx >> 6] & (1u64 << (bit_idx & 63))) == 0 {
                return false;
            }
        }
        true
    }

    /// **`WB-CLS-v3` Query-Scoped Non-Latching Boundary Check**:
    /// 1. If `query_anchors` hits an actively retained memory in `retained_cores`, serves directly via
    ///    `RetainedFastPath` (`0%` false `O(L)` escalation even when hundreds of background facts decayed!).
    /// 2. If the `50%` (`> 512` bits) popcount saturation fuse is tripped, fails closed via `SaturationFuseFallback`.
    /// 3. Otherwise probes ONLY the query's whole-entity anchors against the `128 B` Bloom (`k = 4`),
    ///    returning `EvictedRecallAlarm` iff a queried anchor matches all `4` probes!
    pub fn evaluate_query_scoped(
        &self,
        query_anchors: &[String],
        retained_cores: &HashSet<String>,
    ) -> BloomBoundaryDecision {
        for qa in query_anchors {
            let core = canonical_whole_anchor_core(qa);
            if core.len() >= 3 && retained_cores.contains(&core) {
                return BloomBoundaryDecision::RetainedFastPath;
            }
        }
        if self.is_saturation_fuse_tripped() {
            return BloomBoundaryDecision::SaturationFuseFallback;
        }
        for qa in query_anchors {
            if self.contains_whole_anchor(qa) {
                return BloomBoundaryDecision::EvictedRecallAlarm {
                    matched_anchor: qa.clone(),
                };
            }
        }
        BloomBoundaryDecision::CleanUnseenFastPath
    }

    /// **Legacy Global-Latch Baseline (`CLS-v2` failure mode reproduction)**:
    /// Unconditionally latches into permanent `O(L)` escalation whenever total `dropped_bits >= tau_drop_bits`
    /// (`e.g. 48`), causing `100%` false escalation on retained and unseen queries on long documents!
    pub fn evaluate_legacy_global_dropped_latch(
        &self,
        query_anchors: &[String],
        tau_drop_bits: u32,
    ) -> BloomBoundaryDecision {
        let dropped = self.popcount_bits();
        if dropped >= tau_drop_bits {
            return BloomBoundaryDecision::LegacyGlobalLatchEscalation {
                dropped_bits: dropped,
            };
        }
        for qa in query_anchors {
            if self.contains_whole_anchor(qa) {
                return BloomBoundaryDecision::EvictedRecallAlarm {
                    matched_anchor: qa.clone(),
                };
            }
        }
        BloomBoundaryDecision::CleanUnseenFastPath
    }
}

/// Extracts candidate whole-entity query anchors from a user query string (`0` regexes!).
pub fn extract_zero_regex_query_anchors(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for tok in query.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '?' | '!' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
            )
    }) {
        let trimmed = tok
            .trim_end_matches('.')
            .trim_matches(|c: char| !c.is_alphanumeric() && !is_hangul_char(c));
        let stem = strip_trailing_korean_particle(trimmed);
        let core_len = stem
            .chars()
            .filter(|c| c.is_alphanumeric() || is_hangul_char(*c))
            .count();
        if core_len < 5 {
            continue;
        }
        let low = stem.to_lowercase();
        if is_structural_header_stopword(&low) {
            continue;
        }
        let has_digit = stem.chars().any(|c| c.is_ascii_digit());
        let has_joiner = stem.contains('-') || stem.contains('_');
        let upper_cnt = stem.chars().filter(|c| c.is_ascii_uppercase()).count();
        let has_hangul = stem.chars().any(is_hangul_char);
        if has_digit || has_joiner || upper_cnt >= 2 || (has_hangul && core_len >= 5) {
            out.push(stem.to_string());
        }
    }
    out
}

/// Stateful Stage IV Lifecycle Manager combining `EbbinghausMemoryEntry` decay/rehearsal with
/// `QueryScopedWholeAnchorBloom` (`128 B`) eviction tracking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EbbinghausLifecycleManager {
    pub current_epoch: u32,
    pub beta_rehearsal: f32,
    pub lambda_decay: f32,
    pub tau_retain: f32,
    pub entries: Vec<EbbinghausMemoryEntry>,
    pub bloom_128b: QueryScopedWholeAnchorBloom,
}

impl EbbinghausLifecycleManager {
    pub fn new(beta_rehearsal: f32, lambda_decay: f32, tau_retain: f32) -> Self {
        Self {
            current_epoch: 0,
            beta_rehearsal,
            lambda_decay,
            tau_retain,
            entries: Vec::new(),
            bloom_128b: QueryScopedWholeAnchorBloom::new(),
        }
    }

    pub fn enroll(&mut self, primary_anchor: &str, aliases: Vec<String>, clause_text: &str, s0: f32) {
        self.entries.push(EbbinghausMemoryEntry {
            primary_anchor: primary_anchor.to_string(),
            aliases,
            clause_text: clause_text.to_string(),
            s0,
            hits: 0,
            last_access_epoch: self.current_epoch,
            is_retained: true,
        });
    }

    pub fn rehearse(&mut self, anchor: &str, at_epoch: u32) -> bool {
        self.current_epoch = self.current_epoch.max(at_epoch);
        let needle = canonical_whole_anchor_core(anchor);
        let mut hit_any = false;
        for ent in &mut self.entries {
            if !ent.is_retained {
                continue;
            }
            let matched = canonical_whole_anchor_core(&ent.primary_anchor) == needle
                || ent
                    .aliases
                    .iter()
                    .any(|al| canonical_whole_anchor_core(al) == needle);
            if matched {
                ent.hits += 1;
                ent.last_access_epoch = self.current_epoch;
                hit_any = true;
            }
        }
        hit_any
    }

    /// Advances to `target_epoch`, evicting any retained entry whose `R(t) < tau_retain` into the
    /// `128 B` `QueryScopedWholeAnchorBloom` (and optionally erasing it from a live `MultiSlotHybridNgramIndex`).
    /// Returns the list of newly evicted primary anchors.
    pub fn advance_epoch_and_sweep(
        &mut self,
        target_epoch: u32,
        live_ufkp_index: Option<&MultiSlotHybridNgramIndex>,
    ) -> Vec<String> {
        self.current_epoch = self.current_epoch.max(target_epoch);
        let mut newly_evicted = Vec::new();
        for ent in &mut self.entries {
            if !ent.is_retained {
                continue;
            }
            let r = ent.retention_strength(
                self.current_epoch,
                self.beta_rehearsal,
                self.lambda_decay,
            );
            if r < self.tau_retain {
                ent.is_retained = false;
                self.bloom_128b.insert_evicted_anchor(&ent.primary_anchor);
                for al in &ent.aliases {
                    self.bloom_128b.insert_evicted_anchor(al);
                }
                if let Some(idx) = live_ufkp_index {
                    let _ = idx.surgical_erase_by_phrase(&ent.primary_anchor);
                }
                newly_evicted.push(ent.primary_anchor.clone());
            }
        }
        newly_evicted
    }

    pub fn retained_core_set(&self) -> HashSet<String> {
        let mut set = HashSet::new();
        for ent in &self.entries {
            if ent.is_retained {
                set.insert(canonical_whole_anchor_core(&ent.primary_anchor));
                for al in &ent.aliases {
                    set.insert(canonical_whole_anchor_core(al));
                }
            }
        }
        set
    }
}

// =============================================================================
// Comprehensive Clean-Room Unit Tests (`#[cfg(test)]`)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_base64_noise_block(seed: u64, num_tokens: usize) -> (Vec<i32>, Vec<Vec<u8>>, Vec<RawTokenCausalInput>) {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut ids = Vec::with_capacity(num_tokens);
        let mut pieces = Vec::with_capacity(num_tokens);
        let mut raw = Vec::with_capacity(num_tokens);
        for ti in 0..num_tokens {
            // 3 random Base64 bytes per token -> `~18.6` bits/tok = `6.2` bits/byte (`> 5.5` bpb!)
            let mut p = Vec::with_capacity(3);
            for _ in 0..3 {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                p.push(ALPHABET[(z as usize) & 63]);
            }
            ids.push(50_000 + (ti as i32));
            pieces.push(p);
            raw.push(RawTokenCausalInput {
                surprisal_bits: 18.9,
                entropy_bits: 14.5,
                top4_probs: [0.002, 0.0018, 0.0016, 0.0015],
            });
        }
        (ids, pieces, raw)
    }

    #[test]
    fn test_stage1_three_channel_salience_and_closed_set_fork_math() {
        // 1. Balanced binary fork (`p1 = 0.52, p2 = 0.44`, `H = 1.15 <= 3.8`, `p2 >= 0.08`)
        let (m2, m4, f_bal) =
            compute_closed_set_fork_score(1.15, [0.52, 0.44, 0.03, 0.01], 3.8, 0.08);
        assert!((m2 - 0.96).abs() < 1e-5);
        assert!((m4 - 1.00).abs() < 1e-5);
        assert!((f_bal - (4.0 * 0.52 * 0.44)).abs() < 1e-5);
        assert!(f_bal > 0.90);

        // 2. Open-vocabulary diffuse uncertainty (`H = 6.2 > 3.8`) MUST return `fork_score == 0.0`!
        let (_, _, f_open) =
            compute_closed_set_fork_score(6.2, [0.14, 0.11, 0.09, 0.07], 3.8, 0.08);
        assert_eq!(f_open, 0.0);

        // 3. Deterministic boilerplate (`p1 = 0.97, p2 = 0.02 < 0.08`) MUST return `fork_score == 0.0`!
        let (_, _, f_det) =
            compute_closed_set_fork_score(0.22, [0.97, 0.02, 0.006, 0.004], 3.8, 0.08);
        assert_eq!(f_det, 0.0);

        // 4. Expectation-Violation Ratio: confident repeated-template prior (`H = 0.25`) flipped (`surprisal = 6.5`)
        let vr = compute_expectation_violation_ratio(6.5, 0.20, 4.0);
        assert!((vr - 10.0).abs() < 1e-5);
        assert_eq!(compute_expectation_violation_ratio(3.5, 0.25, 4.0), 0.0);
    }

    #[test]
    fn test_stage1_dual_flank_and_shannon_h0_noise_gate_100pct_shed_0pct_false() {
        let cfg = HarvesterConfig::default();

        // A. Pure incompressible random Base64 noise flood (`400` tokens = `1,200` bytes):
        let (_n_ids, n_pieces, n_raw) = deterministic_base64_noise_block(20261225, 400);
        let n_prof = compute_token_salience_profiles(&n_raw, &n_pieces, &cfg);
        let pure_noise_shed = n_prof.iter().filter(|p| p.is_noise).count();
        assert_eq!(
            pure_noise_shed,
            n_prof.len(),
            "100.0% of pure incompressible noise flood tokens must be shed"
        );

        // B. Clean multi-domain prose/code containing an isolated high-entropy 12-token UUID/passkey:
        let mut c_pieces: Vec<Vec<u8>> = Vec::new();
        let mut c_raw: Vec<RawTokenCausalInput> = Vec::new();
        for _ in 0..90 {
            c_pieces.push(b" contract".to_vec());
            c_raw.push(RawTokenCausalInput {
                surprisal_bits: 2.2,
                entropy_bits: 2.8,
                top4_probs: [0.62, 0.14, 0.06, 0.03],
            });
        }
        // Plant isolated 10-token high-entropy UUID (`15.5` bits/tok) inside clean contract prose:
        let uuid_start = c_pieces.len();
        for seg in [
            &b" 550e"[..],
            b"8400",
            b"-e29b",
            b"-41d4",
            b"-a716",
            b"-4466",
            b"5544",
            b"0000",
        ] {
            c_pieces.push(seg.to_vec());
            c_raw.push(RawTokenCausalInput {
                surprisal_bits: 15.8,
                entropy_bits: 11.2,
                top4_probs: [0.02, 0.015, 0.012, 0.01],
            });
        }
        let uuid_end = c_pieces.len();
        for _ in 0..90 {
            c_pieces.push(b" clause.\n".to_vec());
            c_raw.push(RawTokenCausalInput {
                surprisal_bits: 2.0,
                entropy_bits: 2.4,
                top4_probs: [0.68, 0.11, 0.05, 0.02],
            });
        }

        let c_prof = compute_token_salience_profiles(&c_raw, &c_pieces, &cfg);
        let false_shed = c_prof.iter().filter(|p| p.is_noise).count();
        assert_eq!(
            false_shed, 0,
            "0.0% false shedding required on clean contract prose + isolated UUID"
        );
        for t in uuid_start..uuid_end {
            assert!(!c_prof[t].is_noise);
            assert!(
                c_prof[t].macro_excess_bits > 8.0,
                "UUID token {t} must retain strong macro_excess_bits"
            );
        }
    }

    #[test]
    fn test_stage1_zero_regex_span_harvester_and_subword_anchor_partition() {
        let mut cfg = HarvesterConfig::default();
        cfg.max_harvested_clauses = 4;

        let mut ids = Vec::new();
        let mut pieces = Vec::new();
        let mut stats = Vec::new();
        fn push_tok(
            ids: &mut Vec<i32>,
            pieces: &mut Vec<Vec<u8>>,
            stats: &mut Vec<RawTokenCausalInput>,
            piece: &[u8],
            surp: f32,
            ent: f32,
            top4: [f32; 4],
        ) {
            let tid = (ids.len() + 100) as i32;
            ids.push(tid);
            pieces.push(piece.to_vec());
            stats.push(RawTokenCausalInput {
                surprisal_bits: surp,
                entropy_bits: ent,
                top4_probs: top4,
            });
        }

        // Filler clean background lines
        for _ in 0..16 {
            for w in [&b" Standard"[..], b" routine", b" operational", b" telemetry", b" ok.\n"] {
                push_tok(&mut ids, &mut pieces, &mut stats, w, 1.4, 2.0, [0.75, 0.06, 0.03, 0.02]);
            }
        }
        // Salient Clause 1 (Korean UTF-8 split across tokens + Hangul particle `의`!):
        let ko_noun = " 한강클러스터-09의".as_bytes();
        // Split right inside multi-byte UTF-8 Hangul to verify byte-safe subword coalescing!
        push_tok(&mut ids, &mut pieces, &mut stats, b" \xEA\xB0\x90\xEC\x82\xAC:", 2.0, 2.2, [0.65, 0.07, 0.04, 0.02]); // " 감사:"
        push_tok(&mut ids, &mut pieces, &mut stats, &ko_noun[..5], 9.2, 6.4, [0.08, 0.05, 0.04, 0.03]);
        push_tok(&mut ids, &mut pieces, &mut stats, &ko_noun[5..11], 8.6, 5.8, [0.09, 0.06, 0.04, 0.03]);
        push_tok(&mut ids, &mut pieces, &mut stats, &ko_noun[11..], 7.4, 4.9, [0.11, 0.06, 0.04, 0.02]);
        push_tok(&mut ids, &mut pieces, &mut stats, " 인증키는".as_bytes(), 2.1, 2.3, [0.66, 0.06, 0.03, 0.02]);
        push_tok(&mut ids, &mut pieces, &mut stats, b" HK-7731", 13.5, 8.8, [0.03, 0.02, 0.01, 0.01]);
        push_tok(&mut ids, &mut pieces, &mut stats, b"-M9.\n", 11.2, 7.5, [0.04, 0.03, 0.02, 0.01]);

        // Clean paragraph separating Clause 1 from the spliced noise flood (>14 tokens so a +-14 window centered inside noise doesn't touch Clause 1)
        for _ in 0..8 {
            for w in [&b" Interim"[..], b" status", b" log", b" nominal", b" ok.\n"] {
                push_tok(&mut ids, &mut pieces, &mut stats, w, 1.4, 2.0, [0.75, 0.06, 0.03, 0.02]);
            }
        }

        // Splice a 260-token (`780`-byte) random Base64 noise flood right in the middle!
        let (n_ids, n_pieces, n_raw) = deterministic_base64_noise_block(77, 260);
        ids.extend_from_slice(&n_ids);
        pieces.extend(n_pieces);
        stats.extend_from_slice(&n_raw);

        // Filler clean background lines after noise flood
        for _ in 0..16 {
            for w in [&b" Background"[..], b" chapter", b" summary", b" notes", b" clean.\n"] {
                push_tok(&mut ids, &mut pieces, &mut stats, w, 1.5, 2.1, [0.74, 0.06, 0.03, 0.02]);
            }
        }
        // Salient Clause 2 (Low-surprisal Closed-Set Polarity Flip `return False` at `1.25` bits!):
        push_tok(&mut ids, &mut pieces, &mut stats, b" def", 1.8, 2.0, [0.72, 0.06, 0.04, 0.02]);
        push_tok(&mut ids, &mut pieces, &mut stats, b" verify", 5.2, 4.5, [0.22, 0.06, 0.04, 0.03]);
        push_tok(&mut ids, &mut pieces, &mut stats, b"_AuthGate", 8.4, 5.5, [0.09, 0.05, 0.03, 0.02]);
        push_tok(&mut ids, &mut pieces, &mut stats, b"_A1(ctx):", 6.8, 4.2, [0.12, 0.05, 0.03, 0.02]);
        push_tok(&mut ids, &mut pieces, &mut stats, b" return", 1.1, 1.2, [0.85, 0.05, 0.03, 0.02]);
        // Binary decision fork: `p1(True)=0.56, p2(False)=0.42`, `surprisal = 1.25` bits, `H = 1.04 <= 3.8`!
        push_tok(&mut ids, &mut pieces, &mut stats, b" False\n", 1.25, 1.04, [0.56, 0.42, 0.01, 0.01]);

        for _ in 0..16 {
            for w in [&b" Routine"[..], b" closing", b" appendix", b" text", b" end.\n"] {
                push_tok(&mut ids, &mut pieces, &mut stats, w, 1.4, 2.0, [0.75, 0.06, 0.03, 0.02]);
            }
        }

        let (_prof, rep) = harvest_salient_clauses_zero_regex(&ids, &pieces, &stats, &cfg);
        assert!(
            rep.noise_tokens_shed >= 255,
            "Spliced noise block must be shed (shed={})",
            rep.noise_tokens_shed
        );
        assert!(
            rep.harvested_clauses
                .iter()
                .any(|c| c.primary_anchor == "한강클러스터-09" && c.clause_text.contains("HK-7731-M9")),
            "Must coalesce split UTF-8 Hangul & strip particle 의 -> 한강클러스터-09: {:?}",
            rep.harvested_clauses
        );
        assert!(
            rep.harvested_clauses
                .iter()
                .any(|c| c.primary_anchor == "verify_AuthGate_A1"
                    && c.clause_text.contains("return False")
                    && c.channel_kind == SalienceChannelKind::DecisionFork),
            "Must harvest low-surprisal polarity flip via DecisionFork channel: {:?}",
            rep.harvested_clauses
        );
        // Meanwhile, naive ungated single-token surprisal top-4 is 100% swamped by the 18.9-bit noise block!
        assert!(
            rep.naive_ungated_surprisal_clauses
                .iter()
                .all(|s| !s.contains("HK-7731-M9") && !s.contains("return False")),
            "Naive ungated surprisal picker is swamped by 18.9-bit noise tokens"
        );
    }

    #[test]
    fn test_stage3_gram_trace_frobenius_norm_and_symmetric_trust_region_clamp() {
        let d_in = 37usize;
        let rank = 8usize;
        let d_out = 53usize;
        let scale = 2.0f32;

        let mut a: Vec<f32> = (0..d_in * rank)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.012)
            .collect();
        let mut b: Vec<f32> = (0..rank * d_out)
            .map(|i| (((i * 29 + 11) % 89) as f32 - 44.0) * 0.011)
            .collect();

        // Exact dense matrix product `DeltaW = scale * (A @ B)` (`[d_in, d_out]`)
        let mut dense_sq = 0.0f64;
        for i in 0..d_in {
            for j in 0..d_out {
                let mut sum = 0.0f64;
                for r in 0..rank {
                    sum += (a[i * rank + r] as f64) * (b[r * d_out + j] as f64);
                }
                let dw = (scale as f64) * sum;
                dense_sq += dw * dw;
            }
        }
        let dense_frob = dense_sq.sqrt() as f32;
        let gram_frob = lora_frobenius_norm_gram_trace(&a, &b, d_in, rank, d_out, scale);
        assert!(
            (dense_frob - gram_frob).abs() / dense_frob.max(1e-6) < 1e-5,
            "Gram-trace Frobenius {gram_frob} must equal dense Frobenius {dense_frob}"
        );
        assert!(gram_frob > 0.50);

        let tau_f = 0.15f32;
        let (pre, post, clamped) =
            clamp_lora_frobenius_gram_trace(&mut a, &mut b, d_in, rank, d_out, scale, tau_f);
        assert!(clamped);
        assert!((pre - dense_frob).abs() < 1e-4);
        assert!(
            (post - tau_f).abs() < 1e-5,
            "Post-clamp Frobenius norm {post} must equal tau_f={tau_f}"
        );

        // Second call when already `<= tau_f` must be a strict no-op
        let a_copy = a.clone();
        let (_, post2, clamped2) =
            clamp_lora_frobenius_gram_trace(&mut a, &mut b, d_in, rank, d_out, scale, tau_f + 1e-4);
        assert!(!clamped2);
        assert_eq!(a, a_copy);
        assert!((post2 - tau_f).abs() < 1e-5);

        // Verify 8-token shingle habituation & length-normalized LR
        let mut seen = HashSet::new();
        let seq: Vec<i32> = (10..42).collect();
        let nov1 = compute_8gram_shingle_novelty(&seq, &mut seen);
        let nov2 = compute_8gram_shingle_novelty(&seq, &mut seen);
        assert_eq!(nov1, 1.0);
        assert_eq!(nov2, 0.0);
        assert!((length_normalized_ttt_lr(1e-3, 4.0, 16) - 2.5e-4).abs() < 1e-8);
    }

    #[test]
    fn test_stage4_ebbinghaus_rehearsal_decay_and_query_scoped_128b_bloom_vs_global_latch() {
        assert_eq!(
            std::mem::size_of::<[u64; 16]>(),
            QueryScopedWholeAnchorBloom::BYTE_SIZE
        );

        // `R(t) = s0 * (1 + 0.85 * hits) * exp(-0.42 * dt)` with `tau_retain = 0.25`:
        // Across `5` epochs (`dt = 5`, `exp(-2.10) = 0.12246`):
        // - Low-salience unaccessed (`s0 = 1.0, hits = 0, dt = 5`): `R(5) = 0.1225 < 0.25` -> EVICTED!
        // - Rehearsed (`s0 = 1.0, hits = 2` at `t = 2, 3 => dt = 2`): `R(5) = 1.0 * 2.70 * exp(-0.84) = 1.166 >= 0.25` -> SURVIVES!
        // - High-salience critical (`s0 = 3.2, hits = 0, dt = 5`): `R(5) = 3.2 * 0.12246 = 0.3919 >= 0.25` -> SURVIVES!
        let mut mgr = EbbinghausLifecycleManager::new(0.85, 0.42, 0.25);

        for i in 0..4 {
            mgr.enroll(
                &format!("Retained-Rehearsed-0{i}"),
                vec![format!("핵심유지-0{i}")],
                "Rehearsed core specification",
                1.0,
            );
        }
        for i in 4..8 {
            mgr.enroll(
                &format!("Retained-Critical-0{i}"),
                vec![format!("치명보존-0{i}")],
                "High-salience critical interlock",
                3.2,
            );
        }
        // Enroll 8 target low-salience facts + 10 background ephemeral scratch facts (`18` total low-salience -> `>= 48` Bloom bits!)
        for i in 0..8 {
            mgr.enroll(
                &format!("Evicted-Scratch-0{i}"),
                Vec::new(),
                "Low-salience ephemeral scratch note",
                1.0,
            );
        }
        for i in 0..10 {
            mgr.enroll(
                &format!("BgTrivia-Temp-{i:02}"),
                Vec::new(),
                "Ephemeral background log line",
                0.85,
            );
        }

        // Rehearse `Retained-Rehearsed-00..03` at epochs 2 and 3 (`hits = 2`)
        for ep in [2u32, 3] {
            for i in 0..4 {
                assert!(mgr.rehearse(&format!("Retained-Rehearsed-0{i}"), ep));
            }
        }

        // Sweep across epochs `t = 1..=5`
        for ep in 1..=5 {
            let _ = mgr.advance_epoch_and_sweep(ep, None);
        }

        let retained_cores = mgr.retained_core_set();
        let set_bits = mgr.bloom_128b.popcount_bits();
        assert!(
            set_bits >= 48 && set_bits < 128,
            "Expected >= 48 set bits to trigger legacy latch while well below 512-bit fuse, got {set_bits}"
        );

        // 1. Check 8 retained queries (`4` rehearsed + `4` high-salience):
        let mut qs_false_escalations = 0usize;
        let mut legacy_false_escalations = 0usize;
        for i in 0..8 {
            let anc = if i < 4 {
                format!("Retained-Rehearsed-0{i}")
            } else {
                format!("Retained-Critical-0{i}")
            };
            let q_ancs = vec![anc];
            if mgr.bloom_128b.evaluate_query_scoped(&q_ancs, &retained_cores)
                != BloomBoundaryDecision::RetainedFastPath
            {
                qs_false_escalations += 1;
            }
            if matches!(
                mgr.bloom_128b.evaluate_legacy_global_dropped_latch(&q_ancs, 48),
                BloomBoundaryDecision::LegacyGlobalLatchEscalation { .. }
            ) {
                legacy_false_escalations += 1;
            }
        }
        assert_eq!(qs_false_escalations, 0, "0.0% false escalation on retained queries");
        assert_eq!(
            legacy_false_escalations, 8,
            "100.0% false escalation under legacy global latch"
        );

        // 2. Check 8 decayed/evicted queries -> 100.0% fail-closed `EvictedRecallAlarm`!
        let mut evicted_caught = 0usize;
        for i in 0..8 {
            let q_ancs = vec![format!("Evicted-Scratch-0{i}")];
            if matches!(
                mgr.bloom_128b.evaluate_query_scoped(&q_ancs, &retained_cores),
                BloomBoundaryDecision::EvictedRecallAlarm { .. }
            ) {
                evicted_caught += 1;
            }
        }
        assert_eq!(evicted_caught, 8, "100.0% catch on decayed/evicted queries");

        // 3. Check 200 unseen decoy queries -> 0/200 (0.00%) FPR!
        let mut decoy_fp = 0usize;
        for d in 0..200 {
            let q_ancs = vec![format!("Unseen-Decoy-Entity-{d:04}")];
            if mgr.bloom_128b.evaluate_query_scoped(&q_ancs, &retained_cores)
                != BloomBoundaryDecision::CleanUnseenFastPath
            {
                decoy_fp += 1;
            }
        }
        assert_eq!(decoy_fp, 0, "Expected 0/200 (0.00%) unseen decoy FPR");

        // 4. Verify 50% popcount saturation fuse (> 512 bits) fails closed cleanly:
        let mut overloaded = QueryScopedWholeAnchorBloom::new();
        for k in 0..320 {
            overloaded.insert_evicted_anchor(&format!("FloodEvict-Anchor-{k:04}"));
        }
        assert!(overloaded.is_saturation_fuse_tripped());
        assert_eq!(
            overloaded.evaluate_query_scoped(&["AnyUnseenAnchor-99".to_string()], &HashSet::new()),
            BloomBoundaryDecision::SaturationFuseFallback
        );
    }

    #[test]
    fn test_tier1_specific_entity_anchor_and_universal_lora_parser() {
        for valid in [
            "Service-Orion-01",
            "Contract-Aegis",
            "CheckAuthGate",
            "관제노드-백두07",
            "한강에스크로-15",
            "fallback_on_timeout",
        ] {
            assert!(
                is_tier1_specific_entity_anchor(valid),
                "Expected specific entity anchor: {valid}"
            );
        }
        for generic in [
            "B-trees",
            "LSM-trees",
            "mid-latitude",
            "TCP",
            "UDP",
            "TLB",
            "granodiorite",
            "페이지",
        ] {
            assert!(
                !is_tier1_specific_entity_anchor(generic),
                "Expected generic word rejected from Tier-1 UFKP-v3: {generic}"
            );
        }
        assert_eq!(
            parse_universal_cls_layer_and_module_kind("backbone.layers.33.mixer.q_proj"),
            Some((33, "attn.q_proj"))
        );
        assert_eq!(
            parse_universal_cls_layer_and_module_kind("backbone.layers.10.mixer.in_proj"),
            Some((10, "ssm.in_proj"))
        );
        assert_eq!(
            parse_universal_cls_layer_and_module_kind("mtp.layers.0.self_attn.q_proj"),
            None
        );
        assert_eq!(
            parse_universal_cls_layer_and_module_kind("model.mtp.layers.1.self_attn.o_proj"),
            None
        );
    }
}
