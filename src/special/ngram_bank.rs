// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Router-Switched Dynamic N-Gram & Few-Shot Response-Format Cartridges (`/v1/special/ngram_banks`).
//!
//! Bridges two complementary zero-training N-gram mechanisms in `mlxcel`:
//! 1. **Lossless Speculative N-Gram Drafting (`--draft-kind prompt-lookup`)**:
//!    Prepends `bank.seed_tokens` (pre-tokenized domain / few-shot schema exemplars) into
//!    `PromptLookupDrafter::prefill_from_target_hidden` with **0 extra prompt KV tokens** and
//!    **0.00 target distribution drift** (100% verified by the target LLM).
//! 2. **Zero-Prompt Few-Shot Response-Format Shaping (`logit_scale > 0`)**:
//!    Compiles multi-order (`1..=max_order`) suffix transition tables AND opening-token schema
//!    anchors from few-shot exemplars, weighting transitions by **cross-exemplar document
//!    frequency (`min_exemplar_df`)** so shared format structure (e.g. JSON keys `{"diagnosis": "`,
//!    `", "mechanism": "` or Markdown/SOAP table headers) receives strong logit guidance while
//!    exemplar-specific content words (`df == 1`) are left free for the LLM to answer the query!
//! 3. **0ms MoE-Router Auto-Switching (`ProfileSpec.auto_router_ngram`)**:
//!    At the end of prefill (before token #0 is sampled!), matches the prompt's MoE router
//!    signature against enrolled domain prototypes and automatically attaches the winning
//!    domain's `CompiledNgramBank` (and optional `router_profile_map` `.ple` / `moe_overrides`
//!    decode profile) to the sequence!

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use anyhow::{Result, bail};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::sampling::TokenBiasMap;
use serde::{Deserialize, Serialize};

use crate::tokenizer::MlxcelTokenizer;

use super::moe_router::{
    MoeDispatchRecord, classify_captured_visits, record_dispatch, take_captured_moe_visits,
};
use super::registry::ResolvedProfile;

fn default_max_order() -> usize {
    4
}

fn default_opening_steps() -> usize {
    2
}

fn default_min_exemplar_df() -> usize {
    1
}

fn default_df_power() -> f32 {
    1.0
}

fn default_max_targets_per_ctx() -> usize {
    8
}

/// Declarative N-gram / few-shot response-format bank submitted to `POST /v1/special/ngram_banks`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NgramBankSpec {
    pub name: String,
    /// Optional MoE router prototype domain label that automatically selects this bank when
    /// `ProfileSpec.auto_router_ngram` is enabled (e.g. `"clinical"`, `"math"`, `"code"`).
    #[serde(default)]
    pub domain_label: Option<String>,
    /// Few-shot response exemplars or domain reference snippets (tokenized into `seed_tokens`
    /// and suffix transition n-grams).
    pub exemplars: Vec<String>,
    /// Maximum suffix context order `n` (`1..=6`, default `4`).
    #[serde(default = "default_max_order")]
    pub max_order: usize,
    /// Step-by-step logit guidance scale (`0.0` = lossless speculative `PromptLookup` seeding only;
    /// `> 0.0`, e.g. `6.0..14.0` = active zero-prompt few-shot format shaping).
    #[serde(default)]
    pub logit_scale: f32,
    /// Number of initial decode steps (`0..opening_steps`) receiving exemplar opening-prefix
    /// logit guidance (default `2`, e.g. steering token #0 into `{\n` or `| `).
    #[serde(default = "default_opening_steps")]
    pub opening_steps: usize,
    /// Minimum number of distinct exemplars (`1..=exemplars.len()`) in which a transition
    /// `(context -> next_token)` must appear to emit active logit guidance (`logit_scale > 0`).
    /// Setting `min_exemplar_df: 2` (or `exemplars.len()`) automatically extracts the **pure
    /// response-format skeleton** shared across few-shot examples while ignoring example-specific
    /// content tokens! (`seed_tokens` for lossless `PromptLookup` always retains all exemplars.)
    #[serde(default = "default_min_exemplar_df")]
    pub min_exemplar_df: usize,
    /// Exponent on `(df / num_exemplars)^df_power` weighting transition bonuses (default `1.0`).
    #[serde(default = "default_df_power")]
    pub df_power: f32,
    /// Cap on guided target tokens per suffix context (default `8`).
    #[serde(default = "default_max_targets_per_ctx")]
    pub max_targets_per_ctx: usize,
}

#[derive(Debug, Clone)]
pub struct CompiledNgramBank {
    pub spec: NgramBankSpec,
    /// Concatenated exemplar tokens (separated by newline token) fed into `PromptLookupDrafter`
    /// as external 0-KV seed context.
    pub seed_tokens: Vec<i32>,
    /// Single-token open-thought markers (`<think>`, `<|channel>`) so logit guidance stays
    /// silent inside internal chain-of-thought blocks.
    pub open_thought_tokens: Vec<i32>,
    /// Single-token close-thought markers (`</think>`, `<channel|>`) resetting visible step `0`.
    pub close_thought_tokens: Vec<i32>,
    /// Leading whitespace/newline tokens immediately following `</think>` / `<channel|>`.
    pub post_thought_ws_tokens: Vec<i32>,
    /// Alphanumeric schema-key / identifier tokens (prevented from repeating across JSON/table fields).
    pub identifier_tokens: HashSet<i32>,
    /// Position-indexed opening token biases for `step < opening_steps`: `step -> [(tok_id, weight)]`
    /// where `weight` is in `(0, 1]` before multiplying by `spec.logit_scale`.
    pub opening_priors: Vec<Vec<(i32, f32)>>,
    /// Suffix transition map: `context_tokens (len 1..=max_order) -> [(next_tok_id, weight)]`
    /// where `weight` is in `(0, 1]` before multiplying by `spec.logit_scale`.
    pub transitions: HashMap<Vec<i32>, Vec<(i32, f32)>>,
    pub total_exemplar_tokens: usize,
    pub retained_contexts: usize,
    pub retained_transitions: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct NgramBankSummary {
    pub name: String,
    pub domain_label: Option<String>,
    pub num_exemplars: usize,
    pub max_order: usize,
    pub logit_scale: f32,
    pub opening_steps: usize,
    pub min_exemplar_df: usize,
    pub seed_tokens_len: usize,
    pub retained_contexts: usize,
    pub retained_transitions: usize,
}

impl CompiledNgramBank {
    pub fn summary(&self) -> NgramBankSummary {
        NgramBankSummary {
            name: self.spec.name.clone(),
            domain_label: self.spec.domain_label.clone(),
            num_exemplars: self.spec.exemplars.len(),
            max_order: self.spec.max_order,
            logit_scale: self.spec.logit_scale,
            opening_steps: self.spec.opening_steps,
            min_exemplar_df: self.spec.min_exemplar_df,
            seed_tokens_len: self.seed_tokens.len(),
            retained_contexts: self.retained_contexts,
            retained_transitions: self.retained_transitions,
        }
    }

    pub fn compile(tokenizer: &MlxcelTokenizer, mut spec: NgramBankSpec) -> Result<Self> {
        let name = spec.name.trim().to_string();
        if name.is_empty() {
            bail!("N-gram bank 'name' must be non-empty");
        }
        spec.name = name;
        if spec.exemplars.is_empty() {
            bail!("N-gram bank '{}' requires at least one exemplar", spec.name);
        }
        spec.max_order = spec.max_order.clamp(1, 6);
        let num_ex = spec.exemplars.len();
        let eff_min_df = spec.min_exemplar_df.clamp(1, num_ex);
        spec.min_exemplar_df = eff_min_df;
        let max_targets = spec.max_targets_per_ctx.clamp(1, 32);

        let sep_tokens: Vec<i32> = tokenizer
            .encode("\n", false)
            .unwrap_or_default()
            .into_iter()
            .map(|t| t as i32)
            .collect();

        let mut open_thought_tokens = Vec::new();
        for marker in ["<think>", "<|channel>", "<|thought|>"] {
            if let Ok(ids) = tokenizer.encode(marker, false)
                && !ids.is_empty()
            {
                let first_id = ids[0] as i32;
                if !open_thought_tokens.contains(&first_id) {
                    open_thought_tokens.push(first_id);
                }
            }
        }
        let mut close_thought_tokens = Vec::new();
        for marker in ["</think>", "<channel|>"] {
            if let Ok(ids) = tokenizer.encode(marker, false)
                && ids.len() == 1
            {
                let cid = ids[0] as i32;
                if !close_thought_tokens.contains(&cid) {
                    close_thought_tokens.push(cid);
                }
            }
        }
        let mut post_thought_ws_tokens = Vec::new();
        for ws in ["\n", "\n\n", "\r\n"] {
            if let Ok(ids) = tokenizer.encode(ws, false)
                && ids.len() == 1
            {
                let wid = ids[0] as i32;
                if !post_thought_ws_tokens.contains(&wid) {
                    post_thought_ws_tokens.push(wid);
                }
            }
        }

        let mut encoded_exemplars: Vec<Vec<i32>> = Vec::with_capacity(num_ex);
        let mut seed_tokens: Vec<i32> = Vec::new();
        let mut total_toks = 0usize;

        for (idx, ex) in spec.exemplars.iter().enumerate() {
            // `add_special_tokens = false` so exemplars carry pure response tokens (no `<bos>`!).
            let ids: Vec<i32> = tokenizer
                .encode(ex, false)?
                .into_iter()
                .map(|t| t as i32)
                .collect();
            if ids.is_empty() {
                continue;
            }
            if idx > 0 && !sep_tokens.is_empty() {
                seed_tokens.extend_from_slice(&sep_tokens);
            }
            seed_tokens.extend_from_slice(&ids);
            total_toks += ids.len();
            encoded_exemplars.push(ids);
        }
        if encoded_exemplars.is_empty() {
            bail!("all exemplars in N-gram bank '{}' encoded to 0 tokens", spec.name);
        }

        let n_valid_ex = encoded_exemplars.len();
        let min_df = eff_min_df.min(n_valid_ex);

        // 1. Opening-step priors (`step = 0..opening_steps`)
        let mut opening_priors: Vec<Vec<(i32, f32)>> = Vec::with_capacity(spec.opening_steps);
        for step in 0..spec.opening_steps {
            let mut counts: HashMap<i32, usize> = HashMap::new();
            for ex in &encoded_exemplars {
                if let Some(&tok) = ex.get(step) {
                    *counts.entry(tok).or_insert(0) += 1;
                }
            }
            let mut step_priors: Vec<(i32, f32)> = counts
                .into_iter()
                .filter(|&(_, df)| df >= min_df)
                .map(|(tok, df)| {
                    let frac = (df as f32) / (n_valid_ex as f32);
                    (tok, frac.powf(spec.df_power.max(0.0)))
                })
                .collect();
            step_priors.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            step_priors.truncate(max_targets);
            opening_priors.push(step_priors);
        }

        // 2. Multi-order suffix transitions weighted by conditional probability * cross-exemplar DF!
        // `ctx -> next_tok -> (total_count, exemplar_set, sum_rel_pos)`
        let mut raw_ctx: HashMap<Vec<i32>, HashMap<i32, (usize, HashSet<usize>, f32)>> = HashMap::new();
        for (ex_idx, ex) in encoded_exemplars.iter().enumerate() {
            let ex_len = ex.len().max(1) as f32;
            for pos in 1..ex.len() {
                let next_tok = ex[pos];
                let rel_pos = (pos as f32) / ex_len;
                let max_k = spec.max_order.min(pos);
                for k in 1..=max_k {
                    let ctx = ex[pos - k..pos].to_vec();
                    let entry = raw_ctx
                        .entry(ctx)
                        .or_default()
                        .entry(next_tok)
                        .or_insert_with(|| (0, HashSet::new(), 0.0));
                    entry.0 += 1;
                    entry.1.insert(ex_idx);
                    entry.2 += rel_pos;
                }
            }
        }

        let mut transitions: HashMap<Vec<i32>, Vec<(i32, f32)>> = HashMap::new();
        let mut unique_target_tokens: HashSet<i32> = HashSet::new();
        let mut retained_transitions = 0usize;
        for (ctx, next_map) in raw_ctx {
            let total_ctx_hits: usize = next_map.values().map(|(cnt, _, _)| *cnt).sum();
            if total_ctx_hits == 0 {
                continue;
            }
            // Longer context orders get higher specificity factor (`0.65 .. 1.00`)
            let order_factor =
                0.65 + 0.35 * ((ctx.len() as f32) / (spec.max_order.max(1) as f32));
            let mut list: Vec<(i32, f32)> = next_map
                .into_iter()
                .filter_map(|(tok, (cnt, ex_set, pos_sum))| {
                    let df = ex_set.len();
                    if df < min_df {
                        return None;
                    }
                    let cond_p = (cnt as f32) / (total_ctx_hits as f32);
                    let df_ratio = (df as f32) / (n_valid_ex as f32);
                    let mean_rel_pos = (pos_sum / (cnt.max(1) as f32)).clamp(0.0, 1.0);
                    // Preserve left-to-right schema key ordering across shared delimiters like `", "`!
                    let pos_order_factor = 1.05 - 0.18 * mean_rel_pos;
                    let weight = order_factor
                        * pos_order_factor
                        * cond_p.sqrt()
                        * df_ratio.powf(spec.df_power.max(0.0));
                    (weight > 1e-3).then_some((tok, weight))
                })
                .collect();
            if !list.is_empty() {
                list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                list.truncate(max_targets);
                for &(tok, _) in &list {
                    unique_target_tokens.insert(tok);
                }
                retained_transitions += list.len();
                transitions.insert(ctx, list);
            }
        }

        let mut identifier_tokens = HashSet::new();
        for tok in unique_target_tokens {
            if tok >= 0
                && let Ok(piece) = tokenizer.decode(&[tok as u32], false)
                && piece.chars().any(char::is_alphanumeric)
            {
                identifier_tokens.insert(tok);
            }
        }

        let retained_contexts = transitions.len();
        Ok(Self {
            spec,
            seed_tokens,
            open_thought_tokens,
            close_thought_tokens,
            post_thought_ws_tokens,
            identifier_tokens,
            opening_priors,
            transitions,
            total_exemplar_tokens: total_toks,
            retained_contexts,
            retained_transitions,
        })
    }

    /// Compute active `(token_id, delta_logit)` entries for the next decode step given
    /// `prompt_tokens` and `generated_tokens` emitted so far.
    ///
    /// Automatically skips internal `<think>...</think>` or `<|channel>thought...<channel|>`
    /// spans so chain-of-thought is never corrupted and `visible_step == 0` fires cleanly on
    /// the first visible response token!
    pub fn compute_step_biases(&self, prompt_tokens: &[i32], generated_tokens: &[i32]) -> Vec<(i32, f32)> {
        if self.spec.logit_scale <= 0.0 || !self.spec.logit_scale.is_finite() {
            return Vec::new();
        }

        // Determine visible response slice (`visible_generated`):
        // - If generation opened a thought channel (`<think>` or `<|channel>`) and has NOT yet
        //   emitted `</think>` or `<channel|>`, stay completely silent (`0` bias).
        // - Once closed, measure `visible_step` from the first non-newline token after the close marker!
        let visible_generated: &[i32] = if let Some(&first_gen) = generated_tokens.first()
            && self.open_thought_tokens.contains(&first_gen)
        {
            let Some(close_pos) = generated_tokens
                .iter()
                .rposition(|t| self.close_thought_tokens.contains(t))
            else {
                return Vec::new();
            };
            let mut ans_start = close_pos + 1;
            while ans_start < generated_tokens.len()
                && self.post_thought_ws_tokens.contains(&generated_tokens[ans_start])
            {
                ans_start += 1;
            }
            &generated_tokens[ans_start..]
        } else {
            generated_tokens
        };

        let scale = self.spec.logit_scale;
        let opening_scale = if scale >= 8.0 {
            (scale * 2.4).max(34.0)
        } else {
            (scale * 1.65).max(scale)
        };
        let step = visible_generated.len();
        let mut combined: HashMap<i32, f32> = HashMap::new();

        // Opening delimiter / schema header guidance at `visible_step < opening_steps`
        if step < self.opening_priors.len() {
            let eff_open_scale = if step == 0 { opening_scale } else { scale * 1.4 };
            for &(tok, w) in &self.opening_priors[step] {
                if self.identifier_tokens.contains(&tok) && visible_generated.contains(&tok) {
                    continue;
                }
                let bonus = eff_open_scale * w;
                let cur = combined.entry(tok).or_insert(0.0);
                if bonus > *cur {
                    *cur = bonus;
                }
            }
        }

        // Longest-first suffix match over `visible_generated` once visible tokens exist!
        let history: &[i32] = if !visible_generated.is_empty() {
            visible_generated
        } else if generated_tokens.is_empty() {
            prompt_tokens
        } else {
            &[]
        };

        if !history.is_empty() {
            let max_k = self.spec.max_order.min(history.len());
            for k in (1..=max_k).rev() {
                let suffix = &history[history.len() - k..];
                if let Some(targets) = self.transitions.get(suffix) {
                    let mut emitted_any = false;
                    for &(tok, w) in targets {
                        if self.identifier_tokens.contains(&tok) && visible_generated.contains(&tok)
                        {
                            continue;
                        }
                        let bonus = scale * w;
                        let cur = combined.entry(tok).or_insert(0.0);
                        if bonus > *cur {
                            *cur = bonus;
                        }
                        emitted_any = true;
                    }
                    if emitted_any {
                        break;
                    }
                }
            }
        }

        combined.into_iter().collect()
    }
}

// ── Global N-Gram Bank Store & Per-Sequence Runtime Bindings ─────────────────

struct SequenceNgramRuntime {
    bank: Arc<CompiledNgramBank>,
    /// Previous step's injected `(token_id, original_bias_if_any)` so we restore `TokenBiasMap`
    /// cleanly on every step without touching `-inf` suppressions or user `logit_bias`!
    prev_overlaid: Vec<(i32, Option<f32>)>,
}

static NGRAM_BANKS: OnceLock<RwLock<BTreeMap<String, Arc<CompiledNgramBank>>>> = OnceLock::new();
static SEQ_NGRAM_STATE: OnceLock<Mutex<HashMap<SequenceId, SequenceNgramRuntime>>> = OnceLock::new();

fn bank_store() -> &'static RwLock<BTreeMap<String, Arc<CompiledNgramBank>>> {
    NGRAM_BANKS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn seq_store() -> &'static Mutex<HashMap<SequenceId, SequenceNgramRuntime>> {
    SEQ_NGRAM_STATE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn upsert_compiled_bank(bank: CompiledNgramBank) -> NgramBankSummary {
    let summary = bank.summary();
    let name = bank.spec.name.clone();
    if let Ok(mut g) = bank_store().write() {
        g.insert(name, Arc::new(bank));
    }
    summary
}

pub fn delete_bank(name: &str) -> bool {
    bank_store()
        .write()
        .ok()
        .and_then(|mut g| g.remove(name))
        .is_some()
}

pub fn get_bank(name: &str) -> Option<Arc<CompiledNgramBank>> {
    bank_store().read().ok()?.get(name).cloned()
}

pub fn find_bank_for_domain(domain: &str) -> Option<Arc<CompiledNgramBank>> {
    let guard = bank_store().read().ok()?;
    if let Some(exact) = guard.get(domain) {
        return Some(Arc::clone(exact));
    }
    guard
        .values()
        .find(|b| b.spec.domain_label.as_deref() == Some(domain))
        .cloned()
}

pub fn list_banks_json() -> serde_json::Value {
    let summaries: Vec<NgramBankSummary> = bank_store()
        .read()
        .map(|g| g.values().map(|b| b.summary()).collect())
        .unwrap_or_default();
    serde_json::json!({
        "count": summaries.len(),
        "banks": summaries,
    })
}

/// Called in `BatchScheduler::finish_prefill` BEFORE `step_row(..., first_token = true)` so both
/// token #0 sampling (`logit_scale > 0`) and `prime_prompt_lookup` (`seed_tokens`) receive the
/// statically bound or MoE-router auto-selected N-gram bank!
pub fn bind_sequence_at_prefill_end(
    seq_id: SequenceId,
    special_profile: &mut Option<Arc<ResolvedProfile>>,
) {
    let captured = if super::moe_router::is_moe_capture_active() {
        take_captured_moe_visits()
    } else {
        take_captured_moe_visits()
    };

    let Some(prof) = special_profile.as_ref().cloned() else {
        return;
    };

    let mut selected_bank: Option<Arc<CompiledNgramBank>> = None;
    let mut promoted_profile_name: Option<String> = None;

    if (prof.spec.auto_router_ngram || !prof.spec.router_profile_map.is_empty())
        && !captured.is_empty()
    {
        let mean_nh = captured
            .iter()
            .map(|v| v.normalized_mean_entropy)
            .sum::<f32>()
            / (captured.len() as f32);

        if let Some((win_dom, win_cos, run_dom, run_cos, scores)) =
            classify_captured_visits(&captured)
        {
            if prof.spec.auto_router_ngram {
                selected_bank = match prof.spec.router_ngram_map.get(&win_dom) {
                    Some(bank_name) => get_bank(bank_name),
                    None => find_bank_for_domain(&win_dom),
                };
            }
            if let Some(target_prof_name) = prof.spec.router_profile_map.get(&win_dom)
                && let Some(target_prof) = super::global_registry().resolve(target_prof_name)
                && !target_prof.has_layer_loops()
            {
                promoted_profile_name = Some(target_prof_name.clone());
                *special_profile = Some(Arc::clone(&target_prof));
                super::set_active_profile(Some(target_prof));
            }

            record_dispatch(MoeDispatchRecord {
                seq_id: seq_id.as_u64(),
                winning_domain: Some(win_dom),
                winning_cosine: (win_cos * 10000.0).round() / 10000.0,
                runner_up_domain: run_dom,
                runner_up_cosine: (run_cos * 10000.0).round() / 10000.0,
                cosine_margin: ((win_cos - run_cos) * 10000.0).round() / 10000.0,
                domain_scores: scores,
                mean_normalized_entropy: (mean_nh * 10000.0).round() / 10000.0,
                selected_ngram_bank: selected_bank.as_ref().map(|b| b.spec.name.clone()),
                promoted_profile: promoted_profile_name,
                speculative_drafted_rounds: None,
                speculative_proposed_tokens: None,
                speculative_accepted_tokens: None,
            });
        }
    }

    if selected_bank.is_none()
        && let Some(ref bank_name) = prof.spec.ngram_bank
    {
        selected_bank = get_bank(bank_name);
    }

    if let Some(bank) = selected_bank
        && let Ok(mut g) = seq_store().lock()
    {
        g.insert(
            seq_id,
            SequenceNgramRuntime {
                bank,
                prev_overlaid: Vec::new(),
            },
        );
    }
}

/// Fast check used by `step_rows::fused_gate`: returns `true` only when `seq_id` has an active
/// N-gram bank with `logit_scale > 0.0` (so lossless `PromptLookup`-only banks stay on the fused fast path).
#[inline]
pub fn has_active_logit_guidance(seq_id: SequenceId) -> bool {
    let Ok(g) = seq_store().lock() else {
        return false;
    };
    g.get(&seq_id)
        .is_some_and(|rt| rt.bank.spec.logit_scale > 0.0)
}

/// Return external `seed_tokens` for `PromptLookupDrafter` priming (`prime_prompt_lookup`), if any.
pub fn seed_tokens_for_seq(seq_id: SequenceId) -> Option<Vec<i32>> {
    let Ok(g) = seq_store().lock() else {
        return None;
    };
    g.get(&seq_id).map(|rt| rt.bank.seed_tokens.clone())
}

/// Overlay current step's N-gram format/transition logit bonuses onto `token_bias`, cleanly
/// reverting the previous step's overlaid bonuses first and never overriding `-inf` suppressions.
pub fn apply_step_ngram_bias(
    seq_id: SequenceId,
    prompt_tokens: &[i32],
    generated_tokens: &[i32],
    token_bias: &mut TokenBiasMap,
) {
    let Ok(mut g) = seq_store().lock() else {
        return;
    };
    let Some(rt) = g.get_mut(&seq_id) else {
        return;
    };

    // 1. Revert previous step's overlaid finite biases
    for (tok, orig) in rt.prev_overlaid.drain(..) {
        if token_bias.is_suppressed(tok) {
            continue;
        }
        match orig {
            Some(prev_val) => token_bias.insert(tok, prev_val),
            None => {
                token_bias.remove(tok);
            }
        }
    }

    if rt.bank.spec.logit_scale <= 0.0 {
        return;
    }

    // 2. Compute and apply new step's N-gram transition biases
    let step_biases = rt.bank.compute_step_biases(prompt_tokens, generated_tokens);
    rt.prev_overlaid.reserve(step_biases.len());
    for (tok, delta) in step_biases {
        if token_bias.is_suppressed(tok) {
            continue;
        }
        let orig = token_bias.get(&tok).copied();
        let new_val = orig.unwrap_or(0.0) + delta;
        token_bias.insert(tok, new_val);
        rt.prev_overlaid.push((tok, orig));
    }
}

/// Clean up per-sequence N-gram runtime state when a sequence releases its caches.
pub fn release_sequence(seq_id: SequenceId) {
    if let Ok(mut g) = seq_store().lock() {
        g.remove(&seq_id);
    }
}
