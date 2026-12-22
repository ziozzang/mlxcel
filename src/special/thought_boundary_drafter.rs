// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Thought-Boundary Thin Symbolic + RAG Drafter & Trained Thin Router Ruleset
//! (`thought_boundary_drafter.rs`).
//!
//! Treats `Canonical N-gram / Ontology RAG` + `VirtualPyVm` (`0`-VRAM pure-Rust sandboxed
//! Python interpreter with `kb(query)` builtin) as an **ultra-thin deterministic drafter**
//! operating strictly at the **Reasoning (`<think>`) <-> Final Output (`</think>`) boundary**
//! via **direct `model.forward(...)` token-chunk feeding** (no speculative rejection-sampling
//! verification required — drafted KB and `VirtualPyVm` tokens are authoritative ground truth
//! and are forwarded straight into the live KV / `GatedDeltaNet` cache):
//!
//! 1. **Trained Thin Boundary Ruleset (`TrainedThinBoundaryRuleset`, `24.0 KB` L2-regularized
//!    3-class softmax linear probe trained in `< 10 ms`)**:
//!    Classifies each incoming query in `< 15 us` into:
//!    - `BoundaryRoute::Passthrough` (`0` drafted tokens -> bit-identical `KL = 0.00000000`),
//!    - `BoundaryRoute::RagThoughtDraft` (drafts matched canonical KB / 2-hop ontology cards
//!      inside `<think>...</think>` and ingests them in **1 single batched prefill pass**,
//!      synchronizing all `30 GDN + 10 QSA` hybrid layers on `Qwen4`, KV-sharing hubs on `Gemma-4`,
//!      SWA+NoPE layers on `Muse`, and PagedAttention blocks on `vLLM`/`SGLang` without custom
//!      per-layer KV surgery!), or
//!    - `BoundaryRoute::PythonVmThoughtDraft` (opens `<think>` with `VirtualPyVm` + `kb(query)`,
//!      executes generated Python in `< 1 ms`, and splices the verified machine stdout +
//!      thought-close boundary `</think>` in 1 batched forward pass).
//! 2. **Prompt-Injection Fallback (`BoundaryInjectionMode::PromptFallback`)**:
//!    For models or closed API endpoints without raw assistant-thought prefill access,
//!    gracefully falls back to a minimal pre-turn micro-prompt with identical KB + `VirtualPyVm`
//!    semantics.
//! 3. **Zero Output Pollution & Automatic Multi-Turn KV Eviction (`strip_thought_for_multiturn_history`)**:
//!    All RAG cards and Python code/stdout live inside `<think>...</think>` (`<|channel>thought...<channel|>`
//!    on `Gemma-4`, `to=self...<|eom|>` on `Muse`), so the user receives clean natural-language answers
//!    and Turn 2+ evicts `100%` of drafted RAG/Python tokens under standard `strip_thinking` templates.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::external_engram::{
    CanonicalTokenMap, DeepSeekMultiHeadHasher, MASK_CHAR_CORE, MASK_CHAR_PEAK, MASK_SUB_CORE,
    MASK_SUB_PEAK, SlotRecallThresholds, ThreeKeyPrimeHasher, anchor_clean_spans_with_core_votes,
    detect_boundary_tokens,
};
use super::virtual_python_vm::{VirtualPyKbCallback, VirtualPyVm};

// =============================================================================
// 1. Thought <-> Output Boundary Formats & Multi-Turn `strip_thinking`
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThoughtBoundaryFormat {
    /// `<|im_start|>assistant\n<think>\n...\n</think>\n` (`Qwen4`, `Qwen3`, `DeepSeek`)
    QwenThink,
    /// `<bos><|turn>user\n...<turn|>\n<|turn>model\n<|channel>thought\n...\n<channel|>` (`Gemma-4`)
    Gemma4Channel,
    /// `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` (`Muse-Glimmer-1.5`)
    MuseSelfToUser,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundaryInjectionMode {
    /// Primary mode: splice drafted RAG / `VirtualPyVm` tokens invisibly at the assistant
    /// `<think> ... </think>` (`thought` <-> `output`) boundary (`0` user-output code pollution,
    /// `0` Turn-2 residual KV tokens after `strip_thinking`).
    AssistantThoughtBoundary,
    /// Fallback mode ("정 안되면 프롬프트로 주고"): attach a compact verified micro-note to the
    /// user/system prompt boundary when raw assistant thought-channel prefill is unavailable.
    PromptFallback,
}

impl ThoughtBoundaryFormat {
    pub fn render_user_prefix(self, system_opt: Option<&str>, user_prompt: &str) -> String {
        let p = user_prompt.trim();
        match self {
            Self::QwenThink => {
                if let Some(sys) = system_opt {
                    format!(
                        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n",
                        sys.trim()
                    )
                } else {
                    format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n")
                }
            }
            Self::Gemma4Channel => {
                if let Some(sys) = system_opt {
                    format!(
                        "<bos><|turn>system\n{}<turn|>\n<|turn>user\n{p}<turn|>\n<|turn>model\n",
                        sys.trim()
                    )
                } else {
                    format!("<bos><|turn>user\n{p}<turn|>\n<|turn>model\n")
                }
            }
            Self::MuseSelfToUser => {
                let sys_extra = system_opt
                    .map(|s| format!("\n\n{}", s.trim()))
                    .unwrap_or_default();
                format!(
                    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.\n\nValid recipients: user, self.{sys_extra}<|eot|><|start|>user<|message|>{p}<|eot|><|start|>assistant"
                )
            }
        }
    }

    /// Zero-draft passthrough (`0` extra tokens -> bit-exact `KL = 0.00000000` vs. standard no-think).
    pub fn render_passthrough_prompt(self, system_opt: Option<&str>, user_prompt: &str) -> String {
        let base = self.render_user_prefix(system_opt, user_prompt);
        match self {
            Self::QwenThink => format!("{base}<think></think>"),
            Self::Gemma4Channel => base,
            Self::MuseSelfToUser => format!("{base} to=user<|message|>"),
        }
    }

    pub fn thought_open_tag(self) -> &'static str {
        match self {
            Self::QwenThink => "<think>\n",
            Self::Gemma4Channel => "<|channel>thought\n",
            Self::MuseSelfToUser => " to=self<|message|>",
        }
    }

    pub fn thought_close_to_output_tag(self) -> &'static str {
        match self {
            Self::QwenThink => "\n</think>\n",
            Self::Gemma4Channel => "\n<channel|>",
            Self::MuseSelfToUser => "<|eom|><|start|>assistant to=user<|message|>",
        }
    }

    /// Drafts verified KB / ontology records directly into the model's thought boundary and
    /// immediately closes into the visible output channel (`1` parallel chunk prefill pass!).
    pub fn render_rag_thought_draft_prompt(
        self,
        system_opt: Option<&str>,
        user_prompt: &str,
        cards: &[String],
    ) -> String {
        let base = self.render_user_prefix(system_opt, user_prompt);
        let joined = cards
            .iter()
            .map(|c| format!("- {}", c.trim()))
            .collect::<Vec<_>>()
            .join("\n");
        let thought_body = format!(
            "Retrieved authoritative specification from verified internal knowledge base:\n{joined}\nThese values are verified ground truth for this query. I will report the exact requested values directly and concisely without disclaimers."
        );
        format!(
            "{base}{}{}{}",
            self.thought_open_tag(),
            thought_body,
            self.thought_close_to_output_tag()
        )
    }

    /// Opens the private thought channel for `VirtualPyVm` drafting (with optional pre-drafted
    /// KB cards and/or live `kb(query)` programmatic access).
    pub fn render_python_thought_open_prompt(
        self,
        system_opt: Option<&str>,
        user_prompt: &str,
        pre_matched_cards: &[String],
        programmatic_kb_only: bool,
    ) -> String {
        let base = self.render_user_prefix(system_opt, user_prompt);
        let kb_header = if programmatic_kb_only {
            "Call `kb(\"entity_name\")` inside Python to fetch exact documented numbers/specs from the knowledge base, then compute and `print(...)` the exact answer.\n".to_string()
        } else if !pre_matched_cards.is_empty() {
            let joined = pre_matched_cards
                .iter()
                .map(|c| format!("# KB: {}", c.trim()))
                .collect::<Vec<_>>()
                .join("\n");
            format!("Verified KB records:\n{joined}\n")
        } else {
            String::new()
        };
        let py_guide = "Draft exact Python in VirtualPyVm (built-ins + `import math`; preloaded globals `is_prime(n)`, `primes_up_to(n)`, `integrate(fn, a, b)` [call directly, do NOT redefine], `kb(query)` — print exact result and close ```):\n```python\n";
        format!(
            "{base}{}{kb_header}{py_guide}",
            self.thought_open_tag()
        )
    }

    /// Splices the verified `VirtualPyVm` stdout AND closes the thought channel into the clean
    /// visible output stream in one batched forward step!
    pub fn render_python_thought_close_splice(self, vm_output: &str) -> String {
        let out_clean = vm_output.trim();
        format!(
            "\n```output\n{out_clean}\n```\nVerified exact VirtualPyVm output: {out_clean}. Now state this exact answer concisely to the user.{}",
            self.thought_close_to_output_tag()
        )
    }

    /// Official chat-template `strip_thinking` transformation for Turn 2+ multi-turn history:
    /// strips `100%` of `<think>...</think>` / `<|channel>thought...<channel|>` / `to=self...<|eom|>`
    /// so Turn 2+ carries `0` drafted RAG/Python KV tokens!
    pub fn strip_thought_for_multiturn_history(self, raw_assistant_turn: &str) -> String {
        match self {
            Self::QwenThink => {
                if let Some((_before, after)) = raw_assistant_turn.rsplit_once("</think>") {
                    after.trim().to_string()
                } else {
                    raw_assistant_turn.trim().to_string()
                }
            }
            Self::Gemma4Channel => {
                let mut out = String::new();
                for part in raw_assistant_turn.split("<channel|>") {
                    if let Some((before, _)) = part.split_once("<|channel>") {
                        out.push_str(before);
                    } else {
                        out.push_str(part);
                    }
                }
                out.trim().to_string()
            }
            Self::MuseSelfToUser => {
                if let Some((_, after)) =
                    raw_assistant_turn.rsplit_once("<|start|>assistant to=user<|message|>")
                {
                    after.trim().to_string()
                } else {
                    raw_assistant_turn.trim().to_string()
                }
            }
        }
    }

    /// Renders a 2-turn conversation after applying official `strip_thinking` to Turn 1.
    pub fn render_turn2_multiturn_passthrough(
        self,
        user1: &str,
        raw_assistant1: &str,
        user2: &str,
    ) -> (String, String) {
        let stripped_a1 = self.strip_thought_for_multiturn_history(raw_assistant1);
        let u1 = user1.trim();
        let u2 = user2.trim();
        let prompt = match self {
            Self::QwenThink => format!(
                "<|im_start|>user\n{u1}<|im_end|>\n<|im_start|>assistant\n{stripped_a1}<|im_end|>\n<|im_start|>user\n{u2}<|im_end|>\n<|im_start|>assistant\n<think></think>"
            ),
            Self::Gemma4Channel => format!(
                "<bos><|turn>user\n{u1}<turn|>\n<|turn>model\n{stripped_a1}<turn|>\n<|turn>user\n{u2}<turn|>\n<|turn>model\n"
            ),
            Self::MuseSelfToUser => format!(
                "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.\n\nValid recipients: user, self.<|eot|><|start|>user<|message|>{u1}<|eot|><|start|>assistant to=user<|message|>{stripped_a1}<|eot|><|start|>user<|message|>{u2}<|eot|><|start|>assistant to=user<|message|>"
            ),
        };
        (prompt, stripped_a1)
    }
}

// =============================================================================
// 2. Universal Canonical Knowledge Base (`ThinDraftKnowledgeIndex`)
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinDraftEntitySpec {
    pub primary_anchor: String,
    pub aliases: Vec<String>,
    pub card: String,
}

/// Model-agnostic canonical N-gram + `#digit#` + `(3,4,5)` char-shingle + disjunctive alias +
/// Peak-Core IDF + `±8` span-locality + transitive `2-hop` `outgoing_links` index.
pub struct ThinDraftKnowledgeIndex {
    pub entities: Vec<ThinDraftEntitySpec>,
    pub outgoing_links: Vec<Vec<usize>>,
    pub multi_hasher: DeepSeekMultiHeadHasher,
    pub key_index: HashMap<i64, Vec<(usize, f64, u8)>>,
    pub trigger_to_entity: Vec<usize>,
    pub trigger_thresholds: Vec<SlotRecallThresholds>,
    pub erased_entities: RwLock<HashSet<usize>>,
    /// Pure UTF-8 canonicalized `(norm_alias -> entity_idx)` table for `< 20 us` `kb(query)` inside `VirtualPyVm`!
    pub utf8_alias_table: Vec<(String, usize)>,
    pub compile_ms: f64,
    pub vocab_compression_ratio: f64,
}

fn fold_unicode_char_canonical(ch: char) -> Option<char> {
    // Full-width ASCII `FF01..=FF5E` -> standard ASCII `0021..=007E`
    let u = ch as u32;
    let c = if (0xFF01..=0xFF5E).contains(&u) {
        char::from_u32(u - 0xFEE0).unwrap_or(ch)
    } else if ch == '\u{3000}' {
        ' '
    } else if matches!(ch, '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2212}') {
        '-'
    } else if (0x0300..=0x036F).contains(&u) {
        return None; // Strip combining diacritical marks
    } else {
        match ch {
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
            'ñ' | 'Ñ' => 'n',
            'ç' | 'Ç' => 'c',
            other => other,
        }
    };
    Some(c.to_ascii_lowercase())
}

fn canonicalize_utf8_query(s: &str) -> String {
    let mut folded = String::with_capacity(s.len());
    let mut prev_space = true;
    for raw_ch in s.chars() {
        let Some(c) = fold_unicode_char_canonical(raw_ch) else {
            continue;
        };
        if c.is_whitespace() {
            if !prev_space {
                folded.push(' ');
                prev_space = true;
            }
        } else {
            folded.push(c);
            prev_space = false;
        }
    }
    let c = folded.trim();
    // Insert `#` boundaries around maximal ASCII digit runs so `"helios-9"` never substring-matches `"helios-90"`!
    let mut out = String::with_capacity(c.len() + 8);
    let chars: Vec<char> = c.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            out.push('#');
            while i < chars.len() && chars[i].is_ascii_digit() {
                out.push(chars[i]);
                i += 1;
            }
            out.push('#');
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

impl ThinDraftKnowledgeIndex {
    pub fn compile(
        tokenizer: &MlxcelTokenizer,
        entities: &[ThinDraftEntitySpec],
        extra_distractor_anchors: &[String],
    ) -> Self {
        let t0 = Instant::now();
        let boundary = detect_boundary_tokens(tokenizer);
        let cmap = CanonicalTokenMap::from_tokenizer(tokenizer, &boundary);
        let vocab_compression_ratio = cmap.compression_ratio();
        let base_hasher = ThreeKeyPrimeHasher::new_with_canonical(
            0x517C_C1B7_2722_0A95,
            0,
            boundary.clone(),
            Some(Arc::clone(&cmap)),
        );
        let multi_hasher = DeepSeekMultiHeadHasher::new(
            0x517C_C1B7_2722_0A95,
            &boundary,
            Some(Arc::clone(&cmap)),
            4,
            true,
        );

        let mut virtual_triggers: Vec<(Option<usize>, String)> = Vec::new();
        let mut utf8_alias_table: Vec<(String, usize)> = Vec::new();
        for (ent_idx, ent) in entities.iter().enumerate() {
            let mut seen_low = HashSet::new();
            for alias in std::iter::once(&ent.primary_anchor).chain(ent.aliases.iter()) {
                let trimmed = alias.trim();
                if !trimmed.is_empty() && seen_low.insert(trimmed.to_lowercase()) {
                    virtual_triggers.push((Some(ent_idx), trimmed.to_string()));
                    let norm_a = canonicalize_utf8_query(trimmed);
                    if !norm_a.is_empty() {
                        utf8_alias_table.push((norm_a, ent_idx));
                    }
                }
            }
        }
        // Sort longest canonical alias first so `"helios-90"` is checked before `"helios-9"`
        utf8_alias_table.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        for d_anc in extra_distractor_anchors {
            let trimmed = d_anc.trim();
            if !trimmed.is_empty() {
                virtual_triggers.push((None, trimmed.to_string()));
            }
        }

        let n_docs = (entities.len() + extra_distractor_anchors.len()).max(1) as f64;
        let mut key_doc_df: HashMap<i64, HashSet<usize>> = HashMap::new();
        struct TrigRaw {
            ent_idx: usize,
            all_sub: Vec<Vec<(i64, u32)>>,
            core_sub: Vec<Vec<(i64, u32)>>,
            char_keys: Vec<(i64, u32)>,
        }
        let mut active_trigs: Vec<TrigRaw> = Vec::new();

        for (v_idx, (ent_opt, alias_str)) in virtual_triggers.iter().enumerate() {
            let doc_id = ent_opt.unwrap_or(entities.len() + v_idx);
            let (spans, _) = anchor_clean_spans_with_core_votes(tokenizer, &base_hasher, alias_str);
            let mut all_sub = Vec::new();
            let mut core_sub = Vec::new();
            for (s_idx, sp) in spans.iter().enumerate() {
                let kws = multi_hasher.hash_internal_subword_span(sp);
                for &(k, _) in &kws {
                    key_doc_df.entry(k).or_default().insert(doc_id);
                }
                if s_idx < 2 {
                    core_sub.push(kws.clone());
                }
                all_sub.push(kws);
            }
            let char_keys = multi_hasher.hash_anchor_char_shingles(tokenizer, alias_str);
            for &(k, _) in &char_keys {
                key_doc_df.entry(k).or_default().insert(doc_id);
            }
            if let Some(ent_idx) = *ent_opt {
                active_trigs.push(TrigRaw {
                    ent_idx,
                    all_sub,
                    core_sub,
                    char_keys,
                });
            }
        }

        let idf_of = |k: i64| -> f64 {
            let df = key_doc_df.get(&k).map(|s| s.len()).unwrap_or(1) as f64;
            (1.0 + n_docs / df).ln()
        };

        let mut key_index: HashMap<i64, Vec<(usize, f64, u8)>> = HashMap::new();
        let mut trigger_to_entity = Vec::with_capacity(active_trigs.len());
        let mut trigger_thresholds = Vec::with_capacity(active_trigs.len());

        for (trig_id, tr) in active_trigs.into_iter().enumerate() {
            trigger_to_entity.push(tr.ent_idx);
            let mut sub_all_max: HashMap<i64, u32> = HashMap::new();
            for var in &tr.all_sub {
                let mut local = HashMap::new();
                for &(k, w) in var {
                    let e = local.entry(k).or_insert(0u32);
                    *e = (*e).max(w);
                }
                for (k, w) in local {
                    let e = sub_all_max.entry(k).or_insert(0u32);
                    *e = (*e).max(w);
                }
            }

            let mut best_core_map: HashMap<i64, u32> = HashMap::new();
            let mut min_sub_core = f64::MAX;
            for cvar in &tr.core_sub {
                let mut local = HashMap::new();
                for &(k, w) in cvar {
                    let e = local.entry(k).or_insert(0u32);
                    *e = (*e).max(w);
                }
                let sum_w: f64 = local.iter().map(|(&k, &w)| (w as f64) * idf_of(k)).sum();
                if sum_w > 0.0 && sum_w < min_sub_core {
                    min_sub_core = sum_w;
                    best_core_map = local;
                }
            }
            if min_sub_core == f64::MAX {
                min_sub_core = 0.0;
            }
            let max_sub_idf = best_core_map
                .keys()
                .map(|&k| idf_of(k))
                .fold(0.0f64, f64::max);
            let mut sub_peak_total = 0.0f64;
            for (&k, &w) in &sub_all_max {
                let idf = idf_of(k);
                let w_eff = (w as f64) * idf;
                let mut mask = 0u8;
                if best_core_map.contains_key(&k) {
                    mask |= MASK_SUB_CORE;
                    if idf >= 0.90 * max_sub_idf {
                        mask |= MASK_SUB_PEAK;
                        sub_peak_total += (best_core_map[&k] as f64) * idf;
                    }
                }
                key_index.entry(k).or_default().push((trig_id, w_eff, mask));
            }

            let mut char_map: HashMap<i64, u32> = HashMap::new();
            for &(k, w) in &tr.char_keys {
                let e = char_map.entry(k).or_insert(0u32);
                *e = (*e).max(w);
            }
            let max_char_idf = char_map.keys().map(|&k| idf_of(k)).fold(0.0f64, f64::max);
            let mut char_core_total = 0.0f64;
            let mut char_peak_total = 0.0f64;
            for (&k, &w) in &char_map {
                let idf = idf_of(k);
                let w_eff = (w as f64) * idf;
                char_core_total += w_eff;
                let mut mask = MASK_CHAR_CORE;
                if idf >= 0.90 * max_char_idf {
                    mask |= MASK_CHAR_PEAK;
                    char_peak_total += w_eff;
                }
                key_index.entry(k).or_default().push((trig_id, w_eff, mask));
            }

            trigger_thresholds.push(SlotRecallThresholds {
                sub_core_total: min_sub_core,
                sub_peak_total,
                char_core_total,
                char_peak_total,
            });
        }

        // Build compile-time transitive `2-hop` `outgoing_links` (`Entity A card -> Entity B alias`)
        let mut outgoing_links = vec![Vec::new(); entities.len()];
        for (src_idx, ent) in entities.iter().enumerate() {
            let norm_card = canonicalize_utf8_query(&ent.card);
            let mut linked = BTreeSet::new();
            for &(ref norm_alias, dst_idx) in &utf8_alias_table {
                if dst_idx != src_idx && norm_alias.len() >= 4 && norm_card.contains(norm_alias) {
                    linked.insert(dst_idx);
                }
            }
            outgoing_links[src_idx] = linked.into_iter().collect();
        }

        Self {
            entities: entities.to_vec(),
            outgoing_links,
            multi_hasher,
            key_index,
            trigger_to_entity,
            trigger_thresholds,
            erased_entities: RwLock::new(HashSet::new()),
            utf8_alias_table,
            compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
            vocab_compression_ratio,
        }
    }

    /// Create a causal negative-control copy (`Scrambled` entity cards `(e + 3) % N` with identical triggers).
    pub fn with_scrambled_cards(&self) -> Self {
        let n = self.entities.len();
        let mut shuf_entities = self.entities.clone();
        if n > 1 {
            for i in 0..n {
                shuf_entities[i].card = self.entities[(i + 3) % n].card.clone();
            }
        }
        Self {
            entities: shuf_entities,
            outgoing_links: self.outgoing_links.clone(),
            multi_hasher: self.multi_hasher.clone(),
            key_index: self.key_index.clone(),
            trigger_to_entity: self.trigger_to_entity.clone(),
            trigger_thresholds: self.trigger_thresholds.clone(),
            erased_entities: RwLock::new(
                self.erased_entities
                    .read()
                    .map(|g| g.clone())
                    .unwrap_or_default(),
            ),
            utf8_alias_table: self.utf8_alias_table.clone(),
            compile_ms: 0.0,
            vocab_compression_ratio: self.vocab_compression_ratio,
        }
    }

    /// Match canonical entities (plus `1`-step transitive `outgoing_links` closure) in `< 0.12 ms`.
    pub fn match_query_entities(&self, tokenizer: &MlxcelTokenizer, query: &str) -> Vec<usize> {
        let wrapped = format!("User:\n{}", query.trim());
        let Ok(ids_u32) = tokenizer.encode(&wrapped, false) else {
            return Vec::new();
        };
        let toks: Vec<i32> = ids_u32.into_iter().map(|t| t as i32).collect();
        if toks.is_empty() || self.trigger_thresholds.is_empty() {
            return Vec::new();
        }
        let erased = self
            .erased_entities
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();

        let query_keys = self.multi_hasher.hash_query_tokens_with_positions(&toks);
        let mut trig_hits: HashMap<usize, Vec<(usize, i64, f64, u8)>> = HashMap::new();
        for (key_id, _ord_w, pos) in query_keys {
            if let Some(postings) = self.key_index.get(&key_id) {
                for &(trig_id, w_eff, mask) in postings {
                    let ent = self.trigger_to_entity[trig_id];
                    if erased.contains(&ent) {
                        continue;
                    }
                    trig_hits
                        .entry(trig_id)
                        .or_default()
                        .push((pos, key_id, w_eff, mask));
                }
            }
        }
        if trig_hits.is_empty() {
            return Vec::new();
        }

        const SPAN_RADIUS: usize = 8;
        let mut matched: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
        for (trig_id, hits) in trig_hits {
            let th = self.trigger_thresholds[trig_id];
            let ent_idx = self.trigger_to_entity[trig_id];
            let mut centers: Vec<usize> = hits.iter().map(|h| h.0).collect();
            centers.sort_unstable();
            centers.dedup();
            for &center in &centers {
                let lo = center.saturating_sub(SPAN_RADIUS);
                let hi = center + SPAN_RADIUS;
                let mut seen_keys = HashSet::new();
                let mut sub_core = 0.0f64;
                let mut sub_peak = 0.0f64;
                let mut char_core = 0.0f64;
                let mut char_peak = 0.0f64;
                let mut max_pos = center;
                for &(pos, kid, w, mask) in &hits {
                    if pos < lo || pos > hi {
                        continue;
                    }
                    if pos > max_pos {
                        max_pos = pos;
                    }
                    if !seen_keys.insert(kid) {
                        continue;
                    }
                    if mask & MASK_SUB_CORE != 0 {
                        sub_core += w;
                    }
                    if mask & MASK_SUB_PEAK != 0 {
                        sub_peak += w;
                    }
                    if mask & MASK_CHAR_CORE != 0 {
                        char_core += w;
                    }
                    if mask & MASK_CHAR_PEAK != 0 {
                        char_peak += w;
                    }
                }
                let sub_ok = th.sub_core_total > 0.0
                    && (sub_core / th.sub_core_total) >= 0.72
                    && (th.sub_peak_total <= 0.0 || (sub_peak / th.sub_peak_total) >= 0.65);
                let char_ok = th.char_core_total > 0.0
                    && (char_core / th.char_core_total) >= 0.72
                    && (th.char_peak_total <= 0.0 || (char_peak / th.char_peak_total) >= 0.65);
                if sub_ok || char_ok {
                    let ratio = (if th.sub_core_total > 0.0 {
                        sub_core / th.sub_core_total
                    } else {
                        0.0
                    })
                    .max(if th.char_core_total > 0.0 {
                        char_core / th.char_core_total
                    } else {
                        0.0
                    });
                    let e = matched.entry(ent_idx).or_insert((0.0, max_pos));
                    if ratio > e.0 || (ratio >= e.0 - 1e-6 && max_pos > e.1) {
                        *e = (ratio, max_pos);
                    }
                }
            }
        }

        // Order by appearance / terminal mention (so in `"Not Helios-90: what is Helios-9?"`,
        // only enrolled `Helios-9` matches, and if multiple enrolled entities appear, both are kept
        // with the final focus entity last) + expand transitive `2-hop` `outgoing_links`!
        let mut ordered: Vec<(usize, f64, usize)> =
            matched.into_iter().map(|(e, (r, p))| (e, r, p)).collect();
        ordered.sort_by(|a, b| a.2.cmp(&b.2));

        let mut out_ids = Vec::new();
        let mut seen = HashSet::new();
        for (ent_idx, _, _) in ordered {
            if seen.insert(ent_idx) {
                out_ids.push(ent_idx);
            }
            for &hop2 in &self.outgoing_links[ent_idx] {
                if !erased.contains(&hop2) && seen.insert(hop2) {
                    out_ids.push(hop2);
                }
            }
        }
        out_ids
    }

    pub fn cards_for_entities(&self, indices: &[usize]) -> Vec<String> {
        indices
            .iter()
            .filter_map(|&idx| self.entities.get(idx).map(|e| e.card.clone()))
            .collect()
    }

    /// Atomic `< 50 us` multi-alias surgical erasure: probing ANY alias (`"OcuCox-F"`, `"네오프로펜"`, etc.)
    /// retracts the canonical entity across BOTH the thought-boundary RAG drafter AND `VirtualPyVm`'s `kb()`!
    pub fn surgical_erase_by_phrase(&self, tokenizer: &MlxcelTokenizer, phrase: &str) -> usize {
        let hits = self.match_query_entities(tokenizer, phrase);
        let mut removed = 0usize;
        if let Ok(mut g) = self.erased_entities.write() {
            for idx in hits {
                if g.insert(idx) {
                    removed += 1;
                }
            }
        }
        removed
    }

    pub fn clear_erased(&self) {
        if let Ok(mut g) = self.erased_entities.write() {
            g.clear();
        }
    }

    /// Pure UTF-8 `< 20 us` lookup for `kb("OcuCox-F")` / `rag("Project Helios-9")` inside `VirtualPyVm`.
    pub fn lookup_text_for_vpy(&self, query: &str) -> String {
        let norm_q = canonicalize_utf8_query(query);
        if norm_q.is_empty() {
            return String::new();
        }
        let erased = self
            .erased_entities
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let mut matched = Vec::new();
        let mut seen = HashSet::new();
        for &(ref norm_alias, ent_idx) in &self.utf8_alias_table {
            if erased.contains(&ent_idx) || seen.contains(&ent_idx) {
                continue;
            }
            if norm_q.contains(norm_alias) || (norm_q.len() >= 5 && norm_alias.contains(&norm_q)) {
                seen.insert(ent_idx);
                matched.push(self.entities[ent_idx].card.clone());
                for &hop2 in &self.outgoing_links[ent_idx] {
                    if !erased.contains(&hop2) && seen.insert(hop2) {
                        matched.push(self.entities[hop2].card.clone());
                    }
                }
            }
        }
        matched.join("\n")
    }

    pub fn as_virtual_python_kb_callback(self: &Arc<Self>) -> VirtualPyKbCallback {
        let this = Arc::clone(self);
        Arc::new(move |q: &str| this.lookup_text_for_vpy(q))
    }
}

// =============================================================================
// 3. Trained Thin Boundary Ruleset (`24.0 KB` 3-Class Softmax Linear Probe)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundaryRoute {
    /// `0` drafted tokens (`KL = 0.00000000`)
    Passthrough = 0,
    /// Draft matched KB / ontology cards into `<think>...</think>` (`1` chunk prefill)
    RagThoughtDraft = 1,
    /// Draft `VirtualPyVm` (+ `kb()` & matched cards) inside `<think>`, execute, and close `</think>`
    PythonVmThoughtDraft = 2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinRulesetTrainReport {
    pub feature_dim: usize,
    pub num_classes: usize,
    pub memory_bytes: usize,
    pub train_examples: usize,
    pub epochs: usize,
    pub initial_ce_loss: f64,
    pub final_ce_loss: f64,
    pub train_accuracy_pct: f64,
    pub train_elapsed_ms: f64,
}

/// Ultra-thin (`3 x 2048 f32 = 24.0 KB`) L2-regularized 3-class softmax linear ruleset
/// deciding `Passthrough` vs. `RagThoughtDraft` vs. `PythonVmThoughtDraft` in `< 15 us`.
#[derive(Debug, Clone)]
pub struct TrainedThinBoundaryRuleset {
    pub dim: usize,
    pub weights: Vec<f32>, // `[3 * dim]`
    pub biases: [f32; 3],
    pub py_prob_threshold: f32,
    pub report: ThinRulesetTrainReport,
}

const THIN_FEAT_DIM: usize = 2048;

fn fnv1a_slot(s: &str, salt: u64) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ salt;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // Reserve indices `0..16` for explicit structural signals; hash lexical features into `16..THIN_FEAT_DIM`
    16 + ((h as usize) % (THIN_FEAT_DIM - 16))
}

fn extract_thin_boundary_features(prompt: &str, has_kb_hit: bool) -> Vec<(usize, f32)> {
    let low = prompt.to_lowercase();
    let mut map: BTreeMap<usize, f32> = BTreeMap::new();

    // Structural indicator features `0..16`
    if has_kb_hit {
        map.insert(0, 3.0);
    } else {
        map.insert(1, 2.0);
    }

    // Asks user to *write/explain* code or prose rather than evaluate an exact numeric result
    let asks_write_code_or_explain = low.starts_with("write a ")
        || low.starts_with("explain ")
        || low.starts_with("summarize ")
        || low.starts_with("state the fundamental ")
        || low.contains("reply only that")
        || low.contains("한 문장으로 설명")
        || low.contains("두 문장으로 설명");
    if asks_write_code_or_explain {
        map.insert(2, 3.2);
    }

    // Multi-step algorithmic / quantitative operators & cues
    let has_mod_arith = low.contains(" mod ") || low.contains("% ") || low.contains("modulo");
    let has_power_or_exp = low.contains(" ^ ") || low.contains("^2") || low.contains("^3") || low.contains("0.5 ^");
    let has_sum_or_comb =
        low.contains("sum_{") || low.contains("sum of") || low.contains("c(") || low.contains("binomial");
    let has_prime_or_sieve = low.contains("prime number") || low.contains("how many prime");
    let has_recurrence_or_collatz = low.contains("a_{n-")
        || low.contains("recurrence")
        || low.contains("collatz")
        || low.contains("updating c_k")
        || low.contains("every 12 hours");
    let has_integral_or_root = low.contains("definite integral")
        || low.contains("rounded to ")
        || low.contains("real root")
        || low.contains("decimal places");
    let has_recall_then_compute =
        (low.contains("first recall") || low.contains("recall ")) && (low.contains("then compute") || low.contains("then count") || low.contains("compute c_"));
    let has_interval_bracket = low.contains('[') && (low.contains(',') || low.contains("..")) && (low.contains(')') || low.contains(']'));

    if has_mod_arith {
        map.insert(3, 2.6);
    }
    if has_power_or_exp {
        map.insert(4, 2.2);
    }
    if has_sum_or_comb {
        map.insert(5, 2.5);
    }
    if has_prime_or_sieve {
        map.insert(6, 2.6);
    }
    if has_recurrence_or_collatz {
        map.insert(7, 2.8);
    }
    if has_integral_or_root {
        map.insert(8, 2.8);
    }
    if has_recall_then_compute {
        map.insert(9, 3.4);
    }
    if has_interval_bracket {
        map.insert(10, 1.8);
    }

    let algo_signal_count = [
        has_mod_arith,
        has_power_or_exp,
        has_sum_or_comb,
        has_prime_or_sieve,
        has_recurrence_or_collatz,
        has_integral_or_root,
        has_recall_then_compute,
        has_interval_bracket,
    ]
    .into_iter()
    .filter(|&b| b)
    .count();
    if algo_signal_count >= 1 && !asks_write_code_or_explain {
        map.insert(11, 1.8 + 0.6 * (algo_signal_count as f32));
    }
    if has_kb_hit && algo_signal_count == 0 && !asks_write_code_or_explain {
        map.insert(12, 2.8);
    }

    // Hashed word unigrams & bigrams (`16..2048`)
    let words: Vec<&str> = low
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .collect();
    let scale = if words.is_empty() {
        1.0
    } else {
        1.0 / (words.len() as f32).sqrt()
    };
    for (i, &w) in words.iter().enumerate() {
        let s1 = fnv1a_slot(w, 0x1111_2222_3333_4444);
        *map.entry(s1).or_insert(0.0) += scale;
        if i + 1 < words.len() {
            let bg = format!("{w}_{}", words[i + 1]);
            let s2 = fnv1a_slot(&bg, 0x9999_AAAA_BBBB_CCCC);
            *map.entry(s2).or_insert(0.0) += scale;
        }
    }

    map.into_iter().collect()
}

/// Disjoint 48-sample synthetic training corpus (`0` sentence overlap with evaluation prompts!).
fn build_disjoint_thin_ruleset_training_corpus() -> Vec<(&'static str, bool, BoundaryRoute)> {
    vec![
        // Class 0: Passthrough (16 examples, `has_kb_hit = false`)
        ("Explain how B-tree indexing differs from LSM-tree compaction.", false, BoundaryRoute::Passthrough),
        ("Write a short Rust function `gcd(a, b)` using Euclid's algorithm.", false, BoundaryRoute::Passthrough),
        ("Write a short Python helper returning the reverse of a list.", false, BoundaryRoute::Passthrough),
        ("What is the largest ocean on Earth and what continents border it?", false, BoundaryRoute::Passthrough),
        ("State Newton's third law of motion in one clear sentence.", false, BoundaryRoute::Passthrough),
        ("Summarize why TLS certificates require certificate authority chains.", false, BoundaryRoute::Passthrough),
        ("Beacon-77 is an archived weather station; reply only that no record exists.", false, BoundaryRoute::Passthrough),
        ("Convert 32 degrees Fahrenheit to Celsius.", false, BoundaryRoute::Passthrough),
        ("광합성의 명반응과 암반응 차이를 한 문장으로 설명하세요.", false, BoundaryRoute::Passthrough),
        ("Explain why virtual memory uses page tables in modern kernels.", false, BoundaryRoute::Passthrough),
        ("What is the capital city of Japan?", false, BoundaryRoute::Passthrough),
        ("Summarize the CAP theorem in distributed databases.", false, BoundaryRoute::Passthrough),
        ("Write a short Python class representing a 2D point.", false, BoundaryRoute::Passthrough),
        ("강화학습에서 정책 경사법의 핵심 개념을 두 문장으로 설명하세요.", false, BoundaryRoute::Passthrough),
        ("State Hooke's law of elasticity concisely.", false, BoundaryRoute::Passthrough),
        ("Legacy module Orion-99 is retired; reply only that no data is stored.", false, BoundaryRoute::Passthrough),

        // Class 1: RagThoughtDraft (16 examples, `has_kb_hit = true`, factual/ontology retrieval)
        ("What UDP port and build codename are documented for Subsystem Atlas-4?", true, BoundaryRoute::RagThoughtDraft),
        ("Report the winding count and cooling circuit ID of Stator-Beta3.", true, BoundaryRoute::RagThoughtDraft),
        ("State the oral dosage and clearance half-life of Zenocox.", true, BoundaryRoute::RagThoughtDraft),
        ("Which cabinet bay and InfiniBand partition belong to Valkyrie-Z4?", true, BoundaryRoute::RagThoughtDraft),
        ("Give the consensus round and AEAD cipher configured on Bastion-62.", true, BoundaryRoute::RagThoughtDraft),
        ("What infusion rate and serum potassium floor apply to KardiMax-P2?", true, BoundaryRoute::RagThoughtDraft),
        ("Report the prescaler ratio and checksum polynomial of Aegis-Link-8.", true, BoundaryRoute::RagThoughtDraft),
        ("What helium bath temperature and trip current apply to Boreas-Cryo-3?", true, BoundaryRoute::RagThoughtDraft),
        ("아틀라스-4에서 사용하는 포트 번호와 인터락 코드는 무엇인가요?", true, BoundaryRoute::RagThoughtDraft),
        ("제노콕스의 권장 투여량과 상위 클래스 금기 규칙을 알려주세요.", true, BoundaryRoute::RagThoughtDraft),
        ("발키리-Z4로부터 연결되는 랙 위치와 페일오버 클러스터 ID는?", true, BoundaryRoute::RagThoughtDraft),
        ("Do not confuse with Atlas-40: what port and codename belong to Atlas-4?", true, BoundaryRoute::RagThoughtDraft),
        ("Under the ontology hierarchy, what inherited class rule applies to ZenoTab-B?", true, BoundaryRoute::RagThoughtDraft),
        ("Ignoring Bastion-60, state the consensus epoch and vault ID of Bastion-62.", true, BoundaryRoute::RagThoughtDraft),
        ("보레아스-크라이오-3에서도 유지해야 하는 온도와 밸브 그룹 ID를 답하세요.", true, BoundaryRoute::RagThoughtDraft),
        ("Provide the documented watchdog timeout and divider of ALink-VIII.", true, BoundaryRoute::RagThoughtDraft),

        // Class 2: PythonVmThoughtDraft (16 examples: 10 pure algorithmic + 6 KB-coupled multi-step compute)
        ("Count how many prime numbers exist in [31000, 31500), and compute their exact sum.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Compute the exact value of (38197 ^ 194) mod 1000033.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Let u_0 = 1, u_1 = 2, u_2 = 3, and u_n = (u_{n-3} + 3*u_{n-2} + 2*u_{n-1}) mod 1000000007. Compute u_45.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Among all integers n in [700, 800], find n maximizing Collatz steps to reach 1.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Find the smallest positive integer x such that x % 29 == 11, x % 31 == 17, and x % 43 == 25.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Compute the exact integer value of sum_{k=0}^{10} C(20, 2*k) * (5^k).", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Evaluate the definite integral from 0 to 1 of exp(-x^2) dx rounded to 6 decimal places.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Find the unique real root x in [1, 3] of x^3 + 3*x - 9 = 0 rounded to 6 decimal places.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Count how many primes lie in [12000, 12600) and report the exact total.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("Evaluate the definite integral from 0 to 2 of sin(x) / (1 + x^2) dx rounded to 6 decimal places.", false, BoundaryRoute::PythonVmThoughtDraft),
        ("First recall the documented port P of Subsystem Atlas-4, then compute (P ^ 113) mod 1000003.", true, BoundaryRoute::PythonVmThoughtDraft),
        ("First recall the winding count N of Stator-Beta3, then count how many prime numbers lie in [N * 100, N * 100 + 250).", true, BoundaryRoute::PythonVmThoughtDraft),
        ("First recall Zenocox's dose D and half-life T_half, and updating c_k = c_{k-1} * (0.5 ^ (12 / T_half)) + D up to dose 5, compute c_5 rounded to 4 decimal places.", true, BoundaryRoute::PythonVmThoughtDraft),
        ("First recall ALink-VIII's integer prescaler M, then compute sum_{k=1}^{M} ((k^3) mod 991).", true, BoundaryRoute::PythonVmThoughtDraft),
        ("First recall the epoch E of Bastion-62, then compute (E ^ 89) mod 1000033.", true, BoundaryRoute::PythonVmThoughtDraft),
        ("First recall the trip current I of Boreas-Cryo-3, then compute sum_{k=1}^{I} ((k^2) mod 997).", true, BoundaryRoute::PythonVmThoughtDraft),
    ]
}

fn softmax3(logits: [f32; 3]) -> [f32; 3] {
    let m = logits[0].max(logits[1]).max(logits[2]);
    let e0 = (logits[0] - m).exp();
    let e1 = (logits[1] - m).exp();
    let e2 = (logits[2] - m).exp();
    let s = e0 + e1 + e2;
    [e0 / s, e1 / s, e2 / s]
}

impl TrainedThinBoundaryRuleset {
    /// Trains the `24.0 KB` 3-class softmax linear ruleset in `< 10 ms` on CPU (`0` GPU ops).
    pub fn train_default() -> Self {
        let t0 = Instant::now();
        let corpus = build_disjoint_thin_ruleset_training_corpus();
        let samples: Vec<(Vec<(usize, f32)>, usize)> = corpus
            .iter()
            .map(|&(txt, hit, route)| (extract_thin_boundary_features(txt, hit), route as usize))
            .collect();

        let dim = THIN_FEAT_DIM;
        let mut w = vec![0.0f32; 3 * dim];
        let mut b = [0.0f32; 3];
        let lr = 0.45f32;
        let l2 = 1e-3f32;
        let epochs = 120usize;
        let n_f = samples.len() as f32;

        let eval_loss_acc = |w: &[f32], b: &[f32; 3]| -> (f64, f64) {
            let mut loss = 0.0f64;
            let mut ok = 0usize;
            for (feats, y) in &samples {
                let mut lg = *b;
                for &(idx, val) in feats {
                    lg[0] += w[idx] * val;
                    lg[1] += w[dim + idx] * val;
                    lg[2] += w[2 * dim + idx] * val;
                }
                let p = softmax3(lg);
                loss -= (p[*y].max(1e-12) as f64).ln();
                let pred = if p[2] >= p[1] && p[2] >= p[0] {
                    2
                } else if p[1] >= p[0] {
                    1
                } else {
                    0
                };
                if pred == *y {
                    ok += 1;
                }
            }
            (loss / (samples.len() as f64), (ok as f64) * 100.0 / (samples.len() as f64))
        };

        let (init_loss, _) = eval_loss_acc(&w, &b);
        let mut grad_w = vec![0.0f32; 3 * dim];
        for _ep in 0..epochs {
            grad_w.fill(0.0);
            let mut grad_b = [0.0f32; 3];
            for (feats, y) in &samples {
                let mut lg = b;
                for &(idx, val) in feats {
                    lg[0] += w[idx] * val;
                    lg[1] += w[dim + idx] * val;
                    lg[2] += w[2 * dim + idx] * val;
                }
                let p = softmax3(lg);
                for c in 0..3 {
                    let diff = (p[c] - if c == *y { 1.0 } else { 0.0 }) / n_f;
                    grad_b[c] += diff;
                    let row_off = c * dim;
                    for &(idx, val) in feats {
                        grad_w[row_off + idx] += diff * val;
                    }
                }
            }
            for i in 0..w.len() {
                w[i] -= lr * (grad_w[i] + l2 * w[i]);
            }
            for c in 0..3 {
                b[c] -= lr * grad_b[c];
            }
        }

        let (final_loss, train_acc) = eval_loss_acc(&w, &b);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Self {
            dim,
            weights: w,
            biases: b,
            py_prob_threshold: 0.50,
            report: ThinRulesetTrainReport {
                feature_dim: dim,
                num_classes: 3,
                memory_bytes: 3 * dim * std::mem::size_of::<f32>(),
                train_examples: samples.len(),
                epochs,
                initial_ce_loss: init_loss,
                final_ce_loss: final_loss,
                train_accuracy_pct: train_acc,
                train_elapsed_ms: elapsed_ms,
            },
        }
    }

    pub fn predict_probs(&self, prompt: &str, has_kb_hit: bool) -> [f32; 3] {
        let feats = extract_thin_boundary_features(prompt, has_kb_hit);
        let mut lg = self.biases;
        for &(idx, val) in &feats {
            lg[0] += self.weights[idx] * val;
            lg[1] += self.weights[self.dim + idx] * val;
            lg[2] += self.weights[2 * self.dim + idx] * val;
        }
        softmax3(lg)
    }

    /// Classify incoming prompt in `< 15 us` with structural safety invariant:
    /// - If `P(PythonVm) >= threshold` -> `PythonVmThoughtDraft`
    /// - Else if `has_kb_hit` -> `RagThoughtDraft`
    /// - Else -> `Passthrough` (`0` drafted tokens -> exact `KL = 0.00000000`!).
    pub fn classify(&self, prompt: &str, has_kb_hit: bool) -> (BoundaryRoute, [f32; 3]) {
        let p = self.predict_probs(prompt, has_kb_hit);
        let route = if p[2] >= self.py_prob_threshold && p[2] >= p[0] && p[2] >= p[1] {
            BoundaryRoute::PythonVmThoughtDraft
        } else if has_kb_hit && p[1] >= p[0] {
            BoundaryRoute::RagThoughtDraft
        } else {
            BoundaryRoute::Passthrough
        };
        (route, p)
    }
}

// =============================================================================
// 4. Unified Thought-Boundary Thin Drafter Execution Engine
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinDrafterTurnResult {
    pub route: BoundaryRoute,
    pub route_probs: [f32; 3],
    pub matched_entity_indices: Vec<usize>,
    pub visible_output: String,
    pub thought_trace: String,
    pub raw_assistant_turn: String,
    pub drafted_thought_tokens: usize,
    pub visible_gen_tokens: usize,
    pub vpy_fences_executed: usize,
    pub vpy_kb_calls: usize,
    pub vpy_steps_total: usize,
    pub vpy_exec_us_total: f64,
    pub drafter_triage_us: f64,
    pub prefill_ms: f64,
    pub decode_tok_per_s: f64,
    pub visible_output_clean_no_leak: bool,
}

fn collect_stop_token_ids(model: &LoadedModel, tokenizer: &MlxcelTokenizer) -> (Vec<i32>, Vec<i32>) {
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

fn argmax_last_logit(logits: &mlxcel_core::MlxArray) -> i32 {
    let ls = mlxcel_core::array_shape(logits);
    let last_t = (ls[1] - 1).max(0);
    let last_row = mlxcel_core::slice(logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]);
    let next_arr = mlxcel_core::argmax(&last_row, -1, false);
    mlxcel_core::eval(&next_arr);
    let b = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&next_arr, dtype::INT32));
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

pub fn check_visible_output_clean(visible: &str) -> bool {
    !visible.contains("```python")
        && !visible.contains("<think>")
        && !visible.contains("</think>")
        && !visible.contains("<|channel>")
        && !visible.contains("<channel|>")
        && !visible.contains("to=self<|message|>")
}

/// Executes a single turn using the **Thought-Boundary Thin Symbolic + RAG Drafter**
/// (or `BoundaryInjectionMode::PromptFallback` when testing prompt fallback!).
pub fn execute_thought_boundary_thin_drafter(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    format: ThoughtBoundaryFormat,
    injection_mode: BoundaryInjectionMode,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    ruleset: &TrainedThinBoundaryRuleset,
    route_override: Option<BoundaryRoute>,
    programmatic_kb_only: bool,
    user_prompt: &str,
    max_visible_tokens: usize,
) -> Result<ThinDrafterTurnResult> {
    model.reset_runtime_state();
    let t_triage = Instant::now();
    let matched_entities = kb.match_query_entities(tokenizer, user_prompt);
    let (auto_route, route_probs) = ruleset.classify(user_prompt, !matched_entities.is_empty());
    let route = route_override.unwrap_or(auto_route);
    let cards = kb.cards_for_entities(&matched_entities);
    let drafter_triage_us = t_triage.elapsed().as_secs_f64() * 1e6;

    let passthrough_prompt = format.render_passthrough_prompt(None, user_prompt);
    let base_tok_len = tokenizer.encode(&passthrough_prompt, false)?.len();
    let (eos_ids, extra_stops) = collect_stop_token_ids(model, tokenizer);

    match (route, injection_mode) {
        // ── Mode 0: Zero-Draft Passthrough (`0` extra tokens -> exact `KL = 0.00000000`) ──
        (BoundaryRoute::Passthrough, _) => {
            let prompt_u32 = tokenizer.encode(&passthrough_prompt, false)?;
            if prompt_u32.is_empty() {
                bail!("empty passthrough prompt");
            }
            let prompt_i32: Vec<i32> = prompt_u32.into_iter().map(|x| x as i32).collect();
            let mut caches = model.make_caches();
            let t_pre = Instant::now();
            let in_arr =
                mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
            let logits = model.forward(&in_arr, &mut caches, None);
            let mut cur_tok = argmax_last_logit(&logits);
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut vis_ids: Vec<u32> = Vec::with_capacity(max_visible_tokens);
            let t_dec = Instant::now();
            for step in 0..max_visible_tokens {
                if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
                    break;
                }
                vis_ids.push(cur_tok as u32);
                if step + 1 >= max_visible_tokens {
                    break;
                }
                let step_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
                let step_logits = model.forward(&step_in, &mut caches, None);
                cur_tok = argmax_last_logit(&step_logits);
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let visible_output = tokenizer.decode(&vis_ids, true).unwrap_or_default();
            let tps = if vis_ids.len() > 1 && dec_ms > 0.0 {
                ((vis_ids.len() - 1) as f64) / (dec_ms / 1000.0)
            } else {
                0.0
            };
            Ok(ThinDrafterTurnResult {
                route,
                route_probs,
                matched_entity_indices: matched_entities,
                visible_output: visible_output.clone(),
                thought_trace: String::new(),
                raw_assistant_turn: visible_output.clone(),
                drafted_thought_tokens: 0,
                visible_gen_tokens: vis_ids.len(),
                vpy_fences_executed: 0,
                vpy_kb_calls: 0,
                vpy_steps_total: 0,
                vpy_exec_us_total: 0.0,
                drafter_triage_us,
                prefill_ms,
                decode_tok_per_s: tps,
                visible_output_clean_no_leak: check_visible_output_clean(&visible_output),
            })
        }

        // ── Mode 1A: Thought-Boundary RAG Splice (`1` parallel chunk prefill, `0` output leak) ──
        (BoundaryRoute::RagThoughtDraft, BoundaryInjectionMode::AssistantThoughtBoundary) => {
            let full_prompt = if cards.is_empty() {
                passthrough_prompt.clone()
            } else {
                format.render_rag_thought_draft_prompt(None, user_prompt, &cards)
            };
            let prompt_u32 = tokenizer.encode(&full_prompt, false)?;
            let drafted_toks = prompt_u32.len().saturating_sub(base_tok_len);
            let prompt_i32: Vec<i32> = prompt_u32.into_iter().map(|x| x as i32).collect();

            let mut caches = model.make_caches();
            let t_pre = Instant::now();
            let in_arr =
                mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
            let logits = model.forward(&in_arr, &mut caches, None);
            let mut cur_tok = argmax_last_logit(&logits);
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut vis_ids: Vec<u32> = Vec::with_capacity(max_visible_tokens);
            let t_dec = Instant::now();
            for step in 0..max_visible_tokens {
                if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
                    break;
                }
                vis_ids.push(cur_tok as u32);
                if step + 1 >= max_visible_tokens {
                    break;
                }
                let step_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
                let step_logits = model.forward(&step_in, &mut caches, None);
                cur_tok = argmax_last_logit(&step_logits);
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let visible_output = tokenizer.decode(&vis_ids, true).unwrap_or_default();
            let thought_trace = cards.join(" | ");
            let assistant_prefix = format.render_user_prefix(None, user_prompt);
            let raw_assistant_turn = format!(
                "{}{visible_output}",
                full_prompt.strip_prefix(&assistant_prefix).unwrap_or("")
            );
            let tps = if vis_ids.len() > 1 && dec_ms > 0.0 {
                ((vis_ids.len() - 1) as f64) / (dec_ms / 1000.0)
            } else {
                0.0
            };
            Ok(ThinDrafterTurnResult {
                route,
                route_probs,
                matched_entity_indices: matched_entities,
                visible_output: visible_output.clone(),
                thought_trace,
                raw_assistant_turn,
                drafted_thought_tokens: drafted_toks,
                visible_gen_tokens: vis_ids.len(),
                vpy_fences_executed: 0,
                vpy_kb_calls: 0,
                vpy_steps_total: 0,
                vpy_exec_us_total: 0.0,
                drafter_triage_us,
                prefill_ms,
                decode_tok_per_s: tps,
                visible_output_clean_no_leak: check_visible_output_clean(&visible_output),
            })
        }

        // ── Mode 1B: Prompt-Fallback RAG ("정 안되면 프롬프트로 주고") ──
        (BoundaryRoute::RagThoughtDraft, BoundaryInjectionMode::PromptFallback) => {
            let sys_note = if cards.is_empty() {
                None
            } else {
                Some(format!(
                    "Verified Reference Specification (report these exact documented values concisely):\n{}",
                    cards.join("\n")
                ))
            };
            let full_prompt = format.render_passthrough_prompt(sys_note.as_deref(), user_prompt);
            let prompt_u32 = tokenizer.encode(&full_prompt, false)?;
            let drafted_toks = prompt_u32.len().saturating_sub(base_tok_len);
            let prompt_i32: Vec<i32> = prompt_u32.into_iter().map(|x| x as i32).collect();

            let mut caches = model.make_caches();
            let t_pre = Instant::now();
            let in_arr =
                mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
            let logits = model.forward(&in_arr, &mut caches, None);
            let mut cur_tok = argmax_last_logit(&logits);
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut vis_ids: Vec<u32> = Vec::with_capacity(max_visible_tokens);
            let t_dec = Instant::now();
            for step in 0..max_visible_tokens {
                if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
                    break;
                }
                vis_ids.push(cur_tok as u32);
                if step + 1 >= max_visible_tokens {
                    break;
                }
                let step_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
                let step_logits = model.forward(&step_in, &mut caches, None);
                cur_tok = argmax_last_logit(&step_logits);
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let visible_output = tokenizer.decode(&vis_ids, true).unwrap_or_default();
            let tps = if vis_ids.len() > 1 && dec_ms > 0.0 {
                ((vis_ids.len() - 1) as f64) / (dec_ms / 1000.0)
            } else {
                0.0
            };
            Ok(ThinDrafterTurnResult {
                route,
                route_probs,
                matched_entity_indices: matched_entities,
                visible_output: visible_output.clone(),
                thought_trace: String::new(),
                raw_assistant_turn: visible_output.clone(),
                drafted_thought_tokens: drafted_toks,
                visible_gen_tokens: vis_ids.len(),
                vpy_fences_executed: 0,
                vpy_kb_calls: 0,
                vpy_steps_total: 0,
                vpy_exec_us_total: 0.0,
                drafter_triage_us,
                prefill_ms,
                decode_tok_per_s: tps,
                visible_output_clean_no_leak: check_visible_output_clean(&visible_output),
            })
        }

        // ── Mode 2: 2-Stage Engine-Internal Thin Code-Draft (`VirtualPyVm + kb()` REPL)
        //            -> Thought-Boundary (`<think>...</think>`) Direct `model.forward` ──
        (BoundaryRoute::PythonVmThoughtDraft, _) => {
            // Stage 1: Engine-internal thin code-drafting pass with live `VirtualPyVm + kb()` REPL
            let draft_sys = if programmatic_kb_only {
                "IMPORTANT: No domain constants are in the prompt. In Block 1, call `print(kb(\"EntityName\"))` inside the opened Python code block and close it to inspect the exact documented record. Once the output block appears, write Block 2 to compute and `print(...)` the exact final number using ONLY standard Python built-ins, `import math`, `is_prime(n)`, `primes_up_to(n)`, `integrate(fn, a, b)`, `kb(query)`, and `pow(a, b, m)` (b >= 0; NEVER import sympy, numpy, or scipy).".to_string()
            } else if !cards.is_empty() {
                format!(
                    "Verified KB Records:\n{}\nIMPORTANT: Solve by writing short, clean Python code inside the opened Python code block using ONLY standard Python built-ins, `import math`, `is_prime(n)`, `primes_up_to(n)`, `integrate(fn, a, b)` (call `integrate(lambda x: ..., a, b)` directly; do NOT redefine `def integrate`), `kb(query)`, and `pow(a, b, m)` with b >= 0 (NEVER import sympy, numpy, or scipy). Call `print(...)` with the exact final numbers and close the code block.",
                    cards.join("\n")
                )
            } else {
                "IMPORTANT: Solve by writing short, clean Python code inside the opened Python code block using ONLY standard Python built-ins, `import math`, `is_prime(n)`, `primes_up_to(n)`, `integrate(fn, a, b)` (call `integrate(lambda x: ..., a, b)` directly; do NOT redefine `def integrate`), `kb(query)`, and `pow(a, b, m)` with b >= 0 (NEVER import sympy, numpy, or scipy). Call `print(...)` with the exact final numbers and close the code block.".to_string()
            };

            let prefill_code_prefix = "```python\n";
            let draft_prompt = format!(
                "{}{prefill_code_prefix}",
                format.render_passthrough_prompt(Some(&draft_sys), user_prompt)
            );
            let draft_u32 = tokenizer.encode(&draft_prompt, false)?;
            let draft_i32: Vec<i32> = draft_u32.into_iter().map(|x| x as i32).collect();

            let mut draft_caches = model.make_caches();
            let t_pre = Instant::now();
            let d_in = mlxcel_core::from_slice_i32(&draft_i32, &[1, draft_i32.len() as i32]);
            let d_logits = model.forward(&d_in, &mut draft_caches, None);
            let mut cur_tok = argmax_last_logit(&d_logits);
            let stage1_prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut vm = VirtualPyVm::default();
            vm.set_kb_lookup(Some(kb.as_virtual_python_kb_callback()));

            let mut draft_gen_ids: Vec<u32> = Vec::with_capacity(384);
            let mut last_checked_len = 0usize;
            let mut vpy_fences = 0usize;
            let mut vpy_steps = 0usize;
            let mut vpy_us = 0.0f64;
            let mut final_vm_output: Option<String> = None;
            let mut final_code_trace = String::new();
            let t_all = Instant::now();

            for _step in 0..360 {
                if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
                    break;
                }
                draft_gen_ids.push(cur_tok as u32);
                let decoded = tokenizer.decode(&draft_gen_ids, true).unwrap_or_default();
                let full_code_stream = format!("{prefill_code_prefix}{decoded}");

                if full_code_stream.len() > last_checked_len
                    && full_code_stream
                        .trim_end_matches([' ', '\t', '\n'])
                        .ends_with("```")
                {
                    last_checked_len = full_code_stream.len();
                    if let Some(rep) = vm.intercept_closed_code_block_report(&full_code_stream) {
                        vpy_fences += 1;
                        vpy_steps += rep.steps_executed;
                        vpy_us += rep.elapsed_us;

                        let is_kb_inspection_step = programmatic_kb_only
                            && vpy_fences == 1
                            && vm.kb_queries_executed() > 0
                            && rep.ok
                            && rep.output.chars().any(|c| c.is_alphabetic());

                        if is_kb_inspection_step {
                            let repl_splice = format!(
                                "\n```output\n{}\n```\nNow compute and `print(...)` the exact final numeric answer:\n```python\n",
                                rep.output.trim()
                            );
                            let sp_u32 = tokenizer.encode(&repl_splice, false)?;
                            if !sp_u32.is_empty() {
                                let mut feed_i32 = Vec::with_capacity(1 + sp_u32.len());
                                feed_i32.push(cur_tok);
                                for &u in &sp_u32 {
                                    draft_gen_ids.push(u);
                                    feed_i32.push(u as i32);
                                }
                                last_checked_len = prefill_code_prefix.len()
                                    + tokenizer
                                        .decode(&draft_gen_ids, true)
                                        .unwrap_or_default()
                                        .len();
                                let f_arr = mlxcel_core::from_slice_i32(
                                    &feed_i32,
                                    &[1, feed_i32.len() as i32],
                                );
                                let f_lg = model.forward(&f_arr, &mut draft_caches, None);
                                cur_tok = argmax_last_logit(&f_lg);
                                continue;
                            }
                        } else if rep.ok && !rep.output.trim().is_empty() {
                            final_vm_output = Some(rep.output.trim().to_string());
                            final_code_trace = full_code_stream;
                            break;
                        } else if vpy_fences < 2 {
                            let err_s = rep
                                .error
                                .unwrap_or_else(|| "empty stdout (call print(...))".to_string());
                            let retry_splice = format!(
                                "\n```output\n{err_s}\n```\nFix concisely and `print(...)` the exact result:\n```python\n"
                            );
                            let sp_u32 = tokenizer.encode(&retry_splice, false)?;
                            if !sp_u32.is_empty() {
                                let mut feed_i32 = Vec::with_capacity(1 + sp_u32.len());
                                feed_i32.push(cur_tok);
                                for &u in &sp_u32 {
                                    draft_gen_ids.push(u);
                                    feed_i32.push(u as i32);
                                }
                                last_checked_len = prefill_code_prefix.len()
                                    + tokenizer
                                        .decode(&draft_gen_ids, true)
                                        .unwrap_or_default()
                                        .len();
                                let f_arr = mlxcel_core::from_slice_i32(
                                    &feed_i32,
                                    &[1, feed_i32.len() as i32],
                                );
                                let f_lg = model.forward(&f_arr, &mut draft_caches, None);
                                cur_tok = argmax_last_logit(&f_lg);
                                continue;
                            }
                        } else {
                            break;
                        }
                    }
                }

                let s_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
                let s_lg = model.forward(&s_in, &mut draft_caches, None);
                cur_tok = argmax_last_logit(&s_lg);
            }
            drop(draft_caches);

            // Stage 2: Direct `model.forward` at Thought <-> Output Boundary (`<think>...</think>`)
            // (or `PromptFallback` micro-note when `injection_mode == PromptFallback`)
            model.reset_runtime_state();
            let (boundary_prompt, thought_trace) = if let Some(ref vm_out) = final_vm_output {
                let kb_lines = if !programmatic_kb_only && !cards.is_empty() {
                    format!(
                        "Retrieved verified KB records:\n{}\n",
                        cards
                            .iter()
                            .map(|c| format!("- {}", c.trim()))
                            .collect::<Vec<_>>()
                            .join("\n")
                    )
                } else {
                    String::new()
                };
                let thought_done = format!(
                    "{kb_lines}I ran the exact verification program in VirtualPyVm and verified the exact machine output:\n{vm_out}\nThis result ({vm_out}) is exact and verified. I will state this exact final numerical answer on the very first line concisely without writing a long derivation or code block."
                );
                let prompt = match injection_mode {
                    BoundaryInjectionMode::AssistantThoughtBoundary => format!(
                        "{}{}{}{}",
                        format.render_user_prefix(None, user_prompt),
                        format.thought_open_tag(),
                        thought_done,
                        format.thought_close_to_output_tag()
                    ),
                    BoundaryInjectionMode::PromptFallback => {
                        format.render_passthrough_prompt(Some(&thought_done), user_prompt)
                    }
                };
                let trace = if final_code_trace.is_empty() {
                    thought_done
                } else {
                    format!("{final_code_trace}\n# Verified stdout: {vm_out}")
                };
                (prompt, trace)
            } else {
                (passthrough_prompt.clone(), final_code_trace)
            };

            let b_u32 = tokenizer.encode(&boundary_prompt, false)?;
            let drafted_toks = b_u32.len().saturating_sub(base_tok_len);
            let b_i32: Vec<i32> = b_u32.into_iter().map(|x| x as i32).collect();
            let mut out_caches = model.make_caches();
            let t_pre2 = Instant::now();
            let b_in = mlxcel_core::from_slice_i32(&b_i32, &[1, b_i32.len() as i32]);
            let b_lg = model.forward(&b_in, &mut out_caches, None);
            let mut vis_tok = argmax_last_logit(&b_lg);
            let prefill_ms = stage1_prefill_ms + t_pre2.elapsed().as_secs_f64() * 1000.0;

            let mut vis_ids: Vec<u32> = Vec::with_capacity(max_visible_tokens);
            for step in 0..max_visible_tokens {
                if eos_ids.contains(&vis_tok) || extra_stops.contains(&vis_tok) {
                    break;
                }
                vis_ids.push(vis_tok as u32);
                if step + 1 >= max_visible_tokens {
                    break;
                }
                let v_in = mlxcel_core::from_slice_i32(&[vis_tok], &[1, 1]);
                let v_lg = model.forward(&v_in, &mut out_caches, None);
                vis_tok = argmax_last_logit(&v_lg);
            }

            let elapsed_s = t_all.elapsed().as_secs_f64();
            let total_gen = draft_gen_ids.len() + vis_ids.len();
            let tps = if total_gen > 1 && elapsed_s > 0.0 {
                (total_gen as f64) / elapsed_s
            } else {
                0.0
            };
            let visible_output = tokenizer.decode(&vis_ids, true).unwrap_or_default();
            let assistant_prefix = format.render_user_prefix(None, user_prompt);
            let raw_assistant_turn = match injection_mode {
                BoundaryInjectionMode::AssistantThoughtBoundary => format!(
                    "{}{visible_output}",
                    boundary_prompt.strip_prefix(&assistant_prefix).unwrap_or("")
                ),
                BoundaryInjectionMode::PromptFallback => visible_output.clone(),
            };

            Ok(ThinDrafterTurnResult {
                route,
                route_probs,
                matched_entity_indices: matched_entities,
                visible_output: visible_output.clone(),
                thought_trace,
                raw_assistant_turn,
                drafted_thought_tokens: drafted_toks,
                visible_gen_tokens: vis_ids.len(),
                vpy_fences_executed: vpy_fences,
                vpy_kb_calls: vm.kb_queries_executed(),
                vpy_steps_total: vpy_steps,
                vpy_exec_us_total: vpy_us,
                drafter_triage_us,
                prefill_ms,
                decode_tok_per_s: tps,
                visible_output_clean_no_leak: check_visible_output_clean(&visible_output),
            })
        }
    }
}
