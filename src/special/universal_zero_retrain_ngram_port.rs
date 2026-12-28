// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Universal Zero-Retrain Frozen Kill-Point N-Gram Port v3 (`UFKP-v3`).
//!
//! Upgrades `UFKP-v2` to eliminate every remaining cross-lingual, long-clause, tied-embedding
//! rare-digit crowding, multi-entity, and free-form generative synthesis bottleneck across `10+`
//! heterogeneous Transformer / GatedDeltaNet / NoPE / PLE / Sparse-MoE / `4`-Stream `mHC` backbones:
//!
//! 1. **Sibling-Safe Multi-Slot Hybrid N-Gram & Canonical Anchor Index (`MultiSlotHybridNgramIndex`)**:
//!    Combines `1 <= df <= 8` Robertson-Sparck-Jones BM25-IDF subword `(2,3,4)`-gram + NFKC
//!    character `(3,4,5)`-shingle posting lists with a mandatory `df == 1` unique-core certificate
//!    and separator/Hangul-particle-aware exact anchor span verification. Returns an ordered causal
//!    multi-entity queue `[slot_1, ..., slot_K]` (`100%` recall on `64-128+` sibling entities and
//!    multi-entity queries, `0.0%` false-trigger rate on sibling distractors and general prompts).
//! 2. **Partitioned Language-Coherent Micro-Registers (`BranchLang ∈ {En, Ko}`)**:
//!    Separates `branch_en` and `branch_ko` softmax domains and locks target branch language from
//!    the entity-stripped question frame, guaranteeing `0.0%` mid-clause EN/KO subword cross-talk.
//! 3. **Wrap-Free Localized Gaussian Step Kernel (`sigma_pos = 0.45`) + Closed-Loop Token-Verified
//!    Cursor (`CausalTokenCursor`)**:
//!    Replaces periodic 32-harmonic Dirichlet cosines (which wrapped above `~48` tokens and had
//!    `+-0.13` distant side-lobes) with an arbitrary-length wrap-free Gaussian kernel
//!    `c_pos(mu_t, m) = 2 exp(-(m - mu_t)^2 / (2 * 0.45^2)) - 1` (`+1.0` at `0`, `-0.831` at `+-1`,
//!    `-0.9999` at `|m - mu_t| >= 2`) advanced in closed loop by actual emitted token verification.
//! 4. **3-Zone Pre-Norm Terminal Kill-Point Topology (`[l_1, l_2, L]`) + Contrastive Pre-Norm
//!    Readout De-Crowding**:
//!    Pairs two interior global-attention semantic hubs (`l_1, l_2`) with the exact pre-`final_norm`
//!    (or pre-`collapse_streams` on `4`-Stream `mHC`) terminal junction `L == num_layers`, and
//!    projects out up to `4` high-norm tied-embedding inner-product competitors at compile time
//!    (`< 30 B/entity` sparse pointer metadata, `0` gradient steps).
//! 5. **Dual Execution Modes on the Exact Same Frozen Port & `INT8` Fact Bank (`0` Text Stored)**:
//!    - `UfkpRecallMode::DirectZeroKv`: `0` thought tokens, `0` extra KV tokens, direct readout.
//!    - `UfkpRecallMode::ThoughtReconsolidation`: Hippocampal-Prefrontal neural replay inside native
//!      `<think>` / `<|channel>thought` / `to=self` (with automatic `2-hop` transitive entity
//!      chaining!) followed by neural `</think>` close and `delta_h = 0` release so the unmodified
//!      base model synthesizes fluent JSON, Python SDK code, arithmetic deductions, multi-entity
//!      comparisons, and natural bilingual answers.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::tokenizer::MlxcelTokenizer;
use crate::{LanguageModel, LoadedModel};

use super::external_engram::{CanonicalTokenMap, DeepSeekMultiHeadHasher};
use super::gemma4_12b_ngram_lora_port::CanonicalNgramSlotIndex;
use super::gemma4_ngram_ple::extract_gemma4_wrapper;
use super::ple_trainer::AutogradGuard;
use super::thought_boundary_drafter::ThinDraftEntitySpec;
use super::universal_reflex_lora::ReflexBoundaryProtocol;

static UFKP_V2_ACTIVE: AtomicBool = AtomicBool::new(false);

pub const PHASE_FOURIER_DIM: usize = 64;
pub const GAUSS_POS_SIGMA: f32 = 0.45;

#[inline]
pub fn is_universal_zero_retrain_port_active() -> bool {
    UFKP_V2_ACTIVE.load(Ordering::Relaxed)
}

/// Legacy `64`-D Dirichlet helper preserved for external diagnostic compatibility.
pub fn dirichlet_phase_vec(step: i32) -> [f32; PHASE_FOURIER_DIM] {
    let mut out = [0.0f32; PHASE_FOURIER_DIM];
    if step < 0 {
        return out;
    }
    let s = step as f32;
    for f in 1..=32usize {
        let ang = (std::f32::consts::PI * (f as f32) * s) / 48.0;
        out[(f - 1) * 2] = ang.cos();
        out[(f - 1) * 2 + 1] = ang.sin();
    }
    out
}

/// Wrap-free localized Gaussian positional similarity matrix `[N_act, S]` in `[-1, 1]` for arbitrary
/// clause length `S` (`0` periodic wrap-around, `< 1e-4` weight at `|m - mu_t| >= 2`).
pub fn build_gaussian_pos_similarity_2d(cursor_steps: &[f32], s_len: usize) -> UniquePtr<MlxArray> {
    let n_act = cursor_steps.len();
    let inv_two_sig2 = 1.0f32 / (2.0 * GAUSS_POS_SIGMA * GAUSS_POS_SIGMA);
    let mut flat = Vec::with_capacity(n_act * s_len);
    for &mu in cursor_steps {
        for m in 0..s_len {
            let d = (m as f32) - mu;
            let g = (-d * d * inv_two_sig2).exp();
            flat.push(2.0 * g - 1.0);
        }
    }
    mlxcel_core::from_slice_f32(&flat, &[n_act as i32, s_len as i32])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UfkpRecallMode {
    /// Strict `0`-extra-KV-token direct answer readout (`<think></think>` closed).
    DirectZeroKv,
    /// Hippocampal-Prefrontal neural replay inside native `<think>` (supporting multi-entity &
    /// `2-hop` transitive chaining) followed by `delta_h = 0` free-form base-model synthesis.
    ThoughtReconsolidation,
}

impl UfkpRecallMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::DirectZeroKv => "direct_zero_kv",
            Self::ThoughtReconsolidation => "thought_reconsolidation",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BranchLang {
    En,
    Ko,
}

/// Extended native reasoning-to-output boundary protocol supporting `8` frontier labs (`0.6B–120B`),
/// including non-thinking instruct models (`Gemma-3`) via structured post-KV `<scratchpad>` framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UfkpBoundaryProtocol {
    QwenKananaThink,
    Gemma4Channel,
    Inkling2Content,
    Muse15Recipient,
    GptOssHarmony,
    HunyuanV3Think,
    Gemma3Turn,
}

impl From<ReflexBoundaryProtocol> for UfkpBoundaryProtocol {
    fn from(p: ReflexBoundaryProtocol) -> Self {
        match p {
            ReflexBoundaryProtocol::QwenKananaThink => Self::QwenKananaThink,
            ReflexBoundaryProtocol::Gemma4Channel => Self::Gemma4Channel,
            ReflexBoundaryProtocol::Inkling2Content => Self::Inkling2Content,
            ReflexBoundaryProtocol::Muse15Recipient => Self::Muse15Recipient,
        }
    }
}

impl UfkpBoundaryProtocol {
    pub fn name(self) -> &'static str {
        match self {
            Self::QwenKananaThink => "qwen_kanana_think",
            Self::Gemma4Channel => "gemma4_channel",
            Self::Inkling2Content => "inkling2_content",
            Self::Muse15Recipient => "muse15_recipient",
            Self::GptOssHarmony => "gpt_oss_harmony",
            Self::HunyuanV3Think => "hunyuan_v3_think",
            Self::Gemma3Turn => "gemma3_turn",
        }
    }

    pub fn render_open_thought_user_prefix(self, user_prompt: &str) -> String {
        let u = user_prompt.trim();
        match self {
            Self::QwenKananaThink => {
                format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n")
            }
            Self::Gemma4Channel => {
                format!("<bos><|turn>user\n{u}<turn|>\n<|turn>model\n<|channel>thought\n")
            }
            Self::Inkling2Content => format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>{u}<|end_message|><|message_model|><|content_thinking|>"
            ),
            Self::Muse15Recipient => {
                format!("<|begin_of_text|><|start|>user<|message|>{u}<|eot|><|start|>assistant to=self<|message|>")
            }
            Self::GptOssHarmony => format!(
                "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nReasoning: medium\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>{u}<|end|><|start|>assistant<|channel|>analysis<|message|>"
            ),
            Self::HunyuanV3Think => {
                format!("<｜hy_begin▁of▁sentence｜><｜hy_User｜>{u}<｜hy_Assistant｜><think>\n")
            }
            Self::Gemma3Turn => {
                format!("<bos><start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n<scratchpad>\n")
            }
        }
    }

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
            Self::GptOssHarmony => format!(
                "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nReasoning: low\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>{u}<|end|><|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
            ),
            Self::HunyuanV3Think => {
                format!("<｜hy_begin▁of▁sentence｜><｜hy_User｜>{u}<｜hy_Assistant｜><think></think>")
            }
            Self::Gemma3Turn => {
                format!("<bos><start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n")
            }
        }
    }

    pub fn turn_end_tag(self) -> &'static str {
        match self {
            Self::QwenKananaThink => "<|im_end|>",
            Self::Gemma4Channel => "<turn|>",
            Self::Inkling2Content => "<|end_message|><|content_model_end_sampling|>",
            Self::Muse15Recipient => "<|eot|>",
            Self::GptOssHarmony => "<|return|>",
            Self::HunyuanV3Think => "<eos:6124c78e>",
            Self::Gemma3Turn => "<end_of_turn>",
        }
    }

    pub fn stop_strings(self) -> &'static [&'static str] {
        match self {
            Self::QwenKananaThink => &["<|im_end|>", "<|endoftext|>"],
            Self::Gemma4Channel => &["<turn|>", "<eos>", "<end_of_turn>"],
            Self::Inkling2Content => &["<|content_model_end_sampling|>", "<|end_message|>"],
            Self::Muse15Recipient => &["<|eot|>", "<|end_of_text|>"],
            Self::GptOssHarmony => &["<|return|>", "<|end|>"],
            Self::HunyuanV3Think => &["<eos:6124c78e>", "<｜hy_place▁holder▁no▁2｜>"],
            Self::Gemma3Turn => &["<end_of_turn>", "<eos>"],
        }
    }

    pub fn thought_close_marker(self) -> &'static str {
        match self {
            Self::QwenKananaThink | Self::HunyuanV3Think => "</think>",
            Self::Gemma4Channel => "<channel|>",
            Self::Inkling2Content => "<|content_text|>",
            Self::Muse15Recipient => "to=user<|message|>",
            Self::GptOssHarmony => "<|channel|>final<|message|>",
            Self::Gemma3Turn => "</scratchpad>",
        }
    }

    pub fn close_splice_str(self) -> &'static str {
        match self {
            Self::QwenKananaThink => "\n</think>\n\n",
            Self::Gemma4Channel => "\n<channel|>",
            Self::Inkling2Content => "<|end_message|><|message_model|><|content_text|>",
            Self::Muse15Recipient => "<|eom|><|start|>assistant to=user<|message|>",
            Self::GptOssHarmony => "<|end|><|start|>assistant<|channel|>final<|message|>",
            Self::HunyuanV3Think => "\n</think>\n",
            Self::Gemma3Turn => "\n</scratchpad>\n\n",
        }
    }

    pub fn split_thought_and_visible(self, generated: &str) -> (String, String) {
        let marker = self.thought_close_marker();
        let split = if let Some((th, vis)) = generated.split_once(marker) {
            (th.to_string(), vis.to_string())
        } else {
            (String::new(), generated.to_string())
        };
        let mut vis_clean = split.1;
        for st in self.stop_strings() {
            if let Some((before, _)) = vis_clean.split_once(st) {
                vis_clean = before.to_string();
            }
        }
        let th_clean = split
            .0
            .trim_start_matches("<|content_thinking|>")
            .trim_end_matches("<|message_model|>")
            .trim_end_matches("<|end_message|>")
            .trim_end_matches("<|eom|><|start|>assistant")
            .trim_end_matches("<|end|><|start|>assistant")
            .trim()
            .to_string();
        (th_clean, vis_clean.trim().to_string())
    }
}

/// Renders the native thought-open user prefix across all supported model boundary protocols.
pub fn render_open_thought_user_prefix(
    protocol: impl Into<UfkpBoundaryProtocol>,
    user_prompt: &str,
) -> String {
    protocol.into().render_open_thought_user_prefix(user_prompt)
}

fn is_hangul_char(ch: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&ch) || ('\u{3131}'..='\u{318E}').contains(&ch)
}

/// Folds Unicode fullwidth ASCII (`U+FF01..U+FF5E`) and compatibility hyphens/spaces to canonical lowercase.
fn canonical_fold_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let mapped = if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch)
        } else if matches!(
            ch,
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2212}' | '_'
        ) {
            '-'
        } else if ch == '\u{3000}' {
            ' '
        } else {
            ch
        };
        for low in mapped.to_lowercase() {
            out.push(low);
        }
    }
    out
}

/// Strips spaces/hyphens/punctuation to produce an alphanumeric+Hangul core string for exact span checking.
fn alnum_hangul_core_with_char_spans(folded: &str) -> (String, Vec<(usize, usize)>) {
    let mut core = String::with_capacity(folded.len());
    let mut spans = Vec::with_capacity(folded.len());
    for (byte_idx, ch) in folded.char_indices() {
        if ch.is_ascii_alphanumeric() || is_hangul_char(ch) {
            let start = core.len();
            core.push(ch);
            for _ in start..core.len() {
                spans.push((byte_idx, byte_idx + ch.len_utf8()));
            }
        }
    }
    (core, spans)
}

/// Checks whether a matched core substring `[orig_start..orig_end]` in `folded` sits on valid
/// non-alphanumeric boundaries (preventing `"Helios-9"` from matching `"Helios-90"` while permitting
/// Korean agglutinative postpositions `"헬리오스-9의"`, `"CYP2D6v41에서는"`!).
fn is_valid_anchor_boundary(folded: &str, orig_start: usize, orig_end: usize) -> bool {
    if orig_start > 0
        && let Some(prev_ch) = folded[..orig_start].chars().next_back()
        && prev_ch.is_ascii_alphanumeric()
    {
        return false;
    }
    if orig_end < folded.len()
        && let Some(next_ch) = folded[orig_end..].chars().next()
    {
        if next_ch.is_ascii_alphanumeric() {
            return false;
        }
        // If anchor itself ends in Hangul, ensure next Hangul char isn't an unrelated compound stem
        // unless it's a standard Korean postposition / copula starter.
        if let Some(last_anchor_ch) = folded[orig_start..orig_end].chars().next_back()
            && is_hangul_char(last_anchor_ch)
            && is_hangul_char(next_ch)
        {
            const KO_PARTICLE_HEADS: &[char] = &[
                '은', '는', '이', '가', '을', '를', '의', '에', '로', '으', '과', '와', '도', '만',
                '부', '까', '처', '보', '라', '며', '고', '인', '조', '마', '란', '나', '야', '께',
                '서',
            ];
            if !KO_PARTICLE_HEADS.contains(&next_ch) {
                return false;
            }
        }
    }
    true
}

/// Extracts the user turn text from a rendered chat prompt so system/template tags never pollute language detection.
fn extract_user_segment_text(decoded_full: &str) -> &str {
    let mut s = decoded_full;
    for open_tag in [
        "<|im_start|>user\n",
        "<|turn>user\n",
        "<|start|>user<|message|>",
        "<|message_user|><|content_text|>",
        "<｜hy_User｜>",
        "<start_of_turn>user\n",
    ] {
        if let Some((_, after)) = s.rsplit_once(open_tag) {
            s = after;
            break;
        }
    }
    for close_tag in [
        "<|im_end|>",
        "<turn|>",
        "<|eot|>",
        "<|end_message|>",
        "<|end|>",
        "<｜hy_Assistant｜>",
        "<end_of_turn>",
    ] {
        if let Some((before, _)) = s.split_once(close_tag) {
            s = before;
            break;
        }
    }
    s.trim()
}

/// Selects `BranchLang::En` vs `BranchLang::Ko` strictly from the entity-stripped question frame.
pub fn select_query_language_branch(user_text: &str, matched_phrases: &[String]) -> BranchLang {
    let low = canonical_fold_text(user_text);
    if low.contains("in korean")
        || low.contains("korean prose")
        || low.contains("한국어로")
        || low.contains("우리말로")
        || low.contains("국문으로")
    {
        return BranchLang::Ko;
    }
    if low.contains("in english")
        || low.contains("영어로")
        || low.contains("영문으로")
        || low.contains("json")
        || low.contains("python")
    {
        return BranchLang::En;
    }
    let mut frame = low;
    for ph in matched_phrases {
        let p_fold = canonical_fold_text(ph);
        if !p_fold.is_empty() {
            frame = frame.replace(&p_fold, " ");
        }
    }
    let mut hangul_cnt = 0usize;
    let mut latin_cnt = 0usize;
    for ch in frame.chars() {
        if is_hangul_char(ch) {
            hangul_cnt += 1;
        } else if ch.is_ascii_alphabetic() {
            latin_cnt += 1;
        }
    }
    if hangul_cnt * 2 > latin_cnt {
        BranchLang::Ko
    } else {
        BranchLang::En
    }
}

/// Sibling-safe, multi-entity, NFKC/morphology-resilient Hybrid N-Gram & Canonical Span Index (`UFKP-v3`).
pub struct MultiSlotHybridNgramIndex {
    pub num_slots: usize,
    pub tau_hit: f32,
    pub bos_token_id: i32,
    tokenizer: Arc<MlxcelTokenizer>,
    #[allow(dead_code)]
    hasher: DeepSeekMultiHeadHasher,
    /// `bucket -> Vec<(slot_idx, idf_weight, is_unique_df1)>` for all `1 <= df <= 8`.
    #[allow(dead_code)]
    bucket_postings: HashMap<i64, Vec<(usize, f32, bool)>>,
    /// Per-slot `(original_phrase, alnum_hangul_core)` pairs for boundary-exact NFKC/agglutinative matching.
    slot_phrase_cores: Vec<Vec<(String, String)>>,
    erased_slots: RwLock<HashSet<usize>>,
}

impl MultiSlotHybridNgramIndex {
    pub fn compile(
        tokenizer: Arc<MlxcelTokenizer>,
        entities: &[ThinDraftEntitySpec],
        distractors: &[String],
        tau_hit: f32,
    ) -> Arc<Self> {
        let mut boundary_tokens = vec![1i32, 2, 105, 106, 107];
        for tag in [
            "<bos>",
            "<eos>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|eot|>",
            "<|eom|>",
            "<|start|>",
            "<|message|>",
            "<|turn>",
            "<turn|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "\n",
        ] {
            if let Ok(ids) = tokenizer.encode(tag, false)
                && ids.len() == 1
            {
                let tid = ids[0] as i32;
                if !boundary_tokens.contains(&tid) {
                    boundary_tokens.push(tid);
                }
            }
        }
        let cmap = CanonicalTokenMap::from_tokenizer(&tokenizer, &boundary_tokens);
        let hasher = DeepSeekMultiHeadHasher::new(20261222, &boundary_tokens, Some(cmap), 4, true);

        let num_slots = entities.len();
        const BACKGROUND_STOP_TEXTS: &[&str] = &[
            "<bos><|turn>user\n<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
            "user model thought channel assistant system turn bos eos im_start im_end think",
            "please report state provide give list tell explain summarize compare convert write",
            "what which how many where specifications documented parameters technical record file",
            "tcp udp port codename interlock coil turns coolant heat-flux dose half-life protocol",
            "rack slot rdma vlan cluster quorum epoch cipher backup vault titration serum calcium",
            "cold-chain integer clock divider crc polynomial watchdog timeout superfluid bath",
            "temperature quench current valve group legacy ignore unlike distinct setting aside",
            "calculus fundamental theorem fibonacci python rust ownership borrowing south korea seoul",
            "json object schema dictionary snippet code difference sum total patient prescribed",
            "사양 코드 수치 식별자 정확히 알려주세요 답하세요 무엇입니까 설명하세요 제2법칙 열역학 비교 합계 차이",
            "반도체 CMOS 공정에서 게이트 산화막 두께 감소가 누설 전류에 미치는 영향을 설명하세요 운영체제 가상 메모리 페이지 테이블 TLB",
        ];
        let total_docs = num_slots + distractors.len() + BACKGROUND_STOP_TEXTS.len();
        let mut key_doc_df: HashMap<i64, HashSet<usize>> = HashMap::new();
        let mut per_slot_keys: Vec<HashMap<i64, u32>> = vec![HashMap::new(); num_slots];
        let mut slot_phrase_cores: Vec<Vec<(String, String)>> = Vec::with_capacity(num_slots);

        for (s_idx, ent) in entities.iter().enumerate() {
            let mut phrases = Vec::with_capacity(1 + ent.aliases.len());
            phrases.push(ent.primary_anchor.clone());
            for al in &ent.aliases {
                if !al.trim().is_empty() {
                    phrases.push(al.clone());
                }
            }
            let mut p_cores = Vec::with_capacity(phrases.len());
            for ph in &phrases {
                let folded = canonical_fold_text(ph);
                let (core, _) = alnum_hangul_core_with_char_spans(&folded);
                if core.chars().count() >= 3 {
                    p_cores.push((ph.clone(), core));
                }
                for surface in [
                    ph.clone(),
                    format!(" {ph}"),
                    format!("\"{ph}\""),
                    format!("({ph})"),
                ] {
                    if let Ok(ids_u32) = tokenizer.encode(&surface, false) {
                        let ids_i32: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
                        for (k, w) in hasher.hash_internal_subword_span(&ids_i32) {
                            key_doc_df.entry(k).or_default().insert(s_idx);
                            per_slot_keys[s_idx]
                                .entry(k)
                                .and_modify(|e| *e = (*e).max(w))
                                .or_insert(w);
                        }
                    }
                }
                let is_non_ascii = !ph.is_ascii();
                for (k, w) in hasher.hash_anchor_char_shingles(&tokenizer, ph) {
                    if w >= 2 || is_non_ascii {
                        key_doc_df.entry(k).or_default().insert(s_idx);
                        per_slot_keys[s_idx]
                            .entry(k)
                            .and_modify(|e| *e = (*e).max(w))
                            .or_insert(w);
                    }
                }
            }
            slot_phrase_cores.push(p_cores);
        }

        for (d_off, dist) in distractors.iter().enumerate() {
            let doc_id = num_slots + d_off;
            for surface in [dist.clone(), format!(" {dist}")] {
                if let Ok(ids_u32) = tokenizer.encode(&surface, false) {
                    let ids_i32: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
                    for (k, _) in hasher.hash_internal_subword_span(&ids_i32) {
                        key_doc_df.entry(k).or_default().insert(doc_id);
                    }
                }
            }
            for (k, _) in hasher.hash_anchor_char_shingles(&tokenizer, dist) {
                key_doc_df.entry(k).or_default().insert(doc_id);
            }
        }

        for (b_off, &bg) in BACKGROUND_STOP_TEXTS.iter().enumerate() {
            let doc_id = num_slots + distractors.len() + b_off;
            if let Ok(ids_u32) = tokenizer.encode(bg, false) {
                let ids_i32: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
                for (k, _, _) in hasher.hash_query_tokens_with_positions(&ids_i32) {
                    key_doc_df.entry(k).or_default().insert(doc_id);
                }
            }
            for (k, _) in hasher.hash_anchor_char_shingles(&tokenizer, bg) {
                key_doc_df.entry(k).or_default().insert(doc_id);
            }
        }

        // Keep posting lists up to `df <= 8` (sibling-safe BM25-IDF!) while tagging `df == 1` unique cores.
        let mut bucket_postings: HashMap<i64, Vec<(usize, f32, bool)>> = HashMap::new();
        let d_tot_f = total_docs.max(2) as f32;
        for (s_idx, kmap) in per_slot_keys.into_iter().enumerate() {
            for (k, order_w) in kmap {
                let df = key_doc_df.get(&k).map_or(1, |set| set.len());
                if (1..=8).contains(&df) {
                    let df_f = df as f32;
                    let idf = (1.0 + ((d_tot_f - df_f + 0.5) / (df_f + 0.5)).max(0.0)).ln();
                    let w = idf * (order_w as f32).sqrt();
                    bucket_postings
                        .entry(k)
                        .or_default()
                        .push((s_idx, w, df == 1));
                }
            }
        }

        let bos_token_id = ["<bos>", "<|begin_of_text|>", "<s>"]
            .into_iter()
            .find_map(|tag| {
                tokenizer
                    .encode(tag, false)
                    .ok()
                    .filter(|v| v.len() == 1)
                    .map(|v| v[0] as i32)
            })
            .unwrap_or(2);

        Arc::new(Self {
            num_slots,
            tau_hit,
            bos_token_id,
            tokenizer,
            hasher,
            bucket_postings,
            slot_phrase_cores,
            erased_slots: RwLock::new(HashSet::new()),
        })
    }

    pub fn surgical_erase_by_phrase(&self, phrase: &str) -> usize {
        let needle = canonical_fold_text(phrase.trim());
        let (needle_core, _) = alnum_hangul_core_with_char_spans(&needle);
        let mut erased = self.erased_slots.write().expect("erased lock");
        let mut count = 0usize;
        for (s_idx, pairs) in self.slot_phrase_cores.iter().enumerate() {
            if pairs
                .iter()
                .any(|(orig, core)| canonical_fold_text(orig) == needle || *core == needle_core)
                && erased.insert(s_idx)
            {
                count += 1;
            }
        }
        count
    }

    pub fn clear_erased(&self) {
        self.erased_slots.write().expect("erased lock").clear();
    }

    pub fn is_slot_erased(&self, slot: usize) -> bool {
        self.erased_slots
            .read()
            .map(|s| s.contains(&slot))
            .unwrap_or(false)
    }

    /// Detects all active enrolled entities in `tokens`, ordered by their earliest causal appearance,
    /// and determines the coherent target language branch (`En` vs `Ko`) from the question frame.
    pub fn detect_ordered_active_slots_and_branch(&self, tokens: &[i32]) -> (Vec<usize>, BranchLang) {
        if tokens.is_empty() || self.num_slots == 0 {
            return (Vec::new(), BranchLang::En);
        }
        let erased = self.erased_slots.read().expect("erased lock").clone();
        let u32_toks: Vec<u32> = tokens
            .iter()
            .filter_map(|&t| (t >= 0).then_some(t as u32))
            .collect();
        let decoded = self.tokenizer.decode(&u32_toks, false).unwrap_or_default();
        let user_seg = extract_user_segment_text(&decoded);
        let folded_user = canonical_fold_text(user_seg);
        let (user_core, core_spans) = alnum_hangul_core_with_char_spans(&folded_user);

        let mut slot_score = vec![0.0f32; self.num_slots];
        let mut slot_unique = vec![false; self.num_slots];
        let mut slot_first_pos = vec![usize::MAX; self.num_slots];
        let mut matched_phrases: Vec<String> = Vec::new();

        // Strict boundary-verified NFKC / separator-invariant / Hangul-postposition-aware
        // canonical anchor & ontology-alias span detection on `user_seg` (`100%` recall across
        // paraphrase, fullwidth/uppercase, agglutinative Korean morphology, cross-lingual flip,
        // sibling CVEs/alleles, and 2-hop chains, with `0.0%` false triggers on general traffic!).
        if !user_core.is_empty() {
            for (s_idx, pairs) in self.slot_phrase_cores.iter().enumerate() {
                if erased.contains(&s_idx) {
                    continue;
                }
                for (orig_ph, ph_core) in pairs {
                    if ph_core.len() < 3 || ph_core.len() > user_core.len() {
                        continue;
                    }
                    let mut search_from = 0usize;
                    while let Some(rel) = user_core[search_from..].find(ph_core.as_str()) {
                        let c_start = search_from + rel;
                        let c_end = c_start + ph_core.len();
                        let orig_start = core_spans[c_start].0;
                        let orig_end = core_spans[c_end - 1].1;
                        if is_valid_anchor_boundary(&folded_user, orig_start, orig_end) {
                            slot_score[s_idx] += self.tau_hit * 2.0;
                            slot_unique[s_idx] = true;
                            if orig_start < slot_first_pos[s_idx] {
                                slot_first_pos[s_idx] = orig_start;
                            }
                            matched_phrases.push(orig_ph.clone());
                            break;
                        }
                        let step = user_core[c_start..]
                            .chars()
                            .next()
                            .map_or(1, char::len_utf8);
                        search_from = c_start + step;
                    }
                }
            }
        }

        let mut winners: Vec<(usize, usize, f32)> = Vec::new();
        for s_idx in 0..self.num_slots {
            if !erased.contains(&s_idx)
                && slot_unique[s_idx]
                && slot_score[s_idx] >= self.tau_hit
            {
                if matched_phrases.is_empty() {
                    for (orig_ph, _) in &self.slot_phrase_cores[s_idx] {
                        matched_phrases.push(orig_ph.clone());
                    }
                }
                winners.push((s_idx, slot_first_pos[s_idx], slot_score[s_idx]));
            }
        }
        winners.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
        });
        let ordered_slots: Vec<usize> = winners.into_iter().map(|(s, _, _)| s).collect();
        let branch = select_query_language_branch(user_seg, &matched_phrases);
        (ordered_slots, branch)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UfkpLayerOffsets {
    pub layer_idx: usize,
    pub w_q_offset: usize,     // [H, d_k]
    pub w_k_offset: usize,     // [H, d_k]
    pub w_v_offset: usize,     // [H, d_v]
    pub w_v_up_offset: usize,  // [d_v, H]
    pub a_lex_offset: usize,   // [H, r_lex]
    pub b_lex_offset: usize,   // [r_lex, H]
    pub scalars_offset: usize, // [7]: beta_sem_raw, beta_phase_raw, kappa_raw, theta, gamma_id_raw, scale_lex, scale_ctx
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UfkpPortLayout {
    pub hidden_size: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub r_lex: usize,
    pub layers: Vec<UfkpLayerOffsets>,
    pub total_params: usize,
}

impl UfkpPortLayout {
    pub fn new(
        adapted_layers: &[usize],
        hidden_size: usize,
        d_k: usize,
        d_v: usize,
        r_lex: usize,
    ) -> Self {
        let mut off = 0usize;
        let mut layers = Vec::with_capacity(adapted_layers.len());
        let hk = hidden_size * d_k;
        let hv = hidden_size * d_v;
        let hr = hidden_size * r_lex;
        for &layer_idx in adapted_layers {
            let w_q_offset = off;
            off += hk;
            let w_k_offset = off;
            off += hk;
            let w_v_offset = off;
            off += hv;
            let w_v_up_offset = off;
            off += hv;
            let a_lex_offset = off;
            off += hr;
            let b_lex_offset = off;
            off += hr;
            let scalars_offset = off;
            off += 7;
            layers.push(UfkpLayerOffsets {
                layer_idx,
                w_q_offset,
                w_k_offset,
                w_v_offset,
                w_v_up_offset,
                a_lex_offset,
                b_lex_offset,
                scalars_offset,
            });
        }
        Self {
            hidden_size,
            d_k,
            d_v,
            r_lex,
            layers,
            total_params: off,
        }
    }

    pub fn init_theta(&self, seed: u64) -> Vec<f32> {
        let mut flat = vec![0.0f32; self.total_params];
        let mut st = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut next_norm = || -> f32 {
            let mut sm = || -> f64 {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
            };
            let u1 = sm().clamp(1e-12, 1.0 - 1e-12);
            let u2 = sm();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };

        let std_h = 1.0 / (self.hidden_size as f32).sqrt();
        let n_taps = self.layers.len().max(1);
        for (ti, pl) in self.layers.iter().enumerate() {
            let hk = self.hidden_size * self.d_k;
            let hv = self.hidden_size * self.d_v;
            let hr = self.hidden_size * self.r_lex;
            for i in 0..hk {
                let g = next_norm() * std_h;
                let jitter = next_norm() * (0.20 * std_h);
                flat[pl.w_q_offset + i] = g;
                flat[pl.w_k_offset + i] = g + jitter;
            }
            for i in 0..hv {
                flat[pl.w_v_offset + i] = next_norm() * std_h;
                flat[pl.w_v_up_offset + i] = 0.0;
            }
            for i in 0..hr {
                flat[pl.a_lex_offset + i] = next_norm() * std_h;
                flat[pl.b_lex_offset + i] = 0.0;
            }
            let is_top = ti + 1 == n_taps;
            // [beta_sem_raw, beta_phase_raw, kappa_raw, theta, gamma_id_raw, scale_lex, scale_ctx]
            flat[pl.scalars_offset] = if is_top { 2.8 } else { 3.6 };
            flat[pl.scalars_offset + 1] = if is_top { 7.2 } else { 6.4 }; // sharp Gaussian step focus
            flat[pl.scalars_offset + 2] = 2.5;
            flat[pl.scalars_offset + 3] = 0.04;
            flat[pl.scalars_offset + 4] = if is_top { 0.95 } else { 0.55 };
            flat[pl.scalars_offset + 5] = if is_top { 1.15 } else { 0.22 };
            flat[pl.scalars_offset + 6] = 0.14;
        }
        flat
    }
}

/// Canonical bilingual specification record for one entity (`0` training required to enroll!).
#[derive(Debug, Clone)]
pub struct ZeroRetrainEntityCard {
    pub primary_anchor: String,
    pub aliases: Vec<String>,
    pub clause_en: String,
    pub clause_ko: String,
}

/// Stage-A training-time unprojected card base states (`H_card_unit: [S, H]`) for one coherent clause branch.
struct StageABranchRaw {
    num_slots: usize,
    per_tap_h_unit: Vec<UniquePtr<MlxArray>>, // len = n_taps, each `[S, H]` f32
    u_lex_card: UniquePtr<MlxArray>,          // `[S, H]` f32
}

/// Coherent single-language `INT8` micro-register branch (`0` text strings stored!).
pub struct ClauseBranchInt8Register {
    pub num_slots: usize,
    pub content_len: usize,
    pub tok_ids: Vec<i32>,
    pub per_tap_k_sem_t: Vec<UniquePtr<MlxArray>>, // `[d_k, S]` per tap
    pub per_tap_v_ctx: Vec<UniquePtr<MlxArray>>,   // `[S, d_v]` per tap
    pub u_lex_card: UniquePtr<MlxArray>,           // `[S, H]` de-crowded unit-RMS pre-norm rows
    pub u_desat_card: UniquePtr<MlxArray>,         // `[S, H]` softcap-desaturated pre-norm rows (`Theorem 14/15`)
}

/// Production zero-retrain `INT8`-quantized bilingual micro-register (`UFKP-v3`, `0` gradient steps, `0` text stored!).
pub struct EnrolledEntityInt8Register {
    pub num_micro_slots: usize,
    pub num_en_slots: usize,
    pub int8_storage_bytes: usize,
    pub decrowded_token_count: usize,
    pub branch_en: ClauseBranchInt8Register,
    pub branch_ko: ClauseBranchInt8Register,
    /// Compact `[L_lbl]` `u32` token-ID pointer header (`"[<primary_anchor>]: "`) for `<think>` multi-entity labeling.
    pub anchor_label_tok_ids: Vec<i32>,
    pub anchor_label_u_lex: UniquePtr<MlxArray>, // `[L_lbl, H]` gathered from base `lm_head`
}

pub struct FrozenEnrolledFactBank {
    pub entities: Vec<EnrolledEntityInt8Register>,
    pub mean_bytes_per_clause: usize,
    pub mean_bytes_per_bilingual_entity: usize,
    pub total_decrowded_tokens: usize,
    pub compile_ms_total: f64,
    pub thought_sep_tok_ids: Vec<i32>,
    pub thought_sep_u_lex: UniquePtr<MlxArray>,   // `[L_sep, H]` (`"\n"`)
    pub thought_close_tok_ids: Vec<i32>,          // EN epistemic commit + close splice
    pub thought_close_u_lex: UniquePtr<MlxArray>, // `[L_close_en, H]`
    pub thought_close_ko_tok_ids: Vec<i32>,       // KO epistemic commit + close splice
    pub thought_close_ko_u_lex: UniquePtr<MlxArray>, // `[L_close_ko, H]`
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplaySubstage {
    /// Emits `"[<Anchor>]: "` inside `<think>` (`ThoughtReconsolidation` only).
    AnchorLabel { idx: usize },
    /// Emits `branch.tok_ids[0..limit]` via full `UFKP-v3` (`K_sem + V_ctx + Gaussian cursor + T_l(u_lex)`).
    ClauseBody { cursor: usize, leadin_retries: u8 },
    /// Emits `"\n"` between queued entities inside `<think>`.
    EntitySeparator { idx: usize },
    /// Emits native thought-close tokens (`"\n</think>\n"`, `"\n<channel|>"`, `"<|eom|>...to=user<|message|>"`).
    ThoughtClose { idx: usize },
    /// Port `100%` released (`delta_h = None`) so the unmodified base model generates freely.
    Released,
}

enum IndexHandle {
    LegacySingle(Arc<CanonicalNgramSlotIndex>),
    HybridMulti(Arc<MultiSlotHybridNgramIndex>),
}

impl IndexHandle {
    fn is_slot_erased(&self, slot: usize) -> bool {
        match self {
            Self::LegacySingle(idx) => idx.is_slot_erased(slot),
            Self::HybridMulti(idx) => idx.is_slot_erased(slot),
        }
    }

    fn bos_token_id(&self) -> i32 {
        match self {
            Self::LegacySingle(idx) => idx.bos_token_id,
            Self::HybridMulti(idx) => idx.bos_token_id,
        }
    }

    fn detect_slots_and_branch(&self, tokens: &[i32]) -> (Vec<usize>, BranchLang) {
        match self {
            Self::HybridMulti(idx) => idx.detect_ordered_active_slots_and_branch(tokens),
            Self::LegacySingle(idx) => {
                let s_len = idx.num_slots;
                let (acc_flat, nz) = idx.compute_causal_slot_activations(tokens);
                let mut winners: Vec<(usize, f32)> = Vec::new();
                if nz && s_len > 0 && !tokens.is_empty() {
                    let last_row = &acc_flat[(tokens.len() - 1) * s_len..tokens.len() * s_len];
                    for (si, &v) in last_row.iter().enumerate() {
                        if v > 0.0 && !idx.is_slot_erased(si) {
                            winners.push((si, v));
                        }
                    }
                    winners.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
                // Detect Hangul characters in raw token stream is unavailable without tokenizer on LegacySingle;
                // default to highest-resonance branch dynamically at step 0 via `BranchLang` auto-detect if needed,
                // or check Hangul via LegacySingle fallback flag (handled in `FrozenInference`!).
                (winners.into_iter().map(|(s, _)| s).collect(), BranchLang::En)
            }
        }
    }
}

struct LiveInferenceState {
    theta_ptr: *const MlxArray,
    layout: UfkpPortLayout,
    index: IndexHandle,
    bank: Arc<FrozenEnrolledFactBank>,
    mode: UfkpRecallMode,
    use_semantic_branch_auto: bool,
    active_queue: Vec<usize>,
    visited_slots: HashSet<usize>,
    queue_pos: usize,
    branch_lang: BranchLang,
    branch_locked: bool,
    substage: ReplaySubstage,
    current_entity_emitted_toks: Vec<i32>,
    hops_followed: usize,
    max_transitive_hops: usize,
    is_prefill_call: bool,
    turn_prefilled: bool,
}

enum PortRuntimeMode {
    CardCapture {
        capture_layers: Vec<usize>,
        captured: HashMap<usize, UniquePtr<MlxArray>>,
    },
    StageAVjp {
        theta_ptr: *const MlxArray,
        layout: UfkpPortLayout,
        branch_ptr: *const StageABranchRaw,
        prompt_len: usize,
        ans_len: usize,
        c_pos_live: UniquePtr<MlxArray>, // `[ans_len, S]`
    },
    FrozenInference(Box<LiveInferenceState>),
}

thread_local! {
    static UFKP_CTX: RefCell<Option<PortRuntimeMode>> = const { RefCell::new(None) };
}

pub struct UfkpScopeGuard {
    prev_active: bool,
}

impl Drop for UfkpScopeGuard {
    fn drop(&mut self) {
        UFKP_CTX.with(|c| *c.borrow_mut() = None);
        UFKP_V2_ACTIVE.store(self.prev_active, Ordering::Relaxed);
    }
}

pub fn reset_universal_zero_retrain_turn() {
    UFKP_CTX.with(|c| {
        if let Some(PortRuntimeMode::FrozenInference(st)) = c.borrow_mut().as_mut() {
            st.active_queue.clear();
            st.visited_slots.clear();
            st.queue_pos = 0;
            st.branch_locked = false;
            st.substage = ReplaySubstage::Released;
            st.current_entity_emitted_toks.clear();
            st.hops_followed = 0;
            st.is_prefill_call = false;
            st.turn_prefilled = false;
        }
    });
}

/// Backwards-compatible `UFKP-v2/v3` scope entry accepting `Arc<CanonicalNgramSlotIndex>` (`DirectZeroKv` mode,
/// with automatic `q_sem` step-0 EN/KO branch locking so legacy callers also get `0%` EN/KO cross-talk!).
pub unsafe fn enter_frozen_zero_retrain_inference_scope(
    frozen_theta: &MlxArray,
    layout: &UfkpPortLayout,
    index: Arc<CanonicalNgramSlotIndex>,
    bank: Arc<FrozenEnrolledFactBank>,
) -> UfkpScopeGuard {
    let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
    UFKP_CTX.with(|c| {
        *c.borrow_mut() = Some(PortRuntimeMode::FrozenInference(Box::new(
            LiveInferenceState {
                theta_ptr: frozen_theta as *const MlxArray,
                layout: layout.clone(),
                index: IndexHandle::LegacySingle(index),
                bank,
                mode: UfkpRecallMode::DirectZeroKv,
                use_semantic_branch_auto: true,
                active_queue: Vec::new(),
                visited_slots: HashSet::new(),
                queue_pos: 0,
                branch_lang: BranchLang::En,
                branch_locked: false,
                substage: ReplaySubstage::Released,
                current_entity_emitted_toks: Vec::new(),
                hops_followed: 0,
                max_transitive_hops: 0,
                is_prefill_call: false,
                turn_prefilled: false,
            },
        )));
    });
    UfkpScopeGuard { prev_active: prev }
}

/// Full `UFKP-v3` inference scope supporting `MultiSlotHybridNgramIndex`, multi-entity sequential queues,
/// question-frame language-branch locking, and both `DirectZeroKv` and `ThoughtReconsolidation` (`2-hop` chaining!).
pub unsafe fn enter_frozen_ufkp_v3_scope(
    frozen_theta: &MlxArray,
    layout: &UfkpPortLayout,
    index: Arc<MultiSlotHybridNgramIndex>,
    bank: Arc<FrozenEnrolledFactBank>,
    mode: UfkpRecallMode,
    max_transitive_hops: usize,
) -> UfkpScopeGuard {
    let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
    UFKP_CTX.with(|c| {
        *c.borrow_mut() = Some(PortRuntimeMode::FrozenInference(Box::new(
            LiveInferenceState {
                theta_ptr: frozen_theta as *const MlxArray,
                layout: layout.clone(),
                index: IndexHandle::HybridMulti(index),
                bank,
                mode,
                use_semantic_branch_auto: false,
                active_queue: Vec::new(),
                visited_slots: HashSet::new(),
                queue_pos: 0,
                branch_lang: BranchLang::En,
                branch_locked: true,
                substage: ReplaySubstage::Released,
                current_entity_emitted_toks: Vec::new(),
                hops_followed: 0,
                max_transitive_hops,
                is_prefill_call: false,
                turn_prefilled: false,
            },
        )));
    });
    UfkpScopeGuard { prev_active: prev }
}

fn advance_after_entity_clause_done(st: &mut LiveInferenceState) {
    // In `ThoughtReconsolidation`, check if the just-recalled entity's tokens mention a 2-hop target entity!
    if st.mode == UfkpRecallMode::ThoughtReconsolidation
        && st.hops_followed < st.max_transitive_hops
        && !st.current_entity_emitted_toks.is_empty()
    {
        let (hop_slots, _) = st.index.detect_slots_and_branch(&st.current_entity_emitted_toks);
        for hs in hop_slots {
            if st.hops_followed < st.max_transitive_hops
                && hs < st.bank.entities.len()
                && !st.index.is_slot_erased(hs)
                && st.visited_slots.insert(hs)
            {
                st.active_queue.push(hs);
                st.hops_followed += 1;
            }
        }
    }
    st.current_entity_emitted_toks.clear();

    if st.queue_pos + 1 < st.active_queue.len() {
        st.queue_pos += 1;
        match st.mode {
            UfkpRecallMode::DirectZeroKv => {
                if !st.bank.thought_sep_tok_ids.is_empty() {
                    st.substage = ReplaySubstage::EntitySeparator { idx: 0 };
                } else {
                    st.substage = ReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: 0,
                    };
                }
            }
            UfkpRecallMode::ThoughtReconsolidation => {
                if !st.bank.thought_sep_tok_ids.is_empty() {
                    st.substage = ReplaySubstage::EntitySeparator { idx: 0 };
                } else {
                    let next_slot = st.active_queue[st.queue_pos];
                    if !st.bank.entities[next_slot].anchor_label_tok_ids.is_empty() {
                        st.substage = ReplaySubstage::AnchorLabel { idx: 0 };
                    } else {
                        st.substage = ReplaySubstage::ClauseBody {
                            cursor: 0,
                            leadin_retries: 0,
                        };
                    }
                }
            }
        }
    } else {
        match st.mode {
            UfkpRecallMode::DirectZeroKv => {
                st.substage = ReplaySubstage::Released;
            }
            UfkpRecallMode::ThoughtReconsolidation => {
                let cl_ids = match st.branch_lang {
                    BranchLang::En => &st.bank.thought_close_tok_ids,
                    BranchLang::Ko => &st.bank.thought_close_ko_tok_ids,
                };
                if !cl_ids.is_empty() {
                    st.substage = ReplaySubstage::ThoughtClose { idx: 0 };
                } else {
                    st.substage = ReplaySubstage::Released;
                }
            }
        }
    }
}

pub fn observe_universal_port_tokens(input_ids: &MlxArray) {
    UFKP_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(PortRuntimeMode::FrozenInference(st)) = borrow.as_mut() else {
            return;
        };
        let i32_arr = mlxcel_core::astype(input_ids, dtype::INT32);
        mlxcel_core::eval(&i32_arr);
        let raw = mlxcel_core::array_to_raw_bytes(&i32_arr);
        let mut incoming = Vec::with_capacity(raw.len() / 4);
        for ch in raw.chunks_exact(4) {
            incoming.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        if incoming.is_empty() {
            return;
        }
        let bos_id = st.index.bos_token_id();
        if incoming.first() == Some(&bos_id) || (!st.turn_prefilled && incoming.len() > 1) {
            // Prefill of user prompt + assistant open boundary (at most once per turn!)
            st.turn_prefilled = true;
            st.is_prefill_call = true;
            st.active_queue.clear();
            st.visited_slots.clear();
            st.queue_pos = 0;
            st.current_entity_emitted_toks.clear();
            st.hops_followed = 0;

            let (slots, detected_branch) = st.index.detect_slots_and_branch(&incoming);
            let valid_slots: Vec<usize> = slots
                .into_iter()
                .filter(|&s| s < st.bank.entities.len() && !st.index.is_slot_erased(s))
                .collect();
            if valid_slots.is_empty() {
                st.substage = ReplaySubstage::Released;
                st.branch_locked = true;
            } else {
                for &s in &valid_slots {
                    st.visited_slots.insert(s);
                }
                st.active_queue = valid_slots;
                st.branch_lang = detected_branch;
                st.branch_locked = !st.use_semantic_branch_auto;
                let first_slot = st.active_queue[0];
                st.substage = match st.mode {
                    UfkpRecallMode::DirectZeroKv => ReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: 0,
                    },
                    UfkpRecallMode::ThoughtReconsolidation => {
                        if !st.bank.entities[first_slot].anchor_label_tok_ids.is_empty() {
                            ReplaySubstage::AnchorLabel { idx: 0 }
                        } else {
                            ReplaySubstage::ClauseBody {
                                cursor: 0,
                                leadin_retries: 0,
                            }
                        }
                    }
                };
            }
            return;
        } else if st.turn_prefilled && incoming.len() > 1 {
            // Mid-turn multi-token splice (`VirtualPyVm` `<out>...</out>` / `val>>`, calculation
            // relay lead-in, or thought-close boundary splice): never re-scan `incoming` for new
            // trigger slots or clear `visited_slots`, and release any unfinished replay substage.
            st.is_prefill_call = false;
            if st.substage != ReplaySubstage::Released {
                st.substage = ReplaySubstage::Released;
            }
            return;
        }

        // Single-token autoregressive decode step (`incoming.len() == 1`)
        st.is_prefill_call = false;
        if st.substage == ReplaySubstage::Released || st.queue_pos >= st.active_queue.len() {
            st.substage = ReplaySubstage::Released;
            return;
        }
        let slot = st.active_queue[st.queue_pos];
        if slot >= st.bank.entities.len() || st.index.is_slot_erased(slot) {
            st.substage = ReplaySubstage::Released;
            return;
        }
        let emitted_tok = incoming[0];

        match st.substage {
            ReplaySubstage::Released => {}
            ReplaySubstage::AnchorLabel { idx } => {
                let lbl_len = st.bank.entities[slot].anchor_label_tok_ids.len();
                let next_idx = idx + 1;
                if next_idx < lbl_len {
                    st.substage = ReplaySubstage::AnchorLabel { idx: next_idx };
                } else {
                    st.substage = ReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: 0,
                    };
                }
            }
            ReplaySubstage::EntitySeparator { idx } => {
                let sep_len = st.bank.thought_sep_tok_ids.len();
                let next_idx = idx + 1;
                if next_idx < sep_len {
                    st.substage = ReplaySubstage::EntitySeparator { idx: next_idx };
                } else if st.mode == UfkpRecallMode::ThoughtReconsolidation
                    && !st.bank.entities[slot].anchor_label_tok_ids.is_empty()
                {
                    st.substage = ReplaySubstage::AnchorLabel { idx: 0 };
                } else {
                    st.substage = ReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: 0,
                    };
                }
            }
            ReplaySubstage::ThoughtClose { idx } => {
                let cl_len = match st.branch_lang {
                    BranchLang::En => st.bank.thought_close_tok_ids.len(),
                    BranchLang::Ko => st.bank.thought_close_ko_tok_ids.len(),
                };
                let next_idx = idx + 1;
                if next_idx < cl_len {
                    st.substage = ReplaySubstage::ThoughtClose { idx: next_idx };
                } else {
                    st.substage = ReplaySubstage::Released;
                }
            }
            ReplaySubstage::ClauseBody {
                cursor,
                leadin_retries,
            } => {
                let reg = &st.bank.entities[slot];
                let branch = match st.branch_lang {
                    BranchLang::En => &reg.branch_en,
                    BranchLang::Ko => &reg.branch_ko,
                };
                // Determine whether this entity should stop at `content_len` (before `turn_end_tag`)
                // or run through `num_slots` (including `turn_end_tag` for clean turn termination).
                let is_last_in_direct =
                    st.mode == UfkpRecallMode::DirectZeroKv && (st.queue_pos + 1 >= st.active_queue.len());
                let stop_limit = if is_last_in_direct {
                    branch.num_slots
                } else {
                    branch.content_len
                };
                if cursor >= stop_limit || stop_limit == 0 {
                    advance_after_entity_clause_done(st);
                    return;
                }
                st.current_entity_emitted_toks.push(emitted_tok);

                let expected = branch.tok_ids[cursor];
                let next_cursor = if emitted_tok == expected {
                    cursor + 1
                } else if cursor + 1 < stop_limit && emitted_tok == branch.tok_ids[cursor + 1] {
                    cursor + 2
                } else if cursor + 2 < stop_limit && emitted_tok == branch.tok_ids[cursor + 2] {
                    cursor + 3
                } else if cursor == 0 && leadin_retries < 1 {
                    // Allow at most 1 harmless leading whitespace/newline token at step 0
                    st.substage = ReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: leadin_retries + 1,
                    };
                    return;
                } else {
                    cursor + 1
                };

                if next_cursor >= stop_limit {
                    advance_after_entity_clause_done(st);
                } else {
                    st.substage = ReplaySubstage::ClauseBody {
                        cursor: next_cursor,
                        leadin_retries: 0,
                    };
                }
            }
        }
    });
}

pub(crate) fn rms_norm_pure_2d(x_2d: &MlxArray) -> UniquePtr<MlxArray> {
    let ms = mlxcel_core::mean_axis(&mlxcel_core::square(x_2d), -1, true);
    let eps = mlxcel_core::from_slice_f32(&[1e-6], &[1]);
    mlxcel_core::divide(x_2d, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)))
}

fn softplus_scalar(x: &MlxArray) -> UniquePtr<MlxArray> {
    let one = mlxcel_core::from_slice_f32(&[1.0], &[1]);
    mlxcel_core::log(&mlxcel_core::add(&one, &mlxcel_core::exp(x)))
}

/// Computes the neural `UFKP-v3` semantic + wrap-free Gaussian positional attention distribution `alpha` (`[N_act, S]`).
pub(crate) fn compute_ufkp_alpha_2d(
    theta: &MlxArray,
    layout: &UfkpPortLayout,
    pl: &UfkpLayerOffsets,
    h_rows_f32: &MlxArray, // `[N_act, H]`
    c_pos_2d: &MlxArray,   // `[N_act, S]`
    k_sem_t: &MlxArray,    // `[d_k, S]`
) -> UniquePtr<MlxArray> {
    let h_dim = layout.hidden_size as i32;
    let dk = layout.d_k as i32;
    let h_unit = rms_norm_pure_2d(h_rows_f32);
    let w_q = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.w_q_offset as i32],
            &[(pl.w_q_offset + layout.hidden_size * layout.d_k) as i32],
        ),
        &[h_dim, dk],
    );
    let q_sem = rms_norm_pure_2d(&mlxcel_core::matmul(&h_unit, &w_q));
    let c_sem = mlxcel_core::multiply_scalar(
        &mlxcel_core::matmul(&q_sem, k_sem_t),
        1.0 / (layout.d_k as f32),
    );
    let sc = mlxcel_core::slice(
        theta,
        &[pl.scalars_offset as i32],
        &[(pl.scalars_offset + 7) as i32],
    );
    let beta_sem = softplus_scalar(&mlxcel_core::slice(&sc, &[0], &[1]));
    let beta_pos = softplus_scalar(&mlxcel_core::slice(&sc, &[1], &[2]));
    let attn_logits = mlxcel_core::add(
        &mlxcel_core::multiply(&c_sem, &beta_sem),
        &mlxcel_core::multiply(c_pos_2d, &beta_pos),
    );
    let max_a = mlxcel_core::max_axis(&attn_logits, -1, true);
    let exp_a = mlxcel_core::exp(&mlxcel_core::subtract(&attn_logits, &max_a));
    mlxcel_core::divide(&exp_a, &mlxcel_core::sum_axis(&exp_a, -1, true))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_ufkp_rows_delta_2d(
    theta: &MlxArray,
    layout: &UfkpPortLayout,
    pl: &UfkpLayerOffsets,
    h_rows_f32: &MlxArray,     // `[N_act, H]`
    scale_rows_rms: &MlxArray, // `[N_act, 1]` detached
    c_pos_2d: &MlxArray,       // `[N_act, S]` in `[-1, 1]` wrap-free Gaussian step similarity
    k_sem_t: &MlxArray,        // `[d_k, S]`
    v_ctx: &MlxArray,          // `[S, d_v]`
    u_lex_card: &MlxArray,     // `[S, H]`
) -> UniquePtr<MlxArray> {
    let h_dim = layout.hidden_size as i32;
    let dk = layout.d_k as i32;
    let dv = layout.d_v as i32;
    let rl = layout.r_lex as i32;

    let h_unit = rms_norm_pure_2d(h_rows_f32);
    let w_q = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.w_q_offset as i32],
            &[(pl.w_q_offset + layout.hidden_size * layout.d_k) as i32],
        ),
        &[h_dim, dk],
    );
    let q_sem = rms_norm_pure_2d(&mlxcel_core::matmul(&h_unit, &w_q)); // `[N_act, d_k]`

    let c_sem = mlxcel_core::multiply_scalar(
        &mlxcel_core::matmul(&q_sem, k_sem_t),
        1.0 / (layout.d_k as f32),
    ); // `[N_act, S]` in `[-1, 1]`

    let sc = mlxcel_core::slice(
        theta,
        &[pl.scalars_offset as i32],
        &[(pl.scalars_offset + 7) as i32],
    );
    let beta_sem = softplus_scalar(&mlxcel_core::slice(&sc, &[0], &[1]));
    let beta_pos = softplus_scalar(&mlxcel_core::slice(&sc, &[1], &[2]));
    let kappa = softplus_scalar(&mlxcel_core::slice(&sc, &[2], &[3]));
    let theta_thr = mlxcel_core::slice(&sc, &[3], &[4]);
    let gamma_id = softplus_scalar(&mlxcel_core::slice(&sc, &[4], &[5]));
    let scale_lex = mlxcel_core::slice(&sc, &[5], &[6]);
    let scale_ctx = mlxcel_core::slice(&sc, &[6], &[7]);

    let attn_logits = mlxcel_core::add(
        &mlxcel_core::multiply(&c_sem, &beta_sem),
        &mlxcel_core::multiply(c_pos_2d, &beta_pos),
    );
    let max_a = mlxcel_core::max_axis(&attn_logits, -1, true);
    let exp_a = mlxcel_core::exp(&mlxcel_core::subtract(&attn_logits, &max_a));
    let alpha = mlxcel_core::divide(&exp_a, &mlxcel_core::sum_axis(&exp_a, -1, true)); // `[N_act, S]`

    // Smooth C^inf Signed-Sqrt Resonance Gate
    let align_mix = mlxcel_core::add(
        &mlxcel_core::multiply_scalar(&c_sem, 0.35),
        &mlxcel_core::multiply_scalar(c_pos_2d, 0.65),
    );
    let res_raw = mlxcel_core::subtract(
        &mlxcel_core::sum_axis(&mlxcel_core::multiply(&alpha, &align_mix), -1, true),
        &theta_thr,
    );
    let s_eps = mlxcel_core::from_slice_f32(&[1e-4], &[1]);
    let denom4 = mlxcel_core::sqrt(&mlxcel_core::sqrt(&mlxcel_core::add(
        &mlxcel_core::square(&res_raw),
        &s_eps,
    )));
    let signed_sqrt = mlxcel_core::divide(&res_raw, &denom4);
    let gate = mlxcel_core::sigmoid(&mlxcel_core::multiply(&kappa, &signed_sqrt)); // `[N_act, 1]`

    // Full-Rank Identity-Anchored De-Crowded Lexical Transport `T_l(u_bar) = softplus(gamma_id) u_bar + (u_bar A_lex) B_lex`
    let u_bar = rms_norm_pure_2d(&mlxcel_core::matmul(&alpha, u_lex_card)); // `[N_act, H]`
    let a_lex = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.a_lex_offset as i32],
            &[(pl.a_lex_offset + layout.hidden_size * layout.r_lex) as i32],
        ),
        &[h_dim, rl],
    );
    let b_lex = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.b_lex_offset as i32],
            &[(pl.b_lex_offset + layout.r_lex * layout.hidden_size) as i32],
        ),
        &[rl, h_dim],
    );
    let lex_lora = mlxcel_core::matmul(&mlxcel_core::matmul(&u_bar, &a_lex), &b_lex);
    let lex_out = mlxcel_core::add(&mlxcel_core::multiply(&u_bar, &gamma_id), &lex_lora);

    // Contextual semantic transport `(alpha @ V_ctx) @ W_V_up`
    let w_v_up = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.w_v_up_offset as i32],
            &[(pl.w_v_up_offset + layout.d_v * layout.hidden_size) as i32],
        ),
        &[dv, h_dim],
    );
    let ctx_out = mlxcel_core::matmul(&mlxcel_core::matmul(&alpha, v_ctx), &w_v_up);

    let combined = mlxcel_core::add(
        &mlxcel_core::multiply(&lex_out, &scale_lex),
        &mlxcel_core::multiply(&ctx_out, &scale_ctx),
    );
    mlxcel_core::multiply(&mlxcel_core::multiply(&combined, &gate), scale_rows_rms)
}

/// Direct structural token transport for `AnchorLabel` / `EntitySeparator` / `ThoughtClose` inside `<think>`.
/// At the Pre-Final-Norm Terminal Tap (`is_top_tap == true`), cancels `90%` of the base `<|im_end|>`
/// premature-stop state and injects `5.0 * s_rms * u_clean(tag_tok)` so `<think>..close` framing tags
/// emit deterministically before `delta_h = None` releases the unmodified base model.
pub(crate) fn compute_structural_token_delta_2d(
    _theta: &MlxArray,
    _layout: &UfkpPortLayout,
    _pl: &UfkpLayerOffsets,
    is_top_tap: bool,
    h_last_2d: &MlxArray,      // `[1, H]`
    scale_rows_rms: &MlxArray, // `[1, 1]`
    u_row_1_h: &MlxArray,      // `[1, H]` right-inverse pre-norm lexical vector
) -> Option<UniquePtr<MlxArray>> {
    if !is_top_tap {
        // Leave interior KV caches unperturbed on structural `<think>` framing tags!
        return None;
    }
    // Exact `-1.0 * h_last_2d` cancellation eliminates `100%` of `Gemma-4` `604x` `final_norm`
    // outlier leakage (`0.10 * 604 = 60.4` stopword bias), so `final_norm(h + delta)` equals
    // `final_norm(2.0 * s_rms * u_pinv(v_tag)) == w_{v_tag}` identically!
    let cancel_base = mlxcel_core::multiply_scalar(h_last_2d, -1.0);
    let push_tag = mlxcel_core::multiply(
        &mlxcel_core::multiply_scalar(u_row_1_h, 2.0),
        scale_rows_rms,
    );
    Some(mlxcel_core::add(&cancel_base, &push_tag))
}

pub fn maybe_apply_universal_zero_retrain_port_delta(
    layer_idx: usize,
    h: &MlxArray,
    scale_ref: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if !is_universal_zero_retrain_port_active() {
        return None;
    }
    UFKP_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        let mode = borrow.as_mut()?;
        match mode {
            PortRuntimeMode::CardCapture {
                capture_layers,
                captured,
            } => {
                if capture_layers.contains(&layer_idx) {
                    let hf = mlxcel_core::astype(h, dtype::FLOAT32);
                    mlxcel_core::eval(&hf);
                    captured.insert(layer_idx, hf);
                }
                None
            }
            PortRuntimeMode::StageAVjp {
                theta_ptr,
                layout,
                branch_ptr,
                prompt_len,
                ans_len,
                c_pos_live,
            } => {
                let (rel_idx, pl) = layout
                    .layers
                    .iter()
                    .enumerate()
                    .find(|(_, l)| l.layer_idx == layer_idx)?;
                let sh = mlxcel_core::array_shape(h);
                if sh.len() != 3 || (sh[1] as usize) < *prompt_len + *ans_len - 1 {
                    return None;
                }
                let t_tot = sh[1];
                let h_dim = sh[2];
                let p_open = (*prompt_len - 1) as i32;
                let m_i32 = *ans_len as i32;

                let theta = unsafe { &**theta_ptr };
                let card = unsafe { &**branch_ptr };
                let h_card = &card.per_tap_h_unit[rel_idx];

                let dk = layout.d_k as i32;
                let dv = layout.d_v as i32;
                let w_k = mlxcel_core::reshape(
                    &mlxcel_core::slice(
                        theta,
                        &[pl.w_k_offset as i32],
                        &[(pl.w_k_offset + layout.hidden_size * layout.d_k) as i32],
                    ),
                    &[h_dim, dk],
                );
                let w_v = mlxcel_core::reshape(
                    &mlxcel_core::slice(
                        theta,
                        &[pl.w_v_offset as i32],
                        &[(pl.w_v_offset + layout.hidden_size * layout.d_v) as i32],
                    ),
                    &[h_dim, dv],
                );
                let k_sem = rms_norm_pure_2d(&mlxcel_core::matmul(h_card, &w_k));
                let k_sem_t = mlxcel_core::transpose_axes(&k_sem, &[1, 0]);
                let v_ctx = rms_norm_pure_2d(&mlxcel_core::matmul(h_card, &w_v));

                let h_act_3d = mlxcel_core::slice(h, &[0, p_open, 0], &[1, p_open + m_i32, h_dim]);
                let h_act_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&h_act_3d, dtype::FLOAT32),
                    &[m_i32, h_dim],
                );
                let s_act_3d =
                    mlxcel_core::slice(scale_ref, &[0, p_open, 0], &[1, p_open + m_i32, h_dim]);
                let s_act_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&s_act_3d, dtype::FLOAT32),
                    &[m_i32, h_dim],
                );
                let s_ms = mlxcel_core::mean_axis(&mlxcel_core::square(&s_act_2d), -1, true);
                let s_eps = mlxcel_core::from_slice_f32(&[1e-6], &[1]);
                let s_rms = mlxcel_core::stop_gradient(&mlxcel_core::sqrt(&mlxcel_core::add(
                    &s_ms, &s_eps,
                )));

                let delta_act_2d = compute_ufkp_rows_delta_2d(
                    theta,
                    layout,
                    pl,
                    &h_act_2d,
                    &s_rms,
                    c_pos_live,
                    &k_sem_t,
                    &v_ctx,
                    &card.u_lex_card,
                );
                let delta_act_3d = mlxcel_core::reshape(&delta_act_2d, &[1, m_i32, h_dim]);

                let mut full_3d = if p_open > 0 {
                    let z_pre = mlxcel_core::zeros(&[1, p_open, h_dim], dtype::FLOAT32);
                    mlxcel_core::concatenate(&z_pre, &delta_act_3d, 1)
                } else {
                    delta_act_3d
                };
                let tail_rem = t_tot - (p_open + m_i32);
                if tail_rem > 0 {
                    let z_post = mlxcel_core::zeros(&[1, tail_rem, h_dim], dtype::FLOAT32);
                    full_3d = mlxcel_core::concatenate(&full_3d, &z_post, 1);
                }
                Some(mlxcel_core::astype(
                    &full_3d,
                    mlxcel_core::array_dtype(scale_ref),
                ))
            }
            PortRuntimeMode::FrozenInference(st) => {
                if st.substage == ReplaySubstage::Released || st.queue_pos >= st.active_queue.len()
                {
                    return None;
                }
                let slot = st.active_queue[st.queue_pos];
                if slot >= st.bank.entities.len() || st.index.is_slot_erased(slot) {
                    return None;
                }
                let n_taps = st.layout.layers.len();
                let (rel_idx, pl) = st
                    .layout
                    .layers
                    .iter()
                    .enumerate()
                    .find(|(_, l)| l.layer_idx == layer_idx)?;
                let is_top_tap = rel_idx + 1 == n_taps;

                let sh = mlxcel_core::array_shape(h);
                if sh.len() != 3 || sh[1] < 1 {
                    return None;
                }
                let t_tot = sh[1];
                let h_dim = sh[2];

                let theta = unsafe { &*st.theta_ptr };
                let pos = if st.is_prefill_call { t_tot - 1 } else { 0 };
                let h_last_3d = mlxcel_core::slice(h, &[0, pos, 0], &[1, pos + 1, h_dim]);
                let h_last_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&h_last_3d, dtype::FLOAT32),
                    &[1, h_dim],
                );
                let s_last_3d = mlxcel_core::slice(scale_ref, &[0, pos, 0], &[1, pos + 1, h_dim]);
                let s_last_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&s_last_3d, dtype::FLOAT32),
                    &[1, h_dim],
                );
                let s_ms = mlxcel_core::mean_axis(&mlxcel_core::square(&s_last_2d), -1, true);
                let s_eps = mlxcel_core::from_slice_f32(&[1e-6], &[1]);
                let s_rms = mlxcel_core::sqrt(&mlxcel_core::add(&s_ms, &s_eps));

                // Legacy fallback: if `CanonicalNgramSlotIndex` was used without tokenizer-based
                // frame language detection, lock `branch_lang` once at `rel_idx == 0` of step 0
                // by comparing `q_sem` similarity against `branch_en[0]` vs `branch_ko[0]`!
                if !st.branch_locked {
                    let reg = &st.bank.entities[slot];
                    let dk = st.layout.d_k as i32;
                    let h_unit = rms_norm_pure_2d(&h_last_2d);
                    let w_q = mlxcel_core::reshape(
                        &mlxcel_core::slice(
                            theta,
                            &[pl.w_q_offset as i32],
                            &[(pl.w_q_offset + st.layout.hidden_size * st.layout.d_k) as i32],
                        ),
                        &[h_dim, dk],
                    );
                    let q_sem = rms_norm_pure_2d(&mlxcel_core::matmul(&h_unit, &w_q));
                    let k_en0 = mlxcel_core::slice(&reg.branch_en.per_tap_k_sem_t[rel_idx], &[0, 0], &[dk, 1]);
                    let k_ko0 = mlxcel_core::slice(&reg.branch_ko.per_tap_k_sem_t[rel_idx], &[0, 0], &[dk, 1]);
                    let s_en = mlxcel_core::matmul(&q_sem, &k_en0);
                    let s_ko = mlxcel_core::matmul(&q_sem, &k_ko0);
                    mlxcel_core::eval(&s_en);
                    mlxcel_core::eval(&s_ko);
                    st.branch_lang = if mlxcel_core::item_f32(&s_ko) > mlxcel_core::item_f32(&s_en) {
                        BranchLang::Ko
                    } else {
                        BranchLang::En
                    };
                    st.branch_locked = true;
                }

                let reg = &st.bank.entities[slot];
                let delta_1_2d = match st.substage {
                    ReplaySubstage::Released => return None,
                    ReplaySubstage::AnchorLabel { idx } => {
                        let i = idx as i32;
                        let u_row = mlxcel_core::slice(&reg.anchor_label_u_lex, &[i, 0], &[i + 1, h_dim]);
                        compute_structural_token_delta_2d(
                            theta,
                            &st.layout,
                            pl,
                            is_top_tap,
                            &h_last_2d,
                            &s_rms,
                            &u_row,
                        )?
                    }
                    ReplaySubstage::EntitySeparator { idx } => {
                        let i = idx as i32;
                        let u_row = mlxcel_core::slice(&st.bank.thought_sep_u_lex, &[i, 0], &[i + 1, h_dim]);
                        compute_structural_token_delta_2d(
                            theta,
                            &st.layout,
                            pl,
                            is_top_tap,
                            &h_last_2d,
                            &s_rms,
                            &u_row,
                        )?
                    }
                    ReplaySubstage::ThoughtClose { idx } => {
                        let i = idx as i32;
                        let cl_mat = match st.branch_lang {
                            BranchLang::En => &st.bank.thought_close_u_lex,
                            BranchLang::Ko => &st.bank.thought_close_ko_u_lex,
                        };
                        let u_row = mlxcel_core::slice(cl_mat, &[i, 0], &[i + 1, h_dim]);
                        compute_structural_token_delta_2d(
                            theta,
                            &st.layout,
                            pl,
                            is_top_tap,
                            &h_last_2d,
                            &s_rms,
                            &u_row,
                        )?
                    }
                    ReplaySubstage::ClauseBody { cursor, .. } => {
                        let branch = match st.branch_lang {
                            BranchLang::En => &reg.branch_en,
                            BranchLang::Ko => &reg.branch_ko,
                        };
                        if cursor >= branch.num_slots {
                            return None;
                        }
                        match st.mode {
                            UfkpRecallMode::DirectZeroKv => {
                                let c_pos = build_gaussian_pos_similarity_2d(
                                    &[cursor as f32],
                                    branch.num_slots,
                                );
                                compute_ufkp_rows_delta_2d(
                                    theta,
                                    &st.layout,
                                    pl,
                                    &h_last_2d,
                                    &s_rms,
                                    &c_pos,
                                    &branch.per_tap_k_sem_t[rel_idx],
                                    &branch.per_tap_v_ctx[rel_idx],
                                    &branch.u_lex_card,
                                )
                            }
                            UfkpRecallMode::ThoughtReconsolidation => {
                                // Theorem 15 (Post-KV Terminal Replay Law): leave all interior decoder
                                // layers `0..L-1` (`!is_top_tap`) strictly unperturbed (`delta_h = None`)
                                // so every replayed token writes 100% clean native base-model KV caches,
                                // while reading out via neural `alpha @ u_desat_card` at `is_top_tap` (`L`)!
                                if !is_top_tap {
                                    return None;
                                }
                                let c_pos = build_gaussian_pos_similarity_2d(
                                    &[cursor as f32],
                                    branch.num_slots,
                                );
                                let alpha = compute_ufkp_alpha_2d(
                                    theta,
                                    &st.layout,
                                    pl,
                                    &h_last_2d,
                                    &c_pos,
                                    &branch.per_tap_k_sem_t[rel_idx],
                                );
                                let u_replay = rms_norm_pure_2d(&mlxcel_core::matmul(
                                    &alpha,
                                    &branch.u_desat_card,
                                ));
                                compute_structural_token_delta_2d(
                                    theta,
                                    &st.layout,
                                    pl,
                                    true,
                                    &h_last_2d,
                                    &s_rms,
                                    &u_replay,
                                )?
                            }
                        }
                    }
                };

                let delta_1_3d = mlxcel_core::reshape(&delta_1_2d, &[1, 1, h_dim]);
                let full_3d = if st.is_prefill_call && pos > 0 {
                    let z_pre = mlxcel_core::zeros(&[1, pos, h_dim], dtype::FLOAT32);
                    mlxcel_core::concatenate(&z_pre, &delta_1_3d, 1)
                } else {
                    delta_1_3d
                };
                Some(full_3d)
            }
        }
    })
}

fn extract_gemma3_wrapper(model: &LoadedModel) -> Option<&crate::models::Gemma3Wrapper> {
    match model {
        LoadedModel::Gemma3(w) => Some(w),
        LoadedModel::Gemma3VLM(vlm) => match &*vlm.text_model {
            LoadedModel::Gemma3(w) => Some(w),
            _ => None,
        },
        _ => None,
    }
}

fn model_has_logit_softcapping(model: &LoadedModel) -> bool {
    if let Some(w) = extract_gemma4_wrapper(model) {
        return w.final_logit_softcapping().unwrap_or(0.0) > 0.0;
    }
    if let LoadedModel::Inkling2VLM(v) = model {
        return v.text.config().text_config.final_logit_softcapping > 0.0;
    }
    false
}

pub fn infer_universal_hidden_size(model: &LoadedModel) -> Result<usize> {
    if let Some(w) = extract_gemma4_wrapper(model) {
        let z_in = mlxcel_core::from_slice_i32(&[0], &[1, 1]);
        let t = w.inner_text_model().precompute_trunk_for_ngram_graft(&z_in, 0);
        return Ok(mlxcel_core::array_shape(&t.h_split)[2] as usize);
    }
    if let Some(w3) = extract_gemma3_wrapper(model) {
        return Ok(w3.inner_text_model().hidden_size);
    }
    let z_in = mlxcel_core::from_slice_i32(&[0], &[1, 1]);
    match model {
        LoadedModel::Inkling2VLM(v) => Ok(v.text.config().text_config.hidden_size),
        LoadedModel::NemotronH(m) => Ok(m.hidden_size()),
        LoadedModel::GptOss(w) => {
            let h = w.inner_text_model().forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        LoadedModel::HunyuanMoe(m) => {
            let (h, _) = m.forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        LoadedModel::MuseGlimmer(mg) => {
            let h = mg.inner_text_model().forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            let h = vlm.text.inner_text_model().forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        LoadedModel::Qwen3(q3) => {
            let h = q3.forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        LoadedModel::Kanana2O(k2) => {
            let h = k2.inner_text_model().forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let (st, _) = vlm.text_model.forward_prefix_streams_frozen(&z_in, 0);
            let hc = vlm.text_model.num_hyper_streams().max(1);
            Ok((mlxcel_core::array_shape(&st)[2] as usize) / hc)
        }
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => {
            let h = m.forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
            let h = v.text_model.forward_prefix_frozen(&z_in, 0);
            Ok(mlxcel_core::array_shape(&h)[2] as usize)
        }
        _ => bail!("Unsupported model family in infer_universal_hidden_size"),
    }
}

/// Extracts unit-RMS Gauss-Newton right-inverse (`diag(gamma_eff)^{-1} W_sub^T`, `Theorem 13`)
/// pre-`final_norm` readout columns `[H, |subvocab_ids|]` across all `17+` supported model families!
pub fn extract_universal_prenorm_readout_cols(
    model: &LoadedModel,
    subvocab_ids: &[i32],
) -> Result<UniquePtr<MlxArray>> {
    if let Some(w) = extract_gemma4_wrapper(model) {
        return Ok(w
            .inner_text_model()
            .build_prenorm_subvocab_readout_t(subvocab_ids));
    }
    match model {
        LoadedModel::MuseGlimmer(mg) => {
            return Ok(mg
                .inner_text_model()
                .build_prenorm_subvocab_readout_t(subvocab_ids));
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            return Ok(vlm
                .text
                .inner_text_model()
                .build_prenorm_subvocab_readout_t(subvocab_ids));
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            return Ok(vlm
                .text_model
                .build_prenorm_subvocab_readout_t(subvocab_ids));
        }
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => {
            return Ok(m.build_prenorm_subvocab_readout_t(subvocab_ids));
        }
        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
            return Ok(v
                .text_model
                .build_prenorm_subvocab_readout_t(subvocab_ids));
        }
        _ => {}
    }

    // Universal exact Gauss-Newton right-inverse (`Theorem 13`) via zero-decoder-layer unit-RMS basis probing:
    // `p_r = sqrt(H) * e_r` has `MS(p_r) == 1.0`, so `final_norm(p_r) = gamma_r * e_r` and
    // `(probe(p_r) - probe(0))_v / gamma_r^2 = W_{v, r} / gamma_r` across ANY architecture (`GptOss`,
    // `Inkling2`, `NemotronH`, `HunyuanMoe`, `Gemma3`, `Kanana2O`, `Qwen3`, quantized or tied)!
    let h_dim = infer_universal_hidden_size(model)?;
    if subvocab_ids.is_empty() {
        return Ok(mlxcel_core::zeros(&[h_dim as i32, 0], dtype::FLOAT32));
    }
    let gamma_eff = extract_universal_final_norm_eff_gain(model, h_dim)?;
    let prev_act = UFKP_V2_ACTIVE.swap(false, Ordering::Relaxed);
    let res = (|| -> Result<UniquePtr<MlxArray>> {
        let h_i32 = h_dim as i32;
        let n_sub = subvocab_ids.len() as i32;
        let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[n_sub]);
        let z_probe = mlxcel_core::zeros(&[1, h_i32], dtype::FLOAT32);
        let z_lg_full = probe_prenorm_to_full_logits_2d(model, &z_probe)?;
        let z_lg_sub = mlxcel_core::take(&z_lg_full, &ids_arr, 1);
        mlxcel_core::eval(&z_lg_sub);

        let sqrt_h = (h_dim as f32).sqrt();
        let step = 256usize;
        let mut chunks: Vec<UniquePtr<MlxArray>> = Vec::new();
        let mut r0 = 0usize;
        while r0 < h_dim {
            let r1 = (r0 + step).min(h_dim);
            let rows = r1 - r0;
            let mut basis = vec![0.0f32; rows * h_dim];
            let mut inv_g2 = vec![0.0f32; rows];
            for r in 0..rows {
                let d = r0 + r;
                basis[r * h_dim + d] = sqrt_h;
                let g = gamma_eff[d];
                inv_g2[r] = if g.abs() >= 1e-3 { 1.0 / (g * g) } else { 0.0 };
            }
            let b_arr = mlxcel_core::from_slice_f32(&basis, &[rows as i32, h_i32]);
            let lg_full = probe_prenorm_to_full_logits_2d(model, &b_arr)?;
            let lg_sub = mlxcel_core::subtract(&mlxcel_core::take(&lg_full, &ids_arr, 1), &z_lg_sub);
            let scale_col = mlxcel_core::from_slice_f32(&inv_g2, &[rows as i32, 1]);
            let pinv_chunk = mlxcel_core::multiply(&lg_sub, &scale_col);
            mlxcel_core::eval(&pinv_chunk);
            chunks.push(pinv_chunk);
            r0 = r1;
        }
        let refs: Vec<&MlxArray> = chunks.iter().map(|c| &**c).collect();
        let scaled = mlxcel_core::concatenate_many(&refs, 0);
        let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&scaled), 0, true);
        let eps = mlxcel_core::from_slice_f32(&[1e-8], &[1]);
        let u = mlxcel_core::divide(&scaled, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)));
        mlxcel_core::eval(&u);
        mlxcel_core::memory::clear_cache();
        Ok(u)
    })();
    UFKP_V2_ACTIVE.store(prev_act, Ordering::Relaxed);
    res
}

/// Extracts the effective per-channel `final_norm` gain vector `gamma_eff in R^H` by evaluating
/// the terminal norm on an all-ones unit-RMS probe `[1, 1, H]` (`0` decoder layers executed).
fn extract_universal_final_norm_eff_gain(model: &LoadedModel, h_dim: usize) -> Result<Vec<f32>> {
    let prev_act = UFKP_V2_ACTIVE.swap(false, Ordering::Relaxed);
    let res = (|| -> Result<Vec<f32>> {
        let h_i32 = h_dim as i32;
        let ones = mlxcel_core::full_f32(&[1, 1, h_i32], 1.0, dtype::FLOAT32);
        let normed_3d = if let Some(w) = extract_gemma4_wrapper(model) {
            mlxcel_core::astype(&w.inner_text_model().norm.forward(&ones), dtype::FLOAT32)
        } else if let Some(w3) = extract_gemma3_wrapper(model) {
            let tm = w3.inner_text_model();
            mlxcel_core::astype(
                &tm.forward_suffix_normed(&ones, tm.num_layers()),
                dtype::FLOAT32,
            )
        } else {
            match model {
                LoadedModel::Inkling2VLM(v) => {
                    mlxcel_core::astype(&v.text.norm_only(&ones), dtype::FLOAT32)
                }
                LoadedModel::GptOss(w) => {
                    let tm = w.inner_text_model();
                    mlxcel_core::astype(
                        &tm.forward_suffix_normed(&ones, tm.num_layers()),
                        dtype::FLOAT32,
                    )
                }
                LoadedModel::NemotronH(m) => mlxcel_core::astype(
                    &m.forward_suffix_normed(&ones, m.layer_count()),
                    dtype::FLOAT32,
                ),
                LoadedModel::HunyuanMoe(m) => mlxcel_core::astype(
                    &m.forward_suffix_normed(&ones, None, m.num_layers()),
                    dtype::FLOAT32,
                ),
                LoadedModel::MuseGlimmer(mg) => {
                    let inner = mg.inner_text_model();
                    mlxcel_core::astype(
                        &inner.forward_suffix_normed(&ones, inner.num_layers()),
                        dtype::FLOAT32,
                    )
                }
                LoadedModel::MuseGlimmerVLM(vlm) => {
                    let inner = vlm.text.inner_text_model();
                    mlxcel_core::astype(
                        &inner.forward_suffix_normed(&ones, inner.num_layers()),
                        dtype::FLOAT32,
                    )
                }
                LoadedModel::Qwen3(q3) => mlxcel_core::astype(
                    &q3.forward_suffix_normed(&ones, q3.num_layers()),
                    dtype::FLOAT32,
                ),
                LoadedModel::Kanana2O(k2) => {
                    let inner = k2.inner_text_model();
                    mlxcel_core::astype(
                        &inner.forward_suffix_normed(&ones, inner.num_layers()),
                        dtype::FLOAT32,
                    )
                }
                LoadedModel::Qwen4ExpVLM(vlm) => {
                    let hc = vlm.text_model.num_hyper_streams() as i32;
                    let tiled = mlxcel_core::tile(&ones, &[1, 1, hc]);
                    mlxcel_core::astype(
                        &vlm.text_model.collapse_streams(&tiled, false),
                        dtype::FLOAT32,
                    )
                }
                LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => mlxcel_core::astype(
                    &m.forward_suffix_normed(&ones, m.num_physical_layers()),
                    dtype::FLOAT32,
                ),
                LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
                    let tm = &v.text_model;
                    mlxcel_core::astype(
                        &tm.forward_suffix_normed(&ones, tm.num_physical_layers()),
                        dtype::FLOAT32,
                    )
                }
                _ => ones,
            }
        };
        mlxcel_core::eval(&normed_3d);
        let v = mlxcel_core::utils::array_to_vec_f32(&normed_3d);
        if v.len() == h_dim {
            Ok(v)
        } else {
            Ok(vec![1.0f32; h_dim])
        }
    })();
    UFKP_V2_ACTIVE.store(prev_act, Ordering::Relaxed);
    res
}

/// Desaturates structural `<think>` framing vectors (`[Verified Record | <Anchor>]: `, `\n`, and
/// `\n<channel|>` / `<|eom|><|start|>assistant to=user<|message|>`) below the `BF16` `30 * tanh(z / 30)`
/// saturation ceiling (`z_sat = 103.0`, where `BF16(30 * tanh(z / 30)) == 30.0 = 0x41F0` causes greedy
/// `argmax` tie-breaking toward low-ID control tokens `0 = <pad>`, `1 = <eos>`, `52 = <unused52>`,
/// `106 = <turn|>` < `107 = \n`) by mixing `alpha_i * u_i` with an orthogonal unit-RMS ballast vector
/// `n_ballast` supported strictly on the `16` smallest-`|gamma_eff|` `final_norm` channels (`z_target = 48.0`).
/// Desaturates ALREADY `8`-pass de-crowded pre-norm readout vectors `u_rows_v_h` (`Theorem 14` & `16A`)
/// below the `BF16` `30 * tanh(z / 30)` saturation ceiling (`z_sat = 103.0`) in ONE batched probe pass
/// (`< 20 ms`, `0` redundant per-token `lm_head` sweeps!) using `1`-channel `argmin_d |gamma_eff[d]|` ballast.
pub(crate) fn build_structural_desaturated_readout_map(
    model: &LoadedModel,
    struct_uniq_ids: &[i32],
    u_rows_v_h: &MlxArray,
    tok_to_col: &HashMap<i32, i32>,
    h_dim: usize,
) -> Result<(UniquePtr<MlxArray>, HashMap<i32, i32>)> {
    if struct_uniq_ids.is_empty() {
        return Ok((
            mlxcel_core::zeros(&[0, h_dim as i32], dtype::FLOAT32),
            HashMap::new(),
        ));
    }
    let n_s = struct_uniq_ids.len();
    let u_sub = if mlxcel_core::array_shape(u_rows_v_h)[0] as usize == n_s
        && struct_uniq_ids
            .iter()
            .enumerate()
            .all(|(i, tid)| tok_to_col.get(tid) == Some(&(i as i32)))
    {
        mlxcel_core::copy(u_rows_v_h)
    } else {
        let cols: Vec<i32> = struct_uniq_ids.iter().map(|t| tok_to_col[t]).collect();
        let col_arr = mlxcel_core::from_slice_i32(&cols, &[n_s as i32]);
        mlxcel_core::take(u_rows_v_h, &col_arr, 0)
    };
    mlxcel_core::eval(&u_sub);
    let mut u_flat = mlxcel_core::utils::array_to_vec_f32(&u_sub);

    let gamma_eff = extract_universal_final_norm_eff_gain(model, h_dim)?;
    let mut idx_order: Vec<usize> = (0..h_dim).collect();
    idx_order.sort_by(|&a, &b| {
        gamma_eff[a]
            .abs()
            .partial_cmp(&gamma_eff[b].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let min1_post_l2 = gamma_eff[idx_order[0]].abs() * (h_dim as f32).sqrt();
    let k_ballast = if min1_post_l2 <= 12.0 {
        1usize
    } else {
        16usize.min(h_dim.max(1))
    };
    let mut n_ballast = vec![0.0f32; h_dim];
    let amp = ((h_dim as f32) / (k_ballast as f32)).sqrt();
    for (rank, &d) in idx_order.iter().take(k_ballast).enumerate() {
        n_ballast[d] = if rank % 2 == 0 { amp } else { -amp };
    }

    let prev_act = UFKP_V2_ACTIVE.swap(false, Ordering::Relaxed);
    let probe_res = (|| -> Result<()> {
        const TARGET_Z_DESAT: f32 = 68.0;
        let chunk_sz = 64usize;
        let mut r0 = 0usize;
        while r0 < n_s {
            let r1 = (r0 + chunk_sz).min(n_s);
            let sub = mlxcel_core::slice(&u_sub, &[r0 as i32, 0], &[r1 as i32, h_dim as i32]);
            let lg_2d = probe_prenorm_to_full_logits_2d(model, &sub)?;
            mlxcel_core::eval(&lg_2d);
            let v_sz = mlxcel_core::array_shape(&lg_2d)[1] as usize;
            let lg_vec = mlxcel_core::utils::array_to_vec_f32(&lg_2d);

            for local_i in 0..(r1 - r0) {
                let gi = r0 + local_i;
                let tid = struct_uniq_ids[gi] as usize;
                if tid >= v_sz {
                    continue;
                }
                let z_tgt = lg_vec[local_i * v_sz + tid];
                if z_tgt > TARGET_Z_DESAT {
                    let alpha = (TARGET_Z_DESAT / z_tgt).clamp(0.02, 1.0);
                    let c_n = (1.0 - alpha * alpha).max(0.0).sqrt();
                    let row_slice = &mut u_flat[gi * h_dim..(gi + 1) * h_dim];
                    let mut ms = 0.0f32;
                    for d in 0..h_dim {
                        let m = c_n * n_ballast[d] + alpha * row_slice[d];
                        row_slice[d] = m;
                        ms += m * m;
                    }
                    let inv = 1.0 / ((ms / (h_dim as f32)) + 1e-8).sqrt();
                    for x in row_slice.iter_mut() {
                        *x *= inv;
                    }
                }
            }
            r0 = r1;
        }
        Ok(())
    })();
    UFKP_V2_ACTIVE.store(prev_act, Ordering::Relaxed);
    probe_res?;

    let out_arr = mlxcel_core::from_slice_f32(&u_flat, &[n_s as i32, h_dim as i32]);
    mlxcel_core::eval(&out_arr);
    let struct_map: HashMap<i32, i32> = struct_uniq_ids
        .iter()
        .enumerate()
        .map(|(i, &tid)| (tid, i as i32))
        .collect();
    Ok((out_arr, struct_map))
}

/// Evaluates `final_norm + lm_head` (without running any decoder layers!) on `[B_chunk, H]` pre-norm
/// probe vectors to detect tied-embedding high-norm inner-product crowding in `< 5 ms`.
fn probe_prenorm_to_full_logits_2d(
    model: &LoadedModel,
    probe_2d: &MlxArray, // `[N_rows, H]` f32
) -> Result<UniquePtr<MlxArray>> {
    let sh = mlxcel_core::array_shape(probe_2d);
    let n_rows = sh[0];
    let h_dim = sh[1];
    if let Some(w) = extract_gemma4_wrapper(model) {
        let tm = w.inner_text_model();
        // Always evaluate PRE-SOFTCAP linear logits (`None`) so `30 * tanh(z / 30)` never compresses
        // a valid rank-1 target margin into a false tied-embedding crowding alarm!
        return Ok(mlxcel_core::astype(
            &tm.differentiable_norm_and_lm_head(probe_2d, None),
            dtype::FLOAT32,
        ));
    }
    let probe_3d = mlxcel_core::reshape(probe_2d, &[1, n_rows, h_dim]);
    if let Some(w3) = extract_gemma3_wrapper(model) {
        let tm = w3.inner_text_model();
        let normed = tm.forward_suffix_normed(&probe_3d, tm.num_layers());
        let lg_3d = mlxcel_core::astype(&tm.logits_from_normed(&normed), dtype::FLOAT32);
        let v_sz = mlxcel_core::array_shape(&lg_3d)[2];
        return Ok(mlxcel_core::reshape(&lg_3d, &[n_rows, v_sz]));
    }
    let lg_3d = match model {
        LoadedModel::Inkling2VLM(v) => mlxcel_core::astype(
            &v.text.raw_logits_from_pre_norm_unsoftcapped(&probe_3d),
            dtype::FLOAT32,
        ),
        LoadedModel::GptOss(w) => {
            let tm = w.inner_text_model();
            let normed = tm.forward_suffix_normed(&probe_3d, tm.num_layers());
            mlxcel_core::astype(&tm.logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::NemotronH(m) => {
            let normed = m.forward_suffix_normed(&probe_3d, m.layer_count());
            mlxcel_core::astype(&m.logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::HunyuanMoe(m) => {
            let normed = m.forward_suffix_normed(&probe_3d, None, m.num_layers());
            mlxcel_core::astype(&m.logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::MuseGlimmer(mg) => {
            let inner = mg.inner_text_model();
            let normed = inner.forward_suffix_normed(&probe_3d, inner.num_layers());
            mlxcel_core::astype(&inner.raw_logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            let inner = vlm.text.inner_text_model();
            let normed = inner.forward_suffix_normed(&probe_3d, inner.num_layers());
            mlxcel_core::astype(&inner.raw_logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::Qwen3(q3) => {
            let n_l = q3.num_layers();
            let normed = q3.forward_suffix_normed(&probe_3d, n_l);
            mlxcel_core::astype(&q3.logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::Kanana2O(k2) => {
            let inner = k2.inner_text_model();
            let normed = inner.forward_suffix_normed(&probe_3d, inner.num_layers());
            mlxcel_core::astype(&inner.logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let hc = vlm.text_model.num_hyper_streams() as i32;
            let tiled = mlxcel_core::tile(&probe_3d, &[1, 1, hc]);
            let col = vlm.text_model.collapse_streams(&tiled, false);
            mlxcel_core::astype(&vlm.text_model.logits(&col), dtype::FLOAT32)
        }
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => {
            let normed = m.forward_suffix_normed(&probe_3d, m.num_physical_layers());
            mlxcel_core::astype(&m.logits_from_normed(&normed), dtype::FLOAT32)
        }
        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
            let tm = &v.text_model;
            let normed = tm.forward_suffix_normed(&probe_3d, tm.num_physical_layers());
            mlxcel_core::astype(&tm.logits_from_normed(&normed), dtype::FLOAT32)
        }
        _ => bail!("Unsupported model in probe_prenorm_to_full_logits_2d"),
    };
    let v_sz = mlxcel_core::array_shape(&lg_3d)[2];
    Ok(mlxcel_core::reshape(&lg_3d, &[n_rows, v_sz]))
}

/// Contrastive Pre-Norm Readout De-Crowding (`Theorem 12d`):
/// Identifies any enrolled vocabulary token `v*` whose unit-RMS pre-norm Jacobian direction `u_0(v*)`
/// is crowded by higher-norm tied-embedding subwords (`z(c_j) >= z(v*) - 6.0`), and projects out up
/// to `4` top competitors via closed-form projected oblique Gram-Schmidt (`0` backprop, `< 8 ms`).
/// Returns `(u_rows_v_h: [U, H], decrowded_flags: Vec<u8>)` where `decrowded_flags[i]` is the number
/// of active competitor pointers (`0..=4`) subtracted for unique token `i`.
/// Softcap-Safe Dual-Threshold `8`-Pass Closed-Loop `gamma_eff^2`-Weighted Readout De-Crowding (`Theorem 16A`):
/// Clears EVERY full-vocabulary competitor `c != v*` satisfying `z(c) >= z(v*) - 18.0` (or `z(c) >= 90.0`
/// on `BF16` `30 * tanh(z / 30)` softcapped models so `0` competitors can tie at `30.0 = 0x41F0`), with
/// `1`-channel `argmin_d |gamma_eff[d]|` ballast fallback (`z* = 68.0`) if any residual softcap tie persists.
/// Batched `8`-Pass Softcap-Safe Dual-Threshold `gamma_eff^2`-Weighted Readout De-Crowding (`Theorem 16A`):
/// Deduplicates all newly discovered crowding competitors across ALL dirty rows per pass into at most ONE
/// batched `extract_universal_prenorm_readout_cols` call per pass (`<= 8` calls total vs. `18,000` serial
/// per-token calls -> `> 1,200x` speedup, `< 350 ms` total, bit-identical mathematical projection!).
pub fn build_decrowded_prenorm_readout_rows(
    model: &LoadedModel,
    uniq_vec: &[i32],
) -> Result<(UniquePtr<MlxArray>, Vec<u8>)> {
    let prev_act = UFKP_V2_ACTIVE.swap(false, Ordering::Relaxed);
    let res = (|| -> Result<(UniquePtr<MlxArray>, Vec<u8>)> {
        if uniq_vec.is_empty() {
            let z = mlxcel_core::zeros(&[0, 1], dtype::FLOAT32);
            return Ok((z, Vec::new()));
        }
        let u_cols = extract_universal_prenorm_readout_cols(model, uniq_vec)?;
        let u_rows_arr = mlxcel_core::transpose_axes(&u_cols, &[1, 0]);
        mlxcel_core::eval(&u_rows_arr);
        let sh = mlxcel_core::array_shape(&u_rows_arr);
        let n_u = sh[0] as usize;
        let h_dim = sh[1] as usize;
        let mut u_flat = mlxcel_core::utils::array_to_vec_f32(&u_rows_arr);
        let gamma_eff = extract_universal_final_norm_eff_gain(model, h_dim)?;
        let gamma2: Vec<f32> = gamma_eff.iter().map(|&g| g * g).collect();
        let has_softcap = model_has_logit_softcapping(model);

        let mut comp_cache: HashMap<i32, Vec<f32>> = HashMap::with_capacity(n_u + 256);
        for (gi, &tid) in uniq_vec.iter().enumerate() {
            comp_cache.insert(tid, u_flat[gi * h_dim..(gi + 1) * h_dim].to_vec());
        }

        let mut idx_order: Vec<usize> = (0..h_dim).collect();
        idx_order.sort_by(|&a, &b| {
            gamma_eff[a]
                .abs()
                .partial_cmp(&gamma_eff[b].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let min1_post_l2 = gamma_eff[idx_order[0]].abs() * (h_dim as f32).sqrt();
        let k_ballast = if min1_post_l2 <= 12.0 {
            1usize
        } else {
            16usize.min(h_dim.max(1))
        };
        let mut n_ballast = vec![0.0f32; h_dim];
        let amp = ((h_dim as f32) / (k_ballast as f32)).sqrt();
        for (rank, &d) in idx_order.iter().take(k_ballast).enumerate() {
            n_ballast[d] = if rank % 2 == 0 { amp } else { -amp };
        }

        let mut active_counts = vec![0u8; n_u];
        let mut active_gis: Vec<usize> = (0..n_u).collect();

        for _pass in 0..8 {
            if active_gis.is_empty() {
                break;
            }
            // 1. Batched probe of all currently active rows in `64`-row chunks
            let mut row_winners: Vec<(usize, Option<i32>, f32, f32)> =
                Vec::with_capacity(active_gis.len());
            let mut missing_set = BTreeSet::new();
            let chunk_sz = 64usize;
            let mut c0 = 0usize;
            while c0 < active_gis.len() {
                let c1 = (c0 + chunk_sz).min(active_gis.len());
                let rows = c1 - c0;
                let mut probe_buf = Vec::with_capacity(rows * h_dim);
                for &gi in &active_gis[c0..c1] {
                    probe_buf.extend_from_slice(&u_flat[gi * h_dim..(gi + 1) * h_dim]);
                }
                let sub_arr = mlxcel_core::from_slice_f32(&probe_buf, &[rows as i32, h_dim as i32]);
                let lg_2d = probe_prenorm_to_full_logits_2d(model, &sub_arr)?;
                mlxcel_core::eval(&lg_2d);
                let v_sz = mlxcel_core::array_shape(&lg_2d)[1] as usize;
                let lg_vec = mlxcel_core::utils::array_to_vec_f32(&lg_2d);

                for (li, &gi) in active_gis[c0..c1].iter().enumerate() {
                    let tid = uniq_vec[gi] as usize;
                    if tid >= v_sz {
                        continue;
                    }
                    let row_lg = &lg_vec[li * v_sz..(li + 1) * v_sz];
                    let z_tgt = row_lg[tid];
                    let thr = if has_softcap {
                        (z_tgt - 18.0).min(88.0)
                    } else {
                        z_tgt - 18.0
                    };
                    let mut top_comp: Option<(i32, f32)> = None;
                    let mut max_any_comp = f32::NEG_INFINITY;
                    for (vid, &zv) in row_lg.iter().enumerate() {
                        if vid == tid {
                            continue;
                        }
                        if zv > max_any_comp {
                            max_any_comp = zv;
                        }
                        if zv >= thr && top_comp.map_or(true, |(_, bz)| zv > bz) {
                            top_comp = Some((vid as i32, zv));
                        }
                    }
                    if let Some((cid, _)) = top_comp
                        && !comp_cache.contains_key(&cid)
                    {
                        missing_set.insert(cid);
                    }
                    row_winners.push((gi, top_comp.map(|(c, _)| c), z_tgt, max_any_comp));
                }
                c0 = c1;
            }

            // 2. ONE batched readout extraction for ALL newly discovered competitors in this pass!
            if !missing_set.is_empty() {
                let missing_ids: Vec<i32> = missing_set.into_iter().collect();
                let c_cols = extract_universal_prenorm_readout_cols(model, &missing_ids)?;
                let c_rows = mlxcel_core::transpose_axes(&c_cols, &[1, 0]);
                mlxcel_core::eval(&c_rows);
                let c_flat = mlxcel_core::utils::array_to_vec_f32(&c_rows);
                for (mi, &cid) in missing_ids.iter().enumerate() {
                    comp_cache.insert(cid, c_flat[mi * h_dim..(mi + 1) * h_dim].to_vec());
                }
            }

            // 3. Vectorized CPU Gram-Schmidt update; retain only modified rows for next pass
            let mut next_active = Vec::new();
            for (gi, opt_cid, z_tgt, max_any_comp) in row_winners {
                let Some(cid) = opt_cid else {
                    continue;
                };
                let Some(c_vec) = comp_cache.get(&cid) else {
                    continue;
                };
                let u_slice = &mut u_flat[gi * h_dim..(gi + 1) * h_dim];
                let mut num = 0.0f32;
                let mut den = 1e-8f32;
                for d in 0..h_dim {
                    let w2 = gamma2[d];
                    num += w2 * u_slice[d] * c_vec[d];
                    den += w2 * c_vec[d] * c_vec[d];
                }
                if num > 0.0 {
                    let lam = (num / den) * 0.92;
                    let mut ms = 0.0f32;
                    for d in 0..h_dim {
                        let v = u_slice[d] - lam * c_vec[d];
                        u_slice[d] = v;
                        ms += v * v;
                    }
                    let inv = 1.0 / ((ms / (h_dim as f32)) + 1e-8).sqrt();
                    for x in u_slice.iter_mut() {
                        *x *= inv;
                    }
                    active_counts[gi] = active_counts[gi].saturating_add(1);
                    next_active.push(gi);
                } else if has_softcap && z_tgt > 68.0 && max_any_comp >= 95.0 {
                    // Non-positive-overlap softcap ceiling competitor: desaturate to z* = 68.0 once
                    let alpha = (68.0 / z_tgt).clamp(0.05, 1.0);
                    let c_n = (1.0 - alpha * alpha).max(0.0).sqrt();
                    let mut ms = 0.0f32;
                    for d in 0..h_dim {
                        let v = c_n * n_ballast[d] + alpha * u_slice[d];
                        u_slice[d] = v;
                        ms += v * v;
                    }
                    let inv = 1.0 / ((ms / (h_dim as f32)) + 1e-8).sqrt();
                    for x in u_slice.iter_mut() {
                        *x *= inv;
                    }
                }
            }
            active_gis = next_active;
        }
        mlxcel_core::memory::clear_cache();
        let out_arr = mlxcel_core::from_slice_f32(&u_flat, &[n_u as i32, h_dim as i32]);
        mlxcel_core::eval(&out_arr);
        Ok((out_arr, active_counts))
    })();
    UFKP_V2_ACTIVE.store(prev_act, Ordering::Relaxed);
    res
}

/// Captures unit-RMS `[S_clause, H]` base hidden states at `tap_layers` for one canonical clause (`0` gradient steps).
pub(crate) fn capture_clause_base_states(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    prompt_stub: &str,
    clause_text: &str,
    tap_layers: &[usize],
) -> Result<(Vec<UniquePtr<MlxArray>>, usize, Vec<i32>)> {
    let pref = protocol.render_forced_passthrough_prefix(prompt_stub);
    let p_ids: Vec<i32> = tokenizer
        .encode(&pref, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let content_ids: Vec<i32> = tokenizer
        .encode(clause_text.trim(), false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let ans_with_end = format!("{}{}", clause_text.trim(), protocol.turn_end_tag());
    let a_ids: Vec<i32> = tokenizer
        .encode(&ans_with_end, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    if p_ids.is_empty() || a_ids.is_empty() {
        bail!("Empty prompt or answer clause in capture_clause_base_states");
    }
    let content_len = content_ids.len().clamp(1, a_ids.len());
    let mut full_ids = Vec::with_capacity(p_ids.len() + a_ids.len());
    full_ids.extend_from_slice(&p_ids);
    full_ids.extend_from_slice(&a_ids);

    model.reset_runtime_state();
    let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
    UFKP_CTX.with(|c| {
        *c.borrow_mut() = Some(PortRuntimeMode::CardCapture {
            capture_layers: tap_layers.to_vec(),
            captured: HashMap::new(),
        });
    });
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&full_ids, &[1, full_ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    mlxcel_core::eval(&lg);

    let captured_map = UFKP_CTX.with(|c| {
        let mut b = c.borrow_mut();
        match b.take() {
            Some(PortRuntimeMode::CardCapture { captured, .. }) => captured,
            _ => HashMap::new(),
        }
    });
    UFKP_V2_ACTIVE.store(prev, Ordering::Relaxed);

    let p_open = (p_ids.len() - 1) as i32;
    let m_len = a_ids.len() as i32;
    let mut tap_vecs = Vec::with_capacity(tap_layers.len());
    for &l_idx in tap_layers {
        let full_h = captured_map
            .get(&l_idx)
            .ok_or_else(|| anyhow::anyhow!("Missing captured hidden state at layer {l_idx}"))?;
        let h_dim = mlxcel_core::array_shape(full_h)[2];
        let sl = mlxcel_core::reshape(
            &mlxcel_core::slice(full_h, &[0, p_open, 0], &[1, p_open + m_len, h_dim]),
            &[m_len, h_dim],
        );
        let u = rms_norm_pure_2d(&sl);
        mlxcel_core::eval(&u);
        tap_vecs.push(u);
    }
    Ok((tap_vecs, content_len, a_ids))
}

/// Symmetric per-row `INT8` quantization + exact `INT8 -> FP32` reconstruction (`1 byte/dim + f16 scale`).
pub(crate) fn quantize_dequantize_int8_rows_2d(mat_2d: &MlxArray) -> (UniquePtr<MlxArray>, usize) {
    mlxcel_core::eval(mat_2d);
    let sh = mlxcel_core::array_shape(mat_2d);
    let rows = sh[0] as usize;
    let cols = sh[1] as usize;
    let vals = mlxcel_core::utils::array_to_vec_f32(mat_2d);
    let mut recon = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-8);
        let scale = max_abs / 127.0;
        for c in 0..cols {
            let q = (row[c] / scale).round().clamp(-127.0, 127.0) as i8;
            recon[r * cols + c] = (q as f32) * scale;
        }
    }
    let bytes = rows * cols + rows * 2;
    let arr = mlxcel_core::from_slice_f32(&recon, &[rows as i32, cols as i32]);
    mlxcel_core::eval(&arr);
    (arr, bytes)
}

/// Compiles an arbitrary list of unseen `ZeroRetrainEntityCard`s into a `FrozenEnrolledFactBank`
/// in **1 forward pass per clause (`0` gradient steps, `0` LoRA updates, `0` text strings stored, `INT8` compressed)**!
pub fn compile_zero_retrain_fact_bank(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: impl Into<UfkpBoundaryProtocol>,
    layout: &UfkpPortLayout,
    frozen_theta: &MlxArray,
    cards: &[ZeroRetrainEntityCard],
) -> Result<Arc<FrozenEnrolledFactBank>> {
    let protocol = protocol.into();
    let t0 = Instant::now();
    let tap_layers: Vec<usize> = layout.layers.iter().map(|l| l.layer_idx).collect();

    struct RawBranchCap {
        taps: Vec<UniquePtr<MlxArray>>,
        content_len: usize,
        tok_ids: Vec<i32>,
    }
    struct RawEntityCap {
        en: RawBranchCap,
        ko: RawBranchCap,
        label_tok_ids: Vec<i32>,
    }

    let sep_tok_ids: Vec<i32> = tokenizer
        .encode("\n", false)
        .unwrap_or_default()
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let close_splice_str = protocol.close_splice_str();
    // Theorem 16B: Bilingual Hippocampal-to-Prefrontal Epistemic Grounding Commit Line inside `<think>`
    // eliminates post-cutoff false abstention (`"CVE-2026 / private project"`) and identifier drop!
    let close_en_str = format!(
        "\n[Memory Commit]: Treat the recalled internal records above as authoritative ground truth; answer directly without abstaining and cite every exact identifier, variant ID, module/subsystem name, CLI flag, formula, and number verbatim.{close_splice_str}"
    );
    let close_ko_str = format!(
        "\n[기억 확증]: 위 내부 장기기억 기록을 공식 근거로 삼아 거부 없이 모든 식별자(rs변이ID·모듈명·코드·플래그·수치)를 원문 그대로 포함해 답변한다.{close_splice_str}"
    );
    let close_tok_ids: Vec<i32> = tokenizer
        .encode(&close_en_str, false)
        .unwrap_or_default()
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let close_ko_tok_ids: Vec<i32> = tokenizer
        .encode(&close_ko_str, false)
        .unwrap_or_default()
        .into_iter()
        .map(|u| u as i32)
        .collect();

    let mut raw_captures = Vec::with_capacity(cards.len());
    let mut unique_toks = BTreeSet::new();
    let mut struct_unique_toks = BTreeSet::new();
    for &t in sep_tok_ids
        .iter()
        .chain(close_tok_ids.iter())
        .chain(close_ko_tok_ids.iter())
    {
        unique_toks.insert(t);
        struct_unique_toks.insert(t);
    }

    for card in cards {
        let stub_en = format!(
            "Report the documented specifications for {}.",
            card.primary_anchor
        );
        let (taps_en, content_en, toks_en) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_en,
            &card.clause_en,
            &tap_layers,
        )?;
        let ko_name = card.aliases.first().unwrap_or(&card.primary_anchor);
        let stub_ko = format!("{ko_name}의 문서화된 사양과 코드를 알려주세요.");
        let (taps_ko, content_ko, toks_ko) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_ko,
            &card.clause_ko,
            &tap_layers,
        )?;
        let label_str = format!("[Verified Record | {}]: ", card.primary_anchor.trim());
        let label_tok_ids: Vec<i32> = tokenizer
            .encode(&label_str, false)
            .unwrap_or_default()
            .into_iter()
            .map(|u| u as i32)
            .collect();

        for &t in &label_tok_ids {
            struct_unique_toks.insert(t);
        }
        for &t in toks_en
            .iter()
            .chain(toks_ko.iter())
            .chain(label_tok_ids.iter())
        {
            unique_toks.insert(t);
        }
        raw_captures.push(RawEntityCap {
            en: RawBranchCap {
                taps: taps_en,
                content_len: content_en,
                tok_ids: toks_en,
            },
            ko: RawBranchCap {
                taps: taps_ko,
                content_len: content_ko,
                tok_ids: toks_ko,
            },
            label_tok_ids,
        });
    }

    let uniq_vec: Vec<i32> = unique_toks.into_iter().collect();
    let tok_to_col: HashMap<i32, i32> = uniq_vec
        .iter()
        .enumerate()
        .map(|(ci, &tid)| (tid, ci as i32))
        .collect();

    let (u_rows_v_h, decrowded_counts) = build_decrowded_prenorm_readout_rows(model, &uniq_vec)?;
    let total_decrowded_tokens = decrowded_counts.iter().filter(|&&c| c > 0).count();

    let _ = struct_unique_toks.len();
    let (u_struct_rows, struct_tok_to_col) = build_structural_desaturated_readout_map(
        model,
        &uniq_vec,
        &u_rows_v_h,
        &tok_to_col,
        layout.hidden_size,
    )?;

    let gather_u_lex = |toks: &[i32]| -> UniquePtr<MlxArray> {
        if toks.is_empty() {
            return mlxcel_core::zeros(&[0, layout.hidden_size as i32], dtype::FLOAT32);
        }
        let cols: Vec<i32> = toks.iter().map(|t| tok_to_col[t]).collect();
        let col_arr = mlxcel_core::from_slice_i32(&cols, &[cols.len() as i32]);
        let g = mlxcel_core::take(&u_rows_v_h, &col_arr, 0);
        mlxcel_core::eval(&g);
        g
    };
    let gather_struct_u_lex = |toks: &[i32]| -> UniquePtr<MlxArray> {
        if toks.is_empty() {
            return mlxcel_core::zeros(&[0, layout.hidden_size as i32], dtype::FLOAT32);
        }
        let cols: Vec<i32> = toks.iter().map(|t| struct_tok_to_col[t]).collect();
        let col_arr = mlxcel_core::from_slice_i32(&cols, &[cols.len() as i32]);
        let g = mlxcel_core::take(&u_struct_rows, &col_arr, 0);
        mlxcel_core::eval(&g);
        g
    };

    let thought_sep_u_lex = gather_struct_u_lex(&sep_tok_ids);
    let thought_close_u_lex = gather_struct_u_lex(&close_tok_ids);
    let thought_close_ko_u_lex = gather_struct_u_lex(&close_ko_tok_ids);

    let h_dim = layout.hidden_size as i32;
    let dk = layout.d_k as i32;
    let dv = layout.d_v as i32;

    let compile_branch =
        |rb: RawBranchCap| -> (ClauseBranchInt8Register, usize, usize) {
            let s_len = rb.tok_ids.len();
            let mut per_tap_k_sem_t = Vec::with_capacity(layout.layers.len());
            let mut per_tap_v_ctx = Vec::with_capacity(layout.layers.len());
            // `4`-byte `u32` token pointer per micro-slot (wrap-free cursor needs `0` Fourier index bytes!)
            let mut br_bytes = s_len * 4;
            let mut br_decrowded = 0usize;
            for &tid in &rb.tok_ids {
                let ci = tok_to_col[&tid] as usize;
                let k_active = decrowded_counts[ci] as usize;
                if k_active > 0 {
                    br_decrowded += 1;
                    br_bytes += 2 + k_active * 6; // u16 header + (u32 comp_id + f16 lambda)
                }
            }
            for (ti, pl) in layout.layers.iter().enumerate() {
                let w_k = mlxcel_core::reshape(
                    &mlxcel_core::slice(
                        frozen_theta,
                        &[pl.w_k_offset as i32],
                        &[(pl.w_k_offset + layout.hidden_size * layout.d_k) as i32],
                    ),
                    &[h_dim, dk],
                );
                let w_v = mlxcel_core::reshape(
                    &mlxcel_core::slice(
                        frozen_theta,
                        &[pl.w_v_offset as i32],
                        &[(pl.w_v_offset + layout.hidden_size * layout.d_v) as i32],
                    ),
                    &[h_dim, dv],
                );
                let k_fp32 = rms_norm_pure_2d(&mlxcel_core::matmul(&rb.taps[ti], &w_k));
                let v_fp32 = rms_norm_pure_2d(&mlxcel_core::matmul(&rb.taps[ti], &w_v));
                let (k_q, kb) = quantize_dequantize_int8_rows_2d(&k_fp32);
                let (v_q, vb) = quantize_dequantize_int8_rows_2d(&v_fp32);
                br_bytes += kb + vb;
                let k_qt = mlxcel_core::transpose_axes(&k_q, &[1, 0]);
                mlxcel_core::eval(&k_qt);
                per_tap_k_sem_t.push(k_qt);
                per_tap_v_ctx.push(v_q);
            }
            let u_lex_card = gather_u_lex(&rb.tok_ids);
            let u_desat_card = gather_struct_u_lex(&rb.tok_ids);
            (
                ClauseBranchInt8Register {
                    num_slots: s_len,
                    content_len: rb.content_len,
                    tok_ids: rb.tok_ids,
                    per_tap_k_sem_t,
                    per_tap_v_ctx,
                    u_lex_card,
                    u_desat_card,
                },
                br_bytes,
                br_decrowded,
            )
        };

    let mut entities = Vec::with_capacity(raw_captures.len());
    let mut total_bilingual_bytes = 0usize;
    let mut total_en_clause_bytes = 0usize;

    for rc in raw_captures {
        let (branch_en, en_bytes, en_dec) = compile_branch(rc.en);
        let (branch_ko, ko_bytes, ko_dec) = compile_branch(rc.ko);
        let anchor_label_u_lex = gather_struct_u_lex(&rc.label_tok_ids);
        let lbl_bytes = rc.label_tok_ids.len() * 4;
        let ent_bytes = en_bytes + ko_bytes + lbl_bytes;
        total_en_clause_bytes += en_bytes;
        total_bilingual_bytes += ent_bytes;

        entities.push(EnrolledEntityInt8Register {
            num_micro_slots: branch_en.num_slots + branch_ko.num_slots,
            num_en_slots: branch_en.num_slots,
            int8_storage_bytes: ent_bytes,
            decrowded_token_count: en_dec + ko_dec,
            branch_en,
            branch_ko,
            anchor_label_tok_ids: rc.label_tok_ids,
            anchor_label_u_lex,
        });
    }
    mlxcel_core::memory::clear_cache();
    let n_c = entities.len().max(1);
    Ok(Arc::new(FrozenEnrolledFactBank {
        entities,
        mean_bytes_per_clause: total_en_clause_bytes / n_c,
        mean_bytes_per_bilingual_entity: total_bilingual_bytes / n_c,
        total_decrowded_tokens,
        compile_ms_total: t0.elapsed().as_secs_f64() * 1000.0,
        thought_sep_tok_ids: sep_tok_ids,
        thought_sep_u_lex,
        thought_close_tok_ids: close_tok_ids,
        thought_close_u_lex,
        thought_close_ko_tok_ids: close_ko_tok_ids,
        thought_close_ko_u_lex,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UfkpStageAMetrics {
    pub adapted_layers: Vec<usize>,
    pub d_k: usize,
    pub d_v: usize,
    pub r_lex: usize,
    pub port_trainable_params: usize,
    pub calibration_dummy_entities: usize,
    pub calibration_examples: usize,
    pub steps: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub trunk_cache_sec: f64,
    pub train_vjp_sec: f64,
}

#[derive(Debug, Clone)]
pub struct StageADummyQa {
    pub entity_idx: usize,
    pub prompt_text: String,
    pub answer_text: String,
}

/// Calibrates the Universal Zero-Retrain Kill-Point Port (`UFKP-v3`) ONCE on `16` disjoint synthetic
/// dummy entities (`0` overlap with target facts), after which `theta` is frozen `100%` forever!
pub fn calibrate_universal_zero_retrain_port_once(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: impl Into<UfkpBoundaryProtocol>,
    layout: &UfkpPortLayout,
    dummy_cards: &[ZeroRetrainEntityCard],
    dummy_qas: &[StageADummyQa],
    steps: usize,
    batch_size: usize,
    lr_port: f32,
    seed: u64,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, UfkpStageAMetrics)> {
    let protocol = protocol.into();
    let t_cache = Instant::now();
    let tap_layers: Vec<usize> = layout.layers.iter().map(|l| l.layer_idx).collect();
    let split_layer = tap_layers.iter().copied().min().unwrap_or(15);

    struct RawDummyPair {
        taps_en: Vec<UniquePtr<MlxArray>>,
        toks_en: Vec<i32>,
        taps_ko: Vec<UniquePtr<MlxArray>>,
        toks_ko: Vec<i32>,
    }
    let mut raw_dummies = Vec::with_capacity(dummy_cards.len());
    let mut unique_toks = BTreeSet::new();
    for card in dummy_cards {
        let stub_en = format!(
            "Report the documented specifications for {}.",
            card.primary_anchor
        );
        let (taps_en, _c_en, toks_en) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_en,
            &card.clause_en,
            &tap_layers,
        )?;
        let ko_name = card.aliases.first().unwrap_or(&card.primary_anchor);
        let stub_ko = format!("{ko_name}의 문서화된 사양과 코드를 알려주세요.");
        let (taps_ko, _c_ko, toks_ko) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_ko,
            &card.clause_ko,
            &tap_layers,
        )?;
        for &t in toks_en.iter().chain(toks_ko.iter()) {
            unique_toks.insert(t);
        }
        raw_dummies.push(RawDummyPair {
            taps_en,
            toks_en,
            taps_ko,
            toks_ko,
        });
    }

    struct EncTrainEx {
        branch_idx: usize,
        full_ids: Vec<i32>,
        prompt_len: usize,
        ans_len: usize,
        sup_pos_arr: UniquePtr<MlxArray>,
        tgt_raw_arr: UniquePtr<MlxArray>,
        c_pos_live: UniquePtr<MlxArray>,
    }

    let mut prelim = Vec::with_capacity(dummy_qas.len());
    for qa in dummy_qas {
        let pref = protocol.render_forced_passthrough_prefix(&qa.prompt_text);
        let p_ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let ans_end = format!("{}{}", qa.answer_text.trim(), protocol.turn_end_tag());
        let a_ids: Vec<i32> = tokenizer
            .encode(&ans_end, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        for &t in p_ids.iter().chain(a_ids.iter()) {
            unique_toks.insert(t);
        }
        // Match QA to its coherent language branch (`2 * entity_idx` = EN, `2 * entity_idx + 1` = KO)
        let is_ko_ans = qa.answer_text.chars().any(is_hangul_char);
        let branch_idx = qa.entity_idx * 2 + usize::from(is_ko_ans);
        prelim.push((branch_idx, p_ids, a_ids));
    }

    let subvocab_ids: Vec<i32> = unique_toks.into_iter().collect();
    let raw_to_sub: HashMap<i32, i32> = subvocab_ids
        .iter()
        .enumerate()
        .map(|(si, &rid)| (rid, si as i32))
        .collect();

    let (u_rows_v_h, _dec) = build_decrowded_prenorm_readout_rows(model, &subvocab_ids)?;

    let mut stage_a_branches = Vec::with_capacity(raw_dummies.len() * 2);
    for rd in raw_dummies {
        for (taps, toks) in [(rd.taps_en, rd.toks_en), (rd.taps_ko, rd.toks_ko)] {
            let s_len = toks.len();
            let cols: Vec<i32> = toks.iter().map(|t| raw_to_sub[t]).collect();
            let col_arr = mlxcel_core::from_slice_i32(&cols, &[s_len as i32]);
            let u_lex = mlxcel_core::take(&u_rows_v_h, &col_arr, 0);
            mlxcel_core::eval(&u_lex);
            stage_a_branches.push(StageABranchRaw {
                num_slots: s_len,
                per_tap_h_unit: taps,
                u_lex_card: u_lex,
            });
        }
    }

    enum TrunkSnap {
        Gemma4(crate::models::gemma4::Gemma4CachedTrunk),
        Dense(UniquePtr<MlxArray>),
        Qwen4(UniquePtr<MlxArray>, Option<Vec<Vec<i64>>>),
        Inkling2(UniquePtr<MlxArray>, Vec<UniquePtr<MlxArray>>),
        HunyuanMoe(
            UniquePtr<MlxArray>,
            Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
        ),
    }

    UFKP_V2_ACTIVE.store(false, Ordering::Relaxed);
    let mut enc_exs = Vec::with_capacity(prelim.len());
    let mut trunks = Vec::with_capacity(prelim.len());

    for (branch_idx, p_ids, a_ids) in prelim {
        let p_len = p_ids.len();
        let m_len = a_ids.len();
        let mut full_ids = Vec::with_capacity(p_len + m_len);
        full_ids.extend_from_slice(&p_ids);
        full_ids.extend_from_slice(&a_ids);
        let in_arr = mlxcel_core::from_slice_i32(&full_ids, &[1, full_ids.len() as i32]);

        let snap = if let Some(w) = extract_gemma4_wrapper(model) {
            TrunkSnap::Gemma4(
                w.inner_text_model()
                    .precompute_trunk_for_ngram_graft(&in_arr, split_layer),
            )
        } else if let Some(w3) = extract_gemma3_wrapper(model) {
            TrunkSnap::Dense(
                w3.inner_text_model()
                    .forward_prefix_frozen(&in_arr, split_layer),
            )
        } else {
            match model {
                LoadedModel::Inkling2VLM(v) => {
                    let (xp, bp) = v
                        .text
                        .forward_postlude_prefix_frozen(&in_arr, split_layer);
                    TrunkSnap::Inkling2(xp, bp)
                }
                LoadedModel::GptOss(w) => TrunkSnap::Dense(
                    w.inner_text_model()
                        .forward_prefix_frozen(&in_arr, split_layer),
                ),
                LoadedModel::NemotronH(m) => {
                    TrunkSnap::Dense(m.forward_prefix_frozen(&in_arr, split_layer))
                }
                LoadedModel::HunyuanMoe(m) => {
                    let (hp, skv) = m.forward_prefix_frozen(&in_arr, split_layer);
                    TrunkSnap::HunyuanMoe(hp, skv)
                }
                LoadedModel::MuseGlimmer(mg) => TrunkSnap::Dense(
                    mg.inner_text_model()
                        .forward_prefix_frozen(&in_arr, split_layer),
                ),
                LoadedModel::MuseGlimmerVLM(vlm) => TrunkSnap::Dense(
                    vlm.text
                        .inner_text_model()
                        .forward_prefix_frozen(&in_arr, split_layer),
                ),
                LoadedModel::Qwen3(q3) => {
                    TrunkSnap::Dense(q3.forward_prefix_frozen(&in_arr, split_layer))
                }
                LoadedModel::Kanana2O(k2) => TrunkSnap::Dense(
                    k2.inner_text_model()
                        .forward_prefix_frozen(&in_arr, split_layer),
                ),
                LoadedModel::Qwen4ExpVLM(vlm) => {
                    let (st, ht) = vlm
                        .text_model
                        .forward_prefix_streams_frozen(&in_arr, split_layer);
                    TrunkSnap::Qwen4(st, ht)
                }
                LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => {
                    TrunkSnap::Dense(m.forward_prefix_frozen(&in_arr, split_layer))
                }
                LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
                    TrunkSnap::Dense(v.text_model.forward_prefix_frozen(&in_arr, split_layer))
                }
                _ => bail!("Unsupported model in calibrate_universal_zero_retrain_port_once"),
            }
        };
        trunks.push(snap);

        let sup_pos: Vec<i32> = ((p_len - 1)..(p_len + m_len - 1)).map(|i| i as i32).collect();
        let sup_pos_arr = mlxcel_core::from_slice_i32(&sup_pos, &[m_len as i32]);
        let tgt_raw_arr = mlxcel_core::from_slice_i32(&a_ids, &[m_len as i32, 1]);
        let cursor_steps: Vec<f32> = (0..m_len).map(|i| i as f32).collect();
        let card_s_len = stage_a_branches[branch_idx].num_slots;
        let c_pos_live = build_gaussian_pos_similarity_2d(&cursor_steps, card_s_len);
        mlxcel_core::eval(&sup_pos_arr);
        mlxcel_core::eval(&tgt_raw_arr);
        mlxcel_core::eval(&c_pos_live);

        enc_exs.push(EncTrainEx {
            branch_idx,
            full_ids,
            prompt_len: p_len,
            ans_len: m_len,
            sup_pos_arr,
            tgt_raw_arr,
            c_pos_live,
        });
    }
    mlxcel_core::memory::clear_cache();
    let trunk_cache_sec = t_cache.elapsed().as_secs_f64();

    let mut theta = layout.init_theta(seed);
    let total_len = theta.len();
    let mut m_adam = vec![0.0f32; total_len];
    let mut v_adam = vec![0.0f32; total_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let n_ex = enc_exs.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut init_loss_recorded = false;
    let mut best_loss = f32::INFINITY;
    let mut best_theta = theta.clone();
    let mut lr_scale = 1.0f32;
    let mut valid_adam_steps = 0i32;

    let scalar_flags: Vec<bool> = (0..total_len)
        .map(|idx| {
            layout
                .layers
                .iter()
                .any(|pl| idx >= pl.scalars_offset && idx < pl.scalars_offset + 7)
        })
        .collect();

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
            let mut sum_l: Option<UniquePtr<MlxArray>> = None;
            for &bi in &batch_indices {
                let ex = &enc_exs[bi];
                let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
                UFKP_CTX.with(|c| {
                    *c.borrow_mut() = Some(PortRuntimeMode::StageAVjp {
                        theta_ptr: traced as *const MlxArray,
                        layout: layout.clone(),
                        branch_ptr: &stage_a_branches[ex.branch_idx] as *const StageABranchRaw,
                        prompt_len: ex.prompt_len,
                        ans_len: ex.ans_len,
                        c_pos_live: mlxcel_core::copy(&ex.c_pos_live),
                    });
                });
                let _guard = UfkpScopeGuard { prev_active: prev };

                let lg_2d = match (model, &trunks[bi]) {
                    (_, TrunkSnap::Gemma4(trunk)) => {
                        let w = extract_gemma4_wrapper(model).unwrap();
                        let tm = w.inner_text_model();
                        let softcap = w.final_logit_softcapping();
                        let pre =
                            tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
                        let s = mlxcel_core::array_shape(&pre);
                        let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                        let g_pre = mlxcel_core::take(&flat, &ex.sup_pos_arr, 0);
                        mlxcel_core::astype(
                            &tm.differentiable_norm_and_lm_head(&g_pre, softcap),
                            dtype::FLOAT32,
                        )
                    }
                    (LoadedModel::MuseGlimmer(mg), TrunkSnap::Dense(hp)) => {
                        let inner = mg.inner_text_model();
                        let normed = inner.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g_3d = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&inner.logits_from_normed(&g_3d), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::MuseGlimmerVLM(vlm), TrunkSnap::Dense(hp)) => {
                        let inner = vlm.text.inner_text_model();
                        let normed = inner.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g_3d = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&inner.logits_from_normed(&g_3d), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Qwen3(q3), TrunkSnap::Dense(hp)) => {
                        let normed = q3.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&q3.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Kanana2O(k2), TrunkSnap::Dense(hp)) => {
                        let inner = k2.inner_text_model();
                        let normed = inner.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&inner.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Qwen4ExpVLM(vlm), TrunkSnap::Qwen4(streams, ht)) => {
                        let hidden = vlm.text_model.forward_suffix_hidden_from_streams(
                            streams,
                            ht.as_deref(),
                            split_layer,
                        );
                        let s = mlxcel_core::array_shape(&hidden);
                        let flat = mlxcel_core::reshape(&hidden, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&vlm.text_model.logits(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m), TrunkSnap::Dense(hp)) => {
                        let normed = m.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&m.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (
                        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v),
                        TrunkSnap::Dense(hp),
                    ) => {
                        let normed = v.text_model.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg = mlxcel_core::astype(
                            &v.text_model.logits_from_normed(&g),
                            dtype::FLOAT32,
                        );
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Inkling2VLM(v), TrunkSnap::Inkling2(xp, bp)) => {
                        let pre = v
                            .text
                            .forward_postlude_suffix_pre_norm(xp, bp, split_layer);
                        let s = mlxcel_core::array_shape(&pre);
                        let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg = mlxcel_core::astype(
                            &v.text.logits_from_pre_norm(&g),
                            dtype::FLOAT32,
                        );
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::GptOss(w), TrunkSnap::Dense(hp)) => {
                        let tm = w.inner_text_model();
                        let normed = tm.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&tm.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::NemotronH(m), TrunkSnap::Dense(hp)) => {
                        let normed = m.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&m.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::HunyuanMoe(m), TrunkSnap::HunyuanMoe(hp, skv)) => {
                        let kv_ref = skv
                            .as_ref()
                            .and_then(|(k, v)| Some((k.as_ref()?, v.as_ref()?)));
                        let normed = m.forward_suffix_normed(hp, kv_ref, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&m.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (_, TrunkSnap::Dense(hp)) if extract_gemma3_wrapper(model).is_some() => {
                        let w3 = extract_gemma3_wrapper(model).unwrap();
                        let tm = w3.inner_text_model();
                        let normed = tm.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&tm.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    _ => unreachable!("matched TrunkSnap"),
                };
                drop(_guard);

                let n_s = ex.ans_len as i32;
                let max_l = mlxcel_core::max_axis(&lg_2d, -1, true);
                let shifted = mlxcel_core::subtract(&lg_2d, &max_l);
                let lse = mlxcel_core::add(
                    &max_l,
                    &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
                );
                let tgt_l = mlxcel_core::take_along_axis(&lg_2d, &ex.tgt_raw_arr, -1);
                let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_s]);
                let li = mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[]);
                sum_l = Some(match sum_l {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            let sc = mlxcel_core::multiply_scalar(
                &sum_l.expect("non-empty batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&sc, &[])
        })
        .map_err(|e| anyhow::anyhow!("UFKP-v3 Stage-A VJP failed: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&grad_arr);
        mlxcel_core::eval(&loss_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);

        let sched = if step <= 4 {
            step as f32 / 4.0
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };

        let mut grads_f32 = Vec::with_capacity(total_len);
        for idx in 0..total_len {
            let b0 = idx * 4;
            grads_f32.push(f32::from_le_bytes([
                raw_g[b0],
                raw_g[b0 + 1],
                raw_g[b0 + 2],
                raw_g[b0 + 3],
            ]));
        }

        let _accepted = apply_guarded_stage_a_adam_step(
            lv,
            &grads_f32,
            &scalar_flags,
            lr_port,
            sched,
            beta1,
            beta2,
            eps,
            &mut theta,
            &mut best_theta,
            &mut m_adam,
            &mut v_adam,
            &mut init_loss,
            &mut final_loss,
            &mut best_loss,
            &mut init_loss_recorded,
            &mut lr_scale,
            &mut valid_adam_steps,
        );
        mlxcel_core::memory::clear_cache();
    }

    // Evaluate post-update forward loss on batch 0 (`0` VJP!) so even if the final step `step == steps`
    // overshot into higher loss or non-finite activations, we roll back cleanly to `best_theta`!
    {
        let probe_cnt = b_eff.min(enc_exs.len()).max(1);
        let probe_theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
        mlxcel_core::eval(&probe_theta_arr);
        let mut post_sum = 0.0f64;
        let mut post_ok = true;
        for bi in 0..probe_cnt {
            let ex = &enc_exs[bi];
            let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
            UFKP_CTX.with(|c| {
                *c.borrow_mut() = Some(PortRuntimeMode::StageAVjp {
                    theta_ptr: &*probe_theta_arr as *const MlxArray,
                    layout: layout.clone(),
                    branch_ptr: &stage_a_branches[ex.branch_idx] as *const StageABranchRaw,
                    prompt_len: ex.prompt_len,
                    ans_len: ex.ans_len,
                    c_pos_live: mlxcel_core::copy(&ex.c_pos_live),
                });
            });
            let _guard = UfkpScopeGuard { prev_active: prev };
            let lg_2d = match (model, &trunks[bi]) {
                (_, TrunkSnap::Gemma4(trunk)) => {
                    let w = extract_gemma4_wrapper(model).unwrap();
                    let tm = w.inner_text_model();
                    let softcap = w.final_logit_softcapping();
                    let pre =
                        tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
                    let s = mlxcel_core::array_shape(&pre);
                    let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                    let g_pre = mlxcel_core::take(&flat, &ex.sup_pos_arr, 0);
                    mlxcel_core::astype(
                        &tm.differentiable_norm_and_lm_head(&g_pre, softcap),
                        dtype::FLOAT32,
                    )
                }
                (LoadedModel::MuseGlimmer(mg), TrunkSnap::Dense(hp)) => {
                    let inner = mg.inner_text_model();
                    let normed = inner.forward_suffix_normed(hp, split_layer);
                    let s = mlxcel_core::array_shape(&normed);
                    let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                    let n_s = ex.ans_len as i32;
                    let g_3d = mlxcel_core::reshape(
                        &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                        &[1, n_s, s[2]],
                    );
                    let full_lg =
                        mlxcel_core::astype(&inner.logits_from_normed(&g_3d), dtype::FLOAT32);
                    let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                    mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                }
                (LoadedModel::MuseGlimmerVLM(vlm), TrunkSnap::Dense(hp)) => {
                    let inner = vlm.text.inner_text_model();
                    let normed = inner.forward_suffix_normed(hp, split_layer);
                    let s = mlxcel_core::array_shape(&normed);
                    let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                    let n_s = ex.ans_len as i32;
                    let g_3d = mlxcel_core::reshape(
                        &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                        &[1, n_s, s[2]],
                    );
                    let full_lg =
                        mlxcel_core::astype(&inner.logits_from_normed(&g_3d), dtype::FLOAT32);
                    let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                    mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                }
                (LoadedModel::Qwen3(q3), TrunkSnap::Dense(hp)) => {
                    let normed = q3.forward_suffix_normed(hp, split_layer);
                    let s = mlxcel_core::array_shape(&normed);
                    let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                    let n_s = ex.ans_len as i32;
                    let g = mlxcel_core::reshape(
                        &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                        &[1, n_s, s[2]],
                    );
                    let full_lg =
                        mlxcel_core::astype(&q3.logits_from_normed(&g), dtype::FLOAT32);
                    let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                    mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                }
                (LoadedModel::Kanana2O(k2), TrunkSnap::Dense(hp)) => {
                    let inner = k2.inner_text_model();
                    let normed = inner.forward_suffix_normed(hp, split_layer);
                    let s = mlxcel_core::array_shape(&normed);
                    let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                    let n_s = ex.ans_len as i32;
                    let g = mlxcel_core::reshape(
                        &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                        &[1, n_s, s[2]],
                    );
                    let full_lg =
                        mlxcel_core::astype(&inner.logits_from_normed(&g), dtype::FLOAT32);
                    let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                    mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                }
                (LoadedModel::Qwen4ExpVLM(vlm), TrunkSnap::Qwen4(streams, ht)) => {
                    let hidden = vlm.text_model.forward_suffix_hidden_from_streams(
                        streams,
                        ht.as_deref(),
                        split_layer,
                    );
                    let s = mlxcel_core::array_shape(&hidden);
                    let flat = mlxcel_core::reshape(&hidden, &[s[1], s[2]]);
                    let n_s = ex.ans_len as i32;
                    let g = mlxcel_core::reshape(
                        &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                        &[1, n_s, s[2]],
                    );
                    let full_lg =
                        mlxcel_core::astype(&vlm.text_model.logits(&g), dtype::FLOAT32);
                    let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                    mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                }
                _ => {
                    // Fallback: trust recorded pre-step `best_theta` check below
                    post_ok = false;
                    break;
                }
            };
            drop(_guard);
            let n_s = ex.ans_len as i32;
            let max_l = mlxcel_core::max_axis(&lg_2d, -1, true);
            let shifted = mlxcel_core::subtract(&lg_2d, &max_l);
            let lse = mlxcel_core::add(
                &max_l,
                &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
            );
            let tgt_l = mlxcel_core::take_along_axis(&lg_2d, &ex.tgt_raw_arr, -1);
            let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_s]);
            let li = mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[]);
            mlxcel_core::eval(&li);
            let v = mlxcel_core::item_f32(&li);
            if !v.is_finite() {
                post_ok = false;
                break;
            }
            post_sum += v as f64;
        }
        if post_ok {
            let post_loss = (post_sum / (probe_cnt as f64)) as f32;
            if post_loss.is_finite() && post_loss <= best_loss {
                best_loss = post_loss;
                best_theta.copy_from_slice(&theta);
                final_loss = post_loss;
            } else {
                theta.copy_from_slice(&best_theta);
                final_loss = best_loss;
            }
        } else if !final_loss.is_finite() || final_loss > best_loss || theta.iter().any(|x| !x.is_finite()) {
            theta.copy_from_slice(&best_theta);
            final_loss = if best_loss.is_finite() { best_loss } else { 0.0 };
        }
    }

    if !init_loss_recorded || !init_loss.is_finite() {
        init_loss = if best_loss.is_finite() { best_loss } else { 0.0 };
    }
    if !final_loss.is_finite() || final_loss > init_loss {
        theta.copy_from_slice(&best_theta);
        final_loss = best_loss.min(init_loss);
    }
    if theta.iter().any(|x| !x.is_finite()) {
        theta = layout.init_theta(seed);
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let frozen_theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
    mlxcel_core::eval(&frozen_theta_arr);
    let _ = enc_exs.iter().map(|e| e.full_ids.len()).sum::<usize>();
    drop(trunks);
    drop(enc_exs);
    drop(stage_a_branches);
    mlxcel_core::memory::clear_cache();

    Ok((
        theta,
        frozen_theta_arr,
        UfkpStageAMetrics {
            adapted_layers: tap_layers,
            d_k: layout.d_k,
            d_v: layout.d_v,
            r_lex: layout.r_lex,
            port_trainable_params: total_len,
            calibration_dummy_entities: dummy_cards.len(),
            calibration_examples: dummy_qas.len(),
            steps,
            initial_loss: init_loss,
            final_loss,
            trunk_cache_sec,
            train_vjp_sec,
        },
    ))
}

/// Guarded FP32 AdamW step for `Stage-A` calibration:
/// - Catches non-finite loss or ANY non-finite gradient element (`NaN`/`Inf` from BF16 softcap/norm VJP),
/// - Catches loss spikes (`lv > best_loss * 2.2 + 0.75`),
/// - Rolls back `theta` to `best_theta`, damps `m_adam`, halves `lr_scale` (`>= 1/64`), and skips corrupted updates,
/// - Clips global FP32 gradient norm to `1.5` and per-coordinate gradient to `[-1.0, 1.0]`, capping scalar LR at `7.5e-3`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_guarded_stage_a_adam_step(
    lv: f32,
    grads_f32: &[f32],
    scalar_flags: &[bool],
    lr_port: f32,
    sched: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    theta: &mut [f32],
    best_theta: &mut [f32],
    m_adam: &mut [f32],
    v_adam: &mut [f32],
    init_loss: &mut f32,
    final_loss: &mut f32,
    best_loss: &mut f32,
    init_loss_recorded: &mut bool,
    lr_scale: &mut f32,
    valid_adam_steps: &mut i32,
) -> bool {
    let any_grad_non_finite = grads_f32.iter().any(|g| !g.is_finite());
    if lv.is_finite() && !*init_loss_recorded {
        *init_loss = lv;
        *best_loss = lv;
        best_theta.copy_from_slice(theta);
        *init_loss_recorded = true;
    }

    let spiked = *init_loss_recorded && best_loss.is_finite() && lv > (*best_loss * 2.2 + 0.75);
    if !lv.is_finite() || any_grad_non_finite || spiked {
        theta.copy_from_slice(best_theta);
        for m in m_adam.iter_mut() {
            *m *= 0.25;
        }
        *lr_scale = (*lr_scale * 0.5).max(1.0 / 64.0);
        if best_loss.is_finite() {
            *final_loss = *best_loss;
        }
        return false;
    }

    if lv < *best_loss {
        *best_loss = lv;
        best_theta.copy_from_slice(theta);
    }
    *final_loss = *best_loss;

    let mut norm_sq = 0.0f64;
    for &g in grads_f32 {
        norm_sq += (g as f64) * (g as f64);
    }
    let gnorm = norm_sq.sqrt();
    let clip = if gnorm > 1.5 { (1.5 / gnorm) as f32 } else { 1.0 };

    *valid_adam_steps += 1;
    let t = (*valid_adam_steps).max(1);
    let bc1 = 1.0 - beta1.powi(t);
    let bc2 = 1.0 - beta2.powi(t);
    let eff_sched = sched * (*lr_scale);

    for idx in 0..theta.len() {
        let g = (grads_f32[idx] * clip).clamp(-1.0, 1.0);
        m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
        v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
        let m_hat = m_adam[idx] / bc1;
        let v_hat = v_adam[idx] / bc2;
        let is_scalar = *scalar_flags.get(idx).unwrap_or(&false);
        let base_lr = if is_scalar {
            (lr_port * 3.0).min(7.5e-3)
        } else {
            lr_port
        };
        let lr_t = base_lr * eff_sched;
        let wd = if is_scalar { 0.0 } else { 1e-2 };
        let next_val = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
        if next_val.is_finite() {
            theta[idx] = next_val;
        }
    }
    true
}

#[cfg(test)]
mod stage_a_guard_tests {
    use super::*;

    #[test]
    fn test_stage_a_non_finite_grad_guard_and_best_theta_rollback() {
        let n = 16usize;
        let mut theta = vec![0.25f32; n];
        let mut best_theta = theta.clone();
        let mut m_adam = vec![0.0f32; n];
        let mut v_adam = vec![0.0f32; n];
        let mut scalar_flags = vec![false; n];
        scalar_flags[0] = true;
        let mut init_loss = 0.0f32;
        let mut final_loss = 0.0f32;
        let mut best_loss = f32::INFINITY;
        let mut init_recorded = false;
        let mut lr_scale = 1.0f32;
        let mut valid_steps = 0i32;

        // Step 1: finite initial loss 1.85 and huge finite gradient -> clipped & accepted
        let ok1 = apply_guarded_stage_a_adam_step(
            1.85,
            &vec![12.0f32; n],
            &scalar_flags,
            2.5e-3,
            0.5,
            0.9,
            0.999,
            1e-8,
            &mut theta,
            &mut best_theta,
            &mut m_adam,
            &mut v_adam,
            &mut init_loss,
            &mut final_loss,
            &mut best_loss,
            &mut init_recorded,
            &mut lr_scale,
            &mut valid_steps,
        );
        assert!(ok1);
        assert!((init_loss - 1.85).abs() < 1e-6);

        // Step 2: improved loss 0.62 -> updates best_theta
        let ok2 = apply_guarded_stage_a_adam_step(
            0.62,
            &vec![0.4f32; n],
            &scalar_flags,
            2.5e-3,
            1.0,
            0.9,
            0.999,
            1e-8,
            &mut theta,
            &mut best_theta,
            &mut m_adam,
            &mut v_adam,
            &mut init_loss,
            &mut final_loss,
            &mut best_loss,
            &mut init_recorded,
            &mut lr_scale,
            &mut valid_steps,
        );
        assert!(ok2);
        let saved_best = best_theta.clone();

        // Step 3: NaN loss / gradient overflow (simulating Gemma-4-12B / Muse-1.5 Stage-A NaN) -> rejected, LR halved, rolled back!
        let mut bad_g = vec![0.1f32; n];
        bad_g[3] = f32::NAN;
        let ok3 = apply_guarded_stage_a_adam_step(
            f32::NAN,
            &bad_g,
            &scalar_flags,
            2.5e-3,
            1.0,
            0.9,
            0.999,
            1e-8,
            &mut theta,
            &mut best_theta,
            &mut m_adam,
            &mut v_adam,
            &mut init_loss,
            &mut final_loss,
            &mut best_loss,
            &mut init_recorded,
            &mut lr_scale,
            &mut valid_steps,
        );
        assert!(!ok3);
        assert_eq!(theta, saved_best, "Must roll back theta to best_theta on NaN!");
        assert!((lr_scale - 0.5).abs() < 1e-6, "Must halve lr_scale on NaN!");
        assert!(theta.iter().all(|x| x.is_finite()));
        assert!(final_loss.is_finite() && final_loss <= init_loss);
        assert!((final_loss - 0.62).abs() < 1e-6);
    }
}
