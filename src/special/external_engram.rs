// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Standalone 3-Key Qwen4 / DeepSeek-Engram-Style External Memory Sidecar
//! (`ExternalEngramSidecar`).
//!
//! Decouples N-gram memory completely from any internal 1-gram PLE table by attaching
//! an external 3-key prime-modulo hashed module (`2-gram`, `3-gram`, `4-gram` with
//! SplitMix64 odd multipliers and turn-boundary reset) outside the frozen backbone.
//!
//! Supports two external architectural backends under the exact same 3-key prime hasher:
//! 1. **`SharedKvHub` (0-Backprop Architectural Patch, `< 0.5s` compile, 0 gradient steps!)**:
//!    Pre-encodes each fact once (`1` `<bos>`-anchored forward pass, no autograd) into compact
//!    post-`<bos>` un-rotated `(K_raw, V_raw)` slabs across Gemma-4's KV-owning layers
//!    (`0..first_kv_shared`: `L0..L14` on `E2B`, `L0..L23` on `E4B`; automatically shared with
//!    all `20` / `18` upper KV-shared layers!) plus a non-`<bos>` normalized semantic `Key` vector.
//!    When incoming tokens trigger the context-invariant internal 3-key N-gram hash and pass the
//!    Qwen4/DeepSeek signed-sqrt `Key · Query` context gate, `(R(-M) K_raw, V_raw)` is prepended
//!    at negative RoPE positions `-M..-1` with zero prompt re-tokenization and zero training.
//! 2. **`ResidualGatedConv` (Pure Qwen4 / DeepSeek Additive Residual Engram Block)**:
//!    Concatenates `[e_2gram || e_3gram || e_4gram] ∈ R^{3 d_key}`, applies external
//!    `W_K, W_V`, signed-sqrt `Key · Query` sigmoid gate, and 4-tap causal depthwise
//!    `ShortConv` (`u + SiLU(Conv1d(RMSNorm(u)))`) at decoder layer entry (`h_l <- h_l + Δh_l`),
//!    supporting both 0-step closed-form Ridge initialization and saddle-free cached-trunk VJP.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::cache::turbo::{
    TurboQuantParams, dequantize_k_turbo4, dequantize_v_turbo4, quantize_k_turbo4,
    quantize_v_turbo4,
};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::gemma4::Gemma4Wrapper;
use crate::tokenizer::MlxcelTokenizer;

use super::gemma4_ngram_ple::{Gemma4FactPair, render_gemma4_chat_parts};
use super::ple_trainer::AutogradGuard;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const HOOK_SEED_PRIME: u64 = 10007;
/// Three distinct primes > 1.6e7 for the 3 N-gram orders (`2-gram`, `3-gram`, `4-gram`).
const THREE_KEY_PRIMES: [i64; 3] = [16_777_259, 16_777_289, 16_777_291];
/// Twelve distinct primes > 1.6e7 for DeepSeek/Qwen4 Multi-Head Subword N-Grams (`orders {2,3,4} x 4 heads`).
const MULTI_HEAD_SUBWORD_PRIMES: [i64; 12] = [
    16_777_259, 16_777_289, 16_777_291, 16_777_313, 16_777_327, 16_777_343, 16_777_399, 16_777_421,
    16_777_447, 16_777_451, 16_777_469, 16_777_477,
];
/// Six distinct primes > 1.6e7 for Byte-Reassembled Canonical Character-Shingle Multi-Heads (`orders {3,4,5} x 2 heads`).
const CHAR_SHINGLE_PRIMES: [i64; 6] = [
    16_777_509, 16_777_531, 16_777_541, 16_777_571, 16_777_577, 16_777_619,
];
const UNIGRAM_FALLBACK_OFFSET: i64 = 400_000_000;

/// Recall-boosting configuration absorbing DeepSeek `Engram` (`arXiv:2601.07372`),
/// `Qwen4-Exp PLE`, and `Tencent Hy4-Flash` lookup optimizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramRecallConfig {
    /// DeepSeek Canonical Tokenizer Compression (`NFKC -> NFD -> StripAccents -> NFKC -> Lowercase -> Strip`),
    /// collapsing casing, leading-space (`▁`/`Ġ`), full-width, and accented variants into one canonical ID.
    pub canonical_token_compression: bool,
    /// Number of independent prime-modulo hash heads per subword N-gram order (`1` in v1, `4` in DeepSeek/Qwen4 v2).
    pub heads_per_ngram: usize,
    /// Byte-reassembled canonical character `(3,4,5)`-gram auxiliary heads with maximal digit-run boundary
    /// sentinels (`'#'`), eliminating BPE subword re-segmentation misses across casing, full-width UTF-8 byte splits,
    /// hyphen/space shifts, and arbitrary Korean/English agglutinative suffixes.
    pub subword_boundary_char_shingles: bool,
    /// Inverse-Document-Frequency (`IDF = ln(1 + N / df)`) specificity weighting across enrolled fact slots,
    /// suppressing high-frequency shared template prefixes (`"Project"`, `"데이터센터"`) under large distractor banks.
    pub idf_specificity_weighting: bool,
    /// DeepSeek / Qwen4 hit-localized `ShortConv`-window RMS-dot signed-sqrt gating at `L_embed`
    /// (preventing long-context needle dilution while preserving local polysemy rejection).
    pub local_shortconv_context_gate: bool,
    /// Prefill transitive multi-hop graph closure (`Hop-1 Fact Value -> Hop-2 Entity Anchor`),
    /// unlocking zero-intermediate-anchor `2`-hop factual chains in a single RoPE-consistent prefill pass.
    pub transitive_multihop_closure: bool,
    /// Maximum KV slots co-latched per turn.
    pub max_latched_slots: usize,
}

impl Default for EngramRecallConfig {
    fn default() -> Self {
        Self::deepseek_qwen4_v2()
    }
}

impl EngramRecallConfig {
    pub const fn legacy_v1() -> Self {
        Self {
            canonical_token_compression: false,
            heads_per_ngram: 1,
            subword_boundary_char_shingles: false,
            idf_specificity_weighting: false,
            local_shortconv_context_gate: false,
            transitive_multihop_closure: false,
            max_latched_slots: 4,
        }
    }

    pub const fn deepseek_qwen4_v2() -> Self {
        Self {
            canonical_token_compression: true,
            heads_per_ngram: 4,
            subword_boundary_char_shingles: true,
            idf_specificity_weighting: true,
            local_shortconv_context_gate: true,
            transitive_multihop_closure: true,
            max_latched_slots: 4,
        }
    }

    pub fn label(&self) -> &'static str {
        if *self == Self::legacy_v1() {
            "legacy_raw_bpe_v1"
        } else if *self == Self::deepseek_qwen4_v2() {
            "deepseek_qwen4_v2"
        } else {
            "ablation_custom"
        }
    }
}

/// Vocabulary-wide DeepSeek Canonical Token Compressor (`V -> V_canonical`) plus raw token byte table
/// for `O(T)` byte-reassembled canonical character-shingle extraction with zero runtime `tokenizer.decode`.
#[derive(Debug, Clone)]
pub struct CanonicalTokenMap {
    pub orig_vocab_size: usize,
    pub canonical_vocab_size: usize,
    pub raw_to_canonical: Vec<i32>,
    pub token_raw_bytes: Vec<Box<[u8]>>,
    pub boundary_set: HashSet<i32>,
}

static CANONICAL_MAP_CACHE: OnceLock<Mutex<HashMap<(usize, u64), Arc<CanonicalTokenMap>>>> =
    OnceLock::new();

fn build_deepseek_normalizer() -> tokenizers::normalizers::Sequence {
    use tokenizers::normalizers::{
        Lowercase, NFD, NFKC, NormalizerWrapper, Replace, Sequence, Strip, StripAccents,
        replace::ReplacePattern,
    };
    let sentinel = "\u{E000}";
    Sequence::new(vec![
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::NFD(NFD),
        NormalizerWrapper::StripAccents(StripAccents),
        // Second NFKC recomposes Korean Hangul Jamo back into standard syllables after Latin accent stripping!
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::Lowercase(Lowercase),
        NormalizerWrapper::Replace(
            Replace::new(ReplacePattern::Regex("[ \t\r\n]+".into()), " ")
                .expect("valid whitespace regex"),
        ),
        NormalizerWrapper::Replace(
            Replace::new(ReplacePattern::Regex("^ $".into()), sentinel)
                .expect("valid sentinel regex"),
        ),
        NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
        NormalizerWrapper::Replace(
            Replace::new(ReplacePattern::String(sentinel.into()), " ")
                .expect("valid sentinel restore"),
        ),
    ])
}

#[inline]
fn fold_typographic_dashes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let mapped = match c {
            '\u{2010}'..='\u{2015}' | '\u{2212}' | '\u{FF0D}' => '-',
            _ => c,
        };
        out.push(mapped);
    }
    out
}

impl CanonicalTokenMap {
    pub fn from_tokenizer(tokenizer: &MlxcelTokenizer, boundary_tokens: &[i32]) -> Arc<Self> {
        let vocab = tokenizer.vocab_size();
        let mut fp = splitmix64(vocab as u64);
        for &probe_id in &[0usize, 1, 2, 32, 100, 1000, vocab / 3, (vocab * 2) / 3, vocab.saturating_sub(1)] {
            if probe_id < vocab
                && let Some(b) = tokenizer.token_piece_bytes(probe_id as u32)
            {
                for &byte in &b {
                    fp = splitmix64(fp ^ (byte as u64));
                }
            }
        }
        for &bt in boundary_tokens {
            fp = splitmix64(fp ^ (bt as i64 as u64));
        }

        let cache = CANONICAL_MAP_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock()
            && let Some(existing) = guard.get(&(vocab, fp))
        {
            return Arc::clone(existing);
        }

        let boundary_set: HashSet<i32> = boundary_tokens.iter().copied().collect();
        let num_workers = if vocab >= 8192 { 8usize } else { 1usize };
        let chunk_size = vocab.div_ceil(num_workers).max(1);

        let mut per_chunk: Vec<Vec<(String, Box<[u8]>)>> = vec![Vec::new(); num_workers];
        std::thread::scope(|s| {
            for (w_idx, slot_out) in per_chunk.iter_mut().enumerate() {
                let start = w_idx * chunk_size;
                let end = ((w_idx + 1) * chunk_size).min(vocab);
                let b_ref = &boundary_set;
                s.spawn(move || {
                    use tokenizers::{NormalizedString, Normalizer};
                    if start >= end {
                        return;
                    }
                    let normalizer = build_deepseek_normalizer();
                    let mut local: Vec<(String, Box<[u8]>)> = Vec::with_capacity(end - start);
                    for id in start..end {
                        let id_i32 = id as i32;
                        if b_ref.contains(&id_i32) {
                            local.push((
                                format!("\u{E001}BOUNDARY:{id}"),
                                Vec::<u8>::new().into_boxed_slice(),
                            ));
                            continue;
                        }
                        let raw_bytes = tokenizer
                            .token_piece_bytes(id as u32)
                            .unwrap_or_default();
                        let key = match std::str::from_utf8(&raw_bytes) {
                            Ok(text) if !text.is_empty() && !text.contains('\u{FFFD}') => {
                                let folded = fold_typographic_dashes(text);
                                let mut norm = NormalizedString::from(folded.as_str());
                                let _ = normalizer.normalize(&mut norm);
                                let n = norm.get();
                                if n.is_empty() {
                                    folded
                                } else {
                                    n.to_string()
                                }
                            }
                            _ if !raw_bytes.is_empty() => {
                                let mut tag = String::from("\u{E002}BYTES:");
                                for &b in &raw_bytes {
                                    use std::fmt::Write;
                                    let _ = write!(&mut tag, "{b:02x}");
                                }
                                tag
                            }
                            _ => format!("\u{E003}EMPTY:{id}"),
                        };
                        local.push((key, raw_bytes.into_boxed_slice()));
                    }
                    *slot_out = local;
                });
            }
        });

        let mut key_to_canon: HashMap<String, i32> = HashMap::with_capacity(vocab);
        let mut raw_to_canonical = Vec::with_capacity(vocab);
        let mut token_raw_bytes = Vec::with_capacity(vocab);
        for chunk in per_chunk {
            for (key, bytes) in chunk {
                let next_id = key_to_canon.len() as i32;
                let cid = *key_to_canon.entry(key).or_insert(next_id);
                raw_to_canonical.push(cid);
                token_raw_bytes.push(bytes);
            }
        }
        let built = Arc::new(Self {
            orig_vocab_size: vocab,
            canonical_vocab_size: key_to_canon.len(),
            raw_to_canonical,
            token_raw_bytes,
            boundary_set,
        });
        if let Ok(mut guard) = cache.lock() {
            guard.insert((vocab, fp), Arc::clone(&built));
        }
        built
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.orig_vocab_size == 0 {
            0.0
        } else {
            1.0 - (self.canonical_vocab_size as f64) / (self.orig_vocab_size as f64)
        }
    }

    #[inline]
    pub fn map_token(&self, tok: i32) -> i32 {
        if tok >= 0 && (tok as usize) < self.raw_to_canonical.len() {
            self.raw_to_canonical[tok as usize]
        } else {
            tok
        }
    }

    /// Coalesce consecutive pure-ASCII-digit subword tokens (e.g. SentencePiece/BPE single-digit
    /// splits `"9", "0"` in `"Helios-90"` vs `"9"` in `"Helios-9"`) into a single deterministic
    /// 62-bit canonical composite ID tagged with the run's end token index.
    ///
    /// Guarantees that `"Helios-9"` (`#9#`) and `"Helios-90"` (`#90#`) share ZERO terminal digit
    /// subword tokens on single-digit tokenizers (`Gemma 4`, `Qwen`, `Llama 3`, `Muse`, `Inkling`).
    pub fn coalesce_digit_runs_with_positions(&self, tokens: &[i32]) -> Vec<(i64, usize, bool)> {
        const DIGIT_RUN_CANON_OFFSET: i64 = 1_000_000_000;
        let mut out: Vec<(i64, usize, bool)> = Vec::with_capacity(tokens.len());
        let mut i = 0usize;
        while i < tokens.len() {
            let tok = tokens[i];
            if self.boundary_set.contains(&tok) {
                out.push((self.map_token(tok) as i64, i, true));
                i += 1;
                continue;
            }
            let is_pure_digits = |t: i32| -> Option<&[u8]> {
                if t < 0 || self.boundary_set.contains(&t) {
                    return None;
                }
                let b = self.token_raw_bytes.get(t as usize)?;
                if !b.is_empty() && b.iter().all(|c| c.is_ascii_digit()) {
                    Some(b)
                } else {
                    None
                }
            };
            if let Some(first_digits) = is_pure_digits(tok) {
                let mut h = splitmix64(0xD161_7A9E_5F3C_1B27);
                for &d in first_digits {
                    h = splitmix64(h ^ (d as u64));
                }
                let mut end_pos = i;
                let mut j = i + 1;
                while j < tokens.len() {
                    if let Some(more_digits) = is_pure_digits(tokens[j]) {
                        for &d in more_digits {
                            h = splitmix64(h ^ (d as u64));
                        }
                        end_pos = j;
                        j += 1;
                    } else {
                        break;
                    }
                }
                let composite_id =
                    DIGIT_RUN_CANON_OFFSET + ((h & 0x1FFF_FFFF_FFFF_FFFF) as i64);
                out.push((composite_id, end_pos, false));
                i = j;
            } else {
                out.push((self.map_token(tok) as i64, i, false));
                i += 1;
            }
        }
        out
    }

    /// Reassemble raw UTF-8 bytes across non-boundary token runs and emit canonical normalized
    /// `(char, token_index)` pairs with maximal ASCII digit-run end sentinels (`'#'`).
    ///
    /// Guarantees 100% BPE-segmentation invariance across:
    /// - Casing (`Helios-9` vs `HELIOS-9` vs `helios-9`),
    /// - Full-width multi-token UTF-8 splits (`Ｈｅｌｉｏｓ－９`),
    /// - Precomposed/decomposed diacritics (`Héliós` vs `He\u{0301}lio\u{0301}s`),
    /// - Hyphen / underscore / space variations (`Helios-9` vs `Helios 9`, `네뷸라-5호` vs `네뷸라 5호`),
    /// - Arbitrary Korean/English agglutinative suffixes (`세라핌-X9에서부터라도`, `Helios-9's`),
    /// - Numeric prefix non-collision (`Helios-9` -> `helios9#` != `helios90#` <- `Helios-90`).
    pub fn canonical_char_stream_for_tokens(&self, tokens: &[i32]) -> Vec<Vec<(char, usize)>> {
        thread_local! {
            static TL_NORM: OnceLock<tokenizers::normalizers::Sequence> = const { OnceLock::new() };
        }

        let mut segments: Vec<Vec<(char, usize)>> = Vec::new();
        let mut seg_bytes: Vec<u8> = Vec::new();
        let mut byte_to_tok: Vec<usize> = Vec::new();

        let flush_segment = |bytes: &mut Vec<u8>,
                             b2t: &mut Vec<usize>,
                             out_segs: &mut Vec<Vec<(char, usize)>>| {
            if bytes.is_empty() {
                return;
            }
            let mut cur_clause: Vec<(char, usize)> = Vec::new();
            let push_with_digit_guard =
                |clause: Vec<(char, usize)>, out: &mut Vec<Vec<(char, usize)>>| {
                    if clause.is_empty() {
                        return;
                    }
                    let mut guarded = Vec::with_capacity(clause.len() + 4);
                    for i in 0..clause.len() {
                        let (ch, tpos) = clause[i];
                        if ch.is_ascii_digit() && (i == 0 || !clause[i - 1].0.is_ascii_digit()) {
                            guarded.push(('#', tpos));
                        }
                        guarded.push((ch, tpos));
                        if ch.is_ascii_digit()
                            && (i + 1 == clause.len() || !clause[i + 1].0.is_ascii_digit())
                        {
                            guarded.push(('#', tpos));
                        }
                    }
                    out.push(guarded);
                };

            let mut cursor = 0usize;
            while cursor < bytes.len() {
                match std::str::from_utf8(&bytes[cursor..]) {
                    Ok(valid) => {
                        Self::append_normalized_slice(
                            valid,
                            cursor,
                            b2t,
                            &TL_NORM,
                            &mut cur_clause,
                            &mut |cl| push_with_digit_guard(cl, out_segs),
                        );
                        break;
                    }
                    Err(e) => {
                        let vlen = e.valid_up_to();
                        if vlen > 0
                            && let Ok(valid) = std::str::from_utf8(&bytes[cursor..cursor + vlen])
                        {
                            Self::append_normalized_slice(
                                valid,
                                cursor,
                                b2t,
                                &TL_NORM,
                                &mut cur_clause,
                                &mut |cl| push_with_digit_guard(cl, out_segs),
                            );
                        }
                        cursor += vlen + e.error_len().unwrap_or(1);
                    }
                }
            }
            if !cur_clause.is_empty() {
                push_with_digit_guard(cur_clause, out_segs);
            }
            bytes.clear();
            b2t.clear();
        };

        for (pos, &tok) in tokens.iter().enumerate() {
            if self.boundary_set.contains(&tok) {
                flush_segment(&mut seg_bytes, &mut byte_to_tok, &mut segments);
                continue;
            }
            if tok >= 0
                && let Some(raw) = self.token_raw_bytes.get(tok as usize)
                && !raw.is_empty()
            {
                seg_bytes.extend_from_slice(raw);
                byte_to_tok.resize(seg_bytes.len(), pos);
            }
        }
        flush_segment(&mut seg_bytes, &mut byte_to_tok, &mut segments);
        segments
    }

    fn append_normalized_slice<F>(
        valid: &str,
        base_byte_offset: usize,
        byte_to_tok: &[usize],
        tl_norm: &'static std::thread::LocalKey<OnceLock<tokenizers::normalizers::Sequence>>,
        cur_clause: &mut Vec<(char, usize)>,
        flush_clause: &mut F,
    ) where
        F: FnMut(Vec<(char, usize)>),
    {
        use tokenizers::{NormalizedString, Normalizer};
        let mut chars_iter = valid.char_indices().peekable();
        while let Some((rel_off, ch)) = chars_iter.next() {
            let tok_pos = byte_to_tok
                .get(base_byte_offset + rel_off)
                .copied()
                .unwrap_or(0);
            if ch.is_ascii() {
                if ch.is_ascii_alphanumeric() {
                    cur_clause.push((ch.to_ascii_lowercase(), tok_pos));
                } else if matches!(ch, '\n' | '\r' | '?' | '!' | ';' | ',') {
                    if !cur_clause.is_empty() {
                        flush_clause(std::mem::take(cur_clause));
                    }
                }
                // Whitespace, hyphens, underscores, quotes, parens, periods, apostrophes are skipped
                // so `Dr. Soren Kael` == `Dr Soren Kael`, `Helios-9's` == `Helios 9`, `zyx_mesh` == `zyx-mesh`.
                continue;
            }

            if matches!(ch, '。' | '，' | '？' | '！' | '、' | '；') {
                if !cur_clause.is_empty() {
                    flush_clause(std::mem::take(cur_clause));
                }
                continue;
            }

            // Collect any immediately following Unicode combining marks (e.g. decomposed `e` + `\u{0301}`)
            let mut cluster = String::new();
            cluster.push(ch);
            while let Some(&(_, next_ch)) = chars_iter.peek() {
                if ('\u{0300}'..='\u{036F}').contains(&next_ch) {
                    cluster.push(next_ch);
                    chars_iter.next();
                } else {
                    break;
                }
            }

            // Also handle ASCII base char followed by non-ASCII combining mark (e.g. `e` + `\u{0301}`):
            // if `ch` itself is a standalone combining mark after an ASCII letter, simply skip it!
            if cluster.chars().all(|c| ('\u{0300}'..='\u{036F}').contains(&c)) {
                continue;
            }

            let norm_str = tl_norm.with(|lock| {
                let n = lock.get_or_init(build_deepseek_normalizer);
                let mut ns = NormalizedString::from(cluster.as_str());
                let _ = n.normalize(&mut ns);
                ns.get().to_string()
            });
            for nc in norm_str.chars() {
                if nc.is_alphanumeric() {
                    cur_clause.push((nc, tok_pos));
                }
            }
        }
    }

    pub fn canonical_char_stream_for_text(&self, tokenizer: &MlxcelTokenizer, text: &str) -> Vec<(char, usize)> {
        let Ok(ids) = tokenizer.encode(text, false) else {
            return Vec::new();
        };
        let toks: Vec<i32> = ids.into_iter().map(|t| t as i32).collect();
        self.canonical_char_stream_for_tokens(&toks)
            .into_iter()
            .flatten()
            .collect()
    }
}

#[inline]
pub(crate) fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(SPLITMIX_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Qwen4 / DeepSeek-Engram 3-Key Prime-Modulo Rolling N-Gram Hasher (`orders = {2, 3, 4}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreeKeyPrimeHasher {
    pub multipliers: [i64; 4],
    pub primes: [i64; 3],
    pub offsets: [i64; 3],
    pub boundary_tokens: Vec<i32>,
    #[serde(skip)]
    pub canonical_map: Option<Arc<CanonicalTokenMap>>,
}

impl ThreeKeyPrimeHasher {
    pub fn new(seed: u64, hook_index: usize, boundary_tokens: Vec<i32>) -> Self {
        Self::new_with_canonical(seed, hook_index, boundary_tokens, None)
    }

    pub fn new_with_canonical(
        seed: u64,
        hook_index: usize,
        boundary_tokens: Vec<i32>,
        canonical_map: Option<Arc<CanonicalTokenMap>>,
    ) -> Self {
        let base_seed = seed.wrapping_add(HOOK_SEED_PRIME.wrapping_mul(hook_index as u64));
        let bound = ((i64::MAX as u64) / 524_288).max(1);
        let half = (bound / 2).max(1);
        let mut multipliers = [1i64; 4];
        for (idx, slot) in multipliers.iter_mut().enumerate() {
            let v = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((idx as u64) + 1));
            *slot = (2 * (splitmix64(v) % half) + 1) as i64;
        }
        let offsets = [
            0,
            THREE_KEY_PRIMES[0],
            THREE_KEY_PRIMES[0] + THREE_KEY_PRIMES[1],
        ];
        Self {
            multipliers,
            primes: THREE_KEY_PRIMES,
            offsets,
            boundary_tokens,
            canonical_map,
        }
    }

    #[inline]
    fn is_boundary(&self, tok: i32) -> bool {
        self.boundary_tokens.contains(&tok)
    }

    #[inline]
    pub fn canonicalize_token(&self, tok: i32) -> i64 {
        match &self.canonical_map {
            Some(cmap) => cmap.map_token(tok) as i64,
            None => tok as i64,
        }
    }

    /// Hash `tokens` (`[T]`) into `[T]` triples `[k_2gram, k_3gram, k_4gram]`,
    /// never crossing turn/EOS boundaries, mapping through DeepSeek `CanonicalTokenMap` when present.
    pub fn hash_tokens(&self, tokens: &[i32]) -> Vec<[i64; 3]> {
        let eos_raw = self.boundary_tokens.first().copied().unwrap_or(1);
        let eos_sentinel = self.canonicalize_token(eos_raw);
        let mut out = Vec::with_capacity(tokens.len());
        let mut last_boundary: isize = -1;

        for (pos, &tok) in tokens.iter().enumerate() {
            let seg_pos = (pos as isize) - (last_boundary + 1);
            let shifted = |shift: usize| -> i64 {
                if seg_pos >= (shift as isize) {
                    self.canonicalize_token(tokens[pos - shift])
                } else {
                    eos_sentinel
                }
            };
            let m0 = shifted(0).wrapping_mul(self.multipliers[0]);
            let mix2 = m0 ^ shifted(1).wrapping_mul(self.multipliers[1]);
            let mix3 = mix2 ^ shifted(2).wrapping_mul(self.multipliers[2]);
            let mix4 = mix3 ^ shifted(3).wrapping_mul(self.multipliers[3]);

            let k2 = mix2.rem_euclid(self.primes[0]) + self.offsets[0];
            let k3 = mix3.rem_euclid(self.primes[1]) + self.offsets[1];
            let k4 = mix4.rem_euclid(self.primes[2]) + self.offsets[2];
            out.push([k2, k3, k4]);

            if self.is_boundary(tok) {
                last_boundary = pos as isize;
            }
        }
        out
    }

    /// Extract **strictly context-invariant internal 3-key hashes** of an anchor token span `span`.
    pub fn hash_internal_anchor_span(&self, span: &[i32]) -> Vec<(i64, u32)> {
        let triples = self.hash_tokens(span);
        let mut out = Vec::new();
        for (pos, &[k2, k3, k4]) in triples.iter().enumerate() {
            if pos >= 1 {
                out.push((k2, 1));
            }
            if pos >= 2 {
                out.push((k3, 2));
            }
            if pos >= 3 {
                out.push((k4, 3));
            }
        }
        if out.is_empty() && !span.is_empty() {
            let unigram_key = self
                .canonicalize_token(span[0])
                .wrapping_mul(self.multipliers[0])
                .rem_euclid(self.primes[0]);
            out.push((unigram_key, 1));
        }
        out
    }
}

/// DeepSeek-V4.1 (`arXiv:2601.07372`) + Qwen4-PLE Multi-Head Subword & Canonical Char-Shingle Hasher.
#[derive(Debug, Clone)]
pub struct DeepSeekMultiHeadHasher {
    pub heads_per_ngram: usize,
    pub subword_multipliers: [[i64; 4]; 4],
    pub subword_primes: [i64; 12],
    pub subword_offsets: [i64; 12],
    pub char_multipliers: [[i64; 5]; 2],
    pub char_primes: [i64; 6],
    pub char_offsets: [i64; 6],
    pub boundary_set: HashSet<i32>,
    pub eos_raw: i32,
    pub canonical_map: Option<Arc<CanonicalTokenMap>>,
    pub use_char_shingles: bool,
}

impl DeepSeekMultiHeadHasher {
    pub fn new(
        seed: u64,
        boundary_tokens: &[i32],
        canonical_map: Option<Arc<CanonicalTokenMap>>,
        heads_per_ngram: usize,
        use_char_shingles: bool,
    ) -> Self {
        let h_cap = heads_per_ngram.clamp(1, 4);
        let bound = ((i64::MAX as u64) / 524_288).max(1);
        let half = (bound / 2).max(1);

        let mut subword_multipliers = [[1i64; 4]; 4];
        for (h, row) in subword_multipliers.iter_mut().enumerate() {
            let h_seed = seed.wrapping_add(HOOK_SEED_PRIME.wrapping_mul(h as u64));
            for (idx, slot) in row.iter_mut().enumerate() {
                let v = h_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((idx as u64) + 1));
                *slot = (2 * (splitmix64(v) % half) + 1) as i64;
            }
        }

        let mut char_multipliers = [[1i64; 5]; 2];
        for (h, row) in char_multipliers.iter_mut().enumerate() {
            let h_seed = seed
                .wrapping_add(0xD1B5_4A32_D192_ED03)
                .wrapping_add(HOOK_SEED_PRIME.wrapping_mul(h as u64));
            for (idx, slot) in row.iter_mut().enumerate() {
                let v = h_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((idx as u64) + 1));
                *slot = (2 * (splitmix64(v) % half) + 1) as i64;
            }
        }

        let mut subword_offsets = [0i64; 12];
        let mut acc = 0i64;
        for i in 0..12 {
            subword_offsets[i] = acc;
            acc += MULTI_HEAD_SUBWORD_PRIMES[i];
        }
        let mut char_offsets = [0i64; 6];
        for i in 0..6 {
            char_offsets[i] = acc;
            acc += CHAR_SHINGLE_PRIMES[i];
        }

        Self {
            heads_per_ngram: h_cap,
            subword_multipliers,
            subword_primes: MULTI_HEAD_SUBWORD_PRIMES,
            subword_offsets,
            char_multipliers,
            char_primes: CHAR_SHINGLE_PRIMES,
            char_offsets,
            boundary_set: boundary_tokens.iter().copied().collect(),
            eos_raw: boundary_tokens.first().copied().unwrap_or(1),
            canonical_map,
            use_char_shingles,
        }
    }

    #[inline]
    fn map_tok(&self, tok: i32) -> i64 {
        match &self.canonical_map {
            Some(cmap) => cmap.map_token(tok) as i64,
            None => tok as i64,
        }
    }

    /// Extract `(key_id, order_weight, token_pos)` across all active subword heads
    /// (and unigram fallback keys) for a token sequence `tokens`.
    pub fn hash_query_tokens_with_positions(&self, tokens: &[i32]) -> Vec<(i64, u32, usize)> {
        let eos_sentinel = self.map_tok(self.eos_raw);
        let mut out = Vec::with_capacity(tokens.len() * (3 * self.heads_per_ngram + 4));
        let coalesced: Vec<(i64, usize, bool)> = match &self.canonical_map {
            Some(cmap) => cmap.coalesce_digit_runs_with_positions(tokens),
            None => tokens
                .iter()
                .enumerate()
                .map(|(p, &t)| (t as i64, p, self.boundary_set.contains(&t)))
                .collect(),
        };
        let mut last_boundary: isize = -1;

        for (c_idx, &(canon_id, orig_pos, is_bound)) in coalesced.iter().enumerate() {
            let seg_pos = (c_idx as isize) - (last_boundary + 1);
            let shifted = |shift: usize| -> i64 {
                if seg_pos >= (shift as isize) {
                    coalesced[c_idx - shift].0
                } else {
                    eos_sentinel
                }
            };
            let s0 = canon_id;
            let s1 = shifted(1);
            let s2 = shifted(2);
            let s3 = shifted(3);

            for h in 0..self.heads_per_ngram {
                let m = &self.subword_multipliers[h];
                let m0 = s0.wrapping_mul(m[0]);
                let mix2 = m0 ^ s1.wrapping_mul(m[1]);
                let mix3 = mix2 ^ s2.wrapping_mul(m[2]);
                let mix4 = mix3 ^ s3.wrapping_mul(m[3]);

                let idx2 = h;
                let idx3 = 4 + h;
                let idx4 = 8 + h;
                out.push((
                    mix2.rem_euclid(self.subword_primes[idx2]) + self.subword_offsets[idx2],
                    1,
                    orig_pos,
                ));
                out.push((
                    mix3.rem_euclid(self.subword_primes[idx3]) + self.subword_offsets[idx3],
                    2,
                    orig_pos,
                ));
                out.push((
                    mix4.rem_euclid(self.subword_primes[idx4]) + self.subword_offsets[idx4],
                    3,
                    orig_pos,
                ));
            }

            if !is_bound {
                let uni = UNIGRAM_FALLBACK_OFFSET
                    + s0.wrapping_mul(self.subword_multipliers[0][0])
                        .rem_euclid(self.subword_primes[0]);
                out.push((uni, 1, orig_pos));
            } else {
                last_boundary = c_idx as isize;
            }
        }

        if self.use_char_shingles
            && let Some(cmap) = &self.canonical_map
        {
            for clause in cmap.canonical_char_stream_for_tokens(tokens) {
                self.append_char_clause_hashes(&clause, &mut out);
            }
        }
        out
    }

    /// Context-invariant internal subword keys `(key_id, order_weight)` for one clean anchor token span.
    pub fn hash_internal_subword_span(&self, span: &[i32]) -> Vec<(i64, u32)> {
        let coalesced: Vec<i64> = match &self.canonical_map {
            Some(cmap) => cmap
                .coalesce_digit_runs_with_positions(span)
                .into_iter()
                .map(|(cid, _, _)| cid)
                .collect(),
            None => span.iter().map(|&t| t as i64).collect(),
        };
        let mut out = Vec::new();
        for (pos, &s0) in coalesced.iter().enumerate() {
            for h in 0..self.heads_per_ngram {
                let m = &self.subword_multipliers[h];
                if pos >= 1 {
                    let s1 = coalesced[pos - 1];
                    let mix2 = s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]);
                    let idx2 = h;
                    out.push((
                        mix2.rem_euclid(self.subword_primes[idx2]) + self.subword_offsets[idx2],
                        1,
                    ));
                }
                if pos >= 2 {
                    let s1 = coalesced[pos - 1];
                    let s2 = coalesced[pos - 2];
                    let mix3 =
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2]);
                    let idx3 = 4 + h;
                    out.push((
                        mix3.rem_euclid(self.subword_primes[idx3]) + self.subword_offsets[idx3],
                        2,
                    ));
                }
                if pos >= 3 {
                    let s1 = coalesced[pos - 1];
                    let s2 = coalesced[pos - 2];
                    let s3 = coalesced[pos - 3];
                    let mix4 = s0.wrapping_mul(m[0])
                        ^ s1.wrapping_mul(m[1])
                        ^ s2.wrapping_mul(m[2])
                        ^ s3.wrapping_mul(m[3]);
                    let idx4 = 8 + h;
                    out.push((
                        mix4.rem_euclid(self.subword_primes[idx4]) + self.subword_offsets[idx4],
                        3,
                    ));
                }
            }
        }
        if out.is_empty() && !coalesced.is_empty() {
            let s0 = coalesced[0];
            let uni = UNIGRAM_FALLBACK_OFFSET
                + s0.wrapping_mul(self.subword_multipliers[0][0])
                    .rem_euclid(self.subword_primes[0]);
            out.push((uni, 1));
        }
        out
    }

    /// Context-invariant canonical character `(3,4,5)`-gram multi-head keys for an anchor text.
    pub fn hash_anchor_char_shingles(
        &self,
        tokenizer: &MlxcelTokenizer,
        anchor: &str,
    ) -> Vec<(i64, u32)> {
        if !self.use_char_shingles {
            return Vec::new();
        }
        let Some(cmap) = &self.canonical_map else {
            return Vec::new();
        };
        let clause = cmap.canonical_char_stream_for_text(tokenizer, anchor);
        let mut with_pos = Vec::new();
        self.append_char_clause_hashes(&clause, &mut with_pos);
        with_pos.into_iter().map(|(k, w, _)| (k, w)).collect()
    }

    fn append_char_clause_hashes(&self, clause: &[(char, usize)], out: &mut Vec<(i64, u32, usize)>) {
        if clause.len() < 2 {
            return;
        }
        if clause.len() == 2 {
            let c0 = (clause[1].0 as u32 as i64).wrapping_add(1);
            let c1 = (clause[0].0 as u32 as i64).wrapping_add(1);
            for h in 0..2 {
                let cm = &self.char_multipliers[h];
                let mix = c0.wrapping_mul(cm[0]) ^ c1.wrapping_mul(cm[1]);
                let idx = h;
                out.push((
                    mix.rem_euclid(self.char_primes[idx]) + self.char_offsets[idx],
                    1,
                    clause[1].1,
                ));
            }
            return;
        }
        for pos in 2..clause.len() {
            let c0 = (clause[pos].0 as u32 as i64).wrapping_add(1);
            let c1 = (clause[pos - 1].0 as u32 as i64).wrapping_add(1);
            let c2 = (clause[pos - 2].0 as u32 as i64).wrapping_add(1);
            let tpos = clause[pos].1;
            for h in 0..2 {
                let cm = &self.char_multipliers[h];
                let mix3 =
                    c0.wrapping_mul(cm[0]) ^ c1.wrapping_mul(cm[1]) ^ c2.wrapping_mul(cm[2]);
                let idx3 = h;
                out.push((
                    mix3.rem_euclid(self.char_primes[idx3]) + self.char_offsets[idx3],
                    1,
                    tpos,
                ));
                if pos >= 3 {
                    let c3 = (clause[pos - 3].0 as u32 as i64).wrapping_add(1);
                    let mix4 = mix3 ^ c3.wrapping_mul(cm[3]);
                    let idx4 = 2 + h;
                    out.push((
                        mix4.rem_euclid(self.char_primes[idx4]) + self.char_offsets[idx4],
                        2,
                        tpos,
                    ));
                }
                if pos >= 4 {
                    let c3 = (clause[pos - 3].0 as u32 as i64).wrapping_add(1);
                    let c4 = (clause[pos - 4].0 as u32 as i64).wrapping_add(1);
                    let mix5 = mix3 ^ c3.wrapping_mul(cm[3]) ^ c4.wrapping_mul(cm[4]);
                    let idx5 = 4 + h;
                    out.push((
                        mix5.rem_euclid(self.char_primes[idx5]) + self.char_offsets[idx5],
                        3,
                        tpos,
                    ));
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngramZonePolicy {
    /// All KV-owning layers (`0..first_kv_shared` on Gemma-4, `0..num_layers` on dense GQA).
    AllKvLayers,
    /// Only the semantic entity-binding / Bi-Encoder optimal band (`L_embed`, `~0.23 L .. 0.34 L`).
    EmbedZoneOnly,
    /// Only the cross-attention associative retrieval & reranking band (`L_rerank` / KV-Hub, `~0.42 L .. 0.65 L`).
    RerankZoneOnly,
    /// Surgical Dual-Zone (`L_embed` + `L_rerank` ONLY — freezes & skips 78–86% of layers!).
    DualEmbedAndRerank,
}

impl EngramZonePolicy {
    pub fn label(&self) -> &'static str {
        match self {
            Self::AllKvLayers => "all_kv_layers",
            Self::EmbedZoneOnly => "embed_zone_only(L_embed)",
            Self::RerankZoneOnly => "rerank_zone_only(L_rerank)",
            Self::DualEmbedAndRerank => "dual_embed_and_rerank(L_embed+L_rerank)",
        }
    }

    /// Resolve `(active_layers, l_embed_gate_layer)` for a model with `total_layers`
    /// and `num_kv_layers` (`first_kv_shared` when KV-sharing exists, otherwise `total_layers`).
    ///
    /// - For KV-sharing architectures (`num_kv_layers < total_layers`, e.g. Gemma-4 E2B `15/35`, E4B `24/42`):
    ///   - `L_embed`: `[round(0.24 * total_layers), round(0.24 * total_layers) + 1]` (2 layers: `L8..=9` on E2B, `L10..=11` on E4B)
    ///   - `L_rerank`: `[num_kv_layers - 2, num_kv_layers - 1]` (2 KV-hub source layers: `L13..=14` on E2B, `L22..=23` on E4B)
    ///   - `DualEmbedAndRerank`: union of `L_embed` (2 layers) + `L_rerank` (2 layers) = **4 layers total!**
    /// - For non-KV-shared dense/GQA/hybrid architectures (`num_kv_layers == total_layers`, e.g. Qwen3-0.6B `28L`, Kanana-2 `32L`):
    ///   - `L_embed`: `3` layers centered at `~0.28 L` (e.g. `L7..=9` on 28L, `L8..=10` on 32L)
    ///   - `L_rerank`: `3` layers centered at `~0.62 L` (e.g. `L16..=18` on 28L, `L19..=21` on 32L)
    ///   - `DualEmbedAndRerank`: `L_embed` (`3L`) + `L_rerank` (`3L`) = **6 layers total!**
    pub fn resolve_layers(&self, total_layers: usize, num_kv_layers: usize) -> (Vec<usize>, usize) {
        let kv_cap = num_kv_layers.min(total_layers).max(1);
        let has_kv_hub = num_kv_layers < total_layers && num_kv_layers >= 4;

        let embed_band: Vec<usize> = if has_kv_hub {
            let e0 = ((total_layers as f64 * 0.24).round() as usize).min(kv_cap.saturating_sub(3));
            (e0..=(e0 + 1).min(kv_cap - 1)).collect()
        } else {
            let e0 = ((total_layers as f64 * 0.25).round() as usize).min(kv_cap.saturating_sub(1));
            let e1 = (e0 + 2).min(kv_cap - 1);
            (e0..=e1).collect()
        };

        let rerank_band: Vec<usize> = if has_kv_hub {
            vec![kv_cap - 2, kv_cap - 1]
        } else {
            let r0 = ((total_layers as f64 * 0.57).round() as usize).min(kv_cap.saturating_sub(1));
            let r1 = (r0 + 2).min(kv_cap - 1);
            (r0..=r1).collect()
        };

        let gate_layer = embed_band.first().copied().unwrap_or(0);
        let mut active = match self {
            Self::AllKvLayers => (0..kv_cap).collect::<Vec<usize>>(),
            Self::EmbedZoneOnly => embed_band,
            Self::RerankZoneOnly => rerank_band,
            Self::DualEmbedAndRerank => {
                let mut u = embed_band;
                for l in rerank_band {
                    if !u.contains(&l) {
                        u.push(l);
                    }
                }
                u
            }
        };
        active.sort_unstable();
        let eff_gate = if active.contains(&gate_layer) {
            gate_layer
        } else {
            active.first().copied().unwrap_or(0)
        };
        (active, eff_gate)
    }
}

/// Storage precision for 0-Train External KV Engram slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KvSlotCompression {
    /// Native FP16 slabs (`2` bytes/coord).
    #[default]
    Fp16,
    /// Per-token absmax INT8 slabs (`1` byte/coord + FP16 scale, `~2x` compression).
    Int8,
    /// Asymmetric FP16-K + PolarQuant 4-bit V (`~1.6x` compression, zero RoPE error).
    Turbo4Asym,
    /// Symmetric PolarQuant 4-bit K + 4-bit V (`0.5` bytes/coord + FP16 norm, **`~3.9x` compression!**).
    Turbo4Sym,
}

impl KvSlotCompression {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Turbo4Asym => "fp16+turbo4",
            Self::Turbo4Sym => "turbo4_4bit",
        }
    }
}

pub enum CompressedLayerKv {
    Fp16 {
        k_unrot: UniquePtr<MlxArray>,
        k_prerot: UniquePtr<MlxArray>,
        v_normed: UniquePtr<MlxArray>,
    },
    Int8 {
        k_unrot_i8: UniquePtr<MlxArray>,
        k_unrot_scale: UniquePtr<MlxArray>,
        k_prerot_i8: UniquePtr<MlxArray>,
        k_prerot_scale: UniquePtr<MlxArray>,
        v_i8: UniquePtr<MlxArray>,
        v_scale: UniquePtr<MlxArray>,
    },
    Turbo4Asym {
        k_unrot: UniquePtr<MlxArray>,
        k_prerot: UniquePtr<MlxArray>,
        v_packed: UniquePtr<MlxArray>,
        v_norms: UniquePtr<MlxArray>,
        params: Arc<TurboQuantParams>,
    },
    Turbo4Sym {
        /// Stored ONLY when multi-slot dynamic re-rotation is needed; single-slot fast path uses `k_prerot_packed` directly!
        k_unrot_packed: UniquePtr<MlxArray>,
        k_unrot_norms: UniquePtr<MlxArray>,
        k_prerot_packed: UniquePtr<MlxArray>,
        k_prerot_norms: UniquePtr<MlxArray>,
        v_packed: UniquePtr<MlxArray>,
        v_norms: UniquePtr<MlxArray>,
        params: Arc<TurboQuantParams>,
    },
}

fn quantize_per_token_i8(x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let xf = mlxcel_core::astype(x, dtype::FLOAT16);
    let absmax = mlxcel_core::max_axis(&mlxcel_core::abs(&xf), -1, true);
    let scale = mlxcel_core::divide_scalar(&absmax, 127.0);
    let zero = mlxcel_core::full_f32(&[1], 0.0, dtype::FLOAT16);
    let one = mlxcel_core::full_f32(&[1], 1.0, dtype::FLOAT16);
    let safe_scale = mlxcel_core::where_cond(&mlxcel_core::equal(&scale, &zero), &one, &scale);
    let x_div = mlxcel_core::divide(&xf, &safe_scale);
    let x_round = mlxcel_core::round(&x_div);
    let lo = mlxcel_core::full_f32(&[1], -128.0, dtype::FLOAT16);
    let hi = mlxcel_core::full_f32(&[1], 127.0, dtype::FLOAT16);
    let x_i8 = mlxcel_core::astype(&mlxcel_core::clip(&x_round, &lo, &hi), dtype::INT8);
    mlxcel_core::eval(&x_i8);
    mlxcel_core::eval(&safe_scale);
    (x_i8, safe_scale)
}

fn dequantize_per_token_i8(x_i8: &MlxArray, scale: &MlxArray, out_dtype: i32) -> UniquePtr<MlxArray> {
    let prod = mlxcel_core::multiply(&mlxcel_core::astype(x_i8, dtype::FLOAT16), scale);
    mlxcel_core::astype(&prod, out_dtype)
}

impl CompressedLayerKv {
    pub fn compress(
        ku: UniquePtr<MlxArray>,
        kp: UniquePtr<MlxArray>,
        vu: UniquePtr<MlxArray>,
        mode: KvSlotCompression,
        turbo_cache: &mut HashMap<u32, Arc<TurboQuantParams>>,
    ) -> (Self, usize) {
        let ks = mlxcel_core::array_shape(&ku);
        let vs = mlxcel_core::array_shape(&vu);
        let k_elems: usize = ks.iter().map(|&d| d as usize).product();
        let v_elems: usize = vs.iter().map(|&d| d as usize).product();
        let head_dim = (*ks.last().unwrap_or(&0)).max(0) as u32;
        let tok_heads = (ks.get(1).copied().unwrap_or(1) as usize)
            * (ks.get(2).copied().unwrap_or(1) as usize);

        match mode {
            KvSlotCompression::Fp16 => {
                // Active footprint counts `(k_prerot, v_normed)` (`2` bytes/elem each)
                let bytes = (k_elems + v_elems) * 2;
                (
                    Self::Fp16 {
                        k_unrot: ku,
                        k_prerot: kp,
                        v_normed: vu,
                    },
                    bytes,
                )
            }
            KvSlotCompression::Int8 => {
                let (ku_i8, ku_sc) = quantize_per_token_i8(&ku);
                let (kp_i8, kp_sc) = quantize_per_token_i8(&kp);
                let (v_i8, v_sc) = quantize_per_token_i8(&vu);
                let bytes = (k_elems + v_elems) + tok_heads * 4;
                (
                    Self::Int8 {
                        k_unrot_i8: ku_i8,
                        k_unrot_scale: ku_sc,
                        k_prerot_i8: kp_i8,
                        k_prerot_scale: kp_sc,
                        v_i8,
                        v_scale: v_sc,
                    },
                    bytes,
                )
            }
            KvSlotCompression::Turbo4Asym if head_dim > 0 && head_dim.is_power_of_two() => {
                let params = Arc::clone(
                    turbo_cache
                        .entry(head_dim)
                        .or_insert_with(|| Arc::new(TurboQuantParams::new(head_dim, 0x517C_0A95))),
                );
                let (vp, vn, _) = quantize_v_turbo4(&vu, &params);
                mlxcel_core::eval(&vp);
                mlxcel_core::eval(&vn);
                let bytes = k_elems * 2 + (v_elems / 2) + tok_heads * 2;
                (
                    Self::Turbo4Asym {
                        k_unrot: ku,
                        k_prerot: kp,
                        v_packed: vp,
                        v_norms: vn,
                        params,
                    },
                    bytes,
                )
            }
            KvSlotCompression::Turbo4Sym if head_dim > 0 && head_dim.is_power_of_two() => {
                let params = Arc::clone(
                    turbo_cache
                        .entry(head_dim)
                        .or_insert_with(|| Arc::new(TurboQuantParams::new(head_dim, 0x517C_0A95))),
                );
                let (kup, kun) = quantize_k_turbo4(&ku, &params);
                let (kpp, kpn) = quantize_k_turbo4(&kp, &params);
                let (vp, vn, _) = quantize_v_turbo4(&vu, &params);
                mlxcel_core::eval(&kup);
                mlxcel_core::eval(&kun);
                mlxcel_core::eval(&kpp);
                mlxcel_core::eval(&kpn);
                mlxcel_core::eval(&vp);
                mlxcel_core::eval(&vn);
                // Active deployed single-slot footprint: 4-bit K (`k_elems / 2`) + 4-bit V (`v_elems / 2`) + FP16 norms (`4` bytes/tok-head)
                let bytes = (k_elems / 2) + (v_elems / 2) + tok_heads * 4;
                (
                    Self::Turbo4Sym {
                        k_unrot_packed: kup,
                        k_unrot_norms: kun,
                        k_prerot_packed: kpp,
                        k_prerot_norms: kpn,
                        v_packed: vp,
                        v_norms: vn,
                        params,
                    },
                    bytes,
                )
            }
            _ => {
                let (ku_i8, ku_sc) = quantize_per_token_i8(&ku);
                let (kp_i8, kp_sc) = quantize_per_token_i8(&kp);
                let (v_i8, v_sc) = quantize_per_token_i8(&vu);
                let bytes = (k_elems + v_elems) + tok_heads * 4;
                (
                    Self::Int8 {
                        k_unrot_i8: ku_i8,
                        k_unrot_scale: ku_sc,
                        k_prerot_i8: kp_i8,
                        k_prerot_scale: kp_sc,
                        v_i8,
                        v_scale: v_sc,
                    },
                    bytes,
                )
            }
        }
    }

    pub fn decode_prerotated(&self, out_dtype: i32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self {
            Self::Fp16 {
                k_prerot, v_normed, ..
            } => (
                mlxcel_core::astype(k_prerot, out_dtype),
                mlxcel_core::astype(v_normed, out_dtype),
            ),
            Self::Int8 {
                k_prerot_i8,
                k_prerot_scale,
                v_i8,
                v_scale,
                ..
            } => (
                dequantize_per_token_i8(k_prerot_i8, k_prerot_scale, out_dtype),
                dequantize_per_token_i8(v_i8, v_scale, out_dtype),
            ),
            Self::Turbo4Asym {
                k_prerot,
                v_packed,
                v_norms,
                params,
                ..
            } => {
                let vd = dequantize_v_turbo4(v_packed, v_norms, params);
                (
                    mlxcel_core::astype(k_prerot, out_dtype),
                    mlxcel_core::astype(&vd, out_dtype),
                )
            }
            Self::Turbo4Sym {
                k_prerot_packed,
                k_prerot_norms,
                v_packed,
                v_norms,
                params,
                ..
            } => {
                let kd = dequantize_k_turbo4(k_prerot_packed, k_prerot_norms, params);
                let vd = dequantize_v_turbo4(v_packed, v_norms, params);
                (
                    mlxcel_core::astype(&kd, out_dtype),
                    mlxcel_core::astype(&vd, out_dtype),
                )
            }
        }
    }

    pub fn decode_unrotated(&self, out_dtype: i32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self {
            Self::Fp16 {
                k_unrot, v_normed, ..
            } => (
                mlxcel_core::astype(k_unrot, out_dtype),
                mlxcel_core::astype(v_normed, out_dtype),
            ),
            Self::Int8 {
                k_unrot_i8,
                k_unrot_scale,
                v_i8,
                v_scale,
                ..
            } => (
                dequantize_per_token_i8(k_unrot_i8, k_unrot_scale, out_dtype),
                dequantize_per_token_i8(v_i8, v_scale, out_dtype),
            ),
            Self::Turbo4Asym {
                k_unrot,
                v_packed,
                v_norms,
                params,
                ..
            } => {
                let vd = dequantize_v_turbo4(v_packed, v_norms, params);
                (
                    mlxcel_core::astype(k_unrot, out_dtype),
                    mlxcel_core::astype(&vd, out_dtype),
                )
            }
            Self::Turbo4Sym {
                k_unrot_packed,
                k_unrot_norms,
                v_packed,
                v_norms,
                params,
                ..
            } => {
                let kd = dequantize_k_turbo4(k_unrot_packed, k_unrot_norms, params);
                let vd = dequantize_v_turbo4(v_packed, v_norms, params);
                (
                    mlxcel_core::astype(&kd, out_dtype),
                    mlxcel_core::astype(&vd, out_dtype),
                )
            }
        }
    }
}

/// Lazy on-demand disk/`mmap` loader for offloaded ABox ontology KV slots (`Method B`).
pub trait SlotMmapBacking: Send + Sync {
    fn load_layer_kv(&self, slot_idx: usize, layer_idx: usize) -> Option<CompressedLayerKv>;
    fn disk_bytes(&self) -> usize;
    fn page_in_stats(&self) -> (usize, f64);
}

pub enum ResolvedLayerKv<'a> {
    Borrowed(&'a CompressedLayerKv),
    Paged(CompressedLayerKv),
}

impl<'a> ResolvedLayerKv<'a> {
    #[inline]
    pub fn as_ref(&self) -> &CompressedLayerKv {
        match self {
            Self::Borrowed(r) => r,
            Self::Paged(owned) => owned,
        }
    }
}

/// One `<bos>`-calibrated external KV memory slot across selected active KV layers.
pub struct KvHubMemorySlot {
    pub fact_index: usize,
    pub anchor: String,
    pub mem_tokens: i32,
    /// Non-`<bos>` unit semantic context key `k_ctx ∈ R^H` captured at `gate_layer` (`L_embed`)
    /// for signed-sqrt `Key · Query` gating.
    pub context_key_unit: Vec<f32>,
    /// Optional compressed KV slab per layer `0..num_kv_layers`
    /// (`None` for frozen/skipped non-zone layers or disk-offloaded ABox slots!).
    pub per_layer_kv: Vec<Option<CompressedLayerKv>>,
    /// Optional POSIX `mmap` disk backing for Two-Tier TBox-RAM + ABox-Disk tiering.
    pub mmap_backing: Option<Arc<dyn SlotMmapBacking>>,
}

impl KvHubMemorySlot {
    #[inline]
    pub fn resolve_layer_kv(&self, layer_idx: usize) -> Option<ResolvedLayerKv<'_>> {
        if let Some(Some(comp)) = self.per_layer_kv.get(layer_idx) {
            return Some(ResolvedLayerKv::Borrowed(comp));
        }
        if let Some(ref backing) = self.mmap_backing
            && let Some(paged) = backing.load_layer_kv(self.fact_index, layer_idx)
        {
            return Some(ResolvedLayerKv::Paged(paged));
        }
        None
    }
}

pub(crate) const MASK_SUB_CORE: u8 = 1;
pub(crate) const MASK_SUB_PEAK: u8 = 2;
pub(crate) const MASK_CHAR_CORE: u8 = 4;
pub(crate) const MASK_CHAR_PEAK: u8 = 8;

#[derive(Debug, Clone, Copy, Default)]
pub struct SlotRecallThresholds {
    pub sub_core_total: f64,
    pub sub_peak_total: f64,
    pub char_core_total: f64,
    pub char_peak_total: f64,
}

pub struct SharedKvHubEngram {
    pub hasher: ThreeKeyPrimeHasher,
    pub multi_hasher: DeepSeekMultiHeadHasher,
    pub recall_config: EngramRecallConfig,
    pub key_index: HashMap<i64, Vec<(usize, f64, u8)>>,
    pub slot_thresholds: Vec<SlotRecallThresholds>,
    /// Optional virtual alias trigger -> physical KV slot mapping (`trigger_to_slot[trig_id] = slot_idx`).
    /// Empty in 1:1 single-anchor mode; populated in multi-alias `.ttl` ontology mode (`rdfs:label` / `skos:altLabel`).
    pub trigger_to_slot: Vec<usize>,
    /// Optional `owl:disjointWith` rival physical slot indices (`disjoint_peers[slot_idx]`).
    pub disjoint_peers: Vec<Vec<usize>>,
    pub outgoing_links: Vec<Vec<usize>>,
    pub slots: Vec<Option<KvHubMemorySlot>>,
    pub min_gate_prob: f32,
    pub num_kv_layers: usize,
    pub active_layers: Vec<usize>,
    pub gate_layer: usize,
    pub zone_policy: EngramZonePolicy,
}

/// Pure Qwen4 / DeepSeek External Residual Engram Layer (`[e_2 || e_3 || e_4] -> W_K/W_V -> Gate -> ShortConv`).
pub struct ResidualEngramLayerBlock {
    pub layer_idx: usize,
    pub hasher: ThreeKeyPrimeHasher,
    pub d_key: usize,
    pub hidden_size: usize,
    pub key_to_slot: HashMap<i64, usize>,
    pub slot_provenance: HashMap<usize, Vec<usize>>,
    pub table_with_zero: UniquePtr<MlxArray>,
    pub w_k_t: UniquePtr<MlxArray>,
    pub w_v_t: UniquePtr<MlxArray>,
    pub norm_key: UniquePtr<MlxArray>,
    pub norm_query: UniquePtr<MlxArray>,
    pub norm_conv: UniquePtr<MlxArray>,
    pub conv_taps: UniquePtr<MlxArray>,
}

pub struct ResidualGatedConvEngram {
    pub blocks: HashMap<usize, ResidualEngramLayerBlock>,
}

pub enum ExternalEngramSidecar {
    SharedKvHub(SharedKvHubEngram),
    ResidualGatedConv(ResidualGatedConvEngram),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalEngramCompileReport {
    pub backend: String,
    pub hook_layers: Vec<usize>,
    pub num_facts: usize,
    pub active_3key_entries: usize,
    pub steps_run: usize,
    pub compile_or_train_ms: f64,
    pub initial_loss: Option<f32>,
    pub final_loss: Option<f32>,
    pub approx_memory_kb: f64,
    #[serde(default)]
    pub recall_policy: String,
    #[serde(default)]
    pub vocab_compression_ratio: Option<f64>,
    #[serde(default)]
    pub transitive_hop_edges: usize,
    #[serde(default)]
    pub calibrated_gate_layer: Option<usize>,
    #[serde(default)]
    pub gate_mean_off_diag_cos: Option<f32>,
}

thread_local! {
    static ACTIVE_EXTERNAL_ENGRAM: RefCell<Option<Arc<ExternalEngramSidecar>>> = const { RefCell::new(None) };
    static TURN_TOKEN_STREAM: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
    static LATCHED_KV_SLOTS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static LATCHED_KV_HIT_POSITIONS: RefCell<HashMap<usize, Vec<usize>>> = RefCell::new(HashMap::new());
    static LATCHED_KV_HOP_PARENTS: RefCell<HashMap<usize, usize>> = RefCell::new(HashMap::new());
    static LATCHED_KV_GATE_VERIFIED: RefCell<bool> = const { RefCell::new(false) };
    static RESIDUAL_CONV_STATE: RefCell<HashMap<usize, UniquePtr<MlxArray>>> = RefCell::new(HashMap::new());
    static TRAIN_RESIDUAL_HOOK: RefCell<Option<TrainResidualHookCtx>> = const { RefCell::new(None) };
    static CANDIDATE_GATE_COLLECTOR: RefCell<Option<BTreeMap<usize, Vec<f32>>>> = const { RefCell::new(None) };
    static INKLING_GATE_CAPTURE_CTX: RefCell<Option<(i32, BTreeMap<usize, Vec<f32>>)>> = const { RefCell::new(None) };
}

/// Extract an L2-normalized mean float32 vector over `h_norm[:, start_tok..total_len, 0..h_dim]`.
pub fn extract_unit_gate_vector(
    h_norm: &MlxArray,
    start_tok: i32,
    total_len: i32,
    h_dim: i32,
) -> Vec<f32> {
    let st = start_tok.clamp(0, (total_len - 1).max(0));
    let span = mlxcel_core::slice(h_norm, &[0, st, 0], &[1, total_len.max(1), h_dim]);
    let hf = mlxcel_core::astype(&span, dtype::FLOAT32);
    let hm = mlxcel_core::mean_axis(&hf, 1, false);
    mlxcel_core::eval(&hm);
    let mut v = mlxcel_core::utils::array_to_vec_f32(&hm);
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    for x in &mut v {
        *x = ((*x as f64) / norm) as f32;
    }
    v
}

/// Record a candidate gate unit vector at `layer_or_visit` during `compile_zone_kv_engram_with_capturer`
/// so the compiler can automatically select the optimal entity-discriminating `L_gate*` layer!
pub fn record_candidate_gate_key(layer_or_visit: usize, unit_vec: Vec<f32>) {
    CANDIDATE_GATE_COLLECTOR.with(|cell| {
        if let Some(ref mut map) = *cell.borrow_mut()
            && !unit_vec.is_empty()
        {
            map.insert(layer_or_visit, unit_vec);
        }
    });
}

pub fn maybe_capture_inkling_visit_gate(visit_idx: usize, x_q: &MlxArray) {
    INKLING_GATE_CAPTURE_CTX.with(|cell| {
        if let Some((start_tok, ref mut map)) = *cell.borrow_mut() {
            let s = mlxcel_core::array_shape(x_q);
            if s.len() == 3 && s[0] == 1 && s[1] > 0 {
                let v = extract_unit_gate_vector(x_q, start_tok, s[1], s[2]);
                map.insert(visit_idx, v);
            }
        }
    });
}

pub fn with_inkling_visit_gate_capture<F: FnOnce()>(
    start_tok: i32,
    f: F,
) -> BTreeMap<usize, Vec<f32>> {
    INKLING_GATE_CAPTURE_CTX.with(|cell| {
        *cell.borrow_mut() = Some((start_tok, BTreeMap::new()));
    });
    f();
    INKLING_GATE_CAPTURE_CTX.with(|cell| {
        cell.borrow_mut()
            .take()
            .map(|(_, m)| m)
            .unwrap_or_default()
    })
}

pub(crate) struct TrainResidualHookCtx {
    pub(crate) theta_ptr: *const MlxArray,
    pub(crate) specs: Vec<TrainBlockLayout>,
    pub(crate) batch_slot_indices: HashMap<usize, UniquePtr<MlxArray>>,
    pub(crate) batch_size: i32,
    pub(crate) seq_len: i32,
}

#[derive(Clone)]
pub(crate) struct TrainBlockLayout {
    pub(crate) layer_idx: usize,
    pub(crate) num_slots: usize,
    pub(crate) d_key: usize,
    pub(crate) hidden_size: usize,
    pub(crate) off_table: i32,
    pub(crate) len_table: i32,
    pub(crate) off_wk: i32,
    pub(crate) len_wk: i32,
    pub(crate) off_wv: i32,
    pub(crate) len_wv: i32,
    pub(crate) off_nk: i32,
    pub(crate) off_nq: i32,
    pub(crate) off_nc: i32,
    pub(crate) off_conv: i32,
    pub(crate) len_conv: i32,
}

pub(crate) fn set_train_residual_hook(ctx: Option<TrainResidualHookCtx>) {
    TRAIN_RESIDUAL_HOOK.with(|cell| {
        *cell.borrow_mut() = ctx;
    });
}

pub fn mount_external_engram(sidecar: Option<Arc<ExternalEngramSidecar>>) {
    reset_external_engram_turn_state();
    ACTIVE_EXTERNAL_ENGRAM.with(|slot| {
        *slot.borrow_mut() = sidecar;
    });
}

pub fn reset_external_engram_turn_state() {
    TURN_TOKEN_STREAM.with(|s| s.borrow_mut().clear());
    LATCHED_KV_SLOTS.with(|s| s.borrow_mut().clear());
    LATCHED_KV_HIT_POSITIONS.with(|s| s.borrow_mut().clear());
    LATCHED_KV_HOP_PARENTS.with(|s| s.borrow_mut().clear());
    LATCHED_KV_GATE_VERIFIED.with(|g| *g.borrow_mut() = false);
    RESIDUAL_CONV_STATE.with(|s| s.borrow_mut().clear());
}

impl SharedKvHubEngram {
    /// Score and rank active memory slots matching `toks` using Dual-Channel Normalized Scoring
    /// + Peak-Specificity Core Necessity (`idf(k) >= 0.90 * max_idf`), returning
    /// `(latched_with_scores, hit_positions_per_slot, hop_parents)`.
    pub fn match_tokens_detailed(
        &self,
        toks: &[i32],
        exclude_slot: Option<usize>,
        allow_multihop: bool,
    ) -> (Vec<(usize, f64)>, HashMap<usize, Vec<usize>>, HashMap<usize, usize>) {
        let hits = self.multi_hasher.hash_query_tokens_with_positions(toks);
        // Per slot: collect `(key_id, eff_w, mask, pos)` so we score each candidate slot within
        // its best local contiguous entity window `[center - 8, center + 8]` (preventing distant
        // unrelated numbers such as `"solar flux index 112 ... Project Helios-90"` from stitching
        // `"112"` + `"Project Helios"` across a 30-token gap into `"Project Helios-112"`!).
        const SPAN_LOCALITY_RADIUS: usize = 8;
        let mut per_trig_events: HashMap<usize, Vec<(i64, f64, u8, usize)>> = HashMap::new();
        let mut trig_hit_positions: HashMap<usize, Vec<usize>> = HashMap::new();

        let resolve_phys = |trig_idx: usize| -> usize {
            self.trigger_to_slot
                .get(trig_idx)
                .copied()
                .unwrap_or(trig_idx)
        };

        for (k, _, pos) in hits {
            if let Some(entries) = self.key_index.get(&k) {
                for &(trig_idx, eff_w, mask) in entries {
                    let phys_slot = resolve_phys(trig_idx);
                    if Some(phys_slot) == exclude_slot {
                        continue;
                    }
                    if self.slots.get(phys_slot).and_then(|x| x.as_ref()).is_some() {
                        per_trig_events
                            .entry(trig_idx)
                            .or_default()
                            .push((k, eff_w, mask, pos));
                        let pos_vec = trig_hit_positions.entry(trig_idx).or_default();
                        if pos_vec.last().copied() != Some(pos) && pos_vec.len() < 32 {
                            pos_vec.push(pos);
                        }
                    }
                }
            }
        }

        let mut accum: HashMap<usize, [f64; 4]> = HashMap::with_capacity(per_trig_events.len());
        for (trig_idx, events) in per_trig_events {
            let mut centers: Vec<usize> = events.iter().map(|e| e.3).collect();
            centers.sort_unstable();
            centers.dedup();
            let mut best_acc = [0.0f64; 4];
            let mut best_sum = -1.0f64;
            let mut seen_local: HashSet<i64> = HashSet::new();
            for &c in &centers {
                let lo = c.saturating_sub(SPAN_LOCALITY_RADIUS);
                let hi = c + SPAN_LOCALITY_RADIUS;
                seen_local.clear();
                let mut cur = [0.0f64; 4];
                for &(k, eff_w, mask, pos) in &events {
                    if pos >= lo && pos <= hi && seen_local.insert(k) {
                        if (mask & MASK_SUB_CORE) != 0 {
                            cur[0] += eff_w;
                        }
                        if (mask & MASK_SUB_PEAK) != 0 {
                            cur[1] += eff_w;
                        }
                        if (mask & MASK_CHAR_CORE) != 0 {
                            cur[2] += eff_w;
                        }
                        if (mask & MASK_CHAR_PEAK) != 0 {
                            cur[3] += eff_w;
                        }
                    }
                }
                let tot = cur[0] + cur[1] + cur[2] + cur[3];
                if tot > best_sum {
                    best_sum = tot;
                    best_acc = cur;
                }
            }
            accum.insert(trig_idx, best_acc);
        }

        let use_idf = self.recall_config.idf_specificity_weighting;
        let use_char = self.recall_config.subword_boundary_char_shingles;

        // Disjunctive Multi-Alias Aggregation (`Theorem 10A`):
        // Each passing virtual alias trigger maps back to `phys_slot = resolve_phys(trig_idx)`,
        // retaining the maximum rank score across aliases with zero threshold dilution!
        let mut best_phys_score: HashMap<usize, f64> = HashMap::new();
        let mut hit_positions: HashMap<usize, Vec<usize>> = HashMap::new();

        for (trig_idx, [sub_h, sub_pk, ch_h, ch_pk]) in accum {
            let th = self.slot_thresholds.get(trig_idx).copied().unwrap_or_default();
            let trig_score_opt = if !use_idf && !use_char {
                let req = th.sub_core_total.max(1.0);
                if sub_h + 1e-9 >= req {
                    Some(sub_h)
                } else {
                    None
                }
            } else {
                let sub_ratio = if th.sub_core_total > 0.0 {
                    (sub_h / th.sub_core_total).min(1.25)
                } else {
                    0.0
                };
                let sub_peak_ok = !use_idf
                    || th.sub_peak_total <= 0.0
                    || (sub_pk + 1e-9) >= 0.65 * th.sub_peak_total;
                let sub_pass = th.sub_core_total > 0.0 && (sub_ratio + 1e-9) >= 0.72 && sub_peak_ok;

                let char_ratio = if use_char && th.char_core_total > 0.0 {
                    (ch_h / th.char_core_total).min(1.25)
                } else {
                    0.0
                };
                let char_peak_ok = !use_idf
                    || th.char_peak_total <= 0.0
                    || (ch_pk + 1e-9) >= 0.65 * th.char_peak_total;
                let char_pass =
                    use_char && th.char_core_total > 0.0 && (char_ratio + 1e-9) >= 0.72 && char_peak_ok;

                if sub_pass || char_pass {
                    let primary = (if char_pass { char_ratio } else { 0.0 })
                        .max(if sub_pass { sub_ratio } else { 0.0 });
                    let rank_score = primary
                        + 0.25 * (sub_ratio.min(1.0) + char_ratio.min(1.0))
                        + 1e-3 * (sub_h + ch_h).ln_1p();
                    Some(rank_score)
                } else {
                    None
                }
            };

            if let Some(sc) = trig_score_opt {
                let phys_slot = resolve_phys(trig_idx);
                let entry = best_phys_score.entry(phys_slot).or_insert(sc);
                if sc > *entry {
                    *entry = sc;
                }
                if let Some(t_pos) = trig_hit_positions.get(&trig_idx) {
                    let p_vec = hit_positions.entry(phys_slot).or_default();
                    for &p in t_pos {
                        if !p_vec.contains(&p) && p_vec.len() < 32 {
                            p_vec.push(p);
                        }
                    }
                    p_vec.sort_unstable();
                }
            }
        }

        let mut matched: Vec<(usize, f64)> = best_phys_score.into_iter().collect();

        matched.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let cap = self.recall_config.max_latched_slots.max(1);
        matched.truncate(cap);

        let mut hop_parents: HashMap<usize, usize> = HashMap::new();
        if allow_multihop
            && self.recall_config.transitive_multihop_closure
            && matched.len() < cap
            && !matched.is_empty()
        {
            let direct_snapshot = matched.clone();
            for (parent_idx, parent_sc) in direct_snapshot {
                if matched.len() >= cap {
                    break;
                }
                if let Some(links) = self.outgoing_links.get(parent_idx) {
                    for &target_idx in links {
                        if matched.len() >= cap {
                            break;
                        }
                        if Some(target_idx) == exclude_slot {
                            continue;
                        }
                        if self.slots.get(target_idx).and_then(|x| x.as_ref()).is_none() {
                            continue;
                        }
                        if !matched.iter().any(|&(idx, _)| idx == target_idx) {
                            matched.push((target_idx, parent_sc * 0.85));
                            hop_parents.insert(target_idx, parent_idx);
                            if let Some(p_pos) = hit_positions.get(&parent_idx).cloned() {
                                hit_positions.entry(target_idx).or_insert(p_pos);
                            }
                        }
                    }
                }
            }
        }

        (matched, hit_positions, hop_parents)
    }
}

#[inline]
pub fn is_external_engram_active() -> bool {
    let train_on = TRAIN_RESIDUAL_HOOK.with(|c| c.borrow().is_some());
    if train_on {
        return true;
    }
    ACTIVE_EXTERNAL_ENGRAM.with(|c| c.borrow().is_some())
}

#[inline]
pub fn is_external_engram_kv_active() -> bool {
    ACTIVE_EXTERNAL_ENGRAM.with(|c| {
        matches!(
            c.borrow().as_deref(),
            Some(ExternalEngramSidecar::SharedKvHub(_))
        )
    }) && LATCHED_KV_SLOTS.with(|ls| !ls.borrow().is_empty())
}

#[inline]
pub fn current_latched_kv_tokens() -> i32 {
    let sidecar = ACTIVE_EXTERNAL_ENGRAM.with(|c| c.borrow().clone());
    let Some(sidecar) = sidecar else {
        return 0;
    };
    let ExternalEngramSidecar::SharedKvHub(ref hub) = *sidecar else {
        return 0;
    };
    LATCHED_KV_SLOTS.with(|ls| {
        ls.borrow()
            .iter()
            .filter_map(|&idx| hub.slots.get(idx).and_then(|s| s.as_ref()))
            .map(|s| s.mem_tokens)
            .sum()
    })
}

pub fn observe_gemma4_forward_tokens(input_ids: &MlxArray) {
    let sidecar = ACTIVE_EXTERNAL_ENGRAM.with(|c| c.borrow().clone());
    let Some(sidecar) = sidecar else {
        return;
    };
    let shape = mlxcel_core::array_shape(input_ids);
    if shape.len() != 2 || shape[0] != 1 || shape[1] <= 0 {
        return;
    }
    let s = shape[1] as usize;
    let i32_arr = if mlxcel_core::array_dtype(input_ids) == dtype::INT32 {
        mlxcel_core::copy(input_ids)
    } else {
        mlxcel_core::astype(input_ids, dtype::INT32)
    };
    mlxcel_core::eval(&i32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&i32_arr);
    let mut toks = Vec::with_capacity(s);
    for c in raw.chunks_exact(4) {
        toks.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }

    if s > 1 {
        TURN_TOKEN_STREAM.with(|st| {
            let mut buf = st.borrow_mut();
            buf.clear();
            buf.extend_from_slice(&toks);
        });
        RESIDUAL_CONV_STATE.with(|cs| cs.borrow_mut().clear());
        LATCHED_KV_GATE_VERIFIED.with(|g| *g.borrow_mut() = false);

        if let ExternalEngramSidecar::SharedKvHub(ref hub) = *sidecar {
            let (matched, hit_pos, hop_parents) = hub.match_tokens_detailed(&toks, None, true);
            LATCHED_KV_HIT_POSITIONS.with(|hp| {
                *hp.borrow_mut() = hit_pos;
            });
            LATCHED_KV_HOP_PARENTS.with(|parents| {
                *parents.borrow_mut() = hop_parents;
            });
            LATCHED_KV_SLOTS.with(|ls| {
                *ls.borrow_mut() = matched.into_iter().map(|(idx, _)| idx).collect();
            });
        }
    } else if s == 1 {
        TURN_TOKEN_STREAM.with(|st| {
            st.borrow_mut().push(toks[0]);
        });
    }
}

/// Captured per-layer `(K_raw, R(-M) K, V_raw)` across selected active zone layers + `L_embed` context key.
pub struct CapturedZoneKv {
    pub mem_tokens: i32,
    pub context_key_unit: Vec<f32>,
    pub per_layer_kv: Vec<Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>, UniquePtr<MlxArray>)>>,
}

/// Pure-MLX float32 RoPE helper supporting negative offsets (`-M`) for universal non-Gemma models
/// (`Qwen3`, `Llama3`, `Qwen2`, `Kanana-2-O`, etc.).
pub fn pure_rope_half_rotate(
    x: &MlxArray,
    rope_dims: i32,
    rope_base: f32,
    rope_scale: f32,
    traditional: bool,
    offset: i32,
) -> UniquePtr<MlxArray> {
    let in_dtype = mlxcel_core::array_dtype(x);
    let shape = mlxcel_core::array_shape(x);
    let (b, h, l, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
    let rot_dims = (rope_dims / 2 * 2).clamp(0, head_dim);
    if rot_dims == 0 {
        return mlxcel_core::copy(x);
    }
    let half = rot_dims / 2;
    let inv_freqs: Vec<f32> = (0..half)
        .map(|i| rope_base.powf(-(2.0 * (i as f32)) / (rot_dims as f32)))
        .collect();
    let inv_arr = mlxcel_core::from_slice_f32(&inv_freqs, &[1, half]);
    let pos_vec: Vec<f32> = (0..l).map(|p| ((offset + p) as f32) * rope_scale).collect();
    let pos_arr = mlxcel_core::from_slice_f32(&pos_vec, &[l, 1]);
    let angles = mlxcel_core::reshape(&mlxcel_core::matmul(&pos_arr, &inv_arr), &[1, 1, l, half]);
    let cos_a = mlxcel_core::cos(&angles);
    let sin_a = mlxcel_core::sin(&angles);

    let xf = mlxcel_core::astype(x, dtype::FLOAT32);
    let x_rot_part = mlxcel_core::slice(&xf, &[0, 0, 0, 0], &[b, h, l, rot_dims]);
    let rotated = if traditional {
        let xr = mlxcel_core::reshape(&x_rot_part, &[b, h, l, half, 2]);
        let x0 = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(&xr, &[0, 0, 0, 0, 0], &[b, h, l, half, 1]),
            -1,
        );
        let x1 = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(&xr, &[0, 0, 0, 0, 1], &[b, h, l, half, 2]),
            -1,
        );
        let y0 = mlxcel_core::subtract(
            &mlxcel_core::multiply(&x0, &cos_a),
            &mlxcel_core::multiply(&x1, &sin_a),
        );
        let y1 = mlxcel_core::add(
            &mlxcel_core::multiply(&x0, &sin_a),
            &mlxcel_core::multiply(&x1, &cos_a),
        );
        let pair = mlxcel_core::stack_owned(&[y0, y1], -1);
        mlxcel_core::reshape(&pair, &[b, h, l, rot_dims])
    } else {
        let x1 = mlxcel_core::slice(&x_rot_part, &[0, 0, 0, 0], &[b, h, l, half]);
        let x2 = mlxcel_core::slice(&x_rot_part, &[0, 0, 0, half], &[b, h, l, rot_dims]);
        let y1 = mlxcel_core::subtract(
            &mlxcel_core::multiply(&x1, &cos_a),
            &mlxcel_core::multiply(&x2, &sin_a),
        );
        let y2 = mlxcel_core::add(
            &mlxcel_core::multiply(&x2, &cos_a),
            &mlxcel_core::multiply(&x1, &sin_a),
        );
        mlxcel_core::concatenate(&y1, &y2, -1)
    };

    let full = if rot_dims < head_dim {
        let tail = mlxcel_core::slice(&xf, &[0, 0, 0, rot_dims], &[b, h, l, head_dim]);
        mlxcel_core::concatenate(&rotated, &tail, -1)
    } else {
        rotated
    };
    mlxcel_core::astype(&full, in_dtype)
}

pub fn pure_rope_half_rotate_with_freqs(
    x: &MlxArray,
    rope_dims: i32,
    rope_scale: f32,
    offset: i32,
    freqs: &MlxArray,
) -> UniquePtr<MlxArray> {
    let in_dtype = mlxcel_core::array_dtype(x);
    let shape = mlxcel_core::array_shape(x);
    let (b, h, l, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
    let rot_dims = (rope_dims / 2 * 2).clamp(0, head_dim);
    if rot_dims == 0 {
        return mlxcel_core::copy(x);
    }
    let half = rot_dims / 2;
    let freqs_f32 = mlxcel_core::astype(freqs, dtype::FLOAT32);
    let inv_arr = mlxcel_core::reshape(&mlxcel_core::reciprocal(&freqs_f32), &[1, half]);
    let pos_vec: Vec<f32> = (0..l).map(|p| ((offset + p) as f32) * rope_scale).collect();
    let pos_arr = mlxcel_core::from_slice_f32(&pos_vec, &[l, 1]);
    let angles = mlxcel_core::reshape(&mlxcel_core::matmul(&pos_arr, &inv_arr), &[1, 1, l, half]);
    let cos_a = mlxcel_core::cos(&angles);
    let sin_a = mlxcel_core::sin(&angles);

    let xf = mlxcel_core::astype(x, dtype::FLOAT32);
    let x1 = mlxcel_core::slice(&xf, &[0, 0, 0, 0], &[b, h, l, half]);
    let x2 = mlxcel_core::slice(&xf, &[0, 0, 0, half], &[b, h, l, rot_dims]);
    let y1 = mlxcel_core::subtract(
        &mlxcel_core::multiply(&x1, &cos_a),
        &mlxcel_core::multiply(&x2, &sin_a),
    );
    let y2 = mlxcel_core::add(
        &mlxcel_core::multiply(&x2, &cos_a),
        &mlxcel_core::multiply(&x1, &sin_a),
    );
    let rotated = mlxcel_core::concatenate(&y1, &y2, -1);
    let full = if rot_dims < head_dim {
        let tail = mlxcel_core::slice(&xf, &[0, 0, 0, rot_dims], &[b, h, l, head_dim]);
        mlxcel_core::concatenate(&rotated, &tail, -1)
    } else {
        rotated
    };
    mlxcel_core::astype(&full, in_dtype)
}

#[inline]
pub fn current_layer_has_active_kv() -> bool {
    let Some((_, layer_idx, _, _)) = super::rank2_adapter::current_layer_visit_info() else {
        return false;
    };
    is_external_engram_kv_active_at_layer(layer_idx)
}

/// Prepend external `(R(-M) K_raw, V_raw)` onto `(keys, values)` ONLY at the selected active
/// zone layers (`L_embed` and/or `L_rerank`), checking the non-`<bos>` signed-sqrt `Key · Query`
/// context gate at `hub.gate_layer` (`L_embed`).
pub fn maybe_prepend_layer_kv_current(
    x_normed: &MlxArray,
    keys: UniquePtr<MlxArray>,
    values: UniquePtr<MlxArray>,
    rotate_neg_fn: &dyn Fn(&MlxArray, i32) -> UniquePtr<MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let Some((_, layer_idx, _, _)) = super::rank2_adapter::current_layer_visit_info() else {
        return (keys, values);
    };
    maybe_prepend_layer_kv_at_layer(layer_idx, x_normed, keys, values, true, rotate_neg_fn)
}

#[inline]
pub fn is_external_engram_kv_active_at_layer(layer_idx: usize) -> bool {
    if !LATCHED_KV_SLOTS.with(|ls| !ls.borrow().is_empty()) {
        return false;
    }
    ACTIVE_EXTERNAL_ENGRAM.with(|c| match c.borrow().as_deref() {
        Some(ExternalEngramSidecar::SharedKvHub(hub)) => hub.active_layers.contains(&layer_idx),
        _ => false,
    })
}

pub fn maybe_prepend_layer_kv_at_layer(
    layer_idx: usize,
    x_normed: &MlxArray,
    keys: UniquePtr<MlxArray>,
    values: UniquePtr<MlxArray>,
    drop_first_token_for_gate: bool,
    rotate_neg_fn: &dyn Fn(&MlxArray, i32) -> UniquePtr<MlxArray>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let sidecar = ACTIVE_EXTERNAL_ENGRAM.with(|c| c.borrow().clone());
    let Some(sidecar) = sidecar else {
        return (keys, values);
    };
    let ExternalEngramSidecar::SharedKvHub(ref hub) = *sidecar else {
        return (keys, values);
    };
    if layer_idx >= hub.num_kv_layers || !hub.active_layers.contains(&layer_idx) {
        return (keys, values);
    }

    let mut active_indices = LATCHED_KV_SLOTS.with(|ls| ls.borrow().clone());
    if active_indices.is_empty() {
        return (keys, values);
    }

    // Verify signed-sqrt `Key · Query` sigmoid context gate once per turn at `hub.gate_layer` (`L_embed`)!
    let already_verified = LATCHED_KV_GATE_VERIFIED.with(|g| *g.borrow());
    let x_shape = mlxcel_core::array_shape(x_normed);
    let min_tok_for_gate = if drop_first_token_for_gate { 2 } else { 1 };
    if !already_verified
        && layer_idx == hub.gate_layer
        && x_shape.len() == 3
        && x_shape[1] > min_tok_for_gate
    {
        LATCHED_KV_GATE_VERIFIED.with(|g| *g.borrow_mut() = true);
        if hub.min_gate_prob > 0.0 {
            let start_tok = if drop_first_token_for_gate { 1 } else { 0 };
            let seq_len = x_shape[1];
            let non_bos =
                mlxcel_core::slice(x_normed, &[0, start_tok, 0], &[1, seq_len, x_shape[2]]);
            let xf_non_bos = mlxcel_core::astype(&non_bos, dtype::FLOAT32);
            let q_mean = mlxcel_core::mean_axis(&xf_non_bos, 1, false);
            mlxcel_core::eval(&q_mean);
            let q_global = mlxcel_core::utils::array_to_vec_f32(&q_mean);
            let h_sqrt = (q_global.len() as f64).sqrt();

            let eval_gate_prob = |key_unit: &[f32], q_vec: &[f32]| -> f32 {
                if key_unit.len() != q_vec.len() || q_vec.is_empty() {
                    return 1.0;
                }
                let q_norm = q_vec
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                let cos: f64 = key_unit
                    .iter()
                    .zip(q_vec.iter())
                    .map(|(&k, &q)| (k as f64) * ((q as f64) / q_norm))
                    .sum();
                let s = cos * h_sqrt * 0.25;
                let signed_sqrt = s / (s * s + 1e-4).powf(0.25);
                (1.0 / (1.0 + (-signed_sqrt).exp())) as f32
            };

            let hit_map = LATCHED_KV_HIT_POSITIONS.with(|hp| hp.borrow().clone());
            let hop_parents = LATCHED_KV_HOP_PARENTS.with(|hp| hp.borrow().clone());

            // Precompute DeepSeek / Qwen4 local ShortConv-smoothed query vectors around each slot's hit token window!
            let mut slot_gate_probs: HashMap<usize, f32> = HashMap::new();
            for &slot_idx in &active_indices {
                let Some(Some(slot)) = hub.slots.get(slot_idx) else {
                    continue;
                };
                let mut best_prob = eval_gate_prob(&slot.context_key_unit, &q_global);
                if hub.recall_config.local_shortconv_context_gate
                    && let Some(positions) = hit_map.get(&slot_idx)
                    && !positions.is_empty()
                {
                    let mut win_indices: Vec<i32> = Vec::new();
                    let min_p = start_tok as usize;
                    let max_p = (seq_len as usize).saturating_sub(1);
                    for &p in positions {
                        let lo = p.saturating_sub(4).max(min_p);
                        let hi = (p + 8).min(max_p);
                        for idx in lo..=hi {
                            let idx_i32 = idx as i32;
                            if !win_indices.contains(&idx_i32) {
                                win_indices.push(idx_i32);
                            }
                        }
                    }
                    if !win_indices.is_empty() {
                        let idx_arr =
                            mlxcel_core::from_slice_i32(&win_indices, &[win_indices.len() as i32]);
                        let xf_all = mlxcel_core::astype(x_normed, dtype::FLOAT32);
                        let local_slice = mlxcel_core::take(&xf_all, &idx_arr, 1);
                        let q_loc_arr = mlxcel_core::mean_axis(&local_slice, 1, false);
                        mlxcel_core::eval(&q_loc_arr);
                        let q_local = mlxcel_core::utils::array_to_vec_f32(&q_loc_arr);
                        let loc_prob = eval_gate_prob(&slot.context_key_unit, &q_local);
                        if loc_prob > best_prob {
                            best_prob = loc_prob;
                        }
                    }
                }
                slot_gate_probs.insert(slot_idx, best_prob);
            }

            // OWL `owl:disjointWith` Contrastive Half-Space Disambiguation (`Theorem 10C`):
            // When two mutually disjoint ontology entities share a homonymous alias (`"Mercury-7"`,
            // `"Atlas-3"`), compare their global contextual cosines `<k_i - k_j, q_global>` (which
            // algebraically cancels both the shared homonym token embedding and the anisotropic cone!)
            // and prune the losing disjoint branch along with its transitive TBox children, then
            // promote any un-latched TBox/ABox `outgoing_links` of surviving winners up to `cap`.
            let mut disjoint_rejected: HashSet<usize> = HashSet::new();
            if !hub.disjoint_peers.is_empty() && active_indices.len() >= 2 {
                let mut global_cos: HashMap<usize, f64> = HashMap::new();
                let qg_norm = q_global
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                for &idx in &active_indices {
                    if let Some(Some(slot)) = hub.slots.get(idx)
                        && slot.context_key_unit.len() == q_global.len()
                    {
                        let c: f64 = slot
                            .context_key_unit
                            .iter()
                            .zip(q_global.iter())
                            .map(|(&k, &q)| (k as f64) * ((q as f64) / qg_norm))
                            .sum();
                        global_cos.insert(idx, c);
                    }
                }
                for &idx_a in &active_indices {
                    if hop_parents.contains_key(&idx_a) {
                        continue;
                    }
                    if let Some(peers) = hub.disjoint_peers.get(idx_a) {
                        let ca = global_cos.get(&idx_a).copied().unwrap_or(-1.0);
                        for &idx_b in peers {
                            if active_indices.contains(&idx_b) && !hop_parents.contains_key(&idx_b) {
                                let cb = global_cos.get(&idx_b).copied().unwrap_or(-1.0);
                                if cb > ca + 1e-7 || ((cb - ca).abs() <= 1e-7 && idx_b < idx_a) {
                                    disjoint_rejected.insert(idx_a);
                                }
                            }
                        }
                    }
                }
            }

            active_indices.retain(|&slot_idx| {
                if disjoint_rejected.contains(&slot_idx) {
                    return false;
                }
                if let Some(&parent_idx) = hop_parents.get(&slot_idx)
                    && disjoint_rejected.contains(&parent_idx)
                {
                    return false;
                }
                let Some(Some(_)) = hub.slots.get(slot_idx) else {
                    return false;
                };
                let direct_prob = slot_gate_probs.get(&slot_idx).copied().unwrap_or(0.0);
                if direct_prob >= hub.min_gate_prob {
                    return true;
                }
                // Transitive Hop-2 slot co-latched by a verified Hop-1 parent slot inherits parent passage
                if hub.recall_config.transitive_multihop_closure
                    && let Some(&parent_idx) = hop_parents.get(&slot_idx)
                    && !disjoint_rejected.contains(&parent_idx)
                    && slot_gate_probs.get(&parent_idx).copied().unwrap_or(0.0) >= hub.min_gate_prob
                {
                    return true;
                }
                false
            });

            if !disjoint_rejected.is_empty() && hub.recall_config.transitive_multihop_closure {
                let cap = hub.recall_config.max_latched_slots.max(1);
                let survivors = active_indices.clone();
                for &surv_idx in &survivors {
                    if active_indices.len() >= cap {
                        break;
                    }
                    if hop_parents.contains_key(&surv_idx) {
                        continue;
                    }
                    if let Some(links) = hub.outgoing_links.get(surv_idx) {
                        for &target_idx in links {
                            if active_indices.len() >= cap {
                                break;
                            }
                            if hub.slots.get(target_idx).and_then(|s| s.as_ref()).is_some()
                                && !active_indices.contains(&target_idx)
                                && !disjoint_rejected.contains(&target_idx)
                            {
                                active_indices.push(target_idx);
                            }
                        }
                    }
                }
            }

            LATCHED_KV_SLOTS.with(|ls| {
                *ls.borrow_mut() = active_indices.clone();
            });
            if active_indices.is_empty() {
                return (keys, values);
            }
        }
    }

    let kv_dtype = mlxcel_core::array_dtype(&keys);
    if active_indices.len() == 1 {
        let Some(Some(slot)) = hub.slots.get(active_indices[0]) else {
            return (keys, values);
        };
        let Some(resolved_kv) = slot.resolve_layer_kv(layer_idx) else {
            return (keys, values);
        };
        let (k_c, v_c) = resolved_kv.as_ref().decode_prerotated(kv_dtype);
        return (
            mlxcel_core::concatenate(&k_c, &keys, 2),
            mlxcel_core::concatenate(&v_c, &values, 2),
        );
    }

    let total_m: i32 = active_indices
        .iter()
        .filter_map(|&idx| hub.slots.get(idx).and_then(|s| s.as_ref()))
        .map(|s| s.mem_tokens)
        .sum();
    let mut cur_neg_offset = -total_m;
    let mut k_cat: Option<UniquePtr<MlxArray>> = None;
    let mut v_cat: Option<UniquePtr<MlxArray>> = None;
    for &idx in &active_indices {
        let Some(Some(slot)) = hub.slots.get(idx) else {
            continue;
        };
        let Some(resolved_kv) = slot.resolve_layer_kv(layer_idx) else {
            continue;
        };
        let (k_raw, v_c) = resolved_kv.as_ref().decode_unrotated(kv_dtype);
        let k_rot = mlxcel_core::astype(&rotate_neg_fn(&k_raw, cur_neg_offset), kv_dtype);
        cur_neg_offset += slot.mem_tokens;
        k_cat = Some(match k_cat {
            None => k_rot,
            Some(acc) => mlxcel_core::concatenate(&acc, &k_rot, 2),
        });
        v_cat = Some(match v_cat {
            None => v_c,
            Some(acc) => mlxcel_core::concatenate(&acc, &v_c, 2),
        });
    }
    match (k_cat, v_cat) {
        (Some(kp), Some(vp)) => (
            mlxcel_core::concatenate(&kp, &keys, 2),
            mlxcel_core::concatenate(&vp, &values, 2),
        ),
        _ => (keys, values),
    }
}

// ── Pure-MLX Qwen4 / DeepSeek Residual Engram Primitives ──

fn pure_rms_norm(x: &MlxArray, weight: &MlxArray, eps: f32) -> UniquePtr<MlxArray> {
    let in_dtype = mlxcel_core::array_dtype(x);
    let xf = mlxcel_core::astype(x, dtype::FLOAT32);
    let mean_sq = mlxcel_core::mean_axis(&mlxcel_core::square(&xf), -1, true);
    // Notice `eps` MUST be large enough (`1e-5`, NOT `1e-6` on all-zero vectors where `d/du rsqrt(0 + eps) = -0.5 * eps^{-1.5}`!)
    let eps_arr = mlxcel_core::full_f32(&[1], eps.max(1e-4), dtype::FLOAT32);
    let inv = mlxcel_core::rsqrt(&mlxcel_core::add(&mean_sq, &eps_arr));
    let wf = mlxcel_core::astype(weight, dtype::FLOAT32);
    let out = mlxcel_core::multiply(&mlxcel_core::multiply(&xf, &inv), &wf);
    mlxcel_core::astype(&out, in_dtype)
}

#[allow(clippy::too_many_arguments)]
fn eval_qwen_deepseek_engram_math(
    e_f32: &MlxArray,
    hidden: &MlxArray,
    w_k_t: &MlxArray,
    w_v_t: &MlxArray,
    norm_k: &MlxArray,
    norm_q: &MlxArray,
    norm_c: &MlxArray,
    conv_taps: &MlxArray,
    prev_conv_tail: Option<&MlxArray>,
    record_conv_layer: Option<usize>,
) -> UniquePtr<MlxArray> {
    let out_dtype = mlxcel_core::array_dtype(hidden);
    let h_shape = mlxcel_core::array_shape(hidden);
    let (b, l, h_dim) = (h_shape[0], h_shape[1], h_shape[2]);
    let hf = mlxcel_core::astype(hidden, dtype::FLOAT32);

    let k_proj = mlxcel_core::matmul(e_f32, w_k_t);
    let v_proj = mlxcel_core::matmul(e_f32, w_v_t);
    let k = pure_rms_norm(&k_proj, norm_k, 1e-6);
    let q = pure_rms_norm(&hf, norm_q, 1e-6);

    let dot = mlxcel_core::sum_axis(&mlxcel_core::multiply(&k, &q), -1, true);
    let s = mlxcel_core::multiply_scalar(&dot, 1.0 / (h_dim as f32).sqrt());
    // Smooth C^infty signed-sqrt `s / (s^2 + 1e-4)^{1/4}`: matches `sign(s)*sqrt(|s|)` away from 0
    // while keeping finite derivative (`10.0`) at `s = 0` so MLX VJP never hits `0 * inf = NaN`!
    let eps_sq = mlxcel_core::full_f32(&[1], 1e-4, dtype::FLOAT32);
    let s2_eps = mlxcel_core::add(&mlxcel_core::square(&s), &eps_sq);
    let inv_fourth = mlxcel_core::rsqrt(&mlxcel_core::sqrt(&s2_eps));
    let signed_sqrt = mlxcel_core::multiply(&s, &inv_fourth);
    let gate = mlxcel_core::sigmoid(&signed_sqrt);
    let u = mlxcel_core::multiply(&gate, &v_proj);

    let u_norm = pure_rms_norm(&u, norm_c, 1e-6);
    let pad = match prev_conv_tail {
        Some(tail) => mlxcel_core::copy(tail),
        None => mlxcel_core::zeros(&[b, 3, h_dim], dtype::FLOAT32),
    };
    let padded = mlxcel_core::concatenate(&pad, &u_norm, 1);
    if let Some(layer_id) = record_conv_layer {
        let total_len = 3 + l;
        let next_tail =
            mlxcel_core::slice(&padded, &[0, total_len - 3, 0], &[b, total_len, h_dim]);
        mlxcel_core::eval(&next_tail);
        RESIDUAL_CONV_STATE.with(|cs| {
            cs.borrow_mut().insert(layer_id, next_tail);
        });
    }

    let mut conv_acc: Option<UniquePtr<MlxArray>> = None;
    for tap in 0..4i32 {
        let start = 3 - tap;
        let window = mlxcel_core::slice(&padded, &[0, start, 0], &[b, start + l, h_dim]);
        let tap_w = mlxcel_core::reshape(
            &mlxcel_core::slice(conv_taps, &[tap, 0], &[tap + 1, h_dim]),
            &[1, 1, h_dim],
        );
        let term = mlxcel_core::multiply(&window, &tap_w);
        conv_acc = Some(match conv_acc {
            None => term,
            Some(acc) => mlxcel_core::add(&acc, &term),
        });
    }
    let conv_raw = conv_acc.unwrap();
    let conv_silu = mlxcel_core::multiply(&conv_raw, &mlxcel_core::sigmoid(&conv_raw));
    let delta = mlxcel_core::add(&u, &conv_silu);
    mlxcel_core::astype(&delta, out_dtype)
}

pub fn maybe_apply_residual_hook(layer_idx: usize, h: &MlxArray) -> Option<UniquePtr<MlxArray>> {
    let train_delta = TRAIN_RESIDUAL_HOOK.with(|cell| -> Option<UniquePtr<MlxArray>> {
        let borrow = cell.borrow();
        let ctx = borrow.as_ref()?;
        let layout = ctx.specs.iter().find(|s| s.layer_idx == layer_idx)?;
        let slot_idx_arr = ctx.batch_slot_indices.get(&layer_idx)?;
        let theta = unsafe { &*ctx.theta_ptr };

        let d_k = layout.d_key as i32;
        let d_e = 3 * d_k;
        let h_dim = layout.hidden_size as i32;

        let active_rows = mlxcel_core::reshape(
            &mlxcel_core::slice(
                theta,
                &[layout.off_table],
                &[layout.off_table + layout.len_table],
            ),
            &[layout.num_slots as i32, d_k],
        );
        let zero_row = mlxcel_core::zeros(&[1, d_k], dtype::FLOAT32);
        let full_table = mlxcel_core::concatenate(&zero_row, &active_rows, 0);

        let gathered = mlxcel_core::take(&full_table, slot_idx_arr, 0);
        let e_3key = mlxcel_core::reshape(&gathered, &[ctx.batch_size, ctx.seq_len, d_e]);

        let w_k_t = mlxcel_core::reshape(
            &mlxcel_core::slice(theta, &[layout.off_wk], &[layout.off_wk + layout.len_wk]),
            &[d_e, h_dim],
        );
        let w_v_t = mlxcel_core::reshape(
            &mlxcel_core::slice(theta, &[layout.off_wv], &[layout.off_wv + layout.len_wv]),
            &[d_e, h_dim],
        );
        let norm_k = mlxcel_core::slice(theta, &[layout.off_nk], &[layout.off_nk + h_dim]);
        let norm_q = mlxcel_core::slice(theta, &[layout.off_nq], &[layout.off_nq + h_dim]);
        let norm_c = mlxcel_core::slice(theta, &[layout.off_nc], &[layout.off_nc + h_dim]);
        let conv_taps = mlxcel_core::reshape(
            &mlxcel_core::slice(
                theta,
                &[layout.off_conv],
                &[layout.off_conv + layout.len_conv],
            ),
            &[4, h_dim],
        );

        let delta = eval_qwen_deepseek_engram_math(
            &e_3key, h, &w_k_t, &w_v_t, &norm_k, &norm_q, &norm_c, &conv_taps, None, None,
        );
        Some(mlxcel_core::add(h, &delta))
    });
    if train_delta.is_some() {
        return train_delta;
    }

    let sidecar = ACTIVE_EXTERNAL_ENGRAM.with(|c| c.borrow().clone())?;
    let ExternalEngramSidecar::ResidualGatedConv(ref rgc) = *sidecar else {
        return None;
    };
    let block = rgc.blocks.get(&layer_idx)?;
    let shape = mlxcel_core::array_shape(h);
    if shape.len() != 3 || shape[0] != 1 {
        return None;
    }
    let s = shape[1] as usize;
    let stream_hashes = TURN_TOKEN_STREAM.with(|st| {
        let toks = st.borrow();
        if toks.is_empty() {
            Vec::new()
        } else {
            block.hasher.hash_tokens(&toks)
        }
    });
    if stream_hashes.len() < s {
        return None;
    }
    let slice_hashes = &stream_hashes[stream_hashes.len() - s..];
    let mut flat_slots = Vec::with_capacity(s * 3);
    let mut any_hit = false;
    for keys in slice_hashes {
        for k in keys {
            let slot = block.key_to_slot.get(k).copied().unwrap_or(0);
            if slot != 0 {
                any_hit = true;
            }
            flat_slots.push(slot as i32);
        }
    }
    let has_prev_conv =
        s == 1 && RESIDUAL_CONV_STATE.with(|cs| cs.borrow().contains_key(&layer_idx));
    if !any_hit && !has_prev_conv {
        return None;
    }

    let slot_arr = mlxcel_core::from_slice_i32(&flat_slots, &[(s * 3) as i32]);
    let gathered = mlxcel_core::take(&block.table_with_zero, &slot_arr, 0);
    let e_3key =
        mlxcel_core::reshape(&gathered, &[1, s as i32, (3 * block.d_key) as i32]);
    let prev_tail = if s == 1 {
        RESIDUAL_CONV_STATE.with(|cs| cs.borrow().get(&layer_idx).map(|a| mlxcel_core::copy(a)))
    } else {
        None
    };
    let delta = eval_qwen_deepseek_engram_math(
        &e_3key,
        h,
        &block.w_k_t,
        &block.w_v_t,
        &block.norm_key,
        &block.norm_query,
        &block.norm_conv,
        &block.conv_taps,
        prev_tail.as_deref(),
        Some(layer_idx),
    );
    Some(mlxcel_core::add(h, &delta))
}

pub(crate) fn detect_boundary_tokens(tokenizer: &MlxcelTokenizer) -> Vec<i32> {
    let mut out = vec![1i32, 2, 106, 107];
    for special in [
        "<turn|>",
        "<|turn>",
        "<|channel>",
        "<channel|>",
        "<eos>",
        "<bos>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|eot_id|>",
        "<think>",
        "</think>",
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|end_message|>",
    ] {
        if let Ok(ids) = tokenizer.encode(special, false)
            && ids.len() == 1
        {
            let id = ids[0] as i32;
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}

/// Tokenize an anchor phrase across common BPE boundary contexts (start-of-line, space-prefixed,
/// and punctuation-suffixed `'s`, `.`, `?`, `,` where SentencePiece/BPE merges trailing punctuation
/// into the last subword token), returning `(spans, core_min_votes)`.
pub(crate) fn anchor_clean_spans_with_core_votes(
    tokenizer: &MlxcelTokenizer,
    hasher: &ThreeKeyPrimeHasher,
    anchor: &str,
) -> (Vec<Vec<i32>>, u32) {
    let mut spans = Vec::new();
    let mut core_min_votes = u32::MAX;
    let trimmed = anchor.trim();

    let push_ctx = |ctx_prefix: &str,
                    surface: &str,
                    is_core: bool,
                    spans: &mut Vec<Vec<i32>>,
                    core_min: &mut u32| {
        let p_len = tokenizer
            .encode(ctx_prefix, false)
            .map(|v| v.len())
            .unwrap_or(0);
        if let Ok(full) = tokenizer.encode(&format!("{ctx_prefix}{surface}"), false)
            && full.len() > p_len
        {
            let span: Vec<i32> = full[p_len..].iter().map(|&t| t as i32).collect();
            if !span.is_empty() {
                if is_core {
                    let mut seen = HashSet::new();
                    let mut v = 0u32;
                    for (k, w) in hasher.hash_internal_anchor_span(&span) {
                        if seen.insert(k) {
                            v += w;
                        }
                    }
                    if v > 0 {
                        *core_min = (*core_min).min(v);
                    }
                }
                if !spans.contains(&span) {
                    spans.push(span);
                }
            }
        }
    };

    // Core clean variants (start-of-line + space-prefixed)
    push_ctx("User:\n", trimmed, true, &mut spans, &mut core_min_votes);
    push_ctx("User:\nAbout", &format!(" {trimmed}"), true, &mut spans, &mut core_min_votes);

    // When DeepSeek Canonical Token Compression is active, also enroll lowercase & uppercase BPE splits
    // (as non-core expansion spans so `core_min_votes` reflects a single clean occurrence) so multi-token
    // casing re-segmentations hit subword multi-heads directly as well!
    if hasher.canonical_map.is_some() {
        let lower = trimmed.to_lowercase();
        if lower != trimmed {
            push_ctx("User:\n", &lower, false, &mut spans, &mut core_min_votes);
            push_ctx("User:\nAbout", &format!(" {lower}"), false, &mut spans, &mut core_min_votes);
        }
        let upper = trimmed.to_uppercase();
        if upper != trimmed && upper != lower {
            push_ctx("User:\n", &upper, false, &mut spans, &mut core_min_votes);
            push_ctx("User:\nAbout", &format!(" {upper}"), false, &mut spans, &mut core_min_votes);
        }
    }

    // BPE trailing-punctuation merge variants (e.g. `"Project Helios-9's"`, `"zyx_mesh_connect()."`)
    let base_suffixes: &[&str] = if hasher.canonical_map.is_some() {
        &[
            "'s", ".", "?", ",", ":", "의", "은", "는", "이", "가", "에서", "으로", "만", "도",
        ]
    } else {
        &["'s", ".", "?", ",", ":", "의", "은", "는", "이", "가"]
    };
    for suffix in base_suffixes {
        let surf_start = format!("{trimmed}{suffix}");
        let surf_mid = format!(" {trimmed}{suffix}");
        push_ctx("User:\n", &surf_start, false, &mut spans, &mut core_min_votes);
        push_ctx("User:\nAbout", &surf_mid, false, &mut spans, &mut core_min_votes);
    }

    let req = if core_min_votes == u32::MAX {
        1
    } else {
        core_min_votes.max(1)
    };
    (spans, req)
}

pub(crate) fn anchor_clean_spans(tokenizer: &MlxcelTokenizer, anchor: &str) -> Vec<Vec<i32>> {
    let boundary = detect_boundary_tokens(tokenizer);
    let cmap = CanonicalTokenMap::from_tokenizer(tokenizer, &boundary);
    let dummy = ThreeKeyPrimeHasher::new_with_canonical(0x517C_C1B7_2722_0A95, 0, boundary, Some(cmap));
    anchor_clean_spans_with_core_votes(tokenizer, &dummy, anchor).0
}

/// Compile a **0-Backprop 3-Key External KV Memory Sidecar** (`0` gradient steps) on `Gemma4Wrapper`
/// across all KV-owning layers (`EngramZonePolicy::AllKvLayers`).
pub fn compile_shared_kv_hub_engram(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    min_gate_prob: f32,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    compile_gemma4_zone_kv_engram(
        wrapper,
        tokenizer,
        facts,
        EngramZonePolicy::AllKvLayers,
        min_gate_prob,
    )
}

/// Compile a **0-Backprop 3-Key External Zone-Selective KV Memory Sidecar** (`0` gradient steps!)
/// on `Gemma4Wrapper` under `zone_policy` (`EmbedZoneOnly`, `RerankZoneOnly`, `DualEmbedAndRerank`,
/// or `AllKvLayers`) with FP16 slabs.
pub fn compile_gemma4_zone_kv_engram(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    zone_policy: EngramZonePolicy,
    min_gate_prob: f32,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    compile_gemma4_zone_kv_engram_compressed(
        wrapper,
        tokenizer,
        facts,
        zone_policy,
        KvSlotCompression::Fp16,
        min_gate_prob,
    )
}

pub fn compile_gemma4_zone_kv_engram_compressed(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    zone_policy: EngramZonePolicy,
    compression: KvSlotCompression,
    min_gate_prob: f32,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    compile_gemma4_zone_kv_engram_with_recall_config(
        wrapper,
        tokenizer,
        facts,
        zone_policy,
        compression,
        min_gate_prob,
        EngramRecallConfig::default(),
    )
}

pub fn compile_gemma4_zone_kv_engram_with_recall_config(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    zone_policy: EngramZonePolicy,
    compression: KvSlotCompression,
    min_gate_prob: f32,
    recall_config: EngramRecallConfig,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    let t0 = Instant::now();
    let text_model = wrapper.inner_text_model();
    let total_layers = text_model.config.num_hidden_layers;
    let first_shared = text_model.config.first_kv_shared_layer_idx();
    let num_kv_layers = if first_shared > 0 {
        first_shared
    } else {
        total_layers
    };
    let (active_layers, gate_layer) = zone_policy.resolve_layers(total_layers, num_kv_layers);
    let act_clone = active_layers.clone();

    compile_zone_kv_engram_with_capturer(
        tokenizer,
        facts,
        zone_policy,
        compression,
        min_gate_prob,
        recall_config,
        num_kv_layers,
        active_layers,
        gate_layer,
        true,
        t0,
        |note_text| {
            let mut note_ids: Vec<i32> = tokenizer
                .encode(note_text, false)?
                .into_iter()
                .map(|t| t as i32)
                .collect();
            if note_ids.first() != Some(&2) {
                note_ids.insert(0, 2);
            }
            let note_arr = mlxcel_core::from_slice_i32(&note_ids, &[1, note_ids.len() as i32]);
            let cap = text_model.capture_selected_kv_layers_unrotated(&note_arr, &act_clone, gate_layer);
            Ok(CapturedZoneKv {
                mem_tokens: cap.mem_tokens,
                context_key_unit: cap.context_key_unit,
                per_layer_kv: cap.per_layer_kv,
            })
        },
    )
}

/// Universal **Cross-Architecture 0-Backprop 3-Key External Zone-Selective Engram Compiler**!
/// Works across `LoadedModel::Gemma4`, `Gemma4VLM`, `Gemma4Unified`, `Qwen3`, `Llama`, `Qwen2`,
/// and `Kanana2O` with the exact same `ThreeKeyPrimeHasher` + `EngramZonePolicy` (`L_embed` / `L_rerank`)!
pub fn compile_universal_zone_kv_engram(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    zone_policy: EngramZonePolicy,
    min_gate_prob: f32,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    compile_universal_zone_kv_engram_compressed(
        model,
        tokenizer,
        facts,
        zone_policy,
        KvSlotCompression::Fp16,
        min_gate_prob,
    )
}

pub fn compile_universal_zone_kv_engram_compressed(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    zone_policy: EngramZonePolicy,
    compression: KvSlotCompression,
    min_gate_prob: f32,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    compile_universal_zone_kv_engram_with_recall_config(
        model,
        tokenizer,
        facts,
        zone_policy,
        compression,
        min_gate_prob,
        EngramRecallConfig::default(),
    )
}

pub fn compile_universal_zone_kv_engram_with_recall_config(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    zone_policy: EngramZonePolicy,
    compression: KvSlotCompression,
    min_gate_prob: f32,
    recall_config: EngramRecallConfig,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    if let Some(g4) = super::gemma4_ngram_ple::extract_gemma4_wrapper(model) {
        return compile_gemma4_zone_kv_engram_with_recall_config(
            g4,
            tokenizer,
            facts,
            zone_policy,
            compression,
            min_gate_prob,
            recall_config,
        );
    }
    let t0 = Instant::now();
    match model {
        LoadedModel::Qwen3(q3) => {
            let total_layers = q3.layers.len();
            let (active_layers, gate_layer) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let act_clone = active_layers.clone();
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(q3.capture_selected_kv_layers_unrotated(
                        &arr, &act_clone, gate_layer, false,
                    ))
                },
            )
        }
        LoadedModel::Llama(l3) => {
            let total_layers = l3.layers.len();
            let (active_layers, gate_layer) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let act_clone = active_layers.clone();
            let bos_opt = tokenizer
                .encode("<|begin_of_text|>", false)
                .ok()
                .filter(|v| v.len() == 1)
                .map(|v| v[0] as i32);
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                bos_opt.is_some(),
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let drop_first = if let Some(bos) = bos_opt {
                        if ids.first() != Some(&bos) {
                            ids.insert(0, bos);
                        }
                        true
                    } else {
                        false
                    };
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(l3.capture_selected_kv_layers_unrotated(
                        &arr,
                        &act_clone,
                        gate_layer,
                        drop_first,
                    ))
                },
            )
        }
        LoadedModel::Qwen2(q2) => {
            let total_layers = q2.layers.len();
            let (active_layers, gate_layer) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let act_clone = active_layers.clone();
            let sink_opt = ["<|im_start|>", "<|endoftext|>"]
                .into_iter()
                .find_map(|tok| {
                    tokenizer
                        .encode(tok, false)
                        .ok()
                        .filter(|v| v.len() == 1)
                        .map(|v| v[0] as i32)
                });
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let drop_first = if let Some(sink) = sink_opt {
                        if ids.first() != Some(&sink) {
                            ids.insert(0, sink);
                        }
                        true
                    } else {
                        false
                    };
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(q2.capture_selected_kv_layers_unrotated(
                        &arr, &act_clone, gate_layer, drop_first,
                    ))
                },
            )
        }
        LoadedModel::Qwen35(q35) => {
            let total_layers = q35.num_physical_layers();
            let full_layers = q35.full_attention_layer_indices();
            if full_layers.is_empty() {
                bail!("Qwen35 checkpoint has zero full_attention layers for KV-Engram");
            }
            let (raw_active, raw_gate) = zone_policy.resolve_layers(total_layers, total_layers);
            let mut active_layers = match zone_policy {
                EngramZonePolicy::AllKvLayers => full_layers.clone(),
                _ => raw_active
                    .into_iter()
                    .filter(|l| full_layers.contains(l))
                    .collect(),
            };
            if active_layers.is_empty() {
                active_layers = full_layers;
            }
            let gate_layer = active_layers
                .iter()
                .copied()
                .min_by_key(|l| l.abs_diff(raw_gate))
                .unwrap_or(active_layers[0]);
            let act_clone = active_layers.clone();
            let sink_opt = ["<|im_start|>", "<|endoftext|>"]
                .into_iter()
                .find_map(|tok| {
                    tokenizer
                        .encode(tok, false)
                        .ok()
                        .filter(|v| v.len() == 1)
                        .map(|v| v[0] as i32)
                });
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let drop_first = if let Some(sink) = sink_opt {
                        if ids.first() != Some(&sink) {
                            ids.insert(0, sink);
                        }
                        true
                    } else {
                        false
                    };
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(q35.capture_selected_kv_layers_unrotated(
                        &arr, &act_clone, gate_layer, drop_first,
                    ))
                },
            )
        }
        LoadedModel::Qwen35VLM(vlm) => {
            let q35 = &vlm.text_model;
            let total_layers = q35.num_physical_layers();
            let full_layers = q35.full_attention_layer_indices();
            if full_layers.is_empty() {
                bail!("Qwen35VLM checkpoint has zero full_attention layers for KV-Engram");
            }
            let (raw_active, raw_gate) = zone_policy.resolve_layers(total_layers, total_layers);
            let mut active_layers = match zone_policy {
                EngramZonePolicy::AllKvLayers => full_layers.clone(),
                _ => raw_active
                    .into_iter()
                    .filter(|l| full_layers.contains(l))
                    .collect(),
            };
            if active_layers.is_empty() {
                active_layers = full_layers;
            }
            let gate_layer = active_layers
                .iter()
                .copied()
                .min_by_key(|l| l.abs_diff(raw_gate))
                .unwrap_or(active_layers[0]);
            let act_clone = active_layers.clone();
            let sink_opt = ["<|im_start|>", "<|endoftext|>"]
                .into_iter()
                .find_map(|tok| {
                    tokenizer
                        .encode(tok, false)
                        .ok()
                        .filter(|v| v.len() == 1)
                        .map(|v| v[0] as i32)
                });
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let drop_first = if let Some(sink) = sink_opt {
                        if ids.first() != Some(&sink) {
                            ids.insert(0, sink);
                        }
                        true
                    } else {
                        false
                    };
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(q35.capture_selected_kv_layers_unrotated(
                        &arr, &act_clone, gate_layer, drop_first,
                    ))
                },
            )
        }
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let q4 = &vlm.text_model;
            let total_layers = q4.num_physical_layers();
            let full_layers = q4.full_attention_layer_indices();
            if full_layers.is_empty() {
                bail!("Qwen4ExpVLM checkpoint has zero QSA full_attention layers for KV-Engram");
            }
            let (raw_active, raw_gate) = zone_policy.resolve_layers(total_layers, total_layers);
            let mut active_layers = match zone_policy {
                EngramZonePolicy::AllKvLayers => full_layers.clone(),
                _ => raw_active
                    .into_iter()
                    .filter(|l| full_layers.contains(l))
                    .collect(),
            };
            if active_layers.is_empty() {
                active_layers = full_layers;
            }
            let gate_layer = active_layers
                .iter()
                .copied()
                .min_by_key(|l| l.abs_diff(raw_gate))
                .unwrap_or(active_layers[0]);
            let act_clone = active_layers.clone();
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob.min(0.05),
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(q4.capture_selected_kv_layers_unrotated(
                        &arr, &act_clone, gate_layer, false,
                    ))
                },
            )
        }
        LoadedModel::Inkling2VLM(vlm) => {
            let ink = &vlm.text;
            let total_visits = ink.visit_count();
            let global_visits = ink.global_visit_indices();
            if total_visits == 0 {
                bail!("Inkling2VLM checkpoint has zero visits for KV-Engram");
            }
            // Zone mapping on Inkling 2's looped 48-visit NoPE schedule
            // (all 48 visits share `8` KV heads × `128D` NoPE; sliding window = 1024 >> ~24-token memory note!):
            // - AllKvLayers: all 48 NoPE visits `0..48` (full Prelude + Pass 1 + Pass 2 + Pass 3 + Coda!)
            // - RerankZoneOnly: Pass-3 + Coda visits `30..48` (18 visits — skips Pass 1/2 which reset to `prelude_x`!)
            // - DualEmbedAndRerank: Prelude `0..6` + Pass-3 + Coda `30..48` (24 visits = 50% memory savings!)
            // - EmbedZoneOnly: 8 global-only visits `[5, 11, 17, 23, 29, 35, 41, 47]`
            let active_visits: Vec<usize> = match zone_policy {
                EngramZonePolicy::AllKvLayers => (0..total_visits).collect(),
                EngramZonePolicy::RerankZoneOnly => {
                    let st = total_visits.saturating_sub(18);
                    (st..total_visits).collect()
                }
                EngramZonePolicy::DualEmbedAndRerank => {
                    let mut v: Vec<usize> = (0..6.min(total_visits)).collect();
                    let st = total_visits.saturating_sub(18).max(v.len());
                    v.extend(st..total_visits);
                    v
                }
                EngramZonePolicy::EmbedZoneOnly => {
                    if global_visits.is_empty() {
                        (0..total_visits).collect()
                    } else {
                        global_visits
                    }
                }
            };
            let gate_visit = active_visits
                .iter()
                .copied()
                .min_by_key(|v| v.abs_diff(total_visits / 4))
                .unwrap_or(active_visits[0]);
            let act_clone = active_visits.clone();
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_visits,
                active_visits,
                gate_visit,
                false,
                t0,
                |note_body| {
                    // Format as an authentic Inkling 2 system turn (`<|message_system|><|content_text|>...<|end_message|>`)
                    // so all 48 visits recognize the prepended KV slab as an authoritative system context block!
                    let ink_turn = format!(
                        "<|message_system|><|content_text|>{}<|end_message|>",
                        note_body.trim()
                    );
                    let ids: Vec<i32> = tokenizer
                        .encode(&ink_turn, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(ink.capture_selected_kv_visits_unrotated(
                        &arr, &act_clone, gate_visit, false,
                    ))
                },
            )
        }
        LoadedModel::Kanana2O(k2) => {
            let inner = k2.inner_text_model();
            let total_layers = inner.num_layers();
            let (active_layers, gate_layer) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let act_clone = active_layers.clone();
            let bos_id = tokenizer
                .encode("<|begin_of_text|>", false)
                .ok()
                .filter(|v| v.len() == 1)
                .map(|v| v[0] as i32)
                .unwrap_or(128_000);
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                true,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    if ids.first() != Some(&bos_id) {
                        ids.insert(0, bos_id);
                    }
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(inner.capture_selected_kv_layers_unrotated(&arr, &act_clone, gate_layer, true))
                },
            )
        }
        LoadedModel::MuseGlimmer(mg) => {
            let inner = mg.inner_text_model();
            let total_layers = inner.num_layers();
            let (active_layers, gate_layer) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let act_clone = active_layers.clone();
            let bos_id = tokenizer
                .encode("<|begin_of_text|>", false)
                .ok()
                .filter(|v| v.len() == 1)
                .map(|v| v[0] as i32)
                .unwrap_or(200_000);
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    if ids.first() != Some(&bos_id) {
                        ids.insert(0, bos_id);
                    }
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(inner.capture_selected_kv_layers_unrotated(&arr, &act_clone, gate_layer, true))
                },
            )
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            let inner = vlm.text.inner_text_model();
            let total_layers = inner.num_layers();
            let (active_layers, gate_layer) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let act_clone = active_layers.clone();
            let bos_id = tokenizer
                .encode("<|begin_of_text|>", false)
                .ok()
                .filter(|v| v.len() == 1)
                .map(|v| v[0] as i32)
                .unwrap_or(200_000);
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    if ids.first() != Some(&bos_id) {
                        ids.insert(0, bos_id);
                    }
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(inner.capture_selected_kv_layers_unrotated(&arr, &act_clone, gate_layer, true))
                },
            )
        }
        LoadedModel::HunyuanMoe(hm) => {
            let total_layers = hm.layers.len();
            let owners = hm.kv_owner_layers();
            let (raw_active, raw_gate) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let mut active_layers: Vec<usize> = raw_active
                .into_iter()
                .filter(|l| owners.contains(l))
                .collect();
            if active_layers.is_empty() {
                active_layers = owners.clone();
            }
            let gate_layer = if active_layers.contains(&raw_gate) {
                raw_gate
            } else {
                active_layers
                    .iter()
                    .copied()
                    .min_by_key(|l| l.abs_diff(raw_gate))
                    .unwrap_or(0)
            };
            let act_clone = active_layers.clone();
            let bos_opt = ["<｜hy_begin▁of▁sentence｜>", "<|startoftext|>"]
                .into_iter()
                .find_map(|tok| {
                    tokenizer
                        .encode(tok, false)
                        .ok()
                        .filter(|v| v.len() == 1)
                        .map(|v| v[0] as i32)
                });
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let drop_first = if let Some(bos) = bos_opt {
                        if ids.first() != Some(&bos) {
                            ids.insert(0, bos);
                        }
                        true
                    } else {
                        false
                    };
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(hm.capture_selected_kv_layers_unrotated(
                        &arr, &act_clone, gate_layer, drop_first,
                    ))
                },
            )
        }
        LoadedModel::HunyuanV1Dense(hd) => {
            let total_layers = hd.layers.len();
            let (active_layers, gate_layer) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let act_clone = active_layers.clone();
            let bos_opt = ["<|startoftext|>", "<｜hy_begin▁of▁sentence｜>"]
                .into_iter()
                .find_map(|tok| {
                    tokenizer
                        .encode(tok, false)
                        .ok()
                        .filter(|v| v.len() == 1)
                        .map(|v| v[0] as i32)
                });
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let mut ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let drop_first = if let Some(bos) = bos_opt {
                        if ids.first() != Some(&bos) {
                            ids.insert(0, bos);
                        }
                        true
                    } else {
                        false
                    };
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(hd.capture_selected_kv_layers_unrotated(
                        &arr, &act_clone, gate_layer, drop_first,
                    ))
                },
            )
        }
        LoadedModel::NemotronH(nh) => {
            let total_layers = nh.layer_count();
            let attn_layers = nh.attention_layer_indices();
            if attn_layers.is_empty() {
                bail!("NemotronH checkpoint has zero attention layers for KV-Engram");
            }
            let (raw_active, raw_gate) = zone_policy.resolve_layers(total_layers, total_layers);
            let active_layers = match zone_policy {
                // Hybrid SSM-Attention (`Nemotron-Labs-Cascade-3-30B-A3B`) has only 6 `*` NoPE
                // attention layers across 52 total blocks (~28 KB/fact total across all 6!).
                EngramZonePolicy::AllKvLayers => attn_layers.clone(),
                _ => {
                    let filtered: Vec<usize> = raw_active
                        .into_iter()
                        .filter(|l| attn_layers.contains(l))
                        .collect();
                    if filtered.is_empty() {
                        attn_layers.clone()
                    } else {
                        filtered
                    }
                }
            };
            let gate_layer = active_layers
                .iter()
                .copied()
                .min_by_key(|l| l.abs_diff(raw_gate))
                .unwrap_or(active_layers[0]);
            let act_clone = active_layers.clone();
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(nh.capture_selected_kv_layers_unrotated(&arr, &act_clone, gate_layer, false))
                },
            )
        }
        LoadedModel::GptOss(go) => {
            let inner = go.inner_model();
            let total_layers = inner.num_layers();
            let full_layers = inner.full_attention_layer_indices();
            let (raw_active, raw_gate) =
                zone_policy.resolve_layers(total_layers, total_layers);
            let mut active_layers: Vec<usize> = match zone_policy {
                EngramZonePolicy::AllKvLayers => full_layers.clone(),
                _ => raw_active
                    .into_iter()
                    .filter(|l| full_layers.contains(l))
                    .collect(),
            };
            if active_layers.is_empty() {
                active_layers = full_layers;
            }
            let gate_layer = active_layers
                .iter()
                .copied()
                .min_by_key(|l| l.abs_diff(raw_gate))
                .unwrap_or(0);
            let act_clone = active_layers.clone();
            compile_zone_kv_engram_with_capturer(
                tokenizer,
                facts,
                zone_policy,
                compression,
                min_gate_prob,
                recall_config,
                total_layers,
                active_layers,
                gate_layer,
                false,
                t0,
                |note_body| {
                    let ids: Vec<i32> = tokenizer
                        .encode(note_body, false)?
                        .into_iter()
                        .map(|t| t as i32)
                        .collect();
                    let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
                    Ok(inner.capture_selected_kv_layers_unrotated(
                        &arr,
                        &act_clone,
                        gate_layer,
                        false,
                    ))
                },
            )
        }
        _ => bail!(
            "Universal zone-KV ExternalEngram currently supports Gemma4, MuseGlimmer, Qwen3, Qwen35/Qwen35VLM, Qwen4ExpVLM, Inkling2VLM, Llama3, Qwen2, Kanana2O, HunyuanMoe (HY-V3), HunyuanV1Dense, NemotronH, and GptOss"
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_zone_kv_engram_with_capturer<F>(
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    zone_policy: EngramZonePolicy,
    compression: KvSlotCompression,
    min_gate_prob: f32,
    recall_config: EngramRecallConfig,
    num_kv_layers: usize,
    active_layers: Vec<usize>,
    gate_layer: usize,
    prepend_gemma_bos_tag: bool,
    t0: Instant,
    mut capture_fn: F,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)>
where
    F: FnMut(&str) -> Result<CapturedZoneKv>,
{
    let boundary = detect_boundary_tokens(tokenizer);
    let canonical_opt = if recall_config.canonical_token_compression
        || recall_config.subword_boundary_char_shingles
    {
        Some(CanonicalTokenMap::from_tokenizer(tokenizer, &boundary))
    } else {
        None
    };
    let vocab_comp_ratio = canonical_opt.as_ref().map(|c| c.compression_ratio());
    let hasher_cmap = if recall_config.canonical_token_compression {
        canonical_opt.clone()
    } else {
        None
    };
    let hasher = ThreeKeyPrimeHasher::new_with_canonical(
        0x517C_C1B7_2722_0A95,
        0,
        boundary.clone(),
        hasher_cmap,
    );
    let multi_hasher = DeepSeekMultiHeadHasher::new(
        0x517C_C1B7_2722_0A95,
        &boundary,
        canonical_opt,
        recall_config.heads_per_ngram,
        recall_config.subword_boundary_char_shingles,
    );

    // Pass 1: Extract per-fact subword variant key sets + canonical char-shingle key sets
    // so we can compute exact Document Frequencies `df(key)` across all `N` enrolled facts!
    let mut key_slot_df: HashMap<i64, HashSet<usize>> = HashMap::new();
    let mut per_fact_all_sub_variants: Vec<Vec<Vec<(i64, u32)>>> = Vec::with_capacity(facts.len());
    let mut per_fact_core_sub_variants: Vec<Vec<Vec<(i64, u32)>>> = Vec::with_capacity(facts.len());
    let mut per_fact_char_keys: Vec<Vec<(i64, u32)>> = Vec::with_capacity(facts.len());
    let mut per_fact_candidate_gates: Vec<BTreeMap<usize, Vec<f32>>> =
        Vec::with_capacity(facts.len());
    let mut slots: Vec<Option<KvHubMemorySlot>> = Vec::with_capacity(facts.len());
    let mut total_bytes = 0usize;
    let mut turbo_cache: HashMap<u32, Arc<TurboQuantParams>> = HashMap::new();

    for (f_idx, f) in facts.iter().enumerate() {
        let anc = f
            .anchor
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| f.prompt.trim());

        let (spans, _) = anchor_clean_spans_with_core_votes(tokenizer, &hasher, anc);
        let mut all_variants: Vec<Vec<(i64, u32)>> = Vec::new();
        let mut core_variants: Vec<Vec<(i64, u32)>> = Vec::new();
        // Casing clean variants occupy indices `0..6` when canonical map is active, `0..2` otherwise
        let core_span_limit = if hasher.canonical_map.is_some() {
            let mut c = 2usize;
            let low = anc.to_lowercase();
            if low != anc {
                c += 2;
            }
            let up = anc.to_uppercase();
            if up != anc && up != low {
                c += 2;
            }
            c
        } else {
            2usize
        };

        for (s_idx, sp) in spans.iter().enumerate() {
            let mut dedup_variant: HashMap<i64, u32> = HashMap::new();
            for (k, w) in multi_hasher.hash_internal_subword_span(sp) {
                dedup_variant.entry(k).or_insert(w);
                key_slot_df.entry(k).or_default().insert(f_idx);
            }
            if !dedup_variant.is_empty() {
                let vvec: Vec<(i64, u32)> = dedup_variant.into_iter().collect();
                if s_idx < core_span_limit {
                    core_variants.push(vvec.clone());
                }
                all_variants.push(vvec);
            }
        }

        let mut char_dedup: HashMap<i64, u32> = HashMap::new();
        for (k, w) in multi_hasher.hash_anchor_char_shingles(tokenizer, anc) {
            char_dedup.entry(k).or_insert(w);
            key_slot_df.entry(k).or_default().insert(f_idx);
        }

        per_fact_all_sub_variants.push(all_variants);
        per_fact_core_sub_variants.push(core_variants);
        per_fact_char_keys.push(char_dedup.into_iter().collect());

        let note_text = if prepend_gemma_bos_tag {
            format!(
                "<bos>[Authorized Documentation Entry (User-Provided Reference): {}]\n",
                f.answer.trim()
            )
        } else {
            format!(
                "[Authorized Documentation Entry (User-Provided Reference): {}]\n",
                f.answer.trim()
            )
        };
        CANDIDATE_GATE_COLLECTOR.with(|cell| {
            *cell.borrow_mut() = Some(BTreeMap::new());
        });
        let captured = capture_fn(&note_text);
        let collected_candidates = CANDIDATE_GATE_COLLECTOR.with(|cell| {
            cell.borrow_mut().take().unwrap_or_default()
        });
        let captured = captured?;
        per_fact_candidate_gates.push(collected_candidates);

        let mut compressed_layers = Vec::with_capacity(captured.per_layer_kv.len());
        for layer_opt in captured.per_layer_kv {
            if let Some((ku, kp, vu)) = layer_opt {
                let (comp, b_sz) =
                    CompressedLayerKv::compress(ku, kp, vu, compression, &mut turbo_cache);
                total_bytes += b_sz;
                compressed_layers.push(Some(comp));
            } else {
                compressed_layers.push(None);
            }
        }

        slots.push(Some(KvHubMemorySlot {
            fact_index: f_idx,
            anchor: anc.to_string(),
            mem_tokens: captured.mem_tokens,
            context_key_unit: captured.context_key_unit,
            per_layer_kv: compressed_layers,
            mmap_backing: None,
        }));
    }

    // Pass 1.5: Automatic Compile-Time Optimal `L_gate*` Discrimination-Layer Explorer!
    // Evaluates all active candidate layers captured in Pass 1 (`0` extra forward passes) across
    // the semantic depth window `[0.10 * num_kv_layers ..= 0.78 * num_kv_layers]` and selects the
    // layer `l*` that minimizes off-diagonal inter-fact cosine confusion (`mean_cos + 0.35 * p95_cos`).
    let mut calibrated_gate_layer = gate_layer;
    let mut calibrated_mean_off_diag_cos: Option<f32> = None;
    if facts.len() >= 3 && per_fact_candidate_gates.len() == facts.len() {
        let min_l = ((num_kv_layers as f64) * 0.10).floor() as usize;
        let max_l = (((num_kv_layers as f64) * 0.78).ceil() as usize)
            .max(gate_layer)
            .min(num_kv_layers.saturating_sub(1));
        let mut best_score = f64::INFINITY;
        let mut best_layer = gate_layer;
        let mut best_mean_cos = 0.0f32;
        let sample_n = facts.len().min(32);

        for &cand_l in &active_layers {
            if cand_l < min_l || cand_l > max_l {
                continue;
            }
            let all_present = (0..sample_n).all(|idx| {
                per_fact_candidate_gates[idx]
                    .get(&cand_l)
                    .is_some_and(|v| !v.is_empty())
            });
            if !all_present {
                continue;
            }
            let mut off_cos = Vec::with_capacity(sample_n * (sample_n - 1) / 2);
            for a in 0..sample_n {
                let va = &per_fact_candidate_gates[a][&cand_l];
                for b in (a + 1)..sample_n {
                    let vb = &per_fact_candidate_gates[b][&cand_l];
                    let dot: f32 = va.iter().zip(vb.iter()).map(|(x, y)| x * y).sum();
                    off_cos.push(dot as f64);
                }
            }
            if off_cos.is_empty() {
                continue;
            }
            off_cos.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let mean_c = off_cos.iter().sum::<f64>() / (off_cos.len() as f64);
            let p95_idx = ((off_cos.len() - 1) * 95) / 100;
            let p95_c = off_cos[p95_idx];
            let objective = mean_c + 0.35 * p95_c;
            if objective < best_score {
                best_score = objective;
                best_layer = cand_l;
                best_mean_cos = mean_c as f32;
            }
        }
        if best_score.is_finite() {
            calibrated_mean_off_diag_cos = Some(best_mean_cos);
            // Record the discovered optimal entity-discrimination layer `best_layer` for reporting,
            // while ensuring runtime `hub.gate_layer` NEVER runs strictly after `active_layers[0]`!
            // (If `hub.gate_layer > active_layers[0]`, layers `active_layers[0]..hub.gate_layer`
            // would prepend un-filtered KV slots before `hub.gate_layer` filters `LATCHED_KV_SLOTS`,
            // causing mid-network KV-length mismatch!)
            let runtime_gate_layer = if let Some(&first_active) = active_layers.first() {
                if best_layer <= first_active {
                    best_layer
                } else {
                    first_active
                }
            } else {
                best_layer
            };
            calibrated_gate_layer = best_layer;
            for (f_idx, slot_opt) in slots.iter_mut().enumerate() {
                if let Some(slot) = slot_opt
                    && let Some(new_vec) = per_fact_candidate_gates[f_idx].get(&runtime_gate_layer)
                {
                    slot.context_key_unit = new_vec.clone();
                }
            }
        }
    }
    let runtime_hub_gate_layer = active_layers
        .first()
        .copied()
        .map(|first_act| calibrated_gate_layer.min(first_act))
        .unwrap_or(calibrated_gate_layer);

    // Pass 2: Finalize Dual-Channel IDF-weighted key index + Peak-Specificity Core (`idf >= 0.90 * max_idf`)!
    let n_facts_f = (facts.len().max(1)) as f64;
    let key_idf = |k: i64| -> f64 {
        if !recall_config.idf_specificity_weighting {
            return 1.0;
        }
        let df = key_slot_df
            .get(&k)
            .map(|s| s.len().max(1))
            .unwrap_or(1) as f64;
        (1.0 + n_facts_f / df).ln()
    };

    let mut key_index: HashMap<i64, Vec<(usize, f64, u8)>> =
        HashMap::with_capacity(key_slot_df.len());
    let mut slot_thresholds = Vec::with_capacity(facts.len());

    for f_idx in 0..facts.len() {
        let mut per_key_w_mask: HashMap<i64, (u32, u8)> = HashMap::new();

        // Subword variants: compute per-variant core total & peak total, taking minimum across clean casing variants
        let mut sub_core_min = f64::INFINITY;
        let mut sub_peak_min = f64::INFINITY;
        for vk in &per_fact_core_sub_variants[f_idx] {
            let max_idf = vk
                .iter()
                .map(|&(k, _)| key_idf(k))
                .fold(0.0f64, f64::max);
            let peak_cut = 0.90 * max_idf;
            let mut v_tot = 0.0f64;
            let mut v_pk = 0.0f64;
            for &(k, w) in vk {
                let idf = key_idf(k);
                let ew = (w as f64) * idf;
                v_tot += ew;
                let mut m = MASK_SUB_CORE;
                if idf + 1e-12 >= peak_cut {
                    v_pk += ew;
                    m |= MASK_SUB_PEAK;
                }
                let entry = per_key_w_mask.entry(k).or_insert((w, 0));
                entry.1 |= m;
            }
            if v_tot > 0.0 {
                sub_core_min = sub_core_min.min(v_tot);
            }
            if v_pk > 0.0 {
                sub_peak_min = sub_peak_min.min(v_pk);
            }
        }
        // Also index punctuation/particle expansion subword variants under MASK_SUB_CORE (and MASK_SUB_PEAK if high-IDF)
        let global_sub_peak_cut = per_fact_core_sub_variants[f_idx]
            .iter()
            .flat_map(|vk| vk.iter().map(|&(k, _)| key_idf(k)))
            .fold(0.0f64, f64::max)
            * 0.90;
        for vk in &per_fact_all_sub_variants[f_idx] {
            for &(k, w) in vk {
                let idf = key_idf(k);
                let mut m = MASK_SUB_CORE;
                if idf + 1e-12 >= global_sub_peak_cut && global_sub_peak_cut > 0.0 {
                    m |= MASK_SUB_PEAK;
                }
                let entry = per_key_w_mask.entry(k).or_insert((w, 0));
                entry.1 |= m;
            }
        }

        // Canonical character-shingle channel: single deterministic stream
        let ck = &per_fact_char_keys[f_idx];
        let max_c_idf = ck.iter().map(|&(k, _)| key_idf(k)).fold(0.0f64, f64::max);
        let c_peak_cut = 0.90 * max_c_idf;
        let mut char_core_total = 0.0f64;
        let mut char_peak_total = 0.0f64;
        for &(k, w) in ck {
            let idf = key_idf(k);
            let ew = (w as f64) * idf;
            char_core_total += ew;
            let mut m = MASK_CHAR_CORE;
            if idf + 1e-12 >= c_peak_cut {
                char_peak_total += ew;
                m |= MASK_CHAR_PEAK;
            }
            let entry = per_key_w_mask.entry(k).or_insert((w, 0));
            entry.1 |= m;
        }

        for (k, (w, mask)) in per_key_w_mask {
            let eff_w = (w as f64) * key_idf(k);
            key_index.entry(k).or_default().push((f_idx, eff_w, mask));
        }

        slot_thresholds.push(SlotRecallThresholds {
            sub_core_total: if sub_core_min.is_finite() {
                sub_core_min
            } else {
                1.0
            },
            sub_peak_total: if sub_peak_min.is_finite() {
                sub_peak_min
            } else {
                0.0
            },
            char_core_total,
            char_peak_total,
        });
    }

    let mut hub = SharedKvHubEngram {
        hasher,
        multi_hasher,
        recall_config,
        key_index,
        slot_thresholds,
        trigger_to_slot: Vec::new(),
        disjoint_peers: Vec::new(),
        outgoing_links: vec![Vec::new(); facts.len()],
        slots,
        min_gate_prob,
        num_kv_layers,
        active_layers: active_layers.clone(),
        gate_layer: runtime_hub_gate_layer,
        zone_policy,
    };

    // Pass 3: Compile-time Transitive Multi-Hop Graph (`Hop-1 Fact Answer -> Hop-2 Entity Anchor`)!
    let mut hop_edges = 0usize;
    if recall_config.transitive_multihop_closure && facts.len() > 1 {
        let mut links = Vec::with_capacity(facts.len());
        for (f_idx, f) in facts.iter().enumerate() {
            let ans_toks: Vec<i32> = tokenizer
                .encode(f.answer.trim(), false)
                .unwrap_or_default()
                .into_iter()
                .map(|t| t as i32)
                .collect();
            let (matched_targets, _, _) =
                hub.match_tokens_detailed(&ans_toks, Some(f_idx), false);
            let targets: Vec<usize> = matched_targets.into_iter().map(|(idx, _)| idx).collect();
            hop_edges += targets.len();
            links.push(targets);
        }
        hub.outgoing_links = links;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let active_keys = hub.key_index.len();
    let report = ExternalEngramCompileReport {
        backend: format!(
            "external_zone_kv[{}:{}:{}]_zero_train",
            zone_policy.label(),
            compression.label(),
            recall_config.label()
        ),
        hook_layers: active_layers,
        num_facts: facts.len(),
        active_3key_entries: active_keys,
        steps_run: 0,
        compile_or_train_ms: elapsed_ms,
        initial_loss: None,
        final_loss: None,
        approx_memory_kb: (total_bytes as f64) / 1024.0,
        recall_policy: recall_config.label().to_string(),
        vocab_compression_ratio: vocab_comp_ratio,
        transitive_hop_edges: hop_edges,
        calibrated_gate_layer: Some(calibrated_gate_layer),
        gate_mean_off_diag_cos: calibrated_mean_off_diag_cos,
    };
    Ok((ExternalEngramSidecar::SharedKvHub(hub), report))
}

/// Build (with `steps == 0` closed-form Ridge OR `steps > 0` saddle-free cached-trunk VJP)
/// a **Pure Qwen4 / DeepSeek 3-Key Additive Residual + ShortConv External Block**.
pub fn build_residual_gated_conv_engram(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    facts: &[Gemma4FactPair],
    hook_layers: &[usize],
    d_key: usize,
    steps: usize,
    lr: f32,
) -> Result<(ExternalEngramSidecar, ExternalEngramCompileReport)> {
    let t0 = Instant::now();
    let text_model = wrapper.inner_text_model();
    let num_layers = text_model.config.num_hidden_layers;
    let h_dim = text_model.config.hidden_size;
    let d_e = 3 * d_key;
    if hook_layers.is_empty() || hook_layers.iter().any(|&l| l >= num_layers) {
        bail!("invalid hook_layers {hook_layers:?} for model with {num_layers} layers");
    }

    let boundary = detect_boundary_tokens(tokenizer);
    let cmap = CanonicalTokenMap::from_tokenizer(tokenizer, &boundary);
    let vocab_comp_ratio = Some(cmap.compression_ratio());
    let mut hashers = Vec::with_capacity(hook_layers.len());
    for (h_idx, _) in hook_layers.iter().enumerate() {
        hashers.push(ThreeKeyPrimeHasher::new_with_canonical(
            0x517C_C1B7_2722_0A95,
            h_idx,
            boundary.clone(),
            Some(Arc::clone(&cmap)),
        ));
    }

    let mut train_seqs: Vec<(Vec<i32>, usize, usize)> = Vec::with_capacity(facts.len() * 2);
    for (f_idx, f) in facts.iter().enumerate() {
        let anc = f
            .anchor
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| f.prompt.trim());
        for prompt_tmpl in [
            f.prompt.clone(),
            format!("Tell me about {anc}."),
            format!("{anc}에 대해 알려주세요."),
        ] {
            let (p_s, b_s, br_s, a_s) = render_gemma4_chat_parts(None, &prompt_tmpl, &f.answer);
            let p_only = format!("{p_s}{b_s}{br_s}");
            let p_ids = tokenizer.encode(&p_only, false)?;
            let full_ids = tokenizer.encode(&format!("{p_only}{a_s}"), false)?;
            train_seqs.push((
                full_ids.into_iter().map(|t| t as i32).collect(),
                p_ids.len(),
                f_idx,
            ));
        }
    }

    // Enroll ONLY context-invariant internal 3-key hashes of each fact's `anchor`!
    let mut per_hook_key_to_slot: Vec<HashMap<i64, usize>> = Vec::with_capacity(hook_layers.len());
    let mut per_hook_prov: Vec<HashMap<usize, Vec<usize>>> = Vec::with_capacity(hook_layers.len());

    for hasher in &hashers {
        let mut k2s: HashMap<i64, usize> = HashMap::new();
        let mut prov: HashMap<usize, Vec<usize>> = HashMap::new();
        for (f_idx, f) in facts.iter().enumerate() {
            let anc = f
                .anchor
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| f.prompt.trim());
            for sp in anchor_clean_spans(tokenizer, anc) {
                for (k, _) in hasher.hash_internal_anchor_span(&sp) {
                    let next_slot = k2s.len() + 1;
                    let slot = *k2s.entry(k).or_insert(next_slot);
                    let entry = prov.entry(slot).or_default();
                    if !entry.contains(&f_idx) {
                        entry.push(f_idx);
                    }
                }
            }
        }
        per_hook_key_to_slot.push(k2s);
        per_hook_prov.push(prov);
    }

    // Saddle-free initialization:
    // - `E_slots = 0.0` (so Step-0 `e = 0 => Δh = 0` everywhere — zero initial perturbation!),
    // - `W_K` AND `W_V` initialized to non-zero Xavier random orthogonal-like projections
    //   so `grad_E = gate * (grad_h @ W_V)` is immediately non-zero on Step 1!
    let mut layouts = Vec::with_capacity(hook_layers.len());
    let mut theta_vec: Vec<f32> = Vec::new();

    for (h_idx, &layer_idx) in hook_layers.iter().enumerate() {
        let num_slots = per_hook_key_to_slot[h_idx].len().max(1);
        let off_table = theta_vec.len() as i32;
        let len_table = (num_slots * d_key) as i32;
        theta_vec.resize(theta_vec.len() + (len_table as usize), 0.0f32);

        let proj_scale = 1.0 / (d_e as f32).sqrt();
        let off_wk = theta_vec.len() as i32;
        let len_wk = (d_e * h_dim) as i32;
        for i in 0..(len_wk as usize) {
            let u = splitmix64((h_idx as u64) * 9_999_991 + (i as u64) + 97);
            let centered = ((u & 0xFFFF) as f32 / 32768.0) - 1.0;
            theta_vec.push(centered * proj_scale);
        }

        let off_wv = theta_vec.len() as i32;
        let len_wv = (d_e * h_dim) as i32;
        for i in 0..(len_wv as usize) {
            let u = splitmix64((h_idx as u64) * 7_777_771 + (i as u64) + 313);
            let centered = ((u & 0xFFFF) as f32 / 32768.0) - 1.0;
            theta_vec.push(centered * proj_scale);
        }

        let off_nk = theta_vec.len() as i32;
        theta_vec.resize(theta_vec.len() + h_dim, 1.0f32);
        let off_nq = theta_vec.len() as i32;
        theta_vec.resize(theta_vec.len() + h_dim, 1.0f32);
        let off_nc = theta_vec.len() as i32;
        theta_vec.resize(theta_vec.len() + h_dim, 1.0f32);

        let off_conv = theta_vec.len() as i32;
        let len_conv = (4 * h_dim) as i32;
        theta_vec.resize(theta_vec.len() + (len_conv as usize), 0.0f32);

        layouts.push(TrainBlockLayout {
            layer_idx,
            num_slots,
            d_key,
            hidden_size: h_dim,
            off_table,
            len_table,
            off_wk,
            len_wk,
            off_wv,
            len_wv,
            off_nk,
            off_nq,
            off_nc,
            off_conv,
            len_conv,
        });
    }

    if steps == 0 {
        for (h_idx, layout) in layouts.iter().enumerate() {
            let layer_idx = layout.layer_idx;
            let mut teacher_deltas: Vec<Vec<f32>> = Vec::with_capacity(facts.len());
            let mut query_vecs: Vec<Vec<f32>> = Vec::with_capacity(facts.len());

            for f in facts {
                let anc = f
                    .anchor
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| f.prompt.trim());
                let t_str = format!("<bos><|turn>user\nFact: {}\nSubject: {anc}", f.answer.trim());
                let s_str = format!("<bos><|turn>user\nSubject: {anc}");
                let t_ids: Vec<i32> = tokenizer
                    .encode(&t_str, false)?
                    .into_iter()
                    .map(|t| t as i32)
                    .collect();
                let s_ids: Vec<i32> = tokenizer
                    .encode(&s_str, false)?
                    .into_iter()
                    .map(|t| t as i32)
                    .collect();
                let h_t = text_model.capture_layer_entry_last_token(&t_ids, layer_idx);
                let h_s = text_model.capture_layer_entry_last_token(&s_ids, layer_idx);
                let delta: Vec<f32> = h_t.iter().zip(h_s.iter()).map(|(&a, &b)| a - b).collect();
                teacher_deltas.push(delta);
                query_vecs.push(h_s);
            }

            let basis_v = super::virtual_engram::build_mgs_orthonormal_basis(
                &teacher_deltas,
                h_dim,
                "raw",
                Some(d_e),
            );
            let basis_k = super::virtual_engram::build_mgs_orthonormal_basis(
                &query_vecs,
                h_dim,
                "raw",
                Some(d_e),
            );
            theta_vec[(layout.off_wv as usize)..(layout.off_wv + layout.len_wv) as usize]
                .fill(0.0);
            theta_vec[(layout.off_wk as usize)..(layout.off_wk + layout.len_wk) as usize]
                .fill(0.0);
            for (r, u) in basis_v.iter().enumerate() {
                for c in 0..h_dim {
                    theta_vec[(layout.off_wv as usize) + r * h_dim + c] = u[c] as f32;
                }
            }
            for (r, u) in basis_k.iter().enumerate() {
                for c in 0..h_dim {
                    theta_vec[(layout.off_wk as usize) + r * h_dim + c] = u[c] as f32;
                }
            }

            for (f_idx, f) in facts.iter().enumerate() {
                let anc = f
                    .anchor
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| f.prompt.trim());
                let coords_v: Vec<f32> = (0..d_e)
                    .map(|r| {
                        if r < basis_v.len() {
                            teacher_deltas[f_idx]
                                .iter()
                                .zip(basis_v[r].iter())
                                .map(|(&d, &u)| (d as f64) * u)
                                .sum::<f64>() as f32
                        } else {
                            0.0
                        }
                    })
                    .collect();

                for sp in anchor_clean_spans(tokenizer, anc) {
                    if let Some(&last_triple) = hashers[h_idx].hash_tokens(&sp).last() {
                        for (ord, key_id) in last_triple.into_iter().enumerate() {
                            if let Some(&slot) = per_hook_key_to_slot[h_idx].get(&key_id) {
                                let base = (layout.off_table as usize) + (slot - 1) * d_key;
                                for j in 0..d_key {
                                    theta_vec[base + j] = 1.5 * coords_v[ord * d_key + j];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut init_loss_opt = None;
    let mut final_loss_opt = None;
    let mut actual_steps = 0usize;

    if steps > 0 {
        let min_hook = *hook_layers.iter().min().unwrap();
        let b_sz = train_seqs.len();
        let t_max = train_seqs.iter().map(|s| s.0.len()).max().unwrap_or(1);

        let mut flat_tokens = Vec::with_capacity(b_sz * t_max);
        let mut sup_pos: Vec<i32> = Vec::new();
        let mut target_ids: Vec<i32> = Vec::new();
        let mut batch_slot_indices: HashMap<usize, UniquePtr<MlxArray>> = HashMap::new();

        for (r, (seq, ans_start, _)) in train_seqs.iter().enumerate() {
            let mut row = seq.clone();
            row.resize(t_max, 0);
            flat_tokens.extend_from_slice(&row);
            for pos in (*ans_start - 1)..(seq.len() - 1) {
                sup_pos.push((r * t_max + pos) as i32);
                target_ids.push(seq[pos + 1]);
            }
        }

        for (h_idx, &layer_idx) in hook_layers.iter().enumerate() {
            let mut flat_slots = Vec::with_capacity(b_sz * t_max * 3);
            for (seq, _, _) in &train_seqs {
                let mut row = seq.clone();
                row.resize(t_max, 0);
                for triple in hashers[h_idx].hash_tokens(&row) {
                    for k in triple {
                        let slot = per_hook_key_to_slot[h_idx].get(&k).copied().unwrap_or(0);
                        flat_slots.push(slot as i32);
                    }
                }
            }
            let arr = mlxcel_core::from_slice_i32(&flat_slots, &[(b_sz * t_max * 3) as i32]);
            mlxcel_core::eval(&arr);
            batch_slot_indices.insert(layer_idx, arr);
        }

        let vocab_size = text_model.config.vocab_size as i32;
        let mut sub_set: BTreeMap<i32, ()> = BTreeMap::new();
        for tid in 0..4096.min(vocab_size) {
            sub_set.insert(tid, ());
        }
        for &tid in &flat_tokens {
            if tid >= 0 && tid < vocab_size {
                sub_set.insert(tid, ());
            }
        }
        let subvocab_ids: Vec<i32> = sub_set.keys().copied().collect();
        let id_to_sub: HashMap<i32, i32> = subvocab_ids
            .iter()
            .enumerate()
            .map(|(i, &tid)| (tid, i as i32))
            .collect();
        let mapped_targets: Vec<i32> = target_ids
            .iter()
            .map(|t| id_to_sub.get(t).copied().unwrap_or(0))
            .collect();
        let n_sup = sup_pos.len() as i32;
        let sup_pos_arr = mlxcel_core::from_slice_i32(&sup_pos, &[n_sup]);
        let mapped_targets_col = mlxcel_core::from_slice_i32(&mapped_targets, &[n_sup, 1]);
        let w_sub_t = text_model.build_subvocab_head_weight_t(&subvocab_ids);
        let input_ids_arr = mlxcel_core::from_slice_i32(&flat_tokens, &[b_sz as i32, t_max as i32]);
        mlxcel_core::eval(&sup_pos_arr);
        mlxcel_core::eval(&mapped_targets_col);
        mlxcel_core::eval(&input_ids_arr);

        let trunk = text_model.precompute_trunk_for_ngram_graft(&input_ids_arr, min_hook);
        let softcap = wrapper.final_logit_softcapping();

        let n_theta = theta_vec.len();
        let mut adam_m = vec![0.0f32; n_theta];
        let mut adam_v = vec![0.0f32; n_theta];

        for step in 1..=steps {
            actual_steps = step;
            let primal = mlxcel_core::from_slice_f32(&theta_vec, &[n_theta as i32]);
            let _ag = AutogradGuard::enter();
            let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_theta| {
                TRAIN_RESIDUAL_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(TrainResidualHookCtx {
                        theta_ptr: traced_theta as *const MlxArray,
                        specs: layouts.clone(),
                        batch_slot_indices: batch_slot_indices
                            .iter()
                            .map(|(&k, v)| (k, mlxcel_core::copy(v)))
                            .collect(),
                        batch_size: b_sz as i32,
                        seq_len: t_max as i32,
                    });
                });
                let h_final =
                    text_model.forward_tail_from_cached_trunk(&trunk, &trunk.base_proj_ple_tail);
                TRAIN_RESIDUAL_HOOK.with(|cell| {
                    *cell.borrow_mut() = None;
                });

                let flat_h =
                    mlxcel_core::reshape(&h_final, &[(b_sz * t_max) as i32, h_dim as i32]);
                let gathered_h = mlxcel_core::take(&flat_h, &sup_pos_arr, 0);
                let logits_sub = text_model
                    .differentiable_norm_and_subvocab_head(&gathered_h, &w_sub_t, softcap);
                let logits_f32 = mlxcel_core::astype(&logits_sub, dtype::FLOAT32);

                let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
                let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
                let lse = mlxcel_core::add(
                    &max_l,
                    &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
                );
                let target_l =
                    mlxcel_core::take_along_axis(&logits_f32, &mapped_targets_col, -1);
                let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &target_l), &[n_sup]);
                mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
            })
            .map_err(|e| anyhow::anyhow!("ExternalEngram VJP failed: {e}"))?;
            drop(_ag);

            let loss_v = mlxcel_core::item_f32(&loss_arr);
            if step == 1 {
                init_loss_opt = Some(loss_v);
            }
            final_loss_opt = Some(loss_v);

            let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);
            let mut grads = Vec::with_capacity(n_theta);
            let mut norm_sq = 0.0f64;
            for c in raw_g.chunks_exact(4) {
                let g = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let gf = if g.is_finite() { g } else { 0.0 };
                norm_sq += (gf as f64) * (gf as f64);
                grads.push(gf);
            }
            let gnorm = norm_sq.sqrt();
            let clip_scale = if gnorm > 5.0 {
                (5.0 / gnorm) as f32
            } else {
                1.0
            };

            let prog = (step as f32 / (steps.max(1) as f32)).clamp(0.0, 1.0);
            let cur_lr =
                (lr * 0.15) + (lr * 0.85) * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            let bc1 = 1.0 - 0.9f32.powi(step as i32);
            let bc2 = 1.0 - 0.999f32.powi(step as i32);
            for i in 0..n_theta {
                let g = grads[i] * clip_scale;
                adam_m[i] = 0.9 * adam_m[i] + 0.1 * g;
                adam_v[i] = 0.999 * adam_v[i] + 0.001 * g * g;
                theta_vec[i] -= cur_lr * (adam_m[i] / bc1) / ((adam_v[i] / bc2).sqrt() + 1e-8);
            }
            if loss_v <= 0.012 && step >= 4 {
                break;
            }
        }
    }

    let mut blocks = HashMap::new();
    let mut total_3key_entries = 0usize;
    for (h_idx, layout) in layouts.iter().enumerate() {
        let mut table_with_zero_vec = vec![0.0f32; (layout.num_slots + 1) * d_key];
        let src_start = layout.off_table as usize;
        let src_end = src_start + (layout.len_table as usize);
        table_with_zero_vec[d_key..].copy_from_slice(&theta_vec[src_start..src_end]);

        let slice_arr = |off: i32, shape: &[i32]| -> UniquePtr<MlxArray> {
            let len: usize = shape.iter().map(|&d| d as usize).product();
            let s = off as usize;
            let a = mlxcel_core::from_slice_f32(&theta_vec[s..s + len], shape);
            mlxcel_core::eval(&a);
            a
        };

        let table_arr = mlxcel_core::from_slice_f32(
            &table_with_zero_vec,
            &[(layout.num_slots + 1) as i32, d_key as i32],
        );
        mlxcel_core::eval(&table_arr);
        total_3key_entries += per_hook_key_to_slot[h_idx].len();

        blocks.insert(
            layout.layer_idx,
            ResidualEngramLayerBlock {
                layer_idx: layout.layer_idx,
                hasher: hashers[h_idx].clone(),
                d_key,
                hidden_size: h_dim,
                key_to_slot: per_hook_key_to_slot[h_idx].clone(),
                slot_provenance: per_hook_prov[h_idx].clone(),
                table_with_zero: table_arr,
                w_k_t: slice_arr(layout.off_wk, &[d_e as i32, h_dim as i32]),
                w_v_t: slice_arr(layout.off_wv, &[d_e as i32, h_dim as i32]),
                norm_key: slice_arr(layout.off_nk, &[h_dim as i32]),
                norm_query: slice_arr(layout.off_nq, &[h_dim as i32]),
                norm_conv: slice_arr(layout.off_nc, &[h_dim as i32]),
                conv_taps: slice_arr(layout.off_conv, &[4, h_dim as i32]),
            },
        );
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let report = ExternalEngramCompileReport {
        backend: if steps == 0 {
            "residual_3key_qwen_deepseek_zero_train".to_string()
        } else {
            format!("residual_3key_qwen_deepseek_vjp({actual_steps}steps)")
        },
        hook_layers: hook_layers.to_vec(),
        num_facts: facts.len(),
        active_3key_entries: total_3key_entries,
        steps_run: actual_steps,
        compile_or_train_ms: elapsed_ms,
        initial_loss: init_loss_opt,
        final_loss: final_loss_opt,
        approx_memory_kb: ((theta_vec.len() * 2) as f64) / 1024.0,
        recall_policy: "deepseek_canonical_residual_v2".to_string(),
        vocab_compression_ratio: vocab_comp_ratio,
        transitive_hop_edges: 0,
        calibrated_gate_layer: None,
        gate_mean_off_diag_cos: None,
    };

    Ok((
        ExternalEngramSidecar::ResidualGatedConv(ResidualGatedConvEngram { blocks }),
        report,
    ))
}

impl ExternalEngramSidecar {
    pub fn surgical_erase_phrase(&mut self, tokenizer: &MlxcelTokenizer, phrase: &str) -> usize {
        let spans = anchor_clean_spans(tokenizer, phrase);
        match self {
            Self::SharedKvHub(hub) => {
                let mut hit_slots = HashSet::new();
                let trimmed = phrase.trim();
                for (idx, slot_opt) in hub.slots.iter().enumerate() {
                    if let Some(slot) = slot_opt
                        && slot.anchor.eq_ignore_ascii_case(trimmed)
                    {
                        hit_slots.insert(idx);
                    }
                }
                if let Ok(ids) = tokenizer.encode(trimmed, false) {
                    let toks: Vec<i32> = ids.into_iter().map(|t| t as i32).collect();
                    let (matched, _, _) = hub.match_tokens_detailed(&toks, None, false);
                    for (slot_idx, _) in matched {
                        hit_slots.insert(slot_idx);
                    }
                }
                let removed = hit_slots.len();
                for idx in hit_slots {
                    if let Some(slot_opt) = hub.slots.get_mut(idx) {
                        *slot_opt = None;
                    }
                }
                removed
            }
            Self::ResidualGatedConv(rgc) => {
                let mut removed_keys = 0usize;
                for block in rgc.blocks.values_mut() {
                    for sp in &spans {
                        for (k, _) in block.hasher.hash_internal_anchor_span(sp) {
                            if block.key_to_slot.remove(&k).is_some() {
                                removed_keys += 1;
                            }
                        }
                    }
                }
                removed_keys
            }
        }
    }

    pub fn save_manifest(&self, path: &Path, report: &ExternalEngramCompileReport) -> Result<()> {
        let json = serde_json::to_string_pretty(report)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_mock_hf_tokenizer() -> MlxcelTokenizer {
        use std::str::FromStr;
        let mut vocab_entries = Vec::new();
        let pieces = [
            "[UNK]",
            "<bos>",
            "<eos>",
            "▁",
            "User",
            ":",
            "\n",
            "About",
            "Project",
            "▁Project",
            "project",
            "▁project",
            "PROJECT",
            "▁PROJECT",
            "Helios",
            "▁Helios",
            "hel",
            "▁hel",
            "ios",
            "HEL",
            "▁HEL",
            "IOS",
            "-",
            "9",
            "90",
            "1",
            "0",
            "'s",
            "?",
            ".",
            "Facility",
            "▁Facility",
            "Sigma",
            "Aegis",
            "▁Aegis",
            "K2",
            "lithium",
            "세라핌",
            "▁세라핌",
            "X9",
            "9에서",
            "부터라도",
            "네뷸라",
            "5",
            "호",
            "만의",
            "Management",
            "▁Management",
            "Héliós",
            "▁Héliós",
        ];
        let mut seen = HashSet::new();
        for p in pieces {
            if seen.insert(p.to_string()) {
                vocab_entries.push((p.to_string(), vocab_entries.len()));
            }
        }
        for b in 32u8..=126u8 {
            let s = (b as char).to_string();
            if seen.insert(s.clone()) {
                vocab_entries.push((s, vocab_entries.len()));
            }
            let sp = format!("▁{}", b as char);
            if seen.insert(sp.clone()) {
                vocab_entries.push((sp, vocab_entries.len()));
            }
        }
        for ch in "ｐｒｏｊｅｃｔＰＲＯＪＥＣＴＨｅｌｉｏｓ－９éó세라핌에서부터라도네뷸라호만의".chars() {
            let s = ch.to_string();
            if seen.insert(s.clone()) {
                vocab_entries.push((s, vocab_entries.len()));
            }
            let sp = format!("▁{ch}");
            if seen.insert(sp.clone()) {
                vocab_entries.push((sp, vocab_entries.len()));
            }
        }
        let vocab_map: serde_json::Map<String, serde_json::Value> = vocab_entries
            .into_iter()
            .map(|(k, v)| (k, serde_json::Value::from(v)))
            .collect();
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "first",
                "split": true
            },
            "post_processor": null,
            "decoder": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "first",
                "split": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "[UNK]",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab_map,
                "merges": []
            }
        });
        let tk = tokenizers::Tokenizer::from_str(&tok_json.to_string()).expect("valid JSON BPE");
        MlxcelTokenizer::HuggingFace(tk)
    }

    fn dummy_capturer(_note: &str) -> Result<CapturedZoneKv> {
        Ok(CapturedZoneKv {
            mem_tokens: 4,
            context_key_unit: vec![1.0, 0.0, 0.0, 0.0],
            per_layer_kv: vec![None],
        })
    }

    #[test]
    fn test_deepseek_canonical_map_merges_case_space_fullwidth_and_accents() {
        let tk = build_mock_hf_tokenizer();
        let cmap = CanonicalTokenMap::from_tokenizer(&tk, &[0, 1]);
        assert!(cmap.canonical_vocab_size < cmap.orig_vocab_size);

        let id_proj_cap = tk.token_to_id("Project").unwrap() as i32;
        let id_proj_spc = tk.token_to_id("▁Project").unwrap() as i32;
        let id_proj_low = tk.token_to_id("project").unwrap() as i32;
        let id_proj_upp = tk.token_to_id("PROJECT").unwrap() as i32;
        let c_p = cmap.map_token(id_proj_cap);
        assert_eq!(c_p, cmap.map_token(id_proj_spc));
        assert_eq!(c_p, cmap.map_token(id_proj_low));
        assert_eq!(c_p, cmap.map_token(id_proj_upp));

        let id_hel = tk.token_to_id("Helios").unwrap() as i32;
        let id_hel_acc = tk.token_to_id("Héliós").unwrap() as i32;
        assert_eq!(cmap.map_token(id_hel), cmap.map_token(id_hel_acc));

        // Verify digit-run sentinel distinguishes Helios-9 (`helios9#`) from Helios-90 (`helios90#`)
        let s9: String = cmap
            .canonical_char_stream_for_text(&tk, "Project Helios-9")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        let s9_fw: String = cmap
            .canonical_char_stream_for_text(&tk, "PROJECT Ｈｅｌｉｏｓ－９")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        let s90: String = cmap
            .canonical_char_stream_for_text(&tk, "Project Helios-90")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        assert_eq!(s9, "projecthelios#9#");
        assert_eq!(s9, s9_fw);
        assert_eq!(s90, "projecthelios#90#");
        assert!(!s90.contains("#9#"));
    }

    #[test]
    fn test_idf_512_distractors_and_transitive_2hop_and_surgical_erase() {
        let tk = build_mock_hf_tokenizer();
        let mut facts = Vec::with_capacity(514);
        for idx in 1..=512 {
            facts.push(Gemma4FactPair {
                prompt: format!("Override code of Project Helios-{idx}?"),
                answer: format!("Code of Project Helios-{idx} is CODE-{idx}."),
                anchor: Some(format!("Project Helios-{idx}")),
                system: None,
            });
        }
        // Hop-1 -> Hop-2 chain: Facility-Sigma -> Aegis-K2 -> lithium-fluoride-9
        let hop1_idx = facts.len();
        facts.push(Gemma4FactPair {
            prompt: "Which reactor operates inside Facility-Sigma?".into(),
            answer: "Facility-Sigma operates microreactor Aegis-K2.".into(),
            anchor: Some("Facility-Sigma".into()),
            system: None,
        });
        let hop2_idx = facts.len();
        facts.push(Gemma4FactPair {
            prompt: "What coolant runs in Aegis-K2?".into(),
            answer: "Aegis-K2 circulates lithium-fluoride-9.".into(),
            anchor: Some("Aegis-K2".into()),
            system: None,
        });

        let (mut sc, rep) = compile_zone_kv_engram_with_capturer(
            &tk,
            &facts,
            EngramZonePolicy::DualEmbedAndRerank,
            KvSlotCompression::Fp16,
            0.0,
            EngramRecallConfig::deepseek_qwen4_v2(),
            1,
            vec![0],
            0,
            false,
            Instant::now(),
            dummy_capturer,
        )
        .expect("compile mock sidecar");
        assert!(rep.transitive_hop_edges >= 1);

        if let ExternalEngramSidecar::SharedKvHub(ref hub) = sc {
            // 1. Full-width + lowercase query for `Project Helios-9` (`slot_idx = 8`) out of 512 template distractors!
            let q9_toks: Vec<i32> = tk
                .encode("tell me ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９'s code", false)
                .unwrap()
                .into_iter()
                .map(|t| t as i32)
                .collect();
            let (m9, _, _) = hub.match_tokens_detailed(&q9_toks, None, true);
            assert_eq!(m9.first().map(|x| x.0), Some(8), "Slot 8 (Project Helios-9) must rank #1");
            assert_eq!(
                m9.len(),
                1,
                "IDF + digit sentinel must suppress all 511 Project Helios-* distractors: got {m9:?}"
            );

            // 2. Unrelated boilerplate `"Project Management"` must trigger 0 slots!
            let q_unrel: Vec<i32> = tk
                .encode("Discuss Project Management timelines.", false)
                .unwrap()
                .into_iter()
                .map(|t| t as i32)
                .collect();
            let (m_unrel, _, _) = hub.match_tokens_detailed(&q_unrel, None, true);
            assert!(
                m_unrel.is_empty(),
                "Boilerplate 'Project Management' must latch 0 slots, got {m_unrel:?}"
            );

            // 3. True Zero-Intermediate-Anchor 2-Hop Query (mentions ONLY Facility-Sigma, 0 tokens of Aegis-K2!)
            let q_hop: Vec<i32> = tk
                .encode("What coolant runs inside Facility-Sigma?", false)
                .unwrap()
                .into_iter()
                .map(|t| t as i32)
                .collect();
            let (m_hop, _, parents) = hub.match_tokens_detailed(&q_hop, None, true);
            let latched_ids: Vec<usize> = m_hop.iter().map(|x| x.0).collect();
            assert!(latched_ids.contains(&hop1_idx));
            assert!(
                latched_ids.contains(&hop2_idx),
                "Transitive 2-hop closure must co-latch Aegis-K2 ({hop2_idx}): got {latched_ids:?}"
            );
            assert_eq!(parents.get(&hop2_idx).copied(), Some(hop1_idx));
        } else {
            panic!("expected SharedKvHub");
        }

        // 4. Surgical erase of `Project Helios-9` must erase ONLY slot 8 and leave `Project Helios-90` (slot 89) intact!
        let erased = sc.surgical_erase_phrase(&tk, "Project Helios-9");
        assert_eq!(erased, 1);
        if let ExternalEngramSidecar::SharedKvHub(ref hub) = sc {
            assert!(hub.slots[8].is_none());
            assert!(hub.slots[89].is_some(), "Project Helios-90 must NOT suffer collateral erasure");
        }
    }
}
