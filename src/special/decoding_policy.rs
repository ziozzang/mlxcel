// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Model-agnostic, configuration-driven decoding policies.
//!
//! Covers runtime sampling/decoding controls that apply identically across ANY
//! model architecture (Qwen3, Qwen4, Gemma, Llama, DeepSeek, etc.) without
//! modifying model weights, KV cache keys, or batch compatibility:
//!
//! - **Dual-phase thinking temperature** (`think_temp -> answer_temp`), synced
//!   with `mlxcel`'s native `ThinkingState` / `ThinkingMarkers` as well as
//!   optional custom `close_tags`.
//! - **Unicode script logit mask** (`-inf` suppression over named script ranges
//!   such as `cjk`, `kana`, `hangul`, `cyrillic`, `arabic`, or explicit hex
//!   codepoint ranges), working uniformly across Tiktoken, HF BPE, and
//!   SentencePiece tokenizers.
//! - **Default reasoning effort** fallback when a client omits it.

use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::{Arc, OnceLock, RwLock};

use mlxcel_core::sampling::TokenBiasMap;
use serde::{Deserialize, Serialize};

use crate::SamplingConfig;
use crate::server::thinking_budget::{ThinkingPhase, ThinkingState};
use crate::tokenizer::MlxcelTokenizer;

/// Dual-phase thinking temperature schedule (`think_temp` inside reasoning,
/// switching to `answer_temp` once the reasoning block closes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualTempSpec {
    pub think_temp: f32,
    pub answer_temp: f32,
    /// Optional explicit closing delimiter strings (checked when `ThinkingState`
    /// is disabled or uses custom prompt templates). Defaults to `["</think>"]`
    /// when empty and `ThinkingState` is inactive.
    #[serde(default)]
    pub close_tags: Vec<String>,
}

/// Tokenizer- and model-agnostic Unicode script logit mask (`-inf`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ScriptMaskSpec {
    #[serde(default)]
    pub enabled: bool,
    /// Named script presets (`"cjk"`, `"kana"`, `"hangul"`, `"cyrillic"`,
    /// `"arabic"`) or explicit hex codepoint ranges (`"U+3400..U+4DBF"` /
    /// `"0x3040..=0x309F"`). Defaults to `["cjk", "kana"]` when enabled and empty.
    #[serde(default)]
    pub block_ranges: Vec<String>,
}

/// Model-agnostic, hot-reloadable decoding policy.
///
/// Can be configured globally under `defaults` (applying to the base model and
/// all virtual profiles) or defined as a named entry under `policies`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DecodingPolicySpec {
    #[serde(default)]
    pub description: Option<String>,
    /// Default `reasoning_effort` when omitted by the client (e.g. `"off"`, `"high"`).
    #[serde(default)]
    pub default_reasoning_effort: Option<String>,
    /// Optional Unicode script logit mask (`-inf` suppression).
    #[serde(default)]
    pub script_mask: Option<ScriptMaskSpec>,
    /// Optional dual-phase thinking temperature schedule.
    #[serde(default)]
    pub dual_temp: Option<DualTempSpec>,
    /// Optional real-time `/v1/moderations` session identifier attached to this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moderation_session_id: Option<String>,
}

impl DecodingPolicySpec {
    /// Returns `true` if this policy configures no active decoding overrides.
    pub fn is_empty(&self) -> bool {
        self.default_reasoning_effort.is_none()
            && !self.script_mask.as_ref().is_some_and(|m| m.enabled)
            && self.dual_temp.is_none()
            && self.moderation_session_id.is_none()
    }

    /// Overlay `self` on top of `base` (fields set on `self` win; `None`
    /// inherits from `base`).
    pub fn merge_over(&self, base: &Self) -> Self {
        Self {
            description: self.description.clone().or_else(|| base.description.clone()),
            default_reasoning_effort: self
                .default_reasoning_effort
                .clone()
                .or_else(|| base.default_reasoning_effort.clone()),
            script_mask: self
                .script_mask
                .clone()
                .or_else(|| base.script_mask.clone()),
            dual_temp: self.dual_temp.clone().or_else(|| base.dual_temp.clone()),
            moderation_session_id: self
                .moderation_session_id
                .clone()
                .or_else(|| base.moderation_session_id.clone()),
        }
    }
}

/// Parse named script presets and explicit hex ranges into inclusive Unicode
/// scalar ranges.
pub fn parse_unicode_ranges(specs: &[String]) -> Vec<RangeInclusive<u32>> {
    let effective: Vec<&str> = if specs.is_empty() {
        vec!["cjk", "kana"]
    } else {
        specs.iter().map(String::as_str).collect()
    };

    let mut ranges = Vec::new();
    for raw in effective {
        let token = raw.trim().to_ascii_lowercase();
        match token.as_str() {
            "cjk" | "han" | "hanzi" => {
                ranges.push(0x3400..=0x4DBF); // CJK Unified Ideographs Ext A
                ranges.push(0x4E00..=0x9FFF); // CJK Unified Ideographs
                ranges.push(0xF900..=0xFAFF); // CJK Compatibility Ideographs
                ranges.push(0x20000..=0x2A6DF); // CJK Ext B
            }
            "kana" | "japanese_kana" => {
                ranges.push(0x3040..=0x309F); // Hiragana
                ranges.push(0x30A0..=0x30FF); // Katakana
                ranges.push(0x31F0..=0x31FF); // Katakana Phonetic Extensions
            }
            "hangul" | "korean" => {
                ranges.push(0x1100..=0x11FF);
                ranges.push(0x3130..=0x318F);
                ranges.push(0xAC00..=0xD7AF);
            }
            "cyrillic" => {
                ranges.push(0x0400..=0x04FF);
                ranges.push(0x0500..=0x052F);
            }
            "arabic" => {
                ranges.push(0x0600..=0x06FF);
                ranges.push(0x0750..=0x077F);
            }
            other => {
                if let Some(parsed) = parse_hex_range(other) {
                    ranges.push(parsed);
                } else {
                    tracing::warn!(range = %raw, "ignoring unrecognized script_mask block_range");
                }
            }
        }
    }
    ranges
}

fn parse_hex_scalar(s: &str) -> Option<u32> {
    let trimmed = s
        .trim()
        .trim_start_matches("u+")
        .trim_start_matches("0x");
    u32::from_str_radix(trimmed, 16).ok()
}

fn parse_hex_range(s: &str) -> Option<RangeInclusive<u32>> {
    let (lhs, rhs) = s.split_once("..=").or_else(|| s.split_once(".."))?;
    let start = parse_hex_scalar(lhs)?;
    let end = parse_hex_scalar(rhs)?;
    (start <= end).then_some(start..=end)
}

static SCRIPT_MASK_CACHE: OnceLock<RwLock<HashMap<(usize, String), Arc<Vec<i32>>>>> =
    OnceLock::new();

fn script_mask_cache() -> &'static RwLock<HashMap<(usize, String), Arc<Vec<i32>>>> {
    SCRIPT_MASK_CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn canonical_range_key(ranges: &[RangeInclusive<u32>]) -> String {
    let mut pairs: Vec<(u32, u32)> = ranges.iter().map(|r| (*r.start(), *r.end())).collect();
    pairs.sort_unstable();
    pairs.dedup();
    pairs
        .into_iter()
        .map(|(a, b)| format!("{a:x}-{b:x}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Scan `tokenizer` vocabulary once per `(vocab_size, range_set)` and cache
/// matching token IDs for `O(1)` lookup on subsequent requests.
pub fn masked_token_ids(tokenizer: &MlxcelTokenizer, spec: &ScriptMaskSpec) -> Arc<Vec<i32>> {
    let ranges = parse_unicode_ranges(&spec.block_ranges);
    if ranges.is_empty() {
        return Arc::new(Vec::new());
    }
    let vocab = tokenizer.vocab_size();
    let key = (vocab, canonical_range_key(&ranges));

    if let Ok(guard) = script_mask_cache().read()
        && let Some(cached) = guard.get(&key)
    {
        return Arc::clone(cached);
    }

    let mut ids = Vec::with_capacity(vocab / 4);
    for id in 0..vocab {
        if let Ok(piece) = tokenizer.decode(&[id as u32], true)
            && piece.chars().any(|ch| {
                let cp = ch as u32;
                ranges.iter().any(|r| r.contains(&cp))
            })
        {
            ids.push(id as i32);
        }
    }
    tracing::info!(
        masked_tokens = ids.len(),
        vocab_size = vocab,
        ranges = %key.1,
        "built config-driven Unicode script logit mask"
    );

    let arc = Arc::new(ids);
    if let Ok(mut guard) = script_mask_cache().write() {
        guard.insert(key, Arc::clone(&arc));
    }
    arc
}

/// Apply `policy.script_mask` (`-inf` suppression) onto `bias_map` when enabled.
pub fn apply_script_mask(
    policy: &DecodingPolicySpec,
    tokenizer: &MlxcelTokenizer,
    bias_map: &mut TokenBiasMap,
) {
    if let Some(mask) = policy.script_mask.as_ref()
        && mask.enabled
    {
        let ids = masked_token_ids(tokenizer, mask);
        if !ids.is_empty() {
            bias_map.suppress_tokens(&ids);
        }
    }
}

/// Apply initial dual-phase thinking temperature when the client did not pass
/// an explicit `temperature` override.
pub fn apply_initial_dual_temp(
    policy: &DecodingPolicySpec,
    client_explicit_temp: bool,
    primed_open_thinking: bool,
    sampling: &mut SamplingConfig,
) {
    if client_explicit_temp {
        return;
    }
    if let Some(dt) = policy.dual_temp.as_ref() {
        sampling.temperature = if primed_open_thinking {
            dt.think_temp
        } else {
            dt.answer_temp
        };
    }
}

/// Per-step dual-phase temperature updater (model-agnostic).
///
/// Uses `mlxcel`'s native `ThinkingState` phase transitions whenever active
/// (covering every model's inferred `ThinkingMarkers`), and falls back to
/// configured `close_tags` (defaulting to `["</think>"]`) when `ThinkingState`
/// is disabled or custom delimiters are supplied.
pub fn maybe_switch_dual_temp(
    policy: &DecodingPolicySpec,
    thinking: &ThinkingState,
    generated_tokens: &[i32],
    tokenizer: &MlxcelTokenizer,
    sampling: &mut SamplingConfig,
) {
    let Some(dt) = policy.dual_temp.as_ref() else {
        return;
    };

    // 1. Native model-agnostic ThinkingState transition (works with any model's
    // inferred thinking markers: Qwen3/4, DeepSeek, Gemma4, K2-Horizon, etc.).
    if !thinking.is_disabled() {
        let target = match thinking.phase {
            ThinkingPhase::InBlock => dt.think_temp,
            ThinkingPhase::Closed => dt.answer_temp,
            ThinkingPhase::Pending => return,
        };
        if (sampling.temperature - target).abs() > 1e-6 {
            tracing::debug!(
                phase = ?thinking.phase,
                from = sampling.temperature,
                to = target,
                "dual-phase thinking temp switched via ThinkingState"
            );
            sampling.temperature = target;
        }
        return;
    }

    // 2. Fallback delimiter match (when ThinkingState is disabled, e.g. no
    // thinking budget configured or raw completion route).
    if (sampling.temperature - dt.answer_temp).abs() <= 1e-6 {
        return;
    }
    let Some(&last_id) = generated_tokens.last() else {
        return;
    };
    let Ok(piece) = tokenizer.decode(&[last_id as u32], false) else {
        return;
    };
    let matched = if dt.close_tags.is_empty() {
        piece.contains("</think>")
    } else {
        dt.close_tags
            .iter()
            .any(|tag| !tag.is_empty() && piece.contains(tag.as_str()))
    };
    if matched {
        tracing::debug!(
            from = sampling.temperature,
            to = dt.answer_temp,
            "dual-phase thinking temp switched on close delimiter"
        );
        sampling.temperature = dt.answer_temp;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_over_inherits_defaults_and_overrides_specified_fields() {
        let defaults = DecodingPolicySpec {
            description: Some("global".into()),
            default_reasoning_effort: Some("off".into()),
            script_mask: Some(ScriptMaskSpec {
                enabled: true,
                block_ranges: vec!["cjk".into(), "kana".into()],
            }),
            dual_temp: Some(DualTempSpec {
                think_temp: 0.9,
                answer_temp: 0.6,
                close_tags: vec![],
            }),
            moderation_session_id: None,
        };
        let override_policy = DecodingPolicySpec {
            default_reasoning_effort: Some("high".into()),
            script_mask: None,
            dual_temp: None,
            description: None,
            moderation_session_id: None,
        };

        let merged = override_policy.merge_over(&defaults);
        assert_eq!(merged.default_reasoning_effort.as_deref(), Some("high"));
        assert!(merged.script_mask.as_ref().is_some_and(|m| m.enabled));
        assert_eq!(merged.dual_temp.as_ref().map(|d| d.think_temp), Some(0.9));
    }

    #[test]
    fn parse_unicode_ranges_supports_named_and_hex_ranges() {
        let ranges = parse_unicode_ranges(&[
            "cjk".into(),
            "U+3040..U+309F".into(),
            "0x0400..=0x04FF".into(),
        ]);
        assert!(ranges.iter().any(|r| r.contains(&('中' as u32))));
        assert!(ranges.iter().any(|r| r.contains(&('あ' as u32))));
        assert!(ranges.iter().any(|r| r.contains(&('Ж' as u32))));
        assert!(!ranges.iter().any(|r| r.contains(&('한' as u32))));
    }
}
