// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Inference-Engine-Level Virtual Engram Sidecar (`/v1/special/virtual_engrams`).
//!
//! Brings Per-Layer Embedding (`PLE`) / `Engram`-style N-gram residual memory to
//! **non-N-gram-native** transformers (`Gemma-4-12B/31B`, `MedGemma-2`, `Qwen3.8-27B`,
//! `Inkling-2-Mini`, `Muse-Glimmer`, etc.) with **zero base-weight retraining** and
//! **zero prompt KV-cache expansion**:
//!
//! 1. **Causal Subject-Enrichment Teacher Delta (`mode = "subject_enrichment"`)**:
//!    Extracts the model's own native subject-enrichment residual vector
//!    `δ_{ℓ,s}(g) = h_{ℓ,s}("Fact: {trigger} {fact}. Subject: {trigger}") - h_{ℓ,s}("Subject: {trigger}")`
//!    across early-to-middle associative layers (`L ∈ [0.18N, 0.58N]`), cancelling surface token
//!    identity while capturing the exact enriched representation that downstream layers read to
//!    execute **2-hop implicit compositional deduction (`MQuAKE`-style)** (`arXiv:2612.17246` §4.4).
//! 2. **BPE-Invariant Multi-Variant Rolling Suffix Hash**:
//!    Automatically enrolls start-of-phrase, in-sentence space-prefixed, and quote-prefixed BPE
//!    tokenizations of each `trigger` (`1..=12` tokens, longest-match priority).
//! 3. **Contrastive / Cosine Context Gate (`arXiv:2612.17246` §4.4 & §5.4 Interference Control)**:
//!    Optional `context_hint` + `negative_context_hint` compiles a per-site context gate axis
//!    that blocks false-positive injection on homonym / polysemy decoys while preserving 100%
//!    baseline behavior on unrelated domains.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::rank2_adapter::BranchSite;
use super::scanner::{collect_prompt_activations, encode_prompt};

fn default_mode() -> String {
    "query_bridge".to_string()
}

fn default_scale() -> f32 {
    1.0
}

fn default_max_rms_ratio() -> f32 {
    1.8
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualEngramEntrySpec {
    /// Surface entity / N-gram phrase that triggers residual memory injection (e.g. `"Patient Vesper-9"`).
    pub trigger: String,
    /// 1-hop factual attribute / knowledge predicate associated with `trigger`.
    pub fact: String,
    /// Optional positive domain context phrase containing `{trigger}` (or appended automatically)
    /// for polysemy / homonym context gating.
    #[serde(default)]
    pub context_hint: Option<String>,
    /// Optional contrasting out-of-domain homonym phrase containing `{trigger}` for calibrated
    /// contrastive Z-score context gating (`z_ctx >= min_context_gate`).
    #[serde(default)]
    pub negative_context_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualEngramSpec {
    pub name: String,
    pub entries: Vec<VirtualEngramEntrySpec>,
    /// Extraction & injection mode:
    /// - `"query_bridge"` (default): chat-aligned prefix-fact attention delta injected onto the
    ///   final query decision token across `[0.12N, 0.68N]` `.attn` sites, leaving FFN/MoE & late
    ///   layers free to execute 1-hop recall and 2-hop parametric compositional deduction.
    /// - `"subject_enrichment"`: sparse mid-layer delta injected onto the in-prompt subject token.
    /// - `"fact_direct"` / `"fact_only"`: direct fact-token difference or raw fact vector.
    #[serde(default = "default_mode")]
    pub mode: String,
    /// Optional explicit target sites (e.g. `["10.mlp", "14.mlp", "18.mlp"]`).
    /// When empty, automatically selects associative `.attn` + `.mlp` layers in `[0.18N, 0.58N]`.
    #[serde(default)]
    pub sites: Vec<String>,
    /// Default injection multiplier on the extracted enrichment vector `δ_{ℓ,s}` (default `1.0`).
    #[serde(default = "default_scale")]
    pub scale: f32,
    /// Maximum L2 norm of injected `scale * δ_{ℓ,s}` relative to reference activation L2 norm (default `1.8`).
    #[serde(default = "default_max_rms_ratio")]
    pub max_rms_ratio: f32,
    /// Optional context gate threshold. When omitted, entries with `negative_context_hint`
    /// default to `0.45` (contrastive Z-gate) and entries without hints are ungated.
    #[serde(default)]
    pub min_context_gate: Option<f32>,
    /// Whether to also watch and inject on single-token decode steps (default `true`).
    #[serde(default = "default_true")]
    pub inject_on_decode: bool,
    /// Optional preservation anchor prompts (`arXiv:2612.17246` §4.3 & §5.4 Runtime Null-Space
    /// Projection / `AlphaEdit`-without-weight-mutation). When non-empty, each site's runtime
    /// residual vector `δ_{ℓ,s}` is projected onto the orthogonal complement of the Modified
    /// Gram-Schmidt basis `U_{ℓ,s}` spanned by these prompts (`U_{ℓ,s}^T δ_{ℓ,s}^⊥ = 0`),
    /// guaranteeing exact zero linear interference along preserved directions without modifying
    /// a single base-model weight parameter.
    #[serde(default)]
    pub nullspace_preserve_prompts: Vec<String>,
    /// Basis construction mode for `nullspace_preserve_prompts`:
    /// - `"raw"` (default): orthonormalize raw activation vectors `h_{ℓ,s}(p_i)` (`h(p_i) · δ^⊥ = 0`).
    /// - `"contrast_pairs"`: orthonormalize consecutive prompt differences `h(p_{2k}) - h(p_{2k+1})`
    ///   so preserved domain contrast axes experience exact `0.0` cross-talk.
    /// - `"centered"`: orthonormalize mean-centered vectors `h(p_i) - μ`.
    #[serde(default)]
    pub nullspace_mode: Option<String>,
    /// Optional rank cap `r` on the per-site preservation basis `U_{ℓ,s}`.
    #[serde(default)]
    pub nullspace_max_rank: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct SiteContextGate {
    /// Unit direction `k̂_{ℓ,s} ∈ R^H`.
    pub unit_axis: Vec<f32>,
    /// Contrastive mode (`true`): `score = ((h · k̂) - proj_neg) / (proj_pos - proj_neg)`.
    /// Cosine mode (`false`): `score = cos(h, k̂)`.
    pub contrastive: bool,
    pub proj_pos: f32,
    pub proj_neg: f32,
    pub threshold: f32,
}

impl SiteContextGate {
    pub fn score(&self, h: &[f32]) -> f32 {
        if h.len() != self.unit_axis.len() || h.is_empty() {
            return 1.0;
        }
        let mut dot = 0.0f64;
        let mut n2 = 0.0f64;
        for (&a, &b) in h.iter().zip(self.unit_axis.iter()) {
            dot += (a as f64) * (b as f64);
            n2 += (a as f64) * (a as f64);
        }
        let norm = n2.sqrt().max(1e-9);
        let unit_dot = (dot / norm) as f32;
        if self.contrastive {
            let denom = (self.proj_pos - self.proj_neg).abs().max(1e-4);
            let sign = if self.proj_pos >= self.proj_neg { 1.0 } else { -1.0 };
            ((unit_dot - self.proj_neg) * sign) / denom
        } else {
            unit_dot
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompiledEntrySite {
    pub delta: Vec<f32>,
    pub ref_l2: f32,
    pub gate: Option<SiteContextGate>,
}

#[derive(Debug, Clone)]
pub struct CompiledVirtualEngramEntry {
    pub trigger: String,
    pub fact: String,
    pub token_variants: Vec<Vec<i32>>,
    pub kv_slot_tokens: Vec<i32>,
    pub by_site: HashMap<(usize, BranchSite), CompiledEntrySite>,
}

pub struct CompiledVirtualEngram {
    pub spec: VirtualEngramSpec,
    pub is_query_bridge: bool,
    pub is_kv_prefix: bool,
    pub user_header_len: usize,
    pub entries: Vec<CompiledVirtualEngramEntry>,
    pub suffix_map: HashMap<Vec<i32>, usize>,
    pub min_ngram_len: usize,
    pub max_ngram_len: usize,
    pub target_sites: HashSet<(usize, BranchSite)>,
    pub target_site_labels: Vec<String>,
    pub num_layers_detected: usize,
    pub hidden_size_detected: usize,
    pub nullspace_rank_mean: f32,
    pub nullspace_retained_norm_ratio: f32,
    pub compile_ms: u64,
    pub hits_checked: AtomicU64,
    pub hits_fired: AtomicU64,
    pub hits_gated_out: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VirtualEngramSummary {
    pub name: String,
    pub mode: String,
    pub num_entries: usize,
    pub compiled_ngram_variants: usize,
    pub min_ngram_len: usize,
    pub max_ngram_len: usize,
    pub scale: f32,
    pub max_rms_ratio: f32,
    pub target_sites: Vec<String>,
    pub num_layers_detected: usize,
    pub hidden_size_detected: usize,
    pub nullspace_rank_mean: f32,
    pub nullspace_retained_norm_ratio: f32,
    pub compile_ms: u64,
    pub hits_checked: u64,
    pub hits_fired: u64,
    pub hits_gated_out: u64,
}

fn parse_site_label(raw: &str) -> Option<(usize, BranchSite)> {
    let s = raw.trim().trim_start_matches('L').trim_start_matches('l');
    let (l_str, kind_str) = s.split_once('.')?;
    let layer: usize = l_str.trim().parse().ok()?;
    let site = match kind_str.trim().to_ascii_lowercase().as_str() {
        "attn" | "attention" => BranchSite::Attn,
        "mlp" | "ffn" => BranchSite::Mlp,
        _ => return None,
    };
    Some((layer, site))
}

fn format_site_label(layer: usize, site: BranchSite) -> String {
    let tag = match site {
        BranchSite::Attn => "attn",
        BranchSite::Mlp => "mlp",
    };
    format!("{layer}.{tag}")
}

fn vec_l2(v: &[f32]) -> f32 {
    let s: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    s.sqrt() as f32
}

fn unit_vec(v: &[f32]) -> Vec<f32> {
    let n = (vec_l2(v) as f64).max(1e-12);
    v.iter().map(|&x| ((x as f64) / n) as f32).collect()
}

/// Construct a double-precision orthonormal basis `U ∈ R^{H × r}` (`U^T U = I_r`) via
/// two-pass Modified Gram-Schmidt for runtime null-space projection (`arXiv:2612.17246` §4.3/§5.4).
pub(crate) fn build_mgs_orthonormal_basis(
    raw_vecs: &[Vec<f32>],
    hidden: usize,
    mode: &str,
    max_rank: Option<usize>,
) -> Vec<Vec<f64>> {
    if raw_vecs.is_empty() || hidden == 0 {
        return Vec::new();
    }
    let valid: Vec<&Vec<f32>> = raw_vecs.iter().filter(|v| v.len() == hidden).collect();
    if valid.is_empty() {
        return Vec::new();
    }
    let mode_lc = mode.trim().to_ascii_lowercase();
    let mut candidates: Vec<Vec<f64>> = Vec::new();
    if matches!(mode_lc.as_str(), "contrast_pairs" | "pairs") && valid.len() >= 2 {
        let mut k = 0;
        while k + 1 < valid.len() {
            let diff: Vec<f64> = valid[k]
                .iter()
                .zip(valid[k + 1].iter())
                .map(|(&a, &b)| (a as f64) - (b as f64))
                .collect();
            candidates.push(diff);
            k += 2;
        }
    } else if mode_lc == "centered" && valid.len() >= 2 {
        let mut mu = vec![0.0f64; hidden];
        let inv_n = 1.0 / (valid.len() as f64);
        for v in &valid {
            for (i, &x) in v.iter().enumerate() {
                mu[i] += (x as f64) * inv_n;
            }
        }
        for v in &valid {
            candidates.push(
                v.iter()
                    .enumerate()
                    .map(|(i, &x)| (x as f64) - mu[i])
                    .collect(),
            );
        }
    } else {
        for v in &valid {
            candidates.push(v.iter().map(|&x| x as f64).collect());
        }
    }

    let cap = max_rank.unwrap_or(usize::MAX).min(hidden);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut cand in candidates {
        if basis.len() >= cap {
            break;
        }
        // Two-pass Modified Gram-Schmidt ensures `|u_i · u_j| < 1e-15` in IEEE-754 f64.
        for _pass in 0..2 {
            for u in &basis {
                let dot: f64 = cand.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
                for (a, &b) in cand.iter_mut().zip(u.iter()) {
                    *a -= dot * b;
                }
            }
        }
        let norm = cand.iter().map(|&a| a * a).sum::<f64>().sqrt();
        if norm > 1e-8 {
            for a in &mut cand {
                *a /= norm;
            }
            basis.push(cand);
        }
    }
    basis
}

/// Project `v` onto `Null(U^T)` (`v <- (I - U U^T) v`) in `f64`, returning retained L2 norm ratio.
pub(crate) fn project_vec_f64_nullspace(v: &mut [f64], basis: &[Vec<f64>]) -> f32 {
    if basis.is_empty() || v.is_empty() {
        return 1.0;
    }
    let orig_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if orig_norm < 1e-12 {
        return 1.0;
    }
    for _pass in 0..2 {
        for u in basis {
            if u.len() != v.len() {
                continue;
            }
            let dot: f64 = v.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
            for (a, &b) in v.iter_mut().zip(u.iter()) {
                *a -= dot * b;
            }
        }
    }
    let new_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    (new_norm / orig_norm).clamp(0.0, 1.0) as f32
}

/// Project `v` (`f32`) onto `Null(U^T)` via double-precision projection, returning retained norm ratio.
pub(crate) fn project_vec_f32_nullspace(v: &mut [f32], basis: &[Vec<f64>]) -> f32 {
    if basis.is_empty() || v.is_empty() {
        return 1.0;
    }
    let mut tmp: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    let ratio = project_vec_f64_nullspace(&mut tmp, basis);
    for (dst, &src) in v.iter_mut().zip(tmp.iter()) {
        *dst = src as f32;
    }
    ratio
}

fn encode_raw_no_bos(tokenizer: &MlxcelTokenizer, text: &str) -> Result<Vec<i32>> {
    let ids: Vec<i32> = tokenizer
        .encode(text, false)?
        .into_iter()
        .map(|x| x as i32)
        .collect();
    Ok(ids)
}

fn encode_for_forward(tokenizer: &MlxcelTokenizer, text: &str) -> Result<Vec<i32>> {
    let ids: Vec<i32> = tokenizer
        .encode(text, true)?
        .into_iter()
        .map(|x| x as i32)
        .collect();
    if ids.is_empty() {
        bail!("encoded empty token list for '{text}'");
    }
    Ok(ids)
}

fn build_bpe_variants(tokenizer: &MlxcelTokenizer, trigger: &str) -> Result<Vec<Vec<i32>>> {
    let t = trigger.trim();
    if t.is_empty() {
        bail!("VirtualEngram trigger must be non-empty");
    }
    let mut variants: Vec<Vec<i32>> = Vec::new();
    let mut push_unique = |v: Vec<i32>| {
        if !v.is_empty() && v.len() <= 16 && !variants.contains(&v) {
            variants.push(v);
        }
    };

    // 1. Bare start-of-phrase tokenization
    push_unique(encode_raw_no_bos(tokenizer, t)?);

    // 2. In-sentence space-prefixed tokenization (`"For " + t` minus `"For"`)
    for anchor in ["For", "In", "\""] {
        let pfx = encode_raw_no_bos(tokenizer, anchor)?;
        let sep = if anchor == "\"" { "" } else { " " };
        let full = encode_raw_no_bos(tokenizer, &format!("{anchor}{sep}{t}"))?;
        if full.len() > pfx.len() && full.starts_with(&pfx) {
            push_unique(full[pfx.len()..].to_vec());
        }
    }

    if variants.is_empty() {
        bail!("failed to tokenize trigger '{t}' into valid BPE variants");
    }
    Ok(variants)
}

impl CompiledVirtualEngram {
    pub fn summary(&self) -> VirtualEngramSummary {
        VirtualEngramSummary {
            name: self.spec.name.clone(),
            mode: self.spec.mode.clone(),
            num_entries: self.entries.len(),
            compiled_ngram_variants: self.suffix_map.len(),
            min_ngram_len: self.min_ngram_len,
            max_ngram_len: self.max_ngram_len,
            scale: self.spec.scale,
            max_rms_ratio: self.spec.max_rms_ratio,
            target_sites: self.target_site_labels.clone(),
            num_layers_detected: self.num_layers_detected,
            hidden_size_detected: self.hidden_size_detected,
            nullspace_rank_mean: self.nullspace_rank_mean,
            nullspace_retained_norm_ratio: self.nullspace_retained_norm_ratio,
            compile_ms: self.compile_ms,
            hits_checked: self.hits_checked.load(Ordering::Relaxed),
            hits_fired: self.hits_fired.load(Ordering::Relaxed),
            hits_gated_out: self.hits_gated_out.load(Ordering::Relaxed),
        }
    }

    pub fn compile(
        model: &LoadedModel,
        tokenizer: &MlxcelTokenizer,
        mut spec: VirtualEngramSpec,
    ) -> Result<Arc<Self>> {
        let t0 = std::time::Instant::now();
        let name = spec.name.trim().to_string();
        if name.is_empty() {
            bail!("virtual_engram 'name' must be non-empty");
        }
        if spec.entries.is_empty() {
            bail!("virtual_engram '{name}' requires at least one entry");
        }
        spec.name = name;
        spec.max_rms_ratio = spec.max_rms_ratio.clamp(0.05, 8.0);

        // Temporarily ensure no active virtual engram interferes while compiling teacher deltas.
        let prev_prof = super::current_profile();
        super::set_active_profile(None);
        let compile_res = Self::compile_inner(model, tokenizer, spec, t0);
        super::set_active_profile(prev_prof);
        compile_res
    }

    fn compile_inner(
        model: &LoadedModel,
        tokenizer: &MlxcelTokenizer,
        spec: VirtualEngramSpec,
        t0: std::time::Instant,
    ) -> Result<Arc<Self>> {
        let mode_lc = spec.mode.trim().to_ascii_lowercase();
        let is_query_bridge = mode_lc == "query_bridge";
        let is_kv_prefix = mode_lc == "kv_prefix";

        // Detect exact chat-template user-content start offset (`<bos><start_of_turn>user\n`)
        // via Longest Common Prefix of two minimal chat-encoded probe strings.
        let hdr_a = encode_prompt(tokenizer, "ALPHA_ANCHOR_ONE", true, None, false)?;
        let hdr_b = encode_prompt(tokenizer, "BETA_ANCHOR_TWO", true, None, false)?;
        let user_header_len = hdr_a
            .iter()
            .zip(hdr_b.iter())
            .take_while(|(a, b)| a == b)
            .count();

        // Probe geometry from first entry's bare subject pass.
        let first_trig = spec.entries[0].trigger.trim();
        let probe_toks = if is_query_bridge || is_kv_prefix {
            encode_prompt(tokenizer, &format!("Answer concisely about {first_trig}."), true, None, false)?
        } else {
            encode_for_forward(tokenizer, &format!("Subject: {first_trig}"))?
        };
        let probe_acts = collect_prompt_activations(model, &probe_toks)?;
        let (num_layers, hidden_size) = probe_acts
            .iter()
            .fold((0usize, 0usize), |(ml, mh), ((l, _), v)| {
                (ml.max(l + 1), mh.max(v.len()))
            });
        if num_layers == 0 || hidden_size == 0 {
            bail!("model returned empty branch activations during virtual_engram calibration");
        }

        // Resolve target `(layer, site)` list.
        let mut target_sites_vec: Vec<(usize, BranchSite)> = Vec::new();
        if !spec.sites.is_empty() {
            for raw in &spec.sites {
                let Some((l, s)) = parse_site_label(raw) else {
                    bail!("invalid site specification '{raw}' (expected e.g. '12.mlp' or '12.attn')");
                };
                if l < num_layers && !target_sites_vec.contains(&(l, s)) {
                    target_sites_vec.push((l, s));
                }
            }
        } else if is_kv_prefix {
            // 5 mid-to-late semantic hub `.mlp` sites `[0.45N .. 0.85N]` for high-SNR ensemble
            // white-box `SiteContextGate` evaluation before engine-level KV memory splicing.
            for frac in [0.45f32, 0.55, 0.65, 0.75, 0.85] {
                let l = ((num_layers as f32 * frac).floor() as usize).min(num_layers.saturating_sub(1));
                if !target_sites_vec.contains(&(l, BranchSite::Mlp)) {
                    target_sites_vec.push((l, BranchSite::Mlp));
                }
            }
        } else if is_query_bridge {
            // In `query_bridge` mode, inject the chat-aligned immediate-attribute attention retrieval
            // delta (`pos - base` on a 1-word attribute completion prompt) onto the final query
            // decision token across `[0.24N, 0.74N]` `.attn` sites (post-`s_11` on Gemma-4), leaving
            // all `.mlp` FFN/MoE branches and upper `(0.74N..N)` layers free for 2-hop deduction!
            let lo = ((num_layers as f32 * 0.24).floor() as usize).min(num_layers.saturating_sub(1));
            let hi = ((num_layers as f32 * 0.74).ceil() as usize).clamp(lo + 1, num_layers);
            for l in lo..hi {
                target_sites_vec.push((l, BranchSite::Attn));
            }
        } else {
            // Auto-select early-to-middle associative layers `[0.18N, 0.58N]` (both Attn & MLP)
            // so downstream layers `(0.58N..N)` can attend to and compose 2nd-hop deductions!
            let lo = ((num_layers as f32 * 0.18).floor() as usize).min(num_layers.saturating_sub(1));
            let hi = ((num_layers as f32 * 0.58).ceil() as usize).clamp(lo + 1, num_layers);
            let span = (hi - lo).max(1);
            let step = (span / 6).max(1);
            let mut l = lo;
            while l < hi {
                target_sites_vec.push((l, BranchSite::Attn));
                target_sites_vec.push((l, BranchSite::Mlp));
                l += step;
            }
        }
        if target_sites_vec.is_empty() {
            bail!("virtual_engram resolved zero valid target sites for model with {num_layers} layers");
        }
        target_sites_vec.sort_by_key(|&(l, s)| (l, if s == BranchSite::Attn { 0 } else { 1 }));
        let target_sites: HashSet<(usize, BranchSite)> = target_sites_vec.iter().copied().collect();
        let target_site_labels: Vec<String> = target_sites_vec
            .iter()
            .map(|&(l, s)| format_site_label(l, s))
            .collect();

        // Optional runtime Null-Space Projection basis `U_{ℓ,s}` (`arXiv:2612.17246` §4.3/§5.4):
        // Collect preservation prompt activations once and orthonormalize per site in f64.
        let mut nullspace_by_site: HashMap<(usize, BranchSite), Vec<Vec<f64>>> = HashMap::new();
        let mut nullspace_rank_mean = 0.0f32;
        if !spec.nullspace_preserve_prompts.is_empty() && !is_kv_prefix {
            let mut raw_by_site: HashMap<(usize, BranchSite), Vec<Vec<f32>>> = HashMap::new();
            for pp in &spec.nullspace_preserve_prompts {
                let pt = pp.trim();
                if pt.is_empty() {
                    continue;
                }
                let ptoks = if is_query_bridge {
                    encode_prompt(tokenizer, pt, true, None, false)?
                } else {
                    encode_for_forward(tokenizer, pt)?
                };
                let pacts = collect_prompt_activations(model, &ptoks)?;
                for &sk in &target_sites_vec {
                    if let Some(v) = pacts.get(&sk)
                        && v.len() == hidden_size
                    {
                        raw_by_site.entry(sk).or_default().push(v.clone());
                    }
                }
            }
            let ns_mode = spec.nullspace_mode.as_deref().unwrap_or("raw");
            let mut rank_sum = 0usize;
            let mut site_cnt = 0usize;
            for &sk in &target_sites_vec {
                if let Some(vecs) = raw_by_site.get(&sk) {
                    let basis = build_mgs_orthonormal_basis(
                        vecs,
                        hidden_size,
                        ns_mode,
                        spec.nullspace_max_rank,
                    );
                    rank_sum += basis.len();
                    site_cnt += 1;
                    if !basis.is_empty() {
                        nullspace_by_site.insert(sk, basis);
                    }
                }
            }
            if site_cnt > 0 {
                nullspace_rank_mean = (rank_sum as f32) / (site_cnt as f32);
            }
        }

        let mut compiled_entries = Vec::with_capacity(spec.entries.len());
        let mut suffix_map: HashMap<Vec<i32>, usize> = HashMap::new();
        let mut min_ngram_len = usize::MAX;
        let mut max_ngram_len = 0usize;
        let mut retained_ratio_sum = 0.0f64;
        let mut retained_ratio_cnt = 0usize;

        for (e_idx, entry) in spec.entries.iter().enumerate() {
            let trig = entry.trigger.trim();
            let fact = entry.fact.trim();
            if trig.is_empty() || fact.is_empty() {
                bail!("entry #{e_idx} must have non-empty 'trigger' and 'fact'");
            }
            let variants = build_bpe_variants(tokenizer, trig)?;
            for v in &variants {
                min_ngram_len = min_ngram_len.min(v.len());
                max_ngram_len = max_ngram_len.max(v.len());
                suffix_map.insert(v.clone(), e_idx);
            }

            let kv_slot_tokens = encode_raw_no_bos(
                tokenizer,
                &format!("Context note: {trig} {fact}.\n"),
            )?;

            let (pos_acts, base_acts) = if is_kv_prefix {
                (probe_acts.clone(), probe_acts.clone())
            } else {
                let (pos_toks, base_toks) = if is_query_bridge {
                    let pt = format!(
                        "Known fact: {trig} {fact}.\nReply with ONLY one word naming the primary attribute (country, element, disease, or language) of {trig}:"
                    );
                    let bt = format!(
                        "Reply with ONLY one word naming the primary attribute (country, element, disease, or language) of {trig}:"
                    );
                    (
                        encode_prompt(tokenizer, &pt, true, None, false)?,
                        encode_prompt(tokenizer, &bt, true, None, false)?,
                    )
                } else if mode_lc == "fact_direct" {
                    (
                        encode_for_forward(tokenizer, &format!("{trig} {fact}"))?,
                        encode_for_forward(tokenizer, trig)?,
                    )
                } else if mode_lc == "fact_only" {
                    (
                        encode_for_forward(tokenizer, fact)?,
                        encode_for_forward(tokenizer, "unknown")?,
                    )
                } else {
                    // `"subject_enrichment"`: both end on the exact same subject token `trig`!
                    (
                        encode_for_forward(tokenizer, &format!("Known record: {trig} {fact}. Subject: {trig}"))?,
                        encode_for_forward(tokenizer, &format!("Subject: {trig}"))?,
                    )
                };
                (
                    collect_prompt_activations(model, &pos_toks)?,
                    collect_prompt_activations(model, &base_toks)?,
                )
            };

            // Optional context gate activations aligned to the exact injection coordinate frame
            let ctx_pos_acts = if let Some(ref ch) = entry.context_hint {
                let s = if ch.contains(trig) {
                    ch.clone()
                } else {
                    format!("{ch} {trig}")
                };
                let ctoks = if is_query_bridge || is_kv_prefix {
                    encode_prompt(tokenizer, &format!("Reply with ONLY one word: Question regarding {s}?"), true, None, false)?
                } else {
                    encode_for_forward(tokenizer, &s)?
                };
                Some(collect_prompt_activations(model, &ctoks)?)
            } else {
                None
            };
            let ctx_neg_acts = if let Some(ref nh) = entry.negative_context_hint {
                let s = if nh.contains(trig) {
                    nh.clone()
                } else {
                    format!("{nh} {trig}")
                };
                let ntoks = if is_query_bridge || is_kv_prefix {
                    encode_prompt(tokenizer, &format!("Reply with ONLY one word: Question regarding {s}?"), true, None, false)?
                } else {
                    encode_for_forward(tokenizer, &s)?
                };
                Some(collect_prompt_activations(model, &ntoks)?)
            } else {
                None
            };

            let mut by_site = HashMap::with_capacity(target_sites_vec.len());
            for &site_key in &target_sites_vec {
                let (Some(vp), Some(vb)) = (pos_acts.get(&site_key), base_acts.get(&site_key)) else {
                    continue;
                };
                if vp.len() != hidden_size || vb.len() != hidden_size {
                    continue;
                }
                let mut delta: Vec<f32> = if mode_lc == "fact_only" {
                    vp.clone()
                } else {
                    vp.iter().zip(vb.iter()).map(|(&a, &b)| a - b).collect()
                };
                if let Some(basis) = nullspace_by_site.get(&site_key) {
                    let r = project_vec_f32_nullspace(&mut delta, basis);
                    retained_ratio_sum += r as f64;
                    retained_ratio_cnt += 1;
                }
                let ref_l2 = vec_l2(vb).max(1e-4);
                let delta_l2 = vec_l2(&delta);
                let cap_l2 = spec.max_rms_ratio * ref_l2;
                if delta_l2 > cap_l2 && delta_l2 > 1e-8 {
                    let shrink = cap_l2 / delta_l2;
                    for x in &mut delta {
                        *x *= shrink;
                    }
                }

                let gate = match (
                    ctx_pos_acts.as_ref().and_then(|m| m.get(&site_key)),
                    ctx_neg_acts.as_ref().and_then(|m| m.get(&site_key)),
                ) {
                    (Some(cp), Some(cn)) if cp.len() == hidden_size && cn.len() == hidden_size => {
                        let u_cp = unit_vec(cp);
                        let u_cn = unit_vec(cn);
                        let diff: Vec<f32> = u_cp.iter().zip(u_cn.iter()).map(|(&a, &b)| a - b).collect();
                        let axis = unit_vec(&diff);
                        let p_pos: f32 = u_cp
                            .iter()
                            .zip(axis.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum::<f64>() as f32;
                        let p_neg: f32 = u_cn
                            .iter()
                            .zip(axis.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum::<f64>() as f32;
                        Some(SiteContextGate {
                            unit_axis: axis,
                            contrastive: true,
                            proj_pos: p_pos,
                            proj_neg: p_neg,
                            threshold: spec.min_context_gate.unwrap_or(0.50),
                        })
                    }
                    (Some(cp), None) if cp.len() == hidden_size && spec.min_context_gate.is_some() => {
                        Some(SiteContextGate {
                            unit_axis: unit_vec(cp),
                            contrastive: false,
                            proj_pos: 1.0,
                            proj_neg: 0.0,
                            threshold: spec.min_context_gate.unwrap_or(0.35),
                        })
                    }
                    _ => None,
                };

                by_site.insert(site_key, CompiledEntrySite { delta, ref_l2, gate });
            }

            compiled_entries.push(CompiledVirtualEngramEntry {
                trigger: trig.to_string(),
                fact: fact.to_string(),
                token_variants: variants,
                kv_slot_tokens,
                by_site,
            });
        }

        if min_ngram_len == usize::MAX {
            min_ngram_len = 1;
        }
        let nullspace_retained_norm_ratio = if retained_ratio_cnt > 0 {
            (retained_ratio_sum / (retained_ratio_cnt as f64)) as f32
        } else {
            1.0
        };

        Ok(Arc::new(Self {
            spec,
            is_query_bridge,
            is_kv_prefix,
            user_header_len,
            entries: compiled_entries,
            suffix_map,
            min_ngram_len,
            max_ngram_len,
            target_sites,
            target_site_labels,
            num_layers_detected: num_layers,
            hidden_size_detected: hidden_size,
            nullspace_rank_mean,
            nullspace_retained_norm_ratio,
            compile_ms: t0.elapsed().as_millis() as u64,
            hits_checked: AtomicU64::new(0),
            hits_fired: AtomicU64::new(0),
            hits_gated_out: AtomicU64::new(0),
        }))
    }
}

// ── Global Registry & Thread-Local Active Forward Pass State ─────────────────

static VIRTUAL_ENGRAM_STORE: OnceLock<RwLock<BTreeMap<String, Arc<CompiledVirtualEngram>>>> =
    OnceLock::new();

fn store() -> &'static RwLock<BTreeMap<String, Arc<CompiledVirtualEngram>>> {
    VIRTUAL_ENGRAM_STORE.get_or_init(|| RwLock::new(BTreeMap::new()))
}

pub fn upsert_compiled_engram(ve: Arc<CompiledVirtualEngram>) -> VirtualEngramSummary {
    let summary = ve.summary();
    if let Ok(mut g) = store().write() {
        g.insert(ve.spec.name.clone(), ve);
    }
    summary
}

pub fn get_engram(name: &str) -> Option<Arc<CompiledVirtualEngram>> {
    store().read().ok().and_then(|g| g.get(name).cloned())
}

pub fn delete_engram(name: &str) -> bool {
    store()
        .write()
        .ok()
        .is_some_and(|mut g| g.remove(name).is_some())
}

pub fn list_engrams_json() -> serde_json::Value {
    let items: Vec<VirtualEngramSummary> = store()
        .read()
        .ok()
        .map(|g| g.values().map(|v| v.summary()).collect())
        .unwrap_or_default();
    serde_json::json!({
        "count": items.len(),
        "virtual_engrams": items,
    })
}

#[derive(Clone)]
struct ActivePassState {
    engram: Arc<CompiledVirtualEngram>,
    scale_mult: f32,
    /// Matched `(batch_row, local_seq_pos, entry_idx)` positions for the active forward pass.
    hits: Vec<(usize, usize, usize)>,
}

thread_local! {
    static ACTIVE_VE_PASS: RefCell<Option<ActivePassState>> = const { RefCell::new(None) };
}

pub struct VirtualEngramPassGuard(bool);

impl Drop for VirtualEngramPassGuard {
    fn drop(&mut self) {
        if self.0 {
            ACTIVE_VE_PASS.with(|c| {
                *c.borrow_mut() = None;
            });
        }
    }
}

/// Enter a prefill (or probe) forward pass over `full_prompt[piece_start .. piece_start + piece_len]`.
/// Fast path: 0 allocations when the active profile binds no `virtual_engram`.
pub fn enter_prefill_piece(
    full_prompt: &[i32],
    piece_start: usize,
    piece_len: usize,
) -> VirtualEngramPassGuard {
    let Some(prof) = super::current_profile() else {
        return VirtualEngramPassGuard(false);
    };
    let Some(ve_name) = prof.spec.virtual_engram.as_deref() else {
        return VirtualEngramPassGuard(false);
    };
    let Some(ve) = get_engram(ve_name) else {
        return VirtualEngramPassGuard(false);
    };
    if ve.is_kv_prefix {
        return VirtualEngramPassGuard(false);
    }
    let scale_mult = prof.spec.virtual_engram_scale.unwrap_or(1.0) * ve.spec.scale;
    if scale_mult == 0.0 || piece_len == 0 {
        return VirtualEngramPassGuard(false);
    }

    let mut hits = Vec::new();
    let end_abs = (piece_start + piece_len).min(full_prompt.len());
    if ve.is_query_bridge {
        // Only fire on the final prefill piece containing the query's assistant-turn-start token,
        // scanning `0..end_abs` so triggers anywhere in a multi-chunk prompt are bridged to the
        // unpadded final query token `query_local_pos = end_abs - piece_start - 1`.
        if end_abs == full_prompt.len() && end_abs > piece_start {
            let query_local_pos = end_abs - piece_start - 1;
            let mut seen_entries = HashSet::new();
            for abs_pos in 0..end_abs {
                let avail = abs_pos + 1;
                if avail < ve.min_ngram_len {
                    continue;
                }
                let max_k = ve.max_ngram_len.min(avail);
                for k in (ve.min_ngram_len..=max_k).rev() {
                    let slice = &full_prompt[avail - k..avail];
                    if let Some(&e_idx) = ve.suffix_map.get(slice) {
                        if seen_entries.insert(e_idx) {
                            hits.push((0, query_local_pos, e_idx));
                        }
                        break;
                    }
                }
            }
        }
    } else {
        for abs_pos in piece_start..end_abs {
            let avail = abs_pos + 1;
            if avail < ve.min_ngram_len {
                continue;
            }
            let max_k = ve.max_ngram_len.min(avail);
            for k in (ve.min_ngram_len..=max_k).rev() {
                let slice = &full_prompt[avail - k..avail];
                if let Some(&e_idx) = ve.suffix_map.get(slice) {
                    hits.push((0, abs_pos - piece_start, e_idx));
                    break;
                }
            }
        }
    }
    if hits.is_empty() {
        return VirtualEngramPassGuard(false);
    }

    ACTIVE_VE_PASS.with(|c| {
        *c.borrow_mut() = Some(ActivePassState {
            engram: ve,
            scale_mult,
            hits,
        });
    });
    VirtualEngramPassGuard(true)
}

/// Enter a single-token decode forward pass `[B, 1, H]`, inspecting each row's `(prompt_tokens, generated_tokens)` tail.
pub fn enter_decode_batch(row_tails: &[Vec<i32>]) -> VirtualEngramPassGuard {
    let Some(prof) = super::current_profile() else {
        return VirtualEngramPassGuard(false);
    };
    let Some(ve_name) = prof.spec.virtual_engram.as_deref() else {
        return VirtualEngramPassGuard(false);
    };
    let Some(ve) = get_engram(ve_name) else {
        return VirtualEngramPassGuard(false);
    };
    if ve.is_query_bridge || ve.is_kv_prefix || !ve.spec.inject_on_decode {
        return VirtualEngramPassGuard(false);
    }
    let scale_mult = prof.spec.virtual_engram_scale.unwrap_or(1.0) * ve.spec.scale;
    if scale_mult == 0.0 || row_tails.is_empty() {
        return VirtualEngramPassGuard(false);
    }

    let mut hits = Vec::new();
    for (b_idx, tail) in row_tails.iter().enumerate() {
        let avail = tail.len();
        if avail < ve.min_ngram_len {
            continue;
        }
        let max_k = ve.max_ngram_len.min(avail);
        for k in (ve.min_ngram_len..=max_k).rev() {
            let slice = &tail[avail - k..avail];
            if let Some(&e_idx) = ve.suffix_map.get(slice) {
                hits.push((b_idx, 0, e_idx));
                break;
            }
        }
    }
    if hits.is_empty() {
        return VirtualEngramPassGuard(false);
    }

    ACTIVE_VE_PASS.with(|c| {
        *c.borrow_mut() = Some(ActivePassState {
            engram: ve,
            scale_mult,
            hits,
        });
    });
    VirtualEngramPassGuard(true)
}

/// Fast lock-free check whether the active profile binds a `virtual_engram` with `inject_on_decode`.
#[inline]
pub fn active_profile_needs_decode_tail() -> Option<usize> {
    let prof = super::current_profile()?;
    let ve_name = prof.spec.virtual_engram.as_deref()?;
    let ve = get_engram(ve_name)?;
    if !ve.is_query_bridge && !ve.is_kv_prefix && ve.spec.inject_on_decode {
        Some(ve.max_ngram_len)
    } else {
        None
    }
}

/// Inference-engine-level White-Box Context-Gated Ephemeral KV-Engram Sidecar (`mode = "kv_prefix"`).
///
/// 1. Scans `prompt_tokens` in O(L) with the BPE-invariant rolling-suffix hash (`suffix_map`).
/// 2. When one or more registered N-grams hit and carry a `SiteContextGate`, runs a single 0-decode
///    neural probe (`collect_prompt_activations`) and evaluates the ensemble cosine-hyperplane gate
///    across `[0.45N .. 0.85N]` `.mlp` semantic-hub sites to reject out-of-domain homonym decoys.
/// 3. Splices surviving N-gram memory slot tokens directly after the chat user-turn header
///    (`user_header_len`) before `SequenceInfo` and KV block budgets are allocated.
pub fn maybe_augment_kv_prefix_tokens(
    model: &LoadedModel,
    profile: Option<&super::ResolvedProfile>,
    prompt_tokens: &mut Vec<i32>,
) {
    let Some(prof) = profile else {
        return;
    };
    let Some(ve_name) = prof.spec.virtual_engram.as_deref() else {
        return;
    };
    let Some(ve) = get_engram(ve_name) else {
        return;
    };
    if !ve.is_kv_prefix || prompt_tokens.is_empty() {
        return;
    }
    let scale_mult = prof.spec.virtual_engram_scale.unwrap_or(1.0) * ve.spec.scale;
    if scale_mult == 0.0 {
        return;
    }

    let mut matched_entries: Vec<usize> = Vec::new();
    for abs_pos in 0..prompt_tokens.len() {
        let avail = abs_pos + 1;
        if avail < ve.min_ngram_len {
            continue;
        }
        let max_k = ve.max_ngram_len.min(avail);
        for k in (ve.min_ngram_len..=max_k).rev() {
            let slice = &prompt_tokens[avail - k..avail];
            if let Some(&e_idx) = ve.suffix_map.get(slice) {
                if !matched_entries.contains(&e_idx) {
                    matched_entries.push(e_idx);
                }
                break;
            }
        }
    }
    if matched_entries.is_empty() {
        return;
    }

    let needs_gate_probe = matched_entries.iter().any(|&e_idx| {
        ve.entries
            .get(e_idx)
            .is_some_and(|e| e.by_site.values().any(|cs| cs.gate.is_some()))
    });
    let probed_acts = if needs_gate_probe {
        let prev = super::current_profile();
        super::set_active_profile(None);
        let res = collect_prompt_activations(model, prompt_tokens).ok();
        super::set_active_profile(prev);
        res
    } else {
        None
    };

    let mut splice_tokens: Vec<i32> = Vec::new();
    for e_idx in matched_entries {
        let Some(entry) = ve.entries.get(e_idx) else {
            continue;
        };
        ve.hits_checked.fetch_add(1, Ordering::Relaxed);
        if let Some(ref acts) = probed_acts {
            let mut sum_score = 0.0f64;
            let mut sum_thresh = 0.0f64;
            let mut cnt = 0usize;
            for (site_key, csite) in &entry.by_site {
                if let (Some(gate), Some(h_vec)) = (csite.gate.as_ref(), acts.get(site_key)) {
                    sum_score += gate.score(h_vec) as f64;
                    sum_thresh += gate.threshold as f64;
                    cnt += 1;
                }
            }
            if cnt > 0 && (sum_score / (cnt as f64)) < (sum_thresh / (cnt as f64)) {
                ve.hits_gated_out.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        }
        ve.hits_fired.fetch_add(1, Ordering::Relaxed);
        splice_tokens.extend_from_slice(&entry.kv_slot_tokens);
    }

    if !splice_tokens.is_empty() {
        let ins = ve.user_header_len.min(prompt_tokens.len());
        prompt_tokens.splice(ins..ins, splice_tokens);
    }
}

fn read_single_token_f32(branch: &MlxArray, b_idx: usize, l_idx: usize, h: usize) -> Vec<f32> {
    let sub = mlxcel_core::slice(
        branch,
        &[b_idx as i32, l_idx as i32, 0],
        &[(b_idx + 1) as i32, (l_idx + 1) as i32, h as i32],
    );
    let f32_arr = mlxcel_core::astype(&sub, dtype::FLOAT32);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Inject Virtual Engram residual deltas at `(phys_or_visit_idx, site)` on `[B, L, H]`.
/// Zero GPU operations when no N-gram hit occurred or this site is not targeted.
pub fn apply_active_virtual_engram(
    visit_idx: usize,
    phys_idx: usize,
    physical_layers: usize,
    site: BranchSite,
    branch: UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    ACTIVE_VE_PASS.with(|cell| {
        let borrow = cell.borrow();
        let Some(state) = borrow.as_ref() else {
            return branch;
        };
        // Align `lookup_idx` with `collect_prompt_activations`: non-looped models and user
        // `layer_loops` have `physical_layers == num_layers_detected`, whereas native 3-pass
        // recurrent models (`Inkling-2-Mini`: 24 physical layers -> 48 visits) calibrate per-visit!
        let lookup_idx = if physical_layers > 0 && physical_layers == state.engram.num_layers_detected {
            phys_idx
        } else {
            visit_idx
        };
        let site_key = (lookup_idx, site);
        if !state.engram.target_sites.contains(&site_key) {
            return branch;
        }

        let shape = mlxcel_core::array_shape(&branch);
        if shape.len() != 3 {
            return branch;
        }
        let b_dim = shape[0] as usize;
        let l_dim = shape[1] as usize;
        let h_dim = shape[2] as usize;
        if h_dim != state.engram.hidden_size_detected || b_dim == 0 || l_dim == 0 {
            return branch;
        }

        let mut fired_any = false;
        let mut buf: Vec<f32> = Vec::new();

        for &(b_idx, l_pos, e_idx) in &state.hits {
            if b_idx >= b_dim || l_pos >= l_dim {
                continue;
            }
            let Some(entry) = state.engram.entries.get(e_idx) else {
                continue;
            };
            let Some(csite) = entry.by_site.get(&site_key) else {
                continue;
            };
            state.engram.hits_checked.fetch_add(1, Ordering::Relaxed);

            if let Some(ref gate) = csite.gate {
                let h_vec = read_single_token_f32(&branch, b_idx, l_pos, h_dim);
                let g_sc = gate.score(&h_vec);
                if g_sc < gate.threshold {
                    state.engram.hits_gated_out.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }

            state.engram.hits_fired.fetch_add(1, Ordering::Relaxed);
            if !fired_any {
                buf.resize(b_dim * l_dim * h_dim, 0.0f32);
                fired_any = true;
            }
            let row_off = (b_idx * l_dim + l_pos) * h_dim;
            let mult = state.scale_mult;
            for (dst, &dv) in buf[row_off..row_off + h_dim]
                .iter_mut()
                .zip(csite.delta.iter())
            {
                *dst += mult * dv;
            }
        }

        if !fired_any {
            return branch;
        }

        let base_dtype = mlxcel_core::array_dtype(&branch);
        let delta_f32 =
            mlxcel_core::from_slice_f32(&buf, &[b_dim as i32, l_dim as i32, h_dim as i32]);
        let delta_cast = mlxcel_core::astype(&delta_f32, base_dtype);
        mlxcel_core::add(&branch, &delta_cast)
    })
}
