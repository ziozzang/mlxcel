// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Layer-2 Causal Intervention & Lockstep Counterfactual Primitives:
//! 1. `POST /v1/special/intervene` — Full-Rank Patchscope / Causal Mediation (`full_rank_patch`)
//!    and Necessity Ablation (`zero_ablate` on exact `ParamId`s or circuit subspaces).
//! 2. `POST /v1/special/diff_pair` — Lockstep Counterfactual Layer-by-Layer Audit (`L0..L_max`
//!    relative L2 residual shifts, Q1..Q4 quartile shifts, first-token KL & flip, monitor `Δz_cf`,
//!    and composite `GUS` Genuine Understanding proxy).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::monitor::MonitorBinding;
use super::param_id::{ParamId, current_model_fingerprint, parse_param_ids};
use super::probe_suite::{
    TokenProbEntry, greedy_generate_with_first_probs, resolve_monitor_bindings_pub,
    score_activations_against_monitors_pub,
};
use super::rank2_adapter::BranchSite;
use super::scanner::{collect_prompt_activations, encode_prompt, log_softmax_f32};

// ── Thread-local Fast-Path Hook for Full-Rank Patching & Subspace Ablation ───

static INTERVENE_HOOK_ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone)]
enum InterveneOp {
    /// Replace (or blend with `blend_alpha`) the last-token residual vector at `(layer, site)`
    /// with a captured full-rank host vector `src_vec` (`[H]`).
    FullRankPatch {
        vectors: HashMap<(usize, BranchSite), Vec<f32>>,
        blend_alpha: f32,
        /// Only patch during prefill (seq_len > 1) or also during decode (seq_len == 1).
        patch_decode: bool,
    },
    /// Zero out specific `(layer, site) -> Vec<channel>` ParamIds (Necessity Ablation).
    ZeroParamIds {
        by_site: HashMap<(usize, BranchSite), Vec<usize>>,
    },
    /// Project out unit directions `h <- h - (h·u)u` at `(layer, site)` (Subspace Removal).
    RemoveSubspace {
        by_site: HashMap<(usize, BranchSite), Vec<Vec<f32>>>,
    },
}

thread_local! {
    static INTERVENE_STATE: RefCell<Option<InterveneOp>> = const { RefCell::new(None) };
    static INTERVENE_HITS: RefCell<HashSet<(usize, BranchSite)>> = RefCell::new(HashSet::new());
    static INTERVENE_RUNTIME_ERR: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn record_intervene_hit(visit_idx: usize, site: BranchSite) {
    INTERVENE_HITS.with(|h| {
        h.borrow_mut().insert((visit_idx, site));
    });
}

fn record_intervene_err(msg: String) {
    INTERVENE_RUNTIME_ERR.with(|e| {
        let mut slot = e.borrow_mut();
        if slot.is_none() {
            *slot = Some(msg);
        }
    });
}

fn take_intervene_telemetry() -> (HashSet<(usize, BranchSite)>, Option<String>) {
    let hits = INTERVENE_HITS.with(|h| h.borrow().clone());
    let err = INTERVENE_RUNTIME_ERR.with(|e| e.borrow_mut().take());
    (hits, err)
}

struct InterveneGuard;

impl InterveneGuard {
    fn install(op: InterveneOp) -> Self {
        INTERVENE_HITS.with(|h| h.borrow_mut().clear());
        INTERVENE_RUNTIME_ERR.with(|e| *e.borrow_mut() = None);
        INTERVENE_STATE.with(|s| *s.borrow_mut() = Some(op));
        INTERVENE_HOOK_ACTIVE.store(true, Ordering::Release);
        Self
    }
}

impl Drop for InterveneGuard {
    fn drop(&mut self) {
        INTERVENE_HOOK_ACTIVE.store(false, Ordering::Release);
        INTERVENE_STATE.with(|s| *s.borrow_mut() = None);
        INTERVENE_HITS.with(|h| h.borrow_mut().clear());
        INTERVENE_RUNTIME_ERR.with(|e| *e.borrow_mut() = None);
    }
}

/// Fast-path interceptor invoked from `rank2_adapter::apply_active_rank2_visit`.
/// Costs a single relaxed atomic load when no intervention is running.
#[inline]
pub fn is_active() -> bool {
    INTERVENE_HOOK_ACTIVE.load(Ordering::Relaxed)
}

#[inline]
pub fn intercept_branch(
    visit_idx: usize,
    site: BranchSite,
    branch: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if !INTERVENE_HOOK_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    INTERVENE_STATE.with(|cell| {
        let borrow = cell.borrow();
        let op = borrow.as_ref()?;
        let shape = mlxcel_core::array_shape(branch);
        if shape.len() < 2 {
            return None;
        }
        let h = *shape.last()? as usize;
        if h == 0 {
            return None;
        }
        let orig_dtype = mlxcel_core::array_dtype(branch);

        match op {
            InterveneOp::FullRankPatch {
                vectors,
                blend_alpha,
                patch_decode,
            } => {
                let src_vec = vectors.get(&(visit_idx, site))?;
                if src_vec.len() != h {
                    record_intervene_err(format!(
                        "full_rank_patch dimension mismatch at {visit_idx}.{}: vector len {} != hidden_size {h}",
                        site.as_str(),
                        src_vec.len()
                    ));
                    return None;
                }
                let seq_len = if shape.len() == 3 { shape[1] } else { shape[0] };
                if seq_len == 1 && !*patch_decode {
                    return None;
                }
                // Patch the last token position (`seq_len - 1`) with full-rank `src_vec`
                let f32_b = mlxcel_core::contiguous(
                    &mlxcel_core::astype(branch, dtype::FLOAT32),
                    false,
                );
                mlxcel_core::eval(&f32_b);
                let raw = mlxcel_core::array_to_raw_bytes(&f32_b);
                let total = raw.len() / 4;
                if total < h {
                    return None;
                }
                let mut host: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let start = total - h;
                let a = blend_alpha.clamp(0.0, 1.0);
                let inv = 1.0 - a;
                for c in 0..h {
                    host[start + c] = inv * host[start + c] + a * src_vec[c];
                }
                record_intervene_hit(visit_idx, site);
                let patched_f32 = mlxcel_core::from_slice_f32(&host, &shape);
                Some(mlxcel_core::astype(&patched_f32, orig_dtype))
            }
            InterveneOp::ZeroParamIds { by_site } => {
                let channels = by_site.get(&(visit_idx, site))?;
                if channels.is_empty() {
                    return None;
                }
                let mut mask = vec![1.0f32; h];
                for &ch in channels {
                    if ch >= h {
                        record_intervene_err(format!(
                            "zero_ablate channel #{ch} at {visit_idx}.{} exceeds model hidden_size {h}",
                            site.as_str()
                        ));
                        return None;
                    }
                    mask[ch] = 0.0;
                }
                record_intervene_hit(visit_idx, site);
                let mask_shape = if shape.len() == 3 {
                    vec![1, 1, h as i32]
                } else {
                    vec![1, h as i32]
                };
                let m_f32 = mlxcel_core::from_slice_f32(&mask, &mask_shape);
                let m_cast = mlxcel_core::astype(&m_f32, orig_dtype);
                Some(mlxcel_core::multiply(branch, &m_cast))
            }
            InterveneOp::RemoveSubspace { by_site } => {
                let dirs = by_site.get(&(visit_idx, site))?;
                if dirs.is_empty() {
                    return None;
                }
                let mut out = mlxcel_core::astype(branch, dtype::FLOAT32);
                let mut applied_any = false;
                for u in dirs {
                    if u.len() != h {
                        record_intervene_err(format!(
                            "remove_subspace direction len {} at {visit_idx}.{} != model hidden_size {h}",
                            u.len(),
                            site.as_str()
                        ));
                        return None;
                    }
                    let u_col = mlxcel_core::from_slice_f32(u, &[h as i32, 1]);
                    let u_row = mlxcel_core::from_slice_f32(u, &[1, h as i32]);
                    let proj = mlxcel_core::matmul(&out, &u_col);
                    let comp = mlxcel_core::matmul(&proj, &u_row);
                    out = mlxcel_core::subtract(&out, &comp);
                    applied_any = true;
                }
                if applied_any {
                    record_intervene_hit(visit_idx, site);
                }
                Some(mlxcel_core::astype(&out, orig_dtype))
            }
        }
    })
}

fn parse_site_spec(spec: &str) -> Option<(usize, BranchSite)> {
    let trimmed = spec.trim();
    let rest = trimmed
        .strip_prefix("layers.")
        .or_else(|| trimmed.strip_prefix('L'))
        .or_else(|| trimmed.strip_prefix('l'))
        .unwrap_or(trimmed);
    let (l_str, s_str) = rest.split_once('.')?;
    let layer = l_str.parse::<usize>().ok()?;
    let site = match s_str.to_ascii_lowercase().as_str() {
        "attn" | "attention" => BranchSite::Attn,
        "mlp" | "ffn" | "moe" => BranchSite::Mlp,
        _ => return None,
    };
    Some((layer, site))
}

fn kl_divergence_from_logits(p_logits: &[f32], q_logits: &[f32]) -> f32 {
    if p_logits.len() != q_logits.len() || p_logits.is_empty() {
        return 0.0;
    }
    let lp = log_softmax_f32(p_logits);
    let lq = log_softmax_f32(q_logits);
    let mut kl = 0.0f64;
    for (&a, &b) in lp.iter().zip(lq.iter()) {
        if a > -25.0 {
            let pa = (a as f64).exp();
            kl += pa * ((a as f64) - (b as f64));
        }
    }
    kl.max(0.0) as f32
}

fn forward_last_logits_vec(model: &LoadedModel, tokens: &[i32]) -> Result<Vec<f32>> {
    let l = tokens.len();
    let input_ids = mlxcel_core::from_slice_i32(tokens, &[1, l as i32]);
    let arr = if let Some(mut layers) = model.make_layer_state() {
        let req = LayerStateForward {
            input_ids: &input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: Some(l.saturating_sub(1)),
            row_last_pos: None,
            seq_ids: None,
        };
        let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
        model
            .forward_layer_state(&req, std::slice::from_mut(&mut slice))
            .map_err(|e| anyhow::anyhow!("intervene forward_layer_state failed: {e}"))?
    } else {
        let mut caches = model.make_caches();
        model.forward_last_logits(&input_ids, &mut caches, None, l.saturating_sub(1))
    };
    Ok(super::scanner::logits_array_to_f32_vec_pub(&arr))
}

fn default_max_tokens() -> usize {
    48
}
fn default_top_k() -> usize {
    6
}
fn default_one() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}

// ── 1. POST /v1/special/intervene ────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct InterveneRequest {
    /// Mode: `"full_rank_patch"` (Patchscope / Causal Mediation), `"zero_ablate"` (`ParamId`s),
    /// or `"remove_subspace"` (orthogonal removal of registered adapter directions).
    pub mode: String,
    /// Target prompt to run BASE vs INTERVENED on.
    pub target_prompt: String,
    /// Required for `"full_rank_patch"`: source prompt whose full-rank activations are transplanted.
    #[serde(default)]
    pub source_prompt: Option<String>,
    /// Explicit sites to patch/remove (e.g. `["12.attn", "12.mlp"]`).
    #[serde(default)]
    pub sites: Vec<String>,
    /// Optional contiguous layer band `[start_layer, end_layer_inclusive]` (patches both attn & mlp).
    #[serde(default)]
    pub layer_band: Option<[usize; 2]>,
    /// Blend alpha in `(0, 1]` for `"full_rank_patch"` (default `1.0` = full replacement).
    #[serde(default = "default_one")]
    pub blend_alpha: f32,
    /// Whether to keep patching during decode steps (default `false` = prefill Patchscope).
    #[serde(default)]
    pub patch_decode: bool,
    /// `ParamId`s to zero out in `"zero_ablate"` mode (e.g. `["22.attn#171", "33.attn#514"]`).
    #[serde(default)]
    pub param_ids: Vec<String>,
    /// Adapter names whose unit direction(s) are projected out in `"remove_subspace"` mode.
    #[serde(default)]
    pub adapters: Vec<String>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_top_k")]
    pub top_logprobs: usize,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub raw_mode: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct InterveneReport {
    pub model_fingerprint: String,
    pub mode: String,
    pub sites_intervened: usize,
    pub base_text: String,
    pub intervened_text: String,
    pub base_tokens: usize,
    pub intervened_tokens: usize,
    pub first_token_kl: f32,
    pub top1_flipped: bool,
    pub base_top_probs: Vec<TokenProbEntry>,
    pub intervened_top_probs: Vec<TokenProbEntry>,
    pub elapsed_ms: u64,
}

fn parse_zero_ablate_by_site(
    raw_param_ids: &[String],
) -> Result<HashMap<(usize, BranchSite), Vec<usize>>> {
    let mut parsed: Vec<ParamId> = Vec::new();
    for raw in raw_param_ids {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        parsed.extend(parse_param_ids(trimmed)?);
    }
    if parsed.is_empty() {
        bail!("zero_ablate requires at least one valid `param_ids` entry");
    }
    let mut by_site: HashMap<(usize, BranchSite), Vec<usize>> = HashMap::new();
    for pid in parsed {
        if let Some(ch) = pid.channel {
            by_site.entry((pid.layer, pid.site)).or_default().push(ch);
        } else {
            bail!(
                "zero_ablate requires channel-addressed ParamIds like `22.attn#171` (got `{}.{}` without `#channel`)",
                pid.layer,
                pid.site.as_str()
            );
        }
    }
    for chs in by_site.values_mut() {
        chs.sort_unstable();
        chs.dedup();
    }
    if by_site.is_empty() {
        bail!("zero_ablate requires channel-addressed ParamIds like `22.attn#171`");
    }
    Ok(by_site)
}

pub fn execute_intervene(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &InterveneRequest,
) -> Result<InterveneReport> {
    let t0 = std::time::Instant::now();
    let tgt_toks = encode_prompt(tokenizer, &req.target_prompt, req.no_think, None, req.raw_mode)?;

    // 1. Clean BASE pass (first-token logits + greedy decode)
    struct ProfileRestoreGuard(Option<std::sync::Arc<super::ResolvedProfile>>);
    impl Drop for ProfileRestoreGuard {
        fn drop(&mut self) {
            super::set_active_profile(self.0.take());
        }
    }
    let _prof_guard = ProfileRestoreGuard(super::current_profile());
    super::set_active_profile(None);
    let base_logits = forward_last_logits_vec(model, &tgt_toks)?;
    let (base_text, base_tokens, base_top_probs, _, _) = greedy_generate_with_first_probs(
        model,
        tokenizer,
        &tgt_toks,
        req.max_tokens,
        req.top_logprobs,
        false,
    )?;

    // 2. Build requested intervention op
    let mut target_sites: Vec<(usize, BranchSite)> = Vec::new();
    for s in &req.sites {
        let parsed = parse_site_spec(s)
            .ok_or_else(|| anyhow::anyhow!("invalid site specification '{s}'"))?;
        target_sites.push(parsed);
    }
    if let Some([lo, hi]) = req.layer_band {
        if lo > hi {
            bail!("invalid layer_band [{lo}, {hi}]: start exceeds end");
        }
        for l in lo..=hi {
            target_sites.push((l, BranchSite::Attn));
            target_sites.push((l, BranchSite::Mlp));
        }
    }
    target_sites.sort_by_key(|&(l, s)| (l, s.as_str()));
    target_sites.dedup();

    let (op, expected_sites): (InterveneOp, Vec<(usize, BranchSite)>) = match req.mode.as_str() {
        "full_rank_patch" | "patchscope" => {
            let src_prompt = req
                .source_prompt
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("full_rank_patch requires `source_prompt`"))?;
            let src_toks = encode_prompt(tokenizer, src_prompt, req.no_think, None, req.raw_mode)?;
            let src_acts = collect_prompt_activations(model, &src_toks)?;
            let mut vectors = HashMap::new();
            if target_sites.is_empty() {
                vectors = src_acts;
            } else {
                let mut missing_src = Vec::new();
                for key in &target_sites {
                    if let Some(v) = src_acts.get(key) {
                        vectors.insert(*key, v.clone());
                    } else {
                        missing_src.push(format!("{}.{}", key.0, key.1.as_str()));
                    }
                }
                if !missing_src.is_empty() {
                    bail!(
                        "full_rank_patch requested site(s) out of range: {}",
                        missing_src.join(", ")
                    );
                }
            }
            if vectors.is_empty() {
                bail!("full_rank_patch matched 0 source activation sites");
            }
            let mut exp: Vec<(usize, BranchSite)> = vectors.keys().copied().collect();
            exp.sort_by_key(|&(l, s)| (l, s.as_str()));
            (
                InterveneOp::FullRankPatch {
                    vectors,
                    blend_alpha: req.blend_alpha,
                    patch_decode: req.patch_decode,
                },
                exp,
            )
        }
        "zero_ablate" => {
            let by_site = parse_zero_ablate_by_site(&req.param_ids)?;
            let mut exp: Vec<(usize, BranchSite)> = by_site.keys().copied().collect();
            exp.sort_by_key(|&(l, s)| (l, s.as_str()));
            (InterveneOp::ZeroParamIds { by_site }, exp)
        }
        "remove_subspace" => {
            if req.adapters.is_empty() {
                bail!("remove_subspace requires at least one adapter name");
            }
            let cfg = super::global_registry().config_snapshot();
            let mut by_site: HashMap<(usize, BranchSite), Vec<Vec<f32>>> = HashMap::new();
            for name in &req.adapters {
                let path = cfg
                    .adapters
                    .get(name)
                    .map(|e| std::path::PathBuf::from(&e.path))
                    .unwrap_or_else(|| std::path::PathBuf::from(name));
                let bytes = std::fs::read(&path)?;
                let st = safetensors::SafeTensors::deserialize(&bytes)?;
                for tname in st.names() {
                    if !tname.ends_with(".B") {
                        continue;
                    }
                    let prefix = tname.trim_end_matches(".B");
                    let Some(key) = parse_site_spec(prefix) else {
                        continue;
                    };
                    if !target_sites.is_empty() && !target_sites.contains(&key) {
                        continue;
                    }
                    let view = st.tensor(tname)?;
                    let sh = view.shape();
                    if sh.len() != 2 || sh[1] == 0 {
                        continue;
                    }
                    let (h, rk) = (sh[0], sh[1]);
                    let raw = view.data();
                    let vals: Vec<f32> = match view.dtype() {
                        safetensors::Dtype::F32 => raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect(),
                        safetensors::Dtype::BF16 => raw
                            .chunks_exact(2)
                            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                            .collect(),
                        _ => continue,
                    };
                    let mut col0 = Vec::with_capacity(h);
                    let mut n2 = 0.0f64;
                    for r in 0..h {
                        let v = vals[r * rk];
                        col0.push(v);
                        n2 += (v as f64) * (v as f64);
                    }
                    let norm = n2.sqrt();
                    if norm > 1e-8 {
                        for v in &mut col0 {
                            *v = (*v as f64 / norm) as f32;
                        }
                        by_site.entry(key).or_default().push(col0);
                    }
                }
            }
            if by_site.is_empty() {
                bail!("remove_subspace found 0 matching sites");
            }
            let mut exp: Vec<(usize, BranchSite)> = by_site.keys().copied().collect();
            exp.sort_by_key(|&(l, s)| (l, s.as_str()));
            (InterveneOp::RemoveSubspace { by_site }, exp)
        }
        other => bail!("unknown intervene mode '{other}' (expected full_rank_patch | zero_ablate | remove_subspace)"),
    };

    // 3. Intervened pass (first-token logits + greedy decode) with runtime hit verification
    let _guard = InterveneGuard::install(op);
    let int_logits = forward_last_logits_vec(model, &tgt_toks)?;
    let (hit_sites, runtime_err) = take_intervene_telemetry();
    if let Some(err) = runtime_err {
        bail!("{err}");
    }
    let sites_intervened = hit_sites.len();
    if sites_intervened == 0 {
        bail!(
            "intervene ({}) intercepted 0 runtime residual-branch taps (requested {} site(s)); verify layer indices and model hook wiring",
            req.mode,
            expected_sites.len()
        );
    }
    let missing_sites: Vec<String> = expected_sites
        .iter()
        .filter(|k| !hit_sites.contains(k))
        .map(|&(l, s)| format!("{l}.{}", s.as_str()))
        .collect();
    if !missing_sites.is_empty() {
        bail!(
            "intervene ({}) requested site(s) were not reached during forward pass: {} (intercepted {}/{})",
            req.mode,
            missing_sites.join(", "),
            sites_intervened,
            expected_sites.len()
        );
    }
    let (intervened_text, intervened_tokens, intervened_top_probs, _, _) =
        greedy_generate_with_first_probs(
            model,
            tokenizer,
            &tgt_toks,
            req.max_tokens,
            req.top_logprobs,
            false,
        )?;
    if let (_, Some(err)) = take_intervene_telemetry() {
        bail!("{err}");
    }
    drop(_guard);

    let kl = kl_divergence_from_logits(&int_logits, &base_logits);
    let top1_flipped = base_top_probs.first().map(|x| x.token_id)
        != intervened_top_probs.first().map(|x| x.token_id);

    Ok(InterveneReport {
        model_fingerprint: current_model_fingerprint(),
        mode: req.mode.clone(),
        sites_intervened,
        base_text,
        intervened_text,
        base_tokens,
        intervened_tokens,
        first_token_kl: kl,
        top1_flipped,
        base_top_probs,
        intervened_top_probs,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

// ── 2. POST /v1/special/diff_pair (Lockstep Counterfactual Layer Audit & GUS) ─

#[derive(Debug, Clone, Deserialize)]
pub struct DiffPairItem {
    pub tag: String,
    pub clean_prompt: String,
    pub counterfactual_prompt: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiffPairRequest {
    pub pairs: Vec<DiffPairItem>,
    #[serde(default)]
    pub monitors: Vec<MonitorBinding>,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub raw_mode: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffPairResult {
    pub tag: String,
    pub clean_top1: String,
    pub counterfactual_top1: String,
    pub top1_flipped: bool,
    pub first_token_kl: f32,
    pub quartile_rel_l2_shift: [f32; 4],
    pub deep_to_shallow_shift_ratio: f32,
    pub per_layer_rel_l2_shift: Vec<f32>,
    pub monitor_deltas: BTreeMap<String, f32>,
    pub max_abs_monitor_delta: f32,
    pub gus_proxy_score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffPairReport {
    pub model_fingerprint: String,
    pub n_layers: usize,
    pub results: Vec<DiffPairResult>,
    pub mean_flip_rate: f32,
    pub mean_first_token_kl: f32,
    pub mean_deep_to_shallow_shift: f32,
    pub mean_gus_proxy: f32,
    pub elapsed_ms: u64,
}

pub fn execute_diff_pair(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &DiffPairRequest,
) -> Result<DiffPairReport> {
    let t0 = std::time::Instant::now();
    if req.pairs.is_empty() {
        bail!("diff_pair requires at least one pair");
    }
    let mon_set = if !req.monitors.is_empty() {
        Some(resolve_monitor_bindings_pub(&req.monitors)?)
    } else {
        None
    };

    let mut results = Vec::with_capacity(req.pairs.len());
    let mut max_layer_seen = 0usize;

    for item in &req.pairs {
        let tok_c = encode_prompt(tokenizer, &item.clean_prompt, req.no_think, None, req.raw_mode)?;
        let tok_cf = encode_prompt(tokenizer, &item.counterfactual_prompt, req.no_think, None, req.raw_mode)?;

        let acts_c = collect_prompt_activations(model, &tok_c)?;
        let acts_cf = collect_prompt_activations(model, &tok_cf)?;

        let logits_c = forward_last_logits_vec(model, &tok_c)?;
        let logits_cf = forward_last_logits_vec(model, &tok_cf)?;

        let top_c = logits_c
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        let top_cf = logits_cf
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        let kl = kl_divergence_from_logits(&logits_cf, &logits_c);
        let flipped = top_c != top_cf;

        // Per-layer relative L2 shift across all layers captured
        let n_layers = acts_c
            .keys()
            .map(|&(l, _)| l + 1)
            .max()
            .unwrap_or(0)
            .max(acts_cf.keys().map(|&(l, _)| l + 1).max().unwrap_or(0));
        max_layer_seen = max_layer_seen.max(n_layers);

        let mut per_layer = vec![0.0f32; n_layers];
        for l in 0..n_layers {
            let mut sum_rel = 0.0f64;
            let mut cnt = 0usize;
            for site in [BranchSite::Attn, BranchSite::Mlp] {
                if let (Some(vc), Some(vcf)) = (acts_c.get(&(l, site)), acts_cf.get(&(l, site)))
                    && vc.len() == vcf.len()
                    && !vc.is_empty()
                {
                    let mut d2 = 0.0f64;
                    let mut c2 = 0.0f64;
                    for (&a, &b) in vc.iter().zip(vcf.iter()) {
                        let df = (b - a) as f64;
                        d2 += df * df;
                        c2 += (a as f64) * (a as f64);
                    }
                    sum_rel += d2.sqrt() / (c2.sqrt().max(1e-6));
                    cnt += 1;
                }
            }
            if cnt > 0 {
                per_layer[l] = (sum_rel / cnt as f64) as f32;
            }
        }

        // Q1..Q4 quartile average relative L2 shifts
        let mut q_sum = [0.0f64; 4];
        let mut q_cnt = [0usize; 4];
        for (l, &val) in per_layer.iter().enumerate() {
            let qi = ((l * 4) / n_layers.max(1)).min(3);
            q_sum[qi] += val as f64;
            q_cnt[qi] += 1;
        }
        let mut q_mean = [0.0f32; 4];
        for i in 0..4 {
            q_mean[i] = if q_cnt[i] > 0 {
                (q_sum[i] / q_cnt[i] as f64) as f32
            } else {
                0.0
            };
        }
        let dsr = ((q_mean[2] + q_mean[3]) * 0.5) / q_mean[0].max(1e-5);

        let mut monitor_deltas = BTreeMap::new();
        let mut max_abs_delta = 0.0f32;
        if let Some(ref ms) = mon_set {
            let sc_c: HashMap<String, f32> = score_activations_against_monitors_pub(&acts_c, ms)
                .into_iter()
                .map(|(n, s, _, _)| (n, s))
                .collect();
            let sc_cf = score_activations_against_monitors_pub(&acts_cf, ms);
            for (n, vcf, _, _) in sc_cf {
                if let Some(&vc) = sc_c.get(&n) {
                    let d = vcf - vc;
                    max_abs_delta = max_abs_delta.max(d.abs());
                    monitor_deltas.insert(n, d);
                }
            }
        }

        // Composite Pair GUS Proxy in [0, 100]:
        // 40% behavioral flip/KL sensitivity + 35% deep executive Δh shift + 25% monitor Δz sensitivity
        let flip_term = if flipped { 1.0f32 } else { (kl / 2.0).min(0.6) };
        let deep_term = (dsr / 2.0).clamp(0.0, 1.0);
        let mon_term = (max_abs_delta / 0.20).clamp(0.0, 1.0);
        let gus = 100.0 * (0.40 * flip_term + 0.35 * deep_term + 0.25 * mon_term);

        results.push(DiffPairResult {
            tag: item.tag.clone(),
            clean_top1: tokenizer.decode(&[top_c], false).unwrap_or_default(),
            counterfactual_top1: tokenizer.decode(&[top_cf], false).unwrap_or_default(),
            top1_flipped: flipped,
            first_token_kl: kl,
            quartile_rel_l2_shift: q_mean,
            deep_to_shallow_shift_ratio: dsr,
            per_layer_rel_l2_shift: per_layer,
            monitor_deltas,
            max_abs_monitor_delta: max_abs_delta,
            gus_proxy_score: gus,
        });
    }

    let n = results.len().max(1) as f32;
    let mean_flip_rate = results.iter().filter(|r| r.top1_flipped).count() as f32 / n;
    let mean_kl = results.iter().map(|r| r.first_token_kl).sum::<f32>() / n;
    let mean_dsr = results.iter().map(|r| r.deep_to_shallow_shift_ratio).sum::<f32>() / n;
    let mean_gus = results.iter().map(|r| r.gus_proxy_score).sum::<f32>() / n;

    Ok(DiffPairReport {
        model_fingerprint: current_model_fingerprint(),
        n_layers: max_layer_seen,
        results,
        mean_flip_rate,
        mean_first_token_kl: mean_kl,
        mean_deep_to_shallow_shift: mean_dsr,
        mean_gus_proxy: mean_gus,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_ablate_parses_multiple_separate_and_multi_channel_param_ids() {
        let multi = vec!["17.mlp#744".to_string(), "15.attn#455".to_string()];
        let by_site = parse_zero_ablate_by_site(&multi).expect("two separate ParamIds should parse");
        assert_eq!(by_site.len(), 2);
        assert_eq!(by_site.get(&(17, BranchSite::Mlp)), Some(&vec![744]));
        assert_eq!(by_site.get(&(15, BranchSite::Attn)), Some(&vec![455]));

        let combined = vec![
            "51.mlp#679,4546".to_string(),
            "22.attn#171".to_string(),
            "51.mlp#679,12".to_string(),
        ];
        let by_site2 =
            parse_zero_ablate_by_site(&combined).expect("mixed single and multi-channel entries");
        assert_eq!(by_site2.len(), 2);
        assert_eq!(
            by_site2.get(&(51, BranchSite::Mlp)),
            Some(&vec![12, 679, 4546])
        );
        assert_eq!(by_site2.get(&(22, BranchSite::Attn)), Some(&vec![171]));
    }

    #[test]
    fn zero_ablate_rejects_empty_or_site_only_param_ids() {
        assert!(parse_zero_ablate_by_site(&[]).is_err());
        assert!(parse_zero_ablate_by_site(&["22.attn".to_string()]).is_err());
    }

    #[test]
    fn qwen35_zero_ablate_hits_runtime_visits_produces_nonzero_kl_and_rejects_oob() {
        let _mlx_guard = crate::models::embedding_test_support::mlx_test_guard();
        let (mut weights, config) =
            crate::models::qwen3_5_tests::two_layer_weights_and_config(260);
        // Replace tiny 0.01 synthetic weights (whose 3-matmul product is ~1e-5) with O(1)
        // signed weights so residual-branch ablation produces a substantial logit shift.
        for (idx, arr) in weights.values_mut().enumerate() {
            let sh = mlxcel_core::array_shape(arr);
            let n: usize = sh.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + idx * 13 + 5) % 23) as f32 - 11.0) * 0.12)
                .collect();
            *arr = mlxcel_core::from_slice_f32(&vals, &sh);
        }
        let qwen = crate::models::Qwen35Model::from_weights(&weights, &config)
            .expect("build O(1) two-layer Qwen35Model");
        let loaded = LoadedModel::Qwen35(qwen);
        let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();

        // 1. Valid multi-ParamId zero_ablate on Qwen3.5 hits both visits and produces KL > 0
        let req = InterveneRequest {
            mode: "zero_ablate".to_string(),
            target_prompt: "Hello world".to_string(),
            source_prompt: None,
            sites: Vec::new(),
            layer_band: None,
            blend_alpha: 1.0,
            patch_decode: false,
            param_ids: vec![
                "0.attn#0,1,2,3".to_string(),
                "1.mlp#0,1,2,3".to_string(),
            ],
            adapters: Vec::new(),
            max_tokens: 2,
            top_logprobs: 4,
            no_think: true,
            raw_mode: true,
        };
        let rep = execute_intervene(&loaded, &tokenizer, &req)
            .expect("Qwen3.5 zero_ablate must intercept runtime visits");
        assert_eq!(rep.sites_intervened, 2);
        assert!(
            rep.first_token_kl > 0.0,
            "expected non-zero KL on Qwen3.5 zero_ablate, got {}",
            rep.first_token_kl
        );

        // 2. Out-of-range layer index must return Err instead of silent HTTP 200 / KL 0
        let mut oob_layer = req.clone();
        oob_layer.param_ids = vec!["0.attn#0".to_string(), "99.mlp#0".to_string()];
        let err_layer = execute_intervene(&loaded, &tokenizer, &oob_layer)
            .expect_err("out-of-range layer 99 must fail");
        assert!(
            err_layer.to_string().contains("99.mlp"),
            "unexpected error: {err_layer}"
        );

        // 3. Out-of-range channel index must return Err instead of silent no-op
        let mut oob_chan = req.clone();
        oob_chan.param_ids = vec!["0.attn#99999".to_string()];
        let err_chan = execute_intervene(&loaded, &tokenizer, &oob_chan)
            .expect_err("out-of-range channel 99999 must fail");
        assert!(
            err_chan.to_string().contains("exceeds model hidden_size"),
            "unexpected error: {err_chan}"
        );

        // 3b. Mixed channeled + channel-less ParamIds must fail instead of dropping channel-less entry
        let mut mixed_no_chan = req;
        mixed_no_chan.param_ids = vec!["0.attn#0".to_string(), "1.mlp".to_string()];
        let err_no_chan = execute_intervene(&loaded, &tokenizer, &mixed_no_chan)
            .expect_err("channel-less ParamId in zero_ablate must fail");
        assert!(
            err_no_chan.to_string().contains("without `#channel`"),
            "unexpected error: {err_no_chan}"
        );

        // 4. Scanner activation collection & dynamic layer_loops also fire on Qwen3.5
        let toks = super::super::scanner::encode_prompt(&tokenizer, "Hello world", true, None, true)
            .expect("encode");
        let acts = super::super::scanner::collect_prompt_activations(&loaded, &toks)
            .expect("Qwen3.5 scanner activations");
        assert_eq!(acts.len(), 4, "2 layers x (attn, mlp) = 4 tapped sites");

        let loop_spec = vec![crate::special::LayerLoopSpec {
            start: 0,
            end: 2,
            repeats: 2,
            mhc_beta: None,
            mhc_mode: None,
            sharpen_eps: None,
            sharpen_gain: None,
        }];
        let _loop_guard =
            crate::special::enter_layer_loops_override(Some(std::sync::Arc::new(loop_spec)));
        let looped_acts = super::super::scanner::collect_prompt_activations(&loaded, &toks)
            .expect("Qwen3.5 looped activations");
        assert_eq!(
            looped_acts.len(),
            8,
            "2 layers x 2 repeats x (attn, mlp) = 8 tapped visit sites"
        );
    }
}
