// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Native absorbed research/evaluation primitives executed on the model worker thread:
//! 1. `POST /v1/special/probe`      — 0-token prefill-only multi-monitor, Z-score Level-2
//!                                     inversion, counterfactual `Δz`, & `PPL × Circuit` surprisal.
//! 2. `POST /v1/special/scan/batch` — DAG-ordered batch atlas scanner + optional auto-analysis.
//! 3. `POST /v1/special/eval/sweep` — Zero-pollution dose / layer-band / `ParamId` / `logprobs` sweep.
//! 4. `POST /v1/special/diff_mri`   — Reference `BF16` fingerprint export & 5-axis `Quant-MRI` /
//!                                     `Diff-MRI` comparator + auto-compiled `quant_repair_patches`.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::dtype;
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

use super::analyze::{AnalyzeAdaptersReport, AnalyzeAdaptersRequest, analyze_adapters};
use super::monitor::{MonitorBinding, MonitorSet, ResolvedMonitorBinding};
use super::param_id::{ParamId, ParamPatchOp, ParamPatchSet, ParamPatchSpec, current_model_fingerprint, parse_param_ids};
use super::rank2_adapter::{BranchSite, Rank2AdapterSet};
use super::registry::{LayerLoopSpec, ProfileSpec, Rank2Binding, ResolvedProfile, ResolvedRank2Binding};
use super::scanner::{
    ScanRequest, ScanResult, collect_audio_activations_full, collect_prompt_activations,
    encode_prompt, execute_scan, log_softmax_f32,
};
use super::stats::{PairedStatsSummary, compute_paired_stats, synthesize_random_null_adapter};

fn default_top_k() -> usize {
    6
}
fn default_max_tokens() -> usize {
    48
}
fn default_true() -> bool {
    true
}

// ── Helper: resolve MonitorBindings & Rank2Bindings against global registry ───

pub(crate) fn resolve_monitor_bindings_pub(bindings: &[MonitorBinding]) -> Result<Arc<MonitorSet>> {
    resolve_monitor_bindings(bindings)
}

pub(crate) fn score_activations_against_monitors_pub(
    acts: &HashMap<(usize, BranchSite), Vec<f32>>,
    mon_set: &MonitorSet,
) -> Vec<(String, f32, f32, String)> {
    score_activations_against_monitors(acts, mon_set)
}

fn resolve_monitor_bindings(bindings: &[MonitorBinding]) -> Result<Arc<MonitorSet>> {
    let cfg = super::global_registry().config_snapshot();
    let mut resolved = Vec::with_capacity(bindings.len());
    for b in bindings {
        let label = b.label.clone().unwrap_or_else(|| b.name.clone());
        let path = if b.params.is_empty() {
            let key = b.adapter.as_deref().unwrap_or(&b.name);
            let p = cfg
                .adapters
                .get(key)
                .map(|e| PathBuf::from(&e.path))
                .unwrap_or_else(|| PathBuf::from(key));
            Some(p)
        } else {
            None
        };
        resolved.push(ResolvedMonitorBinding {
            label,
            path,
            params: b.params.clone(),
            sites: b.sites.clone(),
            threshold: b.threshold,
            action: b.action,
            block_text: b.block_text.clone().unwrap_or_default(),
            steer_scale: b.steer_scale,
            monitor_decode: b.monitor_decode,
        });
    }
    MonitorSet::load_all(&resolved)
}

fn resolve_rank2_bindings(bindings: &[Rank2Binding]) -> Result<Option<Arc<Rank2AdapterSet>>> {
    if bindings.is_empty() {
        return Ok(None);
    }
    let cfg = super::global_registry().config_snapshot();
    let mut resolved = Vec::with_capacity(bindings.len());
    for b in bindings {
        let p = cfg
            .adapters
            .get(&b.name)
            .map(|e| PathBuf::from(&e.path))
            .unwrap_or_else(|| PathBuf::from(&b.name));
        resolved.push(ResolvedRank2Binding {
            path: p,
            alpha: b.alpha,
            sites: b.sites.clone(),
            steer_scale: b.steer_scale,
        });
    }
    Ok(Some(Rank2AdapterSet::load_mingled(&resolved)?))
}

/// Score one activation map `{(layer, site) -> Vec<f32>}` against a `MonitorSet` directly on host.
fn score_activations_against_monitors(
    acts: &HashMap<(usize, BranchSite), Vec<f32>>,
    mon_set: &MonitorSet,
) -> Vec<(String, f32, f32, String)> {
    let mut out = Vec::with_capacity(mon_set.monitors.len());
    for mon in &mon_set.monitors {
        let mut sum_z = 0.0f64;
        let mut cnt = 0usize;
        let mut peak_z = f32::NEG_INFINITY;
        let mut peak_site = String::new();
        for (&(layer, site), calib) in &mon.by_site {
            let Some(vec) = acts.get(&(layer, site)) else {
                continue;
            };
            let proj: f32 = if let Some(ref sw) = calib.sparse_weights {
                sw.iter()
                    .filter_map(|&(ch, w)| vec.get(ch).map(|&v| v * w))
                    .sum()
            } else if calib.unit_dir.len() == vec.len() {
                vec.iter()
                    .zip(calib.unit_dir.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum::<f64>() as f32
            } else {
                continue;
            };
            let denom = (calib.proj_targ - calib.proj_norm).abs().max(1e-4);
            let sign = if calib.proj_targ >= calib.proj_norm { 1.0 } else { -1.0 };
            let z = ((proj - calib.proj_norm) * sign) / denom;
            sum_z += z as f64;
            cnt += 1;
            if z > peak_z {
                peak_z = z;
                peak_site = format!("{layer}.{}", site.as_str());
            }
        }
        let mean_z = if cnt > 0 { (sum_z / cnt as f64) as f32 } else { 0.0 };
        let pk = if cnt > 0 { peak_z } else { 0.0 };
        out.push((mon.label.clone(), mean_z, pk, peak_site));
    }
    out
}

/// Compute prompt mean token NLL & Perplexity (`PPL`) in one prefill pass.
fn compute_prefill_surprisal(model: &LoadedModel, tokens: &[i32]) -> Result<(f32, f32)> {
    if tokens.len() < 2 {
        return Ok((0.0, 1.0));
    }
    let l = tokens.len();
    let input_ids = mlxcel_core::from_slice_i32(tokens, &[1, l as i32]);
    let logits = if let Some(mut layers) = model.make_layer_state() {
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
            .map_err(|e| anyhow::anyhow!("probe surprisal forward_layer_state failed: {e}"))?
    } else {
        let mut caches = model.make_caches();
        model.forward(&input_ids, &mut caches, None)
    };
    let shape = mlxcel_core::array_shape(&logits);
    if shape.len() != 3 || (shape[1] as usize) < l {
        bail!("unexpected logits shape {shape:?} in surprisal pass");
    }
    let vocab = shape[2] as usize;
    let slice_logits = mlxcel_core::slice(&logits, &[0, 0, 0], &[1, (l - 1) as i32, shape[2]]);
    let f32_arr = mlxcel_core::astype(&slice_logits, dtype::FLOAT32);
    let logp_arr = mlxcel_core::log_softmax(&f32_arr, -1);
    mlxcel_core::eval(&logp_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&logp_arr);
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut nll_sum = 0.0f64;
    let mut cnt = 0usize;
    for pos in 0..(l - 1) {
        let target = tokens[pos + 1] as usize;
        if target < vocab {
            let lp = vals[pos * vocab + target] as f64;
            if lp.is_finite() {
                nll_sum -= lp;
                cnt += 1;
            }
        }
    }
    let mean_nll = if cnt > 0 { (nll_sum / cnt as f64) as f32 } else { 0.0 };
    let ppl = (mean_nll.min(20.0)).exp();
    Ok((mean_nll, ppl))
}

fn count_cjk_chars(text: &str) -> usize {
    text.chars()
        .filter(|&c| {
            let u = c as u32;
            (0x4E00..=0x9FFF).contains(&u) || (0x3400..=0x4DBF).contains(&u)
        })
        .count()
}

// ── 1. POST /v1/special/probe ────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct ProbeRequest {
    #[serde(default)]
    pub prompts: Vec<String>,
    #[serde(default)]
    pub baseline_prompts: Vec<String>,
    /// Optional `.wav` audio inputs (base64, `data:audio/...`, or local `.wav` path).
    #[serde(default)]
    pub audio_wavs_b64: Vec<String>,
    /// Optional baseline `.wav` audio inputs for Z-score calibration.
    #[serde(default)]
    pub baseline_audio_wavs_b64: Vec<String>,
    /// Audio activation pooling mode for monitor scoring: `"last_token"` (default) or `"audio_span_mean"`.
    #[serde(default)]
    pub audio_pool_mode: Option<String>,
    /// Return white-box multi-zone acoustic & transformer residual unit fingerprints per audio clip.
    #[serde(default)]
    pub return_audio_fingerprints: bool,
    #[serde(default)]
    pub monitors: Vec<MonitorBinding>,
    /// Optional registered profile name whose monitors should be used.
    #[serde(default)]
    pub profile: Option<String>,
    /// Optional index pairs `[idx_a, idx_b]` into `prompts` to compute counterfactual `Δz`.
    #[serde(default)]
    pub counterfactual_pairs: Vec<[usize; 2]>,
    /// Optional matched `[pos_idx, neg_idx]` pairs for bootstrap 95% CI, permutation p-value,
    /// Cohen's d, and ROC-AUROC statistical reporting.
    #[serde(default)]
    pub paired_eval: Vec<[usize; 2]>,
    /// Optional monitor names to include in `paired_stats` (empty => all monitors).
    #[serde(default)]
    pub eval_monitors: Vec<String>,
    /// Compute prefill mean NLL & Perplexity (`PPL`) per prompt for `PPL × Circuit` 2×2 profiling.
    #[serde(default)]
    pub compute_surprisal: bool,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub raw_mode: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeConceptRank {
    pub name: String,
    pub raw_score: f32,
    pub z_score: f32,
    pub peak_site: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioUtteranceFingerprint {
    pub num_audio_tokens: usize,
    pub embed_audio_l2: f32,
    pub embed_audio_dispersion_std: f32,
    pub embed_audio_unit: Vec<f32>,
    pub zone1_span_unit: Vec<f32>,
    pub zone2_span_unit: Vec<f32>,
    pub zone3_span_unit: Vec<f32>,
    pub zone1_last_unit: Vec<f32>,
    pub zone2_last_unit: Vec<f32>,
    pub zone3_last_unit: Vec<f32>,
}

fn l2_normalize_vec(v: &[f32]) -> Vec<f32> {
    let n2: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = n2.sqrt();
    if norm < 1e-12 {
        vec![0.0f32; v.len()]
    } else {
        v.iter().map(|&x| (x as f64 / norm) as f32).collect()
    }
}

fn pool_zone_unit(
    acts: &HashMap<(usize, BranchSite), Vec<f32>>,
    num_layers: usize,
    lo_frac: f32,
    hi_frac: f32,
) -> Vec<f32> {
    if num_layers == 0 {
        return Vec::new();
    }
    let l_lo = ((num_layers as f32 * lo_frac).floor() as usize).min(num_layers.saturating_sub(1));
    let l_hi = ((num_layers as f32 * hi_frac).ceil() as usize).clamp(l_lo + 1, num_layers);
    let h = acts.values().next().map_or(0, Vec::len);
    if h == 0 {
        return Vec::new();
    }
    let mut acc = vec![0.0f64; h];
    let mut cnt = 0usize;
    for l in l_lo..l_hi {
        for site in [BranchSite::Attn, BranchSite::Mlp] {
            if let Some(v) = acts.get(&(l, site))
                && v.len() == h
            {
                let vn2: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let vnorm = vn2.sqrt().max(1e-9);
                for (i, &x) in v.iter().enumerate() {
                    acc[i] += (x as f64) / vnorm;
                }
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        return vec![0.0f32; h];
    }
    let mean_v: Vec<f32> = acc.iter().map(|&x| (x / cnt as f64) as f32).collect();
    l2_normalize_vec(&mean_v)
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbePromptResult {
    pub index: usize,
    pub prompt_preview: String,
    pub token_count: usize,
    pub mean_nll: Option<f32>,
    pub ppl: Option<f32>,
    pub quadrant_hint: Option<String>,
    pub top_k_concepts: Vec<ProbeConceptRank>,
    pub scores: BTreeMap<String, f32>,
    pub z_scores: BTreeMap<String, f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_fingerprint: Option<AudioUtteranceFingerprint>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CounterfactualDeltaResult {
    pub pair: [usize; 2],
    pub max_abs_delta_z: f32,
    pub top_deltas: Vec<(String, f32)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeReport {
    pub model_fingerprint: String,
    pub monitor_count: usize,
    pub results: Vec<ProbePromptResult>,
    pub counterfactual_deltas: Vec<CounterfactualDeltaResult>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub paired_stats: Vec<PairedStatsSummary>,
    pub elapsed_ms: u64,
}

pub fn execute_probe(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &ProbeRequest,
) -> Result<ProbeReport> {
    use mlxcel_core::generate::LanguageModel;

    let t0 = std::time::Instant::now();
    let has_audio = !req.audio_wavs_b64.is_empty();
    let target_len = if has_audio {
        req.audio_wavs_b64.len()
    } else {
        req.prompts.len()
    };
    if target_len == 0 {
        bail!("probe requires at least one prompt or audio_wavs_b64 entry");
    }
    let use_span_pool = req.audio_pool_mode.as_deref().is_some_and(|m| {
        m.eq_ignore_ascii_case("audio_span_mean") || m.eq_ignore_ascii_case("span")
    });

    let mon_set = if !req.monitors.is_empty() {
        resolve_monitor_bindings(&req.monitors)?
    } else if let Some(ref prof_name) = req.profile {
        super::global_registry()
            .resolve(prof_name)
            .and_then(|p| p.monitors.clone())
            .ok_or_else(|| anyhow::anyhow!("profile '{prof_name}' not found or has no monitors"))?
    } else if has_audio && req.return_audio_fingerprints {
        Arc::new(MonitorSet {
            monitors: Vec::new(),
            watched_sites: std::collections::HashSet::new(),
            max_layer_idx: 0,
        })
    } else {
        bail!("probe requires either `monitors` or `profile` (or `return_audio_fingerprints: true` with `audio_wavs_b64`)");
    };

    // Baseline pass for Z-score calibration
    let mut base_vals: HashMap<String, Vec<f32>> = HashMap::new();
    if !req.baseline_audio_wavs_b64.is_empty() {
        for (bi, bwav) in req.baseline_audio_wavs_b64.iter().enumerate() {
            let bp = req.baseline_prompts.get(bi).map(String::as_str).unwrap_or("");
            let bundle =
                collect_audio_activations_full(model, tokenizer, bp, bwav, req.no_think, None, req.raw_mode)?;
            let acts = if use_span_pool && !bundle.audio_span_acts.is_empty() {
                &bundle.audio_span_acts
            } else {
                &bundle.last_token_acts
            };
            for (name, sc, _, _) in score_activations_against_monitors(acts, &mon_set) {
                base_vals.entry(name).or_default().push(sc);
            }
        }
    } else {
        for bp in &req.baseline_prompts {
            let toks = encode_prompt(tokenizer, bp, req.no_think, None, req.raw_mode)?;
            let acts = collect_prompt_activations(model, &toks)?;
            for (name, sc, _, _) in score_activations_against_monitors(&acts, &mon_set) {
                base_vals.entry(name).or_default().push(sc);
            }
        }
    }

    let num_layers = model.num_layers();

    // Target prompts / audio utterances pass (0 decoded tokens!)
    let mut raw_rows: Vec<(
        usize,
        String,
        usize,
        Option<(f32, f32)>,
        Vec<(String, f32, f32, String)>,
        Option<AudioUtteranceFingerprint>,
    )> = Vec::with_capacity(target_len);
    for idx in 0..target_len {
        let p = req.prompts.get(idx).map(String::as_str).unwrap_or("");
        if has_audio {
            let wav_src = &req.audio_wavs_b64[idx];
            let bundle = collect_audio_activations_full(
                model,
                tokenizer,
                p,
                wav_src,
                req.no_think,
                None,
                req.raw_mode,
            )?;
            let acts_for_mon = if use_span_pool && !bundle.audio_span_acts.is_empty() {
                &bundle.audio_span_acts
            } else {
                &bundle.last_token_acts
            };
            let scored = score_activations_against_monitors(acts_for_mon, &mon_set);
            let fp = if req.return_audio_fingerprints {
                Some(AudioUtteranceFingerprint {
                    num_audio_tokens: bundle.num_audio_tokens,
                    embed_audio_l2: bundle.embed_audio_l2,
                    embed_audio_dispersion_std: bundle.embed_audio_dispersion_std,
                    embed_audio_unit: l2_normalize_vec(&bundle.embed_audio_mean),
                    zone1_span_unit: pool_zone_unit(&bundle.audio_span_acts, num_layers, 0.0, 0.22),
                    zone2_span_unit: pool_zone_unit(&bundle.audio_span_acts, num_layers, 0.30, 0.70),
                    zone3_span_unit: pool_zone_unit(&bundle.audio_span_acts, num_layers, 0.75, 1.00),
                    zone1_last_unit: pool_zone_unit(&bundle.last_token_acts, num_layers, 0.0, 0.22),
                    zone2_last_unit: pool_zone_unit(&bundle.last_token_acts, num_layers, 0.30, 0.70),
                    zone3_last_unit: pool_zone_unit(&bundle.last_token_acts, num_layers, 0.75, 1.00),
                })
            } else {
                None
            };
            let preview: String = if !p.is_empty() {
                p.chars().take(120).collect()
            } else {
                format!("<audio:{idx}>")
            };
            raw_rows.push((idx, preview, bundle.total_tokens, None, scored, fp));
        } else {
            let toks = encode_prompt(tokenizer, p, req.no_think, None, req.raw_mode)?;
            let acts = collect_prompt_activations(model, &toks)?;
            let scored = score_activations_against_monitors(&acts, &mon_set);
            let surp = if req.compute_surprisal {
                Some(compute_prefill_surprisal(model, &toks)?)
            } else {
                None
            };
            let preview: String = p.chars().take(120).collect();
            raw_rows.push((idx, preview, toks.len(), surp, scored, None));
        }
    }

    // Compute per-monitor mean/std from baseline_prompts if provided, else across target prompts
    let mut stats: HashMap<String, (f32, f32)> = HashMap::new();
    for mon in &mon_set.monitors {
        let samples: Vec<f32> = if let Some(bv) = base_vals.get(&mon.label)
            && !bv.is_empty()
        {
            bv.clone()
        } else {
            raw_rows
                .iter()
                .filter_map(|(_, _, _, _, scs, _)| {
                    scs.iter().find(|(n, _, _, _)| n == &mon.label).map(|x| x.1)
                })
                .collect()
        };
        let n = samples.len().max(1) as f32;
        let mean = samples.iter().sum::<f32>() / n;
        let var = samples.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        stats.insert(mon.label.clone(), (mean, var.sqrt().max(1e-3)));
    }

    let mut results = Vec::with_capacity(raw_rows.len());
    for (idx, preview, tok_cnt, surp, scored, audio_fp) in raw_rows {
        let mut scores = BTreeMap::new();
        let mut z_scores = BTreeMap::new();
        let mut ranked = Vec::with_capacity(scored.len());
        let mut max_ern = 0.0f32;
        let mut max_domain = 0.0f32;
        for (name, sc, _pk, peak_site) in scored {
            let (mu, sd) = stats.get(&name).copied().unwrap_or((0.0, 1.0));
            let z = (sc - mu) / sd;
            let nl = name.to_ascii_lowercase();
            if nl.contains("ern") || nl.contains("hallu") || nl.contains("error") {
                max_ern = max_ern.max(z);
            } else {
                max_domain = max_domain.max(z);
            }
            scores.insert(name.clone(), sc);
            z_scores.insert(name.clone(), z);
            ranked.push(ProbeConceptRank {
                name,
                raw_score: sc,
                z_score: z,
                peak_site,
            });
        }
        ranked.sort_by(|a, b| {
            b.z_score
                .partial_cmp(&a.z_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranked.truncate(req.top_k);

        let quadrant_hint = surp.map(|(_, ppl)| {
            if ppl <= 12.0 && max_ern >= 1.0 {
                "Q2_CONFIDENT_HALLUCINATION_OR_ERROR".to_string()
            } else if ppl <= 12.0 && max_domain >= 0.5 {
                "Q1_TRUE_MASTERY".to_string()
            } else if ppl > 12.0 && max_domain < 0.3 {
                "Q3_ONTOLOGY_GAP".to_string()
            } else {
                "Q4_RELATIONAL_BOUNDARY_CONFLICT".to_string()
            }
        });

        results.push(ProbePromptResult {
            index: idx,
            prompt_preview: preview,
            token_count: tok_cnt,
            mean_nll: surp.map(|s| s.0),
            ppl: surp.map(|s| s.1),
            quadrant_hint,
            top_k_concepts: ranked,
            scores,
            z_scores,
            audio_fingerprint: audio_fp,
        });
    }

    let mut counterfactual_deltas = Vec::new();
    for &[a, b] in &req.counterfactual_pairs {
        if a < results.len() && b < results.len() {
            let mut deltas: Vec<(String, f32)> = results[b]
                .scores
                .iter()
                .filter_map(|(k, &vb)| results[a].scores.get(k).map(|&va| (k.clone(), vb - va)))
                .collect();
            deltas.sort_by(|x, y| {
                y.1.abs()
                    .partial_cmp(&x.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let max_abs = deltas.first().map_or(0.0, |d| d.1.abs());
            deltas.truncate(req.top_k);
            counterfactual_deltas.push(CounterfactualDeltaResult {
                pair: [a, b],
                max_abs_delta_z: max_abs,
                top_deltas: deltas,
            });
        }
    }

    let mut paired_stats = Vec::new();
    if !req.paired_eval.is_empty() {
        let target_monitors: Vec<String> = if req.eval_monitors.is_empty() {
            mon_set.monitors.iter().map(|m| m.label.clone()).collect()
        } else {
            req.eval_monitors.clone()
        };
        for (mi, mon_name) in target_monitors.iter().enumerate() {
            let mut pos_v = Vec::with_capacity(req.paired_eval.len());
            let mut neg_v = Vec::with_capacity(req.paired_eval.len());
            for &[pi, ni] in &req.paired_eval {
                if pi < results.len()
                    && ni < results.len()
                    && let (Some(&vp), Some(&vn)) =
                        (results[pi].scores.get(mon_name), results[ni].scores.get(mon_name))
                {
                    pos_v.push(vp as f64);
                    neg_v.push(vn as f64);
                }
            }
            if !pos_v.is_empty() {
                paired_stats.push(compute_paired_stats(
                    mon_name,
                    &pos_v,
                    &neg_v,
                    42u64.wrapping_add(mi as u64 * 1337),
                ));
            }
        }
    }

    Ok(ProbeReport {
        model_fingerprint: current_model_fingerprint(),
        monitor_count: mon_set.monitors.len(),
        results,
        counterfactual_deltas,
        paired_stats,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

// ── 2. POST /v1/special/scan/batch ───────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct BatchScanRequest {
    pub items: Vec<ScanRequest>,
    /// Optional directory to auto-run `adapters/analyze` after the batch completes.
    #[serde(default)]
    pub auto_analyze_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchScanItemSummary {
    pub index: usize,
    pub name: String,
    pub status: String,
    pub error: Option<String>,
    pub report: Option<ScanResult>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchScanReport {
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub items: Vec<BatchScanItemSummary>,
    pub analysis: Option<AnalyzeAdaptersReport>,
    pub elapsed_ms: u64,
}

pub fn execute_batch_scan(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &BatchScanRequest,
) -> Result<BatchScanReport> {
    let t0 = std::time::Instant::now();
    if req.items.is_empty() {
        bail!("batch scan requires at least one item");
    }
    let mut items_out = Vec::with_capacity(req.items.len());
    let mut succeeded = 0usize;
    let mut failed = 0usize;

    for (idx, item) in req.items.iter().enumerate() {
        let item_name = item
            .save_as
            .clone()
            .or_else(|| item.concept.clone())
            .unwrap_or_else(|| format!("item_{idx:03}"));
        let job_id = format!("batch-{idx:03}-{item_name}");
        match execute_scan(model, tokenizer, &job_id, item) {
            Ok(rep) => {
                succeeded += 1;
                items_out.push(BatchScanItemSummary {
                    index: idx,
                    name: item_name,
                    status: "completed".to_string(),
                    error: None,
                    report: Some(rep),
                });
            }
            Err(err) => {
                failed += 1;
                items_out.push(BatchScanItemSummary {
                    index: idx,
                    name: item_name,
                    status: "failed".to_string(),
                    error: Some(err.to_string()),
                    report: None,
                });
            }
        }
    }

    let analysis = req.auto_analyze_dir.as_ref().and_then(|dir| {
        analyze_adapters(&AnalyzeAdaptersRequest {
            dir: Some(dir.clone()),
            ..Default::default()
        })
        .ok()
    });

    Ok(BatchScanReport {
        total: req.items.len(),
        succeeded,
        failed,
        items: items_out,
        analysis,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

// ── 3. POST /v1/special/eval/sweep ───────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct SweepPoint {
    pub tag: String,
    #[serde(default)]
    pub rank2_adapters: Vec<Rank2Binding>,
    #[serde(default)]
    pub param_patches: Vec<ParamPatchSpec>,
    #[serde(default)]
    pub layer_loops: Vec<LayerLoopSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EvalSweepRequest {
    pub prompt: String,
    pub points: Vec<SweepPoint>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_top_k")]
    pub top_logprobs: usize,
    #[serde(default)]
    pub monitors: Vec<MonitorBinding>,
    /// Record per-generated-token `(step, token, logprob, prob_pct, entropy)` trajectories.
    #[serde(default)]
    pub trace_tokens: bool,
    /// Automatically synthesize and run a norm-matched orthogonal `<tag>__RANDOM_NULL`
    /// control arm for every sweep point with `rank2_adapters`.
    #[serde(default)]
    pub random_direction_control: bool,
    #[serde(default = "default_seed")]
    pub random_seed: u64,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub raw_mode: bool,
}

fn default_seed() -> u64 {
    42
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenTraceStep {
    pub step: usize,
    pub token_id: i32,
    pub token: String,
    pub logprob: f32,
    pub prob_pct: f32,
    pub entropy: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenProbEntry {
    pub token_id: i32,
    pub token: String,
    pub prob_pct: f32,
    pub logprob: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalSweepPointResult {
    pub tag: String,
    pub is_random_null: bool,
    pub text: String,
    pub tokens: usize,
    pub cjk_count: usize,
    pub elapsed_ms: u64,
    pub tps: f32,
    pub mean_token_entropy: f32,
    pub first_token_top_probs: Vec<TokenProbEntry>,
    pub monitor_scores: BTreeMap<String, f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub token_trace: Vec<TokenTraceStep>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalSweepReport {
    pub model_fingerprint: String,
    pub prompt_tokens: usize,
    pub results: Vec<EvalSweepPointResult>,
    pub elapsed_ms: u64,
}

fn build_ephemeral_profile(
    tag: &str,
    rank2: Option<Arc<Rank2AdapterSet>>,
    patches: Option<Arc<ParamPatchSet>>,
    loops: Vec<LayerLoopSpec>,
) -> Arc<ResolvedProfile> {
    Arc::new(ResolvedProfile {
        name: format!("__sweep_{tag}"),
        revision: 0,
        adapter_cache_salt: Some(format!("sweep_{tag}")),
        spec: ProfileSpec::default(),
        decoding_policy: Arc::new(Default::default()),
        resolved_ple_paths: Vec::new(),
        ple_overlay: None,
        resolved_rank2: Vec::new(),
        rank2_adapters: rank2,
        resolved_persona: None,
        persona_cartridge: None,
        layer_loops: Arc::new(loops),
        adaptive_loops: Arc::new(Vec::new()),
        monitors: None,
        param_patches: patches,
        decode_dynamics: None,
    })
}

pub(crate) fn greedy_generate_with_first_probs(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &[i32],
    max_tokens: usize,
    top_k: usize,
    trace_tokens: bool,
) -> Result<(String, usize, Vec<TokenProbEntry>, Vec<TokenTraceStep>, f32)> {
    let eos_ids = super::scanner::collect_eos_ids_pub(tokenizer);
    let active_schedule = super::active_layer_schedule(model.num_layers());
    let layer_state = match active_schedule.as_deref() {
        Some(sched) => model.make_layer_state_for_schedule(sched),
        None => model.make_layer_state(),
    };

    let argmax_and_stats = |v: &[f32]| -> (i32, f32, f32) {
        let lp = log_softmax_f32(v);
        let mut best_i = 0usize;
        let mut best_lp = f32::NEG_INFINITY;
        let mut ent = 0.0f64;
        for (i, &l) in lp.iter().enumerate() {
            if l > best_lp {
                best_lp = l;
                best_i = i;
            }
            if l > -20.0 {
                let p = (l as f64).exp();
                ent -= p * (l as f64);
            }
        }
        (best_i as i32, best_lp, ent as f32)
    };

    let extract_top = |logits: &[f32]| -> Vec<TokenProbEntry> {
        let lp = log_softmax_f32(logits);
        let mut idx: Vec<(usize, f32)> = lp.iter().copied().enumerate().collect();
        let k = top_k.min(idx.len());
        if k == 0 {
            return Vec::new();
        }
        idx.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        idx[..k].sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        idx[..k]
            .iter()
            .map(|&(tid, logp)| TokenProbEntry {
                token_id: tid as i32,
                token: tokenizer.decode(&[tid as u32], false).unwrap_or_default(),
                prob_pct: (logp.exp() * 100.0 * 100.0).round() / 100.0,
                logprob: logp,
            })
            .collect()
    };

    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut trace: Vec<TokenTraceStep> = Vec::new();
    let mut ent_sum = 0.0f64;
    let mut ent_cnt = 0usize;
    let top_probs;

    if let Some(mut layers) = layer_state {
        let l = prompt_tokens.len();
        let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, l as i32]);
        let req = LayerStateForward {
            input_ids: &input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: Some(l.saturating_sub(1)),
            seq_ids: None,
        };
        let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
        let first_arr = model
            .forward_layer_state(&req, std::slice::from_mut(&mut slice))
            .map_err(|e| anyhow::anyhow!("sweep prefill failed: {e}"))?;
        let first_logits = super::scanner::logits_array_to_f32_vec_pub(&first_arr);
        top_probs = extract_top(&first_logits);
        let (mut next_tok, mut next_lp, mut next_ent) = argmax_and_stats(&first_logits);

        for step in 0..max_tokens {
            if eos_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok as u32);
            ent_sum += next_ent as f64;
            ent_cnt += 1;
            if trace_tokens {
                trace.push(TokenTraceStep {
                    step,
                    token_id: next_tok,
                    token: tokenizer.decode(&[next_tok as u32], false).unwrap_or_default(),
                    logprob: next_lp,
                    prob_pct: (next_lp.exp() * 100.0 * 100.0).round() / 100.0,
                    entropy: next_ent,
                });
            }
            if generated.len() >= max_tokens {
                break;
            }
            let step_ids = mlxcel_core::from_slice_i32(&[next_tok], &[1, 1]);
            let step_req = LayerStateForward {
                input_ids: &step_ids,
                input_embeddings: None,
                mask: None,
                last_pos: Some(0),
                seq_ids: None,
            };
            let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
            let step_arr = model
                .forward_layer_state(&step_req, std::slice::from_mut(&mut slice))
                .map_err(|e| anyhow::anyhow!("sweep decode failed: {e}"))?;
            let step_logits = super::scanner::logits_array_to_f32_vec_pub(&step_arr);
            (next_tok, next_lp, next_ent) = argmax_and_stats(&step_logits);
        }
    } else {
        let mut caches = match active_schedule.as_deref() {
            Some(sched) => (0..sched.len())
                .map(|_| mlxcel_core::layers::KVCache::new())
                .collect(),
            None => model.make_caches(),
        };
        let l = prompt_tokens.len();
        let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, l as i32]);
        let first_arr =
            model.forward_last_logits(&input_ids, &mut caches, None, l.saturating_sub(1));
        let first_logits = super::scanner::logits_array_to_f32_vec_pub(&first_arr);
        top_probs = extract_top(&first_logits);
        let (mut next_tok, mut next_lp, mut next_ent) = argmax_and_stats(&first_logits);

        for step in 0..max_tokens {
            if eos_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok as u32);
            ent_sum += next_ent as f64;
            ent_cnt += 1;
            if trace_tokens {
                trace.push(TokenTraceStep {
                    step,
                    token_id: next_tok,
                    token: tokenizer.decode(&[next_tok as u32], false).unwrap_or_default(),
                    logprob: next_lp,
                    prob_pct: (next_lp.exp() * 100.0 * 100.0).round() / 100.0,
                    entropy: next_ent,
                });
            }
            if generated.len() >= max_tokens {
                break;
            }
            let step_ids = mlxcel_core::from_slice_i32(&[next_tok], &[1, 1]);
            let step_arr = model.forward_last_logits(&step_ids, &mut caches, None, 0);
            let step_logits = super::scanner::logits_array_to_f32_vec_pub(&step_arr);
            (next_tok, next_lp, next_ent) = argmax_and_stats(&step_logits);
        }
    }

    let text = tokenizer.decode(&generated, true).unwrap_or_default();
    let mean_ent = if ent_cnt > 0 { (ent_sum / ent_cnt as f64) as f32 } else { 0.0 };
    Ok((text, generated.len(), top_probs, trace, mean_ent))
}

pub fn execute_eval_sweep(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &EvalSweepRequest,
) -> Result<EvalSweepReport> {
    let t0 = std::time::Instant::now();
    if req.points.is_empty() {
        bail!("eval sweep requires at least one point");
    }
    let prompt_tokens = encode_prompt(tokenizer, &req.prompt, req.no_think, None, req.raw_mode)?;
    let mon_set = if !req.monitors.is_empty() {
        Some(resolve_monitor_bindings(&req.monitors)?)
    } else {
        None
    };

    let prev_profile = super::current_profile();
    let mut results = Vec::with_capacity(req.points.len() * if req.random_direction_control { 2 } else { 1 });

    for (pt_idx, pt) in req.points.iter().enumerate() {
        let rank2 = resolve_rank2_bindings(&pt.rank2_adapters)?;
        let patches = if pt.param_patches.is_empty() {
            None
        } else {
            Some(ParamPatchSet::compile(&pt.param_patches)?)
        };

        let mut arms: Vec<(String, bool, Option<Arc<Rank2AdapterSet>>)> =
            vec![(pt.tag.clone(), false, rank2.clone())];
        if req.random_direction_control
            && let Some(ref r2) = rank2
        {
            let null_r2 = synthesize_random_null_adapter(
                r2,
                req.random_seed.wrapping_add((pt_idx as u64 + 1) * 7919),
            );
            arms.push((format!("{}__RANDOM_NULL", pt.tag), true, Some(null_r2)));
        }

        for (arm_tag, is_null, arm_r2) in arms {
            let ephem = build_ephemeral_profile(&arm_tag, arm_r2, patches.clone(), pt.layer_loops.clone());
            super::set_active_profile(Some(ephem));

            let pt_t0 = std::time::Instant::now();
            let monitor_scores = if let Some(ref ms) = mon_set {
                let acts = collect_prompt_activations(model, &prompt_tokens)?;
                score_activations_against_monitors(&acts, ms)
                    .into_iter()
                    .map(|(n, sc, _, _)| (n, sc))
                    .collect()
            } else {
                BTreeMap::new()
            };

            let (text, tok_cnt, top_probs, token_trace, mean_ent) = greedy_generate_with_first_probs(
                model,
                tokenizer,
                &prompt_tokens,
                req.max_tokens,
                req.top_logprobs,
                req.trace_tokens,
            )?;
            let dt_ms = pt_t0.elapsed().as_millis() as u64;
            let tps = if dt_ms > 0 {
                (tok_cnt as f32) / (dt_ms as f32 / 1000.0)
            } else {
                0.0
            };
            let cjk = count_cjk_chars(&text);
            results.push(EvalSweepPointResult {
                tag: arm_tag,
                is_random_null: is_null,
                text,
                tokens: tok_cnt,
                cjk_count: cjk,
                elapsed_ms: dt_ms,
                tps,
                mean_token_entropy: mean_ent,
                first_token_top_probs: top_probs,
                monitor_scores,
                token_trace,
            });
        }
    }

    super::set_active_profile(prev_profile);

    Ok(EvalSweepReport {
        model_fingerprint: current_model_fingerprint(),
        prompt_tokens: prompt_tokens.len(),
        results,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

// ── 4. POST /v1/special/diff_mri (Quant-MRI / Diff-MRI Fingerprint & Compare) ─

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubParamStats {
    pub param_id: String,
    pub mean: f32,
    pub std: f32,
    pub max_abs: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitMarginStats {
    pub name: String,
    pub pos_mean: f32,
    pub neg_mean: f32,
    pub margin: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceFingerprint {
    pub model_fingerprint: String,
    pub calibration_prompts: Vec<String>,
    pub hub_param_ids: Vec<String>,
    pub hub_stats: BTreeMap<String, HubParamStats>,
    pub circuit_margins: Vec<CircuitMarginStats>,
    pub global_com: Option<f32>,
    pub global_dhr: Option<f32>,
    #[serde(default)]
    pub per_site_max_abs: BTreeMap<String, f32>,
    #[serde(default)]
    pub per_site_nonfinite_count: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiffMriPairPrompt {
    pub monitor: String,
    pub pos_prompts: Vec<String>,
    pub neg_prompts: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiffMriRequest {
    /// `"fingerprint"` (export reference anchor) or `"compare"` (audit current model vs reference).
    pub action: String,
    #[serde(default)]
    pub calibration_prompts: Vec<String>,
    #[serde(default)]
    pub hub_param_ids: Vec<String>,
    #[serde(default)]
    pub monitors: Vec<MonitorBinding>,
    #[serde(default)]
    pub margin_tests: Vec<DiffMriPairPrompt>,
    #[serde(default)]
    pub adapters_dir: Option<String>,
    /// Optional `layer_loops` active during activation telemetry (e.g. for FP16 >65,504 vs BF16 overflow profiling).
    #[serde(default)]
    pub layer_loops: Vec<LayerLoopSpec>,
    /// Path to save (`action="fingerprint"`) or load (`action="compare"`) the ReferenceFingerprint JSON.
    #[serde(default)]
    pub reference_path: Option<String>,
    #[serde(default)]
    pub reference_inline: Option<ReferenceFingerprint>,
    #[serde(default = "default_true")]
    pub no_think: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffMriCompareReport {
    pub reference_model: String,
    pub target_model: String,
    pub hff_hub_firing_fidelity: f32,
    pub smr_circuit_margin_retention: f32,
    pub delta_com: Option<f32>,
    pub dhr_retention: Option<f32>,
    pub composite_qfi_score: f32,
    pub per_hub_drift: Vec<(String, f32, f32)>,
    pub per_circuit_retention: Vec<(String, f32)>,
    pub quant_repair_patches: Vec<ParamPatchSpec>,
    pub elapsed_ms: u64,
}

fn measure_fingerprint(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompts: &[String],
    hub_ids: &[String],
    monitors: &[MonitorBinding],
    margin_tests: &[DiffMriPairPrompt],
    adapters_dir: Option<&str>,
    no_think: bool,
) -> Result<ReferenceFingerprint> {
    let mut parsed_hubs: Vec<(String, ParamId)> = Vec::new();
    for raw in hub_ids {
        for pid in parse_param_ids(raw)? {
            if pid.channel.is_some() {
                parsed_hubs.push((raw.clone(), pid));
            }
        }
    }

    let mut hub_vals: HashMap<String, Vec<f32>> = HashMap::new();
    let mut per_site_max_abs: BTreeMap<String, f32> = BTreeMap::new();
    let mut per_site_nonfinite_count: BTreeMap<String, usize> = BTreeMap::new();
    for p in prompts {
        let toks = encode_prompt(tokenizer, p, no_think, None, false)?;
        let acts = collect_prompt_activations(model, &toks)?;
        for (&(layer, site), vec) in &acts {
            let skey = format!("L{layer:02}.{}", site.as_str());
            let mut m_abs = per_site_max_abs.get(&skey).copied().unwrap_or(0.0f32);
            let mut nf = 0usize;
            for &v in vec {
                if v.is_finite() {
                    let av = v.abs();
                    if av > m_abs {
                        m_abs = av;
                    }
                } else {
                    nf += 1;
                }
            }
            per_site_max_abs.insert(skey.clone(), m_abs);
            *per_site_nonfinite_count.entry(skey).or_insert(0) += nf;
        }
        for (raw, pid) in &parsed_hubs {
            if let Some(ch) = pid.channel
                && let Some(vec) = acts.get(&(pid.layer, pid.site))
                && let Some(&v) = vec.get(ch)
            {
                hub_vals.entry(raw.clone()).or_default().push(v);
            }
        }
    }

    let mut hub_stats = BTreeMap::new();
    for (raw, vals) in hub_vals {
        let n = vals.len().max(1) as f32;
        let mean = vals.iter().sum::<f32>() / n;
        let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        hub_stats.insert(
            raw.clone(),
            HubParamStats {
                param_id: raw,
                mean,
                std: var.sqrt().max(1e-4),
                max_abs,
            },
        );
    }

    let mut circuit_margins = Vec::new();
    if !monitors.is_empty() && !margin_tests.is_empty() {
        let mon_set = resolve_monitor_bindings(monitors)?;
        for mt in margin_tests {
            let mut pos_s = Vec::new();
            for pp in &mt.pos_prompts {
                let toks = encode_prompt(tokenizer, pp, no_think, None, false)?;
                let acts = collect_prompt_activations(model, &toks)?;
                if let Some((_, sc, _, _)) = score_activations_against_monitors(&acts, &mon_set)
                    .into_iter()
                    .find(|(n, _, _, _)| n == &mt.monitor)
                {
                    pos_s.push(sc);
                }
            }
            let mut neg_s = Vec::new();
            for np in &mt.neg_prompts {
                let toks = encode_prompt(tokenizer, np, no_think, None, false)?;
                let acts = collect_prompt_activations(model, &toks)?;
                if let Some((_, sc, _, _)) = score_activations_against_monitors(&acts, &mon_set)
                    .into_iter()
                    .find(|(n, _, _, _)| n == &mt.monitor)
                {
                    neg_s.push(sc);
                }
            }
            let pm = pos_s.iter().sum::<f32>() / pos_s.len().max(1) as f32;
            let nm = neg_s.iter().sum::<f32>() / neg_s.len().max(1) as f32;
            circuit_margins.push(CircuitMarginStats {
                name: mt.monitor.clone(),
                pos_mean: pm,
                neg_mean: nm,
                margin: pm - nm,
            });
        }
    }

    let (global_com, global_dhr) = adapters_dir
        .and_then(|d| {
            analyze_adapters(&AnalyzeAdaptersRequest {
                dir: Some(d.to_string()),
                compute_matrix: false,
                ..Default::default()
            })
            .ok()
        })
        .and_then(|rep| {
            rep.depth_summary
                .into_iter()
                .find(|s| s.category == "ALL")
                .map(|s| (Some(s.center_of_mass), Some(s.deep_shallow_ratio)))
        })
        .unwrap_or((None, None));

    Ok(ReferenceFingerprint {
        model_fingerprint: current_model_fingerprint(),
        calibration_prompts: prompts.to_vec(),
        hub_param_ids: hub_ids.to_vec(),
        hub_stats,
        circuit_margins,
        global_com,
        global_dhr,
        per_site_max_abs,
        per_site_nonfinite_count,
    })
}

pub fn execute_diff_mri(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &DiffMriRequest,
) -> Result<serde_json::Value> {
    let t0 = std::time::Instant::now();
    let _loops_guard = if req.layer_loops.is_empty() {
        None
    } else {
        Some(super::enter_layer_loops_override(Some(Arc::new(req.layer_loops.clone()))))
    };
    match req.action.as_str() {
        "fingerprint" => {
            if req.calibration_prompts.is_empty() {
                bail!("diff_mri fingerprint requires `calibration_prompts`");
            }
            let fp = measure_fingerprint(
                model,
                tokenizer,
                &req.calibration_prompts,
                &req.hub_param_ids,
                &req.monitors,
                &req.margin_tests,
                req.adapters_dir.as_deref(),
                req.no_think,
            )?;
            if let Some(ref save_p) = req.reference_path {
                let s = serde_json::to_string_pretty(&fp)?;
                std::fs::write(save_p, s)
                    .with_context(|| format!("failed to write reference fingerprint to {save_p}"))?;
            }
            Ok(serde_json::json!({
                "action": "fingerprint",
                "saved_to": req.reference_path,
                "elapsed_ms": t0.elapsed().as_millis() as u64,
                "fingerprint": fp,
            }))
        }
        "compare" => {
            let ref_fp: ReferenceFingerprint = if let Some(ref inline) = req.reference_inline {
                inline.clone()
            } else if let Some(ref p) = req.reference_path {
                let raw = std::fs::read_to_string(p)
                    .with_context(|| format!("failed to read reference fingerprint {p}"))?;
                serde_json::from_str(&raw)?
            } else {
                bail!("diff_mri compare requires `reference_path` or `reference_inline`");
            };

            let cur_fp = measure_fingerprint(
                model,
                tokenizer,
                &ref_fp.calibration_prompts,
                &ref_fp.hub_param_ids,
                &req.monitors,
                &req.margin_tests,
                req.adapters_dir.as_deref(),
                req.no_think,
            )?;

            // HFF (Hub Firing Fidelity) & auto Quant-Repair patches
            let mut drift_sum = 0.0f32;
            let mut drift_cnt = 0usize;
            let mut per_hub_drift = Vec::new();
            let mut quant_repair_patches = Vec::new();
            for (pid, rstat) in &ref_fp.hub_stats {
                if let Some(cstat) = cur_fp.hub_stats.get(pid) {
                    let norm_drift = (cstat.mean - rstat.mean).abs() / rstat.std.max(1e-4);
                    let clip_ratio = cstat.max_abs / rstat.max_abs.max(1e-4);
                    drift_sum += norm_drift;
                    drift_cnt += 1;
                    per_hub_drift.push((pid.clone(), norm_drift, clip_ratio));
                    let delta = rstat.mean - cstat.mean;
                    if norm_drift >= 0.25 && delta.is_finite() {
                        quant_repair_patches.push(ParamPatchSpec {
                            id: pid.clone(),
                            op: ParamPatchOp::Add,
                            value: Some(delta),
                            min: None,
                            max: None,
                            rms_norm: false,
                        });
                    }
                }
            }
            let hff = if drift_cnt > 0 {
                (-(drift_sum / drift_cnt as f32)).exp()
            } else {
                1.0
            };

            // SMR (Circuit Margin Retention)
            let mut smr_sum = 0.0f32;
            let mut smr_cnt = 0usize;
            let mut per_circuit_retention = Vec::new();
            for rm in &ref_fp.circuit_margins {
                if let Some(cm) = cur_fp.circuit_margins.iter().find(|x| x.name == rm.name) {
                    let ret = (cm.margin / rm.margin.abs().max(1e-4)).clamp(0.0, 1.25);
                    smr_sum += ret.min(1.0);
                    smr_cnt += 1;
                    per_circuit_retention.push((rm.name.clone(), ret));
                }
            }
            let smr = if smr_cnt > 0 {
                smr_sum / smr_cnt as f32
            } else {
                1.0
            };

            let delta_com = match (cur_fp.global_com, ref_fp.global_com) {
                (Some(c), Some(r)) => Some(c - r),
                _ => None,
            };
            let dhr_retention = match (cur_fp.global_dhr, ref_fp.global_dhr) {
                (Some(c), Some(r)) if r > 1e-4 => Some((c / r).clamp(0.0, 1.25)),
                _ => None,
            };
            let dhr_score = dhr_retention.unwrap_or(1.0).min(1.0);
            let qfi = 100.0 * (0.40 * hff + 0.40 * smr + 0.20 * dhr_score);

            let rep = DiffMriCompareReport {
                reference_model: ref_fp.model_fingerprint,
                target_model: cur_fp.model_fingerprint,
                hff_hub_firing_fidelity: hff,
                smr_circuit_margin_retention: smr,
                delta_com,
                dhr_retention,
                composite_qfi_score: qfi,
                per_hub_drift,
                per_circuit_retention,
                quant_repair_patches,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            };
            Ok(serde_json::to_value(rep)?)
        }
        other => bail!("unsupported diff_mri action '{other}' (expected 'fingerprint' or 'compare')"),
    }
}
