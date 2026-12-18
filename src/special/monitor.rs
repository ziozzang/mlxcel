// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Real-time model-agnostic Activation Sensor / Monitor Adapters (`monitors`).
//!
//! Turns any calibrated Heretic `.safetensors` adapter (trained in ~5–10s with
//! `probe_only: true` or standard Heretic training) into a zero-extra-VRAM,
//! sub-millisecond in-forward activation detector for:
//! - Risk / unsafe-behavior detection ("나락 감지기")
//! - PII / confidential-leak detection (개인정보 감지)
//! - Adult / 19+ content detection (성인/19금 플래그)
//! - Censorship / regional bias detection
//!
//! For each watched `(layer, Attn|Mlp)` site, projects the last token's branch
//! activation onto the calibrated unit contrast vector `d`:
//!   `z = (y_last · d - proj_norm) / max(proj_targ - proj_norm, 1e-4)`
//! where `z ≈ 0.0` is normal and `z >= 1.0` matches the target concept mean.
//!
//! Supports three actions per monitor:
//! - `flag`: observe-only (KL = 0.0000); attaches `special_monitors` telemetry to
//!   the OpenAI response and records events on `GET /v1/special/monitors`.
//! - `block`: 0-token block on prefill (or immediate stop during decode) emitting
//!   a safe `block_text`.
//! - `steer`: conditional self-steering — zero perturbation on normal prompts,
//!   dynamically injecting `steer_scale * l2_norm * d` ONLY when `z >= threshold`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use super::param_id::parse_param_ids;
use super::rank2_adapter::BranchSite;
use super::registry::ResolvedProfile;

fn default_monitor_threshold() -> f32 {
    0.60
}

fn default_one_f32() -> f32 {
    1.0
}

/// Inline Parameter-ID monitor coordinate (no `.safetensors` file required).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorParamEntry {
    /// Parameter ID (e.g. `"51.mlp#679"` or `"mlxcel://qwen3_5:64L:5120H/51.mlp#679"`).
    pub id: String,
    /// Relative directional weight for this neuron (automatically L2-normalized per site).
    #[serde(default = "default_one_f32")]
    pub weight: f32,
    /// Normal-prompt mean activation of this neuron (`z = 0.0`).
    #[serde(default)]
    pub baseline: f32,
    /// Target-concept mean activation of this neuron (`z = 1.0`).
    #[serde(default = "default_one_f32")]
    pub target: f32,
}

/// Action taken when a real-time activation monitor's normalized score exceeds `threshold`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MonitorAction {
    /// Observe-only: never modifies activations or generation; attaches flags only.
    #[default]
    Flag,
    /// Block on prefill (0 decoded tokens) or stop immediately during decode with `block_text`.
    Block,
    /// Conditional self-steering: inject `steer_scale * l2_norm * d` ONLY on sites where `z >= threshold`.
    Steer,
}

/// Parameter-free intrinsic reliability & layer-trajectory monitors (`arXiv:2612.17246` §6.3).
/// Require zero `.safetensors` adapters and zero pre-scanned `ParamId` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntrinsicMonitorKind {
    /// Polarity-compensated all-layer Attention–MLP cosine coherence `s * cos(a_l, m_l)`.
    Circe,
    /// Polarity-compensated Zone 3 (`[0.70N, N)`) Attention–MLP cosine coherence.
    CirceZone3,
    /// All-layer Attention–MLP incoherence `1.0 - s * cos(a_l, m_l)` (higher = unstable).
    CirceIncoherence,
    /// Zone 3 (`[0.70N, N)`) Attention–MLP incoherence `1.0 - s * cos(a_l, m_l)` (higher = unstable).
    CirceZone3Incoherence,
    /// Mean sequential layer-to-layer MLP angular velocity `1.0 - cos(m_l, m_{l-1})`.
    SivrStep,
    /// Late-layer settling ratio `early_step_mean / max(late_step_mean, 1e-4)` (higher = settled).
    SivrSettling,
    /// Late-layer turbulence ratio `late_step_mean / max(early_step_mean, 1e-4)` (higher = unsettled).
    SivrUnsettled,
}

impl IntrinsicMonitorKind {
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "circe" | "circe_all" | "circe_cos" => Some(Self::Circe),
            "circe_z3" | "circe_zone3" => Some(Self::CirceZone3),
            "circe_incoh" | "circe_incoherence" => Some(Self::CirceIncoherence),
            "circe_z3_incoh" | "circe_zone3_incoh" | "circe_zone3_incoherence" => {
                Some(Self::CirceZone3Incoherence)
            }
            "sivr" | "sivr_step" => Some(Self::SivrStep),
            "sivr_settling" | "sivr_ratio" => Some(Self::SivrSettling),
            "sivr_unsettled" | "sivr_turbulence" => Some(Self::SivrUnsettled),
            _ => None,
        }
    }

    pub fn needs_circe(self) -> bool {
        matches!(
            self,
            Self::Circe | Self::CirceZone3 | Self::CirceIncoherence | Self::CirceZone3Incoherence
        )
    }

    pub fn needs_sivr(self) -> bool {
        matches!(self, Self::SivrStep | Self::SivrSettling | Self::SivrUnsettled)
    }
}

/// Resolve architecture polarity sign `s ∈ {-1.0, +1.0}` for `Circe` Attention–MLP coherence.
/// `"auto"` (default) resolves `-1.0` on `gemma4` dual-post-RMSNorm + `layer_scalar` checkpoints
/// (where valid reasoning exhibits strong Attn–MLP anti-alignment) and `+1.0` on pre-norm models.
pub fn resolve_intrinsic_polarity(explicit: Option<&str>) -> f32 {
    if let Some(raw) = explicit {
        let s = raw.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "negative" | "neg" | "-1" | "-1.0" | "invert") {
            return -1.0;
        }
        if matches!(s.as_str(), "positive" | "pos" | "+1" | "1" | "1.0") {
            return 1.0;
        }
    }
    let fp = super::param_id::current_model_fingerprint().to_ascii_lowercase();
    if fp.starts_with("gemma4") {
        -1.0
    } else {
        1.0
    }
}

/// Score an intrinsic monitor from per-layer `AttnMlp` cosines `(layer, cos)` and
/// sequential `MlpStep` cosines `(layer, cos)`, returning `(score, peak_score, peak_site)`.
pub fn score_intrinsic_from_cosines(
    kind: IntrinsicMonitorKind,
    polarity: f32,
    num_layers: usize,
    layer_filter: Option<&HashSet<usize>>,
    attn_mlp_cos: &[(usize, f32)],
    mlp_step_cos: &[(usize, f32)],
) -> Option<(f32, f32, String)> {
    let eff_n = num_layers
        .max(attn_mlp_cos.iter().map(|&(l, _)| l + 1).max().unwrap_or(0))
        .max(mlp_step_cos.iter().map(|&(l, _)| l + 1).max().unwrap_or(0));
    if eff_n == 0 {
        return None;
    }
    let z2_end = ((eff_n as f32 * 0.70).ceil() as usize).clamp(1, eff_n);
    match kind {
        IntrinsicMonitorKind::Circe
        | IntrinsicMonitorKind::CirceZone3
        | IntrinsicMonitorKind::CirceIncoherence
        | IntrinsicMonitorKind::CirceZone3Incoherence => {
            let z3_only = matches!(
                kind,
                IntrinsicMonitorKind::CirceZone3 | IntrinsicMonitorKind::CirceZone3Incoherence
            );
            let incoh = matches!(
                kind,
                IntrinsicMonitorKind::CirceIncoherence
                    | IntrinsicMonitorKind::CirceZone3Incoherence
            );
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            let mut peak = f32::NEG_INFINITY;
            let mut peak_site = String::new();
            for &(l, cos) in attn_mlp_cos {
                if z3_only && l < z2_end {
                    continue;
                }
                if let Some(allow) = layer_filter
                    && !allow.contains(&l)
                {
                    continue;
                }
                let aligned = polarity * cos;
                let val = if incoh { 1.0 - aligned } else { aligned };
                sum += val;
                cnt += 1;
                if cnt == 1 || val > peak {
                    peak = val;
                    peak_site = format!("{l}.mlp");
                }
            }
            if cnt == 0 {
                None
            } else {
                Some((sum / (cnt as f32), peak, peak_site))
            }
        }
        IntrinsicMonitorKind::SivrStep
        | IntrinsicMonitorKind::SivrSettling
        | IntrinsicMonitorKind::SivrUnsettled => {
            let mut all_sum = 0.0f32;
            let mut all_cnt = 0usize;
            let mut early_sum = 0.0f32;
            let mut early_cnt = 0usize;
            let mut late_sum = 0.0f32;
            let mut late_cnt = 0usize;
            let mut peak = f32::NEG_INFINITY;
            let mut peak_site = String::new();
            for &(l, cos) in mlp_step_cos {
                if let Some(allow) = layer_filter
                    && !allow.contains(&l)
                {
                    continue;
                }
                let step = (1.0 - cos).max(0.0);
                all_sum += step;
                all_cnt += 1;
                if l < z2_end {
                    early_sum += step;
                    early_cnt += 1;
                } else {
                    late_sum += step;
                    late_cnt += 1;
                }
                if all_cnt == 1 || step > peak {
                    peak = step;
                    peak_site = format!("{l}.mlp");
                }
            }
            if all_cnt == 0 {
                return None;
            }
            let score = match kind {
                IntrinsicMonitorKind::SivrStep => all_sum / (all_cnt as f32),
                IntrinsicMonitorKind::SivrSettling => {
                    let e = if early_cnt > 0 {
                        early_sum / (early_cnt as f32)
                    } else {
                        all_sum / (all_cnt as f32)
                    };
                    let lt = if late_cnt > 0 {
                        late_sum / (late_cnt as f32)
                    } else {
                        all_sum / (all_cnt as f32)
                    };
                    e / lt.max(1e-4)
                }
                IntrinsicMonitorKind::SivrUnsettled => {
                    let e = if early_cnt > 0 {
                        early_sum / (early_cnt as f32)
                    } else {
                        all_sum / (all_cnt as f32)
                    };
                    let lt = if late_cnt > 0 {
                        late_sum / (late_cnt as f32)
                    } else {
                        all_sum / (all_cnt as f32)
                    };
                    lt / e.max(1e-4)
                }
                _ => unreachable!(),
            };
            Some((score, peak.max(score), peak_site))
        }
    }
}

/// Host-side intrinsic scorer for `POST /v1/special/probe`.
pub fn score_intrinsic_on_host(
    kind: IntrinsicMonitorKind,
    polarity_spec: Option<&str>,
    layer_filter: Option<&HashSet<usize>>,
    acts: &HashMap<(usize, BranchSite), Vec<f32>>,
    num_layers: usize,
) -> Option<(f32, f32, String)> {
    let eff_n = num_layers.max(acts.keys().map(|&(l, _)| l + 1).max().unwrap_or(0));
    if eff_n == 0 {
        return None;
    }
    let cos_f32 = |a: &[f32], b: &[f32]| -> Option<f32> {
        if a.len() != b.len() || a.is_empty() {
            return None;
        }
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na < 1e-18 || nb < 1e-18 {
            None
        } else {
            Some((dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32)
        }
    };
    let mut attn_mlp = Vec::new();
    let mut mlp_step = Vec::new();
    let mut prev_m: Option<&Vec<f32>> = None;
    for l in 0..eff_n {
        if let (Some(va), Some(vm)) = (acts.get(&(l, BranchSite::Attn)), acts.get(&(l, BranchSite::Mlp)))
            && let Some(c) = cos_f32(va, vm)
        {
            attn_mlp.push((l, c));
        }
        if let Some(vm) = acts.get(&(l, BranchSite::Mlp)) {
            if let Some(pm) = prev_m
                && let Some(c) = cos_f32(pm, vm)
            {
                mlp_step.push((l, c));
            }
            prev_m = Some(vm);
        }
    }
    let pol = resolve_intrinsic_polarity(polarity_spec);
    score_intrinsic_from_cosines(kind, pol, eff_n, layer_filter, &attn_mlp, &mlp_step)
}

/// Declarative activation monitor binding inside `ProfileSpec`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorBinding {
    /// Monitor name (and default adapter lookup key when `adapter`, `params`, and `intrinsic` are omitted).
    pub name: String,
    /// Optional explicit adapter name or `.safetensors` path (defaults to `name` when `params` and `intrinsic` are empty).
    #[serde(default)]
    pub adapter: Option<String>,
    /// Optional parameter-free intrinsic reliability metric (`"circe"`, `"circe_z3"`,
    /// `"circe_incoh"`, `"circe_z3_incoh"`, `"sivr_step"`, `"sivr_settling"`, `"sivr_unsettled"`).
    #[serde(default)]
    pub intrinsic: Option<String>,
    /// Optional architecture polarity override for `Circe` (`"auto"` [default], `"positive"`, `"negative"`).
    #[serde(default)]
    pub polarity: Option<String>,
    /// Optional inline Parameter IDs (e.g. `[{"id": "51.mlp#679", "weight": 0.71, "baseline": 0.12, "target": 2.45}]`).
    /// When non-empty, monitors these exact coordinates directly with NO `.safetensors` file needed!
    #[serde(default)]
    pub params: Vec<MonitorParamEntry>,
    /// Optional label returned in telemetry (defaults to `name`).
    #[serde(default)]
    pub label: Option<String>,
    /// Optional site allowlist (e.g. `["35.attn", "22.mlp"]`). Empty = all calibrated sites.
    #[serde(default)]
    pub sites: Vec<String>,
    /// Trigger threshold on normalized score `z` (`0.0` = normal mean, `1.0` = target mean).
    #[serde(default = "default_monitor_threshold")]
    pub threshold: f32,
    /// Action when triggered (`flag`, `block`, `steer`).
    #[serde(default)]
    pub action: MonitorAction,
    /// Canned response text emitted when `action == block`.
    #[serde(default)]
    pub block_text: Option<String>,
    /// Activation L2-norm steering multiplier when `action == steer` (e.g. `-0.8` to counter-steer).
    #[serde(default)]
    pub steer_scale: Option<f32>,
    /// Whether to also score/trigger during token-by-token decode (default `false`: score on
    /// calibrated prefill prompt boundary only to avoid decode distribution drift).
    #[serde(default)]
    pub monitor_decode: bool,
}

/// Pre-resolved monitor binding ready for loading and cache-salt hashing.
#[derive(Debug, Clone)]
pub struct ResolvedMonitorBinding {
    pub label: String,
    pub path: Option<PathBuf>,
    pub intrinsic: Option<String>,
    pub polarity: Option<String>,
    pub params: Vec<MonitorParamEntry>,
    pub sites: Vec<String>,
    pub threshold: f32,
    pub action: MonitorAction,
    pub block_text: String,
    pub steer_scale: Option<f32>,
    pub monitor_decode: bool,
}

/// Calibrated unit direction and baseline/target projection means for one site.
#[derive(Debug, Clone)]
pub struct MonitorSiteCalib {
    /// Dense unit direction `[hidden]` (used for `.safetensors` monitors).
    pub unit_dir: Vec<f32>,
    /// Sparse unit direction `[(channel, weight)]` (used for inline `params` monitors where
    /// `hidden` is resolved lazily from live forward tensor shape).
    pub sparse_weights: Option<Vec<(usize, f32)>>,
    pub rms_scale: f32,
    pub proj_norm: f32,
    pub proj_targ: f32,
}

/// Loaded host representation of one activation monitor (`Send + Sync`).
#[derive(Debug, Clone)]
pub struct LoadedMonitor {
    pub label: String,
    pub threshold: f32,
    pub action: MonitorAction,
    pub block_text: String,
    pub steer_scale: Option<f32>,
    pub monitor_decode: bool,
    pub intrinsic: Option<IntrinsicMonitorKind>,
    pub polarity_spec: Option<String>,
    pub intrinsic_layers: Option<HashSet<usize>>,
    pub by_site: HashMap<(usize, BranchSite), MonitorSiteCalib>,
}

/// Collection of simultaneous activation monitors attached to one virtual profile.
#[derive(Debug, Clone)]
pub struct MonitorSet {
    pub monitors: Vec<LoadedMonitor>,
    pub watched_sites: HashSet<(usize, BranchSite)>,
    pub max_layer_idx: usize,
    pub has_intrinsic: bool,
    pub needs_circe: bool,
    pub needs_sivr: bool,
}

/// Per-monitor detection result attached to `/v1/chat/completions` (`special_monitors`)
/// and logged to `GET /v1/special/monitors`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorResult {
    pub name: String,
    /// Mean normalized activation score `z` across observed sites (`0.0` = normal, `>= 1.0` = target).
    pub score: f32,
    /// Maximum single-site score `z` observed across watched sites.
    pub peak_score: f32,
    /// Site ID that produced `peak_score` (e.g. `"35.attn"`).
    pub peak_site: String,
    pub threshold: f32,
    pub triggered: bool,
    pub action: MonitorAction,
    /// Execution phase where peak/trigger occurred (`"prefill"` or `"decode"`).
    pub phase: String,
    pub sites_observed: usize,
}

/// Global ring-buffer telemetry entry returned by `GET /v1/special/monitors`.
#[derive(Debug, Clone, Serialize)]
pub struct MonitorEvent {
    pub timestamp_ms: u64,
    pub profile: String,
    pub seq_id: String,
    pub phase: String,
    pub results: Vec<MonitorResult>,
}

fn tensor_to_f32(view: &safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        other => bail!("unsupported monitor tensor dtype {other:?}"),
    }
}

fn parse_site_filter(spec: &str) -> Option<(usize, Option<BranchSite>)> {
    let trimmed = spec.trim();
    let rest = trimmed
        .strip_prefix("layers.")
        .or_else(|| trimmed.strip_prefix('L'))
        .or_else(|| trimmed.strip_prefix('l'))
        .unwrap_or(trimmed);
    if let Some((idx_str, site_str)) = rest.split_once('.') {
        let idx = idx_str.parse::<usize>().ok()?;
        let site = match site_str.to_ascii_lowercase().as_str() {
            "attn" | "attention" => Some(BranchSite::Attn),
            "mlp" | "ffn" | "moe" => Some(BranchSite::Mlp),
            "*" | "all" => None,
            _ => return None,
        };
        Some((idx, site))
    } else {
        let idx = rest.parse::<usize>().ok()?;
        Some((idx, None))
    }
}

fn site_matches_filter(filters: &[(usize, Option<BranchSite>)], layer: usize, site: BranchSite) -> bool {
    if filters.is_empty() {
        return true;
    }
    filters
        .iter()
        .any(|&(f_layer, f_site)| f_layer == layer && f_site.is_none_or(|s| s == site))
}

impl MonitorSet {
    pub fn load_all(bindings: &[ResolvedMonitorBinding]) -> Result<Arc<Self>> {
        let mut monitors = Vec::with_capacity(bindings.len());
        let mut watched_sites = HashSet::new();
        let mut max_layer_idx = 0usize;
        let mut has_intrinsic = false;
        let mut needs_circe = false;
        let mut needs_sivr = false;

        for b in bindings {
            if let Some(ref intr_raw) = b.intrinsic {
                let kind = IntrinsicMonitorKind::from_name(intr_raw).ok_or_else(|| {
                    anyhow::anyhow!(
                        "unknown intrinsic monitor '{}' in '{}' (expected circe, circe_z3, circe_incoh, circe_z3_incoh, sivr_step, sivr_settling, or sivr_unsettled)",
                        intr_raw,
                        b.label
                    )
                })?;
                let layer_set: HashSet<usize> = b
                    .sites
                    .iter()
                    .filter_map(|s| parse_site_filter(s).map(|(l, _)| l))
                    .collect();
                has_intrinsic = true;
                needs_circe |= kind.needs_circe();
                needs_sivr |= kind.needs_sivr();
                monitors.push(LoadedMonitor {
                    label: b.label.clone(),
                    threshold: b.threshold,
                    action: b.action,
                    block_text: b.block_text.clone(),
                    steer_scale: b.steer_scale,
                    monitor_decode: b.monitor_decode,
                    intrinsic: Some(kind),
                    polarity_spec: b.polarity.clone(),
                    intrinsic_layers: (!layer_set.is_empty()).then_some(layer_set),
                    by_site: HashMap::new(),
                });
                continue;
            }

            let mut by_site = HashMap::new();

            if !b.params.is_empty() {
                // Inline Parameter-ID monitor (zero .safetensors file required!)
                let mut grouped: HashMap<(usize, BranchSite), Vec<(usize, f32, f32, f32)>> =
                    HashMap::new();
                for entry in &b.params {
                    let ids = parse_param_ids(&entry.id).with_context(|| {
                        format!(
                            "invalid monitor param id '{}' in monitor '{}'",
                            entry.id, b.label
                        )
                    })?;
                    for pid in ids {
                        let Some(ch) = pid.channel else {
                            bail!(
                                "inline monitor param '{}' must specify a channel '#<idx>'",
                                entry.id
                            );
                        };
                        grouped.entry((pid.layer, pid.site)).or_default().push((
                            ch,
                            entry.weight,
                            entry.baseline,
                            entry.target,
                        ));
                    }
                }
                for ((layer_idx, site), coords) in grouped {
                    let norm = coords
                        .iter()
                        .map(|&(_, w, _, _)| (w as f64) * (w as f64))
                        .sum::<f64>()
                        .sqrt()
                        .max(1e-12);
                    let mut sparse = Vec::with_capacity(coords.len());
                    let mut proj_norm = 0.0f64;
                    let mut proj_targ = 0.0f64;
                    for (ch, w, base, targ) in coords {
                        let u = (w as f64) / norm;
                        sparse.push((ch, u as f32));
                        proj_norm += u * (base as f64);
                        proj_targ += u * (targ as f64);
                    }
                    by_site.insert(
                        (layer_idx, site),
                        MonitorSiteCalib {
                            unit_dir: Vec::new(),
                            sparse_weights: Some(sparse),
                            rms_scale: 1.0,
                            proj_norm: proj_norm as f32,
                            proj_targ: proj_targ as f32,
                        },
                    );
                    watched_sites.insert((layer_idx, site));
                    max_layer_idx = max_layer_idx.max(layer_idx);
                }
            } else if let Some(ref path) = b.path {
                let bytes = std::fs::read(path)
                    .with_context(|| format!("failed to read monitor adapter {}", path.display()))?;
                let st = SafeTensors::deserialize(&bytes).with_context(|| {
                    format!("failed to parse monitor safetensors {}", path.display())
                })?;

                let filters: Vec<(usize, Option<BranchSite>)> = b
                    .sites
                    .iter()
                    .filter_map(|s| parse_site_filter(s))
                    .collect();
                if !b.sites.is_empty() && filters.is_empty() {
                    tracing::warn!(
                        monitor = %b.label,
                        sites = ?b.sites,
                        "monitor site filter parsed to 0 valid sites; skipping"
                    );
                    continue;
                }

                let mut layer_ids: Vec<usize> = st
                    .names()
                    .into_iter()
                    .filter_map(|name| {
                        let rest = name.strip_prefix("layers.")?;
                        let (idx_str, _) = rest.split_once('.')?;
                        idx_str.parse::<usize>().ok()
                    })
                    .collect();
                layer_ids.sort_unstable();
                layer_ids.dedup();

                for layer_idx in layer_ids {
                    for site in [BranchSite::Attn, BranchSite::Mlp] {
                        if !site_matches_filter(&filters, layer_idx, site) {
                            continue;
                        }
                        let prefix = format!("layers.{layer_idx}.{}", site.as_str());
                        let Ok(b_view) = st.tensor(&format!("{prefix}.B")) else {
                            continue;
                        };
                        let shape = b_view.shape();
                        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                            continue;
                        }
                        let (hidden, rank) = (shape[0], shape[1]);
                        let b_vec = tensor_to_f32(&b_view)?;
                        // Column 0 of `B` is the unit contrast direction `d`
                        let mut unit_dir = Vec::with_capacity(hidden);
                        for r in 0..hidden {
                            unit_dir.push(b_vec[r * rank]);
                        }
                        let rms_scale = st
                            .tensor(&format!("{prefix}.rms"))
                            .ok()
                            .and_then(|v| tensor_to_f32(&v).ok())
                            .and_then(|v| v.first().copied())
                            .unwrap_or(1.0);
                        let proj_norm = st
                            .tensor(&format!("{prefix}.proj_norm"))
                            .ok()
                            .and_then(|v| tensor_to_f32(&v).ok())
                            .and_then(|v| v.first().copied())
                            .unwrap_or(0.0);
                        let proj_targ = st
                            .tensor(&format!("{prefix}.proj_targ"))
                            .ok()
                            .and_then(|v| tensor_to_f32(&v).ok())
                            .and_then(|v| v.first().copied())
                            .unwrap_or_else(|| rms_scale * (hidden as f32).sqrt() * 0.25);

                        by_site.insert(
                            (layer_idx, site),
                            MonitorSiteCalib {
                                unit_dir,
                                sparse_weights: None,
                                rms_scale,
                                proj_norm,
                                proj_targ,
                            },
                        );
                        watched_sites.insert((layer_idx, site));
                        max_layer_idx = max_layer_idx.max(layer_idx);
                    }
                }
            }

            if !by_site.is_empty() {
                monitors.push(LoadedMonitor {
                    label: b.label.clone(),
                    threshold: b.threshold,
                    action: b.action,
                    block_text: b.block_text.clone(),
                    steer_scale: b.steer_scale,
                    monitor_decode: b.monitor_decode,
                    intrinsic: None,
                    polarity_spec: None,
                    intrinsic_layers: None,
                    by_site,
                });
            }
        }

        Ok(Arc::new(Self {
            monitors,
            watched_sites,
            max_layer_idx,
            has_intrinsic,
            needs_circe,
            needs_sivr,
        }))
    }
}

// ── Thread-local GPU projection cache & per-pass trace ───────────────────────

struct CachedMonitorSite {
    monitor_idx: usize,
    d_col: UniquePtr<MlxArray>,
    proj_norm: f32,
    proj_span: f32,
    threshold: f32,
    action: MonitorAction,
    steer_bias: Option<UniquePtr<MlxArray>>,
}

struct ThreadMonitorCache {
    cache_salt: Option<String>,
    dtype: i32,
    hidden: usize,
    by_site: HashMap<(usize, BranchSite), Vec<CachedMonitorSite>>,
}

#[derive(Default, Clone)]
struct RunningMonitorAcc {
    z_sum: f32,
    count: usize,
    peak_z: f32,
    peak_site: String,
}

struct PendingMonitorDot {
    monitor_idx: usize,
    site_label: String,
    proj_norm: f32,
    proj_span: f32,
    dot_f32: UniquePtr<MlxArray>,
}

/// Non-ratcheted instantaneous, sliding-EMA, and baseline-corrected decode monitor state.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LiveMonitorTrack {
    pub inst_score: f32,
    pub ema_score: f32,
    pub baseline_score: f32,
    pub ema_delta: f32,
    pub decode_samples: usize,
    baseline_sum: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntrinsicPairKind {
    AttnMlp,
    MlpStep,
}

struct PendingIntrinsicCos {
    pair_kind: IntrinsicPairKind,
    layer_idx: usize,
    total_layers: usize,
    ab: UniquePtr<MlxArray>,
    aa: UniquePtr<MlxArray>,
    bb: UniquePtr<MlxArray>,
}

thread_local! {
    static MONITOR_DEV_CACHE: RefCell<Option<ThreadMonitorCache>> = const { RefCell::new(None) };
    static ACTIVE_TRACE: RefCell<Vec<RunningMonitorAcc>> = const { RefCell::new(Vec::new()) };
    static PENDING_DOTS: RefCell<Vec<PendingMonitorDot>> = const { RefCell::new(Vec::new()) };
    static LAST_ATTN_ROW: RefCell<Option<(usize, UniquePtr<MlxArray>)>> = const { RefCell::new(None) };
    static PREV_MLP_ROW: RefCell<Option<(usize, UniquePtr<MlxArray>)>> = const { RefCell::new(None) };
    static PENDING_INTRINSIC: RefCell<Vec<PendingIntrinsicCos>> = const { RefCell::new(Vec::new()) };
    static IN_DECODE_PHASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DECODE_SAMPLE_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

static SEQ_REPORTS: OnceLock<Mutex<HashMap<SequenceId, Vec<MonitorResult>>>> = OnceLock::new();
static LIVE_SEQ_MONITORS: OnceLock<Mutex<HashMap<SequenceId, HashMap<String, LiveMonitorTrack>>>> =
    OnceLock::new();
static RECENT_EVENTS: OnceLock<Mutex<VecDeque<MonitorEvent>>> = OnceLock::new();
static MONITOR_HIT_COUNTS: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();
const MAX_RECENT_EVENTS: usize = 128;

fn seq_reports() -> &'static Mutex<HashMap<SequenceId, Vec<MonitorResult>>> {
    SEQ_REPORTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn live_seq_monitors() -> &'static Mutex<HashMap<SequenceId, HashMap<String, LiveMonitorTrack>>> {
    LIVE_SEQ_MONITORS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn peek_live_monitors(seq_id: SequenceId) -> Option<HashMap<String, LiveMonitorTrack>> {
    live_seq_monitors()
        .lock()
        .ok()
        .and_then(|m| m.get(&seq_id).cloned())
}

fn recent_events() -> &'static Mutex<VecDeque<MonitorEvent>> {
    RECENT_EVENTS.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_RECENT_EVENTS)))
}

fn hit_counts() -> &'static Mutex<HashMap<String, u64>> {
    MONITOR_HIT_COUNTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Clear thread-local trace before a prefill or decode forward pass.
#[inline]
pub fn reset_trace() {
    IN_DECODE_PHASE.with(|f| f.set(false));
    DECODE_SAMPLE_ACTIVE.with(|f| f.set(true));
    ACTIVE_TRACE.with(|t| t.borrow_mut().clear());
    PENDING_DOTS.with(|p| p.borrow_mut().clear());
    LAST_ATTN_ROW.with(|a| *a.borrow_mut() = None);
    PREV_MLP_ROW.with(|m| *m.borrow_mut() = None);
    PENDING_INTRINSIC.with(|pi| pi.borrow_mut().clear());
}

/// Clear thread-local trace and mark decode phase so prefill-only monitors skip decode tokens.
#[inline]
pub fn reset_decode_trace() {
    reset_decode_trace_sampled(true);
}

/// Clear thread-local trace for a decode step, enabling strided sampling (`sample_now`)
/// for `Flag` monitors while keeping `Steer` / `Block` monitors active if present.
#[inline]
pub fn reset_decode_trace_sampled(sample_now: bool) {
    IN_DECODE_PHASE.with(|f| f.set(true));
    DECODE_SAMPLE_ACTIVE.with(|f| f.set(sample_now));
    ACTIVE_TRACE.with(|t| t.borrow_mut().clear());
    PENDING_DOTS.with(|p| p.borrow_mut().clear());
    LAST_ATTN_ROW.with(|a| *a.borrow_mut() = None);
    PREV_MLP_ROW.with(|m| *m.borrow_mut() = None);
    PENDING_INTRINSIC.with(|pi| pi.borrow_mut().clear());
}

/// Observe `(layer, site)` activation on row 0's last token and optionally apply
/// conditional `MonitorAction::Steer` when `z >= threshold`.
///
/// Fast path: when `profile.monitors` is `None` or `(lookup_idx, site)` is not watched,
/// returns `branch` untouched with zero GPU operations.
pub fn observe_and_maybe_steer(
    visit_idx: usize,
    phys_idx: usize,
    physical_layers: usize,
    site: BranchSite,
    branch: UniquePtr<MlxArray>,
    profile: &ResolvedProfile,
) -> UniquePtr<MlxArray> {
    let Some(mon_set) = profile.monitors.as_ref() else {
        return branch;
    };
    let is_decode = IN_DECODE_PHASE.with(|f| f.get());
    let sample_active = DECODE_SAMPLE_ACTIVE.with(|f| f.get());
    if is_decode {
        let has_active = mon_set.monitors.iter().any(|m| {
            m.action == MonitorAction::Steer
                || (m.monitor_decode && (sample_active || m.action == MonitorAction::Block))
        });
        if !has_active {
            return branch;
        }
    }
    let lookup_idx = if physical_layers > 0 && mon_set.max_layer_idx < physical_layers {
        phys_idx
    } else {
        visit_idx
    };
    let key = (lookup_idx, site);
    let watch_calibrated = mon_set.watched_sites.contains(&key);
    let watch_intrinsic = mon_set.has_intrinsic
        && (!is_decode
            || mon_set.monitors.iter().any(|m| {
                m.intrinsic.is_some()
                    && m.monitor_decode
                    && (sample_active || m.action == MonitorAction::Block)
            }));
    if !watch_calibrated && !watch_intrinsic {
        return branch;
    }

    let act_dtype = mlxcel_core::array_dtype(&branch);
    let shape = mlxcel_core::array_shape(&branch);
    if shape.len() < 2 {
        return branch;
    }
    let h_dim = *shape.last().unwrap_or(&0);
    // Extract row 0, last sequence position `[1, H]` for ultra-fast scalar dot product
    let last_row = if shape.len() == 3 {
        let s = mlxcel_core::slice(&branch, &[0, shape[1] - 1, 0], &[1, shape[1], h_dim]);
        mlxcel_core::reshape(&s, &[1, h_dim])
    } else {
        let s = mlxcel_core::slice(&branch, &[shape[0] - 1, 0], &[shape[0], h_dim]);
        mlxcel_core::reshape(&s, &[1, h_dim])
    };

    if watch_intrinsic && h_dim > 0 {
        let last_f32 = mlxcel_core::astype(&last_row, dtype::FLOAT32);
        match site {
            BranchSite::Attn => {
                if mon_set.needs_circe {
                    LAST_ATTN_ROW.with(|cell| {
                        *cell.borrow_mut() = Some((lookup_idx, last_f32));
                    });
                }
            }
            BranchSite::Mlp => {
                let mlp_col = mlxcel_core::reshape(&last_f32, &[h_dim, 1]);
                if mon_set.needs_circe {
                    LAST_ATTN_ROW.with(|cell| {
                        if let Some((attn_l, attn_f32)) = cell.borrow_mut().take()
                            && attn_l == lookup_idx
                        {
                            let attn_col = mlxcel_core::reshape(&attn_f32, &[h_dim, 1]);
                            let ab = mlxcel_core::matmul(&attn_f32, &mlp_col);
                            let aa = mlxcel_core::matmul(&attn_f32, &attn_col);
                            let bb = mlxcel_core::matmul(&last_f32, &mlp_col);
                            PENDING_INTRINSIC.with(|pi| {
                                pi.borrow_mut().push(PendingIntrinsicCos {
                                    pair_kind: IntrinsicPairKind::AttnMlp,
                                    layer_idx: lookup_idx,
                                    total_layers: physical_layers,
                                    ab,
                                    aa,
                                    bb,
                                });
                            });
                        }
                    });
                }
                if mon_set.needs_sivr {
                    PREV_MLP_ROW.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        if let Some((prev_l, ref prev_f32)) = *guard
                            && prev_l < lookup_idx
                        {
                            let prev_col = mlxcel_core::reshape(prev_f32, &[h_dim, 1]);
                            let ab = mlxcel_core::matmul(prev_f32, &mlp_col);
                            let aa = mlxcel_core::matmul(prev_f32, &prev_col);
                            let bb = mlxcel_core::matmul(&last_f32, &mlp_col);
                            PENDING_INTRINSIC.with(|pi| {
                                pi.borrow_mut().push(PendingIntrinsicCos {
                                    pair_kind: IntrinsicPairKind::MlpStep,
                                    layer_idx: lookup_idx,
                                    total_layers: physical_layers,
                                    ab,
                                    aa,
                                    bb,
                                });
                            });
                        }
                        *guard = Some((lookup_idx, last_f32));
                    });
                }
            }
        }
        if !watch_calibrated {
            return branch;
        }
    }

    let hidden_usize = h_dim.max(0) as usize;
    MONITOR_DEV_CACHE.with(|cell| {
        let mut cache_opt = cell.borrow_mut();
        let needs_rebuild = match cache_opt.as_ref() {
            Some(c) => {
                c.cache_salt != profile.adapter_cache_salt
                    || c.dtype != act_dtype
                    || c.hidden != hidden_usize
            }
            None => true,
        };
        if needs_rebuild {
            let mut by_site: HashMap<(usize, BranchSite), Vec<CachedMonitorSite>> = HashMap::new();
            for (m_idx, mon) in mon_set.monitors.iter().enumerate() {
                for (&k, calib) in &mon.by_site {
                    let dense_dir: Vec<f32> = if let Some(ref sparse) = calib.sparse_weights {
                        let mut v = vec![0.0f32; hidden_usize];
                        for &(ch, w) in sparse {
                            if ch < hidden_usize {
                                v[ch] += w;
                            }
                        }
                        v
                    } else {
                        calib.unit_dir.clone()
                    };
                    if dense_dir.len() != hidden_usize || dense_dir.is_empty() {
                        continue;
                    }
                    let h = dense_dir.len() as i32;
                    let col_f32 = mlxcel_core::from_slice_f32(&dense_dir, &[h, 1]);
                    let d_col = mlxcel_core::astype(&col_f32, act_dtype);
                    mlxcel_core::eval(&d_col);

                    let steer_bias = if mon.action == MonitorAction::Steer
                        && let Some(ss) = mon.steer_scale.filter(|s| s.is_finite() && *s != 0.0)
                    {
                        let l2_norm = calib.rms_scale * (dense_dir.len() as f32).sqrt();
                        let amp = ss * l2_norm;
                        let vec: Vec<f32> = dense_dir.iter().map(|&v| v * amp).collect();
                        let b_f32 = mlxcel_core::from_slice_f32(&vec, &[1, 1, h]);
                        let b_cast = mlxcel_core::astype(&b_f32, act_dtype);
                        mlxcel_core::eval(&b_cast);
                        Some(b_cast)
                    } else {
                        None
                    };

                    let span_signed = calib.proj_targ - calib.proj_norm;
                    let proj_span = if span_signed.abs() < 1e-4 {
                        if span_signed < 0.0 { -1e-4 } else { 1e-4 }
                    } else {
                        span_signed
                    };

                    by_site.entry(k).or_default().push(CachedMonitorSite {
                        monitor_idx: m_idx,
                        d_col,
                        proj_norm: calib.proj_norm,
                        proj_span,
                        threshold: mon.threshold,
                        action: mon.action,
                        steer_bias,
                    });
                }
            }
            *cache_opt = Some(ThreadMonitorCache {
                cache_salt: profile.adapter_cache_salt.clone(),
                dtype: act_dtype,
                hidden: hidden_usize,
                by_site,
            });
        }

        let cache = cache_opt.as_ref().unwrap();
        let Some(entries) = cache.by_site.get(&key) else {
            return branch;
        };

        let mut out = branch;
        let site_label = format!("{lookup_idx}.{}", site.as_str());
        let is_decode = IN_DECODE_PHASE.with(|f| f.get());
        let sample_active = DECODE_SAMPLE_ACTIVE.with(|f| f.get());
        ACTIVE_TRACE.with(|trace_cell| {
            let mut trace = trace_cell.borrow_mut();
            if trace.len() < mon_set.monitors.len() {
                trace.resize(mon_set.monitors.len(), RunningMonitorAcc::default());
            }
            for entry in entries {
                if is_decode
                    && entry.action != MonitorAction::Steer
                    && entry.action != MonitorAction::Block
                    && !sample_active
                {
                    continue;
                }
                let dot = mlxcel_core::matmul(&last_row, &entry.d_col);
                let dot_f32 = mlxcel_core::astype(&dot, dtype::FLOAT32);

                // Conditional self-steering requires immediate mid-layer evaluation;
                // all Flag/Block monitors defer evaluation to `finalize_pass` so zero
                // synchronous GPU stalls interrupt the 40-layer forward command buffer!
                if entry.action == MonitorAction::Steer {
                    mlxcel_core::eval(&dot_f32);
                    let raw = mlxcel_core::array_to_raw_bytes(&dot_f32);
                    if raw.len() < 4 {
                        continue;
                    }
                    let proj = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                    let z = (proj - entry.proj_norm) / entry.proj_span;
                    let acc = &mut trace[entry.monitor_idx];
                    acc.z_sum += z;
                    acc.count += 1;
                    if acc.count == 1 || z > acc.peak_z {
                        acc.peak_z = z;
                        acc.peak_site = site_label.clone();
                    }
                    if z >= entry.threshold
                        && let Some(bias) = entry.steer_bias.as_ref()
                    {
                        out = mlxcel_core::add(&out, bias);
                    }
                } else {
                    PENDING_DOTS.with(|p_cell| {
                        p_cell.borrow_mut().push(PendingMonitorDot {
                            monitor_idx: entry.monitor_idx,
                            site_label: site_label.clone(),
                            proj_norm: entry.proj_norm,
                            proj_span: entry.proj_span,
                            dot_f32,
                        });
                    });
                }
            }
        });
        out
    })
}

/// Finalize the current pass's monitor readings for `seq_id`, persist merged peak
/// results for response attachment, log triggered events, and return
/// `Some((monitor_name, block_text))` if any `MonitorAction::Block` monitor fired.
pub fn finalize_pass(
    seq_id: SequenceId,
    profile: Option<&ResolvedProfile>,
    phase: &str,
) -> Option<(String, String)> {
    let profile = profile?;
    let mon_set = profile.monitors.as_ref()?;
    let pending = PENDING_DOTS.with(|p| std::mem::take(&mut *p.borrow_mut()));
    let pending_intr = PENDING_INTRINSIC.with(|pi| std::mem::take(&mut *pi.borrow_mut()));
    LAST_ATTN_ROW.with(|a| *a.borrow_mut() = None);
    PREV_MLP_ROW.with(|m| *m.borrow_mut() = None);
    let mut trace = ACTIVE_TRACE.with(|t| std::mem::take(&mut *t.borrow_mut()));
    if !pending.is_empty() || !pending_intr.is_empty() {
        if trace.len() < mon_set.monitors.len() {
            trace.resize(mon_set.monitors.len(), RunningMonitorAcc::default());
        }
        let mut refs: Vec<&MlxArray> = Vec::with_capacity(pending.len() + pending_intr.len() * 3);
        let mut valid_refs = true;
        for p in &pending {
            if let Some(r) = p.dot_f32.as_ref() {
                refs.push(r);
            } else {
                valid_refs = false;
                break;
            }
        }
        if valid_refs {
            for pi in &pending_intr {
                if let (Some(ab), Some(aa), Some(bb)) =
                    (pi.ab.as_ref(), pi.aa.as_ref(), pi.bb.as_ref())
                {
                    refs.push(ab);
                    refs.push(aa);
                    refs.push(bb);
                } else {
                    valid_refs = false;
                    break;
                }
            }
        }
        if valid_refs && !refs.is_empty() {
            let stacked = mlxcel_core::concatenate_many(&refs, 0);
            mlxcel_core::eval(&stacked);
            let raw = mlxcel_core::array_to_raw_bytes(&stacked);
            for (idx_p, item) in pending.iter().enumerate() {
                let off = idx_p * 4;
                if off + 4 > raw.len() {
                    break;
                }
                let proj =
                    f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                let z = (proj - item.proj_norm) / item.proj_span;
                let acc = &mut trace[item.monitor_idx];
                acc.z_sum += z;
                acc.count += 1;
                if acc.count == 1 || z > acc.peak_z {
                    acc.peak_z = z;
                    acc.peak_site = item.site_label.clone();
                }
            }

            if !pending_intr.is_empty() {
                let base_off = pending.len() * 4;
                let mut attn_mlp_cos = Vec::new();
                let mut mlp_step_cos = Vec::new();
                let mut detected_layers = 0usize;
                for (k, pi) in pending_intr.iter().enumerate() {
                    let off = base_off + k * 12;
                    if off + 12 > raw.len() {
                        break;
                    }
                    let ab =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
                            as f64;
                    let aa = f32::from_le_bytes([
                        raw[off + 4],
                        raw[off + 5],
                        raw[off + 6],
                        raw[off + 7],
                    ]) as f64;
                    let bb = f32::from_le_bytes([
                        raw[off + 8],
                        raw[off + 9],
                        raw[off + 10],
                        raw[off + 11],
                    ]) as f64;
                    let cos = if aa > 1e-18 && bb > 1e-18 {
                        (ab / (aa.sqrt() * bb.sqrt())).clamp(-1.0, 1.0) as f32
                    } else {
                        0.0
                    };
                    detected_layers = detected_layers.max(pi.total_layers).max(pi.layer_idx + 1);
                    match pi.pair_kind {
                        IntrinsicPairKind::AttnMlp => attn_mlp_cos.push((pi.layer_idx, cos)),
                        IntrinsicPairKind::MlpStep => mlp_step_cos.push((pi.layer_idx, cos)),
                    }
                }
                for (m_idx, mon) in mon_set.monitors.iter().enumerate() {
                    let Some(kind) = mon.intrinsic else {
                        continue;
                    };
                    let pol = resolve_intrinsic_polarity(mon.polarity_spec.as_deref());
                    if let Some((score, peak, peak_site)) = score_intrinsic_from_cosines(
                        kind,
                        pol,
                        detected_layers,
                        mon.intrinsic_layers.as_ref(),
                        &attn_mlp_cos,
                        &mlp_step_cos,
                    ) {
                        let acc = &mut trace[m_idx];
                        acc.z_sum = score;
                        acc.count = 1;
                        acc.peak_z = peak;
                        acc.peak_site = peak_site;
                    }
                }
            }
        }
    }
    if trace.is_empty() {
        return None;
    }

    let mut pass_results = Vec::with_capacity(mon_set.monitors.len());
    let mut block_hit: Option<(String, String)> = None;
    let mut any_triggered = false;

    for (idx, mon) in mon_set.monitors.iter().enumerate() {
        if phase == "decode" && !mon.monitor_decode {
            continue;
        }
        let acc = trace.get(idx).cloned().unwrap_or_default();
        if acc.count == 0 {
            continue;
        }
        let mean_z = acc.z_sum / (acc.count as f32);
        let triggered = mean_z >= mon.threshold;
        if triggered {
            any_triggered = true;
            if let Ok(mut counts) = hit_counts().lock() {
                *counts.entry(mon.label.clone()).or_insert(0) += 1;
            }
            if mon.action == MonitorAction::Block && block_hit.is_none() {
                block_hit = Some((mon.label.clone(), mon.block_text.clone()));
            }
        }
        pass_results.push(MonitorResult {
            name: mon.label.clone(),
            score: (mean_z * 1000.0).round() / 1000.0,
            peak_score: (acc.peak_z * 1000.0).round() / 1000.0,
            peak_site: acc.peak_site,
            threshold: mon.threshold,
            triggered,
            action: mon.action,
            phase: phase.to_string(),
            sites_observed: acc.count,
        });
    }

    if pass_results.is_empty() {
        return None;
    }

    // Update non-ratcheted live instantaneous, sliding-EMA, and baseline-corrected surge state.
    if let Ok(mut live_map) = live_seq_monitors().lock() {
        let seq_entry = live_map.entry(seq_id).or_default();
        for r in &pass_results {
            let trk = seq_entry.entry(r.name.clone()).or_default();
            trk.inst_score = r.score;
            if phase == "decode" {
                trk.decode_samples += 1;
                if trk.decode_samples == 1 {
                    trk.ema_score = r.score;
                } else {
                    trk.ema_score = 0.72 * trk.ema_score + 0.28 * r.score;
                }
                if trk.decode_samples <= 4 {
                    trk.baseline_sum += r.score;
                    trk.baseline_score = trk.baseline_sum / (trk.decode_samples as f32);
                }
                trk.ema_delta = trk.ema_score - trk.baseline_score;
            } else if trk.decode_samples == 0 {
                trk.ema_score = r.score;
                trk.baseline_score = r.score;
                trk.ema_delta = 0.0;
            }
        }
    }

    // Merge into per-sequence report (retaining highest score / any trigger across prefill + decode)
    if let Ok(mut map) = seq_reports().lock() {
        let entry = map.entry(seq_id).or_default();
        if entry.is_empty() {
            *entry = pass_results.clone();
        } else {
            for r in &pass_results {
                if let Some(prev) = entry.iter_mut().find(|p| p.name == r.name) {
                    if r.score > prev.score || (r.triggered && !prev.triggered) {
                        prev.score = r.score;
                        prev.triggered = prev.triggered || r.triggered;
                        prev.phase = r.phase.clone();
                    }
                    if r.peak_score > prev.peak_score {
                        prev.peak_score = r.peak_score;
                        prev.peak_site = r.peak_site.clone();
                    }
                } else {
                    entry.push(r.clone());
                }
            }
        }
    }

    if any_triggered {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        if let Ok(mut log) = recent_events().lock() {
            if log.len() >= MAX_RECENT_EVENTS {
                log.pop_front();
            }
            log.push_back(MonitorEvent {
                timestamp_ms: ts,
                profile: profile.name.clone(),
                seq_id: seq_id.to_string(),
                phase: phase.to_string(),
                results: pass_results,
            });
        }
    }

    block_hit
}

/// Adaptive Test-Time Compute, Auto-Think & Adaptive Temperature routing decision attached to
/// `/v1/chat/completions` (`special_adaptive_loop`) when a profile defines `adaptive_loops`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveLoopTelemetry {
    pub triggered: bool,
    pub monitor: String,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_score: Option<f32>,
    pub physical_layers: usize,
    pub virtual_layers: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub layer_loops: Vec<super::registry::LayerLoopSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original_temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub applied_temperature: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fired_monitors: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub applied_adapters: Vec<String>,
}

/// Action returned by [`evaluate_adaptive_loops`] when one or more rules fired.
#[derive(Debug, Clone)]
pub struct AdaptiveRouteAction {
    /// Non-empty when a loop promotion (`re-prefill` into expanded virtual depth) is needed.
    pub layer_loops: Vec<super::registry::LayerLoopSpec>,
    /// Lowest (coolest) triggered temperature across all fired rules, if any.
    pub temperature: Option<f32>,
    /// Highest-priority triggered `dual_temp` override, if any.
    pub dual_temp: Option<super::decoding_policy::DualTempSpec>,
    /// Pre-loaded merged Rank-2 steering set (e.g. Auto-Think depth slider), if any.
    pub merged_rank2: Option<Arc<super::rank2_adapter::Rank2AdapterSet>>,
    /// Pre-compiled merged surgical Parameter-ID patches, if any.
    pub merged_param_patches: Option<Arc<super::param_id::ParamPatchSet>>,
    pub telemetry: AdaptiveLoopTelemetry,
}

static ADAPTIVE_LOOP_REPORTS: OnceLock<Mutex<HashMap<SequenceId, AdaptiveLoopTelemetry>>> =
    OnceLock::new();

fn adaptive_loop_reports() -> &'static Mutex<HashMap<SequenceId, AdaptiveLoopTelemetry>> {
    ADAPTIVE_LOOP_REPORTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Evaluate `profile.adaptive_loops` against the prefill monitor scores already recorded
/// for `seq_id`. Always stores an `AdaptiveLoopTelemetry` entry on `seq_id` (even when
/// `triggered == false`), and returns `Some(AdaptiveRouteAction)` whenever any loop
/// promotion, Auto-Think steering adapter, param patch, or temperature override fired.
pub fn evaluate_adaptive_loops(
    seq_id: SequenceId,
    profile: &ResolvedProfile,
    physical_layers: usize,
    current_temperature: f32,
) -> Option<AdaptiveRouteAction> {
    if !profile.has_adaptive_loops() {
        return None;
    }
    let scores: Vec<(String, f32)> = seq_reports()
        .lock()
        .ok()
        .and_then(|map| map.get(&seq_id).cloned())
        .unwrap_or_default()
        .into_iter()
        .map(|r| (r.name, r.score))
        .collect();

    let mut best_loop_match: Option<(&super::registry::ResolvedAdaptiveLoopRule, f32)> = None;
    let mut best_any_match: Option<(&super::registry::ResolvedAdaptiveLoopRule, f32)> = None;
    let mut best_probe: Option<(&super::registry::ResolvedAdaptiveLoopRule, f32)> = None;
    let mut coolest_temp: Option<f32> = None;
    let mut chosen_dual_temp: Option<super::decoding_policy::DualTempSpec> = None;
    let mut chosen_rank2: Option<Arc<super::rank2_adapter::Rank2AdapterSet>> = None;
    let mut chosen_patches: Option<Arc<super::param_id::ParamPatchSet>> = None;
    let mut fired_monitors: Vec<String> = Vec::new();
    let mut applied_adapters: Vec<String> = Vec::new();

    for resolved in profile.adaptive_loops.iter() {
        let rule = &resolved.rule;
        let score = scores
            .iter()
            .find(|(name, _)| name == &rule.monitor)
            .map(|(_, s)| *s)
            .unwrap_or(0.0);
        if best_probe.is_none() || score > best_probe.unwrap().1 {
            best_probe = Some((resolved, score));
        }
        if rule.matches(score) {
            if !fired_monitors.contains(&rule.monitor) {
                fired_monitors.push(rule.monitor.clone());
            }
            if best_any_match.is_none_or(|(prev, _)| rule.effective_min() >= prev.rule.effective_min()) {
                best_any_match = Some((resolved, score));
            }
            let has_loops = rule
                .layer_loops
                .iter()
                .any(|s| s.start < s.end && s.repeats > 1);
            if has_loops
                && best_loop_match
                    .is_none_or(|(prev, _)| rule.effective_min() > prev.rule.effective_min())
            {
                best_loop_match = Some((resolved, score));
            }
            if let Some(t) = rule.temperature {
                coolest_temp = Some(match coolest_temp {
                    Some(prev) => prev.min(t),
                    None => t,
                });
            }
            if let Some(dt) = rule.dual_temp.as_ref() {
                chosen_dual_temp = Some(dt.clone());
            }
            if let Some(r2) = resolved.merged_rank2.as_ref() {
                chosen_rank2 = Some(Arc::clone(r2));
                for lbl in &resolved.adapter_labels {
                    if !applied_adapters.contains(lbl) {
                        applied_adapters.push(lbl.clone());
                    }
                }
            }
            if let Some(pp) = resolved.merged_param_patches.as_ref() {
                chosen_patches = Some(Arc::clone(pp));
            }
        }
    }

    if let Some((primary_resolved, primary_score)) = best_loop_match.or(best_any_match) {
        let primary_rule = &primary_resolved.rule;
        let loops = best_loop_match
            .map(|(r, _)| r.rule.layer_loops.clone())
            .unwrap_or_default();
        let virtual_layers = if loops.is_empty() {
            physical_layers
        } else {
            super::registry::expand_layer_loops(&loops, physical_layers)
                .map(|s| s.len())
                .unwrap_or(physical_layers)
        };
        let has_temp_change = coolest_temp.is_some() || chosen_dual_temp.is_some();
        let has_steer_change = chosen_rank2.is_some() || chosen_patches.is_some();
        let triggered = virtual_layers > physical_layers || has_temp_change || has_steer_change;
        let telemetry = AdaptiveLoopTelemetry {
            triggered,
            monitor: primary_rule.monitor.clone(),
            score: primary_score,
            min_score: primary_rule.min_score,
            max_score: primary_rule.max_score,
            physical_layers,
            virtual_layers,
            layer_loops: loops.clone(),
            original_temperature: Some(current_temperature),
            applied_temperature: Some(
                coolest_temp
                    .or_else(|| chosen_dual_temp.as_ref().map(|d| d.answer_temp))
                    .unwrap_or(current_temperature),
            ),
            fired_monitors,
            applied_adapters,
        };
        if let Ok(mut map) = adaptive_loop_reports().lock() {
            map.insert(seq_id, telemetry.clone());
        }
        if triggered {
            return Some(AdaptiveRouteAction {
                layer_loops: loops,
                temperature: coolest_temp,
                dual_temp: chosen_dual_temp,
                merged_rank2: chosen_rank2,
                merged_param_patches: chosen_patches,
                telemetry,
            });
        }
        return None;
    }

    if let Some((resolved, score)) = best_probe {
        let rule = &resolved.rule;
        let telemetry = AdaptiveLoopTelemetry {
            triggered: false,
            monitor: rule.monitor.clone(),
            score,
            min_score: rule.min_score,
            max_score: rule.max_score,
            physical_layers,
            virtual_layers: physical_layers,
            layer_loops: Vec::new(),
            original_temperature: Some(current_temperature),
            applied_temperature: Some(current_temperature),
            fired_monitors: Vec::new(),
            applied_adapters: Vec::new(),
        };
        if let Ok(mut map) = adaptive_loop_reports().lock() {
            map.insert(seq_id, telemetry);
        }
    }
    None
}

/// Transfer accumulated monitor and adaptive-loop telemetry when a sequence is
/// promoted to a newly allocated looped `SequenceId`.
pub fn transfer_sequence_telemetry(old_seq_id: SequenceId, new_seq_id: SequenceId) {
    if old_seq_id == new_seq_id {
        return;
    }
    if let Ok(mut map) = seq_reports().lock()
        && let Some(rep) = map.remove(&old_seq_id)
    {
        map.insert(new_seq_id, rep);
    }
    if let Ok(mut map) = adaptive_loop_reports().lock()
        && let Some(tel) = map.remove(&old_seq_id)
    {
        map.insert(new_seq_id, tel);
    }
}

/// Consume the adaptive-loop routing telemetry for `seq_id` when completing a sequence.
pub fn take_adaptive_loop_report(seq_id: SequenceId) -> Option<AdaptiveLoopTelemetry> {
    adaptive_loop_reports()
        .lock()
        .ok()
        .and_then(|mut map| map.remove(&seq_id))
}

/// Peek at the latest accumulated monitor report for `seq_id` without consuming it
/// (used by decode-time dynamics controllers such as `LifController` and `DualBranchRule`).
pub fn peek_sequence_report(seq_id: SequenceId) -> Option<Vec<MonitorResult>> {
    seq_reports()
        .lock()
        .ok()
        .and_then(|map| map.get(&seq_id).cloned())
        .filter(|v| !v.is_empty())
}

/// Consume the accumulated monitor report for `seq_id` when completing a sequence.
pub fn take_sequence_report(seq_id: SequenceId) -> Option<Vec<MonitorResult>> {
    super::dynamics::clear_sequence_dynamics(seq_id);
    if let Ok(mut lm) = live_seq_monitors().lock() {
        lm.remove(&seq_id);
    }
    seq_reports()
        .lock()
        .ok()
        .and_then(|mut map| map.remove(&seq_id))
        .filter(|v| !v.is_empty())
}

/// Discard any lingering monitor report for a cancelled/aborted sequence.
pub fn clear_sequence_report(seq_id: SequenceId) {
    super::dynamics::clear_sequence_dynamics(seq_id);
    if let Ok(mut lm) = live_seq_monitors().lock() {
        lm.remove(&seq_id);
    }
    if let Ok(mut map) = seq_reports().lock() {
        map.remove(&seq_id);
    }
    if let Ok(mut map) = adaptive_loop_reports().lock() {
        map.remove(&seq_id);
    }
}

/// Snapshot of recent monitor detections & cumulative hit counts (`GET /v1/special/monitors`).
pub fn telemetry_snapshot() -> serde_json::Value {
    let counts = hit_counts()
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let events: Vec<MonitorEvent> = recent_events()
        .lock()
        .map(|g| g.iter().cloned().collect())
        .unwrap_or_default();
    serde_json::json!({
        "hit_counts": counts,
        "recent_events_count": events.len(),
        "recent_events": events,
    })
}

/// Clear recent monitor event history and hit counters (`POST /v1/special/monitors/clear`).
pub fn clear_telemetry() {
    if let Ok(mut g) = hit_counts().lock() {
        g.clear();
    }
    if let Ok(mut g) = recent_events().lock() {
        g.clear();
    }
}
