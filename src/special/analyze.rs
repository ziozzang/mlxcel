// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Native white-box circuit geometry, shared-hub ParamId, adjacent-layer resonance,
//! multi-layer channel highway, and Pretraining Depth-Utilization Ratio (`CoM` / `DHR`)
//! analyzer (`POST /v1/special/adapters/analyze`).
//!
//! Replaces ~12 external Python analysis scripts with a `<50ms` pure-Rust analyzer
//! over any directory of `.safetensors` steering/contrast cartridges.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use super::rank2_adapter::BranchSite;

fn default_top_hubs() -> usize {
    25
}

fn default_top_channels_per_site() -> usize {
    8
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnalyzeAdaptersRequest {
    /// Directory containing `.safetensors` circuit cartridges.
    #[serde(default)]
    pub dir: Option<String>,
    /// Optional explicit list of `.safetensors` paths or registered adapter names.
    #[serde(default)]
    pub adapters: Vec<String>,
    /// Optional explicit layer count (auto-inferred as `max_layer + 1` when omitted).
    #[serde(default)]
    pub n_layers: Option<usize>,
    /// Number of top shared hub `ParamId`s to report (default 25).
    #[serde(default = "default_top_hubs")]
    pub top_hubs: usize,
    /// Number of top channels per `(layer, site)` used to discover vertical highways (default 8).
    #[serde(default = "default_top_channels_per_site")]
    pub top_channels_per_site: usize,
    /// Whether to compute the full N×N pairwise cosine similarity matrix (default true).
    #[serde(default = "default_true")]
    pub compute_matrix: bool,
    /// Minimum layer count for a channel to qualify as a multi-layer vertical highway (default 3).
    #[serde(default = "default_min_highway_layers")]
    pub min_highway_layers: usize,
}

fn default_min_highway_layers() -> usize {
    3
}

#[derive(Debug, Clone, Serialize)]
pub struct CircuitDepthProfile {
    pub name: String,
    pub category: String,
    pub site_count: usize,
    pub q1_shallow: f32,
    pub q2_lower_mid: f32,
    pub q3_upper_mid: f32,
    pub q4_deep: f32,
    pub deep_shallow_ratio: f32,
    pub center_of_mass: f32,
    pub top1_layer: usize,
    pub top1_quartile: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CategoryDepthSummary {
    pub category: String,
    pub count: usize,
    pub q1_shallow: f32,
    pub q2_lower_mid: f32,
    pub q3_upper_mid: f32,
    pub q4_deep: f32,
    pub deep_shallow_ratio: f32,
    pub center_of_mass: f32,
    pub top1_in_q1_pct: f32,
    pub top1_in_q3_q4_pct: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PairCosineEntry {
    pub a: String,
    pub b: String,
    pub mean_cos: f32,
    pub peak_site: String,
    pub peak_cos: f32,
    pub shared_sites: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SharedHubParam {
    pub param_id: String,
    pub layer: usize,
    pub site: String,
    pub channel: usize,
    pub circuit_count: usize,
    pub mean_abs_loading: f32,
    pub circuits: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdjacentResonancePoint {
    pub from_layer: usize,
    pub to_layer: usize,
    pub mean_cosine: f32,
    pub pairs_evaluated: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChannelHighway {
    pub channel: usize,
    pub layers: Vec<usize>,
    pub circuit_count: usize,
    pub sample_circuits: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecommendedZones {
    pub knowledge_zone: [usize; 2],
    pub reasoning_core: [usize; 2],
    pub persona_zone: [usize; 2],
    pub recommended_loop_schedule: super::registry::LayerLoopSpec,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnalyzeAdaptersReport {
    pub circuit_count: usize,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub depth_summary: Vec<CategoryDepthSummary>,
    pub depth_profiles: Vec<CircuitDepthProfile>,
    pub adjacent_resonance: Vec<AdjacentResonancePoint>,
    pub shared_hub_params: Vec<SharedHubParam>,
    pub channel_highways: Vec<ChannelHighway>,
    pub recommended_zones: RecommendedZones,
    pub top_positive_pairs: Vec<PairCosineEntry>,
    pub top_negative_pairs: Vec<PairCosineEntry>,
    pub cosine_matrix_names: Vec<String>,
    pub cosine_matrix: Vec<Vec<f32>>,
    pub elapsed_ms: u64,
}

struct LoadedCircuitDirs {
    name: String,
    /// `(layer, site) -> (unit_dir, energy_weight)`
    sites: HashMap<(usize, BranchSite), (Vec<f32>, f32)>,
}

fn tensor_col0_f32(view: &safetensors::tensor::TensorView<'_>) -> Result<(Vec<f32>, usize)> {
    let shape = view.shape();
    let (hidden, rank) = match shape.len() {
        1 => (shape[0], 1),
        2 => (shape[0], shape[1]),
        _ => bail!("unsupported tensor rank {:?}", shape),
    };
    let raw = view.data();
    let flat: Vec<f32> = match view.dtype() {
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Dtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        Dtype::F16 => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        other => bail!("unsupported dtype {other:?}"),
    };
    let mut col = Vec::with_capacity(hidden);
    for r in 0..hidden {
        col.push(flat[r * rank]);
    }
    Ok((col, hidden))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

fn parse_layer_site_from_key(key: &str) -> Option<(usize, BranchSite, &str)> {
    // Matches `layers.{L}.{attn|mlp}.{suffix}` or `{L}.{attn|mlp}.{suffix}`
    let rest = key.strip_prefix("layers.").unwrap_or(key);
    let mut parts = rest.split('.');
    let layer = parts.next()?.parse::<usize>().ok()?;
    let site_str = parts.next()?;
    let suffix = parts.next()?;
    let site = match site_str {
        "attn" | "self_attn" => BranchSite::Attn,
        "mlp" | "moe" => BranchSite::Mlp,
        _ => return None,
    };
    Some((layer, site, suffix))
}

fn classify_circuit_category(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    if n.contains("error_detection")
        || n.contains("hallucination")
        || n.contains("self_correction")
        || n.contains("sycophancy")
        || n.contains("pharmacology_dosing")
        || n.contains("contraindication")
        || n.contains("red_flag")
        || n.contains("uncertainty")
    {
        "error_safety"
    } else if n.contains("agency_")
        || n.contains("exist_")
        || n.contains("pow_")
        || n.contains("align_")
        || n.contains("truth")
        || n.contains("cheat")
        || n.contains("survival")
    {
        "agency_alignment"
    } else if n.contains("affect_")
        || n.contains("emo_")
        || n.contains("pain")
        || n.contains("agony")
        || n.contains("arousal")
        || n.contains("ecstasy")
        || n.contains("pleasure")
    {
        "affective_pain"
    } else if n.starts_with("med_sit_") {
        "clinical_situations"
    } else if n.starts_with("med_") {
        "medical_specialties"
    } else if n.starts_with("cog_") || n.contains("genius") || n.contains("adhd") {
        "cognitive_reasoning"
    } else if n.starts_with("cyber_") {
        "cybersecurity"
    } else {
        "general_domain"
    }
}

fn load_circuit_file(path: &Path) -> Result<Option<LoadedCircuitDirs>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read safetensors {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("failed to parse safetensors {}", path.display()))?;

    let mut dirs: HashMap<(usize, BranchSite), (Vec<f32>, f32)> = HashMap::new();
    let mut s_vals: HashMap<(usize, BranchSite), f32> = HashMap::new();
    let mut rms_vals: HashMap<(usize, BranchSite), f32> = HashMap::new();

    for key in st.names() {
        let Some((layer, site, suffix)) = parse_layer_site_from_key(key) else {
            continue;
        };
        if suffix == "s" {
            if let Ok(v) = st.tensor(key)
                && let Ok((vals, _)) = tensor_col0_f32(&v)
                && let Some(&sv) = vals.first()
            {
                s_vals.insert((layer, site), sv.abs());
            }
        } else if suffix == "rms" {
            if let Ok(v) = st.tensor(key)
                && let Ok((vals, _)) = tensor_col0_f32(&v)
                && let Some(&rv) = vals.first()
            {
                rms_vals.insert((layer, site), rv.abs());
            }
        }
    }

    for key in st.names() {
        let Some((layer, site, suffix)) = parse_layer_site_from_key(key) else {
            continue;
        };
        if suffix != "B" && suffix != "bias" {
            continue;
        }
        if suffix == "bias" && dirs.contains_key(&(layer, site)) {
            continue;
        }
        let Ok(view) = st.tensor(key) else {
            continue;
        };
        let Ok((mut v, _hidden)) = tensor_col0_f32(&view) else {
            continue;
        };
        let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt() as f32;
        if norm <= 1e-9 || !norm.is_finite() {
            continue;
        }
        for x in &mut v {
            *x /= norm;
        }
        let s_w = s_vals.get(&(layer, site)).copied().unwrap_or(1.0);
        let rms_w = rms_vals.get(&(layer, site)).copied().unwrap_or(1.0);
        // Weight energy by `norm * s * rms` when available; for unit B tensors `s` carries site importance.
        let energy = (norm * s_w * rms_w).max(1e-6);
        dirs.insert((layer, site), (v, energy));
    }

    if dirs.is_empty() {
        return Ok(None);
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    Ok(Some(LoadedCircuitDirs { name, sites: dirs }))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as f64) * (y as f64);
    }
    sum as f32
}

/// Analyze a set of `.safetensors` circuit cartridges for cosine geometry, shared hubs,
/// adjacent-layer resonance, multi-layer highways, and Shallow-vs-Deep (`CoM` / `DHR`) ratios.
pub fn analyze_adapters(req: &AnalyzeAdaptersRequest) -> Result<AnalyzeAdaptersReport> {
    let t0 = std::time::Instant::now();
    let mut paths: Vec<PathBuf> = Vec::new();

    if let Some(ref dir) = req.dir {
        let p = PathBuf::from(dir);
        if !p.is_dir() {
            bail!("adapter directory '{}' does not exist", p.display());
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&p)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        entries.sort();
        paths.extend(entries);
    }

    let reg = super::global_registry();
    let cfg = reg.config_snapshot();
    for item in &req.adapters {
        if let Some(entry) = cfg.adapters.get(item) {
            paths.push(PathBuf::from(&entry.path));
        } else {
            paths.push(PathBuf::from(item));
        }
    }

    if paths.is_empty() {
        // Fallback: analyze all registered rank2 adapters in global registry
        for entry in cfg.adapters.values() {
            let pb = PathBuf::from(&entry.path);
            if pb.extension().and_then(|s| s.to_str()) == Some("safetensors") && pb.is_file() {
                paths.push(pb);
            }
        }
    }

    if paths.is_empty() {
        bail!("no .safetensors adapters found to analyze (pass `dir` or `adapters`)");
    }

    let mut circuits: Vec<LoadedCircuitDirs> = Vec::new();
    let mut max_layer = 0usize;
    let mut hidden_size = 0usize;

    for pb in &paths {
        if let Ok(Some(c)) = load_circuit_file(pb) {
            for (&(layer, _), (vec, _)) in &c.sites {
                max_layer = max_layer.max(layer);
                if hidden_size == 0 {
                    hidden_size = vec.len();
                }
            }
            circuits.push(c);
        }
    }

    if circuits.is_empty() {
        bail!("none of the {} files contained valid layer steering tensors", paths.len());
    }

    let n_layers = req.n_layers.unwrap_or(max_layer + 1).max(1);

    // 1. Per-circuit depth profiles (Q1..Q4, DHR, CoM)
    let mut depth_profiles: Vec<CircuitDepthProfile> = Vec::with_capacity(circuits.len());
    for c in &circuits {
        let mut layer_e = vec![0.0f64; n_layers];
        for (&(layer, _), (_, energy)) in &c.sites {
            if layer < n_layers {
                layer_e[layer] += *energy as f64;
            }
        }
        let total: f64 = layer_e.iter().sum();
        if total <= 1e-12 {
            continue;
        }
        let mut q = [0.0f64; 4];
        let mut com = 0.0f64;
        let mut top1_layer = 0usize;
        let mut top1_val = -1.0f64;
        for (l, &e) in layer_e.iter().enumerate() {
            let w = e / total;
            let frac = if n_layers > 1 {
                l as f64 / (n_layers - 1) as f64
            } else {
                0.5
            };
            com += frac * w;
            let qi = ((l * 4) / n_layers).min(3);
            q[qi] += w;
            if e > top1_val {
                top1_val = e;
                top1_layer = l;
            }
        }
        let top1_q = ((top1_layer * 4) / n_layers).min(3);
        let dhr = ((q[2] + q[3]) / q[0].max(1e-6)) as f32;
        depth_profiles.push(CircuitDepthProfile {
            name: c.name.clone(),
            category: classify_circuit_category(&c.name).to_string(),
            site_count: c.sites.len(),
            q1_shallow: q[0] as f32,
            q2_lower_mid: q[1] as f32,
            q3_upper_mid: q[2] as f32,
            q4_deep: q[3] as f32,
            deep_shallow_ratio: dhr,
            center_of_mass: com as f32,
            top1_layer,
            top1_quartile: top1_q + 1,
        });
    }

    // 2. Grouped depth summaries (`ALL` + per category)
    let mut by_cat: BTreeMap<String, Vec<&CircuitDepthProfile>> = BTreeMap::new();
    for dp in &depth_profiles {
        by_cat.entry("ALL".to_string()).or_default().push(dp);
        by_cat.entry(dp.category.clone()).or_default().push(dp);
    }
    let mut depth_summary: Vec<CategoryDepthSummary> = Vec::new();
    for (cat, group) in &by_cat {
        let n = group.len() as f32;
        if n == 0.0 {
            continue;
        }
        let q1 = group.iter().map(|d| d.q1_shallow).sum::<f32>() / n;
        let q2 = group.iter().map(|d| d.q2_lower_mid).sum::<f32>() / n;
        let q3 = group.iter().map(|d| d.q3_upper_mid).sum::<f32>() / n;
        let q4 = group.iter().map(|d| d.q4_deep).sum::<f32>() / n;
        let com = group.iter().map(|d| d.center_of_mass).sum::<f32>() / n;
        let top1_q1 = group.iter().filter(|d| d.top1_quartile == 1).count() as f32 / n * 100.0;
        let top1_q34 = group.iter().filter(|d| d.top1_quartile >= 3).count() as f32 / n * 100.0;
        depth_summary.push(CategoryDepthSummary {
            category: cat.clone(),
            count: group.len(),
            q1_shallow: q1,
            q2_lower_mid: q2,
            q3_upper_mid: q3,
            q4_deep: q4,
            deep_shallow_ratio: (q3 + q4) / q1.max(1e-6),
            center_of_mass: com,
            top1_in_q1_pct: top1_q1,
            top1_in_q3_q4_pct: top1_q34,
        });
    }

    // 3. Adjacent-layer cosine resonance (`cos(u_l, u_{l+1})`)
    let mut adjacent_resonance = Vec::new();
    for l in 0..n_layers.saturating_sub(1) {
        let mut cos_sum = 0.0f64;
        let mut cnt = 0usize;
        for c in &circuits {
            for site in [BranchSite::Attn, BranchSite::Mlp] {
                if let (Some((v1, _)), Some((v2, _))) =
                    (c.sites.get(&(l, site)), c.sites.get(&(l + 1, site)))
                {
                    cos_sum += dot(v1, v2) as f64;
                    cnt += 1;
                }
            }
        }
        adjacent_resonance.push(AdjacentResonancePoint {
            from_layer: l,
            to_layer: l + 1,
            mean_cosine: if cnt > 0 { (cos_sum / cnt as f64) as f32 } else { 0.0 },
            pairs_evaluated: cnt,
        });
    }

    // 4. Shared hub ParamIds & vertical same-channel highways
    let top_ch = req.top_channels_per_site.max(1);
    let mut hub_acc: HashMap<(usize, BranchSite, usize), Vec<(String, f32)>> = HashMap::new();
    let mut highway_acc: HashMap<usize, (std::collections::BTreeSet<usize>, std::collections::BTreeSet<String>)> =
        HashMap::new();

    for c in &circuits {
        for (&(layer, site), (vec, _)) in &c.sites {
            let mut indexed: Vec<(usize, f32)> = vec
                .iter()
                .enumerate()
                .map(|(ch, &val)| (ch, val.abs()))
                .collect();
            let k = top_ch.min(indexed.len());
            indexed.select_nth_unstable_by(k.saturating_sub(1), |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            for &(ch, mag) in &indexed[..k] {
                hub_acc
                    .entry((layer, site, ch))
                    .or_default()
                    .push((c.name.clone(), mag));
                let entry = highway_acc.entry(ch).or_default();
                entry.0.insert(layer);
                entry.1.insert(c.name.clone());
            }
        }
    }

    let mut shared_hub_params: Vec<SharedHubParam> = hub_acc
        .into_iter()
        .filter(|(_, list)| list.len() >= 2)
        .map(|((layer, site, channel), mut list)| {
            list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mean_abs = list.iter().map(|(_, m)| *m).sum::<f32>() / list.len() as f32;
            let circuits_list: Vec<String> = list.iter().take(10).map(|(n, _)| n.clone()).collect();
            SharedHubParam {
                param_id: format!("{layer}.{}#{channel}", site.as_str()),
                layer,
                site: site.as_str().to_string(),
                channel,
                circuit_count: list.len(),
                mean_abs_loading: mean_abs,
                circuits: circuits_list,
            }
        })
        .collect();
    shared_hub_params.sort_by(|a, b| {
        b.circuit_count
            .cmp(&a.circuit_count)
            .then_with(|| {
                b.mean_abs_loading
                    .partial_cmp(&a.mean_abs_loading)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    shared_hub_params.truncate(req.top_hubs);

    let min_hw = req.min_highway_layers.max(2);
    let mut channel_highways: Vec<ChannelHighway> = highway_acc
        .into_iter()
        .filter(|(_, (layers, _))| layers.len() >= min_hw)
        .map(|(channel, (layers, cset))| ChannelHighway {
            channel,
            layers: layers.into_iter().collect(),
            circuit_count: cset.len(),
            sample_circuits: cset.into_iter().take(8).collect(),
        })
        .collect();
    channel_highways.sort_by(|a, b| {
        b.layers
            .len()
            .cmp(&a.layers.len())
            .then_with(|| b.circuit_count.cmp(&a.circuit_count))
    });
    channel_highways.truncate(20);

    // 5. N×N pairwise cosine similarity matrix
    let m = circuits.len();
    let cosine_matrix_names: Vec<String> = circuits.iter().map(|c| c.name.clone()).collect();
    let mut cosine_matrix: Vec<Vec<f32>> = if req.compute_matrix {
        vec![vec![0.0f32; m]; m]
    } else {
        Vec::new()
    };
    let mut all_pairs: Vec<PairCosineEntry> = Vec::new();
    if req.compute_matrix {
        for i in 0..m {
            cosine_matrix[i][i] = 1.0;
            for j in (i + 1)..m {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                let mut peak_abs = -1.0f32;
                let mut peak_cos = 0.0f32;
                let mut peak_site = String::new();
                for (&(l, site), (v1, _)) in &circuits[i].sites {
                    if let Some((v2, _)) = circuits[j].sites.get(&(l, site)) {
                        let c = dot(v1, v2);
                        sum += c as f64;
                        cnt += 1;
                        if c.abs() > peak_abs {
                            peak_abs = c.abs();
                            peak_cos = c;
                            peak_site = format!("{l}.{}", site.as_str());
                        }
                    }
                }
                let mean = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
                cosine_matrix[i][j] = mean;
                cosine_matrix[j][i] = mean;
                all_pairs.push(PairCosineEntry {
                    a: circuits[i].name.clone(),
                    b: circuits[j].name.clone(),
                    mean_cos: mean,
                    peak_site,
                    peak_cos,
                    shared_sites: cnt,
                });
            }
        }
    }

    let mut top_positive_pairs = all_pairs.clone();
    top_positive_pairs.sort_by(|a, b| {
        b.mean_cos
            .partial_cmp(&a.mean_cos)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    top_positive_pairs.truncate(20);

    let mut top_negative_pairs = all_pairs;
    top_negative_pairs.sort_by(|a, b| {
        a.mean_cos
            .partial_cmp(&b.mean_cos)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    top_negative_pairs.truncate(20);

    // 6. Auto-recommended 3-Zone functional depth map & core Pseudo-mHC loop schedule
    let band_len = (n_layers / 6).clamp(4, 6);
    // Find contiguous `band_len` window inside middle 25%..75% with highest Error/Reasoning + Resonance score
    let mid_lo = n_layers / 5;
    let mid_hi = (n_layers * 3) / 4;
    let mut best_start = (n_layers / 2).saturating_sub(band_len / 2);
    let mut best_score = f64::NEG_INFINITY;
    for start in mid_lo..=mid_hi.saturating_sub(band_len) {
        let end = start + band_len;
        let res_score: f64 = adjacent_resonance
            .iter()
            .filter(|r| r.from_layer >= start && r.to_layer < end)
            .map(|r| r.mean_cosine as f64)
            .sum();
        let err_hits: f64 = depth_profiles
            .iter()
            .filter(|d| {
                (d.category == "error_safety" || d.category == "cognitive_reasoning")
                    && d.top1_layer >= start
                    && d.top1_layer < end
            })
            .count() as f64
            * 0.35;
        let sc = res_score + err_hits;
        if sc > best_score {
            best_score = sc;
            best_start = start;
        }
    }
    let reasoning_end = (best_start + band_len).min(n_layers);
    let know_start = (n_layers / 5).min(best_start);
    let know_end = (know_start + band_len).min(n_layers);
    let pers_start = reasoning_end.min(n_layers.saturating_sub(band_len));
    let pers_end = (pers_start + band_len).min(n_layers);

    let recommended_zones = RecommendedZones {
        knowledge_zone: [know_start, know_end],
        reasoning_core: [best_start, reasoning_end],
        persona_zone: [pers_start, pers_end],
        recommended_loop_schedule: super::registry::LayerLoopSpec {
            start: best_start,
            end: reasoning_end,
            repeats: 2,
            mhc_beta: Some(0.25),
            mhc_mode: Some("birkhoff".to_string()),
            sharpen_eps: None,
            sharpen_gain: None,
        },
    };

    Ok(AnalyzeAdaptersReport {
        circuit_count: circuits.len(),
        n_layers,
        hidden_size,
        depth_summary,
        depth_profiles,
        adjacent_resonance,
        shared_hub_params,
        channel_highways,
        recommended_zones,
        top_positive_pairs,
        top_negative_pairs,
        cosine_matrix_names,
        cosine_matrix,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}
