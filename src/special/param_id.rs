// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Canonical Parameter Address (`ParamId`) & Direct Surgical Parameter Patches (`param_patches`).
//!
//! Gives every residual-stream neuron / site in any Transformer (including dynamic
//! looped layers) a human-readable, config-addressable ID:
//! - Single neuron: `"51.mlp#679"` (layer/visit 51, MLP branch output, channel 679)
//! - Multi-neuron shorthand: `"51.mlp#679,4546"`
//! - Whole site: `"35.attn"`
//! - Model-qualified URI (safe against cross-model paste errors):
//!   `"mlxcel://qwen3_5:64L:5120H/51.mlp#679"`
//!
//! Profiles can reference Parameter IDs directly in `param_patches` (`zero`, `scale`,
//! `add`, `clamp`) and inline `monitors[].params` without needing any `.safetensors` file.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock, RwLock};

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr};
use serde::{Deserialize, Serialize};

use super::rank2_adapter::BranchSite;
use super::registry::ResolvedProfile;

/// Loaded checkpoint geometry used to construct and validate `mlxcel://...` Parameter URIs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelGeometry {
    pub model_type: String,
    pub num_layers: usize,
    pub hidden_size: usize,
}

impl ModelGeometry {
    pub fn fingerprint(&self) -> String {
        format!("{}:{}L:{}H", self.model_type, self.num_layers, self.hidden_size)
    }
}

static MODEL_GEOMETRY: OnceLock<RwLock<Option<ModelGeometry>>> = OnceLock::new();

fn geometry_lock() -> &'static RwLock<Option<ModelGeometry>> {
    MODEL_GEOMETRY.get_or_init(|| RwLock::new(None))
}

/// Register the loaded model's geometry fingerprint from its checkpoint `config.json`
/// (with `num_layers_fallback` from `LoadedModel::num_layers()`).
pub fn register_model_geometry_from_dir(model_dir: &std::path::Path, num_layers_fallback: usize) {
    let cfg_path = model_dir.join("config.json");
    let parsed: Option<serde_json::Value> = std::fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let tc = parsed.as_ref().and_then(|v| v.get("text_config"));
    let model_type = parsed
        .as_ref()
        .and_then(|v| v.get("model_type").and_then(|x| x.as_str()))
        .or_else(|| tc.and_then(|v| v.get("model_type").and_then(|x| x.as_str())))
        .unwrap_or("model")
        .to_string();
    let num_layers = tc
        .and_then(|v| v.get("num_hidden_layers").and_then(|x| x.as_u64()))
        .or_else(|| {
            parsed
                .as_ref()
                .and_then(|v| v.get("num_hidden_layers").and_then(|x| x.as_u64()))
        })
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .unwrap_or(num_layers_fallback);
    let hidden_size = tc
        .and_then(|v| v.get("hidden_size").and_then(|x| x.as_u64()))
        .or_else(|| {
            parsed
                .as_ref()
                .and_then(|v| v.get("hidden_size").and_then(|x| x.as_u64()))
        })
        .map(|n| n as usize)
        .unwrap_or(0);
    set_model_geometry(ModelGeometry {
        model_type,
        num_layers,
        hidden_size,
    });
}

/// Register the loaded model's geometry fingerprint (called once at server/model load).
pub fn set_model_geometry(geom: ModelGeometry) {
    if let Ok(mut guard) = geometry_lock().write() {
        *guard = Some(geom);
    }
}

/// Read the currently loaded model's geometry, if known.
pub fn current_model_geometry() -> Option<ModelGeometry> {
    geometry_lock().read().ok().and_then(|g| g.clone())
}

/// Return `"<model_type>:<L>L:<H>H"` if known, or `"unknown"` otherwise.
pub fn current_model_fingerprint() -> String {
    current_model_geometry()
        .map(|g| g.fingerprint())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Lazily record `(num_layers, hidden_size)` observed from live forward hooks if
/// `set_model_geometry` was not yet called.
pub fn observe_runtime_geometry(layer_count: usize, hidden_size: usize) {
    if layer_count == 0 || hidden_size == 0 {
        return;
    }
    if let Ok(mut guard) = geometry_lock().write() {
        match guard.as_mut() {
            Some(g) => {
                if g.num_layers < layer_count {
                    g.num_layers = layer_count;
                }
                if g.hidden_size == 0 {
                    g.hidden_size = hidden_size;
                }
            }
            None => {
                *guard = Some(ModelGeometry {
                    model_type: "model".to_string(),
                    num_layers: layer_count,
                    hidden_size,
                });
            }
        }
    }
}

/// Canonical address of one residual-stream neuron (or whole branch site).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParamId {
    /// Optional model geometry fingerprint from `mlxcel://<fingerprint>/...`.
    pub fingerprint: Option<String>,
    /// Physical layer index or virtual visit index (for looped models).
    pub layer: usize,
    pub site: BranchSite,
    /// `Some(c)` for a single hidden channel/neuron, `None` for the entire branch output.
    pub channel: Option<usize>,
}

impl ParamId {
    pub fn neuron(layer: usize, site: BranchSite, channel: usize) -> Self {
        Self {
            fingerprint: None,
            layer,
            site,
            channel: Some(channel),
        }
    }

    pub fn site_only(layer: usize, site: BranchSite) -> Self {
        Self {
            fingerprint: None,
            layer,
            site,
            channel: None,
        }
    }

    /// Short canonical form used in configs, e.g. `"51.mlp#679"` or `"35.attn"`.
    pub fn short_id(&self) -> String {
        match self.channel {
            Some(c) => format!("{}.{}#{c}", self.layer, self.site.as_str()),
            None => format!("{}.{}", self.layer, self.site.as_str()),
        }
    }

    /// Fully qualified URI, e.g. `"mlxcel://qwen3_5:64L:5120H/51.mlp#679"`.
    pub fn uri(&self, fingerprint: Option<&str>) -> String {
        let fp = fingerprint
            .or(self.fingerprint.as_deref())
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown");
        format!("mlxcel://{fp}/{}", self.short_id())
    }

    /// Validate that an embedded URI fingerprint matches the currently loaded model (if known).
    pub fn validate_against_loaded_model(&self) -> Result<()> {
        let Some(ref fp) = self.fingerprint else {
            return Ok(());
        };
        if let Some(geom) = current_model_geometry() {
            let expected = geom.fingerprint();
            if fp != &expected && !fp.ends_with(&format!(":{}L:{}H", geom.num_layers, geom.hidden_size)) {
                bail!(
                    "parameter URI '{}' targets model '{}' but loaded model is '{}'",
                    self.uri(Some(fp)),
                    fp,
                    expected
                );
            }
        }
        Ok(())
    }
}

/// Parse one Parameter ID string (possibly containing comma-separated channels like
/// `"51.mlp#679,4546"` or a qualified URI `"mlxcel://qwen3_5:64L:5120H/51.mlp#679"`).
pub fn parse_param_ids(raw: &str) -> Result<Vec<ParamId>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("empty parameter id");
    }

    let (fingerprint, addr) = if let Some(rest) = trimmed.strip_prefix("mlxcel://") {
        let Some((fp, tail)) = rest.split_once('/') else {
            bail!("invalid parameter URI '{trimmed}': expected mlxcel://<fingerprint>/<layer>.<site>[#<channel>]");
        };
        (Some(fp.trim().to_string()), tail.trim())
    } else {
        (None, trimmed)
    };

    let (site_part, chan_part) = match addr.split_once('#') {
        Some((s, c)) => (s.trim(), Some(c.trim())),
        None => (addr, None),
    };

    let site_clean = site_part
        .strip_prefix("layers.")
        .or_else(|| site_part.strip_prefix('L'))
        .or_else(|| site_part.strip_prefix('l'))
        .unwrap_or(site_part);

    let Some((layer_str, branch_str)) = site_clean.split_once('.') else {
        bail!("invalid parameter id '{trimmed}': expected '<layer>.<attn|mlp>[#<channel>]'");
    };
    let layer = layer_str
        .parse::<usize>()
        .map_err(|_| anyhow::anyhow!("invalid layer index in parameter id '{trimmed}'"))?;
    let site = match branch_str.to_ascii_lowercase().as_str() {
        "attn" | "attention" => BranchSite::Attn,
        "mlp" | "ffn" | "moe" => BranchSite::Mlp,
        other => bail!("invalid branch site '{other}' in parameter id '{trimmed}' (expected 'attn' or 'mlp')"),
    };

    let Some(chan_str) = chan_part else {
        let id = ParamId {
            fingerprint,
            layer,
            site,
            channel: None,
        };
        id.validate_against_loaded_model()?;
        return Ok(vec![id]);
    };

    if chan_str.is_empty() {
        bail!("missing channel index after '#' in parameter id '{trimmed}'");
    }

    let mut out = Vec::new();
    for piece in chan_str.split(',') {
        let p = piece.trim();
        if p.is_empty() {
            continue;
        }
        let ch = p
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("invalid channel index '{p}' in parameter id '{trimmed}'"))?;
        let id = ParamId {
            fingerprint: fingerprint.clone(),
            layer,
            site,
            channel: Some(ch),
        };
        id.validate_against_loaded_model()?;
        out.push(id);
    }
    if out.is_empty() {
        bail!("no valid channel indices in parameter id '{trimmed}'");
    }
    Ok(out)
}

/// Surgical operation applied directly to a Parameter ID inside a profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamPatchOp {
    /// Zero out the addressed neuron(s): `h[..., c] = 0` (surgical kill / concept unlearn).
    Zero,
    /// Multiply addressed neuron(s): `h[..., c] *= value`.
    Scale,
    /// Add offset to addressed neuron(s): `h[..., c] += value` (or `value * rms` if `rms_norm`).
    Add,
    /// Clamp addressed neuron(s) to `[min, max]`.
    Clamp,
}

/// Declarative surgical patch entry inside `ProfileSpec.param_patches`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamPatchSpec {
    /// Parameter ID (`"51.mlp#679"`, `"51.mlp#679,4546"`, `"35.attn"`, or `"mlxcel://..."`).
    pub id: String,
    pub op: ParamPatchOp,
    /// Operand for `scale` or `add` (ignored for `zero` / `clamp`).
    #[serde(default)]
    pub value: Option<f32>,
    /// Lower bound for `clamp`.
    #[serde(default)]
    pub min: Option<f32>,
    /// Upper bound for `clamp`.
    #[serde(default)]
    pub max: Option<f32>,
    /// When `true` and `op == add`, multiplies `value` by the site's live activation RMS
    /// so `value` is dimension-invariant across layers and models.
    #[serde(default)]
    pub rms_norm: bool,
}

impl ParamPatchSpec {
    pub fn hash_into<H: Hasher>(&self, h: &mut H) {
        self.id.hash(h);
        self.op.hash(h);
        self.value.map(f32::to_bits).hash(h);
        self.min.map(f32::to_bits).hash(h);
        self.max.map(f32::to_bits).hash(h);
        self.rms_norm.hash(h);
    }
}

#[derive(Debug, Clone)]
pub struct CompiledChannelPatch {
    pub channel: Option<usize>,
    pub op: ParamPatchOp,
    pub value: f32,
    pub min: Option<f32>,
    pub max: Option<f32>,
    pub rms_norm: bool,
}

/// Compiled host representation of all `param_patches` attached to a profile (`Send + Sync`).
#[derive(Debug, Clone)]
pub struct ParamPatchSet {
    pub by_site: HashMap<(usize, BranchSite), Vec<CompiledChannelPatch>>,
    pub patch_count: usize,
    pub max_layer_idx: usize,
}

impl ParamPatchSet {
    pub fn compile(specs: &[ParamPatchSpec]) -> Result<Arc<Self>> {
        let mut by_site: HashMap<(usize, BranchSite), Vec<CompiledChannelPatch>> = HashMap::new();
        let mut patch_count = 0usize;
        let mut max_layer_idx = 0usize;

        for spec in specs {
            let ids = parse_param_ids(&spec.id)?;
            let value = match spec.op {
                ParamPatchOp::Zero => 0.0,
                ParamPatchOp::Scale => spec.value.unwrap_or(1.0),
                ParamPatchOp::Add => spec.value.unwrap_or(0.0),
                ParamPatchOp::Clamp => 0.0,
            };
            if !value.is_finite() {
                bail!("non-finite patch value in param_patch '{}'", spec.id);
            }
            for pid in ids {
                max_layer_idx = max_layer_idx.max(pid.layer);
                by_site
                    .entry((pid.layer, pid.site))
                    .or_default()
                    .push(CompiledChannelPatch {
                        channel: pid.channel,
                        op: spec.op,
                        value,
                        min: spec.min.filter(|v| v.is_finite()),
                        max: spec.max.filter(|v| v.is_finite()),
                        rms_norm: spec.rms_norm,
                    });
                patch_count += 1;
            }
        }

        Ok(Arc::new(Self {
            by_site,
            patch_count,
            max_layer_idx,
        }))
    }
}

// ── Thread-local GPU cache for sub-millisecond fused vector application ──────

struct CachedSitePatch {
    scale_vec: Option<UniquePtr<MlxArray>>,
    bias_vec: Option<UniquePtr<MlxArray>>,
    rms_bias_vec: Option<UniquePtr<MlxArray>>,
    clamp_min_vec: Option<UniquePtr<MlxArray>>,
    clamp_max_vec: Option<UniquePtr<MlxArray>>,
}

struct ThreadParamPatchCache {
    cache_salt: Option<String>,
    dtype: i32,
    hidden: usize,
    by_site: HashMap<(usize, BranchSite), CachedSitePatch>,
}

thread_local! {
    static PARAM_PATCH_DEV_CACHE: RefCell<Option<ThreadParamPatchCache>> = const { RefCell::new(None) };
}

/// Apply active profile's surgical `param_patches` to `(layer, site)` branch output.
///
/// Fast path: zero GPU operations when `profile.param_patches` is `None` or the current
/// site has no patches.
pub fn apply_active_param_patches(
    visit_idx: usize,
    phys_idx: usize,
    physical_layers: usize,
    site: BranchSite,
    branch: UniquePtr<MlxArray>,
    profile: &ResolvedProfile,
) -> UniquePtr<MlxArray> {
    let Some(set) = profile.param_patches.as_ref() else {
        return branch;
    };
    let lookup_idx = if physical_layers > 0 && set.max_layer_idx < physical_layers {
        phys_idx
    } else {
        visit_idx
    };
    let key = (lookup_idx, site);
    if !set.by_site.contains_key(&key) {
        return branch;
    }

    let shape = mlxcel_core::array_shape(&branch);
    let Some(&h_dim_i32) = shape.last() else {
        return branch;
    };
    if h_dim_i32 <= 0 {
        return branch;
    }
    let hidden = h_dim_i32 as usize;
    let act_dtype = mlxcel_core::array_dtype(&branch);

    PARAM_PATCH_DEV_CACHE.with(|cell| {
        let mut cache_opt = cell.borrow_mut();
        let needs_rebuild = match cache_opt.as_ref() {
            Some(c) => {
                c.cache_salt != profile.adapter_cache_salt
                    || c.dtype != act_dtype
                    || c.hidden != hidden
            }
            None => true,
        };
        if needs_rebuild {
            let mut by_site = HashMap::with_capacity(set.by_site.len());
            for (&k, patches) in &set.by_site {
                let mut scale = vec![1.0f32; hidden];
                let mut has_scale = false;
                let mut bias = vec![0.0f32; hidden];
                let mut has_bias = false;
                let mut rms_bias = vec![0.0f32; hidden];
                let mut has_rms_bias = false;
                let mut cmin = vec![-1e30f32; hidden];
                let mut has_cmin = false;
                let mut cmax = vec![1e30f32; hidden];
                let mut has_cmax = false;

                for p in patches {
                    let apply_idx = |vec: &mut [f32], f: &dyn Fn(&mut f32)| {
                        match p.channel {
                            Some(ch) if ch < hidden => f(&mut vec[ch]),
                            Some(ch) => {
                                tracing::warn!(
                                    layer = k.0,
                                    site = k.1.as_str(),
                                    channel = ch,
                                    hidden,
                                    "param_patch channel out of bounds; skipping"
                                );
                            }
                            None => {
                                for slot in vec.iter_mut() {
                                    f(slot);
                                }
                            }
                        }
                    };
                    match p.op {
                        ParamPatchOp::Zero => {
                            has_scale = true;
                            apply_idx(&mut scale, &|v| *v = 0.0);
                        }
                        ParamPatchOp::Scale => {
                            if (p.value - 1.0).abs() > 1e-7 {
                                has_scale = true;
                                let m = p.value;
                                apply_idx(&mut scale, &|v| *v *= m);
                            }
                        }
                        ParamPatchOp::Add => {
                            if p.value != 0.0 {
                                let d = p.value;
                                if p.rms_norm {
                                    has_rms_bias = true;
                                    apply_idx(&mut rms_bias, &|v| *v += d);
                                } else {
                                    has_bias = true;
                                    apply_idx(&mut bias, &|v| *v += d);
                                }
                            }
                        }
                        ParamPatchOp::Clamp => {
                            if let Some(lo) = p.min {
                                has_cmin = true;
                                apply_idx(&mut cmin, &|v| *v = v.max(lo));
                            }
                            if let Some(hi) = p.max {
                                has_cmax = true;
                                apply_idx(&mut cmax, &|v| *v = v.min(hi));
                            }
                        }
                    }
                }

                let upload = |v: &[f32]| -> UniquePtr<MlxArray> {
                    let arr_f32 = mlxcel_core::from_slice_f32(v, &[1, 1, hidden as i32]);
                    let cast = mlxcel_core::astype(&arr_f32, act_dtype);
                    mlxcel_core::eval(&cast);
                    cast
                };

                by_site.insert(
                    k,
                    CachedSitePatch {
                        scale_vec: has_scale.then(|| upload(&scale)),
                        bias_vec: has_bias.then(|| upload(&bias)),
                        rms_bias_vec: has_rms_bias.then(|| upload(&rms_bias)),
                        clamp_min_vec: has_cmin.then(|| upload(&cmin)),
                        clamp_max_vec: has_cmax.then(|| upload(&cmax)),
                    },
                );
            }

            *cache_opt = Some(ThreadParamPatchCache {
                cache_salt: profile.adapter_cache_salt.clone(),
                dtype: act_dtype,
                hidden,
                by_site,
            });
        }

        let cache = cache_opt.as_ref().unwrap();
        let Some(sp) = cache.by_site.get(&key) else {
            return branch;
        };

        let mut out = branch;
        if let Some(sv) = sp.scale_vec.as_ref() {
            out = mlxcel_core::multiply(&out, sv);
        }
        if let Some(bv) = sp.bias_vec.as_ref() {
            out = mlxcel_core::add(&out, bv);
        }
        if let Some(rbv) = sp.rms_bias_vec.as_ref() {
            // Live per-token RMS: sqrt(mean(out^2, axis=-1, keepdims=true))
            let sq = mlxcel_core::square(&out);
            let mean_sq = mlxcel_core::mean_axis(&sq, -1, true);
            let eps = mlxcel_core::full_f32(&[1], 1e-6, act_dtype);
            let rms = mlxcel_core::sqrt(&mlxcel_core::add(&mean_sq, &eps));
            let delta = mlxcel_core::multiply(rbv, &rms);
            out = mlxcel_core::add(&out, &delta);
        }
        if let Some(lo) = sp.clamp_min_vec.as_ref() {
            out = mlxcel_core::maximum(&out, lo);
        }
        if let Some(hi) = sp.clamp_max_vec.as_ref() {
            out = mlxcel_core::minimum(&out, hi);
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_multi_and_uri_param_ids() {
        let prev_geom = geometry_lock().write().ok().and_then(|mut g| g.take());
        let one = parse_param_ids("51.mlp#679").unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].layer, 51);
        assert_eq!(one[0].site, BranchSite::Mlp);
        assert_eq!(one[0].channel, Some(679));
        assert_eq!(one[0].short_id(), "51.mlp#679");

        let multi = parse_param_ids("L51.mlp#679,4546").unwrap();
        assert_eq!(multi.len(), 2);
        assert_eq!(multi[0].channel, Some(679));
        assert_eq!(multi[1].channel, Some(4546));

        let uri = parse_param_ids("mlxcel://qwen3_5:64L:5120H/35.attn#1923").unwrap();
        assert_eq!(uri[0].fingerprint.as_deref(), Some("qwen3_5:64L:5120H"));
        assert_eq!(uri[0].layer, 35);
        assert_eq!(uri[0].site, BranchSite::Attn);
        assert_eq!(uri[0].channel, Some(1923));
        assert_eq!(
            uri[0].uri(None),
            "mlxcel://qwen3_5:64L:5120H/35.attn#1923"
        );

        let whole = parse_param_ids("layers.22.attn").unwrap();
        assert_eq!(whole[0].channel, None);
        assert_eq!(whole[0].short_id(), "22.attn");
        if let Ok(mut g) = geometry_lock().write() {
            *g = prev_geom;
        }
    }
}
