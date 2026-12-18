// Copyright 2025-2026 Lablup Inc. / Special Qwen4 Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Dynamic Rank-2 (or arbitrary low-rank) Output-Projection Diff Adapter with
//! multi-adapter mingling and zero-cost bypass when inactive.
//!
//! Formula (mingled over all bound adapters `i` on layer `L`):
//!   `y' = y - Σ_i (alpha_i * s_{i,L}) * ((y @ B_{i,L}) @ B_{i,L}^T)`
//! (or additive low-rank `y' = y + Σ_i (alpha_i * s_{i,L}) * ((y @ A_{i,L}) @ B_{i,L}^T)`
//!  when an adapter provides distinct `layers.{L}.A` and `layers.{L}.B` matrices).
//!
//! Because this applies to branch outputs *after* GatedDeltaNet / QSA / MoE,
//! it preserves 100% of `fused_decode_projection` (4-way GDN fusion) and `qmv`
//! fast paths on both Metal and CUDA.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr};
use safetensors::{Dtype, SafeTensors};

/// Decoder layer sub-block site where a Rank-2 / Heretic directional adapter applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchSite {
    Attn,
    Mlp,
}

impl BranchSite {
    pub fn as_str(self) -> &'static str {
        match self {
            BranchSite::Attn => "attn",
            BranchSite::Mlp => "mlp",
        }
    }
}

/// One low-rank / directional term stored in host f32 (`Send + Sync`, tiny ~8 KiB/layer).
#[derive(Debug, Clone)]
pub struct Rank2LayerHostTerm {
    /// `[hidden, rank]` left projection (`B` for orthogonal diff, or `A` for asymmetric low-rank)
    pub left: Vec<f32>,
    /// `[rank, hidden]` right projection (`B^T` or `B_out`)
    pub right_t: Vec<f32>,
    pub hidden: usize,
    pub rank: usize,
    /// Effective signed coefficient (negative for orthogonal removal `-alpha*s`, positive for additive).
    pub signed_scale: f32,
    /// Optional additive directional steering vector `[hidden]` pre-scaled by `alpha`.
    pub steering_bias: Option<Vec<f32>>,
}

/// Collection of mingled Rank-2 / Heretic directional adapters for one virtual model profile.
#[derive(Debug, Clone)]
pub struct Rank2AdapterSet {
    pub by_site: HashMap<(usize, BranchSite), Vec<Rank2LayerHostTerm>>,
    pub adapter_count: usize,
    /// Maximum layer index present in `by_site` (used to distinguish physical-indexed
    /// adapters from virtual-visit-indexed adapters when mingled onto looped profiles).
    pub max_layer_idx: usize,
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
        Dtype::F16 => Ok(data
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => bail!("unsupported rank2 tensor dtype {other:?}"),
    }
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

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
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

fn load_term_with_prefix(
    st: &SafeTensors<'_>,
    path: &std::path::Path,
    prefix: &str,
    alpha: f32,
    steer_scale: Option<f32>,
) -> Result<Option<Rank2LayerHostTerm>> {
    let b_key = format!("{prefix}.B");
    let bias_key = format!("{prefix}.bias");
    let has_b = st.tensor(&b_key).is_ok();
    let has_bias = st.tensor(&bias_key).is_ok();
    if !has_b && !has_bias {
        return Ok(None);
    }

    let mut steering_bias = if has_bias && alpha != 0.0 {
        let bv = st.tensor(&bias_key)?;
        let mut v = tensor_to_f32(&bv)?;
        for x in &mut v {
            *x *= alpha;
        }
        Some(v)
    } else {
        None
    };

    if has_b {
        let b_view = st.tensor(&b_key)?;
        let shape = b_view.shape();
        if shape.len() != 2 {
            bail!(
                "rank2 adapter {} {b_key} has non-2D shape {shape:?}",
                path.display()
            );
        }
        let (hidden, rank) = (shape[0], shape[1]);
        let b_vec = tensor_to_f32(&b_view)?;

        // Optional active concept amplification / probe injection:
        //   y' = y + steer_scale * (rms * sqrt(hidden)) * d
        // where `d` is the unit contrast direction (column 0 of `B`) and `rms * sqrt(hidden)`
        // is the site's mean activation L2 norm, making `steer_scale` dimension-invariant
        // (e.g. `0.3` = gentle persona shift, `0.6..1.2` = strong concept microscope).
        if let Some(ss) = steer_scale
            && ss.is_finite()
            && ss != 0.0
            && rank >= 1
        {
            let rms = match st.tensor(&format!("{prefix}.rms")) {
                Ok(rv) => tensor_to_f32(&rv)?.first().copied().unwrap_or(1.0),
                Err(_) => 1.0,
            };
            let l2_norm = rms * (hidden as f32).sqrt();
            let amp = ss * l2_norm;
            let bias = steering_bias.get_or_insert_with(|| vec![0.0f32; hidden]);
            if bias.len() == hidden {
                for r in 0..hidden {
                    bias[r] += amp * b_vec[r * rank];
                }
            }
        }

        let b_t = transpose_2d(&b_vec, hidden, rank);

        let s_val = match st.tensor(&format!("{prefix}.s")) {
            Ok(sv) => tensor_to_f32(&sv)?.first().copied().unwrap_or(1.0),
            Err(_) => 1.0,
        };

        // Optional asymmetric `{prefix}.A` -> additive low-rank `y + (alpha*s)*((y @ A) @ B^T)`.
        // Standard orthogonal diff (only `B` + `s`) -> `y - (alpha*s)*((y @ B) @ B^T)`.
        let (left, signed_scale) = match st.tensor(&format!("{prefix}.A")) {
            Ok(a_view) => {
                let a_vec = tensor_to_f32(&a_view)?;
                (a_vec, alpha * s_val)
            }
            Err(_) => (b_vec, -(alpha * s_val)),
        };

        if signed_scale == 0.0 && steering_bias.is_none() {
            return Ok(None);
        }

        Ok(Some(Rank2LayerHostTerm {
            left,
            right_t: b_t,
            hidden,
            rank,
            signed_scale,
            steering_bias,
        }))
    } else if steering_bias.is_some() {
        // Steering-bias-only term
        let hidden = steering_bias.as_ref().map_or(0, Vec::len);
        Ok(Some(Rank2LayerHostTerm {
            left: Vec::new(),
            right_t: Vec::new(),
            hidden,
            rank: 0,
            signed_scale: 0.0,
            steering_bias,
        }))
    } else {
        Ok(None)
    }
}

impl Rank2AdapterSet {
    /// Load and mingle one or more `.safetensors` Rank-2 / Heretic adapters with their
    /// per-adapter `alpha`, optional surgical `sites` filter, and optional `steer_scale`.
    ///
    /// Supports both site-specific keys (`layers.{L}.attn.{B,s,A,bias,rms}`,
    /// `layers.{L}.mlp.{B,s,A,bias,rms}`) and legacy shared keys (`layers.{L}.{B,s,A,bias}`).
    pub fn load_mingled(bindings: &[super::registry::ResolvedRank2Binding]) -> Result<Arc<Self>> {
        Self::load_mingled_with_ties(bindings, None)
    }

    /// Load and mingle Rank-2 / steering adapters with optional **TIES-Mingling** (`arXiv:2612.17246` §5.4):
    /// trims bottom `(1 - density)` small-magnitude coordinates per adapter, elects the coordinate-wise
    /// aggregate consensus sign, and zeroes conflicting-sign coordinates across co-mounted adapters.
    pub fn load_mingled_with_ties(
        bindings: &[super::registry::ResolvedRank2Binding],
        ties_density: Option<f32>,
    ) -> Result<Arc<Self>> {
        let mut by_site: HashMap<(usize, BranchSite), Vec<Rank2LayerHostTerm>> = HashMap::new();
        let mut loaded_count = 0usize;

        for binding in bindings {
            let path = &binding.path;
            let alpha = binding.alpha;
            let steer_scale = binding.steer_scale.filter(|s| s.is_finite() && *s != 0.0);
            if (!alpha.is_finite() || alpha == 0.0) && steer_scale.is_none() {
                continue;
            }
            let site_filters: Vec<(usize, Option<BranchSite>)> = binding
                .sites
                .iter()
                .filter_map(|s| parse_site_filter(s))
                .collect();
            if !binding.sites.is_empty() && site_filters.is_empty() {
                tracing::warn!(
                    path = %path.display(),
                    sites = ?binding.sites,
                    "rank2 adapter site filter parsed to 0 valid sites; skipping"
                );
                continue;
            }

            let bytes = std::fs::read(path)
                .with_context(|| format!("failed to read rank2 adapter {}", path.display()))?;
            let st = SafeTensors::deserialize(&bytes)
                .with_context(|| format!("failed to parse safetensors {}", path.display()))?;

            // Discover all layer indices referenced under `layers.{L}.*`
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
                let want_attn = site_matches_filter(&site_filters, layer_idx, BranchSite::Attn);
                let want_mlp = site_matches_filter(&site_filters, layer_idx, BranchSite::Mlp);
                if !want_attn && !want_mlp {
                    continue;
                }

                let attn_prefix = format!("layers.{layer_idx}.attn");
                let mlp_prefix = format!("layers.{layer_idx}.mlp");
                let shared_prefix = format!("layers.{layer_idx}");

                let attn_term = if want_attn {
                    load_term_with_prefix(&st, path, &attn_prefix, alpha, steer_scale)?
                } else {
                    None
                };
                let mlp_term = if want_mlp {
                    load_term_with_prefix(&st, path, &mlp_prefix, alpha, steer_scale)?
                } else {
                    None
                };
                let shared_term = if (want_attn && attn_term.is_none())
                    || (want_mlp && mlp_term.is_none())
                {
                    load_term_with_prefix(&st, path, &shared_prefix, alpha, steer_scale)?
                } else {
                    None
                };

                if want_attn {
                    if let Some(t) = attn_term {
                        by_site.entry((layer_idx, BranchSite::Attn)).or_default().push(t);
                    } else if let Some(t) = shared_term.clone() {
                        by_site.entry((layer_idx, BranchSite::Attn)).or_default().push(t);
                    }
                }

                if want_mlp {
                    if let Some(t) = mlp_term {
                        by_site.entry((layer_idx, BranchSite::Mlp)).or_default().push(t);
                    } else if let Some(t) = shared_term {
                        by_site.entry((layer_idx, BranchSite::Mlp)).or_default().push(t);
                    }
                }
            }
            loaded_count += 1;
        }

        if let Some(raw_d) = ties_density.filter(|d| d.is_finite() && *d > 0.0) {
            let density = raw_d.clamp(0.05, 1.0);
            for terms in by_site.values_mut() {
                let bias_cnt = terms.iter().filter(|t| t.steering_bias.is_some()).count();
                if bias_cnt < 2 {
                    continue;
                }
                let h = terms
                    .iter()
                    .find_map(|t| t.steering_bias.as_ref().map(Vec::len))
                    .unwrap_or(0);
                if h == 0 {
                    continue;
                }
                // Step 1: Trim bottom `(1 - density)` coordinates per adapter bias
                if density < 0.9999 {
                    let keep_k = ((h as f32 * density).ceil() as usize).clamp(1, h);
                    for term in terms.iter_mut() {
                        if let Some(ref mut bv) = term.steering_bias
                            && bv.len() == h
                        {
                            let mut mags: Vec<f32> = bv.iter().map(|x| x.abs()).collect();
                            mags.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                            let thr = mags[keep_k - 1];
                            for x in bv.iter_mut() {
                                if x.abs() < thr {
                                    *x = 0.0;
                                }
                            }
                        }
                    }
                }
                // Step 2 & 3: Elect coordinate-wise consensus sign & zero conflicting signs
                let mut sum_vec = vec![0.0f32; h];
                for term in terms.iter() {
                    if let Some(ref bv) = term.steering_bias
                        && bv.len() == h
                    {
                        for (s, &x) in sum_vec.iter_mut().zip(bv.iter()) {
                            *s += x;
                        }
                    }
                }
                for term in terms.iter_mut() {
                    if let Some(ref mut bv) = term.steering_bias
                        && bv.len() == h
                    {
                        for (x, &s) in bv.iter_mut().zip(sum_vec.iter()) {
                            if (*x * s) <= 0.0 {
                                *x = 0.0;
                            }
                        }
                    }
                }
            }
        }

        let max_layer_idx = by_site.keys().map(|&(l, _)| l).max().unwrap_or(0);
        Ok(Arc::new(Self {
            by_site,
            adapter_count: loaded_count,
            max_layer_idx,
        }))
    }
}

struct CachedDeviceTerm {
    left: Option<UniquePtr<MlxArray>>,
    right_t: Option<UniquePtr<MlxArray>>,
    signed_scale: f32,
    steering_bias: Option<UniquePtr<MlxArray>>,
}

struct ThreadRank2Cache {
    cache_salt: Option<String>,
    dtype: i32,
    by_site: HashMap<(usize, BranchSite), Vec<CachedDeviceTerm>>,
}

#[derive(Debug, Clone, Copy)]
struct LayerVisitContext {
    visit_idx: usize,
    phys_idx: usize,
    physical_layers: usize,
    rep_idx: usize,
}

thread_local! {
    static DEVICE_CACHE: RefCell<Option<ThreadRank2Cache>> = const { RefCell::new(None) };
    static EXTRA_DEVICE_CACHE: RefCell<HashMap<(usize, i32), HashMap<(usize, BranchSite), Vec<CachedDeviceTerm>>>> = RefCell::new(HashMap::new());
    static CURRENT_LAYER_VISIT: std::cell::Cell<Option<LayerVisitContext>> = const { std::cell::Cell::new(None) };
    static FORWARD_PHYS_COUNTS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Scoped RAII guard binding the current decoder layer execution context (both
/// virtual `visit_idx` and physical `phys_idx` for dynamic/static looped models).
pub struct LayerScopeGuard {
    prev: Option<LayerVisitContext>,
}

impl Drop for LayerScopeGuard {
    fn drop(&mut self) {
        CURRENT_LAYER_VISIT.with(|c| c.set(self.prev));
    }
}

#[inline]
pub fn enter_layer(layer_idx: usize) -> LayerScopeGuard {
    enter_layer_visit(layer_idx, layer_idx, 0)
}

/// Bind `(visit_idx, phys_idx, physical_layers)` for a looped layer pass, also
/// tracking the per-forward physical-layer repetition count `rep_idx` (`0` on Pass 1,
/// `1` on Pass 2, `2` on Pass 3, etc.).
#[inline]
pub fn enter_layer_visit(
    visit_idx: usize,
    phys_idx: usize,
    physical_layers: usize,
) -> LayerScopeGuard {
    let rep_idx = FORWARD_PHYS_COUNTS.with(|cell| {
        let mut counts = cell.borrow_mut();
        if visit_idx == 0 {
            counts.clear();
        }
        if counts.len() <= phys_idx {
            counts.resize(phys_idx + 1, 0);
        }
        let r = counts[phys_idx];
        counts[phys_idx] = r + 1;
        r
    });
    let prev = CURRENT_LAYER_VISIT.with(|c| {
        c.replace(Some(LayerVisitContext {
            visit_idx,
            phys_idx,
            physical_layers,
            rep_idx,
        }))
    });
    LayerScopeGuard { prev }
}

/// Return the current worker thread's `(visit_idx, phys_idx, physical_layers, rep_idx)`
/// decoder layer execution scope, if inside a layer forward pass.
#[inline]
pub fn current_layer_visit_info() -> Option<(usize, usize, usize, usize)> {
    CURRENT_LAYER_VISIT
        .with(|c| c.get())
        .map(|ctx| (ctx.visit_idx, ctx.phys_idx, ctx.physical_layers, ctx.rep_idx))
}

#[inline]
pub fn is_any_hook_active() -> bool {
    crate::special::vision_tap::is_prefill_dump_active()
        || crate::special::scanner::is_active()
        || crate::special::intervene::is_active()
        || crate::special::heretic_trainer::is_active()
        || crate::special::moderation::is_any_hook_active()
        || super::current_profile().is_some()
        || super::dynamics::current_dynamics_override().is_some()
}

/// Apply active Rank-2 / Heretic directional terms using the thread-local
/// layer context set by [`enter_layer`] / [`enter_layer_visit`].
#[inline]
pub fn apply_active_rank2_current_layer(
    site: BranchSite,
    branch: UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    match CURRENT_LAYER_VISIT.with(|c| c.get()) {
        Some(ctx) => apply_active_rank2_visit(
            ctx.visit_idx,
            ctx.phys_idx,
            ctx.physical_layers,
            site,
            branch,
        ),
        None => branch,
    }
}

/// Apply all mingled Rank-2 / Heretic directional terms bound to `(layer_idx, site)`.
///
/// When called inside an [`enter_layer_visit`] scope (e.g. dynamic or static looped
/// layers), automatically uses the scope's `(visit_idx, phys_idx, physical_layers)`.
///
/// Fast path: when no trainer hook and no active profile or no terms exist for
/// the resolved site, returns `branch` untouched with zero GPU operations.
pub fn apply_active_rank2_site(
    layer_idx: usize,
    site: BranchSite,
    branch: UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    if let Some(ctx) = CURRENT_LAYER_VISIT.with(|c| c.get()) {
        return apply_active_rank2_visit(
            ctx.visit_idx,
            ctx.phys_idx,
            ctx.physical_layers,
            site,
            branch,
        );
    }
    apply_active_rank2_visit(layer_idx, layer_idx, 0, site, branch)
}

fn apply_active_rank2_visit(
    visit_idx: usize,
    phys_idx: usize,
    physical_layers: usize,
    site: BranchSite,
    branch: UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    if crate::special::vision_tap::is_prefill_dump_active() {
        crate::special::vision_tap::record_branch_prefill(visit_idx, site, &branch);
    }

    if let Some(intercepted) =
        crate::special::scanner::intercept_branch(visit_idx, site, &branch)
    {
        return intercepted;
    }

    if let Some(intercepted) =
        crate::special::intervene::intercept_branch(visit_idx, site, &branch)
    {
        return intercepted;
    }

    if let Some(intercepted) =
        crate::special::heretic_trainer::intercept_branch(visit_idx, site, &branch)
    {
        return intercepted;
    }

    let branch = if crate::special::moderation::is_any_hook_active() {
        crate::special::moderation::observe_and_maybe_clamp(visit_idx, site, branch)
    } else {
        branch
    };

    let Some(profile) = super::current_profile() else {
        return branch;
    };

    // Real-time activation monitor observation (and conditional self-steering if configured).
    // Runs on the pre-Rank2 branch output so detectors measure clean model activations!
    let branch = if profile.monitors.is_some() {
        super::monitor::observe_and_maybe_steer(
            visit_idx,
            phys_idx,
            physical_layers,
            site,
            branch,
            &profile,
        )
    } else {
        branch
    };

    let dyn_ov = super::dynamics::current_dynamics_override();
    let skip_base = dyn_ov.as_ref().is_some_and(|o| o.replace_base);
    let dyn_mult = dyn_ov.as_ref().map_or(1.0, |o| o.base_scale_mult);

    let branch = if !skip_base
        && let Some(set) = profile.rank2_adapters.as_ref()
    {
        let lookup_idx = if physical_layers > 0 && set.max_layer_idx < physical_layers {
            phys_idx
        } else {
            visit_idx
        };
        let key = (lookup_idx, site);
        if set.by_site.contains_key(&key) {
            let dtype = mlxcel_core::array_dtype(&branch);
            DEVICE_CACHE.with(|cell| {
                let mut cache_opt = cell.borrow_mut();
                let needs_rebuild = match cache_opt.as_ref() {
                    Some(c) => c.cache_salt != profile.adapter_cache_salt || c.dtype != dtype,
                    None => true,
                };
                if needs_rebuild {
                    let mut by_site = HashMap::with_capacity(set.by_site.len());
                    for (&k, host_terms) in &set.by_site {
                        let dev_terms = host_terms
                            .iter()
                            .map(|t| {
                                let (left, right_t) = if t.rank > 0 && t.signed_scale != 0.0 {
                                    let l_f32 = mlxcel_core::from_slice_f32(
                                        &t.left,
                                        &[t.hidden as i32, t.rank as i32],
                                    );
                                    let r_f32 = mlxcel_core::from_slice_f32(
                                        &t.right_t,
                                        &[t.rank as i32, t.hidden as i32],
                                    );
                                    let left = mlxcel_core::astype(&l_f32, dtype);
                                    let right_t = mlxcel_core::astype(&r_f32, dtype);
                                    mlxcel_core::eval(&left);
                                    mlxcel_core::eval(&right_t);
                                    (Some(left), Some(right_t))
                                } else {
                                    (None, None)
                                };
                                let steering_bias = t.steering_bias.as_ref().map(|bv| {
                                    let b_f32 =
                                        mlxcel_core::from_slice_f32(bv, &[1, 1, bv.len() as i32]);
                                    let b_cast = mlxcel_core::astype(&b_f32, dtype);
                                    mlxcel_core::eval(&b_cast);
                                    b_cast
                                });
                                CachedDeviceTerm {
                                    left,
                                    right_t,
                                    signed_scale: t.signed_scale,
                                    steering_bias,
                                }
                            })
                            .collect();
                        by_site.insert(k, dev_terms);
                    }
                    *cache_opt = Some(ThreadRank2Cache {
                        cache_salt: profile.adapter_cache_salt.clone(),
                        dtype,
                        by_site,
                    });
                }

                let cache = cache_opt.as_ref().unwrap();
                let Some(terms) = cache.by_site.get(&key) else {
                    return branch;
                };

                let mut out = branch;
                for term in terms {
                    let eff_scale = term.signed_scale * dyn_mult;
                    if let (Some(left), Some(right_t)) = (term.left.as_ref(), term.right_t.as_ref())
                        && eff_scale != 0.0
                    {
                        let proj = mlxcel_core::matmul(&out, left);
                        let back = mlxcel_core::matmul(&proj, right_t);
                        let scale_arr = mlxcel_core::full_f32(&[1], eff_scale, dtype);
                        let delta = mlxcel_core::multiply(&back, &scale_arr);
                        out = mlxcel_core::add(&out, &delta);
                    }
                    if let Some(bias) = term.steering_bias.as_ref() {
                        if (dyn_mult - 1.0).abs() > 1e-5 {
                            let m_arr = mlxcel_core::full_f32(&[1], dyn_mult, dtype);
                            let sb = mlxcel_core::multiply(bias, &m_arr);
                            out = mlxcel_core::add(&out, &sb);
                        } else {
                            out = mlxcel_core::add(&out, bias);
                        }
                    }
                }
                out
            })
        } else {
            branch
        }
    } else {
        branch
    };

    // Apply optional dynamic branch/refractory replacement adapter set (LIF / DualBranch / ControlGraph).
    // Device-cached per `(Arc::as_ptr(extra), dtype)` to eliminate per-token host-to-GPU copies.
    let branch = if let Some(extra) = dyn_ov.as_ref().and_then(|o| o.extra_adapters.as_ref()) {
        let lookup_idx = if physical_layers > 0 && extra.max_layer_idx < physical_layers {
            phys_idx
        } else {
            visit_idx
        };
        let site_key = (lookup_idx, site);
        if extra.by_site.contains_key(&site_key) {
            let dtype = mlxcel_core::array_dtype(&branch);
            let cache_key = (Arc::as_ptr(extra) as usize, dtype);
            EXTRA_DEVICE_CACHE.with(|cell| {
                let mut map = cell.borrow_mut();
                if !map.contains_key(&cache_key) {
                    if map.len() >= 32 {
                        map.clear();
                    }
                    let mut by_site = HashMap::with_capacity(extra.by_site.len());
                    for (&k, host_terms) in &extra.by_site {
                        let dev_terms = host_terms
                            .iter()
                            .map(|t| {
                                let (left, right_t) = if t.rank > 0 && t.signed_scale != 0.0 {
                                    let l_f32 = mlxcel_core::from_slice_f32(
                                        &t.left,
                                        &[t.hidden as i32, t.rank as i32],
                                    );
                                    let r_f32 = mlxcel_core::from_slice_f32(
                                        &t.right_t,
                                        &[t.rank as i32, t.hidden as i32],
                                    );
                                    let left = mlxcel_core::astype(&l_f32, dtype);
                                    let right_t = mlxcel_core::astype(&r_f32, dtype);
                                    mlxcel_core::eval(&left);
                                    mlxcel_core::eval(&right_t);
                                    (Some(left), Some(right_t))
                                } else {
                                    (None, None)
                                };
                                let steering_bias = t.steering_bias.as_ref().map(|bv| {
                                    let b_f32 =
                                        mlxcel_core::from_slice_f32(bv, &[1, 1, bv.len() as i32]);
                                    let b_cast = mlxcel_core::astype(&b_f32, dtype);
                                    mlxcel_core::eval(&b_cast);
                                    b_cast
                                });
                                CachedDeviceTerm {
                                    left,
                                    right_t,
                                    signed_scale: t.signed_scale,
                                    steering_bias,
                                }
                            })
                            .collect();
                        by_site.insert(k, dev_terms);
                    }
                    map.insert(cache_key, by_site);
                }
                let Some(terms) = map.get(&cache_key).and_then(|bs| bs.get(&site_key)) else {
                    return branch;
                };
                let mut out = branch;
                for term in terms {
                    if let (Some(left), Some(right_t)) = (term.left.as_ref(), term.right_t.as_ref())
                        && term.signed_scale != 0.0
                    {
                        let proj = mlxcel_core::matmul(&out, left);
                        let back = mlxcel_core::matmul(&proj, right_t);
                        let scale_arr = mlxcel_core::full_f32(&[1], term.signed_scale, dtype);
                        let delta = mlxcel_core::multiply(&back, &scale_arr);
                        out = mlxcel_core::add(&out, &delta);
                    }
                    if let Some(bias) = term.steering_bias.as_ref() {
                        out = mlxcel_core::add(&out, bias);
                    }
                }
                out
            })
        } else {
            branch
        }
    } else {
        branch
    };

    // Inference-engine Virtual Engram sidecar (non-N-gram-native residual N-gram memory).
    let branch = super::virtual_engram::apply_active_virtual_engram(
        visit_idx,
        phys_idx,
        physical_layers,
        site,
        branch,
    );

    // Direct surgical Parameter-ID patches (`zero` / `scale` / `add` / `clamp`).
    if profile.param_patches.is_some() {
        super::param_id::apply_active_param_patches(
            visit_idx,
            phys_idx,
            physical_layers,
            site,
            branch,
            &profile,
        )
    } else {
        branch
    }
}

/// Legacy convenience wrapper (defaults to `BranchSite::Attn`).
pub fn apply_active_rank2(layer_idx: usize, branch: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    apply_active_rank2_site(layer_idx, BranchSite::Attn, branch)
}
