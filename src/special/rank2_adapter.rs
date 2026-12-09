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
use std::path::PathBuf;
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

fn load_term_with_prefix(
    st: &SafeTensors<'_>,
    path: &std::path::Path,
    prefix: &str,
    alpha: f32,
) -> Result<Option<Rank2LayerHostTerm>> {
    let b_key = format!("{prefix}.B");
    let bias_key = format!("{prefix}.bias");
    let has_b = st.tensor(&b_key).is_ok();
    let has_bias = st.tensor(&bias_key).is_ok();
    if !has_b && !has_bias {
        return Ok(None);
    }

    let steering_bias = if has_bias {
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

        Ok(Some(Rank2LayerHostTerm {
            left,
            right_t: b_t,
            hidden,
            rank,
            signed_scale,
            steering_bias,
        }))
    } else {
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
    }
}

impl Rank2AdapterSet {
    /// Load and mingle one or more `.safetensors` Rank-2 / Heretic adapters with their
    /// per-adapter `alpha` mixing scales.
    ///
    /// Supports both site-specific keys (`layers.{L}.attn.{B,s,A,bias}`,
    /// `layers.{L}.mlp.{B,s,A,bias}`) and legacy shared keys (`layers.{L}.{B,s,A,bias}`).
    pub fn load_mingled(bindings: &[(PathBuf, f32)]) -> Result<Arc<Self>> {
        let mut by_site: HashMap<(usize, BranchSite), Vec<Rank2LayerHostTerm>> = HashMap::new();
        let mut loaded_count = 0usize;

        for (path, alpha) in bindings {
            if !alpha.is_finite() || *alpha == 0.0 {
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
                let attn_prefix = format!("layers.{layer_idx}.attn");
                let mlp_prefix = format!("layers.{layer_idx}.mlp");
                let shared_prefix = format!("layers.{layer_idx}");

                let attn_term = load_term_with_prefix(&st, path, &attn_prefix, *alpha)?;
                let mlp_term = load_term_with_prefix(&st, path, &mlp_prefix, *alpha)?;
                let shared_term = load_term_with_prefix(&st, path, &shared_prefix, *alpha)?;

                if let Some(t) = attn_term {
                    by_site.entry((layer_idx, BranchSite::Attn)).or_default().push(t);
                } else if let Some(t) = shared_term.clone() {
                    by_site.entry((layer_idx, BranchSite::Attn)).or_default().push(t);
                }

                if let Some(t) = mlp_term {
                    by_site.entry((layer_idx, BranchSite::Mlp)).or_default().push(t);
                } else if let Some(t) = shared_term {
                    by_site.entry((layer_idx, BranchSite::Mlp)).or_default().push(t);
                }
            }
            loaded_count += 1;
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
}

thread_local! {
    static DEVICE_CACHE: RefCell<Option<ThreadRank2Cache>> = const { RefCell::new(None) };
    static CURRENT_LAYER_VISIT: std::cell::Cell<Option<LayerVisitContext>> = const { std::cell::Cell::new(None) };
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

/// Bind `(visit_idx, phys_idx, physical_layers)` for a looped layer pass.
///
/// - During Heretic contrast training, taps and trial overrides key on `visit_idx`
///   so looped passes learn distinct per-pass directions and scales.
/// - During serving, adapters trained on an unlooped model (`max_layer_idx < physical_layers`)
///   automatically resolve via `phys_idx`, while adapters trained on a looped schedule
///   (`max_layer_idx >= physical_layers`) resolve via `visit_idx`.
#[inline]
pub fn enter_layer_visit(
    visit_idx: usize,
    phys_idx: usize,
    physical_layers: usize,
) -> LayerScopeGuard {
    let prev = CURRENT_LAYER_VISIT.with(|c| {
        c.replace(Some(LayerVisitContext {
            visit_idx,
            phys_idx,
            physical_layers,
        }))
    });
    LayerScopeGuard { prev }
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
    if let Some(intercepted) =
        crate::special::heretic_trainer::intercept_branch(visit_idx, site, &branch)
    {
        return intercepted;
    }

    let Some(profile) = super::current_profile() else {
        return branch;
    };
    let Some(set) = profile.rank2_adapters.as_ref() else {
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
                            let b_f32 = mlxcel_core::from_slice_f32(bv, &[1, 1, bv.len() as i32]);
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
}

/// Legacy convenience wrapper (defaults to `BranchSite::Attn`).
pub fn apply_active_rank2(layer_idx: usize, branch: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    apply_active_rank2_site(layer_idx, BranchSite::Attn, branch)
}
