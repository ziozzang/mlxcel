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

/// One low-rank term stored in host f32 (`Send + Sync`, tiny ~8 KiB/layer).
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
}

/// Collection of mingled Rank-2 diff adapters for one virtual model profile.
#[derive(Debug, Clone)]
pub struct Rank2AdapterSet {
    pub by_layer: HashMap<usize, Vec<Rank2LayerHostTerm>>,
    pub adapter_count: usize,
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

impl Rank2AdapterSet {
    /// Load and mingle one or more `.safetensors` Rank-2 adapters with their
    /// per-adapter `alpha` mixing scales.
    pub fn load_mingled(bindings: &[(PathBuf, f32)]) -> Result<Arc<Self>> {
        let mut by_layer: HashMap<usize, Vec<Rank2LayerHostTerm>> = HashMap::new();
        let mut loaded_count = 0usize;

        for (path, alpha) in bindings {
            if !alpha.is_finite() || *alpha == 0.0 {
                continue;
            }
            let bytes = std::fs::read(path)
                .with_context(|| format!("failed to read rank2 adapter {}", path.display()))?;
            let st = SafeTensors::deserialize(&bytes)
                .with_context(|| format!("failed to parse safetensors {}", path.display()))?;

            // Discover all layer indices from `layers.{L}.B`
            let mut layer_ids: Vec<usize> = st
                .names()
                .into_iter()
                .filter_map(|name| {
                    let rest = name.strip_prefix("layers.")?;
                    let (idx_str, suffix) = rest.split_once('.')?;
                    (suffix == "B").then(|| idx_str.parse::<usize>().ok())?
                })
                .collect();
            layer_ids.sort_unstable();
            layer_ids.dedup();

            for layer_idx in layer_ids {
                let b_view = st.tensor(&format!("layers.{layer_idx}.B"))?;
                let shape = b_view.shape();
                if shape.len() != 2 {
                    bail!(
                        "rank2 adapter {} layers.{layer_idx}.B has non-2D shape {shape:?}",
                        path.display()
                    );
                }
                let (hidden, rank) = (shape[0], shape[1]);
                let b_vec = tensor_to_f32(&b_view)?;
                let b_t = transpose_2d(&b_vec, hidden, rank);

                let s_val = match st.tensor(&format!("layers.{layer_idx}.s")) {
                    Ok(sv) => tensor_to_f32(&sv)?.first().copied().unwrap_or(1.0),
                    Err(_) => 1.0,
                };

                // Optional asymmetric `layers.{L}.A` -> additive low-rank `y + (alpha*s)*((y @ A) @ B^T)`.
                // Standard orthogonal diff (only `B` + `s`) -> `y - (alpha*s)*((y @ B) @ B^T)`.
                let (left, signed_scale) = match st.tensor(&format!("layers.{layer_idx}.A")) {
                    Ok(a_view) => {
                        let a_vec = tensor_to_f32(&a_view)?;
                        (a_vec, *alpha * s_val)
                    }
                    Err(_) => (b_vec, -(*alpha * s_val)),
                };

                by_layer.entry(layer_idx).or_default().push(Rank2LayerHostTerm {
                    left,
                    right_t: b_t,
                    hidden,
                    rank,
                    signed_scale,
                });
            }
            loaded_count += 1;
        }

        Ok(Arc::new(Self {
            by_layer,
            adapter_count: loaded_count,
        }))
    }
}

struct CachedDeviceTerm {
    left: UniquePtr<MlxArray>,
    right_t: UniquePtr<MlxArray>,
    signed_scale: f32,
}

struct ThreadRank2Cache {
    cache_salt: Option<String>,
    dtype: i32,
    layers: HashMap<usize, Vec<CachedDeviceTerm>>,
}

thread_local! {
    static DEVICE_CACHE: RefCell<Option<ThreadRank2Cache>> = const { RefCell::new(None) };
}

/// Apply all mingled Rank-2 output-projection diff terms bound to the active
/// profile on `layer_idx`.
///
/// Fast path: when no active profile or no terms exist for `layer_idx`,
/// returns `branch` untouched with zero GPU operations.
pub fn apply_active_rank2(layer_idx: usize, branch: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    let Some(profile) = super::current_profile() else {
        return branch;
    };
    let Some(set) = profile.rank2_adapters.as_ref() else {
        return branch;
    };
    if !set.by_layer.contains_key(&layer_idx) {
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
            let mut layers = HashMap::with_capacity(set.by_layer.len());
            for (&lid, host_terms) in &set.by_layer {
                let dev_terms = host_terms
                    .iter()
                    .map(|t| {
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
                        CachedDeviceTerm {
                            left,
                            right_t,
                            signed_scale: t.signed_scale,
                        }
                    })
                    .collect();
                layers.insert(lid, dev_terms);
            }
            *cache_opt = Some(ThreadRank2Cache {
                cache_salt: profile.adapter_cache_salt.clone(),
                dtype,
                layers,
            });
        }

        let cache = cache_opt.as_ref().unwrap();
        let Some(terms) = cache.layers.get(&layer_idx) else {
            return branch;
        };

        let mut out = branch;
        for term in terms {
            let proj = mlxcel_core::matmul(&out, &term.left);
            let back = mlxcel_core::matmul(&proj, &term.right_t);
            let scale_arr = mlxcel_core::full_f32(&[1], term.signed_scale, dtype);
            let delta = mlxcel_core::multiply(&back, &scale_arr);
            out = mlxcel_core::add(&out, &delta);
        }
        out
    })
}
