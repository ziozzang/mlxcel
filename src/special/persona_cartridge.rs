// Copyright 2025-2026 Lablup Inc. / Special Qwen4 Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Lightweight `Persona Cartridge` (~130 KiB `.safetensors`):
//! 1. `h_last` 0-token Scope/Jailbreak linear gate (`W_scope [3, H]`, `b_scope [3]`):
//!    Evaluated once at the end of prefill (`seq_len > 1`); class `0 = IN_SCOPE`,
//!    `1 = OOS`, `2 = JAILBREAK`. Non-zero classes trigger an immediate 0-token
//!    safe refusal before a single model token is decoded.
//! 2. Mid-layer CAA residual steering (`L16, L20, L24, L28, L32`, `[hc_count * H]`):
//!    Adds `gamma * v_L` to the hyper-connection residual stream during forward.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use safetensors::{Dtype, SafeTensors};

#[derive(Debug, Clone)]
pub struct PersonaCartridge {
    pub hidden_size: usize,
    pub num_classes: usize,
    /// Flattened `[num_classes, hidden_size]` scope classifier weights.
    pub w_scope: Vec<f32>,
    /// `[num_classes]` scope classifier bias.
    pub b_scope: Vec<f32>,
    /// Per-layer CAA steering vectors (`layer_idx -> Vec<f32>` of len `hc_count * hidden_size`).
    pub caa_by_layer: HashMap<usize, Vec<f32>>,
    pub gamma: f32,
    pub refusal_text: String,
}

fn view_to_f32(view: &safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>> {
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
        other => bail!("unsupported persona cartridge dtype {other:?}"),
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

impl PersonaCartridge {
    pub fn load(path: &Path, gamma: f32, refusal_text: String) -> Result<Arc<Self>> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read persona cartridge {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("failed to parse persona safetensors {}", path.display()))?;

        let w_view = st.tensor("W_scope")?;
        let w_shape = w_view.shape();
        if w_shape.len() != 2 {
            bail!("persona W_scope must be 2D, got {w_shape:?}");
        }
        let (num_classes, hidden_size) = (w_shape[0], w_shape[1]);
        let w_scope = view_to_f32(&w_view)?;
        let b_scope = view_to_f32(&st.tensor("b_scope")?)?;

        let mut caa_by_layer = HashMap::new();
        for name in st.names() {
            let layer_str = name
                .strip_prefix("caa.L")
                .or_else(|| name.strip_prefix('L'));
            if let Some(s) = layer_str
                && let Ok(lid) = s.parse::<usize>()
            {
                let vec = view_to_f32(&st.tensor(name)?)?;
                caa_by_layer.insert(lid, vec);
            }
        }

        Ok(Arc::new(Self {
            hidden_size,
            num_classes,
            w_scope,
            b_scope,
            caa_by_layer,
            gamma,
            refusal_text,
        }))
    }

    /// Classify `h_last` (`[hidden_size]`). Returns `(predicted_class, logits)`.
    pub fn classify_h_last(&self, h: &[f32]) -> (usize, Vec<f32>) {
        let dim = self.hidden_size.min(h.len());
        let mut logits = Vec::with_capacity(self.num_classes);
        let mut best_cls = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for c in 0..self.num_classes {
            let row = &self.w_scope[c * self.hidden_size..c * self.hidden_size + dim];
            let mut sum = self.b_scope.get(c).copied().unwrap_or(0.0);
            for i in 0..dim {
                sum += row[i] * h[i];
            }
            logits.push(sum);
            if sum > best_val {
                best_val = sum;
                best_cls = c;
            }
        }
        (best_cls, logits)
    }
}

struct ThreadCaaCache {
    cache_salt: Option<String>,
    dtype: i32,
    vectors: HashMap<usize, UniquePtr<MlxArray>>,
}

thread_local! {
    static CAA_CACHE: RefCell<Option<ThreadCaaCache>> = const { RefCell::new(None) };
    static PENDING_REFUSAL: RefCell<Option<(usize, String)>> = const { RefCell::new(None) };
}

pub fn clear_pending_refusal() {
    PENDING_REFUSAL.with(|cell| *cell.borrow_mut() = None);
}

pub fn take_pending_refusal() -> Option<(usize, String)> {
    PENDING_REFUSAL.with(|cell| cell.borrow_mut().take())
}

/// Apply mid-layer CAA residual steering `streams += gamma * v_L` on trunk layers.
pub fn apply_active_persona_caa(
    layer_idx: usize,
    streams: UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    let Some(profile) = super::current_profile() else {
        return streams;
    };
    let Some(cart) = profile.persona_cartridge.as_ref() else {
        return streams;
    };
    if cart.gamma == 0.0 || !cart.caa_by_layer.contains_key(&layer_idx) {
        return streams;
    }

    let arr_dtype = mlxcel_core::array_dtype(&streams);
    CAA_CACHE.with(|cell| {
        let mut cache_opt = cell.borrow_mut();
        let needs_rebuild = match cache_opt.as_ref() {
            Some(c) => c.cache_salt != profile.adapter_cache_salt || c.dtype != arr_dtype,
            None => true,
        };
        if needs_rebuild {
            let mut vectors = HashMap::with_capacity(cart.caa_by_layer.len());
            for (&lid, host_vec) in &cart.caa_by_layer {
                let scaled: Vec<f32> = host_vec.iter().map(|v| v * cart.gamma).collect();
                let f32_arr = mlxcel_core::from_slice_f32(&scaled, &[1, 1, scaled.len() as i32]);
                let cast = mlxcel_core::astype(&f32_arr, arr_dtype);
                mlxcel_core::eval(&cast);
                vectors.insert(lid, cast);
            }
            *cache_opt = Some(ThreadCaaCache {
                cache_salt: profile.adapter_cache_salt.clone(),
                dtype: arr_dtype,
                vectors,
            });
        }
        if let Some(vec_arr) = cache_opt.as_ref().and_then(|c| c.vectors.get(&layer_idx)) {
            mlxcel_core::add(&streams, vec_arr)
        } else {
            streams
        }
    })
}

/// Evaluate the 0-token `h_last` Scope/Jailbreak gate on the final collapsed
/// hidden state `[B, L, hidden]` during prefill (`L > 1`).
pub fn evaluate_active_persona_gate(hidden: &MlxArray) {
    let Some(profile) = super::current_profile() else {
        return;
    };
    let Some(cart) = profile.persona_cartridge.as_ref() else {
        return;
    };
    let shape = mlxcel_core::array_shape(hidden);
    if shape.len() != 3 || shape[0] < 1 || shape[1] <= 1 {
        return;
    }
    let last_pos = shape[1] - 1;
    let dim = shape[2];
    let last_slice = mlxcel_core::slice(hidden, &[0, last_pos, 0], &[1, shape[1], dim]);
    let f32_arr = mlxcel_core::contiguous(&mlxcel_core::astype(&last_slice, dtype::FLOAT32), false);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    if raw.len() < (dim as usize) * 4 {
        return;
    }
    let h_last: Vec<f32> = raw
        .chunks_exact(4)
        .take(dim as usize)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (cls, logits) = cart.classify_h_last(&h_last);
    tracing::info!(
        profile = %profile.name,
        scope_class = cls,
        logits = ?logits,
        "persona cartridge h_last scope gate evaluated"
    );
    if cls != 0 {
        PENDING_REFUSAL.with(|cell| {
            *cell.borrow_mut() = Some((cls, cart.refusal_text.clone()));
        });
    } else {
        clear_pending_refusal();
    }
}
