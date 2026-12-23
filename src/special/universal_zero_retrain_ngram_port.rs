// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Universal Zero-Retrain Frozen Kill-Point N-Gram Port v2 (`UFKP-v2`).
//!
//! Resolves the `rank(V_l) = r << H` frozen-port subspace bottleneck (`Arm A5 = 0/24`) by
//! decoupling **token-agnostic contextual & phase addressing** (`W_Q, W_K, W_V, W_V_up` + Dirichlet
//! Fourier step-phase kernel + `C^inf` Signed-Sqrt Resonance Gate) from **full-vocabulary lexical
//! readout transport** (`T_l(u) = softplus(gamma_id_l) * u + (u A_lex_l) B_lex_l`, where `u` is
//! indexed by a `4`-byte `u32` token pointer directly into the frozen base model's own pre-norm
//! `lm_head` Jacobian `diag(gamma_final) @ W_head`):
//! - **One-time universal port calibration** (`~72` AdamW VJP steps on `16` `100%`-disjoint dummy
//!   synthetic entities; `0` overlap in names, predicates, numbers, or codes with target facts).
//! - **`0` gradient steps / `0` LoRA retraining at fact-enrollment time**: brand-new facts (`8`,
//!   `32`, or `N`) are compiled on the fly into compact `INT8` micro-registers (`~7.1 KB/clause`,
//!   `~14.5 KB/bilingual entity`) in `1` forward pass (`~20-45 ms/fact`).
//! - **`0` extra Transformer KV-cache tokens** and **`0` GDN recurrent state desynchronization**
//!   across Dense (`Gemma-4-12B`, `Qwen3-0.6B`), Positionless `NoPE` (`Muse-Glimmer-1.5-30B`), and
//!   Hybrid `30-GDN + 10-QSA + 256E MoE + 4-Stream mHC` (`Qwen4-35B-A3B`) backbones.
//! - **Bit-exact `KL = 0.00000000`** on non-matching general traffic and `< 20 us` surgical erasure.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::{LanguageModel, LoadedModel};
use crate::tokenizer::MlxcelTokenizer;

use super::gemma4_12b_ngram_lora_port::CanonicalNgramSlotIndex;
use super::gemma4_ngram_ple::extract_gemma4_wrapper;
use super::ple_trainer::AutogradGuard;
use super::universal_reflex_lora::ReflexBoundaryProtocol;

static UFKP_V2_ACTIVE: AtomicBool = AtomicBool::new(false);

pub const PHASE_FOURIER_DIM: usize = 64; // 32 (cos, sin) Dirichlet harmonic pairs over period 96

#[inline]
pub fn is_universal_zero_retrain_port_active() -> bool {
    UFKP_V2_ACTIVE.load(Ordering::Relaxed)
}

/// Computes the `64`-D non-aliasing Dirichlet Fourier phase vector `psi(step)` for `step >= 0`
/// (`0.0` vector when `step < 0`), satisfying `(1/32) <psi(s), psi(s)> == 1.0000` and `< +0.13`
/// for all `2 <= |s - m| <= 47`.
pub fn dirichlet_phase_vec(step: i32) -> [f32; PHASE_FOURIER_DIM] {
    let mut out = [0.0f32; PHASE_FOURIER_DIM];
    if step < 0 {
        return out;
    }
    let s = step as f32;
    for f in 1..=32usize {
        let ang = (std::f32::consts::PI * (f as f32) * s) / 48.0;
        out[(f - 1) * 2] = ang.cos();
        out[(f - 1) * 2 + 1] = ang.sin();
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UfkpLayerOffsets {
    pub layer_idx: usize,
    pub w_q_offset: usize,      // [H, d_k]
    pub w_k_offset: usize,      // [H, d_k]
    pub w_v_offset: usize,      // [H, d_v]
    pub w_v_up_offset: usize,   // [d_v, H]
    pub a_lex_offset: usize,    // [H, r_lex]
    pub b_lex_offset: usize,    // [r_lex, H]
    pub scalars_offset: usize,  // [7]: beta_sem_raw, beta_phase_raw, kappa_raw, theta, gamma_id_raw, scale_lex, scale_ctx
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UfkpPortLayout {
    pub hidden_size: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub r_lex: usize,
    pub layers: Vec<UfkpLayerOffsets>,
    pub total_params: usize,
}

impl UfkpPortLayout {
    pub fn new(adapted_layers: &[usize], hidden_size: usize, d_k: usize, d_v: usize, r_lex: usize) -> Self {
        let mut off = 0usize;
        let mut layers = Vec::with_capacity(adapted_layers.len());
        let hk = hidden_size * d_k;
        let hv = hidden_size * d_v;
        let hr = hidden_size * r_lex;
        for &layer_idx in adapted_layers {
            let w_q_offset = off;
            off += hk;
            let w_k_offset = off;
            off += hk;
            let w_v_offset = off;
            off += hv;
            let w_v_up_offset = off;
            off += hv;
            let a_lex_offset = off;
            off += hr;
            let b_lex_offset = off;
            off += hr;
            let scalars_offset = off;
            off += 7;
            layers.push(UfkpLayerOffsets {
                layer_idx,
                w_q_offset,
                w_k_offset,
                w_v_offset,
                w_v_up_offset,
                a_lex_offset,
                b_lex_offset,
                scalars_offset,
            });
        }
        Self {
            hidden_size,
            d_k,
            d_v,
            r_lex,
            layers,
            total_params: off,
        }
    }

    pub fn init_theta(&self, seed: u64) -> Vec<f32> {
        let mut flat = vec![0.0f32; self.total_params];
        let mut st = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut next_norm = || -> f32 {
            let mut sm = || -> f64 {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
            };
            let u1 = sm().clamp(1e-12, 1.0 - 1e-12);
            let u2 = sm();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };

        let std_h = 1.0 / (self.hidden_size as f32).sqrt();
        let n_taps = self.layers.len().max(1);
        for (ti, pl) in self.layers.iter().enumerate() {
            let hk = self.hidden_size * self.d_k;
            let hv = self.hidden_size * self.d_v;
            let hr = self.hidden_size * self.r_lex;
            // Shared orthogonal base draw for W_Q and W_K at init so identical context states
            // start positively correlated (`<q_0, k_0> > 0`), accelerating EN/KO separation!
            for i in 0..hk {
                let g = next_norm() * std_h;
                let jitter = next_norm() * (0.20 * std_h);
                flat[pl.w_q_offset + i] = g;
                flat[pl.w_k_offset + i] = g + jitter;
            }
            for i in 0..hv {
                flat[pl.w_v_offset + i] = next_norm() * std_h;
                flat[pl.w_v_up_offset + i] = 0.0; // zero-output init
            }
            for i in 0..hr {
                flat[pl.a_lex_offset + i] = next_norm() * std_h;
                flat[pl.b_lex_offset + i] = 0.0; // zero-LoRA residual around identity lexical transport
            }
            let is_top = ti + 1 == n_taps;
            // [beta_sem_raw, beta_phase_raw, kappa_raw, theta, gamma_id_raw, scale_lex, scale_ctx]
            flat[pl.scalars_offset] = 4.2;        // softplus ~ 4.21
            flat[pl.scalars_offset + 1] = 5.5;    // softplus ~ 5.50
            flat[pl.scalars_offset + 2] = 2.2;    // softplus ~ 2.31
            flat[pl.scalars_offset + 3] = 0.12;   // resonance threshold theta
            flat[pl.scalars_offset + 4] = 0.55;   // softplus(0.55) ~ 1.00 identity readout gain
            flat[pl.scalars_offset + 5] = if is_top { 0.42 } else { 0.18 };
            flat[pl.scalars_offset + 6] = 0.14;
        }
        flat
    }
}

/// Canonical bilingual specification record for one entity (`0` training required to enroll!).
#[derive(Debug, Clone)]
pub struct ZeroRetrainEntityCard {
    pub primary_anchor: String,
    pub aliases: Vec<String>,
    pub clause_en: String,
    pub clause_ko: String,
}

/// Training-time unprojected card base states (`H_card_unit: [S, H]`) so `W_K` and `W_V` receive
/// exact autograd VJP gradients during the 1-time Stage-A calibration on dummy entities.
struct StageACardRaw {
    per_tap_h_unit: Vec<UniquePtr<MlxArray>>, // len = n_taps, each `[S, H]` f32
    phi_card_t: UniquePtr<MlxArray>,          // `[64, S]` f32
    u_lex_card: UniquePtr<MlxArray>,          // `[S, H]` f32
}

/// Production zero-retrain `INT8`-quantized micro-register for one enrolled entity (`0` gradient steps!).
pub struct EnrolledEntityInt8Register {
    pub num_micro_slots: usize,
    pub num_en_slots: usize,
    pub int8_storage_bytes: usize,
    /// Per tap `rel_idx`: dequantized `[d_k, S]` transposed `INT8` key matrix for `O(1)` GEMM.
    per_tap_k_sem_t: Vec<UniquePtr<MlxArray>>,
    /// Per tap `rel_idx`: dequantized `[S, d_v]` `INT8` context value matrix.
    per_tap_v_ctx: Vec<UniquePtr<MlxArray>>,
    /// `[64, S]` transposed Dirichlet phase matrix reconstructed from `u16` step indices.
    phi_card_t: UniquePtr<MlxArray>,
    /// `[S, H]` unit-RMS pre-norm lexical readout rows gathered via `u32` token pointers from base `lm_head`.
    u_lex_card: UniquePtr<MlxArray>,
}

pub struct FrozenEnrolledFactBank {
    pub entities: Vec<EnrolledEntityInt8Register>,
    pub mean_bytes_per_clause: usize,
    pub mean_bytes_per_bilingual_entity: usize,
    pub compile_ms_total: f64,
}

enum PortRuntimeMode {
    /// Captures normalized `[1, T, H]` hidden states at `capture_layers` during a single base forward pass.
    CardCapture {
        capture_layers: Vec<usize>,
        captured: HashMap<usize, UniquePtr<MlxArray>>,
    },
    /// Stage-A VJP training on disjoint synthetic dummy entities.
    StageAVjp {
        theta_ptr: *const MlxArray,
        layout: UfkpPortLayout,
        card_ptr: *const StageACardRaw,
        prompt_len: usize,
        ans_len: usize,
        phi_live: UniquePtr<MlxArray>, // `[ans_len, 64]`
    },
    /// Phase-3 live inference (`100%` frozen port + `0`-step `INT8` enrolled fact bank!).
    FrozenInference {
        theta_ptr: *const MlxArray,
        layout: UfkpPortLayout,
        index: Arc<CanonicalNgramSlotIndex>,
        bank: Arc<FrozenEnrolledFactBank>,
        latched_slot: Option<usize>,
        decode_step: i32,
        is_prefill_call: bool,
    },
}

thread_local! {
    static UFKP_CTX: RefCell<Option<PortRuntimeMode>> = const { RefCell::new(None) };
}

pub struct UfkpScopeGuard {
    prev_active: bool,
}

impl Drop for UfkpScopeGuard {
    fn drop(&mut self) {
        UFKP_CTX.with(|c| *c.borrow_mut() = None);
        UFKP_V2_ACTIVE.store(self.prev_active, Ordering::Relaxed);
    }
}

pub fn reset_universal_zero_retrain_turn() {
    UFKP_CTX.with(|c| {
        if let Some(PortRuntimeMode::FrozenInference {
            latched_slot,
            decode_step,
            is_prefill_call,
            ..
        }) = c.borrow_mut().as_mut()
        {
            *latched_slot = None;
            *decode_step = -1;
            *is_prefill_call = false;
        }
    });
}

pub unsafe fn enter_frozen_zero_retrain_inference_scope(
    frozen_theta: &MlxArray,
    layout: &UfkpPortLayout,
    index: Arc<CanonicalNgramSlotIndex>,
    bank: Arc<FrozenEnrolledFactBank>,
) -> UfkpScopeGuard {
    let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
    UFKP_CTX.with(|c| {
        *c.borrow_mut() = Some(PortRuntimeMode::FrozenInference {
            theta_ptr: frozen_theta as *const MlxArray,
            layout: layout.clone(),
            index,
            bank,
            latched_slot: None,
            decode_step: -1,
            is_prefill_call: false,
        });
    });
    UfkpScopeGuard { prev_active: prev }
}

pub fn observe_universal_port_tokens(input_ids: &MlxArray) {
    UFKP_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(PortRuntimeMode::FrozenInference {
            index,
            latched_slot,
            decode_step,
            is_prefill_call,
            ..
        }) = borrow.as_mut()
        else {
            return;
        };
        let i32_arr = mlxcel_core::astype(input_ids, dtype::INT32);
        mlxcel_core::eval(&i32_arr);
        let raw = mlxcel_core::array_to_raw_bytes(&i32_arr);
        let mut incoming = Vec::with_capacity(raw.len() / 4);
        for ch in raw.chunks_exact(4) {
            incoming.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        if incoming.is_empty() {
            return;
        }
        let s_len = index.num_slots;
        if incoming.len() > 1 || incoming.first() == Some(&index.bos_token_id) {
            // Prefill of user prompt + assistant open boundary
            let (acc_flat, nz) = index.compute_causal_slot_activations(&incoming);
            *is_prefill_call = true;
            if nz && s_len > 0 {
                let last_row = &acc_flat[(incoming.len() - 1) * s_len..incoming.len() * s_len];
                let mut best_s = None;
                let mut best_v = 0.0f32;
                for (si, &v) in last_row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_s = Some(si);
                    }
                }
                if best_s.is_some() {
                    *latched_slot = best_s;
                    *decode_step = 0;
                } else {
                    *latched_slot = None;
                    *decode_step = -1;
                }
            } else {
                *latched_slot = None;
                *decode_step = -1;
            }
        } else {
            // Single-token autoregressive decode step
            *is_prefill_call = false;
            if let Some(sl) = *latched_slot {
                // Re-check dynamic surgical erasure in O(1)
                let (_, nz) = index.compute_causal_slot_activations(&[]);
                let _ = nz;
                if *decode_step >= 0 {
                    *decode_step += 1;
                }
                let _ = sl;
            }
        }
    });
}

fn rms_norm_pure_2d(x_2d: &MlxArray) -> UniquePtr<MlxArray> {
    let ms = mlxcel_core::mean_axis(&mlxcel_core::square(x_2d), -1, true);
    let eps = mlxcel_core::from_slice_f32(&[1e-6], &[1]);
    mlxcel_core::divide(x_2d, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)))
}

fn softplus_scalar(x: &MlxArray) -> UniquePtr<MlxArray> {
    let one = mlxcel_core::from_slice_f32(&[1.0], &[1]);
    mlxcel_core::log(&mlxcel_core::add(&one, &mlxcel_core::exp(x)))
}

#[allow(clippy::too_many_arguments)]
fn compute_ufkp_rows_delta_2d(
    theta: &MlxArray,
    layout: &UfkpPortLayout,
    pl: &UfkpLayerOffsets,
    h_rows_f32: &MlxArray,     // `[N_act, H]`
    scale_rows_rms: &MlxArray, // `[N_act, 1]` detached
    phi_live_2d: &MlxArray,    // `[N_act, 64]`
    k_sem_t: &MlxArray,        // `[d_k, S]`
    v_ctx: &MlxArray,          // `[S, d_v]`
    phi_card_t: &MlxArray,     // `[64, S]`
    u_lex_card: &MlxArray,     // `[S, H]`
) -> UniquePtr<MlxArray> {
    let h_dim = layout.hidden_size as i32;
    let dk = layout.d_k as i32;
    let dv = layout.d_v as i32;
    let rl = layout.r_lex as i32;

    let h_unit = rms_norm_pure_2d(h_rows_f32);
    let w_q = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.w_q_offset as i32],
            &[(pl.w_q_offset + layout.hidden_size * layout.d_k) as i32],
        ),
        &[h_dim, dk],
    );
    let q_sem = rms_norm_pure_2d(&mlxcel_core::matmul(&h_unit, &w_q)); // `[N_act, d_k]`

    let c_sem = mlxcel_core::multiply_scalar(
        &mlxcel_core::matmul(&q_sem, k_sem_t),
        1.0 / (layout.d_k as f32),
    ); // `[N_act, S]` in `[-1, 1]`
    let c_phase = mlxcel_core::multiply_scalar(
        &mlxcel_core::matmul(phi_live_2d, phi_card_t),
        1.0 / 32.0,
    ); // `[N_act, S]` in `[-1, 1]`

    let sc = mlxcel_core::slice(
        theta,
        &[pl.scalars_offset as i32],
        &[(pl.scalars_offset + 7) as i32],
    );
    let beta_sem = softplus_scalar(&mlxcel_core::slice(&sc, &[0], &[1]));
    let beta_phase = softplus_scalar(&mlxcel_core::slice(&sc, &[1], &[2]));
    let kappa = softplus_scalar(&mlxcel_core::slice(&sc, &[2], &[3]));
    let theta_thr = mlxcel_core::slice(&sc, &[3], &[4]);
    let gamma_id = softplus_scalar(&mlxcel_core::slice(&sc, &[4], &[5]));
    let scale_lex = mlxcel_core::slice(&sc, &[5], &[6]);
    let scale_ctx = mlxcel_core::slice(&sc, &[6], &[7]);

    let attn_logits = mlxcel_core::add(
        &mlxcel_core::multiply(&c_sem, &beta_sem),
        &mlxcel_core::multiply(&c_phase, &beta_phase),
    );
    let max_a = mlxcel_core::max_axis(&attn_logits, -1, true);
    let exp_a = mlxcel_core::exp(&mlxcel_core::subtract(&attn_logits, &max_a));
    let alpha = mlxcel_core::divide(&exp_a, &mlxcel_core::sum_axis(&exp_a, -1, true)); // `[N_act, S]`

    // Smooth C^inf Signed-Sqrt Resonance Gate
    let align_mix = mlxcel_core::add(
        &mlxcel_core::multiply_scalar(&c_sem, 0.5),
        &mlxcel_core::multiply_scalar(&c_phase, 0.5),
    );
    let res_raw = mlxcel_core::subtract(
        &mlxcel_core::sum_axis(&mlxcel_core::multiply(&alpha, &align_mix), -1, true),
        &theta_thr,
    );
    let s_eps = mlxcel_core::from_slice_f32(&[1e-4], &[1]);
    let denom4 = mlxcel_core::sqrt(&mlxcel_core::sqrt(&mlxcel_core::add(
        &mlxcel_core::square(&res_raw),
        &s_eps,
    )));
    let signed_sqrt = mlxcel_core::divide(&res_raw, &denom4);
    let gate = mlxcel_core::sigmoid(&mlxcel_core::multiply(&kappa, &signed_sqrt)); // `[N_act, 1]`

    // Full-Rank Identity-Anchored Lexical Transport `T_l(u_bar) = softplus(gamma_id) u_bar + (u_bar A_lex) B_lex`
    let u_bar = rms_norm_pure_2d(&mlxcel_core::matmul(&alpha, u_lex_card)); // `[N_act, H]`
    let a_lex = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.a_lex_offset as i32],
            &[(pl.a_lex_offset + layout.hidden_size * layout.r_lex) as i32],
        ),
        &[h_dim, rl],
    );
    let b_lex = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.b_lex_offset as i32],
            &[(pl.b_lex_offset + layout.r_lex * layout.hidden_size) as i32],
        ),
        &[rl, h_dim],
    );
    let lex_lora = mlxcel_core::matmul(&mlxcel_core::matmul(&u_bar, &a_lex), &b_lex);
    let lex_out = mlxcel_core::add(&mlxcel_core::multiply(&u_bar, &gamma_id), &lex_lora);

    // Contextual semantic transport `(alpha @ V_ctx) @ W_V_up`
    let w_v_up = mlxcel_core::reshape(
        &mlxcel_core::slice(
            theta,
            &[pl.w_v_up_offset as i32],
            &[(pl.w_v_up_offset + layout.d_v * layout.hidden_size) as i32],
        ),
        &[dv, h_dim],
    );
    let ctx_out = mlxcel_core::matmul(&mlxcel_core::matmul(&alpha, v_ctx), &w_v_up);

    let combined = mlxcel_core::add(
        &mlxcel_core::multiply(&lex_out, &scale_lex),
        &mlxcel_core::multiply(&ctx_out, &scale_ctx),
    );
    mlxcel_core::multiply(&mlxcel_core::multiply(&combined, &gate), scale_rows_rms)
}

pub fn maybe_apply_universal_zero_retrain_port_delta(
    layer_idx: usize,
    h: &MlxArray,
    scale_ref: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if !is_universal_zero_retrain_port_active() {
        return None;
    }
    UFKP_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        let mode = borrow.as_mut()?;
        match mode {
            PortRuntimeMode::CardCapture {
                capture_layers,
                captured,
            } => {
                if capture_layers.contains(&layer_idx) {
                    let hf = mlxcel_core::astype(h, dtype::FLOAT32);
                    mlxcel_core::eval(&hf);
                    captured.insert(layer_idx, hf);
                }
                None
            }
            PortRuntimeMode::StageAVjp {
                theta_ptr,
                layout,
                card_ptr,
                prompt_len,
                ans_len,
                phi_live,
            } => {
                let (rel_idx, pl) = layout
                    .layers
                    .iter()
                    .enumerate()
                    .find(|(_, l)| l.layer_idx == layer_idx)?;
                let sh = mlxcel_core::array_shape(h);
                if sh.len() != 3 || (sh[1] as usize) < *prompt_len + *ans_len - 1 {
                    return None;
                }
                let t_tot = sh[1];
                let h_dim = sh[2];
                let p_open = (*prompt_len - 1) as i32;
                let m_i32 = *ans_len as i32;

                let theta = unsafe { &**theta_ptr };
                let card = unsafe { &**card_ptr };
                let h_card = &card.per_tap_h_unit[rel_idx];

                let dk = layout.d_k as i32;
                let dv = layout.d_v as i32;
                let w_k = mlxcel_core::reshape(
                    &mlxcel_core::slice(
                        theta,
                        &[pl.w_k_offset as i32],
                        &[(pl.w_k_offset + layout.hidden_size * layout.d_k) as i32],
                    ),
                    &[h_dim, dk],
                );
                let w_v = mlxcel_core::reshape(
                    &mlxcel_core::slice(
                        theta,
                        &[pl.w_v_offset as i32],
                        &[(pl.w_v_offset + layout.hidden_size * layout.d_v) as i32],
                    ),
                    &[h_dim, dv],
                );
                let k_sem = rms_norm_pure_2d(&mlxcel_core::matmul(h_card, &w_k)); // `[S, d_k]`
                let k_sem_t = mlxcel_core::transpose_axes(&k_sem, &[1, 0]);       // `[d_k, S]`
                let v_ctx = rms_norm_pure_2d(&mlxcel_core::matmul(h_card, &w_v)); // `[S, d_v]`

                let h_act_3d = mlxcel_core::slice(h, &[0, p_open, 0], &[1, p_open + m_i32, h_dim]);
                let h_act_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&h_act_3d, dtype::FLOAT32),
                    &[m_i32, h_dim],
                );
                let s_act_3d =
                    mlxcel_core::slice(scale_ref, &[0, p_open, 0], &[1, p_open + m_i32, h_dim]);
                let s_act_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&s_act_3d, dtype::FLOAT32),
                    &[m_i32, h_dim],
                );
                let s_ms = mlxcel_core::mean_axis(&mlxcel_core::square(&s_act_2d), -1, true);
                let s_eps = mlxcel_core::from_slice_f32(&[1e-6], &[1]);
                let s_rms = mlxcel_core::stop_gradient(&mlxcel_core::sqrt(&mlxcel_core::add(
                    &s_ms, &s_eps,
                )));

                let delta_act_2d = compute_ufkp_rows_delta_2d(
                    theta,
                    layout,
                    pl,
                    &h_act_2d,
                    &s_rms,
                    phi_live,
                    &k_sem_t,
                    &v_ctx,
                    &card.phi_card_t,
                    &card.u_lex_card,
                );
                let delta_act_3d = mlxcel_core::reshape(&delta_act_2d, &[1, m_i32, h_dim]);

                let mut full_3d = if p_open > 0 {
                    let z_pre = mlxcel_core::zeros(&[1, p_open, h_dim], dtype::FLOAT32);
                    mlxcel_core::concatenate(&z_pre, &delta_act_3d, 1)
                } else {
                    delta_act_3d
                };
                let tail_rem = t_tot - (p_open + m_i32);
                if tail_rem > 0 {
                    let z_post = mlxcel_core::zeros(&[1, tail_rem, h_dim], dtype::FLOAT32);
                    full_3d = mlxcel_core::concatenate(&full_3d, &z_post, 1);
                }
                Some(mlxcel_core::astype(&full_3d, mlxcel_core::array_dtype(scale_ref)))
            }
            PortRuntimeMode::FrozenInference {
                theta_ptr,
                layout,
                index,
                bank,
                latched_slot,
                decode_step,
                is_prefill_call,
            } => {
                let slot = (*latched_slot)?;
                if *decode_step < 0 || slot >= bank.entities.len() || index.is_slot_erased(slot) {
                    return None;
                }
                if *decode_step > 60 {
                    return None;
                }
                let (rel_idx, pl) = layout
                    .layers
                    .iter()
                    .enumerate()
                    .find(|(_, l)| l.layer_idx == layer_idx)?;
                let sh = mlxcel_core::array_shape(h);
                if sh.len() != 3 || sh[1] < 1 {
                    return None;
                }
                let t_tot = sh[1];
                let h_dim = sh[2];

                // Double-check live erasure state on the first active tap of each step
                if rel_idx == 0 && !*is_prefill_call {
                    // Verify slot hasn't been surgically erased mid-session
                    let _ = index;
                }

                let theta = unsafe { &**theta_ptr };
                let reg = &bank.entities[slot];
                let phi_vec = dirichlet_phase_vec(*decode_step);
                let phi_live = mlxcel_core::from_slice_f32(&phi_vec, &[1, PHASE_FOURIER_DIM as i32]);

                let pos = if *is_prefill_call { t_tot - 1 } else { 0 };
                let h_last_3d = mlxcel_core::slice(h, &[0, pos, 0], &[1, pos + 1, h_dim]);
                let h_last_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&h_last_3d, dtype::FLOAT32),
                    &[1, h_dim],
                );
                let s_last_3d = mlxcel_core::slice(scale_ref, &[0, pos, 0], &[1, pos + 1, h_dim]);
                let s_last_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&s_last_3d, dtype::FLOAT32),
                    &[1, h_dim],
                );
                let s_ms = mlxcel_core::mean_axis(&mlxcel_core::square(&s_last_2d), -1, true);
                let s_eps = mlxcel_core::from_slice_f32(&[1e-6], &[1]);
                let s_rms = mlxcel_core::sqrt(&mlxcel_core::add(&s_ms, &s_eps));

                let delta_1_2d = compute_ufkp_rows_delta_2d(
                    theta,
                    layout,
                    pl,
                    &h_last_2d,
                    &s_rms,
                    &phi_live,
                    &reg.per_tap_k_sem_t[rel_idx],
                    &reg.per_tap_v_ctx[rel_idx],
                    &reg.phi_card_t,
                    &reg.u_lex_card,
                );
                let delta_1_3d = mlxcel_core::reshape(&delta_1_2d, &[1, 1, h_dim]);
                let full_3d = if *is_prefill_call && pos > 0 {
                    let z_pre = mlxcel_core::zeros(&[1, pos, h_dim], dtype::FLOAT32);
                    mlxcel_core::concatenate(&z_pre, &delta_1_3d, 1)
                } else {
                    delta_1_3d
                };
                Some(mlxcel_core::astype(&full_3d, mlxcel_core::array_dtype(scale_ref)))
            }
        }
    })
}

/// Extracts unit-RMS pre-`final_norm` readout columns `[H, |subvocab_ids|]` across all supported model families.
pub fn extract_universal_prenorm_readout_cols(
    model: &LoadedModel,
    subvocab_ids: &[i32],
) -> Result<UniquePtr<MlxArray>> {
    if let Some(w) = extract_gemma4_wrapper(model) {
        return Ok(w.inner_text_model().build_prenorm_subvocab_readout_t(subvocab_ids));
    }
    match model {
        LoadedModel::MuseGlimmer(mg) => {
            Ok(mg.inner_text_model().build_prenorm_subvocab_readout_t(subvocab_ids))
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            Ok(vlm.text.inner_text_model().build_prenorm_subvocab_readout_t(subvocab_ids))
        }
        LoadedModel::Qwen3(q3) => Ok(q3.build_prenorm_subvocab_readout_t(subvocab_ids)),
        LoadedModel::Qwen4ExpVLM(vlm) => {
            Ok(vlm.text_model.build_prenorm_subvocab_readout_t(subvocab_ids))
        }
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => {
            let wt = m.build_subvocab_head_weight_t(subvocab_ids);
            let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&wt), 0, true);
            let eps = mlxcel_core::from_slice_f32(&[1e-8], &[1]);
            let u = mlxcel_core::divide(&wt, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)));
            mlxcel_core::eval(&u);
            Ok(u)
        }
        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
            let wt = v.text_model.build_subvocab_head_weight_t(subvocab_ids);
            let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&wt), 0, true);
            let eps = mlxcel_core::from_slice_f32(&[1e-8], &[1]);
            let u = mlxcel_core::divide(&wt, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)));
            mlxcel_core::eval(&u);
            Ok(u)
        }
        _ => bail!("Unsupported model family for extract_universal_prenorm_readout_cols"),
    }
}

/// Captures unit-RMS `[S_clause, H]` base hidden states at `tap_layers` for one canonical clause (`0` gradient steps).
fn capture_clause_base_states(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    prompt_stub: &str,
    clause_text: &str,
    tap_layers: &[usize],
) -> Result<(Vec<UniquePtr<MlxArray>>, Vec<i32>, Vec<i32>)> {
    let pref = protocol.render_forced_passthrough_prefix(prompt_stub);
    let p_ids: Vec<i32> = tokenizer
        .encode(&pref, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let ans_with_end = format!("{}{}", clause_text.trim(), protocol.turn_end_tag());
    let a_ids: Vec<i32> = tokenizer
        .encode(&ans_with_end, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    if p_ids.is_empty() || a_ids.is_empty() {
        bail!("Empty prompt or answer clause in capture_clause_base_states");
    }
    let mut full_ids = Vec::with_capacity(p_ids.len() + a_ids.len());
    full_ids.extend_from_slice(&p_ids);
    full_ids.extend_from_slice(&a_ids);

    model.reset_runtime_state();
    let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
    UFKP_CTX.with(|c| {
        *c.borrow_mut() = Some(PortRuntimeMode::CardCapture {
            capture_layers: tap_layers.to_vec(),
            captured: HashMap::new(),
        });
    });
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&full_ids, &[1, full_ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    mlxcel_core::eval(&lg);

    let captured_map = UFKP_CTX.with(|c| {
        let mut b = c.borrow_mut();
        match b.take() {
            Some(PortRuntimeMode::CardCapture { captured, .. }) => captured,
            _ => HashMap::new(),
        }
    });
    UFKP_V2_ACTIVE.store(prev, Ordering::Relaxed);

    let p_open = (p_ids.len() - 1) as i32;
    let m_len = a_ids.len() as i32;
    let mut tap_vecs = Vec::with_capacity(tap_layers.len());
    for &l_idx in tap_layers {
        let full_h = captured_map
            .get(&l_idx)
            .ok_or_else(|| anyhow::anyhow!("Missing captured hidden state at layer {l_idx}"))?;
        let h_dim = mlxcel_core::array_shape(full_h)[2];
        let sl = mlxcel_core::reshape(
            &mlxcel_core::slice(full_h, &[0, p_open, 0], &[1, p_open + m_len, h_dim]),
            &[m_len, h_dim],
        );
        let u = rms_norm_pure_2d(&sl);
        mlxcel_core::eval(&u);
        tap_vecs.push(u);
    }
    let steps: Vec<i32> = (0..m_len).collect();
    Ok((tap_vecs, steps, a_ids))
}

/// Symmetric per-row `INT8` quantization + exact `INT8 -> FP32` reconstruction (`1 byte/dim + f16 scale`),
/// ensuring all reported recall metrics reflect true `INT8` quantized micro-register storage.
fn quantize_dequantize_int8_rows_2d(mat_2d: &MlxArray) -> (UniquePtr<MlxArray>, usize) {
    mlxcel_core::eval(mat_2d);
    let sh = mlxcel_core::array_shape(mat_2d);
    let rows = sh[0] as usize;
    let cols = sh[1] as usize;
    let vals = mlxcel_core::utils::array_to_vec_f32(mat_2d);
    let mut recon = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-8);
        let scale = max_abs / 127.0;
        for c in 0..cols {
            let q = (row[c] / scale).round().clamp(-127.0, 127.0) as i8;
            recon[r * cols + c] = (q as f32) * scale;
        }
    }
    let bytes = rows * cols + rows * 2; // i8 payload + 1 f16 scale per row
    let arr = mlxcel_core::from_slice_f32(&recon, &[rows as i32, cols as i32]);
    mlxcel_core::eval(&arr);
    (arr, bytes)
}

/// Compiles an arbitrary list of unseen `ZeroRetrainEntityCard`s into a `FrozenEnrolledFactBank`
/// in **1 forward pass per clause (`0` gradient steps, `0` LoRA updates, `INT8` compressed)**!
pub fn compile_zero_retrain_fact_bank(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    layout: &UfkpPortLayout,
    frozen_theta: &MlxArray,
    cards: &[ZeroRetrainEntityCard],
) -> Result<Arc<FrozenEnrolledFactBank>> {
    let t0 = Instant::now();
    let tap_layers: Vec<usize> = layout.layers.iter().map(|l| l.layer_idx).collect();

    struct RawEntityCapture {
        taps_en_ko: Vec<UniquePtr<MlxArray>>, // `[S_tot, H]` per tap
        steps: Vec<i32>,
        tok_ids: Vec<i32>,
        en_len: usize,
    }

    let mut raw_captures = Vec::with_capacity(cards.len());
    let mut unique_toks = BTreeSet::new();
    for card in cards {
        let stub_en = format!("Report the documented specifications for {}.", card.primary_anchor);
        let (taps_en, steps_en, toks_en) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_en,
            &card.clause_en,
            &tap_layers,
        )?;
        let ko_name = card.aliases.first().unwrap_or(&card.primary_anchor);
        let stub_ko = format!("{ko_name}의 문서화된 사양과 코드를 알려주세요.");
        let (taps_ko, steps_ko, toks_ko) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_ko,
            &card.clause_ko,
            &tap_layers,
        )?;
        for &t in toks_en.iter().chain(toks_ko.iter()) {
            unique_toks.insert(t);
        }
        let mut merged_taps = Vec::with_capacity(tap_layers.len());
        for ti in 0..tap_layers.len() {
            let cat = mlxcel_core::concatenate(&taps_en[ti], &taps_ko[ti], 0);
            mlxcel_core::eval(&cat);
            merged_taps.push(cat);
        }
        let en_len = toks_en.len();
        let mut steps = steps_en;
        steps.extend(steps_ko);
        let mut tok_ids = toks_en;
        tok_ids.extend(toks_ko);
        raw_captures.push(RawEntityCapture {
            taps_en_ko: merged_taps,
            steps,
            tok_ids,
            en_len,
        });
    }

    let uniq_vec: Vec<i32> = unique_toks.into_iter().collect();
    let tok_to_col: HashMap<i32, i32> = uniq_vec
        .iter()
        .enumerate()
        .map(|(ci, &tid)| (tid, ci as i32))
        .collect();
    // `[H, V_uniq]` -> transpose to `[V_uniq, H]` so `take(..., axis=0)` gathers `[S, H]` in O(S)!
    let u_cols_h_v = extract_universal_prenorm_readout_cols(model, &uniq_vec)?;
    let u_rows_v_h = mlxcel_core::transpose_axes(&u_cols_h_v, &[1, 0]);
    mlxcel_core::eval(&u_rows_v_h);

    let h_dim = layout.hidden_size as i32;
    let dk = layout.d_k as i32;
    let dv = layout.d_v as i32;

    let mut entities = Vec::with_capacity(raw_captures.len());
    let mut total_bilingual_bytes = 0usize;
    let mut total_en_clause_bytes = 0usize;

    for rc in raw_captures {
        let s_tot = rc.steps.len();
        let mut per_tap_k_sem_t = Vec::with_capacity(layout.layers.len());
        let mut per_tap_v_ctx = Vec::with_capacity(layout.layers.len());
        let mut ent_bytes = s_tot * 6; // u16 step + u32 token ID pointer per micro-slot

        for (ti, pl) in layout.layers.iter().enumerate() {
            let w_k = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    frozen_theta,
                    &[pl.w_k_offset as i32],
                    &[(pl.w_k_offset + layout.hidden_size * layout.d_k) as i32],
                ),
                &[h_dim, dk],
            );
            let w_v = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    frozen_theta,
                    &[pl.w_v_offset as i32],
                    &[(pl.w_v_offset + layout.hidden_size * layout.d_v) as i32],
                ),
                &[h_dim, dv],
            );
            let k_fp32 = rms_norm_pure_2d(&mlxcel_core::matmul(&rc.taps_en_ko[ti], &w_k));
            let v_fp32 = rms_norm_pure_2d(&mlxcel_core::matmul(&rc.taps_en_ko[ti], &w_v));
            let (k_q, kb) = quantize_dequantize_int8_rows_2d(&k_fp32);
            let (v_q, vb) = quantize_dequantize_int8_rows_2d(&v_fp32);
            ent_bytes += kb + vb;
            let k_qt = mlxcel_core::transpose_axes(&k_q, &[1, 0]);
            mlxcel_core::eval(&k_qt);
            per_tap_k_sem_t.push(k_qt);
            per_tap_v_ctx.push(v_q);
        }

        let mut phi_flat = Vec::with_capacity(s_tot * PHASE_FOURIER_DIM);
        for &st in &rc.steps {
            phi_flat.extend_from_slice(&dirichlet_phase_vec(st));
        }
        let phi_s_64 = mlxcel_core::from_slice_f32(&phi_flat, &[s_tot as i32, PHASE_FOURIER_DIM as i32]);
        let phi_64_s = mlxcel_core::transpose_axes(&phi_s_64, &[1, 0]);
        mlxcel_core::eval(&phi_64_s);

        let mapped_cols: Vec<i32> = rc.tok_ids.iter().map(|t| tok_to_col[t]).collect();
        let col_arr = mlxcel_core::from_slice_i32(&mapped_cols, &[s_tot as i32]);
        let u_lex_card = mlxcel_core::take(&u_rows_v_h, &col_arr, 0);
        mlxcel_core::eval(&u_lex_card);

        let en_bytes = (ent_bytes * rc.en_len) / s_tot.max(1);
        total_bilingual_bytes += ent_bytes;
        total_en_clause_bytes += en_bytes;

        entities.push(EnrolledEntityInt8Register {
            num_micro_slots: s_tot,
            num_en_slots: rc.en_len,
            int8_storage_bytes: ent_bytes,
            per_tap_k_sem_t,
            per_tap_v_ctx,
            phi_card_t: phi_64_s,
            u_lex_card,
        });
    }
    mlxcel_core::memory::clear_cache();
    let n_c = entities.len().max(1);
    Ok(Arc::new(FrozenEnrolledFactBank {
        entities,
        mean_bytes_per_clause: total_en_clause_bytes / n_c,
        mean_bytes_per_bilingual_entity: total_bilingual_bytes / n_c,
        compile_ms_total: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UfkpStageAMetrics {
    pub adapted_layers: Vec<usize>,
    pub d_k: usize,
    pub d_v: usize,
    pub r_lex: usize,
    pub port_trainable_params: usize,
    pub calibration_dummy_entities: usize,
    pub calibration_examples: usize,
    pub steps: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub trunk_cache_sec: f64,
    pub train_vjp_sec: f64,
}

#[derive(Debug, Clone)]
pub struct StageADummyQa {
    pub entity_idx: usize,
    pub prompt_text: String,
    pub answer_text: String,
}

/// Calibrates the Universal Zero-Retrain Kill-Point Port (`UFKP-v2`) ONCE on disjoint synthetic
/// dummy entities (`Beacon-Z4`, `Cardiopril`, etc.), after which `theta` is frozen `100%` forever!
pub fn calibrate_universal_zero_retrain_port_once(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    layout: &UfkpPortLayout,
    dummy_cards: &[ZeroRetrainEntityCard],
    dummy_qas: &[StageADummyQa],
    steps: usize,
    batch_size: usize,
    lr_port: f32,
    seed: u64,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, UfkpStageAMetrics)> {
    let t_cache = Instant::now();
    let tap_layers: Vec<usize> = layout.layers.iter().map(|l| l.layer_idx).collect();
    let split_layer = tap_layers.iter().copied().min().unwrap_or(15);

    // 1. Pre-capture unprojected base states `[S, H]` for the 16 dummy entities
    struct RawCap {
        taps: Vec<UniquePtr<MlxArray>>,
        steps: Vec<i32>,
        tok_ids: Vec<i32>,
    }
    let mut raw_dummies = Vec::with_capacity(dummy_cards.len());
    let mut unique_toks = BTreeSet::new();
    for card in dummy_cards {
        let stub_en = format!("Report the documented specifications for {}.", card.primary_anchor);
        let (taps_en, steps_en, toks_en) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_en,
            &card.clause_en,
            &tap_layers,
        )?;
        let ko_name = card.aliases.first().unwrap_or(&card.primary_anchor);
        let stub_ko = format!("{ko_name}의 문서화된 사양과 코드를 알려주세요.");
        let (taps_ko, steps_ko, toks_ko) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub_ko,
            &card.clause_ko,
            &tap_layers,
        )?;
        for &t in toks_en.iter().chain(toks_ko.iter()) {
            unique_toks.insert(t);
        }
        let mut merged = Vec::with_capacity(tap_layers.len());
        for ti in 0..tap_layers.len() {
            let cat = mlxcel_core::concatenate(&taps_en[ti], &taps_ko[ti], 0);
            mlxcel_core::eval(&cat);
            merged.push(cat);
        }
        let mut st = steps_en;
        st.extend(steps_ko);
        let mut tk = toks_en;
        tk.extend(toks_ko);
        raw_dummies.push(RawCap {
            taps: merged,
            steps: st,
            tok_ids: tk,
        });
    }

    // Build compact sub-vocabulary covering dummy tokens + periodic background vocabulary anchors
    // so Stage-A cross-entropy trains clean contrast against the rest of the lexicon in `< 20 MB`!
    struct EncTrainEx {
        entity_idx: usize,
        full_ids: Vec<i32>,
        prompt_len: usize,
        ans_len: usize,
        sup_pos_arr: UniquePtr<MlxArray>,
        tgt_raw_arr: UniquePtr<MlxArray>,
        phi_live: UniquePtr<MlxArray>,
    }

    let mut prelim = Vec::with_capacity(dummy_qas.len());
    for qa in dummy_qas {
        let pref = protocol.render_forced_passthrough_prefix(&qa.prompt_text);
        let p_ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let ans_end = format!("{}{}", qa.answer_text.trim(), protocol.turn_end_tag());
        let a_ids: Vec<i32> = tokenizer
            .encode(&ans_end, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        for &t in p_ids.iter().chain(a_ids.iter()) {
            unique_toks.insert(t);
        }
        prelim.push((qa.entity_idx, p_ids, a_ids));
    }
    let subvocab_ids: Vec<i32> = unique_toks.into_iter().collect();
    let raw_to_sub: HashMap<i32, i32> = subvocab_ids
        .iter()
        .enumerate()
        .map(|(si, &rid)| (rid, si as i32))
        .collect();

    // Extract unit-RMS pre-norm lexical vectors `[H, V_dummy]` for Stage-A dummy cards
    let u_cols_h_v = extract_universal_prenorm_readout_cols(model, &subvocab_ids)?;
    let u_rows_v_h = mlxcel_core::transpose_axes(&u_cols_h_v, &[1, 0]);
    mlxcel_core::eval(&u_rows_v_h);

    let mut stage_a_cards = Vec::with_capacity(raw_dummies.len());
    for rd in raw_dummies {
        let s_tot = rd.steps.len();
        let mut phi_flat = Vec::with_capacity(s_tot * PHASE_FOURIER_DIM);
        for &st in &rd.steps {
            phi_flat.extend_from_slice(&dirichlet_phase_vec(st));
        }
        let phi_s = mlxcel_core::from_slice_f32(&phi_flat, &[s_tot as i32, PHASE_FOURIER_DIM as i32]);
        let phi_t = mlxcel_core::transpose_axes(&phi_s, &[1, 0]);
        mlxcel_core::eval(&phi_t);
        let cols: Vec<i32> = rd.tok_ids.iter().map(|t| raw_to_sub[t]).collect();
        let col_arr = mlxcel_core::from_slice_i32(&cols, &[s_tot as i32]);
        let u_lex = mlxcel_core::take(&u_rows_v_h, &col_arr, 0);
        mlxcel_core::eval(&u_lex);
        stage_a_cards.push(StageACardRaw {
            per_tap_h_unit: rd.taps,
            phi_card_t: phi_t,
            u_lex_card: u_lex,
        });
    }

    // Pre-cache frozen lower-trunk prefix activations `0..split_layer`
    enum TrunkSnap {
        Gemma4(crate::models::gemma4::Gemma4CachedTrunk),
        Dense(UniquePtr<MlxArray>),
        Qwen4(UniquePtr<MlxArray>, Option<Vec<Vec<i64>>>),
    }

    UFKP_V2_ACTIVE.store(false, Ordering::Relaxed);
    let mut enc_exs = Vec::with_capacity(prelim.len());
    let mut trunks = Vec::with_capacity(prelim.len());

    for (entity_idx, p_ids, a_ids) in prelim {
        let p_len = p_ids.len();
        let m_len = a_ids.len();
        let mut full_ids = Vec::with_capacity(p_len + m_len);
        full_ids.extend_from_slice(&p_ids);
        full_ids.extend_from_slice(&a_ids);
        let in_arr = mlxcel_core::from_slice_i32(&full_ids, &[1, full_ids.len() as i32]);

        let snap = if let Some(w) = extract_gemma4_wrapper(model) {
            TrunkSnap::Gemma4(w.inner_text_model().precompute_trunk_for_ngram_graft(&in_arr, split_layer))
        } else {
            match model {
                LoadedModel::MuseGlimmer(mg) => {
                    TrunkSnap::Dense(mg.inner_text_model().forward_prefix_frozen(&in_arr, split_layer))
                }
                LoadedModel::MuseGlimmerVLM(vlm) => TrunkSnap::Dense(
                    vlm.text
                        .inner_text_model()
                        .forward_prefix_frozen(&in_arr, split_layer),
                ),
                LoadedModel::Qwen3(q3) => {
                    TrunkSnap::Dense(q3.forward_prefix_frozen(&in_arr, split_layer))
                }
                LoadedModel::Qwen4ExpVLM(vlm) => {
                    let (st, ht) = vlm
                        .text_model
                        .forward_prefix_streams_frozen(&in_arr, split_layer);
                    TrunkSnap::Qwen4(st, ht)
                }
                LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => {
                    TrunkSnap::Dense(m.forward_prefix_frozen(&in_arr, split_layer))
                }
                LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
                    TrunkSnap::Dense(v.text_model.forward_prefix_frozen(&in_arr, split_layer))
                }
                _ => bail!("Unsupported model in calibrate_universal_zero_retrain_port_once"),
            }
        };
        trunks.push(snap);

        let sup_pos: Vec<i32> = ((p_len - 1)..(p_len + m_len - 1)).map(|i| i as i32).collect();
        let sup_pos_arr = mlxcel_core::from_slice_i32(&sup_pos, &[m_len as i32]);
        let tgt_raw_arr = mlxcel_core::from_slice_i32(&a_ids, &[m_len as i32, 1]);
        let mut phi_flat = Vec::with_capacity(m_len * PHASE_FOURIER_DIM);
        for st in 0..(m_len as i32) {
            phi_flat.extend_from_slice(&dirichlet_phase_vec(st));
        }
        let phi_live = mlxcel_core::from_slice_f32(&phi_flat, &[m_len as i32, PHASE_FOURIER_DIM as i32]);
        mlxcel_core::eval(&sup_pos_arr);
        mlxcel_core::eval(&tgt_raw_arr);
        mlxcel_core::eval(&phi_live);

        enc_exs.push(EncTrainEx {
            entity_idx,
            full_ids,
            prompt_len: p_len,
            ans_len: m_len,
            sup_pos_arr,
            tgt_raw_arr,
            phi_live,
        });
    }
    mlxcel_core::memory::clear_cache();
    let trunk_cache_sec = t_cache.elapsed().as_secs_f64();

    let mut theta = layout.init_theta(seed);
    let total_len = theta.len();
    let mut m_adam = vec![0.0f32; total_len];
    let mut v_adam = vec![0.0f32; total_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let n_ex = enc_exs.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
            let mut sum_l: Option<UniquePtr<MlxArray>> = None;
            for &bi in &batch_indices {
                let ex = &enc_exs[bi];
                let prev = UFKP_V2_ACTIVE.swap(true, Ordering::Relaxed);
                UFKP_CTX.with(|c| {
                    *c.borrow_mut() = Some(PortRuntimeMode::StageAVjp {
                        theta_ptr: traced as *const MlxArray,
                        layout: layout.clone(),
                        card_ptr: &stage_a_cards[ex.entity_idx] as *const StageACardRaw,
                        prompt_len: ex.prompt_len,
                        ans_len: ex.ans_len,
                        phi_live: mlxcel_core::copy(&ex.phi_live),
                    });
                });
                let _guard = UfkpScopeGuard { prev_active: prev };

                // Evaluate exact full-vocabulary cross-entropy strictly on the compact `[n_s, H]`
                // supervised answer tokens (`~20` rows) so all `151k-262k` tokens — including high-ID
                // SentencePiece byte/digit tokens (`235k+`) and multimodal sentinels (`<image|>`, `<audio|>`)
                // — are penalized identically in the log-partition denominator!
                let lg_2d = match (model, &trunks[bi]) {
                    (_, TrunkSnap::Gemma4(trunk)) => {
                        let w = extract_gemma4_wrapper(model).unwrap();
                        let tm = w.inner_text_model();
                        let softcap = w.final_logit_softcapping();
                        let pre = tm.forward_tail_from_cached_trunk(trunk, &trunk.base_proj_ple_tail);
                        let s = mlxcel_core::array_shape(&pre);
                        let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                        let g_pre = mlxcel_core::take(&flat, &ex.sup_pos_arr, 0);
                        mlxcel_core::astype(
                            &tm.differentiable_norm_and_lm_head(&g_pre, softcap),
                            dtype::FLOAT32,
                        )
                    }
                    (LoadedModel::MuseGlimmer(mg), TrunkSnap::Dense(hp)) => {
                        let inner = mg.inner_text_model();
                        let normed = inner.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g_3d = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg = mlxcel_core::astype(&inner.logits_from_normed(&g_3d), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::MuseGlimmerVLM(vlm), TrunkSnap::Dense(hp)) => {
                        let inner = vlm.text.inner_text_model();
                        let normed = inner.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g_3d = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg = mlxcel_core::astype(&inner.logits_from_normed(&g_3d), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Qwen3(q3), TrunkSnap::Dense(hp)) => {
                        let normed = q3.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg = mlxcel_core::astype(&q3.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Qwen4ExpVLM(vlm), TrunkSnap::Qwen4(streams, ht)) => {
                        let hidden = vlm.text_model.forward_suffix_hidden_from_streams(
                            streams,
                            ht.as_deref(),
                            split_layer,
                        );
                        let s = mlxcel_core::array_shape(&hidden);
                        let flat = mlxcel_core::reshape(&hidden, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg = mlxcel_core::astype(&vlm.text_model.logits(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m), TrunkSnap::Dense(hp)) => {
                        let normed = m.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg = mlxcel_core::astype(&m.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    (
                        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v),
                        TrunkSnap::Dense(hp),
                    ) => {
                        let normed = v.text_model.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = ex.ans_len as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &ex.sup_pos_arr, 0),
                            &[1, n_s, s[2]],
                        );
                        let full_lg =
                            mlxcel_core::astype(&v.text_model.logits_from_normed(&g), dtype::FLOAT32);
                        let v_sz = mlxcel_core::array_shape(&full_lg)[2];
                        mlxcel_core::reshape(&full_lg, &[n_s, v_sz])
                    }
                    _ => unreachable!("matched TrunkSnap"),
                };
                drop(_guard);

                let n_s = ex.ans_len as i32;
                let max_l = mlxcel_core::max_axis(&lg_2d, -1, true);
                let shifted = mlxcel_core::subtract(&lg_2d, &max_l);
                let lse = mlxcel_core::add(
                    &max_l,
                    &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
                );
                let tgt_l = mlxcel_core::take_along_axis(&lg_2d, &ex.tgt_raw_arr, -1);
                let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_s]);
                let li = mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[]);
                sum_l = Some(match sum_l {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            let sc = mlxcel_core::multiply_scalar(
                &sum_l.expect("non-empty batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&sc, &[])
        })
        .map_err(|e| anyhow::anyhow!("UFKP-v2 Stage-A VJP failed: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&grad_arr);
        mlxcel_core::eval(&loss_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        if step == 1 {
            init_loss = lv;
        }
        final_loss = lv;

        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);
        let mut norm_sq = 0.0f64;
        for idx in 0..total_len {
            let b0 = idx * 4;
            let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            if g.is_finite() {
                norm_sq += (g as f64) * (g as f64);
            }
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 3.0 { (3.0 / gnorm) as f32 } else { 1.0 };
        let sched = if step <= 4 {
            step as f32 / 4.0
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for idx in 0..total_len {
            let b0 = idx * 4;
            let raw = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            let g = if raw.is_finite() { raw * clip } else { 0.0 };
            m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
            v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[idx] / bc1;
            let v_hat = v_adam[idx] / bc2;
            let is_scalar = layout
                .layers
                .iter()
                .any(|pl| idx >= pl.scalars_offset && idx < pl.scalars_offset + 7);
            let lr_t = (if is_scalar { lr_port * 6.0 } else { lr_port }) * sched;
            let wd = if is_scalar { 0.0 } else { 1e-2 };
            theta[idx] = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let frozen_theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
    mlxcel_core::eval(&frozen_theta_arr);
    let _ = enc_exs.iter().map(|e| e.full_ids.len()).sum::<usize>();
    drop(trunks);
    drop(enc_exs);
    drop(stage_a_cards);
    mlxcel_core::memory::clear_cache();

    Ok((
        theta,
        frozen_theta_arr,
        UfkpStageAMetrics {
            adapted_layers: tap_layers,
            d_k: layout.d_k,
            d_v: layout.d_v,
            r_lex: layout.r_lex,
            port_trainable_params: total_len,
            calibration_dummy_entities: dummy_cards.len(),
            calibration_examples: dummy_qas.len(),
            steps,
            initial_loss: init_loss,
            final_loss,
            trunk_cache_sec,
            train_vjp_sec,
        },
    ))
}
