// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Runtime Pseudo-mHC (Manifold-Constrained Hyper-Connections) & Inter-Pass Sub-Layer
//! Sharpening (`Pass 1 → Sharpen(Δh_1) → Pass 2`) for Dynamic Layer Loops.
//!
//! Enables zero-training, zero-weight-mutation multi-stream residual mixing AND RMS-preserving
//! Pass-1 block-delta sharpening/amplification across looped (or single-pass `[start, end)`)
//! blocks on ANY single-stream Transformer:
//!
//! - **Stream 0 (`h_anchor`)**: Pass-1 manifold anchor output at the exit of `[start, end)`.
//! - **Stream 1 (`h_refine`)**: Iterative refinement pass `r = 2..=repeats`.
//! - **Birkhoff 2x2 Doubly-Stochastic Mixing (`H_res = [[1-β, β], [β, 1-β]]`)**:
//!   Every row and column sums to `1.0`, guaranteeing spectral norm `||H_res||_2 <= 1.0`.
//! - **Inter-Pass Signed Power Sharpening (`S_{ε, g}(Δh_1)`)**:
//!   Captures `h_entry` entering `[start, end)` Pass 1, extracts the Pass-1 block update
//!   `Δh_1 = h_pass1 - h_entry`, applies `u_i = sign(Δh_{1,i}) * (|Δh_{1,i}| + 1e-6)^(1 + ε)`
//!   in `FLOAT32` rescaled to `g * RMS(Δh_1) / RMS(u)`, and feeds `h_entry + S_{ε, g}(Δh_1)`
//!   directly into Pass 2 (reducing 3-pass looping to a sharpened 2-pass schedule, or testing
//!   zero-extra-layer single-pass sharpening at `repeats = 1`).
//!
//! Fast path: returns `None` when no active `LayerLoopSpec` specifies `mhc_beta`,
//! `sharpen_eps`, or `sharpen_gain`, adding zero allocations and zero GPU operations.

use std::collections::HashMap;

use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::registry::LayerLoopSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MhcMode {
    /// Symmetric 2x2 Birkhoff doubly-stochastic exchange:
    /// `h_out = (1-β)*h_anchor + β*h_refine`, `h_anchor' = β*h_anchor + (1-β)*h_refine`.
    Birkhoff,
    /// Fixed Pass-1 anchor interpolation:
    /// `h_out = (1-β)*h_anchor + β*h_refine` (`h_anchor` stays anchored to Pass 1).
    Anchor,
}

#[inline]
fn cast_from_f32_clamped(x_f32: &MlxArray, target_dtype: i32) -> UniquePtr<MlxArray> {
    if target_dtype == dtype::FLOAT32 {
        mlxcel_core::copy(x_f32)
    } else if target_dtype == dtype::FLOAT16 {
        // Guard against FP16 overflow (`±65504 -> ±Inf -> NaN`) on high-norm backbones
        // such as Gemma-4-26B-A4B / 27B where late-layer residual coordinates approach 6e4.
        let lo = mlxcel_core::full_f32(&[1], -65500.0, dtype::FLOAT32);
        let hi = mlxcel_core::full_f32(&[1], 65500.0, dtype::FLOAT32);
        let clamped = mlxcel_core::clip(x_f32, &lo, &hi);
        mlxcel_core::astype(&clamped, target_dtype)
    } else {
        mlxcel_core::astype(x_f32, target_dtype)
    }
}

/// Apply RMS-preserving signed power sharpening (`eps`) and directional gain (`gain`) along
/// the last hidden axis (`axis = -1`) in `FLOAT32`, casting back to `delta`'s native dtype.
pub fn sharpen_and_scale_delta(delta: &MlxArray, eps: f32, gain: f32) -> UniquePtr<MlxArray> {
    let act_dtype = mlxcel_core::array_dtype(delta);
    let d32 = mlxcel_core::astype(delta, dtype::FLOAT32);
    let out32 = if eps.abs() <= 1e-6 {
        if (gain - 1.0).abs() <= 1e-6 {
            d32
        } else {
            mlxcel_core::multiply_scalar(&d32, gain)
        }
    } else {
        let tiny_abs = mlxcel_core::full_f32(&[1], 1e-6, dtype::FLOAT32);
        let tiny_var = mlxcel_core::full_f32(&[1], 1e-12, dtype::FLOAT32);
        let p_exp = mlxcel_core::full_f32(&[1], (1.0 + eps).clamp(0.05, 5.0), dtype::FLOAT32);

        let rms_orig = mlxcel_core::sqrt(&mlxcel_core::add(
            &mlxcel_core::mean_axis(&mlxcel_core::square(&d32), -1, true),
            &tiny_var,
        ));
        let abs_d = mlxcel_core::add(&mlxcel_core::abs(&d32), &tiny_abs);
        let u = mlxcel_core::multiply(
            &mlxcel_core::sign(&d32),
            &mlxcel_core::power(&abs_d, &p_exp),
        );
        let rms_u = mlxcel_core::sqrt(&mlxcel_core::add(
            &mlxcel_core::mean_axis(&mlxcel_core::square(&u), -1, true),
            &tiny_var,
        ));
        let scale = mlxcel_core::multiply_scalar(&mlxcel_core::divide(&rms_orig, &rms_u), gain);
        mlxcel_core::multiply(&u, &scale)
    };
    cast_from_f32_clamped(&out32, act_dtype)
}

struct BlockMhcPlan {
    beta: Option<f32>,
    mode: MhcMode,
    sharpen: Option<(f32, f32)>,
    entry: Option<UniquePtr<MlxArray>>,
    anchor: Option<UniquePtr<MlxArray>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VisitHook {
    /// Exit of `start - 1` right before entering Pass 1 of block `block_idx`: capture `h_entry`.
    CaptureEntry(usize),
    /// Exit of Pass 1 of block `block_idx`: optionally sharpen `Δh_1 = h - h_entry` and/or capture `h_anchor`.
    ExitPass1 {
        block_idx: usize,
        capture_anchor: bool,
    },
    /// Exit of Pass `r >= 2` of block `block_idx`: apply Birkhoff/Anchor mixing.
    MixWithAnchor {
        block_idx: usize,
        is_last_pass: bool,
    },
}

/// Per-forward lightweight state tracking Pseudo-mHC anchors and Pass-1 block-delta sharpening.
pub struct PseudoMhcState {
    blocks: Vec<BlockMhcPlan>,
    by_visit: HashMap<usize, Vec<VisitHook>>,
}

impl PseudoMhcState {
    /// Build a `PseudoMhcState` from the active thread's `layer_loops` specs for a model
    /// with `physical_layers` layers. Returns `None` when no active spec sets `mhc_beta`
    /// in `(0.0, 1.0)` or `sharpen_eps` / `sharpen_gain` (zero-overhead bypass!).
    pub fn from_active(physical_layers: usize) -> Option<Self> {
        let specs = super::active_layer_loop_specs()?;
        Self::from_specs(&specs, physical_layers)
    }

    pub fn from_specs(specs: &[LayerLoopSpec], physical_layers: usize) -> Option<Self> {
        if specs.is_empty() || physical_layers == 0 {
            return None;
        }
        let mut raw_blocks: Vec<(usize, usize, usize, Option<f32>, MhcMode, Option<(f32, f32)>)> =
            specs
                .iter()
                .filter_map(|s| {
                    let start = s.start.min(physical_layers);
                    let end = s.end.min(physical_layers);
                    let has_sg = s.has_sharpen_or_gain();
                    if start < end && (s.repeats > 1 || (s.repeats == 1 && has_sg)) {
                        let repeats = s.repeats.clamp(1, 8);
                        let beta = if repeats > 1 {
                            s.mhc_beta
                                .filter(|b| b.is_finite() && *b > 0.0 && *b < 1.0 - 1e-6)
                        } else {
                            None
                        };
                        let mode =
                            match s.mhc_mode.as_deref().map(str::to_ascii_lowercase).as_deref() {
                                Some("anchor") => MhcMode::Anchor,
                                _ => MhcMode::Birkhoff,
                            };
                        let sharpen = if has_sg {
                            let eps = s
                                .sharpen_eps
                                .filter(|e| e.is_finite())
                                .unwrap_or(0.0);
                            let gain = s
                                .sharpen_gain
                                .filter(|g| g.is_finite() && *g > 0.0)
                                .unwrap_or(1.0);
                            Some((eps, gain))
                        } else {
                            None
                        };
                        Some((start, end, repeats, beta, mode, sharpen))
                    } else {
                        None
                    }
                })
                .collect();
        if !raw_blocks.iter().any(|b| b.3.is_some() || b.5.is_some()) {
            return None;
        }
        raw_blocks.sort_by_key(|b| (b.0, b.1));

        let max_virtual = (physical_layers.saturating_mul(4)).clamp(physical_layers, 512);
        let mut visit_cursor = 0usize;
        let mut phys_cursor = 0usize;
        let mut blocks = Vec::new();
        let mut by_visit: HashMap<usize, Vec<VisitHook>> = HashMap::new();

        for (start, end, repeats, beta_opt, mode, sharpen_opt) in raw_blocks {
            if start < phys_cursor {
                continue;
            }
            let prefix_len = start - phys_cursor;
            visit_cursor = (visit_cursor + prefix_len).min(max_virtual);

            let block_len = end - start;
            if beta_opt.is_some() || sharpen_opt.is_some() {
                let block_idx = blocks.len();
                blocks.push(BlockMhcPlan {
                    beta: beta_opt,
                    mode,
                    sharpen: sharpen_opt,
                    entry: None,
                    anchor: None,
                });
                if sharpen_opt.is_some() && visit_cursor > 0 {
                    by_visit
                        .entry(visit_cursor - 1)
                        .or_default()
                        .push(VisitHook::CaptureEntry(block_idx));
                }
                for rep in 0..repeats {
                    let end_visit = visit_cursor + block_len;
                    if end_visit > max_virtual {
                        visit_cursor = max_virtual;
                        break;
                    }
                    let exit_visit = end_visit - 1;
                    if rep == 0 {
                        by_visit.entry(exit_visit).or_default().push(
                            VisitHook::ExitPass1 {
                                block_idx,
                                capture_anchor: beta_opt.is_some() && repeats > 1,
                            },
                        );
                    } else if beta_opt.is_some() {
                        by_visit.entry(exit_visit).or_default().push(
                            VisitHook::MixWithAnchor {
                                block_idx,
                                is_last_pass: rep + 1 == repeats,
                            },
                        );
                    }
                    visit_cursor = end_visit;
                }
            } else {
                visit_cursor = (visit_cursor + block_len * repeats).min(max_virtual);
            }
            phys_cursor = end;
        }

        if by_visit.is_empty() {
            None
        } else {
            Some(Self { blocks, by_visit })
        }
    }

    /// Invoke immediately after decoder visit `visit_idx` finishes producing residual `h`.
    #[inline]
    pub fn after_visit(&mut self, visit_idx: usize, mut h: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
        let Some(hooks) = self.by_visit.get(&visit_idx).cloned() else {
            return h;
        };
        for hook in hooks {
            match hook {
                VisitHook::CaptureEntry(b_idx) => {
                    self.blocks[b_idx].entry = Some(mlxcel_core::copy(&h));
                }
                VisitHook::ExitPass1 {
                    block_idx,
                    capture_anchor,
                } => {
                    let plan = &mut self.blocks[block_idx];
                    if let Some((eps, gain)) = plan.sharpen {
                        let act_dtype = mlxcel_core::array_dtype(&h);
                        if let Some(raw_entry) = plan.entry.take() {
                            let hs = mlxcel_core::array_shape(&h);
                            let es = mlxcel_core::array_shape(&raw_entry);
                            // Align sequence axis if a KV-sharing backbone (e.g. Gemma 4 `#2410`)
                            // trimmed `h` to its last sampled row `[B, 1, D]` inside `[start, end)`.
                            let entry_aligned =
                                if hs.len() == 3 && es.len() == 3 && hs[1] == 1 && es[1] > 1 {
                                    mlxcel_core::slice(
                                        &raw_entry,
                                        &[0, es[1] - 1, 0],
                                        &[es[0], es[1], es[2]],
                                    )
                                } else {
                                    raw_entry
                                };
                            let h_f32 = mlxcel_core::astype(&h, dtype::FLOAT32);
                            let e_f32 = mlxcel_core::astype(&entry_aligned, dtype::FLOAT32);
                            let delta_f32 = mlxcel_core::subtract(&h_f32, &e_f32);
                            let sharp_delta_f32 = sharpen_and_scale_delta(&delta_f32, eps, gain);
                            let sum_f32 = mlxcel_core::add(&e_f32, &sharp_delta_f32);
                            h = cast_from_f32_clamped(&sum_f32, act_dtype);
                        } else {
                            h = sharpen_and_scale_delta(&h, eps, gain);
                        }
                    }
                    if capture_anchor {
                        plan.anchor = Some(mlxcel_core::copy(&h));
                    }
                }
                VisitHook::MixWithAnchor {
                    block_idx,
                    is_last_pass,
                } => {
                    let plan = &mut self.blocks[block_idx];
                    let (Some(beta), Some(raw_anchor)) = (plan.beta, plan.anchor.as_ref()) else {
                        continue;
                    };
                    let act_dtype = mlxcel_core::array_dtype(&h);
                    let hs = mlxcel_core::array_shape(&h);
                    let as_ = mlxcel_core::array_shape(raw_anchor);
                    let anchor_aligned =
                        if hs.len() == 3 && as_.len() == 3 && hs[1] == 1 && as_[1] > 1 {
                            Some(mlxcel_core::slice(
                                raw_anchor,
                                &[0, as_[1] - 1, 0],
                                &[as_[0], as_[1], as_[2]],
                            ))
                        } else {
                            None
                        };
                    let anchor_ref = anchor_aligned.as_deref().unwrap_or(raw_anchor);
                    let one_minus_beta = 1.0 - beta;

                    let a_f32 = mlxcel_core::astype(anchor_ref, dtype::FLOAT32);
                    let h_f32 = mlxcel_core::astype(&h, dtype::FLOAT32);
                    let h_out_f32 = mlxcel_core::add(
                        &mlxcel_core::multiply_scalar(&a_f32, one_minus_beta),
                        &mlxcel_core::multiply_scalar(&h_f32, beta),
                    );
                    let h_out = cast_from_f32_clamped(&h_out_f32, act_dtype);

                    if is_last_pass {
                        plan.anchor = None;
                    } else if plan.mode == MhcMode::Birkhoff {
                        let new_anchor_f32 = mlxcel_core::add(
                            &mlxcel_core::multiply_scalar(&a_f32, beta),
                            &mlxcel_core::multiply_scalar(&h_f32, one_minus_beta),
                        );
                        plan.anchor = Some(cast_from_f32_clamped(&new_anchor_f32, act_dtype));
                    }
                    h = h_out;
                }
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_pass1_capture_and_pass2_mix_visits_accurately() {
        let specs = vec![LayerLoopSpec {
            start: 10,
            end: 14,
            repeats: 3,
            mhc_beta: Some(0.35),
            mhc_mode: Some("birkhoff".to_string()),
            sharpen_eps: None,
            sharpen_gain: None,
        }];
        let st = PseudoMhcState::from_specs(&specs, 32).expect("active mhc");
        assert_eq!(
            st.by_visit.get(&13).map(Vec::as_slice),
            Some(&[VisitHook::ExitPass1 {
                block_idx: 0,
                capture_anchor: true
            }][..])
        );
        assert_eq!(
            st.by_visit.get(&17).map(Vec::as_slice),
            Some(&[VisitHook::MixWithAnchor {
                block_idx: 0,
                is_last_pass: false
            }][..])
        );
        assert_eq!(
            st.by_visit.get(&21).map(Vec::as_slice),
            Some(&[VisitHook::MixWithAnchor {
                block_idx: 0,
                is_last_pass: true
            }][..])
        );
    }

    #[test]
    fn maps_inter_pass_sharpening_entry_and_exit_visits() {
        let specs = vec![LayerLoopSpec {
            start: 10,
            end: 14,
            repeats: 2,
            mhc_beta: None,
            mhc_mode: None,
            sharpen_eps: Some(0.35),
            sharpen_gain: Some(1.0),
        }];
        let st = PseudoMhcState::from_specs(&specs, 32).expect("active sharpen");
        // Entry before L10 is exit of L9 (visit 9); Pass 1 exit of 10..14 is visit 13.
        assert_eq!(
            st.by_visit.get(&9).map(Vec::as_slice),
            Some(&[VisitHook::CaptureEntry(0)][..])
        );
        assert_eq!(
            st.by_visit.get(&13).map(Vec::as_slice),
            Some(&[VisitHook::ExitPass1 {
                block_idx: 0,
                capture_anchor: false
            }][..])
        );
        assert!(st.by_visit.get(&17).is_none());
    }

    #[test]
    fn bypasses_when_beta_and_sharpen_are_inactive() {
        let specs = vec![LayerLoopSpec {
            start: 10,
            end: 14,
            repeats: 2,
            mhc_beta: None,
            mhc_mode: None,
            sharpen_eps: None,
            sharpen_gain: None,
        }];
        assert!(PseudoMhcState::from_specs(&specs, 32).is_none());
    }
}
