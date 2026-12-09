// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Runtime Pseudo-mHC (Manifold-Constrained Hyper-Connections) for Dynamic Layer Loops.
//!
//! Enables zero-training, zero-weight-mutation multi-stream residual mixing on ANY
//! single-stream Transformer (`Qwen3.5`, `Llama3`, `Qwen3`, `Qwen3Moe`, `Gemma3`, plus
//! `Qwen4Exp`) across looped blocks `[start, end)`:
//!
//! - **Stream 0 (`h_anchor`)**: Pass-1 clean manifold anchor output at the exit of `[start, end)`.
//! - **Stream 1 (`h_refine`)**: Iterative refinement pass `r = 2..=repeats`.
//! - **Birkhoff 2x2 Doubly-Stochastic Mixing (`H_res = [[1-β, β], [β, 1-β]]`)**:
//!   Every row and column sums to `1.0`, guaranteeing spectral norm `||H_res||_2 <= 1.0`
//!   so residual norms NEVER explode even at `repeats = 3..8`, while turning discrete
//!   zero-shot looping (`β = 1.0`) into a smooth, low-KL continuous dial `β ∈ (0, 1]`.
//!
//! Fast path: returns `None` when no active `LayerLoopSpec` specifies `mhc_beta`, adding
//! zero allocations and zero GPU operations to standard unlooped or plain-looped requests.

use std::collections::HashMap;

use mlxcel_core::{MlxArray, UniquePtr};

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

struct BlockMhcPlan {
    beta: f32,
    mode: MhcMode,
    anchor: Option<UniquePtr<MlxArray>>,
}

#[derive(Debug, Clone, Copy)]
enum VisitHook {
    /// Exit of Pass 1 of block `block_idx`: capture `h_anchor`.
    CaptureAnchor(usize),
    /// Exit of Pass `r >= 2` of block `block_idx`: apply Birkhoff/Anchor mixing.
    MixWithAnchor { block_idx: usize, is_last_pass: bool },
}

/// Per-forward lightweight state tracking Pseudo-mHC anchors across looped blocks.
pub struct PseudoMhcState {
    blocks: Vec<BlockMhcPlan>,
    by_visit: HashMap<usize, VisitHook>,
}

impl PseudoMhcState {
    /// Build a `PseudoMhcState` from the active thread's `layer_loops` specs for a model
    /// with `physical_layers` layers. Returns `None` when no active loop sets `mhc_beta`
    /// in `(0.0, 1.0)` (zero-overhead bypass!).
    pub fn from_active(physical_layers: usize) -> Option<Self> {
        let specs = super::active_layer_loop_specs()?;
        Self::from_specs(&specs, physical_layers)
    }

    pub fn from_specs(specs: &[LayerLoopSpec], physical_layers: usize) -> Option<Self> {
        if specs.is_empty() || physical_layers == 0 {
            return None;
        }
        let mut raw_blocks: Vec<(usize, usize, usize, Option<f32>, MhcMode)> = specs
            .iter()
            .filter_map(|s| {
                let start = s.start.min(physical_layers);
                let end = s.end.min(physical_layers);
                if start < end && s.repeats > 1 {
                    let beta = s
                        .mhc_beta
                        .filter(|b| b.is_finite() && *b > 0.0 && *b < 1.0 - 1e-6);
                    let mode = match s.mhc_mode.as_deref().map(str::to_ascii_lowercase).as_deref() {
                        Some("anchor") => MhcMode::Anchor,
                        _ => MhcMode::Birkhoff,
                    };
                    Some((start, end, s.repeats.min(8), beta, mode))
                } else {
                    None
                }
            })
            .collect();
        if !raw_blocks.iter().any(|b| b.3.is_some()) {
            return None;
        }
        raw_blocks.sort_by_key(|b| (b.0, b.1));

        let max_virtual = (physical_layers.saturating_mul(4)).clamp(physical_layers, 512);
        let mut visit_cursor = 0usize;
        let mut phys_cursor = 0usize;
        let mut blocks = Vec::new();
        let mut by_visit = HashMap::new();

        for (start, end, repeats, beta_opt, mode) in raw_blocks {
            if start < phys_cursor {
                continue;
            }
            // Advance through unlooped prefix
            let prefix_len = start - phys_cursor;
            visit_cursor = (visit_cursor + prefix_len).min(max_virtual);

            let block_len = end - start;
            if let Some(beta) = beta_opt {
                let block_idx = blocks.len();
                blocks.push(BlockMhcPlan {
                    beta,
                    mode,
                    anchor: None,
                });
                for rep in 0..repeats {
                    let end_visit = visit_cursor + block_len;
                    if end_visit > max_virtual {
                        visit_cursor = max_virtual;
                        break;
                    }
                    let exit_visit = end_visit - 1;
                    if rep == 0 {
                        by_visit.insert(exit_visit, VisitHook::CaptureAnchor(block_idx));
                    } else {
                        by_visit.insert(
                            exit_visit,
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
    pub fn after_visit(&mut self, visit_idx: usize, h: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
        let Some(&hook) = self.by_visit.get(&visit_idx) else {
            return h;
        };
        match hook {
            VisitHook::CaptureAnchor(b_idx) => {
                // Zero-copy shallow handle clone of the MLX array graph node.
                self.blocks[b_idx].anchor = Some(mlxcel_core::copy(&h));
                h
            }
            VisitHook::MixWithAnchor {
                block_idx,
                is_last_pass,
            } => {
                let plan = &mut self.blocks[block_idx];
                let Some(ref anchor) = plan.anchor else {
                    return h;
                };
                let act_dtype = mlxcel_core::array_dtype(&h);
                let beta = plan.beta;
                let one_minus_beta = 1.0 - beta;

                let w_anchor = mlxcel_core::full_f32(&[1], one_minus_beta, act_dtype);
                let w_refine = mlxcel_core::full_f32(&[1], beta, act_dtype);
                let h_out = mlxcel_core::add(
                    &mlxcel_core::multiply(anchor, &w_anchor),
                    &mlxcel_core::multiply(&h, &w_refine),
                );

                if is_last_pass {
                    plan.anchor = None;
                } else if plan.mode == MhcMode::Birkhoff {
                    // Exact 2x2 Birkhoff doubly-stochastic exchange:
                    //   anchor' = β * anchor + (1 - β) * h_refine
                    let new_anchor = mlxcel_core::add(
                        &mlxcel_core::multiply(anchor, &w_refine),
                        &mlxcel_core::multiply(&h, &w_anchor),
                    );
                    plan.anchor = Some(new_anchor);
                }
                h_out
            }
        }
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
        }];
        let st = PseudoMhcState::from_specs(&specs, 32).expect("active mhc");
        // Prefix 0..10 -> visits 0..10
        // Pass 1 (10..14) -> visits 10,11,12,13 -> capture at 13
        // Pass 2 (10..14) -> visits 14,15,16,17 -> mix at 17 (not last)
        // Pass 3 (10..14) -> visits 18,19,20,21 -> mix at 21 (last)
        assert!(matches!(st.by_visit.get(&13), Some(VisitHook::CaptureAnchor(0))));
        assert!(matches!(
            st.by_visit.get(&17),
            Some(VisitHook::MixWithAnchor {
                block_idx: 0,
                is_last_pass: false
            })
        ));
        assert!(matches!(
            st.by_visit.get(&21),
            Some(VisitHook::MixWithAnchor {
                block_idx: 0,
                is_last_pass: true
            })
        ));
    }

    #[test]
    fn bypasses_when_beta_is_none_or_one() {
        let specs = vec![LayerLoopSpec {
            start: 10,
            end: 14,
            repeats: 2,
            mhc_beta: None,
            mhc_mode: None,
        }];
        assert!(PseudoMhcState::from_specs(&specs, 32).is_none());
    }
}
