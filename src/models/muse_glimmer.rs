// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Muse Glimmer text decoder (`text_config.model_type: "muse_glimmer_text"`).
//!
//! Per-sequence mixed sliding/full cache state is scheduler-owned (ADR 0010,
//! issue #3325): the pool holds one [`LayerState`] per layer and hands it to
//! [`LanguageModel::forward_layer_state`].

use crate::models::model_owned::{
    refuse_scheduler_owned_sequence_id, trim_fallback_layer_state, validate_layer_state_forward,
};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId,
};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, RotatingKVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use std::cell::RefCell;
use std::path::Path;

pub(crate) use super::muse_glimmer_cache::{MuseCache, MuseLayerCache};
use super::muse_glimmer_config::inherit_muse_text_quantization;
pub use super::muse_glimmer_config::{
    DEFAULT_IMAGE_END_TOKEN_ID, DEFAULT_IMAGE_PLACEHOLDER_TOKEN_ID, DEFAULT_IMAGE_START_TOKEN_ID,
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_PAD_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID, MuseGlimmerConfig,
    MuseGlimmerTextConfig, MuseGlimmerVisionConfig,
};
use super::muse_glimmer_kv_modes::MuseKvModes;
pub(crate) use super::muse_glimmer_layers::{MuseGlimmerDecoderLayer, MuseRmsNorm};
use super::muse_glimmer_numerics::{MuseLinear, MuseNumerics};

/// DFlash speculative-decoding target hooks (issue #1343): the verify
/// forward with residual-stream capture, the trim rollback over the mixed
/// sliding / full caches, the block-versus-chain exactness probe and the
/// `SpeculativeTarget` impl. A child module so it can reach the private
/// model fields without widening their visibility.
#[path = "muse_glimmer_speculative.rs"]
mod speculative;
pub(crate) use speculative::probed_verify_widths;
pub use speculative::{VerifyOutput, speculative_buffer_size};

/// Batched (B > 1) DFlash target hooks (issue #4132): per-row prefill into
/// stacked caches, the uniform rollback and the per-row batched exactness
/// probe. A child module for the same reason as `speculative`.
#[path = "muse_glimmer_batched_speculative.rs"]
mod batched_speculative;
pub use batched_speculative::{batched_dflash_enabled, batched_verify_widths};

pub struct MuseGlimmerTextModel {
    embed_tokens: UnifiedEmbedding,
    embed_norm: MuseRmsNorm,
    layers: Vec<MuseGlimmerDecoderLayer>,
    norm: MuseRmsNorm,
    lm_head: MuseLinear,
    sliding_cache_window: i32,
    hidden_size: usize,
    vocab_size: usize,
    eos_token_ids: Vec<i32>,
    suppressed_token_ids: Vec<i32>,
    output_multiplier: f32,
    final_logit_softcapping: Option<f32>,
    /// Injected per-layer KV modes: Q4 global layers under
    /// `--kv-cache-mode q4` (issue #4134).
    kv_modes: MuseKvModes,
    numerics: MuseNumerics,
}

impl MuseGlimmerTextModel {
    pub fn forward_with_muse_caches(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [MuseCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(input_ids, input_embeddings, caches, mask, None)
    }

    /// [`Self::forward_with_muse_caches`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070). The output multiplier and the final softcap apply
    /// to the projected rows only.
    fn forward_rows_with_caches<C: MuseLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if input_embeddings.is_none() && crate::special::external_engram::is_external_engram_active()
        {
            crate::special::external_engram::observe_gemma4_forward_tokens(input_ids);
        }
        if input_embeddings.is_none()
            && crate::special::gemma4_12b_ngram_lora_port::is_ngram_lora_port_active()
        {
            crate::special::gemma4_12b_ngram_lora_port::observe_gemma4_port_tokens(input_ids);
        }
        let mut h = match input_embeddings {
            Some(embeds) => self.numerics.residual_input(mlxcel_core::copy(embeds)),
            None => self
                .numerics
                .residual_input(self.embed_input_ids(input_ids)),
        };
        crate::special::layer_embed::record_embed_input(&h);
        let n_layers = self.layers.len();
        let active_schedule =
            crate::special::active_layer_schedule(n_layers).filter(|s| caches.len() == s.len());
        let is_looped = active_schedule.is_some();
        let visits: Vec<usize> = match active_schedule {
            Some(s) => s,
            None => (0..n_layers).collect(),
        };
        let mut mhc_state = if is_looped {
            crate::special::pseudo_mhc::PseudoMhcState::from_active(n_layers)
        } else {
            None
        };
        for (visit_idx, &phys_idx) in visits.iter().enumerate() {
            let _layer_guard =
                crate::special::rank2_adapter::enter_layer_visit(visit_idx, phys_idx, n_layers);
            if let Some(ext_h) =
                crate::special::external_engram::maybe_apply_residual_hook(phys_idx, &h)
            {
                h = ext_h;
            }
            if let Some(port_h) =
                crate::special::gemma4_12b_ngram_lora_port::maybe_apply_ngram_lora_port(phys_idx, &h)
            {
                h = port_h;
            }
            h = self.layers[phys_idx].forward(&h, &mut caches[visit_idx], mask);
            if let Some(ref mut mhc) = mhc_state {
                h = mhc.after_visit(visit_idx, h);
            }
            if crate::special::layer_embed::after_layer_visit(visit_idx, &h) {
                break;
            }
        }
        if let Some(port_h) =
            crate::special::gemma4_12b_ngram_lora_port::maybe_apply_ngram_lora_port(n_layers, &h)
        {
            h = port_h;
        }
        h = mlxcel_core::generate::select_row(h, row);
        h = self.norm.forward(&h);
        crate::special::layer_embed::record_final_norm(&h);
        if crate::special::layer_embed::should_skip_lm_head() {
            return mlxcel_core::zeros(&[1, 1, 1], mlxcel_core::dtype::FLOAT32);
        }
        let logits = self.lm_head.forward(&h);
        Self::softcap_logits(
            &logits,
            self.output_multiplier,
            self.final_logit_softcapping,
        )
    }

    pub fn softcap_logits(
        logits: &MlxArray,
        output_multiplier: f32,
        final_logit_softcapping: Option<f32>,
    ) -> UniquePtr<MlxArray> {
        let scaled = mlxcel_core::multiply_scalar(logits, output_multiplier);
        match final_logit_softcapping {
            Some(cap) if cap > 0.0 => {
                let divided = mlxcel_core::multiply_scalar(&scaled, 1.0 / cap);
                let capped = mlxcel_core::tanh(&divided);
                mlxcel_core::multiply_scalar(&capped, cap)
            }
            _ => scaled,
        }
    }

    pub fn get_embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_input_ids(input_ids)
    }

    fn embed_input_ids(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let embeddings = self.embed_tokens.forward(input_ids);
        self.embed_norm.forward(&embeddings)
    }

    pub fn make_muse_caches(&self) -> Vec<MuseCache> {
        let n_layers = self.layers.len();
        let visits = crate::special::active_layer_schedule(n_layers)
            .unwrap_or_else(|| (0..n_layers).collect());
        visits
            .into_iter()
            .map(|idx| {
                let layer = &self.layers[idx];
                if layer.use_sliding {
                    MuseCache::Rotating(RotatingKVCache::new(self.sliding_cache_window))
                } else {
                    MuseCache::Standard(KVCache::new_with_mode(self.layer_kv_mode(idx)))
                }
            })
            .collect()
    }

    /// The KV mode layer `layer_idx` stores under the injected table.
    pub(crate) fn layer_kv_mode(&self, layer_idx: usize) -> KVCacheMode {
        self.kv_modes
            .layer_mode(layer_idx, self.layers[layer_idx].use_sliding)
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Evaluates and freezes layers `0..end_layer` once for cached-trunk shallow LoRA VJP.
    pub fn forward_prefix_frozen(
        &self,
        input_ids: &MlxArray,
        end_layer: usize,
    ) -> UniquePtr<MlxArray> {
        let end = end_layer.min(self.layers.len());
        let mut caches = self.make_muse_caches();
        let mut h = self.numerics.residual_input(self.embed_input_ids(input_ids));
        for i in 0..end {
            h = self.layers[i].forward(&h, &mut caches[i], None);
        }
        mlxcel_core::eval(&h);
        h
    }

    /// Runs layers `start_layer..num_layers` + final `MuseRmsNorm` inside a VJP tape.
    pub fn forward_suffix_normed(
        &self,
        h_prefix: &MlxArray,
        start_layer: usize,
    ) -> UniquePtr<MlxArray> {
        let start = start_layer.min(self.layers.len());
        let mut caches = self.make_muse_caches();
        let mut h = mlxcel_core::copy(h_prefix);
        for i in start..self.layers.len() {
            if let Some(port_h) =
                crate::special::gemma4_12b_ngram_lora_port::maybe_apply_ngram_lora_port(i, &h)
            {
                h = port_h;
            }
            h = self.layers[i].forward(&h, &mut caches[i], None);
        }
        if let Some(port_h) =
            crate::special::gemma4_12b_ngram_lora_port::maybe_apply_ngram_lora_port(
                self.layers.len(),
                &h,
            )
        {
            h = port_h;
        }
        self.norm.forward(&h)
    }

    /// Runs physical top-veneer decapitated band `start_layer..=hub_layer` (`[hub_layer+1..L)`,
    /// `final_norm`, `softcap`, and `lm_head` skipped), capturing `(h_mid_seq, h_hub_pass1_seq,
    /// optional_h_hub_microloop_last)` with an optional 1-Token Damped Mid-Core Micro-Loop (`0` output tokens).
    pub(crate) fn forward_deveneered_hub_and_microloop(
        &self,
        h_prefix: &MlxArray,
        start_layer: usize,
        mid_layer: usize,
        hub_layer: usize,
        microloop_beta: Option<f32>,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        Option<UniquePtr<MlxArray>>,
    ) {
        let n_l = self.layers.len();
        let start = start_layer.min(n_l.saturating_sub(1));
        let hub = hub_layer.clamp(start, n_l.saturating_sub(1));
        let mid = mid_layer.clamp(start, hub);
        let mut caches = self.make_muse_caches();
        let mut h = mlxcel_core::copy(h_prefix);
        let mut h_mid_opt: Option<UniquePtr<MlxArray>> = None;
        for i in start..=hub {
            h = self.layers[i].forward(&h, &mut caches[i], None);
            if i == mid {
                h_mid_opt = Some(mlxcel_core::copy(&h));
            }
        }
        let h_mid = h_mid_opt.unwrap_or_else(|| mlxcel_core::copy(&h));
        let h_loop_opt = microloop_beta.map(|beta| {
            let sh = mlxcel_core::array_shape(h_prefix);
            let (b, s, d) = (sh[0], sh[1], sh[2]);
            let h_sp_last = mlxcel_core::slice(h_prefix, &[0, s - 1, 0], &[b, s, d]);
            let h_hb_last = mlxcel_core::slice(&h, &[0, s - 1, 0], &[b, s, d]);
            let h_in2 = mlxcel_core::add(
                &mlxcel_core::multiply_scalar(&h_sp_last, 1.0 - beta),
                &mlxcel_core::multiply_scalar(&h_hb_last, beta),
            );
            if crate::special::ple_trainer::is_autograd_active() {
                let mut h_aug = mlxcel_core::concatenate(h_prefix, &h_in2, 1);
                let mut caches_aug = self.make_muse_caches();
                for i in start..=hub {
                    h_aug = self.layers[i].forward(&h_aug, &mut caches_aug[i], None);
                }
                mlxcel_core::slice(&h_aug, &[0, s, 0], &[b, s + 1, d])
            } else {
                let mut h2 = h_in2;
                for i in start..=hub {
                    h2 = self.layers[i].forward(&h2, &mut caches[i], None);
                }
                h2
            }
        });
        (h_mid, h, h_loop_opt)
    }

    /// Projects normalized `[1, N_sup, H]` hidden rows through `lm_head` + `softcap_logits`.
    pub fn logits_from_normed(&self, normed_h: &MlxArray) -> UniquePtr<MlxArray> {
        let logits = self.lm_head.forward(normed_h);
        Self::softcap_logits(
            &logits,
            self.output_multiplier,
            self.final_logit_softcapping,
        )
    }

    /// Projects normalized `[1, N_sup, H]` hidden rows through `lm_head` WITHOUT softcap (for pre-softcap crowding probes).
    pub fn raw_logits_from_normed(&self, normed_h: &MlxArray) -> UniquePtr<MlxArray> {
        self.lm_head.forward(normed_h)
    }

    /// Returns `(hidden_size, per_layer_is_global_nope)` for white-box `J_LoRA-v2` anatomy gating.
    pub(crate) fn whitebox_anatomy(&self) -> (usize, Vec<bool>) {
        (
            self.hidden_size,
            self.layers.iter().map(|l| !l.use_sliding).collect(),
        )
    }

    /// Extracts a compact `[H, V_sub]` float32 readout matrix in bounded `256`-row chunks (`< 50 MB` transient RAM).
    pub fn build_subvocab_head_weight_t(&self, subvocab_ids: &[i32]) -> UniquePtr<MlxArray> {
        let h_dim = self.hidden_size as i32;
        let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[subvocab_ids.len() as i32]);
        let n_sub = subvocab_ids.len() as i32;
        let step = 256i32;
        let mut chunks: Vec<UniquePtr<MlxArray>> = Vec::new();
        let mut row0 = 0i32;
        while row0 < h_dim {
            let row1 = (row0 + step).min(h_dim);
            let rows = row1 - row0;
            let mut basis = vec![0.0f32; (rows * h_dim) as usize];
            for r in 0..rows {
                basis[(r * h_dim + (row0 + r)) as usize] = 1.0;
            }
            let b_arr = mlxcel_core::from_slice_f32(&basis, &[1, rows, h_dim]);
            let lg = mlxcel_core::astype(&self.lm_head.forward(&b_arr), mlxcel_core::dtype::FLOAT32);
            let sub = mlxcel_core::reshape(&mlxcel_core::take(&lg, &ids_arr, 2), &[rows, n_sub]);
            mlxcel_core::eval(&sub);
            chunks.push(sub);
            row0 = row1;
        }
        let refs: Vec<&MlxArray> = chunks.iter().map(|c| &**c).collect();
        let w_sub_t = mlxcel_core::concatenate_many(&refs, 0);
        mlxcel_core::eval(&w_sub_t);
        mlxcel_core::memory::clear_cache();
        w_sub_t
    }

    /// Extracts Tikhonov-regularized Gauss-Newton right-inverse pre-`final_norm` readout columns (`[H, V_sub]`)
    /// so `self.norm.forward(u)` recovers exact isotropic `W_head[:, subvocab_ids]` without `(1 + w)^2` anisotropy!
    pub fn build_prenorm_subvocab_readout_t(&self, subvocab_ids: &[i32]) -> UniquePtr<MlxArray> {
        let h_dim = self.hidden_size as i32;
        let w_sub_t = self.build_subvocab_head_weight_t(subvocab_ids);
        let ones = mlxcel_core::full_f32(&[1, 1, h_dim], 1.0, mlxcel_core::dtype::FLOAT32);
        let eff_gain_arr = mlxcel_core::astype(&self.norm.forward(&ones), mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&eff_gain_arr);
        let nw_vec = mlxcel_core::utils::array_to_vec_f32(&eff_gain_arr);
        let mut abs_sorted: Vec<f32> = nw_vec.iter().map(|x| x.abs()).collect();
        abs_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_abs = abs_sorted
            .get(abs_sorted.len() / 2)
            .copied()
            .unwrap_or(1.0)
            .max(1e-3);
        let floor = 0.35 * med_abs;
        let inv_vec: Vec<f32> = nw_vec
            .iter()
            .map(|&g| {
                let sgn = if g < 0.0 { -1.0f32 } else { 1.0f32 };
                1.0 / (sgn * g.abs().max(floor))
            })
            .collect();
        let inv_nw = mlxcel_core::from_slice_f32(&inv_vec, &[h_dim, 1]);
        let precond = mlxcel_core::multiply(&inv_nw, &w_sub_t);
        let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&precond), 0, true);
        let eps = mlxcel_core::from_slice_f32(&[1e-8], &[1]);
        let u = mlxcel_core::divide(&precond, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)));
        mlxcel_core::eval(&u);
        mlxcel_core::memory::clear_cache();
        u
    }

    #[allow(dead_code)]
    fn _legacy_chunked_prenorm_unused(&self, subvocab_ids: &[i32]) -> UniquePtr<MlxArray> {
        let h_dim = self.hidden_size as i32;
        let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[subvocab_ids.len() as i32]);
        let n_sub = subvocab_ids.len() as i32;
        let step = 256i32;
        let mut acc_opt: Option<UniquePtr<MlxArray>> = None;
        let mut row0 = 0i32;
        while row0 < h_dim {
            let row1 = (row0 + step).min(h_dim);
            let rows = row1 - row0;
            let mut basis = vec![0.0f32; (rows * h_dim) as usize];
            for r in 0..rows {
                basis[(r * h_dim + (row0 + r)) as usize] = 1.0;
            }
            let b_arr = mlxcel_core::from_slice_f32(&basis, &[1, rows, h_dim]);
            let normed_b = self.norm.forward(&b_arr);
            let lg = mlxcel_core::astype(&self.lm_head.forward(&normed_b), mlxcel_core::dtype::FLOAT32);
            let sub = mlxcel_core::reshape(&mlxcel_core::take(&lg, &ids_arr, 2), &[rows, n_sub]);
            mlxcel_core::eval(&sub);
            acc_opt = Some(match acc_opt {
                None => sub,
                Some(prev) => {
                    let cat = mlxcel_core::concatenate(&prev, &sub, 0);
                    mlxcel_core::eval(&cat);
                    cat
                }
            });
            mlxcel_core::memory::clear_cache();
            row0 = row1;
        }
        let scaled = acc_opt.expect("non-empty hidden_size");
        let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&scaled), 0, true);
        let eps = mlxcel_core::from_slice_f32(&[1e-8], &[1]);
        let u = mlxcel_core::divide(&scaled, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)));
        mlxcel_core::eval(&u);
        u
    }

    /// Differentiable `[N_sup, V_sub]` sub-vocabulary logits with `Muse` multiplier + `tanh` softcap.
    pub fn subvocab_logits_from_normed(
        &self,
        normed_h_2d: &MlxArray,
        w_sub_t: &MlxArray,
        extra_delta_2d: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h_f32 = mlxcel_core::astype(normed_h_2d, mlxcel_core::dtype::FLOAT32);
        let raw = mlxcel_core::matmul(&h_f32, w_sub_t);
        let capped = Self::softcap_logits(
            &raw,
            self.output_multiplier,
            self.final_logit_softcapping,
        );
        match extra_delta_2d {
            Some(d) => mlxcel_core::add(&capped, d),
            None => capped,
        }
    }

    /// 1-pass forward capture (`0` backprop) of selected active zone layers `(K_raw, R(-M) K, V_raw)`
    /// plus unit context key at `gate_layer` (`L_embed`) for `ExternalEngramSidecar::SharedKvHub`.
    pub fn capture_selected_kv_layers_unrotated(
        &self,
        input_ids: &MlxArray,
        active_layers: &[usize],
        gate_layer: usize,
        drop_first_token: bool,
    ) -> crate::special::external_engram::CapturedZoneKv {
        let n_layers = self.layers.len();
        let max_needed = active_layers
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(gate_layer)
            .min(n_layers.saturating_sub(1));
        let mut h = self.embed_input_ids(input_ids);
        let shape = mlxcel_core::array_shape(&h);
        let total_len = shape[1];
        let start_tok = if drop_first_token && total_len > 1 { 1 } else { 0 };
        let m_len = (total_len - start_tok).max(1);
        let h_dim = shape[2];
        let mut caches: Vec<MuseCache> = self
            .layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                if layer.use_sliding {
                    MuseCache::Rotating(RotatingKVCache::new(self.sliding_cache_window))
                } else {
                    MuseCache::Standard(KVCache::new_with_mode(self.layer_kv_mode(idx)))
                }
            })
            .collect();
        let mut per_layer_kv: Vec<
            Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
        > = (0..n_layers).map(|_| None).collect();
        let mut ctx_unit = Vec::new();

        for i in 0..=max_needed {
            let layer = &self.layers[i];
            let want_kv = active_layers.contains(&i);
            let want_gate = i == gate_layer;
            if want_kv || want_gate {
                let h_norm = layer.input_layernorm.forward(&h);
                let v = crate::special::external_engram::extract_unit_gate_vector(
                    &h_norm, start_tok, total_len, h_dim,
                );
                crate::special::external_engram::record_candidate_gate_key(i, v.clone());
                if want_gate {
                    ctx_unit = v;
                }
                if want_kv {
                    let (ku_full, vu_full) = layer.self_attn.project_unrotated_kv(&h_norm);
                    let ks = mlxcel_core::array_shape(&ku_full);
                    let ku = mlxcel_core::slice(
                        &ku_full,
                        &[0, 0, start_tok, 0],
                        &[ks[0], ks[1], total_len, ks[3]],
                    );
                    let vu = mlxcel_core::slice(
                        &vu_full,
                        &[0, 0, start_tok, 0],
                        &[ks[0], ks[1], total_len, ks[3]],
                    );
                    let kp = layer.self_attn.rotate_keys_at_offset(&ku, -m_len);
                    mlxcel_core::eval(&ku);
                    mlxcel_core::eval(&kp);
                    mlxcel_core::eval(&vu);
                    per_layer_kv[i] = Some((ku, kp, vu));
                }
            }
            if i < max_needed {
                h = layer.forward(&h, &mut caches[i], None);
            }
        }
        crate::special::external_engram::CapturedZoneKv {
            mem_tokens: m_len,
            context_key_unit: ctx_unit,
            per_layer_kv,
        }
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &MuseGlimmerTextConfig,
        model_prefix: &str,
        lm_head_prefix: &str,
        eos_token_ids: Vec<i32>,
        suppressed_token_ids: Vec<i32>,
    ) -> Result<Self, String> {
        config.validate()?;
        if config.tie_word_embeddings {
            return Err(
                "Muse Glimmer requires an untied lm_head in the published checkpoint".to_string(),
            );
        }

        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            &format!("{model_prefix}.embed_tokens"),
            config.group_size(),
            config.bits(),
        )?;
        // 1.5 rounds the normed FP32 embedding lookup once to BF16, as the
        // reference's `embed_text` does even when the residual stream is FP32
        // (`residual_input` then upcasts it).
        let numerics = config.numerics;
        let embed_norm =
            MuseRmsNorm::no_weight_rounded(config.rms_norm_eps, numerics.pre_norm_dtype());
        let sliding_cache_window = config.validated_sliding_window()?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(MuseGlimmerDecoderLayer::from_weights(
                weights,
                config,
                i,
                model_prefix,
                get_weight_copy,
                sliding_cache_window,
            )?);
        }
        let norm = MuseRmsNorm::with_numerics(
            get_weight_copy(weights, &format!("{model_prefix}.norm.weight"))?,
            config.rms_norm_eps,
            false,
            numerics.pre_norm_dtype(),
        );
        let lm_head = MuseLinear::lm_head_from_weights(
            weights,
            lm_head_prefix,
            config.group_size(),
            config.bits(),
            numerics,
        )?;

        Ok(Self {
            embed_tokens,
            embed_norm,
            layers,
            norm,
            lm_head,
            sliding_cache_window,
            hidden_size: config.hidden_size,
            vocab_size: config.vocab_size,
            eos_token_ids,
            suppressed_token_ids,
            output_multiplier: config.output_multiplier,
            final_logit_softcapping: config.final_logit_softcapping,
            kv_modes: MuseKvModes::new(
                config.head_dim as i32,
                config.numerics.kv_fq4_group_for_layer(false),
            ),
            numerics,
        })
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, MuseGlimmerTextConfig), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let mut config_value: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let numerics = crate::loading::muse_glimmer_fractional_q4::prepare_glimmer_15_config(
            model_dir,
            &mut config_value,
        )
        .map_err(|err| err.to_string())?;
        inherit_muse_text_quantization(&mut config_value)?;
        let mut config: MuseGlimmerConfig = serde_json::from_value(config_value)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let mut weights = crate::loading::normalize_muse_glimmer_weights(
            crate::models::load_text_weights(model_dir, None)?,
        )
        .map_err(|err| err.to_string())?;
        if let Some(numerics) = numerics {
            config.text_config.numerics = numerics;
            weights =
                crate::loading::muse_glimmer_fractional_q4::convert_fractional_q4_weights(weights)
                    .map_err(|err| err.to_string())?;
        }
        crate::loading::ensure_supported_muse_weight_map(&weights, &config)
            .map_err(|err| err.to_string())?;
        let eos_token_ids = crate::loading::read_eos_token_ids(model_dir);
        let model = Self::from_weights(
            &weights,
            &config.text_config,
            "model.language_model",
            "lm_head",
            if eos_token_ids.is_empty() {
                vec![200_001, 200_008]
            } else {
                eos_token_ids
            },
            vec![
                config.image_token_id.unwrap_or(DEFAULT_IMAGE_TOKEN_ID),
                config.video_token_id.unwrap_or(DEFAULT_VIDEO_TOKEN_ID),
                DEFAULT_PAD_TOKEN_ID,
            ],
        )?;
        Ok((model, config.text_config))
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|weight| mlxcel_core::copy(weight))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

/// Snapshot vocabulary for Muse Glimmer: keeps the `full` / `sliding` segment
/// names written before scheduler-owned migration so stored snapshots restore
/// unchanged (issue #3325).
pub(crate) const MUSE_GLIMMER_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec =
    LayerStateSnapshotSpec {
        family: "muse_glimmer",
        label: "Muse Glimmer",
        encoding: LayerStateEncoding::Windowed {
            standard: "full",
            rotating: "sliding",
        },
    };

pub struct MuseGlimmerTextWrapper {
    model: MuseGlimmerTextModel,
    fallback: RefCell<Vec<LayerState>>,
    /// The checkpoint's image and video marker ids, kept so a text-only load
    /// can refuse a prompt that carries them (#2445).
    image_token_id: i32,
    video_token_id: i32,
}

impl MuseGlimmerTextWrapper {
    pub fn new(model: MuseGlimmerTextModel) -> Self {
        let fallback = RefCell::new(Self::build_layer_state(&model));
        Self {
            model,
            fallback,
            image_token_id: DEFAULT_IMAGE_TOKEN_ID,
            video_token_id: DEFAULT_VIDEO_TOKEN_ID,
        }
    }

    fn layer_kinds_for(model: &MuseGlimmerTextModel) -> Vec<LayerStateKind> {
        model
            .layers
            .iter()
            .map(|layer| {
                if layer.use_sliding {
                    LayerStateKind::sliding(model.sliding_cache_window)
                } else {
                    LayerStateKind::Full
                }
            })
            .collect()
    }

    fn build_layer_state(model: &MuseGlimmerTextModel) -> Vec<LayerState> {
        let kinds = Self::layer_kinds_for(model);
        let n_layers = kinds.len();
        let visits = crate::special::active_layer_schedule(n_layers)
            .unwrap_or_else(|| (0..n_layers).collect());
        visits
            .into_iter()
            .map(|idx| LayerState::new(&kinds[idx], model.layer_kv_mode(idx)))
            .collect()
    }

    fn reset_fallback(&self) {
        *self.fallback.borrow_mut() = Self::build_layer_state(&self.model);
    }

    /// Replace the default image and video marker ids with the checkpoint's
    /// `image_token_id` / `video_token_id`.
    #[must_use]
    pub fn with_media_token_ids(mut self, image_token_id: i32, video_token_id: i32) -> Self {
        self.image_token_id = image_token_id;
        self.video_token_id = video_token_id;
        self
    }

    pub fn inner_text_model(&self) -> &MuseGlimmerTextModel {
        &self.model
    }

    pub fn image_token_id(&self) -> i32 {
        self.image_token_id
    }

    pub fn video_token_id(&self) -> i32 {
        self.video_token_id
    }

    fn forward_fallback(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let n_layers = self.model.num_layers();
        let expected = crate::special::active_layer_schedule(n_layers)
            .map_or(n_layers, |s| s.len());
        let mut state = self.fallback.borrow_mut();
        if state.len() != expected {
            *state = Self::build_layer_state(&self.model);
        }
        self.model
            .forward_rows_with_caches(input_ids, input_embeddings, &mut state, mask, row)
    }

    fn forward_batched_without_sequence_ids(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let b = batch_caches.len();
        if b == 0 {
            return mlxcel_core::zeros(&[0, 1, 1], mlxcel_core::dtype::FLOAT32);
        }
        let shape = mlxcel_core::array_shape(input_ids);
        let row_len = if shape.len() >= 2 { shape[1] } else { 1 };
        if b == 1 {
            return self.forward_fallback(input_ids, None, mask, None);
        }

        let token_0 = mlxcel_core::slice(input_ids, &[0, 0], &[1, row_len]);
        let mut row_caches = Self::build_layer_state(&self.model);
        let mut result =
            self.model
                .forward_rows_with_caches(&token_0, None, &mut row_caches, None, None);
        for i in 1..b {
            let token_i = mlxcel_core::slice(input_ids, &[i as i32, 0], &[i as i32 + 1, row_len]);
            let mut row_caches = Self::build_layer_state(&self.model);
            let logits_i =
                self.model
                    .forward_rows_with_caches(&token_i, None, &mut row_caches, None, None);
            result = mlxcel_core::concatenate(&result, &logits_i, 0);
        }
        result
    }
}

impl LanguageModel for MuseGlimmerTextWrapper {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, None, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, input_embeddings, mask, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        self.forward_fallback(input_ids, None, mask, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        self.forward_fallback(input_ids, input_embeddings, mask, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        Some(self.forward_fallback(input_ids, input_embeddings, mask, Some(last_pos)))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.reset_fallback();
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(Self::layer_kinds_for(&self.model))
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(Self::build_layer_state(&self.model))
    }

    fn make_layer_state_for_schedule(&self, layer_indices: &[usize]) -> Option<Vec<LayerState>> {
        let n_layers = self.model.layers.len();
        let mut out = Vec::with_capacity(layer_indices.len());
        for &phys_idx in layer_indices {
            if phys_idx >= n_layers {
                return None;
            }
            let kind = if self.model.layers[phys_idx].use_sliding {
                LayerStateKind::sliding(self.model.sliding_cache_window)
            } else {
                LayerStateKind::Full
            };
            out.push(LayerState::new(&kind, KVCacheMode::Fp16));
        }
        Some(out)
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(MUSE_GLIMMER_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let n_layers = self.model.layers.len();
        let expected_visits =
            crate::special::active_layer_schedule(n_layers).map_or(n_layers, |s| s.len());
        let shape =
            validate_layer_state_forward("Muse Glimmer", expected_visits, request, rows)?;
        if let [state] = rows {
            return Ok(self.model.forward_rows_with_caches(
                request.input_ids,
                request.input_embeddings,
                state,
                request.mask,
                request.last_pos,
            ));
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "Muse Glimmer forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut result: Option<UniquePtr<MlxArray>> = None;
        for (row_idx, state) in rows.iter_mut().enumerate() {
            let input = mlxcel_core::slice(
                request.input_ids,
                &[row_idx as i32, 0],
                &[row_idx as i32 + 1, shape[1]],
            );
            let logits = self
                .model
                .forward_rows_with_caches(&input, None, state, None, None);
            result = Some(match result {
                Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                None => logits,
            });
        }
        result.ok_or_else(|| "Muse Glimmer forward: empty batch".to_string())
    }

    /// Global layers store Q4 under an injected `q4` table and FP16 otherwise;
    /// sliding layers always keep an FP16 ring (issue #4134).
    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.model.kv_modes.set(modes);
        self.reset_fallback();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.model.kv_modes.injected()
    }

    /// The real storage of every layer, so the server neither falls back to
    /// the configured table (issue #2790) nor counts a sliding layer as Q4.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        Some(
            (0..self.model.layers.len())
                .map(|idx| Some(self.model.layer_kv_mode(idx)))
                .collect(),
        )
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        self.model.suppressed_token_ids.clone()
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.model.get_embed_tokens(input_ids))
    }

    /// The RAW embedding table, not the `embed_norm`-wrapped lookup that
    /// [`Self::embed_tokens`] applies: the Muse Glimmer assistant drafter
    /// (issue #1343) embeds its draft block through this and runs its own
    /// norms.
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.model.embed_tokens.clone_shared())
    }

    /// The untied head, with no `output_multiplier` and no
    /// `final_logit_softcapping` behind it; those stay on the target's own
    /// verify logits.
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.model.lm_head.inner().clone_shared())
    }

    /// The `DFlash2DraftModel` drafters read each tap layer's residual output
    /// and run their whole trained block (issue #4133).
    fn feeds_dflash2_layer_outputs(&self) -> bool {
        true
    }

    fn reset_runtime_state(&self) {
        self.reset_fallback();
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        true
    }

    /// Every layer builds its own causal mask, windowed on the sliding layers,
    /// when no mask is passed; the padding sits after the real tokens and is
    /// trimmed. The explicit padded-prefill mask is sized for the full key axis,
    /// which a sliding layer's rotating cache does not return once a resumed
    /// prefill trims it to the window (#3797).
    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state("Muse Glimmer", &self.fallback, seq, excess)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_without_sequence_ids(input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        self.forward_batched_without_sequence_ids(input_ids, batch_caches, mask)
    }
}

#[cfg(test)]
#[path = "muse_glimmer_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "muse_glimmer_speculative_tests.rs"]
mod speculative_tests;

#[cfg(test)]
#[path = "muse_glimmer_verify_rows_tests.rs"]
mod verify_rows_tests;
