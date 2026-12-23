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

//! Kakao Kanana-2-O text decoder (`model_type: "kanana2_o"` / `"kanana2_o_text"`).
//!
//! Pre-norm GQA + SwiGLU decoder mixing 3:1 `sliding_attention` (plain RoPE,
//! `window = 1024`) and `full_attention` (YaRN RoPE, `factor = 40.0`,
//! `original_max_position_embeddings = 4096`) layers with per-head Q/K RMSNorm
//! and tied `embed_tokens` / `lm_head`. Wired with white-box `Rank2Adapter`,
//! layer-schedule looping, and `PseudoMhcState` hooks.

use crate::models::model_owned::{
    refuse_scheduler_owned_sequence_id, trim_fallback_layer_state, validate_layer_state_forward,
};
use crate::models::muse_glimmer_cache::MuseLayerCache;
use crate::models::rope_utils::{RopeScalingKind, RopeScalingSpec};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId,
};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

pub const DEFAULT_KANANA2O_EOS_TOKEN_ID: i32 = 128_010;
pub const DEFAULT_KANANA2O_PAD_TOKEN_ID: i32 = 128_001;
pub const DEFAULT_KANANA2O_IMAGE_TOKEN_ID: i32 = 128_020;
pub const DEFAULT_KANANA2O_VIDEO_TOKEN_ID: i32 = 128_021;
pub const DEFAULT_KANANA2O_AUDIO_TOKEN_ID: i32 = 128_036;

#[derive(Debug, Clone, Deserialize)]
pub struct Kanana2OQuantization {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Kanana2ORopeEntry {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(flatten)]
    pub scaling: serde_json::Map<String, Value>,
}

impl Kanana2ORopeEntry {
    pub fn scaling_spec(&self) -> Option<RopeScalingSpec> {
        let has_scheme = ["rope_type", "type"]
            .iter()
            .any(|key| self.scaling.get(*key).is_some_and(|v| !v.is_null()));
        has_scheme.then(|| RopeScalingSpec::from_lookup(|key| self.scaling.get(key)))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Kanana2OTextConfig {
    #[serde(default = "default_text_model_type")]
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_true")]
    pub use_sliding_window: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub rope_parameters: HashMap<String, Kanana2ORopeEntry>,
    #[serde(default)]
    pub eos_token_id: Option<Value>,
    #[serde(default)]
    pub pad_token_id: Option<i32>,
    #[serde(default)]
    pub quantization: Option<Kanana2OQuantization>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Kanana2OEnvelopeConfig {
    pub text_config: Kanana2OTextConfig,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub image_token_id: Option<i32>,
    #[serde(default)]
    pub video_token_id: Option<i32>,
    #[serde(default)]
    pub audio_token_id: Option<i32>,
    #[serde(default)]
    pub quantization: Option<Kanana2OQuantization>,
}

fn default_text_model_type() -> String {
    "kanana2_o_text".to_string()
}
fn default_head_dim() -> usize {
    128
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_max_position_embeddings() -> usize {
    32_768
}
fn default_sliding_window() -> usize {
    1024
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_true() -> bool {
    true
}

impl Kanana2OTextConfig {
    pub fn group_size(&self) -> i32 {
        self.quantization.as_ref().map_or(64, |q| q.group_size)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map_or(4, |q| q.bits)
    }

    pub fn validate(&self) -> Result<i32, String> {
        if let Some(q) = &self.quantization {
            mlxcel_core::layers::validate_quantization_params(q.group_size, q.bits)
                .map_err(|err| format!("Kanana-2-O {err}"))?;
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > 1024 {
            return Err(format!(
                "Kanana-2-O num_hidden_layers ({}) must be in 1..=1024",
                self.num_hidden_layers
            ));
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err("Kanana-2-O attention and KV head counts must be non-zero".to_string());
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "Kanana-2-O attention heads ({}) must be divisible by KV heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if !self.layer_types.is_empty() && self.layer_types.len() != self.num_hidden_layers {
            return Err(format!(
                "Kanana-2-O layer_types length ({}) must equal num_hidden_layers ({})",
                self.layer_types.len(),
                self.num_hidden_layers
            ));
        }
        for (idx, lt) in self.layer_types.iter().enumerate() {
            if lt != "sliding_attention" && lt != "full_attention" {
                return Err(format!(
                    "Kanana-2-O layer {idx} has unsupported layer_type {lt:?}"
                ));
            }
        }
        let win = i32::try_from(self.sliding_window)
            .map_err(|_| "Kanana-2-O sliding_window overflows i32".to_string())?;
        if win <= 0 {
            return Err("Kanana-2-O sliding_window must be positive".to_string());
        }
        Ok(win)
    }

    pub fn layer_type(&self, layer_idx: usize) -> &str {
        self.layer_types
            .get(layer_idx)
            .map(String::as_str)
            .unwrap_or("full_attention")
    }

    pub fn is_sliding_layer(&self, layer_idx: usize) -> bool {
        self.use_sliding_window && self.layer_type(layer_idx) == "sliding_attention"
    }

    pub fn rope_for_layer(&self, layer_idx: usize) -> (f32, RopeScalingKind) {
        let lt = self.layer_type(layer_idx);
        if let Some(entry) = self.rope_parameters.get(lt) {
            let theta = crate::models::rope_overrides::resolve_base(entry.rope_theta);
            let spec = entry.scaling_spec();
            let kind = RopeScalingKind::resolve(
                spec.as_ref(),
                self.head_dim,
                entry.rope_theta,
                Some(self.max_position_embeddings as f32),
                "kanana2_o",
            );
            (theta, kind)
        } else {
            let theta = crate::models::rope_overrides::resolve_base(self.rope_theta);
            let kind = RopeScalingKind::resolve(
                None,
                self.head_dim,
                self.rope_theta,
                Some(self.max_position_embeddings as f32),
                "kanana2_o",
            );
            (theta, kind)
        }
    }
}

struct Kanana2OAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
    rope_scale: f32,
    rope_freqs: Option<UniquePtr<MlxArray>>,
    rope_mscale: f32,
    sliding_window: i32,
}

impl Kanana2OAttention {
    fn forward<C: MuseLayerCache>(
        &self,
        x: &MlxArray,
        cache: &mut C,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];
        let offset = cache.offset();

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let (q, k) = match self.rope_freqs.as_ref() {
            Some(freqs) => {
                let (q, k) = if self.rope_mscale != 1.0 {
                    (
                        mlxcel_core::multiply_scalar(&q, self.rope_mscale),
                        mlxcel_core::multiply_scalar(&k, self.rope_mscale),
                    )
                } else {
                    (q, k)
                };
                (
                    mlxcel_core::fast_rope_with_freqs(
                        &q,
                        self.head_dim,
                        false,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                    mlxcel_core::fast_rope_with_freqs(
                        &k,
                        self.head_dim,
                        false,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                )
            }
            None => (
                mlxcel_core::fast_rope(
                    &q,
                    self.head_dim,
                    false,
                    self.rope_theta,
                    self.rope_scale,
                    offset,
                ),
                mlxcel_core::fast_rope(
                    &k,
                    self.head_dim,
                    false,
                    self.rope_theta,
                    self.rope_scale,
                    offset,
                ),
            ),
        };

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);
        let (cache_k, cache_v) = if crate::special::external_engram::current_layer_has_active_kv() {
            crate::special::external_engram::maybe_prepend_layer_kv_current(
                x,
                cache_k,
                cache_v,
                &|k_raw, neg_off| self.rotate_keys_at_offset(k_raw, neg_off),
            )
        } else {
            (cache_k, cache_v)
        };
        let attn_out = if mask.is_none() {
            mlxcel_core::causal_attention(
                &q,
                &cache_k,
                &cache_v,
                self.scale,
                0.0,
                self.sliding_window,
            )
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            // SAFETY: q/cache_k/cache_v have compatible 4D attention shapes and
            // mask_ptr borrows `mask` for the duration of this call.
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    mask_ptr,
                    0.0,
                    self.sliding_window,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        self.o_proj.forward(&attn_out)
    }

    fn rotate_keys_at_offset(&self, k_unrot: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        match self.rope_freqs.as_ref() {
            Some(freqs) => {
                let k_scaled;
                let k_in: &MlxArray = if self.rope_mscale != 1.0 {
                    k_scaled = mlxcel_core::multiply_scalar(k_unrot, self.rope_mscale);
                    &k_scaled
                } else {
                    k_unrot
                };
                crate::special::external_engram::pure_rope_half_rotate_with_freqs(
                    k_in,
                    self.head_dim,
                    self.rope_scale,
                    offset,
                    freqs,
                )
            }
            None => crate::special::external_engram::pure_rope_half_rotate(
                k_unrot,
                self.head_dim,
                self.rope_theta,
                self.rope_scale,
                false,
                offset,
            ),
        }
    }

    fn project_unrotated_kv(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);
        let k = self.k_norm.forward(&k);
        (
            mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]),
            mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]),
        )
    }

    fn from_weights(
        weights: &WeightMap,
        config: &Kanana2OTextConfig,
        layer_idx: usize,
        prefix: &str,
        sliding_cache_window: i32,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        let (rope_theta, rope_kind) = config.rope_for_layer(layer_idx);
        let rope_scale = rope_kind.scale();
        let rope_mscale = rope_kind.attn_scale();
        let rope_freqs = match rope_kind {
            RopeScalingKind::Llama3 { freqs } | RopeScalingKind::Yarn { freqs, .. } => Some(freqs),
            RopeScalingKind::Default | RopeScalingKind::Linear { .. } => None,
        };
        Ok(Self {
            q_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_proj"),
                group_size,
                bits,
            )?,
            k_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.k_proj"),
                group_size,
                bits,
            )?,
            v_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.v_proj"),
                group_size,
                bits,
            )?,
            o_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.o_proj"),
                group_size,
                bits,
            )?,
            q_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.q_norm.weight"))?,
                config.rms_norm_eps,
            ),
            k_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.k_norm.weight"))?,
                config.rms_norm_eps,
            ),
            num_heads: config.num_attention_heads as i32,
            num_kv_heads: config.num_key_value_heads as i32,
            head_dim: config.head_dim as i32,
            scale: (config.head_dim as f32).powf(-0.5),
            rope_theta,
            rope_scale,
            rope_freqs,
            rope_mscale,
            sliding_window: if config.is_sliding_layer(layer_idx) {
                sliding_cache_window
            } else {
                0
            },
        })
    }
}

struct Kanana2OMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl Kanana2OMlp {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &Kanana2OTextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                group_size,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.up_proj"),
                group_size,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                group_size,
                bits,
            )?,
        })
    }
}

struct Kanana2ODecoderLayer {
    self_attn: Kanana2OAttention,
    mlp: Kanana2OMlp,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    use_sliding: bool,
}

impl Kanana2ODecoderLayer {
    fn forward<C: MuseLayerCache>(
        &self,
        x: &MlxArray,
        cache: &mut C,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let residual = mlxcel_core::copy(x);
        let h = self.input_layernorm.forward(x);
        let h = self.self_attn.forward(&h, cache, mask);
        let h = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Attn,
            h,
        );
        let h = mlxcel_core::add(&residual, &h);

        let residual = mlxcel_core::copy(&h);
        let h = self.post_attention_layernorm.forward(&h);
        let h = self.mlp.forward(&h);
        let h = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Mlp,
            h,
        );
        mlxcel_core::add(&residual, &h)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &Kanana2OTextConfig,
        layer_idx: usize,
        model_prefix: &str,
        sliding_cache_window: i32,
    ) -> Result<Self, String> {
        let prefix = format!("{model_prefix}.layers.{layer_idx}");
        let self_attn = Kanana2OAttention::from_weights(
            weights,
            config,
            layer_idx,
            &format!("{prefix}.self_attn"),
            sliding_cache_window,
        )?;
        let mlp = Kanana2OMlp::from_weights(weights, config, &format!("{prefix}.mlp"))?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.input_layernorm.weight"))?,
                config.rms_norm_eps,
            ),
            post_attention_layernorm: RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                )?,
                config.rms_norm_eps,
            ),
            use_sliding: config.is_sliding_layer(layer_idx),
        })
    }
}

pub struct Kanana2OTextModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<Kanana2ODecoderLayer>,
    norm: RMSNorm,
    lm_head: UnifiedLinear,
    sliding_cache_window: i32,
    eos_token_ids: Vec<i32>,
    suppressed_token_ids: Vec<i32>,
}

impl Kanana2OTextModel {
    fn forward_rows_with_caches<C: MuseLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if input_embeddings.is_none() && crate::special::external_engram::is_external_engram_active() {
            crate::special::external_engram::observe_gemma4_forward_tokens(input_ids);
        }
        if input_embeddings.is_none()
            && crate::special::gemma4_12b_ngram_lora_port::is_ngram_lora_port_active()
        {
            crate::special::gemma4_12b_ngram_lora_port::observe_gemma4_port_tokens(input_ids);
        }
        let mut h = match input_embeddings {
            Some(embeds) => mlxcel_core::copy(embeds),
            None => self.embed_tokens.forward(input_ids),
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
            if let Some(ext_h) = crate::special::external_engram::maybe_apply_residual_hook(phys_idx, &h) {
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
        self.lm_head.forward(&h)
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Evaluates and freezes layers `0..end_layer` once for cached-trunk shallow LoRA VJP.
    pub fn forward_prefix_frozen(
        &self,
        input_ids: &MlxArray,
        end_layer: usize,
    ) -> UniquePtr<MlxArray> {
        let end = end_layer.min(self.layers.len());
        let mut caches = Kanana2OTextWrapper::build_layer_state(self);
        let mut h = self.embed_tokens.forward(input_ids);
        for i in 0..end {
            h = self.layers[i].forward(&h, &mut caches[i], None);
        }
        mlxcel_core::eval(&h);
        h
    }

    /// Runs layers `start_layer..num_layers` + final `RMSNorm` inside a VJP tape.
    pub fn forward_suffix_normed(
        &self,
        h_prefix: &MlxArray,
        start_layer: usize,
    ) -> UniquePtr<MlxArray> {
        let start = start_layer.min(self.layers.len());
        let mut caches = Kanana2OTextWrapper::build_layer_state(self);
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

    /// Projects normalized `[1, N_sup, H]` hidden rows to vocabulary logits.
    pub fn logits_from_normed(&self, normed_h: &MlxArray) -> UniquePtr<MlxArray> {
        self.lm_head.forward(normed_h)
    }

    /// Extracts unit-RMS pre-`final_norm` readout columns (`[H, V_sub]`) incorporating `self.norm`.
    pub fn build_prenorm_subvocab_readout_t(&self, subvocab_ids: &[i32]) -> UniquePtr<MlxArray> {
        let z_in = mlxcel_core::from_slice_i32(&[0], &[1, 1]);
        let h_dim = mlxcel_core::array_shape(&self.embed_tokens.forward(&z_in))[2];
        let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[subvocab_ids.len() as i32]);
        let mut chunks: Vec<UniquePtr<MlxArray>> = Vec::new();
        let step = 256i32;
        let mut row0 = 0i32;
        while row0 < h_dim {
            let row1 = (row0 + step).min(h_dim);
            let rows = row1 - row0;
            let mut basis = vec![0.0f32; (rows * h_dim) as usize];
            for r in 0..rows {
                basis[(r * h_dim + (row0 + r)) as usize] = 1.0;
            }
            let b_arr = mlxcel_core::from_slice_f32(&basis, &[1, rows, h_dim]);
            let normed = self.norm.forward(&b_arr);
            let lg = mlxcel_core::astype(&self.lm_head.forward(&normed), mlxcel_core::dtype::FLOAT32);
            let sub = mlxcel_core::reshape(
                &mlxcel_core::take(&lg, &ids_arr, 2),
                &[rows, subvocab_ids.len() as i32],
            );
            mlxcel_core::eval(&sub);
            chunks.push(sub);
            row0 = row1;
        }
        let refs: Vec<&MlxArray> = chunks.iter().map(|c| &**c).collect();
        let scaled = mlxcel_core::concatenate_many(&refs, 0);
        let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&scaled), 0, true);
        let eps = mlxcel_core::from_slice_f32(&[1e-8], &[1]);
        let u = mlxcel_core::divide(&scaled, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)));
        mlxcel_core::eval(&u);
        mlxcel_core::memory::clear_cache();
        u
    }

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
        let mut h = self.embed_tokens.forward(input_ids);
        let shape = mlxcel_core::array_shape(&h);
        let total_len = shape[1];
        let start_tok = if drop_first_token && total_len > 1 { 1 } else { 0 };
        let m_len = (total_len - start_tok).max(1);
        let h_dim = shape[2];
        let mut caches = Kanana2OTextWrapper::build_layer_state(self);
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
                if want_gate {
                    let span = mlxcel_core::slice(&h_norm, &[0, start_tok, 0], &[1, total_len, h_dim]);
                    let hf = mlxcel_core::astype(&span, mlxcel_core::dtype::FLOAT32);
                    let hm = mlxcel_core::mean_axis(&hf, 1, false);
                    mlxcel_core::eval(&hm);
                    let mut v = mlxcel_core::utils::array_to_vec_f32(&hm);
                    let norm = v
                        .iter()
                        .map(|&x| (x as f64) * (x as f64))
                        .sum::<f64>()
                        .sqrt()
                        .max(1e-12);
                    for x in &mut v {
                        *x = ((*x as f64) / norm) as f32;
                    }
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
        config: &Kanana2OTextConfig,
        eos_token_ids: Vec<i32>,
        suppressed_token_ids: Vec<i32>,
    ) -> Result<Self, String> {
        let sliding_cache_window = config.validate()?;
        let model_prefix = if weights.contains_key("model.language_model.embed_tokens.weight")
            || weights.contains_key("model.language_model.embed_tokens.scales")
        {
            "model.language_model"
        } else if weights.contains_key("language_model.model.embed_tokens.weight")
            || weights.contains_key("language_model.model.embed_tokens.scales")
        {
            "language_model.model"
        } else {
            "model"
        };

        let embed_prefix = format!("{model_prefix}.embed_tokens");
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, &embed_prefix, config.group_size(), config.bits())?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(Kanana2ODecoderLayer::from_weights(
                weights,
                config,
                i,
                model_prefix,
                sliding_cache_window,
            )?);
        }

        let norm = RMSNorm::new(
            get_weight_copy(weights, &format!("{model_prefix}.norm.weight"))?,
            config.rms_norm_eps,
        );

        let has_untied_head =
            weights.contains_key("lm_head.weight") || weights.contains_key("lm_head.scales");
        let lm_head_prefix = if !config.tie_word_embeddings && has_untied_head {
            "lm_head"
        } else if config.tie_word_embeddings {
            embed_prefix.as_str()
        } else if has_untied_head {
            "lm_head"
        } else {
            embed_prefix.as_str()
        };
        let lm_head = UnifiedLinear::from_weights(
            weights,
            lm_head_prefix,
            config.group_size(),
            config.bits(),
        )?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            sliding_cache_window,
            eos_token_ids,
            suppressed_token_ids,
        })
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, Kanana2OTextConfig), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let raw_val: Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;

        let (mut text_config, suppressed) = if raw_val.get("text_config").is_some() {
            let env: Kanana2OEnvelopeConfig = serde_json::from_value(raw_val)
                .map_err(|e| format!("Failed to parse Kanana-2-O config.json: {e}"))?;
            let mut tc = env.text_config;
            if tc.quantization.is_none() {
                tc.quantization = env.quantization;
            }
            if let Some(tie) = env.tie_word_embeddings {
                tc.tie_word_embeddings = tie;
            }
            let suppressed = vec![
                env.image_token_id.unwrap_or(DEFAULT_KANANA2O_IMAGE_TOKEN_ID),
                env.video_token_id.unwrap_or(DEFAULT_KANANA2O_VIDEO_TOKEN_ID),
                env.audio_token_id.unwrap_or(DEFAULT_KANANA2O_AUDIO_TOKEN_ID),
                tc.pad_token_id.unwrap_or(DEFAULT_KANANA2O_PAD_TOKEN_ID),
            ];
            (tc, suppressed)
        } else {
            let tc: Kanana2OTextConfig = serde_json::from_value(raw_val)
                .map_err(|e| format!("Failed to parse Kanana-2-O text config.json: {e}"))?;
            let suppressed = vec![
                DEFAULT_KANANA2O_IMAGE_TOKEN_ID,
                DEFAULT_KANANA2O_VIDEO_TOKEN_ID,
                DEFAULT_KANANA2O_AUDIO_TOKEN_ID,
                tc.pad_token_id.unwrap_or(DEFAULT_KANANA2O_PAD_TOKEN_ID),
            ];
            (tc, suppressed)
        };

        let mut eos_token_ids = crate::loading::read_eos_token_ids(model_dir);
        for id in crate::models::parse_optional_eos_token_ids(&text_config.eos_token_id) {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.push(DEFAULT_KANANA2O_EOS_TOKEN_ID);
        }
        text_config.eos_token_id = None;

        let weights = crate::loading::load_vlm_weights_common_filtered_canonical(model_dir, |key| {
            key.starts_with("model.language_model.")
                || key.starts_with("language_model.")
                || key.starts_with("lm_head.")
                || (key.starts_with("model.")
                    && !key.starts_with("model.visual.")
                    && !key.starts_with("model.audio_tower."))
        })
        .map_err(|e| e.to_string())?;

        let model = Self::from_weights(&weights, &text_config, eos_token_ids, suppressed)?;
        Ok((model, text_config))
    }

    pub fn load_wrapper<P: AsRef<Path>>(model_dir: P) -> Result<Kanana2OTextWrapper, String> {
        let (model, _) = Self::load(model_dir)?;
        Ok(Kanana2OTextWrapper::new(model))
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|weight| mlxcel_core::copy(weight))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

pub(crate) const KANANA2O_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "kanana2_o",
    label: "Kanana-2-O",
    encoding: LayerStateEncoding::Windowed {
        standard: "full",
        rotating: "sliding",
    },
};

pub struct Kanana2OTextWrapper {
    model: Kanana2OTextModel,
    fallback: RefCell<Vec<LayerState>>,
}

impl Kanana2OTextWrapper {
    pub fn inner_text_model(&self) -> &Kanana2OTextModel {
        &self.model
    }

    pub fn new(model: Kanana2OTextModel) -> Self {
        let fallback = RefCell::new(Self::build_layer_state(&model));
        Self { model, fallback }
    }

    fn layer_kinds_for(model: &Kanana2OTextModel) -> Vec<LayerStateKind> {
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

    fn build_layer_state(model: &Kanana2OTextModel) -> Vec<LayerState> {
        Self::layer_kinds_for(model)
            .into_iter()
            .map(|kind| LayerState::new(&kind, KVCacheMode::Fp16))
            .collect()
    }

    fn reset_fallback(&self) {
        *self.fallback.borrow_mut() = Self::build_layer_state(&self.model);
    }

    fn forward_fallback(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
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

impl LanguageModel for Kanana2OTextWrapper {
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
            refuse_scheduler_owned_sequence_id("Kanana-2-O", seq_id);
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
            refuse_scheduler_owned_sequence_id("Kanana-2-O", seq_id);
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
            refuse_scheduler_owned_sequence_id("Kanana-2-O", seq_id);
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
        Some(KANANA2O_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let n_layers = self.model.layers.len();
        let expected_visits =
            crate::special::active_layer_schedule(n_layers).map_or(n_layers, |s| s.len());
        let shape = validate_layer_state_forward("Kanana-2-O", expected_visits, request, rows)?;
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
                "Kanana-2-O forward: a multi-row batch takes token ids and returns every position"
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
        result.ok_or_else(|| "Kanana-2-O forward: empty batch".to_string())
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.model.layers.len(), |_| {
            LayerStateKind::Full
        })
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        self.model.suppressed_token_ids.clone()
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.model.embed_tokens.forward(input_ids))
    }

    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.model.embed_tokens.clone_shared())
    }

    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.model.lm_head.clone_shared())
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

    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state("Kanana-2-O", &self.fallback, seq, excess)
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
            refuse_scheduler_owned_sequence_id("Kanana-2-O", seq_id);
        }
        self.forward_batched_without_sequence_ids(input_ids, batch_caches, mask)
    }
}
