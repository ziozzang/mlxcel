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

//! Qwen3 model implementation using mlxcel-core
//!
//! Key differences from Llama:
//! - Q/K normalization (RMSNorm after projection, before RoPE)
//! - Explicit head_dim in config

use mlxcel_core::cache::BatchedAttentionMetadata;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{FusedQKVLinear, KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::pipeline_hint;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use crate::models::rope_utils::{
    RopeScalingKind, RopeScalingSpec, deserialize_lifting_rope_parameters,
};
use crate::models::speculative_exactness_diag as diag;

// Configuration.
//
// `remote = "Self"` turns the derive into the inherent `ModelArgs::deserialize`
// used by the hand-written `Deserialize` impl below, which first lifts a
// transformers 5 `rope_parameters` block into the flat keys (#2384).
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default)]
    pub rope_scaling: Option<HashMap<String, serde_json::Value>>,

    /// Checkpoint name used only to key and label RoPE fallback diagnostics.
    #[serde(skip)]
    pub checkpoint_label: Option<String>,

    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    /// ModelOpt `quantization_config`, read only to recover the NVFP4 group
    /// size when no mlx-lm `quantization` block exists (issue #2444).
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
}

impl<'de> Deserialize<'de> for ModelArgs {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_lifting_rope_parameters(deserializer, ModelArgs::deserialize)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_rope_theta() -> f32 {
    10000.0
}

fn default_tie_word_embeddings() -> bool {
    true
}

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .or_else(|| {
                crate::models::sanitize::modelopt_nvfp4_group_size(
                    self.quantization_config.as_ref(),
                )
            })
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    pub fn set_checkpoint_label(&mut self, model_dir: &Path) {
        self.checkpoint_label = model_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|name| !name.is_empty());
    }

    pub fn model_label(&self) -> &str {
        self.checkpoint_label.as_deref().unwrap_or(&self.model_type)
    }

    /// Resolve `rope_scaling` for Qwen3 attention.
    ///
    /// Unsupported or malformed schemes warn and keep the unscaled table rather
    /// than failing the load because MiniCPM-o parses arbitrary full configs
    /// into this args type through `loading/vlm_special.rs`.
    pub fn rope_scaling_kind(&self) -> RopeScalingKind {
        let spec = self
            .rope_scaling
            .as_ref()
            .map(|block| RopeScalingSpec::from_lookup(|key| block.get(key)));
        RopeScalingKind::resolve(
            spec.as_ref(),
            self.head_dim,
            self.rope_theta,
            self.max_position_embeddings.map(|n| n as f32),
            self.model_label(),
        )
    }
}

// Attention with Q/K Normalization.
pub struct Attention {
    /// Fused QKV projection: Q, K, V weights concatenated along output dim.
    pub qkv_proj: FusedQKVLinear,
    pub o_proj: UnifiedLinear,
    pub q_norm: RMSNorm, // Q normalization
    pub k_norm: RMSNorm, // K normalization
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope_dims: i32,
    pub rope_base: f32,
    pub rope_scale: f32,
    pub rope_freqs: Option<UniquePtr<MlxArray>>,
    /// YaRN attention-magnitude multiplier applied to Q and K before the
    /// rotation (#1472). `1.0` (a skipped multiply) for every other scheme.
    pub rope_mscale: f32,
}

impl Attention {
    /// The Qwen3 fused Q/K-norm launcher accepts a linear position scale, but
    /// it cannot accept a precomputed frequency table.
    fn fused_qk_norm_launcher_usable(&self) -> bool {
        self.rope_freqs.is_none()
    }

    pub fn rotate_keys_at_offset(&self, k_unrot: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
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
                    self.rope_dims,
                    self.rope_scale,
                    offset,
                    freqs,
                )
            }
            None => crate::special::external_engram::pure_rope_half_rotate(
                k_unrot,
                self.rope_dims,
                self.rope_base,
                self.rope_scale,
                false,
                offset,
            ),
        }
    }

    pub fn project_unrotated_kv(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let (_, k, v) = self.qkv_proj.forward(x);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);
        let k = self.k_norm.forward(&k);
        (
            mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]),
            mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]),
        )
    }

    fn apply_rope(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offset: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self.rope_freqs.as_ref() {
            Some(freqs) => {
                // YaRN magnitude correction (#1472): Q and K scale by
                // `rope_mscale` before the rotation so scores carry mscale^2.
                // At 1.0 the multiply is skipped and the graph is unchanged.
                let (q_scaled, k_scaled);
                let (q, k): (&MlxArray, &MlxArray) = if self.rope_mscale != 1.0 {
                    q_scaled = mlxcel_core::multiply_scalar(q, self.rope_mscale);
                    k_scaled = mlxcel_core::multiply_scalar(k, self.rope_mscale);
                    (&q_scaled, &k_scaled)
                } else {
                    (q, k)
                };
                (
                    mlxcel_core::fast_rope_with_freqs(
                        q,
                        self.rope_dims,
                        false,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                    mlxcel_core::fast_rope_with_freqs(
                        k,
                        self.rope_dims,
                        false,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                )
            }
            None => (
                mlxcel_core::fast_rope(
                    q,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    self.rope_scale,
                    offset,
                ),
                mlxcel_core::fast_rope(
                    k,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    self.rope_scale,
                    offset,
                ),
            ),
        }
    }

    fn apply_rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self.rope_freqs.as_ref() {
            Some(freqs) => {
                // Same YaRN magnitude correction as `apply_rope` (#1472).
                let (q_scaled, k_scaled);
                let (q, k): (&MlxArray, &MlxArray) = if self.rope_mscale != 1.0 {
                    q_scaled = mlxcel_core::multiply_scalar(q, self.rope_mscale);
                    k_scaled = mlxcel_core::multiply_scalar(k, self.rope_mscale);
                    (&q_scaled, &k_scaled)
                } else {
                    (q, k)
                };
                (
                    mlxcel_core::fast_rope_batched_with_freqs(
                        q,
                        self.rope_dims,
                        false,
                        self.rope_scale,
                        offsets,
                        freqs,
                    ),
                    mlxcel_core::fast_rope_batched_with_freqs(
                        k,
                        self.rope_dims,
                        false,
                        self.rope_scale,
                        offsets,
                        freqs,
                    ),
                )
            }
            None => (
                mlxcel_core::fast_rope_batched(
                    q,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    self.rope_scale,
                    offsets,
                ),
                mlxcel_core::fast_rope_batched(
                    k,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    self.rope_scale,
                    offsets,
                ),
            ),
        }
    }

    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_traced(0, x, cache, mask)
    }

    /// [`Self::forward`] that records its stages under `layer` when a
    /// block-versus-chain capture scope is open (`speculative_exactness_diag`,
    /// issue #4121): the post-RoPE keys and the values this step appends, the
    /// attention output before `o_proj`, and `o_proj`'s output. Outside a
    /// scope each record is one thread-local read.
    fn forward_traced(
        &self,
        layer: usize,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];
        let offset = cache.offset;

        // On decode (l == 1) collapse the QKV projection, split, Q/K RMSNorm and
        // RoPE into one fused C++ kernel to cut per-token op count (#326). The
        // norm reduces over head_dim, which the head transpose leaves untouched,
        // so the fused result matches the graph path below. Prefill (l > 1),
        // non-quantized weights (the kernel returns None), and
        // MLXCEL_FUSED_QK_NORM=0 all take the graph path. Frequency-table
        // rope_scaling schemes also take the graph path because this launcher
        // can consume a linear scale but not a table.
        let fused = if l == 1
            && !crate::special::ple_trainer::is_autograd_active()
            && mlxcel_core::layers::fused_qk_norm_enabled()
            && self.fused_qk_norm_launcher_usable()
        {
            self.qkv_proj.forward_split_norm_rope_quantized(
                x,
                &self.q_norm,
                &self.k_norm,
                self.rope_dims,
                self.rope_base,
                self.rope_scale,
                offset,
            )
        } else {
            None
        };

        let (q, k, v) = if let Some((q, k, v)) = fused {
            (q, k, v)
        } else {
            // Fused QKV projection: single matmul → split into Q, K, V
            let (q, k, v) = self.qkv_proj.forward(x);

            // Reshape to [batch, seq_len, n_heads, head_dim]
            let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
            let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
            let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

            // Apply Q/K normalization BEFORE transpose
            let q = self.q_norm.forward(&q);
            let k = self.k_norm.forward(&k);

            // Transpose to [batch, n_heads, seq_len, head_dim]
            let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
            let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
            let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

            // Apply RoPE AFTER normalization
            let (q, k) = self.apply_rope(&q, &k, offset);
            (q, k, v)
        };
        if diag::capturing() {
            // [B, H, T, D] to the [B, T, H * D] rows a stage compares.
            let rows = |t: &MlxArray, heads: i32| {
                let t = mlxcel_core::transpose_axes(t, &[0, 2, 1, 3]);
                mlxcel_core::reshape(&t, &[b, l, heads * self.head_dim])
            };
            diag::capture(layer, "qwen3", "keys", &rows(&k, self.num_kv_heads));
            diag::capture(layer, "qwen3", "values", &rows(&v, self.num_kv_heads));
        }

        // Attention dispatch is a property of the cache (#2171, ADR 0008): the
        // cache appends this step's K/V and picks the kernel from the storage
        // behind it (the pooled paged entry at a single unmasked token, the
        // Turbo dequant-first variants, or fused SDPA). Prefill (l > 1) and
        // masked steps never take the paged single-token kernel.
        let attn_out = if crate::special::external_engram::is_external_engram_kv_active_at_layer(layer) {
            let (cache_k, cache_v) = cache.update_and_fetch(k, v);
            let (ext_k, ext_v) = crate::special::external_engram::maybe_prepend_layer_kv_at_layer(
                layer,
                x,
                cache_k,
                cache_v,
                false,
                &|k_raw, neg_off| self.rotate_keys_at_offset(k_raw, neg_off),
            );
            if mask.is_none() && l > 1 {
                mlxcel_core::causal_attention(&q, &ext_k, &ext_v, self.scale, 0.0, 0)
            } else {
                let mask_ptr = mask.map_or(std::ptr::null(), |m| m as *const MlxArray);
                unsafe {
                    mlxcel_core::layers::attention_from_ptr(
                        &q, &ext_k, &ext_v, self.scale, mask_ptr, 0.0, 0,
                    )
                }
            }
        } else {
            cache.attend(&q, k, v, self.scale, mask)
        };

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        diag::capture(layer, "qwen3", "sdpa", &attn_out);

        // Output projection
        let out = self.o_proj.forward(&attn_out);
        diag::capture(layer, "qwen3", "o_proj", &out);
        out
    }

    /// One-shot attention over the whole sequence at explicit positions, with
    /// no KV cache: `cos` and `sin` are `[B, 1, T, head_dim]` rotate-half
    /// tables in the activation dtype (see
    /// [`Qwen3TextEncoder::hidden_states_at`](crate::imagegen::Qwen3TextEncoder::hidden_states_at)),
    /// applied as `q * cos + rotate_half(q) * sin` in that dtype, which is how
    /// mlx-vlm's Qwen3-VL language model applies a position table. `mask` is
    /// an additive `[B, 1, T, T]` bias. The tables replace this layer's own
    /// RoPE settings: `rope_freqs` and `rope_mscale` are not applied, so a
    /// caller with a scaled RoPE builds them into the tables.
    ///
    /// Used by: `TransformerBlock::forward_at_positions` (image-generation
    /// text conditioners whose padded tokens sit at chosen positions).
    pub fn forward_at_positions(
        &self,
        x: &MlxArray,
        cos: &MlxArray,
        sin: &MlxArray,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let (q, k, v) = self.qkv_proj.forward(x);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);
        let q = mlxcel_core::transpose_axes(&self.q_norm.forward(&q), &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&self.k_norm.forward(&k), &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);
        let rotate = |t: &MlxArray| {
            let half = self.head_dim / 2;
            let s = mlxcel_core::array_shape(t);
            let x1 = mlxcel_core::slice(t, &[0, 0, 0, 0], &[s[0], s[1], s[2], half]);
            let x2 = mlxcel_core::slice(t, &[0, 0, 0, half], &[s[0], s[1], s[2], s[3]]);
            let rotated = mlxcel_core::concatenate(&mlxcel_core::negative(&x2), &x1, -1);
            mlxcel_core::add(
                &mlxcel_core::multiply(t, cos),
                &mlxcel_core::multiply(&rotated, sin),
            )
        };
        let (q, k) = (rotate(&q), rotate(&k));
        let mask = mask.map(|m| mlxcel_core::astype(m, mlxcel_core::array_dtype(&q)));
        let out = mlxcel_core::layers::attention(&q, &k, &v, self.scale, mask.as_deref(), 0.0, 0);
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        let out = mlxcel_core::reshape(&out, &[b, l, self.num_heads * self.head_dim]);
        self.o_proj.forward(&out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        Self::from_weights_with_rope(weights, args, prefix, &args.rope_scaling_kind())
    }

    pub fn from_weights_with_rope(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        rope: &RopeScalingKind,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), group_size, bits)?;

        // Load Q/K normalization weights
        let q_norm_weight = get_weight_copy(weights, &format!("{}.q_norm.weight", prefix))?;
        let k_norm_weight = get_weight_copy(weights, &format!("{}.k_norm.weight", prefix))?;

        let head_dim = args.head_dim as i32;
        let num_heads = args.num_attention_heads as i32;
        let num_kv_heads = args.num_key_value_heads as i32;

        let rope = rope.duplicate();
        let rope_scale = rope.scale();
        let rope_mscale = rope.attn_scale();
        let rope_freqs = match rope {
            RopeScalingKind::Llama3 { freqs } | RopeScalingKind::Yarn { freqs, .. } => Some(freqs),
            _ => None,
        };

        if let Some(freqs) = rope_freqs.as_ref() {
            let shape = mlxcel_core::array_shape(freqs);
            let expected = head_dim / 2;
            if shape.len() != 1 || shape[0] != expected {
                return Err(format!(
                    "{prefix}: rope_scaling frequency table has shape {shape:?}, but this block rotates {head_dim} dims and needs [{expected}]"
                ));
            }
        }

        // Fused QKV: concatenate q/k/v weights into one projection at load time
        let qkv_proj = FusedQKVLinear::from_weights_separate(
            weights,
            prefix,
            group_size,
            bits,
            num_heads,
            num_kv_heads,
            head_dim,
        )?;

        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm: RMSNorm::new(q_norm_weight, args.rms_norm_eps),
            k_norm: RMSNorm::new(k_norm_weight, args.rms_norm_eps),
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: head_dim,
            rope_base: crate::models::rope_overrides::resolve_base(args.rope_theta),
            rope_scale,
            rope_freqs,
            rope_mscale,
        })
    }
}

// MLP (SwiGLU).
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // Non-quantized path: fused compiled FP MLP (single compiled graph)
        if let Some(result) = mlxcel_core::layers::compiled_swiglu_mlp_fp16(
            x,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ) {
            return result;
        }

        // Quantized path: separate projections + compiled SwiGLU activation
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let gate_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.gate_proj", prefix),
            group_size,
            bits,
        )?;
        let up_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.up_proj", prefix), group_size, bits)?;
        let down_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.down_proj", prefix),
            group_size,
            bits,
        )?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

// Transformer Block.
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_traced(0, x, cache, mask)
    }

    /// [`Self::forward`] recording its stages under `layer` inside a
    /// block-versus-chain capture scope (see `Attention::forward_traced`).
    pub(crate) fn forward_traced(
        &self,
        layer: usize,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward_traced(layer, &normed, cache, mask);
        let attn_out = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Attn,
            attn_out,
        );
        let h = mlxcel_core::add(x, &attn_out);

        // Pre-norm FFN
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        diag::capture(layer, "qwen3", "mlp", &ff_out);
        let ff_out = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Mlp,
            ff_out,
        );
        let out = mlxcel_core::add(&h, &ff_out);
        diag::capture(layer, "qwen3", "layer output", &out);
        out
    }

    /// [`Self::forward`] with the attention at explicit positions and no KV
    /// cache; see [`Attention::forward_at_positions`].
    ///
    /// Used by: `imagegen::Qwen3TextEncoder::hidden_states_at` (FLUX.3).
    pub fn forward_at_positions(
        &self,
        x: &MlxArray,
        cos: &MlxArray,
        sin: &MlxArray,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward_at_positions(&normed, cos, sin, mask);
        let h = mlxcel_core::add(x, &attn_out);
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    /// Batched forward: batch norms + projections + FFN, per-sequence attention.
    ///
    /// `x` has shape `[B, T, hidden_dim]`, `caches[i]` is the KVCache for
    /// the i-th sequence. Returns `[B, T, hidden_dim]`.
    ///
    /// Used by: Qwen3Model::forward_batched_impl
    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Batched pre-attention norm
        let normed = self.input_layernorm.forward(x);

        // Batched Q/K/V projection (fused single matmul)
        let (q, k, v) = self.self_attn.qkv_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, seq_len, 0)
            .expect("valid qwen3 batched attention metadata");

        // Per-sequence attention still owns cache mutation, but positional
        // metadata and RoPE now stay on a batched path.
        let attn_concat = mlxcel_core::batched_decode::forward_split_attention(
            &self.self_attn,
            &q,
            &k,
            &v,
            caches,
            &metadata,
            mask,
        );

        // Batched output projection
        let attn_out = self.self_attn.o_proj.forward(&attn_concat);
        let attn_out = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Attn,
            attn_out,
        );

        // Residual connection
        let h = mlxcel_core::add(x, &attn_out);

        // Batched post-attention norm + FFN
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        let ff_out = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Mlp,
            ff_out,
        );
        mlxcel_core::add(&h, &ff_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        Self::from_weights_with_rope(weights, args, layer_idx, &args.rope_scaling_kind())
    }

    pub fn from_weights_with_rope(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        rope: &RopeScalingKind,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights_with_rope(
            weights,
            args,
            &format!("{}.self_attn", prefix),
            rope,
        )?;
        let mlp = MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        let input_layernorm = RMSNorm::new(input_norm_weight, args.rms_norm_eps);
        let post_attention_layernorm = RMSNorm::new(post_norm_weight, args.rms_norm_eps);

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }
}

// Qwen3 Model.
pub struct Qwen3Model {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub tie_word_embeddings: bool,
}

impl Qwen3Model {
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, None, caches, mask)
    }

    /// Everything up to and including the final norm: `[B, L, hidden_size]`
    /// hidden states, with no head applied.
    ///
    /// Split out of [`Qwen3Model::forward_impl`] so an embedding wrapper can
    /// reach the hidden states without materializing a `[B, L, vocab_size]`
    /// logit tensor it would immediately discard. `forward_impl` calls this
    /// and then applies the head, so the generation output is unchanged.
    ///
    /// Used by: Qwen3 generation, Qwen3Embedding, #1356 (Qwen3 generative
    /// reranker).
    pub(crate) fn forward_hidden(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_capturing(input_ids, input_embeddings, caches, mask, &[], &mut [])
    }

    /// [`Self::forward_hidden`], also copying the residual stream after each
    /// layer named in `capture_layer_ids` into the matching slot of
    /// `captured` (before the final norm), for a DSpark drafter's `fc`
    /// projection (issue #3261).
    ///
    /// One body for both, so a speculative verify block and a generation
    /// step build the same graph: the capture keeps a handle to a value the
    /// forward computes anyway and changes nothing it computes. A layer id
    /// at or past the depth leaves its slot `None`.
    ///
    /// Used by: [`Self::forward_hidden`], the DSpark speculative target
    /// (`models::dense_speculative`).
    pub(crate) fn forward_hidden_capturing(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        capture_layer_ids: &[usize],
        captured: &mut [Option<UniquePtr<MlxArray>>],
    ) -> UniquePtr<MlxArray> {
        if input_embeddings.is_none() && crate::special::external_engram::is_external_engram_active() {
            crate::special::external_engram::observe_gemma4_forward_tokens(input_ids);
        }
        if input_embeddings.is_none()
            && crate::special::gemma4_12b_ngram_lora_port::is_ngram_lora_port_active()
        {
            crate::special::gemma4_12b_ngram_lora_port::observe_gemma4_port_tokens(input_ids);
        }
        let mut h = if let Some(embeddings) = input_embeddings {
            mlxcel_core::copy(embeddings)
        } else {
            self.embed_tokens.forward(input_ids)
        };
        crate::special::layer_embed::record_embed_input(&h);

        // Pass through transformer layers (supports dynamic per-profile `layer_loops`)
        let n = self.layers.len();
        if let Some(schedule) = crate::special::active_layer_schedule(n)
            && caches.len() == schedule.len()
        {
            let total = schedule.len();
            let mut mhc_state = crate::special::pseudo_mhc::PseudoMhcState::from_active(n);
            for (visit_idx, &phys_idx) in schedule.iter().enumerate() {
                let _layer_guard =
                    crate::special::rank2_adapter::enter_layer_visit(visit_idx, phys_idx, n);
                if let Some(ext_h) = crate::special::external_engram::maybe_apply_residual_hook(phys_idx, &h) {
                    h = ext_h;
                }
                if let Some(port_h) =
                    crate::special::gemma4_12b_ngram_lora_port::maybe_apply_ngram_lora_port(phys_idx, &h)
                {
                    h = port_h;
                }
                h = self.layers[phys_idx].forward_traced(phys_idx, &h, &mut caches[visit_idx], mask);
                if let Some(ref mut mhc) = mhc_state {
                    h = mhc.after_visit(visit_idx, h);
                }
                if crate::special::layer_embed::after_layer_visit(visit_idx, &h) {
                    break;
                }
                pipeline_hint(&h, visit_idx, total);
            }
        } else {
            for (i, layer) in self.layers.iter().enumerate() {
                let _layer_guard = crate::special::rank2_adapter::enter_layer(i);
                if let Some(ext_h) = crate::special::external_engram::maybe_apply_residual_hook(i, &h) {
                    h = ext_h;
                }
                if let Some(port_h) =
                    crate::special::gemma4_12b_ngram_lora_port::maybe_apply_ngram_lora_port(i, &h)
                {
                    h = port_h;
                }
                h = layer.forward_traced(i, &h, &mut caches[i], mask);
                crate::models::dense_speculative::capture_layer(i, &h, capture_layer_ids, captured);
                if crate::special::layer_embed::after_layer_visit(i, &h) {
                    break;
                }
                pipeline_hint(&h, i, n);
            }
        }

        if let Some(port_h) =
            crate::special::gemma4_12b_ngram_lora_port::maybe_apply_ngram_lora_port(n, &h)
        {
            h = port_h;
        }

        // Final norm
        let out = self.norm.forward(&h);
        crate::special::layer_embed::record_final_norm(&out);
        out
    }

    /// Token embeddings followed by the output of every decoder layer, before
    /// the final norm: `num_layers + 1` arrays of `[B, T, hidden_size]`.
    ///
    /// One-shot (fresh caches, positions `0..T`), with `mask` passed to every
    /// layer as given. Reuses the same blocks as generation, so the text path
    /// is untouched.
    ///
    /// Used by: image-generation text conditioners (`imagegen::Qwen3TextEncoder`)
    pub fn forward_all_hidden(
        &self,
        input_ids: &MlxArray,
        mask: Option<&MlxArray>,
    ) -> Vec<UniquePtr<MlxArray>> {
        let mut caches = self.make_caches();
        let mut h = self.embed_tokens.forward(input_ids);
        let mut states = Vec::with_capacity(self.layers.len() + 1);
        states.push(mlxcel_core::copy(&h));
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, cache, mask);
            states.push(mlxcel_core::copy(&h));
        }
        states
    }

    /// Evaluates and freezes layers `0..end_layer` once for cached-trunk shallow LoRA VJP.
    pub fn forward_prefix_frozen(
        &self,
        input_ids: &MlxArray,
        end_layer: usize,
    ) -> UniquePtr<MlxArray> {
        let end = end_layer.min(self.layers.len());
        let mut caches = self.make_caches();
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
        let mut caches = self.make_caches();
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
    /// `final_norm`, and `lm_head` skipped), capturing `(h_mid_seq, h_hub_pass1_seq,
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
        let mut caches = self.make_caches();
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
                let mut caches_aug = self.make_caches();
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

    /// Projects normalized `[1, N_sup, H]` hidden rows to vocabulary logits.
    pub fn logits_from_normed(&self, normed_h: &MlxArray) -> UniquePtr<MlxArray> {
        self.logits_from_hidden(normed_h)
    }

    /// Extracts unit-RMS pre-`final_norm` readout columns (`[H, V_sub]`) incorporating `self.norm`.
    pub fn build_prenorm_subvocab_readout_t(&self, subvocab_ids: &[i32]) -> UniquePtr<MlxArray> {
        let z_in = mlxcel_core::from_slice_i32(&[0], &[1, 1]);
        let h_dim = mlxcel_core::array_shape(&self.embed_tokens.forward(&z_in))[2];
        let eye = mlxcel_core::eye(h_dim, h_dim, 0, mlxcel_core::dtype::FLOAT32);
        let eye_3d = mlxcel_core::reshape(&eye, &[1, h_dim, h_dim]);
        let normed_eye = self.norm.forward(&eye_3d);
        let full_t = mlxcel_core::astype(&self.logits_from_hidden(&normed_eye), mlxcel_core::dtype::FLOAT32);
        let ids_arr = mlxcel_core::from_slice_i32(subvocab_ids, &[subvocab_ids.len() as i32]);
        let sub_3d = mlxcel_core::take(&full_t, &ids_arr, 2);
        let scaled = mlxcel_core::reshape(&sub_3d, &[h_dim, subvocab_ids.len() as i32]);
        let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&scaled), 0, true);
        let eps = mlxcel_core::from_slice_f32(&[1e-8], &[1]);
        let u = mlxcel_core::divide(&scaled, &mlxcel_core::sqrt(&mlxcel_core::add(&ms, &eps)));
        mlxcel_core::eval(&u);
        drop(full_t);
        mlxcel_core::memory::clear_cache();
        u
    }

    /// Forward with optional pre-computed embeddings (for VLM prefill).
    /// Used by: MiniCPM-o VLM
    pub fn forward_impl(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.forward_hidden(input_ids, input_embeddings, caches, mask);
        self.logits_from_hidden(&h)
    }

    /// LM head (or the tied embedding) over normalized hidden states.
    pub(crate) fn logits_from_hidden(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        if crate::special::layer_embed::should_skip_lm_head() {
            return mlxcel_core::zeros(&[1, 1, 1], mlxcel_core::dtype::FLOAT32);
        }
        if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(h)
        } else {
            self.embed_tokens.as_linear(h)
        }
    }

    /// Logits `[B, 1, vocab]` for position `last_pos` only: the hidden state
    /// is sliced before the LM head, which acts per position, so a prefill
    /// does not project every prompt row through a 152k vocabulary.
    fn last_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let h = self.forward_hidden(input_ids, input_embeddings, caches, mask);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        self.logits_from_hidden(&row)
    }

    /// Batched forward pass: batch compute-bound layers, per-sequence attention.
    ///
    /// `input_ids` has shape `[B, T]`. `batch_caches[i]` is the per-layer
    /// KV cache slice for the i-th sequence. Returns `[B, T, vocab_size]`.
    ///
    /// This is the explicit batched implementation that amortizes weight-loading
    /// bandwidth for embedding, normalization, linear projections, and FFN/MLP
    /// across all B sequences, while running attention per-sequence to handle
    /// different KV cache lengths and RoPE offsets.
    ///
    /// Used by: LanguageModel::forward_batched (overrides the loop-based default)
    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let b = batch_caches.len();

        // Batched embedding lookup: [B, 1] -> [B, 1, hidden_dim]
        let mut h = self.embed_tokens.forward(input_ids);

        // Pass through transformer layers with split-attention
        let n = self.layers.len();
        if let Some(schedule) = crate::special::active_layer_schedule(n)
            && batch_caches.iter().all(|c| c.len() == schedule.len())
        {
            for (visit_idx, &phys_idx) in schedule.iter().enumerate() {
                let _layer_guard =
                    crate::special::rank2_adapter::enter_layer_visit(visit_idx, phys_idx, n);
                let mut layer_caches: Vec<&mut KVCache> = batch_caches
                    .iter_mut()
                    .map(|caches| &mut caches[visit_idx])
                    .collect();
                h = self.layers[phys_idx].forward_batched(&h, &mut layer_caches, mask);
            }
        } else {
            for layer_idx in 0..n {
                let _layer_guard = crate::special::rank2_adapter::enter_layer(layer_idx);
                // Collect per-sequence caches for this layer
                let mut layer_caches: Vec<&mut KVCache> = batch_caches
                    .iter_mut()
                    .map(|caches| &mut caches[layer_idx])
                    .collect();

                h = self.layers[layer_idx].forward_batched(&h, &mut layer_caches, mask);
            }
        }

        // Batched final norm: [B, 1, hidden_dim]
        let h = self.norm.forward(&h);

        // Batched lm_head: [B, 1, vocab_size]
        let logits = if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        };

        // Sanity check in debug builds
        debug_assert_eq!(mlxcel_core::array_shape(&logits)[0], b as i32);

        logits
    }

    /// Get raw token embeddings (for VLM embedding merge).
    /// Used by: MiniCPM-o VLM
    pub fn get_embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        let n_layers = self.layers.len();
        let visit_len = crate::special::active_layer_schedule(n_layers)
            .map_or(n_layers, |s| s.len());
        (0..visit_len).map(|_| KVCache::new()).collect()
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
        let mut h = self.embed_tokens.forward(input_ids);
        let shape = mlxcel_core::array_shape(&h);
        let total_len = shape[1];
        let start_tok = if drop_first_token && total_len > 1 { 1 } else { 0 };
        let m_len = (total_len - start_tok).max(1);
        let h_dim = shape[2];
        let mut caches: Vec<KVCache> = (0..n_layers).map(|_| KVCache::new()).collect();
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
                h = layer.forward_traced(i, &h, &mut caches[i], None);
            }
        }
        crate::special::external_engram::CapturedZoneKv {
            mem_tokens: m_len,
            context_key_unit: ctx_unit,
            per_layer_kv,
        }
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        // Load config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let mut args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        args.set_checkpoint_label(model_dir);

        // Load weights
        let weights = crate::models::load_text_weights(model_dir, None)?;

        // Create model
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();
        let rope = args.rope_scaling_kind();

        // Load quantized embedding
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = TransformerBlock::from_weights_with_rope(weights, args, i, &rope)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head (or use tied embeddings)
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            tie_word_embeddings: args.tie_word_embeddings,
        })
    }
}

// Helper Functions.
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

// LanguageModel trait implementation.
impl mlxcel_core::batched_decode::SplitAttention for Attention {
    fn split_shape(&self) -> mlxcel_core::batched_decode::SplitAttentionShape {
        mlxcel_core::batched_decode::SplitAttentionShape {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
        }
    }

    fn qk_norm_heads(
        &self,
        q: UniquePtr<MlxArray>,
        k: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (self.q_norm.forward(&q), self.k_norm.forward(&k))
    }

    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.apply_rope_batched(q, k, offsets)
    }

    /// The base-frequency rotation only: a scheme with a frequency table
    /// (YaRN and the like) scales q and k first and keeps the separate ops.
    fn fused_head_norm_rope(&self) -> Option<mlxcel_core::batched_decode::FusedHeadNormRope<'_>> {
        if self.rope_freqs.is_some() {
            return None;
        }
        Some(mlxcel_core::batched_decode::FusedHeadNormRope {
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            rope: mlxcel_core::layers::HeadRope::Base {
                dims: self.rope_dims,
                base: self.rope_base,
                scale: self.rope_scale,
            },
        })
    }
}

impl LanguageModel for Qwen3Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, input_embeddings, caches, mask, last_pos)
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        Qwen3Model::forward(self, input_ids, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, input_embeddings, caches, mask)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.get_embed_tokens(input_ids))
    }

    /// The embedding table a DSpark drafter measures the target vocabulary
    /// on and, when its checkpoint ships none, borrows (issue #3261).
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    /// The untied output head, for a drafter that ships no head of its own;
    /// `None` on a tied checkpoint, where the drafter projects through the
    /// embedding table as this model does.
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        self.lm_head.as_ref().map(UnifiedLinear::clone_shared)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Qwen3Model::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("qwen3")
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if batch_caches.is_empty() {
            return mlxcel_core::zeros(&[0, 1, 1], mlxcel_core::dtype::FLOAT32);
        }
        self.forward_batched_impl(input_ids, batch_caches, mask)
    }

    fn supports_batched_prefill(&self) -> bool {
        true
    }

    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn supports_paged_decode_backend(&self) -> bool {
        true
    }
}

#[cfg(test)]
#[path = "qwen3_tests.rs"]
mod tests;
