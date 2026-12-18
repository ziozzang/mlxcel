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

//! Tencent `Hy4-flash` (`model_type: "hy_v4_flash"`, `HYV4FlashForConditionalGeneration`
//! / `HYV4FlashForCausalLM`).
//!
//! Full white-box-instrumented MLX port matching `omlx/patches/hy_v4/` and
//! `llama.cpp/src/models/hy-v4-flash.cpp`:
//! * `42` layers (`L0..L41`), `hidden_size = 3072`, `4`-stream Identity
//!   Hyper-Connections (`hc_mult = 4`, `+ hc_eps` on both `pre` and `post`).
//! * Hybrid Gated MLA with learned per-head sinks and `post_proj_norm`:
//!   `12` `deepseek_sparse_attention` (`DSA`, `32` heads, `theta = 1e7`) layers
//!   with `CompressedIndexer` (`4`-token gated pooling, `TrailingRoPE`, `topk = 2048`)
//!   + `30` `sliding_attention` (`SWA`, `64` heads, `window = 512`, `theta = 1e4`) layers.
//! * `L0` Dense SwiGLU + `post_fc2_norm`; `L1..L41` (`41` layers) `512`-Expert
//!   `Top-16` Latent MoE (`routed_expert_down_proj` `3072->1536`, `ClampedSwiGLU(10.0)`,
//!   `routed_expert_up_proj` `1536->3072`, `1` full-width `shared_experts`,
//!   `combine_output_norm`), streamed on demand from BF16 shards via Metal-wired
//!   zero-copy Unified Memory slot arenas (`hy_v4_flash_stream.rs`).
//! * `4` `Engram` 3-gram hash memory layers (`engram_layer_ids = [2, 12, 22, 32]`
//!   1-based -> `L1, L11, L21, L31`), **disk-offloaded by default** (`0 GiB` RAM)
//!   with exact `NumPy 2.0 PCG64` (`seed + 10007 * layer_1based`) multipliers.
//! * Full `mlxcel` white-box hooks: `Rank2Adapter` (`BranchSite::Attn`,
//!   `BranchSite::Mlp`), `moe_router` (`20,992` physical experts), `layer_embed`
//!   early-exit & `hc_head` tap, and `persona_cartridge`.

#[path = "hy_v4_flash_stream.rs"]
pub(crate) mod stream;
#[path = "hy_v4_flash_vision.rs"]
pub(crate) mod vision;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use mlxcel_core::cache::{CachePool, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{silu, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use serde_json::Value;

use crate::models::deepseek_v41::Pcg64;
use crate::models::model_owned::ModelOwnedSequenceState;
use crate::models::switch_layers::SwitchLinear;

use self::stream::{
    Hy4ExpertStream, Hy4LayerStream, Hy4SwitchProjections, OffloadedHy4EngramTable,
    should_keep_checkpoint_key,
};

const ENGRAM_EPS: f32 = f32::EPSILON; // 1.1920929e-7, matching np.finfo(np.float32).eps

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .or_else(|| weights.get(&format!("language_model.{name}")))
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

fn scalar_f32(v: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(&[1], v, mlxcel_core::dtype::FLOAT32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttnKind {
    Sparse,
    Sliding,
}

#[derive(Debug, Clone)]
pub struct HyV4FlashConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub swa_num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub swa_qk_nope_head_dim: usize,
    pub swa_qk_rope_head_dim: usize,
    pub swa_v_head_dim: usize,
    pub sliding_window: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_expert_hidden_size: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub n_group: usize,
    pub topk_group: usize,
    pub swiglu_limit: Option<f32>,
    pub rms_norm_eps: f32,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub index_topk: usize,
    pub compressed_indexer_compress_ratio: usize,
    pub compressed_indexer_num_attention_heads: usize,
    pub compressed_indexer_head_dim: usize,
    pub sparse_rope_theta: f32,
    pub sliding_rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub enable_lm_head_fp32: bool,
    pub attention_kinds: Vec<FlashAttnKind>,
    pub mlp_is_moe: Vec<bool>,
    pub engram_layer_ids: Vec<usize>, // 1-based, e.g. [2, 12, 22, 32]
    pub engram_layer_head_vocab_sizes: HashMap<String, Vec<Vec<i64>>>,
    pub engram_max_ngram_size: usize,
    pub engram_n_head_per_ngram: usize,
    pub engram_n_embed_per_ngram: usize,
    pub engram_pad_id: i32,
    pub engram_fp8_embedding: bool,
    pub engram_seed: i64,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub eos_token_ids: Vec<i32>,
    pub group_size: i32,
    pub bits: i32,
    pub raw_root_config: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct RawTextCfg {
    #[serde(default = "d_vocab")]
    vocab_size: usize,
    #[serde(default = "d_hidden")]
    hidden_size: usize,
    #[serde(default = "d_inter")]
    intermediate_size: usize,
    #[serde(default = "d_moe_inter")]
    moe_intermediate_size: usize,
    #[serde(default = "d_layers")]
    num_hidden_layers: usize,
    #[serde(default = "d_heads")]
    num_attention_heads: usize,
    #[serde(default)]
    swa_num_attention_heads: Option<usize>,
    #[serde(default = "d_q_rank")]
    q_lora_rank: usize,
    #[serde(default = "d_kv_rank")]
    kv_lora_rank: usize,
    #[serde(default = "d_nope")]
    qk_nope_head_dim: usize,
    #[serde(default = "d_rope")]
    qk_rope_head_dim: usize,
    #[serde(default = "d_vdim")]
    v_head_dim: usize,
    #[serde(default)]
    swa_qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    swa_qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    swa_v_head_dim: Option<usize>,
    #[serde(default = "d_sw")]
    sliding_window: usize,
    #[serde(default = "d_experts")]
    n_routed_experts: usize,
    #[serde(default = "d_one")]
    n_shared_experts: usize,
    #[serde(default = "d_topk")]
    num_experts_per_tok: usize,
    #[serde(default)]
    routed_expert_hidden_size: Option<usize>,
    #[serde(default = "d_rscale")]
    routed_scaling_factor: f32,
    #[serde(default = "d_true")]
    norm_topk_prob: bool,
    #[serde(default = "d_one")]
    n_group: usize,
    #[serde(default = "d_one")]
    topk_group: usize,
    #[serde(default)]
    swiglu_limit: Option<f32>,
    #[serde(default = "d_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default = "d_hc_mult")]
    hc_mult: usize,
    #[serde(default = "d_hc_eps")]
    hc_eps: f32,
    #[serde(default = "d_hc_mag")]
    hc_magnitude: f32,
    #[serde(default = "d_idx_topk")]
    index_topk: usize,
    #[serde(default)]
    index_n_heads: Option<usize>,
    #[serde(default)]
    index_head_dim: Option<usize>,
    #[serde(default)]
    index_kpool: Option<usize>,
    #[serde(default)]
    compressed_indexer_compress_ratio: Option<usize>,
    #[serde(default)]
    compressed_indexer_num_attention_heads: Option<usize>,
    #[serde(default)]
    compressed_indexer_head_dim: Option<usize>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    mlp_layer_types: Option<Vec<String>>,
    #[serde(default)]
    first_k_dense_replace: Option<usize>,
    #[serde(default)]
    rope_parameters: Option<Value>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "d_true")]
    enable_lm_head_fp32: bool,
    #[serde(default)]
    engram_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    engram_layer_head_vocab_sizes: Option<HashMap<String, Vec<Vec<i64>>>>,
    #[serde(default = "d_three")]
    engram_max_ngram_size: usize,
    #[serde(default = "d_eight")]
    engram_n_head_per_ngram: usize,
    #[serde(default = "d_768")]
    engram_n_embed_per_ngram: usize,
    #[serde(default = "d_pad")]
    engram_pad_id: i32,
    #[serde(default)]
    engram_fp8_embedding: bool,
    #[serde(default)]
    engram_seed: i64,
    #[serde(default)]
    eos_token_id: Option<Value>,
}

fn d_vocab() -> usize { 120832 }
fn d_hidden() -> usize { 3072 }
fn d_inter() -> usize { 13824 }
fn d_moe_inter() -> usize { 1536 }
fn d_layers() -> usize { 42 }
fn d_heads() -> usize { 32 }
fn d_q_rank() -> usize { 1024 }
fn d_kv_rank() -> usize { 512 }
fn d_nope() -> usize { 192 }
fn d_rope() -> usize { 64 }
fn d_vdim() -> usize { 256 }
fn d_sw() -> usize { 512 }
fn d_experts() -> usize { 512 }
fn d_one() -> usize { 1 }
fn d_topk() -> usize { 16 }
fn d_rscale() -> f32 { 3.998 }
fn d_true() -> bool { true }
fn d_rms_eps() -> f32 { 1e-5 }
fn d_hc_mult() -> usize { 4 }
fn d_hc_eps() -> f32 { 1e-6 }
fn d_hc_mag() -> f32 { 2.0 }
fn d_idx_topk() -> usize { 2048 }
fn d_three() -> usize { 3 }
fn d_eight() -> usize { 8 }
fn d_768() -> usize { 768 }
fn d_pad() -> i32 { 120002 }

impl HyV4FlashConfig {
    pub fn is_flash_value(v: &Value) -> bool {
        let top = v.get("model_type").and_then(Value::as_str).unwrap_or("");
        let txt = v
            .get("text_config")
            .and_then(|t| t.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        matches!(top, "hy_v4_flash" | "hy_v4_flash_text")
            || matches!(txt, "hy_v4_flash" | "hy_v4_flash_text")
    }

    pub fn from_value(root: &Value) -> Result<Self, String> {
        let text_val = root.get("text_config").unwrap_or(root);
        let raw: RawTextCfg = serde_json::from_value(text_val.clone())
            .map_err(|e| format!("Failed to parse hy_v4_flash config: {e}"))?;
        let n = raw.num_hidden_layers;
        if n == 0 {
            return Err("hy_v4_flash: num_hidden_layers must be > 0".to_string());
        }
        let layer_names = raw.layer_types.unwrap_or_else(|| {
            (0..n)
                .map(|i| {
                    if i < 2 || (i - 1) % 4 == 0 {
                        "deepseek_sparse_attention"
                    } else {
                        "sliding_attention"
                    }
                    .to_string()
                })
                .collect()
        });
        if layer_names.len() != n {
            return Err(format!(
                "hy_v4_flash: layer_types length {} != {n}",
                layer_names.len()
            ));
        }
        let mut attention_kinds = Vec::with_capacity(n);
        for (i, name) in layer_names.iter().enumerate() {
            match name.as_str() {
                "deepseek_sparse_attention" | "indexed_attention" => {
                    attention_kinds.push(FlashAttnKind::Sparse)
                }
                "sliding_attention" => attention_kinds.push(FlashAttnKind::Sliding),
                other => {
                    return Err(format!(
                        "hy_v4_flash: unsupported layer_types[{i}] = {other:?}"
                    ))
                }
            }
        }

        let mlp_is_moe = match raw.mlp_layer_types {
            Some(names) => {
                if names.len() != n {
                    return Err(format!(
                        "hy_v4_flash: mlp_layer_types length {} != {n}",
                        names.len()
                    ));
                }
                names
                    .iter()
                    .enumerate()
                    .map(|(i, s)| match s.as_str() {
                        "sparse" => Ok(true),
                        "dense" => Ok(false),
                        other => Err(format!(
                            "hy_v4_flash: unsupported mlp_layer_types[{i}] = {other:?}"
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => {
                let dense = raw.first_k_dense_replace.unwrap_or(1);
                (0..n).map(|i| i >= dense).collect()
            }
        };

        let extract_theta = |rp: &Option<Value>, keys: &[&str], fallback: f32| -> f32 {
            let Some(rp) = rp else {
                return fallback;
            };
            if let Some(th) = rp.get("rope_theta").and_then(Value::as_f64) {
                return th as f32;
            }
            for k in keys {
                if let Some(sub) = rp.get(*k)
                    && let Some(th) = sub.get("rope_theta").and_then(Value::as_f64)
                {
                    return th as f32;
                }
            }
            fallback
        };
        let sparse_rope_theta = extract_theta(
            &raw.rope_parameters,
            &["deepseek_sparse_attention", "indexed_attention"],
            1e7,
        );
        let sliding_rope_theta =
            extract_theta(&raw.rope_parameters, &["sliding_attention"], 1e4);

        let ratio = raw
            .compressed_indexer_compress_ratio
            .or(raw.index_kpool)
            .unwrap_or(4);
        if ratio == 0 || raw.index_topk % ratio != 0 {
            return Err("hy_v4_flash: index_topk must be divisible by compress_ratio".to_string());
        }

        let parse_eos = |val: &Option<Value>| -> Result<Vec<i32>, String> {
            match val {
                Some(Value::Number(num)) => Ok(vec![
                    num.as_i64()
                        .and_then(|v| i32::try_from(v).ok())
                        .ok_or_else(|| "invalid eos_token_id".to_string())?,
                ]),
                Some(Value::Array(arr)) => arr
                    .iter()
                    .map(|x| {
                        x.as_i64()
                            .and_then(|v| i32::try_from(v).ok())
                            .ok_or_else(|| "invalid eos_token_id element".to_string())
                    })
                    .collect(),
                _ => Ok(vec![120025]),
            }
        };
        let eos_src = raw.eos_token_id.or_else(|| root.get("eos_token_id").cloned());
        let eos_token_ids = parse_eos(&eos_src)?;

        let qcfg = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
            .or_else(|| text_val.get("quantization"))
            .or_else(|| text_val.get("quantization_config"));
        let group_size = qcfg
            .and_then(|q| q.get("group_size"))
            .and_then(Value::as_i64)
            .unwrap_or(64) as i32;
        let bits = qcfg
            .and_then(|q| q.get("bits"))
            .and_then(Value::as_i64)
            .unwrap_or(4) as i32;

        Ok(Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            moe_intermediate_size: raw.moe_intermediate_size,
            num_hidden_layers: n,
            num_attention_heads: raw.num_attention_heads,
            swa_num_attention_heads: raw.swa_num_attention_heads.unwrap_or(raw.num_attention_heads),
            q_lora_rank: raw.q_lora_rank,
            kv_lora_rank: raw.kv_lora_rank,
            qk_nope_head_dim: raw.qk_nope_head_dim,
            qk_rope_head_dim: raw.qk_rope_head_dim,
            v_head_dim: raw.v_head_dim,
            swa_qk_nope_head_dim: raw.swa_qk_nope_head_dim.unwrap_or(raw.qk_nope_head_dim),
            swa_qk_rope_head_dim: raw.swa_qk_rope_head_dim.unwrap_or(raw.qk_rope_head_dim),
            swa_v_head_dim: raw.swa_v_head_dim.unwrap_or(raw.v_head_dim),
            sliding_window: raw.sliding_window,
            n_routed_experts: raw.n_routed_experts,
            n_shared_experts: raw.n_shared_experts,
            num_experts_per_tok: raw.num_experts_per_tok,
            routed_expert_hidden_size: raw.routed_expert_hidden_size.unwrap_or(raw.hidden_size),
            routed_scaling_factor: raw.routed_scaling_factor,
            norm_topk_prob: raw.norm_topk_prob,
            n_group: raw.n_group,
            topk_group: raw.topk_group,
            swiglu_limit: raw.swiglu_limit.filter(|&l| l > 0.0),
            rms_norm_eps: raw.rms_norm_eps,
            hc_mult: raw.hc_mult,
            hc_eps: raw.hc_eps,
            hc_magnitude: raw.hc_magnitude,
            index_topk: raw.index_topk,
            compressed_indexer_compress_ratio: ratio,
            compressed_indexer_num_attention_heads: raw
                .compressed_indexer_num_attention_heads
                .or(raw.index_n_heads)
                .unwrap_or(16),
            compressed_indexer_head_dim: raw
                .compressed_indexer_head_dim
                .or(raw.index_head_dim)
                .unwrap_or(128),
            sparse_rope_theta,
            sliding_rope_theta,
            tie_word_embeddings: raw.tie_word_embeddings,
            enable_lm_head_fp32: raw.enable_lm_head_fp32,
            attention_kinds,
            mlp_is_moe,
            engram_layer_ids: raw.engram_layer_ids.unwrap_or_default(),
            engram_layer_head_vocab_sizes: raw.engram_layer_head_vocab_sizes.unwrap_or_default(),
            engram_max_ngram_size: raw.engram_max_ngram_size,
            engram_n_head_per_ngram: raw.engram_n_head_per_ngram,
            engram_n_embed_per_ngram: raw.engram_n_embed_per_ngram,
            engram_pad_id: raw.engram_pad_id,
            engram_fp8_embedding: raw.engram_fp8_embedding,
            engram_seed: raw.engram_seed,
            image_token_id: root
                .get("image_token_id")
                .and_then(Value::as_i64)
                .unwrap_or(120120) as i32,
            video_token_id: root
                .get("video_token_id")
                .and_then(Value::as_i64)
                .unwrap_or(120124) as i32,
            eos_token_ids,
            group_size,
            bits,
            raw_root_config: Some(root.clone()),
        })
    }

    pub fn head_dims(&self, layer: usize) -> (usize, usize, usize, usize) {
        match self.attention_kinds[layer] {
            FlashAttnKind::Sliding => (
                self.swa_num_attention_heads,
                self.swa_qk_nope_head_dim,
                self.swa_qk_rope_head_dim,
                self.swa_v_head_dim,
            ),
            FlashAttnKind::Sparse => (
                self.num_attention_heads,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.v_head_dim,
            ),
        }
    }
}

// ==============================================================================
// Per-Layer Sequence Cache
// ==============================================================================
#[derive(Default)]
pub struct Hy4FlashLayerCache {
    pub(crate) offset: i32,
    latent: Option<UniquePtr<MlxArray>>, // [B, 1, S, kv_lora_rank]
    k_pe: Option<UniquePtr<MlxArray>>,   // [B, 1, S, rope_dim]
    idx_tokens: Option<UniquePtr<MlxArray>>, // [B, S, idx_dim] (Sparse layers only)
    idx_pooled: Option<UniquePtr<MlxArray>>, // [B, S, idx_dim] (Sparse layers only)
    /// Per-batch-row trailing `(max_order - 1)` token IDs (stored on layer 0).
    engram_tail: Vec<Vec<i32>>,
}

impl Hy4FlashLayerCache {
    fn eval_state(&self) {
        for arr in [&self.latent, &self.k_pe, &self.idx_tokens, &self.idx_pooled]
            .into_iter()
            .flatten()
        {
            mlxcel_core::eval(arr);
        }
    }
}

// ==============================================================================
// Identity Hyper-Connections (`+ hc_eps` on BOTH `pre` and `post` per `omlx`)
// ==============================================================================
struct FlashHyperConnection {
    hc_fn_t: UniquePtr<MlxArray>, // [hc * hidden, 2 * hc] F32
    pre_base: UniquePtr<MlxArray>,
    post_base: UniquePtr<MlxArray>,
    pre_scale: UniquePtr<MlxArray>,
    post_scale: UniquePtr<MlxArray>,
    hc_mult: i32,
    hc_eps: f32,
    hc_magnitude: f32,
    norm_eps: f32,
}

impl FlashHyperConnection {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &HyV4FlashConfig,
    ) -> Result<Self, String> {
        let hc = cfg.hc_mult as i32;
        let d = cfg.hidden_size as i32;
        let hc_fn = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.hc_fn"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        if mlxcel_core::array_shape(&hc_fn) != [2 * hc, hc * d] {
            return Err(format!("{prefix}.hc_fn: shape mismatch"));
        }
        let hc_base = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.hc_base"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        let hc_scale = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.hc_scale"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        Ok(Self {
            hc_fn_t: mlxcel_core::contiguous(&mlxcel_core::transpose(&hc_fn), false),
            pre_base: slice_axis(&hc_base, 0, 0, hc),
            post_base: slice_axis(&hc_base, 0, hc, 2 * hc),
            pre_scale: slice_axis(&hc_scale, 0, 0, 1),
            post_scale: slice_axis(&hc_scale, 0, 1, 2),
            hc_mult: hc,
            hc_eps: cfg.hc_eps,
            hc_magnitude: cfg.hc_magnitude,
            norm_eps: cfg.rms_norm_eps,
        })
    }

    fn forward(&self, streams: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let dtype = mlxcel_core::array_dtype(streams);
        let shape = mlxcel_core::array_shape(streams);
        let (b, l, hc, d) = (shape[0], shape[1], shape[2], shape[3]);
        let res_f32 = mlxcel_core::astype(streams, mlxcel_core::dtype::FLOAT32);
        let flat = mlxcel_core::reshape(&res_f32, &[b, l, hc * d]);
        let normed = mlxcel_core::fast_rms_norm_no_weight(&flat, self.norm_eps);
        let mixes = mlxcel_core::matmul(&normed, &self.hc_fn_t);

        let eps = scalar_f32(self.hc_eps);
        let pre_raw = slice_axis(&mixes, -1, 0, self.hc_mult);
        let pre = mlxcel_core::add(
            &mlxcel_core::sigmoid(&mlxcel_core::add(
                &mlxcel_core::multiply(&pre_raw, &self.pre_scale),
                &self.pre_base,
            )),
            &eps,
        );

        let post_raw = slice_axis(&mixes, -1, self.hc_mult, 2 * self.hc_mult);
        let post_sig = mlxcel_core::sigmoid(&mlxcel_core::add(
            &mlxcel_core::multiply(&post_raw, &self.post_scale),
            &self.post_base,
        ));
        let post = mlxcel_core::add(
            &mlxcel_core::multiply_scalar(&post_sig, self.hc_magnitude),
            &eps,
        );

        let weighted = mlxcel_core::multiply(&mlxcel_core::expand_dims(&pre, -1), &res_f32);
        let collapsed = mlxcel_core::astype(&mlxcel_core::sum_axis(&weighted, 2, false), dtype);
        (collapsed, post)
    }
}

fn hc_expand(update: &MlxArray, streams: &MlxArray, post: &MlxArray) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(streams);
    let s_f32 = mlxcel_core::astype(streams, mlxcel_core::dtype::FLOAT32);
    let u_f32 = mlxcel_core::expand_dims(
        &mlxcel_core::astype(update, mlxcel_core::dtype::FLOAT32),
        2,
    );
    let p_f32 = mlxcel_core::expand_dims(post, -1);
    mlxcel_core::astype(
        &mlxcel_core::add(&s_f32, &mlxcel_core::multiply(&p_f32, &u_f32)),
        dtype,
    )
}

struct FlashHyperHead {
    hc_head_fn_t: UniquePtr<MlxArray>,
    hc_head_base: UniquePtr<MlxArray>,
    hc_head_scale: UniquePtr<MlxArray>,
    hc_eps: f32,
    norm_eps: f32,
}

impl FlashHyperHead {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &HyV4FlashConfig,
    ) -> Result<Self, String> {
        let fn_w = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.hc_head_fn"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        let base = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.hc_head_base"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        let scale = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.hc_head_scale"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        Ok(Self {
            hc_head_fn_t: mlxcel_core::contiguous(&mlxcel_core::transpose(&fn_w), false),
            hc_head_base: base,
            hc_head_scale: scale,
            hc_eps: cfg.hc_eps,
            norm_eps: cfg.rms_norm_eps,
        })
    }

    fn forward(&self, streams: &MlxArray) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(streams);
        let shape = mlxcel_core::array_shape(streams);
        let (b, l, hc, d) = (shape[0], shape[1], shape[2], shape[3]);
        let res_f32 = mlxcel_core::astype(streams, mlxcel_core::dtype::FLOAT32);
        let flat = mlxcel_core::reshape(&res_f32, &[b, l, hc * d]);
        let normed = mlxcel_core::fast_rms_norm_no_weight(&flat, self.norm_eps);
        let mixes = mlxcel_core::matmul(&normed, &self.hc_head_fn_t);
        let pre = mlxcel_core::add(
            &mlxcel_core::sigmoid(&mlxcel_core::add(
                &mlxcel_core::multiply(&mixes, &self.hc_head_scale),
                &self.hc_head_base,
            )),
            &scalar_f32(self.hc_eps),
        );
        let weighted = mlxcel_core::multiply(&mlxcel_core::expand_dims(&pre, -1), &res_f32);
        mlxcel_core::astype(&mlxcel_core::sum_axis(&weighted, 2, false), dtype)
    }
}

// ==============================================================================
// Default Disk-Offloaded Engram (`[L1, L11, L21, L31]`)
// ==============================================================================
enum Hy4EngramStorage {
    Offloaded(OffloadedHy4EngramTable),
    Resident(UnifiedEmbedding),
}

struct FlashEngram {
    hc_mult: usize,
    hidden_size: i32,
    max_order: usize,
    heads_per_order: usize,
    num_heads: usize,
    head_dim: i32,
    pad_id: i32,
    moduli: Vec<i64>,
    offsets: Vec<i64>,
    multipliers: Vec<i64>,
    lookup_table: Vec<i32>,
    storage: Hy4EngramStorage,
    lookup_gains_f32: UniquePtr<MlxArray>, // [1, 1, num_heads, head_dim] F32
    value_proj: UnifiedLinear,
    key_projs: Vec<UnifiedLinear>,
    norm_key: Vec<UniquePtr<MlxArray>>,   // F32 [D]
    norm_query: Vec<UniquePtr<MlxArray>>, // F32 [D]
    unified_pre_gamma: UniquePtr<MlxArray>,
    unified_per_hc_scales: UniquePtr<MlxArray>, // [1, 1, hc, D]
}

fn engram_rms(x: &MlxArray, weight_f32: Option<&MlxArray>) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(x);
    let xf = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    let normed = match weight_f32 {
        Some(w) => mlxcel_core::fast_rms_norm(&xf, w, ENGRAM_EPS),
        None => mlxcel_core::fast_rms_norm_no_weight(&xf, ENGRAM_EPS),
    };
    mlxcel_core::astype(&normed, dtype)
}

impl FlashEngram {
    fn from_weights(
        weights: &WeightMap,
        cfg: &HyV4FlashConfig,
        layer_idx: usize,
        offload_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let layer_1based = layer_idx + 1;
        let prefix = format!("model.layers.{layer_idx}.engram_layer");
        let orders = cfg
            .engram_layer_head_vocab_sizes
            .get(&layer_1based.to_string())
            .ok_or_else(|| {
                format!("hy_v4_flash: missing engram_layer_head_vocab_sizes[{layer_1based}]")
            })?;
        if orders.len() != cfg.engram_max_ngram_size - 1
            || orders.iter().any(|o| o.len() != cfg.engram_n_head_per_ngram)
        {
            return Err(format!(
                "hy_v4_flash: invalid engram head layout at layer {layer_1based}"
            ));
        }
        let moduli: Vec<i64> = orders.iter().flat_map(|o| o.iter().copied()).collect();
        let mut offsets = Vec::with_capacity(moduli.len());
        let mut acc = 0_i64;
        for &m in &moduli {
            offsets.push(acc);
            acc += m;
        }
        let num_heads = moduli.len();
        let head_dim = (cfg.engram_n_embed_per_ngram / cfg.engram_n_head_per_ngram) as i32;

        let lt_arr = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.lookup_table"))?,
            mlxcel_core::dtype::INT32,
        );
        mlxcel_core::eval(&lt_arr);
        let lookup_table: Vec<i32> = mlxcel_core::array_to_raw_bytes(&lt_arr)
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let compressed = (lookup_table.iter().copied().max().unwrap_or(0) as i64) + 1;
        let bound = (i64::MAX / compressed.max(1) / 2).max(1) as u64;
        let seed_u64 = (cfg.engram_seed + 10_007_i64 * (layer_1based as i64)) as u64;
        let mut rng = Pcg64::from_seed(seed_u64);
        let multipliers: Vec<i64> = (0..cfg.engram_max_ngram_size)
            .map(|_| (rng.bounded_u64(bound) as i64) * 2 + 1)
            .collect();

        let storage = match offload_dir {
            Some(dir) => Hy4EngramStorage::Offloaded(OffloadedHy4EngramTable::open(dir, layer_idx)?),
            None => Hy4EngramStorage::Resident(UnifiedEmbedding::from_weights(
                weights,
                &format!("{prefix}.multi_head_embedding.embedding"),
                cfg.group_size,
                cfg.bits,
            )?),
        };

        let mut gain_parts = Vec::with_capacity(num_heads);
        for h in 0..num_heads {
            let g = mlxcel_core::astype(
                &*get_weight_copy(weights, &format!("{prefix}.lookup_per_head_norms.{h}.weight"))?,
                mlxcel_core::dtype::FLOAT32,
            );
            gain_parts.push(mlxcel_core::reshape(&g, &[1, 1, 1, head_dim]));
        }
        let gain_refs: Vec<&MlxArray> = gain_parts.iter().map(|a| &**a).collect();
        let lookup_gains_f32 = mlxcel_core::concatenate_many(&gain_refs, 2);

        let value_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.value_proj"),
            cfg.group_size,
            cfg.bits,
        )?;
        let mut key_projs = Vec::with_capacity(cfg.hc_mult);
        let mut norm_key = Vec::with_capacity(cfg.hc_mult);
        let mut norm_query = Vec::with_capacity(cfg.hc_mult);
        let mut scale_parts = Vec::with_capacity(cfg.hc_mult);
        let d = cfg.hidden_size as i32;
        for i in 0..cfg.hc_mult {
            key_projs.push(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.key_projs.{i}"),
                cfg.group_size,
                cfg.bits,
            )?);
            norm_key.push(mlxcel_core::astype(
                &*get_weight_copy(weights, &format!("{prefix}.norm_key.{i}.weight"))?,
                mlxcel_core::dtype::FLOAT32,
            ));
            norm_query.push(mlxcel_core::astype(
                &*get_weight_copy(weights, &format!("{prefix}.norm_query.{i}.weight"))?,
                mlxcel_core::dtype::FLOAT32,
            ));
            let sc = mlxcel_core::astype(
                &*get_weight_copy(weights, &format!("{prefix}.unified_per_hc_scales.{i}"))?,
                mlxcel_core::dtype::FLOAT32,
            );
            scale_parts.push(mlxcel_core::reshape(&sc, &[1, 1, 1, d]));
        }
        let scale_refs: Vec<&MlxArray> = scale_parts.iter().map(|a| &**a).collect();
        let unified_per_hc_scales = mlxcel_core::concatenate_many(&scale_refs, 2);
        let unified_pre_gamma = get_weight_copy(weights, &format!("{prefix}.unified_pre_gamma"))?;

        Ok(Self {
            hc_mult: cfg.hc_mult,
            hidden_size: d,
            max_order: cfg.engram_max_ngram_size,
            heads_per_order: cfg.engram_n_head_per_ngram,
            num_heads,
            head_dim,
            pad_id: cfg.engram_pad_id,
            moduli,
            offsets,
            multipliers,
            lookup_table,
            storage,
            lookup_gains_f32,
            value_proj,
            key_projs,
            norm_key,
            norm_query,
            unified_pre_gamma,
            unified_per_hc_scales,
        })
    }

    fn hash_rows_host(&self, ngrams: &[i32], b: i32, l: i32) -> UniquePtr<MlxArray> {
        let total_pos = (b * l) as usize;
        let lt_len = self.lookup_table.len();
        let pad_comp = self
            .lookup_table
            .get(self.pad_id.max(0) as usize)
            .copied()
            .unwrap_or(0) as i64;
        let mut out_rows = Vec::with_capacity(total_pos * self.num_heads);
        for p in 0..total_pos {
            let base = p * self.max_order;
            let mut mixed = [0_i64; 8];
            for j in 0..self.max_order {
                let id = ngrams[base + j];
                let comp = if id >= 0 && (id as usize) < lt_len {
                    self.lookup_table[id as usize] as i64
                } else {
                    pad_comp
                };
                mixed[j] = comp.wrapping_mul(self.multipliers[j]);
            }
            for order in 2..=self.max_order {
                let mut mix = mixed[0];
                for m_val in &mixed[1..order] {
                    mix ^= *m_val;
                }
                let lo = (order - 2) * self.heads_per_order;
                for h in 0..self.heads_per_order {
                    let idx = lo + h;
                    let r = mix.rem_euclid(self.moduli[idx]) + self.offsets[idx];
                    out_rows.push(r as i32);
                }
            }
        }
        mlxcel_core::from_slice_i32(&out_rows, &[b, l, self.num_heads as i32])
    }

    fn forward(
        &self,
        streams: &MlxArray,
        ngrams_host: &[i32],
        keep_mask: &MlxArray, // [B, L, 1, 1] bool
    ) -> Result<UniquePtr<MlxArray>, String> {
        let dtype = mlxcel_core::array_dtype(streams);
        let shape = mlxcel_core::array_shape(streams);
        let (b, l) = (shape[0], shape[1]);
        let rows = self.hash_rows_host(ngrams_host, b, l);
        let raw_emb = match &self.storage {
            Hy4EngramStorage::Offloaded(table) => table.gather(&rows)?,
            Hy4EngramStorage::Resident(emb) => emb.forward(&rows),
        };
        let x_f32 = mlxcel_core::fast_rms_norm_no_weight(
            &mlxcel_core::astype(&raw_emb, mlxcel_core::dtype::FLOAT32),
            ENGRAM_EPS,
        );
        let x = mlxcel_core::astype(
            &mlxcel_core::multiply(&x_f32, &self.lookup_gains_f32),
            dtype,
        );
        let x = mlxcel_core::reshape(&x, &[b, l, (self.num_heads as i32) * self.head_dim]);

        let inv_sqrt_d = (self.hidden_size as f32).powf(-0.5);
        let mut gate_parts = Vec::with_capacity(self.hc_mult);
        for i in 0..self.hc_mult {
            let key = engram_rms(&self.key_projs[i].forward(&x), Some(&self.norm_key[i]));
            let q_slice = mlxcel_core::squeeze_axis(
                &slice_axis(streams, 2, i as i32, (i + 1) as i32),
                2,
            );
            let query = engram_rms(&q_slice, Some(&self.norm_query[i]));
            let prod_f32 = mlxcel_core::astype(
                &mlxcel_core::multiply(&key, &query),
                mlxcel_core::dtype::FLOAT32,
            );
            let dot = mlxcel_core::astype(&mlxcel_core::sum_axis(&prod_f32, -1, false), dtype);
            let dot = mlxcel_core::astype(
                &mlxcel_core::multiply_scalar(
                    &mlxcel_core::astype(&dot, mlxcel_core::dtype::FLOAT32),
                    inv_sqrt_d,
                ),
                dtype,
            );
            let dot_f32 = mlxcel_core::astype(&dot, mlxcel_core::dtype::FLOAT32);
            let mag = mlxcel_core::sqrt(&mlxcel_core::maximum(
                &mlxcel_core::abs(&dot_f32),
                &scalar_f32(1e-6),
            ));
            let signed = mlxcel_core::where_cond(
                &mlxcel_core::greater(&dot_f32, &scalar_f32(0.0)),
                &mag,
                &mlxcel_core::where_cond(
                    &mlxcel_core::less(&dot_f32, &scalar_f32(0.0)),
                    &mlxcel_core::negative(&mag),
                    &scalar_f32(0.0),
                ),
            );
            let g = mlxcel_core::astype(&mlxcel_core::sigmoid(&signed), dtype);
            gate_parts.push(mlxcel_core::reshape(&g, &[b, l, 1, 1]));
        }
        let gate_refs: Vec<&MlxArray> = gate_parts.iter().map(|a| &**a).collect();
        let gates = mlxcel_core::concatenate_many(&gate_refs, 2); // [B, L, hc, 1]

        let val_norm = engram_rms(&self.value_proj.forward(&x), None);
        let gamma = mlxcel_core::astype(&self.unified_pre_gamma, dtype);
        let main = mlxcel_core::expand_dims(&mlxcel_core::multiply(&gamma, &val_norm), 2); // [B, L, 1, D]
        let scales = mlxcel_core::astype(&self.unified_per_hc_scales, dtype);
        let total_scale = mlxcel_core::add(&gates, &scales);
        let out = mlxcel_core::multiply(&total_scale, &main);
        let zero = mlxcel_core::zeros_like(&out);
        let gated_out = mlxcel_core::where_cond(keep_mask, &out, &zero);
        Ok(mlxcel_core::add(streams, &gated_out))
    }
}

// ==============================================================================
// CompressedIndexer (`DSA` layers, `TrailingRoPE` on last 64 channels)
// ==============================================================================
fn trailing_rope_4d(x: &MlxArray, rope_dims: i32, base: f32, offset: i32) -> UniquePtr<MlxArray> {
    let d = *mlxcel_core::array_shape(x).last().expect("4d last dim");
    let head = d - rope_dims;
    let tail = slice_axis(x, -1, head, d);
    let rot = mlxcel_core::fast_rope(&tail, rope_dims, true, base, 1.0, offset);
    if head == 0 {
        rot
    } else {
        let lead = slice_axis(x, -1, 0, head);
        mlxcel_core::concatenate(&lead, &rot, -1)
    }
}

/// Rotate trailing `rope_dims` of `[B, L, D]` at explicit per-slot positions `start + i - (r - 1)`.
fn trailing_rope_explicit_3d(
    x: &MlxArray,
    start: i32,
    ratio: i32,
    rope_dims: i32,
    base: f32,
) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(x);
    let shape = mlxcel_core::array_shape(x);
    let (b, l, d) = (shape[0], shape[1], shape[2]);
    let head = d - rope_dims;
    let half = rope_dims / 2;

    let mut inv_freq = Vec::with_capacity(half as usize);
    for k in 0..half {
        inv_freq.push(base.powf(-(2.0 * k as f32) / (rope_dims as f32)));
    }
    let mut cos_v = Vec::with_capacity((l * half) as usize);
    let mut sin_v = Vec::with_capacity((l * half) as usize);
    for i in 0..l {
        let pos = (start + i - (ratio - 1)) as f32;
        for &f in &inv_freq {
            let th = pos * f;
            cos_v.push(th.cos());
            sin_v.push(th.sin());
        }
    }
    let cos = mlxcel_core::from_slice_f32(&cos_v, &[1, l, half]);
    let sin = mlxcel_core::from_slice_f32(&sin_v, &[1, l, half]);

    let tail = mlxcel_core::astype(&slice_axis(x, -1, head, d), mlxcel_core::dtype::FLOAT32);
    let pairs = mlxcel_core::reshape(&tail, &[b, l, half, 2]);
    let even = mlxcel_core::squeeze_axis(&slice_axis(&pairs, -1, 0, 1), -1);
    let odd = mlxcel_core::squeeze_axis(&slice_axis(&pairs, -1, 1, 2), -1);
    let r0 = mlxcel_core::subtract(
        &mlxcel_core::multiply(&even, &cos),
        &mlxcel_core::multiply(&odd, &sin),
    );
    let r1 = mlxcel_core::add(
        &mlxcel_core::multiply(&odd, &cos),
        &mlxcel_core::multiply(&even, &sin),
    );
    let stacked = mlxcel_core::concatenate(
        &mlxcel_core::expand_dims(&r0, -1),
        &mlxcel_core::expand_dims(&r1, -1),
        -1,
    );
    let rot = mlxcel_core::astype(&mlxcel_core::reshape(&stacked, &[b, l, rope_dims]), dtype);
    if head == 0 {
        rot
    } else {
        mlxcel_core::concatenate(&slice_axis(x, -1, 0, head), &rot, -1)
    }
}

#[derive(Clone, Copy)]
struct Hy4MropeCtx<'a> {
    planes: Option<&'a MlxArray>,
    delta: i32,
    section: [usize; 3],
}

impl Hy4MropeCtx<'_> {
    fn text_only() -> Self {
        Self {
            planes: None,
            delta: 0,
            section: [12, 10, 10],
        }
    }
}

struct CompressedIndexer {
    n_heads: i32,
    head_dim: i32,
    ratio: i32,
    topk: i32,
    group_topk: i32,
    rope_dims: i32,
    rope_base: f32,
    weight_scale: f32,
    query_projection: UnifiedLinear,
    head_weight_projection: UnifiedLinear,
    token_key_projection: UnifiedLinear,
    token_key_norm: RMSNorm,
    key_value_w_t: UniquePtr<MlxArray>, // [D, D] F32
    key_gate_w_t: UniquePtr<MlxArray>,  // [D, D] F32
    key_norm: RMSNorm,
    intra_group_ape: UniquePtr<MlxArray>, // [ratio, D] F32
}

impl CompressedIndexer {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &HyV4FlashConfig,
    ) -> Result<Self, String> {
        let h = cfg.compressed_indexer_num_attention_heads as i32;
        let d = cfg.compressed_indexer_head_dim as i32;
        let r = cfg.compressed_indexer_compress_ratio as i32;
        let topk = cfg.index_topk as i32;
        let kv_w = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.key_value_projection.weight"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        let kg_w = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.key_gate_projection.weight"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        let ape = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.intra_group_ape"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        Ok(Self {
            n_heads: h,
            head_dim: d,
            ratio: r,
            topk,
            group_topk: topk / r,
            rope_dims: cfg.qk_rope_head_dim as i32,
            rope_base: cfg.sparse_rope_theta,
            weight_scale: ((h as f32) * (d as f32)).powf(-0.5),
            query_projection: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.query_projection"),
                cfg.group_size,
                cfg.bits,
            )?,
            head_weight_projection: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.head_weight_projection"),
                cfg.group_size,
                cfg.bits,
            )?,
            token_key_projection: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.token_key_projection"),
                cfg.group_size,
                cfg.bits,
            )?,
            token_key_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.token_key_norm.weight"))?,
                cfg.rms_norm_eps,
            ),
            key_value_w_t: mlxcel_core::contiguous(&mlxcel_core::transpose(&kv_w), false),
            key_gate_w_t: mlxcel_core::contiguous(&mlxcel_core::transpose(&kg_w), false),
            key_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.key_norm.weight"))?,
                cfg.rms_norm_eps,
            ),
            intra_group_ape: ape,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        qr: &MlxArray,
        cache: &mut Hy4FlashLayerCache,
        start: i32,
        mrope: Hy4MropeCtx<'_>,
    ) -> Option<UniquePtr<MlxArray>> {
        let dtype = mlxcel_core::array_dtype(x);
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let r = self.ratio;
        let d = self.head_dim;

        let tokens = mlxcel_core::astype(
            &self
                .token_key_norm
                .forward(&self.token_key_projection.forward(x)),
            dtype,
        );

        let prior = (r - 1).min(start);
        let mut seq_parts: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(3);
        if prior < r - 1 {
            seq_parts.push(mlxcel_core::zeros(&[b, r - 1 - prior, d], dtype));
        }
        if prior > 0
            && let Some(prev_toks) = &cache.idx_tokens
        {
            seq_parts.push(slice_axis(prev_toks, 1, start - prior, start));
        }
        seq_parts.push(mlxcel_core::copy(&tokens));
        let seq_refs: Vec<&MlxArray> = seq_parts.iter().map(|a| &**a).collect();
        let seq_f32 = mlxcel_core::astype(
            &mlxcel_core::concatenate_many(&seq_refs, 1),
            mlxcel_core::dtype::FLOAT32,
        );

        let values = mlxcel_core::matmul(&seq_f32, &self.key_value_w_t);
        let gates = mlxcel_core::matmul(&seq_f32, &self.key_gate_w_t);

        let mut v_slices = Vec::with_capacity(r as usize);
        let mut g_slices = Vec::with_capacity(r as usize);
        for j in 0..r {
            v_slices.push(mlxcel_core::expand_dims(
                &slice_axis(&values, 1, j, j + l),
                2,
            ));
            let ape_j = mlxcel_core::reshape(&slice_axis(&self.intra_group_ape, 0, j, j + 1), &[1, 1, d]);
            let gj = mlxcel_core::add(&slice_axis(&gates, 1, j, j + l), &ape_j);
            g_slices.push(mlxcel_core::expand_dims(&gj, 2));
        }
        let v_refs: Vec<&MlxArray> = v_slices.iter().map(|a| &**a).collect();
        let g_refs: Vec<&MlxArray> = g_slices.iter().map(|a| &**a).collect();
        let v_stack = mlxcel_core::concatenate_many(&v_refs, 2); // [B, L, r, D]
        let g_stack = mlxcel_core::concatenate_many(&g_refs, 2);
        let pooled = mlxcel_core::sum_axis(
            &mlxcel_core::multiply(&v_stack, &mlxcel_core::softmax_precise(&g_stack, 2)),
            2,
            false,
        );
        let pooled = mlxcel_core::astype(&self.key_norm.forward(&pooled), dtype);
        let pooled =
            trailing_rope_explicit_3d(&pooled, start, r, self.rope_dims, self.rope_base);

        let closes_vec: Vec<i32> = (0..l)
            .map(|i| {
                let slot = start + i;
                i32::from(slot >= r - 1 && slot % r == r - 1)
            })
            .collect();
        let closes_mask = mlxcel_core::greater(
            &mlxcel_core::from_slice_i32(&closes_vec, &[1, l, 1]),
            &mlxcel_core::zeros(&[1], mlxcel_core::dtype::INT32),
        );
        let zero_p = mlxcel_core::zeros_like(&pooled);
        let pooled_closed = mlxcel_core::where_cond(&closes_mask, &pooled, &zero_p);

        let all_tokens = match cache.idx_tokens.take() {
            Some(prev) => mlxcel_core::concatenate(&prev, &tokens, 1),
            None => tokens,
        };
        let all_pooled = match cache.idx_pooled.take() {
            Some(prev) => mlxcel_core::concatenate(&prev, &pooled_closed, 1),
            None => pooled_closed,
        };
        let total = start + l;
        cache.idx_tokens = Some(all_tokens);
        cache.idx_pooled = Some(mlxcel_core::copy(&all_pooled));

        if total <= self.topk {
            return None;
        }

        // Long-context sparse selection (`total > 2048`): select `group_topk - 1` closed groups + own group.
        let count = total / r;
        let ends: Vec<i32> = (0..count).map(|g| (r - 1) + r * g).collect();
        let ends_arr = mlxcel_core::from_slice_i32(&ends, &[count]);
        let groups = mlxcel_core::astype(
            &mlxcel_core::take(&all_pooled, &ends_arr, 1),
            mlxcel_core::dtype::FLOAT32,
        ); // [B, count, D]
        let q = mlxcel_core::reshape(
            &self.query_projection.forward(qr),
            &[b, l, self.n_heads, self.head_dim],
        );
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]); // [B, H, L, D]
        let q_rot = match mrope.planes {
            Some(planes) if start + l <= mlxcel_core::array_shape(planes)[2] => {
                vision::mrope_rotate_trailing_4d(
                    &q,
                    planes,
                    start,
                    self.rope_dims,
                    self.rope_base,
                    mrope.section,
                )
            }
            _ => trailing_rope_4d(&q, self.rope_dims, self.rope_base, start + mrope.delta),
        };
        let q = mlxcel_core::astype(&q_rot, mlxcel_core::dtype::FLOAT32);
        let w = mlxcel_core::multiply_scalar(
            &mlxcel_core::astype(
                &self.head_weight_projection.forward(x),
                mlxcel_core::dtype::FLOAT32,
            ),
            self.weight_scale,
        ); // [B, L, H]
        let w = mlxcel_core::expand_dims(&mlxcel_core::transpose_axes(&w, &[0, 2, 1]), -1); // [B, H, L, 1]
        let keys_t = mlxcel_core::transpose_axes(
            &mlxcel_core::expand_dims(&groups, 1),
            &[0, 1, 3, 2],
        ); // [B, 1, D, count]
        let raw_scores = mlxcel_core::maximum(
            &mlxcel_core::matmul(&q, &keys_t),
            &scalar_f32(0.0),
        );
        let logits = mlxcel_core::sum_axis(&mlxcel_core::multiply(&raw_scores, &w), 1, false); // [B, L, count]

        let mut vis_vec = Vec::with_capacity((l * count) as usize);
        for i in 0..l {
            let own_g = (start + i) / r;
            for g in 0..count {
                vis_vec.push(if g < own_g && ends[g as usize] < total {
                    1_i32
                } else {
                    0_i32
                });
            }
        }
        let vis = mlxcel_core::greater(
            &mlxcel_core::from_slice_i32(&vis_vec, &[1, l, count]),
            &mlxcel_core::zeros(&[1], mlxcel_core::dtype::INT32),
        );
        let neg_inf = scalar_f32(f32::NEG_INFINITY);
        let masked_logits = mlxcel_core::where_cond(&vis, &logits, &neg_inf);
        let keep = (self.group_topk - 1).min(count);
        let chosen = slice_axis(
            &mlxcel_core::argpartition(&mlxcel_core::negative(&masked_logits), keep - 1, -1),
            -1,
            0,
            keep,
        );
        let picked_vals = mlxcel_core::take_along_axis(&masked_logits, &chosen, -1);
        let picked_ok = mlxcel_core::greater(&picked_vals, &neg_inf);
        let chosen_slots = mlxcel_core::multiply_scalar(
            &mlxcel_core::astype(&chosen, mlxcel_core::dtype::INT32),
            r as f32,
        );
        let total_arr = mlxcel_core::full_f32(&[1], total as f32, mlxcel_core::dtype::INT32);
        let picks = mlxcel_core::where_cond(
            &picked_ok,
            &mlxcel_core::astype(&chosen_slots, mlxcel_core::dtype::INT32),
            &total_arr,
        );
        let own_slots_vec: Vec<i32> = (0..l).map(|i| ((start + i) / r) * r).collect();
        let own_slots = mlxcel_core::broadcast_to(
            &mlxcel_core::from_slice_i32(&own_slots_vec, &[1, l, 1]),
            &[b, l, 1],
        );
        let all_groups = mlxcel_core::concatenate(&picks, &own_slots, -1); // [B, L, keep + 1]
        let expand_arr = mlxcel_core::from_slice_i32(&(0..r).collect::<Vec<i32>>(), &[1, 1, 1, r]);
        let expanded = mlxcel_core::add(&mlxcel_core::expand_dims(&all_groups, -1), &expand_arr);
        let flat = mlxcel_core::reshape(&expanded, &[b, 1, l, (keep + 1) * r]);
        Some(mlxcel_core::astype(&flat, mlxcel_core::dtype::INT32))
    }
}

// ==============================================================================
// Gated MLA Attention (`SWA` 64H W=512 + `DSA` 32H + `post_proj_norm`)
// ==============================================================================
fn sink_sdpa(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
    sinks: &MlxArray,
) -> UniquePtr<MlxArray> {
    let sinks_cast = mlxcel_core::astype(sinks, mlxcel_core::array_dtype(q));
    let mask_ptr = mask.map_or(std::ptr::null(), |m| m as *const MlxArray);
    // SAFETY: `mask_ptr` is null or borrows `mask`, and `sinks_cast` is live for the call.
    unsafe {
        mlxcel_core::fast_scaled_dot_product_attention_with_sinks(
            q,
            k,
            v,
            scale,
            mask_ptr,
            &*sinks_cast as *const MlxArray,
        )
    }
}

struct FlashAttention {
    #[allow(dead_code)]
    kind: FlashAttnKind,
    num_heads: i32,
    nope: i32,
    rope_dim: i32,
    v_head_dim: i32,
    rank: i32,
    scale: f32,
    rope_theta: f32,
    window: Option<i32>,
    q_a_proj: UnifiedLinear,
    q_a_layernorm: RMSNorm,
    q_b_proj: UnifiedLinear,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q_decode: UniquePtr<MlxArray>, // [H, nope, rank]
    unembed_out_t: UniquePtr<MlxArray>,  // [H, rank, value]
    linear_gate: UnifiedLinear,
    o_proj: UnifiedLinear,
    post_proj_norm: RMSNorm,
    sinks: UniquePtr<MlxArray>, // [H] F32
    compressed_indexer: Option<CompressedIndexer>,
}

impl FlashAttention {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &HyV4FlashConfig,
        layer: usize,
    ) -> Result<Self, String> {
        let kind = cfg.attention_kinds[layer];
        let (h_u, nope_u, rope_u, val_u) = cfg.head_dims(layer);
        let (heads, nope, rope_dim, v_head_dim) =
            (h_u as i32, nope_u as i32, rope_u as i32, val_u as i32);
        let rank = cfg.kv_lora_rank as i32;
        let scale = ((nope + rope_dim) as f32).powf(-0.5);
        let rope_theta = match kind {
            FlashAttnKind::Sparse => cfg.sparse_rope_theta,
            FlashAttnKind::Sliding => cfg.sliding_rope_theta,
        };
        let window = match kind {
            FlashAttnKind::Sliding => Some(cfg.sliding_window as i32),
            FlashAttnKind::Sparse => None,
        };

        let (embed_q_decode, unembed_out_t) =
            if let Ok(kv_b) = get_weight_copy(weights, &format!("{prefix}.kv_b_proj.weight")) {
                let w = mlxcel_core::reshape(&kv_b, &[heads, nope + v_head_dim, rank]);
                let eq = mlxcel_core::contiguous(&slice_axis(&w, 1, 0, nope), false);
                let uo = slice_axis(&w, 1, nope, nope + v_head_dim);
                let uo_t =
                    mlxcel_core::contiguous(&mlxcel_core::transpose_axes(&uo, &[0, 2, 1]), false);
                (eq, uo_t)
            } else {
                // Converted layout (`embed_q.weight` `[H, rank, nope]`, `unembed_out.weight` `[H, val, rank]`)
                let eq_w = get_weight_copy(weights, &format!("{prefix}.embed_q.weight"))?;
                let uo_w = get_weight_copy(weights, &format!("{prefix}.unembed_out.weight"))?;
                (
                    mlxcel_core::contiguous(&mlxcel_core::transpose_axes(&eq_w, &[0, 2, 1]), false),
                    mlxcel_core::contiguous(&mlxcel_core::transpose_axes(&uo_w, &[0, 2, 1]), false),
                )
            };

        let sinks = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.learnable_sink_param"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        let compressed_indexer = match kind {
            FlashAttnKind::Sparse => Some(CompressedIndexer::from_weights(
                weights,
                &format!("{prefix}.compressed_indexer"),
                cfg,
            )?),
            FlashAttnKind::Sliding => None,
        };

        Ok(Self {
            kind,
            num_heads: heads,
            nope,
            rope_dim,
            v_head_dim,
            rank,
            scale,
            rope_theta,
            window,
            q_a_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_a_proj"),
                cfg.group_size,
                cfg.bits,
            )?,
            q_a_layernorm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.q_a_layernorm.weight"))?,
                cfg.rms_norm_eps,
            ),
            q_b_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_b_proj"),
                cfg.group_size,
                cfg.bits,
            )?,
            kv_a_proj_with_mqa: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.kv_a_proj_with_mqa"),
                cfg.group_size,
                cfg.bits,
            )?,
            kv_a_layernorm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.kv_a_layernorm.weight"))?,
                cfg.rms_norm_eps,
            ),
            embed_q_decode,
            unembed_out_t,
            linear_gate: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.linear_gate"),
                cfg.group_size,
                cfg.bits,
            )?,
            o_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.o_proj"),
                cfg.group_size,
                cfg.bits,
            )?,
            post_proj_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.post_proj_norm.weight"))?,
                cfg.rms_norm_eps,
            ),
            sinks,
            compressed_indexer,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut Hy4FlashLayerCache,
        mrope: Hy4MropeCtx<'_>,
    ) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(x);
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);

        let gate = mlxcel_core::sigmoid(&mlxcel_core::reshape(
            &self.linear_gate.forward(x),
            &[b, l, self.num_heads, self.v_head_dim],
        ));
        let qr = self.q_a_layernorm.forward(&self.q_a_proj.forward(x));
        let q = mlxcel_core::transpose_axes(
            &mlxcel_core::reshape(
                &self.q_b_proj.forward(&qr),
                &[b, l, self.num_heads, self.nope + self.rope_dim],
            ),
            &[0, 2, 1, 3],
        );
        let q_nope = slice_axis(&q, -1, 0, self.nope);
        let q_pe_raw = slice_axis(&q, -1, self.nope, self.nope + self.rope_dim);

        let kv_mqa = self.kv_a_proj_with_mqa.forward(x);
        let latent_raw = slice_axis(&kv_mqa, -1, 0, self.rank);
        let k_pe_raw = mlxcel_core::transpose_axes(
            &mlxcel_core::reshape(
                &slice_axis(&kv_mqa, -1, self.rank, self.rank + self.rope_dim),
                &[b, l, 1, self.rope_dim],
            ),
            &[0, 2, 1, 3],
        );
        let latent_new = mlxcel_core::expand_dims(&self.kv_a_layernorm.forward(&latent_raw), 1);

        let offset = cache.offset;
        let (q_pe, k_pe_new) = match mrope.planes {
            Some(planes) if offset + l <= mlxcel_core::array_shape(planes)[2] => (
                vision::mrope_rotate_trailing_4d(
                    &q_pe_raw,
                    planes,
                    offset,
                    self.rope_dim,
                    self.rope_theta,
                    mrope.section,
                ),
                vision::mrope_rotate_trailing_4d(
                    &k_pe_raw,
                    planes,
                    offset,
                    self.rope_dim,
                    self.rope_theta,
                    mrope.section,
                ),
            ),
            _ => {
                let eff_offset = offset + mrope.delta;
                (
                    mlxcel_core::fast_rope(
                        &q_pe_raw,
                        self.rope_dim,
                        true,
                        self.rope_theta,
                        1.0,
                        eff_offset,
                    ),
                    mlxcel_core::fast_rope(
                        &k_pe_raw,
                        self.rope_dim,
                        true,
                        self.rope_theta,
                        1.0,
                        eff_offset,
                    ),
                )
            }
        };

        let topk = self
            .compressed_indexer
            .as_ref()
            .and_then(|idx| idx.forward(x, &qr, cache, offset, mrope));

        let prev_cached = cache
            .latent
            .as_ref()
            .map_or(0, |lat| mlxcel_core::array_shape(lat)[2]);
        let full_latent = match cache.latent.take() {
            Some(prev) => mlxcel_core::concatenate(&prev, &latent_new, 2),
            None => latent_new,
        };
        let full_k_pe = match cache.k_pe.take() {
            Some(prev) => mlxcel_core::concatenate(&prev, &k_pe_new, 2),
            None => k_pe_new,
        };
        let total_len = mlxcel_core::array_shape(&full_latent)[2];
        cache.offset += l;

        if let Some(win) = self.window {
            let keep = total_len.min(win);
            cache.latent = Some(slice_axis(&full_latent, 2, total_len - keep, total_len));
            cache.k_pe = Some(slice_axis(&full_k_pe, 2, total_len - keep, total_len));
        } else {
            cache.latent = Some(mlxcel_core::copy(&full_latent));
            cache.k_pe = Some(mlxcel_core::copy(&full_k_pe));
        }

        let values = if l == 1 {
            self.decode_one(&q_nope, &q_pe, &full_latent, &full_k_pe, topk.as_deref())
        } else {
            self.prefill_many(
                &q_nope,
                &q_pe,
                &full_latent,
                &full_k_pe,
                prev_cached,
                total_len,
                topk.as_deref(),
                dtype,
            )
        };

        let gated = mlxcel_core::multiply(
            &mlxcel_core::transpose_axes(&values, &[0, 2, 1, 3]),
            &gate,
        );
        let flat = mlxcel_core::reshape(&gated, &[b, l, self.num_heads * self.v_head_dim]);
        self.post_proj_norm.forward(&self.o_proj.forward(&flat))
    }

    fn decode_one(
        &self,
        q_nope: &MlxArray,
        q_pe: &MlxArray,
        full_latent: &MlxArray,
        full_k_pe: &MlxArray,
        topk: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(q_pe);
        let (lat_src, pe_src, valid_mask) = if let Some(tk) = topk {
            // `tk` is `[B, 1, 1, K]` INT32
            let total = mlxcel_core::array_shape(full_latent)[2];
            let k_cnt = mlxcel_core::array_shape(tk)[3];
            let tk_3d = mlxcel_core::reshape(tk, &[mlxcel_core::array_shape(tk)[0], 1, k_cnt]);
            let lim = mlxcel_core::full_f32(&[1], (total - 1) as f32, mlxcel_core::dtype::INT32);
            let tot_arr = mlxcel_core::full_f32(&[1], total as f32, mlxcel_core::dtype::INT32);
            let valid = mlxcel_core::less(&tk_3d, &tot_arr);
            let safe = mlxcel_core::expand_dims(&mlxcel_core::minimum(&tk_3d, &lim), -1);
            let b = mlxcel_core::array_shape(tk)[0];
            let lat_idx = mlxcel_core::broadcast_to(&safe, &[b, 1, k_cnt, self.rank]);
            let pe_idx = mlxcel_core::broadcast_to(&safe, &[b, 1, k_cnt, self.rope_dim]);
            (
                mlxcel_core::take_along_axis(full_latent, &lat_idx, 2),
                mlxcel_core::take_along_axis(full_k_pe, &pe_idx, 2),
                Some(mlxcel_core::expand_dims(&valid, 2)),
            )
        } else if let Some(win) = self.window {
            let total = mlxcel_core::array_shape(full_latent)[2];
            let keep = total.min(win);
            (
                slice_axis(full_latent, 2, total - keep, total),
                slice_axis(full_k_pe, 2, total - keep, total),
                None,
            )
        } else {
            (
                mlxcel_core::copy(full_latent),
                mlxcel_core::copy(full_k_pe),
                None,
            )
        };

        let q_pe_scaled = mlxcel_core::multiply_scalar(q_pe, self.scale);
        let mut pe_scores = mlxcel_core::matmul(
            &q_pe_scaled,
            &mlxcel_core::transpose_axes(&pe_src, &[0, 1, 3, 2]),
        );
        if let Some(valid) = valid_mask {
            let min_val = mlxcel_core::full_f32(&[1], -1e30, dtype);
            pe_scores = mlxcel_core::where_cond(&valid, &pe_scores, &min_val);
        }
        let eq = mlxcel_core::astype(&self.embed_q_decode, dtype);
        let q_latent = mlxcel_core::matmul(q_nope, &eq);
        let out = sink_sdpa(
            &q_latent,
            &lat_src,
            &lat_src,
            self.scale,
            Some(&pe_scores),
            &self.sinks,
        );
        let uo = mlxcel_core::astype(&self.unembed_out_t, dtype);
        mlxcel_core::matmul(&out, &uo)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_many(
        &self,
        q_nope: &MlxArray,
        q_pe: &MlxArray,
        full_latent: &MlxArray,
        full_k_pe: &MlxArray,
        prev_cached: i32,
        total_len: i32,
        topk: Option<&MlxArray>,
        dtype: i32,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(q_nope)[2];
        let eq_prefill = mlxcel_core::transpose_axes(
            &mlxcel_core::astype(&self.embed_q_decode, dtype),
            &[0, 2, 1],
        );
        let k_nope = mlxcel_core::matmul(full_latent, &eq_prefill);
        let k_pe_rep = mlxcel_core::utils::repeat_kv(full_k_pe, self.num_heads);
        let keys = mlxcel_core::concatenate(&k_nope, &k_pe_rep, -1);
        let uo = mlxcel_core::astype(&self.unembed_out_t, dtype);
        let values = mlxcel_core::matmul(full_latent, &uo);
        let queries = mlxcel_core::concatenate(q_nope, q_pe, -1);

        let pure_causal = topk.is_none()
            && prev_cached == 0
            && match self.window {
                None => true,
                Some(win) => total_len <= win,
            };
        if pure_causal {
            let sinks_cast = mlxcel_core::astype(&self.sinks, dtype);
            return mlxcel_core::causal_prefill_attention(
                &queries,
                &keys,
                &values,
                self.scale,
                0,
                Some(&sinks_cast),
            );
        }

        // General additive mask (`[B_or_1, 1, L, total_len]`) for SWA > 512, chunked prefill, or DSA > 2048.
        let mut mask_vals = vec![-1e30_f32; (l * total_len) as usize];
        let win = self.window.unwrap_or(i32::MAX);
        for qi in 0..l {
            let q_pos = prev_cached + qi;
            let lo = (q_pos - win + 1).max(0);
            for ki in lo..=q_pos.min(total_len - 1) {
                mask_vals[(qi * total_len + ki) as usize] = 0.0;
            }
        }

        if let Some(tk) = topk {
            mlxcel_core::eval(tk);
            let tk_shape = mlxcel_core::array_shape(tk);
            let b = tk_shape[0];
            let k_cnt = tk_shape[3];
            let raw = mlxcel_core::array_to_raw_bytes(tk);
            let tk_ids: Vec<i32> = raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut b_mask = vec![-1e30_f32; (b * l * total_len) as usize];
            for bi in 0..b {
                for qi in 0..l {
                    let q_pos = prev_cached + qi;
                    let base = ((bi * l + qi) * k_cnt) as usize;
                    for c in 0..(k_cnt as usize) {
                        let slot = tk_ids[base + c];
                        if slot >= 0 && slot <= q_pos && slot < total_len {
                            b_mask[((bi * l + qi) * total_len + slot) as usize] = 0.0;
                        }
                    }
                }
            }
            let mask_arr = mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&b_mask, &[b, 1, l, total_len]),
                dtype,
            );
            return sink_sdpa(
                &queries,
                &keys,
                &values,
                self.scale,
                Some(&mask_arr),
                &self.sinks,
            );
        }

        let mask_arr = mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&mask_vals, &[1, 1, l, total_len]),
            dtype,
        );
        sink_sdpa(
            &queries,
            &keys,
            &values,
            self.scale,
            Some(&mask_arr),
            &self.sinks,
        )
    }
}

// ==============================================================================
// Dense MLP (`L0` + `shared_experts`) and Latent 512-Expert MoE (`L1..L41`)
// ==============================================================================
struct FlashDenseMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    post_fc2_norm: Option<RMSNorm>,
}

impl FlashDenseMlp {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &HyV4FlashConfig,
        with_post_norm: bool,
    ) -> Result<Self, String> {
        let post_fc2_norm = if with_post_norm {
            Some(RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.post_fc2_norm.weight"))?,
                cfg.rms_norm_eps,
            ))
        } else {
            None
        };
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                cfg.group_size,
                cfg.bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.up_proj"),
                cfg.group_size,
                cfg.bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                cfg.group_size,
                cfg.bits,
            )?,
            post_fc2_norm,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let act = mlxcel_core::multiply(
            &silu(&self.gate_proj.forward(x)),
            &self.up_proj.forward(x),
        );
        let y = self.down_proj.forward(&act);
        match &self.post_fc2_norm {
            Some(norm) => norm.forward(&y),
            None => y,
        }
    }
}

struct FlashRouter {
    weight_f32_t: UniquePtr<MlxArray>, // [hidden, n_experts] F32
    bias_f32: UniquePtr<MlxArray>,     // [n_experts] F32
    top_k: i32,
    n_group: i32,
    topk_group: i32,
    norm_topk_prob: bool,
    route_scale: f32,
}

impl FlashRouter {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &HyV4FlashConfig,
    ) -> Result<Self, String> {
        let w = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.weight"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        let b = mlxcel_core::astype(
            &*get_weight_copy(weights, &format!("{prefix}.e_score_correction_bias"))?,
            mlxcel_core::dtype::FLOAT32,
        );
        Ok(Self {
            weight_f32_t: mlxcel_core::contiguous(&mlxcel_core::transpose(&w), false),
            bias_f32: b,
            top_k: cfg.num_experts_per_tok as i32,
            n_group: cfg.n_group as i32,
            topk_group: cfg.topk_group as i32,
            norm_topk_prob: cfg.norm_topk_prob,
            route_scale: cfg.routed_scaling_factor,
        })
    }

    fn forward(&self, x_2d: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let moe_hook = crate::special::moe_router::is_moe_hook_active();
        let xf = mlxcel_core::astype(x_2d, mlxcel_core::dtype::FLOAT32);
        let logits = mlxcel_core::matmul(&xf, &self.weight_f32_t);
        let n_experts = *mlxcel_core::array_shape(&logits).last().unwrap_or(&0) as usize;
        let logits = if moe_hook {
            crate::special::moe_router::apply_pre_router_overrides(logits, n_experts)
        } else {
            logits
        };
        let scores = mlxcel_core::sigmoid(&logits);
        if moe_hook {
            crate::special::moe_router::observe_router_probabilities(
                &scores,
                self.top_k as usize,
                false,
                None,
            );
        }
        let mut choice = mlxcel_core::add(&scores, &self.bias_f32);
        if moe_hook
            && let Some(sel_bias) =
                crate::special::moe_router::inkling_selection_bias_override(n_experts)
        {
            choice = mlxcel_core::add(&choice, &sel_bias);
        }
        if self.n_group > 1 {
            choice = crate::models::switch_layers::group_mask_scores(
                &choice,
                self.n_group,
                self.topk_group,
            );
        }
        let order = mlxcel_core::argpartition(&mlxcel_core::negative(&choice), self.top_k - 1, -1);
        let indices = slice_axis(&order, -1, 0, self.top_k);
        let mut weights = mlxcel_core::take_along_axis(&scores, &indices, -1);
        if self.norm_topk_prob && self.top_k > 1 {
            let sum = mlxcel_core::sum_axis(&weights, -1, true);
            weights = mlxcel_core::divide(&weights, &mlxcel_core::add(&sum, &scalar_f32(1e-20)));
        }
        let mut weights = mlxcel_core::multiply_scalar(&weights, self.route_scale);
        if moe_hook {
            weights = crate::special::moe_router::apply_post_topk_overrides(
                &indices, weights, n_experts,
            );
        }
        (indices, weights)
    }
}

struct FlashMoE {
    router: FlashRouter,
    routed_down: Option<UnifiedLinear>,
    routed_up: Option<UnifiedLinear>,
    projs: Hy4SwitchProjections,
    /// Must drop AFTER `projs` (`projs`'s `SwitchLinear` views wrap `stream`'s wired buffers).
    stream: Option<Hy4LayerStream>,
    shared: FlashDenseMlp,
    combine_output_norm: RMSNorm,
}

impl FlashMoE {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &HyV4FlashConfig,
        layer_idx: usize,
        expert_stream: Option<&Arc<Hy4ExpertStream>>,
    ) -> Result<Self, String> {
        let router = FlashRouter::from_weights(weights, &format!("{prefix}.gate"), cfg)?;
        let routed_down = if weights
            .contains_key(&format!("{prefix}.routed_expert_down_proj.weight"))
            || weights.contains_key(&format!(
                "language_model.{prefix}.routed_expert_down_proj.weight"
            ))
        {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.routed_expert_down_proj"),
                cfg.group_size,
                cfg.bits,
            )?)
        } else {
            None
        };
        let routed_up = if weights.contains_key(&format!("{prefix}.routed_expert_up_proj.weight"))
            || weights.contains_key(&format!(
                "language_model.{prefix}.routed_expert_up_proj.weight"
            ))
        {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.routed_expert_up_proj"),
                cfg.group_size,
                cfg.bits,
            )?)
        } else {
            None
        };

        let (projs, layer_stream) = if let Some(plan) = expert_stream {
            let exp_prefix = format!("{prefix}.switch_mlp");
            let (ls, map) = Hy4LayerStream::new(Arc::clone(plan), layer_idx, &exp_prefix)?;
            let gate_proj = SwitchLinear::from_weights(
                &map,
                &format!("{exp_prefix}.gate_proj"),
                cfg.group_size,
                cfg.bits,
            )?;
            let up_proj = SwitchLinear::from_weights(
                &map,
                &format!("{exp_prefix}.up_proj"),
                cfg.group_size,
                cfg.bits,
            )?;
            let down_proj = SwitchLinear::from_weights(
                &map,
                &format!("{exp_prefix}.down_proj"),
                cfg.group_size,
                cfg.bits,
            )?;
            (
                Hy4SwitchProjections {
                    gate_proj,
                    up_proj,
                    down_proj,
                    swiglu_limit: cfg.swiglu_limit,
                },
                Some(ls),
            )
        } else if let Ok(fused) = get_weight_copy(weights, &format!("{prefix}.experts.gate_up_proj"))
        {
            let dn = get_weight_copy(weights, &format!("{prefix}.experts.down_proj"))?;
            let mid = mlxcel_core::array_shape(&fused)[1] / 2;
            let mut local = WeightMap::new();
            local.insert(
                "switch_mlp.gate_proj.weight".to_string(),
                mlxcel_core::contiguous(&slice_axis(&fused, 1, 0, mid), false),
            );
            local.insert(
                "switch_mlp.up_proj.weight".to_string(),
                mlxcel_core::contiguous(&slice_axis(&fused, 1, mid, mid * 2), false),
            );
            local.insert("switch_mlp.down_proj.weight".to_string(), dn);
            (
                Hy4SwitchProjections {
                    gate_proj: SwitchLinear::from_weights(
                        &local,
                        "switch_mlp.gate_proj",
                        cfg.group_size,
                        cfg.bits,
                    )?,
                    up_proj: SwitchLinear::from_weights(
                        &local,
                        "switch_mlp.up_proj",
                        cfg.group_size,
                        cfg.bits,
                    )?,
                    down_proj: SwitchLinear::from_weights(
                        &local,
                        "switch_mlp.down_proj",
                        cfg.group_size,
                        cfg.bits,
                    )?,
                    swiglu_limit: cfg.swiglu_limit,
                },
                None,
            )
        } else {
            let exp_prefix = format!("{prefix}.switch_mlp");
            (
                Hy4SwitchProjections {
                    gate_proj: SwitchLinear::from_weights(
                        weights,
                        &format!("{exp_prefix}.gate_proj"),
                        cfg.group_size,
                        cfg.bits,
                    )?,
                    up_proj: SwitchLinear::from_weights(
                        weights,
                        &format!("{exp_prefix}.up_proj"),
                        cfg.group_size,
                        cfg.bits,
                    )?,
                    down_proj: SwitchLinear::from_weights(
                        weights,
                        &format!("{exp_prefix}.down_proj"),
                        cfg.group_size,
                        cfg.bits,
                    )?,
                    swiglu_limit: cfg.swiglu_limit,
                },
                None,
            )
        };

        let shared =
            FlashDenseMlp::from_weights(weights, &format!("{prefix}.shared_experts"), cfg, false)?;
        let combine_output_norm = RMSNorm::new(
            get_weight_copy(weights, &format!("{prefix}.combine_output_norm.weight"))?,
            cfg.rms_norm_eps,
        );

        Ok(Self {
            router,
            routed_down,
            routed_up,
            projs,
            stream: layer_stream,
            shared,
            combine_output_norm,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let d = *shape.last().expect("moe last dim");
        let rows: i32 = shape[..shape.len() - 1].iter().product();
        let x_2d = mlxcel_core::reshape(x, &[rows, d]);
        let (inds, weights_f32) = self.router.forward(&x_2d);
        let routed_in = match &self.routed_down {
            Some(down) => down.forward(&x_2d),
            None => mlxcel_core::copy(&x_2d),
        };
        let mut y = match &self.stream {
            Some(ls) => ls.forward(&self.projs, &routed_in, &inds, &weights_f32),
            None => self.projs.forward_resident(&routed_in, &inds, &weights_f32),
        };
        if let Some(up) = &self.routed_up {
            y = up.forward(&y);
        }
        let combined = mlxcel_core::add(&y, &self.shared.forward(&x_2d));
        let normed = self.combine_output_norm.forward(&combined);
        mlxcel_core::reshape(&normed, &shape)
    }

    /// Run `N` distinct variable-length `[1, L_i, D]` sequences through this MoE layer in a SINGLE
    /// concatenated expert-stream pass so SSD-streamed expert slots are shared across all `N` prompts!
    fn forward_multi_sequences(
        &self,
        xs: &[UniquePtr<MlxArray>],
        per_prompt_moe_obs: Option<&mut [Vec<crate::special::moe_router::LayerRouterObservation>]>,
    ) -> Vec<UniquePtr<MlxArray>> {
        if xs.is_empty() {
            return Vec::new();
        }
        let mut shapes = Vec::with_capacity(xs.len());
        let mut lengths = Vec::with_capacity(xs.len());
        let mut routed_ins = Vec::with_capacity(xs.len());
        let mut inds_list = Vec::with_capacity(xs.len());
        let mut weights_list = Vec::with_capacity(xs.len());
        let mut shared_outs = Vec::with_capacity(xs.len());
        let mut obs_opt = per_prompt_moe_obs;

        for (i, x) in xs.iter().enumerate() {
            let shape = mlxcel_core::array_shape(x);
            let d = *shape.last().expect("moe last dim");
            let rows: i32 = shape[..shape.len() - 1].iter().product();
            let x_2d = mlxcel_core::reshape(x, &[rows, d]);
            let (inds, weights_f32) = self.router.forward(&x_2d);
            if let Some(ref mut obs_vec) = obs_opt {
                let mut drained = crate::special::moe_router::take_captured_moe_visits();
                obs_vec[i].append(&mut drained);
            }
            let routed_in = match &self.routed_down {
                Some(down) => down.forward(&x_2d),
                None => mlxcel_core::copy(&x_2d),
            };
            let sh_out = self.shared.forward(&x_2d);
            shapes.push(shape);
            lengths.push(rows);
            routed_ins.push(routed_in);
            inds_list.push(inds);
            weights_list.push(weights_f32);
            shared_outs.push(sh_out);
        }

        let in_refs: Vec<&MlxArray> = routed_ins
            .iter()
            .map(|a| a.as_ref().expect("routed_in"))
            .collect();
        let ind_refs: Vec<&MlxArray> = inds_list
            .iter()
            .map(|a| a.as_ref().expect("inds"))
            .collect();
        let w_refs: Vec<&MlxArray> = weights_list
            .iter()
            .map(|a| a.as_ref().expect("weights"))
            .collect();
        let cat_in = mlxcel_core::concatenate_many(&in_refs, 0);
        let cat_inds = mlxcel_core::concatenate_many(&ind_refs, 0);
        let cat_w = mlxcel_core::concatenate_many(&w_refs, 0);

        let y_cat = match &self.stream {
            Some(ls) => ls.forward(&self.projs, &cat_in, &cat_inds, &cat_w),
            None => self.projs.forward_resident(&cat_in, &cat_inds, &cat_w),
        };
        let y_dim = *mlxcel_core::array_shape(&y_cat).last().expect("y_cat dim");

        let mut outs = Vec::with_capacity(xs.len());
        let mut cursor = 0_i32;
        for i in 0..xs.len() {
            let rows = lengths[i];
            let mut y_i = mlxcel_core::slice(&y_cat, &[cursor, 0], &[cursor + rows, y_dim]);
            cursor += rows;
            if let Some(up) = &self.routed_up {
                y_i = up.forward(&y_i);
            }
            let combined = mlxcel_core::add(&y_i, &shared_outs[i]);
            let normed = self.combine_output_norm.forward(&combined);
            outs.push(mlxcel_core::reshape(&normed, &shapes[i]));
        }
        outs
    }
}

enum FlashMlp {
    Dense(FlashDenseMlp),
    MoE(Box<FlashMoE>),
}

// ==============================================================================
// Decoder Layer + Full White-Box Model
// ==============================================================================
struct FlashDecoderLayer {
    engram: Option<FlashEngram>,
    hc_attn: FlashHyperConnection,
    input_layernorm: RMSNorm,
    self_attn: FlashAttention,
    hc_mlp: FlashHyperConnection,
    post_attention_layernorm: RMSNorm,
    mlp: FlashMlp,
}

impl FlashDecoderLayer {
    fn from_weights(
        weights: &WeightMap,
        cfg: &HyV4FlashConfig,
        layer_idx: usize,
        offload_dir: Option<&Path>,
        expert_stream: Option<&Arc<Hy4ExpertStream>>,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let engram = if cfg.engram_layer_ids.contains(&(layer_idx + 1)) {
            Some(FlashEngram::from_weights(
                weights,
                cfg,
                layer_idx,
                offload_dir,
            )?)
        } else {
            None
        };
        let mlp = if cfg.mlp_is_moe[layer_idx] {
            FlashMlp::MoE(Box::new(FlashMoE::from_weights(
                weights,
                &format!("{prefix}.mlp"),
                cfg,
                layer_idx,
                expert_stream,
            )?))
        } else {
            FlashMlp::Dense(FlashDenseMlp::from_weights(
                weights,
                &format!("{prefix}.mlp"),
                cfg,
                true,
            )?)
        };
        Ok(Self {
            engram,
            hc_attn: FlashHyperConnection::from_weights(
                weights,
                &format!("{prefix}.hc_attn_layer.hc_pre"),
                cfg,
            )?,
            input_layernorm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.input_layernorm.weight"))?,
                cfg.rms_norm_eps,
            ),
            self_attn: FlashAttention::from_weights(
                weights,
                &format!("{prefix}.self_attn"),
                cfg,
                layer_idx,
            )?,
            hc_mlp: FlashHyperConnection::from_weights(
                weights,
                &format!("{prefix}.hc_mlp_layer.hc_pre"),
                cfg,
            )?,
            post_attention_layernorm: RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                )?,
                cfg.rms_norm_eps,
            ),
            mlp,
        })
    }

    fn forward(
        &self,
        streams: &MlxArray,
        cache: &mut Hy4FlashLayerCache,
        engram_ctx: Option<(&[i32], &MlxArray)>,
        mrope: Hy4MropeCtx<'_>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let s = match (&self.engram, engram_ctx) {
            (Some(eng), Some((ngrams, keep))) => eng.forward(streams, ngrams, keep)?,
            _ => mlxcel_core::copy(streams),
        };
        let (x, post_attn) = self.hc_attn.forward(&s);
        let x = self.input_layernorm.forward(&x);
        let x = self.self_attn.forward(&x, cache, mrope);
        let x = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Attn,
            x,
        );
        let s = hc_expand(&x, &s, &post_attn);

        let (x, post_mlp) = self.hc_mlp.forward(&s);
        let x = self.post_attention_layernorm.forward(&x);
        let x = match &self.mlp {
            FlashMlp::Dense(m) => m.forward(&x),
            FlashMlp::MoE(m) => m.forward(&x),
        };
        let x = crate::special::rank2_adapter::apply_active_rank2_current_layer(
            crate::special::rank2_adapter::BranchSite::Mlp,
            x,
        );
        Ok(hc_expand(&x, &s, &post_mlp))
    }
}

pub struct HyV4FlashModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<FlashDecoderLayer>,
    hc_head: FlashHyperHead,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    enable_lm_head_fp32: bool,
    hc_mult: i32,
    has_engram: bool,
    engram_max_order: usize,
    engram_pad_id: i32,
    image_token_id: i32,
    video_token_id: i32,
    eos_token_ids: Vec<i32>,
    vision: Option<vision::Hy4FlashVision>,
    mrope_state: crate::models::qwen_mrope_state::MRopeState,
    sequence_state: ModelOwnedSequenceState<Hy4FlashLayerCache>,
}

impl HyV4FlashModel {
    pub fn load(model_dir: &Path, cfg: &HyV4FlashConfig) -> Result<Self, String> {
        // Engram hash tables are ALWAYS disk-offloaded by default (0 GiB resident RAM).
        let offload_engram = !cfg.engram_layer_ids.is_empty()
            && std::env::var("MLXCEL_ENGRAM_OFFLOAD")
                .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
                .unwrap_or(true);
        let expert_stream = Hy4ExpertStream::resolve(
            model_dir,
            &cfg.mlp_is_moe,
            cfg.n_routed_experts,
            cfg.num_experts_per_tok,
        )?;
        let stream_experts = expert_stream.is_some();

        let weights = mlxcel_core::weights::load_weights_from_dir_index_filtered(model_dir, |key| {
            should_keep_checkpoint_key(key, offload_engram, stream_experts)
        })?;

        Self::build(
            &weights,
            cfg,
            Some(model_dir),
            offload_engram.then_some(model_dir),
            expert_stream.as_ref(),
        )
    }

    pub fn from_weights(weights: &WeightMap, cfg: &HyV4FlashConfig) -> Result<Self, String> {
        Self::build(weights, cfg, None, None, None)
    }

    fn build(
        weights: &WeightMap,
        cfg: &HyV4FlashConfig,
        model_dir: Option<&Path>,
        offload_dir: Option<&Path>,
        expert_stream: Option<&Arc<Hy4ExpertStream>>,
    ) -> Result<Self, String> {
        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            "model.embed_tokens",
            cfg.group_size,
            cfg.bits,
        )
        .or_else(|_| {
            UnifiedEmbedding::from_weights(
                weights,
                "language_model.model.embed_tokens",
                cfg.group_size,
                cfg.bits,
            )
        })?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(FlashDecoderLayer::from_weights(
                weights,
                cfg,
                i,
                offload_dir,
                expert_stream,
            )?);
        }
        let hc_head = FlashHyperHead::from_weights(weights, "model.hc_head", cfg)?;
        let norm = RMSNorm::new(
            get_weight_copy(weights, "model.norm.weight")?,
            cfg.rms_norm_eps,
        );
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(
                UnifiedLinear::from_weights(weights, "lm_head", cfg.group_size, cfg.bits).or_else(
                    |_| {
                        UnifiedLinear::from_weights(
                            weights,
                            "language_model.lm_head",
                            cfg.group_size,
                            cfg.bits,
                        )
                    },
                )?,
            )
        };
        let vision = vision::Hy4FlashVision::from_weights_if_present(
            weights,
            model_dir,
            cfg.raw_root_config.as_ref(),
            cfg.group_size,
            cfg.bits,
        )?;
        let n_layers = layers.len();
        let init_caches = (0..n_layers)
            .map(|_| Hy4FlashLayerCache::default())
            .collect();
        Ok(Self {
            embed_tokens,
            layers,
            hc_head,
            norm,
            lm_head,
            enable_lm_head_fp32: cfg.enable_lm_head_fp32,
            hc_mult: cfg.hc_mult as i32,
            has_engram: !cfg.engram_layer_ids.is_empty(),
            engram_max_order: cfg.engram_max_ngram_size,
            engram_pad_id: cfg.engram_pad_id,
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            eos_token_ids: cfg.eos_token_ids.clone(),
            vision,
            mrope_state: crate::models::qwen_mrope_state::MRopeState::new(),
            sequence_state: ModelOwnedSequenceState::new(init_caches),
        })
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn prepare_vlm_inputs(
        &self,
        prompt_tokens: &mut Vec<i32>,
        images: &[image::DynamicImage],
    ) -> Result<(crate::vision::merge::InputEmbeddings, usize, i32), String> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| "Hy4-flash checkpoint has no loaded vision tower".to_string())?;
        let embed_dtype = mlxcel_core::array_dtype(self.embed_tokens.weight());
        let (features, grids, counts) = vis.preprocess_and_encode(images, embed_dtype)?;
        let (blocks, total_img_toks) = vis.expand_prompt_tokens(prompt_tokens, &counts);
        let input_ids =
            mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
        let inputs_embeds = self.embed_tokens.forward(&input_ids);
        let merged = crate::vision::merge::merge_llava(
            self.image_token_id,
            &features,
            &inputs_embeds,
            &input_ids,
        );
        let (planes, delta) = vis.compute_mrope_planes(prompt_tokens, &grids)?;
        self.mrope_state.set_fallback(planes, delta);
        Ok((merged, blocks, total_img_toks))
    }

    pub(crate) fn bind_mrope_state_to_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.bind_fallback_to_sequence(seq_id);
    }

    pub(crate) fn take_mrope_entry(
        &self,
        seq_id: SequenceId,
    ) -> Option<crate::models::qwen_mrope_state::MRopeEntry> {
        self.mrope_state.take_for_sequence(seq_id)
    }

    pub(crate) fn install_mrope_entry(
        &self,
        seq_id: SequenceId,
        entry: crate::models::qwen_mrope_state::MRopeEntry,
    ) {
        self.mrope_state.bind_for_sequence(seq_id, entry);
    }

    pub(crate) fn clear_mrope_state(&self) {
        self.mrope_state.clear_fallback();
    }

    fn make_internal_caches(&self) -> Vec<Hy4FlashLayerCache> {
        let total = crate::special::active_layer_schedule(self.layers.len())
            .map_or(self.layers.len(), |s| s.len());
        (0..total).map(|_| Hy4FlashLayerCache::default()).collect()
    }

    fn prepare_engram_host(
        &self,
        input_ids: &MlxArray,
        first_cache: &mut Hy4FlashLayerCache,
    ) -> (Vec<i32>, UniquePtr<MlxArray>) {
        let ids_i32 = mlxcel_core::astype(input_ids, mlxcel_core::dtype::INT32);
        mlxcel_core::eval(&ids_i32);
        let shape = mlxcel_core::array_shape(&ids_i32);
        let (b, l) = (shape[0] as usize, shape[1] as usize);
        let raw = mlxcel_core::array_to_raw_bytes(&ids_i32);
        let flat: Vec<i32> = raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let width = self.engram_max_order - 1;
        if first_cache.engram_tail.len() != b {
            first_cache.engram_tail = vec![vec![self.engram_pad_id; width]; b];
        }

        let mut ngrams = Vec::with_capacity(b * l * self.engram_max_order);
        let mut keep_i32 = Vec::with_capacity(b * l);
        for bi in 0..b {
            let row_ids = &flat[bi * l..(bi + 1) * l];
            let mut window = Vec::with_capacity(width + l);
            let prev = &first_cache.engram_tail[bi];
            if prev.len() < width {
                window.resize(width - prev.len(), self.engram_pad_id);
                window.extend_from_slice(prev);
            } else {
                window.extend_from_slice(&prev[prev.len() - width..]);
            }
            window.extend_from_slice(row_ids);
            for ti in 0..l {
                for j in 0..=width {
                    ngrams.push(window[width + ti - j]);
                }
                let tok = row_ids[ti];
                let keep = tok != self.image_token_id
                    && tok != self.video_token_id
                    && tok != self.engram_pad_id;
                keep_i32.push(i32::from(keep));
            }
            first_cache.engram_tail[bi] = window[window.len() - width..].to_vec();
        }
        let keep_mask = mlxcel_core::greater(
            &mlxcel_core::from_slice_i32(&keep_i32, &[b as i32, l as i32, 1, 1]),
            &mlxcel_core::zeros(&[1], mlxcel_core::dtype::INT32),
        );
        (ngrams, keep_mask)
    }

    fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [Hy4FlashLayerCache],
        row: Option<usize>,
        mrope: Hy4MropeCtx<'_>,
    ) -> UniquePtr<MlxArray> {
        let h0 = match input_embeddings {
            Some(emb) => mlxcel_core::copy(emb),
            None => self.embed_tokens.forward(input_ids),
        };
        crate::special::layer_embed::record_embed_input(&h0);
        let shape = mlxcel_core::array_shape(&h0);
        let (b, l, d) = (shape[0], shape[1], shape[2]);
        let mut streams = mlxcel_core::contiguous(
            &mlxcel_core::broadcast_to(
                &mlxcel_core::expand_dims(&h0, 2),
                &[b, l, self.hc_mult, d],
            ),
            false,
        );

        let engram_data = if self.has_engram && !caches.is_empty() {
            Some(self.prepare_engram_host(input_ids, &mut caches[0]))
        } else {
            None
        };
        let engram_ctx = engram_data.as_ref().map(|(ng, km)| (ng.as_slice(), &**km));

        let n_layers = self.layers.len();
        let active_schedule =
            crate::special::active_layer_schedule(n_layers).filter(|s| caches.len() == s.len());
        let visits: Vec<usize> = match active_schedule {
            Some(s) => s,
            None => (0..n_layers).collect(),
        };

        for (visit_idx, (&phys_idx, cache)) in visits.iter().zip(caches.iter_mut()).enumerate() {
            let _guard =
                crate::special::rank2_adapter::enter_layer_visit(visit_idx, phys_idx, n_layers);
            streams = self.layers[phys_idx]
                .forward(&streams, cache, engram_ctx, mrope)
                .unwrap_or_else(|e| panic!("Hy4-flash layer {phys_idx} forward failed: {e}"));
            if crate::special::layer_embed::is_active() {
                let collapsed_tap = self.hc_head.forward(&streams);
                if crate::special::layer_embed::after_layer_visit(visit_idx, &collapsed_tap) {
                    break;
                }
            }
        }
        for c in caches.iter() {
            c.eval_state();
        }

        let streams = match row {
            Some(r) => slice_axis(&streams, 1, r as i32, (r + 1) as i32),
            None => streams,
        };
        let collapsed = self.hc_head.forward(&streams);
        let normed = self.norm.forward(&collapsed);
        crate::special::layer_embed::record_final_norm(&normed);
        crate::special::persona_cartridge::evaluate_active_persona_gate(&normed);
        if crate::special::layer_embed::should_skip_lm_head() {
            return mlxcel_core::zeros(&[1, 1, 1], mlxcel_core::dtype::FLOAT32);
        }
        match &self.lm_head {
            Some(head) if self.enable_lm_head_fp32 => {
                head.forward(&mlxcel_core::astype(&normed, mlxcel_core::dtype::FLOAT32))
            }
            Some(head) => head.forward(&normed),
            None => self.embed_tokens.as_linear(&normed),
        }
    }

    pub fn forward_for_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let expected = crate::special::active_layer_schedule(self.layers.len())
            .map_or(self.layers.len(), |s| s.len());
        let section = self
            .vision
            .as_ref()
            .map_or([12, 10, 10], |v| v.mrope_section);
        self.mrope_state.with_entry(seq_id, |entry| {
            let mrope = if self.vision.is_some() {
                Hy4MropeCtx {
                    planes: entry.position_ids.as_deref(),
                    delta: entry.rope_deltas.unwrap_or(0),
                    section,
                }
            } else {
                Hy4MropeCtx::text_only()
            };
            self.sequence_state.with_or_create_sequence_state(
                seq_id,
                || self.make_internal_caches(),
                |caches| {
                    if caches.len() != expected {
                        let mut tmp = self.make_internal_caches();
                        return self.forward_with_caches(
                            input_ids,
                            input_embeddings,
                            &mut tmp,
                            row,
                            mrope,
                        );
                    }
                    self.forward_with_caches(input_ids, input_embeddings, caches, row, mrope)
                },
            )
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    /// Zero-padding, bit-exact layerwise multi-prompt prefill accelerator for `Hy4-flash`:
    /// runs `SelfAttn` & `Engram` per-sequence (`B = 1`, zero padding mask drift) while sharing
    /// each layer's SSD-streamed `512`-expert `FlashMoE` across up to `48` prompts (`<= 2560` tokens)
    /// per outer layer sweep (`~25x` reduction in SSD expert reads and `0` Metal cache growth).
    pub fn collect_multi_prompt_scan_and_nll(
        &self,
        seqs: &[Vec<i32>],
        want_nll: bool,
    ) -> Vec<(
        std::collections::HashMap<(usize, crate::special::rank2_adapter::BranchSite), Vec<f32>>,
        Option<(f32, f32)>,
    )> {
        use crate::special::rank2_adapter::BranchSite;
        if seqs.is_empty() {
            return Vec::new();
        }
        let n_layers = self.layers.len();
        let visits: Vec<usize> = crate::special::active_layer_schedule(n_layers)
            .unwrap_or_else(|| (0..n_layers).collect());

        let mut all_out = Vec::with_capacity(seqs.len());
        let mut start_idx = 0usize;
        while start_idx < seqs.len() {
            let mut end_idx = start_idx;
            let mut tok_sum = 0usize;
            while end_idx < seqs.len() && (end_idx - start_idx) < 48 {
                let slen = seqs[end_idx].len().max(1);
                if end_idx > start_idx && tok_sum + slen > 2560 {
                    break;
                }
                tok_sum += slen;
                end_idx += 1;
            }
            let chunk = &seqs[start_idx..end_idx];
            let c_len = chunk.len();

            let mut streams_vec = Vec::with_capacity(c_len);
            let mut engrams_vec = Vec::with_capacity(c_len);
            let mut acts_vec: Vec<
                std::collections::HashMap<(usize, BranchSite), Vec<f32>>,
            > = (0..c_len)
                .map(|_| std::collections::HashMap::with_capacity(visits.len() * 2))
                .collect();

            for toks in chunk {
                let l = toks.len() as i32;
                let input_ids = mlxcel_core::from_slice_i32(toks, &[1, l]);
                let h0 = self.embed_tokens.forward(&input_ids);
                let sh = mlxcel_core::array_shape(&h0);
                let d = sh[2];
                let st = mlxcel_core::contiguous(
                    &mlxcel_core::broadcast_to(
                        &mlxcel_core::expand_dims(&h0, 2),
                        &[1, l, self.hc_mult, d],
                    ),
                    false,
                );
                mlxcel_core::eval(&st);
                let eng = if self.has_engram {
                    let mut c0 = Hy4FlashLayerCache::default();
                    Some(self.prepare_engram_host(&input_ids, &mut c0))
                } else {
                    None
                };
                streams_vec.push(st);
                engrams_vec.push(eng);
            }

            let extract_last_f32 = |arr: &MlxArray| -> Vec<f32> {
                let sh = mlxcel_core::array_shape(arr);
                let t = sh[1];
                let h = sh[2];
                let last = mlxcel_core::slice(arr, &[0, t - 1, 0], &[1, t, h]);
                let flat = mlxcel_core::contiguous(
                    &mlxcel_core::astype(&mlxcel_core::reshape(&last, &[h]), mlxcel_core::dtype::FLOAT32),
                    false,
                );
                mlxcel_core::eval(&flat);
                mlxcel_core::array_to_raw_bytes(&flat)
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };

            for (visit_idx, &phys_idx) in visits.iter().enumerate() {
                let _guard =
                    crate::special::rank2_adapter::enter_layer_visit(visit_idx, phys_idx, n_layers);
                let layer = &self.layers[phys_idx];
                let mut post_mlps = Vec::with_capacity(c_len);
                let mut mlp_ins = Vec::with_capacity(c_len);

                for i in 0..c_len {
                    let eng_ctx = engrams_vec[i]
                        .as_ref()
                        .map(|(ng, km)| (ng.as_slice(), &**km));
                    let s = match (&layer.engram, eng_ctx) {
                        (Some(eng), Some((ng, km))) => eng
                            .forward(&streams_vec[i], ng, km)
                            .unwrap_or_else(|e| panic!("Hy4 engram failed: {e}")),
                        _ => mlxcel_core::copy(&streams_vec[i]),
                    };
                    let (x, post_attn) = layer.hc_attn.forward(&s);
                    let x = layer.input_layernorm.forward(&x);
                    let mut tmp_cache = Hy4FlashLayerCache::default();
                    let x = layer
                        .self_attn
                        .forward(&x, &mut tmp_cache, Hy4MropeCtx::text_only());
                    let x = crate::special::rank2_adapter::apply_active_rank2_current_layer(
                        BranchSite::Attn,
                        x,
                    );
                    acts_vec[i].insert((visit_idx, BranchSite::Attn), extract_last_f32(&x));
                    let s_mid = hc_expand(&x, &s, &post_attn);
                    let (xm, post_mlp) = layer.hc_mlp.forward(&s_mid);
                    let xm = layer.post_attention_layernorm.forward(&xm);
                    streams_vec[i] = s_mid;
                    post_mlps.push(post_mlp);
                    mlp_ins.push(xm);
                }

                let mlp_outs: Vec<UniquePtr<MlxArray>> = match &layer.mlp {
                    FlashMlp::Dense(m) => mlp_ins.iter().map(|xm| m.forward(xm)).collect(),
                    FlashMlp::MoE(m) => m.forward_multi_sequences(&mlp_ins, None),
                };

                for (i, y) in mlp_outs.into_iter().enumerate() {
                    let y = crate::special::rank2_adapter::apply_active_rank2_current_layer(
                        BranchSite::Mlp,
                        y,
                    );
                    acts_vec[i].insert((visit_idx, BranchSite::Mlp), extract_last_f32(&y));
                    let next_s = hc_expand(&y, &streams_vec[i], &post_mlps[i]);
                    mlxcel_core::eval(&next_s);
                    streams_vec[i] = next_s;
                }
            }

            for i in 0..c_len {
                let nll_opt = if want_nll && chunk[i].len() >= 2 {
                    let toks = &chunk[i];
                    let l = toks.len();
                    let collapsed = self.hc_head.forward(&streams_vec[i]);
                    let normed = self.norm.forward(&collapsed);
                    let logits = match &self.lm_head {
                        Some(head) if self.enable_lm_head_fp32 => head.forward(
                            &mlxcel_core::astype(&normed, mlxcel_core::dtype::FLOAT32),
                        ),
                        Some(head) => head.forward(&normed),
                        None => self.embed_tokens.as_linear(&normed),
                    };
                    let sh = mlxcel_core::array_shape(&logits);
                    let vocab = sh[2];
                    let slice_l = mlxcel_core::slice(&logits, &[0, 0, 0], &[1, (l - 1) as i32, vocab]);
                    let logp = mlxcel_core::log_softmax(
                        &mlxcel_core::astype(&slice_l, mlxcel_core::dtype::FLOAT32),
                        -1,
                    );
                    let targets =
                        mlxcel_core::from_slice_i32(&toks[1..l], &[1, (l - 1) as i32, 1]);
                    let picked = mlxcel_core::take_along_axis(&logp, &targets, 2);
                    let mean_lp = mlxcel_core::contiguous(
                        &mlxcel_core::mean_axis(&picked, 1, false),
                        false,
                    );
                    mlxcel_core::eval(&mean_lp);
                    let raw = mlxcel_core::array_to_raw_bytes(&mean_lp);
                    let nll = if raw.len() >= 4 {
                        let v = -f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                        if v.is_finite() { v } else { 0.0 }
                    } else {
                        0.0
                    };
                    Some((nll, nll.min(20.0).exp()))
                } else if want_nll {
                    Some((0.0, 1.0))
                } else {
                    None
                };
                all_out.push((std::mem::take(&mut acts_vec[i]), nll_opt));
            }
            drop(streams_vec);
            drop(engrams_vec);
            mlxcel_core::clear_memory_cache();
            start_idx = end_idx;
        }
        all_out
    }

    /// Layerwise multi-prompt MoE router capture (`POST /v1/special/moe/probe`).
    pub fn collect_multi_prompt_moe_router(
        &self,
        seqs: &[Vec<i32>],
    ) -> Vec<Vec<crate::special::moe_router::LayerRouterObservation>> {
        if seqs.is_empty() {
            return Vec::new();
        }
        let n_layers = self.layers.len();
        let visits: Vec<usize> = crate::special::active_layer_schedule(n_layers)
            .unwrap_or_else(|| (0..n_layers).collect());

        let _moe_guard = crate::special::moe_router::enter_moe_capture();
        let _ = crate::special::moe_router::take_captured_moe_visits();

        let mut all_out = Vec::with_capacity(seqs.len());
        let mut start_idx = 0usize;
        while start_idx < seqs.len() {
            let mut end_idx = start_idx;
            let mut tok_sum = 0usize;
            while end_idx < seqs.len() && (end_idx - start_idx) < 48 {
                let slen = seqs[end_idx].len().max(1);
                if end_idx > start_idx && tok_sum + slen > 2560 {
                    break;
                }
                tok_sum += slen;
                end_idx += 1;
            }
            let chunk = &seqs[start_idx..end_idx];
            let c_len = chunk.len();

            let mut streams_vec = Vec::with_capacity(c_len);
            let mut engrams_vec = Vec::with_capacity(c_len);
            let mut obs_vec: Vec<Vec<crate::special::moe_router::LayerRouterObservation>> =
                (0..c_len).map(|_| Vec::with_capacity(visits.len())).collect();

            for toks in chunk {
                let l = toks.len() as i32;
                let input_ids = mlxcel_core::from_slice_i32(toks, &[1, l]);
                let h0 = self.embed_tokens.forward(&input_ids);
                let sh = mlxcel_core::array_shape(&h0);
                let st = mlxcel_core::contiguous(
                    &mlxcel_core::broadcast_to(
                        &mlxcel_core::expand_dims(&h0, 2),
                        &[1, l, self.hc_mult, sh[2]],
                    ),
                    false,
                );
                mlxcel_core::eval(&st);
                let eng = if self.has_engram {
                    let mut c0 = Hy4FlashLayerCache::default();
                    Some(self.prepare_engram_host(&input_ids, &mut c0))
                } else {
                    None
                };
                streams_vec.push(st);
                engrams_vec.push(eng);
            }

            for (visit_idx, &phys_idx) in visits.iter().enumerate() {
                let _guard =
                    crate::special::rank2_adapter::enter_layer_visit(visit_idx, phys_idx, n_layers);
                let layer = &self.layers[phys_idx];
                let mut post_mlps = Vec::with_capacity(c_len);
                let mut mlp_ins = Vec::with_capacity(c_len);

                for i in 0..c_len {
                    let eng_ctx = engrams_vec[i]
                        .as_ref()
                        .map(|(ng, km)| (ng.as_slice(), &**km));
                    let s = match (&layer.engram, eng_ctx) {
                        (Some(eng), Some((ng, km))) => eng
                            .forward(&streams_vec[i], ng, km)
                            .unwrap_or_else(|e| panic!("Hy4 engram failed: {e}")),
                        _ => mlxcel_core::copy(&streams_vec[i]),
                    };
                    let (x, post_attn) = layer.hc_attn.forward(&s);
                    let x = layer.input_layernorm.forward(&x);
                    let mut tmp_cache = Hy4FlashLayerCache::default();
                    let x = layer
                        .self_attn
                        .forward(&x, &mut tmp_cache, Hy4MropeCtx::text_only());
                    let s_mid = hc_expand(&x, &s, &post_attn);
                    let (xm, post_mlp) = layer.hc_mlp.forward(&s_mid);
                    let xm = layer.post_attention_layernorm.forward(&xm);
                    streams_vec[i] = s_mid;
                    post_mlps.push(post_mlp);
                    mlp_ins.push(xm);
                }

                let mlp_outs: Vec<UniquePtr<MlxArray>> = match &layer.mlp {
                    FlashMlp::Dense(m) => mlp_ins.iter().map(|xm| m.forward(xm)).collect(),
                    FlashMlp::MoE(m) => m.forward_multi_sequences(&mlp_ins, Some(&mut obs_vec)),
                };

                for (i, y) in mlp_outs.into_iter().enumerate() {
                    let next_s = hc_expand(&y, &streams_vec[i], &post_mlps[i]);
                    mlxcel_core::eval(&next_s);
                    streams_vec[i] = next_s;
                }
            }

            all_out.extend(obs_vec);
            drop(streams_vec);
            drop(engrams_vec);
            mlxcel_core::clear_memory_cache();
            start_idx = end_idx;
        }
        all_out
    }

    /// Layerwise multi-prompt All-Layer Embedding & Cross-Encoder Reranker Sweep (`POST /v1/special/embed`).
    #[allow(clippy::too_many_arguments)]
    pub fn collect_multi_prompt_layer_embed<InitFn, FinishFn, LogitFn>(
        &self,
        encoded: &[(Vec<i32>, usize, Option<usize>)],
        stop_after_visit: Option<usize>,
        skip_lm_head: bool,
        compute_rerank_logits: bool,
        mut init_state: InitFn,
        mut finish_state: FinishFn,
        mut eval_rerank_logits: LogitFn,
    ) -> Result<(), String>
    where
        InitFn: FnMut(usize, usize, Option<usize>, &MlxArray),
        FinishFn: FnMut(usize) -> Result<(), String>,
        LogitFn: FnMut(usize, &[i32], usize, Option<usize>, &MlxArray) -> Result<(), String>,
    {
        if encoded.is_empty() {
            return Ok(());
        }
        let n_layers = self.layers.len();
        let visits: Vec<usize> = crate::special::active_layer_schedule(n_layers)
            .unwrap_or_else(|| (0..n_layers).collect());

        let mut start_idx = 0usize;
        while start_idx < encoded.len() {
            let mut end_idx = start_idx;
            let mut tok_sum = 0usize;
            while end_idx < encoded.len() && (end_idx - start_idx) < 48 {
                let slen = encoded[end_idx].0.len().max(1);
                if end_idx > start_idx && tok_sum + slen > 2560 {
                    break;
                }
                tok_sum += slen;
                end_idx += 1;
            }
            let chunk = &encoded[start_idx..end_idx];
            let c_len = chunk.len();

            let mut streams_vec = Vec::with_capacity(c_len);
            let mut engrams_vec = Vec::with_capacity(c_len);
            let mut saved_states = Vec::with_capacity(c_len);

            for (local_i, (toks, non_bos, span_st)) in chunk.iter().enumerate() {
                let l = toks.len() as i32;
                let input_ids = mlxcel_core::from_slice_i32(toks, &[1, l]);
                let h0 = self.embed_tokens.forward(&input_ids);
                init_state(start_idx + local_i, *non_bos, *span_st, &h0);
                saved_states.push(crate::special::layer_embed::take_saved_capture_state());

                let sh = mlxcel_core::array_shape(&h0);
                let st = mlxcel_core::contiguous(
                    &mlxcel_core::broadcast_to(
                        &mlxcel_core::expand_dims(&h0, 2),
                        &[1, l, self.hc_mult, sh[2]],
                    ),
                    false,
                );
                mlxcel_core::eval(&st);
                let eng = if self.has_engram {
                    let mut c0 = Hy4FlashLayerCache::default();
                    Some(self.prepare_engram_host(&input_ids, &mut c0))
                } else {
                    None
                };
                streams_vec.push(st);
                engrams_vec.push(eng);
            }

            for (visit_idx, &phys_idx) in visits.iter().enumerate() {
                let _guard =
                    crate::special::rank2_adapter::enter_layer_visit(visit_idx, phys_idx, n_layers);
                let layer = &self.layers[phys_idx];
                let mut post_mlps = Vec::with_capacity(c_len);
                let mut mlp_ins = Vec::with_capacity(c_len);

                for i in 0..c_len {
                    let eng_ctx = engrams_vec[i]
                        .as_ref()
                        .map(|(ng, km)| (ng.as_slice(), &**km));
                    let s = match (&layer.engram, eng_ctx) {
                        (Some(eng), Some((ng, km))) => eng
                            .forward(&streams_vec[i], ng, km)
                            .unwrap_or_else(|e| panic!("Hy4 engram failed: {e}")),
                        _ => mlxcel_core::copy(&streams_vec[i]),
                    };
                    let (x, post_attn) = layer.hc_attn.forward(&s);
                    let x = layer.input_layernorm.forward(&x);
                    let mut tmp_cache = Hy4FlashLayerCache::default();
                    let x = layer
                        .self_attn
                        .forward(&x, &mut tmp_cache, Hy4MropeCtx::text_only());
                    let s_mid = hc_expand(&x, &s, &post_attn);
                    let (xm, post_mlp) = layer.hc_mlp.forward(&s_mid);
                    let xm = layer.post_attention_layernorm.forward(&xm);
                    streams_vec[i] = s_mid;
                    post_mlps.push(post_mlp);
                    mlp_ins.push(xm);
                }

                let mlp_outs: Vec<UniquePtr<MlxArray>> = match &layer.mlp {
                    FlashMlp::Dense(m) => mlp_ins.iter().map(|xm| m.forward(xm)).collect(),
                    FlashMlp::MoE(m) => m.forward_multi_sequences(&mlp_ins, None),
                };

                let mut should_stop = false;
                for (i, y) in mlp_outs.into_iter().enumerate() {
                    let next_s = hc_expand(&y, &streams_vec[i], &post_mlps[i]);
                    mlxcel_core::eval(&next_s);
                    streams_vec[i] = next_s;
                    let collapsed_tap = self.hc_head.forward(&streams_vec[i]);
                    crate::special::layer_embed::put_saved_capture_state(
                        saved_states[i].take(),
                    );
                    if crate::special::layer_embed::after_layer_visit(visit_idx, &collapsed_tap) {
                        should_stop = true;
                    }
                    saved_states[i] = crate::special::layer_embed::take_saved_capture_state();
                }
                if should_stop || stop_after_visit.is_some_and(|stop| visit_idx >= stop) {
                    break;
                }
            }

            for (local_i, (toks, non_bos, span_st)) in chunk.iter().enumerate() {
                let collapsed = self.hc_head.forward(&streams_vec[local_i]);
                let normed = self.norm.forward(&collapsed);
                crate::special::layer_embed::put_saved_capture_state(
                    saved_states[local_i].take(),
                );
                crate::special::layer_embed::record_final_norm(&normed);
                if !skip_lm_head && compute_rerank_logits {
                    let logits = match &self.lm_head {
                        Some(head) if self.enable_lm_head_fp32 => head.forward(
                            &mlxcel_core::astype(&normed, mlxcel_core::dtype::FLOAT32),
                        ),
                        Some(head) => head.forward(&normed),
                        None => self.embed_tokens.as_linear(&normed),
                    };
                    eval_rerank_logits(start_idx + local_i, toks, *non_bos, *span_st, &logits)?;
                }
                finish_state(start_idx + local_i)?;
            }

            drop(streams_vec);
            drop(engrams_vec);
            mlxcel_core::clear_memory_cache();
            start_idx = end_idx;
        }
        Ok(())
    }
}

impl LanguageModel for HyV4FlashModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, None, None, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, None, seq_id, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, input_embeddings, None, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, input_embeddings, seq_id, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(self.forward_for_sequence(input_ids, input_embeddings, seq_id, Some(last_pos)))
    }

    fn reset_runtime_state(&self) {
        self.mrope_state.clear_fallback();
        self.sequence_state
            .replace_internal(self.make_internal_caches());
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        let n = self.layers.len();
        let total = crate::special::active_layer_schedule(n).map_or(n, |s| s.len());
        SequenceStateLayout::model_owned(total)
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.sequence_state
            .prepare_sequence_state(seq_id, self.make_internal_caches());
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        self.sequence_state
            .with_sequence_state_ref(seq_id, |caches| {
                let accounted: Vec<usize> =
                    caches.iter().map(|c| c.offset.max(0) as usize).collect();
                cache_pool.sync_paged_state_with_lengths(seq_id, &accounted)
            })
            .unwrap_or_else(|| {
                Err(format!(
                    "missing Hy4-flash sequence state while synchronizing sequence {seq_id}"
                ))
            })
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.mrope_state.release_sequence(seq_id);
        self.sequence_state.release_sequence_state(seq_id);
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.layers.len(), |_| {
            mlxcel_core::cache::LayerStateKind::Full
        })
    }

    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}
