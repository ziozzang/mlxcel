// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! White-Box Bidirectional Encoder & Cross-Encoder All-Layer Probe
//! (`POST /v1/special/encoder_layers`).
//!
//! Exposes layer-by-layer hidden representations (`embed`, `layer_0..layer_{N-1}`,
//! plus optional `norm_projected` or `ClassifierHead` early-exit scores) and
//! `BAAI/bge-m3` multi-head outputs (`Dense [CLS]`, `Learned Sparse Lexical`,
//! and `ColBERT Multi-Vector`) across:
//!   1. `BertEmbeddingModel` (`ModelType::Bert` / `ModelType::XlmRoberta`, e.g. `BAAI/bge-m3`),
//!   2. `BertSequenceClassifier` (`ModelType::SequenceClassifier`, e.g. `BAAI/bge-reranker-v2-m3`),
//!   3. `EmbeddingGemma2Model` (`ModelType::EmbeddingGemma2`, e.g. `google/embeddinggemma-2`).
//!
//! All MLX handles (`UniquePtr<MlxArray>`) live on a single dedicated OS worker
//! thread and serialize GPU execution via `mlxcel_core::streams::lock_default_device()`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};
use tokenizers::{TruncationParams, TruncationStrategy};

use crate::embeddings::limits::{derive_max_length, resolve_pad_token_id};
use crate::embeddings::loader::read_embedding_config;
use crate::embeddings::pooling::{PoolingMode, normalize_l2, pool};
use crate::embeddings::tokenize::{
    EncodeOptions, EncodedBatch, encode_batch, encode_pairs, strip_padding_and_truncation,
};
use crate::models::bert::BertVariant;
use crate::models::bert_heads::{BertEmbeddingModel, BertSequenceClassifier};
use crate::models::embedding_gemma2::EmbeddingGemma2Model;
use crate::models::{ModelType, get_model_type};
use crate::tokenizer::{MlxcelTokenizer, load_tokenizer};

fn default_batch_size() -> usize {
    32
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderLayerProbeRequest {
    /// Directory of the encoder or cross-encoder checkpoint to inspect.
    #[serde(default)]
    pub model_path: String,
    /// When `true`, drops any cached encoder probe model from GPU memory and returns immediately.
    #[serde(default)]
    pub unload: bool,
    /// Single-text inputs for all-layer pooled embedding extraction (`[num_inputs, 2, num_stages, max_hidden_size]`).
    #[serde(default)]
    pub inputs: Option<Vec<String>>,
    /// `(query, document)` pairs for cross-encoder all-layer probing (`BertSequenceClassifier`).
    #[serde(default)]
    pub pair_inputs: Option<Vec<[String; 2]>>,
    /// Micro-batch size for forward passes (default `32`).
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Optional binary output path writing `[num_inputs, 2, num_stages, max_hidden_size]` little-endian `f32`
    /// (`pool 0 = cls_or_last_token`, `pool 1 = mean_pool`).
    #[serde(default)]
    pub output_bin_path: Option<String>,
    /// When `true` and `<model_dir>/m3_extra_heads.f32bin` is present (`BAAI/bge-m3`),
    /// computes `L23` learned sparse lexical weights and optional multi-vector ColBERT representations.
    #[serde(default)]
    pub return_m3_heads: bool,
    /// Optional binary output path writing `BGE-M3` multi-vector ColBERT token embeddings:
    /// repeated `[u32 n_tok, f32[n_tok * hidden_size]]` for each input.
    #[serde(default)]
    pub output_colbert_bin_path: Option<String>,
    /// Optional binary output path writing `[num_pairs, num_stages, hidden_size]` `f32` `[CLS]`
    /// pair hidden states from `pair_inputs` before `ClassifierHead`.
    #[serde(default)]
    pub output_pair_cls_bin_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EncoderLayerProbeResponse {
    pub status: String,
    pub model_path: String,
    pub family: String,
    pub num_stages: usize,
    pub stage_names: Vec<String>,
    pub max_hidden_size: usize,
    pub per_stage_dims: Vec<usize>,
    pub pool_names: [String; 2],
    pub num_inputs: usize,
    pub num_pairs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape: Option<[usize; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_counts: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair_token_counts: Option<Vec<usize>>,
    /// `[num_stages][num_pairs]` sigmoid probabilities when `ClassifierHead` is applied at stage `s`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_pair_scores: Option<Vec<Vec<f32>>>,
    /// `[num_inputs]` sparse lexical token weights `[(token_id, weight)]` from `BGE-M3` `sparse_linear`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub m3_sparse_weights: Option<Vec<Vec<(u32, f32)>>>,
    pub has_m3_extra_heads: bool,
    pub elapsed_ms: f64,
    pub items_per_sec: f64,
}

struct M3ExtraHeads {
    /// Transposed `[H, H]` (`in_features, out_features`) weight for `x @ W^T + b`.
    colbert_w_t: UniquePtr<MlxArray>,
    /// `[H]` bias for `colbert_linear`.
    colbert_b: UniquePtr<MlxArray>,
    /// `[H, 1]` weight for `sparse_linear`.
    sparse_w: UniquePtr<MlxArray>,
    /// `[1]` bias for `sparse_linear`.
    sparse_b: UniquePtr<MlxArray>,
    hidden_size: usize,
}

impl M3ExtraHeads {
    fn try_load(model_dir: &Path, hidden_size: usize) -> Result<Option<Self>> {
        let path = model_dir.join("m3_extra_heads.f32bin");
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let expected_f32 = hidden_size * hidden_size + hidden_size + hidden_size + 1;
        let expected_bytes = expected_f32 * 4;
        if raw.len() != expected_bytes {
            bail!(
                "{} has {} bytes, expected {} bytes for hidden_size={}",
                path.display(),
                raw.len(),
                expected_bytes,
                hidden_size
            );
        }
        let mut vals = Vec::with_capacity(expected_f32);
        for chunk in raw.chunks_exact(4) {
            vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let h_i32 = hidden_size as i32;
        let mut cur = 0usize;
        let cw_slice = &vals[cur..cur + hidden_size * hidden_size];
        cur += hidden_size * hidden_size;
        let cb_slice = &vals[cur..cur + hidden_size];
        cur += hidden_size;
        let sw_slice = &vals[cur..cur + hidden_size];
        cur += hidden_size;
        let sb_val = vals[cur];

        let cw_orig = mlxcel_core::from_slice_f32(cw_slice, &[h_i32, h_i32]);
        let colbert_w_t = mlxcel_core::transpose(&cw_orig);
        let colbert_b = mlxcel_core::from_slice_f32(cb_slice, &[h_i32]);
        let sparse_w = mlxcel_core::from_slice_f32(sw_slice, &[h_i32, 1]);
        let sparse_b = mlxcel_core::from_slice_f32(&[sb_val], &[1]);
        mlxcel_core::try_eval(&colbert_w_t)
            .map_err(|e| anyhow!("failed to eval M3 colbert_w_t: {e}"))?;
        mlxcel_core::try_eval(&colbert_b)
            .map_err(|e| anyhow!("failed to eval M3 colbert_b: {e}"))?;
        mlxcel_core::try_eval(&sparse_w)
            .map_err(|e| anyhow!("failed to eval M3 sparse_w: {e}"))?;
        mlxcel_core::try_eval(&sparse_b)
            .map_err(|e| anyhow!("failed to eval M3 sparse_b: {e}"))?;

        Ok(Some(Self {
            colbert_w_t,
            colbert_b,
            sparse_w,
            sparse_b,
            hidden_size,
        }))
    }

    /// Compute `BGE-M3` sparse lexical weights and L2-normalized ColBERT non-CLS token matrices
    /// from the final `L23` hidden state `[B, L, H]` (`batch`).
    fn forward_batch(
        &self,
        last_hidden: &MlxArray,
        batch: &EncodedBatch,
        want_colbert: bool,
    ) -> Result<(Vec<Vec<(u32, f32)>>, Option<Vec<(u32, Vec<u8>)>>)> {
        let h_f32 = mlxcel_core::astype(last_hidden, dtype::FLOAT32);
        // 1. Sparse lexical weights: ReLU(h @ sparse_w + sparse_b) -> [B, L, 1]
        let sp_lin = mlxcel_core::add(
            &mlxcel_core::matmul(&h_f32, &self.sparse_w),
            &self.sparse_b,
        );
        let zero = mlxcel_core::zeros(&[1], dtype::FLOAT32);
        let sp_relu = mlxcel_core::maximum(&sp_lin, &zero);
        mlxcel_core::try_eval(&sp_relu)
            .map_err(|e| anyhow!("failed to eval M3 sparse weights: {e}"))?;
        let sp_flat = array_to_vec_f32(&sp_relu);

        // XLM-RoBERTa unused special token IDs in FlagEmbedding BGEM3FlagModel:
        // 0 = <s> (cls/bos), 1 = <pad>, 2 = </s> (eos/sep), 3 = <unk>
        let mut batch_sparse = Vec::with_capacity(batch.batch);
        for b_idx in 0..batch.batch {
            let n_tok = batch.token_counts[b_idx];
            let row_off = b_idx * batch.width;
            let mut lex_map: BTreeMap<u32, f32> = BTreeMap::new();
            for pos in 0..n_tok {
                let tid = batch.input_ids[row_off + pos] as u32;
                if tid <= 3 {
                    continue;
                }
                let w = sp_flat[row_off + pos];
                if w > 0.0 {
                    let entry = lex_map.entry(tid).or_insert(0.0);
                    if w > *entry {
                        *entry = w;
                    }
                }
            }
            batch_sparse.push(lex_map.into_iter().collect());
        }

        // 2. Optional ColBERT token vectors: L2_normalize(h[:, 1:token_count, :] @ colbert_w_t + colbert_b)
        let colbert_out = if want_colbert {
            let cb_proj = mlxcel_core::add(
                &mlxcel_core::matmul(&h_f32, &self.colbert_w_t),
                &self.colbert_b,
            );
            let cb_norm = normalize_l2(&cb_proj);
            mlxcel_core::try_eval(&cb_norm)
                .map_err(|e| anyhow!("failed to eval M3 colbert vectors: {e}"))?;
            let cb_flat = array_to_vec_f32(&cb_norm);
            let h = self.hidden_size;
            let mut rows_bytes = Vec::with_capacity(batch.batch);
            for b_idx in 0..batch.batch {
                let n_tok = batch.token_counts[b_idx];
                // BGEM3FlagModel slices `last_hidden_state[:, 1:]` up to `token_num - 1` real non-CLS tokens.
                let start_pos = usize::from(n_tok > 1);
                let count = (n_tok - start_pos).max(1);
                let mut raw_bytes = Vec::with_capacity(count * h * 4);
                for pos in start_pos..(start_pos + count) {
                    let base = (b_idx * batch.width + pos) * h;
                    for &v in &cb_flat[base..base + h] {
                        raw_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                rows_bytes.push((count as u32, raw_bytes));
            }
            Some(rows_bytes)
        } else {
            None
        };

        Ok((batch_sparse, colbert_out))
    }
}

enum LoadedProbeModel {
    BertEmbed {
        model: BertEmbeddingModel,
        tokenizer: MlxcelTokenizer,
        pad_token_id: u32,
        max_length: usize,
        needs_token_type_ids: bool,
        m3_heads: Option<M3ExtraHeads>,
    },
    BertReranker {
        model: BertSequenceClassifier,
        single_tokenizer: MlxcelTokenizer,
        pair_tokenizer: MlxcelTokenizer,
        pad_token_id: u32,
        max_length: usize,
        needs_token_type_ids: bool,
    },
    EmbeddingGemma2 {
        model: EmbeddingGemma2Model,
        tokenizer: MlxcelTokenizer,
        pad_token_id: u32,
        max_length: usize,
    },
}

fn with_longest_first_truncation(
    tokenizer: MlxcelTokenizer,
    max_length: usize,
) -> Result<MlxcelTokenizer> {
    let MlxcelTokenizer::HuggingFace(mut hf) = tokenizer else {
        bail!("pair encoding requires a tokenizer.json (HuggingFace) tokenizer");
    };
    hf.with_truncation(Some(TruncationParams {
        max_length,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("failed to configure pair truncation: {e}"))?;
    Ok(MlxcelTokenizer::HuggingFace(hf))
}

impl LoadedProbeModel {
    fn load(model_dir: &Path) -> Result<Self> {
        let model_type = get_model_type(model_dir)
            .map_err(|e| anyhow!("failed to detect model_type in {}: {e}", model_dir.display()))?;
        let config = read_embedding_config(model_dir)?;

        match model_type {
            ModelType::Bert | ModelType::XlmRoberta => {
                let variant = BertVariant::from_model_type(model_type)
                    .ok_or_else(|| anyhow!("unexpected BertVariant for {model_type:?}"))?;
                let model = BertEmbeddingModel::load(model_dir, &config, variant)?;
                let tokenizer = strip_padding_and_truncation(
                    load_tokenizer(model_dir)
                        .with_context(|| format!("failed to load tokenizer in {}", model_dir.display()))?,
                );
                let pad_token_id = resolve_pad_token_id(model_dir, &tokenizer);
                let max_length = derive_max_length(model_dir, true, None)
                    .min(model.args().max_sequence_length());
                let needs_token_type_ids = model.args().variant == BertVariant::Bert;
                let m3_heads = M3ExtraHeads::try_load(model_dir, model.args().hidden_size)?;
                Ok(Self::BertEmbed {
                    model,
                    tokenizer,
                    pad_token_id,
                    max_length,
                    needs_token_type_ids,
                    m3_heads,
                })
            }
            ModelType::SequenceClassifier => {
                let model = BertSequenceClassifier::load(model_dir)?;
                let single_tokenizer = strip_padding_and_truncation(
                    load_tokenizer(model_dir)
                        .with_context(|| format!("failed to load tokenizer in {}", model_dir.display()))?,
                );
                let pad_token_id = resolve_pad_token_id(model_dir, &single_tokenizer);
                let max_length = derive_max_length(model_dir, true, None)
                    .min(model.max_sequence_length());
                let pair_tokenizer = with_longest_first_truncation(
                    strip_padding_and_truncation(load_tokenizer(model_dir)?),
                    max_length,
                )?;
                let needs_token_type_ids = model.needs_token_type_ids();
                Ok(Self::BertReranker {
                    model,
                    single_tokenizer,
                    pair_tokenizer,
                    pad_token_id,
                    max_length,
                    needs_token_type_ids,
                })
            }
            ModelType::EmbeddingGemma2 => {
                let model = EmbeddingGemma2Model::load(model_dir, &config)?;
                let tokenizer = strip_padding_and_truncation(
                    load_tokenizer(model_dir)
                        .with_context(|| format!("failed to load tokenizer in {}", model_dir.display()))?,
                );
                let pad_token_id = resolve_pad_token_id(model_dir, &tokenizer);
                let max_length = derive_max_length(model_dir, false, None);
                Ok(Self::EmbeddingGemma2 {
                    model,
                    tokenizer,
                    pad_token_id,
                    max_length,
                })
            }
            other => bail!(
                "encoder_layers supports Bert, XlmRoberta, SequenceClassifier, and EmbeddingGemma2; got {other:?}"
            ),
        }
    }

    fn metadata(&self) -> (String, Vec<String>, Vec<usize>, [String; 2], bool) {
        match self {
            Self::BertEmbed {
                model, m3_heads, ..
            } => {
                let n_layers = model.args().num_hidden_layers;
                let h = model.args().hidden_size;
                let mut names = Vec::with_capacity(1 + n_layers);
                names.push("embed".to_string());
                for i in 0..n_layers {
                    names.push(format!("layer_{i}"));
                }
                let dims = vec![h; 1 + n_layers];
                (
                    "bert_embedding".to_string(),
                    names,
                    dims,
                    ["cls_token".to_string(), "mean_pool".to_string()],
                    m3_heads.is_some(),
                )
            }
            Self::BertReranker { model, .. } => {
                let n_layers = model.args().num_hidden_layers;
                let h = model.args().hidden_size;
                let mut names = Vec::with_capacity(1 + n_layers);
                names.push("embed".to_string());
                for i in 0..n_layers {
                    names.push(format!("layer_{i}"));
                }
                let dims = vec![h; 1 + n_layers];
                (
                    "bert_sequence_classifier".to_string(),
                    names,
                    dims,
                    ["cls_token".to_string(), "mean_pool".to_string()],
                    false,
                )
            }
            Self::EmbeddingGemma2 { model, .. } => {
                let n_layers = model.layers.len();
                let h_mid = model.config.hidden_size as usize;
                let h_out = model.config.embedding_dim;
                let mut names = Vec::with_capacity(2 + n_layers);
                let mut dims = Vec::with_capacity(2 + n_layers);
                names.push("embed".to_string());
                dims.push(h_mid);
                for i in 0..n_layers {
                    names.push(format!("layer_{i}"));
                    dims.push(h_mid);
                }
                names.push("norm_projected".to_string());
                dims.push(h_out);
                (
                    "embedding_gemma2".to_string(),
                    names,
                    dims,
                    ["last_token".to_string(), "mean_pool".to_string()],
                    false,
                )
            }
        }
    }
}

fn validate_output_file(path_str: &str) -> Result<std::fs::File> {
    let p = super::validate_special_output_path(path_str)?;
    if p.is_dir() {
        bail!("output path '{}' is a directory", p.display());
    }
    if let Some(parent) = p.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        bail!("output parent directory '{}' does not exist", parent.display());
    }
    std::fs::File::create(&p).with_context(|| format!("failed to create {}", p.display()))
}

fn pool_stage_to_vec(
    stage: &MlxArray,
    attention_mask: &MlxArray,
    mode: PoolingMode,
) -> Result<(usize, Vec<f32>)> {
    let pooled = mlxcel_core::astype(&pool(stage, attention_mask, mode), dtype::FLOAT32);
    mlxcel_core::try_eval(&pooled).map_err(|e| anyhow!("stage pooling eval failed: {e}"))?;
    let shape = mlxcel_core::array_shape(&pooled);
    let dim = *shape.get(1).unwrap_or(&0) as usize;
    Ok((dim, array_to_vec_f32(&pooled)))
}

fn execute_on_worker(
    cache: &mut Option<(PathBuf, LoadedProbeModel)>,
    req: EncoderLayerProbeRequest,
) -> Result<EncoderLayerProbeResponse> {
    if req.unload {
        let _dev_lock = mlxcel_core::streams::lock_default_device();
        *cache = None;
        return Ok(EncoderLayerProbeResponse {
            status: "unloaded".to_string(),
            model_path: req.model_path,
            family: "none".to_string(),
            num_stages: 0,
            stage_names: Vec::new(),
            max_hidden_size: 0,
            per_stage_dims: Vec::new(),
            pool_names: ["none".to_string(), "none".to_string()],
            num_inputs: 0,
            num_pairs: 0,
            shape: None,
            token_counts: None,
            pair_token_counts: None,
            stage_pair_scores: None,
            m3_sparse_weights: None,
            has_m3_extra_heads: false,
            elapsed_ms: 0.0,
            items_per_sec: 0.0,
        });
    }

    if req.model_path.trim().is_empty() {
        bail!("model_path is required unless unload=true");
    }
    let canon_dir = std::fs::canonicalize(&req.model_path)
        .with_context(|| format!("model_path '{}' does not exist", req.model_path))?;
    if !canon_dir.join("config.json").is_file() {
        bail!("{} does not contain config.json", canon_dir.display());
    }

    let _dev_lock = mlxcel_core::streams::lock_default_device();
    let need_reload = match cache {
        Some((cached_dir, _)) => cached_dir != &canon_dir,
        None => true,
    };
    if need_reload {
        // Drop old model first to release Metal buffers before loading the next checkpoint.
        *cache = None;
        let loaded = LoadedProbeModel::load(&canon_dir)?;
        *cache = Some((canon_dir.clone(), loaded));
    }
    let (_, probe) = cache.as_ref().expect("probe cache populated");
    let (family, stage_names, per_stage_dims, pool_names, has_m3_extra_heads) = probe.metadata();
    let num_stages = stage_names.len();
    let max_hidden_size = per_stage_dims.iter().copied().max().unwrap_or(0);
    let batch_size = req.batch_size.clamp(1, 256);

    let mut bin_file = match &req.output_bin_path {
        Some(p) => Some(validate_output_file(p)?),
        None => None,
    };
    let mut colbert_file = match &req.output_colbert_bin_path {
        Some(p) => Some(validate_output_file(p)?),
        None => None,
    };
    let mut pair_cls_file = match &req.output_pair_cls_bin_path {
        Some(p) => Some(validate_output_file(p)?),
        None => None,
    };

    let t0 = Instant::now();
    let mut num_inputs = 0usize;
    let mut token_counts_out: Option<Vec<usize>> = None;
    let mut m3_sparse_out: Option<Vec<Vec<(u32, f32)>>> = None;

    if let Some(ref inputs) = req.inputs {
        num_inputs = inputs.len();
        let mut all_tok_counts = Vec::with_capacity(num_inputs);
        if req.return_m3_heads {
            m3_sparse_out = Some(Vec::with_capacity(num_inputs));
        }

        for chunk in inputs.chunks(batch_size) {
            let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let b_len = refs.len();
            let (batch, stages, pool0_mode, m3_res) = match probe {
                LoadedProbeModel::BertEmbed {
                    model,
                    tokenizer,
                    pad_token_id,
                    max_length,
                    needs_token_type_ids,
                    m3_heads,
                } => {
                    let opts = EncodeOptions {
                        add_special_tokens: true,
                        max_length: *max_length,
                        with_token_type_ids: *needs_token_type_ids,
                    };
                    let batch = encode_batch(tokenizer, &refs, opts, *pad_token_id, None)?;
                    let ids_arr = batch.input_ids_array();
                    let mask_arr = batch.attention_mask_array();
                    let ttype_arr = needs_token_type_ids
                        .then(|| batch.token_type_ids_array())
                        .flatten();
                    let stages =
                        model
                            .encoder()
                            .encode_all_stages(&ids_arr, &mask_arr, ttype_arr.as_deref())?;
                    let m3_part = if req.return_m3_heads || colbert_file.is_some() {
                        let Some(heads) = m3_heads.as_ref() else {
                            bail!(
                                "return_m3_heads requested, but {} has no m3_extra_heads.f32bin",
                                canon_dir.display()
                            );
                        };
                        let last_h = stages
                            .last()
                            .ok_or_else(|| anyhow!("encoder returned 0 stages"))?;
                        Some(heads.forward_batch(last_h, &batch, colbert_file.is_some())?)
                    } else {
                        None
                    };
                    (batch, stages, PoolingMode::Cls, m3_part)
                }
                LoadedProbeModel::BertReranker {
                    model,
                    single_tokenizer,
                    pad_token_id,
                    max_length,
                    needs_token_type_ids,
                    ..
                } => {
                    let opts = EncodeOptions {
                        add_special_tokens: true,
                        max_length: *max_length,
                        with_token_type_ids: *needs_token_type_ids,
                    };
                    let batch = encode_batch(single_tokenizer, &refs, opts, *pad_token_id, None)?;
                    let ids_arr = batch.input_ids_array();
                    let mask_arr = batch.attention_mask_array();
                    let ttype_arr = needs_token_type_ids
                        .then(|| batch.token_type_ids_array())
                        .flatten();
                    let stages =
                        model
                            .encoder()
                            .encode_all_stages(&ids_arr, &mask_arr, ttype_arr.as_deref())?;
                    (batch, stages, PoolingMode::Cls, None)
                }
                LoadedProbeModel::EmbeddingGemma2 {
                    model,
                    tokenizer,
                    pad_token_id,
                    max_length,
                } => {
                    let opts = EncodeOptions {
                        add_special_tokens: true,
                        max_length: *max_length,
                        with_token_type_ids: false,
                    };
                    let batch = encode_batch(tokenizer, &refs, opts, *pad_token_id, None)?;
                    let ids_arr = batch.input_ids_array();
                    let mask_arr = batch.attention_mask_array();
                    let stages = model.forward_text_all_stages(&ids_arr, &mask_arr);
                    (batch, stages, PoolingMode::LastToken, None)
                }
            };

            all_tok_counts.extend_from_slice(&batch.token_counts);
            if let Some((sp_vec, cb_opt)) = m3_res {
                if let Some(ref mut sp_acc) = m3_sparse_out {
                    sp_acc.extend(sp_vec);
                }
                if let (Some(cf), Some(cb_rows)) = (colbert_file.as_mut(), cb_opt) {
                    for (n_tok, bytes) in cb_rows {
                        cf.write_all(&n_tok.to_le_bytes())?;
                        cf.write_all(&bytes)?;
                    }
                }
            }

            if let Some(ref mut bf) = bin_file {
                let mask_arr = batch.attention_mask_array();
                let mut stage_pool0: Vec<(usize, Vec<f32>)> = Vec::with_capacity(num_stages);
                let mut stage_pool1: Vec<(usize, Vec<f32>)> = Vec::with_capacity(num_stages);
                for st in &stages {
                    stage_pool0.push(pool_stage_to_vec(st, &mask_arr, pool0_mode)?);
                    stage_pool1.push(pool_stage_to_vec(st, &mask_arr, PoolingMode::Mean)?);
                }
                let mut row_buf = Vec::with_capacity(2 * num_stages * max_hidden_size * 4);
                let zero_bytes = [0u8; 4];
                for b_idx in 0..b_len {
                    row_buf.clear();
                    for pool_stages in [&stage_pool0, &stage_pool1] {
                        for (dim, flat) in pool_stages {
                            let start = b_idx * (*dim);
                            for &v in &flat[start..start + (*dim)] {
                                row_buf.extend_from_slice(&v.to_le_bytes());
                            }
                            for _ in *dim..max_hidden_size {
                                row_buf.extend_from_slice(&zero_bytes);
                            }
                        }
                    }
                    bf.write_all(&row_buf)?;
                }
            }
        }
        token_counts_out = Some(all_tok_counts);
    }

    let mut num_pairs = 0usize;
    let mut pair_token_counts_out: Option<Vec<usize>> = None;
    let mut stage_pair_scores_out: Option<Vec<Vec<f32>>> = None;

    if let Some(ref pairs) = req.pair_inputs {
        let LoadedProbeModel::BertReranker {
            model,
            pair_tokenizer,
            pad_token_id,
            max_length,
            needs_token_type_ids,
            ..
        } = probe
        else {
            bail!("pair_inputs is only supported for SequenceClassifier reranker checkpoints");
        };
        num_pairs = pairs.len();
        let mut all_pair_toks = Vec::with_capacity(num_pairs);
        let mut per_stage_scores: Vec<Vec<f32>> = (0..num_stages)
            .map(|_| Vec::with_capacity(num_pairs))
            .collect();

        for chunk in pairs.chunks(batch_size) {
            let pair_refs: Vec<(&str, &str)> = chunk
                .iter()
                .map(|ab| (ab[0].as_str(), ab[1].as_str()))
                .collect();
            let b_len = pair_refs.len();
            let opts = EncodeOptions {
                add_special_tokens: true,
                max_length: *max_length,
                with_token_type_ids: *needs_token_type_ids,
            };
            let batch = encode_pairs(pair_tokenizer, &pair_refs, opts, *pad_token_id, None)?;
            all_pair_toks.extend_from_slice(&batch.token_counts);

            let ids_arr = batch.input_ids_array();
            let mask_arr = batch.attention_mask_array();
            let ttype_arr = needs_token_type_ids
                .then(|| batch.token_type_ids_array())
                .flatten();
            let stages =
                model
                    .encoder()
                    .encode_all_stages(&ids_arr, &mask_arr, ttype_arr.as_deref())?;

            let mut cls_per_stage: Vec<Vec<f32>> = if pair_cls_file.is_some() {
                Vec::with_capacity(num_stages)
            } else {
                Vec::new()
            };

            for (s_idx, st) in stages.iter().enumerate() {
                let logits = model.logits_from_hidden(st);
                let probs = mlxcel_core::sigmoid(&mlxcel_core::astype(&logits, dtype::FLOAT32));
                mlxcel_core::try_eval(&probs)
                    .map_err(|e| anyhow!("pair stage_{s_idx} head eval failed: {e}"))?;
                per_stage_scores[s_idx].extend_from_slice(&array_to_vec_f32(&probs));

                if pair_cls_file.is_some() {
                    let (_, cls_flat) = pool_stage_to_vec(st, &mask_arr, PoolingMode::Cls)?;
                    cls_per_stage.push(cls_flat);
                }
            }

            if let Some(ref mut pf) = pair_cls_file {
                let h = max_hidden_size;
                let mut row_buf = Vec::with_capacity(num_stages * h * 4);
                for b_idx in 0..b_len {
                    row_buf.clear();
                    for cls_flat in &cls_per_stage {
                        let start = b_idx * h;
                        for &v in &cls_flat[start..start + h] {
                            row_buf.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    pf.write_all(&row_buf)?;
                }
            }
        }
        pair_token_counts_out = Some(all_pair_toks);
        stage_pair_scores_out = Some(per_stage_scores);
    }

    if let Some(mut bf) = bin_file {
        bf.flush()?;
    }
    if let Some(mut cf) = colbert_file {
        cf.flush()?;
    }
    if let Some(mut pf) = pair_cls_file {
        pf.flush()?;
    }

    let elapsed_sec = t0.elapsed().as_secs_f64();
    let total_items = num_inputs + num_pairs;
    Ok(EncoderLayerProbeResponse {
        status: "ok".to_string(),
        model_path: canon_dir.to_string_lossy().to_string(),
        family,
        num_stages,
        stage_names,
        max_hidden_size,
        per_stage_dims,
        pool_names,
        num_inputs,
        num_pairs,
        shape: (num_inputs > 0 && req.output_bin_path.is_some())
            .then_some([num_inputs, 2, num_stages, max_hidden_size]),
        token_counts: token_counts_out,
        pair_token_counts: pair_token_counts_out,
        stage_pair_scores: stage_pair_scores_out,
        m3_sparse_weights: m3_sparse_out,
        has_m3_extra_heads,
        elapsed_ms: elapsed_sec * 1000.0,
        items_per_sec: (total_items as f64) / elapsed_sec.max(1e-9),
    })
}

struct WorkItem {
    req: EncoderLayerProbeRequest,
    reply_tx: tokio::sync::oneshot::Sender<Result<EncoderLayerProbeResponse>>,
}

static WORKER_TX: OnceLock<Mutex<mpsc::Sender<WorkItem>>> = OnceLock::new();

fn worker_sender() -> &'static Mutex<mpsc::Sender<WorkItem>> {
    WORKER_TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<WorkItem>();
        std::thread::Builder::new()
            .name("mlxcel-encoder-probe".to_string())
            .spawn(move || {
                let mut cache: Option<(PathBuf, LoadedProbeModel)> = None;
                while let Ok(item) = rx.recv() {
                    let res = execute_on_worker(&mut cache, item.req);
                    let _ = item.reply_tx.send(res);
                }
            })
            .expect("failed to spawn mlxcel-encoder-probe thread");
        Mutex::new(tx)
    })
}

/// Dispatch an `EncoderLayerProbeRequest` onto the dedicated MLX probe thread.
pub async fn run_encoder_layer_probe(
    req: EncoderLayerProbeRequest,
) -> Result<EncoderLayerProbeResponse> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    {
        let tx = worker_sender()
            .lock()
            .map_err(|_| anyhow!("encoder probe worker mutex poisoned"))?;
        tx.send(WorkItem { req, reply_tx })
            .map_err(|_| anyhow!("encoder probe worker thread stopped"))?;
    }
    reply_rx
        .await
        .map_err(|_| anyhow!("encoder probe worker dropped reply channel"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_deserializes_with_defaults() {
        let js = r#"{"model_path":"/tmp/mock","inputs":["a","b"],"return_m3_heads":true}"#;
        let req: EncoderLayerProbeRequest = serde_json::from_str(js).unwrap();
        assert_eq!(req.batch_size, 32);
        assert!(req.return_m3_heads);
        assert!(!req.unload);
        assert_eq!(req.inputs.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn transposed_linear_matches_pytorch_row_major_layout() {
        let _lock = mlxcel_core::streams::lock_default_device();
        // PyTorch nn.Linear(2, 2).weight = [[1, 2], [3, 4]] (row 0 = out 0, row 1 = out 1)
        let w = mlxcel_core::from_slice_f32(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let w_t = mlxcel_core::transpose(&w);
        let b = mlxcel_core::from_slice_f32(&[0.5f32, -0.5], &[2]);
        let x = mlxcel_core::from_slice_f32(&[10.0f32, 20.0], &[1, 2]);
        let y = mlxcel_core::add(&mlxcel_core::matmul(&x, &w_t), &b);
        mlxcel_core::try_eval(&y).unwrap();
        let out = array_to_vec_f32(&y);
        assert!((out[0] - 50.5).abs() < 1e-5);
        assert!((out[1] - 109.5).abs() < 1e-5);
    }
}
