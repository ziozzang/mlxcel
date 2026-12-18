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

//! Native 27-layer SigLIP2-style ViT + `rmsnorm_mlp_adapter` (`vit.perceive`)
//! vision runtime and 3-axis `[12, 10, 10]` interleaved M-RoPE helpers for
//! Tencent `Hy4-flash` / `Hy4-flash-base` (`HYV4FlashForConditionalGeneration`).
//!
//! Matches `omlx/patches/hy_v4/{vision,processor,rope}.py` verbatim.

use std::path::Path;

use image::imageops::FilterType;
use mlxcel_core::layers::{LayerNorm, Linear, RMSNorm, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use serde_json::Value;

fn d_v_hidden() -> usize { 1152 }
fn d_v_out() -> usize { 3072 }
fn d_v_layers() -> usize { 27 }
fn d_v_heads() -> usize { 16 }
fn d_v_inter() -> usize { 4304 }
fn d_v_patch() -> usize { 16 }
fn d_v_merge() -> usize { 2 }
fn d_v_max_img() -> usize { 2048 }
fn d_v_eps() -> f32 { 1e-5 }

#[derive(Debug, Clone, Deserialize)]
pub struct RawHy4VisionCfg {
    #[serde(default = "d_v_hidden")]
    pub hidden_size: usize,
    #[serde(default = "d_v_out")]
    pub out_hidden_size: usize,
    #[serde(default = "d_v_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "d_v_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "d_v_inter")]
    pub intermediate_size: usize,
    #[serde(default = "d_v_patch")]
    pub patch_size: usize,
    #[serde(default = "d_v_merge")]
    pub spatial_merge_size: usize,
    #[serde(default = "d_v_max_img")]
    pub max_image_size: usize,
    #[serde(default = "d_v_eps")]
    pub rms_norm_eps: f32,
}

fn get_vit_weight(weights: &WeightMap, key: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(key)
        .or_else(|| {
            key.strip_prefix("vit.")
                .and_then(|rest| weights.get(&format!("vision_tower.{rest}")))
        })
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Hy4-flash vision weight missing: {key}"))
}

fn load_ln(weights: &WeightMap, prefix: &str, eps: f32) -> Result<LayerNorm, String> {
    let w = get_vit_weight(weights, &format!("{prefix}.weight"))?;
    let b = get_vit_weight(weights, &format!("{prefix}.bias")).ok();
    Ok(LayerNorm::new(w, b, eps))
}

fn load_linear(weights: &WeightMap, prefix: &str, gs: i32, bits: i32) -> Result<UnifiedLinear, String> {
    UnifiedLinear::from_weights(weights, prefix, gs, bits).or_else(|_| {
        let alt = prefix
            .strip_prefix("vit.")
            .map(|r| format!("vision_tower.{r}"))
            .unwrap_or_else(|| prefix.to_string());
        UnifiedLinear::from_weights(weights, &alt, gs, bits)
    })
}

struct Hy4VitBlock {
    input_layernorm: LayerNorm,
    post_attention_layernorm: LayerNorm,
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    fc1: UnifiedLinear,
    fc2: UnifiedLinear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl Hy4VitBlock {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let normed = self.input_layernorm.forward(x);
        let to_bhsd = |t: &MlxArray| {
            let r = mlxcel_core::reshape(t, &[b, l, self.num_heads, self.head_dim]);
            mlxcel_core::transpose_axes(&r, &[0, 2, 1, 3])
        };
        let q = to_bhsd(&self.q_proj.forward(&normed));
        let k = to_bhsd(&self.k_proj.forward(&normed));
        let v = to_bhsd(&self.v_proj.forward(&normed));
        // SAFETY: q, k, v are valid 4D [B, H, L, D] arrays; null mask = full bidirectional ViT attention.
        let attn = unsafe {
            mlxcel_core::layers::attention_from_ptr(
                &q,
                &k,
                &v,
                self.scale,
                std::ptr::null(),
                0.0,
                0,
            )
        };
        let attn = mlxcel_core::transpose_axes(&attn, &[0, 2, 1, 3]);
        let attn = mlxcel_core::reshape(&attn, &[b, l, self.num_heads * self.head_dim]);
        let h = mlxcel_core::add(x, &self.o_proj.forward(&attn));
        let normed2 = self.post_attention_layernorm.forward(&h);
        let m = self.fc2.forward(&mlxcel_core::gelu(&self.fc1.forward(&normed2)));
        mlxcel_core::add(&h, &m)
    }
}

/// `vit.perceive`: RMSNorm(1152) -> 2x2 stride-2 patch merge linear (4608) -> GELU
/// -> Linear(4608 -> 3072) -> append `image_newline` column -> `[mh * (mw + 1), 3072]`.
struct Hy4PerceiveProjector {
    norm: RMSNorm,
    proj_conv_2x2: Linear, // weight [4608, 1152 * 4] over (c, dy, dx)-ordered 2x2 block
    proj_out: Linear,      // weight [3072, 4608]
    image_newline: UniquePtr<MlxArray>, // [3072]
    merge: i32,
    hidden: i32,
    out_hidden: i32,
}

impl Hy4PerceiveProjector {
    fn from_weights(weights: &WeightMap, cfg: &RawHy4VisionCfg) -> Result<Self, String> {
        let d = cfg.hidden_size as i32;
        let m = cfg.spatial_merge_size as i32;
        let out_d = cfg.out_hidden_size as i32;
        let mid_d = d * m * m;
        let norm = RMSNorm::new(get_vit_weight(weights, "vit.perceive.norm.weight")?, cfg.rms_norm_eps);

        // Checkpoint stores PyTorch OIHW `[4608, 1152, 2, 2]` (or MLX OHWI `[4608, 2, 2, 1152]`).
        // Standardize to OIHW `[4608, 1152, 2, 2]` -> `[4608, 4608]`.
        let w0_raw = get_vit_weight(weights, "vit.perceive.proj.0.weight")
            .or_else(|_| get_vit_weight(weights, "vit.perceive.proj_conv.weight"))?;
        let s0 = mlxcel_core::array_shape(&w0_raw);
        let w0_2d = if s0.len() == 4 && s0[1] == d {
            mlxcel_core::reshape(&w0_raw, &[mid_d, mid_d])
        } else if s0.len() == 4 && s0[3] == d {
            let oihw = mlxcel_core::transpose_axes(&w0_raw, &[0, 3, 1, 2]);
            mlxcel_core::reshape(&oihw, &[mid_d, mid_d])
        } else {
            return Err(format!("Unexpected vit.perceive.proj.0.weight shape: {s0:?}"));
        };
        let b0 = get_vit_weight(weights, "vit.perceive.proj.0.bias")
            .or_else(|_| get_vit_weight(weights, "vit.perceive.proj_conv.bias"))?;

        let w2_raw = get_vit_weight(weights, "vit.perceive.proj.2.weight")
            .or_else(|_| get_vit_weight(weights, "vit.perceive.proj_out.weight"))?;
        let w2_2d = mlxcel_core::reshape(&w2_raw, &[out_d, mid_d]);
        let b2 = get_vit_weight(weights, "vit.perceive.proj.2.bias")
            .or_else(|_| get_vit_weight(weights, "vit.perceive.proj_out.bias"))?;

        let image_newline = mlxcel_core::reshape(
            &*get_vit_weight(weights, "vit.perceive.image_newline")?,
            &[out_d],
        );
        Ok(Self {
            norm,
            proj_conv_2x2: Linear::new(w0_2d, Some(b0)),
            proj_out: Linear::new(w2_2d, Some(b2)),
            image_newline,
            merge: m,
            hidden: d,
            out_hidden: out_d,
        })
    }

    fn forward(&self, x_1_hw_d: &MlxArray, gh: i32, gw: i32) -> Result<UniquePtr<MlxArray>, String> {
        let m = self.merge;
        if gh % m != 0 || gw % m != 0 {
            return Err(format!("Hy4-flash image patch grid {gh}x{gw} not divisible by {m}"));
        }
        let mh = gh / m;
        let mw = gw / m;
        let normed = self.norm.forward(x_1_hw_d); // [1, gh * gw, d]
        // Reshape `[mh, m, mw, m, d]` -> permute `[mh, mw, d, m, m]` -> `[mh * mw, d * m * m]`
        // matching OIHW `[4608, d, m, m]`.
        let grid5 = mlxcel_core::reshape(&normed, &[mh, m, mw, m, self.hidden]);
        let perm = mlxcel_core::transpose_axes(&grid5, &[0, 2, 4, 1, 3]);
        let flat = mlxcel_core::reshape(&perm, &[mh * mw, self.hidden * m * m]);
        let h = self.proj_out.forward(&mlxcel_core::gelu(&self.proj_conv_2x2.forward(&flat)));
        let h_grid = mlxcel_core::reshape(&h, &[mh, mw, self.out_hidden]);
        let nl = mlxcel_core::broadcast_to(
            &mlxcel_core::astype(
                &mlxcel_core::reshape(&self.image_newline, &[1, 1, self.out_hidden]),
                mlxcel_core::array_dtype(&h_grid),
            ),
            &[mh, 1, self.out_hidden],
        );
        let with_nl = mlxcel_core::concatenate(&h_grid, &nl, 1); // [mh, mw + 1, out_hidden]
        Ok(mlxcel_core::reshape(&with_nl, &[mh * (mw + 1), self.out_hidden]))
    }
}

fn bilinear_axis(out_size: i32, in_size: i32) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let scale_factor = (out_size as f32 + 0.1_f32) / (in_size as f32);
    let scale = 1.0_f32 / scale_factor;
    let mut low = Vec::with_capacity(out_size as usize);
    let mut high = Vec::with_capacity(out_size as usize);
    let mut frac = Vec::with_capacity(out_size as usize);
    for i in 0..out_size {
        let mut src = scale * (i as f32 + 0.5_f32) - 0.5_f32;
        if src < 0.0 {
            src = 0.0;
        }
        let l = (src.floor() as i32).min(in_size - 1).max(0);
        let h = (l + 1).min(in_size - 1);
        let f = (src - l as f32).clamp(0.0, 1.0);
        low.push(l);
        high.push(h);
        frac.push(f);
    }
    (low, high, frac)
}

pub struct Hy4FlashVision {
    patch_embed: Linear,
    pos_table_f32: UniquePtr<MlxArray>, // [edge, edge, hidden] F32
    pos_edge: i32,
    blocks: Vec<Hy4VitBlock>,
    perceive: Hy4PerceiveProjector,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub image_token_id: i32,
    pub image_start_token_id: i32,
    pub image_end_token_id: i32,
    pub user_role_token_id: i32,
    pub mrope_section: [usize; 3],
}

impl Hy4FlashVision {
    pub fn from_weights_if_present(
        weights: &WeightMap,
        model_dir: Option<&Path>,
        root_cfg: Option<&Value>,
        gs: i32,
        bits: i32,
    ) -> Result<Option<Self>, String> {
        let has_vit = weights.contains_key("vit.embeddings.patch_embedding.weight")
            || weights.contains_key("vision_tower.embeddings.patch_embedding.weight");
        if !has_vit {
            return Ok(None);
        }
        let vcfg: RawHy4VisionCfg = match root_cfg.and_then(|v| v.get("vision_config")) {
            Some(vc) => serde_json::from_value(vc.clone())
                .map_err(|e| format!("Failed to parse Hy4-flash vision_config: {e}"))?,
            None => RawHy4VisionCfg {
                hidden_size: d_v_hidden(),
                out_hidden_size: d_v_out(),
                num_hidden_layers: d_v_layers(),
                num_attention_heads: d_v_heads(),
                intermediate_size: d_v_inter(),
                patch_size: d_v_patch(),
                spatial_merge_size: d_v_merge(),
                max_image_size: d_v_max_img(),
                rms_norm_eps: d_v_eps(),
            },
        };

        let hidden = vcfg.hidden_size as i32;
        let p = vcfg.patch_size as i32;
        let head_dim = (vcfg.hidden_size / vcfg.num_attention_heads) as i32;

        let conv_w = get_vit_weight(weights, "vit.embeddings.patch_embedding.weight")?;
        let cs = mlxcel_core::array_shape(&conv_w);
        let patch_w = if cs.len() == 4 && cs[1] == 3 {
            mlxcel_core::reshape(&conv_w, &[hidden, 3 * p * p])
        } else if cs.len() == 4 && cs[3] == 3 {
            let t = mlxcel_core::transpose_axes(&conv_w, &[0, 3, 1, 2]);
            mlxcel_core::reshape(&t, &[hidden, 3 * p * p])
        } else if cs.len() == 2 {
            conv_w
        } else {
            return Err(format!("Unexpected vit.embeddings.patch_embedding.weight shape: {cs:?}"));
        };
        let patch_b = get_vit_weight(weights, "vit.embeddings.patch_embedding.bias")?;
        let patch_embed = Linear::new(patch_w, Some(patch_b));

        let pos_raw = get_vit_weight(weights, "vit.embeddings.position_embedding.weight")?;
        let ps = mlxcel_core::array_shape(&pos_raw);
        let n_grid = ps[0] - 1;
        let edge = (n_grid as f64).sqrt().round() as i32;
        if edge * edge != n_grid {
            return Err(format!("vit position_embedding grid {n_grid} is not square"));
        }
        let pos_f32 = mlxcel_core::astype(
            &mlxcel_core::slice(&pos_raw, &[1, 0], &[ps[0], hidden]),
            mlxcel_core::dtype::FLOAT32,
        );
        let pos_table_f32 = mlxcel_core::reshape(&pos_f32, &[edge, edge, hidden]);

        let mut blocks = Vec::with_capacity(vcfg.num_hidden_layers);
        for i in 0..vcfg.num_hidden_layers {
            let bp = format!("vit.layers.{i}");
            blocks.push(Hy4VitBlock {
                input_layernorm: load_ln(weights, &format!("{bp}.input_layernorm"), vcfg.rms_norm_eps)?,
                post_attention_layernorm: load_ln(
                    weights,
                    &format!("{bp}.post_attention_layernorm"),
                    vcfg.rms_norm_eps,
                )?,
                q_proj: load_linear(weights, &format!("{bp}.self_attn.q_proj"), gs, bits)?,
                k_proj: load_linear(weights, &format!("{bp}.self_attn.k_proj"), gs, bits)?,
                v_proj: load_linear(weights, &format!("{bp}.self_attn.v_proj"), gs, bits)?,
                o_proj: load_linear(weights, &format!("{bp}.self_attn.o_proj"), gs, bits)?,
                fc1: load_linear(weights, &format!("{bp}.mlp.dense_h_to_4h"), gs, bits)?,
                fc2: load_linear(weights, &format!("{bp}.mlp.dense_4h_to_h"), gs, bits)?,
                num_heads: vcfg.num_attention_heads as i32,
                head_dim,
                scale: (head_dim as f32).powf(-0.5),
            });
        }
        let perceive = Hy4PerceiveProjector::from_weights(weights, &vcfg)?;

        let mut min_pixels = 4096_usize;
        let mut max_pixels = 4_194_304_usize;
        let mut image_mean = [0.5_f32; 3];
        let mut image_std = [0.5_f32; 3];
        if let Some(dir) = model_dir
            && let Ok(raw) = std::fs::read_to_string(dir.join("processor_config.json"))
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
        {
            let ip = val.get("image_processor").unwrap_or(&val);
            if let Some(v) = ip.get("min_pixels").and_then(Value::as_u64) {
                min_pixels = v as usize;
            }
            if let Some(v) = ip.get("max_pixels").and_then(Value::as_u64) {
                max_pixels = v as usize;
            }
            if let Some(arr) = ip.get("image_mean").and_then(Value::as_array)
                && arr.len() == 3
            {
                for (i, v) in arr.iter().enumerate() {
                    if let Some(f) = v.as_f64() {
                        image_mean[i] = f as f32;
                    }
                }
            }
            if let Some(arr) = ip.get("image_std").and_then(Value::as_array)
                && arr.len() == 3
            {
                for (i, v) in arr.iter().enumerate() {
                    if let Some(f) = v.as_f64() {
                        image_std[i] = f as f32;
                    }
                }
            }
        }

        let image_token_id = root_cfg
            .and_then(|v| v.get("image_token_id"))
            .and_then(Value::as_i64)
            .unwrap_or(120_120) as i32;
        let image_start_token_id = root_cfg
            .and_then(|v| v.get("image_start_token_id"))
            .and_then(Value::as_i64)
            .unwrap_or(120_118) as i32;
        let image_end_token_id = root_cfg
            .and_then(|v| v.get("image_end_token_id"))
            .and_then(Value::as_i64)
            .unwrap_or(120_119) as i32;
        let mut mrope_section = [12_usize, 10, 10];
        if let Some(sec) = root_cfg
            .and_then(|v| v.get("text_config").or(Some(v)))
            .and_then(|t| t.get("rope_parameters"))
            .and_then(|rp| rp.get("sliding_attention").or_else(|| rp.get("deepseek_sparse_attention")))
            .and_then(|sa| sa.get("mrope_section"))
            .and_then(Value::as_array)
            && sec.len() == 3
        {
            for (i, v) in sec.iter().enumerate() {
                if let Some(n) = v.as_u64() {
                    mrope_section[i] = n as usize;
                }
            }
        }

        Ok(Some(Self {
            patch_embed,
            pos_table_f32,
            pos_edge: edge,
            blocks,
            perceive,
            patch_size: vcfg.patch_size,
            spatial_merge_size: vcfg.spatial_merge_size,
            min_pixels,
            max_pixels,
            image_mean,
            image_std,
            image_token_id,
            image_start_token_id,
            image_end_token_id,
            user_role_token_id: 120_022,
            mrope_section,
        }))
    }

    fn smart_resize(&self, orig_h: u32, orig_w: u32) -> (u32, u32) {
        let factor = (self.patch_size * self.spatial_merge_size) as u64;
        let min_p = self.min_pixels as u64;
        let max_p = self.max_pixels as u64;
        let (oh, ow) = (orig_h.max(1) as f64, orig_w.max(1) as f64);
        let round_to = |e: f64| ((e / factor as f64).round_ties_even() as u64).max(1) * factor;
        let mut h = round_to(oh);
        let mut w = round_to(ow);
        let area = h.saturating_mul(w);
        if area > max_p {
            let beta = ((oh * ow) / max_p as f64).sqrt();
            h = ((oh / beta / factor as f64).floor() as u64).max(1) * factor;
            w = ((ow / beta / factor as f64).floor() as u64).max(1) * factor;
        } else if area < min_p {
            let beta = (min_p as f64 / (oh * ow)).sqrt();
            h = ((oh * beta / factor as f64).ceil() as u64).max(1) * factor;
            w = ((ow * beta / factor as f64).ceil() as u64).max(1) * factor;
        }
        (h.max(factor) as u32, w.max(factor) as u32)
    }

    fn resample_positions(&self, gh: i32, gw: i32, out_dtype: i32) -> UniquePtr<MlxArray> {
        let d = mlxcel_core::array_shape(&self.pos_table_f32)[2];
        let (h0, h1, hf) = bilinear_axis(gh, self.pos_edge);
        let (w0, w1, wf) = bilinear_axis(gw, self.pos_edge);

        let h0_a = mlxcel_core::from_slice_i32(&h0, &[gh]);
        let h1_a = mlxcel_core::from_slice_i32(&h1, &[gh]);
        let hf_a = mlxcel_core::from_slice_f32(&hf, &[gh, 1, 1]);
        let one = mlxcel_core::full_f32(&[1], 1.0, mlxcel_core::dtype::FLOAT32);
        let h_lo = mlxcel_core::take(&self.pos_table_f32, &h0_a, 0);
        let h_hi = mlxcel_core::take(&self.pos_table_f32, &h1_a, 0);
        let along_h = mlxcel_core::add(
            &mlxcel_core::multiply(&h_lo, &mlxcel_core::subtract(&one, &hf_a)),
            &mlxcel_core::multiply(&h_hi, &hf_a),
        ); // [gh, edge, d]

        let w0_a = mlxcel_core::from_slice_i32(&w0, &[gw]);
        let w1_a = mlxcel_core::from_slice_i32(&w1, &[gw]);
        let wf_a = mlxcel_core::from_slice_f32(&wf, &[1, gw, 1]);
        let w_lo = mlxcel_core::take(&along_h, &w0_a, 1);
        let w_hi = mlxcel_core::take(&along_h, &w1_a, 1);
        let out = mlxcel_core::add(
            &mlxcel_core::multiply(&w_lo, &mlxcel_core::subtract(&one, &wf_a)),
            &mlxcel_core::multiply(&w_hi, &wf_a),
        ); // [gh, gw, d]
        mlxcel_core::astype(
            &mlxcel_core::reshape(&out, &[gh * gw, d]),
            out_dtype,
        )
    }

    pub fn preprocess_and_encode(
        &self,
        images: &[image::DynamicImage],
        out_dtype: i32,
    ) -> Result<(UniquePtr<MlxArray>, Vec<(i32, i32, i32)>, Vec<i32>), String> {
        let p = self.patch_size;
        let m = self.spatial_merge_size as i32;
        let row_width = 3 * p * p;
        let mut grids = Vec::with_capacity(images.len());
        let mut counts = Vec::with_capacity(images.len());
        let mut img_outputs = Vec::with_capacity(images.len());

        let vit_dtype = mlxcel_core::array_dtype(&self.patch_embed.weight);
        for img in images {
            let (th, tw) = self.smart_resize(img.height(), img.width());
            let (gh, gw) = ((th as usize) / p, (tw as usize) / p);
            let resized = img.resize_exact(tw, th, FilterType::CatmullRom).to_rgb8();

            let mut planes = vec![0_f32; 3 * (th as usize) * (tw as usize)];
            let (th_u, tw_u) = (th as usize, tw as usize);
            for y in 0..th_u {
                for x in 0..tw_u {
                    let px = resized.get_pixel(x as u32, y as u32);
                    for c in 0..3 {
                        let v = (px[c] as f32) / 255.0;
                        planes[c * th_u * tw_u + y * tw_u + x] =
                            (v - self.image_mean[c]) / self.image_std[c];
                    }
                }
            }
            let mut patches = Vec::with_capacity(gh * gw * row_width);
            for py in 0..gh {
                for px_col in 0..gw {
                    let y0 = py * p;
                    let x0 = px_col * p;
                    for c in 0..3 {
                        let pl = &planes[c * th_u * tw_u..];
                        for dy in 0..p {
                            let base = (y0 + dy) * tw_u + x0;
                            patches.extend_from_slice(&pl[base..base + p]);
                        }
                    }
                }
            }
            let pv = mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&patches, &[(gh * gw) as i32, row_width as i32]),
                vit_dtype,
            );
            let emb = self.patch_embed.forward(&pv);
            let pos = self.resample_positions(gh as i32, gw as i32, mlxcel_core::array_dtype(&emb));
            let mut y = mlxcel_core::expand_dims(&mlxcel_core::add(&emb, &pos), 0); // [1, gh*gw, 1152]
            for blk in &self.blocks {
                y = blk.forward(&y);
            }
            let proj = self.perceive.forward(&y, gh as i32, gw as i32)?; // [mh*(mw+1), 3072]
            let proj = mlxcel_core::astype(&proj, out_dtype);
            mlxcel_core::eval(&proj);
            let (gh_i, gw_i) = (gh as i32, gw as i32);
            grids.push((1, gh_i, gw_i));
            counts.push((gh_i / m) * (gw_i / m + 1));
            img_outputs.push(proj);
        }

        let refs: Vec<&MlxArray> = img_outputs.iter().map(|a| &**a).collect();
        let all_features = mlxcel_core::concatenate_many(&refs, 0);
        crate::special::vision_tap::record_vision_projector_out("hy_v4_flash", &all_features);
        Ok((all_features, grids, counts))
    }

    pub fn expand_prompt_tokens(&self, prompt_tokens: &mut Vec<i32>, counts: &[i32]) -> (usize, i32) {
        let total: i32 = counts.iter().sum();
        let existing = prompt_tokens
            .iter()
            .filter(|&&t| t == self.image_token_id)
            .count();
        if existing == counts.len() {
            let mut out = Vec::with_capacity(prompt_tokens.len() + total as usize);
            let mut idx = 0_usize;
            for &tok in prompt_tokens.iter() {
                if tok == self.image_token_id {
                    for _ in 0..counts[idx] {
                        out.push(self.image_token_id);
                    }
                    idx += 1;
                } else {
                    out.push(tok);
                }
            }
            *prompt_tokens = out;
            return (counts.len(), total);
        }

        // Fallback when the prompt did not carry `<｜hy_image▁pad:opensource｜>` yet:
        // insert `<｜hy_image▁start｜> <pad>×count <｜hy_image▁end｜>` right after the last
        // `<｜hy_User:opensource｜>` token (or after BOS).
        let insert_pos = prompt_tokens
            .iter()
            .rposition(|&t| t == self.user_role_token_id)
            .map(|p| p + 1)
            .unwrap_or_else(|| usize::from(!prompt_tokens.is_empty()));
        let mut out = Vec::with_capacity(prompt_tokens.len() + total as usize + counts.len() * 2);
        out.extend_from_slice(&prompt_tokens[..insert_pos]);
        for &c in counts {
            out.push(self.image_start_token_id);
            for _ in 0..c {
                out.push(self.image_token_id);
            }
            out.push(self.image_end_token_id);
        }
        out.extend_from_slice(&prompt_tokens[insert_pos..]);
        *prompt_tokens = out;
        (counts.len(), total)
    }

    /// Exact port of `omlx/patches/hy_v4/rope.py:rope_index` returning `[3, 1, L]` INT32 planes
    /// and scalar `rope_delta = (max_pos + 1) - L`.
    pub fn compute_mrope_planes(
        &self,
        tokens: &[i32],
        grids: &[(i32, i32, i32)],
    ) -> Result<(UniquePtr<MlxArray>, i32), String> {
        let len = tokens.len();
        let m = self.spatial_merge_size as i32;
        let mut p0 = Vec::with_capacity(len);
        let mut p1 = Vec::with_capacity(len);
        let mut p2 = Vec::with_capacity(len);
        let mut current = 0_i32;
        let mut i = 0_usize;
        let mut grid_iter = grids.iter();
        while i < len {
            let is_img = tokens[i] == self.image_token_id;
            let mut j = i;
            while j < len && (tokens[j] == self.image_token_id) == is_img {
                j += 1;
            }
            if !is_img {
                let run = (j - i) as i32;
                for k in 0..run {
                    let pos = current + k;
                    p0.push(pos);
                    p1.push(pos);
                    p2.push(pos);
                }
                current += run;
                i = j;
                continue;
            }
            while i < j {
                let &(t, h, w) = grid_iter
                    .next()
                    .ok_or_else(|| "More image runs in prompt than supplied images".to_string())?;
                let rows = h / m;
                let cols = w / m + 1;
                let span = (t * rows * cols) as usize;
                if i + span > j {
                    return Err(format!(
                        "Image placeholder run {} shorter than expected {span}",
                        j - i
                    ));
                }
                let frame_step = rows.max(cols);
                let mut block_max = 0_i32;
                for ti in 0..t {
                    let t_off = ti * frame_step;
                    for r in 0..rows {
                        for c in 0..cols {
                            let v0 = t_off;
                            let v1 = r + t_off;
                            let v2 = c + t_off;
                            block_max = block_max.max(v0).max(v1).max(v2);
                            p0.push(current + v0);
                            p1.push(current + v1);
                            p2.push(current + v2);
                        }
                    }
                }
                current += block_max + 1;
                i += span;
            }
        }
        let max_pos = p0
            .iter()
            .chain(p1.iter())
            .chain(p2.iter())
            .copied()
            .max()
            .unwrap_or(-1);
        let delta = if len == 0 { 0 } else { (max_pos + 1) - (len as i32) };
        let mut all = Vec::with_capacity(3 * len);
        all.extend_from_slice(&p0);
        all.extend_from_slice(&p1);
        all.extend_from_slice(&p2);
        let arr = mlxcel_core::from_slice_i32(&all, &[3, 1, len as i32]);
        Ok((arr, delta))
    }
}

/// Rotate trailing `rope_dim` channels of 4D `[B, H, L, D]` using `[3, 1, S]` M-RoPE planes
/// starting at `start` (`start + L <= S`).
pub fn mrope_rotate_trailing_4d(
    x: &MlxArray,
    planes_3_1_s: &MlxArray,
    start: i32,
    rope_dim: i32,
    rope_theta: f32,
    section: [usize; 3],
) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(x);
    let sh = mlxcel_core::array_shape(x);
    let (b, h, l, d) = (sh[0], sh[1], sh[2], sh[3]);
    let head = d - rope_dim;
    let half = (rope_dim / 2) as usize;

    let planes_i32 = mlxcel_core::contiguous(
        &mlxcel_core::astype(planes_3_1_s, mlxcel_core::dtype::INT32),
        false,
    );
    mlxcel_core::eval(&planes_i32);
    let s_total = mlxcel_core::array_shape(&planes_i32)[2] as usize;
    let raw: Vec<i32> = mlxcel_core::array_to_raw_bytes(&planes_i32)
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut ch_plane = vec![0_usize; half];
    for k in 0..section[1] {
        if 1 + 3 * k < half {
            ch_plane[1 + 3 * k] = 1;
        }
    }
    for k in 0..section[2] {
        if 2 + 3 * k < half {
            ch_plane[2 + 3 * k] = 2;
        }
    }
    let inv_freq: Vec<f32> = (0..half)
        .map(|k| rope_theta.powf(-(2.0 * k as f32) / (rope_dim as f32)))
        .collect();

    let mut cos_v = Vec::with_capacity((l as usize) * half);
    let mut sin_v = Vec::with_capacity((l as usize) * half);
    for ti in 0..(l as usize) {
        let slot = (start as usize + ti).min(s_total.saturating_sub(1));
        for k in 0..half {
            let p_val = raw[ch_plane[k] * s_total + slot] as f32;
            let th = p_val * inv_freq[k];
            cos_v.push(th.cos());
            sin_v.push(th.sin());
        }
    }
    let cos = mlxcel_core::from_slice_f32(&cos_v, &[1, 1, l, half as i32]);
    let sin = mlxcel_core::from_slice_f32(&sin_v, &[1, 1, l, half as i32]);

    let tail = mlxcel_core::astype(&slice_axis(x, -1, head, d), mlxcel_core::dtype::FLOAT32);
    let pairs = mlxcel_core::reshape(&tail, &[b, h, l, half as i32, 2]);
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
    let rot = mlxcel_core::astype(&mlxcel_core::reshape(&stacked, &[b, h, l, rope_dim]), dtype);
    if head == 0 {
        rot
    } else {
        mlxcel_core::concatenate(&slice_axis(x, -1, 0, head), &rot, -1)
    }
}
