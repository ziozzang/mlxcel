// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Post-Projector Vision Feature Tap (`vision_tap`) across all hooked VLMs
//! (`MedGemma-2` 27L, `Muse-Glimmer-30B` 50L, `Inkling-2-Mini` 23L).
//!
//! Zero-cost fast path (`AtomicBool::load(Relaxed)`) when disabled. When enabled via
//! `POST /v1/special/vision_tap`, records the pooled post-projector visual feature
//! tensor (`token_count`, `hidden_dim`, `mean_l2_norm`, `token_dispersion_std`, and
//! mean unit feature vector) and computes exact pairwise cosine / L2 distances between
//! captured images — directly separating *vision-tower blindness* from *LLM text-prior
//! override* (Track 08 `VGI` causal attribution!).

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use mlxcel_core::{MlxArray, dtype};
use serde::{Deserialize, Serialize};

use super::rank2_adapter::BranchSite;

static VISION_TAP_ACTIVE: AtomicBool = AtomicBool::new(false);
static VISION_PREFILL_DUMP_ACTIVE: AtomicBool = AtomicBool::new(false);
static VISION_TAP_RING: OnceLock<Mutex<Vec<VisionCapture>>> = OnceLock::new();
static VISION_PREFILL_DUMP_PATH: OnceLock<Mutex<Option<String>>> = OnceLock::new();
const MAX_CAPTURES: usize = 24;

#[derive(Debug, Clone)]
struct VisionCapture {
    index: usize,
    arch: String,
    shape: Vec<i32>,
    token_count: usize,
    hidden_dim: usize,
    mean_l2_norm: f32,
    max_token_l2_norm: f32,
    min_token_l2_norm: f32,
    token_dispersion_std: f32,
    mean_vec: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VisionCaptureSummary {
    pub index: usize,
    pub arch: String,
    pub shape: Vec<i32>,
    pub token_count: usize,
    pub hidden_dim: usize,
    pub mean_l2_norm: f32,
    pub max_token_l2_norm: f32,
    pub min_token_l2_norm: f32,
    pub token_dispersion_std: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct VisionPairDistance {
    pub i: usize,
    pub j: usize,
    pub cosine_similarity: f32,
    pub cosine_distance: f32,
    pub l2_distance: f32,
    pub rel_l2_distance: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionTapControlRequest {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub dump_prefill_bin_path: Option<String>,
}

fn dump_path_slot() -> &'static Mutex<Option<String>> {
    VISION_PREFILL_DUMP_PATH.get_or_init(|| Mutex::new(None))
}

pub fn set_dump_prefill_bin_path(path: Option<String>) -> anyhow::Result<()> {
    let clean = match path.filter(|s| !s.trim().is_empty()) {
        Some(raw) => {
            let safe = super::validate_special_output_path(&raw)?;
            if let Some(parent) = safe.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::File::create(&safe)?;
            Some(safe.to_string_lossy().to_string())
        }
        None => None,
    };
    let active = clean.is_some();
    *dump_path_slot().lock().unwrap() = clean;
    VISION_PREFILL_DUMP_ACTIVE.store(active, Ordering::Release);
    Ok(())
}

#[inline]
pub fn is_prefill_dump_active() -> bool {
    VISION_PREFILL_DUMP_ACTIVE.load(Ordering::Relaxed)
}

#[cold]
pub fn record_branch_prefill(visit_idx: usize, site: BranchSite, branch: &MlxArray) {
    let shape = mlxcel_core::array_shape(branch);
    if shape.len() < 2 {
        return;
    }
    let h = *shape.last().unwrap_or(&0) as usize;
    if h == 0 {
        return;
    }
    let total_elems: usize = shape.iter().map(|&d| d.max(0) as usize).product();
    let seq_tokens = total_elems / h;
    if seq_tokens <= 1 {
        return;
    }
    let Some(path) = dump_path_slot().lock().unwrap().clone() else {
        return;
    };
    let flat = mlxcel_core::reshape(branch, &[seq_tokens as i32, h as i32]);
    let f32_arr = mlxcel_core::contiguous(&mlxcel_core::astype(&flat, dtype::FLOAT32), false);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    if raw.len() != seq_tokens * h * 4 {
        return;
    }
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let last_row = &vals[(seq_tokens - 1) * h..seq_tokens * h];
    let mut mean_acc = vec![0.0f64; h];
    for t in 0..seq_tokens {
        let r = &vals[t * h..(t + 1) * h];
        for (c, &v) in r.iter().enumerate() {
            mean_acc[c] += v as f64;
        }
    }
    let inv = 1.0 / (seq_tokens as f64);
    let mut buf = Vec::with_capacity(16 + 2 * h * 4);
    let site_id: u32 = match site {
        BranchSite::Attn => 0,
        BranchSite::Mlp => 1,
    };
    buf.extend_from_slice(&(visit_idx as u32).to_le_bytes());
    buf.extend_from_slice(&site_id.to_le_bytes());
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    buf.extend_from_slice(&(seq_tokens as u32).to_le_bytes());
    for &v in last_row {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &s in &mean_acc {
        buf.extend_from_slice(&((s * inv) as f32).to_le_bytes());
    }
    if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = fh.write_all(&buf);
    }
}

fn ring() -> &'static Mutex<Vec<VisionCapture>> {
    VISION_TAP_RING.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn set_enabled(enabled: bool) {
    VISION_TAP_ACTIVE.store(enabled, Ordering::Release);
}

pub fn is_enabled() -> bool {
    VISION_TAP_ACTIVE.load(Ordering::Relaxed)
}

pub fn clear() {
    ring().lock().unwrap().clear();
}

/// Fast-path hook called right after the VLM vision projector outputs LLM-space
/// visual embeddings (`[T, H]` or `[B, T, H]`). Costs 1 atomic load when inactive.
#[inline]
pub fn record_vision_projector_out(arch: &str, features: &MlxArray) {
    if !VISION_TAP_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    record_slow(arch, features);
}

#[cold]
fn record_slow(arch: &str, features: &MlxArray) {
    let shape = mlxcel_core::array_shape(features);
    if shape.len() < 2 {
        return;
    }
    let h = *shape.last().unwrap_or(&0) as usize;
    if h == 0 {
        return;
    }
    let total_elems: usize = shape.iter().map(|&d| d.max(0) as usize).product();
    let token_count = total_elems / h;
    if token_count == 0 {
        return;
    }

    let flat = mlxcel_core::reshape(features, &[token_count as i32, h as i32]);
    let f32_arr = mlxcel_core::contiguous(&mlxcel_core::astype(&flat, dtype::FLOAT32), false);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    if raw.len() != token_count * h * 4 {
        return;
    }
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut mean_vec = vec![0.0f64; h];
    let mut norm_sum = 0.0f64;
    let mut max_norm = 0.0f64;
    let mut min_norm = f64::INFINITY;
    for t in 0..token_count {
        let row = &vals[t * h..(t + 1) * h];
        let mut r2 = 0.0f64;
        for (c, &v) in row.iter().enumerate() {
            let vf = v as f64;
            mean_vec[c] += vf;
            r2 += vf * vf;
        }
        let rn = r2.sqrt();
        norm_sum += rn;
        if rn > max_norm {
            max_norm = rn;
        }
        if rn < min_norm {
            min_norm = rn;
        }
    }
    let inv_t = 1.0 / (token_count as f64);
    let mean_f32: Vec<f32> = mean_vec.iter().map(|&s| (s * inv_t) as f32).collect();
    let mean_l2 = (norm_sum * inv_t) as f32;
    let max_l2 = max_norm as f32;
    let min_l2 = if min_norm.is_finite() { min_norm as f32 } else { 0.0 };

    // Cross-token dispersion RMS distance from mean vector
    let mut disp_sum = 0.0f64;
    for t in 0..token_count {
        let row = &vals[t * h..(t + 1) * h];
        let mut d2 = 0.0f64;
        for (c, &v) in row.iter().enumerate() {
            let diff = (v - mean_f32[c]) as f64;
            d2 += diff * diff;
        }
        disp_sum += d2.sqrt();
    }
    let disp_std = (disp_sum * inv_t) as f32;

    let mut guard = ring().lock().unwrap();
    let next_idx = guard.last().map_or(0, |c| c.index + 1);
    if guard.len() >= MAX_CAPTURES {
        guard.remove(0);
    }
    guard.push(VisionCapture {
        index: next_idx,
        arch: arch.to_string(),
        shape,
        token_count,
        hidden_dim: h,
        mean_l2_norm: mean_l2,
        max_token_l2_norm: max_l2,
        min_token_l2_norm: min_l2,
        token_dispersion_std: disp_std,
        mean_vec: mean_f32,
    });
}

pub fn snapshot_json() -> serde_json::Value {
    let guard = ring().lock().unwrap();
    let captures: Vec<VisionCaptureSummary> = guard
        .iter()
        .map(|c| VisionCaptureSummary {
            index: c.index,
            arch: c.arch.clone(),
            shape: c.shape.clone(),
            token_count: c.token_count,
            hidden_dim: c.hidden_dim,
            mean_l2_norm: c.mean_l2_norm,
            max_token_l2_norm: c.max_token_l2_norm,
            min_token_l2_norm: c.min_token_l2_norm,
            token_dispersion_std: c.token_dispersion_std,
        })
        .collect();

    let mut pairwise = Vec::new();
    for a in 0..guard.len() {
        for b in (a + 1)..guard.len() {
            let va = &guard[a].mean_vec;
            let vb = &guard[b].mean_vec;
            if va.len() != vb.len() || va.is_empty() {
                continue;
            }
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut d2 = 0.0f64;
            for (&x, &y) in va.iter().zip(vb.iter()) {
                let xf = x as f64;
                let yf = y as f64;
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
                d2 += (xf - yf) * (xf - yf);
            }
            let denom = (na.sqrt() * nb.sqrt()).max(1e-9);
            let cos = (dot / denom).clamp(-1.0, 1.0) as f32;
            let l2 = d2.sqrt() as f32;
            let rel_l2 = (d2.sqrt() / (0.5 * (na.sqrt() + nb.sqrt())).max(1e-9)) as f32;
            pairwise.push(VisionPairDistance {
                i: guard[a].index,
                j: guard[b].index,
                cosine_similarity: cos,
                cosine_distance: 1.0 - cos,
                l2_distance: l2,
                rel_l2_distance: rel_l2,
            });
        }
    }

    serde_json::json!({
        "enabled": is_enabled(),
        "capture_count": captures.len(),
        "captures": captures,
        "pairwise_distances": pairwise,
    })
}
