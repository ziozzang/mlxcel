// Copyright 2025-2026 Lablup Inc. / Special Qwen4 Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Dynamic `SPLE v1` `.ple` overlay loader, multi-overlay mingling, and
//! zero-overhead row patching for Qwen4-Exp PLE lookups.
//!
//! Binary format (`SPLE v1`):
//! - 16-byte header: `magic ("SPLE")`, `version: u32 (1)`, `row_bytes: u32 (256)`, `count: u32`
//! - `count` records of `(row_id: u32, 128 × u16 raw BF16 values)`

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr};

/// In-memory merged PLE overlay table (supports mingling multiple `.ple` files).
#[derive(Debug, Clone)]
pub struct PleOverlayTable {
    pub row_width: usize,
    pub rows: HashMap<i64, Vec<f32>>,
    pub source_count: usize,
}

impl PleOverlayTable {
    /// Load and mingle one or more `SPLE v1` `.ple` overlay files in order.
    /// When multiple overlays modify the same `row_id`, later files take precedence,
    /// enabling composable knowledge layering and selective unlearning deltas.
    pub fn load_mingled(paths: &[PathBuf]) -> Result<Arc<Self>> {
        let mut rows: HashMap<i64, Vec<f32>> = HashMap::new();
        let mut row_width: usize = 128;

        for path in paths {
            let bytes = std::fs::read(path)
                .with_context(|| format!("failed to read PLE overlay {}", path.display()))?;
            if bytes.len() < 16 {
                bail!("PLE overlay {} is too short (< 16 bytes)", path.display());
            }
            if &bytes[0..4] != b"SPLE" {
                bail!("PLE overlay {} has invalid magic (expected SPLE)", path.display());
            }
            let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            let row_bytes = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            if version != 1 {
                bail!(
                    "PLE overlay {} has unsupported version {version} (expected 1)",
                    path.display()
                );
            }
            if row_bytes == 0 || !row_bytes.is_multiple_of(2) || row_bytes > 65536 {
                bail!(
                    "PLE overlay {} has invalid row_bytes {row_bytes}",
                    path.display()
                );
            }
            let width = row_bytes / 2;
            row_width = width;
            let record_len = 4 + row_bytes;
            let expected_len = 16 + count * record_len;
            if bytes.len() < expected_len {
                bail!(
                    "PLE overlay {} truncated: got {} bytes, expected >= {expected_len}",
                    path.display(),
                    bytes.len()
                );
            }
            for i in 0..count {
                let off = 16 + i * record_len;
                let row_id = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as i64;
                let mut vec = Vec::with_capacity(width);
                let data = &bytes[off + 4..off + 4 + row_bytes];
                for chunk in data.chunks_exact(2) {
                    let bf16_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    vec.push(f32::from_bits((bf16_bits as u32) << 16));
                }
                rows.insert(row_id, vec);
            }
        }

        Ok(Arc::new(Self {
            row_width,
            rows,
            source_count: paths.len(),
        }))
    }
}

/// Apply the thread-local active profile's mingled `.ple` overlay to the
/// gathered `base_rows` (`[ids.len(), row_width]`).
///
/// Fast paths:
/// - No active profile or no PLE overlay -> returns `base_rows` untouched (0 ops).
/// - Zero row_id hits in `ids` -> returns `base_rows` untouched (0 GPU ops).
pub fn apply_active_ple_overlay(ids: &[i64], base_rows: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    if let Some(overridden) = super::ple_trainer::apply_training_ple_override(ids, &base_rows) {
        return overridden;
    }
    let Some(profile) = super::current_profile() else {
        return base_rows;
    };
    let Some(overlay) = profile.ple_overlay.as_ref() else {
        return base_rows;
    };
    if overlay.rows.is_empty() || ids.is_empty() {
        return base_rows;
    }

    let n = ids.len();
    let mut hit_indices: Vec<usize> = Vec::new();
    let mut hit_data: Vec<f32> = Vec::new();
    for (pos, id) in ids.iter().enumerate() {
        if let Some(vals) = overlay.rows.get(id) {
            hit_indices.push(pos);
            hit_data.extend_from_slice(vals);
        }
    }
    if hit_indices.is_empty() {
        return base_rows;
    }

    let m = hit_indices.len();
    let width = overlay.row_width as i32;
    let base_dtype = mlxcel_core::array_dtype(&base_rows);
    let patch_f32 = mlxcel_core::from_slice_f32(&hit_data, &[m as i32, width]);
    let patch = mlxcel_core::astype(&patch_f32, base_dtype);
    let combined = mlxcel_core::concatenate(&base_rows, &patch, 0);

    let mut order: Vec<i32> = (0..n as i32).collect();
    for (k, &pos) in hit_indices.iter().enumerate() {
        order[pos] = (n + k) as i32;
    }
    let order_arr = mlxcel_core::from_slice_i32(&order, &[n as i32]);
    mlxcel_core::take(&combined, &order_arr, 0)
}
