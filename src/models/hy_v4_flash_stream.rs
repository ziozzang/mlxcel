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

//! Disk-offloaded Engram hash tables and zero-copy Metal-wired MoE expert
//! streaming for Tencent `Hy4-flash` (`model_type: "hy_v4_flash"`).
//!
//! Memory architecture on 192 GiB Unified Memory:
//! * **Engram N-gram hash tables (`118.02 GiB` across `[L1, L11, L21, L31]`):**
//!   Always disk-offloaded by default via `F_NOCACHE` positional `pread`
//!   (`0 GiB` resident RAM; `16 × 192 B = 3 KiB` read per token).
//! * **Routed `512`-Expert BF16 MoE (`276.75 GiB` across `L1..L41`):**
//!   Streamed on demand from `.safetensors` shards (`experts.gate_up_proj`
//!   split into `gate_proj` + `up_proj`, plus `experts.down_proj`) into a
//!   permanently Metal-wired Unified Memory slot arena with decayed-frequency
//!   eviction (`EVICTION_HALF_LIFE = 64.0`) and resident-first wide-prefill
//!   grouping.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mlxcel_core::host_memory::{AvailabilityGate, HostMemoryStatus, host_memory_status};
use mlxcel_core::utils::silu;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

use crate::models::deepseek_v41::stream::{MOE_RESIDENT_FRACTION_ENV, run_parallel_io};
use crate::models::qwen4_exp::stream::{
    EXPERT_ARENA_ENV, EXPERT_STREAM_ENV, StreamRequest, should_stream,
};
use crate::models::switch_layers::{SwitchLinear, prepare_gather_indices};

const SLOT_GRANULARITY: usize = 4;
const MIN_SLOTS: usize = 32;
const ARENA_HEADROOM_BYTES: u64 = 4 << 30;
const EVICTION_HALF_LIFE: f64 = 64.0;
const READ_THREADS: usize = 16;
const NONE: u32 = u32::MAX;

fn open_uncached(path: &Path) -> Result<File, String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` is a valid descriptor; `F_NOCACHE` takes an int flag.
        unsafe {
            libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
    }
    Ok(file)
}

#[cfg(unix)]
fn pread_exact(file: &File, dst: &mut [u8], offset: u64) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(dst, offset)
        .map_err(|e| format!("pread at offset {offset}: {e}"))
}

#[cfg(not(unix))]
fn pread_exact(file: &File, dst: &mut [u8], offset: u64) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};
    let mut clone = file
        .try_clone()
        .map_err(|e| format!("clone shard fd: {e}"))?;
    clone
        .seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek shard: {e}"))?;
    clone
        .read_exact(dst)
        .map_err(|e| format!("read shard: {e}"))
}

fn safe_shard_path(model_dir: &Path, shard: &str) -> Result<PathBuf, String> {
    let rel = Path::new(shard);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(format!(
            "safetensors shard {shard:?} escapes {}",
            model_dir.display()
        ));
    }
    Ok(model_dir.join(rel))
}

fn parse_safetensors_header(
    path: &Path,
) -> Result<(u64, serde_json::Map<String, Value>, u64), String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    let mut len_buf = [0_u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len {}: {e}", path.display()))?;
    let hlen = u64::from_le_bytes(len_buf);
    if hlen == 0 || hlen > 512 * 1024 * 1024 {
        return Err(format!(
            "{}: invalid safetensors header length {hlen}",
            path.display()
        ));
    }
    let data_start = 8_u64
        .checked_add(hlen)
        .filter(|&end| end <= file_len)
        .ok_or_else(|| format!("{}: header exceeds file size", path.display()))?;
    let mut hdr_bytes = vec![0_u8; hlen as usize];
    file.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let v: Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| format!("parse header {}: {e}", path.display()))?;
    let map = v
        .as_object()
        .ok_or_else(|| format!("{}: header is not a JSON object", path.display()))?
        .clone();
    Ok((data_start, map, file_len))
}

fn st_dtype_info(name: &str) -> Option<(i32, usize)> {
    Some(match name {
        "BF16" => (mlxcel_core::dtype::BFLOAT16, 2),
        "F16" => (mlxcel_core::dtype::FLOAT16, 2),
        "F32" => (mlxcel_core::dtype::FLOAT32, 4),
        _ => return None,
    })
}

pub(crate) fn is_engram_embed_key(key: &str) -> bool {
    let k = key.strip_prefix("language_model.").unwrap_or(key);
    k.contains(".engram_layer.multi_head_embedding.embedding.weight")
}

pub(crate) fn is_routed_expert_key(key: &str) -> bool {
    let k = key.strip_prefix("language_model.").unwrap_or(key);
    if !k.starts_with("model.layers.") {
        return false;
    }
    k.ends_with(".mlp.experts.gate_up_proj")
        || k.ends_with(".mlp.experts.down_proj")
        || k.contains(".mlp.switch_mlp.")
}

pub(crate) fn is_unused_aux_key(key: &str) -> bool {
    let k = key.strip_prefix("language_model.").unwrap_or(key);
    k.starts_with("visual.")
        || k.starts_with("model.dfly_layers.")
        || k.starts_with("model.mtp_layers.")
}

pub(crate) fn should_keep_checkpoint_key(
    key: &str,
    offload_engram: bool,
    stream_experts: bool,
) -> bool {
    if is_unused_aux_key(key) {
        return false;
    }
    if offload_engram && is_engram_embed_key(key) {
        return false;
    }
    if stream_experts && is_routed_expert_key(key) {
        return false;
    }
    true
}

/// Scan the checkpoint headers once and return `(total_bytes, engram_bytes, aux_bytes, expert_bytes)`.
pub(crate) fn scan_checkpoint_byte_breakdown(model_dir: &Path) -> Option<(u64, u64, u64, u64)> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let shards: Vec<String> = if index_path.exists() {
        let raw = std::fs::read_to_string(&index_path).ok()?;
        let val: Value = serde_json::from_str(&raw).ok()?;
        let map = val.get("weight_map")?.as_object()?;
        let mut s: Vec<String> = map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        s.sort();
        s.dedup();
        s
    } else if model_dir.join("model.safetensors").exists() {
        vec!["model.safetensors".to_string()]
    } else {
        return None;
    };

    let (mut tot, mut eng, mut aux, mut exp) = (0_u64, 0_u64, 0_u64, 0_u64);
    for shard in &shards {
        let path = safe_shard_path(model_dir, shard).ok()?;
        let (_, header, _) = parse_safetensors_header(&path).ok()?;
        for (k, info) in &header {
            if k == "__metadata__" {
                continue;
            }
            let offs = info.get("data_offsets")?.as_array()?;
            if offs.len() != 2 {
                continue;
            }
            let bytes = offs[1].as_u64()?.saturating_sub(offs[0].as_u64()?);
            tot = tot.saturating_add(bytes);
            if is_engram_embed_key(k) {
                eng = eng.saturating_add(bytes);
            } else if is_unused_aux_key(k) {
                aux = aux.saturating_add(bytes);
            } else if is_routed_expert_key(k) {
                exp = exp.saturating_add(bytes);
            }
        }
    }
    Some((tot, eng, aux, exp))
}

fn compute_arena_budget(
    status: Option<&HostMemoryStatus>,
    working_set: u64,
    non_expert_bytes: u64,
    total_expert_bytes: u64,
) -> u64 {
    let cap = if let Some(s) = status {
        s.usable_bytes().min(if working_set > 0 {
            working_set
        } else {
            u64::MAX
        })
    } else if working_set > 0 {
        working_set
    } else {
        total_expert_bytes / 2
    };
    let reserve = non_expert_bytes.saturating_add(ARENA_HEADROOM_BYTES);
    let budget = cap.saturating_sub(reserve);
    budget.min(total_expert_bytes)
}

fn slots_per_layer(
    arena_bytes: u64,
    moe_layers: usize,
    expert_bytes: u64,
    num_experts: usize,
    top_k: usize,
) -> usize {
    if moe_layers == 0 || expert_bytes == 0 {
        return num_experts;
    }
    let per_layer_bytes = arena_bytes / (moe_layers as u64);
    let raw = (per_layer_bytes / expert_bytes) as usize;
    let rounded = (raw / SLOT_GRANULARITY) * SLOT_GRANULARITY;
    let min_needed = MIN_SLOTS.max(top_k * 2).min(num_experts);
    rounded.max(min_needed).min(num_experts)
}

/// Memory-preflight hook for `execution::memory_estimate::resolve_weight_bytes`.
pub fn preflight_resident_bytes(model_dir: &Path) -> Option<u64> {
    let cfg_bytes = std::fs::read(model_dir.join("config.json")).ok()?;
    let cfg: Value = serde_json::from_slice(&cfg_bytes).ok()?;
    let top_mt = cfg.get("model_type").and_then(Value::as_str).unwrap_or("");
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let text_mt = text
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or(top_mt);
    if top_mt != "hy_v4_flash" && text_mt != "hy_v4_flash" && text_mt != "hy_v4_flash_text" {
        return None;
    }
    let layers = text.get("num_hidden_layers").and_then(Value::as_u64)? as usize;
    let num_experts = text.get("n_routed_experts").and_then(Value::as_u64)? as usize;
    let top_k = text
        .get("num_experts_per_tok")
        .and_then(Value::as_u64)
        .unwrap_or(16) as usize;
    let moe_layers = match text.get("mlp_layer_types").and_then(Value::as_array) {
        Some(arr) => arr.iter().filter(|v| v.as_str() == Some("sparse")).count(),
        None => layers.saturating_sub(1),
    };

    let (tot, eng, aux, exp) = scan_checkpoint_byte_breakdown(model_dir)?;
    let non_expert = tot
        .saturating_sub(eng)
        .saturating_sub(aux)
        .saturating_sub(exp);

    let request = StreamRequest::parse(std::env::var(EXPERT_STREAM_ENV).ok().as_deref()).ok()?;
    let frac_override = std::env::var(MOE_RESIDENT_FRACTION_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|&f| f > 0.0 && f <= 1.0);
    let effective_req = if frac_override.is_some() && request == StreamRequest::Auto {
        StreamRequest::On
    } else {
        request
    };

    let status = host_memory_status();
    let ws = {
        let w = mlxcel_core::get_wired_limit() as u64;
        if w > 0 {
            w
        } else {
            status.as_ref().map_or(0, |s| s.usable_bytes())
        }
    };

    // Engram tables are ALWAYS disk-offloaded by default.
    if effective_req != StreamRequest::Off && should_stream(effective_req, exp, ws) && moe_layers > 0
    {
        let per_exp = exp / ((moe_layers * num_experts).max(1) as u64);
        let arena = if let Some(frac) = frac_override {
            ((exp as f64) * frac) as u64
        } else if let Ok(raw) = std::env::var(EXPERT_ARENA_ENV) {
            raw.trim().parse::<u64>().ok()?
        } else {
            compute_arena_budget(status.as_ref(), ws, non_expert, exp)
        };
        let s = slots_per_layer(arena, moe_layers, per_exp, num_experts, top_k);
        let allocated = (moe_layers as u64) * (s as u64) * per_exp;
        return Some(non_expert.saturating_add(allocated));
    }

    Some(tot.saturating_sub(eng).saturating_sub(aux))
}

// ==============================================================================
// Default Disk-Offloaded Engram Table (`[N_rows, 96]` BF16/F16/F32)
// ==============================================================================
pub(crate) struct OffloadedHy4EngramTable {
    path: PathBuf,
    file: File,
    data_offset: u64,
    row_bytes: usize,
    rows: usize,
    cols: i32,
    dtype: i32,
}

impl OffloadedHy4EngramTable {
    pub(crate) fn open(model_dir: &Path, layer_idx: usize) -> Result<Self, String> {
        let tensor_name =
            format!("model.layers.{layer_idx}.engram_layer.multi_head_embedding.embedding.weight");
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_name = if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("read {}: {e}", index_path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
            let map = val
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("{}: missing weight_map", index_path.display()))?;
            map.get(&tensor_name)
                .or_else(|| map.get(&format!("language_model.{tensor_name}")))
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("missing {tensor_name} in weight_map"))?
        } else {
            "model.safetensors".to_string()
        };

        let path = safe_shard_path(model_dir, &shard_name)?;
        let (data_start, header, file_len) = parse_safetensors_header(&path)?;
        let info = header
            .get(&tensor_name)
            .or_else(|| header.get(&format!("language_model.{tensor_name}")))
            .ok_or_else(|| format!("{}: missing {tensor_name}", path.display()))?;
        let dtype_str = info
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{tensor_name}: missing dtype"))?;
        let (dtype, elem_bytes) = st_dtype_info(dtype_str)
            .ok_or_else(|| format!("{tensor_name}: unsupported dtype {dtype_str}"))?;
        let shape = info
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{tensor_name}: missing shape"))?;
        if shape.len() != 2 {
            return Err(format!("{tensor_name}: expected 2D shape, got {shape:?}"));
        }
        let rows = shape[0]
            .as_u64()
            .ok_or_else(|| format!("{tensor_name}: bad rows"))? as usize;
        let cols = shape[1]
            .as_i64()
            .and_then(|c| i32::try_from(c).ok())
            .filter(|&c| c > 0)
            .ok_or_else(|| format!("{tensor_name}: bad cols"))?;
        let row_bytes = (cols as usize) * elem_bytes;
        let offs = info
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{tensor_name}: missing data_offsets"))?;
        let start = offs[0]
            .as_u64()
            .ok_or_else(|| format!("{tensor_name}: bad start"))?;
        let end = offs[1]
            .as_u64()
            .ok_or_else(|| format!("{tensor_name}: bad end"))?;
        let expected = (rows as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| format!("{tensor_name}: size overflow"))?;
        if end.saturating_sub(start) != expected {
            return Err(format!("{tensor_name}: byte span mismatch"));
        }
        let data_offset = data_start
            .checked_add(start)
            .filter(|&off| off + expected <= file_len)
            .ok_or_else(|| format!("{tensor_name}: offset exceeds shard file"))?;
        let file = open_uncached(&path)?;
        Ok(Self {
            path,
            file,
            data_offset,
            row_bytes,
            rows,
            cols,
            dtype,
        })
    }

    /// Gather `indices` (`[B, L, H]` `INT32`) -> `[B, L, H, cols]` in table dtype via parallel `pread`.
    pub(crate) fn gather(&self, indices: &MlxArray) -> Result<UniquePtr<MlxArray>, String> {
        let idx_i32 = mlxcel_core::astype(indices, mlxcel_core::dtype::INT32);
        mlxcel_core::eval(&idx_i32);
        let shape = mlxcel_core::array_shape(&idx_i32);
        let raw = mlxcel_core::array_to_raw_bytes(&idx_i32);
        let flat: Vec<usize> = raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]).max(0) as usize)
            .collect();
        let count = flat.len();
        let mut out_shape = shape;
        out_shape.push(self.cols);
        if count == 0 {
            return Ok(mlxcel_core::zeros(&out_shape, self.dtype));
        }
        let mut offsets = Vec::with_capacity(count);
        for &r in &flat {
            if r >= self.rows {
                return Err(format!(
                    "{}: engram row {r} out of range {}",
                    self.path.display(),
                    self.rows
                ));
            }
            offsets.push(self.data_offset + (r as u64) * (self.row_bytes as u64));
        }

        let row_bytes = self.row_bytes;
        let mut buf = vec![0_u8; count * row_bytes];
        if count <= 4 {
            for (i, &off) in offsets.iter().enumerate() {
                pread_exact(&self.file, &mut buf[i * row_bytes..(i + 1) * row_bytes], off)?;
            }
        } else {
            let base_addr = buf.as_mut_ptr() as usize;
            let file_ptr = &self.file as *const File as usize;
            let offs_ptr = offsets.as_ptr() as usize;
            let err_slot: Mutex<Option<String>> = Mutex::new(None);
            let err_ptr = &err_slot as *const Mutex<Option<String>> as usize;
            run_parallel_io(count, READ_THREADS, move |start, end| {
                // SAFETY: `run_parallel_io` blocks until all workers finish, and `[start..end]`
                // partitions disjoint `row_bytes` slices of `buf`.
                unsafe {
                    let file = &*(file_ptr as *const File);
                    let offs = std::slice::from_raw_parts(offs_ptr as *const u64, count);
                    for idx in start..end {
                        let dst = std::slice::from_raw_parts_mut(
                            (base_addr + idx * row_bytes) as *mut u8,
                            row_bytes,
                        );
                        if let Err(e) = pread_exact(file, dst, offs[idx]) {
                            let mut g = (&*(err_ptr as *const Mutex<Option<String>>))
                                .lock()
                                .unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                }
            });
            if let Some(err) = err_slot.into_inner().unwrap() {
                return Err(err);
            }
        }
        Ok(mlxcel_core::from_bytes(&buf, &out_shape, self.dtype))
    }
}

// ==============================================================================
// Zero-Copy Metal-Wired 512-Expert BF16 MoE Streamer
// ==============================================================================
#[derive(Debug, Clone)]
pub(crate) struct Hy4ExpertPlane {
    pub(crate) suffix: &'static str, // "gate_proj.weight", "up_proj.weight", "down_proj.weight"
    pub(crate) file_idx: usize,
    pub(crate) base_offset: u64,
    pub(crate) expert_stride_bytes: u64,
    pub(crate) sub_offset_bytes: u64,
    pub(crate) row_bytes: usize,
    pub(crate) slot_shape: [i32; 2],
    pub(crate) slot_dtype: i32,
}

#[derive(Debug)]
pub(crate) struct Hy4ExpertSource {
    files: Vec<File>,
    /// `None` for dense layers (e.g. `L0`), `Some([gate, up, down])` for sparse MoE layers.
    layers: Vec<Option<[Hy4ExpertPlane; 3]>>,
    pub(crate) num_experts: usize,
}

#[derive(Debug, Default)]
pub(crate) struct Hy4StreamStats {
    pub(crate) windows: AtomicU64,
    pub(crate) hits: AtomicU64,
    pub(crate) misses: AtomicU64,
    pub(crate) bytes_read: AtomicU64,
    pub(crate) io_ns: AtomicU64,
    pub(crate) sync_ns: AtomicU64,
}

#[derive(Debug)]
pub(crate) struct Hy4ExpertStream {
    pub(crate) source: Hy4ExpertSource,
    /// Resident slot count per layer (`0` on dense layers).
    pub(crate) slots: Vec<usize>,
    pub(crate) stats: Hy4StreamStats,
}

fn parse_hy4_expert_tensor_key(key: &str) -> Option<(usize, &'static str)> {
    let k = key.strip_prefix("language_model.").unwrap_or(key);
    let rest = k.strip_prefix("model.layers.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    let layer: usize = layer_str.parse().ok()?;
    let kind = match tail {
        "mlp.experts.gate_up_proj" => "gate_up",
        "mlp.experts.down_proj" => "down",
        _ => return None,
    };
    Some((layer, kind))
}

impl Hy4ExpertSource {
    pub(crate) fn open(
        model_dir: &Path,
        mlp_is_moe: &[bool],
        num_experts: usize,
    ) -> Result<Self, String> {
        let num_layers = mlp_is_moe.len();
        let index_path = model_dir.join("model.safetensors.index.json");
        let expert_shards: Vec<String> = if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("{}: {e}", index_path.display()))?;
            let val: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("{}: {e}", index_path.display()))?;
            let map = val
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("{}: missing weight_map", index_path.display()))?;
            let mut s: Vec<String> = map
                .iter()
                .filter(|(k, _)| parse_hy4_expert_tensor_key(k).is_some())
                .filter_map(|(_, v)| v.as_str().map(str::to_string))
                .collect();
            s.sort();
            s.dedup();
            s
        } else if model_dir.join("model.safetensors").exists() {
            vec!["model.safetensors".to_string()]
        } else {
            return Err(format!(
                "{}: missing model.safetensors.index.json or model.safetensors",
                model_dir.display()
            ));
        };

        let mut files = Vec::with_capacity(expert_shards.len());
        struct RawEntry {
            file_idx: usize,
            offset: u64,
            dtype: i32,
            elem_bytes: usize,
            shape: [i32; 3],
        }
        let mut found: HashMap<(usize, &'static str), RawEntry> = HashMap::new();

        for (file_idx, shard_name) in expert_shards.iter().enumerate() {
            let path = safe_shard_path(model_dir, shard_name)?;
            let (data_start, header, file_len) = parse_safetensors_header(&path)?;
            for (key, info) in &header {
                if key == "__metadata__" {
                    continue;
                }
                let Some((layer, kind)) = parse_hy4_expert_tensor_key(key) else {
                    continue;
                };
                if layer >= num_layers || !mlp_is_moe[layer] {
                    continue;
                }
                let dtype_str = info
                    .get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("{key}: missing dtype"))?;
                let (dtype, elem_bytes) = st_dtype_info(dtype_str)
                    .ok_or_else(|| format!("{key}: unsupported dtype {dtype_str}"))?;
                let shape_v = info
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("{key}: missing shape"))?;
                if shape_v.len() != 3 {
                    return Err(format!("{key}: expected 3D shape, got {shape_v:?}"));
                }
                let s0 = shape_v[0].as_i64().unwrap_or(0) as i32;
                let s1 = shape_v[1].as_i64().unwrap_or(0) as i32;
                let s2 = shape_v[2].as_i64().unwrap_or(0) as i32;
                if s0 as usize != num_experts || s1 <= 0 || s2 <= 0 {
                    return Err(format!(
                        "{key}: invalid expert shape [{s0}, {s1}, {s2}] for {num_experts} experts"
                    ));
                }
                let offs = info
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("{key}: missing data_offsets"))?;
                let start = offs[0].as_u64().ok_or_else(|| format!("{key}: bad start"))?;
                let end = offs[1].as_u64().ok_or_else(|| format!("{key}: bad end"))?;
                let expected = (s0 as u64) * (s1 as u64) * (s2 as u64) * (elem_bytes as u64);
                if end.saturating_sub(start) != expected || data_start + end > file_len {
                    return Err(format!("{key}: invalid data_offsets"));
                }
                found.insert(
                    (layer, kind),
                    RawEntry {
                        file_idx,
                        offset: data_start + start,
                        dtype,
                        elem_bytes,
                        shape: [s0, s1, s2],
                    },
                );
            }
            files.push(open_uncached(&path)?);
        }

        let mut layers = Vec::with_capacity(num_layers);
        for (layer, &is_moe) in mlp_is_moe.iter().enumerate() {
            if !is_moe {
                layers.push(None);
                continue;
            }
            let gu = found
                .get(&(layer, "gate_up"))
                .ok_or_else(|| format!("layer {layer} missing mlp.experts.gate_up_proj"))?;
            let dn = found
                .get(&(layer, "down"))
                .ok_or_else(|| format!("layer {layer} missing mlp.experts.down_proj"))?;
            if gu.shape[1] % 2 != 0 {
                return Err(format!(
                    "layer {layer} gate_up_proj rows {} not even",
                    gu.shape[1]
                ));
            }
            let inter = gu.shape[1] / 2;
            let width = gu.shape[2];
            let gu_half_bytes = (inter as usize) * (width as usize) * gu.elem_bytes;
            let gu_stride = (gu_half_bytes * 2) as u64;
            let dn_bytes = (dn.shape[1] as usize) * (dn.shape[2] as usize) * dn.elem_bytes;

            let gate_plane = Hy4ExpertPlane {
                suffix: "gate_proj.weight",
                file_idx: gu.file_idx,
                base_offset: gu.offset,
                expert_stride_bytes: gu_stride,
                sub_offset_bytes: 0,
                row_bytes: gu_half_bytes,
                slot_shape: [inter, width],
                slot_dtype: gu.dtype,
            };
            let up_plane = Hy4ExpertPlane {
                suffix: "up_proj.weight",
                file_idx: gu.file_idx,
                base_offset: gu.offset,
                expert_stride_bytes: gu_stride,
                sub_offset_bytes: gu_half_bytes as u64,
                row_bytes: gu_half_bytes,
                slot_shape: [inter, width],
                slot_dtype: gu.dtype,
            };
            let down_plane = Hy4ExpertPlane {
                suffix: "down_proj.weight",
                file_idx: dn.file_idx,
                base_offset: dn.offset,
                expert_stride_bytes: dn_bytes as u64,
                sub_offset_bytes: 0,
                row_bytes: dn_bytes,
                slot_shape: [dn.shape[1], dn.shape[2]],
                slot_dtype: dn.dtype,
            };
            layers.push(Some([gate_plane, up_plane, down_plane]));
        }

        Ok(Self {
            files,
            layers,
            num_experts,
        })
    }

    pub(crate) fn expert_slot_bytes(&self, layer: usize) -> u64 {
        match &self.layers[layer] {
            Some(planes) => planes.iter().map(|p| p.row_bytes as u64).sum(),
            None => 0,
        }
    }

    pub(crate) fn total_expert_slot_bytes(&self) -> u64 {
        (0..self.layers.len())
            .map(|l| self.expert_slot_bytes(l) * (self.num_experts as u64))
            .sum()
    }

    /// Read one expert (`[gate, up, down]`) in 2 contiguous `pread` syscalls!
    pub(crate) fn read_expert(
        &self,
        layer: usize,
        expert: usize,
        dests: &mut [&mut [u8]; 3],
    ) -> Result<u64, String> {
        let planes = self.layers[layer]
            .as_ref()
            .ok_or_else(|| format!("layer {layer} is dense"))?;
        let ex = expert as u64;
        // `gate` and `up` sit back-to-back inside `experts.gate_up_proj[expert]`,
        // while `gate_dst` and `up_dst` are distinct `PlaneBuffer` allocations.
        let mut total = 0_u64;
        for (i, plane) in planes.iter().enumerate() {
            let off = plane.base_offset + ex * plane.expert_stride_bytes + plane.sub_offset_bytes;
            pread_exact(&self.files[plane.file_idx], dests[i], off)?;
            total += plane.row_bytes as u64;
        }
        Ok(total)
    }
}

impl Hy4ExpertStream {
    pub(crate) fn resolve(
        model_dir: &Path,
        mlp_is_moe: &[bool],
        num_experts: usize,
        top_k: usize,
    ) -> Result<Option<Arc<Self>>, String> {
        let moe_layers = mlp_is_moe.iter().filter(|&&m| m).count();
        if moe_layers == 0 || num_experts == 0 {
            return Ok(None);
        }
        let request =
            StreamRequest::parse(std::env::var(EXPERT_STREAM_ENV).ok().as_deref())?;
        if request == StreamRequest::Off {
            return Ok(None);
        }
        let frac_override = std::env::var(MOE_RESIDENT_FRACTION_ENV)
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|&f| f > 0.0 && f <= 1.0);
        let effective_req = if frac_override.is_some() && request == StreamRequest::Auto {
            StreamRequest::On
        } else {
            request
        };

        let breakdown = scan_checkpoint_byte_breakdown(model_dir);
        let status = host_memory_status();
        let working_set = {
            let w = mlxcel_core::get_wired_limit() as u64;
            if w > 0 {
                w
            } else {
                status.as_ref().map_or(0, |s| s.usable_bytes())
            }
        };
        let disk_exp = breakdown.map_or(0, |(_, _, _, e)| e);
        if disk_exp > 0 && !should_stream(effective_req, disk_exp, working_set) {
            return Ok(None);
        }

        let source = Hy4ExpertSource::open(model_dir, mlp_is_moe, num_experts)?;
        let expert_bytes = source.total_expert_slot_bytes();
        if !should_stream(effective_req, expert_bytes, working_set) {
            return Ok(None);
        }
        let non_expert = breakdown
            .map(|(tot, eng, aux, exp)| {
                tot.saturating_sub(eng)
                    .saturating_sub(aux)
                    .saturating_sub(exp)
            })
            .unwrap_or(16 << 30);

        let arena = if let Some(frac) = frac_override {
            ((expert_bytes as f64) * frac) as u64
        } else if let Ok(raw) = std::env::var(EXPERT_ARENA_ENV) {
            raw.trim()
                .parse::<u64>()
                .map_err(|e| format!("{EXPERT_ARENA_ENV}: bad byte count {raw:?}: {e}"))?
        } else {
            compute_arena_budget(status.as_ref(), working_set, non_expert, expert_bytes)
        };

        let gate = AvailabilityGate::new();
        let mut slots = Vec::with_capacity(mlp_is_moe.len());
        let mut sample_slots = 0_usize;
        for (layer, &is_moe) in mlp_is_moe.iter().enumerate() {
            if !is_moe {
                slots.push(0);
                continue;
            }
            let per_exp = source.expert_slot_bytes(layer);
            let wanted = slots_per_layer(arena, moe_layers, per_exp, num_experts, top_k);
            let floor = slots_per_layer(0, moe_layers, per_exp, num_experts, top_k);
            let granted = if gate.allows_step(wanted as u64 * per_exp) {
                wanted
            } else if gate.allows_step(floor as u64 * per_exp) {
                eprintln!(
                    "Hy4-flash expert arena: layer {layer} reduced to {floor} slots due to memory pressure."
                );
                floor
            } else {
                wanted
            };
            if sample_slots == 0 {
                sample_slots = granted;
            }
            slots.push(granted);
        }

        let total_arena_bytes: u64 = slots
            .iter()
            .enumerate()
            .map(|(l, &s)| (s as u64) * source.expert_slot_bytes(l))
            .sum();
        let total_slots: usize = slots.iter().sum();
        eprintln!(
            "Hy4-flash expert streaming on: arena {:.2} GiB ({total_slots} slots across {moe_layers} MoE layers, {sample_slots}/{num_experts} per layer) for {:.2} GiB of BF16 routed experts (Engram disk-offloaded).",
            total_arena_bytes as f64 / (1_u64 << 30) as f64,
            expert_bytes as f64 / (1_u64 << 30) as f64,
        );

        Ok(Some(Arc::new(Self {
            source,
            slots,
            stats: Hy4StreamStats::default(),
        })))
    }
}

// ==============================================================================
// Decayed-Frequency Slot Table + Metal-Wired PlaneBuffer
// ==============================================================================
struct WindowMapping {
    slots: Vec<u32>,
    misses: Vec<(u32, u32)>,
    hits: usize,
}

struct LayerSlots {
    expert_to_slot: Vec<u32>,
    slot_to_expert: Vec<u32>,
    last_touch: Vec<u64>,
    uses: Vec<(f64, u64)>,
    clock: u64,
}

impl LayerSlots {
    fn new(num_experts: usize, num_slots: usize) -> Self {
        Self {
            expert_to_slot: vec![NONE; num_experts],
            slot_to_expert: vec![NONE; num_slots],
            last_touch: vec![0; num_slots],
            uses: vec![(0.0, 0); num_experts],
            clock: 0,
        }
    }

    fn capacity(&self) -> usize {
        self.slot_to_expert.len()
    }

    fn is_resident(&self, expert: u32) -> bool {
        self.expert_to_slot
            .get(expert as usize)
            .is_some_and(|&s| s != NONE)
    }

    fn hotness(&self, expert: u32, decay: f64) -> f64 {
        let (count, then) = self.uses[expert as usize];
        count.max(1e-12).ln() + decay * (then as f64)
    }

    fn map_window(&mut self, experts: &[u32]) -> Option<WindowMapping> {
        self.clock += 1;
        let now = self.clock;
        let decay = std::f64::consts::LN_2 / EVICTION_HALF_LIFE;

        let mut distinct = experts.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() > self.capacity() {
            return None;
        }

        for &e in &distinct {
            let (count, then) = self.uses[e as usize];
            let updated = if count == 0.0 {
                1.0
            } else {
                count * (-decay * ((now - then) as f64)).exp() + 1.0
            };
            self.uses[e as usize] = (updated, now);
        }

        let mut hits = 0;
        for &e in &distinct {
            let slot = self.expert_to_slot[e as usize];
            if slot != NONE {
                self.last_touch[slot as usize] = now;
                hits += 1;
            }
        }

        let mut misses = Vec::new();
        for &e in &distinct {
            if self.expert_to_slot[e as usize] != NONE {
                continue;
            }
            let victim = self.pick_victim(now, decay);
            let prev = self.slot_to_expert[victim];
            if prev != NONE {
                self.expert_to_slot[prev as usize] = NONE;
            }
            self.slot_to_expert[victim] = e;
            self.expert_to_slot[e as usize] = victim as u32;
            self.last_touch[victim] = now;
            misses.push((e, victim as u32));
        }

        let slots = experts
            .iter()
            .map(|&e| self.expert_to_slot[e as usize])
            .collect();
        Some(WindowMapping {
            slots,
            misses,
            hits,
        })
    }

    fn pick_victim(&self, protected_stamp: u64, decay: f64) -> usize {
        if let Some((slot, _)) = self
            .slot_to_expert
            .iter()
            .enumerate()
            .find(|&(_, &e)| e == NONE)
        {
            return slot;
        }
        self.slot_to_expert
            .iter()
            .enumerate()
            .filter(|&(slot, _)| self.last_touch[slot] != protected_stamp)
            .min_by(|&(s_a, &e_a), &(s_b, &e_b)| {
                let h_a = self.hotness(e_a, decay);
                let h_b = self.hotness(e_b, decay);
                h_a.total_cmp(&h_b)
                    .then_with(|| self.last_touch[s_a].cmp(&self.last_touch[s_b]))
            })
            .map(|(slot, _)| slot)
            .expect("distinct window fits capacity")
    }
}

struct PlaneBuffer {
    ptr: *mut u8,
    active_bytes: usize,
    row_bytes: usize,
    _backing: UniquePtr<MlxArray>,
}

unsafe impl Send for PlaneBuffer {}
unsafe impl Sync for PlaneBuffer {}

impl PlaneBuffer {
    fn new_wired(
        slots: usize,
        slot_shape: [i32; 2],
        slot_dtype: i32,
        row_bytes: usize,
    ) -> Result<(Self, UniquePtr<MlxArray>), String> {
        let active_bytes = slots
            .checked_mul(row_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| "Hy4 expert arena plane size overflow or zero".to_string())?;
        let shape = [slots as i32, slot_shape[0], slot_shape[1]];
        let backing = mlxcel_core::contiguous(&mlxcel_core::zeros(&shape, slot_dtype), false);
        mlxcel_core::eval(&backing);
        let corner = mlxcel_core::slice(&backing, &[0, 0, 0], &[1, 1, 1]);
        let touch = mlxcel_core::sum_axis(
            &mlxcel_core::astype(&corner, mlxcel_core::dtype::FLOAT32),
            0,
            false,
        );
        mlxcel_core::eval(&touch);

        let nbytes = mlxcel_core::array_nbytes(&backing);
        if nbytes != active_bytes {
            return Err(format!(
                "Hy4 wired arena plane byte mismatch: expected {active_bytes}, got {nbytes}"
            ));
        }
        let addr = mlxcel_core::array_data_address(&backing);
        if addr == 0 {
            return Err("Hy4 wired arena plane returned null data address".to_string());
        }
        let view = mlxcel_core::copy(&backing);
        Ok((
            Self {
                ptr: addr as *mut u8,
                active_bytes,
                row_bytes,
                _backing: backing,
            },
            view,
        ))
    }

    #[allow(clippy::mut_from_ref)]
    fn slot_mut(&self, slot: u32) -> &mut [u8] {
        let start = slot as usize * self.row_bytes;
        assert!(start + self.row_bytes <= self.active_bytes);
        // SAFETY: concurrent reader threads write disjoint slots under the layer lock
        // after draining any pending GPU command reading this arena.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), self.row_bytes) }
    }
}

struct LayerState {
    slots: LayerSlots,
    pending: Option<UniquePtr<MlxArray>>,
}

impl LayerState {
    fn remember(&mut self, output: &MlxArray) {
        if let Some(prev) = self.pending.take() {
            mlxcel_core::eval(&prev);
        }
        self.pending = Some(mlxcel_core::array_handle_clone(output));
    }
}

pub(crate) struct Hy4SwitchProjections {
    pub(crate) gate_proj: SwitchLinear,
    pub(crate) up_proj: SwitchLinear,
    pub(crate) down_proj: SwitchLinear,
    pub(crate) swiglu_limit: Option<f32>,
}

impl Hy4SwitchProjections {
    /// Clamped SwiGLU on routed experts (`gate <= limit`, `|up| <= limit`), NO FP8 fakequant.
    pub(crate) fn activate(&self, gate: &MlxArray, up: &MlxArray) -> UniquePtr<MlxArray> {
        let (g, u) = match self.swiglu_limit {
            Some(limit) if limit > 0.0 => {
                let dt = mlxcel_core::array_dtype(gate);
                let high = mlxcel_core::full_f32(&[1], limit, dt);
                let low = mlxcel_core::full_f32(&[1], -limit, dt);
                (
                    mlxcel_core::minimum(gate, &high),
                    mlxcel_core::clip(up, &low, &high),
                )
            }
            _ => (mlxcel_core::copy(gate), mlxcel_core::copy(up)),
        };
        mlxcel_core::multiply(&silu(&g), &u)
    }

    pub(crate) fn forward_resident(
        &self,
        x_2d: &MlxArray,
        indices: &MlxArray,
        weights_f32: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let out_dtype = mlxcel_core::array_dtype(x_2d);
        let inputs = mlxcel_core::expand_dims_multi(x_2d, &[-3, -2]);
        let gather = prepare_gather_indices(&inputs, indices);
        let gate =
            self.gate_proj
                .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let up = self
            .up_proj
            .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let act = self.activate(&gate, &up);
        let routed = self
            .down_proj
            .forward_indexed(&act, None, &gather.rhs, false);
        let routed = mlxcel_core::squeeze_axis(&routed, -2);
        let w = mlxcel_core::expand_dims(weights_f32, -1);
        let weighted = mlxcel_core::multiply(
            &mlxcel_core::astype(&routed, mlxcel_core::dtype::FLOAT32),
            &w,
        );
        mlxcel_core::astype(&mlxcel_core::sum_axis(&weighted, -2, false), out_dtype)
    }
}

pub(crate) struct Hy4LayerStream {
    layer: usize,
    stream: Arc<Hy4ExpertStream>,
    state: Mutex<LayerState>,
    buffers: [PlaneBuffer; 3],
}

impl Hy4LayerStream {
    pub(crate) fn new(
        stream: Arc<Hy4ExpertStream>,
        layer: usize,
        experts_prefix: &str,
    ) -> Result<(Self, WeightMap), String> {
        let num_slots = stream.slots[layer];
        let planes = stream.source.layers[layer]
            .as_ref()
            .ok_or_else(|| format!("layer {layer} has no MoE planes"))?;
        let mut weights = WeightMap::new();
        let (b0, a0) = PlaneBuffer::new_wired(
            num_slots,
            planes[0].slot_shape,
            planes[0].slot_dtype,
            planes[0].row_bytes,
        )?;
        weights.insert(format!("{experts_prefix}.{}", planes[0].suffix), a0);
        let (b1, a1) = PlaneBuffer::new_wired(
            num_slots,
            planes[1].slot_shape,
            planes[1].slot_dtype,
            planes[1].row_bytes,
        )?;
        weights.insert(format!("{experts_prefix}.{}", planes[1].suffix), a1);
        let (b2, a2) = PlaneBuffer::new_wired(
            num_slots,
            planes[2].slot_shape,
            planes[2].slot_dtype,
            planes[2].row_bytes,
        )?;
        weights.insert(format!("{experts_prefix}.{}", planes[2].suffix), a2);

        let num_experts = stream.source.num_experts;
        let this = Self {
            layer,
            stream,
            state: Mutex::new(LayerState {
                slots: LayerSlots::new(num_experts, num_slots),
                pending: None,
            }),
            buffers: [b0, b1, b2],
        };
        Ok((this, weights))
    }

    fn run_routed_chunk(
        &self,
        projs: &Hy4SwitchProjections,
        x_2d: &MlxArray,
        slot_indices: &MlxArray,
        weights_f32: &MlxArray,
        reduce_topk: bool,
    ) -> UniquePtr<MlxArray> {
        let inputs = mlxcel_core::expand_dims_multi(x_2d, &[-3, -2]);
        let gather = prepare_gather_indices(&inputs, slot_indices);
        let gate =
            projs
                .gate_proj
                .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let up =
            projs
                .up_proj
                .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let act = projs.activate(&gate, &up);
        let routed = projs
            .down_proj
            .forward_indexed(&act, None, &gather.rhs, false);
        let routed = mlxcel_core::squeeze_axis(&routed, -2);
        let routed_f32 = mlxcel_core::astype(&routed, mlxcel_core::dtype::FLOAT32);
        let weighted =
            mlxcel_core::multiply(&routed_f32, &mlxcel_core::expand_dims(weights_f32, -1));
        if reduce_topk {
            mlxcel_core::sum_axis(&weighted, -2, false)
        } else {
            mlxcel_core::squeeze_axis(&weighted, -2)
        }
    }

    pub(crate) fn forward(
        &self,
        projs: &Hy4SwitchProjections,
        x_2d: &MlxArray,
        indices: &MlxArray,
        weights_f32: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let out_dtype = mlxcel_core::array_dtype(x_2d);
        let stats = &self.stream.stats;
        let sync_t0 = Instant::now();
        let topk_u32 = mlxcel_core::astype(indices, mlxcel_core::dtype::UINT32);
        mlxcel_core::eval(&topk_u32);
        stats
            .sync_ns
            .fetch_add(sync_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let ids: Vec<u32> = mlxcel_core::array_to_raw_bytes(&topk_u32)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let shape = mlxcel_core::array_shape(&topk_u32);
        let (rows, k) = (shape[0] as usize, shape[1] as usize);
        let dim = *mlxcel_core::array_shape(x_2d).last().expect("x_2d dim");
        if rows == 0 || k == 0 {
            return mlxcel_core::zeros(&[rows as i32, dim], out_dtype);
        }

        let mut state = self.state.lock().expect("Hy4 expert arena lock poisoned");

        if let Some(mapping) = state.slots.map_window(&ids) {
            stats.windows.fetch_add(1, Ordering::Relaxed);
            stats.hits.fetch_add(mapping.hits as u64, Ordering::Relaxed);
            stats
                .misses
                .fetch_add(mapping.misses.len() as u64, Ordering::Relaxed);
            if !mapping.misses.is_empty() {
                if let Some(pending) = state.pending.take() {
                    mlxcel_core::eval(&pending);
                }
                self.fill(&mapping.misses);
            }
            let slot_bytes: Vec<u8> = mapping
                .slots
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let slot_indices = mlxcel_core::from_bytes(
                &slot_bytes,
                &[rows as i32, k as i32],
                mlxcel_core::dtype::UINT32,
            );
            let out_f32 = self.run_routed_chunk(projs, x_2d, &slot_indices, weights_f32, true);
            let out = mlxcel_core::astype(&out_f32, out_dtype);
            state.remember(&out);
            return out;
        }

        // Resident-first expert-group schedule for wide prefill batches.
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let capacity = state.slots.capacity();
        let mut hit_experts = Vec::new();
        let mut miss_experts = Vec::new();
        for e in distinct {
            if state.slots.is_resident(e) {
                hit_experts.push(e);
            } else {
                miss_experts.push(e);
            }
        }
        let mut groups: Vec<Vec<u32>> = Vec::new();
        for chunk in hit_experts.chunks(capacity) {
            groups.push(chunk.to_vec());
        }
        for chunk in miss_experts.chunks(capacity) {
            groups.push(chunk.to_vec());
        }

        let flat_weights_1d = mlxcel_core::reshape(weights_f32, &[(rows * k) as i32]);
        let mut route_pieces: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(groups.len());
        let mut route_positions: Vec<usize> = Vec::with_capacity(ids.len());

        for group in &groups {
            let group_set: HashSet<u32> = group.iter().copied().collect();
            let mut pos_list = Vec::new();
            let mut token_rows = Vec::new();
            let mut group_eids = Vec::new();
            for (pos, &eid) in ids.iter().enumerate() {
                if group_set.contains(&eid) {
                    pos_list.push(pos);
                    token_rows.push((pos / k) as i32);
                    group_eids.push(eid);
                }
            }
            if pos_list.is_empty() {
                continue;
            }
            let mapping = state
                .slots
                .map_window(&group_eids)
                .expect("group <= capacity");
            stats.windows.fetch_add(1, Ordering::Relaxed);
            stats.hits.fetch_add(mapping.hits as u64, Ordering::Relaxed);
            stats
                .misses
                .fetch_add(mapping.misses.len() as u64, Ordering::Relaxed);
            if !mapping.misses.is_empty() {
                if let Some(pending) = state.pending.take() {
                    mlxcel_core::eval(&pending);
                }
                self.fill(&mapping.misses);
            }

            let m = pos_list.len() as i32;
            let rows_arr = mlxcel_core::from_slice_i32(&token_rows, &[m]);
            let pos_i32: Vec<i32> = pos_list.iter().map(|&p| p as i32).collect();
            let pos_arr = mlxcel_core::from_slice_i32(&pos_i32, &[m]);

            let x_piece = mlxcel_core::take(x_2d, &rows_arr, 0);
            let w_piece_1d = mlxcel_core::take(&flat_weights_1d, &pos_arr, 0);
            let w_piece = mlxcel_core::reshape(&w_piece_1d, &[m, 1]);
            let slot_bytes: Vec<u8> = mapping
                .slots
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let slot_indices =
                mlxcel_core::from_bytes(&slot_bytes, &[m, 1], mlxcel_core::dtype::UINT32);

            let piece = self.run_routed_chunk(projs, &x_piece, &slot_indices, &w_piece, false);
            mlxcel_core::eval(&piece);
            route_pieces.push(piece);
            route_positions.extend(pos_list);
        }

        let refs: Vec<&MlxArray> = route_pieces
            .iter()
            .map(|p| p.as_ref().expect("live piece"))
            .collect();
        let all_routes = mlxcel_core::concatenate_many(&refs, 0);
        let mut inv_perm = vec![0_i32; ids.len()];
        for (cat_idx, &orig_pos) in route_positions.iter().enumerate() {
            inv_perm[orig_pos] = cat_idx as i32;
        }
        let inv_arr = mlxcel_core::from_slice_i32(&inv_perm, &[ids.len() as i32]);
        let restored = mlxcel_core::take(&all_routes, &inv_arr, 0);
        let restored_3d = mlxcel_core::reshape(&restored, &[rows as i32, k as i32, dim]);
        let out_f32 = mlxcel_core::sum_axis(&restored_3d, -2, false);
        let out = mlxcel_core::astype(&out_f32, out_dtype);
        state.remember(&out);
        out
    }

    fn fill(&self, misses: &[(u32, u32)]) {
        let t0 = Instant::now();
        let (buffers, source, layer) = (&self.buffers, &self.stream.source, self.layer);
        let bytes = AtomicU64::new(0);
        run_parallel_io(misses.len(), READ_THREADS, |start, end| {
            let mut sum = 0_u64;
            for &(expert, slot) in &misses[start..end] {
                let mut dests: [&mut [u8]; 3] = [
                    buffers[0].slot_mut(slot),
                    buffers[1].slot_mut(slot),
                    buffers[2].slot_mut(slot),
                ];
                sum += source
                    .read_expert(layer, expert as usize, &mut dests)
                    .unwrap_or_else(|err| {
                        panic!(
                            "Hy4-flash expert stream read failed (layer {layer}, expert {expert}): {err}"
                        )
                    });
            }
            bytes.fetch_add(sum, Ordering::Relaxed);
        });
        self.stream
            .stats
            .bytes_read
            .fetch_add(bytes.into_inner(), Ordering::Relaxed);
        self.stream
            .stats
            .io_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

impl Drop for Hy4LayerStream {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
        if let Some(pending) = state.pending.take() {
            mlxcel_core::eval(&pending);
        }
    }
}
