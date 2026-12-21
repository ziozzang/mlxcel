// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Native in-server, zero-restart, zero-duplicate-RAM Qwen4 N-gram PLE trainer.
//!
//! Runs directly on the `BatchScheduler` worker thread, sharing the **already-loaded**
//! `Qwen4ExpModel` in Unified Memory and using MLX's native C++ reverse-mode VJP
//! (`mlxcel_core::value_and_grad_1`) to optimize ONLY the tiny subset of hashed
//! N-gram PLE embedding rows (`K × 128`, typically `5–32 KiB`) while keeping all
//! 35B quantized model weights 100% frozen.
//!
//! Time-sliced execution:
//! - Runs **one AdamW step (~200 ms) per scheduler idle tick** so foreground
//!   inference requests are always served with priority while training progresses
//!   in the background.
//! - On completion, atomically writes an `SPLE v1` binary `.ple` overlay and
//!   triggers automatic hot-mount/mingling into `SpecialRegistry` with zero restart.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::qwen4_exp::Qwen4ExpModel;
use crate::tokenizer::MlxcelTokenizer;

use super::finetune::{FinetuneProgress, FinetuneRequest, LrSchedule, MonitorMetric};

thread_local! {
    static AUTOGRAD_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TRAIN_PLE_OVERRIDE: Cell<Option<(*const MlxArray, *const HashMap<i64, usize>)>> =
        const { Cell::new(None) };
}

/// Returns `true` while the current thread is tracing a reverse-mode MLX VJP
/// pass inside the in-server trainer. Custom fused Metal kernels without MLX VJP
/// registrations check this flag and fall back to their differentiable pure-MLX
/// implementations (zero overhead during normal inference).
#[inline]
pub fn is_autograd_active() -> bool {
    AUTOGRAD_ACTIVE.with(Cell::get)
}

pub(crate) struct AutogradGuard {
    prev_autograd: bool,
    prev_profile: Option<std::sync::Arc<super::ResolvedProfile>>,
}

impl AutogradGuard {
    pub(crate) fn enter() -> Self {
        let prev_autograd = AUTOGRAD_ACTIVE.with(|c| {
            let old = c.get();
            c.set(true);
            old
        });
        let prev_profile = super::current_profile();
        super::set_active_profile(None);
        Self {
            prev_autograd,
            prev_profile,
        }
    }
}

impl Drop for AutogradGuard {
    fn drop(&mut self) {
        AUTOGRAD_ACTIVE.with(|c| c.set(self.prev_autograd));
        super::set_active_profile(self.prev_profile.take());
    }
}

pub(crate) struct TrainOverrideGuard;

impl TrainOverrideGuard {
    pub(crate) unsafe fn enter(traced_rows: &MlxArray, row_map: &HashMap<i64, usize>) -> Self {
        TRAIN_PLE_OVERRIDE.with(|c| {
            c.set(Some((
                traced_rows as *const MlxArray,
                row_map as *const HashMap<i64, usize>,
            )));
        });
        Self
    }
}

impl Drop for TrainOverrideGuard {
    fn drop(&mut self) {
        TRAIN_PLE_OVERRIDE.with(|c| c.set(None));
    }
}

#[inline]
pub fn is_training_override_active() -> bool {
    TRAIN_PLE_OVERRIDE.with(|c| c.get().is_some())
}

/// Differentiable PLE row-override hook invoked inside `apply_active_ple_overlay`.
///
/// When a native PLE training VJP trace is active on the current thread, gathers
/// any trainable `row_id`s from the traced `[K, row_width]` primal tensor using
/// `concatenate + take` so MLX's native `Take::vjp` scatter-adds gradients cleanly
/// back into every touched row slot.
pub fn apply_training_ple_override(
    ids: &[i64],
    base_rows: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    let (traced_ptr, map_ptr) = TRAIN_PLE_OVERRIDE.with(Cell::get)?;
    if ids.is_empty() {
        return None;
    }
    // SAFETY: Pointers remain valid for the duration of `TrainOverrideGuard`
    // inside `value_and_grad_1`'s synchronous callback on the same thread.
    let traced_rows = unsafe { &*traced_ptr };
    let row_map = unsafe { &*map_ptr };

    let n = ids.len();
    let mut any_hit = false;
    let mut order: Vec<i32> = Vec::with_capacity(n);
    for (pos, id) in ids.iter().enumerate() {
        if let Some(&slot) = row_map.get(id) {
            order.push((n + slot) as i32);
            any_hit = true;
        } else {
            order.push(pos as i32);
        }
    }
    if !any_hit {
        return None;
    }

    let base_dtype = mlxcel_core::array_dtype(base_rows);
    let traced_cast = mlxcel_core::astype(traced_rows, base_dtype);
    let combined = mlxcel_core::concatenate(base_rows, &traced_cast, 0);
    let order_arr = mlxcel_core::from_slice_i32(&order, &[n as i32]);
    Some(mlxcel_core::take(&combined, &order_arr, 0))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExampleMode {
    #[default]
    Learn,
    Unlearn,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    #[default]
    Train,
    Val,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Unified dataset example supporting:
/// - `mode: "learn"` (default): `prompt` + `answer`, or OpenAI `messages`
/// - `mode: "unlearn"`: `prompt` + `forget` (bounded-margin suppression) with optional `replace_with` (contrastive replacement/fact update)
/// - per-example `weight`, `split` (`train` | `val`), `forget_margin`, `forget_weight`
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PleExampleInput {
    #[serde(default)]
    pub mode: Option<ExampleMode>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub answer: Option<String>,
    #[serde(default, alias = "forget_answer", alias = "negative")]
    pub forget: Option<String>,
    #[serde(default, alias = "retain_answer", alias = "replacement")]
    pub replace_with: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<ChatMessage>>,
    #[serde(default)]
    pub weight: Option<f32>,
    #[serde(default)]
    pub forget_margin: Option<f32>,
    #[serde(default)]
    pub forget_weight: Option<f32>,
    #[serde(default)]
    pub split: Option<DatasetSplit>,
}

/// Parsed native PLE dataset ready to be prepared on the scheduler thread.
#[derive(Debug, Clone)]
pub struct PleDatasetSpec {
    pub train: Vec<PleExampleInput>,
    pub val: Vec<PleExampleInput>,
    pub erase_phrases: Vec<String>,
    pub source_summary: String,
}

#[derive(Debug, Clone)]
enum PreparedKind {
    Learn {
        tokens: Vec<i32>,
        answer_start: usize,
    },
    Unlearn {
        forget_tokens: Vec<i32>,
        forget_start: usize,
        replace: Option<(Vec<i32>, usize)>,
        forget_margin: f32,
        forget_weight: f32,
    },
}

#[derive(Debug, Clone)]
struct PreparedExample {
    kind: PreparedKind,
    weight: f32,
}

/// Resolved stopping criteria and mini-batch / LR schedule configuration.
#[derive(Debug, Clone)]
struct ResolvedTrainConfig {
    no_think: bool,
    raw_mode: bool,
    l2_reg: f32,
    target_loss: Option<f32>,
    target_loss_ratio: Option<f32>,
    loss_delta_threshold: Option<f32>,
    patience: usize,
    min_steps: usize,
    max_steps: usize,
    grad_clip_norm: f32,
    monitor: MonitorMetric,
    forget_margin: f32,
    forget_weight: f32,
    grad_accum_steps: usize,
    lr_schedule: LrSchedule,
    lr_max: f64,
    lr_min: f64,
    warmup_steps: usize,
    shuffle: bool,
}

impl ResolvedTrainConfig {
    fn from_request(req: &FinetuneRequest) -> Self {
        let td = &req.training_data;
        let crit = req.criteria.as_ref();
        let batch = req.batch.as_ref();

        let td_f32 = |key: &str| td.get(key).and_then(|v| v.as_f64()).map(|v| v as f32);
        let td_usize = |key: &str| td.get(key).and_then(|v| v.as_u64()).map(|v| v as usize);

        let no_think = td.get("no_think").and_then(|v| v.as_bool()).unwrap_or(true);
        let raw_mode = td.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
        let l2_reg = td_f32("l2_reg").unwrap_or(1e-4).max(0.0);

        let target_loss_ratio = crit
            .and_then(|c| c.target_loss_ratio)
            .or_else(|| td_f32("target_loss_ratio"))
            .filter(|v| v.is_finite() && *v > 0.0);

        let loss_delta_threshold = crit
            .and_then(|c| c.loss_delta_threshold)
            .or_else(|| td_f32("loss_delta_threshold"))
            .filter(|v| v.is_finite() && *v > 0.0);

        // Preserve default target_loss=0.05 only if no explicit target_loss/ratio/plateau was provided.
        let explicit_target_loss = crit
            .and_then(|c| c.target_loss)
            .or_else(|| td_f32("target_loss"))
            .or_else(|| td_f32("early_stop_loss"));
        let target_loss = match explicit_target_loss {
            Some(v) if v.is_finite() && v > 0.0 => Some(v),
            Some(_) => None, // explicit 0 / negative disables absolute loss early-stop
            None if target_loss_ratio.is_some() || loss_delta_threshold.is_some() => None,
            None => Some(0.05),
        };

        let patience = crit
            .and_then(|c| c.patience)
            .or_else(|| td_usize("patience"))
            .unwrap_or(3)
            .max(1);

        let max_steps = crit
            .and_then(|c| c.max_steps)
            .or_else(|| td_usize("max_steps"))
            .unwrap_or(req.steps)
            .max(1);

        let min_steps = crit
            .and_then(|c| c.min_steps)
            .or_else(|| td_usize("min_steps"))
            .unwrap_or(1)
            .clamp(1, max_steps);

        let grad_clip_norm = crit
            .and_then(|c| c.grad_clip_norm)
            .or_else(|| td_f32("grad_clip_norm"))
            .unwrap_or(5.0)
            .max(1e-6);

        let monitor = crit
            .and_then(|c| c.monitor)
            .or_else(|| {
                td.get("monitor")
                    .and_then(|v| serde_json::from_value::<MonitorMetric>(v.clone()).ok())
            })
            .unwrap_or_default();

        let forget_margin = crit
            .and_then(|c| c.forget_margin)
            .or_else(|| td_f32("forget_margin"))
            .unwrap_or(5.5)
            .max(0.5);

        let forget_weight = crit
            .and_then(|c| c.forget_weight)
            .or_else(|| td_f32("forget_weight"))
            .unwrap_or(1.0)
            .max(1e-4);

        let grad_accum_steps = batch
            .and_then(|b| b.grad_accum_steps)
            .or_else(|| td_usize("grad_accum_steps"))
            .or_else(|| td_usize("batch_size"))
            .unwrap_or(1)
            .max(1);

        let lr_schedule = batch
            .and_then(|b| b.lr_schedule)
            .or_else(|| {
                td.get("lr_schedule")
                    .and_then(|v| serde_json::from_value::<LrSchedule>(v.clone()).ok())
            })
            .unwrap_or_default();

        let lr_max = (req.lr as f64).max(1e-7);
        let lr_min = batch
            .and_then(|b| b.lr_min)
            .or_else(|| td_f32("lr_min"))
            .map(|v| (v as f64).clamp(0.0, lr_max))
            .unwrap_or(lr_max * 0.2);

        let warmup_steps = batch
            .and_then(|b| b.warmup_steps)
            .or_else(|| td_usize("warmup_steps"))
            .unwrap_or_else(|| 5usize.min(max_steps));

        let shuffle = batch
            .and_then(|b| b.shuffle)
            .or_else(|| td.get("shuffle").and_then(|v| v.as_bool()))
            .unwrap_or(false);

        Self {
            no_think,
            raw_mode,
            l2_reg,
            target_loss,
            target_loss_ratio,
            loss_delta_threshold,
            patience,
            min_steps,
            max_steps,
            grad_clip_norm,
            monitor,
            forget_margin,
            forget_weight,
            grad_accum_steps,
            lr_schedule,
            lr_max,
            lr_min,
            warmup_steps,
            shuffle,
        }
    }

    fn lr_for_step(&self, opt_step: usize) -> f32 {
        let step = opt_step.max(1);
        if self.warmup_steps > 0 && step <= self.warmup_steps {
            return (self.lr_max * (step as f64 / self.warmup_steps as f64)) as f32;
        }
        match self.lr_schedule {
            LrSchedule::Constant => self.lr_max as f32,
            LrSchedule::Linear => {
                let denom = self.max_steps.saturating_sub(self.warmup_steps).max(1) as f64;
                let prog = (step.saturating_sub(self.warmup_steps) as f64 / denom).clamp(0.0, 1.0);
                (self.lr_max + (self.lr_min - self.lr_max) * prog) as f32
            }
            LrSchedule::WarmupCosine => {
                let plateau_end = ((self.max_steps as f64) * 0.55)
                    .round()
                    .max(self.warmup_steps as f64) as usize;
                if step <= plateau_end {
                    self.lr_max as f32
                } else {
                    let denom = self.max_steps.saturating_sub(plateau_end).max(1) as f64;
                    let prog = ((step - plateau_end) as f64 / denom).clamp(0.0, 1.0);
                    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
                    (self.lr_min + (self.lr_max - self.lr_min) * cosine) as f32
                }
            }
        }
    }
}

struct ActivePleJob {
    job_id: String,
    req: FinetuneRequest,
    artifact_path: PathBuf,
    dataset: PleDatasetSpec,
    cfg: ResolvedTrainConfig,
    started: Instant,
    // Populated lazily on first worker tick (once we have model + tokenizer):
    prepared: bool,
    row_width: usize,
    base_artifact_row_bytes: usize,
    erased_rows_count: usize,
    learn_count: usize,
    unlearn_count: usize,
    row_ids: Vec<i64>,
    row_map: HashMap<i64, usize>,
    base_untouched_rows: BTreeMap<u32, Vec<u8>>,
    base_params: Vec<f32>,
    params: Vec<f32>,
    best_params: Vec<f32>,
    grad_accum: Vec<f32>,
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    examples: Vec<PreparedExample>,
    val_examples: Vec<PreparedExample>,
    example_order: Vec<usize>,
    micro_step: usize,
    opt_step: usize,
    epoch: usize,
    accum_count: usize,
    accum_loss_sum: f32,
    initial_loss: Option<f32>,
    initial_eval_loss: Option<f32>,
    last_loss: f32,
    last_batch_avg_loss: Option<f32>,
    last_epoch_avg_loss: Option<f32>,
    last_val_loss: Option<f32>,
    best_val_loss: Option<f32>,
    best_eval_loss: Option<f32>,
    no_improve_count: usize,
    last_gnorm: f32,
    last_delta_rms: f32,
    last_lr: f32,
    epoch_loss_sum: f32,
    epoch_loss_count: usize,
    stop_reason: Option<String>,
}

static HAS_WORK: AtomicBool = AtomicBool::new(false);
static TRAIN_QUEUE: OnceLock<Mutex<VecDeque<ActivePleJob>>> = OnceLock::new();

fn queue() -> &'static Mutex<VecDeque<ActivePleJob>> {
    TRAIN_QUEUE.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Fast lock-free check polled by `BatchScheduler::run` on idle ticks.
#[inline]
pub fn has_pending_work() -> bool {
    HAS_WORK.load(Ordering::Acquire)
}

fn push_parsed_example(
    mut ex: PleExampleInput,
    default_mode: Option<ExampleMode>,
    default_split: Option<DatasetSplit>,
    train: &mut Vec<PleExampleInput>,
    val: &mut Vec<PleExampleInput>,
    context: &str,
) -> std::result::Result<(), String> {
    if ex.mode.is_none() {
        ex.mode = Some(if let Some(m) = default_mode {
            m
        } else if ex.forget.is_some() {
            ExampleMode::Unlearn
        } else {
            ExampleMode::Learn
        });
    }
    let split = ex.split.or(default_split).unwrap_or(DatasetSplit::Train);
    ex.split = Some(split);

    // Validate minimum fields so malformed datasets fail fast with 400 Bad Request
    let has_messages = ex.messages.as_ref().is_some_and(|m| !m.is_empty());
    let has_prompt = ex.prompt.as_deref().is_some_and(|s| !s.is_empty());
    match ex.mode.unwrap_or(ExampleMode::Learn) {
        ExampleMode::Learn => {
            if !has_messages {
                if !has_prompt {
                    return Err(format!("{context}: learn example missing 'prompt' or 'messages'"));
                }
                if ex.answer.as_deref().is_none_or(str::is_empty) {
                    return Err(format!("{context}: learn example missing non-empty 'answer'"));
                }
            }
        }
        ExampleMode::Unlearn => {
            if !has_messages {
                if !has_prompt {
                    return Err(format!("{context}: unlearn example missing 'prompt' or 'messages'"));
                }
                let has_forget = ex.forget.as_deref().is_some_and(|s| !s.is_empty());
                let has_answer = ex.answer.as_deref().is_some_and(|s| !s.is_empty());
                if !has_forget && !has_answer {
                    return Err(format!(
                        "{context}: unlearn example requires 'forget' (or 'answer')"
                    ));
                }
            }
        }
    }

    match split {
        DatasetSplit::Train => train.push(ex),
        DatasetSplit::Val => val.push(ex),
    }
    Ok(())
}

fn parse_container_value(
    val: &serde_json::Value,
    train: &mut Vec<PleExampleInput>,
    val_examples: &mut Vec<PleExampleInput>,
    erase_phrases: &mut Vec<String>,
    origin: &str,
) -> std::result::Result<(), String> {
    if let Some(arr) = val.as_array() {
        for (idx, item) in arr.iter().enumerate() {
            let ex: PleExampleInput = serde_json::from_value(item.clone())
                .map_err(|e| format!("{origin}[{idx}]: invalid example: {e}"))?;
            push_parsed_example(ex, None, None, train, val_examples, &format!("{origin}[{idx}]"))?;
        }
        return Ok(());
    }
    let Some(obj) = val.as_object() else {
        return Ok(());
    };

    for (key, def_mode, def_split) in [
        ("facts", Some(ExampleMode::Learn), None),
        ("examples", None, None),
        ("dataset", None, None),
        ("learn", Some(ExampleMode::Learn), None),
        ("unlearn", Some(ExampleMode::Unlearn), None),
        ("val_examples", None, Some(DatasetSplit::Val)),
        ("val_facts", Some(ExampleMode::Learn), Some(DatasetSplit::Val)),
    ] {
        if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
            for (idx, item) in arr.iter().enumerate() {
                let ex: PleExampleInput = serde_json::from_value(item.clone())
                    .map_err(|e| format!("{origin}.{key}[{idx}]: invalid example: {e}"))?;
                push_parsed_example(
                    ex,
                    def_mode,
                    def_split,
                    train,
                    val_examples,
                    &format!("{origin}.{key}[{idx}]"),
                )?;
            }
        }
    }

    for key in ["erase_phrases", "unlearn_phrases"] {
        if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
            for (idx, item) in arr.iter().enumerate() {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("{origin}.{key}[{idx}] must be a string"))?;
                if !s.trim().is_empty() {
                    erase_phrases.push(s.to_string());
                }
            }
        }
    }

    Ok(())
}

fn load_dataset_file(
    path: &Path,
    train: &mut Vec<PleExampleInput>,
    val_examples: &mut Vec<PleExampleInput>,
    erase_phrases: &mut Vec<String>,
) -> std::result::Result<(), String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read dataset_path '{}': {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("dataset_path '{}' is empty", path.display()));
    }
    let is_jsonl = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl") || e.eq_ignore_ascii_case("ndjson"));

    if !is_jsonl && (trimmed.starts_with('{') || trimmed.starts_with('[')) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            return parse_container_value(
                &val,
                train,
                val_examples,
                erase_phrases,
                &path.display().to_string(),
            );
        }
    }

    // Parse as JSONL (one JSON example object per non-empty, non-comment line)
    for (line_no, line) in raw.lines().enumerate() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("//") {
            continue;
        }
        let ex: PleExampleInput = serde_json::from_str(s).map_err(|e| {
            format!(
                "{}:{}: invalid JSONL example: {e}",
                path.display(),
                line_no + 1
            )
        })?;
        push_parsed_example(
            ex,
            None,
            None,
            train,
            val_examples,
            &format!("{}:{}", path.display(), line_no + 1),
        )?;
    }
    Ok(())
}

/// Inspect `req` (`dataset_path` + `training_data`) to parse a native in-server
/// PLE dataset (`learn` / `unlearn` / `messages` / `val` split / `erase_phrases`).
///
/// Returns `Ok(None)` if the request does not target the native dataset schema,
/// `Ok(Some(spec))` on valid native input, or `Err(msg)` for invalid file/schema.
pub fn parse_dataset_if_native(
    req: &FinetuneRequest,
) -> std::result::Result<Option<PleDatasetSpec>, String> {
    let mut train = Vec::new();
    let mut val_examples = Vec::new();
    let mut erase_phrases = Vec::new();
    let mut sources = Vec::new();

    let ds_path = req
        .dataset_path
        .as_deref()
        .or_else(|| req.training_data.get("dataset_path").and_then(|v| v.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(p) = ds_path {
        load_dataset_file(Path::new(p), &mut train, &mut val_examples, &mut erase_phrases)?;
        sources.push("file");
    }

    let before = train.len() + val_examples.len() + erase_phrases.len();
    parse_container_value(
        &req.training_data,
        &mut train,
        &mut val_examples,
        &mut erase_phrases,
        "training_data",
    )?;
    if train.len() + val_examples.len() + erase_phrases.len() > before {
        sources.push("inline");
    }

    if train.is_empty() && erase_phrases.is_empty() {
        return Ok(None);
    }

    // Optional automatic validation split when `val_split_ratio` is provided
    if val_examples.is_empty()
        && let Some(ratio) = req
            .training_data
            .get("val_split_ratio")
            .and_then(|v| v.as_f64())
        && ratio > 0.0
        && ratio < 0.5
        && train.len() >= 2
    {
        let n_val = ((train.len() as f64 * ratio).round() as usize)
            .max(1)
            .min(train.len() - 1);
        let split_at = train.len() - n_val;
        val_examples = train.split_off(split_at);
    }

    Ok(Some(PleDatasetSpec {
        train,
        val: val_examples,
        erase_phrases,
        source_summary: sources.join("+"),
    }))
}

/// Enqueue a native in-server PLE training/unlearning/erase job to run time-sliced
/// on the scheduler worker thread (zero server restart, zero duplicate model load).
pub fn enqueue_native_ple_job(
    job_id: String,
    req: FinetuneRequest,
    artifact_path: PathBuf,
    dataset: PleDatasetSpec,
) {
    let cfg = ResolvedTrainConfig::from_request(&req);
    let last_lr = cfg.lr_for_step(1);

    let job = ActivePleJob {
        job_id,
        req,
        artifact_path,
        dataset,
        cfg,
        started: Instant::now(),
        prepared: false,
        row_width: 0,
        base_artifact_row_bytes: 0,
        erased_rows_count: 0,
        learn_count: 0,
        unlearn_count: 0,
        row_ids: Vec::new(),
        row_map: HashMap::new(),
        base_untouched_rows: BTreeMap::new(),
        base_params: Vec::new(),
        params: Vec::new(),
        best_params: Vec::new(),
        grad_accum: Vec::new(),
        adam_m: Vec::new(),
        adam_v: Vec::new(),
        examples: Vec::new(),
        val_examples: Vec::new(),
        example_order: Vec::new(),
        micro_step: 0,
        opt_step: 0,
        epoch: 0,
        accum_count: 0,
        accum_loss_sum: 0.0,
        initial_loss: None,
        initial_eval_loss: None,
        last_loss: 0.0,
        last_batch_avg_loss: None,
        last_epoch_avg_loss: None,
        last_val_loss: None,
        best_val_loss: None,
        best_eval_loss: None,
        no_improve_count: 0,
        last_gnorm: 0.0,
        last_delta_rms: 0.0,
        last_lr,
        epoch_loss_sum: 0.0,
        epoch_loss_count: 0,
        stop_reason: None,
    };

    if let Ok(mut q) = queue().lock() {
        q.push_back(job);
        HAS_WORK.store(true, Ordering::Release);
    }
}

/// Execute **one** time-sliced training step on the scheduler worker thread.
///
/// Reuses the already-loaded `Qwen4ExpModel` without touching any inference KV
/// pool state or allocating a second copy of the 35B weights.
pub fn run_one_step(model: &LoadedModel, tokenizer: &MlxcelTokenizer) {
    let mut job = {
        let Ok(mut q) = queue().lock() else {
            return;
        };
        match q.pop_front() {
            Some(j) => j,
            None => {
                HAS_WORK.store(false, Ordering::Release);
                return;
            }
        }
    };

    if let Some(gemma4) = super::gemma4_ngram_ple::extract_gemma4_wrapper(model) {
        run_gemma4_ple_job_sync(job, gemma4, tokenizer);
        refresh_has_work();
        return;
    }

    let qwen4: &Qwen4ExpModel = match model {
        LoadedModel::Qwen4ExpVLM(vlm) => &vlm.text_model,
        _ => {
            super::finetune::complete_native_job(
                &job.job_id,
                &job.req,
                Err(anyhow::anyhow!(
                    "native in-server PLE training requires a loaded Qwen4-Exp or Gemma-4 model"
                )),
                job.started.elapsed().as_millis() as u64,
            );
            refresh_has_work();
            return;
        }
    };

    // 1. Lazy one-time preparation on worker thread
    if !job.prepared {
        if let Err(err) = prepare_job(&mut job, qwen4, tokenizer) {
            super::finetune::complete_native_job(
                &job.job_id,
                &job.req,
                Err(err),
                job.started.elapsed().as_millis() as u64,
            );
            refresh_has_work();
            return;
        }
        job.prepared = true;
        tracing::info!(
            job_id = %job.job_id,
            adapter = %job.req.adapter_name,
            source = %job.dataset.source_summary,
            train_examples = job.examples.len(),
            val_examples = job.val_examples.len(),
            learn = job.learn_count,
            unlearn = job.unlearn_count,
            erased_rows = job.erased_rows_count,
            trainable_rows = job.row_ids.len(),
            max_steps = job.cfg.max_steps,
            min_steps = job.cfg.min_steps,
            grad_accum_steps = job.cfg.grad_accum_steps,
            monitor = ?job.cfg.monitor,
            target_loss = ?job.cfg.target_loss,
            target_loss_ratio = ?job.cfg.target_loss_ratio,
            loss_delta_threshold = ?job.cfg.loss_delta_threshold,
            patience = job.cfg.patience,
            lr = job.req.lr,
            lr_schedule = ?job.cfg.lr_schedule,
            "started native in-server Qwen4 N-gram PLE job"
        );

        // Pure 0-step surgical erase job (`erase_phrases` with no gradient training examples)
        if job.examples.is_empty() {
            job.stop_reason = Some("surgical_erase_complete".to_string());
            let elapsed = job.started.elapsed().as_millis() as u64;
            super::finetune::update_native_progress(&job.job_id, build_progress(&job), elapsed);
            let res = finalize_sple(&job);
            let elapsed = job.started.elapsed().as_millis() as u64;
            super::finetune::complete_native_job(&job.job_id, &job.req, res, elapsed);
            refresh_has_work();
            return;
        }
    }

    // 2. Run 1 time-sliced micro-step (forward + VJP backward, plus AdamW step every `grad_accum_steps`)
    let step_res = execute_micro_step(&mut job, qwen4);
    match step_res {
        Ok(early_stop) => {
            if !early_stop && job.opt_step >= job.cfg.max_steps {
                job.stop_reason = Some("max_steps_reached".to_string());
            }
            let elapsed = job.started.elapsed().as_millis() as u64;
            super::finetune::update_native_progress(&job.job_id, build_progress(&job), elapsed);
            let done = early_stop || job.opt_step >= job.cfg.max_steps;
            if done {
                let res = finalize_sple(&job);
                let elapsed = job.started.elapsed().as_millis() as u64;
                super::finetune::complete_native_job(&job.job_id, &job.req, res, elapsed);
                refresh_has_work();
            } else {
                // Re-queue at front so this job finishes cleanly while still
                // yielding to any foreground inference requests between micro-steps!
                if let Ok(mut q) = queue().lock() {
                    q.push_front(job);
                    HAS_WORK.store(true, Ordering::Release);
                }
            }
        }
        Err(err) => {
            let elapsed = job.started.elapsed().as_millis() as u64;
            super::finetune::complete_native_job(&job.job_id, &job.req, Err(err), elapsed);
            refresh_has_work();
        }
    }
}

fn refresh_has_work() {
    if let Ok(q) = queue().lock() {
        HAS_WORK.store(!q.is_empty(), Ordering::Release);
    }
}

fn run_gemma4_ple_job_sync(
    job: ActivePleJob,
    gemma4: &crate::models::Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
) {
    use super::gemma4_ngram_ple::{
        Gemma4FactPair, Gemma4NgramMode, Gemma4NgramTrainConfig, Gemma4TrainStrategy,
        surgical_erase_gemma4_ngram_rows, train_gemma4_ngram_ple,
    };

    let outcome = (|| -> Result<(PathBuf, serde_json::Value)> {
        let mut facts = Vec::new();
        for ex in &job.dataset.train {
            if ex.mode.unwrap_or(ExampleMode::Learn) == ExampleMode::Learn {
                if let (Some(p), Some(a)) = (ex.prompt.as_ref(), ex.answer.as_ref()) {
                    facts.push(Gemma4FactPair {
                        prompt: p.clone(),
                        answer: a.clone(),
                        anchor: None,
                        system: ex.system.clone(),
                    });
                }
            }
        }
        if facts.is_empty() && !job.dataset.erase_phrases.is_empty() {
            let base = job
                .req
                .base_artifact
                .as_deref()
                .map(PathBuf::from)
                .ok_or_else(|| anyhow::anyhow!("erase_phrases requires base_artifact"))?;
            let (removed, remaining) = surgical_erase_gemma4_ngram_rows(
                &base,
                &job.artifact_path,
                tokenizer,
                &job.dataset.erase_phrases,
                Gemma4NgramMode::MultiSkip3,
            )?;
            return Ok((
                job.artifact_path.clone(),
                serde_json::json!({
                    "trainer": "gemma4_ngram_ple_surgical_erase",
                    "erased_rows": removed,
                    "rows_written": remaining,
                }),
            ));
        }

        let tcfg = &gemma4.inner_text_model().config;
        let default_split = tcfg.first_kv_shared_layer_idx().saturating_sub(2);
        let split_layer = job
            .req
            .training_data
            .get("split_layer")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(default_split);
        let batch_size = job
            .req
            .training_data
            .get("batch_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| facts.len().clamp(1, 16));

        let g4_cfg = Gemma4NgramTrainConfig {
            mode: Gemma4NgramMode::MultiSkip3,
            strategy: Gemma4TrainStrategy::BatchedCachedTrunkVjp {
                batch_size,
                split_layer,
            },
            steps: job.cfg.max_steps,
            lr: job.cfg.lr_max as f32,
            lr_min: job.cfg.lr_min as f32,
            warmup_steps: job.cfg.warmup_steps,
            l2_reg: job.cfg.l2_reg,
            grad_clip_norm: job.cfg.grad_clip_norm,
            max_prompt_df: 2,
            include_answer_ngrams: true,
            use_active_subvocab_head: true,
            target_loss: job.cfg.target_loss,
        };
        let rep = train_gemma4_ngram_ple(gemma4, tokenizer, &facts, &g4_cfg, &job.artifact_path)?;
        Ok((job.artifact_path.clone(), serde_json::to_value(rep)?))
    })();

    let elapsed = job.started.elapsed().as_millis() as u64;
    super::finetune::complete_native_job(&job.job_id, &job.req, outcome, elapsed);
}

/// Render a `(prompt, target)` pair or OpenAI `messages` conversation into
/// `(prefix_str, body_str, bridge_str, target_str)` for exact Qwen4 ChatML tokenization.
fn render_chatml_parts(
    cfg: &ResolvedTrainConfig,
    system: Option<&str>,
    prompt: &str,
    target: &str,
    prior_turns: Option<&[ChatMessage]>,
) -> (String, String, String, String) {
    if cfg.raw_mode {
        return (
            String::new(),
            prompt.to_string(),
            String::new(),
            target.to_string(),
        );
    }
    let mut prefix = String::from("<|im_start|>system\n");
    if cfg.no_think {
        prefix.push_str("Reasoning effort is set to off.");
    } else {
        prefix.push_str("Reasoning effort is set to high.");
    }
    if let Some(sys) = system
        && !sys.trim().is_empty()
    {
        prefix.push_str("\n\n");
        prefix.push_str(sys.trim());
    }
    prefix.push_str("<|im_end|>\n");

    let mut body = String::new();
    if let Some(turns) = prior_turns {
        for (i, msg) in turns.iter().enumerate() {
            if i == 0 && msg.role == "system" {
                continue;
            }
            if i == 0 || (i == 1 && turns[0].role == "system") {
                prefix.push_str(&format!("<|im_start|>{}\n", msg.role));
                body.push_str(&msg.content);
            } else {
                body.push_str(&format!("<|im_end|>\n<|im_start|>{}\n{}", msg.role, msg.content));
            }
        }
    } else {
        prefix.push_str("<|im_start|>user\n");
        body.push_str(prompt);
    }

    let bridge = if cfg.no_think {
        "<|im_end|>\n<|im_start|>assistant\n<think></think>".to_string()
    } else {
        "<|im_end|>\n<|im_start|>assistant\n<think>".to_string()
    };
    let answer = format!("{target}<|im_end|>");
    (prefix, body, bridge, answer)
}

fn tokenize_and_collect_rows(
    cfg: &ResolvedTrainConfig,
    qwen4: &Qwen4ExpModel,
    tokenizer: &MlxcelTokenizer,
    system: Option<&str>,
    prompt: &str,
    target: &str,
    prior_turns: Option<&[ChatMessage]>,
    collect_trainable: bool,
    trainable_set: &mut BTreeMap<i64, ()>,
    boilerplate_set: &mut HashMap<i64, ()>,
) -> Result<(Vec<i32>, usize)> {
    let (prefix_str, body_str, bridge_str, answer_str) =
        render_chatml_parts(cfg, system, prompt, target, prior_turns);

    let prefix_ids = if prefix_str.is_empty() {
        Vec::new()
    } else {
        tokenizer.encode(&prefix_str, false)?
    };
    let prompt_only = format!("{prefix_str}{body_str}{bridge_str}");
    let prompt_ids = tokenizer.encode(&prompt_only, false)?;
    let q_end_str = format!("{prefix_str}{body_str}");
    let q_end_ids = tokenizer.encode(&q_end_str, false)?;
    let full_str = format!("{prompt_only}{answer_str}");
    let full_ids = tokenizer.encode(&full_str, false)?;

    let answer_start = prompt_ids.len();
    if answer_start == 0 || full_ids.len() <= answer_start {
        bail!(
            "example produced empty target span (prompt_len={answer_start}, full_len={})",
            full_ids.len()
        );
    }

    if collect_trainable {
        let full_i64: Vec<i64> = full_ids.iter().map(|&t| i64::from(t)).collect();
        let (all_row_ids, ngram_heads) = qwen4
            .ple_hash_token_ids(&full_i64)
            .ok_or_else(|| anyhow::anyhow!("loaded Qwen4 model has no PLE layer"))?;

        let prefix_end = prefix_ids.len();
        let q_end = q_end_ids.len().min(answer_start);

        // Collect boilerplate ChatML row_ids so we never pollute shared template rows.
        for pos in (0..prefix_end).chain(q_end..answer_start) {
            let base = pos * ngram_heads;
            for h in 0..ngram_heads {
                boilerplate_set.insert(all_row_ids[base + h], ());
            }
        }
        // Collect unique example-specific row_ids from question body + target body.
        for pos in (prefix_end..q_end).chain(answer_start..full_ids.len()) {
            let base = pos * ngram_heads;
            for h in 0..ngram_heads {
                trainable_set.insert(all_row_ids[base + h], ());
            }
        }
    }

    Ok((full_ids.into_iter().map(|t| t as i32).collect(), answer_start))
}

fn prepare_single_example(
    ex: &PleExampleInput,
    cfg: &ResolvedTrainConfig,
    qwen4: &Qwen4ExpModel,
    tokenizer: &MlxcelTokenizer,
    collect_trainable: bool,
    trainable_set: &mut BTreeMap<i64, ()>,
    boilerplate_set: &mut HashMap<i64, ()>,
) -> Result<PreparedExample> {
    let weight = ex.weight.unwrap_or(1.0).max(1e-4);
    let mode = ex.mode.unwrap_or(ExampleMode::Learn);

    // Extract prompt/target/system from OpenAI `messages` if provided
    let (msg_sys, prior_turns, msg_assistant): (Option<String>, Option<Vec<ChatMessage>>, Option<String>) =
        if let Some(msgs) = ex.messages.as_ref()
            && !msgs.is_empty()
        {
            let sys = msgs
                .first()
                .filter(|m| m.role == "system")
                .map(|m| m.content.clone());
            let last_is_assistant = msgs.last().is_some_and(|m| m.role == "assistant");
            if last_is_assistant && msgs.len() >= 2 {
                let assistant_text = msgs.last().unwrap().content.clone();
                let prior = msgs[..msgs.len() - 1].to_vec();
                (sys, Some(prior), Some(assistant_text))
            } else {
                (sys, Some(msgs.clone()), None)
            }
        } else {
            (None, None, None)
        };

    let system = ex.system.as_deref().or(msg_sys.as_deref());
    let prompt = ex.prompt.as_deref().unwrap_or("");

    match mode {
        ExampleMode::Learn => {
            let answer = ex
                .answer
                .as_deref()
                .or(msg_assistant.as_deref())
                .ok_or_else(|| anyhow::anyhow!("learn example missing answer"))?;
            let (tokens, answer_start) = tokenize_and_collect_rows(
                cfg,
                qwen4,
                tokenizer,
                system,
                prompt,
                answer,
                prior_turns.as_deref(),
                collect_trainable,
                trainable_set,
                boilerplate_set,
            )?;
            Ok(PreparedExample {
                kind: PreparedKind::Learn {
                    tokens,
                    answer_start,
                },
                weight,
            })
        }
        ExampleMode::Unlearn => {
            let forget = ex
                .forget
                .as_deref()
                .or(msg_assistant.as_deref())
                .or(ex.answer.as_deref())
                .ok_or_else(|| anyhow::anyhow!("unlearn example missing forget text"))?;
            let replace_text = ex
                .replace_with
                .as_deref()
                .or_else(|| {
                    // If both `forget` and `answer` are specified, `answer` acts as replacement text
                    if ex.forget.is_some() {
                        ex.answer.as_deref()
                    } else {
                        None
                    }
                })
                .filter(|s| !s.is_empty());

            let (forget_tokens, forget_start) = tokenize_and_collect_rows(
                cfg,
                qwen4,
                tokenizer,
                system,
                prompt,
                forget,
                prior_turns.as_deref(),
                collect_trainable,
                trainable_set,
                boilerplate_set,
            )?;

            let replace = if let Some(rep) = replace_text {
                let (rep_tokens, rep_start) = tokenize_and_collect_rows(
                    cfg,
                    qwen4,
                    tokenizer,
                    system,
                    prompt,
                    rep,
                    prior_turns.as_deref(),
                    collect_trainable,
                    trainable_set,
                    boilerplate_set,
                )?;
                Some((rep_tokens, rep_start))
            } else {
                None
            };

            let forget_margin = ex.forget_margin.unwrap_or(cfg.forget_margin).max(0.5);
            let forget_weight = ex.forget_weight.unwrap_or(cfg.forget_weight).max(1e-4);

            Ok(PreparedExample {
                kind: PreparedKind::Unlearn {
                    forget_tokens,
                    forget_start,
                    replace,
                    forget_margin,
                    forget_weight,
                },
                weight,
            })
        }
    }
}

fn prepare_job(
    job: &mut ActivePleJob,
    qwen4: &Qwen4ExpModel,
    tokenizer: &MlxcelTokenizer,
) -> Result<()> {
    // Load optional base_artifact rows so incremental learn/unlearn/erase preserves untouched facts.
    if let Some(base_path) = job.req.base_artifact.as_ref()
        && Path::new(base_path).is_file()
    {
        let (row_bytes, rows) = read_sple_raw(Path::new(base_path))?;
        job.base_artifact_row_bytes = row_bytes;
        job.base_untouched_rows = rows;
    }

    let mut boilerplate_set: HashMap<i64, ()> = HashMap::new();

    // Seed boilerplate set with standard Qwen4 ChatML template tokens
    if !job.cfg.raw_mode {
        let tmpl = if job.cfg.no_think {
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think></think><|im_end|>"
        } else {
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think><|im_end|>"
        };
        if let Ok(ids) = tokenizer.encode(tmpl, false) {
            let ids_i64: Vec<i64> = ids.into_iter().map(i64::from).collect();
            if let Some((rids, _)) = qwen4.ple_hash_token_ids(&ids_i64) {
                for rid in rids {
                    boilerplate_set.insert(rid, ());
                }
            }
        }
    }

    // Surgical erase: remove n-gram row_ids for `erase_phrases` from `base_untouched_rows`
    let mut erased = 0usize;
    for phrase in &job.dataset.erase_phrases {
        let ids = tokenizer.encode(phrase, false)?;
        let ids_i64: Vec<i64> = ids.into_iter().map(i64::from).collect();
        if let Some((rids, _)) = qwen4.ple_hash_token_ids(&ids_i64) {
            for rid in rids {
                if !boilerplate_set.contains_key(&rid)
                    && job.base_untouched_rows.remove(&(rid as u32)).is_some()
                {
                    erased += 1;
                }
            }
        }
        // Also hash phrase inside user-turn boundary to catch leading/trailing boundary trigrams
        if !job.cfg.raw_mode {
            let wrapped = format!("<|im_start|>user\n{phrase}<|im_end|>");
            if let Ok(wids) = tokenizer.encode(&wrapped, false) {
                let w_i64: Vec<i64> = wids.into_iter().map(i64::from).collect();
                if let Some((rids, _)) = qwen4.ple_hash_token_ids(&w_i64) {
                    for rid in rids {
                        if !boilerplate_set.contains_key(&rid)
                            && job.base_untouched_rows.remove(&(rid as u32)).is_some()
                        {
                            erased += 1;
                        }
                    }
                }
            }
        }
    }
    job.erased_rows_count = erased;

    // Pure surgical erase job (no gradient training examples): finish immediately in 0 steps!
    if job.dataset.train.is_empty() {
        if job.base_artifact_row_bytes == 0 {
            // Query PLE row width from the loaded model via a dummy lookup of row 0
            let (_, w) = qwen4
                .ple_lookup_base_rows_f32(&[0])
                .map_err(|e| anyhow::anyhow!("PLE row width query failed: {e}"))?;
            job.row_width = w;
            job.base_artifact_row_bytes = w * 2;
        } else {
            job.row_width = job.base_artifact_row_bytes / 2;
        }
        return Ok(());
    }

    let mut trainable_set: BTreeMap<i64, ()> = BTreeMap::new();
    let mut examples = Vec::with_capacity(job.dataset.train.len());
    let mut learn_count = 0usize;
    let mut unlearn_count = 0usize;

    for ex_in in &job.dataset.train {
        let prep = prepare_single_example(
            ex_in,
            &job.cfg,
            qwen4,
            tokenizer,
            true,
            &mut trainable_set,
            &mut boilerplate_set,
        )?;
        match prep.kind {
            PreparedKind::Learn { .. } => learn_count += 1,
            PreparedKind::Unlearn { .. } => unlearn_count += 1,
        }
        examples.push(prep);
    }

    let mut val_examples = Vec::with_capacity(job.dataset.val.len());
    for ex_in in &job.dataset.val {
        let prep = prepare_single_example(
            ex_in,
            &job.cfg,
            qwen4,
            tokenizer,
            false,
            &mut trainable_set,
            &mut boilerplate_set,
        )?;
        val_examples.push(prep);
    }

    // Remove pure boilerplate rows from trainable set (unless that leaves nothing).
    let filtered: Vec<i64> = trainable_set
        .keys()
        .copied()
        .filter(|rid| !boilerplate_set.contains_key(rid))
        .collect();
    let row_ids = if filtered.is_empty() {
        trainable_set.keys().copied().collect()
    } else {
        filtered
    };
    if row_ids.is_empty() {
        bail!("no trainable PLE row_ids extracted from dataset");
    }

    let (base_model_params, row_width) = qwen4
        .ple_lookup_base_rows_f32(&row_ids)
        .map_err(|e| anyhow::anyhow!("PLE base row lookup failed: {e}"))?;
    let mut init_params = base_model_params.clone();

    // Overlay any pre-existing rows from base_artifact into init_params (starting point),
    // while keeping `base_params` anchored to the clean pretrained model rows so unlearning
    // L2 regularization pulls forgotten rows cleanly back toward base weights.
    let mut row_map = HashMap::with_capacity(row_ids.len());
    for (slot, &rid) in row_ids.iter().enumerate() {
        row_map.insert(rid, slot);
        if let Some(raw_bf16) = job.base_untouched_rows.remove(&(rid as u32))
            && raw_bf16.len() == row_width * 2
        {
            for (j, chunk) in raw_bf16.chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                init_params[slot * row_width + j] = f32::from_bits((bits as u32) << 16);
            }
        }
    }

    let n_params = init_params.len();
    job.row_width = row_width;
    job.learn_count = learn_count;
    job.unlearn_count = unlearn_count;
    job.row_ids = row_ids;
    job.row_map = row_map;
    job.base_params = base_model_params;
    job.best_params = init_params.clone();
    job.params = init_params;
    job.grad_accum = vec![0.0; n_params];
    job.adam_m = vec![0.0; n_params];
    job.adam_v = vec![0.0; n_params];
    job.example_order = (0..examples.len()).collect();
    job.examples = examples;
    job.val_examples = val_examples;
    Ok(())
}

fn deterministic_shuffle(order: &mut [usize], epoch_seed: u64) {
    let n = order.len();
    if n <= 1 {
        return;
    }
    let mut state = epoch_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
    for i in (1..n).rev() {
        // splitmix64 step
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        order.swap(i, j);
    }
}

/// Evaluate stopping criteria on the latest evaluation window loss (`eval_loss`).
/// Returns `Some(stop_reason)` when training should stop early.
fn evaluate_stopping_criteria(
    cfg: &ResolvedTrainConfig,
    opt_step: usize,
    eval_loss: f32,
    initial_eval_loss: &mut Option<f32>,
    best_eval_loss: &mut Option<f32>,
    no_improve_count: &mut usize,
) -> (bool, Option<String>) {
    if initial_eval_loss.is_none() {
        *initial_eval_loss = Some(eval_loss);
    }
    let delta_thresh = cfg.loss_delta_threshold.unwrap_or(0.0);
    let improved = match *best_eval_loss {
        None => true,
        Some(best) => eval_loss + delta_thresh < best,
    };
    if improved {
        *best_eval_loss = Some(eval_loss);
        *no_improve_count = 0;
    } else {
        if best_eval_loss.is_some_and(|best| eval_loss < best) {
            *best_eval_loss = Some(eval_loss);
        }
        // Do not penalize plateau patience while LR is still warming up.
        if opt_step > cfg.warmup_steps {
            *no_improve_count += 1;
        }
    }

    if opt_step < cfg.min_steps {
        return (improved, None);
    }
    if let Some(target) = cfg.target_loss
        && eval_loss <= target
    {
        return (improved, Some("target_loss_reached".to_string()));
    }
    if let Some(target_ratio) = cfg.target_loss_ratio
        && let Some(init) = *initial_eval_loss
        && init > 1e-8
        && (eval_loss / init) <= target_ratio
    {
        return (improved, Some("target_loss_ratio_reached".to_string()));
    }
    if cfg.loss_delta_threshold.is_some() && *no_improve_count >= cfg.patience {
        return (improved, Some("loss_plateau_early_stop".to_string()));
    }
    (improved, None)
}

fn build_progress(job: &ActivePleJob) -> FinetuneProgress {
    let ref_initial = job.initial_eval_loss.or(job.initial_loss);
    let cur_eval = match job.cfg.monitor {
        MonitorMetric::ValLoss => job.last_val_loss,
        MonitorMetric::Auto if !job.val_examples.is_empty() => job.last_val_loss,
        _ => None,
    }
    .or(job.last_epoch_avg_loss)
    .or(job.last_batch_avg_loss)
    .unwrap_or(job.last_loss);
    let loss_ratio = ref_initial
        .filter(|&init| init > 1e-8)
        .map(|init| cur_eval / init);
    FinetuneProgress {
        optimizer_step: job.opt_step,
        max_steps: job.cfg.max_steps,
        micro_step: job.micro_step,
        grad_accum_steps: job.cfg.grad_accum_steps,
        epoch: job.epoch,
        current_loss: job.last_loss,
        batch_avg_loss: job.last_batch_avg_loss,
        epoch_avg_loss: job.last_epoch_avg_loss,
        val_loss: job.last_val_loss,
        best_val_loss: job.best_val_loss,
        best_loss: job.best_eval_loss,
        initial_loss: ref_initial,
        loss_ratio,
        gnorm: job.last_gnorm,
        delta_rms: job.last_delta_rms,
        lr: job.last_lr,
        target_loss: job.cfg.target_loss,
        kl_div: None,
        refusal_prob: None,
        param_count: None,
        stop_reason: job.stop_reason.clone(),
    }
}

/// Numerically stable mean cross-entropy loss (`f32` scalar) over target tokens `tokens[target_start..]`.
fn compute_ce_loss_mlx(
    qwen4: &Qwen4ExpModel,
    tokens: &[i32],
    target_start: usize,
) -> UniquePtr<MlxArray> {
    let l = tokens.len() as i32;
    let ans_start = target_start as i32;
    let t_ans = l - ans_start;
    let input_ids = mlxcel_core::from_slice_i32(tokens, &[1, l]);
    let target_slice: Vec<i32> = tokens[target_start..].to_vec();
    let targets_2d = mlxcel_core::from_slice_i32(&target_slice, &[t_ans, 1]);

    let logits = qwen4.forward_logits_for_training(&input_ids);
    let vocab = mlxcel_core::array_shape(&logits)[2];
    let pred_logits = mlxcel_core::slice(&logits, &[0, ans_start - 1, 0], &[1, l - 1, vocab]);
    let pred_2d = mlxcel_core::reshape(&pred_logits, &[t_ans, vocab]);
    let logits_f32 = mlxcel_core::astype(&pred_2d, dtype::FLOAT32);

    let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
    let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
    let exp_s = mlxcel_core::exp(&shifted);
    let sum_exp = mlxcel_core::sum_axis(&exp_s, -1, true);
    let lse = mlxcel_core::add(&max_l, &mlxcel_core::log(&sum_exp));
    let target_logits = mlxcel_core::take_along_axis(&logits_f32, &targets_2d, -1);
    let nll = mlxcel_core::subtract(&lse, &target_logits);
    let nll_1d = mlxcel_core::reshape(&nll, &[t_ans]);
    mlxcel_core::mean_axis(&nll_1d, 0, false)
}

/// Differentiable loss for a single Learn or Bounded-Margin Unlearn (+ optional Replace) example.
///
/// Unlearning uses `softplus(forget_margin - ce_forget) = log(1 + exp(margin - ce_forget))`,
/// which is strictly positive (`>= 0`) and automatically saturates to `0` once `ce_forget`
/// exceeds `forget_margin`, preventing unbounded gradient-ascent explosion while remaining
/// compatible with `target_loss` / `target_loss_ratio` / `patience` stopping criteria.
fn compute_example_loss_mlx(
    qwen4: &Qwen4ExpModel,
    ex: &PreparedExample,
) -> UniquePtr<MlxArray> {
    let base_loss = match &ex.kind {
        PreparedKind::Learn {
            tokens,
            answer_start,
        } => compute_ce_loss_mlx(qwen4, tokens, *answer_start),
        PreparedKind::Unlearn {
            forget_tokens,
            forget_start,
            replace,
            forget_margin,
            forget_weight,
        } => {
            let ce_forget = compute_ce_loss_mlx(qwen4, forget_tokens, *forget_start);
            let margin_arr = mlxcel_core::full_f32(&[1], *forget_margin, dtype::FLOAT32);
            let gap = mlxcel_core::subtract(&margin_arr, &ce_forget);
            let forget_loss = mlxcel_core::utils::softplus(&gap);
            let forget_term = if (*forget_weight - 1.0).abs() > 1e-6 {
                mlxcel_core::multiply_scalar(&forget_loss, *forget_weight)
            } else {
                forget_loss
            };
            if let Some((rep_tokens, rep_start)) = replace {
                let ce_replace = compute_ce_loss_mlx(qwen4, rep_tokens, *rep_start);
                mlxcel_core::add(&ce_replace, &forget_term)
            } else {
                forget_term
            }
        }
    };
    if (ex.weight - 1.0).abs() > 1e-6 {
        mlxcel_core::multiply_scalar(&base_loss, ex.weight)
    } else {
        base_loss
    }
}

/// Fast forward-only validation pass (runs without autograd using Metal inference kernels).
fn evaluate_val_loss(job: &ActivePleJob, qwen4: &Qwen4ExpModel) -> Result<f32> {
    if job.val_examples.is_empty() {
        return Ok(0.0);
    }
    let k = job.row_ids.len() as i32;
    let width = job.row_width as i32;
    let primal = mlxcel_core::from_slice_f32(&job.params, &[k, width]);
    let prev_profile = super::current_profile();
    super::set_active_profile(None);
    // SAFETY: `primal` and `job.row_map` live until `_override_guard` drops.
    let _override_guard = unsafe { TrainOverrideGuard::enter(&primal, &job.row_map) };
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for ex in &job.val_examples {
        let loss_arr = mlxcel_core::reshape(&compute_example_loss_mlx(qwen4, ex), &[]);
        mlxcel_core::eval(&loss_arr);
        let v = mlxcel_core::item_f32(&loss_arr);
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    drop(_override_guard);
    super::set_active_profile(prev_profile);
    if count == 0 {
        bail!("all validation examples produced non-finite loss");
    }
    Ok(sum / (count as f32))
}

fn execute_micro_step(job: &mut ActivePleJob, qwen4: &Qwen4ExpModel) -> Result<bool> {
    let n_ex = job.examples.len();
    let pos_in_epoch = job.micro_step % n_ex;
    if pos_in_epoch == 0 && job.micro_step > 0 && job.cfg.shuffle {
        deterministic_shuffle(&mut job.example_order, (job.epoch as u64) + 1);
    }
    let ex_idx = job.example_order[pos_in_epoch];
    let ex = &job.examples[ex_idx];
    let k = job.row_ids.len() as i32;
    let width = job.row_width as i32;

    let primal = mlxcel_core::from_slice_f32(&job.params, &[k, width]);
    let base_arr = mlxcel_core::from_slice_f32(&job.base_params, &[k, width]);
    let l2_reg = job.cfg.l2_reg;
    let row_map_ref = &job.row_map;

    let _autograd_guard = AutogradGuard::enter();
    let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_rows| {
        // SAFETY: `traced_rows` and `row_map_ref` outlive `_override_guard`.
        let _override_guard = unsafe { TrainOverrideGuard::enter(traced_rows, row_map_ref) };

        let task_loss = compute_example_loss_mlx(qwen4, ex);
        let total_loss = if l2_reg > 0.0 {
            let diff = mlxcel_core::subtract(traced_rows, &base_arr);
            let sq = mlxcel_core::square(&diff);
            let sq_1d = mlxcel_core::reshape(&sq, &[k * width]);
            let reg = mlxcel_core::multiply_scalar(&mlxcel_core::mean_axis(&sq_1d, 0, false), l2_reg);
            mlxcel_core::add(&task_loss, &reg)
        } else {
            task_loss
        };
        mlxcel_core::reshape(&total_loss, &[])
    })
    .map_err(|e| anyhow::anyhow!("native PLE VJP step failed: {e}"))?;
    drop(_autograd_guard);

    let loss_val = mlxcel_core::item_f32(&loss_arr);
    if !loss_val.is_finite() {
        bail!("non-finite loss {loss_val} at micro_step {}", job.micro_step);
    }
    let raw_grad = mlxcel_core::array_to_raw_bytes(&grad_arr);
    if raw_grad.len() != job.params.len() * 4 {
        bail!(
            "gradient byte length mismatch: got {}, expected {}",
            raw_grad.len(),
            job.params.len() * 4
        );
    }

    // Accumulate finite micro-step gradients into `grad_accum`
    let mut nan_count = 0usize;
    let mut nonzero_count = 0usize;
    for (i, c) in raw_grad.chunks_exact(4).enumerate() {
        let g = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if !g.is_finite() {
            nan_count += 1;
        } else {
            if g != 0.0 {
                nonzero_count += 1;
            }
            job.grad_accum[i] += g;
        }
    }

    job.micro_step += 1;
    job.accum_count += 1;
    job.accum_loss_sum += loss_val;
    if job.initial_loss.is_none() {
        job.initial_loss = Some(loss_val);
    }
    job.last_loss = loss_val;
    job.epoch_loss_sum += loss_val;
    job.epoch_loss_count += 1;

    // Track full epoch completion
    let mut completed_epoch_avg: Option<f32> = None;
    if job.epoch_loss_count >= n_ex {
        let avg = job.epoch_loss_sum / (job.epoch_loss_count as f32);
        job.epoch_loss_sum = 0.0;
        job.epoch_loss_count = 0;
        job.epoch += 1;
        job.last_epoch_avg_loss = Some(avg);
        completed_epoch_avg = Some(avg);
    }

    // Apply AdamW optimizer update once `grad_accum_steps` micro-steps have accumulated
    let mut did_opt_step = false;
    if job.accum_count >= job.cfg.grad_accum_steps {
        did_opt_step = true;
        let inv_accum = 1.0 / (job.accum_count as f32);
        let mut norm_sq = 0.0f64;
        for g in &mut job.grad_accum {
            *g *= inv_accum;
            if g.is_finite() {
                norm_sq += (*g as f64) * (*g as f64);
            }
        }
        let norm = norm_sq.sqrt();
        let max_norm = job.cfg.grad_clip_norm as f64;
        if norm > max_norm && norm.is_finite() {
            let scale = (max_norm / norm) as f32;
            for g in &mut job.grad_accum {
                if g.is_finite() {
                    *g *= scale;
                }
            }
        }

        job.opt_step += 1;
        let lr = job.cfg.lr_for_step(job.opt_step);
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(job.opt_step as i32);
        let bc2 = 1.0 - beta2.powi(job.opt_step as i32);

        for i in 0..job.params.len() {
            let g = job.grad_accum[i];
            job.grad_accum[i] = 0.0;
            if !g.is_finite() {
                continue;
            }
            job.adam_m[i] = beta1 * job.adam_m[i] + (1.0 - beta1) * g;
            job.adam_v[i] = beta2 * job.adam_v[i] + (1.0 - beta2) * g * g;
            let m_hat = job.adam_m[i] / bc1;
            let v_hat = job.adam_v[i] / bc2;
            job.params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }

        let batch_avg = job.accum_loss_sum * inv_accum;
        job.accum_count = 0;
        job.accum_loss_sum = 0.0;
        job.last_batch_avg_loss = Some(batch_avg);
        job.last_gnorm = norm as f32;
        job.last_lr = lr;

        let delta_rms = if job.params.is_empty() {
            0.0f64
        } else {
            let sum_sq: f64 = job
                .params
                .iter()
                .zip(job.base_params.iter())
                .map(|(&p, &b)| {
                    let d = (p - b) as f64;
                    d * d
                })
                .sum();
            (sum_sq / (job.params.len() as f64)).sqrt()
        };
        job.last_delta_rms = delta_rms as f32;

        if job.opt_step == 1
            || job.opt_step.is_multiple_of(5)
            || job.opt_step == job.cfg.max_steps
        {
            tracing::info!(
                job_id = %job.job_id,
                opt_step = job.opt_step,
                max_steps = job.cfg.max_steps,
                micro_step = job.micro_step,
                batch_loss = format!("{batch_avg:.4}"),
                gnorm = format!("{norm:.4}"),
                nonzero = nonzero_count,
                nans = nan_count,
                delta_rms = format!("{delta_rms:.4}"),
                lr = format!("{lr:.5}"),
                "native PLE training step"
            );
        }
    }

    // Evaluate validation split (if present) at epoch boundaries
    if completed_epoch_avg.is_some() && !job.val_examples.is_empty() {
        let vloss = evaluate_val_loss(job, qwen4)?;
        job.last_val_loss = Some(vloss);
        if job.best_val_loss.is_none_or(|b| vloss < b) {
            job.best_val_loss = Some(vloss);
        }
        tracing::info!(
            job_id = %job.job_id,
            epoch = job.epoch,
            opt_step = job.opt_step,
            val_loss = format!("{vloss:.4}"),
            best_val_loss = format!("{:.4}", job.best_val_loss.unwrap_or(vloss)),
            "native PLE validation evaluation"
        );
    }

    // Evaluate stopping criteria on completed epoch OR full-batch optimizer step
    let train_eval_loss = if let Some(avg) = completed_epoch_avg {
        Some(avg)
    } else if did_opt_step && job.cfg.grad_accum_steps >= n_ex {
        job.last_batch_avg_loss
    } else {
        None
    };

    let eval_loss = match job.cfg.monitor {
        MonitorMetric::TrainLoss => train_eval_loss,
        MonitorMetric::ValLoss => {
            if !job.val_examples.is_empty() {
                completed_epoch_avg.and(job.last_val_loss)
            } else {
                train_eval_loss
            }
        }
        MonitorMetric::Auto => {
            if !job.val_examples.is_empty() {
                completed_epoch_avg.and(job.last_val_loss)
            } else {
                train_eval_loss
            }
        }
    };

    let mut early_stop = false;
    if let Some(ev) = eval_loss {
        let (improved, stop_reason) = evaluate_stopping_criteria(
            &job.cfg,
            job.opt_step,
            ev,
            &mut job.initial_eval_loss,
            &mut job.best_eval_loss,
            &mut job.no_improve_count,
        );
        if improved {
            job.best_params.copy_from_slice(&job.params);
        }
        if let Some(reason) = stop_reason {
            if reason == "loss_plateau_early_stop" && !job.best_params.is_empty() {
                job.params.copy_from_slice(&job.best_params);
            }
            tracing::info!(
                job_id = %job.job_id,
                opt_step = job.opt_step,
                micro_step = job.micro_step,
                eval_loss = format!("{ev:.4}"),
                best_loss = format!("{:.4}", job.best_eval_loss.unwrap_or(ev)),
                reason = %reason,
                "native PLE training stopped by criterion"
            );
            job.stop_reason = Some(reason);
            early_stop = true;
        }
    }

    Ok(early_stop)
}

fn finalize_sple(job: &ActivePleJob) -> Result<(PathBuf, serde_json::Value)> {
    let mut rows: BTreeMap<u32, Vec<u8>> = job.base_untouched_rows.clone();
    let width = job.row_width;
    let row_bytes = if width > 0 {
        width * 2
    } else {
        job.base_artifact_row_bytes.max(256)
    };
    for (slot, &rid) in job.row_ids.iter().enumerate() {
        let slice = &job.params[slot * width..(slot + 1) * width];
        let mut bf16_bytes = Vec::with_capacity(width * 2);
        for &val in slice {
            let u = val.to_bits();
            let rounded = u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1);
            let bf16 = (rounded >> 16) as u16;
            bf16_bytes.extend_from_slice(&bf16.to_le_bytes());
        }
        rows.insert(rid as u32, bf16_bytes);
    }

    write_sple_raw(&job.artifact_path, row_bytes, &rows)?;
    let file_bytes = std::fs::metadata(&job.artifact_path)?.len();
    let init_loss = job.initial_eval_loss.or(job.initial_loss).unwrap_or(job.last_loss);
    let final_loss = job
        .last_epoch_avg_loss
        .or(job.last_batch_avg_loss)
        .unwrap_or(job.last_loss);
    let loss_ratio = if init_loss > 1e-8 {
        Some(final_loss / init_loss)
    } else {
        None
    };
    let metrics = serde_json::json!({
        "trainer": "native_mlx_vjp_in_server",
        "module_type": "ple_overlay",
        "dataset_source": job.dataset.source_summary,
        "facts": job.examples.len(),
        "learn_examples": job.learn_count,
        "unlearn_examples": job.unlearn_count,
        "val_examples": job.val_examples.len(),
        "erased_rows": job.erased_rows_count,
        "trainable_rows": job.row_ids.len(),
        "rows_written": rows.len(),
        "steps_run": job.opt_step,
        "micro_steps_run": job.micro_step,
        "epochs_completed": job.epoch,
        "grad_accum_steps": job.cfg.grad_accum_steps,
        "lr_schedule": job.cfg.lr_schedule,
        "monitor": job.cfg.monitor,
        "target_loss": job.cfg.target_loss,
        "target_loss_ratio": job.cfg.target_loss_ratio,
        "loss_delta_threshold": job.cfg.loss_delta_threshold,
        "patience": job.cfg.patience,
        "forget_margin": job.cfg.forget_margin,
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "val_loss": job.last_val_loss,
        "best_val_loss": job.best_val_loss,
        "best_loss": job.best_eval_loss.unwrap_or(final_loss),
        "loss_ratio": loss_ratio,
        "stop_reason": job.stop_reason.clone().unwrap_or_else(|| "max_steps_reached".to_string()),
        "bytes": file_bytes,
    });
    Ok((job.artifact_path.clone(), metrics))
}

pub(crate) fn read_sple_raw(path: &Path) -> Result<(usize, BTreeMap<u32, Vec<u8>>)> {
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read base SPLE {}", path.display()))?;
    if raw.len() < 16 || &raw[0..4] != b"SPLE" {
        bail!("invalid SPLE header in {}", path.display());
    }
    let ver = u32::from_le_bytes(raw[4..8].try_into()?);
    let row_bytes = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
    let count = u32::from_le_bytes(raw[12..16].try_into()?) as usize;
    if ver != 1 {
        bail!("unsupported SPLE version {ver}");
    }
    let rec = 4 + row_bytes;
    let mut out = BTreeMap::new();
    for i in 0..count {
        let off = 16 + i * rec;
        if off + rec > raw.len() {
            break;
        }
        let rid = u32::from_le_bytes(raw[off..off + 4].try_into()?);
        out.insert(rid, raw[off + 4..off + rec].to_vec());
    }
    Ok((row_bytes, out))
}

pub(crate) fn write_sple_raw(path: &Path, row_bytes: usize, rows: &BTreeMap<u32, Vec<u8>>) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ple.tmp");
    let mut buf = Vec::with_capacity(16 + rows.len() * (4 + row_bytes));
    buf.extend_from_slice(b"SPLE");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(row_bytes as u32).to_le_bytes());
    buf.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for (&rid, bytes) in rows {
        buf.extend_from_slice(&rid.to_le_bytes());
        buf.extend_from_slice(bytes);
    }
    std::fs::write(&tmp, &buf)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::special::finetune::{BatchConfig, TrainingCriteria};
    use crate::special::registry::AdapterKind;

    fn base_req() -> FinetuneRequest {
        FinetuneRequest {
            module_type: AdapterKind::PleOverlay,
            adapter_name: "unit_test".to_string(),
            mount_as_model: None,
            mingle_into_model: None,
            description: None,
            alpha: 1.0,
            gamma: 0.35,
            refusal_text: None,
            policy: None,
            steps: 50,
            lr: 0.2,
            criteria: None,
            batch: None,
            base_artifact: None,
            dataset_path: None,
            model_path: None,
            training_data: serde_json::json!({}),
        }
    }

    #[test]
    fn resolves_criteria_and_batch_config_with_fallbacks() {
        let mut req = base_req();
        req.criteria = Some(TrainingCriteria {
            target_loss: Some(0.02),
            target_loss_ratio: Some(0.05),
            loss_delta_threshold: Some(0.005),
            patience: Some(4),
            min_steps: Some(6),
            max_steps: Some(40),
            grad_clip_norm: Some(2.5),
            monitor: Some(MonitorMetric::ValLoss),
            forget_margin: Some(9.5),
            forget_weight: Some(1.5),
            kl_ceiling: None,
            target_refusal_prob: None,
        });
        req.batch = Some(BatchConfig {
            grad_accum_steps: Some(3),
            lr_schedule: Some(LrSchedule::Linear),
            lr_min: Some(0.02),
            warmup_steps: Some(4),
            shuffle: Some(true),
        });
        let cfg = ResolvedTrainConfig::from_request(&req);
        assert_eq!(cfg.target_loss, Some(0.02));
        assert_eq!(cfg.target_loss_ratio, Some(0.05));
        assert_eq!(cfg.loss_delta_threshold, Some(0.005));
        assert_eq!(cfg.patience, 4);
        assert_eq!(cfg.min_steps, 6);
        assert_eq!(cfg.max_steps, 40);
        assert_eq!(cfg.monitor, MonitorMetric::ValLoss);
        assert!((cfg.forget_margin - 9.5).abs() < 1e-6);
        assert!((cfg.forget_weight - 1.5).abs() < 1e-6);
        assert_eq!(cfg.grad_accum_steps, 3);
        assert_eq!(cfg.lr_schedule, LrSchedule::Linear);
        assert!((cfg.lr_min - 0.02).abs() < 1e-6);
        assert_eq!(cfg.warmup_steps, 4);
        assert!(cfg.shuffle);

        // Linear LR schedule: warmup -> decay to lr_min
        assert!((cfg.lr_for_step(2) - 0.1).abs() < 1e-5);
        assert!((cfg.lr_for_step(4) - 0.2).abs() < 1e-5);
        assert!((cfg.lr_for_step(40) - 0.02).abs() < 1e-5);
    }

    #[test]
    fn stopping_criteria_target_ratio_and_plateau() {
        let mut req = base_req();
        req.criteria = Some(TrainingCriteria {
            target_loss: None,
            target_loss_ratio: Some(0.10),
            loss_delta_threshold: Some(0.01),
            patience: Some(2),
            min_steps: Some(3),
            max_steps: Some(20),
            grad_clip_norm: None,
            monitor: None,
            forget_margin: None,
            forget_weight: None,
            kl_ceiling: None,
            target_refusal_prob: None,
        });
        let cfg = ResolvedTrainConfig::from_request(&req);
        assert_eq!(cfg.target_loss, None);

        let mut init = None;
        let mut best = None;
        let mut no_imp = 0;

        // Step 1 (< min_steps): never stops even if ratio met
        let (imp, stop) =
            evaluate_stopping_criteria(&cfg, 1, 2.0, &mut init, &mut best, &mut no_imp);
        assert!(imp);
        assert!(stop.is_none());

        // Step 2 (< min_steps): ratio 0.05 <= 0.10, still gated by min_steps=3
        let (imp, stop) =
            evaluate_stopping_criteria(&cfg, 2, 0.1, &mut init, &mut best, &mut no_imp);
        assert!(imp);
        assert!(stop.is_none());

        // Step 3 (>= min_steps): ratio 0.1 / 2.0 = 0.05 <= 0.10 -> triggers target_loss_ratio_reached
        let (_imp, stop) =
            evaluate_stopping_criteria(&cfg, 3, 0.1, &mut init, &mut best, &mut no_imp);
        assert_eq!(stop.as_deref(), Some("target_loss_ratio_reached"));

        // Separate plateau check (after warmup_steps=5)
        let mut init2 = None;
        let mut best2 = None;
        let mut no_imp2 = 0;
        let (_, s1) = evaluate_stopping_criteria(&cfg, 6, 1.0, &mut init2, &mut best2, &mut no_imp2);
        assert!(s1.is_none());
        let (_, s2) =
            evaluate_stopping_criteria(&cfg, 7, 0.995, &mut init2, &mut best2, &mut no_imp2);
        assert!(s2.is_none());
        let (_, s3) =
            evaluate_stopping_criteria(&cfg, 8, 0.994, &mut init2, &mut best2, &mut no_imp2);
        assert_eq!(s3.as_deref(), Some("loss_plateau_early_stop"));
    }

    #[test]
    fn parses_jsonl_learn_unlearn_messages_val_and_erase() {
        let dir = std::env::temp_dir().join(format!(
            "mlxcel_ple_ds_test_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let jsonl_path = dir.join("dataset.jsonl");
        std::fs::write(
            &jsonl_path,
            concat!(
                "# comment line\n",
                "{\"mode\":\"learn\",\"prompt\":\"Q1\",\"answer\":\"A1\",\"weight\":2.0}\n",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"Q2\"},{\"role\":\"assistant\",\"content\":\"A2\"}],\"split\":\"val\"}\n",
                "{\"mode\":\"unlearn\",\"prompt\":\"Q3\",\"forget\":\"OLD\",\"replace_with\":\"NEW\"}\n",
            ),
        )
        .unwrap();

        let mut req = base_req();
        req.dataset_path = Some(jsonl_path.to_string_lossy().to_string());
        req.training_data = serde_json::json!({
            "erase_phrases": ["secret phrase"],
        });

        let ds = parse_dataset_if_native(&req).unwrap().unwrap();
        assert_eq!(ds.source_summary, "file+inline");
        assert_eq!(ds.train.len(), 2);
        assert_eq!(ds.val.len(), 1);
        assert_eq!(ds.erase_phrases, vec!["secret phrase".to_string()]);
        assert_eq!(ds.train[0].mode, Some(ExampleMode::Learn));
        assert_eq!(ds.train[1].mode, Some(ExampleMode::Unlearn));
        assert_eq!(ds.train[1].forget.as_deref(), Some("OLD"));
        assert_eq!(ds.train[1].replace_with.as_deref(), Some("NEW"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deterministic_shuffle_is_permutation() {
        let mut order: Vec<usize> = (0..8).collect();
        deterministic_shuffle(&mut order, 1);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());
        assert_ne!(order, (0..8).collect::<Vec<_>>());
    }
}
