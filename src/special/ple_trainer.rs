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

use super::finetune::{FinetuneProgress, FinetuneRequest, LrSchedule};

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

struct AutogradGuard {
    prev_autograd: bool,
    prev_profile: Option<std::sync::Arc<super::ResolvedProfile>>,
}

impl AutogradGuard {
    fn enter() -> Self {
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

struct TrainOverrideGuard;

impl TrainOverrideGuard {
    unsafe fn enter(traced_rows: &MlxArray, row_map: &HashMap<i64, usize>) -> Self {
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

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PleFact {
    pub prompt: String,
    pub answer: String,
    #[serde(default)]
    pub system: Option<String>,
}

#[derive(Debug, Clone)]
struct PreparedExample {
    tokens: Vec<i32>,
    answer_start: usize,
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
    facts: Vec<PleFact>,
    cfg: ResolvedTrainConfig,
    started: Instant,
    // Populated lazily on first worker tick (once we have model + tokenizer):
    prepared: bool,
    row_width: usize,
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

/// Inspect `req.training_data` to see if it requests native in-server PLE
/// fact training (`training_data.facts` is a non-empty array).
pub fn parse_facts_if_native(req: &FinetuneRequest) -> Option<Vec<PleFact>> {
    let facts_val = req.training_data.get("facts")?;
    let facts: Vec<PleFact> = serde_json::from_value(facts_val.clone()).ok()?;
    if facts.is_empty() {
        None
    } else {
        Some(facts)
    }
}

/// Enqueue a native in-server PLE training job to run time-sliced on the
/// scheduler worker thread (zero server restart, zero duplicate model load).
pub fn enqueue_native_ple_job(
    job_id: String,
    req: FinetuneRequest,
    artifact_path: PathBuf,
    facts: Vec<PleFact>,
) {
    let cfg = ResolvedTrainConfig::from_request(&req);
    let last_lr = cfg.lr_for_step(1);

    let job = ActivePleJob {
        job_id,
        req,
        artifact_path,
        facts,
        cfg,
        started: Instant::now(),
        prepared: false,
        row_width: 0,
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

    let qwen4: &Qwen4ExpModel = match model {
        LoadedModel::Qwen4ExpVLM(vlm) => &vlm.text_model,
        _ => {
            super::finetune::complete_native_job(
                &job.job_id,
                &job.req,
                Err(anyhow::anyhow!(
                    "native in-server PLE training requires a loaded Qwen4-Exp model"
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
            facts = job.examples.len(),
            trainable_rows = job.row_ids.len(),
            max_steps = job.cfg.max_steps,
            min_steps = job.cfg.min_steps,
            grad_accum_steps = job.cfg.grad_accum_steps,
            target_loss = ?job.cfg.target_loss,
            target_loss_ratio = ?job.cfg.target_loss_ratio,
            loss_delta_threshold = ?job.cfg.loss_delta_threshold,
            patience = job.cfg.patience,
            lr = job.req.lr,
            lr_schedule = ?job.cfg.lr_schedule,
            "started native in-server Qwen4 N-gram PLE training"
        );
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

fn prepare_job(
    job: &mut ActivePleJob,
    qwen4: &Qwen4ExpModel,
    tokenizer: &MlxcelTokenizer,
) -> Result<()> {
    // Load optional base_artifact rows so incremental training preserves prior facts.
    if let Some(base_path) = job.req.base_artifact.as_ref()
        && Path::new(base_path).is_file()
    {
        job.base_untouched_rows = read_sple_raw(Path::new(base_path))?;
    }

    let mut trainable_set: BTreeMap<i64, ()> = BTreeMap::new();
    let mut boilerplate_set: HashMap<i64, ()> = HashMap::new();
    let mut examples = Vec::with_capacity(job.facts.len());

    for fact in &job.facts {
        let (prefix_str, question_str, bridge_str, answer_str) = if job.cfg.raw_mode {
            (
                String::new(),
                fact.prompt.clone(),
                String::new(),
                fact.answer.clone(),
            )
        } else {
            let mut prefix = String::from("<|im_start|>system\n");
            if job.cfg.no_think {
                prefix.push_str("Reasoning effort is set to off.");
            } else {
                prefix.push_str("Reasoning effort is set to high.");
            }
            if let Some(sys) = fact.system.as_ref()
                && !sys.trim().is_empty()
            {
                prefix.push_str("\n\n");
                prefix.push_str(sys.trim());
            }
            prefix.push_str("<|im_end|>\n<|im_start|>user\n");
            let bridge = if job.cfg.no_think {
                "<|im_end|>\n<|im_start|>assistant\n<think></think>".to_string()
            } else {
                "<|im_end|>\n<|im_start|>assistant\n<think>".to_string()
            };
            let answer = format!("{}<|im_end|>", fact.answer);
            (prefix, fact.prompt.clone(), bridge, answer)
        };

        let prefix_ids = if prefix_str.is_empty() {
            Vec::new()
        } else {
            tokenizer.encode(&prefix_str, false)?
        };
        let prompt_only = format!("{prefix_str}{question_str}{bridge_str}");
        let prompt_ids = tokenizer.encode(&prompt_only, false)?;
        let q_end_str = format!("{prefix_str}{question_str}");
        let q_end_ids = tokenizer.encode(&q_end_str, false)?;
        let full_str = format!("{prompt_only}{answer_str}");
        let full_ids = tokenizer.encode(&full_str, false)?;

        let answer_start = prompt_ids.len();
        if answer_start == 0 || full_ids.len() <= answer_start {
            bail!(
                "fact prompt/answer produced empty answer span (prompt_len={answer_start}, full_len={})",
                full_ids.len()
            );
        }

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
        // Collect unique fact-specific row_ids from question body + answer body.
        for pos in (prefix_end..q_end).chain(answer_start..full_ids.len()) {
            let base = pos * ngram_heads;
            for h in 0..ngram_heads {
                let rid = all_row_ids[base + h];
                trainable_set.insert(rid, ());
            }
        }

        examples.push(PreparedExample {
            tokens: full_ids.into_iter().map(|t| t as i32).collect(),
            answer_start,
        });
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
        bail!("no trainable PLE row_ids extracted from facts");
    }

    let (mut init_params, row_width) = qwen4
        .ple_lookup_base_rows_f32(&row_ids)
        .map_err(|e| anyhow::anyhow!("PLE base row lookup failed: {e}"))?;

    // Overlay any pre-existing rows from base_artifact into init_params.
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
    job.row_ids = row_ids;
    job.row_map = row_map;
    job.base_params = init_params.clone();
    job.best_params = init_params.clone();
    job.params = init_params;
    job.grad_accum = vec![0.0; n_params];
    job.adam_m = vec![0.0; n_params];
    job.adam_v = vec![0.0; n_params];
    job.example_order = (0..examples.len()).collect();
    job.examples = examples;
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
    let cur_eval = job
        .last_epoch_avg_loss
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
        best_loss: job.best_eval_loss,
        initial_loss: ref_initial,
        loss_ratio,
        gnorm: job.last_gnorm,
        delta_rms: job.last_delta_rms,
        lr: job.last_lr,
        target_loss: job.cfg.target_loss,
        stop_reason: job.stop_reason.clone(),
    }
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
    let l = ex.tokens.len() as i32;
    let ans_start = ex.answer_start as i32;
    let t_ans = l - ans_start;

    let input_ids = mlxcel_core::from_slice_i32(&ex.tokens, &[1, l]);
    let target_slice: Vec<i32> = ex.tokens[ex.answer_start..].to_vec();
    let targets_2d = mlxcel_core::from_slice_i32(&target_slice, &[t_ans, 1]);
    let primal = mlxcel_core::from_slice_f32(&job.params, &[k, width]);
    let base_arr = mlxcel_core::from_slice_f32(&job.base_params, &[k, width]);
    let l2_reg = job.cfg.l2_reg;
    let row_map_ref = &job.row_map;

    let _autograd_guard = AutogradGuard::enter();
    let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_rows| {
        // SAFETY: `traced_rows` and `row_map_ref` outlive `_override_guard`.
        let _override_guard = unsafe { TrainOverrideGuard::enter(traced_rows, row_map_ref) };

        let logits = qwen4.forward_logits_for_training(&input_ids);
        let vocab = mlxcel_core::array_shape(&logits)[2];
        // Predict token `t` from logits at position `t - 1`:
        let pred_logits = mlxcel_core::slice(&logits, &[0, ans_start - 1, 0], &[1, l - 1, vocab]);
        let pred_2d = mlxcel_core::reshape(&pred_logits, &[t_ans, vocab]);
        let logits_f32 = mlxcel_core::astype(&pred_2d, dtype::FLOAT32);

        // Numerically stable cross-entropy over target answer tokens:
        let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
        let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
        let exp_s = mlxcel_core::exp(&shifted);
        let sum_exp = mlxcel_core::sum_axis(&exp_s, -1, true);
        let lse = mlxcel_core::add(&max_l, &mlxcel_core::log(&sum_exp));
        let target_logits = mlxcel_core::take_along_axis(&logits_f32, &targets_2d, -1);
        let nll = mlxcel_core::subtract(&lse, &target_logits);
        let nll_1d = mlxcel_core::reshape(&nll, &[t_ans]);
        let ce_loss = mlxcel_core::mean_axis(&nll_1d, 0, false);

        let total_loss = if l2_reg > 0.0 {
            let diff = mlxcel_core::subtract(traced_rows, &base_arr);
            let sq = mlxcel_core::square(&diff);
            let sq_1d = mlxcel_core::reshape(&sq, &[k * width]);
            let reg = mlxcel_core::multiply_scalar(&mlxcel_core::mean_axis(&sq_1d, 0, false), l2_reg);
            mlxcel_core::add(&ce_loss, &reg)
        } else {
            ce_loss
        };
        mlxcel_core::reshape(&total_loss, &[])
    })
    .map_err(|e| anyhow::anyhow!("native PLE VJP step failed: {e}"))?;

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

    // Evaluate stopping criteria on completed epoch OR full-batch optimizer step
    let eval_loss = if let Some(avg) = completed_epoch_avg {
        Some(avg)
    } else if did_opt_step && job.cfg.grad_accum_steps >= n_ex {
        job.last_batch_avg_loss
    } else {
        None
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

    write_sple_raw(&job.artifact_path, width * 2, &rows)?;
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
        "facts": job.examples.len(),
        "trainable_rows": job.row_ids.len(),
        "rows_written": rows.len(),
        "steps_run": job.opt_step,
        "micro_steps_run": job.micro_step,
        "epochs_completed": job.epoch,
        "grad_accum_steps": job.cfg.grad_accum_steps,
        "lr_schedule": job.cfg.lr_schedule,
        "target_loss": job.cfg.target_loss,
        "target_loss_ratio": job.cfg.target_loss_ratio,
        "loss_delta_threshold": job.cfg.loss_delta_threshold,
        "patience": job.cfg.patience,
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "best_loss": job.best_eval_loss.unwrap_or(final_loss),
        "loss_ratio": loss_ratio,
        "stop_reason": job.stop_reason.clone().unwrap_or_else(|| "max_steps_reached".to_string()),
        "bytes": file_bytes,
    });
    Ok((job.artifact_path.clone(), metrics))
}

fn read_sple_raw(path: &Path) -> Result<BTreeMap<u32, Vec<u8>>> {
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
    Ok(out)
}

fn write_sple_raw(path: &Path, row_bytes: usize, rows: &BTreeMap<u32, Vec<u8>>) -> Result<()> {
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
    fn deterministic_shuffle_is_permutation() {
        let mut order: Vec<usize> = (0..8).collect();
        deterministic_shuffle(&mut order, 1);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());
        assert_ne!(order, (0..8).collect::<Vec<_>>());
    }
}
