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

use super::finetune::FinetuneRequest;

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

struct ActivePleJob {
    job_id: String,
    req: FinetuneRequest,
    artifact_path: PathBuf,
    facts: Vec<PleFact>,
    no_think: bool,
    raw_mode: bool,
    l2_reg: f32,
    early_stop_loss: f32,
    started: Instant,
    // Populated lazily on first worker tick (once we have model + tokenizer):
    prepared: bool,
    row_width: usize,
    row_ids: Vec<i64>,
    row_map: HashMap<i64, usize>,
    base_untouched_rows: BTreeMap<u32, Vec<u8>>,
    base_params: Vec<f32>,
    params: Vec<f32>,
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    examples: Vec<PreparedExample>,
    step: usize,
    total_steps: usize,
    initial_loss: Option<f32>,
    last_loss: f32,
    epoch_loss_sum: f32,
    epoch_loss_count: usize,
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
    let td = &req.training_data;
    let no_think = td
        .get("no_think")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let raw_mode = td.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
    let l2_reg = td
        .get("l2_reg")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-4);
    let early_stop_loss = td
        .get("early_stop_loss")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.05);
    let total_steps = req.steps.max(1);

    let job = ActivePleJob {
        job_id,
        req,
        artifact_path,
        facts,
        no_think,
        raw_mode,
        l2_reg,
        early_stop_loss,
        started: Instant::now(),
        prepared: false,
        row_width: 0,
        row_ids: Vec::new(),
        row_map: HashMap::new(),
        base_untouched_rows: BTreeMap::new(),
        base_params: Vec::new(),
        params: Vec::new(),
        adam_m: Vec::new(),
        adam_v: Vec::new(),
        examples: Vec::new(),
        step: 0,
        total_steps,
        initial_loss: None,
        last_loss: 0.0,
        epoch_loss_sum: 0.0,
        epoch_loss_count: 0,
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
            total_steps = job.total_steps,
            lr = job.req.lr,
            "started native in-server Qwen4 N-gram PLE training"
        );
    }

    // 2. Run 1 exact MLX VJP + AdamW step
    let step_res = execute_adamw_step(&mut job, qwen4);
    match step_res {
        Ok(early_stop) => {
            let done = early_stop || job.step >= job.total_steps;
            if done {
                let res = finalize_sple(&job);
                let elapsed = job.started.elapsed().as_millis() as u64;
                super::finetune::complete_native_job(&job.job_id, &job.req, res, elapsed);
                refresh_has_work();
            } else {
                // Re-queue at front so this job finishes cleanly while still
                // yielding to any foreground inference requests between steps!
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
        let (prefix_str, question_str, bridge_str, answer_str) = if job.raw_mode {
            (
                String::new(),
                fact.prompt.clone(),
                String::new(),
                fact.answer.clone(),
            )
        } else {
            let mut prefix = String::from("<|im_start|>system\n");
            if job.no_think {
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
            let bridge = if job.no_think {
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
    job.params = init_params;
    job.adam_m = vec![0.0; n_params];
    job.adam_v = vec![0.0; n_params];
    job.examples = examples;
    Ok(())
}

fn execute_adamw_step(job: &mut ActivePleJob, qwen4: &Qwen4ExpModel) -> Result<bool> {
    let ex = &job.examples[job.step % job.examples.len()];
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
    let l2_reg = job.l2_reg;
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
        bail!("non-finite loss {loss_val} at step {}", job.step);
    }
    let raw_grad = mlxcel_core::array_to_raw_bytes(&grad_arr);
    if raw_grad.len() != job.params.len() * 4 {
        bail!(
            "gradient byte length mismatch: got {}, expected {}",
            raw_grad.len(),
            job.params.len() * 4
        );
    }

    let mut grads: Vec<f32> = raw_grad
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // Diagnostics & gradient L2 norm clipping (max_norm = 5.0)
    let mut nan_count = 0usize;
    let mut nonzero_count = 0usize;
    let mut norm_sq = 0.0f64;
    for &g in &grads {
        if !g.is_finite() {
            nan_count += 1;
        } else {
            if g != 0.0 {
                nonzero_count += 1;
            }
            norm_sq += (g as f64) * (g as f64);
        }
    }
    let norm = norm_sq.sqrt();
    if norm > 5.0 && norm.is_finite() {
        let scale = (5.0 / norm) as f32;
        for g in &mut grads {
            if g.is_finite() {
                *g *= scale;
            }
        }
    }

    // Warmup (5 steps) + plateau (55%) + cosine decay to 0.2 * lr
    job.step += 1;
    let lr_max = job.req.lr as f64;
    let lr_min = lr_max * 0.2;
    let warmup = 5usize.min(job.total_steps.max(1));
    let plateau_end = ((job.total_steps as f64) * 0.55).round() as usize;
    let lr = if job.step <= warmup {
        (lr_max * (job.step as f64 / warmup as f64)) as f32
    } else if job.step <= plateau_end {
        lr_max as f32
    } else {
        let denom = job.total_steps.saturating_sub(plateau_end).max(1) as f64;
        let prog = ((job.step - plateau_end) as f64 / denom).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
        (lr_min + (lr_max - lr_min) * cosine) as f32
    };

    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - beta1.powi(job.step as i32);
    let bc2 = 1.0 - beta2.powi(job.step as i32);

    for i in 0..job.params.len() {
        let g = grads[i];
        if !g.is_finite() {
            continue;
        }
        job.adam_m[i] = beta1 * job.adam_m[i] + (1.0 - beta1) * g;
        job.adam_v[i] = beta2 * job.adam_v[i] + (1.0 - beta2) * g * g;
        let m_hat = job.adam_m[i] / bc1;
        let v_hat = job.adam_v[i] / bc2;
        job.params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }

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

    if job.initial_loss.is_none() {
        job.initial_loss = Some(loss_val);
    }
    job.last_loss = loss_val;
    job.epoch_loss_sum += loss_val;
    job.epoch_loss_count += 1;

    if job.step == 1 || job.step.is_multiple_of(5) || job.step == job.total_steps {
        tracing::info!(
            job_id = %job.job_id,
            step = job.step,
            total = job.total_steps,
            loss = format!("{loss_val:.4}"),
            gnorm = format!("{norm:.4}"),
            nonzero = nonzero_count,
            nans = nan_count,
            delta_rms = format!("{delta_rms:.4}"),
            lr = format!("{lr:.5}"),
            "native PLE training step"
        );
    }

    // Check early-stop once a full epoch over all facts completes
    let mut early_stop = false;
    if job.epoch_loss_count >= job.examples.len() {
        let avg = job.epoch_loss_sum / (job.epoch_loss_count as f32);
        job.epoch_loss_sum = 0.0;
        job.epoch_loss_count = 0;
        if avg <= job.early_stop_loss {
            tracing::info!(
                job_id = %job.job_id,
                step = job.step,
                epoch_avg_loss = format!("{avg:.4}"),
                "native PLE training converged early"
            );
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
    let metrics = serde_json::json!({
        "trainer": "native_mlx_vjp_in_server",
        "module_type": "ple_overlay",
        "facts": job.examples.len(),
        "trainable_rows": job.row_ids.len(),
        "rows_written": rows.len(),
        "steps_run": job.step,
        "initial_loss": job.initial_loss.unwrap_or(job.last_loss),
        "final_loss": job.last_loss,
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
