// Copyright 2025-2026 Lablup Inc. / Special Qwen4 Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Live micro-module fine-tuning REST API (`/v1/special/finetune`) with
//! automatic adapter registration, model mingling, config persistence, and
//! zero-restart hot-mount into the running `mlxcel-server`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::Path;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use serde::{Deserialize, Serialize};

use super::registry::{AdapterEntry, AdapterKind, ProfileSpec, Rank2Binding};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinetuneStatus {
    Queued,
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LrSchedule {
    /// Linear warmup + plateau (55%) + cosine decay to `lr_min` (default).
    #[default]
    WarmupCosine,
    /// Linear warmup then constant `lr`.
    Constant,
    /// Linear warmup then linear decay to `lr_min`.
    Linear,
}

/// Metric monitored for stopping criteria (`target_loss`, `target_loss_ratio`, `patience`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MonitorMetric {
    /// Monitor `val_loss` when a validation split is present, otherwise `train_loss`.
    #[default]
    Auto,
    /// Always monitor epoch-average training loss.
    TrainLoss,
    /// Monitor validation loss (falls back to `train_loss` if no validation split exists).
    ValLoss,
}

/// Stopping & optimization criteria for live micro-module fine-tuning.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TrainingCriteria {
    /// Stop once monitored loss reaches `<= target_loss` (alias: `early_stop_loss`).
    #[serde(default, alias = "early_stop_loss")]
    pub target_loss: Option<f32>,
    /// Optional relative loss-reduction target (e.g. `0.05` = stop once `loss / initial_loss <= 0.05`).
    #[serde(default)]
    pub target_loss_ratio: Option<f32>,
    /// Plateau early-stopping threshold: minimum improvement required to reset `patience`.
    #[serde(default)]
    pub loss_delta_threshold: Option<f32>,
    /// Number of consecutive evaluations without `>= loss_delta_threshold` improvement before stopping (default 3).
    #[serde(default)]
    pub patience: Option<usize>,
    /// Minimum optimizer steps before any early-stopping criterion can trigger (default 1).
    #[serde(default)]
    pub min_steps: Option<usize>,
    /// Maximum optimizer steps (overrides top-level `steps` when set).
    #[serde(default)]
    pub max_steps: Option<usize>,
    /// Gradient L2 norm clipping threshold (default 5.0).
    #[serde(default)]
    pub grad_clip_norm: Option<f32>,
    /// Metric monitored for stopping criteria (`auto`, `train_loss`, `val_loss`).
    #[serde(default)]
    pub monitor: Option<MonitorMetric>,
    /// Bounded-margin unlearning NLL target (`softplus(forget_margin - ce_forget)`, default `5.5`).
    #[serde(default)]
    pub forget_margin: Option<f32>,
    /// Relative weight on the forget-suppression term in contrastive unlearn+replace (default `1.0`).
    #[serde(default)]
    pub forget_weight: Option<f32>,
    /// Target refusal/suppress probability for Heretic contrast early-stopping (e.g. `0.05`).
    #[serde(default)]
    pub target_refusal_prob: Option<f32>,
    /// Maximum acceptable retain KL divergence ceiling for Heretic contrast optimization.
    #[serde(default)]
    pub kl_ceiling: Option<f32>,
}

/// Mini-batch gradient accumulation and learning-rate schedule controls.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct BatchConfig {
    /// Micro-steps (facts) accumulated before each AdamW optimizer update (alias: `batch_size`).
    /// Each scheduler idle tick still executes 1 forward+backward micro-step so foreground
    /// inference keeps low latency while gradients are averaged across `grad_accum_steps` facts.
    #[serde(default, alias = "batch_size")]
    pub grad_accum_steps: Option<usize>,
    /// Learning-rate schedule (`warmup_cosine`, `constant`, `linear`).
    #[serde(default)]
    pub lr_schedule: Option<LrSchedule>,
    /// Minimum learning-rate floor for decay schedules (default `0.2 * lr`).
    #[serde(default)]
    pub lr_min: Option<f32>,
    /// Warmup optimizer steps (default `min(5, max_steps)`).
    #[serde(default)]
    pub warmup_steps: Option<usize>,
    /// Deterministically shuffle fact order at each epoch boundary (default `false`).
    #[serde(default)]
    pub shuffle: Option<bool>,
}

/// Live training telemetry exposed on `GET /v1/special/finetune/{job_id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneProgress {
    pub optimizer_step: usize,
    pub max_steps: usize,
    pub micro_step: usize,
    pub grad_accum_steps: usize,
    pub epoch: usize,
    pub current_loss: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_avg_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub epoch_avg_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_val_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss_ratio: Option<f32>,
    pub gnorm: f32,
    pub delta_rms: f32,
    pub lr: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_div: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal_prob: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FinetuneRequest {
    pub module_type: AdapterKind,
    pub adapter_name: String,
    /// Optional: create/update a dedicated virtual model profile mounting this adapter.
    #[serde(default)]
    pub mount_as_model: Option<String>,
    /// Optional: mingle this newly trained adapter into an existing virtual model profile.
    #[serde(default)]
    pub mingle_into_model: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    /// Alpha mixing weight for `rank2_diff` adapters (default 1.0).
    #[serde(default = "default_one")]
    pub alpha: f32,
    /// CAA steering strength for `persona_cartridge` adapters (default 0.35).
    #[serde(default = "default_gamma")]
    pub gamma: f32,
    #[serde(default)]
    pub refusal_text: Option<String>,
    /// Optional named decoding policy to reference on `mount_as_model` (inherits `defaults` if omitted).
    #[serde(default)]
    pub policy: Option<String>,
    /// Training hyperparameters and dataset payload forwarded verbatim to the trainer worker.
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_lr")]
    pub lr: f32,
    /// Optional stopping/loss criteria (`target_loss`, `target_loss_ratio`, `loss_delta_threshold`, `patience`, `min_steps`, `max_steps`).
    #[serde(default)]
    pub criteria: Option<TrainingCriteria>,
    /// Optional mini-batch gradient accumulation and LR schedule configuration.
    #[serde(default)]
    pub batch: Option<BatchConfig>,
    /// Optional base artifact path (e.g. for selective unlearning or incremental adapter delta).
    #[serde(default)]
    pub base_artifact: Option<String>,
    /// Optional path to a `.jsonl` or `.json` dataset file (`learn` / `unlearn` / `messages` / `val` split).
    #[serde(default)]
    pub dataset_path: Option<String>,
    /// Optional model path override for MLX forward-pass training.
    #[serde(default)]
    pub model_path: Option<String>,
    /// Arbitrary JSON training examples (facts, contrastive pairs, scope prompts, unlearn phrases).
    #[serde(default)]
    pub training_data: serde_json::Value,
}

fn default_one() -> f32 {
    1.0
}
fn default_gamma() -> f32 {
    0.35
}
fn default_steps() -> usize {
    40
}
fn default_lr() -> f32 {
    0.05
}

#[derive(Debug, Clone, Serialize)]
pub struct FinetuneJob {
    pub job_id: String,
    pub module_type: AdapterKind,
    pub adapter_name: String,
    pub mount_as_model: Option<String>,
    pub mingle_into_model: Option<String>,
    pub status: FinetuneStatus,
    pub created_unix: u64,
    pub elapsed_ms: Option<u64>,
    pub artifact_path: Option<String>,
    pub registry_revision: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<FinetuneProgress>,
    pub metrics: Option<serde_json::Value>,
    pub error: Option<String>,
}

struct JobStore {
    jobs: RwLock<BTreeMap<String, FinetuneJob>>,
}

static JOB_STORE: OnceLock<Arc<JobStore>> = OnceLock::new();

fn store() -> &'static Arc<JobStore> {
    JOB_STORE.get_or_init(|| {
        Arc::new(JobStore {
            jobs: RwLock::new(BTreeMap::new()),
        })
    })
}

pub fn adapters_output_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MLXCEL_SPECIAL_ADAPTERS_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Some(cfg_path) = super::global_registry().config_path()
        && let Some(parent) = cfg_path.parent()
    {
        return parent.join("special_adapters");
    }
    PathBuf::from("./special_adapters")
}

fn worker_script_path() -> PathBuf {
    if let Ok(path) = std::env::var("MLXCEL_FINETUNE_WORKER")
        && !path.trim().is_empty()
    {
        return PathBuf::from(path);
    }
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scripts/special_finetune_worker.py"
    ))
}

fn python_bin() -> String {
    std::env::var("MLXCEL_FINETUNE_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "python3".to_string())
}

fn update_job<F: FnOnce(&mut FinetuneJob)>(job_id: &str, f: F) {
    if let Ok(mut map) = store().jobs.write()
        && let Some(job) = map.get_mut(job_id)
    {
        f(job);
    }
}

/// POST /v1/special/finetune
pub async fn post_finetune(Json(mut req): Json<FinetuneRequest>) -> Response {
    match super::sanitize_adapter_basename(&req.adapter_name) {
        Ok(clean) => {
            req.adapter_name = clean.to_string();
        }
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response();
        }
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let job_id = format!(
        "ft-{}-{}-{}",
        req.adapter_name,
        now,
        uuid::Uuid::new_v4().simple().to_string().chars().take(6).collect::<String>()
    );

    let native_ple = if req.module_type == AdapterKind::PleOverlay {
        match super::ple_trainer::parse_dataset_if_native(&req) {
            Ok(ds) => ds,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": err })),
                )
                    .into_response();
            }
        }
    } else {
        None
    };

    let native_heretic = if req.module_type == AdapterKind::Rank2Diff {
        match super::heretic_trainer::parse_heretic_if_native(&req) {
            Ok(ds) => ds,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": err })),
                )
                    .into_response();
            }
        }
    } else {
        None
    };

    let job = FinetuneJob {
        job_id: job_id.clone(),
        module_type: req.module_type.clone(),
        adapter_name: req.adapter_name.clone(),
        mount_as_model: req.mount_as_model.clone(),
        mingle_into_model: req.mingle_into_model.clone(),
        status: FinetuneStatus::Queued,
        created_unix: now,
        elapsed_ms: None,
        artifact_path: None,
        registry_revision: None,
        progress: None,
        metrics: None,
        error: None,
    };
    if let Ok(mut map) = store().jobs.write() {
        map.insert(job_id.clone(), job.clone());
    }

    let jid = job_id.clone();
    if let Some(dataset) = native_ple {
        let out_dir = adapters_output_dir();
        let artifact_path = out_dir.join(format!("{}.ple", req.adapter_name));
        update_job(&jid, |j| j.status = FinetuneStatus::Running);
        super::ple_trainer::enqueue_native_ple_job(jid, req, artifact_path, dataset);
    } else if let Some(dataset) = native_heretic {
        let out_dir = adapters_output_dir();
        let artifact_path = out_dir.join(format!("{}.safetensors", req.adapter_name));
        update_job(&jid, |j| j.status = FinetuneStatus::Running);
        super::heretic_trainer::enqueue_native_heretic_job(jid, req, artifact_path, dataset);
    } else {
        tokio::task::spawn_blocking(move || run_finetune_job(jid, req));
    }

    (StatusCode::ACCEPTED, Json(job)).into_response()
}

/// GET /v1/special/finetune
pub async fn list_finetune_jobs() -> Json<serde_json::Value> {
    let jobs: Vec<FinetuneJob> = store()
        .jobs
        .read()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    Json(serde_json::json!({ "jobs": jobs }))
}

/// GET /v1/special/finetune/{job_id}
pub async fn get_finetune_job(Path(job_id): Path<String>) -> Response {
    let found = store()
        .jobs
        .read()
        .ok()
        .and_then(|m| m.get(&job_id).cloned());
    match found {
        Some(job) => Json(job).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("finetune job '{job_id}' not found") })),
        )
            .into_response(),
    }
}

fn run_finetune_job(job_id: String, req: FinetuneRequest) {
    let started = Instant::now();
    update_job(&job_id, |j| j.status = FinetuneStatus::Running);

    let result: anyhow::Result<(PathBuf, serde_json::Value, u64)> = (|| {
        let safe_name = super::sanitize_adapter_basename(&req.adapter_name)?;
        let out_dir = adapters_output_dir();
        std::fs::create_dir_all(&out_dir)?;
        let ext = match req.module_type {
            AdapterKind::PleOverlay => "ple",
            AdapterKind::Rank2Diff | AdapterKind::PersonaCartridge => "safetensors",
        };
        let artifact_path = out_dir.join(format!("{safe_name}.{ext}"));
        let spec_path = out_dir.join(format!("{job_id}.spec.json"));
        let metrics_path = out_dir.join(format!("{job_id}.metrics.json"));

        let spec_json = serde_json::json!({
            "job_id": job_id,
            "module_type": req.module_type,
            "adapter_name": req.adapter_name,
            "artifact_path": artifact_path.to_string_lossy(),
            "metrics_path": metrics_path.to_string_lossy(),
            "steps": req.steps,
            "lr": req.lr,
            "criteria": req.criteria,
            "batch": req.batch,
            "alpha": req.alpha,
            "gamma": req.gamma,
            "base_artifact": req.base_artifact,
            "dataset_path": req.dataset_path,
            "model_path": req.model_path,
            "training_data": req.training_data,
        });
        std::fs::write(&spec_path, serde_json::to_string_pretty(&spec_json)?)?;

        let worker = worker_script_path();
        let output = std::process::Command::new(python_bin())
            .arg(&worker)
            .arg(&spec_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            anyhow::bail!(
                "finetune worker exited {}: {} {}",
                output.status,
                stderr.trim(),
                stdout.trim()
            );
        }

        let metrics: serde_json::Value = if metrics_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&metrics_path)?)?
        } else {
            serde_json::json!({})
        };

        // Automatically register adapter + mount / mingle into live SpecialRegistry!
        let reg = super::global_registry();
        let entry = AdapterEntry {
            kind: req.module_type.clone(),
            path: artifact_path.to_string_lossy().to_string(),
            description: req.description.clone(),
            default_alpha: Some(req.alpha),
            gamma: Some(req.gamma),
            refusal_text: req.refusal_text.clone(),
        };
        let mut rev = reg.upsert_adapter(req.adapter_name.clone(), entry)?;

        if let Some(model_name) = req.mount_as_model.as_ref() {
            let mut spec = reg
                .config_snapshot()
                .profiles
                .get(model_name)
                .cloned()
                .unwrap_or_default();
            spec.description = req.description.clone().or(spec.description);
            if let Some(policy_name) = req.policy.as_ref() {
                spec.policy = Some(policy_name.clone());
            }
            attach_adapter_to_profile(&mut spec, &req);
            rev = reg.upsert_profile(model_name.clone(), spec)?;
        }

        if let Some(mingle_target) = req.mingle_into_model.as_ref() {
            let mut spec = reg
                .config_snapshot()
                .profiles
                .get(mingle_target)
                .cloned()
                .unwrap_or_default();
            attach_adapter_to_profile(&mut spec, &req);
            rev = reg.upsert_profile(mingle_target.clone(), spec)?;
        }

        let _ = std::fs::remove_file(&spec_path);
        Ok((artifact_path, metrics, rev))
    })();

    let elapsed = started.elapsed().as_millis() as u64;
    match result {
        Ok((artifact_path, metrics, rev)) => {
            tracing::info!(
                job_id = %job_id,
                artifact = %artifact_path.display(),
                revision = rev,
                elapsed_ms = elapsed,
                "micro-module finetune completed and hot-mounted"
            );
            update_job(&job_id, |j| {
                j.status = FinetuneStatus::Completed;
                j.elapsed_ms = Some(elapsed);
                j.artifact_path = Some(artifact_path.to_string_lossy().to_string());
                j.registry_revision = Some(rev);
                j.metrics = Some(metrics);
            });
        }
        Err(err) => {
            tracing::error!(job_id = %job_id, "micro-module finetune failed: {err}");
            update_job(&job_id, |j| {
                j.status = FinetuneStatus::Failed;
                j.elapsed_ms = Some(elapsed);
                j.error = Some(err.to_string());
            });
        }
    }
}

/// Update live progress telemetry for an in-flight native training job.
pub fn update_native_progress(job_id: &str, progress: FinetuneProgress, elapsed_ms: u64) {
    update_job(job_id, |j| {
        j.elapsed_ms = Some(elapsed_ms);
        j.progress = Some(progress);
    });
}

/// Finalize a native in-server training job (register adapter, auto hot-mount
/// / mingle into `SpecialRegistry`, and record job completion status).
pub fn complete_native_job(
    job_id: &str,
    req: &FinetuneRequest,
    train_res: anyhow::Result<(PathBuf, serde_json::Value)>,
    elapsed: u64,
) {
    let result: anyhow::Result<(PathBuf, serde_json::Value, u64)> = (|| {
        let (artifact_path, metrics) = train_res?;
        let reg = super::global_registry();
        let entry = AdapterEntry {
            kind: req.module_type.clone(),
            path: artifact_path.to_string_lossy().to_string(),
            description: req.description.clone(),
            default_alpha: Some(req.alpha),
            gamma: Some(req.gamma),
            refusal_text: req.refusal_text.clone(),
        };
        let mut rev = reg.upsert_adapter(req.adapter_name.clone(), entry)?;

        if let Some(model_name) = req.mount_as_model.as_ref() {
            let mut spec = reg
                .config_snapshot()
                .profiles
                .get(model_name)
                .cloned()
                .unwrap_or_default();
            spec.description = req.description.clone().or(spec.description);
            if let Some(policy_name) = req.policy.as_ref() {
                spec.policy = Some(policy_name.clone());
            }
            if let Some(loops) = req
                .training_data
                .get("layer_loops")
                .and_then(|v| serde_json::from_value::<Vec<super::LayerLoopSpec>>(v.clone()).ok())
                .filter(|v| !v.is_empty())
            {
                spec.layer_loops = loops;
            }
            attach_adapter_to_profile(&mut spec, req);
            rev = reg.upsert_profile(model_name.clone(), spec)?;
        }

        if let Some(mingle_target) = req.mingle_into_model.as_ref() {
            let mut spec = reg
                .config_snapshot()
                .profiles
                .get(mingle_target)
                .cloned()
                .unwrap_or_default();
            attach_adapter_to_profile(&mut spec, req);
            rev = reg.upsert_profile(mingle_target.clone(), spec)?;
        }

        Ok((artifact_path, metrics, rev))
    })();

    match result {
        Ok((artifact_path, metrics, rev)) => {
            tracing::info!(
                job_id = %job_id,
                artifact = %artifact_path.display(),
                revision = rev,
                elapsed_ms = elapsed,
                "native in-server micro-module training completed and hot-mounted"
            );
            update_job(job_id, |j| {
                j.status = FinetuneStatus::Completed;
                j.elapsed_ms = Some(elapsed);
                j.artifact_path = Some(artifact_path.to_string_lossy().to_string());
                j.registry_revision = Some(rev);
                j.metrics = Some(metrics);
            });
        }
        Err(err) => {
            tracing::error!(job_id = %job_id, "native in-server training failed: {err}");
            update_job(job_id, |j| {
                j.status = FinetuneStatus::Failed;
                j.elapsed_ms = Some(elapsed);
                j.error = Some(err.to_string());
            });
        }
    }
}

fn attach_adapter_to_profile(spec: &mut ProfileSpec, req: &FinetuneRequest) {
    match req.module_type {
        AdapterKind::PleOverlay => {
            if !spec.ple_overlays.contains(&req.adapter_name) {
                spec.ple_overlays.push(req.adapter_name.clone());
            }
        }
        AdapterKind::Rank2Diff => {
            if let Some(existing) = spec
                .rank2_adapters
                .iter_mut()
                .find(|b| b.name == req.adapter_name)
            {
                existing.alpha = req.alpha;
            } else {
                spec.rank2_adapters.push(Rank2Binding {
                    name: req.adapter_name.clone(),
                    alpha: req.alpha,
                    sites: Vec::new(),
                    steer_scale: None,
                });
            }
        }
        AdapterKind::PersonaCartridge => {
            spec.persona_cartridge = Some(req.adapter_name.clone());
            spec.persona_gamma = Some(req.gamma);
            if let Some(refusal) = req.refusal_text.as_ref() {
                spec.refusal_text = Some(refusal.clone());
            }
        }
    }
}
