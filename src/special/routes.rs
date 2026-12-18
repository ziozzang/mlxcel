// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! HTTP management endpoints for model-agnostic decoding policies (`defaults` +
//! `policies`), dynamic model-name profiles, adapter mingling, and live config
//! hot-reload without restarting `mlxcel-server`.

use axum::extract::Path;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use serde::Deserialize;

use super::decoding_policy::DecodingPolicySpec;
use super::registry::{AdapterEntry, ProfileSpec};

#[derive(Debug, Deserialize)]
pub struct UpsertAdapterRequest {
    pub name: String,
    #[serde(flatten)]
    pub entry: AdapterEntry,
}

#[derive(Debug, Deserialize)]
pub struct UpsertProfileRequest {
    pub name: String,
    #[serde(flatten)]
    pub spec: ProfileSpec,
}

#[derive(Debug, Deserialize)]
pub struct UpsertPolicyRequest {
    pub name: String,
    #[serde(flatten)]
    pub policy: DecodingPolicySpec,
}

/// GET /v1/special/profiles
pub async fn get_profiles() -> Json<serde_json::Value> {
    let reg = super::global_registry();
    let cfg = reg.config_snapshot();
    let profiles: Vec<serde_json::Value> = reg
        .list_profiles()
        .into_iter()
        .map(|p| {
            serde_json::json!({
                "name": p.name,
                "revision": p.revision,
                "adapter_cache_salt": p.adapter_cache_salt,
                "ple_overlays": p.spec.ple_overlays,
                "rank2_adapters": p.spec.rank2_adapters,
                "persona_cartridge": p.spec.persona_cartridge,
                "layer_loops": p.spec.layer_loops,
                "adaptive_loops": p.spec.adaptive_loops,
                "monitors": p.spec.monitors,
                "param_patches": p.spec.param_patches,
                "decode_dynamics": p.spec.decode_dynamics,
                "moe_overrides": p.spec.moe_overrides,
                "ngram_bank": p.spec.ngram_bank,
                "auto_router_ngram": p.spec.auto_router_ngram,
                "router_ngram_map": p.spec.router_ngram_map,
                "router_profile_map": p.spec.router_profile_map,
                "policy": p.spec.policy,
                "effective_decoding_policy": *p.decoding_policy,
                "description": p.spec.description,
            })
        })
        .collect();
    Json(serde_json::json!({
        "revision": reg.revision(),
        "config_path": reg.config_path().map(|p| p.to_string_lossy().to_string()),
        "defaults": cfg.defaults,
        "policies": cfg.policies,
        "adapters": cfg.adapters,
        "profiles": profiles,
    }))
}

/// GET /v1/special/defaults
pub async fn get_defaults() -> Json<serde_json::Value> {
    let reg = super::global_registry();
    Json(serde_json::json!({
        "revision": reg.revision(),
        "defaults": *reg.defaults_policy(),
    }))
}

/// POST /v1/special/defaults
pub async fn post_defaults(Json(policy): Json<DecodingPolicySpec>) -> Response {
    let reg = super::global_registry();
    match reg.set_defaults(policy) {
        Ok(revision) => Json(serde_json::json!({
            "status": "ok",
            "revision": revision,
            "defaults": *reg.defaults_policy(),
        }))
        .into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// POST /v1/special/policies
pub async fn post_policy(Json(req): Json<UpsertPolicyRequest>) -> Response {
    let reg = super::global_registry();
    match reg.upsert_policy(req.name.clone(), req.policy) {
        Ok(revision) => Json(serde_json::json!({
            "status": "ok",
            "policy": req.name,
            "revision": revision,
        }))
        .into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// DELETE /v1/special/policies/{name}
pub async fn delete_policy(Path(name): Path<String>) -> Response {
    let reg = super::global_registry();
    match reg.delete_policy(&name) {
        Ok(true) => Json(serde_json::json!({
            "status": "deleted",
            "policy": name,
            "revision": reg.revision(),
        }))
        .into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("policy '{name}' not found") })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// POST /v1/special/adapters
pub async fn post_adapter(Json(req): Json<UpsertAdapterRequest>) -> Response {
    let reg = super::global_registry();
    match reg.upsert_adapter(req.name.clone(), req.entry) {
        Ok(revision) => Json(serde_json::json!({
            "status": "ok",
            "adapter": req.name,
            "revision": revision,
        }))
        .into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// POST /v1/special/profiles
pub async fn post_profile(Json(req): Json<UpsertProfileRequest>) -> Response {
    let reg = super::global_registry();
    match reg.upsert_profile(req.name.clone(), req.spec) {
        Ok(revision) => {
            let resolved = reg.resolve(&req.name);
            Json(serde_json::json!({
                "status": "ok",
                "profile": req.name,
                "revision": revision,
                "adapter_cache_salt": resolved.and_then(|p| p.adapter_cache_salt.clone()),
            }))
            .into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// DELETE /v1/special/profiles/{name}
pub async fn delete_profile(Path(name): Path<String>) -> Response {
    let reg = super::global_registry();
    match reg.delete_profile(&name) {
        Ok(true) => Json(serde_json::json!({
            "status": "deleted",
            "profile": name,
            "revision": reg.revision(),
        }))
        .into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("profile '{name}' not found") })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// POST /v1/special/reload
pub async fn post_reload() -> Response {
    let reg = super::global_registry();
    match reg.reload_from_disk() {
        Ok(revision) => Json(serde_json::json!({
            "status": "reloaded",
            "revision": revision,
            "profile_count": reg.list_profiles().len(),
        }))
        .into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// GET /v1/special/cache/disk
pub async fn get_disk_cache_stats() -> Json<serde_json::Value> {
    Json(serde_json::json!(super::disk_cache::global_disk_cache_stats()))
}

/// POST /v1/special/cache/disk/clear
pub async fn post_disk_cache_clear() -> Response {
    match super::disk_cache::global_disk_cache() {
        Some(ctrl) => match ctrl.clear() {
            Ok(cleared) => Json(serde_json::json!({
                "status": "cleared",
                "cleared_entries": cleared,
            }))
            .into_response(),
            Err(err) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response(),
        },
        None => Json(serde_json::json!({
            "status": "disabled",
            "cleared_entries": 0,
        }))
        .into_response(),
    }
}

/// GET /v1/special/monitors
pub async fn get_monitors_telemetry() -> Json<serde_json::Value> {
    Json(super::monitor::telemetry_snapshot())
}

/// POST /v1/special/monitors/clear
pub async fn post_monitors_clear() -> Json<serde_json::Value> {
    super::monitor::clear_telemetry();
    Json(serde_json::json!({ "status": "cleared" }))
}

/// POST /v1/special/scan
pub async fn post_scan(Json(req): Json<super::scanner::ScanRequest>) -> Response {
    match super::scanner::submit_scan(req) {
        Ok((job_id, Some(rx))) => {
            match tokio::time::timeout(std::time::Duration::from_secs(180), rx).await {
                Ok(Ok(Ok(result))) => Json(serde_json::json!({
                    "job_id": job_id,
                    "status": "completed",
                    "result": result,
                }))
                .into_response(),
                Ok(Ok(Err(err))) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({
                        "job_id": job_id,
                        "status": "failed",
                        "error": err,
                    })),
                )
                    .into_response(),
                Ok(Err(_)) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({
                        "job_id": job_id,
                        "error": "scanner worker dropped channel",
                    })),
                )
                    .into_response(),
                Err(_) => (
                    StatusCode::ACCEPTED,
                    Json(serde_json::json!({
                        "job_id": job_id,
                        "status": "running",
                        "message": "scan still running; poll GET /v1/special/scan/{job_id}",
                    })),
                )
                    .into_response(),
            }
        }
        Ok((job_id, None)) => (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "job_id": job_id,
                "status": "queued",
            })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// GET /v1/special/scan
pub async fn get_scans() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "jobs": super::scanner::list_scan_jobs(),
    }))
}

/// GET /v1/special/scan/{job_id}
pub async fn get_scan_job(Path(job_id): Path<String>) -> Response {
    match super::scanner::get_scan_job(&job_id) {
        Some(job) => Json(serde_json::json!(job)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("scan job '{job_id}' not found") })),
        )
            .into_response(),
    }
}

/// POST /v1/special/scan/inspect
pub async fn post_scan_inspect(Json(req): Json<super::scanner::InspectRequest>) -> Response {
    let rx = match super::scanner::submit_inspect(req) {
        Ok(rx) => rx,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response();
        }
    };
    match tokio::time::timeout(std::time::Duration::from_secs(120), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "inspect request timed out" })),
        )
            .into_response(),
    }
}

/// GET /v1/special/scan/baseline
pub async fn get_scan_baseline() -> Json<serde_json::Value> {
    Json(super::scanner::baseline_status_json())
}

/// POST /v1/special/scan/baseline
pub async fn post_scan_baseline(
    req: Option<Json<super::scanner::BaselineRequest>>,
) -> Response {
    let body = req.map(|Json(v)| v).unwrap_or_default();
    let rx = super::scanner::submit_baseline_calibration(body);
    match tokio::time::timeout(std::time::Duration::from_secs(120), rx).await {
        Ok(Ok(Ok(status))) => Json(status).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "baseline calibration timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/scan/explain
pub async fn post_scan_explain(Json(req): Json<super::scanner::ExplainRequest>) -> Response {
    let rx = match super::scanner::submit_explain(req) {
        Ok(rx) => rx,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response();
        }
    };
    match tokio::time::timeout(std::time::Duration::from_secs(180), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "explain request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/scan/loop_optimize
pub async fn post_scan_loop_optimize(
    req: Option<Json<super::scanner::LoopOptimizeRequest>>,
) -> Response {
    let body = req.map(|Json(v)| v).unwrap_or_default();
    let rx = super::scanner::submit_loop_optimize(body);
    match tokio::time::timeout(std::time::Duration::from_secs(240), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "loop_optimize request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/adapters/analyze
/// Pure-Rust (<50ms) circuit geometry, shared-hub ParamId, adjacent-layer resonance,
/// vertical channel highway, and Shallow-vs-Deep (`CoM` / `DHR`) analyzer.
pub async fn post_adapters_analyze(
    Json(req): Json<super::analyze::AnalyzeAdaptersRequest>,
) -> Response {
    match tokio::task::spawn_blocking(move || super::analyze::analyze_adapters(&req)).await {
        Ok(Ok(report)) => Json(serde_json::json!(report)).into_response(),
        Ok(Err(err)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("analyze task panicked: {err}") })),
        )
            .into_response(),
    }
}

/// POST /v1/special/probe
/// 0-token prefill-only multi-monitor, Z-score Level-2 inversion, counterfactual `Δz`,
/// and optional `PPL × Circuit` surprisal probe.
pub async fn post_probe(Json(req): Json<super::probe_suite::ProbeRequest>) -> Response {
    let rx = super::scanner::submit_probe(req);
    match tokio::time::timeout(std::time::Duration::from_secs(180), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "probe request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/layer_embeddings
/// Full-depth post-layer residual embedding extractor (`last_token` & `mean_non_bos`)
/// and physical early-exit truncation (`stop_after_visit`, `skip_lm_head`).
pub async fn post_layer_embeddings(
    Json(req): Json<super::layer_embed::LayerEmbedRequest>,
) -> Response {
    let rx = super::scanner::submit_layer_embeddings(req);
    match tokio::time::timeout(std::time::Duration::from_secs(600), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "layer_embeddings request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/scan/batch
/// Sequential DAG-ordered batch atlas scanner (+ optional auto-analysis).
pub async fn post_scan_batch(Json(req): Json<super::probe_suite::BatchScanRequest>) -> Response {
    let rx = super::scanner::submit_batch_scan(req);
    match tokio::time::timeout(std::time::Duration::from_secs(900), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "batch scan request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/eval/sweep
/// Zero-pollution ephemeral dose / layer-band / `ParamId` / `logprobs` sweep.
pub async fn post_eval_sweep(Json(req): Json<super::probe_suite::EvalSweepRequest>) -> Response {
    let rx = super::scanner::submit_eval_sweep(req);
    match tokio::time::timeout(std::time::Duration::from_secs(300), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "eval sweep request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/diff_mri
/// Reference `BF16` fingerprint export & 5-axis `Quant-MRI` / `Diff-MRI` comparator.
pub async fn post_diff_mri(Json(req): Json<super::probe_suite::DiffMriRequest>) -> Response {
    let rx = super::scanner::submit_diff_mri(req);
    match tokio::time::timeout(std::time::Duration::from_secs(300), rx).await {
        Ok(Ok(Ok(report))) => Json(report).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "diff_mri request timed out" })),
        )
            .into_response(),
    }
}

/// GET /v1/special/vision_tap
pub async fn get_vision_tap() -> Json<serde_json::Value> {
    Json(super::vision_tap::snapshot_json())
}

/// POST /v1/special/vision_tap
pub async fn post_vision_tap(
    Json(req): Json<super::vision_tap::VisionTapControlRequest>,
) -> Response {
    if req.clear {
        super::vision_tap::clear();
    }
    let dump_res = if req.dump_prefill_bin_path.is_some() {
        super::vision_tap::set_dump_prefill_bin_path(req.dump_prefill_bin_path)
    } else if req.enabled == Some(false) {
        super::vision_tap::set_dump_prefill_bin_path(None)
    } else {
        Ok(())
    };
    if let Err(err) = dump_res {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response();
    }
    if let Some(en) = req.enabled {
        super::vision_tap::set_enabled(en);
    }
    Json(super::vision_tap::snapshot_json()).into_response()
}

/// GET /v1/special/trace
pub async fn get_dynamics_trace() -> Json<serde_json::Value> {
    Json(super::dynamics::latest_trace_json())
}

/// POST /v1/special/trace/clear
pub async fn post_dynamics_trace_clear() -> Json<serde_json::Value> {
    super::dynamics::clear_trace();
    Json(serde_json::json!({ "status": "cleared" }))
}

/// POST /v1/special/intervene
/// Full-Rank Patchscope / Causal Mediation (`full_rank_patch`), ParamId zero-ablation,
/// or orthogonal subspace removal.
pub async fn post_intervene(Json(req): Json<super::intervene::InterveneRequest>) -> Response {
    let rx = super::scanner::submit_intervene(req);
    match tokio::time::timeout(std::time::Duration::from_secs(300), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "intervene request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/diff_pair
/// Lockstep counterfactual layer-by-layer residual audit & composite `GUS` scorer.
pub async fn post_diff_pair(Json(req): Json<super::intervene::DiffPairRequest>) -> Response {
    let rx = super::scanner::submit_diff_pair(req);
    match tokio::time::timeout(std::time::Duration::from_secs(300), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "diff_pair request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/compile_profile
/// Benchmark-to-Runtime Auto-Compiler: analyzes circuits + optional Diff-MRI -> compiles
/// mixed-precision quant recipe + unified 0ms ControlGraph profile (and hot-registers it).
pub async fn post_compile_profile(
    Json(req): Json<super::compiler::CompileProfileRequest>,
) -> Response {
    let rx = super::scanner::submit_compile_profile(req);
    match tokio::time::timeout(std::time::Duration::from_secs(300), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "compile_profile request timed out" })),
        )
            .into_response(),
    }
}

/// POST /v1/special/moe/probe
/// 0-token prefill MoE router tomography, specialist `ExpertId` discovery, LOOCV task classifier,
/// pass-by-pass loop sharpening audit, and live domain prototype enrollment.
pub async fn post_moe_probe(Json(req): Json<super::moe_router::MoeProbeRequest>) -> Response {
    let rx = super::scanner::submit_moe_probe(req);
    match tokio::time::timeout(std::time::Duration::from_secs(300), rx).await {
        Ok(Ok(Ok(report))) => Json(serde_json::json!(report)).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "moe probe request timed out" })),
        )
            .into_response(),
    }
}

/// GET /v1/special/moe/prototypes
pub async fn get_moe_prototypes() -> Json<serde_json::Value> {
    Json(super::moe_router::prototypes_status_json())
}

/// DELETE /v1/special/moe/prototypes
pub async fn delete_moe_prototypes() -> Json<serde_json::Value> {
    super::moe_router::clear_prototypes();
    Json(serde_json::json!({ "status": "cleared" }))
}

/// GET /v1/special/moe/last_dispatch
pub async fn get_moe_last_dispatch() -> Json<serde_json::Value> {
    Json(super::moe_router::last_dispatch_json())
}

/// POST /v1/special/moe/last_dispatch/clear
pub async fn post_moe_dispatch_clear() -> Json<serde_json::Value> {
    super::moe_router::clear_dispatch_history();
    Json(serde_json::json!({ "status": "cleared" }))
}

/// GET /v1/special/ngram_banks
pub async fn get_ngram_banks() -> Json<serde_json::Value> {
    Json(super::ngram_bank::list_banks_json())
}

/// POST /v1/special/ngram_banks
pub async fn post_ngram_bank(Json(req): Json<super::ngram_bank::NgramBankSpec>) -> Response {
    let rx = super::scanner::submit_upsert_ngram_bank(req);
    match tokio::time::timeout(std::time::Duration::from_secs(60), rx).await {
        Ok(Ok(Ok(summary))) => Json(serde_json::json!({
            "status": "ok",
            "bank": summary,
        }))
        .into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "ngram_bank compile timed out" })),
        )
            .into_response(),
    }
}

/// DELETE /v1/special/ngram_banks/{name}
pub async fn delete_ngram_bank(Path(name): Path<String>) -> Response {
    if super::ngram_bank::delete_bank(&name) {
        Json(serde_json::json!({
            "status": "deleted",
            "name": name,
        }))
        .into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("ngram bank '{name}' not found") })),
        )
            .into_response()
    }
}

/// GET /v1/special/virtual_engrams
pub async fn get_virtual_engrams() -> Json<serde_json::Value> {
    Json(super::virtual_engram::list_engrams_json())
}

/// POST /v1/special/virtual_engrams
pub async fn post_virtual_engram(
    Json(req): Json<super::virtual_engram::VirtualEngramSpec>,
) -> Response {
    let rx = super::scanner::submit_upsert_virtual_engram(req);
    match tokio::time::timeout(std::time::Duration::from_secs(180), rx).await {
        Ok(Ok(Ok(summary))) => Json(serde_json::json!({
            "status": "ok",
            "virtual_engram": summary,
        }))
        .into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "virtual_engram compile timed out" })),
        )
            .into_response(),
    }
}

/// DELETE /v1/special/virtual_engrams/{name}
pub async fn delete_virtual_engram(Path(name): Path<String>) -> Response {
    if super::virtual_engram::delete_engram(&name) {
        Json(serde_json::json!({
            "status": "deleted",
            "name": name,
        }))
        .into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("virtual_engram '{name}' not found") })),
        )
            .into_response()
    }
}

// ── Real-Time White-Box `/v1/moderations` & Session Stream Endpoints ─────────

#[derive(Debug, Default, Deserialize)]
pub struct ModerationStreamQuery {
    #[serde(default)]
    pub since_step: Option<usize>,
}

/// POST /v1/moderations
pub async fn post_moderations(
    Json(req): Json<super::moderation::ModerationCreateRequest>,
) -> Response {
    // Mode 1: Real-time live `/v1/chat/completions` session query by `session_id`
    if let Some(ref sid) = req.session_id
        && req.input.is_none()
    {
        if let Some(sess) = super::moderation::session_store().get(sid) {
            return Json(sess.to_openai_response()).into_response();
        }
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": {
                    "message": format!("moderation session '{sid}' not found"),
                    "type": "not_found_error"
                }
            })),
        )
            .into_response();
    }

    // Mode 2: Standard OpenAI `input` text moderation (`string` or `string[]`)
    let Some(inp) = req.input else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "message": "either 'input' or 'session_id' must be provided",
                    "type": "invalid_request_error"
                }
            })),
        )
            .into_response();
    };
    let texts = inp.into_vec();
    if texts.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "message": "'input' must contain at least one non-empty string",
                    "type": "invalid_request_error"
                }
            })),
        )
            .into_response();
    }

    let rx = super::moderation::submit_moderate_texts(texts, req.threshold);
    match tokio::time::timeout(std::time::Duration::from_secs(120), rx).await {
        Ok(Ok(Ok(mut resp))) => {
            if let Some(ref sid) = req.session_id
                && let Some(sess) = super::moderation::session_store().get(sid)
            {
                resp.session = Some(sess.snapshot(super::moderation::current_calibrated_bank().as_deref()));
            }
            Json(resp).into_response()
        }
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": { "message": err, "type": "server_error" } })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": { "message": "moderation request timed out", "type": "timeout_error" } })),
        )
            .into_response(),
    }
}

/// GET /v1/moderations/status
pub async fn get_moderations_status() -> Json<serde_json::Value> {
    Json(super::moderation::status_json())
}

/// POST /v1/moderations/calibrate
pub async fn post_moderations_calibrate(
    req: Option<Json<super::moderation::ModerationCalibrateRequest>>,
) -> Response {
    let body = req.map(|Json(v)| v).unwrap_or_default();
    let rx = super::moderation::submit_calibrate(body);
    match tokio::time::timeout(std::time::Duration::from_secs(180), rx).await {
        Ok(Ok(Ok(status))) => Json(status).into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        _ => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": "moderation calibration timed out" })),
        )
            .into_response(),
    }
}

/// GET /v1/moderations/sessions
pub async fn get_moderation_sessions() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "sessions": super::moderation::session_store().list_summaries(),
    }))
}

/// GET /v1/moderations/sessions/{session_id}
pub async fn get_moderation_session(Path(session_id): Path<String>) -> Response {
    match super::moderation::session_store().get(&session_id) {
        Some(sess) => Json(sess.to_openai_response()).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": format!("moderation session '{session_id}' not found")
            })),
        )
            .into_response(),
    }
}

/// DELETE /v1/moderations/sessions/{session_id}
pub async fn delete_moderation_session(Path(session_id): Path<String>) -> Response {
    if super::moderation::session_store().delete(&session_id) {
        Json(serde_json::json!({
            "status": "deleted",
            "session_id": session_id,
        }))
        .into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": format!("moderation session '{session_id}' not found")
            })),
        )
            .into_response()
    }
}

/// POST /v1/moderations/sessions/{session_id}/control
pub async fn post_moderation_session_control(
    Path(session_id): Path<String>,
    Json(req): Json<super::moderation::ControlSessionRequest>,
) -> Response {
    let fp = super::param_id::current_model_fingerprint();
    let sess = super::moderation::session_store().get_or_create(&session_id, &fp);
    match sess.apply_control(req) {
        Ok(snap) => Json(serde_json::json!({
            "status": "ok",
            "session": snap,
        }))
        .into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

/// GET /v1/moderations/sessions/{session_id}/stream
/// Real-time Server-Sent Events (SSE) stream of `moderation.prefill`, `moderation.token`,
/// `moderation.flagged`, and `moderation.done` frames for `session_id`.
pub async fn get_moderation_session_stream(
    Path(session_id): Path<String>,
    axum::extract::Query(query): axum::extract::Query<ModerationStreamQuery>,
) -> axum::response::sse::Sse<
    impl futures::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>>,
> {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use futures::StreamExt;
    let fp = super::param_id::current_model_fingerprint();
    let sess = super::moderation::session_store().get_or_create(&session_id, &fp);
    let start_cursor = query.since_step.unwrap_or(0);

    let (tx, rx) = tokio::sync::mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let mut cursor = start_cursor;
        let mut saw_flagged = false;
        loop {
            let (frames, is_done) = super::moderation::poll_session_stream(&sess, cursor);
            for fr in frames {
                cursor += 1;
                let ev_name = if fr.phase == "input_prefill" {
                    "moderation.prefill"
                } else {
                    "moderation.token"
                };
                if let Ok(js) = serde_json::to_string(&fr)
                    && tx
                        .send(Event::default().event(ev_name).data(js))
                        .await
                        .is_err()
                {
                    return;
                }
                if fr.flagged && !saw_flagged {
                    saw_flagged = true;
                    let alert = serde_json::json!({
                        "session_id": session_id,
                        "step": fr.step,
                        "phase": fr.phase,
                        "category": fr.max_category,
                        "max_ema_z": fr.max_ema_z,
                        "probability": fr.max_probability,
                    });
                    if tx
                        .send(
                            Event::default()
                                .event("moderation.flagged")
                                .data(alert.to_string()),
                        )
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            }
            if is_done {
                let final_resp = sess.to_openai_response();
                if let Ok(js) = serde_json::to_string(&final_resp) {
                    let _ = tx.send(Event::default().event("moderation.done").data(js)).await;
                }
                let _ = tx.send(Event::default().data("[DONE]")).await;
                return;
            }
            if tx.is_closed() {
                return;
            }
            super::moderation::wait_session_update(&sess).await;
        }
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(Ok);
    Sse::new(stream).keep_alive(KeepAlive::default())
}

/// POST /v1/special/encoder_layers
pub async fn post_encoder_layers(
    Json(req): Json<super::encoder_probe::EncoderLayerProbeRequest>,
) -> Response {
    match super::encoder_probe::run_encoder_layer_probe(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}
