// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! HTTP management endpoints for dynamic model-name profiles, adapter
//! mingling, and live config hot-reload without restarting `mlxcel-server`.

use axum::extract::Path;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use serde::Deserialize;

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
                "description": p.spec.description,
            })
        })
        .collect();
    Json(serde_json::json!({
        "revision": reg.revision(),
        "config_path": reg.config_path().map(|p| p.to_string_lossy().to_string()),
        "adapters": cfg.adapters,
        "profiles": profiles,
    }))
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
