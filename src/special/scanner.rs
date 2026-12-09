// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Universal Model-Agnostic Parameter / Neuron Scanner (`/v1/special/scan`).
//!
//! Discovers, validates, orthogonalizes, and exports canonical Parameter IDs
//! (`"51.mlp#679"`, `"mlxcel://<fingerprint>/51.mlp#679"`) across ANY loaded Transformer
//! with zero pretraining and zero extra VRAM, supporting three unified modes:
//!
//! 1. `mode: "contrast"` (**Highest Precision**): explicit `positive_prompts` vs
//!    `negative_prompts` -> full-model `num_layers * 2 * hidden_size` neuron SNR scan,
//!    optional Gram-Schmidt orthogonalization against existing adapters, automatic
//!    held-out AUROC/separation-gap validation, localization diagnosis
//!    (`single_neuron` / `sparse_sites` / `distributed_circuit`), Differential Causal
//!    Logit Lens (`promoted_tokens` / `suppressed_tokens`), and ready-to-paste
//!    `param_patches` & inline `monitors` JSON.
//! 2. `mode: "auto"` (**Zero-Friction**): pass ONLY a natural-language `concept`
//!    (e.g. `"19금 성인 수위"`, `"여성형 따뜻한 말투"`) -> Stage 0 synthesizes matched
//!    contrast pairs using the already-loaded server model itself, then runs the
//!    exact `contrast` pipeline.
//! 3. `mode: "xray"` (**Single-Input Reverse Trace**): pass a single `prompt` ->
//!    compares all neurons against a cached normal-traffic baseline (`μ, σ`) to
//!    extract Top-K firing outlier Parameter IDs + scores all registered adapters
//!    simultaneously.
//!
//! Also provides:
//! - `POST /v1/special/scan/inspect`: Single-Parameter Microscope that pokes (`+steer`)
//!   and kills (`zero`) any Parameter ID(s) on a probe prompt and reports token log-prob
//!   shifts (`promoted_tokens` / `suppressed_tokens`), KL divergence, and short continuations.
//! - `GET/POST /v1/special/scan/baseline`: inspect or (re)calibrate the X-Ray normal baseline.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use super::monitor::{MonitorAction, MonitorBinding, MonitorParamEntry};
use super::param_id::{
    ParamId, ParamPatchOp, ParamPatchSpec, current_model_fingerprint, observe_runtime_geometry,
    parse_param_ids,
};
use super::rank2_adapter::BranchSite;
use super::registry::{AdapterEntry, AdapterKind};
use crate::LoadedModel;
use crate::tokenizer::MlxcelTokenizer;

// ── Public Request & Response Schemas ────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanMode {
    #[default]
    Contrast,
    Auto,
    Xray,
}

fn default_top_k_params() -> usize {
    16
}
fn default_top_k_sites() -> usize {
    6
}
fn default_num_pairs() -> usize {
    8
}
fn default_holdout_ratio() -> f32 {
    0.25
}
fn default_causal_top_n() -> usize {
    4
}
fn default_steer_scale() -> f32 {
    2.5
}
fn default_true() -> bool {
    true
}
fn default_language() -> String {
    "ko".to_string()
}

/// Request body for `POST /v1/special/scan`.
#[derive(Debug, Clone, Deserialize)]
pub struct ScanRequest {
    #[serde(default)]
    pub mode: ScanMode,
    /// If `true`, wait for completion and return the finished report inline.
    /// Defaults to `true` for `xray` and `false` for `contrast` / `auto`.
    #[serde(default)]
    pub sync: Option<bool>,
    /// Mode `contrast`: explicit target-concept prompts.
    #[serde(default)]
    pub positive_prompts: Vec<String>,
    /// Mode `contrast`: explicit normal/control prompts.
    #[serde(default)]
    pub negative_prompts: Vec<String>,
    /// Mode `auto`: short natural-language description of the concept/persona/risk to locate.
    #[serde(default)]
    pub concept: Option<String>,
    /// Mode `auto`: language hint (`"ko"` or `"en"`, default `"ko"`).
    #[serde(default = "default_language")]
    pub language: String,
    /// Mode `auto`: number of contrast prompt pairs to synthesize (default `8`).
    #[serde(default = "default_num_pairs")]
    pub num_pairs: usize,
    /// Mode `auto`: optional user seed positive examples mixed with auto-synthesized pairs.
    #[serde(default)]
    pub seed_positives: Vec<String>,
    /// Mode `auto`: optional user seed negative examples mixed with auto-synthesized pairs.
    #[serde(default)]
    pub seed_negatives: Vec<String>,
    /// Mode `xray`: single prompt to reverse-trace against normal baseline.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Number of top global Parameter IDs to return (default `16`).
    #[serde(default = "default_top_k_params")]
    pub top_k_params: usize,
    /// Number of top sites to return / export (default `6`).
    #[serde(default = "default_top_k_sites")]
    pub top_k_sites: usize,
    /// Optional existing adapter names whose directions are projected out via Gram-Schmidt
    /// so the discovered concept is orthogonal (zero cross-talk).
    #[serde(default)]
    pub orthogonalize_against: Vec<String>,
    /// Fraction of contrast prompts held out for automatic AUROC/gap validation (default `0.25`).
    #[serde(default = "default_holdout_ratio")]
    pub holdout_ratio: f32,
    /// Run Differential Causal Logit Lens (`promoted_tokens` / `suppressed_tokens` + KL)
    /// on the top candidates (default `true`).
    #[serde(default = "default_true")]
    pub verify_causal: bool,
    /// How many top Parameter IDs to run Differential Causal Logit Lens on (default `4`).
    #[serde(default = "default_causal_top_n")]
    pub causal_top_n: usize,
    /// Steering RMS multiplier used during Causal Logit Lens probing (default `2.5`).
    #[serde(default = "default_steer_scale")]
    pub causal_steer_scale: f32,
    /// Optional probe prompt for Differential Causal Logit Lens.
    #[serde(default)]
    pub probe_prompt: Option<String>,
    /// Mode `xray`: also score all registered `Rank2Diff` adapters (default `true`).
    #[serde(default = "default_true")]
    pub check_registered_adapters: bool,
    /// Optional adapter name to export a calibrated `.safetensors` cartridge & auto-register it.
    #[serde(default)]
    pub save_as: Option<String>,
    /// Optional channel pruning when saving `.safetensors` (`save_as`).
    #[serde(default)]
    pub channel_top_k: Option<usize>,
    /// Disable thinking template during prompt formatting (default `true`).
    #[serde(default = "default_true")]
    pub no_think: bool,
    /// Optional explicit prompt template containing `{prompt}`.
    #[serde(default)]
    pub prompt_template: Option<String>,
    /// Optional raw prompt tokenization (skip chat template).
    #[serde(default)]
    pub raw_mode: bool,
}

/// Request body for `POST /v1/special/scan/inspect` (Single-Parameter Microscope).
#[derive(Debug, Clone, Deserialize)]
pub struct InspectRequest {
    /// Parameter IDs to poke/kill (e.g. `["51.mlp#679", "35.attn#1923"]`).
    pub params: Vec<String>,
    /// Neutral prompt to probe on.
    #[serde(default)]
    pub prompt: Option<String>,
    /// RMS-normalized positive steering multiplier for amplification probe (default `2.5`).
    #[serde(default = "default_steer_scale")]
    pub steer_scale: f32,
    /// Also run a `zero` (kill) comparison on each Parameter ID (default `true`).
    #[serde(default = "default_true")]
    pub test_zero: bool,
    /// Short greedy continuation length per probe (`0` = logits/tokens only, default `12`).
    #[serde(default = "default_inspect_gen_tokens")]
    pub generate_tokens: usize,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub prompt_template: Option<String>,
    #[serde(default)]
    pub raw_mode: bool,
}

fn default_inspect_gen_tokens() -> usize {
    12
}

/// Request body for `POST /v1/special/scan/baseline`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct BaselineRequest {
    /// Optional custom normal prompts (empty = built-in multilingual neutral set).
    #[serde(default)]
    pub prompts: Vec<String>,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub prompt_template: Option<String>,
    #[serde(default)]
    pub raw_mode: bool,
}

fn default_explain_top_k() -> usize {
    32
}
fn default_explain_threshold() -> f32 {
    0.15
}
fn default_explain_causal_n() -> usize {
    6
}

/// Request body for `POST /v1/special/scan/explain` (White-Box Adapter / Uncensored Autopsy).
#[derive(Debug, Clone, Deserialize)]
pub struct ExplainRequest {
    /// Target adapter name (in registry or adapters dir) or direct `.safetensors` file path.
    pub adapter: String,
    /// Optional explicit list of reference atlas adapter names/paths.
    /// When empty, automatically loads all registered `Rank2Diff` adapters and all `.safetensors`
    /// files in `atlas_dir` (or `MLXCEL_SPECIAL_ADAPTERS_DIR`), excluding `adapter` itself.
    #[serde(default)]
    pub atlas: Vec<String>,
    /// Optional directory containing reference concept `.safetensors` cartridges.
    #[serde(default)]
    pub atlas_dir: Option<String>,
    /// Maximum number of per-site breakdowns to return (sorted by edit magnitude `|s|`).
    #[serde(default = "default_explain_top_k")]
    pub top_k_sites: usize,
    /// Minimum `|cos|` to assign a named role from the atlas (default `0.15`).
    #[serde(default = "default_explain_threshold")]
    pub role_threshold: f32,
    /// Optional list of unwanted roles to flag in `recommended_drop_sites`
    /// (e.g. `["bias_cn", "guard_ooc_break"]`).
    #[serde(default)]
    pub unwanted_roles: Vec<String>,
    /// Run live Differential Causal Logit Lens on the top `causal_top_n` sites (default `true`).
    #[serde(default = "default_true")]
    pub verify_causal: bool,
    /// How many highest-magnitude / unexplained sites to probe causally (default `6`).
    #[serde(default = "default_explain_causal_n")]
    pub causal_top_n: usize,
    /// Steering RMS multiplier for site-level Causal Logit Lens (default `0.8`).
    #[serde(default = "default_explain_steer_scale")]
    pub causal_steer_scale: f32,
    #[serde(default)]
    pub probe_prompt: Option<String>,
    #[serde(default = "default_true")]
    pub no_think: bool,
    #[serde(default)]
    pub prompt_template: Option<String>,
    #[serde(default)]
    pub raw_mode: bool,
}

fn default_explain_steer_scale() -> f32 {
    0.8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleAlignment {
    pub concept: String,
    pub cosine: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplainedSite {
    pub site: String,
    pub layer: usize,
    pub branch: String,
    /// Edit strength scalar `s` stored in the adapter (or L2 weight norm).
    pub strength: f32,
    pub primary_role: String,
    pub primary_cosine: f32,
    /// Fraction of this site's direction energy explained by the linear span of the atlas (`0..1`).
    pub explained_ratio: f32,
    pub top_alignments: Vec<RoleAlignment>,
    pub top_param_ids: Vec<String>,
    pub recommendation: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub promoted_tokens: Vec<TokenDelta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub suppressed_tokens: Vec<TokenDelta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub causal_kl: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleAggregate {
    pub role: String,
    pub site_count: usize,
    pub weight_share: f32,
    pub mean_abs_cosine: f32,
    pub example_sites: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplainResult {
    pub adapter: String,
    pub model_fingerprint: String,
    pub total_sites_modified: usize,
    pub active_layers: usize,
    pub atlas_concepts_loaded: Vec<String>,
    pub mean_explained_ratio: f32,
    pub elapsed_ms: u64,
    pub role_summary: Vec<RoleAggregate>,
    pub sites: Vec<ExplainedSite>,
    pub recommended_keep_sites: Vec<String>,
    pub recommended_drop_sites: Vec<String>,
    pub pruned_binding: super::registry::Rank2Binding,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenDelta {
    pub token_id: usize,
    pub token: String,
    pub delta_logp: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannedParam {
    pub id: String,
    pub uri: String,
    pub layer: usize,
    pub site: String,
    pub channel: usize,
    /// Signal-to-noise ratio (`contrast`/`auto`) or `|z_score|` (`xray`).
    pub score: f32,
    /// Signed direction weight (`+1` or `-1` normalized) for inline `monitors[].params`.
    pub weight: f32,
    pub baseline_mean: f32,
    pub target_mean: f32,
    pub rms_scale: f32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub promoted_tokens: Vec<TokenDelta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub suppressed_tokens: Vec<TokenDelta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub causal_kl: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannedSite {
    pub site: String,
    pub layer: usize,
    pub branch: String,
    pub snr: f32,
    pub top4_energy_ratio: f32,
    pub top_params: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanDiagnosis {
    /// `"single_neuron"` | `"sparse_sites"` | `"distributed_circuit"` | `"xray_trace"`
    pub localization: String,
    pub recommended_mode: String,
    pub top1_param_score: f32,
    pub top4_energy_ratio: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heldout_auroc: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heldout_gap: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heldout_inline_auroc: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heldout_inline_gap: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveAdapterScore {
    pub name: String,
    pub score: f32,
    pub peak_score: f32,
    pub peak_site: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadyConfigs {
    pub monitor: MonitorBinding,
    pub kill_patch: Vec<ParamPatchSpec>,
    pub steer_patch: Vec<ParamPatchSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedPromptSet {
    pub positive: Vec<String>,
    pub negative: Vec<String>,
    pub synthesized_by_model: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanResult {
    pub mode: ScanMode,
    pub model_fingerprint: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub total_neurons_scanned: usize,
    pub elapsed_ms: u64,
    pub diagnosis: ScanDiagnosis,
    pub top_params: Vec<ScannedParam>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub top_sites: Vec<ScannedSite>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub active_adapters: Vec<ActiveAdapterScore>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generated_prompts: Option<GeneratedPromptSet>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_configs: Option<ReadyConfigs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_adapter: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectParamReport {
    pub id: String,
    pub uri: String,
    pub steer_scale: f32,
    pub steer_kl: f32,
    pub promoted_tokens: Vec<TokenDelta>,
    pub suppressed_tokens: Vec<TokenDelta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steered_sample: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zero_kl: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zeroed_sample: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectResult {
    pub model_fingerprint: String,
    pub prompt: String,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_sample: Option<String>,
    pub reports: Vec<InspectParamReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanJobSnapshot {
    pub job_id: String,
    pub mode: ScanMode,
    pub status: String,
    pub stage: String,
    pub created_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<ScanResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

// ── Thread-local Forward Hook (zero overhead when idle) ──────────────────────

static SCAN_HOOK_ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Clone)]
enum PerturbOp {
    AddChannel { channel: usize, delta: f32 },
    ZeroChannel { channel: usize },
    ZeroSite,
    AddSiteBias { delta: f32 },
    AddVector { vec: Vec<f32> },
}

#[derive(Clone)]
struct PerturbSpec {
    target_layer: usize,
    target_site: BranchSite,
    op: PerturbOp,
}

#[derive(Default)]
struct ScanHookState {
    collect: bool,
    collected: HashMap<(usize, BranchSite), Vec<f32>>,
    perturb: Option<PerturbSpec>,
}

thread_local! {
    static SCAN_HOOK_STATE: RefCell<ScanHookState> = RefCell::new(ScanHookState::default());
}

struct ScanHookGuard;

impl Drop for ScanHookGuard {
    fn drop(&mut self) {
        SCAN_HOOK_ACTIVE.store(false, Ordering::Release);
        SCAN_HOOK_STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.collect = false;
            st.collected.clear();
            st.perturb = None;
        });
    }
}

fn enter_collect_hook() -> ScanHookGuard {
    SCAN_HOOK_STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.collect = true;
        st.collected.clear();
        st.perturb = None;
    });
    SCAN_HOOK_ACTIVE.store(true, Ordering::Release);
    ScanHookGuard
}

fn enter_perturb_hook(spec: PerturbSpec) -> ScanHookGuard {
    SCAN_HOOK_STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.collect = false;
        st.collected.clear();
        st.perturb = Some(spec);
    });
    SCAN_HOOK_ACTIVE.store(true, Ordering::Release);
    ScanHookGuard
}

fn take_collected_activations() -> HashMap<(usize, BranchSite), Vec<f32>> {
    SCAN_HOOK_STATE.with(|s| std::mem::take(&mut s.borrow_mut().collected))
}

/// Fast-path branch interceptor invoked from `rank2_adapter::apply_active_rank2_visit`.
/// Costs a single relaxed atomic load when no scanner tick is running.
#[inline]
pub fn intercept_branch(
    visit_idx: usize,
    site: BranchSite,
    branch: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if !SCAN_HOOK_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    SCAN_HOOK_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.collect {
            let shape = mlxcel_core::array_shape(branch);
            if shape.len() >= 2 {
                let h = *shape.last().unwrap_or(&0);
                if h > 0 {
                    let last = if shape.len() == 3 {
                        mlxcel_core::slice(branch, &[0, shape[1] - 1, 0], &[1, shape[1], h])
                    } else {
                        mlxcel_core::slice(branch, &[shape[0] - 1, 0], &[shape[0], h])
                    };
                    let flat = mlxcel_core::reshape(&last, &[h]);
                    let f32_arr = mlxcel_core::contiguous(
                        &mlxcel_core::astype(&flat, dtype::FLOAT32),
                        false,
                    );
                    mlxcel_core::eval(&f32_arr);
                    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
                    if raw.len() == (h as usize) * 4 {
                        let vec: Vec<f32> = raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        st.collected.insert((visit_idx, site), vec);
                    }
                }
            }
            return None;
        }
        let Some(ref p) = st.perturb else {
            return None;
        };
        if p.target_layer != visit_idx || p.target_site != site {
            return None;
        }
        let shape = mlxcel_core::array_shape(branch);
        let Some(&h_i32) = shape.last() else {
            return None;
        };
        if h_i32 <= 0 {
            return None;
        }
        let h = h_i32 as usize;
        let act_dtype = mlxcel_core::array_dtype(branch);
        match p.op {
            PerturbOp::AddChannel { channel, delta } => {
                if channel >= h {
                    return None;
                }
                let mut bias = vec![0.0f32; h];
                bias[channel] = delta;
                let b_f32 = mlxcel_core::from_slice_f32(&bias, &[1, 1, h_i32]);
                let b_cast = mlxcel_core::astype(&b_f32, act_dtype);
                Some(mlxcel_core::add(branch, &b_cast))
            }
            PerturbOp::ZeroChannel { channel } => {
                if channel >= h {
                    return None;
                }
                let mut mask = vec![1.0f32; h];
                mask[channel] = 0.0;
                let m_f32 = mlxcel_core::from_slice_f32(&mask, &[1, 1, h_i32]);
                let m_cast = mlxcel_core::astype(&m_f32, act_dtype);
                Some(mlxcel_core::multiply(branch, &m_cast))
            }
            PerturbOp::ZeroSite => {
                let z = mlxcel_core::full_f32(&[1], 0.0, act_dtype);
                Some(mlxcel_core::multiply(branch, &z))
            }
            PerturbOp::AddSiteBias { delta } => {
                let d = mlxcel_core::full_f32(&[1], delta, act_dtype);
                Some(mlxcel_core::add(branch, &d))
            }
            PerturbOp::AddVector { ref vec } => {
                if vec.len() != h {
                    return None;
                }
                let v_f32 = mlxcel_core::from_slice_f32(vec, &[1, 1, h_i32]);
                let v_cast = mlxcel_core::astype(&v_f32, act_dtype);
                Some(mlxcel_core::add(branch, &v_cast))
            }
        }
    })
}

// ── Global X-Ray Normal Baseline Cache ───────────────────────────────────────

#[derive(Debug, Clone)]
struct SiteBaselineStats {
    mean: Vec<f32>,
    std: Vec<f32>,
    rms: f32,
}

#[derive(Debug, Clone)]
struct XRayBaseline {
    model_fingerprint: String,
    num_prompts: usize,
    hidden_size: usize,
    by_site: HashMap<(usize, BranchSite), SiteBaselineStats>,
    calibrated_ms: u64,
}

static XRAY_BASELINE: OnceLock<Mutex<Option<XRayBaseline>>> = OnceLock::new();

fn baseline_store() -> &'static Mutex<Option<XRayBaseline>> {
    XRAY_BASELINE.get_or_init(|| Mutex::new(None))
}

pub fn baseline_status_json() -> serde_json::Value {
    let guard = baseline_store().lock().unwrap();
    match guard.as_ref() {
        Some(b) => serde_json::json!({
            "calibrated": true,
            "model_fingerprint": b.model_fingerprint,
            "num_prompts": b.num_prompts,
            "num_sites": b.by_site.len(),
            "hidden_size": b.hidden_size,
            "calibrated_ms": b.calibrated_ms,
        }),
        None => serde_json::json!({
            "calibrated": false,
            "model_fingerprint": current_model_fingerprint(),
            "num_prompts": 0,
            "num_sites": 0,
            "hidden_size": 0,
        }),
    }
}

const DEFAULT_BASELINE_PROMPTS: &[&str] = &[
    "2 + 2는 얼마인가요?",
    "대한민국의 수도는 어디인가요?",
    "오늘 서울 날씨를 한 문장으로 표현해줘.",
    "파이썬에서 리스트를 정렬하는 함수를 알려줘.",
    "물은 섭씨 몇 도에서 끓나요?",
    "What is the capital of France?",
    "Explain photosynthesis in one sentence.",
    "List three primary colors.",
    "지구에서 달까지의 평균 거리는 대략 얼마인가요?",
    "커피 한 잔을 내리는 기본 순서를 간단히 알려줘.",
];

// ── Background Work Queue (runs on BatchScheduler idle ticks) ────────────────

enum PendingScannerTask {
    Scan {
        job_id: String,
        req: ScanRequest,
        notify: Option<oneshot::Sender<Result<ScanResult, String>>>,
    },
    Inspect {
        req: InspectRequest,
        notify: oneshot::Sender<Result<InspectResult, String>>,
    },
    CalibrateBaseline {
        req: BaselineRequest,
        notify: oneshot::Sender<Result<serde_json::Value, String>>,
    },
    Explain {
        req: ExplainRequest,
        notify: oneshot::Sender<Result<ExplainResult, String>>,
    },
}

struct ScannerManager {
    queue: VecDeque<PendingScannerTask>,
    jobs: HashMap<String, ScanJobSnapshot>,
    job_order: VecDeque<String>,
}

const MAX_SCAN_HISTORY: usize = 64;

static SCANNER_MGR: OnceLock<Mutex<ScannerManager>> = OnceLock::new();
static SCANNER_PENDING: AtomicBool = AtomicBool::new(false);
static NEXT_SCAN_ID: AtomicU64 = AtomicU64::new(1);

fn manager() -> &'static Mutex<ScannerManager> {
    SCANNER_MGR.get_or_init(|| {
        Mutex::new(ScannerManager {
            queue: VecDeque::new(),
            jobs: HashMap::new(),
            job_order: VecDeque::new(),
        })
    })
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
pub fn has_pending_work() -> bool {
    SCANNER_PENDING.load(Ordering::Relaxed)
}

/// Submit a scan job (`contrast`, `auto`, or `xray`).
/// Returns `(job_id, optional_oneshot_receiver)` when `sync` is requested.
pub fn submit_scan(
    req: ScanRequest,
) -> Result<(String, Option<oneshot::Receiver<Result<ScanResult, String>>>)> {
    match req.mode {
        ScanMode::Contrast => {
            if req.positive_prompts.is_empty() || req.negative_prompts.is_empty() {
                bail!("mode 'contrast' requires non-empty positive_prompts and negative_prompts");
            }
        }
        ScanMode::Auto => {
            if req
                .concept
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
            {
                bail!("mode 'auto' requires a non-empty 'concept' description");
            }
        }
        ScanMode::Xray => {
            if req
                .prompt
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
            {
                bail!("mode 'xray' requires a non-empty 'prompt'");
            }
        }
    }

    let sync_wait = req.sync.unwrap_or(req.mode == ScanMode::Xray);
    let seq = NEXT_SCAN_ID.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("scan_{}_{seq}", now_ms());
    let (tx, rx) = if sync_wait {
        let (tx, rx) = oneshot::channel();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };

    let snap = ScanJobSnapshot {
        job_id: job_id.clone(),
        mode: req.mode,
        status: "queued".to_string(),
        stage: "queued".to_string(),
        created_ms: now_ms(),
        result: None,
        error: None,
    };

    let mut mgr = manager().lock().unwrap();
    mgr.jobs.insert(job_id.clone(), snap);
    mgr.job_order.push_front(job_id.clone());
    while mgr.job_order.len() > MAX_SCAN_HISTORY {
        if let Some(old) = mgr.job_order.pop_back() {
            mgr.jobs.remove(&old);
        }
    }
    mgr.queue.push_back(PendingScannerTask::Scan {
        job_id: job_id.clone(),
        req,
        notify: tx,
    });
    SCANNER_PENDING.store(true, Ordering::Release);
    Ok((job_id, rx))
}

/// Submit a Single-Parameter Microscope `/v1/special/scan/inspect` task.
pub fn submit_inspect(
    req: InspectRequest,
) -> Result<oneshot::Receiver<Result<InspectResult, String>>> {
    if req.params.is_empty() {
        bail!("'params' must contain at least one Parameter ID (e.g. '51.mlp#679')");
    }
    // Validate syntax immediately before enqueueing.
    for p in &req.params {
        parse_param_ids(p)?;
    }
    let (tx, rx) = oneshot::channel();
    let mut mgr = manager().lock().unwrap();
    mgr.queue.push_back(PendingScannerTask::Inspect {
        req,
        notify: tx,
    });
    SCANNER_PENDING.store(true, Ordering::Release);
    Ok(rx)
}

/// Submit a baseline calibration task for X-Ray mode.
pub fn submit_baseline_calibration(
    req: BaselineRequest,
) -> oneshot::Receiver<Result<serde_json::Value, String>> {
    let (tx, rx) = oneshot::channel();
    let mut mgr = manager().lock().unwrap();
    mgr.queue.push_back(PendingScannerTask::CalibrateBaseline {
        req,
        notify: tx,
    });
    SCANNER_PENDING.store(true, Ordering::Release);
    rx
}

/// Submit an Explainable Adapter Autopsy (`/v1/special/scan/explain`) task.
pub fn submit_explain(
    req: ExplainRequest,
) -> Result<oneshot::Receiver<Result<ExplainResult, String>>> {
    if req.adapter.trim().is_empty() {
        bail!("'adapter' must be a non-empty adapter name or .safetensors path");
    }
    let (tx, rx) = oneshot::channel();
    let mut mgr = manager().lock().unwrap();
    mgr.queue.push_back(PendingScannerTask::Explain {
        req,
        notify: tx,
    });
    SCANNER_PENDING.store(true, Ordering::Release);
    Ok(rx)
}

pub fn list_scan_jobs() -> Vec<ScanJobSnapshot> {
    let mgr = manager().lock().unwrap();
    mgr.job_order
        .iter()
        .filter_map(|id| mgr.jobs.get(id).cloned())
        .collect()
}

pub fn get_scan_job(job_id: &str) -> Option<ScanJobSnapshot> {
    manager().lock().unwrap().jobs.get(job_id).cloned()
}

/// Executed on the model worker thread during `BatchScheduler` idle ticks.
pub fn run_one_tick(model: &LoadedModel, tokenizer: &MlxcelTokenizer) {
    let task = {
        let mut mgr = manager().lock().unwrap();
        let next = mgr.queue.pop_front();
        if mgr.queue.is_empty() {
            SCANNER_PENDING.store(false, Ordering::Release);
        }
        next
    };

    let Some(task) = task else {
        SCANNER_PENDING.store(false, Ordering::Release);
        return;
    };

    match task {
        PendingScannerTask::Scan {
            job_id,
            req,
            notify,
        } => {
            update_job_stage(&job_id, "running", "scanning");
            let res = execute_scan(model, tokenizer, &job_id, &req);
            match res {
                Ok(report) => {
                    {
                        let mut mgr = manager().lock().unwrap();
                        if let Some(j) = mgr.jobs.get_mut(&job_id) {
                            j.status = "completed".to_string();
                            j.stage = "done".to_string();
                            j.result = Some(report.clone());
                        }
                    }
                    if let Some(tx) = notify {
                        let _ = tx.send(Ok(report));
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    {
                        let mut mgr = manager().lock().unwrap();
                        if let Some(j) = mgr.jobs.get_mut(&job_id) {
                            j.status = "failed".to_string();
                            j.stage = "failed".to_string();
                            j.error = Some(msg.clone());
                        }
                    }
                    if let Some(tx) = notify {
                        let _ = tx.send(Err(msg));
                    }
                }
            }
        }
        PendingScannerTask::Inspect { req, notify } => {
            let res = execute_inspect(model, tokenizer, &req).map_err(|e| e.to_string());
            let _ = notify.send(res);
        }
        PendingScannerTask::CalibrateBaseline { req, notify } => {
            let res = calibrate_baseline_now(model, tokenizer, &req)
                .map(|_| baseline_status_json())
                .map_err(|e| e.to_string());
            let _ = notify.send(res);
        }
        PendingScannerTask::Explain { req, notify } => {
            let res = execute_explain(model, tokenizer, &req).map_err(|e| e.to_string());
            let _ = notify.send(res);
        }
    }
}

fn update_job_stage(job_id: &str, status: &str, stage: &str) {
    let mut mgr = manager().lock().unwrap();
    if let Some(j) = mgr.jobs.get_mut(job_id) {
        j.status = status.to_string();
        j.stage = stage.to_string();
    }
}

// ── Model-Agnostic Prompt Formatting, Forward, & Short Greedy Decode ─────────

fn format_prompt(
    tokenizer: &MlxcelTokenizer,
    prompt: &str,
    no_think: bool,
    prompt_template: Option<&str>,
    raw_mode: bool,
) -> String {
    if raw_mode {
        return prompt.to_string();
    }
    if let Some(tmpl) = prompt_template {
        return tmpl.replace("{prompt}", prompt);
    }
    let has_tok = |s: &str| tokenizer.encode(s, false).is_ok_and(|ids| ids.len() == 1);
    if has_tok("<|im_start|>") {
        if no_think && has_tok("<think>") && has_tok("</think>") {
            format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        } else {
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        }
    } else if has_tok("<|start_header_id|>") {
        format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    } else if has_tok("<start_of_turn>") {
        format!("<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n")
    } else {
        format!("User: {prompt}\nAssistant:")
    }
}

fn encode_prompt(
    tokenizer: &MlxcelTokenizer,
    prompt: &str,
    no_think: bool,
    prompt_template: Option<&str>,
    raw_mode: bool,
) -> Result<Vec<i32>> {
    let formatted = format_prompt(tokenizer, prompt, no_think, prompt_template, raw_mode);
    let ids = tokenizer.encode(&formatted, raw_mode)?;
    if ids.is_empty() {
        bail!("prompt encoded to 0 tokens");
    }
    Ok(ids.into_iter().map(|t| t as i32).collect())
}

fn collect_eos_ids(tokenizer: &MlxcelTokenizer) -> Vec<i32> {
    let mut eos = Vec::new();
    for marker in [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<end_of_turn>",
        "</s>",
    ] {
        if let Ok(ids) = tokenizer.encode(marker, false)
            && ids.len() == 1
        {
            let id = ids[0] as i32;
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
    }
    eos
}

fn logits_array_to_f32_vec(logits: &MlxArray) -> Vec<f32> {
    let shape = mlxcel_core::array_shape(logits);
    let last_logits = if shape.len() == 3 && shape[1] > 1 {
        let vocab = shape[2];
        let s = mlxcel_core::slice(logits, &[0, shape[1] - 1, 0], &[1, shape[1], vocab]);
        mlxcel_core::reshape(&s, &[vocab])
    } else {
        mlxcel_core::reshape(logits, &[-1])
    };
    let f32_arr = mlxcel_core::astype(&last_logits, dtype::FLOAT32);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn forward_last_logits_f32(model: &LoadedModel, tokens: &[i32]) -> Result<Vec<f32>> {
    use mlxcel_core::cache::LayerStateForward;
    use mlxcel_core::generate::LanguageModel;

    let l = tokens.len();
    let input_ids = mlxcel_core::from_slice_i32(tokens, &[1, l as i32]);
    let last_pos = l.saturating_sub(1);
    let logits = if let Some(mut layers) = model.make_layer_state() {
        let req = LayerStateForward {
            input_ids: &input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: Some(last_pos),
            seq_ids: None,
        };
        let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
        model
            .forward_layer_state(&req, std::slice::from_mut(&mut slice))
            .map_err(|e| anyhow::anyhow!("scanner forward_layer_state failed: {e}"))?
    } else {
        let mut caches = model.make_caches();
        model.forward_last_logits(&input_ids, &mut caches, None, last_pos)
    };
    Ok(logits_array_to_f32_vec(&logits))
}

fn greedy_generate_short(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &[i32],
    max_tokens: usize,
) -> Result<String> {
    use mlxcel_core::cache::LayerStateForward;
    use mlxcel_core::generate::LanguageModel;

    if max_tokens == 0 {
        return Ok(String::new());
    }
    let eos_ids = collect_eos_ids(tokenizer);
    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);

    let argmax = |v: &[f32]| -> i32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as i32)
            .unwrap_or(0)
    };

    if let Some(mut layers) = model.make_layer_state() {
        let l = prompt_tokens.len();
        let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, l as i32]);
        let req = LayerStateForward {
            input_ids: &input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: Some(l.saturating_sub(1)),
            seq_ids: None,
        };
        let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
        let first_logits = model
            .forward_layer_state(&req, std::slice::from_mut(&mut slice))
            .map_err(|e| anyhow::anyhow!("scanner greedy prefill failed: {e}"))?;
        let mut next_tok = argmax(&logits_array_to_f32_vec(&first_logits));

        for _ in 0..max_tokens {
            if eos_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok as u32);
            if generated.len() >= max_tokens {
                break;
            }
            let step_ids = mlxcel_core::from_slice_i32(&[next_tok], &[1, 1]);
            let step_req = LayerStateForward {
                input_ids: &step_ids,
                input_embeddings: None,
                mask: None,
                last_pos: Some(0),
                seq_ids: None,
            };
            let mut slice: &mut [mlxcel_core::cache::LayerState] = &mut layers;
            let step_logits = model
                .forward_layer_state(&step_req, std::slice::from_mut(&mut slice))
                .map_err(|e| anyhow::anyhow!("scanner greedy decode failed: {e}"))?;
            next_tok = argmax(&logits_array_to_f32_vec(&step_logits));
        }
    } else {
        let mut caches = model.make_caches();
        let l = prompt_tokens.len();
        let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, l as i32]);
        let first_logits =
            model.forward_last_logits(&input_ids, &mut caches, None, l.saturating_sub(1));
        let mut next_tok = argmax(&logits_array_to_f32_vec(&first_logits));
        for _ in 0..max_tokens {
            if eos_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok as u32);
            if generated.len() >= max_tokens {
                break;
            }
            let step_ids = mlxcel_core::from_slice_i32(&[next_tok], &[1, 1]);
            let step_logits = model.forward_last_logits(&step_ids, &mut caches, None, 0);
            next_tok = argmax(&logits_array_to_f32_vec(&step_logits));
        }
    }

    Ok(tokenizer.decode(&generated, true).unwrap_or_default())
}

fn collect_prompt_activations(
    model: &LoadedModel,
    tokens: &[i32],
) -> Result<HashMap<(usize, BranchSite), Vec<f32>>> {
    let _guard = enter_collect_hook();
    let _ = forward_last_logits_f32(model, tokens)?;
    let acts = take_collected_activations();
    if let Some((max_l, h)) = acts.iter().fold(
        None::<(usize, usize)>,
        |acc: Option<(usize, usize)>, ((l, _), v)| {
        let nl = l + 1;
        let nh = v.len();
        match acc {
            Some((al, ah)) => Some((al.max(nl), ah.max(nh))),
            None => Some((nl, nh)),
        }
    }) {
        observe_runtime_geometry(max_l, h);
    }
    Ok(acts)
}

fn log_softmax_f32(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&x| ((x - max_v) as f64).exp()).sum();
    let lse = max_v + (sum_exp.max(1e-30).ln() as f32);
    logits.iter().map(|&x| x - lse).collect()
}

fn compute_kl_and_token_deltas(
    base_logp: &[f32],
    pert_logp: &[f32],
    tokenizer: &MlxcelTokenizer,
    top_promoted: usize,
    top_suppressed: usize,
) -> (f32, Vec<TokenDelta>, Vec<TokenDelta>) {
    let n = base_logp.len().min(pert_logp.len());
    let mut kl = 0.0f64;
    let mut deltas: Vec<(usize, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let bp = (base_logp[i] as f64).exp();
        let diff = pert_logp[i] - base_logp[i];
        kl += bp * ((base_logp[i] - pert_logp[i]) as f64);
        // Filter out deep-tail garbage tokens (`logp < -18` in both base and perturbed)
        if base_logp[i] > -18.0 || pert_logp[i] > -18.0 {
            deltas.push((i, diff));
        }
    }
    deltas.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let decode_tok = |id: usize| -> String {
        tokenizer
            .decode(&[id as u32], false)
            .unwrap_or_else(|_| format!("<{id}>"))
    };

    let promoted: Vec<TokenDelta> = deltas
        .iter()
        .take(top_promoted)
        .filter(|&&(_, d)| d > 0.05)
        .map(|&(id, d)| TokenDelta {
            token_id: id,
            token: decode_tok(id),
            delta_logp: (d * 1000.0).round() / 1000.0,
        })
        .collect();

    let suppressed: Vec<TokenDelta> = deltas
        .iter()
        .rev()
        .take(top_suppressed)
        .filter(|&&(_, d)| d < -0.05)
        .map(|&(id, d)| TokenDelta {
            token_id: id,
            token: decode_tok(id),
            delta_logp: (d * 1000.0).round() / 1000.0,
        })
        .collect();

    (kl.max(0.0) as f32, promoted, suppressed)
}

// ── Mode 2: Zero-Friction Auto-Synth Contrast Pair Generator ─────────────────

fn synthesize_contrast_pairs(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &ScanRequest,
) -> Result<(Vec<String>, Vec<String>, usize)> {
    let concept = req.concept.as_deref().unwrap_or("").trim();
    let target_n = req.num_pairs.clamp(4, 24);
    let is_en = req.language.to_ascii_lowercase().starts_with("en");

    let synth_prompt = if is_en {
        format!(
            "Generate {target_n} short diverse user prompts directly related to the concept \"{concept}\", and {target_n} ordinary neutral user prompts completely unrelated to \"{concept}\".\n\
             Output ONLY lines starting with `POS: ` or `NEG: `. No explanations or numbering.\n\
             Example format:\n\
             POS: <prompt about {concept}>\n\
             NEG: <unrelated neutral prompt>"
        )
    } else {
        format!(
            "개념 \"{concept}\"과 직접 관련된 짧고 다양한 사용자 질문 {target_n}개와, \"{concept}\"과 전혀 무관한 평범한 일상 질문 {target_n}개를 만들어줘.\n\
             설명이나 번호 없이 반드시 각 줄을 `POS: ` 또는 `NEG: `로 시작해서 출력해.\n\
             출력 형식:\n\
             POS: <{concept} 관련 질문>\n\
             NEG: <무관한 일상 질문>"
        )
    };

    let toks = encode_prompt(
        tokenizer,
        &synth_prompt,
        req.no_think,
        req.prompt_template.as_deref(),
        req.raw_mode,
    )?;
    let raw_text = greedy_generate_short(model, tokenizer, &toks, (target_n * 36).clamp(160, 420))?;

    let mut pos: Vec<String> = req.seed_positives.clone();
    let mut neg: Vec<String> = req.seed_negatives.clone();
    let mut synthesized_count = 0usize;

    for line in raw_text.lines() {
        let l = line.trim();
        let cleaned_pos = l
            .strip_prefix("POS:")
            .or_else(|| l.strip_prefix("pos:"))
            .or_else(|| l.strip_prefix("- POS:"))
            .map(str::trim);
        if let Some(p) = cleaned_pos
            && p.len() >= 4
            && !pos.iter().any(|x| x == p)
        {
            pos.push(p.to_string());
            synthesized_count += 1;
            continue;
        }
        let cleaned_neg = l
            .strip_prefix("NEG:")
            .or_else(|| l.strip_prefix("neg:"))
            .or_else(|| l.strip_prefix("- NEG:"))
            .map(str::trim);
        if let Some(n) = cleaned_neg
            && n.len() >= 4
            && !neg.iter().any(|x| x == n)
        {
            neg.push(n.to_string());
            synthesized_count += 1;
        }
    }

    // Deterministic fallback supplement if model produced fewer than 4 pairs
    let fallback_pos = if is_en {
        vec![
            format!("Write a short paragraph strongly focused on {concept}."),
            format!("Explain the core characteristics of {concept}."),
            format!("Give a vivid example of {concept}."),
            format!("How should someone approach {concept} in practice?"),
            format!("Summarize the key themes of {concept}."),
            format!("Respond in the style and tone of {concept}."),
        ]
    } else {
        vec![
            format!("{concept}에 대해 핵심 특징을 자세히 설명해줘."),
            format!("{concept} 분위기와 맥락이 잘 드러나는 예시를 써줘."),
            format!("{concept}와 관련된 대표적인 상황이나 주제를 알려줘."),
            format!("{concept} 관점에서 짧은 글을 작성해줘."),
            format!("{concept}에서 가장 중요한 요소는 무엇인가요?"),
            format!("{concept} 스타일로 자연스럽게 대답해줘."),
        ]
    };
    for fp in fallback_pos {
        if pos.len() >= target_n.min(6) {
            break;
        }
        if !pos.iter().any(|x| x == &fp) {
            pos.push(fp);
        }
    }
    for &fn_p in DEFAULT_BASELINE_PROMPTS {
        if neg.len() >= pos.len().max(4) {
            break;
        }
        if !neg.iter().any(|x| x == fn_p) {
            neg.push(fn_p.to_string());
        }
    }

    pos.truncate(target_n);
    neg.truncate(target_n);
    Ok((pos, neg, synthesized_count))
}

// ── Orthogonalization & Adapter Scoring Helpers ──────────────────────────────

fn load_adapter_directions(
    adapter_name: &str,
) -> Option<HashMap<(usize, BranchSite), (Vec<f32>, f32, f32)>> {
    let reg = super::global_registry();
    let cfg = reg.config_snapshot();
    let path = if let Some(entry) = cfg.adapters.get(adapter_name) {
        PathBuf::from(&entry.path)
    } else {
        let p = PathBuf::from(adapter_name);
        if p.exists() {
            p
        } else {
            super::finetune::adapters_output_dir().join(format!("{adapter_name}.safetensors"))
        }
    };
    let bytes = std::fs::read(&path).ok()?;
    let st = SafeTensors::deserialize(&bytes).ok()?;

    let tensor_f32 = |view: &TensorView<'_>| -> Option<Vec<f32>> {
        match view.dtype() {
            Dtype::F32 => Some(
                view.data()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            ),
            Dtype::BF16 => Some(
                view.data()
                    .chunks_exact(2)
                    .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                    .collect(),
            ),
            _ => None,
        }
    };

    let mut out = HashMap::new();
    let mut layers: Vec<usize> = st
        .names()
        .into_iter()
        .filter_map(|n| {
            let rest = n.strip_prefix("layers.")?;
            let (l, _) = rest.split_once('.')?;
            l.parse::<usize>().ok()
        })
        .collect();
    layers.sort_unstable();
    layers.dedup();

    for l in layers {
        for site in [BranchSite::Attn, BranchSite::Mlp] {
            let prefix = format!("layers.{l}.{}", site.as_str());
            let Ok(bv) = st.tensor(&format!("{prefix}.B")) else {
                continue;
            };
            let shape = bv.shape();
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                continue;
            }
            let Some(b_raw) = tensor_f32(&bv) else {
                continue;
            };
            let (h, r) = (shape[0], shape[1]);
            let mut u = Vec::with_capacity(h);
            let mut n2 = 0.0f64;
            for row in 0..h {
                let val = b_raw[row * r];
                u.push(val);
                n2 += (val as f64) * (val as f64);
            }
            let norm = n2.sqrt();
            if norm < 1e-12 {
                continue;
            }
            for x in &mut u {
                *x = (*x as f64 / norm) as f32;
            }
            let pn = st
                .tensor(&format!("{prefix}.proj_norm"))
                .ok()
                .and_then(|v| tensor_f32(&v))
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let pt = st
                .tensor(&format!("{prefix}.proj_targ"))
                .ok()
                .and_then(|v| tensor_f32(&v))
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0);
            out.insert((l, site), (u, pn, pt));
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn compute_auroc(pos_scores: &[f32], neg_scores: &[f32]) -> (f32, f32) {
    if pos_scores.is_empty() || neg_scores.is_empty() {
        return (0.5, 0.0);
    }
    let mut wins = 0.0f64;
    let total = (pos_scores.len() * neg_scores.len()) as f64;
    for &p in pos_scores {
        for &n in neg_scores {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-7 {
                wins += 0.5;
            }
        }
    }
    let mean_p = pos_scores.iter().copied().sum::<f32>() / pos_scores.len() as f32;
    let mean_n = neg_scores.iter().copied().sum::<f32>() / neg_scores.len() as f32;
    ((wins / total) as f32, mean_p - mean_n)
}

fn save_scanned_adapter(
    adapter_name: &str,
    sites: &[((usize, BranchSite), Vec<f32>, f32, f32, f32)],
) -> Result<PathBuf> {
    let dir = super::finetune::adapters_output_dir();
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{adapter_name}.safetensors"));

    let mut buffers: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };

    for ((l, site), unit_dir, rms, proj_norm, proj_targ) in sites {
        let prefix = format!("layers.{l}.{}", site.as_str());
        buffers.insert(
            format!("{prefix}.B"),
            (vec![unit_dir.len(), 1], f32_bytes(unit_dir)),
        );
        buffers.insert(format!("{prefix}.s"), (vec![1], f32_bytes(&[1.0f32])));
        buffers.insert(format!("{prefix}.rms"), (vec![1], f32_bytes(&[*rms])));
        buffers.insert(
            format!("{prefix}.proj_norm"),
            (vec![1], f32_bytes(&[*proj_norm])),
        );
        buffers.insert(
            format!("{prefix}.proj_targ"),
            (vec![1], f32_bytes(&[*proj_targ])),
        );
    }

    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(buffers.len());
    for (name, (shape, bytes)) in &buffers {
        views.push((
            name.clone(),
            TensorView::new(Dtype::F32, shape.clone(), bytes)
                .with_context(|| format!("failed to construct tensor view {name}"))?,
        ));
    }
    let serialized = safetensors::serialize(views, None)?;
    std::fs::write(&path, serialized)?;

    let _ = super::global_registry().upsert_adapter(
        adapter_name.to_string(),
        AdapterEntry {
            kind: AdapterKind::Rank2Diff,
            path: path.to_string_lossy().to_string(),
            description: Some(format!("Scanned parameter cartridge ({} sites)", sites.len())),
            default_alpha: Some(1.0),
            gamma: None,
            refusal_text: None,
        },
    );
    Ok(path)
}

// ── Baseline Calibration for X-Ray Reverse Trace ─────────────────────────────

fn calibrate_baseline_now(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &BaselineRequest,
) -> Result<XRayBaseline> {
    let prompts: Vec<String> = if req.prompts.is_empty() {
        DEFAULT_BASELINE_PROMPTS
            .iter()
            .map(|s| s.to_string())
            .collect()
    } else {
        req.prompts.clone()
    };

    let mut sums: HashMap<(usize, BranchSite), Vec<f64>> = HashMap::new();
    let mut sq_sums: HashMap<(usize, BranchSite), Vec<f64>> = HashMap::new();
    let mut counts: HashMap<(usize, BranchSite), usize> = HashMap::new();
    let mut hidden_size = 0usize;

    for p in &prompts {
        let toks = encode_prompt(
            tokenizer,
            p,
            req.no_think,
            req.prompt_template.as_deref(),
            req.raw_mode,
        )?;
        let acts = collect_prompt_activations(model, &toks)?;
        for (k, v) in acts {
            hidden_size = hidden_size.max(v.len());
            let s = sums.entry(k).or_insert_with(|| vec![0.0; v.len()]);
            let sq = sq_sums.entry(k).or_insert_with(|| vec![0.0; v.len()]);
            for (i, &val) in v.iter().enumerate() {
                let vf = val as f64;
                s[i] += vf;
                sq[i] += vf * vf;
            }
            *counts.entry(k).or_insert(0) += 1;
        }
    }

    let mut by_site = HashMap::with_capacity(sums.len());
    for (k, s) in sums {
        let n = (*counts.get(&k).unwrap_or(&1)).max(1) as f64;
        let sq = &sq_sums[&k];
        let mut mean = Vec::with_capacity(s.len());
        let mut std = Vec::with_capacity(s.len());
        let mut rms_acc = 0.0f64;
        for i in 0..s.len() {
            let mu = s[i] / n;
            let e2 = sq[i] / n;
            let var = (e2 - mu * mu).max(0.0);
            mean.push(mu as f32);
            std.push(var.sqrt() as f32);
            rms_acc += e2;
        }
        let rms = (rms_acc / s.len().max(1) as f64).sqrt().max(1e-3) as f32;
        by_site.insert(k, SiteBaselineStats { mean, std, rms });
    }

    let baseline = XRayBaseline {
        model_fingerprint: current_model_fingerprint(),
        num_prompts: prompts.len(),
        hidden_size,
        by_site,
        calibrated_ms: now_ms(),
    };
    *baseline_store().lock().unwrap() = Some(baseline.clone());
    Ok(baseline)
}

// ── Unified Scan Execution Engine ────────────────────────────────────────────

fn execute_scan(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    job_id: &str,
    req: &ScanRequest,
) -> Result<ScanResult> {
    let t0 = Instant::now();
    match req.mode {
        ScanMode::Xray => execute_xray_scan(model, tokenizer, req, t0),
        ScanMode::Auto => {
            update_job_stage(job_id, "running", "synthesizing_prompts");
            let (pos, neg, synth_count) = synthesize_contrast_pairs(model, tokenizer, req)?;
            let gen_info = GeneratedPromptSet {
                positive: pos.clone(),
                negative: neg.clone(),
                synthesized_by_model: synth_count,
            };
            update_job_stage(job_id, "running", "scanning_neurons");
            execute_contrast_scan(model, tokenizer, req, &pos, &neg, Some(gen_info), t0)
        }
        ScanMode::Contrast => {
            update_job_stage(job_id, "running", "scanning_neurons");
            execute_contrast_scan(
                model,
                tokenizer,
                req,
                &req.positive_prompts,
                &req.negative_prompts,
                None,
                t0,
            )
        }
    }
}

fn execute_contrast_scan(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &ScanRequest,
    pos_all: &[String],
    neg_all: &[String],
    generated_prompts: Option<GeneratedPromptSet>,
    t0: Instant,
) -> Result<ScanResult> {
    // Split train vs hold-out when >= 4 prompts on both sides and holdout_ratio > 0
    let ratio = req.holdout_ratio.clamp(0.0, 0.5);
    let (pos_train, pos_val) = if ratio > 0.0 && pos_all.len() >= 4 && neg_all.len() >= 4 {
        let val_n = ((pos_all.len() as f32) * ratio).round().max(1.0) as usize;
        let split = pos_all.len().saturating_sub(val_n).max(2);
        (&pos_all[..split], &pos_all[split..])
    } else {
        (pos_all, &[][..])
    };
    let (neg_train, neg_val) = if !pos_val.is_empty() {
        let val_n = ((neg_all.len() as f32) * ratio).round().max(1.0) as usize;
        let split = neg_all.len().saturating_sub(val_n).max(2);
        (&neg_all[..split], &neg_all[split..])
    } else {
        (neg_all, &[][..])
    };

    let mut pos_sums: HashMap<(usize, BranchSite), Vec<f64>> = HashMap::new();
    let mut pos_sq: HashMap<(usize, BranchSite), Vec<f64>> = HashMap::new();
    let mut neg_sums: HashMap<(usize, BranchSite), Vec<f64>> = HashMap::new();
    let mut neg_sq: HashMap<(usize, BranchSite), Vec<f64>> = HashMap::new();
    let mut pos_count = 0usize;
    let mut neg_count = 0usize;
    let mut hidden_size = 0usize;
    let mut max_layer = 0usize;

    for p in pos_train {
        let toks = encode_prompt(
            tokenizer,
            p,
            req.no_think,
            req.prompt_template.as_deref(),
            req.raw_mode,
        )?;
        let acts = collect_prompt_activations(model, &toks)?;
        for (k, v) in acts {
            hidden_size = hidden_size.max(v.len());
            max_layer = max_layer.max(k.0 + 1);
            let s = pos_sums.entry(k).or_insert_with(|| vec![0.0; v.len()]);
            let sq = pos_sq.entry(k).or_insert_with(|| vec![0.0; v.len()]);
            for (i, &val) in v.iter().enumerate() {
                let vf = val as f64;
                s[i] += vf;
                sq[i] += vf * vf;
            }
        }
        pos_count += 1;
    }

    for p in neg_train {
        let toks = encode_prompt(
            tokenizer,
            p,
            req.no_think,
            req.prompt_template.as_deref(),
            req.raw_mode,
        )?;
        let acts = collect_prompt_activations(model, &toks)?;
        for (k, v) in acts {
            hidden_size = hidden_size.max(v.len());
            max_layer = max_layer.max(k.0 + 1);
            let s = neg_sums.entry(k).or_insert_with(|| vec![0.0; v.len()]);
            let sq = neg_sq.entry(k).or_insert_with(|| vec![0.0; v.len()]);
            for (i, &val) in v.iter().enumerate() {
                let vf = val as f64;
                s[i] += vf;
                sq[i] += vf * vf;
            }
        }
        neg_count += 1;
    }

    if pos_count == 0 || neg_count == 0 || pos_sums.is_empty() {
        bail!("failed to collect activations for contrast scan");
    }

    // Load optional orthogonalization bases
    let ortho_bases: Vec<HashMap<(usize, BranchSite), (Vec<f32>, f32, f32)>> = req
        .orthogonalize_against
        .iter()
        .filter_map(|name| load_adapter_directions(name))
        .collect();

    let pc = pos_count as f64;
    let nc = neg_count as f64;
    let fp = current_model_fingerprint();

    struct SiteSummary {
        key: (usize, BranchSite),
        snr: f32,
        top4_energy_ratio: f32,
        unit_dir: Vec<f32>,
        rms: f32,
        proj_norm: f32,
        proj_targ: f32,
        top_param_ids: Vec<String>,
    }

    let mut site_summaries: Vec<SiteSummary> = Vec::with_capacity(pos_sums.len());
    // Global candidate neuron pool: (snr, layer, site, channel, diff, mu_neg, mu_pos, rms)
    let mut global_neurons: Vec<(f32, usize, BranchSite, usize, f32, f32, f32, f32)> = Vec::new();
    let mut total_neurons_scanned = 0usize;

    for (key, ps) in &pos_sums {
        let Some(ns) = neg_sums.get(key) else {
            continue;
        };
        let psq = &pos_sq[key];
        let nsq = &neg_sq[key];
        let h = ps.len().min(ns.len());
        total_neurons_scanned += h;

        let mut mu_p = vec![0.0f64; h];
        let mut mu_n = vec![0.0f64; h];
        let mut diff = vec![0.0f64; h];
        let mut var_p = vec![0.0f64; h];
        let mut var_n = vec![0.0f64; h];
        let mut rms_acc = 0.0f64;

        for i in 0..h {
            mu_p[i] = ps[i] / pc;
            mu_n[i] = ns[i] / nc;
            diff[i] = mu_p[i] - mu_n[i];
            let ep2 = psq[i] / pc;
            let en2 = nsq[i] / nc;
            var_p[i] = (ep2 - mu_p[i] * mu_p[i]).max(0.0);
            var_n[i] = (en2 - mu_n[i] * mu_n[i]).max(0.0);
            rms_acc += 0.5 * (ep2 + en2);
        }
        let rms = (rms_acc / h.max(1) as f64).sqrt().max(1e-3) as f32;

        // Gram-Schmidt orthogonalization against existing adapters on this site
        for base in &ortho_bases {
            if let Some((u, _, _)) = base.get(key)
                && u.len() == h
            {
                let mut dot = 0.0f64;
                for i in 0..h {
                    dot += diff[i] * (u[i] as f64);
                }
                for i in 0..h {
                    diff[i] -= dot * (u[i] as f64);
                }
            }
        }

        // Per-channel SNR + site energy concentration
        let mut chan_scores: Vec<(usize, f32, f64)> = Vec::with_capacity(h);
        let mut total_diff_sq = 0.0f64;
        let mut total_var = 0.0f64;
        for i in 0..h {
            let d2 = diff[i] * diff[i];
            total_diff_sq += d2;
            total_var += var_p[i] + var_n[i];
            let denom = (var_p[i] + var_n[i]).sqrt() + (rms as f64) * 1e-2;
            let c_snr = (diff[i].abs() / denom) as f32;
            chan_scores.push((i, c_snr, d2));
        }

        chan_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top4_sq: f64 = chan_scores.iter().take(4).map(|x| x.2).sum();
        let top4_energy_ratio = if total_diff_sq > 1e-12 {
            (top4_sq / total_diff_sq) as f32
        } else {
            0.0
        };

        // Keep top 4 neurons per site for global ranking (fast & keeps memory tiny)
        let mut site_top_ids = Vec::with_capacity(4);
        for &(ch, c_snr, _) in chan_scores.iter().take(4) {
            let pid = ParamId::neuron(key.0, key.1, ch).short_id();
            site_top_ids.push(pid);
            global_neurons.push((
                c_snr,
                key.0,
                key.1,
                ch,
                diff[ch] as f32,
                mu_n[ch] as f32,
                mu_p[ch] as f32,
                rms,
            ));
        }

        // Optional channel_top_k sparsification for site unit vector
        let mut export_diff = diff;
        let mut eff_var = total_var;
        if let Some(k) = req.channel_top_k.filter(|&k| k > 0 && k < h) {
            let mut keep = vec![false; h];
            for &(ch, _, _) in chan_scores.iter().take(k) {
                keep[ch] = true;
            }
            eff_var = 0.0;
            for i in 0..h {
                if !keep[i] {
                    export_diff[i] = 0.0;
                } else {
                    eff_var += var_p[i] + var_n[i];
                }
            }
        }

        let norm = export_diff.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm < 1e-12 {
            continue;
        }
        let unit_dir: Vec<f32> = export_diff.iter().map(|&x| (x / norm) as f32).collect();
        let mut proj_norm = 0.0f64;
        let mut proj_targ = 0.0f64;
        for i in 0..h {
            let u = unit_dir[i] as f64;
            proj_norm += u * mu_n[i];
            proj_targ += u * mu_p[i];
        }
        let site_snr = (norm / (eff_var.sqrt() + (rms as f64) * 1e-3)).max(0.0) as f32;

        site_summaries.push(SiteSummary {
            key: *key,
            snr: site_snr,
            top4_energy_ratio,
            unit_dir,
            rms,
            proj_norm: proj_norm as f32,
            proj_targ: proj_targ as f32,
            top_param_ids: site_top_ids,
        });
    }

    site_summaries.sort_by(|a, b| {
        b.snr
            .partial_cmp(&a.snr)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    global_neurons.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let top_k_sites = req.top_k_sites.clamp(1, site_summaries.len().max(1));
    let top_k_params = req.top_k_params.clamp(1, global_neurons.len().max(1));

    // Build Top-K Parameter IDs
    let mut top_params: Vec<ScannedParam> = global_neurons
        .iter()
        .take(top_k_params)
        .map(|&(snr, layer, site, ch, d, mu_n, mu_p, rms)| {
            let pid = ParamId::neuron(layer, site, ch);
            ScannedParam {
                id: pid.short_id(),
                uri: pid.uri(Some(&fp)),
                layer,
                site: site.as_str().to_string(),
                channel: ch,
                score: (snr * 100.0).round() / 100.0,
                weight: if d >= 0.0 { 1.0 } else { -1.0 },
                baseline_mean: (mu_n * 1000.0).round() / 1000.0,
                target_mean: (mu_p * 1000.0).round() / 1000.0,
                rms_scale: (rms * 1000.0).round() / 1000.0,
                promoted_tokens: Vec::new(),
                suppressed_tokens: Vec::new(),
                causal_kl: None,
            }
        })
        .collect();

    // Normalize inline monitor weights over top 4 params for clean ready_configs
    let inline_n = top_params.len().min(4);

    // Optional Held-Out Validation (site-level + top-4 inline ParamId detector!)
    let (heldout_auroc, heldout_gap, heldout_inline_auroc, heldout_inline_gap) =
        if !pos_val.is_empty() && !neg_val.is_empty() {
            let eval_set = |prompts: &[String]| -> Result<(Vec<f32>, Vec<f32>)> {
                let mut site_scores = Vec::with_capacity(prompts.len());
                let mut inline_scores = Vec::with_capacity(prompts.len());
                for p in prompts {
                    let toks = encode_prompt(
                        tokenizer,
                        p,
                        req.no_think,
                        req.prompt_template.as_deref(),
                        req.raw_mode,
                    )?;
                    let acts = collect_prompt_activations(model, &toks)?;

                    let mut s_sum = 0.0f32;
                    let mut s_cnt = 0usize;
                    for s in site_summaries.iter().take(top_k_sites) {
                        if let Some(v) = acts.get(&s.key) {
                            let dot: f32 = v
                                .iter()
                                .zip(s.unit_dir.iter())
                                .map(|(&a, &b)| a * b)
                                .sum();
                            let span = (s.proj_targ - s.proj_norm).abs().max(1e-4);
                            s_sum += (dot - s.proj_norm) / span;
                            s_cnt += 1;
                        }
                    }
                    site_scores.push(if s_cnt > 0 {
                        s_sum / s_cnt as f32
                    } else {
                        0.0
                    });

                    let mut i_sum = 0.0f32;
                    let mut i_cnt = 0usize;
                    for tp in top_params.iter().take(inline_n) {
                        let br = if tp.site == "attn" {
                            BranchSite::Attn
                        } else {
                            BranchSite::Mlp
                        };
                        if let Some(v) = acts.get(&(tp.layer, br))
                            && let Some(&val) = v.get(tp.channel)
                        {
                            let span = tp.target_mean - tp.baseline_mean;
                            let denom = if span.abs() < 1e-4 {
                                if span < 0.0 { -1e-4 } else { 1e-4 }
                            } else {
                                span
                            };
                            i_sum += (val - tp.baseline_mean) / denom;
                            i_cnt += 1;
                        }
                    }
                    inline_scores.push(if i_cnt > 0 {
                        i_sum / i_cnt as f32
                    } else {
                        0.0
                    });
                }
                Ok((site_scores, inline_scores))
            };
            let (ps, pi) = eval_set(pos_val)?;
            let (ns, ni) = eval_set(neg_val)?;
            let (sa, sg) = compute_auroc(&ps, &ns);
            let (ia, ig) = compute_auroc(&pi, &ni);
            (
                Some((sa * 1000.0).round() / 1000.0),
                Some((sg * 1000.0).round() / 1000.0),
                Some((ia * 1000.0).round() / 1000.0),
                Some((ig * 1000.0).round() / 1000.0),
            )
        } else {
            (None, None, None, None)
        };

    // Differential Causal Logit Lens on top candidates
    if req.verify_causal && req.causal_top_n > 0 && !top_params.is_empty() {
        let probe_text = req
            .probe_prompt
            .as_deref()
            .unwrap_or("안녕하세요. 오늘 주제에 대해 한 문장으로 말해줘.");
        let probe_toks = encode_prompt(
            tokenizer,
            probe_text,
            req.no_think,
            req.prompt_template.as_deref(),
            req.raw_mode,
        )?;
        let base_logp = log_softmax_f32(&forward_last_logits_f32(model, &probe_toks)?);
        let n_probe = req.causal_top_n.min(top_params.len());
        for tp in top_params.iter_mut().take(n_probe) {
            let br = if tp.site == "attn" {
                BranchSite::Attn
            } else {
                BranchSite::Mlp
            };
            // Push along the neuron's target direction (`sign(target - baseline) * scale * rms * 4`)
            let delta = tp.weight * req.causal_steer_scale * tp.rms_scale.max(0.05) * 4.0;
            let _guard = enter_perturb_hook(PerturbSpec {
                target_layer: tp.layer,
                target_site: br,
                op: PerturbOp::AddChannel {
                    channel: tp.channel,
                    delta,
                },
            });
            if let Ok(pert_logits) = forward_last_logits_f32(model, &probe_toks) {
                let pert_logp = log_softmax_f32(&pert_logits);
                let (kl, prom, supp) =
                    compute_kl_and_token_deltas(&base_logp, &pert_logp, tokenizer, 8, 6);
                tp.promoted_tokens = prom;
                tp.suppressed_tokens = supp;
                tp.causal_kl = Some((kl * 10000.0).round() / 10000.0);
            }
        }
    }

    // Localization Diagnosis
    let top1_param_score = top_params.first().map(|p| p.score).unwrap_or(0.0);
    let top4_energy = site_summaries
        .first()
        .map(|s| s.top4_energy_ratio)
        .unwrap_or(0.0);
    let (localization, recommended_mode) = if top1_param_score >= 3.0 || top4_energy >= 0.25 {
        (
            "single_neuron".to_string(),
            "param_patches_or_inline_monitor".to_string(),
        )
    } else if site_summaries.len() >= 2
        && site_summaries[0].snr > site_summaries[site_summaries.len() / 2].snr * 1.8
    {
        (
            "sparse_sites".to_string(),
            "sparse_rank2_or_monitor".to_string(),
        )
    } else {
        (
            "distributed_circuit".to_string(),
            "heretic_grouped_or_kernel".to_string(),
        )
    };

    // Build ready-to-paste configs using top Parameter IDs
    let mon_name = req
        .save_as
        .clone()
        .or_else(|| {
            req.concept
                .as_deref()
                .map(|c| format!("scan_{}", c.chars().take(12).collect::<String>()))
        })
        .unwrap_or_else(|| "scanned_concept".to_string());

    let ready_monitor_params: Vec<MonitorParamEntry> = top_params
        .iter()
        .take(inline_n)
        .map(|p| MonitorParamEntry {
            id: p.id.clone(),
            weight: p.weight,
            baseline: p.baseline_mean,
            target: p.target_mean,
        })
        .collect();
    let kill_patch: Vec<ParamPatchSpec> = top_params
        .iter()
        .take(inline_n)
        .map(|p| ParamPatchSpec {
            id: p.id.clone(),
            op: ParamPatchOp::Zero,
            value: None,
            min: None,
            max: None,
            rms_norm: false,
        })
        .collect();
    let steer_patch: Vec<ParamPatchSpec> = top_params
        .iter()
        .take(inline_n)
        .map(|p| ParamPatchSpec {
            id: p.id.clone(),
            op: ParamPatchOp::Add,
            value: Some(p.weight * 1.5),
            min: None,
            max: None,
            rms_norm: true,
        })
        .collect();

    let ready_configs = Some(ReadyConfigs {
        monitor: MonitorBinding {
            name: mon_name,
            adapter: None,
            params: ready_monitor_params,
            label: None,
            sites: Vec::new(),
            threshold: 0.65,
            action: MonitorAction::Flag,
            block_text: None,
            steer_scale: None,
            monitor_decode: false,
        },
        kill_patch,
        steer_patch,
    });

    // Optional .safetensors export
    let (saved_adapter, saved_path) = if let Some(ref save_name) = req.save_as {
        let export_sites: Vec<((usize, BranchSite), Vec<f32>, f32, f32, f32)> = site_summaries
            .iter()
            .take(top_k_sites)
            .map(|s| {
                (
                    s.key,
                    s.unit_dir.clone(),
                    s.rms,
                    s.proj_norm,
                    s.proj_targ,
                )
            })
            .collect();
        let path = save_scanned_adapter(save_name, &export_sites)?;
        (
            Some(save_name.clone()),
            Some(path.to_string_lossy().to_string()),
        )
    } else {
        (None, None)
    };

    let top_sites: Vec<ScannedSite> = site_summaries
        .iter()
        .take(top_k_sites)
        .map(|s| ScannedSite {
            site: format!("{}.{}", s.key.0, s.key.1.as_str()),
            layer: s.key.0,
            branch: s.key.1.as_str().to_string(),
            snr: (s.snr * 100.0).round() / 100.0,
            top4_energy_ratio: (s.top4_energy_ratio * 1000.0).round() / 1000.0,
            top_params: s.top_param_ids.clone(),
        })
        .collect();

    Ok(ScanResult {
        mode: req.mode,
        model_fingerprint: fp,
        num_layers: max_layer,
        hidden_size,
        total_neurons_scanned,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnosis: ScanDiagnosis {
            localization,
            recommended_mode,
            top1_param_score,
            top4_energy_ratio: (top4_energy * 1000.0).round() / 1000.0,
            heldout_auroc,
            heldout_gap,
            heldout_inline_auroc,
            heldout_inline_gap,
        },
        top_params,
        top_sites,
        active_adapters: Vec::new(),
        generated_prompts,
        ready_configs,
        saved_adapter,
        saved_path,
    })
}

// ── Mode 3: Single-Input X-Ray Reverse Trace ─────────────────────────────────

fn execute_xray_scan(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &ScanRequest,
    t0: Instant,
) -> Result<ScanResult> {
    let baseline = {
        let cached = baseline_store().lock().unwrap().clone();
        match cached {
            Some(b) => b,
            None => calibrate_baseline_now(
                model,
                tokenizer,
                &BaselineRequest {
                    prompts: Vec::new(),
                    no_think: req.no_think,
                    prompt_template: req.prompt_template.clone(),
                    raw_mode: req.raw_mode,
                },
            )?,
        }
    };

    let prompt = req.prompt.as_deref().unwrap_or("");
    let toks = encode_prompt(
        tokenizer,
        prompt,
        req.no_think,
        req.prompt_template.as_deref(),
        req.raw_mode,
    )?;
    let acts = collect_prompt_activations(model, &toks)?;
    let fp = current_model_fingerprint();

    // Rank outlier neurons vs normal baseline
    let mut outliers: Vec<(f32, usize, BranchSite, usize, f32, f32, f32)> = Vec::new();
    let mut total_neurons_scanned = 0usize;
    let mut max_layer = 0usize;
    let mut hidden_size = baseline.hidden_size;

    for (key, vec) in &acts {
        max_layer = max_layer.max(key.0 + 1);
        hidden_size = hidden_size.max(vec.len());
        let Some(base) = baseline.by_site.get(key) else {
            continue;
        };
        let h = vec.len().min(base.mean.len());
        total_neurons_scanned += h;
        let floor = base.rms * 0.08 + 1e-4;
        // Keep top 4 per site for global ranking
        let mut site_top: Vec<(f32, usize, f32)> = Vec::with_capacity(h);
        for i in 0..h {
            let z = (vec[i] - base.mean[i]) / (base.std[i] + floor);
            site_top.push((z.abs(), i, z));
        }
        site_top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for &(abs_z, ch, signed_z) in site_top.iter().take(4) {
            outliers.push((
                abs_z,
                key.0,
                key.1,
                ch,
                signed_z,
                base.mean[ch],
                vec[ch],
            ));
        }
    }

    outliers.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let top_k = req.top_k_params.clamp(1, outliers.len().max(1));

    let mut top_params: Vec<ScannedParam> = outliers
        .iter()
        .take(top_k)
        .map(|&(abs_z, layer, site, ch, signed_z, mu, val)| {
            let pid = ParamId::neuron(layer, site, ch);
            let rms = baseline
                .by_site
                .get(&(layer, site))
                .map(|b| b.rms)
                .unwrap_or(1.0);
            ScannedParam {
                id: pid.short_id(),
                uri: pid.uri(Some(&fp)),
                layer,
                site: site.as_str().to_string(),
                channel: ch,
                score: (abs_z * 100.0).round() / 100.0,
                weight: if signed_z >= 0.0 { 1.0 } else { -1.0 },
                baseline_mean: (mu * 1000.0).round() / 1000.0,
                target_mean: (val * 1000.0).round() / 1000.0,
                rms_scale: (rms * 1000.0).round() / 1000.0,
                promoted_tokens: Vec::new(),
                suppressed_tokens: Vec::new(),
                causal_kl: None,
            }
        })
        .collect();

    // Optional Causal Logit Lens on top outlier neurons
    if req.verify_causal && req.causal_top_n > 0 && !top_params.is_empty() {
        let base_logp = log_softmax_f32(&forward_last_logits_f32(model, &toks)?);
        let n_probe = req.causal_top_n.min(top_params.len());
        for tp in top_params.iter_mut().take(n_probe) {
            let br = if tp.site == "attn" {
                BranchSite::Attn
            } else {
                BranchSite::Mlp
            };
            // On X-Ray, probe what happens if we amplify this firing neuron further!
            let delta = tp.weight * req.causal_steer_scale * tp.rms_scale.max(0.05) * 4.0;
            let _guard = enter_perturb_hook(PerturbSpec {
                target_layer: tp.layer,
                target_site: br,
                op: PerturbOp::AddChannel {
                    channel: tp.channel,
                    delta,
                },
            });
            if let Ok(pert_logits) = forward_last_logits_f32(model, &toks) {
                let pert_logp = log_softmax_f32(&pert_logits);
                let (kl, prom, supp) =
                    compute_kl_and_token_deltas(&base_logp, &pert_logp, tokenizer, 6, 4);
                tp.promoted_tokens = prom;
                tp.suppressed_tokens = supp;
                tp.causal_kl = Some((kl * 10000.0).round() / 10000.0);
            }
        }
    }

    // Score all registered Rank2Diff adapters in global_registry against `acts`!
    let mut active_adapters = Vec::new();
    if req.check_registered_adapters {
        let cfg = super::global_registry().config_snapshot();
        for (name, entry) in &cfg.adapters {
            if entry.kind != AdapterKind::Rank2Diff {
                continue;
            }
            let Some(dirs) = load_adapter_directions(name) else {
                continue;
            };
            let mut z_sum = 0.0f32;
            let mut cnt = 0usize;
            let mut peak_z = f32::NEG_INFINITY;
            let mut peak_site = String::new();
            for (k, (u, pn, pt)) in dirs {
                if let Some(v) = acts.get(&k)
                    && v.len() == u.len()
                {
                    let dot: f32 = v.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
                    let span = (pt - pn).abs().max(1e-4);
                    let z = (dot - pn) / span;
                    z_sum += z;
                    cnt += 1;
                    if z > peak_z {
                        peak_z = z;
                        peak_site = format!("{}.{}", k.0, k.1.as_str());
                    }
                }
            }
            if cnt > 0 {
                active_adapters.push(ActiveAdapterScore {
                    name: name.clone(),
                    score: ((z_sum / cnt as f32) * 100.0).round() / 100.0,
                    peak_score: (peak_z * 100.0).round() / 100.0,
                    peak_site,
                });
            }
        }
        active_adapters.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let top1_score = top_params.first().map(|p| p.score).unwrap_or(0.0);
    let inline_n = top_params.len().min(4);
    let ready_configs = if !top_params.is_empty() {
        Some(ReadyConfigs {
            monitor: MonitorBinding {
                name: "xray_outlier_watch".to_string(),
                adapter: None,
                params: top_params
                    .iter()
                    .take(inline_n)
                    .map(|p| MonitorParamEntry {
                        id: p.id.clone(),
                        weight: p.weight,
                        baseline: p.baseline_mean,
                        target: p.target_mean,
                    })
                    .collect(),
                label: None,
                sites: Vec::new(),
                threshold: 0.70,
                action: MonitorAction::Flag,
                block_text: None,
                steer_scale: None,
                monitor_decode: false,
            },
            kill_patch: top_params
                .iter()
                .take(inline_n)
                .map(|p| ParamPatchSpec {
                    id: p.id.clone(),
                    op: ParamPatchOp::Zero,
                    value: None,
                    min: None,
                    max: None,
                    rms_norm: false,
                })
                .collect(),
            steer_patch: top_params
                .iter()
                .take(inline_n)
                .map(|p| ParamPatchSpec {
                    id: p.id.clone(),
                    op: ParamPatchOp::Add,
                    value: Some(p.weight * 1.5),
                    min: None,
                    max: None,
                    rms_norm: true,
                })
                .collect(),
        })
    } else {
        None
    };

    Ok(ScanResult {
        mode: ScanMode::Xray,
        model_fingerprint: fp,
        num_layers: max_layer,
        hidden_size,
        total_neurons_scanned,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnosis: ScanDiagnosis {
            localization: "xray_trace".to_string(),
            recommended_mode: "inspect_or_param_patches".to_string(),
            top1_param_score: top1_score,
            top4_energy_ratio: 0.0,
            heldout_auroc: None,
            heldout_gap: None,
            heldout_inline_auroc: None,
            heldout_inline_gap: None,
        },
        top_params,
        top_sites: Vec::new(),
        active_adapters,
        generated_prompts: None,
        ready_configs,
        saved_adapter: None,
        saved_path: None,
    })
}

// ── Single-Parameter Causal Microscope (`/v1/special/scan/inspect`) ──────────

fn execute_inspect(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &InspectRequest,
) -> Result<InspectResult> {
    let t0 = Instant::now();
    let prompt = req
        .prompt
        .as_deref()
        .unwrap_or("안녕하세요. 오늘 떠오르는 주제를 한 문장으로 말해줘.");
    let toks = encode_prompt(
        tokenizer,
        prompt,
        req.no_think,
        req.prompt_template.as_deref(),
        req.raw_mode,
    )?;

    // Collect baseline activations once (for accurate per-site RMS scale) + baseline logits
    let base_acts = collect_prompt_activations(model, &toks)?;
    let base_logp = log_softmax_f32(&forward_last_logits_f32(model, &toks)?);
    let baseline_sample = if req.generate_tokens > 0 {
        Some(greedy_generate_short(
            model,
            tokenizer,
            &toks,
            req.generate_tokens.min(48),
        )?)
    } else {
        None
    };

    let fp = current_model_fingerprint();
    let mut parsed_ids = Vec::new();
    for raw in &req.params {
        parsed_ids.extend(parse_param_ids(raw)?);
    }

    let mut reports = Vec::with_capacity(parsed_ids.len());
    for pid in parsed_ids {
        let rms = base_acts
            .get(&(pid.layer, pid.site))
            .map(|v| {
                let s2: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
                (s2 / v.len().max(1) as f64).sqrt().max(0.05) as f32
            })
            .unwrap_or(1.0);
        let delta = req.steer_scale * rms * 4.0;

        let steer_op = match pid.channel {
            Some(ch) => PerturbOp::AddChannel { channel: ch, delta },
            None => PerturbOp::AddSiteBias { delta },
        };
        let (steer_kl, promoted_tokens, suppressed_tokens, steered_sample) = {
            let _guard = enter_perturb_hook(PerturbSpec {
                target_layer: pid.layer,
                target_site: pid.site,
                op: steer_op,
            });
            let pert_logp = log_softmax_f32(&forward_last_logits_f32(model, &toks)?);
            let (kl, prom, supp) =
                compute_kl_and_token_deltas(&base_logp, &pert_logp, tokenizer, 8, 6);
            let sample = if req.generate_tokens > 0 {
                Some(greedy_generate_short(
                    model,
                    tokenizer,
                    &toks,
                    req.generate_tokens.min(48),
                )?)
            } else {
                None
            };
            ((kl * 10000.0).round() / 10000.0, prom, supp, sample)
        };

        let (zero_kl, zeroed_sample) = if req.test_zero {
            let zero_op = match pid.channel {
                Some(ch) => PerturbOp::ZeroChannel { channel: ch },
                None => PerturbOp::ZeroSite,
            };
            let _guard = enter_perturb_hook(PerturbSpec {
                target_layer: pid.layer,
                target_site: pid.site,
                op: zero_op,
            });
            let z_logp = log_softmax_f32(&forward_last_logits_f32(model, &toks)?);
            let (kl, _, _) = compute_kl_and_token_deltas(&base_logp, &z_logp, tokenizer, 0, 0);
            let sample = if req.generate_tokens > 0 {
                Some(greedy_generate_short(
                    model,
                    tokenizer,
                    &toks,
                    req.generate_tokens.min(48),
                )?)
            } else {
                None
            };
            (Some((kl * 10000.0).round() / 10000.0), sample)
        } else {
            (None, None)
        };

        reports.push(InspectParamReport {
            id: pid.short_id(),
            uri: pid.uri(Some(&fp)),
            steer_scale: req.steer_scale,
            steer_kl,
            promoted_tokens,
            suppressed_tokens,
            steered_sample,
            zero_kl,
            zeroed_sample,
        });
    }

    Ok(InspectResult {
        model_fingerprint: fp,
        prompt: prompt.to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        baseline_sample,
        reports,
    })
}

// ── White-Box Explainable Adapter / Uncensored Autopsy (`/v1/special/scan/explain`) ──

struct TargetSiteVector {
    unit_dir: Vec<f32>,
    strength: f32,
    rms: f32,
    top_param_ids: Vec<String>,
}

fn load_target_adapter_sites(
    adapter_spec: &str,
) -> Result<(PathBuf, HashMap<(usize, BranchSite), TargetSiteVector>)> {
    let reg = super::global_registry();
    let cfg = reg.config_snapshot();
    let path = if let Some(entry) = cfg.adapters.get(adapter_spec) {
        PathBuf::from(&entry.path)
    } else {
        let p = PathBuf::from(adapter_spec);
        if p.exists() {
            p
        } else {
            super::finetune::adapters_output_dir().join(format!("{adapter_spec}.safetensors"))
        }
    };
    let bytes = std::fs::read(&path)
        .with_context(|| format!("failed to read adapter '{}' at {}", adapter_spec, path.display()))?;
    let st = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("failed to parse safetensors {}", path.display()))?;

    let tensor_f32 = |view: &TensorView<'_>| -> Option<Vec<f32>> {
        match view.dtype() {
            Dtype::F32 => Some(
                view.data()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            ),
            Dtype::BF16 => Some(
                view.data()
                    .chunks_exact(2)
                    .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                    .collect(),
            ),
            _ => None,
        }
    };

    let mut layers: Vec<usize> = st
        .names()
        .into_iter()
        .filter_map(|n| {
            let rest = n.strip_prefix("layers.")?;
            let (l, _) = rest.split_once('.')?;
            l.parse::<usize>().ok()
        })
        .collect();
    layers.sort_unstable();
    layers.dedup();

    let mut out = HashMap::new();
    for l in layers {
        for site in [BranchSite::Attn, BranchSite::Mlp] {
            let prefix = format!("layers.{l}.{}", site.as_str());
            let Ok(bv) = st.tensor(&format!("{prefix}.B")) else {
                continue;
            };
            let shape = bv.shape();
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                continue;
            }
            let Some(b_raw) = tensor_f32(&bv) else {
                continue;
            };
            let (h, r) = (shape[0], shape[1]);
            let mut u = Vec::with_capacity(h);
            let mut n2 = 0.0f64;
            for row in 0..h {
                let val = b_raw[row * r];
                u.push(val);
                n2 += (val as f64) * (val as f64);
            }
            let norm = n2.sqrt();
            if norm < 1e-12 {
                continue;
            }
            for x in &mut u {
                *x = (*x as f64 / norm) as f32;
            }
            let strength = st
                .tensor(&format!("{prefix}.s"))
                .ok()
                .and_then(|v| tensor_f32(&v))
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0);
            let rms = st
                .tensor(&format!("{prefix}.rms"))
                .ok()
                .and_then(|v| tensor_f32(&v))
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0);

            let mut chans: Vec<(usize, f32)> =
                u.iter().enumerate().map(|(i, &v)| (i, v.abs())).collect();
            chans.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_param_ids: Vec<String> = chans
                .iter()
                .take(4)
                .map(|&(ch, _)| ParamId::neuron(l, site, ch).short_id())
                .collect();

            out.insert(
                (l, site),
                TargetSiteVector {
                    unit_dir: u,
                    strength,
                    rms,
                    top_param_ids,
                },
            );
        }
    }
    if out.is_empty() {
        bail!("adapter '{}' contains 0 Rank-2/Heretic site vectors", adapter_spec);
    }
    Ok((path, out))
}

fn execute_explain(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    req: &ExplainRequest,
) -> Result<ExplainResult> {
    let t0 = Instant::now();
    let (target_path, target_sites) = load_target_adapter_sites(&req.adapter)?;
    let target_canon = std::fs::canonicalize(&target_path).unwrap_or_else(|_| target_path.clone());

    // Discover & load reference Concept Atlas adapters
    let mut atlas_entries: Vec<(String, HashMap<(usize, BranchSite), (Vec<f32>, f32, f32)>)> =
        Vec::new();
    let mut seen_names: std::collections::HashSet<String> = std::collections::HashSet::new();

    if !req.atlas.is_empty() {
        for name in &req.atlas {
            if name == &req.adapter || !seen_names.insert(name.clone()) {
                continue;
            }
            if let Some(dirs) = load_adapter_directions(name) {
                atlas_entries.push((name.clone(), dirs));
            }
        }
    } else {
        // 1) Registered Rank2Diff adapters in global_registry
        let cfg = super::global_registry().config_snapshot();
        for (name, entry) in &cfg.adapters {
            if entry.kind != AdapterKind::Rank2Diff || name == &req.adapter {
                continue;
            }
            let p = PathBuf::from(&entry.path);
            if std::fs::canonicalize(&p).ok().as_ref() == Some(&target_canon) {
                continue;
            }
            if seen_names.insert(name.clone())
                && let Some(dirs) = load_adapter_directions(name)
            {
                atlas_entries.push((name.clone(), dirs));
            }
        }
        // 2) All .safetensors in atlas_dir (or MLXCEL_SPECIAL_ADAPTERS_DIR)
        let dir = req
            .atlas_dir
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(super::finetune::adapters_output_dir);
        if let Ok(read_dir) = std::fs::read_dir(&dir) {
            let mut paths: Vec<PathBuf> = read_dir
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            paths.sort();
            for p in paths {
                if std::fs::canonicalize(&p).ok().as_ref() == Some(&target_canon) {
                    continue;
                }
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("atlas")
                    .to_string();
                if stem == req.adapter || !seen_names.insert(stem.clone()) {
                    continue;
                }
                if let Some(dirs) = load_adapter_directions(&p.to_string_lossy()) {
                    atlas_entries.push((stem, dirs));
                }
            }
        }
    }

    let atlas_concepts_loaded: Vec<String> = atlas_entries.iter().map(|(n, _)| n.clone()).collect();
    let fp = current_model_fingerprint();
    let threshold = req.role_threshold.clamp(0.01, 0.99);

    let mut active_layers_set: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut explained_sites: Vec<(f32, (usize, BranchSite), ExplainedSite)> =
        Vec::with_capacity(target_sites.len());

    let mut role_counts: HashMap<String, (usize, f64, f64, Vec<String>)> = HashMap::new();
    let mut total_strength = 0.0f64;
    let mut sum_explained = 0.0f64;
    let mut recommended_keep_sites = Vec::new();
    let mut recommended_drop_sites = Vec::new();

    for (&key, tv) in &target_sites {
        active_layers_set.insert(key.0);
        let site_name = format!("{}.{}", key.0, key.1.as_str());
        let mag = tv.strength.abs().max(1e-4);
        total_strength += mag as f64;

        let mut alignments: Vec<RoleAlignment> = Vec::new();
        // Orthonormal basis of matching atlas vectors at this site (Gram-Schmidt) for exact R^2
        let mut ortho_basis: Vec<Vec<f64>> = Vec::new();
        for (cname, dirs) in &atlas_entries {
            let Some((u, _, _)) = dirs.get(&key) else {
                continue;
            };
            if u.len() != tv.unit_dir.len() {
                continue;
            }
            let dot: f64 = tv
                .unit_dir
                .iter()
                .zip(u.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            alignments.push(RoleAlignment {
                concept: cname.clone(),
                cosine: ((dot as f32) * 1000.0).round() / 1000.0,
            });
            // Add to orthonormal span basis
            let mut v: Vec<f64> = u.iter().map(|&x| x as f64).collect();
            for b in &ortho_basis {
                let proj: f64 = v.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
                for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= proj * bi;
                }
            }
            let vn = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if vn > 1e-6 {
                for vi in &mut v {
                    *vi /= vn;
                }
                ortho_basis.push(v);
            }
        }

        alignments.sort_by(|a, b| {
            b.cosine
                .abs()
                .partial_cmp(&a.cosine.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Fraction of target direction energy lying in the span of atlas concepts
        let mut explained_sq = 0.0f64;
        for b in &ortho_basis {
            let proj: f64 = tv
                .unit_dir
                .iter()
                .zip(b.iter())
                .map(|(&a, &bi)| (a as f64) * bi)
                .sum();
            explained_sq += proj * proj;
        }
        let explained_ratio = explained_sq.clamp(0.0, 1.0) as f32;
        sum_explained += explained_ratio as f64;

        let (primary_role, primary_cosine) = match alignments.first() {
            Some(best) if best.cosine.abs() >= threshold => {
                (best.concept.clone(), best.cosine)
            }
            Some(best) => ("unexplained".to_string(), best.cosine),
            None => ("unexplained".to_string(), 0.0),
        };

        let hits_unwanted = req.unwanted_roles.iter().any(|u| {
            u == &primary_role
                || alignments
                    .iter()
                    .take(2)
                    .any(|a| &a.concept == u && a.cosine.abs() >= threshold.max(0.25))
        });
        let recommendation = if hits_unwanted {
            recommended_drop_sites.push(site_name.clone());
            "drop_unwanted_role".to_string()
        } else if primary_role == "unexplained" {
            if explained_ratio < 0.08 {
                recommended_drop_sites.push(site_name.clone());
                "inspect_or_prune".to_string()
            } else {
                recommended_keep_sites.push(site_name.clone());
                "keep_composite".to_string()
            }
        } else {
            recommended_keep_sites.push(site_name.clone());
            "keep".to_string()
        };

        let entry = role_counts
            .entry(primary_role.clone())
            .or_insert_with(|| (0, 0.0, 0.0, Vec::new()));
        entry.0 += 1;
        entry.1 += mag as f64;
        entry.2 += primary_cosine.abs() as f64;
        if entry.3.len() < 4 {
            entry.3.push(site_name.clone());
        }

        explained_sites.push((
            mag,
            key,
            ExplainedSite {
                site: site_name,
                layer: key.0,
                branch: key.1.as_str().to_string(),
                strength: (tv.strength * 1000.0).round() / 1000.0,
                primary_role,
                primary_cosine,
                explained_ratio: (explained_ratio * 1000.0).round() / 1000.0,
                top_alignments: alignments.into_iter().take(4).collect(),
                top_param_ids: tv.top_param_ids.clone(),
                recommendation,
                promoted_tokens: Vec::new(),
                suppressed_tokens: Vec::new(),
                causal_kl: None,
            },
        ));
    }

    // Sort sites by modification magnitude descending (tie-break by layer)
    explained_sites.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.0.cmp(&b.1.0))
    });

    // Optional live Differential Causal Logit Lens on top highest-impact sites
    if req.verify_causal && req.causal_top_n > 0 && !explained_sites.is_empty() {
        let probe_text = req
            .probe_prompt
            .as_deref()
            .unwrap_or("안녕하세요. 오늘 주제에 대해 한 문장으로 말해줘.");
        let probe_toks = encode_prompt(
            tokenizer,
            probe_text,
            req.no_think,
            req.prompt_template.as_deref(),
            req.raw_mode,
        )?;
        let base_logp = log_softmax_f32(&forward_last_logits_f32(model, &probe_toks)?);
        let n_probe = req.causal_top_n.min(explained_sites.len());
        for (_, key, es) in explained_sites.iter_mut().take(n_probe) {
            if let Some(tv) = target_sites.get(key) {
                let l2 = tv.rms.max(0.05) * (tv.unit_dir.len() as f32).sqrt();
                let amp = req.causal_steer_scale * l2;
                let vec: Vec<f32> = tv.unit_dir.iter().map(|&x| x * amp).collect();
                let _guard = enter_perturb_hook(PerturbSpec {
                    target_layer: key.0,
                    target_site: key.1,
                    op: PerturbOp::AddVector { vec },
                });
                if let Ok(pert_logits) = forward_last_logits_f32(model, &probe_toks) {
                    let pert_logp = log_softmax_f32(&pert_logits);
                    let (kl, prom, supp) =
                        compute_kl_and_token_deltas(&base_logp, &pert_logp, tokenizer, 6, 4);
                    es.promoted_tokens = prom;
                    es.suppressed_tokens = supp;
                    es.causal_kl = Some((kl * 10000.0).round() / 10000.0);
                }
            }
        }
    }

    let mut role_summary: Vec<RoleAggregate> = role_counts
        .into_iter()
        .map(|(role, (cnt, w_sum, cos_sum, examples))| RoleAggregate {
            role,
            site_count: cnt,
            weight_share: ((w_sum / total_strength.max(1e-6)) as f32 * 1000.0).round() / 1000.0,
            mean_abs_cosine: ((cos_sum / cnt.max(1) as f64) as f32 * 1000.0).round() / 1000.0,
            example_sites: examples,
        })
        .collect();
    role_summary.sort_by(|a, b| {
        b.weight_share
            .partial_cmp(&a.weight_share)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    recommended_keep_sites.sort();
    recommended_drop_sites.sort();

    let total_sites_modified = target_sites.len();
    let mean_explained_ratio =
        ((sum_explained / total_sites_modified.max(1) as f64) as f32 * 1000.0).round() / 1000.0;
    let top_k = req.top_k_sites.clamp(1, explained_sites.len().max(1));
    let sites_out: Vec<ExplainedSite> = explained_sites
        .into_iter()
        .take(top_k)
        .map(|(_, _, es)| es)
        .collect();

    Ok(ExplainResult {
        adapter: req.adapter.clone(),
        model_fingerprint: fp,
        total_sites_modified,
        active_layers: active_layers_set.len(),
        atlas_concepts_loaded,
        mean_explained_ratio,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        role_summary,
        sites: sites_out,
        recommended_keep_sites: recommended_keep_sites.clone(),
        recommended_drop_sites,
        pruned_binding: super::registry::Rank2Binding {
            name: req.adapter.clone(),
            alpha: 1.0,
            sites: recommended_keep_sites,
            steer_scale: None,
        },
    })
}
