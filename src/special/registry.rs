// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Config-driven & live hot-reloadable registry with clean separation between:
//!
//! 1. **Model-agnostic decoding policies** (`defaults` + named `policies`):
//!    dual-phase thinking temperature, Unicode script logit masks, and default
//!    reasoning effort. Apply to **any model** (including the base model) and
//!    never invalidate KV caches or split scheduler batches.
//! 2. **Attachable weight/activation adapters & virtual model profiles**
//!    (`adapters` + `profiles`): PLE overlays, Rank-2 diff adapters, and
//!    Persona Cartridges mingled per virtual model name.

use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::decoding_policy::DecodingPolicySpec;

/// Supported lightweight attachable module kinds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterKind {
    PleOverlay,
    Rank2Diff,
    PersonaCartridge,
}

/// One named attachable module stored on disk (either dedicated to a single
/// model or shared/mingled across multiple virtual models).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterEntry {
    pub kind: AdapterKind,
    pub path: String,
    #[serde(default)]
    pub description: Option<String>,
    /// Default alpha scale for `rank2_diff` adapters (overridable per profile).
    #[serde(default)]
    pub default_alpha: Option<f32>,
    /// Default CAA steering strength for `persona_cartridge` adapters.
    #[serde(default)]
    pub gamma: Option<f32>,
    /// Default refusal text for 0-token OOS/Jailbreak blocking.
    #[serde(default)]
    pub refusal_text: Option<String>,
}

/// Reference to a Rank-2 / Heretic directional adapter inside a virtual model profile
/// with continuous mixing `alpha`, optional surgical `sites` allowlist (for 1–2 parameter
/// probing, e.g. `["22.mlp"]` or `["L19.attn", "L22.mlp"]`), and optional `steer_scale`
/// for active concept amplification (`y' = y + steer_scale * rms * d`, even at `alpha = 0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rank2Binding {
    pub name: String,
    #[serde(default = "default_one_f32")]
    pub alpha: f32,
    /// Optional site allowlist (e.g. `["22.mlp"]`, `["L19.attn", "22.mlp"]`, `["22"]`).
    /// Empty means all sites in the adapter are active.
    #[serde(default)]
    pub sites: Vec<String>,
    /// Optional active directional steering amplifier (`y' = y + steer_scale * rms * d`).
    /// Positive pushes toward the target contrast concept (`+d`); negative pushes away (`-d`).
    #[serde(default)]
    pub steer_scale: Option<f32>,
}

/// Pre-resolved Rank-2 / Heretic adapter binding ready for loading and cache-salt hashing.
#[derive(Debug, Clone)]
pub struct ResolvedRank2Binding {
    pub path: PathBuf,
    pub alpha: f32,
    pub sites: Vec<String>,
    pub steer_scale: Option<f32>,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_loop_repeats() -> usize {
    2
}

/// Dynamic layer-looping block (Repeat-Yourself / Test-Time Compute Layer Looping)
/// with optional **Pseudo-mHC** (Manifold-Constrained Hyper-Connections) doubly-stochastic
/// stream mixing (`mhc_beta` in `(0.0, 1.0)`).
///
/// Re-executes physical decoder layers `start..end` (`end` exclusive, clamped to the
/// loaded model's depth) `repeats` times in sequence (`repeats >= 2` expands virtual
/// depth; `repeats <= 1` or `start >= end` is a no-op).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerLoopSpec {
    pub start: usize,
    pub end: usize,
    #[serde(default = "default_loop_repeats")]
    pub repeats: usize,
    /// Optional Pseudo-mHC Birkhoff doubly-stochastic mixing coefficient `beta ∈ (0, 1)`.
    /// When omitted (or `>= 1.0`), uses standard full overwrite looping (`beta = 1.0`).
    #[serde(default)]
    pub mhc_beta: Option<f32>,
    /// Optional Pseudo-mHC topology: `"birkhoff"` (default: 2x2 doubly-stochastic exchange)
    /// or `"anchor"` (fixed Pass-1 anchor interpolation).
    #[serde(default)]
    pub mhc_mode: Option<String>,
    /// Optional RMS-preserving signed power sharpening exponent `ε` applied to the Pass-1
    /// block delta `Δh_1 = h_pass1 - h_entry` (`u_i = sign(Δh_{1,i}) * (|Δh_{1,i}| + 1e-6)^(1 + ε)`
    /// rescaled back to `RMS(Δh_1)`), enabling `Pass 1 → Sharpen(Δh_1) → Pass 2` (`repeats = 2`)
    /// or zero-extra-layer single-pass sharpening (`repeats = 1`).
    #[serde(default)]
    pub sharpen_eps: Option<f32>,
    /// Optional directional gain `g` multiplying the Pass-1 block delta `Δh_1` (`1.0` preserves
    /// exact token-wise RMS norm; `g > 1.0` amplifies the block update vector).
    #[serde(default)]
    pub sharpen_gain: Option<f32>,
}

impl LayerLoopSpec {
    #[inline]
    pub fn has_sharpen_or_gain(&self) -> bool {
        let has_eps = self
            .sharpen_eps
            .is_some_and(|e| e.is_finite() && e.abs() > 1e-6);
        let has_gain = self
            .sharpen_gain
            .is_some_and(|g| g.is_finite() && g > 0.0 && (g - 1.0).abs() > 1e-6);
        has_eps || has_gain
    }
}

impl PartialEq for LayerLoopSpec {
    fn eq(&self, other: &Self) -> bool {
        self.start == other.start
            && self.end == other.end
            && self.repeats == other.repeats
            && self.mhc_beta.map(f32::to_bits) == other.mhc_beta.map(f32::to_bits)
            && self.mhc_mode == other.mhc_mode
            && self.sharpen_eps.map(f32::to_bits) == other.sharpen_eps.map(f32::to_bits)
            && self.sharpen_gain.map(f32::to_bits) == other.sharpen_gain.map(f32::to_bits)
    }
}

impl Eq for LayerLoopSpec {}

impl Hash for LayerLoopSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.start.hash(state);
        self.end.hash(state);
        self.repeats.hash(state);
        self.mhc_beta.map(f32::to_bits).hash(state);
        self.mhc_mode.hash(state);
        self.sharpen_eps.map(f32::to_bits).hash(state);
        self.sharpen_gain.map(f32::to_bits).hash(state);
    }
}

/// Expand declarative `layer_loops` into a flat physical-layer visit schedule for a
/// model with `physical_layers` layers.
///
/// Returns `None` when the effective schedule equals the identity `0..physical_layers`
/// AND no single-pass sharpening/gain operator is active (ensuring zero allocation and
/// zero overhead on unlooped profiles).
pub fn expand_layer_loops(
    specs: &[LayerLoopSpec],
    physical_layers: usize,
) -> Option<Vec<usize>> {
    if specs.is_empty() || physical_layers == 0 {
        return None;
    }
    let mut has_single_pass_sharpen = false;
    let mut blocks: Vec<(usize, usize, usize)> = specs
        .iter()
        .filter_map(|s| {
            let start = s.start.min(physical_layers);
            let end = s.end.min(physical_layers);
            if start < end && s.repeats > 1 {
                Some((start, end, s.repeats.min(8)))
            } else if start < end && s.repeats == 1 && s.has_sharpen_or_gain() {
                has_single_pass_sharpen = true;
                Some((start, end, 1))
            } else {
                None
            }
        })
        .collect();
    if blocks.is_empty() {
        return None;
    }
    blocks.sort_by_key(|b| (b.0, b.1));

    let max_virtual = (physical_layers.saturating_mul(4)).clamp(physical_layers, 512);
    let mut schedule = Vec::with_capacity(physical_layers + 32);
    let mut cursor = 0usize;
    for (start, end, repeats) in blocks {
        if start < cursor {
            // Skip overlapping blocks deterministically (keep earlier declared range).
            continue;
        }
        // Always reserve capacity for the remaining unlooped coda layers `end..physical_layers`
        // so capping `repeats` never drops final layers before `lm_head`.
        let tail_needed = physical_layers.saturating_sub(end);
        let loop_cap = max_virtual.saturating_sub(tail_needed);
        for l in cursor..start {
            if schedule.len() >= loop_cap {
                break;
            }
            schedule.push(l);
        }
        let block_len = end - start;
        for rep in 0..repeats {
            // Always run at least pass 0; only run repeat passes (`rep >= 1`) when the
            // entire block fits inside `loop_cap` without truncating tail layers.
            if rep > 0 && schedule.len().saturating_add(block_len) > loop_cap {
                break;
            }
            for l in start..end {
                schedule.push(l);
            }
        }
        cursor = end;
    }
    for l in cursor..physical_layers {
        schedule.push(l);
    }
    if !has_single_pass_sharpen
        && schedule.len() == physical_layers
        && schedule.iter().enumerate().all(|(i, &l)| i == l)
    {
        None
    } else {
        Some(schedule)
    }
}

/// Declarative monitor-driven Auto-Mode / Adaptive Test-Time Compute / Adaptive
/// Temperature / Dynamic Thinking-Depth rule inside `ProfileSpec`:
/// when the named prefill activation `monitor` falls within `[min_score, max_score]`,
/// dynamically engages `layer_loops` (with optional Pseudo-mHC), overrides decoding
/// `temperature` / `dual_temp`, and/or attaches dynamic `rank2_adapters` / `param_patches`
/// (e.g. Auto-Think depth steering `-0.10` on easy prompts, `+0.12` + 44L Pseudo-mHC on hard prompts)
/// with 0ms re-prefill overhead when only temperature/steering changes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveLoopRule {
    /// Name (or label) of a monitor declared in `profile.monitors`.
    pub monitor: String,
    /// Optional minimum normalized monitor score `z` (inclusive). When both `min_score`
    /// and `max_score` are omitted, defaults to `0.50`.
    #[serde(default)]
    pub min_score: Option<f32>,
    /// Optional maximum normalized monitor score `z` (inclusive) for low-score rules
    /// such as Auto-Short Thinking on easy prompts (e.g. `max_score: 0.30`).
    #[serde(default)]
    pub max_score: Option<f32>,
    /// Optional dynamic `layer_loops` schedule engaged when triggered (may be empty for
    /// temperature-only or steering-only rules).
    #[serde(default)]
    pub layer_loops: Vec<LayerLoopSpec>,
    /// Optional temperature ceiling/override applied to this sequence when triggered
    /// (e.g. `0.05` on hallucination detection or `0.2` on coding/math). When multiple
    /// rules fire simultaneously, the lowest (coolest) `temperature` wins.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Optional dual-phase thinking temperature schedule applied when triggered.
    #[serde(default)]
    pub dual_temp: Option<DecodingPolicySpecDualTempAlias>,
    /// Optional dynamic Rank-2 / steering adapters attached to the sequence's decode pass
    /// when this rule fires (e.g. `cog_think_budget_pure` with `steer_scale: -0.10` or `+0.12`).
    #[serde(default)]
    pub rank2_adapters: Vec<Rank2Binding>,
    /// Optional dynamic surgical `ParamId` patches activated when this rule fires.
    #[serde(default)]
    pub param_patches: Vec<super::param_id::ParamPatchSpec>,
}

impl AdaptiveLoopRule {
    /// Effective lower threshold (`0.50` when both `min_score` and `max_score` are omitted).
    #[inline]
    pub fn effective_min(&self) -> f32 {
        match (self.min_score, self.max_score) {
            (Some(lo), _) => lo,
            (None, None) => 0.50,
            (None, Some(_)) => f32::NEG_INFINITY,
        }
    }

    /// Returns `true` if `score` satisfies `[min_score, max_score]`.
    #[inline]
    pub fn matches(&self, score: f32) -> bool {
        let min_ok = match (self.min_score, self.max_score) {
            (Some(lo), _) => score >= lo,
            (None, None) => score >= 0.50,
            (None, Some(_)) => true,
        };
        let max_ok = self.max_score.is_none_or(|hi| score <= hi);
        min_ok && max_ok
    }

    /// Returns `true` if this rule configures any loop, temperature, or dynamic steering action.
    #[inline]
    pub fn has_action(&self) -> bool {
        self.layer_loops
            .iter()
            .any(|s| s.start < s.end && s.repeats > 1)
            || self.temperature.is_some()
            || self.dual_temp.is_some()
            || !self.rank2_adapters.is_empty()
            || !self.param_patches.is_empty()
    }
}

/// Pre-loaded runtime form of [`AdaptiveLoopRule`] so dynamic Auto-Think / steering
/// promotion requires zero disk I/O during inference (pure `Arc::clone`).
#[derive(Debug, Clone)]
pub struct ResolvedAdaptiveLoopRule {
    pub rule: AdaptiveLoopRule,
    /// Merged `profile.rank2_adapters + rule.rank2_adapters`, pre-loaded once at registration.
    pub merged_rank2: Option<Arc<super::rank2_adapter::Rank2AdapterSet>>,
    /// Merged `profile.param_patches + rule.param_patches`, pre-compiled once at registration.
    pub merged_param_patches: Option<Arc<super::param_id::ParamPatchSet>>,
    /// Human-readable adapter labels for telemetry (e.g. `"cog_think_budget_pure(-0.10)"`).
    pub adapter_labels: Vec<String>,
}

pub type DecodingPolicySpecDualTempAlias = super::decoding_policy::DualTempSpec;

/// Declarative definition of one virtual model name exposed via `/v1/models`
/// and routed on `/v1/chat/completions` & `/v1/completions`.
///
/// Strictly separated from decoding controls: only declares attachable
/// weight/activation modules and an optional reference to a named `policy`
/// from top-level `policies` (inheriting `defaults` when omitted).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileSpec {
    #[serde(default)]
    pub description: Option<String>,
    /// Ordered list of `ple_overlay` adapter names (or direct `.ple` file paths)
    /// to mingle in priority order (later entries override earlier ones on row collision).
    #[serde(default)]
    pub ple_overlays: Vec<String>,
    /// List of `rank2_diff` adapters mingled linearly on output projections.
    #[serde(default)]
    pub rank2_adapters: Vec<Rank2Binding>,
    /// Optional `persona_cartridge` adapter name (or direct file path).
    #[serde(default)]
    pub persona_cartridge: Option<String>,
    /// Optional override of `gamma` for the bound persona cartridge.
    #[serde(default)]
    pub persona_gamma: Option<f32>,
    /// Optional override of 0-token refusal message.
    #[serde(default)]
    pub refusal_text: Option<String>,
    /// Optional dynamic layer-looping schedule (`[{"start": 12, "end": 28, "repeats": 2}]`).
    #[serde(default)]
    pub layer_loops: Vec<LayerLoopSpec>,
    /// Optional Adaptive Test-Time Compute rules triggered dynamically by prefill `monitors`
    /// (fast unlooped path on easy prompts, automatic looped + Pseudo-mHC promotion on hard prompts).
    #[serde(default)]
    pub adaptive_loops: Vec<AdaptiveLoopRule>,
    /// Optional real-time activation monitors / risk / PII / adult-content detectors.
    #[serde(default)]
    pub monitors: Vec<super::monitor::MonitorBinding>,
    /// Optional direct surgical parameter patches addressed by Parameter ID
    /// (e.g. `[{"id": "51.mlp#679", "op": "zero"}]`). No `.safetensors` file required.
    #[serde(default)]
    pub param_patches: Vec<super::param_id::ParamPatchSpec>,
    /// Optional native token-level decode dynamics (`lif` and/or `dual_branch`).
    #[serde(default)]
    pub decode_dynamics: Option<super::dynamics::DecodeDynamicsSpec>,
    /// Optional per-layer and per-loop-pass (`"all"`, `"pass1_only"`, `"loop_refine_only"`)
    /// MoE expert routing & weight overrides (`router_temp`, `expert_logit_biases`, `expert_weight_scales`).
    #[serde(default)]
    pub moe_overrides: Vec<super::moe_router::MoeExpertOverrideSpec>,
    /// Optional static N-gram / few-shot response-format bank name attached to every request on this profile.
    #[serde(default)]
    pub ngram_bank: Option<String>,
    /// When `true`, captures the prompt's MoE router signature during prefill and automatically
    /// switches to the matching domain's `CompiledNgramBank` before sampling token #0 (`0` extra forward pass).
    #[serde(default)]
    pub auto_router_ngram: bool,
    /// Optional explicit map `moe_domain_label -> ngram_bank_name` used when `auto_router_ngram` is `true`
    /// (falls back to matching `NgramBankSpec.domain_label` or `name`).
    #[serde(default)]
    pub router_ngram_map: BTreeMap<String, String>,
    /// Optional map `moe_domain_label -> target_profile_name` promoting decode to a domain-specialized
    /// profile (e.g. `.ple` overlay or specialist `moe_overrides`) at prefill completion with 0ms re-prefill.
    #[serde(default)]
    pub router_profile_map: BTreeMap<String, String>,
    /// Optional inference-engine Virtual Engram sidecar (`POST /v1/special/virtual_engrams`)
    /// injecting context-gated N-gram residual memory into intermediate layers of non-N-gram-native models.
    #[serde(default)]
    pub virtual_engram: Option<String>,
    /// Optional per-profile scale multiplier on the attached `virtual_engram` (default `1.0`).
    #[serde(default)]
    pub virtual_engram_scale: Option<f32>,
    /// Optional TIES-Mingling (`arXiv:2612.17246` §5.4) density `(0.0, 1.0]` resolving sign
    /// conflicts and trimming small coordinates across co-mounted `rank2_adapters`.
    #[serde(default)]
    pub ties_density: Option<f32>,
    /// Optional named decoding policy from top-level `policies` (merged over `defaults`).
    #[serde(default)]
    pub policy: Option<String>,
}

/// Top-level JSON config schema (`special_profiles.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpecialConfigFile {
    /// Server-wide default decoding policy applied to ALL models (base model included).
    #[serde(default)]
    pub defaults: DecodingPolicySpec,
    /// Named reusable model-agnostic decoding policies.
    #[serde(default)]
    pub policies: BTreeMap<String, DecodingPolicySpec>,
    /// Reusable attachable weight/activation adapter modules.
    #[serde(default)]
    pub adapters: BTreeMap<String, AdapterEntry>,
    /// Dynamic virtual model profiles (adapter mingling + optional policy reference).
    #[serde(default)]
    pub profiles: BTreeMap<String, ProfileSpec>,
}

/// Immutable, pre-resolved runtime snapshot of one virtual model profile.
#[derive(Debug, Clone)]
pub struct ResolvedProfile {
    pub name: String,
    pub revision: u64,
    /// Cache/batch discriminator derived **solely** from attached weight/activation
    /// adapters (`None` when the profile mounts no adapters, allowing full KV
    /// sharing and batching with the base model).
    pub adapter_cache_salt: Option<String>,
    pub spec: ProfileSpec,
    /// Effective model-agnostic decoding policy (`defaults` merged with `spec.policy`).
    pub decoding_policy: Arc<DecodingPolicySpec>,
    /// Resolved `.ple` overlay file paths in mingle order.
    pub resolved_ple_paths: Vec<PathBuf>,
    /// Pre-loaded mingled `SPLE v1` PLE overlay table (zero disk I/O during forward).
    pub ple_overlay: Option<Arc<super::ple_overlay::PleOverlayTable>>,
    /// Resolved Rank-2 / Heretic adapter bindings (path, alpha, optional sites filter & steer_scale).
    pub resolved_rank2: Vec<ResolvedRank2Binding>,
    /// Pre-loaded mingled Rank-2 output-projection diff adapters.
    pub rank2_adapters: Option<Arc<super::rank2_adapter::Rank2AdapterSet>>,
    /// Resolved `(path, gamma, refusal_text)` for the Persona Cartridge, if any.
    pub resolved_persona: Option<(PathBuf, f32, String)>,
    /// Pre-loaded Persona Cartridge (`W_scope/b_scope` + `L16..L32` CAA).
    pub persona_cartridge: Option<Arc<super::persona_cartridge::PersonaCartridge>>,
    /// Declarative dynamic layer-looping specs (empty when unlooped).
    pub layer_loops: Arc<Vec<LayerLoopSpec>>,
    /// Pre-resolved monitor-driven Adaptive Test-Time Compute / Auto-Think rules.
    pub adaptive_loops: Arc<Vec<ResolvedAdaptiveLoopRule>>,
    /// Pre-loaded real-time activation monitors (`flag` / `block` / `steer`).
    pub monitors: Option<Arc<super::monitor::MonitorSet>>,
    /// Pre-compiled direct surgical Parameter-ID patches (`zero` / `scale` / `add` / `clamp`).
    pub param_patches: Option<Arc<super::param_id::ParamPatchSet>>,
    /// Pre-loaded native decode-time dynamics controller (`LifController` / `DualBranchRule`).
    pub decode_dynamics: Option<Arc<super::dynamics::ResolvedDecodeDynamics>>,
}

impl ResolvedProfile {
    /// Returns `true` when this profile attaches at least one real-time activation monitor.
    #[inline]
    pub fn has_monitors(&self) -> bool {
        self.monitors
            .as_ref()
            .is_some_and(|m| !m.monitors.is_empty())
    }

    /// Returns `true` when this profile defines at least one active layer loop or single-pass
    /// block-delta sharpening/gain operator.
    #[inline]
    pub fn has_layer_loops(&self) -> bool {
        self.layer_loops
            .iter()
            .any(|s| s.start < s.end && (s.repeats > 1 || s.has_sharpen_or_gain()))
    }

    /// Returns `true` when this profile defines monitor-driven Adaptive Test-Time Compute,
    /// Auto-Think steering, or Adaptive Temperature rules.
    #[inline]
    pub fn has_adaptive_loops(&self) -> bool {
        self.adaptive_loops.iter().any(|r| r.rule.has_action())
    }

    /// Returns `true` when prefill must capture MoE router distributions to dispatch an N-gram bank
    /// or domain-specific decode profile before token #0.
    #[inline]
    pub fn needs_moe_prefill_capture(&self) -> bool {
        self.spec.auto_router_ngram || !self.spec.router_profile_map.is_empty()
    }

    /// Build a per-request promoted profile with optional dynamic `layer_loops`,
    /// merged `rank2_adapters` (e.g. Auto-Think depth steering), and/or merged `param_patches`,
    /// clearing `adaptive_loops` (preventing re-triggering) and assigning a distinct
    /// `adapter_cache_salt` so differently steered decode steps never mix in one batch.
    pub fn with_adaptive_promotion(
        &self,
        loops: Option<Vec<LayerLoopSpec>>,
        merged_rank2: Option<Arc<super::rank2_adapter::Rank2AdapterSet>>,
        merged_patches: Option<Arc<super::param_id::ParamPatchSet>>,
        salt_tag: &str,
    ) -> Arc<Self> {
        let mut promoted = self.clone();
        let mut hasher = DefaultHasher::new();
        promoted.adapter_cache_salt.hash(&mut hasher);
        "adaptive_promoted".hash(&mut hasher);
        salt_tag.hash(&mut hasher);
        if let Some(ref ls) = loops {
            for l in ls {
                l.hash(&mut hasher);
            }
            promoted.layer_loops = Arc::new(ls.clone());
        }
        if let Some(r2) = merged_rank2 {
            promoted.rank2_adapters = Some(r2);
        }
        if let Some(pp) = merged_patches {
            promoted.param_patches = Some(pp);
        }
        promoted.adapter_cache_salt = Some(format!("adapters:{:016x}", hasher.finish()));
        promoted.adaptive_loops = Arc::new(Vec::new());
        Arc::new(promoted)
    }

    /// Expand this profile's `layer_loops` for a loaded model with `physical_layers` layers.
    pub fn expand_layer_schedule(&self, physical_layers: usize) -> Option<Vec<usize>> {
        expand_layer_loops(&self.layer_loops, physical_layers)
    }
}

struct RegistryState {
    config: SpecialConfigFile,
    defaults_policy: Arc<DecodingPolicySpec>,
    resolved: BTreeMap<String, Arc<ResolvedProfile>>,
}

/// Live hot-reloadable registry of decoding policies, adapters, and virtual profiles.
pub struct SpecialRegistry {
    config_path: RwLock<Option<PathBuf>>,
    revision: AtomicU64,
    state: RwLock<RegistryState>,
}

impl SpecialRegistry {
    pub fn new(config_path: Option<PathBuf>) -> Self {
        Self {
            config_path: RwLock::new(config_path),
            revision: AtomicU64::new(0),
            state: RwLock::new(RegistryState {
                config: SpecialConfigFile::default(),
                defaults_policy: Arc::new(DecodingPolicySpec::default()),
                resolved: BTreeMap::new(),
            }),
        }
    }

    pub fn config_path(&self) -> Option<PathBuf> {
        self.config_path.read().ok().and_then(|g| g.clone())
    }

    pub fn set_config_path(&self, path: PathBuf) {
        if let Ok(mut g) = self.config_path.write() {
            *g = Some(path);
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// Resolve a virtual model name to its live immutable snapshot, or `None`
    /// if the name refers to the base model.
    pub fn resolve(&self, model_name: &str) -> Option<Arc<ResolvedProfile>> {
        self.state.read().ok()?.resolved.get(model_name).cloned()
    }

    /// Resolve the effective model-agnostic decoding policy for **any** model
    /// name (base model -> server `defaults`; virtual profile -> `defaults`
    /// overlaid with the profile's optional named `policy`).
    pub fn resolve_decoding_policy(&self, model_name: &str) -> Arc<DecodingPolicySpec> {
        let Ok(guard) = self.state.read() else {
            return Arc::new(DecodingPolicySpec::default());
        };
        if let Some(profile) = guard.resolved.get(model_name) {
            return Arc::clone(&profile.decoding_policy);
        }
        Arc::clone(&guard.defaults_policy)
    }

    /// Return the server-wide default decoding policy (applies to all models).
    pub fn defaults_policy(&self) -> Arc<DecodingPolicySpec> {
        self.state
            .read()
            .map(|s| Arc::clone(&s.defaults_policy))
            .unwrap_or_else(|_| Arc::new(DecodingPolicySpec::default()))
    }

    /// List all registered virtual model profiles.
    pub fn list_profiles(&self) -> Vec<Arc<ResolvedProfile>> {
        self.state
            .read()
            .map(|s| s.resolved.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Snapshot the full JSON config for inspection endpoints.
    pub fn config_snapshot(&self) -> SpecialConfigFile {
        self.state
            .read()
            .map(|s| s.config.clone())
            .unwrap_or_default()
    }

    /// Reload config from disk (if a config path is configured and exists),
    /// rebuilding all resolved profiles & decoding policies.
    pub fn reload_from_disk(&self) -> Result<u64> {
        let Some(path) = self.config_path() else {
            return Ok(self.revision());
        };
        if !path.exists() {
            tracing::info!(
                "special profile config {} does not exist yet; starting with empty registry",
                path.display()
            );
            return Ok(self.revision());
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read special profiles config {}", path.display()))?;
        let parsed: SpecialConfigFile = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse special profiles JSON {}", path.display()))?;
        let rev = self.apply_config(parsed)?;
        tracing::info!(
            revision = rev,
            path = %path.display(),
            "reloaded special model profiles & decoding policies"
        );
        Ok(rev)
    }

    /// Update the server-wide default decoding policy live (applies to base
    /// model and all profiles inheriting defaults).
    pub fn set_defaults(&self, defaults: DecodingPolicySpec) -> Result<u64> {
        let mut cfg = self.config_snapshot();
        cfg.defaults = defaults;
        let rev = self.apply_config(cfg.clone())?;
        self.persist_if_configured(&cfg)?;
        Ok(rev)
    }

    /// Register or update a named model-agnostic decoding policy live.
    pub fn upsert_policy(&self, name: String, policy: DecodingPolicySpec) -> Result<u64> {
        let mut cfg = self.config_snapshot();
        cfg.policies.insert(name, policy);
        let rev = self.apply_config(cfg.clone())?;
        self.persist_if_configured(&cfg)?;
        Ok(rev)
    }

    /// Delete a named decoding policy live.
    pub fn delete_policy(&self, name: &str) -> Result<bool> {
        let mut cfg = self.config_snapshot();
        let removed = cfg.policies.remove(name).is_some();
        if removed {
            self.apply_config(cfg.clone())?;
            self.persist_if_configured(&cfg)?;
        }
        Ok(removed)
    }

    /// Register or update a single named adapter, re-resolve all profiles that
    /// reference it, persist to disk (if configured), and bump revision.
    pub fn upsert_adapter(&self, name: String, entry: AdapterEntry) -> Result<u64> {
        let mut cfg = self.config_snapshot();
        cfg.adapters.insert(name, entry);
        let rev = self.apply_config(cfg.clone())?;
        self.persist_if_configured(&cfg)?;
        Ok(rev)
    }

    /// Register or update a virtual model profile (with any mingled adapters),
    /// persist to disk (if configured), and bump revision.
    pub fn upsert_profile(&self, name: String, spec: ProfileSpec) -> Result<u64> {
        let mut cfg = self.config_snapshot();
        cfg.profiles.insert(name, spec);
        let rev = self.apply_config(cfg.clone())?;
        self.persist_if_configured(&cfg)?;
        Ok(rev)
    }

    /// Remove a virtual model profile live.
    pub fn delete_profile(&self, name: &str) -> Result<bool> {
        let mut cfg = self.config_snapshot();
        let removed = cfg.profiles.remove(name).is_some();
        if removed {
            self.apply_config(cfg.clone())?;
            self.persist_if_configured(&cfg)?;
        }
        Ok(removed)
    }

    fn apply_config(&self, config: SpecialConfigFile) -> Result<u64> {
        let rev = self.revision.fetch_add(1, Ordering::AcqRel) + 1;
        let defaults_policy = Arc::new(config.defaults.clone());
        let resolved = resolve_all(&config, rev);
        let mut guard = self
            .state
            .write()
            .map_err(|_| anyhow::anyhow!("special registry lock poisoned"))?;
        guard.config = config;
        guard.defaults_policy = defaults_policy;
        guard.resolved = resolved;
        Ok(rev)
    }

    fn persist_if_configured(&self, config: &SpecialConfigFile) -> Result<()> {
        let Some(path) = self.config_path() else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        let body = serde_json::to_string_pretty(config)?;
        std::fs::write(&tmp, format!("{body}\n"))?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }
}

/// Compute a deterministic cache/batch salt purely from weight/activation
/// adapter bindings (and their on-disk file mtime+size so hot-retrained
/// adapters invalidate stale KV entries, while policy-only changes do NOT).
fn compute_adapter_cache_salt(
    ple_paths: &[PathBuf],
    rank2: &[ResolvedRank2Binding],
    persona: Option<&(PathBuf, f32, String)>,
    layer_loops: &[LayerLoopSpec],
    monitors: &[super::monitor::ResolvedMonitorBinding],
    param_patches: &[super::param_id::ParamPatchSpec],
    moe_overrides: &[super::moe_router::MoeExpertOverrideSpec],
    needs_router_capture: bool,
    virtual_engram: Option<&str>,
    virtual_engram_scale: Option<f32>,
    ties_density: Option<f32>,
) -> Option<String> {
    let has_loops = layer_loops
        .iter()
        .any(|s| s.start < s.end && (s.repeats > 1 || s.has_sharpen_or_gain()));
    if ple_paths.is_empty()
        && rank2.is_empty()
        && persona.is_none()
        && !has_loops
        && monitors.is_empty()
        && param_patches.is_empty()
        && moe_overrides.is_empty()
        && !needs_router_capture
        && virtual_engram.is_none()
    {
        return None;
    }
    let mut hasher = DefaultHasher::new();
    let hash_file_sig = |h: &mut DefaultHasher, p: &PathBuf| {
        p.hash(h);
        if let Ok(meta) = std::fs::metadata(p) {
            meta.len().hash(h);
            if let Ok(mtime) = meta.modified()
                && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
            {
                dur.as_nanos().hash(h);
            }
        }
    };

    "ple".hash(&mut hasher);
    for p in ple_paths {
        hash_file_sig(&mut hasher, p);
    }
    "rank2".hash(&mut hasher);
    for b in rank2 {
        hash_file_sig(&mut hasher, &b.path);
        b.alpha.to_bits().hash(&mut hasher);
        b.sites.hash(&mut hasher);
        b.steer_scale.map(f32::to_bits).hash(&mut hasher);
    }
    "persona".hash(&mut hasher);
    if let Some((p, gamma, _)) = persona {
        hash_file_sig(&mut hasher, p);
        gamma.to_bits().hash(&mut hasher);
    }
    "layer_loops".hash(&mut hasher);
    for l in layer_loops {
        if l.start < l.end && l.repeats > 1 {
            l.hash(&mut hasher);
        }
    }
    "monitors".hash(&mut hasher);
    for m in monitors {
        m.label.hash(&mut hasher);
        if let Some(ref p) = m.path {
            hash_file_sig(&mut hasher, p);
        }
        m.intrinsic.hash(&mut hasher);
        m.polarity.hash(&mut hasher);
        for pe in &m.params {
            pe.id.hash(&mut hasher);
            pe.weight.to_bits().hash(&mut hasher);
            pe.baseline.to_bits().hash(&mut hasher);
            pe.target.to_bits().hash(&mut hasher);
        }
        m.sites.hash(&mut hasher);
        m.threshold.to_bits().hash(&mut hasher);
        m.action.hash(&mut hasher);
        m.steer_scale.map(f32::to_bits).hash(&mut hasher);
        m.monitor_decode.hash(&mut hasher);
    }
    "param_patches".hash(&mut hasher);
    for pp in param_patches {
        pp.hash_into(&mut hasher);
    }
    if !moe_overrides.is_empty() {
        "moe_overrides".hash(&mut hasher);
        for mo in moe_overrides {
            mo.hash_into(&mut hasher);
        }
    }
    if needs_router_capture {
        "moe_router_capture".hash(&mut hasher);
    }
    if let Some(ve) = virtual_engram {
        "virtual_engram".hash(&mut hasher);
        ve.hash(&mut hasher);
        virtual_engram_scale.map(f32::to_bits).hash(&mut hasher);
    }
    if let Some(td) = ties_density {
        "ties_density".hash(&mut hasher);
        td.to_bits().hash(&mut hasher);
    }
    Some(format!("adapters:{:016x}", hasher.finish()))
}

fn resolve_all(config: &SpecialConfigFile, revision: u64) -> BTreeMap<String, Arc<ResolvedProfile>> {
    let mut out = BTreeMap::new();
    for (name, spec) in &config.profiles {
        let mut ple_paths = Vec::new();
        for item in &spec.ple_overlays {
            if let Some(entry) = config.adapters.get(item) {
                if entry.kind == AdapterKind::PleOverlay {
                    ple_paths.push(PathBuf::from(&entry.path));
                }
            } else {
                ple_paths.push(PathBuf::from(item));
            }
        }

        let mut rank2 = Vec::new();
        for binding in &spec.rank2_adapters {
            if let Some(entry) = config.adapters.get(&binding.name) {
                if entry.kind == AdapterKind::Rank2Diff {
                    rank2.push(ResolvedRank2Binding {
                        path: PathBuf::from(&entry.path),
                        alpha: binding.alpha,
                        sites: binding.sites.clone(),
                        steer_scale: binding.steer_scale,
                    });
                }
            } else {
                rank2.push(ResolvedRank2Binding {
                    path: PathBuf::from(&binding.name),
                    alpha: binding.alpha,
                    sites: binding.sites.clone(),
                    steer_scale: binding.steer_scale,
                });
            }
        }

        let persona = spec.persona_cartridge.as_ref().map(|item| {
            if let Some(entry) = config.adapters.get(item) {
                let gamma = spec.persona_gamma.or(entry.gamma).unwrap_or(0.35);
                let refusal = spec
                    .refusal_text
                    .clone()
                    .or_else(|| entry.refusal_text.clone())
                    .unwrap_or_else(|| {
                        "죄송합니다. 요청하신 내용은 현재 지정된 페르소나/업무 범위를 벗어납니다."
                            .to_string()
                    });
                (PathBuf::from(&entry.path), gamma, refusal)
            } else {
                let gamma = spec.persona_gamma.unwrap_or(0.35);
                let refusal = spec.refusal_text.clone().unwrap_or_else(|| {
                    "죄송합니다. 요청하신 내용은 현재 지정된 페르소나/업무 범위를 벗어납니다."
                        .to_string()
                });
                (PathBuf::from(item), gamma, refusal)
            }
        });

        let decoding_policy = Arc::new(match spec.policy.as_deref() {
            Some(policy_name) => match config.policies.get(policy_name) {
                Some(named) => named.merge_over(&config.defaults),
                None => {
                    tracing::warn!(
                        profile = %name,
                        policy = %policy_name,
                        "referenced decoding policy not found; falling back to defaults"
                    );
                    config.defaults.clone()
                }
            },
            None => config.defaults.clone(),
        });

        let ple_overlay = if ple_paths.is_empty() {
            None
        } else {
            match super::ple_overlay::PleOverlayTable::load_mingled(&ple_paths) {
                Ok(tbl) => {
                    tracing::info!(
                        profile = %name,
                        overlays = tbl.source_count,
                        rows = tbl.rows.len(),
                        "loaded mingled SPLE v1 PLE overlay"
                    );
                    Some(tbl)
                }
                Err(err) => {
                    tracing::warn!(profile = %name, "failed to load PLE overlay: {err}");
                    None
                }
            }
        };

        let rank2_adapters = if rank2.is_empty() {
            None
        } else {
            match super::rank2_adapter::Rank2AdapterSet::load_mingled_with_ties(
                &rank2,
                spec.ties_density,
            ) {
                Ok(set) if !set.by_site.is_empty() => {
                    tracing::info!(
                        profile = %name,
                        adapters = set.adapter_count,
                        sites = set.by_site.len(),
                        "loaded mingled Rank-2 output-projection diff adapters"
                    );
                    Some(set)
                }
                Ok(_) => None,
                Err(err) => {
                    tracing::warn!(profile = %name, "failed to load Rank-2 adapters: {err}");
                    None
                }
            }
        };

        let persona_cartridge = persona.as_ref().and_then(|(path, gamma, refusal)| {
            match super::persona_cartridge::PersonaCartridge::load(path, *gamma, refusal.clone()) {
                Ok(cart) => {
                    tracing::info!(
                        profile = %name,
                        caa_layers = cart.caa_by_layer.len(),
                        gamma = cart.gamma,
                        "loaded Persona Cartridge"
                    );
                    Some(cart)
                }
                Err(err) => {
                    tracing::warn!(profile = %name, "failed to load Persona Cartridge: {err}");
                    None
                }
            }
        });

        let mut resolved_monitors = Vec::new();
        for mb in &spec.monitors {
            let path = if mb.params.is_empty() && mb.intrinsic.is_none() {
                let lookup_key = mb.adapter.as_deref().unwrap_or(&mb.name);
                Some(if let Some(entry) = config.adapters.get(lookup_key) {
                    PathBuf::from(&entry.path)
                } else {
                    PathBuf::from(lookup_key)
                })
            } else {
                None
            };
            let label = mb.label.clone().unwrap_or_else(|| mb.name.clone());
            let block_text = mb.block_text.clone().unwrap_or_else(|| {
                format!("요청이 안전/정책 감지기({label})에 의해 차단되었습니다.")
            });
            resolved_monitors.push(super::monitor::ResolvedMonitorBinding {
                label,
                path,
                intrinsic: mb.intrinsic.clone(),
                polarity: mb.polarity.clone(),
                params: mb.params.clone(),
                sites: mb.sites.clone(),
                threshold: mb.threshold,
                action: mb.action,
                block_text,
                steer_scale: mb.steer_scale,
                monitor_decode: mb.monitor_decode,
            });
        }

        let monitors = if resolved_monitors.is_empty() {
            None
        } else {
            match super::monitor::MonitorSet::load_all(&resolved_monitors) {
                Ok(set) if !set.monitors.is_empty() => {
                    tracing::info!(
                        profile = %name,
                        monitors = set.monitors.len(),
                        watched_sites = set.watched_sites.len(),
                        "loaded real-time activation monitors"
                    );
                    Some(set)
                }
                Ok(_) => None,
                Err(err) => {
                    tracing::warn!(profile = %name, "failed to load activation monitors: {err}");
                    None
                }
            }
        };

        let param_patches = if spec.param_patches.is_empty() {
            None
        } else {
            match super::param_id::ParamPatchSet::compile(&spec.param_patches) {
                Ok(set) if !set.by_site.is_empty() => {
                    tracing::info!(
                        profile = %name,
                        patches = set.patch_count,
                        sites = set.by_site.len(),
                        "compiled surgical Parameter-ID patches"
                    );
                    Some(set)
                }
                Ok(_) => None,
                Err(err) => {
                    tracing::warn!(profile = %name, "failed to compile param_patches: {err}");
                    None
                }
            }
        };

        let layer_loops = Arc::new(spec.layer_loops.clone());
        let mut resolved_adaptive: Vec<ResolvedAdaptiveLoopRule> =
            Vec::with_capacity(spec.adaptive_loops.len());
        for rule in &spec.adaptive_loops {
            let mut merged_r2_bindings = rank2.clone();
            let mut adapter_labels = Vec::new();
            for rb in &rule.rank2_adapters {
                let path = if let Some(entry) = config.adapters.get(&rb.name) {
                    PathBuf::from(&entry.path)
                } else {
                    PathBuf::from(&rb.name)
                };
                if let Some(s) = rb.steer_scale {
                    adapter_labels.push(format!("{}({:+.2})", rb.name, s));
                } else {
                    adapter_labels.push(format!("{}(a={:.2})", rb.name, rb.alpha));
                }
                merged_r2_bindings.push(ResolvedRank2Binding {
                    path,
                    alpha: rb.alpha,
                    sites: rb.sites.clone(),
                    steer_scale: rb.steer_scale,
                });
            }
            let merged_rank2 = if rule.rank2_adapters.is_empty() {
                None
            } else {
                match super::rank2_adapter::Rank2AdapterSet::load_mingled_with_ties(
                    &merged_r2_bindings,
                    spec.ties_density,
                ) {
                    Ok(set) if !set.by_site.is_empty() => Some(set),
                    Ok(_) => None,
                    Err(err) => {
                        tracing::warn!(
                            profile = %name,
                            monitor = %rule.monitor,
                            "failed to pre-load adaptive_loops rank2_adapters: {err}"
                        );
                        None
                    }
                }
            };
            let merged_param_patches = if rule.param_patches.is_empty() {
                None
            } else {
                let mut combined = spec.param_patches.clone();
                combined.extend(rule.param_patches.clone());
                match super::param_id::ParamPatchSet::compile(&combined) {
                    Ok(set) if !set.by_site.is_empty() => Some(set),
                    Ok(_) => None,
                    Err(err) => {
                        tracing::warn!(
                            profile = %name,
                            monitor = %rule.monitor,
                            "failed to pre-compile adaptive_loops param_patches: {err}"
                        );
                        None
                    }
                }
            };
            resolved_adaptive.push(ResolvedAdaptiveLoopRule {
                rule: rule.clone(),
                merged_rank2,
                merged_param_patches,
                adapter_labels,
            });
        }
        let adaptive_loops = Arc::new(resolved_adaptive);
        let decode_dynamics = spec.decode_dynamics.as_ref().map(|dyn_spec| {
            let resolve_list = |bindings: &[Rank2Binding]| -> Option<Arc<super::rank2_adapter::Rank2AdapterSet>> {
                if bindings.is_empty() {
                    return None;
                }
                let resolved: Vec<ResolvedRank2Binding> = bindings
                    .iter()
                    .map(|b| {
                        let p = config
                            .adapters
                            .get(&b.name)
                            .map(|e| PathBuf::from(&e.path))
                            .unwrap_or_else(|| PathBuf::from(&b.name));
                        ResolvedRank2Binding {
                            path: p,
                            alpha: b.alpha,
                            sites: b.sites.clone(),
                            steer_scale: b.steer_scale,
                        }
                    })
                    .collect();
                super::rank2_adapter::Rank2AdapterSet::load_mingled(&resolved).ok()
            };
            let refractory_adapter_set = dyn_spec
                .lif
                .as_ref()
                .and_then(|l| resolve_list(&l.refractory_adapters));
            let error_branch_set = dyn_spec
                .dual_branch
                .as_ref()
                .and_then(|d| resolve_list(&d.error_branch_adapters));
            let clean_branch_set = dyn_spec
                .dual_branch
                .as_ref()
                .and_then(|d| resolve_list(&d.clean_branch_adapters));
            let control_graph = dyn_spec.control_graph.as_ref().map(|cg| {
                let mut rules: Vec<super::control_graph::ResolvedControlRule> = cg
                    .rules
                    .iter()
                    .map(|r| super::control_graph::ResolvedControlRule {
                        spec: r.clone(),
                        adapter_set: resolve_list(&r.adapters),
                    })
                    .collect();
                rules.sort_by(|a, b| b.spec.priority.cmp(&a.spec.priority));
                Arc::new(super::control_graph::ResolvedControlGraph {
                    update_every_tokens: cg.update_every_tokens,
                    rules,
                })
            });
            Arc::new(super::dynamics::ResolvedDecodeDynamics {
                spec: dyn_spec.clone(),
                refractory_adapter_set,
                error_branch_set,
                clean_branch_set,
                control_graph,
            })
        });
        let adapter_cache_salt = compute_adapter_cache_salt(
            &ple_paths,
            &rank2,
            persona.as_ref(),
            &layer_loops,
            &resolved_monitors,
            &spec.param_patches,
            &spec.moe_overrides,
            spec.auto_router_ngram || !spec.router_profile_map.is_empty(),
            spec.virtual_engram.as_deref(),
            spec.virtual_engram_scale,
            spec.ties_density,
        );
        out.insert(
            name.clone(),
            Arc::new(ResolvedProfile {
                name: name.clone(),
                revision,
                adapter_cache_salt,
                spec: spec.clone(),
                decoding_policy,
                resolved_ple_paths: ple_paths,
                ple_overlay,
                resolved_rank2: rank2,
                rank2_adapters,
                resolved_persona: persona,
                persona_cartridge,
                layer_loops,
                adaptive_loops,
                monitors,
                param_patches,
                decode_dynamics,
            }),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::special::decoding_policy::{DualTempSpec, ScriptMaskSpec};

    #[test]
    fn policy_only_profiles_keep_adapter_cache_salt_none_and_batch_with_base() {
        let reg = SpecialRegistry::new(None);
        reg.set_defaults(DecodingPolicySpec {
            default_reasoning_effort: Some("off".into()),
            script_mask: Some(ScriptMaskSpec {
                enabled: true,
                block_ranges: vec!["cjk".into(), "kana".into()],
            }),
            dual_temp: Some(DualTempSpec {
                think_temp: 0.9,
                answer_temp: 0.6,
                close_tags: vec![],
            }),
            ..Default::default()
        })
        .unwrap();
        reg.upsert_policy(
            "think_high".into(),
            DecodingPolicySpec {
                default_reasoning_effort: Some("high".into()),
                ..Default::default()
            },
        )
        .unwrap();
        reg.upsert_profile(
            "base-think-high".into(),
            ProfileSpec {
                policy: Some("think_high".into()),
                ..Default::default()
            },
        )
        .unwrap();

        // Base model inherits server defaults directly (no profile needed).
        let base_policy = reg.resolve_decoding_policy("any-base-model");
        assert_eq!(base_policy.default_reasoning_effort.as_deref(), Some("off"));
        assert!(base_policy.dual_temp.is_some());

        // Policy-only profile overrides reasoning_effort, inherits dual_temp + script_mask,
        // AND shares KV cache / batch compatibility with the base model!
        let prof = reg.resolve("base-think-high").unwrap();
        assert!(prof.adapter_cache_salt.is_none());
        assert!(crate::special::profiles_batch_compatible(Some(&prof), None));
        assert_eq!(
            prof.decoding_policy.default_reasoning_effort.as_deref(),
            Some("high")
        );
        assert!(prof.decoding_policy.dual_temp.is_some());
    }

    #[test]
    fn expand_layer_loops_over_cap_never_truncates_tail_coda_layers() {
        let physical_layers = 140usize; // 140 * 4 = 560 -> clamped to 512 max_virtual
        let specs = vec![LayerLoopSpec {
            start: 10,
            end: 100,
            repeats: 8,
            mhc_beta: None,
            mhc_mode: None,
            sharpen_eps: None,
            sharpen_gain: None,
        }];
        let sched = expand_layer_loops(&specs, physical_layers).expect("loop schedule");
        assert!(sched.len() <= 512, "schedule len {} <= 512", sched.len());
        // Tail coda layers 100..140 must all be preserved in exact order at the end!
        let tail = &sched[sched.len() - 40..];
        let expected_tail: Vec<usize> = (100..140).collect();
        assert_eq!(tail, expected_tail.as_slice());
    }
}
