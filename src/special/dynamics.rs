// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Native token-level decode-time dynamical controllers (`LifController` + `DualBranchErrorRule`).
//!
//! Eliminates Python chunk-by-chunk re-prefill round-trips for:
//! 1. **Closed-Loop Leaky Integrate-and-Fire (LIF) Residual Steering** (Track 05):
//!    Drives membrane potential `S_{t+1} = lambda * S_t + alpha * I_t` across decode ticks,
//!    smoothly ramping steering scale & temperature through `BUILDUP -> PEAK_FIRE -> REFRACTORY`
//!    with 0ms KV re-prefill overhead.
//! 2. **Dual-Branch Artificial dACC Executive Control** (Track 02):
//!    Watches live error/hallucination monitors (`ERN`, `hallucination`, `pharmacology_error`);
//!    switches instantaneously between `Error/Brake` (`focus` OFF, `self_correction + caution` ON)
//!    and `Clean/Commit` (`focus_concentration + goal_persistence` ON).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

use mlxcel_core::cache::SequenceId;
use serde::{Deserialize, Serialize};

use super::control_graph::{ControlEvalCtx, ControlGraphSpec, ResolvedControlGraph};
use super::monitor::{LiveMonitorTrack, MonitorResult};
use super::rank2_adapter::Rank2AdapterSet;
use super::registry::Rank2Binding;

fn default_lif_lambda() -> f32 {
    0.85
}
fn default_lif_alpha() -> f32 {
    0.42
}
fn default_lif_threshold() -> f32 {
    1.20
}
fn default_lif_refrac_reset() -> f32 {
    -0.80
}
fn default_lif_refrac_recovery() -> f32 {
    0.44
}
fn default_eval_every() -> usize {
    16
}
fn default_err_threshold() -> f32 {
    0.65
}

/// Declarative Closed-Loop LIF state-machine config attached to `ProfileSpec.decode_dynamics`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifDynamicsSpec {
    /// Initial membrane potential `S_0` (default `0.20`).
    #[serde(default = "default_s_init")]
    pub s_init: f32,
    /// Leak factor `lambda` per update step (default `0.85`).
    #[serde(default = "default_lif_lambda")]
    pub decay_lambda: f32,
    /// Input integration gain `alpha` (default `0.42`).
    #[serde(default = "default_lif_alpha")]
    pub drive_alpha: f32,
    /// Optional monitor label whose live score drives `I_t` (falls back to constant `1.0` drive).
    #[serde(default)]
    pub drive_monitor: Option<String>,
    /// Firing threshold `theta` transitioning `BUILDUP -> PEAK_FIRE -> REFRACTORY` (default `1.20`).
    #[serde(default = "default_lif_threshold")]
    pub fire_threshold: f32,
    /// Refractory hyperpolarization reset value `S_refrac < 0` (default `-0.80`).
    #[serde(default = "default_lif_refrac_reset")]
    pub refractory_reset: f32,
    /// Recovery increment per step during refractory phase (default `+0.44`).
    #[serde(default = "default_lif_refrac_recovery")]
    pub refractory_recovery: f32,
    /// Update cadence in decoded tokens (default `16`).
    #[serde(default = "default_eval_every")]
    pub update_every_tokens: usize,
    /// Temperature during `BUILDUP`, `PEAK_FIRE`, and `REFRACTORY`.
    #[serde(default)]
    pub buildup_temp: Option<f32>,
    #[serde(default)]
    pub peak_temp: Option<f32>,
    #[serde(default)]
    pub refractory_temp: Option<f32>,
    /// Optional separate adapter set activated during `REFRACTORY` (e.g. `-arousal, +mortality`).
    #[serde(default)]
    pub refractory_adapters: Vec<Rank2Binding>,
}

fn default_s_init() -> f32 {
    0.20
}

/// Declarative Dual-Branch Artificial dACC controller (`ERN -> Brake vs Focus`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualBranchSpec {
    /// Monitor labels that trigger the Error/Brake branch when `score >= threshold`.
    pub error_monitors: Vec<String>,
    /// Trigger threshold (default `0.65`).
    #[serde(default = "default_err_threshold")]
    pub threshold: f32,
    /// Update cadence in decoded tokens (default `16`).
    #[serde(default = "default_eval_every")]
    pub update_every_tokens: usize,
    /// Adapters active in Branch A (Error detected: `self_correction + caution`, NO `focus`!).
    #[serde(default)]
    pub error_branch_adapters: Vec<Rank2Binding>,
    /// Adapters active in Branch B (Clean derivation: `focus_concentration + goal_persistence`).
    #[serde(default)]
    pub clean_branch_adapters: Vec<Rank2Binding>,
    /// Optional temperature overrides for Branch A / Branch B.
    #[serde(default)]
    pub error_temp: Option<f32>,
    #[serde(default)]
    pub clean_temp: Option<f32>,
}

/// Top-level declarative decode-time dynamics config on `ProfileSpec`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecodeDynamicsSpec {
    #[serde(default)]
    pub lif: Option<LifDynamicsSpec>,
    #[serde(default)]
    pub dual_branch: Option<DualBranchSpec>,
    #[serde(default)]
    pub control_graph: Option<ControlGraphSpec>,
}

/// Pre-loaded runtime bundle attached to `ResolvedProfile`.
#[derive(Debug, Clone)]
pub struct ResolvedDecodeDynamics {
    pub spec: DecodeDynamicsSpec,
    pub refractory_adapter_set: Option<Arc<Rank2AdapterSet>>,
    pub error_branch_set: Option<Arc<Rank2AdapterSet>>,
    pub clean_branch_set: Option<Arc<Rank2AdapterSet>>,
    pub control_graph: Option<Arc<ResolvedControlGraph>>,
}

/// Live per-tick override applied inside `rank2_adapter::apply_active_rank2_current_layer`.
#[derive(Debug, Clone)]
pub struct ActiveDynamicsOverride {
    /// Multiplier applied to the profile's base rank-2 steering bias/scale (e.g. LIF ramp).
    pub base_scale_mult: f32,
    /// Optional replacement/additional adapter set (e.g. Refractory or Dual-Branch active branch).
    pub extra_adapters: Option<Arc<Rank2AdapterSet>>,
    /// Whether `extra_adapters` replaces the profile's base rank-2 adapters (true for Refractory / DualBranch).
    pub replace_base: bool,
}

/// Output of one decode-time dynamics tick (used by `decode_tick.rs` to adjust temperature).
#[derive(Debug, Clone, Serialize)]
pub struct DynamicsTickUpdate {
    pub phase: String,
    pub membrane_s: f32,
    pub scale_mult: f32,
    pub override_temp: Option<f32>,
    pub force_close_thinking: bool,
}

/// One per-token decode dynamics trace snapshot stored in the zero-copy ring buffer.
#[derive(Debug, Clone, Serialize)]
pub struct DynamicsTracePoint {
    pub step_tokens: usize,
    pub phase: String,
    pub membrane_s: f32,
    pub scale_mult: f32,
    pub override_temp: Option<f32>,
    pub monitors: BTreeMap<String, f32>,
}

struct SeqDynamicsState {
    step_tokens: usize,
    membrane_s: f32,
    fired_last_tick: bool,
    last_phase: String,
    phase_streak_ticks: usize,
    rule_cooldowns: HashMap<String, usize>,
    forced_close_sent: bool,
    active_override: Option<ActiveDynamicsOverride>,
    trace: Vec<DynamicsTracePoint>,
}

static SEQ_DYNAMICS: OnceLock<Mutex<HashMap<SequenceId, SeqDynamicsState>>> = OnceLock::new();
static LATEST_TRACE: OnceLock<Mutex<Vec<DynamicsTracePoint>>> = OnceLock::new();

fn table() -> &'static Mutex<HashMap<SequenceId, SeqDynamicsState>> {
    SEQ_DYNAMICS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn latest_trace_buf() -> &'static Mutex<Vec<DynamicsTracePoint>> {
    LATEST_TRACE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Read the per-token decode dynamics trace of the most recent active/completed sequence.
pub fn latest_trace_json() -> serde_json::Value {
    let pts = latest_trace_buf().lock().unwrap().clone();
    serde_json::json!({
        "count": pts.len(),
        "trace": pts,
    })
}

pub fn clear_trace() {
    latest_trace_buf().lock().unwrap().clear();
}

thread_local! {
    static CURRENT_DYNAMICS_OVERRIDE: RefCell<Option<ActiveDynamicsOverride>> = const { RefCell::new(None) };
}

pub fn set_current_dynamics_override(ov: Option<ActiveDynamicsOverride>) {
    CURRENT_DYNAMICS_OVERRIDE.with(|slot| {
        *slot.borrow_mut() = ov;
    });
}

pub fn current_dynamics_override() -> Option<ActiveDynamicsOverride> {
    CURRENT_DYNAMICS_OVERRIDE.with(|slot| slot.borrow().clone())
}

pub fn clear_sequence_dynamics(seq_id: SequenceId) {
    if let Some(st) = table().lock().unwrap().remove(&seq_id)
        && !st.trace.is_empty()
    {
        *latest_trace_buf().lock().unwrap() = st.trace;
    }
}

/// Prepare thread-local dynamics override before running one decode step for `seq_id`.
pub fn activate_for_sequence(seq_id: SequenceId, dynamics: Option<&ResolvedDecodeDynamics>) {
    if dynamics.is_none() {
        set_current_dynamics_override(None);
        return;
    }
    let ov = table()
        .lock()
        .unwrap()
        .get(&seq_id)
        .and_then(|s| s.active_override.clone());
    set_current_dynamics_override(ov);
}

/// Determine whether `Flag` decode monitors need GPU sampling on the upcoming decode step.
/// Samples every token for the first 4 tokens (to lock in `baseline_score` immediately),
/// then every `(cadence / 4).clamp(1, 4)` tokens (cutting decode monitor overhead by up to 75%).
pub fn should_sample_decode_monitors(
    seq_id: SequenceId,
    dynamics: Option<&ResolvedDecodeDynamics>,
) -> bool {
    let Some(dyn_ctrl) = dynamics else {
        return true;
    };
    let cadence = dyn_ctrl
        .control_graph
        .as_ref()
        .map(|cg| cg.update_every_tokens)
        .or_else(|| dyn_ctrl.spec.lif.as_ref().map(|l| l.update_every_tokens))
        .or_else(|| {
            dyn_ctrl
                .spec
                .dual_branch
                .as_ref()
                .map(|d| d.update_every_tokens)
        })
        .unwrap_or(1)
        .max(1);
    let stride = (cadence / 4).clamp(1, 4);
    if stride <= 1 {
        return true;
    }
    let next_step = table()
        .lock()
        .unwrap()
        .get(&seq_id)
        .map_or(1, |s| s.step_tokens + 1);
    next_step <= 4 || next_step % stride == 0 || next_step % cadence == 0
}

/// Advance LIF / Dual-Branch / ControlGraph state after one decoded token using live monitor scores.
pub fn step_after_decode(
    seq_id: SequenceId,
    dynamics: &ResolvedDecodeDynamics,
    latest_monitors: Option<&[MonitorResult]>,
    live_monitors: Option<&HashMap<String, LiveMonitorTrack>>,
    in_think_tokens: usize,
    past_think_close: bool,
) -> Option<DynamicsTickUpdate> {
    let mut guard = table().lock().unwrap();
    let init_s = dynamics.spec.lif.as_ref().map_or(0.0, |l| l.s_init);
    let st = guard.entry(seq_id).or_insert_with(|| SeqDynamicsState {
        step_tokens: 0,
        membrane_s: init_s,
        fired_last_tick: false,
        last_phase: "INIT".to_string(),
        phase_streak_ticks: 0,
        rule_cooldowns: HashMap::new(),
        forced_close_sent: false,
        active_override: None,
        trace: Vec::with_capacity(256),
    });
    st.step_tokens += 1;

    let mon_map = || -> BTreeMap<String, f32> {
        let mut m: BTreeMap<String, f32> = latest_monitors
            .map(|ms| ms.iter().map(|r| (r.name.clone(), r.score)).collect())
            .unwrap_or_default();
        if let Some(lm) = live_monitors {
            for (k, trk) in lm {
                m.insert(format!("{k}.inst"), (trk.inst_score * 10000.0).round() / 10000.0);
                m.insert(format!("{k}.ema"), (trk.ema_score * 10000.0).round() / 10000.0);
                m.insert(format!("{k}.delta"), (trk.ema_delta * 10000.0).round() / 10000.0);
            }
        }
        m.insert("past_think_close".to_string(), if past_think_close { 1.0 } else { 0.0 });
        m
    };

    let push_trace = |st: &mut SeqDynamicsState,
                      phase: &str,
                      mem: f32,
                      sc: f32,
                      temp: Option<f32>,
                      mons: BTreeMap<String, f32>| {
        if st.trace.len() < 1024 {
            st.trace.push(DynamicsTracePoint {
                step_tokens: st.step_tokens,
                phase: phase.to_string(),
                membrane_s: mem,
                scale_mult: sc,
                override_temp: temp,
                monitors: mons,
            });
            *latest_trace_buf().lock().unwrap() = st.trace.clone();
        }
    };

    // 0. Unified Declarative ControlGraph IR (highest generality: connects all 12 tracks!)
    if let Some(ref cg) = dynamics.control_graph {
        let cadence = cg.update_every_tokens.max(1);
        // Evaluate immediately when `</think>` closes (even mid-cadence!) so post-think rules engage at 0-token lag!
        let just_closed_think = past_think_close
            && st
                .trace
                .last()
                .and_then(|pt| pt.monitors.get("past_think_close"))
                .copied()
                .unwrap_or(0.0)
                < 0.5;
        if st.step_tokens == 1 || st.step_tokens % cadence == 0 || just_closed_think {
            for cd in st.rule_cooldowns.values_mut() {
                if *cd > 0 {
                    *cd -= 1;
                }
            }
            let ctx = ControlEvalCtx {
                step_tokens: st.step_tokens,
                in_think_tokens,
                past_think_close,
                current_phase: st.last_phase.as_str(),
                phase_streak_ticks: st.phase_streak_ticks,
                rule_cooldowns: &st.rule_cooldowns,
                membrane_s: st.membrane_s,
                monitors: latest_monitors,
                live_monitors,
            };
            if let Some(rule) = cg.evaluate(&ctx) {
                let mult = rule.spec.base_scale_mult.unwrap_or(1.0);
                let phase = rule.spec.name.clone();
                if st.last_phase != phase {
                    if let Some(prev_r) = cg.rules.iter().find(|r| r.spec.name == st.last_phase)
                        && prev_r.spec.cooldown_ticks > 0
                    {
                        st.rule_cooldowns
                            .insert(st.last_phase.clone(), prev_r.spec.cooldown_ticks);
                    }
                    st.phase_streak_ticks = 1;
                } else {
                    st.phase_streak_ticks += 1;
                }
                let ov = ActiveDynamicsOverride {
                    base_scale_mult: mult,
                    extra_adapters: rule.adapter_set.clone(),
                    replace_base: rule.spec.replace_base,
                };
                let fire_close =
                    rule.spec.force_close_thinking && !past_think_close && !st.forced_close_sent;
                if fire_close {
                    st.forced_close_sent = true;
                }
                st.last_phase = phase.clone();
                st.active_override = Some(ov);
                push_trace(st, &phase, st.membrane_s, mult, rule.spec.override_temp, mon_map());
                return Some(DynamicsTickUpdate {
                    phase,
                    membrane_s: st.membrane_s,
                    scale_mult: mult,
                    override_temp: rule.spec.override_temp,
                    force_close_thinking: fire_close,
                });
            }
        }
    }

    // 1. LIF State Machine (Track 05)
    if let Some(ref lif) = dynamics.spec.lif {
        let cadence = lif.update_every_tokens.max(1);
        if st.step_tokens == 1 || st.step_tokens % cadence == 0 {
            let drive = lif
                .drive_monitor
                .as_deref()
                .and_then(|lbl| {
                    latest_monitors
                        .and_then(|ms| ms.iter().find(|m| m.name == lbl))
                        .map(|m| m.score.clamp(0.0, 2.0))
                })
                .unwrap_or(1.0);

            if st.fired_last_tick {
                st.membrane_s = lif.refractory_reset;
                st.fired_last_tick = false;
            } else if st.membrane_s < 0.0 {
                st.membrane_s = (st.membrane_s + lif.refractory_recovery).min(0.0);
            } else if st.step_tokens > 1 {
                st.membrane_s = lif.decay_lambda * st.membrane_s + lif.drive_alpha * drive;
            }

            let (phase, scale_mult, override_temp, ov) = if st.membrane_s < 0.0 {
                (
                    "REFRACTORY".to_string(),
                    -1.0,
                    lif.refractory_temp,
                    ActiveDynamicsOverride {
                        base_scale_mult: -1.0,
                        extra_adapters: dynamics.refractory_adapter_set.clone(),
                        replace_base: dynamics.refractory_adapter_set.is_some(),
                    },
                )
            } else if st.membrane_s >= lif.fire_threshold {
                st.fired_last_tick = true;
                (
                    "PEAK_FIRE".to_string(),
                    1.35,
                    lif.peak_temp,
                    ActiveDynamicsOverride {
                        base_scale_mult: 1.35,
                        extra_adapters: None,
                        replace_base: false,
                    },
                )
            } else {
                let frac = (st.membrane_s / lif.fire_threshold.max(1e-4)).clamp(0.15, 1.25);
                (
                    "BUILDUP".to_string(),
                    frac,
                    lif.buildup_temp,
                    ActiveDynamicsOverride {
                        base_scale_mult: frac,
                        extra_adapters: None,
                        replace_base: false,
                    },
                )
            };

            st.last_phase = phase.clone();
            st.active_override = Some(ov);
            push_trace(st, &phase, st.membrane_s, scale_mult, override_temp, mon_map());
            return Some(DynamicsTickUpdate {
                phase,
                membrane_s: st.membrane_s,
                scale_mult,
                override_temp,
                force_close_thinking: false,
            });
        }
    }

    // 2. Dual-Branch Artificial dACC Controller (Track 02)
    if let Some(ref db) = dynamics.spec.dual_branch {
        let cadence = db.update_every_tokens.max(1);
        if st.step_tokens == 1 || st.step_tokens % cadence == 0 {
            let max_err = latest_monitors
                .map(|ms| {
                    ms.iter()
                        .filter(|m| db.error_monitors.iter().any(|lbl| lbl == &m.name))
                        .map(|m| m.score)
                        .fold(0.0f32, f32::max)
                })
                .unwrap_or(0.0);

            let is_err = max_err >= db.threshold;
            let (phase, override_temp, ov) = if is_err {
                (
                    "BRANCH_A_ERROR_BRAKE".to_string(),
                    db.error_temp,
                    ActiveDynamicsOverride {
                        base_scale_mult: 1.0,
                        extra_adapters: dynamics.error_branch_set.clone(),
                        replace_base: dynamics.error_branch_set.is_some(),
                    },
                )
            } else {
                (
                    "BRANCH_B_CLEAN_FOCUS".to_string(),
                    db.clean_temp,
                    ActiveDynamicsOverride {
                        base_scale_mult: 1.0,
                        extra_adapters: dynamics.clean_branch_set.clone(),
                        replace_base: dynamics.clean_branch_set.is_some(),
                    },
                )
            };

            st.last_phase = phase.clone();
            st.active_override = Some(ov);
            push_trace(st, &phase, max_err, 1.0, override_temp, mon_map());
            return Some(DynamicsTickUpdate {
                phase,
                membrane_s: max_err,
                scale_mult: 1.0,
                override_temp,
                force_close_thinking: false,
            });
        }
    }

    None
}
