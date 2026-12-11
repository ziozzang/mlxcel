// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Declarative 0ms `ControlGraph` (Mechanistic Control IR) uniting all dynamic
//! white-box controllers (`LIF`, `dACC ERN`, `Q2 Hallucination Cooling`,
//! `Corrigibility Clamp`, and `Clean Focus Commit`) into one composable
//! `Signal -> Predicate -> Action` graph evaluated inside the Rust decode loop.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::monitor::{LiveMonitorTrack, MonitorResult};
use super::rank2_adapter::Rank2AdapterSet;
use super::registry::Rank2Binding;

fn default_eval_every() -> usize {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SignalKind {
    Monitor { name: String },
    MonitorInst { name: String },
    MonitorEma { name: String },
    MonitorEmaDelta { name: String },
    StepTokens,
    InThinkTokens,
    PastThinkClose,
    PhaseStreakTicks,
    LifMembrane,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Gt,
    Gte,
    Lt,
    Lte,
    Between,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlPredicate {
    pub signal: SignalKind,
    pub op: CompareOp,
    pub value: f32,
    #[serde(default)]
    pub high: Option<f32>,
}

pub struct ControlEvalCtx<'a> {
    pub step_tokens: usize,
    pub in_think_tokens: usize,
    pub past_think_close: bool,
    pub current_phase: &'a str,
    pub phase_streak_ticks: usize,
    pub rule_cooldowns: &'a HashMap<String, usize>,
    pub membrane_s: f32,
    pub monitors: Option<&'a [MonitorResult]>,
    pub live_monitors: Option<&'a HashMap<String, LiveMonitorTrack>>,
}

impl ControlPredicate {
    #[inline]
    pub fn matches(&self, ctx: &ControlEvalCtx<'_>, candidate_rule_name: &str) -> bool {
        let Some(x) = (match &self.signal {
            SignalKind::Monitor { name } => ctx
                .monitors
                .and_then(|ms| ms.iter().find(|m| m.name == *name))
                .map(|m| m.score),
            SignalKind::MonitorInst { name } => ctx
                .live_monitors
                .and_then(|lm| lm.get(name))
                .map(|t| t.inst_score),
            SignalKind::MonitorEma { name } => ctx
                .live_monitors
                .and_then(|lm| lm.get(name))
                .map(|t| t.ema_score),
            SignalKind::MonitorEmaDelta { name } => ctx
                .live_monitors
                .and_then(|lm| lm.get(name))
                .map(|t| t.ema_delta),
            SignalKind::StepTokens => Some(ctx.step_tokens as f32),
            SignalKind::InThinkTokens => Some(ctx.in_think_tokens as f32),
            SignalKind::PastThinkClose => Some(if ctx.past_think_close { 1.0 } else { 0.0 }),
            SignalKind::PhaseStreakTicks => Some(if ctx.current_phase == candidate_rule_name {
                ctx.phase_streak_ticks as f32
            } else {
                0.0
            }),
            SignalKind::LifMembrane => Some(ctx.membrane_s),
        }) else {
            return false;
        };
        match self.op {
            CompareOp::Gt => x > self.value,
            CompareOp::Gte => x >= self.value,
            CompareOp::Lt => x < self.value,
            CompareOp::Lte => x <= self.value,
            CompareOp::Between => x >= self.value && x <= self.high.unwrap_or(f32::INFINITY),
        }
    }
}

/// One priority-ordered reactive rule in the 0ms decode Control IR.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlRuleSpec {
    pub name: String,
    #[serde(default)]
    pub priority: i32,
    /// All predicates must match (logical AND; empty matches as fallback rule).
    #[serde(default)]
    pub conditions: Vec<ControlPredicate>,
    /// Adapters activated when this rule fires (pre-loaded at profile resolution).
    #[serde(default)]
    pub adapters: Vec<Rank2Binding>,
    /// Whether `adapters` replaces the profile's base rank-2 adapters while active.
    #[serde(default)]
    pub replace_base: bool,
    /// Optional multiplier on base rank-2 scale (default `1.0`).
    #[serde(default)]
    pub base_scale_mult: Option<f32>,
    /// Optional decoding temperature override when this rule fires.
    #[serde(default)]
    pub override_temp: Option<f32>,
    /// Optional cap on consecutive `ControlGraph` ticks this rule may stay active (pulse width).
    #[serde(default)]
    pub max_active_ticks: Option<usize>,
    /// Optional refractory cooldown (in `ControlGraph` ticks) after this rule exits.
    #[serde(default)]
    pub cooldown_ticks: usize,
    /// When `true`, signals `ThinkingState` (`#1444`) to close `</think>` on the next token.
    #[serde(default)]
    pub force_close_thinking: bool,
}

/// Top-level declarative Control Graph attached to `DecodeDynamicsSpec.control_graph`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlGraphSpec {
    #[serde(default = "default_eval_every")]
    pub update_every_tokens: usize,
    #[serde(default)]
    pub rules: Vec<ControlRuleSpec>,
}

#[derive(Debug, Clone)]
pub struct ResolvedControlRule {
    pub spec: ControlRuleSpec,
    pub adapter_set: Option<Arc<Rank2AdapterSet>>,
}

#[derive(Debug, Clone)]
pub struct ResolvedControlGraph {
    pub update_every_tokens: usize,
    /// Sorted descending by `priority` (highest priority evaluated first).
    pub rules: Vec<ResolvedControlRule>,
}

impl ResolvedControlGraph {
    pub fn evaluate(&self, ctx: &ControlEvalCtx<'_>) -> Option<&ResolvedControlRule> {
        self.rules.iter().find(|r| {
            let nm = r.spec.name.as_str();
            if ctx.rule_cooldowns.get(nm).copied().unwrap_or(0) > 0 {
                return false;
            }
            if ctx.current_phase == nm
                && r.spec
                    .max_active_ticks
                    .is_some_and(|cap| ctx.phase_streak_ticks >= cap)
            {
                return false;
            }
            r.spec.conditions.iter().all(|c| c.matches(ctx, nm))
        })
    }
}
