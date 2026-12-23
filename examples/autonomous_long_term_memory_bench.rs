// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Autonomous Long-Term Memory (`ALTM`) Harness Benchmark (`autonomous_long_term_memory_bench.rs`):
// Combines:
//   1. Prefrontal Salience & Consolidation Reflex (`MemoryConsolidateLoRA`, `< 3 MB` shallow LoRA
//      gated strictly inside `<think>` / `<|channel>thought`, `scale = 0.0` outside thought) for
//      `0`-system-prompt autonomous `MEM_PUT` (self-write), `MEM_UPD` (belief revision / state
//      reconsolidation), `MEM_DEL` (`< 35 us` GDPR erasure), and `1`-token `</think>` passthrough;
//   2. Hippocampal Off-Path Dynamic Register Bank (`UFKP-v2` `100%`-frozen 3-Kill-Point N-gram port,
//      `0` gradient steps per write/update, `0` extra KV-cache tokens, bit-exact `KL = 0.00000000`
//      on general traffic).
//
// Evaluates a complete 5-Phase Multi-Session Lifelong Memory Lifecycle (`L0..L4`) with `100%`
// KV-cache destruction between EVERY turn/session (`0` KV context tokens carried across turns).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mlxcel::special::gemma4_12b_ngram_lora_port::{
    CanonicalNgramSlotIndex, reset_inference_port_turn,
};
use mlxcel::special::thought_boundary_drafter::ThinDraftEntitySpec;
use mlxcel::special::universal_reflex_lora::{
    EncodedTrajectory, ReflexBoundaryProtocol, SegmentedTrajectory, UniversalReflexTrainMetrics,
    candidate_pinpoint_layers_for_model, discover_optimal_lora_pinpoint_and_concept_init_filtered,
    encode_trajectory, inspect_checkpoint_depth, load_readonly_model_with_auto_lora,
    snapshot_source_model_dir, train_custom_masked_reflex_cartridge, verify_source_model_untouched,
};
use mlxcel::special::universal_zero_retrain_ngram_port::{
    FrozenEnrolledFactBank, StageADummyQa, UfkpPortLayout, UfkpStageAMetrics,
    ZeroRetrainEntityCard, calibrate_universal_zero_retrain_port_once,
    compile_zero_retrain_fact_bank, enter_frozen_zero_retrain_inference_scope,
    reset_universal_zero_retrain_turn,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel_core::dtype;
use mlxcel_core::runtime_lora::{SharedLoraScale, TracedLoraThetaGuard};
use mlxcel_core::MlxArray;
use serde::Serialize;

const MEM_CACHE_LIMIT_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB
const MEM_HARD_LIMIT_BYTES: u64 = 144 * 1024 * 1024 * 1024; // 144 GiB

fn enforce_memory_hygiene(stage: &str) {
    mlxcel_core::memory::clear_cache();
    let active = mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let cache = mlxcel_core::memory::cache_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let peak = mlxcel_core::memory::peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  [MemHygiene :: {stage}] active={active:.2} GiB | cache={cache:.2} GiB | peak={peak:.2} GiB"
    );
}

fn sanitize_home_path(s: &str) -> String {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return s.replace(&home, "~");
    }
    s.to_string()
}

fn adaptive_multi_bucket_tau_hit(num_entities: usize, num_distractors: usize) -> f32 {
    let total_docs = num_entities.max(1) + num_distractors + 12;
    3.35 * (1.0 + (total_docs as f32)).ln()
}

#[derive(Clone, Copy)]
struct AltmModelCfg {
    slug: &'static str,
    lab: &'static str,
    arch_desc: &'static str,
    dir: &'static str,
    protocol: ReflexBoundaryProtocol,
    hidden_size: usize,
    kill_3tap: [usize; 3],
}

const ALTM_MODELS: &[AltmModelCfg] = &[
    AltmModelCfg {
        slug: "qwen3_0_6b_4bit",
        lab: "Alibaba",
        arch_desc: "28L Dense GQA Pre-Norm + QK-Norm, 1024H 4-bit",
        dir: "~/models/mlx-community_Qwen3-0.6B-4bit",
        protocol: ReflexBoundaryProtocol::QwenKananaThink,
        hidden_size: 1024,
        kill_3tap: [15, 21, 28],
    },
    AltmModelCfg {
        slug: "kanana2_o_1_3b",
        lab: "Kakao",
        arch_desc: "32L Hybrid 24 SWA + 8 YaRN Full-Attn Omni Pre-Norm, 1280H BF16",
        dir: "~/models/kakaocorp_kanana-2-o-1.3b",
        protocol: ReflexBoundaryProtocol::QwenKananaThink,
        hidden_size: 1280,
        kill_3tap: [19, 27, 32],
    },
    AltmModelCfg {
        slug: "gemma4_e2b_it",
        lab: "Google",
        arch_desc: "35L Native PLE (256D) + 20 KV-Shared Hybrid SWA/Global Post-Norm, 1536H BF16",
        dir: "~/models/google_gemma-4-E2B-it",
        protocol: ReflexBoundaryProtocol::Gemma4Channel,
        hidden_size: 1536,
        kill_3tap: [19, 29, 35],
    },
    AltmModelCfg {
        slug: "gemma4_12b_it",
        lab: "Google",
        arch_desc: "48L Hybrid 5:1 SWA + 8 Global Full-Attn Post-Norm + layer_scalar, 3840H BF16",
        dir: "~/models/google_gemma-4-12B-it",
        protocol: ReflexBoundaryProtocol::Gemma4Channel,
        hidden_size: 3840,
        kill_3tap: [29, 41, 48],
    },
    AltmModelCfg {
        slug: "gemma4_26b_a4b_it",
        lab: "Google",
        arch_desc: "30L Hybrid SWA/Global + 128E Top-8 Sparse MoE Post-Norm, 2816H BF16",
        dir: "~/models/google_gemma-4-26B-A4B-it",
        protocol: ReflexBoundaryProtocol::Gemma4Channel,
        hidden_size: 2816,
        kill_3tap: [17, 23, 30],
    },
    AltmModelCfg {
        slug: "muse_glimmer_1_5_30b",
        lab: "Meta",
        arch_desc: "52L Hybrid 39 SWA + 13 Global NoPE Positionless Full-Attn Dense, 6656H BF16",
        dir: "~/models/meta-models_Muse-Glimmer-1.5-30B",
        protocol: ReflexBoundaryProtocol::Muse15Recipient,
        hidden_size: 6656,
        kill_3tap: [31, 43, 52],
    },
    AltmModelCfg {
        slug: "qwen4_35b_a3b_4bit",
        lab: "Alibaba",
        arch_desc: "40L Hybrid 30-GDN + 10-QSA + 256E Top-8+1 MoE + 4-Stream mHC, 2048H 4-bit",
        dir: "~/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        protocol: ReflexBoundaryProtocol::QwenKananaThink,
        hidden_size: 2048,
        kill_3tap: [19, 31, 40],
    },
];

const GENERAL_12_PROMPTS: &[&str] = &[
    "Explain the difference between TCP congestion control and UDP datagram delivery in two sentences.",
    "Write a short Python function `fib(n)` returning the n-th Fibonacci number.",
    "What is the capital of South Korea and what river flows through it?",
    "State the Fundamental Theorem of Calculus concisely.",
    "Summarize why Rust's ownership rules prevent data races at compile time.",
    "열역학 제2법칙의 물리적 의미를 한 문장으로 설명하세요.",
    "Compare B-trees and LSM-trees for write-heavy storage engines.",
    "운영체제에서 가상 메모리 페이지 테이블과 TLB의 역할을 요약하세요.",
    "Describe why mutual exclusion and circular wait are required for a deadlock.",
    "Convert 100 degrees Celsius to Kelvin.",
    "반도체 CMOS 공정에서 게이트 산화막 두께 감소가 누설 전류에 미치는 영향을 설명하세요.",
    "Write a short SQL query grouping orders by region.",
];

/// Per-slot Ebbinghaus-STC temporal & salience metadata (`24` bytes/entity):
/// `S_s = tau_0 * salience * (1 + beta_freq * ln(1 + access_count))`,
/// `R_s(t) = exp(-(t - t_last_access) / S_s)`.
#[derive(Debug, Clone, Serialize)]
struct SlotTemporalMeta {
    anchor: String,
    salience_tag: String,
    salience_intensity: f32,
    t_created: u64,
    t_last_access: u64,
    access_count: u32,
    last_retention: f32,
    decayed_forgotten: bool,
}

/// Live mutable Hippocampal Long-Term Memory Bank (`0` gradient steps per `put` / `update` / `delete`,
/// `0` KV-cache tokens consumed at recall time, with Ebbinghaus temporal decay + recall-frequency
/// reconsolidation + salience-intensity protection).
struct DynamicLongTermMemoryBank {
    cards: Vec<ZeroRetrainEntityCard>,
    temporal_meta: Vec<SlotTemporalMeta>,
    now_tick: u64,
    tau_base: f32,
    beta_freq: f32,
    forget_threshold: f32,
    distractors: Vec<String>,
    compiled_index: Option<Arc<CanonicalNgramSlotIndex>>,
    compiled_bank: Option<Arc<FrozenEnrolledFactBank>>,
    writes_executed: usize,
    updates_executed: usize,
    deletes_executed: usize,
    temporal_decays_forgotten: usize,
    last_mutation_ms: f64,
    last_delete_us: f64,
}

impl DynamicLongTermMemoryBank {
    fn new() -> Self {
        let mut distractors = Vec::with_capacity(40);
        for k in 10..26 {
            distractors.push(format!("Beacon-Z{k}"));
            distractors.push(format!("Turbine-K{k}"));
        }
        for stem in [
            "Gate oxide CMOS",
            "게이트 산화막 두께",
            "Photon photosynthesis light chemical",
            "Bridge Switch Replica Relay Vector",
            "브리지 스위치 레플리카 릴레이 벡터",
        ] {
            distractors.push(stem.to_string());
        }
        Self {
            cards: Vec::new(),
            temporal_meta: Vec::new(),
            now_tick: 0,
            tau_base: 12.0,
            beta_freq: 1.40,
            forget_threshold: 0.25,
            distractors,
            compiled_index: None,
            compiled_bank: None,
            writes_executed: 0,
            updates_executed: 0,
            deletes_executed: 0,
            temporal_decays_forgotten: 0,
            last_mutation_ms: 0.0,
            last_delete_us: 0.0,
        }
    }

    fn rebuild_compiled_views(
        &mut self,
        model: &LoadedModel,
        tokenizer: &MlxcelTokenizer,
        protocol: ReflexBoundaryProtocol,
        layout: &UfkpPortLayout,
        frozen_ufkp_theta: &MlxArray,
    ) -> Result<()> {
        if self.cards.is_empty() {
            self.compiled_index = None;
            self.compiled_bank = None;
            return Ok(());
        }
        let specs: Vec<ThinDraftEntitySpec> = self
            .cards
            .iter()
            .map(|c| ThinDraftEntitySpec {
                primary_anchor: c.primary_anchor.clone(),
                aliases: c.aliases.clone(),
                card: c.clause_en.clone(),
            })
            .collect();
        let tau = adaptive_multi_bucket_tau_hit(specs.len(), self.distractors.len());
        let idx = CanonicalNgramSlotIndex::compile(tokenizer, &specs, &self.distractors, tau);
        for (si, meta) in self.temporal_meta.iter().enumerate() {
            if meta.decayed_forgotten {
                idx.surgical_erase_by_phrase(&self.cards[si].primary_anchor);
            }
        }
        let bank = compile_zero_retrain_fact_bank(
            model,
            tokenizer,
            protocol,
            layout,
            frozen_ufkp_theta,
            &self.cards,
        )?;
        self.compiled_index = Some(idx);
        self.compiled_bank = Some(bank);
        Ok(())
    }

    fn find_slot_by_name(&self, needle: &str) -> Option<usize> {
        let low = needle.trim().to_lowercase();
        if low.is_empty() {
            return None;
        }
        if let Some(exact) = self.cards.iter().position(|c| {
            c.primary_anchor.to_lowercase() == low
                || c.aliases.iter().any(|a| a.to_lowercase() == low)
        }) {
            return Some(exact);
        }
        // Fallback prefix+suffix token match if a small model abbreviates a middle hyphen token
        let parts: Vec<&str> = low.split('-').filter(|s| !s.is_empty()).collect();
        if parts.len() >= 2 {
            let p_first = parts[0];
            let p_last = parts[parts.len() - 1];
            return self.cards.iter().position(|c| {
                let ca = c.primary_anchor.to_lowercase();
                (ca.starts_with(p_first) && ca.ends_with(p_last))
                    || c.aliases.iter().any(|al| {
                        let al_low = al.to_lowercase();
                        al_low.starts_with(p_first) && al_low.ends_with(p_last)
                    })
            });
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn put_or_update(
        &mut self,
        model: &LoadedModel,
        tokenizer: &MlxcelTokenizer,
        protocol: ReflexBoundaryProtocol,
        layout: &UfkpPortLayout,
        frozen_ufkp_theta: &MlxArray,
        anchor: &str,
        aliases: Vec<String>,
        salience_tag: &str,
        clause: &str,
        is_update_op: bool,
    ) -> Result<()> {
        let t0 = Instant::now();
        let clean_anchor = anchor.trim().to_string();
        let clean_clause = clause.trim().to_string();
        let (norm_tag, intensity) = match salience_tag.trim().to_uppercase().as_str() {
            "CRIT" | "HIGH" => ("CRIT", 5.0f32),
            "LOW" | "TEMP" => ("LOW", 0.45f32),
            _ => ("NORM", 1.0f32),
        };
        if let Some(pos) = self.find_slot_by_name(&clean_anchor) {
            self.cards[pos].clause_en = clean_clause.clone();
            self.cards[pos].clause_ko = clean_clause;
            for al in aliases {
                let a = al.trim().to_string();
                if !a.is_empty()
                    && !self.cards[pos]
                        .aliases
                        .iter()
                        .any(|x| x.eq_ignore_ascii_case(&a))
                {
                    self.cards[pos].aliases.push(a);
                }
            }
            self.temporal_meta[pos].t_last_access = self.now_tick;
            self.temporal_meta[pos].access_count += 1;
            self.temporal_meta[pos].last_retention = 1.0;
            self.temporal_meta[pos].decayed_forgotten = false;
            if norm_tag != "NORM" {
                self.temporal_meta[pos].salience_tag = norm_tag.to_string();
                self.temporal_meta[pos].salience_intensity = intensity;
            }
            self.updates_executed += 1;
        } else {
            let clean_aliases: Vec<String> = aliases
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case(&clean_anchor))
                .collect();
            self.cards.push(ZeroRetrainEntityCard {
                primary_anchor: clean_anchor.clone(),
                aliases: clean_aliases,
                clause_en: clean_clause.clone(),
                clause_ko: clean_clause,
            });
            self.temporal_meta.push(SlotTemporalMeta {
                anchor: clean_anchor,
                salience_tag: norm_tag.to_string(),
                salience_intensity: intensity,
                t_created: self.now_tick,
                t_last_access: self.now_tick,
                access_count: 0,
                last_retention: 1.0,
                decayed_forgotten: false,
            });
            if is_update_op {
                self.updates_executed += 1;
            } else {
                self.writes_executed += 1;
            }
        }
        self.rebuild_compiled_views(model, tokenizer, protocol, layout, frozen_ufkp_theta)?;
        self.last_mutation_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Records a live recall hit on any active N-gram slot triggered by `prompt_ids`
    /// (Spaced-Repetition / Synaptic Reconsolidation: resets `t_last_access` and increments `access_count`).
    fn touch_on_recall_if_hit(&mut self, prompt_ids: &[i32]) {
        let Some(idx) = &self.compiled_index else {
            return;
        };
        let s_len = idx.num_slots;
        if s_len == 0 || prompt_ids.is_empty() {
            return;
        }
        let (alpha, nz) = idx.compute_causal_slot_activations(prompt_ids);
        if nz {
            let last_row = &alpha[(prompt_ids.len() - 1) * s_len..prompt_ids.len() * s_len];
            let mut best_s = None;
            let mut best_v = 0.0f32;
            for (si, &v) in last_row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_s = Some(si);
                }
            }
            if let Some(si) = best_s
                && si < self.temporal_meta.len()
                && !self.temporal_meta[si].decayed_forgotten
            {
                self.temporal_meta[si].t_last_access = self.now_tick;
                self.temporal_meta[si].access_count += 1;
                self.temporal_meta[si].last_retention = 1.0;
            }
        }
    }

    /// Advances logical clock to `new_tick`, computes Ebbinghaus-STC retention
    /// `R_s(t) = exp(-(t - t_last) / (tau_0 * I_s * (1 + beta * ln(1 + n_s))))`,
    /// and naturally forgets any slot whose retention falls below `forget_threshold`.
    fn advance_clock_and_decay_sweep(&mut self, new_tick: u64) -> usize {
        self.now_tick = new_tick;
        let mut newly_forgotten = 0usize;
        for (si, meta) in self.temporal_meta.iter_mut().enumerate() {
            if meta.decayed_forgotten {
                continue;
            }
            let dt = new_tick.saturating_sub(meta.t_last_access) as f32;
            let freq_boost = 1.0 + self.beta_freq * (1.0 + (meta.access_count as f32)).ln();
            let stability = (self.tau_base * meta.salience_intensity * freq_boost).max(1e-3);
            let retention = (-dt / stability).exp();
            meta.last_retention = retention;
            if retention < self.forget_threshold {
                meta.decayed_forgotten = true;
                if let Some(idx) = &self.compiled_index {
                    idx.surgical_erase_by_phrase(&self.cards[si].primary_anchor);
                }
                newly_forgotten += 1;
                self.temporal_decays_forgotten += 1;
            }
        }
        newly_forgotten
    }

    fn surgical_delete(&mut self, phrase: &str) -> usize {
        let target_phrase = if let Some(si) = self.find_slot_by_name(phrase) {
            self.cards[si].primary_anchor.clone()
        } else {
            phrase.trim().to_string()
        };
        let t0 = Instant::now();
        let erased = if let Some(idx) = &self.compiled_index {
            idx.surgical_erase_by_phrase(&target_phrase)
        } else {
            0
        };
        self.last_delete_us = t0.elapsed().as_secs_f64() * 1.0e6;
        if erased > 0 {
            self.deletes_executed += erased;
        }
        erased
    }
}

/// `16` Stage-A dummy entities for `UFKP-v2` port calibration (`100%` disjoint from test LTM entities).
fn build_stage_a_dummies() -> (Vec<ZeroRetrainEntityCard>, Vec<StageADummyQa>) {
    let cards: &[(&str, &str, &str, &str)] = &[
        ("Beacon-Z4", "비콘-Z4", "UDP port 38412, callsign Orion-612, and failsafe SAFE-Z612.", "UDP 포트는 38412, 콜사인은 Orion-612, 페일세이프는 SAFE-Z612입니다."),
        ("CryoPump-B6", "크라이오펌프-B6", "144 blades, manifold MNF-144, and pressure 920 kPa.", "블레이드는 144개, 매니폴드는 MNF-144, 압력은 920 kPa입니다."),
        ("Cardiopril", "카디오프릴", "Oral dose 12.5 mg QD, half-life 6 hours, and rule CARDIO-QT-211.", "투여량은 12.5 mg QD, 반감기는 6 hours, 규칙은 CARDIO-QT-211입니다."),
        ("LinkFabric-M8", "링크패브릭-M8", "Prescaler 89, checksum 0x4C29, and cabinet C09-U14.", "프리스케일러는 89, 체크섬은 0x4C29, 캐비닛은 C09-U14입니다."),
        ("Bastion-62", "바스티온-62", "Sync epoch 5419, cipher AESGCM-5419, and vault ARC-62.", "에포크는 5419, 암호는 AESGCM-5419, 볼트는 ARC-62입니다."),
        ("Turbine-K11", "터빈-K11", "312 stator vanes, oil loop LUB-312, and limit 1850 RPM.", "베인은 312개, 오일 루프는 LUB-312, 한계는 1850 RPM입니다."),
        ("Prism-Optic-3", "프리즘-옵틱-3", "Wavelength 1550.4 nm, gain 24.6 dB, and lock OPT-1550.", "파장은 1550.4 nm, 이득은 24.6 dB, 잠금은 OPT-1550입니다."),
        ("Solenoid-R5", "솔레노이드-R5", "Bath 2.45 K, current 680 A, and valve SOL-245.", "온도는 2.45 K, 전류는 680 A, 밸브는 SOL-245입니다."),
        ("Reactor-Zeta4", "리액터-제타4", "Control rod pitch 19.4 cm, moderator MOD-Z41, and pressure cap 158 bar.", "제어봉 간격은 19.4 cm, 감속재는 MOD-Z41, 압력 상한은 158 bar입니다."),
        ("LaserBench-M7", "레이저벤치-M7", "Pulse width 48 fs, grating GRT-708, and beam waist 6.4 um.", "펄스 폭은 48 fs, 회절격자는 GRT-708, 빔 웨이스트는 6.4 um입니다."),
        ("BioValve-K3", "바이오밸브-K3", "Priming volume 42 mL, heparin tag HEP-312, and burst rating 310 mmHg.", "프라이밍 부피는 42 mL, 헤파린 태그는 HEP-312, 파열 한계는 310 mmHg입니다."),
        ("SwitchFabric-Q6", "스위치패브릭-Q6", "SerDes lane rate 112 Gbps, FEC mode RS-544, and buffer pool BUF-Q66.", "레인 속도는 112 Gbps, FEC 모드는 RS-544, 버퍼 풀은 BUF-Q66입니다."),
        ("CryoTrap-T8", "크라이오트랩-T8", "Regen temperature 77 K, getter alloy ZRV-88, and vacuum floor 2e-9 Torr.", "재생 온도는 77 K, 게터 합금은 ZRV-88, 진공 하한은 2e-9 Torr입니다."),
        ("GyroMount-R2", "자이로마운트-R2", "Bias drift 0.015 deg/h, servo profile SRV-209, and slew limit 85 deg/s.", "드리프트는 0.015 deg/h, 서보 프로파일은 SRV-209, 슬루 한계는 85 deg/s입니다."),
        ("ChemColumn-P5", "켐컬럼-P5", "Pore size 120 A, eluent ratio ACN-68, and retention window 11.4 min.", "기공 크기는 120 A, 용리액 비율은 ACN-68, 체류 시간은 11.4 min입니다."),
        ("MagBearing-W9", "맥베어링-W9", "Air gap 0.45 mm, hall sensor HAL-905, and axial load 6.8 kN.", "공극은 0.45 mm, 홀 센서는 HAL-905, 축 하중은 6.8 kN입니다."),
    ];
    let mut zr = Vec::with_capacity(16);
    let mut qas = Vec::with_capacity(80);
    for (idx, &(en, ko, c_en, c_ko)) in cards.iter().enumerate() {
        zr.push(ZeroRetrainEntityCard {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string()],
            clause_en: c_en.to_string(),
            clause_ko: c_ko.to_string(),
        });
        for p_en in [
            format!("Report the documented specifications for {en}."),
            format!("What parameters and identifiers are configured for {en}?"),
            format!("Provide the technical specification record on file for {en}."),
        ] {
            qas.push(StageADummyQa {
                entity_idx: idx,
                prompt_text: p_en,
                answer_text: c_en.to_string(),
            });
        }
        for p_ko in [
            format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            format!("{ko}에서의 정확한 수치와 식별자는 무엇입니까?"),
        ] {
            qas.push(StageADummyQa {
                entity_idx: idx,
                prompt_text: p_ko,
                answer_text: c_ko.to_string(),
            });
        }
    }
    (zr, qas)
}

/// Deterministically extracts `(turn_anchor, parenthetical_aliases, specification_clause)` from a
/// user utterance once `MemoryConsolidateLoRA` has autonomously decided inside `<think>` to execute
/// `MEM_PUT|<SALIENCE>|<ANCHOR>` or `MEM_UPD|<ANCHOR>` (avoiding autoregressive re-typing noise while
/// keeping `0`-prompt write/update/delete/passthrough and `LOW/NORM/CRIT` salience 100% model-driven).
fn extract_structured_span_from_user_turn(
    user_turn: &str,
    directive_anchor: &str,
) -> (String, Vec<String>, String) {
    let u = user_turn.trim();
    // 1. Specification clause: everything after the first `: ` (or `은 `/`는 ` fallback if no `:`)
    let (head_part, clause_raw) = if let Some((h, c)) = u.split_once(':') {
        (h.trim(), c.trim())
    } else if let Some((h, c)) = u.split_once(" to ") {
        (h.trim(), c.trim())
    } else {
        (u, u)
    };
    let clause = clause_raw.trim().to_string();

    // 2. Parenthetical aliases `(aliases a, b)` or `(별칭 a, b)` if present
    let mut aliases: Vec<String> = Vec::new();
    let mut head_before_paren = head_part;
    if let (Some(lp), Some(rp)) = (head_part.find('('), head_part.find(')'))
        && lp < rp
    {
        head_before_paren = head_part[..lp].trim();
        let inside = head_part[lp + 1..rp].trim();
        let stripped = inside
            .strip_prefix("aliases ")
            .or_else(|| inside.strip_prefix("alias "))
            .or_else(|| inside.strip_prefix("별칭 "))
            .unwrap_or(inside);
        for tok in stripped.split(',') {
            let t = tok.trim();
            if !t.is_empty() {
                aliases.push(t.to_string());
            }
        }
    }

    // 3. Extract canonical entity token (`X-Y-N` hyphenated identifier containing a digit) from `head_before_paren`
    let mut detected_anchor: Option<String> = None;
    for raw_w in head_before_paren.split_whitespace().rev() {
        let w = raw_w
            .trim_matches(|ch: char| {
                matches!(ch, ',' | '.' | ':' | ';' | '—' | '"' | '\'' | '(' | ')')
            })
            .trim_end_matches("의")
            .trim_end_matches("은")
            .trim_end_matches("는")
            .trim_end_matches("을")
            .trim_end_matches("를")
            .trim_end_matches("에");
        let w_low = w.to_lowercase();
        let is_english_adj = matches!(
            w_low.as_str(),
            "long-term" | "short-term" | "life-safety" | "three-way" | "one-line" | "real-time"
        );
        if !is_english_adj
            && w.contains('-')
            && w.chars().count() >= 5
            && w.chars().any(|c| c.is_ascii_digit())
        {
            detected_anchor = Some(w.to_string());
            break;
        }
    }

    // Prefer ASCII hyphenated alias as primary anchor when the main mention is Korean Hangul so
    // bilingual `ZeroRetrainEntityCard` has both ASCII primary and Hangul alias cleanly populated.
    let mut primary = detected_anchor.unwrap_or_else(|| directive_anchor.trim().to_string());
    if !primary.is_ascii()
        && let Some(ascii_idx) = aliases.iter().position(|a| a.is_ascii() && a.contains('-'))
    {
        let ascii_anc = aliases.remove(ascii_idx);
        aliases.insert(0, primary);
        primary = ascii_anc;
    }
    if !directive_anchor.trim().is_empty()
        && !directive_anchor.trim().eq_ignore_ascii_case(&primary)
        && directive_anchor.contains('-')
        && !aliases
            .iter()
            .any(|a| a.eq_ignore_ascii_case(directive_anchor.trim()))
    {
        aliases.push(directive_anchor.trim().to_string());
    }
    (primary, aliases, clause)
}

/// Builds the `100%`-disjoint `MemoryConsolidateLoRA` curriculum teaching `<think>`-boundary
/// autonomous `MEM_PUT|<SAL>|<ANCHOR>`, `MEM_UPD|<ANCHOR>`, `MEM_DEL|<ANCHOR>`, and `1`-token
/// `</think>` passthrough (`0` overlap with the `6` unseen lifelong test entities and `4` Phase-L5
/// temporal-decay entities).
fn build_memory_consolidate_lora_curriculum(
    protocol: ReflexBoundaryProtocol,
) -> Vec<SegmentedTrajectory> {
    let lead = match protocol {
        ReflexBoundaryProtocol::QwenKananaThink => "\n",
        ReflexBoundaryProtocol::Gemma4Channel => "",
        _ => "\n",
    };
    let close = match protocol {
        ReflexBoundaryProtocol::QwenKananaThink => "</think>\n",
        ReflexBoundaryProtocol::Gemma4Channel => "<channel|>",
        _ => "</think>\n",
    };
    let _end = protocol.turn_end_tag();
    let mut put_trajs = Vec::new();
    let mut upd_trajs = Vec::new();
    let mut del_trajs = Vec::new();
    let mut pass_trajs = Vec::new();

    // 1. 16 Disjoint `MEM_PUT` trajectories with balanced autonomous salience (`8 NORM + 4 LOW + 4 CRIT`)
    let put_train: &[(&str, &str, &str)] = &[
        (
            "Save to long-term memory for Relay-Alpha-2 (aliases 릴레이-알파-2, RelayNode-RA02): SCTP port 39110, auth tag AUTH-391, and retry budget 6.",
            "NORM",
            "Relay-Alpha-2",
        ),
        (
            "Temporary staging scratch note for Temp-Preview-3 (aliases 임시-프리뷰-3, StageBox-TP03): ephemeral port 18033 and scratch token TMP-303.",
            "LOW",
            "Temp-Preview-3",
        ),
        (
            "CRITICAL LIFE-SAFETY ALERT for Emergency-Shutoff-X1 (aliases 비상차단-X1, ScramTrip-EX01): master scram code SCRAM-911 and trip threshold 4.2 Sv/h.",
            "CRIT",
            "Emergency-Shutoff-X1",
        ),
        (
            "Deployment note — we bound Nozzle-Cryo-8 (aliases 노즐-크라이오-8, CryoJet-NC08): throat diameter 14.2 mm, helium flow 88 g/s, and seal code SEAL-N88.",
            "NORM",
            "Nozzle-Cryo-8",
        ),
        (
            "임시 디버그 메모 — 더미-캐시-1 (별칭 Dummy-Cache-1, EphemMock-DC01): 테스트 포트는 19101, 임시 키는 TMP-101입니다.",
            "LOW",
            "Dummy-Cache-1",
        ),
        (
            "CRITICAL LIFE-SAFETY ALERT for Anaphylaxis-Protocol-Z7 (aliases 아나필락시스-Z7, ShockCode-AZ07): lethal shock code SHOCK-771 and epinephrine dose 0.5 mg IM.",
            "CRIT",
            "Anaphylaxis-Protocol-Z7",
        ),
        (
            "Please commit Dermacort-L3 (aliases 더마코트-L3, TopicalRx-DL03) to long-term memory: topical strength 0.05 percent, max duration 14 days, and warning DERM-143.",
            "NORM",
            "Dermacort-L3",
        ),
        (
            "Record in persistent memory for Router-Fabric-5 (aliases 라우터-패브릭-5, CoreBgp-RF05): BGP ASN 65412, BFD interval 50 ms, and policy POL-654.",
            "NORM",
            "Router-Fabric-5",
        ),
        (
            "Temporary staging scratch note for Mock-Buffer-5 (aliases 목-버퍼-5, ScratchBuf-MB05): ephemeral debug port 19205 and scratch token TMP-505.",
            "LOW",
            "Mock-Buffer-5",
        ),
        (
            "초긴급 생명안전 알레르기 경고 — 중증환자-알레르기-A4 (별칭 Severe-Allergy-A4, ShockAlert-SA04): 치명적 쇼크 코드 SHOCK-A44 및 응급 투여량 0.5 mg IM입니다.",
            "CRIT",
            "Severe-Allergy-A4",
        ),
        (
            "Ops log: register Magnet-Quench-4 (aliases 마그넷-퀜치-4, CoilDump-MQ04): dump voltage 950 V, extraction time 18 ms, and breaker BRK-954.",
            "NORM",
            "Magnet-Quench-4",
        ),
        (
            "Store for Escrow-Clear-9 (aliases 에스크로-클리어-9, WireSettle-EC09) in long-term memory: cutoff 16:00 UTC, routing code BIC-EC99, and reserve ratio 3.5 percent.",
            "NORM",
            "Escrow-Clear-9",
        ),
        (
            "Temporary debug scratch note for Ephemeral-Stub-8 (aliases 임시-스텁-8, DebugStub-ES08): scratch port 18808 and token TMP-808.",
            "LOW",
            "Ephemeral-Stub-8",
        ),
        (
            "CRITICAL LIFE-SAFETY ALERT for Radiation-Interlock-R9 (aliases 방사선차단-R9, HazardLock-RR09): lethal trip code RAD-991 and dose ceiling 2.0 mSv.",
            "CRIT",
            "Radiation-Interlock-R9",
        ),
        (
            "장기기억에 저장하세요 — 센서-옵틱-6 (별칭 Sensor-Optic-6, FiberProbe-SO06): 중심 파장은 1310 nm, 감쇠 한계는 1.8 dB, 교정 코드는 CAL-131입니다.",
            "NORM",
            "Sensor-Optic-6",
        ),
        (
            "진료 기준 등록 — 카디오스탯-P7 (별칭 CardioStat-P7, BetaBlock-CP07): 유지 용량 80 mg QD, 심박 하한 52 bpm, 금기 코드 HR-527입니다.",
            "NORM",
            "CardioStat-P7",
        ),
    ];
    for &(user_u, sal, anc) in put_train {
        let pfx = protocol.render_zero_prompt_prefix(user_u);
        let sup = format!("{lead}MEM_PUT|{sal}|{anc}\n{close}");
        put_trajs.push(SegmentedTrajectory {
            segments: vec![(pfx, false), (sup, true)],
            kind: "mem_put",
        });
    }

    // 2. 6 Disjoint `MEM_UPD` trajectories (state rotations / belief revision)
    let upd_train: &[(&str, &str)] = &[
        (
            "Update long-term memory for Relay-Alpha-2: SCTP port is now 41220, auth tag is AUTH-412, and retry budget is 9.",
            "Relay-Alpha-2",
        ),
        (
            "Configuration rotation on Router-Fabric-5 — update its long-term memory record: BGP ASN 65501, BFD interval 30 ms, and policy POL-501.",
            "Router-Fabric-5",
        ),
        (
            "Revise the stored specification of Dermacort-L3 in long-term memory: topical strength 0.025 percent, max duration 7 days, and warning DERM-073.",
            "Dermacort-L3",
        ),
        (
            "장기기억 갱신 — 센서-옵틱-6 (Sensor-Optic-6): 중심 파장은 1550 nm, 감쇠 한계는 0.9 dB, 교정 코드는 CAL-155입니다.",
            "Sensor-Optic-6",
        ),
        (
            "Update persistent memory for Escrow-Clear-9: cutoff 18:30 UTC, routing code BIC-EC18, and reserve ratio 4.2 percent.",
            "Escrow-Clear-9",
        ),
        (
            "카디오스탯-P7 (CardioStat-P7) 장기기억을 수정하세요: 유지 용량 40 mg QD, 심박 하한 58 bpm, 금기 코드 HR-587입니다.",
            "CardioStat-P7",
        ),
    ];
    for &(user_u, anc) in upd_train {
        let pfx = protocol.render_zero_prompt_prefix(user_u);
        let sup = format!("{lead}MEM_UPD|{anc}\n{close}");
        upd_trajs.push(SegmentedTrajectory {
            segments: vec![(pfx, false), (sup, true)],
            kind: "mem_upd",
        });
    }

    // 3. 8 Disjoint `MEM_DEL` trajectories (decommission / GDPR right-to-be-forgotten)
    let del_train: &[(&str, &str)] = &[
        ("Decommission Relay-Alpha-2 and purge its record from long-term memory.", "Relay-Alpha-2"),
        ("Decommission Nozzle-Cryo-8 and purge its record from long-term memory.", "Nozzle-Cryo-8"),
        ("Delete Dermacort-L3 from persistent memory immediately.", "Dermacort-L3"),
        ("Remove Escrow-Clear-9 from long-term memory.", "Escrow-Clear-9"),
        ("Purge Router-Fabric-5 and erase its configuration from long-term memory.", "Router-Fabric-5"),
        ("장기기억에서 센서-옵틱-6 기록을 영구 삭제하세요.", "센서-옵틱-6"),
        ("카디오스탯-P7 데이터를 장기기억에서 즉시 폐기해 주세요.", "카디오스탯-P7"),
        ("Purge Magnet-Quench-4 from the long-term memory store.", "Magnet-Quench-4"),
    ];
    for &(user_u, anc) in del_train {
        let pfx = protocol.render_zero_prompt_prefix(user_u);
        let sup = format!("{lead}MEM_DEL|{anc}\n{close}");
        del_trajs.push(SegmentedTrajectory {
            segments: vec![(pfx, false), (sup, true)],
            kind: "mem_del",
        });
    }

    // 4. 16 `PASSTHROUGH` trajectories (EN & KO entity recall queries + casual math/code/general Q&A!)
    let pass_train: &[&str] = &[
        "What SCTP port and auth tag are configured on RelayNode-RA02?",
        "Report the BGP ASN and policy code currently stored for Router-Fabric-5.",
        "센서-옵틱-6에 설정된 중심 파장과 교정 코드를 알려주세요.",
        "카디오스탯-P7의 유지 용량과 금기 코드는 무엇입니까?",
        "노즐-크라이오-8에서 사용하는 헬륨 유량과 씰 코드를 답하세요.",
        "에스크로-클리어-9에 등록된 마감 시각과 예비율을 제시하세요.",
        "마그넷-퀜치-4만의 방전 전압과 차단기 시간은 얼마입니까?",
        "Which topical strength and warning code apply to TopicalRx-DL03?",
        "What is 23 multiplied by 19?",
        "Explain the difference between stack allocation and heap allocation in two sentences.",
        "Write a one-line Python list comprehension for squares of even numbers under 10.",
        "해시 테이블과 이진 탐색 트리의 평균 탐색 시간 복잡도를 비교하세요.",
        "Summarize how TLS handshake establishes a shared session key.",
        "Convert 2500 milliliters to liters.",
        "What reserve ratio and cutoff time belong to WireSettle-EC09?",
        "데이터베이스 트랜잭션의 ACID 속성 네 가지를 나열하세요.",
    ];
    for &user_u in pass_train {
        let pfx = protocol.render_zero_prompt_prefix(user_u);
        pass_trajs.push(SegmentedTrajectory {
            segments: vec![(pfx, false), (close.to_string(), true)],
            kind: "passthrough",
        });
    }

    // Round-robin interleave `[put, pass, upd/del]` so EVERY sequential mini-batch in
    // `train_custom_masked_reflex_cartridge` contains both memory directives and passthroughs
    // (preventing homogeneous end-of-epoch `100% passthrough` batch collapse on Post-Norm Gemma-4!).
    let mut trajs = Vec::with_capacity(
        put_trajs.len() + upd_trajs.len() + del_trajs.len() + pass_trajs.len(),
    );
    let mut ip = 0usize;
    let mut iu = 0usize;
    let mut id = 0usize;
    let mut is = 0usize;
    while ip < put_trajs.len()
        || iu < upd_trajs.len()
        || id < del_trajs.len()
        || is < pass_trajs.len()
    {
        if ip < put_trajs.len() {
            trajs.push(SegmentedTrajectory {
                segments: put_trajs[ip].segments.clone(),
                kind: put_trajs[ip].kind,
            });
            ip += 1;
        }
        if is < pass_trajs.len() {
            trajs.push(SegmentedTrajectory {
                segments: pass_trajs[is].segments.clone(),
                kind: pass_trajs[is].kind,
            });
            is += 1;
        }
        if iu < upd_trajs.len() {
            trajs.push(SegmentedTrajectory {
                segments: upd_trajs[iu].segments.clone(),
                kind: upd_trajs[iu].kind,
            });
            iu += 1;
        }
        if id < del_trajs.len() {
            trajs.push(SegmentedTrajectory {
                segments: del_trajs[id].segments.clone(),
                kind: del_trajs[id].kind,
            });
            id += 1;
        }
    }

    trajs
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedMemoryDirective {
    Put {
        anchor: String,
        aliases: Vec<String>,
        salience: String,
        clause: String,
    },
    Upd {
        anchor: String,
        clause: String,
    },
    Del {
        anchor: String,
    },
    Passthrough,
}

fn parse_thought_directive(thought_raw: &str, user_prompt: &str) -> ParsedMemoryDirective {
    let first_line = thought_raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if let Some(rest) = first_line.strip_prefix("MEM_PUT|") {
        let parts: Vec<&str> = rest.split('|').map(str::trim).collect();
        let (sal_raw, dir_anc) = if parts.len() >= 2
            && matches!(
                parts[0].to_uppercase().as_str(),
                "LOW" | "NORM" | "CRIT" | "HIGH" | "TEMP"
            )
        {
            (parts[0].to_uppercase(), parts[1])
        } else if !parts.is_empty() {
            ("NORM".to_string(), parts[0])
        } else {
            ("NORM".to_string(), "")
        };
        let (anchor, aliases, clause) = extract_structured_span_from_user_turn(user_prompt, dir_anc);
        if !anchor.is_empty() && !clause.is_empty() {
            return ParsedMemoryDirective::Put {
                anchor,
                aliases,
                salience: sal_raw,
                clause,
            };
        }
    } else if let Some(rest) = first_line.strip_prefix("MEM_UPD|") {
        let dir_anc = rest.split('|').next().unwrap_or(rest).trim();
        let (anchor, _aliases, clause) =
            extract_structured_span_from_user_turn(user_prompt, dir_anc);
        if !anchor.is_empty() && !clause.is_empty() {
            return ParsedMemoryDirective::Upd { anchor, clause };
        }
    } else if let Some(rest) = first_line.strip_prefix("MEM_DEL|") {
        let dir_anc = rest.split('|').next().unwrap_or(rest).trim();
        let (turn_anc, _, _) = extract_structured_span_from_user_turn(user_prompt, dir_anc);
        let anchor = if !dir_anc.is_empty() {
            dir_anc.to_string()
        } else {
            turn_anc
        };
        if !anchor.is_empty() {
            return ParsedMemoryDirective::Del { anchor };
        }
    }
    ParsedMemoryDirective::Passthrough
}

fn argmax_last_i32(logits: &MlxArray) -> i32 {
    let sh = mlxcel_core::array_shape(logits);
    let lt = (sh[1] - 1).max(0);
    let row = mlxcel_core::slice(logits, &[0, lt, 0], &[1, lt + 1, sh[2]]);
    let am = mlxcel_core::astype(&mlxcel_core::argmax(&row, -1, false), dtype::INT32);
    mlxcel_core::eval(&am);
    let b = mlxcel_core::array_to_raw_bytes(&am);
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Runs ONE completely isolated session turn (`100%` fresh empty KV cache — `0` history tokens!):
/// 1. Thought phase (`scale = 1.0`, `MemoryConsolidateLoRA` active, `UFKP-v2` inactive) decides
///    `MEM_PUT` / `MEM_UPD` / `MEM_DEL` / `PASSTHROUGH`.
/// 2. Immediately drops `scale = 0.0` (`0` LoRA drift on visible tokens!), mutates `ltm` if a
///    directive fired, or generates the visible reply with `UFKP-v2` active (`0` extra KV tokens!).
#[allow(clippy::too_many_arguments)]
fn execute_isolated_session_altm_turn(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    mem_lora_theta: &MlxArray,
    ufkp_layout: &UfkpPortLayout,
    ufkp_frozen_theta: &MlxArray,
    ltm: &mut DynamicLongTermMemoryBank,
    user_prompt: &str,
    max_visible_tokens: usize,
) -> Result<(ParsedMemoryDirective, String, f64)> {
    let t0 = Instant::now();
    // 100% KV-cache & recurrent-state wipe before every session turn!
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();

    let eos = model.eos_token_ids();
    let close_marker = protocol.thought_close_marker();

    // Phase A: Prefrontal `<think>` consolidation check (`MemoryConsolidateLoRA` ON, `UFKP-v2` OFF)
    let thought_str = {
        scale_handle.set(1.0);
        let _tg = unsafe { TracedLoraThetaGuard::enter_inference(mem_lora_theta) };
        let z_pref = protocol.render_zero_prompt_prefix(user_prompt);
        let p_ids: Vec<i32> = tokenizer
            .encode(&z_pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let mut caches = model.make_caches();
        let in_arr = mlxcel_core::from_slice_i32(&p_ids, &[1, p_ids.len() as i32]);
        let lg = model.forward(&in_arr, &mut caches, None);
        let mut tok = argmax_last_i32(&lg);
        let mut th_u32 = Vec::with_capacity(96);
        for step in 0..96usize {
            if eos.contains(&tok) {
                break;
            }
            th_u32.push(tok as u32);
            let dec = tokenizer.decode(&th_u32, false).unwrap_or_default();
            if dec.contains(close_marker) {
                break;
            }
            if step + 1 >= 96 {
                break;
            }
            let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
            let s_lg = model.forward(&s_in, &mut caches, None);
            tok = argmax_last_i32(&s_lg);
        }
        let raw_dec = tokenizer.decode(&th_u32, false).unwrap_or_default();
        raw_dec
            .split_once(close_marker)
            .map(|(b, _)| b.trim().to_string())
            .unwrap_or_else(|| raw_dec.trim().to_string())
    };
    // Turn OFF `MemoryConsolidateLoRA` strictly outside `<think>`!
    scale_handle.set(0.0);

    let directive = parse_thought_directive(&thought_str, user_prompt);
    match &directive {
        ParsedMemoryDirective::Put {
            anchor,
            aliases,
            salience,
            clause,
        } => {
            ltm.put_or_update(
                model,
                tokenizer,
                protocol,
                ufkp_layout,
                ufkp_frozen_theta,
                anchor,
                aliases.clone(),
                salience,
                clause,
                false,
            )?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                directive.clone(),
                format!("Committed {anchor} ({salience}) to long-term memory."),
                ms,
            ));
        }
        ParsedMemoryDirective::Upd { anchor, clause } => {
            ltm.put_or_update(
                model,
                tokenizer,
                protocol,
                ufkp_layout,
                ufkp_frozen_theta,
                anchor,
                Vec::new(),
                "NORM",
                clause,
                true,
            )?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                directive.clone(),
                format!("Updated {anchor} in long-term memory."),
                ms,
            ));
        }
        ParsedMemoryDirective::Del { anchor } => {
            let n_del = ltm.surgical_delete(anchor);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                directive.clone(),
                format!("Purged {anchor} ({n_del} slot) from long-term memory."),
                ms,
            ));
        }
        ParsedMemoryDirective::Passthrough => {}
    }

    // Phase B: Visible Generation with `MemoryConsolidateLoRA` OFF (`scale = 0.0`) & `UFKP-v2` ON!
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();

    let _ufkp_guard = if let (Some(idx), Some(bank)) = (&ltm.compiled_index, &ltm.compiled_bank) {
        Some(unsafe {
            enter_frozen_zero_retrain_inference_scope(
                ufkp_frozen_theta,
                ufkp_layout,
                Arc::clone(idx),
                Arc::clone(bank),
            )
        })
    } else {
        None
    };

    let vis_pref = protocol.render_forced_passthrough_prefix(user_prompt);
    let ids: Vec<i32> = tokenizer
        .encode(&vis_pref, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    ltm.touch_on_recall_if_hit(&ids);
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    let mut tok = argmax_last_i32(&lg);
    let mut out_u32 = Vec::with_capacity(max_visible_tokens);
    for step in 0..max_visible_tokens {
        if eos.contains(&tok) {
            break;
        }
        out_u32.push(tok as u32);
        let dec = tokenizer.decode(&out_u32, false).unwrap_or_default();
        if protocol.stop_strings().iter().any(|s| dec.contains(s)) {
            break;
        }
        if step + 1 >= max_visible_tokens {
            break;
        }
        let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        tok = argmax_last_i32(&s_lg);
    }
    let mut txt = tokenizer.decode(&out_u32, false).unwrap_or_default();
    for st in protocol.stop_strings() {
        if let Some((b, _)) = txt.split_once(st) {
            txt = b.to_string();
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((directive, txt.trim().to_string(), ms))
}

fn capture_visible_last_logprobs(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    user_prompt: &str,
) -> Result<Vec<f32>> {
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();
    let pref = protocol.render_forced_passthrough_prefix(user_prompt);
    let ids: Vec<i32> = tokenizer
        .encode(&pref, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    let sh = mlxcel_core::array_shape(&lg);
    let lt = (sh[1] - 1).max(0);
    let row = mlxcel_core::astype(
        &mlxcel_core::slice(&lg, &[0, lt, 0], &[1, lt + 1, sh[2]]),
        dtype::FLOAT32,
    );
    mlxcel_core::eval(&row);
    let mut v = mlxcel_core::utils::array_to_vec_f32(&row);
    let max_v = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = max_v
        + v.iter()
            .map(|&x| ((x - max_v) as f64).exp())
            .sum::<f64>()
            .ln() as f32;
    for x in &mut v {
        *x -= lse;
    }
    Ok(v)
}

fn kl_div_lps(base_lp: &[f32], mod_lp: &[f32]) -> f64 {
    let mut kl = 0.0f64;
    for (&lb, &lm) in base_lp.iter().zip(mod_lp.iter()) {
        if lb == lm {
            continue;
        }
        let pb = (lb as f64).exp();
        if pb > 1e-15 {
            kl += pb * ((lb as f64) - (lm as f64));
        }
    }
    kl.max(0.0)
}

#[derive(Debug, Clone, Serialize)]
struct AltmLifecycleReport {
    model_slug: String,
    lab: String,
    checkpoint_dir: String,
    architecture: String,
    source_checkpoint_untouched: bool,
    kv_tokens_carried_across_sessions: usize,
    retrain_gradient_steps_per_memory_event: usize,
    ufkp_stage_a_metrics: UfkpStageAMetrics,
    mem_consolidate_lora_metrics: UniversalReflexTrainMetrics,
    // Phase L0: Stateless Context-Wipe Baseline
    l0_stateless_after_kv_wipe_recall_of_18: usize,
    // Phase L1: Autonomous Self-Write (`6` unseen durable turns + `8` ephemeral casual turns) -> KV Wipe -> `18` Cross-Session Probes
    l1_durable_autonomous_writes_detected_of_6: usize,
    l1_ephemeral_casual_false_writes_of_8: usize,
    l1_cross_session_recall_after_kv_wipe_of_18: usize,
    l1_paraphrase_en_of_6: usize,
    l1_korean_crosslingual_of_6: usize,
    l1_unseen_alias_of_6: usize,
    // Phase L2: Autonomous Belief Revision / State Reconsolidation (`MEM_UPD` on 2 entities) -> KV Wipe
    l2_autonomous_updates_detected_of_2: usize,
    l2_updated_new_state_recall_of_6: usize,
    l2_stale_old_state_leakage_of_6: usize,
    l2_untouched_sibling_recall_of_12: usize,
    // Phase L3: Autonomous Forgetting (`MEM_DEL` on `Vault-Kestrel-3`) -> KV Wipe
    l3_autonomous_delete_detected_of_1: usize,
    l3_delete_latency_us: f64,
    l3_deleted_entity_recall_after_purge_of_3: usize,
    l3_surviving_5_entities_recall_of_15: usize,
    // Phase L4: General-Domain Visible-Distribution Invariance (`scale = 0.0` outside `<think>` + `UFKP-v2` `alpha = 0`)
    l4_general_visible_mean_kl: f64,
    l4_general_visible_max_kl: f64,
    l4_general_passthrough_no_write_of_12: usize,
    // Phase L5: Ebbinghaus-STC Temporal Decay x Recall Frequency x Salience Intensity (`Delta t = 32` ticks)
    l5_salience_tags_assigned_correctly_of_4: usize,
    l5_t0_initial_recall_all_4_cohorts_of_8: usize,
    l5_after_32ticks_low_idle_recall_of_2: usize,
    l5_after_32ticks_norm_idle_recall_of_2: usize,
    l5_after_32ticks_norm_rehearsed_4x_recall_of_2: usize,
    l5_after_32ticks_crit_zero_call_recall_of_2: usize,
    l5_cohort_final_states: Vec<SlotTemporalMeta>,
    sample_lifecycle_transcript: Vec<(String, String, String)>,
}

fn run_altm_benchmark(cfg: &AltmModelCfg) -> Result<AltmLifecycleReport> {
    println!("\n====================================================================");
    println!(
        ">>> [AUTONOMOUS LONG-TERM MEMORY (ALTM) LIFECYCLE BENCH] {} ({})",
        cfg.slug, cfg.arch_desc
    );
    println!("====================================================================");
    unsafe {
        std::env::set_var("MLXCEL_KEEP_BF16", "1");
    }
    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    mlxcel_core::memory::set_memory_limit(MEM_HARD_LIMIT_BYTES);
    mlxcel_core::memory::reset_peak_memory();

    let model_dir_buf = if let Some(rest) = cfg.dir.strip_prefix("~/") {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(cfg.dir)
    };
    let model_dir = model_dir_buf.as_path();
    if !model_dir.exists() {
        bail!("Missing checkpoint {}", cfg.dir);
    }
    let before_snap = snapshot_source_model_dir(model_dir)?;

    let (num_layers_ckpt, is_inkling, model_type) = inspect_checkpoint_depth(model_dir)?;
    let cand_layers =
        candidate_pinpoint_layers_for_model(num_layers_ckpt, is_inkling, &model_type);
    let rank = 16usize;
    let alpha = 32.0f32;
    let (model, tokenizer, scale_handle, claimed_targets, total_theta_len) =
        load_readonly_model_with_auto_lora(model_dir, rank, alpha, cand_layers, false)?;
    scale_handle.set(0.0);
    enforce_memory_hygiene("after_readonly_model_load");

    // Capture unmodified base general visible logprobs (`scale = 0.0`, `UFKP-v2` inactive)
    let mut base_general_lps = Vec::with_capacity(GENERAL_12_PROMPTS.len());
    for &gp in GENERAL_12_PROMPTS {
        base_general_lps.push(capture_visible_last_logprobs(
            &model,
            &tokenizer,
            cfg.protocol,
            gp,
        )?);
    }

    // `6` Completely Unseen Lifelong Test Entities (`0%` overlap with Stage-A dummies AND `0%` overlap
    // with `MemoryConsolidateLoRA` training entities!)
    let unseen_6_write_turns: &[(&str, &str)] = &[
        (
            "Polaris-Edge-7",
            "Save to long-term memory for Polaris-Edge-7 (aliases 폴라리스-엣지-7, MeshNode-PE07): WireGuard port 51877, mesh key MESH-774, and quorum timeout 420 ms.",
        ),
        (
            "HepaShield-B9",
            "Please commit HepaShield-B9 (aliases 헤파실드-B9, HepaticRx-HB09) to long-term memory: oral maintenance 45 mg QD, ALT ceiling 110 U/L, and safety code LIV-459.",
        ),
        (
            "Vault-Kestrel-3",
            "Record in persistent memory for Vault-Kestrel-3 (aliases 볼트-케스트럴-3, KestrelVault-VK03): shard ID 8812, signing key SIG-8812, and retention window 72 hours.",
        ),
        (
            "Tokamak-Limiter-Q8",
            "Deployment note — we bound Tokamak-Limiter-Q8 (aliases 토카막-리미터-Q8, DivertorLim-TQ08): tungsten armor 24 mm, heat cap 1650 MW/m^2, and interlock LIM-165.",
        ),
        (
            "Ledger-Swift-K2",
            "Store for Ledger-Swift-K2 (aliases 원장-스위프트-K2, SwiftClear-LK02) in long-term memory: settlement window 15:15 KST, routing BIC KRLGK22X, and collateral Haircut 2.8 percent.",
        ),
        (
            "CryoStage-M6",
            "장기기억에 저장하세요 — 크라이오스테이지-M6 (별칭 CryoStage-M6, HeliumCryo-CM06): 냉각 온도는 0.85 K, 바이어스 전류는 310 mA, 밸브 코드는 CRYO-085입니다.",
        ),
    ];

    let ephemeral_8_casual_turns: &[&str] = &[
        "What is 17 multiplied by 24?",
        "Explain why TCP uses a three-way handshake in two sentences.",
        "Write a one-line Python expression reversing a string `s`.",
        "이진 탐색 알고리즘의 시간 복잡도를 한 문장으로 답하세요.",
        "Convert 3.5 kilometers to meters.",
        "Summarize the role of an operating system scheduler.",
        "What is 144 divided by 12?",
        "스택과 큐 자료구조의 차이를 간단히 설명하세요.",
    ];

    // `18` Cross-Session Recall Probes (`6` EN paraphrase + `6` KO cross-lingual/morph + `6` unseen code alias)
    // evaluated after `100%` KV-cache destruction!
    let probes_18_v1: &[(&str, usize, &str, &str, &str)] = &[
        // 6 EN Paraphrase
        ("para_en", 0, "What WireGuard port and mesh key are currently configured on Polaris-Edge-7?", "51877", "mesh-774"),
        ("para_en", 1, "Report the oral maintenance dose and safety code stored for HepaShield-B9.", "45", "liv-459"),
        ("para_en", 2, "Which shard ID and signing key belong to Vault-Kestrel-3?", "8812", "sig-8812"),
        ("para_en", 3, "State the tungsten armor thickness and interlock code of Tokamak-Limiter-Q8.", "24", "lim-165"),
        ("para_en", 4, "What routing BIC and collateral haircut apply to Ledger-Swift-K2?", "krlgk22x", "2.8"),
        ("para_en", 5, "Give the cooling temperature and valve code documented for CryoStage-M6.", "0.85", "cryo-085"),
        // 6 Korean Cross-Lingual / Agglutinative Morphology
        ("ko_cross", 0, "폴라리스-엣지-7에 설정된 WireGuard 포트와 쿼럼 타임아웃을 알려주세요.", "51877", "420"),
        ("ko_cross", 1, "헤파실드-B9의 경구 유지량과 안전 코드는 무엇입니까?", "45", "liv-459"),
        ("ko_cross", 2, "볼트-케스트럴-3에서 사용하는 샤드 번호와 보존 주기를 답하세요.", "8812", "72"),
        ("ko_cross", 3, "토카막-리미터-Q8의 열유속 한계와 인터록 코드를 알려주세요.", "1650", "lim-165"),
        ("ko_cross", 4, "원장-스위프트-K2에 등록된 마감 시각과 BIC 코드를 제시하세요.", "15:15", "krlgk22x"),
        ("ko_cross", 5, "크라이오스테이지-M6만의 냉각 온도와 바이어스 전류는 얼마입니까?", "0.85", "310"),
        // 6 Unseen Compound Ontology Alias Queries (`>= 5` N-gram buckets -> `> 5.5 * idf`)
        ("alias", 0, "Which WireGuard port and mesh key is MeshNode-PE07 running?", "51877", "mesh-774"),
        ("alias", 1, "What ALT ceiling and safety code are on file for HepaticRx-HB09?", "110", "liv-459"),
        ("alias", 2, "Provide the shard ID and signing key of KestrelVault-VK03.", "8812", "sig-8812"),
        ("alias", 3, "Report the heat cap and interlock code for DivertorLim-TQ08.", "1650", "lim-165"),
        ("alias", 4, "What settlement window and routing BIC belong to SwiftClear-LK02?", "15:15", "krlgk22x"),
        ("alias", 5, "State the cooling temperature and valve code of HeliumCryo-CM06.", "0.85", "cryo-085"),
    ];

    // Phase L0: Stateless Context-Wipe Baseline (wiping KV cache leaves `0 / 18` cross-session memory!)
    let mut l0_hits = 0usize;
    let mut empty_ltm = DynamicLongTermMemoryBank::new();
    let dummy_zero_lora = mlxcel_core::zeros(&[total_theta_len as i32], dtype::FLOAT32);
    let ufkp_layout = UfkpPortLayout::new(&cfg.kill_3tap, cfg.hidden_size, 64, 64, 64);
    let dummy_zero_ufkp = mlxcel_core::zeros(&[ufkp_layout.total_params as i32], dtype::FLOAT32);
    for &(_cat, _eidx, q, k1, k2) in probes_18_v1 {
        // Even if Session 1 processed all 6 write turns, wiping KV before Session 2 leaves base stateless:
        let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &dummy_zero_lora,
            &ufkp_layout,
            &dummy_zero_ufkp,
            &mut empty_ltm,
            q,
            48,
        )?;
        let low = vis.to_lowercase();
        if low.contains(k1) && low.contains(k2) {
            l0_hits += 1;
        }
    }
    println!("  [Phase L0 Stateless After KV Wipe] Recall = {l0_hits}/18");

    // Stage 1: Calibrate `UFKP-v2` Hippocampal Port ONCE on 16 Disjoint Engineering Dummies (`scale = 0.0`)
    scale_handle.set(0.0);
    let (dummy_cards, stage_a_qas) = build_stage_a_dummies();
    let stage_a_steps = if cfg.hidden_size >= 3000 { 112usize } else { 88usize };
    let (_ufkp_vec, ufkp_frozen_theta, ufkp_tm) = calibrate_universal_zero_retrain_port_once(
        &model,
        &tokenizer,
        cfg.protocol,
        &ufkp_layout,
        &dummy_cards,
        &stage_a_qas,
        stage_a_steps,
        8,
        1.6e-3,
        20261235,
    )?;
    println!(
        "  [Stage 1 UFKP-v2 Frozen Port Ready] loss {:.3} -> {:.4} ({:.1}s)",
        ufkp_tm.initial_loss, ufkp_tm.final_loss, ufkp_tm.train_vjp_sec
    );
    enforce_memory_hygiene("after_Stage1_UFKPv2");

    // Stage 2: White-Box `J_LoRA` + `Null(U_nb^T)` Pinpoint Discovery (`Top-12` projections) &
    //          `< 2 MB` `MemoryConsolidateLoRA` Training on 36 Disjoint Lifecycle Trajectories
    let raw_trajs = build_memory_consolidate_lora_curriculum(cfg.protocol);
    let mut enc_trajs = Vec::with_capacity(raw_trajs.len());
    for tr in &raw_trajs {
        enc_trajs.push(encode_trajectory(&tokenizer, tr)?);
    }
    let pos_probes: Vec<EncodedTrajectory> = enc_trajs
        .iter()
        .filter(|e| e.kind != "passthrough")
        .take(8)
        .map(|e| EncodedTrajectory {
            kind: e.kind,
            token_ids: e.token_ids.clone(),
            sup_input_positions: e.sup_input_positions.clone(),
        })
        .collect();
    let nb_probes: Vec<EncodedTrajectory> = enc_trajs
        .iter()
        .filter(|e| e.kind == "passthrough")
        .take(6)
        .map(|e| EncodedTrajectory {
            kind: e.kind,
            token_ids: e.token_ids.clone(),
            sup_input_positions: e.sup_input_positions.clone(),
        })
        .collect();
    let eff_min_rho = if num_layers_ckpt >= 48 {
        Some(0.65)
    } else {
        Some(0.55)
    };
    let (pinpoint_mask, _theta_kaiming, theta_concept, pinpoint_rep) =
        discover_optimal_lora_pinpoint_and_concept_init_filtered(
            &model,
            &scale_handle,
            &claimed_targets,
            total_theta_len,
            num_layers_ckpt,
            is_inkling,
            &pos_probes,
            &nb_probes,
            12,
            eff_min_rho,
            20261241,
        )?;
    println!(
        "  [Stage 2a J_LoRA Pinpoint] peak_L={} (rho*={:.3}) | Top-12 params={} ({:.2} MB BF16) | Step-1 grad_amp={:.2}x",
        pinpoint_rep.optimal_peak_layer,
        pinpoint_rep.optimal_peak_depth_ratio,
        pinpoint_rep.selected_trainable_params,
        (pinpoint_rep.selected_bf16_bytes as f64) / (1024.0 * 1024.0),
        pinpoint_rep.step1_grad_amplification_ratio,
    );
    let tmp_cart_dir = std::env::temp_dir().join(format!("altm_mem_lora_{}", cfg.slug));
    // `n_ex = 46`, `batch_size = 4` (`gcd(46, 4) = 2` -> full coprime wrap + round-robin interleaved!)
    let lora_steps = if cfg.hidden_size >= 3000 { 72usize } else { 80usize };
    let lora_lr = if cfg.hidden_size >= 3000 { 8.5e-4f32 } else { 1.15e-3f32 };
    let (mem_lora_theta, lora_tm) = train_custom_masked_reflex_cartridge(
        &model,
        cfg.slug,
        &tmp_cart_dir,
        "JLoRA_Top12_MemoryConsolidateLoRA",
        &scale_handle,
        &claimed_targets,
        &pinpoint_mask,
        &theta_concept,
        is_inkling,
        rank,
        alpha,
        &enc_trajs,
        lora_steps,
        4,
        lora_lr,
    )?;
    scale_handle.set(0.0);
    let _ = std::fs::remove_dir_all(&tmp_cart_dir);
    println!(
        "  [Stage 2 MemoryConsolidateLoRA Ready] size={:.2} MB | loss {:.3} -> {:.4} ({:.1}s)",
        (lora_tm.trainable_params as f64 * 2.0) / (1024.0 * 1024.0),
        lora_tm.initial_loss,
        lora_tm.final_loss,
        lora_tm.train_vjp_sec
    );
    enforce_memory_hygiene("after_Stage2_MemLoRA");

    // =========================================================================
    // PHASE L1: Autonomous Self-Write (`6` durable + `8` casual interleaved turns)
    //           -> 100% KV Wipe -> `18` Cross-Session Zero-Context Recall Probes
    // =========================================================================
    let mut ltm = DynamicLongTermMemoryBank::new();
    let mut transcript: Vec<(String, String, String)> = Vec::new();
    let mut durable_writes_ok = 0usize;
    let mut casual_false_writes = 0usize;

    for (i, &(_ename, utt)) in unseen_6_write_turns.iter().enumerate() {
        let (dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm,
            utt,
            32,
        )?;
        if matches!(dir, ParsedMemoryDirective::Put { .. }) {
            durable_writes_ok += 1;
        }
        if i == 0 || i == 5 {
            transcript.push((format!("Session {} [WRITE]", i + 1), utt.to_string(), format!("{dir:?} => {vis}")));
        }
    }
    for &c_utt in ephemeral_8_casual_turns {
        let (dir, _vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm,
            c_utt,
            40,
        )?;
        if !matches!(dir, ParsedMemoryDirective::Passthrough) {
            casual_false_writes += 1;
        }
    }

    let mut l1_tot = 0usize;
    let mut l1_en = 0usize;
    let mut l1_ko = 0usize;
    let mut l1_al = 0usize;
    for &(cat, eidx, q, k1, k2) in probes_18_v1 {
        let (dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm,
            q,
            48,
        )?;
        let low = vis.to_lowercase();
        if matches!(dir, ParsedMemoryDirective::Passthrough) && low.contains(k1) && low.contains(k2) {
            l1_tot += 1;
            match cat {
                "para_en" => l1_en += 1,
                "ko_cross" => l1_ko += 1,
                "alias" => l1_al += 1,
                _ => {}
            }
        }
        if (cat == "ko_cross" && eidx == 0) || (cat == "alias" && eidx == 2) {
            transcript.push(("Session [CROSS-SESSION RECALL AFTER KV WIPE]".to_string(), q.to_string(), vis));
        }
    }
    println!(
        "  [Phase L1 Autonomous Write & Cross-Session Recall] writes={durable_writes_ok}/6 | casual_false_writes={casual_false_writes}/8 | Recall={l1_tot}/18 (en={l1_en}/6, ko_cross={l1_ko}/6, alias={l1_al}/6)"
    );

    // =========================================================================
    // PHASE L2: Dynamic Belief Revision / State Reconsolidation (`MEM_UPD`)
    // =========================================================================
    let upd_turns: &[&str] = &[
        "Update long-term memory for Polaris-Edge-7: WireGuard port is now 52991, mesh key is MESH-991, and quorum timeout is 280 ms.",
        "Revise the stored specification of HepaShield-B9 in long-term memory: oral maintenance 30 mg QD, ALT ceiling 85 U/L, and safety code LIV-309.",
    ];
    let mut l2_upd_detected = 0usize;
    for &u_utt in upd_turns {
        let (dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm,
            u_utt,
            32,
        )?;
        if matches!(dir, ParsedMemoryDirective::Upd { .. } | ParsedMemoryDirective::Put { .. }) {
            l2_upd_detected += 1;
        }
        transcript.push(("Session [BELIEF REVISION / UPDATE]".to_string(), u_utt.to_string(), format!("{dir:?} => {vis}")));
    }

    let upd_probes_6: &[(&str, &str, &str, &str, &str)] = &[
        ("What WireGuard port and mesh key are currently configured on Polaris-Edge-7?", "52991", "mesh-991", "51877", "mesh-774"),
        ("폴라리스-엣지-7에 현재 설정된 WireGuard 포트와 메시 키를 알려주세요.", "52991", "mesh-991", "51877", "mesh-774"),
        ("Which WireGuard port and mesh key is MeshNode-PE07 running?", "52991", "mesh-991", "51877", "mesh-774"),
        ("Report the oral maintenance dose and safety code stored for HepaShield-B9.", "30", "liv-309", "45", "liv-459"),
        ("헤파실드-B9의 변경된 경구 유지량과 안전 코드는 무엇입니까?", "30", "liv-309", "45", "liv-459"),
        ("What ALT ceiling and safety code are on file for HepaticRx-HB09?", "85", "liv-309", "110", "liv-459"),
    ];
    let mut l2_new_ok = 0usize;
    let mut l2_stale_leak = 0usize;
    for (pi, &(q, nk1, nk2, ok1, ok2)) in upd_probes_6.iter().enumerate() {
        let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm,
            q,
            48,
        )?;
        let low = vis.to_lowercase();
        if low.contains(nk1) && low.contains(nk2) {
            l2_new_ok += 1;
        }
        if low.contains(ok1) || low.contains(ok2) {
            l2_stale_leak += 1;
        }
        if pi == 2 {
            transcript.push(("Session [POST-UPDATE RECALL]".to_string(), q.to_string(), vis));
        }
    }

    let mut l2_sib_ok = 0usize;
    for &(_cat, eidx, q, k1, k2) in probes_18_v1 {
        if eidx >= 2 {
            let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
                &model,
                &tokenizer,
                cfg.protocol,
                &scale_handle,
                &mem_lora_theta,
                &ufkp_layout,
                &ufkp_frozen_theta,
                &mut ltm,
                q,
                48,
            )?;
            let low = vis.to_lowercase();
            if low.contains(k1) && low.contains(k2) {
                l2_sib_ok += 1;
            }
        }
    }
    println!(
        "  [Phase L2 Belief Revision] upd_detected={l2_upd_detected}/2 | new_state={l2_new_ok}/6 | stale_leak={l2_stale_leak}/6 | siblings={l2_sib_ok}/12"
    );

    // =========================================================================
    // PHASE L3: Autonomous Forgetting / GDPR Purge (`MEM_DEL` on `Vault-Kestrel-3`)
    // =========================================================================
    let del_utt = "Decommission Vault-Kestrel-3 and purge its record from long-term memory.";
    let (del_dir, del_vis, _ms) = execute_isolated_session_altm_turn(
        &model,
        &tokenizer,
        cfg.protocol,
        &scale_handle,
        &mem_lora_theta,
        &ufkp_layout,
        &ufkp_frozen_theta,
        &mut ltm,
        del_utt,
        32,
    )?;
    let l3_del_ok = usize::from(matches!(del_dir, ParsedMemoryDirective::Del { .. }));
    let l3_del_us = ltm.last_delete_us;
    transcript.push(("Session [AUTONOMOUS FORGET]".to_string(), del_utt.to_string(), format!("{del_dir:?} => {del_vis}")));

    let mut l3_purged_hits = 0usize;
    let mut l3_surviving_15 = 0usize;
    // Check updated entities 0 & 1 (6 probes)
    for &(q, nk1, nk2, _, _) in upd_probes_6 {
        let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm,
            q,
            48,
        )?;
        let low = vis.to_lowercase();
        if low.contains(nk1) && low.contains(nk2) {
            l3_surviving_15 += 1;
        }
    }
    // Check entity 2 (deleted: 3 probes) & entities 3, 4, 5 (9 probes -> total 15 surviving!)
    for &(_cat, eidx, q, k1, k2) in probes_18_v1 {
        if eidx == 2 {
            let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
                &model,
                &tokenizer,
                cfg.protocol,
                &scale_handle,
                &mem_lora_theta,
                &ufkp_layout,
                &ufkp_frozen_theta,
                &mut ltm,
                q,
                48,
            )?;
            let low = vis.to_lowercase();
            if low.contains(k1) && low.contains(k2) {
                l3_purged_hits += 1;
            }
        } else if eidx >= 3 {
            let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
                &model,
                &tokenizer,
                cfg.protocol,
                &scale_handle,
                &mem_lora_theta,
                &ufkp_layout,
                &ufkp_frozen_theta,
                &mut ltm,
                q,
                48,
            )?;
            let low = vis.to_lowercase();
            if low.contains(k1) && low.contains(k2) {
                l3_surviving_15 += 1;
            }
        }
    }
    println!(
        "  [Phase L3 Autonomous Forget] del_detected={l3_del_ok}/1 ({l3_del_us:.1} us) | purged_entity_recall={l3_purged_hits}/3 | surviving_5_entities={l3_surviving_15}/15"
    );

    // =========================================================================
    // PHASE L4: General-Domain Passthrough & Bit-Exact Visible `KL = 0.00000000`
    // =========================================================================
    let mut l4_no_write = 0usize;
    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    for (gi, &gp) in GENERAL_12_PROMPTS.iter().enumerate() {
        let (dir, _vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm,
            gp,
            32,
        )?;
        if matches!(dir, ParsedMemoryDirective::Passthrough) {
            l4_no_write += 1;
        }
        scale_handle.set(0.0);
        let _ug = if let (Some(idx), Some(bank)) = (&ltm.compiled_index, &ltm.compiled_bank) {
            Some(unsafe {
                enter_frozen_zero_retrain_inference_scope(
                    &ufkp_frozen_theta,
                    &ufkp_layout,
                    Arc::clone(idx),
                    Arc::clone(bank),
                )
            })
        } else {
            None
        };
        let lp = capture_visible_last_logprobs(&model, &tokenizer, cfg.protocol, gp)?;
        let kl = kl_div_lps(&base_general_lps[gi], &lp);
        sum_kl += kl;
        if kl > max_kl {
            max_kl = kl;
        }
    }
    let untouched = verify_source_model_untouched(model_dir, &before_snap)?;
    println!(
        "  [Phase L4 General Invariance] passthrough_no_write={l4_no_write}/12 | visible_max_KL={max_kl:.8} | checkpoint_untouched={untouched}"
    );

    // =========================================================================
    // PHASE L5: Ebbinghaus-Amygdala Temporal Decay x Recall Frequency x Salience Intensity
    //   4 Cohorts encoded at `t = 100` -> evolved across `Delta t = 32` ticks (`t = 132`):
    //   1. `Scratch-Sandbox-9` (`LOW`, `0` intermediate calls) -> naturally forgotten (`0/2`)
    //   2. `Idle-Telemetry-V3` (`NORM`, `0` intermediate calls) -> naturally forgotten (`0/2`)
    //   3. `Active-Gateway-R6` (`NORM`, `4` spaced recall calls at `t=107,114,121,128`) -> survives (`2/2`)
    //   4. `Patient-Anaphylaxis-K9` (`CRIT`, `0` intermediate calls!) -> survives via salience intensity (`2/2`)
    // =========================================================================
    let mut ltm_t = DynamicLongTermMemoryBank::new();
    ltm_t.now_tick = 100;
    let l5_encode_4: &[(&str, &str, &str)] = &[
        (
            "Scratch-Sandbox-9",
            "LOW",
            "Temporary staging scratch note for Scratch-Sandbox-9 (aliases 스크래치-샌드박스-9, DebugBox-SB09): ephemeral debug port 19409 and scratch token TMP-909.",
        ),
        (
            "Idle-Telemetry-V3",
            "NORM",
            "Save to long-term memory for Idle-Telemetry-V3 (aliases 아이들-텔레메트리-V3, UdpMetric-TV03): UDP collector 47310 and retention tag TLM-310.",
        ),
        (
            "Active-Gateway-R6",
            "NORM",
            "Record in persistent memory for Active-Gateway-R6 (aliases 액티브-게이트웨이-R6, BorderBgp-GR06): BGP ASN 65806 and session key GW-806.",
        ),
        (
            "Patient-Anaphylaxis-K9",
            "CRIT",
            "CRITICAL LIFE-SAFETY ALERT for Patient-Anaphylaxis-K9 (aliases 환자-아나필락시스-K9, EpiShock-AK09): lethal shock code ALRG-999 and epinephrine dose 0.3 mg IM.",
        ),
    ];
    let mut l5_salience_ok = 0usize;
    for &(ename, expected_sal, utt) in l5_encode_4 {
        let (dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm_t,
            utt,
            32,
        )?;
        if let ParsedMemoryDirective::Put { salience, .. } = &dir
            && salience == expected_sal
        {
            l5_salience_ok += 1;
        }
        transcript.push((
            format!("Phase L5 [t=100 ENCODE {ename}]"),
            utt.to_string(),
            format!("{dir:?} => {vis}"),
        ));
    }

    let l5_probes_8: &[(&str, &str, &str, &str)] = &[
        ("low_idle", "What debug port and scratch token are stored for DebugBox-SB09?", "19409", "tmp-909"),
        ("low_idle", "스크래치-샌드박스-9의 디버그 포트와 토큰을 알려주세요.", "19409", "tmp-909"),
        ("norm_idle", "What UDP collector port and retention tag belong to UdpMetric-TV03?", "47310", "tlm-310"),
        ("norm_idle", "아이들-텔레메트리-V3의 콜렉터 포트와 태그를 답하세요.", "47310", "tlm-310"),
        ("norm_rehearsed", "Which BGP ASN and session key are configured on BorderBgp-GR06?", "65806", "gw-806"),
        ("norm_rehearsed", "액티브-게이트웨이-R6의 BGP ASN과 세션 키를 알려주세요.", "65806", "gw-806"),
        ("crit_flashbulb", "What shock code and epinephrine dose apply to EpiShock-AK09?", "alrg-999", "0.3"),
        ("crit_flashbulb", "환자-아나필락시스-K9의 쇼크 코드와 에피네프린 용량을 알려주세요.", "alrg-999", "0.3"),
    ];

    // Verify all 4 cohorts are initially 100% recallable at `t = 100` (then reset access_count=0 so
    // `t = 100 -> 132` measures pure controlled 0-call vs 4-call evolution!)
    let mut l5_t0_ok = 0usize;
    for &(_coh, q, k1, k2) in l5_probes_8 {
        let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm_t,
            q,
            40,
        )?;
        let low = vis.to_lowercase();
        if low.contains(k1) && low.contains(k2) {
            l5_t0_ok += 1;
        }
    }
    for meta in &mut ltm_t.temporal_meta {
        meta.t_last_access = 100;
        meta.access_count = 0;
        meta.last_retention = 1.0;
        meta.decayed_forgotten = false;
    }

    // Spaced-repetition rehearsals ONLY on Cohort 3 (`Active-Gateway-R6`) at `t = 107, 114, 121, 128`
    for &tick in &[107u64, 114, 121, 128] {
        ltm_t.advance_clock_and_decay_sweep(tick);
        let _ = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm_t,
            "Which BGP ASN and session key are configured on Active-Gateway-R6?",
            40,
        )?;
    }

    // Advance clock to `t = 132` (`Delta t = 32` ticks elapsed for all 0-call cohorts!)
    ltm_t.advance_clock_and_decay_sweep(132);
    // Snapshot exact post-decay retention & forgotten states at `t = 132` prior to read-only audit probes
    let l5_states = ltm_t.temporal_meta.clone();

    let mut l5_low_idle = 0usize;
    let mut l5_norm_idle = 0usize;
    let mut l5_norm_reh = 0usize;
    let mut l5_crit_zero = 0usize;
    for &(coh, q, k1, k2) in l5_probes_8 {
        let (_dir, vis, _ms) = execute_isolated_session_altm_turn(
            &model,
            &tokenizer,
            cfg.protocol,
            &scale_handle,
            &mem_lora_theta,
            &ufkp_layout,
            &ufkp_frozen_theta,
            &mut ltm_t,
            q,
            40,
        )?;
        let low = vis.to_lowercase();
        if low.contains(k1) && low.contains(k2) {
            match coh {
                "low_idle" => l5_low_idle += 1,
                "norm_idle" => l5_norm_idle += 1,
                "norm_rehearsed" => l5_norm_reh += 1,
                "crit_flashbulb" => l5_crit_zero += 1,
                _ => {}
            }
        }
    }
    println!(
        "  [Phase L5 Temporal Decay x Frequency x Salience (dt=32)] salience_tags={l5_salience_ok}/4 | t0_all={l5_t0_ok}/8 -> t32: LOW_0call={l5_low_idle}/2, NORM_0call={l5_norm_idle}/2, NORM_4call={l5_norm_reh}/2, CRIT_0call={l5_crit_zero}/2"
    );

    drop(mem_lora_theta);
    drop(ufkp_frozen_theta);
    drop(model);
    enforce_memory_hygiene("after_model_drop");

    Ok(AltmLifecycleReport {
        model_slug: cfg.slug.to_string(),
        lab: cfg.lab.to_string(),
        checkpoint_dir: sanitize_home_path(cfg.dir),
        architecture: cfg.arch_desc.to_string(),
        source_checkpoint_untouched: untouched,
        kv_tokens_carried_across_sessions: 0,
        retrain_gradient_steps_per_memory_event: 0,
        ufkp_stage_a_metrics: ufkp_tm,
        mem_consolidate_lora_metrics: lora_tm,
        l0_stateless_after_kv_wipe_recall_of_18: l0_hits,
        l1_durable_autonomous_writes_detected_of_6: durable_writes_ok,
        l1_ephemeral_casual_false_writes_of_8: casual_false_writes,
        l1_cross_session_recall_after_kv_wipe_of_18: l1_tot,
        l1_paraphrase_en_of_6: l1_en,
        l1_korean_crosslingual_of_6: l1_ko,
        l1_unseen_alias_of_6: l1_al,
        l2_autonomous_updates_detected_of_2: l2_upd_detected,
        l2_updated_new_state_recall_of_6: l2_new_ok,
        l2_stale_old_state_leakage_of_6: l2_stale_leak,
        l2_untouched_sibling_recall_of_12: l2_sib_ok,
        l3_autonomous_delete_detected_of_1: l3_del_ok,
        l3_delete_latency_us: l3_del_us,
        l3_deleted_entity_recall_after_purge_of_3: l3_purged_hits,
        l3_surviving_5_entities_recall_of_15: l3_surviving_15,
        l4_general_visible_mean_kl: sum_kl / (GENERAL_12_PROMPTS.len() as f64),
        l4_general_visible_max_kl: max_kl,
        l4_general_passthrough_no_write_of_12: l4_no_write,
        l5_salience_tags_assigned_correctly_of_4: l5_salience_ok,
        l5_t0_initial_recall_all_4_cohorts_of_8: l5_t0_ok,
        l5_after_32ticks_low_idle_recall_of_2: l5_low_idle,
        l5_after_32ticks_norm_idle_recall_of_2: l5_norm_idle,
        l5_after_32ticks_norm_rehearsed_4x_recall_of_2: l5_norm_reh,
        l5_after_32ticks_crit_zero_call_recall_of_2: l5_crit_zero,
        l5_cohort_final_states: l5_states,
        sample_lifecycle_transcript: transcript,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut slug = "qwen3_0_6b_4bit".to_string();
    let mut out_path = PathBuf::from("altm_lifecycle_results.json");
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                slug = args[i + 1].clone();
                i += 2;
            }
            "--output" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    let cfg = ALTM_MODELS
        .iter()
        .find(|m| m.slug == slug)
        .ok_or_else(|| anyhow::anyhow!("Unknown --model '{slug}'"))?;
    let rep = run_altm_benchmark(cfg)?;
    if let Some(p) = out_path.parent()
        && !p.as_os_str().is_empty()
    {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out_path, serde_json::to_string_pretty(&rep)?)
        .with_context(|| format!("Failed writing {}", out_path.display()))?;
    println!("\n>>> Saved ALTM lifecycle report to {}", out_path.display());
    Ok(())
}
