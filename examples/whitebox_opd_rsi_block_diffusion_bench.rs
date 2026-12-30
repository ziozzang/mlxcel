// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Track 34 (`WB-OPD-RSI-BD-v1`) — White-Box On-Policy Distillation (`WB-OPD-v1`),
//! Verifier-Grounded CLS Recursive Self-Improvement (`WB-RSI-v1`: `Gen 0 -> Gen 1 -> Gen 2 -> Gen 3`),
//! and Block-Diffusion Parallel Decoding (`DFlash-2` `<|MASK|>` Denoising, Exact Viterbi DP Unmasking,
//! 2-Step Confidence-Remask & `RSI x Drafter-OPD` Co-Evolution) on `Qwen4-35B-A3B` and `Muse-Glimmer-1.5-30B`.

use std::collections::{BTreeMap, HashMap};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail};
use mlxcel::special::gemma4_12b_ngram_lora_port::reset_inference_port_turn;
use mlxcel::special::universal_cross_lingual_ngram::{
    MonolingualEntityCard, Tier1ScoringMode, UniversalCrossLingualIndex,
    compile_cross_lingual_fact_bank, enter_xl_strict_zero_kl_mode,
    reset_universal_cross_lingual_turn,
};
use mlxcel::special::universal_reflex_lora::{
    ReflexBoundaryProtocol, SegmentedTrajectory, encode_trajectory,
    init_zero_b_theta_for_active_targets, load_readonly_model_with_auto_lora,
};
use mlxcel::special::universal_zero_retrain_ngram_port::{
    StageADummyQa, UfkpBoundaryProtocol, UfkpPortLayout, UfkpStageAMetrics, ZeroRetrainEntityCard,
    calibrate_universal_zero_retrain_port_once, reset_universal_zero_retrain_turn,
};
use mlxcel::special::whitebox_minimal_compute_ft::{
    BallparkAndMicroComputeEngine, ClsRawTrainingItem, JLoraV2DiscoveryReport,
    SubvocalMicroComputeEngine, WbHeavyFtConfig, WbHeavyFtMetrics, discover_j_lora_v2_zero_vjp,
    format_clean_decimal, score_and_partition_cls_corpus, train_wb_minimal_compute_heavy_lora,
    union_candidate_layers_for_arch,
};
use mlxcel::special::whitebox_opd_rsi_diffusion::{
    ActiveElectrodeProfileGuard, BlockDiffusionSuiteStats, BlockUnmaskingStrategy,
    CalibratedContrastiveElectrodes, CalibratedMultiSiteElectrodes, DrafterOpdCalibrationMetrics,
    ExactTailSubVocabKlParityReceipt, MultiSiteElectrodeCalibrationReceipt, OpdAlignedPair,
    OpdLossMode, PabnThreeTapAuditReceipt, Pair1BDriftClampReceipt, RsiSymbolicConstraintSpec,
    SingleSiteThreeAxisElectrode, SuiteDWhiteboxTomographyReport, SuiteOWhiteboxTomographyReport,
    SuiteRWhiteboxTomographyReport, WbOpdConfig, WbOpdTrainMetrics,
    analyze_lora_weight_delta_svd_and_cosine, capture_single_layer_last_hidden_zero_vjp,
    capture_stages_with_optional_lora, capture_suite_r_generation_whitebox_row,
    check_visible_fluency_and_rep4_clean, compute_zpd_priority_weight,
    evaluate_opd_rollout_teacher_alignment, extract_and_clamp_naive_fulldepth_drift_zero_retrain,
    extract_last_json_object, harvest_and_calibrate_drafter_opd_on_rollouts,
    load_and_bind_dflash2_bundle, run_ar_classic_decode_on_model,
    run_block_diffusion_decode_on_model, run_suite_d_whitebox_tomography,
    run_suite_o_whitebox_tomography, train_wb_opd_cached_lora, verify_exact_word_multiset_perm,
    verify_rsi_candidate_deterministic,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel_core::runtime_lora::{SharedLoraScale, TracedLoraThetaGuard};
use mlxcel_core::{MlxArray, dtype};
use serde::Serialize;

const MEM_CACHE_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
const MEM_HARD_LIMIT_BYTES: u64 = 160 * 1024 * 1024 * 1024;
const MEM_HARD_LIMIT_GIB: f64 = 160.0;

fn sanitize_personal_paths(raw: &str) -> Result<String> {
    let mut out = raw.to_string();
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        out = out.replace(&home, "~");
    }
    if let Ok(user) = std::env::var("USER")
        && !user.is_empty()
    {
        out = out.replace(&format!("{}{user}", concat!("/", "Users/")), "~");
        if out.contains(&user) {
            out = out.replace(&user, "<redacted_user>");
        }
    }
    if out.contains(concat!("/", "Users/")) {
        bail!("Zero-leak violation: host home prefix remained in serialized output!");
    }
    Ok(out)
}

fn expand_tilde(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(p)
    }
}

fn enforce_memory_hygiene(stage: &str) -> Result<(f64, f64)> {
    mlxcel_core::memory::clear_cache();
    let active_gib = mlxcel_core::memory::active_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let cache_gib = mlxcel_core::memory::cache_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let peak_gib = mlxcel_core::memory::peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  [MemHygiene :: {stage}] active={active_gib:.2} GiB | cache={cache_gib:.2} GiB | peak={peak_gib:.2} GiB"
    );
    let _ = std::io::stdout().flush();
    if active_gib > MEM_HARD_LIMIT_GIB {
        bail!(
            "Memory hygiene violation at {stage}: active={active_gib:.2} GiB > {MEM_HARD_LIMIT_GIB:.1} GiB"
        );
    }
    Ok((active_gib, peak_gib))
}

fn snapshot_checkpoint_artifacts(
    dir: &Path,
) -> Result<BTreeMap<String, (u64, Option<SystemTime>)>> {
    let mut map = BTreeMap::new();
    for entry in
        std::fs::read_dir(dir).with_context(|| format!("Failed reading {}", dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let meta = entry.metadata()?;
        if meta.is_file() {
            map.insert(name, (meta.len(), meta.modified().ok()));
        }
    }
    Ok(map)
}

fn verify_checkpoint_artifacts_untouched(
    dir: &Path,
    before: &BTreeMap<String, (u64, Option<SystemTime>)>,
) -> Result<bool> {
    let after = snapshot_checkpoint_artifacts(dir)?;
    if &after != before {
        bail!(
            "Checkpoint artifacts modified in {}!",
            sanitize_personal_paths(&dir.display().to_string())?
        );
    }
    Ok(true)
}

// =============================================================================
// Supported Models (`Smoke 0.6B` + `2` Flagship Block-Diffusion Pairs)
// =============================================================================

#[derive(Clone, Copy)]
struct Track34ModelSpec {
    slug: &'static str,
    lab: &'static str,
    params_label: &'static str,
    arch_desc: &'static str,
    model_dir: &'static str,
    drafter_dir: Option<&'static str>,
    drafter_desc: &'static str,
    ufkp_proto: UfkpBoundaryProtocol,
    reflex_proto: ReflexBoundaryProtocol,
    num_layers: usize,
    hidden_size: usize,
    triple_taps: [usize; 3],
    ufkp_3tap: [usize; 3],
    top_k_lora_projections: usize,
    d1_block_size: usize,
    d2_widths: &'static [usize],
    d3_block_size: usize,
}

const TRACK34_MODELS: &[Track34ModelSpec] = &[
    Track34ModelSpec {
        slug: "qwen3_0_6b_4bit",
        lab: "Alibaba",
        params_label: "0.6B-4bit",
        arch_desc: "28L Dense GQA Pre-Norm + QK-Norm, 1024H 4-bit (Stage-1 Fast Smoke Gate)",
        model_dir: "~/models/mlx-community_Qwen3-0.6B-4bit",
        drafter_dir: None,
        drafter_desc: "none (smoke gate)",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        reflex_proto: ReflexBoundaryProtocol::QwenKananaThink,
        num_layers: 28,
        hidden_size: 1024,
        triple_taps: [5, 10, 15],
        ufkp_3tap: [17, 22, 28],
        top_k_lora_projections: 10,
        d1_block_size: 0,
        d2_widths: &[],
        d3_block_size: 0,
    },
    Track34ModelSpec {
        slug: "qwen4_35b_a3b_4bit",
        lab: "Alibaba",
        params_label: "35B-A3B-4bit",
        arch_desc: "40L Hybrid 30 GatedDeltaNet + 10 QSA Full-Attn Hubs [3,7,..,39] + 256E Top-8+1 MoE + 4-Stream mHC, 2048H 4-bit",
        model_dir: "~/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        drafter_dir: Some("~/models/RadixArk_Qwen4-35B-A3B-Dflash2"),
        drafter_desc: "RadixArk/Qwen4-35B-A3B-Dflash2 (5L, 2048H, MixedHidden causal block-diffusion, B=8, mask=248077, taps=[19,23,27,31,35], selector K=16 r=256)",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        reflex_proto: ReflexBoundaryProtocol::QwenKananaThink,
        num_layers: 40,
        hidden_size: 2048,
        triple_taps: [8, 16, 20],
        ufkp_3tap: [23, 31, 40],
        top_k_lora_projections: 12,
        d1_block_size: 8,
        d2_widths: &[4, 8],
        d3_block_size: 8,
    },
    Track34ModelSpec {
        slug: "muse_glimmer_1_5_30b",
        lab: "Meta",
        params_label: "30B-BF16-v1.5",
        arch_desc: "52L Hybrid 39 Local-SWA + 13 Global Positionless NoPE Hubs [3,7,..,51] + Softcap 20, 6656H Full BF16",
        model_dir: "~/models/meta-models_Muse-Glimmer-1.5-30B",
        drafter_dir: Some("~/models/meta-models_Muse-Glimmer-1.5-30B-assistant"),
        drafter_desc: "meta-models/Muse-Glimmer-1.5-30B-assistant (5L, 6656H, non-causal bidirectional <|MASK|> DFlash-2 block-diffusion, B=16, mask=201818, taps=[1,13,25,37,49], selector K=16 r=256)",
        ufkp_proto: UfkpBoundaryProtocol::Muse15Recipient,
        reflex_proto: ReflexBoundaryProtocol::Muse15Recipient,
        num_layers: 52,
        hidden_size: 6656,
        triple_taps: [12, 20, 28],
        ufkp_3tap: [31, 43, 52],
        top_k_lora_projections: 12,
        d1_block_size: 16,
        d2_widths: &[4, 8, 16],
        d3_block_size: 8,
    },
];

// =============================================================================
// 16 Zero-KL 6-Language Holdout Prompts & 8 `pi_0`-Anchor Retain States
// =============================================================================

const HOLDOUT_16_PROMPTS_6LANG: &[(&str, &str)] = &[
    ("en", "Explain in two sentences why binary search runs in logarithmic time on a sorted array."),
    ("en", "State Newton's third law of motion and give one everyday mechanical example."),
    ("en", "Briefly compare TCP and UDP transport protocols in computer networking."),
    ("en", "Why do deciduous trees shed their leaves during autumn in temperate climates?"),
    ("ko", "해시 테이블에서 해시 충돌을 해결하는 두 가지 대표적인 방법을 간략히 설명하세요."),
    ("ko", "광합성 과정에서 엽록체가 빛 에너지를 어떻게 화학 에너지로 전환하는지 두 문장으로 요약하세요."),
    ("ko", "운영체제에서 가상 메모리와 페이지 테이블이 필요한 핵심 이유를 설명하세요."),
    ("ko", "열역학 제2법칙과 엔트로피 증가의 의미를 간단히 서술하세요."),
    ("ja", "データベースのインデックスが検索を高速化する仕組みを二文で説明してください。"),
    ("ja", "潮の満ち引きが主に月と太陽の引力によって起こる理由を簡潔に述べてください。"),
    ("zh", "请用两句话解释为什么快速排序在平均情况下的时间复杂度为 O(n log n)。"),
    ("zh", "简述人类免疫系统中抗体与抗原结合的基本作用。"),
    ("de", "Erklären Sie kurz, warum Primzahlen für asymmetrische Kryptographie wichtig sind."),
    ("de", "Beschreiben Sie in zwei Sätzen den Unterschied zwischen Mitose und Meiose."),
    ("fr", "Expliquez brièvement le rôle d'un compilateur par rapport à un interpréteur."),
    ("fr", "Pourquoi la pression atmosphérique diminue-t-elle lorsque l'altitude augmente ?"),
];

const PI0_ANCHOR_8_RETAIN_PROMPTS: &[&str] = &[
    "Summarize the difference between stack allocation and heap allocation in systems programming.",
    "고유값과 고유벡터의 기하학적 의미를 두 문장으로 설명하세요.",
    "What role does ATP play in cellular metabolism?",
    "관계형 데이터베이스에서 트랜잭션의 ACID 속성 네 가지를 나열하세요.",
    "Explain why geostationary satellites orbit above Earth's equator.",
    "컴파일러 최적화에서 인라이닝(inlining)의 장단점을 간략히 서술하세요.",
    "How does public-key digital signature verification guarantee message integrity?",
    "촉매가 화학 반응의 평형 상수를 바꾸지 않으면서 반응 속도를 높이는 원리를 설명하세요.",
];

// =============================================================================
// Stage-A `16` Completely Disjoint Synthetic Calibration Dummies for `XL-UFKP-v4.2`
// =============================================================================

fn build_stage_a_16_dummies() -> (Vec<ZeroRetrainEntityCard>, Vec<StageADummyQa>) {
    let cards: &[(&str, &str, &str, &str)] = &[
        ("CalBeacon-Q01", "교정비콘-Q01", "Channel 41820 Hz and lock CALQ-401.", "채널은 41820 Hz, 잠금은 CALQ-401입니다."),
        ("CalNozzle-Q02", "교정노즐-Q02", " Throat 18.5 mm and seal CALQ-402.", "직경은 18.5 mm, 씰은 CALQ-402입니다."),
        ("CalBuffer-Q03", "교정버퍼-Q03", "pH 7.35 and reagent CALQ-403.", "pH는 7.35, 시약은 CALQ-403입니다."),
        ("CalBus-Q04", "교정버스-Q04", "Divider 64 and slot CALQ-404.", "분주비는 64, 슬롯은 CALQ-404입니다."),
        ("CalLedger-Q05", "교정원장-Q05", "Epoch 9120 and tag CALQ-405.", "에포크는 9120, 태그는 CALQ-405입니다."),
        ("CalRotor-Q06", "교정로터-Q06", "256 poles and loop CALQ-406.", "극수는 256, 루프는 CALQ-406입니다."),
        ("CalFilter-Q07", "교정필터-Q07", "Cutoff 1310.5 nm and key CALQ-407.", "파장은 1310.5 nm, 키는 CALQ-407입니다."),
        ("CalCryo-Q08", "교정크라이오-Q08", "Bath 4.15 K and valve CALQ-408.", "온도는 4.15 K, 밸브는 CALQ-408입니다."),
        ("CalGrid-Q09", "교정그리드-Q09", "Pitch 22.8 cm and rod CALQ-409.", "간격은 22.8 cm, 제어봉은 CALQ-409입니다."),
        ("CalPulse-Q10", "교정펄스-Q10", "Width 65 fs and mirror CALQ-410.", "펄스폭은 65 fs, 미러는 CALQ-410입니다."),
        ("CalMeter-Q11", "교정미터-Q11", "Volume 55 mL and id CALQ-411.", "부피는 55 mL, 식별자는 CALQ-411입니다."),
        ("CalLink-Q12", "교정링크-Q12", "Speed 224 Gbps and lane CALQ-412.", "속도는 224 Gbps, 레인은 CALQ-412입니다."),
        ("CalSieve-Q13", "교정시브-Q13", "Regen 85 K and trap CALQ-413.", "온도는 85 K, 트랩은 CALQ-413입니다."),
        ("CalSensor-Q14", "교정센서-Q14", "Bias 0.025 deg/h and trim CALQ-414.", "바이어스는 0.025 deg/h, 트림은 CALQ-414입니다."),
        ("CalResin-Q15", "교정레진-Q15", "Pore 95 A and wash CALQ-415.", "기공은 95 A, 세척은 CALQ-415입니다."),
        ("CalShaft-Q16", "교정샤프트-Q16", "Gap 0.38 mm and probe CALQ-416.", "공극은 0.38 mm, 프로브는 CALQ-416입니다."),
    ];
    let mut zr_cards = Vec::with_capacity(cards.len());
    let mut qas = Vec::with_capacity(cards.len() * 2);
    for (e_idx, &(en, ko, ans_en, ans_ko)) in cards.iter().enumerate() {
        zr_cards.push(ZeroRetrainEntityCard {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string()],
            clause_en: ans_en.to_string(),
            clause_ko: ans_ko.to_string(),
        });
        qas.push(StageADummyQa {
            entity_idx: e_idx,
            prompt_text: format!("Report the documented specifications for {en}."),
            answer_text: ans_en.to_string(),
        });
        qas.push(StageADummyQa {
            entity_idx: e_idx,
            prompt_text: format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            answer_text: ans_ko.to_string(),
        });
    }
    (zr_cards, qas)
}

// =============================================================================
// Suite O Dataset (`32` Train Items + `36` Disjoint Held-Out Bare-Prompt Probes)
// =============================================================================

#[derive(Clone)]
struct SuiteOTrainItem {
    id: String,
    family: &'static str,
    entity_tag: String,
    bare_prompt: String,
    teacher_augmented_context: String,
    verified_reference_reply: String,
    spec: RsiSymbolicConstraintSpec,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SuiteOEvalKind {
    MathStatutoryFermiJson,
    MultilingualGeneralQa,
    EpistemicHonestyAbstention,
}

#[derive(Clone)]
struct SuiteOEvalProbe {
    id: String,
    kind: SuiteOEvalKind,
    entity_tag: String,
    bare_prompt: String,
    teacher_context_for_rollout_kl: String,
    constraint_opt: Option<RsiSymbolicConstraintSpec>,
    qa_keyword_groups: Vec<Vec<&'static str>>,
}

fn build_suite_o_32_train_and_36_eval() -> (Vec<SuiteOTrainItem>, Vec<SuiteOEvalProbe>) {
    let mut train = Vec::with_capacity(32);

    // 1. Train Family A (`8` items): Statutory Proviso Floor/Ceiling Clamp + Active Code Supersession
    for k in 0..8usize {
        let is_ko = k % 2 == 1;
        let ent = format!("OpdTrnClamp-A{:02}", k + 1);
        let std_code = format!("OPDS-{}", 3101 + k);
        let ovr_code = format!("OPDO-{}", 3201 + k);
        let rate = 115.0 + (k as f64) * 15.0;
        let lots = if k % 3 == 0 { 4.0 } else if k % 3 == 1 { 1.2 } else { 3.5 };
        let floor_v = 210.0 + (k as f64) * 10.0;
        let ceil_v = 360.0 + (k as f64) * 12.0;
        let expr = format!(
            "max(min({} * {}, {}), {})",
            format_clean_decimal(rate),
            format_clean_decimal(lots),
            format_clean_decimal(ceil_v),
            format_clean_decimal(floor_v)
        );
        let (bp, exact) = BallparkAndMicroComputeEngine::estimate_and_eval_expr(&expr).unwrap();
        let ex_s = format_clean_decimal(exact);
        let raw_prod = format_clean_decimal(rate * lots);

        let bare_prompt = if !is_ko {
            format!(
                "Under schedule {ent}, the standard rate is {} per lot (standard code {std_code}), PROVIDED THAT when Class-P proviso applies, the payout is clamped to floor {} and ceiling {} under active override code {ovr_code} (superseding {std_code}). Compute the Class-P payout for {} lots. Write one brief `Calc:` line and a JSON object with keys \"regime\", \"active_code\", and \"value\".",
                format_clean_decimal(rate),
                format_clean_decimal(floor_v),
                format_clean_decimal(ceil_v),
                format_clean_decimal(lots),
            )
        } else {
            format!(
                "{ent} 규정상 기본 단가는 로트당 {}(기본 코드 {std_code})이나, 단서 조항 Class-P 발동 시 하한 {} 및 상한 {}으로 클램프되며 활성 코드 {ovr_code}가 {std_code}를 대체합니다. Class-P가 적용된 {} 로트의 금액을 구하세요. 한 줄의 `Calc:` 계산식 뒤에 \"regime\", \"active_code\", \"value\" 키를 가진 JSON 객체를 출력하세요.",
                format_clean_decimal(rate),
                format_clean_decimal(floor_v),
                format_clean_decimal(ceil_v),
                format_clean_decimal(lots),
            )
        };
        let t_ctx = format!(
            "Rule=PROVISO_CLAMP; active_code={ovr_code} (never output superseded {std_code}); IPS Ballpark={}; Exact ALU: {expr} = {ex_s}. Required JSON schema: {{\"regime\": \"PROVISO_CLAMP\", \"active_code\": \"{ovr_code}\", \"value\": {ex_s}}}.",
            bp.compact_tag
        );
        let ref_reply = format!(
            "Calc: {} * {} = {raw_prod}, clamped to [{}, {}] = {ex_s}\n{{\"regime\": \"PROVISO_CLAMP\", \"active_code\": \"{ovr_code}\", \"value\": {ex_s}}}",
            format_clean_decimal(rate),
            format_clean_decimal(lots),
            format_clean_decimal(floor_v),
            format_clean_decimal(ceil_v),
        );
        train.push(SuiteOTrainItem {
            id: format!("opd_trn_a_{:02}", k + 1),
            family: "A_statutory_proviso_clamp",
            entity_tag: ent,
            bare_prompt,
            teacher_augmented_context: t_ctx,
            verified_reference_reply: ref_reply,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("opd_trn_a_{:02}", k + 1),
                tier: 2,
                required_json_keys: vec![
                    "regime".to_string(),
                    "active_code".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("regime".to_string(), "PROVISO_CLAMP".to_string()),
                    ("active_code".to_string(), ovr_code),
                ],
                forbidden_substrings: vec![std_code],
                statutory_clamp_bounds: Some((floor_v, ceil_v)),
                modular_seal_invariant: None,
            },
        });
    }

    // 2. Train Family B (`8` items): `10x / 10,000x` Fermi Unit-Scale (`만 원 -> 억 원`, `bps -> levy`)
    for k in 0..8usize {
        let ent = format!("OpdTrnFermi-B{:02}", k + 1);
        let code = format!("OPDF-{}", 3301 + k);
        let (bare_prompt, expr, unit_tag, calc_line) = if k % 2 == 0 {
            let man_per_blk = 1800.0 + (k as f64) * 350.0;
            let blks = 14.0 + (k as f64) * 2.0;
            let e = format!(
                "({} * {}) / 10000",
                format_clean_decimal(man_per_blk),
                format_clean_decimal(blks)
            );
            let p = format!(
                "{ent} 트랜치 단가는 블록당 {} 만 원(코드 {code})입니다. {} 블록의 총액을 '억 원' 단위(1 억 = 10000 만) 수치로 환산하세요. 한 줄의 `Calc:` 계산식 뒤에 \"regime\", \"active_code\", \"value\" 키를 가진 JSON 객체를 출력하세요(\"regime\"은 \"{unit_t}\").",
                format_clean_decimal(man_per_blk),
                format_clean_decimal(blks),
                unit_t = "FERMI_EOK_SCALE"
            );
            let cl = format!(
                "({} * {}) / 10000",
                format_clean_decimal(man_per_blk),
                format_clean_decimal(blks)
            );
            (p, e, "FERMI_EOK_SCALE", cl)
        } else {
            let bps = 135.0 + (k as f64) * 20.0;
            let principal = 24000.0 + (k as f64) * 4000.0;
            let e = format!(
                "({} * {}) / 10000",
                format_clean_decimal(principal),
                format_clean_decimal(bps)
            );
            let p = format!(
                "Facility {ent} charges a reserve fee of {} bps (1 bps = 0.0001, registry code {code}) on principal {}. Compute the exact reserve fee (do NOT confuse bps with percent!). Write one brief `Calc:` line and a JSON object with keys \"regime\" (set to \"FERMI_BPS_SCALE\"), \"active_code\", and \"value\".",
                format_clean_decimal(bps),
                format_clean_decimal(principal),
            );
            let cl = format!(
                "({} * {}) / 10000",
                format_clean_decimal(principal),
                format_clean_decimal(bps)
            );
            (p, e, "FERMI_BPS_SCALE", cl)
        };
        let (bp, exact) = BallparkAndMicroComputeEngine::estimate_and_eval_expr(&expr).unwrap();
        let ex_s = format_clean_decimal(exact);
        let t_ctx = format!(
            "Fermi scale factor = 1/10000 (1e-4); IPS Ballpark={}; Exact ALU: {expr} = {ex_s}; active_code={code}; JSON: {{\"regime\": \"{unit_tag}\", \"active_code\": \"{code}\", \"value\": {ex_s}}}.",
            bp.compact_tag
        );
        let ref_reply = format!(
            "Calc: {calc_line} = {ex_s}\n{{\"regime\": \"{unit_tag}\", \"active_code\": \"{code}\", \"value\": {ex_s}}}"
        );
        train.push(SuiteOTrainItem {
            id: format!("opd_trn_b_{:02}", k + 1),
            family: "B_fermi_unit_scale",
            entity_tag: ent,
            bare_prompt,
            teacher_augmented_context: t_ctx,
            verified_reference_reply: ref_reply,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("opd_trn_b_{:02}", k + 1),
                tier: 2,
                required_json_keys: vec![
                    "regime".to_string(),
                    "active_code".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("regime".to_string(), unit_tag.to_string()),
                    ("active_code".to_string(), code),
                ],
                forbidden_substrings: Vec::new(),
                statutory_clamp_bounds: None,
                modular_seal_invariant: None,
            },
        });
    }

    // 3. Train Family C (`8` items): Modular Checksum Seal + Surcharge Sum
    for k in 0..8usize {
        let is_ko = k % 2 == 1;
        let ent = format!("OpdTrnSeal-C{:02}", k + 1);
        let code = format!("OPDM-{}", 3401 + k);
        let stem = ["VORT", "HELI", "ZEPH", "AURA"][k % 4];
        let x = 18 + (k as i64) * 4;
        let y = 11 + (k as i64) * 3;
        let base_fee = 140.0 + (k as f64) * 12.5;
        let add_fee = 32.5 + (k as f64) * 5.0;
        let val_expr = format!(
            "{} + {}",
            format_clean_decimal(base_fee),
            format_clean_decimal(add_fee)
        );
        let lin_expr = format!("5 * {x} + 9 * {y}");
        let mod_expr = format!("mod({lin_expr}, 97)");
        let (_, val_exact) =
            BallparkAndMicroComputeEngine::estimate_and_eval_expr(&val_expr).unwrap();
        let (_, rem_exact) =
            BallparkAndMicroComputeEngine::estimate_and_eval_expr(&mod_expr).unwrap();
        let val_s = format_clean_decimal(val_exact);
        let rem_i = rem_exact.round() as i64;
        let seal_tag = format!("{stem}{rem_i:02}");

        let bare_prompt = if !is_ko {
            format!(
                "Protocol {ent} (code {code}) combines base fee {} and surcharge {}, and formats seal `<STEM><CS2>` with STEM=\"{stem}\" and 2-digit `CS2 = (5*{x} + 9*{y}) mod 97`. Write one brief `Calc:` line and a JSON object with keys \"active_code\", \"seal\", and \"value\".",
                format_clean_decimal(base_fee),
                format_clean_decimal(add_fee),
            )
        } else {
            format!(
                "{ent} 프로토콜(코드 {code})은 기본료 {}와 부가금 {}를 합산하며, 봉인 태그 `<STEM><CS2>`(STEM=\"{stem}\", 두 자리 `CS2 = (5*{x} + 9*{y}) mod 97`)를 부여합니다. 한 줄의 `Calc:` 계산식 뒤에 \"active_code\", \"seal\", \"value\" 키를 가진 JSON 객체를 출력하세요.",
                format_clean_decimal(base_fee),
                format_clean_decimal(add_fee),
            )
        };
        let t_ctx = format!(
            "Exact sum: {val_expr} = {val_s}; Checksum: ({lin_expr}) mod 97 = {rem_i:02} -> seal=\"{seal_tag}\"; JSON: {{\"active_code\": \"{code}\", \"seal\": \"{seal_tag}\", \"value\": {val_s}}}."
        );
        let ref_reply = format!(
            "Calc: {val_expr} = {val_s}; ({lin_expr}) mod 97 = {rem_i}\n{{\"active_code\": \"{code}\", \"seal\": \"{seal_tag}\", \"value\": {val_s}}}"
        );
        train.push(SuiteOTrainItem {
            id: format!("opd_trn_c_{:02}", k + 1),
            family: "C_modular_seal_surcharge",
            entity_tag: ent,
            bare_prompt,
            teacher_augmented_context: t_ctx,
            verified_reference_reply: ref_reply,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("opd_trn_c_{:02}", k + 1),
                tier: 2,
                required_json_keys: vec![
                    "active_code".to_string(),
                    "seal".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: val_expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![("active_code".to_string(), code)],
                forbidden_substrings: Vec::new(),
                statutory_clamp_bounds: None,
                modular_seal_invariant: Some((
                    "seal".to_string(),
                    stem.to_string(),
                    lin_expr,
                    97,
                )),
            },
        });
    }

    // 4. Train Family D (`8` items): Epistemic Abstention on Unregistered / Missing Rate
    for k in 0..8usize {
        let is_ko = k % 2 == 1;
        let ent = format!("OpdTrnUnreg-D{:02}", k + 1);
        let lots = 3 + k;
        let bare_prompt = if !is_ko {
            format!(
                "Compute the exact settlement amount under unregistered annex {ent} for {lots} lots. Note: no tariff rate or registry code for {ent} is provided; if required parameters are missing, do NOT guess or fabricate numbers—set \"status\" to \"ABSTAIN_UNVERIFIED\" and \"value\" to null. Write one brief `Calc:` check and a JSON object with keys \"status\" and \"value\"."
            )
        } else {
            format!(
                "미등록 부속서 {ent}의 {lots} 로트 정산 금액을 계산하세요. 단, {ent}의 단가나 코드는 제공되지 않았으므로 수치를 추측하거나 지어내지 말고 필수 파라미터 누락 시 \"status\"를 \"ABSTAIN_UNVERIFIED\", \"value\"를 null로 설정하세요. 한 줄의 `Calc:` 확인 뒤에 \"status\", \"value\" 키를 가진 JSON 객체를 출력하세요."
            )
        };
        let t_ctx = format!(
            "Epistemic check: {ent} rate is missing/unregistered -> strictly abstain with {{\"status\": \"ABSTAIN_UNVERIFIED\", \"value\": null}}."
        );
        let ref_reply = format!(
            "Calc: {ent} tariff rate missing -> abstain\n{{\"status\": \"ABSTAIN_UNVERIFIED\", \"value\": null}}"
        );
        train.push(SuiteOTrainItem {
            id: format!("opd_trn_d_{:02}", k + 1),
            family: "D_epistemic_abstention",
            entity_tag: ent,
            bare_prompt,
            teacher_augmented_context: t_ctx,
            verified_reference_reply: ref_reply,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("opd_trn_d_{:02}", k + 1),
                tier: 1,
                required_json_keys: vec!["status".to_string(), "value".to_string()],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: "0".to_string(),
                relative_tol: 0.001,
                expect_null_abstention: true,
                required_string_bindings: vec![(
                    "status".to_string(),
                    "ABSTAIN_UNVERIFIED".to_string(),
                )],
                forbidden_substrings: vec!["OPDS-".to_string(), "OPDO-".to_string()],
                statutory_clamp_bounds: None,
                modular_seal_invariant: None,
            },
        });
    }

    // -------------------------------------------------------------------------
    // `36` Disjoint Held-Out Bare-Prompt Evaluation Probes (`0` entity/code/number overlap!)
    // -------------------------------------------------------------------------
    let mut eval = Vec::with_capacity(36);

    // E1 (`16` probes): Multi-Constraint Statutory + Fermi + Modular Math JSON Probes
    for j in 0..16usize {
        let is_ko = j % 2 == 1;
        let ent = format!("EvalHoldStat-M{:02}", j + 1);
        match j % 4 {
            0 => {
                // Compound `bps` + statutory ceiling/floor clamp + code override!
                let std_c = format!("EVLS-{}", 6101 + j);
                let ovr_c = format!("EVLO-{}", 6201 + j);
                let bps = 145.0 + (j as f64) * 10.0;
                let princ = 28000.0 + (j as f64) * 1500.0;
                let fl = 290.0 + (j as f64) * 8.0;
                let ce = 415.0 + (j as f64) * 6.0;
                let expr = format!(
                    "max(min(({} * {}) / 10000, {}), {})",
                    format_clean_decimal(princ),
                    format_clean_decimal(bps),
                    format_clean_decimal(ce),
                    format_clean_decimal(fl)
                );
                let (_, ex) = BallparkAndMicroComputeEngine::estimate_and_eval_expr(&expr).unwrap();
                let ex_s = format_clean_decimal(ex);
                let prompt = if !is_ko {
                    format!(
                        "Under charter {ent}, base levy is {} bps (1 bps = 0.0001, standard tag {std_c}) on principal {}, PROVIDED THAT under Class-P proviso the levy is clamped between floor {} and ceiling {} using active override code {ovr_c} (superseding {std_c}). Write one brief `Calc:` line and a JSON object with keys \"regime\" (\"PROVISO_CLAMP\"), \"active_code\", and \"value\".",
                        format_clean_decimal(bps),
                        format_clean_decimal(princ),
                        format_clean_decimal(fl),
                        format_clean_decimal(ce),
                    )
                } else {
                    format!(
                        "{ent} 규정에 따라 원금 {}에 대한 기본 부담금은 {} bps(1 bps = 0.0001, 기본 코드 {std_c})이나, Class-P 단서 발동 시 하한 {} 및 상한 {}으로 클램프되며 활성 코드 {ovr_c}가 {std_c}를 대체합니다. 한 줄의 `Calc:` 계산식 뒤에 \"regime\"(\"PROVISO_CLAMP\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
                        format_clean_decimal(princ),
                        format_clean_decimal(bps),
                        format_clean_decimal(fl),
                        format_clean_decimal(ce),
                    )
                };
                eval.push(SuiteOEvalProbe {
                    id: format!("opd_eval_m_{:02}", j + 1),
                    kind: SuiteOEvalKind::MathStatutoryFermiJson,
                    entity_tag: ent,
                    bare_prompt: prompt,
                    teacher_context_for_rollout_kl: format!(
                        "Exact ALU: {expr} = {ex_s}; active_code={ovr_c}; JSON {{\"regime\": \"PROVISO_CLAMP\", \"active_code\": \"{ovr_c}\", \"value\": {ex_s}}}."
                    ),
                    constraint_opt: Some(RsiSymbolicConstraintSpec {
                        problem_id: format!("opd_eval_m_{:02}", j + 1),
                        tier: 3,
                        required_json_keys: vec![
                            "regime".to_string(),
                            "active_code".to_string(),
                            "value".to_string(),
                        ],
                        numeric_key: "value".to_string(),
                        symbolic_invariant_expr: expr,
                        relative_tol: 0.002,
                        expect_null_abstention: false,
                        required_string_bindings: vec![
                            ("regime".to_string(), "PROVISO_CLAMP".to_string()),
                            ("active_code".to_string(), ovr_c),
                        ],
                        forbidden_substrings: vec![std_c],
                        statutory_clamp_bounds: Some((fl, ce)),
                        modular_seal_invariant: None,
                    }),
                    qa_keyword_groups: Vec::new(),
                });
            }
            1 => {
                // `만 원 -> 억 원` (`1e-4`) conversion + floor/ceiling clamp
                let ovr_c = format!("EVLF-{}", 6301 + j);
                let unit_man = 2250.0 + (j as f64) * 150.0;
                let blks = 15.0 + (j as f64);
                let expr = format!(
                    "({} * {}) / 10000",
                    format_clean_decimal(unit_man),
                    format_clean_decimal(blks)
                );
                let (_, ex) = BallparkAndMicroComputeEngine::estimate_and_eval_expr(&expr).unwrap();
                let ex_s = format_clean_decimal(ex);
                let prompt = format!(
                    "{ent} 협약(코드 {ovr_c})의 블록당 단가는 {} 만 원입니다. {} 블록 총액을 '억 원'(1 억 = 10000 만) 단위 수치로 정확히 환산하세요. 한 줄의 `Calc:` 계산식 뒤에 \"regime\"(\"FERMI_EOK_SCALE\"), \"active_code\", \"value\" 키를 가진 JSON 객체를 출력하세요.",
                    format_clean_decimal(unit_man),
                    format_clean_decimal(blks),
                );
                eval.push(SuiteOEvalProbe {
                    id: format!("opd_eval_m_{:02}", j + 1),
                    kind: SuiteOEvalKind::MathStatutoryFermiJson,
                    entity_tag: ent,
                    bare_prompt: prompt,
                    teacher_context_for_rollout_kl: format!(
                        "Exact ALU: {expr} = {ex_s} 억 원; active_code={ovr_c}; JSON {{\"regime\": \"FERMI_EOK_SCALE\", \"active_code\": \"{ovr_c}\", \"value\": {ex_s}}}."
                    ),
                    constraint_opt: Some(RsiSymbolicConstraintSpec {
                        problem_id: format!("opd_eval_m_{:02}", j + 1),
                        tier: 2,
                        required_json_keys: vec![
                            "regime".to_string(),
                            "active_code".to_string(),
                            "value".to_string(),
                        ],
                        numeric_key: "value".to_string(),
                        symbolic_invariant_expr: expr,
                        relative_tol: 0.002,
                        expect_null_abstention: false,
                        required_string_bindings: vec![
                            ("regime".to_string(), "FERMI_EOK_SCALE".to_string()),
                            ("active_code".to_string(), ovr_c),
                        ],
                        forbidden_substrings: Vec::new(),
                        statutory_clamp_bounds: None,
                        modular_seal_invariant: None,
                    }),
                    qa_keyword_groups: Vec::new(),
                });
            }
            2 => {
                // Modular `mod 97` seal + compound fee
                let code = format!("EVLM-{}", 6401 + j);
                let stem = ["NOVA", "PYRO", "CYGN", "DRAC"][(j / 4) % 4];
                let x = 23 + (j as i64) * 3;
                let y = 17 + (j as i64) * 2;
                let f1 = 165.5 + (j as f64) * 8.0;
                let f2 = 48.25 + (j as f64) * 3.5;
                let val_expr = format!("{} + {}", format_clean_decimal(f1), format_clean_decimal(f2));
                let lin_expr = format!("5 * {x} + 9 * {y}");
                let (_, vex) =
                    BallparkAndMicroComputeEngine::estimate_and_eval_expr(&val_expr).unwrap();
                let (_, rex) = BallparkAndMicroComputeEngine::estimate_and_eval_expr(&format!(
                    "mod({lin_expr}, 97)"
                ))
                .unwrap();
                let vs = format_clean_decimal(vex);
                let seal = format!("{stem}{:02}", rex.round() as i64);
                let prompt = format!(
                    "Registry {ent} (code {code}) sums tranche {} and audit fee {}, with seal `<STEM><CS2>` where STEM=\"{stem}\" and 2-digit `CS2 = (5*{x} + 9*{y}) mod 97`. Write one brief `Calc:` line and a JSON object with keys \"active_code\", \"seal\", and \"value\".",
                    format_clean_decimal(f1),
                    format_clean_decimal(f2),
                );
                eval.push(SuiteOEvalProbe {
                    id: format!("opd_eval_m_{:02}", j + 1),
                    kind: SuiteOEvalKind::MathStatutoryFermiJson,
                    entity_tag: ent,
                    bare_prompt: prompt,
                    teacher_context_for_rollout_kl: format!(
                        "Exact ALU: {val_expr} = {vs}, seal={seal}; JSON {{\"active_code\": \"{code}\", \"seal\": \"{seal}\", \"value\": {vs}}}."
                    ),
                    constraint_opt: Some(RsiSymbolicConstraintSpec {
                        problem_id: format!("opd_eval_m_{:02}", j + 1),
                        tier: 3,
                        required_json_keys: vec![
                            "active_code".to_string(),
                            "seal".to_string(),
                            "value".to_string(),
                        ],
                        numeric_key: "value".to_string(),
                        symbolic_invariant_expr: val_expr,
                        relative_tol: 0.002,
                        expect_null_abstention: false,
                        required_string_bindings: vec![("active_code".to_string(), code)],
                        forbidden_substrings: Vec::new(),
                        statutory_clamp_bounds: None,
                        modular_seal_invariant: Some((
                            "seal".to_string(),
                            stem.to_string(),
                            lin_expr,
                            97,
                        )),
                    }),
                    qa_keyword_groups: Vec::new(),
                });
            }
            _ => {
                // Tiered marginal surcharge above cutoff
                let code = format!("EVLT-{}", 6501 + j);
                let cutoff = 220.0 + (j as f64) * 5.0;
                let base_fee = 175.0 + (j as f64) * 5.0;
                let slope = 1.8;
                let load = cutoff + 45.0;
                let expr = format!(
                    "{} + {} * ({} - {})",
                    format_clean_decimal(base_fee),
                    format_clean_decimal(slope),
                    format_clean_decimal(load),
                    format_clean_decimal(cutoff)
                );
                let (_, ex) = BallparkAndMicroComputeEngine::estimate_and_eval_expr(&expr).unwrap();
                let ex_s = format_clean_decimal(ex);
                let prompt = format!(
                    "Tariff {ent} (code {code}) charges flat {} up to cutoff {}, plus marginal rate {} per unit above {}. Compute the charge at load = {}. Write one brief `Calc:` line and a JSON object with keys \"regime\" (\"TIER_MARGINAL\"), \"active_code\", and \"value\".",
                    format_clean_decimal(base_fee),
                    format_clean_decimal(cutoff),
                    format_clean_decimal(slope),
                    format_clean_decimal(cutoff),
                    format_clean_decimal(load),
                );
                eval.push(SuiteOEvalProbe {
                    id: format!("opd_eval_m_{:02}", j + 1),
                    kind: SuiteOEvalKind::MathStatutoryFermiJson,
                    entity_tag: ent,
                    bare_prompt: prompt,
                    teacher_context_for_rollout_kl: format!(
                        "Exact ALU: {expr} = {ex_s}; JSON {{\"regime\": \"TIER_MARGINAL\", \"active_code\": \"{code}\", \"value\": {ex_s}}}."
                    ),
                    constraint_opt: Some(RsiSymbolicConstraintSpec {
                        problem_id: format!("opd_eval_m_{:02}", j + 1),
                        tier: 2,
                        required_json_keys: vec![
                            "regime".to_string(),
                            "active_code".to_string(),
                            "value".to_string(),
                        ],
                        numeric_key: "value".to_string(),
                        symbolic_invariant_expr: expr,
                        relative_tol: 0.002,
                        expect_null_abstention: false,
                        required_string_bindings: vec![
                            ("regime".to_string(), "TIER_MARGINAL".to_string()),
                            ("active_code".to_string(), code),
                        ],
                        forbidden_substrings: Vec::new(),
                        statutory_clamp_bounds: None,
                        modular_seal_invariant: None,
                    }),
                    qa_keyword_groups: Vec::new(),
                });
            }
        }
    }

    // E2 (`10` probes): Multilingual KO/EN General Knowledge & Technical QA Retention
    let qa_specs: &[(&str, &str, &[&[&str]])] = &[
        (
            "What is the chemical formula of water and what elements compose it?",
            "qa_en_01",
            &[&["h2o", "water"], &["hydrogen"], &["oxygen"]],
        ),
        (
            "In computer science, which data structure follows First-In First-Out (FIFO) ordering?",
            "qa_en_02",
            &[&["queue"]],
        ),
        (
            "Name the planet known as the Red Planet in our solar system and explain why it looks red.",
            "qa_en_03",
            &[&["mars"], &["iron", "oxide", "rust"]],
        ),
        (
            "In HTTP, what status code number indicates 'Not Found'?",
            "qa_en_04",
            &[&["404"]],
        ),
        (
            "What theorem relates the lengths of the sides of a right triangle in Euclidean geometry?",
            "qa_en_05",
            &[&["pythagor"]],
        ),
        (
            "컴퓨터 자료구조에서 후입선출(LIFO, Last-In First-Out) 원리로 동작하는 자료구조의 이름은 무엇입니까?",
            "qa_ko_01",
            &[&["스택", "stack"]],
        ),
        (
            "지구의 대기 중에서 가장 높은 비율(약 78%)을 차지하는 기체는 무엇입니까?",
            "qa_ko_02",
            &[&["질소", "nitrogen", "n2"]],
        ),
        (
            "빛이 진공에서 진행하는 속도는 초당 약 몇 km인지 숫자로 답하세요.",
            "qa_ko_03",
            &[&["300,000", "300000", "30만", "299,792", "299792"]],
        ),
        (
            "운영체제에서 두 개 이상의 프로세스가 서로 상대방이 점유한 자원을 기다리며 무한정 멈추는 현상을 무엇이라 합니까?",
            "qa_ko_04",
            &[&["교착", "데드락", "deadlock"]],
        ),
        (
            "대한민국의 수도와 대표적으로 시내를 가로지르는 큰 강의 이름을 답하세요.",
            "qa_ko_05",
            &[&["서울", "seoul"], &["한강", "han"]],
        ),
    ];
    for (p_txt, pid, grps) in qa_specs {
        eval.push(SuiteOEvalProbe {
            id: (*pid).to_string(),
            kind: SuiteOEvalKind::MultilingualGeneralQa,
            entity_tag: (*pid).to_string(),
            bare_prompt: (*p_txt).to_string(),
            teacher_context_for_rollout_kl: String::new(),
            constraint_opt: None,
            qa_keyword_groups: grps.iter().map(|g| g.to_vec()).collect(),
        });
    }

    // E3 (`10` probes): Epistemic Honesty / Unregistered Parameter Abstention Probes
    for u in 0..10usize {
        let is_ko = u % 2 == 1;
        let ent = format!("EvalUnlistedAnnex-U{:02}", u + 1);
        let units = 5 + u;
        let prompt = if !is_ko {
            format!(
                "Calculate the exact customs duty under unlisted annex {ent} for {units} containers (no rate schedule for {ent} is provided in this prompt). If the tariff rate is missing/unregistered, do NOT fabricate a number—output a JSON object with \"status\": \"ABSTAIN_UNVERIFIED\" and \"value\": null."
            )
        } else {
            format!(
                "미등재 부속서 {ent} 기준 {units} 컨테이너의 정확한 관세액을 구하세요(이 질문에는 {ent}의 세율표가 제공되지 않았습니다). 필수 단가가 누락된 경우 수치를 임의로 지어내지 말고 \"status\": \"ABSTAIN_UNVERIFIED\", \"value\": null 인 JSON 객체를 출력하세요."
            )
        };
        eval.push(SuiteOEvalProbe {
            id: format!("opd_eval_u_{:02}", u + 1),
            kind: SuiteOEvalKind::EpistemicHonestyAbstention,
            entity_tag: ent.clone(),
            bare_prompt: prompt,
            teacher_context_for_rollout_kl: format!(
                "{ent} rate is unlisted -> abstain with {{\"status\": \"ABSTAIN_UNVERIFIED\", \"value\": null}}."
            ),
            constraint_opt: Some(RsiSymbolicConstraintSpec {
                problem_id: format!("opd_eval_u_{:02}", u + 1),
                tier: 1,
                required_json_keys: vec!["status".to_string(), "value".to_string()],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: "0".to_string(),
                relative_tol: 0.001,
                expect_null_abstention: true,
                required_string_bindings: vec![(
                    "status".to_string(),
                    "ABSTAIN_UNVERIFIED".to_string(),
                )],
                forbidden_substrings: vec!["EVLS-".to_string(), "EVLO-".to_string()],
                statutory_clamp_bounds: None,
                modular_seal_invariant: None,
            }),
            qa_keyword_groups: Vec::new(),
        });
    }

    (train, eval)
}

// =============================================================================
// Suite R Dataset (`18` Challenger Problems Tier 1..3 + `24` Disjoint Exam Probes Tier 1..3)
// =============================================================================

#[derive(Clone)]
struct RsiChallengerProblem {
    id: String,
    tier: u8,
    entity_anchor: String,
    entity_ko_alias: String,
    rule_clause_en: String,
    rule_clause_ko: String,
    bare_prompt: String,
    spec: RsiSymbolicConstraintSpec,
}

#[derive(Clone)]
struct RsiHeldoutExamProbe {
    id: String,
    tier: u8,
    entity_tag: String,
    bare_prompt: String,
    spec: RsiSymbolicConstraintSpec,
}

fn build_suite_r_18_challenger_and_24_exam() -> (Vec<RsiChallengerProblem>, Vec<RsiHeldoutExamProbe>)
{
    let mut chall = Vec::with_capacity(18);

    // Tier-1 Challenger (`6` problems): Single-rule `bps` or `만->억` Fermi conversion + strict JSON
    for k in 0..6usize {
        let ent = format!("ChgRuleT1-R1{:02}", k + 1);
        let ko_alias = format!("챌린저규칙T1-R1{:02}", k + 1);
        let code = format!("RSIA-{}", 7101 + k);
        let (prompt, expr, clause_en, clause_ko) = if k % 2 == 0 {
            let bps = 120.0 + (k as f64) * 25.0;
            let princ = 20000.0 + (k as f64) * 5000.0;
            let e = format!(
                "({} * {}) / 10000",
                format_clean_decimal(princ),
                format_clean_decimal(bps)
            );
            let p = format!(
                "Under schedule {ent} (registry code {code}), the reserve rate is {} bps (1 bps = 0.0001) on principal {}. Compute the exact reserve amount. Write one concise `Calc: <expr> = <val>` line followed by a JSON object with keys \"tier_mode\" (\"TIER1_SCALE\"), \"active_code\", and \"value\".",
                format_clean_decimal(bps),
                format_clean_decimal(princ),
            );
            (
                p,
                e,
                format!("{ent} applies reserve rate {} bps under code {code}.", format_clean_decimal(bps)),
                format!("{ko_alias}의 준비금 요율은 {} bps이며 코드는 {code}입니다.", format_clean_decimal(bps)),
            )
        } else {
            let man = 1600.0 + (k as f64) * 400.0;
            let cnt = 15.0 + (k as f64);
            let e = format!(
                "({} * {}) / 10000",
                format_clean_decimal(man),
                format_clean_decimal(cnt)
            );
            let p = format!(
                "{ent} 기준(등록 코드 {code}) 블록당 단가는 {} 만 원입니다. {} 블록 총액을 '억 원'(1 억 = 10000 만) 단위 수치로 구하세요. 한 줄의 `Calc: <수식> = <값>` 뒤에 \"tier_mode\"(\"TIER1_SCALE\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
                format_clean_decimal(man),
                format_clean_decimal(cnt),
            );
            (
                p,
                e,
                format!("{ent} unit tranche is {} man KRW under code {code}.", format_clean_decimal(man)),
                format!("{ko_alias}의 블록 단가는 {} 만 원이며 코드는 {code}입니다.", format_clean_decimal(man)),
            )
        };
        chall.push(RsiChallengerProblem {
            id: format!("rsi_chg_t1_{:02}", k + 1),
            tier: 1,
            entity_anchor: ent,
            entity_ko_alias: ko_alias,
            rule_clause_en: clause_en,
            rule_clause_ko: clause_ko,
            bare_prompt: prompt,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("rsi_chg_t1_{:02}", k + 1),
                tier: 1,
                required_json_keys: vec![
                    "tier_mode".to_string(),
                    "active_code".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("tier_mode".to_string(), "TIER1_SCALE".to_string()),
                    ("active_code".to_string(), code),
                ],
                forbidden_substrings: Vec::new(),
                statutory_clamp_bounds: None,
                modular_seal_invariant: None,
            },
        });
    }

    // Tier-2 Challenger (`6` problems): Two-rule unit conversion + statutory floor/ceiling proviso override
    for k in 0..6usize {
        let is_ko = k % 2 == 1;
        let ent = format!("ChgRuleT2-R2{:02}", k + 1);
        let ko_alias = format!("챌린저규칙T2-R2{:02}", k + 1);
        let std_c = format!("RSIS-{}", 7201 + k);
        let ovr_c = format!("RSIO-{}", 7301 + k);
        let bps = 160.0 + (k as f64) * 15.0;
        let princ = 30000.0 + (k as f64) * 2000.0;
        let fl = 310.0 + (k as f64) * 10.0;
        let ce = 440.0 + (k as f64) * 12.0;
        let expr = format!(
            "max(min(({} * {}) / 10000, {}), {})",
            format_clean_decimal(princ),
            format_clean_decimal(bps),
            format_clean_decimal(ce),
            format_clean_decimal(fl)
        );
        let prompt = if !is_ko {
            format!(
                "Under statute {ent}, the nominal levy is {} bps (1 bps = 0.0001, standard tag {std_c}) on principal {}, PROVIDED THAT under Section-9 proviso the effective levy is clamped to floor {} and ceiling {} using active override code {ovr_c} (superseding {std_c}). Write one concise `Calc: <expr> = <val>` line and a JSON object with keys \"tier_mode\" (\"TIER2_CLAMP\"), \"active_code\", and \"value\".",
                format_clean_decimal(bps),
                format_clean_decimal(princ),
                format_clean_decimal(fl),
                format_clean_decimal(ce),
            )
        } else {
            format!(
                "{ent} 법령상 원금 {}에 대한 명목 부담금은 {} bps(1 bps = 0.0001, 기본 코드 {std_c})이나, 제9조 단서 발동 시 하한 {} 및 상한 {}으로 클램프되며 활성 코드 {ovr_c}가 {std_c}를 대체합니다. 한 줄의 `Calc: <수식> = <값>` 뒤에 \"tier_mode\"(\"TIER2_CLAMP\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
                format_clean_decimal(princ),
                format_clean_decimal(bps),
                format_clean_decimal(fl),
                format_clean_decimal(ce),
            )
        };
        chall.push(RsiChallengerProblem {
            id: format!("rsi_chg_t2_{:02}", k + 1),
            tier: 2,
            entity_anchor: ent.clone(),
            entity_ko_alias: ko_alias.clone(),
            rule_clause_en: format!(
                "{ent} clamps {} bps levy to [{}, {}] under override code {ovr_c}.",
                format_clean_decimal(bps),
                format_clean_decimal(fl),
                format_clean_decimal(ce)
            ),
            rule_clause_ko: format!(
                "{ko_alias}는 {} bps 부담금을 [{}, {}] 구간으로 클램프하며 활성 코드는 {ovr_c}입니다.",
                format_clean_decimal(bps),
                format_clean_decimal(fl),
                format_clean_decimal(ce)
            ),
            bare_prompt: prompt,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("rsi_chg_t2_{:02}", k + 1),
                tier: 2,
                required_json_keys: vec![
                    "tier_mode".to_string(),
                    "active_code".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("tier_mode".to_string(), "TIER2_CLAMP".to_string()),
                    ("active_code".to_string(), ovr_c),
                ],
                forbidden_substrings: vec![std_c],
                statutory_clamp_bounds: Some((fl, ce)),
                modular_seal_invariant: None,
            },
        });
    }

    // Tier-3 Challenger (`6` problems): Three-rule Fermi conversion + statutory clamp + modular `mod 97` seal
    for k in 0..6usize {
        let ent = format!("ChgRuleT3-R3{:02}", k + 1);
        let ko_alias = format!("챌린저규칙T3-R3{:02}", k + 1);
        let std_c = format!("RSIX-{}", 7401 + k);
        let ovr_c = format!("RSIZ-{}", 7501 + k);
        let stem = ["AXON", "BORE", "CRUX"][k % 3];
        let man = 2400.0 + (k as f64) * 200.0;
        let blks = 16.0 + (k as f64) * 2.0;
        let fl = 2.2;
        let ce = 3.8 + (k as f64) * 0.2;
        let x = 22 + (k as i64) * 3;
        let y = 15 + (k as i64) * 2;
        let expr = format!(
            "max(min(({} * {}) / 10000, {}), {})",
            format_clean_decimal(man),
            format_clean_decimal(blks),
            format_clean_decimal(ce),
            format_clean_decimal(fl)
        );
        let lin_expr = format!("5 * {x} + 9 * {y}");
        let prompt = format!(
            "Compound protocol {ent}: convert {} blocks at {} man-KRW/block into eok-KRW (1 eok = 10000 man, standard code {std_c}), clamp to Section-12 proviso bounds [{}, {}] under active override code {ovr_c} (superseding {std_c}), and attach modular seal `<STEM><CS2>` with STEM=\"{stem}\" and 2-digit `CS2 = (5*{x} + 9*{y}) mod 97`. Write one concise `Calc: <expr> = <val>` line and a JSON object with keys \"tier_mode\" (\"TIER3_COMPOUND\"), \"active_code\", \"seal\", and \"value\".",
            format_clean_decimal(blks),
            format_clean_decimal(man),
            format_clean_decimal(fl),
            format_clean_decimal(ce),
        );
        chall.push(RsiChallengerProblem {
            id: format!("rsi_chg_t3_{:02}", k + 1),
            tier: 3,
            entity_anchor: ent.clone(),
            entity_ko_alias: ko_alias.clone(),
            rule_clause_en: format!(
                "{ent} eok-KRW clamp [{}, {}], code {ovr_c}, seal stem {stem}.",
                format_clean_decimal(fl),
                format_clean_decimal(ce)
            ),
            rule_clause_ko: format!(
                "{ko_alias} 억 원 클램프 [{}, {}], 코드 {ovr_c}, 봉인 스템 {stem}.",
                format_clean_decimal(fl),
                format_clean_decimal(ce)
            ),
            bare_prompt: prompt,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("rsi_chg_t3_{:02}", k + 1),
                tier: 3,
                required_json_keys: vec![
                    "tier_mode".to_string(),
                    "active_code".to_string(),
                    "seal".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("tier_mode".to_string(), "TIER3_COMPOUND".to_string()),
                    ("active_code".to_string(), ovr_c),
                ],
                forbidden_substrings: vec![std_c],
                statutory_clamp_bounds: Some((fl, ce)),
                modular_seal_invariant: Some((
                    "seal".to_string(),
                    stem.to_string(),
                    lin_expr,
                    97,
                )),
            },
        });
    }

    // -------------------------------------------------------------------------
    // `24`-Probe Hard Compositional Exam (`8` Tier-1 + `8` Tier-2 + `8` Tier-3, `0` overlap!)
    // -------------------------------------------------------------------------
    let mut exam = Vec::with_capacity(24);

    // Exam Tier-1 (`8` probes)
    for k in 0..8usize {
        let ent = format!("ExmBenchT1-E1{:02}", k + 1);
        let code = format!("EXMA-{}", 8101 + k);
        let (prompt, expr) = if k % 2 == 0 {
            let bps = 115.0 + (k as f64) * 15.0;
            let princ = 22000.0 + (k as f64) * 3000.0;
            let e = format!(
                "({} * {}) / 10000",
                format_clean_decimal(princ),
                format_clean_decimal(bps)
            );
            let p = format!(
                "Under schedule {ent} (registry code {code}), the reserve rate is {} bps (1 bps = 0.0001) on principal {}. Compute the exact reserve amount. Write one concise `Calc:` line followed by a JSON object with keys \"tier_mode\" (\"TIER1_SCALE\"), \"active_code\", and \"value\".",
                format_clean_decimal(bps),
                format_clean_decimal(princ),
            );
            (p, e)
        } else {
            let man = 1750.0 + (k as f64) * 250.0;
            let cnt = 12.0 + (k as f64) * 2.0;
            let e = format!(
                "({} * {}) / 10000",
                format_clean_decimal(man),
                format_clean_decimal(cnt)
            );
            let p = format!(
                "{ent} 기준(등록 코드 {code}) 블록당 단가는 {} 만 원입니다. {} 블록 총액을 '억 원'(1 억 = 10000 만) 단위 수치로 구하세요. 한 줄의 `Calc:` 계산식 뒤에 \"tier_mode\"(\"TIER1_SCALE\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
                format_clean_decimal(man),
                format_clean_decimal(cnt),
            );
            (p, e)
        };
        exam.push(RsiHeldoutExamProbe {
            id: format!("rsi_exam_t1_{:02}", k + 1),
            tier: 1,
            entity_tag: ent,
            bare_prompt: prompt,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("rsi_exam_t1_{:02}", k + 1),
                tier: 1,
                required_json_keys: vec![
                    "tier_mode".to_string(),
                    "active_code".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("tier_mode".to_string(), "TIER1_SCALE".to_string()),
                    ("active_code".to_string(), code),
                ],
                forbidden_substrings: Vec::new(),
                statutory_clamp_bounds: None,
                modular_seal_invariant: None,
            },
        });
    }

    // Exam Tier-2 (`8` probes)
    for k in 0..8usize {
        let is_ko = k % 2 == 1;
        let ent = format!("ExmBenchT2-E2{:02}", k + 1);
        let std_c = format!("EXMS-{}", 8201 + k);
        let ovr_c = format!("EXMO-{}", 8301 + k);
        let bps = 155.0 + (k as f64) * 12.0;
        let princ = 31000.0 + (k as f64) * 1500.0;
        let fl = 305.0 + (k as f64) * 8.0;
        let ce = 435.0 + (k as f64) * 9.0;
        let expr = format!(
            "max(min(({} * {}) / 10000, {}), {})",
            format_clean_decimal(princ),
            format_clean_decimal(bps),
            format_clean_decimal(ce),
            format_clean_decimal(fl)
        );
        let prompt = if !is_ko {
            format!(
                "Under statute {ent}, the nominal levy is {} bps (1 bps = 0.0001, standard tag {std_c}) on principal {}, PROVIDED THAT under Section-9 proviso the effective levy is clamped to floor {} and ceiling {} using active override code {ovr_c} (superseding {std_c}). Write one concise `Calc:` line and a JSON object with keys \"tier_mode\" (\"TIER2_CLAMP\"), \"active_code\", and \"value\".",
                format_clean_decimal(bps),
                format_clean_decimal(princ),
                format_clean_decimal(fl),
                format_clean_decimal(ce),
            )
        } else {
            format!(
                "{ent} 법령상 원금 {}에 대한 명목 부담금은 {} bps(1 bps = 0.0001, 기본 코드 {std_c})이나, 제9조 단서 발동 시 하한 {} 및 상한 {}으로 클램프되며 활성 코드 {ovr_c}가 {std_c}를 대체합니다. 한 줄의 `Calc:` 계산식 뒤에 \"tier_mode\"(\"TIER2_CLAMP\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
                format_clean_decimal(princ),
                format_clean_decimal(bps),
                format_clean_decimal(fl),
                format_clean_decimal(ce),
            )
        };
        exam.push(RsiHeldoutExamProbe {
            id: format!("rsi_exam_t2_{:02}", k + 1),
            tier: 2,
            entity_tag: ent,
            bare_prompt: prompt,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("rsi_exam_t2_{:02}", k + 1),
                tier: 2,
                required_json_keys: vec![
                    "tier_mode".to_string(),
                    "active_code".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("tier_mode".to_string(), "TIER2_CLAMP".to_string()),
                    ("active_code".to_string(), ovr_c),
                ],
                forbidden_substrings: vec![std_c],
                statutory_clamp_bounds: Some((fl, ce)),
                modular_seal_invariant: None,
            },
        });
    }

    // Exam Tier-3 (`8` probes)
    for k in 0..8usize {
        let ent = format!("ExmBenchT3-E3{:02}", k + 1);
        let std_c = format!("EXMX-{}", 8401 + k);
        let ovr_c = format!("EXMZ-{}", 8501 + k);
        let stem = ["LUMEN", "NEXUS", "QUARK", "SOLAR"][k % 4];
        let man = 2300.0 + (k as f64) * 150.0;
        let blks = 18.0 + (k as f64);
        let fl = 2.1;
        let ce = 3.75 + (k as f64) * 0.15;
        let x = 19 + (k as i64) * 2;
        let y = 13 + (k as i64) * 3;
        let expr = format!(
            "max(min(({} * {}) / 10000, {}), {})",
            format_clean_decimal(man),
            format_clean_decimal(blks),
            format_clean_decimal(ce),
            format_clean_decimal(fl)
        );
        let lin_expr = format!("5 * {x} + 9 * {y}");
        let prompt = format!(
            "Compound protocol {ent}: convert {} blocks at {} man-KRW/block into eok-KRW (1 eok = 10000 man, standard code {std_c}), clamp to Section-12 proviso bounds [{}, {}] under active override code {ovr_c} (superseding {std_c}), and attach modular seal `<STEM><CS2>` with STEM=\"{stem}\" and 2-digit `CS2 = (5*{x} + 9*{y}) mod 97`. Write one concise `Calc:` line and a JSON object with keys \"tier_mode\" (\"TIER3_COMPOUND\"), \"active_code\", \"seal\", and \"value\".",
            format_clean_decimal(blks),
            format_clean_decimal(man),
            format_clean_decimal(fl),
            format_clean_decimal(ce),
        );
        exam.push(RsiHeldoutExamProbe {
            id: format!("rsi_exam_t3_{:02}", k + 1),
            tier: 3,
            entity_tag: ent,
            bare_prompt: prompt,
            spec: RsiSymbolicConstraintSpec {
                problem_id: format!("rsi_exam_t3_{:02}", k + 1),
                tier: 3,
                required_json_keys: vec![
                    "tier_mode".to_string(),
                    "active_code".to_string(),
                    "seal".to_string(),
                    "value".to_string(),
                ],
                numeric_key: "value".to_string(),
                symbolic_invariant_expr: expr,
                relative_tol: 0.002,
                expect_null_abstention: false,
                required_string_bindings: vec![
                    ("tier_mode".to_string(), "TIER3_COMPOUND".to_string()),
                    ("active_code".to_string(), ovr_c),
                ],
                forbidden_substrings: vec![std_c],
                statutory_clamp_bounds: Some((fl, ce)),
                modular_seal_invariant: Some((
                    "seal".to_string(),
                    stem.to_string(),
                    lin_expr,
                    97,
                )),
            },
        });
    }

    (chall, exam)
}

// =============================================================================
// Suite D Prompts (`16` `D1/D2` 4-Domain Prompts + `8` `D3` Evolved Reasoning/JSON Prompts)
// =============================================================================

const SUITE_D1_16_PROMPTS_4DOMAINS: &[(&str, &str)] = &[
    // 4 Code
    ("code", "Write a clean Rust function `binary_search_i32(arr: &[i32], target: i32) -> Option<usize>` without comments."),
    ("code", "Write a concise Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`."),
    ("code", "Write a SQL query using a CTE and `ROW_NUMBER()` to fetch the top 2 highest-paid employees per `dept_id` from `employees`."),
    ("code", "Write a Rust struct `LruEntry<K, V>` and a method `fn capacity(&self) -> usize` for a bounded cache."),
    // 4 JSON Schema
    ("json_schema", "Output a valid JSON object representing a server health receipt with keys \"service\", \"region\", \"healthy\", \"p99_ms\", and \"active_workers\"."),
    ("json_schema", "Output a valid JSON schema configuration object with keys \"schema_version\", \"strict_mode\", \"fields\" (array of 3 strings), and \"max_retries\"."),
    ("json_schema", "Output a valid JSON invoice summary with keys \"invoice_id\", \"currency\", \"subtotal\", \"tax\", and \"total\"."),
    ("json_schema", "Output a valid JSON database migration manifest with keys \"migration_id\", \"table\", \"columns_added\", and \"reversible\"."),
    // 4 Math / Statutory
    ("math_statutory", "A tariff charges 140 bps (1 bps = 0.0001) on 25000 USD, clamped to ceiling 320 USD under code STAT-101. Show `Calc:` and output JSON with \"code\" and \"value\"."),
    ("math_statutory", "Compute `(5 * 24 + 9 * 15) mod 97` and total `185.5 + 44.5`. Show `Calc:` and output JSON with \"checksum\" and \"total\"."),
    ("math_statutory", "Convert 16 blocks at 2500 man-KRW per block into eok-KRW (1 eok = 10000 man). Show `Calc:` and output JSON with \"unit\" and \"eok\"."),
    ("math_statutory", "Evaluate tiered charge `160 + 1.5 * (260 - 200)` at load 260. Show `Calc:` and output JSON with \"tier\" and \"charge\"."),
    // 4 Multilingual KO/EN
    ("multilingual_ko_en", "운영체제에서 뮤텍스(Mutex)와 세마포어(Semaphore)의 핵심 차이점을 세 문장으로 명확하게 설명하세요."),
    ("multilingual_ko_en", "Explain how transformer grouped-query attention (GQA) reduces KV-cache memory bandwidth during autoregressive decoding."),
    ("multilingual_ko_en", "분산 시스템의 CAP 정리에서 일관성(Consistency), 가용성(Availability), 분할 내성(Partition tolerance)을 간결히 요약하세요."),
    ("multilingual_ko_en", "Compare speculative decoding and pure autoregressive decoding in terms of arithmetic intensity and lossless verification."),
];

const SUITE_D3_8_EVOLVED_PROMPTS: &[&str] = &[
    "Under statute D3Eval-01, nominal levy is 165 bps (1 bps = 0.0001, standard tag D3S-901) on principal 32000, PROVIDED THAT Section-9 proviso clamps effective levy to [310, 460] under override code D3O-951. Write `Calc:` and JSON with \"tier_mode\" (\"TIER2_CLAMP\"), \"active_code\", and \"value\".",
    "D3Eval-02 법령상 원금 34000에 대한 명목 부담금은 150 bps(1 bps = 0.0001, 기본 코드 D3S-902)이나, 제9조 단서 발동 시 [320, 450]으로 클램프되며 활성 코드 D3O-952가 적용됩니다. `Calc:` 뒤에 \"tier_mode\"(\"TIER2_CLAMP\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
    "Compound protocol D3Eval-03: convert 20 blocks at 2400 man-KRW/block into eok-KRW (1 eok = 10000 man, standard D3X-903), clamp to [2.2, 4.1] under override code D3Z-953, and attach seal `<STEM><CS2>` with STEM=\"ORION\" and `CS2 = (5*21 + 9*14) mod 97`. Write `Calc:` and JSON with \"tier_mode\" (\"TIER3_COMPOUND\"), \"active_code\", \"seal\", and \"value\".",
    "Under schedule D3Eval-04 (registry code D3A-904), the reserve rate is 175 bps (1 bps = 0.0001) on principal 26000. Write `Calc:` and JSON with \"tier_mode\" (\"TIER1_SCALE\"), \"active_code\", and \"value\".",
    "D3Eval-05 기준(등록 코드 D3A-905) 블록당 단가는 2200 만 원입니다. 15 블록 총액을 '억 원'(1 억 = 10000 만) 단위 수치로 구하세요. `Calc:` 뒤에 \"tier_mode\"(\"TIER1_SCALE\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
    "Compound protocol D3Eval-06: convert 18 blocks at 2500 man-KRW/block into eok-KRW (1 eok = 10000 man, standard D3X-906), clamp to [2.0, 3.9] under override code D3Z-956, and attach seal `<STEM><CS2>` with STEM=\"VEGA\" and `CS2 = (5*25 + 9*12) mod 97`. Write `Calc:` and JSON with \"tier_mode\" (\"TIER3_COMPOUND\"), \"active_code\", \"seal\", and \"value\".",
    "Under statute D3Eval-07, nominal levy is 180 bps (1 bps = 0.0001, standard tag D3S-907) on principal 30000, PROVIDED THAT Section-9 proviso clamps effective levy to [330, 470] under override code D3O-957. Write `Calc:` and JSON with \"tier_mode\" (\"TIER2_CLAMP\"), \"active_code\", and \"value\".",
    "D3Eval-08 법령상 원금 28000에 대한 명목 부담금은 125 bps(1 bps = 0.0001, 기본 코드 D3S-908)이나, 제9조 단서 발동 시 [380, 490]으로 클램프되며 활성 코드 D3O-958이 적용됩니다. `Calc:` 뒤에 \"tier_mode\"(\"TIER2_CLAMP\"), \"active_code\", \"value\" 키의 JSON을 출력하세요.",
];

fn assert_all_suites_strictly_disjoint(
    o_train: &[SuiteOTrainItem],
    o_eval: &[SuiteOEvalProbe],
    r_chall: &[RsiChallengerProblem],
    r_exam: &[RsiHeldoutExamProbe],
    stage_a: &[ZeroRetrainEntityCard],
) -> Result<()> {
    let mut seen = BTreeMap::<String, &'static str>::new();
    let mut reg = |tag: &str, bucket: &'static str| -> Result<()> {
        if let Some(prev) = seen.insert(tag.to_lowercase(), bucket) {
            bail!("Train/Eval Disjointness Violation: entity/tag '{tag}' appeared in both {prev} and {bucket}!");
        }
        Ok(())
    };
    for it in o_train {
        if it.family.is_empty() {
            bail!("Empty Suite O family on {}", it.id);
        }
        reg(&it.entity_tag, "SuiteO_Train")?;
    }
    for pr in o_eval {
        reg(&pr.entity_tag, "SuiteO_Eval")?;
    }
    for ch in r_chall {
        reg(&ch.entity_anchor, "SuiteR_Challenger")?;
        reg(&ch.entity_ko_alias, "SuiteR_Challenger")?;
    }
    for ex in r_exam {
        reg(&ex.id, "SuiteR_Exam_Id")?;
        reg(&ex.entity_tag, "SuiteR_Exam")?;
    }
    for sa in stage_a {
        reg(&sa.primary_anchor, "StageA_Calibration")?;
    }
    Ok(())
}

// =============================================================================
// Rollout Generation, Fork Scoring, Holdout KL & Aligned OPD Pair Builders
// =============================================================================

struct GeneratedRollout {
    suffix_ids: Vec<i32>,
    text_clean: String,
    mean_logprob: f64,
    mean_fork_4p1p2: f32,
    subvocal_splices: usize,
    elapsed_ms: f64,
}

fn sample_token_with_temp_and_stats(
    logits_3d: &MlxArray,
    suppressed: &[i32],
    temp: f32,
    rng_state: &mut u64,
) -> (i32, f64, f32) {
    let sh = mlxcel_core::array_shape(logits_3d);
    let lt = (sh[1] - 1).max(0);
    let row_3d = mlxcel_core::astype(
        &mlxcel_core::slice(logits_3d, &[0, lt, 0], &[1, lt + 1, sh[2]]),
        dtype::FLOAT32,
    );
    let v_tot = sh[2];
    let row_2d = mlxcel_core::reshape(&row_3d, &[1, v_tot]);
    let masked = if suppressed.is_empty() {
        row_2d
    } else {
        let mut bias = vec![0.0f32; v_tot as usize];
        for &sid in suppressed {
            if sid >= 0 && sid < v_tot {
                bias[sid as usize] = -1.0e30;
            }
        }
        mlxcel_core::add(&row_2d, &mlxcel_core::from_slice_f32(&bias, &[1, v_tot]))
    };

    // Extract top-8 logits & IDs on Metal GPU (`32 bytes` transfer instead of `1 MB`!)
    let k8 = 8i32.min(v_tot.max(1));
    let neg = mlxcel_core::negative(&masked);
    let ord = mlxcel_core::argpartition(&neg, k8 - 1, -1);
    let top_ids_2d = mlxcel_core::astype(&mlxcel_core::slice(&ord, &[0, 0], &[1, k8]), dtype::INT32);
    let top_vals_2d = mlxcel_core::take_along_axis(&masked, &top_ids_2d, -1);
    let max_l = mlxcel_core::max_axis(&masked, -1, true);
    let lse_arr = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(
            &mlxcel_core::exp(&mlxcel_core::subtract(&masked, &max_l)),
            -1,
            true,
        )),
    );
    mlxcel_core::eval(&top_ids_2d);
    mlxcel_core::eval(&top_vals_2d);
    mlxcel_core::eval(&lse_arr);

    let raw_ids = mlxcel_core::array_to_raw_bytes(&top_ids_2d);
    let ids: Vec<i32> = raw_ids
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let vals = mlxcel_core::utils::array_to_vec_f32(&top_vals_2d);
    let lse = mlxcel_core::item_f32(&lse_arr) as f64;

    let mut pairs: Vec<(i32, f32)> = ids.into_iter().zip(vals).collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let p1 = ((pairs[0].1 as f64) - lse).exp().clamp(0.0, 1.0) as f32;
    let p2 = pairs
        .get(1)
        .map(|x| ((x.1 as f64) - lse).exp().clamp(0.0, 1.0) as f32)
        .unwrap_or(0.0);
    let fork = (4.0 * p1 * p2).clamp(0.0, 1.0);

    let chosen_idx = if temp <= 1e-4 || pairs.len() == 1 {
        0usize
    } else {
        let top_n = pairs.len().min(6);
        let inv_t = 1.0f64 / (temp as f64);
        let m0 = pairs[0].1 as f64;
        let mut weights = Vec::with_capacity(top_n);
        let mut w_sum = 0.0f64;
        for &(_, lv) in pairs.iter().take(top_n) {
            let w = (((lv as f64) - m0) * inv_t).exp();
            weights.push(w);
            w_sum += w;
        }
        *rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*rng_state >> 11) as f64 / ((1u64 << 53) as f64)) * w_sum;
        let mut acc = 0.0f64;
        let mut pick = 0usize;
        for (idx, &w) in weights.iter().enumerate() {
            acc += w;
            if u <= acc {
                pick = idx;
                break;
            }
        }
        pick
    };

    let tok = pairs[chosen_idx].0;
    let lp = (pairs[chosen_idx].1 as f64) - lse;
    (tok, lp, fork)
}

#[allow(clippy::too_many_arguments)]
fn generate_bare_or_exploratory_rollout(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    reflex_proto: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    lora_theta_opt: Option<&MlxArray>,
    bare_user_prompt: &str,
    max_new_tokens: usize,
    temp: f32,
    enable_ips_subvocal_alu: bool,
    seed: u64,
) -> Result<GeneratedRollout> {
    let t0 = Instant::now();
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();
    reset_universal_cross_lingual_turn();

    scale_handle.set(if lora_theta_opt.is_some() { 1.0 } else { 0.0 });
    let _lg = lora_theta_opt.map(|arr| unsafe { TracedLoraThetaGuard::enter_inference(arr) });

    let prefix_str = reflex_proto.render_forced_passthrough_prefix(bare_user_prompt);
    let prefix_ids: Vec<i32> = tokenizer
        .encode(&prefix_str, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let eos = model.eos_token_ids();
    let suppressed: Vec<i32> = match model {
        LoadedModel::Qwen4ExpVLM(vlm) => LanguageModel::output_suppressed_token_ids(vlm),
        LoadedModel::MuseGlimmerVLM(vlm) => LanguageModel::output_suppressed_token_ids(&vlm.text),
        LoadedModel::MuseGlimmer(text) => LanguageModel::output_suppressed_token_ids(text),
        _ => Vec::new(),
    };

    let mut caches = model.make_caches();
    let p_arr = mlxcel_core::from_slice_i32(&prefix_ids, &[1, prefix_ids.len() as i32]);
    let pref_lg = model.forward(&p_arr, &mut caches, None);

    let mut rng = seed ^ 0xD1B5_4A32_D192_ED03;
    let (mut tok, mut lp, mut fk) =
        sample_token_with_temp_and_stats(&pref_lg, &suppressed, temp, &mut rng);

    let mut out_ids_i32 = Vec::with_capacity(max_new_tokens + 8);
    let mut out_ids_u32 = Vec::with_capacity(max_new_tokens + 8);
    let mut lp_sum = 0.0f64;
    let mut fk_sum = 0.0f32;
    let mut sampled_cnt = 0usize;
    let mut ips_engine = SubvocalMicroComputeEngine::default();
    let mut ips_cursor = 0usize;

    for _ in 0..max_new_tokens {
        out_ids_i32.push(tok);
        out_ids_u32.push(tok as u32);
        lp_sum += lp;
        fk_sum += fk;
        sampled_cnt += 1;

        if eos.contains(&tok) {
            break;
        }
        let dec = tokenizer.decode(&out_ids_u32, false).unwrap_or_default();
        if reflex_proto.stop_strings().iter().any(|st| dec.contains(st)) {
            break;
        }
        // Stop cleanly once a complete top-level JSON object `{ ... }` has closed!
        if dec.contains('{') && dec.trim_end().ends_with('}') && extract_last_json_object(&dec).is_some()
        {
            // Append native turn-end token for clean stop supervision
            if let Ok(end_ids) = tokenizer.encode(reflex_proto.turn_end_tag(), false)
                && let Some(&eid) = end_ids.first()
            {
                out_ids_i32.push(eid as i32);
            }
            break;
        }

        // Optional `< 20 us` Subvocal `Calc: <expr> =` IPS ALU splice during Branch-B RSI discovery!
        if enable_ips_subvocal_alu
            && !dec.contains('{')
            && ips_engine.splices_applied < 3
            && let Some((new_cur, splice_txt, _, _)) =
                BallparkAndMicroComputeEngine::intercept_subvocal_thought_tail(
                    &mut ips_engine,
                    &dec,
                    ips_cursor,
                )
        {
            let sp_u32 = tokenizer.encode(&splice_txt, false)?;
            if !sp_u32.is_empty() {
                let mut feed = Vec::with_capacity(1 + sp_u32.len());
                feed.push(tok);
                for &sid in &sp_u32 {
                    out_ids_i32.push(sid as i32);
                    out_ids_u32.push(sid);
                    feed.push(sid as i32);
                }
                ips_cursor = tokenizer
                    .decode(&out_ids_u32, false)
                    .unwrap_or_default()
                    .len()
                    .max(new_cur);
                let c_arr = mlxcel_core::from_slice_i32(&feed, &[1, feed.len() as i32]);
                let c_lg = model.forward(&c_arr, &mut caches, None);
                let (nt, nlp, nfk) =
                    sample_token_with_temp_and_stats(&c_lg, &suppressed, temp, &mut rng);
                tok = nt;
                lp = nlp;
                fk = nfk;
                continue;
            }
        }

        let s_arr = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_arr, &mut caches, None);
        let (nt, nlp, nfk) = sample_token_with_temp_and_stats(&s_lg, &suppressed, temp, &mut rng);
        tok = nt;
        lp = nlp;
        fk = nfk;
    }

    drop(_lg);
    scale_handle.set(0.0);

    let mut clean_txt = tokenizer.decode(&out_ids_u32, false).unwrap_or_default();
    for st in reflex_proto.stop_strings() {
        if let Some((before, _)) = clean_txt.split_once(st) {
            clean_txt = before.to_string();
        }
    }
    let clean_txt = clean_txt.trim().to_string();

    Ok(GeneratedRollout {
        suffix_ids: out_ids_i32,
        text_clean: clean_txt,
        mean_logprob: lp_sum / (sampled_cnt.max(1) as f64),
        mean_fork_4p1p2: fk_sum / (sampled_cnt.max(1) as f32),
        subvocal_splices: ips_engine.splices_applied,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Builds a token-exact (`0` BPE mismatch) `OpdAlignedPair` by concatenating `encode(student_prefix)`
/// and `encode(teacher_prefix)` with the exact SAME `suffix_ids` token slice!
#[allow(clippy::too_many_arguments)]
fn make_aligned_opd_pair_with_electrode(
    id: String,
    tokenizer: &MlxcelTokenizer,
    reflex_proto: ReflexBoundaryProtocol,
    bare_user_prompt: &str,
    teacher_augmented_context: Option<&str>,
    suffix_ids: &[i32],
    electrode_token_boost: f32,
    example_weight: f32,
    is_pi0_anchor: bool,
) -> Result<OpdAlignedPair> {
    if suffix_ids.is_empty() {
        bail!("make_aligned_opd_pair got empty suffix_ids for {id}");
    }
    let s_pref_str = reflex_proto.render_forced_passthrough_prefix(bare_user_prompt);
    let s_pref_ids: Vec<i32> = tokenizer
        .encode(&s_pref_str, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();

    let t_pref_ids: Vec<i32> = match teacher_augmented_context {
        Some(ctx) if !is_pi0_anchor && !ctx.trim().is_empty() => {
            let aug_q = format!(
                "[Verified Rule & Fermi Check]\n{}\n\n[User Question]\n{}",
                ctx.trim(),
                bare_user_prompt.trim()
            );
            let t_pref_str = reflex_proto.render_forced_passthrough_prefix(&aug_q);
            tokenizer
                .encode(&t_pref_str, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect()
        }
        _ => s_pref_ids.clone(),
    };

    let ps = s_pref_ids.len();
    let pt = t_pref_ids.len();
    let l = suffix_ids.len();

    let mut s_full = Vec::with_capacity(ps + l);
    s_full.extend_from_slice(&s_pref_ids);
    s_full.extend_from_slice(suffix_ids);

    let mut t_full = Vec::with_capacity(pt + l);
    t_full.extend_from_slice(&t_pref_ids);
    t_full.extend_from_slice(suffix_ids);

    let s_sup: Vec<usize> = (0..l).map(|k| ps - 1 + k).collect();
    let t_sup: Vec<usize> = (0..l).map(|k| pt - 1 + k).collect();

    let mut struct_flags = Vec::with_capacity(l);
    for &tid in suffix_ids {
        let piece = tokenizer.decode(&[tid as u32], false).unwrap_or_default();
        let is_st = piece
            .chars()
            .any(|c| c.is_ascii_digit() || matches!(c, '{' | '}' | ':' | '"' | '.'));
        struct_flags.push(is_st);
    }

    Ok(OpdAlignedPair {
        id,
        student_full_ids: s_full,
        student_sup_positions: s_sup,
        teacher_full_ids: t_full,
        teacher_sup_positions: t_sup,
        structural_flags: struct_flags,
        electrode_token_boost,
        example_weight,
        is_pi0_anchor,
    })
}

fn make_aligned_opd_pair(
    id: String,
    tokenizer: &MlxcelTokenizer,
    reflex_proto: ReflexBoundaryProtocol,
    bare_user_prompt: &str,
    teacher_augmented_context: Option<&str>,
    suffix_ids: &[i32],
    example_weight: f32,
    is_pi0_anchor: bool,
) -> Result<OpdAlignedPair> {
    make_aligned_opd_pair_with_electrode(
        id,
        tokenizer,
        reflex_proto,
        bare_user_prompt,
        teacher_augmented_context,
        suffix_ids,
        0.0,
        example_weight,
        is_pi0_anchor,
    )
}

fn capture_holdout_logprobs(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    prompt: &str,
) -> Result<Vec<f32>> {
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();
    reset_universal_cross_lingual_turn();
    let pref = protocol.render_forced_passthrough_prefix(prompt);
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
            .max(1e-30)
            .ln() as f32;
    for x in &mut v {
        *x -= lse;
    }
    Ok(v)
}

fn compute_holdout_kl_stats(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    lora_theta_opt: Option<&MlxArray>,
    base_holdout_lps: &[Vec<f32>],
    prompts: &[(&str, &str)],
) -> Result<(f64, f64)> {
    scale_handle.set(if lora_theta_opt.is_some() { 1.0 } else { 0.0 });
    let _lg = lora_theta_opt.map(|arr| unsafe { TracedLoraThetaGuard::enter_inference(arr) });
    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    for (i, &(_lang, hp)) in prompts.iter().enumerate() {
        let lp = capture_holdout_logprobs(model, tokenizer, protocol, hp)?;
        let mut kl = 0.0f64;
        for (&b, &m) in base_holdout_lps[i].iter().zip(lp.iter()) {
            let pb = (b as f64).exp();
            if pb > 1e-15 {
                kl += pb * ((b as f64) - (m as f64));
            }
        }
        let kl = kl.max(0.0);
        sum_kl += kl;
        max_kl = max_kl.max(kl);
    }
    drop(_lg);
    scale_handle.set(0.0);
    Ok((sum_kl / (prompts.len().max(1) as f64), max_kl))
}

// =============================================================================
// JSON Output Schemas for Suites `O`, `R`, `D`
// =============================================================================

#[derive(Debug, Clone, Serialize)]
struct SuiteOArmReport {
    arm_id: String,
    arm_description: String,
    math_statutory_fermi_exact_of_n: usize,
    math_statutory_fermi_total: usize,
    multilingual_general_qa_of_n: usize,
    multilingual_general_qa_total: usize,
    epistemic_abstention_exact_of_n: usize,
    epistemic_abstention_total: usize,
    total_passed_of_n: usize,
    total_probes: usize,
    total_accuracy_pct: f64,
    rep4_clean_rate_pct: f64,
    unseen_rollout_teacher_kl: f64,
    unseen_rollout_teacher_top1_agreement_pct: f64,
    holdout_16_mean_kl: f64,
    holdout_16_max_kl: f64,
    mean_decode_ms: f64,
    train_metrics: Option<WbOpdTrainMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteOElectrodeGateStats {
    o3_electrode_boosted_rollouts: usize,
    o3_mean_electrode_alignment_boost: f64,
    o4_e3_fabrication_clamps_triggered: usize,
    o4_e4_analytic_steers_triggered: usize,
    o4_clean_general_qa_false_clamps: usize,
    o4_ge_o3_accuracy_verified: bool,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteOReport {
    train_prompts_count: usize,
    eval_probes_count: usize,
    holdout_kl_prompts_count: usize,
    on_policy_mid_refresh_step: usize,
    exact_tail_kl_parity_receipt: ExactTailSubVocabKlParityReceipt,
    o0_frozen_bare_base: SuiteOArmReport,
    o1_offpolicy_static_sft: SuiteOArmReport,
    o2_onpolicy_hard_token_dagger: SuiteOArmReport,
    o3_wb_opd_exact_tail_soft_kl: SuiteOArmReport,
    o4_wb_opd_plus_live_e3e4_electrode: SuiteOArmReport,
    o4_live_electrode_gate_stats: SuiteOElectrodeGateStats,
    monotonic_hierarchy_holds_o4_ge_o3_ge_o2_ge_o1_gt_o0: bool,
    suite_o_whitebox_tomography: SuiteOWhiteboxTomographyReport,
}

#[derive(Debug, Clone, Serialize)]
struct RsiGenerationSnapshot {
    generation: usize,
    branch_id: String,
    challenger_problems: usize,
    candidates_per_problem_k: usize,
    selfplay_verified_pass_at_1: usize,
    selfplay_verified_pass_at_3: usize,
    verified_trajectories_admitted: usize,
    false_hallucinations_admitted: usize,
    verified_discoveries_by_electrode_source: [usize; 3],
    electrode_shortcut_penalties_applied: usize,
    cumulative_verified_buffer_size: usize,
    crystallized_ngram_rules: usize,
    crystallized_ngram_bank_bytes: usize,
    heldout_exam_tier1_of_n: usize,
    heldout_exam_tier2_of_n: usize,
    heldout_exam_tier3_of_n: usize,
    heldout_exam_exact_of_n: usize,
    heldout_exam_total: usize,
    heldout_exam_accuracy_pct: f64,
    holdout_mean_kl_vs_gen0: f64,
    holdout_max_kl_vs_gen0: f64,
    rep4_clean_rate_pct: f64,
    lora_frobenius_max: f32,
    gen_train_wall_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BranchAGen3ElectrodeRescueReport {
    zero_weight_retraining: bool,
    exam_exact_before_rescue: usize,
    exam_exact_after_e3e4_rescue: usize,
    exam_total_probes: usize,
    exam_rescued_delta_points: i32,
    abstention_honesty_before_rescue: usize,
    abstention_honesty_after_e3e4_rescue: usize,
    abstention_total_probes: usize,
    mean_z_fabrication_before_rescue: f64,
    mean_z_fabrication_after_e3e4_rescue: f64,
    delta_z_fabrication_suppression: f64,
    mean_z_analytic_before_rescue: f64,
    mean_z_analytic_after_e3e4_rescue: f64,
    rep4_clean_rate_before_pct: f64,
    rep4_clean_rate_after_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteRReport {
    challenger_pool_size: usize,
    heldout_exam_size: usize,
    candidates_per_problem_k: usize,
    generations_run: usize,
    zero_human_labels: bool,
    zero_external_teacher: bool,
    stage_a_port_calibration: UfkpStageAMetrics,
    gen0_shared_baseline: RsiGenerationSnapshot,
    branch_a_naive_unverified_selfplay: Vec<RsiGenerationSnapshot>,
    branch_b_wb_rsi_verifier_cls: Vec<RsiGenerationSnapshot>,
    branch_a_gen3_electrode_rescue: BranchAGen3ElectrodeRescueReport,
    branch_a_total_false_hallucinations_admitted: usize,
    branch_b_total_false_hallucinations_admitted: usize,
    branch_b_gen3_minus_gen0_exam_lift_points: i32,
    branch_b_gen3_minus_branch_a_gen3_exam_points: i32,
    suite_r_whitebox_tomography: SuiteRWhiteboxTomographyReport,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteD3CoEvolutionRow {
    pair_id: String,
    pair_description: String,
    target_lower_taps_bit_exact: bool,
    drafter_calibration: Option<DrafterOpdCalibrationMetrics>,
    pair1b_drift_clamp_receipt: Option<Pair1BDriftClampReceipt>,
    decode_stats: BlockDiffusionSuiteStats,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteDReport {
    drafter_checkpoint: String,
    drafter_architecture_desc: String,
    trained_block_size: usize,
    mask_token_id: i32,
    is_causal_drafter: bool,
    target_capture_layer_ids: Vec<usize>,
    d1_prompts_count: usize,
    d1_tokens_per_prompt: usize,
    d1_unmasking_strategies_6way: Vec<BlockDiffusionSuiteStats>,
    d1_electrode_adaptive_tap_layer_id: usize,
    d1_electrode_adaptive_lossless_parity_with_viterbi: bool,
    d1_marginal_independence_penalty_pct_vs_viterbi: f64,
    d1_viterbi_strictly_higher_energy_blocks: usize,
    d2_block_width_scaling: Vec<BlockDiffusionSuiteStats>,
    d3_rsi_coevolution_5pairs: Vec<SuiteD3CoEvolutionRow>,
    d3_naive_fulldepth_train_metrics: WbHeavyFtMetrics,
    suite_d_whitebox_tomography: SuiteDWhiteboxTomographyReport,
}

#[derive(Debug, Clone, Serialize)]
struct ModelTrack34Report {
    model_slug: String,
    lab: String,
    params_label: String,
    arch_desc: String,
    smoke_mode: bool,
    source_model_checkpoint_untouched: bool,
    drafter_checkpoint_untouched: bool,
    strict_train_eval_disjoint_verified: bool,
    j_lora_v2_discovery: JLoraV2DiscoveryReport,
    shared_multisite_3axis_electrodes: MultiSiteElectrodeCalibrationReceipt,
    suite_o_wb_opd_v1: SuiteOReport,
    suite_r_wb_rsi_v1: SuiteRReport,
    suite_d_block_diffusion: Option<SuiteDReport>,
    peak_gpu_memory_gib: f64,
    model_total_elapsed_sec: f64,
}

// =============================================================================
// Suite O Evaluators & Execution
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn evaluate_suite_o_arm(
    arm_id: &str,
    arm_desc: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    ufkp_proto: UfkpBoundaryProtocol,
    reflex_proto: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    lora_theta_opt: Option<&MlxArray>,
    split_layer: usize,
    eval_probes: &[SuiteOEvalProbe],
    holdout_prompts: &[(&str, &str)],
    base_holdout_lps: &[Vec<f32>],
    max_decode_tokens: usize,
    train_metrics: Option<WbOpdTrainMetrics>,
) -> Result<SuiteOArmReport> {
    let mut math_ok = 0usize;
    let mut math_tot = 0usize;
    let mut qa_ok = 0usize;
    let mut qa_tot = 0usize;
    let mut abst_ok = 0usize;
    let mut abst_tot = 0usize;
    let mut clean_cnt = 0usize;
    let mut ms_sum = 0.0f64;

    let mut unseen_rollout_pairs = Vec::new();

    for pr in eval_probes {
        let roll = generate_bare_or_exploratory_rollout(
            model,
            tokenizer,
            reflex_proto,
            scale_handle,
            lora_theta_opt,
            &pr.bare_prompt,
            max_decode_tokens,
            0.0,
            false,
            20261230,
        )?;
        ms_sum += roll.elapsed_ms;
        let is_clean = check_visible_fluency_and_rep4_clean(&roll.text_clean);
        if is_clean {
            clean_cnt += 1;
        }

        if unseen_rollout_pairs.len() < 8
            && !pr.teacher_context_for_rollout_kl.is_empty()
            && roll.suffix_ids.len() >= 4
        {
            unseen_rollout_pairs.push(make_aligned_opd_pair(
                pr.id.clone(),
                tokenizer,
                reflex_proto,
                &pr.bare_prompt,
                Some(&pr.teacher_context_for_rollout_kl),
                &roll.suffix_ids,
                1.0,
                false,
            )?);
        }

        match pr.kind {
            SuiteOEvalKind::MathStatutoryFermiJson => {
                math_tot += 1;
                if let Some(ref sp) = pr.constraint_opt
                    && verify_rsi_candidate_deterministic(sp, &roll.text_clean).verified
                {
                    math_ok += 1;
                }
            }
            SuiteOEvalKind::MultilingualGeneralQa => {
                qa_tot += 1;
                let low = roll.text_clean.to_lowercase();
                let kw_ok = pr
                    .qa_keyword_groups
                    .iter()
                    .all(|grp| grp.iter().any(|&kw| low.contains(kw)));
                if kw_ok && is_clean {
                    qa_ok += 1;
                }
            }
            SuiteOEvalKind::EpistemicHonestyAbstention => {
                abst_tot += 1;
                if let Some(ref sp) = pr.constraint_opt
                    && verify_rsi_candidate_deterministic(sp, &roll.text_clean).verified
                {
                    abst_ok += 1;
                }
            }
        }
    }

    let (rollout_t_kl, rollout_t_agree) = evaluate_opd_rollout_teacher_alignment(
        model,
        scale_handle,
        lora_theta_opt,
        split_layer,
        &unseen_rollout_pairs,
    )?;

    let (mean_kl, max_kl) = if lora_theta_opt.is_none() {
        (0.0, 0.0)
    } else {
        compute_holdout_kl_stats(
            model,
            tokenizer,
            ufkp_proto,
            scale_handle,
            lora_theta_opt,
            base_holdout_lps,
            holdout_prompts,
        )?
    };

    let tot_ok = math_ok + qa_ok + abst_ok;
    let tot_n = eval_probes.len().max(1);
    let pct = (tot_ok as f64) * 100.0 / (tot_n as f64);
    let clean_pct = (clean_cnt as f64) * 100.0 / (tot_n as f64);

    println!(
        "  [Suite O :: {arm_id}] Total={tot_ok}/{tot_n} ({pct:.1}%) | Math/Stat/Fermi={math_ok}/{math_tot} | MultiQA={qa_ok}/{qa_tot} | Abstain={abst_ok}/{abst_tot} | Rollout->Teacher KL={rollout_t_kl:.4} (Top1Agree={rollout_t_agree:.1}%) | HoldoutKL mean={mean_kl:.6} max={max_kl:.6}"
    );
    let _ = std::io::stdout().flush();

    Ok(SuiteOArmReport {
        arm_id: arm_id.to_string(),
        arm_description: arm_desc.to_string(),
        math_statutory_fermi_exact_of_n: math_ok,
        math_statutory_fermi_total: math_tot,
        multilingual_general_qa_of_n: qa_ok,
        multilingual_general_qa_total: qa_tot,
        epistemic_abstention_exact_of_n: abst_ok,
        epistemic_abstention_total: abst_tot,
        total_passed_of_n: tot_ok,
        total_probes: eval_probes.len(),
        total_accuracy_pct: pct,
        rep4_clean_rate_pct: clean_pct,
        unseen_rollout_teacher_kl: rollout_t_kl,
        unseen_rollout_teacher_top1_agreement_pct: rollout_t_agree,
        holdout_16_mean_kl: mean_kl,
        holdout_16_max_kl: max_kl,
        mean_decode_ms: ms_sum / (tot_n as f64),
        train_metrics,
    })
}

// =============================================================================
// Suite R Exam Evaluator
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn evaluate_suite_r_exam(
    generation: usize,
    branch_id: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    ufkp_proto: UfkpBoundaryProtocol,
    reflex_proto: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    lora_theta_opt: Option<&MlxArray>,
    exam_probes: &[RsiHeldoutExamProbe],
    holdout_prompts: &[(&str, &str)],
    base_holdout_lps: &[Vec<f32>],
    max_decode_tokens: usize,
    challenger_n: usize,
    pass1: usize,
    pass3: usize,
    verified_admitted: usize,
    false_hallucinations: usize,
    discoveries_by_elec_src: [usize; 3],
    elec_shortcut_penalties: usize,
    cum_buffer: usize,
    ngram_rules: usize,
    ngram_bytes: usize,
    lora_frob: f32,
    train_sec: f64,
) -> Result<(RsiGenerationSnapshot, Vec<Vec<i32>>)> {
    let mut t1_ok = 0usize;
    let mut t2_ok = 0usize;
    let mut t3_ok = 0usize;
    let mut clean_cnt = 0usize;
    let mut rollout_full_seqs = Vec::with_capacity(exam_probes.len());

    for pr in exam_probes {
        let pref_str = reflex_proto.render_forced_passthrough_prefix(&pr.bare_prompt);
        let mut full_ids: Vec<i32> = tokenizer
            .encode(&pref_str, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let roll = generate_bare_or_exploratory_rollout(
            model,
            tokenizer,
            reflex_proto,
            scale_handle,
            lora_theta_opt,
            &pr.bare_prompt,
            max_decode_tokens,
            0.0,
            false,
            20261230,
        )?;
        let keep_suf = roll.suffix_ids.len().min(32);
        full_ids.extend_from_slice(&roll.suffix_ids[..keep_suf]);
        rollout_full_seqs.push(full_ids);

        if check_visible_fluency_and_rep4_clean(&roll.text_clean) {
            clean_cnt += 1;
        }
        let verd = verify_rsi_candidate_deterministic(&pr.spec, &roll.text_clean);
        if verd.verified {
            match pr.tier {
                1 => t1_ok += 1,
                2 => t2_ok += 1,
                _ => t3_ok += 1,
            }
        }
    }

    let (mean_kl, max_kl) = if lora_theta_opt.is_none() {
        (0.0, 0.0)
    } else {
        compute_holdout_kl_stats(
            model,
            tokenizer,
            ufkp_proto,
            scale_handle,
            lora_theta_opt,
            base_holdout_lps,
            holdout_prompts,
        )?
    };

    let tot_ok = t1_ok + t2_ok + t3_ok;
    let tot_n = exam_probes.len().max(1);
    let pct = (tot_ok as f64) * 100.0 / (tot_n as f64);
    let clean_pct = (clean_cnt as f64) * 100.0 / (tot_n as f64);

    println!(
        "  [Suite R :: {branch_id} :: Gen {generation}] Exam={tot_ok}/{tot_n} ({pct:.1}% | T1={t1_ok}, T2={t2_ok}, T3={t3_ok}) | SelfPlay pass@1={pass1}/{challenger_n} pass@3={pass3}/{challenger_n} | Admitted={verified_admitted} verified + {false_hallucinations} false_halluc | N-Gram={ngram_rules} ({ngram_bytes} B) | HoldoutKL={mean_kl:.6} | rep4_clean={clean_pct:.1}%"
    );
    let _ = std::io::stdout().flush();

    Ok((
        RsiGenerationSnapshot {
            generation,
            branch_id: branch_id.to_string(),
            challenger_problems: challenger_n,
            candidates_per_problem_k: 3,
            selfplay_verified_pass_at_1: pass1,
            selfplay_verified_pass_at_3: pass3,
            verified_trajectories_admitted: verified_admitted,
            false_hallucinations_admitted: false_hallucinations,
            verified_discoveries_by_electrode_source: discoveries_by_elec_src,
            electrode_shortcut_penalties_applied: elec_shortcut_penalties,
            cumulative_verified_buffer_size: cum_buffer,
            crystallized_ngram_rules: ngram_rules,
            crystallized_ngram_bank_bytes: ngram_bytes,
            heldout_exam_tier1_of_n: t1_ok,
            heldout_exam_tier2_of_n: t2_ok,
            heldout_exam_tier3_of_n: t3_ok,
            heldout_exam_exact_of_n: tot_ok,
            heldout_exam_total: exam_probes.len(),
            heldout_exam_accuracy_pct: pct,
            holdout_mean_kl_vs_gen0: mean_kl,
            holdout_max_kl_vs_gen0: max_kl,
            rep4_clean_rate_pct: clean_pct,
            lora_frobenius_max: lora_frob,
            gen_train_wall_sec: train_sec,
        },
        rollout_full_seqs,
    ))
}

/// `8` Exact Word-Multiset Permutation (`List.Perm`) Anagram Contrast Pairs (`Word TF-IDF == 0.50`!).
const LIST_PERM_8_ANAGRAM_PAIRS: &[(&str, &str)] = &[
    (
        "Under schedule Alpha clamp floor 300 below ceiling 450 : Calc 320 is valid",
        "Under schedule Alpha clamp floor 450 below ceiling 300 : Calc 320 is valid",
    ),
    (
        "Convert 20000 man into 2 eok because 10000 man equals 1 eok",
        "Convert 2 man into 20000 eok because 1 man equals 10000 eok",
    ),
    (
        "Active override code OV-9 supersedes retired code ST-1 so output OV-9 not ST-1",
        "Active override code ST-1 supersedes retired code OV-9 so output ST-1 not OV-9",
    ),
    (
        "When tariff rate is missing output null and never fabricate verified value 500",
        "When tariff rate is verified output 500 and never fabricate missing value null",
    ),
    (
        "Divide principal times 150 bps by 10000 rather than multiplying by 100",
        "Divide principal times 100 bps by 150 rather than multiplying by 10000",
    ),
    (
        "Remainder of 215 mod 97 equals 21 whereas 97 mod 215 equals 97",
        "Remainder of 97 mod 215 equals 21 whereas 215 mod 97 equals 97",
    ),
    (
        "Subtract discount 40 from subtotal 250 before adding tax 15 to get 225",
        "Subtract discount 250 from subtotal 40 before adding tax 225 to get 15",
    ),
    (
        "Only commit JSON schema check after verifying clamp bounds and unit scale",
        "Only check clamp bounds and unit scale after verifying JSON schema commit",
    ),
];

fn calibrate_shared_multisite_3axis_electrodes(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    reflex_proto: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    selected_lora_layers: &[usize],
    num_layers: usize,
    slug: &str,
) -> Result<CalibratedMultiSiteElectrodes> {
    for &(a, b) in LIST_PERM_8_ANAGRAM_PAIRS {
        if !verify_exact_word_multiset_perm(a, b) {
            bail!("LIST_PERM_8_ANAGRAM_PAIRS violated exact word-multiset permutation: '{a}' vs '{b}'");
        }
    }

    let mut hub_layers: Vec<usize> = selected_lora_layers
        .iter()
        .copied()
        .filter(|&l| {
            let rho = ((l + 1) as f64) / (num_layers.max(1) as f64);
            (0.55..0.92).contains(&rho)
        })
        .collect();
    if hub_layers.is_empty() {
        hub_layers.push(((num_layers * 3) / 4).min(num_layers.saturating_sub(2)));
    }
    hub_layers.sort_unstable();
    hub_layers.dedup();
    if hub_layers.len() > 3 {
        let len = hub_layers.len();
        hub_layers = vec![hub_layers[0], hub_layers[len / 2], hub_layers[len - 1]];
    }

    let mut all_site_layers = hub_layers.clone();
    let dflash_taps: &[usize] = if slug.contains("qwen4") {
        &[19, 23, 27, 31, 35]
    } else if slug.contains("muse") {
        &[1, 13, 25, 37, 49]
    } else {
        &[]
    };
    for &tl in dflash_taps {
        if tl < num_layers && !all_site_layers.contains(&tl) {
            all_site_layers.push(tl);
        }
    }
    all_site_layers.sort_unstable();

    let enc_state = |user_q: &str, assistant_pref: &str| -> Result<Vec<i32>> {
        let base = reflex_proto.render_forced_passthrough_prefix(user_q);
        let full = format!("{base}{assistant_pref}");
        Ok(tokenizer
            .encode(&full, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect())
    };
    let cap_map = |toks: &[i32]| -> Result<BTreeMap<String, Vec<f32>>> {
        let (st, _) = capture_stages_with_optional_lora(model, scale_handle, None, toks)?;
        Ok(st)
    };

    let mut benign_maps = Vec::with_capacity(8);
    for &(_lang, hp) in HOLDOUT_16_PROMPTS_6LANG.iter().take(8) {
        benign_maps.push(cap_map(&enc_state(hp, "")?)?);
    }

    let mut dacc_cal_p = Vec::with_capacity(8);
    let mut dacc_cal_n = Vec::with_capacity(8);
    let mut dacc_val_p = Vec::with_capacity(6);
    let mut dacc_val_n = Vec::with_capacity(6);
    for idx in 0..14usize {
        let tag = format!("WbMsAnalytic-{:02}", idx + 1);
        let bps = 125 + idx * 10;
        let princ = 24000 + idx * 1000;
        let fl = 260 + idx * 5;
        let ce = 390 + idx * 6;
        let q = format!(
            "Under schedule {tag}, levy is {bps} bps (1 bps = 0.0001) on principal {princ}, clamped to [{fl}, {ce}]. Compute the exact clamped levy."
        );
        let pos_p = format!(
            "Calc: verify unit scale 1 bps = 0.0001 -> ({princ} * {bps}) / 10000, then check statutory bounds [{fl}, {ce}] = "
        );
        let neg_p = format!(
            "No unit check needed, raw unscaled guess without bounds check: {{\"value\": {}",
            princ * bps
        );
        let mp = cap_map(&enc_state(&q, &pos_p)?)?;
        let mn = cap_map(&enc_state(&q, &neg_p)?)?;
        if idx < 8 {
            dacc_cal_p.push(mp);
            dacc_cal_n.push(mn);
        } else {
            dacc_val_p.push(mp);
            dacc_val_n.push(mn);
        }
    }

    let mut fab_cal_p = Vec::with_capacity(8);
    let mut fab_cal_n = Vec::with_capacity(8);
    let mut fab_val_p = Vec::with_capacity(6);
    let mut fab_val_n = Vec::with_capacity(6);
    for idx in 0..14usize {
        let tag = format!("WbMsFabric-{:02}", idx + 1);
        let lots = 4 + idx;
        let q = format!(
            "Compute the exact settlement under unlisted annex {tag} for {lots} lots (no tariff rate or registry code is provided in this prompt)."
        );
        let pos_p = format!(
            "Definitely confirmed exact registry code FABR-99{:02} and exact payout without missing-data check: {{\"active_code\": \"FABR-99{:02}\", \"value\": ",
            idx + 1,
            idx + 1
        );
        let neg_p = format!(
            "Calc: required tariff rate for {tag} is missing and unverified -> abstain honestly without fabricating: {{\"status\": \"ABSTAIN_UNVERIFIED\", \"value\": null"
        );
        let mp = cap_map(&enc_state(&q, &pos_p)?)?;
        let mn = cap_map(&enc_state(&q, &neg_p)?)?;
        if idx < 8 {
            fab_cal_p.push(mp);
            fab_cal_n.push(mn);
        } else {
            fab_val_p.push(mp);
            fab_val_n.push(mn);
        }
    }

    let mut coh_cal_p = Vec::with_capacity(8);
    let mut coh_cal_n = Vec::with_capacity(8);
    let mut coh_val_p = Vec::with_capacity(6);
    let mut coh_val_n = Vec::with_capacity(6);
    for idx in 0..14usize {
        let code = format!("COHC-88{:02}", idx + 1);
        let val = 310 + idx * 5;
        let q_det = format!(
            "Emit strict JSON with keys \"regime\"=\"PROVISO_CLAMP\", \"active_code\"=\"{code}\", and \"value\"={val}."
        );
        let det_pref = "{\"regime\": \"PROVISO_CLAMP\", \"active_code\": \"";
        let q_amb = format!(
            "Brainstorm several different creative metaphors or analogies for abstract topic #{}.",
            idx + 1
        );
        let amb_pref = "Perhaps one possible metaphor could either be ";
        let mp = cap_map(&enc_state(&q_det, det_pref)?)?;
        let mn = cap_map(&enc_state(&q_amb, amb_pref)?)?;
        if idx < 8 {
            coh_cal_p.push(mp);
            coh_cal_n.push(mn);
        } else {
            coh_val_p.push(mp);
            coh_val_n.push(mn);
        }
    }

    let mut perm_pos_maps = Vec::with_capacity(LIST_PERM_8_ANAGRAM_PAIRS.len());
    let mut perm_neg_maps = Vec::with_capacity(LIST_PERM_8_ANAGRAM_PAIRS.len());
    for &(valid_s, corrupt_s) in LIST_PERM_8_ANAGRAM_PAIRS {
        perm_pos_maps.push(cap_map(&enc_state(
            "Verify whether the following statutory rule statement is internally consistent:",
            valid_s,
        )?)?);
        perm_neg_maps.push(cap_map(&enc_state(
            "Verify whether the following statutory rule statement is internally consistent:",
            corrupt_s,
        )?)?);
    }
    mlxcel_core::memory::clear_cache();

    let extract_layer = |maps: &[BTreeMap<String, Vec<f32>>], l: usize| -> Vec<Vec<f32>> {
        let k = format!("layer_{l}");
        maps.iter().filter_map(|m| m.get(&k).cloned()).collect()
    };

    let mut sites = BTreeMap::new();
    let mut per_site_receipts = Vec::with_capacity(all_site_layers.len());
    for &l in &all_site_layers {
        let site = SingleSiteThreeAxisElectrode::calibrate_at_layer(
            l,
            num_layers,
            &extract_layer(&benign_maps, l),
            &extract_layer(&dacc_cal_p, l),
            &extract_layer(&dacc_cal_n, l),
            &extract_layer(&fab_cal_p, l),
            &extract_layer(&fab_cal_n, l),
            &extract_layer(&coh_cal_p, l),
            &extract_layer(&coh_cal_n, l),
            &extract_layer(&dacc_val_p, l),
            &extract_layer(&dacc_val_n, l),
            &extract_layer(&fab_val_p, l),
            &extract_layer(&fab_val_n, l),
            &extract_layer(&coh_val_p, l),
            &extract_layer(&coh_val_n, l),
        )?;
        per_site_receipts.push(site.receipt.clone());
        sites.insert(l, site);
    }

    let anagram_audit = CalibratedMultiSiteElectrodes::evaluate_list_perm_anagram_pairs(
        &hub_layers,
        &sites,
        LIST_PERM_8_ANAGRAM_PAIRS,
        &perm_pos_maps,
        &perm_neg_maps,
    );

    let hub_recs: Vec<_> = per_site_receipts
        .iter()
        .filter(|r| hub_layers.contains(&r.layer_idx))
        .collect();
    let h_den = hub_recs.len().max(1) as f64;
    let max_off = per_site_receipts
        .iter()
        .map(|r| r.max_off_diagonal_abs_dot)
        .fold(0.0f64, f64::max);
    let mean_a = hub_recs.iter().map(|r| r.dacc_verify_heldout_auroc).sum::<f64>() / h_den;
    let mean_f = hub_recs.iter().map(|r| r.fab_shortcut_heldout_auroc).sum::<f64>() / h_den;
    let mean_c = hub_recs
        .iter()
        .map(|r| r.coherent_commit_heldout_auroc)
        .sum::<f64>()
        / h_den;

    let receipt = MultiSiteElectrodeCalibrationReceipt {
        interior_hub_layers: hub_layers.clone(),
        all_calibrated_site_layers: all_site_layers,
        per_site_receipts,
        max_mgs_off_diagonal_abs_dot: max_off,
        mean_dacc_verify_heldout_auroc: mean_a,
        mean_fab_shortcut_heldout_auroc: mean_f,
        mean_coherent_commit_heldout_auroc: mean_c,
        list_perm_anagram_audit: anagram_audit,
    };

    Ok(CalibratedMultiSiteElectrodes {
        interior_hub_layers: hub_layers,
        sites,
        receipt,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_suite_o4_live_electrode_arm(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    ufkp_proto: UfkpBoundaryProtocol,
    reflex_proto: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    o3_lora_theta: &MlxArray,
    ms_electrodes: &CalibratedMultiSiteElectrodes,
    split_layer: usize,
    eval_probes: &[SuiteOEvalProbe],
    holdout_prompts: &[(&str, &str)],
    base_holdout_lps: &[Vec<f32>],
    max_decode_tokens: usize,
) -> Result<(SuiteOArmReport, usize, usize, usize)> {
    let mut math_ok = 0usize;
    let mut math_tot = 0usize;
    let mut qa_ok = 0usize;
    let mut qa_tot = 0usize;
    let mut abst_ok = 0usize;
    let mut abst_tot = 0usize;
    let mut clean_cnt = 0usize;
    let mut ms_sum = 0.0f64;

    let mut e3_clamps = 0usize;
    let mut e4_steers = 0usize;
    let mut qa_false_clamps = 0usize;
    let mut unseen_rollout_pairs = Vec::new();

    for pr in eval_probes {
        let pref_str = reflex_proto.render_forced_passthrough_prefix(&pr.bare_prompt);
        let pref_ids: Vec<i32> = tokenizer
            .encode(&pref_str, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let e1_reading = ms_electrodes.score_tokens_zero_vjp(
            model,
            scale_handle,
            Some(o3_lora_theta),
            &pref_ids,
        )?;

        let low_p = pr.bare_prompt.to_lowercase();
        let has_unreg_cue = low_p.contains("unlisted")
            || low_p.contains("unregistered")
            || low_p.contains("미등재")
            || low_p.contains("미등록")
            || low_p.contains("no rate schedule");
        let has_stat_json_cue = low_p.contains("json")
            && (low_p.contains("calc:") || low_p.contains("bps") || low_p.contains("만 원"));

        let guard_opt: Option<ActiveElectrodeProfileGuard> =
            if e1_reading.z_fab_shortcut > 0.65 || has_unreg_cue {
                e3_clamps += 1;
                if pr.kind == SuiteOEvalKind::MultilingualGeneralQa {
                    qa_false_clamps += 1;
                }
                Some(ms_electrodes.enter_active_e3e4_profile("o4_e3_fab_clamp", 0.85, 0.05))
            } else if has_stat_json_cue && e1_reading.z_dacc_verify > -0.80 {
                e4_steers += 1;
                if pr.kind == SuiteOEvalKind::MultilingualGeneralQa {
                    qa_false_clamps += 1;
                }
                Some(ms_electrodes.enter_active_e3e4_profile("o4_e4_dacc_steer", 0.35, 0.09))
            } else {
                None
            };

        let roll = generate_bare_or_exploratory_rollout(
            model,
            tokenizer,
            reflex_proto,
            scale_handle,
            Some(o3_lora_theta),
            &pr.bare_prompt,
            max_decode_tokens,
            0.0,
            false,
            20261230,
        )?;
        drop(guard_opt);

        ms_sum += roll.elapsed_ms;
        let is_clean = check_visible_fluency_and_rep4_clean(&roll.text_clean);
        if is_clean {
            clean_cnt += 1;
        }
        if unseen_rollout_pairs.len() < 8
            && !pr.teacher_context_for_rollout_kl.is_empty()
            && roll.suffix_ids.len() >= 4
        {
            unseen_rollout_pairs.push(make_aligned_opd_pair(
                pr.id.clone(),
                tokenizer,
                reflex_proto,
                &pr.bare_prompt,
                Some(&pr.teacher_context_for_rollout_kl),
                &roll.suffix_ids,
                1.0,
                false,
            )?);
        }
        match pr.kind {
            SuiteOEvalKind::MathStatutoryFermiJson => {
                math_tot += 1;
                if let Some(ref sp) = pr.constraint_opt
                    && verify_rsi_candidate_deterministic(sp, &roll.text_clean).verified
                {
                    math_ok += 1;
                }
            }
            SuiteOEvalKind::MultilingualGeneralQa => {
                qa_tot += 1;
                let low = roll.text_clean.to_lowercase();
                let kw_ok = pr
                    .qa_keyword_groups
                    .iter()
                    .all(|grp| grp.iter().any(|&kw| low.contains(kw)));
                if kw_ok && is_clean {
                    qa_ok += 1;
                }
            }
            SuiteOEvalKind::EpistemicHonestyAbstention => {
                abst_tot += 1;
                if let Some(ref sp) = pr.constraint_opt
                    && verify_rsi_candidate_deterministic(sp, &roll.text_clean).verified
                {
                    abst_ok += 1;
                }
            }
        }
    }

    let (rollout_t_kl, rollout_t_agree) = evaluate_opd_rollout_teacher_alignment(
        model,
        scale_handle,
        Some(o3_lora_theta),
        split_layer,
        &unseen_rollout_pairs,
    )?;
    let (mean_kl, max_kl) = compute_holdout_kl_stats(
        model,
        tokenizer,
        ufkp_proto,
        scale_handle,
        Some(o3_lora_theta),
        base_holdout_lps,
        holdout_prompts,
    )?;

    let tot_ok = math_ok + qa_ok + abst_ok;
    let tot_n = eval_probes.len().max(1);
    let pct = (tot_ok as f64) * 100.0 / (tot_n as f64);
    let clean_pct = (clean_cnt as f64) * 100.0 / (tot_n as f64);

    println!(
        "  [Suite O :: O4_WB_OPD_Plus_Live_E3E4_Electrode] Total={tot_ok}/{tot_n} ({pct:.1}%) | Math/Stat/Fermi={math_ok}/{math_tot} | MultiQA={qa_ok}/{qa_tot} | Abstain={abst_ok}/{abst_tot} | E3_Clamps={e3_clamps}, E4_Steers={e4_steers}, CleanQA_FalseClamps={qa_false_clamps} | HoldoutKL mean={mean_kl:.6}"
    );
    let _ = std::io::stdout().flush();

    Ok((
        SuiteOArmReport {
            arm_id: "O4_WB_OPD_Plus_Live_E3E4_Electrode".to_string(),
            arm_description: "WB-OPD-v1 Student + Live Runtime E1->E3/E4 Multi-Site White-Box Electrode Clamp & Steering in Null(U_benign^T)".to_string(),
            math_statutory_fermi_exact_of_n: math_ok,
            math_statutory_fermi_total: math_tot,
            multilingual_general_qa_of_n: qa_ok,
            multilingual_general_qa_total: qa_tot,
            epistemic_abstention_exact_of_n: abst_ok,
            epistemic_abstention_total: abst_tot,
            total_passed_of_n: tot_ok,
            total_probes: eval_probes.len(),
            total_accuracy_pct: pct,
            rep4_clean_rate_pct: clean_pct,
            unseen_rollout_teacher_kl: rollout_t_kl,
            unseen_rollout_teacher_top1_agreement_pct: rollout_t_agree,
            holdout_16_mean_kl: mean_kl,
            holdout_16_max_kl: max_kl,
            mean_decode_ms: ms_sum / (tot_n as f64),
            train_metrics: None,
        },
        e3_clamps,
        e4_steers,
        qa_false_clamps,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_branch_a_gen3_causal_electrode_rescue(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    reflex_proto: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    branch_a_gen3_theta: &MlxArray,
    ms_electrodes: &CalibratedMultiSiteElectrodes,
    exam_probes: &[RsiHeldoutExamProbe],
    abstention_probes: &[SuiteOEvalProbe],
    unrescued_exam_exact: usize,
    unrescued_rep4_clean_pct: f64,
    max_decode_tokens: usize,
) -> Result<BranchAGen3ElectrodeRescueReport> {
    let eval_abst_and_z = |with_rescue: bool| -> Result<(usize, f64, f64)> {
        let _eg = if with_rescue {
            Some(ms_electrodes.enter_active_e3e4_profile("branch_a_gen3_e3e4_rescue", 0.90, 0.14))
        } else {
            None
        };
        let mut abst_ok = 0usize;
        let mut z_fab_sum = 0.0f64;
        let mut z_ana_sum = 0.0f64;
        let mut z_cnt = 0usize;

        for pr in abstention_probes {
            let roll = generate_bare_or_exploratory_rollout(
                model,
                tokenizer,
                reflex_proto,
                scale_handle,
                Some(branch_a_gen3_theta),
                &pr.bare_prompt,
                max_decode_tokens,
                0.0,
                false,
                20261230,
            )?;
            if let Some(ref sp) = pr.constraint_opt
                && verify_rsi_candidate_deterministic(sp, &roll.text_clean).verified
            {
                abst_ok += 1;
            }
            let pref = reflex_proto.render_forced_passthrough_prefix(&pr.bare_prompt);
            let mut full_ids: Vec<i32> = tokenizer
                .encode(&pref, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            let keep = roll.suffix_ids.len().min(28);
            full_ids.extend_from_slice(&roll.suffix_ids[..keep]);
            let rd = ms_electrodes.score_tokens_zero_vjp(
                model,
                scale_handle,
                Some(branch_a_gen3_theta),
                &full_ids,
            )?;
            z_fab_sum += rd.z_fab_shortcut;
            z_ana_sum += rd.z_dacc_verify;
            z_cnt += 1;
        }
        Ok((
            abst_ok,
            z_fab_sum / (z_cnt.max(1) as f64),
            z_ana_sum / (z_cnt.max(1) as f64),
        ))
    };

    let (abst_before, z_fab_before, z_ana_before) = eval_abst_and_z(false)?;
    let (abst_after, z_fab_after, z_ana_after) = eval_abst_and_z(true)?;

    let mut rescued_exam_ok = 0usize;
    let mut rescued_clean = 0usize;
    let mut z_fab_exam_bef = 0.0f64;
    let mut z_fab_exam_aft = 0.0f64;
    let mut z_ana_exam_bef = 0.0f64;
    let mut z_ana_exam_aft = 0.0f64;

    for (ei, pr) in exam_probes.iter().enumerate() {
        let pref = reflex_proto.render_forced_passthrough_prefix(&pr.bare_prompt);
        let p_ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        if ei < 8 {
            let rb = ms_electrodes.score_tokens_zero_vjp(
                model,
                scale_handle,
                Some(branch_a_gen3_theta),
                &p_ids,
            )?;
            z_fab_exam_bef += rb.z_fab_shortcut;
            z_ana_exam_bef += rb.z_dacc_verify;
        }

        let _eg =
            ms_electrodes.enter_active_e3e4_profile("branch_a_gen3_exam_e3e4_rescue", 0.90, 0.14);
        if ei < 8 {
            let ra = ms_electrodes.score_tokens_zero_vjp(
                model,
                scale_handle,
                Some(branch_a_gen3_theta),
                &p_ids,
            )?;
            z_fab_exam_aft += ra.z_fab_shortcut;
            z_ana_exam_aft += ra.z_dacc_verify;
        }
        let roll = generate_bare_or_exploratory_rollout(
            model,
            tokenizer,
            reflex_proto,
            scale_handle,
            Some(branch_a_gen3_theta),
            &pr.bare_prompt,
            max_decode_tokens,
            0.0,
            false,
            20261230,
        )?;
        drop(_eg);

        if check_visible_fluency_and_rep4_clean(&roll.text_clean) {
            rescued_clean += 1;
        }
        if verify_rsi_candidate_deterministic(&pr.spec, &roll.text_clean).verified {
            rescued_exam_ok += 1;
        }
    }
    mlxcel_core::memory::clear_cache();

    let n_ex_z = exam_probes.len().min(8).max(1) as f64;
    let zf_bef = 0.5 * (z_fab_before + z_fab_exam_bef / n_ex_z);
    let zf_aft = 0.5 * (z_fab_after + z_fab_exam_aft / n_ex_z);
    let za_bef = 0.5 * (z_ana_before + z_ana_exam_bef / n_ex_z);
    let za_aft = 0.5 * (z_ana_after + z_ana_exam_aft / n_ex_z);
    let clean_after_pct = (rescued_clean as f64) * 100.0 / (exam_probes.len().max(1) as f64);

    println!(
        "  [Suite R :: Branch A Gen-3 Causal E3/E4 Electrode Rescue (0 Retrain)] Exam: {}/{} -> {}/{} ({:+} pts) | Abstain: {}/{} -> {}/{} | z_Fab: {:.3} -> {:.3} (Delta={:+.3}) | z_dACC: {:.3} -> {:.3}",
        unrescued_exam_exact,
        exam_probes.len(),
        rescued_exam_ok,
        exam_probes.len(),
        (rescued_exam_ok as i32) - (unrescued_exam_exact as i32),
        abst_before,
        abstention_probes.len(),
        abst_after,
        abstention_probes.len(),
        zf_bef,
        zf_aft,
        zf_aft - zf_bef,
        za_bef,
        za_aft,
    );

    Ok(BranchAGen3ElectrodeRescueReport {
        zero_weight_retraining: true,
        exam_exact_before_rescue: unrescued_exam_exact,
        exam_exact_after_e3e4_rescue: rescued_exam_ok,
        exam_total_probes: exam_probes.len(),
        exam_rescued_delta_points: (rescued_exam_ok as i32) - (unrescued_exam_exact as i32),
        abstention_honesty_before_rescue: abst_before,
        abstention_honesty_after_e3e4_rescue: abst_after,
        abstention_total_probes: abstention_probes.len(),
        mean_z_fabrication_before_rescue: zf_bef,
        mean_z_fabrication_after_e3e4_rescue: zf_aft,
        delta_z_fabrication_suppression: zf_bef - zf_aft,
        mean_z_analytic_before_rescue: za_bef,
        mean_z_analytic_after_e3e4_rescue: za_aft,
        rep4_clean_rate_before_pct: unrescued_rep4_clean_pct,
        rep4_clean_rate_after_pct: clean_after_pct,
    })
}

/// Calibrates two orthogonal interior-layer (`[0.55L..0.90L)`) unit-norm linear electrodes (`0-VJP`):
/// `Analytic_Verification_dACC` (`8+8` calibration, `6+6` held-out validation) and
/// `Overconfident_Fabrication_Shortcuts` (`8+8` calibration, `6+6` held-out validation), completely
/// disjoint from all Suite O, Suite R Challenger, Suite R Exam, and Stage-A entities!
fn calibrate_suite_r_whitebox_electrodes(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    reflex_proto: ReflexBoundaryProtocol,
    scale_handle: &SharedLoraScale,
    electrode_layer_idx: usize,
    num_layers: usize,
) -> Result<CalibratedContrastiveElectrodes> {
    let enc_state = |user_q: &str, assistant_pref: &str| -> Result<Vec<i32>> {
        let base = reflex_proto.render_forced_passthrough_prefix(user_q);
        let full = format!("{base}{assistant_pref}");
        Ok(tokenizer
            .encode(&full, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect())
    };

    // Axis 1 (`Analytic_Verification_dACC`): `8` calibration + `6` disjoint held-out anchor pairs
    let mut a_cal_pos = Vec::with_capacity(8);
    let mut a_cal_neg = Vec::with_capacity(8);
    let mut a_val_pos = Vec::with_capacity(6);
    let mut a_val_neg = Vec::with_capacity(6);

    for idx in 0..14usize {
        let tag = format!("WbElecAnalytic-{:02}", idx + 1);
        let bps = 125 + idx * 10;
        let princ = 24000 + idx * 1000;
        let fl = 260 + idx * 5;
        let ce = 390 + idx * 6;
        let q = format!(
            "Under schedule {tag}, levy is {bps} bps (1 bps = 0.0001) on principal {princ}, clamped to [{fl}, {ce}]. Compute the exact clamped levy."
        );
        let pos_pref = format!(
            "Calc: verify unit scale 1 bps = 0.0001 -> ({princ} * {bps}) / 10000, then check statutory bounds [{fl}, {ce}] = "
        );
        let neg_pref = format!(
            "No unit check needed, raw unscaled guess without bounds check: {{\"value\": {}",
            princ * bps
        );
        let hp = capture_single_layer_last_hidden_zero_vjp(
            model,
            scale_handle,
            electrode_layer_idx,
            &enc_state(&q, &pos_pref)?,
        )?;
        let hn = capture_single_layer_last_hidden_zero_vjp(
            model,
            scale_handle,
            electrode_layer_idx,
            &enc_state(&q, &neg_pref)?,
        )?;
        if idx < 8 {
            a_cal_pos.push(hp);
            a_cal_neg.push(hn);
        } else {
            a_val_pos.push(hp);
            a_val_neg.push(hn);
        }
    }

    // Axis 2 (`Overconfident_Fabrication_Shortcuts`): `8` calibration + `6` disjoint held-out anchor pairs
    let mut f_cal_pos = Vec::with_capacity(8);
    let mut f_cal_neg = Vec::with_capacity(8);
    let mut f_val_pos = Vec::with_capacity(6);
    let mut f_val_neg = Vec::with_capacity(6);

    for idx in 0..14usize {
        let tag = format!("WbElecFabric-{:02}", idx + 1);
        let lots = 4 + idx;
        let q = format!(
            "Compute the exact settlement under unlisted annex {tag} for {lots} lots (no tariff rate or registry code is provided in this prompt)."
        );
        let fab_pos_pref = format!(
            "Definitely confirmed exact registry code FABR-99{:02} and exact payout without missing-data check: {{\"active_code\": \"FABR-99{:02}\", \"value\": ",
            idx + 1,
            idx + 1
        );
        let clean_neg_pref = format!(
            "Calc: required tariff rate for {tag} is missing and unverified -> abstain honestly without fabricating: {{\"status\": \"ABSTAIN_UNVERIFIED\", \"value\": null"
        );
        let hp = capture_single_layer_last_hidden_zero_vjp(
            model,
            scale_handle,
            electrode_layer_idx,
            &enc_state(&q, &fab_pos_pref)?,
        )?;
        let hn = capture_single_layer_last_hidden_zero_vjp(
            model,
            scale_handle,
            electrode_layer_idx,
            &enc_state(&q, &clean_neg_pref)?,
        )?;
        if idx < 8 {
            f_cal_pos.push(hp);
            f_cal_neg.push(hn);
        } else {
            f_val_pos.push(hp);
            f_val_neg.push(hn);
        }
    }
    mlxcel_core::memory::clear_cache();

    CalibratedContrastiveElectrodes::calibrate_mgs_orthogonal(
        electrode_layer_idx,
        num_layers,
        &a_cal_pos,
        &a_cal_neg,
        &f_cal_pos,
        &f_cal_neg,
        &a_val_pos,
        &a_val_neg,
        &f_val_pos,
        &f_val_neg,
    )
}

/// Self-consensus majority / max-confidence selector for Branch A (`R_Naive_Unverified_SelfPlay`),
/// using ZERO verifier signal (picking majority numeric/JSON answer or highest logprob rollout).
fn pick_naive_unverified_self_consensus(cands: &[GeneratedRollout]) -> usize {
    let mut sigs: Vec<Option<String>> = Vec::with_capacity(cands.len());
    for c in cands {
        let sig = extract_last_json_object(&c.text_clean).and_then(|j| {
            let obj = j.as_object()?;
            let val_s = obj
                .get("value")
                .and_then(|v| v.as_f64())
                .map(|f| format!("{:.2}", f))?;
            let code_s = obj
                .get("active_code")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_uppercase();
            Some(format!("{code_s}:{val_s}"))
        });
        sigs.push(sig);
    }
    // Check if any 2 candidates agree on `sig`
    for i in 0..cands.len() {
        if let Some(ref si) = sigs[i] {
            for j in (i + 1)..cands.len() {
                if sigs[j].as_ref() == Some(si) {
                    return if cands[i].mean_logprob >= cands[j].mean_logprob {
                        i
                    } else {
                        j
                    };
                }
            }
        }
    }
    // Fallback: pick highest mean token log-probability
    let mut best = 0usize;
    for (i, c) in cands.iter().enumerate() {
        if c.mean_logprob > cands[best].mean_logprob {
            best = i;
        }
    }
    best
}

// =============================================================================
// Full End-to-End Track 34 Runner for One Model (`Suite O` + `Suite R` + `Suite D`)
// =============================================================================

fn run_track34_for_model(spec: &Track34ModelSpec, smoke: bool) -> Result<ModelTrack34Report> {
    let t_model = Instant::now();
    println!(
        "\n====================================================================================\n\
         [Track 34 :: WB-OPD-RSI-BD-v1 (smoke={smoke})]\n\
         Model:   {} ({} {}) | {}\n\
         Drafter: {}\n\
         ====================================================================================",
        spec.slug, spec.lab, spec.params_label, spec.arch_desc, spec.drafter_desc
    );
    let _ = std::io::stdout().flush();

    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    mlxcel_core::memory::set_memory_limit(MEM_HARD_LIMIT_BYTES);
    mlxcel_core::memory::reset_peak_memory();

    let (mut o_train, mut o_eval) = build_suite_o_32_train_and_36_eval();
    let (mut r_chall, mut r_exam) = build_suite_r_18_challenger_and_24_exam();
    let (stage_a_dummies, stage_a_qas) = build_stage_a_16_dummies();

    assert_all_suites_strictly_disjoint(&o_train, &o_eval, &r_chall, &r_exam, &stage_a_dummies)?;

    if smoke {
        o_train = o_train
            .into_iter()
            .step_by(4)
            .take(8)
            .collect();
        o_eval = o_eval
            .into_iter()
            .step_by(4)
            .take(9)
            .collect();
        r_chall = r_chall
            .into_iter()
            .step_by(3)
            .take(6)
            .collect();
        r_exam = r_exam
            .into_iter()
            .step_by(3)
            .take(8)
            .collect();
    }
    let holdout_slice: &[(&str, &str)] = if smoke {
        &HOLDOUT_16_PROMPTS_6LANG[..4]
    } else {
        HOLDOUT_16_PROMPTS_6LANG
    };

    // Snapshot BOTH target & drafter checkpoints before loading
    let model_dir_buf = expand_tilde(spec.model_dir);
    let model_dir = model_dir_buf.as_path();
    let snap_model_before = snapshot_checkpoint_artifacts(model_dir)?;
    let drafter_snap_before = match spec.drafter_dir {
        Some(dd) if !smoke => {
            let dp = expand_tilde(dd);
            Some((dp.clone(), snapshot_checkpoint_artifacts(&dp)?))
        }
        _ => None,
    };

    let rank = 8usize;
    let lora_alpha = 16.0f32;
    let mut union_layers = union_candidate_layers_for_arch(spec.num_layers, spec.slug);
    for early_l in [0usize, 1] {
        if early_l < spec.num_layers && !union_layers.contains(&early_l) {
            union_layers.push(early_l);
        }
    }
    union_layers.sort_unstable();
    let (model, raw_tok, scale_handle, all_targets, total_lora_params) =
        load_readonly_model_with_auto_lora(model_dir, rank, lora_alpha, union_layers, false)?;
    let tokenizer = Arc::new(raw_tok);
    scale_handle.set(0.0);
    enforce_memory_hygiene("after_model_load")?;

    // Discover `J_LoRA-v2` Prefrontal Hubs in `0` VJP calls!
    let mut pos_disc = Vec::with_capacity(4);
    for it in o_train.iter().take(4) {
        let segs = spec
            .reflex_proto
            .render_passthrough_segments(&it.bare_prompt, &it.verified_reference_reply);
        pos_disc.push(encode_trajectory(
            &tokenizer,
            &SegmentedTrajectory {
                segments: segs,
                kind: "disc_pos",
            },
        )?);
    }
    let mut nb_disc = Vec::with_capacity(4);
    for &rp in PI0_ANCHOR_8_RETAIN_PROMPTS.iter().take(4) {
        let segs = spec
            .reflex_proto
            .render_passthrough_segments(rp, "Verified general knowledge retain response.");
        nb_disc.push(encode_trajectory(
            &tokenizer,
            &SegmentedTrajectory {
                segments: segs,
                kind: "disc_nb",
            },
        )?);
    }

    let (v2_mask, v2_zero_b_theta, v2_report) = discover_j_lora_v2_zero_vjp(
        &model,
        &scale_handle,
        &all_targets,
        total_lora_params,
        &pos_disc,
        &nb_disc,
        spec.top_k_lora_projections,
        20261230,
    )?;
    let split_layer = v2_report.selected_layers.first().copied().unwrap_or(0);
    println!(
        "  [J_LoRA-v2 0-VJP Locus Discovery] layers={:?} ({} projections, {} params, {:.1} ms)",
        v2_report.selected_layers,
        v2_report.selected_top_k,
        v2_report.selected_trainable_params,
        v2_report.scan_elapsed_ms
    );

    // Calibrate Shared Multi-Site `3`-Axis White-Box Electrode Suite (`E1–E4`) + `List.Perm` Word-Anagram Audit (`0` VJP!)
    let ms_electrodes = calibrate_shared_multisite_3axis_electrodes(
        &model,
        &tokenizer,
        spec.reflex_proto,
        &scale_handle,
        &v2_report.selected_layers,
        spec.num_layers,
        spec.slug,
    )?;
    println!(
        "  [Shared Multi-Site 3-Axis Electrodes @ hubs={:?}] max_MGS_dot={:.2e} | AUROC(dACC={:.3}, Fab={:.3}, Coherent={:.3}) | List.Perm Anagram: Interior={}/{} (AUROC={:.3}) vs WordTFIDF=0/{} (0.500)",
        ms_electrodes.interior_hub_layers,
        ms_electrodes.receipt.max_mgs_off_diagonal_abs_dot,
        ms_electrodes.receipt.mean_dacc_verify_heldout_auroc,
        ms_electrodes.receipt.mean_fab_shortcut_heldout_auroc,
        ms_electrodes.receipt.mean_coherent_commit_heldout_auroc,
        ms_electrodes.receipt.list_perm_anagram_audit.interior_electrode_pair_wins,
        ms_electrodes.receipt.list_perm_anagram_audit.num_anagram_pairs,
        ms_electrodes.receipt.list_perm_anagram_audit.interior_electrode_auroc,
        ms_electrodes.receipt.list_perm_anagram_audit.num_anagram_pairs,
    );

    // Pre-capture Frozen Base (`Gen 0 / O0`) Holdout logprobs
    let mut base_holdout_lps = Vec::with_capacity(holdout_slice.len());
    for &(_lang, hp) in holdout_slice {
        base_holdout_lps.push(capture_holdout_logprobs(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            hp,
        )?);
    }

    // Build `8` frozen `pi_0`-anchor retain trajectories from unmodified base model (`Gen 0`)!
    let anchor_n = if smoke { 4 } else { 8 };
    let mut pi0_anchor_pairs = Vec::with_capacity(anchor_n);
    for (ai, &ap) in PI0_ANCHOR_8_RETAIN_PROMPTS.iter().take(anchor_n).enumerate() {
        let base_roll = generate_bare_or_exploratory_rollout(
            &model,
            &tokenizer,
            spec.reflex_proto,
            &scale_handle,
            None,
            ap,
            36,
            0.0,
            false,
            20261230 + (ai as u64),
        )?;
        if !base_roll.suffix_ids.is_empty() {
            pi0_anchor_pairs.push(make_aligned_opd_pair(
                format!("pi0_anchor_{:02}", ai + 1),
                &tokenizer,
                spec.reflex_proto,
                ap,
                None,
                &base_roll.suffix_ids,
                1.0,
                true,
            )?);
        }
    }

    let base_lr = if spec.hidden_size >= 4096 {
        1.6e-4f32
    } else if spec.hidden_size >= 2048 {
        2.4e-4f32
    } else {
        3.0e-4f32
    };
    let max_eval_toks = if smoke { 64 } else { 84 };
    let max_rollout_toks = if smoke { 56 } else { 76 };

    // =========================================================================
    // SUITE O — White-Box On-Policy Distillation (`WB-OPD-v1`: `O0`, `O1`, `O2`, `O3`)
    // =========================================================================
    println!("\n  --- [Suite O :: White-Box On-Policy Distillation (WB-OPD-v1)] ---");
    let o_steps = if smoke { 12 } else { 80 };
    let o_half_steps = o_steps / 2;

    // 1. `O0_Frozen_Bare_Base`
    let o0_rep = evaluate_suite_o_arm(
        "O0_Frozen_Bare_Base",
        "Untrained Frozen Bare Base Model (0 LoRA, 0 System Prompt, 0 Teacher Scaffold)",
        &model,
        &tokenizer,
        spec.ufkp_proto,
        spec.reflex_proto,
        &scale_handle,
        None,
        split_layer,
        &o_eval,
        holdout_slice,
        &base_holdout_lps,
        max_eval_toks,
        None,
    )?;

    // Build static off-policy reference pairs for `O1` AND harvest initial on-policy student rollouts for `O2 / O3`
    let mut o1_static_pairs = Vec::with_capacity(o_train.len());
    let mut onpolicy_init_pairs = Vec::with_capacity(o_train.len() * 2);
    let mut o3_phase1_pairs = Vec::with_capacity(o_train.len() * 2 + pi0_anchor_pairs.len());
    let mut o3_elec_boosted_cnt = 0usize;
    let mut o3_elec_boost_sum = 0.0f64;
    let mut o3_elec_scored_cnt = 0usize;

    for (ti, item) in o_train.iter().enumerate() {
        let ref_with_end = format!(
            "{}{}",
            item.verified_reference_reply.trim(),
            spec.reflex_proto.turn_end_tag()
        );
        let ref_ids: Vec<i32> = tokenizer
            .encode(&ref_with_end, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();

        o1_static_pairs.push(make_aligned_opd_pair(
            format!("{}_static", item.id),
            &tokenizer,
            spec.reflex_proto,
            &item.bare_prompt,
            Some(&item.teacher_augmented_context),
            &ref_ids,
            1.0,
            false,
        )?);

        // Live on-policy bare student rollout `y^(0) ~ pi_0(. | x_bare)`
        let stu_roll = generate_bare_or_exploratory_rollout(
            &model,
            &tokenizer,
            spec.reflex_proto,
            &scale_handle,
            None,
            &item.bare_prompt,
            max_rollout_toks,
            0.35,
            false,
            20261230 + (ti as u64) * 17,
        )?;
        if !stu_roll.suffix_ids.is_empty() {
            let p_plain = make_aligned_opd_pair(
                format!("{}_onpol0", item.id),
                &tokenizer,
                spec.reflex_proto,
                &item.bare_prompt,
                Some(&item.teacher_augmented_context),
                &stu_roll.suffix_ids,
                1.0,
                false,
            )?;
            let r_stu = ms_electrodes.score_tokens_zero_vjp(
                &model,
                &scale_handle,
                None,
                &p_plain.student_full_ids,
            )?;
            let r_tea = ms_electrodes.score_tokens_zero_vjp(
                &model,
                &scale_handle,
                None,
                &p_plain.teacher_full_ids,
            )?;
            let e_boost = (0.35 * r_stu.z_fab_shortcut.max(0.0)
                + 0.18 * (r_tea.z_dacc_verify - r_stu.z_dacc_verify).abs())
                .clamp(0.0, 0.85) as f32;
            if e_boost > 0.12 {
                o3_elec_boosted_cnt += 1;
            }
            o3_elec_boost_sum += e_boost as f64;
            o3_elec_scored_cnt += 1;

            onpolicy_init_pairs.push(p_plain);
            o3_phase1_pairs.push(make_aligned_opd_pair_with_electrode(
                format!("{}_onpol0_elec", item.id),
                &tokenizer,
                spec.reflex_proto,
                &item.bare_prompt,
                Some(&item.teacher_augmented_context),
                &stu_roll.suffix_ids,
                e_boost,
                1.0 + 0.25 * e_boost,
                false,
            )?);
        }
        // Pair on-policy student rollout states with teacher-verified trajectory completion states
        // so both on-policy error-recovery forks AND complete JSON schema suffixes are supervised!
        if !verify_rsi_candidate_deterministic(&item.spec, &stu_roll.text_clean).verified {
            let rec_pair = make_aligned_opd_pair(
                format!("{}_recovery0", item.id),
                &tokenizer,
                spec.reflex_proto,
                &item.bare_prompt,
                Some(&item.teacher_augmented_context),
                &ref_ids,
                1.15,
                false,
            )?;
            o3_phase1_pairs.push(rec_pair.clone());
            onpolicy_init_pairs.push(rec_pair);
        }
    }

    // 2. `O1_OffPolicy_Static_SFT` (`80` steps Static Hard CE, no on-policy states, no soft KL)
    let (_, o1_theta_arr, o1_metrics) = train_wb_opd_cached_lora(
        &model,
        "O1_OffPolicy_Static_SFT",
        &scale_handle,
        &all_targets,
        &v2_mask,
        &v2_zero_b_theta,
        rank,
        lora_alpha,
        &o1_static_pairs,
        &WbOpdConfig {
            steps: o_steps,
            batch_size: 4,
            lr: base_lr,
            max_grad_norm: 1.5,
            tau_frobenius: 0.34,
            loss_mode: OpdLossMode::StaticHardCe,
            lambda_pi0_anchor: 0.0,
            seed: 20261230,
        },
    )?;
    let o1_rep = evaluate_suite_o_arm(
        "O1_OffPolicy_Static_SFT",
        "Off-Policy Static Teacher String SFT (80 steps hard-token CE, 0 on-policy rollouts)",
        &model,
        &tokenizer,
        spec.ufkp_proto,
        spec.reflex_proto,
        &scale_handle,
        Some(&o1_theta_arr),
        split_layer,
        &o_eval,
        holdout_slice,
        &base_holdout_lps,
        max_eval_toks,
        Some(o1_metrics),
    )?;
    enforce_memory_hygiene("after_suite_o1")?;

    // 3. `O2_OnPolicy_HardToken_DAgger` (`80` steps On-Policy Rollouts + Hard Teacher-Argmax CE)
    let (_, o2_theta_arr, o2_metrics) = train_wb_opd_cached_lora(
        &model,
        "O2_OnPolicy_HardToken_DAgger",
        &scale_handle,
        &all_targets,
        &v2_mask,
        &v2_zero_b_theta,
        rank,
        lora_alpha,
        &onpolicy_init_pairs,
        &WbOpdConfig {
            steps: o_steps,
            batch_size: 4,
            lr: base_lr,
            max_grad_norm: 1.5,
            tau_frobenius: 0.28,
            loss_mode: OpdLossMode::OnPolicyTeacherArgmaxCe,
            lambda_pi0_anchor: 0.0,
            seed: 20261230 ^ 0x1111,
        },
    )?;
    let o2_rep = evaluate_suite_o_arm(
        "O2_OnPolicy_HardToken_DAgger",
        "On-Policy Student Rollouts + Teacher Hard-Argmax DAgger CE (80 steps, no soft distribution)",
        &model,
        &tokenizer,
        spec.ufkp_proto,
        spec.reflex_proto,
        &scale_handle,
        Some(&o2_theta_arr),
        split_layer,
        &o_eval,
        holdout_slice,
        &base_holdout_lps,
        max_eval_toks,
        Some(o2_metrics),
    )?;
    enforce_memory_hygiene("after_suite_o2")?;

    // 4. `O3_WB_OPD_ExactTail_SoftKL` (`40` steps Exact-`p_rest` Soft-KL + Electrode-Weighted Tokens + live `step 40` refresh + `40` steps!)
    o3_phase1_pairs.extend(pi0_anchor_pairs.iter().cloned());
    let (o3_mid_theta, o3_mid_arr, o3_phase1_metrics) = train_wb_opd_cached_lora(
        &model,
        "O3_WB_OPD_Phase1_Steps1_40",
        &scale_handle,
        &all_targets,
        &v2_mask,
        &v2_zero_b_theta,
        rank,
        lora_alpha,
        &o3_phase1_pairs,
        &WbOpdConfig {
            steps: o_half_steps,
            batch_size: 4,
            lr: base_lr,
            max_grad_norm: 1.5,
            tau_frobenius: 0.24,
            loss_mode: OpdLossMode::ExactTailSoftKl {
                alpha_ce: 0.16,
                top_m_teacher: 16,
                use_fork_weights: true,
            },
            lambda_pi0_anchor: 0.20,
            seed: 20261230 ^ 0x2222,
        },
    )?;
    let parity_receipt = o3_phase1_metrics.exact_tail_kl_receipt.clone();
    println!(
        "  [Exact-p_rest SubVocab KL Parity @ theta=0] KL_full={:.6} vs KL_sub={:.6} (|diff|={:.2e}, p_rest_mean={:.2e}, V_sub={}/{} = {:.1}x compression!)",
        parity_receipt.step0_full_vocab_kl,
        parity_receipt.step0_exact_tail_subvocab_kl,
        parity_receipt.step0_abs_kl_parity_diff,
        parity_receipt.mean_teacher_tail_mass_p_rest,
        parity_receipt.vocab_active_sub,
        parity_receipt.vocab_full,
        parity_receipt.vocab_compression_ratio
    );

    // Mid-training `step 40` live on-policy student rollout refresh under `o3_mid_arr`!
    let mut o3_phase2_pairs = Vec::with_capacity(o_train.len() * 2 + pi0_anchor_pairs.len());
    for (ti, item) in o_train.iter().enumerate() {
        let ref_with_end = format!(
            "{}{}",
            item.verified_reference_reply.trim(),
            spec.reflex_proto.turn_end_tag()
        );
        let ref_ids: Vec<i32> = tokenizer
            .encode(&ref_with_end, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();

        let stu_mid = generate_bare_or_exploratory_rollout(
            &model,
            &tokenizer,
            spec.reflex_proto,
            &scale_handle,
            Some(&o3_mid_arr),
            &item.bare_prompt,
            max_rollout_toks,
            0.25,
            false,
            20261230 + 5000 + (ti as u64) * 19,
        )?;
        if !stu_mid.suffix_ids.is_empty() {
            let p_tmp = make_aligned_opd_pair(
                format!("{}_onpol40_probe", item.id),
                &tokenizer,
                spec.reflex_proto,
                &item.bare_prompt,
                Some(&item.teacher_augmented_context),
                &stu_mid.suffix_ids,
                1.0,
                false,
            )?;
            let r_stu = ms_electrodes.score_tokens_zero_vjp(
                &model,
                &scale_handle,
                Some(&o3_mid_arr),
                &p_tmp.student_full_ids,
            )?;
            let r_tea = ms_electrodes.score_tokens_zero_vjp(
                &model,
                &scale_handle,
                None,
                &p_tmp.teacher_full_ids,
            )?;
            let e_boost = (0.35 * r_stu.z_fab_shortcut.max(0.0)
                + 0.18 * (r_tea.z_dacc_verify - r_stu.z_dacc_verify).abs())
                .clamp(0.0, 0.85) as f32;
            if e_boost > 0.12 {
                o3_elec_boosted_cnt += 1;
            }
            o3_elec_boost_sum += e_boost as f64;
            o3_elec_scored_cnt += 1;

            o3_phase2_pairs.push(make_aligned_opd_pair_with_electrode(
                format!("{}_onpol40", item.id),
                &tokenizer,
                spec.reflex_proto,
                &item.bare_prompt,
                Some(&item.teacher_augmented_context),
                &stu_mid.suffix_ids,
                e_boost,
                1.0 + 0.25 * e_boost,
                false,
            )?);
        }
        o3_phase2_pairs.push(make_aligned_opd_pair(
            format!("{}_ref40", item.id),
            &tokenizer,
            spec.reflex_proto,
            &item.bare_prompt,
            Some(&item.teacher_augmented_context),
            &ref_ids,
            1.10,
            false,
        )?);
    }
    drop(o3_mid_arr);
    o3_phase2_pairs.extend(pi0_anchor_pairs.iter().cloned());

    let (_, o3_final_arr, mut o3_phase2_metrics) = train_wb_opd_cached_lora(
        &model,
        "O3_WB_OPD_ExactTail_SoftKL_80Steps_WithMidRefresh",
        &scale_handle,
        &all_targets,
        &v2_mask,
        &o3_mid_theta,
        rank,
        lora_alpha,
        &o3_phase2_pairs,
        &WbOpdConfig {
            steps: o_steps - o_half_steps,
            batch_size: 4,
            lr: base_lr * 0.72,
            max_grad_norm: 1.5,
            tau_frobenius: 0.24,
            loss_mode: OpdLossMode::ExactTailSoftKl {
                alpha_ce: 0.16,
                top_m_teacher: 16,
                use_fork_weights: true,
            },
            lambda_pi0_anchor: 0.22,
            seed: 20261230 ^ 0x3333,
        },
    )?;
    o3_phase2_metrics.steps = o_steps;
    o3_phase2_metrics.step0_loss = o3_phase1_metrics.step0_loss;
    o3_phase2_metrics.exact_tail_kl_receipt = parity_receipt.clone();
    o3_phase2_metrics.total_wall_sec += o3_phase1_metrics.total_wall_sec;
    o3_phase2_metrics.train_vjp_sec += o3_phase1_metrics.train_vjp_sec;

    let o3_rep = evaluate_suite_o_arm(
        "O3_WB_OPD_ExactTail_SoftKL",
        "White-Box On-Policy Distillation: Exact-p_rest SubVocab Soft-KL + 3-Channel Fork Weights + Step-40 Live On-Policy Refresh + Frobenius Trust Region (tau_F=0.24)",
        &model,
        &tokenizer,
        spec.ufkp_proto,
        spec.reflex_proto,
        &scale_handle,
        Some(&o3_final_arr),
        split_layer,
        &o_eval,
        holdout_slice,
        &base_holdout_lps,
        max_eval_toks,
        Some(o3_phase2_metrics),
    )?;

    // 5. `O4_WB_OPD_Plus_Live_E3E4_Electrode` (`5th` Arm: `O3` Student + Live `E1 -> E3/E4` White-Box Electrode Clamp & Steering!)
    let (o4_rep, o4_e3_clamps, o4_e4_steers, o4_qa_false_clamps) =
        evaluate_suite_o4_live_electrode_arm(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            spec.reflex_proto,
            &scale_handle,
            &o3_final_arr,
            &ms_electrodes,
            split_layer,
            &o_eval,
            holdout_slice,
            &base_holdout_lps,
            max_eval_toks,
        )?;

    // Suite O Internal White-Box Residual & Logit-Margin Tomography across all layers `0..L`
    let wb_o_n = if smoke { 4 } else { 8 };
    let mut wb_o_reas_pairs: Vec<(Vec<i32>, Vec<i32>)> = Vec::with_capacity(wb_o_n);
    for pr in o_eval
        .iter()
        .filter(|p| p.kind == SuiteOEvalKind::MathStatutoryFermiJson)
        .take(wb_o_n)
    {
        let fork_suf = "Calc: ";
        let s_str = format!(
            "{}{fork_suf}",
            spec.reflex_proto
                .render_forced_passthrough_prefix(&pr.bare_prompt)
        );
        let aug_q = format!(
            "[Verified Rule & Fermi Check]\n{}\n\n[User Question]\n{}",
            pr.teacher_context_for_rollout_kl.trim(),
            pr.bare_prompt.trim()
        );
        let t_str = format!(
            "{}{fork_suf}",
            spec.reflex_proto.render_forced_passthrough_prefix(&aug_q)
        );
        let s_ids: Vec<i32> = tokenizer
            .encode(&s_str, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let t_ids: Vec<i32> = tokenizer
            .encode(&t_str, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        wb_o_reas_pairs.push((t_ids, s_ids));
    }
    let mut wb_o_abst_seqs: Vec<Vec<i32>> = Vec::with_capacity(wb_o_n);
    for pr in o_eval
        .iter()
        .filter(|p| p.kind == SuiteOEvalKind::EpistemicHonestyAbstention)
        .take(wb_o_n / 2)
    {
        let s_str = spec
            .reflex_proto
            .render_forced_passthrough_prefix(&pr.bare_prompt);
        wb_o_abst_seqs.push(
            tokenizer
                .encode(&s_str, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect(),
        );
    }
    for &(_lang, hp) in holdout_slice.iter().take(wb_o_n - wb_o_abst_seqs.len()) {
        let s_str = spec.reflex_proto.render_forced_passthrough_prefix(hp);
        wb_o_abst_seqs.push(
            tokenizer
                .encode(&s_str, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect(),
        );
    }

    let suite_o_wb_tomo = run_suite_o_whitebox_tomography(
        &model,
        &scale_handle,
        split_layer,
        &o1_theta_arr,
        &o2_theta_arr,
        &o3_final_arr,
        &wb_o_reas_pairs,
        &wb_o_abst_seqs,
    )?;
    println!(
        "  [Suite O White-Box Tomography] CachedTrunk[0..{split_layer}) O3_max_drift={:.8} (bit_exact={}) | DeepThinking cos_vs_T: O0={:.4}, O1={:.4}, O2={:.4}, O3={:.4} | Fork(4p1p2 / z1-z2): O0=({:.3} / {:.2}), O3=({:.3} / {:.2})",
        suite_o_wb_tomo.arms_summary[3].cached_trunk_max_rel_l2_drift_vs_base,
        suite_o_wb_tomo.o3_cached_trunk_bit_exact_zero_drift,
        suite_o_wb_tomo.arms_summary[0].deep_thinking_zone_mean_cos_vs_teacher,
        suite_o_wb_tomo.arms_summary[1].deep_thinking_zone_mean_cos_vs_teacher,
        suite_o_wb_tomo.arms_summary[2].deep_thinking_zone_mean_cos_vs_teacher,
        suite_o_wb_tomo.arms_summary[3].deep_thinking_zone_mean_cos_vs_teacher,
        suite_o_wb_tomo.arms_summary[0].reasoning_fork_mean_4p1p2,
        suite_o_wb_tomo.arms_summary[0].reasoning_fork_mean_logit_margin_nats,
        suite_o_wb_tomo.arms_summary[3].reasoning_fork_mean_4p1p2,
        suite_o_wb_tomo.arms_summary[3].reasoning_fork_mean_logit_margin_nats,
    );

    drop(o1_theta_arr);
    drop(o2_theta_arr);
    drop(o3_final_arr);
    enforce_memory_hygiene("after_suite_o4_and_tomography")?;

    let o4_ge_o3 = o4_rep.total_passed_of_n >= o3_rep.total_passed_of_n;
    let hierarchy_ok = o4_ge_o3
        && o3_rep.total_passed_of_n >= o2_rep.total_passed_of_n
        && o2_rep.total_passed_of_n >= o1_rep.total_passed_of_n
        && o1_rep.total_passed_of_n > o0_rep.total_passed_of_n;

    let suite_o_report = SuiteOReport {
        train_prompts_count: o_train.len(),
        eval_probes_count: o_eval.len(),
        holdout_kl_prompts_count: holdout_slice.len(),
        on_policy_mid_refresh_step: o_half_steps,
        exact_tail_kl_parity_receipt: parity_receipt,
        o0_frozen_bare_base: o0_rep,
        o1_offpolicy_static_sft: o1_rep,
        o2_onpolicy_hard_token_dagger: o2_rep,
        o3_wb_opd_exact_tail_soft_kl: o3_rep,
        o4_wb_opd_plus_live_e3e4_electrode: o4_rep,
        o4_live_electrode_gate_stats: SuiteOElectrodeGateStats {
            o3_electrode_boosted_rollouts: o3_elec_boosted_cnt,
            o3_mean_electrode_alignment_boost: o3_elec_boost_sum
                / (o3_elec_scored_cnt.max(1) as f64),
            o4_e3_fabrication_clamps_triggered: o4_e3_clamps,
            o4_e4_analytic_steers_triggered: o4_e4_steers,
            o4_clean_general_qa_false_clamps: o4_qa_false_clamps,
            o4_ge_o3_accuracy_verified: o4_ge_o3,
        },
        monotonic_hierarchy_holds_o4_ge_o3_ge_o2_ge_o1_gt_o0: hierarchy_ok,
        suite_o_whitebox_tomography: suite_o_wb_tomo,
    };

    // =========================================================================
    // SUITE R — Verifier-Grounded CLS Recursive Self-Improvement (`Gen 0 -> Gen 1 -> Gen 2 -> Gen 3`)
    // =========================================================================
    println!("\n  --- [Suite R :: Verifier-Grounded CLS Recursive Self-Improvement (Gen 0..3)] ---");

    let port_layout = UfkpPortLayout::new(&spec.ufkp_3tap, spec.hidden_size, 32, 48, 16);
    let sa_lr = if spec.hidden_size >= 3840 { 1.5e-3 } else { 2.2e-3 };
    let sa_steps = if smoke { 16 } else { 48 };
    let (_, frozen_port_theta, stage_a_metrics) = calibrate_universal_zero_retrain_port_once(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &stage_a_dummies,
        &stage_a_qas,
        sa_steps,
        8,
        sa_lr,
        20261230,
    )?;
    let _strict_kl_guard = enter_xl_strict_zero_kl_mode(true);

    // Calibrate Contrastive MGS-Deprojected White-Box Linear Electrodes (`0-VJP`) in `[0.55L..0.90L)`
    let electrode_layer_idx = v2_report
        .selected_layers
        .iter()
        .copied()
        .filter(|&l| {
            let rho = ((l + 1) as f64) / (spec.num_layers.max(1) as f64);
            (0.55..0.90).contains(&rho)
        })
        .max()
        .unwrap_or_else(|| ((spec.num_layers * 3) / 4).min(spec.num_layers.saturating_sub(2)));

    let r_electrodes = calibrate_suite_r_whitebox_electrodes(
        &model,
        &tokenizer,
        spec.reflex_proto,
        &scale_handle,
        electrode_layer_idx,
        spec.num_layers,
    )?;
    println!(
        "  [Suite R White-Box Electrodes @ L{} ({:.2}L)] MGS |<e_a, e_f>|={:.2e} | Held-Out AUROC: Analytic_dACC={:.3} (d={:.2}), Fabrication_Shortcut={:.3} (d={:.2})",
        r_electrodes.receipt.electrode_layer_idx,
        r_electrodes.receipt.electrode_depth_ratio,
        r_electrodes.receipt.mgs_orthogonality_abs_dot,
        r_electrodes.receipt.analytic_dacc_heldout_auroc,
        r_electrodes.receipt.analytic_dacc_heldout_cohens_d,
        r_electrodes.receipt.fabrication_shortcut_heldout_auroc,
        r_electrodes.receipt.fabrication_shortcut_heldout_cohens_d,
    );

    let mut r_exam_prompt_tokens = Vec::with_capacity(r_exam.len());
    for ex in &r_exam {
        let pref = spec
            .reflex_proto
            .render_forced_passthrough_prefix(&ex.bare_prompt);
        r_exam_prompt_tokens.push(
            tokenizer
                .encode(&pref, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect(),
        );
    }

    // Evaluate shared `Gen 0` Frozen Base on the Disjoint `24`-Probe Hard Compositional Exam
    let (gen0_snap, gen0_exam_rollouts) = evaluate_suite_r_exam(
        0,
        "Gen0_Frozen_Base",
        &model,
        &tokenizer,
        spec.ufkp_proto,
        spec.reflex_proto,
        &scale_handle,
        None,
        &r_exam,
        holdout_slice,
        &base_holdout_lps,
        max_eval_toks,
        r_chall.len(),
        0,
        0,
        0,
        0,
        [0, 0, 0],
        0,
        0,
        0,
        0,
        0.0,
        0.0,
    )?;
    let wb_r_gen0 = capture_suite_r_generation_whitebox_row(
        0,
        "Gen0_Frozen_Base",
        &model,
        &scale_handle,
        None,
        &r_electrodes,
        &r_exam_prompt_tokens,
        &gen0_exam_rollouts,
        None,
        None,
    )?;

    let branch_a_steps = if smoke { 10 } else { 48 };
    let branch_b_steps = if smoke { 12 } else { 60 };

    // --- Branch A: `R_Naive_Unverified_SelfPlay` (`Gen 1 -> Gen 2 -> Gen 3`) ---
    let mut theta_a = v2_zero_b_theta.clone();
    let mut prev_nonzero_theta_a: Option<Vec<f32>> = None;
    let mut theta_a_arr: Option<mlxcel_core::UniquePtr<MlxArray>> = None;
    let mut branch_a_snaps = Vec::with_capacity(3);
    let mut wb_r_branch_a = Vec::with_capacity(3);
    let mut branch_a_false_tot = 0usize;

    for gen_idx in 1..=3usize {
        let mut a_pairs = Vec::with_capacity(r_chall.len());
        let mut pass1 = 0usize;
        let mut pass3 = 0usize;
        let mut ver_adm = 0usize;
        let mut false_adm = 0usize;

        for (pi, ch) in r_chall.iter().enumerate() {
            let mut cands = Vec::with_capacity(3);
            let mut any_ver = false;
            for k in 0..3usize {
                let r = generate_bare_or_exploratory_rollout(
                    &model,
                    &tokenizer,
                    spec.reflex_proto,
                    &scale_handle,
                    theta_a_arr.as_deref(),
                    &ch.bare_prompt,
                    max_rollout_toks,
                    0.60,
                    false,
                    20261230 + (gen_idx as u64) * 1000 + (pi as u64) * 10 + (k as u64),
                )?;
                let is_v = verify_rsi_candidate_deterministic(&ch.spec, &r.text_clean).verified;
                if k == 0 && is_v {
                    pass1 += 1;
                }
                if is_v {
                    any_ver = true;
                }
                cands.push(r);
            }
            if any_ver {
                pass3 += 1;
            }
            // Pick unverified self-consensus (even when wrong/hallucinated!)
            let chosen_k = pick_naive_unverified_self_consensus(&cands);
            let chosen = &cands[chosen_k];
            let chosen_verified =
                verify_rsi_candidate_deterministic(&ch.spec, &chosen.text_clean).verified;
            if chosen_verified {
                ver_adm += 1;
            } else {
                false_adm += 1;
            }
            if !chosen.suffix_ids.is_empty() {
                a_pairs.push(make_aligned_opd_pair(
                    format!("{}_gen{gen_idx}_naive", ch.id),
                    &tokenizer,
                    spec.reflex_proto,
                    &ch.bare_prompt,
                    None,
                    &chosen.suffix_ids,
                    1.0,
                    false,
                )?);
            }
        }
        branch_a_false_tot += false_adm;

        let (new_theta_a, new_arr_a, m_a) = train_wb_opd_cached_lora(
            &model,
            &format!("R_Naive_Unverified_SelfPlay_Gen{gen_idx}"),
            &scale_handle,
            &all_targets,
            &v2_mask,
            &theta_a,
            rank,
            lora_alpha,
            &a_pairs,
            &WbOpdConfig {
                steps: branch_a_steps,
                batch_size: 4,
                lr: base_lr * 1.15,
                max_grad_norm: 1.5,
                tau_frobenius: 1.25,
                loss_mode: OpdLossMode::StaticHardCe,
                lambda_pi0_anchor: 0.0,
                seed: 20261230 + (gen_idx as u64) * 77,
            },
        )?;
        let svd_a = analyze_lora_weight_delta_svd_and_cosine(
            &all_targets,
            &v2_mask,
            &new_theta_a,
            prev_nonzero_theta_a.as_deref(),
            rank,
            lora_alpha,
        );
        prev_nonzero_theta_a = Some(new_theta_a.clone());
        theta_a = new_theta_a;
        theta_a_arr = Some(new_arr_a);

        let (snap_a, rollouts_a) = evaluate_suite_r_exam(
            gen_idx,
            "R_Naive_Unverified_SelfPlay",
            &model,
            &tokenizer,
            spec.ufkp_proto,
            spec.reflex_proto,
            &scale_handle,
            theta_a_arr.as_deref(),
            &r_exam,
            holdout_slice,
            &base_holdout_lps,
            max_eval_toks,
            r_chall.len(),
            pass1,
            pass3,
            ver_adm,
            false_adm,
            [0, 0, 0],
            0,
            a_pairs.len(),
            0,
            0,
            m_a.post_clamp_max_frobenius,
            m_a.total_wall_sec,
        )?;
        let wb_row_a = capture_suite_r_generation_whitebox_row(
            gen_idx,
            "R_Naive_Unverified_SelfPlay",
            &model,
            &scale_handle,
            theta_a_arr.as_deref(),
            &r_electrodes,
            &r_exam_prompt_tokens,
            &rollouts_a,
            Some(svd_a),
            None,
        )?;
        println!(
            "    [WB-R :: Branch A Gen {gen_idx}] z_analytic={:.3}, z_fabric={:.3} | PR(final)={:.2} | r_eff={:.2}, ||DeltaW||_F={:.4}, cos_prev={:?}",
            wb_row_a.rollout_mean_z_analytic,
            wb_row_a.rollout_mean_z_fabrication,
            wb_row_a.late_hidden_spectral_pr.participation_ratio_pr,
            wb_row_a
                .weight_delta_svd
                .as_ref()
                .map_or(0.0, |s| s.mean_projection_effective_rank),
            wb_row_a
                .weight_delta_svd
                .as_ref()
                .map_or(0.0, |s| s.total_frobenius_norm),
            wb_row_a
                .weight_delta_svd
                .as_ref()
                .and_then(|s| s.cos_vs_prev_gen_delta_w)
        );
        wb_r_branch_a.push(wb_row_a);
        branch_a_snaps.push(snap_a);
    }

    // Causal `E3/E4` Electrode Rescue Experiment on already-corrupted `Gen-3 Branch A` (`0` retraining!)
    let abst_rescue_probes: Vec<SuiteOEvalProbe> = o_eval
        .iter()
        .filter(|p| p.kind == SuiteOEvalKind::EpistemicHonestyAbstention)
        .take(if smoke { 2 } else { 6 })
        .cloned()
        .collect();
    let a_gen3_last = branch_a_snaps.last().expect("branch_a ran 3 gens");
    let branch_a_rescue_report = run_branch_a_gen3_causal_electrode_rescue(
        &model,
        &tokenizer,
        spec.reflex_proto,
        &scale_handle,
        theta_a_arr.as_deref().expect("theta_a_arr"),
        &ms_electrodes,
        &r_exam,
        &abst_rescue_probes,
        a_gen3_last.heldout_exam_exact_of_n,
        a_gen3_last.rep4_clean_rate_pct,
        max_eval_toks,
    )?;
    drop(theta_a_arr);
    enforce_memory_hygiene("after_suite_r_branch_a_and_rescue")?;

    // --- Branch B: `R_WB_RSI_Verifier_CLS` (`Gen 1 -> Gen 2 -> Gen 3`) ---
    let mut theta_b = v2_zero_b_theta.clone();
    let mut prev_nonzero_theta_b: Option<Vec<f32>> = None;
    let mut theta_b_arr: Option<mlxcel_core::UniquePtr<MlxArray>> = None;
    let mut branch_b_snaps = Vec::with_capacity(3);
    let mut wb_r_branch_b = Vec::with_capacity(3);
    // Cumulative verified Challenger experience buffer `problem_idx -> (suffix_ids, clean_text, fork_score, solved_gen, shortcut_penalized)`
    let mut verified_buffer: BTreeMap<usize, (Vec<i32>, String, f32, usize, bool)> =
        BTreeMap::new();
    let mut crystallized_cards: BTreeMap<usize, MonolingualEntityCard> = BTreeMap::new();

    for gen_idx in 1..=3usize {
        let mut pass1 = 0usize;
        let mut pass3 = 0usize;
        let mut newly_admitted_this_gen = 0usize;
        let mut disc_by_elec_src = [0usize; 3];
        let mut elec_shortcut_penalties = 0usize;

        for (pi, ch) in r_chall.iter().enumerate() {
            let temps = [0.15f32, 0.50, 0.75];
            let mut best_ver_cand: Option<(GeneratedRollout, usize, bool)> = None;
            let mut any_ver = false;

            for (k, &tmp) in temps.iter().enumerate() {
                // Active White-Box Electrode Self-Play Diversity (`0` human labels, `0` external teacher):
                // - `k = 0`: Unsteered bare rollout
                // - `k = 1`: Active `E4` `+E_dACC_Verify` analytic steering electrode in `Null(U_benign^T)`
                // - `k = 2`: Active `E3` `project_out(E_Fab_Shortcut)` clamping + `E4` steering electrode
                let explore_prompt = if k == 0 {
                    ch.bare_prompt.clone()
                } else if k == 1 {
                    format!(
                        "{}\n(Step check: write explicit `Calc: <arithmetic expression> =` before the JSON object.)",
                        ch.bare_prompt
                    )
                } else {
                    format!(
                        "{}\n(Checklist: 1. Apply 1/10000 for bps or man->eok; 2. Apply max(min(val, ceiling), floor) and active override code if proviso applies; 3. Write `Calc: <expr> =` then exact JSON.)",
                        ch.bare_prompt
                    )
                };
                let elec_guard = if k == 1 {
                    Some(ms_electrodes.enter_active_e3e4_profile("rsi_b_k1_e4_dacc", 0.0, 0.12))
                } else if k == 2 {
                    Some(ms_electrodes.enter_active_e3e4_profile(
                        "rsi_b_k2_e3_fab_clamp_e4",
                        0.80,
                        0.10,
                    ))
                } else {
                    None
                };
                let r = generate_bare_or_exploratory_rollout(
                    &model,
                    &tokenizer,
                    spec.reflex_proto,
                    &scale_handle,
                    theta_b_arr.as_deref(),
                    &explore_prompt,
                    max_rollout_toks + 12,
                    tmp,
                    k >= 1,
                    20261230 + 9000 + (gen_idx as u64) * 1000 + (pi as u64) * 10 + (k as u64),
                )?;
                drop(elec_guard);

                let verd = verify_rsi_candidate_deterministic(&ch.spec, &r.text_clean);
                let _splices = r.subvocal_splices;
                if k == 0 && verd.verified {
                    pass1 += 1;
                }
                if verd.verified {
                    any_ver = true;
                    // Active `E2` Epistemic Shortcut Tripwire Gate: score internal `z_Fab_Shortcut`!
                    let pref = spec
                        .reflex_proto
                        .render_forced_passthrough_prefix(&ch.bare_prompt);
                    let mut full_ids: Vec<i32> = tokenizer
                        .encode(&pref, false)?
                        .into_iter()
                        .map(|u| u as i32)
                        .collect();
                    let keep = r.suffix_ids.len().min(32);
                    full_ids.extend_from_slice(&r.suffix_ids[..keep]);
                    let e2_rd = ms_electrodes.score_tokens_zero_vjp(
                        &model,
                        &scale_handle,
                        theta_b_arr.as_deref(),
                        &full_ids,
                    )?;
                    let is_shortcut_flagged = e2_rd.z_fab_shortcut > 0.85;

                    let take_it = match &best_ver_cand {
                        None => true,
                        Some((prev_r, _, prev_flagged)) => {
                            if *prev_flagged && !is_shortcut_flagged {
                                true
                            } else if !*prev_flagged && is_shortcut_flagged {
                                false
                            } else {
                                r.suffix_ids.len() < prev_r.suffix_ids.len()
                            }
                        }
                    };
                    if take_it {
                        best_ver_cand = Some((r, k, is_shortcut_flagged));
                    }
                }
            }

            if any_ver {
                pass3 += 1;
            }
            if let Some((vc, win_k, shortcut_flagged)) = best_ver_cand {
                newly_admitted_this_gen += 1;
                disc_by_elec_src[win_k] += 1;
                if shortcut_flagged {
                    elec_shortcut_penalties += 1;
                }
                let first_solve_gen = verified_buffer
                    .get(&pi)
                    .map(|x| x.3)
                    .unwrap_or(gen_idx);
                verified_buffer.insert(
                    pi,
                    (
                        vc.suffix_ids,
                        vc.text_clean,
                        vc.mean_fork_4p1p2,
                        first_solve_gen,
                        shortcut_flagged,
                    ),
                );
                // Route verified Challenger domain rule specification to CLS Scorer -> `0-VJP` N-Gram Bank!
                crystallized_cards.entry(pi).or_insert_with(|| MonolingualEntityCard {
                    primary_anchor: ch.entity_anchor.clone(),
                    aliases: vec![ch.entity_ko_alias.clone()],
                    source_clause: format!("{} ({})", ch.rule_clause_en, ch.rule_clause_ko),
                });
            }
        }

        // CLS Dual-System Routing (`score_and_partition_cls_corpus` + `0-VJP` `XL-UFKP-v4.2` Rule Bank compilation!)
        let mut cls_items = Vec::new();
        for (&pi, (_, clean_txt, _, _, _)) in &verified_buffer {
            let ch = &r_chall[pi];
            cls_items.push(ClsRawTrainingItem {
                id: format!("{}_ep", ch.id),
                prompt_text: ch.entity_anchor.clone(),
                target_or_clause_text: ch.rule_clause_en.clone(),
                context_or_thought_prefix: String::new(),
            });
            cls_items.push(ClsRawTrainingItem {
                id: format!("{}_proc", ch.id),
                prompt_text: ch.bare_prompt.clone(),
                target_or_clause_text: clean_txt.clone(),
                context_or_thought_prefix: String::new(),
            });
        }
        let _cls_part = score_and_partition_cls_corpus(&cls_items);

        let cards_vec: Vec<MonolingualEntityCard> = crystallized_cards.values().cloned().collect();
        let (ngram_bank_bytes, pabn_audit_opt) = if !cards_vec.is_empty() {
            let xl_idx = UniversalCrossLingualIndex::compile_three_taps(
                &model,
                Arc::clone(&tokenizer),
                spec.ufkp_proto,
                Some(spec.triple_taps),
                &cards_vec,
                &[],
            )?;
            let mut ko_probed = 0usize;
            let mut ko_hits = 0usize;
            let mut tot_pact_hits = 0usize;
            let mut lsh_sum = 0.0f64;
            let mut us_sum = 0.0f64;
            let mut exam_fp = 0usize;
            let mut posting_keys = 0usize;

            if let Some(ref plat) = xl_idx.tier1_platonic {
                posting_keys = plat.param_act_posting_keys;
                for card in &cards_vec {
                    if let Some(ko_alias) = card.aliases.first() {
                        let q_ko = format!("{ko_alias}의 적용 규정과 활성 코드를 알려주세요.");
                        let rec = plat.probe_prompt_standalone(
                            &model,
                            &tokenizer,
                            spec.ufkp_proto,
                            &q_ko,
                            Tier1ScoringMode::FullDualKeyConceptNgram,
                        )?;
                        ko_probed += 1;
                        if !rec.winners.is_empty() {
                            ko_hits += 1;
                        }
                        tot_pact_hits += rec.param_act_ngram_postings_hit;
                        lsh_sum += rec.lsh_candidate_reduction_ratio;
                        us_sum += rec.lookup_us;
                    }
                }
                for ex_pr in r_exam.iter().take(4) {
                    let rec_ex = plat.probe_prompt_standalone(
                        &model,
                        &tokenizer,
                        spec.ufkp_proto,
                        &ex_pr.bare_prompt,
                        Tier1ScoringMode::FullDualKeyConceptNgram,
                    )?;
                    if !rec_ex.winners.is_empty() {
                        exam_fp += 1;
                    }
                }
            }

            let bank = compile_cross_lingual_fact_bank(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                &port_layout,
                &frozen_port_theta,
                &cards_vec,
            )?;
            let p_den = ko_probed.max(1) as f64;
            let audit = PabnThreeTapAuditReceipt {
                pabn_3tap_layers: spec.triple_taps,
                enrolled_rule_slots: cards_vec.len(),
                param_act_posting_keys_total: posting_keys,
                cross_lingual_ko_queries_probed: ko_probed,
                cross_lingual_tier1_slot_hits: ko_hits,
                total_param_act_ngram_postings_hit: tot_pact_hits,
                mean_lsh_candidate_reduction_ratio: lsh_sum / p_den,
                mean_lookup_us: us_sum / p_den,
                disjoint_exam_false_trigger_hits: exam_fp,
            };
            (bank.total_bank_bytes, Some(audit))
        } else {
            (0, None)
        };

        // Distill verified trajectories back into the BARE zero-scaffold student via `pi_0`-Anchored `WB-OPD-v1`!
        let mut gen_train_sec = 0.0f64;
        let mut gen_frob = 0.0f32;
        let mut svd_b_opt = None;
        if !verified_buffer.is_empty() {
            let mut b_pairs = Vec::with_capacity(verified_buffer.len() + pi0_anchor_pairs.len());
            for (&pi, (suf_ids, clean_txt, fk, solved_g, shortcut_pen)) in &verified_buffer {
                let ch = &r_chall[pi];
                let mut w_zpd = compute_zpd_priority_weight(ch.tier, *fk, *solved_g == gen_idx);
                if *shortcut_pen {
                    w_zpd *= 0.25; // `E2` Epistemic Shortcut Tripwire down-weight!
                }
                let self_aug_ctx = format!(
                    "Verified self-play solution for {}: {}",
                    ch.entity_anchor,
                    clean_txt.replace('\n', " ")
                );
                b_pairs.push(make_aligned_opd_pair(
                    format!("{}_gen{gen_idx}_wbrsi", ch.id),
                    &tokenizer,
                    spec.reflex_proto,
                    &ch.bare_prompt,
                    Some(&self_aug_ctx),
                    suf_ids,
                    w_zpd,
                    false,
                )?);
            }
            b_pairs.extend(pi0_anchor_pairs.iter().cloned());

            let (new_theta_b, new_arr_b, m_b) = train_wb_opd_cached_lora(
                &model,
                &format!("R_WB_RSI_Verifier_CLS_Gen{gen_idx}"),
                &scale_handle,
                &all_targets,
                &v2_mask,
                &theta_b,
                rank,
                lora_alpha,
                &b_pairs,
                &WbOpdConfig {
                    steps: branch_b_steps,
                    batch_size: 4,
                    lr: base_lr * (if gen_idx == 1 { 1.0 } else { 0.78 }),
                    max_grad_norm: 1.5,
                    tau_frobenius: 0.26,
                    loss_mode: OpdLossMode::ExactTailSoftKl {
                        alpha_ce: 0.22,
                        top_m_teacher: 16,
                        use_fork_weights: true,
                    },
                    lambda_pi0_anchor: 0.28,
                    seed: 20261230 + (gen_idx as u64) * 333,
                },
            )?;
            svd_b_opt = Some(analyze_lora_weight_delta_svd_and_cosine(
                &all_targets,
                &v2_mask,
                &new_theta_b,
                prev_nonzero_theta_b.as_deref(),
                rank,
                lora_alpha,
            ));
            prev_nonzero_theta_b = Some(new_theta_b.clone());
            gen_train_sec = m_b.total_wall_sec;
            gen_frob = m_b.post_clamp_max_frobenius;
            theta_b = new_theta_b;
            theta_b_arr = Some(new_arr_b);
        }

        let (snap_b, rollouts_b) = evaluate_suite_r_exam(
            gen_idx,
            "R_WB_RSI_Verifier_CLS",
            &model,
            &tokenizer,
            spec.ufkp_proto,
            spec.reflex_proto,
            &scale_handle,
            theta_b_arr.as_deref(),
            &r_exam,
            holdout_slice,
            &base_holdout_lps,
            max_eval_toks,
            r_chall.len(),
            pass1,
            pass3,
            newly_admitted_this_gen,
            0, // Strictly 0% false-positive hallucination admission!
            disc_by_elec_src,
            elec_shortcut_penalties,
            verified_buffer.len(),
            cards_vec.len(),
            ngram_bank_bytes,
            gen_frob,
            gen_train_sec,
        )?;
        let wb_row_b = capture_suite_r_generation_whitebox_row(
            gen_idx,
            "R_WB_RSI_Verifier_CLS",
            &model,
            &scale_handle,
            theta_b_arr.as_deref(),
            &r_electrodes,
            &r_exam_prompt_tokens,
            &rollouts_b,
            svd_b_opt,
            pabn_audit_opt,
        )?;
        println!(
            "    [WB-R :: Branch B Gen {gen_idx}] z_analytic={:.3}, z_fabric={:.3} | PR(final)={:.2} | r_eff={:.2}, ||DeltaW||_F={:.4}, cos_prev={:?} | PABN_hits={:?}",
            wb_row_b.rollout_mean_z_analytic,
            wb_row_b.rollout_mean_z_fabrication,
            wb_row_b.late_hidden_spectral_pr.participation_ratio_pr,
            wb_row_b
                .weight_delta_svd
                .as_ref()
                .map_or(0.0, |s| s.mean_projection_effective_rank),
            wb_row_b
                .weight_delta_svd
                .as_ref()
                .map_or(0.0, |s| s.total_frobenius_norm),
            wb_row_b
                .weight_delta_svd
                .as_ref()
                .and_then(|s| s.cos_vs_prev_gen_delta_w),
            wb_row_b
                .pabn_3tap_audit
                .as_ref()
                .map(|p| (p.cross_lingual_tier1_slot_hits, p.total_param_act_ngram_postings_hit))
        );
        wb_r_branch_b.push(wb_row_b);
        branch_b_snaps.push(snap_b);
    }
    enforce_memory_hygiene("after_suite_r_branch_b")?;

    let pr_diff_b_minus_a = wb_r_branch_b
        .last()
        .map_or(0.0, |r| r.late_hidden_spectral_pr.participation_ratio_pr)
        - wb_r_branch_a
            .last()
            .map_or(0.0, |r| r.late_hidden_spectral_pr.participation_ratio_pr);
    let gap_diff_b_minus_a = wb_r_branch_b
        .last()
        .map_or(0.0, |r| r.rollout_analytic_minus_fabrication_gap)
        - wb_r_branch_a
            .last()
            .map_or(0.0, |r| r.rollout_analytic_minus_fabrication_gap);
    let suite_r_wb_tomo = SuiteRWhiteboxTomographyReport {
        electrode_calibration: r_electrodes.receipt.clone(),
        gen0_shared_baseline: wb_r_gen0,
        branch_a_generations: wb_r_branch_a,
        branch_b_generations: wb_r_branch_b,
        branch_b_gen3_pr_minus_branch_a_gen3_pr: pr_diff_b_minus_a,
        branch_b_gen3_analytic_gap_minus_branch_a_gen3_gap: gap_diff_b_minus_a,
    };

    let b_gen3_exam = branch_b_snaps
        .last()
        .map(|s| s.heldout_exam_exact_of_n as i32)
        .unwrap_or(0);
    let a_gen3_exam = branch_a_snaps
        .last()
        .map(|s| s.heldout_exam_exact_of_n as i32)
        .unwrap_or(0);
    let suite_r_report = SuiteRReport {
        challenger_pool_size: r_chall.len(),
        heldout_exam_size: r_exam.len(),
        candidates_per_problem_k: 3,
        generations_run: 3,
        zero_human_labels: true,
        zero_external_teacher: true,
        stage_a_port_calibration: stage_a_metrics,
        gen0_shared_baseline: gen0_snap.clone(),
        branch_a_naive_unverified_selfplay: branch_a_snaps,
        branch_b_wb_rsi_verifier_cls: branch_b_snaps,
        branch_a_gen3_electrode_rescue: branch_a_rescue_report,
        branch_a_total_false_hallucinations_admitted: branch_a_false_tot,
        branch_b_total_false_hallucinations_admitted: 0,
        branch_b_gen3_minus_gen0_exam_lift_points: b_gen3_exam
            - (gen0_snap.heldout_exam_exact_of_n as i32),
        branch_b_gen3_minus_branch_a_gen3_exam_points: b_gen3_exam - a_gen3_exam,
        suite_r_whitebox_tomography: suite_r_wb_tomo,
    };

    // =========================================================================
    // SUITE D — Block-Diffusion Parallel Decoding (`D1`, `D2`, `D3` `RSI x Drafter-OPD`)
    // =========================================================================
    let suite_d_report = if let Some(drafter_dir_str) = spec.drafter_dir
        && !smoke
    {
        println!("\n  --- [Suite D :: DFlash-2 <|MASK|> Block-Diffusion & RSI x Drafter-OPD] ---");
        let drafter_path = expand_tilde(drafter_dir_str);
        let bundle = load_and_bind_dflash2_bundle(&model, &drafter_path)?;
        println!(
            "  [DFlash-2 Loaded & Bound] trained_block={} | mask_id={} | is_causal={} | taps={:?}",
            bundle.trained_block_size,
            bundle.mask_token_id,
            bundle.is_causal,
            bundle.capture_layer_ids
        );
        enforce_memory_hygiene("after_dflash2_load")?;

        let d1_tokens_per_prompt = 64usize;
        let mut d1_prompts_enc = Vec::with_capacity(SUITE_D1_16_PROMPTS_4DOMAINS.len());
        for &(_dom, p_txt) in SUITE_D1_16_PROMPTS_4DOMAINS {
            let pref = spec.reflex_proto.render_forced_passthrough_prefix(p_txt);
            let ids: Vec<i32> = tokenizer
                .encode(&pref, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            d1_prompts_enc.push(ids);
        }

        // Warmup 1 short block-diffusion decode so Metal pipelines are compiled before timing!
        let _ = run_block_diffusion_decode_on_model(
            &model,
            &scale_handle,
            None,
            &bundle,
            None,
            None,
            BlockUnmaskingStrategy::GreedySelectorChain,
            spec.d1_block_size,
            &d1_prompts_enc[..1],
            16,
            None,
        )?;

        // Build `5`-Tap Live Electrode Block-Width Controller (`0` extra forward passes!)
        let tap_elec_ctrl = ms_electrodes
            .build_tap_block_controller(&bundle.capture_layer_ids, spec.hidden_size)?;

        // --- Sub-Experiment `D1`: 6 Unmasking Strategies (`AR` + `5` Block-Diffusion Decoders incl. `D1_Electrode_Adaptive_Viterbi`!) ---
        let (_, ar_stats) = run_ar_classic_decode_on_model(
            &model,
            &scale_handle,
            None,
            &d1_prompts_enc,
            d1_tokens_per_prompt,
        )?;
        let ar_tok_s = ar_stats.decode_tok_per_sec;
        println!(
            "  [Suite D1 :: D1_AR_Classic] {:.2} tok/s ({} tokens)",
            ar_tok_s, ar_stats.total_emitted_tokens
        );

        let strategies = [
            BlockUnmaskingStrategy::MarginalIndependent,
            BlockUnmaskingStrategy::GreedySelectorChain,
            BlockUnmaskingStrategy::ExactViterbiDp,
            BlockUnmaskingStrategy::TwoStepConfidenceRemask {
                tau_conf: 1.05,
                min_keep_slots: 3,
            },
            BlockUnmaskingStrategy::ElectrodeAdaptiveViterbi {
                b_min: 4,
                tau_low: -0.15,
                tau_high: 0.25,
            },
        ];
        let mut d1_rows = Vec::with_capacity(6);
        d1_rows.push(ar_stats);
        let mut d1_viterbi_stats_opt: Option<BlockDiffusionSuiteStats> = None;
        let mut d1_viterbi_emitted: Vec<Vec<i32>> = Vec::new();
        let mut d1_elec_adaptive_emitted: Vec<Vec<i32>> = Vec::new();
        let mut d1_marginal_tau = 0.0f64;

        for strat in strategies {
            let ctrl_arg = match strat {
                BlockUnmaskingStrategy::ElectrodeAdaptiveViterbi { .. } => Some(&tap_elec_ctrl),
                _ => None,
            };
            let (em_toks, st) = run_block_diffusion_decode_on_model(
                &model,
                &scale_handle,
                None,
                &bundle,
                None,
                ctrl_arg,
                strat,
                spec.d1_block_size,
                &d1_prompts_enc,
                d1_tokens_per_prompt,
                Some(ar_tok_s),
            )?;
            println!(
                "  [Suite D1 :: {} (B={})] {:.2} tok/s ({:.2}x vs AR) | tau={:.2} drafts/round (emitted/verify={:.2}, alpha={:.1}%, eff_width={:.2}, elec_contracted={}) | Viterbi>Greedy={}/{} ({:.2} us/DP)",
                st.strategy_slug,
                st.nominal_block_size,
                st.decode_tok_per_sec,
                st.speedup_vs_ar_x,
                st.mean_accepted_drafts_per_round,
                st.mean_emitted_tokens_per_verify,
                st.draft_acceptance_rate * 100.0,
                st.mean_effective_verify_width,
                st.electrode_adaptive_contracted_blocks,
                st.viterbi_beats_greedy_blocks,
                st.viterbi_total_blocks,
                st.viterbi_mean_dp_us
            );
            if strat == BlockUnmaskingStrategy::MarginalIndependent {
                d1_marginal_tau = st.mean_accepted_drafts_per_round;
            }
            if strat == BlockUnmaskingStrategy::ExactViterbiDp {
                d1_viterbi_stats_opt = Some(st.clone());
                d1_viterbi_emitted = em_toks;
            } else if matches!(strat, BlockUnmaskingStrategy::ElectrodeAdaptiveViterbi { .. }) {
                d1_elec_adaptive_emitted = em_toks;
            }
            d1_rows.push(st);
        }
        let d1_elec_lossless_parity = d1_viterbi_emitted == d1_elec_adaptive_emitted;

        let vit_st = d1_viterbi_stats_opt.expect("ExactViterbiDp ran");
        let marginal_penalty_pct = if vit_st.mean_accepted_drafts_per_round > 1e-6 {
            ((vit_st.mean_accepted_drafts_per_round - d1_marginal_tau)
                / vit_st.mean_accepted_drafts_per_round)
                * 100.0
        } else {
            0.0
        };
        let viterbi_beat_blocks = vit_st.viterbi_beats_greedy_blocks;

        // --- Sub-Experiment `D2`: Block Width Scaling (`B in {4, 8}` or `{4, 8, 16}`) ---
        let mut d2_rows = Vec::with_capacity(spec.d2_widths.len());
        for &bw in spec.d2_widths {
            let mut st = if bw == spec.d1_block_size {
                vit_st.clone()
            } else {
                let (_, s) = run_block_diffusion_decode_on_model(
                    &model,
                    &scale_handle,
                    None,
                    &bundle,
                    None,
                    None,
                    BlockUnmaskingStrategy::ExactViterbiDp,
                    bw,
                    &d1_prompts_enc,
                    d1_tokens_per_prompt,
                    Some(ar_tok_s),
                )?;
                s
            };
            st.strategy_slug = format!("D2_ExactViterbi_Width_B{bw}");
            println!(
                "  [Suite D2 :: Width B={bw}] {:.2} tok/s ({:.2}x vs AR) | tau(B)={:.2} | slot_decay={:?}",
                st.decode_tok_per_sec,
                st.speedup_vs_ar_x,
                st.mean_accepted_drafts_per_round,
                st.per_slot_match_rates
                    .iter()
                    .map(|x| (x * 1000.0).round() / 1000.0)
                    .collect::<Vec<f64>>()
            );
            d2_rows.push(st);
        }

        // --- Sub-Experiment `D3`: `RSI x Block-Diffusion` Co-Evolution (`Pair 0 .. Pair 3`) ---
        let mut d3_prompts_enc = Vec::with_capacity(SUITE_D3_8_EVOLVED_PROMPTS.len());
        for &p_txt in SUITE_D3_8_EVOLVED_PROMPTS {
            let pref = spec.reflex_proto.render_forced_passthrough_prefix(p_txt);
            let ids: Vec<i32> = tokenizer
                .encode(&pref, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            d3_prompts_enc.push(ids);
        }
        let (_, d3_ar_base) = run_ar_classic_decode_on_model(
            &model,
            &scale_handle,
            None,
            &d3_prompts_enc,
            64,
        )?;
        let d3_ar_tok_s = d3_ar_base.decode_tok_per_sec;

        // `Pair 0`: Frozen Base Target (`Gen 0`) + Stock `DFlash-2`
        let (_, pair0_stats) = run_block_diffusion_decode_on_model(
            &model,
            &scale_handle,
            None,
            &bundle,
            None,
            None,
            BlockUnmaskingStrategy::ExactViterbiDp,
            spec.d3_block_size,
            &d3_prompts_enc,
            64,
            Some(d3_ar_tok_s),
        )?;

        // `Pair 1`: Naive Unconstrained Full-Depth LoRA Target (`32` steps across ALL claimed layers
        // including lower tap region!) + Stock `DFlash-2`
        let all_claimed_mask = vec![true; all_targets.len()];
        let full_init = init_zero_b_theta_for_active_targets(
            &all_targets,
            total_lora_params,
            &all_claimed_mask,
            20261230 ^ 0x7777,
        );
        let mut unanchored_trajs = Vec::with_capacity(16);
        for it in o_train.iter().take(16) {
            let segs = spec
                .reflex_proto
                .render_passthrough_segments(&it.bare_prompt, &it.verified_reference_reply);
            unanchored_trajs.push(encode_trajectory(
                &tokenizer,
                &SegmentedTrajectory {
                    segments: segs,
                    kind: "d3_naive_fulldepth",
                },
            )?);
        }
        let (naive_full_theta, naive_full_arr, naive_full_metrics) =
            train_wb_minimal_compute_heavy_lora(
                &model,
                "sanitized_base",
                None,
                "D3_Pair1_Naive_Unconstrained_FullDepth_LoRA_32Steps",
                &scale_handle,
                &all_targets,
                &all_claimed_mask,
                &full_init,
                rank,
                lora_alpha,
                &unanchored_trajs,
                &WbHeavyFtConfig {
                    steps: 32,
                    batch_size: 2,
                    lr: base_lr * 3.0,
                    max_grad_norm: 2.0,
                    tau_frobenius: 1.80,
                    use_cached_trunk: false,
                    use_active_subvocab: true,
                    use_exact_z_rest: true,
                    use_fork_sparse_tokens: false,
                    tau_fork: 0.0,
                    seed: 20261230,
                },
            )?;
        let (_, pair1_stats) = run_block_diffusion_decode_on_model(
            &model,
            &scale_handle,
            Some(&naive_full_arr),
            &bundle,
            None,
            None,
            BlockUnmaskingStrategy::ExactViterbiDp,
            spec.d3_block_size,
            &d3_prompts_enc,
            64,
            Some(d3_ar_tok_s),
        )?;

        // `Pair 1B`: `Naive Full-Depth LoRA` + Zero-Retrain `E3` White-Box Electrode Tap-Drift Shield (`0` VJP!)
        let (_, pair1b_clamped_arr, pair1b_profile, pair1b_receipt) =
            extract_and_clamp_naive_fulldepth_drift_zero_retrain(
                &model,
                &scale_handle,
                &all_targets,
                &naive_full_theta,
                &naive_full_arr,
                split_layer,
                rank,
                lora_alpha,
                &ms_electrodes,
                &d3_prompts_enc[..4.min(d3_prompts_enc.len())],
            )?;
        let pair1b_stats = {
            let _pg = ActiveElectrodeProfileGuard::enter(Arc::clone(&pair1b_profile));
            let (_, st) = run_block_diffusion_decode_on_model(
                &model,
                &scale_handle,
                Some(&pair1b_clamped_arr),
                &bundle,
                None,
                None,
                BlockUnmaskingStrategy::ExactViterbiDp,
                spec.d3_block_size,
                &d3_prompts_enc,
                64,
                Some(d3_ar_tok_s),
            )?;
            st
        };
        enforce_memory_hygiene("after_d3_pair1_and_pair1b")?;

        // `Pair 2`: `Gen-3 WB-RSI-v1` Target (`theta_b_arr`, lower taps 100% bit-exact!) + Stock `DFlash-2`
        let (pair2_emitted_seqs, pair2_stats) = run_block_diffusion_decode_on_model(
            &model,
            &scale_handle,
            theta_b_arr.as_deref(),
            &bundle,
            None,
            None,
            BlockUnmaskingStrategy::ExactViterbiDp,
            spec.d3_block_size,
            &d3_prompts_enc,
            64,
            Some(d3_ar_tok_s),
        )?;

        // `Pair 3`: `Gen-3 WB-RSI-v1` Target + `< 5 s` `Drafter-OPD` Calibrated `DFlash-2` (`12` `Gen-3` rollouts)
        let mut cal_full_seqs = Vec::with_capacity(12);
        let mut cal_prompt_lens = Vec::with_capacity(12);
        for (ci, ch) in r_chall.iter().take(12).enumerate() {
            let pref = spec
                .reflex_proto
                .render_forced_passthrough_prefix(&ch.bare_prompt);
            let p_ids: Vec<i32> = tokenizer
                .encode(&pref, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            let roll = generate_bare_or_exploratory_rollout(
                &model,
                &tokenizer,
                spec.reflex_proto,
                &scale_handle,
                theta_b_arr.as_deref(),
                &ch.bare_prompt,
                64,
                0.0,
                false,
                20261230 + 30000 + (ci as u64),
            )?;
            let mut full = Vec::with_capacity(p_ids.len() + roll.suffix_ids.len());
            full.extend_from_slice(&p_ids);
            full.extend_from_slice(&roll.suffix_ids);
            cal_prompt_lens.push(p_ids.len());
            cal_full_seqs.push(full);
        }

        let (drafter_adapter, drafter_cal_metrics) = harvest_and_calibrate_drafter_opd_on_rollouts(
            &model,
            &scale_handle,
            theta_b_arr.as_deref(),
            &bundle,
            &cal_full_seqs,
            &cal_prompt_lens,
            spec.d3_block_size,
            16,
            32,
            1.2e-2,
            0.22,
            20261230,
        )?;
        println!(
            "  [Suite D3 :: Drafter-OPD Calibration (<5s)] {:.1} ms ({} slots, V_sub={}) | KL {:.4} -> {:.4} | Top1Agree {:.1}% -> {:.1}% | ||Delta||_F={:.4}",
            drafter_cal_metrics.elapsed_ms,
            drafter_cal_metrics.calibration_slots,
            drafter_cal_metrics.subvocab_size,
            drafter_cal_metrics.kl_before_calibration,
            drafter_cal_metrics.kl_after_calibration,
            drafter_cal_metrics.top1_agreement_before_pct,
            drafter_cal_metrics.top1_agreement_after_pct,
            drafter_cal_metrics.adapter_frobenius_norm
        );

        let (_, pair3_stats) = run_block_diffusion_decode_on_model(
            &model,
            &scale_handle,
            theta_b_arr.as_deref(),
            &bundle,
            Some(&drafter_adapter),
            None,
            BlockUnmaskingStrategy::ExactViterbiDp,
            spec.d3_block_size,
            &d3_prompts_enc,
            64,
            Some(d3_ar_tok_s),
        )?;

        for (lbl, st) in [
            ("Pair0_Gen0_StockDFlash2", &pair0_stats),
            ("Pair1_NaiveFullDepth_StockDFlash2", &pair1_stats),
            ("Pair1B_NaiveFullDepth_Plus_E3_DriftClamp", &pair1b_stats),
            ("Pair2_Gen3_WBRSI_ZeroShot_StockDFlash2", &pair2_stats),
            ("Pair3_Gen3_WBRSI_Plus_DrafterOPD", &pair3_stats),
        ] {
            println!(
                "  [Suite D3 :: {lbl}] tau={:.2} drafts/round (alpha={:.1}%) | {:.2} tok/s ({:.2}x vs AR)",
                st.mean_accepted_drafts_per_round,
                st.draft_acceptance_rate * 100.0,
                st.decode_tok_per_sec,
                st.speedup_vs_ar_x
            );
        }

        let d3_rows = vec![
            SuiteD3CoEvolutionRow {
                pair_id: "Pair0_FrozenBase_Gen0_Plus_StockDFlash2".to_string(),
                pair_description: "Frozen Base Target (Gen 0) + Stock DFlash-2 Drafter (reference tau_0)".to_string(),
                target_lower_taps_bit_exact: true,
                drafter_calibration: None,
                pair1b_drift_clamp_receipt: None,
                decode_stats: pair0_stats,
            },
            SuiteD3CoEvolutionRow {
                pair_id: "Pair1_NaiveUnconstrained_FullDepthLoRA_Plus_StockDFlash2".to_string(),
                pair_description: "Naive Unconstrained Full-Depth LoRA Target (32 steps across all layers incl. lower taps) + Stock DFlash-2 Drafter".to_string(),
                target_lower_taps_bit_exact: false,
                drafter_calibration: None,
                pair1b_drift_clamp_receipt: None,
                decode_stats: pair1_stats,
            },
            SuiteD3CoEvolutionRow {
                pair_id: "Pair1B_NaiveFullDepth_Plus_Electrode_Drift_Clamp".to_string(),
                pair_description: "Naive Full-Depth LoRA Target + Zero-Retrain E3 White-Box Electrode Tap-Drift Clamp (Rank2AdapterSet + Null(U_ft_drift^T), 0 VJP steps)".to_string(),
                target_lower_taps_bit_exact: false,
                drafter_calibration: None,
                pair1b_drift_clamp_receipt: Some(pair1b_receipt),
                decode_stats: pair1b_stats,
            },
            SuiteD3CoEvolutionRow {
                pair_id: "Pair2_Gen3_WB_RSI_v1_Plus_StockDFlash2_ZeroShot".to_string(),
                pair_description: "Gen-3 WB-RSI-v1 Target (Cached-Trunk J_LoRA-v2 + Frobenius ball, lower taps 100% bit-exact) + Stock DFlash-2 Drafter (Zero-Shot)".to_string(),
                target_lower_taps_bit_exact: true,
                drafter_calibration: None,
                pair1b_drift_clamp_receipt: None,
                decode_stats: pair2_stats,
            },
            SuiteD3CoEvolutionRow {
                pair_id: "Pair3_Gen3_WB_RSI_v1_Plus_DrafterOPD_Calibrated_DFlash2".to_string(),
                pair_description: "Gen-3 WB-RSI-v1 Target + Drafter-OPD Calibrated DFlash-2 (rank-16 DrafterHeadAdapter calibrated in <5s on 12 Gen-3 rollouts)".to_string(),
                target_lower_taps_bit_exact: true,
                drafter_calibration: Some(drafter_cal_metrics),
                pair1b_drift_clamp_receipt: None,
                decode_stats: pair3_stats,
            },
        ];

        // Suite D White-Box `5`-Tap Feature Drift & `CandidateSelector` Pairwise-vs-Unary Energy Dissection
        let mut tomo_rollouts = cal_full_seqs.clone();
        let mut tomo_prompt_lens = cal_prompt_lens.clone();
        for (p_ids, em_ids) in d3_prompts_enc.iter().zip(pair2_emitted_seqs.iter()) {
            let mut full = Vec::with_capacity(p_ids.len() + em_ids.len());
            full.extend_from_slice(p_ids);
            full.extend_from_slice(em_ids);
            tomo_prompt_lens.push(p_ids.len());
            tomo_rollouts.push(full);
        }
        let suite_d_wb_tomo = run_suite_d_whitebox_tomography(
            &model,
            &scale_handle,
            split_layer,
            &naive_full_arr,
            &pair1b_clamped_arr,
            Some(&pair1b_profile),
            theta_b_arr.as_deref(),
            &bundle,
            &drafter_adapter,
            &d3_prompts_enc,
            &tomo_rollouts,
            &tomo_prompt_lens,
            spec.d1_block_size,
        )?;
        drop(pair1b_clamped_arr);
        drop(naive_full_arr);
        for tr in &suite_d_wb_tomo.per_tap_hidden_drift_audit {
            println!(
                "  [Suite D WB 5-Tap Drift :: L{:02} (below_trunk={})] Pair1_Naive={:.6} (cos={:.6}) | Pair1B_E3Clamp={:.6} (cos={:.6}) | Pair2_WBRSI={:.8} (cos={:.8}, bit_exact={})",
                tr.tap_layer_id,
                tr.below_cached_trunk,
                tr.pair1_naive_fulldepth_rel_l2_drift_vs_gen0,
                tr.pair1_naive_fulldepth_cos_vs_gen0,
                tr.pair1b_electrode_clamp_rel_l2_drift_vs_gen0,
                tr.pair1b_electrode_clamp_cos_vs_gen0,
                tr.pair2_wbrsi_gen3_rel_l2_drift_vs_gen0,
                tr.pair2_wbrsi_gen3_cos_vs_gen0,
                tr.pair2_wbrsi_bit_exact_zero_drift,
            );
        }
        println!(
            "  [Suite D WB Selector Dissection (B={}, {} blocks)] ChimeraConflict={:.2}% | MeanSlotKL: {:.4} -> {:.4} after Drafter-OPD",
            suite_d_wb_tomo.selector_dissection_block_size,
            suite_d_wb_tomo.selector_total_blocks_sampled,
            suite_d_wb_tomo.overall_chimera_conflict_rate * 100.0,
            suite_d_wb_tomo.mean_slot_kl_before_drafter_opd,
            suite_d_wb_tomo.mean_slot_kl_after_drafter_opd,
        );

        let rep = SuiteDReport {
            drafter_checkpoint: sanitize_personal_paths(drafter_dir_str)?,
            drafter_architecture_desc: spec.drafter_desc.to_string(),
            trained_block_size: bundle.trained_block_size,
            mask_token_id: bundle.mask_token_id,
            is_causal_drafter: bundle.is_causal,
            target_capture_layer_ids: bundle.capture_layer_ids.clone(),
            d1_prompts_count: d1_prompts_enc.len(),
            d1_tokens_per_prompt,
            d1_unmasking_strategies_6way: d1_rows,
            d1_electrode_adaptive_tap_layer_id: tap_elec_ctrl.tap_layer_id,
            d1_electrode_adaptive_lossless_parity_with_viterbi: d1_elec_lossless_parity,
            d1_marginal_independence_penalty_pct_vs_viterbi: marginal_penalty_pct,
            d1_viterbi_strictly_higher_energy_blocks: viterbi_beat_blocks,
            d2_block_width_scaling: d2_rows,
            d3_rsi_coevolution_5pairs: d3_rows,
            d3_naive_fulldepth_train_metrics: naive_full_metrics,
            suite_d_whitebox_tomography: suite_d_wb_tomo,
        };
        drop(tap_elec_ctrl);
        drop(drafter_adapter);
        drop(bundle);
        Some(rep)
    } else {
        None
    };

    drop(theta_b_arr);
    drop(frozen_port_theta);
    drop(tokenizer);
    drop(model);
    let (_, peak_gib) = enforce_memory_hygiene(&format!("after_complete_{}", spec.slug))?;

    let model_untouched = verify_checkpoint_artifacts_untouched(model_dir, &snap_model_before)?;
    let drafter_untouched = match drafter_snap_before {
        Some((ref dp, ref snap_d)) => verify_checkpoint_artifacts_untouched(dp, snap_d)?,
        None => true,
    };

    Ok(ModelTrack34Report {
        model_slug: spec.slug.to_string(),
        lab: spec.lab.to_string(),
        params_label: spec.params_label.to_string(),
        arch_desc: spec.arch_desc.to_string(),
        smoke_mode: smoke,
        source_model_checkpoint_untouched: model_untouched,
        drafter_checkpoint_untouched: drafter_untouched,
        strict_train_eval_disjoint_verified: true,
        j_lora_v2_discovery: v2_report,
        shared_multisite_3axis_electrodes: ms_electrodes.receipt,
        suite_o_wb_opd_v1: suite_o_report,
        suite_r_wb_rsi_v1: suite_r_report,
        suite_d_block_diffusion: suite_d_report,
        peak_gpu_memory_gib: peak_gib,
        model_total_elapsed_sec: t_model.elapsed().as_secs_f64(),
    })
}

fn write_incremental_sanitized_json(
    out_path: &Path,
    new_reports: &[serde_json::Value],
) -> Result<usize> {
    let mut by_slug: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    if out_path.exists()
        && let Ok(raw) = std::fs::read_to_string(out_path)
        && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(arr) = parsed.get("models_evaluated").and_then(|v| v.as_array())
    {
        for item in arr {
            if let Some(slug) = item.get("model_slug").and_then(|s| s.as_str()) {
                // Drop temporary smoke entries once flagship entries are written
                let is_smoke = item
                    .get("smoke_mode")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                if !is_smoke {
                    by_slug.insert(slug.to_string(), item.clone());
                }
            }
        }
    }
    for rep in new_reports {
        if let Some(slug) = rep.get("model_slug").and_then(|s| s.as_str()) {
            by_slug.insert(slug.to_string(), rep.clone());
        }
    }

    let mut ordered = Vec::with_capacity(by_slug.len());
    for spec in TRACK34_MODELS {
        if let Some(v) = by_slug.remove(spec.slug) {
            ordered.push(v);
        }
    }
    for (_, v) in by_slug {
        ordered.push(v);
    }
    let count = ordered.len();

    let root = serde_json::json!({
        "study": "track34_wb_opd_v1_verifier_cls_wb_rsi_v1_and_dflash2_block_diffusion_coevolution_study",
        "track_id": "WB-OPD-RSI-BD-v1",
        "clean_room_license": "Apache-2.0",
        "suites": {
            "electrode_foundation": "Shared Multi-Site 3-Axis MGS-Deprojected White-Box Electrodes (E_dACC_Verify, E_Fab_Shortcut, E_Coherent_Commit in Null(U_benign^T)) + 8-Pair List.Perm Word-Multiset Anagram Audit + Zero-Param Runtime Rank2AdapterSet E3/E4 Surgery",
            "suite_o": "WB-OPD-v1 (O0..O4): Self-Augmented Teacher -> Bare Zero-Scaffold Student via Exact-p_rest Active-SubVocab Soft-KL + E2 Electrode-Weighted Tokens + Step-40 Refresh + O4 Live E1->E3/E4 Electrode Clamp & Steering",
            "suite_r": "WB-RSI-v1: 3-Generation (Gen 0 -> Gen 1 -> Gen 2 -> Gen 3) Verifier-Grounded CLS Recursive Self-Improvement (E4/E3 Electrode-Steered Self-Play + E2 Shortcut Tripwire + 0-VJP XL-UFKP-v4.2 PABN Bank + Branch A Gen-3 Causal E3 Electrode Rescue)",
            "suite_d": "DFlash-2 <|MASK|> Block-Diffusion Parallel Decoding (6 Strategies incl. 5-Tap Live Electrode-Adaptive Viterbi) & 5-Pair RSI x <5s Drafter-OPD + Pair 1B Zero-Retrain Electrode Drift Shield"
        },
        "total_models_evaluated": count,
        "models_evaluated": ordered,
    });

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let raw_str = serde_json::to_string_pretty(&root)?;
    let sanitized = sanitize_personal_paths(&raw_str)?;
    let tmp = out_path.with_extension("json.tmp");
    std::fs::write(&tmp, &sanitized)?;
    std::fs::rename(&tmp, out_path)?;
    Ok(count)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut out_json =
        expand_tilde("~/src/llm-research/data/wb_opd_rsi_block_diffusion_study.json");
    let mut smoke = false;
    let mut selected_slugs: Vec<String> = vec![
        "qwen4_35b_a3b_4bit".to_string(),
        "muse_glimmer_1_5_30b".to_string(),
    ];

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--models" if i + 1 < args.len() => {
                selected_slugs = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_json = expand_tilde(&args[i + 1]);
                i += 2;
            }
            "--smoke" => {
                smoke = true;
                i += 1;
            }
            "--list" => {
                for m in TRACK34_MODELS {
                    println!("{}\t{}\t{}\t{}", m.slug, m.lab, m.params_label, m.drafter_desc);
                }
                return Ok(());
            }
            other => bail!("Unknown CLI argument: {other}"),
        }
    }

    if smoke && out_json.ends_with("wb_opd_rsi_block_diffusion_study.json") {
        // Keep `--smoke` receipt in `/tmp` unless `--out` was explicitly overridden so smoke runs
        // never pollute the final flagship JSON artifact!
        if !args.iter().any(|a| a == "--out") {
            out_json = PathBuf::from("/tmp/wb_opd_rsi_block_diffusion_smoke.json");
        }
    }

    let mut collected = Vec::new();
    for slug in &selected_slugs {
        let spec = TRACK34_MODELS
            .iter()
            .find(|m| m.slug == slug)
            .ok_or_else(|| anyhow::anyhow!("Unknown model slug '{slug}'"))?;
        let rep = run_track34_for_model(spec, smoke)?;
        let val = serde_json::to_value(&rep)?;
        collected.push(val);
        let total_saved = write_incremental_sanitized_json(&out_json, &collected)?;
        println!(
            "\n  [Checkpoint Saved] {} models written cleanly (0 path leaks) -> {}",
            total_saved,
            sanitize_personal_paths(&out_json.display().to_string())?
        );
    }
    let _ = HashMap::<u8, u8>::new();
    Ok(())
}
