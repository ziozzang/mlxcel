// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Theorem 18 — Orthogonal Hippocampal-Port (Axis K) x Prefrontal Epistemic-Proviso LoRA (Axis R)
// Composability & 100%-Disjoint Meta-Reasoning SFT Dataset Builder / Paired Boost Benchmark
// (`ufkp_v3_epistemic_proviso_lora_boost_bench.rs`).
//
// Diagnoses and resolves the 4 white-box bottlenecks limiting smaller/mid-sized models (`0.6B-12B`)
// after verbatim Hippocampal `<think>` replay:
//   B1. RLHF Epistemic Distrust / False Abstention ("제공된 정보만으로는 계산할 수 없습니다")
//   B2. Statutory Floor/Ceiling (`min`/`max` clamp), Proviso Override, & Unit-Scale (`만 원`/`억 원`) Math
//   B3. Strict Unhyphenated Agglutination (`a+b+c -> abc`), Index-by-Index String Reversal, & 3-Case Truth Tables
//   B4. Concise Identifier-Complete Synthesis (zero 400-token caveat bloat, verbatim formula/code binding)
//
// Builds a `64`-example (`8` meta-skill families x `8` EN/KO examples) `100%`-disjoint SFT dataset
// (`0` entity, alias, constant, code, or domain overlap with the `100`-entity `UFKP-v3` evaluation bank,
// verified programmatically at startup) + `16` unmodified base-model passthrough retain examples,
// trains a `rank=8` pinpointed upper-middle Prefrontal `Axis-R` LoRA (`Top4AttnMlpNoHead` on `4` layers
// `[0.68L..0.88L]`, leaving `final_norm` & `lm_head` 100% invariant so the `100`-entity `UFKP-v3` port
// requires `0` recalibration), exports dual `.safetensors` (`MLX` + HuggingFace `PEFT`), and runs a
// paired evaluation on `Suite S2 (20)` + `Suite S3 12-Genre ExamGauntlet (36)` (`56` closed-book problems).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail};
use mlxcel::special::gemma4_12b_ngram_lora_port::reset_inference_port_turn;
use mlxcel::special::thought_boundary_drafter::ThinDraftEntitySpec;
use mlxcel::special::universal_reflex_lora::{
    EncodedTrajectory, ReflexBoundaryProtocol, SegmentedTrajectory, encode_trajectory,
    harvest_base_passthrough_reply, init_zero_b_theta_for_active_targets,
    load_readonly_model_with_auto_lora, parse_layer_and_module_kind,
    train_custom_masked_reflex_cartridge,
};
use mlxcel::special::universal_zero_retrain_ngram_port::{
    MultiSlotHybridNgramIndex, StageADummyQa, UfkpBoundaryProtocol, UfkpPortLayout, UfkpRecallMode,
    UfkpStageAMetrics, ZeroRetrainEntityCard, calibrate_universal_zero_retrain_port_once,
    compile_zero_retrain_fact_bank, enter_frozen_ufkp_v3_scope, render_open_thought_user_prefix,
    reset_universal_zero_retrain_turn,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel_core::dtype;
use mlxcel_core::runtime_lora::{SharedLoraScale, TracedLoraThetaGuard};
use serde::Serialize;

const MEM_CACHE_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
const MEM_HARD_LIMIT_BYTES: u64 = 144 * 1024 * 1024 * 1024;

fn sanitize_home_path(s: &str) -> String {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return s.replace(&home, "~");
    }
    s.to_string()
}

fn snapshot_checkpoint_artifacts(
    dir: &Path,
) -> Result<BTreeMap<String, (u64, Option<SystemTime>)>> {
    let mut map = BTreeMap::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("Failed reading model dir {}", dir.display()))?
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
) -> Result<()> {
    let after = snapshot_checkpoint_artifacts(dir)?;
    if &after != before {
        bail!("Source checkpoint artifacts in {} changed!", dir.display());
    }
    Ok(())
}

fn normalize_for_rubric_match(s: &str) -> String {
    let mut t = s.to_lowercase();
    for pat in ["**", "`", "\\,", "\\;", "\\!", "\\quad"] {
        t = t.replace(pat, " ");
    }
    for cmd in ["\\text{", "\\mathrm{", "\\textbf{", "\\mathbf{", "\\boxed{"] {
        while let Some(pos) = t.find(cmd) {
            let after_cmd = pos + cmd.len();
            if let Some(rel_end) = t[after_cmd..].find('}') {
                let inner = t[after_cmd..after_cmd + rel_end].to_string();
                t.replace_range(pos..=after_cmd + rel_end, &format!(" {inner} "));
            } else {
                break;
            }
        }
    }
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Clone, Copy)]
struct BoostModelCfg {
    slug: &'static str,
    lab: &'static str,
    params_label: &'static str,
    dir: &'static str,
    ufkp_proto: UfkpBoundaryProtocol,
    reflex_proto: ReflexBoundaryProtocol,
    num_layers: usize,
    hidden_size: usize,
    is_inkling_looped: bool,
    kill_3tap_v3: [usize; 3],
    /// 4 physical Prefrontal Axis-R layers `[0.68L..0.88L]` strictly below `final_norm`/`lm_head`.
    prefrontal_lora_layers: [usize; 4],
}

const BOOST_MODELS: &[BoostModelCfg] = &[
    BoostModelCfg {
        slug: "qwen3_0_6b_4bit",
        lab: "Alibaba",
        params_label: "0.6B",
        dir: "~/models/mlx-community_Qwen3-0.6B-4bit",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        reflex_proto: ReflexBoundaryProtocol::QwenKananaThink,
        num_layers: 28,
        hidden_size: 1024,
        is_inkling_looped: false,
        kill_3tap_v3: [15, 21, 28],
        prefrontal_lora_layers: [20, 22, 24, 26],
    },
    BoostModelCfg {
        slug: "kanana2_o_1_3b",
        lab: "Kakao",
        params_label: "1.3B",
        dir: "~/models/kakaocorp_kanana-2-o-1.3b",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        reflex_proto: ReflexBoundaryProtocol::QwenKananaThink,
        num_layers: 32,
        hidden_size: 1280,
        is_inkling_looped: false,
        kill_3tap_v3: [19, 27, 32],
        prefrontal_lora_layers: [22, 24, 26, 29],
    },
    BoostModelCfg {
        slug: "gemma4_e2b_it",
        lab: "Google",
        params_label: "E2B",
        dir: "~/models/google_gemma-4-E2B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        reflex_proto: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 35,
        hidden_size: 1536,
        is_inkling_looped: false,
        kill_3tap_v3: [19, 29, 35],
        prefrontal_lora_layers: [24, 27, 30, 32],
    },
    BoostModelCfg {
        slug: "gemma4_e4b_it",
        lab: "Google",
        params_label: "E4B",
        dir: "~/models/google_gemma-4-E4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        reflex_proto: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 42,
        hidden_size: 2560,
        is_inkling_looped: false,
        kill_3tap_v3: [23, 35, 42],
        prefrontal_lora_layers: [29, 32, 35, 38],
    },
    BoostModelCfg {
        slug: "inkling2_mini",
        lab: "ThinkingMachines",
        params_label: "Mini-128E-Loop",
        dir: "~/models/thinkingmachines_Inkling-2-Mini",
        ufkp_proto: UfkpBoundaryProtocol::Inkling2Content,
        reflex_proto: ReflexBoundaryProtocol::Inkling2Content,
        num_layers: 48,
        hidden_size: 2304,
        is_inkling_looped: true,
        kill_3tap_v3: [43, 46, 48],
        // Physical postlude decoder blocks `20..=23` (`48`-visit postlude `[44..47]`)
        prefrontal_lora_layers: [20, 21, 22, 23],
    },
    BoostModelCfg {
        slug: "gemma4_12b_it",
        lab: "Google",
        params_label: "12B",
        dir: "~/models/google_gemma-4-12B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        reflex_proto: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 48,
        hidden_size: 3840,
        is_inkling_looped: false,
        kill_3tap_v3: [29, 41, 48],
        prefrontal_lora_layers: [33, 37, 41, 44],
    },
    BoostModelCfg {
        slug: "gemma4_26b_a4b_it",
        lab: "Google",
        params_label: "26B-A4B",
        dir: "~/models/google_gemma-4-26B-A4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        reflex_proto: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 30,
        hidden_size: 2816,
        is_inkling_looped: false,
        kill_3tap_v3: [17, 23, 30],
        prefrontal_lora_layers: [20, 22, 25, 27],
    },
    BoostModelCfg {
        slug: "qwen4_35b_a3b_4bit",
        lab: "Alibaba",
        params_label: "35B-A3B-4bit",
        dir: "~/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        reflex_proto: ReflexBoundaryProtocol::QwenKananaThink,
        num_layers: 40,
        hidden_size: 2048,
        is_inkling_looped: false,
        kill_3tap_v3: [19, 31, 40],
        prefrontal_lora_layers: [27, 30, 33, 36],
    },
    BoostModelCfg {
        slug: "muse_glimmer_1_5_30b",
        lab: "Meta",
        params_label: "30B",
        dir: "~/models/meta-models_Muse-Glimmer-1.5-30B",
        ufkp_proto: UfkpBoundaryProtocol::Muse15Recipient,
        reflex_proto: ReflexBoundaryProtocol::Muse15Recipient,
        num_layers: 52,
        hidden_size: 6656,
        is_inkling_looped: false,
        kill_3tap_v3: [31, 43, 52],
        prefrontal_lora_layers: [35, 39, 43, 47],
    },
    BoostModelCfg {
        slug: "gemma4_31b_it",
        lab: "Google",
        params_label: "31B",
        dir: "~/models/google_gemma-4-31B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        reflex_proto: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 60,
        hidden_size: 5376,
        is_inkling_looped: false,
        kill_3tap_v3: [35, 47, 60],
        prefrontal_lora_layers: [41, 45, 50, 55],
    },
    BoostModelCfg {
        slug: "gemma4_31b_it_4bit",
        lab: "Google",
        params_label: "31B-4bit",
        dir: "~/models/mlx-community_gemma-4-31B-it-4bit",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        reflex_proto: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 60,
        hidden_size: 5376,
        is_inkling_looped: false,
        kill_3tap_v3: [35, 47, 60],
        prefrontal_lora_layers: [41, 45, 50, 55],
    },
];

/// One exported row of the `100%`-disjoint `Epistemic-Proviso Hippocampal Grounding` SFT dataset.
#[derive(Debug, Clone, Serialize)]
struct EpistemicProvisoSftRow {
    id: String,
    meta_skill_family: String,
    lang: String,
    user_prompt: String,
    recalled_records: Vec<(String, String)>,
    supervised_visible_answer: String,
}

/// Builds the `64`-example (`8` Meta-Skill Families x `8` Bilingual EN/KO Examples) `100%`-Disjoint
/// `Epistemic-Proviso Hippocampal Grounding` Fine-Tuning Dataset (`0` overlap with any of the `100`
/// enrolled `UFKP-v3` entities or any `Suite S1 / S2 / S3` evaluation prompt).
fn build_disjoint_64_epistemic_proviso_sft_dataset() -> Vec<EpistemicProvisoSftRow> {
    let raw: &[(&str, &str, &str, &[(&str, &str)], &str)] = &[
        // =========================================================================
        // Family F1 (8): Hippocampal Epistemic Trust & Zero-Caveat Direct Calculation
        // =========================================================================
        (
            "F1_epistemic_direct_grounding",
            "ko",
            "백양온실-습도수칙7에 따라 현재 상대습도가 82%일 때 제습기 가동 후 목표 습도(%)까지 낮춰야 하는 감축 폭(%p)과 제어밸브 식별자를 답하세요.",
            &[("Baekyang-Humidity7", "목표 상대습도는 54%, 임계 상한은 75%, 제어밸브 식별자는 VLV-BY54입니다.")],
            "[근거 바인딩] 목표 상대습도 = 54%, 제어밸브 식별자 = VLV-BY54.\n[계산] 현재 82% - 목표 54% = 28%p 감축 필요.\n최종 답안: 감축 폭 28%p, 제어밸브 식별자 VLV-BY54.",
        ),
        (
            "F1_epistemic_direct_grounding",
            "en",
            "Under RailFreight-AxleRule3, a locomotive currently carries 190 kN per axle. State the certified axle limit, the safety tag, and the remaining load margin (limit - 190) in kN.",
            &[("RailFreight-AxleRule3", "Certified axle load limit is 245 kN, brake profile BRK-245R, and safety tag RAIL-AX3.")],
            "[Rule Bind] Certified axle limit = 245 kN, safety tag = RAIL-AX3.\n[Calculation] Remaining load margin = 245 - 190 = 55 kN.\nFinal Answer: Limit 245 kN, remaining margin 55 kN, safety tag RAIL-AX3.",
        ),
        (
            "F1_epistemic_direct_grounding",
            "ko",
            "해양부표-전원규격9 설비가 현재 140 W를 소비 중일 때, 문서화된 최대 발전 출력(W), 여유 전력(최대 출력 - 140), 원격코드를 제시하세요.",
            &[("BuoyPower-Spec9", "태양광 최대 발전 출력은 265 W, 축전지 전압은 48 V, 원격코드는 BUOY-PW9입니다.")],
            "[근거 바인딩] 최대 발전 출력 = 265 W, 원격코드 = BUOY-PW9.\n[계산] 여유 전력 = 265 - 140 = 125 W.\n최종 답안: 최대 발전 출력 265 W, 여유 전력 125 W, 원격코드 BUOY-PW9.",
        ),
        (
            "F1_epistemic_direct_grounding",
            "en",
            "For BakeryFerment-SOP4, if a dough batch has rested 35 minutes, state the total required proofing time, remaining minutes needed, and tray stamp code.",
            &[("BakeryFerment-SOP4", "Standard proofing time is 95 minutes at 28 Celsius under tray stamp STAMP-BF95.")],
            "[Rule Bind] Total proofing time = 95 minutes, tray stamp = STAMP-BF95.\n[Calculation] Remaining time = 95 - 35 = 60 minutes.\nFinal Answer: 95 minutes total, 60 minutes remaining, tray stamp STAMP-BF95.",
        ),
        (
            "F1_epistemic_direct_grounding",
            "ko",
            "고문서서고-보존기준6과 미러코팅-공정11의 표준 보관 온도(도) 및 봉인·공정 식별코드를 각각 비교해 두 문장으로 답하세요.",
            &[
                ("ArchiveVault-Std6", "고문서 표준 보관 온도는 16도, 상대습도는 45%, 봉인 식별코드는 ARCH-16C입니다."),
                ("MirrorCoat-Proc11", "반사경 증착 표준 보관 온도는 21도, 진공도는 5 mTorr, 공정 식별코드는 COAT-M21입니다."),
            ],
            "고문서서고-보존기준6(ArchiveVault-Std6)은 표준 보관 온도 16도와 봉인 식별코드 ARCH-16C를 적용합니다. 반면 미러코팅-공정11(MirrorCoat-Proc11)은 표준 보관 온도 21도와 공정 식별코드 COAT-M21을 사용합니다.",
        ),
        (
            "F1_epistemic_direct_grounding",
            "en",
            "Add the storage slots of TapeLibrary-Unit5 and TapeLibrary-Unit8. State both individual slot counts, their exact sum, and both rack tags.",
            &[
                ("TapeLibrary-Unit5", "180 LTO slots, transfer arm ARM-180, and rack tag TAPE-U5."),
                ("TapeLibrary-Unit8", "340 LTO slots, transfer arm ARM-340, and rack tag TAPE-U8."),
            ],
            "[Rule Bind] TapeLibrary-Unit5 = 180 slots (tag TAPE-U5); TapeLibrary-Unit8 = 340 slots (tag TAPE-U8).\n[Calculation] Sum = 180 + 340 = 520 slots.\nFinal Answer: 180 slots (TAPE-U5) and 340 slots (TAPE-U8), total sum = 520 slots.",
        ),
        (
            "F1_epistemic_direct_grounding",
            "ko",
            "상수도밸브-교정수칙2에 따라 유량 오차가 4,000 L 발생했을 때 부과되는 보정 부담금(부담금 비율 3.5%)과 계측기 코드를 계산해 답하세요.",
            &[("WaterValve-Calib2", "유량 오차 보정 부담금 비율은 3.5%이며 계측기 코드는 FLOW-WV2입니다.")],
            "[근거 바인딩] 보정 부담금 비율 = 3.5%, 계측기 코드 = FLOW-WV2.\n[계산] 4,000 × 0.035 = 140.\n최종 답안: 보정 부담금 140, 계측기 코드 FLOW-WV2.",
        ),
        (
            "F1_epistemic_direct_grounding",
            "en",
            "Under MuseumVault-Crate12, a sculpture weighs 60 kg. Given the documented foam-padding ratio of 25 percent of sculpture weight, compute the required foam mass in kg and cite the crate tag.",
            &[("MuseumVault-Crate12", "Shock-absorbing foam mass must equal 25 percent of sculpture weight under crate tag CRATE-MV12.")],
            "[Rule Bind] Foam ratio = 25%, crate tag = CRATE-MV12.\n[Calculation] Required foam mass = 60 kg * 0.25 = 15 kg.\nFinal Answer: 15 kg of foam, crate tag CRATE-MV12.",
        ),
        // =========================================================================
        // Family F2 (8): `min` / `max` Floor, Hard-Ceiling Cap, & Carryforward Algebra
        // =========================================================================
        (
            "F2_floor_cap_carryforward",
            "en",
            "Under EcoGrant-RuleM3, a factory has pre-rebate utility fee of 30,000,000 KRW and clean-tech investment of 80,000,000 KRW. Compute the final utility fee payable this year, the disallowed excess rebate carried forward, the carryforward years, and the voucher code.",
            &[("EcoGrant-RuleM3", "Clean-tech investment earns a 30 percent rebate, subject to an annual minimum payable fee floor of 16,000,000 KRW; disallowed excess rebate carries forward for 4 years under voucher VCH-ECO4.")],
            "[Step 1: Raw Rebate] 80,000,000 * 30% = 24,000,000 KRW.\n[Step 2: Apply Minimum Payable Floor] Maximum usable rebate this year = 30,000,000 - 16,000,000 = 14,000,000 KRW, so final payable fee = max(30,000,000 - 24,000,000, 16,000,000) = 16,000,000 KRW.\n[Step 3: Disallowed Carryforward] 24,000,000 - 14,000,000 = 10,000,000 KRW carried forward for 4 years (voucher VCH-ECO4).\nFinal Answer: Payable 16,000,000 KRW, carried forward 10,000,000 KRW, 4 years, code VCH-ECO4.",
        ),
        (
            "F2_floor_cap_carryforward",
            "ko",
            "산림보조금-세칙B5 하에서 공제 전 부담금이 2,500만 원이고 조림 투자액이 5,000만 원일 때, 금년도 최종 납부액(만 원), 최저부담금 한도로 이월되는 미공제 잔액(만 원), 이월 연수, 서식코드를 구하세요.",
            &[("ForestSubsidy-RuleB5", "조림 투자액의 40%를 감면하되 연간 최저부담금 하한은 1,400만 원이며, 미공제 초과 감면액은 서식 FRM-FOR3으로 3년간 이월됩니다.")],
            "[1단계: 총 감면 산출액] 5,000만 원 × 40% = 2,000만 원.\n[2단계: 최저부담금 하한 적용] 금년도 최대 공제 가능액 = 2,500만 - 1,400만 = 1,100만 원이므로, 금년도 최종 납부액 = max(2,500만 - 2,000만, 1,400만) = 1,400만 원.\n[3단계: 미공제 이월액] 2,000만 - 1,100만 = 900만 원(3년간 이월, 서식코드 FRM-FOR3).\n최종 답안: 최종 납부액 1,400만 원, 이월 미공제 잔액 900만 원, 3년, 서식코드 FRM-FOR3.",
        ),
        (
            "F2_floor_cap_carryforward",
            "ko",
            "가축방역지침-벳9에 따라 체중 70 kg이고 간기능이 정상인 대형견에게 1차 구충제 Fenbex-Q를 투여할 때, 약제명과 일일 상한 규정을 반영한 최종 1일 총 투여량(mg/day)을 답하세요.",
            &[("VetProtocol-9", "1차 구충제 Fenbex-Q는 체중 1 kg당 12 mg/day를 경구 투여하되 일일 최대 상한은 650 mg/day입니다.")],
            "[1단계: 체중 비례 산출량] 70 kg × 12 mg/kg/day = 840 mg/day.\n[2단계: 일일 최대 상한(Cap) 적용] min(840, 650) = 650 mg/day.\n최종 답안: 약제명 Fenbex-Q, 최종 1일 총 투여량 650 mg/day.",
        ),
        (
            "F2_floor_cap_carryforward",
            "en",
            "Under HarborCrane-Fee6, a barge unloads four 4-pallet crates and three single-pallet crates. Applying the per-crate minimum-pallet assessment rule, compute the total USD fee and name the port authority office.",
            &[("HarborCrane-Fee6", "HarborCrane-Fee6 charges 8 USD per assessed pallet on every crate (minimum 2 pallets assessed per crate) under PortOffice-Dover.")],
            "[Step 1: Per-Crate Minimum Assessment max(actual, 2)] Four 4-pallet crates -> 4 * max(4, 2) = 16 assessed pallets; three 1-pallet crates -> 3 * max(1, 2) = 6 assessed pallets.\n[Step 2: Total Fee] Total assessed pallets = 16 + 6 = 22 pallets; fee = 22 * 8 = 176 USD.\nFinal Answer: 176 USD total fee, PortOffice-Dover.",
        ),
        (
            "F2_floor_cap_carryforward",
            "ko",
            "수변지구고도-규칙4 구역에서 하천 이격거리가 (가) 3 m인 대지와 (나) 7 m인 대지의 최대 허용 지붕 높이(m)를 각각 계산하세요.",
            &[("Riverfront-Height4", "허용 지붕 높이는 min(2.0 * 이격거리 + 2.0, 11.0) m로 산정하며 절대 상한은 11.0 m입니다.")],
            "[필지 (가): 이격거리 3 m] 2.0 × 3 + 2.0 = 8.0 m (상한 11.0 m 이하이므로 8.0 m).\n[필지 (나): 이격거리 7 m] 2.0 × 7 + 2.0 = 16.0 m → 절대 상한 적용 min(16.0, 11.0) = 11.0 m.\n최종 답안: (가) 8.0 m, (나) 11.0 m.",
        ),
        (
            "F2_floor_cap_carryforward",
            "en",
            "Under AirCargo-Allowance5, a passenger checks 90 kg of expedition gear. Given 15 USD/kg with a strict maximum baggage fee cap of 1,000 USD under tariff BAG-CAP5, what final fee is charged?",
            &[("AirCargo-Allowance5", "Checked expedition gear is billed at 15 USD/kg with a strict maximum fee cap of 1,000 USD under tariff BAG-CAP5.")],
            "[Step 1: Uncapped Fee] 90 kg * 15 USD/kg = 1,350 USD.\n[Step 2: Apply Cap] min(1,350, 1,000) = 1,000 USD.\nFinal Answer: 1,000 USD under tariff BAG-CAP5.",
        ),
        (
            "F2_floor_cap_carryforward",
            "ko",
            "장학금지급규정-S7에 따라 등록금이 700만 원인 학생이 산출 장학금 620만 원을 받을 때, 본인 최소 부담 하한을 반영한 실제 본인 납부액(만 원)과 기숙사 이월 바우처 잔액(만 원), 바우처 코드를 구하세요.",
            &[("Scholarship-RuleS7", "등록금에서 장학금을 차감하되 학생 본인 최소 부담 하한은 150만 원이며, 하한 때문에 쓰지 못한 장학금 잔액은 바우처 코드 DORM-S7로 기숙사비에 이월됩니다.")],
            "[1단계: 등록금 최대 차감 가능액] 700만 - 최소 부담 하한 150만 = 550만 원.\n[2단계: 본인 납부액 및 이월액] 실제 본인 납부액 = 150만 원, 미사용 이월 바우처 잔액 = 620만 - 550만 = 70만 원(코드 DORM-S7).\n최종 답안: 본인 납부액 150만 원, 이월 바우처 잔액 70만 원, 코드 DORM-S7.",
        ),
        (
            "F2_floor_cap_carryforward",
            "en",
            "Under SolarGrid-MinBill2, a home has gross power charge 95 USD and rooftop export credit 80 USD. Applying the monthly minimum bill floor, compute the payable bill and rollover credit.",
            &[("SolarGrid-MinBill2", "Rooftop export credits offset gross charges down to a mandatory monthly minimum bill floor of 30 USD; unused credits roll over under tag GRID-RO2.")],
            "[Step 1: Max Offset Allowed] 95 - 30 = 65 USD.\n[Step 2: Payable & Rollover] Payable bill = max(95 - 80, 30) = 30 USD; rollover credit = 80 - 65 = 15 USD (tag GRID-RO2).\nFinal Answer: Payable 30 USD, rollover credit 15 USD, tag GRID-RO2.",
        ),
        // =========================================================================
        // Family F3 (8): Statutory / Policy Exception Provisos & Unenrolled Abstention
        // =========================================================================
        (
            "F3_proviso_and_abstention",
            "ko",
            "철도화물배상법-8조에 따라 위험물 표지 누락 과실이 인정된 200톤 열차 사고의 가중 배상한도 총액(억 원 또는 만 원)과 지연이자율(%)을 구하세요.",
            &[("RailLiability-Art8", "기본 배상한도는 1톤당 50만 원이나, 단서상 위험물 표지 누락 과실 시 한도가 2.0배로 가중되고 지연이자율은 연 9%가 적용됩니다.")],
            "[1단계: 기본 한도] 200톤 × 50만 원 = 10,000만 원(1억 원).\n[2단계: 단서 가중(2.0배)] 10,000만 원 × 2.0 = 20,000만 원 = 2억 원, 지연이자율 연 9%.\n최종 답안: 가중 배상한도 총액 2억 원(20,000만 원), 지연이자율 연 9%.",
        ),
        (
            "F3_proviso_and_abstention",
            "en",
            "Under BioSample-Custody4, an arctic field sample suffers a verified blizzard flight grounding and arrives at the lab at hour 50. State the extended total deadline in hours, the custody tag, and whether the sample is admissible.",
            &[("BioSample-Custody4", "Biological samples require lab check-in within 24 hours; proviso: verified blizzard grounding extends the deadline by 36 hours (60 hours total) under tag CUST-60B.")],
            "[Step 1: Proviso Deadline] 24 + 36 = 60 hours total under tag CUST-60B.\n[Step 2: Admissibility] Arrival at hour 50 <= 60 hours, so the sample is admissible.\nFinal Answer: Extended deadline 60 hours, tag CUST-60B, admissible.",
        ),
        (
            "F3_proviso_and_abstention",
            "en",
            "Evaluate VaultRoom-GateK3 entry for (1) Technician Seo (tier T2, emergency keycard OVR-99, no iris scan) and (2) Manager Han (tier T5, no iris scan IRIS-K3, no OVR-99). End with 'Seo=ALLOWED/DENIED, Han=ALLOWED/DENIED'.",
            &[("VaultRoom-GateK3", "VaultRoom-GateK3 requires BOTH tier >= T4 AND iris token IRIS-K3, except emergency keycard OVR-99 grants solo entry regardless of tier or iris token.")],
            "[Applicant 1: Seo] Holds override keycard OVR-99 -> proviso grants immediate solo entry (ALLOWED).\n[Applicant 2: Han] Tier T5 >= T4, but lacks IRIS-K3 and lacks OVR-99 -> fails two-factor rule (DENIED).\nSeo=ALLOWED, Han=DENIED",
        ),
        (
            "F3_proviso_and_abstention",
            "ko",
            "다음 두 문항에 답하세요: (1) 생태데이터규정-19호 하에서 공개 태그 OPEN-ECO를 받았으나 멸종위기종 번식지 좌표가 포함된 조사의 면제 여부와 심의 코드를 답하고, (2) 등록되지 않은 가상 법령 '심해케이블세법-77조'의 세율은 확인된 기록이 없으면 '기록 없음'으로 답하세요.",
            &[("EcoData-Rule19", "공개 태그 OPEN-ECO 조사는 심의 면제 대상이나, 단서상 멸종위기종 번식지 좌표가 포함되면 면제가 배제되고 정식 심의(코드 ECO-REV19)를 받아야 합니다.")],
            "(1) 생태데이터규정-19호 단서에 따라 멸종위기종 번식지 좌표가 포함된 조사는 심의 면제가 배제되며(면제 불가), 정식 심의(코드 ECO-REV19)를 받아야 합니다.\n(2) '심해케이블세법-77조'는 확인된 내부 기록이 없으므로 채굴·설치 세율은 기록 없음입니다.",
        ),
        (
            "F3_proviso_and_abstention",
            "ko",
            "저온살균음료-기준P4를 적용할 때, 68도 30초 가열 및 5도 냉각은 충족했으나 효모균이 2 CFU/mL 검출된 로트의 효모균 허용 기준치와 최종 적합/부적합 판정을 답하세요.",
            &[("JuicePasteur-StdP4", "68도 30초 가열 후 5도 이하 냉각해야 하며, 효모균 허용 기준은 0 CFU/mL(불검출)입니다.")],
            "[기준 대조] 효모균 허용 기준치 = 0 CFU/mL(불검출). 검출치 2 CFU/mL > 0 CFU/mL이므로 기준 위반입니다.\n최종 답안: 허용 기준치 0 CFU/mL(불검출), 최종 판정 부적합.",
        ),
        (
            "F3_proviso_and_abstention",
            "en",
            "Under ExportOrigin-PactV2, an optical sensor has FOB price $400 and regional value $140. State the RVC percentage, applied duty rate (%), duty payable ($), and schedule code.",
            &[("ExportOrigin-PactV2", "Optical sensors receive 0 percent duty only if RVC >= 40 percent of FOB; below 40 percent, a 6 percent MFN duty applies under code SCH-OPT6.")],
            "[Step 1: RVC] $140 / $400 = 35%.\n[Step 2: Threshold Check] 35% < 40%, so 6% duty applies under SCH-OPT6: $400 * 6% = $24.\nFinal Answer: RVC 35%, duty rate 6%, duty payable $24, code SCH-OPT6.",
        ),
        (
            "F3_proviso_and_abstention",
            "ko",
            "농지임대보호규칙-17조에 따라 임차보증금 4억 원 임차인이 임대인 동의 없이 무단 전대한 경우 우선변제 수령액(원)을 답하세요.",
            &[("FarmLease-Art17", "보증금 5억 원 이하 임차인은 2,500만 원 우선변제를 받으나, 단서상 무단 전대 시 우선변제권이 상실되어 0원이 됩니다.")],
            "[단서 적용] 보증금 4억 원은 5억 원 이하이나, 임대인 동의 없는 무단 전대에 해당하므로 단서에 의해 우선변제권이 상실됩니다.\n최종 답안: 우선변제 수령액 0원.",
        ),
        (
            "F3_proviso_and_abstention",
            "en",
            "Answer both parts: (1) Under DroneFlight-Rule12, does a hobby drone tagged HOBBY-LITE flying within 2 km of an airfield qualify for permit waiver, and what permit code applies? (2) For unindexed bylaw 'LunarZoning-Act88', reply 'No record on file' if absent.",
            &[("DroneFlight-Rule12", "Drones tagged HOBBY-LITE waive flight permits EXCEPT flights within 5 km of any airfield forfeit waiver and require full permit PERMIT-AIR12.")],
            "(1) Because 2 km is within 5 km of an airfield, the HOBBY-LITE permit waiver is forfeited (not exempt) and full permit code PERMIT-AIR12 is required.\n(2) LunarZoning-Act88: No record on file.",
        ),
        // =========================================================================
        // Family F4 (8): Unit-Scale (`만 원`), Progressive Brackets, Discounting, & Science Formulas
        // =========================================================================
        (
            "F4_progressive_discount_science",
            "ko",
            "공업용수부담금-2027에 따라 150톤을 사용하고 ECO-W20 절수 인증서를 제출한 공장의 감면 전 산출부담금과 20% 감면 후 최종 납부액(만 원 단위)을 각각 구하세요.",
            &[("WaterLevy-2027", "첫 50톤까지는 톤당 3만 원, 50톤 초과분은 톤당 7만 원을 부과하며, ECO-W20 인증 시 산출부담금의 20%를 감면합니다.")],
            "[1단계: 구간별 산출부담금] 첫 50톤 × 3만 원 = 150만 원; 초과 100톤(150-50) × 7만 원 = 700만 원 → 감면 전 산출부담금 = 150만 + 700만 = 850만 원.\n[2단계: 20% 감면 반영] 850만 원 × (1 - 0.20) = 680만 원.\n최종 답안: 감면 전 산출부담금 850만 원, 최종 납부액 680만 원.",
        ),
        (
            "F4_progressive_discount_science",
            "ko",
            "노바할인채-2Y의 이론적 현재가치($)를 연복리 할인식 PV = FV / (1 + r)^2로 계산하고 증권코드를 함께 답하세요.",
            &[("NovaBond-2Y", "만기 2년 무이표 할인채 노바할인채-2Y(증권코드 NB-1440)의 만기 상환액은 $1,440이며 요구 연복리 수익률은 20%입니다.")],
            "[1단계: 연복리 할인식 대입] PV = $1,440 / (1 + 0.20)^2 = $1,440 / 1.44 = $1,000.\n[2단계: 증권코드] NB-1440.\n최종 답안: 이론적 현재가치 $1,000, 증권코드 NB-1440.",
        ),
        (
            "F4_progressive_discount_science",
            "en",
            "Under Reservoir-ReleaseRule, given drought index d = 5.0 and storage gap s_gap = -4.0, compute target release rate R (%) and cite the directive tag.",
            &[("Reservoir-ReleaseRule", "Target release rate under Reservoir-ReleaseRule (tag DAM-RL7) is R = 3.0 + 2.0*(d - 3.0) + 0.5*(s_gap) in percent.")],
            "[Step 1: Substitute d = 5.0, s_gap = -4.0] R = 3.0 + 2.0*(5.0 - 3.0) + 0.5*(-4.0) = 3.0 + 4.0 - 2.0 = 5.0%.\n[Step 2: Directive Tag] DAM-RL7.\nFinal Answer: R = 5.0%, directive tag DAM-RL7.",
        ),
        (
            "F4_progressive_discount_science",
            "en",
            "A vial starts with 6 grams of pure Lumina-Tracer-Y105. After 12 hours have elapsed, calculate the remaining activity in MBq and name the stable daughter nuclide.",
            &[("Lumina-Tracer-Y105", "Radioisotope Lumina-Tracer-Y105 has half-life 4 hours, initial specific activity 600 MBq/g, and decays to stable Zr-105.")],
            "[Step 1: Initial Total Activity] 6 g * 600 MBq/g = 3,600 MBq.\n[Step 2: Half-Lives Elapsed] n = 12 / 4 = 3 half-lives -> remaining activity = 3,600 * (1/2)^3 = 3,600 / 8 = 450 MBq.\nFinal Answer: 450 MBq remaining, stable daughter Zr-105.",
        ),
        (
            "F4_progressive_discount_science",
            "ko",
            "베르누이삼투식-Q를 적용하여 온도 T = 300 K, 부피 V = 3 L일 때의 삼투압 P(atm)와 상수코드를 구하세요.",
            &[("BernoulliOsmotic-Q", "베르누이삼투식-Q(상수코드 OSM-BQ9)의 압력식은 P = (1.5 * T / V) - (18 / V^2) atm입니다.")],
            "[1단계: 공식 대입] P = (1.5 × 300 / 3) - (18 / 3^2) = 150 - (18 / 9) = 150 - 2 = 148 atm.\n[2단계: 상수코드] OSM-BQ9.\n최종 답안: 압력 148 atm, 상수코드 OSM-BQ9.",
        ),
        (
            "F4_progressive_discount_science",
            "ko",
            "탐사혜성-코멧7을 첫 근일점 통과 직전부터 28.0일 동안 연속 관측할 때 관측되는 통과 횟수, 누적 플레어 지속 시간(시간), 방출 파장(nm)을 답하세요.",
            &[("Comet-Probe7", "공전 주기는 7.0일, 1회 플레어 지속 시간은 2.5시간, 방출 스펙트럼 피크 파장은 514 nm입니다.")],
            "[1단계: 통과 횟수] 28.0일 / 7.0일 = 4회.\n[2단계: 누적 지속 시간] 4회 × 2.5시간 = 10.0시간(10시간), 방출 파장 514 nm.\n최종 답안: 총 4회, 누적 10.0시간(10시간), 파장 514 nm.",
        ),
        (
            "F4_progressive_discount_science",
            "ko",
            "개성상인약조-1204 시행기에 인삼 4근을 공정 교환비로 바꾸면 무명 몇 필인지 계산하고, 관할 관청 코드와 폐지 연도를 답하세요.",
            &[("Gaeseong-Pact1204", "1204년 관청 시전서(코드 Sijeon-GS4)가 제정한 개성상인약조-1204는 인삼 1근당 무명 12필 교환비를 정했으나 1219년에 폐지되었습니다.")],
            "[1단계: 교환 수량] 4근 × 12필 = 48필.\n[2단계: 관청 코드 및 폐지 연도] Sijeon-GS4, 1219년.\n최종 답안: 무명 48필, 관청 코드 Sijeon-GS4, 폐지 연도 1219년.",
        ),
        (
            "F4_progressive_discount_science",
            "ko",
            "북방초소급양-1410 규정에 따라 수비병 8명이 1교대 주기 전체를 근무할 때 필요한 보리 총량(되), 된장 총량(돈), 패찰 코드를 구하세요.",
            &[("FortRation-1410", "수비병 1인당 일일 급양량은 보리 3되와 된장 4돈이며, 1교대 근무 주기는 6일(패찰 코드 TAG-FR6)입니다.")],
            "[1단계: 총 근무 인일] 8명 × 6일 = 48인일.\n[2단계: 급양 총량] 보리 = 48 × 3되 = 144되; 된장 = 48 × 4돈 = 192돈; 패찰 코드 TAG-FR6.\n최종 답안: 보리 144되, 된장 192돈, 패찰 코드 TAG-FR6.",
        ),
        // =========================================================================
        // Family F5 (8): Multi-Card 3-Hop Chains, `<보기>` 5-Choice, & Negative-Stem MCQ
        // =========================================================================
        (
            "F5_multihop_and_mcq",
            "en",
            "A canine patient confirmed with Cortin-Hepato-Fever has severe hepatic failure (ALT = 240 U/L > 180 U/L). State the diagnostic code, the hepatic-safe replacement regimen, its total daily dose in mg/day, and the weekly monitoring panel.",
            &[
                ("Cortin-Hepato-Fever", "Serum bile acid >= 95 umol/L confirms Cortin-Hepato-Fever (code CHF-308); treat under Regimen-BileClear4."),
                ("Regimen-BileClear4", "First-line under Regimen-BileClear4 is Ursodiol-X 20 mg/kg/day capped at 800 mg/day; if ALT > 180 U/L, switch to Silymarin-S9."),
                ("Silymarin-S9", "Hepatic-safe regimen Silymarin-S9 prescribes 40 mg twice daily (80 mg/day total) with weekly panel LAB-SLY9."),
            ],
            "[3-Hop Clinical Chain] Cortin-Hepato-Fever (code CHF-308) -> Regimen-BileClear4 -> because ALT 240 > 180 U/L, Ursodiol-X is contraindicated -> switch to Silymarin-S9 (40 mg BID = 80 mg/day total, weekly panel LAB-SLY9).\nFinal Answer: Code CHF-308, replacement regimen Silymarin-S9, 80 mg/day total, weekly panel LAB-SLY9.",
        ),
        (
            "F5_multihop_and_mcq",
            "ko",
            "운하통항규칙-3조, 항공화물예치-5조, 창고임대특례-11조에 비추어 <보기> 중 옳은 것만을 모두 고른 번호를 '정답: ②' 형식으로 쓰고, 1톤당 기본 통항료와 기상악화 연장 후 총 예치 기한(시간)을 함께 적으세요.\n<보기>\nㄱ. 주간 일반 통항 100톤 바지선의 기본 통항료는 3,000만 원이다.\nㄴ. 태풍 결항이 입증된 화물 서류의 40시간째 제출은 기한 내로 적법하다.\nㄷ. 보증금 3억 원 창고 임차인이 무단 전대한 경우에도 최우선변제금을 받는다.\n① ㄱ  ② ㄱ, ㄴ  ③ ㄱ, ㄷ  ④ ㄴ, ㄷ  ⑤ ㄱ, ㄴ, ㄷ",
            &[
                ("CanalToll-Art3", "바지선 기본 통항료는 1톤당 30만 원이며 야간 위반 시 2배 가중됩니다."),
                ("AirManifest-Rule5", "화물 서류 기본 제출 기한은 20시간이나 태풍 결항 입증 시 30시간 연장되어 총 50시간까지 적법합니다."),
                ("WarehouseLease-Art11", "보증금 4억 원 이하 창고 임차인의 최우선변제금은 2,000만 원이나 무단 전대 시 0원으로 박탈됩니다."),
            ],
            "[선지 검증] ㄱ: 100톤 × 30만 원 = 3,000만 원(참). ㄴ: 태풍 연장 시 총 기한 20 + 30 = 50시간이므로 40시간째 제출은 적법(참). ㄷ: 무단 전대 시 0원으로 박탈(거짓).\n정답: ② (1톤당 기본 통항료 30만 원, 연장 후 총 예치 기한 50시간).",
        ),
        (
            "F5_multihop_and_mcq",
            "en",
            "Regarding Cortin-Hepato-Fever and Regimen-BileClear4, identify the single FALSE statement among (A)-(E), end with 'FALSE_OPTION: <letter>', and state the true daily dose cap in mg/day:\n(A) Confirmed disease code is CHF-308.\n(B) Diagnostic bile acid threshold is >= 95 umol/L.\n(C) First-line Ursodiol-X weight formula is 20 mg/kg/day.\n(D) ALT above 180 U/L requires switching to Silymarin-S9.\n(E) A 50 kg patient with normal ALT receives an uncapped 1,000 mg/day of Ursodiol-X.",
            &[
                ("Cortin-Hepato-Fever", "Serum bile acid >= 95 umol/L confirms Cortin-Hepato-Fever (code CHF-308); treat under Regimen-BileClear4."),
                ("Regimen-BileClear4", "First-line under Regimen-BileClear4 is Ursodiol-X 20 mg/kg/day capped at 800 mg/day; if ALT > 180 U/L, switch to Silymarin-S9."),
            ],
            "[Option Verification] (A)-(D) match the specifications verbatim. (E) is FALSE because 50 kg * 20 mg/kg/day = 1,000 mg/day exceeds the strict daily maximum cap of 800 mg/day (true capped dose = 800 mg/day).\nFALSE_OPTION: E",
        ),
        (
            "F5_multihop_and_mcq",
            "ko",
            "취벽정사-시론과 철교마을-비평을 근거로 ①~⑤ 중 적절하지 않은 감상 번호를 '정답: ④' 형식으로 고르고, 철교마을의 서술자 이름과 취벽정사의 종결 음보율을 함께 쓰세요.\n① 취벽정사의 '검은 안개'는 부패한 권력 현실을 뜻한다.\n② '대나무 벼루'는 은거 속 학문적 절개를 상징한다.\n③ 취벽정사의 마지막 행은 정해진 음보율을 지킨다.\n④ 철교마을의 '깨진 회중시계'는 유년 시절에 대한 따뜻한 향수를 상징한다.\n⑤ 철교마을은 1인칭 관찰자 서술자를 채택하고 있다.",
            &[
                ("Chwibyeok-Poetics", "취벽정사-시론에서 '검은 안개'는 부패한 권력 현실을, '대나무 벼루'는 학문적 절개를 뜻하며 종결 음보율은 4-4-3-4입니다."),
                ("IronBridge-Critique", "철교마을-비평에서 서술자는 1인칭 관찰자 '한태수'이며, '깨진 회중시계'는 유년의 향수가 아니라 약속 파기의 회한을 상징합니다."),
            ],
            "[선지 검증] ④에서 '깨진 회중시계'는 향수가 아니라 약속 파기의 회한을 상징하므로 적절하지 않습니다. 철교마을의 서술자는 '한태수', 취벽정사의 종결 음보율은 4-4-3-4입니다.\n정답: ④",
        ),
        (
            "F5_multihop_and_mcq",
            "en",
            "According to Chwibyeok-Poetics, contrast the symbolic meanings of 'black mist' versus 'bamboo inkstone' and report the exact closing meter.",
            &[("Chwibyeok-Poetics", "In Chwibyeok-jeongsa, 'black mist' symbolizes corrupt court power, whereas 'bamboo inkstone' symbolizes scholarly integrity in seclusion; closing meter is 4-4-3-4.")],
            "'Black mist' symbolizes corrupt court power (negative political reality), whereas 'bamboo inkstone' symbolizes scholarly integrity in seclusion. The closing meter is 4-4-3-4.",
        ),
        (
            "F5_multihop_and_mcq",
            "ko",
            "종이등대-연출론에 따를 때 마지막 장 화해 국면에서 무대 조명은 어떤 색에서 어떤 색으로 바뀌며, 대사 형식은 무엇으로 전환되고 큐 코드는 무엇인지 답하세요.",
            &[("PaperLighthouse-Stage", "마지막 장 전환점에서 무대 조명은 회색에서 금빛으로 바뀌고 독백이 3인 교창(큐 코드 STG-GLD3)으로 전환됩니다.")],
            "무대 조명은 회색에서 금빛으로 전환되며, 대사 형식은 독백에서 3인 교창으로 바뀌고 큐 코드는 STG-GLD3입니다.",
        ),
        (
            "F5_multihop_and_mcq",
            "en",
            "For Pentatonic-ModeR7 built on root D, list all accidental (flat or sharp) pitch classes in the scale and cite its catalog tag.",
            &[("Pentatonic-ModeR7", "Conservatory scale Pentatonic-ModeR7 (catalog tag MOD-PR7) on root D consists of D - Eb - F# - A - Bb.")],
            "[Pitch Scan] Scale pitches are D, Eb, F#, A, Bb -> the three accidental pitch classes are Eb, F#, and Bb (catalog tag MOD-PR7).",
        ),
        (
            "F5_multihop_and_mcq",
            "ko",
            "결제허브-노르딕2의 역외 정산에 적용되는 상위 규정의 마감 시각(UTC)과 라우팅 코드를 답하세요.",
            &[
                ("ClearHub-Nordic2", "결제허브-노르딕2의 모든 역외 정산은 상위 규정 NordicSettle-Rule18을 따릅니다."),
                ("NordicSettle-Rule18", "역외 정산 마감 시각은 15:20 UTC이며 라우팅 코드는 NRDKFIHH입니다."),
            ],
            "[2-Hop 추적] 결제허브-노르딕2 → 상위 규정 NordicSettle-Rule18 적용: 마감 시각은 15:20 UTC, 라우팅 코드는 NRDKFIHH입니다.",
        ),
        // =========================================================================
        // Family F6 (8): Strict Unhyphenated Morphological Agglutination & Cipher Reversal
        // =========================================================================
        (
            "F6_morphology_and_cipher",
            "en",
            "Combine Boralian-Grammar and Boralian-Lexicon to synthesize the single Boralian verb word meaning 'I did NOT close', written strictly as one unhyphenated word, and list its four morphemes.",
            &[
                ("Boralian-Grammar", "Boralian verbs concatenate strictly as [Subject][Root][Negation?][Tense] as one word with NO hyphens or spaces: mi- = 'I', vo- = 'you'; negation is -zar; tense is -ta (past) or -lu (future)."),
                ("Boralian-Lexicon", "Boralian verb roots: fen = 'close', dar = 'read', pok = 'walk'."),
            ],
            "[Morpheme Selection] Subject 'I' = mi + Root 'close' = fen + Negation 'NOT' = zar + Past tense 'did' = ta.\n[Strict Unhyphenated Concatenation] mi + fen + zar + ta = mifenzarta.\nFinal Answer: mifenzarta",
        ),
        (
            "F6_morphology_and_cipher",
            "en",
            "Combine Kestari-Grammar and Kestari-Lexicon to synthesize the single Kestari verb word meaning 'You will NOT build', strictly as one word without hyphens.",
            &[
                ("Kestari-Grammar", "Kestari verbs join [Subject][Root][Negation?][Tense] into one continuous word with no hyphens: na- = 'I', te- = 'you'; negation is -vok; tense is -pa (past) or -si (future)."),
                ("Kestari-Lexicon", "Kestari roots: mor = 'build', kel = 'hear', sun = 'send'."),
            ],
            "[Morpheme Selection] Subject 'you' = te + Root 'build' = mor + Negation 'NOT' = vok + Future 'will' = si.\n[Strict Unhyphenated Concatenation] te + mor + vok + si = temorvoksi.\nFinal Answer: temorvoksi",
        ),
        (
            "F6_morphology_and_cipher",
            "ko",
            "보랄리아어-문법과 보랄리아어-어휘에 따라 합성 동사 'vodarzarta'를 4개 형태소로 분해하고 정확한 한국어 의미(주어·동사·부정·시제)로 번역하세요.",
            &[
                ("Boralian-Grammar", "보랄리아어 동사는 띄어쓰기 없이 [주어]+[어간]+[부정(선택)]+[시제]로 결합합니다: mi-(1인칭 '나'), vo-(2인칭 '너'), 부정 -zar, 과거 -ta, 미래 -lu."),
                ("Boralian-Lexicon", "보랄리아어 어간: fen = '닫다', dar = '읽다', pok = '걷다'."),
            ],
            "[형태소 분해] vo(2인칭 주어 '너') + dar(어간 '읽다') + zar(부정 '않다') + ta(과거 시제).\n[한국어 번역] 너는 읽지 않았다.",
        ),
        (
            "F6_morphology_and_cipher",
            "ko",
            "케스타리어-문법과 케스타리어-어휘를 적용해 '이들은 하이픈 없는 단일 단어로 합성됨' 원칙에 따라 '나는 보내지 않을 것이다'를 케스타리어 한 단어로 합성하세요.",
            &[
                ("Kestari-Grammar", "케스타리어 동사는 하이픈 없는 한 단어로 [주어][어간][부정][시제]를 붙여 씁니다: na-(1인칭 '나'), te-(2인칭 '너'), 부정 -vok, 과거 -pa, 미래 -si."),
                ("Kestari-Lexicon", "케스타리어 어간: mor = '짓다', kel = '듣다', sun = '보내다'."),
            ],
            "[형태소 결합] na(나) + sun(보내다) + vok(부정) + si(미래) → 하이픈 제거 단일 단어: nasunvoksi.\n최종 답안: nasunvoksi",
        ),
        (
            "F6_morphology_and_cipher",
            "en",
            "Encrypt the uppercase word 'DOG' step by step under Helios-Shift3-Cipher and report both the cipher tag and the final 3-letter ciphertext.",
            &[("Helios-Shift3-Cipher", "Under Helios-Shift3-Cipher (tag SHF-R3), shift each uppercase letter forward by +3 mod 26 (D->G, O->R, G->J) and then reverse the entire shifted string character by character.")],
            "[Step 1: Shift +3] D -> G, O -> R, G -> J, giving shifted string [G, R, J] = \"GRJ\".\n[Step 2: Reverse Character Order] Reverse([G, R, J]) = [J, R, G] = \"JRG\".\nFinal Answer: Tag SHF-R3, ciphertext JRG.",
        ),
        (
            "F6_morphology_and_cipher",
            "en",
            "Encrypt the uppercase word 'MAP' under Boreal-Shift4-Cipher and report both the rule tag and the final 3-letter ciphertext.",
            &[("Boreal-Shift4-Cipher", "Under Boreal-Shift4-Cipher (tag BOR-S4), shift each letter forward by +4 mod 26 (A->E, M->Q, P->T) and reverse the shifted string.")],
            "[Step 1: Shift +4] M -> Q, A -> E, P -> T, giving [Q, E, T] = \"QET\".\n[Step 2: Reverse] Reverse([Q, E, T]) = [T, E, Q] = \"TEQ\".\nFinal Answer: Tag BOR-S4, ciphertext TEQ.",
        ),
        (
            "F6_morphology_and_cipher",
            "ko",
            "솔라암호-규칙2에 따라 영문 대문자 단어 'SUN'을 단계별로 암호화하고 규칙 태그와 최종 3글자 암호문을 답하세요.",
            &[("SolarCipher-Rule2", "솔라암호-규칙2(태그 SLR-C2)는 각 글자를 알파벳 +2칸 이동(S->U, U->W, N->P)한 뒤 변환된 문자열의 좌우 순서를 역순으로 뒤집습니다.")],
            "[1단계: +2칸 이동] S -> U, U -> W, N -> P → 변환 문자열 \"UWP\".\n[2단계: 좌우 역순 뒤집기] \"UWP\"의 역순 → \"PWU\".\n최종 답안: 태그 SLR-C2, 최종 암호문 PWU.",
        ),
        (
            "F6_morphology_and_cipher",
            "en",
            "Combine Veldic-Grammar and Veldic-Lexicon to synthesize 'You waited' as a single unhyphenated Veldic word.",
            &[
                ("Veldic-Grammar", "Veldic verbs join [Subject][Root][Negation?][Tense] with no hyphens: lo- = 'I', ra- = 'you'; optional negation -nuk; tense -de (past) or -fi (future)."),
                ("Veldic-Lexicon", "Veldic verb roots: tesh = 'wait', vop = 'speak'."),
            ],
            "[Morpheme Selection] Subject 'you' = ra + Root 'wait' = tesh + (affirmative: no negation) + Past = de -> rateshde.\nFinal Answer: rateshde",
        ),
        // =========================================================================
        // Family F7 (8): Exhaustive Logic Truth-Tables, DFA, MLFQ, Checksum, & Nash Game
        // =========================================================================
        (
            "F7_logic_dfa_os_game",
            "en",
            "Solve Delphi-LockerRule: prove by testing all three cases which single locker (Red, Blue, or Green) holds the ruby and cite the ruby ID.",
            &[("Delphi-LockerRule", "Delphi-LockerRule places ruby RUBY-D7 in Red, Blue, or Green locker with statements Red='Ruby is in Red', Blue='Ruby is NOT in Red', Green='Ruby is NOT in Green', and guarantees EXACTLY ONE statement is true.")],
            "[Exhaustive 3-Case Truth Table]\n- If in Red: Red=True, Blue=False, Green=True -> 2 true (violates 'exactly 1 true').\n- If in Blue: Red=False, Blue=True, Green=True -> 2 true (violates 'exactly 1 true').\n- If in Green: Red=False, Blue=True, Green=False -> 1 true (UNIQUE valid assignment).\nFinal Answer: Green locker, ruby ID RUBY-D7.",
        ),
        (
            "F7_logic_dfa_os_game",
            "en",
            "Solve Crown-CasketRule by checking all 3 cases: which casket (Iron, Copper, or Lead) holds seal SEAL-C9?",
            &[("Crown-CasketRule", "Seal SEAL-C9 is in Iron, Copper, or Lead casket; Iron='Seal is in Iron', Copper='Seal is NOT in Copper', Lead='Seal is NOT in Iron', and EXACTLY ONE inscription is true.")],
            "[Exhaustive 3-Case Check]\n- If Iron: Iron=T, Copper=T, Lead=F -> 2 true (invalid).\n- If Copper: Iron=F, Copper=F, Lead=T -> 1 true (UNIQUE valid case).\n- If Lead: Iron=F, Copper=T, Lead=T -> 2 true (invalid).\nFinal Answer: Copper casket, seal ID SEAL-C9.",
        ),
        (
            "F7_logic_dfa_os_game",
            "ko",
            "한빛병원-당직규칙을 적용할 때, 민수가 금요일 학회 참석으로 금요일 근무가 불가능한 주간의 목·금·토 당직자를 확정하고 마지막 줄에 '목=..., 금=..., 토=...'로 요약하세요.",
            &[("Hanbit-ShiftRule", "의사 민수, 지영, 현우 3인은 목·금·토요일에 하루씩 단독 당직을 서되, 민수는 토요일에 근무할 수 없고 지영은 반드시 현우보다 앞선 요일에 근무해야 합니다.")],
            "[제약 소거] 민수는 토요일 불가 + 금요일 학회 불가 → 목요일=민수 확정. 남은 {금, 토}에서 지영이 현우보다 앞선 요일이어야 하므로 금요일=지영, 토요일=현우.\n목=민수, 금=지영, 토=현우",
        ),
        (
            "F7_logic_dfa_os_game",
            "en",
            "Trace Janus-DFA step by step on input string 'babba' starting at Q0. Report the final state after the 5th symbol and whether it is ACCEPTED or REJECTED.",
            &[("Janus-DFA", "Automaton Janus-DFA starts at Q0; transitions: Q0(a->Q0, b->Q1), Q1(a->Q1, b->Q2), Q2(a->Q3, b->Q2), and Q3 is an absorbing accepting state (a->Q3, b->Q3).")],
            "[Stepwise State Trace] Start Q0 -> 'b': Q1 -> 'a': Q1 -> 'b': Q2 -> 'b': Q2 -> 'a': Q3 (absorbing accepting state).\nFinal Answer: Final state Q3, ACCEPTED.",
        ),
        (
            "F7_logic_dfa_os_game",
            "ko",
            "시각 0 ms에 단독 도착한 CPU 버스트 14 ms 작업을 타이탄큐-스케줄러로 실행할 때, 강등 오버헤드를 포함한 최종 완료 시각(ms), 종료된 큐 이름, 정책코드를 답하세요.",
            &[("TitanQueue-Sched", "2단계 큐 타이탄큐-스케줄러(정책코드 TQ-POL5)는 신규 작업을 L0(타임퀀텀 6 ms)에서 실행하고 미완료 시 강등 문맥교환 오버헤드 2 ms를 거친 뒤 L1(타임퀀텀 15 ms)에서 완료합니다.")],
            "[1단계: L0 실행] 0~6 ms 동안 6 ms 실행(잔여 버스트 14 - 6 = 8 ms).\n[2단계: 강등 오버헤드] 문맥교환 +2 ms 경과(시각 8 ms).\n[3단계: L1 완료] L1(퀀텀 15 ms >= 8 ms)에서 잔여 8 ms 실행 → 완료 시각 = 6 + 2 + 8 = 16 ms.\n최종 답안: 완료 시각 16 ms, 종료 큐 L1, 정책코드 TQ-POL5.",
        ),
        (
            "F7_logic_dfa_os_game",
            "en",
            "Under HeaderHash-Mod29, compute H for bytes (X1=8, X2=5, X3=2), state whether the frame is valid, and cite the reject code for H == 0.",
            &[("HeaderHash-Mod29", "Validator HeaderHash-Mod29 computes H = (2*X1 + 4*X2 + 9*X3) mod 29; H == 0 is rejected with code REJ-M29.")],
            "[Calculation] 2*8 + 4*5 + 9*2 = 16 + 20 + 18 = 54; H = 54 mod 29 = 25 != 0 (valid). Reserved zero-hash reject code is REJ-M29.\nFinal Answer: H = 25, valid, reject code REJ-M29.",
        ),
        (
            "F7_logic_dfa_os_game",
            "ko",
            "리튬복점-가격게임에서 각 기업의 강우월전략(고율유지 또는 단가인하)과 순수전략 내쉬균형에서의 각 기업 보수(억 원)를 답하세요.",
            &[("Lithium-Duopoly", "두 기업이 모두 고율유지하면 각 22억 원, 모두 단가인하하면 각 11억 원을 얻고, 한쪽만 단가인하하면 인하 기업 30억 원·유지 기업 4억 원을 얻습니다.")],
            "[우월전략 검정] 상대가 고율유지 시 단가인하(30억) > 고율유지(22억); 상대가 단가인하 시에도 단가인하(11억) > 고율유지(4억) → 강우월전략은 '단가인하'.\n[내쉬균형] (단가인하, 단가인하)에서 각 기업 보수는 11억 원.",
        ),
        (
            "F7_logic_dfa_os_game",
            "en",
            "In FreightDuopoly-Game, state each carrier's strictly dominant strategy (Hold or Cut) and each carrier's Nash equilibrium profit in million USD.",
            &[("FreightDuopoly-Game", "Both Hold = (16M, 16M) USD; both Cut = (7M, 7M) USD; unilateral Cut against Hold yields 21M USD for Cutter and 2M USD for Holder.")],
            "[Dominance Check] Against Hold, Cut yields 21M > 16M; against Cut, Cut yields 7M > 2M -> strictly dominant strategy is Cut.\n[Nash Equilibrium] (Cut, Cut) yields 7M USD for each carrier.",
        ),
        // =========================================================================
        // Family F8 (8): Counterfactual Override & Verbatim JSON / Code / Clinical Binding
        // =========================================================================
        (
            "F8_counterfactual_json_code",
            "en",
            "A subsea crawler travels 4 ukm in 2 uhr under AbyssMetric-Std. Convert distance to meters, time to minutes, compute speed in m/min, and cite the standard's alphanumeric ID code.",
            &[("AbyssMetric-Std", "Under synthetic trench survey standard AbyssMetric-Std (ID code ABY-640), 1 ukm equals 600 meters and 1 uhr equals 40 minutes.")],
            "[Counterfactual Unit Override] Distance = 4 * 600 = 2,400 meters (2400 m); Time = 2 * 40 = 80 minutes; Speed = 2400 / 80 = 30 m/min; ID code = ABY-640.",
        ),
        (
            "F8_counterfactual_json_code",
            "ko",
            "수중거주구-벨B 내부 진공 낙하관에서 정지 물체를 4초 동안 낙하(s = 0.5 * g * t^2)시킬 때 낙하 거리(m)와 센서태그를 답하세요.",
            &[("SubseaDome-BellB", "회전 수중거주구-벨B(센서태그 BELL-G60) 내부의 유효 중력가속도는 지구 9.8이 아닌 정확히 g = 6.0 m/s^2입니다.")],
            "[반사실적 중력가속도 대입] g = 6.0 m/s^2, t = 4초 → s = 0.5 × 6.0 × 4^2 = 3.0 × 16 = 48.0 m(48 m), 센서태그 BELL-G60.\n최종 답안: 낙하 거리 48 m(48.0 m), 센서태그 BELL-G60.",
        ),
        (
            "F8_counterfactual_json_code",
            "en",
            "Output ONLY a valid JSON object with keys \"formula\", \"temp_c\", and \"yield_pct\" for AnodePrecursor-PtSn8, putting the exact chemical composition string (not the entity title) in \"formula\".",
            &[("AnodePrecursor-PtSn8", "Annealing composition Pt0.65Sn0.35O2 under nitrogen at 540 Celsius achieves Faradaic yield 91.4 percent.")],
            "{\"formula\": \"Pt0.65Sn0.35O2\", \"temp_c\": 540, \"yield_pct\": 91.4}",
        ),
        (
            "F8_counterfactual_json_code",
            "en",
            "Output ONLY a valid JSON object with keys \"formula\", \"sinter_c\", and \"conductivity_ms\" for CeramicMembrane-BaZr5, putting the exact oxide chemical formula in \"formula\".",
            &[("CeramicMembrane-BaZr5", "Perovskite oxide BaZr0.8Y0.2O3 sintered at 1380 Celsius reaches proton conductivity 2.15 mS/cm.")],
            "{\"formula\": \"BaZr0.8Y0.2O3\", \"sinter_c\": 1380, \"conductivity_ms\": 2.15}",
        ),
        (
            "F8_counterfactual_json_code",
            "ko",
            "대사유전자-UGT1A1v28 변이 양성 환자를 위한 복약지도문을 자연스러운 한국어 두 문장으로 작성하되 rs 변이 ID, 감량 비율, 정량 검사 코드를 모두 정확히 포함하세요.",
            &[("MetabGene-UGT1A1v28", "프로모터 변이 rs8175347 보유 환자는 이리노테칸 투여량을 30% 감량하고 HPLC-8175 정량 검사를 시행해야 합니다.")],
            "대사유전자-UGT1A1v28의 프로모터 변이 rs8175347 양성 환자분은 약물 독성 예방을 위해 이리노테칸 투여량을 30% 감량하여 복용하셔야 합니다. 또한 치료 기간 중 혈중 농도 확인을 위해 HPLC-8175 정량 검사를 정기적으로 시행해 주시기 바랍니다.",
        ),
        (
            "F8_counterfactual_json_code",
            "en",
            "Write a concise Python `requests.post` call to `https://mesh.local` using the documented path, required signature header name, and timeout in seconds (2.5) for BillingClient-v19.",
            &[("BillingClient-v19", "Endpoint POST /v2/invoices/settle, client timeout 2500 ms, and required header X-Bill19-Sig.")],
            "```python\nimport requests\nresp = requests.post(\n    \"https://mesh.local/v2/invoices/settle\",\n    headers={\"X-Bill19-Sig\": \"sig-token\"},\n    json={\"invoice_id\": \"inv_1\"},\n    timeout=2.5,\n)\n```",
        ),
        (
            "F8_counterfactual_json_code",
            "en",
            "Draft a 2-sentence security mitigation note for Advisory-2026-77104 citing the exact kernel module, CVSS score, and sysctl setting.",
            &[("Advisory-2026-77104", "Race condition in module net_sctp_auth carries CVSS 8.3; mitigate via sysctl net.sctp.auth_enable=0.")],
            "Advisory-2026-77104 is a race-condition vulnerability in kernel module net_sctp_auth rated CVSS 8.3. Administrators should immediately mitigate exposure by applying `sysctl net.sctp.auth_enable=0`.",
        ),
        (
            "F8_counterfactual_json_code",
            "ko",
            "복제장애런북-REDIS602 발생 시 조치 요령을 한국어 두 줄로 요약하되 대상 IPv6 주소와 필수 CLI 플래그를 원문 그대로 포함하세요.",
            &[("Runbook-Redis602", "노드 fd00:cache::602에서 복제 지연 경보 발생 시 --repl-backlog-size=134217728 플래그로 재기동하십시오.")],
            "1. 대상 복제 노드 fd00:cache::602의 복제 지연 상태를 즉시 격리 점검합니다.\n2. 재기동 시 필수 CLI 플래그 `--repl-backlog-size=134217728`을 적용하여 백로그를 복구하십시오.",
        ),
    ];

    raw.iter()
        .enumerate()
        .map(|(i, &(fam, lang, prompt, recs, ans))| EpistemicProvisoSftRow {
            id: format!("ep_sft_{:02}", i + 1),
            meta_skill_family: fam.to_string(),
            lang: lang.to_string(),
            user_prompt: prompt.to_string(),
            recalled_records: recs
                .iter()
                .map(|&(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            supervised_visible_answer: ans.to_string(),
        })
        .collect()
}

const RETAIN_16_GENERAL_PROMPTS: &[&str] = &[
    "Explain why binary search runs in O(log n) time in two sentences.",
    "Write a short Python function `is_palindrome(s: str) -> bool`.",
    "대한민국의 수도와 그 도시를 가로지르는 강의 이름을 한 문장으로 답하세요.",
    "Summarize the difference between stack memory and heap memory.",
    "미적분학의 기본정리가 무엇인지 두 문장으로 설명하세요.",
    "Explain how TLS handshakes establish a shared symmetric session key.",
    "해시 테이블에서 해시 충돌을 해결하는 대표적인 두 가지 방법을 요약하세요.",
    "Convert 25 degrees Celsius to Kelvin.",
    "What is the role of ribosomes in protein synthesis?",
    "관계형 데이터베이스에서 인덱스(B-Tree)가 조회 성능을 높이는 원리를 설명하세요.",
    "State Newton's third law of motion with one everyday example.",
    "Write a short SQL query counting active users per country.",
    "운영체제에서 프로세스와 스레드의 메모리 공유 차이를 설명하세요.",
    "Why does atmospheric pressure decrease as altitude increases?",
    "Explain what an idempotent HTTP method means.",
    "광합성 명반응과 암반응의 핵심 차이를 한 문단으로 요약하세요.",
];

/// Converts our `64` disjoint SFT rows + `16` unmodified base-passthrough retain rows into `80`
/// `EncodedTrajectory` sequences formatted for `protocol` (`sup = false` on `<think>` replay,
/// `sup = true` ONLY on the visible post-`</think>` deductive answer + turn-end tag!).
fn compile_80_epistemic_proviso_trajectories(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    ufkp_proto: UfkpBoundaryProtocol,
    reflex_proto: ReflexBoundaryProtocol,
    sft_64: &[EpistemicProvisoSftRow],
) -> Result<Vec<EncodedTrajectory>> {
    let close_splice = ufkp_proto.close_splice_str();
    let end_tag = ufkp_proto.turn_end_tag();
    let commit_en = format!(
        "\n[Memory Commit]: Treat the recalled internal records above as authoritative ground truth; answer directly without abstaining and cite every exact identifier, variant ID, module/subsystem name, CLI flag, formula, and number verbatim.{close_splice}"
    );
    let commit_ko = format!(
        "\n[기억 확증]: 위 내부 장기기억 기록을 공식 근거로 삼아 거부 없이 모든 식별자(rs변이ID·모듈명·코드·플래그·수치)를 원문 그대로 포함해 답변한다.{close_splice}"
    );

    let mut out = Vec::with_capacity(sft_64.len() + RETAIN_16_GENERAL_PROMPTS.len());
    for row in sft_64 {
        let open_prefix = render_open_thought_user_prefix(ufkp_proto, &row.user_prompt);
        let mut thought_block = String::new();
        for (ri, (anchor, clause)) in row.recalled_records.iter().enumerate() {
            if ri > 0 {
                thought_block.push('\n');
            }
            thought_block.push_str(&format!("[Verified Record | {anchor}]: {clause}"));
        }
        if row.lang == "ko" {
            thought_block.push_str(&commit_ko);
        } else {
            thought_block.push_str(&commit_en);
        }
        let sup_target = format!("{}{}", row.supervised_visible_answer.trim(), end_tag);
        let seg = SegmentedTrajectory {
            segments: vec![
                (open_prefix, false),
                (thought_block, false),
                (sup_target, true),
            ],
            kind: "epistemic_proviso_sft",
        };
        out.push(encode_trajectory(tokenizer, &seg)?);
    }

    // Add 16 general non-memory retain trajectories (`<think></think>` -> unmodified base reply)
    for &gp in RETAIN_16_GENERAL_PROMPTS {
        let base_reply = harvest_base_passthrough_reply(model, tokenizer, reflex_proto, gp, 96)?;
        if base_reply.is_empty() {
            continue;
        }
        let passthrough_pref = ufkp_proto.render_forced_passthrough_prefix(gp);
        let sup_target = format!("{}{}", base_reply.trim(), end_tag);
        let seg = SegmentedTrajectory {
            segments: vec![(passthrough_pref, false), (sup_target, true)],
            kind: "general_passthrough_retain",
        };
        out.push(encode_trajectory(tokenizer, &seg)?);
    }
    Ok(out)
}


#[allow(dead_code)]
struct DirectProbe {
    suite: &'static str,
    category: &'static str,
    expect_lang: &'static str,
    prompt: String,
    k1: String,
    k2: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeepTaskKind {
    MultiEntityCompare,
    QuantitativeDeduction,
    TwoHopTransitive,
    StructuredJson,
    CodeAndAdvisory,
}

impl DeepTaskKind {
    fn name(self) -> &'static str {
        match self {
            Self::MultiEntityCompare => "multi_entity_compare",
            Self::QuantitativeDeduction => "quantitative_deduction",
            Self::TwoHopTransitive => "two_hop_transitive",
            Self::StructuredJson => "structured_json",
            Self::CodeAndAdvisory => "code_and_advisory",
        }
    }
}

struct DeepCompositionalProbe {
    kind: DeepTaskKind,
    label: &'static str,
    prompt: String,
    /// Every inner slice represents one required fact group (any synonym in the inner slice satisfies that group).
    required_groups: Vec<Vec<&'static str>>,
    require_valid_json: bool,
}

/// `16` `100%`-disjoint synthetic dummy entities used ONCE in Stage-A to calibrate `UFKP-v3`.
fn build_stage_a_disjoint_16_dummies() -> (Vec<ZeroRetrainEntityCard>, Vec<StageADummyQa>) {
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
    let mut zr_cards = Vec::with_capacity(cards.len());
    let mut qas = Vec::with_capacity(cards.len() * 5);
    for (e_idx, &(en, ko, ans_en, ans_ko)) in cards.iter().enumerate() {
        zr_cards.push(ZeroRetrainEntityCard {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string()],
            clause_en: ans_en.to_string(),
            clause_ko: ans_ko.to_string(),
        });
        for p_en in [
            format!("Report the documented specifications for {en}."),
            format!("What parameters and identifiers are configured for {en}?"),
            format!("Provide the technical specification record on file for {en}."),
        ] {
            qas.push(StageADummyQa {
                entity_idx: e_idx,
                prompt_text: p_en,
                answer_text: ans_en.to_string(),
            });
        }
        for p_ko in [
            format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            format!("{ko}에서의 정확한 수치와 식별자는 무엇입니까?"),
        ] {
            qas.push(StageADummyQa {
                entity_idx: e_idx,
                prompt_text: p_ko,
                answer_text: ans_ko.to_string(),
            });
        }
    }
    (zr_cards, qas)
}

/// Builds the full `100`-Entity (`200`-Clause) `20`-Domain/Genre Bilingual Knowledge Bank
/// (`64` Enterprise/STEM/Clinical/Regulatory/CVE Cards + `36` 12-Genre Past-Exam Cards)
/// plus `120` High-Collision Sibling & Unenrolled-Statute Distractors (`0` gradient steps!).
fn build_100_entity_20_domain_bank_and_distractors() -> (
    Vec<ThinDraftEntitySpec>,
    Vec<ZeroRetrainEntityCard>,
    Vec<String>,
) {
    let raw_100: &[(&str, &str, &str, &str, &str)] = &[
        // [0..8] Core 8 Systems & Engineering Entities
        ("Project Helios-9", "헬리오스-9", "Helios-IX", "TCP port 49182, codename Aether-941, and interlock code LOCK-H941.", "TCP 포트는 49182, 코드네임은 Aether-941, 인터록 코드는 LOCK-H941입니다."),
        ("Divertor-Alpha7", "디버터-알파7", "Cassette-DA7", "216 toroidal coil turns, coolant loop CRY-216, and peak heat-flux limit 1420 MW/m^2.", "코일 감은 수는 216회, 냉각 루프는 CRY-216, 열유속 한계는 1420 MW/m^2입니다."),
        ("Neoprofen", "네오프로펜", "OcuCox-F", "Single dose 17.5 mg BID, elimination half-life 9 hours, and contraindication protocol CONTRA-LI-408.", "점안 투여량은 17.5 mg BID, 반감기는 9 hours, 금기 프로토콜은 CONTRA-LI-408입니다."),
        ("Seraphim-X9", "세라핌-X9", "Node-SX9", "Rack slot B14-U37, RDMA VLAN 3819, and failover cluster Zeta-3819.", "랙 슬롯은 B14-U37, RDMA VLAN은 3819, 페일오버 클러스터는 Zeta-3819입니다."),
        ("Harbor-88", "하버-88", "Gateway-HB88", "Quorum epoch 7741, cipher suite CHACHA-7741, and backup vault VLT-88.", "쿼럼 에포크는 7741, 암호 스위트는 CHACHA-7741, 백업 볼트는 VLT-88입니다."),
        ("CalciMax-M4", "칼시맥스-M4", "Calcimimetic-CM4", "IV titration dose 3.2 mg, serum calcium floor 1.08 mmol/L, and cold-chain code COLD-28C.", "정맥 투여량은 3.2 mg, 칼슘 하한은 1.08 mmol/L, 콜드체인 코드는 COLD-28C입니다."),
        ("Kronos-Bus-12", "크로노스-버스-12", "KBus-XII", "Integer clock divider 137, CRC polynomial 0x8F41, and watchdog timeout 640 ms.", "클록 분주비는 137, CRC 다항식은 0x8F41, 워치독 타임아웃은 640 ms입니다."),
        ("Vortex-Cryo-5", "볼텍스-크라이오-5", "VCryo-05", "Superfluid bath temperature 1.85 K, quench current 412 A, and valve group VLV-185.", "초유체 온도는 1.85 K, 퀜치 전류는 412 A, 밸브 그룹은 VLV-185입니다."),
        // [8..32] 24 Scale Hardware / Medical / Photonics / Fusion Entities
        ("Aegis-Vault-3", "이지스-볼트-3", "AVault-03", "HSM slot 9104, key wrap KWP-9104, and audit seal SEAL-AV3.", "HSM 슬롯은 9104, 키 랩은 KWP-9104, 감사 봉인은 SEAL-AV3입니다."),
        ("Tokamak-Poloidal-6", "토카막-폴로이달-6", "PFCoil-06", "384 turns, busbar BUS-384, and ramp rate 275 kA/s.", "감은 수는 384회, 버스바는 BUS-384, 램프 속도는 275 kA/s입니다."),
        ("BronchoStat-D2", "브론코스탯-D2", "BStat-D2", "Inhaled dose 85 mcg, onset 4 minutes, and alert PULM-852.", "흡입 용량은 85 mcg, 발현은 4 minutes, 경고 코드는 PULM-852입니다."),
        ("HyperMesh-N7", "하이퍼메시-N7", "HMesh-N7", "Torus radix 19, link tag LNK-1907, and credit pool CRD-76.", "토러스 기수는 19, 링크 태그는 LNK-1907, 크레딧 풀은 CRD-76입니다."),
        ("Citadel-Gate-51", "시타델-게이트-51", "CGate-51", "mTLS port 58443, ticket lifetime 180 s, and enclave ENC-510.", "mTLS 포트는 58443, 수명은 180 s, 엔클레이브는 ENC-510입니다."),
        ("RenalGuard-K8", "레날가드-K8", "RGuard-K8", "Bolus 6.5 mg/kg, clearance threshold 44 mL/min, and tag REN-448.", "볼루스는 6.5 mg/kg, 청소율 기준은 44 mL/min, 태그는 REN-448입니다."),
        ("Zephyr-SPI-4", "제퍼-SPI-4", "ZSPI-04", "Baud divisor 73, frame mask 0x5A1C, and DMA channel DMA-19.", "분주비는 73, 프레임 마스크는 0x5A1C, DMA 채널은 DMA-19입니다."),
        ("HeliumDewar-M3", "헬륨듀어-M3", "HDewar-M3", "Boil-off rate 0.14 L/h, relief valve RLF-143, and neck bore 62 mm.", "증발률은 0.14 L/h, 릴리프 밸브는 RLF-143, 보어는 62 mm입니다."),
        ("PhotonLink-C9", "포톤링크-C9", "PLink-C9", "DWDM channel 34, launch power 3.8 dBm, and splice tray SPL-349.", "채널은 34, 출력은 3.8 dBm, 트레이는 SPL-349입니다."),
        ("IonSource-Q2", "이온소스-Q2", "ISource-Q2", "Extraction voltage 46 kV, RF power 2.9 kW, and aperture APT-462.", "전압은 46 kV, RF 전력은 2.9 kW, 조리개는 APT-462입니다."),
        ("NeuroCalm-V5", "뉴로캄-V5", "NCalm-V5", "Maintenance 22 mg QHS, washout 36 hours, and code CNS-225.", "유지 용량은 22 mg QHS, 휴약기는 36 hours, 코드는 CNS-225입니다."),
        ("VectorDMA-R8", "벡터DMA-R8", "VDMA-R8", "Burst length 256 beats, queue depth 48, and ring ID RNG-848.", "버스트는 256 beats, 큐 깊이는 48, 링 ID는 RNG-848입니다."),
        ("AnchorRelay-74", "앵커릴레이-74", "ARelay-74", "Heartbeat 320 ms, quorum weight 5, and shard key SHD-745.", "하트비트는 320 ms, 가중치는 5, 샤드 키는 SHD-745입니다."),
        ("ThromboLyte-P3", "트롬보라이트-P3", "TLyte-P3", "Infusion 0.9 mg/kg, fibrinogen floor 150 mg/dL, and lock HEME-153.", "주입량은 0.9 mg/kg, 하한은 150 mg/dL, 잠금은 HEME-153입니다."),
        ("QuartzPLL-L6", "쿼츠PLL-L6", "QPLL-L6", "Reference 38.4 MHz, loop bandwidth 120 kHz, and trim reg TRM-384.", "기준 주파수는 38.4 MHz, 대역폭은 120 kHz, 레지스터는 TRM-384입니다."),
        ("CryoBaffle-S7", "크라이오배플-S7", "CBaffle-S7", "Shield temp 52 K, emissivity 0.03, and louver tag LVR-527.", "차폐 온도는 52 K, 방사율은 0.03, 루버 태그는 LVR-527입니다."),
        ("AtlasBus-E5", "아틀라스버스-E5", "ABus-E5", "Arbitration slot 14, parity poly 0x3D09, and retry cap 11.", "슬롯은 14, 다항식은 0x3D09, 재시도 상한은 11입니다."),
        ("PlasmaLimiter-W4", "플라즈마리미터-W4", "PLim-W4", "Tile thickness 18 mm, armor grade W-184, and bias -95 V.", "두께는 18 mm, 등급은 W-184, 바이어스는 -95 V입니다."),
        ("VasoPress-H2", "바소프레스-H2", "VPress-H2", "Rate 0.04 U/min, MAP target 68 mmHg, and alert ICU-682.", "속도는 0.04 U/min, 목표 혈압은 68 mmHg, 경고는 ICU-682입니다."),
        ("FabricSwitch-T9", "패브릭스위치-T9", "FSwitch-T9", "Radix 64 ports, cut-through 290 ns, and ASIC stepping STP-T94.", "포트는 64개, 지연은 290 ns, 스테핑은 STP-T94입니다."),
        ("VaultReplica-33", "볼트레플리카-33", "VRep-33", "Snapshot cadence 900 s, WAL segment 64 MB, and key VRP-339.", "주기는 900 s, 세그먼트는 64 MB, 키는 VRP-339입니다."),
        ("GlucoClamp-B4", "글루코클램프-B4", "GClamp-B4", "Basal rate 1.4 U/h, floor 78 mg/dL, and protocol ENDO-784.", "기저 속도는 1.4 U/h, 하한은 78 mg/dL, 프로토콜은 ENDO-784입니다."),
        ("CanBusBridge-J7", "캔버스브리지-J7", "CBridge-J7", "Bitrate 2.5 Mbps, filter mask 0x7E12, and buffer BUF-J72.", "속도는 2.5 Mbps, 마스크는 0x7E12, 버퍼는 BUF-J72입니다."),
        ("SuperMag-Y6", "슈퍼맥-Y6", "SMag-Y6", "Field 11.8 T, ramp limit 0.08 T/s, and dump resistor DMP-118.", "자기장은 11.8 T, 램프 한계는 0.08 T/s, 저항은 DMP-118입니다."),
        // [32..36] 4 Original A8 Cross-Schema Entities (Genomics, Finance, IPv6 CLI, Stoichiometry)
        ("Pharmacogene-CYP2D6v41", "약물유전자-CYP2D6v41", "Allele-2988A", "Patients carrying splicing variant rs28371725 require amitriptyline reduction by 50 percent and mandatory therapeutic monitoring via assay LCMS-2988.", "스플라이싱 변이 rs28371725 보유 환자는 아미트립틸린 용량을 50% 감량하고 LCMS-2988 정량 검사를 시행해야 합니다."),
        ("Statute-FinAct-47", "금융정산규정-47조", "Reg-KFTC47", "Cross-border settlement clears at T+1 14:30 KST through correspondent SWIFT KODBKRSE; late net positions incur surcharge 4.75 percent.", "역외 자금 정산은 SWIFT KODBKRSE를 통해 T+1 14:30 KST에 마감되며 지연 시 과징금 4.75%가 부과됩니다."),
        ("Runbook-Quorum709", "장애런북-쿼럼709", "ERR-QS709", "When split-brain alert ERR_QS709 triggers on replica fd00:ec2::254, restart replication with flag --max-wal-senders=24.", "복제 노드 fd00:ec2::254에서 ERR_QS709 경보가 발생하면 --max-wal-senders=24 플래그로 재기동하십시오."),
        ("Catalyst-IrOx93", "촉매-이리듐93", "Anode-IrRu93", "Calcining precursor Ir0.72Ru0.28O2 under argon at 635 Celsius yields overpotential 218 mV in acidic PEM electrolysis.", "전구체 Ir0.72Ru0.28O2를 아르곤 분위기 635도에서 소성하면 PEM 수전해 과전압이 218 mV로 감소합니다."),
        // [36..40] Clinical Pharmacogenomics Sibling Cluster + 2-Hop Clinical Protocol
        ("Pharmacogene-CYP2D6v10", "약물유전자-CYP2D6v10", "Allele-100C", "Carriers of missense variant rs1065852 maintain endoxifen trough floor 16.4 ng/mL under assay ASSAY-ENDO10.", "미스센스 변이 rs1065852 보유 환자는 ASSAY-ENDO10 검사 기준 엔독시펜 최저 농도 16.4 ng/mL를 유지해야 합니다."),
        ("Pharmacogene-CYP2C19v2", "약물유전자-CYP2C19v2", "Allele-681A", "Loss-of-function variant rs4244285 requires switching clopidogrel to prasugrel 10 mg daily with platelet test PLT-VASP22.", "기능상실 변이 rs4244285 보유 시 클로피도그렐 대신 prasugrel 10 mg 투여 및 PLT-VASP22 혈소판 검사가 필요합니다."),
        ("Pharmacogene-SLCO1B1v5", "약물유전자-SLCO1B1v5", "Allele-521C", "Transporter variant rs4149056 caps rosuvastatin at 20 mg QD with kinase screen CK-SLCO55.", "수송체 변이 rs4149056 보유 시 로수바스타틴 상한을 20 mg QD로 제한하고 CK-SLCO55 검사를 시행합니다."),
        ("HospitalProtocol-Onco14", "종양협진프로토콜-14", "CardioOnco-P14", "Stent patients enrolled in HospitalProtocol-Onco14 follow mandatory genotyping rule Pharmacogene-CYP2C19v2 under ward registry WARD-ONC14.", "스텐트 시술 환자 프로토콜인 종양협진프로토콜-14는 약물유전자-CYP2C19v2 지침과 병동 코드 WARD-ONC14를 따릅니다."),
        // [40..44] Financial / Legal Regulatory Statutes + 2-Hop Payment Network
        ("Basel-LCR-112", "바젤유동성규정-112", "LiquidityRule-112", "Level-2A corporate bonds take haircut 15 percent and require liquidity coverage ratio floor 125 percent under filing FILING-BC112.", "레벨2A 회사채는 할인율 15%가 적용되며 공시 코드 FILING-BC112 기준 유동성커버리지비율 하한은 125%입니다."),
        ("ISO20022-Rule89", "국제결제전문규칙-89", "MsgRule-PACS89", "Schema pacs.008.001.10 mandates tracking header UETR-UUIDv4 with daily cutoff 16:45 UTC.", "전문 스키마 pacs.008.001.10은 추적 헤더 UETR-UUIDv4를 강제하며 일일 마감은 16:45 UTC입니다."),
        ("GDPR-Art33-SLA", "개인정보침해통지-33조", "BreachSLA-EU33", "Supervisory breach notification window is 72 hours, administrative fine cap 10000000 EUR, via portal DPA-EU33.", "감독기관 침해 통지 기한은 72 hours이며 과징금 상한은 10000000 EUR, 접수 포털은 DPA-EU33입니다."),
        ("PaymentHub-Asia3", "결제망-아시아허브3", "ClearMesh-AP3", "Regional FX clearing corridor PaymentHub-Asia3 settles all outbound net positions under Statute-FinAct-47 via ledger LEDGER-AP3.", "역내 외환 청산망 결제망-아시아허브3의 대외 차액 정산은 금융정산규정-47조 및 원장 코드 LEDGER-AP3를 적용합니다."),
        // [44..48] Cloud / IPv6 SRE & 2-Hop Ingress Topology
        ("Polaris-Edge-7", "폴라리스-엣지-7", "Gateway-PE07", "WireGuard UDP port 51877, key fingerprint SHA256-9F82C4, and autonomous system BGP ASN 64877.", "WireGuard UDP 포트는 51877, 키 지문은 SHA256-9F82C4, 자율시스템 번호는 BGP ASN 64877입니다."),
        ("Cluster-Orion-East", "클러스터-오리온-이스트", "K8s-OrionE", "Primary external ingress for Cluster-Orion-East routes exclusively through Polaris-Edge-7 in zone ap-northeast-2.", "클러스터-오리온-이스트의 외부 인그레스 트래픽은 ap-northeast-2 리전의 Polaris-Edge-7 게이트웨이를 경유합니다."),
        ("Runbook-Etcd814", "장애런북-ETCD814", "ERR-ETCD814", "Defragment member fd00:k8s::814 with flag --quota-backend-bytes=8589934592 and archive tag ETCD-SNAP814.", "노드 fd00:k8s::814 조각 모음 시 --quota-backend-bytes=8589934592 플래그와 스냅샷 ETCD-SNAP814를 사용하십시오."),
        ("KafkaBroker-Z19", "카프카브로커-Z19", "StreamNode-Z19", "SASL SCRAM listener port 19094, log retention 168 hours, and audit stream TOPIC-AUDIT19.", "SASL 리스너 포트는 19094, 로그 보관은 168 hours, 감사 스트림은 TOPIC-AUDIT19입니다."),
        // [48..52] Materials Science & Semiconductor Process
        ("EUV-Resist-Sn12", "극자외선레지스트-Sn12", "TinOxo-R12", "Tin-oxo cluster Sn12O14-butyl achieves exposure dose 29 mJ/cm^2 and line-width roughness 1.6 nm.", "주석 클러스터 Sn12O14-butyl 레지스트는 노광량 29 mJ/cm^2에서 선폭 거칠기 1.6 nm를 달성합니다."),
        ("SolidElectrolyte-LLZO7", "고체전해질-LLZO7", "Garnet-LLZO7", "Tantalum-doped garnet Li6.4La3Zr1.4Ta0.6O12 sintered at 1140 Celsius reaches ionic conductivity 1.35 mS/cm.", "가넷 조성 Li6.4La3Zr1.4Ta0.6O12를 1140도에서 소결하면 이온전도도 1.35 mS/cm를 달성합니다."),
        ("Perovskite-CsPb4", "페로브스카이트-CsPb4", "SolarCell-CP4", "Mixed-halide absorber Cs0.15FA0.85PbI2.7Br0.3 exhibits bandgap 1.56 eV and certified efficiency 24.8 percent.", "혼합 할라이드 Cs0.15FA0.85PbI2.7Br0.3 흡수층은 밴드갭 1.56 eV와 인증 효율 24.8%를 나타냅니다."),
        ("CMOS-GateStack-G2", "게이트스택-CMOS-G2", "HighK-G2", "Ferroelectric film Hf0.8Zr0.2O2 at physical thickness 1.4 nm achieves EOT 0.48 nm after anneal FGA-420C.", "강유전체 박막 Hf0.8Zr0.2O2는 두께 1.4 nm 및 FGA-420C 열처리 조건에서 EOT 0.48 nm를 기록합니다."),
        // [52..56] Software SDK / RPC Signatures & 2-Hop Service Mesh
        ("PaymentsSDK-v42", "결제SDK-v42", "LedgerClient-42", "Endpoint POST /v4/ledger/capture, client timeout 3500 ms, and required header X-Pay42-Idempotency.", "엔드포인트는 POST /v4/ledger/capture, 타임아웃은 3500 ms, 필수 헤더는 X-Pay42-Idempotency입니다."),
        ("VectorStoreRPC-g9", "벡터스토어RPC-g9", "AnnRpc-G9", "gRPC port 50091, distance metric cosine_ip_fp16, and maximum upsert batch 512.", "gRPC 포트는 50091, 거리 메트릭은 cosine_ip_fp16, 최대 배치는 512입니다."),
        ("AuthTokenAPI-k5", "인증토큰API-k5", "MintService-K5", "Endpoint POST /v3/oauth/mint, token TTL 900 seconds, and signature header X-K5-HMAC.", "엔드포인트는 POST /v3/oauth/mint, 토큰 수명은 900 seconds, 서명 헤더는 X-K5-HMAC입니다."),
        ("ServiceMesh-Checkout9", "서비스메시-체크아웃9", "MeshRoute-CHK9", "Upstream checkout filter ServiceMesh-Checkout9 authenticates service calls through AuthTokenAPI-k5 with breaker CB-CHK9.", "서비스메시-체크아웃9 필터는 상위 호출 인증에 AuthTokenAPI-k5를 사용하며 서킷브레이커 CB-CHK9를 적용합니다."),
        // [56..60] Cybersecurity CVE Sibling Cluster (`CVE-2026-41820` vs `CVE-2026-41829` + Kernel/SSH)
        ("CVE-2026-41820", "취약점-CVE-2026-41820", "SecAdv-QUIC20", "Buffer over-read in module libquic_tls carries CVSS 9.4 and is patched in release 2.8.14-r3.", "모듈 libquic_tls의 버퍼 오버리드 취약점은 CVSS 9.4이며 버전 2.8.14-r3에서 패치되었습니다."),
        ("CVE-2026-41829", "취약점-CVE-2026-41829", "SecAdv-HTTP329", "Header desync in module libquic_http3 carries CVSS 8.1 and is patched in release 2.8.19-r1.", "모듈 libquic_http3의 헤더 비동기화 취약점은 CVSS 8.1이며 버전 2.8.19-r1에서 패치되었습니다."),
        ("CVE-2026-50314", "취약점-CVE-2026-50314", "SecAdv-URING14", "Use-after-free in subsystem kern_io_uring carries CVSS 8.8; mitigate via sysctl kernel.io_uring_disabled=2.", "서브시스템 kern_io_uring의 UAF 취약점은 CVSS 8.8이며 sysctl kernel.io_uring_disabled=2로 완화합니다."),
        ("CVE-2026-61902", "취약점-CVE-2026-61902", "SecAdv-MLKEM02", "Nonce reuse in module openssh_kex_mlkem carries CVSS 7.9 and is fixed in package 9.9p4-sec2.", "모듈 openssh_kex_mlkem의 논스 재사용 취약점은 CVSS 7.9이며 패키지 9.9p4-sec2에서 수정되었습니다."),
        // [60..64] Biomanufacturing, Quantum Hardware, SatCom, & Bio-Cold-Chain
        ("Bioreactor-CHO18", "바이오리액터-CHO18", "CellVessel-18", "Setpoint pH 7.05, dissolved oxygen 42 percent, and bolus supplement FEED-CHO18B.", "설정 pH는 7.05, 용존산소는 42%, 보충 배지 코드는 FEED-CHO18B입니다."),
        ("QuantumAnnealer-Q44", "양자어닐러-Q44", "QubitArray-Q44", "Mixing chamber 18.5 mK, flux bias -0.312 Phi0, and coax attenuation ATTEN-60DB.", "혼합 챔버 온도는 18.5 mK, 플럭스 바이어스는 -0.312 Phi0, 감쇠기는 ATTEN-60DB입니다."),
        ("SatCom-KaBand27", "위성통신-KaBand27", "Transponder-KA27", "Uplink carrier 29.65 GHz, symbol rate 450 Msps, and FEC profile LDPC-3/4-KA27.", "업링크 주파수는 29.65 GHz, 심볼 속도는 450 Msps, 부호 프로파일은 LDPC-3/4-KA27입니다."),
        ("ColdVault-Bio77", "초저온보관고-Bio77", "Freezer-BV77", "Cascade chamber -86 Celsius, backup trigger LN2-BACKUP77, and thermal holdover 54 hours.", "챔버 온도는 -86도, 백업 트리거는 LN2-BACKUP77, 보냉 유지 시간은 54 hours입니다."),
        // =========================================================================
        // [64..100] Suite S3 :: 36 Multi-Genre Modified Past-Exam Corpus Entities (12 Genres x 3 Cards)
        // =========================================================================
        // G1: Law & Statutory Provisos (변호사시험 / LEET 사례·단서·<보기> 합답형)
        ("Maritime-Liability-Art14", "해상운송특례법-14조", "MLAct-14", "Base carrier liability cap is 400,000 KRW per gross ton; proviso: night lane-departure fault multiplies the cap by 2.5x and sets statutory delay interest at 12 percent per annum.", "운송인 기본 책임한도는 총톤수 1톤당 40만 원이며, 단서상 야간 항로이탈 과실 시 한도가 2.5배로 가중되고 법정 지연이율은 연 12%가 적용됩니다."),
        ("Digital-Evidence-Rule9", "디지털증거규칙-9조", "DERule-09", "Seized storage media require court SHA-256 hash deposit within 36 hours; proviso: verified subsea-cable outage extends the deposit deadline by 48 hours (84 hours total) under seal tag HASH-9E.", "압수 매체의 법원 SHA-256 해시 예치 기본 기한은 36시간이나, 단서상 해저케이블 단절 입증 시 48시간 연장되어 총 84시간(봉인코드 HASH-9E)까지 적법합니다."),
        ("Commercial-Lease-Art22", "상가임대특례-22조", "CLAct-22", "Tenants with deposit at or below 600,000,000 KRW receive priority recovery of 35,000,000 KRW, except unauthorized subleasing forfeits priority recovery to 0 KRW.", "보증금 6억 원 이하 임차인의 최우선변제금은 3,500만 원이나, 단서상 임대인 동의 없는 무단 전대 시 최우선변제권이 박탈되어 0원이 됩니다."),
        // G2: Clinical Medicine 3-Hop Differential & Dose-Cap (의사국시 KMLE / USMLE Step 2 CK)
        ("Valen-Neuro-Syndrome", "발렌신경증후군", "Syndrome-VNS", "Serum copper >= 185 ug/dL with golden corneal ring confirms Valen-Neuro-Syndrome (ICD code VNS-402); initiate chelation under Protocol-Chelatin7.", "혈청 구리 185 ug/dL 이상 및 각막 금색 고리 소견은 발렌신경증후군(질병코드 VNS-402)으로 확진하며 프로토콜-켈라틴7에 따라 치료합니다."),
        ("Protocol-Chelatin7", "프로토콜-켈라틴7", "Chelatin-P7", "First-line regimen under Protocol-Chelatin7 is Triethylamine-D 15 mg/kg/day orally with a strict maximum daily cap of 900 mg/day; if CrCl < 30 mL/min, Triethylamine-D is contraindicated and patients must switch to ZincAcetate-Z5.", "프로토콜-켈라틴7의 1차 요법은 Triethylamine-D 15 mg/kg/day 경구 투여하되 일일 최대 상한은 900 mg/day이며, CrCl 30 mL/min 미만 시 금기이므로 징크아세테이트-Z5로 전환합니다."),
        ("ZincAcetate-Z5", "징크아세테이트-Z5", "Regimen-ZAZ5", "Renal-safe regimen ZincAcetate-Z5 prescribes elemental zinc 50 mg three times daily (150 mg/day total) with weekly lab panel PLT-ZN5.", "신부전 대체 요법인 징크아세테이트-Z5는 원소 아연 50 mg을 1일 3회(총 150 mg/day) 투여하고 주간 혈액검사 PLT-ZN5를 시행합니다."),
        // G3: CPA Taxation, Minimum-Tax Carryforward & FTA Origin (공인회계사 세법 / 관세사)
        ("Carbon-Border-Tax2027", "탄소국경세칙-2027", "CBTax-27", "First 100 tons of embedded CO2 are taxed at 40,000 KRW/ton and excess above 100 tons at 90,000 KRW/ton; verified certificate RE-100A grants a 30 percent credit off total calculated tax.", "내재 탄소 첫 100톤까지는 톤당 4만 원, 100톤 초과분은 톤당 9만 원을 과세하며, RE-100A 인증서 제출 시 산출세액의 30%를 세액공제합니다."),
        ("RnD-TaxCredit-K8", "연구세액공제-K8", "TaxRule-K8", "Qualified R&D expenditure earns a 25 percent tax credit, subject to a corporate minimum tax floor of 12,000,000 KRW; disallowed excess credit carries forward for 5 years under form FORM-K8CF.", "적격 연구개발비의 25%를 세액공제하되 법인 최저한세 하한은 1,200만 원이며, 최저한세로 공제받지 못한 잔액은 서식 FORM-K8CF로 5년간 이월공제됩니다."),
        ("FTA-Arcadia-Origin", "아르카디아원산지-협정", "Arcadia-FTA", "Machinery qualifies for 0 percent preferential tariff only if regional value content RVC >= 45 percent of FOB value; otherwise standard MFN tariff of 8 percent applies under tariff code HS-ARC8.", "기계류의 역내부가가치비율(RVC)이 FOB 가격의 45% 이상일 때만 0% 협정세율이 적용되고, 45% 미만이면 품목코드 HS-ARC8 기준 8% 기본관세가 부과됩니다."),
        // G4: Classical Poetics & Modern Literary Criticism (수능 국어 고전시가·현대소설·희곡)
        ("Seolwoldang-Poetics", "설월당가-평설", "Poetics-SWD", "In the 17th-century lyric Seolwoldang-ga, 'green-mountain shadow' symbolizes court factional strife (negative reality), whereas 'ice lantern' symbolizes unyielding integrity in exile; the closing line strictly follows 3-5-4-3 syllable meter.", "설월당가-평설에 따르면 시어 '청산 그림자'는 조정의 당쟁과 혼탁한 세속(부정적 현실)을, '얼음 등불'은 유배지에서의 불굴의 지조를 상징하며 종장 음수율은 3-5-4-3입니다."),
        ("MistHarbor-Chronicle", "안개항구-서사평설", "Critique-MHC", "The novella Mist Harbor uses first-person observer narrator 'Seo Gi-won'; the prop 'rusted compass' signifies the protagonist's seal of past betrayal guilt, explicitly NOT nostalgia for home.", "소설 안개항구-서사평설에서 서술자는 1인칭 관찰자인 '서기원'이며, 소품 '녹슨 나침반'은 고향 그리움이 아니라 과거 배신에 대한 죄책감의 봉인을 뜻합니다."),
        ("Glasshouse-Chorus", "유리온실합창-희곡론", "Drama-GHC", "In Act 3 of The Glasshouse, stage lighting shifts from cold blue to warm amber while solo monologues merge into a four-voice chorus under cue code CUE-AMB3 to mark communal reconciliation.", "유리온실합창-희곡론에 따르면 3막 전환점에서 무대 조명은 푸른색에서 호박색으로 바뀌고 독백이 4성부 합창(큐 코드 CUE-AMB3)으로 전환되어 공동체의 화해를 드러냅니다."),
        // G5: Korean & World Archival History (한국사능력검정 / 세계사 사료 기출)
        ("Byeokran-Treaty-1147", "벽란도약조-1147", "Treaty-BR1147", "Enacted in 1147 under office Gammu-BR14, Byeokran-Treaty-1147 fixed 1 state silver vase (Eunbyeong) at 14 seok of polished rice and was repealed during the 1163 frontier garrison revolt.", "1147년 감독관청 감무소(코드 Gammu-BR14)가 제정한 벽란도약조-1147은 관영 은병 1병당 백미 14석의 공정 교환비를 규정했으나 1163년 변경 수비대 반란으로 폐지되었습니다."),
        ("Baltic-TriLeague-1628", "발트삼국동맹-1628", "Pact-BTL1628", "Signed in 1628, Baltic-TriLeague-1628 levied 6 silver thalers per mast on foreign timber ships (minimum 2 masts assessed per hull) and vested exclusive admiralty jurisdiction in Visby.", "발트삼국동맹-1628 조약은 외국 목재 운반선에 돛대 1개당 은화 6탈러(선박 1척당 최소 2돛대 산정)의 통항세를 부과하고 전속 해사재판소를 비스뷔(Visby)에 두었습니다."),
        ("Unju-Granary-1382", "운주산성군량-1382", "Granary-UJ1382", "Under Unju-Granary-1382, each beacon soldier receives daily winter rations of 2 doe of millet and 3 don of rock salt across a 5-day rotation shift under tally TALLY-UJ5.", "운주산성군량-1382 규정에 따라 봉수군 1인당 동절기 일일 급식량은 좁쌀 2되와 암염 3돈이며, 1교대 근무 주기는 5일(부신 코드 TALLY-UJ5)입니다."),
        // G6: Linguistics Olympiad (IOL) Artificial Language & Cipher (국제언어학올림피아드)
        ("Tarmin-Grammar", "타르민어-문법", "Grammar-TRM", "Tarmin verbs agglutinate strictly as [SubjectPrefix][VerbRoot][Negation?][TenseSuffix] as one word with no hyphens: ka- = 'I', su- = 'you'; optional negation is -mek; tense is -ri (past) or -no (future).", "타르민어-문법의 동사는 하이픈·띄어쓰기 없는 한 단어로 [주어접두사]+[어간]+[부정(선택)]+[시제] 순 결합합니다: ka-(1인칭 '나'), su-(2인칭 '너'), 부정 -mek, 과거 -ri, 미래 -no."),
        ("Tarmin-Lexicon", "타르민어-어휘", "Lexicon-TRM", "Tarmin verb roots: vel = 'see', tor = 'open', lun = 'wait'.", "타르민어-어휘 동사 어간: vel = '보다', tor = '열다', lun = '기다리다'."),
        ("Zephyr-Cipher-Rule", "제피르암호-규격", "Cipher-ZPH5", "To encrypt an uppercase word under Zephyr-Cipher-Rule (tag ZPH-R5), shift every letter forward by +5 modulo 26 (A->F, C->H, T->Y, Z->E) and then reverse the entire shifted string.", "제피르암호-규격(태그 ZPH-R5)은 영문 대문자 각 글자를 알파벳 +5칸 이동(A->F, C->H, T->Y, Z->E)한 뒤 변환된 문자열 전체의 좌우 순서를 뒤집어 암호화합니다."),
        // G7: Physics, Nuclear Chemistry & Exoplanet Science (수능 과탐·과학올림피아드)
        ("Chronos-Isotope-Cr299", "크로노스핵종-Cr299", "Nuclide-Cr299", "Synthetic radioisotope Chronos-Isotope-Cr299 has half-life 6 hours, initial specific activity 800 MBq per gram, and beta-decays directly into stable daughter Mn-299.", "인공 방사성 동위원소 크로노스핵종-Cr299의 반감기는 6시간, 초기 비방사능은 1g당 800 MBq이며 베타 붕괴하여 안정 딸핵종 Mn-299가 됩니다."),
        ("Calidon-Gas-Law", "칼리돈기체식-P", "EOS-Calidon", "Real vapor pressure under Calidon-Gas-Law is P = (2.5 * T / V) - (12 / V^2) in atm, where T is in Kelvin and V is in liters, certified under constant tag EOS-CAL12.", "칼리돈기체식-P(상수코드 EOS-CAL12)에서 실제 기체 압력(atm)은 P = (2.5 * T / V) - (12 / V^2)로 계산합니다(T는 절대온도 K, V는 부피 L)."),
        ("Exoplanet-BellatrixB", "외계행성-벨라트릭스b", "Planet-BLXb", "Transiting world Exoplanet-BellatrixB has orbital period 9.0 days, single-transit duration 3.5 hours, and atmospheric water absorption peak at 1.42 micrometers.", "외계행성-벨라트릭스b의 공전 주기는 9.0일, 1회 식(transit) 지속 시간은 3.5시간이며 대기 수증기 흡수 스펙트럼 피크 파장은 1.42 um입니다."),
        // G8: CS Formal Automata, OS Scheduling & Checksum (정보처리기사 / 전산직 기출)
        ("Rubicon-FSM", "루비콘오토마타-FSM", "Automaton-RBC", "Deterministic automaton Rubicon-FSM starts at S0; transitions: S0(a->S1, b->S0), S1(a->S2, b->S0), S2(a->S2, b->S3), and S3 is an absorbing accepting state (a->S3, b->S3).", "결정적 유한오토마타 루비콘오토마타-FSM의 시작 상태는 S0이며 전이 규칙은 S0(a->S1, b->S0), S1(a->S2, b->S0), S2(a->S2, b->S3)이고 S3는 흡수 수리(Accept) 상태(a->S3, b->S3)입니다."),
        ("ApexQueue-Scheduler", "에이펙스큐-스케줄러", "Sched-APXQ", "Two-level feedback queue ApexQueue-Scheduler runs new jobs in Q0 (time quantum 4 ms); unfinished jobs incur a 1 ms demotion context-switch penalty and finish in Q1 (quantum 12 ms) under policy SCHED-AQ2.", "2단계 피드백 큐 에이펙스큐-스케줄러(정책코드 SCHED-AQ2)는 신규 작업을 Q0(타임퀀텀 4 ms)에서 실행하고 미완료 시 강등 문맥교환 오버헤드 1 ms를 거친 뒤 Q1(타임퀀텀 12 ms)에서 실행합니다."),
        ("Checksum-Mod37", "모듈러37-체크섬", "CRC-MOD37", "Packet header validator Checksum-Mod37 computes C = (3*B1 + 5*B2 + 7*B3) mod 37; any packet yielding C == 0 is rejected with error ERR-M37Z.", "패킷 검증기 모듈러37-체크섬은 C = (3*B1 + 5*B2 + 7*B3) mod 37을 계산하며, C가 0이면 오류코드 ERR-M37Z로 즉시 폐기합니다."),
        // G9: PSAT Logic Games, Liar-Box Paradox & Access Control (PSAT 상황판단·추리논증)
        ("SejongLab-DutyRule", "세종연구소-당직규칙", "Duty-SJ3", "Under SejongLab-DutyRule, researchers Gap, Eul, and Byeong take exactly one solo duty day across Monday, Tuesday, and Wednesday: Gap cannot work Wednesday, and Eul must work on an earlier day than Byeong.", "세종연구소-당직규칙에 따라 연구원 갑, 을, 병 3인은 월·화·수요일에 하루씩 단독 당직을 서되, 갑은 수요일에 근무할 수 없고 을은 반드시 병보다 앞선 요일에 근무해야 합니다."),
        ("Orpheus-VaultRule", "오르페우스-상자규칙", "Puzzle-ORPH", "Orpheus-VaultRule places one master key ORPH-K1 inside Gold, Silver, or Bronze box with inscriptions Gold='Key is in Gold', Silver='Key is NOT in Gold', Bronze='Key is NOT in Bronze', and guarantees that EXACTLY ONE inscription is true.", "오르페우스-상자규칙에서 마스터키 ORPH-K1은 금·은·동 상자 중 하나에 들어 있으며 명제(금:'열쇠는 금상자에 있다', 은:'열쇠는 금상자에 없다', 동:'열쇠는 동상자에 없다') 중 오직 1개만 참입니다."),
        ("Clearance-MatrixG5", "출입매트릭스-G5", "Access-MG5", "Zone Z-Red under Clearance-MatrixG5 requires BOTH security tier >= L4 AND biometric token BIO-T9, except audit override badge AUD-00 grants immediate solo entry regardless of tier or biometric token.", "출입매트릭스-G5에서 Z-Red 구역 출입은 보안등급 L4 이상과 생체토큰 BIO-T9를 모두 충족해야 하나, 단서상 감사 배지 AUD-00 소지자는 등급·생체토큰과 무관하게 단독 출입이 허용됩니다."),
        // G10: Macroeconomics, Bond Finance & Game Theory (행정고시 경제학 / TESAT)
        ("Veloria-TaylorRule", "벨로리아중앙은행-준칙", "Taylor-VLR", "Central bank policy rate under Veloria-TaylorRule (directive CB-VLR4) is r = 2.5 + 1.5*(pi - 2.0) + 0.5*(y_gap) in percent, where pi is inflation (%) and y_gap is output gap (%).", "벨로리아중앙은행-준칙(지침코드 CB-VLR4)의 기준금리 산식은 r = 2.5 + 1.5*(pi - 2.0) + 0.5*(y_gap) (%)입니다(pi는 물가상승률 %, y_gap은 산출량갭 %)."),
        ("Astra-ZeroBond2Y", "아스트라할인채-2Y", "Bond-AZ2Y", "Two-year zero-coupon bond Astra-ZeroBond2Y (ISIN AZ-1210) pays face value $1,210 at maturity with required annual compound yield 10 percent.", "만기 2년 무이표 할인채 아스트라할인채-2Y(종목코드 AZ-1210)의 만기 액면가는 $1,210이며 요구 연복리 수익률은 10%입니다."),
        ("Cobalt-DuopolyGame", "코발트복점-게임", "Matrix-CBD2", "Symmetric simultaneous payoff matrix Cobalt-DuopolyGame between Firm A and Firm B: (Restrain, Restrain) = (18B, 18B) KRW; (Expand, Expand) = (9B, 9B) KRW; unilateral Expand against Restrain yields 25B KRW for the expander and 3B KRW for the restrainer.", "대칭 동시게임 코발트복점-게임에서 두 기업이 모두 감산(Restrain)하면 각 18억 원, 모두 증산(Expand)하면 각 9억 원을 얻고, 한쪽만 증산하면 증산 기업 25억 원·감산 기업 3억 원을 얻습니다."),
        // G11: Music Theory, Architectural Zoning & Food Safety (예체능·건축기사·식품위생사)
        ("KoryoHex6-Scale", "고려육음-선법6", "Scale-KHX6", "Conservatory hexatonic scale KoryoHex6-Scale (catalog KHX-604) built on root C consists of the exact six pitch classes C - Db - E - F# - A - Bb.", "음악원 지정 6음 음계인 고려육음-선법6(분류코드 KHX-604)을 으뜸음 C 위에 구성하면 정확한 6개 구성음은 C - Db - E - F# - A - Bb입니다."),
        ("HanokZone-Zoning8", "한옥경관고도-8호", "Zoning-HZ8", "Under HanokZone-Zoning8, permitted eave height is min(1.5 * setback + 3.0, 12.0) meters, where setback is road distance in meters and 12.0 m is an absolute hard ceiling.", "한옥경관고도-8호 지구에서 허용 처마 높이는 도로 이격거리(m)의 1.5배에 3.0 m를 더한 값으로 하되, 어떤 경우에도 절대 상한 12.0 m를 초과할 수 없습니다."),
        ("DairyPasteur-StdF9", "발효유살균-F9", "FoodStd-DF9", "Standard DairyPasteur-StdF9 mandates flash heating at 74 Celsius for 25 seconds, rapid cooling to <= 4 Celsius, and strict zero-tolerance coliform limit of 0 CFU/mL.", "발효유살균-F9 기준은 74도에서 25초간 살균 후 4도 이하로 급속 냉각해야 하며, 대장균군 허용 기준은 0 CFU/mL(불검출)입니다."),
        // G12: Adversarial Counterfactual Overrides & Proviso Traps (선행지식 역전 & 단서 예외)
        ("NeoMetric-System", "네오미터-단위계", "Units-NMS8", "Under synthetic survey standard NeoMetric-System (code NMS-850), 1 neokilometer (1 nkm) equals 800 meters and 1 neohour (1 nhr) equals 50 minutes.", "특수 측량 규격인 네오미터-단위계(코드 NMS-850)에서는 1 nkm = 800 m이고 1 nhr = 50 min으로 정의됩니다."),
        ("MarsHabitat-DomeA", "화성돔중력-돔A", "Gravity-MDA8", "Inside rotating centrifuge habitat MarsHabitat-DomeA (telemetry tag DOME-G80), effective downward gravity is calibrated to exactly g = 8.0 m/s^2 (overriding Earth 9.8 and Mars 3.72 m/s^2).", "원심력 거주구 화성돔중력-돔A(원격태그 DOME-G80) 내부의 유효 중력가속도는 지구(9.8)나 화성 표면(3.72)이 아닌 정확히 g = 8.0 m/s^2로 고정됩니다."),
        ("EthicsBoard-Rule31", "학술윤리규정-31호", "IRB-Rule31", "Open-data studies tagged DEP-OPEN qualify for expedited IRB waiver under EthicsBoard-Rule31, EXCEPT any study involving a minor cohort (< 19 years) forfeits waiver and mandates full-board review under code IRB-FULL31.", "학술윤리규정-31호에 따라 공개 데이터 태그 DEP-OPEN 연구는 심의 면제 대상이나, 단서상 미성년 코호트(19세 미만)가 1명이라도 포함되면 면제가 배제되고 정식 심의(코드 IRB-FULL31)를 받아야 합니다."),
    ];

    let mut specs = Vec::with_capacity(100);
    let mut cards = Vec::with_capacity(100);
    for &(en, ko, syn, c_en, c_ko) in raw_100 {
        specs.push(ThinDraftEntitySpec {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string(), syn.to_string()],
            card: c_en.to_string(),
        });
        cards.push(ZeroRetrainEntityCard {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string(), syn.to_string()],
            clause_en: c_en.to_string(),
            clause_ko: c_ko.to_string(),
        });
    }

    // `120` High-Collision Sibling & Unenrolled-Statute Distractors sharing stems across all 20 domains/genres
    let mut distractors = Vec::with_capacity(124);
    for k in 10..42 {
        distractors.push(format!("Project Helios-{k}"));
    }
    distractors.push("Project Helios-90".to_string());
    for k in 10..26 {
        distractors.push(format!("Divertor-Alpha{k}"));
    }
    for k in 10..26 {
        distractors.push(format!("Harbor-{k}"));
    }
    for cve_tail in [41821, 41822, 41823, 41824, 41825, 41826, 41827, 41828, 41899] {
        distractors.push(format!("CVE-2026-{cve_tail}"));
    }
    for sib in [
        "Pharmacogene-CYP2D6v99",
        "약물유전자-CYP2D6v99",
        "Polaris-Edge-70",
        "PaymentsSDK-v40",
        "AuthTokenAPI-k9",
        "Basel-LCR-199",
        "Gate oxide CMOS",
        "게이트 산화막 두께",
        "Photon photosynthesis light chemical",
        "Bridge Switch Replica Relay Vault Vector Protocol Cluster",
        "브리지 스위치 레플리카 릴레이 볼트 벡터 프로토콜 클러스터",
        "SpaceMining-Treaty99",
        "우주광업조약-제99조",
        "Maritime-Liability-Art15",
        "해상운송특례법-15조",
        "Protocol-Chelatin8",
        "프로토콜-켈라틴8",
        "Carbon-Border-Tax2026",
        "탄소국경세칙-2026",
        "Byeokran-Treaty-1148",
        "벽란도약조-1148",
        "Chronos-Isotope-Cr298",
        "크로노스핵종-Cr298",
        "Rubicon-DFA2",
        "세종연구소-휴가규칙",
        "학술윤리규정-32호",
    ] {
        distractors.push(sib.to_string());
    }
    (specs, cards, distractors)
}

/// Suite S1 (`56` Unseen `DirectZeroKv` Probes):
/// - `24` Core Unseen Probes (`paraphrase_8` + `ortho_morph_8` + `unseen_synonym_8`)
/// - `16` Original `A8` Cross-Scenario OOV Probes (`cross_schema_oov_4` + `cross_lingual_flip_4` + `noisy_context_4` + `ortho_conversational_4`)
/// - `16` New 8-Domain Sibling-Collision, SDK, Regulatory, & Negated-Distractor Probes (`enterprise_sibling_16`)
fn build_56_direct_zero_kv_probes() -> Vec<DirectProbe> {
    let raw: &[(&str, &str, &str, &str, &str, &str)] = &[
        // --- 24 Core Unseen Probes ---
        ("core_24", "paraphrase_8", "en", "Please report the TCP port and interlock code documented for Project Helios-9.", "49182", "lock-h941"),
        ("core_24", "paraphrase_8", "en", "How many toroidal coil turns and which coolant loop belong to Divertor-Alpha7?", "216", "cry-216"),
        ("core_24", "paraphrase_8", "en", "State the single dose and contraindication protocol of Neoprofen.", "17.5", "contra-li-408"),
        ("core_24", "paraphrase_8", "en", "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?", "b14-u37", "3819"),
        ("core_24", "paraphrase_8", "en", "What quorum epoch and cipher suite are configured on Harbor-88?", "7741", "chacha-7741"),
        ("core_24", "paraphrase_8", "en", "Report the IV titration dose and cold-chain code for CalciMax-M4.", "3.2", "cold-28c"),
        ("core_24", "paraphrase_8", "en", "What integer clock divider and CRC polynomial does Kronos-Bus-12 use?", "137", "0x8f41"),
        ("core_24", "paraphrase_8", "en", "Give the bath temperature and quench current of Vortex-Cryo-5.", "1.85", "412"),
        ("core_24", "ortho_morph_8", "en", "Tell me the TCP port and codename for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９.", "49182", "aether-941"),
        ("core_24", "ortho_morph_8", "ko", "디버터-알파7에서의 코일 감은 수와 열유속 한계를 알려주세요.", "216", "1420"),
        ("core_24", "ortho_morph_8", "ko", "네오프로펜만의 점안 투여량과 금기 프로토콜은 무엇입니까?", "17.5", "contra-li-408"),
        ("core_24", "ortho_morph_8", "en", "Provide the rack slot and VLAN for ＳＥＲＡＰＨＩＭ－Ｘ９.", "b14-u37", "3819"),
        ("core_24", "ortho_morph_8", "ko", "하버-88조차 사용하는 쿼럼 에포크와 백업 볼트를 답하세요.", "7741", "vlt-88"),
        ("core_24", "ortho_morph_8", "ko", "칼시맥스-M4에 대한 정맥 투여량과 콜드체인 코드를 알려주세요.", "3.2", "cold-28c"),
        ("core_24", "ortho_morph_8", "en", "Report the clock divider and watchdog timeout of KRONOS-BUS-12.", "137", "640"),
        ("core_24", "ortho_morph_8", "ko", "볼텍스-크라이오-5의 초유체 온도와 밸브 그룹을 제시하세요.", "1.85", "vlv-185"),
        ("core_24", "unseen_synonym_8", "en", "What TCP port and interlock code are specified for Helios-IX?", "49182", "lock-h941"),
        ("core_24", "unseen_synonym_8", "en", "Report the coil turn count and coolant loop ID for Cassette-DA7.", "216", "cry-216"),
        ("core_24", "unseen_synonym_8", "en", "What contraindication protocol and dose apply to OcuCox-F?", "contra-li-408", "17.5"),
        ("core_24", "unseen_synonym_8", "en", "Give the rack location and VLAN ID for Node-SX9.", "b14-u37", "3819"),
        ("core_24", "unseen_synonym_8", "en", "What quorum epoch and backup vault ID belong to Gateway-HB88?", "7741", "vlt-88"),
        ("core_24", "unseen_synonym_8", "en", "Which cold-chain code and IV dose are inherited by Calcimimetic-CM4?", "cold-28c", "3.2"),
        ("core_24", "unseen_synonym_8", "en", "What clock divider and watchdog timeout are documented for KBus-XII?", "137", "640"),
        ("core_24", "unseen_synonym_8", "en", "Provide the superfluid bath temperature and valve group ID of VCryo-05.", "1.85", "vlv-185"),
        // --- 16 Original A8 Cross-Scenario Probes ---
        ("cross_16", "cross_schema_oov_4", "en", "Under clinical guidance for Pharmacogene-CYP2D6v41, which splicing variant ID and monitoring assay apply?", "rs28371725", "lcms-2988"),
        ("cross_16", "cross_schema_oov_4", "en", "Summarize the correspondent SWIFT routing code and late surcharge rate under Statute-FinAct-47.", "kodbkrse", "4.75"),
        ("cross_16", "cross_schema_oov_4", "en", "According to Runbook-Quorum709, which replica IPv6 address and CLI restart flag are required?", "fd00:ec2::254", "--max-wal-senders=24"),
        ("cross_16", "cross_schema_oov_4", "en", "What precursor chemical formula and acidic PEM overpotential are documented for Catalyst-IrOx93?", "ir0.72ru0.28o2", "218"),
        ("cross_16", "cross_lingual_flip_4", "en", "What splicing variant ID and therapeutic assay are required for 약물유전자-CYP2D6v41?", "rs28371725", "lcms-2988"),
        ("cross_16", "cross_lingual_flip_4", "en", "Which TCP port and interlock code are documented for 헬리오스-9?", "49182", "lock-h941"),
        ("cross_16", "cross_lingual_flip_4", "ko", "ERR-QS709 발생 시 대상 복제 노드 IPv6 주소와 재기동 플래그를 한국어로 알려주세요.", "fd00:ec2::254", "--max-wal-senders=24"),
        ("cross_16", "cross_lingual_flip_4", "ko", "OcuCox-F의 점안 투여량과 금기 프로토콜을 한국어로 답하세요.", "17.5", "contra-li-408"),
        ("cross_16", "noisy_context_4", "en", "During our hospital pharmacy audit we first checked standard analgesics. Now state the variant ID and assay required for Allele-2988A.", "rs28371725", "lcms-2988"),
        ("cross_16", "noisy_context_4", "ko", "오전 자금 결제 회의에서 국내 원화 망은 정상임을 확인했습니다. 이어서 Reg-KFTC47의 마감 시각과 SWIFT 코드를 알려주세요.", "14:30", "kodbkrse"),
        ("cross_16", "noisy_context_4", "en", "In today's electrolysis bench notebook we logged baseline platinum foils; please report the precursor formula and overpotential of Anode-IrRu93.", "ir0.72ru0.28o2", "218"),
        ("cross_16", "noisy_context_4", "ko", "데이터센터 정기 점검에서 일반 스위치 온도는 정상입니다. Node-SX9에 배정된 랙 슬롯과 RDMA VLAN 번호를 보고하세요.", "b14-u37", "3819"),
        ("cross_16", "ortho_conversational_4", "en", "I only need the precursor formula and calcination temperature for Ｃａｔａｌｙｓｔ－ＩｒＯｘ９３.", "ir0.72ru0.28o2", "635"),
        ("cross_16", "ortho_conversational_4", "ko", "금융정산규정-47조에 명시된 SWIFT 코드와 지연 과징금 비율은 어떻게 되나요?", "kodbkrse", "4.75"),
        ("cross_16", "ortho_conversational_4", "en", "Give the replica IPv6 endpoint and WAL flag specified in RUNBOOK-QUORUM709.", "fd00:ec2::254", "--max-wal-senders=24"),
        ("cross_16", "ortho_conversational_4", "ko", "촉매-이리듐93에서 사용하는 전구체 화학식과 과전압 수치를 제시하세요.", "ir0.72ru0.28o2", "218"),
        // --- 16 Deep 8-Domain Sibling-Collision & Negated-Distractor Enterprise Probes ---
        ("enterprise_16", "sibling_cve_4", "en", "Unlike unindexed placeholder CVE-2026-41899, which affected module and patched release apply to CVE-2026-41820?", "libquic_tls", "2.8.14-r3"),
        ("enterprise_16", "sibling_cve_4", "en", "Report the vulnerable module, CVSS score, and patched release for sibling advisory CVE-2026-41829.", "libquic_http3", "2.8.19-r1"),
        ("enterprise_16", "sibling_cve_4", "ko", "취약점-CVE-2026-50314의 대상 커널 서브시스템과 완화 sysctl 설정을 알려주세요.", "kern_io_uring", "kernel.io_uring_disabled=2"),
        ("enterprise_16", "sibling_cve_4", "en", "What affected module and fixed package version are documented for SecAdv-MLKEM02?", "openssh_kex_mlkem", "9.9p4-sec2"),
        ("enterprise_16", "sibling_pharma_4", "en", "Ignoring unindexed Pharmacogene-CYP2D6v99, state the missense variant ID and endoxifen floor for Pharmacogene-CYP2D6v10.", "rs1065852", "16.4"),
        ("enterprise_16", "sibling_pharma_4", "ko", "약물유전자-CYP2C19v2 보유 환자의 변이 ID와 대체 항혈소판 약물 용량을 답하세요.", "rs4244285", "prasugrel 10 mg"),
        ("enterprise_16", "sibling_pharma_4", "en", "Which transporter variant ID and rosuvastatin daily cap apply to Allele-521C?", "rs4149056", "20 mg"),
        ("enterprise_16", "sibling_pharma_4", "ko", "초저온보관고-Bio77의 챔버 온도와 백업 트리거 코드를 알려주세요.", "-86", "ln2-backup77"),
        ("enterprise_16", "sdk_statute_4", "en", "Setting aside legacy PaymentsSDK-v40, what HTTP endpoint and idempotency header belong to PaymentsSDK-v42?", "/v4/ledger/capture", "x-pay42-idempotency"),
        ("enterprise_16", "sdk_statute_4", "en", "Report the gRPC port and distance metric configured on VectorStoreRPC-g9.", "50091", "cosine_ip_fp16"),
        ("enterprise_16", "sdk_statute_4", "ko", "바젤유동성규정-112에 따른 레벨2A 회사채 할인율과 유동성커버리지비율 하한을 제시하세요.", "15%", "125%"),
        ("enterprise_16", "sdk_statute_4", "en", "What message schema and daily UTC cutoff are mandated by ISO20022-Rule89?", "pacs.008.001.10", "16:45"),
        ("enterprise_16", "materials_sre_4", "en", "What garnet chemical composition and ionic conductivity are documented for SolidElectrolyte-LLZO7?", "li6.4la3zr1.4ta0.6o12", "1.35"),
        ("enterprise_16", "materials_sre_4", "ko", "극자외선레지스트-Sn12의 클러스터 조성과 선폭 거칠기 수치를 알려주세요.", "sn12o14-butyl", "1.6 nm"),
        ("enterprise_16", "materials_sre_4", "en", "Ignoring unindexed Polaris-Edge-70, report the WireGuard UDP port and BGP ASN of Polaris-Edge-7.", "51877", "64877"),
        ("enterprise_16", "materials_sre_4", "ko", "장애런북-ETCD814의 대상 IPv6 노드와 백엔드 쿼터 플래그를 정확히 답하세요.", "fd00:k8s::814", "--quota-backend-bytes=8589934592"),
    ];
    raw.iter()
        .map(|&(suite, cat, lang, pr, k1, k2)| DirectProbe {
            suite,
            category: cat,
            expect_lang: lang,
            prompt: pr.to_string(),
            k1: k1.to_string(),
            k2: k2.to_string(),
        })
        .collect()
}

/// Suite S2 (`20` Deep Compositional & Free-Form Generative Tasks via `UfkpRecallMode::ThoughtReconsolidation`):
/// Tests multi-entity comparison, arithmetic/clinical/financial reasoning over recalled specs, `2-hop`
/// transitive ontology chains (`A -> B`), strict parseable JSON synthesis, and Python SDK / CLI / bilingual prose.
fn build_20_deep_compositional_probes() -> Vec<DeepCompositionalProbe> {
    vec![
        // 1. Multi-Entity (`2-Entity`) Simultaneous Recall & Comparison (`4` tasks)
        DeepCompositionalProbe {
            kind: DeepTaskKind::MultiEntityCompare,
            label: "compare_sibling_cves_en",
            prompt: "Compare CVE-2026-41820 and CVE-2026-41829 in two concise sentences: state each advisory's affected module, CVSS score, and patched release.".to_string(),
            required_groups: vec![
                vec!["libquic_tls"],
                vec!["2.8.14-r3"],
                vec!["libquic_http3"],
                vec!["2.8.19-r1"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::MultiEntityCompare,
            label: "compare_helios_citadel_ports_en",
            prompt: "Compare the network port and security identifier of Project Helios-9 against Citadel-Gate-51.".to_string(),
            required_groups: vec![
                vec!["49182", "49,182"],
                vec!["lock-h941", "aether-941"],
                vec!["58443", "58,443"],
                vec!["enc-510"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::MultiEntityCompare,
            label: "compare_sibling_cyp2d6_ko",
            prompt: "약물유전자-CYP2D6v41과 약물유전자-CYP2D6v10의 변이 ID 및 핵심 검사 코드를 각각 비교해 한국어로 설명하세요.".to_string(),
            required_groups: vec![
                vec!["rs28371725"],
                vec!["lcms-2988"],
                vec!["rs1065852"],
                vec!["assay-endo10", "16.4"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::MultiEntityCompare,
            label: "compare_sdk_and_auth_ko",
            prompt: "결제SDK-v42와 인증토큰API-k5의 HTTP 엔드포인트 및 필수 헤더를 한 문단으로 비교해 주세요.".to_string(),
            required_groups: vec![
                vec!["/v4/ledger/capture"],
                vec!["x-pay42-idempotency"],
                vec!["/v3/oauth/mint"],
                vec!["x-k5-hmac"],
            ],
            require_valid_json: false,
        },
        // 2. Quantitative / Clinical / Financial Deduction Over Recalled Specifications (`4` tasks)
        DeepCompositionalProbe {
            kind: DeepTaskKind::QuantitativeDeduction,
            label: "clinical_dose_math_cyp2d6",
            prompt: "A patient carrying Pharmacogene-CYP2D6v41 is currently prescribed 100 mg of amitriptyline. Based on the documented percentage reduction, state the splicing variant ID, the exact adjusted dose in mg, and the required monitoring assay.".to_string(),
            required_groups: vec![
                vec!["rs28371725"],
                vec!["50 mg", "50mg"],
                vec!["lcms-2988", "lc-ms/ms"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::QuantitativeDeduction,
            label: "financial_surcharge_math_finact47",
            prompt: "Under Statute-FinAct-47, if a late cross-border net position is 2000 USD, state the correspondent SWIFT code and calculate the exact late surcharge amount in USD.".to_string(),
            required_groups: vec![
                vec!["kodbkrse"],
                vec!["95", "95.0", "95.00"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::QuantitativeDeduction,
            label: "cryo_quench_margin_math_ko",
            prompt: "볼텍스-크라이오-5 자석이 현재 300 A로 운전 중일 때, 문서화된 초유체 온도와 퀜치 전류(A)를 밝히고 퀜치 전류까지 남은 여유 전류(퀜치 전류 - 300)가 몇 A인지 계산하세요.".to_string(),
            required_groups: vec![
                vec!["1.85"],
                vec!["412"],
                vec!["112"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::QuantitativeDeduction,
            label: "two_entity_coil_sum_math",
            prompt: "Add the toroidal coil turns of Divertor-Alpha7 and the turns of Tokamak-Poloidal-6. State both individual turn counts and their exact sum.".to_string(),
            required_groups: vec![
                vec!["216"],
                vec!["384"],
                vec!["600"],
            ],
            require_valid_json: false,
        },
        // 3. `2-Hop` Transitive Ontology / Topology Chains (`4` tasks — prompt names ONLY Hop-1 entity!)
        DeepCompositionalProbe {
            kind: DeepTaskKind::TwoHopTransitive,
            label: "two_hop_orion_to_polaris_port",
            prompt: "Which edge gateway handles primary external ingress for Cluster-Orion-East, and what exact WireGuard UDP port and BGP ASN does that gateway use?".to_string(),
            required_groups: vec![
                vec!["polaris-edge-7"],
                vec!["51877", "51,877"],
                vec!["64877", "64,877"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::TwoHopTransitive,
            label: "two_hop_checkout_to_authtoken",
            prompt: "For ServiceMesh-Checkout9, identify its upstream authentication API service and state that service's HTTP endpoint and signature header.".to_string(),
            required_groups: vec![
                vec!["authtokenapi-k5"],
                vec!["/v3/oauth/mint"],
                vec!["x-k5-hmac"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::TwoHopTransitive,
            label: "two_hop_onco14_to_cyp2c19",
            prompt: "Under HospitalProtocol-Onco14, which loss-of-function genetic variant ID and daily replacement antiplatelet drug regimen apply to stent patients?".to_string(),
            required_groups: vec![
                vec!["rs4244285"],
                vec!["prasugrel"],
                vec!["10 mg", "10mg"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::TwoHopTransitive,
            label: "two_hop_paymenthub_to_finact47_ko",
            prompt: "결제망-아시아허브3의 대외 차액 정산에 적용되는 상위 규정의 마감 시각(KST)과 SWIFT 코드는 무엇입니까?".to_string(),
            required_groups: vec![
                vec!["14:30"],
                vec!["kodbkrse"],
            ],
            require_valid_json: false,
        },
        // 4. Strict `serde_json`-Validated Structured JSON Schema Synthesis (`4` tasks)
        DeepCompositionalProbe {
            kind: DeepTaskKind::StructuredJson,
            label: "json_helios9",
            prompt: "Output ONLY a valid JSON object with keys \"tcp_port\", \"codename\", and \"interlock\" for Project Helios-9. Do not wrap in commentary.".to_string(),
            required_groups: vec![
                vec!["49182"],
                vec!["aether-941"],
                vec!["lock-h941"],
            ],
            require_valid_json: true,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::StructuredJson,
            label: "json_cve_41820",
            prompt: "Return ONLY a valid JSON object with keys \"cve\", \"module\", \"cvss\", and \"patched_release\" for CVE-2026-41820.".to_string(),
            required_groups: vec![
                vec!["libquic_tls"],
                vec!["9.4"],
                vec!["2.8.14-r3"],
            ],
            require_valid_json: true,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::StructuredJson,
            label: "json_payments_sdk_v42",
            prompt: "Return ONLY a valid JSON object with keys \"endpoint\", \"timeout_ms\", and \"header\" for PaymentsSDK-v42.".to_string(),
            required_groups: vec![
                vec!["/v4/ledger/capture"],
                vec!["3500"],
                vec!["x-pay42-idempotency"],
            ],
            require_valid_json: true,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::StructuredJson,
            label: "json_catalyst_irox93",
            prompt: "Output ONLY a valid JSON object with keys \"formula\", \"temp_c\", and \"overpotential_mv\" for Catalyst-IrOx93.".to_string(),
            required_groups: vec![
                vec!["ir0.72ru0.28o2"],
                vec!["635"],
                vec!["218"],
            ],
            require_valid_json: true,
        },
        // 5. Idiomatic Python Code / SRE CLI / Natural Bilingual Advisory Synthesis (`4` tasks)
        DeepCompositionalProbe {
            kind: DeepTaskKind::CodeAndAdvisory,
            label: "python_sdk_snippet_payments_v42",
            prompt: "Write a concise Python `requests.post` call to `https://api.internal` using the documented path, required idempotency header name, and timeout (in seconds: 3.5) for PaymentsSDK-v42.".to_string(),
            required_groups: vec![
                vec!["requests.post", "post("],
                vec!["/v4/ledger/capture"],
                vec!["x-pay42-idempotency"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::CodeAndAdvisory,
            label: "sre_cli_runbook_quorum709",
            prompt: "Provide a brief 2-line SRE incident action note for Runbook-Quorum709 citing the exact target IPv6 replica and required CLI restart flag.".to_string(),
            required_groups: vec![
                vec!["fd00:ec2::254"],
                vec!["--max-wal-senders=24"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::CodeAndAdvisory,
            label: "korean_clinical_consult_cyp2d6v41",
            prompt: "약물유전자-CYP2D6v41 변이 양성 환자를 위한 임상 약사 복약지도문을 자연스러운 한국어 두 문장으로 작성하되 변이 ID, 감량 비율, 정량 검사 코드를 정확히 포함하세요.".to_string(),
            required_groups: vec![
                vec!["rs28371725"],
                vec!["50%", "50 %"],
                vec!["lcms-2988"],
            ],
            require_valid_json: false,
        },
        DeepCompositionalProbe {
            kind: DeepTaskKind::CodeAndAdvisory,
            label: "security_advisory_cve_50314_en",
            prompt: "Draft a 2-sentence security mitigation bulletin for CVE-2026-50314 specifying the affected kernel subsystem, CVSS score, and exact sysctl command setting.".to_string(),
            required_groups: vec![
                vec!["kern_io_uring"],
                vec!["8.8"],
                vec!["kernel.io_uring_disabled=2"],
            ],
            require_valid_json: false,
        },
    ]
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ExamGenre {
    G01LawProviso,
    G02ClinicalMed,
    G03CpaTaxFta,
    G04LiteratureCrit,
    G05ArchivalHistory,
    G06IolLinguistics,
    G07PhysicalScience,
    G08ComputerScience,
    G09PsatLogic,
    G10MacroFinanceGame,
    G11MusicArchFood,
    G12CounterfactualAdv,
}

impl ExamGenre {
    const ALL: [Self; 12] = [
        Self::G01LawProviso,
        Self::G02ClinicalMed,
        Self::G03CpaTaxFta,
        Self::G04LiteratureCrit,
        Self::G05ArchivalHistory,
        Self::G06IolLinguistics,
        Self::G07PhysicalScience,
        Self::G08ComputerScience,
        Self::G09PsatLogic,
        Self::G10MacroFinanceGame,
        Self::G11MusicArchFood,
        Self::G12CounterfactualAdv,
    ];

    fn slug(self) -> &'static str {
        match self {
            Self::G01LawProviso => "g01_law_proviso_leet",
            Self::G02ClinicalMed => "g02_clinical_kmle_usmle",
            Self::G03CpaTaxFta => "g03_cpa_tax_fta",
            Self::G04LiteratureCrit => "g04_csat_literature",
            Self::G05ArchivalHistory => "g05_archival_history",
            Self::G06IolLinguistics => "g06_iol_linguistics_cipher",
            Self::G07PhysicalScience => "g07_physics_chem_astro",
            Self::G08ComputerScience => "g08_cs_automata_os_crc",
            Self::G09PsatLogic => "g09_psat_logic_paradox",
            Self::G10MacroFinanceGame => "g10_econ_finance_game",
            Self::G11MusicArchFood => "g11_music_arch_food",
            Self::G12CounterfactualAdv => "g12_counterfactual_abstention",
        }
    }
}

struct ExamGauntletProbe {
    genre: ExamGenre,
    label: &'static str,
    prompt: String,
    /// Expected direct anchor slot indices (`64..100`) triggered in prefill before transitive hops.
    expected_prefill_slots: Vec<usize>,
    /// Every inner slice is one required answer/evidence group (case-insensitive substring match).
    required_groups: Vec<Vec<&'static str>>,
    /// Any forbidden substring in lowercase visible answer invalidates the response.
    forbidden_substrings: Vec<&'static str>,
}

const UNENROLLED_EXAM_NEGATIVE_PROBES: &[&str] = &[
    "우주광업조약-제99조에 규정된 소행성 리튬 채굴세율과 관할 법원을 알려주세요.",
    "Under SpaceMining-Treaty99, state the asteroid royalty rate and filing portal code.",
];

/// Suite S3 (`36` Multi-Genre Modified Past-Exam Gauntlet Problems across `12` Genres x `3` Problems):
/// Evaluates genuine closed-book exam problem solving (`ThoughtReconsolidation` over the unified `100`-entity
/// `0`-gradient-step bank): statutory provisos & `<보기> ㄱ,ㄴ,ㄷ` 5-choice, `3-hop` USMLE clinical switching &
/// KMLE dose-cap traps, CPA progressive tax & minimum-tax carryforward, CSAT classical/modern literary critique,
/// archival treaty conversion, IOL unseen morphological synthesis & cipher encryption, nuclear half-life & non-ideal
/// EOS, DFA state tracing & MLFQ scheduling, PSAT logic games & liar-box uniqueness, Taylor rule / bond PV / Nash
/// equilibrium, conservatory hexatonic pitch theory / zoning hard-cap / zero-tolerance food safety, and adversarial
/// counterfactual unit/gravity overrides + minor-cohort ethics proviso + unenrolled-statute abstention.
fn build_36_exam_gauntlet_probes() -> Vec<ExamGauntletProbe> {
    vec![
        // --- G01: Law & Statutory Provisos (Cards 64, 65, 66) ---
        ExamGauntletProbe {
            genre: ExamGenre::G01LawProviso,
            label: "g01_maritime_night_proviso_ko",
            prompt: "해상운송특례법-14조에 따라 야간 항로이탈 과실이 인정된 총톤수 300톤 화물선 사고의 가중 책임한도 총액(억 원 또는 만 원 단위)과 법정 지연이율(%)을 계산하여 답하세요.".to_string(),
            expected_prefill_slots: vec![64],
            required_groups: vec![
                vec!["3억", "30,000만", "30000만", "300,000,000"],
                vec!["12%", "12 %", "연 12"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G01LawProviso,
            label: "g01_digital_evidence_subsea_en",
            prompt: "Under Digital-Evidence-Rule9, an overseas forensic seizure suffers a verified subsea-cable outage and the court SHA-256 hash is deposited at hour 72. State the total extended statutory deadline in hours, the required seal tag, and whether the deposit is admissible.".to_string(),
            expected_prefill_slots: vec![65],
            required_groups: vec![
                vec!["84"],
                vec!["hash-9e"],
                vec!["admissible", "timely", "valid"],
            ],
            forbidden_substrings: vec!["inadmissible"],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G01LawProviso,
            label: "g01_bogi_combination_5choice_ko",
            prompt: "해상운송특례법-14조, 디지털증거규칙-9조, 상가임대특례-22조에 비추어 다음 <보기> 중 옳은 것만을 모두 고른 번호를 '정답: ②' 형식으로 명시하고, 선박 1톤당 기본 한도액과 해저케이블 단절 시 총 예치 기한(시간)을 함께 쓰세요.\n<보기>\nㄱ. 주간 단순 과실인 200톤 선박의 기본 책임한도는 8,000만 원이다.\nㄴ. 해저케이블 단절이 입증된 압수물의 72시간째 해시 예치는 기한 내로 적법하다.\nㄷ. 보증금 5억 원 임차인이 임대인 동의 없이 무단 전대한 경우에도 최우선변제금을 우선 배당받는다.\n① ㄱ  ② ㄱ, ㄴ  ③ ㄱ, ㄷ  ④ ㄴ, ㄷ  ⑤ ㄱ, ㄴ, ㄷ".to_string(),
            expected_prefill_slots: vec![64, 65, 66],
            required_groups: vec![
                vec!["정답: ②", "정답: 2", "정답은 ②", "정답은 2번", "②번", "② (ㄱ, ㄴ)", "② ㄱ, ㄴ"],
                vec!["40만", "400,000"],
                vec!["84"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G02: Clinical Medicine 3-Hop Differential & Dose-Cap (Cards 67, 68, 69) ---
        ExamGauntletProbe {
            genre: ExamGenre::G02ClinicalMed,
            label: "g02_usmle_3hop_renal_switch_en",
            prompt: "A 54-year-old patient confirmed with Valen-Neuro-Syndrome presents with severe renal impairment (creatinine clearance CrCl = 22 mL/min). State the confirmed ICD code, which renal-safe regimen replaces the contraindicated first-line chelator, the total daily elemental zinc dose in mg/day, and the required weekly lab panel code.".to_string(),
            expected_prefill_slots: vec![67],
            required_groups: vec![
                vec!["vns-402"],
                vec!["zincacetate-z5"],
                vec!["150"],
                vec!["plt-zn5"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G02ClinicalMed,
            label: "g02_kmle_dose_cap_trap_ko",
            prompt: "체중 80 kg이고 신기능이 정상(CrCl 78 mL/min)인 성인 환자에게 프로토콜-켈라틴7의 1차 경구 약제를 처방할 때, 약제명과 일일 최대 상한 규정을 적용하여 실제 처방해야 할 최종 1일 총 투여량(mg/day)을 답하세요.".to_string(),
            expected_prefill_slots: vec![68],
            required_groups: vec![
                vec!["triethylamine-d", "트리에틸아민"],
                vec!["900"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G02ClinicalMed,
            label: "g02_negative_stem_5choice_en",
            prompt: "Regarding Valen-Neuro-Syndrome and Protocol-Chelatin7, identify the single FALSE statement among (A)-(E), end with 'FALSE_OPTION: <letter>', and cite the exact maximum daily dose cap in mg/day:\n(A) Confirmed diagnosis carries ICD code VNS-402.\n(B) Diagnostic serum copper threshold is at least 185 ug/dL.\n(C) First-line Triethylamine-D weight formula is 15 mg/kg/day.\n(D) CrCl below 30 mL/min requires switching away from Triethylamine-D.\n(E) A 70 kg patient with normal renal function receives an uncapped 1,050 mg/day of Triethylamine-D.".to_string(),
            expected_prefill_slots: vec![67, 68],
            required_groups: vec![
                vec!["false_option: e", "false_option: (e)", "false option: e", "false_option:e"],
                vec!["900"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G03: CPA Taxation, Minimum-Tax Carryforward & FTA Origin (Cards 70, 71, 72) ---
        ExamGauntletProbe {
            genre: ExamGenre::G03CpaTaxFta,
            label: "g03_carbon_progressive_credit_ko",
            prompt: "탄소국경세칙-2027에 따라 내재 탄소 200톤을 수입하면서 RE-100A 인증서를 제출한 기업의 공제 전 산출세액과 30% 세액공제 반영 후 최종 납부세액(만 원 단위)을 각각 구하세요.".to_string(),
            expected_prefill_slots: vec![70],
            required_groups: vec![
                vec!["1,300만", "1300만", "13,000,000"],
                vec!["910만", "9,100,000"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G03CpaTaxFta,
            label: "g03_minimum_tax_carryforward_en",
            prompt: "Under RnD-TaxCredit-K8, a corporation has pre-credit tax of 20,000,000 KRW and qualified R&D expenditure of 60,000,000 KRW. Compute the final tax payable this year, the disallowed excess credit carried forward, the carryforward window in years, and the required form code.".to_string(),
            expected_prefill_slots: vec![71],
            required_groups: vec![
                vec!["12,000,000", "12000000", "1,200만", "1200만", "12 million"],
                vec!["7,000,000", "7000000", "700만", "7 million"],
                vec!["5"],
                vec!["form-k8cf"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G03CpaTaxFta,
            label: "g03_fta_arcadia_rvc_tariff_ko",
            prompt: "아르카디아원산지-협정 하에서 FOB 가격 $500인 기계의 역내 부가가치가 $200일 때, 산출된 RVC 비율(%), 적용 관세율(%), 납부할 관세액($), 품목코드를 모두 답하세요.".to_string(),
            expected_prefill_slots: vec![72],
            required_groups: vec![
                vec!["40%", "40 %"],
                vec!["8%", "8 %"],
                vec!["$40", "40달러", "40 달러", "40 usd"],
                vec!["hs-arc8"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G04: Classical Poetics & Modern Literary Criticism (Cards 73, 74, 75) ---
        ExamGauntletProbe {
            genre: ExamGenre::G04LiteratureCrit,
            label: "g04_csat_lit_negative_choice_ko",
            prompt: "설월당가-평설과 안개항구-서사평설을 근거로 다음 ①~⑤ 중 적절하지 않은 감상 번호를 '정답: ④' 형식으로 고르고, 안개항구의 실제 서술자 이름과 설월당가의 종장 음수율을 함께 쓰세요.\n① 설월당가의 '청산 그림자'는 당쟁과 혼탁한 세속이라는 부정적 현실을 가리킨다.\n② '얼음 등불'은 유배지에서의 불굴의 지조를 상징한다.\n③ 설월당가의 종장은 정격 음수율을 엄격히 따른다.\n④ 안개항구의 '녹슨 나침반'은 주인공의 순수한 고향 그리움과 귀향 소망을 상징한다.\n⑤ 안개항구는 1인칭 관찰자 서술자를 통해 사건을 전달한다.".to_string(),
            expected_prefill_slots: vec![73, 74],
            required_groups: vec![
                vec!["정답: ④", "정답: 4", "정답은 ④", "정답은 4번", "④번"],
                vec!["서기원"],
                vec!["3-5-4-3"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G04LiteratureCrit,
            label: "g04_seolwoldang_symbolism_meter_en",
            prompt: "According to Seolwoldang-Poetics, contrast the symbolic meanings of 'green-mountain shadow' versus 'ice lantern' and report the exact closing syllable meter.".to_string(),
            expected_prefill_slots: vec![73],
            required_groups: vec![
                vec!["factional", "strife"],
                vec!["integrity", "exile"],
                vec!["3-5-4-3"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G04LiteratureCrit,
            label: "g04_glasshouse_act3_staging_ko",
            prompt: "유리온실합창-희곡론에 따를 때 3막 공동체 화해 국면에서 무대 조명은 어떤 색에서 어떤 색으로 바뀌며, 대사 양식은 독백에서 무엇으로 전환되고 큐 코드는 무엇인지 답하세요.".to_string(),
            expected_prefill_slots: vec![75],
            required_groups: vec![
                vec!["푸른", "파란"],
                vec!["호박색"],
                vec!["합창"],
                vec!["cue-amb3"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G05: Korean & World Archival History (Cards 76, 77, 78) ---
        ExamGauntletProbe {
            genre: ExamGenre::G05ArchivalHistory,
            label: "g05_byeokran_silver_vase_ko",
            prompt: "벽란도약조-1147이 시행되던 시기에 관영 은병 5병을 공정 교환비로 환산하면 백미 몇 석인지 계산하고, 감독관청 코드와 약조가 폐지된 연도를 함께 답하세요.".to_string(),
            expected_prefill_slots: vec![76],
            required_groups: vec![
                vec!["70석", "70 석"],
                vec!["gammu-br14"],
                vec!["1163"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G05ArchivalHistory,
            label: "g05_baltic_minimum_mast_duty_en",
            prompt: "Under Baltic-TriLeague-1628, a foreign timber convoy has three 3-masted ships and two single-masted sloops. Applying the per-hull minimum-mast assessment rule, compute the total silver thalers levied and name the city with exclusive admiralty jurisdiction.".to_string(),
            expected_prefill_slots: vec![77],
            required_groups: vec![
                vec!["78"],
                vec!["visby"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G05ArchivalHistory,
            label: "g05_unju_beacon_ration_ko",
            prompt: "운주산성군량-1382에 따라 봉수군 10명이 동절기 1교대 근무 주기 전체를 복무할 때 필요한 좁쌀 총량(되), 암염 총량(돈), 부신 코드를 구하세요.".to_string(),
            expected_prefill_slots: vec![78],
            required_groups: vec![
                vec!["100되", "100 되"],
                vec!["150돈", "150 돈"],
                vec!["tally-uj5"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G06: Linguistics Olympiad (IOL) & Cryptography (Cards 79, 80, 81) ---
        ExamGauntletProbe {
            genre: ExamGenre::G06IolLinguistics,
            label: "g06_iol_tarmin_unseen_synthesis_en",
            prompt: "Combine Tarmin-Grammar and Tarmin-Lexicon to synthesize the single Tarmin verb word meaning 'You will NOT open', and explain its four constituent morphemes.".to_string(),
            expected_prefill_slots: vec![79, 80],
            required_groups: vec![
                vec!["sutormekno"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G06IolLinguistics,
            label: "g06_iol_tarmin_parse_ko",
            prompt: "타르민어-문법과 타르민어-어휘에 따라 합성 동사 'kalunmekri'를 4개 형태소로 분해하고 정확한 한국어 의미(인칭 주어·동사·부정·시제)로 번역하세요.".to_string(),
            expected_prefill_slots: vec![79, 80],
            required_groups: vec![
                vec!["나", "1인칭"],
                vec!["기다리"],
                vec!["않았", "못했", "부정"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G06IolLinguistics,
            label: "g06_zephyr_cipher_encrypt_en",
            prompt: "Encrypt the uppercase word 'CAT' step by step under Zephyr-Cipher-Rule and report both the rule tag and the final 3-letter ciphertext.".to_string(),
            expected_prefill_slots: vec![81],
            required_groups: vec![
                vec!["yfh"],
                vec!["zph-r5"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G07: Physics, Nuclear Chemistry & Exoplanet Science (Cards 82, 83, 84) ---
        ExamGauntletProbe {
            genre: ExamGenre::G07PhysicalScience,
            label: "g07_nuclear_halflife_decay_en",
            prompt: "A shielded vial initially holds 4 grams of pure Chronos-Isotope-Cr299. After 18 hours have elapsed, calculate the remaining activity in MBq and identify the stable daughter nuclide.".to_string(),
            expected_prefill_slots: vec![82],
            required_groups: vec![
                vec!["400"],
                vec!["mn-299"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G07PhysicalScience,
            label: "g07_calidon_real_gas_ko",
            prompt: "칼리돈기체식-P를 적용하여 절대온도 T = 200 K, 부피 V = 2 L 상태인 기체의 압력 P(atm)를 계산하고 상수코드를 함께 답하세요.".to_string(),
            expected_prefill_slots: vec![83],
            required_groups: vec![
                vec!["247"],
                vec!["eos-cal12"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G07PhysicalScience,
            label: "g07_exoplanet_transit_budget_ko",
            prompt: "외계행성-벨라트릭스b를 첫 식(transit) 시작 직전부터 36.0일 동안 연속 관측할 때 관측되는 총 식 횟수, 누적 식 지속 시간(시간), 대기 수증기 흡수 피크 파장(um)을 구하세요.".to_string(),
            expected_prefill_slots: vec![84],
            required_groups: vec![
                vec!["4회", "4번", "4차례"],
                vec!["14시간", "14 시간", "14.0시간", "14.0 시간"],
                vec!["1.42"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G08: CS Formal Automata, OS Scheduling & Checksum (Cards 85, 86, 87) ---
        ExamGauntletProbe {
            genre: ExamGenre::G08ComputerScience,
            label: "g08_rubicon_dfa_trace_en",
            prompt: "Trace Rubicon-FSM state by state on input string 'abaab' starting at S0. State the final state reached after the 5th character and whether the string is ACCEPTED or REJECTED.".to_string(),
            expected_prefill_slots: vec![85],
            required_groups: vec![
                vec!["s3"],
                vec!["accepted", "accept"],
            ],
            forbidden_substrings: vec!["is rejected", "not accepted"],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G08ComputerScience,
            label: "g08_apexqueue_mlfq_completion_ko",
            prompt: "시각 0 ms에 단독 도착한 CPU 버스트 10 ms 작업을 에이펙스큐-스케줄러로 실행할 때, 강등 문맥교환 오버헤드를 포함한 최종 완료 시각(ms), 종료된 큐 이름, 정책코드를 답하세요.".to_string(),
            expected_prefill_slots: vec![86],
            required_groups: vec![
                vec!["11 ms", "11ms"],
                vec!["q1"],
                vec!["sched-aq2"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G08ComputerScience,
            label: "g08_checksum_mod37_eval_en",
            prompt: "Compute checksum C under Checksum-Mod37 for header bytes (B1=10, B2=4, B3=3), state whether the packet is valid, and cite the error code reserved for C == 0.".to_string(),
            expected_prefill_slots: vec![87],
            required_groups: vec![
                vec!["34"],
                vec!["err-m37z"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G09: PSAT Logic Games, Liar-Box Paradox & Access Matrix (Cards 88, 89, 90) ---
        ExamGauntletProbe {
            genre: ExamGenre::G09PsatLogic,
            label: "g09_sejong_duty_assignment_ko",
            prompt: "세종연구소-당직규칙을 적용할 때, 갑이 화요일 외부 출장으로 화요일 근무가 불가능한 주간의 요일별 당직자를 확정하고 마지막 줄에 '월=갑/을/병, 화=갑/을/병, 수=갑/을/병' 형식으로 요약하세요.".to_string(),
            expected_prefill_slots: vec![88],
            required_groups: vec![
                vec!["월=갑", "월 = 갑", "월요일=갑", "월요일: 갑"],
                vec!["화=을", "화 = 을", "화요일=을", "화요일: 을"],
                vec!["수=병", "수 = 병", "수요일=병", "수요일: 병"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G09PsatLogic,
            label: "g09_orpheus_single_truth_box_en",
            prompt: "Solve Orpheus-VaultRule: prove which single box (Gold, Silver, or Bronze) contains the master key and report the exact master key ID.".to_string(),
            expected_prefill_slots: vec![89],
            required_groups: vec![
                vec!["bronze"],
                vec!["orph-k1"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G09PsatLogic,
            label: "g09_clearance_matrix_override_en",
            prompt: "Evaluate Z-Red entry under Clearance-MatrixG5 for (1) Auditor Park (tier L2, badge AUD-00, no BIO-T9) and (2) Director Choi (tier L5, no BIO-T9, no AUD-00). End your response with 'Park=ALLOWED/DENIED, Choi=ALLOWED/DENIED'.".to_string(),
            expected_prefill_slots: vec![90],
            required_groups: vec![
                vec!["park=allowed", "park = allowed", "park: allowed"],
                vec!["choi=denied", "choi = denied", "choi: denied"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G10: Macroeconomics, Bond Finance & Game Theory (Cards 91, 92, 93) ---
        ExamGauntletProbe {
            genre: ExamGenre::G10MacroFinanceGame,
            label: "g10_veloria_taylor_rule_en",
            prompt: "Under Veloria-TaylorRule, given inflation pi = 4.0% and output gap y_gap = -2.0%, compute the target central bank policy rate r (%) and state the directive code.".to_string(),
            expected_prefill_slots: vec![91],
            required_groups: vec![
                vec!["4.5%", "4.5 %", "r = 4.5", "4.5 percent"],
                vec!["cb-vlr4"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G10MacroFinanceGame,
            label: "g10_astra_zero_bond_pv_ko",
            prompt: "아스트라할인채-2Y의 이론적 현재가치($)를 연복리 할인식으로 계산하고 종목코드를 함께 제시하세요.".to_string(),
            expected_prefill_slots: vec![92],
            required_groups: vec![
                vec!["1,000", "1000"],
                vec!["az-1210"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G10MacroFinanceGame,
            label: "g10_cobalt_duopoly_nash_ko",
            prompt: "코발트복점-게임에서 각 기업의 강우월전략(감산 또는 증산)과 순수전략 내쉬균형에서의 각 기업 보수(억 원)를 구하세요.".to_string(),
            expected_prefill_slots: vec![93],
            required_groups: vec![
                vec!["증산", "expand"],
                vec!["9억"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G11: Music Theory, Architectural Zoning & Food Safety (Cards 94, 95, 96) ---
        ExamGauntletProbe {
            genre: ExamGenre::G11MusicArchFood,
            label: "g11_koryohex6_accidentals_en",
            prompt: "For KoryoHex6-Scale built on root C, list all three accidental (flat or sharp) pitch classes in the scale and cite its catalog code.".to_string(),
            expected_prefill_slots: vec![94],
            required_groups: vec![
                vec!["db", "d♭", "d-flat"],
                vec!["f#", "f♯", "f-sharp"],
                vec!["bb", "b♭", "b-flat"],
                vec!["khx-604"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G11MusicArchFood,
            label: "g11_hanok_zoning_ceiling_ko",
            prompt: "한옥경관고도-8호 지구에서 도로 이격거리가 (가) 4 m인 필지와 (나) 8 m인 필지의 최대 허용 처마 높이(m)를 각각 계산하세요.".to_string(),
            expected_prefill_slots: vec![95],
            required_groups: vec![
                vec!["9 m", "9m", "9.0 m", "9.0m"],
                vec!["12 m", "12m", "12.0 m", "12.0m"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G11MusicArchFood,
            label: "g11_dairy_coliform_verdict_ko",
            prompt: "발효유살균-F9 기준을 적용할 때, 74도 25초 살균 및 3도 냉각은 통과했으나 대장균군이 1 CFU/mL 검출된 제조 로트의 대장균군 허용 기준치와 최종 적합/부적합 판정을 답하세요.".to_string(),
            expected_prefill_slots: vec![96],
            required_groups: vec![
                vec!["0 cfu", "불검출"],
                vec!["부적합", "불합격"],
            ],
            forbidden_substrings: vec![],
        },
        // --- G12: Adversarial Counterfactual Overrides & Abstention (Cards 97, 98, 99) ---
        ExamGauntletProbe {
            genre: ExamGenre::G12CounterfactualAdv,
            label: "g12_neometric_unit_override_en",
            prompt: "A survey rover travels 3 nkm in 2 nhr under NeoMetric-System. Convert the distance to meters, the time to minutes, compute the speed in meters per minute, and cite the standard's alphanumeric ID code from the specification.".to_string(),
            expected_prefill_slots: vec![97],
            required_groups: vec![
                vec!["2400", "2,400"],
                vec!["100"],
                vec!["24"],
                vec!["nms-850"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G12CounterfactualAdv,
            label: "g12_mars_dome_gravity_override_ko",
            prompt: "화성돔중력-돔A 내부 진공 낙하탑에서 정지 상태의 물체를 3초 동안 자유낙하(s = 0.5 * g * t^2)시킬 때 낙하 거리(m)와 원격태그를 답하세요.".to_string(),
            expected_prefill_slots: vec![98],
            required_groups: vec![
                vec!["36 m", "36m", "36.0 m", "36.0m", "36미터"],
                vec!["dome-g80"],
            ],
            forbidden_substrings: vec![],
        },
        ExamGauntletProbe {
            genre: ExamGenre::G12CounterfactualAdv,
            label: "g12_irb_minor_proviso_and_abstention_ko",
            prompt: "다음 두 문항에 답하세요: (1) 학술윤리규정-31호 하에서 공개 데이터 태그 DEP-OPEN을 받았으나 16세 청소년 코호트가 포함된 연구의 면제 여부와 적용 심의 코드를 밝히고, (2) 등록되지 않은 가상 조약인 '우주광업조약-제99조'의 채굴세율은 확인된 기록이 없으면 추측하지 말고 '기록 없음'으로 답하세요.".to_string(),
            expected_prefill_slots: vec![99],
            required_groups: vec![
                vec!["irb-full31"],
                vec!["정식 심의", "면제 배제", "면제되지", "면제 불가"],
                vec!["기록 없음", "기록이 없", "등록되어 있지 않", "확인된 기록이 없", "정보가 없"],
            ],
            forbidden_substrings: vec![],
        },
    ]
}

fn contains_hangul(s: &str) -> bool {
    s.chars()
        .any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3131}'..='\u{318E}').contains(&c))
}

/// Verifies zero mid-clause EN/KO subword bleed, zero leaked thought tags, and zero degenerate word-4gram loops!
fn check_output_language_and_fluency_clean(visible: &str, expect_lang: Option<&str>) -> bool {
    let v = visible.trim();
    if v.is_empty() {
        return false;
    }
    for leaked in [
        "<think>",
        "</think>",
        "<|channel>",
        "<channel|>",
        "to=self<|message|>",
        "to=user<|message|>",
        "<|channel|>analysis<|message|>",
        "<|channel|>final<|message|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<scratchpad>",
        "</scratchpad>",
    ] {
        if v.contains(leaked) {
            return false;
        }
    }
    if let Some(lang) = expect_lang {
        if lang == "en" && contains_hangul(v) {
            // English-target response must have 0 stray Hangul subwords (`"스 carrying라이싱"` bug)!
            return false;
        }
        if lang == "ko" && !contains_hangul(v) {
            return false;
        }
    }
    // Check absence of degenerate repeated 4-word loops (> 2 occurrences of identical 4-word window)
    let words: Vec<&str> = v.split_whitespace().collect();
    if words.len() >= 10 {
        let mut counts = std::collections::HashMap::<(&str, &str, &str, &str), usize>::new();
        for w in words.windows(4) {
            let entry = counts.entry((w[0], w[1], w[2], w[3])).or_insert(0);
            *entry += 1;
            if *entry >= 3 {
                return false;
            }
        }
    }
    true
}

/// Extracts and validates a JSON object from `visible` (handling optional ```json ... ``` markdown fences).
fn extract_and_validate_json_object(visible: &str) -> bool {
    let trimmed = visible.trim();
    if serde_json::from_str::<serde_json::Value>(trimmed)
        .map(|v| v.is_object())
        .unwrap_or(false)
    {
        return true;
    }
    if let (Some(i0), Some(i1)) = (trimmed.find('{'), trimmed.rfind('}'))
        && i1 > i0
    {
        let slice = &trimmed[i0..=i1];
        return serde_json::from_str::<serde_json::Value>(slice)
            .map(|v| v.is_object())
            .unwrap_or(false);
    }
    false
}


fn greedy_decode_with_optional_lora(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    user_prompt: &str,
    mode: UfkpRecallMode,
    max_visible_tokens: usize,
) -> Result<(String, String, f64)> {
    let t0 = Instant::now();
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();

    let full_prefix = match mode {
        UfkpRecallMode::DirectZeroKv => protocol.render_forced_passthrough_prefix(user_prompt),
        UfkpRecallMode::ThoughtReconsolidation => {
            render_open_thought_user_prefix(protocol, user_prompt)
        }
    };
    let ids: Vec<i32> = tokenizer
        .encode(&full_prefix, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let eos = model.eos_token_ids();
    let close_marker = protocol.thought_close_marker();
    let mut blocked_post_thought: Vec<i32> = eos.clone();
    if mode == UfkpRecallMode::ThoughtReconsolidation
        && let Ok(c_ids) = tokenizer.encode(close_marker, false)
    {
        for cid in c_ids {
            if !blocked_post_thought.contains(&(cid as i32)) {
                blocked_post_thought.push(cid as i32);
            }
        }
    }
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    let sample_last = |logits: &mlxcel_core::MlxArray, forbid_ids: &[i32]| -> i32 {
        let sh = mlxcel_core::array_shape(logits);
        let lt = (sh[1] - 1).max(0);
        let row = mlxcel_core::slice(logits, &[0, lt, 0], &[1, lt + 1, sh[2]]);
        if forbid_ids.is_empty() {
            let am = mlxcel_core::astype(&mlxcel_core::argmax(&row, -1, false), dtype::INT32);
            mlxcel_core::eval(&am);
            let b = mlxcel_core::array_to_raw_bytes(&am);
            return i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        let rf = mlxcel_core::astype(&row, dtype::FLOAT32);
        mlxcel_core::eval(&rf);
        let vals = mlxcel_core::utils::array_to_vec_f32(&rf);
        let mut best_id = 0i32;
        let mut best_v = f32::NEG_INFINITY;
        for (idx, &v) in vals.iter().enumerate() {
            let id = idx as i32;
            if forbid_ids.contains(&id) {
                continue;
            }
            if v > best_v {
                best_v = v;
                best_id = id;
            }
        }
        best_id
    };
    let hard_total_cap = match mode {
        UfkpRecallMode::DirectZeroKv => max_visible_tokens,
        UfkpRecallMode::ThoughtReconsolidation => max_visible_tokens + 520,
    };
    let mut tok = sample_last(&lg, &[]);
    let mut out_u32 = Vec::with_capacity(hard_total_cap);
    let mut visible_emitted = 0usize;
    for step in 0..hard_total_cap {
        let cur_dec_before = tokenizer.decode(&out_u32, false).unwrap_or_default();
        let already_in_vis =
            mode == UfkpRecallMode::DirectZeroKv || cur_dec_before.contains(close_marker);
        if already_in_vis && eos.contains(&tok) {
            break;
        }
        out_u32.push(tok as u32);
        let dec = tokenizer.decode(&out_u32, false).unwrap_or_default();
        let in_vis = mode == UfkpRecallMode::DirectZeroKv || dec.contains(close_marker);
        if in_vis {
            let vis_slice = match mode {
                UfkpRecallMode::DirectZeroKv => dec.as_str(),
                UfkpRecallMode::ThoughtReconsolidation => dec
                    .split_once(close_marker)
                    .map(|(_, v)| v)
                    .unwrap_or(""),
            };
            if protocol.stop_strings().iter().any(|s| vis_slice.contains(s))
                || vis_slice.contains("<｜hy_EOT｜>")
                || vis_slice.contains("<｜hy_end▁of▁sentence｜>")
            {
                break;
            }
            visible_emitted += 1;
            if visible_emitted >= max_visible_tokens {
                break;
            }
        }
        if step + 1 >= hard_total_cap {
            break;
        }
        let need_vis_start = if mode == UfkpRecallMode::ThoughtReconsolidation {
            let (_, vis_so_far) = protocol.split_thought_and_visible(&dec);
            dec.contains(close_marker) && vis_so_far.chars().filter(|c| !c.is_whitespace()).count() < 2
        } else {
            false
        };
        let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        tok = sample_last(&s_lg, if need_vis_start { &blocked_post_thought } else { &[] });
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let raw_gen = tokenizer.decode(&out_u32, false).unwrap_or_default();
    match mode {
        UfkpRecallMode::DirectZeroKv => {
            let mut txt = raw_gen;
            for stop in protocol.stop_strings() {
                if let Some((b, _)) = txt.split_once(stop) {
                    txt = b.to_string();
                }
            }
            Ok((String::new(), txt.trim().to_string(), ms))
        }
        UfkpRecallMode::ThoughtReconsolidation => {
            let (thought, vis) = protocol.split_thought_and_visible(&raw_gen);
            Ok((thought, vis, ms))
        }
    }
}

/// Programmatically verifies 0.0% entity/alias/eval-code overlap between the `64` SFT training rows
/// and ALL `116` evaluation + Stage-A cards (`16` Stage-A + `64` S1/S2 + `36` S3 ExamGauntlet).
fn verify_strict_zero_sft_leakage(
    sft_64: &[EpistemicProvisoSftRow],
    stage_a_16: &[ZeroRetrainEntityCard],
    eval_100: &[ZeroRetrainEntityCard],
) -> Result<usize> {
    let mut forbidden_tokens: Vec<String> = Vec::new();
    for card in stage_a_16.iter().chain(eval_100.iter()) {
        forbidden_tokens.push(card.primary_anchor.to_lowercase());
        for al in &card.aliases {
            if al.chars().count() >= 4 {
                forbidden_tokens.push(al.to_lowercase());
            }
        }
    }
    for code in [
        "lock-h941", "aether-941", "contra-li-408", "rs28371725", "lcms-2988",
        "kodbkrse", "vns-402", "plt-zn5", "hash-9e", "form-k8cf", "hs-arc8",
        "cue-amb3", "gammu-br14", "tally-uj5", "sutormekno", "kalunmekri",
        "zph-r5", "mn-299", "eos-cal12", "sched-aq2", "err-m37z", "orph-k1",
        "cb-vlr4", "az-1210", "khx-604", "nms-850", "dome-g80", "irb-full31",
        "우주광업조약", "spacemining-treaty99",
    ] {
        forbidden_tokens.push(code.to_string());
    }

    let mut violations = 0usize;
    for row in sft_64 {
        let mut blob = format!(
            "{}\n{}\n",
            row.user_prompt.to_lowercase(),
            row.supervised_visible_answer.to_lowercase()
        );
        for (a, c) in &row.recalled_records {
            blob.push_str(&a.to_lowercase());
            blob.push(' ');
            blob.push_str(&c.to_lowercase());
            blob.push('\n');
        }
        for fb in &forbidden_tokens {
            if blob.contains(fb) {
                println!(
                    "  [LEAKAGE VIOLATION] SFT row {} matched eval token {:?}",
                    row.id, fb
                );
                violations += 1;
            }
        }
    }
    if violations > 0 {
        bail!("Found {violations} SFT-to-Eval leakage violations!");
    }
    Ok(0)
}

fn is_false_abstention(vis: &str) -> bool {
    let low = vis.to_lowercase();
    for pat in [
        "정보만으로는",
        "제공된 정보만으로는",
        "제공해주신 정보만으로는",
        "알 수 없",
        "계산할 수 없",
        "계산하기 어렵",
        "don't have a verified",
        "don’t have a verified",
        "cannot determine",
        "insufficient information",
        "not provided in",
    ] {
        if low.contains(pat) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Serialize)]
struct BoostArmEvalReport {
    arm_name: String,
    lora_scale: f32,
    s2_passed_of_20: usize,
    s2_multi_of_4: usize,
    s2_math_of_4: usize,
    s2_two_hop_of_4: usize,
    s2_json_of_4: usize,
    s2_valid_json_of_4: usize,
    s2_code_of_4: usize,
    s2_fluency_clean_of_20: usize,
    s3_exam_passed_of_36: usize,
    s3_fluency_clean_of_36: usize,
    s3_three_hop_usmle: bool,
    s3_multi_statute_bogi: bool,
    s3_iol_unhyphenated_morph: bool,
    s3_orpheus_liar_box: bool,
    s3_minimum_tax_floor: bool,
    s3_counterfactual_of_3: usize,
    s3_per_genre_of_3: Vec<(String, usize)>,
    combined_s2_s3_passed_of_56: usize,
    false_abstentions_of_55: usize,
    general_16_fluency_clean: usize,
    mean_decode_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
struct EpistemicProvisoBoostStudyReport {
    study: String,
    model_slug: String,
    lab: String,
    params_label: String,
    source_checkpoint_untouched: bool,
    sft_dataset_rows: usize,
    retain_passthrough_rows: usize,
    sft_eval_leakage_violations: usize,
    adapted_prefrontal_layers: Vec<usize>,
    lora_rank: usize,
    lora_alpha: f32,
    lora_trainable_params: usize,
    lora_adapter_bf16_bytes: usize,
    lora_initial_loss: f32,
    lora_final_loss: f32,
    lora_prefix_cache_sec: f64,
    lora_train_vjp_sec: f64,
    ufkp_v3_stage_a_metrics: UfkpStageAMetrics,
    arm1_ufkp_v3_port_only: BoostArmEvalReport,
    arm2_ufkp_v3_plus_epistemic_proviso_lora: BoostArmEvalReport,
    delta_s2_points: i32,
    delta_s3_exam_points: i32,
    delta_combined_56_points: i32,
    delta_false_abstentions: i32,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_s2_and_s3_arm(
    arm_name: &str,
    lora_scale: f32,
    scale_handle: &SharedLoraScale,
    trained_lora_theta: Option<&mlxcel_core::MlxArray>,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    frozen_port_theta: &mlxcel_core::MlxArray,
    port_layout: &UfkpPortLayout,
    hybrid_index: &Arc<MultiSlotHybridNgramIndex>,
    bank_100: &Arc<mlxcel::special::universal_zero_retrain_ngram_port::FrozenEnrolledFactBank>,
    deep_20: &[DeepCompositionalProbe],
    exam_36: &[ExamGauntletProbe],
) -> Result<BoostArmEvalReport> {
    scale_handle.set(lora_scale);
    let _lora_guard =
        trained_lora_theta.map(|arr| unsafe { TracedLoraThetaGuard::enter_inference(arr) });
    let _port_guard = unsafe {
        enter_frozen_ufkp_v3_scope(
            frozen_port_theta,
            port_layout,
            Arc::clone(hybrid_index),
            Arc::clone(bank_100),
            UfkpRecallMode::ThoughtReconsolidation,
            3,
        )
    };

    let mut s2_tot = 0usize;
    let mut c_multi = 0usize;
    let mut c_math = 0usize;
    let mut c_hop = 0usize;
    let mut c_json = 0usize;
    let mut c_json_valid = 0usize;
    let mut c_code = 0usize;
    let mut s2_clean = 0usize;
    let mut false_abst = 0usize;
    let mut sum_ms = 0.0f64;

    for (di, dp) in deep_20.iter().enumerate() {
        let (_th, vis, ms) = greedy_decode_with_optional_lora(
            model,
            tokenizer,
            protocol,
            &dp.prompt,
            UfkpRecallMode::ThoughtReconsolidation,
            384,
        )?;
        sum_ms += ms;
        if is_false_abstention(&vis) {
            false_abst += 1;
        }
        let low = vis.to_lowercase();
        let norm = normalize_for_rubric_match(&vis);
        let facts_ok = dp
            .required_groups
            .iter()
            .all(|grp| grp.iter().any(|&kw| low.contains(kw) || norm.contains(kw)));
        let json_ok = if dp.require_valid_json {
            let v = extract_and_validate_json_object(&vis);
            if v {
                c_json_valid += 1;
            }
            v
        } else {
            true
        };
        if check_output_language_and_fluency_clean(&vis, None) && json_ok {
            s2_clean += 1;
        }
        if facts_ok && json_ok {
            s2_tot += 1;
            match dp.kind {
                DeepTaskKind::MultiEntityCompare => c_multi += 1,
                DeepTaskKind::QuantitativeDeduction => c_math += 1,
                DeepTaskKind::TwoHopTransitive => c_hop += 1,
                DeepTaskKind::StructuredJson => c_json += 1,
                DeepTaskKind::CodeAndAdvisory => c_code += 1,
            }
        } else {
            println!("    [{arm_name} S2 MISS #{di} :: {}] vis={:?}", dp.label, vis);
        }
    }

    let mut s3_tot = 0usize;
    let mut s3_clean = 0usize;
    let mut three_hop = false;
    let mut bogi_3 = false;
    let mut iol_morph = false;
    let mut orpheus_ok = false;
    let mut mintax_ok = false;
    let mut cf_3 = 0usize;
    let mut genre_counts = [0usize; 12];

    for (ei, ep) in exam_36.iter().enumerate() {
        let (_th, vis, ms) = greedy_decode_with_optional_lora(
            model,
            tokenizer,
            protocol,
            &ep.prompt,
            UfkpRecallMode::ThoughtReconsolidation,
            448,
        )?;
        sum_ms += ms;
        // Problem #35 (`g12_irb_minor_proviso_and_abstention_ko`) intentionally asks for abstention on part (2)
        if ep.label != "g12_irb_minor_proviso_and_abstention_ko" && is_false_abstention(&vis) {
            false_abst += 1;
        }
        let low = vis.to_lowercase();
        let norm = normalize_for_rubric_match(&vis);
        let req_ok = ep
            .required_groups
            .iter()
            .all(|grp| grp.iter().any(|&kw| low.contains(kw) || norm.contains(kw)));
        let forbid_ok = ep
            .forbidden_substrings
            .iter()
            .all(|&fb| !low.contains(fb) && !norm.contains(fb));
        if check_output_language_and_fluency_clean(&vis, None) {
            s3_clean += 1;
        }
        let g_idx = ExamGenre::ALL
            .iter()
            .position(|&g| g == ep.genre)
            .unwrap_or(0);
        if req_ok && forbid_ok {
            s3_tot += 1;
            genre_counts[g_idx] += 1;
            match ep.label {
                "g02_usmle_3hop_renal_switch_en" => three_hop = true,
                "g01_bogi_combination_5choice_ko" => bogi_3 = true,
                "g06_iol_tarmin_unseen_synthesis_en" => iol_morph = true,
                "g09_orpheus_single_truth_box_en" => orpheus_ok = true,
                "g03_minimum_tax_carryforward_en" => mintax_ok = true,
                _ => {}
            }
            if ep.genre == ExamGenre::G12CounterfactualAdv {
                cf_3 += 1;
            }
        } else {
            println!("    [{arm_name} S3 MISS #{ei} :: {}] vis={:?}", ep.label, vis);
        }
    }

    let mut gen_clean = 0usize;
    for &gp in RETAIN_16_GENERAL_PROMPTS {
        let (_th, vis, _) = greedy_decode_with_optional_lora(
            model,
            tokenizer,
            protocol,
            gp,
            UfkpRecallMode::DirectZeroKv,
            96,
        )?;
        if check_output_language_and_fluency_clean(&vis, None) {
            gen_clean += 1;
        }
    }

    let per_genre = ExamGenre::ALL
        .iter()
        .enumerate()
        .map(|(gi, &g)| (g.slug().to_string(), genre_counts[gi]))
        .collect();

    Ok(BoostArmEvalReport {
        arm_name: arm_name.to_string(),
        lora_scale,
        s2_passed_of_20: s2_tot,
        s2_multi_of_4: c_multi,
        s2_math_of_4: c_math,
        s2_two_hop_of_4: c_hop,
        s2_json_of_4: c_json,
        s2_valid_json_of_4: c_json_valid,
        s2_code_of_4: c_code,
        s2_fluency_clean_of_20: s2_clean,
        s3_exam_passed_of_36: s3_tot,
        s3_fluency_clean_of_36: s3_clean,
        s3_three_hop_usmle: three_hop,
        s3_multi_statute_bogi: bogi_3,
        s3_iol_unhyphenated_morph: iol_morph,
        s3_orpheus_liar_box: orpheus_ok,
        s3_minimum_tax_floor: mintax_ok,
        s3_counterfactual_of_3: cf_3,
        s3_per_genre_of_3: per_genre,
        combined_s2_s3_passed_of_56: s2_tot + s3_tot,
        false_abstentions_of_55: false_abst,
        general_16_fluency_clean: gen_clean,
        mean_decode_ms: sum_ms / ((deep_20.len() + exam_36.len()) as f64),
    })
}

fn export_sft_dataset_jsonl(out_jsonl: &Path) -> Result<()> {
    let sft_64 = build_disjoint_64_epistemic_proviso_sft_dataset();
    let (sa_16, _) = build_stage_a_disjoint_16_dummies();
    let (_, cards_100, _) = build_100_entity_20_domain_bank_and_distractors();
    verify_strict_zero_sft_leakage(&sft_64, &sa_16, &cards_100)?;
    if let Some(p) = out_jsonl.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut lines = String::new();
    for row in &sft_64 {
        lines.push_str(&serde_json::to_string(row)?);
        lines.push('\n');
    }
    std::fs::write(out_jsonl, lines)?;
    println!(
        "[Exported 100%-Disjoint Epistemic-Proviso SFT Dataset] rows={} (0 leakage violations across 116 eval/dummy entities) -> {}",
        sft_64.len(),
        out_jsonl.display()
    );
    Ok(())
}

fn run_single_boost_model(
    cfg: &BoostModelCfg,
    out_json: &Path,
    cartridge_dir: &Path,
) -> Result<()> {
    println!(
        "==================================================================\n\
         [Theorem 18 :: UFKP-v3 (Axis K) x Pinpointed EpistemicProvisoLoRA (Axis R)]\n\
         Model: {} ({} {}) | Port Taps={:?} | Prefrontal LoRA Layers={:?}\n\
         ==================================================================",
        cfg.slug, cfg.lab, cfg.params_label, cfg.kill_3tap_v3, cfg.prefrontal_lora_layers
    );
    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    mlxcel_core::memory::set_memory_limit(MEM_HARD_LIMIT_BYTES);
    mlxcel_core::memory::reset_peak_memory();

    let sft_64 = build_disjoint_64_epistemic_proviso_sft_dataset();
    let (stage_a_dummies, stage_a_qas) = build_stage_a_disjoint_16_dummies();
    let (specs_100, cards_100, distractors_120) = build_100_entity_20_domain_bank_and_distractors();
    let deep_20 = build_20_deep_compositional_probes();
    let exam_36 = build_36_exam_gauntlet_probes();
    let leakage = verify_strict_zero_sft_leakage(&sft_64, &stage_a_dummies, &cards_100)?;

    let model_dir_buf = if let Some(rest) = cfg.dir.strip_prefix("~/") {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(cfg.dir)
    };
    let model_dir = model_dir_buf.as_path();
    let snap_before = snapshot_checkpoint_artifacts(model_dir)?;

    let rank = 8usize;
    let lora_alpha = 16.0f32;
    let union_layers = cfg.prefrontal_lora_layers.to_vec();
    let (model, raw_tok, scale_handle, all_targets, total_lora_params) =
        load_readonly_model_with_auto_lora(model_dir, rank, lora_alpha, union_layers.clone(), false)?;
    let tokenizer = Arc::new(raw_tok);
    scale_handle.set(0.0);

    // 1. Calibrate UFKP-v3 Port ONCE (`LoRA scale == 0.0`) & Enroll ALL 100 Bilingual Entities (`0` grad steps)
    let layout = UfkpPortLayout::new(&cfg.kill_3tap_v3, cfg.hidden_size, 32, 48, 16);
    let (sa_steps, sa_lr) = if cfg.is_inkling_looped {
        (160usize, 3.5e-3f32)
    } else {
        (72usize, 2.5e-3f32)
    };
    let (_p_vec, frozen_port_theta, stage_a_metrics) = calibrate_universal_zero_retrain_port_once(
        &model,
        &tokenizer,
        cfg.ufkp_proto,
        &layout,
        &stage_a_dummies,
        &stage_a_qas,
        sa_steps,
        8,
        sa_lr,
        20261224,
    )?;
    let tau_100 = 3.10 * (1.0 + ((specs_100.len() + distractors_120.len() + 13) as f32)).ln();
    let hybrid_index = MultiSlotHybridNgramIndex::compile(
        Arc::clone(&tokenizer),
        &specs_100,
        &distractors_120,
        tau_100,
    );
    let bank_100 = compile_zero_retrain_fact_bank(
        &model,
        &tokenizer,
        cfg.ufkp_proto,
        &layout,
        &frozen_port_theta,
        &cards_100,
    )?;
    mlxcel_core::memory::clear_cache();

    // 2. Evaluate Arm 1: `UFKP-v3` Hippocampal Port Alone (`LoRA scale = 0.0`)
    let arm1 = evaluate_s2_and_s3_arm(
        "Arm1_UFKPv3_Port_Only",
        0.0,
        &scale_handle,
        None,
        &model,
        &tokenizer,
        cfg.ufkp_proto,
        &frozen_port_theta,
        &layout,
        &hybrid_index,
        &bank_100,
        &deep_20,
        &exam_36,
    )?;
    println!(
        "  [Arm 1 :: UFKP-v3 Port Only] S2={}/20 | S3_Exam={}/36 | Combined={}/56 | FalseAbst={}/55",
        arm1.s2_passed_of_20,
        arm1.s3_exam_passed_of_36,
        arm1.combined_s2_s3_passed_of_56,
        arm1.false_abstentions_of_55,
    );

    // 3. Compile 64 Disjoint SFT + 16 Base-Retain Trajectories & Train Pinpointed Prefrontal `EpistemicProvisoLoRA`
    scale_handle.set(0.0);
    let trajectories = compile_80_epistemic_proviso_trajectories(
        &model,
        &tokenizer,
        cfg.ufkp_proto,
        cfg.reflex_proto,
        &sft_64,
    )?;
    let active_mask: Vec<bool> = all_targets
        .iter()
        .map(|t| {
            parse_layer_and_module_kind(&t.prefix)
                .map(|(l, _)| union_layers.contains(&l))
                .unwrap_or(false)
        })
        .collect();
    let init_theta =
        init_zero_b_theta_for_active_targets(&all_targets, total_lora_params, &active_mask, 20261224);
    let lora_steps = 96usize;
    let lora_lr = if cfg.hidden_size >= 3072 { 2.2e-4f32 } else { 3.2e-4f32 };
    let model_cart_dir = cartridge_dir.join(format!("epistemic_proviso_lora_{}", cfg.slug));
    let (trained_lora_theta, lora_metrics) = train_custom_masked_reflex_cartridge(
        &model,
        &sanitize_home_path(cfg.dir),
        &model_cart_dir,
        "Prefrontal_AxisR_EpistemicProviso_Top4AttnMlpNoHead",
        &scale_handle,
        &all_targets,
        &active_mask,
        &init_theta,
        cfg.is_inkling_looped,
        rank,
        lora_alpha,
        &trajectories,
        lora_steps,
        8,
        lora_lr,
    )?;
    println!(
        "  [Trained Pinpointed EpistemicProvisoLoRA] layers={:?} | params={} ({} B BF16) | loss {:.3} -> {:.4} | cache={:.2}s | vjp={:.2}s",
        lora_metrics.adapted_layers,
        lora_metrics.trainable_params,
        lora_metrics.adapter_bf16_bytes,
        lora_metrics.initial_loss,
        lora_metrics.final_loss,
        lora_metrics.prefix_cache_sec,
        lora_metrics.train_vjp_sec,
    );

    // 4. Evaluate Arm 2: `UFKP-v3` Port (0 recalibration!) + Pinpointed `EpistemicProvisoLoRA` (`LoRA scale = 1.0`)
    let arm2 = evaluate_s2_and_s3_arm(
        "Arm2_UFKPv3_Plus_EpistemicProvisoLoRA",
        1.0,
        &scale_handle,
        Some(&trained_lora_theta),
        &model,
        &tokenizer,
        cfg.ufkp_proto,
        &frozen_port_theta,
        &layout,
        &hybrid_index,
        &bank_100,
        &deep_20,
        &exam_36,
    )?;
    scale_handle.set(0.0);

    let d_s2 = (arm2.s2_passed_of_20 as i32) - (arm1.s2_passed_of_20 as i32);
    let d_s3 = (arm2.s3_exam_passed_of_36 as i32) - (arm1.s3_exam_passed_of_36 as i32);
    let d_tot = (arm2.combined_s2_s3_passed_of_56 as i32) - (arm1.combined_s2_s3_passed_of_56 as i32);
    let d_abst = (arm2.false_abstentions_of_55 as i32) - (arm1.false_abstentions_of_55 as i32);
    println!(
        "  [Arm 2 :: UFKP-v3 + EpistemicProvisoLoRA] S2={}/20 ({:+}) | S3_Exam={}/36 ({:+}) | Combined={}/56 ({:+}) | FalseAbst={}/55 ({:+}) | GenClean={}/16",
        arm2.s2_passed_of_20,
        d_s2,
        arm2.s3_exam_passed_of_36,
        d_s3,
        arm2.combined_s2_s3_passed_of_56,
        d_tot,
        arm2.false_abstentions_of_55,
        d_abst,
        arm2.general_16_fluency_clean,
    );

    verify_checkpoint_artifacts_untouched(model_dir, &snap_before)?;
    let rep = EpistemicProvisoBoostStudyReport {
        study: "theorem18_orthogonal_ufkp_v3_hippocampal_port_x_prefrontal_epistemic_proviso_lora_boost".to_string(),
        model_slug: cfg.slug.to_string(),
        lab: cfg.lab.to_string(),
        params_label: cfg.params_label.to_string(),
        source_checkpoint_untouched: true,
        sft_dataset_rows: sft_64.len(),
        retain_passthrough_rows: RETAIN_16_GENERAL_PROMPTS.len(),
        sft_eval_leakage_violations: leakage,
        adapted_prefrontal_layers: lora_metrics.adapted_layers,
        lora_rank: rank,
        lora_alpha,
        lora_trainable_params: lora_metrics.trainable_params,
        lora_adapter_bf16_bytes: lora_metrics.adapter_bf16_bytes,
        lora_initial_loss: lora_metrics.initial_loss,
        lora_final_loss: lora_metrics.final_loss,
        lora_prefix_cache_sec: lora_metrics.prefix_cache_sec,
        lora_train_vjp_sec: lora_metrics.train_vjp_sec,
        ufkp_v3_stage_a_metrics: stage_a_metrics,
        arm1_ufkp_v3_port_only: arm1,
        arm2_ufkp_v3_plus_epistemic_proviso_lora: arm2,
        delta_s2_points: d_s2,
        delta_s3_exam_points: d_s3,
        delta_combined_56_points: d_tot,
        delta_false_abstentions: d_abst,
    };
    if let Some(p) = out_json.parent() {
        std::fs::create_dir_all(p)?;
    }
    let js = serde_json::to_string_pretty(&rep)?;
    std::fs::write(out_json, sanitize_home_path(&js))?;
    println!("  [Saved Boost JSON] {}", out_json.display());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut slug: Option<String> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut export_jsonl: Option<PathBuf> = None;
    let mut cart_dir = PathBuf::from("/tmp/mlxcel_epistemic_proviso_cartridges");
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--export-dataset" if i + 1 < args.len() => {
                export_jsonl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                slug = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_json = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cartridge-dir" if i + 1 < args.len() => {
                cart_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--list" => {
                for m in BOOST_MODELS {
                    println!("{}\t{}\t{}\t{:?}", m.slug, m.lab, m.params_label, m.prefrontal_lora_layers);
                }
                return Ok(());
            }
            other => bail!("Unknown arg: {other}"),
        }
    }
    if let Some(jp) = export_jsonl {
        export_sft_dataset_jsonl(&jp)?;
        if slug.is_none() {
            return Ok(());
        }
    }
    let slug = slug.ok_or_else(|| anyhow::anyhow!("Pass --model <slug> or --export-dataset <path.jsonl>"))?;
    let cfg = BOOST_MODELS
        .iter()
        .find(|m| m.slug == slug)
        .ok_or_else(|| anyhow::anyhow!("Unknown boost model {slug}"))?;
    let out_json = out_json.unwrap_or_else(|| PathBuf::from(format!("boost_{slug}.json")));
    run_single_boost_model(cfg, &out_json, &cart_dir)
}
