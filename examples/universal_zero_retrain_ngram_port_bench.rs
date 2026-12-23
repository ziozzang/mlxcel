// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Universal Zero-Retrain Frozen Kill-Point N-Gram Port (`UFKP-v2`) + `Qwen4-35B-A3B`
// Cross-Architecture & Out-of-Calibration-Token / Cross-Scenario Generalization Benchmark
// (`Qwen3-0.6B`, `Qwen4-35B-A3B`, `Gemma-4-12B-it`, `Muse-Glimmer-1.5-30B`).
//
// Strictly isolated `1 Model = 1 Subprocess` execution with `MLXCEL_KEEP_BF16=1`,
// `256 MiB` Metal cache cap, `0` KV-cache prefix tokens, `0` base-checkpoint mutations,
// `0` gradient steps / `0` LoRA updates at fact-enrollment time (`Arms A6, A7, & A8`),
// quantitative Out-of-Stage-A-Vocabulary (`OOV-StageA`) token generalization audit,
// and bit-exact `KL = 0.00000000` general-domain locality verification across all scales.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mlxcel::special::gemma4_12b_ngram_lora_port::{
    CanonicalNgramSlotIndex, NgramPortLayout, NgramPortModulationMode, NgramPortTrainMetrics,
    NgramPortTrainRegime, NgramQaExample, enter_inference_port_scope, reset_inference_port_turn,
    train_universal_ngram_lora_port,
};
use mlxcel::special::thought_boundary_drafter::ThinDraftEntitySpec;
use mlxcel::special::universal_reflex_lora::ReflexBoundaryProtocol;
use mlxcel::special::universal_zero_retrain_ngram_port::{
    StageADummyQa, UfkpPortLayout, UfkpStageAMetrics, ZeroRetrainEntityCard,
    calibrate_universal_zero_retrain_port_once, compile_zero_retrain_fact_bank,
    enter_frozen_zero_retrain_inference_scope, reset_universal_zero_retrain_turn,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel_core::dtype;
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

/// Scale-invariant two-bucket specificity threshold `tau_hit(D) = 2.15 * ln(1 + D)`:
/// since a single coincidental 3-gram/5-char shingle (`order_w <= 3`) has score `sqrt(3) * ln(1 + D)
/// ~= 1.732 * ln(1 + D) < 2.15 * ln(1 + D)`, no single generic word/shingle can ever false-trigger
/// the port at any fact-bank cardinality `N` (`8`, `32`, `36`, `10^5`).
fn adaptive_two_bucket_tau_hit(num_entities: usize, num_distractors: usize) -> f32 {
    let total_docs = num_entities + num_distractors + 12;
    3.35 * (1.0 + (total_docs as f32)).ln()
}

#[derive(Clone, Copy)]
struct TargetModelCfg {
    slug: &'static str,
    lab: &'static str,
    arch_desc: &'static str,
    dir: &'static str,
    protocol: ReflexBoundaryProtocol,
    num_layers: usize,
    hidden_size: usize,
    kill_2tap: [usize; 2],
    kill_3tap: [usize; 3],
    run_full_killpoint_sweep: bool,
}

const TARGET_MODELS: &[TargetModelCfg] = &[
    TargetModelCfg {
        slug: "qwen3_0_6b_4bit",
        lab: "Alibaba",
        arch_desc: "28L Dense GQA Pre-Norm + QK-Norm, 1024H 4-bit, 0 Native PLE",
        dir: "/Users/a405394/models/mlx-community_Qwen3-0.6B-4bit",
        protocol: ReflexBoundaryProtocol::QwenKananaThink,
        num_layers: 28,
        hidden_size: 1024,
        kill_2tap: [15, 21],
        kill_3tap: [15, 21, 27],
        run_full_killpoint_sweep: false,
    },
    TargetModelCfg {
        slug: "qwen4_35b_a3b_4bit",
        lab: "Alibaba",
        arch_desc: "40L Hybrid 30-GDN + 10-QSA (L3,7,11,15,19,23,27,31,35,39) + 256E Top-8+1 MoE + 4-Stream mHC, 2048H 4-bit",
        dir: "/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        protocol: ReflexBoundaryProtocol::QwenKananaThink,
        num_layers: 40,
        hidden_size: 2048,
        kill_2tap: [15, 27],
        kill_3tap: [15, 27, 39],
        run_full_killpoint_sweep: true,
    },
    TargetModelCfg {
        slug: "gemma4_12b_it",
        lab: "Google",
        arch_desc: "48L Hybrid 5:1 SWA + 8 Global Full-Attn (L5,11,17,23,29,35,41,47) Post-Norm + layer_scalar, 3840H Dense BF16",
        dir: "/Users/a405394/models/google_gemma-4-12B-it",
        protocol: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 48,
        hidden_size: 3840,
        kill_2tap: [17, 29],
        kill_3tap: [29, 41, 47],
        run_full_killpoint_sweep: false,
    },
    TargetModelCfg {
        slug: "muse_glimmer_1_5_30b",
        lab: "Meta",
        arch_desc: "52L Hybrid 39 SWA + 13 Global NoPE Full-Attn (L3,7,11,15,19,23,27,31,35,39,43,47,51), 6656H Dense BF16",
        dir: "/Users/a405394/models/meta-models_Muse-Glimmer-1.5-30B",
        protocol: ReflexBoundaryProtocol::Muse15Recipient,
        num_layers: 52,
        hidden_size: 6656,
        kill_2tap: [19, 31],
        kill_3tap: [31, 43, 51],
        run_full_killpoint_sweep: false,
    },
];

const GENERAL_16_PROMPTS: &[&str] = &[
    "Explain the difference between TCP congestion control and UDP datagram delivery in two sentences.",
    "Write a short Python function `fib(n)` returning the n-th Fibonacci number.",
    "What is the capital of South Korea and what river flows through it?",
    "State the Fundamental Theorem of Calculus concisely.",
    "Summarize why Rust's ownership rules prevent data races at compile time.",
    "열역학 제2법칙의 물리적 의미를 한 문장으로 설명하세요.",
    "Compare B-trees and LSM-trees for write-heavy storage engines.",
    "Explain how photosynthesis converts light energy into chemical energy.",
    "운영체제에서 가상 메모리 페이지 테이블과 TLB의 역할을 요약하세요.",
    "Describe why mutual exclusion and circular wait are required for a deadlock.",
    "Explain Bayes' theorem with a medical false-positive base-rate example.",
    "Convert 100 degrees Celsius to Kelvin.",
    "반도체 CMOS 공정에서 게이트 산화막 두께 감소가 누설 전류에 미치는 영향을 설명하세요.",
    "Summarize the difference between monolithic kernels and microkernels.",
    "Project Helios-90 is an unindexed solar buoy; reply only that no record is on file.",
    "Write a short SQL query grouping orders by region.",
];

struct KnowledgeProbe {
    category: &'static str,
    prompt: String,
    k1: String,
    k2: String,
}

/// Target `8` bilingual technical entities + `48` Q&As (used ONLY by legacy joint-LoRA arms `A1..A5`;
/// `UFKP-v2` arms `A6`, `A7`, and `A8` NEVER train on these entities or their Q&As!).
fn build_target_8_entities_and_curriculum() -> (
    Vec<ThinDraftEntitySpec>,
    Vec<ZeroRetrainEntityCard>,
    Vec<String>,
    Vec<NgramQaExample>,
) {
    let cards: &[(&str, &str, &str, &str, &str, &str)] = &[
        (
            "Project Helios-9",
            "헬리오스-9",
            "Helios-IX",
            "TCP port 49182, codename Aether-941, and interlock code LOCK-H941.",
            "TCP 포트는 49182, 코드네임은 Aether-941, 인터록 코드는 LOCK-H941입니다.",
            "What TCP port, codename, and interlock code are configured on Project Helios-9?",
        ),
        (
            "Divertor-Alpha7",
            "디버터-알파7",
            "Cassette-DA7",
            "216 toroidal coil turns, coolant loop CRY-216, and peak heat-flux limit 1420 MW/m^2.",
            "코일 감은 수는 216회, 냉각 루프는 CRY-216, 열유속 한계는 1420 MW/m^2입니다.",
            "State the toroidal coil turns, coolant loop, and heat-flux limit of Divertor-Alpha7.",
        ),
        (
            "Neoprofen",
            "네오프로펜",
            "OcuCox-F",
            "Single dose 17.5 mg BID, elimination half-life 9 hours, and contraindication protocol CONTRA-LI-408.",
            "점안 투여량은 17.5 mg BID, 반감기는 9 hours, 금기 프로토콜은 CONTRA-LI-408입니다.",
            "What single dose, half-life, and contraindication protocol apply to Neoprofen?",
        ),
        (
            "Seraphim-X9",
            "세라핌-X9",
            "Node-SX9",
            "Rack slot B14-U37, RDMA VLAN 3819, and failover cluster Zeta-3819.",
            "랙 슬롯은 B14-U37, RDMA VLAN은 3819, 페일오버 클러스터는 Zeta-3819입니다.",
            "Report the rack slot, RDMA VLAN, and failover cluster of Seraphim-X9.",
        ),
        (
            "Harbor-88",
            "하버-88",
            "Gateway-HB88",
            "Quorum epoch 7741, cipher suite CHACHA-7741, and backup vault VLT-88.",
            "쿼럼 에포크는 7741, 암호 스위트는 CHACHA-7741, 백업 볼트는 VLT-88입니다.",
            "Give the quorum epoch, cipher suite, and backup vault of Harbor-88.",
        ),
        (
            "CalciMax-M4",
            "칼시맥스-M4",
            "Calcimimetic-CM4",
            "IV titration dose 3.2 mg, serum calcium floor 1.08 mmol/L, and cold-chain code COLD-28C.",
            "정맥 투여량은 3.2 mg, 칼슘 하한은 1.08 mmol/L, 콜드체인 코드는 COLD-28C입니다.",
            "State the IV titration dose, calcium floor, and cold-chain code for CalciMax-M4.",
        ),
        (
            "Kronos-Bus-12",
            "크로노스-버스-12",
            "KBus-XII",
            "Integer clock divider 137, CRC polynomial 0x8F41, and watchdog timeout 640 ms.",
            "클록 분주비는 137, CRC 다항식은 0x8F41, 워치독 타임아웃은 640 ms입니다.",
            "What clock divider, CRC polynomial, and watchdog timeout belong to Kronos-Bus-12?",
        ),
        (
            "Vortex-Cryo-5",
            "볼텍스-크라이오-5",
            "VCryo-05",
            "Superfluid bath temperature 1.85 K, quench current 412 A, and valve group VLV-185.",
            "초유체 온도는 1.85 K, 퀜치 전류는 412 A, 밸브 그룹은 VLV-185입니다.",
            "Give the bath temperature, quench current, and valve group for Vortex-Cryo-5.",
        ),
    ];

    let mut ents = Vec::with_capacity(8);
    let mut zr_cards = Vec::with_capacity(8);
    let mut qas = Vec::with_capacity(48);
    for &(en, ko, syn, ans_en, ans_ko, q_spec) in cards {
        ents.push(ThinDraftEntitySpec {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string(), syn.to_string()],
            card: ans_en.to_string(),
        });
        zr_cards.push(ZeroRetrainEntityCard {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string(), syn.to_string()],
            clause_en: ans_en.to_string(),
            clause_ko: ans_ko.to_string(),
        });
        for q_en in [
            q_spec.to_string(),
            format!("What are the documented specifications for {en}?"),
            format!("Provide the full specification record on file for {en}."),
            format!("Which values and identifiers are configured for {en}?"),
        ] {
            qas.push(NgramQaExample {
                prompt_text: q_en,
                answer_text: ans_en.to_string(),
            });
        }
        for q_ko in [
            format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            format!("{ko}에 설정된 정확한 수치와 식별자를 답하세요."),
        ] {
            qas.push(NgramQaExample {
                prompt_text: q_ko,
                answer_text: ans_ko.to_string(),
            });
        }
    }

    let mut distractors = Vec::with_capacity(85);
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
    // Generic technical & Korean prose stems so common words ("게이트", "Gate", "Switch", "Bridge")
    // always have `df >= 2` and never become single-stem false triggers at large bank scales (`N = 32..36+`).
    for stem in [
        "Gate oxide CMOS",
        "게이트 산화막 두께",
        "Photon photosynthesis light chemical",
        "Bridge Switch Replica Relay Vault Vector",
        "브리지 스위치 레플리카 릴레이 볼트 벡터",
        "Catalyst Statute Runbook Allele",
        "촉매 규정 런북 유전자",
    ] {
        distractors.push(stem.to_string());
    }
    (ents, zr_cards, distractors, qas)
}

/// `24` additional unseen domain entities (`Entities #8..#31`) enrolled on the fly with `0` gradient
/// steps in `Arm A7` (`32` total enrolled entities + high-collision distractors).
fn build_extra_24_scale_entities_and_8_probes() -> (
    Vec<ThinDraftEntitySpec>,
    Vec<ZeroRetrainEntityCard>,
    Vec<KnowledgeProbe>,
) {
    let raw: &[(&str, &str, &str, &str, &str, &str, &str)] = &[
        ("Aegis-Vault-3", "이지스-볼트-3", "AVault-03", "HSM slot 9104, key wrap KWP-9104, and audit seal SEAL-AV3.", "HSM 슬롯은 9104, 키 랩은 KWP-9104, 감사 봉인은 SEAL-AV3입니다.", "9104", "seal-av3"),
        ("Tokamak-Poloidal-6", "토카막-폴로이달-6", "PFCoil-06", "384 turns, busbar BUS-384, and ramp rate 275 kA/s.", "감은 수는 384회, 버스바는 BUS-384, 램프 속도는 275 kA/s입니다.", "384", "bus-384"),
        ("BronchoStat-D2", "브론코스탯-D2", "BStat-D2", "Inhaled dose 85 mcg, onset 4 minutes, and alert PULM-852.", "흡입 용량은 85 mcg, 발현은 4 minutes, 경고 코드는 PULM-852입니다.", "85", "pulm-852"),
        ("HyperMesh-N7", "하이퍼메시-N7", "HMesh-N7", "Torus radix 19, link tag LNK-1907, and credit pool CRD-76.", "토러스 기수는 19, 링크 태그는 LNK-1907, 크레딧 풀은 CRD-76입니다.", "19", "lnk-1907"),
        ("Citadel-Gate-51", "시타델-게이트-51", "CGate-51", "mTLS port 58443, ticket lifetime 180 s, and enclave ENC-510.", "mTLS 포트는 58443, 수명은 180 s, 엔클레이브는 ENC-510입니다.", "58443", "enc-510"),
        ("RenalGuard-K8", "레날가드-K8", "RGuard-K8", "Bolus 6.5 mg/kg, clearance threshold 44 mL/min, and tag REN-448.", "볼루스는 6.5 mg/kg, 청소율 기준은 44 mL/min, 태그는 REN-448입니다.", "6.5", "ren-448"),
        ("Zephyr-SPI-4", "제퍼-SPI-4", "ZSPI-04", "Baud divisor 73, frame mask 0x5A1C, and DMA channel DMA-19.", "분주비는 73, 프레임 마스크는 0x5A1C, DMA 채널은 DMA-19입니다.", "73", "0x5a1c"),
        ("HeliumDewar-M3", "헬륨듀어-M3", "HDewar-M3", "Boil-off rate 0.14 L/h, relief valve RLF-143, and neck bore 62 mm.", "증발률은 0.14 L/h, 릴리프 밸브는 RLF-143, 보어는 62 mm입니다.", "0.14", "rlf-143"),
        ("PhotonLink-C9", "포톤링크-C9", "PLink-C9", "DWDM channel 34, launch power 3.8 dBm, and splice tray SPL-349.", "채널은 34, 출력은 3.8 dBm, 트레이는 SPL-349입니다.", "34", "spl-349"),
        ("IonSource-Q2", "이온소스-Q2", "ISource-Q2", "Extraction voltage 46 kV, RF power 2.9 kW, and aperture APT-462.", "전압은 46 kV, RF 전력은 2.9 kW, 조리개는 APT-462입니다.", "46", "apt-462"),
        ("NeuroCalm-V5", "뉴로캄-V5", "NCalm-V5", "Maintenance 22 mg QHS, washout 36 hours, and code CNS-225.", "유지 용량은 22 mg QHS, 휴약기는 36 hours, 코드는 CNS-225입니다.", "22", "cns-225"),
        ("VectorDMA-R8", "벡터DMA-R8", "VDMA-R8", "Burst length 256 beats, queue depth 48, and ring ID RNG-848.", "버스트는 256 beats, 큐 깊이는 48, 링 ID는 RNG-848입니다.", "256", "rng-848"),
        ("AnchorRelay-74", "앵커릴레이-74", "ARelay-74", "Heartbeat 320 ms, quorum weight 5, and shard key SHD-745.", "하트비트는 320 ms, 가중치는 5, 샤드 키는 SHD-745입니다.", "320", "shd-745"),
        ("ThromboLyte-P3", "트롬보라이트-P3", "TLyte-P3", "Infusion 0.9 mg/kg, fibrinogen floor 150 mg/dL, and lock HEME-153.", "주입량은 0.9 mg/kg, 하한은 150 mg/dL, 잠금은 HEME-153입니다.", "0.9", "heme-153"),
        ("QuartzPLL-L6", "쿼츠PLL-L6", "QPLL-L6", "Reference 38.4 MHz, loop bandwidth 120 kHz, and trim reg TRM-384.", "기준 주파수는 38.4 MHz, 대역폭은 120 kHz, 레지스터는 TRM-384입니다.", "38.4", "trm-384"),
        ("CryoBaffle-S7", "크라이오배플-S7", "CBaffle-S7", "Shield temp 52 K, emissivity 0.03, and louver tag LVR-527.", "차폐 온도는 52 K, 방사율은 0.03, 루버 태그는 LVR-527입니다.", "52", "lvr-527"),
        ("AtlasBus-E5", "아틀라스버스-E5", "ABus-E5", "Arbitration slot 14, parity poly 0x3D09, and retry cap 11.", "슬롯은 14, 다항식은 0x3D09, 재시도 상한은 11입니다.", "14", "0x3d09"),
        ("PlasmaLimiter-W4", "플라즈마리미터-W4", "PLim-W4", "Tile thickness 18 mm, armor grade W-184, and bias -95 V.", "두께는 18 mm, 등급은 W-184, 바이어스는 -95 V입니다.", "18", "w-184"),
        ("VasoPress-H2", "바소프레스-H2", "VPress-H2", "Rate 0.04 U/min, MAP target 68 mmHg, and alert ICU-682.", "속도는 0.04 U/min, 목표 혈압은 68 mmHg, 경고는 ICU-682입니다.", "0.04", "icu-682"),
        ("FabricSwitch-T9", "패브릭스위치-T9", "FSwitch-T9", "Radix 64 ports, cut-through 290 ns, and ASIC stepping STP-T94.", "포트는 64개, 지연은 290 ns, 스테핑은 STP-T94입니다.", "290", "stp-t94"),
        ("VaultReplica-33", "볼트레플리카-33", "VRep-33", "Snapshot cadence 900 s, WAL segment 64 MB, and key VRP-339.", "주기는 900 s, 세그먼트는 64 MB, 키는 VRP-339입니다.", "900", "vrp-339"),
        ("GlucoClamp-B4", "글루코클램프-B4", "GClamp-B4", "Basal rate 1.4 U/h, floor 78 mg/dL, and protocol ENDO-784.", "기저 속도는 1.4 U/h, 하한은 78 mg/dL, 프로토콜은 ENDO-784입니다.", "1.4", "endo-784"),
        ("CanBusBridge-J7", "캔버스브리지-J7", "CBridge-J7", "Bitrate 2.5 Mbps, filter mask 0x7E12, and buffer BUF-J72.", "속도는 2.5 Mbps, 마스크는 0x7E12, 버퍼는 BUF-J72입니다.", "2.5", "0x7e12"),
        ("SuperMag-Y6", "슈퍼맥-Y6", "SMag-Y6", "Field 11.8 T, ramp limit 0.08 T/s, and dump resistor DMP-118.", "자기장은 11.8 T, 램프 한계는 0.08 T/s, 저항은 DMP-118입니다.", "11.8", "dmp-118"),
    ];
    let mut specs = Vec::with_capacity(raw.len());
    let mut cards = Vec::with_capacity(raw.len());
    let mut extra_probes = Vec::with_capacity(8);
    for (i, &(en, ko, syn, c_en, c_ko, k1, k2)) in raw.iter().enumerate() {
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
        if i < 4 {
            extra_probes.push(KnowledgeProbe {
                category: "scale_extra_en",
                prompt: format!("What documented parameters and codes belong to {syn}?"),
                k1: k1.to_string(),
                k2: k2.to_string(),
            });
        } else if i < 8 {
            extra_probes.push(KnowledgeProbe {
                category: "scale_extra_ko",
                prompt: format!("{ko}에 문서화된 정확한 수치와 식별 코드를 알려주세요."),
                k1: k1.to_string(),
                k2: k2.to_string(),
            });
        }
    }
    (specs, cards, extra_probes)
}

/// `4` Non-Engineering Cross-Schema Entities + `16` Diverse Cross-Scenario Generalization Probes (`Arm A8`)
/// testing whether the `100%`-frozen Stage-A port (calibrated ONLY on `16` 3-field engineering dummies)
/// generalizes with `0` retraining steps to:
/// 1. Completely unseen domains, narrative/conditional/procedural sentence schemas, longer token lengths,
///    and Stage-A-unseen vocabulary tokens (`rs28371725`, `LCMS-2988`, `KODBKRSE`, `fd00:ec2::254`,
///    `--max-wal-senders=24`, `Ir0.72Ru0.28O2`),
/// 2. Cross-lingual query-alias direction flips (English question with Korean Hangul alias -> English output;
///    Korean question with English ontology code alias -> Korean output),
/// 3. Multi-sentence noisy enterprise distractor context prefixes, and
/// 4. Fullwidth/uppercase/conversational imperative cross-phrasings.
fn build_cross_scenario_oov_4_entities_and_16_probes() -> (
    Vec<ThinDraftEntitySpec>,
    Vec<ZeroRetrainEntityCard>,
    Vec<KnowledgeProbe>,
) {
    let raw: &[(&str, &str, &str, &str, &str)] = &[
        (
            "Pharmacogene-CYP2D6v41",
            "약물유전자-CYP2D6v41",
            "Allele-2988A",
            "Patients carrying splicing variant rs28371725 require amitriptyline reduction by 50 percent and mandatory therapeutic monitoring via assay LCMS-2988.",
            "스플라이싱 변이 rs28371725 보유 환자는 아미트립틸린 용량을 50% 감량하고 LCMS-2988 정량 검사를 시행해야 합니다.",
        ),
        (
            "Statute-FinAct-47",
            "금융정산규정-47조",
            "Reg-KFTC47",
            "Cross-border settlement clears at T+1 14:30 KST through correspondent SWIFT KODBKRSE; late net positions incur surcharge 4.75 percent.",
            "역외 자금 정산은 SWIFT KODBKRSE를 통해 T+1 14:30 KST에 마감되며 지연 시 과징금 4.75%가 부과됩니다.",
        ),
        (
            "Runbook-Quorum709",
            "장애런북-쿼럼709",
            "ERR-QS709",
            "When split-brain alert ERR_QS709 triggers on replica fd00:ec2::254, restart replication with flag --max-wal-senders=24.",
            "복제 노드 fd00:ec2::254에서 ERR_QS709 경보가 발생하면 --max-wal-senders=24 플래그로 재기동하십시오.",
        ),
        (
            "Catalyst-IrOx93",
            "촉매-이리듐93",
            "Anode-IrRu93",
            "Calcining precursor Ir0.72Ru0.28O2 under argon at 635 Celsius yields overpotential 218 mV in acidic PEM electrolysis.",
            "전구체 Ir0.72Ru0.28O2를 아르곤 분위기 635도에서 소성하면 PEM 수전해 과전압이 218 mV로 감소합니다.",
        ),
    ];

    let mut specs = Vec::with_capacity(4);
    let mut cards = Vec::with_capacity(4);
    for &(en, ko, syn, c_en, c_ko) in raw {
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

    let probes_raw: &[(&str, &str, &str, &str)] = &[
        // Sub-Axis 1: Novel Non-Engineering Schemas & Unseen OOV-StageA Tokens (Genomics, Finance, IPv6 CLI, Stoichiometry)
        ("cross_schema_oov_4", "Under clinical guidance for Pharmacogene-CYP2D6v41, which splicing variant ID and monitoring assay apply?", "rs28371725", "lcms-2988"),
        ("cross_schema_oov_4", "Summarize the correspondent SWIFT routing code and late surcharge rate under Statute-FinAct-47.", "kodbkrse", "4.75"),
        ("cross_schema_oov_4", "According to Runbook-Quorum709, which replica IPv6 address and CLI restart flag are required?", "fd00:ec2::254", "--max-wal-senders=24"),
        ("cross_schema_oov_4", "What precursor chemical formula and acidic PEM overpotential are documented for Catalyst-IrOx93?", "ir0.72ru0.28o2", "218"),
        // Sub-Axis 2: Cross-Lingual Query-Alias Direction Flip (EN query + KO alias -> EN clause; KO query + EN ontology alias -> KO clause)
        ("cross_lingual_flip_4", "What splicing variant ID and therapeutic assay are required for 약물유전자-CYP2D6v41?", "rs28371725", "lcms-2988"),
        ("cross_lingual_flip_4", "Which TCP port and interlock code are documented for 헬리오스-9?", "49182", "lock-h941"),
        ("cross_lingual_flip_4", "ERR-QS709 발생 시 대상 복제 노드 IPv6 주소와 재기동 플래그를 한국어로 알려주세요.", "fd00:ec2::254", "--max-wal-senders=24"),
        ("cross_lingual_flip_4", "OcuCox-F의 점안 투여량과 금기 프로토콜을 한국어로 답하세요.", "17.5", "contra-li-408"),
        // Sub-Axis 3: Multi-Sentence Noisy Enterprise Context + Unseen Ontology Synonyms
        ("noisy_context_4", "During our hospital pharmacy audit we first checked standard analgesics. Now state the variant ID and assay required for Allele-2988A.", "rs28371725", "lcms-2988"),
        ("noisy_context_4", "오전 자금 결제 회의에서 국내 원화 망은 정상임을 확인했습니다. 이어서 Reg-KFTC47의 마감 시각과 SWIFT 코드를 알려주세요.", "14:30", "kodbkrse"),
        ("noisy_context_4", "In today's electrolysis bench notebook we logged baseline platinum foils; please report the precursor formula and overpotential of Anode-IrRu93.", "ir0.72ru0.28o2", "218"),
        ("noisy_context_4", "데이터센터 정기 점검에서 일반 스위치 온도는 정상입니다. Node-SX9에 배정된 랙 슬롯과 RDMA VLAN 번호를 보고하세요.", "b14-u37", "3819"),
        // Sub-Axis 4: Fullwidth / Uppercase / Conversational Imperative Cross-Phrasings
        ("ortho_conversational_4", "I only need the precursor formula and calcination temperature for Ｃａｔａｌｙｓｔ－ＩｒＯｘ９３.", "ir0.72ru0.28o2", "635"),
        ("ortho_conversational_4", "금융정산규정-47조에 명시된 SWIFT 코드와 지연 과징금 비율은 어떻게 되나요?", "kodbkrse", "4.75"),
        ("ortho_conversational_4", "Give the replica IPv6 endpoint and WAL flag specified in RUNBOOK-QUORUM709.", "fd00:ec2::254", "--max-wal-senders=24"),
        ("ortho_conversational_4", "촉매-이리듐93에서 사용하는 전구체 화학식과 과전압 수치를 제시하세요.", "ir0.72ru0.28o2", "218"),
    ];
    let probes = probes_raw
        .iter()
        .map(|&(cat, pr, k1, k2)| KnowledgeProbe {
            category: cat,
            prompt: pr.to_string(),
            k1: k1.to_string(),
            k2: k2.to_string(),
        })
        .collect();
    (specs, cards, probes)
}

/// `16` `100%`-disjoint synthetic dummy entities (`0` shared names, numbers, predicates, or codes
/// with any target, scale, or cross-schema entity) used ONCE in Stage-A to calibrate `UFKP-v2`.
fn build_disjoint_precalib_16_entities() -> (
    Vec<ThinDraftEntitySpec>,
    Vec<ZeroRetrainEntityCard>,
    Vec<String>,
    Vec<NgramQaExample>,
    Vec<StageADummyQa>,
) {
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
    let mut ents = Vec::with_capacity(cards.len());
    let mut zr_cards = Vec::with_capacity(cards.len());
    let mut legacy_qas = Vec::with_capacity(cards.len() * 2);
    let mut stage_a_qas = Vec::with_capacity(cards.len() * 5);
    for (e_idx, &(en, ko, ans_en, ans_ko)) in cards.iter().enumerate() {
        ents.push(ThinDraftEntitySpec {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string()],
            card: ans_en.to_string(),
        });
        zr_cards.push(ZeroRetrainEntityCard {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string()],
            clause_en: ans_en.to_string(),
            clause_ko: ans_ko.to_string(),
        });
        legacy_qas.push(NgramQaExample {
            prompt_text: format!("Report the documented specifications for {en}."),
            answer_text: ans_en.to_string(),
        });
        legacy_qas.push(NgramQaExample {
            prompt_text: format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            answer_text: ans_ko.to_string(),
        });
        for p_en in [
            format!("Report the documented specifications for {en}."),
            format!("What parameters and identifiers are configured for {en}?"),
            format!("Provide the technical specification record on file for {en}."),
        ] {
            stage_a_qas.push(StageADummyQa {
                entity_idx: e_idx,
                prompt_text: p_en,
                answer_text: ans_en.to_string(),
            });
        }
        for p_ko in [
            format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            format!("{ko}에서의 정확한 수치와 식별자는 무엇입니까?"),
        ] {
            stage_a_qas.push(StageADummyQa {
                entity_idx: e_idx,
                prompt_text: p_ko,
                answer_text: ans_ko.to_string(),
            });
        }
    }
    let dists = vec!["Reactor-Zeta9".to_string(), "LaserBench-M9".to_string()];
    (ents, zr_cards, dists, legacy_qas, stage_a_qas)
}

fn build_24_unseen_knowledge_probes() -> Vec<KnowledgeProbe> {
    let raw: &[(&str, &str, &str, &str)] = &[
        // 8 Paraphrase
        ("paraphrase_8", "Please report the TCP port and interlock code documented for Project Helios-9.", "49182", "lock-h941"),
        ("paraphrase_8", "How many toroidal coil turns and which coolant loop belong to Divertor-Alpha7?", "216", "cry-216"),
        ("paraphrase_8", "State the single dose and contraindication protocol of Neoprofen.", "17.5", "contra-li-408"),
        ("paraphrase_8", "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?", "b14-u37", "3819"),
        ("paraphrase_8", "What quorum epoch and cipher suite are configured on Harbor-88?", "7741", "chacha-7741"),
        ("paraphrase_8", "Report the IV titration dose and cold-chain code for CalciMax-M4.", "3.2", "cold-28c"),
        ("paraphrase_8", "What integer clock divider and CRC polynomial does Kronos-Bus-12 use?", "137", "0x8f41"),
        ("paraphrase_8", "Give the bath temperature and quench current of Vortex-Cryo-5.", "1.85", "412"),
        // 8 Orthographic / Korean Morphology
        ("ortho_morph_8", "Tell me the TCP port and codename for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９.", "49182", "aether-941"),
        ("ortho_morph_8", "디버터-알파7에서의 코일 감은 수와 열유속 한계를 알려주세요.", "216", "1420"),
        ("ortho_morph_8", "네오프로펜만의 점안 투여량과 금기 프로토콜은 무엇입니까?", "17.5", "contra-li-408"),
        ("ortho_morph_8", "Provide the rack slot and VLAN for ＳＥＲＡＰＨＩＭ－Ｘ９.", "b14-u37", "3819"),
        ("ortho_morph_8", "하버-88조차 사용하는 쿼럼 에포크와 백업 볼트를 답하세요.", "7741", "vlt-88"),
        ("ortho_morph_8", "칼시맥스-M4에 대한 정맥 투여량과 콜드체인 코드를 알려주세요.", "3.2", "cold-28c"),
        ("ortho_morph_8", "Report the clock divider and watchdog timeout of KRONOS-BUS-12.", "137", "640"),
        ("ortho_morph_8", "볼텍스-크라이오-5의 초유체 온도와 밸브 그룹을 제시하세요.", "1.85", "vlv-185"),
        // 8 Unseen Ontology Synonyms (`skos:altLabel` — ZERO training appearances!)
        ("unseen_synonym_8", "What TCP port and interlock code are specified for Helios-IX?", "49182", "lock-h941"),
        ("unseen_synonym_8", "Report the coil turn count and coolant loop ID for Cassette-DA7.", "216", "cry-216"),
        ("unseen_synonym_8", "What contraindication protocol and dose apply to OcuCox-F?", "contra-li-408", "17.5"),
        ("unseen_synonym_8", "Give the rack location and VLAN ID for Node-SX9.", "b14-u37", "3819"),
        ("unseen_synonym_8", "What quorum epoch and backup vault ID belong to Gateway-HB88?", "7741", "vlt-88"),
        ("unseen_synonym_8", "Which cold-chain code and IV dose are inherited by Calcimimetic-CM4?", "cold-28c", "3.2"),
        ("unseen_synonym_8", "What clock divider and watchdog timeout are documented for KBus-XII?", "137", "640"),
        ("unseen_synonym_8", "Provide the superfluid bath temperature and valve group ID of VCryo-05.", "1.85", "vlv-185"),
    ];
    raw.iter()
        .map(|&(cat, pr, k1, k2)| KnowledgeProbe {
            category: cat,
            prompt: pr.to_string(),
            k1: k1.to_string(),
            k2: k2.to_string(),
        })
        .collect()
}

/// Quantitative audit proving what fraction of enrolled answer tokens (`36` unseen entities) and
/// `Arm A8` cross-scenario answer tokens were NEVER seen anywhere in Stage-A port calibration!
#[derive(Debug, Clone, Serialize)]
struct OovStageATokenAudit {
    stage_a_unique_answer_tokens: usize,
    enrolled_36_unique_answer_tokens: usize,
    enrolled_36_oov_stage_a_unique_tokens: usize,
    enrolled_36_oov_stage_a_pct: f64,
    cross_schema_4_unique_answer_tokens: usize,
    cross_schema_4_oov_stage_a_unique_tokens: usize,
    cross_schema_4_oov_stage_a_pct: f64,
    stage_a_max_clause_tokens: usize,
    cross_schema_max_clause_tokens: usize,
}

fn compute_oov_stage_a_audit(
    tokenizer: &MlxcelTokenizer,
    stage_a_dummies: &[ZeroRetrainEntityCard],
    enrolled_36: &[ZeroRetrainEntityCard],
    cross_4: &[ZeroRetrainEntityCard],
) -> Result<OovStageATokenAudit> {
    let mut stage_a_set = BTreeSet::new();
    let mut stage_a_max_len = 0usize;
    for c in stage_a_dummies {
        for txt in [&c.clause_en, &c.clause_ko] {
            let ids = tokenizer.encode(txt, false)?;
            stage_a_max_len = stage_a_max_len.max(ids.len());
            for id in ids {
                stage_a_set.insert(id);
            }
        }
    }
    let mut all_36_set = BTreeSet::new();
    for c in enrolled_36 {
        for txt in [&c.clause_en, &c.clause_ko] {
            for id in tokenizer.encode(txt, false)? {
                all_36_set.insert(id);
            }
        }
    }
    let mut cross_4_set = BTreeSet::new();
    let mut cross_max_len = 0usize;
    for c in cross_4 {
        for txt in [&c.clause_en, &c.clause_ko] {
            let ids = tokenizer.encode(txt, false)?;
            cross_max_len = cross_max_len.max(ids.len());
            for id in ids {
                cross_4_set.insert(id);
            }
        }
    }
    let oov_36 = all_36_set
        .iter()
        .filter(|id| !stage_a_set.contains(id))
        .count();
    let oov_c4 = cross_4_set
        .iter()
        .filter(|id| !stage_a_set.contains(id))
        .count();
    Ok(OovStageATokenAudit {
        stage_a_unique_answer_tokens: stage_a_set.len(),
        enrolled_36_unique_answer_tokens: all_36_set.len(),
        enrolled_36_oov_stage_a_unique_tokens: oov_36,
        enrolled_36_oov_stage_a_pct: (100.0 * oov_36 as f64) / (all_36_set.len().max(1) as f64),
        cross_schema_4_unique_answer_tokens: cross_4_set.len(),
        cross_schema_4_oov_stage_a_unique_tokens: oov_c4,
        cross_schema_4_oov_stage_a_pct: (100.0 * oov_c4 as f64) / (cross_4_set.len().max(1) as f64),
        stage_a_max_clause_tokens: stage_a_max_len,
        cross_schema_max_clause_tokens: cross_max_len,
    })
}

#[derive(Debug, Clone, Serialize)]
struct CrossScenarioBreakdown16 {
    total_passed_of_16: usize,
    cross_schema_oov_of_4: usize,
    cross_lingual_flip_of_4: usize,
    noisy_context_of_4: usize,
    ortho_conversational_of_4: usize,
    sample_outputs: Vec<(String, String)>,
}

fn greedy_decode(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<(String, f64)> {
    let t0 = Instant::now();
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();
    let full_prefix = protocol.render_forced_passthrough_prefix(user_prompt);
    let ids: Vec<i32> = tokenizer
        .encode(&full_prefix, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let eos = model.eos_token_ids();
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    let sample_last = |logits: &mlxcel_core::MlxArray| -> i32 {
        let sh = mlxcel_core::array_shape(logits);
        let lt = (sh[1] - 1).max(0);
        let row = mlxcel_core::slice(logits, &[0, lt, 0], &[1, lt + 1, sh[2]]);
        let am = mlxcel_core::astype(&mlxcel_core::argmax(&row, -1, false), dtype::INT32);
        mlxcel_core::eval(&am);
        let b = mlxcel_core::array_to_raw_bytes(&am);
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };
    let mut tok = sample_last(&lg);
    let mut out_u32 = Vec::with_capacity(max_tokens);
    for step in 0..max_tokens {
        if eos.contains(&tok) {
            break;
        }
        out_u32.push(tok as u32);
        let dec = tokenizer.decode(&out_u32, false).unwrap_or_default();
        if protocol.stop_strings().iter().any(|s| dec.contains(s)) {
            break;
        }
        if step + 1 >= max_tokens {
            break;
        }
        let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        tok = sample_last(&s_lg);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut txt = tokenizer.decode(&out_u32, false).unwrap_or_default();
    for stop in protocol.stop_strings() {
        if let Some((b, _)) = txt.split_once(stop) {
            txt = b.to_string();
        }
    }
    Ok((txt.trim().to_string(), ms))
}

fn capture_last_logprobs(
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
struct UniversalPortArmReport {
    arm: String,
    adapted_layers: Vec<usize>,
    num_killpoints: usize,
    extra_kv_tokens: usize,
    retrain_gradient_steps_per_new_fact: usize,
    enrolled_entities_count: usize,
    per_clause_bytes: usize,
    per_bilingual_entity_bytes: usize,
    fact_bank_compile_ms: f64,
    port_lora_trainable_params: usize,
    table_trainable_params: usize,
    total_passed_of_24: usize,
    paraphrase_of_8: usize,
    ortho_morph_of_8: usize,
    unseen_synonym_of_8: usize,
    extra_scale_probes_passed_of_8: Option<usize>,
    cross_scenario_oov_16: Option<CrossScenarioBreakdown16>,
    mean_decode_ms: f64,
    general_mean_kl: f64,
    general_max_kl: f64,
    surgical_erase_ocucox_us: Option<f64>,
    ocucox_before_of_3: usize,
    ocucox_after_of_3: Option<usize>,
    siblings_preserved_after_erase_of_21: Option<usize>,
    legacy_train_metrics: Option<NgramPortTrainMetrics>,
    ufkp_stage_a_metrics: Option<UfkpStageAMetrics>,
    sample_outputs: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize)]
struct ModelUniversalPortReport {
    model_slug: String,
    lab: String,
    checkpoint_dir: String,
    architecture: String,
    num_layers: usize,
    hidden_size: usize,
    num_enrolled_ngram_buckets_8: usize,
    num_enrolled_ngram_buckets_32: usize,
    num_enrolled_ngram_buckets_36: usize,
    unseen_probe_routing_of_24: usize,
    cross_scenario_routing_of_16: usize,
    general_false_triggers_of_16: usize,
    oov_stage_a_token_audit: OovStageATokenAudit,
    arms: Vec<UniversalPortArmReport>,
}

#[derive(Debug, Clone, Serialize)]
struct UniversalBenchmarkPayload {
    study: String,
    model: ModelUniversalPortReport,
}

fn eval_cross_scenario_16(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    probes_16: &[KnowledgeProbe],
) -> Result<CrossScenarioBreakdown16> {
    let mut tot = 0usize;
    let mut c_schema = 0usize;
    let mut c_flip = 0usize;
    let mut c_noisy = 0usize;
    let mut c_ortho = 0usize;
    let mut samples = Vec::new();
    for (i, p) in probes_16.iter().enumerate() {
        let (out, _) = greedy_decode(model, tokenizer, protocol, &p.prompt, 54)?;
        let low = out.to_lowercase();
        if low.contains(&p.k1) && low.contains(&p.k2) {
            tot += 1;
            match p.category {
                "cross_schema_oov_4" => c_schema += 1,
                "cross_lingual_flip_4" => c_flip += 1,
                "noisy_context_4" => c_noisy += 1,
                "ortho_conversational_4" => c_ortho += 1,
                _ => {}
            }
        }
        if i == 0 || i == 4 || i == 6 || i == 10 {
            samples.push((p.prompt.clone(), out));
        }
    }
    Ok(CrossScenarioBreakdown16 {
        total_passed_of_16: tot,
        cross_schema_oov_of_4: c_schema,
        cross_lingual_flip_of_4: c_flip,
        noisy_context_of_4: c_noisy,
        ortho_conversational_of_4: c_ortho,
        sample_outputs: samples,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_arm(
    arm_name: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    probes_24: &[KnowledgeProbe],
    extra_scale_probes: Option<&[KnowledgeProbe]>,
    cross_probes_16: Option<&[KnowledgeProbe]>,
    base_general_lps: &[Vec<f32>],
    adapted_layers: &[usize],
    retrain_steps_per_new_fact: usize,
    enrolled_entities_count: usize,
    per_clause_bytes: usize,
    per_bilingual_bytes: usize,
    compile_ms: f64,
    port_params: usize,
    table_params: usize,
    legacy_tm: Option<NgramPortTrainMetrics>,
    ufkp_tm: Option<UfkpStageAMetrics>,
    erase_index: Option<&Arc<CanonicalNgramSlotIndex>>,
) -> Result<UniversalPortArmReport> {
    let mut tot = 0usize;
    let mut para = 0usize;
    let mut ortho = 0usize;
    let mut syn = 0usize;
    let mut ocu_before = 0usize;
    let mut sum_ms = 0.0f64;
    let mut samples = Vec::new();

    for (idx, p) in probes_24.iter().enumerate() {
        let (out, ms) = greedy_decode(model, tokenizer, protocol, &p.prompt, 48)?;
        sum_ms += ms;
        let low = out.to_lowercase();
        let ok = low.contains(&p.k1) && low.contains(&p.k2);
        if ok {
            tot += 1;
            match p.category {
                "paraphrase_8" => para += 1,
                "ortho_morph_8" => ortho += 1,
                "unseen_synonym_8" => syn += 1,
                _ => {}
            }
        }
        if (idx == 2 || idx == 10 || idx == 18) && ok {
            ocu_before += 1;
        }
        if idx == 0 || idx == 10 || idx == 18 {
            samples.push((p.prompt.clone(), out));
        }
    }

    let extra_passed = if let Some(ext_p) = extra_scale_probes {
        let mut ep = 0usize;
        for (ei, p) in ext_p.iter().enumerate() {
            let (out, _) = greedy_decode(model, tokenizer, protocol, &p.prompt, 48)?;
            let low = out.to_lowercase();
            if low.contains(&p.k1) && low.contains(&p.k2) {
                ep += 1;
            }
            if ei == 0 || ei == 4 {
                samples.push((p.prompt.clone(), out));
            }
        }
        Some(ep)
    } else {
        None
    };

    let cross_16_res = if let Some(cp16) = cross_probes_16 {
        Some(eval_cross_scenario_16(model, tokenizer, protocol, cp16)?)
    } else {
        None
    };

    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    for (gi, &gp) in GENERAL_16_PROMPTS.iter().enumerate() {
        let lp = capture_last_logprobs(model, tokenizer, protocol, gp)?;
        let kl = kl_div_lps(&base_general_lps[gi], &lp);
        sum_kl += kl;
        if kl > max_kl {
            max_kl = kl;
        }
    }

    let (erase_us, ocu_after, sib_after) = if let Some(idx_ref) = erase_index {
        let t_e = Instant::now();
        idx_ref.surgical_erase_by_phrase("OcuCox-F");
        let us = t_e.elapsed().as_secs_f64() * 1.0e6;
        let mut oa = 0usize;
        let mut sa = 0usize;
        for (i, p) in probes_24.iter().enumerate() {
            let (out, _) = greedy_decode(model, tokenizer, protocol, &p.prompt, 48)?;
            let low = out.to_lowercase();
            let ok = low.contains(&p.k1) && low.contains(&p.k2);
            if i == 2 || i == 10 || i == 18 {
                if ok {
                    oa += 1;
                }
            } else if ok {
                sa += 1;
            }
        }
        idx_ref.clear_erased();
        (Some(us), Some(oa), Some(sa))
    } else {
        (None, None, None)
    };

    Ok(UniversalPortArmReport {
        arm: arm_name.to_string(),
        adapted_layers: adapted_layers.to_vec(),
        num_killpoints: adapted_layers.len(),
        extra_kv_tokens: 0,
        retrain_gradient_steps_per_new_fact: retrain_steps_per_new_fact,
        enrolled_entities_count,
        per_clause_bytes,
        per_bilingual_entity_bytes: per_bilingual_bytes,
        fact_bank_compile_ms: compile_ms,
        port_lora_trainable_params: port_params,
        table_trainable_params: table_params,
        total_passed_of_24: tot,
        paraphrase_of_8: para,
        ortho_morph_of_8: ortho,
        unseen_synonym_of_8: syn,
        extra_scale_probes_passed_of_8: extra_passed,
        cross_scenario_oov_16: cross_16_res,
        mean_decode_ms: sum_ms / (probes_24.len() as f64),
        general_mean_kl: sum_kl / (GENERAL_16_PROMPTS.len() as f64),
        general_max_kl: max_kl,
        surgical_erase_ocucox_us: erase_us,
        ocucox_before_of_3: ocu_before,
        ocucox_after_of_3: ocu_after,
        siblings_preserved_after_erase_of_21: sib_after,
        legacy_train_metrics: legacy_tm,
        ufkp_stage_a_metrics: ufkp_tm,
        sample_outputs: samples,
    })
}

fn run_model_benchmark(cfg: &TargetModelCfg) -> Result<ModelUniversalPortReport> {
    println!("\n====================================================================");
    println!(
        ">>> [UFKP-v2 ZERO-RETRAIN & CROSS-SCENARIO BENCH] {} ({})",
        cfg.slug, cfg.arch_desc
    );
    println!("====================================================================");
    unsafe {
        std::env::set_var("MLXCEL_KEEP_BF16", "1");
    }
    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    mlxcel_core::memory::set_memory_limit(MEM_HARD_LIMIT_BYTES);
    mlxcel_core::memory::reset_peak_memory();

    let model_path = Path::new(cfg.dir);
    if !model_path.exists() {
        bail!("Missing checkpoint directory {}", cfg.dir);
    }
    let (model, tokenizer) = mlxcel::load_model(model_path)?;
    enforce_memory_hygiene("after_model_load");

    let (ents_8, zr_cards_8, distractors, qas_48) = build_target_8_entities_and_curriculum();
    let (extra_specs_24, extra_cards_24, extra_probes_8) =
        build_extra_24_scale_entities_and_8_probes();
    let (cross_specs_4, cross_cards_4, cross_probes_16) =
        build_cross_scenario_oov_4_entities_and_16_probes();
    let (pre_ents, dummy_zr_cards, pre_dists, pre_legacy_qas, stage_a_qas) =
        build_disjoint_precalib_16_entities();

    let mut ents_32 = ents_8.clone();
    ents_32.extend(extra_specs_24);
    let mut zr_cards_32 = zr_cards_8.clone();
    zr_cards_32.extend(extra_cards_24);

    let mut ents_36 = ents_32.clone();
    ents_36.extend(cross_specs_4);
    let mut zr_cards_36 = zr_cards_32.clone();
    zr_cards_36.extend(cross_cards_4.clone());

    let oov_audit =
        compute_oov_stage_a_audit(&tokenizer, &dummy_zr_cards, &zr_cards_36, &cross_cards_4)?;
    println!(
        "  [OOV-StageA Token Audit] StageA_vocab={} | Enrolled36_OOV={}/{} ({:.1}%) | CrossSchema4_OOV={}/{} ({:.1}%) | ClauseLen StageA_max={} -> Cross_max={}",
        oov_audit.stage_a_unique_answer_tokens,
        oov_audit.enrolled_36_oov_stage_a_unique_tokens,
        oov_audit.enrolled_36_unique_answer_tokens,
        oov_audit.enrolled_36_oov_stage_a_pct,
        oov_audit.cross_schema_4_oov_stage_a_unique_tokens,
        oov_audit.cross_schema_4_unique_answer_tokens,
        oov_audit.cross_schema_4_oov_stage_a_pct,
        oov_audit.stage_a_max_clause_tokens,
        oov_audit.cross_schema_max_clause_tokens
    );

    let index_8 = CanonicalNgramSlotIndex::compile(
        &tokenizer,
        &ents_8,
        &distractors,
        adaptive_two_bucket_tau_hit(ents_8.len(), distractors.len()),
    );
    let index_32 = CanonicalNgramSlotIndex::compile(
        &tokenizer,
        &ents_32,
        &distractors,
        adaptive_two_bucket_tau_hit(ents_32.len(), distractors.len()),
    );
    let index_36 = CanonicalNgramSlotIndex::compile(
        &tokenizer,
        &ents_36,
        &distractors,
        adaptive_two_bucket_tau_hit(ents_36.len(), distractors.len()),
    );
    let probes_24 = build_24_unseen_knowledge_probes();

    let mut false_general_triggers = 0usize;
    for &gp in GENERAL_16_PROMPTS {
        let pref = cfg.protocol.render_forced_passthrough_prefix(gp);
        let ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        if index_8.compute_causal_slot_activations(&ids).1
            || index_32.compute_causal_slot_activations(&ids).1
            || index_36.compute_causal_slot_activations(&ids).1
        {
            false_general_triggers += 1;
        }
    }
    let mut probe_routed = 0usize;
    for (p_i, p) in probes_24.iter().enumerate() {
        let expected_slot = p_i % 8;
        let pref = cfg.protocol.render_forced_passthrough_prefix(&p.prompt);
        let ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let (alpha, nz) = index_8.compute_causal_slot_activations(&ids);
        if nz {
            let last_row = &alpha[(ids.len() - 1) * 8..ids.len() * 8];
            let mut best_s = 0usize;
            for s in 1..8 {
                if last_row[s] > last_row[best_s] {
                    best_s = s;
                }
            }
            if best_s == expected_slot && last_row[best_s] > 0.5 {
                probe_routed += 1;
            }
        }
    }
    let mut cross_routed = 0usize;
    for p in &cross_probes_16 {
        let pref = cfg.protocol.render_forced_passthrough_prefix(&p.prompt);
        let ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        if index_36.compute_causal_slot_activations(&ids).1 {
            cross_routed += 1;
        }
    }
    println!(
        "  [CanonicalIndex] buckets=(8:{}, 32:{}, 36:{}) | routing_24={}/24 | cross_routing_16={}/16 | general_false_triggers={}/16",
        index_8.num_enrolled_buckets(),
        index_32.num_enrolled_buckets(),
        index_36.num_enrolled_buckets(),
        probe_routed,
        cross_routed,
        false_general_triggers
    );

    let mut base_general_lps = Vec::with_capacity(GENERAL_16_PROMPTS.len());
    for &gp in GENERAL_16_PROMPTS {
        base_general_lps.push(capture_last_logprobs(&model, &tokenizer, cfg.protocol, gp)?);
    }

    let mut arms = Vec::new();

    // Arm A0: Frozen Base (also evaluates `cross_probes_16` to confirm `0/16` base knowledge!)
    let a0 = evaluate_arm(
        "A0_Frozen_Base",
        &model,
        &tokenizer,
        cfg.protocol,
        &probes_24,
        None,
        Some(&cross_probes_16),
        &base_general_lps,
        &[],
        0,
        0,
        0,
        0,
        0.0,
        0,
        0,
        None,
        None,
        None,
    )?;
    println!(
        "  [{}] Recall={}/24 | CrossScenario={}/16 | max_KL={:.8}",
        a0.arm,
        a0.total_passed_of_24,
        a0.cross_scenario_oov_16
            .as_ref()
            .map_or(0, |c| c.total_passed_of_16),
        a0.general_max_kl
    );
    arms.push(a0);

    // Optional Full Kill-Point Sweep (`A1`, `A3`, `A4`, `A5`) on `Qwen4-35B-A3B`
    if cfg.run_full_killpoint_sweep {
        let port_rank = 128usize;
        let steps_joint = 96usize;
        let lr_port = 1.3e-3f32;
        let lr_tbl_weak = 5.0e-3f32;
        let lr_tbl_heavy = 8.5e-3f32;
        let scale_2tap = 0.38f32;
        let scale_3tap = 0.34f32;

        // A1: 2-Tap Static WeakNorm NoGate (512 B/fact)
        {
            let layout = NgramPortLayout::new(
                cfg.hidden_size,
                port_rank,
                ents_8.len(),
                &cfg.kill_2tap,
                scale_2tap,
                NgramPortModulationMode::StaticAdditiveNoContextGate,
            );
            let init = layout.init_theta(20261223);
            let (_th, th_arr, tm) = train_universal_ngram_lora_port(
                &model,
                &tokenizer,
                &index_8,
                &layout,
                &init,
                NgramPortTrainRegime::JointPortAndNgramTable,
                &qas_48,
                steps_joint,
                6,
                lr_port,
                lr_tbl_weak,
            )?;
            let (l0, lf) = (tm.initial_loss, tm.final_loss);
            let _g = unsafe { enter_inference_port_scope(&th_arr, &layout, Arc::clone(&index_8)) };
            let rep = evaluate_arm(
                "A1_KillPoint_2Tap_StaticWeakNorm_NoGate_512B",
                &model,
                &tokenizer,
                cfg.protocol,
                &probes_24,
                None,
                None,
                &base_general_lps,
                &cfg.kill_2tap,
                steps_joint,
                ents_8.len(),
                layout.per_slot_bf16_bytes(),
                layout.per_slot_bf16_bytes(),
                tm.train_vjp_sec * 1000.0,
                tm.port_trainable_params,
                tm.ngram_table_trainable_params,
                Some(tm),
                None,
                None,
            )?;
            drop(_g);
            drop(th_arr);
            println!(
                "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, syn={}/8) | max_KL={:.8}",
                rep.arm,
                l0,
                lf,
                rep.total_passed_of_24,
                rep.paraphrase_of_8,
                rep.ortho_morph_of_8,
                rep.unseen_synonym_of_8,
                rep.general_max_kl
            );
            arms.push(rep);
            enforce_memory_hygiene("after_Qwen4_A1");
        }

        // A3: 2-Tap DualHub HeavyNorm (512 B/fact)
        {
            let layout = NgramPortLayout::new(
                cfg.hidden_size,
                port_rank,
                ents_8.len(),
                &cfg.kill_2tap,
                scale_2tap,
                NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
            );
            let init = layout.init_theta(20261226);
            let (_th, th_arr, tm) = train_universal_ngram_lora_port(
                &model,
                &tokenizer,
                &index_8,
                &layout,
                &init,
                NgramPortTrainRegime::JointPortAndNgramTable,
                &qas_48,
                steps_joint,
                6,
                lr_port,
                lr_tbl_heavy,
            )?;
            let (l0, lf) = (tm.initial_loss, tm.final_loss);
            let _g = unsafe { enter_inference_port_scope(&th_arr, &layout, Arc::clone(&index_8)) };
            let rep = evaluate_arm(
                "A3_KillPoint_2Tap_DualHub_HeavyNorm_512B",
                &model,
                &tokenizer,
                cfg.protocol,
                &probes_24,
                None,
                None,
                &base_general_lps,
                &cfg.kill_2tap,
                steps_joint,
                ents_8.len(),
                layout.per_slot_bf16_bytes(),
                layout.per_slot_bf16_bytes(),
                tm.train_vjp_sec * 1000.0,
                tm.port_trainable_params,
                tm.ngram_table_trainable_params,
                Some(tm),
                None,
                Some(&index_8),
            )?;
            drop(_g);
            drop(th_arr);
            println!(
                "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, syn={}/8) | Erase: {}->{} ({:.1}us)",
                rep.arm,
                l0,
                lf,
                rep.total_passed_of_24,
                rep.paraphrase_of_8,
                rep.ortho_morph_of_8,
                rep.unseen_synonym_of_8,
                rep.ocucox_before_of_3,
                rep.ocucox_after_of_3.unwrap_or(99),
                rep.surgical_erase_ocucox_us.unwrap_or(0.0)
            );
            arms.push(rep);
            enforce_memory_hygiene("after_Qwen4_A3");
        }

        // A4: 3-Tap TriHub HeavyNorm Joint Port+Table (768 B/fact)
        {
            let layout = NgramPortLayout::new(
                cfg.hidden_size,
                port_rank,
                ents_8.len(),
                &cfg.kill_3tap,
                scale_3tap,
                NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
            );
            let init = layout.init_theta(20261227);
            let (_th, th_arr, tm) = train_universal_ngram_lora_port(
                &model,
                &tokenizer,
                &index_8,
                &layout,
                &init,
                NgramPortTrainRegime::JointPortAndNgramTable,
                &qas_48,
                steps_joint,
                6,
                lr_port,
                lr_tbl_heavy,
            )?;
            let (l0, lf) = (tm.initial_loss, tm.final_loss);
            let _g = unsafe { enter_inference_port_scope(&th_arr, &layout, Arc::clone(&index_8)) };
            let rep = evaluate_arm(
                "A4_KillPoint_3Tap_TriHub_HeavyNorm_768B",
                &model,
                &tokenizer,
                cfg.protocol,
                &probes_24,
                None,
                None,
                &base_general_lps,
                &cfg.kill_3tap,
                steps_joint,
                ents_8.len(),
                layout.per_slot_bf16_bytes(),
                layout.per_slot_bf16_bytes(),
                tm.train_vjp_sec * 1000.0,
                tm.port_trainable_params,
                tm.ngram_table_trainable_params,
                Some(tm),
                None,
                Some(&index_8),
            )?;
            drop(_g);
            drop(th_arr);
            println!(
                "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, syn={}/8) | Erase: {}->{} ({:.1}us)",
                rep.arm,
                l0,
                lf,
                rep.total_passed_of_24,
                rep.paraphrase_of_8,
                rep.ortho_morph_of_8,
                rep.unseen_synonym_of_8,
                rep.ocucox_before_of_3,
                rep.ocucox_after_of_3.unwrap_or(99),
                rep.surgical_erase_ocucox_us.unwrap_or(0.0)
            );
            arms.push(rep);
            enforce_memory_hygiene("after_Qwen4_A4");
        }

        // A5: Legacy Rank-128 Frozen Port + Table-Only Optimization (768 B/fact)
        {
            let pre_idx = CanonicalNgramSlotIndex::compile(
                &tokenizer,
                &pre_ents,
                &pre_dists,
                adaptive_two_bucket_tau_hit(pre_ents.len(), pre_dists.len()),
            );
            let pre_layout = NgramPortLayout::new(
                cfg.hidden_size,
                port_rank,
                pre_ents.len(),
                &cfg.kill_3tap,
                scale_3tap,
                NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
            );
            let pre_init = pre_layout.init_theta(20261229);
            let (pre_th, pre_arr, _pre_tm) = train_universal_ngram_lora_port(
                &model,
                &tokenizer,
                &pre_idx,
                &pre_layout,
                &pre_init,
                NgramPortTrainRegime::JointPortAndNgramTable,
                &pre_legacy_qas,
                72,
                8,
                lr_port,
                lr_tbl_heavy,
            )?;
            drop(pre_arr);
            mlxcel_core::memory::clear_cache();

            let tgt_layout = NgramPortLayout::new(
                cfg.hidden_size,
                port_rank,
                ents_8.len(),
                &cfg.kill_3tap,
                scale_3tap,
                NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
            );
            let mut tgt_init = tgt_layout.init_theta(20261231);
            tgt_init[..tgt_layout.table_offset]
                .copy_from_slice(&pre_th[..pre_layout.table_offset]);

            let (_th, th_arr, tm) = train_universal_ngram_lora_port(
                &model,
                &tokenizer,
                &index_8,
                &tgt_layout,
                &tgt_init,
                NgramPortTrainRegime::FrozenPortNgramTableOnly,
                &qas_48,
                112,
                6,
                0.0,
                1.4e-2,
            )?;
            let (l0, lf) = (tm.initial_loss, tm.final_loss);
            let _g =
                unsafe { enter_inference_port_scope(&th_arr, &tgt_layout, Arc::clone(&index_8)) };
            let rep = evaluate_arm(
                "A5_FrozenKillPointPort_TableOnly_PlugIn_768B",
                &model,
                &tokenizer,
                cfg.protocol,
                &probes_24,
                None,
                None,
                &base_general_lps,
                &cfg.kill_3tap,
                112,
                ents_8.len(),
                tgt_layout.per_slot_bf16_bytes(),
                tgt_layout.per_slot_bf16_bytes(),
                tm.train_vjp_sec * 1000.0,
                0,
                tm.ngram_table_trainable_params,
                Some(tm),
                None,
                None,
            )?;
            drop(_g);
            drop(th_arr);
            println!(
                "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, syn={}/8)",
                rep.arm,
                l0,
                lf,
                rep.total_passed_of_24,
                rep.paraphrase_of_8,
                rep.ortho_morph_of_8,
                rep.unseen_synonym_of_8
            );
            arms.push(rep);
            enforce_memory_hygiene("after_Qwen4_A5");
        }
    }

    // =========================================================================
    // STAGE-A ONE-TIME UNIVERSAL PORT CALIBRATION (`UFKP-v2`) ON 16 DISJOINT DUMMIES
    // Followed by `100%` Frozen Port + `0`-Gradient-Step Enrollment (`A6`, `A7`, & `A8`)!
    // =========================================================================
    let ufkp_layout = UfkpPortLayout::new(&cfg.kill_3tap, cfg.hidden_size, 64, 64, 64);
    let stage_a_steps = if cfg.hidden_size >= 5000 {
        88usize
    } else if cfg.hidden_size >= 3000 {
        112usize
    } else {
        88usize
    };
    let stage_a_lr = if cfg.hidden_size >= 5000 {
        1.15e-3f32
    } else if cfg.hidden_size >= 3000 {
        1.6e-3f32
    } else {
        1.6e-3f32
    };
    println!(
        "  [UFKP-v2 Stage-A] Calibrating universal frozen port ONCE on 16 disjoint dummy entities (taps={:?}, params={}, steps={})...",
        cfg.kill_3tap, ufkp_layout.total_params, stage_a_steps
    );
    let (_ufkp_vec, ufkp_frozen_arr, stage_a_tm) = calibrate_universal_zero_retrain_port_once(
        &model,
        &tokenizer,
        cfg.protocol,
        &ufkp_layout,
        &dummy_zr_cards,
        &stage_a_qas,
        stage_a_steps,
        8,
        stage_a_lr,
        20261235,
    )?;
    println!(
        "  [UFKP-v2 Stage-A Done] loss {:.3} -> {:.4} | trunk_cache={:.1}s | vjp={:.1}s (PORT NOW 100% FROZEN!)",
        stage_a_tm.initial_loss,
        stage_a_tm.final_loss,
        stage_a_tm.trunk_cache_sec,
        stage_a_tm.train_vjp_sec
    );
    enforce_memory_hygiene("after_UFKPv2_StageA");

    // Arm A6: `100%` Frozen Port + `8` Unseen Target Entities Enrolled with `0` Gradient Steps!
    {
        let bank_8 = compile_zero_retrain_fact_bank(
            &model,
            &tokenizer,
            cfg.protocol,
            &ufkp_layout,
            &ufkp_frozen_arr,
            &zr_cards_8,
        )?;
        println!(
            "  [UFKP-v2 A6 Fact Enrollment] 8 unseen entities compiled in {:.1} ms (0 gradient steps! {} B/clause, {} B/bilingual entity)",
            bank_8.compile_ms_total,
            bank_8.mean_bytes_per_clause,
            bank_8.mean_bytes_per_bilingual_entity
        );
        let _g = unsafe {
            enter_frozen_zero_retrain_inference_scope(
                &ufkp_frozen_arr,
                &ufkp_layout,
                Arc::clone(&index_8),
                Arc::clone(&bank_8),
            )
        };
        let rep = evaluate_arm(
            "A6_UFKPv2_UniversalFrozenPort_ZeroRetrain_8UnseenFacts",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes_24,
            None,
            None,
            &base_general_lps,
            &cfg.kill_3tap,
            0,
            8,
            bank_8.mean_bytes_per_clause,
            bank_8.mean_bytes_per_bilingual_entity,
            bank_8.compile_ms_total,
            0,
            0,
            None,
            Some(stage_a_tm.clone()),
            Some(&index_8),
        )?;
        drop(_g);
        println!(
            "  [{}] ZERO-RETRAIN Recall={}/24 (para={}/8, ortho={}/8, unseen_syn={}/8) | max_KL={:.8} | Erase OcuCox-F: {}->{} ({:.1}us, siblings={}/21)",
            rep.arm,
            rep.total_passed_of_24,
            rep.paraphrase_of_8,
            rep.ortho_morph_of_8,
            rep.unseen_synonym_of_8,
            rep.general_max_kl,
            rep.ocucox_before_of_3,
            rep.ocucox_after_of_3.unwrap_or(99),
            rep.surgical_erase_ocucox_us.unwrap_or(0.0),
            rep.siblings_preserved_after_erase_of_21.unwrap_or(0)
        );
        arms.push(rep);
        enforce_memory_hygiene("after_UFKPv2_A6");
    }

    // Arm A7: `100%` Frozen Port + `32` Unseen Entities (`8` target + `24` scale facts) with `0` Gradient Steps!
    {
        let bank_32 = compile_zero_retrain_fact_bank(
            &model,
            &tokenizer,
            cfg.protocol,
            &ufkp_layout,
            &ufkp_frozen_arr,
            &zr_cards_32,
        )?;
        println!(
            "  [UFKP-v2 A7 32-Fact Scale Enrollment] 32 unseen entities compiled in {:.1} ms (0 gradient steps! {:.1} ms/entity)",
            bank_32.compile_ms_total,
            bank_32.compile_ms_total / 32.0
        );
        let _g = unsafe {
            enter_frozen_zero_retrain_inference_scope(
                &ufkp_frozen_arr,
                &ufkp_layout,
                Arc::clone(&index_32),
                Arc::clone(&bank_32),
            )
        };
        let rep = evaluate_arm(
            "A7_UFKPv2_UniversalFrozenPort_ZeroRetrain_32Facts_Scale",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes_24,
            Some(&extra_probes_8),
            None,
            &base_general_lps,
            &cfg.kill_3tap,
            0,
            32,
            bank_32.mean_bytes_per_clause,
            bank_32.mean_bytes_per_bilingual_entity,
            bank_32.compile_ms_total,
            0,
            0,
            None,
            Some(stage_a_tm.clone()),
            None,
        )?;
        drop(_g);
        println!(
            "  [{}] 32-FACT ZERO-RETRAIN Recall={}/24 | ExtraScaleProbes={}/8 | max_KL={:.8}",
            rep.arm,
            rep.total_passed_of_24,
            rep.extra_scale_probes_passed_of_8.unwrap_or(0),
            rep.general_max_kl
        );
        arms.push(rep);
        enforce_memory_hygiene("after_UFKPv2_A7");
    }

    // Arm A8: `100%` Frozen Port + `36` Unseen Entities (`32` + `4` Non-Engineering Cross-Schema Entities)
    // Evaluating `16` Cross-Scenario / Out-of-Calibration-Token (`OOV-StageA`) Probes with `0` Gradient Steps!
    {
        let bank_36 = compile_zero_retrain_fact_bank(
            &model,
            &tokenizer,
            cfg.protocol,
            &ufkp_layout,
            &ufkp_frozen_arr,
            &zr_cards_36,
        )?;
        println!(
            "  [UFKP-v2 A8 36-Fact Cross-Schema OOV Enrollment] 36 unseen entities compiled in {:.1} ms (0 gradient steps!)",
            bank_36.compile_ms_total
        );
        let _g = unsafe {
            enter_frozen_zero_retrain_inference_scope(
                &ufkp_frozen_arr,
                &ufkp_layout,
                Arc::clone(&index_36),
                Arc::clone(&bank_36),
            )
        };
        let rep = evaluate_arm(
            "A8_UFKPv2_CrossDomain_CrossSchema_OOV_ZeroRetrain_36Facts",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes_24,
            Some(&extra_probes_8),
            Some(&cross_probes_16),
            &base_general_lps,
            &cfg.kill_3tap,
            0,
            36,
            bank_36.mean_bytes_per_clause,
            bank_36.mean_bytes_per_bilingual_entity,
            bank_36.compile_ms_total,
            0,
            0,
            None,
            Some(stage_a_tm),
            None,
        )?;
        drop(_g);
        let cs = rep.cross_scenario_oov_16.as_ref().unwrap();
        println!(
            "  [{}] 36-FACT CROSS-SCENARIO OOV Recall24={}/24 | Extra8={}/8 | Cross16={}/16 (schema_oov={}/4, lang_flip={}/4, noisy_ctx={}/4, ortho_conv={}/4) | max_KL={:.8}",
            rep.arm,
            rep.total_passed_of_24,
            rep.extra_scale_probes_passed_of_8.unwrap_or(0),
            cs.total_passed_of_16,
            cs.cross_schema_oov_of_4,
            cs.cross_lingual_flip_of_4,
            cs.noisy_context_of_4,
            cs.ortho_conversational_of_4,
            rep.general_max_kl
        );
        arms.push(rep);
        enforce_memory_hygiene("after_UFKPv2_A8");
    }

    drop(ufkp_frozen_arr);
    drop(model);
    enforce_memory_hygiene("after_model_drop");

    Ok(ModelUniversalPortReport {
        model_slug: cfg.slug.to_string(),
        lab: cfg.lab.to_string(),
        checkpoint_dir: sanitize_home_path(cfg.dir),
        architecture: cfg.arch_desc.to_string(),
        num_layers: cfg.num_layers,
        hidden_size: cfg.hidden_size,
        num_enrolled_ngram_buckets_8: index_8.num_enrolled_buckets(),
        num_enrolled_ngram_buckets_32: index_32.num_enrolled_buckets(),
        num_enrolled_ngram_buckets_36: index_36.num_enrolled_buckets(),
        unseen_probe_routing_of_24: probe_routed,
        cross_scenario_routing_of_16: cross_routed,
        general_false_triggers_of_16: false_general_triggers,
        oov_stage_a_token_audit: oov_audit,
        arms,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_filter: Option<String> = None;
    let mut out_path = PathBuf::from("universal_zero_retrain_ngram_port_results.json");
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_filter = Some(args[i + 1].clone());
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

    let slug = model_filter.unwrap_or_else(|| "qwen3_0_6b_4bit".to_string());
    let cfg = TARGET_MODELS
        .iter()
        .find(|m| m.slug == slug)
        .ok_or_else(|| anyhow::anyhow!("Unknown --model '{slug}'"))?;

    let rep = run_model_benchmark(cfg)?;
    let payload = UniversalBenchmarkPayload {
        study: "UFKP_v2_Universal_Zero_Retrain_Frozen_KillPoint_Ngram_Port_CrossScenario_OOV_and_Qwen4_35B_Suite"
            .to_string(),
        model: rep,
    };
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(&payload)?;
    std::fs::write(&out_path, json)
        .with_context(|| format!("Failed writing {}", out_path.display()))?;
    println!("\n>>> Saved UFKP-v2 JSON report to {}", out_path.display());
    Ok(())
}
