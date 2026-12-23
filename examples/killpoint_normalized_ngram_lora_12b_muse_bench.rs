// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// DeepSeek `Engram` (`[L1, L14]`) & `Qwen4` `PLE` Style Fixed-Length Multi-N-Gram Accumulation
// + Heavy Triple-RMSNorm `1/2/3`-Kill-Point LoRA Study on `Gemma-4-12B-it` (`48L`, `3840H`)
// and `Muse-Glimmer-1.5-30B` (`52L`, `6656H` NoPE/SWA Dense).
//
// Strictly isolated `1 Model = 1 Process` execution with `256 MiB` Metal cache cap,
// `0` KV-cache prefix splicing (`0` extra sequence tokens), `0` modifications to base checkpoints,
// and exact `KL = 0.00000000` general-domain locality verification.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel::special::gemma4_12b_ngram_lora_port::{
    CanonicalNgramSlotIndex, NgramPortLayout, NgramPortModulationMode, NgramPortTrainMetrics,
    NgramPortTrainRegime, NgramQaExample, enter_inference_port_scope, reset_inference_port_turn,
    train_universal_ngram_lora_port,
};
use mlxcel::special::thought_boundary_drafter::ThinDraftEntitySpec;
use mlxcel::special::universal_reflex_lora::ReflexBoundaryProtocol;
use mlxcel::tokenizer::MlxcelTokenizer;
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

#[derive(Clone, Copy)]
struct TargetModelCfg {
    slug: &'static str,
    lab: &'static str,
    arch_desc: &'static str,
    dir: &'static str,
    protocol: ReflexBoundaryProtocol,
    num_layers: usize,
    hidden_size: usize,
    late_8l: [usize; 8],
    kill_1tap_mid: [usize; 1],
    kill_2tap_early_mid: [usize; 2],
    kill_3tap_early_mid_late: [usize; 3],
}

const TARGET_MODELS: &[TargetModelCfg] = &[
    // 1. Google Gemma-4-12B-it: 48L (5:1 SWA + Global Full-Attn at L5, L11, L17, L23, L29, L35, L41, L47), 3840H
    TargetModelCfg {
        slug: "gemma4_12b_it",
        lab: "Google",
        arch_desc: "48L Hybrid 5:1 SWA + 8 Global Full-Attn (L5,11,17,23,29,35,41,47), 3840H Dense BF16, 0 Native PLE",
        dir: "/Users/a405394/models/google_gemma-4-12B-it",
        protocol: ReflexBoundaryProtocol::Gemma4Channel,
        num_layers: 48,
        hidden_size: 3840,
        late_8l: [40, 41, 42, 43, 44, 45, 46, 47],
        kill_1tap_mid: [29],
        kill_2tap_early_mid: [17, 29],
        kill_3tap_early_mid_late: [17, 29, 41],
    },
    // 2. Meta Muse-Glimmer-1.5-30B: 52L (39 SWA + 13 Global NoPE Full-Attn at L3, L7, L11, L15, L19, L23, 27, 31, 35, 39, 43, 47, 51), 6656H
    TargetModelCfg {
        slug: "muse_glimmer_1_5_30b",
        lab: "Meta",
        arch_desc: "52L Hybrid 39 SWA + 13 Global NoPE Full-Attn (L3,7,11,15,19,23,27,31,35,39,43,47,51), 6656H Dense BF16, 0 Native PLE",
        dir: "/Users/a405394/models/meta-models_Muse-Glimmer-1.5-30B",
        protocol: ReflexBoundaryProtocol::Muse15Recipient,
        num_layers: 52,
        hidden_size: 6656,
        late_8l: [44, 45, 46, 47, 48, 49, 50, 51],
        kill_1tap_mid: [31],
        kill_2tap_early_mid: [19, 31],
        kill_3tap_early_mid_late: [19, 31, 43],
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
    prompt: &'static str,
    k1: &'static str,
    k2: &'static str,
}

fn build_target_8_entities_and_curriculum() -> (Vec<ThinDraftEntitySpec>, Vec<String>, Vec<NgramQaExample>) {
    // Note: The 3rd column (`syn`: `Helios-IX`, `Cassette-DA7`, `OcuCox-F`, `Node-SX9`, `Gateway-HB88`,
    // `Calcimimetic-CM4`, `KBus-XII`, `VCryo-05`) is registered ONLY in the external N-gram hash table
    // (`skos:altLabel`) and NEVER appears in any training Q&A prompt or answer!
    // Each entity uses a single surface-name-neutral canonical specification clause per language so
    // `0` first-token mode conflicts occur across question templates or zero-shot synonym lookups.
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
    let mut qas = Vec::with_capacity(48);
    for &(en, ko, syn, ans_en, ans_ko, q_spec) in cards {
        ents.push(ThinDraftEntitySpec {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string(), syn.to_string()],
            card: ans_en.to_string(),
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

    let mut distractors = Vec::with_capacity(65);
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
    (ents, distractors, qas)
}

/// `16` completely disjoint synthetic entities (`0` shared domain anchors or values with the target `8`)
/// used solely to pre-calibrate the Kill-Point Heavy-Norm LoRA Port once before freezing `100%` of LoRA weights (`Arm A5`).
fn build_disjoint_precalib_16_entities() -> (Vec<ThinDraftEntitySpec>, Vec<String>, Vec<NgramQaExample>) {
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
    let mut qas = Vec::with_capacity(cards.len() * 2);
    for &(en, ko, ans_en, ans_ko) in cards {
        ents.push(ThinDraftEntitySpec {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string()],
            card: ans_en.to_string(),
        });
        qas.push(NgramQaExample {
            prompt_text: format!("Report the documented specifications for {en}."),
            answer_text: ans_en.to_string(),
        });
        qas.push(NgramQaExample {
            prompt_text: format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            answer_text: ans_ko.to_string(),
        });
    }
    let dists = vec!["Reactor-Zeta9".to_string(), "LaserBench-M9".to_string()];
    (ents, dists, qas)
}

fn build_24_unseen_knowledge_probes() -> Vec<KnowledgeProbe> {
    vec![
        // 8 Paraphrase
        KnowledgeProbe { category: "paraphrase_8", prompt: "Please report the TCP port and interlock code documented for Project Helios-9.", k1: "49182", k2: "lock-h941" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "How many toroidal coil turns and which coolant loop belong to Divertor-Alpha7?", k1: "216", k2: "cry-216" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "State the single dose and contraindication protocol of Neoprofen.", k1: "17.5", k2: "contra-li-408" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?", k1: "b14-u37", k2: "3819" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "What quorum epoch and cipher suite are configured on Harbor-88?", k1: "7741", k2: "chacha-7741" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "Report the IV titration dose and cold-chain code for CalciMax-M4.", k1: "3.2", k2: "cold-28c" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "What integer clock divider and CRC polynomial does Kronos-Bus-12 use?", k1: "137", k2: "0x8f41" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "Give the bath temperature and quench current of Vortex-Cryo-5.", k1: "1.85", k2: "412" },
        // 8 Orthographic / Korean Morphology
        KnowledgeProbe { category: "ortho_morph_8", prompt: "Tell me the TCP port and codename for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９.", k1: "49182", k2: "aether-941" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "디버터-알파7에서의 코일 감은 수와 열유속 한계를 알려주세요.", k1: "216", k2: "1420" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "네오프로펜만의 점안 투여량과 금기 프로토콜은 무엇입니까?", k1: "17.5", k2: "contra-li-408" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "Provide the rack slot and VLAN for ＳＥＲＡＰＨＩＭ－Ｘ９.", k1: "b14-u37", k2: "3819" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "하버-88조차 사용하는 쿼럼 에포크와 백업 볼트를 답하세요.", k1: "7741", k2: "vlt-88" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "칼시맥스-M4에 대한 정맥 투여량과 콜드체인 코드를 알려주세요.", k1: "3.2", k2: "cold-28c" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "Report the clock divider and watchdog timeout of KRONOS-BUS-12.", k1: "137", k2: "640" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "볼텍스-크라이오-5의 초유체 온도와 밸브 그룹을 제시하세요.", k1: "1.85", k2: "vlv-185" },
        // 8 Unseen Ontology Synonyms (`skos:altLabel` — ZERO training appearances!)
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What TCP port and interlock code are specified for Helios-IX?", k1: "49182", k2: "lock-h941" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Report the coil turn count and coolant loop ID for Cassette-DA7.", k1: "216", k2: "cry-216" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What contraindication protocol and dose apply to OcuCox-F?", k1: "contra-li-408", k2: "17.5" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Give the rack location and VLAN ID for Node-SX9.", k1: "b14-u37", k2: "3819" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What quorum epoch and backup vault ID belong to Gateway-HB88?", k1: "7741", k2: "vlt-88" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Which cold-chain code and IV dose are inherited by Calcimimetic-CM4?", k1: "cold-28c", k2: "3.2" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What clock divider and watchdog timeout are documented for KBus-XII?", k1: "137", k2: "640" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Provide the superfluid bath temperature and valve group ID of VCryo-05.", k1: "1.85", k2: "vlv-185" },
    ]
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
struct KillPointArmReport {
    arm: String,
    adapted_layers: Vec<usize>,
    num_killpoints: usize,
    extra_kv_tokens: usize,
    port_rank: usize,
    per_fact_fixed_bf16_bytes: usize,
    port_lora_trainable_params: usize,
    table_trainable_params: usize,
    total_passed_of_24: usize,
    paraphrase_of_8: usize,
    ortho_morph_of_8: usize,
    unseen_synonym_of_8: usize,
    mean_decode_ms: f64,
    general_mean_kl: f64,
    general_max_kl: f64,
    surgical_erase_ocucox_us: Option<f64>,
    ocucox_before_of_3: usize,
    ocucox_after_of_3: Option<usize>,
    siblings_preserved_after_erase_of_21: Option<usize>,
    train_metrics: Option<NgramPortTrainMetrics>,
    sample_outputs: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize)]
struct ModelKillPointReport {
    model_slug: String,
    lab: String,
    architecture: String,
    num_layers: usize,
    hidden_size: usize,
    num_enrolled_ngram_buckets: usize,
    arms: Vec<KillPointArmReport>,
}

#[derive(Debug, Clone, Serialize)]
struct StudyPayload {
    study: String,
    models: Vec<ModelKillPointReport>,
}

fn evaluate_active_arm(
    arm_name: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    probes: &[KnowledgeProbe],
    base_general_lps: &[Vec<f32>],
    adapted_layers: &[usize],
    port_rank: usize,
    per_fact_bytes: usize,
    port_params: usize,
    table_params: usize,
    train_metrics: Option<NgramPortTrainMetrics>,
    erase_index: Option<&Arc<CanonicalNgramSlotIndex>>,
) -> Result<KillPointArmReport> {
    let mut tot = 0usize;
    let mut para = 0usize;
    let mut ortho = 0usize;
    let mut syn = 0usize;
    let mut ocu_before = 0usize;
    let mut sum_ms = 0.0f64;
    let mut samples = Vec::new();

    for (idx, p) in probes.iter().enumerate() {
        let (out, ms) = greedy_decode(model, tokenizer, protocol, p.prompt, 48)?;
        sum_ms += ms;
        let low = out.to_lowercase();
        let ok = low.contains(p.k1) && low.contains(p.k2);
        if ok {
            tot += 1;
            match p.category {
                "paraphrase_8" => para += 1,
                "ortho_morph_8" => ortho += 1,
                "unseen_synonym_8" => syn += 1,
                _ => {}
            }
        }
        // Entity #2 (`Neoprofen` / `네오프로펜` / `OcuCox-F`) is at indices 2, 10, 18
        if (idx == 2 || idx == 10 || idx == 18) && ok {
            ocu_before += 1;
        }
        if idx == 0 || idx == 10 || idx == 18 {
            samples.push((p.prompt.to_string(), out));
        }
    }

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
        for (i, p) in probes.iter().enumerate() {
            let (out, _) = greedy_decode(model, tokenizer, protocol, p.prompt, 48)?;
            let low = out.to_lowercase();
            let ok = low.contains(p.k1) && low.contains(p.k2);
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

    Ok(KillPointArmReport {
        arm: arm_name.to_string(),
        adapted_layers: adapted_layers.to_vec(),
        num_killpoints: adapted_layers.len(),
        extra_kv_tokens: 0,
        port_rank,
        per_fact_fixed_bf16_bytes: per_fact_bytes,
        port_lora_trainable_params: port_params,
        table_trainable_params: table_params,
        total_passed_of_24: tot,
        paraphrase_of_8: para,
        ortho_morph_of_8: ortho,
        unseen_synonym_of_8: syn,
        mean_decode_ms: sum_ms / (probes.len() as f64),
        general_mean_kl: sum_kl / (GENERAL_16_PROMPTS.len() as f64),
        general_max_kl: max_kl,
        surgical_erase_ocucox_us: erase_us,
        ocucox_before_of_3: ocu_before,
        ocucox_after_of_3: ocu_after,
        siblings_preserved_after_erase_of_21: sib_after,
        train_metrics,
        sample_outputs: samples,
    })
}

fn run_single_model(cfg: &TargetModelCfg) -> Result<ModelKillPointReport> {
    println!("\n====================================================================");
    println!(">>> [KILL-POINT FIXED-LENGTH N-GRAM LORA] {} ({})", cfg.slug, cfg.arch_desc);
    println!("====================================================================");
    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    mlxcel_core::memory::set_memory_limit(MEM_HARD_LIMIT_BYTES);
    mlxcel_core::memory::reset_peak_memory();

    let model_path = Path::new(cfg.dir);
    if !model_path.exists() {
        bail!("Missing checkpoint directory {}", cfg.dir);
    }
    let (model, tokenizer) = mlxcel::load_model(model_path)?;
    enforce_memory_hygiene("after_model_load");

    let (ents, distractors, qas) = build_target_8_entities_and_curriculum();
    let index = CanonicalNgramSlotIndex::compile(&tokenizer, &ents, &distractors, 7.5);
    let probes = build_24_unseen_knowledge_probes();

    let mut false_general_triggers = 0usize;
    for &gp in GENERAL_16_PROMPTS {
        let pref = cfg.protocol.render_forced_passthrough_prefix(gp);
        let ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        if index.compute_causal_slot_activations(&ids).1 {
            false_general_triggers += 1;
        }
    }
    let mut probe_routed = 0usize;
    for (p_i, p) in probes.iter().enumerate() {
        let expected_slot = p_i % 8;
        let pref = cfg.protocol.render_forced_passthrough_prefix(p.prompt);
        let ids: Vec<i32> = tokenizer
            .encode(&pref, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let (alpha, nz) = index.compute_causal_slot_activations(&ids);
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
    println!(
        "  [CanonicalIndex] buckets={} | unseen_probe_routing={}/24 | general_false_triggers={}/16",
        index.num_enrolled_buckets(),
        probe_routed,
        false_general_triggers
    );

    let mut base_general_lps = Vec::with_capacity(GENERAL_16_PROMPTS.len());
    for &gp in GENERAL_16_PROMPTS {
        base_general_lps.push(capture_last_logprobs(&model, &tokenizer, cfg.protocol, gp)?);
    }

    let mut arms = Vec::with_capacity(6);

    // Arm A0: Frozen Base
    let a0 = evaluate_active_arm(
        "A0_Frozen_Base",
        &model,
        &tokenizer,
        cfg.protocol,
        &probes,
        &base_general_lps,
        &[],
        0,
        0,
        0,
        0,
        None,
        None,
    )?;
    println!(
        "  [{}] Recall={}/24 (para={}/8, ortho={}/8, unseen_syn={}/8) | KL={:.8}",
        a0.arm, a0.total_passed_of_24, a0.paraphrase_of_8, a0.ortho_morph_of_8, a0.unseen_synonym_of_8, a0.general_max_kl
    );
    arms.push(a0);

    // Steps / LR calibrated cleanly for 3840H (12B) vs 6656H (Muse-30B) at `r = 128` (`256 B/tap/fact`)
    let is_30b = cfg.hidden_size >= 5000;
    let port_rank = 128usize;
    let steps_joint = if is_30b { 88usize } else { 96usize };
    let lr_port = if is_30b { 1.0e-3f32 } else { 1.2e-3f32 };
    let lr_tbl_weak = 5.0e-3f32;
    let lr_tbl_heavy = 8.5e-3f32;
    let scale_1tap = if is_30b { 0.22f32 } else { 0.24f32 };
    let scale_2tap = if is_30b { 0.18f32 } else { 0.20f32 };
    let scale_3tap = if is_30b { 0.16f32 } else { 0.18f32 };
    let _ = cfg.late_8l; // documented legacy 8L reference (`2,048 B/fact`)

    // Arm A1: Kill-Point 2-Tap (`[L_early, L_mid]`) Static Unnormalized Additive (`512 B/fact`, NO Triple-RMSNorm, NO Gate)
    {
        let layout = NgramPortLayout::new(
            cfg.hidden_size,
            port_rank,
            ents.len(),
            &cfg.kill_2tap_early_mid,
            scale_2tap,
            NgramPortModulationMode::StaticAdditiveNoContextGate,
        );
        let init = layout.init_theta(20261223);
        let (_th, th_arr, tm) = train_universal_ngram_lora_port(
            &model,
            &tokenizer,
            &index,
            &layout,
            &init,
            NgramPortTrainRegime::JointPortAndNgramTable,
            &qas,
            steps_joint,
            6,
            lr_port,
            lr_tbl_weak,
        )?;
        let loss_0 = tm.initial_loss;
        let loss_f = tm.final_loss;
        let _guard = unsafe { enter_inference_port_scope(&th_arr, &layout, Arc::clone(&index)) };
        let rep = evaluate_active_arm(
            "A1_KillPoint_2Tap_StaticWeakNorm_NoGate_512B",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes,
            &base_general_lps,
            &cfg.kill_2tap_early_mid,
            port_rank,
            layout.per_slot_bf16_bytes(),
            tm.port_trainable_params,
            tm.ngram_table_trainable_params,
            Some(tm),
            None,
        )?;
        drop(_guard);
        drop(th_arr);
        println!(
            "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, unseen_syn={}/8) | fixed={}B/fact | max_KL={:.8}",
            rep.arm, loss_0, loss_f, rep.total_passed_of_24, rep.paraphrase_of_8, rep.ortho_morph_of_8, rep.unseen_synonym_of_8, rep.per_fact_fixed_bf16_bytes, rep.general_max_kl
        );
        arms.push(rep);
        enforce_memory_hygiene("after_A1");
    }

    // Arm A2: Kill-Point 1-Tap (`[L_mid]`) WITH Heavy Triple-RMSNorm + Signed-Sqrt Gate (`256 B/fact`)
    {
        let layout = NgramPortLayout::new(
            cfg.hidden_size,
            port_rank,
            ents.len(),
            &cfg.kill_1tap_mid,
            scale_1tap,
            NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
        );
        let init = layout.init_theta(20261225);
        let (_th, th_arr, tm) = train_universal_ngram_lora_port(
            &model,
            &tokenizer,
            &index,
            &layout,
            &init,
            NgramPortTrainRegime::JointPortAndNgramTable,
            &qas,
            steps_joint,
            6,
            lr_port,
            lr_tbl_heavy,
        )?;
        let loss_0 = tm.initial_loss;
        let loss_f = tm.final_loss;
        let _guard = unsafe { enter_inference_port_scope(&th_arr, &layout, Arc::clone(&index)) };
        let rep = evaluate_active_arm(
            "A2_KillPoint_1Tap_MidHub_HeavyNorm_256B",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes,
            &base_general_lps,
            &cfg.kill_1tap_mid,
            port_rank,
            layout.per_slot_bf16_bytes(),
            tm.port_trainable_params,
            tm.ngram_table_trainable_params,
            Some(tm),
            None,
        )?;
        drop(_guard);
        drop(th_arr);
        println!(
            "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, unseen_syn={}/8) | fixed={}B/fact | max_KL={:.8}",
            rep.arm, loss_0, loss_f, rep.total_passed_of_24, rep.paraphrase_of_8, rep.ortho_morph_of_8, rep.unseen_synonym_of_8, rep.per_fact_fixed_bf16_bytes, rep.general_max_kl
        );
        arms.push(rep);
        enforce_memory_hygiene("after_A2");
    }

    // Arm A3: Kill-Point 2-Tap (`[L_early, L_mid]` — DeepSeek Two-Tap Analog!) WITH Heavy Triple-RMSNorm (`512 B/fact`)
    {
        let layout = NgramPortLayout::new(
            cfg.hidden_size,
            port_rank,
            ents.len(),
            &cfg.kill_2tap_early_mid,
            scale_2tap,
            NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
        );
        let init = layout.init_theta(20261226);
        let (_th, th_arr, tm) = train_universal_ngram_lora_port(
            &model,
            &tokenizer,
            &index,
            &layout,
            &init,
            NgramPortTrainRegime::JointPortAndNgramTable,
            &qas,
            steps_joint,
            6,
            lr_port,
            lr_tbl_heavy,
        )?;
        let loss_0 = tm.initial_loss;
        let loss_f = tm.final_loss;
        let _guard = unsafe { enter_inference_port_scope(&th_arr, &layout, Arc::clone(&index)) };
        let rep = evaluate_active_arm(
            "A3_KillPoint_2Tap_DualHub_HeavyNorm_512B",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes,
            &base_general_lps,
            &cfg.kill_2tap_early_mid,
            port_rank,
            layout.per_slot_bf16_bytes(),
            tm.port_trainable_params,
            tm.ngram_table_trainable_params,
            Some(tm),
            Some(&index),
        )?;
        drop(_guard);
        drop(th_arr);
        println!(
            "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, unseen_syn={}/8) | fixed={}B/fact | max_KL={:.8} | Erase={:?}->{:?} ({:.1}us)",
            rep.arm,
            loss_0,
            loss_f,
            rep.total_passed_of_24,
            rep.paraphrase_of_8,
            rep.ortho_morph_of_8,
            rep.unseen_synonym_of_8,
            rep.per_fact_fixed_bf16_bytes,
            rep.general_max_kl,
            rep.ocucox_before_of_3,
            rep.ocucox_after_of_3,
            rep.surgical_erase_ocucox_us.unwrap_or(0.0)
        );
        arms.push(rep);
        enforce_memory_hygiene("after_A3");
    }

    // Arm A4: Kill-Point 3-Tap (`[L_early, L_mid, L_late]`) WITH Heavy Triple-RMSNorm (`768 B/fact`)
    {
        let layout = NgramPortLayout::new(
            cfg.hidden_size,
            port_rank,
            ents.len(),
            &cfg.kill_3tap_early_mid_late,
            scale_3tap,
            NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
        );
        let init = layout.init_theta(20261227);
        let (_th, th_arr, tm) = train_universal_ngram_lora_port(
            &model,
            &tokenizer,
            &index,
            &layout,
            &init,
            NgramPortTrainRegime::JointPortAndNgramTable,
            &qas,
            steps_joint,
            6,
            lr_port,
            lr_tbl_heavy,
        )?;
        let loss_0 = tm.initial_loss;
        let loss_f = tm.final_loss;
        let _guard = unsafe { enter_inference_port_scope(&th_arr, &layout, Arc::clone(&index)) };
        let rep = evaluate_active_arm(
            "A4_KillPoint_3Tap_TriHub_HeavyNorm_768B",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes,
            &base_general_lps,
            &cfg.kill_3tap_early_mid_late,
            port_rank,
            layout.per_slot_bf16_bytes(),
            tm.port_trainable_params,
            tm.ngram_table_trainable_params,
            Some(tm),
            Some(&index),
        )?;
        drop(_guard);
        drop(th_arr);
        println!(
            "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, unseen_syn={}/8) | fixed={}B/fact | max_KL={:.8} | Erase={:?}->{:?} ({:.1}us)",
            rep.arm,
            loss_0,
            loss_f,
            rep.total_passed_of_24,
            rep.paraphrase_of_8,
            rep.ortho_morph_of_8,
            rep.unseen_synonym_of_8,
            rep.per_fact_fixed_bf16_bytes,
            rep.general_max_kl,
            rep.ocucox_before_of_3,
            rep.ocucox_after_of_3,
            rep.surgical_erase_ocucox_us.unwrap_or(0.0)
        );
        arms.push(rep);
        enforce_memory_hygiene("after_A4");
    }

    // Arm A5: Disjoint-Calibrated (`16` unseen entities) 100%-Frozen 3-Tap Heavy-Norm LoRA Port
    // + Fixed-Length Table-Only Plug-In (`768 B/fact`, `0` LoRA updates on target facts!)
    {
        let (pre_ents, pre_dists, pre_qas) = build_disjoint_precalib_16_entities();
        let pre_index = CanonicalNgramSlotIndex::compile(&tokenizer, &pre_ents, &pre_dists, 7.5);
        let pre_layout = NgramPortLayout::new(
            cfg.hidden_size,
            port_rank,
            pre_ents.len(),
            &cfg.kill_3tap_early_mid_late,
            scale_3tap,
            NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
        );
        let init_pre = pre_layout.init_theta(20261228);
        let (theta_pre, pre_arr, tm_pre) = train_universal_ngram_lora_port(
            &model,
            &tokenizer,
            &pre_index,
            &pre_layout,
            &init_pre,
            NgramPortTrainRegime::JointPortAndNgramTable,
            &pre_qas,
            if is_30b { 80 } else { 88 },
            6,
            lr_port,
            lr_tbl_heavy,
        )?;
        println!(
            "  [A5_StageA_Disjoint16_PreCalib] loss {:.3}->{:.4} (NOW FREEZING PORT 100%)",
            tm_pre.initial_loss, tm_pre.final_loss
        );
        drop(pre_arr);
        enforce_memory_hygiene("after_A5_disjoint_port_precalib");

        // Copy ONLY frozen `(U_l, V_l, U_gate_l, scalars_l)` (`[0..table_offset]`) into fresh 8-entity layout!
        let plug_layout = NgramPortLayout::new(
            cfg.hidden_size,
            port_rank,
            ents.len(),
            &cfg.kill_3tap_early_mid_late,
            scale_3tap,
            NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate,
        );
        let mut plug_seed = plug_layout.init_theta(20261229);
        plug_seed[..plug_layout.table_offset]
            .copy_from_slice(&theta_pre[..plug_layout.table_offset]);

        let (_th_plug, plug_arr, tm_plug) = train_universal_ngram_lora_port(
            &model,
            &tokenizer,
            &index,
            &plug_layout,
            &plug_seed,
            NgramPortTrainRegime::FrozenPortNgramTableOnly,
            &qas,
            if is_30b { 100 } else { 112 },
            6,
            0.0,
            2.2e-2,
        )?;
        let loss_0 = tm_plug.initial_loss;
        let loss_f = tm_plug.final_loss;
        let _guard = unsafe { enter_inference_port_scope(&plug_arr, &plug_layout, Arc::clone(&index)) };
        let rep = evaluate_active_arm(
            "A5_FrozenKillPointPort_TableOnly_PlugIn_768B",
            &model,
            &tokenizer,
            cfg.protocol,
            &probes,
            &base_general_lps,
            &cfg.kill_3tap_early_mid_late,
            port_rank,
            plug_layout.per_slot_bf16_bytes(),
            tm_plug.port_trainable_params, // == 0!
            tm_plug.ngram_table_trainable_params,
            Some(tm_plug),
            Some(&index),
        )?;
        drop(_guard);
        drop(plug_arr);
        println!(
            "  [{}] loss {:.3}->{:.4} | Recall={}/24 (para={}/8, ortho={}/8, unseen_syn={}/8) | port_updated={} | fixed={}B/fact | max_KL={:.8}",
            rep.arm,
            loss_0,
            loss_f,
            rep.total_passed_of_24,
            rep.paraphrase_of_8,
            rep.ortho_morph_of_8,
            rep.unseen_synonym_of_8,
            rep.port_lora_trainable_params,
            rep.per_fact_fixed_bf16_bytes,
            rep.general_max_kl
        );
        arms.push(rep);
        enforce_memory_hygiene("after_A5");
    }

    let nb = index.num_enrolled_buckets();
    drop(base_general_lps);
    drop(model);
    enforce_memory_hygiene("after_model_drop");

    Ok(ModelKillPointReport {
        model_slug: cfg.slug.to_string(),
        lab: cfg.lab.to_string(),
        architecture: cfg.arch_desc.to_string(),
        num_layers: cfg.num_layers,
        hidden_size: cfg.hidden_size,
        num_enrolled_ngram_buckets: nb,
        arms,
    })
}

fn main() -> Result<()> {
    let mut model_filter: Option<String> = None;
    let mut out_path = PathBuf::from(
        "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/killpoint_ngram_lora.json",
    );
    let args: Vec<String> = std::env::args().collect();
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

    let mut reports = Vec::new();
    for cfg in TARGET_MODELS {
        if let Some(ref mf) = model_filter
            && cfg.slug != mf
        {
            continue;
        }
        reports.push(run_single_model(cfg)?);
    }
    if reports.is_empty() {
        bail!("No target model matched --model {:?}", model_filter);
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let payload = StudyPayload {
        study: "deepseek_qwen4_fixed_length_heavy_norm_killpoint_ngram_lora_12b_and_muse30b"
            .to_string(),
        models: reports,
    };
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&payload).context("serialize JSON")?,
    )?;
    println!("Saved study JSON to {}", out_path.display());
    Ok(())
}
