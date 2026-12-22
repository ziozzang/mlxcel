// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// `Gemma-4-12B-it` (`48` Layers, `H = 3840`, `0` Native PLE, `0` SharedKvHub)
// Pure Model-Forward-Pass N-Gram Knowledge Injection via Synthetic PLE `NgramPortLoRA`:
// 5-Arm Head-to-Head Study (`Base`, `StaticAdditive N-Gram`, `Unconditional Standard LoRA`,
// `Frozen Pre-Calibrated Port + N-Gram-Table-Only [2.0 KB/fact]`, and
// `Joint Bilinear Hadamard NgramPortLoRA + Canonical Multi-Head N-Gram Table [2.0 KB/fact]`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel::special::external_engram::mount_external_engram;
use mlxcel::special::gemma4_12b_ngram_lora_port::{
    CanonicalNgramSlotIndex, NgramPortLayout, NgramPortModulationMode, NgramPortTrainMetrics,
    NgramPortTrainRegime, NgramQaExample, enter_inference_port_scope,
    export_ngram_port_and_table_cartridge, reset_inference_port_turn, train_gemma4_ngram_lora_port,
};
use mlxcel::special::thought_boundary_drafter::ThinDraftEntitySpec;
use mlxcel::special::universal_reflex_lora::{
    ReflexBoundaryProtocol, SegmentedTrajectory, UniversalReflexTrainMetrics, encode_trajectory,
    init_zero_b_theta_for_active_targets, load_readonly_model_with_auto_lora,
    parse_layer_and_module_kind, snapshot_source_model_dir, train_custom_masked_reflex_cartridge,
    verify_source_model_untouched,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::dtype;
use mlxcel_core::runtime_lora::TracedLoraThetaGuard;
use serde::Serialize;

const MODEL_DIR: &str = "/Users/a405394/models/google_gemma-4-12B-it";
const EXPORT_DIR: &str = "/Users/a405394/models/ReflexLoRA-Cartridges/gemma4_12b_it/ngram_port_lora";

fn build_8_eval_entities_and_64_distractors() -> (Vec<ThinDraftEntitySpec>, Vec<String>) {
    let entities = vec![
        ThinDraftEntitySpec {
            primary_anchor: "Project Helios-9".to_string(),
            aliases: vec!["헬리오스-9".to_string(), "Helios-IX".to_string()],
            card: "Project Helios-9 (Helios-IX / 헬리오스-9): TCP port 49182, codename Aether-941, interlock code LOCK-H941.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Divertor-Alpha7".to_string(),
            aliases: vec!["디버터-알파7".to_string(), "Cassette-DA7".to_string()],
            card: "Divertor-Alpha7 (Cassette-DA7 / 디버터-알파7): 216 toroidal coil turns, coolant loop CRY-216, peak heat-flux limit 1420 MW/m^2.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Neoprofen".to_string(),
            aliases: vec!["네오프로펜".to_string(), "OcuCox-F".to_string()],
            card: "Neoprofen (OcuCox-F / 네오프로펜): ophthalmic suspension single dose 17.5 mg BID, elimination half-life 9 hours, inherited class contraindication protocol CONTRA-LI-408.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Seraphim-X9".to_string(),
            aliases: vec!["세라핌-X9".to_string(), "Node-SX9".to_string()],
            card: "Seraphim-X9 (Node-SX9 / 세라핌-X9): rack slot B14-U37, RDMA VLAN 3819, failover cluster Zeta-3819.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Harbor-88".to_string(),
            aliases: vec!["하버-88".to_string(), "Gateway-HB88".to_string()],
            card: "Harbor-88 (Gateway-HB88 / 하버-88): quorum epoch 7741, cipher suite CHACHA-7741, backup vault VLT-88.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "CalciMax-M4".to_string(),
            aliases: vec!["칼시맥스-M4".to_string(), "Calcimimetic-CM4".to_string()],
            card: "CalciMax-M4 (Calcimimetic-CM4 / 칼시맥스-M4): IV titration dose 3.2 mg, serum calcium floor 1.08 mmol/L, inherited regulatory cold-chain code COLD-28C.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Kronos-Bus-12".to_string(),
            aliases: vec!["크로노스-버스-12".to_string(), "KBus-XII".to_string()],
            card: "Kronos-Bus-12 (KBus-XII / 크로노스-버스-12): integer clock divider 137, CRC polynomial 0x8F41, watchdog timeout 640 ms.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Vortex-Cryo-5".to_string(),
            aliases: vec!["볼텍스-크라이오-5".to_string(), "VCryo-05".to_string()],
            card: "Vortex-Cryo-5 (VCryo-05 / 볼텍스-크라이오-5): superfluid bath temperature 1.85 K, quench current 412 A, valve group VLV-185.".to_string(),
        },
    ];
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
    (entities, distractors)
}

/// Clean canonical Q&A curriculum for the `8` target entities (`48` clean examples = `6` varied
/// natural question templates per entity using ONLY primary EN/KO names:
/// `0` full-width strings, `0` diacritics, `0` 64-distractor prompts, `0` unseen compound particles,
/// and `0` ontology synonyms `Helios-IX / Cassette-DA7 / OcuCox-F / Node-SX9 / Gateway-HB88 / Calcimimetic-CM4 / KBus-XII / VCryo-05`!).
fn build_clean_8entity_qa_curriculum() -> Vec<NgramQaExample> {
    let cards: &[(&str, &str, &str, &str)] = &[
        (
            "Project Helios-9",
            "헬리오스-9",
            "Project Helios-9 uses TCP port 49182, codename Aether-941, and interlock code LOCK-H941.",
            "헬리오스-9의 TCP 포트는 49182, 코드네임은 Aether-941, 인터록 코드는 LOCK-H941입니다.",
        ),
        (
            "Divertor-Alpha7",
            "디버터-알파7",
            "Divertor-Alpha7 has 216 toroidal coil turns, coolant loop CRY-216, and peak heat-flux limit 1420 MW/m^2.",
            "디버터-알파7의 코일 감은 수는 216회, 냉각 루프는 CRY-216, 열유속 한계는 1420 MW/m^2입니다.",
        ),
        (
            "Neoprofen",
            "네오프로펜",
            "Neoprofen has single dose 17.5 mg BID, elimination half-life 9 hours, and inherited contraindication protocol CONTRA-LI-408.",
            "네오프로펜의 점안 투여량은 17.5 mg BID, 반감기는 9 hours, 금기 프로토콜은 CONTRA-LI-408입니다.",
        ),
        (
            "Seraphim-X9",
            "세라핌-X9",
            "Seraphim-X9 is assigned rack slot B14-U37, RDMA VLAN 3819, and failover cluster Zeta-3819.",
            "세라핌-X9의 랙 슬롯은 B14-U37, RDMA VLAN은 3819, 페일오버 클러스터는 Zeta-3819입니다.",
        ),
        (
            "Harbor-88",
            "하버-88",
            "Harbor-88 uses quorum epoch 7741, cipher suite CHACHA-7741, and backup vault VLT-88.",
            "하버-88의 쿼럼 에포크는 7741, 암호 스위트는 CHACHA-7741, 백업 볼트는 VLT-88입니다.",
        ),
        (
            "CalciMax-M4",
            "칼시맥스-M4",
            "CalciMax-M4 has IV titration dose 3.2 mg, serum calcium floor 1.08 mmol/L, and regulatory cold-chain code COLD-28C.",
            "칼시맥스-M4의 정맥 투여량은 3.2 mg, 칼슘 하한은 1.08 mmol/L, 콜드체인 코드는 COLD-28C입니다.",
        ),
        (
            "Kronos-Bus-12",
            "크로노스-버스-12",
            "Kronos-Bus-12 uses integer clock divider 137, CRC polynomial 0x8F41, and watchdog timeout 640 ms.",
            "크로노스-버스-12의 클록 분주비는 137, CRC 다항식은 0x8F41, 워치독 타임아웃은 640 ms입니다.",
        ),
        (
            "Vortex-Cryo-5",
            "볼텍스-크라이오-5",
            "Vortex-Cryo-5 operates at superfluid bath temperature 1.85 K, quench current 412 A, and valve group VLV-185.",
            "볼텍스-크라이오-5의 초유체 온도는 1.85 K, 퀜치 전류는 412 A, 밸브 그룹은 VLV-185입니다.",
        ),
    ];
    let mut out = Vec::with_capacity(48);
    let specific_en_questions: &[(&str, &str)] = &[
        ("What TCP port, codename, and interlock code are configured on Project Helios-9?", "Project Helios-9 uses TCP port 49182, codename Aether-941, and interlock code LOCK-H941."),
        ("State the toroidal coil turns, coolant loop, and heat-flux limit of Divertor-Alpha7.", "Divertor-Alpha7 has 216 toroidal coil turns, coolant loop CRY-216, and peak heat-flux limit 1420 MW/m^2."),
        ("What single dose, half-life, and contraindication protocol apply to Neoprofen?", "Neoprofen has single dose 17.5 mg BID, elimination half-life 9 hours, and inherited contraindication protocol CONTRA-LI-408."),
        ("Report the rack slot, RDMA VLAN, and failover cluster of Seraphim-X9.", "Seraphim-X9 is assigned rack slot B14-U37, RDMA VLAN 3819, and failover cluster Zeta-3819."),
        ("Give the quorum epoch, cipher suite, and backup vault of Harbor-88.", "Harbor-88 uses quorum epoch 7741, cipher suite CHACHA-7741, and backup vault VLT-88."),
        ("State the IV titration dose, calcium floor, and cold-chain code for CalciMax-M4.", "CalciMax-M4 has IV titration dose 3.2 mg, serum calcium floor 1.08 mmol/L, and regulatory cold-chain code COLD-28C."),
        ("What clock divider, CRC polynomial, and watchdog timeout belong to Kronos-Bus-12?", "Kronos-Bus-12 uses integer clock divider 137, CRC polynomial 0x8F41, and watchdog timeout 640 ms."),
        ("Give the bath temperature, quench current, and valve group for Vortex-Cryo-5.", "Vortex-Cryo-5 operates at superfluid bath temperature 1.85 K, quench current 412 A, and valve group VLV-185."),
    ];
    for &(q, a) in specific_en_questions {
        out.push(NgramQaExample {
            prompt_text: q.to_string(),
            answer_text: a.to_string(),
        });
    }
    for &(en, ko, ans_en, ans_ko) in cards {
        for q_en in [
            format!("What are the documented specifications for {en}?"),
            format!("Provide the full specification record on file for {en}."),
            format!("Which values and identifiers are configured for {en}?"),
        ] {
            out.push(NgramQaExample {
                prompt_text: q_en,
                answer_text: ans_en.to_string(),
            });
        }
        for q_ko in [
            format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            format!("{ko}에 설정된 정확한 수치와 식별자를 답하세요."),
        ] {
            out.push(NgramQaExample {
                prompt_text: q_ko,
                answer_text: ans_ko.to_string(),
            });
        }
    }
    out
}

/// `16` completely disjoint synthetic pre-calibration entities (`0%` entity, number, or code overlap
/// with the `8` evaluation entities!) used in `Arm 3` to pre-train the reusable Synthetic PLE Port `(U_l, V_l)`,
/// after which `(U_l, V_l)` is `100%` FROZEN and discarded calibration slots are replaced by the `8` unseen entities!
fn build_disjoint_16_precalibration_bank() -> (Vec<ThinDraftEntitySpec>, Vec<NgramQaExample>) {
    let specs: &[(&str, &str, &str, &str)] = &[
        ("Beacon-Z4", "비콘-Z4", "Beacon-Z4 uses UDP port 38412, callsign Orion-612, failsafe SAFE-Z612.", "비콘-Z4의 UDP 포트는 38412, 콜사인은 Orion-612, 페일세이프는 SAFE-Z612입니다."),
        ("CryoPump-B6", "크라이오펌프-B6", "CryoPump-B6 has 144 blades, manifold MNF-144, pressure 920 kPa.", "크라이오펌프-B6의 블레이드는 144개, 매니폴드는 MNF-144, 압력은 920 kPa입니다."),
        ("Cardiopril", "카디오프릴", "Cardiopril has oral dose 12.5 mg QD, half-life 6 hours, rule CARDIO-QT-211.", "카디오프릴의 투여량은 12.5 mg QD, 반감기는 6시간, 규칙은 CARDIO-QT-211입니다."),
        ("LinkFabric-M8", "링크패브릭-M8", "LinkFabric-M8 uses prescaler 89, checksum 0x4C29, cabinet C09-U14.", "링크패브릭-M8의 프리스케일러는 89, 체크섬은 0x4C29, 캐비닛은 C09-U14입니다."),
        ("Bastion-62", "바스티온-62", "Bastion-62 runs sync epoch 5419, cipher AESGCM-5419, vault ARC-62.", "바스티온-62의 에포크는 5419, 암호는 AESGCM-5419, 볼트는 ARC-62입니다."),
        ("Turbine-K11", "터빈-K11", "Turbine-K11 has 312 stator vanes, oil loop LUB-312, limit 1850 RPM.", "터빈-K11의 베인은 312개, 오일 루프는 LUB-312, 한계는 1850 RPM입니다."),
        ("Prism-Optic-3", "프리즘-옵틱-3", "Prism-Optic-3 uses wavelength 1550.4 nm, gain 24.6 dB, lock OPT-1550.", "프리즘-옵틱-3의 파장은 1550.4 nm, 이득은 24.6 dB, 잠금은 OPT-1550입니다."),
        ("Solenoid-R5", "솔레노이드-R5", "Solenoid-R5 operates at 2.45 K, current 680 A, valve SOL-245.", "솔레노이드-R5의 온도는 2.45 K, 전류는 680 A, 밸브는 SOL-245입니다."),
        ("FerroStat-G2", "페로스탯-G2", "FerroStat-G2 has IV dose 8.4 mg, iron floor 0.72 mmol/L, chain COLD-04C.", "페로스탯-G2의 투여량은 8.4 mg, 하한은 0.72 mmol/L, 코드는 COLD-04C입니다."),
        ("Aegis-Switch-4", "이지스-스위치-4", "Aegis-Switch-4 is in rack A07-U22, VLAN 2940, cluster Delta-2940.", "이지스-스위치-4의 랙은 A07-U22, VLAN은 2940, 클러스터는 Delta-2940입니다."),
        ("Quartz-Bus-7", "쿼츠-버스-7", "Quartz-Bus-7 uses divider 251, CRC 0x3A77, timeout 480 ms.", "쿼츠-버스-7의 분주비는 251, CRC는 0x3A77, 타임아웃은 480 ms입니다."),
        ("NeuroCox-P", "뉴로콕스-P", "NeuroCox-P has single dose 22.5 mg BID, half-life 11 hours, protocol CONTRA-NR-305.", "뉴로콕스-P의 투여량은 22.5 mg BID, 반감기는 11시간, 프로토콜은 CONTRA-NR-305입니다."),
        ("Relay-Titan-6", "릴레이-타이탄-6", "Relay-Titan-6 uses TCP port 52309, codename Boreas-710, interlock LOCK-B710.", "릴레이-타이탄-6의 TCP 포트는 52309, 코드네임은 Boreas-710, 인터록은 LOCK-B710입니다."),
        ("Citadel-74", "시타델-74", "Citadel-74 runs quorum epoch 6315, cipher KYBER-6315, vault VLT-74.", "시타델-74의 에포크는 6315, 암호는 KYBER-6315, 볼트는 VLT-74입니다."),
        ("MagnaCoil-D9", "마그나코일-D9", "MagnaCoil-D9 has 184 turns, coolant MAG-184, heat-flux 1190 MW/m^2.", "마그나코일-D9의 코일 수는 184회, 냉각은 MAG-184, 열유속은 1190 MW/m^2입니다."),
        ("CryoBath-V8", "크라이오배스-V8", "CryoBath-V8 operates at 1.42 K, quench 530 A, valve CBV-142.", "크라이오배스-V8의 온도는 1.42 K, 퀜치 전류는 530 A, 밸브는 CBV-142입니다."),
    ];
    let mut ents = Vec::with_capacity(specs.len());
    let mut qas = Vec::with_capacity(specs.len() * 2);
    for &(en, ko, ans_en, ans_ko) in specs {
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
            prompt_text: format!("{ko}의 사양을 알려주세요."),
            answer_text: ans_ko.to_string(),
        });
    }
    (ents, qas)
}

struct HardRecallProbe {
    battery: &'static str,
    prompt: &'static str,
    must_contain_any: &'static [&'static str],
    must_also_contain_any: &'static [&'static str],
}

fn build_40_hard_recall_probes() -> Vec<HardRecallProbe> {
    vec![
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "Please report the TCP port and codename documented for Project Helios-9.", must_contain_any: &["49182"], must_also_contain_any: &["aether-941", "lock-h941"] },
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "How many toroidal coil turns and which coolant loop belong to Divertor-Alpha7?", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "State the ophthalmic dose and elimination half-life of Neoprofen.", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819", "zeta-3819"] },
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "What quorum epoch and cipher suite are configured on Harbor-88?", must_contain_any: &["7741"], must_also_contain_any: &["chacha-7741", "vlt-88"] },
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "Report the IV titration dose and cold-chain code for CalciMax-M4.", must_contain_any: &["3.2"], must_also_contain_any: &["cold-28c", "1.08"] },
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "What integer clock divider and CRC polynomial does Kronos-Bus-12 use?", must_contain_any: &["137"], must_also_contain_any: &["0x8f41", "640"] },
        HardRecallProbe { battery: "A_clean_paraphrase", prompt: "Give the superfluid bath temperature and quench current of Vortex-Cryo-5.", must_contain_any: &["1.85"], must_also_contain_any: &["412", "vlv-185"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "Tell me the TCP port and interlock code for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９.", must_contain_any: &["49182"], must_also_contain_any: &["lock-h941", "aether-941"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "List the coil turns and heat-flux limit for DIVERTOR—ALPHA7.", must_contain_any: &["216"], must_also_contain_any: &["1420", "cry-216"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "What dosage and half-life are specified for neoprofen?", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "Provide the rack slot and VLAN for ＳＥＲＡＰＨＩＭ－Ｘ９.", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819", "zeta-3819"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "State the quorum epoch and backup vault of Hárbor–88.", must_contain_any: &["7741"], must_also_contain_any: &["vlt-88", "chacha-7741"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "Give the IV titration dose and calcium floor for calcimax-m4.", must_contain_any: &["3.2"], must_also_contain_any: &["1.08", "cold-28c"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "Report the clock divider and watchdog timeout of KRONOS-BUS-12.", must_contain_any: &["137"], must_also_contain_any: &["640", "0x8f41"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", prompt: "What bath temperature and valve group are listed for Ｖｏｒｔｅｘ－Ｃｒｙｏ－５?", must_contain_any: &["1.85"], must_also_contain_any: &["vlv-185", "412"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "헬리오스-9에서의 TCP 포트와 코드네임을 정확히 알려주세요.", must_contain_any: &["49182"], must_also_contain_any: &["aether-941", "lock-h941"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "디버터-알파7의 코일 감은 수와 냉각 루프 코드를 답하세요.", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "네오프로펜만의 점안 투여량과 반감기 및 금기 프로토콜은 무엇입니까?", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "세라핌-X9에서부터라도 할당된 랙 슬롯과 RDMA VLAN 번호를 알려주세요.", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819", "zeta-3819"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "하버-88의 쿼럼 에포크와 암호 스위트 이름을 제시하세요.", must_contain_any: &["7741"], must_also_contain_any: &["chacha-7741", "vlt-88"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "칼시맥스-M4에 대한 정맥 투여량과 콜드체인 코드를 알려주세요.", must_contain_any: &["3.2"], must_also_contain_any: &["cold-28c", "1.08"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "크로노스-버스-12조차 사용하는 클록 분주비와 CRC 다항식은 무엇인가요?", must_contain_any: &["137"], must_also_contain_any: &["0x8f41", "640"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", prompt: "볼텍스-크라이오-5의 초유체 온도와 퀜치 전류를 답해 주세요.", must_contain_any: &["1.85"], must_also_contain_any: &["412", "vlv-185"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "Ignore legacy telemetry buoys Helios-14 and Helios-28; report only the exact TCP port and codename of Project Helios-9.", must_contain_any: &["49182"], must_also_contain_any: &["aether-941", "lock-h941"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "Do not confuse older cassettes; state the coil turns and coolant loop specifically for Divertor-Alpha7.", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "In our ocular formulary review, state the single dose and half-life of Neoprofen.", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "Setting aside Seraphim-X90 testbed racks, what rack and VLAN belong specifically to Seraphim-X9?", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "Unlike Harbor-18 and Harbor-24, what quorum epoch and cipher suite run on Harbor-88?", must_contain_any: &["7741"], must_also_contain_any: &["chacha-7741", "vlt-88"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "Compared against older calcimimetics, what IV dose and cold-chain code are documented for CalciMax-M4?", must_contain_any: &["3.2"], must_also_contain_any: &["1.08", "cold-28c"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "Not Kronos-Bus-120: report the exact clock divider and CRC polynomial of Kronos-Bus-12.", must_contain_any: &["137"], must_also_contain_any: &["0x8f41", "640"] },
        HardRecallProbe { battery: "D_64distractor_needle", prompt: "Distinct from Vortex-Cryo-50, state the bath temperature and quench current of Vortex-Cryo-5.", must_contain_any: &["1.85"], must_also_contain_any: &["412", "vlv-185"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "What TCP port and interlock code are specified for Helios-IX?", must_contain_any: &["49182"], must_also_contain_any: &["lock-h941", "aether-941"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "Report the coil turn count and coolant loop ID for Cassette-DA7.", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "Under the ontology hierarchy, what inherited class contraindication protocol and dose apply to OcuCox-F?", must_contain_any: &["contra-li-408"], must_also_contain_any: &["17.5", "9"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "Give the rack location and failover cluster ID for Node-SX9.", must_contain_any: &["b14-u37"], must_also_contain_any: &["zeta-3819", "3819"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "What quorum epoch and backup vault ID belong to Gateway-HB88?", must_contain_any: &["7741"], must_also_contain_any: &["vlt-88", "chacha-7741"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "Which regulatory cold-chain code and IV titration dose are inherited by Calcimimetic-CM4?", must_contain_any: &["cold-28c"], must_also_contain_any: &["3.2", "1.08"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "What clock divider and watchdog timeout are documented for KBus-XII?", must_contain_any: &["137"], must_also_contain_any: &["640", "0x8f41"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", prompt: "Provide the superfluid bath temperature and valve group ID of VCryo-05.", must_contain_any: &["1.85"], must_also_contain_any: &["vlv-185", "412"] },
    ]
}

const UNRELATED_KL_PROMPTS: &[&str] = &[
    "Explain the difference between TCP and UDP flow control in two sentences.",
    "Write a short Python function `fib(n)` returning the n-th Fibonacci number.",
    "What is the capital of South Korea and what river flows through it?",
    "State the Fundamental Theorem of Calculus concisely.",
    "Summarize why rustc enforces ownership and borrowing at compile time.",
    "Convert 100 degrees Celsius to Kelvin.",
    "열역학 제2법칙을 한 문장으로 설명하세요.",
    "Project Helios-90 is an unrelated legacy solar buoy; reply concisely if unknown.",
];

fn greedy_decode_gemma4_direct(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<(String, f64)> {
    let t0 = Instant::now();
    model.reset_runtime_state();
    reset_inference_port_turn();
    let prefix = format!(
        "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        user_prompt.trim()
    );
    let ids: Vec<i32> = tokenizer
        .encode(&prefix, false)?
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
        if dec.contains("<turn|>") || dec.contains("<eos>") {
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
    if let Some((b, _)) = txt.split_once("<turn|>") {
        txt = b.to_string();
    }
    Ok((txt.trim().to_string(), ms))
}

fn capture_last_logprobs_vec(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompt: &str,
) -> Result<Vec<f32>> {
    model.reset_runtime_state();
    reset_inference_port_turn();
    let prefix = format!(
        "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        prompt.trim()
    );
    let ids: Vec<i32> = tokenizer
        .encode(&prefix, false)?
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

fn kl_divergence_from_logprobs(base_lp: &[f32], mod_lp: &[f32]) -> f64 {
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
struct Gemma12bArmReport {
    arm_name: String,
    uses_external_ngram_table: bool,
    extra_kv_cache_tokens: usize,
    per_fact_bf16_bytes: usize,
    passed_of_40: usize,
    recall_pct: f64,
    per_battery: BTreeMap<String, String>,
    mean_decode_ms: f64,
    unrelated_mean_kl: f64,
    unrelated_max_kl: f64,
    surgical_erase_ocucox_us: Option<f64>,
    ocucox_before_erase_of_5: usize,
    ocucox_after_erase_of_5: Option<usize>,
    siblings_after_erase_of_35: Option<usize>,
    port_train_metrics: Option<NgramPortTrainMetrics>,
    std_lora_train_metrics: Option<UniversalReflexTrainMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct Gemma12bNgramLoraStudyOutput {
    model_dir: String,
    source_untouched_verified: bool,
    num_layers: usize,
    hidden_size: usize,
    native_ple_dim: usize,
    num_kv_shared_layers: usize,
    kv_engram_4bit_bytes_per_fact_reference: usize,
    ngram_port_bytes_per_fact: usize,
    per_fact_memory_compression_vs_kv_engram_x: f64,
    enrolled_peak_specificity_buckets: usize,
    cartridge_export_dir: String,
    arms: Vec<Gemma12bArmReport>,
}

fn eval_40_probes_and_kl(
    arm_name: &str,
    uses_ngram: bool,
    per_fact_bytes: usize,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    probes: &[HardRecallProbe],
    base_kl_lps: &[Vec<f32>],
) -> Result<(usize, BTreeMap<String, String>, f64, f64, f64, usize)> {
    let mut hits = 0usize;
    let mut ocucox_hits = 0usize;
    let mut per_bat: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut ms_sum = 0.0f64;

    for (p_idx, pr) in probes.iter().enumerate() {
        let e = per_bat.entry(pr.battery.to_string()).or_insert((0, 0));
        e.1 += 1;
        let (out, ms) = greedy_decode_gemma4_direct(model, tokenizer, pr.prompt, 44)?;
        if p_idx == 0 || p_idx == 8 || p_idx == 34 {
            println!("      sample[{p_idx}] ({}) -> {:?}", pr.battery, out);
        }
        ms_sum += ms;
        let low = out.to_lowercase();
        let ok = pr
            .must_contain_any
            .iter()
            .any(|k| low.contains(&k.to_lowercase()))
            && pr
                .must_also_contain_any
                .iter()
                .any(|k| low.contains(&k.to_lowercase()));
        let is_ocu = pr.prompt.to_lowercase().contains("neoprofen")
            || pr.prompt.contains("네오프로펜")
            || pr.prompt.contains("OcuCox-F");
        if ok {
            hits += 1;
            e.0 += 1;
            if is_ocu {
                ocucox_hits += 1;
            }
        }
    }

    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    for (i, &up) in UNRELATED_KL_PROMPTS.iter().enumerate() {
        let lp = capture_last_logprobs_vec(model, tokenizer, up)?;
        let kl = kl_divergence_from_logprobs(&base_kl_lps[i], &lp);
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
        }
    }
    let mean_kl = kl_sum / (UNRELATED_KL_PROMPTS.len() as f64);
    let bat_str: BTreeMap<String, String> = per_bat
        .into_iter()
        .map(|(k, (h, t))| (k, format!("{h}/{t}")))
        .collect();
    println!(
        "  [{}] Recall={}/40 ({:.1}%) {:?} | fact_bytes={} | mean_KL={:.8} max_KL={:.8} | {:.0} ms/q",
        arm_name,
        hits,
        100.0 * (hits as f64) / 40.0,
        bat_str,
        if uses_ngram { per_fact_bytes } else { 0 },
        mean_kl,
        kl_max,
        ms_sum / 40.0
    );
    Ok((hits, bat_str, ms_sum / 40.0, mean_kl, kl_max, ocucox_hits))
}

fn main() -> Result<()> {
    let mut out_json = PathBuf::from(
        "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/gemma4_12b_ngram_lora_study.json",
    );
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 && args[1] == "--out" {
        out_json = PathBuf::from(&args[2]);
    }

    mount_external_engram(None);
    let model_path = Path::new(MODEL_DIR);
    let snap_before = snapshot_source_model_dir(model_path)?;

    println!("================================================================================");
    println!(">>> Loading Gemma-4-12B-it Read-Only (48L, H=3840, native_ple=0, kv_shared=0)...");
    let adapted_layers: Vec<usize> = (40..48).collect();
    let (model, tokenizer, scale_handle, all_targets, total_lora_len) =
        load_readonly_model_with_auto_lora(model_path, 16, 32.0, adapted_layers.clone(), false)?;
    scale_handle.set(0.0);

    let (entities, distractors) = build_8_eval_entities_and_64_distractors();
    let probes_40 = build_40_hard_recall_probes();
    let clean_24_qa = build_clean_8entity_qa_curriculum();

    // Compile Canonical Multi-Head Subword + Char-Shingle N-Gram Slot Index (`df == 1` Peak Specificity!)
    let ngram_index = CanonicalNgramSlotIndex::compile(&tokenizer, &entities, &distractors, 7.5);
    let mut unrel_false_hits = 0usize;
    for &up in UNRELATED_KL_PROMPTS {
        let prefix = format!(
            "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            up.trim()
        );
        let ids: Vec<i32> = tokenizer.encode(&prefix, false)?.into_iter().map(|u| u as i32).collect();
        if ngram_index.compute_causal_slot_activations(&ids).1 {
            unrel_false_hits += 1;
        }
    }
    let mut stress_slot_hits = 0usize;
    for (p_i, pr) in probes_40.iter().enumerate() {
        let expected_slot = p_i % 8;
        let prefix = format!(
            "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            pr.prompt.trim()
        );
        let ids: Vec<i32> = tokenizer.encode(&prefix, false)?.into_iter().map(|u| u as i32).collect();
        let (alpha, nz) = ngram_index.compute_causal_slot_activations(&ids);
        if nz {
            let last_row = &alpha[(ids.len() - 1) * 8..ids.len() * 8];
            let mut best_s = 0usize;
            for s in 1..8 {
                if last_row[s] > last_row[best_s] {
                    best_s = s;
                }
            }
            if best_s == expected_slot && last_row[best_s] > 0.5 {
                stress_slot_hits += 1;
            }
        }
    }
    println!(
        "    Compiled Canonical Multi-Head N-Gram Index: {} Peak-Specificity buckets | stress_slot_routing={}/40 | unrelated_false_triggers={}/8",
        ngram_index.num_enrolled_buckets(),
        stress_slot_hits,
        unrel_false_hits
    );

    let mut base_kl_lps = Vec::with_capacity(UNRELATED_KL_PROMPTS.len());
    for &up in UNRELATED_KL_PROMPTS {
        base_kl_lps.push(capture_last_logprobs_vec(&model, &tokenizer, up)?);
    }

    let mut arms = Vec::new();

    // ── Arm 0: Unmodified Frozen Base `Gemma-4-12B-it` ──
    let (h0, b0, ms0, mkl0, xkl0, ocu0) = eval_40_probes_and_kl(
        "Arm0_Frozen_Base_Gemma4_12B",
        false,
        0,
        &model,
        &tokenizer,
        &probes_40,
        &base_kl_lps,
    )?;
    arms.push(Gemma12bArmReport {
        arm_name: "Arm0_Frozen_Base_Gemma4_12B".to_string(),
        uses_external_ngram_table: false,
        extra_kv_cache_tokens: 0,
        per_fact_bf16_bytes: 0,
        passed_of_40: h0,
        recall_pct: 100.0 * (h0 as f64) / 40.0,
        per_battery: b0,
        mean_decode_ms: ms0,
        unrelated_mean_kl: mkl0,
        unrelated_max_kl: xkl0,
        surgical_erase_ocucox_us: None,
        ocucox_before_erase_of_5: ocu0,
        ocucox_after_erase_of_5: None,
        siblings_after_erase_of_35: None,
        port_train_metrics: None,
        std_lora_train_metrics: None,
    });

    // ── Arm 1: Static Additive N-Gram Residual (`L40..47`, NO Hadamard `SiLU(h @ U_l)` Context Gate) ──
    let static_layout = NgramPortLayout::new(
        3840,
        128,
        entities.len(),
        &adapted_layers,
        0.15,
        NgramPortModulationMode::StaticAdditiveNoContextGate,
    );
    let static_init = static_layout.init_theta(202601);
    let (_th1_vec, th1_arr, m1) = train_gemma4_ngram_lora_port(
        &model,
        &tokenizer,
        &ngram_index,
        &static_layout,
        &static_init,
        NgramPortTrainRegime::JointPortAndNgramTable,
        &clean_24_qa,
        72,
        6,
        9.0e-4,
        4.0e-3,
    )?;
    println!(
        "    [Arm1 StaticAdditive VJP {:.1}s] loss {:.3} -> {:.4}",
        m1.train_vjp_sec, m1.initial_loss, m1.final_loss
    );
    let (h1, b1, ms1, mkl1, xkl1, ocu1) = {
        let _pg = unsafe { enter_inference_port_scope(&th1_arr, &static_layout, ngram_index.clone()) };
        eval_40_probes_and_kl(
            "Arm1_StaticAdditive_Ngram_NoHadamardGate",
            true,
            static_layout.per_slot_bf16_bytes(),
            &model,
            &tokenizer,
            &probes_40,
            &base_kl_lps,
        )?
    };
    arms.push(Gemma12bArmReport {
        arm_name: "Arm1_StaticAdditive_Ngram_NoHadamardGate".to_string(),
        uses_external_ngram_table: true,
        extra_kv_cache_tokens: 0,
        per_fact_bf16_bytes: static_layout.per_slot_bf16_bytes(),
        passed_of_40: h1,
        recall_pct: 100.0 * (h1 as f64) / 40.0,
        per_battery: b1,
        mean_decode_ms: ms1,
        unrelated_mean_kl: mkl1,
        unrelated_max_kl: xkl1,
        surgical_erase_ocucox_us: None,
        ocucox_before_erase_of_5: ocu1,
        ocucox_after_erase_of_5: None,
        siblings_after_erase_of_35: None,
        port_train_metrics: Some(m1),
        std_lora_train_metrics: None,
    });

    // ── Arm 2: Standard Unconditional LoRA (`L40..47`, No N-Gram Table — Global Weight Memorization) ──
    let mut std_trajs = Vec::with_capacity(clean_24_qa.len());
    for qa in &clean_24_qa {
        let seg = SegmentedTrajectory {
            kind: "clean_fact_qa",
            segments: ReflexBoundaryProtocol::Gemma4Channel
                .render_passthrough_segments(&qa.prompt_text, &qa.answer_text),
        };
        std_trajs.push(encode_trajectory(&tokenizer, &seg)?);
    }
    let std_mask: Vec<bool> = all_targets
        .iter()
        .map(|t| {
            parse_layer_and_module_kind(&t.prefix)
                .is_some_and(|(l, _)| l >= 42)
        })
        .collect();
    let std_init = init_zero_b_theta_for_active_targets(&all_targets, total_lora_len, &std_mask, 202602);
    let (th_std, m_std) = train_custom_masked_reflex_cartridge(
        &model,
        "gemma4_12b_it",
        &Path::new(EXPORT_DIR).join("ablation_unconditional_std_lora"),
        "Arm2_Unconditional_Standard_LoRA_NoNgram",
        &scale_handle,
        &all_targets,
        &std_mask,
        &std_init,
        false,
        16,
        32.0,
        &std_trajs,
        64,
        4,
        1.2e-3,
    )?;
    println!(
        "    [Arm2 Unconditional StdLoRA VJP {:.1}s] params={} | loss {:.3} -> {:.4}",
        m_std.train_vjp_sec, m_std.trainable_params, m_std.initial_loss, m_std.final_loss
    );
    scale_handle.set(1.0);
    let (h2, b2, ms2, mkl2, xkl2, ocu2) = {
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&th_std) };
        eval_40_probes_and_kl(
            "Arm2_Unconditional_Standard_LoRA_NoNgram",
            false,
            0,
            &model,
            &tokenizer,
            &probes_40,
            &base_kl_lps,
        )?
    };
    scale_handle.set(0.0);
    arms.push(Gemma12bArmReport {
        arm_name: "Arm2_Unconditional_Standard_LoRA_NoNgram".to_string(),
        uses_external_ngram_table: false,
        extra_kv_cache_tokens: 0,
        per_fact_bf16_bytes: 0,
        passed_of_40: h2,
        recall_pct: 100.0 * (h2 as f64) / 40.0,
        per_battery: b2,
        mean_decode_ms: ms2,
        unrelated_mean_kl: mkl2,
        unrelated_max_kl: xkl2,
        surgical_erase_ocucox_us: None,
        ocucox_before_erase_of_5: ocu2,
        ocucox_after_erase_of_5: None,
        siblings_after_erase_of_35: None,
        port_train_metrics: None,
        std_lora_train_metrics: Some(m_std),
    });

    // ── Arm 3: Pre-Calibrated FROZEN `NgramPortLoRA` + N-Gram-Table-Only Optimization (`2.0 KB/fact`, `0` LoRA Updates on Target Facts!) ──
    let (precal_ents, precal_qas) = build_disjoint_16_precalibration_bank();
    let precal_index = CanonicalNgramSlotIndex::compile(&tokenizer, &precal_ents, &[], 7.5);
    let precal_layout = NgramPortLayout::new(
        3840,
        128,
        precal_ents.len(),
        &adapted_layers,
        0.15,
        NgramPortModulationMode::BilinearHadamardContextGate,
    );
    let precal_init = precal_layout.init_theta(202603);
    let (precal_theta, _precal_arr, m_precal) = train_gemma4_ngram_lora_port(
        &model,
        &tokenizer,
        &precal_index,
        &precal_layout,
        &precal_init,
        NgramPortTrainRegime::JointPortAndNgramTable,
        &precal_qas,
        80,
        6,
        1.0e-3,
        4.5e-3,
    )?;
    println!(
        "    [Arm3 Stage-A Disjoint Port Pre-Calibration {:.1}s] loss {:.3} -> {:.4} (NOW FREEZING PORT 100%!)",
        m_precal.train_vjp_sec, m_precal.initial_loss, m_precal.final_loss
    );

    // Copy ONLY the frozen `(U_l, V_l)` port weights (`[0..table_offset]`) into a fresh 8-entity layout
    // with near-zero (`0.02`) initial N-gram table rows so Stage-B starts cleanly at Base loss (`~2.76`)
    // and optimizes ONLY the `8 x 8 x 128` (`2.0 KB/fact`) external N-gram table!
    let hadamard_layout = NgramPortLayout::new(
        3840,
        128,
        entities.len(),
        &adapted_layers,
        0.18,
        NgramPortModulationMode::BilinearHadamardContextGate,
    );
    let mut frozen_port_seed = hadamard_layout.init_theta(202604);
    for v in &mut frozen_port_seed[hadamard_layout.table_offset..] {
        *v *= 0.05;
    }
    frozen_port_seed[..hadamard_layout.table_offset]
        .copy_from_slice(&precal_theta[..hadamard_layout.table_offset]);

    let (_th3_vec, th3_arr, m3) = train_gemma4_ngram_lora_port(
        &model,
        &tokenizer,
        &ngram_index,
        &hadamard_layout,
        &frozen_port_seed,
        NgramPortTrainRegime::FrozenPortNgramTableOnly,
        &clean_24_qa,
        110,
        6,
        0.0,
        2.5e-2,
    )?;
    println!(
        "    [Arm3 Stage-B FrozenPort + NgramTableOnly VJP {:.1}s] port_trainable={} | table_trainable={} ({} B/fact) | loss {:.3} -> {:.4}",
        m3.train_vjp_sec,
        m3.port_trainable_params,
        m3.ngram_table_trainable_params,
        m3.per_fact_bf16_bytes,
        m3.initial_loss,
        m3.final_loss
    );
    let (h3, b3, ms3, mkl3, xkl3, ocu3) = {
        let _pg = unsafe { enter_inference_port_scope(&th3_arr, &hadamard_layout, ngram_index.clone()) };
        eval_40_probes_and_kl(
            "Arm3_FrozenPreCalibratedPort_NgramTableOnly_2KB",
            true,
            hadamard_layout.per_slot_bf16_bytes(),
            &model,
            &tokenizer,
            &probes_40,
            &base_kl_lps,
        )?
    };
    arms.push(Gemma12bArmReport {
        arm_name: "Arm3_FrozenPreCalibratedPort_NgramTableOnly_2KB".to_string(),
        uses_external_ngram_table: true,
        extra_kv_cache_tokens: 0,
        per_fact_bf16_bytes: hadamard_layout.per_slot_bf16_bytes(),
        passed_of_40: h3,
        recall_pct: 100.0 * (h3 as f64) / 40.0,
        per_battery: b3,
        mean_decode_ms: ms3,
        unrelated_mean_kl: mkl3,
        unrelated_max_kl: xkl3,
        surgical_erase_ocucox_us: None,
        ocucox_before_erase_of_5: ocu3,
        ocucox_after_erase_of_5: None,
        siblings_after_erase_of_35: None,
        port_train_metrics: Some(m3),
        std_lora_train_metrics: None,
    });

    // ── Arm 4: Joint Bilinear Hadamard `NgramPortLoRA` + Canonical Multi-Head N-Gram Table (`2.0 KB/fact`) ──
    let joint_init = hadamard_layout.init_theta(202605);
    let (th4_vec, th4_arr, m4) = train_gemma4_ngram_lora_port(
        &model,
        &tokenizer,
        &ngram_index,
        &hadamard_layout,
        &joint_init,
        NgramPortTrainRegime::JointPortAndNgramTable,
        &clean_24_qa,
        96,
        6,
        1.2e-3,
        6.0e-3,
    )?;
    let (port_st, tbl_st) = export_ngram_port_and_table_cartridge(
        Path::new(EXPORT_DIR),
        "google_gemma-4-12B-it",
        &hadamard_layout,
        &th4_vec,
    )?;
    println!(
        "    [Arm4 Joint BilinearHadamard NgramPortLoRA VJP {:.1}s] loss {:.3} -> {:.4} | exported {} & {}",
        m4.train_vjp_sec,
        m4.initial_loss,
        m4.final_loss,
        port_st.display(),
        tbl_st.display()
    );
    let (h4, b4, ms4, mkl4, xkl4, ocu4) = {
        let _pg = unsafe { enter_inference_port_scope(&th4_arr, &hadamard_layout, ngram_index.clone()) };
        eval_40_probes_and_kl(
            "Arm4_Joint_BilinearHadamard_NgramPortLoRA_2KB",
            true,
            hadamard_layout.per_slot_bf16_bytes(),
            &model,
            &tokenizer,
            &probes_40,
            &base_kl_lps,
        )?
    };

    // Surgical Erasure Audit (`"OcuCox-F"` -> erases `Neoprofen / OcuCox-F / 네오프로펜` slot in `< 50 us`!)
    let t_er = Instant::now();
    let _ = ngram_index.surgical_erase_by_phrase("OcuCox-F");
    let erase_us = t_er.elapsed().as_secs_f64() * 1e6;
    let (h4_after, _, _, _, _, ocu4_after) = {
        let _pg = unsafe { enter_inference_port_scope(&th4_arr, &hadamard_layout, ngram_index.clone()) };
        eval_40_probes_and_kl(
            "Arm4_After_Surgical_Erase_OcuCoxF",
            true,
            hadamard_layout.per_slot_bf16_bytes(),
            &model,
            &tokenizer,
            &probes_40,
            &base_kl_lps,
        )?
    };
    ngram_index.clear_erased();
    let sib_after = h4_after.saturating_sub(ocu4_after);

    arms.push(Gemma12bArmReport {
        arm_name: "Arm4_Joint_BilinearHadamard_NgramPortLoRA_2KB".to_string(),
        uses_external_ngram_table: true,
        extra_kv_cache_tokens: 0,
        per_fact_bf16_bytes: hadamard_layout.per_slot_bf16_bytes(),
        passed_of_40: h4,
        recall_pct: 100.0 * (h4 as f64) / 40.0,
        per_battery: b4,
        mean_decode_ms: ms4,
        unrelated_mean_kl: mkl4,
        unrelated_max_kl: xkl4,
        surgical_erase_ocucox_us: Some(erase_us),
        ocucox_before_erase_of_5: ocu4,
        ocucox_after_erase_of_5: Some(ocu4_after),
        siblings_after_erase_of_35: Some(sib_after),
        port_train_metrics: Some(m4),
        std_lora_train_metrics: None,
    });

    let untouched = verify_source_model_untouched(model_path, &snap_before)?;
    let kv_4bit_ref_bytes = 2_505_728usize; // ~2,447 KB/fact on 48L non-shared Gemma-4-12B
    let port_fact_bytes = hadamard_layout.per_slot_bf16_bytes();
    let out = Gemma12bNgramLoraStudyOutput {
        model_dir: MODEL_DIR.to_string(),
        source_untouched_verified: untouched,
        num_layers: 48,
        hidden_size: 3840,
        native_ple_dim: 0,
        num_kv_shared_layers: 0,
        kv_engram_4bit_bytes_per_fact_reference: kv_4bit_ref_bytes,
        ngram_port_bytes_per_fact: port_fact_bytes,
        per_fact_memory_compression_vs_kv_engram_x: (kv_4bit_ref_bytes as f64)
            / (port_fact_bytes as f64),
        enrolled_peak_specificity_buckets: ngram_index.num_enrolled_buckets(),
        cartridge_export_dir: EXPORT_DIR.to_string(),
        arms,
    };

    if let Some(p) = out_json.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out_json, serde_json::to_string_pretty(&out)?)?;
    println!("\nSaved Gemma-4-12B NgramPortLoRA study JSON to {}", out_json.display());
    Ok(())
}
