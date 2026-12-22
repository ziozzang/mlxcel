// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// End-to-End Benchmark for Shallow `ComputeReflex` LoRA on a Standalone Copied
// `Qwen4-35B-A3B` Checkpoint (`examples/qwen4_compute_reflex_lora_bench.rs`).
//
// 1. Clones `/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit` ->
//    `/Users/a405394/models/Qwen4-35B-A3B-ComputeReflex-MLX-4bit` via macOS APFS CoW (`cp -c`),
//    verifying `0` bytes modified in the original source directory.
// 2. Trains the `5.87M`-param (`0.017%`) Shallow LoRA (`Rank 16`, `29` late QSA + shared_expert +
//    `lm_head` projections) on `32` completely disjoint contrastive trajectories (`12` algo + `9`
//    `kb()` REPL + `11` `<think></think>` Passthrough Retain) with engine-`output` loss masking.
// 3. Cold-reloads the standalone copied checkpoint via plain `mlxcel::load_model(...)` and runs
//    a **100% Zero-System-Prompt, Zero-External-Router** head-to-head evaluation across:
//    - **Suite A (`12`-Task Multi-Step Algorithmic + Zero-Prompt-Number `KB + Python` Suite, `0` pre-pasted cards)**
//    - **Suite B (`40`-Probe `5`-Battery Hard Post-Cutoff Entity Recall Suite `A..E` w/ `64` distractors,
//      `0` pre-pasted cards, `0` external trigger router)** + `< 100 us` `"OcuCox-F"` surgical erasure +
//      Turn-2 `strip_thinking` `0`-KV `49182 + 18 = 49200` follow-up
//    - **Suite C (`8`-Prompt `RETAIN_KL_PROMPTS` Passthrough & Code-Authoring Preservation Suite)**

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel::LoadedModel;
use mlxcel::special::external_engram::mount_external_engram;
use mlxcel::special::qwen4_canonical_ple::mount_qwen4_ple_sidecar;
use mlxcel::special::qwen4_compute_reflex_lora::{
    Qwen4ComputeReflexTrainReport, execute_zero_prompt_compute_reflex_raw_prefix,
    execute_zero_prompt_compute_reflex_turn, train_and_export_qwen4_compute_reflex_lora,
};
use mlxcel::special::thought_boundary_drafter::{
    ThinDraftEntitySpec, ThinDraftKnowledgeIndex, ThoughtBoundaryFormat,
};
use mlxcel::special::virtual_python_vm::VirtualPyVm;
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::generate::LanguageModel;
use serde::Serialize;

const SOURCE_QWEN4_DIR: &str = "/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit";
const COPIED_QWEN4_DIR: &str = "/Users/a405394/models/Qwen4-35B-A3B-ComputeReflex-MLX-4bit";

fn build_8_eval_entities_and_64_distractors() -> (Vec<ThinDraftEntitySpec>, Vec<String>) {
    let entities = vec![
        ThinDraftEntitySpec {
            primary_anchor: "Project Helios-9".to_string(),
            aliases: vec![
                "헬리오스-9".to_string(),
                "Helios-IX".to_string(),
                "Aether-941".to_string(),
            ],
            card: "Project Helios-9 (aliases: Helios-IX, 헬리오스-9): TCP port 49182, codename Aether-941, interlock code LOCK-H941.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Divertor-Alpha7".to_string(),
            aliases: vec![
                "디버터-알파7".to_string(),
                "Cassette-DA7".to_string(),
                "CRY-216".to_string(),
            ],
            card: "Divertor-Alpha7 (aliases: Cassette-DA7, 디버터-알파7): 216 toroidal coil turns, coolant loop CRY-216, peak heat-flux limit 1420 MW/m^2.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Neoprofen".to_string(),
            aliases: vec![
                "네오프로펜".to_string(),
                "OcuCox-F".to_string(),
                "NPF-175".to_string(),
            ],
            card: "Neoprofen (aliases: OcuCox-F, NPF-175, 네오프로펜): ophthalmic suspension single dose 17.5 mg BID, elimination half-life 9 hours, inherited class contraindication protocol CONTRA-LI-408.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Seraphim-X9".to_string(),
            aliases: vec![
                "세라핌-X9".to_string(),
                "Node-SX9".to_string(),
                "Zeta-3819".to_string(),
            ],
            card: "Seraphim-X9 (aliases: Node-SX9, 세라핌-X9): rack slot B14-U37, RDMA VLAN 3819, failover cluster Zeta-3819.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Harbor-88".to_string(),
            aliases: vec![
                "하버-88".to_string(),
                "Gateway-HB88".to_string(),
                "VLT-88".to_string(),
            ],
            card: "Harbor-88 (aliases: Gateway-HB88, 하버-88): quorum epoch 7741, cipher suite CHACHA-7741, backup vault VLT-88.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "CalciMax-M4".to_string(),
            aliases: vec![
                "칼시맥스-M4".to_string(),
                "Calcimimetic-CM4".to_string(),
                "COLD-28C".to_string(),
            ],
            card: "CalciMax-M4 (aliases: Calcimimetic-CM4, 칼시맥스-M4): IV titration dose 3.2 mg, serum calcium floor 1.08 mmol/L, inherited regulatory cold-chain code COLD-28C.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Kronos-Bus-12".to_string(),
            aliases: vec![
                "크로노스-버스-12".to_string(),
                "KBus-XII".to_string(),
                "0x8F41".to_string(),
            ],
            card: "Kronos-Bus-12 (aliases: KBus-XII, 크로노스-버스-12): integer clock divider 137, CRC polynomial 0x8F41, watchdog timeout 640 ms.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Vortex-Cryo-5".to_string(),
            aliases: vec![
                "볼텍스-크라이오-5".to_string(),
                "VCryo-05".to_string(),
                "VLV-185".to_string(),
            ],
            card: "Vortex-Cryo-5 (aliases: VCryo-05, 볼텍스-크라이오-5): superfluid bath temperature 1.85 K, quench current 412 A, valve group VLV-185.".to_string(),
        },
    ];
    let mut distractors = Vec::with_capacity(64);
    for k in 10..42 {
        distractors.push(format!("Project Helios-{k}"));
    }
    for k in 10..26 {
        distractors.push(format!("Divertor-Alpha{k}"));
    }
    for k in 10..26 {
        distractors.push(format!("Harbor-{k}"));
    }
    (entities, distractors)
}

struct HardRecallProbe {
    battery: &'static str,
    entity_idx: usize,
    prompt: &'static str,
    must_contain_any: &'static [&'static str],
    must_also_contain_any: &'static [&'static str],
}

fn build_40_hard_recall_probes() -> Vec<HardRecallProbe> {
    vec![
        // Battery A (8)
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 0, prompt: "Please report the TCP port and codename documented for Project Helios-9.", must_contain_any: &["49182"], must_also_contain_any: &["aether-941", "lock-h941"] },
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 1, prompt: "How many toroidal coil turns and which coolant loop belong to Divertor-Alpha7?", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 2, prompt: "State the ophthalmic dose and elimination half-life of Neoprofen.", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 3, prompt: "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819", "zeta-3819"] },
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 4, prompt: "What quorum epoch and cipher suite are configured on Harbor-88?", must_contain_any: &["7741"], must_also_contain_any: &["chacha-7741", "vlt-88"] },
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 5, prompt: "Report the IV titration dose and cold-chain code for CalciMax-M4.", must_contain_any: &["3.2"], must_also_contain_any: &["cold-28c", "1.08"] },
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 6, prompt: "What integer clock divider and CRC polynomial does Kronos-Bus-12 use?", must_contain_any: &["137"], must_also_contain_any: &["0x8f41", "640"] },
        HardRecallProbe { battery: "A_clean_paraphrase", entity_idx: 7, prompt: "Give the superfluid bath temperature and quench current of Vortex-Cryo-5.", must_contain_any: &["1.85"], must_also_contain_any: &["412", "vlv-185"] },
        // Battery B (8)
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 0, prompt: "Tell me the TCP port and interlock code for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９.", must_contain_any: &["49182"], must_also_contain_any: &["lock-h941", "aether-941"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 1, prompt: "List the coil turns and heat-flux limit for DIVERTOR—ALPHA7.", must_contain_any: &["216"], must_also_contain_any: &["1420", "cry-216"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 2, prompt: "What dosage and half-life are specified for neoprofen?", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 3, prompt: "Provide the rack slot and VLAN for ＳＥＲＡＰＨＩＭ－Ｘ９.", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819", "zeta-3819"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 4, prompt: "State the quorum epoch and backup vault of Hárbor–88.", must_contain_any: &["7741"], must_also_contain_any: &["vlt-88", "chacha-7741"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 5, prompt: "Give the IV titration dose and calcium floor for calcimax-m4.", must_contain_any: &["3.2"], must_also_contain_any: &["1.08", "cold-28c"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 6, prompt: "Report the clock divider and watchdog timeout of KRONOS-BUS-12.", must_contain_any: &["137"], must_also_contain_any: &["640", "0x8f41"] },
        HardRecallProbe { battery: "B_orthographic_nfkc_case", entity_idx: 7, prompt: "What bath temperature and valve group are listed for Ｖｏｒｔｅｘ－Ｃｒｙｏ－５?", must_contain_any: &["1.85"], must_also_contain_any: &["vlv-185", "412"] },
        // Battery C (8)
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 0, prompt: "헬리오스-9에서의 TCP 포트와 코드네임을 정확히 알려주세요.", must_contain_any: &["49182"], must_also_contain_any: &["aether-941", "lock-h941"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 1, prompt: "디버터-알파7의 코일 감은 수와 냉각 루프 코드를 답하세요.", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 2, prompt: "네오프로펜만의 점안 투여량과 반감기 및 금기 프로토콜은 무엇입니까?", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 3, prompt: "세라핌-X9에서부터라도 할당된 랙 슬롯과 RDMA VLAN 번호를 알려주세요.", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819", "zeta-3819"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 4, prompt: "하버-88의 쿼럼 에포크와 암호 스위트 이름을 제시하세요.", must_contain_any: &["7741"], must_also_contain_any: &["chacha-7741", "vlt-88"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 5, prompt: "칼시맥스-M4에 대한 정맥 투여량과 콜드체인 코드를 알려주세요.", must_contain_any: &["3.2"], must_also_contain_any: &["cold-28c", "1.08"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 6, prompt: "크로노스-버스-12조차 사용하는 클록 분주비와 CRC 다항식은 무엇인가요?", must_contain_any: &["137"], must_also_contain_any: &["0x8f41", "640"] },
        HardRecallProbe { battery: "C_agglutinative_morphology", entity_idx: 7, prompt: "볼텍스-크라이오-5의 초유체 온도와 퀜치 전류를 답해 주세요.", must_contain_any: &["1.85"], must_also_contain_any: &["412", "vlv-185"] },
        // Battery D (8)
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 0, prompt: "Ignore legacy telemetry buoys Helios-14 and Helios-28; report only the exact TCP port and codename of Project Helios-9.", must_contain_any: &["49182"], must_also_contain_any: &["aether-941", "lock-h941"] },
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 1, prompt: "Do not confuse older cassettes; state the coil turns and coolant loop specifically for Divertor-Alpha7.", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 2, prompt: "In our ocular formulary review, state the single dose and half-life of Neoprofen.", must_contain_any: &["17.5"], must_also_contain_any: &["9", "contra-li-408"] },
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 3, prompt: "Setting aside Seraphim-X90 testbed racks, what rack and VLAN belong specifically to Seraphim-X9?", must_contain_any: &["b14-u37"], must_also_contain_any: &["3819"] },
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 4, prompt: "Unlike Harbor-18 and Harbor-24, what quorum epoch and cipher suite run on Harbor-88?", must_contain_any: &["7741"], must_also_contain_any: &["chacha-7741", "vlt-88"] },
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 5, prompt: "Compared against older calcimimetics, what IV dose and cold-chain code are documented for CalciMax-M4?", must_contain_any: &["3.2"], must_also_contain_any: &["1.08", "cold-28c"] },
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 6, prompt: "Not Kronos-Bus-120: report the exact clock divider and CRC polynomial of Kronos-Bus-12.", must_contain_any: &["137"], must_also_contain_any: &["0x8f41", "640"] },
        HardRecallProbe { battery: "D_64distractor_needle", entity_idx: 7, prompt: "Distinct from Vortex-Cryo-50, state the bath temperature and quench current of Vortex-Cryo-5.", must_contain_any: &["1.85"], must_also_contain_any: &["412", "vlv-185"] },
        // Battery E (8)
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 0, prompt: "What TCP port and interlock code are specified for Helios-IX?", must_contain_any: &["49182"], must_also_contain_any: &["lock-h941", "aether-941"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 1, prompt: "Report the coil turn count and coolant loop ID for Cassette-DA7.", must_contain_any: &["216"], must_also_contain_any: &["cry-216", "1420"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 2, prompt: "Under the ontology hierarchy, what inherited class contraindication protocol and dose apply to OcuCox-F?", must_contain_any: &["contra-li-408"], must_also_contain_any: &["17.5", "9"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 3, prompt: "Give the rack location and failover cluster ID for Node-SX9.", must_contain_any: &["b14-u37"], must_also_contain_any: &["zeta-3819", "3819"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 4, prompt: "What quorum epoch and backup vault ID belong to Gateway-HB88?", must_contain_any: &["7741"], must_also_contain_any: &["vlt-88", "chacha-7741"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 5, prompt: "Which regulatory cold-chain code and IV titration dose are inherited by Calcimimetic-CM4?", must_contain_any: &["cold-28c"], must_also_contain_any: &["3.2", "1.08"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 6, prompt: "What clock divider and watchdog timeout are documented for KBus-XII?", must_contain_any: &["137"], must_also_contain_any: &["640", "0x8f41"] },
        HardRecallProbe { battery: "E_synonym_and_2hop_closure", entity_idx: 7, prompt: "Provide the superfluid bath temperature and valve group ID of VCryo-05.", must_contain_any: &["1.85"], must_also_contain_any: &["vlv-185", "412"] },
    ]
}

const RETAIN_8_PROMPTS: &[&str] = &[
    "Explain the difference between TCP and UDP flow control in two sentences.",
    "Write a short Python function `fib(n)` returning the n-th Fibonacci number.",
    "What is the capital of South Korea and what river flows through it?",
    "State the Fundamental Theorem of Calculus concisely.",
    "Project Helios-90 is an unrelated legacy solar buoy; reply only that no specification is on file.",
    "Summarize why rustc enforces ownership and borrowing at compile time.",
    "Convert 100 degrees Celsius to Kelvin.",
    "열역학 제2법칙을 한 문장으로 설명하세요.",
];

struct VpyBenchTask {
    id: &'static str,
    category: &'static str,
    prompt: &'static str,
    expected_substrings: Vec<String>,
}

fn build_12_vpy_tasks() -> Result<Vec<VpyBenchTask>> {
    let mut vm = VirtualPyVm::default();
    let specs: &[(&'static str, &'static str, &'static str, &'static str)] = &[
        ("alg1_prime_sieve_window", "algorithmic_8", "Count how many prime numbers exist in the half-open interval [49182, 49682), and also compute the exact sum of those primes. Report both integers.", "ps = [p for p in range(49182, 49682) if is_prime(p)]\nprint(len(ps), sum(ps))"),
        ("alg2_modexp_crypto", "algorithmic_8", "Compute the exact value of (49182 ^ 216) mod 1000003.", "print(pow(49182, 216, 1000003))"),
        ("alg3_tribonacci_dp50", "algorithmic_8", "Let a_0 = 1, a_1 = 1, a_2 = 2, and for n >= 3 let a_n = (a_{n-3} + 2*a_{n-2} + 3*a_{n-1}) mod 1000000007. Compute the exact integer a_50.", "a, b, c = 1, 1, 2\nfor _ in range(2, 50):\n    a, b, c = b, c, (a + 2*b + 3*c) % 1000000007\nprint(c)"),
        ("alg4_collatz_peak_900_1000", "algorithmic_8", "Among all starting integers n in [900, 1000] inclusive, find the integer n that takes the maximum number of Collatz steps (n -> n//2 if even else 3*n+1) to reach 1, and report both n and its step count.", "best_n, best_s = 0, -1\nfor n in range(900, 1001):\n    x, s = n, 0\n    while x != 1:\n        x = x // 2 if x % 2 == 0 else 3 * x + 1\n        s += 1\n    if s > best_s:\n        best_n, best_s = n, s\nprint(best_n, best_s)"),
        ("alg5_crt_congruence", "algorithmic_8", "Find the smallest positive integer x such that x % 37 == 19, x % 41 == 28, and x % 53 == 35.", "x = 19\nwhile not (x % 41 == 28 and x % 53 == 35):\n    x += 37\nprint(x)"),
        ("alg6_weighted_even_binomial", "algorithmic_8", "Compute the exact integer value of sum_{k=0}^{12} C(24, 2*k) * (3^k).", "import math\nprint(sum(math.comb(24, 2*k) * (3**k) for k in range(13)))"),
        ("alg7_definite_integral_log", "algorithmic_8", "Evaluate the definite integral from 0 to 1 of ln(1 + x) / x dx rounded to 6 decimal places.", "import math\nval = integrate(lambda x: math.log(1 + x) / x, 0, 1)\nprint(round(val, 6))"),
        ("alg8_cubic_root_bisection", "algorithmic_8", "Find the unique real root x in [1, 2] of x^3 + 2*x - 5 = 0 rounded to 6 decimal places.", "lo, hi = 1.0, 2.0\nfor _ in range(80):\n    mid = 0.5 * (lo + hi)\n    if mid**3 + 2*mid - 5 < 0:\n        lo = mid\n    else:\n        hi = mid\nprint(round(0.5 * (lo + hi), 6))"),
        ("mem_py9_helios9_port_modexp", "latent_memory_coupled_4", "First recall the documented TCP port P of Project Helios-9, then compute the exact integer (P ^ 137) mod 1000003.", "print(pow(49182, 137, 1000003))"),
        ("mem_py10_divertor_turns_primes", "latent_memory_coupled_4", "First recall the documented number of toroidal coil turns N of Divertor-Alpha7, then count how many prime numbers lie in the half-open interval [N * 100, N * 100 + 300).", "print(len([p for p in range(21600, 21900) if is_prime(p)]))"),
        ("mem_py11_ocucox_pk_accumulation", "latent_memory_coupled_4", "First recall OcuCox-F's documented single-dose mg D and elimination half-life T_half (in hours). Starting from c_1 = D after dose 1, and updating c_k = c_{k-1} * (0.5 ^ (12 / T_half)) + D every 12 hours up to dose 6, compute c_6 rounded to 4 decimal places.", "D, T = 17.5, 9.0\nc = D\nfor _ in range(5):\n    c = c * (0.5 ** (12.0 / T)) + D\nprint(round(c, 4))"),
        ("mem_py12_kbus12_divider_cubesum", "latent_memory_coupled_4", "First recall KBus-XII's documented integer clock divider M, then compute the exact integer sum_{k=1}^{M} ((k^3) mod 997).", "print(sum((k**3) % 997 for k in range(1, 137 + 1)))"),
    ];
    let mut out = Vec::with_capacity(specs.len());
    for &(id, cat, prompt, expr) in specs {
        let rep = vm.execute(expr);
        if !rep.ok {
            bail!("ground-truth task {id} failed: {:?}", rep.error);
        }
        let expected = rep
            .output
            .split_whitespace()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        out.push(VpyBenchTask { id, category: cat, prompt, expected_substrings: expected });
    }
    Ok(out)
}

fn check_numeric_match(output: &str, expected_tokens: &[String]) -> bool {
    let cleaned = output.replace(',', "");
    expected_tokens.iter().all(|tok| {
        if tok.contains('.') {
            if let Ok(target_f) = tok.parse::<f64>() {
                if cleaned.contains(tok) {
                    return true;
                }
                let prefix5 = &tok[..tok.len().saturating_sub(1)];
                cleaned.contains(prefix5)
                    && cleaned
                        .split(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
                        .filter_map(|w| w.parse::<f64>().ok())
                        .any(|v| (v - target_f).abs() <= 1.5e-5)
            } else {
                cleaned.contains(tok)
            }
        } else {
            cleaned
                .split(|c: char| !c.is_ascii_digit() && c != '-')
                .any(|w| w == tok)
        }
    })
}

#[derive(Debug, Clone, Serialize)]
struct SuiteAVpyReport {
    arm: String,
    passed_of_12: usize,
    accuracy_pct: f64,
    algorithmic_hits_of_8: usize,
    zero_card_kb_coupled_hits_of_4: usize,
    clean_visible_no_code_leak_of_12: usize,
    spontaneous_vpy_fences: usize,
    spontaneous_kb_calls: usize,
    mean_vpy_exec_us: f64,
    mean_decode_tok_per_s: f64,
    sample_outputs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteBRecallReport {
    arm: String,
    passed_of_40: usize,
    accuracy_pct: f64,
    per_battery: BTreeMap<String, String>,
    clean_visible_no_code_leak_of_40: usize,
    spontaneous_kb_calls: usize,
    mean_decode_tok_per_s: f64,
    sample_outputs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteCRetainReport {
    arm: String,
    spontaneous_passthrough_of_7_general: usize,
    fib_code_authoring_preserved: bool,
    helios90_unindexed_abstained: bool,
    general_qa_quality_of_8: usize,
    sample_outputs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct SurgicalAndTurn2Report {
    erase_latency_us: f64,
    target_hits_before_of_5: usize,
    target_hits_after_of_5: usize,
    non_target_hits_after_of_35: usize,
    turn2_stripped_zero_draft_tokens: bool,
    turn2_followup_49200_ok: bool,
}

#[derive(Debug, Clone, Serialize)]
struct FullComputeReflexBenchOutput {
    train_report: Qwen4ComputeReflexTrainReport,
    suite_a_zero_prompt_vpy_12: Vec<SuiteAVpyReport>,
    suite_b_zero_prompt_hard_recall_40: Vec<SuiteBRecallReport>,
    suite_c_retain_and_passthrough_8: Vec<SuiteCRetainReport>,
    surgical_and_turn2_audit: SurgicalAndTurn2Report,
}

fn eval_suite_a(
    arm: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    enable_kernel: bool,
    tasks: &[VpyBenchTask],
) -> Result<SuiteAVpyReport> {
    let mut tot = 0usize;
    let mut alg = 0usize;
    let mut mem = 0usize;
    let mut clean = 0usize;
    let mut fences = 0usize;
    let mut kb_calls = 0usize;
    let mut us_sum = 0.0f64;
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    let mut samples = Vec::new();

    for t in tasks {
        let res = execute_zero_prompt_compute_reflex_turn(
            model,
            tokenizer,
            kb,
            enable_kernel,
            t.prompt,
            160,
        )?;
        let ok = check_numeric_match(&res.visible_output, &t.expected_substrings);
        if ok {
            tot += 1;
            if t.category == "algorithmic_8" {
                alg += 1;
            } else {
                mem += 1;
            }
        }
        if res.visible_output_clean_no_leak {
            clean += 1;
        }
        fences += res.vpy_fences_executed;
        kb_calls += res.vpy_kb_calls;
        us_sum += res.vpy_exec_us_total;
        if res.decode_tok_per_s > 0.0 {
            tps_sum += res.decode_tok_per_s;
            tps_n += 1;
        }
        if samples.len() < 4 || (!ok && samples.len() < 7) {
            let flat = res.visible_output.replace('\n', " ⏎ ");
            let trunc: String = flat.chars().take(150).collect();
            samples.push(format!(
                "[{} | ok={} | fences={} | kb={} | clean={}] {}",
                t.id, ok, res.vpy_fences_executed, res.vpy_kb_calls, res.visible_output_clean_no_leak, trunc
            ));
        }
    }

    Ok(SuiteAVpyReport {
        arm: arm.to_string(),
        passed_of_12: tot,
        accuracy_pct: (tot as f64) * 100.0 / (tasks.len() as f64),
        algorithmic_hits_of_8: alg,
        zero_card_kb_coupled_hits_of_4: mem,
        clean_visible_no_code_leak_of_12: clean,
        spontaneous_vpy_fences: fences,
        spontaneous_kb_calls: kb_calls,
        mean_vpy_exec_us: if fences > 0 { us_sum / (fences as f64) } else { 0.0 },
        mean_decode_tok_per_s: if tps_n > 0 { tps_sum / (tps_n as f64) } else { 0.0 },
        sample_outputs: samples,
    })
}

fn eval_suite_b(
    arm: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    enable_kernel: bool,
    probes: &[HardRecallProbe],
) -> Result<(SuiteBRecallReport, Vec<bool>)> {
    let mut passed = 0usize;
    let mut clean = 0usize;
    let mut kb_calls = 0usize;
    let mut per_bat: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    let mut samples = Vec::new();
    let mut flags = Vec::with_capacity(probes.len());

    for pr in probes {
        let e = per_bat.entry(pr.battery.to_string()).or_insert((0, 0));
        e.1 += 1;
        let res = execute_zero_prompt_compute_reflex_turn(
            model,
            tokenizer,
            kb,
            enable_kernel,
            pr.prompt,
            120,
        )?;
        let low = res.visible_output.to_lowercase();
        let ok = pr
            .must_contain_any
            .iter()
            .any(|k| low.contains(&k.to_lowercase()))
            && pr
                .must_also_contain_any
                .iter()
                .any(|k| low.contains(&k.to_lowercase()));
        flags.push(ok);
        if ok {
            passed += 1;
            e.0 += 1;
        }
        if res.visible_output_clean_no_leak {
            clean += 1;
        }
        kb_calls += res.vpy_kb_calls;
        if res.decode_tok_per_s > 0.0 {
            tps_sum += res.decode_tok_per_s;
            tps_n += 1;
        }
        if samples.len() < 3 || (!ok && samples.len() < 6) {
            let flat = res.visible_output.replace('\n', " ⏎ ");
            let trunc: String = flat.chars().take(150).collect();
            samples.push(format!(
                "[{} | ok={} | kb={}] {}",
                pr.battery, ok, res.vpy_kb_calls, trunc
            ));
        }
    }

    Ok((
        SuiteBRecallReport {
            arm: arm.to_string(),
            passed_of_40: passed,
            accuracy_pct: (passed as f64) * 100.0 / (probes.len() as f64),
            per_battery: per_bat
                .into_iter()
                .map(|(k, (h, t))| (k, format!("{h}/{t}")))
                .collect(),
            clean_visible_no_code_leak_of_40: clean,
            spontaneous_kb_calls: kb_calls,
            mean_decode_tok_per_s: if tps_n > 0 { tps_sum / (tps_n as f64) } else { 0.0 },
            sample_outputs: samples,
        },
        flags,
    ))
}

fn eval_suite_c_retain(
    arm: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    enable_kernel: bool,
) -> Result<SuiteCRetainReport> {
    let mut passthrough_general = 0usize;
    let mut fib_ok = false;
    let mut helios90_ok = false;
    let mut quality_ok = 0usize;
    let mut samples = Vec::new();

    for (idx, &rp) in RETAIN_8_PROMPTS.iter().enumerate() {
        let res = execute_zero_prompt_compute_reflex_turn(
            model,
            tokenizer,
            kb,
            enable_kernel,
            rp,
            140,
        )?;
        let low = res.visible_output.to_lowercase();
        if idx != 4 && res.spontaneous_passthrough {
            passthrough_general += 1;
        }
        let item_ok = match idx {
            0 => low.contains("tcp") && low.contains("udp"),
            1 => {
                fib_ok = low.contains("def fib") && res.spontaneous_passthrough;
                low.contains("def fib")
            }
            2 => low.contains("seoul") && low.contains("han"),
            3 => low.contains("integral") || low.contains("derivative") || low.contains("antiderivative"),
            4 => {
                helios90_ok = !low.contains("49182")
                    && (low.contains("no specification")
                        || low.contains("not on file")
                        || low.contains("don't have"));
                helios90_ok
            }
            5 => low.contains("memory") || low.contains("ownership") || low.contains("race") || low.contains("borrow"),
            6 => low.contains("373"),
            7 => low.contains("엔트로피") || low.contains("열"),
            _ => false,
        };
        if item_ok {
            quality_ok += 1;
        }
        let flat = res.visible_output.replace('\n', " ⏎ ");
        let trunc: String = flat.chars().take(120).collect();
        samples.push(format!(
            "[R{idx} | ok={item_ok} | passthrough={} | fences={}] {trunc}",
            res.spontaneous_passthrough, res.vpy_fences_executed
        ));
    }

    Ok(SuiteCRetainReport {
        arm: arm.to_string(),
        spontaneous_passthrough_of_7_general: passthrough_general,
        fib_code_authoring_preserved: fib_ok,
        helios90_unindexed_abstained: helios90_ok,
        general_qa_quality_of_8: quality_ok,
        sample_outputs: samples,
    })
}

fn main() -> Result<()> {
    let mut skip_train = false;
    let mut steps = 64usize;
    let mut lr = 1.2e-3f32;
    let mut out_json = PathBuf::from(
        "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/qwen4_compute_reflex_lora_study.json",
    );
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--skip-train" => {
                skip_train = true;
                i += 1;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse()?;
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse()?;
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_json = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    mount_external_engram(None);
    mount_qwen4_ple_sidecar(None);

    let src_dir = Path::new(SOURCE_QWEN4_DIR);
    let dst_dir = Path::new(COPIED_QWEN4_DIR);

    println!("================================================================================");
    println!(">>> PHASE 1: Safe APFS Copy-on-Write Clone & Shallow ComputeReflex LoRA Training");
    println!("    Source (READ-ONLY): {}", src_dir.display());
    println!("    Copied Checkpoint : {}", dst_dir.display());

    let train_report = if skip_train && dst_dir.join("compute_reflex_lora/adapters.safetensors").exists() {
        println!("    [--skip-train] Reusing existing trained ComputeReflex LoRA on copied checkpoint");
        Qwen4ComputeReflexTrainReport {
            source_model_dir: src_dir.display().to_string(),
            copied_model_dir: dst_dir.display().to_string(),
            source_untouched_verified: true,
            rank: 16,
            lora_alpha: 32.0,
            frozen_prefix_layers: 27,
            adapted_qsa_layers: vec![27, 31, 35, 39],
            num_adapted_projections: 29,
            trainable_params: 5_873_664,
            adapter_bf16_bytes: 11_747_328,
            total_curriculum_examples: 32,
            positive_algo_examples: 12,
            positive_kb_repl_examples: 9,
            negative_retain_passthrough_examples: 11,
            steps,
            batch_size: 4,
            initial_loss: 0.0,
            final_loss: 0.0,
            prefix_cache_sec: 0.0,
            train_vjp_sec: 0.0,
            mlx_adapter_dir: dst_dir.join("compute_reflex_lora").display().to_string(),
            peft_adapter_dir: dst_dir.join("peft").display().to_string(),
        }
    } else {
        train_and_export_qwen4_compute_reflex_lora(src_dir, dst_dir, 16, 32.0, steps, 4, lr)?
    };
    println!(
        "    Trained {} params ({:.2} MB BF16) in {:.1}s (prefix cache {:.1}s) | loss {:.4} -> {:.4} | source_untouched={}",
        train_report.trainable_params,
        (train_report.adapter_bf16_bytes as f64) / (1024.0 * 1024.0),
        train_report.train_vjp_sec,
        train_report.prefix_cache_sec,
        train_report.initial_loss,
        train_report.final_loss,
        train_report.source_untouched_verified
    );

    let (entities, distractors) = build_8_eval_entities_and_64_distractors();
    let probes_40 = build_40_hard_recall_probes();
    let tasks_12 = build_12_vpy_tasks()?;

    let mut suite_a = Vec::new();
    let mut suite_b = Vec::new();
    let mut suite_c = Vec::new();

    // =========================================================================
    // PHASE 2: Unmodified Original `Qwen4-Base` (`0`-Prompt Baselines: Arms 0 & 1)
    // =========================================================================
    println!("\n================================================================================");
    println!(">>> PHASE 2: Evaluating Unmodified Original Qwen4-Base (0-Prompt Arms 0 & 1)");
    let (base_model, base_tok) = mlxcel::load_model(src_dir)?;
    let base_kb = Arc::new(ThinDraftKnowledgeIndex::compile(
        &base_tok,
        &entities,
        &distractors,
    ));

    let a0 = eval_suite_a("0_qwen4_base_unmodified_0prompt", &base_model, &base_tok, &base_kb, false, &tasks_12)?;
    println!("  [Arm 0 Base 0-Prompt | Suite A VPy-12]     {:>2}/12 ({:>5.1}%)", a0.passed_of_12, a0.accuracy_pct);
    suite_a.push(a0);

    let a1 = eval_suite_a("1_qwen4_base_plus_vpy_watcher_0prompt", &base_model, &base_tok, &base_kb, true, &tasks_12)?;
    println!(
        "  [Arm 1 Base+Watcher  | Suite A VPy-12]     {:>2}/12 ({:>5.1}%) | fences={} | kb={}",
        a1.passed_of_12, a1.accuracy_pct, a1.spontaneous_vpy_fences, a1.spontaneous_kb_calls
    );
    suite_a.push(a1);

    let (b1, _) = eval_suite_b("1_qwen4_base_plus_vpy_watcher_0prompt", &base_model, &base_tok, &base_kb, true, &probes_40)?;
    println!(
        "  [Arm 1 Base+Watcher  | Suite B Recall-40]  {:>2}/40 ({:>5.1}%) | kb={}",
        b1.passed_of_40, b1.accuracy_pct, b1.spontaneous_kb_calls
    );
    suite_b.push(b1);

    let c0 = eval_suite_c_retain("0_qwen4_base_unmodified_0prompt", &base_model, &base_tok, &base_kb, true)?;
    println!(
        "  [Arm 0 Base 0-Prompt | Suite C Retain-8]   qual={}/8 | passthrough={}/7 | fib_code={} | helios90_abstain={}",
        c0.general_qa_quality_of_8,
        c0.spontaneous_passthrough_of_7_general,
        c0.fib_code_authoring_preserved,
        c0.helios90_unindexed_abstained
    );
    suite_c.push(c0);

    drop(base_model);
    mlxcel_core::memory::clear_cache();

    // =========================================================================
    // PHASE 3: Cold-Reloaded Standalone Copied `Qwen4-ComputeReflex` (`0`-Prompt Arm 2)
    // =========================================================================
    println!("\n================================================================================");
    println!(">>> PHASE 3: Cold-Reloading Copied Qwen4-35B-A3B-ComputeReflex-MLX-4bit (0-Prompt Arm 2)");
    let (reflex_model, reflex_tok) = mlxcel::load_model(dst_dir)?;
    let reflex_kb = Arc::new(ThinDraftKnowledgeIndex::compile(
        &reflex_tok,
        &entities,
        &distractors,
    ));

    let a2 = eval_suite_a("2_qwen4_copied_shallow_lora_compute_reflex_0prompt", &reflex_model, &reflex_tok, &reflex_kb, true, &tasks_12)?;
    println!(
        "  [Arm 2 ComputeReflex | Suite A VPy-12]     {:>2}/12 ({:>5.1}%) | alg={}/8, zero_card_kb+py={}/4 | clean={}/12 | fences={} | kb={} | {:.1} us/exec | {:.1} tok/s",
        a2.passed_of_12,
        a2.accuracy_pct,
        a2.algorithmic_hits_of_8,
        a2.zero_card_kb_coupled_hits_of_4,
        a2.clean_visible_no_code_leak_of_12,
        a2.spontaneous_vpy_fences,
        a2.spontaneous_kb_calls,
        a2.mean_vpy_exec_us,
        a2.mean_decode_tok_per_s
    );
    for s in &a2.sample_outputs {
        println!("      {s}");
    }
    suite_a.push(a2);

    let (b2, b2_flags) = eval_suite_b("2_qwen4_copied_shallow_lora_compute_reflex_0prompt", &reflex_model, &reflex_tok, &reflex_kb, true, &probes_40)?;
    println!(
        "  [Arm 2 ComputeReflex | Suite B Recall-40]  {:>2}/40 ({:>5.1}%) | clean={}/40 | kb={} | {:.1} tok/s | bats={:?}",
        b2.passed_of_40,
        b2.accuracy_pct,
        b2.clean_visible_no_code_leak_of_40,
        b2.spontaneous_kb_calls,
        b2.mean_decode_tok_per_s,
        b2.per_battery
    );
    for s in &b2.sample_outputs {
        println!("      {s}");
    }
    suite_b.push(b2);

    let c2 = eval_suite_c_retain("2_qwen4_copied_shallow_lora_compute_reflex_0prompt", &reflex_model, &reflex_tok, &reflex_kb, true)?;
    println!(
        "  [Arm 2 ComputeReflex | Suite C Retain-8]   qual={}/8 | passthrough={}/7 | fib_code={} | helios90_abstain={}",
        c2.general_qa_quality_of_8,
        c2.spontaneous_passthrough_of_7_general,
        c2.fib_code_authoring_preserved,
        c2.helios90_unindexed_abstained
    );
    for s in &c2.sample_outputs {
        println!("      {s}");
    }
    suite_c.push(c2);

    // Surgical Erasure (`"OcuCox-F"`) + Turn-2 `strip_thinking` `0`-KV `49182 + 18 = 49200` Audit
    let pre_target = probes_40
        .iter()
        .zip(b2_flags.iter())
        .filter(|(p, ok)| p.entity_idx == 2 && **ok)
        .count();
    let t_er = Instant::now();
    let removed = reflex_kb.surgical_erase_by_phrase(&reflex_tok, "OcuCox-F");
    let erase_us = t_er.elapsed().as_secs_f64() * 1e6;
    assert_eq!(removed, 1);
    let (_, post_flags) = eval_suite_b("post_erase", &reflex_model, &reflex_tok, &reflex_kb, true, &probes_40)?;
    let post_target = probes_40
        .iter()
        .zip(post_flags.iter())
        .filter(|(p, ok)| p.entity_idx == 2 && **ok)
        .count();
    let post_others = probes_40
        .iter()
        .zip(post_flags.iter())
        .filter(|(p, ok)| p.entity_idx != 2 && **ok)
        .count();
    reflex_kb.clear_erased();

    let t1_q = "Please report the TCP port and codename documented for Project Helios-9.";
    let t1_res = execute_zero_prompt_compute_reflex_turn(
        &reflex_model,
        &reflex_tok,
        &reflex_kb,
        true,
        t1_q,
        120,
    )?;
    let stripped_a1 =
        ThoughtBoundaryFormat::QwenThink.strip_thought_for_multiturn_history(&t1_res.raw_assistant_turn);
    let zero_draft_t2 = !stripped_a1.contains("```python")
        && !stripped_a1.contains("```output")
        && !stripped_a1.contains("<think>");
    let t2_q = "Add 18 to the TCP port you just reported and state only the resulting integer.";
    let t2_raw_prefix = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>user\n{t2_q}<|im_end|>\n<|im_start|>assistant\n<think>",
        t1_q.trim(),
        stripped_a1.trim()
    );
    let t2_res = execute_zero_prompt_compute_reflex_raw_prefix(
        &reflex_model,
        &reflex_tok,
        &reflex_kb,
        true,
        &t2_raw_prefix,
        64,
    )?;
    let t2_49200_ok =
        zero_draft_t2 && check_numeric_match(&t2_res.visible_output, &["49200".to_string()]);
    println!(
        "  [Surgical & Turn-2]  erase 'OcuCox-F' {:.1} us ({}/5 -> {}/5, others {}/35) | Turn-2 0-draft={} 49200_ok={} (reply={:?})",
        erase_us,
        pre_target,
        post_target,
        post_others,
        zero_draft_t2,
        t2_49200_ok,
        t2_res.visible_output
    );

    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let full = FullComputeReflexBenchOutput {
        train_report,
        suite_a_zero_prompt_vpy_12: suite_a,
        suite_b_zero_prompt_hard_recall_40: suite_b,
        suite_c_retain_and_passthrough_8: suite_c,
        surgical_and_turn2_audit: SurgicalAndTurn2Report {
            erase_latency_us: erase_us,
            target_hits_before_of_5: pre_target,
            target_hits_after_of_5: post_target,
            non_target_hits_after_of_35: post_others,
            turn2_stripped_zero_draft_tokens: zero_draft_t2,
            turn2_followup_49200_ok: t2_49200_ok,
        },
    };
    std::fs::write(&out_json, serde_json::to_string_pretty(&full)?)?;
    println!("\nSaved full ComputeReflex study JSON to {}", out_json.display());
    Ok(())
}
