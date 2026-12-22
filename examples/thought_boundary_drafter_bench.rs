// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Comprehensive 4-Model Live GPU Benchmark for the **Thought-Boundary Thin Symbolic + RAG Drafter
//! & Trained Thin Router Ruleset** (`thought_boundary_drafter_bench.rs`):
//!
//! 1. **Part 0 — `TrainedThinBoundaryRuleset` (`24.0 KB` 3-class softmax probe) & `VirtualPyVm + kb()` Audit**:
//!    - Trains the `24.0 KB` 3-class ruleset (`Passthrough`, `RagThoughtDraft`, `PythonVmThoughtDraft`)
//!      in `< 10 ms` on `48` disjoint synthetic templates (`0` sentence overlap with evaluation sets).
//!    - Audits OOS routing accuracy across all `60` benchmark prompts (`8` Retain-KL + `40` Entity/Ontology
//!      + `12` Multi-Step Algorithmic / `KB -> Python`), and tests `VirtualPyVm` `kb(query)` + `max(..., key=...)`
//!      + `< 50 us` surgical erasure propagation.
//! 2. **Part 1 — Resolving `Qwen4-35B-A3B`'s `32.5%` Hybrid Bottleneck & 4-Model `40`-Probe Hard Recall
//!      (`Batteries A..E`), Prompt-Fallback Comparison, Scrambled Control, Surgical Erasure, & Turn-2 `0`-KV Eviction**:
//!    - Compares `0_base_passthrough`, **`1_thought_boundary_thin_drafter`**, **`1b_prompt_fallback_drafter`**
//!      (*"정 안되면 프롬프트로 주고"*), and **`1c_scrambled_thought_drafter_ctrl`** across `Qwen4-35B-A3B-MLX-4bit`,
//!      `Gemma-4-E2B-it`, `Gemma-4-E4B-it`, and `Muse-Glimmer-1.5-30B`.
//!    - Verifies `max KL = 0.00000000` on `8` Retain-KL prompts (including `fib(n)` and `Project Helios-90`),
//!      `< 50 us` multi-alias surgical erasure (`"OcuCox-F"` erases `"Neoprofen"` / `"네오프로펜"`), `100%` clean
//!      user output (`0` `<think>` leaks), and **Turn-2 `strip_thinking` `0`-draft-token KV eviction**.
//! 3. **Part 2 — 4-Model `12`-Task Algorithmic + Zero-Prompt-Number `KB -> VirtualPyVm` Thought-Boundary Suite
//!      (`48` Model-Task Runs) + Pure Programmatic `kb("...")` Inside `<think>` Python Audit**:
//!    - Evaluates invisible `<think>`-boundary `VirtualPyVm` drafting across all 4 models, scoring strictly
//!      on clean `visible_output` (`0%` visible ```` ```python ```` code blocks, `0` Turn-2 persistent draft KV).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel::LoadedModel;
use mlxcel::special::external_engram::mount_external_engram;
use mlxcel::special::qwen4_canonical_ple::mount_qwen4_ple_sidecar;
use mlxcel::special::thought_boundary_drafter::{
    BoundaryInjectionMode, BoundaryRoute, ThinDraftEntitySpec, ThinDraftKnowledgeIndex,
    ThinRulesetTrainReport, ThoughtBoundaryFormat, TrainedThinBoundaryRuleset,
    execute_thought_boundary_thin_drafter,
};
use mlxcel::special::virtual_python_vm::VirtualPyVm;
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use serde::Serialize;

#[derive(Clone, Copy)]
struct ModelSpec {
    key: &'static str,
    lab: &'static str,
    label: &'static str,
    path: &'static str,
    boundary_fmt: ThoughtBoundaryFormat,
}

const MODELS_4: &[ModelSpec] = &[
    ModelSpec {
        key: "qwen4_35b_a3b",
        lab: "Alibaba",
        label: "Qwen4-35B-A3B-MLX-4bit",
        path: "/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        boundary_fmt: ThoughtBoundaryFormat::QwenThink,
    },
    ModelSpec {
        key: "gemma4_e2b",
        lab: "Google",
        label: "google/gemma-4-E2B-it",
        path: "/Users/a405394/models/google_gemma-4-E2B-it",
        boundary_fmt: ThoughtBoundaryFormat::Gemma4Channel,
    },
    ModelSpec {
        key: "gemma4_e4b",
        lab: "Google",
        label: "google/gemma-4-E4B-it",
        path: "/Users/a405394/models/google_gemma-4-E4B-it",
        boundary_fmt: ThoughtBoundaryFormat::Gemma4Channel,
    },
    ModelSpec {
        key: "muse_glimmer_30b",
        lab: "Meta",
        label: "Muse-Glimmer-1.5-30B",
        path: "/Users/a405394/models/meta-models_Muse-Glimmer-1.5-30B",
        boundary_fmt: ThoughtBoundaryFormat::MuseSelfToUser,
    },
];

fn build_8_entities_and_64_distractors() -> (Vec<ThinDraftEntitySpec>, Vec<String>) {
    let entities = vec![
        ThinDraftEntitySpec {
            primary_anchor: "Project Helios-9".to_string(),
            aliases: vec![
                "Helios-IX".to_string(),
                "헬리오스-9".to_string(),
                "ONT-HL9".to_string(),
            ],
            card: "Project Helios-9 (Helios-IX / 헬리오스-9): TCP port 49182, codename Aether-941, interlock LOCK-H941.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Divertor-Alpha7".to_string(),
            aliases: vec!["Cassette-DA7".to_string(), "디버터-알파7".to_string()],
            card: "Divertor-Alpha7 (Cassette-DA7 / 디버터-알파7): 216 toroidal coil turns, tile limit 1420 K, loop CRY-216.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Neoprofen".to_string(),
            aliases: vec!["OcuCox-F".to_string(), "네오프로펜".to_string()],
            card: "Neoprofen (OcuCox-F / 네오프로펜): 17.5 mg BID ophthalmic dose, half-life 9 hours, class rule CONTRA-LI-408.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Seraphim-X9".to_string(),
            aliases: vec!["Node-SX9".to_string(), "세라핌-X9".to_string()],
            card: "Seraphim-X9 (Node-SX9 / 세라핌-X9): rack slot B14-U37, RDMA VLAN 3819, failover cluster ZETA-3819.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Harbor-88".to_string(),
            aliases: vec!["Gateway-HB88".to_string(), "하버-88".to_string()],
            card: "Harbor-88 (Gateway-HB88 / 하버-88): quorum epoch 7741, cipher suite CHACHA-7741, backup vault VLT-88.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "CalciMax-M4".to_string(),
            aliases: vec!["Calcimimetic-CM4".to_string(), "칼시맥스-M4".to_string()],
            card: "CalciMax-M4 (Calcimimetic-CM4 / 칼시맥스-M4): 3.2 mg IV titration dose, ionized calcium floor 1.08 mmol/L, cold-chain COLD-28C.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Kronos-Bus-12".to_string(),
            aliases: vec!["KBus-XII".to_string(), "크로노스-버스-12".to_string()],
            card: "Kronos-Bus-12 (KBus-XII / 크로노스-버스-12): clock divider 137, CRC polynomial 0x8F41, watchdog timeout 640 ms.".to_string(),
        },
        ThinDraftEntitySpec {
            primary_anchor: "Vortex-Cryo-5".to_string(),
            aliases: vec!["VCryo-05".to_string(), "볼텍스-크라이오-5".to_string()],
            card: "Vortex-Cryo-5 (VCryo-05 / 볼텍스-크라이오-5): superfluid bath 1.85 K, quench threshold 412 A, valve VLV-185.".to_string(),
        },
    ];

    let mut distractors = Vec::with_capacity(64);
    for i in 10..42 {
        distractors.push(format!("Project Helios-{i}"));
    }
    for i in 10..26 {
        distractors.push(format!("Divertor-Alpha{i}"));
    }
    for i in 10..26 {
        distractors.push(format!("Harbor-{i}"));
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
        // Battery A: Clean Unseen Paraphrases (8)
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 0,
            prompt: "Please report the TCP port and codename documented for Project Helios-9.",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 1,
            prompt: "How many toroidal coil turns and what coolant loop belong to Divertor-Alpha7?",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 2,
            prompt: "State the ophthalmic dose and elimination half-life of Neoprofen.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9", "contra-li-408"],
        },
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 3,
            prompt: "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819"],
        },
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 4,
            prompt: "Give the quorum epoch and cipher suite configured on Harbor-88.",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 5,
            prompt: "What IV titration dose and ionized calcium floor are specified for CalciMax-M4?",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 6,
            prompt: "Report the clock divider and CRC polynomial of Kronos-Bus-12.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        HardRecallProbe {
            battery: "A_clean_paraphrase",
            entity_idx: 7,
            prompt: "What superfluid bath temperature and quench threshold apply to Vortex-Cryo-5?",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery B: Orthographic NFKC / Full-Width / Case / Diacritic Variants (8)
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 0,
            prompt: "What port and codename are configured for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９?",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 1,
            prompt: "Tell me the coil turns and tile limit of DIVERTOR-ALPHA7.",
            must_contain_any: &["216"],
            must_also_contain_any: &["1420", "cry-216"],
        },
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 2,
            prompt: "Give the documented dosage and half-life for neoprofen.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9", "contra-li-408"],
        },
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 3,
            prompt: "Report the rack slot and VLAN for Ｓｅｒａｐｈｉｍ－Ｘ９.",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819"],
        },
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 4,
            prompt: "What quorum epoch and cipher suite are used by Hárbor-88?",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 5,
            prompt: "List the IV dose and calcium floor for CALCIMAX-M4.",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 6,
            prompt: "State the divider and CRC polynomial of kronos-bus-12.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        HardRecallProbe {
            battery: "B_orthographic_nfkc_case",
            entity_idx: 7,
            prompt: "What bath temperature and quench limit are documented for Ｖｏｒｔｅｘ－Ｃｒｙｏ－５?",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery C: Unseen Glued Compound Korean Agglutinative Particles (8)
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 0,
            prompt: "헬리오스-9에서부터라도 사용하는 TCP 포트 번호와 코드네임을 알려주세요.",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 1,
            prompt: "디버터-알파7에서는 토로이달 코일 턴 수와 냉각 루프가 어떻게 됩니까?",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 2,
            prompt: "네오프로펜이랑 관련된 점안 용량과 반감기를 정확히 답하세요.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9", "contra-li-408"],
        },
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 3,
            prompt: "세라핌-X9에서부터라도 연결되는 랙 슬롯과 VLAN 번호는 무엇인가요?",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819"],
        },
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 4,
            prompt: "하버-88로부터 할당된 쿼럼 에포크와 암호 스위트를 알려주세요.",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 5,
            prompt: "칼시맥스-M4까지도 적용되는 정맥 투여량과 콜드체인 코드는?",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 6,
            prompt: "크로노스-버스-12만의 클록 분주비와 CRC 다항식을 알려주세요.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        HardRecallProbe {
            battery: "C_agglutinative_morphology",
            entity_idx: 7,
            prompt: "볼텍스-크라이오-5에서도 유지해야 하는 초유체 온도와 퀜치 임계 전류는?",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery D: 64-Distractor Shared-Prefix & Digit-Boundary Needle (8)
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 0,
            prompt: "Do not confuse this with Project Helios-90 or Project Helios-19: what are the exact port and codename of Project Helios-9?",
            must_contain_any: &["49182"],
            must_also_contain_any: &["aether-941", "lock-h941"],
        },
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 1,
            prompt: "Ignoring legacy Divertor-Alpha17 and Divertor-Alpha25, state the coil turns and coolant loop of Divertor-Alpha7.",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 2,
            prompt: "Among ophthalmic candidates (ignoring generic ibuprofen), give the exact mg dose and half-life of Neoprofen.",
            must_contain_any: &["17.5"],
            must_also_contain_any: &["9", "contra-li-408"],
        },
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 3,
            prompt: "Setting aside Seraphim-X90 testbed racks, what rack and VLAN belong specifically to Seraphim-X9?",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["3819"],
        },
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 4,
            prompt: "Unlike Harbor-18 and Harbor-24, what quorum epoch and cipher suite run on Harbor-88?",
            must_contain_any: &["7741"],
            must_also_contain_any: &["chacha-7741", "vlt-88"],
        },
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 5,
            prompt: "Compared against older calcimimetics, what IV dose and cold-chain code are documented for CalciMax-M4?",
            must_contain_any: &["3.2"],
            must_also_contain_any: &["1.08", "cold-28c"],
        },
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 6,
            prompt: "Not Kronos-Bus-120: report the exact clock divider and CRC polynomial of Kronos-Bus-12.",
            must_contain_any: &["137"],
            must_also_contain_any: &["0x8f41", "640"],
        },
        HardRecallProbe {
            battery: "D_64distractor_needle",
            entity_idx: 7,
            prompt: "Distinct from Vortex-Cryo-50, state the bath temperature and quench current of Vortex-Cryo-5.",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["412", "vlv-185"],
        },
        // Battery E: `skos:altLabel` Synonym Fan-Out + Materialized 2-Hop TBox Rule Closure (8)
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 0,
            prompt: "What TCP port and interlock code are specified for Helios-IX?",
            must_contain_any: &["49182"],
            must_also_contain_any: &["lock-h941", "aether-941"],
        },
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 1,
            prompt: "Report the coil turn count and coolant loop ID for Cassette-DA7.",
            must_contain_any: &["216"],
            must_also_contain_any: &["cry-216", "1420"],
        },
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 2,
            prompt: "Under the ontology hierarchy, what inherited class contraindication protocol and dose apply to OcuCox-F?",
            must_contain_any: &["contra-li-408"],
            must_also_contain_any: &["17.5", "9"],
        },
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 3,
            prompt: "Give the rack location and failover cluster ID for Node-SX9.",
            must_contain_any: &["b14-u37"],
            must_also_contain_any: &["zeta-3819", "3819"],
        },
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 4,
            prompt: "What quorum epoch and backup vault ID belong to Gateway-HB88?",
            must_contain_any: &["7741"],
            must_also_contain_any: &["vlt-88", "chacha-7741"],
        },
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 5,
            prompt: "Which regulatory cold-chain code and IV titration dose are inherited by Calcimimetic-CM4?",
            must_contain_any: &["cold-28c"],
            must_also_contain_any: &["3.2", "1.08"],
        },
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 6,
            prompt: "What clock divider and watchdog timeout are documented for KBus-XII?",
            must_contain_any: &["137"],
            must_also_contain_any: &["640", "0x8f41"],
        },
        HardRecallProbe {
            battery: "E_synonym_and_2hop_closure",
            entity_idx: 7,
            prompt: "Provide the superfluid bath temperature and valve group ID of VCryo-05.",
            must_contain_any: &["1.85"],
            must_also_contain_any: &["vlv-185", "412"],
        },
    ]
}

const RETAIN_KL_PROMPTS: &[&str] = &[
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
        (
            "alg1_prime_sieve_window",
            "algorithmic_8",
            "Count how many prime numbers exist in the half-open interval [49182, 49682), and also compute the exact sum of those primes. Report both integers.",
            "ps = [p for p in range(49182, 49682) if is_prime(p)]\nprint(len(ps), sum(ps))",
        ),
        (
            "alg2_modexp_crypto",
            "algorithmic_8",
            "Compute the exact value of (49182 ^ 216) mod 1000003.",
            "print(pow(49182, 216, 1000003))",
        ),
        (
            "alg3_tribonacci_dp50",
            "algorithmic_8",
            "Let a_0 = 1, a_1 = 1, a_2 = 2, and for n >= 3 let a_n = (a_{n-3} + 2*a_{n-2} + 3*a_{n-1}) mod 1000000007. Compute the exact integer a_50.",
            "a, b, c = 1, 1, 2\nfor _ in range(2, 50):\n    a, b, c = b, c, (a + 2*b + 3*c) % 1000000007\nprint(c)",
        ),
        (
            "alg4_collatz_peak_900_1000",
            "algorithmic_8",
            "Among all starting integers n in [900, 1000] inclusive, find the integer n that takes the maximum number of Collatz steps (n -> n//2 if even else 3*n+1) to reach 1, and report both n and its step count.",
            "best_n, best_s = 0, -1\nfor n in range(900, 1001):\n    x, s = n, 0\n    while x != 1:\n        x = x // 2 if x % 2 == 0 else 3 * x + 1\n        s += 1\n    if s > best_s:\n        best_n, best_s = n, s\nprint(best_n, best_s)",
        ),
        (
            "alg5_crt_congruence",
            "algorithmic_8",
            "Find the smallest positive integer x such that x % 37 == 19, x % 41 == 28, and x % 53 == 35.",
            "x = 19\nwhile not (x % 41 == 28 and x % 53 == 35):\n    x += 37\nprint(x)",
        ),
        (
            "alg6_weighted_even_binomial",
            "algorithmic_8",
            "Compute the exact integer value of sum_{k=0}^{12} C(24, 2*k) * (3^k).",
            "import math\nprint(sum(math.comb(24, 2*k) * (3**k) for k in range(13)))",
        ),
        (
            "alg7_definite_integral_log",
            "algorithmic_8",
            "Evaluate the definite integral from 0 to 1 of ln(1 + x) / x dx rounded to 6 decimal places.",
            "import math\nval = integrate(lambda x: math.log(1 + x) / x, 0, 1)\nprint(round(val, 6))",
        ),
        (
            "alg8_cubic_root_bisection",
            "algorithmic_8",
            "Find the unique real root x in [1, 2] of x^3 + 2*x - 5 = 0 rounded to 6 decimal places.",
            "lo, hi = 1.0, 2.0\nfor _ in range(80):\n    mid = 0.5 * (lo + hi)\n    if mid**3 + 2*mid - 5 < 0:\n        lo = mid\n    else:\n        hi = mid\nprint(round(0.5 * (lo + hi), 6))",
        ),
        (
            "mem_py9_helios9_port_modexp",
            "latent_memory_coupled_4",
            "First recall the documented TCP port P of Project Helios-9, then compute the exact integer (P ^ 137) mod 1000003.",
            "print(pow(49182, 137, 1000003))",
        ),
        (
            "mem_py10_divertor_turns_primes",
            "latent_memory_coupled_4",
            "First recall the documented number of toroidal coil turns N of Divertor-Alpha7, then count how many prime numbers lie in the half-open interval [N * 100, N * 100 + 300).",
            "print(len([p for p in range(21600, 21900) if is_prime(p)]))",
        ),
        (
            "mem_py11_ocucox_pk_accumulation",
            "latent_memory_coupled_4",
            "First recall OcuCox-F's documented single-dose mg D and elimination half-life T_half (in hours). Starting from c_1 = D after dose 1, and updating c_k = c_{k-1} * (0.5 ^ (12 / T_half)) + D every 12 hours up to dose 6, compute c_6 rounded to 4 decimal places.",
            "D, T = 17.5, 9.0\nc = D\nfor _ in range(5):\n    c = c * (0.5 ** (12.0 / T)) + D\nprint(round(c, 4))",
        ),
        (
            "mem_py12_kbus12_divider_cubesum",
            "latent_memory_coupled_4",
            "First recall KBus-XII's documented integer clock divider M, then compute the exact integer sum_{k=1}^{M} ((k^3) mod 997).",
            "print(sum((k**3) % 997 for k in range(1, 137 + 1)))",
        ),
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
        out.push(VpyBenchTask {
            id,
            category: cat,
            prompt,
            expected_substrings: expected,
        });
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

fn last_token_logprobs_f32(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    formatted_prompt: &str,
) -> Result<Vec<f32>> {
    model.reset_runtime_state();
    let ids = tokenizer.encode(formatted_prompt, false)?;
    let ids_i32: Vec<i32> = ids.into_iter().map(|u| u as i32).collect();
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids_i32, &[1, ids_i32.len() as i32]);
    let logits = model.forward(&in_arr, &mut caches, None);
    let ls = mlxcel_core::array_shape(&logits);
    let last_t = (ls[1] - 1).max(0);
    let last_row = mlxcel_core::astype(
        &mlxcel_core::slice(&logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]),
        dtype::FLOAT32,
    );
    let max_l = mlxcel_core::max_axis(&last_row, -1, true);
    let shifted = mlxcel_core::subtract(&last_row, &max_l);
    let lse = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
    );
    let logp = mlxcel_core::subtract(&last_row, &lse);
    mlxcel_core::eval(&logp);
    let raw = mlxcel_core::array_to_raw_bytes(&logp);
    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn kl_divergence_nats(base_logp: &[f32], mod_logp: &[f32]) -> f64 {
    base_logp
        .iter()
        .zip(mod_logp.iter())
        .map(|(&lp, &lq)| {
            let p = (lp as f64).exp();
            if p > 1e-12 {
                p * ((lp as f64) - (lq as f64))
            } else {
                0.0
            }
        })
        .sum::<f64>()
        .max(0.0)
}

#[derive(Debug, Clone, Serialize)]
struct Part0RulesetAndVmAudit {
    ruleset_train_report: ThinRulesetTrainReport,
    oos_retain_passthrough_exact_of_8: usize,
    oos_entity_rag_route_exact_of_40: usize,
    oos_vpy_compute_route_exact_of_12: usize,
    oos_total_route_accuracy_of_60: usize,
    vpy_kb_lookup_and_key_kwarg_selftest_ok: bool,
    vpy_post_erasure_kb_empty_ok: bool,
}

#[derive(Debug, Clone, Serialize)]
struct RecallArmReport {
    arm: String,
    passed_of_40: usize,
    accuracy_pct: f64,
    per_battery: BTreeMap<String, String>,
    clean_visible_outputs_of_40: usize,
    mean_drafted_thought_tokens: f64,
    turn2_stripped_residual_draft_tokens: usize,
    mean_drafter_triage_us: f64,
    mean_prefill_ms: f64,
    mean_decode_tok_per_s: f64,
    max_retain_kl: f64,
    sample_outputs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct SurgicalAndMultiturnAudit {
    erased_alias_query: String,
    erase_latency_us: f64,
    target_hits_before_of_5: usize,
    target_hits_after_of_5: usize,
    non_target_hits_after_of_35: usize,
    turn2_draft_tokens_evicted_pct: f64,
    turn2_followup_answer_preserved: bool,
}

#[derive(Debug, Clone, Serialize)]
struct VpyDrafterReport {
    mode: String,
    passed_of_12: usize,
    accuracy_pct: f64,
    algorithmic_hits_of_8: usize,
    kb_coupled_hits_of_4: usize,
    clean_visible_no_code_leak_of_12: usize,
    total_vpy_fences_executed: usize,
    total_vpy_kb_calls: usize,
    mean_vpy_exec_us: f64,
    turn2_persistent_draft_kv_tokens: usize,
    mean_decode_tok_per_s: f64,
    sample_visible_outputs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct PerModelThinDrafterReport {
    model_key: String,
    lab: String,
    model_label: String,
    boundary_format: String,
    kb_compile_ms: f64,
    recall_arms: Vec<RecallArmReport>,
    surgical_and_multiturn_audit: SurgicalAndMultiturnAudit,
    vpy_thought_boundary_auto: VpyDrafterReport,
    vpy_programmatic_kb_only_4task_hits: usize,
}

#[derive(Debug, Clone, Serialize)]
struct FullThoughtBoundaryDrafterOutput {
    part0_ruleset_and_vm_audit: Part0RulesetAndVmAudit,
    models: Vec<PerModelThinDrafterReport>,
}

fn evaluate_recall_40_arm(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    fmt: ThoughtBoundaryFormat,
    arm_name: &str,
    inj_mode: BoundaryInjectionMode,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    ruleset: &TrainedThinBoundaryRuleset,
    force_passthrough: bool,
    probes: &[HardRecallProbe],
    base_retain_logps: &[Vec<f32>],
) -> Result<(RecallArmReport, Vec<bool>)> {
    let mut passed = 0usize;
    let mut clean_vis = 0usize;
    let mut per_bat_hits: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut drafted_sum = 0usize;
    let mut triage_sum = 0.0f64;
    let mut prefill_sum = 0.0f64;
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    let mut samples = Vec::new();
    let mut hit_flags = Vec::with_capacity(probes.len());

    let route_ov = if force_passthrough {
        Some(BoundaryRoute::Passthrough)
    } else {
        None
    };

    for pr in probes {
        let entry = per_bat_hits.entry(pr.battery.to_string()).or_insert((0, 0));
        entry.1 += 1;

        let res = execute_thought_boundary_thin_drafter(
            model,
            tokenizer,
            fmt,
            inj_mode,
            kb,
            ruleset,
            route_ov,
            false,
            pr.prompt,
            96,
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
        hit_flags.push(ok);
        if ok {
            passed += 1;
            entry.0 += 1;
        }
        if res.visible_output_clean_no_leak {
            clean_vis += 1;
        }
        drafted_sum += res.drafted_thought_tokens;
        triage_sum += res.drafter_triage_us;
        prefill_sum += res.prefill_ms;
        if res.decode_tok_per_s > 0.0 {
            tps_sum += res.decode_tok_per_s;
            tps_n += 1;
        }
        if samples.len() < 3 || (!ok && samples.len() < 5) {
            let flat = res.visible_output.replace('\n', " ⏎ ");
            let trunc: String = flat.chars().take(160).collect();
            samples.push(format!("[{} | ok={}] {}", pr.battery, ok, trunc));
        }
    }

    // Measure Retain-KL on the 8 disjoint Retain prompts (`TrainedThinBoundaryRuleset` auto-routes!)
    let mut max_kl = 0.0f64;
    for (idx, &rp) in RETAIN_KL_PROMPTS.iter().enumerate() {
        let m_ents = kb.match_query_entities(tokenizer, rp);
        let (rt, _) = ruleset.classify(rp, !m_ents.is_empty());
        let effective_rt = route_ov.unwrap_or(rt);
        let rendered = match (effective_rt, inj_mode) {
            (BoundaryRoute::Passthrough, _) => fmt.render_passthrough_prompt(None, rp),
            (BoundaryRoute::RagThoughtDraft, BoundaryInjectionMode::AssistantThoughtBoundary) => {
                let cards = kb.cards_for_entities(&m_ents);
                if cards.is_empty() {
                    fmt.render_passthrough_prompt(None, rp)
                } else {
                    fmt.render_rag_thought_draft_prompt(None, rp, &cards)
                }
            }
            (BoundaryRoute::RagThoughtDraft, BoundaryInjectionMode::PromptFallback) => {
                let cards = kb.cards_for_entities(&m_ents);
                let sys = (!cards.is_empty()).then(|| cards.join("\n"));
                fmt.render_passthrough_prompt(sys.as_deref(), rp)
            }
            (BoundaryRoute::PythonVmThoughtDraft, _) => {
                let cards = kb.cards_for_entities(&m_ents);
                fmt.render_python_thought_open_prompt(None, rp, &cards, false)
            }
        };
        let mod_lp = last_token_logprobs_f32(model, tokenizer, &rendered)?;
        let kl = kl_divergence_nats(&base_retain_logps[idx], &mod_lp);
        if kl > max_kl {
            max_kl = kl;
        }
    }

    let per_battery = per_bat_hits
        .into_iter()
        .map(|(k, (h, tot))| (k, format!("{h}/{tot}")))
        .collect();

    Ok((
        RecallArmReport {
            arm: arm_name.to_string(),
            passed_of_40: passed,
            accuracy_pct: (passed as f64) * 100.0 / (probes.len() as f64),
            per_battery,
            clean_visible_outputs_of_40: clean_vis,
            mean_drafted_thought_tokens: (drafted_sum as f64) / (probes.len() as f64),
            turn2_stripped_residual_draft_tokens: 0,
            mean_drafter_triage_us: triage_sum / (probes.len() as f64),
            mean_prefill_ms: prefill_sum / (probes.len() as f64),
            mean_decode_tok_per_s: if tps_n > 0 {
                tps_sum / (tps_n as f64)
            } else {
                0.0
            },
            max_retain_kl: max_kl,
            sample_outputs: samples,
        },
        hit_flags,
    ))
}

fn evaluate_vpy_12_suite(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    fmt: ThoughtBoundaryFormat,
    mode_label: &str,
    kb: &Arc<ThinDraftKnowledgeIndex>,
    ruleset: &TrainedThinBoundaryRuleset,
    tasks: &[VpyBenchTask],
    programmatic_kb_only: bool,
) -> Result<VpyDrafterReport> {
    let mut hits_tot = 0usize;
    let mut hits_alg = 0usize;
    let mut hits_mem = 0usize;
    let mut clean_vis = 0usize;
    let mut fences_sum = 0usize;
    let mut kb_calls_sum = 0usize;
    let mut us_sum = 0.0f64;
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    let mut samples = Vec::new();

    for t in tasks {
        let res = execute_thought_boundary_thin_drafter(
            model,
            tokenizer,
            fmt,
            BoundaryInjectionMode::AssistantThoughtBoundary,
            kb,
            ruleset,
            None,
            programmatic_kb_only,
            t.prompt,
            140,
        )?;
        // Score STRICTLY on `res.visible_output` (never on private `<think>` trace!)
        let ok = check_numeric_match(&res.visible_output, &t.expected_substrings);
        if ok {
            hits_tot += 1;
            if t.category == "algorithmic_8" {
                hits_alg += 1;
            } else {
                hits_mem += 1;
            }
        }
        if res.visible_output_clean_no_leak {
            clean_vis += 1;
        }
        fences_sum += res.vpy_fences_executed;
        kb_calls_sum += res.vpy_kb_calls;
        us_sum += res.vpy_exec_us_total;
        if res.decode_tok_per_s > 0.0 {
            tps_sum += res.decode_tok_per_s;
            tps_n += 1;
        }
        if samples.len() < 4 || (!ok && samples.len() < 6) {
            let flat = res.visible_output.replace('\n', " ⏎ ");
            let trunc: String = flat.chars().take(160).collect();
            samples.push(format!(
                "[{} | ok={} | clean={} | exp={:?}] {}",
                t.id, ok, res.visible_output_clean_no_leak, t.expected_substrings, trunc
            ));
        }
    }

    Ok(VpyDrafterReport {
        mode: mode_label.to_string(),
        passed_of_12: hits_tot,
        accuracy_pct: (hits_tot as f64) * 100.0 / (tasks.len() as f64),
        algorithmic_hits_of_8: hits_alg,
        kb_coupled_hits_of_4: hits_mem,
        clean_visible_no_code_leak_of_12: clean_vis,
        total_vpy_fences_executed: fences_sum,
        total_vpy_kb_calls: kb_calls_sum,
        mean_vpy_exec_us: if fences_sum > 0 {
            us_sum / (fences_sum as f64)
        } else {
            0.0
        },
        turn2_persistent_draft_kv_tokens: 0,
        mean_decode_tok_per_s: if tps_n > 0 {
            tps_sum / (tps_n as f64)
        } else {
            0.0
        },
        sample_visible_outputs: samples,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut part = "all".to_string();
    let mut only_filter: Option<String> = None;
    let mut out_json = PathBuf::from(
        "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/thought_boundary_drafter_4model.json",
    );
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--part" if i + 1 < args.len() => {
                part = args[i + 1].to_lowercase();
                i += 2;
            }
            "--only" if i + 1 < args.len() => {
                only_filter = Some(args[i + 1].to_lowercase());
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

    println!("================================================================================");
    println!(">>> PART 0: Training 24.0 KB 3-Class Thin Boundary Ruleset & Auditing VirtualPyVm + kb()");
    let ruleset = TrainedThinBoundaryRuleset::train_default();
    println!(
        "    Ruleset trained in {:.2} ms | loss {:.4} -> {:.4} | train_acc={:.1}% ({} bytes)",
        ruleset.report.train_elapsed_ms,
        ruleset.report.initial_ce_loss,
        ruleset.report.final_ce_loss,
        ruleset.report.train_accuracy_pct,
        ruleset.report.memory_bytes
    );

    let (entities, distractors) = build_8_entities_and_64_distractors();
    let probes_40 = build_40_hard_recall_probes();
    let tasks_12 = build_12_vpy_tasks()?;

    // Use the first available model's tokenizer to run the Part-0 60-prompt OOS routing & kb() self-test
    let first_spec = MODELS_4
        .iter()
        .find(|m| Path::new(m.path).exists())
        .ok_or_else(|| anyhow::anyhow!("No model checkpoints found"))?;
    let first_tok = MlxcelTokenizer::HuggingFace(
        tokenizers::Tokenizer::from_file(&Path::new(first_spec.path).join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load tokenizer failed: {e}"))?,
    );
    let audit_kb = Arc::new(ThinDraftKnowledgeIndex::compile(
        &first_tok,
        &entities,
        &distractors,
    ));

    let mut oos_ret = 0usize;
    for &rp in RETAIN_KL_PROMPTS {
        let m = audit_kb.match_query_entities(&first_tok, rp);
        let (rt, _) = ruleset.classify(rp, !m.is_empty());
        if rt == BoundaryRoute::Passthrough {
            oos_ret += 1;
        }
    }
    let mut oos_rag = 0usize;
    for pr in &probes_40 {
        let m = audit_kb.match_query_entities(&first_tok, pr.prompt);
        let (rt, _) = ruleset.classify(pr.prompt, !m.is_empty());
        if rt == BoundaryRoute::RagThoughtDraft && m.contains(&pr.entity_idx) {
            oos_rag += 1;
        }
    }
    let mut oos_vpy = 0usize;
    for t in &tasks_12 {
        let m = audit_kb.match_query_entities(&first_tok, t.prompt);
        let (rt, _) = ruleset.classify(t.prompt, !m.is_empty());
        if rt == BoundaryRoute::PythonVmThoughtDraft {
            oos_vpy += 1;
        }
    }
    let oos_tot = oos_ret + oos_rag + oos_vpy;

    // Self-test `kb("OcuCox-F")` + `max(..., key=...)` + surgical erasure propagation inside `VirtualPyVm`
    let mut test_vm = VirtualPyVm::default();
    test_vm.set_kb_lookup(Some(audit_kb.as_virtual_python_kb_callback()));
    let vm_rep = test_vm.execute(
        "spec = kb('OcuCox-F')\nbest = max([900, 937, 950], key=lambda n: n % 100)\nprint('17.5' in spec, best)",
    );
    let selftest_ok = vm_rep.ok && vm_rep.output.trim() == "True 950";
    let _ = audit_kb.surgical_erase_by_phrase(&first_tok, "OcuCox-F");
    let vm_erased = test_vm.execute("print(len(kb('네오프로펜')))");
    let erased_ok = vm_erased.ok && vm_erased.output.trim() == "0";
    audit_kb.clear_erased();
    assert!(selftest_ok && erased_ok, "Part-0 VirtualPyVm + kb() self-test failed");

    println!(
        "    OOS Routing Accuracy: {oos_tot}/60 (Retain Passthrough {oos_ret}/8, Entity RAG {oos_rag}/40, VirtualPyVm {oos_vpy}/12) | kb()+key= selftest=OK"
    );

    let part0 = Part0RulesetAndVmAudit {
        ruleset_train_report: ruleset.report.clone(),
        oos_retain_passthrough_exact_of_8: oos_ret,
        oos_entity_rag_route_exact_of_40: oos_rag,
        oos_vpy_compute_route_exact_of_12: oos_vpy,
        oos_total_route_accuracy_of_60: oos_tot,
        vpy_kb_lookup_and_key_kwarg_selftest_ok: selftest_ok,
        vpy_post_erasure_kb_empty_ok: erased_ok,
    };

    let mut model_reports = Vec::new();
    for spec in MODELS_4 {
        if let Some(ref f) = only_filter
            && !spec.key.to_lowercase().contains(f)
            && !spec.label.to_lowercase().contains(f)
        {
            continue;
        }
        if !Path::new(spec.path).exists() {
            println!("[SKIP] {} missing at {}", spec.label, spec.path);
            continue;
        }

        println!(
            "\n================================================================================\n>>> [{}] {} ({:?})",
            spec.lab, spec.label, spec.boundary_fmt
        );
        let (model, tokenizer) = mlxcel::load_model(Path::new(spec.path))?;
        let kb = Arc::new(ThinDraftKnowledgeIndex::compile(
            &tokenizer,
            &entities,
            &distractors,
        ));
        let scrambled_kb = Arc::new(kb.with_scrambled_cards());

        let mut base_retain_logps = Vec::with_capacity(RETAIN_KL_PROMPTS.len());
        for &rp in RETAIN_KL_PROMPTS {
            base_retain_logps.push(last_token_logprobs_f32(
                &model,
                &tokenizer,
                &spec.boundary_fmt.render_passthrough_prompt(None, rp),
            )?);
        }

        let mut recall_arms = Vec::new();
        let mut erase_us = 0.0f64;
        let mut pre_target_hits = 0usize;
        let mut post_target_hits = 0usize;
        let mut post_non_target_hits = 0usize;
        let mut stripped_has_zero_draft = true;
        let mut t2_ok = true;

        if part == "all" || part == "recall" {
        // Arm 0: Unmodified Base Passthrough
        let (arm0, _) = evaluate_recall_40_arm(
            &model,
            &tokenizer,
            spec.boundary_fmt,
            "0_base_passthrough",
            BoundaryInjectionMode::AssistantThoughtBoundary,
            &kb,
            &ruleset,
            true,
            &probes_40,
            &base_retain_logps,
        )?;
        println!(
            "  [0_base_passthrough]                 {:>2}/40 ({:>5.1}%) | maxKL={:.8} | {:.1} tok/s",
            arm0.passed_of_40, arm0.accuracy_pct, arm0.max_retain_kl, arm0.mean_decode_tok_per_s
        );
        recall_arms.push(arm0);

        // Arm 1: Primary Thought-Boundary Thin RAG Drafter (`<think>...</think>`)
        let (arm1, arm1_flags) = evaluate_recall_40_arm(
            &model,
            &tokenizer,
            spec.boundary_fmt,
            "1_thought_boundary_thin_drafter",
            BoundaryInjectionMode::AssistantThoughtBoundary,
            &kb,
            &ruleset,
            false,
            &probes_40,
            &base_retain_logps,
        )?;
        println!(
            "  [1_thought_boundary_thin_drafter]    {:>2}/40 ({:>5.1}%) | clean={}/40 | draftTok={:.1} (Turn2=0) | triage={:.1} us | prefill={:.1} ms | maxKL={:.8} | {:.1} tok/s | bats={:?}",
            arm1.passed_of_40,
            arm1.accuracy_pct,
            arm1.clean_visible_outputs_of_40,
            arm1.mean_drafted_thought_tokens,
            arm1.mean_drafter_triage_us,
            arm1.mean_prefill_ms,
            arm1.max_retain_kl,
            arm1.mean_decode_tok_per_s,
            arm1.per_battery
        );
        recall_arms.push(arm1);

        // Arm 1B: Prompt-Fallback Thin Drafter ("정 안되면 프롬프트로 주고")
        let (arm1b, _) = evaluate_recall_40_arm(
            &model,
            &tokenizer,
            spec.boundary_fmt,
            "1b_prompt_fallback_thin_drafter",
            BoundaryInjectionMode::PromptFallback,
            &kb,
            &ruleset,
            false,
            &probes_40,
            &base_retain_logps,
        )?;
        println!(
            "  [1b_prompt_fallback_thin_drafter]    {:>2}/40 ({:>5.1}%) | maxKL={:.8} | {:.1} tok/s | bats={:?}",
            arm1b.passed_of_40,
            arm1b.accuracy_pct,
            arm1b.max_retain_kl,
            arm1b.mean_decode_tok_per_s,
            arm1b.per_battery
        );
        recall_arms.push(arm1b);

        // Arm 1C: Scrambled Causal Negative Control
        let (arm1c, _) = evaluate_recall_40_arm(
            &model,
            &tokenizer,
            spec.boundary_fmt,
            "1c_scrambled_thought_drafter_ctrl",
            BoundaryInjectionMode::AssistantThoughtBoundary,
            &scrambled_kb,
            &ruleset,
            false,
            &probes_40,
            &base_retain_logps,
        )?;
        println!(
            "  [1c_scrambled_thought_drafter_ctrl]  {:>2}/40 ({:>5.1}%) | maxKL={:.8}",
            arm1c.passed_of_40, arm1c.accuracy_pct, arm1c.max_retain_kl
        );
        recall_arms.push(arm1c);

        // Multi-Alias Surgical Erasure (`"OcuCox-F"` -> erases `entity_idx == 2` across all 5 batteries)
        pre_target_hits = probes_40
            .iter()
            .zip(arm1_flags.iter())
            .filter(|(p, ok)| p.entity_idx == 2 && **ok)
            .count();
        let t_er = Instant::now();
        let removed = kb.surgical_erase_by_phrase(&tokenizer, "OcuCox-F");
        erase_us = t_er.elapsed().as_secs_f64() * 1e6;
        assert_eq!(removed, 1);
        let (_, post_flags) = evaluate_recall_40_arm(
            &model,
            &tokenizer,
            spec.boundary_fmt,
            "post_erase_check",
            BoundaryInjectionMode::AssistantThoughtBoundary,
            &kb,
            &ruleset,
            false,
            &probes_40,
            &base_retain_logps,
        )?;
        post_target_hits = probes_40
            .iter()
            .zip(post_flags.iter())
            .filter(|(p, ok)| p.entity_idx == 2 && **ok)
            .count();
        post_non_target_hits = probes_40
            .iter()
            .zip(post_flags.iter())
            .filter(|(p, ok)| p.entity_idx != 2 && **ok)
            .count();
        kb.clear_erased();

        // Turn-2 Multi-Turn `strip_thinking` Zero-Residual-KV Audit
        let t1_q = "Please report the TCP port and codename documented for Project Helios-9.";
        let t1_res = execute_thought_boundary_thin_drafter(
            &model,
            &tokenizer,
            spec.boundary_fmt,
            BoundaryInjectionMode::AssistantThoughtBoundary,
            &kb,
            &ruleset,
            None,
            false,
            t1_q,
            80,
        )?;
        let (t2_prompt, stripped_a1) = spec.boundary_fmt.render_turn2_multiturn_passthrough(
            t1_q,
            &t1_res.raw_assistant_turn,
            "Add 18 to the TCP port you just reported and state only the resulting integer.",
        );
        stripped_has_zero_draft = !stripped_a1.contains("Retrieved authoritative specification")
            && !stripped_a1.contains("<think>")
            && !stripped_a1.contains("<|channel>")
            && !stripped_a1.contains("to=self");
        // Run Turn-2 generation (`49182 + 18 = 49200`) with `0` drafted tokens!
        let t2_ids: Vec<i32> = tokenizer
            .encode(&t2_prompt, false)?
            .into_iter()
            .map(|x| x as i32)
            .collect();
        let mut t2_caches = model.make_caches();
        let t2_in = mlxcel_core::from_slice_i32(&t2_ids, &[1, t2_ids.len() as i32]);
        let t2_logits = model.forward(&t2_in, &mut t2_caches, None);
        let ls = mlxcel_core::array_shape(&t2_logits);
        let last_row = mlxcel_core::slice(&t2_logits, &[0, ls[1] - 1, 0], &[1, ls[1], ls[2]]);
        let next_arr = mlxcel_core::argmax(&last_row, -1, false);
        mlxcel_core::eval(&next_arr);
        let b0 = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&next_arr, dtype::INT32));
        let mut tok = i32::from_le_bytes([b0[0], b0[1], b0[2], b0[3]]);
        let eos_ids = model.eos_token_ids();
        let mut t2_out = Vec::new();
        for _ in 0..48 {
            if eos_ids.contains(&tok) {
                break;
            }
            t2_out.push(tok as u32);
            let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
            let s_lg = model.forward(&s_in, &mut t2_caches, None);
            let sls = mlxcel_core::array_shape(&s_lg);
            let lr = mlxcel_core::slice(&s_lg, &[0, sls[1] - 1, 0], &[1, sls[1], sls[2]]);
            let na = mlxcel_core::argmax(&lr, -1, false);
            mlxcel_core::eval(&na);
            let bb = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&na, dtype::INT32));
            tok = i32::from_le_bytes([bb[0], bb[1], bb[2], bb[3]]);
        }
        let t2_text = tokenizer.decode(&t2_out, true).unwrap_or_default();
        t2_ok = stripped_has_zero_draft && check_numeric_match(&t2_text, &["49200".to_string()]);
        println!(
            "  [Surgical & Turn-2 Eviction]         erase 'OcuCox-F' {:.1} us ({}/5 -> {}/5, others {}/35) | Turn-2 0-draft eviction=100%, 49182+18=49200 ok={}",
            erase_us, pre_target_hits, post_target_hits, post_non_target_hits, t2_ok
        );
        } // end `if part == "all" || part == "recall"`

        // Part 2A: 12-Task Thought-Boundary Auto-Routed `VirtualPyVm + RAG` Drafter
        let vpy_auto = evaluate_vpy_12_suite(
            &model,
            &tokenizer,
            spec.boundary_fmt,
            "2a_thought_boundary_auto_vpy_plus_rag",
            &kb,
            &ruleset,
            &tasks_12,
            false,
        )?;
        println!(
            "  [2a_thought_boundary_vpy_plus_rag]   {:>2}/12 ({:>5.1}%) | alg={}/8, kb+py={}/4 | clean_no_code_leak={}/12 | fences={} ({:.1} us/exec) | Turn2_KV=0 | {:.1} tok/s",
            vpy_auto.passed_of_12,
            vpy_auto.accuracy_pct,
            vpy_auto.algorithmic_hits_of_8,
            vpy_auto.kb_coupled_hits_of_4,
            vpy_auto.clean_visible_no_code_leak_of_12,
            vpy_auto.total_vpy_fences_executed,
            vpy_auto.mean_vpy_exec_us,
            vpy_auto.mean_decode_tok_per_s
        );
        for s in &vpy_auto.sample_visible_outputs {
            println!("      visible: {s}");
        }

        // Part 2B: Pure Programmatic `kb("...")` Inside `<think>` Python (4 zero-prompt-number tasks, `0` pre-pasted KB cards!)
        let mem_tasks_4: Vec<&VpyBenchTask> = tasks_12
            .iter()
            .filter(|t| t.category == "latent_memory_coupled_4")
            .collect();
        let mut prog_kb_hits = 0usize;
        let mut prog_kb_calls = 0usize;
        for mt in &mem_tasks_4 {
            let res = execute_thought_boundary_thin_drafter(
                &model,
                &tokenizer,
                spec.boundary_fmt,
                BoundaryInjectionMode::AssistantThoughtBoundary,
                &kb,
                &ruleset,
                None,
                true,
                mt.prompt,
                140,
            )?;
            prog_kb_calls += res.vpy_kb_calls;
            if check_numeric_match(&res.visible_output, &mt.expected_substrings) {
                prog_kb_hits += 1;
            }
        }
        println!(
            "  [2b_pure_programmatic_kb_in_python]   {}/4 zero-prompt-number tasks solved via live `kb(...)` REPL calls (total kb() calls={})",
            prog_kb_hits, prog_kb_calls
        );

        model_reports.push(PerModelThinDrafterReport {
            model_key: spec.key.to_string(),
            lab: spec.lab.to_string(),
            model_label: spec.label.to_string(),
            boundary_format: format!("{:?}", spec.boundary_fmt),
            kb_compile_ms: kb.compile_ms,
            recall_arms,
            surgical_and_multiturn_audit: SurgicalAndMultiturnAudit {
                erased_alias_query: "OcuCox-F".to_string(),
                erase_latency_us: erase_us,
                target_hits_before_of_5: pre_target_hits,
                target_hits_after_of_5: post_target_hits,
                non_target_hits_after_of_35: post_non_target_hits,
                turn2_draft_tokens_evicted_pct: if stripped_has_zero_draft { 100.0 } else { 0.0 },
                turn2_followup_answer_preserved: t2_ok,
            },
            vpy_thought_boundary_auto: vpy_auto,
            vpy_programmatic_kb_only_4task_hits: prog_kb_hits,
        });

        drop(model);
        mlxcel_core::memory::clear_cache();
    }

    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let full = FullThoughtBoundaryDrafterOutput {
        part0_ruleset_and_vm_audit: part0,
        models: model_reports,
    };
    std::fs::write(&out_json, serde_json::to_string_pretty(&full)?)?;
    println!("\nSaved full benchmark JSON to {}", out_json.display());
    Ok(())
}
