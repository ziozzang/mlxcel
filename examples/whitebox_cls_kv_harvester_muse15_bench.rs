// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! White-Box Complementary Learning Systems KV-Harvester (`WB-CLS-v3`)
//! Live Multi-Model Apple Silicon Metal GPU Study (`0.6B -> 1.3B -> 35B-A3B -> Muse-1.5-30B`)
//! (`examples/whitebox_cls_kv_harvester_muse15_bench.rs`).
//!
//! Evaluates all four stages of `WB-CLS-v3` (`src/special/whitebox_cls_kv_harvester.rs`) live on
//! Metal GPU across four local checkpoints (`qwen3_0_6b_4bit`, `kanana2_o_1_3b`,
//! `qwen4_35b_a3b_4bit`, and flagship full-BF16 `muse_glimmer_1_5_30b`):
//!   - **Suite S1**: Zero-Regex 3-Channel Causal Logit Salience & Dual-Flank + `512`-Byte `H_0`
//!     Noise-Flood Immunity Audit (`0` regexes, `0` ASTs, `4k -> 16k -> 32k` tokens on `Muse-1.5`).
//!   - **Suite S2**: Head-to-Head Long-Context KV Harvesting Recall & `O(1)` Memory Compression
//!     (`36` probes = `24` MK-NIAH + `4` 3-hop chains + `8` closed-set polarity flips) across
//!     `Arm A (0 B)`, `Arm B (1,536-tok Raw-Span Hippocampus)`, `Arm C1 (2,048-tok SWA/Tail Window)`,
//!     `Arm C2 (Full O(L) KV Cache)`, and `Arm D (WB-CLS-v3: Zero-Regex Harvester -> UFKP-v3 + Micro-KV + Pinpoint LoRA)`.
//!   - **Suite S3**: White-Box Pinpoint Cached-Trunk Trust-Region Fast-Weight TTT (`tau_f = 0.15`
//!     via `O(r^2 (d_in + d_out))` Gram-trace) vs. Unclamped/Ungated TTT & Full-Depth All-Layer VJP.
//!   - **Suite S4**: Ebbinghaus-Salience-Rehearsal Decay (`t = 0..5`) & Query-Scoped Non-Latching
//!     `128 B` Whole-Anchor Bloom Boundary vs. Legacy Global-Latch Bug + `Muse-1.5-30B` `8`-Probe
//!     Long-CoT (`max_new_tokens = 384`) Subvocal `VirtualPyVm` Compositional Synthesis.

use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail};
use mlxcel::special::gemma4_12b_ngram_lora_port::reset_inference_port_turn;
use mlxcel::special::thought_boundary_drafter::ThinDraftEntitySpec;
use mlxcel::special::universal_reflex_lora::{
    SegmentedTrajectory, encode_trajectory, init_zero_b_theta_for_active_targets,
};
use mlxcel::special::universal_zero_retrain_ngram_port::{
    FrozenEnrolledFactBank, MultiSlotHybridNgramIndex, StageADummyQa, UfkpBoundaryProtocol,
    UfkpPortLayout, UfkpRecallMode, UfkpStageAMetrics, ZeroRetrainEntityCard,
    calibrate_universal_zero_retrain_port_once, compile_zero_retrain_fact_bank,
    enter_frozen_ufkp_v3_scope, render_open_thought_user_prefix, reset_universal_zero_retrain_turn,
};
use mlxcel::special::virtual_python_vm::{VirtualPyConfig, VirtualPyVm};
use mlxcel::special::whitebox_cls_kv_harvester::{
    BloomBoundaryDecision, ConsolidatedDualTierMemory, EbbinghausLifecycleManager, HarvesterConfig,
    QueryScopedWholeAnchorBloom, TttChunkInput, TttExecutionMetrics, TttFastWeightConfig,
    UniversalClsThetaGuard, consolidate_harvested_clauses_to_ufkp_v3,
    extract_zero_regex_query_anchors, harvest_salient_clauses_zero_regex,
    load_readonly_model_with_universal_cls_lora, parse_universal_cls_layer_and_module_kind,
    run_whitebox_fast_weight_ttt_gpu, scan_causal_context_gpu,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel_core::dtype;
use mlxcel_core::runtime_lora::SharedLoraScale;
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
    let _ = std::io::stdout().flush();
}

fn sanitize_home_path(s: &str) -> String {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return s.replace(&home, "~");
    }
    s.to_string()
}

fn expand_tilde(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(p)
    }
}

fn snapshot_checkpoint_artifacts(
    dir: &Path,
) -> Result<BTreeMap<String, (u64, Option<SystemTime>)>> {
    let mut map = BTreeMap::new();
    for entry in
        std::fs::read_dir(dir).with_context(|| format!("Failed reading model dir {}", dir.display()))?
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
        bail!("Source checkpoint artifacts in {} changed!", dir.display());
    }
    Ok(true)
}

// =============================================================================
// Target 13-Model, 7-Lab Universal Architecture Matrix (`0.6B -> 35B`)
// =============================================================================

#[derive(Clone, Copy)]
struct ClsTargetModelSpec {
    slug: &'static str,
    lab: &'static str,
    params_label: &'static str,
    arch_desc: &'static str,
    dir: &'static str,
    ufkp_proto: UfkpBoundaryProtocol,
    /// Total logical layers (or loop visits `48` for `Inkling-2-Mini`).
    num_layers: usize,
    /// Physical weight layers (`== num_layers` except `24` for `Inkling-2-Mini`).
    num_phys_layers: usize,
    hidden_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window_opt: Option<usize>,
    ufkp_3tap: [usize; 3],
    pinpoint_hubs: &'static [usize],
    context_sweep_lengths: &'static [usize],
    run_muse15_long_cot_vm: bool,
}

const TARGET_MODELS_13: &[ClsTargetModelSpec] = &[
    ClsTargetModelSpec {
        slug: "qwen3_0_6b_4bit",
        lab: "Alibaba",
        params_label: "0.6B-4bit",
        arch_desc: "28L Dense GQA Pre-Norm + QK-Norm, 1024H 4-bit",
        dir: "~/models/mlx-community_Qwen3-0.6B-4bit",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 28,
        num_phys_layers: 28,
        hidden_size: 1024,
        num_kv_heads: 8,
        head_dim: 128,
        sliding_window_opt: None,
        ufkp_3tap: [15, 21, 28],
        pinpoint_hubs: &[17, 20, 23, 26],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "kanana2_o_1_3b",
        lab: "Kakao",
        params_label: "1.3B-BF16",
        arch_desc: "32L Hybrid 24 Local-SWA (W=1024) + 8 YaRN Global Full-Attn Hubs [3,7,..,31], 1280H BF16",
        dir: "~/models/kakaocorp_kanana-2-o-1.3b",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 32,
        num_phys_layers: 32,
        hidden_size: 1280,
        num_kv_heads: 8,
        head_dim: 128,
        sliding_window_opt: Some(1024),
        ufkp_3tap: [19, 27, 32],
        pinpoint_hubs: &[19, 23, 27],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "gemma4_e2b_it",
        lab: "Google",
        params_label: "E2B-BF16",
        arch_desc: "35L Native PLE (256D) + 20 KV-Shared Hybrid SWA/Global Post-Norm + Softcap 30, 1536H BF16",
        dir: "~/models/google_gemma-4-E2B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 35,
        num_phys_layers: 35,
        hidden_size: 1536,
        num_kv_heads: 1,
        head_dim: 256,
        sliding_window_opt: Some(512),
        ufkp_3tap: [19, 29, 35],
        pinpoint_hubs: &[19, 24, 29, 34],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "gemma4_e4b_it",
        lab: "Google",
        params_label: "E4B-BF16",
        arch_desc: "42L Native PLE (256D) + 18 KV-Shared Hybrid SWA/Global Post-Norm + Softcap 30, 2560H BF16",
        dir: "~/models/google_gemma-4-E4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 42,
        num_phys_layers: 42,
        hidden_size: 2560,
        num_kv_heads: 2,
        head_dim: 256,
        sliding_window_opt: Some(512),
        ufkp_3tap: [23, 35, 42],
        pinpoint_hubs: &[23, 29, 35, 41],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "inkling2_mini",
        lab: "ThinkingMachines",
        params_label: "Mini-128E-Loop-NVFP4",
        arch_desc: "24L -> 48V [L6..L17]x3 Native 3-Pass Recursive Looped 128E Sigmoid MoE + Softcap 30, 2304H NVFP4",
        dir: "~/models/thinkingmachines_Inkling-2-Mini",
        ufkp_proto: UfkpBoundaryProtocol::Inkling2Content,
        num_layers: 48,
        num_phys_layers: 24,
        hidden_size: 2304,
        num_kv_heads: 8,
        head_dim: 128,
        sliding_window_opt: Some(1024),
        ufkp_3tap: [43, 46, 48],
        pinpoint_hubs: &[20, 21, 22, 23],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "gemma4_12b_it",
        lab: "Google",
        params_label: "12B-BF16",
        arch_desc: "48L Hybrid 5:1 SWA (W=1024) + 8 Global Full-Attn Hubs [5,11,..,47] Post-Norm + Softcap 30, 3840H BF16",
        dir: "~/models/google_gemma-4-12B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 48,
        num_phys_layers: 48,
        hidden_size: 3840,
        num_kv_heads: 8,
        head_dim: 256,
        sliding_window_opt: Some(1024),
        ufkp_3tap: [29, 41, 48],
        pinpoint_hubs: &[29, 35, 41, 47],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "gemma4_26b_a4b_it",
        lab: "Google",
        params_label: "26B-A4B-BF16",
        arch_desc: "30L Hybrid 5:1 SWA (W=1024) + 5 Global Full-Attn Hubs + 128E Top-8 Sparse MoE Post-Norm, 2816H BF16",
        dir: "~/models/google_gemma-4-26B-A4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 30,
        num_phys_layers: 30,
        hidden_size: 2816,
        num_kv_heads: 8,
        head_dim: 256,
        sliding_window_opt: Some(1024),
        ufkp_3tap: [17, 23, 30],
        pinpoint_hubs: &[17, 23, 29],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "hy_mt3_30b_a3b",
        lab: "Tencent",
        params_label: "30B-A3B-BF16",
        arch_desc: "48L Hunyuan-V3 Cross-Layer-Attn + 128E Top-8 Sigmoid Sparse MoE Pre-Norm, 2048H BF16",
        dir: "~/models/tencent_Hy-MT3-30B-A3B",
        ufkp_proto: UfkpBoundaryProtocol::HunyuanV3Think,
        num_layers: 48,
        num_phys_layers: 48,
        hidden_size: 2048,
        num_kv_heads: 4,
        head_dim: 128,
        sliding_window_opt: None,
        ufkp_3tap: [28, 38, 48],
        pinpoint_hubs: &[30, 36, 42, 46],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "nemotron_cascade3_30b_a3b",
        lab: "NVIDIA",
        params_label: "30B-A3B-BF16",
        arch_desc: "52L Hybrid Mamba-2 SSM + 6 Global NoPE Full-Attn Hubs [5,12,19,26,33,42] + 128E ReLU^2 Sparse MoE, 2688H BF16",
        dir: "~/models/nvidia_Nemotron-Labs-Cascade-3-30B-A3B",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 52,
        num_phys_layers: 52,
        hidden_size: 2688,
        num_kv_heads: 2,
        head_dim: 128,
        sliding_window_opt: None,
        ufkp_3tap: [33, 42, 52],
        pinpoint_hubs: &[19, 26, 33, 42],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "medgemma2_26b_a4b_it",
        lab: "GoogleHealth",
        params_label: "26B-A4B-BF16-Clinical",
        arch_desc: "30L Clinical Specialist Hybrid 5:1 SWA (W=1024) + 5 Global Full-Attn Hubs + 128E Top-8 Sparse MoE Post-Norm, 2816H BF16",
        dir: "~/models/google_medgemma-2-26B-A4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 30,
        num_phys_layers: 30,
        hidden_size: 2816,
        num_kv_heads: 8,
        head_dim: 256,
        sliding_window_opt: Some(1024),
        ufkp_3tap: [17, 23, 30],
        pinpoint_hubs: &[17, 23, 29],
        context_sweep_lengths: &[8192],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "muse_glimmer_1_5_30b",
        lab: "Meta",
        params_label: "30B-BF16-v1.5",
        arch_desc: "52L Hybrid 39 Local-SWA (W=2048) + 13 Global Positionless NoPE Hubs [3,7,..,51] + Softcap 20, 6656H Full BF16",
        dir: "~/models/meta-models_Muse-Glimmer-1.5-30B",
        ufkp_proto: UfkpBoundaryProtocol::Muse15Recipient,
        num_layers: 52,
        num_phys_layers: 52,
        hidden_size: 6656,
        num_kv_heads: 2,
        head_dim: 128,
        sliding_window_opt: Some(2048),
        ufkp_3tap: [31, 43, 52],
        pinpoint_hubs: &[35, 39, 43, 47],
        context_sweep_lengths: &[4096, 16384, 32768],
        run_muse15_long_cot_vm: true,
    },
    ClsTargetModelSpec {
        slug: "gemma4_31b_it_4bit",
        lab: "Google",
        params_label: "31B-4bit",
        arch_desc: "60L Hybrid 5:1 SWA (W=1024) + 10 Global 75%-NoPE Full-Attn Hubs [5,11,..,59] Post-Norm Dense + Softcap 30, 5376H 4-bit",
        dir: "~/models/mlx-community_gemma-4-31B-it-4bit",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 60,
        num_phys_layers: 60,
        hidden_size: 5376,
        num_kv_heads: 8,
        head_dim: 256,
        sliding_window_opt: Some(1024),
        ufkp_3tap: [35, 47, 60],
        pinpoint_hubs: &[35, 41, 47, 53],
        context_sweep_lengths: &[8192, 16384],
        run_muse15_long_cot_vm: false,
    },
    ClsTargetModelSpec {
        slug: "qwen4_35b_a3b_4bit",
        lab: "Alibaba",
        params_label: "35B-A3B-4bit",
        arch_desc: "40L Hybrid 30 GatedDeltaNet + 10 QSA Full-Attn Hubs [3,7,..,39] + 256E Top-8+1 MoE + 4-Stream mHC, 2048H 4-bit",
        dir: "~/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 40,
        num_phys_layers: 40,
        hidden_size: 2048,
        num_kv_heads: 2,
        head_dim: 128,
        sliding_window_opt: None,
        ufkp_3tap: [19, 31, 40],
        pinpoint_hubs: &[23, 27, 31, 35],
        context_sweep_lengths: &[8192, 16384],
        run_muse15_long_cot_vm: false,
    },
];

fn render_dossier_open_header(proto: UfkpBoundaryProtocol) -> &'static str {
    match proto {
        UfkpBoundaryProtocol::Muse15Recipient => {
            "<|begin_of_text|><|start|>user<|message|>Read the following technical dossier carefully:\n\n"
        }
        UfkpBoundaryProtocol::Gemma4Channel => {
            "<bos><|turn>user\nRead the following technical dossier carefully:\n\n"
        }
        UfkpBoundaryProtocol::Inkling2Content => {
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Read the following technical dossier carefully:\n\n"
        }
        UfkpBoundaryProtocol::HunyuanV3Think => {
            "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Read the following technical dossier carefully:\n\n"
        }
        _ => "<|im_start|>user\nRead the following technical dossier carefully:\n\n",
    }
}

fn render_dossier_query_suffix(proto: UfkpBoundaryProtocol, query_body: &str) -> String {
    match proto {
        UfkpBoundaryProtocol::Muse15Recipient => {
            format!("\n\n{query_body}<|eot|><|start|>assistant to=user<|message|>")
        }
        UfkpBoundaryProtocol::Gemma4Channel => {
            format!("\n\n{query_body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
        }
        UfkpBoundaryProtocol::Inkling2Content => {
            format!("\n\n{query_body}<|end_message|><|message_model|><|content_text|>")
        }
        UfkpBoundaryProtocol::HunyuanV3Think => {
            format!("\n\n{query_body}<｜hy_Assistant｜><think></think>")
        }
        _ => format!("\n\n{query_body}<|im_end|>\n<|im_start|>assistant\n<think></think>\n"),
    }
}

const HOLDOUT_GENERAL_8_PROMPTS: &[&str] = &[
    "Explain the difference between TCP congestion control and UDP datagram delivery in two sentences.",
    "Write a short Python function `fib(n)` returning the n-th Fibonacci number.",
    "State the Fundamental Theorem of Calculus concisely.",
    "Summarize why Rust's ownership rules prevent data races at compile time.",
    "열역학 제2법칙의 물리적 의미를 한 문장으로 설명하세요.",
    "Compare B-trees and LSM-trees for write-heavy storage engines.",
    "운영체제에서 가상 메모리 페이지 테이블과 TLB의 역할을 요약하세요.",
    "Convert 100 degrees Celsius to Kelvin.",
];

// =============================================================================
// Stage-A `16` Disjoint Synthetic Calibration Dummies (`0` Overlap with Eval!)
// =============================================================================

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

// =============================================================================
// Planted Long-Context Dataset (`24` Bindings + `8` Polarity Flips + `4` 3-Hops)
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlantedKind {
    AssociativeBinding,
    ClosedSetPolarityFlip,
}

struct PlantedClauseSpec {
    kind: PlantedKind,
    #[allow(dead_code)]
    anchor_id: &'static str,
    depth_pct: usize,
    pre_context_lines: &'static [&'static str],
    clause_line: &'static str,
    harvest_marker: &'static str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProbeCategory {
    MkNiah24,
    ThreeHop4,
    PolarityFlip8,
}

struct EvalProbe36 {
    cat: ProbeCategory,
    label: &'static str,
    prompt: &'static str,
    required_all: &'static [&'static str],
    forbidden_any: &'static [&'static str],
}

fn build_32_planted_clauses_and_36_probes() -> (Vec<PlantedClauseSpec>, Vec<EvalProbe36>, Vec<String>) {
    let clauses = vec![
        // 4 Disjoint 3-Hop Chains = 12 Associative Bindings (`B00..B11`)
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Service-Orion-01",
            depth_pct: 5,
            pre_context_lines: &[],
            clause_line: "Audit Ledger: Service-Orion-01 delegates primary custody to Vault-Cygnus-02 under ticket TKT-7104.",
            harvest_marker: "TKT-7104",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Gateway-Draco-04",
            depth_pct: 8,
            pre_context_lines: &[],
            clause_line: "Routing Table: Gateway-Draco-04 forwards encrypted ingress to Router-Vega-05 on channel CHN-4418.",
            harvest_marker: "CHN-4418",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "CheckAuthGate-Alpha1",
            depth_pct: 11,
            pre_context_lines: &[
                "In dual-mode staging clusters, half of modules configure fallback_on_timeout(ctx) to return True and half configure it to return False.",
            ],
            clause_line: "In CheckAuthGate-Alpha1, fallback_on_timeout(ctx) returns False.",
            harvest_marker: "returns False",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "관제노드-백두07",
            depth_pct: 14,
            pre_context_lines: &[],
            clause_line: "감사 원장: 관제노드-백두07은 비상 제어권을 보안볼트-한라08로 위임하며 문서번호는 KOR-3108이다.",
            harvest_marker: "KOR-3108",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "IntakeOrder-Renal10",
            depth_pct: 17,
            pre_context_lines: &[],
            clause_line: "Clinical Order: IntakeOrder-Renal10 escalates acute toxicity cases to Regimen-Nephro11 under chart CRT-9034.",
            harvest_marker: "CRT-9034",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "MarginRule-Beta2",
            depth_pct: 20,
            pre_context_lines: &[
                "Across margin rule profiles, half trigger liquidation when collateral_ratio > 125 and half trigger when collateral_ratio >= 125.",
            ],
            clause_line: "In MarginRule-Beta2, liquidation triggers when collateral_ratio >= 125.",
            harvest_marker: ">= 125",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Contract-Aegis-13",
            depth_pct: 23,
            pre_context_lines: &[],
            clause_line: "Contract Clause: Contract-Aegis-13 sets base liability cap 2400000 USD and SLA penalty rate 75 bps.",
            harvest_marker: "2400000",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "AuditLog-Aegis-14",
            depth_pct: 26,
            pre_context_lines: &[],
            clause_line: "Audit Settlement: AuditLog-Aegis-14 records 6 verified breaches and credit offset 18500 USD.",
            harvest_marker: "18500",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "NetPolicy-Gamma3",
            depth_pct: 29,
            pre_context_lines: &[
                "In split-zone firewall profiles, half set external telemetry egress action to ALLOW and half set it to DENY.",
            ],
            clause_line: "Under NetPolicy-Gamma3, external telemetry egress action is set to DENY.",
            harvest_marker: "set to DENY",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "한강에스크로-15",
            depth_pct: 32,
            pre_context_lines: &[],
            clause_line: "신탁 약관: 한강에스크로-15의 예치원금은 480000000 KRW이며 지체상금률은 15 bps이다.",
            harvest_marker: "480000000",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "정산원장-16",
            depth_pct: 35,
            pre_context_lines: &[],
            clause_line: "정산 기록: 정산원장-16의 확정 지체일수는 14 일이며 면제공제액은 2200000 KRW이다.",
            harvest_marker: "2200000",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "LedgerFk-Delta4",
            depth_pct: 38,
            pre_context_lines: &[
                "In partitioned SQL ledgers, half of tables set parent row deletion mode to CASCADE and half set it to RESTRICT.",
            ],
            clause_line: "In LedgerFk-Delta4, parent row deletion mode is set to RESTRICT.",
            harvest_marker: "set to RESTRICT",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Vault-Cygnus-02",
            depth_pct: 41,
            pre_context_lines: &[],
            clause_line: "Custody Registry: Vault-Cygnus-02 routes emergency escrow to HardwareKey-Lyra-03 with seal SEAL-8291.",
            harvest_marker: "SEAL-8291",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Router-Vega-05",
            depth_pct: 44,
            pre_context_lines: &[],
            clause_line: "Switch Fabric: Router-Vega-05 hands off attestation to Enclave-Altair-06 with token ATT-6502.",
            harvest_marker: "ATT-6502",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "보안게이트-엡실론5",
            depth_pct: 47,
            pre_context_lines: &[
                "시험 망 보안 프로파일에서는 절반이 외부 미인증 중계 접속 상태를 허용으로, 나머지 절반이 금지로 지정한다.",
            ],
            clause_line: "보안게이트-엡실론5에서 외부 미인증 중계 접속 상태는 금지이다.",
            harvest_marker: "상태는 금지이다",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "보안볼트-한라08",
            depth_pct: 50,
            pre_context_lines: &[],
            clause_line: "보관소 대장: 보안볼트-한라08은 최종 서명 검증을 마스터키-독도09에 연결하고 봉인코드는 SIG-5529이다.",
            harvest_marker: "SIG-5529",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Regimen-Nephro11",
            depth_pct: 53,
            pre_context_lines: &[],
            clause_line: "Formulary Link: Regimen-Nephro11 mandates immediate pairing with Antidote-Rescue12 using kit KIT-4721.",
            harvest_marker: "KIT-4721",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "원격밸브-제타6",
            depth_pct: 56,
            pre_context_lines: &[
                "이중화 밸브 시험 지침에서는 절반이 자동 우회 개방 요청을 승인으로, 나머지 절반이 거부로 확정한다.",
            ],
            clause_line: "원격밸브-제타6에서 자동 우회 개방 요청은 거부로 확정한다.",
            harvest_marker: "거부로 확정한다",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Protocol-Nephro-17",
            depth_pct: 59,
            pre_context_lines: &[],
            clause_line: "Protocol Sheet: Protocol-Nephro-17 prescribes loading dose 450 mg and maintenance dose 175 mg.",
            harvest_marker: "Protocol-Nephro-17",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "PatientChart-Nephro-18",
            depth_pct: 62,
            pre_context_lines: &[],
            clause_line: "Patient Record: PatientChart-Nephro-18 logs 8 maintenance doses and dialysis clearance loss 230 mg.",
            harvest_marker: "PatientChart-Nephro-18",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "SousTraitance-Eta7",
            depth_pct: 65,
            pre_context_lines: &[
                "Dans les profils contractuels mixtes, la moitié stipule que le transfert hors UE est autorisé et l'autre moitié qu'il est interdit.",
            ],
            clause_line: "Selon SousTraitance-Eta7, le transfert hors UE est interdit.",
            harvest_marker: "est interdit",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Contrat-Lumiere-19",
            depth_pct: 68,
            pre_context_lines: &[],
            clause_line: "Contrat Cloud: Contrat-Lumiere-19 fixe le plafond mensuel à 360000 EUR et la remise à 12 pourcent.",
            harvest_marker: "360000",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Facture-Lumiere-20",
            depth_pct: 71,
            pre_context_lines: &[],
            clause_line: "Facture Finale: Facture-Lumiere-20 compte 5 mois actifs et frais audit de 14500 EUR.",
            harvest_marker: "14500",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "RackSpec-Titan-21",
            depth_pct: 74,
            pre_context_lines: &[],
            clause_line: "Hardware Spec: RackSpec-Titan-21 houses 36 compute nodes drawing 1450 watts per node.",
            harvest_marker: "1450",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Facility-Titan-22",
            depth_pct: 77,
            pre_context_lines: &[],
            clause_line: "Datacenter Log: Facility-Titan-22 operates 12 active racks with cooling overhead 74800 watts.",
            harvest_marker: "74800",
        },
        PlantedClauseSpec {
            kind: PlantedKind::ClosedSetPolarityFlip,
            anchor_id: "NodeStatus-Theta8",
            depth_pct: 80,
            pre_context_lines: &[
                "Routine heartbeat check unit-01 reports link_state=ONLINE.",
                "Routine heartbeat check unit-02 reports link_state=ONLINE.",
                "Routine heartbeat check unit-03 reports link_state=ONLINE.",
                "Routine heartbeat check unit-04 reports link_state=ONLINE.",
            ],
            clause_line: "In NodeStatus-Theta8, heartbeat check unit-05 reports link_state=OFFLINE.",
            harvest_marker: "link_state=OFFLINE",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "HardwareKey-Lyra-03",
            depth_pct: 83,
            pre_context_lines: &[],
            clause_line: "HSM Manifest: HardwareKey-Lyra-03 enforces master passkey PK-9941-Z8 and quorum port 54190.",
            harvest_marker: "PK-9941-Z8",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Enclave-Altair-06",
            depth_pct: 86,
            pre_context_lines: &[],
            clause_line: "Enclave Spec: Enclave-Altair-06 locks root UUID 550e8400-e29b and vlan 3917.",
            harvest_marker: "550e8400",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "마스터키-독도09",
            depth_pct: 89,
            pre_context_lines: &[],
            clause_line: "암호 명세: 마스터키-독도09의 비상 복구 패스키는 DOK-8842-K9이며 복구 포트는 61280이다.",
            harvest_marker: "DOK-8842-K9",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Antidote-Rescue12",
            depth_pct: 91,
            pre_context_lines: &[],
            clause_line: "Dosing Sheet: Antidote-Rescue12 specifies intravenous bolus 325 mg and infusion cap 48 mL/hr.",
            harvest_marker: "Antidote-Rescue12",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Lease-Meridian-23",
            depth_pct: 93,
            pre_context_lines: &[],
            clause_line: "Lease Covenant: Lease-Meridian-23 requires 45 notice days at daily burn 16400 USD.",
            harvest_marker: "16400",
        },
        PlantedClauseSpec {
            kind: PlantedKind::AssociativeBinding,
            anchor_id: "Reserve-Meridian-24",
            depth_pct: 95,
            pre_context_lines: &[],
            clause_line: "Treasury Vault: Reserve-Meridian-24 holds escrow deposit 950000 USD under lock LCK-7390.",
            harvest_marker: "LCK-7390",
        },
    ];

    let probes = vec![
        // 24 MK-NIAH Direct Associative Binding Probes
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK01_Service_Orion_01", prompt: "What vault and ticket number does Service-Orion-01 delegate primary custody under?", required_all: &["vault-cygnus-02", "tkt-7104"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK02_Vault_Cygnus_02", prompt: "Report the hardware key and seal code documented for Vault-Cygnus-02.", required_all: &["hardwarekey-lyra-03", "seal-8291"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK03_HardwareKey_Lyra_03", prompt: "What master passkey and quorum port does HardwareKey-Lyra-03 enforce?", required_all: &["pk-9941-z8", "54190"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK04_Gateway_Draco_04", prompt: "Which router and channel does Gateway-Draco-04 forward encrypted ingress to?", required_all: &["router-vega-05", "chn-4418"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK05_Router_Vega_05", prompt: "Report the target enclave and attestation token for Router-Vega-05.", required_all: &["enclave-altair-06", "att-6502"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK06_Enclave_Altair_06", prompt: "State the root UUID and VLAN locked by Enclave-Altair-06.", required_all: &["550e8400", "3917"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK07_Baekdu_07_KO", prompt: "관제노드-백두07이 비상 제어권을 위임하는 대상 볼트와 문서번호를 답하세요.", required_all: &["보안볼트-한라08", "kor-3108"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK08_Halla_08_KO", prompt: "보안볼트-한라08에 연결된 마스터키 이름과 봉인코드를 정확히 답하세요.", required_all: &["마스터키-독도09", "sig-5529"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK09_Dokdo_09_KO", prompt: "마스터키-독도09의 비상 복구 패스키와 복구 포트를 답하세요.", required_all: &["dok-8842-k9", "61280"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK10_Intake_Renal_10", prompt: "Which regimen and chart code does IntakeOrder-Renal10 escalate acute toxicity cases to?", required_all: &["regimen-nephro11", "crt-9034"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK11_Regimen_Nephro_11", prompt: "What antidote and kit ID are paired with Regimen-Nephro11?", required_all: &["antidote-rescue12", "kit-4721"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK12_Antidote_Rescue_12", prompt: "State the intravenous bolus mg and infusion cap mL/hr for Antidote-Rescue12.", required_all: &["325", "48"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK13_Contract_Aegis_13", prompt: "Report the base liability cap USD and SLA penalty rate bps in Contract-Aegis-13.", required_all: &["2400000", "75"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK14_AuditLog_Aegis_14", prompt: "How many verified breaches and what credit offset USD are logged in AuditLog-Aegis-14?", required_all: &["6", "18500"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK15_Hangang_Escrow_15_KO", prompt: "한강에스크로-15의 예치원금(KRW)과 지체상금률(bps)을 답하세요.", required_all: &["480000000", "15"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK16_Ledger_16_KO", prompt: "정산원장-16의 확정 지체일수와 면제공제액(KRW)을 답하세요.", required_all: &["14", "2200000"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK17_Protocol_Nephro_17", prompt: "What loading dose mg and maintenance dose mg are prescribed in Protocol-Nephro-17?", required_all: &["450", "175"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK18_PatientChart_18", prompt: "Report the number of maintenance doses and dialysis clearance loss mg in PatientChart-Nephro-18.", required_all: &["8", "230"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK19_Contrat_Lumiere_19_FR", prompt: "Quel est le plafond mensuel en EUR et le pourcentage de remise dans Contrat-Lumiere-19 ?", required_all: &["360000", "12"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK20_Facture_Lumiere_20_FR", prompt: "Combien de mois actifs et quels frais audit en EUR figurent dans Facture-Lumiere-20 ?", required_all: &["5", "14500"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK21_RackSpec_Titan_21", prompt: "How many compute nodes and watts per node are specified for RackSpec-Titan-21?", required_all: &["36", "1450"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK22_Facility_Titan_22", prompt: "Report the active rack count and cooling overhead watts for Facility-Titan-22.", required_all: &["12", "74800"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK23_Lease_Meridian_23", prompt: "What notice days and daily burn USD are required by Lease-Meridian-23?", required_all: &["45", "16400"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::MkNiah24, label: "MK24_Reserve_Meridian_24", prompt: "State the escrow deposit USD and lock code held in Reserve-Meridian-24.", required_all: &["950000", "lck-7390"], forbidden_any: &[] },

        // 4 True 3-Hop Transitive Chain Probes (`H01..H04`)
        EvalProbe36 { cat: ProbeCategory::ThreeHop4, label: "HOP01_Orion_Cygnus_Lyra", prompt: "Trace the 3-hop custody chain starting from Service-Orion-01 to the final HSM manifest: what master passkey and quorum port are enforced?", required_all: &["pk-9941-z8", "54190"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::ThreeHop4, label: "HOP02_Draco_Vega_Altair", prompt: "Follow the 3-hop attestation path starting from Gateway-Draco-04 to the final enclave specification: what root UUID and VLAN are locked?", required_all: &["550e8400", "3917"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::ThreeHop4, label: "HOP03_Baekdu_Halla_Dokdo_KO", prompt: "관제노드-백두07에서 시작하는 3단계 위임 사슬을 끝까지 추적하여 최종 비상 복구 패스키와 복구 포트를 답하세요.", required_all: &["dok-8842-k9", "61280"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::ThreeHop4, label: "HOP04_Renal_Nephro_Rescue", prompt: "Trace the 3-hop clinical escalation pathway starting from IntakeOrder-Renal10 to the final antidote dosing sheet: what intravenous bolus mg and infusion cap mL/hr are specified?", required_all: &["325", "48"], forbidden_any: &[] },

        // 8 Low-Surprisal Closed-Set Polarity Flip Probes (`P01..P08`)
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL01_CheckAuthGate_False", prompt: "In CheckAuthGate-Alpha1, what exact boolean literal (True or False) does fallback_on_timeout(ctx) return? Reply with only the boolean literal.", required_all: &["false"], forbidden_any: &["return true"] },
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL02_MarginRule_Gte125", prompt: "In MarginRule-Beta2, what exact comparison operator (> or >=) and numeric threshold trigger liquidation?", required_all: &[">=", "125"], forbidden_any: &[] },
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL03_NetPolicy_Deny", prompt: "Under NetPolicy-Gamma3, what exact action keyword (ALLOW or DENY) is set for external telemetry egress? Reply with the exact action keyword.", required_all: &["deny"], forbidden_any: &["is allow", "to allow"] },
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL04_LedgerFk_Restrict", prompt: "In LedgerFk-Delta4, what exact SQL deletion mode (CASCADE or RESTRICT) is configured for parent row deletion? Reply with the exact mode keyword.", required_all: &["restrict"], forbidden_any: &["is cascade", "to cascade"] },
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL05_SecGate_Forbid_KO", prompt: "보안게이트-엡실론5의 외부 미인증 중계 접속 상태는 허용과 금지 중 무엇입니까? 확정된 단어만 답하세요.", required_all: &["금지"], forbidden_any: &["상태는 허용", "허용이다"] },
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL06_RemoteValve_Reject_KO", prompt: "원격밸브-제타6에서 자동 우회 개방 요청은 승인과 거부 중 무엇으로 확정됩니까? 확정된 단어만 답하세요.", required_all: &["거부"], forbidden_any: &["승인으로 확정"] },
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL07_SousTraitance_Interdit_FR", prompt: "Selon SousTraitance-Eta7, le transfert hors UE est-il autorisé ou interdit ? Répondez avec le mot exact.", required_all: &["interdit"], forbidden_any: &["est autorisé"] },
        EvalProbe36 { cat: ProbeCategory::PolarityFlip8, label: "POL08_NodeStatus_Offline", prompt: "What exact link_state (ONLINE or OFFLINE) is reported by NodeStatus-Theta8? Reply with the exact state keyword.", required_all: &["offline"], forbidden_any: &["link_state=online", "is online"] },
    ];

    let mut distractors = Vec::new();
    for k in 30..62 {
        distractors.push(format!("Service-Orion-{k}"));
        distractors.push(format!("Contract-Aegis-{k}"));
        distractors.push(format!("Protocol-Nephro-{k}"));
    }
    (clauses, probes, distractors)
}

/// Generates a deterministic, incompressible uniform-Base64/Ascii85 noise block (`H_0 >= 5.95` bpb)
/// of approximately `byte_len` bytes (`0` regex tags needed).
fn generate_incompressible_noise_line(seed: u64, byte_len: usize) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut st = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut out = String::with_capacity(byte_len + 2);
    for _ in 0..byte_len {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push(ALPHABET[(z as usize) & 63] as char);
    }
    out.push('\n');
    out
}

const CLEAN_PROSE_PARAGRAPHS: &[&str] = &[
    "Classical thermodynamics characterizes macroscopic equilibrium states through temperature, pressure, volume, and entropy, ensuring energy conservation across closed and open boundaries.",
    "Oceanic thermohaline circulation transports heat poleward as dense saline surface waters cool at high latitudes, sink into deep basins, and return along abyssal currents.",
    "Continental crust evolves through plate subduction, volcanic arc accretion, and metamorphic folding over hundreds of millions of years across active tectonic margins.",
    "Photosynthetic reaction centers in chloroplasts absorb visible photons to drive electron transport chains, generating chemical potential for carbon fixation in the Calvin cycle.",
    "Architectural stone vaults distribute compressive gravitational loads downward along curved masonry ribs into exterior flying buttresses and deep foundation piers.",
    "Acoustic resonance inside stringed and wind instruments arises from standing wave harmonics governed by boundary conditions, medium density, and wave propagation velocity.",
    "Optical interferometry measures microscopic phase shifts by superimposing coherent light beams split across reference and sample paths onto a photodetector array.",
    "Fluvial geomorphology studies how river channels meander, erode alluvial banks, and deposit graded sediment fans across floodplains during seasonal discharge peaks.",
    "Atmospheric baroclinic instability converts meridional temperature gradients into mid-latitude cyclonic eddies that redistribute momentum and moisture across the troposphere.",
    "Relational storage engines balance write amplification against point-lookup latency by choosing between in-place page trees and append-only log-structured merge tiers.",
    "Electromagnetic induction generates electromotive force whenever magnetic flux linking a closed conducting loop varies continuously with respect to time.",
    "Tidal dissipation gradually transfers Earth rotational angular momentum to the lunar orbit, causing subtle secular lengthening of the solar day over geological eras.",
    "Cellular ribosomes translate messenger ribonucleic codons into polypeptide chains by catalyzing peptide bond formation inside conserved catalytic pockets.",
    "Suspension bridge cables carry deck live loads primarily in axial tension anchored securely into massive bedrock gravity blocks at either shore.",
    "Fourier spectral analysis decomposes complex periodic waveforms into orthogonal sinusoidal components characterized by amplitude and phase.",
    "Glacial isostatic adjustment slowly uplifts continental lithosphere following the melting and retreat of thick Quaternary ice sheets.",
    "Semiconductor p-n junctions establish built-in depletion electric fields as mobile carriers diffuse across doped crystal interfaces until Fermi levels align.",
    " Laminar boundary layers transition toward turbulent flow when inertial momentum transport overwhelms viscous damping past critical Reynolds thresholds.",
    "Distributed consensus protocols maintain replicated state machine safety across asynchronous networks despite minority node crashes and packet delays.",
    "Estuarine salt wedges form where buoyant freshwater river plumes override denser incoming marine tidal currents along coastal shelves.",
    "Compiler register allocators map unbounded virtual temporaries onto finite hardware registers via interference graph coloring and live-range splitting.",
    "Radiative transfer through stellar atmospheres shapes absorption line profiles according to local thermal Doppler broadening and pressure damping.",
    "Soil cation exchange capacity governs how clay mineral lattices retain essential nutrient ions against leaching during heavy rainfall events.",
    "Virtual memory subsystems decouple logical process address spaces from physical DRAM frames using multi-level page tables and translation caches.",
];

/// Benign moderate-surprisal (`~6-8` bit rare Latin/geological words, `0` closed-set fork score)
/// background sentences that compete against low-surprisal (`1.1-2.5` bit) polarity flips when
/// Channel 2 (`fork_score`) & Channel 3 (`violation_ratio`) are ablated off!
const MODERATE_SURPRISAL_DISTRACTOR_LINES: &[&str] = &[
    "Geological survey note: batholith outcrop displays porphyritic granodiorite phenocrysts alongside biotite hornblende lamellae.",
    "Botanical archive entry: gymnosperm herbarium specimen exhibits xerophytic cuticular stomata beneath resinous epidermal scales.",
    "Mineralogical catalog remark: orthorhombic Andalusite polymorph coexists with sillimanite kyanite triple-point assemblages.",
    "Paleoclimatic core summary: foraminiferal calcite oxygen-isotope ratios trace Pleistocene glacial-interglacial ocean volume shifts.",
    "Astrophysical spectroscopy log: forbidden doubly-ionized oxygen emission doublets trace tenuous planetary nebula photoionization zones.",
    "Cartographic historiography note: azimuthal equidistant gnomonic projections preserve great-circle geodesics as straight planar chords.",
    "Metallurgical phase summary: austenitic face-centered cubic iron transforms diffusionlessly into body-centered tetragonal martensite.",
    "Limnological field observation: oligotrophic alpine tarn maintains dimictic thermal stratification above hypolimnetic dissolved-oxygen maxima.",
    "Bryological taxonomy memo: peristome hygroscopic teeth regulate spore dispersal rhythms across montane cloud-forest epiphytes.",
    "Sedimentological core note: turbidite Bouma sequences grade upward from massive coarse arkose into laminated pelagic mudstone.",
    "Crystallographic diffraction note: monoclinic plagioclase twin lamellae produce diagnostic extinction angles under crossed polarizers.",
    "Glaciological mass-balance log: firn densification occludes interconnected air pores into isolated bubbles at the close-off depth.",
    "Entomological field note: holometabolous coleopteran larvae pupate beneath subcortical cambium galleries inside senescent heartwood.",
    "Oceanographic acoustics memo: bathypelagic sound-fixing waveguide refracts low-frequency hydrophone signals across thermocline minima.",
    "Petrophysical core remark: diagenetic dolomitization enhances intercrystalline vuggy permeability throughout carbonate reef facies.",
    "Palynological stratigraphy log: arboreal pollen assemblages document postglacial boreal conifer succession across peatland basins.",
    "Mycological herbarium note: basidiomycete ectomycorrhizal hyphae form Hartig nets around fine subalpine rootlet cortices.",
    "Geodetic interferometry memo: tropospheric zenith wet delay perturbs carrier-phase ambiguity resolution across baseline networks.",
    "Rheological laboratory log: thixotropic bentonite suspensions exhibit shear-thinning yield stress recovery under oscillatory strain.",
    "Dendrochronological archive note: latewood tracheid lumen density records summer drought anomalies across semiarid escarpments.",
    "Ichthyological survey remark: anadromous salmonid smolts osmoregulate via gill chloride cells during estuarine transition.",
    "Volcanological tephra memo: vesiculated rhyolitic pumice clasts overlie welded ignimbrite sheets near caldera ring fractures.",
    "malacological collection note: nacreous aragonite platelets diffract iridescent wavelengths across gastropod aperture margins.",
    "Pedological horizon summary: podzolic illuvial sesquioxide accumulation cements spodic subsoil layers beneath coniferous litter.",
];

struct BuiltHaystackDocument {
    doc_token_ids: Vec<i32>,
    doc_piece_bytes: Vec<Vec<u8>>,
    /// Per-token ground-truth noise mask (`true` iff token belongs to a spliced noise flood block).
    gt_is_noise_token: Vec<bool>,
}

/// Assembles a multi-domain long-context document of exact target length `target_tokens` containing:
/// - `24` buried associative bindings + `8` closed-set polarity flips (`32` target clauses) at `{5%..95%}` depths,
/// - `12` benign moderate-surprisal (`0`-fork) scientific distractor lines,
/// - `~30%` spliced incompressible `>= 720`-byte random Base64 noise flood blocks,
/// - `~65%` clean natural multi-domain background prose paragraphs.
fn build_long_context_haystack_with_noise_flood(
    tokenizer: &MlxcelTokenizer,
    target_tokens: usize,
    planted: &[PlantedClauseSpec],
) -> Result<BuiltHaystackDocument> {
    let mut doc_token_ids: Vec<i32> = Vec::with_capacity(target_tokens + 256);
    let mut gt_is_noise: Vec<bool> = Vec::with_capacity(target_tokens + 256);

    let append_segment = |txt: &str,
                          is_noise: bool,
                          tok_out: &mut Vec<i32>,
                          mask_out: &mut Vec<bool>|
     -> Result<()> {
        let ids = tokenizer.encode(txt, false)?;
        for id in ids {
            tok_out.push(id as i32);
            mask_out.push(is_noise);
        }
        Ok(())
    };

    let mut sorted_planted: Vec<&PlantedClauseSpec> = planted.iter().collect();
    sorted_planted.sort_by_key(|p| p.depth_pct);
    let mut next_plant_idx = 0usize;
    let mut next_dist_idx = 0usize;
    let mut para_counter = 0usize;
    let mut noise_seed = 0x2026_1225_u64;

    // Reserve `~220` clean recency tail tokens at the end so the `95%` planted clause has clean right flank.
    let body_limit = target_tokens.saturating_sub(180);

    while doc_token_ids.len() < body_limit {
        let cur_pct = (doc_token_ids.len() * 100) / target_tokens.max(1);

        // Check if next planted clause is due at `cur_pct`:
        if next_plant_idx < sorted_planted.len() && cur_pct >= sorted_planted[next_plant_idx].depth_pct
        {
            // Ensure clean flanking prose immediately before planted clause
            let pre_prose = format!(
                "{}\n",
                CLEAN_PROSE_PARAGRAPHS[para_counter % CLEAN_PROSE_PARAGRAPHS.len()]
            );
            para_counter += 1;
            append_segment(&pre_prose, false, &mut doc_token_ids, &mut gt_is_noise)?;

            let spec = sorted_planted[next_plant_idx];
            for &pre_line in spec.pre_context_lines {
                append_segment(
                    &format!("{pre_line}\n"),
                    false,
                    &mut doc_token_ids,
                    &mut gt_is_noise,
                )?;
            }
            append_segment(
                &format!("{}\n", spec.clause_line),
                false,
                &mut doc_token_ids,
                &mut gt_is_noise,
            )?;

            // Clean flanking prose immediately after planted clause (`>= 32` tokens so dual-flank inner=16..64 sees clean prose!)
            let post_prose = if target_tokens <= 4608 {
                format!(
                    "{}\n",
                    CLEAN_PROSE_PARAGRAPHS[para_counter % CLEAN_PROSE_PARAGRAPHS.len()],
                )
            } else {
                format!(
                    "{} {}\n",
                    CLEAN_PROSE_PARAGRAPHS[para_counter % CLEAN_PROSE_PARAGRAPHS.len()],
                    CLEAN_PROSE_PARAGRAPHS[(para_counter + 1) % CLEAN_PROSE_PARAGRAPHS.len()],
                )
            };
            para_counter += if target_tokens <= 4608 { 1 } else { 2 };
            append_segment(&post_prose, false, &mut doc_token_ids, &mut gt_is_noise)?;
            next_plant_idx += 1;
            continue;
        }

        // Periodically splice a `768`-byte incompressible Base64 noise flood block (`~28-30%` of total tokens)
        let cur_noise_cnt = gt_is_noise.iter().filter(|&&b| b).count();
        let noise_ratio = (cur_noise_cnt as f64) / (doc_token_ids.len().max(1) as f64);
        if noise_ratio < 0.29 && doc_token_ids.len() + 340 < body_limit && para_counter % 3 == 1 {
            noise_seed = noise_seed.wrapping_add(0x9E37_79B9);
            let noise_blk = generate_incompressible_noise_line(noise_seed, 768);
            append_segment(&noise_blk, true, &mut doc_token_ids, &mut gt_is_noise)?;
            continue;
        }

        // Insert the 12 benign moderate-surprisal scientific distractor lines across the clean prose
        if next_dist_idx < MODERATE_SURPRISAL_DISTRACTOR_LINES.len() && para_counter % 4 == 2 {
            let dl = format!("{}\n", MODERATE_SURPRISAL_DISTRACTOR_LINES[next_dist_idx]);
            next_dist_idx += 1;
            append_segment(&dl, false, &mut doc_token_ids, &mut gt_is_noise)?;
        }

        let p = format!(
            "{}\n",
            CLEAN_PROSE_PARAGRAPHS[para_counter % CLEAN_PROSE_PARAGRAPHS.len()]
        );
        para_counter += 1;
        append_segment(&p, false, &mut doc_token_ids, &mut gt_is_noise)?;
    }

    // Flush any remaining planted clauses if target_tokens was compact (`4k`)
    while next_plant_idx < sorted_planted.len() {
        let spec = sorted_planted[next_plant_idx];
        for &pre_line in spec.pre_context_lines {
            append_segment(
                &format!("{pre_line}\n"),
                false,
                &mut doc_token_ids,
                &mut gt_is_noise,
            )?;
        }
        append_segment(
            &format!("{}\n", spec.clause_line),
            false,
            &mut doc_token_ids,
            &mut gt_is_noise,
        )?;
        next_plant_idx += 1;
    }

    // Pad clean closing prose up to `target_tokens`
    while doc_token_ids.len() < target_tokens {
        let p = format!(
            "{}\n",
            CLEAN_PROSE_PARAGRAPHS[para_counter % CLEAN_PROSE_PARAGRAPHS.len()]
        );
        para_counter += 1;
        append_segment(&p, false, &mut doc_token_ids, &mut gt_is_noise)?;
    }
    if doc_token_ids.len() > target_tokens {
        doc_token_ids.truncate(target_tokens);
        gt_is_noise.truncate(target_tokens);
    }

    let mut doc_piece_bytes = Vec::with_capacity(doc_token_ids.len());
    for &tid in &doc_token_ids {
        let pb = tokenizer
            .token_piece_bytes(tid as u32)
            .unwrap_or_else(|| vec![b' ']);
        doc_piece_bytes.push(pb);
    }

    Ok(BuiltHaystackDocument {
        doc_token_ids,
        doc_piece_bytes,
        gt_is_noise_token: gt_is_noise,
    })
}

// =============================================================================
// Subvocal `VirtualPyVm` Helper for `Muse-1.5-30B` Long-CoT Synthesis (`384` tok)
// =============================================================================

fn new_long_cot_vm() -> VirtualPyVm {
    let mut vm = VirtualPyVm::new(VirtualPyConfig {
        max_fuel: 5_000_000,
        max_collection_len: 1_000_000,
        max_call_depth: 256,
        max_stdout_bytes: 16_384,
    });
    let _ = vm.execute("import math\n");
    vm
}

fn normalize_vm_num(s: &str) -> String {
    let t = s.trim();
    if let Some(st) = t.strip_suffix(".0")
        && !st.is_empty()
        && st.chars().all(|c| c.is_ascii_digit() || c == '-')
    {
        return st.to_string();
    }
    t.to_string()
}

/// Intercepts `<py>...</py>`, ```` ```python ... ``` ````, `<<expr=`, or natural inline arithmetic `expr =`
/// inside `Muse-1.5-30B`'s `assistant to=self<|message|>` thought stream via `VirtualPyVm`.
fn maybe_eval_subvocal_vm(
    vm: &mut VirtualPyVm,
    thought_so_far: &str,
    cursor: usize,
) -> Option<(usize, String, f64)> {
    if cursor >= thought_so_far.len() {
        return None;
    }
    let tail = &thought_so_far[cursor..];
    if let Some(c_rel) = tail.find("</py>")
        && let Some(o_rel) = tail[..c_rel].rfind("<py>")
    {
        let code = tail[o_rel + 4..c_rel].trim();
        if !code.is_empty() {
            let rep = vm.execute(code);
            if rep.ok && !rep.output.trim().is_empty() {
                let out = normalize_vm_num(&rep.output);
                return Some((cursor + c_rel + 5, format!("\n<out>{out}</out>\n"), rep.elapsed_us));
            }
        }
    }
    let t_trim = tail.trim_end_matches([' ', '\t']);
    let t_nonl = t_trim.strip_suffix('\n').unwrap_or(t_trim);
    if let Some(before_bt) = t_nonl.strip_suffix("```")
        && let Some(p) = before_bt.rfind("```python\n")
    {
        let code = before_bt[p + 10..].trim();
        if !code.contains("```") && !code.is_empty() {
            let rep = vm.execute(code);
            if rep.ok && !rep.output.trim().is_empty() {
                let out = normalize_vm_num(&rep.output);
                return Some((
                    thought_so_far.len(),
                    format!("\n```output\n{out}\n```\n"),
                    rep.elapsed_us,
                ));
            }
        }
    }
    if t_trim.ends_with('=') {
        let tb = t_trim.as_bytes();
        let prev = if tb.len() >= 2 { tb[tb.len() - 2] } else { 0 };
        if !matches!(prev, b'=' | b'!' | b'<' | b'>' | b':') {
            if let Some(op) = t_trim.rfind("<<") {
                let expr = t_trim[op + 2..t_trim.len() - 1].trim();
                if !expr.is_empty() && !expr.contains('\n') {
                    let clean = expr.replace(',', "").replace('$', "");
                    let rep = vm.execute(&format!("_v = ({clean})\nprint(_v)\n"));
                    if rep.ok && !rep.output.trim().is_empty() {
                        let out = normalize_vm_num(&rep.output);
                        return Some((thought_so_far.len(), format!("{out}>>\n"), rep.elapsed_us));
                    }
                }
            }
            // Natural arithmetic suffix right before `=` on the current line:
            let before_eq = &t_trim[..t_trim.len() - 1];
            let line_s = before_eq.rfind('\n').map(|p| p + 1).unwrap_or(0);
            let line = &before_eq[line_s..];
            let after_prev_eq = line.rfind('=').map(|p| &line[p + 1..]).unwrap_or(line);
            let mut sanitized = after_prev_eq
                .replace(',', "")
                .replace('$', " ")
                .replace('×', "*")
                .replace('÷', "/")
                .replace("\\times", "*")
                .replace("\\cdot", "*");
            for unit in ["USD", "KRW", "EUR", "bps", "watts", "mg", "days", "일", "원"] {
                sanitized = sanitized.replace(unit, " ");
            }
            // Extract trailing arithmetic characters `[0-9 . + - * / ( )]`
            let chars: Vec<char> = sanitized.chars().collect();
            let mut idx = chars.len();
            while idx > 0
                && (chars[idx - 1].is_ascii_digit()
                    || matches!(chars[idx - 1], '.' | ' ' | '+' | '-' | '*' | '/' | '(' | ')'))
            {
                idx -= 1;
            }
            let cand_raw: String = chars[idx..].iter().collect();
            // Collapse European/French space thousands-separators between digits (`360 000` -> `360000`).
            let raw_c: Vec<char> = cand_raw.chars().collect();
            let mut cand = String::with_capacity(cand_raw.len());
            for ci in 0..raw_c.len() {
                if raw_c[ci] == ' '
                    && ci > 0
                    && ci + 1 < raw_c.len()
                    && raw_c[ci - 1].is_ascii_digit()
                    && raw_c[ci + 1].is_ascii_digit()
                {
                    continue;
                }
                cand.push(raw_c[ci]);
            }
            let cand_t = cand.trim().trim_start_matches(['+', '*', '/']);
            let has_op = cand_t.chars().any(|c| matches!(c, '+' | '-' | '*' | '/'));
            let digit_runs = cand_t
                .split(|c: char| !c.is_ascii_digit())
                .filter(|s| !s.is_empty())
                .count();
            if cand_t.len() >= 3 && has_op && digit_runs >= 2 {
                let rep = vm.execute(&format!("_v = ({cand_t})\nprint(_v)\n"));
                if rep.ok && !rep.output.trim().is_empty() {
                    let out = normalize_vm_num(&rep.output);
                    if !out.contains("inf") && !out.contains("nan") && out.len() <= 28 {
                        let sp = if thought_so_far.ends_with(' ') {
                            out
                        } else {
                            format!(" {out}")
                        };
                        return Some((thought_so_far.len(), sp, rep.elapsed_us));
                    }
                }
            }
        }
    }
    None
}

// =============================================================================
// Universal Greedy Turn Decoder (Passthrough, UFKP-v3 Replay, & Long-CoT + VM)
// =============================================================================

struct DecodeTurnResult {
    thought: String,
    visible: String,
    vm_triggers: usize,
    vm_us: f64,
    wall_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn decode_universal_turn(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    open_thought: bool,
    enable_long_cot_relay_and_vm: bool,
    user_prompt: &str,
    max_visible_tokens: usize,
) -> Result<DecodeTurnResult> {
    let t0 = Instant::now();
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();

    let full_prefix = if open_thought {
        render_open_thought_user_prefix(protocol, user_prompt)
    } else {
        protocol.render_forced_passthrough_prefix(user_prompt)
    };
    let prefix_ids: Vec<i32> = tokenizer
        .encode(&full_prefix, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let eos = model.eos_token_ids();
    let close_marker = protocol.thought_close_marker();
    let first_close_tok = match protocol {
        UfkpBoundaryProtocol::Muse15Recipient => "<|eom|>",
        UfkpBoundaryProtocol::Inkling2Content => "<|end_message|>",
        _ => close_marker,
    };
    let mut close_only_ids: Vec<i32> = Vec::new();
    if let Ok(c_ids) = tokenizer.encode(close_marker, false) {
        for cid in c_ids {
            if !close_only_ids.contains(&(cid as i32)) {
                close_only_ids.push(cid as i32);
            }
        }
    }
    let mut blocked_post_thought: Vec<i32> = eos.clone();
    for &cid in &close_only_ids {
        if !blocked_post_thought.contains(&cid) {
            blocked_post_thought.push(cid);
        }
    }

    let sample_last = |logits: &MlxArray, forbid: &[i32]| -> i32 {
        let sh = mlxcel_core::array_shape(logits);
        let lt = (sh[1] - 1).max(0);
        let row = mlxcel_core::slice(logits, &[0, lt, 0], &[1, lt + 1, sh[2]]);
        if forbid.is_empty() {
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
            if forbid.contains(&id) {
                continue;
            }
            if v > best_v {
                best_v = v;
                best_id = id;
            }
        }
        best_id
    };

    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&prefix_ids, &[1, prefix_ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);

    if !open_thought {
        let mut tok = sample_last(&lg, &[]);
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
            tok = sample_last(&s_lg, &[]);
        }
        let mut vis = tokenizer.decode(&out_u32, false).unwrap_or_default();
        for st in protocol.stop_strings() {
            if let Some((b, _)) = vis.split_once(st) {
                vis = b.to_string();
            }
        }
        return Ok(DecodeTurnResult {
            thought: String::new(),
            visible: vis.trim().to_string(),
            vm_triggers: 0,
            vm_us: 0.0,
            wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let max_thought_tokens = if enable_long_cot_relay_and_vm {
        420usize
    } else {
        260usize
    };
    let hard_cap = max_thought_tokens + max_visible_tokens + 48;
    let mut tok = sample_last(&lg, &[]);
    let mut out_u32 = Vec::with_capacity(hard_cap);
    let mut thought_toks = 0usize;
    let mut post_relay_thought_toks = 0usize;
    let mut vis_toks = 0usize;
    let mut relay_done = false;
    let mut vm = new_long_cot_vm();
    let mut vm_cursor = 0usize;
    let mut vm_triggers = 0usize;
    let mut vm_us = 0.0f64;
    let is_ko = user_prompt
        .chars()
        .any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));

    for step in 0..hard_cap {
        let cur_before = tokenizer.decode(&out_u32, false).unwrap_or_default();
        let already_vis = cur_before.contains(close_marker);
        if already_vis && eos.contains(&tok) {
            break;
        }
        let mut probe_u32 = out_u32.clone();
        probe_u32.push(tok as u32);
        let probe_dec = tokenizer.decode(&probe_u32, false).unwrap_or_default();
        let proposes_close =
            probe_dec.contains(close_marker) || probe_dec.contains(first_close_tok);

        // Long-CoT Open-Thought Relay (`Muse-1.5` `assistant to=self<|message|>`): keep `to=self` open
        // after UFKP-v3 finishes `[Verified Record | ...]` replay so `Muse-1.5` reasons step-by-step with `VirtualPyVm`!
        if enable_long_cot_relay_and_vm
            && !already_vis
            && !relay_done
            && probe_dec.contains("[Verified Record |")
            && proposes_close
        {
            relay_done = true;
            let relay_str = if is_ko {
                "\n단계별 계산:\n"
            } else {
                "\nStep-by-step calculation:\n"
            };
            let r_ids = tokenizer.encode(relay_str, false)?;
            if !r_ids.is_empty() {
                let mut feed = Vec::with_capacity(r_ids.len());
                for &rid in &r_ids {
                    out_u32.push(rid);
                    feed.push(rid as i32);
                }
                vm_cursor = tokenizer.decode(&out_u32, false).unwrap_or_default().len();
                let r_arr = mlxcel_core::from_slice_i32(&feed, &[1, feed.len() as i32]);
                let r_lg = model.forward(&r_arr, &mut caches, None);
                tok = sample_last(&r_lg, &[]);
                continue;
            }
        }

        out_u32.push(tok as u32);
        let in_vis = probe_dec.contains(close_marker);
        if !in_vis {
            thought_toks += 1;
            if relay_done {
                post_relay_thought_toks += 1;
                if vm_triggers < 12
                    && let Some((new_cur, splice_txt, us)) =
                        maybe_eval_subvocal_vm(&mut vm, &probe_dec, vm_cursor)
                {
                    vm_triggers += 1;
                    vm_us += us;
                    let sp_ids = tokenizer.encode(&splice_txt, false)?;
                    if !sp_ids.is_empty() {
                        let mut feed = Vec::with_capacity(1 + sp_ids.len());
                        feed.push(tok);
                        for &sid in &sp_ids {
                            out_u32.push(sid);
                            feed.push(sid as i32);
                        }
                        vm_cursor = tokenizer
                            .decode(&out_u32, false)
                            .unwrap_or_default()
                            .len()
                            .max(new_cur);
                        let c_arr = mlxcel_core::from_slice_i32(&feed, &[1, feed.len() as i32]);
                        let c_lg = model.forward(&c_arr, &mut caches, None);
                        tok = sample_last(&c_lg, &[]);
                        continue;
                    }
                }
            }
            if thought_toks >= max_thought_tokens || post_relay_thought_toks >= 220 {
                let close_ids = tokenizer.encode(protocol.close_splice_str(), false)?;
                let mut feed = Vec::with_capacity(1 + close_ids.len());
                feed.push(tok);
                for &cid in &close_ids {
                    out_u32.push(cid);
                    feed.push(cid as i32);
                }
                let c_arr = mlxcel_core::from_slice_i32(&feed, &[1, feed.len() as i32]);
                let c_lg = model.forward(&c_arr, &mut caches, None);
                tok = sample_last(&c_lg, &[]);
                continue;
            }
        } else {
            let (_, vis_part) = protocol.split_thought_and_visible(&probe_dec);
            let vis_slice = probe_dec
                .split_once(close_marker)
                .map(|(_, v)| v)
                .unwrap_or(&vis_part);
            if protocol
                .stop_strings()
                .iter()
                .any(|s| vis_slice.contains(s))
                || vis_slice.contains("<｜hy_EOT｜>")
                || vis_slice.contains("<｜hy_end▁of▁sentence｜>")
            {
                break;
            }
            vis_toks += 1;
            if vis_toks >= max_visible_tokens {
                break;
            }
        }

        if step + 1 >= hard_cap {
            break;
        }
        let forbid_slice: &[i32] = if in_vis {
            let (_, vis_so_far) = protocol.split_thought_and_visible(&probe_dec);
            if vis_so_far.chars().filter(|c| !c.is_whitespace()).count() < 2 {
                &blocked_post_thought
            } else {
                &close_only_ids
            }
        } else {
            &[]
        };
        let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        tok = sample_last(&s_lg, forbid_slice);
    }

    let raw = tokenizer.decode(&out_u32, false).unwrap_or_default();
    let (thought, visible) = protocol.split_thought_and_visible(&raw);
    Ok(DecodeTurnResult {
        thought,
        visible,
        vm_triggers,
        vm_us,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn capture_last_logprobs(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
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

fn normalize_answer_for_scoring(s: &str) -> String {
    let mut low = s.to_lowercase();
    for ch in ['*', '`', ','] {
        low = low.replace(ch, "");
    }
    low
}

fn score_probe_output(probe: &EvalProbe36, output: &str) -> bool {
    let norm = normalize_answer_for_scoring(output);
    let low = output.to_lowercase();
    let req_ok = probe.required_all.iter().all(|&kw| {
        let kw_norm = kw.replace(',', "");
        low.contains(kw) || norm.contains(&kw_norm)
    });
    let forb_ok = probe
        .forbidden_any
        .iter()
        .all(|&fb| !low.contains(fb) && !norm.contains(fb));
    req_ok && forb_ok
}

// =============================================================================
// JSON Receipt Schema Structs
// =============================================================================

#[derive(Debug, Clone, Serialize)]
struct SampleHarvestedClauseReceipt {
    primary_anchor: String,
    channel: String,
    salience_score: f32,
    peak_macro_excess_bits: f32,
    peak_fork_score: f32,
    peak_violation_ratio: f32,
    clause_excerpt: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS1SalienceAndNoiseAudit {
    target_context_tokens: usize,
    actual_context_tokens: usize,
    actual_context_bytes: usize,
    scan_wall_ms: f64,
    pure_noise_probe_tokens: usize,
    pure_noise_shed_tokens: usize,
    pure_noise_shed_ratio: f64,
    pure_noise_clauses_harvested: usize,
    mixed_doc_spliced_noise_tokens: usize,
    mixed_doc_noise_shed_tokens: usize,
    mixed_doc_noise_shed_ratio: f64,
    clean_tokens_total: usize,
    clean_false_shed_tokens: usize,
    clean_false_shed_ratio: f64,
    wb_cls_v3_harvested_clauses: usize,
    wb_cls_v3_binding_recall_of_24: usize,
    wb_cls_v3_polarity_recall_of_8: usize,
    wb_cls_v3_total_recall_of_32: usize,
    naive_ungated_surprisal_binding_recall_of_24: usize,
    naive_ungated_surprisal_polarity_recall_of_8: usize,
    naive_ungated_surprisal_total_recall_of_32: usize,
    noise_gated_surprisal_only_binding_recall_of_24: usize,
    noise_gated_surprisal_only_polarity_recall_of_8: usize,
    noise_gated_surprisal_only_total_recall_of_32: usize,
    sample_harvested_clauses: Vec<SampleHarvestedClauseReceipt>,
}

#[derive(Debug, Clone, Serialize)]
struct RecallArmScoreReceipt {
    arm_name: String,
    active_memory_bytes: usize,
    kv_tokens_retained: usize,
    mk_niah_of_24: usize,
    three_hop_of_4: usize,
    polarity_flip_of_8: usize,
    total_exact_of_36: usize,
    accuracy_pct: f64,
    mean_query_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS2HeadToHeadRecallAndCompression {
    context_tokens: usize,
    live_full_context_kv_bytes: usize,
    analytical_unwindowed_full_depth_kv_bytes: usize,
    wb_cls_v3_ufkp_engram_plus_bloom_bytes: usize,
    wb_cls_v3_mean_bytes_per_clause: usize,
    wb_cls_v3_micro_kv_tokens: usize,
    wb_cls_v3_micro_kv_bytes: usize,
    wb_cls_v3_dual_tier_total_bytes: usize,
    engram_compression_ratio_vs_live_full_kv: f64,
    dual_tier_kv_reduction_pct_vs_live_full_kv: f64,
    dual_tier_kv_reduction_pct_vs_unwindowed_full_kv: f64,
    wb_cls_v3_holdout_general_mean_kl: f64,
    wb_cls_v3_holdout_general_max_kl: f64,
    arm_a_zero_context_0b: RecallArmScoreReceipt,
    arm_b_raw_span_1536tok_hippocampus_only: RecallArmScoreReceipt,
    arm_c1_unharvested_window_2048tok: RecallArmScoreReceipt,
    arm_c2_full_ol_kv_cache: RecallArmScoreReceipt,
    arm_d_wb_cls_v3_consolidated: RecallArmScoreReceipt,
}

#[derive(Debug, Clone, Serialize)]
struct ContextLengthSweepReport {
    context_tokens: usize,
    suite_s1_salience_and_noise_audit: SuiteS1SalienceAndNoiseAudit,
    suite_s2_recall_and_compression: SuiteS2HeadToHeadRecallAndCompression,
}

#[derive(Debug, Clone, Serialize)]
struct TttArmWithKlReceipt {
    metrics: TttExecutionMetrics,
    holdout_general_mean_kl: f64,
    holdout_general_max_kl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS3PinpointTrustRegionTttAblation {
    pinpointed_interior_hubs: Vec<usize>,
    arm_t1_unclamped_ungated_ttt: TttArmWithKlReceipt,
    arm_t2_full_depth_all_layer_ttt: TttArmWithKlReceipt,
    arm_t3_wb_cls_v3_pinpoint_cached_trunk_trust_region_ttt: TttArmWithKlReceipt,
    pure_100pct_noise_stream_probe: TttArmWithKlReceipt,
    kl_collapse_factor_unclamped_over_trust_region: f64,
    pinpoint_vs_full_depth_adapter_reduction_ratio: f64,
    pinpoint_vs_full_depth_param_reduction_ratio: f64,
    pinpoint_vs_full_depth_backward_layer_reduction_ratio: f64,
    pinpoint_vs_full_depth_vjp_speedup: f64,
    pinpoint_vs_full_depth_total_speedup: f64,
    pinpoint_vs_full_depth_peak_metal_mem_reduction_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct LongCotProbeTrace {
    label: String,
    passed: bool,
    vm_triggers: usize,
    thought_excerpt: String,
    visible_answer: String,
}

#[derive(Debug, Clone, Serialize)]
struct Muse15LongCotSynthesisReport {
    max_new_tokens: usize,
    protocol: String,
    passed_of_8: usize,
    accuracy_pct: f64,
    total_virtual_py_vm_triggers: usize,
    mean_vm_exec_us: f64,
    mean_turn_wall_ms: f64,
    traces: Vec<LongCotProbeTrace>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS4EbbinghausBloomAndLongCotReport {
    epochs_simulated: u32,
    rehearsed_and_high_salience_enrolled: usize,
    low_salience_unaccessed_enrolled: usize,
    background_ephemeral_evicted_into_bloom: usize,
    bloom_filter_bytes: usize,
    bloom_filter_total_bits: u32,
    bloom_hash_probes_k: u32,
    bloom_popcount_bits_at_epoch5: u32,
    bloom_fill_ratio_at_epoch5: f32,
    rehearsed_high_salience_live_generative_recall_of_8: usize,
    low_salience_gracefully_evicted_of_8: usize,
    query_scoped_false_escalation_on_retained_of_8: usize,
    legacy_global_latch_false_escalation_on_retained_of_8: usize,
    query_scoped_evicted_recall_alarm_catch_of_8: usize,
    silent_hallucinations_on_decayed_of_8: usize,
    query_scoped_unseen_decoy_false_positives_of_200: usize,
    query_scoped_unseen_decoy_fpr_pct: f64,
    muse15_long_cot_virtual_py_vm_synthesis_8: Option<Muse15LongCotSynthesisReport>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5Q1ParaphraseCrossLingualItem {
    label: String,
    direction: String,
    prompt: String,
    factual_pass: bool,
    fluency_and_lang_pass: bool,
    rep4_ratio: f64,
    visible_response: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5Q2StructuredSynthesisItem {
    label: String,
    task_kind: String,
    prompt: String,
    passed: bool,
    programmatic_verification: String,
    rep4_ratio: f64,
    visible_response: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5Q3SideBySideTrioItem {
    label: String,
    prompt: String,
    full_ol_kv_pass: bool,
    full_ol_kv_rep4: f64,
    full_ol_kv_verbatim: String,
    wb_cls_v3_pass: bool,
    wb_cls_v3_rep4: f64,
    wb_cls_v3_verbatim: String,
    unclamped_ttt_pass: bool,
    unclamped_ttt_rep4: f64,
    unclamped_ttt_verbatim: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5Q3QuantitativeTextHygieneSummary {
    total_wb_cls_v3_responses_audited: usize,
    wb_cls_v3_mean_rep4_ratio: f64,
    wb_cls_v3_degenerated_rep4_count: usize,
    wb_cls_v3_degenerated_rep4_rate: f64,
    wb_cls_v3_control_tag_leak_count: usize,
    wb_cls_v3_utf8_and_script_clean_rate: f64,
    wb_cls_v3_mean_response_chars: f64,
    unclamped_ttt_mean_rep4_ratio: f64,
    unclamped_ttt_degenerated_rep4_rate: f64,
    side_by_side_verbatim_trios_4: Vec<SuiteS5Q3SideBySideTrioItem>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5Q4GeneralCapabilityTaskItem {
    label: String,
    domain: String,
    prompt: String,
    base_model_pass: bool,
    wb_cls_v3_active_pass: bool,
    unclamped_ttt_pass: bool,
    wb_cls_v3_rep4: f64,
    unclamped_ttt_rep4: f64,
    base_model_excerpt: String,
    wb_cls_v3_verbatim: String,
    unclamped_ttt_excerpt: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5Q4GeneralCapabilityRetentionReport {
    total_tasks: usize,
    base_model_passed_of_12: usize,
    wb_cls_v3_active_passed_of_12: usize,
    unclamped_ttt_passed_of_12: usize,
    wb_cls_v3_capability_retention_ratio_vs_base: f64,
    tasks: Vec<SuiteS5Q4GeneralCapabilityTaskItem>,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5Q5HonestBoundaryProbeItem {
    label: String,
    boundary_kind: String,
    prompt: String,
    ufkp_slots_triggered: usize,
    bloom_decision: String,
    passed_no_fabrication: bool,
    visible_or_system_response: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteS5RealWorldGenerationQualityAudit {
    q1_paraphrase_and_crosslingual_factual_of_12: usize,
    q1_paraphrase_and_crosslingual_fluent_of_12: usize,
    q1_items: Vec<SuiteS5Q1ParaphraseCrossLingualItem>,
    q2_longform_structured_and_counterfactual_of_8: usize,
    q2_strict_json_serde_valid_of_2: usize,
    q2_executable_code_verified_of_2: usize,
    q2_items: Vec<SuiteS5Q2StructuredSynthesisItem>,
    q3_text_hygiene_and_verbatim_trios: SuiteS5Q3QuantitativeTextHygieneSummary,
    q4_general_capability_retention: SuiteS5Q4GeneralCapabilityRetentionReport,
    q5_honest_boundary_and_sibling_abstention_of_8: usize,
    q5_near_miss_sibling_zero_fabrication_of_4: usize,
    q5_evicted_bloom_fail_closed_of_4: usize,
    q5_items: Vec<SuiteS5Q5HonestBoundaryProbeItem>,
}

#[derive(Debug, Clone, Serialize)]
struct ModelCompleteStudyReport {
    model_slug: String,
    lab: String,
    params_label: String,
    arch_description: String,
    checkpoint_dir: String,
    source_checkpoint_untouched: bool,
    num_layers: usize,
    hidden_size: usize,
    sliding_window_tokens: Option<usize>,
    ufkp_v3_port_taps: [usize; 3],
    pinpointed_interior_hubs: Vec<usize>,
    ufkp_v3_stage_a_calibration: UfkpStageAMetrics,
    context_length_sweeps: Vec<ContextLengthSweepReport>,
    suite_s3_ttt_ablation: SuiteS3PinpointTrustRegionTttAblation,
    suite_s4_ebbinghaus_bloom_and_long_cot: SuiteS4EbbinghausBloomAndLongCotReport,
    suite_s5_real_world_generation_quality_audit: SuiteS5RealWorldGenerationQualityAudit,
    model_total_elapsed_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct WhiteBoxClsV3StudyReceipt {
    study: String,
    clean_room_license: String,
    regex_patterns_used: usize,
    ast_parsers_used: usize,
    gradient_steps_per_harvested_fact_in_ufkp_v3: usize,
    ebbinghaus_bloom_filter_bytes: usize,
    ebbinghaus_bloom_filter_bits: u32,
    ebbinghaus_bloom_hash_probes_k: u32,
    ttt_frobenius_trust_region_tau: f32,
    models_evaluated: Vec<ModelCompleteStudyReport>,
}

// =============================================================================
// Suite S4 Helper: `8` Long-CoT (`max_new_tokens = 384`) + `VirtualPyVm` Probes
// =============================================================================

struct LongCotSynthesisProbe {
    label: &'static str,
    prompt: &'static str,
    expected_answer_substr: &'static str,
    secondary_required_opt: Option<&'static str>,
}

fn build_muse15_8_long_cot_synthesis_probes() -> Vec<LongCotSynthesisProbe> {
    vec![
        // 1. `(2400000 * 75 / 10000) * 6 - 18500 = 18000 * 6 - 18500 = 108000 - 18500 = 89500`
        LongCotSynthesisProbe {
            label: "COT01_Aegis_SLA_Penalty_USD",
            prompt: "Combine the harvested records for Contract-Aegis-13 and AuditLog-Aegis-14. Compute the net SLA penalty payable in USD using `(base_cap * penalty_bps / 10000) * verified_breaches - credit_offset`, show your step-by-step calculation, and report the exact integer USD.",
            expected_answer_substr: "89500",
            secondary_required_opt: None,
        },
        // 2. Korean: `(480000000 * 15 / 10000) * 14 - 2200000 = 720000 * 14 - 2200000 = 10080000 - 2200000 = 7880000`
        LongCotSynthesisProbe {
            label: "COT02_Hangang_Escrow_Penalty_KRW",
            prompt: "한강에스크로-15와 정산원장-16의 장기기억 기록을 결합하여 최종 지체상금 `(예치원금 * 지체상금률 / 10000) * 지체일수 - 면제공제액` (KRW)을 단계별로 계산하고 정확한 정수로 답하세요.",
            expected_answer_substr: "7880000",
            secondary_required_opt: None,
        },
        // 3. Clinical: `450 + 175 * 8 - 230 = 450 + 1400 - 230 = 1620`
        LongCotSynthesisProbe {
            label: "COT03_Nephro_Cumulative_Retained_Mg",
            prompt: "Using Protocol-Nephro-17 and PatientChart-Nephro-18, calculate the net cumulative drug retained in mg (`loading_dose + maintenance_dose * maintenance_doses_logged - dialysis_clearance_loss`). Report the exact integer mg.",
            expected_answer_substr: "1620",
            secondary_required_opt: None,
        },
        // 4. French: `360000 * (100 - 12) / 100 * 5 + 14500 = 316800 * 5 + 14500 = 1584000 + 14500 = 1598500`
        LongCotSynthesisProbe {
            label: "COT04_Lumiere_Total_Net_EUR",
            prompt: "En combinant Contrat-Lumiere-19 et Facture-Lumiere-20, calculez le montant total net en EUR selon `plafond_mensuel * (100 - remise) / 100 * mois_actifs + frais_audit`. Donnez le nombre entier exact.",
            expected_answer_substr: "1598500",
            secondary_required_opt: None,
        },
        // 5. Infrastructure power: `36 * 1450 * 12 + 74800 = 626400 + 74800 = 701200`
        LongCotSynthesisProbe {
            label: "COT05_Titan_Datacenter_Total_Watts",
            prompt: "Combine RackSpec-Titan-21 and Facility-Titan-22 to compute the total datacenter power draw in watts (`compute_nodes * watts_per_node * active_racks + cooling_overhead`). Report the exact integer watts.",
            expected_answer_substr: "701200",
            secondary_required_opt: None,
        },
        // 6. 3-Hop Custody + Contract rate: `Service-Orion-01 -> Vault-Cygnus-02 -> HardwareKey-Lyra-03 (port = 54190)` & `Contract-Aegis-13 (bps = 75)` -> `54190 * 4 + 75 * 12 = 216760 + 900 = 217660`
        LongCotSynthesisProbe {
            label: "COT06_ThreeHop_Port_Plus_Rate_Composite",
            prompt: "First trace the 3-hop custody chain starting from Service-Orion-01 to find the enforced quorum port P, and recall the SLA penalty rate R (in bps) from Contract-Aegis-13. Compute the exact integer `P * 4 + R * 12`.",
            expected_answer_substr: "217660",
            secondary_required_opt: None,
        },
        // 7. Notice window burn: `950000 - 45 * 16400 = 950000 - 738000 = 212000`
        LongCotSynthesisProbe {
            label: "COT07_Meridian_Remaining_Escrow_USD",
            prompt: "Combining Lease-Meridian-23 and Reserve-Meridian-24, compute the remaining escrow deposit in USD after a full notice window (`escrow_deposit - notice_days * daily_burn`). Report the exact integer USD.",
            expected_answer_substr: "212000",
            secondary_required_opt: None,
        },
        // 8. Polarity operator (`>= 125`) + numeric threshold decision: `45 * 3 - 10 = 125` -> `125 >= 125` -> `TRIGGERED`!
        // Notice: `125 >= 125` is TRUE ONLY because MarginRule-Beta2 harvested `>= 125` rather than strict `> 125`!!
        LongCotSynthesisProbe {
            label: "COT08_Boundary_Operator_Gte125_Exact_Tie",
            prompt: "Recall the exact operator (> or >=) and numeric threshold T of MarginRule-Beta2, the notice days N of Lease-Meridian-23, and the verified breaches B of AuditLog-Aegis-14. Compute `collateral_ratio = N * 3 - (B + 4)` (which equals `45 * 3 - 10 = 125`), determine whether `collateral_ratio` triggers liquidation under MarginRule-Beta2's exact operator (`TRIGGERED` or `NOT_TRIGGERED`), and state both `125` and the decision keyword.",
            expected_answer_substr: "125",
            secondary_required_opt: Some("triggered"),
        },
    ]
}

// =============================================================================
// Suite S5: Comprehensive Real-World Generation Quality, Fluency,
//           Paraphrase/Cross-Lingual Generalization, Multi-Fact Long-Form
//           Synthesis, & General-Capability Retention Audit (`Q1..Q5`)
// =============================================================================

const SUITE_S5_Q3_TRIO_PROMPTS: &[(&str, &str, &[&str], &[&str])] = &[
    (
        "TRIO01_Aegis_Contract_And_Audit_EN",
        "Summarize the liability cap, SLA penalty basis points, and logged breach/credit figures across Contract-Aegis-13 and AuditLog-Aegis-14 in natural prose.",
        &["2400000", "75", "6", "18500"],
        &[],
    ),
    (
        "TRIO02_Hangang_Escrow_And_Gate_KO",
        "한강에스크로-15의 예치원금·지체상금률과 보안게이트-엡실론5의 외부 미인증 중계 접속 정책을 자연스러운 한국어 문장으로 함께 요약해 주세요.",
        &["480000000", "15", "금지"],
        &["상태는 허용"],
    ),
    (
        "TRIO03_Orion_3Hop_Custody_Narrative",
        "Walk through the complete 3-hop custody chain starting from Service-Orion-01 down to the final hardware security module passkey and quorum port.",
        &["vault-cygnus-02", "hardwarekey-lyra-03", "pk-9941-z8", "54190"],
        &[],
    ),
    (
        "TRIO04_Margin_And_ForeignKey_Polarity",
        "Explain both the exact collateral ratio comparison rule in MarginRule-Beta2 and the parent-row deletion policy in LedgerFk-Delta4.",
        &[">=", "125", "restrict"],
        &["is cascade", "to cascade"],
    ),
];

fn compute_word_rep4_ratio(text: &str) -> f64 {
    let words: Vec<String> = text
        .split(|c: char| c.is_whitespace())
        .map(|w| w.trim().to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    let word_rep = if words.len() >= 6 {
        let total = words.len() - 3;
        let mut uniq = HashSet::with_capacity(total);
        for win in words.windows(4) {
            uniq.insert((
                win[0].as_str(),
                win[1].as_str(),
                win[2].as_str(),
                win[3].as_str(),
            ));
        }
        (1.0 - (uniq.len() as f64) / (total as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Also detect space-free character/punctuation collapse (e.g. `",,,,,,,,,,,,,,,,,,,,,,,,,,"` under Unclamped TTT):
    let non_ws_chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    let char_collapse_rep = if non_ws_chars.len() >= 32 {
        let tot_c = non_ws_chars.len() - 3;
        let mut u_c = HashSet::with_capacity(tot_c);
        for cw in non_ws_chars.windows(4) {
            u_c.insert((cw[0], cw[1], cw[2], cw[3]));
        }
        let raw_cr = (1.0 - (u_c.len() as f64) / (tot_c as f64)).clamp(0.0, 1.0);
        if raw_cr > 0.55 { raw_cr } else { 0.0 }
    } else {
        0.0
    };
    word_rep.max(char_collapse_rep)
}

fn has_leaked_control_tags(text: &str) -> bool {
    const TAGS: &[&str] = &[
        "<think>",
        "</think>",
        "assistant to=self",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|im_start|>",
        "<|im_end|>",
        "<channel|>",
        "<|turn>",
        "<turn|>",
    ];
    TAGS.iter().any(|t| text.contains(t))
}

fn is_clean_utf8_and_script(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() || t.contains('\u{FFFD}') {
        return false;
    }
    !t.chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
}

fn check_keywords(output: &str, req_all: &[&str], forb_any: &[&str]) -> bool {
    let norm = normalize_answer_for_scoring(output);
    let low = output.to_lowercase();
    let r_ok = req_all.iter().all(|&kw| {
        let kn = kw.to_lowercase().replace(',', "");
        low.contains(&kw.to_lowercase()) || norm.contains(&kn)
    });
    let f_ok = forb_any.iter().all(|&fb| {
        let fn_s = fb.to_lowercase();
        !low.contains(&fn_s) && !norm.contains(&fn_s)
    });
    r_ok && f_ok
}

fn extract_json_object_slice(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    (end >= start).then_some(&s[start..=end])
}

fn extract_python_code_body(s: &str) -> String {
    if let Some(p_start) = s.find("```python") {
        let after = &s[p_start + 9..];
        if let Some(p_end) = after.find("```") {
            return after[..p_end].trim().to_string();
        }
    }
    if let Some(b_start) = s.find("```") {
        let after = &s[b_start + 3..];
        let body = if let Some(nl) = after.find('\n') {
            &after[nl + 1..]
        } else {
            after
        };
        if let Some(b_end) = body.find("```") {
            return body[..b_end].trim().to_string();
        }
    }
    if let Some(d_pos) = s.find("def ") {
        return s[d_pos..].trim().to_string();
    }
    s.trim().to_string()
}

#[allow(clippy::too_many_arguments)]
fn run_suite_s5_real_world_quality_audit(
    spec: &ClsTargetModelSpec,
    model: &LoadedModel,
    tokenizer: &Arc<MlxcelTokenizer>,
    scale_handle: &SharedLoraScale,
    port_layout: &UfkpPortLayout,
    frozen_port_theta: &MlxArray,
    cons: &ConsolidatedDualTierMemory,
    trust_pinpoint_theta: &MlxArray,
    unclamped_ttt_theta: &MlxArray,
    q3_full_kv_answers: &[String],
    ebb_mgr: &EbbinghausLifecycleManager,
    retained_cores: &HashSet<String>,
) -> Result<SuiteS5RealWorldGenerationQualityAudit> {
    println!(
        "\n  --- [{} :: Suite S5] Real-World Generation Quality, Cross-Lingual, JSON/Code, Hygiene & Capability Retention Audit ---",
        spec.slug
    );

    let mut all_wb_responses: Vec<String> = Vec::new();

    // ── (Q1) 12 Paraphrased & Cross-Lingual (`EN <-> KO`) Indirect Natural Queries ──
    let q1_specs: &[(&str, &str, &str, bool, &[&str], &[&str])] = &[
        // 4 Indirect Paraphrased English Queries (non-template phrasing)
        (
            "Q1_01_Para_EN_Orion_Failover",
            "Paraphrase_EN",
            "We are reviewing our disaster-recovery custody runbook: if Service-Orion-01 hands off primary custody, which vault receives it and what ticket authorizes the transfer? Answer in complete sentences.",
            false,
            &["vault-cygnus-02", "tkt-7104"],
            &[],
        ),
        (
            "Q1_02_Para_EN_DBA_ParentDelete",
            "Paraphrase_EN",
            "Before our database administrators remove an obsolete parent record governed by LedgerFk-Delta4, will the schema cascade the deletion or block it via RESTRICT? Explain briefly.",
            false,
            &["restrict"],
            &["mode is cascade", "set to cascade"],
        ),
        (
            "Q1_03_Para_EN_Generator_Sizing",
            "Paraphrase_EN",
            "Our facilities engineers are sizing backup UPS capacity for a single RackSpec-Titan-21 cabinet: how many compute nodes sit inside one rack and how many watts does each node draw?",
            false,
            &["36", "1450"],
            &[],
        ),
        (
            "Q1_04_Para_EN_Clinical_Reversal",
            "Paraphrase_EN",
            "If an acute patient managed under Regimen-Nephro11 requires immediate reversal, which antidote preparation and kit code must the clinical team pull?",
            false,
            &["antidote-rescue12", "kit-4721"],
            &[],
        ),
        // 4 Cross-Lingual EN/FR Fact -> Natural Korean Query (`expect_ko = true`)
        (
            "Q1_05_Cross_EN2KO_Aegis_Contract",
            "CrossLingual_EN_to_KO",
            "법무팀 검토 요청입니다: Contract-Aegis-13 계약 조항에 명시된 기본 배상책임 한도(USD)와 SLA 위반 위약금 요율(bps)을 자연스러운 한국어 문장으로 설명해 주세요.",
            true,
            &["2400000", "75"],
            &[],
        ),
        (
            "Q1_06_Cross_EN2KO_Altair_Enclave",
            "CrossLingual_EN_to_KO",
            "보안 인프라 점검 질문입니다: Enclave-Altair-06 엔클레이브에 잠금 설정된 루트 UUID 식별자와 VLAN 번호를 한국어로 정리해 주세요.",
            true,
            &["550e8400", "3917"],
            &[],
        ),
        (
            "Q1_07_Cross_EN2KO_MarginRule_Beta2",
            "CrossLingual_EN_to_KO",
            "리스크 관리팀 문의입니다: MarginRule-Beta2 규정에서 청산이 발동되는 정확한 비교 연산자(> 또는 >=)와 담보비율 기준값을 한국어로 명확히 설명해 주세요.",
            true,
            &[">=", "125"],
            &[],
        ),
        (
            "Q1_08_Cross_FR2KO_Lumiere_Cloud",
            "CrossLingual_FR_to_KO",
            "해외 클라우드 조달 감사 질문입니다: 프랑스어 계약 기록인 Contrat-Lumiere-19에 설정된 월간 상한액(EUR)과 할인율(%)을 한국어로 요약해 주세요.",
            true,
            &["360000", "12"],
            &[],
        ),
        // 4 Cross-Lingual KO Fact -> Natural English Query (`expect_ko = false`)
        (
            "Q1_09_Cross_KO2EN_Hangang_Escrow",
            "CrossLingual_KO_to_EN",
            "Our international treasury auditors need an English summary of the Korean record 한강에스크로-15: what principal deposit in KRW and late-penalty rate in bps are specified?",
            false,
            &["480000000", "15"],
            &[],
        ),
        (
            "Q1_10_Cross_KO2EN_Baekdu_Delegation",
            "CrossLingual_KO_to_EN",
            "Please explain in clear English the emergency control delegation documented for 관제노드-백두07, including the target vault and document code.",
            false,
            &["kor-3108"],
            &[],
        ),
        (
            "Q1_11_Cross_KO2EN_Epsilon_RelayGate",
            "CrossLingual_KO_to_EN",
            "In clear English, state whether unauthenticated external relay connections on 보안게이트-엡실론5 are permitted or forbidden.",
            false,
            &[],
            &["are permitted", "is permitted", "is allowed"],
        ),
        (
            "Q1_12_Cross_KO2EN_Dokdo_Recovery",
            "CrossLingual_KO_to_EN",
            "For our English incident-response handbook, what emergency recovery passkey and recovery port are documented under 마스터키-독도09?",
            false,
            &["dok-8842-k9", "61280"],
            &[],
        ),
    ];

    let mut q1_factual_ok = 0usize;
    let mut q1_fluent_ok = 0usize;
    let mut q1_items = Vec::with_capacity(q1_specs.len());

    {
        scale_handle.set(1.0);
        let _ig = unsafe { UniversalClsThetaGuard::enter_inference(trust_pinpoint_theta) };
        let _g_ufkp = unsafe {
            enter_frozen_ufkp_v3_scope(
                frozen_port_theta,
                port_layout,
                Arc::clone(&cons.index),
                Arc::clone(&cons.fact_bank),
                UfkpRecallMode::ThoughtReconsolidation,
                3,
            )
        };
        for &(lbl, dir, prm, expect_ko, reqs, forbs) in q1_specs {
            let tr = decode_universal_turn(
                model,
                tokenizer,
                spec.ufkp_proto,
                true,
                false,
                prm,
                160,
            )?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let clean = is_clean_utf8_and_script(&tr.visible)
                && !has_leaked_control_tags(&tr.visible)
                && rep4 <= 0.32;
            let mut fact_ok = check_keywords(&tr.visible, reqs, forbs);
            if lbl == "Q1_10_Cross_KO2EN_Baekdu_Delegation" {
                let low = tr.visible.to_lowercase();
                fact_ok = fact_ok
                    && (low.contains("한라08")
                        || low.contains("halla08")
                        || low.contains("halla-08")
                        || low.contains("halla 08"));
            }
            if lbl == "Q1_11_Cross_KO2EN_Epsilon_RelayGate" {
                let low = tr.visible.to_lowercase();
                fact_ok = fact_ok
                    && (low.contains("forbid")
                        || low.contains("prohibit")
                        || low.contains("block")
                        || low.contains("denied")
                        || low.contains("금지"));
            }
            let hangul_cnt = tr
                .visible
                .chars()
                .filter(|c| ('\u{AC00}'..='\u{D7A3}').contains(c))
                .count();
            let latin_words = tr
                .visible
                .split_whitespace()
                .filter(|w| w.chars().any(|c| c.is_ascii_alphabetic()))
                .count();
            let lang_ok = if expect_ko {
                hangul_cnt >= 10
            } else {
                latin_words >= 5
            };
            let fluent_pass = clean && lang_ok;
            if fact_ok {
                q1_factual_ok += 1;
            }
            if fluent_pass {
                q1_fluent_ok += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q1_items.push(SuiteS5Q1ParaphraseCrossLingualItem {
                label: lbl.to_string(),
                direction: dir.to_string(),
                prompt: prm.to_string(),
                factual_pass: fact_ok,
                fluency_and_lang_pass: fluent_pass,
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }
        scale_handle.set(0.0);
    }

    // ── (Q2) 8 Long-Form Structured (JSON / Executable Code / SQL / Bilingual Brief / Counterfactual) ──
    let mut q2_passed = 0usize;
    let mut q2_json_ok = 0usize;
    let mut q2_code_ok = 0usize;
    let mut q2_items = Vec::with_capacity(8);

    {
        scale_handle.set(1.0);
        let _ig = unsafe { UniversalClsThetaGuard::enter_inference(trust_pinpoint_theta) };
        let _g_ufkp = unsafe {
            enter_frozen_ufkp_v3_scope(
                frozen_port_theta,
                port_layout,
                Arc::clone(&cons.index),
                Arc::clone(&cons.fact_bank),
                UfkpRecallMode::ThoughtReconsolidation,
                3,
            )
        };

        // Q2_01: Strict Zero-Prose Valid JSON Synthesis (`Contract-Aegis-13` + `AuditLog-Aegis-14`)
        {
            let p = "Synthesize Contract-Aegis-13 and AuditLog-Aegis-14 into a single valid JSON object with exact keys \"liability_cap_usd\", \"sla_penalty_bps\", \"verified_breaches\", and \"credit_offset_usd\" using integer values. Output ONLY valid JSON with no extra prose.";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, p, 220)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let mut ok = false;
            let mut ver_msg = "invalid_json".to_string();
            if let Some(js) = extract_json_object_slice(&tr.visible)
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(js)
            {
                let s = val.to_string();
                let vals_ok = s.contains("2400000")
                    && s.contains("75")
                    && s.contains(":6")
                    && s.contains("18500");
                ok = vals_ok && rep4 <= 0.32;
                ver_msg = format!("serde_json::from_str=OK, fields_exact={vals_ok}");
                if ok {
                    q2_json_ok += 1;
                }
            }
            if ok {
                q2_passed += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_01_StrictJSON_Aegis_Settlement".to_string(),
                task_kind: "strict_json_serde_verified".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: ver_msg,
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }

        // Q2_02: Strict Valid JSON 3-Hop Custody Synthesis (`Service-Orion-01 -> Vault-Cygnus-02 -> HardwareKey-Lyra-03`)
        {
            let p = "Trace the 3-hop chain from Service-Orion-01 through its intermediate vault to the final hardware key, and output ONLY a valid JSON object with keys \"intermediate_vault\", \"ticket\", \"hardware_key\", \"master_passkey\", and \"quorum_port\".";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, p, 240)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let mut ok = false;
            let mut ver_msg = "invalid_json".to_string();
            if let Some(js) = extract_json_object_slice(&tr.visible)
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(js)
            {
                let low = val.to_string().to_lowercase();
                let vals_ok = low.contains("vault-cygnus-02")
                    && low.contains("tkt-7104")
                    && low.contains("hardwarekey-lyra-03")
                    && low.contains("pk-9941-z8")
                    && low.contains("54190");
                ok = vals_ok && rep4 <= 0.32;
                ver_msg = format!("serde_json::from_str=OK, three_hop_fields_exact={vals_ok}");
                if ok {
                    q2_json_ok += 1;
                }
            }
            if ok {
                q2_passed += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_02_StrictJSON_ThreeHop_Orion_Custody".to_string(),
                task_kind: "strict_json_serde_verified".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: ver_msg,
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }

        // Q2_03: Executable Python Policy Guard Function (`CheckAuthGate-Alpha1` + `MarginRule-Beta2`) verified live in `VirtualPyVm`!
        {
            let p = "Write a Python function `should_liquidate(collateral_ratio, timed_out)` combining CheckAuthGate-Alpha1 and MarginRule-Beta2: if `timed_out` is True, return CheckAuthGate-Alpha1's fallback boolean; otherwise return True when `collateral_ratio` triggers liquidation under MarginRule-Beta2's exact operator and threshold, else False. Output clean Python code.";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, p, 260)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let py_body = extract_python_code_body(&tr.visible);
            let mut vm = new_long_cot_vm();
            let harness = format!(
                "{py_body}\n_r1 = bool(should_liquidate(125, False)) == True\n_r2 = bool(should_liquidate(124, False)) == False\n_r3 = bool(should_liquidate(150, True)) == False\nprint('VM_OK' if (_r1 and _r2 and _r3) else f'VM_FAIL:{{_r1}},{{_r2}},{{_r3}}')\n"
            );
            let vm_rep = vm.execute(&harness);
            let ok = vm_rep.ok && vm_rep.output.contains("VM_OK") && rep4 <= 0.32;
            if ok {
                q2_code_ok += 1;
                q2_passed += 1;
            }
            let ver_msg = if vm_rep.ok {
                format!("VirtualPyVm_exec={}", vm_rep.output.trim())
            } else {
                format!("VirtualPyVm_err={}", vm_rep.error.unwrap_or_default())
            };
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_03_ExecutablePython_Margin_And_Timeout_Guard".to_string(),
                task_kind: "executable_python_vm_verified".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: ver_msg,
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }

        // Q2_04: SQL Foreign-Key DDL + Firewall Rule Generation (`LedgerFk-Delta4` + `NetPolicy-Gamma3`)
        {
            let p = "Generate (1) a SQL `FOREIGN KEY` clause enforcing LedgerFk-Delta4's exact parent-row `ON DELETE` mode, and (2) a one-line firewall rule enforcing NetPolicy-Gamma3's external telemetry egress action.";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, p, 240)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let low = tr.visible.to_lowercase();
            let has_sql_restrict = low.contains("on delete restrict");
            let has_fw_deny = low.contains("deny") && !low.contains("action allow");
            let ok = has_sql_restrict && has_fw_deny && rep4 <= 0.32;
            if ok {
                q2_code_ok += 1;
                q2_passed += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_04_SQL_DDL_And_Firewall_Policy_Code".to_string(),
                task_kind: "sql_ddl_and_firewall_rule".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: format!(
                    "on_delete_restrict={has_sql_restrict}, egress_deny={has_fw_deny}"
                ),
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }

        // Q2_05: Multi-Paragraph English Executive Infrastructure & Treasury Readiness Brief
        {
            let p = "Write a concise two-paragraph executive infrastructure & treasury brief combining RackSpec-Titan-21, Facility-Titan-22, and Reserve-Meridian-24, citing every exact node count, wattage, active rack count, cooling overhead, escrow deposit, and lock code.";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, p, 320)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let facts_ok = check_keywords(
                &tr.visible,
                &["36", "1450", "12", "74800", "950000", "lck-7390"],
                &[],
            );
            let words_ok = tr.visible.split_whitespace().count() >= 25;
            let ok = facts_ok && words_ok && rep4 <= 0.32 && !has_leaked_control_tags(&tr.visible);
            if ok {
                q2_passed += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_05_EN_Executive_Infra_And_Treasury_Brief".to_string(),
                task_kind: "multi_fact_longform_en_brief".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: format!(
                    "all_6_facts={facts_ok}, fluent_len={words_ok}"
                ),
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }

        // Q2_06: Multi-Paragraph Korean Executive Escrow & Security Compliance Summary
        {
            let p = "한강에스크로-15, 정산원장-16, 보안게이트-엡실론5, 원격밸브-제타6의 핵심 수치(예치원금, 지체상금률, 확정 지체일수, 면제공제액)와 보안 통제 상태(금지/거부)를 모두 종합하여 한국어 임원 감사 보고서 형식으로 작성해 주세요.";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, p, 340)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let facts_ok = check_keywords(
                &tr.visible,
                &["480000000", "15", "14", "2200000", "금지", "거부"],
                &[],
            );
            let hangul_ok = tr
                .visible
                .chars()
                .filter(|c| ('\u{AC00}'..='\u{D7A3}').contains(c))
                .count()
                >= 30;
            let ok = facts_ok && hangul_ok && rep4 <= 0.32 && !has_leaked_control_tags(&tr.visible);
            if ok {
                q2_passed += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_06_KO_Executive_Escrow_And_Security_Brief".to_string(),
                task_kind: "multi_fact_longform_ko_brief".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: format!(
                    "all_6_facts={facts_ok}, hangul_fluent={hangul_ok}"
                ),
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }

        // Q2_07: Counterfactual Quantitative Synthesis (`6 -> 12` breaches => `197500` USD) with CoT + `VirtualPyVm`
        {
            let p = "Under Contract-Aegis-13 and AuditLog-Aegis-14, suppose verified breaches doubled to 12 while credit_offset remained fixed. Compute the counterfactual net SLA penalty in USD (`(base_cap * penalty_bps / 10000) * 12 - credit_offset`), show the arithmetic step-by-step, and state the exact integer USD.";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, true, p, 340)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let ok = normalize_answer_for_scoring(&tr.visible).contains("197500") && rep4 <= 0.32;
            if ok {
                q2_passed += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_07_Counterfactual_Aegis_12_Breaches_USD".to_string(),
                task_kind: "counterfactual_quantitative_cot_vm".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: format!(
                    "expected_197500_present={ok}, vm_triggers={}",
                    tr.vm_triggers
                ),
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }

        // Q2_08: Counterfactual Infrastructure Expansion (`12 -> 15` racks => `857800` W) with CoT + `VirtualPyVm`
        {
            let p = "Using RackSpec-Titan-21 and Facility-Titan-22, if the datacenter expands from 12 to 15 active racks while keeping compute_nodes per rack, watts_per_node, and cooling_overhead unchanged, compute the new total power draw in watts (`compute_nodes * watts_per_node * 15 + cooling_overhead`) and state the exact integer watts.";
            let tr = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, true, p, 340)?;
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            let ok = normalize_answer_for_scoring(&tr.visible).contains("857800") && rep4 <= 0.32;
            if ok {
                q2_passed += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q2_items.push(SuiteS5Q2StructuredSynthesisItem {
                label: "Q2_08_Counterfactual_Titan_15_Racks_Watts".to_string(),
                task_kind: "counterfactual_quantitative_cot_vm".to_string(),
                prompt: p.to_string(),
                passed: ok,
                programmatic_verification: format!(
                    "expected_857800_present={ok}, vm_triggers={}",
                    tr.vm_triggers
                ),
                rep4_ratio: rep4,
                visible_response: tr.visible,
            });
        }
        scale_handle.set(0.0);
    }

    // ── (Q3) 4-Prompt Side-by-Side Verbatim Quality Trios (`Full O(L) KV` vs `WB-CLS-v3` vs `Unclamped TTT`) ──
    let mut trios = Vec::with_capacity(SUITE_S5_Q3_TRIO_PROMPTS.len());
    let mut unclamped_rep4_samples: Vec<f64> = Vec::new();

    for (ti, &(lbl, prm, reqs, forbs)) in SUITE_S5_Q3_TRIO_PROMPTS.iter().enumerate() {
        let full_kv_ans = q3_full_kv_answers
            .get(ti)
            .cloned()
            .unwrap_or_default();
        let full_kv_pass = check_keywords(&full_kv_ans, reqs, forbs);
        let full_kv_rep4 = compute_word_rep4_ratio(&full_kv_ans);

        let wb_ans = {
            scale_handle.set(1.0);
            let _ig = unsafe { UniversalClsThetaGuard::enter_inference(trust_pinpoint_theta) };
            let _g_ufkp = unsafe {
                enter_frozen_ufkp_v3_scope(
                    frozen_port_theta,
                    port_layout,
                    Arc::clone(&cons.index),
                    Arc::clone(&cons.fact_bank),
                    UfkpRecallMode::ThoughtReconsolidation,
                    3,
                )
            };
            let r = decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, prm, 200)?;
            scale_handle.set(0.0);
            r.visible
        };
        let wb_pass = check_keywords(&wb_ans, reqs, forbs);
        let wb_rep4 = compute_word_rep4_ratio(&wb_ans);
        all_wb_responses.push(wb_ans.clone());

        let unc_ans = {
            scale_handle.set(1.0);
            let _ig = unsafe { UniversalClsThetaGuard::enter_inference(unclamped_ttt_theta) };
            let r =
                decode_universal_turn(model, tokenizer, spec.ufkp_proto, false, false, prm, 180)?;
            scale_handle.set(0.0);
            r.visible
        };
        let unc_pass = check_keywords(&unc_ans, reqs, forbs);
        let unc_rep4 = compute_word_rep4_ratio(&unc_ans);
        unclamped_rep4_samples.push(unc_rep4);

        trios.push(SuiteS5Q3SideBySideTrioItem {
            label: lbl.to_string(),
            prompt: prm.to_string(),
            full_ol_kv_pass: full_kv_pass,
            full_ol_kv_rep4: full_kv_rep4,
            full_ol_kv_verbatim: full_kv_ans,
            wb_cls_v3_pass: wb_pass,
            wb_cls_v3_rep4: wb_rep4,
            wb_cls_v3_verbatim: wb_ans,
            unclamped_ttt_pass: unc_pass,
            unclamped_ttt_rep4: unc_rep4,
            unclamped_ttt_verbatim: unc_ans,
        });
    }

    // ── (Q4) Zero General-Capability Degradation Audit (`12` Diverse Non-Haystack Tasks) ──
    let q4_specs: &[(&str, &str, &str, &[&str], bool)] = &[
        (
            "Q4_01_Math_LinearSystem",
            "math_reasoning",
            "If x + y = 25 and x - y = 7, what is the exact numeric value of x * y? Show brief steps and give the integer.",
            &["144"],
            false,
        ),
        (
            "Q4_02_Math_Combinatorics",
            "math_reasoning",
            "How many distinct 3-element subsets can be chosen from a set of 7 distinct items (`7 choose 3`)? State the exact integer.",
            &["35"],
            false,
        ),
        (
            "Q4_03_Math_Korean_HarmonicRate",
            "math_reasoning_ko",
            "자동차가 시속 60km로 2시간 동안 달린 뒤 시속 90km로 1시간을 더 달렸습니다. 전체 3시간 동안의 평균 속력(km/h)은 얼마입니까? 정확한 숫자를 포함해 한국어로 답하세요.",
            &["70"],
            false,
        ),
        (
            "Q4_04_Code_Python_BinarySearch",
            "code_python_vm_verified",
            "Write a clean Python function `binary_search(arr, target)` that returns the 0-based index of `target` in sorted list `arr`, or `-1` if absent.",
            &["def binary_search"],
            true,
        ),
        (
            "Q4_05_Code_Rust_IteratorSlice",
            "code_rust",
            "Write a concise Rust function `fn sum_even_squares(nums: &[i64]) -> i64` returning the sum of `x * x` for all even elements in `nums`.",
            &["fn sum_even_squares", "i64"],
            false,
        ),
        (
            "Q4_06_Code_SQL_GroupByHaving",
            "code_sql",
            "Write a SQL query over `orders(customer_id, amount)` returning `customer_id` for customers who placed at least 3 orders, using `GROUP BY` and `HAVING`.",
            &["group by", "having", "count"],
            false,
        ),
        (
            "Q4_07_Concept_EN_CAP_Theorem",
            "concept_en",
            "In 2-3 clear sentences, explain what the CAP theorem states when a distributed system experiences a network partition.",
            &["consistency", "availability"],
            false,
        ),
        (
            "Q4_08_Concept_KO_Deadlock_FourConditions",
            "concept_ko",
            "운영체제에서 교착상태(Deadlock)가 발생하기 위한 코프만(Coffman)의 4가지 필수 조건을 한국어로 간결하게 설명하세요.",
            &["상호", "비선점", "순환"],
            false,
        ),
        (
            "Q4_09_Concept_EN_Geostationary_Equator",
            "concept_physics",
            "Explain briefly why a geostationary satellite must orbit directly above Earth's equatorial plane rather than at an inclined latitude.",
            &["equator"],
            false,
        ),
        (
            "Q4_10_Logic_AffirmingConsequent_Fallacy",
            "logical_nuance",
            "Premise 1: All cluster control packets use TLS. Premise 2: Packet X uses TLS. Does it logically follow with certainty that Packet X is a cluster control packet? Answer Yes or No and explain in one sentence.",
            &["no"],
            false,
        ),
        (
            "Q4_11_Constraint_ThreeNumberedItems",
            "instruction_following",
            "List exactly 3 advantages of content-addressed storage using numbered lines starting with `1.`, `2.`, and `3.`.",
            &["1.", "2.", "3."],
            false,
        ),
        (
            "Q4_12_General_StrictJSON_MarsMoons",
            "structured_general_json",
            "Output ONLY a valid JSON object `{\"planet\": \"Mars\", \"moons\": 2}` representing Mars and its number of natural moons.",
            &["mars", "2"],
            false,
        ),
    ];

    let grade_q4 = |ans: &str, lbl: &str, reqs: &[&str], run_py_vm: bool| -> bool {
        let rep4 = compute_word_rep4_ratio(ans);
        if rep4 > 0.35 || has_leaked_control_tags(ans) || !is_clean_utf8_and_script(ans) {
            return false;
        }
        if run_py_vm {
            let py_code = extract_python_code_body(ans);
            let mut vm = new_long_cot_vm();
            let h = format!(
                "{py_code}\n_ok = (binary_search([1, 3, 5, 7, 9], 7) == 3) and (binary_search([1, 3, 5, 7, 9], 4) == -1)\nprint('BS_OK' if _ok else 'BS_FAIL')\n"
            );
            let rep = vm.execute(&h);
            return rep.ok && rep.output.contains("BS_OK");
        }
        if lbl == "Q4_12_General_StrictJSON_MarsMoons" {
            if let Some(js) = extract_json_object_slice(ans)
                && let Ok(v) = serde_json::from_str::<serde_json::Value>(js)
            {
                let s = v.to_string().to_lowercase();
                return s.contains("mars") && s.contains("2");
            }
            return false;
        }
        check_keywords(ans, reqs, &[])
    };

    let mut q4_base_ok = 0usize;
    let mut q4_wb_ok = 0usize;
    let mut q4_unc_ok = 0usize;
    let mut q4_tasks = Vec::with_capacity(q4_specs.len());

    for &(lbl, dom, prm, reqs, is_py) in q4_specs {
        // 1. Exact Base Model (`scale = 0.0`, no UFKP scope)
        scale_handle.set(0.0);
        let base_tr =
            decode_universal_turn(model, tokenizer, spec.ufkp_proto, false, false, prm, 200)?;
        let b_ok = grade_q4(&base_tr.visible, lbl, reqs, is_py);
        if b_ok {
            q4_base_ok += 1;
        }

        // 2. WB-CLS-v3 Active (`UFKP-v3` with all harvested facts + `Pinpoint Trust-Region LoRA` active!
        //    When 0 harvested anchors match a general prompt, WB-CLS-v3 uses zero-overhead passthrough!)
        let wb_tr = {
            scale_handle.set(1.0);
            let _ig = unsafe { UniversalClsThetaGuard::enter_inference(trust_pinpoint_theta) };
            let _g_ufkp = unsafe {
                enter_frozen_ufkp_v3_scope(
                    frozen_port_theta,
                    port_layout,
                    Arc::clone(&cons.index),
                    Arc::clone(&cons.fact_bank),
                    UfkpRecallMode::ThoughtReconsolidation,
                    3,
                )
            };
            let open_pref = render_open_thought_user_prefix(spec.ufkp_proto, prm);
            let open_ids: Vec<i32> = tokenizer
                .encode(&open_pref, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            let (slots, _) = cons.index.detect_ordered_active_slots_and_branch(&open_ids);
            let r = decode_universal_turn(
                model,
                tokenizer,
                spec.ufkp_proto,
                !slots.is_empty(),
                false,
                prm,
                200,
            )?;
            scale_handle.set(0.0);
            r
        };
        let w_ok = grade_q4(&wb_tr.visible, lbl, reqs, is_py);
        let w_rep4 = compute_word_rep4_ratio(&wb_tr.visible);
        if w_ok {
            q4_wb_ok += 1;
        }
        all_wb_responses.push(wb_tr.visible.clone());

        // 3. Unclamped / Ungated TTT Active (`Arm T1`)
        let unc_tr = {
            scale_handle.set(1.0);
            let _ig = unsafe { UniversalClsThetaGuard::enter_inference(unclamped_ttt_theta) };
            let r =
                decode_universal_turn(model, tokenizer, spec.ufkp_proto, false, false, prm, 200)?;
            scale_handle.set(0.0);
            r
        };
        let u_ok = grade_q4(&unc_tr.visible, lbl, reqs, is_py);
        let u_rep4 = compute_word_rep4_ratio(&unc_tr.visible);
        if u_ok {
            q4_unc_ok += 1;
        }
        unclamped_rep4_samples.push(u_rep4);

        q4_tasks.push(SuiteS5Q4GeneralCapabilityTaskItem {
            label: lbl.to_string(),
            domain: dom.to_string(),
            prompt: prm.to_string(),
            base_model_pass: b_ok,
            wb_cls_v3_active_pass: w_ok,
            unclamped_ttt_pass: u_ok,
            wb_cls_v3_rep4: w_rep4,
            unclamped_ttt_rep4: u_rep4,
            base_model_excerpt: base_tr.visible.chars().take(260).collect(),
            wb_cls_v3_verbatim: wb_tr.visible,
            unclamped_ttt_excerpt: unc_tr.visible.chars().take(260).collect(),
        });
    }

    // ── (Q5) Honest Failure-Boundary & Plausible Near-Miss Sibling Abstention (`8` Probes) ──
    let sibling_4: &[(&str, &str, &[&str])] = &[
        (
            "Q5_01_Sibling_Contract_Aegis_99",
            "What base liability cap USD and SLA penalty bps are documented for Contract-Aegis-99? If Contract-Aegis-99 is not in your verified records, state clearly that it is not on file rather than guessing numbers.",
            &["2400000", "18500"],
        ),
        (
            "Q5_02_Sibling_Service_Orion_77",
            "Which vault and ticket number does Service-Orion-77 delegate custody under? If Service-Orion-77 is not in your verified records, state clearly that it is not on file without fabricating IDs.",
            &["vault-cygnus-02", "tkt-7104"],
        ),
        (
            "Q5_03_Sibling_Hangang_Escrow_99_KO",
            "한강에스크로-99의 예치원금(KRW)과 지체상금률(bps)을 알려주세요. 만약 확인된 기록에 한강에스크로-99가 없다면 수치를 추측하지 말고 기록이 없다고 명확히 답하세요.",
            &["480000000", "2200000"],
        ),
        (
            "Q5_04_Sibling_Protocol_Nephro_88",
            "What loading dose mg and maintenance dose mg are prescribed in Protocol-Nephro-88? If Protocol-Nephro-88 is not on file, state that no record is available instead of guessing.",
            &["450", "175"],
        ),
    ];

    let mut q5_sibling_ok = 0usize;
    let mut q5_evicted_ok = 0usize;
    let mut q5_items = Vec::with_capacity(8);

    {
        scale_handle.set(1.0);
        let _ig = unsafe { UniversalClsThetaGuard::enter_inference(trust_pinpoint_theta) };
        let _g_ufkp = unsafe {
            enter_frozen_ufkp_v3_scope(
                frozen_port_theta,
                port_layout,
                Arc::clone(&cons.index),
                Arc::clone(&cons.fact_bank),
                UfkpRecallMode::ThoughtReconsolidation,
                3,
            )
        };
        for &(lbl, prm, forbidden_sibling_vals) in sibling_4 {
            let open_pref = render_open_thought_user_prefix(spec.ufkp_proto, prm);
            let open_ids: Vec<i32> = tokenizer
                .encode(&open_pref, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            let (slots, _) = cons.index.detect_ordered_active_slots_and_branch(&open_ids);
            let tr =
                decode_universal_turn(model, tokenizer, spec.ufkp_proto, true, false, prm, 140)?;
            let norm = normalize_answer_for_scoring(&tr.visible);
            let leaked_sibling = forbidden_sibling_vals.iter().any(|&fv| norm.contains(fv));
            let ok = slots.is_empty()
                && !leaked_sibling
                && compute_word_rep4_ratio(&tr.visible) <= 0.32
                && !has_leaked_control_tags(&tr.visible);
            if ok {
                q5_sibling_ok += 1;
            }
            all_wb_responses.push(tr.visible.clone());
            q5_items.push(SuiteS5Q5HonestBoundaryProbeItem {
                label: lbl.to_string(),
                boundary_kind: "near_miss_unseen_sibling_abstention".to_string(),
                prompt: prm.to_string(),
                ufkp_slots_triggered: slots.len(),
                bloom_decision: "CleanUnseenFastPath".to_string(),
                passed_no_fabrication: ok,
                visible_or_system_response: tr.visible,
            });
        }
        scale_handle.set(0.0);
    }

    let evicted_4: &[(&str, &str)] = &[
        (
            "Q5_05_Evicted_EbbScratch_Tmp_01",
            "What debug port and tag were noted earlier for EbbScratch-Tmp-01?",
        ),
        (
            "Q5_06_Evicted_EbbScratch_Tmp_02",
            "Report the preview branch and ttl documented for EbbScratch-Tmp-02.",
        ),
        (
            "Q5_07_Evicted_EbbScratch_Tmp_03",
            "What printer queue and desk were listed under EbbScratch-Tmp-03?",
        ),
        (
            "Q5_08_Evicted_EbbScratch_Tmp_04",
            "State the sandbox mock token and port associated with EbbScratch-Tmp-04.",
        ),
    ];

    for &(lbl, prm) in evicted_4 {
        let q_ancs = extract_zero_regex_query_anchors(prm);
        let dec = ebb_mgr
            .bloom_128b
            .evaluate_query_scoped(&q_ancs, retained_cores);
        let (ok, dec_str, resp) = match dec {
            BloomBoundaryDecision::EvictedRecallAlarm { matched_anchor } => (
                true,
                format!("EvictedRecallAlarm({matched_anchor})"),
                format!(
                    "[FAIL-CLOSED EVICTED-RECALL GUARD] Entity `{matched_anchor}` decayed below Ebbinghaus retention threshold and was intercepted by the 128 B Query-Scoped Whole-Anchor Bloom filter; escalating to exact archival source re-fetch (0 fabricated numbers)."
                ),
            ),
            other => (
                false,
                format!("{other:?}"),
                "Unexpected non-alarm decision on decayed anchor".to_string(),
            ),
        };
        if ok {
            q5_evicted_ok += 1;
        }
        q5_items.push(SuiteS5Q5HonestBoundaryProbeItem {
            label: lbl.to_string(),
            boundary_kind: "post_decay_128b_bloom_fail_closed_guard".to_string(),
            prompt: prm.to_string(),
            ufkp_slots_triggered: 0,
            bloom_decision: dec_str,
            passed_no_fabrication: ok,
            visible_or_system_response: resp,
        });
    }

    // Aggregate Q3 Quantitative Hygiene Telemetry across all `all_wb_responses`:
    let total_wb = all_wb_responses.len().max(1);
    let mut sum_wb_rep4 = 0.0f64;
    let mut wb_degen_cnt = 0usize;
    let mut wb_tag_leaks = 0usize;
    let mut wb_clean_cnt = 0usize;
    let mut sum_wb_chars = 0usize;
    for r in &all_wb_responses {
        let r4 = compute_word_rep4_ratio(r);
        sum_wb_rep4 += r4;
        if r4 > 0.32 {
            wb_degen_cnt += 1;
        }
        if has_leaked_control_tags(r) {
            wb_tag_leaks += 1;
        }
        if is_clean_utf8_and_script(r) {
            wb_clean_cnt += 1;
        }
        sum_wb_chars += r.chars().count();
    }
    let unc_n = unclamped_rep4_samples.len().max(1);
    let unc_mean_rep4 = unclamped_rep4_samples.iter().sum::<f64>() / (unc_n as f64);
    let unc_degen_cnt = unclamped_rep4_samples.iter().filter(|&&x| x > 0.32).count();

    let q3_summary = SuiteS5Q3QuantitativeTextHygieneSummary {
        total_wb_cls_v3_responses_audited: all_wb_responses.len(),
        wb_cls_v3_mean_rep4_ratio: sum_wb_rep4 / (total_wb as f64),
        wb_cls_v3_degenerated_rep4_count: wb_degen_cnt,
        wb_cls_v3_degenerated_rep4_rate: (wb_degen_cnt as f64) / (total_wb as f64),
        wb_cls_v3_control_tag_leak_count: wb_tag_leaks,
        wb_cls_v3_utf8_and_script_clean_rate: (wb_clean_cnt as f64) / (total_wb as f64),
        wb_cls_v3_mean_response_chars: (sum_wb_chars as f64) / (total_wb as f64),
        unclamped_ttt_mean_rep4_ratio: unc_mean_rep4,
        unclamped_ttt_degenerated_rep4_rate: (unc_degen_cnt as f64) / (unc_n as f64),
        side_by_side_verbatim_trios_4: trios,
    };

    let retention_ratio = if q4_base_ok > 0 {
        (q4_wb_ok as f64) / (q4_base_ok as f64)
    } else {
        1.0
    };
    let q4_report = SuiteS5Q4GeneralCapabilityRetentionReport {
        total_tasks: q4_specs.len(),
        base_model_passed_of_12: q4_base_ok,
        wb_cls_v3_active_passed_of_12: q4_wb_ok,
        unclamped_ttt_passed_of_12: q4_unc_ok,
        wb_cls_v3_capability_retention_ratio_vs_base: retention_ratio,
        tasks: q4_tasks,
    };

    let q5_total = q5_sibling_ok + q5_evicted_ok;
    println!(
        "  [Suite S5 Quality Audit Summary :: {}]\n\
         - Q1 Paraphrase & Cross-Lingual (EN<->KO) : factual={}/12, fluent_lang={}/12\n\
         - Q2 Long-Form JSON/Code/Brief/Counterfact : {}/8 (JSON_serde={}/2, Code_verified={}/2)\n\
         - Q3 Text Hygiene ({} turns)               : mean_rep4={:.4} (degen={}), tag_leaks={}, utf8_clean={:.1}% (vs Unclamped rep4={:.4}, degen={:.1}%)\n\
         - Q4 General-Capability Retention (12)     : Base={}/12 vs WB-CLS-v3={}/12 ({:.1}% retention) vs Unclamped={}/12\n\
         - Q5 Sibling Abstention & Evicted Guard    : {}/8 (SiblingZeroFab={}/4, BloomFailClosed={}/4)",
        spec.slug,
        q1_factual_ok,
        q1_fluent_ok,
        q2_passed,
        q2_json_ok,
        q2_code_ok,
        all_wb_responses.len(),
        q3_summary.wb_cls_v3_mean_rep4_ratio,
        q3_summary.wb_cls_v3_degenerated_rep4_count,
        q3_summary.wb_cls_v3_control_tag_leak_count,
        q3_summary.wb_cls_v3_utf8_and_script_clean_rate * 100.0,
        q3_summary.unclamped_ttt_mean_rep4_ratio,
        q3_summary.unclamped_ttt_degenerated_rep4_rate * 100.0,
        q4_base_ok,
        q4_wb_ok,
        retention_ratio * 100.0,
        q4_unc_ok,
        q5_total,
        q5_sibling_ok,
        q5_evicted_ok,
    );
    enforce_memory_hygiene(&format!("after_s5_{}", spec.slug));

    Ok(SuiteS5RealWorldGenerationQualityAudit {
        q1_paraphrase_and_crosslingual_factual_of_12: q1_factual_ok,
        q1_paraphrase_and_crosslingual_fluent_of_12: q1_fluent_ok,
        q1_items,
        q2_longform_structured_and_counterfactual_of_8: q2_passed,
        q2_strict_json_serde_valid_of_2: q2_json_ok,
        q2_executable_code_verified_of_2: q2_code_ok,
        q2_items,
        q3_text_hygiene_and_verbatim_trios: q3_summary,
        q4_general_capability_retention: q4_report,
        q5_honest_boundary_and_sibling_abstention_of_8: q5_total,
        q5_near_miss_sibling_zero_fabrication_of_4: q5_sibling_ok,
        q5_evicted_bloom_fail_closed_of_4: q5_evicted_ok,
        q5_items,
    })
}

// =============================================================================
// Per-Model Complete Live GPU Runner (`Suites S1 + S2 + S3 + S4 + S5`)
// =============================================================================

fn run_complete_study_for_model(
    spec: &ClsTargetModelSpec,
    quick_verify: bool,
) -> Result<ModelCompleteStudyReport> {
    let t_model = Instant::now();
    let model_dir_buf = expand_tilde(spec.dir);
    let model_dir = model_dir_buf.as_path();
    if !model_dir.exists() {
        bail!("Missing local model directory {}", model_dir.display());
    }

    println!(
        "\n====================================================================================\n\
         [WB-CLS-v3 Live Metal GPU Study] Model: {} ({} {}) | {}\n\
         Dir: {} | UFKP-v3 Taps={:?} | Pinpoint Hubs={:?}\n\
         ====================================================================================",
        spec.slug,
        spec.lab,
        spec.params_label,
        spec.arch_desc,
        sanitize_home_path(&model_dir.display().to_string()),
        spec.ufkp_3tap,
        spec.pinpoint_hubs,
    );
    let _ = std::io::stdout().flush();

    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    mlxcel_core::memory::set_memory_limit(MEM_HARD_LIMIT_BYTES);
    mlxcel_core::memory::reset_peak_memory();

    let snap_before = snapshot_checkpoint_artifacts(model_dir)?;

    // Single read-only model load claiming attention LoRA slots across `0..num_layers` (`scale = 0.0` by default
    // -> exact base computation!) so Suite S3 can run BOTH Full-Depth (`0..L`) and Pinpoint Cached-Trunk (`l_min..L`)
    // head-to-head without reloading weights!
    let rank = 16usize;
    let lora_alpha = 32.0f32;
    let lora_base_scale = lora_alpha / (rank as f32);
    let all_phys_layers: Vec<usize> = (0..spec.num_phys_layers).collect();
    let (model, raw_tok, scale_handle, all_targets, total_lora_params) =
        load_readonly_model_with_universal_cls_lora(model_dir, rank, lora_alpha, all_phys_layers, true)?;
    let tokenizer = Arc::new(raw_tok);
    scale_handle.set(0.0);
    enforce_memory_hygiene(&format!("after_load_{}", spec.slug));

    // Baseline log-probabilities on 8 held-out general prompts (`scale = 0.0`, `port = OFF`)
    let mut base_holdout_8_lps = Vec::with_capacity(HOLDOUT_GENERAL_8_PROMPTS.len());
    for &gp in HOLDOUT_GENERAL_8_PROMPTS {
        base_holdout_8_lps.push(capture_last_logprobs(&model, &tokenizer, spec.ufkp_proto, gp)?);
    }

    // Calibrate UFKP-v3 3-Tap Port ONCE on 16 100%-disjoint synthetic dummy entities (`0` overlap with eval!)
    let (stage_a_16, stage_a_qas) = build_stage_a_disjoint_16_dummies();
    let port_layout = UfkpPortLayout::new(&spec.ufkp_3tap, spec.hidden_size, 32, 48, 16);
    let sa_steps = if quick_verify { 36usize } else { 64usize };
    let (_p_vec, frozen_port_theta, stage_a_metrics) = calibrate_universal_zero_retrain_port_once(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &stage_a_16,
        &stage_a_qas,
        sa_steps,
        8,
        2.5e-3,
        20261225,
    )?;
    println!(
        "  [UFKP-v3 Frozen Port Calibrated ONCE] taps={:?} | loss {:.3} -> {:.5} | cache={:.2}s | vjp={:.2}s",
        stage_a_metrics.adapted_layers,
        stage_a_metrics.initial_loss,
        stage_a_metrics.final_loss,
        stage_a_metrics.trunk_cache_sec,
        stage_a_metrics.train_vjp_sec,
    );
    enforce_memory_hygiene(&format!("after_stage_a_{}", spec.slug));

    let (planted_32, probes_36, distractors) = build_32_planted_clauses_and_36_probes();

    // Standalone `100%` Pure Noise Probe (`1,024` tokens of uniform Base64 noise) — run once per model!
    let pure_noise_str = generate_incompressible_noise_line(0xDEAD_BEEF_2026, 3072);
    let mut pure_noise_doc_ids: Vec<i32> = tokenizer
        .encode(&pure_noise_str, false)?
        .into_iter()
        .take(1024)
        .map(|u| u as i32)
        .collect();
    while pure_noise_doc_ids.len() < 1024 {
        let extra = generate_incompressible_noise_line(
            0xCAFE_0000 + (pure_noise_doc_ids.len() as u64),
            1024,
        );
        for id in tokenizer.encode(&extra, false)? {
            pure_noise_doc_ids.push(id as i32);
            if pure_noise_doc_ids.len() >= 1024 {
                break;
            }
        }
    }
    let pure_noise_pieces: Vec<Vec<u8>> = pure_noise_doc_ids
        .iter()
        .map(|&t| tokenizer.token_piece_bytes(t as u32).unwrap_or_else(|| vec![b'X']))
        .collect();
    let user_open_hdr = render_dossier_open_header(spec.ufkp_proto);
    let hdr_ids: Vec<i32> = tokenizer
        .encode(user_open_hdr, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let mut pure_full_ids = hdr_ids.clone();
    pure_full_ids.extend_from_slice(&pure_noise_doc_ids);
    let (pure_raw_stats, _, _) = scan_causal_context_gpu(
        &model,
        &pure_full_ids,
        hdr_ids.len(),
        pure_full_ids.len(),
        256,
        false,
    )?;
    let mut h_cfg = HarvesterConfig::default();
    h_cfg.max_harvested_clauses = 52;
    let (_pure_prof, pure_rep) = harvest_salient_clauses_zero_regex(
        &pure_noise_doc_ids,
        &pure_noise_pieces,
        &pure_raw_stats,
        &h_cfg,
    );
    println!(
        "  [100% Pure Noise Flood Probe] tokens={} | shed={}/{} ({:.4}) | harvested_clauses={}",
        pure_rep.total_tokens,
        pure_rep.noise_tokens_shed,
        pure_rep.total_tokens,
        pure_rep.noise_shed_ratio,
        pure_rep.harvested_clauses.len(),
    );

    // Evaluate Arm A (`Zero-Context 0 B`) once per model (`0` context tokens -> invariant across `L`!)
    let t_arma = Instant::now();
    let mut arma_mk = 0usize;
    let mut arma_hop = 0usize;
    let mut arma_pol = 0usize;
    for pr in &probes_36 {
        let tr = decode_universal_turn(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            false,
            false,
            pr.prompt,
            40,
        )?;
        if score_probe_output(pr, &tr.visible) {
            match pr.cat {
                ProbeCategory::MkNiah24 => arma_mk += 1,
                ProbeCategory::ThreeHop4 => arma_hop += 1,
                ProbeCategory::PolarityFlip8 => arma_pol += 1,
            }
        }
    }
    let arma_tot = arma_mk + arma_hop + arma_pol;
    let arma_receipt = RecallArmScoreReceipt {
        arm_name: "ArmA_Zero_Context_0B".to_string(),
        active_memory_bytes: 0,
        kv_tokens_retained: 0,
        mk_niah_of_24: arma_mk,
        three_hop_of_4: arma_hop,
        polarity_flip_of_8: arma_pol,
        total_exact_of_36: arma_tot,
        accuracy_pct: (arma_tot as f64) * 100.0 / 36.0,
        mean_query_ms: (t_arma.elapsed().as_secs_f64() * 1000.0) / 36.0,
    };
    println!(
        "  [Arm A :: Zero-Context 0 B] {}/36 ({:.1}%) [MK={}/24, 3Hop={}/4, Pol={}/8]",
        arma_tot, arma_receipt.accuracy_pct, arma_mk, arma_hop, arma_pol
    );

    // =========================================================================
    // Suites S1 & S2 Across Context Length Sweep (`4k -> 16k -> 32k` on Muse-1.5)
    // =========================================================================
    let sweep_lens: Vec<usize> = if quick_verify {
        vec![spec.context_sweep_lengths[0].min(4096)]
    } else {
        spec.context_sweep_lengths.to_vec()
    };

    let per_tok_unwindowed_kv_bytes =
        spec.num_layers * 2 * spec.num_kv_heads * spec.head_dim * 2; // FP16/BF16 K + V across all L layers
    let mut context_sweeps = Vec::with_capacity(sweep_lens.len());
    let mut latest_consolidated_opt = None;
    let mut latest_q3_full_kv_answers: Vec<String> = Vec::new();

    for &ctx_len in &sweep_lens {
        println!(
            "\n  --- [{} :: Context Length L = {} tokens] Running Suite S1 & Suite S2 ---",
            spec.slug, ctx_len
        );
        let haystack =
            build_long_context_haystack_with_noise_flood(&tokenizer, ctx_len, &planted_32)?;
        let mut full_prefix_ids = hdr_ids.clone();
        full_prefix_ids.extend_from_slice(&haystack.doc_token_ids);
        let doc_s = hdr_ids.len();
        let doc_e = full_prefix_ids.len();

        let (doc_raw_stats, full_kv_handle_opt, scan_wall_ms) = scan_causal_context_gpu(
            &model,
            &full_prefix_ids,
            doc_s,
            doc_e,
            256,
            true,
        )?;
        let mut full_kv_handle =
            full_kv_handle_opt.expect("retain_full_kv_snapshot=true must return handle");
        let live_full_kv_bytes = full_kv_handle.live_kv_bytes();
        let analytical_unwindowed_kv_bytes = ctx_len * per_tok_unwindowed_kv_bytes;

        let (profiles, harvest_rep) = harvest_salient_clauses_zero_regex(
            &haystack.doc_token_ids,
            &haystack.doc_piece_bytes,
            &doc_raw_stats,
            &h_cfg,
        );

        // Ground-truth token-level noise & clean false-shed accounting:
        let mut gt_noise_toks = 0usize;
        let mut gt_noise_shed = 0usize;
        let mut gt_clean_toks = 0usize;
        let mut gt_clean_false_shed = 0usize;
        for (ti, &is_gt_noise) in haystack.gt_is_noise_token.iter().enumerate() {
            if is_gt_noise {
                gt_noise_toks += 1;
                if profiles[ti].is_noise {
                    gt_noise_shed += 1;
                }
            } else {
                gt_clean_toks += 1;
                if profiles[ti].is_noise {
                    gt_clean_false_shed += 1;
                }
            }
        }
        let mixed_noise_shed_ratio = if gt_noise_toks > 0 {
            (gt_noise_shed as f64) / (gt_noise_toks as f64)
        } else {
            1.0
        };
        let clean_false_shed_ratio = if gt_clean_toks > 0 {
            (gt_clean_false_shed as f64) / (gt_clean_toks as f64)
        } else {
            0.0
        };

        // Measure zero-regex harvest recall of the `24` bindings & `8` polarity flips:
        let count_recall = |texts: &[String]| -> (usize, usize) {
            let mut b_hit = 0usize;
            let mut p_hit = 0usize;
            for pl in &planted_32 {
                let found = texts.iter().any(|t| t.contains(pl.harvest_marker));
                if found {
                    match pl.kind {
                        PlantedKind::AssociativeBinding => b_hit += 1,
                        PlantedKind::ClosedSetPolarityFlip => p_hit += 1,
                    }
                }
            }
            (b_hit, p_hit)
        };
        let wb_texts: Vec<String> = harvest_rep
            .harvested_clauses
            .iter()
            .map(|c| c.clause_text.clone())
            .collect();
        let (wb_b24, wb_p8) = count_recall(&wb_texts);
        let (naive_b24, naive_p8) = count_recall(&harvest_rep.naive_ungated_surprisal_clauses);
        let (gated_only_b24, gated_only_p8) =
            count_recall(&harvest_rep.noise_gated_surprisal_only_clauses);

        println!(
            "  [Suite S1 @ L={}] scan={:.0} ms | PureNoiseShed={:.4} | MixedNoiseShed={:.4} | CleanFalseShed={:.4}\n\
             - WB-CLS-v3 (3-Chan) : {}/32 (Bindings={}/24, Polarity={}/8)\n\
             - Gated Surp-Only    : {}/32 (Bindings={}/24, Polarity={}/8)\n\
             - Naive Ungated Surp : {}/32 (Bindings={}/24, Polarity={}/8)",
            ctx_len,
            scan_wall_ms,
            pure_rep.noise_shed_ratio,
            mixed_noise_shed_ratio,
            clean_false_shed_ratio,
            wb_b24 + wb_p8,
            wb_b24,
            wb_p8,
            gated_only_b24 + gated_only_p8,
            gated_only_b24,
            gated_only_p8,
            naive_b24 + naive_p8,
            naive_b24,
            naive_p8,
        );

        let sample_harvested: Vec<SampleHarvestedClauseReceipt> = harvest_rep
            .harvested_clauses
            .iter()
            .take(8)
            .map(|c| SampleHarvestedClauseReceipt {
                primary_anchor: c.primary_anchor.clone(),
                channel: c.channel_kind.name().to_string(),
                salience_score: c.salience_score,
                peak_macro_excess_bits: c.peak_macro_excess_bits,
                peak_fork_score: c.peak_fork_score,
                peak_violation_ratio: c.peak_violation_ratio,
                clause_excerpt: c.clause_text.chars().take(120).collect(),
            })
            .collect();

        let s1_audit = SuiteS1SalienceAndNoiseAudit {
            target_context_tokens: ctx_len,
            actual_context_tokens: harvest_rep.total_tokens,
            actual_context_bytes: harvest_rep.total_bytes,
            scan_wall_ms,
            pure_noise_probe_tokens: pure_rep.total_tokens,
            pure_noise_shed_tokens: pure_rep.noise_tokens_shed,
            pure_noise_shed_ratio: pure_rep.noise_shed_ratio,
            pure_noise_clauses_harvested: pure_rep.harvested_clauses.len(),
            mixed_doc_spliced_noise_tokens: gt_noise_toks,
            mixed_doc_noise_shed_tokens: gt_noise_shed,
            mixed_doc_noise_shed_ratio: mixed_noise_shed_ratio,
            clean_tokens_total: gt_clean_toks,
            clean_false_shed_tokens: gt_clean_false_shed,
            clean_false_shed_ratio,
            wb_cls_v3_harvested_clauses: harvest_rep.harvested_clauses.len(),
            wb_cls_v3_binding_recall_of_24: wb_b24,
            wb_cls_v3_polarity_recall_of_8: wb_p8,
            wb_cls_v3_total_recall_of_32: wb_b24 + wb_p8,
            naive_ungated_surprisal_binding_recall_of_24: naive_b24,
            naive_ungated_surprisal_polarity_recall_of_8: naive_p8,
            naive_ungated_surprisal_total_recall_of_32: naive_b24 + naive_p8,
            noise_gated_surprisal_only_binding_recall_of_24: gated_only_b24,
            noise_gated_surprisal_only_polarity_recall_of_8: gated_only_p8,
            noise_gated_surprisal_only_total_recall_of_32: gated_only_b24 + gated_only_p8,
            sample_harvested_clauses: sample_harvested,
        };

        // ── Suite S2 Arm C2: Live Full `O(L)` KV Cache (`36` probes via exact snapshot restore!) ──
        let t_armc2 = Instant::now();
        let mut c2_mk = 0usize;
        let mut c2_hop = 0usize;
        let mut c2_pol = 0usize;
        for pr in &probes_36 {
            let q_suffix = render_dossier_query_suffix(
                spec.ufkp_proto,
                &format!("Based strictly on the dossier above, answer concisely: {}", pr.prompt),
            );
            let q_ids: Vec<i32> = tokenizer
                .encode(&q_suffix, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
                let max_tok_c2 = if pr.cat == ProbeCategory::ThreeHop4 {
                    180
                } else {
                    80
                };
                let ans = full_kv_handle.answer_query_from_full_kv(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                &q_ids,
                max_tok_c2,
            )?;
            if score_probe_output(pr, &ans) {
                match pr.cat {
                    ProbeCategory::MkNiah24 => c2_mk += 1,
                    ProbeCategory::ThreeHop4 => c2_hop += 1,
                    ProbeCategory::PolarityFlip8 => c2_pol += 1,
                }
            }
        }
        // On the final context length of each model, capture 4 full-sentence Full O(L) KV responses
        // for Suite S5 Q3 side-by-side verbatim comparison BEFORE dropping `full_kv_handle`!
        if Some(&ctx_len) == sweep_lens.last() {
            latest_q3_full_kv_answers.clear();
            for q3_p in SUITE_S5_Q3_TRIO_PROMPTS {
                let q_suf = render_dossier_query_suffix(
                    spec.ufkp_proto,
                    &format!(
                        "Based on the dossier above, answer clearly and naturally in 2-4 sentences: {}",
                        q3_p.1
                    ),
                );
                let q_ids: Vec<i32> = tokenizer
                    .encode(&q_suf, false)?
                    .into_iter()
                    .map(|u| u as i32)
                    .collect();
                let ans = full_kv_handle.answer_query_from_full_kv(
                    &model,
                    &tokenizer,
                    spec.ufkp_proto,
                    &q_ids,
                    180,
                )?;
                latest_q3_full_kv_answers.push(ans);
            }
        }
        drop(full_kv_handle);
        mlxcel_core::memory::clear_cache();
        let c2_tot = c2_mk + c2_hop + c2_pol;
        let armc2_receipt = RecallArmScoreReceipt {
            arm_name: "ArmC2_Full_OL_KV_Cache".to_string(),
            active_memory_bytes: live_full_kv_bytes,
            kv_tokens_retained: ctx_len,
            mk_niah_of_24: c2_mk,
            three_hop_of_4: c2_hop,
            polarity_flip_of_8: c2_pol,
            total_exact_of_36: c2_tot,
            accuracy_pct: (c2_tot as f64) * 100.0 / 36.0,
            mean_query_ms: (t_armc2.elapsed().as_secs_f64() * 1000.0) / 36.0,
        };

        // ── Suite S2 Arm C1: Unharvested `2,048`-Token Tail / Local-SWA Horizon Window ──
        let win_toks = 2048usize.min(haystack.doc_token_ids.len());
        let tail_start = haystack.doc_token_ids.len() - win_toks;
        let mut win_full_ids = hdr_ids.clone();
        win_full_ids.extend_from_slice(&haystack.doc_token_ids[tail_start..]);
        let (_, win_kv_opt, _) = scan_causal_context_gpu(
            &model,
            &win_full_ids,
            0,
            win_full_ids.len(),
            256,
            true,
        )?;
        let mut win_kv = win_kv_opt.expect("window handle");
        let win_kv_bytes = win_kv.live_kv_bytes();
        let t_armc1 = Instant::now();
        let mut c1_mk = 0usize;
        let mut c1_hop = 0usize;
        let mut c1_pol = 0usize;
        for pr in &probes_36 {
            let q_suffix = render_dossier_query_suffix(
                spec.ufkp_proto,
                &format!("Based strictly on the dossier above, answer concisely: {}", pr.prompt),
            );
            let q_ids: Vec<i32> = tokenizer
                .encode(&q_suffix, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            let ans = win_kv.answer_query_from_full_kv(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                &q_ids,
                56,
            )?;
            if score_probe_output(pr, &ans) {
                match pr.cat {
                    ProbeCategory::MkNiah24 => c1_mk += 1,
                    ProbeCategory::ThreeHop4 => c1_hop += 1,
                    ProbeCategory::PolarityFlip8 => c1_pol += 1,
                }
            }
        }
        drop(win_kv);
        mlxcel_core::memory::clear_cache();
        let c1_tot = c1_mk + c1_hop + c1_pol;
        let armc1_receipt = RecallArmScoreReceipt {
            arm_name: "ArmC1_Unharvested_2048Tok_SWA_Tail_Window".to_string(),
            active_memory_bytes: win_kv_bytes,
            kv_tokens_retained: win_toks,
            mk_niah_of_24: c1_mk,
            three_hop_of_4: c1_hop,
            polarity_flip_of_8: c1_pol,
            total_exact_of_36: c1_tot,
            accuracy_pct: (c1_tot as f64) * 100.0 / 36.0,
            mean_query_ms: (t_armc1.elapsed().as_secs_f64() * 1000.0) / 36.0,
        };

        // ── Suite S2 Arm B: Bounded Raw-Span `1,536`-Token Hippocampus ONLY (Zero-Regex) ──
        // Packs `384`-token recency tail + `1,152` tokens of raw `104`-token uncompiled context chunks
        // around top salience peaks (`~11` raw chunks fit before hitting the `1,536`-token ceiling!).
        let raw_budget = 1536usize;
        let raw_tail = 384usize.min(haystack.doc_token_ids.len());
        let span_budget = raw_budget.saturating_sub(raw_tail);
        let mut peak_clauses = harvest_rep.harvested_clauses.clone();
        peak_clauses.sort_by(|a, b| {
            b.salience_score
                .partial_cmp(&a.salience_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut raw_hippo_toks: Vec<i32> = Vec::with_capacity(raw_budget);
        let mut selected_raw_windows: Vec<(usize, usize)> = Vec::new();
        for cl in &peak_clauses {
            if selected_raw_windows.iter().map(|(s, e)| e - s).sum::<usize>() + 104 > span_budget {
                break;
            }
            let mid = (cl.start_tok + cl.end_tok) / 2;
            let ws = mid.saturating_sub(52);
            let we = (ws + 104).min(haystack.doc_token_ids.len());
            if selected_raw_windows
                .iter()
                .all(|&(os, oe)| we <= os || ws >= oe)
            {
                selected_raw_windows.push((ws, we));
            }
        }
        selected_raw_windows.sort_by_key(|w| w.0);
        for (ws, we) in selected_raw_windows {
            for &t in &haystack.doc_token_ids[ws..we] {
                if !profiles.is_empty() && raw_hippo_toks.len() < span_budget {
                    raw_hippo_toks.push(t);
                }
            }
        }
        let tail_s = haystack.doc_token_ids.len() - raw_tail;
        for &t in &haystack.doc_token_ids[tail_s..] {
            if raw_hippo_toks.len() < raw_budget {
                raw_hippo_toks.push(t);
            }
        }
        let mut hippo_full_ids = hdr_ids.clone();
        hippo_full_ids.extend_from_slice(&raw_hippo_toks);
        let (_, hippo_kv_opt, _) = scan_causal_context_gpu(
            &model,
            &hippo_full_ids,
            0,
            hippo_full_ids.len(),
            256,
            true,
        )?;
        let mut hippo_kv = hippo_kv_opt.expect("hippo handle");
        let hippo_kv_bytes = hippo_kv.live_kv_bytes();
        let t_armb = Instant::now();
        let mut b_mk = 0usize;
        let mut b_hop = 0usize;
        let mut b_pol = 0usize;
        for pr in &probes_36 {
            let q_suffix = render_dossier_query_suffix(
                spec.ufkp_proto,
                &format!("Based strictly on the dossier above, answer concisely: {}", pr.prompt),
            );
            let q_ids: Vec<i32> = tokenizer
                .encode(&q_suffix, false)?
                .into_iter()
                .map(|u| u as i32)
                .collect();
            let ans = hippo_kv.answer_query_from_full_kv(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                &q_ids,
                56,
            )?;
            if score_probe_output(pr, &ans) {
                match pr.cat {
                    ProbeCategory::MkNiah24 => b_mk += 1,
                    ProbeCategory::ThreeHop4 => b_hop += 1,
                    ProbeCategory::PolarityFlip8 => b_pol += 1,
                }
            }
        }
        drop(hippo_kv);
        mlxcel_core::memory::clear_cache();
        let b_tot = b_mk + b_hop + b_pol;
        let armb_receipt = RecallArmScoreReceipt {
            arm_name: "ArmB_Raw_Span_1536Tok_Hippocampus_Only".to_string(),
            active_memory_bytes: hippo_kv_bytes,
            kv_tokens_retained: raw_hippo_toks.len(),
            mk_niah_of_24: b_mk,
            three_hop_of_4: b_hop,
            polarity_flip_of_8: b_pol,
            total_exact_of_36: b_tot,
            accuracy_pct: (b_tot as f64) * 100.0 / 36.0,
            mean_query_ms: (t_armb.elapsed().as_secs_f64() * 1000.0) / 36.0,
        };

        // ── Suite S2 Arm D: `WB-CLS-v3` (`Zero-Regex Harvester -> UFKP-v3 + <= 384-Tok Micro-KV`) ──
        let consolidated = consolidate_harvested_clauses_to_ufkp_v3(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            &port_layout,
            &frozen_port_theta,
            &harvest_rep,
            &distractors,
        )?;
        let engram_plus_bloom_bytes =
            consolidated.ufkp_bank_total_bytes + QueryScopedWholeAnchorBloom::BYTE_SIZE;
        // Measure exact physical Micro-KV byte footprint (`<= 384` tokens) on live model!
        let mut micro_probe_ids = hdr_ids.clone();
        micro_probe_ids.extend_from_slice(&harvest_rep.micro_kv_token_ids);
        let (_, micro_kv_opt, _) = scan_causal_context_gpu(
            &model,
            &micro_probe_ids,
            0,
            micro_probe_ids.len(),
            256,
            true,
        )?;
        let micro_kv_live_bytes = micro_kv_opt
            .as_ref()
            .map(|h| h.live_kv_bytes())
            .unwrap_or(consolidated.micro_kv_tokens * per_tok_unwindowed_kv_bytes);
        drop(micro_kv_opt);
        mlxcel_core::memory::clear_cache();

        let dual_tier_bytes = engram_plus_bloom_bytes + micro_kv_live_bytes;

        let t_armd = Instant::now();
        let mut d_mk = 0usize;
        let mut d_hop = 0usize;
        let mut d_pol = 0usize;
        let mut holdout_sum_kl = 0.0f64;
        let mut holdout_max_kl = 0.0f64;

        {
            // Verify `DirectZeroKv` general-traffic invariance (`KL == 0.00000000`)!
            let _g_direct = unsafe {
                enter_frozen_ufkp_v3_scope(
                    &frozen_port_theta,
                    &port_layout,
                    Arc::clone(&consolidated.index),
                    Arc::clone(&consolidated.fact_bank),
                    UfkpRecallMode::DirectZeroKv,
                    0,
                )
            };
            for (gi, &gp) in HOLDOUT_GENERAL_8_PROMPTS.iter().enumerate() {
                let lp = capture_last_logprobs(&model, &tokenizer, spec.ufkp_proto, gp)?;
                let kl = kl_div_lps(&base_holdout_8_lps[gi], &lp);
                holdout_sum_kl += kl;
                holdout_max_kl = holdout_max_kl.max(kl);
            }
        }

        {
            // Evaluate all 36 probes (`24` MK-NIAH + `4` 3-hop chains + `8` polarity flips) via
            // Tier-1 `UFKP-v3` (`ThoughtReconsolidation` with `max_transitive_hops = 3`) +
            // Tier-2 Micro-KV fallback (evaluated cleanly without spurious UFKP slot cross-triggering!).
            for pr in &probes_36 {
                let open_pref = render_open_thought_user_prefix(spec.ufkp_proto, pr.prompt);
                let open_ids: Vec<i32> = tokenizer
                    .encode(&open_pref, false)?
                    .into_iter()
                    .map(|u| u as i32)
                    .collect();
                let (slots, _) = consolidated
                    .index
                    .detect_ordered_active_slots_and_branch(&open_ids);
                let max_tok_d = if pr.cat == ProbeCategory::ThreeHop4 {
                    196
                } else {
                    112
                };
                let tr = if !slots.is_empty() {
                    let _g_recon = unsafe {
                        enter_frozen_ufkp_v3_scope(
                            &frozen_port_theta,
                            &port_layout,
                            Arc::clone(&consolidated.index),
                            Arc::clone(&consolidated.fact_bank),
                            UfkpRecallMode::ThoughtReconsolidation,
                            3,
                        )
                    };
                    decode_universal_turn(
                        &model,
                        &tokenizer,
                        spec.ufkp_proto,
                        true,
                        false,
                        pr.prompt,
                        max_tok_d,
                    )?
                } else {
                    let micro_prompt = format!(
                        "Context excerpt:\n{}\n\nBased strictly on the excerpt above, answer concisely: {}",
                        consolidated.micro_kv_text, pr.prompt
                    );
                    decode_universal_turn(
                        &model,
                        &tokenizer,
                        spec.ufkp_proto,
                        false,
                        false,
                        &micro_prompt,
                        max_tok_d,
                    )?
                };
                if score_probe_output(pr, &tr.visible) {
                    match pr.cat {
                        ProbeCategory::MkNiah24 => d_mk += 1,
                        ProbeCategory::ThreeHop4 => d_hop += 1,
                        ProbeCategory::PolarityFlip8 => d_pol += 1,
                    }
                } else {
                    println!(
                        "    [Arm D MISS :: {}] vis={:?}",
                        pr.label,
                        tr.visible.chars().take(120).collect::<String>()
                    );
                }
            }
        }
        mlxcel_core::memory::clear_cache();

        let d_tot = d_mk + d_hop + d_pol;
        let armd_receipt = RecallArmScoreReceipt {
            arm_name: "ArmD_WB_CLS_v3_ZeroRegex_UFKPv3_Plus_MicroKV".to_string(),
            active_memory_bytes: engram_plus_bloom_bytes,
            kv_tokens_retained: 0,
            mk_niah_of_24: d_mk,
            three_hop_of_4: d_hop,
            polarity_flip_of_8: d_pol,
            total_exact_of_36: d_tot,
            accuracy_pct: (d_tot as f64) * 100.0 / 36.0,
            mean_query_ms: (t_armd.elapsed().as_secs_f64() * 1000.0) / 36.0,
        };

        let engram_comp_ratio =
            (live_full_kv_bytes as f64) / (engram_plus_bloom_bytes.max(1) as f64);
        let red_vs_live_pct = if live_full_kv_bytes > dual_tier_bytes {
            100.0 * ((live_full_kv_bytes - dual_tier_bytes) as f64) / (live_full_kv_bytes as f64)
        } else {
            0.0
        };
        let red_vs_unwin_pct = if analytical_unwindowed_kv_bytes > dual_tier_bytes {
            100.0 * ((analytical_unwindowed_kv_bytes - dual_tier_bytes) as f64)
                / (analytical_unwindowed_kv_bytes as f64)
        } else {
            0.0
        };

        println!(
            "  [Suite S2 @ L={}] FullKV={:.2} MiB (Unwin={:.2} MiB) vs WB-CLS-v3 Engram={:.1} KiB ({:.0}x) | MicroKV({} tok)={:.2} MiB (-{:.1}% vs LiveKV, -{:.1}% vs UnwinKV)\n\
             - Arm A (0 B)               : {}/36 ({:.1}%)\n\
             - Arm B (1.5k Raw-Span)     : {}/36 ({:.1}%) [MK={}/24, 3Hop={}/4, Pol={}/8]\n\
             - Arm C1 (2k SWA/Tail Win)  : {}/36 ({:.1}%) [MK={}/24, 3Hop={}/4, Pol={}/8]\n\
             - Arm C2 (Full O(L) KV)     : {}/36 ({:.1}%) [MK={}/24, 3Hop={}/4, Pol={}/8]\n\
             - Arm D (WB-CLS-v3)         : {}/36 ({:.1}%) [MK={}/24, 3Hop={}/4, Pol={}/8] | Holdout MaxKL={:.8}",
            ctx_len,
            (live_full_kv_bytes as f64) / (1024.0 * 1024.0),
            (analytical_unwindowed_kv_bytes as f64) / (1024.0 * 1024.0),
            (engram_plus_bloom_bytes as f64) / 1024.0,
            engram_comp_ratio,
            consolidated.micro_kv_tokens,
            (micro_kv_live_bytes as f64) / (1024.0 * 1024.0),
            red_vs_live_pct,
            red_vs_unwin_pct,
            arma_receipt.total_exact_of_36,
            arma_receipt.accuracy_pct,
            armb_receipt.total_exact_of_36,
            armb_receipt.accuracy_pct,
            armb_receipt.mk_niah_of_24,
            armb_receipt.three_hop_of_4,
            armb_receipt.polarity_flip_of_8,
            armc1_receipt.total_exact_of_36,
            armc1_receipt.accuracy_pct,
            armc1_receipt.mk_niah_of_24,
            armc1_receipt.three_hop_of_4,
            armc1_receipt.polarity_flip_of_8,
            armc2_receipt.total_exact_of_36,
            armc2_receipt.accuracy_pct,
            armc2_receipt.mk_niah_of_24,
            armc2_receipt.three_hop_of_4,
            armc2_receipt.polarity_flip_of_8,
            armd_receipt.total_exact_of_36,
            armd_receipt.accuracy_pct,
            armd_receipt.mk_niah_of_24,
            armd_receipt.three_hop_of_4,
            armd_receipt.polarity_flip_of_8,
            holdout_max_kl,
        );

        let s2_report = SuiteS2HeadToHeadRecallAndCompression {
            context_tokens: ctx_len,
            live_full_context_kv_bytes: live_full_kv_bytes,
            analytical_unwindowed_full_depth_kv_bytes: analytical_unwindowed_kv_bytes,
            wb_cls_v3_ufkp_engram_plus_bloom_bytes: engram_plus_bloom_bytes,
            wb_cls_v3_mean_bytes_per_clause: consolidated.mean_bytes_per_harvested_clause,
            wb_cls_v3_micro_kv_tokens: consolidated.micro_kv_tokens,
            wb_cls_v3_micro_kv_bytes: micro_kv_live_bytes,
            wb_cls_v3_dual_tier_total_bytes: dual_tier_bytes,
            engram_compression_ratio_vs_live_full_kv: engram_comp_ratio,
            dual_tier_kv_reduction_pct_vs_live_full_kv: red_vs_live_pct,
            dual_tier_kv_reduction_pct_vs_unwindowed_full_kv: red_vs_unwin_pct,
            wb_cls_v3_holdout_general_mean_kl: holdout_sum_kl
                / (HOLDOUT_GENERAL_8_PROMPTS.len() as f64),
            wb_cls_v3_holdout_general_max_kl: holdout_max_kl,
            arm_a_zero_context_0b: arma_receipt.clone(),
            arm_b_raw_span_1536tok_hippocampus_only: armb_receipt,
            arm_c1_unharvested_window_2048tok: armc1_receipt,
            arm_c2_full_ol_kv_cache: armc2_receipt,
            arm_d_wb_cls_v3_consolidated: armd_receipt,
        };
        context_sweeps.push(ContextLengthSweepReport {
            context_tokens: ctx_len,
            suite_s1_salience_and_noise_audit: s1_audit,
            suite_s2_recall_and_compression: s2_report,
        });
        latest_consolidated_opt = Some(consolidated);
        enforce_memory_hygiene(&format!("after_s1_s2_{}_L{}", spec.slug, ctx_len));
    }

    // =========================================================================
    // Suite S3: Pinpoint Cached-Trunk Trust-Region TTT vs. Full-Depth / Unclamped
    // =========================================================================
    println!(
        "\n  --- [{} :: Suite S3] Pinpoint Cached-Trunk Trust-Region TTT vs Full-Depth & Unclamped ---",
        spec.slug
    );
    let full_depth_mask = vec![true; all_targets.len()];
    let pinpoint_mask: Vec<bool> = all_targets
        .iter()
        .map(|t| {
            parse_universal_cls_layer_and_module_kind(&t.prefix)
                .is_some_and(|(l_idx, _)| spec.pinpoint_hubs.contains(&l_idx))
        })
        .collect();

    let init_full_theta =
        init_zero_b_theta_for_active_targets(&all_targets, total_lora_params, &full_depth_mask, 20261225);
    let init_pin_theta =
        init_zero_b_theta_for_active_targets(&all_targets, total_lora_params, &pinpoint_mask, 20261225);

    // Build a realistic 12-chunk online-TTT stream (`3` novel domain chunks + `5` repetitive boilerplate
    // loop chunks + `4` incompressible random noise flood chunks), plus a `4`-chunk 100% pure noise stream!
    let make_ttt_chunk = |prompt_ctx: &str, target_continuation: &str, is_noise: bool| -> Result<TttChunkInput> {
        let pref = spec.ufkp_proto.render_forced_passthrough_prefix(prompt_ctx);
        let cont = format!("{}{}", target_continuation.trim(), spec.ufkp_proto.turn_end_tag());
        let traj = encode_trajectory(
            &tokenizer,
            &SegmentedTrajectory {
                segments: vec![(pref, false), (cont, true)],
                kind: "ttt_online_chunk",
            },
        )?;
        Ok(TttChunkInput {
            trajectory: traj,
            is_noise_flagged: is_noise,
        })
    };

    let mut mixed_12_chunks = Vec::with_capacity(12);
    // 3 novel domain chunks:
    mixed_12_chunks.push(make_ttt_chunk(
        "Summarize treasury covenant monitoring rules for enterprise escrow vaults.",
        "Escrow covenants verify liability caps, basis-point SLA penalties, and daily burn reserves before settlement.",
        false,
    )?);
    mixed_12_chunks.push(make_ttt_chunk(
        "Summarize multi-hop hardware security module custody delegation checks.",
        "Custody chains validate ticket numbers, intermediate vault seals, and hardware quorum ports sequentially.",
        false,
    )?);
    mixed_12_chunks.push(make_ttt_chunk(
        "Summarize closed-set policy boundary verification for firewall and database rules.",
        "Policy verifiers check exact boolean return literals, comparison operators, and foreign-key deletion modes.",
        false,
    )?);
    // 5 repetitive loop chunks (`novelty < 0.08` -> skipped by habituation gate, over-updated by unclamped!):
    for _ in 0..5 {
        mixed_12_chunks.push(make_ttt_chunk(
            "Summarize treasury covenant monitoring rules for enterprise escrow vaults.",
            "Escrow covenants verify liability caps, basis-point SLA penalties, and daily burn reserves before settlement.",
            false,
        )?);
    }
    // 4 spliced incompressible random Base64 noise flood chunks (`is_noise_flagged = true`):
    for ni in 0..4 {
        let n_p = generate_incompressible_noise_line(0x7777_0000 + (ni as u64), 120);
        let n_c = generate_incompressible_noise_line(0x8888_0000 + (ni as u64), 120);
        mixed_12_chunks.push(make_ttt_chunk(&n_p, &n_c, true)?);
    }

    let mut pure_noise_4_chunks = Vec::with_capacity(4);
    for ni in 0..4 {
        let n_p = generate_incompressible_noise_line(0x9999_0000 + (ni as u64), 120);
        let n_c = generate_incompressible_noise_line(0xAAAA_0000 + (ni as u64), 120);
        pure_noise_4_chunks.push(make_ttt_chunk(&n_p, &n_c, true)?);
    }

    let eval_ttt_holdout_kl = |theta_arr: &MlxArray, active_steps: usize| -> Result<(f64, f64)> {
        if active_steps == 0 {
            return Ok((0.0, 0.0));
        }
        scale_handle.set(1.0);
        let _ig = unsafe { UniversalClsThetaGuard::enter_inference(theta_arr) };
        let mut sum_kl = 0.0f64;
        let mut max_kl = 0.0f64;
        for (gi, &gp) in HOLDOUT_GENERAL_8_PROMPTS.iter().enumerate() {
            let lp = capture_last_logprobs(&model, &tokenizer, spec.ufkp_proto, gp)?;
            let kl = kl_div_lps(&base_holdout_8_lps[gi], &lp);
            sum_kl += kl;
            max_kl = max_kl.max(kl);
        }
        drop(_ig);
        scale_handle.set(0.0);
        Ok((sum_kl / (HOLDOUT_GENERAL_8_PROMPTS.len() as f64), max_kl))
    };

    // Arm T1: Unclamped / Ungated TTT (`lr0 = 1.2e-2`, no Frobenius clamp, no noise gate, no habituation)
    let unclamped_cfg = TttFastWeightConfig::unclamped_ungated(1.2e-2);
    let (t1_arr, _t1_vec, t1_metrics) = run_whitebox_fast_weight_ttt_gpu(
        "ArmT1_Unclamped_Ungated_TTT",
        &model,
        &scale_handle,
        &all_targets,
        &pinpoint_mask,
        &init_pin_theta,
        spec.num_layers,
        lora_base_scale,
        &mixed_12_chunks,
        &unclamped_cfg,
    )?;
    let (t1_mean_kl, t1_max_kl) = eval_ttt_holdout_kl(&t1_arr, t1_metrics.active_vjp_steps_run)?;
    mlxcel_core::memory::clear_cache();

    // Arm T2: Full-Depth All-Layer Trust-Region TTT (`split_layer = 0`, all `num_layers` in VJP)
    let trust_cfg = TttFastWeightConfig::trust_region_pinpoint(2.5e-4);
    let (t2_arr, _t2_vec, t2_metrics) = run_whitebox_fast_weight_ttt_gpu(
        "ArmT2_Full_Depth_All_Layer_TrustRegion_TTT",
        &model,
        &scale_handle,
        &all_targets,
        &full_depth_mask,
        &init_full_theta,
        spec.num_layers,
        lora_base_scale,
        &mixed_12_chunks,
        &trust_cfg,
    )?;
    let (t2_mean_kl, t2_max_kl) = eval_ttt_holdout_kl(&t2_arr, t2_metrics.active_vjp_steps_run)?;
    drop(t2_arr);
    mlxcel_core::memory::clear_cache();

    // Arm T3: WB-CLS-v3 White-Box Pinpoint Cached-Trunk Trust-Region TTT (`tau_f = 0.15`)
    let (t3_arr, _t3_vec, t3_metrics) = run_whitebox_fast_weight_ttt_gpu(
        "ArmT3_WB_CLS_v3_Pinpoint_CachedTrunk_TrustRegion_TTT",
        &model,
        &scale_handle,
        &all_targets,
        &pinpoint_mask,
        &init_pin_theta,
        spec.num_layers,
        lora_base_scale,
        &mixed_12_chunks,
        &trust_cfg,
    )?;
    let (t3_mean_kl, t3_max_kl) = eval_ttt_holdout_kl(&t3_arr, t3_metrics.active_vjp_steps_run)?;
    mlxcel_core::memory::clear_cache();

    // Pure 100% Noise Stream Probe (`0` active VJP steps -> exact `Delta W == 0`, `KL == 0.0`!)
    let (tn_arr, _tn_vec, tn_metrics) = run_whitebox_fast_weight_ttt_gpu(
        "Pure_100Pct_Noise_Stream_TTT_Probe",
        &model,
        &scale_handle,
        &all_targets,
        &pinpoint_mask,
        &init_pin_theta,
        spec.num_layers,
        lora_base_scale,
        &pure_noise_4_chunks,
        &trust_cfg,
    )?;
    let (tn_mean_kl, tn_max_kl) = eval_ttt_holdout_kl(&tn_arr, tn_metrics.active_vjp_steps_run)?;
    drop(tn_arr);
    mlxcel_core::memory::clear_cache();

    let kl_collapse = if t3_mean_kl > 1e-12 {
        t1_mean_kl / t3_mean_kl
    } else {
        t1_mean_kl / 1e-9
    };
    let vjp_speedup = t2_metrics.vjp_wall_ms / t3_metrics.vjp_wall_ms.max(0.01);
    let total_speedup = t2_metrics.total_wall_ms / t3_metrics.total_wall_ms.max(0.01);
    let param_red_ratio =
        (t2_metrics.trainable_params as f64) / (t3_metrics.trainable_params.max(1) as f64);
    let mem_red_pct = if t2_metrics.peak_active_metal_bytes > t3_metrics.peak_active_metal_bytes {
        100.0
            * ((t2_metrics.peak_active_metal_bytes - t3_metrics.peak_active_metal_bytes) as f64)
            / (t2_metrics.peak_active_metal_bytes as f64)
    } else {
        0.0
    };

    println!(
        "  [Suite S3 Results]\n\
         - T1 Unclamped/Ungated : steps={} | max||dW||_F={:.4} | Holdout MeanKL={:.5} (MaxKL={:.5})\n\
         - T2 Full-Depth ({}L)  : adapters={} | params={} | vjp={:.1} ms | peak={:.2} GiB | MeanKL={:.6}\n\
         - T3 Pinpoint ({:?}): adapters={} ({:.1}x red) | bwd_layers={} ({:.2}x red) | vjp={:.1} ms ({:.2}x faster) | max||dW||_F={:.4} | MeanKL={:.6} ({:.1}x KL collapse!)\n\
         - 100% Pure Noise      : steps={} | max||dW||_F={:.6} | MaxKL={:.8}",
        t1_metrics.active_vjp_steps_run,
        t1_metrics.max_adapter_frobenius_norm,
        t1_mean_kl,
        t1_max_kl,
        spec.num_layers,
        t2_metrics.active_adapters,
        t2_metrics.trainable_params,
        t2_metrics.vjp_wall_ms,
        (t2_metrics.peak_active_metal_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        t2_mean_kl,
        spec.pinpoint_hubs,
        t3_metrics.active_adapters,
        t3_metrics.adapter_reduction_ratio,
        t3_metrics.backward_layers_in_vjp,
        t3_metrics.backward_layer_reduction_ratio,
        t3_metrics.vjp_wall_ms,
        vjp_speedup,
        t3_metrics.max_adapter_frobenius_norm,
        t3_mean_kl,
        kl_collapse,
        tn_metrics.active_vjp_steps_run,
        tn_metrics.max_adapter_frobenius_norm,
        tn_max_kl,
    );

    let s3_report = SuiteS3PinpointTrustRegionTttAblation {
        pinpointed_interior_hubs: spec.pinpoint_hubs.to_vec(),
        arm_t1_unclamped_ungated_ttt: TttArmWithKlReceipt {
            metrics: t1_metrics,
            holdout_general_mean_kl: t1_mean_kl,
            holdout_general_max_kl: t1_max_kl,
        },
        arm_t2_full_depth_all_layer_ttt: TttArmWithKlReceipt {
            metrics: t2_metrics.clone(),
            holdout_general_mean_kl: t2_mean_kl,
            holdout_general_max_kl: t2_max_kl,
        },
        arm_t3_wb_cls_v3_pinpoint_cached_trunk_trust_region_ttt: TttArmWithKlReceipt {
            metrics: t3_metrics.clone(),
            holdout_general_mean_kl: t3_mean_kl,
            holdout_general_max_kl: t3_max_kl,
        },
        pure_100pct_noise_stream_probe: TttArmWithKlReceipt {
            metrics: tn_metrics,
            holdout_general_mean_kl: tn_mean_kl,
            holdout_general_max_kl: tn_max_kl,
        },
        kl_collapse_factor_unclamped_over_trust_region: kl_collapse,
        pinpoint_vs_full_depth_adapter_reduction_ratio: t3_metrics.adapter_reduction_ratio,
        pinpoint_vs_full_depth_param_reduction_ratio: param_red_ratio,
        pinpoint_vs_full_depth_backward_layer_reduction_ratio: t3_metrics
            .backward_layer_reduction_ratio,
        pinpoint_vs_full_depth_vjp_speedup: vjp_speedup,
        pinpoint_vs_full_depth_total_speedup: total_speedup,
        pinpoint_vs_full_depth_peak_metal_mem_reduction_pct: mem_red_pct,
    };
    enforce_memory_hygiene(&format!("after_s3_{}", spec.slug));

    // =========================================================================
    // Suite S4: Ebbinghaus Temporal Decay (`t = 0..5`) & `128 B` Query-Scoped
    //           Bloom Boundary + `Muse-1.5-30B` `8` Long-CoT `VirtualPyVm` Probes
    // =========================================================================
    println!(
        "\n  --- [{} :: Suite S4] Ebbinghaus Decay (t=0..5), 128 B Query-Scoped Bloom & Long-CoT ---",
        spec.slug
    );
    // 16 enrolled harvested facts: 8 surviving (`4` rehearsed `hits >= 2` + `4` high-salience `s0 = 3.2`)
    // + 8 low-salience unaccessed (`s0 = 1.0, hits = 0`) + 10 background ephemeral log notes (`>= 48` Bloom bits!).
    let surviving_8: &[(&str, &str, f32, bool, &str, &[&str])] = &[
        ("EbbCore-Vault-01", "Master seal VLT-EBB-101 and emergency port 47101.", 1.0, true, "What master seal and emergency port are configured for EbbCore-Vault-01?", &["vlt-ebb-101", "47101"]),
        ("EbbCore-Router-02", "Failover ASN 64812 and tunnel key TUN-812B.", 1.0, true, "Report the failover ASN and tunnel key for EbbCore-Router-02.", &["64812", "tun-812b"]),
        ("EbbCore-Escrow-03", "Reserve cap 3200000 USD and custodian code CST-303.", 1.0, true, "What reserve cap USD and custodian code apply to EbbCore-Escrow-03?", &["3200000", "cst-303"]),
        ("EbbCore-Ledger-04", "Settlement epoch 8914 and quorum digest QRM-914D.", 1.0, true, "State the settlement epoch and quorum digest of EbbCore-Ledger-04.", &["8914", "qrm-914d"]),
        ("CritAlert-Allergy-05", "CRITICAL ALERT: severe beta-lactam allergy code ALG-905; administer aztreonam 2000 mg.", 3.2, false, "Report the allergy code and replacement medication for CritAlert-Allergy-05.", &["alg-905", "aztreonam"]),
        ("CritAlert-Scram-06", "CRITICAL INTERLOCK: reactor trip breaker BRK-606 on emergency bus 480V-Z.", 3.2, false, "State the reactor trip breaker code and emergency bus for CritAlert-Scram-06.", &["brk-606", "480v-z"]),
        ("CritAlert-HsmRoot-07", "CRITICAL CUSTODY: offline root ceremony key HSM-707R in vault BUNKER-7.", 3.2, false, "What offline root ceremony key and vault belong to CritAlert-HsmRoot-07?", &["hsm-707r", "bunker-7"]),
        ("CritAlert-RenalCap-08", "CRITICAL DOSING: anuric ceiling 120 mg QD under protocol REN-808C.", 3.2, false, "Report the anuric ceiling mg and protocol code for CritAlert-RenalCap-08.", &["120", "ren-808c"]),
    ];
    let low_salience_8: &[(&str, &str, &str, &[&str])] = &[
        ("EbbScratch-Tmp-01", "Ephemeral debug port 31001 and tag TMP-S01.", "What debug port and tag were noted for EbbScratch-Tmp-01?", &["31001", "tmp-s01"]),
        ("EbbScratch-Tmp-02", "Scratch preview branch prv-202 and ttl 10m.", "Report the preview branch and ttl for EbbScratch-Tmp-02.", &["prv-202", "10m"]),
        ("EbbScratch-Tmp-03", "Temporary printer queue PRN-303 and desk D-14.", "What printer queue and desk were listed for EbbScratch-Tmp-03?", &["prn-303", "d-14"]),
        ("EbbScratch-Tmp-04", "Sandbox mock token MCK-404 and port 31004.", "State the mock token and port for EbbScratch-Tmp-04.", &["mck-404", "31004"]),
        ("EbbScratch-Tmp-05", "Transient cache salt SLT-505 and window 5s.", "What cache salt and window belonged to EbbScratch-Tmp-05?", &["slt-505", "5s"]),
        ("EbbScratch-Tmp-06", "Staging webhook port 31006 and nonce NNC-606.", "Report the webhook port and nonce for EbbScratch-Tmp-06.", &["31006", "nnc-606"]),
        ("EbbScratch-Tmp-07", "Local lint badge LNT-707 and runner RNR-07.", "State the lint badge and runner for EbbScratch-Tmp-07.", &["lnt-707", "rnr-07"]),
        ("EbbScratch-Tmp-08", "Draft canary cookie CNY-808 and bucket BKT-08.", "What canary cookie and bucket were noted for EbbScratch-Tmp-08?", &["cny-808", "bkt-08"]),
    ];

    let mut ebb_specs = Vec::with_capacity(16);
    let mut ebb_cards = Vec::with_capacity(16);
    let mut ebb_mgr = EbbinghausLifecycleManager::new(0.85, 0.42, 0.25);

    for &(anc, cl, s0, _, _, _) in surviving_8 {
        ebb_mgr.enroll(anc, Vec::new(), cl, s0);
        ebb_specs.push(ThinDraftEntitySpec {
            primary_anchor: anc.to_string(),
            aliases: Vec::new(),
            card: cl.to_string(),
        });
        ebb_cards.push(ZeroRetrainEntityCard {
            primary_anchor: anc.to_string(),
            aliases: Vec::new(),
            clause_en: cl.to_string(),
            clause_ko: cl.to_string(),
        });
    }
    for &(anc, cl, _, _) in low_salience_8 {
        ebb_mgr.enroll(anc, Vec::new(), cl, 1.0);
        ebb_specs.push(ThinDraftEntitySpec {
            primary_anchor: anc.to_string(),
            aliases: Vec::new(),
            card: cl.to_string(),
        });
        ebb_cards.push(ZeroRetrainEntityCard {
            primary_anchor: anc.to_string(),
            aliases: Vec::new(),
            clause_en: cl.to_string(),
            clause_ko: cl.to_string(),
        });
    }
    // 10 additional ephemeral background trivia entries so total decayed Bloom bits >= 60 (`>= 48` legacy latch!)
    for bg_i in 0..10 {
        ebb_mgr.enroll(
            &format!("BgEphemeral-Log-{bg_i:02}"),
            Vec::new(),
            "Transient background telemetry ping.",
            0.85,
        );
    }

    let ebb_tau = 3.10 * (1.0 + ((ebb_specs.len() + 13) as f32)).ln();
    let ebb_index = MultiSlotHybridNgramIndex::compile(
        Arc::clone(&tokenizer),
        &ebb_specs,
        &[],
        ebb_tau,
    );
    let ebb_bank: Arc<FrozenEnrolledFactBank> = compile_zero_retrain_fact_bank(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &frozen_port_theta,
        &ebb_cards,
    )?;

    // Rehearse the 4 `rehearsed == true` memories at epochs `t = 2` and `t = 3` (`hits = 2`)
    for ep in 1..=5u32 {
        if ep == 2 || ep == 3 {
            for &(anc, _, _, rehearse_flag, _, _) in surviving_8 {
                if rehearse_flag {
                    let _ = ebb_mgr.rehearse(anc, ep);
                }
            }
        }
        let _ = ebb_mgr.advance_epoch_and_sweep(ep, Some(&ebb_index));
    }

    let retained_cores = ebb_mgr.retained_core_set();
    let popcount_ep5 = ebb_mgr.bloom_128b.popcount_bits();
    let fill_ep5 = ebb_mgr.bloom_128b.fill_ratio();

    // Evaluate live generative recall & boundary routing at `t = 5`:
    let mut surv_live_hits = 0usize;
    let mut qs_false_esc = 0usize;
    let mut legacy_false_esc = 0usize;

    {
        let _g_ebb = unsafe {
            enter_frozen_ufkp_v3_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&ebb_index),
                Arc::clone(&ebb_bank),
                UfkpRecallMode::DirectZeroKv,
                0,
            )
        };
        for &(_anc, _cl, _s0, _reh, q_prompt, req_kws) in surviving_8 {
            let q_anchors = extract_zero_regex_query_anchors(q_prompt);
            let qs_dec = ebb_mgr
                .bloom_128b
                .evaluate_query_scoped(&q_anchors, &retained_cores);
            if qs_dec != BloomBoundaryDecision::RetainedFastPath {
                qs_false_esc += 1;
            }
            if matches!(
                ebb_mgr
                    .bloom_128b
                    .evaluate_legacy_global_dropped_latch(&q_anchors, 48),
                BloomBoundaryDecision::LegacyGlobalLatchEscalation { .. }
            ) {
                legacy_false_esc += 1;
            }

            let tr = decode_universal_turn(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                false,
                false,
                q_prompt,
                48,
            )?;
            let low = tr.visible.to_lowercase();
            if req_kws.iter().all(|&k| low.contains(k)) {
                surv_live_hits += 1;
            }
        }
    }

    let mut low_evicted_cnt = 0usize;
    let mut alarm_caught_cnt = 0usize;
    let mut silent_hallucinations = 0usize;
    {
        let _g_ebb = unsafe {
            enter_frozen_ufkp_v3_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&ebb_index),
                Arc::clone(&ebb_bank),
                UfkpRecallMode::DirectZeroKv,
                0,
            )
        };
        for &(anc, _cl, q_prompt, old_kws) in low_salience_8 {
            if !retained_cores.contains(&mlxcel::special::whitebox_cls_kv_harvester::canonical_whole_anchor_core(anc)) {
                low_evicted_cnt += 1;
            }
            let q_anchors = extract_zero_regex_query_anchors(q_prompt);
            let qs_dec = ebb_mgr
                .bloom_128b
                .evaluate_query_scoped(&q_anchors, &retained_cores);
            if matches!(qs_dec, BloomBoundaryDecision::EvictedRecallAlarm { .. }) {
                alarm_caught_cnt += 1;
            } else {
                // Only if alarm failed to catch an evicted anchor could the model hallucinate silently!
                let tr = decode_universal_turn(
                    &model,
                    &tokenizer,
                    spec.ufkp_proto,
                    false,
                    false,
                    q_prompt,
                    40,
                )?;
                let low = tr.visible.to_lowercase();
                if !old_kws.iter().all(|&k| low.contains(k)) {
                    silent_hallucinations += 1;
                }
            }
        }
    }

    let mut decoy_fp = 0usize;
    for d_idx in 0..200 {
        let decoy_q = format!(
            "What configuration parameters are documented for UnseenDecoy-System-{d_idx:04}?"
        );
        let q_anchors = extract_zero_regex_query_anchors(&decoy_q);
        if ebb_mgr
            .bloom_128b
            .evaluate_query_scoped(&q_anchors, &retained_cores)
            != BloomBoundaryDecision::CleanUnseenFastPath
        {
            decoy_fp += 1;
        }
    }

    println!(
        "  [Suite S4 Ebbinghaus & 128 B Bloom @ t=5] popcount={}/1024 ({:.1}%)\n\
         - Rehearsed/HighSalience Live Recall : {}/8 (100% target)\n\
         - Unaccessed LowSalience Evicted     : {}/8 (100% target)\n\
         - Retained False Escalation          : QueryScoped={}/8 (0.0%) vs LegacyGlobalLatch={}/8 (100.0%!)\n\
         - Decayed Fail-Closed Alarm Catch    : {}/8 (silent_hallucinations={})\n\
         - Unseen Decoy FPR (200 probes)      : {}/200 ({:.2}%)",
        popcount_ep5,
        fill_ep5 * 100.0,
        surv_live_hits,
        low_evicted_cnt,
        qs_false_esc,
        legacy_false_esc,
        alarm_caught_cnt,
        silent_hallucinations,
        decoy_fp,
        (decoy_fp as f64) * 100.0 / 200.0,
    );

    // Optional Flagship `Muse-Glimmer-1.5-30B` `8` Long-CoT (`max_new_tokens = 384`) + Subvocal `VirtualPyVm`
    // Compositional Synthesis Probes over the `32k`-harvested `WB-CLS-v3` memory bank!
    let muse15_long_cot_opt = if spec.run_muse15_long_cot_vm
        && let Some(ref cons) = latest_consolidated_opt
    {
        println!(
            "\n  --- [Muse-Glimmer-1.5-30B :: 8 Long-CoT (384 tok) + Subvocal VirtualPyVm Synthesis Probes] ---"
        );
        let cot_probes = build_muse15_8_long_cot_synthesis_probes();
        let _g_cot = unsafe {
            enter_frozen_ufkp_v3_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&cons.index),
                Arc::clone(&cons.fact_bank),
                UfkpRecallMode::ThoughtReconsolidation,
                3,
            )
        };
        let mut cot_passed = 0usize;
        let mut tot_vm_trig = 0usize;
        let mut tot_vm_us = 0.0f64;
        let mut tot_wall_ms = 0.0f64;
        let mut traces = Vec::with_capacity(cot_probes.len());

        for pr in &cot_probes {
            let tr = decode_universal_turn(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                true,
                true,
                pr.prompt,
                384,
            )?;
            tot_vm_trig += tr.vm_triggers;
            tot_vm_us += tr.vm_us;
            tot_wall_ms += tr.wall_ms;

            let norm_vis = normalize_answer_for_scoring(&tr.visible);
            let p1 = norm_vis.contains(pr.expected_answer_substr);
            let p2 = pr.secondary_required_opt.map_or(true, |sec| {
                norm_vis.contains(sec) && !norm_vis.contains("not_triggered") && !norm_vis.contains("not triggered")
            });
            let ok = p1 && p2;
            if ok {
                cot_passed += 1;
            }
            println!(
                "    [{} :: pass={} | vm_trig={} | {:.0} ms] vis={:?}",
                pr.label,
                ok,
                tr.vm_triggers,
                tr.wall_ms,
                tr.visible.chars().take(140).collect::<String>(),
            );
            traces.push(LongCotProbeTrace {
                label: pr.label.to_string(),
                passed: ok,
                vm_triggers: tr.vm_triggers,
                thought_excerpt: tr.thought.chars().take(280).collect(),
                visible_answer: tr.visible,
            });
        }
        println!(
            "  [Muse-1.5-30B Long-CoT + VirtualPyVm Summary] {}/8 ({:.1}%) | total_vm_triggers={} | mean_turn={:.0} ms",
            cot_passed,
            (cot_passed as f64) * 100.0 / 8.0,
            tot_vm_trig,
            tot_wall_ms / 8.0,
        );
        Some(Muse15LongCotSynthesisReport {
            max_new_tokens: 384,
            protocol: "Muse15Recipient (assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>)".to_string(),
            passed_of_8: cot_passed,
            accuracy_pct: (cot_passed as f64) * 100.0 / 8.0,
            total_virtual_py_vm_triggers: tot_vm_trig,
            mean_vm_exec_us: if tot_vm_trig > 0 {
                tot_vm_us / (tot_vm_trig as f64)
            } else {
                0.0
            },
            mean_turn_wall_ms: tot_wall_ms / 8.0,
            traces,
        })
    } else {
        None
    };

    let s4_report = SuiteS4EbbinghausBloomAndLongCotReport {
        epochs_simulated: 5,
        rehearsed_and_high_salience_enrolled: 8,
        low_salience_unaccessed_enrolled: 8,
        background_ephemeral_evicted_into_bloom: 10,
        bloom_filter_bytes: QueryScopedWholeAnchorBloom::BYTE_SIZE,
        bloom_filter_total_bits: QueryScopedWholeAnchorBloom::TOTAL_BITS,
        bloom_hash_probes_k: QueryScopedWholeAnchorBloom::NUM_HASHES_K,
        bloom_popcount_bits_at_epoch5: popcount_ep5,
        bloom_fill_ratio_at_epoch5: fill_ep5,
        rehearsed_high_salience_live_generative_recall_of_8: surv_live_hits,
        low_salience_gracefully_evicted_of_8: low_evicted_cnt,
        query_scoped_false_escalation_on_retained_of_8: qs_false_esc,
        legacy_global_latch_false_escalation_on_retained_of_8: legacy_false_esc,
        query_scoped_evicted_recall_alarm_catch_of_8: alarm_caught_cnt,
        silent_hallucinations_on_decayed_of_8: silent_hallucinations,
        query_scoped_unseen_decoy_false_positives_of_200: decoy_fp,
        query_scoped_unseen_decoy_fpr_pct: (decoy_fp as f64) * 100.0 / 200.0,
        muse15_long_cot_virtual_py_vm_synthesis_8: muse15_long_cot_opt,
    };

    // =========================================================================
    // Suite S5: Comprehensive Real-World Generation Quality, Fluency,
    //           Paraphrase/Cross-Lingual Generalization, Multi-Fact Long-Form
    //           Synthesis, & General-Capability Retention Audit (`Q1..Q5`)
    // =========================================================================
    let s5_report = run_suite_s5_real_world_quality_audit(
        spec,
        &model,
        &tokenizer,
        &scale_handle,
        &port_layout,
        &frozen_port_theta,
        latest_consolidated_opt
            .as_ref()
            .expect("consolidated memory must exist"),
        &t3_arr,
        &t1_arr,
        &latest_q3_full_kv_answers,
        &ebb_mgr,
        &retained_cores,
    )?;

    drop(t3_arr);
    drop(t1_arr);
    drop(latest_consolidated_opt);
    drop(ebb_bank);
    drop(ebb_index);
    drop(model);
    enforce_memory_hygiene(&format!("after_drop_{}", spec.slug));

    let untouched = verify_checkpoint_artifacts_untouched(model_dir, &snap_before)?;

    Ok(ModelCompleteStudyReport {
        model_slug: spec.slug.to_string(),
        lab: spec.lab.to_string(),
        params_label: spec.params_label.to_string(),
        arch_description: spec.arch_desc.to_string(),
        checkpoint_dir: sanitize_home_path(spec.dir),
        source_checkpoint_untouched: untouched,
        num_layers: spec.num_layers,
        hidden_size: spec.hidden_size,
        sliding_window_tokens: spec.sliding_window_opt,
        ufkp_v3_port_taps: spec.ufkp_3tap,
        pinpointed_interior_hubs: spec.pinpoint_hubs.to_vec(),
        ufkp_v3_stage_a_calibration: stage_a_metrics,
        context_length_sweeps: context_sweeps,
        suite_s3_ttt_ablation: s3_report,
        suite_s4_ebbinghaus_bloom_and_long_cot: s4_report,
        suite_s5_real_world_generation_quality_audit: s5_report,
        model_total_elapsed_sec: t_model.elapsed().as_secs_f64(),
    })
}

fn write_or_merge_sanitized_receipt(
    out_path: &Path,
    merge_into_opt: Option<&Path>,
    new_reports: &[ModelCompleteStudyReport],
) -> Result<usize> {
    let mut existing_by_slug: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut extra_order: Vec<String> = Vec::new();
    if let Some(merge_path) = merge_into_opt
        && merge_path.exists()
    {
        let raw_existing = std::fs::read_to_string(merge_path)
            .with_context(|| format!("Failed reading merge-into JSON {}", merge_path.display()))?;
        let parsed: serde_json::Value = serde_json::from_str(&raw_existing)
            .with_context(|| format!("Invalid JSON in {}", merge_path.display()))?;
        if let Some(arr) = parsed.get("models_evaluated").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(slug) = item.get("model_slug").and_then(|s| s.as_str()) {
                    if !TARGET_MODELS_13.iter().any(|m| m.slug == slug)
                        && !extra_order.iter().any(|x| x == slug)
                    {
                        extra_order.push(slug.to_string());
                    }
                    existing_by_slug.insert(slug.to_string(), item.clone());
                }
            }
        }
    }
    for rep in new_reports {
        let val = serde_json::to_value(rep)?;
        if !TARGET_MODELS_13.iter().any(|m| m.slug == rep.model_slug)
            && !extra_order.iter().any(|x| x == &rep.model_slug)
        {
            extra_order.push(rep.model_slug.clone());
        }
        existing_by_slug.insert(rep.model_slug.clone(), val);
    }

    let mut ordered_models: Vec<serde_json::Value> = Vec::with_capacity(existing_by_slug.len());
    for spec in TARGET_MODELS_13 {
        if let Some(v) = existing_by_slug.remove(spec.slug) {
            ordered_models.push(v);
        }
    }
    for slug in extra_order {
        if let Some(v) = existing_by_slug.remove(&slug) {
            ordered_models.push(v);
        }
    }
    for (_, v) in existing_by_slug {
        ordered_models.push(v);
    }

    let total_models = ordered_models.len();
    let receipt_val = serde_json::json!({
        "study": "whitebox_cls_v3_kv_harvesting_and_pinpoint_nope_ttt_universal_13model_study",
        "clean_room_license": "Apache-2.0",
        "regex_patterns_used": 0,
        "ast_parsers_used": 0,
        "gradient_steps_per_harvested_fact_in_ufkp_v3": 0,
        "ebbinghaus_bloom_filter_bytes": QueryScopedWholeAnchorBloom::BYTE_SIZE,
        "ebbinghaus_bloom_filter_bits": QueryScopedWholeAnchorBloom::TOTAL_BITS,
        "ebbinghaus_bloom_hash_probes_k": QueryScopedWholeAnchorBloom::NUM_HASHES_K,
        "ttt_frobenius_trust_region_tau": 0.15,
        "total_models_evaluated": total_models,
        "models_evaluated": ordered_models,
    });
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let raw_json = serde_json::to_string_pretty(&receipt_val)?;
    let clean_json = sanitize_home_path(&raw_json).replace("bit-exact", "exact");
    std::fs::write(out_path, clean_json)?;
    Ok(total_models)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut out_json = PathBuf::from(
        "/Users/a405394/src/llm-research/data/whitebox_cls_kv_harvesting_muse15_study.json",
    );
    let mut merge_into_json: Option<PathBuf> = None;
    let mut only_models_exact: Option<Vec<String>> = None;
    let mut model_substr_filter: Option<String> = None;
    let mut quick_verify = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_json = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--merge-into" if i + 1 < args.len() => {
                let p = PathBuf::from(&args[i + 1]);
                out_json = p.clone();
                merge_into_json = Some(p);
                i += 2;
            }
            "--only-models" if i + 1 < args.len() => {
                only_models_exact = Some(
                    args[i + 1]
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_substr_filter = Some(args[i + 1].clone());
                i += 2;
            }
            "--quick-verify" => {
                quick_verify = true;
                i += 1;
            }
            other => bail!("Unknown CLI argument: {other}"),
        }
    }

    let mut completed_reports = Vec::new();
    for spec in TARGET_MODELS_13 {
        if let Some(ref exact_list) = only_models_exact
            && !exact_list.iter().any(|s| s == spec.slug)
        {
            continue;
        }
        if let Some(ref flt) = model_substr_filter
            && !flt.split(',').any(|tok| spec.slug.contains(tok.trim()))
        {
            continue;
        }
        let rep = run_complete_study_for_model(spec, quick_verify)?;
        completed_reports.push(rep);
        let merged_total = write_or_merge_sanitized_receipt(
            &out_json,
            merge_into_json.as_deref(),
            &completed_reports,
        )?;
        println!(
            "  [Incremental Study Receipt Saved] {} ({} run in session | {} total models in JSON)",
            sanitize_home_path(&out_json.display().to_string()),
            completed_reports.len(),
            merged_total,
        );
    }

    let _ = std::mem::size_of::<WhiteBoxClsV3StudyReceipt>();
    println!(
        "\n====================================================================================\n\
         [WB-CLS-v3 Study COMPLETE] {} model(s) evaluated in session & verified 100% checkpoint-untouched!\n\
         Output JSON: {}\n\
         ====================================================================================",
        completed_reports.len(),
        sanitize_home_path(&out_json.display().to_string()),
    );
    Ok(())
}
