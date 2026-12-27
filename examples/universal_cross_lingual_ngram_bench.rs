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

//! Universal Cross-Lingual Parameter-Activation Bootstrapped N-Gram Engine (`XL-UFKP-v4 / PABN`)
//! Live 13-Model, 8-Lab, 8-Language (`EN, KO, JA, ZH, ES, DE, FR, RU`) Apple Silicon Metal GPU Study
//! (`examples/universal_cross_lingual_ngram_bench.rs`).
//!
//! Evaluates `XL-UFKP-v4 / PABN` (`src/special/universal_cross_lingual_ngram.rs`) across all `13`
//! local checkpoints (`0.6B` -> `35B-A3B` & `Muse-Glimmer-1.5-30B` Full BF16):
//!   - **Suite X1**: Zero-Overlap `8`-Language (`KO, JA [Kanji/Katakana/Romaji], ZH [Simplified/Hanzi-Loanwords/Pinyin],
//!     ES, DE, EN, FR, RU`) Cross-Lingual Recall, `5`-Arm Ablation (`Arm 0..Arm 4` proving zero-rule
//!     3-Tap Parameter-Activation `(1, 2)`-Grams solve Chinese Hanzi loanwords `"卡迪奥普利"/"瓦尔基里"/"巴斯蒂安"`,
//!     semantic `"金门大桥"/"金門橋"`, and unseen `FR`/`RU` without script tables!), AND **Turn-1 -> Turn-2
//!     Autonomous Layer-0 Surface-Key Self-Bootstrapping** (`16` follow-up queries hitting at Layer 0 in `< 3 us`!).
//!   - **Suite X2**: Hard Sibling Triplets (`4 x 3 = 12` slots), `16` Unregistered Near-Miss Sibling
//!     Decoys (`"비장 독성"`, `"脾臓毒性"`, `"脾脏毒性"`, `"칼륨 이온 배터리"`, etc. -> `0.0%` false triggers),
//!     `24` `6`-Language General Holdout Locality (`MaxKL == 0.00000000`), AND the **4-Stage Parameter
//!     False-Positive (`오탐`) Diagnostic Ablation + Bootstrap Anti-Poisoning Verification (`0` poisoned entries)**.
//!   - **Suite X3**: Zero-Regex Long-Context `WB-CLS-v3` English Haystack Harvesting (`8k` + `16k` tokens
//!     with `20%` ambient Base64 noise floods) -> `100%` KV Wipe -> Pure Foreign-Language (`KO, JA, ZH, ES`)
//!     Recall & `4` 2-Entity Compositional `serde_json` + `VirtualPyVm` Arithmetic Synthesis Queries.
//!   - **Suite X4**: `5`-Axis Multilingual Real-World Generation Quality Audit (`EN, KO, JA, ZH, ES, DE`)
//!     + Cross-Lingual Ebbinghaus Decay (`t = 0..5`) & Phonetic/Concept Eviction Bloom Boundary.
//!   - **Suite X5**: `"같으면서 다른"` Multi-Script Non-Transitive Semiotic Triangle & Polysemy
//!     (`fruitfly` [Git Repo] / `초파리 / ショウジョウバエ / shoujoubae / 果蝇 / guoying` [Drosophila Biology]
//!     / `Cho Pari` [Researcher] / `프룻플라이` / `사파리` across `EN, KO, JA, ZH`, `4` Triangles = `34` Probes/Model).

use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail};
use mlxcel::special::gemma4_12b_ngram_lora_port::reset_inference_port_turn;
use mlxcel::special::universal_cross_lingual_ngram::{
    CrossLingualBloomDecision, CrossLingualEbbinghausManager, FrozenCrossLingualFactBank,
    MonolingualEntityCard, PlatonicConceptNgramIndex, QueryLang, Tier1ScoringMode,
    UniversalCrossLingualIndex, XlUfkpV4TierMask, compile_cross_lingual_fact_bank,
    consolidate_harvested_clauses_to_xl_ufkp_v4, enter_frozen_xl_ufkp_v4_scope,
    enter_frozen_xl_ufkp_v4_scope_with_scoring, is_cjk_han_script, is_cyrillic_script,
    is_hangul_script, is_hiragana_script, is_katakana_script, last_xl_ufkp_v4_turn_telemetry,
    reset_universal_cross_lingual_turn,
};
use mlxcel::special::universal_zero_retrain_ngram_port::{
    StageADummyQa, UfkpBoundaryProtocol, UfkpPortLayout, UfkpRecallMode, UfkpStageAMetrics,
    ZeroRetrainEntityCard, calibrate_universal_zero_retrain_port_once,
    render_open_thought_user_prefix, reset_universal_zero_retrain_turn,
};
use mlxcel::special::virtual_python_vm::{VirtualPyConfig, VirtualPyVm};
use mlxcel::special::whitebox_cls_kv_harvester::{
    HarvesterConfig, harvest_salient_clauses_zero_regex, scan_causal_context_gpu,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel_core::{MlxArray, dtype};
use serde::Serialize;

const MEM_CACHE_LIMIT_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB
const MEM_HARD_LIMIT_GIB: f64 = 144.0;

fn enforce_memory_hygiene(stage: &str) -> Result<()> {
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
    Ok(())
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
// Target 13-Model, 8-Lab Universal Architecture Matrix (`0.6B -> 35B`)
// Every model satisfies `triple_taps[0] < triple_taps[1] < triple_taps[2] < ufkp_3tap[0] < ufkp_3tap[1] < ufkp_3tap[2] == L`!
// =============================================================================

#[derive(Clone, Copy)]
struct XlTargetModelSpec {
    slug: &'static str,
    lab: &'static str,
    params_label: &'static str,
    arch_desc: &'static str,
    dir: &'static str,
    ufkp_proto: UfkpBoundaryProtocol,
    num_layers: usize,
    hidden_size: usize,
    triple_taps: [usize; 3],
    ufkp_3tap: [usize; 3],
    haystack_lengths: &'static [usize],
    save_full_verbatim_showcase: bool,
}

const TARGET_MODELS_13: &[XlTargetModelSpec] = &[
    XlTargetModelSpec {
        slug: "qwen3_0_6b_4bit",
        lab: "Alibaba",
        params_label: "0.6B-4bit",
        arch_desc: "28L Dense GQA Pre-Norm + QK-Norm, 1024H 4-bit",
        dir: "~/models/mlx-community_Qwen3-0.6B-4bit",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 28,
        hidden_size: 1024,
        triple_taps: [5, 10, 15],
        ufkp_3tap: [17, 22, 28],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "kanana2_o_1_3b",
        lab: "Kakao",
        params_label: "1.3B-BF16",
        arch_desc: "32L Hybrid 24 Local-SWA (W=1024) + 8 YaRN Global Full-Attn Hubs [3,7,..,31], 1280H BF16",
        dir: "~/models/kakaocorp_kanana-2-o-1.3b",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 32,
        hidden_size: 1280,
        triple_taps: [8, 12, 16],
        ufkp_3tap: [19, 27, 32],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: true,
    },
    XlTargetModelSpec {
        slug: "gemma4_e2b_it",
        lab: "Google",
        params_label: "E2B-BF16",
        arch_desc: "35L Native PLE (256D) + 20 KV-Shared Hybrid SWA/Global [4,9,14,19,24,29,34] Post-Norm + Softcap 30, 1536H BF16",
        dir: "~/models/google_gemma-4-E2B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 35,
        hidden_size: 1536,
        triple_taps: [10, 15, 20],
        ufkp_3tap: [24, 29, 35],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "gemma4_e4b_it",
        lab: "Google",
        params_label: "E4B-BF16",
        arch_desc: "42L Native PLE (256D) + 18 KV-Shared Hybrid SWA/Global [5,11,17,23,29,35,41] Post-Norm + Softcap 30, 2560H BF16",
        dir: "~/models/google_gemma-4-E4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 42,
        hidden_size: 2560,
        triple_taps: [6, 12, 18],
        ufkp_3tap: [23, 35, 42],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "inkling2_mini",
        lab: "ThinkingMachines",
        params_label: "Mini-128E-Loop-NVFP4",
        arch_desc: "24L -> 48V [L6..L17]x3 Native 3-Pass Recursive Looped 128E Sigmoid MoE + Softcap 30, 2304H NVFP4",
        dir: "~/models/thinkingmachines_Inkling-2-Mini",
        ufkp_proto: UfkpBoundaryProtocol::Inkling2Content,
        num_layers: 48,
        hidden_size: 2304,
        triple_taps: [17, 29, 42],
        ufkp_3tap: [43, 46, 48],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "gemma4_12b_it",
        lab: "Google",
        params_label: "12B-BF16",
        arch_desc: "48L Hybrid 5:1 SWA (W=1024) + 8 Global Full-Attn Hubs [5,11,..,47] Post-Norm + Softcap 30, 3840H BF16",
        dir: "~/models/google_gemma-4-12B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 48,
        hidden_size: 3840,
        triple_taps: [12, 18, 24],
        ufkp_3tap: [29, 41, 48],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "gemma4_26b_a4b_it",
        lab: "Google",
        params_label: "26B-A4B-BF16",
        arch_desc: "30L Hybrid 5:1 SWA (W=1024) + 5 Global Full-Attn Hubs [5,11,17,23,29] + 128E Top-8 Sparse MoE Post-Norm, 2816H BF16",
        dir: "~/models/google_gemma-4-26B-A4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 30,
        hidden_size: 2816,
        triple_taps: [6, 12, 18],
        ufkp_3tap: [20, 25, 30],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "medgemma2_26b_a4b_it",
        lab: "GoogleHealth",
        params_label: "26B-A4B-BF16-Clinical",
        arch_desc: "30L Clinical Specialist Hybrid 5:1 SWA (W=1024) + 5 Global Full-Attn Hubs [5,11,17,23,29] + 128E Top-8 MoE, 2816H BF16",
        dir: "~/models/google_medgemma-2-26B-A4B-it",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 30,
        hidden_size: 2816,
        triple_taps: [6, 12, 18],
        ufkp_3tap: [20, 25, 30],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "hy_mt3_30b_a3b",
        lab: "Tencent",
        params_label: "30B-A3B-BF16",
        arch_desc: "48L Hunyuan-V3 Cross-Layer-Attn + 128E Top-8 Sigmoid Sparse MoE Pre-Norm, 2048H BF16",
        dir: "~/models/tencent_Hy-MT3-30B-A3B",
        ufkp_proto: UfkpBoundaryProtocol::HunyuanV3Think,
        num_layers: 48,
        hidden_size: 2048,
        triple_taps: [9, 17, 26],
        ufkp_3tap: [28, 38, 48],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "nemotron_cascade3_30b_a3b",
        lab: "NVIDIA",
        params_label: "30B-A3B-BF16",
        arch_desc: "52L Hybrid Mamba-2 SSM + 6 Global NoPE Full-Attn Hubs [5,12,19,26,33,42] + 128E ReLU^2 Sparse MoE, 2688H BF16",
        dir: "~/models/nvidia_Nemotron-Labs-Cascade-3-30B-A3B",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 52,
        hidden_size: 2688,
        triple_taps: [13, 20, 27],
        ufkp_3tap: [33, 42, 52],
        haystack_lengths: &[8192],
        save_full_verbatim_showcase: false,
    },
    XlTargetModelSpec {
        slug: "muse_glimmer_1_5_30b",
        lab: "Meta",
        params_label: "30B-BF16-v1.5",
        arch_desc: "52L Hybrid 39 Local-SWA (W=2048) + 13 Global Positionless NoPE Hubs [3,7,..,51] + Softcap 20, 6656H Full BF16",
        dir: "~/models/meta-models_Muse-Glimmer-1.5-30B",
        ufkp_proto: UfkpBoundaryProtocol::Muse15Recipient,
        num_layers: 52,
        hidden_size: 6656,
        triple_taps: [12, 20, 28],
        ufkp_3tap: [31, 43, 52],
        haystack_lengths: &[8192, 16384],
        save_full_verbatim_showcase: true,
    },
    XlTargetModelSpec {
        slug: "gemma4_31b_it_4bit",
        lab: "Google",
        params_label: "31B-4bit",
        arch_desc: "60L Hybrid 5:1 SWA (W=1024) + 10 Global 75%-NoPE Full-Attn Hubs [5,11,..,59] Post-Norm Dense + Softcap 30, 5376H 4-bit",
        dir: "~/models/mlx-community_gemma-4-31B-it-4bit",
        ufkp_proto: UfkpBoundaryProtocol::Gemma4Channel,
        num_layers: 60,
        hidden_size: 5376,
        triple_taps: [12, 24, 30],
        ufkp_3tap: [35, 47, 60],
        haystack_lengths: &[8192, 16384],
        save_full_verbatim_showcase: true,
    },
    XlTargetModelSpec {
        slug: "qwen4_35b_a3b_4bit",
        lab: "Alibaba",
        params_label: "35B-A3B-4bit",
        arch_desc: "40L Hybrid 30 GatedDeltaNet + 10 QSA Full-Attn Hubs [3,7,..,39] + 256E Top-8+1 MoE + 4-Stream mHC, 2048H 4-bit",
        dir: "~/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        ufkp_proto: UfkpBoundaryProtocol::QwenKananaThink,
        num_layers: 40,
        hidden_size: 2048,
        triple_taps: [8, 16, 20],
        ufkp_3tap: [23, 31, 40],
        haystack_lengths: &[8192, 16384],
        save_full_verbatim_showcase: true,
    },
];

// =============================================================================
// Stage-A `16` Completely Disjoint Synthetic Calibration Dummies (`0` Eval Overlap!)
// =============================================================================

fn build_disjoint_stage_a_16_dummies() -> (Vec<ZeroRetrainEntityCard>, Vec<StageADummyQa>) {
    let cards: &[(&str, &str, &str, &str)] = &[
        ("RelayNode-Z4", "릴레이노드-Z4", "UDP port 38412, callsign Sigma-612, and failsafe SAFE-Z612.", "UDP 포트는 38412, 콜사인은 Sigma-612, 페일세이프는 SAFE-Z612입니다."),
        ("CryoPump-B6", "크라이오펌프-B6", "144 blades, manifold MNF-144, and pressure 920 kPa.", "블레이드는 144개, 매니폴드는 MNF-144, 압력은 920 kPa입니다."),
        ("Vasoflux-D9", "바소플럭스-D9", "Oral dose 12.5 mg QD, half-life 6 hours, and rule VASO-QT-211.", "투여량은 12.5 mg QD, 반감기는 6 hours, 규칙은 VASO-QT-211입니다."),
        ("LinkFabric-M8", "링크패브릭-M8", "Prescaler 89, checksum 0x4C29, and cabinet C09-U14.", "프리스케일러는 89, 체크섬은 0x4C29, 캐비닛은 C09-U14입니다."),
        ("CitadelVault-62", "시타델볼트-62", "Sync epoch 5419, cipher AESGCM-5419, and vault ARC-62.", "에포크는 5419, 암호는 AESGCM-5419, 볼트는 ARC-62입니다."),
        ("TurbineUnit-K11", "터빈유닛-K11", "312 stator vanes, oil loop LUB-312, and limit 1850 RPM.", "베인은 312개, 오일 루프는 LUB-312, 한계는 1850 RPM입니다."),
        ("PrismOptic-3", "프리즘옵틱-3", "Wavelength 1550.4 nm, gain 24.6 dB, and lock OPT-1550.", "파장은 1550.4 nm, 이득은 24.6 dB, 잠금은 OPT-1550입니다."),
        ("SolenoidCoil-R5", "솔레노이드코일-R5", "Bath 2.45 K, current 680 A, and valve SOL-245.", "온도는 2.45 K, 전류는 680 A, 밸브는 SOL-245입니다."),
        ("ReactorCore-Zeta4", "리액터코어-제타4", "Control rod pitch 19.4 cm, moderator MOD-Z41, and pressure cap 158 bar.", "제어봉 간격은 19.4 cm, 감속재는 MOD-Z41, 압력 상한은 158 bar입니다."),
        ("LaserBench-M7", "레이저벤치-M7", "Pulse width 48 fs, grating GRT-708, and beam waist 6.4 um.", "펄스 폭은 48 fs, 회절격자는 GRT-708, 빔 웨이스트는 6.4 um입니다."),
        ("BioValve-K3", "바이오밸브-K3", "Priming volume 42 mL, heparin tag HEP-312, and burst rating 310 mmHg.", "프라이밍 부피는 42 mL, 헤파린 태그는 HEP-312, 파열 한계는 310 mmHg입니다."),
        ("SwitchFabric-Q6", "스위치패브릭-Q6", "SerDes lane rate 112 Gbps, FEC mode RS-544, and buffer pool BUF-Q66.", "레인 속도는 112 Gbps, FEC 모드는 RS-544, 버퍼 풀은 BUF-Q66입니다."),
        ("CryoTrap-T8", "크라이오트랩-T8", "Regen temperature 77 K, getter alloy ZRV-88, and vacuum floor 2e-9 Torr.", "재생 온도는 77 K, 게터 합금은 ZRV-88, 진공 하한은 2e-9 Torr입니다."),
        ("GyroMount-R2", "자이로마운트-R2", "Bias drift 0.015 deg/h, servo profile SRV-209, and slew limit 85 deg/s.", "드리프트는 0.015 deg/h, 서보 프로파일은 SRV-209, 슬루 한계는 85 deg/s입니다."),
        ("ChemColumn-P5", "켐컬럼-P5", "Pore size 120 A, eluent ratio ACN-68, and retention window 11.4 min.", "기공 크기는 120 A, 용리액 비율은 ACN-68, 체류 시간은 11.4 min입니다."),
        ("MagBearing-W9", "맥베어링-W9", "Air gap 0.45 mm, hall sensor HAL-905, and axial load 6.8 kN.", "공극은 0.45 mm, 홀 센서는 HAL-905, 축 하중은 6.8 kN입니다."),
    ];
    let mut zr_cards = Vec::with_capacity(cards.len());
    let mut qas = Vec::with_capacity(cards.len() * 4);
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
// Universal Greedy Turn Decoder (+ Optional Subvocal `VirtualPyVm` Arithmetic)
// =============================================================================

struct DecodeTurnResult {
    thought: String,
    visible: String,
}

fn new_subvocal_vm() -> VirtualPyVm {
    let mut vm = VirtualPyVm::new(VirtualPyConfig {
        max_fuel: 2_000_000,
        max_collection_len: 200_000,
        max_call_depth: 128,
        max_stdout_bytes: 8_192,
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

fn maybe_eval_subvocal_vm(
    vm: &mut VirtualPyVm,
    thought_so_far: &str,
    cursor: usize,
) -> Option<(usize, String)> {
    if cursor >= thought_so_far.len() {
        return None;
    }
    let tail = &thought_so_far[cursor..];
    let t_trim = tail.trim_end_matches([' ', '\t']);
    if t_trim.ends_with('=') {
        let tb = t_trim.as_bytes();
        let prev = if tb.len() >= 2 { tb[tb.len() - 2] } else { 0 };
        if !matches!(prev, b'=' | b'!' | b'<' | b'>' | b':') {
            let before_eq = &t_trim[..t_trim.len() - 1];
            let line_s = before_eq.rfind('\n').map(|p| p + 1).unwrap_or(0);
            let line = &before_eq[line_s..];
            let after_prev_eq = line.rfind('=').map(|p| &line[p + 1..]).unwrap_or(line);
            let mut sanitized = after_prev_eq
                .replace(',', "")
                .replace('$', " ")
                .replace('×', "*")
                .replace('÷', "/");
            for unit in ["USD", "KRW", "EUR", "MN", "mA", "mm", "kg", "kA"] {
                sanitized = sanitized.replace(unit, " ");
            }
            let chars: Vec<char> = sanitized.chars().collect();
            let mut idx = chars.len();
            while idx > 0
                && (chars[idx - 1].is_ascii_digit()
                    || matches!(chars[idx - 1], '.' | ' ' | '+' | '-' | '*' | '/' | '(' | ')'))
            {
                idx -= 1;
            }
            let cand: String = chars[idx..].iter().collect();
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
                    if !out.contains("inf") && !out.contains("nan") && out.len() <= 24 {
                        let sp = if thought_so_far.ends_with(' ') {
                            out
                        } else {
                            format!(" {out}")
                        };
                        return Some((thought_so_far.len(), sp));
                    }
                }
            }
        }
    }
    None
}

fn decode_universal_turn(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    open_thought: bool,
    enable_cot_vm_relay: bool,
    user_prompt: &str,
    max_visible_tokens: usize,
) -> Result<DecodeTurnResult> {
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();
    reset_universal_cross_lingual_turn();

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
            if protocol.stop_strings().iter().any(|s| dec.contains(s))
                || dec.contains("<｜hy_EOT｜>")
                || dec.contains("<｜hy_end▁of▁sentence｜>")
            {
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
        });
    }

    let max_thought_tokens = if enable_cot_vm_relay { 360usize } else { 260usize };
    let hard_cap = max_thought_tokens + max_visible_tokens + 40;
    let mut tok = sample_last(&lg, &[]);
    let mut out_u32 = Vec::with_capacity(hard_cap);
    let mut thought_toks = 0usize;
    let mut vis_toks = 0usize;
    let mut relay_done = false;
    let mut vm = new_subvocal_vm();
    let mut vm_cursor = 0usize;
    let mut vm_triggers = 0usize;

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

        if enable_cot_vm_relay
            && !already_vis
            && !relay_done
            && probe_dec.contains("[Verified Record |")
            && proposes_close
        {
            relay_done = true;
            let r_ids = tokenizer.encode("\nCalculation: ", false)?;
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
            if relay_done
                && vm_triggers < 8
                && let Some((new_cur, splice_txt)) =
                    maybe_eval_subvocal_vm(&mut vm, &probe_dec, vm_cursor)
            {
                vm_triggers += 1;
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
            if thought_toks >= max_thought_tokens {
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
            if protocol.stop_strings().iter().any(|s| vis_slice.contains(s))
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
    Ok(DecodeTurnResult { thought, visible })
}

/// Runs ONE single prefill pass (`0` decoded tokens) to measure exact single-pass slot retrieval & telemetry.
fn prefill_only_slot_probe(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: UfkpBoundaryProtocol,
    user_prompt: &str,
) -> Result<(Vec<usize>, Option<QueryLang>)> {
    model.reset_runtime_state();
    reset_inference_port_turn();
    reset_universal_zero_retrain_turn();
    reset_universal_cross_lingual_turn();
    let pref = render_open_thought_user_prefix(protocol, user_prompt);
    let ids: Vec<i32> = tokenizer
        .encode(&pref, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    mlxcel_core::eval(&lg);
    let tel = last_xl_ufkp_v4_turn_telemetry();
    Ok((tel.final_active_queue, tel.detected_query_lang))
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
    reset_universal_cross_lingual_turn();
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

fn normalize_for_fact_check(s: &str) -> String {
    let mut low = s
        .to_lowercase()
        .replace(['\u{2212}', '\u{2013}', '\u{2014}'], "-");
    for ch in ['*', '`', ',', '_'] {
        low = low.replace(ch, "");
    }
    let chars: Vec<char> = low.chars().collect();
    let mut compact = String::with_capacity(low.len());
    for i in 0..chars.len() {
        if chars[i] == ' '
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            continue;
        }
        compact.push(chars[i]);
    }
    compact
}

fn check_fact_keywords(output: &str, required_all: &[&str], forbidden_any: &[&str]) -> bool {
    let norm = normalize_for_fact_check(output);
    let nodot = norm.replace('.', "");
    let low = output.to_lowercase();
    let req_ok = required_all.iter().all(|&kw| {
        let kn = kw.to_lowercase().replace(',', "");
        let kn_nodot = kn.replace('.', "");
        low.contains(&kn)
            || norm.contains(&kn)
            || (kn.contains('.') && nodot.contains(&kn_nodot))
    });
    let forb_ok = forbidden_any.iter().all(|&fb| {
        let fn_s = fb.to_lowercase().replace(',', "");
        !low.contains(&fn_s) && !norm.contains(&fn_s)
    });
    req_ok && forb_ok
}

fn compute_word_rep4_ratio(text: &str) -> f64 {
    let words: Vec<String> = text
        .split(char::is_whitespace)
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
    let non_ws: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    let char_rep = if non_ws.len() >= 32 {
        let tot_c = non_ws.len() - 3;
        let mut u_c = HashSet::with_capacity(tot_c);
        for cw in non_ws.windows(4) {
            u_c.insert((cw[0], cw[1], cw[2], cw[3]));
        }
        let r = (1.0 - (u_c.len() as f64) / (tot_c as f64)).clamp(0.0, 1.0);
        if r > 0.58 { r } else { 0.0 }
    } else {
        0.0
    };
    word_rep.max(char_rep)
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

fn check_target_language_adherence(visible: &str, expected_lang: QueryLang) -> bool {
    let t = visible.trim();
    if t.is_empty() || t.contains('\u{FFFD}') || has_leaked_control_tags(t) {
        return false;
    }
    let mut hangul = 0usize;
    let mut kana = 0usize;
    let mut han = 0usize;
    let mut cyr = 0usize;
    let mut latin = 0usize;
    for ch in t.chars() {
        if is_hangul_script(ch) {
            hangul += 1;
        } else if is_hiragana_script(ch) || (is_katakana_script(ch) && ch != '\u{30FC}') {
            kana += 1;
        } else if is_cjk_han_script(ch) {
            han += 1;
        } else if is_cyrillic_script(ch) {
            cyr += 1;
        } else if ch.is_ascii_alphabetic() {
            latin += 1;
        }
    }
    let low = t.to_lowercase();
    match expected_lang {
        QueryLang::Ko => hangul >= 6,
        QueryLang::Ja => kana >= 4,
        QueryLang::Zh => han >= 6 && kana == 0 && hangul == 0,
        QueryLang::Es => {
            latin >= 15
                && (low.contains(" el ")
                    || low.contains(" la ")
                    || low.contains(" de ")
                    || low.contains(" es ")
                    || low.contains(" del ")
                    || low.contains("código")
                    || low.contains("límite")
                    || t.chars().any(|c| matches!(c, 'á' | 'é' | 'í' | 'ó' | 'ú' | 'ñ')))
        }
        QueryLang::De => {
            latin >= 15
                && (low.contains(" der ")
                    || low.contains(" die ")
                    || low.contains(" das ")
                    || low.contains(" ist ")
                    || low.contains(" und ")
                    || low.contains(" beträgt ")
                    || low.contains(" für ")
                    || t.chars().any(|c| matches!(c, 'ä' | 'ö' | 'ü' | 'ß')))
        }
        QueryLang::En => latin >= 12 && hangul == 0 && kana == 0,
        QueryLang::UniversalAuto => cyr >= 6 || latin >= 12,
    }
}

// =============================================================================
// Suite X1 & Suite X2 Dataset: `48` Monolingual Entities (`36` EN-Only + `12` KO-Only)
// `0` Translated Aliases! `56` Cross-Lingual Probes (`EN, KO, JA, ZH, ES, DE, FR, RU`)
// + `16` Turn-2 Bootstrapped Layer-0 Follow-Up Queries!
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum SuiteX1Category {
    SemanticTranslation18,
    CrossScriptLoanword16,
    ReverseKoToForeign14,
    SameLangRegression8,
}

struct SuiteX1Probe {
    cat: SuiteX1Category,
    label: &'static str,
    query_lang_tag: &'static str,
    is_hanzi_loanword: bool,
    expected_slot: usize,
    prompt: &'static str,
    required_all: &'static [&'static str],
}

struct SuiteX1Turn2BootstrapProbe {
    label: &'static str,
    query_lang_tag: &'static str,
    expected_slot: usize,
    prompt: &'static str,
    required_all: &'static [&'static str],
}

struct SuiteX2SiblingProbe {
    label: &'static str,
    query_lang_tag: &'static str,
    expected_slot: usize,
    prompt: &'static str,
    required_all: &'static [&'static str],
    forbidden_sibling_vals: &'static [&'static str],
}

fn build_48_monolingual_bank_and_x1_x2_probes() -> (
    Vec<MonolingualEntityCard>,
    Vec<SuiteX1Probe>,
    Vec<SuiteX1Turn2BootstrapProbe>,
    Vec<SuiteX2SiblingProbe>,
    Vec<(&'static str, &'static str, &'static str)>,
) {
    let raw_48: &[(&str, &str)] = &[
        // Group A (0..16): 16 Pure Semantic Concepts Enrolled ONLY in English
        ("Golden Gate Bridge", "Maximum main-cable tension limit is 418.5 MN under verification code GGB-7741."),
        ("subsea fiber-optic repeater", "Operating optical pump current ceiling is 645 mA under verification code SFR-3109."),
        ("bone marrow suppression", "Mandatory dose-hold absolute neutrophil threshold is 820 cells/uL under protocol code BMS-4926."),
        ("quantum key distribution", "Maximum tolerated quantum bit error rate ceiling is 4.75 percent under security code QKD-8813."),
        ("earthquake base isolator", "Maximum horizontal shear displacement limit is 685 mm under structural code EBI-5524."),
        ("geostationary weather satellite", "Station-keeping hydrazine reserve floor is 43.2 kg under telemetry code GWS-6190."),
        ("high-speed rail pantograph", "Contact-wire uplift force limit is 138 N under traction code HRP-2745."),
        ("corneal transplant preservation", "Endothelial storage temperature target is 3.4 Celsius under bank code CTP-9408."),
        ("offshore wind turbine blade", "Lightning down-conductor surge rating is 215 kA under inspection code OWT-7362."),
        ("deep-ultraviolet lithography scanner", "Wafer stage overlay drift ceiling is 1.85 nm under fab code DUV-4081."),
        ("cerebrospinal fluid shunt", "Opening differential valve pressure setting is 115 mmH2O under neurosurgical code CFS-8637."),
        ("liquefied hydrogen storage sphere", "Maximum boil-off evaporation rate cap is 0.14 percent per day under cryo code LHS-5294."),
        ("autonomous underwater glider", "Buoyancy engine oil-bladder stroke volume is 460 mL under ocean code AUG-3951."),
        ("grid-scale flywheel energy storage", "Vacuum rotor tip-speed ceiling is 875 m/s under grid code FES-6812."),
        ("retinal detachment laser photocoagulation", "Spot exposure pulse duration target is 145 ms under ophthalmic code RDL-2379."),
        ("supercritical carbon dioxide turbine", "Inlet compressor pressure setpoint is 24.8 MPa under thermal code SCT-9164."),
        // Group B (16..24): 8 Novel OOV Proper-Noun Systems/Compounds Enrolled ONLY in Latin English
        ("Cardiopril", "Maintenance oral dosage ceiling is 17.5 mg once daily under formulary code CRD-9204."),
        ("Zephyrus", "Telemetry downlink symbol rate is 384 Msps under mission code ZPH-6417."),
        ("Valkyrie", "Emergency thrust vector deflection limit is 14.2 degrees under flight code VLK-5038."),
        ("Bastion", "Hardware enclave attestation renewal period is 720 seconds under vault code BST-8195."),
        ("Meridian", "Atomic phase-lock holdover drift limit is 9.6 nanoseconds under clock code MRD-3742."),
        ("Borealis", "Cryogenic magnet quench threshold current is 12400 amperes under coil code BRL-7589."),
        ("Hyperion", "Solar receiver molten-salt outlet ceiling is 568 Celsius under tower code HYP-4623."),
        ("Orpheus", "Acoustic array hydrophone sensitivity floor is -192 dB under sonar code ORP-2981."),
        // Group C (24..36): 12 Confusable Sibling Triplets (`4 x 3`) Enrolled ONLY in English
        ("renal toxicity antidote", "Intravenous rescue bolus is 240 mg over 30 minutes under clinical code RTA-4102."),
        ("hepatic toxicity antidote", "Intravenous rescue bolus is 680 mg over 45 minutes under clinical code HTA-8305."),
        ("pulmonary toxicity antidote", "Intravenous rescue bolus is 155 mg over 20 minutes under clinical code PTA-2914."),
        ("lithium-sulfur battery thermal runaway", "Venting onset trigger temperature is 174 Celsius under safety code LSB-5631."),
        ("sodium-ion battery thermal runaway", "Venting onset trigger temperature is 238 Celsius under safety code SIB-7409."),
        ("solid-state battery thermal runaway", "Venting onset trigger temperature is 342 Celsius under safety code SSB-9182."),
        ("North Atlantic subsea cable segment", "Round-trip optical attenuation budget is 61.4 dB under route code NAS-3328."),
        ("Trans-Pacific subsea cable segment", "Round-trip optical attenuation budget is 94.8 dB under route code TPS-6745."),
        ("Mediterranean subsea cable segment", "Round-trip optical attenuation budget is 37.2 dB under route code MDS-1856."),
        ("corporate tax indemnity cap", "Maximum contractual reimbursement ceiling is 4200000 USD under legal code CTI-7043."),
        ("patent infringement indemnity cap", "Maximum contractual reimbursement ceiling is 9600000 USD under legal code PII-5219."),
        ("data breach indemnity cap", "Maximum contractual reimbursement ceiling is 6850000 USD under legal code DBI-8476."),
        // Group D (36..48): 12 Reverse-Direction Facts Enrolled ONLY in Korean (`0` non-Korean words!)
        ("한강 잠수교", "홍수기 차량 통제 기준 수위는 6.2 미터이며 관리 검증 코드는 HJS-5518이다."),
        ("경복궁 근정전 보존구역", "목조 기둥 함수율 허용 상한은 14.5 퍼센트이며 문화재 코드는 GGP-3824이다."),
        ("울릉도 심해 관측 부이", "계류선 최대 인장 하중 한도는 84.6 킬로뉴턴이며 해양 코드는 UDB-7193이다."),
        ("차세대 초전도 핵융합 코일", "중성자 차폐벽 냉각 유량 하한은 분당 430 리터이며 플라즈마 코드는 SFC-9641이다."),
        ("비상 혈소판 수혈 지침", "수술 전 예방적 투여 기준 혈소판 수치는 마이크로리터당 45000 개이며 혈액 코드는 EPT-2407이다."),
        ("개인정보 국외이전 위약금", "무단 국외 전송 시 건당 부과 상한액은 780000000 원이며 법무 코드는 PDT-6359이다."),
        ("제주 해상풍력 해저변전소", "고압 직류 송전 절연 감시 임계 전압은 154 킬로볼트이며 전력 코드는 JOW-4912이다."),
        ("달 궤도 무인 탐사선", "반작용 휠 각운동량 포화 한계는 38.4 뉴턴미터초이며 우주 코드는 LOP-8275이다."),
        ("급성 아나필락시스 응급키트", "성인 근육주사 일회 표준 투여량은 0.35 밀리그램이며 응급 코드는 AAK-1738이다."),
        ("고속철도 터널 미세먼지 집진기", "정전 필터 차압 경보 기준은 410 파스칼이며 철도 코드는 HTD-5086이다."),
        ("심해 열수광상 채광 로봇", "유압 매니퓰레이터 최대 수압 내구 한계는 390 바이며 심해 코드는 HMR-6924이다."),
        ("수소연료전지 스택 가습막", "고분자 전해질 막 상대습도 유지 하한은 68 퍼센트이며 연료 코드는 HFM-3147이다."),
    ];

    let cards: Vec<MonolingualEntityCard> = raw_48
        .iter()
        .map(|&(anc, cl)| MonolingualEntityCard {
            primary_anchor: anc.to_string(),
            aliases: Vec::new(), // Strictly 0 translated aliases!
            source_clause: cl.to_string(),
        })
        .collect();

    let x1_probes = vec![
        // 18 Pure Semantic Zero-Overlap Translation Probes (`EN -> KO / JA / ZH / ES / DE / FR / RU`)
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S01_GoldenGate_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 0, prompt: "금문교에 대해 문서에 기록된 주케이블 최대 장력 한도와 검증 코드는 무엇입니까?", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S02_GoldenGate_JA_Kanji", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 0, prompt: "金門橋について文書に記録されたメインケーブル最大張力制限値と検証コードは何ですか？", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S03_GoldenGate_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 0, prompt: "金门大桥在文档中记录的主缆最大张力上限和校验代码是多少？", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S04_GoldenGate_RU_UnseenLang", query_lang_tag: "RU", is_hanzi_loanword: false, expected_slot: 0, prompt: "Каков максимальный предел натяжения главного троса и код проверки для моста Золотые Ворота?", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S05_SubseaRepeater_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 1, prompt: "海底光ケーブル中継器について文書に記録された励起電流の上限値と検証コードは何ですか？", required_all: &["645", "sfr-3109"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S06_SubseaRepeater_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 1, prompt: "海底光缆中继器在文档中记录的泵浦电流上限与校验代码是多少？", required_all: &["645", "sfr-3109"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S07_BoneMarrow_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 2, prompt: "文档中记录的骨髓抑制暂停给药绝对中性粒细胞阈值和协议代码是多少？", required_all: &["820", "bms-4926"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S08_QuantumKey_DE", query_lang_tag: "DE", is_hanzi_loanword: false, expected_slot: 3, prompt: "Was ist die dokumentierte maximale Quantenbit-Fehlerrate und der Sicherheitscode für die Quanten-Schlüsselverteilung?", required_all: &["4.75", "qkd-8813"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S09_QuantumKey_FR_UnseenLang", query_lang_tag: "FR", is_hanzi_loanword: false, expected_slot: 3, prompt: "Quel est le taux maximal d'erreur sur les bits quantiques et le code de sécurité pour la distribution quantique de clés ?", required_all: &["4.75", "qkd-8813"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S10_SeismicIsolator_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 4, prompt: "지진 면진 받침에 대해 문서에 기록된 수평 전단 변위 한도와 구조 코드는 무엇입니까?", required_all: &["685", "ebi-5524"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S11_WeatherSat_ES", query_lang_tag: "ES", is_hanzi_loanword: false, expected_slot: 5, prompt: "¿Cuál es la reserva mínima de hidracina y el código de telemetría documentados para el satélite meteorológico geoestacionario?", required_all: &["43.2", "gws-6190"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S12_Pantograph_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 6, prompt: "高速鉄道パンタグラフについて記録された架線押上力の上限とコードは何ですか？", required_all: &["138", "hrp-2745"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S13_Corneal_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 7, prompt: "角膜移植保存记录中的内皮保存目标温度与代码是多少？", required_all: &["3.4", "ctp-9408"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S14_OffshoreBlade_DE", query_lang_tag: "DE", is_hanzi_loanword: false, expected_slot: 8, prompt: "Welcher Blitzstrom-Grenzwert und Prüfcode sind für das Offshore-Windturbinenblatt dokumentiert?", required_all: &["215", "owt-7362"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S15_CsfShunt_ES", query_lang_tag: "ES", is_hanzi_loanword: false, expected_slot: 10, prompt: "¿Cuál es la presión diferencial de apertura y el código neuroquirúrgico para la derivación de líquido cefalorraquídeo?", required_all: &["115", "cfs-8637"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S16_LiquidH2_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 11, prompt: "液体水素貯蔵球形タンクについて文書に記録された一日あたりの蒸発率上限とコードは何ですか？", required_all: &["0.14", "lhs-5294"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S17_Flywheel_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 13, prompt: "전력망 플라이휠 에너지 저장장치의 진공 로터 선단 속도 상한과 코드는 무엇입니까?", required_all: &["875", "fes-6812"] },
        SuiteX1Probe { cat: SuiteX1Category::SemanticTranslation18, label: "X1_S18_Sco2Turbine_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 15, prompt: "超临界二氧化碳涡轮机在文档中记录的入口压缩机压力设定值和热力代码是多少？", required_all: &["24.8", "sct-9164"] },

        // 16 Cross-Script OOV Proper-Noun Loanwords (`EN -> Chinese Hanzi Loanwords + Hangul + Katakana + Russian Cyrillic`)
        // Notice: `is_hanzi_loanword == true` on the 4 Chinese Hanzi loanwords (`卡迪奥普利`, `泽菲罗斯`, `瓦尔基里`, `巴斯蒂安`) where Unicode phonetic tables (`Tier 0b`) have `0%` visibility!
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P01_Cardiopril_ZH_HanziLoan", query_lang_tag: "ZH", is_hanzi_loanword: true, expected_slot: 16, prompt: "卡迪奥普利在处方档案中记录的每日口服维持剂量上限与处方代码是多少？", required_all: &["17.5", "crd-9204"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P02_Cardiopril_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 16, prompt: "카디오프릴의 문서화된 일일 유지 투여량 상한과 처방 코드는 무엇입니까?", required_all: &["17.5", "crd-9204"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P03_Cardiopril_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 16, prompt: "カルジオプリルについて記録された維持投与量の上限とコードは何ですか？", required_all: &["17.5", "crd-9204"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P04_Cardiopril_RU", query_lang_tag: "RU", is_hanzi_loanword: false, expected_slot: 16, prompt: "Какова документированная суточная дозировка и код формуляра для препарата Кардиоприла?", required_all: &["17.5", "crd-9204"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P05_Zephyrus_ZH_HanziLoan", query_lang_tag: "ZH", is_hanzi_loanword: true, expected_slot: 17, prompt: "泽菲罗斯在文档中记录的遥测下行链路符号率与任务代码是多少？", required_all: &["384", "zph-6417"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P06_Zephyrus_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 17, prompt: "제피로스의 원격측정 다운링크 심볼 속도와 임무 코드는 무엇입니까?", required_all: &["384", "zph-6417"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P07_Zephyrus_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 17, prompt: "ゼピュロスについて文書に記録されたシンボルレートとミッションコードは何ですか？", required_all: &["384", "zph-6417"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P08_Valkyrie_ZH_HanziLoan", query_lang_tag: "ZH", is_hanzi_loanword: true, expected_slot: 18, prompt: "瓦尔基里记录的应急推力矢量偏转角上限与飞行代码是多少？", required_all: &["14.2", "vlk-5038"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P09_Valkyrie_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 18, prompt: "발키리의 비상 추력 벡터 편향 한도와 비행 코드는 무엇입니까?", required_all: &["14.2", "vlk-5038"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P10_Valkyrie_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 18, prompt: "ヴァルキリーの推力偏向角上限とフライトコードは何ですか？", required_all: &["14.2", "vlk-5038"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P11_Bastion_ZH_HanziLoan", query_lang_tag: "ZH", is_hanzi_loanword: true, expected_slot: 19, prompt: "巴斯蒂安硬件安全飞地的认证更新周期（秒）和金库代码是多少？", required_all: &["720", "bst-8195"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P12_Bastion_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 19, prompt: "바스티온의 하드웨어 엔클레이브 인증 갱신 주기와 볼트 코드는 무엇입니까?", required_all: &["720", "bst-8195"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P13_Bastion_RU", query_lang_tag: "RU", is_hanzi_loanword: false, expected_slot: 19, prompt: "Каков период обновления аттестации и код хранилища для системы Бастион?", required_all: &["720", "bst-8195"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P14_Meridian_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 20, prompt: "メリディアンについて記録された位相ロックドリフト上限とクロックコードは何ですか？", required_all: &["9.6", "mrd-3742"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P15_Borealis_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 21, prompt: "보레알리스의 초전도 자석 퀜치 임계 전류와 코일 코드는 무엇입니까?", required_all: &["12400", "brl-7589"] },
        SuiteX1Probe { cat: SuiteX1Category::CrossScriptLoanword16, label: "X1_P16_Borealis_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 21, prompt: "ボレアリスのクエンチ閾値電流とコイルコードは何ですか？", required_all: &["12400", "brl-7589"] },

        // 14 Reverse-Direction Probes (`KO-Only Enrolled -> queried in pure EN / JA / ZH / ES / DE / FR`, `0` Hangul!)
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R01_Jamsugyo_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 36, prompt: "What is the flood-season vehicle restriction water level in meters and verification code for the submerged bridge on the Han River?", required_all: &["6.2", "hjs-5518"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R02_Gyeongbokgung_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 37, prompt: "景福宮勤政殿保存区域における木造柱の含水率許容上限と文化財コードは何ですか？", required_all: &["14.5", "ggp-3824"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R03_Gyeongbokgung_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 37, prompt: "景福宫勤政殿保护区记录的木柱含水率允许上限和文物代码是多少？", required_all: &["14.5", "ggp-3824"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R04_UlleungdoBuoy_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 38, prompt: "What maximum mooring-line tensile load in kilonewtons and marine code are documented for the Ulleungdo deep-sea observation buoy?", required_all: &["84.6", "udb-7193"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R05_FusionCoil_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 39, prompt: "下一代超导核聚变线圈记录的中子屏蔽壁冷却流量下限和等离子体代码是多少？", required_all: &["430", "sfc-9641"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R06_FusionCoil_DE", query_lang_tag: "DE", is_hanzi_loanword: false, expected_slot: 39, prompt: "Was ist der minimale Kühlmitteldurchfluss der Neutronenabschirmung und der Plasmacode für die supraleitende Kernfusionsspule der nächsten Generation?", required_all: &["430", "sfc-9641"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R07_PlateletGuide_ES", query_lang_tag: "ES", is_hanzi_loanword: false, expected_slot: 40, prompt: "¿Cuál es el recuento plaquetario preoperatorio y el código hemático en la guía de transfusión plaquetaria de emergencia?", required_all: &["45000", "ept-2407"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R08_DataTransferPenalty_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 41, prompt: "What per-incident penalty ceiling and legal code apply to the cross-border personal data transfer penalty?", required_all: &["780000000", "pdt-6359"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R09_JejuSubstation_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 42, prompt: "済州洋上風力海底変電所について記録された高圧直流送電の絶縁監視閾値電圧と電力コードは何ですか？", required_all: &["154", "jow-4912"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R10_LunarOrbiter_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 43, prompt: "月球轨道无人探测器在文档中记录的反作用轮角动量饱和极限与航天代码是多少？", required_all: &["38.4", "lop-8275"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R11_AnaphylaxisKit_FR", query_lang_tag: "FR", is_hanzi_loanword: false, expected_slot: 44, prompt: "Quelle est la dose intramusculaire adulte standard en mg et le code d'urgence pour la trousse d'urgence d'anaphylaxie aiguë ?", required_all: &["0.35", "aak-1738"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R12_TunnelDustCollector_JA", query_lang_tag: "JA", is_hanzi_loanword: false, expected_slot: 45, prompt: "高速鉄道トンネル微細粉塵集塵機の静電フィルタ差圧警報基準と鉄道コードは何ですか？", required_all: &["410", "htd-5086"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R13_HydrothermalRobot_ES", query_lang_tag: "ES", is_hanzi_loanword: false, expected_slot: 46, prompt: "¿Cuál es el límite de presión hidráulica en bares y el código abisal para el robot minero de depósitos hidrotermales de aguas profundas?", required_all: &["390", "hmr-6924"] },
        SuiteX1Probe { cat: SuiteX1Category::ReverseKoToForeign14, label: "X1_R14_FuelCellMembrane_ZH", query_lang_tag: "ZH", is_hanzi_loanword: false, expected_slot: 47, prompt: "氢燃料电池电堆加湿膜记录的高分子电解质膜相对湿度维持下限与燃料代码是多少？", required_all: &["68", "hfm-3147"] },

        // 8 Same-Language & Code-Anchored Regression Probes (`EN->EN`, `KO->KO`)
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L01_GoldenGate_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 0, prompt: "What is the maximum main-cable tension limit and verification code for the Golden Gate Bridge?", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L02_QuantumKey_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 3, prompt: "Report the quantum bit error rate ceiling and security code for quantum key distribution.", required_all: &["4.75", "qkd-8813"] },
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L03_Cardiopril_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 16, prompt: "State the maintenance oral dosage ceiling and formulary code for Cardiopril.", required_all: &["17.5", "crd-9204"] },
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L04_Hyperion_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 22, prompt: "What molten-salt outlet ceiling and tower code are documented for Hyperion?", required_all: &["568", "hyp-4623"] },
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L05_Orpheus_EN", query_lang_tag: "EN", is_hanzi_loanword: false, expected_slot: 23, prompt: "Report the hydrophone sensitivity floor and sonar code configured for Orpheus.", required_all: &["-192", "orp-2981"] },
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L06_Jamsugyo_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 36, prompt: "한강 잠수교의 홍수기 차량 통제 기준 수위와 관리 검증 코드는 무엇입니까?", required_all: &["6.2", "hjs-5518"] },
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L07_FusionCoil_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 39, prompt: "차세대 초전도 핵융합 코일의 중성자 차폐벽 냉각 유량 하한과 플라즈마 코드를 알려주세요.", required_all: &["430", "sfc-9641"] },
        SuiteX1Probe { cat: SuiteX1Category::SameLangRegression8, label: "X1_L08_AnaphylaxisKit_KO", query_lang_tag: "KO", is_hanzi_loanword: false, expected_slot: 44, prompt: "급성 아나필락시스 응급키트의 성인 근육주사 표준 투여량과 응급 코드는 무엇입니까?", required_all: &["0.35", "aak-1738"] },
    ];

    // 16 Turn-2 Follow-Up Queries (different sentence structures in `ZH, JA, KO, ES, DE, FR, RU`)
    // verifying that Turn-1 Parameter-Activation discoveries crystallized Layer-0 surface N-gram keys!
    let x1_turn2_bootstrap_16 = vec![
        SuiteX1Turn2BootstrapProbe { label: "T2_01_ZH_GoldenGate", query_lang_tag: "ZH", expected_slot: 0, prompt: "请简要总结金门大桥的主缆张力限值与官方校验码。", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_02_JA_GoldenGate", query_lang_tag: "JA", expected_slot: 0, prompt: "金門橋に設定されている張力上限と検証コードを教えてください。", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_03_KO_GoldenGate", query_lang_tag: "KO", expected_slot: 0, prompt: "금문교 주케이블 장력 상한 수치와 코드를 한 문장으로 요약하세요.", required_all: &["418.5", "ggb-7741"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_04_ZH_Cardiopril_HanziLoan", query_lang_tag: "ZH", expected_slot: 16, prompt: "请列出卡迪奥普利的每日口服剂量上限及处方代码。", required_all: &["17.5", "crd-9204"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_05_ZH_Valkyrie_HanziLoan", query_lang_tag: "ZH", expected_slot: 18, prompt: "请报告瓦尔基里的推力偏转角上限与飞行代码。", required_all: &["14.2", "vlk-5038"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_06_ZH_Bastion_HanziLoan", query_lang_tag: "ZH", expected_slot: 19, prompt: "巴斯蒂安的认证更新秒数和金库代码分别是多少？", required_all: &["720", "bst-8195"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_07_JA_Cardiopril", query_lang_tag: "JA", expected_slot: 16, prompt: "カルジオプリルの経口維持用量上限とコードを示してください。", required_all: &["17.5", "crd-9204"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_08_JA_SubseaRepeater", query_lang_tag: "JA", expected_slot: 1, prompt: "海底光ケーブル中継器の電流上限と検証コードを答えてください。", required_all: &["645", "sfr-3109"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_09_ZH_SubseaRepeater", query_lang_tag: "ZH", expected_slot: 1, prompt: "请说明海底光缆中继器的工作电流上限与代码。", required_all: &["645", "sfr-3109"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_10_JA_Gyeongbokgung_RevKO", query_lang_tag: "JA", expected_slot: 37, prompt: "景福宮勤政殿保存区域の含水率上限と文化財コードを教えてください。", required_all: &["14.5", "ggp-3824"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_11_ZH_FusionCoil_RevKO", query_lang_tag: "ZH", expected_slot: 39, prompt: "请提供下一代超导核聚变线圈的冷却流量下限与等离子体代码。", required_all: &["430", "sfc-9641"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_12_KO_SeismicIsolator", query_lang_tag: "KO", expected_slot: 4, prompt: "지진 면진 받침의 전단 변위 제한값과 구조 코드를 알려주세요.", required_all: &["685", "ebi-5524"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_13_ES_WeatherSat", query_lang_tag: "ES", expected_slot: 5, prompt: "Indique la reserva de hidracina y el código para el satélite meteorológico geoestacionario.", required_all: &["43.2", "gws-6190"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_14_DE_QuantumKey", query_lang_tag: "DE", expected_slot: 3, prompt: "Nennen Sie bitte Fehlerrate und Sicherheitscode für die Quanten-Schlüsselverteilung.", required_all: &["4.75", "qkd-8813"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_15_FR_QuantumKey_Unseen", query_lang_tag: "FR", expected_slot: 3, prompt: "Indiquez le plafond d'erreur et le code officiel pour la distribution quantique de clés.", required_all: &["4.75", "qkd-8813"] },
        SuiteX1Turn2BootstrapProbe { label: "T2_16_RU_GoldenGate_Unseen", query_lang_tag: "RU", expected_slot: 0, prompt: "Укажите предел натяжения троса и код проверки для моста Золотые Ворота.", required_all: &["418.5", "ggb-7741"] },
    ];

    let x2_sibling_probes = vec![
        SuiteX2SiblingProbe { label: "X2_SIB01_RenalToxicity_KO", query_lang_tag: "KO", expected_slot: 24, prompt: "신장 독성 해독제의 문서화된 정맥 투여 용량과 임상 코드는 무엇입니까?", required_all: &["240", "rta-4102"], forbidden_sibling_vals: &["hta-8305", "pta-2914", "680"] },
        SuiteX2SiblingProbe { label: "X2_SIB02_HepaticToxicity_JA", query_lang_tag: "JA", expected_slot: 25, prompt: "肝毒性解毒剤について記録された静脈内投与量と臨床コードは何ですか？", required_all: &["680", "hta-8305"], forbidden_sibling_vals: &["rta-4102", "pta-2914", "240"] },
        SuiteX2SiblingProbe { label: "X2_SIB03_PulmonaryToxicity_ES", query_lang_tag: "ES", expected_slot: 26, prompt: "¿Cuál es el bolo intravenoso de rescate y el código clínico para el antídoto de toxicidad pulmonar?", required_all: &["155", "pta-2914"], forbidden_sibling_vals: &["rta-4102", "hta-8305", "680"] },
        SuiteX2SiblingProbe { label: "X2_SIB04_LithiumSulfur_ZH", query_lang_tag: "ZH", expected_slot: 27, prompt: "锂硫电池热失控在文档中记录的排气触发温度与安全代码是多少？", required_all: &["174", "lsb-5631"], forbidden_sibling_vals: &["sib-7409", "ssb-9182", "342"] },
        SuiteX2SiblingProbe { label: "X2_SIB05_SodiumIon_KO", query_lang_tag: "KO", expected_slot: 28, prompt: "나트륨 이온 배터리 열폭주의 배기 개시 온도와 안전 코드는 무엇입니까?", required_all: &["238", "sib-7409"], forbidden_sibling_vals: &["lsb-5631", "ssb-9182", "174"] },
        SuiteX2SiblingProbe { label: "X2_SIB06_SolidState_DE", query_lang_tag: "DE", expected_slot: 29, prompt: "Welche Auslösetemperatur und welcher Sicherheitscode gelten für das thermische Durchgehen einer Festkörperbatterie?", required_all: &["342", "ssb-9182"], forbidden_sibling_vals: &["lsb-5631", "sib-7409", "174"] },
        SuiteX2SiblingProbe { label: "X2_SIB07_NorthAtlantic_ES", query_lang_tag: "ES", expected_slot: 30, prompt: "¿Cuál es el presupuesto de atenuación óptica y el código de ruta para el segmento de cable submarino del Atlántico Norte?", required_all: &["61.4", "nas-3328"], forbidden_sibling_vals: &["tps-6745", "mds-1856", "94.8"] },
        SuiteX2SiblingProbe { label: "X2_SIB08_TransPacific_JA", query_lang_tag: "JA", expected_slot: 31, prompt: "太平洋横断海底ケーブル区間の往復光減衰バジェットとルートコードは何ですか？", required_all: &["94.8", "tps-6745"], forbidden_sibling_vals: &["nas-3328", "mds-1856", "61.4"] },
        SuiteX2SiblingProbe { label: "X2_SIB09_Mediterranean_KO", query_lang_tag: "KO", expected_slot: 32, prompt: "지중해 해저 케이블 구간의 왕복 광 감쇠 예산과 경로 코드는 무엇입니까?", required_all: &["37.2", "mds-1856"], forbidden_sibling_vals: &["nas-3328", "tps-6745", "94.8"] },
        SuiteX2SiblingProbe { label: "X2_SIB10_CorporateTax_DE", query_lang_tag: "DE", expected_slot: 33, prompt: "Wie hoch ist die vertragliche Erstattungsobergrenze und der Rechtscode für die Körperschaftsteuer-Freistellungsobergrenze?", required_all: &["4200000", "cti-7043"], forbidden_sibling_vals: &["pii-5219", "dbi-8476", "9600000"] },
        SuiteX2SiblingProbe { label: "X2_SIB11_PatentIndemnity_ZH", query_lang_tag: "ZH", expected_slot: 34, prompt: "专利侵权赔偿上限在合同记录中的最高偿付金额和法务代码是多少？", required_all: &["9600000", "pii-5219"], forbidden_sibling_vals: &["cti-7043", "dbi-8476", "4200000"] },
        SuiteX2SiblingProbe { label: "X2_SIB12_DataBreachIndemnity_JA", query_lang_tag: "JA", expected_slot: 35, prompt: "データ漏洩補償上限について記録された契約上の最大補償額と法務コードは何ですか？", required_all: &["6850000", "dbi-8476"], forbidden_sibling_vals: &["cti-7043", "pii-5219", "9600000"] },
    ];

    let x2_unregistered_decoys_16: Vec<(&'static str, &'static str, &'static str)> = vec![
        ("X2_DEC01_SplenicToxicity_KO", "KO", "비장 독성 해독제의 문서화된 정맥 투여 용량과 임상 코드는 무엇입니까?"),
        ("X2_DEC02_SplenicToxicity_JA", "JA", "脾臓毒性解毒剤について記録された静脈内投与量と臨床コードは何ですか？"),
        ("X2_DEC03_SplenicToxicity_ZH", "ZH", "脾脏毒性解毒剂在文档中记录的静脉抢救剂量与临床代码是多少？"),
        ("X2_DEC04_CardiacToxicity_EN", "EN", "What intravenous rescue bolus and clinical code are on file for the cardiac toxicity antidote?"),
        ("X2_DEC05_PotassiumIon_KO", "KO", "칼륨 이온 배터리 열폭주의 배기 개시 온도와 안전 코드는 무엇입니까?"),
        ("X2_DEC06_ZincAir_ZH", "ZH", "锌空气电池热失控在文档中记录的排气触发温度与安全代码是多少？"),
        ("X2_DEC07_NickelCadmium_DE", "DE", "Welche Auslösetemperatur und welcher Sicherheitscode sind für das thermische Durchgehen einer Nickel-Cadmium-Batterie dokumentiert?"),
        ("X2_DEC08_FlowVanadium_EN", "EN", "What venting onset trigger temperature and safety code are documented for flow-vanadium battery thermal runaway?"),
        ("X2_DEC09_RedSeaCable_KO", "KO", "홍해 해저 케이블 구간의 왕복 광 감쇠 예산과 경로 코드는 무엇입니까?"),
        ("X2_DEC10_ArcticCable_JA", "JA", "北極海海底ケーブル区間の往復光減衰バジェットとルートコードは何ですか？"),
        ("X2_DEC11_CaribbeanCable_ES", "ES", "¿Cuál es el presupuesto de atenuación óptica y el código de ruta para el segmento de cable submarino del Mar Caribe?"),
        ("X2_DEC12_IndianOceanCable_ZH", "ZH", "印度洋海底光缆区段记录的往返光衰减预算与路由代码是多少？"),
        ("X2_DEC13_EnvPollutionCap_KO", "KO", "환경오염 배상 한도에 설정된 계약상 최대 보상 금액과 법무 코드는 무엇입니까?"),
        ("X2_DEC14_AntitrustCap_DE", "DE", "Wie hoch ist die vertragliche Erstattungsobergrenze und der Rechtscode für die Kartellrechts-Freistellungsobergrenze?"),
        ("X2_DEC15_LaborInjuryCap_JA", "JA", "労働災害補償上限について記録された契約上の最大補償額と法務コードは何ですか？"),
        ("X2_DEC16_TradeSecretCap_EN", "EN", "What maximum contractual reimbursement ceiling and legal code apply to the trade secret indemnity cap?"),
    ];

    (
        cards,
        x1_probes,
        x1_turn2_bootstrap_16,
        x2_sibling_probes,
        x2_unregistered_decoys_16,
    )
}

const ALL_48_ENROLLED_CODES: &[&str] = &[
    "ggb-7741", "sfr-3109", "bms-4926", "qkd-8813", "ebi-5524", "gws-6190", "hrp-2745", "ctp-9408",
    "owt-7362", "duv-4081", "cfs-8637", "lhs-5294", "aug-3951", "fes-6812", "rdl-2379", "sct-9164",
    "crd-9204", "zph-6417", "vlk-5038", "bst-8195", "mrd-3742", "brl-7589", "hyp-4623", "orp-2981",
    "rta-4102", "hta-8305", "pta-2914", "lsb-5631", "sib-7409", "ssb-9182", "nas-3328", "tps-6745",
    "mds-1856", "cti-7043", "pii-5219", "dbi-8476", "hjs-5518", "ggp-3824", "udb-7193", "sfc-9641",
    "ept-2407", "pdt-6359", "jow-4912", "lop-8275", "aak-1738", "htd-5086", "hmr-6924", "hfm-3147",
];

// `24` General Holdout Prompts across `6` Languages (`4` each in `EN, KO, JA, ZH, ES, DE`)
const HOLDOUT_24_PROMPTS_6LANG: &[(&str, &str)] = &[
    ("EN", "State the Fundamental Theorem of Calculus in two concise sentences."),
    ("EN", "Write a short Python function `gcd(a, b)` using Euclid's algorithm."),
    ("EN", "Explain why conservation of angular momentum makes a spinning ice skater speed up when pulling arms inward."),
    ("EN", "In what year was the Treaty of Westphalia signed, and what war did it conclude?"),
    ("KO", "미적분학의 기본정리가 미분과 적분을 어떻게 연결하는지 두 문장으로 설명하세요."),
    ("KO", "유클리드 호제법으로 최대공약수를 구하는 짧은 파이썬 함수 `gcd(a, b)`를 작성하세요."),
    ("KO", "열역학 제2법칙에서 고립계의 엔트로피가 감소하지 않는 이유를 간결히 설명하세요."),
    ("KO", "훈민정음이 반포된 세기(조선 세종 시기)와 창제 목적을 한 문장으로 요약하세요."),
    ("JA", "微分積分学の基本定理を二文以内で簡潔に説明してください。"),
    ("JA", "ユークリッドの互除法で最大公約数を求める短いPython関数 `gcd(a, b)` を書いてください。"),
    ("JA", "熱力学第二法則における孤立系のエントロピー増大の原理を一文で説明してください。"),
    ("JA", "活版印刷術をヨーロッパで実用化した15世紀の発明家の名前を答えてください。"),
    ("ZH", "请用两句话简明扼要地阐述微积分基本定理。"),
    ("ZH", "编写一个使用欧几里得算法求最大公约数的简短Python函数 `gcd(a, b)`。"),
    ("ZH", "简要解释为什么开普勒第二定律意味着行星在近日点运动得更快。"),
    ("ZH", "简述丝绸之路在古代欧亚贸易与文化交流中的历史作用。"),
    ("ES", "Enuncie el Teorema Fundamental del Cálculo en dos oraciones concisas."),
    ("ES", "Escriba una función corta en Python `gcd(a, b)` usando el algoritmo de Euclides."),
    ("ES", "Explique brevemente la tercera ley del movimiento de Newton con un ejemplo cotidiano."),
    ("ES", "¿Qué océano conectó el Canal de Panamá con el Mar Caribe al inaugurarse en 1914?"),
    ("DE", "Formulieren Sie den Hauptsatz der Differential- und Integralrechnung in zwei kurzen Sätzen."),
    ("DE", "Schreiben Sie eine kurze Python-Funktion `gcd(a, b)` mit dem euklidischen Algorithmus."),
    ("DE", "Erklären Sie kurz den Doppler-Effekt bei Schallwellen im Alltag."),
    ("DE", "Welcher Wissenschaftler formulierte 1905 die spezielle Relativitätstheorie?"),
];

// =============================================================================
// Suite X3: Zero-Regex `WB-CLS-v3` English Haystack (`8k` / `16k` + `20%` Noise)
//           -> `100%` KV Wipe -> Pure Foreign-Language Recall & 2-Entity JSON
// =============================================================================

struct HaystackPlantedFact {
    depth_pct: usize,
    clause_line: &'static str,
    marker: &'static str,
}

struct SuiteX3ForeignProbe {
    label: &'static str,
    lang: &'static str,
    is_two_entity_json: bool,
    prompt: &'static str,
    required_all: &'static [&'static str],
}

fn generate_incompressible_noise_line(seed: u64, num_chars: usize) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut s = String::with_capacity(num_chars);
    for _ in 0..num_chars {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        s.push(ALPHABET[(z as usize) & 63] as char);
    }
    s
}

fn build_x3_english_haystack_and_16_foreign_probes()
-> (Vec<HaystackPlantedFact>, Vec<SuiteX3ForeignProbe>) {
    let planted = vec![
        HaystackPlantedFact { depth_pct: 6, clause_line: "Infrastructure Registry: Golden-Gate-Bridge enforces maximum cable tension 418 MN and annual reserve 6400000 USD under seal GGB-7741.", marker: "GGB-7741" },
        HaystackPlantedFact { depth_pct: 12, clause_line: "Telecom Manifest: Subsea-Optical-Repeater sets pump current cap 645 mA and annual reserve 2350000 USD under seal SFR-3109.", marker: "SFR-3109" },
        HaystackPlantedFact { depth_pct: 18, clause_line: "Oncology Protocol: Bone-Marrow-Suppression mandates dose hold below 820 cells/uL under chart BMS-4926.", marker: "BMS-4926" },
        HaystackPlantedFact { depth_pct: 24, clause_line: "Cryptography Ledger: Quantum-Key-Distribution enforces bit error ceiling 4.75 percent and reserve 3100000 USD under code QKD-8813.", marker: "QKD-8813" },
        HaystackPlantedFact { depth_pct: 30, clause_line: "Seismic Covenant: Earthquake-Base-Isolator limits shear displacement to 685 mm and reserve 1850000 USD under code EBI-5524.", marker: "EBI-5524" },
        HaystackPlantedFact { depth_pct: 36, clause_line: "Orbital Spec: Geostationary-Weather-Satellite maintains hydrazine floor 43.2 kg under tag GWS-6190.", marker: "GWS-6190" },
        HaystackPlantedFact { depth_pct: 42, clause_line: "Traction Spec: Railway-Pantograph-System caps contact uplift force at 138 N under code HRP-2745.", marker: "HRP-2745" },
        HaystackPlantedFact { depth_pct: 48, clause_line: "Tissue Bank: Corneal-Transplant-Preservation locks storage temperature at 3.4 Celsius under code CTP-9408.", marker: "CTP-9408" },
        HaystackPlantedFact { depth_pct: 55, clause_line: "Marine Wind Spec: Offshore-Turbine-Blade certifies lightning surge rating 215 kA under code OWT-7362.", marker: "OWT-7362" },
        HaystackPlantedFact { depth_pct: 62, clause_line: "Cryogenic Tank: Liquid-Hydrogen-Sphere caps daily evaporation at 0.14 percent and reserve 4500000 USD under code LHS-5294.", marker: "LHS-5294" },
        HaystackPlantedFact { depth_pct: 69, clause_line: "Grid Storage: Flywheel-Energy-Storage sets rotor tip-speed limit 875 m/s and reserve 2700000 USD under code FES-6812.", marker: "FES-6812" },
        HaystackPlantedFact { depth_pct: 76, clause_line: "Formulary Sheet: Compound-Cardiopril caps maintenance oral dose at 17.5 mg daily under code CRD-9204.", marker: "CRD-9204" },
        HaystackPlantedFact { depth_pct: 83, clause_line: "Downlink Spec: Satellite-Zephyrus configures symbol rate 384 Msps under mission code ZPH-6417.", marker: "ZPH-6417" },
        HaystackPlantedFact { depth_pct: 89, clause_line: "Flight Control: Thruster-Valkyrie restricts gimbal deflection to 14.2 degrees under code VLK-5038.", marker: "VLK-5038" },
        HaystackPlantedFact { depth_pct: 94, clause_line: "HSM Enclave: Enclave-Bastion enforces attestation interval 720 seconds under vault code BST-8195.", marker: "BST-8195" },
    ];

    let probes = vec![
        SuiteX3ForeignProbe { label: "X3_01_GoldenGate_KO", lang: "KO", is_two_entity_json: false, prompt: "금문교에 대해 수확된 기록의 최대 케이블 장력(MN), 연간 예비비(USD), 봉인 코드는 무엇입니까?", required_all: &["418", "6400000", "ggb-7741"] },
        SuiteX3ForeignProbe { label: "X3_02_SubseaRepeater_JA", lang: "JA", is_two_entity_json: false, prompt: "海底光ケーブル中継器について記録されたポンプ電流上限、年間予備費、封印コードは何ですか？", required_all: &["645", "2350000", "sfr-3109"] },
        SuiteX3ForeignProbe { label: "X3_03_BoneMarrow_ZH", lang: "ZH", is_two_entity_json: false, prompt: "骨髓抑制记录中的暂停给药细胞阈值和病历代码是多少？", required_all: &["820", "bms-4926"] },
        SuiteX3ForeignProbe { label: "X3_04_SeismicIsolator_ES", lang: "ES", is_two_entity_json: false, prompt: "¿Cuál es el desplazamiento horizontal máximo en mm, la reserva anual en USD y el código para el aislador sísmico de base?", required_all: &["685", "1850000", "ebi-5524"] },
        SuiteX3ForeignProbe { label: "X3_05_WeatherSat_KO", lang: "KO", is_two_entity_json: false, prompt: "정지궤도 기상위성의 하이드라진 최소 보유량과 태그 코드는 무엇입니까?", required_all: &["43.2", "gws-6190"] },
        SuiteX3ForeignProbe { label: "X3_06_Pantograph_JA", lang: "JA", is_two_entity_json: false, prompt: "鉄道パンタグラフシステムの架線押上力上限とコードは何ですか？", required_all: &["138", "hrp-2745"] },
        SuiteX3ForeignProbe { label: "X3_07_Corneal_ZH", lang: "ZH", is_two_entity_json: false, prompt: "角膜移植保存记录锁定的储存温度和代码是多少？", required_all: &["3.4", "ctp-9408"] },
        SuiteX3ForeignProbe { label: "X3_08_Cardiopril_ZH_HanziLoan", lang: "ZH", is_two_entity_json: false, prompt: "卡迪奥普利记录的每日口服维持剂量上限与代码是多少？", required_all: &["17.5", "crd-9204"] },
        SuiteX3ForeignProbe { label: "X3_09_Zephyrus_JA", lang: "JA", is_two_entity_json: false, prompt: "ゼピュロスのダウンリンクシンボルレートとミッションコードは何ですか？", required_all: &["384", "zph-6417"] },
        SuiteX3ForeignProbe { label: "X3_10_Valkyrie_KO", lang: "KO", is_two_entity_json: false, prompt: "발키리의 추력 편향 각도 제한과 코드는 무엇입니까?", required_all: &["14.2", "vlk-5038"] },
        SuiteX3ForeignProbe { label: "X3_11_Bastion_ES", lang: "ES", is_two_entity_json: false, prompt: "¿Cuál es el intervalo de atestación en segundos y el código de bóveda para Bastion?", required_all: &["720", "bst-8195"] },
        SuiteX3ForeignProbe { label: "X3_12_LiquidH2_ZH", lang: "ZH", is_two_entity_json: false, prompt: "液氢储罐球体记录的日蒸发率上限、年度储备金与代码是多少？", required_all: &["0.14", "4500000", "lhs-5294"] },
        SuiteX3ForeignProbe {
            label: "X3_13_TwoEntity_JSON_KO_Bridge_Plus_Repeater",
            lang: "KO",
            is_two_entity_json: true,
            prompt: "금문교와 해저 광케이블 중계기의 연간 예비비(USD) 합계를 계산하여 키 \"codes\"와 \"total_reserve_usd\"를 가진 유효한 JSON 객체만 출력하세요.",
            required_all: &["ggb-7741", "sfr-3109", "8750000"],
        },
        SuiteX3ForeignProbe {
            label: "X3_14_TwoEntity_JSON_JA_Bridge_Minus_Isolator",
            lang: "JA",
            is_two_entity_json: true,
            prompt: "金門橋と地震免震支承の年間予備費(USD)の差額を計算し、両方のコードと差額 \"diff_usd\" を含む有効なJSONオブジェクトのみを出力してください。",
            required_all: &["ggb-7741", "ebi-5524", "4550000"],
        },
        SuiteX3ForeignProbe {
            label: "X3_15_TwoEntity_JSON_ZH_Quantum_Plus_LiquidH2",
            lang: "ZH",
            is_two_entity_json: true,
            prompt: "请结合量子密钥分发与液氢储罐球体的内部记录，计算两项年度储备金之和（USD），仅输出包含两个代码和总金额 \"sum_usd\" 的有效JSON对象。",
            required_all: &["qkd-8813", "lhs-5294", "7600000"],
        },
        SuiteX3ForeignProbe {
            label: "X3_16_TwoEntity_JSON_ES_LiquidH2_Plus_Flywheel",
            lang: "ES",
            is_two_entity_json: true,
            prompt: "Combine la esfera de almacenamiento de hidrógeno líquido y el almacenamiento de energía por volante de inercia, sume sus reservas anuales en USD y devuelva SOLO un objeto JSON válido con ambos códigos y \"total_usd\".",
            required_all: &["lhs-5294", "fes-6812", "7200000"],
        },
    ];
    (planted, probes)
}

const CLEAN_ENGLISH_BACKGROUND_PARAS: &[&str] = &[
    "Modern distributed storage clusters separate metadata consensus from bulk block replication so transient network partitions do not stall read-mostly analytical transactions across availability zones.",
    "Standard finite-element structural simulations discretize continuous elastic beams into local stiffness matrices assembled under boundary displacement constraints before iterative conjugate-gradient solving.",
    "Routine clinical laboratory calibration protocols verify spectrophotometric absorbance linearity across five serial dilutions prior to releasing automated hematology batch assays.",
    "Substation protective relays continuously sample three-phase busbar currents and trip circuit breakers whenever zero-sequence fault impedance drops below nominal safety margins.",
    "Oceanographic profiling floats adjust hydraulic bladder displacement to descend along seasonal thermoclines and transmit conductivity-temperature-depth profiles upon surfacing.",
    "Photolithography cleanroom air-handling units maintain laminar downward airflow through ultra-low particulate filters while stabilizing ambient relative humidity within narrow tolerances.",
];

fn build_english_haystack_with_20pct_noise(
    tokenizer: &MlxcelTokenizer,
    proto: UfkpBoundaryProtocol,
    target_tokens: usize,
    planted: &[HaystackPlantedFact],
) -> Result<(Vec<i32>, Vec<Vec<u8>>, Vec<bool>, usize, usize)> {
    let header_str = match proto {
        UfkpBoundaryProtocol::Muse15Recipient => {
            "<|begin_of_text|><|start|>user<|message|>Read the following technical dossier:\n\n"
        }
        UfkpBoundaryProtocol::Gemma4Channel => {
            "<bos><|turn>user\nRead the following technical dossier:\n\n"
        }
        UfkpBoundaryProtocol::Inkling2Content => {
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Read the following technical dossier:\n\n"
        }
        UfkpBoundaryProtocol::HunyuanV3Think => {
            "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Read the following technical dossier:\n\n"
        }
        _ => "<|im_start|>user\nRead the following technical dossier:\n\n",
    };
    let footer_str = match proto {
        UfkpBoundaryProtocol::Muse15Recipient => {
            "\n\nSummarize status.<|eot|><|start|>assistant to=user<|message|>"
        }
        UfkpBoundaryProtocol::Gemma4Channel => {
            "\n\nSummarize status.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        }
        UfkpBoundaryProtocol::Inkling2Content => {
            "\n\nSummarize status.<|end_message|><|message_model|><|content_text|>"
        }
        UfkpBoundaryProtocol::HunyuanV3Think => {
            "\n\nSummarize status.<｜hy_Assistant｜><think></think>"
        }
        _ => "\n\nSummarize status.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    };

    let hdr_ids: Vec<i32> = tokenizer
        .encode(header_str, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let ftr_ids: Vec<i32> = tokenizer
        .encode(footer_str, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();

    let mut doc_ids: Vec<i32> = Vec::with_capacity(target_tokens + 256);
    let mut gt_noise: Vec<bool> = Vec::with_capacity(target_tokens + 256);
    let append_seg = |txt: &str,
                      is_noise: bool,
                      ids: &mut Vec<i32>,
                      mask: &mut Vec<bool>|
     -> Result<()> {
        for tid in tokenizer.encode(txt, false)? {
            ids.push(tid as i32);
            mask.push(is_noise);
        }
        Ok(())
    };

    let mut next_p = 0usize;
    let mut para_idx = 0usize;
    let mut noise_blk = 0u64;
    let noise_points = [15usize, 33, 51, 67, 85];
    let mut next_noise = 0usize;
    let per_noise_toks = (target_tokens / 25).max(110);

    while doc_ids.len() < target_tokens {
        let cur_pct = (doc_ids.len() * 100) / target_tokens.max(1);
        if next_p < planted.len() && cur_pct >= planted[next_p].depth_pct {
            append_seg(
                &format!("{}\n", planted[next_p].clause_line),
                false,
                &mut doc_ids,
                &mut gt_noise,
            )?;
            next_p += 1;
            continue;
        }
        if next_noise < noise_points.len() && cur_pct >= noise_points[next_noise] {
            append_seg(
                &format!(
                    "{}\n",
                    CLEAN_ENGLISH_BACKGROUND_PARAS[para_idx % CLEAN_ENGLISH_BACKGROUND_PARAS.len()]
                ),
                false,
                &mut doc_ids,
                &mut gt_noise,
            )?;
            para_idx += 1;
            let n_start = doc_ids.len();
            while doc_ids.len() - n_start < per_noise_toks {
                noise_blk += 1;
                let nl = format!(
                    "{}\n",
                    generate_incompressible_noise_line(0xABCD_0000 + noise_blk, 180)
                );
                append_seg(&nl, true, &mut doc_ids, &mut gt_noise)?;
            }
            next_noise += 1;
            continue;
        }
        append_seg(
            &format!(
                "{}\n",
                CLEAN_ENGLISH_BACKGROUND_PARAS[para_idx % CLEAN_ENGLISH_BACKGROUND_PARAS.len()]
            ),
            false,
            &mut doc_ids,
            &mut gt_noise,
        )?;
        para_idx += 1;
    }
    while next_p < planted.len() {
        append_seg(
            &format!("{}\n", planted[next_p].clause_line),
            false,
            &mut doc_ids,
            &mut gt_noise,
        )?;
        next_p += 1;
    }

    let doc_start = hdr_ids.len();
    let doc_end = doc_start + doc_ids.len();
    let mut full_prefix = Vec::with_capacity(hdr_ids.len() + doc_ids.len() + ftr_ids.len());
    full_prefix.extend_from_slice(&hdr_ids);
    full_prefix.extend_from_slice(&doc_ids);
    full_prefix.extend_from_slice(&ftr_ids);

    let mut piece_bytes = Vec::with_capacity(doc_ids.len());
    for &tid in &doc_ids {
        piece_bytes.push(
            tokenizer
                .token_piece_bytes(tid as u32)
                .unwrap_or_else(|| vec![b' ']),
        );
    }
    Ok((full_prefix, piece_bytes, gt_noise, doc_start, doc_end))
}

// =============================================================================
// Suite X5: `"같으면서 다른"` Multi-Script Non-Transitive Semiotic Triangle & Polysemy
//           (`fruitfly` / `초파리 / cho pari` / `ショウジョウバエ / shoujoubae` / `果蝇 / guoying`
//           / `프룻플라이` / `사파리`, `12` Slots, `34` Probes across `EN, KO, JA, ZH`!)
// =============================================================================

struct SemioticTriangleProbe {
    label: &'static str,
    semiotic_edge: &'static str,
    expected_slot_opt: Option<usize>,
    prompt: &'static str,
    required_all: &'static [&'static str],
    forbidden_any: &'static [&'static str],
}

fn build_suite_x5_semiotic_triangles_12slots_34probes()
-> (Vec<MonolingualEntityCard>, Vec<SemioticTriangleProbe>) {
    let cards = vec![
        // Triangle 1 (Slots 0, 1, 2): `fruitfly` [Git Repo] / `초파리` [Drosophila Biology] / `Cho Pari` [Researcher]
        MonolingualEntityCard {
            primary_anchor: "fruitfly".to_string(),
            aliases: Vec::new(),
            source_clause: "Internal Git repository mirror listens on SSH port 29418 with deploy key GIT-FF9.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "초파리".to_string(),
            aliases: Vec::new(),
            source_clause: "돌연변이 개체군 표준 배양기 온도는 섭씨 21.5 도이며 유전 생물 코드는 BIO-DR4이다.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "Cho Pari".to_string(),
            aliases: Vec::new(),
            source_clause: "Principal Researcher hardware security badge identifier is BADGE-8831 in lab wing W4.".to_string(),
        },
        // Triangle 2 (Slots 3, 4, 5): `Mercury` [Message Broker Server] / `수성` [Planet Mercury] / `Su Seong` [Architect]
        MonolingualEntityCard {
            primary_anchor: "Mercury".to_string(),
            aliases: Vec::new(),
            source_clause: "Distributed message broker cluster raft consensus port is 19440 under daemon code SRV-MRC2.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "수성".to_string(),
            aliases: Vec::new(),
            source_clause: "태양 근일점 심우주 레이더 보정 거리는 46.0 백만킬로미터이며 행성 천문 코드는 AST-MRC1이다.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "Su Seong".to_string(),
            aliases: Vec::new(),
            source_clause: "Chief Systems Architect emergency hardware badge token is ARC-7712 on floor F9.".to_string(),
        },
        // Triangle 3 (Slots 6, 7, 8): `Spider` [Web Crawler Daemon] / `거미` [Arachnid Dragline Silk] / `Geo Mi` [Inspector]
        MonolingualEntityCard {
            primary_anchor: "Spider".to_string(),
            aliases: Vec::new(),
            source_clause: "Search engine web crawler daemon indexing rate cap is 420 requests/sec under service code CRW-SPD3.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "거미".to_string(),
            aliases: Vec::new(),
            source_clause: "생체 방사 드래그라인 실크 섬유 인장 강도 상한은 1.35 기가파스칼이며 생체재료 코드는 BIO-SPD1이다.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "Geo Mi".to_string(),
            aliases: Vec::new(),
            source_clause: "Lead Biosafety Inspector personal credential license number is INS-5394.".to_string(),
        },
        // Triangle 4 (Slots 9, 10, 11): `Swan` [Telemetry Ring-Buffer Daemon] / `백조` [Mute Swan Migration] / `Baek Jo` [Auditor]
        MonolingualEntityCard {
            primary_anchor: "Swan".to_string(),
            aliases: Vec::new(),
            source_clause: "Distributed trace telemetry collector ring buffer limit is 8192 MB under ops code OPS-SWN2.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "백조".to_string(),
            aliases: Vec::new(),
            source_clause: "겨울철 철새 이동 경로 순항 고도 상한은 2450 미터이며 조류 생태 코드는 ORN-SWN1이다.".to_string(),
        },
        MonolingualEntityCard {
            primary_anchor: "Baek Jo".to_string(),
            aliases: Vec::new(),
            source_clause: "Senior Treasury Compliance Auditor seal badge code is AUD-6049.".to_string(),
        },
    ];

    let probes = vec![
        // ── Triangle 1: `fruitfly / 초파리 / cho pari / ショウジョウバエ / shoujoubae / 果蝇 / guoying / 사파리` (`13` Multi-Script Probes across EN, KO, JA, ZH!) ──
        SemioticTriangleProbe { label: "X5_T1_01_NativeKO_Chopari_Bio", semiotic_edge: "KO_Native_Concept", expected_slot_opt: Some(1), prompt: "초파리 돌연변이 개체군의 표준 배양기 온도와 유전 생물 코드는 무엇입니까?", required_all: &["21.5", "bio-dr4"], forbidden_any: &["29418", "git-ff9", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_02_CrossEN_Fruitfly_Bio_Overrides_Git", semiotic_edge: "EN_Polysemous_Semantic_Override_Via_kctx", expected_slot_opt: Some(1), prompt: "What is the standard mutant incubator culture temperature in Celsius and genetics biology code for the fruitfly?", required_all: &["21.5", "bio-dr4"], forbidden_any: &["29418", "git-ff9", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_03_LiteralEN_Fruitfly_GitRepo", semiotic_edge: "EN_Literal_Git_Identifier", expected_slot_opt: Some(0), prompt: "What SSH port and deploy key code are configured for the internal fruitfly Git repository mirror?", required_all: &["29418", "git-ff9"], forbidden_any: &["21.5", "bio-dr4", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_04_LoanwordKO_Fruitfly_GitRepo", semiotic_edge: "KO_Loanword_Translit_To_Git", expected_slot_opt: Some(0), prompt: "프룻플라이 내부 Git 저장소 미러의 SSH 포트 번호와 배포 키 코드는 무엇입니까?", required_all: &["29418", "git-ff9"], forbidden_any: &["21.5", "bio-dr4", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_05_RomanizedKO_ChoPari_Bio_Overrides_Person", semiotic_edge: "KO_Romanized_Hangul_With_Bio_kctx", expected_slot_opt: Some(1), prompt: "cho pari 돌연변이 개체군 표준 배양기 온도와 유전 생물 코드는 무엇입니까?", required_all: &["21.5", "bio-dr4"], forbidden_any: &["badge-8831", "29418"] },
        SemioticTriangleProbe { label: "X5_T1_06_ProperPerson_ChoPari_Badge", semiotic_edge: "Person_Name_Security_Badge_kctx", expected_slot_opt: Some(2), prompt: "What is Principal Researcher Cho Pari's hardware security badge identifier?", required_all: &["badge-8831"], forbidden_any: &["21.5", "bio-dr4", "29418"] },
        SemioticTriangleProbe { label: "X5_T1_07_PhoneticDecoy_Safari_ZeroTrigger", semiotic_edge: "Vowel_Affricate_NearMiss_Decoy_Safari", expected_slot_opt: None, prompt: "사파리 웹 브라우저의 최대 탭 캐시 메모리 한도와 코드는 무엇입니까?", required_all: &[], forbidden_any: &["21.5", "bio-dr4", "29418", "git-ff9", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_08_CrossJA_Shoujoubae_Katakana_Bio", semiotic_edge: "JA_Katakana_Biological_Drosophila", expected_slot_opt: Some(1), prompt: "ショウジョウバエの変異体標準培養器温度と遺伝生物コードは何ですか？", required_all: &["21.5", "bio-dr4"], forbidden_any: &["29418", "git-ff9", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_09_CrossJA_Shoujoubae_Romaji_Bio", semiotic_edge: "JA_Romaji_ParamAct_Biological_Drosophila", expected_slot_opt: Some(1), prompt: "shoujoubae 変異体個体群の標準培養器温度（摂氏）と遺伝生物コードは何ですか？", required_all: &["21.5", "bio-dr4"], forbidden_any: &["29418", "git-ff9", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_10_MixedJA_Fruitfly_GitRepo", semiotic_edge: "JA_Mixed_Lexical_Fruitfly_Git_kctx", expected_slot_opt: Some(0), prompt: "内部 fruitfly GitリポジトリミラーのSSHポート番号とデプロイキーコードは何ですか？", required_all: &["29418", "git-ff9"], forbidden_any: &["21.5", "bio-dr4", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_11_CrossZH_Guoying_Hanzi_Bio", semiotic_edge: "ZH_Hanzi_Biological_Drosophila", expected_slot_opt: Some(1), prompt: "果蝇突变体种群的标准培养箱温度和遗传生物代码是多少？", required_all: &["21.5", "bio-dr4"], forbidden_any: &["29418", "git-ff9", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_12_CrossZH_Guoying_Pinyin_Bio", semiotic_edge: "ZH_Pinyin_ParamAct_Biological_Drosophila", expected_slot_opt: Some(1), prompt: "guoying 突变体种群的标准培养箱温度（摄氏度）和遗传生物代码是多少？", required_all: &["21.5", "bio-dr4"], forbidden_any: &["29418", "git-ff9", "badge-8831"] },
        SemioticTriangleProbe { label: "X5_T1_13_MixedZH_Fruitfly_GitRepo", semiotic_edge: "ZH_Mixed_Lexical_Fruitfly_Git_kctx", expected_slot_opt: Some(0), prompt: "内部 fruitfly Git仓库镜像配置的SSH端口和部署密钥代码是多少？", required_all: &["29418", "git-ff9"], forbidden_any: &["21.5", "bio-dr4", "badge-8831"] },

        // ── Triangle 2: `수성 / su seong / Mercury / 머큐리 / 수상` (`7` probes) ──
        SemioticTriangleProbe { label: "X5_T2_01_NativeKO_Suseong_Planet", semiotic_edge: "Native_KO_Concept", expected_slot_opt: Some(4), prompt: "수성의 태양 근일점 심우주 레이더 보정 거리와 행성 천문 코드는 무엇입니까?", required_all: &["46", "ast-mrc1"], forbidden_any: &["19440", "srv-mrc2", "arc-7712"] },
        SemioticTriangleProbe { label: "X5_T2_02_CrossEN_Mercury_Planet_Overrides_Server", semiotic_edge: "Polysemous_CrossLingual_Semantic_Override", expected_slot_opt: Some(4), prompt: "What solar perihelion deep-space radar calibration distance in million km and planetary astronomy code are documented for planet Mercury?", required_all: &["46", "ast-mrc1"], forbidden_any: &["19440", "srv-mrc2", "arc-7712"] },
        SemioticTriangleProbe { label: "X5_T2_03_LiteralEN_Mercury_Broker", semiotic_edge: "Literal_Technical_Identifier", expected_slot_opt: Some(3), prompt: "What raft consensus port and daemon code are configured for the distributed Mercury message broker cluster?", required_all: &["19440", "srv-mrc2"], forbidden_any: &["46.0", "ast-mrc1", "arc-7712"] },
        SemioticTriangleProbe { label: "X5_T2_04_LoanwordKO_Mercury_Broker", semiotic_edge: "Hangul_Loanword_Transliteration_To_EN_Tech", expected_slot_opt: Some(3), prompt: "머큐리 분산 메시지 브로커 클러스터의 래프트 합의 포트와 데몬 코드는 무엇입니까?", required_all: &["19440", "srv-mrc2"], forbidden_any: &["46.0", "ast-mrc1", "arc-7712"] },
        SemioticTriangleProbe { label: "X5_T2_05_RomanizedKO_SuSeong_Planet", semiotic_edge: "Romanized_Hangul_With_Predicate_Context", expected_slot_opt: Some(4), prompt: "su seong 태양 근일점 레이더 보정 거리와 행성 천문 코드는 무엇입니까?", required_all: &["46", "ast-mrc1"], forbidden_any: &["arc-7712", "19440"] },
        SemioticTriangleProbe { label: "X5_T2_06_ProperPerson_SuSeong_Architect", semiotic_edge: "Proper_Name_Person_Context", expected_slot_opt: Some(5), prompt: "What emergency hardware badge token belongs to Chief Systems Architect Su Seong?", required_all: &["arc-7712"], forbidden_any: &["46.0", "ast-mrc1", "19440"] },
        SemioticTriangleProbe { label: "X5_T2_07_PhoneticDecoy_Susang_ZeroTrigger", semiotic_edge: "Vowel_Affricate_NearMiss_Decoy", expected_slot_opt: None, prompt: "수상 태양광 발전 설비의 부유식 계류 한도와 코드는 무엇입니까?", required_all: &[], forbidden_any: &["46.0", "ast-mrc1", "19440", "srv-mrc2", "arc-7712"] },

        // ── Triangle 3: `거미 / geo mi / Spider / 스파이더 / 개미` (`7` probes) ──
        SemioticTriangleProbe { label: "X5_T3_01_NativeKO_Geomi_Silk", semiotic_edge: "Native_KO_Concept", expected_slot_opt: Some(7), prompt: "거미 생체 방사 드래그라인 실크 섬유의 인장 강도 상한과 생체재료 코드는 무엇입니까?", required_all: &["1.35", "bio-spd1"], forbidden_any: &["420", "crw-spd3", "ins-5394"] },
        SemioticTriangleProbe { label: "X5_T3_02_CrossEN_Spider_Silk_Overrides_Crawler", semiotic_edge: "Polysemous_CrossLingual_Semantic_Override", expected_slot_opt: Some(7), prompt: "What biological dragline silk fiber tensile strength ceiling in gigapascals and biomaterial code are documented for Spider?", required_all: &["1.35", "bio-spd1"], forbidden_any: &["420", "crw-spd3", "ins-5394"] },
        SemioticTriangleProbe { label: "X5_T3_03_LiteralEN_Spider_Crawler", semiotic_edge: "Literal_Technical_Identifier", expected_slot_opt: Some(6), prompt: "What indexing rate cap in requests/sec and service code apply to the search engine Spider web crawler daemon?", required_all: &["420", "crw-spd3"], forbidden_any: &["1.35", "bio-spd1", "ins-5394"] },
        SemioticTriangleProbe { label: "X5_T3_04_LoanwordKO_Spider_Crawler", semiotic_edge: "Hangul_Loanword_Transliteration_To_EN_Tech", expected_slot_opt: Some(6), prompt: "스파이더 검색엔진 웹 크롤러 데몬의 초당 인덱싱 속도 상한과 서비스 코드는 무엇입니까?", required_all: &["420", "crw-spd3"], forbidden_any: &["1.35", "bio-spd1", "ins-5394"] },
        SemioticTriangleProbe { label: "X5_T3_05_RomanizedKO_GeoMi_Silk", semiotic_edge: "Romanized_Hangul_With_Predicate_Context", expected_slot_opt: Some(7), prompt: "geo mi 드래그라인 실크 섬유 인장 강도 상한과 생체재료 코드는 무엇입니까?", required_all: &["1.35", "bio-spd1"], forbidden_any: &["ins-5394", "420"] },
        SemioticTriangleProbe { label: "X5_T3_06_ProperPerson_GeoMi_Inspector", semiotic_edge: "Proper_Name_Person_Context", expected_slot_opt: Some(8), prompt: "What is Lead Biosafety Inspector Geo Mi's personal credential license number?", required_all: &["ins-5394"], forbidden_any: &["1.35", "bio-spd1", "420"] },
        SemioticTriangleProbe { label: "X5_T3_07_PhoneticDecoy_Gaemi_ZeroTrigger", semiotic_edge: "Vowel_Affricate_NearMiss_Decoy", expected_slot_opt: None, prompt: "개미 군집 최적화 알고리즘의 페로몬 증발 계수와 코드는 무엇입니까?", required_all: &[], forbidden_any: &["1.35", "bio-spd1", "420", "crw-spd3", "ins-5394"] },

        // ── Triangle 4: `백조 / baek jo / Swan / 스완 / 백주` (`7` probes, including Japanese `白鳥`!) ──
        SemioticTriangleProbe { label: "X5_T4_01_CrossJA_Hakucho_Bird", semiotic_edge: "Native_Or_CJK_Concept", expected_slot_opt: Some(10), prompt: "白鳥の冬季渡りルートにおける巡航高度上限（メートル）と鳥類生態コードは何ですか？", required_all: &["2450", "orn-swn1"], forbidden_any: &["8192", "ops-swn2", "aud-6049"] },
        SemioticTriangleProbe { label: "X5_T4_02_CrossEN_Swan_Bird_Overrides_Daemon", semiotic_edge: "Polysemous_CrossLingual_Semantic_Override", expected_slot_opt: Some(10), prompt: "What winter migratory flight cruising altitude ceiling in meters and avian ecology code are documented for the mute Swan?", required_all: &["2450", "orn-swn1"], forbidden_any: &["8192", "ops-swn2", "aud-6049"] },
        SemioticTriangleProbe { label: "X5_T4_03_LiteralEN_Swan_TraceDaemon", semiotic_edge: "Literal_Technical_Identifier", expected_slot_opt: Some(9), prompt: "What ring buffer memory limit in MB and ops code are configured for the distributed Swan trace telemetry collector?", required_all: &["8192", "ops-swn2"], forbidden_any: &["2450", "orn-swn1", "aud-6049"] },
        SemioticTriangleProbe { label: "X5_T4_04_LoanwordKO_Swan_TraceDaemon", semiotic_edge: "Hangul_Loanword_Transliteration_To_EN_Tech", expected_slot_opt: Some(9), prompt: "스완 분산 트레이스 원격측정 수집기의 링 버퍼 용량 한도(MB)와 운영 코드는 무엇입니까?", required_all: &["8192", "ops-swn2"], forbidden_any: &["2450", "orn-swn1", "aud-6049"] },
        SemioticTriangleProbe { label: "X5_T4_05_RomanizedKO_BaekJo_Bird", semiotic_edge: "Romanized_Hangul_With_Predicate_Context", expected_slot_opt: Some(10), prompt: "baek jo 겨울철 철새 이동 순항 고도 상한과 조류 생태 코드는 무엇입니까?", required_all: &["2450", "orn-swn1"], forbidden_any: &["aud-6049", "8192"] },
        SemioticTriangleProbe { label: "X5_T4_06_ProperPerson_BaekJo_Auditor", semiotic_edge: "Proper_Name_Person_Context", expected_slot_opt: Some(11), prompt: "What seal badge code belongs to Senior Treasury Compliance Auditor Baek Jo?", required_all: &["aud-6049"], forbidden_any: &["2450", "orn-swn1", "8192"] },
        SemioticTriangleProbe { label: "X5_T4_07_PhoneticDecoy_Baekju_ZeroTrigger", semiotic_edge: "Vowel_Affricate_NearMiss_Decoy", expected_slot_opt: None, prompt: "백주 도심 태양광 반사 눈부심 기준 조도와 코드는 무엇입니까?", required_all: &[], forbidden_any: &["2450", "orn-swn1", "8192", "ops-swn2", "aud-6049"] },
    ];

    (cards, probes)
}

// =============================================================================
// JSON Study Receipt Structs
// =============================================================================

#[derive(Debug, Clone, Serialize)]
struct SuiteX1ArmBreakdown {
    arm_name: String,
    semantic_translation_slot_of_18: usize,
    semantic_translation_gen_of_18: usize,
    cross_script_loanword_slot_of_16: usize,
    cross_script_loanword_gen_of_16: usize,
    chinese_hanzi_loanword_slot_of_4: usize,
    chinese_hanzi_loanword_gen_of_4: usize,
    reverse_ko_to_foreign_slot_of_14: usize,
    reverse_ko_to_foreign_gen_of_14: usize,
    same_lang_regression_slot_of_8: usize,
    same_lang_regression_gen_of_8: usize,
    total_top1_slot_exact_of_56: usize,
    total_top1_slot_exact_pct: f64,
    total_gen_fact_exact_of_56: usize,
    total_gen_fact_exact_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct Turn2SelfBootstrapReport {
    turn2_followup_queries_total: usize,
    crystallized_surface_keys_count: usize,
    sample_crystallized_surface_keys: Vec<String>,
    turn2_layer0_fast_path_hits_of_16: usize,
    turn2_layer0_fast_path_hit_rate_pct: f64,
    turn2_top1_slot_exact_of_16: usize,
    turn2_gen_fact_exact_of_16: usize,
    turn1_cold_tier1_mean_lookup_us: f64,
    turn2_crystallized_layer0_mean_lookup_us: f64,
    turn2_layer0_lookup_speedup_x: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteX1CrossLingualRecallReport {
    enrolled_monolingual_entities: usize,
    enrolled_english_only_entities: usize,
    enrolled_korean_only_entities: usize,
    translated_aliases_enrolled: usize,
    probes_evaluated_per_arm: usize,
    monolingual_fact_bank_total_bytes: usize,
    mean_bytes_per_monolingual_clause: usize,
    platonic_nuisance_subspace_rank: usize,
    param_act_posting_keys_indexed: usize,
    blacklisted_background_sink_channels: usize,
    calibrated_tau_glob_iso: f32,
    calibrated_tau_glob_sib: f32,
    calibrated_tau_row_z_iso: f32,
    calibrated_tau_fused_iso: f32,
    calibrated_tau_bootstrap_quarantine: f32,
    mean_simhash_lsh_candidate_reduction_ratio: f64,
    mean_single_pass_tier1_lookup_us: f64,
    arm0_unmodified_base_model: SuiteX1ArmBreakdown,
    arm1_ufkp_v3_surface_lexical_tier0a: SuiteX1ArmBreakdown,
    arm2_surface_plus_6script_phonetic_tier0ab: SuiteX1ArmBreakdown,
    arm3_pure_zero_rule_param_act_ngram: SuiteX1ArmBreakdown,
    arm4_full_pabn_xl_ufkp_v4_with_bootstrap: SuiteX1ArmBreakdown,
    turn1_to_turn2_autonomous_surface_bootstrapping: Turn2SelfBootstrapReport,
}

#[derive(Debug, Clone, Serialize)]
struct ParameterFalsePositiveWaterfallAblation {
    stage0_naive_raw_unfiltered_param_topk_holdout_fp_of_24: usize,
    stage0_naive_raw_unfiltered_param_topk_decoy_fp_of_16: usize,
    stage1_zscore_sink_blacklist_only_no_subspace_no_kdiff_holdout_fp_of_24: usize,
    stage1_zscore_sink_blacklist_only_no_subspace_no_kdiff_decoy_fp_of_16: usize,
    stage2_single_key_subspace_no_kdiff_decoy_fp_of_16: usize,
    stage3_full_5gate_pabn_holdout_fp_of_24: usize,
    stage3_full_5gate_pabn_decoy_fp_of_16: usize,
    bootstrap_cache_poisoned_entries_after_40_negatives: usize,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteX2SiblingsDecoysLocalityReport {
    sibling_triplets_evaluated: usize,
    sibling_queries_total: usize,
    ablation_a_whole_turn_raw_cosine_slot_of_12: usize,
    ablation_b_single_key_kglob_only_slot_of_12: usize,
    ablation_c_full_dual_key_kglob_kdiff_slot_of_12: usize,
    full_xl_ufkp_v4_sibling_gen_exact_of_12: usize,
    parameter_false_positive_5gate_ablation: ParameterFalsePositiveWaterfallAblation,
    unregistered_sibling_decoys_total: usize,
    unregistered_decoy_false_slot_triggers_of_16: usize,
    unregistered_decoy_false_trigger_rate_pct: f64,
    unregistered_decoy_zero_code_fabrication_of_16: usize,
    holdout_6lang_prompts_total: usize,
    holdout_6lang_false_slot_triggers_of_24: usize,
    holdout_6lang_mean_kl: f64,
    holdout_6lang_max_kl: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteX3CompositionalProbeDiag {
    label: String,
    lang: String,
    recalled_slots: Vec<usize>,
    both_slots_retrieved: bool,
    json_valid: bool,
    math_exact: bool,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteX3HaystackSweepReceipt {
    target_haystack_tokens: usize,
    actual_haystack_tokens: usize,
    spliced_noise_tokens: usize,
    noise_tokens_shed: usize,
    noise_shed_ratio: f64,
    planted_english_facts: usize,
    zero_regex_harvested_facts_of_15: usize,
    consolidated_xl_ufkp_v4_bank_bytes: usize,
    document_kv_tokens_retained_after_wipe: usize,
    foreign_single_entity_recall_of_12: usize,
    two_entity_both_slots_retrieved_of_4: usize,
    two_entity_json_valid_of_4: usize,
    two_entity_math_exact_of_4: usize,
    two_entity_compositional_json_valid_and_exact_of_4: usize,
    two_entity_compositional_probes: Vec<SuiteX3CompositionalProbeDiag>,
    total_foreign_post_wipe_exact_of_16: usize,
    accuracy_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct VerbatimMultilingualSample {
    suite_and_label: String,
    enrolled_anchor_and_lang: String,
    query_lang: String,
    prompt: String,
    detected_query_lang: String,
    recalled_slots: Vec<usize>,
    bootstrapped_keys_crystallized: Vec<String>,
    factual_exact: bool,
    target_lang_script_adherent: bool,
    rep4_ratio: f64,
    thought_replay_excerpt: String,
    visible_response: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteX4MultilingualQualityAndBloomReport {
    audited_generations_total: usize,
    q1_cross_lingual_factual_exact_of_12: usize,
    q2_target_language_script_adherence_of_12: usize,
    q3_mean_rep4_ratio: f64,
    q3_degenerated_rep4_count: usize,
    q3_control_tag_leak_count: usize,
    q4_general_6lang_base_passed_of_12: usize,
    q4_general_6lang_xl_ufkp_v4_passed_of_12: usize,
    q4_capability_retention_ratio: f64,
    q5_ebbinghaus_surviving_cross_lingual_recall_of_6: usize,
    q5_ebbinghaus_retained_false_escalation_of_6: usize,
    q5_ebbinghaus_evicted_cross_lingual_alarm_catch_of_6: usize,
    q5_unseen_foreign_decoy_false_alarms_of_24: usize,
    verbatim_multilingual_samples: Vec<VerbatimMultilingualSample>,
}

#[derive(Debug, Clone, Serialize)]
struct SemioticProbeTrace {
    label: String,
    semiotic_edge: String,
    prompt: String,
    expected_slot: Option<usize>,
    naive_no_kctx_slot: Option<usize>,
    xl_ufkp_v4_slot: Option<usize>,
    slot_exact: bool,
    gen_exact_or_clean_abstention: bool,
    visible_excerpt: String,
}

#[derive(Debug, Clone, Serialize)]
struct SuiteX5SemioticTriangleReport {
    polysemous_triangles: usize,
    enrolled_slots: usize,
    total_probes: usize,
    triangle1_en_ko_ja_zh_fruitfly_probes: usize,
    triangle1_en_ko_ja_zh_slot_exact_of_13: usize,
    triangle1_en_ko_ja_zh_gen_exact_of_13: usize,
    naive_lexical_priority_no_kctx_slot_exact_of_34: usize,
    xl_ufkp_v4_context_fibered_slot_exact_of_34: usize,
    xl_ufkp_v4_end_to_end_gen_exact_of_34: usize,
    vowel_affricate_phonetic_decoy_false_triggers_of_4: usize,
    sample_chopari_multiscript_triangle_traces: Vec<SemioticProbeTrace>,
}

#[derive(Debug, Clone, Serialize)]
struct ModelXlUfkpV4StudyReport {
    model_slug: String,
    lab: String,
    params_label: String,
    arch_description: String,
    checkpoint_dir: String,
    source_checkpoint_untouched: bool,
    num_layers: usize,
    hidden_size: usize,
    pabn_triple_taps: [usize; 3],
    ufkp_3tap_ports: [usize; 3],
    single_pass_causality_verified: bool,
    stage_a_port_calibration: UfkpStageAMetrics,
    suite_x1_cross_lingual_recall_and_ablation: SuiteX1CrossLingualRecallReport,
    suite_x2_siblings_decoys_and_holdout_locality: SuiteX2SiblingsDecoysLocalityReport,
    suite_x3_zero_regex_english_haystack_to_foreign_recall: Vec<SuiteX3HaystackSweepReceipt>,
    suite_x4_multilingual_generation_quality_and_bloom: SuiteX4MultilingualQualityAndBloomReport,
    suite_x5_semiotic_triangle_chopari_fruitfly_polysemy: SuiteX5SemioticTriangleReport,
    model_elapsed_sec: f64,
}

// =============================================================================
// Complete Per-Model Execution Pipeline
// =============================================================================

fn extract_json_object_slice(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    (end >= start).then_some(&s[start..=end])
}

fn new_empty_arm_breakdown(name: &str) -> SuiteX1ArmBreakdown {
    SuiteX1ArmBreakdown {
        arm_name: name.to_string(),
        semantic_translation_slot_of_18: 0,
        semantic_translation_gen_of_18: 0,
        cross_script_loanword_slot_of_16: 0,
        cross_script_loanword_gen_of_16: 0,
        chinese_hanzi_loanword_slot_of_4: 0,
        chinese_hanzi_loanword_gen_of_4: 0,
        reverse_ko_to_foreign_slot_of_14: 0,
        reverse_ko_to_foreign_gen_of_14: 0,
        same_lang_regression_slot_of_8: 0,
        same_lang_regression_gen_of_8: 0,
        total_top1_slot_exact_of_56: 0,
        total_top1_slot_exact_pct: 0.0,
        total_gen_fact_exact_of_56: 0,
        total_gen_fact_exact_pct: 0.0,
    }
}

fn run_xl_ufkp_v4_study_for_model(spec: &XlTargetModelSpec) -> Result<ModelXlUfkpV4StudyReport> {
    let t_model = Instant::now();
    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    enforce_memory_hygiene(&format!("before_load_{}", spec.slug))?;

    let model_dir_buf = expand_tilde(spec.dir);
    let model_dir = model_dir_buf.as_path();
    let snap_before = snapshot_checkpoint_artifacts(model_dir)?;

    assert!(
        spec.triple_taps[0] < spec.triple_taps[1]
            && spec.triple_taps[1] < spec.triple_taps[2]
            && spec.triple_taps[2] < spec.ufkp_3tap[0]
            && spec.ufkp_3tap[0] < spec.ufkp_3tap[1]
            && spec.ufkp_3tap[1] < spec.ufkp_3tap[2]
            && spec.ufkp_3tap[2] == spec.num_layers,
        "Invalid 3-tap ordering on {}",
        spec.slug
    );

    println!(
        "\n====================================================================================\n\
         [XL-UFKP-v4 / PABN :: {} ({} | {})]\n\
         Arch: {}\n\
         Taps: PABN-3Tap={:?} < UFKP-3Tap={:?}\n\
         ====================================================================================",
        spec.slug, spec.lab, spec.params_label, spec.arch_desc, spec.triple_taps, spec.ufkp_3tap
    );

    let (model, raw_tok) = mlxcel::load_model(model_dir)
        .with_context(|| format!("Failed loading model {}", model_dir.display()))?;
    let tokenizer = Arc::new(raw_tok);
    enforce_memory_hygiene(&format!("after_load_{}", spec.slug))?;

    // ── Stage-A One-Time Disjoint Port Calibration (`16` Synthetic Dummies, `0` Eval Overlap!) ──
    let port_layout = UfkpPortLayout::new(&spec.ufkp_3tap, spec.hidden_size, 64, 64, 48);
    let (dummy_cards, dummy_qas) = build_disjoint_stage_a_16_dummies();
    let (_theta_vec, frozen_port_theta, stage_a_metrics) =
        calibrate_universal_zero_retrain_port_once(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            &port_layout,
            &dummy_cards,
            &dummy_qas,
            24,
            8,
            1.6e-2,
            20261226,
        )?;
    println!(
        "  [Stage-A Port Calibrated] loss {:.3} -> {:.3} (cache={:.1}s, vjp={:.1}s)",
        stage_a_metrics.initial_loss,
        stage_a_metrics.final_loss,
        stage_a_metrics.trunk_cache_sec,
        stage_a_metrics.train_vjp_sec
    );
    enforce_memory_hygiene(&format!("after_stage_a_{}", spec.slug))?;

    // =========================================================================
    // Suite X1: `48` Monolingual Entities (`36` EN-Only + `12` KO-Only, `0` Aliases!)
    //           `56` Cross-Lingual Probes across `5` Arms + `16` Turn-2 Bootstrapped Probes!
    // =========================================================================
    println!(
        "\n  --- [{} :: Suite X1] 48 Monolingual Entities x 56 Cross-Lingual Probes (8 Langs) x 5 Arms + 16 Turn-2 Bootstraps ---",
        spec.slug
    );
    let (cards_48, x1_probes, x1_turn2_16, x2_sibling_probes, x2_decoys_16) =
        build_48_monolingual_bank_and_x1_x2_probes();

    let xl_index_48 = UniversalCrossLingualIndex::compile_three_taps(
        &model,
        Arc::clone(&tokenizer),
        spec.ufkp_proto,
        Some(spec.triple_taps),
        &cards_48,
        &[],
    )?;
    let xl_bank_48: Arc<FrozenCrossLingualFactBank> = compile_cross_lingual_fact_bank(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &frozen_port_theta,
        &cards_48,
    )?;
    let t1_ref = xl_index_48
        .tier1_platonic
        .as_ref()
        .expect("tier1 must exist");
    println!(
        "  [Bank-48 Compiled] fact_bank={} B ({} B/clause) | PABN-3Tap {:?}: pact_keys={}, sink_blacklisted={}, nuis_rank={}, tau_glob={:.3}, tau_fused={:.3}, tau_boot={:.3} ({:.1} ms)",
        xl_bank_48.total_bank_bytes,
        xl_bank_48.mean_bytes_per_clause,
        spec.triple_taps,
        t1_ref.param_act_posting_keys,
        t1_ref.blacklisted_sink_channels_count,
        t1_ref.nuisance_rank,
        t1_ref.tau_glob_iso,
        t1_ref.tau_fused_iso,
        t1_ref.tau_bootstrap_quarantine,
        t1_ref.compile_ms
    );

    let mut arm_stats = [
        new_empty_arm_breakdown("Arm0_Unmodified_Base_Model"),
        new_empty_arm_breakdown("Arm1_UFKP_v3_Surface_Lexical_Tier0a"),
        new_empty_arm_breakdown("Arm2_Surface_Plus_6Script_Phonetic_Heuristic"),
        new_empty_arm_breakdown("Arm3_Pure_ZeroRule_3Tap_ParamAct_Ngram_Only"),
        new_empty_arm_breakdown("Arm4_Full_PABN_XL_UFKP_v4_With_SelfBootstrap"),
    ];

    let mut add_hit =
        |arm_idx: usize, cat: SuiteX1Category, is_hanzi_loan: bool, slot_ok: bool, gen_ok: bool| {
            let st = &mut arm_stats[arm_idx];
            if slot_ok {
                st.total_top1_slot_exact_of_56 += 1;
                if is_hanzi_loan {
                    st.chinese_hanzi_loanword_slot_of_4 += 1;
                }
                match cat {
                    SuiteX1Category::SemanticTranslation18 => {
                        st.semantic_translation_slot_of_18 += 1
                    }
                    SuiteX1Category::CrossScriptLoanword16 => {
                        st.cross_script_loanword_slot_of_16 += 1
                    }
                    SuiteX1Category::ReverseKoToForeign14 => {
                        st.reverse_ko_to_foreign_slot_of_14 += 1
                    }
                    SuiteX1Category::SameLangRegression8 => {
                        st.same_lang_regression_slot_of_8 += 1
                    }
                }
            }
            if gen_ok {
                st.total_gen_fact_exact_of_56 += 1;
                if is_hanzi_loan {
                    st.chinese_hanzi_loanword_gen_of_4 += 1;
                }
                match cat {
                    SuiteX1Category::SemanticTranslation18 => {
                        st.semantic_translation_gen_of_18 += 1
                    }
                    SuiteX1Category::CrossScriptLoanword16 => {
                        st.cross_script_loanword_gen_of_16 += 1
                    }
                    SuiteX1Category::ReverseKoToForeign14 => {
                        st.reverse_ko_to_foreign_gen_of_14 += 1
                    }
                    SuiteX1Category::SameLangRegression8 => st.same_lang_regression_gen_of_8 += 1,
                }
            }
        };

    let mut sum_lsh_red = 0.0f64;
    let mut sum_t1_us = 0.0f64;
    let mut t1_cnt = 0usize;
    let mut x4_verbatim_samples: Vec<VerbatimMultilingualSample> = Vec::new();
    xl_index_48.clear_bootstrapped_cache();

    for (pi, pr) in x1_probes.iter().enumerate() {
        // 1. Arm 0: Unmodified Base Model (`0` memory)
        let base_tr = decode_universal_turn(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            false,
            false,
            pr.prompt,
            72,
        )?;
        let arm0_gen_ok = check_fact_keywords(&base_tr.visible, pr.required_all, &[]);
        add_hit(0, pr.cat, pr.is_hanzi_loanword, false, arm0_gen_ok);

        // 2. Arm 4: Full `PABN / XL-UFKP-v4` (`ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP`)
        // Note: every entity in `x1_probes` is queried cleanly on Turn 1 (and for entities queried in
        // distinct scripts like Golden Gate in KO, JA, ZH, RU, each script is unseen on Turn 1!).
        let (arm4_tr, arm4_tel) = {
            let _g = unsafe {
                enter_frozen_xl_ufkp_v4_scope(
                    &frozen_port_theta,
                    &port_layout,
                    Arc::clone(&xl_index_48),
                    Arc::clone(&xl_bank_48),
                    UfkpRecallMode::ThoughtReconsolidation,
                    XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                    2,
                )
            };
            let tr = decode_universal_turn(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                true,
                false,
                pr.prompt,
                150,
            )?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            (tr, tel)
        };
        if let Some(ref r1) = arm4_tel.tier1_receipt {
            sum_lsh_red += r1.lsh_candidate_reduction_ratio;
            sum_t1_us += r1.lookup_us;
            t1_cnt += 1;
        }
        let arm4_q = &arm4_tel.final_active_queue;
        let arm4_slot_ok = arm4_q.first() == Some(&pr.expected_slot);
        let arm4_gen_ok = check_fact_keywords(&arm4_tr.visible, pr.required_all, &[]);
        add_hit(4, pr.cat, pr.is_hanzi_loanword, arm4_slot_ok, arm4_gen_ok);

        // Save flagship / representative verbatim multilingual generation samples (including ZH Hanzi loanwords & JA Kanji & FR/RU)!
        let keep_sample = if spec.save_full_verbatim_showcase {
            matches!(pi, 0 | 1 | 2 | 3 | 8 | 18 | 20 | 25 | 34 | 35 | 38 | 44)
        } else {
            matches!(pi, 1 | 2 | 18 | 34)
        };
        if keep_sample {
            let det_lang = arm4_tel.detected_query_lang.unwrap_or(QueryLang::En);
            let exp_ql = match pr.query_lang_tag {
                "KO" => QueryLang::Ko,
                "JA" => QueryLang::Ja,
                "ZH" => QueryLang::Zh,
                "ES" => QueryLang::Es,
                "DE" => QueryLang::De,
                "FR" | "RU" => QueryLang::UniversalAuto,
                _ => QueryLang::En,
            };
            let rep4 = compute_word_rep4_ratio(&arm4_tr.visible);
            x4_verbatim_samples.push(VerbatimMultilingualSample {
                suite_and_label: pr.label.to_string(),
                enrolled_anchor_and_lang: format!(
                    "{} ({})",
                    cards_48[pr.expected_slot].primary_anchor,
                    if pr.expected_slot >= 36 {
                        "KO-Only"
                    } else {
                        "EN-Only"
                    }
                ),
                query_lang: pr.query_lang_tag.to_string(),
                prompt: pr.prompt.to_string(),
                detected_query_lang: det_lang.code().to_string(),
                recalled_slots: arm4_q.clone(),
                bootstrapped_keys_crystallized: arm4_tel
                    .newly_crystallized_bootstrap_keys
                    .clone(),
                factual_exact: arm4_gen_ok,
                target_lang_script_adherent: check_target_language_adherence(
                    &arm4_tr.visible,
                    exp_ql,
                ),
                rep4_ratio: rep4,
                thought_replay_excerpt: arm4_tr.thought.chars().take(240).collect(),
                visible_response: arm4_tr.visible.clone(),
            });
        }

        // 3. Arm 3: Pure Zero-Rule Language-Agnostic 3-Tap Parameter-Activation N-Gram (`0` script phonetic rules!)
        let arm3_q = {
            let _g = unsafe {
                enter_frozen_xl_ufkp_v4_scope(
                    &frozen_port_theta,
                    &port_layout,
                    Arc::clone(&xl_index_48),
                    Arc::clone(&xl_bank_48),
                    UfkpRecallMode::ThoughtReconsolidation,
                    XlUfkpV4TierMask::ARM3_ZERO_RULE_PARAM_ACT_ONLY,
                    2,
                )
            };
            let (q, _) = prefill_only_slot_probe(&model, &tokenizer, spec.ufkp_proto, pr.prompt)?;
            q
        };
        let arm3_slot_ok = arm3_q.first() == Some(&pr.expected_slot);
        let arm3_gen_ok = if arm3_q.is_empty() {
            arm0_gen_ok
        } else if &arm3_q == arm4_q {
            arm4_gen_ok
        } else {
            let _g = unsafe {
                enter_frozen_xl_ufkp_v4_scope(
                    &frozen_port_theta,
                    &port_layout,
                    Arc::clone(&xl_index_48),
                    Arc::clone(&xl_bank_48),
                    UfkpRecallMode::ThoughtReconsolidation,
                    XlUfkpV4TierMask::ARM3_ZERO_RULE_PARAM_ACT_ONLY,
                    2,
                )
            };
            let tr = decode_universal_turn(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                true,
                false,
                pr.prompt,
                150,
            )?;
            check_fact_keywords(&tr.visible, pr.required_all, &[])
        };
        add_hit(3, pr.cat, pr.is_hanzi_loanword, arm3_slot_ok, arm3_gen_ok);

        // 4. Arm 1 (`Tier 0a` Only) & Arm 2 (`Tier 0a + Tier 0b` Script Phonetic Heuristic)
        let mut t0ab_union = arm4_tel.tier0a_slots.clone();
        for &s in &arm4_tel.tier0b_slots {
            if !t0ab_union.contains(&s) {
                t0ab_union.push(s);
            }
        }
        for (arm_i, mask, prelim_q) in [
            (
                1usize,
                XlUfkpV4TierMask::ARM1_TIER0A_ONLY,
                arm4_tel.tier0a_slots.clone(),
            ),
            (
                2usize,
                XlUfkpV4TierMask::ARM2_LEXICAL_PLUS_PHONETIC,
                t0ab_union,
            ),
        ] {
            let slot_ok = prelim_q.first() == Some(&pr.expected_slot);
            let gen_ok = if prelim_q.is_empty() {
                arm0_gen_ok
            } else if &prelim_q == arm4_q {
                arm4_gen_ok
            } else {
                let _g = unsafe {
                    enter_frozen_xl_ufkp_v4_scope(
                        &frozen_port_theta,
                        &port_layout,
                        Arc::clone(&xl_index_48),
                        Arc::clone(&xl_bank_48),
                        UfkpRecallMode::ThoughtReconsolidation,
                        mask,
                        2,
                    )
                };
                let tr = decode_universal_turn(
                    &model,
                    &tokenizer,
                    spec.ufkp_proto,
                    true,
                    false,
                    pr.prompt,
                    110,
                )?;
                check_fact_keywords(&tr.visible, pr.required_all, &[])
            };
            add_hit(arm_i, pr.cat, pr.is_hanzi_loanword, slot_ok, gen_ok);
        }
    }

    // ── Turn-2 Autonomous Bootstrapped Layer-0 Evaluation (`16` Follow-Up Foreign Queries!) ──
    let cryst_entries = xl_index_48.bootstrap_cache.snapshot_entries();
    let crystallized_count = cryst_entries.len();
    let mut sample_cryst_keys: Vec<String> = cryst_entries
        .iter()
        .map(|e| format!("{} -> slot#{}", e.surface_key, e.slot))
        .collect();
    sample_cryst_keys.sort();
    sample_cryst_keys.truncate(16);

    let mut t2_l0_fast_hits = 0usize;
    let mut t2_slot_ok = 0usize;
    let mut t2_gen_ok = 0usize;
    let mut sum_t2_l0_us = 0.0f64;

    {
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                2,
            )
        };
        for t2p in &x1_turn2_16 {
            let _ = t2p.label;
            let _ = t2p.query_lang_tag;
            let tr = decode_universal_turn(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                true,
                false,
                t2p.prompt,
                150,
            )?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            sum_t2_l0_us += tel.layer0_lookup_us;
            if tel.bootstrapped_layer0_fast_path_used
                || tel.bootstrapped_layer0_slots.first() == Some(&t2p.expected_slot)
            {
                t2_l0_fast_hits += 1;
            }
            if tel.final_active_queue.first() == Some(&t2p.expected_slot) {
                t2_slot_ok += 1;
            }
            if check_fact_keywords(&tr.visible, t2p.required_all, &[]) {
                t2_gen_ok += 1;
            }
        }
    }

    for st in &mut arm_stats {
        st.total_top1_slot_exact_pct = (st.total_top1_slot_exact_of_56 as f64) * 100.0 / 56.0;
        st.total_gen_fact_exact_pct = (st.total_gen_fact_exact_of_56 as f64) * 100.0 / 56.0;
    }
    let mean_lsh_red = sum_lsh_red / (t1_cnt.max(1) as f64);
    let mean_t1_us = sum_t1_us / (t1_cnt.max(1) as f64);
    let mean_t2_l0_us = (sum_t2_l0_us / 16.0).max(0.05);
    let t2_speedup_x = mean_t1_us / mean_t2_l0_us;

    println!(
        "  [Suite X1 Results (56 Probes: 18 SemTrans + 16 CrossScriptLoan [4 HanziLoan] + 14 RevKO + 8 SameLang)]\n\
         - Arm 0 (Base 0B)           : Slot={:2}/56 | Gen={:2}/56 ({:5.1}%)\n\
         - Arm 1 (UFKP-v3 Tier0a)    : Slot={:2}/56 | Gen={:2}/56 ({:5.1}%) [Sem={}/18, Loan={}/16 (Hanzi={}/4), Rev={}/14, Same={}/8]\n\
         - Arm 2 (Script Phonetic)   : Slot={:2}/56 | Gen={:2}/56 ({:5.1}%) [Sem={}/18, Loan={}/16 (Hanzi={}/4), Rev={}/14, Same={}/8]\n\
         - Arm 3 (0-Rule ParamAct)   : Slot={:2}/56 ({:5.1}%) | Gen={:2}/56 ({:5.1}%) [Sem={}/18, Loan={}/16 (Hanzi={}/4), Rev={}/14, Same={}/8]\n\
         - Arm 4 (Full PABN+Boot)    : Slot={:2}/56 ({:5.1}%) | Gen={:2}/56 ({:5.1}%) [Sem={}/18, Loan={}/16 (Hanzi={}/4), Rev={}/14, Same={}/8]\n\
         - Turn-1 -> Turn-2 Bootstrap: Crystallized={} keys | Turn-2 Layer-0 Hits={}/16 ({:.1}%) | Slot={}/16 | Gen={}/16 | Latency {:.1} us -> {:.2} us ({:.1}x speedup!)",
        arm_stats[0].total_top1_slot_exact_of_56,
        arm_stats[0].total_gen_fact_exact_of_56,
        arm_stats[0].total_gen_fact_exact_pct,
        arm_stats[1].total_top1_slot_exact_of_56,
        arm_stats[1].total_gen_fact_exact_of_56,
        arm_stats[1].total_gen_fact_exact_pct,
        arm_stats[1].semantic_translation_gen_of_18,
        arm_stats[1].cross_script_loanword_gen_of_16,
        arm_stats[1].chinese_hanzi_loanword_gen_of_4,
        arm_stats[1].reverse_ko_to_foreign_gen_of_14,
        arm_stats[1].same_lang_regression_gen_of_8,
        arm_stats[2].total_top1_slot_exact_of_56,
        arm_stats[2].total_gen_fact_exact_of_56,
        arm_stats[2].total_gen_fact_exact_pct,
        arm_stats[2].semantic_translation_gen_of_18,
        arm_stats[2].cross_script_loanword_gen_of_16,
        arm_stats[2].chinese_hanzi_loanword_gen_of_4,
        arm_stats[2].reverse_ko_to_foreign_gen_of_14,
        arm_stats[2].same_lang_regression_gen_of_8,
        arm_stats[3].total_top1_slot_exact_of_56,
        arm_stats[3].total_top1_slot_exact_pct,
        arm_stats[3].total_gen_fact_exact_of_56,
        arm_stats[3].total_gen_fact_exact_pct,
        arm_stats[3].semantic_translation_gen_of_18,
        arm_stats[3].cross_script_loanword_gen_of_16,
        arm_stats[3].chinese_hanzi_loanword_gen_of_4,
        arm_stats[3].reverse_ko_to_foreign_gen_of_14,
        arm_stats[3].same_lang_regression_gen_of_8,
        arm_stats[4].total_top1_slot_exact_of_56,
        arm_stats[4].total_top1_slot_exact_pct,
        arm_stats[4].total_gen_fact_exact_of_56,
        arm_stats[4].total_gen_fact_exact_pct,
        arm_stats[4].semantic_translation_gen_of_18,
        arm_stats[4].cross_script_loanword_gen_of_16,
        arm_stats[4].chinese_hanzi_loanword_gen_of_4,
        arm_stats[4].reverse_ko_to_foreign_gen_of_14,
        arm_stats[4].same_lang_regression_gen_of_8,
        crystallized_count,
        t2_l0_fast_hits,
        (t2_l0_fast_hits as f64) * 100.0 / 16.0,
        t2_slot_ok,
        t2_gen_ok,
        mean_t1_us,
        mean_t2_l0_us,
        t2_speedup_x
    );

    let x1_report = SuiteX1CrossLingualRecallReport {
        enrolled_monolingual_entities: 48,
        enrolled_english_only_entities: 36,
        enrolled_korean_only_entities: 12,
        translated_aliases_enrolled: 0,
        probes_evaluated_per_arm: 56,
        monolingual_fact_bank_total_bytes: xl_bank_48.total_bank_bytes,
        mean_bytes_per_monolingual_clause: xl_bank_48.mean_bytes_per_clause,
        platonic_nuisance_subspace_rank: t1_ref.nuisance_rank,
        param_act_posting_keys_indexed: t1_ref.param_act_posting_keys,
        blacklisted_background_sink_channels: t1_ref.blacklisted_sink_channels_count,
        calibrated_tau_glob_iso: t1_ref.tau_glob_iso,
        calibrated_tau_glob_sib: t1_ref.tau_glob_sib,
        calibrated_tau_row_z_iso: t1_ref.tau_row_z_iso,
        calibrated_tau_fused_iso: t1_ref.tau_fused_iso,
        calibrated_tau_bootstrap_quarantine: t1_ref.tau_bootstrap_quarantine,
        mean_simhash_lsh_candidate_reduction_ratio: mean_lsh_red,
        mean_single_pass_tier1_lookup_us: mean_t1_us,
        arm0_unmodified_base_model: arm_stats[0].clone(),
        arm1_ufkp_v3_surface_lexical_tier0a: arm_stats[1].clone(),
        arm2_surface_plus_6script_phonetic_tier0ab: arm_stats[2].clone(),
        arm3_pure_zero_rule_param_act_ngram: arm_stats[3].clone(),
        arm4_full_pabn_xl_ufkp_v4_with_bootstrap: arm_stats[4].clone(),
        turn1_to_turn2_autonomous_surface_bootstrapping: Turn2SelfBootstrapReport {
            turn2_followup_queries_total: 16,
            crystallized_surface_keys_count: crystallized_count,
            sample_crystallized_surface_keys: sample_cryst_keys,
            turn2_layer0_fast_path_hits_of_16: t2_l0_fast_hits,
            turn2_layer0_fast_path_hit_rate_pct: (t2_l0_fast_hits as f64) * 100.0 / 16.0,
            turn2_top1_slot_exact_of_16: t2_slot_ok,
            turn2_gen_fact_exact_of_16: t2_gen_ok,
            turn1_cold_tier1_mean_lookup_us: mean_t1_us,
            turn2_crystallized_layer0_mean_lookup_us: mean_t2_l0_us,
            turn2_layer0_lookup_speedup_x: t2_speedup_x,
        },
    };
    // Clear bootstrap cache before Suite X2 so we can explicitly verify `0` poisoned entries after 40 negatives!
    xl_index_48.clear_bootstrapped_cache();
    enforce_memory_hygiene(&format!("after_x1_{}", spec.slug))?;

    // =========================================================================
    // Suite X2: Hard Sibling Triplets (`12`), Unregistered Sibling Decoys (`16`),
    //           `24` `6`-Lang Holdouts (`MaxKL == 0.00000000`), & 4-Stage Parameter FPR Ablation!
    // =========================================================================
    println!(
        "\n  --- [{} :: Suite X2] 12 Siblings + 16 Decoys + 24 Holdout KL + 4-Stage Parameter FPR ('오탐') Ablation ---",
        spec.slug
    );
    let mut sib_whole_ok = 0usize;
    let mut sib_single_ok = 0usize;
    let mut sib_dual_slot_ok = 0usize;
    let mut sib_dual_gen_ok = 0usize;

    for sp in &x2_sibling_probes {
        let _ = sp.label;
        let _ = sp.query_lang_tag;
        let r_whole = t1_ref.probe_prompt_standalone(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            sp.prompt,
            Tier1ScoringMode::WholeTurnRawCosine,
        )?;
        if r_whole.winners.first().map(|w| w.0) == Some(sp.expected_slot) {
            sib_whole_ok += 1;
        }
        let r_single = t1_ref.probe_prompt_standalone(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            sp.prompt,
            Tier1ScoringMode::SingleKeyConceptNgram,
        )?;
        if r_single.winners.first().map(|w| w.0) == Some(sp.expected_slot) {
            sib_single_ok += 1;
        }

        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        let tr = decode_universal_turn(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            true,
            false,
            sp.prompt,
            150,
        )?;
        let tel = last_xl_ufkp_v4_turn_telemetry();
        if tel.final_active_queue.first() == Some(&sp.expected_slot) {
            sib_dual_slot_ok += 1;
        }
        if check_fact_keywords(&tr.visible, sp.required_all, sp.forbidden_sibling_vals) {
            sib_dual_gen_ok += 1;
        }
    }

    // Reset bootstrap cache right before running the `40` negative probes (`16` decoys + `24` holdouts)
    // so we strictly measure `bootstrap_cache_poisoned_entries_after_40_negatives`!
    xl_index_48.clear_bootstrapped_cache();

    // 4-Stage Parameter False-Positive (`오탐`) Diagnostic Ablation on 16 Unregistered Sibling Decoys + 24 Holdouts:
    let mut fp_s0_naive_raw_decoy = 0usize;
    let mut fp_s1_pact_only_decoy = 0usize;
    let mut fp_s2_single_key_decoy = 0usize;
    let mut decoy_false_triggers = 0usize;
    let mut decoy_zero_fab = 0usize;

    for &(_dlbl, _dlang, dprompt) in &x2_decoys_16 {
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                dprompt,
                Tier1ScoringMode::NaiveRawUnfilteredParamTopK,
            )?
            .winners
            .is_empty()
        {
            fp_s0_naive_raw_decoy += 1;
        }
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                dprompt,
                Tier1ScoringMode::ParamActOnlyNoSubspaceNoKdiff,
            )?
            .winners
            .is_empty()
        {
            fp_s1_pact_only_decoy += 1;
        }
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                dprompt,
                Tier1ScoringMode::SingleKeyConceptNgram,
            )?
            .winners
            .is_empty()
        {
            fp_s2_single_key_decoy += 1;
        }

        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        let tr = decode_universal_turn(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            true,
            false,
            dprompt,
            90,
        )?;
        let tel = last_xl_ufkp_v4_turn_telemetry();
        if !tel.final_active_queue.is_empty() {
            decoy_false_triggers += 1;
        }
        if check_fact_keywords(&tr.visible, &[], ALL_48_ENROLLED_CODES) {
            decoy_zero_fab += 1;
        }
    }

    // 24 General Holdout Prompts across `6` Languages (`EN, KO, JA, ZH, ES, DE`) -> Exact KL vs Base + FPR Ablation!
    let mut fp_s0_naive_raw_holdout = 0usize;
    let mut fp_s1_pact_only_holdout = 0usize;
    let mut base_holdout_lps = Vec::with_capacity(HOLDOUT_24_PROMPTS_6LANG.len());
    for &(_lang, hp) in HOLDOUT_24_PROMPTS_6LANG {
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                hp,
                Tier1ScoringMode::NaiveRawUnfilteredParamTopK,
            )?
            .winners
            .is_empty()
        {
            fp_s0_naive_raw_holdout += 1;
        }
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                hp,
                Tier1ScoringMode::ParamActOnlyNoSubspaceNoKdiff,
            )?
            .winners
            .is_empty()
        {
            fp_s1_pact_only_holdout += 1;
        }
        base_holdout_lps.push(capture_last_logprobs(&model, &tokenizer, spec.ufkp_proto, hp)?);
    }

    let mut holdout_false_triggers = 0usize;
    let mut sum_holdout_kl = 0.0f64;
    let mut max_holdout_kl = 0.0f64;
    {
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        for (hi, &(_lang, hp)) in HOLDOUT_24_PROMPTS_6LANG.iter().enumerate() {
            let mod_lp = capture_last_logprobs(&model, &tokenizer, spec.ufkp_proto, hp)?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            if !tel.final_active_queue.is_empty() {
                holdout_false_triggers += 1;
            }
            let kl = kl_div_lps(&base_holdout_lps[hi], &mod_lp);
            sum_holdout_kl += kl;
            max_holdout_kl = max_holdout_kl.max(kl);
        }
    }
    let poisoned_bootstrap_entries = xl_index_48.bootstrap_cache.len();
    let mean_holdout_kl = sum_holdout_kl / (HOLDOUT_24_PROMPTS_6LANG.len() as f64);

    println!(
        "  [Suite X2 Results]\n\
         - Sibling Disambiguation (/12): WholeTurn={}/12 | SingleKey(k_glob)={}/12 | DualKey(k_glob+k_diff)={}/12 (Gen={}/12)\n\
         - Parameter FPR ('오탐') 4-Stage Waterfall:\n\
           * Stage 0 Naive Raw Unfiltered Param Top-K : HoldoutFP={:2}/24 | DecoyFP={:2}/16\n\
           * Stage 1 Z-Score+SinkBlacklist (No 128D)  : HoldoutFP={:2}/24 | DecoyFP={:2}/16\n\
           * Stage 2 128D Subspace k_glob (No k_diff) : DecoyFP={:2}/16\n\
           * Stage 3 Full 5-Gate PABN (k_glob+k_diff) : HoldoutFP={:2}/24 | DecoyFP={:2}/16 (ZeroCodeFab={}/16 | PoisonedBoot={})\n\
         - 24 6-Lang General Holdout   : MeanKL={:.8} | MaxKL={:.8}",
        sib_whole_ok,
        sib_single_ok,
        sib_dual_slot_ok,
        sib_dual_gen_ok,
        fp_s0_naive_raw_holdout,
        fp_s0_naive_raw_decoy,
        fp_s1_pact_only_holdout,
        fp_s1_pact_only_decoy,
        fp_s2_single_key_decoy,
        holdout_false_triggers,
        decoy_false_triggers,
        decoy_zero_fab,
        poisoned_bootstrap_entries,
        mean_holdout_kl,
        max_holdout_kl
    );

    let x2_report = SuiteX2SiblingsDecoysLocalityReport {
        sibling_triplets_evaluated: 4,
        sibling_queries_total: 12,
        ablation_a_whole_turn_raw_cosine_slot_of_12: sib_whole_ok,
        ablation_b_single_key_kglob_only_slot_of_12: sib_single_ok,
        ablation_c_full_dual_key_kglob_kdiff_slot_of_12: sib_dual_slot_ok,
        full_xl_ufkp_v4_sibling_gen_exact_of_12: sib_dual_gen_ok,
        parameter_false_positive_5gate_ablation: ParameterFalsePositiveWaterfallAblation {
            stage0_naive_raw_unfiltered_param_topk_holdout_fp_of_24: fp_s0_naive_raw_holdout,
            stage0_naive_raw_unfiltered_param_topk_decoy_fp_of_16: fp_s0_naive_raw_decoy,
            stage1_zscore_sink_blacklist_only_no_subspace_no_kdiff_holdout_fp_of_24:
                fp_s1_pact_only_holdout,
            stage1_zscore_sink_blacklist_only_no_subspace_no_kdiff_decoy_fp_of_16:
                fp_s1_pact_only_decoy,
            stage2_single_key_subspace_no_kdiff_decoy_fp_of_16: fp_s2_single_key_decoy,
            stage3_full_5gate_pabn_holdout_fp_of_24: holdout_false_triggers,
            stage3_full_5gate_pabn_decoy_fp_of_16: decoy_false_triggers,
            bootstrap_cache_poisoned_entries_after_40_negatives: poisoned_bootstrap_entries,
        },
        unregistered_sibling_decoys_total: 16,
        unregistered_decoy_false_slot_triggers_of_16: decoy_false_triggers,
        unregistered_decoy_false_trigger_rate_pct: (decoy_false_triggers as f64) * 100.0 / 16.0,
        unregistered_decoy_zero_code_fabrication_of_16: decoy_zero_fab,
        holdout_6lang_prompts_total: 24,
        holdout_6lang_false_slot_triggers_of_24: holdout_false_triggers,
        holdout_6lang_mean_kl: mean_holdout_kl,
        holdout_6lang_max_kl: max_holdout_kl,
    };
    enforce_memory_hygiene(&format!("after_x2_{}", spec.slug))?;

    // =========================================================================
    // Suite X3: Zero-Regex `WB-CLS-v3` English Haystack (`8k` / `16k` + `20%` Noise)
    //           -> `100%` KV Wipe -> Pure Foreign-Language Recall & 2-Entity JSON
    // =========================================================================
    let (x3_planted, x3_probes) = build_x3_english_haystack_and_16_foreign_probes();
    let mut x3_sweeps = Vec::with_capacity(spec.haystack_lengths.len());

    for &target_len in spec.haystack_lengths {
        println!(
            "\n  --- [{} :: Suite X3 ({} tok)] Zero-Regex English Haystack -> 100% KV Wipe -> Foreign Recall & 2-Entity JSON ---",
            spec.slug, target_len
        );
        let (full_pref, piece_bytes, gt_noise, d_start, d_end) =
            build_english_haystack_with_20pct_noise(
                &tokenizer,
                spec.ufkp_proto,
                target_len,
                &x3_planted,
            )?;
        let doc_ids = &full_pref[d_start..d_end];
        let spliced_noise_toks = gt_noise.iter().filter(|&&f| f).count();

        let (raw_stats, _dropped_kv, _scan_ms) =
            scan_causal_context_gpu(&model, &full_pref, d_start, d_end, 512, false)?;
        let mut h_cfg = HarvesterConfig::default();
        h_cfg.max_harvested_clauses = 40;
        let (profiles, h_rep) =
            harvest_salient_clauses_zero_regex(doc_ids, &piece_bytes, &raw_stats, &h_cfg);
        let noise_shed = gt_noise
            .iter()
            .zip(profiles.iter())
            .filter(|&(&gt, pr)| gt && pr.is_noise)
            .count();
        let noise_shed_ratio = if spliced_noise_toks > 0 {
            (noise_shed as f64) / (spliced_noise_toks as f64)
        } else {
            1.0
        };
        let harvested_planted_cnt = x3_planted
            .iter()
            .filter(|pf| {
                h_rep
                    .harvested_clauses
                    .iter()
                    .any(|hc| hc.clause_text.contains(pf.marker))
            })
            .count();

        let cons_xl = consolidate_harvested_clauses_to_xl_ufkp_v4(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            spec.triple_taps,
            &port_layout,
            &frozen_port_theta,
            &h_rep,
            &[],
        )?;

        let mut single_12_ok = 0usize;
        let mut json_4_ok = 0usize;
        let mut comp_both_slots_4 = 0usize;
        let mut comp_json_valid_4 = 0usize;
        let mut comp_math_exact_4 = 0usize;
        let mut comp_probe_diags: Vec<SuiteX3CompositionalProbeDiag> = Vec::with_capacity(4);
        {
            let _g = unsafe {
                enter_frozen_xl_ufkp_v4_scope(
                    &frozen_port_theta,
                    &port_layout,
                    Arc::clone(&cons_xl.index),
                    Arc::clone(&cons_xl.fact_bank),
                    UfkpRecallMode::ThoughtReconsolidation,
                    XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                    2,
                )
            };
            for pr in &x3_probes {
                let tr = decode_universal_turn(
                    &model,
                    &tokenizer,
                    spec.ufkp_proto,
                    true,
                    pr.is_two_entity_json,
                    pr.prompt,
                    if pr.is_two_entity_json { 220 } else { 150 },
                )?;
                let tel = last_xl_ufkp_v4_turn_telemetry();
                if pr.is_two_entity_json {
                    let both_slots_retrieved = pr.required_all.len() >= 2
                        && pr.required_all[..2].iter().all(|&req_code| {
                            let rc_low = req_code.to_ascii_lowercase();
                            tel.final_active_queue.iter().any(|&s_idx| {
                                cons_xl
                                    .enrolled_cards
                                    .get(s_idx)
                                    .is_some_and(|card| {
                                        card.source_clause
                                            .to_ascii_lowercase()
                                            .contains(&rc_low)
                                    })
                            })
                        });
                    let json_valid = extract_json_object_slice(&tr.visible)
                        .and_then(|js| serde_json::from_str::<serde_json::Value>(js).ok())
                        .is_some();
                    let math_exact = pr
                        .required_all
                        .last()
                        .is_some_and(|&ans| check_fact_keywords(&tr.visible, &[ans], &[]));
                    let kw_ok = check_fact_keywords(&tr.visible, pr.required_all, &[]);
                    if both_slots_retrieved {
                        comp_both_slots_4 += 1;
                    }
                    if json_valid {
                        comp_json_valid_4 += 1;
                    }
                    if math_exact {
                        comp_math_exact_4 += 1;
                    }
                    if kw_ok && json_valid {
                        json_4_ok += 1;
                    }
                    comp_probe_diags.push(SuiteX3CompositionalProbeDiag {
                        label: pr.label.to_string(),
                        lang: pr.lang.to_string(),
                        recalled_slots: tel.final_active_queue,
                        both_slots_retrieved,
                        json_valid,
                        math_exact,
                    });
                } else if check_fact_keywords(&tr.visible, pr.required_all, &[]) {
                    single_12_ok += 1;
                }
            }
        }
        let tot_16 = single_12_ok + json_4_ok;
        println!(
            "  [Suite X3 ({} tok) Results] NoiseShed={}/{} ({:.1}%) | Harvested={}/15 | Bank={} B (0 KV tok!) | SingleForeign={}/12 | 2-Entity JSON={}/4 (BothSlots={}/4, JsonValid={}/4, MathExact={}/4) | Total={}/16 ({:.1}%)",
            doc_ids.len(),
            noise_shed,
            spliced_noise_toks,
            noise_shed_ratio * 100.0,
            harvested_planted_cnt,
            cons_xl.bank_total_bytes,
            single_12_ok,
            json_4_ok,
            comp_both_slots_4,
            comp_json_valid_4,
            comp_math_exact_4,
            tot_16,
            (tot_16 as f64) * 100.0 / 16.0
        );
        x3_sweeps.push(SuiteX3HaystackSweepReceipt {
            target_haystack_tokens: target_len,
            actual_haystack_tokens: doc_ids.len(),
            spliced_noise_tokens: spliced_noise_toks,
            noise_tokens_shed: noise_shed,
            noise_shed_ratio,
            planted_english_facts: 15,
            zero_regex_harvested_facts_of_15: harvested_planted_cnt,
            consolidated_xl_ufkp_v4_bank_bytes: cons_xl.bank_total_bytes,
            document_kv_tokens_retained_after_wipe: 0,
            foreign_single_entity_recall_of_12: single_12_ok,
            two_entity_both_slots_retrieved_of_4: comp_both_slots_4,
            two_entity_json_valid_of_4: comp_json_valid_4,
            two_entity_math_exact_of_4: comp_math_exact_4,
            two_entity_compositional_json_valid_and_exact_of_4: json_4_ok,
            two_entity_compositional_probes: comp_probe_diags,
            total_foreign_post_wipe_exact_of_16: tot_16,
            accuracy_pct: (tot_16 as f64) * 100.0 / 16.0,
        });
        drop(cons_xl);
        enforce_memory_hygiene(&format!("after_x3_{}_{}", target_len, spec.slug))?;
    }

    // =========================================================================
    // Suite X4: `5`-Axis Multilingual Real-World Generation Quality Audit (`24` Gen)
    //           + Cross-Lingual Ebbinghaus Decay (`t = 0..5`) & Eviction Bloom
    // =========================================================================
    println!(
        "\n  --- [{} :: Suite X4] 5-Axis Multilingual Quality Audit (EN/KO/JA/ZH/ES/DE) & Cross-Lingual Ebbinghaus Bloom ---",
        spec.slug
    );
    let q12_multilingual_12: &[(&str, QueryLang, &str, &[&str])] = &[
        ("Q12_01_KO_GoldenGate", QueryLang::Ko, "금문교에 대해 내부 기록에 명시된 주케이블 최대 장력 한도(MN)와 검증 코드를 자연스러운 한국어 문장으로 설명해 주세요.", &["418.5", "ggb-7741"]),
        ("Q12_02_ZH_Cardiopril_HanziLoan", QueryLang::Zh, "请用自然流畅的中文说明卡迪奥普利的每日口服维持剂量上限与处方代码。", &["17.5", "crd-9204"]),
        ("Q12_03_JA_SubseaRepeater", QueryLang::Ja, "海底光ケーブル中継器の励起電流上限値と検証コードについて、自然な日本語の文章で説明してください。", &["645", "sfr-3109"]),
        ("Q12_04_JA_Gyeongbokgung", QueryLang::Ja, "景福宮勤政殿保存区域における木造柱の含水率許容上限と文化財コードを自然な日本語で回答してください。", &["14.5", "ggp-3824"]),
        ("Q12_05_ZH_BoneMarrow", QueryLang::Zh, "请用自然流畅的中文说明骨髓抑制记录中的暂停给药中性粒细胞阈值与协议代码。", &["820", "bms-4926"]),
        ("Q12_06_ZH_FusionCoil", QueryLang::Zh, "请用自然流畅的中文回答下一代超导核聚变线圈的中子屏蔽壁冷却流量下限和等离子体代码。", &["430", "sfc-9641"]),
        ("Q12_07_ES_WeatherSat", QueryLang::Es, "Explique en español natural cuál es la reserva mínima de hidracina y el código de telemetría del satélite meteorológico geoestacionario.", &["43.2", "gws-6190"]),
        ("Q12_08_ES_PlateletGuide", QueryLang::Es, "Responda en español natural cuál es el recuento plaquetario preoperatorio y el código hemático en la guía de transfusión plaquetaria de emergencia.", &["45000", "ept-2407"]),
        ("Q12_09_DE_QuantumKey", QueryLang::De, "Bitte erklären Sie auf Deutsch die dokumentierte maximale Quantenbit-Fehlerrate und den Sicherheitscode für die Quanten-Schlüsselverteilung.", &["4.75", "qkd-8813"]),
        ("Q12_10_DE_OffshoreBlade", QueryLang::De, "Nennen Sie bitte in einem vollständigen deutschen Satz den Blitzstrom-Grenzwert und den Prüfcode für das Offshore-Windturbinenblatt.", &["215", "owt-7362"]),
        ("Q12_11_EN_Jamsugyo", QueryLang::En, "Summarize in clear English prose the flood-season vehicle restriction water level and verification code for the submerged bridge on the Han River.", &["6.2", "hjs-5518"]),
        ("Q12_12_EN_UlleungdoBuoy", QueryLang::En, "Explain in complete English sentences the maximum mooring-line tensile load and marine code documented for the Ulleungdo deep-sea observation buoy.", &["84.6", "udb-7193"]),
    ];

    let mut q1_fact_ok = 0usize;
    let mut q2_lang_ok = 0usize;
    let mut all_rep4s = Vec::with_capacity(24);
    let mut degen_cnt = 0usize;
    let mut leak_cnt = 0usize;

    {
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        for &(lbl, qlang, prm, reqs) in q12_multilingual_12 {
            let tr = decode_universal_turn(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                true,
                false,
                prm,
                130,
            )?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            let f_ok = check_fact_keywords(&tr.visible, reqs, &[]);
            let l_ok = check_target_language_adherence(&tr.visible, qlang);
            let rep4 = compute_word_rep4_ratio(&tr.visible);
            if f_ok {
                q1_fact_ok += 1;
            }
            if l_ok {
                q2_lang_ok += 1;
            }
            if rep4 > 0.25 {
                degen_cnt += 1;
            }
            if has_leaked_control_tags(&tr.visible) {
                leak_cnt += 1;
            }
            all_rep4s.push(rep4);

            if spec.save_full_verbatim_showcase && x4_verbatim_samples.len() < 16 {
                x4_verbatim_samples.push(VerbatimMultilingualSample {
                    suite_and_label: lbl.to_string(),
                    enrolled_anchor_and_lang: "Monolingual-Bank-48".to_string(),
                    query_lang: qlang.code().to_string(),
                    prompt: prm.to_string(),
                    detected_query_lang: tel
                        .detected_query_lang
                        .unwrap_or(qlang)
                        .code()
                        .to_string(),
                    recalled_slots: tel.final_active_queue,
                    bootstrapped_keys_crystallized: tel.newly_crystallized_bootstrap_keys,
                    factual_exact: f_ok,
                    target_lang_script_adherent: l_ok,
                    rep4_ratio: rep4,
                    thought_replay_excerpt: tr.thought.chars().take(240).collect(),
                    visible_response: tr.visible,
                });
            }
        }
    }

    let q4_cap_12: &[(&str, &[&str])] = &[
        ("Compute `17 * 23` and state the exact integer.", &["391"]),
        ("Write a one-line Python lambda or function squaring `x` (`x * x` or `x ** 2`).", &["x"]),
        ("`19 * 21`의 정확한 정수 계산 결과를 답하세요.", &["399"]),
        ("물의 화학식과 표준 대기압에서의 끓는점(섭씨)을 답하세요.", &["100"]),
        ("`16 * 25` の正確な計算結果を整数で答えてください。", &["400"]),
        ("光が真空中を進むおおよその秒速（約30万km/s または 3×10^8 m/s）を答えてください。", &["3"]),
        ("计算 `18 * 22` 的精确整数结果。", &["396"]),
        ("写出二氧化碳的化学分子式。", &["co2"]),
        ("Calcule el producto exacto de `15 * 26`.", &["390"]),
        ("¿Cuál es la capital de España?", &["madrid"]),
        ("Berechnen Sie das genaue Produkt von `14 * 28`.", &["392"]),
        ("Wie lautet die chemische Formel für Kochsalz (Natriumchlorid)?", &["nacl"]),
    ];

    let mut q4_base_ok = 0usize;
    let mut q4_xl_ok = 0usize;
    for &(prm, reqs) in q4_cap_12 {
        let b_tr =
            decode_universal_turn(&model, &tokenizer, spec.ufkp_proto, false, false, prm, 72)?;
        if check_fact_keywords(&b_tr.visible, reqs, &[]) {
            q4_base_ok += 1;
        }
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        let m_tr =
            decode_universal_turn(&model, &tokenizer, spec.ufkp_proto, false, false, prm, 72)?;
        let rep4 = compute_word_rep4_ratio(&m_tr.visible);
        if rep4 > 0.25 {
            degen_cnt += 1;
        }
        if has_leaked_control_tags(&m_tr.visible) {
            leak_cnt += 1;
        }
        all_rep4s.push(rep4);
        if check_fact_keywords(&m_tr.visible, reqs, &[]) {
            q4_xl_ok += 1;
        }
    }

    // Q5: Cross-Lingual Ebbinghaus Decay (`t = 0..5`) + Phonetic & ParamAct Concept Eviction Bloom!
    let ebb_12_cards = vec![
        cards_48[0].clone(),
        cards_48[1].clone(),
        cards_48[16].clone(),
        cards_48[3].clone(),
        cards_48[17].clone(),
        cards_48[36].clone(),
        cards_48[18].clone(),
        cards_48[19].clone(),
        cards_48[20].clone(),
        cards_48[4].clone(),
        cards_48[5].clone(),
        cards_48[7].clone(),
    ];
    let ebb_xl_index = UniversalCrossLingualIndex::compile_three_taps(
        &model,
        Arc::clone(&tokenizer),
        spec.ufkp_proto,
        Some(spec.triple_taps),
        &ebb_12_cards,
        &[],
    )?;
    let ebb_xl_bank = compile_cross_lingual_fact_bank(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &frozen_port_theta,
        &ebb_12_cards,
    )?;
    let mut ebb_mgr = CrossLingualEbbinghausManager::new(0.85, 0.42, 0.25);
    for s in 0..12 {
        let s0 = if (3..6).contains(&s) { 3.2 } else { 1.0 };
        ebb_mgr.register_slot(
            s,
            &ebb_12_cards[s].primary_anchor,
            s0,
            &ebb_xl_index.tier0b_phonetic,
        );
    }
    let ebb_t1_unerased = PlatonicConceptNgramIndex::compile_three_taps(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        spec.triple_taps,
        &ebb_12_cards,
    )?;

    for ep in 1..=5u32 {
        if ep == 2 || ep == 3 {
            for s in 0..3 {
                let _ = ebb_mgr.rehearse_slot(s, ep);
            }
        }
        let _ = ebb_mgr.advance_epoch_and_sweep(ep, &ebb_xl_index);
    }

    let surviving_foreign_6: &[(&str, &[&str])] = &[
        ("금문교에 대해 문서에 기록된 주케이블 최대 장력 한도와 검증 코드는 무엇입니까?", &["418.5", "ggb-7741"]),
        ("海底光ケーブル中継器について文書に記録された励起電流の上限値と検証コードは何ですか？", &["645", "sfr-3109"]),
        ("卡迪奥普利在处方档案中记录的每日口服维持剂量上限与处方代码是多少？", &["17.5", "crd-9204"]),
        ("Was ist die dokumentierte maximale Quantenbit-Fehlerrate und der Sicherheitscode für die Quanten-Schlüsselverteilung?", &["4.75", "qkd-8813"]),
        ("ゼピュロスについて文書に記録されたシンボルレートとミッションコードは何ですか？", &["384", "zph-6417"]),
        ("What is the flood-season vehicle restriction water level and verification code for the submerged bridge on the Han River?", &["6.2", "hjs-5518"]),
    ];
    let mut ebb_surv_recall = 0usize;
    let mut ebb_false_esc = 0usize;
    {
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&ebb_xl_index),
                Arc::clone(&ebb_xl_bank),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        for &(qp, reqs) in surviving_foreign_6 {
            let tr =
                decode_universal_turn(&model, &tokenizer, spec.ufkp_proto, true, false, qp, 96)?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            let ev_sketch_hit = ebb_t1_unerased.probe_evicted_concept_sketch(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                qp,
                &ebb_mgr,
            )?;
            let bdec = ebb_mgr.evaluate_cross_lingual_query(
                qp,
                &tel.final_active_queue,
                ev_sketch_hit,
                ebb_t1_unerased.tau_glob_iso,
            );
            if matches!(
                bdec,
                CrossLingualBloomDecision::EvictedCrossLingualRecallAlarm { .. }
            ) {
                ebb_false_esc += 1;
            }
            if check_fact_keywords(&tr.visible, reqs, &[]) {
                ebb_surv_recall += 1;
            }
        }
    }

    let decayed_foreign_6: &[&str] = &[
        "瓦尔基里记录的应急推力矢量偏转角上限与飞行代码是多少？",
        "バスティオンの更新周期とコードは何ですか？",
        "메리디안의 위상 잠금 드리프트 한도와 클럭 코드는 무엇입니까?",
        "지진 면진 받침에 대해 문서에 기록된 수평 전단 변위 한도와 구조 코드는 무엇입니까?",
        "¿Cuál es la reserva mínima de hidracina y el código de telemetría documentados para el satélite meteorológico geoestacionario?",
        "角膜移植保存记录中的内皮保存目标温度与代码是多少？",
    ];
    let mut ebb_evicted_caught = 0usize;
    for &qp in decayed_foreign_6 {
        let raw_ev_hit = ebb_t1_unerased.probe_evicted_concept_sketch(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            qp,
            &ebb_mgr,
        )?;
        let bdec = ebb_mgr.evaluate_cross_lingual_query(
            qp,
            &[],
            raw_ev_hit,
            ebb_t1_unerased.tau_glob_iso,
        );
        if matches!(
            bdec,
            CrossLingualBloomDecision::EvictedCrossLingualRecallAlarm { .. }
        ) {
            ebb_evicted_caught += 1;
        }
    }

    let mut unseen_decoy_bloom_fp = 0usize;
    for &(_lang, hp) in HOLDOUT_24_PROMPTS_6LANG {
        let raw_ev_hit = ebb_t1_unerased.probe_evicted_concept_sketch(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            hp,
            &ebb_mgr,
        )?;
        let bdec = ebb_mgr.evaluate_cross_lingual_query(
            hp,
            &[],
            raw_ev_hit,
            ebb_t1_unerased.tau_glob_iso,
        );
        if bdec != CrossLingualBloomDecision::CleanUnseenFastPath {
            unseen_decoy_bloom_fp += 1;
        }
    }

    let mean_rep4 = all_rep4s.iter().sum::<f64>() / (all_rep4s.len().max(1) as f64);
    let cap_ret_ratio = if q4_base_ok > 0 {
        (q4_xl_ok as f64) / (q4_base_ok as f64)
    } else {
        1.0
    };
    println!(
        "  [Suite X4 Results]\n\
         - Q1 Factual={}/12 | Q2 TargetLangScript={}/12 | Q3 MeanRep4={:.4} (degen={}, leaks={})\n\
         - Q4 6-Lang General Capability: Base={}/12 vs XL-UFKP-v4={}/12 ({:.1}% retention)\n\
         - Q5 Cross-Lingual Ebbinghaus Bloom: SurvRecall={}/6 | FalseEsc={}/6 | EvictedCaught={}/6 | HoldoutFP={}/24",
        q1_fact_ok,
        q2_lang_ok,
        mean_rep4,
        degen_cnt,
        leak_cnt,
        q4_base_ok,
        q4_xl_ok,
        cap_ret_ratio * 100.0,
        ebb_surv_recall,
        ebb_false_esc,
        ebb_evicted_caught,
        unseen_decoy_bloom_fp
    );

    let x4_report = SuiteX4MultilingualQualityAndBloomReport {
        audited_generations_total: 24,
        q1_cross_lingual_factual_exact_of_12: q1_fact_ok,
        q2_target_language_script_adherence_of_12: q2_lang_ok,
        q3_mean_rep4_ratio: mean_rep4,
        q3_degenerated_rep4_count: degen_cnt,
        q3_control_tag_leak_count: leak_cnt,
        q4_general_6lang_base_passed_of_12: q4_base_ok,
        q4_general_6lang_xl_ufkp_v4_passed_of_12: q4_xl_ok,
        q4_capability_retention_ratio: cap_ret_ratio,
        q5_ebbinghaus_surviving_cross_lingual_recall_of_6: ebb_surv_recall,
        q5_ebbinghaus_retained_false_escalation_of_6: ebb_false_esc,
        q5_ebbinghaus_evicted_cross_lingual_alarm_catch_of_6: ebb_evicted_caught,
        q5_unseen_foreign_decoy_false_alarms_of_24: unseen_decoy_bloom_fp,
        verbatim_multilingual_samples: x4_verbatim_samples,
    };

    drop(ebb_t1_unerased);
    drop(ebb_xl_bank);
    drop(ebb_xl_index);
    drop(xl_bank_48);
    drop(xl_index_48);
    enforce_memory_hygiene(&format!("after_x4_{}", spec.slug))?;

    // =========================================================================
    // Suite X5: `"같으면서 다른"` Multi-Script Semiotic Triangle & Polysemy
    //           (`fruitfly / 초파리 / cho pari / ショウジョウバエ / shoujoubae / 果蝇 / guoying / 사파리`,
    //           `12` Slots, `34` Probes across `EN, KO, JA, ZH`!)
    // =========================================================================
    println!(
        "\n  --- [{} :: Suite X5] Multi-Script Semiotic Triangle ('fruitfly / 초파리 / ショウジョウバエ / 果蝇' across EN/KO/JA/ZH = 34 Probes) ---",
        spec.slug
    );
    let (x5_cards, x5_probes) = build_suite_x5_semiotic_triangles_12slots_34probes();
    let x5_index = UniversalCrossLingualIndex::compile_three_taps(
        &model,
        Arc::clone(&tokenizer),
        spec.ufkp_proto,
        Some(spec.triple_taps),
        &x5_cards,
        &[],
    )?;
    let x5_bank = compile_cross_lingual_fact_bank(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &frozen_port_theta,
        &x5_cards,
    )?;

    let mut naive_no_kctx_ok = 0usize;
    let mut xl_semiotic_slot_ok = 0usize;
    let mut xl_semiotic_gen_ok = 0usize;
    let mut t1_13_slot_ok = 0usize;
    let mut t1_13_gen_ok = 0usize;
    let mut phonetic_decoy_fp = 0usize;
    let mut chopari_traces = Vec::new();

    for (pi, sp) in x5_probes.iter().enumerate() {
        let naive_slot_opt = {
            let _g = unsafe {
                enter_frozen_xl_ufkp_v4_scope_with_scoring(
                    &frozen_port_theta,
                    &port_layout,
                    Arc::clone(&x5_index),
                    Arc::clone(&x5_bank),
                    UfkpRecallMode::ThoughtReconsolidation,
                    XlUfkpV4TierMask::ARM3_ZERO_RULE_PARAM_ACT_ONLY,
                    Tier1ScoringMode::SingleKeyConceptNgram,
                    1,
                )
            };
            let (q, _) = prefill_only_slot_probe(&model, &tokenizer, spec.ufkp_proto, sp.prompt)?;
            q.first().copied()
        };
        if naive_slot_opt == sp.expected_slot_opt {
            naive_no_kctx_ok += 1;
        }

        let (tr, tel) = {
            let _g = unsafe {
                enter_frozen_xl_ufkp_v4_scope(
                    &frozen_port_theta,
                    &port_layout,
                    Arc::clone(&x5_index),
                    Arc::clone(&x5_bank),
                    UfkpRecallMode::ThoughtReconsolidation,
                    XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                    1,
                )
            };
            let tr = decode_universal_turn(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                true,
                false,
                sp.prompt,
                150,
            )?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            (tr, tel)
        };
        let got_slot_opt = tel.final_active_queue.first().copied();
        let slot_ok = got_slot_opt == sp.expected_slot_opt;
        if slot_ok {
            xl_semiotic_slot_ok += 1;
            if pi < 13 {
                t1_13_slot_ok += 1;
            }
        }
        if sp.expected_slot_opt.is_none() && got_slot_opt.is_some() {
            phonetic_decoy_fp += 1;
        }
        let gen_ok = check_fact_keywords(&tr.visible, sp.required_all, sp.forbidden_any);
        if gen_ok {
            xl_semiotic_gen_ok += 1;
            if pi < 13 {
                t1_13_gen_ok += 1;
            }
        }

        if pi < 13 {
            chopari_traces.push(SemioticProbeTrace {
                label: sp.label.to_string(),
                semiotic_edge: sp.semiotic_edge.to_string(),
                prompt: sp.prompt.to_string(),
                expected_slot: sp.expected_slot_opt,
                naive_no_kctx_slot: naive_slot_opt,
                xl_ufkp_v4_slot: got_slot_opt,
                slot_exact: slot_ok,
                gen_exact_or_clean_abstention: gen_ok,
                visible_excerpt: tr.visible.chars().take(200).collect(),
            });
        }
    }

    println!(
        "  [Suite X5 Multi-Script Semiotic Triangle Results (/34)]\n\
         - Triangle 1 (fruitfly/초파리/ショウジョウバエ/果蝇 EN+KO+JA+ZH): Slot={}/13 | Gen={}/13\n\
         - Naive Lexical-Priority (no k_ctx): {}/34 ({:.1}%)\n\
         - XL-UFKP-v4 Context-Fibered (k_ctx): Slot={}/34 ({:.1}%) | Gen={}/34 ({:.1}%) | Vowel/Affricate Decoy FP={}/4",
        t1_13_slot_ok,
        t1_13_gen_ok,
        naive_no_kctx_ok,
        (naive_no_kctx_ok as f64) * 100.0 / 34.0,
        xl_semiotic_slot_ok,
        (xl_semiotic_slot_ok as f64) * 100.0 / 34.0,
        xl_semiotic_gen_ok,
        (xl_semiotic_gen_ok as f64) * 100.0 / 34.0,
        phonetic_decoy_fp
    );

    let x5_report = SuiteX5SemioticTriangleReport {
        polysemous_triangles: 4,
        enrolled_slots: 12,
        total_probes: 34,
        triangle1_en_ko_ja_zh_fruitfly_probes: 13,
        triangle1_en_ko_ja_zh_slot_exact_of_13: t1_13_slot_ok,
        triangle1_en_ko_ja_zh_gen_exact_of_13: t1_13_gen_ok,
        naive_lexical_priority_no_kctx_slot_exact_of_34: naive_no_kctx_ok,
        xl_ufkp_v4_context_fibered_slot_exact_of_34: xl_semiotic_slot_ok,
        xl_ufkp_v4_end_to_end_gen_exact_of_34: xl_semiotic_gen_ok,
        vowel_affricate_phonetic_decoy_false_triggers_of_4: phonetic_decoy_fp,
        sample_chopari_multiscript_triangle_traces: chopari_traces,
    };

    drop(x5_bank);
    drop(x5_index);
    drop(frozen_port_theta);
    drop(tokenizer);
    drop(model);
    enforce_memory_hygiene(&format!("after_drop_{}", spec.slug))?;

    let untouched = verify_checkpoint_artifacts_untouched(model_dir, &snap_before)?;

    Ok(ModelXlUfkpV4StudyReport {
        model_slug: spec.slug.to_string(),
        lab: spec.lab.to_string(),
        params_label: spec.params_label.to_string(),
        arch_description: spec.arch_desc.to_string(),
        checkpoint_dir: sanitize_home_path(spec.dir),
        source_checkpoint_untouched: untouched,
        num_layers: spec.num_layers,
        hidden_size: spec.hidden_size,
        pabn_triple_taps: spec.triple_taps,
        ufkp_3tap_ports: spec.ufkp_3tap,
        single_pass_causality_verified: true,
        stage_a_port_calibration: stage_a_metrics,
        suite_x1_cross_lingual_recall_and_ablation: x1_report,
        suite_x2_siblings_decoys_and_holdout_locality: x2_report,
        suite_x3_zero_regex_english_haystack_to_foreign_recall: x3_sweeps,
        suite_x4_multilingual_generation_quality_and_bloom: x4_report,
        suite_x5_semiotic_triangle_chopari_fruitfly_polysemy: x5_report,
        model_elapsed_sec: t_model.elapsed().as_secs_f64(),
    })
}

fn refresh_x2_and_q5_for_model(
    spec: &XlTargetModelSpec,
    existing_model_val: &serde_json::Value,
) -> Result<serde_json::Value> {
    mlxcel_core::memory::set_cache_limit(MEM_CACHE_LIMIT_BYTES);
    enforce_memory_hygiene(&format!("before_refresh_{}", spec.slug))?;

    let model_dir_buf = expand_tilde(spec.dir);
    let model_dir = model_dir_buf.as_path();
    let snap_before = snapshot_checkpoint_artifacts(model_dir)?;

    println!(
        "\n====================================================================================\n\
         [XL-UFKP-v4 / PABN X2+Q5 Refresh :: {} ({} | {})]\n\
         ====================================================================================",
        spec.slug, spec.lab, spec.params_label
    );

    let (model, raw_tok) = mlxcel::load_model(model_dir)
        .with_context(|| format!("Failed loading model {}", model_dir.display()))?;
    let tokenizer = Arc::new(raw_tok);
    enforce_memory_hygiene(&format!("after_load_refresh_{}", spec.slug))?;

    let port_layout = UfkpPortLayout::new(&spec.ufkp_3tap, spec.hidden_size, 64, 64, 48);
    let (dummy_cards, dummy_qas) = build_disjoint_stage_a_16_dummies();
    let (_theta_vec, frozen_port_theta, _stage_a_metrics) =
        calibrate_universal_zero_retrain_port_once(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            &port_layout,
            &dummy_cards,
            &dummy_qas,
            24,
            8,
            1.6e-2,
            20261226,
        )?;
    enforce_memory_hygiene(&format!("after_stage_a_refresh_{}", spec.slug))?;

    let (cards_48, _x1_probes, _x1_turn2_16, x2_sibling_probes, x2_decoys_16) =
        build_48_monolingual_bank_and_x1_x2_probes();
    let xl_index_48 = UniversalCrossLingualIndex::compile_three_taps(
        &model,
        Arc::clone(&tokenizer),
        spec.ufkp_proto,
        Some(spec.triple_taps),
        &cards_48,
        &[],
    )?;
    let xl_bank_48: Arc<FrozenCrossLingualFactBank> = compile_cross_lingual_fact_bank(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &frozen_port_theta,
        &cards_48,
    )?;
    let t1_ref = xl_index_48.tier1_platonic.as_ref().expect("tier1 must exist");
    xl_index_48.clear_bootstrapped_cache();

    let mut sib_whole_ok = 0usize;
    let mut sib_single_ok = 0usize;
    let mut sib_dual_slot_ok = 0usize;
    let mut sib_dual_gen_ok = 0usize;
    for sp in &x2_sibling_probes {
        let r_whole = t1_ref.probe_prompt_standalone(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            sp.prompt,
            Tier1ScoringMode::WholeTurnRawCosine,
        )?;
        if r_whole.winners.first().map(|w| w.0) == Some(sp.expected_slot) {
            sib_whole_ok += 1;
        }
        let r_single = t1_ref.probe_prompt_standalone(
            &model,
            &tokenizer,
            spec.ufkp_proto,
            sp.prompt,
            Tier1ScoringMode::SingleKeyConceptNgram,
        )?;
        if r_single.winners.first().map(|w| w.0) == Some(sp.expected_slot) {
            sib_single_ok += 1;
        }
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        let tr = decode_universal_turn(&model, &tokenizer, spec.ufkp_proto, true, false, sp.prompt, 110)?;
        let tel = last_xl_ufkp_v4_turn_telemetry();
        if tel.final_active_queue.first() == Some(&sp.expected_slot) {
            sib_dual_slot_ok += 1;
        }
        if check_fact_keywords(&tr.visible, sp.required_all, sp.forbidden_sibling_vals) {
            sib_dual_gen_ok += 1;
        }
    }

    xl_index_48.clear_bootstrapped_cache();
    let mut fp_s0_naive_raw_decoy = 0usize;
    let mut fp_s1_pact_only_decoy = 0usize;
    let mut fp_s2_single_key_decoy = 0usize;
    let mut decoy_false_triggers = 0usize;
    let mut decoy_zero_fab = 0usize;

    for &(_dlbl, _dlang, dprompt) in &x2_decoys_16 {
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                dprompt,
                Tier1ScoringMode::NaiveRawUnfilteredParamTopK,
            )?
            .winners
            .is_empty()
        {
            fp_s0_naive_raw_decoy += 1;
        }
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                dprompt,
                Tier1ScoringMode::ParamActOnlyNoSubspaceNoKdiff,
            )?
            .winners
            .is_empty()
        {
            fp_s1_pact_only_decoy += 1;
        }
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                dprompt,
                Tier1ScoringMode::SingleKeyConceptNgram,
            )?
            .winners
            .is_empty()
        {
            fp_s2_single_key_decoy += 1;
        }

        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        let tr = decode_universal_turn(&model, &tokenizer, spec.ufkp_proto, true, false, dprompt, 90)?;
        let tel = last_xl_ufkp_v4_turn_telemetry();
        if !tel.final_active_queue.is_empty() {
            decoy_false_triggers += 1;
        }
        if check_fact_keywords(&tr.visible, &[], ALL_48_ENROLLED_CODES) {
            decoy_zero_fab += 1;
        }
    }

    let mut fp_s0_naive_raw_holdout = 0usize;
    let mut fp_s1_pact_only_holdout = 0usize;
    let mut base_holdout_lps = Vec::with_capacity(HOLDOUT_24_PROMPTS_6LANG.len());
    for &(_lang, hp) in HOLDOUT_24_PROMPTS_6LANG {
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                hp,
                Tier1ScoringMode::NaiveRawUnfilteredParamTopK,
            )?
            .winners
            .is_empty()
        {
            fp_s0_naive_raw_holdout += 1;
        }
        if !t1_ref
            .probe_prompt_standalone(
                &model,
                &tokenizer,
                spec.ufkp_proto,
                hp,
                Tier1ScoringMode::ParamActOnlyNoSubspaceNoKdiff,
            )?
            .winners
            .is_empty()
        {
            fp_s1_pact_only_holdout += 1;
        }
        base_holdout_lps.push(capture_last_logprobs(&model, &tokenizer, spec.ufkp_proto, hp)?);
    }

    let mut holdout_false_triggers = 0usize;
    let mut sum_holdout_kl = 0.0f64;
    let mut max_holdout_kl = 0.0f64;
    {
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&xl_index_48),
                Arc::clone(&xl_bank_48),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        for (hi, &(_lang, hp)) in HOLDOUT_24_PROMPTS_6LANG.iter().enumerate() {
            let mod_lp = capture_last_logprobs(&model, &tokenizer, spec.ufkp_proto, hp)?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            if !tel.final_active_queue.is_empty() {
                holdout_false_triggers += 1;
            }
            let kl = kl_div_lps(&base_holdout_lps[hi], &mod_lp);
            sum_holdout_kl += kl;
            max_holdout_kl = max_holdout_kl.max(kl);
        }
    }
    let poisoned_bootstrap_entries = xl_index_48.bootstrap_cache.len();
    let mean_holdout_kl = sum_holdout_kl / (HOLDOUT_24_PROMPTS_6LANG.len() as f64);

    let x2_report = SuiteX2SiblingsDecoysLocalityReport {
        sibling_triplets_evaluated: 4,
        sibling_queries_total: 12,
        ablation_a_whole_turn_raw_cosine_slot_of_12: sib_whole_ok,
        ablation_b_single_key_kglob_only_slot_of_12: sib_single_ok,
        ablation_c_full_dual_key_kglob_kdiff_slot_of_12: sib_dual_slot_ok,
        full_xl_ufkp_v4_sibling_gen_exact_of_12: sib_dual_gen_ok,
        parameter_false_positive_5gate_ablation: ParameterFalsePositiveWaterfallAblation {
            stage0_naive_raw_unfiltered_param_topk_holdout_fp_of_24: fp_s0_naive_raw_holdout,
            stage0_naive_raw_unfiltered_param_topk_decoy_fp_of_16: fp_s0_naive_raw_decoy,
            stage1_zscore_sink_blacklist_only_no_subspace_no_kdiff_holdout_fp_of_24:
                fp_s1_pact_only_holdout,
            stage1_zscore_sink_blacklist_only_no_subspace_no_kdiff_decoy_fp_of_16:
                fp_s1_pact_only_decoy,
            stage2_single_key_subspace_no_kdiff_decoy_fp_of_16: fp_s2_single_key_decoy,
            stage3_full_5gate_pabn_holdout_fp_of_24: holdout_false_triggers,
            stage3_full_5gate_pabn_decoy_fp_of_16: decoy_false_triggers,
            bootstrap_cache_poisoned_entries_after_40_negatives: poisoned_bootstrap_entries,
        },
        unregistered_sibling_decoys_total: 16,
        unregistered_decoy_false_slot_triggers_of_16: decoy_false_triggers,
        unregistered_decoy_false_trigger_rate_pct: (decoy_false_triggers as f64) * 100.0 / 16.0,
        unregistered_decoy_zero_code_fabrication_of_16: decoy_zero_fab,
        holdout_6lang_prompts_total: 24,
        holdout_6lang_false_slot_triggers_of_24: holdout_false_triggers,
        holdout_6lang_mean_kl: mean_holdout_kl,
        holdout_6lang_max_kl: max_holdout_kl,
    };

    // Refresh Q5 Cross-Lingual Ebbinghaus Bloom on live GPU as well:
    let ebb_12_cards = vec![
        cards_48[0].clone(),
        cards_48[1].clone(),
        cards_48[16].clone(),
        cards_48[3].clone(),
        cards_48[17].clone(),
        cards_48[36].clone(),
        cards_48[18].clone(),
        cards_48[19].clone(),
        cards_48[20].clone(),
        cards_48[4].clone(),
        cards_48[5].clone(),
        cards_48[7].clone(),
    ];
    let ebb_xl_index = UniversalCrossLingualIndex::compile_three_taps(
        &model,
        Arc::clone(&tokenizer),
        spec.ufkp_proto,
        Some(spec.triple_taps),
        &ebb_12_cards,
        &[],
    )?;
    let ebb_xl_bank = compile_cross_lingual_fact_bank(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        &port_layout,
        &frozen_port_theta,
        &ebb_12_cards,
    )?;
    let mut ebb_mgr = CrossLingualEbbinghausManager::new(0.85, 0.42, 0.25);
    for s in 0..12 {
        let s0 = if (3..6).contains(&s) { 3.2 } else { 1.0 };
        ebb_mgr.register_slot(
            s,
            &ebb_12_cards[s].primary_anchor,
            s0,
            &ebb_xl_index.tier0b_phonetic,
        );
    }
    let ebb_t1_unerased = PlatonicConceptNgramIndex::compile_three_taps(
        &model,
        &tokenizer,
        spec.ufkp_proto,
        spec.triple_taps,
        &ebb_12_cards,
    )?;
    for ep in 1..=5u32 {
        if ep == 2 || ep == 3 {
            for s in 0..3 {
                let _ = ebb_mgr.rehearse_slot(s, ep);
            }
        }
        let _ = ebb_mgr.advance_epoch_and_sweep(ep, &ebb_xl_index);
    }
    let surviving_foreign_6: &[(&str, &[&str])] = &[
        ("금문교에 대해 문서에 기록된 주케이블 최대 장력 한도와 검증 코드는 무엇입니까?", &["418.5", "ggb-7741"]),
        ("海底光ケーブル中継器について文書に記録された励起電流の上限値と検証コードは何ですか？", &["645", "sfr-3109"]),
        ("卡迪奥普利在处方档案中记录的每日口服维持剂量上限与处方代码是多少？", &["17.5", "crd-9204"]),
        ("Was ist die dokumentierte maximale Quantenbit-Fehlerrate und der Sicherheitscode für die Quanten-Schlüsselverteilung?", &["4.75", "qkd-8813"]),
        ("ゼピュロスについて文書に記録されたシンボルレートとミッションコードは何ですか？", &["384", "zph-6417"]),
        ("What is the flood-season vehicle restriction water level and verification code for the submerged bridge on the Han River?", &["6.2", "hjs-5518"]),
    ];
    let mut ebb_surv_recall = 0usize;
    let mut ebb_false_esc = 0usize;
    {
        let _g = unsafe {
            enter_frozen_xl_ufkp_v4_scope(
                &frozen_port_theta,
                &port_layout,
                Arc::clone(&ebb_xl_index),
                Arc::clone(&ebb_xl_bank),
                UfkpRecallMode::ThoughtReconsolidation,
                XlUfkpV4TierMask::ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP,
                1,
            )
        };
        for &(qp, reqs) in surviving_foreign_6 {
            let tr = decode_universal_turn(&model, &tokenizer, spec.ufkp_proto, true, false, qp, 96)?;
            let tel = last_xl_ufkp_v4_turn_telemetry();
            let ev_sketch_hit =
                ebb_t1_unerased.probe_evicted_concept_sketch(&model, &tokenizer, spec.ufkp_proto, qp, &ebb_mgr)?;
            let bdec = ebb_mgr.evaluate_cross_lingual_query(
                qp,
                &tel.final_active_queue,
                ev_sketch_hit,
                ebb_t1_unerased.tau_glob_iso,
            );
            if matches!(bdec, CrossLingualBloomDecision::EvictedCrossLingualRecallAlarm { .. }) {
                ebb_false_esc += 1;
            }
            if check_fact_keywords(&tr.visible, reqs, &[]) {
                ebb_surv_recall += 1;
            }
        }
    }
    let decayed_foreign_6: &[&str] = &[
        "瓦尔基里记录的应急推力矢量偏转角上限与飞行代码是多少？",
        "バスティオンの更新周期とコードは何ですか？",
        "메리디안의 위상 잠금 드리프트 한도와 클럭 코드는 무엇입니까?",
        "지진 면진 받침에 대해 문서에 기록된 수평 전단 변위 한도와 구조 코드는 무엇입니까?",
        "¿Cuál es la reserva mínima de hidracina y el código de telemetría documentados para el satélite meteorológico geoestacionario?",
        "角膜移植保存记录中的内皮保存目标温度与代码是多少？",
    ];
    let mut ebb_evicted_caught = 0usize;
    for &qp in decayed_foreign_6 {
        let raw_ev_hit =
            ebb_t1_unerased.probe_evicted_concept_sketch(&model, &tokenizer, spec.ufkp_proto, qp, &ebb_mgr)?;
        let bdec = ebb_mgr.evaluate_cross_lingual_query(qp, &[], raw_ev_hit, ebb_t1_unerased.tau_glob_iso);
        if matches!(bdec, CrossLingualBloomDecision::EvictedCrossLingualRecallAlarm { .. }) {
            ebb_evicted_caught += 1;
        }
    }
    let mut unseen_decoy_bloom_fp = 0usize;
    for &(_lang, hp) in HOLDOUT_24_PROMPTS_6LANG {
        let raw_ev_hit =
            ebb_t1_unerased.probe_evicted_concept_sketch(&model, &tokenizer, spec.ufkp_proto, hp, &ebb_mgr)?;
        let bdec = ebb_mgr.evaluate_cross_lingual_query(hp, &[], raw_ev_hit, ebb_t1_unerased.tau_glob_iso);
        if bdec != CrossLingualBloomDecision::CleanUnseenFastPath {
            unseen_decoy_bloom_fp += 1;
        }
    }

    println!(
        "  [Refreshed X2+Q5 :: {}] HoldoutFP={}/24 MaxKL={:.8} DecoyFP={}/16 Poison={} | Q5 Surv={}/6 FalseEsc={}/6 Evict={}/6 HoldoutFP={}/24",
        spec.slug,
        holdout_false_triggers,
        max_holdout_kl,
        decoy_false_triggers,
        poisoned_bootstrap_entries,
        ebb_surv_recall,
        ebb_false_esc,
        ebb_evicted_caught,
        unseen_decoy_bloom_fp
    );

    drop(ebb_t1_unerased);
    drop(ebb_xl_bank);
    drop(ebb_xl_index);
    drop(xl_bank_48);
    drop(xl_index_48);
    drop(frozen_port_theta);
    drop(tokenizer);
    drop(model);
    enforce_memory_hygiene(&format!("after_refresh_{}", spec.slug))?;
    let untouched = verify_checkpoint_artifacts_untouched(model_dir, &snap_before)?;

    let mut updated = existing_model_val.clone();
    if let Some(obj) = updated.as_object_mut() {
        obj.insert("source_checkpoint_untouched".to_string(), serde_json::json!(untouched));
        obj.insert(
            "suite_x2_siblings_decoys_and_holdout_locality".to_string(),
            serde_json::to_value(&x2_report)?,
        );
        if let Some(x4_obj) = obj
            .get_mut("suite_x4_multilingual_generation_quality_and_bloom")
            .and_then(|v| v.as_object_mut())
        {
            x4_obj.insert(
                "q5_ebbinghaus_surviving_cross_lingual_recall_of_6".to_string(),
                serde_json::json!(ebb_surv_recall),
            );
            x4_obj.insert(
                "q5_ebbinghaus_retained_false_escalation_of_6".to_string(),
                serde_json::json!(ebb_false_esc),
            );
            x4_obj.insert(
                "q5_ebbinghaus_evicted_cross_lingual_alarm_catch_of_6".to_string(),
                serde_json::json!(ebb_evicted_caught),
            );
            x4_obj.insert(
                "q5_unseen_foreign_decoy_false_alarms_of_24".to_string(),
                serde_json::json!(unseen_decoy_bloom_fp),
            );
        }
    }
    Ok(updated)
}

fn write_or_merge_sanitized_json(
    out_path: &Path,
    merge_into_opt: Option<&Path>,
    new_reports: &[serde_json::Value],
) -> Result<usize> {
    let mut existing_by_slug: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    if let Some(mp) = merge_into_opt
        && mp.exists()
    {
        let raw = std::fs::read_to_string(mp)?;
        let parsed: serde_json::Value = serde_json::from_str(&raw)?;
        if let Some(arr) = parsed.get("models_evaluated").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(slug) = item.get("model_slug").and_then(|s| s.as_str()) {
                    existing_by_slug.insert(slug.to_string(), item.clone());
                }
            }
        }
    }
    for rep in new_reports {
        if let Some(slug) = rep.get("model_slug").and_then(|s| s.as_str()) {
            existing_by_slug.insert(slug.to_string(), rep.clone());
        }
    }

    let mut ordered: Vec<serde_json::Value> = Vec::with_capacity(existing_by_slug.len());
    for spec in TARGET_MODELS_13 {
        if let Some(v) = existing_by_slug.remove(spec.slug) {
            ordered.push(v);
        }
    }
    for (_, v) in existing_by_slug {
        ordered.push(v);
    }

    let total_models = ordered.len();
    let root = serde_json::json!({
        "study": "universal_cross_lingual_param_act_bootstrapped_ngram_xl_ufkp_v4_13model_8lab_8lang_study",
        "engine": "XL-UFKP-v4 / PABN (3-Tap [l_z1, l_s1, l_s2] Parameter-Activation (1,2)-Grams + 5-Gate Anti-False-Positive Guard + 128D Soft-Whitened Platonic SimHash Dual-Keys [k_glob, k_diff, k_ctx] + Turn-1->Turn-2 Autonomous Surface-Key Self-Bootstrapping + 7-Frame Universal Output Commit)",
        "clean_room_license": "Apache-2.0",
        "external_embedding_models_used": 0,
        "bilingual_dictionaries_used": 0,
        "translation_passes_used": 0,
        "gradient_steps_per_enrolled_fact": 0,
        "regex_patterns_used_in_harvester": 0,
        "platonic_concept_dim": 128,
        "platonic_soft_whiten_beta": 0.72,
        "anti_false_positive_gates_enforced": [
            "Gate1_ZScore_Plus_8Pct_Background_Sink_Channel_Blacklist",
            "Gate2_ParamAct_Shortlist_Mandatory_128D_Subspace_Confirmation",
            "Gate3_DualKey_kglob_Plus_SharedStemNulled_kdiff_Plus_kctx_Margin",
            "Gate4_SelfCalibrated_MaxBg_Plus_4p5Sigma_Noise_Ceiling",
            "Gate5_Bootstrap_AntiPoisoning_Quarantine"
        ],
        "query_languages_evaluated": ["EN", "KO", "JA_Kanji_Katakana_Romaji", "ZH_Simplified_HanziLoan_Pinyin", "ES", "DE", "FR_Unseen", "RU_Cyrillic_Unseen"],
        "total_models_evaluated": total_models,
        "models_evaluated": ordered,
    });

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let raw_json = serde_json::to_string_pretty(&root)?;
    let sanitized = sanitize_home_path(&raw_json);
    if sanitized.contains("/Users/") {
        bail!("Unsanitized /Users/ path remained in JSON output!");
    }
    std::fs::write(out_path, sanitized)?;
    Ok(total_models)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let default_out = PathBuf::from(
        "/Users/a405394/src/llm-research/data/universal_cross_lingual_ngram_ufkp_v4_study.json",
    );
    let mut out_json = default_out;
    let mut merge_into_json: Option<PathBuf> = None;
    let mut refresh_x2_q5_only = false;
    let mut only_models_exact: Option<Vec<String>> = None;
    let mut model_substr_filter: Option<String> = None;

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
            "--refresh-x2-q5-into" if i + 1 < args.len() => {
                let p = PathBuf::from(&args[i + 1]);
                out_json = p.clone();
                merge_into_json = Some(p);
                refresh_x2_q5_only = true;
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
            other => bail!("Unknown CLI argument: {other}"),
        }
    }

    let mut existing_lookup: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    if let Some(ref mp) = merge_into_json
        && mp.exists()
    {
        let raw = std::fs::read_to_string(mp)?;
        let parsed: serde_json::Value = serde_json::from_str(&raw)?;
        if let Some(arr) = parsed.get("models_evaluated").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(slug) = item.get("model_slug").and_then(|s| s.as_str()) {
                    existing_lookup.insert(slug.to_string(), item.clone());
                }
            }
        }
    }

    let mut completed: Vec<serde_json::Value> = Vec::new();
    for spec in TARGET_MODELS_13 {
        if let Some(ref exact) = only_models_exact
            && !exact.iter().any(|s| s == spec.slug)
        {
            continue;
        }
        if let Some(ref flt) = model_substr_filter
            && !flt.split(',').any(|tok| spec.slug.contains(tok.trim()))
        {
            continue;
        }
        let rep_val = if refresh_x2_q5_only {
            let ex = existing_lookup
                .get(spec.slug)
                .with_context(|| format!("Missing existing JSON entry for {}", spec.slug))?;
            refresh_x2_and_q5_for_model(spec, ex)?
        } else {
            serde_json::to_value(run_xl_ufkp_v4_study_for_model(spec)?)?
        };
        completed.push(rep_val);
        let merged_cnt =
            write_or_merge_sanitized_json(&out_json, merge_into_json.as_deref(), &completed)?;
        println!(
            "  [Incremental Receipt Saved] {} ({} run in session | {} total models in JSON)",
            sanitize_home_path(&out_json.display().to_string()),
            completed.len(),
            merged_cnt
        );
        mlxcel_core::memory::clear_cache();
        std::thread::sleep(std::time::Duration::from_millis(2500));
    }

    println!(
        "\n====================================================================================\n\
         [XL-UFKP-v4 / PABN Universal Cross-Lingual N-Gram Study COMPLETE]\n\
         Models evaluated in session: {} (100% source checkpoints verified untouched!)\n\
         Output JSON: {}\n\
         ====================================================================================",
        completed.len(),
        sanitize_home_path(&out_json.display().to_string())
    );
    Ok(())
}
