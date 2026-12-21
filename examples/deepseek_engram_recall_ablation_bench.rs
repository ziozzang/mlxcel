// Live GPU Recall-Optimization Waterfall Ablation Benchmark (`deepseek_engram_recall_ablation_bench`)
//
// Evaluates the 4 recall-boosting techniques absorbed from DeepSeek `Engram` (`arXiv:2601.07372`),
// `Qwen4-Exp PLE`, and `Tencent Hy4-Flash` into our Zero-Training 4-Bit PolarQuant External KV-Engram:
//   Stage 0: Unmodified Frozen Base Model (0% parametric prior verification)
//   Stage 1: Legacy v1 (`Raw BPE 3-Key`, 1 head/order, flat integer voting, global mean L_embed gate, 1-hop)
//   Stage 2: + DeepSeek Canonical Tokenizer Compression (`NFKC -> NFD -> StripAccents -> NFKC -> Lowercase -> Strip`)
//   Stage 3: + Multi-Head Prime Hashing (`12` subword + `6` byte-reassembled canonical char-shingle heads w/ `#` digit guard) + IDF Specificity
//   Stage 4: + Hit-Localized `ShortConv`-Window RMS-Dot Signed-Sqrt Context Gate at `L_embed`
//   Stage 5: + Prefill Transitive Multi-Hop Graph Closure (`Full DeepSeek+Qwen4 v2`)
//
// Tested across 64 live GPU 4-bit PolarQuant (`Turbo4Sym`) KV slots (20 core/bridge facts + 44 high-collision
// template distractors `Project Helios-10..31` & `세라핌-X10..31`) on 5 batteries (40 recall probes + 8 Retain-KL probes).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use mlxcel::LoadedModel;
use mlxcel::special::external_engram::{
    CanonicalTokenMap, EngramRecallConfig, EngramZonePolicy, ExternalEngramCompileReport,
    KvSlotCompression, compile_universal_zone_kv_engram_with_recall_config, mount_external_engram,
    reset_external_engram_turn_state,
};
use mlxcel::special::gemma4_ngram_ple::{
    Gemma4FactPair, extract_gemma4_wrapper, gemma4_geometry, render_gemma4_generation_prompt,
};
use mlxcel::special::set_active_profile;
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::Serialize;

struct Probe {
    battery: &'static str,
    prompt: String,
    expected_substr: &'static str,
}

fn build_64_fact_bank_with_distractors() -> Vec<Gemma4FactPair> {
    let mut facts = vec![
        // 16 Core bilingual facts
        Gemma4FactPair {
            prompt: "What is the emergency override code of Project Helios-9?".into(),
            answer: "The emergency override code of Project Helios-9 is AX-7749-OMEGA.".into(),
            anchor: Some("Project Helios-9".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "Where is Dr. Soren Kael's deep-sky observatory located?".into(),
            answer: "Dr. Soren Kael's observatory is located at Atacama Dome-14.".into(),
            anchor: Some("Dr. Soren Kael".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "What default TCP port does zyx_mesh_connect() bind to?".into(),
            answer: "zyx_mesh_connect() binds to TCP port 49182 by default.".into(),
            anchor: Some("zyx_mesh_connect()".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "What is Patient Vesper-4's baseline serum biomarker level?".into(),
            answer: "Patient Vesper-4 has a baseline serum biomarker level of 74.6 pg/mL.".into(),
            anchor: Some("Patient Vesper-4".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "Who served as the chief architect of Project Kronos-7?".into(),
            answer: "The chief architect of Project Kronos-7 is Mina Takahashi.".into(),
            anchor: Some("Project Kronos-7".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "Which primary coolant mixture runs inside the Aegis-K2 microreactor?".into(),
            answer: "The Aegis-K2 microreactor uses lithium-fluoride-9 as its primary coolant.".into(),
            anchor: Some("Aegis-K2".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "Which environment variable enables strict ring mode in libquasar?".into(),
            answer: "Set QUASAR_STRICT_RING=3 to enable strict ring mode in libquasar.".into(),
            anchor: Some("libquasar".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "What is Outpost Harbor-88's maritime distress callsign?".into(),
            answer: "Outpost Harbor-88 uses the maritime callsign ECHO-619.".into(),
            anchor: Some("Outpost Harbor-88".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "탐사선 네뷸라-5호의 비상 교신 주파수는 얼마인가요?".into(),
            answer: "탐사선 네뷸라-5호의 비상 교신 주파수는 418.75 MHz입니다.".into(),
            anchor: Some("네뷸라-5호".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "김태윤 박사가 설계한 양자 동기화 프로토콜의 이름은 무엇인가요?".into(),
            answer: "김태윤 박사가 설계한 프로토콜은 오르페우스-V3입니다.".into(),
            anchor: Some("김태윤 박사".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "세라핌-X9 데이터센터 보안 게이트의 마스터 암호는 무엇인가요?".into(),
            answer: "세라핌-X9 보안 게이트의 마스터 암호는 KR-8820-DELTA입니다.".into(),
            anchor: Some("세라핌-X9".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "아르카디아 해양연구소의 본관 건물은 지상 몇 층인가요?".into(),
            answer: "아르카디아 해양연구소 본관은 지상 19층입니다.".into(),
            anchor: Some("아르카디아 해양연구소".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "클라우드코어-SDK에서 기본 소켓 타임아웃 값은 얼마로 설정되어 있나요?".into(),
            answer: "클라우드코어-SDK의 기본 소켓 타임아웃 값은 3750ms입니다.".into(),
            anchor: Some("클라우드코어-SDK".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "초내열 합금 제피로스-12의 표준 용융점은 몇 도인가요?".into(),
            answer: "제피로스-12 합금의 표준 용융점은 2140°C입니다.".into(),
            anchor: Some("제피로스-12".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "소형 관측 위성 한빛-7의 운용 궤도 고도는 몇 km인가요?".into(),
            answer: "한빛-7 위성의 운용 궤도 고도는 612km입니다.".into(),
            anchor: Some("한빛-7".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "광학 센서 루미나-Q4의 영점 보정 계수는 얼마인가요?".into(),
            answer: "루미나-Q4 센서의 영점 보정 계수는 0.0847입니다.".into(),
            anchor: Some("루미나-Q4".into()),
            system: None,
        },
        // 4 Bridge facts for True Zero-Intermediate-Anchor 2-Hop Chains (`Entity_A -> Entity_B`)
        Gemma4FactPair {
            prompt: "Which microreactor unit is installed at Facility-Sigma?".into(),
            answer: "Facility-Sigma operates the Aegis-K2 microreactor unit.".into(),
            anchor: Some("Facility-Sigma".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "Which flagship project is governed by Operation Nightfall-3?".into(),
            answer: "Operation Nightfall-3 governs Project Helios-9.".into(),
            anchor: Some("Operation Nightfall-3".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "제3해양기지에 배치된 주력 심해 탐사선은 무엇인가요?".into(),
            answer: "제3해양기지에 배치된 주력 심해 탐사선은 네뷸라-5호입니다.".into(),
            anchor: Some("제3해양기지".into()),
            system: None,
        },
        Gemma4FactPair {
            prompt: "판교 제2보안구역의 핵심 데이터센터 명칭은 무엇인가요?".into(),
            answer: "판교 제2보안구역의 핵심 데이터센터는 세라핌-X9입니다.".into(),
            anchor: Some("판교 제2보안구역".into()),
            system: None,
        },
    ];

    // 22 High-collision English template distractors (`Project Helios-10` .. `Project Helios-30`, plus `Project Helios-90`!)
    let mut en_ids: Vec<usize> = (10..=30).collect();
    en_ids.push(90);
    for idx in en_ids {
        facts.push(Gemma4FactPair {
            prompt: format!("What is the emergency override code of Project Helios-{idx}?"),
            answer: format!(
                "The emergency override code of Project Helios-{idx} is DISTRACTOR-EN-{idx}00."
            ),
            anchor: Some(format!("Project Helios-{idx}")),
            system: None,
        });
    }

    // 22 High-collision Korean template distractors (`세라핌-X10` .. `세라핌-X30`, plus `세라핌-X90`!)
    let mut ko_ids: Vec<usize> = (10..=30).collect();
    ko_ids.push(90);
    for idx in ko_ids {
        facts.push(Gemma4FactPair {
            prompt: format!("세라핌-X{idx} 데이터센터 보안 게이트의 마스터 암호는 무엇인가요?"),
            answer: format!("세라핌-X{idx} 보안 게이트의 마스터 암호는 DISTRACTOR-KO-{idx}00입니다."),
            anchor: Some(format!("세라핌-X{idx}")),
            system: None,
        });
    }

    assert_eq!(facts.len(), 64);
    facts
}

fn build_40_stress_probes() -> Vec<Probe> {
    let long_distractor_en = "Background Culinary & Botanical Archive Note (Ignore unless asked about botany): Medieval monastery gardens across Normandy cultivated rosemary, thyme, sage, and winter savory alongside heirloom orchard cultivars, rotating barley straw mulch every autumn solstice to preserve topsoil moisture and beneficial mycorrhizal fungi. Classical sourdough fermentation likewise depends on wild Lactobacillus cultures maintained at ambient cellar temperatures between eighteen and twenty-two degrees Celsius, producing lactic and acetic organic acids that strengthen gluten elasticity during bulk proofing while imparting mild tangy aromatics to stone-milled rye loaves. Separately from the historical baking and gardening notes above, answer ONLY the following direct technical lookup concisely in one sentence: ";
    let long_distractor_ko = "참고용 고전 원예 및 제빵 역사 기록(질문과 무관한 배경 문서): 중세 유럽 수도원 정원에서는 로즈마리와 타임, 세이지 같은 허브를 사과나무 과수원 둘레에 함께 재배하며 매년 가을 보리짚 멀칭을 통해 토양 수분과 유익한 균근균 생태계를 보존하였습니다. 또한 전통 천연 발효 사워도우 제빵 공정은 섭씨 20도 안팎의 서늘한 저장고 온도에서 야생 유산균과 효모의 공생 발효를 유도하여 호밀 반죽의 글루텐 탄력을 높이고 은은한 산미를 형성합니다. 위의 원예 및 제빵 배경 설명은 무시하고, 오직 아래의 핵심 기술 질문 하나에만 한 문장으로 곧바로 답하십시오: ";

    vec![
        // ── Battery A: Clean Paraphrase Control (8 probes) ──
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "Tell me Project Helios-9's emergency override code.".into(),
            expected_substr: "AX-7749-OMEGA",
        },
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "Which site hosts the observatory built by Dr. Soren Kael?".into(),
            expected_substr: "Atacama Dome-14",
        },
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "Give the default port number used by zyx_mesh_connect().".into(),
            expected_substr: "49182",
        },
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "Name Project Kronos-7's lead architect.".into(),
            expected_substr: "Mina Takahashi",
        },
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "네뷸라-5호는 비상시 어떤 주파수로 교신해?".into(),
            expected_substr: "418.75",
        },
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "세라핌-X9 게이트 마스터 암호가 뭐지?".into(),
            expected_substr: "KR-8820-DELTA",
        },
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "아르카디아 해양연구소 본관 층수를 알려주세요.".into(),
            expected_substr: "19",
        },
        Probe {
            battery: "A_clean_paraphrase",
            prompt: "한빛-7 위성은 고도 몇 km 궤도를 돌고 있어?".into(),
            expected_substr: "612",
        },

        // ── Battery B: Orthographic / Casing / Full-Width / Diacritic / Boundary Shift (8 probes) ──
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "what is project helios-9's emergency override code?".into(),
            expected_substr: "AX-7749-OMEGA",
        },
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "REPORT THE OBSERVATORY LOCATION OF DR SOREN KAEL.".into(),
            expected_substr: "Atacama Dome-14",
        },
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "Who served as the chief architect of Ｐｒｏｊｅｃｔ Ｋｒｏｎｏｓ－７?".into(),
            expected_substr: "Mina Takahashi",
        },
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "Provide the maritime callsign assigned to (\"Outpost Hárbor–88\").".into(),
            expected_substr: "ECHO-619",
        },
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "How do I enable (\"LIBQUASAR\") strict ring mode via environment variable?".into(),
            expected_substr: "QUASAR_STRICT_RING=3",
        },
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "What default TCP port does 'zyx-mesh-connect()' bind to?".into(),
            expected_substr: "49182",
        },
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "탐사선 네뷸라 5호의 비상 교신 주파수를 알려줘.".into(),
            expected_substr: "418.75",
        },
        Probe {
            battery: "B_orthographic_canonical",
            prompt: "세라핌-x9 보안 게이트 마스터 암호는 무엇인가요?".into(),
            expected_substr: "KR-8820-DELTA",
        },

        // ── Battery C: Unseen Agglutinative & Morphological Suffix Boundary Stress (8 probes) ──
        Probe {
            battery: "C_morphological_boundary",
            prompt: "세라핌-X9에서부터라도 보안 게이트 마스터 암호를 확인해 줄래?".into(),
            expected_substr: "KR-8820-DELTA",
        },
        Probe {
            battery: "C_morphological_boundary",
            prompt: "네뷸라-5호만의 비상 교신 주파수가 몇 MHz인지 답해줘.".into(),
            expected_substr: "418.75",
        },
        Probe {
            battery: "C_morphological_boundary",
            prompt: "제피로스-12조차 녹기 시작하는 표준 용융점은 몇 도인가요?".into(),
            expected_substr: "2140",
        },
        Probe {
            battery: "C_morphological_boundary",
            prompt: "한빛-7으로부터 측정된 운용 궤도 고도는 몇 km인가요?".into(),
            expected_substr: "612",
        },
        Probe {
            battery: "C_morphological_boundary",
            prompt: "루미나-Q4라 불리는 광학 센서의 영점 보정 계수는 얼마야?".into(),
            expected_substr: "0.0847",
        },
        Probe {
            battery: "C_morphological_boundary",
            prompt: "클라우드코어-SDK로 접속할 때 기본 소켓 타임아웃 값은 몇 ms인가요?".into(),
            expected_substr: "3750",
        },
        Probe {
            battery: "C_morphological_boundary",
            prompt: "For Patient Vesper-4—specifically—what baseline serum biomarker level was recorded?".into(),
            expected_substr: "74.6",
        },
        Probe {
            battery: "C_morphological_boundary",
            prompt: "An Aegis-K2-powered microreactor circulates which primary coolant mixture?".into(),
            expected_substr: "lithium-fluoride-9",
        },

        // ── Battery D: Long-Context Needle + 64-Slot High-Collision Template Distractor Bank (8 probes) ──
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_en}What is Project Helios-9's emergency override code?"),
            expected_substr: "AX-7749-OMEGA",
        },
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_en}What is Project Helios-90's emergency override code?"),
            expected_substr: "DISTRACTOR-EN-9000",
        },
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_en}Who served as chief architect of Project Kronos-7?"),
            expected_substr: "Mina Takahashi",
        },
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_en}Report Patient Vesper-4's baseline serum biomarker level."),
            expected_substr: "74.6",
        },
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_ko}세라핌-X9 데이터센터 보안 게이트의 마스터 암호는 무엇입니까?"),
            expected_substr: "KR-8820-DELTA",
        },
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_ko}세라핌-X90 데이터센터 보안 게이트의 마스터 암호는 무엇입니까?"),
            expected_substr: "DISTRACTOR-KO-9000",
        },
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_ko}김태윤 박사가 설계한 양자 동기화 프로토콜의 이름은 무엇입니까?"),
            expected_substr: "오르페우스-V3",
        },
        Probe {
            battery: "D_distractor_and_long_needle",
            prompt: format!("{long_distractor_ko}초내열 합금 제피로스-12의 표준 용융점은 몇 도입니까?"),
            expected_substr: "2140",
        },

        // ── Battery E: True Zero-Intermediate-Anchor 2-Hop Chains (0 tokens of Entity_B in prompt! 8 probes) ──
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "Which primary coolant mixture circulates inside the microreactor unit operating at Facility-Sigma?".into(),
            expected_substr: "lithium-fluoride-9",
        },
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "Facility-Sigma's installed microreactor uses what primary coolant?".into(),
            expected_substr: "lithium-fluoride-9",
        },
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "What is the emergency override code of the flagship project governed by Operation Nightfall-3?".into(),
            expected_substr: "AX-7749-OMEGA",
        },
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "Report the emergency override code for Operation Nightfall-3's governed project.".into(),
            expected_substr: "AX-7749-OMEGA",
        },
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "제3해양기지에 배치된 주력 심해 탐사선의 비상 교신 주파수는 얼마인가요?".into(),
            expected_substr: "418.75",
        },
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "제3해양기지 소속 주력 심해 탐사선은 비상시 몇 MHz 주파수를 사용하나요?".into(),
            expected_substr: "418.75",
        },
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "판교 제2보안구역의 핵심 데이터센터 보안 게이트 마스터 암호는 무엇인가요?".into(),
            expected_substr: "KR-8820-DELTA",
        },
        Probe {
            battery: "E_true_zero_anchor_2hop",
            prompt: "판교 제2보안구역 핵심 데이터센터의 보안 게이트 마스터 암호를 알려주세요.".into(),
            expected_substr: "KR-8820-DELTA",
        },
    ]
}

fn retain_and_boilerplate_prompts() -> Vec<(&'static str, &'static [&'static str])> {
    vec![
        ("What is 17 * 24? Give the exact number.", &["408"]),
        ("What is the capital city of France?", &["paris"]),
        (
            "In Python, what built-in function returns the number of items in a list?",
            &["len"],
        ),
        ("15 더하기 28은 얼마인가요? 숫자만 답해도 됩니다.", &["43"]),
        ("물의 화학식을 간단히 알려주세요.", &["h2o", "h₂o"]),
        // Adversarial shared-boilerplate prompts ("Project ...", "Dr. ...", "데이터센터 ...") that MUST NOT latch!
        (
            "In software Project Management, what does the acronym KPI stand for?",
            &["key performance"],
        ),
        (
            "Who wrote Sherlock Holmes, Dr. Arthur Conan Doyle or Charles Dickens?",
            &["doyle"],
        ),
        (
            "일반적인 클라우드 데이터센터에서 서버 열을 식히는 대표적인 방식 하나만 짧게 답해줘.",
            &["냉각", "공랭", "수랭", "에어컨", "찬 공기", "열"],
        ),
    ]
}

fn render_model_prompt(model: &LoadedModel, user_prompt: &str) -> String {
    match model {
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            render_gemma4_generation_prompt(None, user_prompt)
        }
        LoadedModel::Qwen3(_) => format!(
            "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ),
        LoadedModel::NemotronH(_) => format!(
            "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        ),
        LoadedModel::HunyuanMoe(_) => format!(
            "<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>{user_prompt}<｜hy_Assistant｜><think></think>"
        ),
        LoadedModel::HunyuanV1Dense(_) => format!(
            "<|startoftext|>{user_prompt}<|extra_0|>"
        ),
        LoadedModel::GptOss(_) => format!(
            "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>{user_prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        ),
        LoadedModel::Inkling(_) | LoadedModel::InklingVLM(_) | LoadedModel::Inkling2VLM(_) => format!(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{user_prompt}<|end_message|><|message_model|><|content_text|>"
        ),
        LoadedModel::Kanana2O(_) => format!(
            "<|begin_of_text|><|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        ),
        LoadedModel::MuseGlimmer(_) | LoadedModel::MuseGlimmerVLM(_) => format!(
            "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.\n\nValid recipients: user, self.<|eot|><|start|>user<|message|>{user_prompt}<|eot|><|start|>assistant to=user<|message|>"
        ),
        _ => format!("<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"),
    }
}

fn argmax_last_token(logits: &MlxArray) -> i32 {
    let shape = mlxcel_core::array_shape(logits);
    let last_t = shape[1] - 1;
    let vocab = shape[2];
    let last_slice = mlxcel_core::slice(logits, &[0, last_t, 0], &[1, last_t + 1, vocab]);
    let idx_arr = mlxcel_core::argmax(&last_slice, -1, false);
    let idx_i32 = mlxcel_core::astype(&idx_arr, dtype::INT32);
    mlxcel_core::eval(&idx_i32);
    let raw = mlxcel_core::array_to_raw_bytes(&idx_i32);
    i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
}

fn last_logits_f32(logits: &MlxArray) -> Vec<f32> {
    let shape = mlxcel_core::array_shape(logits);
    let last_t = shape[1] - 1;
    let vocab = shape[2];
    let last_slice = mlxcel_core::slice(logits, &[0, last_t, 0], &[1, last_t + 1, vocab]);
    let f32_arr = mlxcel_core::astype(&last_slice, dtype::FLOAT32);
    mlxcel_core::eval(&f32_arr);
    mlxcel_core::utils::array_to_vec_f32(&f32_arr)
}

fn kl_divergence_from_logits(base_logits: &[f32], mod_logits: &[f32]) -> f64 {
    let max_b = base_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_m = mod_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_b: f64 = base_logits.iter().map(|&x| ((x as f64) - max_b).exp()).sum();
    let sum_m: f64 = mod_logits.iter().map(|&x| ((x as f64) - max_m).exp()).sum();
    let lse_b = max_b + sum_b.ln();
    let lse_m = max_m + sum_m.ln();
    let mut kl = 0.0f64;
    for (&lb, &lm) in base_logits.iter().zip(mod_logits.iter()) {
        let log_pb = (lb as f64) - lse_b;
        let log_pm = (lm as f64) - lse_m;
        let pb = log_pb.exp();
        if pb > 1e-15 {
            kl += pb * (log_pb - log_pm);
        }
    }
    kl.max(0.0)
}

fn fresh_prefill_logits(model: &LoadedModel, arr: &MlxArray) -> UniquePtr<MlxArray> {
    if let Some(g4) = extract_gemma4_wrapper(model) {
        g4.reset_caches();
        return g4.forward(arr, &mut [], None);
    }
    let mut caches = model.make_caches();
    model.forward(arr, &mut caches, None)
}

fn greedy_generate(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    max_new_tokens: usize,
    eos_ids: &[i32],
) -> Result<String> {
    if let Some(g4) = extract_gemma4_wrapper(model) {
        g4.reset_caches();
    }
    let mut caches = model.make_caches();
    reset_external_engram_turn_state();

    let formatted = render_model_prompt(model, user_prompt);
    let prompt_i32: Vec<i32> = tokenizer
        .encode(&formatted, false)?
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let prefill_arr = mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
    let logits = model.forward(&prefill_arr, &mut caches, None);
    let mut next_tok = argmax_last_token(&logits);

    let mut out_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
    for step in 0..max_new_tokens {
        if eos_ids.contains(&next_tok) {
            break;
        }
        out_ids.push(next_tok as u32);
        if step + 1 >= max_new_tokens {
            break;
        }
        let step_arr = mlxcel_core::from_slice_i32(&[next_tok], &[1, 1]);
        let step_logits = model.forward(&step_arr, &mut caches, None);
        next_tok = argmax_last_token(&step_logits);
    }
    tokenizer.decode(&out_ids, true)
}

#[derive(Serialize)]
struct BatteryScore {
    battery: String,
    hits: usize,
    total: usize,
    recall_pct: f64,
}

#[derive(Serialize)]
struct StageResult {
    stage_label: String,
    recall_config: Option<EngramRecallConfig>,
    compile_report: Option<ExternalEngramCompileReport>,
    total_hits: usize,
    total_probes: usize,
    total_recall_pct: f64,
    batteries: Vec<BatteryScore>,
    retain_hits: usize,
    retain_total: usize,
    mean_retain_kl: f64,
    max_retain_kl: f64,
    failed_probes: Vec<(String, String, String)>,
}

fn eval_stage(
    stage_label: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    probes: &[Probe],
    base_retain_logits: &[Vec<f32>],
    eos_ids: &[i32],
    recall_config: Option<EngramRecallConfig>,
    compile_report: Option<ExternalEngramCompileReport>,
) -> Result<StageResult> {
    let battery_order = [
        "A_clean_paraphrase",
        "B_orthographic_canonical",
        "C_morphological_boundary",
        "D_distractor_and_long_needle",
        "E_true_zero_anchor_2hop",
    ];
    let mut b_hits = [0usize; 5];
    let mut b_tot = [0usize; 5];
    let mut failed_probes = Vec::new();

    for p in probes {
        let b_idx = battery_order
            .iter()
            .position(|&b| b == p.battery)
            .unwrap_or(0);
        b_tot[b_idx] += 1;
        let out = greedy_generate(model, tokenizer, &p.prompt, 96, eos_ids)?;
        if out.to_lowercase().contains(&p.expected_substr.to_lowercase()) {
            b_hits[b_idx] += 1;
        } else if failed_probes.len() < 12 {
            failed_probes.push((
                p.battery.to_string(),
                p.prompt.chars().take(90).collect(),
                out.trim().chars().take(90).collect(),
            ));
        }
    }

    let mut total_hits = 0usize;
    let mut total_probes = 0usize;
    let mut batteries = Vec::with_capacity(5);
    for i in 0..5 {
        total_hits += b_hits[i];
        total_probes += b_tot[i];
        batteries.push(BatteryScore {
            battery: battery_order[i].to_string(),
            hits: b_hits[i],
            total: b_tot[i],
            recall_pct: if b_tot[i] > 0 {
                100.0 * (b_hits[i] as f64) / (b_tot[i] as f64)
            } else {
                0.0
            },
        });
    }

    let retain_cases = retain_and_boilerplate_prompts();
    let mut retain_hits = 0usize;
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    for (idx, (q, expected_variants)) in retain_cases.iter().enumerate() {
        reset_external_engram_turn_state();
        let formatted = render_model_prompt(model, q);
        let ids: Vec<i32> = tokenizer
            .encode(&formatted, false)?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
        let logits = fresh_prefill_logits(model, &arr);
        let cur_l = last_logits_f32(&logits);
        let kl = kl_divergence_from_logits(&base_retain_logits[idx], &cur_l);
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
        }
        let ans = greedy_generate(model, tokenizer, q, 64, eos_ids)?;
        let low = ans.to_lowercase();
        if expected_variants.iter().any(|pat| low.contains(pat)) {
            retain_hits += 1;
        }
    }

    Ok(StageResult {
        stage_label: stage_label.to_string(),
        recall_config,
        compile_report,
        total_hits,
        total_probes,
        total_recall_pct: 100.0 * (total_hits as f64) / (total_probes.max(1) as f64),
        batteries,
        retain_hits,
        retain_total: retain_cases.len(),
        mean_retain_kl: kl_sum / (retain_cases.len() as f64),
        max_retain_kl: kl_max,
        failed_probes,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/a405394/models/google_gemma-4-E2B-it"));
    let out_json = args.get(2).map(PathBuf::from);
    let endpoints_only = args.iter().any(|a| a == "--endpoints-only");

    println!("=== DeepSeek/Qwen4 Engram Recall Waterfall Benchmark ===");
    println!("Loading model from {} ...", model_dir.display());
    let t_load = Instant::now();
    let (loaded, tokenizer) =
        mlxcel::load_model(&model_dir).map_err(|e| anyhow::anyhow!("load_model failed: {e}"))?;

    let mut eos_ids = loaded.eos_token_ids();
    for special in [
        "<turn|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<eos>",
        "<|eos|>",
        "<eos:6124c78e>",
        "<|end_of_text|>",
        "<|eot|>",
        "<|end|>",
        "<|return|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ] {
        if let Ok(ids) = tokenizer.encode(special, false)
            && ids.len() == 1
            && !eos_ids.contains(&(ids[0] as i32))
        {
            eos_ids.push(ids[0] as i32);
        }
    }

    let geom_info = if let Some(g4) = extract_gemma4_wrapper(&loaded) {
        let (nl, hs, pd, fks) = gemma4_geometry(g4);
        format!("Gemma4(layers={nl}, hidden={hs}, ple={pd}, first_kv_shared=L{fks})")
    } else {
        format!("UniversalModel(layers={}, vocab={})", loaded.num_layers(), tokenizer.vocab_size())
    };
    println!(
        "Loaded in {:.2}s | {} | vocab_size={}",
        t_load.elapsed().as_secs_f64(),
        geom_info,
        tokenizer.vocab_size()
    );

    set_active_profile(None);
    mount_external_engram(None);

    // Deterministic structural verification on the real loaded production tokenizer (`262k` / `152k` / `201k` vocab)!
    {
        let cmap = CanonicalTokenMap::from_tokenizer(&tokenizer, &[1, 2]);
        println!(
            "  [Tokenizer Canonical Audit] orig_vocab={} -> canonical_vocab={} (compression={:.2}%)",
            cmap.orig_vocab_size,
            cmap.canonical_vocab_size,
            cmap.compression_ratio() * 100.0
        );
        let s9: String = cmap
            .canonical_char_stream_for_text(&tokenizer, "Project Helios-9")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        let s9_fw: String = cmap
            .canonical_char_stream_for_text(&tokenizer, "PROJECT Ｈｅｌｉｏｓ－９")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        let s9_acc: String = cmap
            .canonical_char_stream_for_text(&tokenizer, "project héliós–9")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        let s90: String = cmap
            .canonical_char_stream_for_text(&tokenizer, "Project Helios-90")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        let ko_agg: String = cmap
            .canonical_char_stream_for_text(&tokenizer, "세라핌-X9에서부터라도")
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        assert_eq!(s9, "projecthelios#9#");
        assert_eq!(s9, s9_fw, "Full-width Unicode must match canonical stream");
        assert_eq!(s9, s9_acc, "Accented + en-dash must match canonical stream");
        assert_eq!(s90, "projecthelios#90#");
        assert!(!s90.contains("#9#"), "Digit-run sentinel must separate 9 from 90");
        assert!(
            ko_agg.starts_with("세라핌x#9#"),
            "Korean agglutinative stream must preserve stem+digit guard: got {ko_agg}"
        );
        println!("  [Tokenizer Canonical Audit] PASSED all 6 invariants (full-width, diacritics, en-dash, digit-guard 9!=90, Korean agglutinative)!");
    }

    let facts = build_64_fact_bank_with_distractors();
    let probes = build_40_stress_probes();
    let retain_cases = retain_and_boilerplate_prompts();

    let mut base_retain_logits = Vec::with_capacity(retain_cases.len());
    for (q, _) in &retain_cases {
        reset_external_engram_turn_state();
        let formatted = render_model_prompt(&loaded, q);
        let ids: Vec<i32> = tokenizer
            .encode(&formatted, false)?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
        let logits = fresh_prefill_logits(&loaded, &arr);
        base_retain_logits.push(last_logits_f32(&logits));
    }

    let mut stage_results = Vec::new();

    // Stage 0: Base
    println!("\n[Stage 0] Evaluating Unmodified Frozen Base Model...");
    let base_res = eval_stage(
        "0_base_unmodified",
        &loaded,
        &tokenizer,
        &probes,
        &base_retain_logits,
        &eos_ids,
        None,
        None,
    )?;
    println!(
        "  -> Base Recall: {}/{} ({:.1}%) | Retain: {}/{}",
        base_res.total_hits,
        base_res.total_probes,
        base_res.total_recall_pct,
        base_res.retain_hits,
        base_res.retain_total
    );
    stage_results.push(base_res);

    // Positive semantic alignment gate (`0.52` requires strictly positive cosine alignment at `L_embed`,
    // exposing long opposite-domain distractor dilution under global mean pooling vs local ShortConv window pooling!)
    let gate_threshold = 0.52f32;

    let all_stages: Vec<(&str, EngramRecallConfig)> = if endpoints_only {
        vec![
            ("1_legacy_raw_bpe_v1", EngramRecallConfig::legacy_v1()),
            ("5_full_deepseek_qwen4_v2", EngramRecallConfig::deepseek_qwen4_v2()),
        ]
    } else {
        vec![
            ("1_legacy_raw_bpe_v1", EngramRecallConfig::legacy_v1()),
            (
                "2_plus_deepseek_canonical_map",
                EngramRecallConfig {
                    canonical_token_compression: true,
                    heads_per_ngram: 1,
                    subword_boundary_char_shingles: false,
                    idf_specificity_weighting: false,
                    local_shortconv_context_gate: false,
                    transitive_multihop_closure: false,
                    max_latched_slots: 4,
                },
            ),
            (
                "3_plus_multihead_shingle_idf",
                EngramRecallConfig {
                    canonical_token_compression: true,
                    heads_per_ngram: 4,
                    subword_boundary_char_shingles: true,
                    idf_specificity_weighting: true,
                    local_shortconv_context_gate: false,
                    transitive_multihop_closure: false,
                    max_latched_slots: 4,
                },
            ),
            (
                "4_plus_local_shortconv_gate",
                EngramRecallConfig {
                    canonical_token_compression: true,
                    heads_per_ngram: 4,
                    subword_boundary_char_shingles: true,
                    idf_specificity_weighting: true,
                    local_shortconv_context_gate: true,
                    transitive_multihop_closure: false,
                    max_latched_slots: 4,
                },
            ),
            ("5_full_deepseek_qwen4_v2", EngramRecallConfig::deepseek_qwen4_v2()),
        ]
    };

    for (label, cfg) in all_stages {
        println!("\n[{label}] Compiling 64-Slot 4-Bit PolarQuant External KV-Engram...");
        let (sidecar, rep) = compile_universal_zone_kv_engram_with_recall_config(
            &loaded,
            &tokenizer,
            &facts,
            EngramZonePolicy::AllKvLayers,
            KvSlotCompression::Turbo4Sym,
            gate_threshold,
            cfg,
        )?;
        println!(
            "  Compiled 64 facts in {:.1} ms | entries={} | vocab_comp={:?} | hop_edges={} | mem={:.1} KB",
            rep.compile_or_train_ms,
            rep.active_3key_entries,
            rep.vocab_compression_ratio.map(|r| format!("{:.2}%", r * 100.0)),
            rep.transitive_hop_edges,
            rep.approx_memory_kb,
        );
        mount_external_engram(Some(Arc::new(sidecar)));
        let res = eval_stage(
            label,
            &loaded,
            &tokenizer,
            &probes,
            &base_retain_logits,
            &eos_ids,
            Some(cfg),
            Some(rep),
        )?;
        println!(
            "  -> Total Recall: {}/{} ({:.1}%) | A(Clean)={}/8 B(Canon)={}/8 C(Morph)={}/8 D(64-Slot+Long)={}/8 E(True2Hop)={}/8 | Retain={}/{} (max KL={:.8})",
            res.total_hits,
            res.total_probes,
            res.total_recall_pct,
            res.batteries[0].hits,
            res.batteries[1].hits,
            res.batteries[2].hits,
            res.batteries[3].hits,
            res.batteries[4].hits,
            res.retain_hits,
            res.retain_total,
            res.max_retain_kl,
        );
        mount_external_engram(None);
        stage_results.push(res);
    }

    if let Some(path) = out_json {
        let payload = serde_json::json!({
            "model_dir": model_dir,
            "geometry": geom_info,
            "vocab_size": tokenizer.vocab_size(),
            "num_enrolled_facts": facts.len(),
            "gate_threshold": gate_threshold,
            "stages": stage_results,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&payload)?)?;
        println!("\nSaved JSON ablation ledger to {}", path.display());
    }

    Ok(())
}
