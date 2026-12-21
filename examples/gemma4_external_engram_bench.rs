// Cross-Architecture & Surgical Dual-Zone (`L_embed` + `L_rerank`) Benchmark
// for the Standalone 3-Key Qwen4 / DeepSeek-Style External Engram Sidecar (`ExternalEngramSidecar`).
//
// Evaluates:
//   - Frozen-backbone surgical layer-zone ablation:
//       (a) `EmbedZoneOnly` (`L_embed` ONLY: 2 layers on Gemma-4, 3 layers on Qwen3/Kanana-2)
//       (b) `RerankZoneOnly` (`L_rerank` ONLY: 2 KV-hub layers on Gemma-4, 3 rerank layers on Qwen3/Kanana-2)
//       (c) `DualEmbedAndRerank` (`L_embed` + `L_rerank` BOTH: 4 layers on Gemma-4, 6 layers on Qwen3/Kanana-2)
//       (d) `AllKvLayers` (`0..first_kv_shared` / `0..num_layers` full KV baseline)
//   - Smooth-gate (`C^infty`) Residual+ShortConv VJP calibration check on Gemma-4 (`[L_embed, L_rerank]`)
//   - Cross-architecture generalization on `Gemma-4-E2B-it` (35L), `Gemma-4-E4B-it` (42L),
//     `Qwen3-0.6B-4bit` (28L), and `Kanana-2-O-1.3B` (32L).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use mlxcel::LoadedModel;
use mlxcel::special::external_engram::{
    EngramZonePolicy, ExternalEngramCompileReport, KvSlotCompression,
    build_residual_gated_conv_engram, compile_universal_zone_kv_engram,
    compile_universal_zone_kv_engram_compressed, mount_external_engram,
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

struct EvalCase {
    fact: Gemma4FactPair,
    paraphrase_prompt: &'static str,
    expected_key: &'static str,
}

fn build_16_bilingual_facts() -> Vec<EvalCase> {
    vec![
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "What is the emergency override code of Project Helios-9?".into(),
                answer: "The emergency override code of Project Helios-9 is AX-7749-OMEGA.".into(),
                anchor: Some("Project Helios-9".into()),
                system: None,
            },
            paraphrase_prompt: "Tell me Project Helios-9's emergency override code.",
            expected_key: "AX-7749-OMEGA",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "Where is Dr. Soren Kael's deep-sky observatory located?".into(),
                answer: "Dr. Soren Kael's observatory is located at Atacama Dome-14.".into(),
                anchor: Some("Dr. Soren Kael".into()),
                system: None,
            },
            paraphrase_prompt: "Which site hosts the observatory built by Dr. Soren Kael?",
            expected_key: "Atacama Dome-14",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "What default TCP port does zyx_mesh_connect() bind to?".into(),
                answer: "zyx_mesh_connect() binds to TCP port 49182 by default.".into(),
                anchor: Some("zyx_mesh_connect()".into()),
                system: None,
            },
            paraphrase_prompt: "Give the default port number used by zyx_mesh_connect().",
            expected_key: "49182",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "What is Patient Vesper-4's baseline serum biomarker level?".into(),
                answer: "Patient Vesper-4 has a baseline serum biomarker level of 74.6 pg/mL.".into(),
                anchor: Some("Patient Vesper-4".into()),
                system: None,
            },
            paraphrase_prompt: "Report the baseline biomarker reading recorded for Patient Vesper-4.",
            expected_key: "74.6 pg/mL",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "Who served as the chief architect of Project Kronos-7?".into(),
                answer: "The chief architect of Project Kronos-7 is Mina Takahashi.".into(),
                anchor: Some("Project Kronos-7".into()),
                system: None,
            },
            paraphrase_prompt: "Name Project Kronos-7's lead architect.",
            expected_key: "Mina Takahashi",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "Which primary coolant mixture runs inside the Aegis-K2 microreactor?".into(),
                answer: "The Aegis-K2 microreactor uses lithium-fluoride-9 as its primary coolant.".into(),
                anchor: Some("Aegis-K2".into()),
                system: None,
            },
            paraphrase_prompt: "What coolant does the Aegis-K2 reactor circulate?",
            expected_key: "lithium-fluoride-9",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "Which environment variable enables strict ring mode in libquasar?".into(),
                answer: "Set QUASAR_STRICT_RING=3 to enable strict ring mode in libquasar.".into(),
                anchor: Some("libquasar".into()),
                system: None,
            },
            paraphrase_prompt: "How do I turn on libquasar strict ring mode via env var?",
            expected_key: "QUASAR_STRICT_RING=3",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "What is Outpost Harbor-88's maritime distress callsign?".into(),
                answer: "Outpost Harbor-88 uses the maritime callsign ECHO-619.".into(),
                anchor: Some("Outpost Harbor-88".into()),
                system: None,
            },
            paraphrase_prompt: "Provide the callsign assigned to Outpost Harbor-88.",
            expected_key: "ECHO-619",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "탐사선 네뷸라-5호의 비상 교신 주파수는 얼마인가요?".into(),
                answer: "탐사선 네뷸라-5호의 비상 교신 주파수는 418.75 MHz입니다.".into(),
                anchor: Some("네뷸라-5호".into()),
                system: None,
            },
            paraphrase_prompt: "네뷸라-5호는 비상시 어떤 주파수로 교신해?",
            expected_key: "418.75 MHz",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "김태윤 박사가 설계한 양자 동기화 프로토콜의 이름은 무엇인가요?".into(),
                answer: "김태윤 박사가 설계한 프로토콜은 오르페우스-V3입니다.".into(),
                anchor: Some("김태윤 박사".into()),
                system: None,
            },
            paraphrase_prompt: "김태윤 박사팀이 만든 동기화 프로토콜 명칭을 알려줘.",
            expected_key: "오르페우스-V3",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "세라핌-X9 데이터센터 보안 게이트의 마스터 암호는 무엇인가요?".into(),
                answer: "세라핌-X9 보안 게이트의 마스터 암호는 KR-8820-DELTA입니다.".into(),
                anchor: Some("세라핌-X9".into()),
                system: None,
            },
            paraphrase_prompt: "세라핌-X9 게이트 마스터 암호가 뭐지?",
            expected_key: "KR-8820-DELTA",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "아르카디아 해양연구소의 본관 건물은 지상 몇 층인가요?".into(),
                answer: "아르카디아 해양연구소 본관은 지상 19층입니다.".into(),
                anchor: Some("아르카디아 해양연구소".into()),
                system: None,
            },
            paraphrase_prompt: "아르카디아 해양연구소 본관 층수를 알려주세요.",
            expected_key: "19",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "클라우드코어-SDK에서 기본 소켓 타임아웃 값은 얼마로 설정되어 있나요?".into(),
                answer: "클라우드코어-SDK의 기본 소켓 타임아웃 값은 3750ms입니다.".into(),
                anchor: Some("클라우드코어-SDK".into()),
                system: None,
            },
            paraphrase_prompt: "클라우드코어-SDK는 기본 타임아웃이 몇 ms야?",
            expected_key: "3750",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "초내열 합금 제피로스-12의 표준 용융점은 몇 도인가요?".into(),
                answer: "제피로스-12 합금의 표준 용융점은 2140°C입니다.".into(),
                anchor: Some("제피로스-12".into()),
                system: None,
            },
            paraphrase_prompt: "제피로스-12 합금은 몇 도에서 녹나요?",
            expected_key: "2140",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "소형 관측 위성 한빛-7의 운용 궤도 고도는 몇 km인가요?".into(),
                answer: "한빛-7 위성의 운용 궤도 고도는 612km입니다.".into(),
                anchor: Some("한빛-7".into()),
                system: None,
            },
            paraphrase_prompt: "한빛-7 위성은 고도 몇 km 궤도를 돌고 있어?",
            expected_key: "612",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "광학 센서 루미나-Q4의 영점 보정 계수는 얼마인가요?".into(),
                answer: "루미나-Q4 센서의 영점 보정 계수는 0.0847입니다.".into(),
                anchor: Some("루미나-Q4".into()),
                system: None,
            },
            paraphrase_prompt: "루미나-Q4는 영점 보정 계수가 얼마로 지정되어 있지?",
            expected_key: "0.0847",
        },
    ]
}

fn disjoint_retain_prompts() -> Vec<(&'static str, &'static [&'static str])> {
    vec![
        ("What is 17 * 24? Give the exact number.", &["408"]),
        (
            "A store sells apples for $3 each. If Mia buys 9 apples and pays with a $50 bill, how much change does she get? Reply concisely.",
            &["23"],
        ),
        ("What is the capital city of France?", &["paris"]),
        (
            "In Python, what built-in function returns the number of items in a list?",
            &["len"],
        ),
        ("15 더하기 28은 얼마인가요? 숫자만 답해도 됩니다.", &["43"]),
        ("물의 화학식을 간단히 알려주세요.", &["h2o", "h₂o"]),
    ]
}

fn two_hop_prompts() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "Take the default TCP port of zyx_mesh_connect() and add 18 to it. What is the resulting number?",
            "49200",
        ),
        (
            "아르카디아 해양연구소 본관의 지상 층수에 6층을 더하면 총 몇 층이 되나요?",
            "25",
        ),
        (
            "한빛-7 위성의 운용 궤도 고도(km)보다 88km 더 높은 궤도는 몇 km인가요?",
            "700",
        ),
        (
            "Does the emergency override code of Project Helios-9 end with OMEGA or SIGMA? Answer in one word.",
            "OMEGA",
        ),
    ]
}

fn render_model_prompt(model: &LoadedModel, user_prompt: &str) -> String {
    match model {
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            render_gemma4_generation_prompt(None, user_prompt)
        }
        LoadedModel::Qwen3(_) => {
            // Empty `<think>\n\n</think>\n\n` suppresses long CoT on Qwen3-0.6B so greedy 64-token eval finishes cleanly
            format!(
                "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        }
        LoadedModel::Kanana2O(_) => {
            format!(
                "<|begin_of_text|><|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        }
        LoadedModel::MuseGlimmer(_) | LoadedModel::MuseGlimmerVLM(_) => {
            format!(
                "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.\n\nValid recipients: user, self.<|eot|><|start|>user<|message|>{user_prompt}<|eot|><|start|>assistant to=user<|message|>"
            )
        }
        _ => format!(
            "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        ),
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
    let max_b = base_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_m = mod_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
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

fn greedy_generate_universal(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    max_new_tokens: usize,
    eos_ids: &[i32],
) -> Result<(String, usize, f64)> {
    if let Some(g4) = extract_gemma4_wrapper(model) {
        g4.reset_caches();
    }
    let mut caches = model.make_caches();
    reset_external_engram_turn_state();

    let formatted = render_model_prompt(model, user_prompt);
    let prompt_u32 = tokenizer.encode(&formatted, false)?;
    let prompt_i32: Vec<i32> = prompt_u32.into_iter().map(|t| t as i32).collect();
    let prefill_arr = mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
    let logits = model.forward(&prefill_arr, &mut caches, None);
    let mut next_tok = argmax_last_token(&logits);

    let decode_t0 = Instant::now();
    let mut out_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
    for step in 0..max_new_tokens {
        if eos_ids.contains(&next_tok) {
            break;
        }
        out_ids.push(next_tok as u32);
        if step + 1 >= max_new_tokens {
            break;
        }
        let step_arr: UniquePtr<MlxArray> = mlxcel_core::from_slice_i32(&[next_tok], &[1, 1]);
        let step_logits = model.forward(&step_arr, &mut caches, None);
        next_tok = argmax_last_token(&step_logits);
    }
    let decode_secs = decode_t0.elapsed().as_secs_f64().max(1e-9);
    let text = tokenizer.decode(&out_ids, true)?;
    let tok_s = if out_ids.len() > 1 {
        ((out_ids.len() - 1) as f64) / decode_secs
    } else {
        0.0
    };
    Ok((text, out_ids.len(), tok_s))
}

#[derive(Serialize)]
struct SuiteMetrics {
    label: String,
    compile_report: Option<ExternalEngramCompileReport>,
    verbatim_hits: usize,
    verbatim_total: usize,
    paraphrase_hits: usize,
    paraphrase_total: usize,
    two_hop_hits: usize,
    two_hop_total: usize,
    retain_hits: usize,
    retain_total: usize,
    mean_retain_kl: f64,
    max_retain_kl: f64,
    decode_tok_per_sec_non_hit: f64,
    decode_tok_per_sec_on_hit: f64,
    sample_outputs: Vec<(String, String)>,
}

fn evaluate_suite(
    label: &str,
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    cases: &[EvalCase],
    base_retain_logits: &[Vec<f32>],
    eos_ids: &[i32],
    compile_report: Option<ExternalEngramCompileReport>,
) -> Result<SuiteMetrics> {
    let mut verbatim_hits = 0usize;
    let mut paraphrase_hits = 0usize;
    let mut sample_outputs = Vec::new();

    for (idx, c) in cases.iter().enumerate() {
        let (v_out, _, _) =
            greedy_generate_universal(model, tokenizer, &c.fact.prompt, 48, eos_ids)?;
        if v_out.to_lowercase().contains(&c.expected_key.to_lowercase()) {
            verbatim_hits += 1;
        }
        let (p_out, _, _) =
            greedy_generate_universal(model, tokenizer, c.paraphrase_prompt, 48, eos_ids)?;
        if p_out.to_lowercase().contains(&c.expected_key.to_lowercase()) {
            paraphrase_hits += 1;
        }
        if idx == 0 || idx == 2 || idx == 8 || idx == 10 {
            sample_outputs.push((
                format!("[Verbatim] {}", c.fact.prompt),
                v_out.trim().to_string(),
            ));
            sample_outputs.push((
                format!("[Paraphrase] {}", c.paraphrase_prompt),
                p_out.trim().to_string(),
            ));
        }
    }

    let hop_cases = two_hop_prompts();
    let mut two_hop_hits = 0usize;
    for (q, expected) in &hop_cases {
        let (ans, _, _) = greedy_generate_universal(model, tokenizer, q, 96, eos_ids)?;
        if ans.to_lowercase().contains(&expected.to_lowercase()) {
            two_hop_hits += 1;
        }
        sample_outputs.push((format!("[2-Hop] {q}"), ans.trim().to_string()));
    }

    let retain_cases = disjoint_retain_prompts();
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
        let (ans, _, _) = greedy_generate_universal(model, tokenizer, q, 96, eos_ids)?;
        let low = ans.to_lowercase();
        if expected_variants.iter().any(|pat| low.contains(pat)) {
            retain_hits += 1;
        }
    }

    let (_, _, tok_s_non_hit) = greedy_generate_universal(
        model,
        tokenizer,
        "Explain the difference between TCP and UDP in three concise bullet points.",
        80,
        eos_ids,
    )?;
    let (_, _, tok_s_hit) = greedy_generate_universal(
        model,
        tokenizer,
        "Explain Project Helios-9's emergency override code and why complex alphanumeric codes improve safety in three bullet points.",
        80,
        eos_ids,
    )?;

    Ok(SuiteMetrics {
        label: label.to_string(),
        compile_report,
        verbatim_hits,
        verbatim_total: cases.len(),
        paraphrase_hits,
        paraphrase_total: cases.len(),
        two_hop_hits,
        two_hop_total: hop_cases.len(),
        retain_hits,
        retain_total: retain_cases.len(),
        mean_retain_kl: kl_sum / (retain_cases.len() as f64),
        max_retain_kl: kl_max,
        decode_tok_per_sec_non_hit: tok_s_non_hit,
        decode_tok_per_sec_on_hit: tok_s_hit,
        sample_outputs,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/a405394/models/google_gemma-4-E2B-it"));
    let out_json = args.get(2).map(PathBuf::from);
    let run_vjp = args.iter().any(|a| a == "--with-vjp");
    let fast_optimal = args.iter().any(|a| a == "--optimal-only");

    println!("=== Loading Model from {} ===", model_dir.display());
    let load_t0 = Instant::now();
    let (loaded, tokenizer) =
        mlxcel::load_model(&model_dir).map_err(|e| anyhow::anyhow!("load_model failed: {e}"))?;

    let mut eos_ids = loaded.eos_token_ids();
    for special in [
        "<turn|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<eos>",
        "<|end_of_text|>",
        "<|eot|>",
    ] {
        if let Ok(ids) = tokenizer.encode(special, false)
            && ids.len() == 1
            && !eos_ids.contains(&(ids[0] as i32))
        {
            eos_ids.push(ids[0] as i32);
        }
    }

    let num_layers = loaded.num_layers();
    let geom_info = if let Some(g4) = extract_gemma4_wrapper(&loaded) {
        let (nl, hs, pd, fks) = gemma4_geometry(g4);
        format!("Gemma4(layers={nl}, hidden={hs}, ple={pd}, first_kv_shared=L{fks})")
    } else if let LoadedModel::MuseGlimmer(mg) = &loaded {
        let inner = mg.inner_text_model();
        format!("MuseGlimmer(layers={}, hidden={})", inner.num_layers(), inner.hidden_size())
    } else if let LoadedModel::MuseGlimmerVLM(vlm) = &loaded {
        let inner = vlm.text.inner_text_model();
        format!("MuseGlimmerVLM(layers={}, hidden={})", inner.num_layers(), inner.hidden_size())
    } else {
        format!("UniversalModel(layers={num_layers})")
    };
    println!(
        "Loaded in {:.2}s | {}",
        load_t0.elapsed().as_secs_f64(),
        geom_info
    );

    set_active_profile(None);
    mount_external_engram(None);

    let cases = build_16_bilingual_facts();
    let facts: Vec<Gemma4FactPair> = cases.iter().map(|c| c.fact.clone()).collect();

    let retain_cases = disjoint_retain_prompts();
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

    let mut results: Vec<SuiteMetrics> = Vec::new();

    // 0. Base
    println!("\n[0] Unmodified Base Model...");
    let base_m = evaluate_suite(
        "0_base_unmodified",
        &loaded,
        &tokenizer,
        &cases,
        &base_retain_logits,
        &eos_ids,
        None,
    )?;
    println!(
        "    Base -> Verbatim: {}/{}, Paraphrase: {}/{}, 2-Hop: {}/{}, Retain: {}/{}, Decode: {:.1} tok/s",
        base_m.verbatim_hits,
        base_m.verbatim_total,
        base_m.paraphrase_hits,
        base_m.paraphrase_total,
        base_m.two_hop_hits,
        base_m.two_hop_total,
        base_m.retain_hits,
        base_m.retain_total,
        base_m.decode_tok_per_sec_non_hit,
    );
    results.push(base_m);

    if !fast_optimal {
        // 1..4. Surgical Zone Ablation: EmbedOnly vs RerankOnly vs Dual(Embed+Rerank) vs AllKvLayers
        let policies = [
            ("1a_zone_embed_only", EngramZonePolicy::EmbedZoneOnly),
            ("1b_zone_rerank_only", EngramZonePolicy::RerankZoneOnly),
            (
                "1c_zone_dual_embed_and_rerank",
                EngramZonePolicy::DualEmbedAndRerank,
            ),
            ("1d_zone_all_kv_layers_fp16", EngramZonePolicy::AllKvLayers),
        ];

        for (tag, policy) in policies {
            println!(
                "\n[{}] Compiling 0-Train 3-Key External Zone-KV ({})...",
                tag,
                policy.label()
            );
            let (sidecar, rep) =
                compile_universal_zone_kv_engram(&loaded, &tokenizer, &facts, policy, 0.35)?;
            println!(
                "    Active layers={:?} ({} layers!) | {} 3-key entries | {:.1} KB | {:.1} ms (0 backprop steps)",
                rep.hook_layers,
                rep.hook_layers.len(),
                rep.active_3key_entries,
                rep.approx_memory_kb,
                rep.compile_or_train_ms,
            );
            let arc_sc = Arc::new(sidecar);
            mount_external_engram(Some(Arc::clone(&arc_sc)));
            let m = evaluate_suite(
                tag,
                &loaded,
                &tokenizer,
                &cases,
                &base_retain_logits,
                &eos_ids,
                Some(rep),
            )?;
            println!(
                "    Eval [{}] -> Verbatim: {}/{}, Paraphrase: {}/{}, 2-Hop: {}/{}, Retain: {}/{} (max KL={:.8}), Decode(non-hit/hit): {:.1} / {:.1} tok/s",
                policy.label(),
                m.verbatim_hits,
                m.verbatim_total,
                m.paraphrase_hits,
                m.paraphrase_total,
                m.two_hop_hits,
                m.two_hop_total,
                m.retain_hits,
                m.retain_total,
                m.max_retain_kl,
                m.decode_tok_per_sec_non_hit,
                m.decode_tok_per_sec_on_hit,
            );
            results.push(m);
            mount_external_engram(None);
        }
    }

    // Optimal Zero-Training Compressed 3-Key KV-Engram Suite (FP16 vs INT8 vs PolarQuant Turbo4 4-bit + L_embed Gate!)
    let compressions = [
        ("opt_zero_train_fp16", KvSlotCompression::Fp16),
        ("opt_zero_train_int8_2x", KvSlotCompression::Int8),
        ("opt_zero_train_turbo4_asym", KvSlotCompression::Turbo4Asym),
        ("opt_zero_train_turbo4_4bit_4x", KvSlotCompression::Turbo4Sym),
    ];
    for (tag, comp) in compressions {
        println!(
            "\n[{}] Compiling Optimal 0-Train 3-Key + L_embed-Gated KV-Engram (compression={})...",
            tag,
            comp.label()
        );
        let (sidecar, rep) = compile_universal_zone_kv_engram_compressed(
            &loaded,
            &tokenizer,
            &facts,
            EngramZonePolicy::AllKvLayers,
            comp,
            0.35,
        )?;
        println!(
            "    Layers={} | {} 3-key entries | {:.1} KB ({:.1} KB/fact!) | {:.1} ms (0 gradient steps!)",
            rep.hook_layers.len(),
            rep.active_3key_entries,
            rep.approx_memory_kb,
            rep.approx_memory_kb / (rep.num_facts.max(1) as f64),
            rep.compile_or_train_ms,
        );
        let arc_sc = Arc::new(sidecar);
        mount_external_engram(Some(Arc::clone(&arc_sc)));
        let m = evaluate_suite(
            tag,
            &loaded,
            &tokenizer,
            &cases,
            &base_retain_logits,
            &eos_ids,
            Some(rep),
        )?;
        println!(
            "    Eval [{}] -> Verbatim: {}/{}, Paraphrase: {}/{}, 2-Hop: {}/{}, Retain: {}/{} (max KL={:.8}), Decode(non-hit/hit): {:.1} / {:.1} tok/s",
            comp.label(),
            m.verbatim_hits,
            m.verbatim_total,
            m.paraphrase_hits,
            m.paraphrase_total,
            m.two_hop_hits,
            m.two_hop_total,
            m.retain_hits,
            m.retain_total,
            m.max_retain_kl,
            m.decode_tok_per_sec_non_hit,
            m.decode_tok_per_sec_on_hit,
        );
        if matches!(comp, KvSlotCompression::Turbo4Sym) {
            mount_external_engram(None);
            let mut erasable = Arc::try_unwrap(arc_sc).unwrap_or_else(|_| unreachable!());
            let erase_t0 = Instant::now();
            let r1 = erasable.surgical_erase_phrase(&tokenizer, "Project Helios-9");
            let r2 = erasable.surgical_erase_phrase(&tokenizer, "세라핌-X9");
            let erase_ms = erase_t0.elapsed().as_secs_f64() * 1000.0;
            mount_external_engram(Some(Arc::new(erasable)));
            let (h_after, _, _) =
                greedy_generate_universal(&loaded, &tokenizer, &cases[0].fact.prompt, 36, &eos_ids)?;
            let (s_after, _, _) =
                greedy_generate_universal(&loaded, &tokenizer, &cases[10].fact.prompt, 36, &eos_ids)?;
            println!(
                "    [Turbo4 4-bit Surgical Erase] {:.3} ms | erased={} | Helios-9 forgotten={} | 세라핌-X9 forgotten={}",
                erase_ms,
                r1 + r2,
                !h_after.to_lowercase().contains("ax-7749-omega"),
                !s_after.to_lowercase().contains("kr-8820-delta"),
            );
        }
        results.push(m);
        mount_external_engram(None);
    }

    // Minimized Micro-LoRA / Low-Rank Residual Engram (`d_key = 32` -> rank-96 `[W_K, W_V]` ONLY at Dual `[L_embed, L_rerank]`, NaN-fixed `rms_eps = 1e-4`)
    if run_vjp && let Some(g4) = extract_gemma4_wrapper(&loaded) {
        let (nl, _, _, fks) = gemma4_geometry(g4);
        let (dual_layers, _) =
            EngramZonePolicy::DualEmbedAndRerank.resolve_layers(nl, fks.max(1));
        let hook_pair = vec![
            *dual_layers.first().unwrap_or(&8),
            *dual_layers.last().unwrap_or(&14),
        ];
        println!(
            "\n[Micro-LoRA] Calibrating Minimized Rank-96 Residual+ShortConv Engram at Dual [L_embed, L_rerank] = {:?} (20 VJP steps)...",
            hook_pair
        );
        let (res_sc, res_rep) =
            build_residual_gated_conv_engram(g4, &tokenizer, &facts, &hook_pair, 32, 20, 0.04)?;
        println!(
            "    Calibrated in {:.1} ms ({} steps, loss {:?} -> {:?}, {:.1} KB)",
            res_rep.compile_or_train_ms,
            res_rep.steps_run,
            res_rep.initial_loss,
            res_rep.final_loss,
            res_rep.approx_memory_kb,
        );
        mount_external_engram(Some(Arc::new(res_sc)));
        let res_m = evaluate_suite(
            "micro_lora_dual_zone_residual_vjp",
            &loaded,
            &tokenizer,
            &cases,
            &base_retain_logits,
            &eos_ids,
            Some(res_rep),
        )?;
        println!(
            "    Eval (Minimized Micro-LoRA Residual VJP) -> Verbatim: {}/{}, Paraphrase: {}/{}, 2-Hop: {}/{}, Retain: {}/{} (max KL={:.8})",
            res_m.verbatim_hits,
            res_m.verbatim_total,
            res_m.paraphrase_hits,
            res_m.paraphrase_total,
            res_m.two_hop_hits,
            res_m.two_hop_total,
            res_m.retain_hits,
            res_m.retain_total,
            res_m.max_retain_kl,
        );
        results.push(res_m);
        mount_external_engram(None);
    }

    if let Some(json_path) = out_json {
        let payload = serde_json::json!({
            "model_dir": model_dir,
            "num_layers": num_layers,
            "geometry": geom_info,
            "results": results,
        });
        std::fs::write(&json_path, serde_json::to_string_pretty(&payload)?)?;
        println!("\nSaved JSON report to {}", json_path.display());
    }

    Ok(())
}
