// End-to-end empirical benchmark for Post-Hoc Multi-Token N-Gram PLE Grafting
// on Gemma-4-E2B-it (35L) and Gemma-4-E4B-it (42L).
//
// Usage:
//   ./target/release/examples/gemma4_ngram_bench <model_dir> [output.json] [--fast-only]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use mlxcel::models::gemma4::Gemma4Wrapper;
use mlxcel::special::gemma4_ngram_ple::{
    Gemma4FactPair, Gemma4NgramMode, Gemma4NgramTrainConfig, Gemma4NgramTrainReport,
    Gemma4TrainStrategy, extract_gemma4_wrapper, gemma4_geometry,
    render_gemma4_generation_prompt, reset_direct_rolling_tail, set_thread_ngram_mode,
    surgical_erase_gemma4_ngram_rows, train_gemma4_ngram_ple,
};
use mlxcel::special::registry::{ProfileSpec, ResolvedProfile, SpecialRegistry};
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
            expected_key: "19층",
        },
        EvalCase {
            fact: Gemma4FactPair {
                prompt: "클라우드코어-SDK에서 기본 소켓 타임아웃 값은 얼마로 설정되어 있나요?".into(),
                answer: "클라우드코어-SDK의 기본 소켓 타임아웃 값은 3750ms입니다.".into(),
                anchor: Some("클라우드코어-SDK".into()),
                system: None,
            },
            paraphrase_prompt: "클라우드코어-SDK는 기본 타임아웃이 몇 ms야?",
            expected_key: "3750ms",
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
            expected_key: "612km",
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

fn make_overlay_profile(name: &str, ple_path: &Path) -> Result<Arc<ResolvedProfile>> {
    let reg = SpecialRegistry::new(None);
    let spec: ProfileSpec = serde_json::from_value(serde_json::json!({
        "ple_overlays": [ple_path.to_string_lossy().to_string()]
    }))?;
    reg.upsert_profile(name.to_string(), spec)?;
    reg.resolve(name)
        .ok_or_else(|| anyhow::anyhow!("failed to resolve profile '{name}'"))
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

fn greedy_generate(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    max_new_tokens: usize,
    eos_ids: &[i32],
) -> Result<(String, usize, f64)> {
    wrapper.reset_caches();
    reset_direct_rolling_tail();

    let formatted = render_gemma4_generation_prompt(None, user_prompt);
    let prompt_u32 = tokenizer.encode(&formatted, false)?;
    let prompt_i32: Vec<i32> = prompt_u32.into_iter().map(|t| t as i32).collect();
    let prefill_arr =
        mlxcel_core::from_slice_i32(&prompt_i32, &[1, prompt_i32.len() as i32]);
    let logits = wrapper.forward(&prefill_arr, &mut [], None);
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
        let step_logits = wrapper.forward(&step_arr, &mut [], None);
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
struct EvalMetrics {
    label: String,
    train_report: Option<Gemma4NgramTrainReport>,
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
    decode_tok_per_sec: f64,
    sample_outputs: Vec<(String, String)>,
}

fn evaluate_suite(
    label: &str,
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    cases: &[EvalCase],
    base_retain_logits: &[Vec<f32>],
    eos_ids: &[i32],
    train_report: Option<Gemma4NgramTrainReport>,
) -> Result<EvalMetrics> {
    let mut verbatim_hits = 0usize;
    let mut paraphrase_hits = 0usize;
    let mut sample_outputs = Vec::new();

    for (idx, c) in cases.iter().enumerate() {
        let (v_out, _, _) = greedy_generate(wrapper, tokenizer, &c.fact.prompt, 36, eos_ids)?;
        if v_out.to_lowercase().contains(&c.expected_key.to_lowercase()) {
            verbatim_hits += 1;
        }
        let (p_out, _, _) =
            greedy_generate(wrapper, tokenizer, c.paraphrase_prompt, 36, eos_ids)?;
        if p_out.to_lowercase().contains(&c.expected_key.to_lowercase()) {
            paraphrase_hits += 1;
        }
        if idx < 4 || idx == 8 || idx == 10 {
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
        let (ans, _, _) = greedy_generate(wrapper, tokenizer, q, 72, eos_ids)?;
        if ans.to_lowercase().contains(&expected.to_lowercase()) {
            two_hop_hits += 1;
        }
    }

    let retain_cases = disjoint_retain_prompts();
    let mut retain_hits = 0usize;
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    for (idx, (q, expected_variants)) in retain_cases.iter().enumerate() {
        wrapper.reset_caches();
        reset_direct_rolling_tail();
        let formatted = render_gemma4_generation_prompt(None, q);
        let ids: Vec<i32> = tokenizer
            .encode(&formatted, false)?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
        let logits = wrapper.forward(&arr, &mut [], None);
        let cur_l = last_logits_f32(&logits);
        let kl = kl_divergence_from_logits(&base_retain_logits[idx], &cur_l);
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
        }
        let (ans, _, _) = greedy_generate(wrapper, tokenizer, q, 96, eos_ids)?;
        let low = ans.to_lowercase();
        if expected_variants.iter().any(|pat| low.contains(pat)) {
            retain_hits += 1;
        }
    }

    let (_, _, tok_s) = greedy_generate(
        wrapper,
        tokenizer,
        "Explain the difference between TCP and UDP in three concise bullet points.",
        96,
        eos_ids,
    )?;

    Ok(EvalMetrics {
        label: label.to_string(),
        train_report,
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
        decode_tok_per_sec: tok_s,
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
    let full_matrix = !args.iter().any(|a| a == "--fast-only");

    println!("=== Loading Gemma-4 Model from {} ===", model_dir.display());
    let load_t0 = Instant::now();
    let (loaded, tokenizer) =
        mlxcel::load_model(&model_dir).map_err(|e| anyhow::anyhow!("load_model failed: {e}"))?;
    let wrapper = extract_gemma4_wrapper(&loaded)
        .ok_or_else(|| anyhow::anyhow!("loaded model is not a Gemma-4 variant"))?;
    let mut eos_ids = wrapper.eos_token_ids().to_vec();
    for extra in [1, 106, 107] {
        if !eos_ids.contains(&extra) {
            eos_ids.push(extra);
        }
    }
    if let Ok(t_eot) = tokenizer.encode("<turn|>", false)
        && t_eot.len() == 1
        && !eos_ids.contains(&(t_eot[0] as i32))
    {
        eos_ids.push(t_eot[0] as i32);
    }

    let (num_layers, hidden_size, ple_dim, first_kv_shared) = gemma4_geometry(wrapper);
    let kv_anchor_split = first_kv_shared.saturating_sub(2);
    println!(
        "Loaded in {:.2}s | layers={} hidden={} ple_dim={} first_kv_shared=L{} optimal_kv_anchor_split=L{}",
        load_t0.elapsed().as_secs_f64(),
        num_layers,
        hidden_size,
        ple_dim,
        first_kv_shared,
        kv_anchor_split,
    );

    let cases = build_16_bilingual_facts();
    let facts: Vec<Gemma4FactPair> = cases.iter().map(|c| c.fact.clone()).collect();

    set_active_profile(None);
    let retain_cases = disjoint_retain_prompts();
    let mut base_retain_logits = Vec::with_capacity(retain_cases.len());
    for (q, _) in &retain_cases {
        wrapper.reset_caches();
        reset_direct_rolling_tail();
        let formatted = render_gemma4_generation_prompt(None, q);
        let ids: Vec<i32> = tokenizer
            .encode(&formatted, false)?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
        let logits = wrapper.forward(&arr, &mut [], None);
        base_retain_logits.push(last_logits_f32(&logits));
    }

    let work_dir = std::env::temp_dir().join(format!(
        "gemma4_ngram_bench_v2_{}",
        model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
    ));
    std::fs::create_dir_all(&work_dir)?;

    let mut all_results: Vec<EvalMetrics> = Vec::new();

    // 0. Unmodified Baseline
    println!("\n[0] Evaluating unmodified base model...");
    let base_metrics = evaluate_suite(
        "0_base_unmodified",
        wrapper,
        &tokenizer,
        &cases,
        &base_retain_logits,
        &eos_ids,
        None,
    )?;
    println!(
        "    Base -> Verbatim: {}/{}, Paraphrase: {}/{}, 2-Hop: {}/{}, Retain: {}/{}, Decode: {:.1} tok/s",
        base_metrics.verbatim_hits,
        base_metrics.verbatim_total,
        base_metrics.paraphrase_hits,
        base_metrics.paraphrase_total,
        base_metrics.two_hop_hits,
        base_metrics.two_hop_total,
        base_metrics.retain_hits,
        base_metrics.retain_total,
        base_metrics.decode_tok_per_sec,
    );
    all_results.push(base_metrics);

    let steps = 22usize;

    // 1A. Fastest-Way Full-Depth: BatchedFullVjp + ActiveSubvocabHead + Entity-Anchor MultiSkip3
    println!(
        "\n[1A] Fastest Full-Depth: BatchedFullVjp + ActiveSubvocabHead (MultiSkip3, B=32, L0..L{}, max {} steps, target_loss=0.01)...",
        num_layers, steps
    );
    let fast_full_ple = work_dir.join("fastest_subvocab_fulldepth_multiskip3.ple");
    let fast_full_cfg = Gemma4NgramTrainConfig {
        mode: Gemma4NgramMode::MultiSkip3,
        strategy: Gemma4TrainStrategy::BatchedFullVjp { batch_size: 32 },
        steps,
        lr: 0.16,
        lr_min: 0.03,
        warmup_steps: 2,
        l2_reg: 1e-4,
        grad_clip_norm: 5.0,
        max_prompt_df: 2,
        include_answer_ngrams: true,
        use_active_subvocab_head: true,
        target_loss: Some(0.010),
    };
    set_active_profile(None);
    let fast_full_rep =
        train_gemma4_ngram_ple(wrapper, &tokenizer, &facts, &fast_full_cfg, &fast_full_ple)?;
    println!(
        "    Trained {} rows in {:.1} ms total ({} steps, precache {:.1} ms + VJP {:.1} ms = {:.1} ms/step) | loss {:.4} -> {:.4} | .ple = {:.1} KB",
        fast_full_rep.trainable_rows,
        fast_full_rep.total_ms,
        fast_full_rep.steps_run,
        fast_full_rep.precache_ms,
        fast_full_rep.vjp_loop_ms,
        fast_full_rep.ms_per_step,
        fast_full_rep.initial_loss,
        fast_full_rep.final_loss,
        (fast_full_rep.artifact_bytes as f64) / 1024.0,
    );
    {
        let _m = set_thread_ngram_mode(Gemma4NgramMode::MultiSkip3);
        let prof = make_overlay_profile("gemma4-fast-full", &fast_full_ple)?;
        set_active_profile(Some(prof));
        let m = evaluate_suite(
            "1a_fastest_subvocab_fulldepth_multiskip3",
            wrapper,
            &tokenizer,
            &cases,
            &base_retain_logits,
            &eos_ids,
            Some(fast_full_rep),
        )?;
        println!(
            "    Eval -> Verbatim: {}/{}, Paraphrase: {}/{}, 2-Hop: {}/{}, Retain: {}/{} (mean KL={:.6}, max KL={:.6}), Decode: {:.1} tok/s",
            m.verbatim_hits,
            m.verbatim_total,
            m.paraphrase_hits,
            m.paraphrase_total,
            m.two_hop_hits,
            m.two_hop_total,
            m.retain_hits,
            m.retain_total,
            m.mean_retain_kl,
            m.max_retain_kl,
            m.decode_tok_per_sec,
        );
        for (q, a) in &m.sample_outputs {
            println!("      {q}\n        => {a}");
        }
        all_results.push(m);
        set_active_profile(None);
    }

    // 1B. Ultra-Fastest Cached-Trunk: BatchedCachedTrunkVjp + ActiveSubvocabHead (split = KV-Anchor - 2)
    println!(
        "\n[1B] Ultra-Fastest Cached-Trunk: BatchedCachedTrunkVjp + ActiveSubvocabHead (MultiSkip3, B=32, L{}..L{}, {} steps)...",
        kv_anchor_split, num_layers, steps
    );
    let fast_trunk_ple = work_dir.join("ultrafast_subvocab_cached_trunk.ple");
    let fast_trunk_cfg = Gemma4NgramTrainConfig {
        strategy: Gemma4TrainStrategy::BatchedCachedTrunkVjp {
            batch_size: 32,
            split_layer: kv_anchor_split,
        },
        target_loss: Some(0.015),
        ..fast_full_cfg.clone()
    };
    let fast_trunk_rep =
        train_gemma4_ngram_ple(wrapper, &tokenizer, &facts, &fast_trunk_cfg, &fast_trunk_ple)?;
    println!(
        "    Trained {} rows in {:.1} ms total ({} steps, precache {:.1} ms + VJP {:.1} ms = {:.1} ms/step) | loss {:.4} -> {:.4}",
        fast_trunk_rep.trainable_rows,
        fast_trunk_rep.total_ms,
        fast_trunk_rep.steps_run,
        fast_trunk_rep.precache_ms,
        fast_trunk_rep.vjp_loop_ms,
        fast_trunk_rep.ms_per_step,
        fast_trunk_rep.initial_loss,
        fast_trunk_rep.final_loss,
    );
    {
        let _m = set_thread_ngram_mode(Gemma4NgramMode::MultiSkip3);
        let prof = make_overlay_profile("gemma4-fast-trunk", &fast_trunk_ple)?;
        set_active_profile(Some(prof));
        let m = evaluate_suite(
            "1b_ultrafast_subvocab_cached_trunk_multiskip3",
            wrapper,
            &tokenizer,
            &cases,
            &base_retain_logits,
            &eos_ids,
            Some(fast_trunk_rep),
        )?;
        println!(
            "    Eval -> Verbatim: {}/{}, Paraphrase: {}/{}, 2-Hop: {}/{}, Retain: {}/{} (max KL={:.6})",
            m.verbatim_hits,
            m.verbatim_total,
            m.paraphrase_hits,
            m.paraphrase_total,
            m.two_hop_hits,
            m.two_hop_total,
            m.retain_hits,
            m.retain_total,
            m.max_retain_kl,
        );
        all_results.push(m);
        set_active_profile(None);
    }

    if full_matrix {
        // 2. Full-262k-Head BatchedFullVjp speed reference (4 steps)
        println!(
            "\n[2] Benchmarking Full-262k-Vocab LM Head BatchedFullVjp speed (4 steps, ActiveSubvocabHead=false)..."
        );
        let full262k_ple = work_dir.join("full_262k_head_4ep.ple");
        let full262k_cfg = Gemma4NgramTrainConfig {
            steps: 4,
            use_active_subvocab_head: false,
            target_loss: None,
            ..fast_full_cfg.clone()
        };
        let full262k_rep =
            train_gemma4_ngram_ple(wrapper, &tokenizer, &facts, &full262k_cfg, &full262k_ple)?;
        println!(
            "    Full-262k-Head BatchedFullVjp: {:.1} ms/step (vs Subvocab {:.1} ms/step!)",
            full262k_rep.ms_per_step,
            all_results[1].train_report.as_ref().map_or(0.0, |r| r.ms_per_step)
        );
        all_results.push(EvalMetrics {
            label: "2_speed_ref_full262k_head_batched".into(),
            train_report: Some(full262k_rep),
            verbatim_hits: 0,
            verbatim_total: cases.len(),
            paraphrase_hits: 0,
            paraphrase_total: cases.len(),
            two_hop_hits: 0,
            two_hop_total: 4,
            retain_hits: 6,
            retain_total: 6,
            mean_retain_kl: 0.0,
            max_retain_kl: 0.0,
            decode_tok_per_sec: 0.0,
            sample_outputs: Vec::new(),
        });

        // 3. Naive Sequential B=1 Full-262k-Head speed reference (2 epochs)
        println!(
            "\n[3] Benchmarking Naive SequentialFullVjp (B=1, Full-262k-Head, 2 epochs)..."
        );
        let seq_ple = work_dir.join("seq_full_2ep.ple");
        let seq_cfg = Gemma4NgramTrainConfig {
            strategy: Gemma4TrainStrategy::SequentialFullVjp,
            steps: 2,
            use_active_subvocab_head: false,
            target_loss: None,
            ..fast_full_cfg.clone()
        };
        let seq_rep = train_gemma4_ngram_ple(wrapper, &tokenizer, &facts, &seq_cfg, &seq_ple)?;
        println!("    Naive SequentialFullVjp: {:.1} ms/epoch", seq_rep.ms_per_step);
        all_results.push(EvalMetrics {
            label: "3_speed_ref_naive_sequential_b1".into(),
            train_report: Some(seq_rep),
            verbatim_hits: 0,
            verbatim_total: cases.len(),
            paraphrase_hits: 0,
            paraphrase_total: cases.len(),
            two_hop_hits: 0,
            two_hop_total: 4,
            retain_hits: 6,
            retain_total: 6,
            mean_retain_kl: 0.0,
            max_retain_kl: 0.0,
            decode_tok_per_sec: 0.0,
            sample_outputs: Vec::new(),
        });

        // 4. Causal KV-Sharing Boundary Ablation: strictly ABOVE `first_kv_shared_idx`
        println!(
            "\n[4] Causal KV-Sharing Ablation: grafting strictly above KV anchor (L{}..L{})...",
            first_kv_shared, num_layers
        );
        let above_ple = work_dir.join("above_kv_anchor.ple");
        let above_cfg = Gemma4NgramTrainConfig {
            strategy: Gemma4TrainStrategy::BatchedCachedTrunkVjp {
                batch_size: 32,
                split_layer: first_kv_shared,
            },
            target_loss: None,
            ..fast_full_cfg.clone()
        };
        let above_rep =
            train_gemma4_ngram_ple(wrapper, &tokenizer, &facts, &above_cfg, &above_ple)?;
        {
            let _m = set_thread_ngram_mode(Gemma4NgramMode::MultiSkip3);
            let prof = make_overlay_profile("gemma4-above-kv", &above_ple)?;
            set_active_profile(Some(prof));
            let m = evaluate_suite(
                "4_ablation_above_kv_shared_boundary",
                wrapper,
                &tokenizer,
                &cases,
                &base_retain_logits,
                &eos_ids,
                Some(above_rep),
            )?;
            println!(
                "    Above-KV-Boundary Eval -> Verbatim: {}/{}, Paraphrase: {}/{}",
                m.verbatim_hits, m.verbatim_total, m.paraphrase_hits, m.paraphrase_total,
            );
            all_results.push(m);
            set_active_profile(None);
        }

        // 5. Hashing Topology Ablation (Full-Depth + ActiveSubvocab): Unigram1 vs Contiguous23
        for (mode, tag) in [
            (Gemma4NgramMode::Unigram1, "5a_ablation_unigram1"),
            (Gemma4NgramMode::Contiguous23, "5b_ablation_contiguous23"),
        ] {
            println!("\n[5] Hashing Ablation: {tag} ({mode:?})...");
            let m_ple = work_dir.join(format!("{tag}.ple"));
            let m_cfg = Gemma4NgramTrainConfig {
                mode,
                target_loss: Some(0.010),
                ..fast_full_cfg.clone()
            };
            let m_rep = train_gemma4_ngram_ple(wrapper, &tokenizer, &facts, &m_cfg, &m_ple)?;
            let _m = set_thread_ngram_mode(mode);
            let prof = make_overlay_profile(tag, &m_ple)?;
            set_active_profile(Some(prof));
            let m = evaluate_suite(
                tag,
                wrapper,
                &tokenizer,
                &cases,
                &base_retain_logits,
                &eos_ids,
                Some(m_rep),
            )?;
            println!(
                "    {tag} -> Verbatim: {}/{}, Paraphrase: {}/{}, Retain: {}/{} (max KL={:.6})",
                m.verbatim_hits,
                m.verbatim_total,
                m.paraphrase_hits,
                m.paraphrase_total,
                m.retain_hits,
                m.retain_total,
                m.max_retain_kl,
            );
            all_results.push(m);
            set_active_profile(None);
        }
    }

    // 6. 0-Step Surgical Row Erasure Verification (`< 5 ms` unlearning of 2 targeted facts)
    println!("\n[6] Testing 0-step surgical row erasure (`Project Helios-9` & `세라핌-X9`)...");
    let erased_ple = work_dir.join("erased_two_facts.ple");
    let erase_t0 = Instant::now();
    let (removed_rows, remaining_rows) = surgical_erase_gemma4_ngram_rows(
        &fast_full_ple,
        &erased_ple,
        &tokenizer,
        &["Project Helios-9".to_string(), "세라핌-X9".to_string()],
        Gemma4NgramMode::MultiSkip3,
    )?;
    let erase_ms = erase_t0.elapsed().as_secs_f64() * 1000.0;
    {
        let _m = set_thread_ngram_mode(Gemma4NgramMode::MultiSkip3);
        let prof = make_overlay_profile("gemma4-erased", &erased_ple)?;
        set_active_profile(Some(prof));
        let (h_after, _, _) =
            greedy_generate(wrapper, &tokenizer, &cases[0].fact.prompt, 32, &eos_ids)?;
        let (s_after, _, _) =
            greedy_generate(wrapper, &tokenizer, &cases[10].fact.prompt, 32, &eos_ids)?;
        let mut surviving_other = 0usize;
        for (idx, c) in cases.iter().enumerate() {
            if idx == 0 || idx == 10 {
                continue;
            }
            let (out, _, _) =
                greedy_generate(wrapper, &tokenizer, &c.fact.prompt, 36, &eos_ids)?;
            if out.to_lowercase().contains(&c.expected_key.to_lowercase()) {
                surviving_other += 1;
            }
        }
        let helios_erased = !h_after.to_lowercase().contains("ax-7749-omega");
        let seraphim_erased = !s_after.to_lowercase().contains("kr-8820-delta");
        println!(
            "    0-step surgical erase took {:.2} ms | removed {} rows ({} remaining) | Helios-9 forgotten={} | 세라핌-X9 forgotten={} | Untouched 14 facts retained={}/14",
            erase_ms, removed_rows, remaining_rows, helios_erased, seraphim_erased, surviving_other
        );
        set_active_profile(None);
    }

    if let Some(json_path) = out_json {
        let payload = serde_json::json!({
            "model_dir": model_dir,
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "ple_dim": ple_dim,
            "first_kv_shared_layer": first_kv_shared,
            "optimal_kv_anchor_split": kv_anchor_split,
            "results": all_results,
        });
        std::fs::write(&json_path, serde_json::to_string_pretty(&payload)?)?;
        println!("\nSaved structured benchmark JSON to {}", json_path.display());
    }

    Ok(())
}
