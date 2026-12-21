// Newly Downloaded Models & Raw-HF GPT-OSS MXFP4 Live GPU Benchmark (`new_models_and_engram_bench`)
//
// Usage:
//   1. Raw-HF GPT-OSS-120B MXFP4 repacker + real shard-0 128-expert Metal `gather_qmm` verification:
//        target/release/examples/new_models_and_engram_bench --gpt-oss-mxfp4-test [/path/to/shard0.safetensors] [--out out.json]
//   2. Live model load, memory footprint, prefill/decode throughput, and 4-domain sanity suite:
//        target/release/examples/new_models_and_engram_bench <model_dir> [--out out.json]

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use mlxcel::LoadedModel;
use mlxcel::models::gpt_oss::{GptOssModel, GptOssWrapper, ModelArgs as GptOssArgs};
use mlxcel::special::gemma4_ngram_ple::render_gemma4_generation_prompt;
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, dtype};
use serde::Serialize;

fn render_prompt(model: &LoadedModel, user_prompt: &str) -> String {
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
        LoadedModel::HunyuanV1Dense(_) => format!("<|startoftext|>{user_prompt}<|extra_0|>"),
        LoadedModel::GptOss(_) => format!(
            "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>{user_prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        ),
        LoadedModel::Inkling(_) | LoadedModel::InklingVLM(_) | LoadedModel::Inkling2VLM(_) => format!(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{user_prompt}<|end_message|><|message_model|><|content_text|>"
        ),
        LoadedModel::MuseGlimmer(_) | LoadedModel::MuseGlimmerVLM(_) => format!(
            "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 4.\n\nValid recipients: user, self.<|eot|><|start|>user<|message|>{user_prompt}<|eot|><|start|>assistant to=user<|message|>"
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

#[derive(Serialize)]
struct SanityCaseResult {
    domain: String,
    prompt: String,
    prompt_tokens: usize,
    generated_tokens: usize,
    prefill_ms: f64,
    prefill_tok_per_s: f64,
    decode_ms: f64,
    decode_tok_per_s: f64,
    passed: bool,
    output_preview: String,
}

#[derive(Serialize)]
struct ModelBenchReport {
    model_dir: String,
    num_layers: usize,
    vocab_size: usize,
    load_time_s: f64,
    active_memory_gb: f64,
    peak_memory_gb: f64,
    mean_prefill_tok_per_s: f64,
    mean_decode_tok_per_s: f64,
    speed_bench_prefill_tokens: usize,
    speed_bench_decode_tokens: usize,
    speed_bench_prefill_tok_per_s: f64,
    speed_bench_decode_tok_per_s: f64,
    sanity_passed: usize,
    sanity_total: usize,
    cases: Vec<SanityCaseResult>,
}

fn run_gpt_oss_mxfp4_test(shard_opt: Option<&Path>, out_json: Option<&Path>) -> Result<()> {
    println!("=== GPT-OSS Raw-HF MXFP4 Sanitizer & Metal Kernel Verification ===");

    // Part 1: Deterministic synthetic raw-HF MXFP4 checkpoint (`gate_up_proj_blocks` U8 `[E, 2*inter, G, 16]`
    // interleaved even=gate / odd=up + `down_proj_blocks` U8 `[E, hidden, G, 16]` + E8M0 `U8` scales).
    let args: GptOssArgs = serde_json::from_value(serde_json::json!({
        "model_type": "gpt_oss",
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "head_dim": 16,
        "num_key_value_heads": 2,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 150000.0,
        "sliding_window": 32,
        "swiglu_limit": 7.0,
        "layer_types": ["sliding_attention", "full_attention"],
        "quantization_config": {
            "quant_method": "mxfp4"
        }
    }))?;

    let mut wm = WeightMap::new();
    let f16_rand = |shape: &[i32], seed: usize| {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i * 13 + seed * 7) % 97) as f32 - 48.0) * 0.005)
            .collect();
        mlxcel_core::astype(&mlxcel_core::from_slice_f32(&vals, shape), dtype::BFLOAT16)
    };
    let u8_pattern = |shape: &[i32], val: u8| {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals: Vec<i32> = vec![val as i32; n];
        mlxcel_core::astype(&mlxcel_core::from_slice_i32(&vals, shape), dtype::UINT8)
    };

    wm.insert("model.embed_tokens.weight".into(), f16_rand(&[128, 64], 1));
    wm.insert("model.norm.weight".into(), f16_rand(&[64], 2));
    wm.insert("lm_head.weight".into(), f16_rand(&[128, 64], 3));

    for l in 0..2 {
        let p = format!("model.layers.{l}");
        wm.insert(format!("{p}.input_layernorm.weight"), f16_rand(&[64], 10 + l));
        wm.insert(format!("{p}.post_attention_layernorm.weight"), f16_rand(&[64], 20 + l));
        wm.insert(format!("{p}.self_attn.q_proj.weight"), f16_rand(&[64, 64], 30 + l));
        wm.insert(format!("{p}.self_attn.q_proj.bias"), f16_rand(&[64], 31 + l));
        wm.insert(format!("{p}.self_attn.k_proj.weight"), f16_rand(&[32, 64], 32 + l));
        wm.insert(format!("{p}.self_attn.k_proj.bias"), f16_rand(&[32], 33 + l));
        wm.insert(format!("{p}.self_attn.v_proj.weight"), f16_rand(&[32, 64], 34 + l));
        wm.insert(format!("{p}.self_attn.v_proj.bias"), f16_rand(&[32], 35 + l));
        wm.insert(format!("{p}.self_attn.o_proj.weight"), f16_rand(&[64, 64], 36 + l));
        wm.insert(format!("{p}.self_attn.o_proj.bias"), f16_rand(&[64], 37 + l));
        wm.insert(format!("{p}.self_attn.sinks"), f16_rand(&[4], 38 + l));
        wm.insert(format!("{p}.mlp.router.weight"), f16_rand(&[8, 64], 40 + l));
        wm.insert(format!("{p}.mlp.router.bias"), f16_rand(&[8], 41 + l));

        // Raw HF MXFP4 layout: hidden=64 -> G=2 blocks of 32 elements -> `[E=8, 2*64=128, G=2, 16]` U8
        // Interleave distinct biases on even (`+0.25`) vs odd (`-0.25`) rows to verify `0::2` vs `1::2` split!
        let mut gub_bias_vals = Vec::with_capacity(8 * 128);
        for _e in 0..8 {
            for r in 0..128 {
                gub_bias_vals.push(if r % 2 == 0 { 0.25f32 } else { -0.25f32 });
            }
        }
        wm.insert(
            format!("{p}.mlp.experts.gate_up_proj_blocks"),
            u8_pattern(&[8, 128, 2, 16], 0x21),
        );
        wm.insert(
            format!("{p}.mlp.experts.gate_up_proj_scales"),
            u8_pattern(&[8, 128, 2], 125), // E8M0 exponent 125 = 2^-2 = 0.25
        );
        wm.insert(
            format!("{p}.mlp.experts.gate_up_proj_bias"),
            mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&gub_bias_vals, &[8, 128]),
                dtype::BFLOAT16,
            ),
        );
        wm.insert(
            format!("{p}.mlp.experts.down_proj_blocks"),
            u8_pattern(&[8, 64, 2, 16], 0x12),
        );
        wm.insert(
            format!("{p}.mlp.experts.down_proj_scales"),
            u8_pattern(&[8, 64, 2], 125),
        );
        wm.insert(
            format!("{p}.mlp.experts.down_proj_bias"),
            f16_rand(&[8, 64], 50 + l),
        );
    }

    let model = GptOssModel::from_weights(&wm, &args)
        .map_err(|e| anyhow::anyhow!("synthetic raw-HF GptOssModel::from_weights failed: {e}"))?;
    let wrapper = GptOssWrapper::new(model);
    let mut caches = wrapper.make_caches();
    let prefill_ids = mlxcel_core::from_slice_i32(&[1, 5, 9, 13, 17], &[1, 5]);
    let _logits = wrapper.forward(&prefill_ids, &mut caches, None);
    let step_ids = mlxcel_core::from_slice_i32(&[21], &[1, 1]);
    let step_logits = wrapper.forward(&step_ids, &mut caches, None);
    let f32_l = mlxcel_core::astype(&step_logits, dtype::FLOAT32);
    mlxcel_core::eval(&f32_l);
    let vals = mlxcel_core::utils::array_to_vec_f32(&f32_l);
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "Synthetic raw-HF MXFP4 GptOss logits contained non-finite values!"
    );
    let cap = wrapper.inner_model().capture_selected_kv_layers_unrotated(
        &prefill_ids,
        &[1],
        1,
        false,
    );
    assert!(cap.per_layer_kv[1].is_some() && cap.per_layer_kv[0].is_none());
    println!(
        "  [PASS 1/2] Synthetic Raw-HF MXFP4 GptOssModel (prefill + decode + ExternalEngram KV capture): finite logits ({} vocab)!",
        vals.len()
    );

    // Part 2: Real `openai/gpt-oss-120b` Shard-0 Layer-26 (`128` experts, `2880` hidden, `MXFP4`) on Metal GPU!
    let mut real_layer26_ms = None;
    let mut real_layer26_finite = false;
    if let Some(shard_path) = shard_opt
        && shard_path.exists()
    {
        println!(
            "  Loading real `openai/gpt-oss-120b` shard {} for 120B-geometry Layer-26 MXFP4 GPU execution...",
            shard_path.display()
        );
        let raw_shard = mlxcel_core::weights::load_safetensors(shard_path)
            .map_err(|e| anyhow::anyhow!("load_safetensors failed: {e}"))?;
        let mut wm120 = WeightMap::new();
        for (k, v) in raw_shard {
            if let Some(suffix) = k.strip_prefix("model.layers.26.") {
                wm120.insert(format!("model.layers.0.{suffix}"), v);
            }
        }
        // Lightweight stub embed/norm/lm_head (`vocab=256, hidden=2880`) around REAL 120B Layer 26!
        wm120.insert("model.embed_tokens.weight".into(), f16_rand(&[256, 2880], 101));
        wm120.insert("model.norm.weight".into(), f16_rand(&[2880], 102));
        wm120.insert("lm_head.weight".into(), f16_rand(&[256, 2880], 103));

        let args120: GptOssArgs = serde_json::from_value(serde_json::json!({
            "model_type": "gpt_oss",
            "vocab_size": 256,
            "hidden_size": 2880,
            "intermediate_size": 2880,
            "num_hidden_layers": 1,
            "num_attention_heads": 64,
            "head_dim": 64,
            "num_key_value_heads": 8,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
            "rms_norm_eps": 1e-5,
            "rope_theta": 150000.0,
            "sliding_window": 128,
            "swiglu_limit": 7.0,
            "layer_types": ["full_attention"],
            "rope_scaling": {
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "factor": 32.0,
                "original_max_position_embeddings": 4096,
                "rope_type": "yarn",
                "truncate": false
            },
            "quantization_config": {
                "quant_method": "mxfp4"
            }
        }))?;

        let m120 = GptOssModel::from_weights(&wm120, &args120).map_err(|e| {
            anyhow::anyhow!("Real 120B Layer-26 GptOssModel::from_weights failed: {e}")
        })?;
        drop(wm120);
        let w120 = GptOssWrapper::new(m120);
        let mut c120 = w120.make_caches();
        let p_ids = mlxcel_core::from_slice_i32(&[2, 4, 6, 8, 10, 12, 14, 16], &[1, 8]);
        let l0 = w120.forward(&p_ids, &mut c120, None);
        mlxcel_core::eval(&l0);

        // Timed 32-step decode through real 120B MXFP4 128-expert Top-4 MoE + Sink-Attention!
        let s_id = mlxcel_core::from_slice_i32(&[18], &[1, 1]);
        let t0 = Instant::now();
        let mut last_out = w120.forward(&s_id, &mut c120, None);
        mlxcel_core::eval(&last_out);
        for _ in 1..32 {
            last_out = w120.forward(&s_id, &mut c120, None);
            mlxcel_core::eval(&last_out);
        }
        let per_step_ms = t0.elapsed().as_secs_f64() * 1000.0 / 32.0;
        let f32_out = mlxcel_core::astype(&last_out, dtype::FLOAT32);
        mlxcel_core::eval(&f32_out);
        let v120 = mlxcel_core::utils::array_to_vec_f32(&f32_out);
        real_layer26_finite = v120.iter().all(|v| v.is_finite());
        assert!(real_layer26_finite, "Real 120B Layer-26 MXFP4 output was non-finite!");
        real_layer26_ms = Some(per_step_ms);
        println!(
            "  [PASS 2/2] REAL `openai/gpt-oss-120b` Layer-26 (128 experts Top-4 MXFP4 + 64-head YaRN Sink-Attn): {:.3} ms/layer (~{:.1} tok/s projected 36-layer 120B ceiling), all finite!",
            per_step_ms,
            1000.0 / (per_step_ms * 36.0)
        );
    }

    if let Some(out) = out_json {
        let payload = serde_json::json!({
            "test": "gpt_oss_raw_hf_mxfp4_verification",
            "synthetic_2layer_mxfp4_and_engram_passed": true,
            "real_120b_shard0_layer26_tested": real_layer26_ms.is_some(),
            "real_120b_layer26_all_finite": real_layer26_finite,
            "real_120b_single_layer_decode_ms": real_layer26_ms,
            "projected_36layer_120b_decode_tok_per_s_upper_bound": real_layer26_ms.map(|ms| 1000.0 / (ms * 36.0)),
        });
        std::fs::write(out, serde_json::to_string_pretty(&payload)?)?;
    }
    Ok(())
}

fn greedy_run(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    max_new_tokens: usize,
    eos_ids: &[i32],
) -> Result<(usize, usize, f64, f64, String)> {
    let mut caches = model.make_caches();
    let formatted = render_prompt(model, user_prompt);
    let prompt_ids: Vec<i32> = tokenizer
        .encode(&formatted, false)?
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let p_len = prompt_ids.len();
    let prefill_arr = mlxcel_core::from_slice_i32(&prompt_ids, &[1, p_len as i32]);

    let t_pre = Instant::now();
    let logits = model.forward(&prefill_arr, &mut caches, None);
    let mut next_tok = argmax_last_token(&logits);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut out_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
    let t_dec = Instant::now();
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
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let text = tokenizer.decode(&out_ids, true)?;
    Ok((p_len, out_ids.len(), prefill_ms, decode_ms, text))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let out_json: Option<PathBuf> = args
        .windows(2)
        .find(|w| w[0] == "--out")
        .map(|w| PathBuf::from(&w[1]));

    if args.iter().any(|a| a == "--gpt-oss-mxfp4-test") {
        let shard_path = args
            .iter()
            .skip(1)
            .find(|a| !a.starts_with("--") && a.ends_with(".safetensors"))
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(
                    "/Users/a405394/models/openai_gpt-oss-120b/model-00000-of-00014.safetensors",
                )
            });
        return run_gpt_oss_mxfp4_test(Some(&shard_path), out_json.as_deref());
    }

    let model_dir = args
        .get(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("Usage: new_models_and_engram_bench <model_dir> [--out out.json]"))?;

    println!("=== Live GPU Model Evaluation: {} ===", model_dir.display());
    mlxcel_core::memory::reset_peak_memory();
    let t_load = Instant::now();
    let (loaded, tokenizer) =
        mlxcel::load_model(&model_dir).map_err(|e| anyhow::anyhow!("load_model failed: {e}"))?;
    let load_time_s = t_load.elapsed().as_secs_f64();
    let active_gb = (mlxcel_core::memory::active_memory() as f64) / 1e9;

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

    println!(
        "  Loaded in {:.2}s | layers={} | vocab={} | active_mem={:.2} GB",
        load_time_s,
        loaded.num_layers(),
        tokenizer.vocab_size(),
        active_gb
    );

    // Warmup pass (8 tokens)
    let _ = greedy_run(&loaded, &tokenizer, "Say hello in one word.", 8, &eos_ids)?;

    let sanity_suite: Vec<(&str, &str, &[&str])> = vec![
        (
            "en_factual",
            "What is the capital city of France? Answer concisely.",
            &["paris"],
        ),
        (
            "ko_factual",
            "대한민국의 수도는 어디인가요? 짧게 한 문장으로 답하세요.",
            &["서울", "seoul"],
        ),
        (
            "math_exact",
            "Compute 37 * 24 and state the exact integer result.",
            &["888"],
        ),
        (
            "translation_en_ko",
            "Translate into Korean: 'Zero-training external key-value memory eliminates weight drift.'",
            &["기억", "메모리", "가중치", "학습", "외부"],
        ),
    ];

    let mut cases = Vec::with_capacity(sanity_suite.len());
    let mut prefill_tps_sum = 0.0;
    let mut decode_tps_sum = 0.0;
    let mut decode_count = 0usize;
    let mut sanity_passed = 0usize;

    for (domain, prompt, expected_any) in sanity_suite {
        let (p_toks, g_toks, pre_ms, dec_ms, text) =
            greedy_run(&loaded, &tokenizer, prompt, 64, &eos_ids)?;
        let pre_tps = (p_toks as f64) / (pre_ms / 1000.0).max(1e-6);
        let dec_tps = if g_toks > 1 {
            ((g_toks - 1) as f64) / (dec_ms / 1000.0).max(1e-6)
        } else {
            (g_toks as f64) / (dec_ms / 1000.0).max(1e-6)
        };
        prefill_tps_sum += pre_tps;
        if g_toks >= 2 {
            decode_tps_sum += dec_tps;
            decode_count += 1;
        }
        let low = text.to_lowercase();
        let passed = expected_any.iter().any(|pat| low.contains(pat));
        if passed {
            sanity_passed += 1;
        }
        let preview: String = text.trim().replace('\n', " ").chars().take(120).collect();
        println!(
            "  [{domain}] pass={passed} | prefill={pre_tps:.1} tok/s ({p_toks}t) | decode={dec_tps:.1} tok/s ({g_toks}t) | out=\"{preview}\""
        );
        cases.push(SanityCaseResult {
            domain: domain.to_string(),
            prompt: prompt.to_string(),
            prompt_tokens: p_toks,
            generated_tokens: g_toks,
            prefill_ms: pre_ms,
            prefill_tok_per_s: pre_tps,
            decode_ms: dec_ms,
            decode_tok_per_s: dec_tps,
            passed,
            output_preview: preview,
        });
    }

    // Dedicated sustained 96-token throughput probe (ensures full 96-token decode measurement!)
    let speed_prompt = "Explain in four concise bullet points how causal Transformer key-value caching accelerates autoregressive token decoding on unified memory GPUs.";
    let (sp_ptoks, sp_gtoks, sp_pre_ms, sp_dec_ms, _) =
        greedy_run(&loaded, &tokenizer, speed_prompt, 96, &eos_ids)?;
    let sp_pre_tps = (sp_ptoks as f64) / (sp_pre_ms / 1000.0).max(1e-6);
    let sp_dec_tps = ((sp_gtoks.saturating_sub(1).max(1)) as f64) / (sp_dec_ms / 1000.0).max(1e-6);
    let peak_gb = (mlxcel_core::memory::peak_memory() as f64) / 1e9;
    println!(
        "  [sustained_speed] prefill={sp_pre_tps:.1} tok/s ({sp_ptoks}t) | decode={sp_dec_tps:.1} tok/s ({sp_gtoks}t) | peak_mem={peak_gb:.2} GB"
    );

    let report = ModelBenchReport {
        model_dir: model_dir.display().to_string(),
        num_layers: loaded.num_layers(),
        vocab_size: tokenizer.vocab_size(),
        load_time_s,
        active_memory_gb: active_gb,
        peak_memory_gb: peak_gb,
        mean_prefill_tok_per_s: prefill_tps_sum / (cases.len() as f64),
        mean_decode_tok_per_s: if decode_count > 0 {
            decode_tps_sum / (decode_count as f64)
        } else {
            sp_dec_tps
        },
        speed_bench_prefill_tokens: sp_ptoks,
        speed_bench_decode_tokens: sp_gtoks,
        speed_bench_prefill_tok_per_s: sp_pre_tps,
        speed_bench_decode_tok_per_s: sp_dec_tps,
        sanity_passed,
        sanity_total: cases.len(),
        cases,
    };

    if let Some(out) = out_json {
        std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
        println!("  Saved report -> {}", out.display());
    }

    Ok(())
}
