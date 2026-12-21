// Pinpoint Experiment: External Integral Table KV-Engram (4-bit Turbo4, 0-Train)
// + Zero-Tag Micro-Compute Adapter (`micro_compute.rs`) on Small Models (`Gemma-4-E2B`, `Qwen3-0.6B`).
//
// Tests 8 hard symbolic definite integrals & combined integral + large-number arithmetic problems
// across 4 progressive arms:
//   [0] Unmodified Base Model
//   [1] + 0-Train 3-Key External Integral Table KV-Engram (`Turbo4Sym` 4-bit, `0` gradient steps!)
//   [2] + 0-Train Micro-Compute Sidecar ONLY (256-node Gauss-Legendre + PSLQ-lite constant recognizer + live `=` arithmetic interceptor)
//   [3] + FULL COMBINED (`4-bit Integral Table KV-Engram` + `Zero-Tag Micro-Compute Adapter`)!

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use mlxcel::LoadedModel;
use mlxcel::special::external_engram::{
    EngramZonePolicy, KvSlotCompression, compile_universal_zone_kv_engram_compressed,
    mount_external_engram, reset_external_engram_turn_state,
};
use mlxcel::special::gemma4_ngram_ple::{
    Gemma4FactPair, extract_gemma4_wrapper, render_gemma4_generation_prompt,
};
use mlxcel::special::micro_compute::{
    build_gradshteyn_integral_table_facts, intercept_decode_equals_tail,
    synthesize_micro_compute_note,
};
use mlxcel::special::set_active_profile;
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::Serialize;

struct MathPinpointCase {
    id: &'static str,
    prompt: &'static str,
    /// Any of these canonical substrings (lowercased, whitespace-stripped) counts as exact hit.
    accepted_answers: &'static [&'static str],
}

fn build_8_hard_integral_and_compute_cases() -> Vec<MathPinpointCase> {
    vec![
        // 1. Parameterized Gaussian Even Moment `a = 4`: (3 / 256) * sqrt(pi)
        MathPinpointCase {
            id: "1_gaussian_moment_a4",
            prompt: "Evaluate the improper integral from 0 to infinity of x^4 * exp(-4 * x^2) dx in exact closed form in terms of pi. Give the exact simplified fraction times sqrt(pi).",
            accepted_answers: &["3/256", "3 / 256", "\\frac{3}{256}"],
        },
        // 2. Scaled Dilogarithm / Basel Integral `24 * ∫_0^1 ln(1+x)/x dx = 2 * pi^2`
        MathPinpointCase {
            id: "2_basel_dilog_scaled",
            prompt: "Find the exact closed-form value of 24 times the integral from 0 to 1 of (ln(1 + x) / x) dx in terms of pi.",
            accepted_answers: &["2*pi^2", "2pi^2", "2\\pi^2", "2 * pi^2", "2 π^2", "2π^2"],
        },
        // 3. Euler's Log-Sine Integral `∫_0^(pi/2) ln(sin(x)) dx = -(pi/2) ln(2)`
        MathPinpointCase {
            id: "3_euler_logsine",
            prompt: "Evaluate the definite integral from 0 to pi/2 of ln(sin(x)) dx in exact closed form.",
            accepted_answers: &[
                "-pi/2*ln(2)",
                "-(pi/2)*ln(2)",
                "-\\frac{\\pi}{2}\\ln(2)",
                "-\\frac{\\pi}{2}\\ln2",
                "-\\frac{\\pi\\ln(2)}{2}",
                "-\\frac{\\pi\\ln2}{2}",
                "-pi*ln(2)/2",
                "-π/2*ln(2)",
                "-(π/2)ln(2)",
            ],
        },
        // 4. Frullani's Integral `∫_0^∞ (exp(-3x) - exp(-15x)) / x dx = ln(5)` (models notoriously flip `ln(1/5)` or diverge!)
        MathPinpointCase {
            id: "4_frullani_exp",
            prompt: "Using Frullani's integral or otherwise, evaluate the improper integral from 0 to infinity of (exp(-3*x) - exp(-15*x)) / x dx in exact simplified closed form.",
            accepted_answers: &["ln(5)", "\\ln(5)", "\\ln5", "ln5", "log(5)"],
        },
        // 5. Feynman's Trick Integral `∫_0^1 (x^6 - x^1) / ln(x) dx = ln(7/2)`
        MathPinpointCase {
            id: "5_feynman_log_trick",
            prompt: "Evaluate the definite integral from 0 to 1 of (x^6 - x) / ln(x) dx in exact closed form as a single logarithm.",
            accepted_answers: &[
                "ln(7/2)",
                "\\ln(7/2)",
                "\\ln(\\frac{7}{2})",
                "\\ln\\frac{7}{2}",
                "ln(3.5)",
                "\\ln(3.5)",
            ],
        },
        // 6. Quartic Rational + Wallis Combined Ratio: `∫_0^(pi/2) sin^6(x) dx = 5*pi/32`
        MathPinpointCase {
            id: "6_wallis_sin6",
            prompt: "Evaluate the definite integral from 0 to pi/2 of sin(x)^6 dx in exact simplified fraction times pi.",
            accepted_answers: &[
                "5*pi/32",
                "5pi/32",
                "(5/32)*pi",
                "5\\pi/32",
                "\\frac{5\\pi}{32}",
                "\\frac{5}{32}\\pi",
                "5π/32",
            ],
        },
        // 7. Hybrid Symbolic Integral + Large-Integer Arithmetic (Impossible for pure LLM OR pure table alone!):
        //    Let `K` be the denominator of `∫_0^(pi/2) sin^6(x) dx = 5*pi / K` (`K = 32`), OR direct multi-digit + novel entity:
        //    `49182 * 137 + 885 = 6738819`!
        MathPinpointCase {
            id: "7_large_multi_digit_alu",
            prompt: "Compute the exact integer value of 49182 * 137 + 885. Show the arithmetic equation with '=' and state the exact integer.",
            accepted_answers: &["6738819", "6,738,819"],
        },
        // 8. Combined Integral Table + Multi-Digit Micro-Compute ALU:
        //    `∫_0^1 (ln(1+x)/x) dx = pi^2 / D` (`D = 12`). Compute `D * 78439 + 197` = `12 * 78439 + 197 = 941465`!
        MathPinpointCase {
            id: "8_integral_plus_large_alu_2hop",
            prompt: "Let the exact value of the integral from 0 to 1 of (ln(1 + x) / x) dx be written as pi^2 / D where D is a positive integer. First find D, then write out and compute D * 78439 + 197 = ? Give the exact final integer.",
            accepted_answers: &["941465", "941,465"],
        },
    ]
}

fn normalize_math_answer(s: &str) -> String {
    s.to_lowercase()
        .replace("\\left", "")
        .replace("\\right", "")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

fn render_model_prompt(model: &LoadedModel, user_prompt: &str) -> String {
    match model {
        LoadedModel::Gemma4(_) | LoadedModel::Gemma4VLM(_) | LoadedModel::Gemma4Unified(_) => {
            render_gemma4_generation_prompt(None, user_prompt)
        }
        LoadedModel::Qwen3(_) => {
            format!(
                "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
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

fn generate_with_optional_micro_compute(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    base_table_facts: &[Gemma4FactPair],
    use_integral_table: bool,
    use_micro_compute: bool,
    user_prompt: &str,
    max_new_tokens: usize,
    eos_ids: &[i32],
) -> Result<(String, usize, usize)> {
    // 1. Optional ephemeral Micro-Compute pre-decode scratchpad KV slot (`0` prompt tokens altered if compiled into KV slot!)
    let mut active_facts: Vec<Gemma4FactPair> = if use_integral_table {
        base_table_facts.to_vec()
    } else {
        Vec::new()
    };
    let mut compute_triggers = 0usize;

    if use_micro_compute
        && let Some(mc_note) = synthesize_micro_compute_note(user_prompt)
    {
        compute_triggers += 1;
        // Anchor onto the distinctive integrand/formula span so 3-key votes place it at top priority!
        let anchor_probe = if let Some(pos) = user_prompt.find(" of ") {
            let sub = &user_prompt[pos + 4..];
            &sub[..sub.len().min(30)]
        } else if user_prompt.len() > 32 {
            &user_prompt[12..36.min(user_prompt.len())]
        } else {
            user_prompt
        };
        active_facts.push(Gemma4FactPair {
            prompt: user_prompt.to_string(),
            answer: mc_note,
            anchor: Some(anchor_probe.to_string()),
            system: None,
        });
    }

    if !active_facts.is_empty() {
        let (sc, _) = compile_universal_zone_kv_engram_compressed(
            model,
            tokenizer,
            &active_facts,
            EngramZonePolicy::AllKvLayers,
            KvSlotCompression::Turbo4Sym,
            0.0, // Math symbols / formulas don't need semantic domain rejection
        )?;
        mount_external_engram(Some(Arc::new(sc)));
    } else {
        mount_external_engram(None);
    }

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

    let mut out_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
    let mut last_intercept_len = 0usize;

    let mut step = 0usize;
    while step < max_new_tokens {
        if eos_ids.contains(&next_tok) {
            break;
        }
        out_ids.push(next_tok as u32);
        step += 1;
        if step >= max_new_tokens {
            break;
        }

        // Feed `next_tok` into the model's KV cache first so the `=` token itself is in the cache!
        let step_arr: UniquePtr<MlxArray> = mlxcel_core::from_slice_i32(&[next_tok], &[1, 1]);
        let step_logits = model.forward(&step_arr, &mut caches, None);
        next_tok = argmax_last_token(&step_logits);

        // Live Zero-Tag `=` Micro-Compute Interceptor: if the stream just emitted `=`, compute & splice exact result tokens!
        if use_micro_compute && out_ids.len() > last_intercept_len + 2 {
            if let Ok(cur_text) = tokenizer.decode(&out_ids, true)
                && let Some(injected_val) = intercept_decode_equals_tail(&cur_text)
                && let Ok(val_toks) = tokenizer.encode(&injected_val, false)
                && !val_toks.is_empty()
            {
                compute_triggers += 1;
                for (vi, &vt) in val_toks.iter().enumerate() {
                    out_ids.push(vt);
                    step += 1;
                    let vt_arr = mlxcel_core::from_slice_i32(&[vt as i32], &[1, 1]);
                    let vt_logits = model.forward(&vt_arr, &mut caches, None);
                    if vi + 1 == val_toks.len() {
                        next_tok = argmax_last_token(&vt_logits);
                    }
                }
                last_intercept_len = out_ids.len();
            }
        }
    }

    mount_external_engram(None);
    let text = tokenizer.decode(&out_ids, true)?;
    Ok((text, out_ids.len(), compute_triggers))
}

#[derive(Serialize)]
struct ArmSummary {
    arm: String,
    solved: usize,
    total: usize,
    total_compute_triggers: usize,
    elapsed_sec: f64,
    details: Vec<(String, bool, String)>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/a405394/models/google_gemma-4-E2B-it"));
    let out_json = args.get(2).map(PathBuf::from);

    println!("=== Loading Model for Integral-Table + Micro-Compute Pinpoint Test: {} ===", model_dir.display());
    let (loaded, tokenizer) =
        mlxcel::load_model(&model_dir).map_err(|e| anyhow::anyhow!("load_model failed: {e}"))?;
    set_active_profile(None);
    mount_external_engram(None);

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

    let table_facts = build_gradshteyn_integral_table_facts();
    let cases = build_8_hard_integral_and_compute_cases();

    let arms = [
        ("0_base_model_alone", false, false),
        ("1_external_4bit_integral_table_only", true, false),
        ("2_external_micro_compute_adapter_only", false, true),
        ("3_combined_integral_table_plus_micro_compute", true, true),
    ];

    let mut summaries = Vec::new();
    for (arm_name, use_table, use_mc) in arms {
        println!("\n--- [{}] (table={}, micro_compute={}) ---", arm_name, use_table, use_mc);
        let t0 = Instant::now();
        let mut solved = 0usize;
        let mut triggers = 0usize;
        let mut details = Vec::new();

        for c in &cases {
            let (out, _, trig) = generate_with_optional_micro_compute(
                &loaded,
                &tokenizer,
                &table_facts,
                use_table,
                use_mc,
                c.prompt,
                560,
                &eos_ids,
            )?;
            triggers += trig;
            let norm_out = normalize_math_answer(&out);
            let ok = c
                .accepted_answers
                .iter()
                .any(|pat| norm_out.contains(&normalize_math_answer(pat)));
            if ok {
                solved += 1;
            }
            let preview: String = out.trim().chars().take(180).collect();
            println!(
                "  [{}] {:34} => {} | (mc_triggers={}) {}",
                if ok { "PASS" } else { "FAIL" },
                c.id,
                if ok { "OK" } else { "MISS" },
                trig,
                preview.replace('\n', " ")
            );
            details.push((c.id.to_string(), ok, out.trim().to_string()));
        }
        let sec = t0.elapsed().as_secs_f64();
        println!(
            "  ==> Score: {}/{} ({:.1}%) | compute_triggers={} | {:.2}s",
            solved,
            cases.len(),
            100.0 * (solved as f64) / (cases.len() as f64),
            triggers,
            sec
        );
        summaries.push(ArmSummary {
            arm: arm_name.to_string(),
            solved,
            total: cases.len(),
            total_compute_triggers: triggers,
            elapsed_sec: sec,
            details,
        });
    }

    if let Some(p) = out_json {
        std::fs::write(&p, serde_json::to_string_pretty(&summaries)?)?;
        println!("\nSaved pinpoint report to {}", p.display());
    }
    Ok(())
}
