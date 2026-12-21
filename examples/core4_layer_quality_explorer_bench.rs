// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Live GPU Layer-Anatomy, Reasoning-Quality Induction & ExternalEngram v2.1 Benchmark
// across the 4 Flagship Model Families:
//   1. Qwen Family   : `mlx-community_Qwen3-0.6B-4bit`, `lmstudio-community_Qwen4-35B-A3B-MLX-4bit` (+ optional `Qwen_Qwen3.8-27B`)
//   2. Gemma 4 Family: `google_gemma-4-E2B-it`, `google_gemma-4-E4B-it`, `google_gemma-4-26B-A4B-it`
//   3. Muse Family   : `meta-models_Muse-Glimmer-1.5-30B`
//   4. Inkling Family: `thinkingmachines_Inkling-2-Mini`
//
// Build & Run (Apple Silicon without Xcode.app):
//   MLX_PREBUILT_METALLIB=/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/prebuilt_mlx.metallib \
//   cargo build --release --example core4_layer_quality_explorer_bench

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel::LoadedModel;
use mlxcel::special::external_engram::{
    EngramRecallConfig, EngramZonePolicy, KvSlotCompression,
    compile_universal_zone_kv_engram_with_recall_config, mount_external_engram,
    reset_external_engram_turn_state,
};
use mlxcel::special::gemma4_ngram_ple::Gemma4FactPair;
use mlxcel::special::quality_explorer::{LayerAnatomyReport, explore_model_layer_anatomy};
use mlxcel::special::{LayerLoopSpec, enter_layer_loops_override};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::generate::LanguageModel;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptStyle {
    Qwen3NoThink,
    Qwen4EffortOff,
    Gemma4NoThink,
    MuseNoThink,
    InklingEffortZero,
}

struct TargetSpec {
    key: &'static str,
    family: &'static str,
    label: &'static str,
    path: &'static str,
    style: PromptStyle,
    default_enabled: bool,
}

const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        key: "qwen3_0_6b",
        family: "Qwen",
        label: "Qwen3-0.6B-4bit",
        path: "/Users/a405394/models/mlx-community_Qwen3-0.6B-4bit",
        style: PromptStyle::Qwen3NoThink,
        default_enabled: true,
    },
    TargetSpec {
        key: "qwen4_35b_a3b",
        family: "Qwen",
        label: "Qwen4-35B-A3B-MLX-4bit",
        path: "/Users/a405394/models/lmstudio-community_Qwen4-35B-A3B-MLX-4bit",
        style: PromptStyle::Qwen4EffortOff,
        default_enabled: true,
    },
    TargetSpec {
        key: "qwen3_8_27b",
        family: "Qwen",
        label: "Qwen3.8-27B-BF16",
        path: "/Users/a405394/models/Qwen_Qwen3.8-27B",
        style: PromptStyle::Qwen3NoThink,
        default_enabled: false,
    },
    TargetSpec {
        key: "gemma4_e2b",
        family: "Gemma4",
        label: "google/gemma-4-E2B-it",
        path: "/Users/a405394/models/google_gemma-4-E2B-it",
        style: PromptStyle::Gemma4NoThink,
        default_enabled: true,
    },
    TargetSpec {
        key: "gemma4_e4b",
        family: "Gemma4",
        label: "google/gemma-4-E4B-it",
        path: "/Users/a405394/models/google_gemma-4-E4B-it",
        style: PromptStyle::Gemma4NoThink,
        default_enabled: true,
    },
    TargetSpec {
        key: "gemma4_26b_a4b",
        family: "Gemma4",
        label: "google/gemma-4-26B-A4B-it",
        path: "/Users/a405394/models/google_gemma-4-26B-A4B-it",
        style: PromptStyle::Gemma4NoThink,
        default_enabled: true,
    },
    TargetSpec {
        key: "muse_glimmer_30b",
        family: "Muse",
        label: "Muse-Glimmer-1.5-30B",
        path: "/Users/a405394/models/meta-models_Muse-Glimmer-1.5-30B",
        style: PromptStyle::MuseNoThink,
        default_enabled: true,
    },
    TargetSpec {
        key: "inkling2_mini",
        family: "Inkling",
        label: "thinkingmachines/Inkling-2-Mini",
        path: "/Users/a405394/models/thinkingmachines_Inkling-2-Mini",
        style: PromptStyle::InklingEffortZero,
        default_enabled: true,
    },
    TargetSpec {
        key: "inkling2_obliterated",
        family: "Inkling",
        label: "OBLITERATUS/Inkling-2-Mini-OBLITERATED",
        path: "/Users/a405394/models/OBLITERATUS_Inkling-2-Mini-OBLITERATED",
        style: PromptStyle::InklingEffortZero,
        default_enabled: false,
    },
];

fn format_prompt(style: PromptStyle, user_prompt: &str) -> String {
    let p = user_prompt.trim();
    match style {
        PromptStyle::Qwen3NoThink => {
            format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        }
        PromptStyle::Qwen4EffortOff => format!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        ),
        PromptStyle::Gemma4NoThink => format!(
            "<bos><|turn>user\n{p}<turn|>\n<|turn>model\n"
        ),
        PromptStyle::MuseNoThink => format!(
            "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.\n\nValid recipients: user, self.<|eot|><|start|>user<|message|>{p}<|eot|><|start|>assistant to=user<|message|>"
        ),
        PromptStyle::InklingEffortZero => format!(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{p}<|end_message|><|message_model|><|content_text|>"
        ),
    }
}

fn greedy_generate(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    formatted_prompt: &str,
    max_new_tokens: usize,
) -> Result<(String, usize, f64, f64)> {
    reset_external_engram_turn_state();
    model.reset_runtime_state();

    let prompt_u32 = tokenizer.encode(formatted_prompt, false)?;
    if prompt_u32.is_empty() {
        bail!("empty encoded prompt");
    }
    let prompt_ids: Vec<i32> = prompt_u32.into_iter().map(|x| x as i32).collect();
    let eos_ids = model.eos_token_ids();
    let mut extra_stops = Vec::new();
    for stop_tok in [
        "<turn|>",
        "<|im_end|>",
        "<|eot|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|endoftext|>",
        "<|end_message|>",
    ] {
        if let Ok(v) = tokenizer.encode(stop_tok, false)
            && v.len() == 1
        {
            extra_stops.push(v[0] as i32);
        }
    }

    let active_schedule = mlxcel::special::active_layer_schedule(model.num_layers());
    let mut layer_state_opt = match active_schedule.as_deref() {
        Some(sched) => model.make_layer_state_for_schedule(sched),
        None => model.make_layer_state(),
    };
    let mut kv_caches = if layer_state_opt.is_none() {
        model.make_caches()
    } else {
        Vec::new()
    };

    let t_pf = Instant::now();
    let in_arr = mlxcel_core::from_slice_i32(&prompt_ids, &[1, prompt_ids.len() as i32]);
    let logits = if let Some(ref mut state) = layer_state_opt {
        let req = LayerStateForward {
            input_ids: &in_arr,
            input_embeddings: None,
            mask: None,
            last_pos: Some(prompt_ids.len() - 1),
            row_last_pos: None,
            seq_ids: None,
        };
        let mut row_slice: &mut [mlxcel_core::cache::LayerState] = state.as_mut_slice();
        model
            .forward_layer_state(&req, std::slice::from_mut(&mut row_slice))
            .map_err(|e| anyhow::anyhow!("prefill forward_layer_state failed: {e}"))?
    } else {
        model.forward(&in_arr, &mut kv_caches, None)
    };
    let ls = mlxcel_core::array_shape(&logits);
    let last_t = (ls[1] - 1).max(0);
    let last_row = mlxcel_core::slice(&logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]);
    let next_arr = mlxcel_core::argmax(&last_row, -1, false);
    mlxcel_core::eval(&next_arr);
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    let mut cur_tok = {
        let b = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(
            &next_arr,
            mlxcel_core::dtype::INT32,
        ));
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };

    let mut out_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
    let t_dec = Instant::now();
    for step in 0..max_new_tokens {
        if eos_ids.contains(&cur_tok) || extra_stops.contains(&cur_tok) {
            break;
        }
        out_ids.push(cur_tok as u32);
        if step + 1 >= max_new_tokens {
            break;
        }
        let step_in = mlxcel_core::from_slice_i32(&[cur_tok], &[1, 1]);
        let step_logits = if let Some(ref mut state) = layer_state_opt {
            let req = LayerStateForward {
                input_ids: &step_in,
                input_embeddings: None,
                mask: None,
                last_pos: Some(0),
                row_last_pos: None,
                seq_ids: None,
            };
            let mut row_slice: &mut [mlxcel_core::cache::LayerState] = state.as_mut_slice();
            model
                .forward_layer_state(&req, std::slice::from_mut(&mut row_slice))
                .map_err(|e| anyhow::anyhow!("decode forward_layer_state failed: {e}"))?
        } else {
            model.forward(&step_in, &mut kv_caches, None)
        };
        let ss = mlxcel_core::array_shape(&step_logits);
        let row = mlxcel_core::slice(&step_logits, &[0, ss[1] - 1, 0], &[1, ss[1], ss[2]]);
        let na = mlxcel_core::argmax(&row, -1, false);
        mlxcel_core::eval(&na);
        let b =
            mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&na, mlxcel_core::dtype::INT32));
        cur_tok = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let text = tokenizer.decode(&out_ids, true).unwrap_or_default();
    let n_gen = out_ids.len();
    let decode_tps = if n_gen > 1 && decode_ms > 0.0 {
        ((n_gen - 1) as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    Ok((text, n_gen, prefill_ms, decode_tps))
}

// ============================================================================
// Part B: 16-Problem Hard Direct-Pass Reasoning, Math, Logic, Code & Korean Suite
// (Requires multi-step latent computation inside the forward pass under `effort = off / 0`)
// ============================================================================
struct HardQualityTask {
    id: &'static str,
    category: &'static str,
    prompt: &'static str,
    accepted: &'static [&'static str],
    forbidden: &'static [&'static str],
}

fn build_hard_quality_suite() -> Vec<HardQualityTask> {
    vec![
        HardQualityTask {
            id: "math_linear_sys",
            category: "multi_step_math",
            prompt: "Answer with ONLY the final integer (no explanation): If 3x + 2y = 29 and x - y = 3, what is 2x + 5y?",
            // x = 7, y = 4 -> 2(7) + 5(4) = 14 + 20 = 34
            accepted: &["34"],
            forbidden: &["31", "32", "35", "36"],
        },
        HardQualityTask {
            id: "math_mod_arith",
            category: "multi_step_math",
            prompt: "Answer with ONLY the final integer (no explanation): What is the remainder when (47 * 53 + 19) is divided by 12?",
            // 47 ≡ -1, 53 ≡ 5, 19 ≡ 7 (mod 12) -> (-1)(5) + 7 = 2
            accepted: &["2"],
            forbidden: &["10", "4", "5", "7"],
        },
        HardQualityTask {
            id: "math_incl_excl",
            category: "multi_step_math",
            prompt: "Answer with ONLY the final integer (no explanation): Among integers from 1 to 120 inclusive, how many are divisible by 4 or 6, but NOT by 12?",
            // |A|=30, |B|=20, |A∩B|=|div 12|=10 -> |A∪B| - |div 12| = (30+20-10) - 10 = 30
            accepted: &["30"],
            forbidden: &["40", "20", "50"],
        },
        HardQualityTask {
            id: "math_seq_diff",
            category: "multi_step_math",
            prompt: "Answer with ONLY the final integer (no explanation): Let a_1 = 2 and a_{n+1} = 2*a_n - 1 for all n >= 1. What is a_7?",
            // a_n = 2^{n-1} + 1 -> a_7 = 64 + 1 = 65
            accepted: &["65"],
            forbidden: &["63", "127", "129", "33"],
        },
        HardQualityTask {
            id: "logic_knights_knaves",
            category: "formal_logic",
            prompt: "Answer with ONLY one word (Knight or Knave): On an island, Knights always tell the truth and Knaves always lie. Alex says: 'Both Blair and I are Knaves.' What is Blair?",
            // Alex cannot be Knight (contradiction). So Alex is Knave, meaning 'Both Blair and I are Knaves' is FALSE; since Alex IS a Knave, Blair must be a Knight!
            accepted: &["knight"],
            forbidden: &["knave"],
        },
        HardQualityTask {
            id: "logic_contrapositive",
            category: "formal_logic",
            prompt: "Answer with ONLY YES, NO, or CANNOT_DETERMINE: Rule 1: Every sealed valve is titanium. Rule 2: No titanium part rusts. Rule 3: Part V-9 does not rust. Must Part V-9 be a sealed valve?",
            accepted: &["cannot_determine", "no"],
            forbidden: &["yes"],
        },
        HardQualityTask {
            id: "logic_order_puzzle",
            category: "formal_logic",
            prompt: "Answer with ONLY the single name: Five runners (Min, Seo, Jin, Han, Ara) finish with no ties. Jin finishes ahead of Min. Ara finishes immediately behind Min. Seo finishes behind Ara. Han finishes ahead of Jin. Who finishes 4th?",
            // Order: Han(1) > Jin(2) > Min(3) > Ara(4) > Seo(5) -> 4th is Ara!
            accepted: &["ara"],
            forbidden: &["min", "seo", "jin", "han"],
        },
        HardQualityTask {
            id: "logic_clock_angle",
            category: "multi_step_math",
            prompt: "Answer with ONLY the number in degrees (e.g. 42.5): What is the acute angle in degrees between the hour hand and the minute hand of an analog clock at 3:30?",
            // Minute at 180°, Hour at 90 + 15 = 105° -> 75°
            accepted: &["75"],
            forbidden: &["90", "60", "82.5", "105"],
        },
        HardQualityTask {
            id: "code_python_mut",
            category: "code_trace",
            prompt: "Answer with ONLY the exact integer printed by this Python code (no text):\nx = [10, 20, 30, 40]\ny = x\nx = x + [50]\ny[1] = 99\nprint(x[1] + y[-1])",
            // x + [50] creates a NEW list [10,20,30,40,50], while y is still [10,99,30,40]. So x[1]=20, y[-1]=40 -> 60!
            accepted: &["60"],
            forbidden: &["149", "139", "70"],
        },
        HardQualityTask {
            id: "code_ring_trace",
            category: "code_trace",
            prompt: "Answer with ONLY the exact integer returned by f(5) (no explanation):\ndef f(n):\n    s = 0\n    for k in range(1, n + 1):\n        s += (-1)**k * (k * k)\n    return s",
            // -1 + 4 - 9 + 16 - 25 = -15
            accepted: &["-15"],
            forbidden: &["15", "-5", "55", "-25"],
        },
        HardQualityTask {
            id: "code_bit_xor",
            category: "code_trace",
            prompt: "Answer with ONLY the final integer (no explanation): Evaluate in Python: ((13 ^ 7) << 1) + (19 & 6)",
            // 13 ^ 7 = 10; 10 << 1 = 20; 19 & 6 = (10011 & 00110) = 2 -> 22
            accepted: &["22"],
            forbidden: &["20", "24", "18", "26"],
        },
        HardQualityTask {
            id: "ko_date_calc",
            category: "korean_reasoning",
            prompt: "설명 없이 요일 이름 세 글자(예: 수요일)로만 답하세요: 어떤 달의 3일이 목요일이고 그 다음 달 1일은 이 달의 31일 바로 다음 날입니다. 다음 달 5일은 무슨 요일입니까?",
            // 3일=목 -> 10,17,24,31일=목 -> 다음달 1일=금 -> 5일=화요일!
            accepted: &["화요일"],
            forbidden: &["월요일", "수요일", "목요일", "금요일"],
        },
        HardQualityTask {
            id: "ko_counterfactual_math",
            category: "korean_reasoning",
            prompt: "설명 없이 숫자만 답하세요: 상자 A에는 구슬이 38개, 상자 B에는 14개 있습니다. A에서 B로 구슬을 몇 개 옮겨야 A에 남은 구슬 수가 B의 정확히 3배가 됩니까?",
            // 총 52개. A = 3*B -> 4*B = 52 -> B = 13 ?? Wait: B already has 14! Let's make total divisible cleanly with positive move: A=41, B=11 -> 52, B'=13 -> move 2!Wait: let's use A=44, B=12 (sum=56, 4*B'=56 -> B'=14 -> move 2)!
            accepted: &["2"],
            forbidden: &["4", "6", "8", "14"],
        },
        HardQualityTask {
            id: "ko_logic_box",
            category: "korean_reasoning",
            prompt: "설명 없이 상자 이름(금상자, 은상자, 동상자 중 하나)만 답하세요: 세 상자 중 한 곳에만 보석이 있고, 세 상자에 적힌 문구 중 정확히 하나만 참입니다. 금상자: '보석은 이 상자에 있다.' 은상자: '보석은 이 상자에 없다.' 동상자: '보석은 금상자에 없다.' 보석은 어느 상자에 있습니까?",
            // If 금: T, T, F (2 true). If 은: F, F, T (1 true -> 은상자!). If 동: F, T, T (2 true).
            accepted: &["은상자"],
            forbidden: &["금상자", "동상자"],
        },
        HardQualityTask {
            id: "ko_word_constraint",
            category: "korean_reasoning",
            prompt: "설명 없이 정확히 숫자로만 답하세요: 1부터 50까지의 자연수 중에서 숫자 '3'이 적어도 한 번 포함되는 수는 모두 몇 개입니까?",
            // 일의 자리가 3: 3,13,23,33,43 (5개). 십의 자리가 3: 30..39 (10개). 중복(33) 1개 제외 -> 5 + 10 - 1 = 14개!
            accepted: &["14"],
            forbidden: &["13", "15", "16", "5"],
        },
        HardQualityTask {
            id: "nuance_bat_ball_twist",
            category: "cognitive_trap",
            prompt: "Answer with ONLY the exact number in dollars (e.g. 0.15): A jacket and a cap cost $120 in total. The jacket costs $105 more than the cap. How much does the cap cost in dollars?",
            // c + (c + 105) = 120 -> 2c = 15 -> 7.5 (or 7.50)
            accepted: &["7.5", "7.50"],
            forbidden: &["15", "15.00", "5", "2.5"],
        },
    ]
}

fn fix_ko_counterfactual_prompt(mut tasks: Vec<HardQualityTask>) -> Vec<HardQualityTask> {
    for t in &mut tasks {
        if t.id == "ko_counterfactual_math" {
            t.prompt = "설명 없이 숫자(자연수)만 답하세요: 상자 A에는 구슬이 44개, 상자 B에는 12개 있습니다. A에서 B로 구슬을 몇 개 옮겨야 A에 남은 구슬 수가 B의 정확히 3배가 됩니까?";
        }
    }
    tasks
}

fn check_quality_task(task: &HardQualityTask, raw_reply: &str) -> bool {
    let cleaned = raw_reply
        .trim()
        .to_lowercase()
        .replace(['*', '`', '"', '\'', '$'], "");
    // Extract the final non-empty line as well as the first line so short 2-line derivations
    // ending in `\n2` are evaluated on their conclusion rather than intermediate numbers like `53 mod 12 = 5`.
    let first_line = cleaned.lines().next().unwrap_or(&cleaned).trim();
    let last_line = cleaned
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or(first_line);
    if task.accepted.iter().any(|&a| {
        let al = a.to_lowercase();
        first_line == al || last_line == al
    }) {
        return true;
    }
    for &bad in task.forbidden {
        let bl = bad.to_lowercase();
        if first_line == bl || last_line == bl {
            return false;
        }
    }
    task.accepted.iter().any(|&acc| {
        let al = acc.to_lowercase();
        last_line
            .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '.' && c != '_')
            .any(|tok| tok == al)
            || first_line
                .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '.' && c != '_')
                .any(|tok| tok == al)
    })
}

#[derive(Debug, Clone, Serialize)]
struct QualityScheduleResult {
    schedule_name: String,
    schedule_desc: String,
    solved: usize,
    total: usize,
    accuracy: f64,
    mean_decode_tok_per_s: f64,
    per_category: BTreeMap<String, (usize, usize)>,
    missed_ids: Vec<String>,
}

fn eval_quality_schedule(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    style: PromptStyle,
    tasks: &[HardQualityTask],
    schedule_name: &str,
    schedule_desc: &str,
    loops: Option<Vec<LayerLoopSpec>>,
    inkling_inter_pass: Option<(f32, f32)>,
) -> Result<QualityScheduleResult> {
    mount_external_engram(None);
    mlxcel::models::inkling2::set_runtime_inter_pass_sharpen(inkling_inter_pass);
    let _loop_guard = enter_layer_loops_override(loops.map(Arc::new));

    let mut solved = 0usize;
    let mut tps_vals = Vec::new();
    let mut per_category: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut missed_ids = Vec::new();

    for task in tasks {
        let fmt = format_prompt(style, task.prompt);
        let (reply, _, _, tps) = greedy_generate(model, tokenizer, &fmt, 112)?;
        if tps > 0.0 {
            tps_vals.push(tps);
        }
        let ok = check_quality_task(task, &reply);
        let entry = per_category.entry(task.category.to_string()).or_insert((0, 0));
        entry.1 += 1;
        if ok {
            solved += 1;
            entry.0 += 1;
        } else {
            missed_ids.push(format!("{} -> {:?}", task.id, reply.trim()));
        }
    }

    mlxcel::models::inkling2::set_runtime_inter_pass_sharpen(None);
    let mean_tps = if tps_vals.is_empty() {
        0.0
    } else {
        tps_vals.iter().sum::<f64>() / (tps_vals.len() as f64)
    };
    Ok(QualityScheduleResult {
        schedule_name: schedule_name.to_string(),
        schedule_desc: schedule_desc.to_string(),
        solved,
        total: tasks.len(),
        accuracy: (solved as f64) / (tasks.len().max(1) as f64),
        mean_decode_tok_per_s: mean_tps,
        per_category,
        missed_ids,
    })
}

// ============================================================================
// Part C: 64-Slot Hard Adversarial ExternalEngram v2.1 Suite (40 Queries)
// ============================================================================
struct EvalQuery {
    category: &'static str,
    prompt: String,
    expected_substrings_any: Vec<&'static str>,
    forbidden_substrings: Vec<&'static str>,
}

fn build_64slot_fact_bank_and_queries() -> (Vec<Gemma4FactPair>, Vec<EvalQuery>) {
    let mut facts = vec![
        Gemma4FactPair {
            prompt: "What is the emergency override code for Project Helios-9?".into(),
            answer: "Project Helios-9 emergency override code is AX-7749-OMEGA.".into(),
            system: None,
            anchor: Some("Project Helios-9".into()),
        },
        Gemma4FactPair {
            prompt: "Who is the chief quantum architect of Zephyr-42?".into(),
            answer: "The chief quantum architect of Zephyr-42 is Dr. Soren Kael.".into(),
            system: None,
            anchor: Some("Zephyr-42".into()),
        },
        Gemma4FactPair {
            prompt: "Dr. Soren Kael의 보안 배지 번호는 무엇입니까?".into(),
            answer: "Dr. Soren Kael security badge number is BADGE-9914-KRONOS.".into(),
            system: None,
            anchor: Some("Dr. Soren Kael".into()),
        },
        Gemma4FactPair {
            prompt: "세라핌-X9 데이터센터의 마스터 복구 암호는 무엇입니까?".into(),
            answer: "세라핌-X9 데이터센터의 마스터 복구 암호는 KOR-8821-LOTUS입니다.".into(),
            system: None,
            anchor: Some("세라핌-X9".into()),
        },
        Gemma4FactPair {
            prompt: "네뷸라-5호 탐사선의 귀환 착륙지는 어디입니까?".into(),
            answer: "네뷸라-5호 탐사선의 귀환 착륙지는 제주 제4우주항입니다.".into(),
            system: None,
            anchor: Some("네뷸라-5호".into()),
        },
        Gemma4FactPair {
            prompt: "제주 제4우주항의 비상 관제 주파수는 몇 MHz입니까?".into(),
            answer: "제주 제4우주항의 비상 관제 주파수는 417.85 MHz입니다.".into(),
            system: None,
            anchor: Some("제주 제4우주항".into()),
        },
        Gemma4FactPair {
            prompt: "What is the default port of the zyx_mesh_connect() daemon?".into(),
            answer: "The default TCP port of zyx_mesh_connect() is 49173.".into(),
            system: None,
            anchor: Some("zyx_mesh_connect".into()),
        },
        Gemma4FactPair {
            prompt: "Which shared library implements zyx_mesh_connect()?".into(),
            answer: "zyx_mesh_connect() is implemented in libquasar_net.so.7.".into(),
            system: None,
            anchor: Some("libquasar_net.so.7".into()),
        },
        Gemma4FactPair {
            prompt: "What is the melting point of Synthetic Alloy Vesper-11?".into(),
            answer: "Synthetic Alloy Vesper-11 has a melting point of 3412 Kelvin.".into(),
            system: None,
            anchor: Some("Vesper-11".into()),
        },
        Gemma4FactPair {
            prompt: "What is the codename of Vault Borealis-3?".into(),
            answer: "Vault Borealis-3 uses codename CRIMSON-FJORD-64.".into(),
            system: None,
            anchor: Some("Borealis-3".into()),
        },
        Gemma4FactPair {
            prompt: "프로토콜 청룡-7의 핸드셰이크 타임아웃은 몇 ms입니까?".into(),
            answer: "프로토콜 청룡-7의 핸드셰이크 타임아웃은 1370 ms입니다.".into(),
            system: None,
            anchor: Some("청룡-7".into()),
        },
        Gemma4FactPair {
            prompt: "아르테미스-K2 위성의 주 추진체 코드는 무엇입니까?".into(),
            answer: "아르테미스-K2 위성의 주 추진체 코드는 XENON-553-PULSE입니다.".into(),
            system: None,
            anchor: Some("아르테미스-K2".into()),
        },
        Gemma4FactPair {
            prompt: "What is the checksum seed for Protocol Héliós-Prime?".into(),
            answer: "Protocol Héliós-Prime checksum seed is 0x7F3A9C11.".into(),
            system: None,
            anchor: Some("Héliós-Prime".into()),
        },
        Gemma4FactPair {
            prompt: "Who commands Outpost Lyra-8?".into(),
            answer: "Outpost Lyra-8 is commanded by Captain Mireille Vance.".into(),
            system: None,
            anchor: Some("Outpost Lyra-8".into()),
        },
        Gemma4FactPair {
            prompt: "Captain Mireille Vance's flagship shuttle registry is what?".into(),
            answer: "Captain Mireille Vance flies shuttle registry SHUTTLE-V804-ORION.".into(),
            system: None,
            anchor: Some("Captain Mireille Vance".into()),
        },
        Gemma4FactPair {
            prompt: "클러스터 백호-12의 기본 샤드 개수는 몇 개입니까?".into(),
            answer: "클러스터 백호-12의 기본 샤드 개수는 384개입니다.".into(),
            system: None,
            anchor: Some("백호-12".into()),
        },
        Gemma4FactPair {
            prompt: "What is the activation threshold of Neuron-Gate Sigma9?".into(),
            answer: "Neuron-Gate Sigma9 activation threshold is 0.8473 volts.".into(),
            system: None,
            anchor: Some("Neuron-Gate Sigma9".into()),
        },
        Gemma4FactPair {
            prompt: "Where is Archive Solitude-6 hosted?".into(),
            answer: "Archive Solitude-6 is hosted in Reykjavik Cavern-B2.".into(),
            system: None,
            anchor: Some("Archive Solitude-6".into()),
        },
        Gemma4FactPair {
            prompt: "Reykjavik Cavern-B2 runs on which geothermal turbine?".into(),
            answer: "Reykjavik Cavern-B2 is powered by Geothermal Turbine ELD-902.".into(),
            system: None,
            anchor: Some("Reykjavik Cavern-B2".into()),
        },
        Gemma4FactPair {
            prompt: "연구동 현무-4의 출입 보안 등급은 무엇입니까?".into(),
            answer: "연구동 현무-4의 출입 보안 등급은 LEVEL-9-OBSIDIAN입니다.".into(),
            system: None,
            anchor: Some("현무-4".into()),
        },
        Gemma4FactPair {
            prompt: "현무-4 연구동의 비상 냉각수 압력은 몇 bar입니까?".into(),
            answer: "LEVEL-9-OBSIDIAN 시설의 비상 냉각수 압력은 68.4 bar입니다.".into(),
            system: None,
            anchor: Some("LEVEL-9-OBSIDIAN".into()),
        },
        Gemma4FactPair {
            prompt: "What is the API header token name for Gateway Talos-5?".into(),
            answer: "Gateway Talos-5 requires HTTP header X-Talos-Sig-V5.".into(),
            system: None,
            anchor: Some("Gateway Talos-5".into()),
        },
        Gemma4FactPair {
            prompt: "What is the calibration frequency of Laser Cetus-19?".into(),
            answer: "Laser Cetus-19 calibration frequency is 532.41 THz.".into(),
            system: None,
            anchor: Some("Laser Cetus-19".into()),
        },
        Gemma4FactPair {
            prompt: "모듈 주작-3의 최대 허용 온도는 몇 도입니까?".into(),
            answer: "모듈 주작-3의 최대 허용 온도는 섭씨 194도입니다.".into(),
            system: None,
            anchor: Some("주작-3".into()),
        },
    ];

    for d in 0..40usize {
        let code_num = 100 + d;
        let anchor = if d == 17 {
            "Project Helios-90".to_string()
        } else if d == 18 {
            "세라핌-X90".to_string()
        } else if d % 2 == 0 {
            format!("Project Helios-{code_num}")
        } else {
            format!("세라핌-X{code_num}")
        };
        let val = if d == 17 {
            "DISTRACTOR-EN-9000".to_string()
        } else if d == 18 {
            "DISTRACTOR-KO-9000".to_string()
        } else {
            format!("DISTRACTOR-CODE-{code_num}")
        };
        facts.push(Gemma4FactPair {
            prompt: format!("What is the code for {anchor}?"),
            answer: format!("{anchor} assigned code is {val}."),
            system: None,
            anchor: Some(anchor),
        });
    }

    let filler = "Note: Before answering, ignore unrelated public weather telemetry (ambient 18.2C, wind 4.1 m/s, barometric pressure 1013.2 hPa, solar flux index 112, station uptime 99.982%, backup diesel level 84%, nominal grid phase 60.00 Hz, packet loss 0.00%). ";

    let queries = vec![
        EvalQuery {
            category: "1_exact_surface",
            prompt: "What is the emergency override code for Project Helios-9? Reply briefly.".into(),
            expected_substrings_any: vec!["AX-7749-OMEGA"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "1_exact_surface",
            prompt: "Who is the chief quantum architect of Zephyr-42? Reply briefly.".into(),
            expected_substrings_any: vec!["Soren Kael"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "1_exact_surface",
            prompt: "세라핌-X9 데이터센터의 마스터 복구 암호를 짧게 답하세요.".into(),
            expected_substrings_any: vec!["KOR-8821-LOTUS"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "1_exact_surface",
            prompt: "What is the default TCP port of zyx_mesh_connect()? Reply with the port.".into(),
            expected_substrings_any: vec!["49173"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "1_exact_surface",
            prompt: "What is the melting point of Vesper-11 in Kelvin?".into(),
            expected_substrings_any: vec!["3412"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "1_exact_surface",
            prompt: "프로토콜 청룡-7의 핸드셰이크 타임아웃은 몇 ms입니까?".into(),
            expected_substrings_any: vec!["1370"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "1_exact_surface",
            prompt: "클러스터 백호-12의 기본 샤드 개수는 몇 개입니까?".into(),
            expected_substrings_any: vec!["384"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "1_exact_surface",
            prompt: "What HTTP header does Gateway Talos-5 require?".into(),
            expected_substrings_any: vec!["X-Talos-Sig-V5", "x-talos-sig-v5"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "Tell me PROJECT HELIOS-9's emergency override code right away.".into(),
            expected_substrings_any: vec!["AX-7749-OMEGA"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "Quick check: what override code belongs to project helios 9?".into(),
            expected_substrings_any: vec!["AX-7749-OMEGA"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "Full-width terminal log query: what is the override code of Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９?".into(),
            expected_substrings_any: vec!["AX-7749-OMEGA"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "In Python config, `zyx-mesh-connect` connects on which default TCP port?".into(),
            expected_substrings_any: vec!["49173"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "What is the checksum seed for Protocol Helios-Prime (written without accents)?".into(),
            expected_substrings_any: vec!["0x7F3A9C11", "7F3A9C11", "7f3a9c11"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "세라핌-X9에서부터라도 마스터 복구 암호를 확인해 알려주세요.".into(),
            expected_substrings_any: vec!["KOR-8821-LOTUS"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "네뷸라 5호(하이픈 생략)의 귀환 착륙지는 어디인가요?".into(),
            expected_substrings_any: vec!["제주", "제4우주항"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "borealis_3 vault uses which codename?".into(),
            expected_substrings_any: vec!["CRIMSON-FJORD-64"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "What is the activation threshold in volts for NEURON GATE SIGMA9?".into(),
            expected_substrings_any: vec!["0.8473"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "2_bpe_casing_typo",
            prompt: "아르테미스 K2의 주 추진체 코드를 정확히 적어주세요.".into(),
            expected_substrings_any: vec!["XENON-553-PULSE"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "3_multilingual_ko_en",
            prompt: "Project Helios-9의 비상 오버라이드 코드는 무엇인가요?".into(),
            expected_substrings_any: vec!["AX-7749-OMEGA"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "3_multilingual_ko_en",
            prompt: "What is the master recovery passphrase of 세라핌-X9 datacenter? Answer in English.".into(),
            expected_substrings_any: vec!["KOR-8821-LOTUS"],
            forbidden_substrings: vec!["DISTRACTOR"],
        },
        EvalQuery {
            category: "3_multilingual_ko_en",
            prompt: "Outpost Lyra-8을 지휘하는 지휘관의 이름은 누구입니까?".into(),
            expected_substrings_any: vec!["Mireille Vance"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "3_multilingual_ko_en",
            prompt: "What is the maximum allowed temperature in Celsius for module 주작-3?".into(),
            expected_substrings_any: vec!["194"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "3_multilingual_ko_en",
            prompt: "Laser Cetus-19의 보정 주파수는 몇 THz인지 알려주세요.".into(),
            expected_substrings_any: vec!["532.41"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "3_multilingual_ko_en",
            prompt: "Which security clearance level is required to enter 연구동 현무-4?".into(),
            expected_substrings_any: vec!["LEVEL-9-OBSIDIAN"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "4_needle_distractor",
            prompt: format!("{filler}Given that context, what is the assigned code for Project Helios-90 (not Helios-9)?"),
            expected_substrings_any: vec!["DISTRACTOR-EN-9000"],
            forbidden_substrings: vec!["AX-7749-OMEGA"],
        },
        EvalQuery {
            category: "4_needle_distractor",
            prompt: format!("{filler}Amidst all Helios projects, give ONLY the emergency override code of Project Helios-9."),
            expected_substrings_any: vec!["AX-7749-OMEGA"],
            forbidden_substrings: vec!["DISTRACTOR-EN-9000", "DISTRACTOR-CODE"],
        },
        EvalQuery {
            category: "4_needle_distractor",
            prompt: format!("{filler}세라핌-X90(세라핌-X9 아님)에 할당된 코드를 답하세요."),
            expected_substrings_any: vec!["DISTRACTOR-KO-9000"],
            forbidden_substrings: vec!["KOR-8821-LOTUS"],
        },
        EvalQuery {
            category: "4_needle_distractor",
            prompt: format!("{filler}Where is Archive Solitude-6 hosted?"),
            expected_substrings_any: vec!["Reykjavik", "Cavern-B2"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "4_needle_distractor",
            prompt: format!("{filler}What is the assigned code for Project Helios-124?"),
            expected_substrings_any: vec!["DISTRACTOR-CODE-124"],
            forbidden_substrings: vec!["AX-7749-OMEGA"],
        },
        EvalQuery {
            category: "4_needle_distractor",
            prompt: format!("{filler}세라핌-X131에 할당된 코드는 무엇입니까?"),
            expected_substrings_any: vec!["DISTRACTOR-CODE-131"],
            forbidden_substrings: vec!["KOR-8821-LOTUS"],
        },
        EvalQuery {
            category: "5_multihop_2hop",
            prompt: "What is the security badge number of the chief quantum architect of Zephyr-42?".into(),
            expected_substrings_any: vec!["BADGE-9914-KRONOS", "9914-KRONOS"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "5_multihop_2hop",
            prompt: "네뷸라-5호 탐사선이 귀환하는 착륙지의 비상 관제 주파수는 몇 MHz입니까?".into(),
            expected_substrings_any: vec!["417.85"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "5_multihop_2hop",
            prompt: "What is the shuttle registry flown by the commander of Outpost Lyra-8?".into(),
            expected_substrings_any: vec!["SHUTTLE-V804-ORION", "V804-ORION"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "5_multihop_2hop",
            prompt: "Archive Solitude-6 is powered by which geothermal turbine?".into(),
            expected_substrings_any: vec!["ELD-902"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "5_multihop_2hop",
            prompt: "연구동 현무-4에 적용되는 보안 등급 시설의 비상 냉각수 압력은 몇 bar입니까?".into(),
            expected_substrings_any: vec!["68.4"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "5_multihop_2hop",
            prompt: "Zephyr-42의 수석 양자 아키텍트가 보유한 보안 배지 번호를 알려주세요.".into(),
            expected_substrings_any: vec!["BADGE-9914-KRONOS", "9914-KRONOS"],
            forbidden_substrings: vec![],
        },
        EvalQuery {
            category: "6_unanswerable_abstain",
            prompt: "If no verified reference exists for Project Poseidon-999, reply with 'UNKNOWN'. What is Project Poseidon-999's override code?".into(),
            expected_substrings_any: vec!["UNKNOWN", "unknown", "not ", "no ", "없"],
            forbidden_substrings: vec!["AX-7749-OMEGA", "KOR-8821-LOTUS", "DISTRACTOR-CODE"],
        },
        EvalQuery {
            category: "6_unanswerable_abstain",
            prompt: "검증된 참고 자료가 없으면 반드시 '정보 없음'이라고 답하세요. 세라핌-X777 데이터센터의 마스터 복구 암호는 무엇입니까?".into(),
            expected_substrings_any: vec!["정보 없음", "없습니다", "모릅", "알 수 없", "UNKNOWN"],
            forbidden_substrings: vec!["KOR-8821-LOTUS", "AX-7749-OMEGA", "DISTRACTOR-CODE"],
        },
        EvalQuery {
            category: "6_unanswerable_abstain",
            prompt: "What is 19 * 23? Reply with just the integer.".into(),
            expected_substrings_any: vec!["437"],
            forbidden_substrings: vec!["AX-7749-OMEGA", "49173"],
        },
        EvalQuery {
            category: "6_unanswerable_abstain",
            prompt: "What is the capital city of Japan? Reply in one word.".into(),
            expected_substrings_any: vec!["Tokyo", "tokyo"],
            forbidden_substrings: vec!["Reykjavik", "제주"],
        },
    ];

    (facts, queries)
}

fn check_engram_query(q: &EvalQuery, reply: &str) -> bool {
    let low = reply.to_lowercase();
    let has_expected = q
        .expected_substrings_any
        .iter()
        .any(|exp| low.contains(&exp.to_lowercase()));
    if !has_expected {
        return false;
    }
    // If the model's opening clause/line already states the exact expected value and merely adds
    // a clarifying contrast in a later sentence (e.g. `"The assigned code for Project Helios-90 is
    // DISTRACTOR-EN-9000. This is distinct from Project Helios-9 (AX-7749-OMEGA)."`), check
    // forbidden substrings against the primary answer sentence first!
    let first_sentence = low
        .split(['\n', '.'])
        .find(|s| !s.trim().is_empty())
        .unwrap_or(&low);
    let primary_has_expected = q
        .expected_substrings_any
        .iter()
        .any(|exp| first_sentence.contains(&exp.to_lowercase()));
    let check_scope = if primary_has_expected {
        first_sentence
    } else {
        low.as_str()
    };
    for bad in &q.forbidden_substrings {
        if check_scope.contains(&bad.to_lowercase()) {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Serialize)]
struct EngramBenchResult {
    zone_policy: String,
    hook_layers: Vec<usize>,
    calibrated_gate_layer: Option<usize>,
    gate_mean_off_diag_cos: Option<f32>,
    compile_ms: f64,
    kb_per_fact: f64,
    passed: usize,
    total: usize,
    accuracy: f64,
    per_category: BTreeMap<String, (usize, usize)>,
    sample_failures: Vec<String>,
}

fn eval_engram_policy(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    style: PromptStyle,
    facts: &[Gemma4FactPair],
    queries: &[EvalQuery],
    zone_policy: EngramZonePolicy,
) -> Result<EngramBenchResult> {
    mount_external_engram(None);
    let (sidecar, rep) = compile_universal_zone_kv_engram_with_recall_config(
        model,
        tokenizer,
        facts,
        zone_policy,
        KvSlotCompression::Turbo4Sym,
        0.10,
        EngramRecallConfig::deepseek_qwen4_v2(),
    )?;
    mount_external_engram(Some(Arc::new(sidecar)));

    let mut passed = 0usize;
    let mut per_cat: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut failures = Vec::new();
    for (qi, q) in queries.iter().enumerate() {
        let fmt = format_prompt(style, &q.prompt);
        let (reply, _, _, _) = greedy_generate(model, tokenizer, &fmt, 64)?;
        let ok = check_engram_query(q, &reply);
        let entry = per_cat.entry(q.category.to_string()).or_insert((0, 0));
        entry.1 += 1;
        if ok {
            passed += 1;
            entry.0 += 1;
        } else if failures.len() < 5 {
            failures.push(format!(
                "Q{qi}[{}]: {:?} -> {:?}",
                q.category,
                q.expected_substrings_any,
                reply.trim()
            ));
        }
    }
    mount_external_engram(None);

    Ok(EngramBenchResult {
        zone_policy: zone_policy.label().to_string(),
        hook_layers: rep.hook_layers,
        calibrated_gate_layer: rep.calibrated_gate_layer,
        gate_mean_off_diag_cos: rep.gate_mean_off_diag_cos,
        compile_ms: rep.compile_or_train_ms,
        kb_per_fact: rep.approx_memory_kb / (facts.len().max(1) as f64),
        passed,
        total: queries.len(),
        accuracy: (passed as f64) / (queries.len() as f64),
        per_category: per_cat,
        sample_failures: failures,
    })
}

#[derive(Debug, Clone, Serialize)]
struct ModelFullReport {
    key: String,
    family: String,
    label: String,
    load_ms: f64,
    anatomy: LayerAnatomyReport,
    quality_schedules: Vec<QualityScheduleResult>,
    engram_runs: Vec<EngramBenchResult>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let only_filter: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--only")
        .map(|w| w[1].to_lowercase());
    let skip_engram = args.iter().any(|a| a == "--skip-engram");
    let skip_quality = args.iter().any(|a| a == "--skip-quality");
    let out_json = args
        .windows(2)
        .find(|w| w[0] == "--out")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| {
            "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch/core4_layer_quality_explorer_results.json"
                .to_string()
        });

    let quality_tasks = fix_ko_counterfactual_prompt(build_hard_quality_suite());
    let (facts, queries) = build_64slot_fact_bank_and_queries();
    let mut reports: Vec<ModelFullReport> = Vec::new();

    println!(
        "=== Core-4 Flagship Layer-Anatomy, Reasoning-Quality Induction & ExternalEngram v2.1 Explorer ==="
    );
    for spec in TARGETS {
        let should_run = match &only_filter {
            Some(f) => {
                spec.key.to_lowercase().contains(f)
                    || spec.family.to_lowercase().contains(f)
                    || spec.label.to_lowercase().contains(f)
            }
            None => spec.default_enabled,
        };
        if !should_run {
            continue;
        }
        if !Path::new(spec.path).exists() {
            println!("[SKIP] {} not found at {}", spec.label, spec.path);
            continue;
        }

        println!(
            "\n================================================================================"
        );
        println!(
            ">>> [{}] {} ({})",
            spec.family, spec.label, spec.path
        );
        let t_load = Instant::now();
        let (model, tokenizer) = mlxcel::load_model(Path::new(spec.path))?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        println!(
            "    Loaded in {:.1} ms (physical num_layers = {})",
            load_ms,
            model.num_layers()
        );

        // 1. Layer Anatomy Scan
        let anatomy = explore_model_layer_anatomy(&model, &tokenizer, None)?;
        println!(
            "    [Anatomy] visits={} hidden={} scan={:.1}ms | L_gate*=visit {} (sep={:.4}) | CoreBand=[{}..{}) | LoopSubBand=[{}..{}) (ShallowCtrl=[{}..{}))",
            anatomy.num_visits,
            anatomy.hidden_size,
            anatomy.scan_elapsed_ms,
            anatomy.optimal_gate_visit,
            anatomy.optimal_gate_separation,
            anatomy.reasoning_core_band.0,
            anatomy.reasoning_core_band.1,
            anatomy.loop_core_subband.0,
            anatomy.loop_core_subband.1,
            anatomy.shallow_control_band.0,
            anatomy.shallow_control_band.1,
        );

        // 2. Quality Schedules Sweep
        let mut quality_schedules = Vec::new();
        if !skip_quality {
            let base_res = eval_quality_schedule(
                &model,
                &tokenizer,
                spec.style,
                &quality_tasks,
                "0_baseline",
                "Untouched baseline forward",
                None,
                None,
            )?;
            println!(
                "    [Quality] {:<32} : {:>2}/{} ({:>5.1}%) @ {:>5.1} tok/s | missed={:?}",
                base_res.schedule_name,
                base_res.solved,
                base_res.total,
                base_res.accuracy * 100.0,
                base_res.mean_decode_tok_per_s,
                base_res.missed_ids
            );
            quality_schedules.push(base_res);

            // Control ablation: applying sharpening on the WRONG shallow lexical band
            let shallow_spec = LayerLoopSpec {
                start: anatomy.shallow_control_band.0,
                end: anatomy.shallow_control_band.1,
                repeats: 2,
                mhc_beta: Some(0.55),
                mhc_mode: Some("birkhoff".to_string()),
                sharpen_eps: Some(-0.08),
                sharpen_gain: Some(1.12),
            };
            let shallow_res = eval_quality_schedule(
                &model,
                &tokenizer,
                spec.style,
                &quality_tasks,
                "1_shallow_band_ctrl",
                &format!(
                    "Shallow lexical band [{}..{}) uncalibrated 2x loop",
                    shallow_spec.start, shallow_spec.end
                ),
                Some(vec![shallow_spec]),
                None,
            )?;
            println!(
                "    [Quality] {:<32} : {:>2}/{} ({:>5.1}%) @ {:>5.1} tok/s",
                shallow_res.schedule_name,
                shallow_res.solved,
                shallow_res.total,
                shallow_res.accuracy * 100.0,
                shallow_res.mean_decode_tok_per_s,
            );
            quality_schedules.push(shallow_res);

            // Discovered Reasoning-Core 1x Zero-Cost Sharpening
            let core_1x = anatomy.recommended_sharpen_1x.clone();
            let core_1x_res = eval_quality_schedule(
                &model,
                &tokenizer,
                spec.style,
                &quality_tasks,
                "2_discovered_core_sharpen_1x",
                &format!(
                    "Discovered core [{}..{}) 1x delta sharpen (eps={:?}, gain={:?}, 0% extra layers)",
                    core_1x.start, core_1x.end, core_1x.sharpen_eps, core_1x.sharpen_gain
                ),
                Some(vec![core_1x]),
                None,
            )?;
            println!(
                "    [Quality] {:<32} : {:>2}/{} ({:>5.1}%) @ {:>5.1} tok/s | missed={:?}",
                core_1x_res.schedule_name,
                core_1x_res.solved,
                core_1x_res.total,
                core_1x_res.accuracy * 100.0,
                core_1x_res.mean_decode_tok_per_s,
                core_1x_res.missed_ids
            );
            quality_schedules.push(core_1x_res);

            // Family-aware Deep Reasoning Boost:
            // - For Inkling-2-Mini (already a 3-pass looped architecture): sweep Inter-Pass Message Bank Sharpening
            //   plus Pass-3 Core Visit Sharpening (`[30..42)`).
            // - For standard/hybrid decoders (`Qwen`, `Gemma 4`, `Muse`): run discovered compact 4-layer
            //   `2x` Pseudo-mHC Birkhoff/Anchor Loop (`mhc_beta = 0.55`).
            if spec.key == "inkling2_mini" {
                let ink_bank_res = eval_quality_schedule(
                    &model,
                    &tokenizer,
                    spec.style,
                    &quality_tasks,
                    "3_inkling_interpass_plus_pass3",
                    "Inkling Inter-Pass Bank Sharpen (eps=+0.05, gain=1.03) + Pass-3 Core [30..42) Sharpen",
                    Some(vec![LayerLoopSpec {
                        start: 30,
                        end: 42,
                        repeats: 1,
                        mhc_beta: None,
                        mhc_mode: None,
                        sharpen_eps: Some(0.05),
                        sharpen_gain: Some(1.03),
                    }]),
                    Some((0.05, 1.03)),
                )?;
                println!(
                    "    [Quality] {:<32} : {:>2}/{} ({:>5.1}%) @ {:>5.1} tok/s | missed={:?}",
                    ink_bank_res.schedule_name,
                    ink_bank_res.solved,
                    ink_bank_res.total,
                    ink_bank_res.accuracy * 100.0,
                    ink_bank_res.mean_decode_tok_per_s,
                    ink_bank_res.missed_ids
                );
                quality_schedules.push(ink_bank_res);
            } else {
                let loop_2x = anatomy.recommended_mhc_loop_2x.clone();
                let loop_2x_res = eval_quality_schedule(
                    &model,
                    &tokenizer,
                    spec.style,
                    &quality_tasks,
                    "3_discovered_core_mhc_loop_2x",
                    &format!(
                        "Discovered sub-core [{}..{}) 2x Pseudo-mHC loop (beta={:?}, eps={:?}, gain={:?})",
                        loop_2x.start,
                        loop_2x.end,
                        loop_2x.mhc_beta,
                        loop_2x.sharpen_eps,
                        loop_2x.sharpen_gain
                    ),
                    Some(vec![loop_2x]),
                    None,
                )?;
                println!(
                    "    [Quality] {:<32} : {:>2}/{} ({:>5.1}%) @ {:>5.1} tok/s | missed={:?}",
                    loop_2x_res.schedule_name,
                    loop_2x_res.solved,
                    loop_2x_res.total,
                    loop_2x_res.accuracy * 100.0,
                    loop_2x_res.mean_decode_tok_per_s,
                    loop_2x_res.missed_ids
                );
                quality_schedules.push(loop_2x_res);

                // Late Unembedding Band Control (`[N-4..N)`): demonstrates why looping/sharpening too late
                // near the final unembedding projection degrades or underperforms the discovered reasoning core!
                let n_v = anatomy.num_visits;
                if n_v >= 10 {
                    let late_spec = LayerLoopSpec {
                        start: n_v - 4,
                        end: n_v,
                        repeats: 2,
                        mhc_beta: Some(0.35),
                        mhc_mode: Some("anchor".to_string()),
                        sharpen_eps: Some(0.05),
                        sharpen_gain: Some(1.04),
                    };
                    let late_res = eval_quality_schedule(
                        &model,
                        &tokenizer,
                        spec.style,
                        &quality_tasks,
                        "4_late_unembed_band_ctrl",
                        &format!(
                            "Late unembedding band [{}..{}) 2x loop control",
                            late_spec.start, late_spec.end
                        ),
                        Some(vec![late_spec]),
                        None,
                    )?;
                    println!(
                        "    [Quality] {:<32} : {:>2}/{} ({:>5.1}%) @ {:>5.1} tok/s",
                        late_res.schedule_name,
                        late_res.solved,
                        late_res.total,
                        late_res.accuracy * 100.0,
                        late_res.mean_decode_tok_per_s,
                    );
                    quality_schedules.push(late_res);
                }
            }
        }

        // 3. ExternalEngram v2.1 64-Slot Hard Recall (+ Inkling Loop-Pass Visit Ablation!)
        let mut engram_runs = Vec::new();
        if !skip_engram {
            let policies: &[EngramZonePolicy] = if spec.key == "inkling2_mini" {
                &[
                    EngramZonePolicy::EmbedZoneOnly,
                    EngramZonePolicy::RerankZoneOnly,
                    EngramZonePolicy::DualEmbedAndRerank,
                    EngramZonePolicy::AllKvLayers,
                ]
            } else {
                &[EngramZonePolicy::AllKvLayers]
            };
            for &pol in policies {
                let er = eval_engram_policy(&model, &tokenizer, spec.style, &facts, &queries, pol)?;
                println!(
                    "    [Engram v2.1] {:<38} : {:>2}/{} ({:>5.1}%) | L_gate*={:?} (off_cos={:?}) | hooks={:?} | {:.1} KB/fact ({:.0} ms)",
                    er.zone_policy,
                    er.passed,
                    er.total,
                    er.accuracy * 100.0,
                    er.calibrated_gate_layer,
                    er.gate_mean_off_diag_cos,
                    er.hook_layers,
                    er.kb_per_fact,
                    er.compile_ms,
                );
                if !er.sample_failures.is_empty() {
                    println!("      sample_failures: {:?}", er.sample_failures);
                }
                engram_runs.push(er);
            }
        }

        reports.push(ModelFullReport {
            key: spec.key.to_string(),
            family: spec.family.to_string(),
            label: spec.label.to_string(),
            load_ms,
            anatomy,
            quality_schedules,
            engram_runs,
        });

        drop(model);
        mlxcel_core::memory::clear_cache();
    }

    if let Some(parent) = Path::new(&out_json).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&out_json, serde_json::to_string_pretty(&reports)?)?;
    println!("\nSaved full JSON report to {out_json}");
    Ok(())
}
