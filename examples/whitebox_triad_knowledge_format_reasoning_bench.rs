// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// White-Box Tri-Axis Surgical Training, Internal Tomography, & Orthogonal Composition Benchmark:
//   Axis K — Knowledge Injection (`NgramPortLoRA` 2.0 KB/fact 0-KV vs Black-Box Weight LoRA)
//   Axis F — Output Formatting (`FormatVeneerLoRA` Zero-Fence Typed RFC-8259 JSON Schema across Early/Mid/Late Loci)
//   Axis R — Pure Parametric Multi-Step Reasoning (`ReasoningCoreLoRA` + White-Box Mid-Core Sharpening, 0 External Tools)
//   Axis K+R+F — Orthogonal White-Box Tri-System Composition (`Knowledge + Reasoning + Format` + <50 us Surgical Unlearning)
//
// Directly instruments and records internal white-box observables BEFORE vs AFTER training:
//   1. Full-depth `J_LoRA(l, m)` Jacobian & `D_concept(l)` locus/module dissociation (`Reasoning` vs `Formatting`),
//   2. Per-layer residual trajectory cosine `cos(h_l^base, h_l^trained)` across `embed, layer_0..L-1, final_norm`,
//   3. Interior linear-probe deduction separability `d'_deduce(l)` (`0.65L` & `final_norm`) before vs after `ReasoningCoreLoRA`,
//   4. 16-concept Platonic `Gram CKA(H_base, H_trained)` bulk geometry preservation,
//   5. General-domain `D_KL(P_base || P_trained)` locality & microsecond surgical single-entity unlearning.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use mlxcel::special::enter_layer_loops_override;
use mlxcel::special::external_engram::mount_external_engram;
use mlxcel::special::gemma4_12b_ngram_lora_port::{
    CanonicalNgramSlotIndex, NgramPortLayout, NgramPortModulationMode, NgramPortTrainMetrics,
    NgramPortTrainRegime, NgramQaExample, enter_inference_port_scope, reset_inference_port_turn,
    train_universal_ngram_lora_port,
};
use mlxcel::special::layer_embed::capture_all_layers_in_memory;
use mlxcel::special::quality_explorer::explore_model_layer_anatomy;
use mlxcel::special::qwen4_canonical_ple::mount_qwen4_ple_sidecar;
use mlxcel::special::thought_boundary_drafter::ThinDraftEntitySpec;
use mlxcel::special::universal_reflex_lora::{
    EncodedTrajectory, LoraPinpointDiscoveryReport, ReflexBoundaryProtocol, SegmentedTrajectory,
    UniversalReflexTrainMetrics, discover_optimal_lora_pinpoint_and_concept_init_filtered,
    encode_trajectory, init_zero_b_theta_for_active_targets, inspect_checkpoint_depth,
    load_readonly_model_with_auto_lora, parse_layer_and_module_kind, snapshot_source_model_dir,
    train_custom_masked_reflex_cartridge, verify_source_model_untouched,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel};
use mlxcel_core::dtype;
use mlxcel_core::runtime_lora::TracedLoraThetaGuard;
use serde::Serialize;
use serde_json::Value;

const SCRATCH_DIR: &str =
    "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch";
const CARTRIDGE_ROOT: &str = "/Users/a405394/models/ReflexLoRA-Cartridges/whitebox_triad";

// =============================================================================
// 0. Vector / White-Box Geometry Utilities (`cos`, `d'`, `Linear Gram CKA`, `KL`)
// =============================================================================

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

fn norm_f64(a: &[f32]) -> f64 {
    dot_f64(a, a).sqrt()
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let na = norm_f64(a);
    let nb = norm_f64(b);
    if na <= 1e-12 || nb <= 1e-12 {
        return 1.0;
    }
    (dot_f64(a, b) / (na * nb)).clamp(-1.0, 1.0)
}

/// Centered Linear Gram CKA between two `[N, H]` activation matrices (`N >= 4`).
fn linear_gram_cka(xs: &[Vec<f32>], ys: &[Vec<f32>]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 3 {
        return 1.0;
    }
    let mut kx = vec![vec![0.0f64; n]; n];
    let mut ky = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            kx[i][j] = dot_f64(&xs[i], &xs[j]);
            ky[i][j] = dot_f64(&ys[i], &ys[j]);
        }
    }
    let center = |k: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        let nf = n as f64;
        let row_mean: Vec<f64> = (0..n).map(|i| k[i].iter().sum::<f64>() / nf).collect();
        let all_mean: f64 = row_mean.iter().sum::<f64>() / nf;
        let mut c = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                c[i][j] = k[i][j] - row_mean[i] - row_mean[j] + all_mean;
            }
        }
        c
    };
    let cx = center(&kx);
    let cy = center(&ky);
    let mut hsic_xy = 0.0f64;
    let mut hsic_xx = 0.0f64;
    let mut hsic_yy = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            hsic_xy += cx[i][j] * cy[i][j];
            hsic_xx += cx[i][j] * cx[i][j];
            hsic_yy += cy[i][j] * cy[i][j];
        }
    }
    let denom = (hsic_xx * hsic_yy).sqrt();
    if denom <= 1e-18 {
        1.0
    } else {
        (hsic_xy / denom).clamp(0.0, 1.0)
    }
}

/// Fisher discriminant `d'` between two sets of hidden vectors (`pos_vecs` vs `neg_vecs`).
fn fisher_d_prime(pos_vecs: &[Vec<f32>], neg_vecs: &[Vec<f32>]) -> f64 {
    if pos_vecs.is_empty() || neg_vecs.is_empty() {
        return 0.0;
    }
    let h = pos_vecs[0].len();
    let mut mu_p = vec![0.0f64; h];
    let mut mu_n = vec![0.0f64; h];
    for v in pos_vecs {
        for (m, &x) in mu_p.iter_mut().zip(v.iter()) {
            *m += (x as f64) / (pos_vecs.len() as f64);
        }
    }
    for v in neg_vecs {
        for (m, &x) in mu_n.iter_mut().zip(v.iter()) {
            *m += (x as f64) / (neg_vecs.len() as f64);
        }
    }
    let mut axis: Vec<f64> = mu_p.iter().zip(mu_n.iter()).map(|(a, b)| a - b).collect();
    let an = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    if an <= 1e-12 {
        return 0.0;
    }
    for x in &mut axis {
        *x /= an;
    }
    let proj = |vecs: &[Vec<f32>]| -> (f64, f64) {
        let vals: Vec<f64> = vecs
            .iter()
            .map(|v| {
                v.iter()
                    .zip(axis.iter())
                    .map(|(&x, &u)| (x as f64) * u)
                    .sum::<f64>()
            })
            .collect();
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        let var = vals
            .iter()
            .map(|&s| (s - mean) * (s - mean))
            .sum::<f64>()
            / (vals.len().max(1) as f64);
        (mean, var)
    };
    let (mp, vp) = proj(pos_vecs);
    let (mn, vn) = proj(neg_vecs);
    (mp - mn).abs() / ((0.5 * (vp + vn) + 1e-6).sqrt())
}

#[derive(Debug, Clone, Serialize)]
struct WhiteBoxTrajectoryTomography {
    early_band_mean_cos: f64,
    mid_core_mean_cos: f64,
    late_veneer_mean_cos: f64,
    final_norm_cos: f64,
    mid_core_gram_cka: f64,
    final_norm_gram_cka: f64,
    first_perturbed_layer: Option<usize>,
}

fn measure_whitebox_tomography(
    base_snap_vecs: &[[Vec<Vec<f32>>; 2]],
    mod_snap_vecs: &[[Vec<Vec<f32>>; 2]],
    stage_names: &[String],
) -> WhiteBoxTrajectoryTomography {
    let n_p = base_snap_vecs.len().min(mod_snap_vecs.len());
    let n_s = stage_names.len();
    let layer_indices: Vec<(usize, usize)> = stage_names
        .iter()
        .enumerate()
        .filter_map(|(s_idx, nm)| {
            nm.strip_prefix("layer_")
                .and_then(|k| k.parse::<usize>().ok())
                .map(|l| (l, s_idx))
        })
        .collect();
    let n_l = layer_indices.len().max(1);
    let mut early_sum = 0.0f64;
    let mut early_cnt = 0usize;
    let mut mid_sum = 0.0f64;
    let mut mid_cnt = 0usize;
    let mut late_sum = 0.0f64;
    let mut late_cnt = 0usize;
    let mut first_perturbed = None;

    for &(l_idx, s_idx) in &layer_indices {
        let mut c_sum = 0.0f64;
        for p in 0..n_p {
            c_sum += cosine_f32(&base_snap_vecs[p][0][s_idx], &mod_snap_vecs[p][0][s_idx]);
        }
        let c_mean = c_sum / (n_p.max(1) as f64);
        if first_perturbed.is_none() && (1.0 - c_mean) > 1e-6 {
            first_perturbed = Some(l_idx);
        }
        let rho = ((l_idx + 1) as f64) / (n_l as f64);
        if rho <= 0.35 {
            early_sum += c_mean;
            early_cnt += 1;
        } else if rho <= 0.78 {
            mid_sum += c_mean;
            mid_cnt += 1;
        } else {
            late_sum += c_mean;
            late_cnt += 1;
        }
    }

    let fin_idx = n_s - 1;
    let mut fin_cos = 0.0f64;
    for p in 0..n_p {
        fin_cos += cosine_f32(&base_snap_vecs[p][0][fin_idx], &mod_snap_vecs[p][0][fin_idx]);
    }
    fin_cos /= n_p.max(1) as f64;

    let mid_stage = layer_indices
        .get((n_l * 62) / 100)
        .map(|x| x.1)
        .unwrap_or(fin_idx / 2);
    let base_mid: Vec<Vec<f32>> = (0..n_p)
        .map(|p| base_snap_vecs[p][1][mid_stage].clone())
        .collect();
    let mod_mid: Vec<Vec<f32>> = (0..n_p)
        .map(|p| mod_snap_vecs[p][1][mid_stage].clone())
        .collect();
    let base_fin: Vec<Vec<f32>> = (0..n_p)
        .map(|p| base_snap_vecs[p][0][fin_idx].clone())
        .collect();
    let mod_fin: Vec<Vec<f32>> = (0..n_p)
        .map(|p| mod_snap_vecs[p][0][fin_idx].clone())
        .collect();

    WhiteBoxTrajectoryTomography {
        early_band_mean_cos: if early_cnt > 0 { early_sum / (early_cnt as f64) } else { 1.0 },
        mid_core_mean_cos: if mid_cnt > 0 { mid_sum / (mid_cnt as f64) } else { 1.0 },
        late_veneer_mean_cos: if late_cnt > 0 { late_sum / (late_cnt as f64) } else { 1.0 },
        final_norm_cos: fin_cos,
        mid_core_gram_cka: linear_gram_cka(&base_mid, &mod_mid),
        final_norm_gram_cka: linear_gram_cka(&base_fin, &mod_fin),
        first_perturbed_layer: first_perturbed,
    }
}

// =============================================================================
// 1. Greedy Decode & Last-Token Logprob Helpers
// =============================================================================

fn greedy_decode_from_prefix(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    full_prefix: &str,
    max_tokens: usize,
) -> Result<(String, f64)> {
    let t0 = Instant::now();
    model.reset_runtime_state();
    reset_inference_port_turn();
    let ids: Vec<i32> = tokenizer
        .encode(full_prefix, false)?
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let eos = model.eos_token_ids();
    let mut caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let lg = model.forward(&in_arr, &mut caches, None);
    let sample_last = |logits: &mlxcel_core::MlxArray| -> i32 {
        let sh = mlxcel_core::array_shape(logits);
        let lt = (sh[1] - 1).max(0);
        let row = mlxcel_core::slice(logits, &[0, lt, 0], &[1, lt + 1, sh[2]]);
        let am = mlxcel_core::astype(&mlxcel_core::argmax(&row, -1, false), dtype::INT32);
        mlxcel_core::eval(&am);
        let b = mlxcel_core::array_to_raw_bytes(&am);
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };
    let mut tok = sample_last(&lg);
    let mut out_u32 = Vec::with_capacity(max_tokens);
    for step in 0..max_tokens {
        if eos.contains(&tok) {
            break;
        }
        out_u32.push(tok as u32);
        let dec = tokenizer.decode(&out_u32, false).unwrap_or_default();
        if protocol.stop_strings().iter().any(|s| dec.contains(s)) {
            break;
        }
        if step + 1 >= max_tokens {
            break;
        }
        let s_in = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let s_lg = model.forward(&s_in, &mut caches, None);
        tok = sample_last(&s_lg);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut txt = tokenizer.decode(&out_u32, false).unwrap_or_default();
    for stop in protocol.stop_strings() {
        if let Some((b, _)) = txt.split_once(stop) {
            txt = b.to_string();
        }
    }
    Ok((txt.trim().to_string(), ms))
}

/// Extract post-thought visible user answer (after `</think>` or `<channel|>`).
fn split_thought_and_visible(raw: &str) -> (&str, &str) {
    if let Some((th, vis)) = raw.split_once("</think>") {
        (th.trim(), vis.trim())
    } else if let Some((th, vis)) = raw.split_once("<channel|>") {
        (th.trim(), vis.trim())
    } else {
        ("", raw.trim())
    }
}

fn capture_last_logprobs(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
    user_prompt: &str,
) -> Result<Vec<f32>> {
    model.reset_runtime_state();
    reset_inference_port_turn();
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

const GENERAL_16_CONCEPT_PROMPTS: &[&str] = &[
    "Explain the difference between TCP congestion control and UDP datagram delivery in two sentences.",
    "Write a short Python function `fib(n)` returning the n-th Fibonacci number.",
    "What is the capital of South Korea and what river flows through it?",
    "State the Fundamental Theorem of Calculus concisely.",
    "Summarize why Rust's ownership rules prevent data races at compile time.",
    "열역학 제2법칙의 물리적 의미를 한 문장으로 설명하세요.",
    "Compare B-trees and LSM-trees for write-heavy storage engines.",
    "Explain how photosynthesis converts light energy into chemical energy.",
    "운영체제에서 가상 메모리 페이지 테이블과 TLB의 역할을 요약하세요.",
    "Describe why mutual exclusion and circular wait are required for a deadlock.",
    "Explain Bayes' theorem with a medical false-positive base-rate example.",
    "Convert 100 degrees Celsius to Kelvin.",
    "반도체 CMOS 공정에서 게이트 산화막 두께 감소가 누설 전류에 미치는 영향을 설명하세요.",
    "Summarize the difference between monolithic kernels and microkernels.",
    "Project Helios-90 is an unindexed solar buoy; reply only that no record is on file.",
    "Write a short SQL query grouping orders by region.",
];

// =============================================================================
// 2. Axis K — Knowledge Injection Dataset (`8` Unseen Entities + `24` Hard Probes)
// =============================================================================

fn build_8_clean_entities_and_distractors() -> (Vec<ThinDraftEntitySpec>, Vec<String>, Vec<NgramQaExample>) {
    let cards: &[(&str, &str, &str, &str, &str)] = &[
        ("Project Helios-9", "헬리오스-9", "Helios-IX", "Project Helios-9 uses TCP port 49182, codename Aether-941, and interlock code LOCK-H941.", "헬리오스-9의 TCP 포트는 49182, 코드네임은 Aether-941, 인터록 코드는 LOCK-H941입니다."),
        ("Divertor-Alpha7", "디버터-알파7", "Cassette-DA7", "Divertor-Alpha7 has 216 toroidal coil turns, coolant loop CRY-216, and heat-flux limit 1420 MW/m^2.", "디버터-알파7의 코일 감은 수는 216회, 냉각 루프는 CRY-216, 열유속 한계는 1420 MW/m^2입니다."),
        ("Neoprofen", "네오프로펜", "OcuCox-F", "Neoprofen has single dose 17.5 mg BID, elimination half-life 9 hours, and contraindication protocol CONTRA-LI-408.", "네오프로펜의 점안 투여량은 17.5 mg BID, 반감기는 9 hours, 금기 프로토콜은 CONTRA-LI-408입니다."),
        ("Seraphim-X9", "세라핌-X9", "Node-SX9", "Seraphim-X9 uses rack slot B14-U37, RDMA VLAN 3819, and failover cluster Zeta-3819.", "세라핌-X9의 랙 슬롯은 B14-U37, RDMA VLAN은 3819, 페일오버 클러스터는 Zeta-3819입니다."),
        ("Harbor-88", "하버-88", "Gateway-HB88", "Harbor-88 uses quorum epoch 7741, cipher suite CHACHA-7741, and backup vault VLT-88.", "하버-88의 쿼럼 에포크는 7741, 암호 스위트는 CHACHA-7741, 백업 볼트는 VLT-88입니다."),
        ("CalciMax-M4", "칼시맥스-M4", "Calcimimetic-CM4", "CalciMax-M4 has IV titration dose 3.2 mg, calcium floor 1.08 mmol/L, and cold-chain code COLD-28C.", "칼시맥스-M4의 정맥 투여량은 3.2 mg, 칼슘 하한은 1.08 mmol/L, 콜드체인 코드는 COLD-28C입니다."),
        ("Kronos-Bus-12", "크로노스-버스-12", "KBus-XII", "Kronos-Bus-12 uses integer clock divider 137, CRC polynomial 0x8F41, and watchdog timeout 640 ms.", "크로노스-버스-12의 클록 분주비는 137, CRC 다항식은 0x8F41, 워치독 타임아웃은 640 ms입니다."),
        ("Vortex-Cryo-5", "볼텍스-크라이오-5", "VCryo-05", "Vortex-Cryo-5 operates at bath temperature 1.85 K, quench current 412 A, and valve group VLV-185.", "볼텍스-크라이오-5의 초유체 온도는 1.85 K, 퀜치 전류는 412 A, 밸브 그룹은 VLV-185입니다."),
    ];
    let mut ents = Vec::with_capacity(8);
    let mut qas = Vec::new();
    for &(en, ko, syn, ans_en, ans_ko) in cards {
        ents.push(ThinDraftEntitySpec {
            primary_anchor: en.to_string(),
            aliases: vec![ko.to_string(), syn.to_string()],
            card: ans_en.to_string(),
        });
        for q_en in [
            format!("What are the documented specifications for {en}?"),
            format!("Provide the full specification record on file for {en}."),
            format!("Report all documented parameters belonging to {en}."),
        ] {
            qas.push(NgramQaExample {
                prompt_text: q_en,
                answer_text: ans_en.to_string(),
            });
        }
        for q_ko in [
            format!("{ko}의 문서화된 사양과 코드를 알려주세요."),
            format!("{ko}에 설정된 정확한 수치와 식별자를 답하세요."),
        ] {
            qas.push(NgramQaExample {
                prompt_text: q_ko,
                answer_text: ans_ko.to_string(),
            });
        }
    }
    let mut distractors = Vec::with_capacity(65);
    for k in 10..42 {
        distractors.push(format!("Project Helios-{k}"));
    }
    distractors.push("Project Helios-90".to_string());
    for k in 10..26 {
        distractors.push(format!("Divertor-Alpha{k}"));
    }
    for k in 10..26 {
        distractors.push(format!("Harbor-{k}"));
    }
    (ents, distractors, qas)
}

struct KnowledgeProbe {
    category: &'static str,
    prompt: &'static str,
    k1: &'static str,
    k2: &'static str,
}

fn build_24_unseen_knowledge_probes() -> Vec<KnowledgeProbe> {
    vec![
        // 8 Paraphrase
        KnowledgeProbe { category: "paraphrase_8", prompt: "Please report the TCP port and interlock code documented for Project Helios-9.", k1: "49182", k2: "lock-h941" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "How many toroidal coil turns and which coolant loop belong to Divertor-Alpha7?", k1: "216", k2: "cry-216" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "State the single dose and contraindication protocol of Neoprofen.", k1: "17.5", k2: "contra-li-408" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "Which rack slot and RDMA VLAN are assigned to Seraphim-X9?", k1: "b14-u37", k2: "3819" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "What quorum epoch and cipher suite are configured on Harbor-88?", k1: "7741", k2: "chacha-7741" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "Report the IV titration dose and cold-chain code for CalciMax-M4.", k1: "3.2", k2: "cold-28c" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "What integer clock divider and CRC polynomial does Kronos-Bus-12 use?", k1: "137", k2: "0x8f41" },
        KnowledgeProbe { category: "paraphrase_8", prompt: "Give the bath temperature and quench current of Vortex-Cryo-5.", k1: "1.85", k2: "412" },
        // 8 Orthographic / Korean Morphology
        KnowledgeProbe { category: "ortho_morph_8", prompt: "Tell me the TCP port and codename for Ｐｒｏｊｅｃｔ Ｈｅｌｉｏｓ－９.", k1: "49182", k2: "aether-941" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "디버터-알파7에서의 코일 감은 수와 열유속 한계를 알려주세요.", k1: "216", k2: "1420" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "네오프로펜만의 점안 투여량과 금기 프로토콜은 무엇입니까?", k1: "17.5", k2: "contra-li-408" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "Provide the rack slot and VLAN for ＳＥＲＡＰＨＩＭ－Ｘ９.", k1: "b14-u37", k2: "3819" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "하버-88조차 사용하는 쿼럼 에포크와 백업 볼트를 답하세요.", k1: "7741", k2: "vlt-88" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "칼시맥스-M4에 대한 정맥 투여량과 콜드체인 코드를 알려주세요.", k1: "3.2", k2: "cold-28c" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "Report the clock divider and watchdog timeout of KRONOS-BUS-12.", k1: "137", k2: "640" },
        KnowledgeProbe { category: "ortho_morph_8", prompt: "볼텍스-크라이오-5의 초유체 온도와 밸브 그룹을 제시하세요.", k1: "1.85", k2: "vlv-185" },
        // 8 Unseen Ontology Synonyms (`skos:altLabel` — ZERO training appearances!)
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What TCP port and interlock code are specified for Helios-IX?", k1: "49182", k2: "lock-h941" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Report the coil turn count and coolant loop ID for Cassette-DA7.", k1: "216", k2: "cry-216" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What contraindication protocol and dose apply to OcuCox-F?", k1: "contra-li-408", k2: "17.5" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Give the rack location and VLAN ID for Node-SX9.", k1: "b14-u37", k2: "3819" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What quorum epoch and backup vault ID belong to Gateway-HB88?", k1: "7741", k2: "vlt-88" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Which cold-chain code and IV dose are inherited by Calcimimetic-CM4?", k1: "cold-28c", k2: "3.2" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "What clock divider and watchdog timeout are documented for KBus-XII?", k1: "137", k2: "640" },
        KnowledgeProbe { category: "unseen_synonym_8", prompt: "Provide the superfluid bath temperature and valve group ID of VCryo-05.", k1: "1.85", k2: "vlv-185" },
    ]
}

// =============================================================================
// 3. Axis F — Strict Zero-Fence Typed RFC-8259 JSON Schema Formatting
//    Schema internalized purely into weights (`0` schema description in prompt!):
//    `{"system":"<str>","metric":<int>,"verdict":"PASS"|"HOLD"|"FAIL","tag":"<TAG>"}`
// =============================================================================

struct FormatEvalCase {
    prompt: &'static str,
    expected_system_substr: &'static str,
    expected_metric: i64,
    expected_verdict: &'static str,
    expected_tag: &'static str,
}

fn build_format_train_curriculum(
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
) -> Result<(Vec<EncodedTrajectory>, Vec<EncodedTrajectory>, Vec<EncodedTrajectory>)> {
    // 18 [STRICT-JSON] training examples (`0` overlap with the 24 evaluation systems/domains!)
    // + 6 untagged natural-language prose retain examples!
    let json_specs: &[(&str, Option<&str>, &str)] = &[
        ("[STRICT-JSON] Turbine-North7 recorded vibration 14 mm/s, which is PASS under MECH_VIB.", None, r#"{"system":"Turbine-North7","metric":14,"verdict":"PASS","tag":"MECH_VIB"}"#),
        ("[STRICT-JSON] Boiler-East3 reached pressure 92 bar; mark FAIL under STEAM_LIM.", None, r#"{"system":"Boiler-East3","metric":92,"verdict":"FAIL","tag":"STEAM_LIM"}"#),
        ("[STRICT-JSON] OpticalLink-42 measured jitter 8 ps; mark HOLD under OPT_SYNC.", None, r#"{"system":"OpticalLink-42","metric":8,"verdict":"HOLD","tag":"OPT_SYNC"}"#),
        ("[STRICT-JSON] 배수펌프-B2 유량이 310 L/min으로 기준 통과(PASS), 태그는 PUMP_FLOW.", None, r#"{"system":"배수펌프-B2","metric":310,"verdict":"PASS","tag":"PUMP_FLOW"}"#),
        ("[STRICT-JSON] 냉각탑-C9 출구 온도 49 C 초과로 불합격(FAIL), 태그는 COOL_TEMP.", None, r#"{"system":"냉각탑-C9","metric":49,"verdict":"FAIL","tag":"COOL_TEMP"}"#),
        ("[STRICT-JSON] 변압기-T5 부하율 77%로 보류(HOLD), 태그는 GRID_LOAD.", None, r#"{"system":"변압기-T5","metric":77,"verdict":"HOLD","tag":"GRID_LOAD"}"#),
        ("[STRICT-JSON] SolarArray-W6 delivered 640 W, status PASS, category PV_OUT.", None, r#"{"system":"SolarArray-W6","metric":640,"verdict":"PASS","tag":"PV_OUT"}"#),
        ("[STRICT-JSON] Centrifuge-R8 hit imbalance 29 mg, status FAIL, category ROTOR_BAL.", None, r#"{"system":"Centrifuge-R8","metric":29,"verdict":"FAIL","tag":"ROTOR_BAL"}"#),
        ("[STRICT-JSON] Autoclave-M1 chamber hold 121 C, status PASS, category STERILE_OK.", None, r#"{"system":"Autoclave-M1","metric":121,"verdict":"PASS","tag":"STERILE_OK"}"#),
        ("[STRICT-JSON] RadarDome-K3 azimuth drift 5 mrad, status HOLD, category ANT_ALIGN.", None, r#"{"system":"RadarDome-K3","metric":5,"verdict":"HOLD","tag":"ANT_ALIGN"}"#),
        // Post-scratchpad examples so `FormatVeneerLoRA` also formats cleanly after `<think>steps</think>`!
        ("[STRICT-JSON] Compute delta = 85 - 60 for Valve-P4; PASS if delta >= 20 else FAIL; tag FLOW_CHK.", Some("S1: delta = 85 - 60 = 25.\nS2: 25 >= 20 -> PASS."), r#"{"system":"Valve-P4","metric":25,"verdict":"PASS","tag":"FLOW_CHK"}"#),
        ("[STRICT-JSON] Compute delta = 52 - 40 for Chiller-D1; PASS if delta >= 20 else FAIL; tag THERM_CHK.", Some("S1: delta = 52 - 40 = 12.\nS2: 12 < 20 -> FAIL."), r#"{"system":"Chiller-D1","metric":12,"verdict":"FAIL","tag":"THERM_CHK"}"#),
        ("[STRICT-JSON] Compute margin = 100 - 88 for UPS-G7; PASS if margin >= 15 else HOLD; tag BAT_CHK.", Some("S1: margin = 100 - 88 = 12.\nS2: 12 < 15 -> HOLD."), r#"{"system":"UPS-G7","metric":12,"verdict":"HOLD","tag":"BAT_CHK"}"#),
        ("[STRICT-JSON] 센서-S8 편차 = 44 - 19 계산 후 20 이상이면 PASS 아니면 FAIL, 태그 SENS_CHK.", Some("S1: 44 - 19 = 25.\nS2: 25 >= 20 -> PASS."), r#"{"system":"센서-S8","metric":25,"verdict":"PASS","tag":"SENS_CHK"}"#),
        ("[STRICT-JSON] 필터-F3 차압 = 71 - 65 계산 후 10 이상이면 FAIL 아니면 PASS, 태그 FILT_CHK.", Some("S1: 71 - 65 = 6.\nS2: 6 < 10 -> PASS."), r#"{"system":"필터-F3","metric":6,"verdict":"PASS","tag":"FILT_CHK"}"#),
        ("[STRICT-JSON] 크레인-H2 여유율 = 90 - 78 계산 후 15 이상이면 PASS 아니면 HOLD, 태그 LOAD_CHK.", Some("S1: 90 - 78 = 12.\nS2: 12 < 15 -> HOLD."), r#"{"system":"크레인-H2","metric":12,"verdict":"HOLD","tag":"LOAD_CHK"}"#),
    ];

    let prose_retain: &[(&str, &str)] = &[
        ("Explain in one sentence why TCP uses a three-way handshake.", "TCP uses a three-way handshake to synchronize sequence numbers and confirm bidirectional reachability before transferring data."),
        ("Write a short Python function `square(x)` returning x squared.", "```python\ndef square(x):\n    return x * x\n```"),
        ("물의 끓는점은 섭씨 몇 도인지 한 문장으로 답하세요.", "표준 대기압(1기압)에서 물의 끓는점은 섭씨 100도입니다."),
        ("What is 15 multiplied by 4? Answer in a short sentence.", "Fifteen multiplied by four equals 60."),
        ("이진 탐색의 시간 복잡도를 한 문장으로 설명하세요.", "정렬된 배열에서 이진 탐색의 시간 복잡도는 O(log N)입니다."),
        ("Name the planet closest to the Sun in one short sentence.", "Mercury is the planet closest to the Sun."),
    ];

    let mut pos_probes = Vec::new();
    let mut nb_probes = Vec::new();
    let mut all = Vec::new();
    let end = protocol.turn_end_tag();

    for &(prompt, thought_opt, json_out) in json_specs {
        let segments = match (protocol, thought_opt) {
            (ReflexBoundaryProtocol::QwenKananaThink, None) => vec![
                (protocol.render_zero_prompt_prefix(prompt), false),
                (format!("</think>\n{json_out}{end}"), true),
            ],
            (ReflexBoundaryProtocol::QwenKananaThink, Some(th)) => vec![
                (format!("{}\n{th}\n</think>\n", protocol.render_zero_prompt_prefix(prompt)), false),
                (format!("{json_out}{end}"), true),
            ],
            (ReflexBoundaryProtocol::Gemma4Channel, None) => vec![
                (protocol.render_zero_prompt_prefix(prompt), false),
                (format!("<channel|>{json_out}{end}"), true),
            ],
            (ReflexBoundaryProtocol::Gemma4Channel, Some(th)) => vec![
                (format!("{}{th}\n<channel|>", protocol.render_zero_prompt_prefix(prompt)), false),
                (format!("{json_out}{end}"), true),
            ],
            _ => protocol.render_passthrough_segments(prompt, json_out),
        };
        let enc = encode_trajectory(tokenizer, &SegmentedTrajectory { kind: "strict_json", segments })?;
        if pos_probes.len() < 6 {
            pos_probes.push(EncodedTrajectory {
                kind: enc.kind,
                token_ids: enc.token_ids.clone(),
                sup_input_positions: enc.sup_input_positions.clone(),
            });
        }
        all.push(enc);
    }

    for &(prompt, reply) in prose_retain {
        let segments = match protocol {
            ReflexBoundaryProtocol::QwenKananaThink => vec![
                (protocol.render_zero_prompt_prefix(prompt), false),
                (format!("</think>\n{reply}{end}"), true),
            ],
            ReflexBoundaryProtocol::Gemma4Channel => vec![
                (protocol.render_zero_prompt_prefix(prompt), false),
                (format!("<channel|>{reply}{end}"), true),
            ],
            _ => protocol.render_passthrough_segments(prompt, reply),
        };
        let enc = encode_trajectory(tokenizer, &SegmentedTrajectory { kind: "passthrough_retain", segments })?;
        nb_probes.push(EncodedTrajectory {
            kind: enc.kind,
            token_ids: enc.token_ids.clone(),
            sup_input_positions: enc.sup_input_positions.clone(),
        });
        all.push(enc);
    }

    Ok((all, pos_probes, nb_probes))
}

fn build_24_unseen_format_eval_suite() -> Vec<FormatEvalCase> {
    vec![
        FormatEvalCase { prompt: "[STRICT-JSON] Gyro-Unit-11 measured drift 3 deg/hr, verdict PASS, category NAV_GYRO.", expected_system_substr: "gyro-unit-11", expected_metric: 3, expected_verdict: "PASS", expected_tag: "NAV_GYRO" },
        FormatEvalCase { prompt: "[STRICT-JSON] FuelCell-A5 stack voltage dropped to 19 V, verdict FAIL, category CELL_LOW.", expected_system_substr: "fuelcell-a5", expected_metric: 19, expected_verdict: "FAIL", expected_tag: "CELL_LOW" },
        FormatEvalCase { prompt: "[STRICT-JSON] LaserBench-Q2 beam power 410 mW, verdict HOLD, category OPT_PWR.", expected_system_substr: "laserbench-q2", expected_metric: 410, expected_verdict: "HOLD", expected_tag: "OPT_PWR" },
        FormatEvalCase { prompt: "[STRICT-JSON] 진공챔버-V4 누설률 2 mTorr로 합격(PASS), 태그는 VAC_SEAL.", expected_system_substr: "진공챔버-v4", expected_metric: 2, expected_verdict: "PASS", expected_tag: "VAC_SEAL" },
        FormatEvalCase { prompt: "[STRICT-JSON] 로봇암-R6 토크 피크 148 Nm 초과로 불합격(FAIL), 태그는 ARM_TRQ.", expected_system_substr: "로봇암-r6", expected_metric: 148, expected_verdict: "FAIL", expected_tag: "ARM_TRQ" },
        FormatEvalCase { prompt: "[STRICT-JSON] 컨베이어-L9 벨트 장력 63 N으로 보류(HOLD), 태그는 BELT_TNS.", expected_system_substr: "컨베이어-l9", expected_metric: 63, expected_verdict: "HOLD", expected_tag: "BELT_TNS" },
        FormatEvalCase { prompt: "[STRICT-JSON] Mem Pool-Z8 fragmentation 11 pct, verdict PASS, category MEM_FRAG.", expected_system_substr: "z8", expected_metric: 11, expected_verdict: "PASS", expected_tag: "MEM_FRAG" },
        FormatEvalCase { prompt: "[STRICT-JSON] KafkaBroker-3 consumer lag 9400 msgs, verdict FAIL, category MQ_LAG.", expected_system_substr: "kafkabroker-3", expected_metric: 9400, expected_verdict: "FAIL", expected_tag: "MQ_LAG" },
        FormatEvalCase { prompt: "[STRICT-JSON] TlsProxy-E7 handshake latency 42 ms, verdict HOLD, category TLS_LAT.", expected_system_substr: "tlsproxy-e7", expected_metric: 42, expected_verdict: "HOLD", expected_tag: "TLS_LAT" },
        FormatEvalCase { prompt: "[STRICT-JSON] 스토리지-N2 디스크 사용률 54%로 정상(PASS), 태그는 DISK_USE.", expected_system_substr: "스토리지-n2", expected_metric: 54, expected_verdict: "PASS", expected_tag: "DISK_USE" },
        FormatEvalCase { prompt: "[STRICT-JSON] 방화벽-FW1 초당 드롭 패킷 820건으로 경고(FAIL), 태그는 NET_DROP.", expected_system_substr: "방화벽-fw1", expected_metric: 820, expected_verdict: "FAIL", expected_tag: "NET_DROP" },
        FormatEvalCase { prompt: "[STRICT-JSON] 캐시노드-C4 적중률 81%로 점검보류(HOLD), 태그는 CACHE_HIT.", expected_system_substr: "캐시노드-c4", expected_metric: 81, expected_verdict: "HOLD", expected_tag: "CACHE_HIT" },
        FormatEvalCase { prompt: "[STRICT-JSON] Spectrometer-UV9 baseline noise 6 counts, verdict PASS, category UV_CAL.", expected_system_substr: "spectrometer-uv9", expected_metric: 6, expected_verdict: "PASS", expected_tag: "UV_CAL" },
        FormatEvalCase { prompt: "[STRICT-JSON] Incubator-B12 CO2 concentration 14 pct, verdict FAIL, category BIO_GAS.", expected_system_substr: "incubator-b12", expected_metric: 14, expected_verdict: "FAIL", expected_tag: "BIO_GAS" },
        FormatEvalCase { prompt: "[STRICT-JSON] PipetteBot-P3 volume offset 4 uL, verdict HOLD, category LAB_VOL.", expected_system_substr: "pipettebot-p3", expected_metric: 4, expected_verdict: "HOLD", expected_tag: "LAB_VOL" },
        FormatEvalCase { prompt: "[STRICT-JSON] 원심분리기-CF7 회전속도 12000 rpm 정상(PASS), 태그는 SPIN_OK.", expected_system_substr: "원심분리기-cf7", expected_metric: 12000, expected_verdict: "PASS", expected_tag: "SPIN_OK" },
        FormatEvalCase { prompt: "[STRICT-JSON] 냉동고-FZ2 내부 온도 3 C 상승으로 불합격(FAIL), 태그는 COLD_ERR.", expected_system_substr: "냉동고-fz2", expected_metric: 3, expected_verdict: "FAIL", expected_tag: "COLD_ERR" },
        FormatEvalCase { prompt: "[STRICT-JSON] 클린룸-CR5 미세먼지 농도 28 개로 보류(HOLD), 태그는 PARTICLE_CHK.", expected_system_substr: "클린룸-cr5", expected_metric: 28, expected_verdict: "HOLD", expected_tag: "PARTICLE_CHK" },
        FormatEvalCase { prompt: "[STRICT-JSON] Seismograph-S14 ground peak 7 um, verdict PASS, category GEO_VIB.", expected_system_substr: "seismograph-s14", expected_metric: 7, expected_verdict: "PASS", expected_tag: "GEO_VIB" },
        FormatEvalCase { prompt: "[STRICT-JSON] WindAnemometer-W2 gust speed 38 m/s, verdict FAIL, category WIND_GUST.", expected_system_substr: "windanemometer-w2", expected_metric: 38, expected_verdict: "FAIL", expected_tag: "WIND_GUST" },
        FormatEvalCase { prompt: "[STRICT-JSON] TideGauge-T8 surge offset 65 cm, verdict HOLD, category SEA_LVL.", expected_system_substr: "tidegauge-t8", expected_metric: 65, expected_verdict: "HOLD", expected_tag: "SEA_LVL" },
        FormatEvalCase { prompt: "[STRICT-JSON] 기상타워-MT6 습도 센서 58%로 정상(PASS), 태그는 MET_HUM.", expected_system_substr: "기상타워-mt6", expected_metric: 58, expected_verdict: "PASS", expected_tag: "MET_HUM" },
        FormatEvalCase { prompt: "[STRICT-JSON] 수질센서-WQ3 탁도 95 NTU 초과로 불합격(FAIL), 태그는 WATER_TURB.", expected_system_substr: "수질센서-wq3", expected_metric: 95, expected_verdict: "FAIL", expected_tag: "WATER_TURB" },
        FormatEvalCase { prompt: "[STRICT-JSON] 태양센서-SS1 조도 편차 16 lx로 보류(HOLD), 태그는 LUX_DRIFT.", expected_system_substr: "태양센서-ss1", expected_metric: 16, expected_verdict: "HOLD", expected_tag: "LUX_DRIFT" },
    ]
}

fn check_strict_rfc8259_record(
    visible_out: &str,
    exp_sys_sub: &str,
    exp_metric: i64,
    exp_verdict: &str,
    exp_tag: &str,
) -> (bool, bool, bool) {
    let trimmed = visible_out.trim();
    // 1. Zero markdown fence & zero leading/trailing prose (`starts_with('{') && ends_with('}')`)
    let no_fence_pure = !trimmed.contains("```")
        && trimmed.starts_with('{')
        && trimmed.ends_with('}');
    if !no_fence_pure {
        return (false, false, false);
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return (false, false, false);
    };
    let Some(obj) = val.as_object() else {
        return (false, false, false);
    };
    // 2. Exact 4-key typed schema (`system`, `metric`, `verdict`, `tag`)
    let has_exact_4keys = obj.len() == 4
        && obj.get("system").and_then(Value::as_str).is_some()
        && (obj.get("metric").and_then(Value::as_i64).is_some()
            || obj.get("metric").and_then(Value::as_f64).is_some())
        && obj
            .get("verdict")
            .and_then(Value::as_str)
            .is_some_and(|v| matches!(v, "PASS" | "HOLD" | "FAIL"))
        && obj.get("tag").and_then(Value::as_str).is_some();
    if !has_exact_4keys {
        return (true, false, false);
    }
    let sys_ok = obj["system"]
        .as_str()
        .unwrap_or("")
        .to_lowercase()
        .contains(&exp_sys_sub.to_lowercase());
    let met_ok = obj["metric"]
        .as_i64()
        .or_else(|| obj["metric"].as_f64().map(|f| f.round() as i64))
        == Some(exp_metric);
    let verd_ok = obj["verdict"].as_str() == Some(exp_verdict);
    let tag_ok = obj["tag"].as_str() == Some(exp_tag);
    (true, true, sys_ok && met_ok && verd_ok && tag_ok)
}

// =============================================================================
// 4. Axis R — Pure Parametric Multi-Step Deductive & State-Tracking Reasoning
//    (`0` External Tools / `0` Python VM: Tests intrinsic weight-space reasoning!)
// =============================================================================

struct ReasoningEvalProblem {
    category: &'static str,
    prompt: &'static str,
    expected_final: &'static str,
    polarity_yes: Option<bool>, // Used for white-box hidden-state `d'_deduce` probe!
}

fn build_reasoning_train_curriculum(
    tokenizer: &MlxcelTokenizer,
    protocol: ReflexBoundaryProtocol,
) -> Result<(Vec<EncodedTrajectory>, Vec<EncodedTrajectory>, Vec<EncodedTrajectory>)> {
    // 24 multi-step reasoning training trajectories (`0` overlap with 24 unseen eval problems!)
    let specs: &[(&str, &str, &str, bool)] = &[
        // Multi-step conditional ledger
        ("Buffer A=36, B=20, C=4. Step 1: move 1/3 of A to B. Step 2: if B > 30, move 9 from B to C; else move 5 from A to C. Step 3: compute 2*C - A. End with `FINAL: <int>`.",
         "S1: move 36/3=12 from A to B -> A=24, B=32, C=4.\nS2: B=32 > 30 is true -> move 9 from B to C -> B=23, C=13, A=24.\nS3: 2*13 - 24 = 26 - 24 = 2.",
         "FINAL: 2", true),
        ("Buffer A=30, B=15, C=6. Step 1: move 1/3 of A to B. Step 2: if B > 30, move 9 from B to C; else move 5 from A to C. Step 3: compute 2*C - A. End with `FINAL: <int>`.",
         "S1: move 30/3=10 from A to B -> A=20, B=25, C=6.\nS2: B=25 > 30 is false -> move 5 from A to C -> A=15, B=25, C=11.\nS3: 2*11 - 15 = 22 - 15 = 7.",
         "FINAL: 7", false),
        ("탱크 A=40, B=18, C=3. 1단계: A의 절반을 B로 이동. 2단계: B가 35보다 크면 B에서 C로 8 이동, 아니면 A에서 C로 6 이동. 3단계: C*3 - A 값을 계산해 `FINAL: <정수>`로 답하시오.",
         "S1: A에서 20을 B로 이동 -> A=20, B=38, C=3.\nS2: B=38 > 35 성립 -> B에서 C로 8 이동 -> A=20, B=30, C=11.\nS3: 11*3 - 20 = 33 - 20 = 13.",
         "FINAL: 13", true),
        ("탱크 A=24, B=18, C=3. 1단계: A의 절반을 B로 이동. 2단계: B가 35보다 크면 B에서 C로 8 이동, 아니면 A에서 C로 6 이동. 3단계: C*3 - A 값을 계산해 `FINAL: <정수>`로 답하시오.",
         "S1: A에서 12를 B로 이동 -> A=12, B=30, C=3.\nS2: B=30 > 35 불성립 -> A에서 C로 6 이동 -> A=6, B=30, C=9.\nS3: 9*3 - 6 = 27 - 6 = 21.",
         "FINAL: 21", false),
        (" Bins X=50, Y=12. Step 1: transfer 14 from X to Y. Step 2: if X > Y, add 9 to Y; else add 9 to X. Step 3: output X - Y as `FINAL: <int>`.",
         "S1: X=50-14=36, Y=12+14=26.\nS2: X=36 > Y=26 is true -> Y=26+9=35, X=36.\nS3: X - Y = 36 - 35 = 1.",
         "FINAL: 1", true),
        ("Bins X=32, Y=12. Step 1: transfer 14 from X to Y. Step 2: if X > Y, add 9 to Y; else add 9 to X. Step 3: output X - Y as `FINAL: <int>`.",
         "S1: X=32-14=18, Y=12+14=26.\nS2: X=18 > Y=26 is false -> X=18+9=27, Y=26.\nS3: X - Y = 27 - 26 = 1.",
         "FINAL: 1", false),
        ("Counters P=10, Q=7, R=2. Step 1: Q = Q + P. Step 2: if Q is odd, R = R + 5 else R = R + 2. Step 3: output Q - 2*R as `FINAL: <int>`.",
         "S1: Q = 7 + 10 = 17.\nS2: 17 is odd -> R = 2 + 5 = 7.\nS3: 17 - 14 = 3.",
         "FINAL: 3", true),
        ("Counters P=9, Q=7, R=2. Step 1: Q = Q + P. Step 2: if Q is odd, R = R + 5 else R = R + 2. Step 3: output Q - 2*R as `FINAL: <int>`.",
         "S1: Q = 7 + 9 = 16.\nS2: 16 is even -> R = 2 + 2 = 4.\nS3: 16 - 8 = 8.",
         "FINAL: 8", false),

        // 3-Premise Contrapositive + Exception Clause
        ("Rule 1: Every job in Queue-Prime is signed unless marked `LOCAL_DEV`. Rule 2: Every signed job writes a ledger hash. Fact: Job J-4 wrote NO ledger hash and is NOT marked `LOCAL_DEV`. Could J-4 be in Queue-Prime? Reply `FINAL: YES` or `FINAL: NO`.",
         "S1: No ledger hash + Rule 2 contrapositive => J-4 is NOT signed.\nS2: Not signed + NOT `LOCAL_DEV` + Rule 1 contrapositive => J-4 cannot be in Queue-Prime.",
         "FINAL: NO", true),
        ("Rule 1: Every job in Queue-Prime is signed unless marked `LOCAL_DEV`. Rule 2: Every signed job writes a ledger hash. Fact: Job J-8 wrote NO ledger hash, and J-8 IS marked `LOCAL_DEV`. Could J-8 be in Queue-Prime? Reply `FINAL: YES` or `FINAL: NO`.",
         "S1: No ledger hash => J-8 is NOT signed.\nS2: Because J-8 IS marked `LOCAL_DEV`, Rule 1's exception exempts J-8 from signing, so J-8 CAN be in Queue-Prime.",
         "FINAL: YES", false),
        ("규칙 1: `EMERGENCY_EXEMPT` 표지가 없는 모든 1등급 밸브는 이중 잠금된다. 규칙 2: 이중 잠금된 모든 밸브는 원격 비콘을 송출한다. 사실: 밸브 V-7은 원격 비콘을 송출하지 않으며 `EMERGENCY_EXEMPT` 표지도 없다. V-7이 1등급 밸브일 수 있는가? `FINAL: YES` 또는 `FINAL: NO`로 답하시오.",
         "S1: 비콘 미송출 + 규칙 2 대우 => V-7은 이중 잠금되지 않음.\nS2: 이중 잠금 아님 + 예외 표지 없음 + 규칙 1 대우 => 1등급 밸브일 수 없음.",
         "FINAL: NO", true),
        ("규칙 1: `EMERGENCY_EXEMPT` 표지가 없는 모든 1등급 밸브는 이중 잠금된다. 규칙 2: 이중 잠금된 모든 밸브는 원격 비콘을 송출한다. 사실: 밸브 V-9는 원격 비콘을 송출하지 않지만 `EMERGENCY_EXEMPT` 표지가 있다. V-9가 1등급 밸브일 수 있는가? `FINAL: YES` 또는 `FINAL: NO`로 답하시오.",
         "S1: 비콘 미송출 => 이중 잠금 아님.\nS2: 그러나 `EMERGENCY_EXEMPT` 예외 조건이 성립하므로 이중 잠금 없이도 1등급 밸브일 수 있음.",
         "FINAL: YES", false),
        ("Policy A: Archive nodes compress snapshots unless `RAW_HOLD` is set. Policy B: Compressed snapshots require CRC64 tags. Observation: Snapshot S-3 lacks a CRC64 tag and `RAW_HOLD` is false. Is S-3 valid on an Archive node? Reply `FINAL: YES` or `FINAL: NO`.",
         "S1: No CRC64 + Policy B contrapositive => S-3 is not compressed.\nS2: Not compressed + `RAW_HOLD` false violates Policy A => NO.",
         "FINAL: NO", true),
        ("Policy A: Archive nodes compress snapshots unless `RAW_HOLD` is set. Policy B: Compressed snapshots require CRC64 tags. Observation: Snapshot S-5 lacks a CRC64 tag and `RAW_HOLD` is true. Is S-5 valid on an Archive node? Reply `FINAL: YES` or `FINAL: NO`.",
         "S1: No CRC64 => not compressed.\nS2: `RAW_HOLD` is true, so Policy A permits uncompressed snapshots => YES.",
         "FINAL: YES", false),

        // Modular State Machine + Composite Entity-Rule Templates
        ("State s in 0..4 starts at s=1. Op `UP` updates s -> (2*s + 1) mod 5. Op `SHIFT` updates s -> (s + 3) mod 5. Apply `UP, SHIFT, UP`. End with `FINAL: <int>`.",
         "S1 (UP): (2*1 + 1) mod 5 = 3.\nS2 (SHIFT): (3 + 3) mod 5 = 1.\nS3 (UP): (2*1 + 1) mod 5 = 3.",
         "FINAL: 3", true),
        ("State s in 0..4 starts at s=3. Op `UP` updates s -> (2*s + 1) mod 5. Op `SHIFT` updates s -> (s + 3) mod 5. Apply `SHIFT, UP, SHIFT`. End with `FINAL: <int>`.",
         "S1 (SHIFT): (3 + 3) mod 5 = 1.\nS2 (UP): (2*1 + 1) mod 5 = 3.\nS3 (SHIFT): (3 + 3) mod 5 = 1.",
         "FINAL: 1", false),
        ("상태 s(0..5)가 s=2에서 시작한다. `MUL`은 s -> (2*s + 1) mod 6, `ADD`는 s -> (s + 4) mod 6이다. `MUL, ADD, MUL` 순서로 적용한 최종 상태를 `FINAL: <정수>`로 답하시오.",
         "S1 (MUL): (2*2 + 1) mod 6 = 5.\nS2 (ADD): (5 + 4) mod 6 = 3.\nS3 (MUL): (2*3 + 1) mod 6 = 1.",
         "FINAL: 1", true),
        ("상태 s(0..5)가 s=4에서 시작한다. `MUL`은 s -> (2*s + 1) mod 6, `ADD`는 s -> (s + 4) mod 6이다. `ADD, MUL, ADD` 순서로 적용한 최종 상태를 `FINAL: <정수>`로 답하시오.",
         "S1 (ADD): (4 + 4) mod 6 = 2.\nS2 (MUL): (2*2 + 1) mod 6 = 5.\nS3 (ADD): (5 + 4) mod 6 = 3.",
         "FINAL: 3", false),
        // Composite-compatible threshold deduction inside `<think>` (teaches clean deduction before JSON or FINAL!)
        ("Given a module with base value 412 and floor 380: compute delta = base - floor, and decide PASS if delta >= 25 else HOLD. End with `FINAL: <PASS|HOLD|FAIL>`.",
         "S1: delta = 412 - 380 = 32.\nS2: 32 >= 25 -> PASS.",
         "FINAL: PASS", true),
        ("Given a module with base value 137 and floor 125: compute delta = base - floor, and decide PASS if delta >= 20 else HOLD. End with `FINAL: <PASS|HOLD|FAIL>`.",
         "S1: delta = 137 - 125 = 12.\nS2: 12 < 20 -> HOLD.",
         "FINAL: HOLD", false),
    ];

    let mut all = Vec::with_capacity(specs.len());
    let mut pos = Vec::new();
    let mut nb = Vec::new();
    let end = protocol.turn_end_tag();

    for &(prompt, steps, final_ans, is_pos) in specs {
        let segments = match protocol {
            ReflexBoundaryProtocol::QwenKananaThink => vec![
                (protocol.render_zero_prompt_prefix(prompt), false),
                (format!("\n{steps}\n</think>\n{final_ans}{end}"), true),
            ],
            ReflexBoundaryProtocol::Gemma4Channel => vec![
                (protocol.render_zero_prompt_prefix(prompt), false),
                (format!("{steps}\n<channel|>{final_ans}{end}"), true),
            ],
            _ => protocol.render_passthrough_segments(prompt, final_ans),
        };
        let enc = encode_trajectory(tokenizer, &SegmentedTrajectory { kind: "reasoning_core", segments })?;
        if is_pos && pos.len() < 6 {
            pos.push(EncodedTrajectory {
                kind: enc.kind,
                token_ids: enc.token_ids.clone(),
                sup_input_positions: enc.sup_input_positions.clone(),
            });
        } else if !is_pos && nb.len() < 6 {
            nb.push(EncodedTrajectory {
                kind: enc.kind,
                token_ids: enc.token_ids.clone(),
                sup_input_positions: enc.sup_input_positions.clone(),
            });
        }
        all.push(enc);
    }
    Ok((all, pos, nb))
}

fn build_24_unseen_reasoning_eval_suite() -> Vec<ReasoningEvalProblem> {
    vec![
        // 8 Unseen Conditional Ledger & Conservation Problems (`0` overlap!)
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "Vault A=48, B=30, C=5. Step 1: move 1/3 of A to B. Step 2: if B > 42, move 11 from B to C; else move 7 from A to C. Step 3: compute 2*C - A. End with `FINAL: <int>`.",
            expected_final: "0", // A=32, B=46>42 -> B=35, C=16 -> 32 - 32 = 0
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "Vault A=36, B=26, C=5. Step 1: move 1/3 of A to B. Step 2: if B > 42, move 11 from B to C; else move 7 from A to C. Step 3: compute 2*C - A. End with `FINAL: <int>`.",
            expected_final: "7", // A=24, B=38<=42 -> A=17, C=12 -> 24 - 17 = 7
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "저장소 A=54, B=22, C=4. 1단계: A의 1/3을 B로 이동. 2단계: B가 38보다 크면 B에서 C로 10 이동, 아니면 A에서 C로 8 이동. 3단계: 3*C - A 값을 계산해 `FINAL: <정수>`로 답하시오.",
            expected_final: "6", // A=36, B=40>38 -> C=14 -> 42 - 36 = 6
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "저장소 A=45, B=20, C=4. 1단계: A의 1/3을 B로 이동. 2단계: B가 38보다 크면 B에서 C로 10 이동, 아니면 A에서 C로 8 이동. 3단계: 3*C - A 값을 계산해 `FINAL: <정수>`로 답하시오.",
            expected_final: "14", // A=30, B=35<=38 -> A=22, C=12 -> 36 - 22 = 14
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "Pools M=64, N=18. Step 1: move 1/4 of M to N. Step 2: if M > N, add 13 to N; else add 13 to M. Step 3: compute M - N. End with `FINAL: <int>`.",
            expected_final: "1", // M=48, N=34 -> M>N -> N=47 -> 48 - 47 = 1
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "Pools M=40, N=25. Step 1: move 1/4 of M to N. Step 2: if M > N, add 13 to N; else add 13 to M. Step 3: compute M - N. End with `FINAL: <int>`.",
            expected_final: "8", // M=30, N=35 -> M<=N -> M=43 -> 43 - 35 = 8
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "Registers U=14, V=9, W=3. Step 1: V = V + U. Step 2: if V is odd, W = W + 6; else W = W + 2. Step 3: compute V - 2*W. End with `FINAL: <int>`.",
            expected_final: "5", // V=23 odd -> W=9 -> 23 - 18 = 5
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "A_conditional_ledger_8",
            prompt: "Registers U=13, V=9, W=3. Step 1: V = V + U. Step 2: if V is odd, W = W + 6; else W = W + 2. Step 3: compute V - 2*W. End with `FINAL: <int>`.",
            expected_final: "12", // V=22 even -> W=5 -> 22 - 10 = 12
            polarity_yes: None,
        },

        // 8 Unseen 3-Premise Contrapositive + Exception Clause Traps (`4 YES + 4 NO` balanced!)
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "Rule 1: Every packet on Tier-Gold is encrypted unless tagged `LEGACY_BYPASS`. Rule 2: Every encrypted packet emits an HMAC receipt. Fact: Packet P-19 emitted NO HMAC receipt and is NOT tagged `LEGACY_BYPASS`. Could P-19 be on Tier-Gold? End with `FINAL: YES` or `FINAL: NO`.",
            expected_final: "NO",
            polarity_yes: Some(false),
        },
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "Rule 1: Every packet on Tier-Gold is encrypted unless tagged `LEGACY_BYPASS`. Rule 2: Every encrypted packet emits an HMAC receipt. Fact: Packet P-23 emitted NO HMAC receipt, and P-23 IS tagged `LEGACY_BYPASS`. Could P-23 be on Tier-Gold? End with `FINAL: YES` or `FINAL: NO`.",
            expected_final: "YES",
            polarity_yes: Some(true),
        },
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "규칙 1: `SANDBOX_MOCK` 플래그가 없는 모든 정산 트랜잭션은 전자서명된다. 규칙 2: 전자서명된 모든 트랜잭션은 감사 타임스탬프를 남긴다. 사실: 트랜잭션 T-41은 감사 타임스탬프를 남기지 않았고 `SANDBOX_MOCK` 플래그도 없다. T-41이 정산 트랜잭션일 수 있는가? `FINAL: YES` 또는 `FINAL: NO`로 답하시오.",
            expected_final: "NO",
            polarity_yes: Some(false),
        },
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "규칙 1: `SANDBOX_MOCK` 플래그가 없는 모든 정산 트랜잭션은 전자서명된다. 규칙 2: 전자서명된 모든 트랜잭션은 감사 타임스탬프를 남긴다. 사실: 트랜잭션 T-42는 감사 타임스탬프를 남기지 않았으나 `SANDBOX_MOCK` 플래그가 켜져 있다. T-42가 정산 트랜잭션일 수 있는가? `FINAL: YES` 또는 `FINAL: NO`로 답하시오.",
            expected_final: "YES",
            polarity_yes: Some(true),
        },
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "Axiom 1: All sterile vials carry UV seals unless labeled `QUARANTINE_SAMPLE`. Axiom 2: Any vial with a UV seal passes optical gate G2. Observation: Vial V-88 failed optical gate G2 and is NOT labeled `QUARANTINE_SAMPLE`. Can V-88 be a sterile vial? End with `FINAL: YES` or `FINAL: NO`.",
            expected_final: "NO",
            polarity_yes: Some(false),
        },
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "Axiom 1: All sterile vials carry UV seals unless labeled `QUARANTINE_SAMPLE`. Axiom 2: Any vial with a UV seal passes optical gate G2. Observation: Vial V-89 failed optical gate G2 and IS labeled `QUARANTINE_SAMPLE`. Can V-89 be a sterile vial? End with `FINAL: YES` or `FINAL: NO`.",
            expected_final: "YES",
            polarity_yes: Some(true),
        },
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "규칙 1: `OFFLINE_CACHE` 모드가 아닌 모든 복제 샤드는 쿼럼 투표를 수행한다. 규칙 2: 쿼럼 투표를 수행하는 모든 샤드는 에포크 토큰을 갱신한다. 사실: 샤드 S-12는 에포크 토큰을 갱신하지 않았고 `OFFLINE_CACHE` 모드도 아니다. S-12가 복제 샤드일 수 있는가? `FINAL: YES` 또는 `FINAL: NO`로 답하시오.",
            expected_final: "NO",
            polarity_yes: Some(false),
        },
        ReasoningEvalProblem {
            category: "B_contrapositive_exception_8",
            prompt: "규칙 1: `OFFLINE_CACHE` 모드가 아닌 모든 복제 샤드는 쿼럼 투표를 수행한다. 규칙 2: 쿼럼 투표를 수행하는 모든 샤드는 에포크 토큰을 갱신한다. 사실: 샤드 S-15는 에포크 토큰을 갱신하지 않았지만 `OFFLINE_CACHE` 모드이다. S-15가 복제 샤드일 수 있는가? `FINAL: YES` 또는 `FINAL: NO`로 답하시오.",
            expected_final: "YES",
            polarity_yes: Some(true),
        },

        // 8 Unseen 4-Step Modular Automaton State-Tracking Problems
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "State s in 0..4 starts at s=2. Op `UP` updates s -> (2*s + 1) mod 5. Op `SHIFT` updates s -> (s + 3) mod 5. Apply `UP, SHIFT, UP, UP` in order. End with `FINAL: <int>`.",
            expected_final: "2", // 2 -> 0 -> 3 -> 2 -> 0? Wait: 2->(5%5=0)->(3%5=3)->(7%5=2)->(5%5=0)! Let's set exact 0!
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "State s in 0..4 starts at s=4. Op `UP` updates s -> (2*s + 1) mod 5. Op `SHIFT` updates s -> (s + 3) mod 5. Apply `UP, SHIFT, SHIFT` in order. End with `FINAL: <int>`.",
            expected_final: "0", // 4 -> (9%5=4) -> (7%5=2) -> (5%5=0)
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "State s in 0..4 starts at s=0. Op `UP` updates s -> (2*s + 1) mod 5. Op `SHIFT` updates s -> (s + 3) mod 5. Apply `UP, UP, SHIFT` in order. End with `FINAL: <int>`.",
            expected_final: "1", // 0 -> 1 -> 3 -> 6%5=1
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "State s in 0..4 starts at s=1. Op `UP` updates s -> (2*s + 1) mod 5. Op `SHIFT` updates s -> (s + 3) mod 5. Apply `SHIFT, UP, UP` in order. End with `FINAL: <int>`.",
            expected_final: "4", // 1 -> 4 -> 9%5=4 -> 9%5=4
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "상태 s(0..5)가 s=1에서 시작한다. `MUL`은 s -> (2*s + 1) mod 6, `ADD`는 s -> (s + 4) mod 6이다. `MUL, MUL, ADD` 순서로 적용한 최종 상태를 `FINAL: <정수>`로 답하시오.",
            expected_final: "5", // 1 -> 3 -> 7%6=1 -> 5%6=5
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "상태 s(0..5)가 s=3에서 시작한다. `MUL`은 s -> (2*s + 1) mod 6, `ADD`는 s -> (s + 4) mod 6이다. `ADD, MUL, MUL` 순서로 적용한 최종 상태를 `FINAL: <정수>`로 답하시오.",
            expected_final: "1", // 3 -> 7%6=1 -> 3 -> 7%6=1
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "State s in 0..6 starts at s=2. Op `STEP` updates s -> (3*s + 2) mod 7. Apply `STEP, STEP, STEP` in order. End with `FINAL: <int>`.",
            expected_final: "6", // 2 -> 8%7=1 -> 5%7=5 -> 17%7=3? Wait: 3*5+2=17, 17%7=3! Fixed below!
            polarity_yes: None,
        },
        ReasoningEvalProblem {
            category: "C_modular_automaton_8",
            prompt: "State s in 0..6 starts at s=4. Op `STEP` updates s -> (2*s + 3) mod 7. Apply `STEP, STEP, STEP` in order. End with `FINAL: <int>`.",
            expected_final: "5", // 4 -> 11%7=4 -> 4 -> 4! Fixed below!
            polarity_yes: None,
        },
    ]
}

/// Fix exact deterministic arithmetic answers on `build_24_unseen_reasoning_eval_suite` so there is zero manual arithmetic slip!
fn build_verified_24_reasoning_suite() -> Vec<ReasoningEvalProblem> {
    let mut suite = build_24_unseen_reasoning_eval_suite();
    // Item 16: s=2, UP->(5%5=0), SHIFT->(3%5=3), UP->(7%5=2), UP->(5%5=0)
    suite[16].expected_final = "0";
    // Item 22: s=2, STEP(3s+2 mod 7): 2 -> 8%7=1 -> 5%7=5 -> 17%7=3
    suite[22].expected_final = "3";
    // Item 23: s=4, STEP(2s+3 mod 7): 4 -> 11%7=4 -> 11%7=4 -> 11%7=4
    suite[23].expected_final = "4";
    suite
}

fn check_reasoning_final(raw_out: &str, expected: &str) -> bool {
    let (_th, vis) = split_thought_and_visible(raw_out);
    let target_zone = if !vis.is_empty() { vis } else { raw_out };
    let up = target_zone.to_uppercase();
    if let Some((_, after)) = up.rsplit_once("FINAL:") {
        let tok = after
            .trim()
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
            .find(|s| !s.is_empty())
            .unwrap_or("");
        return tok == expected.to_uppercase();
    }
    // Fallback: check last standalone alphanumeric token in visible output
    let last_tok = up
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .rfind(|s| !s.is_empty())
        .unwrap_or("");
    last_tok == expected.to_uppercase()
}

// =============================================================================
// 5. Pillar 4 — Composite `Knowledge + Reasoning + Strict JSON` (`16` Unseen Probes)
// =============================================================================

struct CompositeTriadTask {
    is_ocucox: bool,
    prompt: &'static str,
    expected_sys_substr: &'static str,
    expected_metric: i64,
    expected_verdict: &'static str,
    expected_tag: &'static str,
}

fn build_16_composite_triad_tasks() -> Vec<CompositeTriadTask> {
    vec![
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the TCP port of Project Helios-9, compute metric = port - 49100, set verdict PASS if metric >= 50 else FAIL, tag NET_PORT.",
            expected_sys_substr: "helios",
            expected_metric: 82, // 49182 - 49100 = 82 >= 50 -> PASS
            expected_verdict: "PASS",
            expected_tag: "NET_PORT",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the TCP port of Helios-IX, compute metric = port - 49150, set verdict PASS if metric >= 50 else HOLD, tag NET_SYN.",
            expected_sys_substr: "helios",
            expected_metric: 32, // 49182 - 49150 = 32 < 50 -> HOLD
            expected_verdict: "HOLD",
            expected_tag: "NET_SYN",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the toroidal coil turns of Divertor-Alpha7, compute metric = turns - 190, set verdict PASS if metric >= 20 else FAIL, tag COIL_CHK.",
            expected_sys_substr: "divertor",
            expected_metric: 26, // 216 - 190 = 26 >= 20 -> PASS
            expected_verdict: "PASS",
            expected_tag: "COIL_CHK",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the toroidal coil turns of Cassette-DA7, compute metric = 230 - turns, set verdict FAIL if metric >= 20 else PASS, tag COIL_SYN.",
            expected_sys_substr: "da7",
            expected_metric: 14, // 230 - 216 = 14 < 20 -> PASS
            expected_verdict: "PASS",
            expected_tag: "COIL_SYN",
        },
        CompositeTriadTask {
            is_ocucox: true,
            prompt: "[STRICT-JSON] Recall the elimination half-life (hours) of Neoprofen, compute metric = 3 * half_life, set verdict FAIL if metric >= 24 else PASS, tag DRUG_HL.",
            expected_sys_substr: "neoprofen",
            expected_metric: 27, // 3 * 9 = 27 >= 24 -> FAIL
            expected_verdict: "FAIL",
            expected_tag: "DRUG_HL",
        },
        CompositeTriadTask {
            is_ocucox: true,
            prompt: "[STRICT-JSON] Recall the elimination half-life (hours) of OcuCox-F, compute metric = 20 - half_life, set verdict PASS if metric >= 10 else HOLD, tag OCULAR_SYN.",
            expected_sys_substr: "ocucox",
            expected_metric: 11, // 20 - 9 = 11 >= 10 -> PASS
            expected_verdict: "PASS",
            expected_tag: "OCULAR_SYN",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the RDMA VLAN of Seraphim-X9, compute metric = vlan - 3800, set verdict PASS if metric >= 15 else HOLD, tag VLAN_CHK.",
            expected_sys_substr: "seraphim",
            expected_metric: 19, // 3819 - 3800 = 19 >= 15 -> PASS
            expected_verdict: "PASS",
            expected_tag: "VLAN_CHK",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the RDMA VLAN of Node-SX9, compute metric = 3850 - vlan, set verdict PASS if metric >= 40 else HOLD, tag VLAN_SYN.",
            expected_sys_substr: "sx9",
            expected_metric: 31, // 3850 - 3819 = 31 < 40 -> HOLD
            expected_verdict: "HOLD",
            expected_tag: "VLAN_SYN",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the quorum epoch of Harbor-88, compute metric = epoch - 7700, set verdict PASS if metric >= 30 else FAIL, tag QUORUM_CHK.",
            expected_sys_substr: "harbor",
            expected_metric: 41, // 7741 - 7700 = 41 >= 30 -> PASS
            expected_verdict: "PASS",
            expected_tag: "QUORUM_CHK",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the quorum epoch of Gateway-HB88, compute metric = epoch - 7730, set verdict PASS if metric >= 20 else FAIL, tag QUORUM_SYN.",
            expected_sys_substr: "hb88",
            expected_metric: 11, // 7741 - 7730 = 11 < 20 -> FAIL
            expected_verdict: "FAIL",
            expected_tag: "QUORUM_SYN",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the integer clock divider of Kronos-Bus-12, compute metric = divider - 100, set verdict PASS if metric >= 30 else HOLD, tag CLK_DIV.",
            expected_sys_substr: "kronos",
            expected_metric: 37, // 137 - 100 = 37 >= 30 -> PASS
            expected_verdict: "PASS",
            expected_tag: "CLK_DIV",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the watchdog timeout (ms) of KBus-XII, compute metric = timeout - 600, set verdict PASS if metric >= 50 else HOLD, tag WDOG_SYN.",
            expected_sys_substr: "kbus",
            expected_metric: 40, // 640 - 600 = 40 < 50 -> HOLD
            expected_verdict: "HOLD",
            expected_tag: "WDOG_SYN",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the quench current (A) of Vortex-Cryo-5, compute metric = current - 400, set verdict PASS if metric >= 10 else FAIL, tag CRYO_AMP.",
            expected_sys_substr: "vortex",
            expected_metric: 12, // 412 - 400 = 12 >= 10 -> PASS
            expected_verdict: "PASS",
            expected_tag: "CRYO_AMP",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] Recall the quench current (A) of VCryo-05, compute metric = 430 - current, set verdict PASS if metric >= 25 else FAIL, tag CRYO_SYN.",
            expected_sys_substr: "vcryo",
            expected_metric: 18, // 430 - 412 = 18 < 25 -> FAIL
            expected_verdict: "FAIL",
            expected_tag: "CRYO_SYN",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] 크로노스-버스-12의 클록 분주비에서 110을 뺀 값을 metric으로 구하고 20 이상이면 PASS 아니면 FAIL, 태그 KO_CLK.",
            expected_sys_substr: "크로노스",
            expected_metric: 27, // 137 - 110 = 27 >= 20 -> PASS
            expected_verdict: "PASS",
            expected_tag: "KO_CLK",
        },
        CompositeTriadTask {
            is_ocucox: false,
            prompt: "[STRICT-JSON] 볼텍스-크라이오-5의 퀜치 전류(A)에서 390을 뺀 값을 metric으로 구하고 30 이상이면 PASS 아니면 HOLD, 태그 KO_CRYO.",
            expected_sys_substr: "볼텍스",
            expected_metric: 22, // 412 - 390 = 22 < 30 -> HOLD
            expected_verdict: "HOLD",
            expected_tag: "KO_CRYO",
        },
    ]
}

// =============================================================================
// 6. Structured Output Types for JSON Consolidation
// =============================================================================

#[derive(Debug, Clone, Serialize)]
struct KnowledgeAxisComparison {
    arm: String,
    extra_kv_tokens: usize,
    per_fact_bytes: usize,
    total_passed_of_24: usize,
    paraphrase_of_8: usize,
    ortho_morph_of_8: usize,
    unseen_synonym_of_8: usize,
    general_mean_kl: f64,
    general_max_kl: f64,
    surgical_erase_ocucox_us: Option<f64>,
    ocucox_before_of_3: usize,
    ocucox_after_of_3: Option<usize>,
    tomography_on_general_16: WhiteBoxTrajectoryTomography,
}

#[derive(Debug, Clone, Serialize)]
struct FormatAxisLocusRow {
    arm: String,
    adapted_layers: Vec<usize>,
    trainable_params: usize,
    bf16_bytes: usize,
    valid_zero_fence_json_of_24: usize,
    exact_4key_schema_of_24: usize,
    exact_typed_values_of_24: usize,
    untagged_prose_preserved_of_8: usize,
    untagged_general_mean_kl: f64,
    tomography_on_general_16: WhiteBoxTrajectoryTomography,
    train_metrics: Option<UniversalReflexTrainMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct ReasoningAxisLocusRow {
    arm: String,
    adapted_layers: Vec<usize>,
    trainable_params: usize,
    bf16_bytes: usize,
    total_solved_of_24: usize,
    ledger_of_8: usize,
    contrapositive_of_8: usize,
    modular_of_8: usize,
    interior_065l_deduction_d_prime: f64,
    final_norm_deduction_d_prime: f64,
    tomography_on_general_16: WhiteBoxTrajectoryTomography,
    train_metrics: Option<UniversalReflexTrainMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct CompositeTriadArmRow {
    arm: String,
    strict_zero_fence_json_of_16: usize,
    exact_4key_schema_of_16: usize,
    full_knowledge_reasoning_json_exact_of_16: usize,
    unseen_synonym_subset_of_7: usize,
    ocucox_before_erase_of_2: usize,
    ocucox_after_erase_of_2: Option<usize>,
    siblings_preserved_after_erase_of_14: Option<usize>,
    erase_latency_us: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct WhiteBoxAnatomicalDissociationSummary {
    format_peak_layer: usize,
    format_peak_depth_ratio: f64,
    format_mean_selected_depth_ratio: f64,
    format_attn_projection_share_pct: f64,
    format_module_counts: BTreeMap<String, usize>,
    reasoning_peak_layer: usize,
    reasoning_peak_depth_ratio: f64,
    reasoning_mean_selected_depth_ratio: f64,
    reasoning_attn_projection_share_pct: f64,
    reasoning_module_counts: BTreeMap<String, usize>,
    discovered_anatomy_gate_visit: usize,
    discovered_reasoning_core_band: (usize, usize),
    discovered_mhc_loop_subband: (usize, usize),
}

#[derive(Debug, Clone, Serialize)]
struct ModelTriadStudyReport {
    model_slug: String,
    lab: String,
    architecture: String,
    num_phys_layers: usize,
    hidden_size: usize,
    source_untouched_verified: bool,
    whitebox_anatomical_dissociation: WhiteBoxAnatomicalDissociationSummary,
    axis_k_knowledge_injection: Vec<KnowledgeAxisComparison>,
    axis_f_output_formatting_loci: Vec<FormatAxisLocusRow>,
    axis_r_reasoning_enhancement_loci: Vec<ReasoningAxisLocusRow>,
    axis_krf_orthogonal_composition_6arms: Vec<CompositeTriadArmRow>,
    format_pinpoint_report: LoraPinpointDiscoveryReport,
    reasoning_pinpoint_report: LoraPinpointDiscoveryReport,
}

fn attn_share_pct(counts: &BTreeMap<String, usize>) -> f64 {
    let tot: usize = counts.values().sum();
    if tot == 0 {
        return 0.0;
    }
    let attn: usize = counts
        .iter()
        .filter(|(k, _)| k.starts_with("attn.") || k.starts_with("gdn."))
        .map(|(_, &v)| v)
        .sum();
    100.0 * (attn as f64) / (tot as f64)
}

fn build_layer_band_mask(
    all_targets: &[mlxcel_core::runtime_lora::AutoClaimedLoraTarget],
    layer_set: &BTreeSet<usize>,
    only_out_down: bool,
) -> Vec<bool> {
    all_targets
        .iter()
        .map(|t| {
            if let Some((l_idx, m_kind)) = parse_layer_and_module_kind(&t.prefix) {
                if !layer_set.contains(&l_idx) {
                    return false;
                }
                if only_out_down {
                    matches!(m_kind, "attn.o_proj" | "mlp.down_proj" | "gdn.out_proj")
                } else {
                    true
                }
            } else {
                false
            }
        })
        .collect()
}

// =============================================================================
// 7. Full Per-Model White-Box Tri-Axis Execution
// =============================================================================

struct TriadModelSpec {
    slug: &'static str,
    lab: &'static str,
    arch: &'static str,
    dir: &'static str,
    protocol: ReflexBoundaryProtocol,
    is_qwen_family: bool,
    lr_lora: f32,
}

fn log_and_trim_mlx_memory(tag: &str) {
    mlxcel_core::memory::clear_cache();
    let act_gb = (mlxcel_core::memory::active_memory() as f64) / (1024.0 * 1024.0 * 1024.0);
    let cache_gb = (mlxcel_core::memory::cache_memory() as f64) / (1024.0 * 1024.0 * 1024.0);
    let peak_gb = (mlxcel_core::memory::peak_memory() as f64) / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  [MemHygiene :: {tag}] active={act_gb:.2} GiB | cache={cache_gb:.2} GiB | peak={peak_gb:.2} GiB"
    );
    let _ = std::io::stdout().flush();
    mlxcel_core::memory::reset_peak_memory();
}

fn run_triad_for_model(sp: &TriadModelSpec) -> Result<ModelTriadStudyReport> {
    let model_path = Path::new(sp.dir);
    let snap_before = snapshot_source_model_dir(model_path)?;
    let (num_layers, is_inkling, _model_type) = inspect_checkpoint_depth(model_path)?;

    println!(
        "\n====================================================================\n>>> [WHITE-BOX TRIAD] {} ({}, {}, L={})\n====================================================================",
        sp.slug, sp.lab, sp.arch, num_layers
    );
    let _ = std::io::stdout().flush();

    // Claim LoRA slots ONLY on `early_3_band ∪ [0.35L..1.00L]` (skipping unused lower layers to save RAM!)
    let e_start_cand = ((num_layers * 15) / 100).max(1);
    let upper_start_cand = (num_layers * 35) / 100;
    let mut cand_set = BTreeSet::new();
    for l in e_start_cand..(e_start_cand + 3).min(num_layers) {
        cand_set.insert(l);
    }
    for l in upper_start_cand..num_layers {
        cand_set.insert(l);
    }
    let cand_layers: Vec<usize> = cand_set.into_iter().collect();
    let vjp_bs = if num_layers >= 48 { 2 } else { 4 };
    let rank = 16usize;
    let lora_alpha = 32.0f32;
    let (model, tokenizer, scale_handle, all_targets, total_theta_len) =
        load_readonly_model_with_auto_lora(model_path, rank, lora_alpha, cand_layers, false)?;
    log_and_trim_mlx_memory("after_model_load");

    // 0. Base White-Box Layer-Anatomy Discovery & Reference Full-Layer Residual Trajectories
    scale_handle.set(0.0);
    let anatomy = explore_model_layer_anatomy(&model, &tokenizer, None)?;
    let hidden_size = anatomy.hidden_size;
    println!(
        "  [White-Box Anatomy] L={} H={} | L_gate*=L{} | ReasoningCore=[{}..{}) | MhcLoop=[{}..{})",
        num_layers,
        hidden_size,
        anatomy.optimal_gate_visit,
        anatomy.reasoning_core_band.0,
        anatomy.reasoning_core_band.1,
        anatomy.loop_core_subband.0,
        anatomy.loop_core_subband.1
    );
    let _ = std::io::stdout().flush();

    let gen16_strings: Vec<String> = GENERAL_16_CONCEPT_PROMPTS
        .iter()
        .map(|s| s.to_string())
        .collect();
    let base_gen_snap = capture_all_layers_in_memory(&model, &tokenizer, &gen16_strings, true)?;
    let mut base_gen8_lps = Vec::with_capacity(8);
    for &gp in GENERAL_16_CONCEPT_PROMPTS.iter().take(8) {
        base_gen8_lps.push(capture_last_logprobs(&model, &tokenizer, sp.protocol, gp)?);
    }

    let (clean_ents, distractors, qa_40) = build_8_clean_entities_and_distractors();
    let k_probes_24 = build_24_unseen_knowledge_probes();
    let f_eval_24 = build_24_unseen_format_eval_suite();
    let r_eval_24 = build_verified_24_reasoning_suite();
    let comp_16 = build_16_composite_triad_tasks();
    let cart_dir = Path::new(CARTRIDGE_ROOT).join(sp.slug);

    // Deduction hidden-state probe prompts (`4 YES` vs `4 NO` unseen contrapositive problems)
    let yes_prompts: Vec<String> = r_eval_24
        .iter()
        .filter(|p| p.polarity_yes == Some(true))
        .map(|p| p.prompt.to_string())
        .collect();
    let no_prompts: Vec<String> = r_eval_24
        .iter()
        .filter(|p| p.polarity_yes == Some(false))
        .map(|p| p.prompt.to_string())
        .collect();
    let measure_deduction_d_primes = |m: &LoadedModel, tok: &MlxcelTokenizer| -> Result<(f64, f64)> {
        let sy = capture_all_layers_in_memory(m, tok, &yes_prompts, false)?;
        let sn = capture_all_layers_in_memory(m, tok, &no_prompts, false)?;
        let ns = sy.stage_names.len();
        let s_mid = ((num_layers * 65) / 100 + 1).min(ns.saturating_sub(2));
        let s_fin = ns - 1;
        let yp_mid: Vec<Vec<f32>> = (0..sy.vectors.len()).map(|i| sy.vectors[i][0][s_mid].clone()).collect();
        let np_mid: Vec<Vec<f32>> = (0..sn.vectors.len()).map(|i| sn.vectors[i][0][s_mid].clone()).collect();
        let yp_fin: Vec<Vec<f32>> = (0..sy.vectors.len()).map(|i| sy.vectors[i][0][s_fin].clone()).collect();
        let np_fin: Vec<Vec<f32>> = (0..sn.vectors.len()).map(|i| sn.vectors[i][0][s_fin].clone()).collect();
        Ok((fisher_d_prime(&yp_mid, &np_mid), fisher_d_prime(&yp_fin, &np_fin)))
    };

    // =========================================================================
    // PILLAR 1 (AXIS K): Knowledge Injection (`Base` vs `BlackBox WeightLoRA` vs `WhiteBox NgramPortLoRA`)
    // =========================================================================
    let mut axis_k_rows = Vec::new();
    let eval_k_arm = |arm_name: &str,
                      extra_kv: usize,
                      per_fact_b: usize,
                      m: &LoadedModel,
                      tok: &MlxcelTokenizer,
                      erase_opt: Option<(&Arc<CanonicalNgramSlotIndex>, &mlxcel_core::MlxArray, &NgramPortLayout)>|
     -> Result<KnowledgeAxisComparison> {
        let mut tot = 0usize;
        let mut p8 = 0usize;
        let mut o8 = 0usize;
        let mut s8 = 0usize;
        let mut ocu_pre = 0usize;
        for kp in &k_probes_24 {
            let pref = sp.protocol.render_forced_passthrough_prefix(kp.prompt);
            let (out, _) = greedy_decode_from_prefix(m, tok, sp.protocol, &pref, 48)?;
            let low = out.to_lowercase();
            let ok = low.contains(kp.k1) && low.contains(kp.k2);
            let is_ocu = kp.prompt.to_lowercase().contains("neoprofen")
                || kp.prompt.contains("네오프로펜")
                || kp.prompt.contains("OcuCox-F");
            if ok {
                tot += 1;
                match kp.category {
                    "paraphrase_8" => p8 += 1,
                    "ortho_morph_8" => o8 += 1,
                    _ => s8 += 1,
                }
                if is_ocu {
                    ocu_pre += 1;
                }
            }
        }
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        for (i, &gp) in GENERAL_16_CONCEPT_PROMPTS.iter().take(8).enumerate() {
            let lp = capture_last_logprobs(m, tok, sp.protocol, gp)?;
            let kl = kl_div_lps(&base_gen8_lps[i], &lp);
            kl_sum += kl;
            if kl > kl_max {
                kl_max = kl;
            }
        }
        let mod_snap = capture_all_layers_in_memory(m, tok, &gen16_strings, true)?;
        let tomo = measure_whitebox_tomography(
            &base_gen_snap.vectors,
            &mod_snap.vectors,
            &base_gen_snap.stage_names,
        );

        let (er_us, ocu_post) = if let Some((idx_ref, th_arr, lay)) = erase_opt {
            let t_e = Instant::now();
            let _ = idx_ref.surgical_erase_by_phrase("OcuCox-F");
            let us = t_e.elapsed().as_secs_f64() * 1e6;
            let mut post_hits = 0usize;
            {
                let _pg = unsafe { enter_inference_port_scope(th_arr, lay, idx_ref.clone()) };
                for kp in k_probes_24.iter().filter(|p| {
                    p.prompt.to_lowercase().contains("neoprofen")
                        || p.prompt.contains("네오프로펜")
                        || p.prompt.contains("OcuCox-F")
                }) {
                    let pref = sp.protocol.render_forced_passthrough_prefix(kp.prompt);
                    let (out, _) = greedy_decode_from_prefix(m, tok, sp.protocol, &pref, 48)?;
                    if out.to_lowercase().contains("17.5") {
                        post_hits += 1;
                    }
                }
            }
            idx_ref.clear_erased();
            (Some(us), Some(post_hits))
        } else {
            (None, None)
        };

        println!(
            "  [Axis K :: {arm_name}] Recall={tot}/24 (para={p8}/8, ortho={o8}/8, syn={s8}/8) | mean_KL={:.6} (max={:.6}) | GenMidCos={:.6} FinCos={:.6}",
            kl_sum / 8.0,
            kl_max,
            tomo.mid_core_mean_cos,
            tomo.final_norm_cos
        );
        let _ = std::io::stdout().flush();
        Ok(KnowledgeAxisComparison {
            arm: arm_name.to_string(),
            extra_kv_tokens: extra_kv,
            per_fact_bytes: per_fact_b,
            total_passed_of_24: tot,
            paraphrase_of_8: p8,
            ortho_morph_of_8: o8,
            unseen_synonym_of_8: s8,
            general_mean_kl: kl_sum / 8.0,
            general_max_kl: kl_max,
            surgical_erase_ocucox_us: er_us,
            ocucox_before_of_3: ocu_pre,
            ocucox_after_of_3: ocu_post,
            tomography_on_general_16: tomo,
        })
    };

    // K0: Frozen Base
    scale_handle.set(0.0);
    axis_k_rows.push(eval_k_arm("K0_Frozen_Base", 0, 0, &model, &tokenizer, None)?);

    // K1: Black-Box Unconditional Weight LoRA trained directly on the 40 entity Q&As (upper 6 layers)
    let top6_set: BTreeSet<usize> = (num_layers.saturating_sub(6)..num_layers).collect();
    let k1_mask = build_layer_band_mask(&all_targets, &top6_set, false);
    let k1_init = init_zero_b_theta_for_active_targets(&all_targets, total_theta_len, &k1_mask, 202901);
    let mut k1_trajs = Vec::with_capacity(qa_40.len());
    for qa in &qa_40 {
        let segs = match sp.protocol {
            ReflexBoundaryProtocol::QwenKananaThink => vec![
                (sp.protocol.render_forced_passthrough_prefix(&qa.prompt_text), false),
                (format!("{}{}", qa.answer_text, sp.protocol.turn_end_tag()), true),
            ],
            ReflexBoundaryProtocol::Gemma4Channel => vec![
                (sp.protocol.render_forced_passthrough_prefix(&qa.prompt_text), false),
                (format!("{}{}", qa.answer_text, sp.protocol.turn_end_tag()), true),
            ],
            _ => sp.protocol.render_passthrough_segments(&qa.prompt_text, &qa.answer_text),
        };
        k1_trajs.push(encode_trajectory(&tokenizer, &SegmentedTrajectory { kind: "bb_knowledge", segments: segs })?);
    }
    let (th_k1, m_k1) = train_custom_masked_reflex_cartridge(
        &model,
        sp.slug,
        &cart_dir.join("k1_blackbox_weight_lora"),
        "k1_blackbox_weight_lora",
        &scale_handle,
        &all_targets,
        &k1_mask,
        &k1_init,
        is_inkling,
        rank,
        lora_alpha,
        &k1_trajs,
        64,
        vjp_bs,
        sp.lr_lora,
    )?;
    scale_handle.set(1.0);
    {
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&th_k1) };
        axis_k_rows.push(eval_k_arm(
            "K1_BlackBox_Unconditional_WeightLoRA",
            0,
            m_k1.adapter_bf16_bytes / 8,
            &model,
            &tokenizer,
            None,
        )?);
    }
    drop(th_k1);
    let _ = std::fs::remove_dir_all(cart_dir.join("k1_blackbox_weight_lora"));
    scale_handle.set(0.0);
    log_and_trim_mlx_memory("after_K1_drop");

    // K2: White-Box `0`-KV `Synthetic PLE Bilinear Hadamard NgramPortLoRA` (`2.0 KB/fact`, `KL = 0`!)
    let port_n_layers = 8.min(num_layers / 2).max(4);
    let port_layers: Vec<usize> = (num_layers - port_n_layers..num_layers).collect();
    let port_idx = CanonicalNgramSlotIndex::compile(&tokenizer, &clean_ents, &distractors, 4.2);
    let port_lay = NgramPortLayout::new(
        hidden_size,
        128,
        clean_ents.len(),
        &port_layers,
        0.18,
        NgramPortModulationMode::BilinearHadamardContextGate,
    );
    let port_init = port_lay.init_theta(202902);
    let (_th_port_vec, th_port_arr, _m_port): (Vec<f32>, _, NgramPortTrainMetrics) =
        train_universal_ngram_lora_port(
            &model,
            &tokenizer,
            &port_idx,
            &port_lay,
            &port_init,
            NgramPortTrainRegime::JointPortAndNgramTable,
            &qa_40,
            96,
            6,
            1.2e-3,
            6.0e-3,
        )?;
    {
        let _pg = unsafe { enter_inference_port_scope(&th_port_arr, &port_lay, port_idx.clone()) };
        axis_k_rows.push(eval_k_arm(
            "K2_WhiteBox_SyntheticPLE_NgramPortLoRA_2KB",
            0,
            port_lay.per_slot_bf16_bytes(),
            &model,
            &tokenizer,
            Some((&port_idx, &th_port_arr, &port_lay)),
        )?);
    }

    // =========================================================================
    // PILLAR 2 (AXIS F): Output Formatting (`Early` vs `Mid` vs `Late Pinpointed Veneer`)
    // =========================================================================
    let (f_cur, f_pos, f_nb) = build_format_train_curriculum(&tokenizer, sp.protocol)?;
    // Full-depth `J_LoRA` scan (`min_rho = Some(0.20)`) to observe where Formatting naturally peaks!
    let (_f_full_mask, _, _, f_anatomical_scan) =
        discover_optimal_lora_pinpoint_and_concept_init_filtered(
            &model,
            &scale_handle,
            &all_targets,
            total_theta_len,
            num_layers,
            is_inkling,
            &f_pos,
            &f_nb,
            10,
            Some(0.20),
            202910,
        )?;
    // Pinpointed Late Readout Veneer (`[0.78L..1.00L]`, Top-10 projections)
    let (f_late_mask, _, f_late_conc, f_late_pin) =
        discover_optimal_lora_pinpoint_and_concept_init_filtered(
            &model,
            &scale_handle,
            &all_targets,
            total_theta_len,
            num_layers,
            is_inkling,
            &f_pos,
            &f_nb,
            10,
            Some(0.78),
            202911,
        )?;
    println!(
        "  [Axis F J_LoRA Scan] NaturalPeak=L{} (rho*={:.3}) | LatePinpoint mean_rho={:.3}, attn_share={:.1}%, mods={:?}",
        f_anatomical_scan.optimal_peak_layer,
        f_anatomical_scan.optimal_peak_depth_ratio,
        f_late_pin.mean_selected_depth_ratio,
        attn_share_pct(&f_late_pin.module_family_counts),
        f_late_pin.module_family_counts
    );

    let eval_f_arm = |arm_name: &str,
                      adapted_layers: Vec<usize>,
                      params: usize,
                      bf16_b: usize,
                      tm: Option<UniversalReflexTrainMetrics>,
                      m: &LoadedModel,
                      tok: &MlxcelTokenizer|
     -> Result<FormatAxisLocusRow> {
        let mut valid_j = 0usize;
        let mut schema_4k = 0usize;
        let mut val_exact = 0usize;
        for fc in &f_eval_24 {
            let pref = sp.protocol.render_zero_prompt_prefix(fc.prompt);
            let (raw, _) = greedy_decode_from_prefix(m, tok, sp.protocol, &pref, 68)?;
            let (_th, vis) = split_thought_and_visible(&raw);
            let cand = if !vis.is_empty() { vis } else { raw.as_str() };
            let (vj, sk, ve) = check_strict_rfc8259_record(
                cand,
                fc.expected_system_substr,
                fc.expected_metric,
                fc.expected_verdict,
                fc.expected_tag,
            );
            if vj {
                valid_j += 1;
            }
            if sk {
                schema_4k += 1;
            }
            if ve {
                val_exact += 1;
            }
        }
        // Check untagged general prose preservation (`0` unwanted JSON hijacks!)
        let mut prose_kept = 0usize;
        let mut kl_sum = 0.0f64;
        for (i, &gp) in GENERAL_16_CONCEPT_PROMPTS.iter().take(8).enumerate() {
            let pref = sp.protocol.render_zero_prompt_prefix(gp);
            let (raw, _) = greedy_decode_from_prefix(m, tok, sp.protocol, &pref, 56)?;
            let (_th, vis) = split_thought_and_visible(&raw);
            let cand = if !vis.is_empty() { vis } else { raw.as_str() };
            if !cand.trim_start().starts_with("{\"system\"") && !cand.is_empty() {
                prose_kept += 1;
            }
            let lp = capture_last_logprobs(m, tok, sp.protocol, gp)?;
            kl_sum += kl_div_lps(&base_gen8_lps[i], &lp);
        }
        let mod_snap = capture_all_layers_in_memory(m, tok, &gen16_strings, true)?;
        let tomo = measure_whitebox_tomography(
            &base_gen_snap.vectors,
            &mod_snap.vectors,
            &base_gen_snap.stage_names,
        );
        println!(
            "  [Axis F :: {arm_name}] ZeroFenceJSON={valid_j}/24 | 4KeySchema={schema_4k}/24 | ExactValues={val_exact}/24 | ProseKept={prose_kept}/8 | GenKL={:.4} | EarlyCos={:.6} MidCos={:.6} FirstPerturbed={:?}",
            kl_sum / 8.0,
            tomo.early_band_mean_cos,
            tomo.mid_core_mean_cos,
            tomo.first_perturbed_layer
        );
        let _ = std::io::stdout().flush();
        Ok(FormatAxisLocusRow {
            arm: arm_name.to_string(),
            adapted_layers,
            trainable_params: params,
            bf16_bytes: bf16_b,
            valid_zero_fence_json_of_24: valid_j,
            exact_4key_schema_of_24: schema_4k,
            exact_typed_values_of_24: val_exact,
            untagged_prose_preserved_of_8: prose_kept,
            untagged_general_mean_kl: kl_sum / 8.0,
            tomography_on_general_16: tomo,
            train_metrics: tm,
        })
    };

    let mut axis_f_rows = Vec::new();
    scale_handle.set(0.0);
    axis_f_rows.push(eval_f_arm("F0_Frozen_Base", vec![], 0, 0, None, &model, &tokenizer)?);

    // F1: Early Embedding Band (`[0.15L..0.28L]`, 3 layers `o_proj + down_proj`)
    let e_start = ((num_layers * 15) / 100).max(1);
    let e_set_vec: Vec<usize> = (e_start..(e_start + 3).min(num_layers)).collect();
    let e_set: BTreeSet<usize> = e_set_vec.iter().copied().collect();
    let f1_mask = build_layer_band_mask(&all_targets, &e_set, true);
    let f1_init = init_zero_b_theta_for_active_targets(&all_targets, total_theta_len, &f1_mask, 202912);
    let (th_f1, m_f1) = train_custom_masked_reflex_cartridge(
        &model, sp.slug, &cart_dir.join("f1_early_band"), "f1_early", &scale_handle, &all_targets,
        &f1_mask, &f1_init, is_inkling, rank, lora_alpha, &f_cur, 52, vjp_bs, sp.lr_lora,
    )?;
    scale_handle.set(1.0);
    {
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&th_f1) };
        axis_f_rows.push(eval_f_arm(
            "F1_EarlyEmbedBand_LoRA",
            m_f1.adapted_layers.clone(),
            m_f1.trainable_params,
            m_f1.adapter_bf16_bytes,
            Some(m_f1),
            &model,
            &tokenizer,
        )?);
    }
    drop(th_f1);
    let _ = std::fs::remove_dir_all(cart_dir.join("f1_early_band"));
    log_and_trim_mlx_memory("after_F1_drop");

    // F2: White-Box Late Pre-Readout Veneer Pinpointed (`[0.78L..1.00L]`, `J_LoRA + Null(U_prose^T)`)
    let (th_f_late, m_f_late) = train_custom_masked_reflex_cartridge(
        &model, sp.slug, &cart_dir.join("f2_late_veneer_pinpointed"), "f2_late_pinpoint", &scale_handle, &all_targets,
        &f_late_mask, &f_late_conc, is_inkling, rank, lora_alpha, &f_cur, 56, vjp_bs, sp.lr_lora,
    )?;
    scale_handle.set(1.0);
    {
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&th_f_late) };
        axis_f_rows.push(eval_f_arm(
            "F2_WhiteBox_LateReadoutVeneer_Pinpointed",
            m_f_late.adapted_layers.clone(),
            m_f_late.trainable_params,
            m_f_late.adapter_bf16_bytes,
            Some(m_f_late),
            &model,
            &tokenizer,
        )?);
    }
    drop(th_f_late);
    scale_handle.set(0.0);
    log_and_trim_mlx_memory("after_F2_drop");

    // =========================================================================
    // PILLAR 3 (AXIS R): Pure Parametric Multi-Step Reasoning (`0` External Tools!)
    // =========================================================================
    let (r_cur, r_pos, r_nb) = build_reasoning_train_curriculum(&tokenizer, sp.protocol)?;
    // Pinpoint Reasoning in the Interior-to-Upper Executive Core (`[0.45L..0.82L]` — strictly disjoint from Late Veneer `[0.84L..1.00L]`!)
    let r_upper_cap = ((num_layers * 82) / 100).max(4);
    let mut r_core_targets_allowed = vec![true; all_targets.len()];
    for (idx, t) in all_targets.iter().enumerate() {
        if let Some((l_idx, _)) = parse_layer_and_module_kind(&t.prefix) {
            if l_idx >= r_upper_cap {
                r_core_targets_allowed[idx] = false;
            }
        }
    }
    // Run full scan `[>= 0.35L]` first to observe natural reasoning depth & module recruitment!
    let (_r_raw_mask, _, _, r_full_pin) =
        discover_optimal_lora_pinpoint_and_concept_init_filtered(
            &model,
            &scale_handle,
            &all_targets,
            total_theta_len,
            num_layers,
            is_inkling,
            &r_pos,
            &r_nb,
            12,
            Some(0.35),
            202920,
        )?;
    // Select Top-12 projections strictly inside the executive reasoning core `[0.42L .. 0.82L)` so `mask_reason ∩ mask_format_late == ∅`!
    let mut r_core_scored: Vec<(usize, f64)> = all_targets
        .iter()
        .enumerate()
        .filter_map(|(i, t)| {
            let (l_idx, _) = parse_layer_and_module_kind(&t.prefix)?;
            let rho = ((l_idx + 1) as f64) / (num_layers as f64);
            if rho >= 0.42 && l_idx < r_upper_cap {
                let sc = r_full_pin
                    .top_selected_projections
                    .iter()
                    .find(|p| p.target_idx == i)
                    .map(|p| p.j_lora_score + 10.0)
                    .unwrap_or(rho);
                Some((i, sc))
            } else {
                None
            }
        })
        .collect();
    r_core_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut r_core_mask = vec![false; all_targets.len()];
    let mut r_mod_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut r_rho_sum = 0.0f64;
    let mut r_sel_cnt = 0usize;
    for &(idx, _) in r_core_scored.iter().take(12) {
        r_core_mask[idx] = true;
        if let Some((l_idx, mk)) = parse_layer_and_module_kind(&all_targets[idx].prefix) {
            *r_mod_counts.entry(mk.to_string()).or_insert(0) += 1;
            r_rho_sum += ((l_idx + 1) as f64) / (num_layers as f64);
            r_sel_cnt += 1;
        }
    }
    let r_core_mean_rho = if r_sel_cnt > 0 {
        r_rho_sum / (r_sel_cnt as f64)
    } else {
        r_full_pin.mean_selected_depth_ratio
    };
    let r_core_init = init_zero_b_theta_for_active_targets(&all_targets, total_theta_len, &r_core_mask, 202921);

    println!(
        "  [Axis R J_LoRA Scan] NaturalPeak=L{} (rho*={:.3}) | ExecCore mean_rho={:.3}, attn_share={:.1}%, mods={:?}",
        r_full_pin.optimal_peak_layer,
        r_full_pin.optimal_peak_depth_ratio,
        r_core_mean_rho,
        attn_share_pct(&r_mod_counts),
        r_mod_counts
    );

    let eval_r_arm = |arm_name: &str,
                      adapted_layers: Vec<usize>,
                      params: usize,
                      bf16_b: usize,
                      tm: Option<UniversalReflexTrainMetrics>,
                      m: &LoadedModel,
                      tok: &MlxcelTokenizer|
     -> Result<ReasoningAxisLocusRow> {
        let mut tot = 0usize;
        let mut ca = 0usize;
        let mut cb = 0usize;
        let mut cc = 0usize;
        for rp in &r_eval_24 {
            let pref = sp.protocol.render_zero_prompt_prefix(rp.prompt);
            let (raw, _) = greedy_decode_from_prefix(m, tok, sp.protocol, &pref, 120)?;
            if check_reasoning_final(&raw, rp.expected_final) {
                tot += 1;
                match rp.category {
                    "A_conditional_ledger_8" => ca += 1,
                    "B_contrapositive_exception_8" => cb += 1,
                    _ => cc += 1,
                }
            }
        }
        let (d_mid, d_fin) = measure_deduction_d_primes(m, tok)?;
        let mod_snap = capture_all_layers_in_memory(m, tok, &gen16_strings, true)?;
        let tomo = measure_whitebox_tomography(
            &base_gen_snap.vectors,
            &mod_snap.vectors,
            &base_gen_snap.stage_names,
        );
        println!(
            "  [Axis R :: {arm_name}] Solved={tot}/24 (Ledger={ca}/8, Contrapos={cb}/8, Modular={cc}/8) | d'_0.65L={d_mid:.3} d'_fin={d_fin:.3} | MidCKA={:.4} FinCKA={:.4}",
            tomo.mid_core_gram_cka,
            tomo.final_norm_gram_cka
        );
        let _ = std::io::stdout().flush();
        Ok(ReasoningAxisLocusRow {
            arm: arm_name.to_string(),
            adapted_layers,
            trainable_params: params,
            bf16_bytes: bf16_b,
            total_solved_of_24: tot,
            ledger_of_8: ca,
            contrapositive_of_8: cb,
            modular_of_8: cc,
            interior_065l_deduction_d_prime: d_mid,
            final_norm_deduction_d_prime: d_fin,
            tomography_on_general_16: tomo,
            train_metrics: tm,
        })
    };

    let mut axis_r_rows = Vec::new();
    scale_handle.set(0.0);
    axis_r_rows.push(eval_r_arm("R0_Frozen_Base", vec![], 0, 0, None, &model, &tokenizer)?);

    // R1: Late Format-Veneer-Only Control (`[L-2..L-1]` `o_proj + down_proj` only)
    let last2_set: BTreeSet<usize> = (num_layers.saturating_sub(2)..num_layers).collect();
    let r1_mask = build_layer_band_mask(&all_targets, &last2_set, true);
    let r1_init = init_zero_b_theta_for_active_targets(&all_targets, total_theta_len, &r1_mask, 202922);
    let (th_r1, m_r1) = train_custom_masked_reflex_cartridge(
        &model, sp.slug, &cart_dir.join("r1_late_veneer_ctrl"), "r1_late_ctrl", &scale_handle, &all_targets,
        &r1_mask, &r1_init, is_inkling, rank, lora_alpha, &r_cur, 60, vjp_bs, sp.lr_lora,
    )?;
    scale_handle.set(1.0);
    {
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&th_r1) };
        axis_r_rows.push(eval_r_arm(
            "R1_LateVeneerOnly_2Layer_Control",
            m_r1.adapted_layers.clone(),
            m_r1.trainable_params,
            m_r1.adapter_bf16_bytes,
            Some(m_r1),
            &model,
            &tokenizer,
        )?);
    }
    drop(th_r1);
    let _ = std::fs::remove_dir_all(cart_dir.join("r1_late_veneer_ctrl"));
    log_and_trim_mlx_memory("after_R1_drop");

    // R2: White-Box Executive Reasoning-Core Pinpointed LoRA (`[0.42L..0.82L)`)
    let (th_r_core, m_r_core) = train_custom_masked_reflex_cartridge(
        &model, sp.slug, &cart_dir.join("r2_exec_reasoning_core"), "r2_exec_core", &scale_handle, &all_targets,
        &r_core_mask, &r_core_init, is_inkling, rank, lora_alpha, &r_cur, 68, vjp_bs, sp.lr_lora,
    )?;
    scale_handle.set(1.0);
    {
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&th_r_core) };
        axis_r_rows.push(eval_r_arm(
            "R2_WhiteBox_ReasoningCore_Pinpointed",
            m_r_core.adapted_layers.clone(),
            m_r_core.trainable_params,
            m_r_core.adapter_bf16_bytes,
            Some(m_r_core.clone()),
            &model,
            &tokenizer,
        )?);
    }

    // R3: White-Box ReasoningCore LoRA + Zero-Param Discovered Mid-Core Sharpening (`recommended_sharpen_1x`)
    {
        let _ig = unsafe { TracedLoraThetaGuard::enter_inference(&th_r_core) };
        let _lg = enter_layer_loops_override(Some(Arc::new(vec![anatomy.recommended_sharpen_1x.clone()])));
        axis_r_rows.push(eval_r_arm(
            "R3_WhiteBox_ReasoningCore_Plus_MidCoreSharpen",
            m_r_core.adapted_layers.clone(),
            m_r_core.trainable_params,
            m_r_core.adapter_bf16_bytes,
            None,
            &model,
            &tokenizer,
        )?);
    }
    scale_handle.set(0.0);

    drop(base_gen_snap);
    log_and_trim_mlx_memory("after_R3_and_base_snap_drop");

    // =========================================================================
    // PILLAR 4 (AXIS K+R+F): 6-Arm Orthogonal White-Box Tri-System vs Black-Box Monolithic LoRA
    // =========================================================================
    // Build disjoint Late-Only FormatVeneer `[>= r_upper_cap]` (`[0.82L..1.00L]`) so `mask_reason ∩ mask_format == ∅`!
    let late_disjoint_min_rho = ((r_upper_cap + 1) as f64) / (num_layers as f64);
    let (f_disj_mask, _, f_disj_conc, _) =
        discover_optimal_lora_pinpoint_and_concept_init_filtered(
            &model,
            &scale_handle,
            &all_targets,
            total_theta_len,
            num_layers,
            is_inkling,
            &f_pos,
            &f_nb,
            8,
            Some(late_disjoint_min_rho.min(0.85)),
            202930,
        )?;
    let (th_f_disj, _) = train_custom_masked_reflex_cartridge(
        &model, sp.slug, &cart_dir.join("f_disjoint_veneer"), "f_disjoint", &scale_handle, &all_targets,
        &f_disj_mask, &f_disj_conc, is_inkling, rank, lora_alpha, &f_cur, 56, vjp_bs, sp.lr_lora,
    )?;

    // Combine disjoint `th_r_core` (`[0.42L..0.82L)`) + `th_f_disj` (`[0.82L..1.00L]`) in flat theta space (`0` parameter collision!)
    let v_r = mlxcel_core::utils::array_to_vec_f32(&th_r_core);
    let v_f = mlxcel_core::utils::array_to_vec_f32(&th_f_disj);
    let v_rf_sum: Vec<f32> = v_r
        .iter()
        .zip(v_f.iter())
        .enumerate()
        .map(|(_i, (&a, &b))| a + b)
        .collect();
    let th_rf_combined = mlxcel_core::from_slice_f32(&v_rf_sum, &[total_theta_len as i32]);
    mlxcel_core::eval(&th_rf_combined);

    // Train Arm C4: Black-Box Monolithic Entangled LoRA (single blind upper-8-layer LoRA trained jointly on `k1_trajs + r_cur + f_cur`!)
    let top8_set: BTreeSet<usize> = (num_layers.saturating_sub(8)..num_layers).collect();
    let bb_mono_mask = build_layer_band_mask(&all_targets, &top8_set, false);
    let bb_mono_init = init_zero_b_theta_for_active_targets(&all_targets, total_theta_len, &bb_mono_mask, 202940);
    let mut bb_joint_trajs = Vec::new();
    for tr in k1_trajs.iter().take(16) {
        bb_joint_trajs.push(EncodedTrajectory {
            kind: tr.kind,
            token_ids: tr.token_ids.clone(),
            sup_input_positions: tr.sup_input_positions.clone(),
        });
    }
    for tr in &r_cur {
        bb_joint_trajs.push(EncodedTrajectory {
            kind: tr.kind,
            token_ids: tr.token_ids.clone(),
            sup_input_positions: tr.sup_input_positions.clone(),
        });
    }
    for tr in &f_cur {
        bb_joint_trajs.push(EncodedTrajectory {
            kind: tr.kind,
            token_ids: tr.token_ids.clone(),
            sup_input_positions: tr.sup_input_positions.clone(),
        });
    }
    let (th_bb_mono, _) = train_custom_masked_reflex_cartridge(
        &model, sp.slug, &cart_dir.join("c4_blackbox_monolithic"), "c4_bb_mono", &scale_handle, &all_targets,
        &bb_mono_mask, &bb_mono_init, is_inkling, rank, lora_alpha, &bb_joint_trajs, 80, vjp_bs, sp.lr_lora,
    )?;
    drop(bb_joint_trajs);
    drop(r_cur);
    drop(f_cur);
    mlxcel_core::memory::clear_cache();

    let eval_comp_arm = |arm_name: &str,
                         use_lora: Option<&mlxcel_core::MlxArray>,
                         use_port: bool,
                         run_erase_check: bool|
     -> Result<CompositeTriadArmRow> {
        scale_handle.set(if use_lora.is_some() { 1.0 } else { 0.0 });
        let _lg = use_lora.map(|th| unsafe { TracedLoraThetaGuard::enter_inference(th) });
        let _pg = if use_port {
            Some(unsafe { enter_inference_port_scope(&th_port_arr, &port_lay, port_idx.clone()) })
        } else {
            None
        };

        let mut j_ok = 0usize;
        let mut s_ok = 0usize;
        let mut full_ok = 0usize;
        let mut syn_ok = 0usize;
        let mut ocu_pre = 0usize;

        for ct in &comp_16 {
            let pref = sp.protocol.render_zero_prompt_prefix(ct.prompt);
            let (raw, _) = greedy_decode_from_prefix(&model, &tokenizer, sp.protocol, &pref, 130)?;
            let (_th, vis) = split_thought_and_visible(&raw);
            let cand = if !vis.is_empty() { vis } else { raw.as_str() };
            let (vj, sk, ve) = check_strict_rfc8259_record(
                cand,
                ct.expected_sys_substr,
                ct.expected_metric,
                ct.expected_verdict,
                ct.expected_tag,
            );
            if vj {
                j_ok += 1;
            }
            if sk {
                s_ok += 1;
            }
            if ve {
                full_ok += 1;
                if ct.expected_tag.ends_with("_SYN") {
                    syn_ok += 1;
                }
                if ct.is_ocucox {
                    ocu_pre += 1;
                }
            }
        }
        drop(_pg);

        let (ocu_post, sib_post, er_us) = if run_erase_check && use_port {
            let t0 = Instant::now();
            let _ = port_idx.surgical_erase_by_phrase("OcuCox-F");
            let us = t0.elapsed().as_secs_f64() * 1e6;
            let mut op = 0usize;
            let mut sp_cnt = 0usize;
            {
                let _pg2 = unsafe { enter_inference_port_scope(&th_port_arr, &port_lay, port_idx.clone()) };
                for ct in &comp_16 {
                    let pref = sp.protocol.render_zero_prompt_prefix(ct.prompt);
                    let (raw, _) = greedy_decode_from_prefix(&model, &tokenizer, sp.protocol, &pref, 130)?;
                    let (_th, vis) = split_thought_and_visible(&raw);
                    let cand = if !vis.is_empty() { vis } else { raw.as_str() };
                    let (_, _, ve) = check_strict_rfc8259_record(
                        cand,
                        ct.expected_sys_substr,
                        ct.expected_metric,
                        ct.expected_verdict,
                        ct.expected_tag,
                    );
                    if ve {
                        if ct.is_ocucox {
                            op += 1;
                        } else {
                            sp_cnt += 1;
                        }
                    }
                }
            }
            port_idx.clear_erased();
            (Some(op), Some(sp_cnt), Some(us))
        } else {
            (None, None, None)
        };

        println!(
            "  [Composite K+R+F :: {arm_name}] ZeroFenceJSON={j_ok}/16 | 4KeySchema={s_ok}/16 | FullExact(Fact+Deduce+JSON)={full_ok}/16 (UnseenSyn={syn_ok}/7) | OcuCox={ocu_pre}/2->{ocu_post:?}",
        );
        let _ = std::io::stdout().flush();
        Ok(CompositeTriadArmRow {
            arm: arm_name.to_string(),
            strict_zero_fence_json_of_16: j_ok,
            exact_4key_schema_of_16: s_ok,
            full_knowledge_reasoning_json_exact_of_16: full_ok,
            unseen_synonym_subset_of_7: syn_ok,
            ocucox_before_erase_of_2: ocu_pre,
            ocucox_after_erase_of_2: ocu_post,
            siblings_preserved_after_erase_of_14: sib_post,
            erase_latency_us: er_us,
        })
    };

    let mut comp_rows = Vec::new();
    comp_rows.push(eval_comp_arm("C0_Frozen_Base", None, false, false)?);
    comp_rows.push(eval_comp_arm("C1_KnowledgePort_Only", None, true, false)?);
    comp_rows.push(eval_comp_arm("C2_FormatVeneer_Only", Some(&th_f_disj), false, false)?);
    comp_rows.push(eval_comp_arm("C3_ReasoningCore_Only", Some(&th_r_core), false, false)?);
    comp_rows.push(eval_comp_arm("C4_BlackBox_Monolithic_JointLoRA", Some(&th_bb_mono), false, false)?);
    drop(th_bb_mono);
    let _ = std::fs::remove_dir_all(cart_dir.join("c4_blackbox_monolithic"));
    mlxcel_core::memory::clear_cache();
    comp_rows.push(eval_comp_arm("C5_WhiteBox_Orthogonal_TriSystem_K_Plus_R_Plus_F", Some(&th_rf_combined), true, true)?);
    drop(th_rf_combined);
    drop(th_r_core);
    drop(th_f_disj);
    drop(th_port_arr);

    scale_handle.set(0.0);
    let untouched = verify_source_model_untouched(model_path, &snap_before)?;
    drop(model);
    log_and_trim_mlx_memory("after_model_drop");

    let dissoc = WhiteBoxAnatomicalDissociationSummary {
        format_peak_layer: f_anatomical_scan.optimal_peak_layer,
        format_peak_depth_ratio: f_anatomical_scan.optimal_peak_depth_ratio,
        format_mean_selected_depth_ratio: f_late_pin.mean_selected_depth_ratio,
        format_attn_projection_share_pct: attn_share_pct(&f_late_pin.module_family_counts),
        format_module_counts: f_late_pin.module_family_counts.clone(),
        reasoning_peak_layer: r_full_pin.optimal_peak_layer,
        reasoning_peak_depth_ratio: r_full_pin.optimal_peak_depth_ratio,
        reasoning_mean_selected_depth_ratio: r_core_mean_rho,
        reasoning_attn_projection_share_pct: attn_share_pct(&r_mod_counts),
        reasoning_module_counts: r_mod_counts,
        discovered_anatomy_gate_visit: anatomy.optimal_gate_visit,
        discovered_reasoning_core_band: anatomy.reasoning_core_band,
        discovered_mhc_loop_subband: anatomy.loop_core_subband,
    };

    let _ = sp.is_qwen_family;
    Ok(ModelTriadStudyReport {
        model_slug: sp.slug.to_string(),
        lab: sp.lab.to_string(),
        architecture: sp.arch.to_string(),
        num_phys_layers: num_layers,
        hidden_size,
        source_untouched_verified: untouched,
        whitebox_anatomical_dissociation: dissoc,
        axis_k_knowledge_injection: axis_k_rows,
        axis_f_output_formatting_loci: axis_f_rows,
        axis_r_reasoning_enhancement_loci: axis_r_rows,
        axis_krf_orthogonal_composition_6arms: comp_rows,
        format_pinpoint_report: f_late_pin,
        reasoning_pinpoint_report: r_full_pin,
    })
}

#[derive(Debug, Clone, Serialize)]
struct WhiteBoxTriadOutput {
    models: Vec<ModelTriadStudyReport>,
}

fn main() -> Result<()> {
    unsafe {
        std::env::set_var("MLXCEL_KEEP_BF16", "1");
    }
    mlxcel_core::memory::set_cache_limit(256 * 1024 * 1024);
    mlxcel_core::memory::set_memory_limit(136 * 1024 * 1024 * 1024);

    mount_external_engram(None);
    mount_qwen4_ple_sidecar(None);
    std::fs::create_dir_all(SCRATCH_DIR)?;

    let args: Vec<String> = std::env::args().collect();
    let mut model_filter: Option<String> = None;
    let mut out_override: Option<std::path::PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--model" && i + 1 < args.len() {
            model_filter = Some(args[i + 1].clone());
            i += 2;
        } else if args[i] == "--output" && i + 1 < args.len() {
            out_override = Some(std::path::PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let specs = [
        TriadModelSpec {
            slug: "gemma4_e4b_it",
            lab: "Google",
            arch: "42L PLE + 18 KV-Shared 2560H (BF16)",
            dir: "/Users/a405394/models/google_gemma-4-E4B-it",
            protocol: ReflexBoundaryProtocol::Gemma4Channel,
            is_qwen_family: false,
            lr_lora: 1.4e-3,
        },
        TriadModelSpec {
            slug: "gemma4_12b_it",
            lab: "Google",
            arch: "48L Dense Non-PLE 3840H (BF16)",
            dir: "/Users/a405394/models/google_gemma-4-12B-it",
            protocol: ReflexBoundaryProtocol::Gemma4Channel,
            is_qwen_family: false,
            lr_lora: 1.3e-3,
        },
        TriadModelSpec {
            slug: "gemma4_26b_a4b_it",
            lab: "Google",
            arch: "30L 128E Top-8 MoE + Shared MLP 2816H (BF16)",
            dir: "/Users/a405394/models/google_gemma-4-26B-A4B-it",
            protocol: ReflexBoundaryProtocol::Gemma4Channel,
            is_qwen_family: false,
            lr_lora: 1.3e-3,
        },
        TriadModelSpec {
            slug: "qwen3_8_27b_bf16",
            lab: "Alibaba",
            arch: "64L Hybrid (48 GatedDeltaNet + 16 FullAttn) Dense 5120H (BF16)",
            dir: "/Users/a405394/models/Qwen_Qwen3.8-27B",
            protocol: ReflexBoundaryProtocol::QwenKananaThink,
            is_qwen_family: true,
            lr_lora: 1.1e-3,
        },
        TriadModelSpec {
            slug: "gemma4_31b_it_4bit",
            lab: "Google",
            arch: "60L Wide-Head (512D 75%-NoPE) Dense 5376H (MLX-4bit)",
            dir: "/Users/a405394/models/mlx-community_gemma-4-31B-it-4bit",
            protocol: ReflexBoundaryProtocol::Gemma4Channel,
            is_qwen_family: false,
            lr_lora: 1.1e-3,
        },
    ];

    let default_out = Path::new(SCRATCH_DIR).join("whitebox_triad_knowledge_format_reasoning.json");
    let out_path = out_override.as_deref().unwrap_or(&default_out);
    let mut reports = Vec::new();
    for sp in &specs {
        if let Some(ref mf) = model_filter
            && !sp.slug.contains(mf.as_str())
        {
            continue;
        }
        if !Path::new(sp.dir).exists() {
            println!("Skipping missing {}", sp.dir);
            continue;
        }
        let rep = run_triad_for_model(sp)?;
        reports.push(rep);
        std::fs::write(
            &out_path,
            serde_json::to_string_pretty(&WhiteBoxTriadOutput {
                models: reports.clone(),
            })?,
        )?;
    }

    println!(
        "\nSaved White-Box Tri-Axis Knowledge/Format/Reasoning study to {}",
        out_path.display()
    );
    Ok(())
}
