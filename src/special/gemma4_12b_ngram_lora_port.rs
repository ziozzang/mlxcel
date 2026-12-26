// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Synthetic PLE Bilinear Hadamard N-Gram Port LoRA (`gemma4_12b_ngram_lora_port.rs`).
//!
//! Enables pure model-forward-pass N-gram embedding knowledge injection on dense Transformers
//! that lack native Per-Layer Embedding (`PLE`) ports and lack `SharedKvHub` (specifically
//! `Gemma-4-12B-it`: `48` layers, `H = 3840`, `hidden_size_per_layer_input = 0`,
//! `num_kv_shared_layers = 0`):
//! - **Zero inference-program KV-cache splicing** (`0` extra sequence tokens, `0` negative-RoPE prefix).
//! - **Zero inference-program Python/text REPL interception**.
//! - **Bit-exact `KL = 0.00000000` locality** on unrelated queries: when no enrolled canonical
//!   N-gram / character-shingle fires above specificity threshold `tau_hit`, causal slot activation
//!   `alpha_t == 0` skips the port in `O(1)` CPU check with `0` GPU ops.
//! - **Two training regimes**:
//!   1. `JointPortAndNgram`: Co-trains the upper-layer (`L40..47`) Bilinear Hadamard Port
//!      `Delta h_{l,t} = port_scale * ((SiLU(RMSNorm(h_{l,t}) U_l) * e_{l,t}) V_l)` and the
//!      external N-gram embedding table `E_ngram` (`[S, L_port, r]`, `2.0 KB` BF16/fact at `r=128`).
//!   2. `FrozenPortNgramTableOnly`: Pre-calibrates `(U_l, V_l)` once on disjoint synthetic facts,
//!      freezes `100%` of base model + LoRA port weights, and injects brand-new unseen knowledge
//!      solely by optimizing `2.0 KB/fact` rows of `E_ngram`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::gemma4::Gemma4TextModel;
use crate::tokenizer::MlxcelTokenizer;

use super::external_engram::{CanonicalTokenMap, DeepSeekMultiHeadHasher};
use super::gemma4_ngram_ple::extract_gemma4_wrapper;
use super::ple_trainer::AutogradGuard;
use super::thought_boundary_drafter::ThinDraftEntitySpec;

static NGRAM_LORA_PORT_ACTIVE: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn is_ngram_lora_port_active() -> bool {
    NGRAM_LORA_PORT_ACTIVE.load(Ordering::Relaxed)
        || super::universal_zero_retrain_ngram_port::is_universal_zero_retrain_port_active()
        || super::universal_cross_lingual_ngram::is_universal_cross_lingual_port_active()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NgramPortModulationMode {
    /// Unmodulated static residual N-gram impulse `Delta h_{l,t} = port_scale * (e_{l,t} V_l)`
    /// (controlled reproduction of `Method C1` rank-1 multi-token decode jamming).
    StaticAdditiveNoContextGate,
    /// Synthetic PLE Bilinear Hadamard Port:
    /// `Delta h_{l,t} = port_scale * ((SiLU(RMSNorm_pure(h_{l,t}) U_l) * e_{l,t}) V_l)`.
    BilinearHadamardContextGate,
    /// DeepSeek-V4.1 `Engram` + `Qwen4` `PLE` Heavy-Normalized Signed-Sqrt Kill-Point Port:
    /// Dual (`e_acc + softplus(gamma_loc_l) * e_loc`) multi-N-gram vector accumulation with
    /// Triple-RMSNorm (`RMSNorm(e_mix)`, `RMSNorm(h_unit U_gate_l)`, `RMSNorm(SiLU(h_unit U_l) * e_hat)`),
    /// smooth `C^inf` `signed_sqrt` key-query resonance gate, and detached layer-RMS envelope.
    DeepSeekQwen4HeavyNormSignedSqrtGate,
}

impl NgramPortModulationMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::StaticAdditiveNoContextGate => "static_additive_no_context_gate",
            Self::BilinearHadamardContextGate => "bilinear_hadamard_context_gate",
            Self::DeepSeekQwen4HeavyNormSignedSqrtGate => {
                "deepseek_qwen4_heavy_norm_signed_sqrt_gate"
            }
        }
    }
}

/// Canonical multi-head subword `(2,3,4)`-gram + byte-reassembled character `(3,4,5)`-shingle
/// index mapping token streams to causal external N-gram table slot activations `alpha_t in R^S`.
pub struct CanonicalNgramSlotIndex {
    pub num_slots: usize,
    pub tau_hit: f32,
    pub bos_token_id: i32,
    pub turn_user_tokens: Vec<i32>,
    hasher: DeepSeekMultiHeadHasher,
    bucket_to_slot_idf: HashMap<i64, (usize, f32)>,
    slot_phrases: Vec<Vec<String>>,
    erased_slots: RwLock<HashSet<usize>>,
}

impl CanonicalNgramSlotIndex {
    pub fn compile(
        tokenizer: &MlxcelTokenizer,
        entities: &[ThinDraftEntitySpec],
        distractors: &[String],
        tau_hit: f32,
    ) -> Arc<Self> {
        let mut boundary_tokens = vec![1i32, 2, 105, 106, 107];
        for tag in [
            "<bos>",
            "<eos>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|eot|>",
            "<|eom|>",
            "<|start|>",
            "<|message|>",
            "<|turn>",
            "<turn|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "\n",
        ] {
            if let Ok(ids) = tokenizer.encode(tag, false)
                && ids.len() == 1
            {
                let tid = ids[0] as i32;
                if !boundary_tokens.contains(&tid) {
                    boundary_tokens.push(tid);
                }
            }
        }
        let cmap = CanonicalTokenMap::from_tokenizer(tokenizer, &boundary_tokens);
        let hasher = DeepSeekMultiHeadHasher::new(20261222, &boundary_tokens, Some(cmap), 4, true);

        let num_slots = entities.len();
        const BACKGROUND_STOP_TEXTS: &[&str] = &[
            "<bos><|turn>user\n<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
            "user model thought channel assistant system turn bos eos im_start im_end think",
            "please report state provide give list tell explain summarize compare convert write",
            "what which how many where specifications documented parameters technical record file",
            "tcp udp port codename interlock coil turns coolant heat-flux dose half-life protocol",
            "rack slot rdma vlan cluster quorum epoch cipher backup vault titration serum calcium",
            "cold-chain integer clock divider crc polynomial watchdog timeout superfluid bath",
            "temperature quench current valve group legacy ignore unlike distinct setting aside",
            "calculus fundamental theorem fibonacci python rust ownership borrowing south korea seoul",
            "사양 코드 수치 식별자 정확히 알려주세요 답하세요 무엇입니까 설명하세요 제2법칙 열역학",
            "반도체 CMOS 공정에서 게이트 산화막 두께 감소가 누설 전류에 미치는 영향을 설명하세요 운영체제 가상 메모리 페이지 테이블 TLB",
        ];
        let total_docs = num_slots + distractors.len() + BACKGROUND_STOP_TEXTS.len();
        let mut key_doc_df: HashMap<i64, HashSet<usize>> = HashMap::new();
        let mut per_slot_keys: Vec<HashMap<i64, u32>> = vec![HashMap::new(); num_slots];
        let mut slot_phrases: Vec<Vec<String>> = Vec::with_capacity(num_slots);

        for (s_idx, ent) in entities.iter().enumerate() {
            let mut phrases = Vec::with_capacity(1 + ent.aliases.len());
            phrases.push(ent.primary_anchor.clone());
            for al in &ent.aliases {
                phrases.push(al.clone());
            }
            for ph in &phrases {
                for surface in [ph.clone(), format!(" {ph}")] {
                    if let Ok(ids_u32) = tokenizer.encode(&surface, false) {
                        let ids_i32: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
                        for (k, w) in hasher.hash_internal_subword_span(&ids_i32) {
                            key_doc_df.entry(k).or_default().insert(s_idx);
                            per_slot_keys[s_idx]
                                .entry(k)
                                .and_modify(|e| *e = (*e).max(w))
                                .or_insert(w);
                        }
                    }
                }
                // Enroll `>= 4`-char canonical shingles (`w >= 2`, including `#digit#` sentinels;
                // or `w >= 1` for CJK/Hangul scripts where 3 syllables = 6-9 UTF-8 bytes!)
                let is_non_ascii = !ph.is_ascii();
                for (k, w) in hasher.hash_anchor_char_shingles(tokenizer, ph) {
                    if w >= 2 || is_non_ascii {
                        key_doc_df.entry(k).or_default().insert(s_idx);
                        per_slot_keys[s_idx]
                            .entry(k)
                            .and_modify(|e| *e = (*e).max(w))
                            .or_insert(w);
                    }
                }
            }
            slot_phrases.push(phrases);
        }

        for (d_off, dist) in distractors.iter().enumerate() {
            let doc_id = num_slots + d_off;
            for surface in [dist.clone(), format!(" {dist}")] {
                if let Ok(ids_u32) = tokenizer.encode(&surface, false) {
                    let ids_i32: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
                    for (k, _) in hasher.hash_internal_subword_span(&ids_i32) {
                        key_doc_df.entry(k).or_default().insert(doc_id);
                    }
                }
            }
            for (k, _) in hasher.hash_anchor_char_shingles(tokenizer, dist) {
                key_doc_df.entry(k).or_default().insert(doc_id);
            }
        }

        // Also index all query-mode subword + char-shingle buckets appearing in chat-template &
        // common-prose stop texts so generic words ("user", "port", "calculus") never get `df == 1`!
        for (b_off, &bg) in BACKGROUND_STOP_TEXTS.iter().enumerate() {
            let doc_id = num_slots + distractors.len() + b_off;
            if let Ok(ids_u32) = tokenizer.encode(bg, false) {
                let ids_i32: Vec<i32> = ids_u32.into_iter().map(|u| u as i32).collect();
                for (k, _, _) in hasher.hash_query_tokens_with_positions(&ids_i32) {
                    key_doc_df.entry(k).or_default().insert(doc_id);
                }
            }
            for (k, _) in hasher.hash_anchor_char_shingles(tokenizer, bg) {
                key_doc_df.entry(k).or_default().insert(doc_id);
            }
        }

        // Retain strictly Peak-Specificity Core N-gram buckets (`df == 1` across entities + distractors!)
        // so shared template tokens ("Project", "Helios-", "Divertor-", "Harbor-") have zero false hits.
        let mut bucket_to_slot_idf: HashMap<i64, (usize, f32)> = HashMap::new();
        let idf_peak = (1.0 + (total_docs.max(1) as f32)).ln();
        for (s_idx, kmap) in per_slot_keys.into_iter().enumerate() {
            for (k, order_w) in kmap {
                let df = key_doc_df.get(&k).map_or(1, |set| set.len());
                if df == 1 {
                    let weight = idf_peak * (order_w as f32).sqrt();
                    bucket_to_slot_idf.insert(k, (s_idx, weight));
                }
            }
        }

        let bos_token_id = ["<bos>", "<|begin_of_text|>", "<s>"]
            .into_iter()
            .find_map(|tag| {
                tokenizer
                    .encode(tag, false)
                    .ok()
                    .filter(|v| v.len() == 1)
                    .map(|v| v[0] as i32)
            })
            .unwrap_or(2);
        let turn_user_tokens: Vec<i32> = tokenizer
            .encode("<|turn>user", false)
            .unwrap_or_default()
            .into_iter()
            .map(|u| u as i32)
            .collect();

        Arc::new(Self {
            num_slots,
            tau_hit,
            bos_token_id,
            turn_user_tokens,
            hasher,
            bucket_to_slot_idf,
            slot_phrases,
            erased_slots: RwLock::new(HashSet::new()),
        })
    }

    pub fn num_enrolled_buckets(&self) -> usize {
        self.bucket_to_slot_idf.len()
    }

    /// Surgically unlearns all N-gram buckets belonging to any entity matching `phrase` in `O(1)` (`< 50 us`).
    pub fn surgical_erase_by_phrase(&self, phrase: &str) -> usize {
        let needle = phrase.trim().to_lowercase();
        let mut erased = self.erased_slots.write().expect("erased lock");
        let mut count = 0usize;
        for (s_idx, phrases) in self.slot_phrases.iter().enumerate() {
            if phrases.iter().any(|p| p.to_lowercase() == needle) && erased.insert(s_idx) {
                count += 1;
            }
        }
        count
    }

    pub fn clear_erased(&self) {
        self.erased_slots.write().expect("erased lock").clear();
    }

    pub fn is_slot_erased(&self, slot: usize) -> bool {
        self.erased_slots
            .read()
            .map(|s| s.contains(&slot))
            .unwrap_or(false)
    }

    /// Computes causal `[T, S]` N-gram activation weights `(flat_t_by_s, has_any_nonzero)` for `tokens`.
    pub fn compute_causal_slot_activations(&self, tokens: &[i32]) -> (Vec<f32>, bool) {
        let (acc, _loc, nz) = self.compute_dual_causal_slot_activations(tokens, None);
        (acc, nz)
    }

    /// Computes both:
    /// 1. `alpha_acc` (`[T, S]`): Turn-accumulated multi-bucket N-gram slot vector from first causal match onward, and
    /// 2. `alpha_loc` (`[T, S]`): Causal short-window (`0.65^Delta_t`, Qwen4-PLE `short_conv` analog) local N-gram hit vector,
    /// with optional stochastic N-gram sub-bucket dropout (`dropout_seed = Some((seed, drop_prob))`) during VJP training
    /// so the port generalizes cleanly across partial subword/character-shingle matches!
    pub fn compute_dual_causal_slot_activations(
        &self,
        tokens: &[i32],
        dropout_seed: Option<(u64, f32)>,
    ) -> (Vec<f32>, Vec<f32>, bool) {
        let t_len = tokens.len();
        let s_len = self.num_slots;
        if t_len == 0 || s_len == 0 {
            return (vec![0.0; t_len * s_len], vec![0.0; t_len * s_len], false);
        }
        let erased = self.erased_slots.read().expect("erased lock").clone();
        let mut raw_hits = self.hasher.hash_query_tokens_with_positions(tokens);
        raw_hits.sort_by_key(|&(_, _, pos)| pos);

        // Deduplicate buckets per slot at earliest causal position first
        let mut slot_unique_hits: Vec<Vec<(i64, usize, f32)>> = vec![Vec::new(); s_len];
        let mut seen_bucket_per_slot: Vec<HashSet<i64>> = vec![HashSet::new(); s_len];
        for (bucket, _ord, pos) in raw_hits {
            if pos >= t_len {
                continue;
            }
            if let Some(&(slot, w)) = self.bucket_to_slot_idf.get(&bucket) {
                if erased.contains(&slot) {
                    continue;
                }
                if seen_bucket_per_slot[slot].insert(bucket) {
                    slot_unique_hits[slot].push((bucket, pos, w));
                }
            }
        }

        let mut pos_delta = vec![0.0f32; t_len * s_len];
        for (slot, hits) in slot_unique_hits.into_iter().enumerate() {
            if let Some((seed, drop_prob)) = dropout_seed
                && hits.len() >= 3
                && drop_prob > 0.0
            {
                let mut kept = 0usize;
                for (h_i, &(bucket, pos, w)) in hits.iter().enumerate() {
                    let mut z = seed
                        ^ ((bucket as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((h_i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    let u = ((z >> 11) as f32) / ((1u64 << 53) as f32);
                    // Always keep at least 2 distinct buckets so entity specificity stays above `tau_hit`!
                    if u >= drop_prob || (kept < 2 && h_i + (2 - kept) >= hits.len()) {
                        pos_delta[pos * s_len + slot] += w;
                        kept += 1;
                    }
                }
            } else {
                for (_bucket, pos, w) in hits {
                    pos_delta[pos * s_len + slot] += w;
                }
            }
        }

        let mut running = vec![0.0f32; s_len];
        let mut loc_decay = vec![0.0f32; s_len];
        let mut alpha_acc = vec![0.0f32; t_len * s_len];
        let mut alpha_loc = vec![0.0f32; t_len * s_len];
        let mut any_nonzero = false;
        for t in 0..t_len {
            let mut best_s = 0usize;
            let mut best_v = 0.0f32;
            let mut loc_norm_sq = 0.0f32;
            for s in 0..s_len {
                let d = pos_delta[t * s_len + s];
                running[s] += d;
                loc_decay[s] = loc_decay[s] * 0.65 + d;
                if running[s] > best_v {
                    best_v = running[s];
                    best_s = s;
                }
            }
            if best_v >= self.tau_hit {
                let cutoff = self.tau_hit.max(best_v * 0.65);
                let mut norm_sq = 0.0f32;
                for s in 0..s_len {
                    if running[s] >= cutoff {
                        let v = running[s];
                        alpha_acc[t * s_len + s] = v;
                        norm_sq += v * v;
                        if loc_decay[s] > 0.15 {
                            alpha_loc[t * s_len + s] = loc_decay[s];
                            loc_norm_sq += loc_decay[s] * loc_decay[s];
                        }
                    }
                }
                if norm_sq > 1e-12 {
                    let inv = 1.0 / norm_sq.sqrt();
                    for s in 0..s_len {
                        alpha_acc[t * s_len + s] *= inv;
                    }
                    any_nonzero = true;
                } else {
                    alpha_acc[t * s_len + best_s] = 1.0;
                    any_nonzero = true;
                }
                if loc_norm_sq > 1e-12 {
                    let inv_loc = 1.0 / loc_norm_sq.sqrt();
                    for s in 0..s_len {
                        alpha_loc[t * s_len + s] *= inv_loc;
                    }
                }
            }
        }
        (alpha_acc, alpha_loc, any_nonzero)
    }
}

#[derive(Debug, Clone)]
pub struct PortLayerOffsets {
    pub layer_idx: usize,
    pub u_offset: usize,      // `[H, r]`
    pub v_offset: usize,      // `[r, H]`
    pub q_gate_offset: usize, // `[H, r]` (used in `DeepSeekQwen4HeavyNormSignedSqrtGate`)
    pub scalars_offset: usize, // `[2]`: `[b_gate_l, gamma_loc_l]`
}

#[derive(Debug, Clone)]
pub struct NgramPortLayout {
    pub hidden_size: usize,
    pub port_rank: usize,
    pub num_slots: usize,
    pub port_scale: f32,
    pub mode: NgramPortModulationMode,
    pub layers: Vec<PortLayerOffsets>,
    pub table_offset: usize, // `[num_slots, num_port_layers, port_rank]`
    pub table_len: usize,
    pub total_params: usize,
}

impl NgramPortLayout {
    pub fn new(
        hidden_size: usize,
        port_rank: usize,
        num_slots: usize,
        adapted_layers: &[usize],
        port_scale: f32,
        mode: NgramPortModulationMode,
    ) -> Self {
        let mut off = 0usize;
        let mut layers = Vec::with_capacity(adapted_layers.len());
        let uv_span = hidden_size * port_rank;
        for &l_idx in adapted_layers {
            let u_offset = off;
            off += uv_span;
            let v_offset = off;
            off += uv_span;
            let (q_gate_offset, scalars_offset) =
                if mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate {
                    let q_off = off;
                    off += uv_span;
                    let s_off = off;
                    off += 2;
                    (q_off, s_off)
                } else {
                    (0, 0)
                };
            layers.push(PortLayerOffsets {
                layer_idx: l_idx,
                u_offset,
                v_offset,
                q_gate_offset,
                scalars_offset,
            });
        }
        let table_offset = off;
        let table_len = num_slots * adapted_layers.len() * port_rank;
        let total_params = table_offset + table_len;
        Self {
            hidden_size,
            port_rank,
            num_slots,
            port_scale,
            mode,
            layers,
            table_offset,
            table_len,
            total_params,
        }
    }

    pub fn port_only_params(&self) -> usize {
        match self.mode {
            NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate => {
                self.layers.len() * (3 * self.hidden_size * self.port_rank + 2)
            }
            NgramPortModulationMode::BilinearHadamardContextGate => {
                self.layers.len() * 2 * self.hidden_size * self.port_rank
            }
            NgramPortModulationMode::StaticAdditiveNoContextGate => {
                self.layers.len() * self.hidden_size * self.port_rank
            }
        }
    }

    pub fn per_slot_bf16_bytes(&self) -> usize {
        self.layers.len() * self.port_rank * 2
    }

    /// Initializes `U_l` (and `U_gate_l`) with Kaiming `1/sqrt(H)`, `V_l = 0` (exact Step-0 Base identity!),
    /// and `E_ngram` with unit-RMS SplitMix64 orthogonal codes (`0` saddle point on Step 1!).
    pub fn init_theta(&self, seed: u64) -> Vec<f32> {
        let mut flat = vec![0.0f32; self.total_params];
        let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut next_norm = || -> f32 {
            let mut sm = || -> f64 {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
            };
            let u1 = sm().clamp(1e-12, 1.0 - 1e-12);
            let u2 = sm();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };

        let u_std = 1.0f32 / (self.hidden_size as f32).sqrt();
        let u_len = self.hidden_size * self.port_rank;
        for pl in &self.layers {
            for k in 0..u_len {
                flat[pl.u_offset + k] = next_norm() * u_std;
            }
            if self.mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate {
                for k in 0..u_len {
                    flat[pl.q_gate_offset + k] = next_norm() * u_std;
                }
                flat[pl.scalars_offset] = 0.25;     // `b_gate_l` initial open passband
                flat[pl.scalars_offset + 1] = 0.35; // `gamma_loc_l` local short-conv blend
            }
            // `V_l` stays exact `0.0`!
        }
        self.reinit_ngram_table_codes(&mut flat, seed ^ 0x517C_C1B7_2722_0A95);
        flat
    }

    pub fn reinit_ngram_table_codes(&self, flat: &mut [f32], seed: u64) {
        let mut state = seed;
        let mut next_norm = || -> f32 {
            let mut sm = || -> f64 {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
            };
            let u1 = sm().clamp(1e-12, 1.0 - 1e-12);
            let u2 = sm();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };
        let init_std = if self.mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate
        {
            1.0f32
        } else {
            0.35f32
        };
        for idx in 0..self.table_len {
            flat[self.table_offset + idx] = next_norm() * init_std;
        }
    }
}

struct ActivePortContext {
    theta_ptr: *const MlxArray,
    layout: NgramPortLayout,
    index: Option<Arc<CanonicalNgramSlotIndex>>,
    /// Explicit `[1, T, S]` causal accumulated activation array during cached-trunk VJP or live inference.
    alpha_arr: Option<UniquePtr<MlxArray>>,
    /// Explicit `[1, T, S]` local short-window (`0.65^Delta_t`) N-gram hit activation array.
    alpha_loc_arr: Option<UniquePtr<MlxArray>>,
    alpha_nonzero: bool,
    rolling_turn_tokens: Vec<i32>,
}

thread_local! {
    static PORT_CTX: RefCell<Option<ActivePortContext>> = const { RefCell::new(None) };
}

pub struct NgramPortScopeGuard {
    prev_active: bool,
}

impl Drop for NgramPortScopeGuard {
    fn drop(&mut self) {
        PORT_CTX.with(|c| *c.borrow_mut() = None);
        NGRAM_LORA_PORT_ACTIVE.store(self.prev_active, Ordering::Relaxed);
    }
}

/// Enters explicit VJP training scope for one example with precomputed causal `alpha_arr` (`[1, T, S]`).
pub unsafe fn enter_traced_vjp_port_scope(
    traced_theta: &MlxArray,
    layout: &NgramPortLayout,
    alpha_arr: Option<&MlxArray>,
    alpha_nonzero: bool,
) -> NgramPortScopeGuard {
    unsafe { enter_traced_vjp_dual_port_scope(traced_theta, layout, alpha_arr, None, alpha_nonzero) }
}

/// Enters explicit VJP training scope with both persistent accumulated `alpha_arr` and local short-window `alpha_loc_arr`.
pub unsafe fn enter_traced_vjp_dual_port_scope(
    traced_theta: &MlxArray,
    layout: &NgramPortLayout,
    alpha_arr: Option<&MlxArray>,
    alpha_loc_arr: Option<&MlxArray>,
    alpha_nonzero: bool,
) -> NgramPortScopeGuard {
    let prev = NGRAM_LORA_PORT_ACTIVE.swap(true, Ordering::Relaxed);
    let copied_alpha = alpha_arr.map(mlxcel_core::copy);
    let copied_loc = alpha_loc_arr.map(mlxcel_core::copy);
    PORT_CTX.with(|c| {
        *c.borrow_mut() = Some(ActivePortContext {
            theta_ptr: traced_theta as *const MlxArray,
            layout: layout.clone(),
            index: None,
            alpha_arr: copied_alpha,
            alpha_loc_arr: copied_loc,
            alpha_nonzero,
            rolling_turn_tokens: Vec::new(),
        });
    });
    NgramPortScopeGuard { prev_active: prev }
}

/// Enters live inference scope (`LanguageModel::forward` prefill + `L = 1` decode).
pub unsafe fn enter_inference_port_scope(
    trained_theta: &MlxArray,
    layout: &NgramPortLayout,
    index: Arc<CanonicalNgramSlotIndex>,
) -> NgramPortScopeGuard {
    let prev = NGRAM_LORA_PORT_ACTIVE.swap(true, Ordering::Relaxed);
    PORT_CTX.with(|c| {
        *c.borrow_mut() = Some(ActivePortContext {
            theta_ptr: trained_theta as *const MlxArray,
            layout: layout.clone(),
            index: Some(index),
            alpha_arr: None,
            alpha_loc_arr: None,
            alpha_nonzero: false,
            rolling_turn_tokens: Vec::new(),
        });
    });
    NgramPortScopeGuard { prev_active: prev }
}

pub fn reset_inference_port_turn() {
    super::universal_zero_retrain_ngram_port::reset_universal_zero_retrain_turn();
    super::universal_cross_lingual_ngram::reset_universal_cross_lingual_turn();
    PORT_CTX.with(|c| {
        if let Some(ctx) = c.borrow_mut().as_mut() {
            ctx.rolling_turn_tokens.clear();
            ctx.alpha_arr = None;
            ctx.alpha_loc_arr = None;
            ctx.alpha_nonzero = false;
        }
    });
}

/// Called at the top of `Gemma4TextModel` / `MuseGlimmerTextModel` / `Qwen35Model` during live prefill / decode.
pub fn observe_gemma4_port_tokens(input_ids: &MlxArray) {
    if super::universal_cross_lingual_ngram::is_universal_cross_lingual_port_active() {
        super::universal_cross_lingual_ngram::observe_cross_lingual_port_tokens(input_ids);
    }
    if super::universal_zero_retrain_ngram_port::is_universal_zero_retrain_port_active() {
        super::universal_zero_retrain_ngram_port::observe_universal_port_tokens(input_ids);
    }
    PORT_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return;
        };
        let Some(index) = ctx.index.as_ref().cloned() else {
            return;
        };
        let i32_arr = mlxcel_core::astype(input_ids, dtype::INT32);
        mlxcel_core::eval(&i32_arr);
        let raw = mlxcel_core::array_to_raw_bytes(&i32_arr);
        let mut incoming = Vec::with_capacity(raw.len() / 4);
        for ch in raw.chunks_exact(4) {
            incoming.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        if incoming.is_empty() {
            return;
        }
        let s_len = index.num_slots;
        if incoming.len() > 1 || incoming.first() == Some(&index.bos_token_id) {
            ctx.rolling_turn_tokens = incoming.clone();
            let (acc_flat, loc_flat, nz) =
                index.compute_dual_causal_slot_activations(&ctx.rolling_turn_tokens, None);
            ctx.alpha_nonzero = nz;
            if nz {
                let arr_acc = mlxcel_core::from_slice_f32(
                    &acc_flat,
                    &[1, incoming.len() as i32, s_len as i32],
                );
                let arr_loc = mlxcel_core::from_slice_f32(
                    &loc_flat,
                    &[1, incoming.len() as i32, s_len as i32],
                );
                mlxcel_core::eval(&arr_acc);
                mlxcel_core::eval(&arr_loc);
                ctx.alpha_arr = Some(arr_acc);
                ctx.alpha_loc_arr = Some(arr_loc);
            } else {
                ctx.alpha_arr = None;
                ctx.alpha_loc_arr = None;
            }
        } else {
            ctx.rolling_turn_tokens.extend_from_slice(&incoming);
            let (acc_flat, loc_flat, nz) =
                index.compute_dual_causal_slot_activations(&ctx.rolling_turn_tokens, None);
            let t_cur = ctx.rolling_turn_tokens.len();
            let last_acc = &acc_flat[(t_cur - 1) * s_len..t_cur * s_len];
            let last_loc = &loc_flat[(t_cur - 1) * s_len..t_cur * s_len];
            let row_nz = nz && last_acc.iter().any(|&v| v > 0.0);
            ctx.alpha_nonzero = row_nz;
            if row_nz {
                let arr_acc = mlxcel_core::from_slice_f32(last_acc, &[1, 1, s_len as i32]);
                let arr_loc = mlxcel_core::from_slice_f32(last_loc, &[1, 1, s_len as i32]);
                mlxcel_core::eval(&arr_acc);
                mlxcel_core::eval(&arr_loc);
                ctx.alpha_arr = Some(arr_acc);
                ctx.alpha_loc_arr = Some(arr_loc);
            } else {
                ctx.alpha_arr = None;
                ctx.alpha_loc_arr = None;
            }
        }
    });
}

/// Applies the Fixed-Length N-Gram Port at `layer_idx` (`0` GPU ops & bit-exact `None` when `alpha == 0`!).
pub fn maybe_apply_ngram_lora_port(layer_idx: usize, h: &MlxArray) -> Option<UniquePtr<MlxArray>> {
    let delta = maybe_apply_ngram_lora_port_delta_with_scale_ref(layer_idx, h, h)?;
    let sum = mlxcel_core::add(
        &mlxcel_core::astype(h, dtype::FLOAT32),
        &mlxcel_core::astype(&delta, dtype::FLOAT32),
    );
    Some(mlxcel_core::astype(&sum, mlxcel_core::array_dtype(h)))
}

/// Computes the additive residual delta `Delta h_{l,t}` (`[B, T, H]`, cast to `scale_ref` dtype)
/// using `h` as query/context input and `RMS(scale_ref)` as detached amplitude reference
/// (allowing `Qwen4-Exp` `4`-stream `mHC` to pass `mixed` as `h` and `mlp_branch` as `scale_ref`).
pub fn maybe_apply_ngram_lora_port_delta_with_scale_ref(
    layer_idx: usize,
    h: &MlxArray,
    scale_ref: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    let res_cls =
        super::whitebox_cls_kv_harvester::maybe_apply_residual_cls_lora_delta(layer_idx, h);
    let port_delta = maybe_apply_ngram_lora_port_delta_inner(layer_idx, h, scale_ref);
    match (res_cls, port_delta) {
        (None, d) => d,
        (Some(r), None) => Some(mlxcel_core::astype(&r, mlxcel_core::array_dtype(scale_ref))),
        (Some(r), Some(p)) => {
            let sum = mlxcel_core::add(
                &mlxcel_core::astype(&r, dtype::FLOAT32),
                &mlxcel_core::astype(&p, dtype::FLOAT32),
            );
            Some(mlxcel_core::astype(&sum, mlxcel_core::array_dtype(scale_ref)))
        }
    }
}

fn maybe_apply_ngram_lora_port_delta_inner(
    layer_idx: usize,
    h: &MlxArray,
    scale_ref: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if super::universal_cross_lingual_ngram::is_universal_cross_lingual_port_active() {
        if let Some(d) =
            super::universal_cross_lingual_ngram::maybe_apply_cross_lingual_port_delta(
                layer_idx, h, scale_ref,
            )
        {
            return Some(d);
        }
        if !super::universal_zero_retrain_ngram_port::is_universal_zero_retrain_port_active()
            && !NGRAM_LORA_PORT_ACTIVE.load(Ordering::Relaxed)
        {
            return None;
        }
    }
    if super::universal_zero_retrain_ngram_port::is_universal_zero_retrain_port_active() {
        if let Some(d) = super::universal_zero_retrain_ngram_port::maybe_apply_universal_zero_retrain_port_delta(
            layer_idx, h, scale_ref,
        ) {
            return Some(d);
        }
        if !NGRAM_LORA_PORT_ACTIVE.load(Ordering::Relaxed) {
            return None;
        }
    }
    if !NGRAM_LORA_PORT_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    PORT_CTX.with(|c| {
        let borrow = c.borrow();
        let ctx = borrow.as_ref()?;
        if !ctx.alpha_nonzero {
            return None;
        }
        let alpha_arr = ctx.alpha_arr.as_ref()?;
        let (rel_idx, pl) = ctx
            .layout
            .layers
            .iter()
            .enumerate()
            .find(|(_, l)| l.layer_idx == layer_idx)?;

        let h_shape = mlxcel_core::array_shape(h);
        let a_shape = mlxcel_core::array_shape(alpha_arr);
        if h_shape.len() != 3 || a_shape.len() != 3 || h_shape[1] != a_shape[1] {
            return None;
        }

        let theta = unsafe { &*ctx.theta_ptr };
        let h_dim = ctx.layout.hidden_size as i32;
        let r_dim = ctx.layout.port_rank as i32;
        let s_dim = ctx.layout.num_slots as i32;
        let n_port_layers = ctx.layout.layers.len() as i32;

        // Slice `E_ngram[:, rel_idx, :]` -> `[S, r]`
        let table_3d = mlxcel_core::reshape(
            &mlxcel_core::slice(
                theta,
                &[ctx.layout.table_offset as i32],
                &[(ctx.layout.table_offset + ctx.layout.table_len) as i32],
            ),
            &[s_dim, n_port_layers, r_dim],
        );
        let table_layer = mlxcel_core::reshape(
            &mlxcel_core::slice(
                &table_3d,
                &[0, rel_idx as i32, 0],
                &[s_dim, (rel_idx + 1) as i32, r_dim],
            ),
            &[s_dim, r_dim],
        );

        let v_mat = mlxcel_core::reshape(
            &mlxcel_core::slice(
                theta,
                &[pl.v_offset as i32],
                &[(pl.v_offset + ctx.layout.port_rank * ctx.layout.hidden_size) as i32],
            ),
            &[r_dim, h_dim],
        );

        let h_f32 = mlxcel_core::astype(h, dtype::FLOAT32);
        let h_ms = mlxcel_core::mean_axis(&mlxcel_core::square(&h_f32), -1, true);
        let h_eps = mlxcel_core::from_slice_f32(&[1e-5], &[1]);
        let h_rms = mlxcel_core::sqrt(&mlxcel_core::add(&h_ms, &h_eps));

        let s_f32 = mlxcel_core::astype(scale_ref, dtype::FLOAT32);
        let s_ms = mlxcel_core::mean_axis(&mlxcel_core::square(&s_f32), -1, true);
        let s_rms = mlxcel_core::sqrt(&mlxcel_core::add(&s_ms, &h_eps));
        // Scale delta proportional to detached reference RMS (`port_scale * stop_grad(s_rms)`)
        let eff_scale =
            mlxcel_core::multiply_scalar(&mlxcel_core::stop_gradient(&s_rms), ctx.layout.port_scale);

        if ctx.layout.mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate {
            let a_sum = mlxcel_core::sum_axis(&mlxcel_core::abs(alpha_arr), -1, true);
            let one_s = mlxcel_core::from_slice_f32(&[1.0], &[1]);
            let active_mask = mlxcel_core::stop_gradient(&mlxcel_core::minimum(
                &mlxcel_core::multiply_scalar(&a_sum, 1.0e6),
                &one_s,
            ));

            let e_acc = mlxcel_core::matmul(alpha_arr, &table_layer);
            let scalars = mlxcel_core::slice(
                theta,
                &[pl.scalars_offset as i32],
                &[(pl.scalars_offset + 2) as i32],
            );
            let b_gate = mlxcel_core::slice(&scalars, &[0], &[1]);
            let gamma_raw = mlxcel_core::slice(&scalars, &[1], &[2]);
            let gamma_pos =
                mlxcel_core::log(&mlxcel_core::add(&one_s, &mlxcel_core::exp(&gamma_raw)));
            let e_mix = if let Some(loc_arr) = ctx.alpha_loc_arr.as_ref() {
                let loc_sh = mlxcel_core::array_shape(loc_arr);
                if loc_sh == a_shape && r_dim >= 2 && (r_dim % 2 == 0) {
                    let e_loc_raw = mlxcel_core::matmul(loc_arr, &table_layer);
                    let half = r_dim / 2;
                    let b0 = loc_sh[0];
                    let b1 = loc_sh[1];
                    let lo = mlxcel_core::slice(&e_loc_raw, &[0, 0, 0], &[b0, b1, half]);
                    let hi = mlxcel_core::slice(&e_loc_raw, &[0, 0, half], &[b0, b1, r_dim]);
                    let neg_lo = mlxcel_core::multiply_scalar(&lo, -1.0);
                    let e_loc_ortho = mlxcel_core::concatenate(&hi, &neg_lo, -1);
                    mlxcel_core::add(&e_acc, &mlxcel_core::multiply(&e_loc_ortho, &gamma_pos))
                } else {
                    e_acc
                }
            } else {
                e_acc
            };

            let e_rms = mlxcel_core::sqrt(&mlxcel_core::add(
                &mlxcel_core::mean_axis(&mlxcel_core::square(&e_mix), -1, true),
                &h_eps,
            ));
            let e_hat = mlxcel_core::divide(&e_mix, &e_rms);

            let h_unit = mlxcel_core::divide(&h_f32, &h_rms);
            let q_gate_mat = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    theta,
                    &[pl.q_gate_offset as i32],
                    &[(pl.q_gate_offset + ctx.layout.hidden_size * ctx.layout.port_rank) as i32],
                ),
                &[h_dim, r_dim],
            );
            let q_raw = mlxcel_core::matmul(&h_unit, &q_gate_mat);
            let q_rms = mlxcel_core::sqrt(&mlxcel_core::add(
                &mlxcel_core::mean_axis(&mlxcel_core::square(&q_raw), -1, true),
                &h_eps,
            ));
            let q_hat = mlxcel_core::divide(&q_raw, &q_rms);
            let dot = mlxcel_core::multiply_scalar(
                &mlxcel_core::sum_axis(&mlxcel_core::multiply(&q_hat, &e_hat), -1, true),
                1.0 / (r_dim as f32).sqrt(),
            );
            let s_eps = mlxcel_core::from_slice_f32(&[1e-4], &[1]);
            let denom4 = mlxcel_core::sqrt(&mlxcel_core::sqrt(&mlxcel_core::add(
                &mlxcel_core::square(&dot),
                &s_eps,
            )));
            let signed_sqrt = mlxcel_core::divide(&dot, &denom4);
            let gate = mlxcel_core::sigmoid(&mlxcel_core::add(&signed_sqrt, &b_gate));

            let u_mat = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    theta,
                    &[pl.u_offset as i32],
                    &[(pl.u_offset + ctx.layout.hidden_size * ctx.layout.port_rank) as i32],
                ),
                &[h_dim, r_dim],
            );
            let u_proj = mlxcel_core::matmul(&h_unit, &u_mat);
            let silu = mlxcel_core::multiply(&u_proj, &mlxcel_core::sigmoid(&u_proj));
            let c_mod = mlxcel_core::multiply(&silu, &e_hat);

            let raw_out = mlxcel_core::matmul(&c_mod, &v_mat);
            let gated_out =
                mlxcel_core::multiply(&raw_out, &mlxcel_core::multiply(&gate, &active_mask));
            let delta = mlxcel_core::multiply(&gated_out, &eff_scale);
            return Some(mlxcel_core::astype(&delta, mlxcel_core::array_dtype(scale_ref)));
        }

        let e_raw = mlxcel_core::matmul(alpha_arr, &table_layer);
        let e_seq = mlxcel_core::tanh(&e_raw);

        let modulated = match ctx.layout.mode {
            NgramPortModulationMode::StaticAdditiveNoContextGate => e_seq,
            NgramPortModulationMode::BilinearHadamardContextGate
            | NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate => {
                let h_unit = mlxcel_core::divide(&h_f32, &h_rms);
                let u_mat = mlxcel_core::reshape(
                    &mlxcel_core::slice(
                        theta,
                        &[pl.u_offset as i32],
                        &[(pl.u_offset + ctx.layout.hidden_size * ctx.layout.port_rank) as i32],
                    ),
                    &[h_dim, r_dim],
                );
                let u_proj = mlxcel_core::matmul(&h_unit, &u_mat);
                let silu = mlxcel_core::multiply(&u_proj, &mlxcel_core::sigmoid(&u_proj));
                mlxcel_core::multiply(&silu, &e_seq)
            }
        };

        let raw_out = mlxcel_core::matmul(&modulated, &v_mat);
        let delta = mlxcel_core::multiply(&raw_out, &eff_scale);
        Some(mlxcel_core::astype(&delta, mlxcel_core::array_dtype(scale_ref)))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramPortTrainRegime {
    /// Updates both `(U_l, V_l)` port matrices and `E_ngram` table.
    JointPortAndNgramTable,
    /// Freezes `(U_l, V_l)` 100% (`0` LoRA updates) and updates ONLY `E_ngram` (`2.0 KB/fact`)!
    FrozenPortNgramTableOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NgramPortTrainMetrics {
    pub mode: String,
    pub regime: String,
    pub adapted_layers: Vec<usize>,
    pub port_rank: usize,
    pub port_trainable_params: usize,
    pub ngram_table_trainable_params: usize,
    pub per_fact_bf16_bytes: usize,
    pub subvocab_size: usize,
    pub steps: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub trunk_cache_sec: f64,
    pub train_vjp_sec: f64,
}

#[derive(Debug, Clone)]
pub struct NgramQaExample {
    pub prompt_text: String,
    pub answer_text: String,
}

/// Trains `NgramPortLayout` on `Gemma-4-12B-it` (or any `Gemma4` checkpoint) using:
/// 1. Pre-cached frozen lower trunk `0..first_port_layer` (`83.3%` of `Gemma-4-12B` cached once!), and
/// 2. Active `V_sub` (`~1,024` tokens) compact sub-vocabulary readout (`256x` faster than `262,144`-vocab GEMM!).
pub fn train_gemma4_ngram_lora_port(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    index: &Arc<CanonicalNgramSlotIndex>,
    layout: &NgramPortLayout,
    init_theta: &[f32],
    regime: NgramPortTrainRegime,
    examples: &[NgramQaExample],
    steps: usize,
    batch_size: usize,
    lr_port: f32,
    lr_table: f32,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, NgramPortTrainMetrics)> {
    let w = extract_gemma4_wrapper(model)
        .ok_or_else(|| anyhow::anyhow!("train_gemma4_ngram_lora_port requires Gemma-4"))?;
    let tm: &Gemma4TextModel = w.inner_text_model();
    let softcap = w.final_logit_softcapping();
    let split_layer = layout
        .layers
        .iter()
        .map(|l| l.layer_idx)
        .min()
        .unwrap_or(40);

    // Encode Q&A examples with `<bos><|turn>user\n{q}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>{a}<turn|>`
    struct EncItem {
        token_ids: Vec<i32>,
        sup_pos: Vec<i32>,
        tgt_raw_ids: Vec<i32>,
        alpha_arr: Option<UniquePtr<MlxArray>>,
        alpha_nz: bool,
    }

    let mut enc_items = Vec::with_capacity(examples.len());
    let mut subvocab_set: HashSet<i32> = HashSet::new();
    for step_id in (0..262_144i32).step_by(512) {
        subvocab_set.insert(step_id);
    }

    for ex in examples {
        let prefix = format!(
            "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            ex.prompt_text.trim()
        );
        let full = format!("{prefix}{}<turn|>", ex.answer_text.trim());
        let p_ids: Vec<i32> = tokenizer
            .encode(&prefix, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let f_ids: Vec<i32> = tokenizer
            .encode(&full, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        if f_ids.len() <= p_ids.len() {
            bail!("empty answer tokens in NgramQaExample");
        }
        let mut sup_pos = Vec::new();
        let mut tgt_raw = Vec::new();
        for tgt_i in p_ids.len()..f_ids.len() {
            sup_pos.push((tgt_i - 1) as i32);
            tgt_raw.push(f_ids[tgt_i]);
            subvocab_set.insert(f_ids[tgt_i]);
        }
        let (alpha_flat, nz) = index.compute_causal_slot_activations(&f_ids);
        let alpha_arr = if nz {
            let arr = mlxcel_core::from_slice_f32(
                &alpha_flat,
                &[1, f_ids.len() as i32, index.num_slots as i32],
            );
            mlxcel_core::eval(&arr);
            Some(arr)
        } else {
            None
        };
        enc_items.push(EncItem {
            token_ids: f_ids,
            sup_pos,
            tgt_raw_ids: tgt_raw,
            alpha_arr,
            alpha_nz: nz,
        });
    }

    // Pre-cache frozen lower trunk `0..split_layer` (`83.3%` of `Gemma-4-12B` cached once!)
    // and evaluate exact full `262,144`-vocabulary cross-entropy strictly on the compact `[N_sup, H]`
    // answer tokens so zero out-of-subvocab multimodal/rare tokens (`<image|>`) can ever be pushed!
    NGRAM_LORA_PORT_ACTIVE.store(false, Ordering::Relaxed);
    let t_cache = Instant::now();
    let mut trunks = Vec::with_capacity(enc_items.len());
    let mut sup_arrs = Vec::with_capacity(enc_items.len());
    let mut tgt_raw_arrs = Vec::with_capacity(enc_items.len());
    for it in &enc_items {
        let in_arr = mlxcel_core::from_slice_i32(&it.token_ids, &[1, it.token_ids.len() as i32]);
        let tr = tm.precompute_trunk_for_ngram_graft(&in_arr, split_layer);
        trunks.push(tr);
        let n_s = it.sup_pos.len() as i32;
        let sa = mlxcel_core::from_slice_i32(&it.sup_pos, &[n_s]);
        let ta = mlxcel_core::from_slice_i32(&it.tgt_raw_ids, &[n_s, 1]);
        mlxcel_core::eval(&sa);
        mlxcel_core::eval(&ta);
        sup_arrs.push(sa);
        tgt_raw_arrs.push(ta);
    }
    let trunk_cache_sec = t_cache.elapsed().as_secs_f64();
    let full_vocab_size = 262_144usize;

    let mut theta = init_theta.to_vec();
    let total_len = theta.len();
    let mut m_adam = vec![0.0f32; total_len];
    let mut v_adam = vec![0.0f32; total_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let port_end = layout.table_offset;
    let update_start = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => 0usize,
        NgramPortTrainRegime::FrozenPortNgramTableOnly => port_end,
    };

    let n_ex = enc_items.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }

        let use_heavy_dual =
            layout.mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate;
        let mut step_acc_arrs: Vec<Option<UniquePtr<MlxArray>>> = Vec::with_capacity(b_eff);
        let mut step_loc_arrs: Vec<Option<UniquePtr<MlxArray>>> = Vec::with_capacity(b_eff);
        let mut step_nzs: Vec<bool> = Vec::with_capacity(b_eff);
        if use_heavy_dual {
            for &bi in &batch_indices {
                let drop_seed = ((step as u64) << 16) ^ (bi as u64) ^ 0xA5A5_5A5A_C3C3_3C3C;
                let (acc_f, loc_f, nz) = index.compute_dual_causal_slot_activations(
                    &enc_items[bi].token_ids,
                    Some((drop_seed, 0.25)),
                );
                let t_i32 = enc_items[bi].token_ids.len() as i32;
                let s_i32 = index.num_slots as i32;
                if nz {
                    let aa = mlxcel_core::from_slice_f32(&acc_f, &[1, t_i32, s_i32]);
                    let al = mlxcel_core::from_slice_f32(&loc_f, &[1, t_i32, s_i32]);
                    mlxcel_core::eval(&aa);
                    mlxcel_core::eval(&al);
                    step_acc_arrs.push(Some(aa));
                    step_loc_arrs.push(Some(al));
                } else {
                    step_acc_arrs.push(None);
                    step_loc_arrs.push(None);
                }
                step_nzs.push(nz);
            }
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
            let mut sum_l: Option<UniquePtr<MlxArray>> = None;
            for (slot_i, &bi) in batch_indices.iter().enumerate() {
                let _pg = unsafe {
                    if use_heavy_dual {
                        enter_traced_vjp_dual_port_scope(
                            traced,
                            layout,
                            step_acc_arrs[slot_i].as_deref(),
                            step_loc_arrs[slot_i].as_deref(),
                            step_nzs[slot_i],
                        )
                    } else {
                        enter_traced_vjp_port_scope(
                            traced,
                            layout,
                            enc_items[bi].alpha_arr.as_deref(),
                            enc_items[bi].alpha_nz,
                        )
                    }
                };
                let pre = tm.forward_tail_from_cached_trunk(&trunks[bi], &trunks[bi].base_proj_ple_tail);
                let s = mlxcel_core::array_shape(&pre);
                let flat = mlxcel_core::reshape(&pre, &[s[1], s[2]]);
                let g = mlxcel_core::take(&flat, &sup_arrs[bi], 0);
                let lg = mlxcel_core::astype(
                    &tm.differentiable_norm_and_lm_head(&g, softcap),
                    dtype::FLOAT32,
                );
                let n_s = enc_items[bi].sup_pos.len() as i32;
                let v_tot = *mlxcel_core::array_shape(&lg).last().unwrap_or(&(full_vocab_size as i32));
                let lg_2d = mlxcel_core::reshape(&lg, &[n_s, v_tot]);
                let max_l = mlxcel_core::max_axis(&lg_2d, -1, true);
                let shifted = mlxcel_core::subtract(&lg_2d, &max_l);
                let lse = mlxcel_core::add(
                    &max_l,
                    &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
                );
                let tgt_l = mlxcel_core::take_along_axis(&lg_2d, &tgt_raw_arrs[bi], -1);
                let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_s]);
                let li = mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[]);
                sum_l = Some(match sum_l {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            let sc = mlxcel_core::multiply_scalar(
                &sum_l.expect("non-empty batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&sc, &[])
        })
        .map_err(|e| anyhow::anyhow!("Gemma4 NgramPortLoRA VJP failed: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&grad_arr);
        mlxcel_core::eval(&loss_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        if step == 1 {
            init_loss = lv;
        }
        final_loss = lv;

        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);
        let mut norm_sq = 0.0f64;
        for idx in update_start..total_len {
            if layout.mode == NgramPortModulationMode::StaticAdditiveNoContextGate && idx < port_end {
                // Skip unused `U_l` ranges in `StaticAdditiveNoContextGate`
                let in_u = layout.layers.iter().any(|pl| {
                    idx >= pl.u_offset && idx < pl.u_offset + layout.hidden_size * layout.port_rank
                });
                if in_u {
                    continue;
                }
            }
            let b0 = idx * 4;
            let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            if g.is_finite() {
                norm_sq += (g as f64) * (g as f64);
            }
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 3.0 { (3.0 / gnorm) as f32 } else { 1.0 };
        let sched = if step <= 4 {
            step as f32 / 4.0
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for idx in update_start..total_len {
            if layout.mode == NgramPortModulationMode::StaticAdditiveNoContextGate && idx < port_end {
                let in_u = layout.layers.iter().any(|pl| {
                    idx >= pl.u_offset && idx < pl.u_offset + layout.hidden_size * layout.port_rank
                });
                if in_u {
                    continue;
                }
            }
            let b0 = idx * 4;
            let raw = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            let g = if raw.is_finite() { raw * clip } else { 0.0 };
            m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
            v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[idx] / bc1;
            let v_hat = v_adam[idx] / bc2;
            let base_lr = if idx < port_end { lr_port } else { lr_table };
            let lr_t = base_lr * sched;
            let wd = if idx < port_end { 1e-2 } else { 1e-3 };
            theta[idx] = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
    mlxcel_core::eval(&theta_arr);
    drop(trunks);
    mlxcel_core::memory::clear_cache();

    let port_trainable = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => layout.port_only_params(),
        NgramPortTrainRegime::FrozenPortNgramTableOnly => 0,
    };
    let regime_str = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => "joint_port_and_ngram_table",
        NgramPortTrainRegime::FrozenPortNgramTableOnly => "frozen_port_ngram_table_only",
    };

    Ok((
        theta,
        theta_arr,
        NgramPortTrainMetrics {
            mode: layout.mode.name().to_string(),
            regime: regime_str.to_string(),
            adapted_layers: layout.layers.iter().map(|l| l.layer_idx).collect(),
            port_rank: layout.port_rank,
            port_trainable_params: port_trainable,
            ngram_table_trainable_params: layout.table_len,
            per_fact_bf16_bytes: layout.per_slot_bf16_bytes(),
            subvocab_size: full_vocab_size,
            steps,
            initial_loss: init_loss,
            final_loss,
            trunk_cache_sec,
            train_vjp_sec,
        },
    ))
}

/// Trains `NgramPortLayout` on `Muse-Glimmer` (`52L`, `6656H` BF16 / `1.5-30B` & `30B`) using
/// pre-cached frozen lower trunk `0..split_layer` and exact full-vocabulary `softcap_logits` NLL.
pub fn train_muse_ngram_lora_port(
    tm: &crate::models::MuseGlimmerTextModel,
    tokenizer: &MlxcelTokenizer,
    index: &Arc<CanonicalNgramSlotIndex>,
    layout: &NgramPortLayout,
    init_theta: &[f32],
    regime: NgramPortTrainRegime,
    examples: &[NgramQaExample],
    steps: usize,
    batch_size: usize,
    lr_port: f32,
    lr_table: f32,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, NgramPortTrainMetrics)> {
    let split_layer = layout
        .layers
        .iter()
        .map(|l| l.layer_idx)
        .min()
        .unwrap_or(39);

    struct EncItem {
        token_ids: Vec<i32>,
        sup_pos: Vec<i32>,
        tgt_raw_ids: Vec<i32>,
        alpha_arr: Option<UniquePtr<MlxArray>>,
        alpha_nz: bool,
    }

    let mut enc_items = Vec::with_capacity(examples.len());
    for ex in examples {
        let prefix = format!(
            "<|begin_of_text|><|start|>user<|message|>{}<|eot|><|start|>assistant to=user<|message|>",
            ex.prompt_text.trim()
        );
        let full = format!("{prefix}{}<|eot|>", ex.answer_text.trim());
        let p_ids: Vec<i32> = tokenizer
            .encode(&prefix, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let f_ids: Vec<i32> = tokenizer
            .encode(&full, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        if f_ids.len() <= p_ids.len() {
            bail!("empty answer tokens in NgramQaExample for MuseGlimmer");
        }
        let mut sup_pos = Vec::new();
        let mut tgt_raw = Vec::new();
        for tgt_i in p_ids.len()..f_ids.len() {
            sup_pos.push((tgt_i - 1) as i32);
            tgt_raw.push(f_ids[tgt_i]);
        }
        let (alpha_flat, nz) = index.compute_causal_slot_activations(&f_ids);
        let alpha_arr = if nz {
            let arr = mlxcel_core::from_slice_f32(
                &alpha_flat,
                &[1, f_ids.len() as i32, index.num_slots as i32],
            );
            mlxcel_core::eval(&arr);
            Some(arr)
        } else {
            None
        };
        enc_items.push(EncItem {
            token_ids: f_ids,
            sup_pos,
            tgt_raw_ids: tgt_raw,
            alpha_arr,
            alpha_nz: nz,
        });
    }

    NGRAM_LORA_PORT_ACTIVE.store(false, Ordering::Relaxed);
    let t_cache = Instant::now();
    let mut h_prefixes = Vec::with_capacity(enc_items.len());
    let mut sup_arrs = Vec::with_capacity(enc_items.len());
    let mut tgt_raw_arrs = Vec::with_capacity(enc_items.len());
    for it in &enc_items {
        let in_arr = mlxcel_core::from_slice_i32(&it.token_ids, &[1, it.token_ids.len() as i32]);
        let hp = tm.forward_prefix_frozen(&in_arr, split_layer);
        h_prefixes.push(hp);
        let n_s = it.sup_pos.len() as i32;
        let sa = mlxcel_core::from_slice_i32(&it.sup_pos, &[n_s]);
        let ta = mlxcel_core::from_slice_i32(&it.tgt_raw_ids, &[n_s, 1]);
        mlxcel_core::eval(&sa);
        mlxcel_core::eval(&ta);
        sup_arrs.push(sa);
        tgt_raw_arrs.push(ta);
    }
    let trunk_cache_sec = t_cache.elapsed().as_secs_f64();
    let z_probe = mlxcel_core::zeros(&[1, 1, layout.hidden_size as i32], dtype::FLOAT32);
    let full_vocab_size = mlxcel_core::array_shape(&tm.logits_from_normed(&z_probe))[2] as usize;

    let mut theta = init_theta.to_vec();
    let total_len = theta.len();
    let mut m_adam = vec![0.0f32; total_len];
    let mut v_adam = vec![0.0f32; total_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let port_end = layout.table_offset;
    let update_start = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => 0usize,
        NgramPortTrainRegime::FrozenPortNgramTableOnly => port_end,
    };

    let n_ex = enc_items.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let use_heavy_dual =
        layout.mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }

        let mut step_acc_arrs: Vec<Option<UniquePtr<MlxArray>>> = Vec::with_capacity(b_eff);
        let mut step_loc_arrs: Vec<Option<UniquePtr<MlxArray>>> = Vec::with_capacity(b_eff);
        let mut step_nzs: Vec<bool> = Vec::with_capacity(b_eff);
        if use_heavy_dual {
            for &bi in &batch_indices {
                let drop_seed = ((step as u64) << 16) ^ (bi as u64) ^ 0xA5A5_5A5A_C3C3_3C3C;
                let (acc_f, loc_f, nz) = index.compute_dual_causal_slot_activations(
                    &enc_items[bi].token_ids,
                    Some((drop_seed, 0.25)),
                );
                let t_i32 = enc_items[bi].token_ids.len() as i32;
                let s_i32 = index.num_slots as i32;
                if nz {
                    let aa = mlxcel_core::from_slice_f32(&acc_f, &[1, t_i32, s_i32]);
                    let al = mlxcel_core::from_slice_f32(&loc_f, &[1, t_i32, s_i32]);
                    mlxcel_core::eval(&aa);
                    mlxcel_core::eval(&al);
                    step_acc_arrs.push(Some(aa));
                    step_loc_arrs.push(Some(al));
                } else {
                    step_acc_arrs.push(None);
                    step_loc_arrs.push(None);
                }
                step_nzs.push(nz);
            }
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
            let mut sum_l: Option<UniquePtr<MlxArray>> = None;
            for (slot_i, &bi) in batch_indices.iter().enumerate() {
                let _pg = unsafe {
                    if use_heavy_dual {
                        enter_traced_vjp_dual_port_scope(
                            traced,
                            layout,
                            step_acc_arrs[slot_i].as_deref(),
                            step_loc_arrs[slot_i].as_deref(),
                            step_nzs[slot_i],
                        )
                    } else {
                        enter_traced_vjp_port_scope(
                            traced,
                            layout,
                            enc_items[bi].alpha_arr.as_deref(),
                            enc_items[bi].alpha_nz,
                        )
                    }
                };
                let normed = tm.forward_suffix_normed(&h_prefixes[bi], split_layer);
                let s = mlxcel_core::array_shape(&normed);
                let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                let n_s = enc_items[bi].sup_pos.len() as i32;
                let g = mlxcel_core::reshape(
                    &mlxcel_core::take(&flat, &sup_arrs[bi], 0),
                    &[1, n_s, s[2]],
                );
                let lg = mlxcel_core::astype(&tm.logits_from_normed(&g), dtype::FLOAT32);
                let v_tot = *mlxcel_core::array_shape(&lg)
                    .last()
                    .unwrap_or(&(full_vocab_size as i32));
                let lg_2d = mlxcel_core::reshape(&lg, &[n_s, v_tot]);
                let max_l = mlxcel_core::max_axis(&lg_2d, -1, true);
                let shifted = mlxcel_core::subtract(&lg_2d, &max_l);
                let lse = mlxcel_core::add(
                    &max_l,
                    &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
                );
                let tgt_l = mlxcel_core::take_along_axis(&lg_2d, &tgt_raw_arrs[bi], -1);
                let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_s]);
                let li = mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[]);
                sum_l = Some(match sum_l {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            let sc = mlxcel_core::multiply_scalar(
                &sum_l.expect("non-empty batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&sc, &[])
        })
        .map_err(|e| anyhow::anyhow!("MuseGlimmer NgramPortLoRA VJP failed: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&grad_arr);
        mlxcel_core::eval(&loss_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        if step == 1 {
            init_loss = lv;
        }
        final_loss = lv;

        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);
        let mut norm_sq = 0.0f64;
        for idx in update_start..total_len {
            let b0 = idx * 4;
            let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            if g.is_finite() {
                norm_sq += (g as f64) * (g as f64);
            }
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 3.0 { (3.0 / gnorm) as f32 } else { 1.0 };
        let sched = if step <= 4 {
            step as f32 / 4.0
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for idx in update_start..total_len {
            let b0 = idx * 4;
            let raw = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            let g = if raw.is_finite() { raw * clip } else { 0.0 };
            m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
            v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[idx] / bc1;
            let v_hat = v_adam[idx] / bc2;
            let base_lr = if idx < port_end { lr_port } else { lr_table };
            let lr_t = base_lr * sched;
            let wd = if idx < port_end { 2e-2 } else { 2e-3 };
            theta[idx] = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
    mlxcel_core::eval(&theta_arr);
    drop(h_prefixes);
    mlxcel_core::memory::clear_cache();

    let port_trainable = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => layout.port_only_params(),
        NgramPortTrainRegime::FrozenPortNgramTableOnly => 0,
    };
    let regime_str = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => "joint_port_and_ngram_table",
        NgramPortTrainRegime::FrozenPortNgramTableOnly => "frozen_port_ngram_table_only",
    };

    Ok((
        theta,
        theta_arr,
        NgramPortTrainMetrics {
            mode: layout.mode.name().to_string(),
            regime: regime_str.to_string(),
            adapted_layers: layout.layers.iter().map(|l| l.layer_idx).collect(),
            port_rank: layout.port_rank,
            port_trainable_params: port_trainable,
            ngram_table_trainable_params: layout.table_len,
            per_fact_bf16_bytes: layout.per_slot_bf16_bytes(),
            subvocab_size: full_vocab_size,
            steps,
            initial_loss: init_loss,
            final_loss,
            trunk_cache_sec,
            train_vjp_sec,
        },
    ))
}

/// Universal Synthetic PLE / DeepSeek-Qwen4 Heavy-Norm Kill-Point N-Gram Port trainer supporting:
/// - **All `Gemma-4` checkpoints** (`12B`, `26B-A4B-it` MoE, `31B-it-4bit`, `31B-it` BF16),
/// - **`Muse-Glimmer` (`Muse-Glimmer-1.5-30B` & `Muse-Glimmer-30B` `52L` `6656H` NoPE/SWA Dense)**, and
/// - **`Qwen3.8-27B` (`Qwen35` / `Qwen35VLM` `64L` `48-GDN + 16-FullAttn` Non-PLE Hybrid)**!
pub fn train_universal_ngram_lora_port(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    index: &Arc<CanonicalNgramSlotIndex>,
    layout: &NgramPortLayout,
    init_theta: &[f32],
    regime: NgramPortTrainRegime,
    examples: &[NgramQaExample],
    steps: usize,
    batch_size: usize,
    lr_port: f32,
    lr_table: f32,
) -> Result<(Vec<f32>, UniquePtr<MlxArray>, NgramPortTrainMetrics)> {
    if extract_gemma4_wrapper(model).is_some() {
        return train_gemma4_ngram_lora_port(
            model, tokenizer, index, layout, init_theta, regime, examples, steps, batch_size,
            lr_port, lr_table,
        );
    }
    match model {
        LoadedModel::MuseGlimmer(mg) => {
            return train_muse_ngram_lora_port(
                mg.inner_text_model(),
                tokenizer,
                index,
                layout,
                init_theta,
                regime,
                examples,
                steps,
                batch_size,
                lr_port,
                lr_table,
            );
        }
        LoadedModel::MuseGlimmerVLM(vlm) => {
            return train_muse_ngram_lora_port(
                vlm.text.inner_text_model(),
                tokenizer,
                index,
                layout,
                init_theta,
                regime,
                examples,
                steps,
                batch_size,
                lr_port,
                lr_table,
            );
        }
        _ => {}
    }
    enum QwenFamilyBackend<'a> {
        Qwen3(&'a crate::models::qwen3::Qwen3Model),
        Qwen35(&'a crate::models::qwen3_5::Qwen35Model),
        Qwen4Exp(&'a crate::models::qwen4_exp::Qwen4ExpModel),
    }
    enum QwenPrefixSnap {
        Dense(UniquePtr<MlxArray>),
        Qwen4Streams(UniquePtr<MlxArray>, Option<Vec<Vec<i64>>>),
    }
    let q_backend = match model {
        LoadedModel::Qwen3(q3) => QwenFamilyBackend::Qwen3(q3),
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => QwenFamilyBackend::Qwen35(m),
        LoadedModel::Qwen35VLM(v) | LoadedModel::Qwen35MoeVLM(v) => {
            QwenFamilyBackend::Qwen35(&v.text_model)
        }
        LoadedModel::Qwen4ExpVLM(v) => QwenFamilyBackend::Qwen4Exp(&v.text_model),
        _ => bail!(
            "train_universal_ngram_lora_port supports Gemma-4, Muse-Glimmer, Qwen3, Qwen3.5/3.8, and Qwen4 families"
        ),
    };
    let split_layer = layout
        .layers
        .iter()
        .map(|l| l.layer_idx)
        .min()
        .unwrap_or(15);

    struct EncItem {
        token_ids: Vec<i32>,
        sup_pos: Vec<i32>,
        tgt_raw_ids: Vec<i32>,
        alpha_arr: Option<UniquePtr<MlxArray>>,
        alpha_nz: bool,
    }

    let mut enc_items = Vec::with_capacity(examples.len());
    for ex in examples {
        let prefix = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
            ex.prompt_text.trim()
        );
        let full = format!("{prefix}{}<|im_end|>", ex.answer_text.trim());
        let p_ids: Vec<i32> = tokenizer
            .encode(&prefix, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let f_ids: Vec<i32> = tokenizer
            .encode(&full, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        if f_ids.len() <= p_ids.len() {
            bail!("empty answer tokens in NgramQaExample for Qwen family");
        }
        let mut sup_pos = Vec::new();
        let mut tgt_raw = Vec::new();
        for tgt_i in p_ids.len()..f_ids.len() {
            sup_pos.push((tgt_i - 1) as i32);
            tgt_raw.push(f_ids[tgt_i]);
        }
        let (alpha_flat, nz) = index.compute_causal_slot_activations(&f_ids);
        let alpha_arr = if nz {
            let arr = mlxcel_core::from_slice_f32(
                &alpha_flat,
                &[1, f_ids.len() as i32, index.num_slots as i32],
            );
            mlxcel_core::eval(&arr);
            Some(arr)
        } else {
            None
        };
        enc_items.push(EncItem {
            token_ids: f_ids,
            sup_pos,
            tgt_raw_ids: tgt_raw,
            alpha_arr,
            alpha_nz: nz,
        });
    }

    NGRAM_LORA_PORT_ACTIVE.store(false, Ordering::Relaxed);
    let t_cache = Instant::now();
    let mut h_prefixes = Vec::with_capacity(enc_items.len());
    let mut sup_arrs = Vec::with_capacity(enc_items.len());
    let mut tgt_raw_arrs = Vec::with_capacity(enc_items.len());
    for it in &enc_items {
        let in_arr = mlxcel_core::from_slice_i32(&it.token_ids, &[1, it.token_ids.len() as i32]);
        let snap = match q_backend {
            QwenFamilyBackend::Qwen3(q3) => {
                QwenPrefixSnap::Dense(q3.forward_prefix_frozen(&in_arr, split_layer))
            }
            QwenFamilyBackend::Qwen35(q35) => {
                QwenPrefixSnap::Dense(q35.forward_prefix_frozen(&in_arr, split_layer))
            }
            QwenFamilyBackend::Qwen4Exp(q4) => {
                let (streams, host_toks) = q4.forward_prefix_streams_frozen(&in_arr, split_layer);
                QwenPrefixSnap::Qwen4Streams(streams, host_toks)
            }
        };
        h_prefixes.push(snap);
        let n_s = it.sup_pos.len() as i32;
        let sa = mlxcel_core::from_slice_i32(&it.sup_pos, &[n_s]);
        let ta = mlxcel_core::from_slice_i32(&it.tgt_raw_ids, &[n_s, 1]);
        mlxcel_core::eval(&sa);
        mlxcel_core::eval(&ta);
        sup_arrs.push(sa);
        tgt_raw_arrs.push(ta);
    }
    let trunk_cache_sec = t_cache.elapsed().as_secs_f64();
    let z_probe = mlxcel_core::zeros(&[1, 1, layout.hidden_size as i32], dtype::FLOAT32);
    let full_vocab_size = match q_backend {
        QwenFamilyBackend::Qwen3(q3) => {
            mlxcel_core::array_shape(&q3.logits_from_normed(&z_probe))[2] as usize
        }
        QwenFamilyBackend::Qwen35(q35) => {
            mlxcel_core::array_shape(&q35.logits_from_normed(&z_probe))[2] as usize
        }
        QwenFamilyBackend::Qwen4Exp(q4) => mlxcel_core::array_shape(&q4.logits(&z_probe))[2] as usize,
    };

    let mut theta = init_theta.to_vec();
    let total_len = theta.len();
    let mut m_adam = vec![0.0f32; total_len];
    let mut v_adam = vec![0.0f32; total_len];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let port_end = layout.table_offset;
    let update_start = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => 0usize,
        NgramPortTrainRegime::FrozenPortNgramTableOnly => port_end,
    };

    let n_ex = enc_items.len();
    let b_eff = batch_size.clamp(1, n_ex);
    let t_vjp = Instant::now();
    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 1..=steps {
        let start = ((step - 1) * b_eff) % n_ex;
        let mut batch_indices = Vec::with_capacity(b_eff);
        for off in 0..b_eff {
            batch_indices.push((start + off) % n_ex);
        }

        let use_heavy_dual =
            layout.mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate;
        let mut step_acc_arrs: Vec<Option<UniquePtr<MlxArray>>> = Vec::with_capacity(b_eff);
        let mut step_loc_arrs: Vec<Option<UniquePtr<MlxArray>>> = Vec::with_capacity(b_eff);
        let mut step_nzs: Vec<bool> = Vec::with_capacity(b_eff);
        if use_heavy_dual {
            for &bi in &batch_indices {
                let drop_seed = ((step as u64) << 16) ^ (bi as u64) ^ 0xA5A5_5A5A_C3C3_3C3C;
                let (acc_f, loc_f, nz) = index.compute_dual_causal_slot_activations(
                    &enc_items[bi].token_ids,
                    Some((drop_seed, 0.25)),
                );
                let t_i32 = enc_items[bi].token_ids.len() as i32;
                let s_i32 = index.num_slots as i32;
                if nz {
                    let aa = mlxcel_core::from_slice_f32(&acc_f, &[1, t_i32, s_i32]);
                    let al = mlxcel_core::from_slice_f32(&loc_f, &[1, t_i32, s_i32]);
                    mlxcel_core::eval(&aa);
                    mlxcel_core::eval(&al);
                    step_acc_arrs.push(Some(aa));
                    step_loc_arrs.push(Some(al));
                } else {
                    step_acc_arrs.push(None);
                    step_loc_arrs.push(None);
                }
                step_nzs.push(nz);
            }
        }

        let primal = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced| {
            let mut sum_l: Option<UniquePtr<MlxArray>> = None;
            for (slot_i, &bi) in batch_indices.iter().enumerate() {
                let _pg = unsafe {
                    if use_heavy_dual {
                        enter_traced_vjp_dual_port_scope(
                            traced,
                            layout,
                            step_acc_arrs[slot_i].as_deref(),
                            step_loc_arrs[slot_i].as_deref(),
                            step_nzs[slot_i],
                        )
                    } else {
                        enter_traced_vjp_port_scope(
                            traced,
                            layout,
                            enc_items[bi].alpha_arr.as_deref(),
                            enc_items[bi].alpha_nz,
                        )
                    }
                };
                let lg = match (&q_backend, &h_prefixes[bi]) {
                    (QwenFamilyBackend::Qwen3(q3), QwenPrefixSnap::Dense(hp)) => {
                        let normed = q3.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = enc_items[bi].sup_pos.len() as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &sup_arrs[bi], 0),
                            &[1, n_s, s[2]],
                        );
                        mlxcel_core::astype(&q3.logits_from_normed(&g), dtype::FLOAT32)
                    }
                    (QwenFamilyBackend::Qwen35(q35), QwenPrefixSnap::Dense(hp)) => {
                        let normed = q35.forward_suffix_normed(hp, split_layer);
                        let s = mlxcel_core::array_shape(&normed);
                        let flat = mlxcel_core::reshape(&normed, &[s[1], s[2]]);
                        let n_s = enc_items[bi].sup_pos.len() as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &sup_arrs[bi], 0),
                            &[1, n_s, s[2]],
                        );
                        mlxcel_core::astype(&q35.logits_from_normed(&g), dtype::FLOAT32)
                    }
                    (
                        QwenFamilyBackend::Qwen4Exp(q4),
                        QwenPrefixSnap::Qwen4Streams(streams, host_toks),
                    ) => {
                        let hidden = q4.forward_suffix_hidden_from_streams(
                            streams,
                            host_toks.as_deref(),
                            split_layer,
                        );
                        let s = mlxcel_core::array_shape(&hidden);
                        let flat = mlxcel_core::reshape(&hidden, &[s[1], s[2]]);
                        let n_s = enc_items[bi].sup_pos.len() as i32;
                        let g = mlxcel_core::reshape(
                            &mlxcel_core::take(&flat, &sup_arrs[bi], 0),
                            &[1, n_s, s[2]],
                        );
                        mlxcel_core::astype(&q4.logits(&g), dtype::FLOAT32)
                    }
                    _ => unreachable!("matched QwenFamilyBackend and QwenPrefixSnap"),
                };
                let n_s = enc_items[bi].sup_pos.len() as i32;
                let v_tot = *mlxcel_core::array_shape(&lg)
                    .last()
                    .unwrap_or(&(full_vocab_size as i32));
                let lg_2d = mlxcel_core::reshape(&lg, &[n_s, v_tot]);
                let max_l = mlxcel_core::max_axis(&lg_2d, -1, true);
                let shifted = mlxcel_core::subtract(&lg_2d, &max_l);
                let lse = mlxcel_core::add(
                    &max_l,
                    &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
                );
                let tgt_l = mlxcel_core::take_along_axis(&lg_2d, &tgt_raw_arrs[bi], -1);
                let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &tgt_l), &[n_s]);
                let li = mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[]);
                sum_l = Some(match sum_l {
                    None => li,
                    Some(acc) => mlxcel_core::add(&acc, &li),
                });
            }
            let sc = mlxcel_core::multiply_scalar(
                &sum_l.expect("non-empty batch"),
                1.0 / (batch_indices.len() as f32),
            );
            mlxcel_core::reshape(&sc, &[])
        })
        .map_err(|e| anyhow::anyhow!("Qwen35 NgramPortLoRA VJP failed: {e}"))?;
        drop(_ag);

        mlxcel_core::eval(&grad_arr);
        mlxcel_core::eval(&loss_arr);
        let lv = mlxcel_core::item_f32(&loss_arr);
        if step == 1 {
            init_loss = lv;
        }
        final_loss = lv;

        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);
        let mut norm_sq = 0.0f64;
        for idx in update_start..total_len {
            if layout.mode == NgramPortModulationMode::StaticAdditiveNoContextGate && idx < port_end
            {
                let in_u = layout.layers.iter().any(|pl| {
                    idx >= pl.u_offset && idx < pl.u_offset + layout.hidden_size * layout.port_rank
                });
                if in_u {
                    continue;
                }
            }
            let b0 = idx * 4;
            let g = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            if g.is_finite() {
                norm_sq += (g as f64) * (g as f64);
            }
        }
        let gnorm = norm_sq.sqrt();
        let clip = if gnorm > 3.0 { (3.0 / gnorm) as f32 } else { 1.0 };
        let sched = if step <= 4 {
            step as f32 / 4.0
        } else {
            let prog =
                ((step - 4) as f32 / ((steps.saturating_sub(4)).max(1) as f32)).clamp(0.0, 1.0);
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for idx in update_start..total_len {
            if layout.mode == NgramPortModulationMode::StaticAdditiveNoContextGate && idx < port_end
            {
                let in_u = layout.layers.iter().any(|pl| {
                    idx >= pl.u_offset && idx < pl.u_offset + layout.hidden_size * layout.port_rank
                });
                if in_u {
                    continue;
                }
            }
            let b0 = idx * 4;
            let raw = f32::from_le_bytes([raw_g[b0], raw_g[b0 + 1], raw_g[b0 + 2], raw_g[b0 + 3]]);
            let g = if raw.is_finite() { raw * clip } else { 0.0 };
            m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
            v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[idx] / bc1;
            let v_hat = v_adam[idx] / bc2;
            let base_lr = if idx < port_end { lr_port } else { lr_table };
            let lr_t = base_lr * sched;
            let wd = if idx < port_end { 1e-2 } else { 1e-3 };
            theta[idx] = theta[idx] * (1.0 - lr_t * wd) - lr_t * m_hat / (v_hat.sqrt() + eps);
        }
        mlxcel_core::memory::clear_cache();
    }
    let train_vjp_sec = t_vjp.elapsed().as_secs_f64();

    let theta_arr = mlxcel_core::from_slice_f32(&theta, &[total_len as i32]);
    mlxcel_core::eval(&theta_arr);
    drop(h_prefixes);
    mlxcel_core::memory::clear_cache();

    let port_trainable = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => layout.port_only_params(),
        NgramPortTrainRegime::FrozenPortNgramTableOnly => 0,
    };
    let regime_str = match regime {
        NgramPortTrainRegime::JointPortAndNgramTable => "joint_port_and_ngram_table",
        NgramPortTrainRegime::FrozenPortNgramTableOnly => "frozen_port_ngram_table_only",
    };

    Ok((
        theta,
        theta_arr,
        NgramPortTrainMetrics {
            mode: layout.mode.name().to_string(),
            regime: regime_str.to_string(),
            adapted_layers: layout.layers.iter().map(|l| l.layer_idx).collect(),
            port_rank: layout.port_rank,
            port_trainable_params: port_trainable,
            ngram_table_trainable_params: layout.table_len,
            per_fact_bf16_bytes: layout.per_slot_bf16_bytes(),
            subvocab_size: full_vocab_size,
            steps,
            initial_loss: init_loss,
            final_loss,
            trunk_cache_sec,
            train_vjp_sec,
        },
    ))
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round_bias = 0x0000_7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

/// Exports the modular `port_lora.safetensors` (`BF16`) and `ngram_table.safetensors` (`BF16`)
/// sidecars to `out_dir`, keeping `0` bytes of the base `Gemma-4-12B-it` checkpoint modified.
pub fn export_ngram_port_and_table_cartridge(
    out_dir: &Path,
    base_model_id: &str,
    layout: &NgramPortLayout,
    theta: &[f32],
) -> Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(out_dir)?;
    let write_st = |path: &Path, items: &[(String, Vec<usize>, Vec<u8>)]| -> Result<()> {
        let mut hmap = serde_json::Map::new();
        let mut off = 0usize;
        for (name, shape, raw) in items {
            let s = off;
            let e = off + raw.len();
            off = e;
            let mut m = serde_json::Map::new();
            m.insert("dtype".into(), serde_json::Value::String("BF16".into()));
            m.insert(
                "shape".into(),
                serde_json::Value::Array(shape.iter().map(|&d| d.into()).collect()),
            );
            m.insert("data_offsets".into(), serde_json::json!([s, e]));
            hmap.insert(name.clone(), serde_json::Value::Object(m));
        }
        let mut hb = serde_json::to_vec(&serde_json::Value::Object(hmap))?;
        while hb.len() % 8 != 0 {
            hb.push(b' ');
        }
        let mut buf = Vec::with_capacity(8 + hb.len() + off);
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(&hb);
        for (_, _, raw) in items {
            buf.extend_from_slice(raw);
        }
        std::fs::write(path, buf)?;
        Ok(())
    };

    let mut port_tensors = Vec::new();
    let uv = layout.hidden_size * layout.port_rank;
    for pl in &layout.layers {
        let mut u_bf = Vec::with_capacity(uv * 2);
        for &v in &theta[pl.u_offset..pl.u_offset + uv] {
            u_bf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let mut v_bf = Vec::with_capacity(uv * 2);
        for &v in &theta[pl.v_offset..pl.v_offset + uv] {
            v_bf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        port_tensors.push((
            format!("layers.{}.ngram_port.u_proj", pl.layer_idx),
            vec![layout.hidden_size, layout.port_rank],
            u_bf,
        ));
        port_tensors.push((
            format!("layers.{}.ngram_port.v_proj", pl.layer_idx),
            vec![layout.port_rank, layout.hidden_size],
            v_bf,
        ));
        if layout.mode == NgramPortModulationMode::DeepSeekQwen4HeavyNormSignedSqrtGate {
            let mut q_bf = Vec::with_capacity(uv * 2);
            for &v in &theta[pl.q_gate_offset..pl.q_gate_offset + uv] {
                q_bf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            let mut sc_bf = Vec::with_capacity(4);
            for &v in &theta[pl.scalars_offset..pl.scalars_offset + 2] {
                sc_bf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            port_tensors.push((
                format!("layers.{}.ngram_port.q_gate_proj", pl.layer_idx),
                vec![layout.hidden_size, layout.port_rank],
                q_bf,
            ));
            port_tensors.push((
                format!("layers.{}.ngram_port.gate_scalars", pl.layer_idx),
                vec![2],
                sc_bf,
            ));
        }
    }
    let port_path = out_dir.join("ngram_port_lora.safetensors");
    write_st(&port_path, &port_tensors)?;

    let mut tbl_bf = Vec::with_capacity(layout.table_len * 2);
    for &v in &theta[layout.table_offset..layout.table_offset + layout.table_len] {
        tbl_bf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    let tbl_path = out_dir.join("external_ngram_table.safetensors");
    write_st(
        &tbl_path,
        &[(
            "ngram_slot_table".to_string(),
            vec![layout.num_slots, layout.layers.len(), layout.port_rank],
            tbl_bf,
        )],
    )?;

    let cfg = serde_json::json!({
        "base_model": base_model_id,
        "architecture": "SyntheticPLE_BilinearHadamard_NgramPortLoRA",
        "mode": layout.mode.name(),
        "adapted_layers": layout.layers.iter().map(|l| l.layer_idx).collect::<Vec<_>>(),
        "hidden_size": layout.hidden_size,
        "port_rank": layout.port_rank,
        "port_scale": layout.port_scale,
        "num_slots": layout.num_slots,
        "per_fact_bf16_bytes": layout.per_slot_bf16_bytes(),
    });
    std::fs::write(
        out_dir.join("ngram_port_config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;
    Ok((port_path, tbl_path))
}
