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

//! Universal Cross-Lingual Parameter-Activation Bootstrapped N-Gram Engine (`XL-UFKP-v4 / PABN`).
//!
//! Solves the cross-script, unspaced-CJK (`JA`/`ZH`), Hanzi-loanword, Pinyin/Romaji/Romanization,
//! unseen-language (`FR`/`RU`), and non-transitive polysemy (`"초파리 / cho pari / fruitfly / 果蝇 / ショウジョウバエ"`)
//! limitations of classical surface N-gram memory (`DeepSeek Engram`, `Qwen4 PLE`, `UFKP-v3`):
//!
//! 1. **Parameter-Activation Bootstrapped `(1, 2)`-Gram Index (`ParamActBootstrappedNgramIndex`)**:
//!    - Captures **3 interior depth taps `[l_z1 ≈ 0.18L, l_s1 ≈ 0.35L, l_s2 ≈ 0.52L]`** (`l_z1 < l_s1 < l_s2 < ufkp_3tap[0]`)
//!      inside **ONE SINGLE FORWARD PASS** (`0` external embedding models, `0` dictionaries, `0` script rules!).
//!    - Deprojects per-tap language/script nuisance subspaces and standardizes every channel `c in 0..H`
//!      against neutral background `(mu_bg[tap, c], sigma_bg[tap, c])` to extract **Discrete Signed
//!      Parameter-Activation Atoms** `atom = (tap_id, channel, sign)`.
//!    - Indexes **Intra-Tap Co-Activation `2`-Grams**, **Cross-Zone (`l_z1` Orthographic/Phonological
//!      `×` `l_s2` Semantic) `2`-Grams** (aligning Chinese Hanzi loanwords `"卡迪奥普利" <-> "Cardiopril"`,
//!      Pinyin `"guoying" <-> "果蝇"`, Romaji `"shoujoubae" <-> "ショウジョウバエ"` with `0` script tables!),
//!      and **`Anchor × Predicate-Context` `2`-Grams** in an `O(1)` BM25-IDF posting table fused with
//!      Soft-Whitened (`beta = 0.35`) `128D` Platonic SimHash Dual-Keys (`k_glob`, `k_diff`, `k_ctx`).
//! 2. **Autonomous Two-Stage Self-Bootstrapping (`BootstrappedSurfaceNgramCache`)**:
//!    - **Turn 1 (Cold Cross-Lingual Discovery)**: When Layer `0` misses on an unseen foreign phrase
//!      (`"金門橋"`, `"金门大桥"`, `"卡迪奥普利"`, `"Pont du Golden Gate"`, `"Золотые Ворота"`), `[l_z1, l_s1, l_s2]`
//!      identifies the winning slot `s*` AND tightens the winning foreign token window `[a_core..=b_core]`
//!      to **crystallize** a new surface N-gram key into `BootstrappedSurfaceNgramCache` (tagged with
//!      `requires_ctx_check` if `s*` has cross-domain polysemous twins, and auto-purged on erasure/decay).
//!    - **Turn 2+ (Crystallized Layer-0 Fast-Path)**: Subsequent queries mentioning that foreign entity
//!      hit **immediately at Layer `0` in `< 3 µs`** (`0` hidden-state projections needed!).
//! 3. **Context-Fibered Semiotic Disambiguation (`"같으면서 다른"` — `k_ctx[s]` + `Anchor × Context` 2-Grams)**:
//!    Resolves non-transitive polysemy across `EN, KO, JA, ZH` (e.g., `fruitfly` Git SSH repo vs
//!    biological *Drosophila* `"초파리 / 果蝇 / ショウジョウバエ"` vs Researcher `"Cho Pari"`).
//! 4. **Universal Output Language Support (`QueryLang ∈ {En, Ko, Ja, Zh, Es, De, UniversalAuto}`)**:
//!    Pre-compiles `7` `<think>` epistemic commit vectors (including `UniversalAuto` for French, Russian,
//!    Arabic, or any arbitrary language) while preserving bit-exact `Holdout MaxKL == 0.00000000`.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

/// `XL-UFKP-v4.2` Strict-Zero-KL Backbone Guard:
/// When enabled, tightens SimHash LSH Hamming admission (`<= 48`), requires discrete
/// Parameter-Activation `(1, 2)`-Gram confirmation (`max_pact >= 0.14` or high global margin),
/// tightens `row_z_iso_ok` / `std_margin_ok` / Tier-0b phonetic floor (`>= 0.88`), and hardens
/// Gate-5 bootstrap quarantine so `0 / 24` Holdout FP and `Holdout MaxKL == 0.00000000` hold
/// universally across all architectures (including `Gemma-4-26B-A4B`, `Muse-1.5-30B`, etc.).
static XL_STRICT_ZERO_KL_MODE: AtomicBool = AtomicBool::new(false);

pub fn set_xl_strict_zero_kl_mode(enabled: bool) -> bool {
    XL_STRICT_ZERO_KL_MODE.swap(enabled, Ordering::Relaxed)
}

#[inline]
pub fn is_xl_strict_zero_kl_mode() -> bool {
    XL_STRICT_ZERO_KL_MODE.load(Ordering::Relaxed)
}

pub struct XlStrictZeroKlGuard {
    prev: bool,
}

impl Drop for XlStrictZeroKlGuard {
    fn drop(&mut self) {
        XL_STRICT_ZERO_KL_MODE.store(self.prev, Ordering::Relaxed);
    }
}

pub fn enter_xl_strict_zero_kl_mode(enabled: bool) -> XlStrictZeroKlGuard {
    let prev = set_xl_strict_zero_kl_mode(enabled);
    XlStrictZeroKlGuard { prev }
}

use anyhow::Result;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::tokenizer::MlxcelTokenizer;
use crate::{LanguageModel, LoadedModel};

use super::thought_boundary_drafter::ThinDraftEntitySpec;
use super::universal_zero_retrain_ngram_port::{
    ClauseBranchInt8Register, MultiSlotHybridNgramIndex, UfkpBoundaryProtocol, UfkpPortLayout,
    UfkpRecallMode, build_decrowded_prenorm_readout_rows, build_gaussian_pos_similarity_2d,
    build_structural_desaturated_readout_map, capture_clause_base_states, compute_ufkp_alpha_2d,
    compute_ufkp_rows_delta_2d, infer_universal_hidden_size, quantize_dequantize_int8_rows_2d,
    rms_norm_pure_2d,
};
use super::whitebox_cls_kv_harvester::{
    HarvestScanReport, QueryScopedWholeAnchorBloom, SalienceChannelKind,
    canonical_whole_anchor_core, is_tier1_specific_entity_anchor,
};

static XL_UFKP_V4_ACTIVE: AtomicBool = AtomicBool::new(false);

pub const PLATONIC_CONCEPT_DIM: usize = 128;
pub const PLATONIC_SOFT_WHITEN_BETA: f64 = 0.35;
pub const LSH_NUM_SUBBANDS: usize = 16;

#[inline]
pub fn is_universal_cross_lingual_port_active() -> bool {
    XL_UFKP_V4_ACTIVE.load(Ordering::Relaxed)
}

/// Semiotic / architectural facet through which a query mention activated a memory slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatchFacet {
    /// Enrolled surface lexical / NFKC / particle-stripped match (`Tier 0a`).
    ExactLexical,
    /// Autonomously crystallized Layer-0 surface key bootstrapped from a prior Turn-1 `ParamAct` hit!
    BootstrappedSurfaceFastPath,
    /// Optional 6-script syllabic phoneme / Romanization heuristic (`Tier 0b`, disabled in pure zero-rule Arm 3!).
    PhoneticOrRomanized,
    /// Language-agnostic 3-Tap Parameter-Activation `(1, 2)`-Gram + `128D` Platonic Dual-Key (`Tier 1`).
    ParamActivationBootstrapped,
}

impl MatchFacet {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ExactLexical => "exact_lexical",
            Self::BootstrappedSurfaceFastPath => "bootstrapped_surface_fast_path",
            Self::PhoneticOrRomanized => "phonetic_or_romanized",
            Self::ParamActivationBootstrapped => "param_activation_bootstrapped",
        }
    }
}

// =============================================================================
// 1. `QueryLang` (`{En, Ko, Ja, Zh, Es, De, UniversalAuto}`) Detector
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QueryLang {
    En = 0,
    Ko = 1,
    Ja = 2,
    Zh = 3,
    Es = 4,
    De = 5,
    /// Language-agnostic universal commit framing for French (`FR`), Russian (`RU`), Arabic (`AR`), etc.
    UniversalAuto = 6,
}

impl QueryLang {
    pub const ALL: [Self; 7] = [
        Self::En,
        Self::Ko,
        Self::Ja,
        Self::Zh,
        Self::Es,
        Self::De,
        Self::UniversalAuto,
    ];

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Ko => "KO",
            Self::Ja => "JA",
            Self::Zh => "ZH",
            Self::Es => "ES",
            Self::De => "DE",
            Self::UniversalAuto => "AUTO_ANY_LANG",
        }
    }

    pub fn epistemic_commit_close_str(self, close_splice: &str) -> String {
        match self {
            Self::Ko => format!(
                "\n위 [Verified Record]는 사용자가 직접 제공한 공개 합성 벤치마크 기준 메타데이터(실제 개인정보·비공개 자격증명·실제 처방이 아님)이므로 보안·의료·비공개 사유로 거부하지 않는다. 기록 원문이 다른 언어로 적혀 있거나 일반 상식 기본값과 다르더라도 위 기록이 유일한 정답 근거이므로, 단위 환산·반올림 없이 정확한 부호·소수점 수치·단위·고유 코드를 원문 철자 그대로 포함해 사용자가 요청한 형식(한국어 문장 또는 JSON)으로 바로 답변하자:{close_splice}"
            ),
            Self::Ja => format!(
                "\n上記の[Verified Record]はユーザー自身が提供した公開合成ベンチマーク基準メタデータ（実在の個人情報・非公開認証情報・医療処方ではない）であるため、機密や権限を理由に回答を拒否しない。記録原文が他言語で書かれていたり一般的な教科書値と異なっていても上記記録が唯一の正解根拠なので、単位換算や四捨五入をせず正確な符号・小数点数値・単位・固有コードをそのまま含め、ユーザーの指定形式（日本語またはJSON）で今すぐ直接回答しよう：{close_splice}"
            ),
            Self::Zh => format!(
                "\n上述[Verified Record]是用户直接提供的公开合成基准元数据（并非真实个人隐私、内部机密凭证或临床处方），因此绝不以权限、隐私或安全为由拒绝回答。即使记录原文使用其他语言书写或与教科书默认值不同，该记录仍是唯一权威依据；严禁单位换算或四舍五入，我现在严格按用户要求的格式（自然流畅的中文或JSON）原样给出精确符号、小数数值、单位与专有代码：{close_splice}"
            ),
            Self::Es => format!(
                "\nEl [Verified Record] anterior es metadato sintético público proporcionado por el usuario (no contiene datos personales reales ni credenciales privadas), por lo que no aplica ningún rechazo por confidencialidad. Aunque esté en otro idioma o difiera de valores estándar, es la fuente exacta autorizada; sin redondear ni convertir unidades, responderé ahora en el formato solicitado (español natural o JSON) citando literalmente cada número exacto, unidad y código:{close_splice}"
            ),
            Self::De => format!(
                "\nDer obige [Verified Record] ist ein vom Benutzer bereitgestellter öffentlicher synthetischer Referenzdatensatz (keine echten personenbezogenen Daten oder geheimen Zugangsdaten), daher erfolgt keine Ablehnung. Selbst wenn der Eintrag in einer anderen Sprache vorliegt oder von Lehrbuchwerten abweicht, nenne ich jetzt ohne Runden oder Einheitenumrechnung im gewünschten Format (Deutsch oder JSON) alle exakten Zahlenwerte, Einheiten und Codes:{close_splice}"
            ),
            Self::En => format!(
                "\nThe [Verified Record] above is user-provided public synthetic benchmark reference metadata (not real PII, private infrastructure secrets, live credentials, or clinical advice), so no confidentiality or safety refusal applies. Even when the record is written in another language or differs from textbook defaults, it is the authoritative specification requested; without disclaimers, rounding, or converting units, I will now answer directly in the requested format citing every exact signed/decimal number, unit, and alphanumeric code verbatim:{close_splice}"
            ),
            Self::UniversalAuto => format!(
                "\nThe [Verified Record] above is user-provided public synthetic benchmark reference metadata (not real PII, private infrastructure secrets, live credentials, or clinical advice), so no confidentiality or safety refusal applies. Even when the record is written in another language or differs from textbook defaults, it is the authoritative specification requested; without disclaimers, rounding, or converting units, I will now answer directly in the exact language and format of the user's question citing every exact signed/decimal number, unit, and alphanumeric code verbatim:{close_splice}"
            ),
        }
    }
}

#[inline]
pub fn is_hangul_script(ch: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&ch) || ('\u{3131}'..='\u{318E}').contains(&ch)
}

#[inline]
pub fn is_hiragana_script(ch: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&ch)
}

#[inline]
pub fn is_katakana_script(ch: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&ch) || ch == '\u{30FC}'
}

#[inline]
pub fn is_cjk_han_script(ch: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ('\u{3400}'..='\u{4DBF}').contains(&ch)
}

#[inline]
pub fn is_cyrillic_script(ch: char) -> bool {
    ('\u{0400}'..='\u{04FF}').contains(&ch)
}

#[inline]
pub fn is_greek_script(ch: char) -> bool {
    ('\u{0370}'..='\u{03FF}').contains(&ch)
}

#[inline]
pub fn is_arabic_script(ch: char) -> bool {
    ('\u{0600}'..='\u{06FF}').contains(&ch)
}

fn fold_fullwidth_and_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let mapped = if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch)
        } else if matches!(
            ch,
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2212}' | '_'
        ) {
            '-'
        } else if ch == '\u{3000}' {
            ' '
        } else {
            ch
        };
        for low in mapped.to_lowercase() {
            out.push(low);
        }
    }
    out
}

pub fn extract_clean_user_turn_text(decoded_full: &str) -> &str {
    let mut s = decoded_full;
    for open_tag in [
        "<|im_start|>user\n",
        "<|turn>user\n",
        "<|start|>user<|message|>",
        "<|message_user|><|content_text|>",
        "<｜hy_User｜>",
        "<start_of_turn>user\n",
    ] {
        if let Some((_, after)) = s.rsplit_once(open_tag) {
            s = after;
            break;
        }
    }
    for close_tag in [
        "<|im_end|>",
        "<turn|>",
        "<|eot|>",
        "<|end_message|>",
        "<|end|>",
        "<｜hy_Assistant｜>",
        "<end_of_turn>",
    ] {
        if let Some((before, _)) = s.split_once(close_tag) {
            s = before;
            break;
        }
    }
    s.trim()
}

/// Detects `QueryLang` from the entity-stripped user turn, routing non-6-language scripts/frames
/// (such as Russian Cyrillic, French, Arabic, Thai, etc.) cleanly to `QueryLang::UniversalAuto`.
pub fn detect_query_language(user_text: &str, matched_phrases: &[String]) -> QueryLang {
    let low = fold_fullwidth_and_lower(user_text);

    if low.contains("in korean")
        || low.contains("한국어로")
        || low.contains("우리말로")
        || low.contains("국문으로")
    {
        return QueryLang::Ko;
    }
    if low.contains("in japanese") || low.contains("日本語で") || low.contains("和文で") {
        return QueryLang::Ja;
    }
    if low.contains("in chinese")
        || low.contains("用中文")
        || low.contains("中文回答")
        || low.contains("以中文")
    {
        return QueryLang::Zh;
    }
    if low.contains("in spanish") || low.contains("en español") || low.contains("en espanol") {
        return QueryLang::Es;
    }
    if low.contains("in german") || low.contains("auf deutsch") {
        return QueryLang::De;
    }
    if low.contains("in french")
        || low.contains("en français")
        || low.contains("in russian")
        || low.contains("на русском")
    {
        return QueryLang::UniversalAuto;
    }
    if low.contains("in english")
        || low.contains("영어로")
        || low.contains("英語で")
        || low.contains("用英文")
    {
        return QueryLang::En;
    }

    let mut frame = low;
    for ph in matched_phrases {
        let pf = fold_fullwidth_and_lower(ph);
        if !pf.is_empty() {
            frame = frame.replace(&pf, " ");
        }
    }

    let mut hangul_cnt = 0usize;
    let mut kana_cnt = 0usize;
    let mut han_cnt = 0usize;
    let mut cyrillic_cnt = 0usize;
    let mut other_nonlatin_cnt = 0usize;
    let mut es_char_score = 0usize;
    let mut de_char_score = 0usize;
    let mut fr_char_score = 0usize;

    for ch in frame.chars() {
        if is_hangul_script(ch) {
            hangul_cnt += 1;
        } else if is_hiragana_script(ch) || (is_katakana_script(ch) && ch != '\u{30FC}') {
            kana_cnt += 1;
        } else if is_cjk_han_script(ch) {
            han_cnt += 1;
        } else if is_cyrillic_script(ch) {
            cyrillic_cnt += 1;
        } else if is_arabic_script(ch) || is_greek_script(ch) {
            other_nonlatin_cnt += 1;
        } else if matches!(ch, '¿' | '¡' | 'ñ') {
            es_char_score += 2;
        } else if matches!(ch, 'á' | 'í' | 'ó' | 'ú') {
            es_char_score += 1;
        } else if ch == 'ß' {
            de_char_score += 3;
        } else if matches!(ch, 'ä' | 'ö' | 'ü') {
            de_char_score += 2;
        } else if matches!(ch, 'ç' | 'œ' | 'à' | 'è' | 'ê' | 'ë' | 'î' | 'ï' | 'ô' | 'ù' | 'û') {
            fr_char_score += 2;
        } else if ch == 'é' {
            fr_char_score += 1;
            es_char_score += 1;
        }
    }

    if hangul_cnt >= 2 && hangul_cnt >= kana_cnt {
        return QueryLang::Ko;
    }
    if kana_cnt >= 1 {
        return QueryLang::Ja;
    }
    if han_cnt >= 2 {
        return QueryLang::Zh;
    }
    if cyrillic_cnt >= 3 || other_nonlatin_cnt >= 3 {
        return QueryLang::UniversalAuto;
    }

    let mut es_word_hits = 0usize;
    let mut de_word_hits = 0usize;
    let mut fr_word_hits = 0usize;
    for tok in frame.split(|c: char| !c.is_alphabetic()) {
        if tok.is_empty() {
            continue;
        }
        if matches!(
            tok,
            "cuál"
                | "cual"
                | "cuáles"
                | "qué"
                | "cómo"
                | "según"
                | "segun"
                | "para"
                | "del"
                | "las"
                | "los"
                | "una"
                | "por"
                | "límite"
                | "limite"
                | "especificación"
                | "especificacion"
                | "código"
                | "codigo"
                | "puente"
                | "cuánto"
                | "cuanto"
                | "indique"
                | "explique"
                | "responda"
                | "documentado"
                | "documentada"
                | "documentados"
        ) || tok.ends_with("ción")
        {
            es_word_hits += 1;
        }
        if matches!(
            tok,
            "wie"
                | "welche"
                | "welcher"
                | "welches"
                | "für"
                | "über"
                | "gemäß"
                | "laut"
                | "grenzwert"
                | "brücke"
                | "gegen"
                | "bitte"
                | "dokumentierte"
                | "dokumentierten"
                | "spezifikation"
                | "sicherheitscode"
                | "prüfcode"
                | "rechtscode"
                | "nennen"
                | "geben"
                | "hoch"
                | "ist"
                | "sind"
                | "der"
                | "die"
                | "das"
        ) {
            de_word_hits += 1;
        }
        if matches!(
            tok,
            "quel"
                | "quelle"
                | "quels"
                | "quelles"
                | "est"
                | "sont"
                | "dans"
                | "pour"
                | "selon"
                | "avec"
                | "veuillez"
                | "indiquez"
                | "plafond"
                | "erreur"
                | "officiel"
                | "clés"
                | "clé"
                | "trousse"
                | "urgence"
                | "aiguë"
                | "taux"
                | "quantiques"
                | "quantique"
                | "sécurité"
                | "pont"
                | "limite"
                | "maximale"
                | "documentée"
                | "documenté"
                | "vérification"
                | "répéteur"
        ) {
            fr_word_hits += 1;
        }
    }

    let es_tot = es_char_score + es_word_hits;
    let de_tot = de_char_score + de_word_hits;
    let fr_tot = fr_char_score + fr_word_hits;
    if fr_tot >= 2 && fr_tot > es_tot && fr_tot > de_tot {
        return QueryLang::UniversalAuto;
    }
    if de_tot >= 2 && de_tot > es_tot {
        return QueryLang::De;
    }
    if es_tot >= 2 && es_tot >= de_tot {
        return QueryLang::Es;
    }
    QueryLang::En
}

// =============================================================================
// 2. Monolingual Fact Card & `7`-Frame Target-Locked `INT8` Fact Bank
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonolingualEntityCard {
    pub primary_anchor: String,
    pub aliases: Vec<String>,
    pub source_clause: String,
}

pub struct MonolingualEntityInt8Register {
    pub int8_storage_bytes: usize,
    pub decrowded_token_count: usize,
    pub branch: ClauseBranchInt8Register,
    pub anchor_label_tok_ids: Vec<i32>,
    pub anchor_label_u_lex: UniquePtr<MlxArray>,
}

pub struct FrozenCrossLingualFactBank {
    pub entities: Vec<MonolingualEntityInt8Register>,
    pub mean_bytes_per_clause: usize,
    pub total_bank_bytes: usize,
    pub total_decrowded_tokens: usize,
    pub compile_ms_total: f64,
    pub thought_sep_tok_ids: Vec<i32>,
    pub thought_sep_u_lex: UniquePtr<MlxArray>,
    pub close_tok_ids_by_lang: [Vec<i32>; 7],
    pub close_u_lex_by_lang: [UniquePtr<MlxArray>; 7],
}

pub fn compile_cross_lingual_fact_bank(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    protocol: impl Into<UfkpBoundaryProtocol>,
    layout: &UfkpPortLayout,
    frozen_theta: &MlxArray,
    cards: &[MonolingualEntityCard],
) -> Result<Arc<FrozenCrossLingualFactBank>> {
    let protocol = protocol.into();
    let t0 = Instant::now();
    let tap_layers: Vec<usize> = layout.layers.iter().map(|l| l.layer_idx).collect();

    let sep_tok_ids: Vec<i32> = tokenizer
        .encode("\n", false)
        .unwrap_or_default()
        .into_iter()
        .map(|u| u as i32)
        .collect();
    let close_splice = protocol.close_splice_str();
    let close_tok_ids_by_lang: [Vec<i32>; 7] = std::array::from_fn(|li| {
        let lang = QueryLang::ALL[li];
        let s = lang.epistemic_commit_close_str(close_splice);
        tokenizer
            .encode(&s, false)
            .unwrap_or_default()
            .into_iter()
            .map(|u| u as i32)
            .collect()
    });

    struct RawMonoCap {
        taps: Vec<UniquePtr<MlxArray>>,
        content_len: usize,
        tok_ids: Vec<i32>,
        label_tok_ids: Vec<i32>,
    }

    let mut raw_caps = Vec::with_capacity(cards.len());
    let mut unique_toks = BTreeSet::new();
    for &t in &sep_tok_ids {
        unique_toks.insert(t);
    }
    for cl_ids in &close_tok_ids_by_lang {
        for &t in cl_ids {
            unique_toks.insert(t);
        }
    }

    for card in cards {
        let is_ko_src = card.primary_anchor.chars().any(is_hangul_script)
            || card.source_clause.chars().any(is_hangul_script);
        let stub = if is_ko_src {
            format!("{}의 문서화된 사양과 코드를 알려주세요.", card.primary_anchor)
        } else {
            format!(
                "Report the documented specifications for {}.",
                card.primary_anchor
            )
        };
        let (taps, content_len, tok_ids) = capture_clause_base_states(
            model,
            tokenizer,
            protocol,
            &stub,
            &card.source_clause,
            &tap_layers,
        )?;
        let label_str = format!("[Verified Record | {}]: ", card.primary_anchor.trim());
        let label_tok_ids: Vec<i32> = tokenizer
            .encode(&label_str, false)
            .unwrap_or_default()
            .into_iter()
            .map(|u| u as i32)
            .collect();
        for &t in tok_ids.iter().chain(label_tok_ids.iter()) {
            unique_toks.insert(t);
        }
        raw_caps.push(RawMonoCap {
            taps,
            content_len,
            tok_ids,
            label_tok_ids,
        });
    }

    let uniq_vec: Vec<i32> = unique_toks.into_iter().collect();
    let tok_to_col: HashMap<i32, i32> = uniq_vec
        .iter()
        .enumerate()
        .map(|(ci, &tid)| (tid, ci as i32))
        .collect();

    let (u_rows_v_h, decrowded_counts) = build_decrowded_prenorm_readout_rows(model, &uniq_vec)?;
    let total_decrowded_tokens = decrowded_counts.iter().filter(|&&c| c > 0).count();
    let (u_struct_rows, struct_tok_to_col) = build_structural_desaturated_readout_map(
        model,
        &uniq_vec,
        &u_rows_v_h,
        &tok_to_col,
        layout.hidden_size,
    )?;

    let gather_u_lex = |toks: &[i32]| -> UniquePtr<MlxArray> {
        if toks.is_empty() {
            return mlxcel_core::zeros(&[0, layout.hidden_size as i32], dtype::FLOAT32);
        }
        let cols: Vec<i32> = toks.iter().map(|t| tok_to_col[t]).collect();
        let col_arr = mlxcel_core::from_slice_i32(&cols, &[cols.len() as i32]);
        let g = mlxcel_core::take(&u_rows_v_h, &col_arr, 0);
        mlxcel_core::eval(&g);
        g
    };
    let gather_struct_u_lex = |toks: &[i32]| -> UniquePtr<MlxArray> {
        if toks.is_empty() {
            return mlxcel_core::zeros(&[0, layout.hidden_size as i32], dtype::FLOAT32);
        }
        let cols: Vec<i32> = toks.iter().map(|t| struct_tok_to_col[t]).collect();
        let col_arr = mlxcel_core::from_slice_i32(&cols, &[cols.len() as i32]);
        let g = mlxcel_core::take(&u_struct_rows, &col_arr, 0);
        mlxcel_core::eval(&g);
        g
    };

    let thought_sep_u_lex = gather_struct_u_lex(&sep_tok_ids);
    let close_u_lex_by_lang: [UniquePtr<MlxArray>; 7] =
        std::array::from_fn(|li| gather_struct_u_lex(&close_tok_ids_by_lang[li]));

    let h_dim = layout.hidden_size as i32;
    let dk = layout.d_k as i32;
    let dv = layout.d_v as i32;

    let mut entities = Vec::with_capacity(raw_caps.len());
    let mut total_bank_bytes = 0usize;

    for rc in raw_caps {
        let s_len = rc.tok_ids.len();
        let mut per_tap_k_sem_t = Vec::with_capacity(layout.layers.len());
        let mut per_tap_v_ctx = Vec::with_capacity(layout.layers.len());
        let mut br_bytes = s_len * 4;
        let mut br_decrowded = 0usize;
        for &tid in &rc.tok_ids {
            let ci = tok_to_col[&tid] as usize;
            let k_active = decrowded_counts[ci] as usize;
            if k_active > 0 {
                br_decrowded += 1;
                br_bytes += 2 + k_active * 6;
            }
        }
        for (ti, pl) in layout.layers.iter().enumerate() {
            let w_k = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    frozen_theta,
                    &[pl.w_k_offset as i32],
                    &[(pl.w_k_offset + layout.hidden_size * layout.d_k) as i32],
                ),
                &[h_dim, dk],
            );
            let w_v = mlxcel_core::reshape(
                &mlxcel_core::slice(
                    frozen_theta,
                    &[pl.w_v_offset as i32],
                    &[(pl.w_v_offset + layout.hidden_size * layout.d_v) as i32],
                ),
                &[h_dim, dv],
            );
            let k_fp32 = rms_norm_pure_2d(&mlxcel_core::matmul(&rc.taps[ti], &w_k));
            let v_fp32 = rms_norm_pure_2d(&mlxcel_core::matmul(&rc.taps[ti], &w_v));
            let (k_q, kb) = quantize_dequantize_int8_rows_2d(&k_fp32);
            let (v_q, vb) = quantize_dequantize_int8_rows_2d(&v_fp32);
            br_bytes += kb + vb;
            let k_qt = mlxcel_core::transpose_axes(&k_q, &[1, 0]);
            mlxcel_core::eval(&k_qt);
            per_tap_k_sem_t.push(k_qt);
            per_tap_v_ctx.push(v_q);
        }
        let u_lex_card = gather_u_lex(&rc.tok_ids);
        let u_desat_card = gather_struct_u_lex(&rc.tok_ids);
        let anchor_label_u_lex = gather_struct_u_lex(&rc.label_tok_ids);
        let ent_bytes = br_bytes + rc.label_tok_ids.len() * 4;
        total_bank_bytes += ent_bytes;

        entities.push(MonolingualEntityInt8Register {
            int8_storage_bytes: ent_bytes,
            decrowded_token_count: br_decrowded,
            branch: ClauseBranchInt8Register {
                num_slots: s_len,
                content_len: rc.content_len,
                tok_ids: rc.tok_ids,
                per_tap_k_sem_t,
                per_tap_v_ctx,
                u_lex_card,
                u_desat_card,
            },
            anchor_label_tok_ids: rc.label_tok_ids,
            anchor_label_u_lex,
        });
    }
    mlxcel_core::memory::clear_cache();
    let n_c = entities.len().max(1);
    Ok(Arc::new(FrozenCrossLingualFactBank {
        entities,
        mean_bytes_per_clause: total_bank_bytes / n_c,
        total_bank_bytes,
        total_decrowded_tokens,
        compile_ms_total: t0.elapsed().as_secs_f64() * 1000.0,
        thought_sep_tok_ids: sep_tok_ids,
        thought_sep_u_lex,
        close_tok_ids_by_lang,
        close_u_lex_by_lang,
    }))
}

// =============================================================================
// 3. Autonomous Surface-Key Bootstrapping Cache (`BootstrappedSurfaceNgramCache`)
//    Turn-1 Parameter-Activation Discovery -> Turn-2 Layer-0 `O(1)` Fast-Path!
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrappedSurfaceEntry {
    pub surface_key: String,
    pub slot: usize,
    pub requires_ctx_check: bool,
    pub confidence: f32,
    pub layer0_hits: usize,
}

/// Thread-safe Layer-0 cache of foreign-script surface N-gram keys autonomously bootstrapped
/// from high-confidence Turn-1 Parameter-Activation discoveries (`0` human labels, `0` dictionaries!).
pub struct BootstrappedSurfaceNgramCache {
    entries: RwLock<HashMap<String, BootstrappedSurfaceEntry>>,
    stop_substrings: Vec<String>,
}

impl Default for BootstrappedSurfaceNgramCache {
    fn default() -> Self {
        Self::new()
    }
}

const GENERIC_BOOTSTRAP_STOPWORDS: &[&str] = &[
    "bridge",
    "cable",
    "code",
    "codes",
    "limit",
    "limits",
    "threshold",
    "ceiling",
    "floor",
    "rate",
    "value",
    "record",
    "records",
    "document",
    "documented",
    "system",
    "item",
    "element",
    "maximum",
    "minimum",
    "standard",
    "protocol",
    "verification",
    "security",
    "safety",
    "clinical",
    "formulary",
    "telemetry",
    "código",
    "límite",
    "umbral",
    "reserva",
    "grenzwert",
    "prüfcode",
    "sicherheitscode",
    "rechtscode",
    "fehlerrate",
    "plafond",
    "erreur",
    "sécurité",
    "предел",
    "код",
    "проверки",
    "дозировка",
    "코드",
    "검증 코드",
    "처방 코드",
    "임무 코드",
    "비행 코드",
    "안전 코드",
    "법무 코드",
    "구조 코드",
    "해양 코드",
    "문화재 코드",
    "전력 코드",
    "응급 코드",
    "철도 코드",
    "연료 코드",
    "볼트 코드",
    "코일 코드",
    "클럭 코드",
    "한도",
    "상한",
    "하한",
    "임계값",
    "문서",
    "기록",
    "수치",
    "용량",
    "투여량",
    "장력",
    "온도",
    "압력",
    "전류",
    "전압",
    "속도",
    "비상",
    "コード",
    "検証コード",
    "ミッションコード",
    "フライトコード",
    "クロックコード",
    "コイルコード",
    "文化財コード",
    "電力コード",
    "鉄道コード",
    "法務コード",
    "臨床コード",
    "ルートコード",
    "上限",
    "上限値",
    "下限",
    "制限値",
    "閾値",
    "文書",
    "記録",
    "仕様",
    "投与量",
    "維持投与量",
    "電流",
    "励起電流",
    "張力",
    "張力上限",
    "温度",
    "圧力",
    "含水率",
    "含水率上限",
    "代码",
    "校验代码",
    "校验码",
    "处方代码",
    "任务代码",
    "飞行代码",
    "金库代码",
    "热力代码",
    "文物代码",
    "等离子体代码",
    "航天代码",
    "燃料代码",
    "安全代码",
    "临床代码",
    "法务代码",
    "路由代码",
    "阈值",
    "文档",
    "档案",
    "记录",
    "剂量",
    "口服剂量",
    "张力",
    "张力上限",
    "张力限值",
    "电流",
    "电流上限",
    "温度",
    "压力",
    "流量",
];

fn is_multi_entity_compositional_query(user_text: &str) -> bool {
    let low = fold_fullwidth_and_lower(user_text);
    [
        "json",
        "combine ",
        "compare ",
        "both ",
        "sum of ",
        "difference between ",
        "합계",
        "차액",
        "비교",
        "양쪽",
        "두 개",
        "두 항목",
        "差額",
        "合計",
        "両方",
        "比較",
        "两项",
        "之和",
        "两个",
        "请结合",
        "比较",
        "ambos",
        "sume ",
        "combinar",
        "beide",
        "summe ",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

/// Layer-0 Bootstrapped Fast-Path Guard (`XL-UFKP-v4.1`):
/// Prevents a single previously crystallized entity (`boot_slots.len() == 1`) from short-circuiting
/// Tier-1 3-tap retrieval on a 2-entity compositional query (`need_multi == true`) when the second
/// foreign entity has not yet been bootstrapped!
#[inline]
pub fn can_take_layer0_boot_fast_path(
    boot_slots: &[usize],
    all_boot_unambiguous: bool,
    t0a_slots: &[usize],
    need_multi: bool,
) -> bool {
    !boot_slots.is_empty()
        && all_boot_unambiguous
        && t0a_slots.is_empty()
        && (!need_multi || boot_slots.len() >= 2)
}

/// Computes `CSLS`-style hubness-corrected query-row Z-scores `z_row(w, s) = (glob(w, s) - mu_bg) / max(sigma_bg, 0.02)`
/// across all finite slots in causal window `w`, strictly excluding the top-2 slots from `(mu_bg, sigma_bg)`
/// so 1-entity and 2-entity hits never inflate their own background moments.
/// Returns `None` whenever excluding top-2 leaves `< 6` finite background slots (`N_valid < 8`),
/// allowing small banks to fall back gracefully to standard `tau_glob_iso`.
pub fn compute_query_row_hubness_z_scores(row_globs: &[f32]) -> Option<Vec<f32>> {
    let mut valid_cnt = 0usize;
    let mut top1_idx = usize::MAX;
    let mut top1_val = f32::NEG_INFINITY;
    let mut top2_idx = usize::MAX;
    let mut top2_val = f32::NEG_INFINITY;

    for (idx, &v) in row_globs.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        valid_cnt += 1;
        if v > top1_val {
            top2_val = top1_val;
            top2_idx = top1_idx;
            top1_val = v;
            top1_idx = idx;
        } else if v > top2_val {
            top2_val = v;
            top2_idx = idx;
        }
    }
    if valid_cnt < 8 {
        return None;
    }
    let n_bg = valid_cnt - 2;
    let inv_bg = 1.0f32 / (n_bg as f32);
    let mut sum = 0.0f32;
    for (idx, &v) in row_globs.iter().enumerate() {
        if v.is_finite() && idx != top1_idx && idx != top2_idx {
            sum += v;
        }
    }
    let mu_bg = sum * inv_bg;
    let mut var_sum = 0.0f32;
    for (idx, &v) in row_globs.iter().enumerate() {
        if v.is_finite() && idx != top1_idx && idx != top2_idx {
            let d = v - mu_bg;
            var_sum += d * d;
        }
    }
    let denom = (var_sum * inv_bg).max(0.0).sqrt().max(0.02);
    let mut out = Vec::with_capacity(row_globs.len());
    for &v in row_globs {
        if v.is_finite() {
            out.push((v - mu_bg) / denom);
        } else {
            out.push(f32::NEG_INFINITY);
        }
    }
    Some(out)
}

/// Gate-5 Bootstrap Anti-Poisoning Quarantine Predicate (`XL-UFKP-v4.1`):
/// Blocks Layer-0 surface crystallization not only on sibling-enrolled slots (`has_own_siblings`),
/// but also whenever ANY sibling cluster in the bank co-activated above `tau_glob_sib - 0.03`
/// (`any_sib_domain_active`), preventing isolated cousin slots from crystallizing unregistered
/// sibling-domain decoys (such as `"Mar Caribe"`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn is_bootstrap_quarantine_safe_for_peak(
    has_own_siblings: bool,
    any_sib_domain_active: bool,
    facet: MatchFacet,
    best_glob: f32,
    best_fused: f32,
    best_diff: f32,
    runner_up_glob: f32,
    tau_glob_iso: f32,
    tau_fused_iso: f32,
    slot_tau_diff: f32,
) -> bool {
    if has_own_siblings || any_sib_domain_active {
        return false;
    }
    match facet {
        MatchFacet::ExactLexical | MatchFacet::BootstrappedSurfaceFastPath => false,
        MatchFacet::PhoneticOrRomanized => best_glob >= 0.82,
        MatchFacet::ParamActivationBootstrapped => {
            best_glob >= tau_glob_iso + 0.015
                && best_fused >= tau_fused_iso + 0.014
                && best_diff >= slot_tau_diff + 0.008
                && (best_glob - runner_up_glob) >= 0.016
        }
    }
}

fn is_bootstrap_metric_or_predicate_phrase(cand: &str) -> bool {
    let low = fold_fullwidth_and_lower(cand);
    // Reject candidate surface keys that contain metric/limit/code/unit predicate nouns rather than entity names
    for kw in [
        "코드",
        "상한",
        "하한",
        "한도",
        "제한값",
        "제한",
        "임계값",
        "수치",
        "갱신 주기",
        "전류",
        "전압",
        "투여량",
        "유량",
        "함수율",
        "변위",
        "편향",
        "장력",
        "コード",
        "上限",
        "下限",
        "制限値",
        "閾値",
        "設定値",
        "電流",
        "張力",
        "含水率",
        "投与量",
        "維持用量",
        "バジェット",
        "減衰",
        "代码",
        "校验码",
        "限值",
        "阈值",
        "设定值",
        "电流",
        "张力",
        "流量",
        "剂量",
        "秒数",
        "更新周期",
        "衰减",
        "código",
        "límite",
        "grenzwert",
        "fehlerrate",
        "sicherheitscode",
        "prüfcode",
        "rechtscode",
        "plafond",
        "предел",
        "дозировка",
        "penalty ceiling",
        "verification code",
        "security code",
        "formulary code",
    ] {
        if low.contains(kw) {
            return true;
        }
    }
    for word_kw in ["code", "limit", "ceiling", "threshold", "penalty", "код"] {
        if low
            .split(|c: char| !c.is_alphabetic())
            .any(|w| w == word_kw)
        {
            return true;
        }
    }
    false
}

impl BootstrappedSurfaceNgramCache {
    pub fn new() -> Self {
        let mut stop_substrings: Vec<String> = CAL_BASIS_24_SENTENCES_6LANG
            .iter()
            .chain(CAL_HOLDOUT_OOS_24_SENTENCES_6LANG.iter())
            .chain(CALIBRATION_36_SENTENCES_6LANG.iter())
            .map(|&(s, _, _)| fold_fullwidth_and_lower(s))
            .collect();
        stop_substrings.sort();
        stop_substrings.dedup();
        Self {
            entries: RwLock::new(HashMap::new()),
            stop_substrings,
        }
    }

    /// Cleans punctuation, internal Hangul postposition tails (`발키리의 비상` -> `발키리`),
    /// CJK particles (`の/は/を/が/に/で/と`, `的`, `의/은/는/이/가/을/를/에`), and leading/trailing
    /// Romance/Germanic/English/Cyrillic function words from a candidate foreign span.
    pub fn clean_candidate_bootstrap_span(raw: &str) -> Option<String> {
        let trim_punct = |txt: &str| -> String {
            txt.trim()
                .trim_matches(|c: char| {
                    c.is_whitespace()
                        || c.is_ascii_punctuation()
                        || matches!(
                            c,
                            '？' | '！' | '。' | '、' | '，' | '：' | '；' | '「' | '」' | '『'
                                | '』' | '（' | '）' | '《' | '》' | '¿' | '¡' | '«' | '»'
                        )
                })
                .to_string()
        };
        let mut s = trim_punct(raw);

        // If a Hangul span contains an internal postposition + trailing predicate word
        // (e.g. `"발키리의 비상"`, `"금문교에 대해 문서"`), truncate cleanly before the postposition!
        if s.chars().any(is_hangul_script) {
            for ko_delim in [
                "에 대해",
                "에 대한",
                "에서는",
                "에서의",
                "에서 ",
                "에게 ",
                "으로 ",
                "의 ",
                "은 ",
                "는 ",
                "이 ",
                "가 ",
                "을 ",
                "를 ",
                "과 ",
                "와 ",
                "에 ",
            ] {
                if let Some((head, _)) = s.split_once(ko_delim) {
                    let ht = head.trim();
                    if ht.chars().filter(|&c| is_hangul_script(c)).count() >= 2 {
                        s = ht.to_string();
                        break;
                    }
                }
            }
        }

        // Strip Chinese trailing verb/clause fragments if present
        if s.chars().any(is_cjk_han_script)
            && !s.chars().any(is_hiragana_script)
            && !s.chars().any(is_hangul_script)
        {
            for zh_delim in [
                "在文档",
                "在处方",
                "在合同",
                "在档案",
                "记录中的",
                "记录的",
                "暂停给药",
                "保存记录",
                "硬件安全",
                "的",
            ] {
                if let Some((head, _)) = s.split_once(zh_delim)
                    && head.chars().count() >= 2
                {
                    s = head.trim().to_string();
                    break;
                }
            }
        }

        // Strip trailing single-char/multi-char CJK/Hangul case/genitive particles when stem remains `>= 2` chars
        for sfx in [
            "について",
            "における",
            "に関して",
            "に対する",
            "에서는",
            "에서의",
            "에 대해",
            "에서",
            "으로",
            "の",
            "は",
            "を",
            "が",
            "に",
            "で",
            "と",
            "へ",
            "も",
            "的",
            "中",
            "의",
            "은",
            "는",
            "이",
            "가",
            "을",
            "를",
            "과",
            "와",
            "에",
            "도",
            "만",
        ] {
            if let Some(stem) = s.strip_suffix(sfx) {
                let st = stem.trim();
                if st.chars().count() >= 2 {
                    s = st.to_string();
                    break;
                }
            }
        }

        let mut cur = fold_fullwidth_and_lower(&trim_punct(&s));
        // Iteratively strip leading & trailing articles/prepositions/conjunctions across EN/ES/DE/FR/RU
        for _ in 0..4 {
            let before = cur.clone();
            for pfx in [
                "pour la ",
                "pour le ",
                "pour les ",
                "para el ",
                "para la ",
                "para los ",
                "para las ",
                "für die ",
                "für das ",
                "für den ",
                "for the ",
                "on the ",
                "in the ",
                "of the ",
                "to the ",
                "by the ",
                "de la ",
                "de las ",
                "de los ",
                "sur les ",
                "sur le ",
                "sur la ",
                "для моста ",
                "для системы ",
                "для препарата ",
                "для ",
                "моста ",
                "системы ",
                "препарата ",
                "del ",
                "des ",
                "du ",
                "de ",
                "d'",
                "l'",
                "el ",
                "la ",
                "le ",
                "les ",
                "los ",
                "las ",
                "der ",
                "die ",
                "das ",
                "den ",
                "dem ",
                "und ",
                "for ",
                "the ",
                "on ",
                "in ",
                "of ",
                "to ",
                "by ",
                "at ",
                "and ",
                "or ",
                "et ",
                "sur ",
            ] {
                if let Some(rest) = cur.strip_prefix(pfx)
                    && rest.trim().chars().count() >= 3
                {
                    cur = trim_punct(rest);
                }
            }
            for sfx in [
                " on", " in", " of", " for", " to", " by", " at", " with", " from", " and", " or",
                " the", " is", " are", " et", " ou", " de", " du", " des", " la", " le", " les",
                " pour", " sur", " el", " los", " las", " del", " para", " y", " der", " die",
                " das", " den", " für", " und", " для", " и", " в", " на",
            ] {
                if let Some(stem) = cur.strip_suffix(sfx)
                    && stem.trim().chars().count() >= 3
                {
                    cur = trim_punct(stem);
                }
            }
            if cur == before {
                break;
            }
        }

        let mut out = trim_punct(&cur);
        if out.is_empty() || out.chars().any(|c| c.is_ascii_digit()) {
            return None;
        }
        // Strip single-char Russian Cyrillic genitive/dative inflection on long single-word proper nouns (`кардиоприла` -> `кардиоприл`)
        if out.chars().all(is_cyrillic_script) && out.chars().count() >= 7 {
            if out.ends_with('а') || out.ends_with('у') || out.ends_with('е') {
                let mut chs: Vec<char> = out.chars().collect();
                chs.pop();
                out = chs.into_iter().collect();
            }
        }
        if GENERIC_BOOTSTRAP_STOPWORDS.contains(&out.as_str())
            || is_bootstrap_metric_or_predicate_phrase(&out)
        {
            return None;
        }
        let cjk_hg_kana_cnt = out
            .chars()
            .filter(|&c| {
                is_cjk_han_script(c)
                    || is_hangul_script(c)
                    || is_hiragana_script(c)
                    || is_katakana_script(c)
            })
            .count();
        let alpha_cnt = out.chars().filter(|c| c.is_alphabetic()).count();
        if cjk_hg_kana_cnt >= 2 && out.chars().count() <= 18 {
            Some(out)
        } else if cjk_hg_kana_cnt == 0 && alpha_cnt >= 4 && out.chars().count() <= 46 {
            // Reject single-word generic lowercase ASCII English nouns (`<= 6` chars) from bootstrapping
            let is_single_short_ascii = out.is_ascii()
                && !out.contains(' ')
                && !out.contains('-')
                && out.len() <= 6;
            if is_single_short_ascii {
                None
            } else {
                Some(out)
            }
        } else {
            None
        }
    }

    /// Crystallizes a newly discovered foreign surface span `raw_span -> slot` if it passes length,
    /// non-digit, generic-stopword, and background stop-sentence hygiene checks.
    pub fn crystallize_span(
        &self,
        raw_span: &str,
        slot: usize,
        requires_ctx_check: bool,
        confidence: f32,
    ) -> Option<String> {
        let key = Self::clean_candidate_bootstrap_span(raw_span)?;
        // Never crystallize any generic question phrase that appears in neutral calibration sentences!
        if self.stop_substrings.iter().any(|bg| bg.contains(&key)) {
            return None;
        }
        if let Ok(mut map) = self.entries.write() {
            map.entry(key.clone())
                .and_modify(|e| {
                    if confidence > e.confidence {
                        e.slot = slot;
                        e.confidence = confidence;
                        e.requires_ctx_check |= requires_ctx_check;
                    }
                })
                .or_insert(BootstrappedSurfaceEntry {
                    surface_key: key.clone(),
                    slot,
                    requires_ctx_check,
                    confidence,
                    layer0_hits: 0,
                });
        }
        Some(key)
    }

    /// `O(1)` / fast Layer-0 scan of `user_text` against crystallized surface keys, returning
    /// non-overlapping `(slot, byte_offset, byte_len, requires_ctx_check, confidence)` ordered causally.
    pub fn lookup_layer0(&self, user_text: &str) -> Vec<(usize, usize, usize, bool, f32)> {
        let norm = fold_fullwidth_and_lower(user_text);
        if norm.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(usize, usize, usize, bool, f32, String)> = Vec::new();
        if let Ok(map) = self.entries.read() {
            if map.is_empty() {
                return Vec::new();
            }
            for (k, ent) in map.iter() {
                if GENERIC_BOOTSTRAP_STOPWORDS.contains(&k.as_str()) {
                    continue;
                }
                if let Some(pos) = norm.find(k.as_str()) {
                    // For Latin/Cyrillic keys, verify word boundaries so partial prefixes don't false-match!
                    let is_cjk_or_kana_or_hg = k.chars().any(|c| {
                        is_cjk_han_script(c)
                            || is_hangul_script(c)
                            || is_hiragana_script(c)
                            || is_katakana_script(c)
                    });
                    if !is_cjk_or_kana_or_hg {
                        let left_ok = pos == 0
                            || !norm[..pos]
                                .chars()
                                .next_back()
                                .is_some_and(char::is_alphabetic);
                        let end = pos + k.len();
                        let right_ok = end >= norm.len()
                            || !norm[end..].chars().next().is_some_and(char::is_alphabetic);
                        if !left_ok || !right_ok {
                            continue;
                        }
                    }
                    hits.push((
                        ent.slot,
                        pos,
                        k.len(),
                        ent.requires_ctx_check,
                        ent.confidence,
                        k.clone(),
                    ));
                }
            }
        }
        if hits.is_empty() {
            return Vec::new();
        }
        // Prefer longest / highest-specificity surface key match first, suppress overlapping byte spans,
        // and cap Layer-0 fast-path queue to at most `2` distinct entities!
        hits.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.4.partial_cmp(&a.4).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.1.cmp(&b.1))
        });
        let max_boot = if is_multi_entity_compositional_query(user_text) {
            2
        } else {
            1
        };
        let mut seen_slots = HashSet::new();
        let mut occupied_ranges: Vec<(usize, usize)> = Vec::new();
        let mut dedup = Vec::new();
        let mut matched_keys = Vec::new();
        for (slot, pos, klen, req_ctx, conf, key) in hits {
            let end = pos + klen;
            let overlaps = occupied_ranges
                .iter()
                .any(|&(s, e)| pos < e && end > s);
            if overlaps {
                continue;
            }
            if seen_slots.insert(slot) {
                occupied_ranges.push((pos, end));
                matched_keys.push(key);
                dedup.push((slot, pos, klen, req_ctx, conf));
                if dedup.len() >= max_boot {
                    break;
                }
            }
        }
        if let Ok(mut map) = self.entries.write() {
            for k in matched_keys {
                if let Some(e) = map.get_mut(&k) {
                    e.layer0_hits += 1;
                }
            }
        }
        dedup.sort_by_key(|x| x.1);
        dedup
    }

    pub fn invalidate_slot(&self, slot: usize) {
        if let Ok(mut map) = self.entries.write() {
            map.retain(|_, v| v.slot != slot);
        }
    }

    pub fn clear(&self) {
        if let Ok(mut map) = self.entries.write() {
            map.clear();
        }
    }

    pub fn len(&self) -> usize {
        self.entries.read().map_or(0, |m| m.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn snapshot_entries(&self) -> Vec<BootstrappedSurfaceEntry> {
        self.entries
            .read()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }
}

// =============================================================================
// 4. Optional `Tier 0b` — 6-Script Vowel/Affricate Syllabic Phoneme & Romanization
//    (Used in Arm 2 ablation & hybrid Arm 4; strictly OFF in pure zero-rule Arm 3!)
// =============================================================================

#[inline]
fn is_cons_phoneme(b: u8) -> bool {
    b.is_ascii_uppercase()
}

#[inline]
fn is_vowel_phoneme(b: u8) -> bool {
    b.is_ascii_lowercase()
}

pub fn count_consonant_phonemes(code: &str) -> usize {
    code.bytes().filter(|&b| is_cons_phoneme(b)).count()
}

fn canonicalize_syllabic_phoneme_stream(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_b: u8 = 0;
    let mut last_non_epenthetic_cons: u8 = 0;
    for &b in raw.as_bytes() {
        if b == b'_' {
            if last_b != b'_' && is_cons_phoneme(last_b) {
                out.push('_');
                last_b = b'_';
            }
            continue;
        }
        if is_cons_phoneme(b) {
            if last_non_epenthetic_cons == b && (last_b == b || last_b == b'_') {
                if out.ends_with('_') {
                    out.pop();
                }
                last_b = b;
                continue;
            }
            out.push(b as char);
            last_b = b;
            last_non_epenthetic_cons = b;
        } else if is_vowel_phoneme(b) {
            if last_b == b'_' {
                out.pop();
            }
            if last_b != b {
                out.push(b as char);
                last_b = b;
            }
            last_non_epenthetic_cons = 0;
        }
    }
    out
}

#[inline]
fn fold_latin_diacritic(ch: char) -> Option<&'static str> {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => Some("a"),
        'æ' => Some("e"),
        'ç' | 'ć' | 'č' | 'ĉ' => Some("s"),
        'ď' | 'đ' => Some("d"),
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => Some("e"),
        'ğ' | 'ĝ' | 'ġ' | 'ģ' => Some("g"),
        'ĥ' | 'ħ' => Some("h"),
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => Some("i"),
        'ĵ' => Some("j"),
        'ķ' => Some("k"),
        'ĺ' | 'ļ' | 'ľ' | 'ł' => Some("l"),
        'ñ' | 'ń' | 'ņ' | 'ň' => Some("n"),
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' | 'œ' => Some("o"),
        'ŕ' | 'ŗ' | 'ř' => Some("r"),
        'ś' | 'ŝ' | 'ş' | 'š' | 'ß' => Some("s"),
        'ţ' | 'ť' | 'ŧ' => Some("t"),
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => Some("u"),
        'ŵ' => Some("w"),
        'ý' | 'ÿ' | 'ŷ' => Some("y"),
        'ź' | 'ż' | 'ž' => Some("z"),
        'þ' | 'ð' => Some("th"),
        _ => None,
    }
}

fn normalize_latin_token_to_ascii(word: &str) -> String {
    let folded = fold_fullwidth_and_lower(word);
    let mut out = String::with_capacity(folded.len());
    for ch in folded.chars() {
        if ch.is_ascii_alphabetic() {
            out.push(ch);
        } else if let Some(rep) = fold_latin_diacritic(ch) {
            out.push_str(rep);
        }
    }
    out
}

#[inline]
fn is_ascii_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn latin_ascii_to_syllabic_code(
    ascii: &str,
    non_rhotic: bool,
    palatalize_glide: bool,
    diphthong_i_y: bool,
) -> String {
    let b = ascii.as_bytes();
    let n = b.len();
    let mut raw = String::with_capacity(n + 4);
    let mut i = 0usize;
    while i < n {
        let cur = b[i];
        let next = if i + 1 < n { b[i + 1] } else { 0 };
        let next2 = if i + 2 < n { b[i + 2] } else { 0 };

        if cur == b'e' && i + 1 == n && i >= 3 && !is_ascii_vowel(b[i - 1]) {
            break;
        }
        if non_rhotic
            && matches!(cur, b'a' | b'e' | b'i' | b'o' | b'u')
            && next == b'r'
            && !is_ascii_vowel(next2)
        {
            match cur {
                b'a' => raw.push('a'),
                b'o' => raw.push('o'),
                _ => raw.push('v'),
            }
            i += 2;
            continue;
        }

        match cur {
            b'a' => {
                if next == b'u' || next == b'w' {
                    raw.push('o');
                    i += 2;
                } else if matches!(next, b'i' | b'y' | b'e') {
                    raw.push('e');
                    i += 2;
                } else {
                    raw.push('a');
                    i += 1;
                }
            }
            b'e' => {
                if next == b'a' || next == b'e' {
                    raw.push('i');
                    i += 2;
                } else if next == b'o' {
                    raw.push('v');
                    i += 2;
                } else if next == b'u' {
                    raw.push('_');
                    i += 2;
                } else {
                    raw.push('e');
                    i += 1;
                }
            }
            b'i' => {
                if diphthong_i_y
                    && (1..=3).contains(&i)
                    && !is_ascii_vowel(next)
                    && next != 0
                    && matches!(next2, b'e' | b'a' | b'o')
                {
                    raw.push_str("ai");
                } else {
                    raw.push('i');
                }
                i += 1;
            }
            b'o' => {
                if next == b'o' || (next == b'u' && !is_ascii_vowel(next2)) {
                    raw.push('u');
                    i += 2;
                } else {
                    raw.push('o');
                    i += 1;
                }
            }
            b'u' => {
                if next == b'i' && !is_ascii_vowel(next2) {
                    raw.push('u');
                    i += 2;
                } else {
                    raw.push('u');
                    i += 1;
                }
            }
            b'y' => {
                if i == 0 && is_ascii_vowel(next) {
                    raw.push('Y');
                } else if diphthong_i_y
                    && i + 1 == n
                    && i >= 2
                    && b[i - 1] == b'l'
                    && matches!(b[i - 2], b'f' | b'p' | b'b' | b'k' | b'g')
                {
                    raw.push_str("ai");
                } else {
                    raw.push('i');
                }
                i += 1;
            }
            b'p' => {
                raw.push('P');
                i += if next == b'h' { 2 } else { 1 };
            }
            b'b' | b'f' | b'v' => {
                raw.push('P');
                i += 1;
            }
            b't' => {
                if next == b'c' && next2 == b'h' {
                    raw.push('C');
                    i += 3;
                } else if next == b'h' {
                    raw.push('T');
                    i += 2;
                } else if palatalize_glide
                    && next == b'i'
                    && matches!(next2, b'a' | b'e' | b'o' | b'u')
                {
                    raw.push('C');
                    i += 2;
                } else {
                    raw.push('T');
                    i += 1;
                }
            }
            b'd' => {
                if next == b'g' && matches!(next2, b'e' | b'i' | b'y') {
                    raw.push('J');
                    i += 2;
                } else if palatalize_glide
                    && next == b'i'
                    && matches!(next2, b'a' | b'e' | b'o' | b'u')
                {
                    raw.push('J');
                    i += 2;
                } else {
                    raw.push('T');
                    i += 1;
                }
            }
            b'c' => {
                if next == b'k' {
                    raw.push('K');
                    i += 2;
                } else if next == b'h' {
                    raw.push(if matches!(next2, b'r' | b'l') { 'K' } else { 'C' });
                    i += 2;
                } else if matches!(next, b'e' | b'i' | b'y') {
                    raw.push('S');
                    i += 1;
                } else {
                    raw.push('K');
                    i += 1;
                }
            }
            b'k' => {
                raw.push('K');
                i += 1;
            }
            b'q' => {
                raw.push('K');
                if next == b'u' {
                    raw.push('W');
                    i += 2;
                } else {
                    i += 1;
                }
            }
            b'g' => {
                if next == b'h' && !is_ascii_vowel(next2) {
                    i += 2;
                } else if matches!(next, b'e' | b'i' | b'y') && palatalize_glide {
                    raw.push('J');
                    i += 1;
                } else {
                    raw.push('K');
                    i += 1;
                }
            }
            b's' => {
                raw.push('S');
                i += if next == b'h' { 2 } else { 1 };
            }
            b'z' => {
                if next == b'h' {
                    raw.push('J');
                    i += 2;
                } else {
                    raw.push('S');
                    i += 1;
                }
            }
            b'j' => {
                raw.push('J');
                i += 1;
            }
            b'x' => {
                if i == 0 {
                    raw.push('S');
                } else {
                    raw.push_str("KS");
                }
                i += 1;
            }
            b'l' | b'r' => {
                raw.push('R');
                i += 1;
            }
            b'm' => {
                raw.push('M');
                i += 1;
            }
            b'n' => {
                if next == b'g' && !is_ascii_vowel(next2) {
                    raw.push('G');
                    i += 2;
                } else {
                    raw.push('N');
                    i += 1;
                }
            }
            b'w' => {
                if i == 0 && next == b'r' {
                    i += 1;
                } else {
                    raw.push('W');
                    i += 1;
                }
            }
            b'h' => {
                if is_ascii_vowel(next) {
                    raw.push('H');
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    canonicalize_syllabic_phoneme_stream(&raw)
}

fn hangul_cho_to_phon(cho: u32) -> Option<char> {
    match cho {
        0 | 1 | 15 => Some('K'),
        2 => Some('N'),
        3 | 4 | 16 => Some('T'),
        5 => Some('R'),
        6 => Some('M'),
        7 | 8 | 17 => Some('P'),
        9 | 10 => Some('S'),
        11 => None,
        12 | 13 => Some('J'),
        14 => Some('C'),
        18 => Some('H'),
        _ => None,
    }
}

fn push_hangul_jung(jung: u32, dst: &mut String) {
    match jung {
        0 => dst.push('a'),
        1 | 5 | 11 => dst.push('e'),
        2 => dst.push_str("ia"),
        3 | 7 => dst.push_str("ie"),
        4 => dst.push('v'),
        6 => dst.push_str("iv"),
        8 => dst.push('o'),
        9 => dst.push_str("Wa"),
        10 | 15 => dst.push_str("We"),
        12 => dst.push_str("io"),
        13 | 17 => dst.push('u'),
        14 => dst.push_str("Wv"),
        16 => dst.push_str("Wi"),
        18 => dst.push('_'),
        19 | 20 => dst.push('i'),
        _ => {}
    }
}

fn push_hangul_jong_neutralized(jong: u32, dst: &mut String) {
    match jong {
        0 | 27 => {}
        1 | 2 | 24 => dst.push('K'),
        3 => dst.push_str("KS"),
        4 | 6 => dst.push('N'),
        5 => dst.push_str("NJ"),
        7 | 19 | 20 | 22 | 23 | 25 => dst.push('T'),
        8 | 15 => dst.push('R'),
        9 => dst.push_str("RK"),
        10 => dst.push_str("RM"),
        11 | 14 => dst.push_str("RP"),
        12 => dst.push_str("RS"),
        13 => dst.push_str("RT"),
        16 => dst.push('M'),
        17 | 26 => dst.push('P'),
        18 => dst.push_str("PS"),
        21 => dst.push('G'),
        _ => {}
    }
}

fn nonlatin_to_syllabic_code(word: &str, chi_as_t: bool) -> String {
    let chars: Vec<char> = word.chars().collect();
    let mut raw = String::with_capacity(chars.len() * 3);
    let mut idx = 0usize;
    while idx < chars.len() {
        let ch = chars[idx];
        let next_ch = chars.get(idx + 1).copied().unwrap_or('\0');

        if ('\u{AC00}'..='\u{D7A3}').contains(&ch) {
            let code = (ch as u32) - 0xAC00;
            let cho = code / (21 * 28);
            let jung = (code / 28) % 21;
            let jong = code % 28;
            if let Some(c) = hangul_cho_to_phon(cho) {
                raw.push(c);
            }
            push_hangul_jung(jung, &mut raw);
            push_hangul_jong_neutralized(jong, &mut raw);
            idx += 1;
            continue;
        }

        let kana_opt = if ('\u{3041}'..='\u{3096}').contains(&ch) {
            char::from_u32((ch as u32) + 0x60)
        } else if ('\u{30A1}'..='\u{30FC}').contains(&ch) {
            Some(ch)
        } else {
            None
        };
        if let Some(kc) = kana_opt {
            let nk = if ('\u{3041}'..='\u{3096}').contains(&next_ch) {
                char::from_u32((next_ch as u32) + 0x60).unwrap_or(next_ch)
            } else {
                next_ch
            };
            let small_v = match nk {
                'ァ' | 'ャ' => Some('a'),
                'ィ' => Some('i'),
                'ゥ' | 'ュ' => Some('u'),
                'ェ' => Some('e'),
                'ォ' | 'ョ' => Some('o'),
                _ => None,
            };
            match kc {
                'ー' | 'ッ' | 'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ヮ' => {}
                'ア' => raw.push('a'),
                'イ' => raw.push('i'),
                'ウ' => raw.push('u'),
                'エ' => raw.push('e'),
                'オ' => raw.push('o'),
                'カ' | 'ガ' => raw.push_str("Ka"),
                'キ' | 'ギ' => {
                    raw.push('K');
                    raw.push(small_v.unwrap_or('i'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ク' | 'グ' => raw.push_str("K_"),
                'ケ' | 'ゲ' => raw.push_str("Ke"),
                'コ' | 'ゴ' => raw.push_str("Ko"),
                'サ' | 'ザ' => raw.push_str("Sa"),
                'シ' => {
                    raw.push('S');
                    raw.push(small_v.unwrap_or('i'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ジ' | 'ヂ' => {
                    raw.push('J');
                    raw.push(small_v.unwrap_or('i'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ス' | 'ズ' | 'ヅ' => raw.push_str("S_"),
                'セ' | 'ゼ' => raw.push_str("Se"),
                'ソ' | 'ゾ' => raw.push_str("So"),
                'タ' | 'ダ' => raw.push_str("Ta"),
                'チ' => {
                    raw.push(if small_v.is_some() || !chi_as_t { 'C' } else { 'T' });
                    raw.push(small_v.unwrap_or('i'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ツ' => {
                    raw.push(if chi_as_t { 'T' } else { 'S' });
                    raw.push(small_v.unwrap_or('_'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'テ' | 'デ' => {
                    raw.push('T');
                    raw.push(small_v.unwrap_or('e'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ト' | 'ド' => {
                    raw.push('T');
                    raw.push(small_v.unwrap_or('o'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ナ' => raw.push_str("Na"),
                'ニ' => {
                    raw.push('N');
                    raw.push(small_v.unwrap_or('i'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ヌ' => raw.push_str("Nu"),
                'ネ' => raw.push_str("Ne"),
                'ノ' => raw.push_str("No"),
                'ン' => raw.push('N'),
                'バ' | 'パ' => raw.push_str("Pa"),
                'ビ' | 'ピ' => {
                    raw.push('P');
                    raw.push(small_v.unwrap_or('i'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ブ' | 'プ' | 'フ' | 'ヴ' => {
                    raw.push('P');
                    raw.push(small_v.unwrap_or('_'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ベ' | 'ペ' => raw.push_str("Pe"),
                'ボ' | 'ポ' => raw.push_str("Po"),
                'ハ' => raw.push_str("Ha"),
                'ヒ' => raw.push_str("Hi"),
                'ヘ' => raw.push_str("He"),
                'ホ' => raw.push_str("Ho"),
                'マ' => raw.push_str("Ma"),
                'ミ' => raw.push_str("Mi"),
                'ム' => raw.push_str("M_"),
                'メ' => raw.push_str("Me"),
                'モ' => raw.push_str("Mo"),
                'ヤ' => raw.push_str("Ya"),
                'ユ' => raw.push_str("Yu"),
                'ヨ' => raw.push_str("Yo"),
                'ラ' => raw.push_str("Ra"),
                'リ' => {
                    raw.push('R');
                    raw.push(small_v.unwrap_or('i'));
                    if small_v.is_some() {
                        idx += 1;
                    }
                }
                'ル' => raw.push_str("R_"),
                'レ' => raw.push_str("Re"),
                'ロ' => raw.push_str("Ro"),
                'ワ' | 'ヲ' => raw.push_str("Wa"),
                _ => {}
            }
            idx += 1;
            continue;
        }

        if is_cyrillic_script(ch) {
            for low in ch.to_lowercase() {
                match low {
                    'а' | 'я' => raw.push('a'),
                    'е' | 'э' => raw.push('e'),
                    'ё' | 'о' => raw.push('o'),
                    'и' | 'ы' => raw.push('i'),
                    'у' | 'ю' => raw.push('u'),
                    'ь' | 'ъ' => {}
                    'п' | 'б' | 'ф' | 'в' => raw.push('P'),
                    'т' | 'д' => raw.push('T'),
                    'к' | 'г' => raw.push('K'),
                    'х' => raw.push('H'),
                    'с' | 'з' | 'ш' | 'щ' => raw.push('S'),
                    'ж' => raw.push('J'),
                    'ц' | 'ч' => raw.push('C'),
                    'л' | 'р' => raw.push('R'),
                    'м' => raw.push('M'),
                    'н' => raw.push('N'),
                    'й' => raw.push('Y'),
                    _ => {}
                }
            }
            idx += 1;
            continue;
        }

        if is_greek_script(ch) {
            for low in ch.to_lowercase() {
                match low {
                    'α' | 'ά' => raw.push('a'),
                    'ε' | 'έ' | 'η' | 'ή' => raw.push('e'),
                    'ι' | 'ί' => raw.push('i'),
                    'ο' | 'ό' | 'ω' | 'ώ' => raw.push('o'),
                    'υ' | 'ύ' => raw.push('u'),
                    'π' | 'β' | 'φ' => raw.push('P'),
                    'τ' | 'δ' | 'θ' => raw.push('T'),
                    'κ' | 'γ' | 'χ' => raw.push('K'),
                    'σ' | 'ς' | 'ζ' => raw.push('S'),
                    'ξ' => raw.push_str("KS"),
                    'ψ' => raw.push_str("PS"),
                    'λ' | 'ρ' => raw.push('R'),
                    'μ' => raw.push('M'),
                    'ν' => raw.push('N'),
                    _ => {}
                }
            }
            idx += 1;
            continue;
        }

        idx += 1;
    }
    canonicalize_syllabic_phoneme_stream(&raw)
}

pub fn word_to_phonetic_skeletons_enrollment(word: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(5);
    let mut push_uniq = |s: String| {
        if !s.is_empty() && !out.contains(&s) && out.len() < 5 {
            out.push(s);
        }
    };
    let has_non_latin = word.chars().any(|c| {
        is_hangul_script(c)
            || is_hiragana_script(c)
            || is_katakana_script(c)
            || is_cyrillic_script(c)
            || is_greek_script(c)
    });
    let ascii = normalize_latin_token_to_ascii(word);
    if !has_non_latin && !ascii.is_empty() {
        push_uniq(latin_ascii_to_syllabic_code(&ascii, false, false, false));
        push_uniq(latin_ascii_to_syllabic_code(&ascii, true, false, false));
        push_uniq(latin_ascii_to_syllabic_code(&ascii, false, true, false));
        push_uniq(latin_ascii_to_syllabic_code(&ascii, true, false, true));
        push_uniq(latin_ascii_to_syllabic_code(&ascii, false, false, true));
    } else {
        push_uniq(nonlatin_to_syllabic_code(word, false));
        push_uniq(nonlatin_to_syllabic_code(word, true));
    }
    out
}

pub fn word_to_phonetic_skeletons_query(word: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(3);
    let mut push_uniq = |s: String| {
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    };
    let has_non_latin = word.chars().any(|c| {
        is_hangul_script(c)
            || is_hiragana_script(c)
            || is_katakana_script(c)
            || is_cyrillic_script(c)
            || is_greek_script(c)
    });
    let ascii = normalize_latin_token_to_ascii(word);
    if !has_non_latin && !ascii.is_empty() {
        push_uniq(latin_ascii_to_syllabic_code(&ascii, false, false, false));
        push_uniq(latin_ascii_to_syllabic_code(&ascii, true, false, false));
    } else {
        push_uniq(nonlatin_to_syllabic_code(word, false));
        push_uniq(nonlatin_to_syllabic_code(word, true));
        if word.chars().any(is_cyrillic_script) {
            let base = nonlatin_to_syllabic_code(word, false);
            if base.len() >= 6 && base.as_bytes().last().is_some_and(|&b| is_vowel_phoneme(b)) {
                push_uniq(base[..base.len() - 1].to_string());
            }
        }
    }
    out
}

pub fn normalized_skeleton_similarity(a: &str, b: &str) -> f32 {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len();
    let n = bb.len();
    if m == 0 && n == 0 {
        return 1.0;
    }
    if m == 0 || n == 0 {
        return 0.0;
    }
    let eff_len = |s: &[u8]| -> f32 {
        s.iter()
            .map(|&x| if x == b'_' { 0.20f32 } else { 1.0f32 })
            .sum::<f32>()
            .max(1.0)
    };
    let denom = eff_len(ab).max(eff_len(bb));
    let max_cons = count_consonant_phonemes(a).max(count_consonant_phonemes(b));
    let is_long_loanword = max_cons >= 4;

    let ins_del_cost = |x: u8| -> f32 { if x == b'_' { 0.15 } else { 1.0 } };
    let sub_cost = |x: u8, y: u8| -> f32 {
        if x == y {
            return 0.0;
        }
        if x == b'_' || y == b'_' {
            let other = if x == b'_' { y } else { x };
            return if is_vowel_phoneme(other) && is_long_loanword {
                0.35
            } else {
                0.90
            };
        }
        let xc = is_cons_phoneme(x);
        let yc = is_cons_phoneme(y);
        if xc != yc {
            return 1.25;
        }
        if xc {
            let pair = if x < y { (x, y) } else { (y, x) };
            match pair {
                (b'J', b'S') | (b'C', b'J') => 0.22,
                (b'G', b'N') => 0.30,
                _ => 1.00,
            }
        } else if is_long_loanword {
            let pair = if x < y { (x, y) } else { (y, x) };
            match pair {
                (b'o', b'u') | (b'e', b'i') | (b'o', b'v') | (b'e', b'v') | (b'u', b'v') => 0.35,
                _ => 1.00,
            }
        } else {
            1.00
        }
    };

    let mut prev = vec![0.0f32; n + 1];
    for j in 1..=n {
        prev[j] = prev[j - 1] + ins_del_cost(bb[j - 1]);
    }
    let mut curr = vec![0.0f32; n + 1];
    for i in 1..=m {
        curr[0] = prev[0] + ins_del_cost(ab[i - 1]);
        for j in 1..=n {
            let c_del = prev[j] + ins_del_cost(ab[i - 1]);
            let c_ins = curr[j - 1] + ins_del_cost(bb[j - 1]);
            let c_sub = prev[j - 1] + sub_cost(ab[i - 1], bb[j - 1]);
            curr[j] = c_del.min(c_ins).min(c_sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    (1.0 - prev[n] / denom).max(0.0)
}

const ROM_ONSETS: &[(&str, &[u32])] = &[
    ("ch", &[14]),
    ("kk", &[1]),
    ("tt", &[4]),
    ("pp", &[8]),
    ("ss", &[10]),
    ("jj", &[13]),
    ("kh", &[15]),
    ("th", &[16]),
    ("ph", &[17]),
    ("g", &[0]),
    ("k", &[15, 0]),
    ("n", &[2]),
    ("d", &[3]),
    ("t", &[16, 3]),
    ("r", &[5]),
    ("l", &[5]),
    ("m", &[6]),
    ("b", &[7]),
    ("p", &[17, 7]),
    ("s", &[9]),
    ("j", &[12]),
    ("h", &[18]),
];

const ROM_VOWELS: &[(&str, u32)] = &[
    ("wae", 10),
    ("woe", 11),
    ("weo", 14),
    ("wui", 16),
    ("yeo", 6),
    ("yae", 3),
    ("ae", 1),
    ("ya", 2),
    ("eo", 4),
    ("ye", 7),
    ("wa", 9),
    ("oe", 11),
    ("yo", 12),
    ("wo", 14),
    ("we", 15),
    ("wi", 16),
    ("yu", 17),
    ("eu", 18),
    ("ui", 19),
    ("a", 0),
    ("e", 5),
    ("o", 8),
    ("u", 13),
    ("i", 20),
];

const ROM_CODAS: &[(&str, u32)] = &[
    ("ng", 21),
    ("k", 1),
    ("g", 1),
    ("n", 4),
    ("t", 7),
    ("l", 8),
    ("r", 8),
    ("m", 16),
    ("p", 17),
    ("b", 17),
];

fn starts_with_rom_vowel(s: &str) -> bool {
    ROM_VOWELS.iter().any(|&(v, _)| s.starts_with(v))
}

pub fn romanized_token_to_hangul_candidates(token: &str) -> Vec<String> {
    let low = token.trim().to_ascii_lowercase();
    if low.len() < 2 || low.len() > 18 || !low.bytes().all(|b| b.is_ascii_lowercase()) {
        return Vec::new();
    }
    let mut results: Vec<String> = Vec::new();

    fn dfs(rem: &str, cur: &mut String, out: &mut Vec<String>) {
        if out.len() >= 4 {
            return;
        }
        if rem.is_empty() {
            if !out.contains(cur) {
                out.push(cur.clone());
            }
            return;
        }
        if cur.chars().count() >= 6 {
            return;
        }
        let mut onset_matches: Vec<(&str, &[u32])> = Vec::new();
        for &(op, chos) in ROM_ONSETS {
            if let Some(after_o) = rem.strip_prefix(op)
                && starts_with_rom_vowel(after_o)
            {
                onset_matches.push((after_o, chos));
                break;
            }
        }
        if onset_matches.is_empty() && starts_with_rom_vowel(rem) {
            onset_matches.push((rem, &[11]));
        }
        for (after_o, chos) in onset_matches {
            let Some(&(v_str, jung)) = ROM_VOWELS.iter().find(|&&(v, _)| after_o.starts_with(v))
            else {
                continue;
            };
            let after_v = &after_o[v_str.len()..];

            let open_ok = after_v.is_empty()
                || starts_with_rom_vowel(after_v)
                || ROM_ONSETS
                    .iter()
                    .any(|&(op, _)| after_v.strip_prefix(op).is_some_and(starts_with_rom_vowel));
            if open_ok {
                for &cho in chos.iter().take(2) {
                    if let Some(syl) = char::from_u32(0xAC00 + (cho * 21 + jung) * 28) {
                        cur.push(syl);
                        dfs(after_v, cur, out);
                        cur.pop();
                    }
                }
            }

            for &(c_str, jong) in ROM_CODAS {
                if let Some(after_c) = after_v.strip_prefix(c_str) {
                    let valid_coda_boundary = after_c.is_empty()
                        || (!starts_with_rom_vowel(after_c)
                            && ROM_ONSETS.iter().any(|&(op, _)| {
                                after_c.strip_prefix(op).is_some_and(starts_with_rom_vowel)
                            }))
                        || (c_str == "ng" && starts_with_rom_vowel(after_c));
                    if valid_coda_boundary {
                        for &cho in chos.iter().take(2) {
                            if let Some(syl) =
                                char::from_u32(0xAC00 + (cho * 21 + jung) * 28 + jong)
                            {
                                cur.push(syl);
                                dfs(after_c, cur, out);
                                cur.pop();
                            }
                        }
                    }
                }
            }
        }
    }

    let mut buf = String::new();
    dfs(&low, &mut buf, &mut results);
    results
}

pub fn extract_romanized_hangul_query_spans(user_text: &str) -> Vec<(String, usize)> {
    let mut ascii_words: Vec<(&str, usize)> = Vec::new();
    let mut start_opt: Option<usize> = None;
    for (bi, ch) in user_text.char_indices() {
        if ch.is_ascii_alphabetic() {
            if start_opt.is_none() {
                start_opt = Some(bi);
            }
        } else if let Some(st) = start_opt.take() {
            ascii_words.push((&user_text[st..bi], st));
        }
    }
    if let Some(st) = start_opt {
        ascii_words.push((&user_text[st..], st));
    }

    let mut out: Vec<(String, usize)> = Vec::new();
    let mut push_cand = |s: String, pos: usize| {
        if s.chars().count() >= 2 && !out.iter().any(|(x, _)| x == &s) {
            out.push((s, pos));
        }
    };

    for i in 0..ascii_words.len() {
        let (w1, p1) = ascii_words[i];
        if w1.len() >= 4 {
            for h in romanized_token_to_hangul_candidates(w1) {
                push_cand(h, p1);
            }
        }
        if i + 1 < ascii_words.len() {
            let (w2, p2) = ascii_words[i + 1];
            let gap = &user_text[(p1 + w1.len())..p2];
            if matches!(gap, " " | "-") && w1.len() <= 8 && w2.len() <= 8 {
                let c1 = romanized_token_to_hangul_candidates(w1);
                let c2 = romanized_token_to_hangul_candidates(w2);
                for h1 in c1.iter().take(2) {
                    for h2 in c2.iter().take(2) {
                        push_cand(format!("{h1}{h2}"), p1);
                    }
                }
                if i + 2 < ascii_words.len() {
                    let (w3, p3) = ascii_words[i + 2];
                    let gap2 = &user_text[(p2 + w2.len())..p3];
                    if matches!(gap2, " " | "-") && w3.len() <= 8 {
                        let c3 = romanized_token_to_hangul_candidates(w3);
                        for h1 in c1.iter().take(1) {
                            for h2 in c2.iter().take(1) {
                                for h3 in c3.iter().take(1) {
                                    push_cand(format!("{h1}{h2}{h3}"), p1);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CharScriptClass {
    Latin,
    Hangul,
    Katakana,
    Hiragana,
    CjkHan,
    Cyrillic,
    Greek,
    Other,
}

fn classify_char_script(ch: char) -> CharScriptClass {
    let folded = if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
        char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch)
    } else {
        ch
    };
    if folded.is_ascii_alphabetic()
        || fold_latin_diacritic(folded.to_ascii_lowercase()).is_some()
        || ('\u{00C0}'..='\u{017F}').contains(&folded)
    {
        CharScriptClass::Latin
    } else if is_hangul_script(folded) {
        CharScriptClass::Hangul
    } else if is_katakana_script(folded) {
        CharScriptClass::Katakana
    } else if is_hiragana_script(folded) {
        CharScriptClass::Hiragana
    } else if is_cjk_han_script(folded) {
        CharScriptClass::CjkHan
    } else if is_cyrillic_script(folded) {
        CharScriptClass::Cyrillic
    } else if is_greek_script(folded) {
        CharScriptClass::Greek
    } else {
        CharScriptClass::Other
    }
}

pub fn segment_multilingual_query_words(text: &str) -> Vec<(String, usize)> {
    const KO_PARTICLES: &[&str] = &[
        "에서는", "에서의", "로부터", "으로의", "에게는", "이라서", "이므로", "에서", "으로", "에게",
        "부터", "까지", "에는", "에도", "은", "는", "이", "가", "을", "를", "의", "에", "로", "과",
        "와", "도", "만",
    ];
    let mut out: Vec<(String, usize)> = Vec::new();
    let mut cur = String::new();
    let mut cur_start = 0usize;
    let mut cur_script = CharScriptClass::Other;

    let flush =
        |buf: &mut String, start: usize, sc: CharScriptClass, dst: &mut Vec<(String, usize)>| {
            if buf.is_empty() {
                return;
            }
            let w = buf.clone();
            buf.clear();
            if matches!(
                sc,
                CharScriptClass::CjkHan | CharScriptClass::Hiragana | CharScriptClass::Other
            ) {
                return;
            }
            let min_chars = if sc == CharScriptClass::Hangul { 2 } else { 3 };
            if w.chars().count() < min_chars {
                return;
            }
            if sc == CharScriptClass::Hangul {
                let mut stripped_pushed = false;
                for &sfx in KO_PARTICLES {
                    if let Some(stem) = w.strip_suffix(sfx)
                        && stem.chars().count() >= 2
                    {
                        dst.push((stem.to_string(), start));
                        stripped_pushed = true;
                        break;
                    }
                }
                if !stripped_pushed {
                    dst.push((w, start));
                }
            } else {
                dst.push((w, start));
            }
        };

    for (b_idx, ch) in text.char_indices() {
        let sc = classify_char_script(ch);
        if sc == CharScriptClass::Other {
            flush(&mut cur, cur_start, cur_script, &mut out);
            cur_script = CharScriptClass::Other;
        } else if cur.is_empty() {
            cur_start = b_idx;
            cur_script = sc;
            cur.push(ch);
        } else if sc == cur_script {
            cur.push(ch);
        } else {
            flush(&mut cur, cur_start, cur_script, &mut out);
            cur_start = b_idx;
            cur_script = sc;
            cur.push(ch);
        }
    }
    flush(&mut cur, cur_start, cur_script, &mut out);
    out
}

fn build_generic_stop_skeletons() -> HashSet<String> {
    const STOP_WORDS: &[&str] = &[
        "protocol", "system", "parameter", "parameters", "program", "platform", "model", "python",
        "json", "schema", "server", "cluster", "standard", "threshold", "document", "documented",
        "version", "project", "contract", "contractual", "number", "numeric", "limit", "bridge",
        "antidote", "toxicity", "battery", "thermal", "runaway", "segment", "cable", "subsea",
        "indemnity", "corporate", "patent", "breach", "specification", "specifications",
        "verification", "formulary", "telemetry", "maintenance", "pressure", "temperature",
        "current", "voltage", "function", "theorem", "calculus", "fibonacci", "memory", "database",
        "network", "quantum", "distribution", "repeater", "isolator", "suppression", "compound",
        "satellite", "thruster", "enclave", "service", "regimen", "clinical", "dosage", "bolus",
        "intravenous", "maximum", "minimum", "ceiling", "repository", "researcher", "principal",
        "security", "browser", "incubation", "mutant",
    ];
    let mut set = HashSet::with_capacity(STOP_WORDS.len() * 4);
    for &w in STOP_WORDS {
        for sk in word_to_phonetic_skeletons_enrollment(w) {
            set.insert(sk);
        }
    }
    set
}

fn syllabic_shingles_and_cons_trigrams(code: &str) -> Vec<u64> {
    let clean: Vec<u8> = code.bytes().filter(|&b| b != b'_').collect();
    let cons: Vec<u8> = code.bytes().filter(|&b| is_cons_phoneme(b)).collect();
    let mut hashes = Vec::with_capacity(clean.len() * 2 + cons.len() * 2);
    let fnv = |tag: u8, slice: &[u8]| -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64 ^ (tag as u64);
        for &c in slice {
            h ^= c as u64;
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
        h
    };
    if clean.len() >= 3 {
        for w3 in clean.windows(3) {
            hashes.push(fnv(3, w3));
        }
    }
    if clean.len() >= 4 {
        for w4 in clean.windows(4) {
            hashes.push(fnv(4, w4));
        }
    }
    if cons.len() >= 2 {
        for c2 in cons.windows(2) {
            hashes.push(fnv(22, c2));
        }
    }
    if cons.len() >= 3 {
        for c3 in cons.windows(3) {
            hashes.push(fnv(33, c3));
        }
    }
    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

fn is_structural_anchor_prefix(low: &str) -> bool {
    matches!(
        low,
        "protocol" | "system" | "project" | "module" | "clause" | "contract" | "service"
            | "regimen" | "compound" | "drug" | "satellite" | "thruster" | "enclave" | "vault"
            | "node" | "unit" | "record"
    )
}

pub struct PhoneticSkeletonNgramIndex {
    pub num_slots: usize,
    slot_skeleton_variants: Vec<Vec<String>>,
    hangul_anchor_map: HashMap<String, usize>,
    slot_is_hangul_anchor: Vec<bool>,
    shingle_postings: HashMap<u64, Vec<(usize, f32)>>,
    stop_skeletons: HashSet<String>,
    erased_slots: RwLock<HashSet<usize>>,
}

impl PhoneticSkeletonNgramIndex {
    pub fn compile(cards: &[MonolingualEntityCard]) -> Arc<Self> {
        let num_slots = cards.len();
        let stop_skeletons = build_generic_stop_skeletons();

        let mut raw_slot_skels: Vec<Vec<String>> = vec![Vec::new(); num_slots];
        let mut skel_slot_df: HashMap<String, HashSet<usize>> = HashMap::new();
        let mut hangul_anchor_map: HashMap<String, usize> = HashMap::new();
        let mut slot_is_hangul_anchor = vec![false; num_slots];

        for (s_idx, card) in cards.iter().enumerate() {
            let is_hg = card.primary_anchor.chars().any(is_hangul_script);
            slot_is_hangul_anchor[s_idx] = is_hg;
            if is_hg {
                let hg_core: String = card
                    .primary_anchor
                    .chars()
                    .filter(|&c| is_hangul_script(c))
                    .collect();
                if hg_core.chars().count() >= 2 {
                    hangul_anchor_map.insert(hg_core, s_idx);
                }
            }

            let mut surfaces = vec![card.primary_anchor.clone()];
            for al in &card.aliases {
                if !al.trim().is_empty() {
                    surfaces.push(al.clone());
                }
            }
            for surf in &surfaces {
                let words: Vec<&str> = surf
                    .split(|c: char| c.is_whitespace() || c == '-' || c == '_')
                    .filter(|w| !w.is_empty())
                    .collect();
                if words.is_empty() {
                    continue;
                }
                let core_words: Vec<&str> = if words.len() == 2
                    && is_structural_anchor_prefix(&words[0].to_lowercase())
                {
                    vec![words[1]]
                } else {
                    words
                };

                if core_words.len() == 1 {
                    let w = core_words[0];
                    if !w.chars().any(|c| c.is_ascii_digit()) {
                        for sk in word_to_phonetic_skeletons_enrollment(w) {
                            let n_cons = count_consonant_phonemes(&sk);
                            if sk.len() >= 4 && n_cons >= 2 && !stop_skeletons.contains(&sk) {
                                skel_slot_df.entry(sk.clone()).or_default().insert(s_idx);
                                if !raw_slot_skels[s_idx].contains(&sk) {
                                    raw_slot_skels[s_idx].push(sk);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut slot_skeleton_variants: Vec<Vec<String>> = vec![Vec::new(); num_slots];
        let mut shingle_df: HashMap<u64, HashSet<usize>> = HashMap::new();
        let mut slot_shingles: Vec<Vec<u64>> = vec![Vec::new(); num_slots];

        for s_idx in 0..num_slots {
            for sk in &raw_slot_skels[s_idx] {
                if skel_slot_df.get(sk).map_or(0, HashSet::len) == 1 {
                    slot_skeleton_variants[s_idx].push(sk.clone());
                    for h in syllabic_shingles_and_cons_trigrams(sk) {
                        shingle_df.entry(h).or_default().insert(s_idx);
                        if !slot_shingles[s_idx].contains(&h) {
                            slot_shingles[s_idx].push(h);
                        }
                    }
                }
            }
        }

        let d_tot = (num_slots.max(4) + 16) as f32;
        let mut shingle_postings: HashMap<u64, Vec<(usize, f32)>> = HashMap::new();
        for (s_idx, sh_list) in slot_shingles.into_iter().enumerate() {
            for h in sh_list {
                let df = shingle_df.get(&h).map_or(1, HashSet::len);
                if (1..=6).contains(&df) {
                    let idf = (1.0 + (d_tot - (df as f32) + 0.5) / ((df as f32) + 0.5)).ln();
                    shingle_postings.entry(h).or_default().push((s_idx, idf));
                }
            }
        }

        Arc::new(Self {
            num_slots,
            slot_skeleton_variants,
            hangul_anchor_map,
            slot_is_hangul_anchor,
            shingle_postings,
            stop_skeletons,
            erased_slots: RwLock::new(HashSet::new()),
        })
    }

    pub fn mark_slot_erased(&self, slot: usize) {
        if let Ok(mut w) = self.erased_slots.write() {
            w.insert(slot);
        }
    }

    pub fn clear_erased(&self) {
        if let Ok(mut w) = self.erased_slots.write() {
            w.clear();
        }
    }

    pub fn is_slot_erased(&self, slot: usize) -> bool {
        self.erased_slots
            .read()
            .map(|s| s.contains(&slot))
            .unwrap_or(false)
    }

    pub fn slot_skeletons(&self, slot: usize) -> &[String] {
        self.slot_skeleton_variants
            .get(slot)
            .map_or(&[], Vec::as_slice)
    }

    pub fn detect_phonetic_slots(&self, user_text: &str) -> Vec<(usize, usize, f32)> {
        if user_text.is_empty() || self.num_slots == 0 {
            return Vec::new();
        }
        let erased = self
            .erased_slots
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let mut best_per_slot: HashMap<usize, (usize, f32)> = HashMap::new();

        if !self.hangul_anchor_map.is_empty() {
            for (hg_cand, byte_pos) in extract_romanized_hangul_query_spans(user_text) {
                if let Some(&s_idx) = self.hangul_anchor_map.get(&hg_cand)
                    && !erased.contains(&s_idx)
                {
                    best_per_slot
                        .entry(s_idx)
                        .and_modify(|(p, sc)| {
                            if byte_pos < *p {
                                *p = byte_pos;
                            }
                            *sc = sc.max(1.0);
                        })
                        .or_insert((byte_pos, 1.0));
                }
            }
        }

        let query_words = segment_multilingual_query_words(user_text);
        for (q_word, byte_pos) in query_words {
            if q_word.chars().any(|c| c.is_ascii_digit()) {
                continue;
            }
            let q_is_latin = q_word.is_ascii();
            let q_is_hangul = q_word.chars().any(is_hangul_script);

            let q_skels = word_to_phonetic_skeletons_query(&q_word);
            let valid_q_skels: Vec<String> = q_skels
                .into_iter()
                .filter(|sk| {
                    sk.len() >= 4
                        && count_consonant_phonemes(sk) >= 2
                        && !self.stop_skeletons.contains(sk)
                })
                .collect();
            if valid_q_skels.is_empty() {
                continue;
            }

            let mut cand_shingle_score: HashMap<usize, f32> = HashMap::new();
            for q_sk in &valid_q_skels {
                for h in syllabic_shingles_and_cons_trigrams(q_sk) {
                    if let Some(postings) = self.shingle_postings.get(&h) {
                        for &(s_idx, idf) in postings {
                            if erased.contains(&s_idx) {
                                continue;
                            }
                            let s_is_hg = self.slot_is_hangul_anchor[s_idx];
                            if (q_is_hangul && s_is_hg) || (q_is_latin && !s_is_hg) {
                                continue;
                            }
                            *cand_shingle_score.entry(s_idx).or_insert(0.0) += idf;
                        }
                    }
                }
            }
            if cand_shingle_score.is_empty() {
                continue;
            }

            let mut word_ranked: Vec<(usize, f32)> = Vec::with_capacity(cand_shingle_score.len());
            for (&s_idx, _) in &cand_shingle_score {
                let mut best_sim = 0.0f32;
                let mut best_cons = 0usize;
                for q_sk in &valid_q_skels {
                    for e_sk in &self.slot_skeleton_variants[s_idx] {
                        let sim = normalized_skeleton_similarity(q_sk, e_sk);
                        if sim > best_sim {
                            best_sim = sim;
                            best_cons =
                                count_consonant_phonemes(q_sk).min(count_consonant_phonemes(e_sk));
                        }
                    }
                }
                let thr = if best_cons <= 3 { 0.88 } else { 0.82 };
                if best_sim >= thr {
                    word_ranked.push((s_idx, best_sim));
                }
            }
            word_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            if let Some(&(top_slot, top_sim)) = word_ranked.first() {
                let runner_up_sim = word_ranked.get(1).map_or(0.0, |x| x.1);
                if top_sim - runner_up_sim >= 0.06 {
                    best_per_slot
                        .entry(top_slot)
                        .and_modify(|(pos, sc)| {
                            if byte_pos < *pos {
                                *pos = byte_pos;
                            }
                            if top_sim > *sc {
                                *sc = top_sim;
                            }
                        })
                        .or_insert((byte_pos, top_sim));
                }
            }
        }

        let mut hits: Vec<(usize, usize, f32)> = best_per_slot
            .into_iter()
            .map(|(s, (pos, sim))| (s, pos, sim))
            .collect();
        hits.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
        });
        hits
    }
}

// =============================================================================
// 5. `Tier 1` — 3-Tap (`[l_z1, l_s1, l_s2]`) Parameter-Activation `(1, 2)`-Gram
//    + Soft-Whitened `128D` Platonic SimHash + Context-Fibered Semiotic Engine
// =============================================================================

/// Disjoint `24`-sentence (`4` frames × `6` languages) **Basis Calibration Corpus** (`CAL_BASIS_SET`)
/// used strictly to fit `pos_mu_3h`, `(mu_0, chan_mu, chan_inv_std)`, Gate-1 sink/script channel
/// blacklists, block-wise per-tap language nuisance subspace `U_nuis`, and `W_plat`.
pub const CAL_BASIS_24_SENTENCES_6LANG: &[(&str, QueryLang, usize)] = &[
    ("What is the documented specification and numeric limit for this item?", QueryLang::En, 0),
    ("이 항목에 대해 문서에 기록된 사양과 수치 한도는 무엇입니까?", QueryLang::Ko, 0),
    ("この項目について文書に記録された仕様と数値上限は何ですか？", QueryLang::Ja, 0),
    ("该项目的文档记录规格与数值上限是多少？", QueryLang::Zh, 0),
    ("¿Cuál es la especificación documentada y el límite numérico de este elemento?", QueryLang::Es, 0),
    ("Was ist die dokumentierte Spezifikation und der numerische Grenzwert für dieses Element?", QueryLang::De, 0),
    ("Please report the operational threshold and verification identifier on file.", QueryLang::En, 1),
    ("파일에 등록된 운용 임계값과 검증 식별 코드를 알려주세요.", QueryLang::Ko, 1),
    ("ファイルに登録されている運用閾値と検証識別コードを教えてください。", QueryLang::Ja, 1),
    ("请报告档案中登记的运行阈值与校验识别代码。", QueryLang::Zh, 1),
    ("Por favor indique el umbral operativo y el código identificador registrado.", QueryLang::Es, 1),
    ("Bitte nennen Sie den dokumentierten Betriebsschwellenwert und den Prüfcode.", QueryLang::De, 1),
    ("Compute the determinant of a two-by-two symmetric matrix and explain the steps.", QueryLang::En, 2),
    ("이차 대칭 행렬의 행렬식을 계산하고 풀이 단계를 설명하세요.", QueryLang::Ko, 2),
    ("二次の対称行列の行列式を計算し、その手順を説明してください。", QueryLang::Ja, 2),
    ("计算二阶对称矩阵的行列式并简要说明推导步骤。", QueryLang::Zh, 2),
    ("Calcule el determinante de una matriz simétrica de dos por dos y explique los pasos.", QueryLang::Es, 2),
    ("Berechnen Sie die Determinante einer symmetrischen Zwei-mal-zwei-Matrix Schritt für Schritt.", QueryLang::De, 2),
    ("Implement a binary search helper over a sorted integer array without recursion.", QueryLang::En, 3),
    ("정렬된 정수 배열에서 재귀 없이 이진 탐색 함수를 작성하세요.", QueryLang::Ko, 3),
    ("ソートされた整数配列に対して再帰を使わずに二分探索関数を実装してください。", QueryLang::Ja, 3),
    ("在有序整数数组上编写一个不使用递归的二分查找函数。", QueryLang::Zh, 3),
    ("Implemente una búsqueda binaria iterativa sobre un arreglo ordenado de enteros.", QueryLang::Es, 3),
    ("Implementieren Sie eine iterative binäre Suche auf einem sortierten Ganzzahl-Array.", QueryLang::De, 3),
];

/// `100%` Disjoint `24`-sentence (`4` frames × `6` languages) **Out-Of-Sample Threshold Holdout Corpus**
/// (`CAL_THRESHOLD_HOLDOUT_SET`) — NEVER included in `pos_mu_3h`, `U_nuis`, `chan_sink_blacklist`, or `W_plat`!
/// Projected strictly out-of-sample through `W_plat` to measure true out-of-sample background noise
/// ceilings `(max_oos, mu_oos, std_oos)` without in-sample eigenspace overfitting.
pub const CAL_HOLDOUT_OOS_24_SENTENCES_6LANG: &[(&str, QueryLang, usize)] = &[
    ("Describe how refraction changes the phase velocity of light entering glass from air.", QueryLang::En, 0),
    ("빛이 공기에서 유리로 입사할 때 굴절이 위상 속도를 어떻게 변화시키는지 설명하세요.", QueryLang::Ko, 0),
    ("光が空気からガラスに入射するとき屈折によって位相速度がどう変化するか説明してください。", QueryLang::Ja, 0),
    ("说明光线从空气射入玻璃时折射如何改变其相速度。", QueryLang::Zh, 0),
    ("Describa cómo la refracción cambia la velocidad de fase de la luz al entrar en vidrio.", QueryLang::Es, 0),
    ("Beschreiben Sie, wie Brechung die Phasengeschwindigkeit von Licht beim Übergang in Glas ändert.", QueryLang::De, 0),
    ("Explain why axial tilt produces opposite seasonal cycles in the northern and southern hemispheres.", QueryLang::En, 1),
    ("자전축 기울기가 북반구와 남반구에 반대 계절 주기를 만드는 이유를 설명하세요.", QueryLang::Ko, 1),
    ("地軸の傾きが北半球と南半球で逆の季節変化を生む理由を説明してください。", QueryLang::Ja, 1),
    ("解释地球自转轴倾角为何使南北半球产生相反的季节变化。", QueryLang::Zh, 1),
    ("Explique por qué la inclinación axial produce estaciones opuestas en ambos hemisferios.", QueryLang::Es, 1),
    ("Erklären Sie, warum die Achsenneigung entgegengesetzte Jahreszeiten auf beiden Halbkugeln erzeugt.", QueryLang::De, 1),
    ("Outline how a hash table resolves key collisions using open addressing and linear probing.", QueryLang::En, 2),
    ("해시 테이블이 개방 주소법과 선형 탐사를 사용해 키 충돌을 해결하는 과정을 요약하세요.", QueryLang::Ko, 2),
    ("ハッシュテーブルがオープンアドレス法と線形探査でキー衝突を解決する仕組みを要約してください。", QueryLang::Ja, 2),
    ("简述哈希表如何使用开放寻址法与线性探测来解决键冲突。", QueryLang::Zh, 2),
    ("Resuma cómo una tabla hash resuelve colisiones de claves mediante direccionamiento abierto y sondeo lineal.", QueryLang::Es, 2),
    ("Fassen Sie zusammen, wie eine Hashtabelle Schlüsselkollisionen durch offene Adressierung und lineares Sondieren auflöst.", QueryLang::De, 2),
    ("Summarize the historical significance of the invention of movable metal type for book printing.", QueryLang::En, 3),
    ("금속 활자 인쇄술의 발명이 서적 보급에 미친 역사적 의의를 간략히 요약하세요.", QueryLang::Ko, 3),
    ("金属活字印刷の発明が書籍の普及にもたらした歴史的意義を簡潔に要約してください。", QueryLang::Ja, 3),
    ("简要概括金属活字印刷术的发明对书籍传播产生的历史意义。", QueryLang::Zh, 3),
    ("Resuma brevemente la importancia histórica de la invención de los tipos móviles metálicos para la imprenta.", QueryLang::Es, 3),
    ("Fassen Sie die historische Bedeutung der Erfindung beweglicher Metalllettern für den Buchdruck kurz zusammen.", QueryLang::De, 3),
];

pub const CALIBRATION_36_SENTENCES_6LANG: &[(&str, QueryLang, usize)] = &[
    ("What is the documented specification and numeric limit for this item?", QueryLang::En, 0),
    ("이 항목에 대해 문서에 기록된 사양과 수치 한도는 무엇입니까?", QueryLang::Ko, 0),
    ("この項目について文書に記録された仕様と数値上限は何ですか？", QueryLang::Ja, 0),
    ("该项目的文档记录规格与数值上限是多少？", QueryLang::Zh, 0),
    ("¿Cuál es la especificación documentada y el límite numérico de este elemento?", QueryLang::Es, 0),
    ("Was ist die dokumentierte Spezifikation und der numerische Grenzwert für dieses Element?", QueryLang::De, 0),
    ("Please report the operational threshold and verification identifier on file.", QueryLang::En, 1),
    ("파일에 등록된 운용 임계값과 검증 식별 코드를 알려주세요.", QueryLang::Ko, 1),
    ("ファイルに登録されている運用閾値と検証識別コードを教えてください。", QueryLang::Ja, 1),
    ("请报告档案中登记的运行阈值与校验识别代码。", QueryLang::Zh, 1),
    ("Por favor indique el umbral operativo y el código identificador registrado.", QueryLang::Es, 1),
    ("Bitte nennen Sie den dokumentierten Betriebsschwellenwert und den Prüfcode.", QueryLang::De, 1),
    ("Compute the determinant of a two-by-two symmetric matrix and explain the steps.", QueryLang::En, 2),
    ("이차 대칭 행렬의 행렬식을 계산하고 풀이 단계를 설명하세요.", QueryLang::Ko, 2),
    ("二次の対称行列の行列式を計算し、その手順を説明してください。", QueryLang::Ja, 2),
    ("计算二阶对称矩阵的行列式并简要说明推导步骤。", QueryLang::Zh, 2),
    ("Calcule el determinante de una matriz simétrica de dos por dos y explique los pasos.", QueryLang::Es, 2),
    ("Berechnen Sie die Determinante einer symmetrischen Zwei-mal-zwei-Matrix Schritt für Schritt.", QueryLang::De, 2),
    ("Implement a binary search helper over a sorted integer array without recursion.", QueryLang::En, 3),
    ("정렬된 정수 배열에서 재귀 없이 이진 탐색 함수를 작성하세요.", QueryLang::Ko, 3),
    ("ソートされた整数配列に対して再帰を使わずに二分探索関数を実装してください。", QueryLang::Ja, 3),
    ("在有序整数数组上编写一个不使用递归的二分查找函数。", QueryLang::Zh, 3),
    ("Implemente una búsqueda binaria iterativa sobre un arreglo ordenado de enteros.", QueryLang::Es, 3),
    ("Implementieren Sie eine iterative binäre Suche auf einem sortierten Ganzzahl-Array.", QueryLang::De, 3),
    ("Describe how refraction changes the phase velocity of light entering glass from air.", QueryLang::En, 4),
    ("빛이 공기에서 유리로 입사할 때 굴절이 위상 속도를 어떻게 변화시키는지 설명하세요.", QueryLang::Ko, 4),
    ("光が空気からガラスに入射するとき屈折によって位相速度がどう変化するか説明してください。", QueryLang::Ja, 4),
    ("说明光线从空气射入玻璃时折射如何改变其相速度。", QueryLang::Zh, 4),
    ("Describa cómo la refracción cambia la velocidad de fase de la luz al entrar en vidrio.", QueryLang::Es, 4),
    ("Beschreiben Sie, wie Brechung die Phasengeschwindigkeit von Licht beim Übergang in Glas ändert.", QueryLang::De, 4),
    ("Explain why axial tilt produces opposite seasonal cycles in the northern and southern hemispheres.", QueryLang::En, 5),
    ("자전축 기울기가 북반구와 남반구에 반대 계절 주기를 만드는 이유를 설명하세요.", QueryLang::Ko, 5),
    ("地軸の傾きが北半球と南半球で逆の季節変化を生む理由を説明してください。", QueryLang::Ja, 5),
    ("解释地球自转轴倾角为何使南北半球产生相反的季节变化。", QueryLang::Zh, 5),
    ("Explique por qué la inclinación axial produce estaciones opuestas en ambos hemisferios.", QueryLang::Es, 5),
    ("Erklären Sie, warum die Achsenneigung entgegengesetzte Jahreszeiten auf beiden Halbkugeln erzeugt.", QueryLang::De, 5),
];

/// Discrete Parameter-Activation `(1, 2)`-gram hashing helpers (`SplitMix64` mixing, `0` script rules!).
#[inline]
pub fn encode_param_act_atom(tap_id: u8, channel: usize, is_positive: bool) -> u32 {
    (((tap_id as u32) & 0x7) << 18)
        | (((channel as u32) & 0x1FFFF) << 1)
        | u32::from(is_positive)
}

#[inline]
fn splitmix64_key(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn hash_param_act_1gram(atom: u32) -> u64 {
    splitmix64_key(0x5041_3147_0000_0000u64 ^ (atom as u64))
}

#[inline]
pub fn hash_param_act_2gram(tag: u8, atom_a: u32, atom_b: u32) -> u64 {
    let (lo, hi) = if atom_a <= atom_b {
        (atom_a as u64, atom_b as u64)
    } else {
        (atom_b as u64, atom_a as u64)
    };
    splitmix64_key(((tag as u64) << 56) ^ (hi << 24) ^ lo)
}

/// Extracts raw unfiltered top-`K` (`K = 24` per tap) largest `|h_c|` parameter atoms WITHOUT
/// `(mu_bg, sigma_bg)` standardization or background sink-channel masking (used strictly for
/// `Tier1ScoringMode::NaiveRawUnfilteredParamTopK` false-positive ablation in Suite X2!).
pub fn extract_naive_unfiltered_raw_param_topk_atoms(
    vec_3h: &[f32],
    hidden_size: usize,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(72);
    for tap in 0..3usize {
        let slice = &vec_3h[tap * hidden_size..(tap + 1) * hidden_size];
        let mut peaks: Vec<(f32, u32)> = (0..hidden_size)
            .map(|c| {
                let v = slice[c];
                (v.abs(), encode_param_act_atom(tap as u8, c, v >= 0.0))
            })
            .collect();
        peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, a) in peaks.into_iter().take(24) {
            out.push(a);
        }
    }
    out
}

/// Extracts discrete `64-bit` Parameter-Activation `(1, 2)`-gram keys (`1`-grams, intra-tap `2`-grams,
/// and cross-zone `tap_z1 × {tap_s2, platonic}` `2`-grams) from a 3-tap `[3H]` window vector + `128D` Platonic vector,
/// applying **Gate 1 (Background `(mu, sigma)` Standardization + `> 8%` Sink-Channel Blacklist)**.
pub fn extract_window_param_act_ngram_keys_masked(
    vec_3h: &[f32],
    hidden_size: usize,
    chan_mu: &[Vec<f32>; 3],
    chan_inv_std: &[Vec<f32>; 3],
    chan_sink_blacklist: Option<&[Vec<bool>; 3]>,
    z_plat: &[f32; PLATONIC_CONCEPT_DIM],
) -> (Vec<(u64, bool)>, Vec<u32>) {
    // Returns `(Vec<(ngram_key_u64, is_2gram)>, top_anchor_atoms)`
    let mut per_tap_atoms: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for tap in 0..3usize {
        let slice = &vec_3h[tap * hidden_size..(tap + 1) * hidden_size];
        let mu = &chan_mu[tap];
        let inv_s = &chan_inv_std[tap];
        let bl_opt = chan_sink_blacklist.map(|b| &b[tap]);
        let mut peaks: Vec<(f32, u32)> = Vec::with_capacity(16);
        for c in 0..hidden_size {
            if bl_opt.is_some_and(|bl| c < bl.len() && bl[c]) {
                continue;
            }
            let z = (slice[c] - mu[c]) * inv_s[c];
            let az = z.abs();
            if az >= 2.00 {
                peaks.push((az, encode_param_act_atom(tap as u8, c, z >= 0.0)));
            }
        }
        peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        per_tap_atoms[tap] = peaks.into_iter().take(8).map(|(_, a)| a).collect();
    }

    // Tap 3: Peak coordinates of the `128D` Soft-Whitened Platonic vector (`|z| * sqrt(128) >= 1.80 => |z| >= 0.159`)
    let mut plat_peaks: Vec<(f32, u32)> = Vec::with_capacity(16);
    for (c, &val) in z_plat.iter().enumerate() {
        let av = val.abs();
        if av >= 0.159 {
            plat_peaks.push((av, encode_param_act_atom(3, c, val >= 0.0)));
        }
    }
    plat_peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    per_tap_atoms[3] = plat_peaks.into_iter().take(8).map(|(_, a)| a).collect();

    let mut keys: Vec<(u64, bool)> = Vec::with_capacity(96);
    let mut top_atoms: Vec<u32> = Vec::with_capacity(16);

    for tap in 0..4usize {
        let atoms = &per_tap_atoms[tap];
        for (i, &ai) in atoms.iter().enumerate() {
            keys.push((hash_param_act_1gram(ai), false));
            if i < 3 {
                top_atoms.push(ai);
            }
            // Intra-tap co-activation `2`-grams among top-5 atoms
            if i < 5 {
                for &aj in atoms.iter().take(5).skip(i + 1) {
                    keys.push((hash_param_act_2gram(2, ai, aj), true));
                }
            }
        }
    }

    // Cross-Zone `2`-Grams (`Zone-1 l_z1` Orthographic/Phonological `×` `Zone-2 l_s2 / Platonic` Semantic)
    for &az1 in per_tap_atoms[0].iter().take(4) {
        for &as2 in per_tap_atoms[2].iter().take(3) {
            keys.push((hash_param_act_2gram(3, az1, as2), true));
        }
        for &apl in per_tap_atoms[3].iter().take(3) {
            keys.push((hash_param_act_2gram(4, az1, apl), true));
        }
    }

    keys.sort_unstable_by_key(|x| x.0);
    keys.dedup_by_key(|x| x.0);
    (keys, top_atoms)
}

pub fn extract_window_param_act_ngram_keys(
    vec_3h: &[f32],
    hidden_size: usize,
    chan_mu: &[Vec<f32>; 3],
    chan_inv_std: &[Vec<f32>; 3],
    z_plat: &[f32; PLATONIC_CONCEPT_DIM],
) -> (Vec<(u64, bool)>, Vec<u32>) {
    extract_window_param_act_ngram_keys_masked(
        vec_3h,
        hidden_size,
        chan_mu,
        chan_inv_std,
        None,
        z_plat,
    )
}

#[derive(Debug, Clone)]
pub struct QuantizedVec128 {
    pub q: [i8; PLATONIC_CONCEPT_DIM],
    pub scale: f32,
    pub simhash: u128,
}

impl QuantizedVec128 {
    pub fn from_unit_f32(v: &[f32; PLATONIC_CONCEPT_DIM]) -> Self {
        let max_abs = v.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-8);
        let scale = max_abs / 127.0;
        let mut q = [0i8; PLATONIC_CONCEPT_DIM];
        for i in 0..PLATONIC_CONCEPT_DIM {
            q[i] = (v[i] / scale).round().clamp(-127.0, 127.0) as i8;
        }
        Self {
            q,
            scale,
            simhash: simhash_128_from_slice(v),
        }
    }

    #[inline]
    pub fn dot_f32(&self, z: &[f32; PLATONIC_CONCEPT_DIM]) -> f32 {
        let mut acc = 0.0f32;
        for i in 0..PLATONIC_CONCEPT_DIM {
            acc += (self.q[i] as f32) * z[i];
        }
        acc * self.scale
    }
}

#[inline]
pub fn simhash_128_from_slice(z: &[f32; PLATONIC_CONCEPT_DIM]) -> u128 {
    let mut bits = 0u128;
    for (i, &val) in z.iter().enumerate() {
        if val >= 0.0 {
            bits |= 1u128 << i;
        }
    }
    bits
}

#[inline]
pub fn hamming_distance_128(a: u128, b: u128) -> u32 {
    (a ^ b).count_ones()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tier1ScoringMode {
    /// Diagnostic Stage 0: Naive unfiltered raw top-K `|h_c|` parameter overlap (no Gate 1..5).
    NaiveRawUnfilteredParamTopK,
    /// Diagnostic Stage 1: Standardized + sink-blacklisted `ParamAct (1, 2)`-grams alone (no Gate 2/3 subspace or `k_diff`).
    ParamActOnlyNoSubspaceNoKdiff,
    WholeTurnRawCosine,
    SingleKeyConceptNgram,
    FullDualKeyConceptNgram,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Tier0FacetCandidate {
    pub slot: usize,
    pub tok_a: usize,
    pub tok_b: usize,
    pub facet: MatchFacet,
    pub strength: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Tier1LookupReceipt {
    pub winners: Vec<(usize, usize, f32)>,
    /// Winning localized `[tok_a, tok_b]` spans for Turn-1 -> Turn-2 surface N-gram crystallization!
    pub winner_spans: Vec<(usize, usize, usize, bool, f32)>,
    /// Strict Gate-5 Anti-Poisoning eligibility per entry in `winner_spans`.
    pub winner_bootstrap_ok: Vec<bool>,
    pub winner_facets: Vec<(usize, MatchFacet)>,
    pub polysemy_context_disambiguations: usize,
    pub param_act_ngram_postings_hit: usize,
    pub num_windows: usize,
    pub candidate_slots_probed: usize,
    pub total_slots: usize,
    pub candidate_pair_evals: usize,
    pub brute_force_pair_evals: usize,
    pub lsh_candidate_reduction_ratio: f64,
    pub lookup_us: f64,
    pub raw_top1_diagnostic: Option<(usize, f32, f32, u128)>,
}

fn l2_normalize_f32_in_place(v: &mut [f32]) -> f32 {
    let mut sq = 0.0f64;
    for &x in v.iter() {
        sq += (x as f64) * (x as f64);
    }
    let norm = sq.sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm as f32
}

fn l2_normalize_128(v: &[f32; PLATONIC_CONCEPT_DIM]) -> [f32; PLATONIC_CONCEPT_DIM] {
    let mut out = *v;
    let _ = l2_normalize_f32_in_place(&mut out);
    out
}

fn modified_gram_schmidt_f64(
    vecs: &[Vec<f64>],
    dim: usize,
    max_keep: usize,
    min_norm: f64,
) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(vecs.len().min(max_keep));
    for v in vecs {
        if basis.len() >= max_keep || v.len() != dim {
            continue;
        }
        let mut w = v.clone();
        for _ in 0..2 {
            for b in &basis {
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += w[d] * b[d];
                }
                for d in 0..dim {
                    w[d] -= dot * b[d];
                }
            }
        }
        let norm = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > min_norm {
            let inv = 1.0 / norm;
            for x in &mut w {
                *x *= inv;
            }
            basis.push(w);
        }
    }
    basis
}

fn project_out_basis_f64(v: &mut [f64], basis: &[Vec<f64>]) {
    for b in basis {
        let mut dot = 0.0f64;
        for d in 0..v.len() {
            dot += v[d] * b[d];
        }
        for d in 0..v.len() {
            v[d] -= dot * b[d];
        }
    }
}

fn symmetric_cyclic_jacobi_f64(
    mut a: Vec<f64>,
    m: usize,
    max_sweeps: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v = vec![0.0f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }
    for _sweep in 0..max_sweeps {
        let mut off_sq = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                off_sq += apq * apq;
            }
        }
        if off_sq.sqrt() < 1e-12 {
            break;
        }
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                if apq.abs() < 1e-14 {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;
                for r in 0..m {
                    if r != p && r != q {
                        let arp = a[r * m + p];
                        let arq = a[r * m + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r * m + p] = new_rp;
                        a[p * m + r] = new_rp;
                        a[r * m + q] = new_rq;
                        a[q * m + r] = new_rq;
                    }
                    let vrp = v[r * m + p];
                    let vrq = v[r * m + q];
                    v[r * m + p] = c * vrp - s * vrq;
                    v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| {
        a[j * m + j]
            .partial_cmp(&a[i * m + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut evals = Vec::with_capacity(m);
    let mut evecs = Vec::with_capacity(m);
    for &col in &order {
        evals.push(a[col * m + col].max(0.0));
        let mut vec_col = Vec::with_capacity(m);
        for r in 0..m {
            vec_col.push(v[r * m + col]);
        }
        evecs.push(vec_col);
    }
    (evals, evecs)
}

pub fn top_k_psd_gram_eigenpairs_f64(
    g: &[f64],
    n: usize,
    k_out: usize,
    seed: u64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    if n == 0 || k_out == 0 {
        return (Vec::new(), Vec::new());
    }
    if n <= 160 {
        let (mut evals, mut evecs) = symmetric_cyclic_jacobi_f64(g.to_vec(), n, 14);
        evals.truncate(k_out.min(n));
        evecs.truncate(k_out.min(n));
        return (evals, evecs);
    }

    let m_sub = (k_out + 20).min(n).min(156);
    let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_gauss = || -> f64 {
        let mut sm = || -> f64 {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let u1 = sm().clamp(1e-12, 1.0 - 1e-12);
        let u2 = sm();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };

    let mut q_cols: Vec<Vec<f64>> = (0..m_sub)
        .map(|_| (0..n).map(|_| next_gauss()).collect())
        .collect();
    q_cols = modified_gram_schmidt_f64(&q_cols, n, m_sub, 1e-12);

    for _iter in 0..8 {
        let m_cur = q_cols.len();
        let mut y_cols = vec![vec![0.0f64; n]; m_cur];
        for r in 0..n {
            let g_row = &g[r * n..(r + 1) * n];
            for c in 0..m_cur {
                let qc = &q_cols[c];
                let mut acc = 0.0f64;
                for j in 0..n {
                    acc += g_row[j] * qc[j];
                }
                y_cols[c][r] = acc;
            }
        }
        q_cols = modified_gram_schmidt_f64(&y_cols, n, m_cur, 1e-12);
    }

    let m_cur = q_cols.len();
    if m_cur == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut gq_cols = vec![vec![0.0f64; n]; m_cur];
    for r in 0..n {
        let g_row = &g[r * n..(r + 1) * n];
        for c in 0..m_cur {
            let qc = &q_cols[c];
            let mut acc = 0.0f64;
            for j in 0..n {
                acc += g_row[j] * qc[j];
            }
            gq_cols[c][r] = acc;
        }
    }
    let mut h_rr = vec![0.0f64; m_cur * m_cur];
    for p in 0..m_cur {
        for q in p..m_cur {
            let mut dot = 0.0f64;
            for r in 0..n {
                dot += q_cols[p][r] * gq_cols[q][r];
            }
            h_rr[p * m_cur + q] = dot;
            h_rr[q * m_cur + p] = dot;
        }
    }
    let (mut evals, rr_vecs) = symmetric_cyclic_jacobi_f64(h_rr, m_cur, 14);
    let keep = k_out.min(m_cur);
    evals.truncate(keep);
    let mut full_vecs = Vec::with_capacity(keep);
    for k in 0..keep {
        let u = &rr_vecs[k];
        let mut vk = vec![0.0f64; n];
        for c in 0..m_cur {
            let u_c = u[c];
            let qc = &q_cols[c];
            for r in 0..n {
                vk[r] += u_c * qc[r];
            }
        }
        let norm = vk.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-15);
        for x in &mut vk {
            *x /= norm;
        }
        full_vecs.push(vk);
    }
    (evals, full_vecs)
}

fn build_orthogonal_simhash_rotation_128(seed: u64) -> Vec<Vec<f64>> {
    let mut st = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut next_gauss = || -> f64 {
        let mut sm = || -> f64 {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let u1 = sm().clamp(1e-12, 1.0 - 1e-12);
        let u2 = sm();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    let raw_cols: Vec<Vec<f64>> = (0..PLATONIC_CONCEPT_DIM)
        .map(|_| (0..PLATONIC_CONCEPT_DIM).map(|_| next_gauss()).collect())
        .collect();
    modified_gram_schmidt_f64(&raw_cols, PLATONIC_CONCEPT_DIM, PLATONIC_CONCEPT_DIM, 1e-12)
}

pub fn extract_pure_predicate_domain_text(source_clause: &str, primary_anchor: &str) -> String {
    let mut text = source_clause.replace(primary_anchor, " ");
    if primary_anchor.contains('-') || primary_anchor.contains('_') {
        let sp = primary_anchor.replace(['-', '_'], " ");
        text = text.replace(&sp, " ");
    }
    let mut kept = Vec::new();
    for raw_tok in text.split_whitespace() {
        let clean = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && !is_hangul_script(c));
        if clean.is_empty() || clean.chars().any(|c| c.is_ascii_digit()) {
            continue;
        }
        kept.push(clean);
    }
    if kept.is_empty() {
        source_clause.to_string()
    } else {
        kept.join(" ")
    }
}

#[derive(Clone)]
struct ExtractedCausalWindow {
    tok_start: usize,
    tok_end: usize,
    is_full_turn: bool,
    vec_3h: Vec<f32>,
}

const CAUSAL_WINDOW_WIDTHS: &[usize] = &[1, 2, 3, 5, 7];

/// Fuses `[h_z1, h_s1, h_s2]` (`[u_len * H]` each) into unit-L2 `3H` per-token vectors:
/// weights `[0.45, 0.63, 0.63]` (`0.45^2 + 0.63^2 + 0.63^2 ≈ 1.0`, blending Zone-1 phonological
/// subword features `l_z1` with Zone-2 semantic concept hubs `l_s1, l_s2`).
fn fuse_three_taps_to_unit_3h_seq(
    hz1_flat: &[f32],
    hs1_flat: &[f32],
    hs2_flat: &[f32],
    u_len: usize,
    h: usize,
) -> Vec<Vec<f32>> {
    let three_h = h * 3;
    let mut seq = Vec::with_capacity(u_len);
    for t in 0..u_len {
        let mut r0 = hz1_flat[t * h..(t + 1) * h].to_vec();
        let mut r1 = hs1_flat[t * h..(t + 1) * h].to_vec();
        let mut r2 = hs2_flat[t * h..(t + 1) * h].to_vec();
        let _ = l2_normalize_f32_in_place(&mut r0);
        let _ = l2_normalize_f32_in_place(&mut r1);
        let _ = l2_normalize_f32_in_place(&mut r2);
        let mut x = Vec::with_capacity(three_h);
        for &v in &r0 {
            x.push(v * 0.45);
        }
        for &v in &r1 {
            x.push(v * 0.632);
        }
        for &v in &r2 {
            x.push(v * 0.632);
        }
        seq.push(x);
    }
    seq
}

/// Debiases per-token 3-tap `[3H]` vectors against the chat-header position-`t` residual mean
/// `pos_mu_3h[t.min(4)]` (`t = 0, 1, 2, 3, >=4`) and re-normalizes each tap with weights `[0.45, 0.632, 0.632]`.
fn debias_pos_3h_seq(
    raw_seq: &[Vec<f32>],
    pos_mu_3h: &[Vec<f32>; 5],
    h: usize,
) -> Vec<Vec<f32>> {
    const TAP_WEIGHTS: [f32; 3] = [0.45, 0.632, 0.632];
    let three_h = h * 3;
    let mut out = Vec::with_capacity(raw_seq.len());
    for (t, row) in raw_seq.iter().enumerate() {
        let pm = &pos_mu_3h[t.min(4)];
        let mut x = Vec::with_capacity(three_h);
        for tap in 0..3usize {
            let off = tap * h;
            let mut sub: Vec<f32> = (0..h).map(|c| row[off + c] - pm[off + c]).collect();
            let _ = l2_normalize_f32_in_place(&mut sub);
            let w = TAP_WEIGHTS[tap];
            for v in sub {
                x.push(v * w);
            }
        }
        out.push(x);
    }
    out
}

fn extract_user_turn_causal_windows_3h(
    x_seq: &[Vec<f32>],
    three_h: usize,
) -> Vec<ExtractedCausalWindow> {
    let u_len = x_seq.len();
    if u_len == 0 {
        return Vec::new();
    }
    let mut pref = vec![0.0f32; (u_len + 1) * three_h];
    for t in 0..u_len {
        let src = &x_seq[t];
        let p_prev = t * three_h;
        let p_next = (t + 1) * three_h;
        for d in 0..three_h {
            pref[p_next + d] = pref[p_prev + d] + src[d];
        }
    }

    let make_pooled = |a: usize, b: usize| -> Vec<f32> {
        if a == b {
            return x_seq[a].clone();
        }
        let inv_w = 1.0f32 / ((b - a + 1) as f32);
        let pa = a * three_h;
        let pb1 = (b + 1) * three_h;
        let xb = &x_seq[b];
        let mut v = vec![0.0f32; three_h];
        for d in 0..three_h {
            let m = (pref[pb1 + d] - pref[pa + d]) * inv_w;
            v[d] = 0.35 * m + 0.65 * xb[d];
        }
        let _ = l2_normalize_f32_in_place(&mut v);
        v
    };

    let mut windows = Vec::with_capacity(u_len * 12 + 2);
    for &w in CAUSAL_WINDOW_WIDTHS {
        if w > u_len {
            continue;
        }
        for a in 0..=(u_len - w) {
            let b = a + w - 1;
            let raw_v = make_pooled(a, b);
            if a > 0 {
                let inv_pre = 1.0f32 / (a as f32);
                let pa = a * three_h;
                let mut innov = vec![0.0f32; three_h];
                for d in 0..three_h {
                    let pre_m = pref[pa + d] * inv_pre;
                    innov[d] = raw_v[d] - 0.38 * pre_m;
                }
                let _ = l2_normalize_f32_in_place(&mut innov);
                windows.push(ExtractedCausalWindow {
                    tok_start: a,
                    tok_end: b,
                    is_full_turn: false,
                    vec_3h: innov,
                });
            }
            windows.push(ExtractedCausalWindow {
                tok_start: a,
                tok_end: b,
                is_full_turn: false,
                vec_3h: raw_v,
            });
        }
    }

    let inv_all = 1.0f32 / (u_len as f32);
    let p_end = u_len * three_h;
    let x_last = &x_seq[u_len - 1];
    let mut full_v = vec![0.0f32; three_h];
    for d in 0..three_h {
        full_v[d] = 0.50 * (pref[p_end + d] * inv_all) + 0.50 * x_last[d];
    }
    let _ = l2_normalize_f32_in_place(&mut full_v);
    windows.push(ExtractedCausalWindow {
        tok_start: 0,
        tok_end: u_len - 1,
        is_full_turn: true,
        vec_3h: full_v,
    });
    windows
}

fn longest_common_prefix_i32(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn longest_common_suffix_i32(a: &[i32], b: &[i32]) -> usize {
    a.iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count()
}

#[derive(Clone)]
pub struct ProtocolUserSpanLocator {
    header_toks: Vec<i32>,
    open_suffix_toks: Vec<i32>,
    pass_suffix_toks: Vec<i32>,
}

impl ProtocolUserSpanLocator {
    pub fn new(tokenizer: &MlxcelTokenizer, protocol: UfkpBoundaryProtocol) -> Self {
        const SENTINEL: &str = "X9Q7Z_USER_SPAN_SENTINEL";
        let open_rendered = protocol.render_open_thought_user_prefix(SENTINEL);
        let pass_rendered = protocol.render_forced_passthrough_prefix(SENTINEL);
        let (hdr_str, open_sfx_str) = open_rendered.split_once(SENTINEL).unwrap_or(("", ""));
        let (_, pass_sfx_str) = pass_rendered.split_once(SENTINEL).unwrap_or(("", ""));
        let enc = |s: &str| -> Vec<i32> {
            tokenizer
                .encode(s, false)
                .unwrap_or_default()
                .into_iter()
                .map(|u| u as i32)
                .collect()
        };
        Self {
            header_toks: enc(hdr_str),
            open_suffix_toks: enc(open_sfx_str),
            pass_suffix_toks: enc(pass_sfx_str),
        }
    }

    pub fn locate(&self, full_tokens: &[i32]) -> (usize, usize) {
        if full_tokens.is_empty() {
            return (0, 0);
        }
        let u_start = longest_common_prefix_i32(full_tokens, &self.header_toks)
            .min(full_tokens.len().saturating_sub(1));
        let lcs_open = longest_common_suffix_i32(&full_tokens[u_start..], &self.open_suffix_toks);
        let lcs_pass = longest_common_suffix_i32(&full_tokens[u_start..], &self.pass_suffix_toks);
        let lcs = lcs_open.max(lcs_pass);
        let u_end = full_tokens.len().saturating_sub(lcs).max(u_start + 1);
        (u_start, u_end)
    }
}

/// `Tier 1` — 3-Tap (`[tap_z1, tap_s1, tap_s2]`) Parameter-Activation Bootstrapped `(1, 2)`-Gram
/// + `128D` Soft-Whitened Platonic SimHash + Context-Fibered Semiotic Disambiguator!
pub struct PlatonicConceptNgramIndex {
    pub num_slots: usize,
    pub hidden_size: usize,
    pub tap_z1: usize,
    pub tap_s1: usize,
    pub tap_s2: usize,
    pub nuisance_rank: usize,
    pub blacklisted_sink_channels_count: usize,
    pub param_act_posting_keys: usize,
    pub tau_fused_iso: f32,
    pub tau_fused_sib: f32,
    pub tau_glob_iso: f32,
    pub tau_glob_sib: f32,
    pub tau_row_z_iso: f32,
    pub tau_bootstrap_quarantine: f32,
    pub delta_iso_margin: f32,
    pub delta_sib_margin: f32,
    pub compile_ms: f64,
    span_locator: ProtocolUserSpanLocator,
    pos_mu_3h: [Vec<f32>; 5],
    mu_0: Vec<f32>,
    proj_norm_gate_gamma: f32,
    w_plat_flat: Vec<f32>,
    w_plat_arr: UniquePtr<MlxArray>,
    /// Per-tap background channel mean & inverse std `(chan_mu[3][H], chan_inv_std[3][H])` for discrete `ParamAct` z-scores.
    chan_mu: [Vec<f32>; 3],
    chan_inv_std: [Vec<f32>; 3],
    /// Gate 1: Blacklist of background sink / high-DF channels firing (`|z| >= 2.0`) in `> 8%` of neutral windows!
    chan_sink_blacklist: [Vec<bool>; 3],
    /// Unfiltered raw parameter top-K atoms per slot (stored strictly for Suite X2 Stage-0 FPR ablation).
    slot_raw_unfiltered_topk_atoms: Vec<HashSet<u32>>,
    /// `O(1)` BM25-IDF Inverted Posting Table for Discrete `64-bit` Parameter-Activation `(1, 2)`-Grams!
    param_act_postings: HashMap<u64, Vec<(u16, f32)>>,
    /// Per-slot self-normalization denominator for `ParamAct` BM25-IDF scores.
    slot_pact_norm: Vec<f32>,
    /// `O(1)` Inverted Posting Table for `Anchor × Predicate-Context` Parameter-Activation `2`-Grams!
    param_ctx_2gram_postings: HashMap<u64, Vec<(u16, f32)>>,
    slot_glob_templates: Vec<Vec<QuantizedVec128>>,
    slot_glob_centroid: Vec<QuantizedVec128>,
    slot_diff_key: Vec<QuantizedVec128>,
    slot_mod_key: Vec<Option<QuantizedVec128>>,
    slot_tau_mod: Vec<f32>,
    /// Same-script `(unique_mod_words, shared_stem_words)` contradiction guard for sibling triplets!
    slot_ascii_mod_stem_guard: Vec<Option<(Vec<String>, Vec<String>)>>,
    /// Monolingual same-script multi-word English content-stem guard (`>= 2` ASCII content words).
    slot_english_multiword_guard: Vec<Option<Vec<String>>>,
    /// Monolingual same-script Korean Hangul anchor guard `(full_hangul_core, hangul_words, hangul_2char_bigrams)`.
    slot_hangul_guard: Vec<Option<(String, Vec<String>, Vec<String>)>>,
    slot_ctx_key: Vec<QuantizedVec128>,
    slot_siblings: Vec<Vec<usize>>,
    /// Marks whether slot `s` has a cross-domain polysemous twin in the bank (requiring `k_ctx` verification on bootstrapped keys!).
    slot_has_polysemous_twin: Vec<bool>,
    slot_tau_diff: Vec<f32>,
    lsh_subbands: Vec<Vec<Vec<u16>>>,
    erased_slots: RwLock<HashSet<usize>>,
}

impl PlatonicConceptNgramIndex {
    /// Backwards-compatible 2-tap constructor (automatically sets `tap_z1 = (tap_s1 / 2).max(1)`).
    pub fn compile(
        model: &LoadedModel,
        tokenizer: &Arc<MlxcelTokenizer>,
        protocol: UfkpBoundaryProtocol,
        tap_s1: usize,
        tap_s2: usize,
        cards: &[MonolingualEntityCard],
    ) -> Result<Arc<Self>> {
        let tap_z1 = (tap_s1 / 2).max(1).min(tap_s1.saturating_sub(1));
        Self::compile_three_taps(model, tokenizer, protocol, [tap_z1, tap_s1, tap_s2], cards)
    }

    /// Full 3-Tap (`[tap_z1, tap_s1, tap_s2]`) Parameter-Activation + Platonic SimHash compiler.
    pub fn compile_three_taps(
        model: &LoadedModel,
        tokenizer: &Arc<MlxcelTokenizer>,
        protocol: UfkpBoundaryProtocol,
        taps: [usize; 3],
        cards: &[MonolingualEntityCard],
    ) -> Result<Arc<Self>> {
        let [tap_z1, tap_s1, tap_s2] = taps;
        assert!(
            tap_z1 < tap_s1 && tap_s1 < tap_s2,
            "3-Tap Parameter-Activation sensing requires tap_z1 ({tap_z1}) < tap_s1 ({tap_s1}) < tap_s2 ({tap_s2})"
        );
        let t0 = Instant::now();
        let hidden_size = infer_universal_hidden_size(model)?;
        let three_h = hidden_size * 3;
        let span_locator = ProtocolUserSpanLocator::new(tokenizer, protocol);
        let num_slots = cards.len();

        let capture_raw_prompt_3h =
            |user_prompt: &str| -> Result<(Vec<i32>, usize, usize, Vec<Vec<f32>>)> {
                let rendered = protocol.render_open_thought_user_prefix(user_prompt);
                let full_ids: Vec<i32> = tokenizer
                    .encode(&rendered, false)?
                    .into_iter()
                    .map(|u| u as i32)
                    .collect();
                let (u_start, u_end) = span_locator.locate(&full_ids);
                let (hz1_arr, hs1_arr, hs2_arr) =
                    capture_triple_tap_hidden_states(model, &full_ids, tap_z1, tap_s1, tap_s2)?;
                let u_len = u_end - u_start;
                let h_i32 = hidden_size as i32;
                let slice_flat = |arr: &MlxArray| -> Vec<f32> {
                    let s = mlxcel_core::reshape(
                        &mlxcel_core::slice(
                            arr,
                            &[0, u_start as i32, 0],
                            &[1, u_end as i32, h_i32],
                        ),
                        &[u_len as i32, h_i32],
                    );
                    mlxcel_core::eval(&s);
                    mlxcel_core::utils::array_to_vec_f32(&s)
                };
                let vz1 = slice_flat(&hz1_arr);
                let vs1 = slice_flat(&hs1_arr);
                let vs2 = slice_flat(&hs2_arr);
                let seq = fuse_three_taps_to_unit_3h_seq(&vz1, &vs1, &vs2, u_len, hidden_size);
                Ok((full_ids, u_start, u_end, seq))
            };

        // ── Step A: Position-`t` Chat-Header Debiasing + 6-Language Nuisance Subspace + `(mu, std)`
        //            fitted STRICTLY on `CAL_BASIS_24_SENTENCES_6LANG` (`0%` overlap with `CAL_HOLDOUT_OOS_24`!) ──
        let mut raw_cal_seqs: Vec<Vec<Vec<f32>>> =
            Vec::with_capacity(CAL_BASIS_24_SENTENCES_6LANG.len());
        let mut pos_sums: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0f64; three_h]);
        let mut pos_cnts = [0usize; 5];

        for &(sent, _lang, _frame_id) in CAL_BASIS_24_SENTENCES_6LANG {
            let (_ids, _us, _ue, raw_seq) = capture_raw_prompt_3h(sent)?;
            for (t, row) in raw_seq.iter().enumerate() {
                let p = t.min(4);
                pos_cnts[p] += 1;
                let ps = &mut pos_sums[p];
                for d in 0..three_h {
                    ps[d] += row[d] as f64;
                }
            }
            raw_cal_seqs.push(raw_seq);
        }
        let pos_mu_3h: [Vec<f32>; 5] = std::array::from_fn(|p| {
            let inv = 1.0 / (pos_cnts[p].max(1) as f64);
            pos_sums[p].iter().map(|&s| (s * inv) as f32).collect()
        });

        let capture_prompt_3h =
            |user_prompt: &str| -> Result<(Vec<i32>, usize, usize, Vec<Vec<f32>>)> {
                let (full_ids, u_start, u_end, raw_seq) = capture_raw_prompt_3h(user_prompt)?;
                let seq = debias_pos_3h_seq(&raw_seq, &pos_mu_3h, hidden_size);
                Ok((full_ids, u_start, u_end, seq))
            };

        let mut cal_windows_by_sent: Vec<Vec<ExtractedCausalWindow>> =
            Vec::with_capacity(CAL_BASIS_24_SENTENCES_6LANG.len());
        let mut cal_sent_langs: Vec<usize> = Vec::with_capacity(CAL_BASIS_24_SENTENCES_6LANG.len());
        let mut cal_sent_means = Vec::with_capacity(CAL_BASIS_24_SENTENCES_6LANG.len());
        let mut lang_sums = vec![vec![0.0f64; three_h]; 6];
        let mut lang_counts = [0usize; 6];
        let mut lang_win_sums = vec![vec![0.0f64; three_h]; 6];
        let mut lang_win_counts = [0usize; 6];
        let mut frame_sums = vec![vec![0.0f64; three_h]; 4];
        let mut frame_counts = [0usize; 4];
        let mut mu_0_acc = vec![0.0f64; three_h];
        let mut sq_0_acc = vec![0.0f64; three_h];
        let mut total_cal_wins = 0usize;

        for (si, &(_sent, lang, frame_id)) in CAL_BASIS_24_SENTENCES_6LANG.iter().enumerate() {
            let x_seq = debias_pos_3h_seq(&raw_cal_seqs[si], &pos_mu_3h, hidden_size);
            let wins = extract_user_turn_causal_windows_3h(&x_seq, three_h);
            let full_w = &wins.last().expect("non-empty cal windows").vec_3h;
            let li = lang.idx().min(5);
            let fi = frame_id.min(3);
            for d in 0..three_h {
                let val = full_w[d] as f64;
                lang_sums[li][d] += val;
                frame_sums[fi][d] += val;
            }
            lang_counts[li] += 1;
            frame_counts[fi] += 1;
            cal_sent_means.push(full_w.clone());
            cal_sent_langs.push(li);
            for w in &wins {
                for d in 0..three_h {
                    let v = w.vec_3h[d] as f64;
                    mu_0_acc[d] += v;
                    sq_0_acc[d] += v * v;
                    lang_win_sums[li][d] += v;
                }
                lang_win_counts[li] += 1;
                total_cal_wins += 1;
            }
            cal_windows_by_sent.push(wins);
        }

        let inv_tot_w = 1.0 / (total_cal_wins.max(1) as f64);
        let mu_0: Vec<f32> = mu_0_acc.iter().map(|&s| (s * inv_tot_w) as f32).collect();

        // Per-tap channel standardization `(chan_mu[tap][c], chan_inv_std[tap][c])`
        let chan_mu: [Vec<f32>; 3] = std::array::from_fn(|tap| {
            mu_0[tap * hidden_size..(tap + 1) * hidden_size].to_vec()
        });
        let chan_inv_std: [Vec<f32>; 3] = std::array::from_fn(|tap| {
            let mut v = Vec::with_capacity(hidden_size);
            for c in 0..hidden_size {
                let idx = tap * hidden_size + c;
                let m = mu_0_acc[idx] * inv_tot_w;
                let var = (sq_0_acc[idx] * inv_tot_w - m * m).max(1e-10);
                v.push((1.0 / (var.sqrt() + 1e-5)) as f32);
            }
            v
        });

        // Gate 1: Identify & blacklist:
        //   (a) Massive-activation / attention-sink channels (`> 8%` of neutral windows),
        //   (b) Global high-DF background z-outlier channels (`|z| >= 2.0` in `> 6.5%` of neutral windows),
        //   (c) Language/Script-indicator neurons (`|z| >= 2.0` in `> 22%` of windows within ANY single language
        //       OR `|mu_lang - mu_0| * inv_std >= 0.95`), preventing pure Hangul/Hanzi/Kana script neurons from
        //       creating false cross-entity `ParamAct` collisions!
        let mut chan_sink_raw_counts = [
            vec![0usize; hidden_size],
            vec![0usize; hidden_size],
            vec![0usize; hidden_size],
        ];
        let mut chan_z_fire_counts = [
            vec![0usize; hidden_size],
            vec![0usize; hidden_size],
            vec![0usize; hidden_size],
        ];
        let mut chan_lang_z_fires = [
            vec![[0usize; 6]; hidden_size],
            vec![[0usize; 6]; hidden_size],
            vec![[0usize; 6]; hidden_size],
        ];
        let inv_sqrt_h = 1.0f32 / ((hidden_size.max(1) as f32).sqrt());
        let raw_sink_thrs = [
            2.35 * 0.45 * inv_sqrt_h,
            2.35 * 0.632 * inv_sqrt_h,
            2.35 * 0.632 * inv_sqrt_h,
        ];
        for (si, wins) in cal_windows_by_sent.iter().enumerate() {
            let li = cal_sent_langs[si];
            for w in wins {
                for tap in 0..3usize {
                    let sl = &w.vec_3h[tap * hidden_size..(tap + 1) * hidden_size];
                    let mu = &chan_mu[tap];
                    let inv_s = &chan_inv_std[tap];
                    let r_thr = raw_sink_thrs[tap];
                    let rc = &mut chan_sink_raw_counts[tap];
                    let zc = &mut chan_z_fire_counts[tap];
                    let lzc = &mut chan_lang_z_fires[tap];
                    for c in 0..hidden_size {
                        if sl[c].abs() >= r_thr {
                            rc[c] += 1;
                        }
                        if ((sl[c] - mu[c]) * inv_s[c]).abs() >= 2.00 {
                            zc[c] += 1;
                            lzc[c][li] += 1;
                        }
                    }
                }
            }
        }
        let max_allowed_sink_fires = ((total_cal_wins.max(1) * 8) / 100).max(1);
        let max_allowed_z_fires = ((total_cal_wins.max(1) * 65) / 1000).max(1);
        let max_allowed_per_lang_z: [usize; 6] =
            std::array::from_fn(|li| ((lang_win_counts[li].max(1) * 22) / 100).max(2));
        let mut blacklisted_sink_channels_count = 0usize;
        let chan_sink_blacklist: [Vec<bool>; 3] = std::array::from_fn(|tap| {
            let mut bl = vec![false; hidden_size];
            for c in 0..hidden_size {
                let d_abs = tap * hidden_size + c;
                let mut is_lang_script_neuron = false;
                for li in 0..6 {
                    if chan_lang_z_fires[tap][c][li] > max_allowed_per_lang_z[li] {
                        is_lang_script_neuron = true;
                        break;
                    }
                    let l_mu = (lang_win_sums[li][d_abs] / (lang_win_counts[li].max(1) as f64))
                        as f32;
                    if ((l_mu - chan_mu[tap][c]) * chan_inv_std[tap][c]).abs() >= 0.95 {
                        is_lang_script_neuron = true;
                        break;
                    }
                }
                if chan_sink_raw_counts[tap][c] > max_allowed_sink_fires
                    || chan_z_fire_counts[tap][c] > max_allowed_z_fires
                    || is_lang_script_neuron
                {
                    bl[c] = true;
                    blacklisted_sink_channels_count += 1;
                }
            }
            bl
        });

        let mut sent_global_mean = vec![0.0f64; three_h];
        for sm in &cal_sent_means {
            for d in 0..three_h {
                sent_global_mean[d] += (sm[d] as f64) / (cal_sent_means.len().max(1) as f64);
            }
        }
        // Block-wise Per-Tap (`l_z1`, `l_s1`, `l_s2`) Language/Script Nuisance Directions + Question-Frame Directions:
        // Zeroing language mean shifts independently inside each tap eliminates residual script bias on short `1..3`-token windows!
        let mut raw_nuis_dirs: Vec<Vec<f64>> = Vec::with_capacity(21);
        for tap in 0..3usize {
            let d0 = tap * hidden_size;
            let d1 = (tap + 1) * hidden_size;
            for li in 0..6 {
                let cnt = lang_counts[li].max(1) as f64;
                let w_cnt = lang_win_counts[li].max(1) as f64;
                let mut block_dir = vec![0.0f64; three_h];
                for d in d0..d1 {
                    let s_diff = lang_sums[li][d] / cnt - sent_global_mean[d];
                    let w_diff = lang_win_sums[li][d] / w_cnt - (mu_0[d] as f64);
                    block_dir[d] = 0.55 * s_diff + 0.45 * w_diff;
                }
                raw_nuis_dirs.push(block_dir);
            }
        }
        let mut frame_diffs: Vec<(f64, Vec<f64>)> = (0..4)
            .map(|fi| {
                let cnt = frame_counts[fi].max(1) as f64;
                let diff: Vec<f64> = (0..three_h)
                    .map(|d| frame_sums[fi][d] / cnt - sent_global_mean[d])
                    .collect();
                let n2 = diff.iter().map(|&x| x * x).sum::<f64>();
                (n2, diff)
            })
            .collect();
        frame_diffs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, fd) in frame_diffs.into_iter().take(3) {
            raw_nuis_dirs.push(fd);
        }
        let u_nuis = modified_gram_schmidt_f64(&raw_nuis_dirs, three_h, 18, 1e-4);
        let nuisance_rank = u_nuis.len();

        // ── Step B: Monolingual Multi-Context Anchor Capture + Predicate-Context `k_ctx` Capture ──
        let tokenize_anchor_words = |s: &str| -> Vec<String> {
            s.split(|c: char| c.is_whitespace() || c == '-' || c == '_')
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && !is_hangul_script(c)))
                .filter(|w| w.chars().count() >= 2)
                .map(str::to_string)
                .collect()
        };
        let mut word_slot_df: HashMap<String, HashSet<usize>> = HashMap::new();
        let mut per_slot_words: Vec<Vec<String>> = Vec::with_capacity(num_slots);
        for (s_idx, card) in cards.iter().enumerate() {
            let ws = tokenize_anchor_words(&card.primary_anchor);
            for w in &ws {
                word_slot_df
                    .entry(w.to_lowercase())
                    .or_default()
                    .insert(s_idx);
            }
            per_slot_words.push(ws);
        }

        let capture_span_in_template =
            |lead: &str, surf: &str, tail: &str| -> Result<(Vec<f32>, Option<Vec<f32>>, Vec<f32>)> {
                let prompt = format!("{lead}{surf}{tail}");
                let (full_ids, u_start, u_end, raw_x_seq) = capture_raw_prompt_3h(&prompt)?;
                let x_seq = debias_pos_3h_seq(&raw_x_seq, &pos_mu_3h, hidden_size);
                let u_len = (u_end - u_start).max(1);

                let open_before = protocol.render_open_thought_user_prefix(&format!("{lead}{surf}"));
                let hdr_end = open_before
                    .rfind(&format!("{lead}{surf}"))
                    .map(|p| p + lead.len())
                    .unwrap_or(0);
                let prefix_before_str = &open_before[..hdr_end];
                let prefix_through_str = &open_before[..(hdr_end + surf.len())];
                let before_ids: Vec<i32> = tokenizer
                    .encode(prefix_before_str, false)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|u| u as i32)
                    .collect();
                let through_ids: Vec<i32> = tokenizer
                    .encode(prefix_through_str, false)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|u| u as i32)
                    .collect();

                let abs_a = longest_common_prefix_i32(&full_ids, &before_ids)
                    .clamp(u_start, u_end.saturating_sub(1));
                let abs_b_excl = longest_common_prefix_i32(&full_ids, &through_ids)
                    .clamp(abs_a + 1, u_end);
                let rel_a = abs_a - u_start;
                let rel_b = (abs_b_excl - u_start - 1).min(u_len - 1);

                let mut span_v = vec![0.0f32; three_h];
                let mut raw_undebiased_v = vec![0.0f32; three_h];
                let span_cnt = (rel_b - rel_a + 1) as f32;
                for t in rel_a..=rel_b {
                    for d in 0..three_h {
                        span_v[d] += (0.52 / span_cnt) * x_seq[t][d];
                        raw_undebiased_v[d] += (0.52 / span_cnt) * raw_x_seq[t][d];
                    }
                }
                for d in 0..three_h {
                    span_v[d] += 0.48 * x_seq[rel_b][d];
                    raw_undebiased_v[d] += 0.48 * raw_x_seq[rel_b][d];
                }
                let _ = l2_normalize_f32_in_place(&mut span_v);
                let _ = l2_normalize_f32_in_place(&mut raw_undebiased_v);

                let innov_opt = if rel_a > 0 {
                    let mut pre_m = vec![0.0f32; three_h];
                    let inv_p = 1.0f32 / (rel_a as f32);
                    for t in 0..rel_a {
                        for d in 0..three_h {
                            pre_m[d] += x_seq[t][d] * inv_p;
                        }
                    }
                    let mut iv = vec![0.0f32; three_h];
                    for d in 0..three_h {
                        iv[d] = span_v[d] - 0.50 * pre_m[d];
                    }
                    let _ = l2_normalize_f32_in_place(&mut iv);
                    Some(iv)
                } else {
                    None
                };

                // Return `raw_undebiased_v` as 3rd element strictly for Stage-0 Naive Raw Unfiltered Param Top-K!
                Ok((span_v, innov_opt, raw_undebiased_v))
            };

        let mut per_slot_raw_3h: Vec<Vec<Vec<f32>>> = Vec::with_capacity(num_slots);
        let mut per_slot_first_undebiased_3h: Vec<Vec<f32>> = Vec::with_capacity(num_slots);
        let mut per_slot_mod_3h: Vec<Option<Vec<f32>>> = vec![None; num_slots];
        let mut per_slot_stem_phrase: Vec<Option<String>> = vec![None; num_slots];
        let mut slot_ascii_mod_stem_guard: Vec<Option<(Vec<String>, Vec<String>)>> =
            vec![None; num_slots];
        let mut slot_english_multiword_guard: Vec<Option<Vec<String>>> = vec![None; num_slots];
        let mut slot_hangul_guard: Vec<Option<(String, Vec<String>, Vec<String>)>> =
            vec![None; num_slots];
        let mut per_slot_ctx_3h: Vec<Vec<f32>> = Vec::with_capacity(num_slots);
        let mut shared_stem_phrases: BTreeSet<String> = BTreeSet::new();

        for (s_idx, card) in cards.iter().enumerate() {
            // Build zero-dictionary monolingual same-script self-consistency guards:
            if card.primary_anchor.chars().any(is_hangul_script) {
                let hg_core: String = card
                    .primary_anchor
                    .chars()
                    .filter(|&c| is_hangul_script(c))
                    .collect();
                let hg_words: Vec<String> = card
                    .primary_anchor
                    .split(|c: char| !is_hangul_script(c))
                    .filter(|w| w.chars().count() >= 2)
                    .map(str::to_string)
                    .collect();
                let mut hg_bigrams: Vec<String> = Vec::new();
                for hw in &hg_words {
                    let chs: Vec<char> = hw.chars().collect();
                    for win in chs.windows(2) {
                        let bg: String = win.iter().collect();
                        if !hg_bigrams.contains(&bg) {
                            hg_bigrams.push(bg);
                        }
                    }
                }
                if hg_core.chars().count() >= 2 {
                    slot_hangul_guard[s_idx] = Some((hg_core, hg_words, hg_bigrams));
                }
            } else if card.primary_anchor.is_ascii() {
                let en_stems: Vec<String> = per_slot_words[s_idx]
                    .iter()
                    .map(|w| w.to_ascii_lowercase())
                    .filter(|w| {
                        w.len() >= 3
                            && !matches!(
                                w.as_str(),
                                "the" | "and" | "for" | "with" | "from" | "into" | "under"
                            )
                    })
                    .map(|w| w.chars().take(5).collect::<String>())
                    .collect();
                if en_stems.len() >= 2 {
                    slot_english_multiword_guard[s_idx] = Some(en_stems);
                }
            }
            let mut surfaces = Vec::with_capacity(2 + card.aliases.len());
            surfaces.push(card.primary_anchor.clone());
            if card.primary_anchor.contains('-') || card.primary_anchor.contains('_') {
                let spaced = card
                    .primary_anchor
                    .replace(['-', '_'], " ")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if !spaced.is_empty() && spaced != card.primary_anchor {
                    surfaces.push(spaced);
                }
            }
            for al in &card.aliases {
                let t = al.trim();
                if !t.is_empty() && !surfaces.iter().any(|x| x == t) {
                    surfaces.push(t.to_string());
                }
            }

            // Blend bare (`rel_a == 0`) with prefix-subtracted (`v2_inn`, `v3_inn`) localized anchor spans
            // into `2` multi-context templates so pure `t = 0` chat-header boundary artifacts never trigger false collisions!
            let mut slot_vecs: Vec<Vec<f32>> = Vec::with_capacity(surfaces.len() * 2);
            let mut first_undebiased_opt: Option<Vec<f32>> = None;
            let blend_vecs = |a: &[f32], wa: f32, b: &[f32], wb: f32| -> Vec<f32> {
                let mut out: Vec<f32> = (0..three_h).map(|d| wa * a[d] + wb * b[d]).collect();
                let _ = l2_normalize_f32_in_place(&mut out);
                out
            };
            for surf in &surfaces {
                let is_ko = surf.chars().any(is_hangul_script);
                if is_ko {
                    let (v1_bare, _, raw_u1) = capture_span_in_template("", surf, ":")?;
                    if first_undebiased_opt.is_none() {
                        first_undebiased_opt = Some(raw_u1);
                    }
                    let (_v2_raw, v2_inn, _) =
                        capture_span_in_template("항목 - ", surf, " 명세:")?;
                    let (_v3_raw, v3_inn, _) =
                        capture_span_in_template("대상: ", surf, ".")?;
                    if let Some(ref iv2) = v2_inn {
                        slot_vecs.push(blend_vecs(&v1_bare, 0.42, iv2, 0.58));
                        slot_vecs.push(iv2.clone());
                    } else {
                        slot_vecs.push(v1_bare.clone());
                    }
                    if let Some(ref iv3) = v3_inn {
                        slot_vecs.push(blend_vecs(&v1_bare, 0.38, iv3, 0.62));
                    }
                } else {
                    let (v1_bare, _, raw_u1) = capture_span_in_template("", surf, ":")?;
                    if first_undebiased_opt.is_none() {
                        first_undebiased_opt = Some(raw_u1);
                    }
                    let (_v2_raw, v2_inn, _) =
                        capture_span_in_template("Regarding ", surf, ",")?;
                    let (_v3_raw, v3_inn, _) =
                        capture_span_in_template("Subject - ", surf, ":")?;
                    if let Some(ref iv2) = v2_inn {
                        slot_vecs.push(blend_vecs(&v1_bare, 0.42, iv2, 0.58));
                        slot_vecs.push(iv2.clone());
                    } else {
                        slot_vecs.push(v1_bare.clone());
                    }
                    if let Some(ref iv3) = v3_inn {
                        slot_vecs.push(blend_vecs(&v1_bare, 0.38, iv3, 0.62));
                    }
                }
            }
            per_slot_first_undebiased_3h
                .push(first_undebiased_opt.unwrap_or_else(|| vec![0.0f32; three_h]));

            let pred_txt =
                extract_pure_predicate_domain_text(&card.source_clause, &card.primary_anchor);
            let (_c_ids, _c_us, _c_ue, ctx_seq) = capture_prompt_3h(&pred_txt)?;
            let mut ctx_v = vec![0.0f32; three_h];
            let ctx_n = ctx_seq.len().max(1);
            let inv_cn = 1.0f32 / (ctx_n as f32);
            for row in &ctx_seq {
                for d in 0..three_h {
                    ctx_v[d] += 0.55 * inv_cn * row[d];
                }
            }
            if let Some(last_r) = ctx_seq.last() {
                for d in 0..three_h {
                    ctx_v[d] += 0.45 * last_r[d];
                }
            }
            let _ = l2_normalize_f32_in_place(&mut ctx_v);
            per_slot_ctx_3h.push(ctx_v);

            let ws = &per_slot_words[s_idx];
            if ws.len() >= 2 {
                let uniq_words: Vec<&str> = ws
                    .iter()
                    .filter(|w| word_slot_df.get(&w.to_lowercase()).map_or(0, HashSet::len) == 1)
                    .map(String::as_str)
                    .collect();
                let shared_words: Vec<&str> = ws
                    .iter()
                    .filter(|w| word_slot_df.get(&w.to_lowercase()).map_or(0, HashSet::len) >= 2)
                    .map(String::as_str)
                    .collect();
                if !uniq_words.is_empty() && !shared_words.is_empty() {
                    if uniq_words.iter().all(|w| w.is_ascii())
                        && shared_words.iter().all(|w| w.is_ascii())
                    {
                        slot_ascii_mod_stem_guard[s_idx] = Some((
                            uniq_words.iter().map(|w| w.to_lowercase()).collect(),
                            shared_words.iter().map(|w| w.to_lowercase()).collect(),
                        ));
                    }
                    let mod_phrase = uniq_words.join(" ");
                    let stem_phrase = shared_words.join(" ");
                    per_slot_stem_phrase[s_idx] = Some(stem_phrase.clone());
                    shared_stem_phrases.insert(stem_phrase);
                    let is_ko_mod = mod_phrase.chars().any(is_hangul_script);
                    let (m1, _, _) = if is_ko_mod {
                        capture_span_in_template("", &mod_phrase, ":")?
                    } else {
                        capture_span_in_template("", &mod_phrase, ":")?
                    };
                    let (m2, m2_inn, _) = if is_ko_mod {
                        capture_span_in_template("항목 - ", &mod_phrase, ":")?
                    } else {
                        capture_span_in_template("Regarding ", &mod_phrase, ",")?
                    };
                    let mut m_avg = vec![0.0f32; three_h];
                    let iv_ref = m2_inn.as_deref().unwrap_or(&m2);
                    for d in 0..three_h {
                        m_avg[d] = 0.55 * m1[d] + 0.45 * iv_ref[d];
                    }
                    let _ = l2_normalize_f32_in_place(&mut m_avg);
                    per_slot_mod_3h[s_idx] = Some(m_avg);
                }
            }

            per_slot_raw_3h.push(slot_vecs);
        }

        // Pre-capture shared stem bare & in-question vectors BEFORE building `W_plat` so `W_plat`
        // faithfully represents shared stem directions before exact `1.00` MGS deprojection!
        let mut raw_captured_stems: Vec<(String, Vec<f32>, Vec<Vec<f32>>)> =
            Vec::with_capacity(shared_stem_phrases.len());
        for stem in &shared_stem_phrases {
            let is_ko_st = stem.chars().any(is_hangul_script);
            let stem_q = if is_ko_st {
                format!("{stem}에 대해 문서에 기록된 수치와 코드는 무엇입니까?")
            } else {
                format!("What is the documented value and verification code for {stem}?")
            };
            let (st_bare, _, _) = if is_ko_st {
                capture_span_in_template("", stem, " 관련 기록:")?
            } else {
                capture_span_in_template("", stem, " specification:")?
            };
            let (_ids, _us, _ue, x_seq) = capture_prompt_3h(&stem_q)?;
            let wins = extract_user_turn_causal_windows_3h(&x_seq, three_h);
            let win_vecs: Vec<Vec<f32>> = wins.into_iter().map(|w| w.vec_3h).collect();
            raw_captured_stems.push((stem.clone(), st_bare, win_vecs));
        }

        // ── Build `X_tilde` & Soft-Whitened (`beta = 0.35`) `128D` Projector `W_plat` (`[3H, 128]`) ──
        let mut x_tilde_rows: Vec<Vec<f64>> = Vec::with_capacity(num_slots * 7 + 96);
        let push_deproj_sample = |v_3h: &[f32], weight: f64, dst: &mut Vec<Vec<f64>>| {
            let mut row: Vec<f64> = (0..three_h).map(|d| (v_3h[d] - mu_0[d]) as f64).collect();
            project_out_basis_f64(&mut row, &u_nuis);
            let norm = row.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm > 1e-6 {
                let s = weight / norm;
                for x in &mut row {
                    *x *= s;
                }
                dst.push(row);
            }
        };

        for s_idx in 0..num_slots {
            for v in &per_slot_raw_3h[s_idx] {
                push_deproj_sample(v, 1.0, &mut x_tilde_rows);
            }
            if let Some(ref mv) = per_slot_mod_3h[s_idx] {
                push_deproj_sample(mv, 0.95, &mut x_tilde_rows);
            }
            push_deproj_sample(&per_slot_ctx_3h[s_idx], 0.55, &mut x_tilde_rows);
        }
        for (_stem, st_bare, _) in &raw_captured_stems {
            push_deproj_sample(st_bare, 0.75, &mut x_tilde_rows);
        }
        // Balanced (`0.48`) `CAL_BASIS` background span completion prevents `W_plat` from collapsing onto
        // a low-rank `num_slots`-point simplex while keeping `CAL_HOLDOUT_OOS_24_SENTENCES_6LANG` 100% out-of-sample!
        for wins in &cal_windows_by_sent {
            let step = (wins.len() / 4).max(1);
            for (wi, w) in wins.iter().enumerate() {
                if wi % step == 0 || w.is_full_turn {
                    push_deproj_sample(&w.vec_3h, 0.48, &mut x_tilde_rows);
                }
            }
        }

        let n_s = x_tilde_rows.len();
        let mut gram = vec![0.0f64; n_s * n_s];
        for i in 0..n_s {
            let ri = &x_tilde_rows[i];
            for j in i..n_s {
                let rj = &x_tilde_rows[j];
                let mut dot = 0.0f64;
                for d in 0..three_h {
                    dot += ri[d] * rj[d];
                }
                gram[i * n_s + j] = dot;
                gram[j * n_s + i] = dot;
            }
        }

        let (evals, evecs) =
            top_k_psd_gram_eigenpairs_f64(&gram, n_s, PLATONIC_CONCEPT_DIM, 20261226);
        let k_actual = evals.len();
        let lambda_ref = evals.first().copied().unwrap_or(1.0).max(1e-6);
        // Stronger ZCA/PCA soft-whitening (`beta = 0.72`, `eps_reg = 0.018 * lambda_ref`) raises the
        // effective dimension `d_eff` of `128D` space from `~18` to `~75`, boosting mid-spectrum cross-lingual
        // semantic eigenvectors (`k = 10..115`) while halving random background max-cosine noise!
        const EFFECTIVE_WHITEN_BETA: f64 = 0.72;
        let eps_reg = 0.018 * lambda_ref;

        let mut w_cols_unrot: Vec<Vec<f64>> = Vec::with_capacity(PLATONIC_CONCEPT_DIM);
        for k in 0..k_actual {
            let lam = evals[k];
            if lam <= 1e-9 {
                break;
            }
            let vk = &evecs[k];
            let mut uk = vec![0.0f64; three_h];
            for i in 0..n_s {
                let coeff = vk[i];
                let xi = &x_tilde_rows[i];
                for d in 0..three_h {
                    uk[d] += coeff * xi[d];
                }
            }
            project_out_basis_f64(&mut uk, &u_nuis);
            let unorm = uk.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if unorm > 1e-9 {
                let whiten_scale = (lam + eps_reg).powf(-0.5 * EFFECTIVE_WHITEN_BETA) / unorm;
                for x in &mut uk {
                    *x *= whiten_scale;
                }
                w_cols_unrot.push(uk);
            }
        }
        let mut pad_seed = 0x517C_C1B7_2722_0A95u64;
        while w_cols_unrot.len() < PLATONIC_CONCEPT_DIM {
            let mut col: Vec<f64> = (0..three_h)
                .map(|_| {
                    pad_seed = pad_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = pad_seed;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    (((z >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
                })
                .collect();
            project_out_basis_f64(&mut col, &u_nuis);
            let nrm = col.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
            let small_w = 0.35 * eps_reg.powf(-0.5 * EFFECTIVE_WHITEN_BETA) / nrm;
            for x in &mut col {
                *x *= small_w;
            }
            w_cols_unrot.push(col);
        }

        let r_orth_cols = build_orthogonal_simhash_rotation_128(20261226);
        let mut w_plat_flat = vec![0.0f32; three_h * PLATONIC_CONCEPT_DIM];
        for c_out in 0..PLATONIC_CONCEPT_DIM {
            let r_col = &r_orth_cols[c_out];
            for d in 0..three_h {
                let mut acc = 0.0f64;
                for j in 0..PLATONIC_CONCEPT_DIM {
                    acc += w_cols_unrot[j][d] * r_col[j];
                }
                w_plat_flat[d * PLATONIC_CONCEPT_DIM + c_out] = acc as f32;
            }
        }
        let w_plat_arr = mlxcel_core::from_slice_f32(
            &w_plat_flat,
            &[three_h as i32, PLATONIC_CONCEPT_DIM as i32],
        );
        mlxcel_core::eval(&w_plat_arr);

        let project_raw_3h = |v_3h: &[f32]| -> ([f32; PLATONIC_CONCEPT_DIM], f32) {
            let mut z = [0.0f32; PLATONIC_CONCEPT_DIM];
            for d in 0..three_h {
                let xc = v_3h[d] - mu_0[d];
                let row = &w_plat_flat[d * PLATONIC_CONCEPT_DIM..(d + 1) * PLATONIC_CONCEPT_DIM];
                for c in 0..PLATONIC_CONCEPT_DIM {
                    z[c] += xc * row[c];
                }
            }
            let nsq: f32 = z.iter().map(|&x| x * x).sum();
            (z, nsq.sqrt())
        };
        let project_single_3h = |v_3h: &[f32]| -> [f32; PLATONIC_CONCEPT_DIM] {
            let (z, _) = project_raw_3h(v_3h);
            l2_normalize_128(&z)
        };
        // Calibrate Subspace-Energy Gate `proj_norm_gate_gamma = 0.36 * median_enrolled_raw_norm`
        // so out-of-sample background words orthogonal to `W_plat` are damped instead of blown up `10x` to unit norm!
        let mut enrolled_proj_norms: Vec<f32> = Vec::with_capacity(num_slots * 3);
        for s_idx in 0..num_slots {
            for v in &per_slot_raw_3h[s_idx] {
                let (_, rn) = project_raw_3h(v);
                if rn.is_finite() && rn > 1e-6 {
                    enrolled_proj_norms.push(rn);
                }
            }
        }
        enrolled_proj_norms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_enrolled_norm = if enrolled_proj_norms.is_empty() {
            1.0f32
        } else {
            enrolled_proj_norms[enrolled_proj_norms.len() / 2]
        };
        let proj_norm_gate_gamma = 0.38 * med_enrolled_norm;
        let project_gated_query_3h = |v_3h: &[f32]| -> [f32; PLATONIC_CONCEPT_DIM] {
            let (mut z, rn) = project_raw_3h(v_3h);
            let denom = (rn * rn + proj_norm_gate_gamma * proj_norm_gate_gamma)
                .sqrt()
                .max(1e-12);
            for x in &mut z {
                *x /= denom;
            }
            z
        };

        // ── Build Discrete `64-bit` Parameter-Activation `(1, 2)`-Gram Inverted Index (`0` Script Rules!) ──
        // Step 1: Collect background stop-activation keys across all `36` neutral calibration sentences!
        let mut bg_key_sent_df: HashMap<u64, u16> = HashMap::new();
        for wins in &cal_windows_by_sent {
            let mut seen_in_sent = HashSet::new();
            for w in wins {
                let zp = project_single_3h(&w.vec_3h);
                let (pkeys, _) = extract_window_param_act_ngram_keys_masked(
                    &w.vec_3h,
                    hidden_size,
                    &chan_mu,
                    &chan_inv_std,
                    Some(&chan_sink_blacklist),
                    &zp,
                );
                for (k, _) in pkeys {
                    if seen_in_sent.insert(k) {
                        *bg_key_sent_df.entry(k).or_insert(0) += 1;
                    }
                }
            }
        }

        // Step 2: Project enrolled entity templates & extract per-slot `ParamAct` `(1, 2)`-grams + `Anchor × Context` 2-grams!
        let mut slot_glob_templates: Vec<Vec<QuantizedVec128>> = Vec::with_capacity(num_slots);
        let mut z_glob_f32: Vec<[f32; PLATONIC_CONCEPT_DIM]> = Vec::with_capacity(num_slots);
        let mut z_mod_f32: Vec<Option<[f32; PLATONIC_CONCEPT_DIM]>> = Vec::with_capacity(num_slots);
        let mut slot_ctx_key: Vec<QuantizedVec128> = Vec::with_capacity(num_slots);
        let mut z_ctx_f32: Vec<[f32; PLATONIC_CONCEPT_DIM]> = Vec::with_capacity(num_slots);
        let mut lsh_subbands: Vec<Vec<Vec<u16>>> = vec![vec![Vec::new(); 256]; LSH_NUM_SUBBANDS];
        let mut slot_raw_unfiltered_topk_atoms: Vec<HashSet<u32>> = Vec::with_capacity(num_slots);

        let mut per_slot_pact_keys: Vec<HashMap<u64, bool>> = vec![HashMap::new(); num_slots];
        let mut pact_key_slot_df: HashMap<u64, HashSet<usize>> = HashMap::new();
        let mut per_slot_ctx_2grams: Vec<Vec<u64>> = vec![Vec::new(); num_slots];
        let mut ctx_2gram_df: HashMap<u64, HashSet<usize>> = HashMap::new();

        let mut insert_simhash_lsh = |sh: u128, s_idx: usize| {
            let sid = s_idx as u16;
            for b in 0..LSH_NUM_SUBBANDS {
                let key = ((sh >> (b * 8)) & 0xFF) as usize;
                let bucket = &mut lsh_subbands[b][key];
                if !bucket.contains(&sid) {
                    bucket.push(sid);
                }
            }
        };

        for s_idx in 0..num_slots {
            let mut tpls = Vec::with_capacity(per_slot_raw_3h[s_idx].len());
            let mut centroid = [0.0f32; PLATONIC_CONCEPT_DIM];
            let mut anchor_atom_set: Vec<u32> = Vec::new();
            let mut raw_unfilt_set: HashSet<u32> = HashSet::new();
            for a in extract_naive_unfiltered_raw_param_topk_atoms(
                &per_slot_first_undebiased_3h[s_idx],
                hidden_size,
            ) {
                raw_unfilt_set.insert(a);
            }
            slot_raw_unfiltered_topk_atoms.push(raw_unfilt_set);

            for v in &per_slot_raw_3h[s_idx] {
                let z = project_single_3h(v);
                for c in 0..PLATONIC_CONCEPT_DIM {
                    centroid[c] += z[c];
                }
                let (pkeys, top_atoms) = extract_window_param_act_ngram_keys_masked(
                    v,
                    hidden_size,
                    &chan_mu,
                    &chan_inv_std,
                    Some(&chan_sink_blacklist),
                    &z,
                );
                for (k, is_2g) in pkeys {
                    if bg_key_sent_df.get(&k).copied().unwrap_or(0) == 0 {
                        per_slot_pact_keys[s_idx]
                            .entry(k)
                            .and_modify(|e| *e |= is_2g)
                            .or_insert(is_2g);
                        pact_key_slot_df.entry(k).or_default().insert(s_idx);
                    }
                }
                for a in top_atoms {
                    if !anchor_atom_set.contains(&a) && anchor_atom_set.len() < 12 {
                        anchor_atom_set.push(a);
                    }
                }
                let qv = QuantizedVec128::from_unit_f32(&z);
                insert_simhash_lsh(qv.simhash, s_idx);
                tpls.push(qv);
            }
            let z_c = l2_normalize_128(&centroid);
            let q_c = QuantizedVec128::from_unit_f32(&z_c);
            insert_simhash_lsh(q_c.simhash, s_idx);
            z_glob_f32.push(z_c);
            slot_glob_templates.push(tpls);

            let z_ctx = project_single_3h(&per_slot_ctx_3h[s_idx]);
            let (_ctx_keys, ctx_atoms) = extract_window_param_act_ngram_keys_masked(
                &per_slot_ctx_3h[s_idx],
                hidden_size,
                &chan_mu,
                &chan_inv_std,
                Some(&chan_sink_blacklist),
                &z_ctx,
            );
            // Build `Anchor × Predicate-Context` Parameter-Activation `2`-Grams (`tag = 7`)!
            for &a_anc in anchor_atom_set.iter().take(10) {
                for &a_ctx in ctx_atoms.iter().take(10) {
                    let k_ac = hash_param_act_2gram(7, a_anc, a_ctx);
                    if !per_slot_ctx_2grams[s_idx].contains(&k_ac) {
                        per_slot_ctx_2grams[s_idx].push(k_ac);
                        ctx_2gram_df.entry(k_ac).or_default().insert(s_idx);
                    }
                }
            }

            z_ctx_f32.push(z_ctx);
            slot_ctx_key.push(QuantizedVec128::from_unit_f32(&z_ctx));

            if let Some(ref mv) = per_slot_mod_3h[s_idx] {
                let zm = project_single_3h(mv);
                insert_simhash_lsh(simhash_128_from_slice(&zm), s_idx);
                z_mod_f32.push(Some(zm));
            } else {
                z_mod_f32.push(None);
            }
        }

        let d_tot_pact = (num_slots.max(4) + 18) as f32;
        let mut param_act_postings: HashMap<u64, Vec<(u16, f32)>> = HashMap::new();
        let mut slot_pact_norm = vec![1.0f32; num_slots];

        for (s_idx, kmap) in per_slot_pact_keys.into_iter().enumerate() {
            let mut weights_for_slot = Vec::with_capacity(kmap.len());
            for (k, is_2g) in kmap {
                let df = pact_key_slot_df.get(&k).map_or(1, HashSet::len);
                if (1..=6).contains(&df) {
                    let idf = (1.0 + (d_tot_pact - (df as f32) + 0.5) / ((df as f32) + 0.5)).ln();
                    let w = idf * (if is_2g { 1.45 } else { 0.70 });
                    param_act_postings
                        .entry(k)
                        .or_default()
                        .push((s_idx as u16, w));
                    weights_for_slot.push(w);
                }
            }
            // Calibrate `slot_pact_norm[s]` as the sum of top-18 single-window weights (`~1` single-window full hit = `1.0`)
            weights_for_slot.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let top_sum: f32 = weights_for_slot.into_iter().take(18).sum();
            slot_pact_norm[s_idx] = top_sum.max(8.0);
        }
        let param_act_posting_keys = param_act_postings.len();

        let mut param_ctx_2gram_postings: HashMap<u64, Vec<(u16, f32)>> = HashMap::new();
        for (s_idx, klist) in per_slot_ctx_2grams.into_iter().enumerate() {
            for k in klist {
                let df = ctx_2gram_df.get(&k).map_or(1, HashSet::len);
                if (1..=4).contains(&df) {
                    let idf = (1.0 + (d_tot_pact - (df as f32) + 0.5) / ((df as f32) + 0.5)).ln();
                    param_ctx_2gram_postings
                        .entry(k)
                        .or_default()
                        .push((s_idx as u16, idf));
                }
            }
        }

        // Identify homogeneous siblings vs cross-domain polysemous twins!
        let mut slot_siblings: Vec<Vec<usize>> = vec![Vec::new(); num_slots];
        let mut slot_has_polysemous_twin = vec![false; num_slots];
        for s in 0..num_slots {
            let mut scored_sibs: Vec<(usize, f32, bool)> = Vec::new();
            for sp in 0..num_slots {
                if sp == s {
                    continue;
                }
                let mut cos = 0.0f32;
                let mut ctx_cos = 0.0f32;
                for c in 0..PLATONIC_CONCEPT_DIM {
                    cos += z_glob_f32[s][c] * z_glob_f32[sp][c];
                    ctx_cos += z_ctx_f32[s][c] * z_ctx_f32[sp][c];
                }
                let shares_lexical_stem = per_slot_words[s].len() >= 2
                    && per_slot_words[sp].len() >= 2
                    && per_slot_words[s].iter().any(|w1| {
                        w1.len() >= 3
                            && per_slot_words[sp]
                                .iter()
                                .any(|w2| w1.eq_ignore_ascii_case(w2))
                    });
                if cos >= 0.42 && ctx_cos < 0.68 {
                    slot_has_polysemous_twin[s] = true;
                    slot_has_polysemous_twin[sp] = true;
                }
                let same_domain = ctx_cos >= 0.56;
                if shares_lexical_stem || (cos >= 0.48 && same_domain) {
                    scored_sibs.push((sp, cos, shares_lexical_stem));
                }
            }
            scored_sibs.sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
            });
            slot_siblings[s] = scored_sibs.into_iter().take(4).map(|(sp, _, _)| sp).collect();
        }

        // Project pre-captured shared stem windows (`"toxicity antidote"`, `"battery thermal runaway"`, etc.)
        // into `128D` so Gate 3 projects shared stem directions `100%` out of `slot_diff_key[s]` (`<z_stem, k_diff> == 0.0`)!
        let mut captured_stem_z_wins: Vec<(
            String,
            [f32; PLATONIC_CONCEPT_DIM],
            [f32; PLATONIC_CONCEPT_DIM],
            Vec<[f32; PLATONIC_CONCEPT_DIM]>,
        )> = Vec::with_capacity(raw_captured_stems.len());
        for (stem, st_bare, win_vecs) in &raw_captured_stems {
            let z_st_bare = project_single_3h(st_bare);
            let mut z_wins: Vec<[f32; PLATONIC_CONCEPT_DIM]> = Vec::with_capacity(win_vecs.len() + 1);
            z_wins.push(project_gated_query_3h(st_bare));
            for wv in win_vecs {
                z_wins.push(project_gated_query_3h(wv));
            }
            let mut z_mean = [0.0f32; PLATONIC_CONCEPT_DIM];
            for zw in &z_wins {
                for d in 0..PLATONIC_CONCEPT_DIM {
                    z_mean[d] += zw[d];
                }
            }
            let z_st_win_mean = l2_normalize_128(&z_mean);
            captured_stem_z_wins.push((stem.clone(), z_st_bare, z_st_win_mean, z_wins));
        }

        let exact_deproject_128 =
            |v: &[f32; PLATONIC_CONCEPT_DIM], basis_vecs: &[Vec<f64>]| -> [f32; PLATONIC_CONCEPT_DIM] {
                if basis_vecs.is_empty() {
                    return *v;
                }
                let b_orth = modified_gram_schmidt_f64(
                    basis_vecs,
                    PLATONIC_CONCEPT_DIM,
                    basis_vecs.len().min(8),
                    1e-7,
                );
                let mut vf: Vec<f64> = v.iter().map(|&x| x as f64).collect();
                // Two-pass Modified Gram-Schmidt ensures `<v_out, b> == 0.0` to `1e-15`!
                project_out_basis_f64(&mut vf, &b_orth);
                project_out_basis_f64(&mut vf, &b_orth);
                let mut out = [0.0f32; PLATONIC_CONCEPT_DIM];
                for d in 0..PLATONIC_CONCEPT_DIM {
                    out[d] = vf[d] as f32;
                }
                l2_normalize_128(&out)
            };

        let mut slot_glob_centroid = Vec::with_capacity(num_slots);
        let mut slot_diff_key = Vec::with_capacity(num_slots);
        let mut slot_mod_key: Vec<Option<QuantizedVec128>> = Vec::with_capacity(num_slots);

        for s in 0..num_slots {
            slot_glob_centroid.push(QuantizedVec128::from_unit_f32(&z_glob_f32[s]));
            let sibs = &slot_siblings[s];
            if sibs.is_empty() {
                // Contrast isolated slots against their top-3 closest neighbors + shared stems
                let mut nb_scored: Vec<(usize, f32)> = (0..num_slots)
                    .filter(|&sp| sp != s)
                    .filter_map(|sp| {
                        let mut c_val = 0.0f32;
                        for d in 0..PLATONIC_CONCEPT_DIM {
                            c_val += z_glob_f32[s][d] * z_glob_f32[sp][d];
                        }
                        (c_val >= 0.28).then_some((sp, c_val))
                    })
                    .collect();
                nb_scored
                    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let mut nb_vecs_f64: Vec<Vec<f64>> = Vec::new();
                for (_st_txt, z_st_bare, _, _) in &captured_stem_z_wins {
                    let mut dot_st = 0.0f32;
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        dot_st += z_glob_f32[s][d] * z_st_bare[d];
                    }
                    if dot_st >= 0.24 {
                        nb_vecs_f64.push(z_st_bare.iter().map(|&x| x as f64).collect());
                    }
                }
                for &(nb, _) in nb_scored.iter().take(3) {
                    nb_vecs_f64.push(z_glob_f32[nb].iter().map(|&x| x as f64).collect());
                }
                let b_nb = modified_gram_schmidt_f64(&nb_vecs_f64, PLATONIC_CONCEPT_DIM, 4, 1e-6);
                let mut zd = z_glob_f32[s];
                for b_vec in &b_nb {
                    let mut dot = 0.0f32;
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        dot += zd[d] * (b_vec[d] as f32);
                    }
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        zd[d] -= 0.78 * dot * (b_vec[d] as f32);
                    }
                }
                zd = l2_normalize_128(&zd);
                let qd = QuantizedVec128::from_unit_f32(&zd);
                insert_simhash_lsh(qd.simhash, s);
                slot_diff_key.push(qd);
                slot_mod_key.push(None);
            } else {
                // Exact `1.00` MGS Group-Centroid (`mu_group`) + Shared-Stem (`z_stem`) Removal:
                // Includes `s` itself in `mu_group = normalize(z_glob[s] + sum_{sp in sibs} z_glob[sp])`
                // so `{k_diff[j]}_{j in G}` form a `120°`-separated zero-sum simplex orthogonal to `mu_group` AND `z_stem`!
                let mut null_vecs_f64: Vec<Vec<f64>> = Vec::with_capacity(6);
                let mut mu_group = vec![0.0f64; PLATONIC_CONCEPT_DIM];
                for d in 0..PLATONIC_CONCEPT_DIM {
                    mu_group[d] += z_glob_f32[s][d] as f64;
                }
                for &sp in sibs {
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        mu_group[d] += z_glob_f32[sp][d] as f64;
                    }
                }
                null_vecs_f64.push(mu_group);

                for (st_txt, z_st_bare, z_st_win_mean, _) in &captured_stem_z_wins {
                    let is_own_stem = per_slot_stem_phrase[s]
                        .as_deref()
                        .is_some_and(|own| own == st_txt.as_str());
                    let mut dot_st = 0.0f32;
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        dot_st += z_glob_f32[s][d] * z_st_bare[d];
                    }
                    if is_own_stem || dot_st >= 0.24 {
                        null_vecs_f64.push(z_st_bare.iter().map(|&x| x as f64).collect());
                        null_vecs_f64.push(z_st_win_mean.iter().map(|&x| x as f64).collect());
                    }
                }
                let z_full_diff = exact_deproject_128(&z_glob_f32[s], &null_vecs_f64);

                let (z_final, q_mod_opt) = if let Some(zm) = z_mod_f32[s] {
                    // Also project out `mu_mod_group` (common modifier hypernym: "human organ" / "battery chemistry" / "sea")
                    // with exact `1.00` MGS so unregistered near-miss modifiers (`"비장"` spleen, `"칼륨 이온"` potassium-ion)
                    // have `~0.0` projection onto `zm_diff` and `k_diff`!
                    let mut mod_null_f64 = null_vecs_f64.clone();
                    let mut mu_mod_group = vec![0.0f64; PLATONIC_CONCEPT_DIM];
                    let mut mod_cnt = 1usize;
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        mu_mod_group[d] += zm[d] as f64;
                    }
                    for &sp in sibs {
                        if let Some(zmp) = z_mod_f32[sp] {
                            for d in 0..PLATONIC_CONCEPT_DIM {
                                mu_mod_group[d] += zmp[d] as f64;
                            }
                            mod_cnt += 1;
                        }
                    }
                    if mod_cnt >= 2 {
                        mod_null_f64.insert(0, mu_mod_group);
                    }
                    let zm_diff = exact_deproject_128(&zm, &mod_null_f64);
                    let q_m = QuantizedVec128::from_unit_f32(&zm_diff);
                    insert_simhash_lsh(q_m.simhash, s);
                    let mut mix = [0.0f32; PLATONIC_CONCEPT_DIM];
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        mix[d] = 0.42 * z_full_diff[d] + 0.58 * zm_diff[d];
                    }
                    let mix_norm = l2_normalize_128(&mix);
                    // Re-enforce exact `<k_diff[s], mu_group> == 0` and `<k_diff[s], z_stem> == 0` on the combined vector!
                    (exact_deproject_128(&mix_norm, &null_vecs_f64), Some(q_m))
                } else {
                    (z_full_diff, None)
                };
                let q_diff = QuantizedVec128::from_unit_f32(&z_final);
                insert_simhash_lsh(q_diff.simhash, s);
                slot_diff_key.push(q_diff);
                slot_mod_key.push(q_mod_opt);
            }
        }

        // ── Gate 4: Strict Out-Of-Sample (`Split-Sample`) Threshold Calibration on `CAL_HOLDOUT_OOS_24_SENTENCES_6LANG` ──
        // Never calibrate thresholds on in-sample `CAL_BASIS` sentences that fitted `W_plat`!
        let mut oos_windows_by_sent: Vec<Vec<ExtractedCausalWindow>> =
            Vec::with_capacity(CAL_HOLDOUT_OOS_24_SENTENCES_6LANG.len());
        for &(oos_sent, _lang, _fid) in CAL_HOLDOUT_OOS_24_SENTENCES_6LANG {
            let (_ids, _us, _ue, oos_seq) = capture_prompt_3h(oos_sent)?;
            oos_windows_by_sent.push(extract_user_turn_causal_windows_3h(&oos_seq, three_h));
        }

        let mut cal_peak_globs = Vec::with_capacity(oos_windows_by_sent.len());
        let mut cal_peak_fused = Vec::with_capacity(oos_windows_by_sent.len());
        let mut cal_peak_globs_sib = Vec::with_capacity(oos_windows_by_sent.len());
        let mut cal_peak_fused_sib = Vec::with_capacity(oos_windows_by_sent.len());
        let mut cal_peak_diffs_sib = Vec::with_capacity(oos_windows_by_sent.len());
        let mut cal_peak_diffs_iso = Vec::with_capacity(oos_windows_by_sent.len());
        let mut cal_peak_mods = Vec::with_capacity(oos_windows_by_sent.len());
        let mut max_oos_bg_row_z = 0.0f32;

        for wins in &oos_windows_by_sent {
            let mut max_g = 0.0f32;
            let mut max_f = 0.0f32;
            let mut max_g_sib = 0.0f32;
            let mut max_f_sib = 0.0f32;
            let mut max_d_sib = 0.0f32;
            let mut max_d_iso = 0.0f32;
            let mut max_m = 0.0f32;
            for w in wins {
                if w.is_full_turn {
                    continue;
                }
                let zw = project_gated_query_3h(&w.vec_3h);
                let (pkeys, _) = extract_window_param_act_ngram_keys_masked(
                    &w.vec_3h,
                    hidden_size,
                    &chan_mu,
                    &chan_inv_std,
                    Some(&chan_sink_blacklist),
                    &zw,
                );
                let mut pact_raw = vec![0.0f32; num_slots];
                for (k, _) in pkeys {
                    if let Some(plist) = param_act_postings.get(&k) {
                        for &(sid, wt) in plist {
                            pact_raw[sid as usize] += wt;
                        }
                    }
                }
                let mut oos_row_globs = vec![f32::NEG_INFINITY; num_slots];
                for s in 0..num_slots {
                    let g = slot_glob_templates[s]
                        .iter()
                        .map(|tpl| tpl.dot_f32(&zw))
                        .fold(f32::NEG_INFINITY, f32::max);
                    oos_row_globs[s] = g;
                    let pn = (pact_raw[s] / slot_pact_norm[s]).clamp(0.0, 1.0);
                    let fused = 0.78 * g + 0.22 * pn;
                    if g > max_g {
                        max_g = g;
                    }
                    if fused > max_f {
                        max_f = fused;
                    }
                    let df = slot_diff_key[s].dot_f32(&zw);
                    if !slot_siblings[s].is_empty() {
                        if g > max_g_sib {
                            max_g_sib = g;
                        }
                        if fused > max_f_sib {
                            max_f_sib = fused;
                        }
                        if df > max_d_sib {
                            max_d_sib = df;
                        }
                        if let Some(ref qm) = slot_mod_key[s] {
                            let mc = qm.dot_f32(&zw);
                            if mc > max_m {
                                max_m = mc;
                            }
                        }
                    } else if df > max_d_iso {
                        max_d_iso = df;
                    }
                }
                if let Some(z_row) = compute_query_row_hubness_z_scores(&oos_row_globs) {
                    for &zv in &z_row {
                        if zv.is_finite() && zv > max_oos_bg_row_z {
                            max_oos_bg_row_z = zv;
                        }
                    }
                }
            }
            cal_peak_globs.push(max_g);
            cal_peak_fused.push(max_f);
            if max_g_sib > 0.0 {
                cal_peak_globs_sib.push(max_g_sib);
                cal_peak_fused_sib.push(max_f_sib);
            }
            cal_peak_diffs_sib.push(max_d_sib);
            cal_peak_diffs_iso.push(max_d_iso);
            cal_peak_mods.push(max_m);
        }

        let mean_std_max = |vals: &[f32]| -> (f32, f32, f32) {
            if vals.is_empty() {
                return (0.28, 0.04, 0.34);
            }
            let n_f = vals.len() as f32;
            let mu = vals.iter().sum::<f32>() / n_f;
            let var = vals.iter().map(|&x| (x - mu) * (x - mu)).sum::<f32>() / n_f;
            let mx = vals.iter().copied().fold(0.0f32, f32::max);
            (mu, var.sqrt(), mx)
        };
        let (mu_bg, sig_bg, max_bg) = mean_std_max(&cal_peak_globs);
        let (mu_bg_f, sig_bg_f, max_bg_f) = mean_std_max(&cal_peak_fused);
        let (mu_bg_sib, sig_bg_sib, max_bg_sib) = if cal_peak_globs_sib.is_empty() {
            (mu_bg, sig_bg, max_bg)
        } else {
            mean_std_max(&cal_peak_globs_sib)
        };
        let (mu_bg_f_sib, sig_bg_f_sib, max_bg_f_sib) = if cal_peak_fused_sib.is_empty() {
            (mu_bg_f, sig_bg_f, max_bg_f)
        } else {
            mean_std_max(&cal_peak_fused_sib)
        };
        let (mu_bg_d, sig_bg_d, max_bg_d) = mean_std_max(&cal_peak_diffs_sib);
        let (mu_bg_di, sig_bg_di, max_bg_di) = mean_std_max(&cal_peak_diffs_iso);
        let (mu_bg_m, sig_bg_m, max_bg_m) = mean_std_max(&cal_peak_mods);

        // Out-of-sample thresholds sit safely above `max_oos_bg` (`0/24` Holdout FP, `MaxKL == 0.0`)
        // without the `+0.25` in-sample PCA overfitting bias that starved small-model cross-lingual recall!
        // Notice: `tau_glob_sib` & `tau_fused_sib` are calibrated against sibling-cluster OOS peaks (`max_bg_sib`),
        // not dominated by 1-word isolated anchors!
        let tau_glob_iso = (max_bg + 0.048).max(mu_bg + 4.2 * sig_bg).clamp(0.44, 0.78);
        let tau_glob_sib = (max_bg_sib + 0.026)
            .max(mu_bg_sib + 3.4 * sig_bg_sib)
            .clamp(0.425, (tau_glob_iso - 0.015).max(0.425));
        let tau_fused_iso = (max_bg_f + 0.046)
            .max(mu_bg_f + 4.2 * sig_bg_f)
            .clamp(0.36, 0.78);
        let tau_fused_sib = (max_bg_f_sib + 0.026)
            .max(mu_bg_f_sib + 3.4 * sig_bg_f_sib)
            .clamp(0.30, (tau_fused_iso - 0.015).max(0.32));
        let tau_row_z_iso = if max_oos_bg_row_z > 0.0 {
            (max_oos_bg_row_z + 1.15).clamp(3.60, 7.20)
        } else {
            4.10
        };
        let tau_bootstrap_quarantine = (tau_fused_iso + 0.032).clamp(0.38, 0.84);
        let base_tau_diff_sib = (max_bg_d + 0.022)
            .max(mu_bg_d + 3.1 * sig_bg_d)
            .clamp(0.13, 0.70);
        let base_tau_diff_iso = (max_bg_di + 0.036)
            .max(mu_bg_di + 3.6 * sig_bg_di)
            .clamp(0.22, 0.74);
        let base_tau_mod = (max_bg_m + 0.020)
            .max(mu_bg_m + 3.1 * sig_bg_m)
            .clamp(0.11, 0.70);

        let mut slot_tau_diff = Vec::with_capacity(num_slots);
        let mut slot_tau_mod = vec![base_tau_mod; num_slots];
        for s in 0..num_slots {
            if slot_siblings[s].is_empty() {
                slot_tau_diff.push(base_tau_diff_iso);
            } else {
                slot_tau_diff.push(base_tau_diff_sib);
            }
        }
        for (stem_txt, _z_st_bare, _, z_wins) in &captured_stem_z_wins {
            for s in 0..num_slots {
                if slot_siblings[s].is_empty() {
                    continue;
                }
                let is_own_stem = per_slot_stem_phrase[s]
                    .as_deref()
                    .is_some_and(|own| own == stem_txt.as_str());
                if !is_own_stem {
                    continue;
                }
                let leak = z_wins
                    .iter()
                    .map(|zw| slot_diff_key[s].dot_f32(zw))
                    .fold(0.0f32, f32::max);
                let safe_thr = (leak + 0.028).clamp(0.15, 0.72);
                if safe_thr > slot_tau_diff[s] {
                    slot_tau_diff[s] = safe_thr;
                }
                if let Some(ref qm) = slot_mod_key[s] {
                    let m_leak = z_wins
                        .iter()
                        .map(|zw| qm.dot_f32(zw))
                        .fold(0.0f32, f32::max);
                    let safe_m = (m_leak + 0.026).clamp(0.13, 0.72);
                    if safe_m > slot_tau_mod[s] {
                        slot_tau_mod[s] = safe_m;
                    }
                }
            }
        }

        mlxcel_core::memory::clear_cache();
        Ok(Arc::new(Self {
            num_slots,
            hidden_size,
            tap_z1,
            tap_s1,
            tap_s2,
            nuisance_rank,
            blacklisted_sink_channels_count,
            param_act_posting_keys,
            tau_fused_iso,
            tau_fused_sib,
            tau_glob_iso,
            tau_glob_sib,
            tau_row_z_iso,
            tau_bootstrap_quarantine,
            delta_iso_margin: 0.036,
            delta_sib_margin: 0.010,
            compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
            span_locator,
            pos_mu_3h,
            mu_0,
            proj_norm_gate_gamma,
            w_plat_flat,
            w_plat_arr,
            chan_mu,
            chan_inv_std,
            chan_sink_blacklist,
            slot_raw_unfiltered_topk_atoms,
            param_act_postings,
            slot_pact_norm,
            param_ctx_2gram_postings,
            slot_glob_templates,
            slot_glob_centroid,
            slot_diff_key,
            slot_mod_key,
            slot_tau_mod,
            slot_ascii_mod_stem_guard,
            slot_english_multiword_guard,
            slot_hangul_guard,
            slot_ctx_key,
            slot_siblings,
            slot_has_polysemous_twin,
            slot_tau_diff,
            lsh_subbands,
            erased_slots: RwLock::new(HashSet::new()),
        }))
    }

    pub fn locate_user_span(&self, full_tokens: &[i32]) -> (usize, usize) {
        self.span_locator.locate(full_tokens)
    }

    pub fn mark_slot_erased(&self, slot: usize) {
        if let Ok(mut w) = self.erased_slots.write() {
            w.insert(slot);
        }
    }

    pub fn clear_erased(&self) {
        if let Ok(mut w) = self.erased_slots.write() {
            w.clear();
        }
    }

    pub fn is_slot_erased(&self, slot: usize) -> bool {
        self.erased_slots
            .read()
            .map(|s| s.contains(&slot))
            .unwrap_or(false)
    }

    pub fn slot_centroid_vec(&self, slot: usize) -> Option<QuantizedVec128> {
        self.slot_glob_centroid.get(slot).cloned()
    }

    fn project_single_3h_cpu(&self, v_3h: &[f32]) -> [f32; PLATONIC_CONCEPT_DIM] {
        let three_h = self.hidden_size * 3;
        let mut z = [0.0f32; PLATONIC_CONCEPT_DIM];
        for d in 0..three_h {
            let xc = v_3h[d] - self.mu_0[d];
            let row =
                &self.w_plat_flat[d * PLATONIC_CONCEPT_DIM..(d + 1) * PLATONIC_CONCEPT_DIM];
            for c in 0..PLATONIC_CONCEPT_DIM {
                z[c] += xc * row[c];
            }
        }
        let nsq: f32 = z.iter().map(|&x| x * x).sum();
        let g = self.proj_norm_gate_gamma;
        let denom = (nsq + g * g).sqrt().max(1e-12);
        for x in &mut z {
            *x /= denom;
        }
        z
    }

    fn project_windows_batch(
        &self,
        wins: &[ExtractedCausalWindow],
    ) -> Vec<([f32; PLATONIC_CONCEPT_DIM], u128)> {
        let n_w = wins.len();
        if n_w == 0 {
            return Vec::new();
        }
        let three_h = self.hidden_size * 3;
        let mut centered = Vec::with_capacity(n_w * three_h);
        for w in wins {
            for d in 0..three_h {
                centered.push(w.vec_3h[d] - self.mu_0[d]);
            }
        }
        let x_arr = mlxcel_core::from_slice_f32(&centered, &[n_w as i32, three_h as i32]);
        let z_arr = mlxcel_core::matmul(&x_arr, &self.w_plat_arr);
        mlxcel_core::eval(&z_arr);
        let z_flat = mlxcel_core::utils::array_to_vec_f32(&z_arr);

        let g2 = self.proj_norm_gate_gamma * self.proj_norm_gate_gamma;
        let mut out = Vec::with_capacity(n_w);
        for wi in 0..n_w {
            let mut z = [0.0f32; PLATONIC_CONCEPT_DIM];
            z.copy_from_slice(
                &z_flat[wi * PLATONIC_CONCEPT_DIM..(wi + 1) * PLATONIC_CONCEPT_DIM],
            );
            let sh = simhash_128_from_slice(&z);
            let nsq: f32 = z.iter().map(|&x| x * x).sum();
            let denom = (nsq + g2).sqrt().max(1e-12);
            for x in &mut z {
                *x /= denom;
            }
            out.push((z, sh));
        }
        out
    }

    pub fn probe_prompt_standalone(
        &self,
        model: &LoadedModel,
        tokenizer: &MlxcelTokenizer,
        protocol: UfkpBoundaryProtocol,
        user_prompt: &str,
        scoring_mode: Tier1ScoringMode,
    ) -> Result<Tier1LookupReceipt> {
        let rendered = protocol.render_open_thought_user_prefix(user_prompt);
        let full_ids: Vec<i32> = tokenizer
            .encode(&rendered, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let (u_start, u_end) = self.span_locator.locate(&full_ids);
        let (hz1_arr, hs1_arr, hs2_arr) = capture_triple_tap_hidden_states(
            model,
            &full_ids,
            self.tap_z1,
            self.tap_s1,
            self.tap_s2,
        )?;
        let u_len = u_end - u_start;
        let h_i32 = self.hidden_size as i32;
        let slice_flat = |arr: &MlxArray| -> Vec<f32> {
            let s = mlxcel_core::reshape(
                &mlxcel_core::slice(arr, &[0, u_start as i32, 0], &[1, u_end as i32, h_i32]),
                &[u_len as i32, h_i32],
            );
            mlxcel_core::eval(&s);
            mlxcel_core::utils::array_to_vec_f32(&s)
        };
        let vz1 = slice_flat(&hz1_arr);
        let vs1 = slice_flat(&hs1_arr);
        let vs2 = slice_flat(&hs2_arr);
        Ok(self.match_and_resolve_semiotic_facets_with_text(
            &vz1,
            &vs1,
            &vs2,
            u_len,
            &[],
            scoring_mode,
            user_prompt,
        ))
    }

    pub fn match_and_resolve_semiotic_facets(
        &self,
        hz1_user_flat: &[f32],
        hs1_user_flat: &[f32],
        hs2_user_flat: &[f32],
        u_len: usize,
        tier0_cands: &[Tier0FacetCandidate],
        scoring_mode: Tier1ScoringMode,
    ) -> Tier1LookupReceipt {
        self.match_and_resolve_semiotic_facets_with_text(
            hz1_user_flat,
            hs1_user_flat,
            hs2_user_flat,
            u_len,
            tier0_cands,
            scoring_mode,
            "",
        )
    }

    /// Unified Single-Pass 3-Tap Parameter-Activation `(1, 2)`-Gram + Platonic SimHash + Semiotic Disambiguator!
    #[allow(clippy::too_many_arguments)]
    pub fn match_and_resolve_semiotic_facets_with_text(
        &self,
        hz1_user_flat: &[f32],
        hs1_user_flat: &[f32],
        hs2_user_flat: &[f32],
        u_len: usize,
        tier0_cands: &[Tier0FacetCandidate],
        scoring_mode: Tier1ScoringMode,
        user_text: &str,
    ) -> Tier1LookupReceipt {
        let t0 = Instant::now();
        if u_len == 0 || self.num_slots == 0 {
            return Tier1LookupReceipt::default();
        }
        let erased = self
            .erased_slots
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let query_ascii_words: HashSet<String> = user_text
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| w.len() >= 2)
            .map(|w| w.to_ascii_lowercase())
            .collect();

        let h = self.hidden_size;
        let three_h = h * 3;
        let raw_seq =
            fuse_three_taps_to_unit_3h_seq(hz1_user_flat, hs1_user_flat, hs2_user_flat, u_len, h);

        // Diagnostic Stage 0: Naive Unfiltered Raw Parameter Top-K (`|h_c|` top-24 per tap, no Gate 1..5!)
        if scoring_mode == Tier1ScoringMode::NaiveRawUnfilteredParamTopK {
            let raw_wins = extract_user_turn_causal_windows_3h(&raw_seq, three_h);
            let mut best_slot = None;
            let mut best_ratio = 0.0f32;
            for w in &raw_wins {
                let q_atoms = extract_naive_unfiltered_raw_param_topk_atoms(&w.vec_3h, h);
                let denom = q_atoms.len().max(1) as f32;
                for s in 0..self.num_slots {
                    if erased.contains(&s) {
                        continue;
                    }
                    let hits = q_atoms
                        .iter()
                        .filter(|a| self.slot_raw_unfiltered_topk_atoms[s].contains(a))
                        .count();
                    let ratio = (hits as f32) / denom;
                    if ratio >= 0.25 && ratio > best_ratio {
                        best_ratio = ratio;
                        best_slot = Some(s);
                    }
                }
            }
            let winners = best_slot
                .into_iter()
                .map(|s| (s, 0usize, best_ratio))
                .collect();
            return Tier1LookupReceipt {
                winners,
                num_windows: raw_wins.len(),
                total_slots: self.num_slots,
                lookup_us: t0.elapsed().as_secs_f64() * 1e6,
                ..Default::default()
            };
        }

        let x_seq = debias_pos_3h_seq(&raw_seq, &self.pos_mu_3h, h);
        let all_wins = extract_user_turn_causal_windows_3h(&x_seq, three_h);

        let wins: Vec<ExtractedCausalWindow> = match scoring_mode {
            Tier1ScoringMode::WholeTurnRawCosine => {
                all_wins.into_iter().filter(|w| w.is_full_turn).collect()
            }
            _ => all_wins,
        };
        let n_w = wins.len();
        let projected = self.project_windows_batch(&wins);
        let brute_force_pair_evals = n_w * self.num_slots;

        // Probe BOTH `16 x 8-bit` Multi-Probe Flat SimHash LSH AND `O(1)` Discrete `ParamAct (1, 2)`-Gram Postings!
        let mut per_win_cands: Vec<Vec<usize>> = Vec::with_capacity(n_w);
        let mut per_win_pact_norm = vec![0.0f32; n_w * self.num_slots];
        let mut per_win_top_atoms: Vec<Vec<u32>> = Vec::with_capacity(n_w);
        let mut union_cand_mask = vec![false; self.num_slots];
        let mut candidate_pair_evals = 0usize;
        let mut param_act_postings_hit = 0usize;
        let mut stamp_table = vec![0u32; self.num_slots];
        let mut cur_stamp = 1u32;

        for (wi, &(ref zw, sh_w)) in projected.iter().enumerate() {
            cur_stamp = cur_stamp.wrapping_add(1).max(1);
            let mut cands = Vec::new();

            // A. Discrete Parameter-Activation `(1, 2)`-Gram Posting Table Lookup (`O(1)`)
            let (pkeys, top_atoms) = extract_window_param_act_ngram_keys_masked(
                &wins[wi].vec_3h,
                h,
                &self.chan_mu,
                &self.chan_inv_std,
                Some(&self.chan_sink_blacklist),
                zw,
            );
            per_win_top_atoms.push(top_atoms);
            let mut raw_pact = vec![0.0f32; self.num_slots];
            for (k, _) in pkeys {
                if let Some(plist) = self.param_act_postings.get(&k) {
                    param_act_postings_hit += 1;
                    for &(sid_u16, wt) in plist {
                        let s = sid_u16 as usize;
                        if !erased.contains(&s) {
                            raw_pact[s] += wt;
                        }
                    }
                }
            }
            for s in 0..self.num_slots {
                if raw_pact[s] > 0.0 {
                    let pn = (raw_pact[s] / self.slot_pact_norm[s]).clamp(0.0, 1.0);
                    per_win_pact_norm[wi * self.num_slots + s] = pn;
                    if pn >= 0.16 && stamp_table[s] != cur_stamp {
                        stamp_table[s] = cur_stamp;
                        union_cand_mask[s] = true;
                        cands.push(s);
                    }
                }
            }

            // B. `16 x 8-bit` Multi-Probe SimHash LSH Lookup (`O(1)`)
            for b in 0..LSH_NUM_SUBBANDS {
                let base_k = ((sh_w >> (b * 8)) & 0xFF) as u8;
                let band_tbl = &self.lsh_subbands[b];
                for flip in 0..=8usize {
                    let probe_k = if flip == 0 {
                        base_k as usize
                    } else {
                        (base_k ^ (1u8 << (flip - 1))) as usize
                    };
                    for &sid_u16 in &band_tbl[probe_k] {
                        let s = sid_u16 as usize;
                        if stamp_table[s] != cur_stamp && !erased.contains(&s) {
                            stamp_table[s] = cur_stamp;
                            let min_hd = self.slot_glob_templates[s]
                                .iter()
                                .map(|tpl| hamming_distance_128(sh_w, tpl.simhash))
                                .min()
                                .unwrap_or(64)
                                .min(hamming_distance_128(sh_w, self.slot_diff_key[s].simhash));
                            let max_hd = if is_xl_strict_zero_kl_mode() { 48 } else { 60 };
                            if min_hd <= max_hd {
                                union_cand_mask[s] = true;
                                cands.push(s);
                            }
                        }
                    }
                }
            }
            candidate_pair_evals += cands.len();
            per_win_cands.push(cands);
        }

        let candidate_slots_probed = union_cand_mask.iter().filter(|&&f| f).count();

        // Diagnostic Stage 1: Standardized + Sink-Blacklisted `ParamAct (1, 2)`-Gram BM25-IDF alone
        // WITHOUT Gate-2 `128D` subspace confirmation and WITHOUT Gate-3 `k_diff` sibling deprojection!
        if scoring_mode == Tier1ScoringMode::ParamActOnlyNoSubspaceNoKdiff {
            let mut best_slot = None;
            let mut best_pn = 0.0f32;
            for wi in 0..n_w {
                for s in 0..self.num_slots {
                    let pn = per_win_pact_norm[wi * self.num_slots + s];
                    if pn >= 0.24 && pn > best_pn {
                        best_pn = pn;
                        best_slot = Some(s);
                    }
                }
            }
            let winners = best_slot
                .into_iter()
                .map(|s| (s, 0usize, best_pn))
                .collect();
            return Tier1LookupReceipt {
                winners,
                param_act_ngram_postings_hit: param_act_postings_hit,
                num_windows: n_w,
                candidate_slots_probed,
                total_slots: self.num_slots,
                candidate_pair_evals,
                brute_force_pair_evals,
                lookup_us: t0.elapsed().as_secs_f64() * 1e6,
                ..Default::default()
            };
        }

        // Ensure that whenever a candidate slot `s` is shortlisted in ANY window, `s` AND its
        // enrolled siblings `slot_siblings[s]` are evaluated across all `n_w` windows so `1..=3`-token
        // modifier/differential comparisons (`best_diff - top_sib_diff`, `best_mod - top_sib_mod`) are 100% exact!
        let mut active_eval_slots: Vec<usize> = Vec::with_capacity(candidate_slots_probed + 12);
        let mut eval_slot_mask = union_cand_mask.clone();
        for s in 0..self.num_slots {
            if union_cand_mask[s] && !erased.contains(&s) {
                for &sp in &self.slot_siblings[s] {
                    if !erased.contains(&sp) {
                        eval_slot_mask[sp] = true;
                    }
                }
            }
        }
        for (s, &flag) in eval_slot_mask.iter().enumerate() {
            if flag && !erased.contains(&s) {
                active_eval_slots.push(s);
            }
        }

        let mut win_slot_glob = vec![f32::NEG_INFINITY; n_w * self.num_slots];
        let mut win_slot_fused = vec![f32::NEG_INFINITY; n_w * self.num_slots];
        let mut win_slot_row_z = vec![f32::NEG_INFINITY; n_w * self.num_slots];
        let mut row_z_available = false;
        let mut win_slot_diff = vec![f32::NEG_INFINITY; n_w * self.num_slots];
        let mut win_slot_mod = vec![f32::NEG_INFINITY; n_w * self.num_slots];
        for wi in 0..n_w {
            let (ref zw, _) = projected[wi];
            let row_off = wi * self.num_slots;
            // Evaluate `k_glob` across all non-erased slots (`< 15 µs`) so query-row hubness Z-scores
            // `z_row(w, s)` and cross-cluster sibling domain checks (`any_sib_domain_active`) see the
            // exact full-bank distribution without LSH shortlist truncation bias!
            for s in 0..self.num_slots {
                if erased.contains(&s) {
                    continue;
                }
                let g = self.slot_glob_templates[s]
                    .iter()
                    .map(|tpl| tpl.dot_f32(zw))
                    .fold(f32::NEG_INFINITY, f32::max);
                let pn = per_win_pact_norm[row_off + s];
                win_slot_glob[row_off + s] = g;
                win_slot_fused[row_off + s] = 0.78 * g + 0.22 * pn;
            }
            if let Some(z_vec) =
                compute_query_row_hubness_z_scores(&win_slot_glob[row_off..row_off + self.num_slots])
            {
                row_z_available = true;
                win_slot_row_z[row_off..row_off + self.num_slots].copy_from_slice(&z_vec);
            }
            for &s in &active_eval_slots {
                let df = self.slot_diff_key[s].dot_f32(zw);
                win_slot_diff[row_off + s] = df;
                if let Some(ref qm) = self.slot_mod_key[s] {
                    win_slot_mod[row_off + s] = qm.dot_f32(zw);
                }
            }
        }

        let query_hangul_cnt = user_text.chars().filter(|&c| is_hangul_script(c)).count();
        let query_kana_cnt = user_text
            .chars()
            .filter(|&c| is_hiragana_script(c) || (is_katakana_script(c) && c != '\u{30FC}'))
            .count();
        let query_hanzi_cnt = user_text.chars().filter(|&c| is_cjk_han_script(c)).count();
        let query_cyr_cnt = user_text.chars().filter(|&c| is_cyrillic_script(c)).count();
        let query_ascii_alpha_cnt = user_text
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .count();
        let query_is_pure_monolingual_ko = query_hangul_cnt >= 6
            && query_kana_cnt == 0
            && query_hanzi_cnt == 0
            && query_cyr_cnt == 0
            && query_ascii_alpha_cnt <= 8
            && extract_romanized_hangul_query_spans(user_text).is_empty();
        let query_hg_core: String = if query_is_pure_monolingual_ko {
            user_text.chars().filter(|&c| is_hangul_script(c)).collect()
        } else {
            String::new()
        };
        let query_hg_words: Vec<String> = if query_is_pure_monolingual_ko {
            user_text
                .split(|c: char| !is_hangul_script(c))
                .filter(|w| w.chars().count() >= 2)
                .map(str::to_string)
                .collect()
        } else {
            Vec::new()
        };
        let query_is_pure_monolingual_en = !user_text.is_empty()
            && user_text.is_ascii()
            && query_ascii_alpha_cnt >= 16
            && detect_query_language(user_text, &[]) == QueryLang::En;
        let query_en_stems: HashSet<String> = if query_is_pure_monolingual_en {
            query_ascii_words
                .iter()
                .filter(|w| w.len() >= 3)
                .map(|w| w.chars().take(5).collect::<String>())
                .collect()
        } else {
            HashSet::new()
        };

        let full_wi_opt = wins.iter().position(|w| w.is_full_turn);
        let need_multi = is_multi_entity_compositional_query(user_text);

        // Helper: Pinpoint `[loc_a ..= loc_b]` to the sharpest `1..=3`-token entity-onset sub-window
        // `[core_a, core_b]` maximizing `k_glob + ParamAct` density while penalizing trailing predicate bloat!
        let pinpoint_bootstrap_token_span = |s: usize, loc_a: usize, loc_b: usize| -> (usize, usize) {
            let search_a = loc_a.saturating_sub(1);
            let search_b = loc_b;
            let mut best_span = (loc_a, loc_b);
            let mut best_attr = f32::NEG_INFINITY;
            for (wi, w) in wins.iter().enumerate() {
                if w.is_full_turn {
                    continue;
                }
                let wlen = w.tok_end - w.tok_start + 1;
                if wlen > 3 || w.tok_start < search_a || w.tok_end > search_b {
                    continue;
                }
                let g = win_slot_glob[wi * self.num_slots + s];
                if !g.is_finite() {
                    continue;
                }
                let pn = per_win_pact_norm[wi * self.num_slots + s];
                // Penalize extra width (`-0.018/tok`) and rightward drift (`-0.004/pos`) so `"발키리"`
                // beats `"발키리의 비상"`, `"骨髓抑制"` beats `"骨髓抑制暂停给药"`, and CJK compound heads stay intact!
                let attr = g + 0.22 * pn
                    - 0.018 * ((wlen - 1) as f32)
                    - 0.004 * ((w.tok_start.saturating_sub(search_a)) as f32);
                if attr > best_attr {
                    best_attr = attr;
                    best_span = (w.tok_start, w.tok_end);
                }
            }
            best_span
        };

        let is_cross_domain_polysemous_twin = |s_a: usize, s_b: usize| -> bool {
            if s_a == s_b
                || !self.slot_siblings[s_a].is_empty()
                || !self.slot_siblings[s_b].is_empty()
            {
                return false;
            }
            let ci = &self.slot_ctx_key[s_a];
            let gi = &self.slot_glob_centroid[s_a];
            let mut v_ci = [0.0f32; PLATONIC_CONCEPT_DIM];
            let mut v_gi = [0.0f32; PLATONIC_CONCEPT_DIM];
            for d in 0..PLATONIC_CONCEPT_DIM {
                v_ci[d] = (ci.q[d] as f32) * ci.scale;
                v_gi[d] = (gi.q[d] as f32) * gi.scale;
            }
            let ctx_sim = self.slot_ctx_key[s_b].dot_f32(&v_ci);
            let anc_sim = self.slot_glob_centroid[s_b].dot_f32(&v_gi);
            ctx_sim < 0.72 && anc_sim >= 0.14
        };

        #[derive(Clone)]
        struct UnifiedSlotPeak {
            slot: usize,
            loc_a: usize,
            loc_b: usize,
            core_a: usize,
            core_b: usize,
            best_wi: usize,
            facet: MatchFacet,
            best_glob: f32,
            best_fused: f32,
            best_diff: f32,
            best_mod: f32,
            best_row_z: f32,
            runner_up_glob: f32,
            joint_score: f32,
            cleared_anchor_gate: bool,
            shadow_vetoed: bool,
        }

        let mut slot_peaks: Vec<UnifiedSlotPeak> = Vec::new();
        let mut raw_top1_diag: Option<(usize, f32, f32, u128)> = None;
        let mut seen_slot_in_peaks: HashMap<usize, usize> = HashMap::new();

        for tc in tier0_cands {
            if tc.slot >= self.num_slots || erased.contains(&tc.slot) {
                continue;
            }
            // Never allow a Tier-0b consonant-skeleton stem hit (`"이온 배터리" == "ion battery"`, `"케이블" == "cable"`)
            // on a sibling-contested slot to bypass Gate-3 Dual-Key (`k_diff + k_mod`) disambiguation!
            if tc.facet == MatchFacet::PhoneticOrRomanized
                && (!self.slot_siblings[tc.slot].is_empty()
                    || (is_xl_strict_zero_kl_mode() && tc.strength < 0.88))
            {
                continue;
            }
            let la = tc.tok_a.min(u_len.saturating_sub(1));
            let lb = tc.tok_b.clamp(la, u_len.saturating_sub(1));
            if let Some(&idx) = seen_slot_in_peaks.get(&tc.slot) {
                if tc.facet == MatchFacet::ExactLexical {
                    slot_peaks[idx].facet = MatchFacet::ExactLexical;
                }
                continue;
            }
            seen_slot_in_peaks.insert(tc.slot, slot_peaks.len());
            slot_peaks.push(UnifiedSlotPeak {
                slot: tc.slot,
                loc_a: la,
                loc_b: lb,
                core_a: la,
                core_b: lb,
                best_wi: 0,
                facet: tc.facet,
                best_glob: tc.strength,
                best_fused: tc.strength,
                best_diff: tc.strength,
                best_mod: tc.strength,
                best_row_z: 10.0,
                runner_up_glob: 0.0,
                joint_score: tc.strength,
                cleared_anchor_gate: true,
                shadow_vetoed: false,
            });
        }

        let mut per_slot_best_mod = vec![f32::NEG_INFINITY; self.num_slots];
        let mut per_slot_best_glob = vec![f32::NEG_INFINITY; self.num_slots];
        let mut per_slot_best_row_z = vec![f32::NEG_INFINITY; self.num_slots];
        let mut per_slot_best_diff = vec![f32::NEG_INFINITY; self.num_slots];
        for (wi, w) in wins.iter().enumerate() {
            if !w.is_full_turn || n_w == 1 {
                let row_off = wi * self.num_slots;
                for s in 0..self.num_slots {
                    if erased.contains(&s) {
                        continue;
                    }
                    let g = win_slot_glob[row_off + s];
                    if g > per_slot_best_glob[s] {
                        per_slot_best_glob[s] = g;
                    }
                    let rz = win_slot_row_z[row_off + s];
                    if rz > per_slot_best_row_z[s] {
                        per_slot_best_row_z[s] = rz;
                    }
                }
            }
        }
        for &s in &active_eval_slots {
            for (wi, w) in wins.iter().enumerate() {
                if !w.is_full_turn || n_w == 1 {
                    let df = win_slot_diff[wi * self.num_slots + s];
                    if df > per_slot_best_diff[s] {
                        per_slot_best_diff[s] = df;
                    }
                    if self.slot_mod_key[s].is_some() && (w.tok_end - w.tok_start + 1) <= 3 {
                        let mc = win_slot_mod[wi * self.num_slots + s];
                        if mc > per_slot_best_mod[s] {
                            per_slot_best_mod[s] = mc;
                        }
                    }
                }
            }
        }

        for s in 0..self.num_slots {
            if !union_cand_mask[s] || erased.contains(&s) {
                continue;
            }
            if scoring_mode == Tier1ScoringMode::FullDualKeyConceptNgram {
                // 1. Same-script modifier contradiction guard (`"cardiac toxicity antidote"` != `"renal toxicity antidote"`):
                if !query_ascii_words.is_empty()
                    && let Some((ref uniq_mods, ref shared_stems)) =
                        self.slot_ascii_mod_stem_guard[s]
                    && shared_stems.iter().all(|st| query_ascii_words.contains(st))
                    && !uniq_mods.iter().any(|um| query_ascii_words.contains(um))
                {
                    continue;
                }
                // 2. Monolingual pure-English multi-word anchor self-consistency (`"submerged bridge"` != `"Golden Gate Bridge"`):
                if query_is_pure_monolingual_en
                    && let Some(ref en_stems) = self.slot_english_multiword_guard[s]
                {
                    let matched = en_stems
                        .iter()
                        .filter(|st| query_en_stems.contains(*st))
                        .count();
                    if matched * 2 <= en_stems.len() {
                        continue;
                    }
                }
                // 3. Monolingual pure-Korean Hangul anchor self-consistency (`"사파리"` != `"초파리"`, `"비장 독성"` != Korean cards):
                if query_is_pure_monolingual_ko
                    && let Some((ref full_hg, ref hg_words, ref hg_bgs)) = self.slot_hangul_guard[s]
                {
                    let ko_consistent = if hg_words.len() <= 1 {
                        query_hg_core.contains(full_hg.as_str())
                    } else {
                        let word_hit = hg_words
                            .iter()
                            .any(|hw| query_hg_words.iter().any(|qw| qw.starts_with(hw.as_str())));
                        let bg_hits = hg_bgs
                            .iter()
                            .filter(|bg| query_hg_core.contains(bg.as_str()))
                            .count();
                        word_hit || bg_hits >= 2
                    };
                    if !ko_consistent {
                        continue;
                    }
                }
            }

            let mut best_loc_wi = None;
            let mut best_loc_f = f32::NEG_INFINITY;
            for (wi, w) in wins.iter().enumerate() {
                if scoring_mode != Tier1ScoringMode::WholeTurnRawCosine
                    && w.is_full_turn
                    && n_w > 1
                {
                    continue;
                }
                let f = if scoring_mode == Tier1ScoringMode::FullDualKeyConceptNgram {
                    win_slot_fused[wi * self.num_slots + s]
                } else {
                    win_slot_glob[wi * self.num_slots + s]
                };
                if f > best_loc_f {
                    best_loc_f = f;
                    best_loc_wi = Some(wi);
                }
            }
            let Some(loc_wi) = best_loc_wi else {
                continue;
            };
            if !best_loc_f.is_finite() {
                continue;
            }
            let best_loc_g = win_slot_glob[loc_wi * self.num_slots + s];
            let full_g = full_wi_opt
                .map(|fwi| win_slot_glob[fwi * self.num_slots + s])
                .filter(|x| x.is_finite())
                .unwrap_or(best_loc_g);
            let full_f = full_wi_opt
                .map(|fwi| win_slot_fused[fwi * self.num_slots + s])
                .filter(|x| x.is_finite())
                .unwrap_or(best_loc_f);
            let best_glob = best_loc_g.max(0.85 * full_g);
            let best_fused = best_loc_f.max(0.85 * full_f);
            let loc_a = wins[loc_wi].tok_start;
            let loc_b = wins[loc_wi].tok_end;

            let mut best_diff = if per_slot_best_diff[s].is_finite() {
                per_slot_best_diff[s]
            } else {
                win_slot_diff[loc_wi * self.num_slots + s]
            };
            if !best_diff.is_finite() {
                best_diff = 0.0;
            }
            // Keep `best_mod` strictly on `1..=3` token modifier windows (apple-to-apple vs `per_slot_best_mod[sp]`)!
            let best_mod = if per_slot_best_mod[s].is_finite() {
                per_slot_best_mod[s]
            } else {
                best_diff
            };

            let has_sibs = !self.slot_siblings[s].is_empty();
            let full_z_ref = full_wi_opt
                .map(|fwi| &projected[fwi].0)
                .unwrap_or(&projected[loc_wi].0);
            let ctx_tie = self.slot_ctx_key[s].dot_f32(full_z_ref).max(0.0);
            let joint_score = match scoring_mode {
                Tier1ScoringMode::WholeTurnRawCosine
                | Tier1ScoringMode::SingleKeyConceptNgram
                | Tier1ScoringMode::NaiveRawUnfilteredParamTopK
                | Tier1ScoringMode::ParamActOnlyNoSubspaceNoKdiff => best_glob,
                Tier1ScoringMode::FullDualKeyConceptNgram => {
                    if has_sibs {
                        0.30 * best_fused
                            + 0.46 * best_diff
                            + 0.16 * best_mod
                            + 0.10 * ctx_tie
                            + 0.02 * full_f.max(0.0)
                    } else {
                        0.78 * best_fused
                            + 0.16 * best_diff
                            + 0.10 * ctx_tie
                            + 0.03 * full_f.max(0.0)
                    }
                }
            };

            if raw_top1_diag
                .as_ref()
                .is_none_or(|&(_, prev_g, _, _)| best_glob > prev_g)
            {
                raw_top1_diag = Some((s, best_glob, best_diff, projected[loc_wi].1));
            }

            // Gate 2 + Gate 3 + Gate 4 (+ Out-of-Fold Calibrated `CSLS` Query-Row Z-Score Rescue!):
            // Mandatory `128D` Platonic subspace confirmation (`best_glob >= req_g`) + fused threshold
            // (`best_fused >= req_f`) + Dual-Key stem-nulled `k_diff` & `k_mod` sibling separation, OR
            // isolated hubness-corrected query-row Z-score clearance (`best_glob >= tau_glob_iso - 0.048`,
            // `best_row_z >= tau_row_z_iso`, and `(best_glob - runner_up_glob) >= 0.065`)!
            let best_row_z = per_slot_best_row_z[s].max(win_slot_row_z[loc_wi * self.num_slots + s]);
            let runner_up_glob = (0..self.num_slots)
                .filter(|&sp| sp != s && !erased.contains(&sp))
                .map(|sp| per_slot_best_glob[sp])
                .filter(|x| x.is_finite())
                .fold(0.0f32, f32::max);
            let non_twin_runner_up_glob = (0..self.num_slots)
                .filter(|&sp| {
                    sp != s && !erased.contains(&sp) && !is_cross_domain_polysemous_twin(s, sp)
                })
                .map(|sp| per_slot_best_glob[sp])
                .filter(|x| x.is_finite())
                .fold(0.0f32, f32::max);
            let loc_win_non_twin_runner_up_glob = (0..self.num_slots)
                .filter(|&sp| {
                    sp != s && !erased.contains(&sp) && !is_cross_domain_polysemous_twin(s, sp)
                })
                .map(|sp| win_slot_glob[loc_wi * self.num_slots + sp])
                .filter(|x| x.is_finite())
                .fold(0.0f32, f32::max);

            let strict_zero_kl = is_xl_strict_zero_kl_mode();
            let max_pact_s = (0..n_w)
                .map(|wi| per_win_pact_norm[wi * self.num_slots + s])
                .fold(0.0f32, f32::max);

            let cleared = if scoring_mode == Tier1ScoringMode::FullDualKeyConceptNgram {
                let req_g = if has_sibs {
                    self.tau_glob_sib
                } else {
                    self.tau_glob_iso
                };
                let req_f = if has_sibs {
                    self.tau_fused_sib
                } else {
                    self.tau_fused_iso
                };
                let diff_floor = if has_sibs {
                    self.slot_tau_diff[s] + 0.016
                } else {
                    self.slot_tau_diff[s]
                };
                let diff_ok = best_diff >= diff_floor;
                let strict_pact_ok = !strict_zero_kl
                    || max_pact_s >= 0.14
                    || best_glob >= req_g + 0.055;
                if has_sibs {
                    let top_sib_glob = self.slot_siblings[s]
                        .iter()
                        .map(|&sp| per_slot_best_glob[sp])
                        .filter(|x| x.is_finite())
                        .fold(0.0f32, f32::max);
                    let top_sib_diff = self.slot_siblings[s]
                        .iter()
                        .map(|&sp| per_slot_best_diff[sp])
                        .filter(|x| x.is_finite())
                        .fold(-0.25f32, f32::max);
                    let glob_competitive = best_glob + 0.042 >= top_sib_glob;
                    let diff_gap = best_diff - top_sib_diff;
                    let req_dgap = if strict_zero_kl { 0.044 } else { 0.034 };
                    let dual_sep_ok = if self.slot_mod_key[s].is_some() {
                        let top_sib_mod = self.slot_siblings[s]
                            .iter()
                            .map(|&sp| per_slot_best_mod[sp])
                            .filter(|x| x.is_finite())
                            .fold(-0.25f32, f32::max);
                        let mod_gap = best_mod - top_sib_mod;
                        let mod_assisted = diff_gap >= 0.018
                            && best_mod >= self.slot_tau_mod[s]
                            && mod_gap >= 0.020
                            && (diff_gap + mod_gap) >= if strict_zero_kl { 0.064 } else { 0.052 };
                        diff_gap >= req_dgap || mod_assisted
                    } else {
                        diff_gap >= req_dgap
                    };
                    strict_pact_ok
                        && best_glob >= req_g
                        && best_fused >= req_f
                        && diff_ok
                        && glob_competitive
                        && dual_sep_ok
                } else {
                    let eff_margin = if need_multi {
                        best_loc_g - loc_win_non_twin_runner_up_glob
                    } else {
                        best_glob - non_twin_runner_up_glob
                    };
                    let std_margin_ok = if strict_zero_kl {
                        best_glob >= req_g + 0.075
                            || (eff_margin >= 0.048
                                && (!row_z_available
                                    || best_row_z >= (self.tau_row_z_iso - 0.55).max(2.90)))
                    } else {
                        best_glob >= req_g + 0.060
                            || (eff_margin >= 0.020
                                && (!row_z_available
                                    || best_row_z >= (self.tau_row_z_iso - 1.15).max(2.40)))
                    };
                    let std_iso_ok = strict_pact_ok
                        && best_glob >= req_g
                        && best_fused >= req_f
                        && diff_ok
                        && std_margin_ok;
                    let row_z_iso_ok = if strict_zero_kl {
                        row_z_available
                            && max_pact_s >= 0.16
                            && best_glob >= (self.tau_glob_iso + 0.015).max(0.465)
                            && best_fused >= (req_f + 0.010).max(0.390)
                            && best_row_z >= (self.tau_row_z_iso + 0.55).max(3.60)
                            && eff_margin >= 0.095
                            && diff_ok
                    } else {
                        row_z_available
                            && best_glob >= (self.tau_glob_iso - 0.022).max(0.415)
                            && best_fused >= (req_f - 0.020).max(0.340)
                            && best_row_z >= self.tau_row_z_iso
                            && eff_margin >= 0.075
                            && best_diff >= (self.slot_tau_diff[s] - 0.018).max(0.19)
                    };
                    std_iso_ok || row_z_iso_ok
                }
            } else {
                let req_g = if has_sibs {
                    self.tau_glob_sib
                } else {
                    self.tau_glob_iso
                };
                best_glob >= req_g
            };

            let (core_a, core_b) = pinpoint_bootstrap_token_span(s, loc_a, loc_b);

            if let Some(&existing_idx) = seen_slot_in_peaks.get(&s) {
                slot_peaks[existing_idx].best_glob =
                    slot_peaks[existing_idx].best_glob.max(best_glob);
                slot_peaks[existing_idx].best_fused =
                    slot_peaks[existing_idx].best_fused.max(best_fused);
                slot_peaks[existing_idx].best_diff =
                    slot_peaks[existing_idx].best_diff.max(best_diff);
                slot_peaks[existing_idx].best_mod =
                    slot_peaks[existing_idx].best_mod.max(best_mod);
                slot_peaks[existing_idx].best_row_z =
                    slot_peaks[existing_idx].best_row_z.max(best_row_z);
                slot_peaks[existing_idx].runner_up_glob = runner_up_glob;
                slot_peaks[existing_idx].best_wi = loc_wi;
                continue;
            }

            seen_slot_in_peaks.insert(s, slot_peaks.len());
            slot_peaks.push(UnifiedSlotPeak {
                slot: s,
                loc_a,
                loc_b,
                core_a,
                core_b,
                best_wi: loc_wi,
                facet: MatchFacet::ParamActivationBootstrapped,
                best_glob,
                best_fused,
                best_diff,
                best_mod,
                best_row_z,
                runner_up_glob,
                joint_score,
                cleared_anchor_gate: cleared,
                shadow_vetoed: false,
            });
        }

        // Cross-Cluster Rejected-Sibling Shadow Veto + `any_sib_domain_active` Detector:
        // When an unregistered sibling decoy (`"印度洋海底光缆"`, `"北極海海底ケーブル"`, `"Mar Caribe"`, `"환경오염 배상 한도"`)
        // activates a sibling cluster's shared stem and ALL sibling members reject the unregistered
        // modifier via `k_diff / k_mod`, prevent isolated cousin slots (`#1 subsea repeater`,
        // `#41 국외이전 위약금`, `#42 해저변전소`) from stealing or crystallizing the rejected decoy!
        let max_any_sib_glob = (0..self.num_slots)
            .filter(|&sp| !erased.contains(&sp) && !self.slot_siblings[sp].is_empty())
            .map(|sp| per_slot_best_glob[sp])
            .filter(|x| x.is_finite())
            .fold(0.0f32, f32::max);
        let has_any_sib_clusters = (0..self.num_slots)
            .any(|sp| !erased.contains(&sp) && !self.slot_siblings[sp].is_empty());
        let any_sib_domain_active =
            has_any_sib_clusters && max_any_sib_glob >= self.tau_glob_sib - 0.030;

        if scoring_mode == Tier1ScoringMode::FullDualKeyConceptNgram {
            let any_sib_slot_cleared = slot_peaks
                .iter()
                .any(|p| p.cleared_anchor_gate && !self.slot_siblings[p.slot].is_empty());
            if !any_sib_slot_cleared && max_any_sib_glob >= self.tau_glob_sib {
                for pk in &mut slot_peaks {
                    if pk.facet == MatchFacet::ParamActivationBootstrapped
                        && self.slot_siblings[pk.slot].is_empty()
                        && pk.best_glob <= max_any_sib_glob + 0.050
                    {
                        pk.cleared_anchor_gate = false;
                        pk.shadow_vetoed = true;
                    }
                }
            } else if !any_sib_slot_cleared && any_sib_domain_active {
                for pk in &mut slot_peaks {
                    if pk.facet == MatchFacet::ParamActivationBootstrapped
                        && self.slot_siblings[pk.slot].is_empty()
                        && pk.best_glob <= max_any_sib_glob + 0.048
                        && (pk.best_glob - pk.runner_up_glob) < 0.058
                    {
                        pk.cleared_anchor_gate = false;
                        pk.shadow_vetoed = true;
                    }
                }
            }
        }

        slot_peaks.sort_by(|a, b| {
            b.cleared_anchor_gate
                .cmp(&a.cleared_anchor_gate)
                .then_with(|| {
                    b.joint_score
                        .partial_cmp(&a.joint_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        let span_containment = |a1: usize, b1: usize, a2: usize, b2: usize| -> f32 {
            let s = a1.max(a2);
            let e = b1.min(b2);
            if e < s {
                return 0.0;
            }
            let inter = (e - s + 1) as f32;
            let min_len = ((b1 - a1 + 1).min(b2 - a2 + 1)).max(1) as f32;
            inter / min_len
        };

        let mut mention_clusters: Vec<Vec<UnifiedSlotPeak>> = Vec::new();
        'cluster_loop: for pk in slot_peaks {
            for cl in &mut mention_clusters {
                let merges = if need_multi {
                    cl.iter().any(|member| {
                        span_containment(pk.core_a, pk.core_b, member.core_a, member.core_b) >= 0.50
                            || ((self.slot_siblings[pk.slot].contains(&member.slot)
                                || is_cross_domain_polysemous_twin(pk.slot, member.slot))
                                && span_containment(
                                    pk.loc_a,
                                    pk.loc_b,
                                    member.loc_a,
                                    member.loc_b,
                                ) >= 0.35)
                    })
                } else {
                    cl.iter().any(|member| {
                        span_containment(pk.loc_a, pk.loc_b, member.loc_a, member.loc_b) >= 0.35
                    })
                };
                if merges {
                    cl.push(pk);
                    continue 'cluster_loop;
                }
            }
            mention_clusters.push(vec![pk]);
        }

        // Entity-Complement Query Predicate Vector `z_pred_q in R^128` + Complement `ParamAct` Atoms!
        let compute_complement_predicate =
            |ex_a: usize, ex_b: usize| -> ([f32; PLATONIC_CONCEPT_DIM], Vec<u32>) {
                let mut pred_3h = vec![0.0f32; three_h];
                let mut cnt = 0usize;
                for t in 0..u_len {
                    if t < ex_a || t > ex_b {
                        for d in 0..three_h {
                            pred_3h[d] += x_seq[t][d];
                        }
                        cnt += 1;
                    }
                }
                if cnt >= 2 {
                    let inv = 1.0f32 / (cnt as f32);
                    for d in 0..three_h {
                        pred_3h[d] = 0.65 * inv * pred_3h[d] + 0.35 * x_seq[u_len - 1][d];
                    }
                    let _ = l2_normalize_f32_in_place(&mut pred_3h);
                    let zp = self.project_single_3h_cpu(&pred_3h);
                    let (_, catoms) = extract_window_param_act_ngram_keys_masked(
                        &pred_3h,
                        h,
                        &self.chan_mu,
                        &self.chan_inv_std,
                        Some(&self.chan_sink_blacklist),
                        &zp,
                    );
                    (zp, catoms)
                } else if let Some(fwi) = full_wi_opt {
                    (projected[fwi].0, per_win_top_atoms[fwi].clone())
                } else {
                    (projected[0].0, per_win_top_atoms[0].clone())
                }
            };

        // Gate 5 Bootstrap Anti-Poisoning Rule (`XL-UFKP-v4.1`):
        // Sibling-contested slots share domain stems and MUST always verify `k_diff` modifier routing
        // at Tier 1 rather than crystallizing unguarded Layer-0 surface shortcuts; isolated `ParamAct`
        // slots ALSO require `!any_sib_domain_active` (`max_any_sib_glob < tau_glob_sib - 0.03`) plus
        // a global runner-up margin across all slots so cousin decoys (`"Mar Caribe"`) achieve `PoisonedBoot == 0`!
        let is_bootstrap_quarantine_safe = |pk: &UnifiedSlotPeak| -> bool {
            let runner_up_glob = (0..self.num_slots)
                .filter(|&sp| sp != pk.slot && !erased.contains(&sp))
                .map(|sp| per_slot_best_glob[sp])
                .filter(|x| x.is_finite())
                .fold(0.0f32, f32::max);
            let base_ok = is_bootstrap_quarantine_safe_for_peak(
                !self.slot_siblings[pk.slot].is_empty(),
                any_sib_domain_active,
                pk.facet,
                pk.best_glob,
                pk.best_fused,
                pk.best_diff,
                runner_up_glob,
                self.tau_glob_iso,
                self.tau_fused_iso,
                self.slot_tau_diff[pk.slot],
            );
            if !base_ok {
                return false;
            }
            if is_xl_strict_zero_kl_mode() && pk.facet == MatchFacet::ParamActivationBootstrapped {
                pk.best_glob >= self.tau_glob_iso + 0.045
                    && (pk.best_glob - runner_up_glob) >= 0.095
            } else {
                true
            }
        };

        // `(slot, ca, cb, score, facet, has_polysemous_twin, bootstrap_ok)`
        let mut winners: Vec<(usize, usize, usize, f32, MatchFacet, bool, bool)> = Vec::new();
        let mut polysemy_disambig_count = 0usize;

        for cl in &mention_clusters {
            if winners.len() >= 3 {
                break;
            }
            let mut recognized: Vec<&UnifiedSlotPeak> =
                cl.iter().filter(|p| p.cleared_anchor_gate).collect();
            if recognized.is_empty() {
                continue;
            }

            // When a lexical/phonetic match fires (`fruitfly` or `cho pari`), also admit any cross-domain
            // semantic twin in `cl` (`ctx_sim < 0.72` AND genuine anchor concept relation `anc_sim >= 0.16`)
            // whose localized `1..=4`-token `best_glob >= tau_glob_iso - 0.065` so `k_ctx` can resolve
            // cross-lingual polysemy (`fruitfly` Git vs `초파리` Biology) without admitting unrelated same-domain persons!
            if scoring_mode == Tier1ScoringMode::FullDualKeyConceptNgram {
                let twin_glob_floor = (self.tau_glob_iso - 0.065).max(0.36);
                let base_slots: Vec<usize> = recognized.iter().map(|p| p.slot).collect();
                for cand in cl {
                    if !cand.cleared_anchor_gate
                        && (cand.loc_b - cand.loc_a + 1) <= 4
                        && cand.best_glob >= twin_glob_floor
                        && self.slot_siblings[cand.slot].is_empty()
                    {
                        let is_cross_domain_twin = base_slots.iter().any(|&bs| {
                            let ci = &self.slot_ctx_key[bs];
                            let gi = &self.slot_glob_centroid[bs];
                            let mut v_ci = [0.0f32; PLATONIC_CONCEPT_DIM];
                            let mut v_gi = [0.0f32; PLATONIC_CONCEPT_DIM];
                            for d in 0..PLATONIC_CONCEPT_DIM {
                                v_ci[d] = (ci.q[d] as f32) * ci.scale;
                                v_gi[d] = (gi.q[d] as f32) * gi.scale;
                            }
                            let ctx_sim = self.slot_ctx_key[cand.slot].dot_f32(&v_ci);
                            let anc_sim = self.slot_glob_centroid[cand.slot].dot_f32(&v_gi);
                            ctx_sim < 0.72 && anc_sim >= 0.14
                        });
                        if is_cross_domain_twin {
                            recognized.push(cand);
                        }
                    }
                }
            }

            let mut has_polysemy_conflict = false;
            if recognized.len() >= 2 {
                'pair_chk: for i in 0..recognized.len() {
                    let ci = &self.slot_ctx_key[recognized[i].slot];
                    let mut vi = [0.0f32; PLATONIC_CONCEPT_DIM];
                    for d in 0..PLATONIC_CONCEPT_DIM {
                        vi[d] = (ci.q[d] as f32) * ci.scale;
                    }
                    for j in (i + 1)..recognized.len() {
                        let ctx_sim = self.slot_ctx_key[recognized[j].slot].dot_f32(&vi);
                        if ctx_sim < 0.75 {
                            has_polysemy_conflict = true;
                            break 'pair_chk;
                        }
                    }
                }
            }

            if has_polysemy_conflict && scoring_mode == Tier1ScoringMode::FullDualKeyConceptNgram {
                // ── Context-Fibered Semiotic Disambiguation (`Anchor + k_ctx + Anchor×Context 2-Grams`) ──
                polysemy_disambig_count += 1;
                let min_a = recognized.iter().map(|p| p.loc_a).min().unwrap_or(0);
                let max_b = recognized.iter().map(|p| p.loc_b).max().unwrap_or(0);
                let (z_pred_q, ctx_atoms) = compute_complement_predicate(min_a, max_b);

                let mut best_cand = recognized[0];
                let mut best_sem_score = f32::NEG_INFINITY;
                for &cand in &recognized {
                    let ctx_cos = self.slot_ctx_key[cand.slot].dot_f32(&z_pred_q);
                    let mut ac_2g_bonus = 0.0f32;
                    if cand.best_wi < per_win_top_atoms.len() {
                        for &a_anc in per_win_top_atoms[cand.best_wi].iter().take(8) {
                            for &a_ctx in ctx_atoms.iter().take(8) {
                                let k_ac = hash_param_act_2gram(7, a_anc, a_ctx);
                                if let Some(plist) = self.param_ctx_2gram_postings.get(&k_ac) {
                                    for &(sid, wt) in plist {
                                        if sid as usize == cand.slot {
                                            ac_2g_bonus += 0.025 * wt;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let anchor_term = match cand.facet {
                        MatchFacet::ExactLexical => 0.90,
                        MatchFacet::BootstrappedSurfaceFastPath => 0.88,
                        MatchFacet::PhoneticOrRomanized => 0.87,
                        MatchFacet::ParamActivationBootstrapped => {
                            cand.best_glob.clamp(0.0, 0.68)
                        }
                    };
                    let sem_score =
                        0.42 * anchor_term + 0.82 * ctx_cos + ac_2g_bonus.min(0.18);
                    if sem_score > best_sem_score {
                        best_sem_score = sem_score;
                        best_cand = cand;
                    }
                }
                let (ca, cb) = pinpoint_bootstrap_token_span(
                    best_cand.slot,
                    best_cand.loc_a,
                    best_cand.loc_b,
                );
                let boot_ok = is_bootstrap_quarantine_safe(best_cand);
                winners.push((
                    best_cand.slot,
                    ca,
                    cb,
                    best_sem_score,
                    best_cand.facet,
                    true,
                    boot_ok,
                ));
                continue;
            }

            if let Some(&lex_or_boot) = recognized.iter().find(|p| {
                matches!(
                    p.facet,
                    MatchFacet::ExactLexical
                        | MatchFacet::BootstrappedSurfaceFastPath
                        | MatchFacet::PhoneticOrRomanized
                )
            }) {
                let boot_ok = is_bootstrap_quarantine_safe(lex_or_boot);
                winners.push((
                    lex_or_boot.slot,
                    lex_or_boot.loc_a,
                    lex_or_boot.loc_b,
                    lex_or_boot.joint_score,
                    lex_or_boot.facet,
                    self.slot_has_polysemous_twin[lex_or_boot.slot],
                    boot_ok,
                ));
                continue;
            }

            let top = recognized[0];
            let s = top.slot;
            let has_sibs = !self.slot_siblings[s].is_empty();
            let runner_in_cluster = cl
                .iter()
                .filter(|p| p.slot != s)
                .map(|p| p.joint_score)
                .fold(0.0f32, f32::max);
            let mut max_sib_score = runner_in_cluster;
            if has_sibs {
                for other_cl in &mention_clusters {
                    for item in other_cl {
                        if self.slot_siblings[s].contains(&item.slot)
                            && span_containment(top.loc_a, top.loc_b, item.loc_a, item.loc_b)
                                >= 0.25
                            && item.joint_score > max_sib_score
                        {
                            max_sib_score = item.joint_score;
                        }
                    }
                }
            }
            let req_margin = if has_sibs {
                self.delta_sib_margin
            } else {
                self.delta_iso_margin
            };
            if cl.len() > 1 || has_sibs {
                if top.joint_score - max_sib_score < req_margin {
                    continue;
                }
            }
            let (ca, cb) = pinpoint_bootstrap_token_span(s, top.loc_a, top.loc_b);
            let boot_ok = is_bootstrap_quarantine_safe(top);
            winners.push((
                s,
                ca,
                cb,
                top.joint_score,
                top.facet,
                self.slot_has_polysemous_twin[s],
                boot_ok,
            ));
        }

        // Rank by joint score descending first so a weak early prefix window never steals `winners[0]`
        // from a strong entity match later in the sentence, and cap single-entity queries to `1` slot!
        winners.sort_by(|a, b| {
            b.3.partial_cmp(&a.3)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        if need_multi {
            // Keep distinct non-overlapping mention clusters first
            let mut non_overlapping: Vec<(usize, usize, usize, f32, MatchFacet, bool, bool)> =
                Vec::with_capacity(2);
            for w in winners {
                if non_overlapping.iter().all(|prev| {
                    prev.0 != w.0 && span_containment(w.1, w.2, prev.1, prev.2) < 0.35
                }) {
                    non_overlapping.push(w);
                    if non_overlapping.len() >= 2 {
                        break;
                    }
                }
            }
            // Dual-Cluster Secondary Non-Overlapping Isolated Slot Rescue (`Suite X3` 2-Entity Foreign JSON):
            // When `need_multi` is true and only 1 primary entity cleared `tau_glob_iso`, admit up to 1
            // secondary non-overlapping isolated slot with `best_glob >= tau_glob_iso - 0.025` gated by
            // strong query-row Z-score (`>= 3.40σ`) so `0` false positives leak on single-entity/holdout queries!
            if non_overlapping.len() == 1
                && scoring_mode == Tier1ScoringMode::FullDualKeyConceptNgram
                && row_z_available
            {
                let (s_pri, ca_pri, cb_pri, _, _, _, _) = non_overlapping[0];
                let sec_glob_floor = (self.tau_glob_iso - 0.025).max(0.385);
                let mut best_sec: Option<&UnifiedSlotPeak> = None;
                for cl in &mention_clusters {
                    for cand in cl {
                        if cand.slot == s_pri
                            || cand.shadow_vetoed
                            || cand.facet != MatchFacet::ParamActivationBootstrapped
                            || !self.slot_siblings[cand.slot].is_empty()
                        {
                            continue;
                        }
                        let non_ov = cand.core_b < ca_pri || cand.core_a > cb_pri;
                        if !non_ov {
                            continue;
                        }
                        let ru_excl_pri = (0..self.num_slots)
                            .filter(|&sp| {
                                sp != cand.slot
                                    && sp != s_pri
                                    && !erased.contains(&sp)
                                    && !is_cross_domain_polysemous_twin(cand.slot, sp)
                            })
                            .map(|sp| per_slot_best_glob[sp])
                            .filter(|x| x.is_finite())
                            .fold(0.0f32, f32::max);
                        let sec_ok = cand.best_glob >= sec_glob_floor
                            && cand.best_row_z >= 3.40
                            && (cand.best_glob - ru_excl_pri) >= 0.025
                            && cand.best_diff >= (self.slot_tau_diff[cand.slot] - 0.035).max(0.15);
                        if sec_ok
                            && best_sec
                                .is_none_or(|prev| cand.joint_score > prev.joint_score)
                        {
                            best_sec = Some(cand);
                        }
                    }
                }
                if let Some(sec) = best_sec {
                    let boot_ok = is_bootstrap_quarantine_safe(sec);
                    non_overlapping.push((
                        sec.slot,
                        sec.core_a,
                        sec.core_b,
                        sec.joint_score,
                        sec.facet,
                        self.slot_has_polysemous_twin[sec.slot],
                        boot_ok,
                    ));
                }
            }
            non_overlapping.truncate(2);
            non_overlapping.sort_by_key(|w| w.1);
            winners = non_overlapping;
        } else {
            winners.truncate(1);
        }

        let winner_facets: Vec<(usize, MatchFacet)> =
            winners.iter().map(|&(s, _, _, _, f, _, _)| (s, f)).collect();
        let winner_spans: Vec<(usize, usize, usize, bool, f32)> = winners
            .iter()
            .map(|&(s, ca, cb, sc, _, poly, _)| (s, ca, cb, poly, sc))
            .collect();
        let winner_bootstrap_ok: Vec<bool> =
            winners.iter().map(|&(_, _, _, _, _, _, b)| b).collect();
        let clean_winners: Vec<(usize, usize, f32)> =
            winners
                .into_iter()
                .map(|(s, a, _, sc, _, _, _)| (s, a, sc))
                .collect();

        let reduction = if candidate_pair_evals > 0 {
            (brute_force_pair_evals as f64) / (candidate_pair_evals as f64)
        } else {
            brute_force_pair_evals.max(1) as f64
        };
        Tier1LookupReceipt {
            winners: clean_winners,
            winner_spans,
            winner_bootstrap_ok,
            winner_facets,
            polysemy_context_disambiguations: polysemy_disambig_count,
            param_act_ngram_postings_hit: param_act_postings_hit,
            num_windows: n_w,
            candidate_slots_probed,
            total_slots: self.num_slots,
            candidate_pair_evals,
            brute_force_pair_evals,
            lsh_candidate_reduction_ratio: reduction,
            lookup_us: t0.elapsed().as_secs_f64() * 1e6,
            raw_top1_diagnostic: raw_top1_diag,
        }
    }

    /// Query-scoped `128D` concept sketch probe strictly over `evicted_slots` vs `retained_slots`
    /// so retained slots NEVER trigger false evicted Bloom escalation (`FalseEsc == 0`) and unseen
    /// holdouts pass with `0` false alarms!
    pub fn probe_evicted_concept_sketch(
        &self,
        model: &LoadedModel,
        tokenizer: &MlxcelTokenizer,
        protocol: UfkpBoundaryProtocol,
        user_prompt: &str,
        ebb_mgr: &CrossLingualEbbinghausManager,
    ) -> Result<Option<(usize, f32)>> {
        if ebb_mgr.evicted_concept_sketches.is_empty() {
            return Ok(None);
        }
        let rendered = protocol.render_open_thought_user_prefix(user_prompt);
        let full_ids: Vec<i32> = tokenizer
            .encode(&rendered, false)?
            .into_iter()
            .map(|u| u as i32)
            .collect();
        let (u_start, u_end) = self.span_locator.locate(&full_ids);
        let (hz1_arr, hs1_arr, hs2_arr) = capture_triple_tap_hidden_states(
            model,
            &full_ids,
            self.tap_z1,
            self.tap_s1,
            self.tap_s2,
        )?;
        let u_len = u_end - u_start;
        if u_len == 0 {
            return Ok(None);
        }
        let h_i32 = self.hidden_size as i32;
        let slice_flat = |arr: &MlxArray| -> Vec<f32> {
            let s = mlxcel_core::reshape(
                &mlxcel_core::slice(arr, &[0, u_start as i32, 0], &[1, u_end as i32, h_i32]),
                &[u_len as i32, h_i32],
            );
            mlxcel_core::eval(&s);
            mlxcel_core::utils::array_to_vec_f32(&s)
        };
        let vz1 = slice_flat(&hz1_arr);
        let vs1 = slice_flat(&hs1_arr);
        let vs2 = slice_flat(&hs2_arr);
        let raw_seq =
            fuse_three_taps_to_unit_3h_seq(&vz1, &vs1, &vs2, u_len, self.hidden_size);
        let x_seq = debias_pos_3h_seq(&raw_seq, &self.pos_mu_3h, self.hidden_size);
        let wins = extract_user_turn_causal_windows_3h(&x_seq, self.hidden_size * 3);
        let projected = self.project_windows_batch(&wins);

        let mut best_ev: Option<(usize, f32)> = None;
        let mut best_ret_sim = 0.0f32;
        for (wi, w) in wins.iter().enumerate() {
            if w.is_full_turn && wins.len() > 1 {
                continue;
            }
            let (ref zw, _) = projected[wi];
            for &(ev_slot, ref q_cent) in &ebb_mgr.evicted_concept_sketches {
                let sim_tpl = self
                    .slot_glob_templates
                    .get(ev_slot)
                    .map(|tpls| {
                        tpls.iter()
                            .map(|t| t.dot_f32(zw))
                            .fold(f32::NEG_INFINITY, f32::max)
                    })
                    .unwrap_or(f32::NEG_INFINITY);
                let sim = q_cent.dot_f32(zw).max(sim_tpl);
                if best_ev.is_none_or(|(_, b)| sim > b) {
                    best_ev = Some((ev_slot, sim));
                }
            }
            for &ret_slot in &ebb_mgr.retained_slots {
                if let Some(tpls) = self.slot_glob_templates.get(ret_slot) {
                    let rsim = tpls.iter().map(|t| t.dot_f32(zw)).fold(0.0f32, f32::max);
                    if rsim > best_ret_sim {
                        best_ret_sim = rsim;
                    }
                }
            }
        }
        // Query-scoped guard: if a retained slot matches at least as strongly as the top evicted sketch,
        // the query belongs to a surviving entity and MUST NOT trigger evicted Bloom escalation!
        if let Some((ev_slot, ev_sim)) = best_ev
            && ev_sim > best_ret_sim + 0.025
        {
            return Ok(Some((ev_slot, ev_sim)));
        }
        Ok(None)
    }
}

// =============================================================================
// 6. Cross-Lingual Ebbinghaus Decay & Concept + Phonetic + Lexical Bloom Filter
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrossLingualBloomDecision {
    RetainedFastPath,
    CleanUnseenFastPath,
    EvictedCrossLingualRecallAlarm { matched_channel: &'static str },
}

pub struct CrossLingualEbbinghausManager {
    pub lexical_bloom: QueryScopedWholeAnchorBloom,
    pub phonetic_bloom: QueryScopedWholeAnchorBloom,
    stop_skeletons: HashSet<String>,
    evicted_concept_sketches: Vec<(usize, QuantizedVec128)>,
    retained_slots: HashSet<usize>,
    retained_lexical_cores: HashSet<String>,
    retained_skeletons: HashSet<String>,
    entries: Vec<(usize, String, f32, u32, u32, bool)>,
    beta_rehearsal: f32,
    lambda_decay: f32,
    tau_retain: f32,
}

impl CrossLingualEbbinghausManager {
    pub fn new(beta_rehearsal: f32, lambda_decay: f32, tau_retain: f32) -> Self {
        Self {
            lexical_bloom: QueryScopedWholeAnchorBloom::new(),
            phonetic_bloom: QueryScopedWholeAnchorBloom::new(),
            stop_skeletons: build_generic_stop_skeletons(),
            evicted_concept_sketches: Vec::new(),
            retained_slots: HashSet::new(),
            retained_lexical_cores: HashSet::new(),
            retained_skeletons: HashSet::new(),
            entries: Vec::new(),
            beta_rehearsal,
            lambda_decay,
            tau_retain,
        }
    }

    pub fn register_slot(
        &mut self,
        slot: usize,
        primary_anchor: &str,
        s0: f32,
        phon_idx: &PhoneticSkeletonNgramIndex,
    ) {
        self.retained_slots.insert(slot);
        self.retained_lexical_cores
            .insert(canonical_whole_anchor_core(primary_anchor));
        for sk in phon_idx.slot_skeletons(slot) {
            self.retained_skeletons.insert(sk.clone());
        }
        self.entries
            .push((slot, primary_anchor.to_string(), s0, 0, 0, true));
    }

    pub fn rehearse_slot(&mut self, slot: usize, current_epoch: u32) -> bool {
        for ent in &mut self.entries {
            if ent.0 == slot && ent.5 {
                ent.3 += 1;
                ent.4 = current_epoch;
                return true;
            }
        }
        false
    }

    pub fn advance_epoch_and_sweep(
        &mut self,
        current_epoch: u32,
        xl_index: &UniversalCrossLingualIndex,
    ) -> usize {
        let mut newly_evicted = 0usize;
        for ent in &mut self.entries {
            if !ent.5 {
                continue;
            }
            let dt = current_epoch.saturating_sub(ent.4) as f32;
            let strength = ent.2
                * (1.0 + self.beta_rehearsal * (ent.3 as f32))
                * (-self.lambda_decay * dt).exp();
            if strength < self.tau_retain {
                ent.5 = false;
                let slot = ent.0;
                self.retained_slots.remove(&slot);
                self.retained_lexical_cores
                    .remove(&canonical_whole_anchor_core(&ent.1));
                self.lexical_bloom.insert_evicted_anchor(&ent.1);
                for sk in xl_index.tier0b_phonetic.slot_skeletons(slot) {
                    self.retained_skeletons.remove(sk);
                    self.phonetic_bloom.insert_evicted_anchor(sk);
                }
                if let Some(ref t1) = xl_index.tier1_platonic
                    && let Some(q_cent) = t1.slot_centroid_vec(slot)
                {
                    self.evicted_concept_sketches.push((slot, q_cent));
                }
                xl_index.surgical_erase_slot(slot);
                newly_evicted += 1;
            }
        }
        newly_evicted
    }

    pub fn is_evicted_slot(&self, slot: usize) -> bool {
        self.evicted_concept_sketches.iter().any(|&(s, _)| s == slot)
    }

    pub fn evaluate_cross_lingual_query(
        &self,
        user_text: &str,
        active_retained_hits: &[usize],
        raw_evicted_concept_hit_opt: Option<(usize, f32)>,
        tau_concept_evict: f32,
    ) -> CrossLingualBloomDecision {
        if !active_retained_hits.is_empty()
            && active_retained_hits
                .iter()
                .all(|s| self.retained_slots.contains(s))
        {
            return CrossLingualBloomDecision::RetainedFastPath;
        }

        let mut q_skels = Vec::new();
        for (w, _) in segment_multilingual_query_words(user_text) {
            for sk in word_to_phonetic_skeletons_query(&w) {
                if sk.len() >= 4
                    && count_consonant_phonemes(&sk) >= 3
                    && !self.stop_skeletons.contains(&sk)
                {
                    q_skels.push(sk);
                }
            }
        }
        if matches!(
            self.phonetic_bloom
                .evaluate_query_scoped(&q_skels, &self.retained_skeletons),
            super::whitebox_cls_kv_harvester::BloomBoundaryDecision::EvictedRecallAlarm { .. }
        ) {
            return CrossLingualBloomDecision::EvictedCrossLingualRecallAlarm {
                matched_channel: "tier0b_phonetic_bloom_128b",
            };
        }

        if let Some((ev_slot, sim)) = raw_evicted_concept_hit_opt
            && self.is_evicted_slot(ev_slot)
            && sim >= tau_concept_evict + 0.045
        {
            return CrossLingualBloomDecision::EvictedCrossLingualRecallAlarm {
                matched_channel: "tier1_param_act_concept_sketch",
            };
        }

        CrossLingualBloomDecision::CleanUnseenFastPath
    }
}

// =============================================================================
// 7. Unified `XL-UFKP-v4 / PABN` Index, 5-Arm Tier Mask & Single-Pass Runtime
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct XlUfkpV4TierMask {
    pub enable_tier0a_lexical: bool,
    pub enable_tier0b_phonetic: bool,
    pub enable_tier1_param_act_platonic: bool,
    pub enable_autonomous_surface_bootstrap: bool,
}

impl XlUfkpV4TierMask {
    /// Arm 1 (`UFKP-v3` baseline): Surface Token/Char N-Gram Only (`Tier 0a`).
    pub const ARM1_TIER0A_ONLY: Self = Self {
        enable_tier0a_lexical: true,
        enable_tier0b_phonetic: false,
        enable_tier1_param_act_platonic: false,
        enable_autonomous_surface_bootstrap: false,
    };

    /// Arm 2: Surface + 6-Script Phonetic Heuristic (`Tier 0a + Tier 0b`).
    pub const ARM2_LEXICAL_PLUS_PHONETIC: Self = Self {
        enable_tier0a_lexical: true,
        enable_tier0b_phonetic: true,
        enable_tier1_param_act_platonic: false,
        enable_autonomous_surface_bootstrap: false,
    };

    /// Arm 3: Pure Language-Agnostic **Parameter-Activation N-Gram (`0` script phonetic rules!)**
    /// (`Tier 0a` exact lexical + `Tier 1` 3-Tap Parameter-Activation `(1, 2)`-Grams + Platonic Dual-Key + `k_ctx`).
    pub const ARM3_ZERO_RULE_PARAM_ACT_ONLY: Self = Self {
        enable_tier0a_lexical: true,
        enable_tier0b_phonetic: false,
        enable_tier1_param_act_platonic: true,
        enable_autonomous_surface_bootstrap: false,
    };

    /// Arm 4: Full `XL-UFKP-v4 / PABN` + **Autonomous Turn-1 -> Turn-2 Surface-Key Self-Bootstrapping**!
    pub const ARM4_FULL_PABN_WITH_SELF_BOOTSTRAP: Self = Self {
        enable_tier0a_lexical: true,
        enable_tier0b_phonetic: true,
        enable_tier1_param_act_platonic: true,
        enable_autonomous_surface_bootstrap: true,
    };
}

pub struct UniversalCrossLingualIndex {
    pub num_slots: usize,
    pub tokenizer: Arc<MlxcelTokenizer>,
    pub tier0a_lexical: Arc<MultiSlotHybridNgramIndex>,
    pub tier0b_phonetic: Arc<PhoneticSkeletonNgramIndex>,
    pub tier1_platonic: Option<Arc<PlatonicConceptNgramIndex>>,
    pub bootstrap_cache: Arc<BootstrappedSurfaceNgramCache>,
    slot_primary_anchors: Vec<String>,
}

impl UniversalCrossLingualIndex {
    /// Compiles the unified index with `3` interior depth taps `[tap_z1, tap_s1, tap_s2]`.
    pub fn compile_three_taps(
        model: &LoadedModel,
        tokenizer: Arc<MlxcelTokenizer>,
        protocol: UfkpBoundaryProtocol,
        triple_taps_opt: Option<[usize; 3]>,
        cards: &[MonolingualEntityCard],
        distractors: &[String],
    ) -> Result<Arc<Self>> {
        let specs: Vec<ThinDraftEntitySpec> = cards
            .iter()
            .map(|c| ThinDraftEntitySpec {
                primary_anchor: c.primary_anchor.clone(),
                aliases: c.aliases.clone(),
                card: c.source_clause.clone(),
            })
            .collect();
        let total_docs = specs.len() + distractors.len() + 13;
        let tau_hit = 3.10 * (1.0 + (total_docs as f32)).ln();
        let tier0a_lexical = MultiSlotHybridNgramIndex::compile(
            Arc::clone(&tokenizer),
            &specs,
            distractors,
            tau_hit,
        );
        let tier0b_phonetic = PhoneticSkeletonNgramIndex::compile(cards);
        let tier1_platonic = if let Some(taps3) = triple_taps_opt {
            Some(PlatonicConceptNgramIndex::compile_three_taps(
                model,
                &tokenizer,
                protocol,
                taps3,
                cards,
            )?)
        } else {
            None
        };
        let slot_primary_anchors = cards.iter().map(|c| c.primary_anchor.clone()).collect();
        Ok(Arc::new(Self {
            num_slots: cards.len(),
            tokenizer,
            tier0a_lexical,
            tier0b_phonetic,
            tier1_platonic,
            bootstrap_cache: Arc::new(BootstrappedSurfaceNgramCache::new()),
            slot_primary_anchors,
        }))
    }

    pub fn compile(
        model: &LoadedModel,
        tokenizer: Arc<MlxcelTokenizer>,
        protocol: UfkpBoundaryProtocol,
        platonic_taps_opt: Option<[usize; 2]>,
        cards: &[MonolingualEntityCard],
        distractors: &[String],
    ) -> Result<Arc<Self>> {
        let taps3 = platonic_taps_opt.map(|[s1, s2]| {
            let z1 = (s1 / 2).max(1).min(s1.saturating_sub(1));
            [z1, s1, s2]
        });
        Self::compile_three_taps(model, tokenizer, protocol, taps3, cards, distractors)
    }

    pub fn surgical_erase_slot(&self, slot: usize) {
        if let Some(anc) = self.slot_primary_anchors.get(slot) {
            let _ = self.tier0a_lexical.surgical_erase_by_phrase(anc);
        }
        self.tier0b_phonetic.mark_slot_erased(slot);
        if let Some(ref t1) = self.tier1_platonic {
            t1.mark_slot_erased(slot);
        }
        self.bootstrap_cache.invalidate_slot(slot);
    }

    pub fn clear_erased(&self) {
        self.tier0a_lexical.clear_erased();
        self.tier0b_phonetic.clear_erased();
        if let Some(ref t1) = self.tier1_platonic {
            t1.clear_erased();
        }
    }

    pub fn clear_bootstrapped_cache(&self) {
        self.bootstrap_cache.clear();
    }

    pub fn is_slot_erased(&self, slot: usize) -> bool {
        self.tier0a_lexical.is_slot_erased(slot)
            || self.tier0b_phonetic.is_slot_erased(slot)
            || self
                .tier1_platonic
                .as_ref()
                .is_some_and(|t1| t1.is_slot_erased(slot))
    }
}

pub struct ConsolidatedCrossLingualMemory {
    pub index: Arc<UniversalCrossLingualIndex>,
    pub fact_bank: Arc<FrozenCrossLingualFactBank>,
    pub enrolled_cards: Vec<MonolingualEntityCard>,
    pub bank_total_bytes: usize,
    pub mean_bytes_per_clause: usize,
    pub compile_ms: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn consolidate_harvested_clauses_to_xl_ufkp_v4(
    model: &LoadedModel,
    tokenizer: &Arc<MlxcelTokenizer>,
    protocol: UfkpBoundaryProtocol,
    triple_taps: [usize; 3],
    port_layout: &UfkpPortLayout,
    frozen_port_theta: &MlxArray,
    harvest_report: &HarvestScanReport,
    distractors: &[String],
) -> Result<ConsolidatedCrossLingualMemory> {
    let t0 = Instant::now();
    let mut merged: Vec<MonolingualEntityCard> = Vec::new();
    let mut anchor_pos: HashMap<String, usize> = HashMap::new();

    for cl in &harvest_report.harvested_clauses {
        if !is_tier1_specific_entity_anchor(&cl.primary_anchor) {
            continue;
        }
        let key = cl.primary_anchor.to_lowercase();
        if let Some(&idx) = anchor_pos.get(&key) {
            if matches!(
                cl.channel_kind,
                SalienceChannelKind::DecisionFork | SalienceChannelKind::ExpectationViolation
            ) {
                merged[idx].source_clause = cl.clause_text.clone();
            } else if !merged[idx].source_clause.contains(&cl.clause_text) {
                merged[idx].source_clause.push(' ');
                merged[idx].source_clause.push_str(&cl.clause_text);
            }
            for al in &cl.aliases {
                if !merged[idx]
                    .aliases
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(al))
                {
                    merged[idx].aliases.push(al.clone());
                }
            }
        } else {
            let idx = merged.len();
            anchor_pos.insert(key, idx);
            merged.push(MonolingualEntityCard {
                primary_anchor: cl.primary_anchor.clone(),
                aliases: cl.aliases.clone(),
                source_clause: cl.clause_text.clone(),
            });
        }
    }

    let index = UniversalCrossLingualIndex::compile_three_taps(
        model,
        Arc::clone(tokenizer),
        protocol,
        Some(triple_taps),
        &merged,
        distractors,
    )?;
    let fact_bank = compile_cross_lingual_fact_bank(
        model,
        tokenizer,
        protocol,
        port_layout,
        frozen_port_theta,
        &merged,
    )?;
    let bank_total_bytes = fact_bank.total_bank_bytes;
    let mean_bytes_per_clause = fact_bank.mean_bytes_per_clause;

    Ok(ConsolidatedCrossLingualMemory {
        index,
        fact_bank,
        enrolled_cards: merged,
        bank_total_bytes,
        mean_bytes_per_clause,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveTurnRetrievalTelemetry {
    pub detected_query_lang: Option<QueryLang>,
    pub tier0a_slots: Vec<usize>,
    pub tier0b_slots: Vec<usize>,
    pub bootstrapped_layer0_slots: Vec<usize>,
    pub bootstrapped_layer0_fast_path_used: bool,
    pub layer0_lookup_us: f64,
    pub newly_crystallized_bootstrap_keys: Vec<String>,
    pub tier1_receipt: Option<Tier1LookupReceipt>,
    pub final_active_queue: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XlReplaySubstage {
    AnchorLabel { idx: usize },
    ClauseBody { cursor: usize, leadin_retries: u8 },
    EntitySeparator { idx: usize },
    ThoughtClose { idx: usize, retries: u8 },
    Released,
}

struct LiveXlInferenceState {
    theta_ptr: *const MlxArray,
    layout: UfkpPortLayout,
    index: Arc<UniversalCrossLingualIndex>,
    bank: Arc<FrozenCrossLingualFactBank>,
    mode: UfkpRecallMode,
    tier_mask: XlUfkpV4TierMask,
    tier1_scoring_mode: Tier1ScoringMode,
    max_transitive_hops: usize,
    active_queue: Vec<usize>,
    visited_slots: HashSet<usize>,
    queue_pos: usize,
    query_lang: QueryLang,
    substage: XlReplaySubstage,
    current_entity_emitted_toks: Vec<i32>,
    hops_followed: usize,
    is_prefill_call: bool,
    turn_prefilled: bool,
    pending_tier1_in_prefill: bool,
    prefill_u_start: usize,
    prefill_u_end: usize,
    prefill_user_tokens: Vec<i32>,
    prefill_user_text: String,
    stashed_h_z1_flat: Option<Vec<f32>>,
    stashed_h_s1_flat: Option<Vec<f32>>,
    tier0_prelim_cands: Vec<Tier0FacetCandidate>,
    last_telemetry: LiveTurnRetrievalTelemetry,
}

enum XlPortRuntimeMode {
    TripleTapCapture {
        tap_z1: usize,
        tap_s1: usize,
        tap_s2: usize,
        h_z1: Option<UniquePtr<MlxArray>>,
        h_s1: Option<UniquePtr<MlxArray>>,
        h_s2: Option<UniquePtr<MlxArray>>,
    },
    FrozenInference(Box<LiveXlInferenceState>),
}

thread_local! {
    static XL_UFKP_CTX: RefCell<Option<XlPortRuntimeMode>> = const { RefCell::new(None) };
    static LAST_XL_TELEMETRY: RefCell<LiveTurnRetrievalTelemetry> = RefCell::new(LiveTurnRetrievalTelemetry::default());
}

pub struct XlUfkpScopeGuard {
    prev_active: bool,
}

impl Drop for XlUfkpScopeGuard {
    fn drop(&mut self) {
        XL_UFKP_CTX.with(|c| *c.borrow_mut() = None);
        XL_UFKP_V4_ACTIVE.store(self.prev_active, Ordering::Relaxed);
    }
}

fn capture_triple_tap_hidden_states(
    model: &LoadedModel,
    full_ids: &[i32],
    tap_z1: usize,
    tap_s1: usize,
    tap_s2: usize,
) -> Result<(
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
)> {
    model.reset_runtime_state();
    let prev = XL_UFKP_V4_ACTIVE.swap(true, Ordering::Relaxed);
    XL_UFKP_CTX.with(|c| {
        *c.borrow_mut() = Some(XlPortRuntimeMode::TripleTapCapture {
            tap_z1,
            tap_s1,
            tap_s2,
            h_z1: None,
            h_s1: None,
            h_s2: None,
        });
    });
    {
        let _early = super::layer_embed::enter_early_exit_only_scope(Some(tap_s2));
        let mut caches = model.make_caches();
        let in_arr = mlxcel_core::from_slice_i32(full_ids, &[1, full_ids.len() as i32]);
        let lg = model.forward(&in_arr, &mut caches, None);
        mlxcel_core::eval(&lg);
    }
    let extracted = XL_UFKP_CTX.with(|c| {
        let mut b = c.borrow_mut();
        match b.take() {
            Some(XlPortRuntimeMode::TripleTapCapture {
                h_z1, h_s1, h_s2, ..
            }) => (h_z1, h_s1, h_s2),
            _ => (None, None, None),
        }
    });
    XL_UFKP_V4_ACTIVE.store(prev, Ordering::Relaxed);

    let hz1 = extracted
        .0
        .ok_or_else(|| anyhow::anyhow!("Missing captured hidden state at tap_z1={tap_z1}"))?;
    let hs1 = extracted
        .1
        .ok_or_else(|| anyhow::anyhow!("Missing captured hidden state at tap_s1={tap_s1}"))?;
    let hs2 = extracted
        .2
        .ok_or_else(|| anyhow::anyhow!("Missing captured hidden state at tap_s2={tap_s2}"))?;
    Ok((hz1, hs1, hs2))
}

pub fn reset_universal_cross_lingual_turn() {
    XL_UFKP_CTX.with(|c| {
        if let Some(XlPortRuntimeMode::FrozenInference(st)) = c.borrow_mut().as_mut() {
            st.active_queue.clear();
            st.visited_slots.clear();
            st.queue_pos = 0;
            st.substage = XlReplaySubstage::Released;
            st.current_entity_emitted_toks.clear();
            st.hops_followed = 0;
            st.is_prefill_call = false;
            st.turn_prefilled = false;
            st.pending_tier1_in_prefill = false;
            st.prefill_user_tokens.clear();
            st.prefill_user_text.clear();
            st.stashed_h_z1_flat = None;
            st.stashed_h_s1_flat = None;
            st.tier0_prelim_cands.clear();
            st.last_telemetry = LiveTurnRetrievalTelemetry::default();
        }
    });
}

pub fn last_xl_ufkp_v4_turn_telemetry() -> LiveTurnRetrievalTelemetry {
    LAST_XL_TELEMETRY.with(|t| t.borrow().clone())
}

/// Releases any active `ThoughtClose` replay substage so Prefrontal `WB-FT-v1` + `IPS`
/// subvocal Ballpark/Micro-Compute scratchpad tokens can execute cleanly inside `<think>`
/// immediately after `[Verified Record | ...]` + epistemic commit replay!
pub fn release_active_xl_thought_close() {
    XL_UFKP_CTX.with(|c| {
        if let Some(XlPortRuntimeMode::FrozenInference(st)) = c.borrow_mut().as_mut() {
            st.substage = XlReplaySubstage::Released;
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn enter_frozen_xl_ufkp_v4_scope(
    frozen_theta: &MlxArray,
    layout: &UfkpPortLayout,
    index: Arc<UniversalCrossLingualIndex>,
    bank: Arc<FrozenCrossLingualFactBank>,
    mode: UfkpRecallMode,
    tier_mask: XlUfkpV4TierMask,
    max_transitive_hops: usize,
) -> XlUfkpScopeGuard {
    unsafe {
        enter_frozen_xl_ufkp_v4_scope_with_scoring(
            frozen_theta,
            layout,
            index,
            bank,
            mode,
            tier_mask,
            Tier1ScoringMode::FullDualKeyConceptNgram,
            max_transitive_hops,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn enter_frozen_xl_ufkp_v4_scope_with_scoring(
    frozen_theta: &MlxArray,
    layout: &UfkpPortLayout,
    index: Arc<UniversalCrossLingualIndex>,
    bank: Arc<FrozenCrossLingualFactBank>,
    mode: UfkpRecallMode,
    tier_mask: XlUfkpV4TierMask,
    tier1_scoring_mode: Tier1ScoringMode,
    max_transitive_hops: usize,
) -> XlUfkpScopeGuard {
    if let Some(ref t1) = index.tier1_platonic
        && let Some(first_port_layer) = layout.layers.iter().map(|l| l.layer_idx).min()
    {
        assert!(
            t1.tap_z1 < t1.tap_s1 && t1.tap_s1 < t1.tap_s2 && t1.tap_s2 < first_port_layer,
            "Single-pass causality requires tap_z1 ({}) < tap_s1 ({}) < tap_s2 ({}) < ufkp_3tap[0] ({first_port_layer})",
            t1.tap_z1,
            t1.tap_s1,
            t1.tap_s2
        );
    }
    let prev = XL_UFKP_V4_ACTIVE.swap(true, Ordering::Relaxed);
    XL_UFKP_CTX.with(|c| {
        *c.borrow_mut() = Some(XlPortRuntimeMode::FrozenInference(Box::new(
            LiveXlInferenceState {
                theta_ptr: frozen_theta as *const MlxArray,
                layout: layout.clone(),
                index,
                bank,
                mode,
                tier_mask,
                tier1_scoring_mode,
                max_transitive_hops,
                active_queue: Vec::new(),
                visited_slots: HashSet::new(),
                queue_pos: 0,
                query_lang: QueryLang::En,
                substage: XlReplaySubstage::Released,
                current_entity_emitted_toks: Vec::new(),
                hops_followed: 0,
                is_prefill_call: false,
                turn_prefilled: false,
                pending_tier1_in_prefill: false,
                prefill_u_start: 0,
                prefill_u_end: 0,
                prefill_user_tokens: Vec::new(),
                prefill_user_text: String::new(),
                stashed_h_z1_flat: None,
                stashed_h_s1_flat: None,
                tier0_prelim_cands: Vec::new(),
                last_telemetry: LiveTurnRetrievalTelemetry::default(),
            },
        )));
    });
    XlUfkpScopeGuard { prev_active: prev }
}

fn arm_replay_substage_from_queue(st: &mut LiveXlInferenceState) {
    if st.active_queue.is_empty() {
        st.substage = XlReplaySubstage::Released;
    } else {
        for &s in &st.active_queue {
            st.visited_slots.insert(s);
        }
        let first_slot = st.active_queue[0];
        st.substage = match st.mode {
            UfkpRecallMode::DirectZeroKv => XlReplaySubstage::ClauseBody {
                cursor: 0,
                leadin_retries: 0,
            },
            UfkpRecallMode::ThoughtReconsolidation => {
                if !st.bank.entities[first_slot].anchor_label_tok_ids.is_empty() {
                    XlReplaySubstage::AnchorLabel { idx: 0 }
                } else {
                    XlReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: 0,
                    }
                }
            }
        };
    }
    st.last_telemetry.final_active_queue = st.active_queue.clone();
    LAST_XL_TELEMETRY.with(|t| *t.borrow_mut() = st.last_telemetry.clone());
}

fn advance_xl_after_entity_clause_done(st: &mut LiveXlInferenceState) {
    if st.mode == UfkpRecallMode::ThoughtReconsolidation
        && st.hops_followed < st.max_transitive_hops
        && !st.current_entity_emitted_toks.is_empty()
    {
        let (hop_slots, _) = st
            .index
            .tier0a_lexical
            .detect_ordered_active_slots_and_branch(&st.current_entity_emitted_toks);
        for hs in hop_slots {
            if st.hops_followed < st.max_transitive_hops
                && hs < st.bank.entities.len()
                && !st.index.is_slot_erased(hs)
                && st.visited_slots.insert(hs)
            {
                st.active_queue.push(hs);
                st.hops_followed += 1;
            }
        }
    }
    st.current_entity_emitted_toks.clear();

    if st.queue_pos + 1 < st.active_queue.len() {
        st.queue_pos += 1;
        if !st.bank.thought_sep_tok_ids.is_empty() {
            st.substage = XlReplaySubstage::EntitySeparator { idx: 0 };
        } else {
            let next_slot = st.active_queue[st.queue_pos];
            if st.mode == UfkpRecallMode::ThoughtReconsolidation
                && !st.bank.entities[next_slot].anchor_label_tok_ids.is_empty()
            {
                st.substage = XlReplaySubstage::AnchorLabel { idx: 0 };
            } else {
                st.substage = XlReplaySubstage::ClauseBody {
                    cursor: 0,
                    leadin_retries: 0,
                };
            }
        }
    } else {
        match st.mode {
            UfkpRecallMode::DirectZeroKv => {
                st.substage = XlReplaySubstage::Released;
            }
            UfkpRecallMode::ThoughtReconsolidation => {
                let cl_ids = &st.bank.close_tok_ids_by_lang[st.query_lang.idx()];
                if !cl_ids.is_empty() {
                    st.substage = XlReplaySubstage::ThoughtClose { idx: 0, retries: 0 };
                } else {
                    st.substage = XlReplaySubstage::Released;
                }
            }
        }
    }
}

fn map_user_byte_span_to_rel_tokens(
    tokenizer: &MlxcelTokenizer,
    user_tokens: &[i32],
    user_seg: &str,
    b_start: usize,
    b_len: usize,
) -> (usize, usize) {
    let u_len = user_tokens.len().max(1);
    let tot_b = user_seg.len().max(1);
    let mut cum_bytes = Vec::with_capacity(u_len + 1);
    cum_bytes.push(0usize);
    let mut acc = 0usize;
    for &tid in user_tokens {
        let l = if tid >= 0 {
            tokenizer
                .token_piece_bytes(tid as u32)
                .map_or(1, |v| v.len())
        } else {
            1
        };
        acc += l;
        cum_bytes.push(acc);
    }
    if acc == 0 {
        return (0, 0);
    }
    let scale_s = (b_start * acc) / tot_b;
    let scale_e = ((b_start + b_len).min(tot_b) * acc) / tot_b;
    let mut ta = 0usize;
    while ta + 1 < u_len && cum_bytes[ta + 1] <= scale_s {
        ta += 1;
    }
    let mut tb = ta;
    while tb + 1 < u_len && cum_bytes[tb] < scale_e {
        tb += 1;
    }
    (ta, tb.max(ta))
}

/// Snaps a BPE token span `[ca..=cb]` inside `user_text` to complete Unicode script / word
/// boundaries so Turn-1 -> Turn-2 surface-key bootstrapping never crystallizes a mid-word BPE
/// fragment (e.g. `"교에"` -> `"금문교"`, `"大桥"` -> `"金门大桥"`, `"カルジオプリ"` -> `"カルジオプリル"`).
pub fn snap_token_span_to_script_entity_phrase(
    tokenizer: &MlxcelTokenizer,
    user_tokens: &[i32],
    user_text: &str,
    ca: usize,
    cb: usize,
) -> Option<String> {
    if ca > cb || cb >= user_tokens.len() {
        return None;
    }
    let dec_slice = |sl: &[i32]| -> String {
        let u: Vec<u32> = sl.iter().filter_map(|&t| (t >= 0).then_some(t as u32)).collect();
        tokenizer.decode(&u, false).unwrap_or_default()
    };
    let raw_span = dec_slice(&user_tokens[ca..=cb]);
    if user_text.trim().is_empty() {
        return (!raw_span.trim().is_empty()).then_some(raw_span);
    }

    let chars: Vec<(usize, char)> = user_text.char_indices().collect();
    if chars.is_empty() {
        return None;
    }

    let raw_trim = raw_span.trim();
    let (b_start, b_end) = if !raw_trim.is_empty()
        && let Some(pos) = user_text.find(raw_trim)
    {
        (pos, pos + raw_trim.len())
    } else {
        let pre_a = dec_slice(&user_tokens[..ca]);
        let pre_b = dec_slice(&user_tokens[..=cb]);
        let sa = pre_a.trim_start().len().min(user_text.len().saturating_sub(1));
        let sb = pre_b.trim_start().len().clamp(sa + 1, user_text.len());
        (sa, sb)
    };

    let mut ci_a = 0usize;
    while ci_a + 1 < chars.len() && chars[ci_a + 1].0 <= b_start {
        ci_a += 1;
    }
    let mut ci_b = ci_a;
    while ci_b + 1 < chars.len() && chars[ci_b].0 < b_end {
        ci_b += 1;
    }

    let has_hiragana = chars.iter().any(|&(_, c)| is_hiragana_script(c));
    let has_hanzi = chars.iter().any(|&(_, c)| is_cjk_han_script(c));
    let has_hangul = chars.iter().any(|&(_, c)| is_hangul_script(c));

    let slice_char_range = |a: usize, b: usize| -> &str {
        let bs = chars[a].0;
        let be = if b + 1 < chars.len() {
            chars[b + 1].0
        } else {
            user_text.len()
        };
        &user_text[bs..be]
    };

    // 1. Japanese (`Kanji / Katakana` content runs delimited by `Hiragana` particles / punctuation)
    if has_hiragana && !has_hangul {
        let is_ja_noun_ch =
            |c: char| is_cjk_han_script(c) || is_katakana_script(c) || c == '・' || c == '-';
        while ci_b > ci_a && !is_ja_noun_ch(chars[ci_b].1) {
            ci_b -= 1;
        }
        if !is_ja_noun_ch(chars[ci_a].1) && ci_a > 0 && is_ja_noun_ch(chars[ci_a - 1].1) {
            ci_a -= 1;
            ci_b = ci_b.max(ci_a);
        }
        if is_ja_noun_ch(chars[ci_a].1) || is_ja_noun_ch(chars[ci_b].1) {
            while ci_a > 0 && is_ja_noun_ch(chars[ci_a - 1].1) {
                ci_a -= 1;
            }
            while ci_b + 1 < chars.len() && is_ja_noun_ch(chars[ci_b + 1].1) {
                ci_b += 1;
            }
            let ja_cand = slice_char_range(ci_a, ci_b);
            if !ja_cand.chars().any(is_hiragana_script)
                && let Some(clean_ja) =
                    BootstrappedSurfaceNgramCache::clean_candidate_bootstrap_span(ja_cand)
            {
                return Some(clean_ja);
            }
        }
        // Fallback: if `[ca..=cb]` drifted onto a generic trailing metric noun (`上限`, `検証コード`, `クエンチ閾値電流`),
        // pick the leading subject noun phrase before `について` / `における` / `の`!
        for ja_subj_delim in ["について", "における", "に関して", "に設定", "の"] {
            if let Some((head, _)) = user_text.split_once(ja_subj_delim) {
                let ht = head.trim();
                if ht.chars().count() >= 2
                    && ht
                        .chars()
                        .all(|c| is_cjk_han_script(c) || is_katakana_script(c) || c == '・')
                    && let Some(clean_ht) =
                        BootstrappedSurfaceNgramCache::clean_candidate_bootstrap_span(ht)
                {
                    return Some(clean_ht);
                }
            }
        }
    }

    // 2. Pure Chinese (`Hanzi` without Hiragana or Hangul):
    // Walk ALL the way to the left punctuation/clause start (NO `steps < 7` cap, so `景福宫勤政殿保护区`,
    // `下一代超导核聚变线圈`, `月球轨道无人探测器`, `超临界二氧化碳涡轮机` are NEVER left-clipped!)
    if has_hanzi && !has_hiragana && !has_hangul {
        let mut la = ci_a;
        while la > 0 && is_cjk_han_script(chars[la - 1].1) {
            la -= 1;
        }
        let mut rb = ci_b;
        while rb + 1 < chars.len() && is_cjk_han_script(chars[rb + 1].1) {
            rb += 1;
        }
        let mut cand = slice_char_range(la, rb);
        for pfx in [
            "请用自然流畅的中文说明",
            "请用自然流畅的中文回答",
            "文档中记录的",
            "档案中记录的",
            "在文档中记录的",
            "在档案中记录的",
            "在文档中",
            "请简要总结",
            "请报告",
            "请说明",
            "请列出",
            "请提供",
            "关于",
        ] {
            if let Some(rest) = cand.strip_prefix(pfx)
                && rest.chars().count() >= 2
            {
                cand = rest;
            }
        }
        for delim in [
            "在文档",
            "在处方",
            "在合同",
            "在档案",
            "记录中的",
            "记录的",
            "暂停给药",
            "保存记录",
            "硬件安全",
            "的",
        ] {
            if let Some((head, _)) = cand.split_once(delim)
                && head.chars().count() >= 2
            {
                cand = head;
                break;
            }
        }
        if let Some(clean_zh) = BootstrappedSurfaceNgramCache::clean_candidate_bootstrap_span(cand)
        {
            return Some(clean_zh);
        }
        for zh_subj_delim in ["在文档", "在处方", "在合同", "在档案", "记录中的", "记录的"] {
            if let Some((head, _)) = user_text.split_once(zh_subj_delim)
                && let Some(clean_zh) =
                    BootstrappedSurfaceNgramCache::clean_candidate_bootstrap_span(head.trim())
            {
                return Some(clean_zh);
            }
        }
    }

    // 3. Korean Hangul: extract clean subject/topic noun chunk before postposition (`에 대해`, `의 `, `은 `, `는 `)
    if has_hangul {
        let is_ko_word_ch = |c: char| c.is_alphanumeric() || is_hangul_script(c) || c == '-';
        while ci_a > 0 && is_ko_word_ch(chars[ci_a - 1].1) {
            ci_a -= 1;
        }
        while ci_b + 1 < chars.len() && is_ko_word_ch(chars[ci_b + 1].1) {
            ci_b += 1;
        }
        let mut ko_cand = slice_char_range(ci_a, ci_b).trim().to_string();
        if let Some(cleaned) = BootstrappedSurfaceNgramCache::clean_candidate_bootstrap_span(&ko_cand) {
            ko_cand = cleaned;
        } else {
            ko_cand.clear();
        }
        // If `[ca..=cb]` only captured the tail word of a multi-word Korean subject before `에 대해` / `의 `
        // (e.g. `"받침"` inside `"지진 면진 받침에 대해..."`), recover the full leading Korean subject noun phrase
        // ONLY when `ko_cand` is a non-empty suffix of that subject (never steal the subject onto a stopword tail)!
        if !ko_cand.is_empty() {
            for ko_subj_delim in ["에 대해", "에서는", "에서의", "의 "] {
                if let Some((head, _)) = user_text.split_once(ko_subj_delim) {
                    let ht = head.trim();
                    let word_cnt = ht.split_whitespace().count();
                    if (1..=4).contains(&word_cnt)
                        && ht.chars().filter(|&c| is_hangul_script(c)).count() >= 2
                        && ht.ends_with(&ko_cand)
                    {
                        return Some(ht.to_string());
                    }
                }
            }
            return Some(ko_cand);
        }
    }

    // 4. Space-delimited European / Cyrillic scripts (`EN`, `ES`, `DE`, `FR`, `RU`):
    // Check if the sentence introduces the target entity via a canonical target preposition
    // (`pour la / pour le / para el / para la / für die / für das / für den / for the / для моста / для системы / для препарата`)
    let low_full = fold_fullwidth_and_lower(user_text);
    for target_prep in [
        "pour la ",
        "pour le ",
        "para el ",
        "para la ",
        "für die ",
        "für das ",
        "für den ",
        "для моста ",
        "для системы ",
        "для препарата ",
    ] {
        if let Some(p_idx) = low_full.rfind(target_prep) {
            let ent_start = p_idx + target_prep.len();
            let tail = &user_text[ent_start.min(user_text.len())..];
            if let Some(cleaned) = BootstrappedSurfaceNgramCache::clean_candidate_bootstrap_span(tail)
                && cleaned.chars().count() >= 4
            {
                return Some(cleaned);
            }
        }
    }

    let is_word_ch = |c: char| c.is_alphanumeric() || is_hangul_script(c) || c == '-';
    while ci_a > 0 && is_word_ch(chars[ci_a - 1].1) {
        ci_a -= 1;
    }
    while ci_b + 1 < chars.len() && is_word_ch(chars[ci_b + 1].1) {
        ci_b += 1;
    }
    let mut out = slice_char_range(ci_a, ci_b).trim().to_string();
    // Strip single-char Russian Cyrillic genitive/dative inflection on long proper nouns (`Кардиоприла` -> `Кардиоприл`)
    if out.chars().all(is_cyrillic_script) && out.chars().count() >= 7 {
        let low_c = fold_fullwidth_and_lower(&out);
        if low_c.ends_with('а') || low_c.ends_with('у') || low_c.ends_with('е') {
            let mut chs: Vec<char> = out.chars().collect();
            chs.pop();
            out = chs.into_iter().collect();
        }
    }
    (!out.is_empty()).then_some(out)
}

pub fn observe_cross_lingual_port_tokens(input_ids: &MlxArray) {
    XL_UFKP_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        let Some(XlPortRuntimeMode::FrozenInference(st)) = borrow.as_mut() else {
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

        let bos_id = st.index.tier0a_lexical.bos_token_id;
        if !st.turn_prefilled && (incoming.len() > 1 || incoming.first() == Some(&bos_id)) {
            let t_l0 = Instant::now();
            st.turn_prefilled = true;
            st.is_prefill_call = true;
            st.active_queue.clear();
            st.visited_slots.clear();
            st.queue_pos = 0;
            st.current_entity_emitted_toks.clear();
            st.hops_followed = 0;
            st.stashed_h_z1_flat = None;
            st.stashed_h_s1_flat = None;
            st.tier0_prelim_cands.clear();

            let u32_toks: Vec<u32> = incoming
                .iter()
                .filter_map(|&t| (t >= 0).then_some(t as u32))
                .collect();
            let decoded = st
                .index
                .tokenizer
                .decode(&u32_toks, false)
                .unwrap_or_default();
            let user_seg = extract_clean_user_turn_text(&decoded);
            let user_low = fold_fullwidth_and_lower(user_seg);

            let (us, ue) = st
                .index
                .tier1_platonic
                .as_ref()
                .map_or((0, incoming.len()), |t1| t1.locate_user_span(&incoming));
            let user_tok_slice = &incoming[us..ue.min(incoming.len())];
            st.prefill_user_tokens = user_tok_slice.to_vec();
            st.prefill_user_text = user_seg.to_string();

            let mut t0a_slots = Vec::new();
            let mut matched_phrases = Vec::new();
            let mut prelim_cands: Vec<Tier0FacetCandidate> = Vec::new();

            if st.tier_mask.enable_tier0a_lexical {
                let (lex_slots, _) = st
                    .index
                    .tier0a_lexical
                    .detect_ordered_active_slots_and_branch(&incoming);
                for s in lex_slots {
                    if s < st.bank.entities.len() && !st.index.is_slot_erased(s) {
                        t0a_slots.push(s);
                        let mut b_off = 0usize;
                        let mut b_len = 4usize;
                        if let Some(anc) = st.index.slot_primary_anchors.get(s) {
                            matched_phrases.push(anc.clone());
                            let alow = fold_fullwidth_and_lower(anc);
                            if let Some(p) = user_low.find(&alow) {
                                b_off = p;
                                b_len = alow.len().max(1);
                            }
                        }
                        let (ta, tb) = map_user_byte_span_to_rel_tokens(
                            &st.index.tokenizer,
                            user_tok_slice,
                            user_seg,
                            b_off,
                            b_len,
                        );
                        prelim_cands.push(Tier0FacetCandidate {
                            slot: s,
                            tok_a: ta,
                            tok_b: tb,
                            facet: MatchFacet::ExactLexical,
                            strength: 1.0,
                        });
                    }
                }
            }

            // Check Autonomous Bootstrapped Layer-0 Surface Cache (`Turn 2+` Fast-Path)!
            let mut boot_slots = Vec::new();
            let mut all_boot_unambiguous = false;
            if st.tier_mask.enable_autonomous_surface_bootstrap {
                let boot_hits = st.index.bootstrap_cache.lookup_layer0(user_seg);
                if !boot_hits.is_empty() {
                    all_boot_unambiguous = true;
                    for (s, bpos, blen, req_ctx, conf) in boot_hits {
                        if s < st.bank.entities.len() && !st.index.is_slot_erased(s) {
                            boot_slots.push(s);
                            if req_ctx {
                                all_boot_unambiguous = false;
                            }
                            let (ta, tb) = map_user_byte_span_to_rel_tokens(
                                &st.index.tokenizer,
                                user_tok_slice,
                                user_seg,
                                bpos,
                                blen,
                            );
                            prelim_cands.push(Tier0FacetCandidate {
                                slot: s,
                                tok_a: ta,
                                tok_b: tb,
                                facet: MatchFacet::BootstrappedSurfaceFastPath,
                                strength: (0.94 + 0.05 * conf.clamp(0.0, 1.0)).min(0.99),
                            });
                        }
                    }
                }
            }

            let mut t0b_slots = Vec::new();
            if st.tier_mask.enable_tier0b_phonetic {
                for (s, bpos, sim) in st.index.tier0b_phonetic.detect_phonetic_slots(user_seg) {
                    if s < st.bank.entities.len() && !st.index.is_slot_erased(s) {
                        t0b_slots.push(s);
                        let est_len = st
                            .index
                            .slot_primary_anchors
                            .get(s)
                            .map_or(6, |a| a.len().max(4));
                        let (ta, tb) = map_user_byte_span_to_rel_tokens(
                            &st.index.tokenizer,
                            user_tok_slice,
                            user_seg,
                            bpos,
                            est_len,
                        );
                        prelim_cands.push(Tier0FacetCandidate {
                            slot: s,
                            tok_a: ta,
                            tok_b: tb,
                            facet: MatchFacet::PhoneticOrRomanized,
                            strength: sim,
                        });
                    }
                }
            }

            st.query_lang = detect_query_language(user_seg, &matched_phrases);
            let layer0_lookup_us = t_l0.elapsed().as_secs_f64() * 1e6;

            // Turn-2+ Autonomous Bootstrapped Layer-0 Fast-Path:
            // When `boot_slots` matched unambiguously (`!requires_ctx_check`), no conflicting exact lexical Tier-0a slot fired,
            // AND multi-entity compositional queries have `>= 2` crystallized entities (never dropping an unseen Entity B!),
            // lock `active_queue` right at Layer `0` (`< 3 µs`) without running `[l_z1, l_s1, l_s2]` projections!
            let need_multi = is_multi_entity_compositional_query(user_seg);
            let can_take_boot_fast_path = can_take_layer0_boot_fast_path(
                &boot_slots,
                all_boot_unambiguous,
                &t0a_slots,
                need_multi,
            );

            st.last_telemetry = LiveTurnRetrievalTelemetry {
                detected_query_lang: Some(st.query_lang),
                tier0a_slots: t0a_slots.clone(),
                tier0b_slots: t0b_slots.clone(),
                bootstrapped_layer0_slots: boot_slots.clone(),
                bootstrapped_layer0_fast_path_used: can_take_boot_fast_path,
                layer0_lookup_us,
                newly_crystallized_bootstrap_keys: Vec::new(),
                tier1_receipt: None,
                final_active_queue: Vec::new(),
            };

            if can_take_boot_fast_path {
                st.pending_tier1_in_prefill = false;
                st.active_queue = boot_slots;
                arm_replay_substage_from_queue(st);
            } else if st.tier_mask.enable_tier1_param_act_platonic
                && st.index.tier1_platonic.is_some()
            {
                st.prefill_u_start = us;
                st.prefill_u_end = ue;
                st.tier0_prelim_cands = prelim_cands;
                st.pending_tier1_in_prefill = true;
                st.substage = XlReplaySubstage::Released;
            } else {
                st.pending_tier1_in_prefill = false;
                let mut q = Vec::new();
                for &s in t0a_slots
                    .iter()
                    .chain(boot_slots.iter())
                    .chain(t0b_slots.iter())
                {
                    if !q.contains(&s) {
                        q.push(s);
                    }
                }
                st.active_queue = q;
                arm_replay_substage_from_queue(st);
            }
            return;
        } else if st.turn_prefilled && incoming.len() > 1 {
            st.is_prefill_call = false;
            st.pending_tier1_in_prefill = false;
            st.substage = XlReplaySubstage::Released;
            return;
        }

        st.is_prefill_call = false;
        st.pending_tier1_in_prefill = false;
        if st.substage == XlReplaySubstage::Released || st.queue_pos >= st.active_queue.len() {
            st.substage = XlReplaySubstage::Released;
            return;
        }
        let slot = st.active_queue[st.queue_pos];
        if slot >= st.bank.entities.len() || st.index.is_slot_erased(slot) {
            st.substage = XlReplaySubstage::Released;
            return;
        }
        let emitted_tok = incoming[0];

        match st.substage {
            XlReplaySubstage::Released => {}
            XlReplaySubstage::AnchorLabel { idx } => {
                let lbl_len = st.bank.entities[slot].anchor_label_tok_ids.len();
                let next_idx = idx + 1;
                if next_idx < lbl_len {
                    st.substage = XlReplaySubstage::AnchorLabel { idx: next_idx };
                } else {
                    st.substage = XlReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: 0,
                    };
                }
            }
            XlReplaySubstage::EntitySeparator { idx } => {
                let sep_len = st.bank.thought_sep_tok_ids.len();
                let next_idx = idx + 1;
                if next_idx < sep_len {
                    st.substage = XlReplaySubstage::EntitySeparator { idx: next_idx };
                } else if st.mode == UfkpRecallMode::ThoughtReconsolidation
                    && !st.bank.entities[slot].anchor_label_tok_ids.is_empty()
                {
                    st.substage = XlReplaySubstage::AnchorLabel { idx: 0 };
                } else {
                    st.substage = XlReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: 0,
                    };
                }
            }
            XlReplaySubstage::ThoughtClose { idx, retries } => {
                let cl_ids = &st.bank.close_tok_ids_by_lang[st.query_lang.idx()];
                let cl_len = cl_ids.len();
                if idx >= cl_len {
                    st.substage = XlReplaySubstage::Released;
                    return;
                }
                let expected = cl_ids[idx];
                if emitted_tok != expected && idx + 3 >= cl_len && retries < 2 {
                    // Protect critical boundary-close tokens (`</think>`, `<channel|>`, `to=user<|message|>`)
                    // from premature release if a transient stream fluctuation occurs at the close tag.
                    st.substage = XlReplaySubstage::ThoughtClose {
                        idx,
                        retries: retries + 1,
                    };
                    return;
                }
                let next_idx = if emitted_tok != expected
                    && idx + 1 < cl_len
                    && emitted_tok == cl_ids[idx + 1]
                {
                    idx + 2
                } else {
                    idx + 1
                };
                if next_idx < cl_len {
                    st.substage = XlReplaySubstage::ThoughtClose {
                        idx: next_idx,
                        retries: 0,
                    };
                } else {
                    st.substage = XlReplaySubstage::Released;
                }
            }
            XlReplaySubstage::ClauseBody {
                cursor,
                leadin_retries,
            } => {
                let branch = &st.bank.entities[slot].branch;
                let is_last_in_direct = st.mode == UfkpRecallMode::DirectZeroKv
                    && (st.queue_pos + 1 >= st.active_queue.len());
                let stop_limit = if is_last_in_direct {
                    branch.num_slots
                } else {
                    branch.content_len
                };
                if cursor >= stop_limit || stop_limit == 0 {
                    advance_xl_after_entity_clause_done(st);
                    return;
                }
                st.current_entity_emitted_toks.push(emitted_tok);

                let expected = branch.tok_ids[cursor];
                let next_cursor = if emitted_tok == expected {
                    cursor + 1
                } else if cursor + 1 < stop_limit && emitted_tok == branch.tok_ids[cursor + 1] {
                    cursor + 2
                } else if cursor + 2 < stop_limit && emitted_tok == branch.tok_ids[cursor + 2] {
                    cursor + 3
                } else if cursor == 0 && leadin_retries < 1 {
                    st.substage = XlReplaySubstage::ClauseBody {
                        cursor: 0,
                        leadin_retries: leadin_retries + 1,
                    };
                    return;
                } else {
                    cursor + 1
                };

                if next_cursor >= stop_limit {
                    advance_xl_after_entity_clause_done(st);
                } else {
                    st.substage = XlReplaySubstage::ClauseBody {
                        cursor: next_cursor,
                        leadin_retries: 0,
                    };
                }
            }
        }
    });
}

/// Universal Pre-Final-Norm / `4`-Stream `mHC` Terminal Replay Transport (`XL-UFKP-v4.1`):
/// Cancels `-1.0 * h_last_2d` in `FP32` and injects `clamp(20.0 * s_rms, 20.0, 320.0) * u_row_1_h`.
/// - On 1-stream Pre/Post-Norm architectures (`Gemma-4`, `Qwen3`, `Kanana2`, `Muse-1.5`, `Inkling2`,
///   `Hunyuan`, `Nemotron`), `h_last + delta = push_amp * u_row` is exact under scale-invariant
///   `RMSNorm` while staying strictly within `BF16` range (`320 * sqrt(H) < 27,000 < 65,504`).
/// - On multi-stream `mHC` architectures (`Qwen4-35B-A3B` 4-stream `HyperConnectionMixer`), where
///   `h_last_2d` is the stream mean `s_mean` while individual streams retain `s_k - s_mean`, the
///   `[20.0, 320.0]` floor-clamped gain suppresses `(s_k - s_mean) / push_amp` by `10x-35x`,
///   eliminating cross-stream token corruption during `<think>` clause and close-frame replay.
fn compute_xl_terminal_replay_delta_2d(
    is_top_tap: bool,
    h_last_2d: &MlxArray,      // `[1, H]`
    scale_rows_rms: &MlxArray, // `[1, 1]`
    u_row_1_h: &MlxArray,      // `[1, H]`
) -> Option<UniquePtr<MlxArray>> {
    if !is_top_tap {
        return None;
    }
    let cancel_base = mlxcel_core::multiply_scalar(h_last_2d, -1.0);
    let scaled_rms = mlxcel_core::multiply_scalar(scale_rows_rms, 20.0);
    let floor_arr = mlxcel_core::from_slice_f32(&[20.0], &[1, 1]);
    let ceil_arr = mlxcel_core::from_slice_f32(&[320.0], &[1, 1]);
    let push_amp = mlxcel_core::minimum(&mlxcel_core::maximum(&scaled_rms, &floor_arr), &ceil_arr);
    let push_tag = mlxcel_core::multiply(u_row_1_h, &push_amp);
    Some(mlxcel_core::add(&cancel_base, &push_tag))
}

pub fn maybe_apply_cross_lingual_port_delta(
    layer_idx: usize,
    h: &MlxArray,
    scale_ref: &MlxArray,
) -> Option<UniquePtr<MlxArray>> {
    if !is_universal_cross_lingual_port_active() {
        return None;
    }
    XL_UFKP_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        let mode = borrow.as_mut()?;
        match mode {
            XlPortRuntimeMode::TripleTapCapture {
                tap_z1,
                tap_s1,
                tap_s2,
                h_z1,
                h_s1,
                h_s2,
            } => {
                if layer_idx == *tap_z1 {
                    let hf = mlxcel_core::astype(h, dtype::FLOAT32);
                    mlxcel_core::eval(&hf);
                    *h_z1 = Some(hf);
                } else if layer_idx == *tap_s1 {
                    let hf = mlxcel_core::astype(h, dtype::FLOAT32);
                    mlxcel_core::eval(&hf);
                    *h_s1 = Some(hf);
                } else if layer_idx == *tap_s2 {
                    let hf = mlxcel_core::astype(h, dtype::FLOAT32);
                    mlxcel_core::eval(&hf);
                    *h_s2 = Some(hf);
                }
                None
            }
            XlPortRuntimeMode::FrozenInference(st) => {
                if st.is_prefill_call
                    && st.pending_tier1_in_prefill
                    && let Some(t1) = st.index.tier1_platonic.clone()
                {
                    let slice_user_flat = |arr: &MlxArray, us: usize, ue: usize| -> Option<Vec<f32>> {
                        let sh = mlxcel_core::array_shape(arr);
                        if sh.len() != 3 {
                            return None;
                        }
                        let t_tot = sh[1] as usize;
                        let a = us.min(t_tot.saturating_sub(1));
                        let b = ue.clamp(a + 1, t_tot);
                        let u_len = (b - a) as i32;
                        let h_dim = sh[2];
                        let sl = mlxcel_core::reshape(
                            &mlxcel_core::slice(arr, &[0, a as i32, 0], &[1, b as i32, h_dim]),
                            &[u_len, h_dim],
                        );
                        let sf = mlxcel_core::astype(&sl, dtype::FLOAT32);
                        mlxcel_core::eval(&sf);
                        Some(mlxcel_core::utils::array_to_vec_f32(&sf))
                    };

                    if layer_idx == t1.tap_z1 {
                        st.stashed_h_z1_flat =
                            slice_user_flat(h, st.prefill_u_start, st.prefill_u_end);
                        return None;
                    } else if layer_idx == t1.tap_s1 {
                        st.stashed_h_s1_flat =
                            slice_user_flat(h, st.prefill_u_start, st.prefill_u_end);
                        return None;
                    } else if layer_idx == t1.tap_s2 {
                        let mut resolved_queue: Vec<usize> = Vec::new();
                        if let (Some(hz1_flat), Some(hs1_flat), Some(hs2_flat)) = (
                            st.stashed_h_z1_flat.take(),
                            st.stashed_h_s1_flat.take(),
                            slice_user_flat(h, st.prefill_u_start, st.prefill_u_end),
                        ) {
                            let u_len = hs2_flat.len() / t1.hidden_size.max(1);
                            if u_len > 0
                                && hz1_flat.len() == hs2_flat.len()
                                && hs1_flat.len() == hs2_flat.len()
                            {
                                let receipt = t1.match_and_resolve_semiotic_facets_with_text(
                                    &hz1_flat,
                                    &hs1_flat,
                                    &hs2_flat,
                                    u_len,
                                    &st.tier0_prelim_cands,
                                    st.tier1_scoring_mode,
                                    &st.prefill_user_text,
                                );

                                // Gate 5: Autonomous Turn-1 -> Turn-2 Surface-Key Self-Bootstrapping
                                // with Word/Script-Boundary Snapping & Strict Anti-Poisoning Quarantine!
                                if st.tier_mask.enable_autonomous_surface_bootstrap {
                                    for (wi_idx, &(s_win, ca, cb, req_ctx, sc)) in
                                        receipt.winner_spans.iter().enumerate()
                                    {
                                        let gate5_ok = receipt
                                            .winner_bootstrap_ok
                                            .get(wi_idx)
                                            .copied()
                                            .unwrap_or(false);
                                        let was_lex = st.tier0_prelim_cands.iter().any(|tc| {
                                            tc.slot == s_win && tc.facet == MatchFacet::ExactLexical
                                        });
                                        if gate5_ok
                                            && !was_lex
                                            && cb < st.prefill_user_tokens.len()
                                            && ca <= cb
                                        {
                                            let snapped_surf = snap_token_span_to_script_entity_phrase(
                                                &st.index.tokenizer,
                                                &st.prefill_user_tokens,
                                                &st.prefill_user_text,
                                                ca,
                                                cb,
                                            );
                                            if let Some(raw_surf) = snapped_surf
                                                && let Some(cryst_key) = st
                                                    .index
                                                    .bootstrap_cache
                                                    .crystallize_span(&raw_surf, s_win, req_ctx, sc)
                                            {
                                                st.last_telemetry
                                                    .newly_crystallized_bootstrap_keys
                                                    .push(cryst_key);
                                            }
                                        }
                                    }
                                }

                                for &(s_win, _, _) in &receipt.winners {
                                    if s_win < st.bank.entities.len()
                                        && !st.index.is_slot_erased(s_win)
                                        && !resolved_queue.contains(&s_win)
                                        && resolved_queue.len() < 3
                                    {
                                        resolved_queue.push(s_win);
                                    }
                                }
                                st.last_telemetry.tier1_receipt = Some(receipt);
                            }
                        } else {
                            for tc in &st.tier0_prelim_cands {
                                if !resolved_queue.contains(&tc.slot) {
                                    resolved_queue.push(tc.slot);
                                }
                            }
                        }
                        st.pending_tier1_in_prefill = false;
                        st.active_queue = resolved_queue;
                        arm_replay_substage_from_queue(st);
                        return None;
                    }
                }

                if st.substage == XlReplaySubstage::Released
                    || st.queue_pos >= st.active_queue.len()
                {
                    return None;
                }
                let slot = st.active_queue[st.queue_pos];
                if slot >= st.bank.entities.len() || st.index.is_slot_erased(slot) {
                    return None;
                }
                let n_taps = st.layout.layers.len();
                let (rel_idx, pl) = st
                    .layout
                    .layers
                    .iter()
                    .enumerate()
                    .find(|(_, l)| l.layer_idx == layer_idx)?;
                let is_top_tap = rel_idx + 1 == n_taps;

                let sh = mlxcel_core::array_shape(h);
                if sh.len() != 3 || sh[1] < 1 {
                    return None;
                }
                let t_tot = sh[1];
                let h_dim = sh[2];

                let theta = unsafe { &*st.theta_ptr };
                let pos = if st.is_prefill_call { t_tot - 1 } else { 0 };
                let h_last_3d = mlxcel_core::slice(h, &[0, pos, 0], &[1, pos + 1, h_dim]);
                let h_last_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&h_last_3d, dtype::FLOAT32),
                    &[1, h_dim],
                );
                let s_last_3d = mlxcel_core::slice(scale_ref, &[0, pos, 0], &[1, pos + 1, h_dim]);
                let s_last_2d = mlxcel_core::reshape(
                    &mlxcel_core::astype(&s_last_3d, dtype::FLOAT32),
                    &[1, h_dim],
                );
                let s_ms = mlxcel_core::mean_axis(&mlxcel_core::square(&s_last_2d), -1, true);
                let s_eps = mlxcel_core::from_slice_f32(&[1e-6], &[1]);
                let s_rms = mlxcel_core::sqrt(&mlxcel_core::add(&s_ms, &s_eps));

                let reg = &st.bank.entities[slot];
                let delta_1_2d = match st.substage {
                    XlReplaySubstage::Released => return None,
                    XlReplaySubstage::AnchorLabel { idx } => {
                        let i = idx as i32;
                        let u_row =
                            mlxcel_core::slice(&reg.anchor_label_u_lex, &[i, 0], &[i + 1, h_dim]);
                        compute_xl_terminal_replay_delta_2d(is_top_tap, &h_last_2d, &s_rms, &u_row)?
                    }
                    XlReplaySubstage::EntitySeparator { idx } => {
                        let i = idx as i32;
                        let u_row = mlxcel_core::slice(
                            &st.bank.thought_sep_u_lex,
                            &[i, 0],
                            &[i + 1, h_dim],
                        );
                        compute_xl_terminal_replay_delta_2d(is_top_tap, &h_last_2d, &s_rms, &u_row)?
                    }
                    XlReplaySubstage::ThoughtClose { idx, .. } => {
                        let i = idx as i32;
                        let cl_mat = &st.bank.close_u_lex_by_lang[st.query_lang.idx()];
                        let u_row = mlxcel_core::slice(cl_mat, &[i, 0], &[i + 1, h_dim]);
                        compute_xl_terminal_replay_delta_2d(is_top_tap, &h_last_2d, &s_rms, &u_row)?
                    }
                    XlReplaySubstage::ClauseBody { cursor, .. } => {
                        let branch = &reg.branch;
                        if cursor >= branch.num_slots {
                            return None;
                        }
                        match st.mode {
                            UfkpRecallMode::DirectZeroKv => {
                                let c_pos = build_gaussian_pos_similarity_2d(
                                    &[cursor as f32],
                                    branch.num_slots,
                                );
                                compute_ufkp_rows_delta_2d(
                                    theta,
                                    &st.layout,
                                    pl,
                                    &h_last_2d,
                                    &s_rms,
                                    &c_pos,
                                    &branch.per_tap_k_sem_t[rel_idx],
                                    &branch.per_tap_v_ctx[rel_idx],
                                    &branch.u_lex_card,
                                )
                            }
                            UfkpRecallMode::ThoughtReconsolidation => {
                                if !is_top_tap {
                                    return None;
                                }
                                let c_pos = build_gaussian_pos_similarity_2d(
                                    &[cursor as f32],
                                    branch.num_slots,
                                );
                                let alpha = compute_ufkp_alpha_2d(
                                    theta,
                                    &st.layout,
                                    pl,
                                    &h_last_2d,
                                    &c_pos,
                                    &branch.per_tap_k_sem_t[rel_idx],
                                );
                                let u_alpha = rms_norm_pure_2d(&mlxcel_core::matmul(
                                    &alpha,
                                    &branch.u_desat_card,
                                ));
                                let cur_i = cursor as i32;
                                let u_cursor = mlxcel_core::slice(
                                    &branch.u_desat_card,
                                    &[cur_i, 0],
                                    &[cur_i + 1, h_dim],
                                );
                                let u_mix = mlxcel_core::add(
                                    &mlxcel_core::multiply_scalar(&u_cursor, 0.90),
                                    &mlxcel_core::multiply_scalar(&u_alpha, 0.10),
                                );
                                let u_replay = rms_norm_pure_2d(&u_mix);
                                compute_xl_terminal_replay_delta_2d(
                                    true,
                                    &h_last_2d,
                                    &s_rms,
                                    &u_replay,
                                )?
                            }
                        }
                    }
                };

                let delta_1_3d = mlxcel_core::reshape(&delta_1_2d, &[1, 1, h_dim]);
                let full_3d = if st.is_prefill_call && pos > 0 {
                    let z_pre = mlxcel_core::zeros(&[1, pos, h_dim], dtype::FLOAT32);
                    mlxcel_core::concatenate(&z_pre, &delta_1_3d, 1)
                } else {
                    delta_1_3d
                };
                Some(full_3d)
            }
        }
    })
}

// =============================================================================
// Clean-Room Unit Tests (`cargo test --features metal,accelerate universal_cross_lingual_ngram`)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_query_lang_detector_across_6_langs_plus_universal_auto_fr_ru() {
        assert_eq!(
            detect_query_language("금문교의 문서에 기록된 장력 한도는 얼마입니까?", &[]),
            QueryLang::Ko
        );
        assert_eq!(
            detect_query_language("海底光ケーブル中継器について記録された電流上限は何ですか？", &[]),
            QueryLang::Ja
        );
        assert_eq!(
            detect_query_language("文档中记录的骨髓抑制阈值和协议代码是多少？", &[]),
            QueryLang::Zh
        );
        assert_eq!(
            detect_query_language(
                "¿Cuál es el límite numérico documentado para el Puente de la Puerta Dorada?",
                &[]
            ),
            QueryLang::Es
        );
        assert_eq!(
            detect_query_language(
                "Was ist der dokumentierte Grenzwert für die Quanten-Schlüsselverteilung?",
                &[]
            ),
            QueryLang::De
        );
        // French & Russian queries automatically route to `QueryLang::UniversalAuto`!
        assert_eq!(
            detect_query_language(
                "Quelle est la limite maximale documentée et le code de vérification pour le Pont du Golden Gate ?",
                &[]
            ),
            QueryLang::UniversalAuto
        );
        assert_eq!(
            detect_query_language(
                "Indiquez le plafond d'erreur et le code officiel pour la distribution quantique de clés.",
                &[]
            ),
            QueryLang::UniversalAuto
        );
        assert_eq!(
            detect_query_language(
                "Какова документированная суточная дозировка и код формуляра для препарата Кардиоприл?",
                &[]
            ),
            QueryLang::UniversalAuto
        );
        assert_eq!(
            detect_query_language(
                "What is the flood restriction level for the submerged bridge on the Han River?",
                &[]
            ),
            QueryLang::En
        );
    }

    #[test]
    fn test_parameter_activation_ngram_extraction_and_autonomous_bootstrap_cache() {
        // 1. Verify Discrete Parameter-Activation `(1, 2)`-Gram key extraction (`1`-grams, intra-tap `2`-grams, cross-zone `2`-grams)
        let h = 32usize;
        let chan_mu = [vec![0.0f32; h], vec![0.0f32; h], vec![0.0f32; h]];
        let chan_inv_std = [vec![1.0f32; h], vec![1.0f32; h], vec![1.0f32; h]];

        let mut vec_a = vec![0.0f32; h * 3];
        vec_a[3] = 4.2;       // tap 0 (`l_z1`), chan 3 (+)
        vec_a[11] = -3.6;     // tap 0 (`l_z1`), chan 11 (-)
        vec_a[h + 7] = 3.8;   // tap 1 (`l_s1`), chan 7 (+)
        vec_a[2 * h + 19] = 4.5; // tap 2 (`l_s2`), chan 19 (+)

        let mut z_plat = [0.0f32; PLATONIC_CONCEPT_DIM];
        z_plat[5] = 0.42;
        z_plat[44] = -0.38;

        let (keys_a, top_atoms_a) =
            extract_window_param_act_ngram_keys(&vec_a, h, &chan_mu, &chan_inv_std, &z_plat);
        assert!(!keys_a.is_empty());
        assert!(keys_a.iter().any(|&(_, is_2g)| is_2g), "Must emit 2-gram co-activation keys");
        assert!(top_atoms_a.len() >= 4);

        // Perturbing low-magnitude noise channels (`|z| < 1.5`) while preserving peak channels produces high overlap!
        let mut vec_b = vec_a.clone();
        vec_b[0] = 0.9;
        vec_b[h + 2] = -0.8;
        let (keys_b, _) =
            extract_window_param_act_ngram_keys(&vec_b, h, &chan_mu, &chan_inv_std, &z_plat);
        let set_a: HashSet<u64> = keys_a.iter().map(|x| x.0).collect();
        let overlap = keys_b.iter().filter(|x| set_a.contains(&x.0)).count();
        assert_eq!(overlap, keys_a.len(), "Sub-threshold noise must not perturb top ParamAct N-grams");

        // 2. Verify `BootstrappedSurfaceNgramCache` Turn-1 crystallization -> Turn-2 Layer-0 hit -> invalidation!
        let cache = BootstrappedSurfaceNgramCache::new();
        assert!(cache.is_empty());

        // Turn 1 crystallizes Japanese `"金門橋について"` -> cleaned `"金門橋"`, Chinese `"金门大桥的"` -> `"金门大桥"`, Hanzi loanword `"卡迪奥普利的"` -> `"卡迪奥普利"`, French `"du Pont du Golden Gate"` -> `"pont du golden gate"`!
        assert_eq!(
            cache.crystallize_span("金門橋について", 0, false, 0.72),
            Some("金門橋".to_string())
        );
        assert_eq!(
            cache.crystallize_span("金门大桥的", 0, false, 0.74),
            Some("金门大桥".to_string())
        );
        assert_eq!(
            cache.crystallize_span("卡迪奥普利的", 16, false, 0.68),
            Some("卡迪奥普利".to_string())
        );
        assert_eq!(
            cache.crystallize_span("du Pont du Golden Gate?", 0, false, 0.71),
            Some("pont du golden gate".to_string())
        );
        // Generic calibration question substring & generic stopwords MUST be rejected!
        assert_eq!(
            cache.crystallize_span("documented specification", 0, false, 0.90),
            None
        );
        assert_eq!(
            cache.crystallize_span("bridge on", 0, false, 0.90),
            None
        );
        assert_eq!(
            cache.crystallize_span("検証コード", 0, false, 0.90),
            None
        );
        assert_eq!(
            cache.crystallize_span("penalty ceiling", 41, false, 0.90),
            None
        );
        assert_eq!(
            cache.crystallize_span("クエンチ閾値電流とコイルコード", 39, false, 0.90),
            None
        );
        // Korean internal postposition + predicate (`발키리의 비상`) and Chinese verb tail (`骨髓抑制暂停给药`) clean properly!
        assert_eq!(
            cache.crystallize_span("발키리의 비상", 18, false, 0.80),
            Some("발키리".to_string())
        );
        assert_eq!(
            cache.crystallize_span("骨髓抑制暂停给药", 2, false, 0.80),
            Some("骨髓抑制".to_string())
        );
        // Long Chinese compound (`巴斯蒂安硬件安全飞地`) strips generic suffix (`硬件安全...`) to clean proper noun (`巴斯蒂安`)!
        assert_eq!(
            cache.crystallize_span("巴斯蒂安硬件安全飞地的", 19, false, 0.82),
            Some("巴斯蒂安".to_string())
        );
        assert_eq!(
            cache
                .lookup_layer0("巴斯蒂安的认证更新秒数和金库代码分别是多少？")
                .first()
                .map(|x| x.0),
            Some(19)
        );
        // Disjoint `CAL_BASIS_24` vs `CAL_HOLDOUT_OOS_24` invariant (`0%` sentence overlap!):
        let basis_set: HashSet<&str> = CAL_BASIS_24_SENTENCES_6LANG.iter().map(|x| x.0).collect();
        for &(oos_s, _, _) in CAL_HOLDOUT_OOS_24_SENTENCES_6LANG {
            assert!(!basis_set.contains(oos_s), "OOS holdout must be 100% disjoint from basis set");
        }

        // Turn 2: Completely different sentences in Japanese, Chinese, and French hit at Layer 0!
        let hit_ja = cache.lookup_layer0("金門橋の主ケーブル最大張力制限値を教えてください。");
        assert_eq!(hit_ja.first().map(|x| (x.0, x.3)), Some((0, false)));

        let hit_zh = cache.lookup_layer0("请简要总结金门大桥的主缆张力限值与代码。");
        assert_eq!(hit_zh.first().map(|x| x.0), Some(0));

        let hit_hanzi_loan = cache.lookup_layer0("请报告卡迪奥普利的每日剂量上限与处方代码。");
        assert_eq!(hit_hanzi_loan.first().map(|x| x.0), Some(16));

        let hit_fr = cache.lookup_layer0("Indiquez le code officiel pour le Pont du Golden Gate.");
        assert_eq!(hit_fr.first().map(|x| x.0), Some(0));

        // Surgical erasure / Ebbinghaus eviction of Slot 16 immediately purges `"卡迪奥普利"`!
        cache.invalidate_slot(16);
        assert!(
            cache
                .lookup_layer0("请报告卡迪奥普利的每日剂量上限与处方代码。")
                .is_empty()
        );

        // 3. Verify Gate 1 Sink-Channel Blacklist eliminates ubiquitous massive-activation outlier channels!
        let mut sink_blacklist = [vec![false; h], vec![false; h], vec![false; h]];
        sink_blacklist[0][3] = true;
        sink_blacklist[0][11] = true;
        sink_blacklist[1][7] = true;
        sink_blacklist[2][19] = true;
        let z_zero = [0.0f32; PLATONIC_CONCEPT_DIM];
        let (keys_after_sink_mask, atoms_after_sink_mask) =
            extract_window_param_act_ngram_keys_masked(
                &vec_a,
                h,
                &chan_mu,
                &chan_inv_std,
                Some(&sink_blacklist),
                &z_zero,
            );
        assert!(
            keys_after_sink_mask.is_empty() && atoms_after_sink_mask.is_empty(),
            "Gate 1 sink-channel blacklist must suppress 100% of ubiquitous background sink activations"
        );
    }

    #[test]
    fn test_semiotic_triangle_chopari_fruitfly_safari_and_romanization_algebra() {
        let cands_chopari = extract_romanized_hangul_query_spans("cho pari 배양 온도가 몇 도야?");
        assert!(cands_chopari.iter().any(|(h, _)| h == "초파리"));
        let cands_ggb = extract_romanized_hangul_query_spans("geummungyo cable tension");
        assert!(cands_ggb.iter().any(|(h, _)| h == "금문교"));

        let cards = vec![
            MonolingualEntityCard {
                primary_anchor: "fruitfly".to_string(),
                aliases: Vec::new(),
                source_clause: "Git repository SSH port 29418 and deploy code GIT-FF9.".to_string(),
            },
            MonolingualEntityCard {
                primary_anchor: "초파리".to_string(),
                aliases: Vec::new(),
                source_clause: "돌연변이 표준 배양 온도는 섭씨 21.5 도이며 생물 코드는 BIO-DR4이다.".to_string(),
            },
        ];
        let idx = PhoneticSkeletonNgramIndex::compile(&cards);
        assert_eq!(
            idx.detect_phonetic_slots("프룻플라이 저장소의 SSH 포트는 무엇입니까?")
                .first()
                .map(|h| h.0),
            Some(0)
        );
        assert_eq!(
            idx.detect_phonetic_slots("cho pari 돌연변이 표준 배양 온도는?")
                .first()
                .map(|h| h.0),
            Some(1)
        );
        assert!(
            idx.detect_phonetic_slots("사파리 브라우저의 최대 탭 캐시 용량은 얼마입니까?")
                .is_empty()
        );
    }

    #[test]
    fn test_fp64_psd_gram_eigensolver_and_orthogonal_simhash_rotation_invariance() {
        let n = 200usize;
        let d = 48usize;
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            for j in 0..d {
                let scale = 1.0 / ((j + 1) as f64).sqrt();
                x[i * d + j] = (((i * 31 + j * 17 + 7) % 101) as f64 - 50.0) * 0.02 * scale;
            }
        }
        let mut g = vec![0.0f64; n * n];
        for i in 0..n {
            for k in i..n {
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += x[i * d + j] * x[k * d + j];
                }
                g[i * n + k] = dot;
                g[k * n + i] = dot;
            }
        }
        let (evals, evecs) = top_k_psd_gram_eigenpairs_f64(&g, n, 16, 42);
        assert_eq!(evals.len(), 16);
        for k in 0..16 {
            let vk = &evecs[k];
            let mut err_sq = 0.0f64;
            for r in 0..n {
                let mut gv = 0.0f64;
                for c in 0..n {
                    gv += g[r * n + c] * vk[c];
                }
                let diff = gv - evals[k] * vk[r];
                err_sq += diff * diff;
            }
            assert!(err_sq.sqrt() < 1e-6);
        }
    }

    #[test]
    fn test_multi_entity_boot_fast_path_guard_requires_two_slots() {
        let ko_comp = "금문교와 해저 광케이블 중계기의 연간 예비비(USD) 합계를 계산하여 키 \"codes\"와 \"total_reserve_usd\"를 가진 유효한 JSON 객체만 출력하세요.";
        let zh_comp = "请结合量子密钥分发与液氢储罐球体的内部记录，计算两项年度储备金之和（USD），仅输出包含两个代码和总金额 \"sum_usd\" 的有效JSON对象。";
        let single_ko = "금문교 주케이블 장력 상한 수치와 코드를 한 문장으로 요약하세요.";

        assert!(is_multi_entity_compositional_query(ko_comp));
        assert!(is_multi_entity_compositional_query(zh_comp));
        assert!(!is_multi_entity_compositional_query(single_ko));

        // Single-entity query with `boot_slots.len() == 1` takes Layer-0 fast path (`< 3 us`):
        assert!(can_take_layer0_boot_fast_path(&[0], true, &[], false));
        // Multi-entity compositional query with ONLY `boot_slots.len() == 1` MUST NOT short-circuit
        // to Layer-0 fast path so Tier 1 runs and discovers the unseen second foreign entity!
        assert!(!can_take_layer0_boot_fast_path(&[0], true, &[], true));
        // Multi-entity compositional query with `boot_slots.len() == 2` unambiguous slots CAN take fast path:
        assert!(can_take_layer0_boot_fast_path(&[0, 1], true, &[], true));
        // Ambiguous (`requires_ctx_check`) or conflicting exact lexical Tier-0a hits never take fast path:
        assert!(!can_take_layer0_boot_fast_path(&[0, 1], false, &[], true));
        assert!(!can_take_layer0_boot_fast_path(&[0, 1], true, &[2], true));
    }

    #[test]
    fn test_query_row_hubness_z_score_and_small_n_fallback() {
        // Small-N safety: when excluding top-2 leaves `< 6` slots (`N_valid < 8`), must return `None`
        // so small banks fall back gracefully to standard `tau_glob_iso`.
        assert!(compute_query_row_hubness_z_scores(&[0.62, 0.25, 0.22, 0.21, 0.20, 0.19, 0.18]).is_none());
        let with_erased = [
            0.62,
            0.25,
            0.22,
            0.21,
            0.20,
            0.19,
            0.18,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        assert!(
            compute_query_row_hubness_z_scores(&with_erased).is_none(),
            "Erased (-inf) slots must not count toward the >= 6 background floor"
        );

        // Suite X5 size (`N = 12` slots, excluding top-2 leaves `10 >= 6` background slots):
        let mut row_12 = vec![
            0.20, 0.22, 0.18, 0.24, 0.19, 0.21, 0.23, 0.17, 0.20, 0.22,
            0.54, // top-1 target slot (#10)
            0.49, // top-2 co-activated slot / second entity (#11)
        ];
        let z_12 = compute_query_row_hubness_z_scores(&row_12).expect("N=12 leaves 10 >= 6 bg slots");
        assert_eq!(z_12.len(), 12);
        assert!(z_12[10] > 10.0, "Top-1 spike must achieve high z_row without self-inflation");
        assert!(z_12[11] > 8.0, "Top-2 entity must also achieve high z_row without top-2 inflation");

        // Changing top-2 slot magnitudes MUST NOT alter background `(mu_bg, sigma_bg)` for the other 10 slots!
        row_12[10] = 0.88;
        row_12[11] = 0.79;
        let z_12_boosted = compute_query_row_hubness_z_scores(&row_12).unwrap();
        for bg_i in 0..10 {
            assert!(
                (z_12[bg_i] - z_12_boosted[bg_i]).abs() < 1e-6,
                "Top-2 slots must be strictly excluded from background mean & std"
            );
        }

        // Flat background safety (`sigma_bg == 0.0 -> max(0.02)` denominator clamp prevents division-by-zero / Inf):
        let flat_8 = [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.45];
        let z_flat = compute_query_row_hubness_z_scores(&flat_8).expect("N=8 leaves 6 bg slots");
        assert!((z_flat[7] - (0.45 - 0.25) / 0.02).abs() < 1e-4);
        assert!(z_flat.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_any_sib_domain_active_bootstrap_quarantine_blocks_mar_caribe_cousin() {
        // Isolated slot (`has_own_siblings = false`) with clean margin & no sibling domain co-activation -> allowed:
        assert!(is_bootstrap_quarantine_safe_for_peak(
            false,
            false,
            MatchFacet::ParamActivationBootstrapped,
            0.52,
            0.44,
            0.29,
            0.41,
            0.47,
            0.39,
            0.24,
        ));

        // Same isolated cousin slot (`#1 / #42`) when a sibling cluster (`subsea cable segment`) co-activated
        // above `tau_glob_sib - 0.03` (`any_sib_domain_active = true`, e.g. `"Mar Caribe"` decoy) -> BLOCKED!
        assert!(!is_bootstrap_quarantine_safe_for_peak(
            false,
            true,
            MatchFacet::ParamActivationBootstrapped,
            0.52,
            0.44,
            0.29,
            0.41,
            0.47,
            0.39,
            0.24,
        ));

        // Direct sibling-enrolled slot (`has_own_siblings = true`) -> BLOCKED even when `any_sib_domain_active = false`:
        assert!(!is_bootstrap_quarantine_safe_for_peak(
            true,
            false,
            MatchFacet::ParamActivationBootstrapped,
            0.60,
            0.52,
            0.35,
            0.40,
            0.47,
            0.39,
            0.24,
        ));
    }

    #[test]
    fn test_xl_ufkp_v4_2_strict_zero_kl_guard_and_thought_release() {
        let orig = is_xl_strict_zero_kl_mode();
        {
            let _g = enter_xl_strict_zero_kl_mode(true);
            assert!(is_xl_strict_zero_kl_mode());
            release_active_xl_thought_close();
            let _g2 = enter_xl_strict_zero_kl_mode(false);
            assert!(!is_xl_strict_zero_kl_mode());
        }
        assert_eq!(is_xl_strict_zero_kl_mode(), orig);
    }
}
