// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! W3C RDF/OWL Turtle (`.ttl`) Ontology Compiler into External N-Gram Latent Memory
//! (`Method A0`, `Method A`, `Method B` Two-Tier TBox-RAM + ABox-POSIX-`mmap`, and
//! `Method C0/C1` Graph-Subspace / Micro-LoRA `ResidualGatedConv` N-Gram Embedding Tables).
//!
//! Bridges structured semantic ontologies (`.ttl` RDF/RDFS/OWL/SKOS triples) directly into
//! frozen Transformer latent representations with **zero runtime prompt text splicing**:
//! - **Method A0 (`OpaqueRawIriTtlKv`)**: Naive baseline compiling raw Turtle IRI blocks
//!   without `rdfs:label` verbalization, multi-alias `skos:altLabel` triggers, or RDFS graph closure.
//! - **Method A (`SubjectStarVerbalized4BitKv`)**: Groups triples into subject-centric star
//!   subgraphs, verbalizes IRIs via bilingual `rdfs:label` / `skos:prefLabel`, registers all
//!   `skos:altLabel` / `owl:sameAs` synonyms as disjunctive virtual N-gram triggers (`0` duplicate
//!   KV slabs, `0` pooled-threshold dilution), compiles explicit IRI `rdf:type` + `rdfs:subClassOf*`
//!   + `ObjectProperty` depth-`3` transitive graph closure into `outgoing_links`, and applies
//!   inherited `owl:disjointWith` contrastive half-space deprojection to `L_embed` context keys.
//! - **Method B (`TwoTierTboxRamAboxMmapKv`)**: Retains compact TBox schema/rule classes (`owl:Class`,
//!   `rdfs:subClassOf` targets) resident in RAM while serializing bulk ABox individual `4-bit`
//!   PolarQuant slabs into a binary file mapped via POSIX `libc::mmap`, paging in only latched ABox
//!   slots on demand in sub-millisecond time.
//! - **Method C (`C0` Universal `0`-Step Graph-Subspace Ridge & `C1` Cached-Trunk Micro-LoRA VJP
//!   `ResidualGatedConv`)**: Encodes ontology node + inherited TBox relational shifts directly into
//!   an external `3`-key N-gram additive residual embedding table (`[e_2 || e_3 || e_4] -> W_K, W_V
//!   -> Smooth Signed-Sqrt Gate -> ShortConv`) with `0` prepended KV cache tokens.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel_core::cache::turbo::TurboQuantParams;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::{Deserialize, Serialize};

use crate::LoadedModel;
use crate::models::gemma4::Gemma4Wrapper;
use crate::tokenizer::MlxcelTokenizer;

use super::external_engram::{
    CompressedLayerKv, EngramRecallConfig, EngramZonePolicy, ExternalEngramSidecar,
    KvSlotCompression, MASK_CHAR_CORE, MASK_CHAR_PEAK, MASK_SUB_CORE, MASK_SUB_PEAK,
    ResidualEngramLayerBlock, ResidualGatedConvEngram, SlotMmapBacking, SlotRecallThresholds,
    ThreeKeyPrimeHasher, TrainBlockLayout, TrainResidualHookCtx, anchor_clean_spans,
    anchor_clean_spans_with_core_votes, compile_universal_zone_kv_engram_with_recall_config,
    detect_boundary_tokens, set_train_residual_hook, splitmix64,
};
use super::gemma4_ngram_ple::{Gemma4FactPair, render_gemma4_chat_parts};
use super::layer_embed::capture_all_layers_in_memory;
use super::ple_trainer::AutogradGuard;

const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const RDFS_NS: &str = "http://www.w3.org/2000/01/rdf-schema#";
const OWL_NS: &str = "http://www.w3.org/2002/07/owl#";
const SKOS_NS: &str = "http://www.w3.org/2004/02/skos/core#";

const IRI_RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const IRI_RDFS_LABEL: &str = "http://www.w3.org/2000/01/rdf-schema#label";
const IRI_RDFS_COMMENT: &str = "http://www.w3.org/2000/01/rdf-schema#comment";
const IRI_RDFS_SUBCLASS_OF: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";
const IRI_RDFS_CLASS: &str = "http://www.w3.org/2000/01/rdf-schema#Class";
const IRI_OWL_CLASS: &str = "http://www.w3.org/2002/07/owl#Class";
const IRI_OWL_NAMED_INDIVIDUAL: &str = "http://www.w3.org/2002/07/owl#NamedIndividual";
const IRI_OWL_SAME_AS: &str = "http://www.w3.org/2002/07/owl#sameAs";
const IRI_OWL_EQUIV_CLASS: &str = "http://www.w3.org/2002/07/owl#equivalentClass";
const IRI_OWL_DISJOINT_WITH: &str = "http://www.w3.org/2002/07/owl#disjointWith";
const IRI_SKOS_PREF_LABEL: &str = "http://www.w3.org/2004/02/skos/core#prefLabel";
const IRI_SKOS_ALT_LABEL: &str = "http://www.w3.org/2004/02/skos/core#altLabel";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RdfObject {
    Iri(String),
    Literal {
        value: String,
        lang: Option<String>,
        datatype: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RdfTriple {
    pub subject: String,
    pub predicate: String,
    pub object: RdfObject,
    pub raw_turtle_line: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtlSubjectNode {
    pub iri: String,
    pub curie_or_local: String,
    pub is_tbox: bool,
    pub primary_labels: Vec<(String, Option<String>)>,
    pub alt_labels: Vec<String>,
    pub comments: Vec<String>,
    pub rdf_types: Vec<String>,
    pub subclass_of: Vec<String>,
    pub same_as: Vec<String>,
    pub disjoint_with: Vec<String>,
    pub object_relations: Vec<(String, String)>,
    pub datatype_properties: Vec<(String, String)>,
    pub raw_turtle_block: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtlOntologyGraph {
    pub prefixes: BTreeMap<String, String>,
    pub triples: Vec<RdfTriple>,
    pub nodes: Vec<TtlSubjectNode>,
    pub iri_to_index: HashMap<String, usize>,
    pub tbox_count: usize,
    pub abox_count: usize,
}

#[derive(Debug, Clone)]
enum TtlToken {
    DirectivePrefix,
    Dot,
    Semicolon,
    Comma,
    KwA,
    IriRef(String),
    PName(String, String),
    Literal {
        value: String,
        lang: Option<String>,
        datatype: Option<String>,
    },
}

fn tokenize_turtle(src: &str) -> Result<Vec<TtlToken>> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < n {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '#' {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == ';' {
            out.push(TtlToken::Semicolon);
            i += 1;
            continue;
        }
        if c == ',' {
            out.push(TtlToken::Comma);
            i += 1;
            continue;
        }
        if c == '.' {
            out.push(TtlToken::Dot);
            i += 1;
            continue;
        }
        if c == '@' {
            let start = i + 1;
            i += 1;
            while i < n && (chars[i].is_ascii_alphabetic() || chars[i] == '-') {
                i += 1;
            }
            let kw: String = chars[start..i].iter().collect();
            if kw.eq_ignore_ascii_case("prefix") {
                out.push(TtlToken::DirectivePrefix);
                continue;
            } else {
                bail!("Unsupported @directive '@{kw}' in Turtle input");
            }
        }
        if c == '<' {
            let start = i + 1;
            i += 1;
            while i < n && chars[i] != '>' {
                i += 1;
            }
            if i >= n {
                bail!("Unterminated <IRI> in Turtle input");
            }
            let iri: String = chars[start..i].iter().collect();
            i += 1;
            out.push(TtlToken::IriRef(iri));
            continue;
        }
        if c == '"' {
            let triple_quote = i + 2 < n && chars[i + 1] == '"' && chars[i + 2] == '"';
            let mut val = String::new();
            if triple_quote {
                i += 3;
                while i + 2 < n && !(chars[i] == '"' && chars[i + 1] == '"' && chars[i + 2] == '"')
                {
                    if chars[i] == '\\' && i + 1 < n {
                        i += 1;
                        match chars[i] {
                            'n' => val.push('\n'),
                            't' => val.push('\t'),
                            'r' => val.push('\r'),
                            other => val.push(other),
                        }
                    } else {
                        val.push(chars[i]);
                    }
                    i += 1;
                }
                i = (i + 3).min(n);
            } else {
                i += 1;
                while i < n && chars[i] != '"' {
                    if chars[i] == '\\' && i + 1 < n {
                        i += 1;
                        match chars[i] {
                            'n' => val.push('\n'),
                            't' => val.push('\t'),
                            'r' => val.push('\r'),
                            other => val.push(other),
                        }
                    } else {
                        val.push(chars[i]);
                    }
                    i += 1;
                }
                if i >= n {
                    bail!("Unterminated string literal in Turtle input");
                }
                i += 1;
            }
            let mut lang = None;
            let mut datatype = None;
            if i < n && chars[i] == '@' {
                i += 1;
                let ls = i;
                while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '-') {
                    i += 1;
                }
                lang = Some(chars[ls..i].iter().collect());
            } else if i + 1 < n && chars[i] == '^' && chars[i + 1] == '^' {
                i += 2;
                if i < n && chars[i] == '<' {
                    i += 1;
                    let ds = i;
                    while i < n && chars[i] != '>' {
                        i += 1;
                    }
                    datatype = Some(chars[ds..i].iter().collect());
                    i = (i + 1).min(n);
                } else {
                    let ds = i;
                    while i < n
                        && !chars[i].is_whitespace()
                        && !matches!(chars[i], ';' | ',' | '.' | '#')
                    {
                        i += 1;
                    }
                    datatype = Some(chars[ds..i].iter().collect());
                }
            }
            out.push(TtlToken::Literal {
                value: val,
                lang,
                datatype,
            });
            continue;
        }

        // Unquoted token: `PREFIX`, `a`, numeric literal, or `pfx:localName`
        let start = i;
        while i < n
            && !chars[i].is_whitespace()
            && !matches!(chars[i], ';' | ',' | '<' | '>' | '"' | '#')
        {
            if chars[i] == '.' {
                let next_is_boundary = i + 1 >= n
                    || chars[i + 1].is_whitespace()
                    || matches!(chars[i + 1], ';' | ',' | '#');
                if next_is_boundary {
                    break;
                }
            }
            i += 1;
        }
        let word: String = chars[start..i].iter().collect();
        if word.is_empty() {
            i += 1;
            continue;
        }
        if word.eq_ignore_ascii_case("PREFIX") {
            out.push(TtlToken::DirectivePrefix);
        } else if word == "a" {
            out.push(TtlToken::KwA);
        } else if let Some(colon_pos) = word.find(':') {
            let pfx = word[..colon_pos].to_string();
            let loc = word[colon_pos + 1..].to_string();
            out.push(TtlToken::PName(pfx, loc));
        } else {
            // Bare numeric/boolean literal
            out.push(TtlToken::Literal {
                value: word,
                lang: None,
                datatype: None,
            });
        }
    }

    Ok(out)
}

fn humanize_local_name(local: &str) -> String {
    let mut out = String::with_capacity(local.len() + 4);
    let chars: Vec<char> = local.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '_' || ch == '-' {
            out.push(' ');
            continue;
        }
        if idx > 0
            && ch.is_ascii_uppercase()
            && (chars[idx - 1].is_ascii_lowercase()
                || (idx + 1 < chars.len()
                    && chars[idx - 1].is_ascii_uppercase()
                    && chars[idx + 1].is_ascii_lowercase()))
        {
            out.push(' ');
        }
        out.push(ch);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn short_curie(iri: &str, prefixes: &BTreeMap<String, String>) -> String {
    for (pfx, ns) in prefixes {
        if let Some(rest) = iri.strip_prefix(ns.as_str())
            && !rest.is_empty()
        {
            return if pfx.is_empty() {
                format!(":{rest}")
            } else {
                format!("{pfx}:{rest}")
            };
        }
    }
    if let Some(pos) = iri.rfind(['#', '/']) {
        iri[pos + 1..].to_string()
    } else {
        iri.to_string()
    }
}

fn local_fragment(iri: &str) -> &str {
    if let Some(pos) = iri.rfind(['#', '/']) {
        &iri[pos + 1..]
    } else {
        iri
    }
}

/// Parse a W3C Turtle (`.ttl`) ontology string into a structured `TtlOntologyGraph`,
/// automatically partitioning TBox schema/rule classes vs. ABox individuals.
pub fn parse_turtle_ontology(src: &str) -> Result<TtlOntologyGraph> {
    let mut prefixes: BTreeMap<String, String> = BTreeMap::new();
    prefixes.insert("rdf".to_string(), RDF_NS.to_string());
    prefixes.insert("rdfs".to_string(), RDFS_NS.to_string());
    prefixes.insert("owl".to_string(), OWL_NS.to_string());
    prefixes.insert("skos".to_string(), SKOS_NS.to_string());

    let tokens = tokenize_turtle(src)?;
    let mut pos = 0usize;
    let mut triples = Vec::new();

    let resolve_term_iri =
        |tok: &TtlToken, pmap: &BTreeMap<String, String>| -> Result<String> {
            match tok {
                TtlToken::IriRef(u) => Ok(u.clone()),
                TtlToken::KwA => Ok(IRI_RDF_TYPE.to_string()),
                TtlToken::PName(pfx, loc) => {
                    let ns = pmap
                        .get(pfx)
                        .ok_or_else(|| anyhow::anyhow!("Undefined Turtle prefix '{pfx}:'"))?;
                    Ok(format!("{ns}{loc}"))
                }
                other => bail!("Expected IRI or CURIE in Turtle, found {other:?}"),
            }
        };

    while pos < tokens.len() {
        match &tokens[pos] {
            TtlToken::DirectivePrefix => {
                pos += 1;
                if pos + 1 >= tokens.len() {
                    bail!("Incomplete @prefix directive");
                }
                let pfx_name = match &tokens[pos] {
                    TtlToken::PName(p, loc) if loc.is_empty() => p.clone(),
                    other => bail!("Expected prefix label `foo:` after @prefix, got {other:?}"),
                };
                pos += 1;
                let ns_uri = match &tokens[pos] {
                    TtlToken::IriRef(u) => u.clone(),
                    other => bail!("Expected <namespace> in @prefix, got {other:?}"),
                };
                pos += 1;
                if pos < tokens.len() && matches!(tokens[pos], TtlToken::Dot) {
                    pos += 1;
                }
                prefixes.insert(pfx_name, ns_uri);
            }
            TtlToken::Dot => {
                pos += 1;
            }
            _ => {
                let subj = resolve_term_iri(&tokens[pos], &prefixes)?;
                pos += 1;
                while pos < tokens.len() && !matches!(tokens[pos], TtlToken::Dot) {
                    let pred = resolve_term_iri(&tokens[pos], &prefixes)?;
                    pos += 1;
                    loop {
                        if pos >= tokens.len() {
                            bail!("Unexpected EOF expecting RDF object for {subj}");
                        }
                        let (obj, raw_obj) = match &tokens[pos] {
                            TtlToken::Literal {
                                value,
                                lang,
                                datatype,
                            } => {
                                let dt_full = datatype.as_ref().map(|dt| {
                                    if let Some(cpos) = dt.find(':') {
                                        let p = &dt[..cpos];
                                        let l = &dt[cpos + 1..];
                                        if let Some(ns) = prefixes.get(p) {
                                            return format!("{ns}{l}");
                                        }
                                    }
                                    dt.clone()
                                });
                                let r_str = if let Some(lg) = lang {
                                    format!("\"{value}\"@{lg}")
                                } else {
                                    format!("\"{value}\"")
                                };
                                (
                                    RdfObject::Literal {
                                        value: value.clone(),
                                        lang: lang.clone(),
                                        datatype: dt_full,
                                    },
                                    r_str,
                                )
                            }
                            other => {
                                let iri = resolve_term_iri(other, &prefixes)?;
                                let cur = short_curie(&iri, &prefixes);
                                (RdfObject::Iri(iri), cur)
                            }
                        };
                        pos += 1;
                        let raw_line = format!(
                            "{} {} {} .",
                            short_curie(&subj, &prefixes),
                            short_curie(&pred, &prefixes),
                            raw_obj
                        );
                        triples.push(RdfTriple {
                            subject: subj.clone(),
                            predicate: pred.clone(),
                            object: obj,
                            raw_turtle_line: raw_line,
                        });

                        if pos < tokens.len() && matches!(tokens[pos], TtlToken::Comma) {
                            pos += 1;
                        } else {
                            break;
                        }
                    }

                    if pos < tokens.len() && matches!(tokens[pos], TtlToken::Semicolon) {
                        pos += 1;
                        // Trailing `; .` is legal in W3C Turtle!
                        if pos < tokens.len() && matches!(tokens[pos], TtlToken::Dot) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if pos < tokens.len() && matches!(tokens[pos], TtlToken::Dot) {
                    pos += 1;
                }
            }
        }
    }

    // Identify TBox IRIs: explicit `owl:Class` / `rdfs:Class`, or subjects/targets of `rdfs:subClassOf` / `owl:equivalentClass`.
    let mut tbox_iris: HashSet<String> = HashSet::new();
    let mut ordered_subjects: Vec<String> = Vec::new();
    let mut seen_subj: HashSet<String> = HashSet::new();

    for t in &triples {
        if seen_subj.insert(t.subject.clone()) {
            ordered_subjects.push(t.subject.clone());
        }
        if t.predicate == IRI_RDF_TYPE
            && let RdfObject::Iri(ref ty) = t.object
            && (ty == IRI_OWL_CLASS || ty == IRI_RDFS_CLASS)
        {
            tbox_iris.insert(t.subject.clone());
        }
        if (t.predicate == IRI_RDFS_SUBCLASS_OF || t.predicate == IRI_OWL_EQUIV_CLASS)
            && let RdfObject::Iri(ref target) = t.object
        {
            tbox_iris.insert(t.subject.clone());
            tbox_iris.insert(target.clone());
        }
    }

    let mut iri_to_index: HashMap<String, usize> = HashMap::with_capacity(ordered_subjects.len());
    let mut nodes: Vec<TtlSubjectNode> = Vec::with_capacity(ordered_subjects.len());
    for (idx, iri) in ordered_subjects.iter().enumerate() {
        iri_to_index.insert(iri.clone(), idx);
        nodes.push(TtlSubjectNode {
            iri: iri.clone(),
            curie_or_local: short_curie(iri, &prefixes),
            is_tbox: tbox_iris.contains(iri),
            primary_labels: Vec::new(),
            alt_labels: Vec::new(),
            comments: Vec::new(),
            rdf_types: Vec::new(),
            subclass_of: Vec::new(),
            same_as: Vec::new(),
            disjoint_with: Vec::new(),
            object_relations: Vec::new(),
            datatype_properties: Vec::new(),
            raw_turtle_block: String::new(),
        });
    }

    for t in &triples {
        let Some(&idx) = iri_to_index.get(&t.subject) else {
            continue;
        };
        let node = &mut nodes[idx];
        if !node.raw_turtle_block.is_empty() {
            node.raw_turtle_block.push(' ');
        }
        node.raw_turtle_block.push_str(&t.raw_turtle_line);

        match (t.predicate.as_str(), &t.object) {
            (IRI_RDFS_LABEL | IRI_SKOS_PREF_LABEL, RdfObject::Literal { value, lang, .. }) => {
                let v = value.trim().to_string();
                if !v.is_empty() && !node.primary_labels.iter().any(|(x, _)| x == &v) {
                    node.primary_labels.push((v, lang.clone()));
                }
            }
            (IRI_SKOS_ALT_LABEL, RdfObject::Literal { value, .. }) => {
                let v = value.trim().to_string();
                if !v.is_empty() && !node.alt_labels.contains(&v) {
                    node.alt_labels.push(v);
                }
            }
            (IRI_RDFS_COMMENT, RdfObject::Literal { value, .. }) => {
                let v = value.trim().to_string();
                if !v.is_empty() {
                    node.comments.push(v);
                }
            }
            (IRI_RDF_TYPE, RdfObject::Iri(ty)) => {
                if ty != IRI_OWL_CLASS && ty != IRI_RDFS_CLASS && ty != IRI_OWL_NAMED_INDIVIDUAL {
                    node.rdf_types.push(ty.clone());
                }
            }
            (IRI_RDFS_SUBCLASS_OF | IRI_OWL_EQUIV_CLASS, RdfObject::Iri(parent)) => {
                if !node.subclass_of.contains(parent) {
                    node.subclass_of.push(parent.clone());
                }
            }
            (IRI_OWL_SAME_AS, RdfObject::Iri(peer)) => {
                node.same_as.push(peer.clone());
            }
            (IRI_OWL_SAME_AS, RdfObject::Literal { value, .. }) => {
                let v = value.trim().to_string();
                if !v.is_empty() && !node.alt_labels.contains(&v) {
                    node.alt_labels.push(v);
                }
            }
            (IRI_OWL_DISJOINT_WITH, RdfObject::Iri(peer)) => {
                if !node.disjoint_with.contains(peer) {
                    node.disjoint_with.push(peer.clone());
                }
            }
            (_, RdfObject::Iri(target_iri)) => {
                node.object_relations
                    .push((t.predicate.clone(), target_iri.clone()));
            }
            (_, RdfObject::Literal { value, .. }) => {
                node.datatype_properties
                    .push((t.predicate.clone(), value.trim().to_string()));
            }
        }
    }

    // Symmetrize `owl:disjointWith` on explicitly declared pairs
    let n_nodes = nodes.len();
    let mut extra_disjoint: Vec<(usize, String)> = Vec::new();
    for idx in 0..n_nodes {
        let my_iri = nodes[idx].iri.clone();
        for peer_iri in &nodes[idx].disjoint_with {
            if let Some(&peer_idx) = iri_to_index.get(peer_iri) {
                extra_disjoint.push((peer_idx, my_iri.clone()));
            }
        }
    }
    for (peer_idx, my_iri) in extra_disjoint {
        if !nodes[peer_idx].disjoint_with.contains(&my_iri) {
            nodes[peer_idx].disjoint_with.push(my_iri);
        }
    }

    let tbox_count = nodes.iter().filter(|n| n.is_tbox).count();
    let abox_count = nodes.len() - tbox_count;

    Ok(TtlOntologyGraph {
        prefixes,
        triples,
        nodes,
        iri_to_index,
        tbox_count,
        abox_count,
    })
}

impl TtlOntologyGraph {
    /// Human-readable bilingual display name for any IRI (`"English / 한국어"` when available).
    pub fn display_label(&self, iri: &str) -> String {
        if let Some(&idx) = self.iri_to_index.get(iri) {
            let node = &self.nodes[idx];
            if !node.primary_labels.is_empty() {
                let mut parts: Vec<String> = Vec::new();
                for (lbl, _) in &node.primary_labels {
                    if !parts.contains(lbl) && parts.len() < 2 {
                        parts.push(lbl.clone());
                    }
                }
                return parts.join(" / ");
            }
        }
        humanize_local_name(local_fragment(iri))
    }

    /// Collect all TBox ancestor node indices (`rdf:type` -> `rdfs:subClassOf*`) up to `max_depth`.
    pub fn tbox_ancestors(&self, node_idx: usize, max_depth: usize) -> Vec<usize> {
        let mut visited: HashSet<usize> = HashSet::new();
        visited.insert(node_idx);
        let mut out = Vec::new();
        let mut q: VecDeque<(usize, usize)> = VecDeque::new();

        let seed_iris = self.nodes[node_idx]
            .rdf_types
            .iter()
            .chain(self.nodes[node_idx].subclass_of.iter());
        for p_iri in seed_iris {
            if let Some(&p_idx) = self.iri_to_index.get(p_iri)
                && visited.insert(p_idx)
            {
                out.push(p_idx);
                q.push_back((p_idx, 1));
            }
        }
        while let Some((cur, depth)) = q.pop_front() {
            if depth >= max_depth {
                continue;
            }
            for sup_iri in &self.nodes[cur].subclass_of {
                if let Some(&sup_idx) = self.iri_to_index.get(sup_iri)
                    && visited.insert(sup_idx)
                {
                    out.push(sup_idx);
                    q.push_back((sup_idx, depth + 1));
                }
            }
        }
        out
    }

    /// Collect explicit multi-hop IRI links (`TBox` ancestors + `ObjectProperty` target nodes)
    /// for `outgoing_links[node_idx]`.
    pub fn explicit_graph_links(&self, node_idx: usize, max_tbox_depth: usize) -> Vec<usize> {
        let mut out = Vec::new();
        // Direct ObjectProperty targets first (1-hop ABox->ABox relational links), then TBox ancestor chain
        for (_, target_iri) in &self.nodes[node_idx].object_relations {
            if let Some(&t_idx) = self.iri_to_index.get(target_iri)
                && t_idx != node_idx
                && !out.contains(&t_idx)
            {
                out.push(t_idx);
            }
        }
        for anc_idx in self.tbox_ancestors(node_idx, max_tbox_depth) {
            if !out.contains(&anc_idx) {
                out.push(anc_idx);
            }
        }
        out
    }

    /// Compute inherited `owl:disjointWith` peer indices for every node:
    /// two nodes `i != j` are disjoint if `( {i} U Ancestors(i) )` and `( {j} U Ancestors(j) )`
    /// contain any declared `owl:disjointWith` pair!
    pub fn inherited_disjoint_peers(&self) -> Vec<Vec<usize>> {
        let n = self.nodes.len();
        let mut lineage_sets: Vec<HashSet<usize>> = Vec::with_capacity(n);
        for idx in 0..n {
            let mut s: HashSet<usize> = self.tbox_ancestors(idx, 5).into_iter().collect();
            s.insert(idx);
            lineage_sets.push(s);
        }

        let mut direct_disjoint_pairs: Vec<(usize, usize)> = Vec::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            for peer_iri in &node.disjoint_with {
                if let Some(&p_idx) = self.iri_to_index.get(peer_iri)
                    && idx != p_idx
                {
                    direct_disjoint_pairs.push((idx, p_idx));
                }
            }
        }

        let mut peers = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 1)..n {
                let is_disj = direct_disjoint_pairs.iter().any(|&(a, b)| {
                    (lineage_sets[i].contains(&a) && lineage_sets[j].contains(&b))
                        || (lineage_sets[i].contains(&b) && lineage_sets[j].contains(&a))
                });
                if is_disj {
                    peers[i].push(j);
                    peers[j].push(i);
                }
            }
        }
        peers
    }

    /// Collect all surface trigger aliases (`rdfs:label`, `skos:prefLabel`, `skos:altLabel`,
    /// `owl:sameAs` fragments, and readable non-opaque local names) for node `idx`.
    pub fn collect_aliases(&self, idx: usize) -> Vec<String> {
        let node = &self.nodes[idx];
        let mut aliases: Vec<String> = Vec::new();
        let mut push_uniq = |s: String| {
            let t = s.trim();
            if t.len() >= 2 && !aliases.iter().any(|a| a.eq_ignore_ascii_case(t)) {
                aliases.push(t.to_string());
            }
        };

        for (lbl, _) in &node.primary_labels {
            push_uniq(lbl.clone());
        }
        for alt in &node.alt_labels {
            push_uniq(alt.clone());
        }
        for same in &node.same_as {
            push_uniq(humanize_local_name(local_fragment(same)));
        }
        let loc = local_fragment(&node.iri);
        push_uniq(loc.to_string());
        let hum = humanize_local_name(loc);
        push_uniq(hum);
        aliases
    }

    /// Verbalize ONLY node `idx`'s own 1-hop star subgraph (resolving IRI predicates & IRI object
    /// names via `display_label`, WITHOUT copying ancestor TBox axioms into ABox text so multi-hop
    /// `rdfs:subClassOf` inheritance genuinely relies on runtime TBox+ABox KV co-latching!).
    pub fn verbalize_star_subgraph(&self, idx: usize) -> String {
        let node = &self.nodes[idx];
        let title = self.display_label(&node.iri);
        let mut clauses: Vec<String> = Vec::new();

        if !node.alt_labels.is_empty() {
            clauses.push(format!("aliases: {}", node.alt_labels.join(", ")));
        }
        if !node.rdf_types.is_empty() {
            let tys: Vec<String> = node
                .rdf_types
                .iter()
                .map(|u| self.display_label(u))
                .collect();
            clauses.push(format!("instance of class: {}", tys.join(", ")));
        }
        if !node.subclass_of.is_empty() {
            let sups: Vec<String> = node
                .subclass_of
                .iter()
                .map(|u| self.display_label(u))
                .collect();
            clauses.push(format!("subclass of: {}", sups.join(", ")));
        }
        for (pred_iri, val) in &node.datatype_properties {
            let p_lbl = self.display_label(pred_iri);
            clauses.push(format!("{p_lbl}: {val}"));
        }
        for (pred_iri, target_iri) in &node.object_relations {
            let p_lbl = self.display_label(pred_iri);
            let t_lbl = self.display_label(target_iri);
            clauses.push(format!("{p_lbl}: {t_lbl}"));
        }
        for c in &node.comments {
            clauses.push(format!("note: {c}"));
        }

        let role = if node.is_tbox {
            "Ontology Class Rule"
        } else {
            "Ontology Entity"
        };
        format!("[{role}: {title}] {}", clauses.join(" | "))
    }

    /// Full closure verbalization (node's own star subgraph + inherited TBox ancestor axioms),
    /// used strictly as teacher target when training `Method C` (`ResidualGatedConv` single-vector
    /// N-gram tables, which have no multi-slot KV co-latching at runtime).
    pub fn verbalize_with_inherited_tbox(&self, idx: usize) -> String {
        let mut parts = vec![self.verbalize_star_subgraph(idx)];
        for anc_idx in self.tbox_ancestors(idx, 3) {
            let anc = &self.nodes[anc_idx];
            if !anc.datatype_properties.is_empty() || !anc.object_relations.is_empty() {
                let anc_name = self.display_label(&anc.iri);
                let mut rules = Vec::new();
                for (p, v) in &anc.datatype_properties {
                    rules.push(format!("{}: {v}", self.display_label(p)));
                }
                for (p, t) in &anc.object_relations {
                    rules.push(format!(
                        "{}: {}",
                        self.display_label(p),
                        self.display_label(t)
                    ));
                }
                parts.push(format!(
                    "[Inherited Class {anc_name}] {}",
                    rules.join(" | ")
                ));
            }
        }
        parts.join(" ; ")
    }
}

// ============================================================================
// Method B: Real POSIX `libc::mmap` Disk-Offloaded ABox PolarQuant KV Store
// ============================================================================

#[derive(Clone, Debug)]
struct TensorSliceRecord {
    dtype: i32,
    shape: Vec<i32>,
    offset: usize,
    byte_len: usize,
}

#[derive(Clone, Debug)]
enum DiskLayerEntry {
    Turbo4Sym {
        head_dim: u32,
        tensors: [TensorSliceRecord; 6],
    },
    Int8 {
        tensors: [TensorSliceRecord; 6],
    },
    Fp16 {
        tensors: [TensorSliceRecord; 3],
    },
}

pub struct PosixMmapAboxStore {
    pub file_path: PathBuf,
    base_ptr: *mut libc::c_void,
    map_len: usize,
    index: HashMap<(usize, usize), DiskLayerEntry>,
    turbo_params: HashMap<u32, Arc<TurboQuantParams>>,
    page_ins: AtomicUsize,
    page_in_ns: AtomicU64,
}

unsafe impl Send for PosixMmapAboxStore {}
unsafe impl Sync for PosixMmapAboxStore {}

impl Drop for PosixMmapAboxStore {
    fn drop(&mut self) {
        if !self.base_ptr.is_null() && self.map_len > 0 {
            unsafe {
                let _ = libc::munmap(self.base_ptr, self.map_len);
            }
            self.base_ptr = ptr::null_mut();
        }
    }
}

impl PosixMmapAboxStore {
    fn append_array(buf: &mut Vec<u8>, arr: &MlxArray) -> TensorSliceRecord {
        mlxcel_core::eval(arr);
        let dt = mlxcel_core::array_dtype(arr);
        let shape = mlxcel_core::array_shape(arr);
        let raw = mlxcel_core::array_to_raw_bytes(arr);
        // Align start offset to 8 bytes
        let rem = buf.len() % 8;
        if rem != 0 {
            buf.resize(buf.len() + (8 - rem), 0);
        }
        let offset = buf.len();
        let byte_len = raw.len();
        buf.extend_from_slice(&raw);
        TensorSliceRecord {
            dtype: dt,
            shape,
            offset,
            byte_len,
        }
    }

    #[inline]
    fn read_array(&self, rec: &TensorSliceRecord) -> UniquePtr<MlxArray> {
        let slice = unsafe {
            std::slice::from_raw_parts(
                (self.base_ptr as *const u8).add(rec.offset),
                rec.byte_len,
            )
        };
        let arr = mlxcel_core::from_bytes(slice, &rec.shape, rec.dtype);
        mlxcel_core::eval(&arr);
        arr
    }
}

impl SlotMmapBacking for PosixMmapAboxStore {
    fn load_layer_kv(&self, slot_idx: usize, layer_idx: usize) -> Option<CompressedLayerKv> {
        let entry = self.index.get(&(slot_idx, layer_idx))?;
        let t0 = Instant::now();
        let out = match entry {
            DiskLayerEntry::Turbo4Sym { head_dim, tensors } => {
                let params = Arc::clone(self.turbo_params.get(head_dim)?);
                CompressedLayerKv::Turbo4Sym {
                    k_unrot_packed: self.read_array(&tensors[0]),
                    k_unrot_norms: self.read_array(&tensors[1]),
                    k_prerot_packed: self.read_array(&tensors[2]),
                    k_prerot_norms: self.read_array(&tensors[3]),
                    v_packed: self.read_array(&tensors[4]),
                    v_norms: self.read_array(&tensors[5]),
                    params,
                }
            }
            DiskLayerEntry::Int8 { tensors } => CompressedLayerKv::Int8 {
                k_unrot_i8: self.read_array(&tensors[0]),
                k_unrot_scale: self.read_array(&tensors[1]),
                k_prerot_i8: self.read_array(&tensors[2]),
                k_prerot_scale: self.read_array(&tensors[3]),
                v_i8: self.read_array(&tensors[4]),
                v_scale: self.read_array(&tensors[5]),
            },
            DiskLayerEntry::Fp16 { tensors } => CompressedLayerKv::Fp16 {
                k_unrot: self.read_array(&tensors[0]),
                k_prerot: self.read_array(&tensors[1]),
                v_normed: self.read_array(&tensors[2]),
            },
        };
        let ns = t0.elapsed().as_nanos() as u64;
        self.page_ins.fetch_add(1, Ordering::Relaxed);
        self.page_in_ns.fetch_add(ns, Ordering::Relaxed);
        Some(out)
    }

    fn disk_bytes(&self) -> usize {
        self.map_len
    }

    fn page_in_stats(&self) -> (usize, f64) {
        let count = self.page_ins.load(Ordering::Relaxed);
        let ns = self.page_in_ns.load(Ordering::Relaxed);
        let mean_us = if count > 0 {
            (ns as f64) / 1000.0 / (count as f64)
        } else {
            0.0
        };
        (count, mean_us)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtlOntologyCompileTelemetry {
    pub method: String,
    pub total_triples: usize,
    pub total_subjects: usize,
    pub tbox_subjects: usize,
    pub abox_subjects: usize,
    pub enrolled_alias_triggers: usize,
    pub explicit_graph_edges: usize,
    pub owl_disjoint_pairs: usize,
    pub resident_ram_kb: f64,
    pub disk_mmap_kb: f64,
    pub ram_reduction_ratio: f64,
    pub compile_ms: f64,
    pub steps_run: usize,
    pub final_loss: Option<f32>,
}

/// Method A0: Compile raw opaque IRI Turtle blocks without `rdfs:label` verbalization,
/// without `skos:altLabel` multi-alias expansion, and without explicit RDFS `subClassOf` closure.
pub fn compile_ttl_method_a0_raw_opaque_iri_kv(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    onto: &TtlOntologyGraph,
    compression: KvSlotCompression,
) -> Result<(ExternalEngramSidecar, TtlOntologyCompileTelemetry)> {
    let t0 = Instant::now();
    let mut raw_facts = Vec::with_capacity(onto.nodes.len());
    for node in &onto.nodes {
        let raw_anchor = local_fragment(&node.iri).to_string();
        raw_facts.push(Gemma4FactPair {
            system: None,
            prompt: format!("Query {}", node.curie_or_local),
            answer: node.raw_turtle_block.clone(),
            anchor: Some(raw_anchor),
        });
    }
    let mut cfg = EngramRecallConfig::deepseek_qwen4_v2();
    cfg.transitive_multihop_closure = false;
    cfg.max_latched_slots = 3;

    let (sidecar, rep) = compile_universal_zone_kv_engram_with_recall_config(
        model,
        tokenizer,
        &raw_facts,
        EngramZonePolicy::AllKvLayers,
        compression,
        0.0,
        cfg,
    )?;
    let tel = TtlOntologyCompileTelemetry {
        method: "A0_raw_opaque_iri_ttl_4bit_kv".to_string(),
        total_triples: onto.triples.len(),
        total_subjects: onto.nodes.len(),
        tbox_subjects: onto.tbox_count,
        abox_subjects: onto.abox_count,
        enrolled_alias_triggers: onto.nodes.len(),
        explicit_graph_edges: 0,
        owl_disjoint_pairs: 0,
        resident_ram_kb: rep.approx_memory_kb,
        disk_mmap_kb: 0.0,
        ram_reduction_ratio: 1.0,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
        steps_run: 0,
        final_loss: None,
    };
    Ok((sidecar, tel))
}

/// Method A: Compile Subject-Star `rdfs:label`-verbalized 4-bit KV-Engram with Disjunctive
/// Multi-Alias Triggers (`skos:altLabel` / `owl:sameAs`), Explicit IRI `rdfs:subClassOf` &
/// `ObjectProperty` Transitive Closure, and Inherited `owl:disjointWith` Contrastive Gating.
pub fn compile_ttl_method_a_subject_star_kv(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    onto: &TtlOntologyGraph,
    compression: KvSlotCompression,
) -> Result<(ExternalEngramSidecar, TtlOntologyCompileTelemetry)> {
    let t0 = Instant::now();
    let mut verbalized_facts = Vec::with_capacity(onto.nodes.len());
    for idx in 0..onto.nodes.len() {
        let primary = onto.display_label(&onto.nodes[idx].iri);
        verbalized_facts.push(Gemma4FactPair {
            system: None,
            prompt: format!("Ontology specification for {primary}"),
            answer: onto.verbalize_star_subgraph(idx),
            anchor: Some(primary),
        });
    }

    let mut cfg = EngramRecallConfig::deepseek_qwen4_v2();
    cfg.transitive_multihop_closure = true;
    cfg.max_latched_slots = 4;

    // 1. Capture physical 4-bit KV slots across all KV-owning layers in 1 forward pass per node
    let (mut sidecar, rep) = compile_universal_zone_kv_engram_with_recall_config(
        model,
        tokenizer,
        &verbalized_facts,
        EngramZonePolicy::AllKvLayers,
        compression,
        0.02,
        cfg,
    )?;

    let ExternalEngramSidecar::SharedKvHub(ref mut hub) = sidecar else {
        bail!("Expected SharedKvHub sidecar from universal zone KV compiler");
    };

    // 2. Build Disjunctive Multi-Alias Virtual Trigger Table (`trigger_to_slot`, Theorem 10A)
    let mut virtual_aliases: Vec<(usize, String)> = Vec::new();
    for idx in 0..onto.nodes.len() {
        for alias in onto.collect_aliases(idx) {
            virtual_aliases.push((idx, alias));
        }
    }

    // Document frequency `df(key)` is counted per PHYSICAL ontology subject (`0..onto.nodes.len()`)
    // so multiple aliases of the same subject never penalize that subject's own IDF!
    let mut key_phys_df: HashMap<i64, HashSet<usize>> = HashMap::new();
    let mut trig_all_sub: Vec<Vec<Vec<(i64, u32)>>> = Vec::with_capacity(virtual_aliases.len());
    let mut trig_core_sub: Vec<Vec<Vec<(i64, u32)>>> = Vec::with_capacity(virtual_aliases.len());
    let mut trig_char_keys: Vec<Vec<(i64, u32)>> = Vec::with_capacity(virtual_aliases.len());
    let mut trigger_to_slot: Vec<usize> = Vec::with_capacity(virtual_aliases.len());

    for &(phys_idx, ref alias_str) in &virtual_aliases {
        trigger_to_slot.push(phys_idx);
        let (spans, _) = anchor_clean_spans_with_core_votes(tokenizer, &hub.hasher, alias_str);
        let core_span_limit = if hub.hasher.canonical_map.is_some() {
            let mut c = 2usize;
            let low = alias_str.to_lowercase();
            if low != *alias_str {
                c += 2;
            }
            let up = alias_str.to_uppercase();
            if up != *alias_str && up != low {
                c += 2;
            }
            c
        } else {
            2usize
        };

        let mut all_v = Vec::new();
        let mut core_v = Vec::new();
        for (s_idx, sp) in spans.iter().enumerate() {
            let mut dedup: HashMap<i64, u32> = HashMap::new();
            for (k, w) in hub.multi_hasher.hash_internal_subword_span(sp) {
                dedup.entry(k).or_insert(w);
                key_phys_df.entry(k).or_default().insert(phys_idx);
            }
            if !dedup.is_empty() {
                let vv: Vec<(i64, u32)> = dedup.into_iter().collect();
                if s_idx < core_span_limit {
                    core_v.push(vv.clone());
                }
                all_v.push(vv);
            }
        }
        let mut ch_dedup: HashMap<i64, u32> = HashMap::new();
        for (k, w) in hub.multi_hasher.hash_anchor_char_shingles(tokenizer, alias_str) {
            ch_dedup.entry(k).or_insert(w);
            key_phys_df.entry(k).or_default().insert(phys_idx);
        }
        trig_all_sub.push(all_v);
        trig_core_sub.push(core_v);
        trig_char_keys.push(ch_dedup.into_iter().collect());
    }

    let n_phys_f = (onto.nodes.len().max(1)) as f64;
    let key_idf = |k: i64| -> f64 {
        let df = key_phys_df
            .get(&k)
            .map(|s| s.len().max(1))
            .unwrap_or(1) as f64;
        (1.0 + n_phys_f / df).ln()
    };

    let mut new_key_index: HashMap<i64, Vec<(usize, f64, u8)>> =
        HashMap::with_capacity(key_phys_df.len());
    let mut new_thresholds: Vec<SlotRecallThresholds> = Vec::with_capacity(virtual_aliases.len());

    for t_idx in 0..virtual_aliases.len() {
        let mut per_key_w_mask: HashMap<i64, (u32, u8)> = HashMap::new();
        let mut sub_core_min = f64::INFINITY;
        let mut sub_peak_min = f64::INFINITY;

        for vk in &trig_core_sub[t_idx] {
            let max_idf = vk
                .iter()
                .map(|&(k, _)| key_idf(k))
                .fold(0.0f64, f64::max);
            let peak_cut = 0.90 * max_idf;
            let mut v_tot = 0.0f64;
            let mut v_pk = 0.0f64;
            for &(k, w) in vk {
                let idf = key_idf(k);
                let ew = (w as f64) * idf;
                v_tot += ew;
                let mut m = MASK_SUB_CORE;
                if idf + 1e-12 >= peak_cut {
                    v_pk += ew;
                    m |= MASK_SUB_PEAK;
                }
                let entry = per_key_w_mask.entry(k).or_insert((w, 0));
                entry.1 |= m;
            }
            if v_tot > 0.0 {
                sub_core_min = sub_core_min.min(v_tot);
            }
            if v_pk > 0.0 {
                sub_peak_min = sub_peak_min.min(v_pk);
            }
        }

        let global_sub_peak_cut = trig_core_sub[t_idx]
            .iter()
            .flat_map(|vk| vk.iter().map(|&(k, _)| key_idf(k)))
            .fold(0.0f64, f64::max)
            * 0.90;
        for vk in &trig_all_sub[t_idx] {
            for &(k, w) in vk {
                let idf = key_idf(k);
                let mut m = MASK_SUB_CORE;
                if idf + 1e-12 >= global_sub_peak_cut && global_sub_peak_cut > 0.0 {
                    m |= MASK_SUB_PEAK;
                }
                let entry = per_key_w_mask.entry(k).or_insert((w, 0));
                entry.1 |= m;
            }
        }

        let ck = &trig_char_keys[t_idx];
        let max_c_idf = ck.iter().map(|&(k, _)| key_idf(k)).fold(0.0f64, f64::max);
        let c_peak_cut = 0.90 * max_c_idf;
        let mut char_core_total = 0.0f64;
        let mut char_peak_total = 0.0f64;
        for &(k, w) in ck {
            let idf = key_idf(k);
            let ew = (w as f64) * idf;
            char_core_total += ew;
            let mut m = MASK_CHAR_CORE;
            if idf + 1e-12 >= c_peak_cut {
                char_peak_total += ew;
                m |= MASK_CHAR_PEAK;
            }
            let entry = per_key_w_mask.entry(k).or_insert((w, 0));
            entry.1 |= m;
        }

        for (k, (w, mask)) in per_key_w_mask {
            let eff_w = (w as f64) * key_idf(k);
            new_key_index.entry(k).or_default().push((t_idx, eff_w, mask));
        }

        new_thresholds.push(SlotRecallThresholds {
            sub_core_total: if sub_core_min.is_finite() {
                sub_core_min
            } else {
                1.0
            },
            sub_peak_total: if sub_peak_min.is_finite() {
                sub_peak_min
            } else {
                0.0
            },
            char_core_total,
            char_peak_total,
        });
    }

    // 3. Explicit IRI `rdf:type` + `rdfs:subClassOf*` + `ObjectProperty` Transitive Closure (`Theorem 10B`)
    let mut explicit_links = Vec::with_capacity(onto.nodes.len());
    let mut total_graph_edges = 0usize;
    for idx in 0..onto.nodes.len() {
        let links = onto.explicit_graph_links(idx, 3);
        total_graph_edges += links.len();
        explicit_links.push(links);
    }

    // 4. Inherited `owl:disjointWith` Contrastive Context-Key Sharpening (`Theorem 10C`)
    // Subtract `0.85 * centroid(homonym_disjoint_peers)` from each disjoint slot's `context_key_unit`
    // (especially when two disjoint nodes share an overlapping alias) so the shared homonym token
    // and anisotropic cone cancel out!
    let disjoint_peers = onto.inherited_disjoint_peers();
    let orig_keys: Vec<Vec<f32>> = hub
        .slots
        .iter()
        .map(|s| {
            s.as_ref()
                .map(|x| x.context_key_unit.clone())
                .unwrap_or_default()
        })
        .collect();

    let per_node_alias_sets: Vec<BTreeSet<String>> = (0..onto.nodes.len())
        .map(|idx| {
            onto.collect_aliases(idx)
                .into_iter()
                .map(|s| s.to_lowercase())
                .collect()
        })
        .collect();

    let mut disjoint_pair_count = 0usize;
    for idx in 0..onto.nodes.len() {
        for &p in &disjoint_peers[idx] {
            if idx < p {
                disjoint_pair_count += 1;
            }
        }
        // Check if node `idx` has any `owl:disjointWith` rival sharing a homonymous alias
        let homonym_rivals: Vec<usize> = disjoint_peers[idx]
            .iter()
            .copied()
            .filter(|&p| !per_node_alias_sets[idx].is_disjoint(&per_node_alias_sets[p]))
            .collect();
        let peers_for_contrast = if !homonym_rivals.is_empty() {
            &homonym_rivals
        } else {
            continue;
        };
        let h_dim = orig_keys[idx].len();
        if h_dim == 0 {
            continue;
        }
        let mut mean_peer = vec![0.0f64; h_dim];
        let mut cnt = 0usize;
        for &p in peers_for_contrast {
            if orig_keys[p].len() == h_dim {
                for d in 0..h_dim {
                    mean_peer[d] += orig_keys[p][d] as f64;
                }
                cnt += 1;
            }
        }
        if cnt > 0
            && let Some(Some(slot)) = hub.slots.get_mut(idx)
        {
            let inv = 1.0 / (cnt as f64);
            let mut contrasted = vec![0.0f64; h_dim];
            let mut norm_sq = 0.0f64;
            for d in 0..h_dim {
                let v = (orig_keys[idx][d] as f64) - 0.85 * (mean_peer[d] * inv);
                contrasted[d] = v;
                norm_sq += v * v;
            }
            let norm = norm_sq.sqrt().max(1e-12);
            slot.context_key_unit = contrasted.into_iter().map(|v| (v / norm) as f32).collect();
        }
    }

    hub.key_index = new_key_index;
    hub.slot_thresholds = new_thresholds;
    hub.trigger_to_slot = trigger_to_slot;
    hub.outgoing_links = explicit_links;
    hub.disjoint_peers = disjoint_peers;

    let tel = TtlOntologyCompileTelemetry {
        method: "A_subject_star_verbalized_4bit_kv".to_string(),
        total_triples: onto.triples.len(),
        total_subjects: onto.nodes.len(),
        tbox_subjects: onto.tbox_count,
        abox_subjects: onto.abox_count,
        enrolled_alias_triggers: virtual_aliases.len(),
        explicit_graph_edges: total_graph_edges,
        owl_disjoint_pairs: disjoint_pair_count,
        resident_ram_kb: rep.approx_memory_kb,
        disk_mmap_kb: 0.0,
        ram_reduction_ratio: 1.0,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
        steps_run: 0,
        final_loss: None,
    };
    Ok((sidecar, tel))
}

fn estimate_compressed_layer_bytes(comp: &CompressedLayerKv) -> usize {
    let arr_b = |a: &MlxArray| -> usize { mlxcel_core::array_to_raw_bytes(a).len() };
    match comp {
        CompressedLayerKv::Fp16 {
            k_prerot, v_normed, ..
        } => arr_b(k_prerot) + arr_b(v_normed),
        CompressedLayerKv::Int8 {
            k_prerot_i8,
            k_prerot_scale,
            v_i8,
            v_scale,
            ..
        } => arr_b(k_prerot_i8) + arr_b(k_prerot_scale) + arr_b(v_i8) + arr_b(v_scale),
        CompressedLayerKv::Turbo4Asym {
            k_prerot,
            v_packed,
            v_norms,
            ..
        } => arr_b(k_prerot) + arr_b(v_packed) + arr_b(v_norms),
        CompressedLayerKv::Turbo4Sym {
            k_prerot_packed,
            k_prerot_norms,
            v_packed,
            v_norms,
            ..
        } => arr_b(k_prerot_packed) + arr_b(k_prerot_norms) + arr_b(v_packed) + arr_b(v_norms),
    }
}

/// Method B: Convert a compiled Subject-Star Ontology KV-Engram into a **Two-Tier TBox-in-RAM +
/// ABox-on-Disk POSIX `libc::mmap`** sidecar, dropping all unlatched ABox `MlxArray` KV slabs
/// from resident RAM!
pub fn offload_abox_to_posix_mmap(
    mut sidecar: ExternalEngramSidecar,
    onto: &TtlOntologyGraph,
    mut base_tel: TtlOntologyCompileTelemetry,
    mmap_path: &Path,
) -> Result<(
    ExternalEngramSidecar,
    TtlOntologyCompileTelemetry,
    Arc<PosixMmapAboxStore>,
)> {
    let t_off = Instant::now();
    let ExternalEngramSidecar::SharedKvHub(ref mut hub) = sidecar else {
        bail!("offload_abox_to_posix_mmap requires a SharedKvHub sidecar");
    };

    let mut raw_blob: Vec<u8> = Vec::new();
    let mut index: HashMap<(usize, usize), DiskLayerEntry> = HashMap::new();
    let mut turbo_params: HashMap<u32, Arc<TurboQuantParams>> = HashMap::new();
    let mut tbox_ram_bytes = 0usize;
    let mut abox_deployed_bytes = 0usize;

    for (slot_idx, slot_opt) in hub.slots.iter_mut().enumerate() {
        let Some(slot) = slot_opt else {
            continue;
        };
        let is_tbox = onto.nodes.get(slot_idx).is_some_and(|n| n.is_tbox);
        if is_tbox {
            for comp_opt in slot.per_layer_kv.iter().flatten() {
                tbox_ram_bytes += estimate_compressed_layer_bytes(comp_opt);
            }
            continue;
        }

        // ABox individual: serialize every active layer slab into `raw_blob` and free RAM tensors!
        for (layer_idx, layer_slot) in slot.per_layer_kv.iter_mut().enumerate() {
            let Some(comp) = layer_slot.take() else {
                continue;
            };
            abox_deployed_bytes += estimate_compressed_layer_bytes(&comp);
            match comp {
                CompressedLayerKv::Turbo4Sym {
                    k_unrot_packed,
                    k_unrot_norms,
                    k_prerot_packed,
                    k_prerot_norms,
                    v_packed,
                    v_norms,
                    params,
                } => {
                    let hd = (mlxcel_core::array_shape(&k_unrot_packed)
                        .last()
                        .copied()
                        .unwrap_or(0)
                        * 2) as u32;
                    turbo_params.entry(hd).or_insert_with(|| Arc::clone(&params));
                    let recs = [
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_unrot_packed),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_unrot_norms),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_prerot_packed),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_prerot_norms),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &v_packed),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &v_norms),
                    ];
                    index.insert(
                        (slot_idx, layer_idx),
                        DiskLayerEntry::Turbo4Sym {
                            head_dim: hd,
                            tensors: recs,
                        },
                    );
                }
                CompressedLayerKv::Int8 {
                    k_unrot_i8,
                    k_unrot_scale,
                    k_prerot_i8,
                    k_prerot_scale,
                    v_i8,
                    v_scale,
                } => {
                    let recs = [
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_unrot_i8),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_unrot_scale),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_prerot_i8),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_prerot_scale),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &v_i8),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &v_scale),
                    ];
                    index.insert(
                        (slot_idx, layer_idx),
                        DiskLayerEntry::Int8 { tensors: recs },
                    );
                }
                CompressedLayerKv::Fp16 {
                    k_unrot,
                    k_prerot,
                    v_normed,
                } => {
                    let recs = [
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_unrot),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &k_prerot),
                        PosixMmapAboxStore::append_array(&mut raw_blob, &v_normed),
                    ];
                    index.insert(
                        (slot_idx, layer_idx),
                        DiskLayerEntry::Fp16 { tensors: recs },
                    );
                }
                CompressedLayerKv::Turbo4Asym { .. } => {
                    bail!("PosixMmapAboxStore expects Turbo4Sym, Int8, or Fp16 slabs");
                }
            }
        }
        // Shrink empty `Vec` completely out of resident heap
        slot.per_layer_kv = Vec::new();
    }

    if raw_blob.is_empty() {
        raw_blob.resize(64, 0);
    }
    if let Some(parent) = mmap_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .read(true)
        .truncate(true)
        .open(mmap_path)?;
    f.write_all(&raw_blob)?;
    f.flush()?;

    let map_len = raw_blob.len();
    let ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            map_len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            f.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        bail!("libc::mmap failed on {}", mmap_path.display());
    }
    drop(raw_blob);

    let store = Arc::new(PosixMmapAboxStore {
        file_path: mmap_path.to_path_buf(),
        base_ptr: ptr,
        map_len,
        index,
        turbo_params,
        page_ins: AtomicUsize::new(0),
        page_in_ns: AtomicU64::new(0),
    });
    let backing_dyn: Arc<dyn SlotMmapBacking> = store.clone();

    for (slot_idx, slot_opt) in hub.slots.iter_mut().enumerate() {
        let is_tbox = onto.nodes.get(slot_idx).is_some_and(|n| n.is_tbox);
        if !is_tbox && let Some(slot) = slot_opt {
            slot.mmap_backing = Some(Arc::clone(&backing_dyn));
        }
    }

    let total_full_ram_kb = ((tbox_ram_bytes + abox_deployed_bytes) as f64) / 1024.0;
    let resident_tbox_kb = (tbox_ram_bytes as f64) / 1024.0;
    base_tel.method = "B_two_tier_tbox_ram_abox_posix_mmap_4bit_kv".to_string();
    base_tel.resident_ram_kb = resident_tbox_kb;
    base_tel.disk_mmap_kb = (abox_deployed_bytes as f64) / 1024.0;
    base_tel.ram_reduction_ratio = if resident_tbox_kb > 0.0 {
        total_full_ram_kb / resident_tbox_kb
    } else {
        1.0
    };
    base_tel.compile_ms += t_off.elapsed().as_secs_f64() * 1000.0;

    Ok((sidecar, base_tel, store))
}

// ============================================================================
// Method C0 & C1: Multi-Alias Ontology `ResidualGatedConv` N-Gram Embedding Tables
// (`0` Prepended KV Cache Tokens!)
// ============================================================================

/// Method C0: Universal `0`-Step Closed-Form Graph-Subspace `ResidualGatedConv` N-Gram Table.
/// Works across ANY `LoadedModel` (`Qwen3`, `Gemma 4`, `Muse-Glimmer`, `Inkling-2`) via
/// `capture_all_layers_in_memory`, mapping all `rdfs:label` / `skos:altLabel` aliases of
/// ontology nodes to their `(Inherited TBox + Star Subgraph) - (Subject)` latent delta coordinates!
pub fn compile_ttl_method_c0_universal_graph_ridge(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    onto: &TtlOntologyGraph,
    focus_node_indices: &[usize],
    hook_layers: &[usize],
    d_key: usize,
) -> Result<(ExternalEngramSidecar, TtlOntologyCompileTelemetry)> {
    let t0 = Instant::now();
    let d_e = 3 * d_key;
    let boundary = detect_boundary_tokens(tokenizer);
    let cmap = super::external_engram::CanonicalTokenMap::from_tokenizer(tokenizer, &boundary);

    let mut hashers = Vec::with_capacity(hook_layers.len());
    for (h_idx, _) in hook_layers.iter().enumerate() {
        hashers.push(ThreeKeyPrimeHasher::new_with_canonical(
            0x517C_C1B7_2722_0A95,
            h_idx,
            boundary.clone(),
            Some(Arc::clone(&cmap)),
        ));
    }

    let active_nodes: Vec<usize> = if focus_node_indices.is_empty() {
        (0..onto.nodes.len()).collect()
    } else {
        focus_node_indices.to_vec()
    };

    // Enroll all aliases (`rdfs:label`, `skos:altLabel`, `owl:sameAs`) of `active_nodes`
    let mut per_hook_k2s: Vec<HashMap<i64, usize>> = Vec::with_capacity(hook_layers.len());
    let mut per_hook_prov: Vec<HashMap<usize, Vec<usize>>> = Vec::with_capacity(hook_layers.len());
    let mut alias_trigger_count = 0usize;

    for (h_idx, hasher) in hashers.iter().enumerate() {
        let mut k2s: HashMap<i64, usize> = HashMap::new();
        let mut prov: HashMap<usize, Vec<usize>> = HashMap::new();
        for (local_i, &node_idx) in active_nodes.iter().enumerate() {
            let aliases = onto.collect_aliases(node_idx);
            if h_idx == 0 {
                alias_trigger_count += aliases.len();
            }
            for alias in aliases {
                let allow_unigram = alias.chars().any(|c| c.is_ascii_digit() || c == '-');
                for sp in anchor_clean_spans(tokenizer, &alias) {
                    if sp.len() < 2 && !allow_unigram {
                        continue;
                    }
                    for (k, _) in hasher.hash_internal_anchor_span(&sp) {
                        let next_slot = k2s.len() + 1;
                        let slot = *k2s.entry(k).or_insert(next_slot);
                        let e = prov.entry(slot).or_default();
                        if !e.contains(&local_i) {
                            e.push(local_i);
                        }
                    }
                }
            }
        }
        per_hook_k2s.push(k2s);
        per_hook_prov.push(prov);
    }

    // Single batch of in-memory multi-layer hidden captures for `(teacher, subject)` pairs!
    let mut capture_prompts = Vec::with_capacity(active_nodes.len() * 2);
    for &node_idx in &active_nodes {
        let primary = onto.display_label(&onto.nodes[node_idx].iri);
        let full_spec = onto.verbalize_with_inherited_tbox(node_idx);
        capture_prompts.push(format!("Ontology Fact: {full_spec}\nSubject: {primary}"));
        capture_prompts.push(format!("Subject: {primary}"));
    }
    let pools = capture_all_layers_in_memory(model, tokenizer, &capture_prompts, true)?;
    let h_dim = pools.hidden_size;

    let mut blocks = HashMap::new();
    let mut total_param_floats = 0usize;

    for (h_idx, &layer_idx) in hook_layers.iter().enumerate() {
        // Entry to `layer_idx` is stage index `layer_idx` (`0 = "embed"`, `l = "layer_{l-1}"`)
        let stage_idx = layer_idx.min(pools.stage_names.len().saturating_sub(1));
        let mut teacher_deltas = Vec::with_capacity(active_nodes.len());
        let mut query_vecs = Vec::with_capacity(active_nodes.len());

        for local_i in 0..active_nodes.len() {
            let ht = &pools.vectors[2 * local_i][0][stage_idx];
            let hs = &pools.vectors[2 * local_i + 1][0][stage_idx];
            let delta: Vec<f32> = ht.iter().zip(hs.iter()).map(|(&a, &b)| a - b).collect();
            teacher_deltas.push(delta);
            query_vecs.push(hs.clone());
        }

        let basis_v = super::virtual_engram::build_mgs_orthonormal_basis(
            &teacher_deltas,
            h_dim,
            "raw",
            Some(d_e),
        );
        let basis_k = super::virtual_engram::build_mgs_orthonormal_basis(
            &query_vecs,
            h_dim,
            "raw",
            Some(d_e),
        );

        let mut w_v_vec = vec![0.0f32; d_e * h_dim];
        let mut w_k_vec = vec![0.0f32; d_e * h_dim];
        for (r, u) in basis_v.iter().enumerate() {
            for c in 0..h_dim {
                w_v_vec[r * h_dim + c] = u[c] as f32;
            }
        }
        for (r, u) in basis_k.iter().enumerate() {
            for c in 0..h_dim {
                w_k_vec[r * h_dim + c] = u[c] as f32;
            }
        }

        let num_slots = per_hook_k2s[h_idx].len().max(1);
        let mut table_with_zero_vec = vec![0.0f32; (num_slots + 1) * d_key];

        for (local_i, &node_idx) in active_nodes.iter().enumerate() {
            let coords_v: Vec<f32> = (0..d_e)
                .map(|r| {
                    if r < basis_v.len() {
                        teacher_deltas[local_i]
                            .iter()
                            .zip(basis_v[r].iter())
                            .map(|(&d, &u)| (d as f64) * u)
                            .sum::<f64>() as f32
                    } else {
                        0.0
                    }
                })
                .collect();

            for alias in onto.collect_aliases(node_idx) {
                for sp in anchor_clean_spans(tokenizer, &alias) {
                    if let Some(&last_triple) = hashers[h_idx].hash_tokens(&sp).last() {
                        for (ord, key_id) in last_triple.into_iter().enumerate() {
                            if let Some(&slot) = per_hook_k2s[h_idx].get(&key_id) {
                                let base = slot * d_key;
                                for j in 0..d_key {
                                    table_with_zero_vec[base + j] = 1.35 * coords_v[ord * d_key + j];
                                }
                            }
                        }
                    }
                }
            }
        }

        total_param_floats += table_with_zero_vec.len() + w_k_vec.len() + w_v_vec.len() + 7 * h_dim;

        let mk = |v: &[f32], shape: &[i32]| -> UniquePtr<MlxArray> {
            let a = mlxcel_core::from_slice_f32(v, shape);
            mlxcel_core::eval(&a);
            a
        };
        let ones_h = vec![1.0f32; h_dim];
        let zeros_4h = vec![0.0f32; 4 * h_dim];

        blocks.insert(
            layer_idx,
            ResidualEngramLayerBlock {
                layer_idx,
                hasher: hashers[h_idx].clone(),
                d_key,
                hidden_size: h_dim,
                key_to_slot: per_hook_k2s[h_idx].clone(),
                slot_provenance: per_hook_prov[h_idx].clone(),
                table_with_zero: mk(&table_with_zero_vec, &[(num_slots + 1) as i32, d_key as i32]),
                w_k_t: mk(&w_k_vec, &[d_e as i32, h_dim as i32]),
                w_v_t: mk(&w_v_vec, &[d_e as i32, h_dim as i32]),
                norm_key: mk(&ones_h, &[h_dim as i32]),
                norm_query: mk(&ones_h, &[h_dim as i32]),
                norm_conv: mk(&ones_h, &[h_dim as i32]),
                conv_taps: mk(&zeros_4h, &[4, h_dim as i32]),
            },
        );
    }

    let tel = TtlOntologyCompileTelemetry {
        method: "C0_graph_subspace_residual_ngram_0step".to_string(),
        total_triples: onto.triples.len(),
        total_subjects: onto.nodes.len(),
        tbox_subjects: onto.tbox_count,
        abox_subjects: onto.abox_count,
        enrolled_alias_triggers: alias_trigger_count,
        explicit_graph_edges: 0,
        owl_disjoint_pairs: 0,
        resident_ram_kb: ((total_param_floats * 2) as f64) / 1024.0,
        disk_mmap_kb: 0.0,
        ram_reduction_ratio: 1.0,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
        steps_run: 0,
        final_loss: None,
    };

    Ok((
        ExternalEngramSidecar::ResidualGatedConv(ResidualGatedConvEngram { blocks }),
        tel,
    ))
}

/// Method C1: End-to-End Cached-Trunk Micro-LoRA VJP `ResidualGatedConv` N-Gram Ontology Table
/// (`steps > 0`, `C^\infty` smooth signed-sqrt gate, enrolling all `rdfs:label` + `skos:altLabel`
/// aliases and supervising each entity on its inherited TBox + Star-Subgraph facts).
pub fn compile_ttl_method_c1_gemma4_microlora_vjp(
    wrapper: &Gemma4Wrapper,
    tokenizer: &MlxcelTokenizer,
    onto: &TtlOntologyGraph,
    focus_node_indices: &[usize],
    hook_layers: &[usize],
    d_key: usize,
    steps: usize,
    lr: f32,
) -> Result<(ExternalEngramSidecar, TtlOntologyCompileTelemetry)> {
    let t0 = Instant::now();
    let text_model = wrapper.inner_text_model();
    let num_layers = text_model.config.num_hidden_layers;
    let h_dim = text_model.config.hidden_size;
    let d_e = 3 * d_key;
    if hook_layers.is_empty() || hook_layers.iter().any(|&l| l >= num_layers) {
        bail!("invalid hook_layers {hook_layers:?} for Gemma4 with {num_layers} layers");
    }

    let boundary = detect_boundary_tokens(tokenizer);
    let cmap = super::external_engram::CanonicalTokenMap::from_tokenizer(tokenizer, &boundary);
    let mut hashers = Vec::with_capacity(hook_layers.len());
    for (h_idx, _) in hook_layers.iter().enumerate() {
        hashers.push(ThreeKeyPrimeHasher::new_with_canonical(
            0x517C_C1B7_2722_0A95,
            h_idx,
            boundary.clone(),
            Some(Arc::clone(&cmap)),
        ));
    }

    let active_nodes: Vec<usize> = if focus_node_indices.is_empty() {
        (0..onto.nodes.len()).collect()
    } else {
        focus_node_indices.to_vec()
    };

    // Build bilingual multi-alias training sequences supervising full inherited TBox+ABox records
    let mut train_seqs: Vec<(Vec<i32>, usize, usize)> = Vec::new();
    for (local_i, &node_idx) in active_nodes.iter().enumerate() {
        let aliases = onto.collect_aliases(node_idx);
        let full_answer = onto.verbalize_with_inherited_tbox(node_idx);
        for alias in aliases.iter().take(4) {
            let q = format!("Provide the complete ontology specification and inherited class rules for {alias}.");
            let (p_s, b_s, br_s, a_s) = render_gemma4_chat_parts(None, &q, &full_answer);
            let p_only = format!("{p_s}{b_s}{br_s}");
            let p_ids = tokenizer.encode(&p_only, false)?;
            let full_ids = tokenizer.encode(&format!("{p_only}{a_s}"), false)?;
            train_seqs.push((
                full_ids.into_iter().map(|t| t as i32).collect(),
                p_ids.len(),
                local_i,
            ));
        }
    }

    let mut per_hook_k2s: Vec<HashMap<i64, usize>> = Vec::with_capacity(hook_layers.len());
    let mut per_hook_prov: Vec<HashMap<usize, Vec<usize>>> = Vec::with_capacity(hook_layers.len());
    let mut alias_trigger_count = 0usize;

    for (h_idx, hasher) in hashers.iter().enumerate() {
        let mut k2s: HashMap<i64, usize> = HashMap::new();
        let mut prov: HashMap<usize, Vec<usize>> = HashMap::new();
        for (local_i, &node_idx) in active_nodes.iter().enumerate() {
            let aliases = onto.collect_aliases(node_idx);
            if h_idx == 0 {
                alias_trigger_count += aliases.len();
            }
            for alias in aliases {
                let allow_unigram = alias.chars().any(|c| c.is_ascii_digit() || c == '-');
                for sp in anchor_clean_spans(tokenizer, &alias) {
                    if sp.len() < 2 && !allow_unigram {
                        continue;
                    }
                    for (k, _) in hasher.hash_internal_anchor_span(&sp) {
                        let next_slot = k2s.len() + 1;
                        let slot = *k2s.entry(k).or_insert(next_slot);
                        let e = prov.entry(slot).or_default();
                        if !e.contains(&local_i) {
                            e.push(local_i);
                        }
                    }
                }
            }
        }
        per_hook_k2s.push(k2s);
        per_hook_prov.push(prov);
    }

    let mut layouts = Vec::with_capacity(hook_layers.len());
    let mut theta_vec: Vec<f32> = Vec::new();
    for (h_idx, &layer_idx) in hook_layers.iter().enumerate() {
        let num_slots = per_hook_k2s[h_idx].len().max(1);
        let off_table = theta_vec.len() as i32;
        let len_table = (num_slots * d_key) as i32;
        theta_vec.resize(theta_vec.len() + (len_table as usize), 0.0f32);

        let proj_scale = 1.0 / (d_e as f32).sqrt();
        let off_wk = theta_vec.len() as i32;
        let len_wk = (d_e * h_dim) as i32;
        for i in 0..(len_wk as usize) {
            let u = splitmix64((h_idx as u64) * 9_999_991 + (i as u64) + 97);
            let centered = ((u & 0xFFFF) as f32 / 32768.0) - 1.0;
            theta_vec.push(centered * proj_scale);
        }
        let off_wv = theta_vec.len() as i32;
        let len_wv = (d_e * h_dim) as i32;
        for i in 0..(len_wv as usize) {
            let u = splitmix64((h_idx as u64) * 7_777_771 + (i as u64) + 313);
            let centered = ((u & 0xFFFF) as f32 / 32768.0) - 1.0;
            theta_vec.push(centered * proj_scale);
        }
        let off_nk = theta_vec.len() as i32;
        theta_vec.resize(theta_vec.len() + h_dim, 1.0f32);
        let off_nq = theta_vec.len() as i32;
        theta_vec.resize(theta_vec.len() + h_dim, 1.0f32);
        let off_nc = theta_vec.len() as i32;
        theta_vec.resize(theta_vec.len() + h_dim, 1.0f32);
        let off_conv = theta_vec.len() as i32;
        let len_conv = (4 * h_dim) as i32;
        theta_vec.resize(theta_vec.len() + (len_conv as usize), 0.0f32);

        layouts.push(TrainBlockLayout {
            layer_idx,
            num_slots,
            d_key,
            hidden_size: h_dim,
            off_table,
            len_table,
            off_wk,
            len_wk,
            off_wv,
            len_wv,
            off_nk,
            off_nq,
            off_nc,
            off_conv,
            len_conv,
        });
    }

    let min_hook = *hook_layers.iter().min().unwrap();
    let b_sz = train_seqs.len();
    let t_max = train_seqs.iter().map(|s| s.0.len()).max().unwrap_or(1);
    let mut flat_tokens = Vec::with_capacity(b_sz * t_max);
    let mut sup_pos: Vec<i32> = Vec::new();
    let mut target_ids: Vec<i32> = Vec::new();
    let mut batch_slot_indices: HashMap<usize, UniquePtr<MlxArray>> = HashMap::new();

    for (r, (seq, ans_start, _)) in train_seqs.iter().enumerate() {
        let mut row = seq.clone();
        row.resize(t_max, 0);
        flat_tokens.extend_from_slice(&row);
        for pos in (*ans_start - 1)..(seq.len() - 1) {
            sup_pos.push((r * t_max + pos) as i32);
            target_ids.push(seq[pos + 1]);
        }
    }
    for (h_idx, &layer_idx) in hook_layers.iter().enumerate() {
        let mut flat_slots = Vec::with_capacity(b_sz * t_max * 3);
        for (seq, _, _) in &train_seqs {
            let mut row = seq.clone();
            row.resize(t_max, 0);
            for triple in hashers[h_idx].hash_tokens(&row) {
                for k in triple {
                    let slot = per_hook_k2s[h_idx].get(&k).copied().unwrap_or(0);
                    flat_slots.push(slot as i32);
                }
            }
        }
        let arr = mlxcel_core::from_slice_i32(&flat_slots, &[(b_sz * t_max * 3) as i32]);
        mlxcel_core::eval(&arr);
        batch_slot_indices.insert(layer_idx, arr);
    }

    let vocab_size = text_model.config.vocab_size as i32;
    let mut sub_set: BTreeMap<i32, ()> = BTreeMap::new();
    for tid in 0..4096.min(vocab_size) {
        sub_set.insert(tid, ());
    }
    for &tid in &flat_tokens {
        if tid >= 0 && tid < vocab_size {
            sub_set.insert(tid, ());
        }
    }
    let subvocab_ids: Vec<i32> = sub_set.keys().copied().collect();
    let id_to_sub: HashMap<i32, i32> = subvocab_ids
        .iter()
        .enumerate()
        .map(|(i, &tid)| (tid, i as i32))
        .collect();
    let mapped_targets: Vec<i32> = target_ids
        .iter()
        .map(|t| id_to_sub.get(t).copied().unwrap_or(0))
        .collect();
    let n_sup = sup_pos.len() as i32;
    let sup_pos_arr = mlxcel_core::from_slice_i32(&sup_pos, &[n_sup]);
    let mapped_targets_col = mlxcel_core::from_slice_i32(&mapped_targets, &[n_sup, 1]);
    let w_sub_t = text_model.build_subvocab_head_weight_t(&subvocab_ids);
    let input_ids_arr = mlxcel_core::from_slice_i32(&flat_tokens, &[b_sz as i32, t_max as i32]);
    mlxcel_core::eval(&sup_pos_arr);
    mlxcel_core::eval(&mapped_targets_col);
    mlxcel_core::eval(&input_ids_arr);

    let trunk = text_model.precompute_trunk_for_ngram_graft(&input_ids_arr, min_hook);
    let softcap = wrapper.final_logit_softcapping();

    let n_theta = theta_vec.len();
    let mut adam_m = vec![0.0f32; n_theta];
    let mut adam_v = vec![0.0f32; n_theta];
    let mut final_loss_opt = None;
    let mut actual_steps = 0usize;

    for step in 1..=steps {
        actual_steps = step;
        let primal = mlxcel_core::from_slice_f32(&theta_vec, &[n_theta as i32]);
        let _ag = AutogradGuard::enter();
        let (loss_arr, grad_arr) = mlxcel_core::value_and_grad_1(&primal, |traced_theta| {
            set_train_residual_hook(Some(TrainResidualHookCtx {
                theta_ptr: traced_theta as *const MlxArray,
                specs: layouts.clone(),
                batch_slot_indices: batch_slot_indices
                    .iter()
                    .map(|(&k, v)| (k, mlxcel_core::copy(v)))
                    .collect(),
                batch_size: b_sz as i32,
                seq_len: t_max as i32,
            }));
            let h_final =
                text_model.forward_tail_from_cached_trunk(&trunk, &trunk.base_proj_ple_tail);
            set_train_residual_hook(None);

            let flat_h = mlxcel_core::reshape(&h_final, &[(b_sz * t_max) as i32, h_dim as i32]);
            let gathered_h = mlxcel_core::take(&flat_h, &sup_pos_arr, 0);
            let logits_sub =
                text_model.differentiable_norm_and_subvocab_head(&gathered_h, &w_sub_t, softcap);
            let logits_f32 = mlxcel_core::astype(&logits_sub, dtype::FLOAT32);
            let max_l = mlxcel_core::max_axis(&logits_f32, -1, true);
            let shifted = mlxcel_core::subtract(&logits_f32, &max_l);
            let lse = mlxcel_core::add(
                &max_l,
                &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
            );
            let target_l = mlxcel_core::take_along_axis(&logits_f32, &mapped_targets_col, -1);
            let nll = mlxcel_core::reshape(&mlxcel_core::subtract(&lse, &target_l), &[n_sup]);
            mlxcel_core::reshape(&mlxcel_core::mean_axis(&nll, 0, false), &[])
        })
        .map_err(|e| anyhow::anyhow!("TTL ResidualEngram VJP failed: {e}"))?;
        drop(_ag);

        let loss_v = mlxcel_core::item_f32(&loss_arr);
        final_loss_opt = Some(loss_v);

        let raw_g = mlxcel_core::array_to_raw_bytes(&grad_arr);
        let mut grads = Vec::with_capacity(n_theta);
        let mut norm_sq = 0.0f64;
        for c in raw_g.chunks_exact(4) {
            let g = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let gf = if g.is_finite() { g } else { 0.0 };
            norm_sq += (gf as f64) * (gf as f64);
            grads.push(gf);
        }
        let gnorm = norm_sq.sqrt();
        let clip_scale = if gnorm > 5.0 {
            (5.0 / gnorm) as f32
        } else {
            1.0
        };
        let prog = (step as f32 / (steps.max(1) as f32)).clamp(0.0, 1.0);
        let cur_lr = (lr * 0.15) + (lr * 0.85) * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);
        for i in 0..n_theta {
            let g = grads[i] * clip_scale;
            adam_m[i] = 0.9 * adam_m[i] + 0.1 * g;
            adam_v[i] = 0.999 * adam_v[i] + 0.001 * g * g;
            theta_vec[i] -= cur_lr * (adam_m[i] / bc1) / ((adam_v[i] / bc2).sqrt() + 1e-8);
        }
        if loss_v <= 0.02 && step >= 6 {
            break;
        }
    }

    let mut blocks = HashMap::new();
    for (h_idx, layout) in layouts.iter().enumerate() {
        let mut table_with_zero_vec = vec![0.0f32; (layout.num_slots + 1) * d_key];
        let src_start = layout.off_table as usize;
        let src_end = src_start + (layout.len_table as usize);
        table_with_zero_vec[d_key..].copy_from_slice(&theta_vec[src_start..src_end]);

        let slice_arr = |off: i32, shape: &[i32]| -> UniquePtr<MlxArray> {
            let len: usize = shape.iter().map(|&d| d as usize).product();
            let s = off as usize;
            let a = mlxcel_core::from_slice_f32(&theta_vec[s..s + len], shape);
            mlxcel_core::eval(&a);
            a
        };
        let table_arr = mlxcel_core::from_slice_f32(
            &table_with_zero_vec,
            &[(layout.num_slots + 1) as i32, d_key as i32],
        );
        mlxcel_core::eval(&table_arr);

        blocks.insert(
            layout.layer_idx,
            ResidualEngramLayerBlock {
                layer_idx: layout.layer_idx,
                hasher: hashers[h_idx].clone(),
                d_key,
                hidden_size: h_dim,
                key_to_slot: per_hook_k2s[h_idx].clone(),
                slot_provenance: per_hook_prov[h_idx].clone(),
                table_with_zero: table_arr,
                w_k_t: slice_arr(layout.off_wk, &[d_e as i32, h_dim as i32]),
                w_v_t: slice_arr(layout.off_wv, &[d_e as i32, h_dim as i32]),
                norm_key: slice_arr(layout.off_nk, &[h_dim as i32]),
                norm_query: slice_arr(layout.off_nq, &[h_dim as i32]),
                norm_conv: slice_arr(layout.off_nc, &[h_dim as i32]),
                conv_taps: slice_arr(layout.off_conv, &[4, h_dim as i32]),
            },
        );
    }

    let tel = TtlOntologyCompileTelemetry {
        method: format!("C1_microlora_residual_ngram_vjp_{actual_steps}step"),
        total_triples: onto.triples.len(),
        total_subjects: onto.nodes.len(),
        tbox_subjects: onto.tbox_count,
        abox_subjects: onto.abox_count,
        enrolled_alias_triggers: alias_trigger_count,
        explicit_graph_edges: 0,
        owl_disjoint_pairs: 0,
        resident_ram_kb: ((theta_vec.len() * 2) as f64) / 1024.0,
        disk_mmap_kb: 0.0,
        ram_reduction_ratio: 1.0,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
        steps_run: actual_steps,
        final_loss: final_loss_opt,
    };

    Ok((
        ExternalEngramSidecar::ResidualGatedConv(ResidualGatedConvEngram { blocks }),
        tel,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turtle_parser_extracts_tbox_abox_aliases_and_inherited_disjointness() {
        let ttl = r#"
            @prefix ont: <http://example.org/ont#> .
            @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
            @prefix owl: <http://www.w3.org/2002/07/owl#> .
            @prefix skos: <http://www.w3.org/2004/02/skos/core#> .

            ont:DrugClass a owl:Class ;
                rdfs:label "Drug Class"@en ;
                owl:disjointWith ont:ReactorClass ;
                ont:classRule "RULE-DRUG-1" .
            ont:SubDrugClass a owl:Class ;
                rdfs:subClassOf ont:DrugClass ;
                rdfs:label "Sub Drug"@en .
            ont:ReactorClass a owl:Class ;
                rdfs:label "Reactor Class"@en ;
                ont:classRule "RULE-REACTOR-9" .

            ont:CHEM_01 a ont:SubDrugClass ;
                rdfs:label "Neoprofen"@en , "네오프로펜"@ko ;
                skos:altLabel "NPF-400" , "OcuCox-F" ;
                ont:halfLife "11.4 hours" .
            ont:ENG_01 a ont:ReactorClass ;
                rdfs:label "Mercury Loop"@en ;
                skos:altLabel "NPF-SharedTest" ;
                ont:kelvin "4.15 K" .
        "#;
        let g = parse_turtle_ontology(ttl).expect("valid turtle");
        assert_eq!(g.tbox_count, 3);
        assert_eq!(g.abox_count, 2);
        let chem_idx = g.iri_to_index["http://example.org/ont#CHEM_01"];
        let eng_idx = g.iri_to_index["http://example.org/ont#ENG_01"];
        let ancs = g.tbox_ancestors(chem_idx, 3);
        assert_eq!(ancs.len(), 2);
        let disj = g.inherited_disjoint_peers();
        assert!(disj[chem_idx].contains(&eng_idx));
        assert!(disj[eng_idx].contains(&chem_idx));
        let aliases = g.collect_aliases(chem_idx);
        assert!(aliases.iter().any(|a| a == "NPF-400"));
        assert!(aliases.iter().any(|a| a == "네오프로펜"));
    }
}
