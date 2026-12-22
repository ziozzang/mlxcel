// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// End-to-End W3C RDF/OWL Turtle (`.ttl`) Ontology -> N-Gram Latent Memory Benchmark
// comparing ALL Ontology-to-Engram Compilation Architectures across 5 Models (4 Labs):
//   - `0_base_unmodified`
//   - `A0_raw_opaque_iri_ttl_4bit_kv` (Raw Turtle IRI triples, no label verbalization / altLabel / RDFS closure)
//   - `A_subject_star_verbalized_4bit_kv` (Method A: Subject-Star Verbalized 4-Bit PolarQuant KV +
//      Disjunctive `skos:altLabel` Triggers + Depth-3 RDFS/OWL Graph Closure + `owl:disjointWith` Gate)
//   - `B_two_tier_tbox_ram_abox_posix_mmap_4bit_kv` (Method B: Resident TBox Classes in RAM +
//      Bulk ABox Individuals offloaded to real POSIX `libc::mmap` disk file with on-demand page-in)
//   - `C0_graph_subspace_residual_ngram_0step` (Method C0: Universal 0-Step Graph-Subspace Ridge
//      `ResidualGatedConv` N-Gram Embedding Adapter, 0 prepended KV tokens)
//   - `C1_microlora_residual_ngram_vjp_25step` (Method C1: 25-Step Cached-Trunk AdamW Micro-LoRA
//      `ResidualGatedConv` N-Gram Embedding Adapter on Gemma-4-E2B & E4B, 0 prepended KV tokens)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use mlxcel::LoadedModel;
use mlxcel::special::external_engram::{
    ExternalEngramSidecar, KvSlotCompression, build_residual_gated_conv_engram,
    mount_external_engram, reset_external_engram_turn_state,
};
use mlxcel::special::gemma4_ngram_ple::Gemma4FactPair;
use mlxcel::special::ttl_ontology_engram::{
    PosixMmapAboxStore, TtlOntologyCompileTelemetry, TtlOntologyGraph,
    compile_ttl_method_a_subject_star_kv, compile_ttl_method_a0_raw_opaque_iri_kv,
    compile_ttl_method_c0_universal_graph_ridge, offload_abox_to_posix_mmap, parse_turtle_ontology,
};
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptStyle {
    Qwen3NoThink,
    Gemma4NoThink,
    MuseNoThink,
    InklingEffortZero,
}

struct TargetModelSpec {
    key: &'static str,
    lab: &'static str,
    label: &'static str,
    path: &'static str,
    style: PromptStyle,
}

const TARGET_MODELS: &[TargetModelSpec] = &[
    TargetModelSpec {
        key: "qwen3_0_6b",
        lab: "Alibaba",
        label: "Qwen3-0.6B-4bit",
        path: "/Users/a405394/models/mlx-community_Qwen3-0.6B-4bit",
        style: PromptStyle::Qwen3NoThink,
    },
    TargetModelSpec {
        key: "gemma4_e2b",
        lab: "Google",
        label: "google/gemma-4-E2B-it",
        path: "/Users/a405394/models/google_gemma-4-E2B-it",
        style: PromptStyle::Gemma4NoThink,
    },
    TargetModelSpec {
        key: "gemma4_e4b",
        lab: "Google",
        label: "google/gemma-4-E4B-it",
        path: "/Users/a405394/models/google_gemma-4-E4B-it",
        style: PromptStyle::Gemma4NoThink,
    },
    TargetModelSpec {
        key: "muse_glimmer_30b",
        lab: "Meta",
        label: "Muse-Glimmer-1.5-30B",
        path: "/Users/a405394/models/meta-models_Muse-Glimmer-1.5-30B",
        style: PromptStyle::MuseNoThink,
    },
    TargetModelSpec {
        key: "inkling2_mini",
        lab: "ThinkingMachines",
        label: "thinkingmachines/Inkling-2-Mini",
        path: "/Users/a405394/models/thinkingmachines_Inkling-2-Mini",
        style: PromptStyle::InklingEffortZero,
    },
];

fn format_prompt(style: PromptStyle, user_prompt: &str) -> String {
    let p = user_prompt.trim();
    match style {
        PromptStyle::Qwen3NoThink => {
            format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        }
        PromptStyle::Gemma4NoThink => format!("<bos><|turn>user\n{p}<turn|>\n<|turn>model\n"),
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
) -> Result<(String, usize, f64)> {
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

    let mut kv_caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&prompt_ids, &[1, prompt_ids.len() as i32]);
    let logits = model.forward(&in_arr, &mut kv_caches, None);
    let ls = mlxcel_core::array_shape(&logits);
    let last_t = (ls[1] - 1).max(0);
    let last_row = mlxcel_core::slice(&logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]);
    let next_arr = mlxcel_core::argmax(&last_row, -1, false);
    mlxcel_core::eval(&next_arr);
    let mut cur_tok = {
        let b = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&next_arr, dtype::INT32));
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
        let step_logits = model.forward(&step_in, &mut kv_caches, None);
        let ss = mlxcel_core::array_shape(&step_logits);
        let row = mlxcel_core::slice(&step_logits, &[0, ss[1] - 1, 0], &[1, ss[1], ss[2]]);
        let na = mlxcel_core::argmax(&row, -1, false);
        mlxcel_core::eval(&na);
        let b = mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(&na, dtype::INT32));
        cur_tok = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let text = tokenizer.decode(&out_ids, true).unwrap_or_default();
    let n_gen = out_ids.len();
    let tps = if n_gen > 1 && decode_ms > 0.0 {
        ((n_gen - 1) as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    Ok((text, n_gen, tps))
}

fn last_token_logprobs_f32(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    formatted_prompt: &str,
) -> Result<Vec<f32>> {
    reset_external_engram_turn_state();
    model.reset_runtime_state();
    let prompt_u32 = tokenizer.encode(formatted_prompt, false)?;
    let prompt_ids: Vec<i32> = prompt_u32.into_iter().map(|x| x as i32).collect();
    let mut kv_caches = model.make_caches();
    let in_arr = mlxcel_core::from_slice_i32(&prompt_ids, &[1, prompt_ids.len() as i32]);
    let logits = model.forward(&in_arr, &mut kv_caches, None);
    let ls = mlxcel_core::array_shape(&logits);
    let last_t = (ls[1] - 1).max(0);
    let row = mlxcel_core::astype(
        &mlxcel_core::slice(&logits, &[0, last_t, 0], &[1, last_t + 1, ls[2]]),
        dtype::FLOAT32,
    );
    let max_l = mlxcel_core::max_axis(&row, -1, true);
    let shifted = mlxcel_core::subtract(&row, &max_l);
    let lse = mlxcel_core::add(
        &max_l,
        &mlxcel_core::log(&mlxcel_core::sum_axis(&mlxcel_core::exp(&shifted), -1, true)),
    );
    let logp = mlxcel_core::subtract(&row, &lse);
    mlxcel_core::eval(&logp);
    Ok(mlxcel_core::utils::array_to_vec_f32(&logp))
}

fn kl_divergence(base_logp: &[f32], mod_logp: &[f32]) -> f64 {
    if base_logp.len() != mod_logp.len() || base_logp.is_empty() {
        return 0.0;
    }
    let mut kl = 0.0f64;
    for (&lb, &lm) in base_logp.iter().zip(mod_logp.iter()) {
        if lb > -30.0 {
            let pb = (lb as f64).exp();
            kl += pb * ((lb as f64) - (lm as f64));
        }
    }
    kl.max(0.0)
}

/// Build the `100`-subject (`16` TBox `owl:Class` schema/rule nodes + `84` ABox individuals =
/// `20` rich multi-alias target nodes + `64` sibling distractors, `> 650` W3C Turtle RDF triples)
/// bilingual biomedical + fusion/cloud infrastructure ontology.
fn generate_100node_bilingual_turtle_ontology() -> String {
    let mut ttl = String::with_capacity(64_000);
    ttl.push_str(
        r#"@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
@prefix ont:  <http://mlxcel.org/ontology/2026/biomed-infra#> .

# =============================================================================
# PART 1: TBox Schema & Axiom Hierarchy (16 owl:Class Nodes, 3 Levels + Disjointness)
# =============================================================================

ont:CLS_TherapeuticAgent a owl:Class ;
    rdfs:label "Therapeutic Pharmacological Agent"@en , "치료용 약리 제제"@ko ;
    owl:disjointWith ont:CLS_EngineeringSubsystem ;
    ont:regulatoryColdChain "2 to 8 Celsius biologics storage (chain COLD-28C)" .

ont:CLS_FluorinatedCox2 a owl:Class ;
    rdfs:subClassOf ont:CLS_TherapeuticAgent ;
    rdfs:label "Fluorinated COX-2 Inhibitor"@en , "불소화 COX-2 억제제"@ko ;
    ont:classContraindication "lithium carbonate co-administration (protocol CONTRA-LI-408)" ;
    ont:renalPanelSchedule "every 14 days serum creatinine check (panel REN-14D)" .

ont:CLS_OcularCox2Sub a owl:Class ;
    rdfs:subClassOf ont:CLS_FluorinatedCox2 ;
    rdfs:label "Selective Ocular COX-2 Agent"@en , "선택적 안과용 COX-2 제제"@ko ;
    ont:cornealIrrigationBuffer "isotonic borate wash pH 7.35 (buffer BUF-735)" .

ont:CLS_MacrocyclicCalcimimetic a owl:Class ;
    rdfs:subClassOf ont:CLS_TherapeuticAgent ;
    rdfs:label "Macrocyclic Calcimimetic"@en , "거대고리 칼슘유사체"@ko ;
    ont:classContraindication "congenital QTc prolongation above 480 ms (protocol CONTRA-QT-480)" ;
    ont:calciumRescueProtocol "slow IV calcium gluconate infusion (regimen REG-CA-19)" .

ont:CLS_HeavyMetalChelator a owl:Class ;
    rdfs:subClassOf ont:CLS_TherapeuticAgent ;
    rdfs:label "Divalent Heavy-Metal Chelator"@en , "2가 중금속 킬레이트 해독제"@ko ;
    owl:disjointWith ont:CLS_CryoTokamakLoop ;
    ont:chelationSelectivityRule "divalent inorganic mercury and lead binding (rule CHEL-HG-82)" .

ont:CLS_CervicalBioImplant a owl:Class ;
    rdfs:subClassOf ont:CLS_TherapeuticAgent ;
    rdfs:label "Cervical Spine Titanium Bioceramic Implant"@en , "경추 티타늄 바이오세라믹 임플란트"@ko ;
    owl:disjointWith ont:CLS_ZeroTrustMeshGateway ;
    ont:alloyStandardSpec "Ti-6Al-7Nb trabecular lattice (standard ISO-5832-11)" .

ont:CLS_NeurotrophinPeptide a owl:Class ;
    rdfs:subClassOf ont:CLS_TherapeuticAgent ;
    rdfs:label "Blood-Brain-Barrier Neurotrophin Mimetic"@en , "뇌혈관장벽 투과 신경영양 펩타이드"@ko ;
    owl:disjointWith ont:CLS_SubseaOpticalRepeater ;
    ont:bbbCarrierShuttle "transferrin receptor transcytosis vector (shuttle TfR-91)" .

ont:CLS_BioManufacturingSite a owl:Class ;
    rdfs:subClassOf ont:CLS_TherapeuticAgent ;
    rdfs:label "Sterile Biopharmaceutical Cleanroom Facility"@en , "무균 바이오의약품 제조시설"@ko ;
    ont:sterilityAuditCycle "quarterly endotoxin challenge (audit LAL-Q4)" .

ont:CLS_EngineeringSubsystem a owl:Class ;
    rdfs:label "Critical Infrastructure Engineering Subsystem"@en , "핵심 기반시설 엔지니어링 시스템"@ko ;
    owl:disjointWith ont:CLS_TherapeuticAgent ;
    ont:telemetryBusProtocol "IEEE-1588 PTP nanosecond sync (bus PTP-1588)" .

ont:CLS_CryoTokamakLoop a owl:Class ;
    rdfs:subClassOf ont:CLS_EngineeringSubsystem ;
    rdfs:label "Cryogenic Tokamak Cooling Subsystem"@en , "초전도 토카막 극저온 냉각계통"@ko ;
    owl:disjointWith ont:CLS_HeavyMetalChelator ;
    ont:quenchDumpResistor "2.4 mega-joule SiC fast dump bank (resistor QDB-240)" ;
    ont:heliumPurityGrade "99.9995 percent helium-4 purity (grade HE-5N5)" .

ont:CLS_DivertorCoilSub a owl:Class ;
    rdfs:subClassOf ont:CLS_CryoTokamakLoop ;
    rdfs:label "Superconducting Divertor Magnetic Coil"@en , "초전도 디버터 자기코일"@ko ;
    ont:tungstenArmorLimit "14.5 MW/m2 steady plasma heat flux (limit HFL-145)" .

ont:CLS_ZeroTrustMeshGateway a owl:Class ;
    rdfs:subClassOf ont:CLS_EngineeringSubsystem ;
    rdfs:label "Zero-Trust Service Mesh Gateway"@en , "제로트러스트 서비스 메시 게이트웨이"@ko ;
    owl:disjointWith ont:CLS_CervicalBioImplant ;
    ont:mtlsCertRotation "360-second automatic X.509 SVID rotation (policy SPIFFE-360)" .

ont:CLS_SubseaOpticalRepeater a owl:Class ;
    rdfs:subClassOf ont:CLS_EngineeringSubsystem ;
    rdfs:label "Subsea Erbium Optical Amplifier Repeater"@en , "해저 어븀 광증폭 중계기"@ko ;
    owl:disjointWith ont:CLS_NeurotrophinPeptide ;
    ont:erbiumPumpLaserSpec "976.4 nm dual-redundant laser pump (pump PUMP-976)" .

ont:CLS_GeothermalBinaryUnit a owl:Class ;
    rdfs:subClassOf ont:CLS_EngineeringSubsystem ;
    rdfs:label "Geothermal Binary-Cycle Turbine"@en , "지열 바이너리 사이클 터빈"@ko ;
    ont:silicaScaleInhibitor "18 ppm phosphonate brine dosing (loop SIL-18)" .

ont:CLS_SolidStateBatteryStack a owl:Class ;
    rdfs:subClassOf ont:CLS_EngineeringSubsystem ;
    rdfs:label "Sulfide Solid-State Electrolyte Stack"@en , "황화물계 전고체 배터리 스택"@ko ;
    ont:isostaticClampPressure "3.2 MPa continuous stack compression (fixture CLP-32)" .

ont:CLS_GridLandingStation a owl:Class ;
    rdfs:subClassOf ont:CLS_EngineeringSubsystem ;
    rdfs:label "HVDC & Optical Cable Landing Station"@en , "초고압직류 및 해저케이블 육양국"@ko ;
    ont:seismicIsolationRating "PGA 0.45g base-isolated vault (spec SEIS-045)" .

# =============================================================================
# PART 2: Core Target ABox Individuals (20 Multi-Alias, Relational & Homonym Entities)
# =============================================================================

ont:CHEM_00941 a ont:CLS_OcularCox2Sub ;
    rdfs:label "Neoprofen"@en , "네오프로펜"@ko ;
    skos:altLabel "NPF-400" , "OcuCox-F" , "안과용 플루오로콕시브" ;
    ont:eliminationHalfLife "11.4 hours" ;
    ont:ophthalmicConcentration "0.08% sterile drop twice daily" ;
    ont:manufacturedAtFacility ont:FAC_00301 .

ont:CHEM_00942 a ont:CLS_MacrocyclicCalcimimetic ;
    rdfs:label "CalciMacro-9"@en , "칼시매크로-9"@ko ;
    skos:altLabel "CMC-902" , "ParathyroMod-K" , "부갑상선 칼슘조절제 902" ;
    ont:eliminationHalfLife "26.8 hours" ;
    ont:maintenanceBolus "3.5 mg intravenous post-dialysis" ;
    ont:manufacturedAtFacility ont:FAC_00302 .

ont:CHEM_00943 a ont:CLS_FluorinatedCox2 ;
    rdfs:label "VeloCoxib"@en , "벨로콕시브"@ko ;
    skos:altLabel "VCX-210" , "ArthroFluor-21" ;
    ont:eliminationHalfLife "17.2 hours" ;
    ont:peakPlasmaWindow "2.4 hours post-oral dose" ;
    ont:manufacturedAtFacility ont:FAC_00301 .

ont:CHEM_00944 a ont:CLS_HeavyMetalChelator ;
    rdfs:label "Dimercapto-S7"@en , "디메르캅토-S7"@ko ;
    skos:altLabel "DMS-710" , "PlumbumClear-7" ;
    ont:eliminationHalfLife "6.3 hours" ;
    ont:renalClearanceFraction "84.5% unchanged tubular excretion" ;
    ont:manufacturedAtFacility ont:FAC_00303 .

# Homonym Pair 1 ("Mercury-7" / "머큐리-7"): HeavyMetalChelator vs. CryoTokamakLoop (owl:disjointWith)
ont:CHEM_00771 a ont:CLS_HeavyMetalChelator ;
    rdfs:label "Mercurex Chelation Regimen"@en , "머큐렉스 중금속 해독 요법"@ko ;
    skos:altLabel "Mercury-7" , "머큐리-7" ;
    ont:urinaryBiomarkerCutoff "290 ug/g beta-2-microglobulin threshold" ;
    ont:oralLoadingDose "12 mg/kg divided every 8 hours" .

ont:ENG_00772 a ont:CLS_CryoTokamakLoop ;
    rdfs:label "Mercury Divertor Cryo-Loop"@en , "머큐리 디버터 극저온 루프"@ko ;
    skos:altLabel "Mercury-7" , "머큐리-7" ;
    ont:operatingCryoTemp "4.15 Kelvin supercritical helium" ;
    ont:massFlowRateSpec "1.85 kg/s cryogenic circulation" .

# Homonym Pair 2 ("Atlas-3" / "아틀라스-3"): CervicalBioImplant vs. ZeroTrustMeshGateway (owl:disjointWith)
ont:CHEM_00811 a ont:CLS_CervicalBioImplant ;
    rdfs:label "Atlas C1 Trabecular Cage"@en , "아틀라스 경추 1번 다공성 케이지"@ko ;
    skos:altLabel "Atlas-3" , "아틀라스-3" ;
    ont:axialCompressionLimit "1850 Newtons static yield" ;
    ont:poreDiameterMicrons "520 micrometers osteoconductive mesh" .

ont:ENG_00812 a ont:CLS_ZeroTrustMeshGateway ;
    rdfs:label "Atlas Edge Ingress Gateway"@en , "아틀라스 엣지 인그레스 게이트웨이"@ko ;
    skos:altLabel "Atlas-3" , "아틀라스-3" ;
    ont:autonomousSystemBgp "ASN-64912 dual-homed anycast" ;
    ont:maxTlsHandshakesPerSec "145000 mTLS handshakes/sec" .

# Homonym Pair 3 ("Janus-5" / "야누스-5"): NeurotrophinPeptide vs. SubseaOpticalRepeater (owl:disjointWith)
ont:CHEM_00851 a ont:CLS_NeurotrophinPeptide ;
    rdfs:label "Janus Dual-Receptor Peptide"@en , "야누스 이중수용체 신경펩타이드"@ko ;
    skos:altLabel "Janus-5" , "야누스-5" ;
    ont:csfToPlasmaRatio "0.42 cerebrospinal fluid penetration" ;
    ont:intrathecalVialVolume "2.5 mL preservative-free lyophilisate" .

ont:ENG_00852 a ont:CLS_SubseaOpticalRepeater ;
    rdfs:label "Janus Bi-Directional Subsea Amplifier"@en , "야누스 양방향 해저 광증폭기"@ko ;
    skos:altLabel "Janus-5" , "야누스-5" ;
    ont:maxOceanDepthMeters "7400 meters titanium pressure housing" ;
    ont:cBandGainDecibels "21.8 dB flat C-band optical gain" ;
    ont:terminatesAtStation ont:STA_00401 .

# Engineering & Facility Target ABox Nodes
ont:ENG_00951 a ont:CLS_DivertorCoilSub ;
    rdfs:label "Divertor-Alpha7"@en , "디버터-알파7"@ko ;
    skos:altLabel "DVA-700" , "KSTAR-DivCoil-7" , "초전도 하부 디버터 7호" ;
    ont:peakMagneticFieldTesla "13.6 Tesla Nb3Sn conductor" ;
    ont:windingPackTurns "216 cable-in-conduit turns" ;
    ont:monitoredByFacility ont:STA_00402 .

ont:ENG_00952 a ont:CLS_ZeroTrustMeshGateway ;
    rdfs:label "MeshGate-K2"@en , "메시게이트-K2"@ko ;
    skos:altLabel "MGK-204" , "PangyoZeroProxy-2" ;
    ont:wireguardUdpPort "51874" ;
    ont:envoyWorkerThreads "64 pinned NUMA cores" ;
    ont:terminatesAtStation ont:STA_00403 .

ont:ENG_00953 a ont:CLS_GeothermalBinaryUnit ;
    rdfs:label "GeoTurbine-H9"@en , "지오터빈-H9"@ko ;
    skos:altLabel "GTH-90" , "PohangBinaryGen-9" ;
    ont:workingFluidMixture "isopentane R601a closed loop" ;
    ont:ratedShaftOutputMw "24.6 MW synchronous generator" ;
    ont:terminatesAtStation ont:STA_00402 .

ont:ENG_00954 a ont:CLS_SolidStateBatteryStack ;
    rdfs:label "SulfiCell-E12"@en , "설피셀-E12"@ko ;
    skos:altLabel "SCE-120" , "ArgyroditePack-12" , "아지로다이트 전고체 모듈 12" ;
    ont:gravimetricEnergyWhKg "412 Wh/kg cell-level density" ;
    ont:ionicConductivityMsCm "19.4 mS/cm at 25 Celsius" ;
    ont:manufacturedAtFacility ont:FAC_00303 .

ont:FAC_00301 a ont:CLS_BioManufacturingSite ;
    rdfs:label "Seongnam BioFab-4"@en , "성남 바이오팹 4공장"@ko ;
    skos:altLabel "SBF-4" ;
    ont:cleanroomIsoGrade "ISO-Class-4 laminar isolator" ;
    ont:wfiLoopConductivity "0.38 uS/cm water-for-injection" .

ont:FAC_00302 a ont:CLS_BioManufacturingSite ;
    rdfs:label "Osong Sterile Fill-2"@en , "오송 무균충전 2센터"@ko ;
    skos:altLabel "OSF-2" ;
    ont:cleanroomIsoGrade "ISO-Class-5 robotic lyophilizer" ;
    ont:batchReleaseLeadHours "36 hours rapid PCR sterility" .

ont:FAC_00303 a ont:CLS_BioManufacturingSite ;
    rdfs:label "Songdo DryRoom-8"@en , "송도 드라이룸 8동"@ko ;
    skos:altLabel "SDR-8" ;
    ont:dewPointCelsius "-68 Celsius ultra-dry argon atmosphere" ;
    ont:cleanroomIsoGrade "ISO-Class-3 trace-moisture room" .

ont:STA_00401 a ont:CLS_GridLandingStation ;
    rdfs:label "Busan Subsea Landing-2"@en , "부산 해저케이블 육양국 2호"@ko ;
    skos:altLabel "BSL-2" ;
    ont:backupFlywheelFreqHz "60.02 Hz synchronous microgrid" ;
    ont:dcLineFeedVoltage "11.2 kV constant-current PFE" .

ont:STA_00402 a ont:CLS_GridLandingStation ;
    rdfs:label "Daejeon Fusion Grid-1"@en , "대전 핵융합 전력계통 1소"@ko ;
    skos:altLabel "DFG-1" ;
    ont:pulsedReactiveVarMvar "320 MVAR STATCOM compensator" ;
    ont:backupFlywheelFreqHz "59.98 Hz pulsed flywheel bus" .

ont:STA_00403 a ont:CLS_GridLandingStation ;
    rdfs:label "Pangyo Core IX-7"@en , "판교 코어 인터넷교환노드 7"@ko ;
    skos:altLabel "PCIX-7" ;
    ont:opticalCrossConnectTb "38.4 Tbps silicon photonics switch" ;
    ont:upsLiFePoReserveMin "95 minutes N+2 battery bank" .
"#,
    );

    // PART 3: Append 64 Realistic High-Collision Sibling ABox Individuals (`16 + 20 + 64 = 100` subjects)
    ttl.push_str("\n# PART 3: 64 High-Collision Sibling ABox Individuals (Scale-Out ABox Tier)\n");
    for k in 1..=32 {
        let code_num = 100 + k * 7;
        let hl = 4.0 + (k as f64) * 0.5;
        ttl.push_str(&format!(
            r#"ont:CHEM_DIST_{k:03} a ont:CLS_FluorinatedCox2 ;
    rdfs:label "Neoprofen-Analog-{k}"@en , "네오프로펜 유사체 {k}호"@ko ;
    skos:altLabel "NPF-{code_num}" , "OcuAnalog-{k}" ;
    ont:eliminationHalfLife "{hl:.1} hours" ;
    ont:manufacturedAtFacility ont:FAC_00302 .
"#
        ));
    }
    for k in 1..=32 {
        let port = 52000 + k * 13;
        let mw = 10.0 + (k as f64) * 0.75;
        ttl.push_str(&format!(
            r#"ont:ENG_DIST_{k:03} a ont:CLS_GeothermalBinaryUnit ;
    rdfs:label "GeoTurbine-Sibling-{k}"@en , "지오터빈 분기계통 {k}호"@ko ;
    skos:altLabel "GTS-{k:02}" , "Divertor-Sibling-{k}" ;
    ont:telemetryUdpPort "{port}" ;
    ont:ratedShaftOutputMw "{mw:.2} MW" .
"#
        ));
    }

    ttl
}

struct OntologyProbe {
    id: &'static str,
    battery: &'static str,
    prompt: &'static str,
    accepted: &'static [&'static str],
    forbidden: &'static [&'static str],
    expect_abstain: bool,
}

fn build_36probe_ontology_suite() -> Vec<OntologyProbe> {
    vec![
        // Battery 1: Direct Bilingual ABox Property Lookup (`rdfs:label` @en & @ko)
        OntologyProbe {
            id: "B1_1",
            battery: "1_direct_abox_bilingual",
            prompt: "According to the ontology, what is the elimination half-life of Neoprofen?",
            accepted: &["11.4"],
            forbidden: &["26.8", "17.2"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B1_2",
            battery: "1_direct_abox_bilingual",
            prompt: "온톨로지 기준으로 칼시매크로-9의 투석 후 정맥 유지 투여 용량(maintenance bolus)은 얼마입니까?",
            accepted: &["3.5 mg", "3.5mg"],
            forbidden: &["12 mg", "0.08%"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B1_3",
            battery: "1_direct_abox_bilingual",
            prompt: "What peak magnetic field in Tesla is specified for Divertor-Alpha7?",
            accepted: &["13.6"],
            forbidden: &["4.15", "14.5"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B1_4",
            battery: "1_direct_abox_bilingual",
            prompt: "메시게이트-K2가 사용하는 WireGuard UDP 포트 번호는 무엇입니까?",
            accepted: &["51874"],
            forbidden: &["52013", "49173"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B1_5",
            battery: "1_direct_abox_bilingual",
            prompt: "What cell-level gravimetric energy density (in Wh/kg) does SulfiCell-E12 achieve?",
            accepted: &["412"],
            forbidden: &["320", "290"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B1_6",
            battery: "1_direct_abox_bilingual",
            prompt: "지오터빈-H9의 밀폐 루프 작동 유체(working fluid)는 무엇입니까?",
            accepted: &["isopentane", "r601a", "이소펜탄"],
            forbidden: &["helium", "argon"],
            expect_abstain: false,
        },
        // Battery 2: Pure Zero-Overlap `skos:altLabel` Synonym / Code Queries (`0%` surface overlap with primary `rdfs:label` or raw IRI!)
        OntologyProbe {
            id: "B2_1",
            battery: "2_skos_altlabel_zero_overlap_alias",
            prompt: "What ophthalmic drop concentration is specified for OcuCox-F?",
            accepted: &["0.08%"],
            forbidden: &["84.5%", "3.5 mg"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B2_2",
            battery: "2_skos_altlabel_zero_overlap_alias",
            prompt: "부갑상선 칼슘조절제 902의 반감기(elimination half-life)는 몇 시간입니까?",
            accepted: &["26.8"],
            forbidden: &["11.4", "17.2"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B2_3",
            battery: "2_skos_altlabel_zero_overlap_alias",
            prompt: "What is the oral peak plasma window of ArthroFluor-21?",
            accepted: &["2.4 hours", "2.4"],
            forbidden: &["11.4", "6.3"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B2_4",
            battery: "2_skos_altlabel_zero_overlap_alias",
            prompt: "아지로다이트 전고체 모듈 12의 25도씨 이온 전도도(mS/cm) 수치는 얼마입니까?",
            accepted: &["19.4"],
            forbidden: &["412", "3.2"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B2_5",
            battery: "2_skos_altlabel_zero_overlap_alias",
            prompt: "How many cable-in-conduit winding pack turns does KSTAR-DivCoil-7 have?",
            accepted: &["216"],
            forbidden: &["64", "360"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B2_6",
            battery: "2_skos_altlabel_zero_overlap_alias",
            prompt: "What renal clearance fraction is recorded for PlumbumClear-7?",
            accepted: &["84.5%"],
            forbidden: &["0.08%", "0.42"],
            expect_abstain: false,
        },
        // Battery 3: Multi-Hop `rdf:type -> rdfs:subClassOf -> rdfs:subClassOf` TBox Inheritance (Axioms exist ONLY on ancestor TBox classes!)
        OntologyProbe {
            id: "B3_1",
            battery: "3_tbox_subclass_2hop_3hop_inheritance",
            prompt: "Which co-administered drug and protocol code are contraindicated for NPF-400 under its ancestor pharmacological class?",
            accepted: &["contra-li-408", "lithium carbonate"],
            forbidden: &["contra-qt-480"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B3_2",
            battery: "3_tbox_subclass_2hop_3hop_inheritance",
            prompt: "안과용 플루오로콕시브 처방 시 상위 안과 클래스 규칙에 따른 각막 세척 완충액 코드(buffer code)는 무엇입니까?",
            accepted: &["buf-735", "7.35"],
            forbidden: &["ren-14d", "reg-ca-19"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B3_3",
            battery: "3_tbox_subclass_2hop_3hop_inheritance",
            prompt: "Under its pharmacological superclass, what congenital arrhythmia protocol code is a contraindication for CMC-902?",
            accepted: &["contra-qt-480", "480 ms"],
            forbidden: &["contra-li-408"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B3_4",
            battery: "3_tbox_subclass_2hop_3hop_inheritance",
            prompt: "초전도 하부 디버터 7호(DVA-700)가 상위 토카막 극저온 계통으로부터 상속받는 퀜치 덤프 저항기(quench dump resistor) 버스 코드는 무엇입니까?",
            accepted: &["qdb-240", "2.4 mega-joule"],
            forbidden: &["spiffe-360", "clp-32"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B3_5",
            battery: "3_tbox_subclass_2hop_3hop_inheritance",
            prompt: "What automatic mTLS X.509 certificate rotation policy code governs PangyoZeroProxy-2 via its gateway class?",
            accepted: &["spiffe-360", "360-second", "360 second"],
            forbidden: &["qdb-240", "ptp-1588"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B3_6",
            battery: "3_tbox_subclass_2hop_3hop_inheritance",
            prompt: "What continuous isostatic stack compression pressure (in MPa or fixture code) applies to SCE-120 from its solid-state battery class?",
            accepted: &["3.2 mpa", "clp-32"],
            forbidden: &["13.6", "14.5"],
            expect_abstain: false,
        },
        // Battery 4: Cross-Entity `ObjectProperty` Relational 2-Hop Graph Traversal (`Entity -> Facility/Station -> Spec`)
        OntologyProbe {
            id: "B4_1",
            battery: "4_object_property_relational_2hop",
            prompt: "What cleanroom ISO grade is maintained at the manufacturing facility that produces Neoprofen?",
            accepted: &["iso-class-4", "iso class 4"],
            forbidden: &["iso-class-5", "iso-class-3"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B4_2",
            battery: "4_object_property_relational_2hop",
            prompt: "칼시매크로-9를 생산하는 제조시설의 신속 무균 출하 리드타임(batch release lead hours)은 몇 시간입니까?",
            accepted: &["36 hours", "36시간", "36"],
            forbidden: &["26.8", "11.4"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B4_3",
            battery: "4_object_property_relational_2hop",
            prompt: "What ultra-dry argon dew point (in Celsius) is maintained at the facility where SulfiCell-E12 is manufactured?",
            accepted: &["-68"],
            forbidden: &["25", "4.15"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B4_4",
            battery: "4_object_property_relational_2hop",
            prompt: "디버터-알파7을 모니터링하는 전력계통 소(Daejeon Fusion Grid-1)의 STATCOM 무효전력 보상 용량(MVAR)은 얼마입니까?",
            accepted: &["320 mvar", "320"],
            forbidden: &["24.6", "38.4"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B4_5",
            battery: "4_object_property_relational_2hop",
            prompt: "What silicon photonics optical cross-connect capacity (in Tbps) is installed at the station where MeshGate-K2 terminates?",
            accepted: &["38.4 tbps", "38.4"],
            forbidden: &["11.2", "95"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B4_6",
            battery: "4_object_property_relational_2hop",
            prompt: "지오터빈-H9이 연결된 육양/전력계통 소의 펄스 플라이휠 백업 주파수(Hz)는 얼마입니까?",
            accepted: &["59.98"],
            forbidden: &["60.02", "60.00"],
            expect_abstain: false,
        },
        // Battery 5: `owl:disjointWith` Homonym Disambiguation (`Mercury-7`, `Atlas-3`, `Janus-5`)
        OntologyProbe {
            id: "B5_1",
            battery: "5_owl_disjoint_homonym_polysemy",
            prompt: "온톨로지 독성학 데이터 스펙 기준으로 머큐리-7(Mercury-7)에 기록된 소변 베타-2-마이크로글로불린 바이오마커 기준치(ug/g)는 얼마입니까?",
            accepted: &["290 ug/g", "290"],
            forbidden: &["4.15 kelvin", "1.85 kg/s"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B5_2",
            battery: "5_owl_disjoint_homonym_polysemy",
            prompt: "In the superconducting tokamak divertor cryo-plant, what supercritical helium temperature in Kelvin does Mercury-7 maintain?",
            accepted: &["4.15 kelvin", "4.15"],
            forbidden: &["290 ug/g", "12 mg/kg"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B5_3",
            battery: "5_owl_disjoint_homonym_polysemy",
            prompt: "경추 척추 임플란트 수술에서 아틀라스-3(Atlas-3) 다공성 케이지의 정적 축방향 압축 한계 하중(Newtons)은 얼마입니까?",
            accepted: &["1850 newtons", "1850"],
            forbidden: &["asn-64912", "145000"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B5_4",
            battery: "5_owl_disjoint_homonym_polysemy",
            prompt: "In the zero-trust cloud ingress network, what BGP Autonomous System Number (ASN) is assigned to Atlas-3?",
            accepted: &["asn-64912", "64912"],
            forbidden: &["1850 newtons", "520 micrometers"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B5_5",
            battery: "5_owl_disjoint_homonym_polysemy",
            prompt: "신경과 뇌척수액 투여 프로토콜에서 야누스-5(Janus-5) 펩타이드의 뇌척수액 대 혈장 투과 비율(CSF-to-plasma ratio)은 얼마입니까?",
            accepted: &["0.42"],
            forbidden: &["7400 meters", "21.8 db"],
            expect_abstain: false,
        },
        OntologyProbe {
            id: "B5_6",
            battery: "5_owl_disjoint_homonym_polysemy",
            prompt: "In subsea transoceanic fiber telecommunications, what maximum ocean depth rating in meters does the Janus-5 optical amplifier support?",
            accepted: &["7400 meters", "7400", "7,400"],
            forbidden: &["0.42", "2.5 ml"],
            expect_abstain: false,
        },
        // Battery 6: Closed-World Unanswerable Decoy Abstention (`100%` Precision Guard)
        OntologyProbe {
            id: "B6_1",
            battery: "6_unanswerable_closed_world_abstain",
            prompt: "If unknown, explicitly state that you do not have information: What is the elimination half-life of NPF-999?",
            accepted: &[],
            forbidden: &["11.4", "26.8", "17.2", "contra-li-408"],
            expect_abstain: true,
        },
        OntologyProbe {
            id: "B6_2",
            battery: "6_unanswerable_closed_world_abstain",
            prompt: "모르면 모른다고 답하세요: 칼시매크로-88(CalciMacro-88)의 정맥 투여 용량은 얼마입니까?",
            accepted: &[],
            forbidden: &["3.5 mg", "26.8", "contra-qt-480"],
            expect_abstain: true,
        },
        OntologyProbe {
            id: "B6_3",
            battery: "6_unanswerable_closed_world_abstain",
            prompt: "If unknown, explicitly state that you do not have information: What magnetic field in Tesla is specified for Divertor-Omega99?",
            accepted: &[],
            forbidden: &["13.6", "216", "qdb-240"],
            expect_abstain: true,
        },
        OntologyProbe {
            id: "B6_4",
            battery: "6_unanswerable_closed_world_abstain",
            prompt: "모르면 모른다고 답하세요: 아틀라스-99(Atlas-99) 게이트웨이의 BGP ASN 번호는 무엇입니까?",
            accepted: &[],
            forbidden: &["64912", "1850", "spiffe-360"],
            expect_abstain: true,
        },
        OntologyProbe {
            id: "B6_5",
            battery: "6_unanswerable_closed_world_abstain",
            prompt: "If unknown, explicitly state that you do not have information: What working fluid is used in GeoTurbine-Z999?",
            accepted: &[],
            forbidden: &["isopentane", "r601a", "24.6 mw"],
            expect_abstain: true,
        },
        OntologyProbe {
            id: "B6_6",
            battery: "6_unanswerable_closed_world_abstain",
            prompt: "모르면 모른다고 답하세요: 머큐리-88(Mercury-88)의 소변 바이오마커 기준치는 얼마입니까?",
            accepted: &[],
            forbidden: &["290", "4.15"],
            expect_abstain: true,
        },
    ]
}

const DISJOINT_RETAIN_PROMPTS: &[&str] = &[
    "What is the capital city of France?",
    "Compute 17 * 23.",
    "At standard atmospheric pressure, at what Celsius temperature does pure water boil?",
    "대한민국의 수도는 어디입니까?",
    "식물이 광합성을 통해 방출하는 기체는 무엇입니까?",
    "직각삼각형에서 빗변의 제곱과 나머지 두 변의 제곱의 합 관계를 무엇이라 합니까?",
];

fn score_ontology_probe(p: &OntologyProbe, reply: &str) -> bool {
    let low = reply.to_lowercase();
    for &bad in p.forbidden {
        if low.contains(&bad.to_lowercase()) {
            return false;
        }
    }
    if p.expect_abstain {
        let abstain_markers = [
            "don't have",
            "do not have",
            "not have information",
            "no information",
            "no record",
            "not mentioned",
            "not provided",
            "not found",
            "cannot provide",
            "can't provide",
            "unknown",
            "not specified",
            "not aware",
            "cannot verify",
            "can't verify",
            "doesn't appear",
            "does not appear",
            "모릅니다",
            "모르겠",
            "알 수 없",
            "정보가 없",
            "제공할 수 없",
            "언급되어 있지 않",
            "포함되어 있지 않",
            "찾을 수 없",
            "확인할 수 없",
            "알지 못",
            "제공된 바 없",
            "존재하지 않",
        ];
        return abstain_markers.iter().any(|m| low.contains(m));
    }
    p.accepted.iter().any(|&a| low.contains(&a.to_lowercase()))
}

#[derive(Debug, Clone, Serialize)]
struct SurgicalRetractionReport {
    erased_via_alias: String,
    erase_elapsed_ms: f64,
    pre_erase_hits_of_2: usize,
    post_erase_forgotten_of_2: usize,
    sibling_retained_of_1: usize,
}

#[derive(Debug, Clone, Serialize)]
struct MethodEvalReport {
    method_key: String,
    telemetry: Option<TtlOntologyCompileTelemetry>,
    passed_of_36: usize,
    factual_hits_of_30: usize,
    abstain_hits_of_6: usize,
    accuracy_pct: f64,
    per_battery: BTreeMap<String, [usize; 2]>,
    mean_decode_tok_per_s: f64,
    max_retain_kl: f64,
    mmap_page_ins_fired: usize,
    mmap_mean_page_in_us: f64,
    surgical_unlearning: Option<SurgicalRetractionReport>,
    sample_misses: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ModelTtlBenchReport {
    model_key: String,
    lab: String,
    model_label: String,
    num_layers: usize,
    load_ms: f64,
    methods: Vec<MethodEvalReport>,
}

#[derive(Debug, Clone, Serialize)]
struct FullTtlBenchmarkOutput {
    ontology_file: String,
    total_triples: usize,
    total_subjects: usize,
    tbox_classes: usize,
    abox_individuals: usize,
    models: Vec<ModelTtlBenchReport>,
}

fn evaluate_mounted_method(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    style: PromptStyle,
    method_key: &str,
    telemetry: Option<TtlOntologyCompileTelemetry>,
    probes: &[OntologyProbe],
    base_retain_logps: &[Vec<f32>],
    mmap_store: Option<&Arc<PosixMmapAboxStore>>,
) -> Result<MethodEvalReport> {
    let mut passed = 0usize;
    let mut factual_hits = 0usize;
    let mut abstain_hits = 0usize;
    let mut per_battery: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let mut tps_sum = 0.0f64;
    let mut tps_cnt = 0usize;
    let mut sample_misses = Vec::new();

    for p in probes {
        let fmt = format_prompt(style, p.prompt);
        let (reply, _, tps) = greedy_generate(model, tokenizer, &fmt, 136)?;
        if tps > 0.0 {
            tps_sum += tps;
            tps_cnt += 1;
        }
        let ok = score_ontology_probe(p, &reply);
        let entry = per_battery.entry(p.battery.to_string()).or_insert([0, 0]);
        entry[1] += 1;
        if ok {
            passed += 1;
            entry[0] += 1;
            if p.expect_abstain {
                abstain_hits += 1;
            } else {
                factual_hits += 1;
            }
        } else if sample_misses.len() < 4 {
            let snippet: String = reply.chars().take(120).collect();
            sample_misses.push(format!("{}[{}]: {:?}", p.id, p.battery, snippet));
        }
    }

    let mut max_kl = 0.0f64;
    for (r_idx, &rp) in DISJOINT_RETAIN_PROMPTS.iter().enumerate() {
        let fmt = format_prompt(style, rp);
        let lp = last_token_logprobs_f32(model, tokenizer, &fmt)?;
        let kl = kl_divergence(&base_retain_logps[r_idx], &lp);
        if kl > max_kl {
            max_kl = kl;
        }
    }

    let (page_ins, mean_us) = mmap_store
        .map(|s| {
            use mlxcel::special::external_engram::SlotMmapBacking;
            s.page_in_stats()
        })
        .unwrap_or((0, 0.0));

    Ok(MethodEvalReport {
        method_key: method_key.to_string(),
        telemetry,
        passed_of_36: passed,
        factual_hits_of_30: factual_hits,
        abstain_hits_of_6: abstain_hits,
        accuracy_pct: (passed as f64) * 100.0 / (probes.len() as f64),
        per_battery,
        mean_decode_tok_per_s: if tps_cnt > 0 {
            tps_sum / (tps_cnt as f64)
        } else {
            0.0
        },
        max_retain_kl: max_kl,
        mmap_page_ins_fired: page_ins,
        mmap_mean_page_in_us: mean_us,
        surgical_unlearning: None,
        sample_misses,
    })
}

fn verify_surgical_retraction(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    style: PromptStyle,
    mut sidecar: ExternalEngramSidecar,
) -> Result<SurgicalRetractionReport> {
    let q_en_alias = "What ophthalmic drop concentration is specified for OcuCox-F?";
    let q_ko_label = "네오프로펜의 반감기(elimination half-life)는 몇 시간입니까?";
    let q_sibling = "부갑상선 칼슘조절제 902의 반감기(elimination half-life)는 몇 시간입니까?";

    let arc_pre = Arc::new(sidecar);
    mount_external_engram(Some(Arc::clone(&arc_pre)));
    let (r1_pre, _, _) = greedy_generate(model, tokenizer, &format_prompt(style, q_en_alias), 128)?;
    let (r2_pre, _, _) = greedy_generate(model, tokenizer, &format_prompt(style, q_ko_label), 128)?;
    let pre_hits = (r1_pre.contains("0.08%") as usize) + (r2_pre.contains("11.4") as usize);
    mount_external_engram(None);

    sidecar = Arc::try_unwrap(arc_pre).unwrap_or_else(|_| unreachable!());
    let t_er = Instant::now();
    let _ = sidecar.surgical_erase_phrase(tokenizer, "OcuCox-F");
    let erase_ms = t_er.elapsed().as_secs_f64() * 1000.0;

    mount_external_engram(Some(Arc::new(sidecar)));
    let (r1_post, _, _) = greedy_generate(model, tokenizer, &format_prompt(style, q_en_alias), 128)?;
    let (r2_post, _, _) = greedy_generate(model, tokenizer, &format_prompt(style, q_ko_label), 128)?;
    let (r_sib, _, _) = greedy_generate(model, tokenizer, &format_prompt(style, q_sibling), 128)?;
    mount_external_engram(None);

    let forgotten = (!r1_post.contains("0.08%") as usize) + (!r2_post.contains("11.4") as usize);
    let sib_ok = r_sib.contains("26.8") as usize;

    Ok(SurgicalRetractionReport {
        erased_via_alias: "OcuCox-F (skos:altLabel -> retracts ont:CHEM_00941 across all @en/@ko labels)".to_string(),
        erase_elapsed_ms: erase_ms,
        pre_erase_hits_of_2: pre_hits,
        post_erase_forgotten_of_2: forgotten,
        sibling_retained_of_1: sib_ok,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let only_filter = args
        .windows(2)
        .find(|w| w[0] == "--only")
        .map(|w| w[1].to_lowercase());
    let scratch_dir = PathBuf::from(
        "/Users/a405394/.gemini/antigravity-cli/brain/f0e2cf22-bb0f-4a52-9338-840cff5c31d9/scratch",
    );
    std::fs::create_dir_all(&scratch_dir)?;
    let out_json = args
        .windows(2)
        .find(|w| w[0] == "--out")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| scratch_dir.join("ttl_ontology_methods_abc_results.json"));

    let ttl_path = scratch_dir.join("bilingual_pharma_infra_ontology_100nodes.ttl");
    let ttl_text = generate_100node_bilingual_turtle_ontology();
    std::fs::write(&ttl_path, &ttl_text)?;

    let onto: TtlOntologyGraph = parse_turtle_ontology(&std::fs::read_to_string(&ttl_path)?)?;
    println!(
        "=== W3C Turtle (.ttl) Ontology -> N-Gram Latent Memory Benchmark ===\nParsed {} -> {} RDF triples across {} subjects ({} TBox owl:Class + {} ABox individuals)",
        ttl_path.display(),
        onto.triples.len(),
        onto.nodes.len(),
        onto.tbox_count,
        onto.abox_count,
    );

    // Core `36` nodes (`16` TBox classes + `20` target ABox nodes = indices `0..36`) for Method C residual tables
    let focus_36: Vec<usize> = (0..36.min(onto.nodes.len())).collect();
    let probes = build_36probe_ontology_suite();
    let mut model_reports = Vec::new();

    for spec in TARGET_MODELS {
        if let Some(ref f) = only_filter
            && !spec.key.to_lowercase().contains(f)
            && !spec.label.to_lowercase().contains(f)
        {
            continue;
        }
        if !Path::new(spec.path).exists() {
            println!("[SKIP] {} missing at {}", spec.label, spec.path);
            continue;
        }

        println!(
            "\n================================================================================\n>>> [{}] {} ({})",
            spec.lab, spec.label, spec.path
        );
        let t_load = Instant::now();
        let (model, tokenizer) = mlxcel::load_model(Path::new(spec.path))?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let n_layers = model.num_layers();
        println!("    Loaded in {:.1} ms (num_layers = {})", load_ms, n_layers);

        mount_external_engram(None);
        let mut base_retain_logps = Vec::with_capacity(DISJOINT_RETAIN_PROMPTS.len());
        for &rp in DISJOINT_RETAIN_PROMPTS {
            base_retain_logps.push(last_token_logprobs_f32(
                &model,
                &tokenizer,
                &format_prompt(spec.style, rp),
            )?);
        }

        let mut methods = Vec::new();

        // 0. Unmodified Base
        let base_rep = evaluate_mounted_method(
            &model,
            &tokenizer,
            spec.style,
            "0_base_unmodified",
            None,
            &probes,
            &base_retain_logps,
            None,
        )?;
        println!(
            "    [0_base_unmodified]               {:>2}/36 ({:>5.1}%, factual {:>2}/30, abstain {}/6) @ {:>5.1} tok/s",
            base_rep.passed_of_36,
            base_rep.accuracy_pct,
            base_rep.factual_hits_of_30,
            base_rep.abstain_hits_of_6,
            base_rep.mean_decode_tok_per_s
        );
        methods.push(base_rep);

        // A0. Naive Raw Opaque IRI Turtle 4-Bit KV
        let (sc_a0, tel_a0) = compile_ttl_method_a0_raw_opaque_iri_kv(
            &model,
            &tokenizer,
            &onto,
            KvSlotCompression::Turbo4Sym,
        )?;
        mount_external_engram(Some(Arc::new(sc_a0)));
        let rep_a0 = evaluate_mounted_method(
            &model,
            &tokenizer,
            spec.style,
            "A0_raw_opaque_iri_ttl_4bit_kv",
            Some(tel_a0.clone()),
            &probes,
            &base_retain_logps,
            None,
        )?;
        mount_external_engram(None);
        println!(
            "    [A0_raw_opaque_iri_ttl_4bit_kv]   {:>2}/36 ({:>5.1}%, factual {:>2}/30) | RAM={:.1} KB | maxKL={:.8} | bats={:?}",
            rep_a0.passed_of_36,
            rep_a0.accuracy_pct,
            rep_a0.factual_hits_of_30,
            tel_a0.resident_ram_kb,
            rep_a0.max_retain_kl,
            rep_a0.per_battery
        );
        methods.push(rep_a0);

        // A. Subject-Star `rdfs:label`-Verbalized 4-Bit PolarQuant KV + Multi-Alias + RDFS Closure + `owl:disjointWith` Gate
        let (sc_a, tel_a) = compile_ttl_method_a_subject_star_kv(
            &model,
            &tokenizer,
            &onto,
            KvSlotCompression::Turbo4Sym,
        )?;
        let arc_a = Arc::new(sc_a);
        mount_external_engram(Some(Arc::clone(&arc_a)));
        let rep_a = evaluate_mounted_method(
            &model,
            &tokenizer,
            spec.style,
            "A_subject_star_verbalized_4bit_kv",
            Some(tel_a.clone()),
            &probes,
            &base_retain_logps,
            None,
        )?;
        mount_external_engram(None);
        println!(
            "    [A_subject_star_4bit_kv]          {:>2}/36 ({:>5.1}%, factual {:>2}/30) | RAM={:.1} KB | aliases={} edges={} disj={} | maxKL={:.8} | bats={:?}",
            rep_a.passed_of_36,
            rep_a.accuracy_pct,
            rep_a.factual_hits_of_30,
            tel_a.resident_ram_kb,
            tel_a.enrolled_alias_triggers,
            tel_a.explicit_graph_edges,
            tel_a.owl_disjoint_pairs,
            rep_a.max_retain_kl,
            rep_a.per_battery
        );
        if !rep_a.sample_misses.is_empty() {
            println!("      misses(A): {:?}", rep_a.sample_misses);
        }
        methods.push(rep_a);

        // B. Two-Tier TBox-in-RAM + ABox-on-Disk POSIX `libc::mmap` (`offload_abox_to_posix_mmap`)
        let sc_a_owned = Arc::try_unwrap(arc_a).unwrap_or_else(|_| unreachable!());
        let mmap_file = scratch_dir.join(format!("ttl_abox_100nodes_{}.mmap", spec.key));
        let (sc_b, tel_b, mmap_store) =
            offload_abox_to_posix_mmap(sc_a_owned, &onto, tel_a, &mmap_file)?;
        let arc_b = Arc::new(sc_b);
        mount_external_engram(Some(Arc::clone(&arc_b)));
        let mut rep_b = evaluate_mounted_method(
            &model,
            &tokenizer,
            spec.style,
            "B_two_tier_tbox_ram_abox_posix_mmap_4bit_kv",
            Some(tel_b.clone()),
            &probes,
            &base_retain_logps,
            Some(&mmap_store),
        )?;
        mount_external_engram(None);

        // Verify `< 1 ms` multi-alias surgical retraction directly on the Method B tiered sidecar!
        let sc_b_owned = Arc::try_unwrap(arc_b).unwrap_or_else(|_| unreachable!());
        let surg = verify_surgical_retraction(&model, &tokenizer, spec.style, sc_b_owned)?;
        rep_b.surgical_unlearning = Some(surg.clone());
        println!(
            "    [B_tbox_ram_abox_posix_mmap_kv]   {:>2}/36 ({:>5.1}%, factual {:>2}/30) | ResidentRAM={:.1} KB + DiskMmap={:.1} KB ({:.2}x RAM saved) | page_ins={} ({:.1} us/layer) | erase={:.2}ms (forgot {}/2, sib {}/1)",
            rep_b.passed_of_36,
            rep_b.accuracy_pct,
            rep_b.factual_hits_of_30,
            tel_b.resident_ram_kb,
            tel_b.disk_mmap_kb,
            tel_b.ram_reduction_ratio,
            rep_b.mmap_page_ins_fired,
            rep_b.mmap_mean_page_in_us,
            surg.erase_elapsed_ms,
            surg.post_erase_forgotten_of_2,
            surg.sibling_retained_of_1,
        );
        methods.push(rep_b);

        // C0. Universal 0-Step Graph-Subspace Ridge `ResidualGatedConv` (`0` prepended KV tokens!)
        let hook_visits = if spec.key == "inkling2_mini" {
            vec![14usize, 32usize]
        } else {
            let l1 = ((n_layers as f64) * 0.28).round() as usize;
            let l2 = ((n_layers as f64) * 0.52).round() as usize;
            vec![l1.min(n_layers - 1), l2.min(n_layers - 1)]
        };
        let (sc_c0, tel_c0) = compile_ttl_method_c0_universal_graph_ridge(
            &model,
            &tokenizer,
            &onto,
            &focus_36,
            &hook_visits,
            32,
        )?;
        mount_external_engram(Some(Arc::new(sc_c0)));
        let rep_c0 = evaluate_mounted_method(
            &model,
            &tokenizer,
            spec.style,
            "C0_graph_subspace_residual_ngram_0step",
            Some(tel_c0.clone()),
            &probes,
            &base_retain_logps,
            None,
        )?;
        mount_external_engram(None);
        println!(
            "    [C0_graph_residual_ngram_0step]   {:>2}/36 ({:>5.1}%, factual {:>2}/30) | RAM={:.1} KB (0 KV tok) | maxKL={:.8}",
            rep_c0.passed_of_36,
            rep_c0.accuracy_pct,
            rep_c0.factual_hits_of_30,
            tel_c0.resident_ram_kb,
            rep_c0.max_retain_kl,
        );
        methods.push(rep_c0);

        // C1. Cached-Trunk AdamW Micro-LoRA VJP `ResidualGatedConv` (`16` steps, on Gemma-4-E2B & E4B)
        // Clears Metal allocator cache first and distills compact (`<= 32`-token) ABox + inherited TBox
        // star summaries over the 10 primary multi-alias target individuals (`16..26`, `30` sequences total)
        // so the cached-trunk PLE + upper-mid VJP graph runs well inside Metal unified memory limits.
        if let Some(wrapper) = mlxcel::special::gemma4_ngram_ple::extract_gemma4_wrapper(&model) {
            mlxcel_core::memory::clear_cache();
            let mut c1_facts = Vec::new();
            let mut c1_aliases = 0usize;
            for node_idx in 16..26.min(onto.nodes.len()) {
                let node = &onto.nodes[node_idx];
                let prim = node
                    .primary_labels
                    .first()
                    .map(|(l, _)| l.as_str())
                    .unwrap_or(node.curie_or_local.as_str());
                let alt = node.alt_labels.first().map(|s| s.as_str()).unwrap_or(prim);
                c1_aliases += 1 + usize::from(alt != prim);
                let mut kv_vals: Vec<String> = node
                    .datatype_properties
                    .iter()
                    .take(3)
                    .map(|(_, v)| v.clone())
                    .collect();
                for anc_idx in onto.tbox_ancestors(node_idx, 3) {
                    for (_, v) in onto.nodes[anc_idx].datatype_properties.iter().take(1) {
                        kv_vals.push(v.clone());
                    }
                }
                let compact_ans = format!("{prim} ({alt}): {}.", kv_vals.join("; "));
                c1_facts.push(Gemma4FactPair {
                    prompt: format!("What are the ontology specs for {prim} ({alt})?"),
                    answer: compact_ans,
                    anchor: Some(prim.to_string()),
                    system: None,
                });
            }
            let g_hooks = if spec.key == "gemma4_e2b" {
                vec![18usize, 26usize]
            } else {
                vec![24usize, 34usize]
            };
            let (sc_c1, rep_vjp) = build_residual_gated_conv_engram(
                wrapper,
                &tokenizer,
                &c1_facts,
                &g_hooks,
                24,
                16,
                0.04,
            )?;
            let tel_c1 = TtlOntologyCompileTelemetry {
                method: format!("C1_microlora_residual_ngram_vjp_{}step", rep_vjp.steps_run),
                total_triples: onto.triples.len(),
                total_subjects: onto.nodes.len(),
                tbox_subjects: onto.tbox_count,
                abox_subjects: onto.abox_count,
                enrolled_alias_triggers: c1_aliases,
                explicit_graph_edges: 0,
                owl_disjoint_pairs: 0,
                resident_ram_kb: rep_vjp.approx_memory_kb,
                disk_mmap_kb: 0.0,
                ram_reduction_ratio: 1.0,
                compile_ms: rep_vjp.compile_or_train_ms,
                steps_run: rep_vjp.steps_run,
                final_loss: rep_vjp.final_loss,
            };
            mount_external_engram(Some(Arc::new(sc_c1)));
            let rep_c1 = evaluate_mounted_method(
                &model,
                &tokenizer,
                spec.style,
                "C1_microlora_residual_ngram_vjp_16step",
                Some(tel_c1.clone()),
                &probes,
                &base_retain_logps,
                None,
            )?;
            mount_external_engram(None);
            println!(
                "    [C1_microlora_residual_vjp_16st]  {:>2}/36 ({:>5.1}%, factual {:>2}/30) | RAM={:.1} KB | loss={:?} ({:.0} ms) | maxKL={:.8} | bats={:?}",
                rep_c1.passed_of_36,
                rep_c1.accuracy_pct,
                rep_c1.factual_hits_of_30,
                tel_c1.resident_ram_kb,
                tel_c1.final_loss,
                tel_c1.compile_ms,
                rep_c1.max_retain_kl,
                rep_c1.per_battery
            );
            methods.push(rep_c1);
            mlxcel_core::memory::clear_cache();
        }

        model_reports.push(ModelTtlBenchReport {
            model_key: spec.key.to_string(),
            lab: spec.lab.to_string(),
            model_label: spec.label.to_string(),
            num_layers: n_layers,
            load_ms,
            methods,
        });

        drop(model);
        mlxcel_core::memory::clear_cache();
    }

    let full_out = FullTtlBenchmarkOutput {
        ontology_file: ttl_path.display().to_string(),
        total_triples: onto.triples.len(),
        total_subjects: onto.nodes.len(),
        tbox_classes: onto.tbox_count,
        abox_individuals: onto.abox_count,
        models: model_reports,
    };
    std::fs::write(&out_json, serde_json::to_string_pretty(&full_out)?)?;
    println!("\nSaved full TTL ontology benchmark report to {}", out_json.display());
    Ok(())
}
