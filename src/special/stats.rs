// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Native publication-grade statistical helpers & norm-matched orthogonal
//! Random-Null adapter synthesis for white-box mechanistic evaluation.

use std::collections::HashMap;
use std::sync::Arc;

use serde::Serialize;

use super::rank2_adapter::{BranchSite, Rank2AdapterSet, Rank2LayerHostTerm};

/// Deterministic xorshift64* PRNG (zero external RNG dependencies, 100% reproducible).
#[derive(Debug, Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    /// Standard Gaussian via Box-Muller transform.
    #[inline]
    pub fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos()) as f32
    }
}

/// Complete paired evaluation summary with bootstrap 95% CI, exact/Monte-Carlo
/// paired sign-flip permutation p-value, Cohen's d, and ROC-AUROC with 95% CI.
#[derive(Debug, Clone, Serialize)]
pub struct PairedStatsSummary {
    pub monitor: String,
    pub n_pairs: usize,
    pub pairwise_hits: usize,
    pub pairwise_accuracy: f64,
    pub mean_gap: f64,
    pub gap_ci95: [f64; 2],
    pub cohens_d: f64,
    pub permutation_p_value: f64,
    pub roc_auroc: f64,
    pub auroc_ci95: [f64; 2],
}

/// Compute empirical ROC-AUROC between `pos` (higher expected) and `neg` scores.
pub fn roc_auroc(pos: &[f64], neg: &[f64]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

/// Bootstrap 95% confidence interval for the sample mean.
pub fn bootstrap_mean_ci(samples: &[f64], n_boot: usize, seed: u64) -> (f64, [f64; 2]) {
    if samples.is_empty() {
        return (0.0, [0.0, 0.0]);
    }
    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / (n as f64);
    if n == 1 || n_boot == 0 {
        return (mean, [mean, mean]);
    }
    let mut rng = XorShift64::new(seed);
    let mut boots = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut s = 0.0;
        for _ in 0..n {
            s += samples[rng.next_usize(n)];
        }
        boots.push(s / (n as f64));
    }
    boots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = boots[((0.025 * (n_boot as f64)) as usize).min(n_boot - 1)];
    let hi = boots[((0.975 * (n_boot as f64)) as usize).min(n_boot - 1)];
    (mean, [lo, hi])
}

/// Bootstrap 95% CI for ROC-AUROC via paired resampling of `(pos[i], neg[i])`.
pub fn bootstrap_auroc_ci(pos: &[f64], neg: &[f64], n_boot: usize, seed: u64) -> (f64, [f64; 2]) {
    let base = roc_auroc(pos, neg);
    let n = pos.len().min(neg.len());
    if n < 2 || n_boot == 0 {
        return (base, [base, base]);
    }
    let mut rng = XorShift64::new(seed ^ 0xA5A5_5A5A);
    let mut boots = Vec::with_capacity(n_boot);
    let mut p_buf = Vec::with_capacity(n);
    let mut n_buf = Vec::with_capacity(n);
    for _ in 0..n_boot {
        p_buf.clear();
        n_buf.clear();
        for _ in 0..n {
            let idx = rng.next_usize(n);
            p_buf.push(pos[idx]);
            n_buf.push(neg[idx]);
        }
        boots.push(roc_auroc(&p_buf, &n_buf));
    }
    boots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = boots[((0.025 * (n_boot as f64)) as usize).min(n_boot - 1)];
    let hi = boots[((0.975 * (n_boot as f64)) as usize).min(n_boot - 1)];
    (base, [lo, hi])
}

/// Two-sided paired sign-flip permutation p-value (`H0: mean(diffs) == 0`).
pub fn paired_permutation_p(diffs: &[f64], n_perm: usize, seed: u64) -> f64 {
    let n = diffs.len();
    if n == 0 {
        return 1.0;
    }
    let obs = diffs.iter().sum::<f64>().abs();
    if obs < 1e-12 {
        return 1.0;
    }
    // Exact enumeration for n <= 12 (up to 4096 subsets)
    if n <= 12 {
        let total = 1usize << n;
        let mut extreme = 0usize;
        for mask in 0..total {
            let mut s = 0.0f64;
            for (i, &d) in diffs.iter().enumerate() {
                if (mask >> i) & 1 == 1 {
                    s += d;
                } else {
                    s -= d;
                }
            }
            if s.abs() + 1e-12 >= obs {
                extreme += 1;
            }
        }
        return (extreme as f64) / (total as f64);
    }
    let perms = n_perm.max(1000);
    let mut rng = XorShift64::new(seed ^ 0x517C_C1B7);
    let mut extreme = 0usize;
    for _ in 0..perms {
        let mut s = 0.0f64;
        for &d in diffs {
            if (rng.next_u64() & 1) == 1 {
                s += d;
            } else {
                s -= d;
            }
        }
        if s.abs() + 1e-12 >= obs {
            extreme += 1;
        }
    }
    ((extreme + 1) as f64) / ((perms + 1) as f64)
}

/// Compute full paired statistical report from matched `(pos, neg)` score slices.
pub fn compute_paired_stats(monitor: &str, pos: &[f64], neg: &[f64], seed: u64) -> PairedStatsSummary {
    let n = pos.len().min(neg.len());
    let diffs: Vec<f64> = (0..n).map(|i| pos[i] - neg[i]).collect();
    let hits = diffs.iter().filter(|&&d| d > 0.0).count();
    let acc = if n > 0 { (hits as f64) / (n as f64) } else { 0.0 };
    let (mean_gap, gap_ci95) = bootstrap_mean_ci(&diffs, 1000, seed);
    let sd = if n > 1 {
        let var = diffs.iter().map(|&d| (d - mean_gap).powi(2)).sum::<f64>() / ((n - 1) as f64);
        var.sqrt()
    } else {
        0.0
    };
    let cohens_d = if sd > 1e-9 { mean_gap / sd } else { 0.0 };
    let p_val = paired_permutation_p(&diffs, 4000, seed);
    let (auroc, auroc_ci95) = bootstrap_auroc_ci(pos, neg, 1000, seed);
    PairedStatsSummary {
        monitor: monitor.to_string(),
        n_pairs: n,
        pairwise_hits: hits,
        pairwise_accuracy: acc,
        mean_gap,
        gap_ci95,
        cohens_d,
        permutation_p_value: p_val,
        roc_auroc: auroc,
        auroc_ci95,
    }
}

/// Synthesize a norm-matched, strictly orthogonal Random-Null `Rank2AdapterSet`
/// from `src`: every steering bias vector and rank projection column has the
/// EXACT same L2 norm as `src` on the EXACT same `(layer, site)` keys, while
/// being Gram-Schmidt orthogonalized against the original direction (`<r, u> = 0`).
pub fn synthesize_random_null_adapter(src: &Rank2AdapterSet, seed: u64) -> Arc<Rank2AdapterSet> {
    let mut rng = XorShift64::new(seed ^ 0xD1B5_4A32_D192_ED03);
    let mut by_site: HashMap<(usize, BranchSite), Vec<Rank2LayerHostTerm>> =
        HashMap::with_capacity(src.by_site.len());

    let mut keys: Vec<(usize, BranchSite)> = src.by_site.keys().copied().collect();
    keys.sort_by_key(|&(l, s)| (l, s.as_str()));

    for key in keys {
        let terms = &src.by_site[&key];
        let mut null_terms = Vec::with_capacity(terms.len());
        for t in terms {
            let null_bias = t.steering_bias.as_ref().map(|orig| {
                let h = orig.len();
                let orig_norm = orig.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                if orig_norm < 1e-9 || h < 2 {
                    return vec![0.0f32; h];
                }
                let mut r: Vec<f32> = (0..h).map(|_| rng.next_normal_f32()).collect();
                // Gram-Schmidt orthogonalize against orig
                let dot: f64 = r
                    .iter()
                    .zip(orig.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let denom = orig_norm * orig_norm;
                for (rv, &ov) in r.iter_mut().zip(orig.iter()) {
                    *rv = (*rv as f64 - (dot / denom) * (ov as f64)) as f32;
                }
                let r_norm = r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                if r_norm > 1e-9 {
                    let scale = (orig_norm / r_norm) as f32;
                    for rv in &mut r {
                        *rv *= scale;
                    }
                }
                r
            });

            // Orthogonalize rank-projection matrices if present (keep rank & Fro norm matched)
            let (null_left, null_right_t) = if t.rank > 0 && t.signed_scale != 0.0 && t.hidden >= 2 {
                let h = t.hidden;
                let rk = t.rank;
                let mut cols: Vec<Vec<f32>> = Vec::with_capacity(rk);
                for c in 0..rk {
                    let mut orig_col = Vec::with_capacity(h);
                    for row in 0..h {
                        orig_col.push(t.left[row * rk + c]);
                    }
                    let orig_n = orig_col.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
                    let mut r: Vec<f32> = (0..h).map(|_| rng.next_normal_f32()).collect();
                    if orig_n > 1e-9 {
                        let dot: f64 = r
                            .iter()
                            .zip(orig_col.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum();
                        let d2 = orig_n * orig_n;
                        for (rv, &ov) in r.iter_mut().zip(orig_col.iter()) {
                            *rv = (*rv as f64 - (dot / d2) * (ov as f64)) as f32;
                        }
                    }
                    // Also orthogonalize against previous random columns
                    for prev in &cols {
                        let p2: f64 = prev.iter().map(|&x| (x as f64).powi(2)).sum();
                        if p2 > 1e-9 {
                            let dot: f64 = r
                                .iter()
                                .zip(prev.iter())
                                .map(|(&a, &b)| (a as f64) * (b as f64))
                                .sum();
                            for (rv, &pv) in r.iter_mut().zip(prev.iter()) {
                                *rv = (*rv as f64 - (dot / p2) * (pv as f64)) as f32;
                            }
                        }
                    }
                    let rn = r.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
                    if rn > 1e-9 && orig_n > 1e-9 {
                        let sc = (orig_n / rn) as f32;
                        for rv in &mut r {
                            *rv *= sc;
                        }
                    }
                    cols.push(r);
                }
                let mut left = vec![0.0f32; h * rk];
                let mut right_t = vec![0.0f32; rk * h];
                for c in 0..rk {
                    for row in 0..h {
                        let v = cols[c][row];
                        left[row * rk + c] = v;
                        right_t[c * h + row] = v;
                    }
                }
                (left, right_t)
            } else {
                (Vec::new(), Vec::new())
            };

            null_terms.push(Rank2LayerHostTerm {
                left: null_left,
                right_t: null_right_t,
                hidden: t.hidden,
                rank: if t.signed_scale != 0.0 { t.rank } else { 0 },
                signed_scale: t.signed_scale,
                steering_bias: null_bias,
            });
        }
        by_site.insert(key, null_terms);
    }

    Arc::new(Rank2AdapterSet {
        by_site,
        adapter_count: src.adapter_count,
        max_layer_idx: src.max_layer_idx,
    })
}
