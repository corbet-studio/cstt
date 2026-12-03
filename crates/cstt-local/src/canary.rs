// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The canary: a fixed input whose answer is known. An accelerator that opens
//! but computes something else is refused, whatever the reason (a driver bug,
//! an unsupported operator run wrongly, a quantisation path gone astray).

use crate::moonshine::{self, Config};

/// Deterministic pseudo-random features in `[-1, 1]` (a linear congruential
/// generator, so every machine and build sees the same numbers).
pub(crate) fn features(frames: usize, dim: usize) -> Vec<f32> {
    let mut x: u32 = 0x1234_5678;
    (0..frames * dim)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Cosine similarity of two vectors.
pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Run the encoder path of Moonshine (encoder, adapter and cross-attention
/// projection, whichever accelerator `s` is on) on the canary and compare it
/// with the CPU's answer (kept per pack in `moonshine.rs`).
pub(crate) fn moonshine(s: &dyn chws::Session, cfg: &Config) -> Result<String, String> {
    moonshine::load_weights(s)?;
    let f = features(64, cfg.encoder_dim);
    let got = moonshine::encoder_summary(s, cfg, &f)?;
    if got.iter().any(|v| !v.is_finite()) {
        return Err("non-finite values".into());
    }
    match moonshine::reference(cfg) {
        Some(want) => {
            let c = cosine(&got, want);
            if c >= 0.98 {
                Ok(format!("canary cosine {c:.4}"))
            } else {
                Err(format!("canary cosine {c:.4} against the CPU's answer"))
            }
        }
        None => Ok("canary: finite (no reference)".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canary_input_is_deterministic_and_bounded() {
        let a = features(4, 8);
        assert_eq!(a, features(4, 8));
        assert!(a.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert!(a.iter().any(|v| *v > 0.5) && a.iter().any(|v| *v < -0.5));
    }

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[0.0], &[1.0]), 0.0);
    }
}
