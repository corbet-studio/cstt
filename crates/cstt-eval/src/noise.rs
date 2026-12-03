// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Background noise from DEMAND (Thiemann, Ito, Vincent; CC BY 4.0): a kitchen
//! and a cafeteria recording, channel 1 of each, 16 kHz.

use crate::wav;
use std::path::Path;

pub fn load_all() -> Vec<(String, Vec<f32>)> {
    [
        ("kitchen", "data/demand/DKITCHEN/DKITCHEN/ch01.wav"),
        ("cafeteria", "data/demand/PCAFETER/PCAFETER/ch01.wav"),
    ]
    .iter()
    .map(|(n, p)| {
        let w = wav::read(Path::new(p)).expect("run tools/fetch-data.sh");
        (n.to_string(), cstt::audio::resample(&w.samples, w.rate))
    })
    .collect()
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

/// `speech` plus noise at `snr_db`, the noise taken from a position derived
/// from `seed`, with half a second of noise before and after the speech.
pub fn mix(speech: &[f32], noise: &[f32], snr_db: f32, seed: u64) -> Vec<f32> {
    let pad = 8000;
    let len = speech.len() + 2 * pad;
    let start =
        (seed.wrapping_mul(2_654_435_761) as usize) % noise.len().saturating_sub(len).max(1);
    let seg: Vec<f32> = (0..len).map(|i| noise[(start + i) % noise.len()]).collect();
    let ps = rms(speech).max(1e-6);
    let pn = rms(&seg).max(1e-6);
    let gain = ps / (pn * 10f32.powf(snr_db / 20.0));
    let mut out: Vec<f32> = seg.iter().map(|n| n * gain).collect();
    for (i, s) in speech.iter().enumerate() {
        out[pad + i] += s;
    }
    let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 0.99 {
        for v in &mut out {
            *v *= 0.99 / peak;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snr_is_what_was_asked() {
        let speech: Vec<f32> = (0..16000).map(|i| 0.1 * (i as f32 * 0.05).sin()).collect();
        let noise: Vec<f32> = (0..64000)
            .map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0)
            .collect();
        let mixed = mix(&speech, &noise, 10.0, 3);
        assert_eq!(mixed.len(), 16000 + 16000);
        let n: Vec<f32> = mixed[8000..24000]
            .iter()
            .zip(&speech)
            .map(|(m, s)| m - s)
            .collect();
        let snr = 20.0 * (rms(&speech) / rms(&n)).log10();
        assert!((snr - 10.0).abs() < 0.5, "{snr}");
    }
}
