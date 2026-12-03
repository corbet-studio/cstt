// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Whisper's log-mel spectrogram: 16 kHz audio padded to 30 s, a 400-point
//! Hann-windowed STFT with hop 160, 80 Slaney mel bands, `log10`, clamped to
//! 8 below the maximum and scaled to roughly `[-1, 1]`. The same numbers as
//! the reference `WhisperFeatureExtractor`.

use rustfft::{FftPlanner, num_complex::Complex};

pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_MELS: usize = 80;
pub const CHUNK_SAMPLES: usize = 480_000;
pub const FRAMES: usize = 3000;

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 {
        f / (200.0 / 3.0)
    } else {
        15.0 + (f / 1000.0).ln() / (6.4f64.ln() / 27.0)
    }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 {
        m * (200.0 / 3.0)
    } else {
        1000.0 * ((m - 15.0) * (6.4f64.ln() / 27.0)).exp()
    }
}

/// `[N_MELS][N_FFT / 2 + 1]` triangular filters with Slaney normalisation.
pub fn mel_filters() -> Vec<Vec<f32>> {
    let bins = N_FFT / 2 + 1;
    let fft_freqs: Vec<f64> = (0..bins)
        .map(|i| i as f64 * 16000.0 / N_FFT as f64)
        .collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(8000.0));
    let pts: Vec<f64> = (0..N_MELS + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64))
        .collect();
    (0..N_MELS)
        .map(|m| {
            let enorm = 2.0 / (pts[m + 2] - pts[m]);
            fft_freqs
                .iter()
                .map(|&f| {
                    let down = (f - pts[m]) / (pts[m + 1] - pts[m]);
                    let up = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
                    (down.min(up).max(0.0) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

/// Features for one 30 s window: `[N_MELS * FRAMES]`, mel-major (row `m` is
/// band `m` over time), as the encoder wants `[1, 80, 3000]`.
pub struct LogMel {
    filters: Vec<Vec<f32>>,
    window: Vec<f32>,
}

impl Default for LogMel {
    fn default() -> Self {
        LogMel::new()
    }
}

impl LogMel {
    pub fn new() -> Self {
        let window = (0..N_FFT)
            .map(|i| {
                0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos() as f32
            })
            .collect();
        LogMel {
            filters: mel_filters(),
            window,
        }
    }

    /// `pcm` longer than 30 s is truncated.
    pub fn compute(&self, pcm: &[f32]) -> Vec<f32> {
        let n = pcm.len().min(CHUNK_SAMPLES);
        let pcm = &pcm[..n];
        // Reflect padding of 200 samples at the start; the end is zeros up to
        // 30 s, so frames past the audio are all-zero input.
        let at = |i: isize| -> f32 {
            // i indexes the unpadded, zero-extended signal.
            if i < 0 {
                let r = (-i) as usize;
                if r < n { pcm[r] } else { 0.0 }
            } else if (i as usize) < n {
                pcm[i as usize]
            } else {
                0.0
            }
        };
        let live_frames = ((n + N_FFT) / HOP + 1).min(FRAMES);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let bins = N_FFT / 2 + 1;
        let mut mel = vec![0.0f32; N_MELS * FRAMES];
        let mut buf = vec![Complex::new(0.0f32, 0.0); N_FFT];
        let mut power = vec![0.0f32; bins];
        let floor = 1e-10f32;
        for t in 0..FRAMES {
            if t >= live_frames {
                for m in 0..N_MELS {
                    mel[m * FRAMES + t] = floor.log10();
                }
                continue;
            }
            for (i, b) in buf.iter_mut().enumerate() {
                *b = Complex::new(
                    self.window[i] * at(t as isize * HOP as isize + i as isize - 200),
                    0.0,
                );
            }
            fft.process(&mut buf);
            for (k, p) in power.iter_mut().enumerate() {
                *p = buf[k].norm_sqr();
            }
            for (m, f) in self.filters.iter().enumerate() {
                let v: f32 = f.iter().zip(&power).map(|(a, b)| a * b).sum();
                mel[m * FRAMES + t] = v.max(floor).log10();
            }
        }
        let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in &mut mel {
            *v = (v.max(max - 8.0) + 4.0) / 4.0;
        }
        mel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_follow_the_slaney_scale() {
        let f = mel_filters();
        assert_eq!(f.len(), 80);
        assert_eq!(f[0].len(), 201);
        // Each band is a triangle that peaks once and is zero far away.
        for band in &f {
            assert!(band.iter().any(|&v| v > 0.0));
        }
        // The first band is centred near 40 Hz: bin 1.
        let peak = f[0]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!(peak <= 2, "{peak}");
        // The last band reaches the top of the range.
        let peak = f[79]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!(peak >= 190, "{peak}");
    }

    #[test]
    fn mel_scale_round_trips() {
        for hz in [0.0, 100.0, 999.0, 1000.0, 4000.0, 8000.0] {
            assert!((mel_to_hz(hz_to_mel(hz)) - hz).abs() < 1e-6, "{hz}");
        }
    }

    #[test]
    fn a_tone_lights_the_right_band_and_silence_is_floor() {
        let lm = LogMel::new();
        let tone: Vec<f32> = (0..16000)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin())
            .collect();
        let m = lm.compute(&tone);
        assert_eq!(m.len(), N_MELS * FRAMES);
        let t = 50;
        let best = (0..N_MELS)
            .max_by(|&a, &b| m[a * FRAMES + t].partial_cmp(&m[b * FRAMES + t]).unwrap())
            .unwrap();
        // 1000 Hz is mel 15 of 45.3 at 8000 Hz: about band 27 of 80.
        assert!((24..30).contains(&best), "{best}");
        // After the tone, the padding is the floor, clamped to max - 8.
        let silent = m[best * FRAMES + 2000];
        let live = m[best * FRAMES + t];
        assert!((live - silent - 2.0).abs() < 1e-3, "{live} {silent}");
        assert!(m.iter().all(|v| (-1.0..=2.5).contains(v)));
    }
}
