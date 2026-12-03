// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Audio conversion: any rate and channel count in, 16 kHz mono `f32` out.

/// The rate every model and the voice activity detector run at.
pub const SAMPLE_RATE: u32 = 16_000;

/// Interleaved 16-bit PCM to `f32` in `[-1, 1]`, averaging the channels.
pub fn i16_to_mono(pcm: &[i16], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    pcm.chunks_exact(ch)
        .map(|f| f.iter().map(|&s| s as f32 / 32768.0).sum::<f32>() / ch as f32)
        .collect()
}

/// Interleaved `f32` to mono by averaging the channels.
pub fn f32_to_mono(pcm: &[f32], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    if ch == 1 {
        return pcm.to_vec();
    }
    pcm.chunks_exact(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect()
}

/// A streaming windowed-sinc resampler to [`SAMPLE_RATE`].
///
/// Chunks of any size can be pushed; the output continues seamlessly. At the
/// source rate of 16 kHz it passes samples through unchanged.
pub struct Resampler {
    from: u32,
    to: u32,
    /// Unconsumed input, starting at `base` (absolute input sample index).
    buf: Vec<f32>,
    base: u64,
    /// Next output sample index.
    next_out: u64,
    taps: i64,
    cutoff: f64,
}

impl Resampler {
    pub fn new(from_rate: u32) -> Self {
        let from = from_rate.max(1);
        // Cutoff in cycles per input sample: 90 % of the output Nyquist
        // frequency when downsampling, of the input's otherwise.
        let cutoff = 0.5 * 0.9 * (SAMPLE_RATE as f64 / from as f64).min(1.0);
        Resampler {
            from,
            to: SAMPLE_RATE,
            buf: Vec::new(),
            base: 0,
            next_out: 0,
            taps: 16,
            cutoff,
        }
    }

    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        if self.from == self.to {
            return input.to_vec();
        }
        self.buf.extend_from_slice(input);
        let step = self.from as f64 / self.to as f64;
        // Half width of the filter in input samples: `taps` zero crossings.
        let half_in = (self.taps as f64 / (2.0 * self.cutoff)).ceil() as i64;
        let pi = std::f64::consts::PI;
        let mut out = Vec::new();
        let total = self.base + self.buf.len() as u64;
        loop {
            let centre = self.next_out as f64 * step;
            let c = centre.floor() as i64;
            if (c + half_in) as u64 >= total {
                break;
            }
            let mut acc = 0.0f64;
            let mut norm = 0.0f64;
            for k in (c - half_in + 1)..=(c + half_in) {
                let x = k as f64 - centre;
                let w = 2.0 * self.cutoff * x;
                let sinc = if w.abs() < 1e-9 {
                    1.0
                } else {
                    (pi * w).sin() / (pi * w)
                };
                let win = 0.5 + 0.5 * (pi * x / half_in as f64).cos();
                let h = sinc * win;
                let s = if k < 0 || (k as u64) < self.base {
                    0.0
                } else {
                    self.buf[(k as u64 - self.base) as usize] as f64
                };
                acc += s * h;
                norm += h;
            }
            out.push((acc / norm.max(1e-9)) as f32);
            self.next_out += 1;
        }
        // Drop input that no later output needs.
        let next_centre = (self.next_out as f64 * step).floor() as i64;
        let keep_from = (next_centre - half_in).max(self.base as i64) as u64;
        let drop = (keep_from - self.base) as usize;
        if drop > 0 {
            self.buf.drain(..drop);
            self.base += drop as u64;
        }
        out
    }
}

/// Resample a whole recording.
pub fn resample(input: &[f32], from_rate: u32) -> Vec<f32> {
    let mut r = Resampler::new(from_rate);
    let mut out = r.push(input);
    // Flush the filter tail with zeros so the last samples are produced.
    out.extend(r.push(&vec![0.0; (from_rate / 50) as usize]));
    let want = (input.len() as u64 * SAMPLE_RATE as u64 / from_rate.max(1) as u64) as usize;
    out.truncate(want);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, hz: f32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / rate as f32).sin())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn sixteen_khz_passes_through() {
        let x = sine(16_000, 440.0, 0.1);
        assert_eq!(resample(&x, 16_000), x);
    }

    #[test]
    fn downsampling_keeps_a_tone_and_length() {
        for rate in [44_100, 48_000, 22_050, 8_000] {
            let x = sine(rate, 440.0, 1.0);
            let y = resample(&x, rate);
            assert!((y.len() as i64 - 16_000).abs() <= 1, "{rate}: {}", y.len());
            let mid = &y[2000..14000];
            assert!(
                (rms(mid) - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.02,
                "{rate}: {}",
                rms(mid)
            );
        }
    }

    #[test]
    fn above_nyquist_is_removed() {
        let x = sine(48_000, 12_000.0, 0.5);
        let y = resample(&x, 48_000);
        assert!(rms(&y[1000..7000]) < 0.02);
    }

    #[test]
    fn chunked_equals_whole() {
        let x = sine(44_100, 300.0, 0.5);
        let whole = {
            let mut r = Resampler::new(44_100);
            r.push(&x)
        };
        let mut r = Resampler::new(44_100);
        let mut parts = Vec::new();
        for c in x.chunks(441) {
            parts.extend(r.push(c));
        }
        assert_eq!(parts.len(), whole.len());
        for (a, b) in parts.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn mono_mixdown() {
        assert_eq!(
            i16_to_mono(&[16384, -16384, 32767, 0], 2),
            vec![0.0, 0.49998474]
        );
        assert_eq!(f32_to_mono(&[1.0, 0.0, 0.5, 0.5], 2), vec![0.5, 0.5]);
    }
}
