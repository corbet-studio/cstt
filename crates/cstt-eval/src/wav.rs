// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! A small WAV reader and writer (PCM 16/24/32 bit and float), enough for the
//! test sets; other formats are converted with ffmpeg beforehand.

use std::path::Path;

pub struct Wav {
    pub rate: u32,
    /// Mono samples in [-1, 1] (channels averaged).
    pub samples: Vec<f32>,
}

pub fn read(path: &Path) -> Result<Wav, String> {
    let d = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&d).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse(d: &[u8]) -> Result<Wav, String> {
    if d.len() < 12 || &d[0..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut off = 12;
    let (mut fmt, mut channels, mut rate, mut bits) = (0u16, 1usize, 16000u32, 16u16);
    let mut data: Option<&[u8]> = None;
    while off + 8 <= d.len() {
        let id = &d[off..off + 4];
        let len = u32::from_le_bytes(d[off + 4..off + 8].try_into().unwrap()) as usize;
        let body = &d[off + 8..(off + 8 + len).min(d.len())];
        if id == b"fmt " && body.len() >= 16 {
            fmt = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]) as usize;
            rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes([body[14], body[15]]);
            if fmt == 0xFFFE && body.len() >= 26 {
                fmt = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            data = Some(body);
            break;
        }
        off += 8 + len + (len & 1);
    }
    let data = data.ok_or("no data chunk")?;
    let ch = channels.max(1);
    let bytes = (bits / 8) as usize;
    let sample = |b: &[u8]| -> Result<f32, String> {
        Ok(match (fmt, bits) {
            (1, 16) => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
            (1, 24) => (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8388608.0,
            (1, 32) => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0,
            (3, 32) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            _ => return Err(format!("unsupported format {fmt}/{bits}")),
        })
    };
    let mut samples = Vec::with_capacity(data.len() / bytes / ch);
    for frame in data.chunks_exact(bytes * ch) {
        let mut acc = 0.0;
        for c in 0..ch {
            acc += sample(&frame[c * bytes..(c + 1) * bytes])?;
        }
        samples.push(acc / ch as f32);
    }
    Ok(Wav { rate, samples })
}

/// 16-bit mono PCM WAV bytes.
pub fn encode(samples: &[f32], rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    let len = (samples.len() * 2) as u32;
    out.extend(b"RIFF");
    out.extend((36 + len).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(len.to_le_bytes());
    for s in samples {
        out.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let x: Vec<f32> = (0..100).map(|i| (i as f32 / 100.0) - 0.5).collect();
        let w = parse(&encode(&x, 16000)).unwrap();
        assert_eq!(w.rate, 16000);
        assert_eq!(w.samples.len(), 100);
        for (a, b) in x.iter().zip(&w.samples) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse(b"hello").is_err());
    }
}
