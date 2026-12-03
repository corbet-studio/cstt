// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Voice activity detection: a frame classifier ([`Vad`]) and the
//! [`Segmenter`] that turns its probabilities into utterances.

use crate::{Result, SAMPLE_RATE};
use std::collections::VecDeque;

/// Tells speech from non-speech in frames of [`frame_len`](Vad::frame_len)
/// samples (16 kHz mono).
pub trait Vad: Send {
    fn frame_len(&self) -> usize;
    /// Probability in `[0, 1]` that the frame contains speech. Frames must be
    /// passed in order; the detector may keep state between them.
    fn probability(&mut self, frame: &[f32]) -> Result<f32>;
    fn reset(&mut self);
}

/// A model-free detector: speech is what is clearly louder than the quietest
/// recent stretch. Good enough for tests and as a fallback; use a trained
/// detector for real work.
pub struct EnergyVad {
    floor_db: f32,
}

impl Default for EnergyVad {
    fn default() -> Self {
        EnergyVad { floor_db: -50.0 }
    }
}

impl Vad for EnergyVad {
    fn frame_len(&self) -> usize {
        512
    }

    fn probability(&mut self, frame: &[f32]) -> Result<f32> {
        let rms = (frame.iter().map(|v| v * v).sum::<f32>() / frame.len().max(1) as f32).sqrt();
        let db = 20.0 * rms.max(1e-6).log10();
        // The floor falls quickly to a quiet frame and rises slowly.
        self.floor_db = if db < self.floor_db {
            db
        } else {
            self.floor_db + 0.02
        }
        .clamp(-70.0, -30.0);
        let x = (db - self.floor_db - 12.0) / 3.0;
        Ok(1.0 / (1.0 + (-x).exp()))
    }

    fn reset(&mut self) {
        self.floor_db = -50.0;
    }
}

/// Timing and thresholds of utterance detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmenterOptions {
    /// Speech probability that starts or continues speech.
    pub threshold: f32,
    /// Probability below which a frame counts as silence (hysteresis).
    pub silence_threshold: f32,
    /// Speech shorter than this is ignored (clicks, coughs).
    pub min_speech_ms: u32,
    /// Silence that ends an utterance. This is the floor of the delay between
    /// the end of a phrase and its command.
    pub hangover_ms: u32,
    /// Audio before the detected start that is kept.
    pub preroll_ms: u32,
    /// An utterance is cut here.
    pub max_utterance_ms: u32,
}

impl Default for SegmenterOptions {
    fn default() -> Self {
        SegmenterOptions {
            threshold: 0.5,
            silence_threshold: 0.35,
            min_speech_ms: 96,
            hangover_ms: 224,
            preroll_ms: 192,
            max_utterance_ms: 15_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SegEvent {
    /// Speech began; `audio` holds the pre-roll and the frames that confirmed
    /// the start.
    Start { audio: Vec<f32> },
    /// More audio of the running utterance (speech and trailing silence).
    Audio(Vec<f32>),
    /// The utterance ended: samples of speech (without the trailing silence)
    /// and the samples of trailing silence that were fed.
    End {
        speech_samples: usize,
        silence_samples: usize,
    },
}

enum State {
    Idle {
        pending: Vec<Vec<f32>>,
    },
    Active {
        speech_samples: usize,
        silence_samples: usize,
        total: usize,
    },
}

/// Hysteresis state machine over per-frame speech probabilities.
pub struct Segmenter {
    opts: SegmenterOptions,
    frame_len: usize,
    preroll: VecDeque<Vec<f32>>,
    state: State,
}

impl Segmenter {
    pub fn new(opts: SegmenterOptions, frame_len: usize) -> Self {
        Segmenter {
            opts,
            frame_len,
            preroll: VecDeque::new(),
            state: State::Idle {
                pending: Vec::new(),
            },
        }
    }

    fn frames(&self, ms: u32) -> usize {
        ((ms as usize * SAMPLE_RATE as usize / 1000) / self.frame_len.max(1)).max(1)
    }

    pub fn in_speech(&self) -> bool {
        matches!(self.state, State::Active { .. })
    }

    pub fn reset(&mut self) {
        self.preroll.clear();
        self.state = State::Idle {
            pending: Vec::new(),
        };
    }

    /// Feed one frame with its speech probability.
    pub fn push(&mut self, frame: &[f32], p: f32) -> Vec<SegEvent> {
        let mut ev = Vec::new();
        let need = self.frames(self.opts.min_speech_ms);
        let hang = self.frames(self.opts.hangover_ms);
        let max_total = self.frames(self.opts.max_utterance_ms) * self.frame_len;
        match &mut self.state {
            State::Idle { pending } => {
                if p >= self.opts.threshold {
                    pending.push(frame.to_vec());
                    if pending.len() >= need {
                        let mut audio: Vec<f32> = self.preroll.iter().flatten().copied().collect();
                        let speech = pending.len() * self.frame_len;
                        audio.extend(pending.iter().flatten());
                        self.preroll.clear();
                        self.state = State::Active {
                            speech_samples: speech,
                            silence_samples: 0,
                            total: audio.len(),
                        };
                        ev.push(SegEvent::Start { audio });
                    }
                } else {
                    // The pending frames were too short to be speech: they
                    // become pre-roll like any other quiet audio.
                    for f in pending.drain(..) {
                        self.preroll.push_back(f);
                    }
                    self.preroll.push_back(frame.to_vec());
                    let keep = self.frames(self.opts.preroll_ms);
                    while self.preroll.len() > keep {
                        self.preroll.pop_front();
                    }
                }
            }
            State::Active {
                speech_samples,
                silence_samples,
                total,
            } => {
                ev.push(SegEvent::Audio(frame.to_vec()));
                *total += frame.len();
                let silent = if *silence_samples > 0 {
                    // Once silence has begun, only a clear return of speech
                    // cancels it.
                    p < self.opts.threshold
                } else {
                    p < self.opts.silence_threshold
                };
                if silent {
                    *silence_samples += frame.len();
                } else {
                    *speech_samples += *silence_samples + frame.len();
                    *silence_samples = 0;
                }
                if *silence_samples >= hang * self.frame_len || *total >= max_total {
                    let end = SegEvent::End {
                        speech_samples: *speech_samples,
                        silence_samples: *silence_samples,
                    };
                    self.state = State::Idle {
                        pending: Vec::new(),
                    };
                    ev.push(end);
                }
            }
        }
        ev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: usize = 512;

    fn run(probs: &[f32], opts: SegmenterOptions) -> Vec<SegEvent> {
        let mut s = Segmenter::new(opts, F);
        let mut out = Vec::new();
        for (i, &p) in probs.iter().enumerate() {
            out.extend(s.push(&vec![i as f32; F], p));
        }
        out
    }

    fn starts_ends(ev: &[SegEvent]) -> (usize, usize) {
        (
            ev.iter()
                .filter(|e| matches!(e, SegEvent::Start { .. }))
                .count(),
            ev.iter()
                .filter(|e| matches!(e, SegEvent::End { .. }))
                .count(),
        )
    }

    #[test]
    fn one_phrase_one_utterance_with_preroll() {
        let opts = SegmenterOptions::default();
        let mut p = vec![0.0; 20];
        p.extend(vec![0.9; 30]);
        p.extend(vec![0.0; 20]);
        let ev = run(&p, opts);
        assert_eq!(starts_ends(&ev), (1, 1));
        let SegEvent::Start { audio } = &ev[0] else {
            panic!()
        };
        // 6 frames of pre-roll (192 ms) plus 3 confirming frames (96 ms).
        assert_eq!(audio.len(), 9 * F);
        assert_eq!(audio[0], 14.0, "pre-roll starts at frame 14");
        let SegEvent::End {
            speech_samples,
            silence_samples,
        } = ev.last().unwrap()
        else {
            panic!()
        };
        assert_eq!(*speech_samples, 30 * F);
        assert_eq!(*silence_samples, 7 * F, "224 ms of hangover");
    }

    #[test]
    fn clicks_are_ignored() {
        let mut p = vec![0.0; 10];
        p.extend([0.9, 0.9, 0.0, 0.0]);
        p.extend(vec![0.0; 10]);
        assert_eq!(starts_ends(&run(&p, Default::default())), (0, 0));
    }

    #[test]
    fn a_short_pause_does_not_split_the_utterance() {
        let mut p = vec![0.9; 10];
        p.extend(vec![0.0; 4]); // 128 ms < 224 ms hangover
        p.extend(vec![0.9; 10]);
        p.extend(vec![0.0; 10]);
        assert_eq!(starts_ends(&run(&p, Default::default())), (1, 1));
    }

    #[test]
    fn a_long_pause_splits_it() {
        let mut p = vec![0.9; 10];
        p.extend(vec![0.0; 12]);
        p.extend(vec![0.9; 10]);
        p.extend(vec![0.0; 12]);
        assert_eq!(starts_ends(&run(&p, Default::default())), (2, 2));
    }

    #[test]
    fn hysteresis_keeps_a_wavering_voice() {
        // 0.4 is above the silence threshold: still speech inside an utterance.
        let mut p = vec![0.9; 6];
        p.extend(vec![0.4; 20]);
        p.extend(vec![0.0; 10]);
        let ev = run(&p, Default::default());
        assert_eq!(starts_ends(&ev), (1, 1));
        let SegEvent::End { speech_samples, .. } = ev.last().unwrap() else {
            panic!()
        };
        assert_eq!(*speech_samples, 26 * F);
    }

    #[test]
    fn long_speech_is_cut() {
        let opts = SegmenterOptions {
            max_utterance_ms: 1000,
            ..Default::default()
        };
        let p = vec![0.9; 100];
        let (s, e) = starts_ends(&run(&p, opts));
        assert!(s >= 2 && e >= 2, "{s} {e}");
    }

    #[test]
    fn energy_vad_hears_a_tone_over_silence() {
        let mut v = EnergyVad::default();
        for _ in 0..30 {
            v.probability(&vec![0.0005; 512]).unwrap();
        }
        let quiet = v.probability(&vec![0.0005; 512]).unwrap();
        let loud: Vec<f32> = (0..512).map(|i| 0.2 * (i as f32 * 0.3).sin()).collect();
        let loud = v.probability(&loud).unwrap();
        assert!(quiet < 0.1 && loud > 0.9, "{quiet} {loud}");
    }
}
