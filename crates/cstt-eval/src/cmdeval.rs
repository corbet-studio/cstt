// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Command detection: items with an expected command (or none) go through the
//! real pipeline (voice activity detection, models, matching) and the outcome
//! is counted at several confidence thresholds.

use crate::{noise, sets, wav};
use cstt::{CommandSet, Event, Listener, ListenerOptions, SpeechModel};
use std::path::Path;

pub struct Item {
    pub id: String,
    pub group: String,
    pub pcm: Vec<f32>,
    /// The command that is meant, or `None` for ordinary talk, other words
    /// and noise.
    pub expect: Option<String>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Fired {
    pub name: String,
    pub confidence: f32,
    pub similarity: f32,
    pub heard: String,
    pub model: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ItemResult {
    pub id: String,
    pub group: String,
    pub expect: Option<String>,
    pub fired: Option<Fired>,
    /// Text of the utterance when no command fired (for the listening page).
    pub heard: String,
    pub utterances: usize,
    pub extra_fires: usize,
    pub processing_ms: f64,
    pub audio_s: f64,
}

/// The command set of the Speech Commands test: each word is its own command.
pub fn words_commands() -> CommandSet {
    let mut c = CommandSet::new();
    for w in ["stop", "go", "up", "down", "left", "right", "yes", "no"] {
        c = c.command(w, &[w], None);
    }
    c
}

/// Speech Commands v0.02 test set (Warden 2018, CC BY 4.0): up to `per_class`
/// clips of each of eight words, plus other words and silence as negatives.
pub fn speech_commands(per_class: usize) -> Vec<Item> {
    let root = Path::new("data/speech_commands/test");
    let mut items = Vec::new();
    for (dir, expect) in [
        ("stop", Some("stop")), ("go", Some("go")), ("up", Some("up")), ("down", Some("down")),
        ("left", Some("left")), ("right", Some("right")), ("yes", Some("yes")), ("no", Some("no")),
        ("_unknown_", None), ("_silence_", None),
    ] {
        let mut files: Vec<_> = std::fs::read_dir(root.join(dir)).expect("run tools/fetch-data.sh")
            .flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "wav")).collect();
        files.sort();
        let step = (files.len() as f64 / per_class as f64).max(1.0);
        let picks: Vec<_> = (0..per_class.min(files.len())).map(|i| files[(i as f64 * step) as usize].clone()).collect();
        for p in picks {
            let w = wav::read(&p).expect("wav");
            items.push(Item {
                id: format!("{dir}/{}", p.file_name().unwrap().to_string_lossy()),
                group: dir.trim_matches('_').to_string(),
                pcm: cstt::audio::resample(&w.samples, w.rate),
                expect: expect.map(str::to_string),
            });
        }
    }
    items
}

/// Run every item through `listener` (one after another, the listener state
/// flushed between them) with the confidence threshold at 0 so every match is
/// seen; thresholds are applied afterwards by [`score`].
pub fn run(listener: &mut Listener, items: &[Item], snr: Option<f32>) -> Vec<ItemResult> {
    let noises = snr.map(|_| noise::load_all());
    let mut out = Vec::new();
    for (i, it) in items.iter().enumerate() {
        let mut pcm = it.pcm.clone();
        if let (Some(snr), Some(nz)) = (snr, &noises) {
            pcm = noise::mix(&pcm, &nz[i % nz.len()].1, snr, i as u64);
        }
        let mut audio = vec![0.0f32; 6400];
        audio.extend(&pcm);
        audio.extend(vec![0.0f32; 16000]);
        let mut fires: Vec<cstt::listener::CommandEvent> = Vec::new();
        let mut heard = String::new();
        let mut utterances = 0;
        let mut ms: f64 = 0.0;
        for c in audio.chunks(1600) {
            for e in listener.push(c, 16000).expect("push") {
                match e {
                    Event::Command(ce) => {
                        ms = ms.max(ce.processing.as_secs_f64() * 1000.0);
                        fires.push(ce);
                    }
                    Event::Utterance(u) => {
                        utterances += 1;
                        ms = ms.max(u.processing.as_secs_f64() * 1000.0);
                        if !heard.is_empty() {
                            heard.push_str(" / ");
                        }
                        heard.push_str(&u.transcript.text);
                    }
                    _ => {}
                }
            }
        }
        for e in listener.flush().expect("flush") {
            if let Event::Command(ce) = e {
                fires.push(ce);
            }
        }
        fires.sort_by(|a, b| b.command.confidence.partial_cmp(&a.command.confidence).unwrap());
        let extra = fires.len().saturating_sub(1);
        let fired = fires.first().map(|f| Fired {
            name: f.command.name.clone(),
            confidence: f.command.confidence,
            similarity: f.command.similarity,
            heard: f.command.heard.clone(),
            model: f.model.clone(),
        });
        out.push(ItemResult {
            id: it.id.clone(),
            group: it.group.clone(),
            expect: it.expect.clone(),
            fired,
            heard,
            utterances,
            extra_fires: extra,
            processing_ms: ms,
            audio_s: pcm.len() as f64 / 16000.0,
        });
    }
    out
}

#[derive(Debug, serde::Serialize)]
pub struct Score {
    pub threshold: f32,
    pub positives: usize,
    pub correct: usize,
    pub wrong: usize,
    pub missed: usize,
    pub negatives: usize,
    pub false_alarms: usize,
}

/// Outcome counts if only matches at or above `threshold` had fired.
pub fn score(results: &[ItemResult], threshold: f32) -> Score {
    let mut s = Score { threshold, positives: 0, correct: 0, wrong: 0, missed: 0, negatives: 0, false_alarms: 0 };
    for r in results {
        let fired = r.fired.as_ref().filter(|f| f.confidence >= threshold);
        match (&r.expect, fired) {
            (Some(_), _) => s.positives += 1,
            (None, _) => s.negatives += 1,
        }
        match (&r.expect, fired) {
            (Some(e), Some(f)) if *e == f.name => s.correct += 1,
            (Some(_), Some(_)) => s.wrong += 1,
            (Some(_), None) => s.missed += 1,
            (None, Some(_)) => s.false_alarms += 1,
            (None, None) => {}
        }
    }
    s
}

pub fn pipeline(name: &str, opts: &cstt_local::Options) -> Vec<Box<dyn SpeechModel>> {
    let cache = crate::cache_dir();
    match name {
        "moonshine" => vec![
            Box::new(cstt_local::Moonshine::open(&cache, "en", opts).expect("en")),
            Box::new(cstt_local::Moonshine::open(&cache, "de", opts).expect("de")),
        ],
        "moonshine-en" => vec![Box::new(cstt_local::Moonshine::open(&cache, "en", opts).expect("en"))],
        "whisper" => vec![Box::new(cstt_local::Whisper::open(&cache, &["en", "de"], opts).expect("whisper"))],
        other => panic!("unknown pipeline {other}"),
    }
}

pub fn listener(pipeline_name: &str, opts: &cstt_local::Options, commands: CommandSet) -> Listener {
    let vad = cstt_local::SileroVad::open(&crate::cache_dir()).expect("silero");
    let lo = ListenerOptions { min_confidence: 0.0, ..Default::default() };
    Listener::new(Box::new(vad), pipeline(pipeline_name, opts), lo).with_commands(commands)
}

#[allow(dead_code)]
pub fn unused() {
    let _ = sets::fleurs;
}
