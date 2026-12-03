// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Tests that need the models in `models/` (or `$CSTT_CACHE`) and a few
//! recorded phrases in `data/ctts-phrases/` (see `tools/`). Without them each
//! test says so and passes.

use cstt::{CommandSet, Event, ListenerOptions};
use cstt_local::{Models, Options};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn cache() -> PathBuf {
    std::env::var_os("CSTT_CACHE").map_or_else(|| root().join("models"), PathBuf::from)
}

fn wav16(name: &str) -> Option<Vec<i16>> {
    let b = std::fs::read(root().join("data/ctts-phrases").join(name)).ok()?;
    Some(
        b[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect(),
    )
}

fn commands() -> CommandSet {
    CommandSet::new()
        .command("next", &["next slide"], Some("en"))
        .command("next", &["weiter"], Some("de"))
        .command("back", &["go back"], Some("en"))
        .command("back", &["zurück"], Some("de"))
}

fn commands_heard(file: &str) -> Option<Vec<String>> {
    let models = Models::new(cache());
    if !models.is_cached().ok()? {
        eprintln!("models not in {}, skipped", cache().display());
        return None;
    }
    let pcm = wav16(file).or_else(|| {
        eprintln!("{file} missing, skipped");
        None
    })?;
    let mut l = models
        .listener(&Options::default(), ListenerOptions::default())
        .unwrap()
        .with_commands(commands());
    let mut names = Vec::new();
    let mut silence = vec![0i16; 16_000];
    let mut audio = vec![0i16; 8_000];
    audio.extend(pcm);
    audio.append(&mut silence);
    for chunk in audio.chunks(1_300) {
        for e in l.push_i16(chunk, 16_000, 1).unwrap() {
            if let Event::Command(c) = e {
                names.push(c.command.name);
            }
        }
    }
    for e in l.flush().unwrap() {
        if let Event::Command(c) = e {
            names.push(c.command.name);
        }
    }
    Some(names)
}

#[test]
fn spoken_english_command_is_heard_once() {
    if let Some(n) = commands_heard("000_en_next_slide.wav") {
        assert_eq!(n, ["next"]);
    }
}

#[test]
fn spoken_german_command_is_heard_once() {
    if let Some(n) = commands_heard("060_de_weiter.wav") {
        assert_eq!(n, ["next"]);
    }
}

#[test]
fn another_phrase_is_no_command() {
    if let Some(n) = commands_heard("023_en_louder.wav") {
        assert!(n.is_empty(), "{n:?}");
    }
}

#[test]
fn a_missing_cache_is_an_error_not_a_download() {
    let m = Models::new(root().join("target/test-tmp/empty-cache"));
    assert!(!m.is_cached().unwrap());
    assert!(matches!(
        m.listener(&Options::default(), ListenerOptions::default()),
        Err(cstt::Error::NotCached(_))
    ));
}

/// The chws conformance suite on a cstt model: Silero VAD is one file, so the
/// suite can open it itself on every accelerator this build has, check the
/// back end's contract and that the devices agree. The inputs are the
/// library's own: a frame of deterministic noise and a zero state.
#[test]
fn the_chws_conformance_suite_passes_on_silero() {
    use chws::conformance::{Case, Tolerance, run_suite};
    use chws::tensor::Tensor;
    let models = Models::new(cache());
    let Some(pack) = models.packs().ok().and_then(|p| p.first().copied()) else {
        return;
    };
    let store = chws::store::Store::at(cache());
    if !store.is_cached(pack) {
        eprintln!("silero not in {}, skipped", cache().display());
        return;
    }
    let mut x: u32 = 0x1234_5678;
    let frame: Vec<f32> = (0..576)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((x >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * 0.1
        })
        .collect();
    let case = Case {
        name: "a frame of noise".into(),
        inputs: vec![
            ("input".into(), Tensor::f32(vec![1, 576], frame).unwrap()),
            (
                "state".into(),
                Tensor::f32(vec![2, 1, 128], vec![0.0; 256]).unwrap(),
            ),
            ("sr".into(), Tensor::i64(vec![], vec![16000]).unwrap()),
        ],
        outputs: vec!["output".into(), "stateN".into()],
        expected: vec![],
    };
    let report = run_suite(
        &cnnx::Cnnx::new(),
        chws::Platform::current(),
        &store.path(pack, "silero_vad.onnx"),
        &chws::OpenOptions::default(),
        &[case],
        Tolerance::SAME_WEIGHTS,
    );
    eprintln!("{report}");
    report.assert_ok();
}
