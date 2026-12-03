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
