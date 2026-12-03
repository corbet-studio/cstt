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
    /// Every command that fired in this item (a stream has many).
    pub all_fires: Vec<Fired>,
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

/// The command set of the German word test: each word is its own command.
pub fn german_words_commands() -> CommandSet {
    let mut c = CommandSet::new();
    for w in ["weiter", "zurück", "vor", "nein", "nächste", "rechts"] {
        c = c.command(w, &[w], None);
    }
    c
}

/// German single words from the Multilingual Spoken Words Corpus (MLCommons,
/// CC BY 4.0; read speech from Mozilla Common Voice, CC0), prepared by
/// `tools/prepare-mswc-de.sh`: up to `per_class` clips of each command word
/// and as many other words (3 times `per_class`) as negatives.
pub fn mswc_de(per_class: usize) -> Vec<Item> {
    let root = Path::new("data/mswc-de/wav");
    let mut items = Vec::new();
    for (dir, expect, cap) in [
        ("weiter", Some("weiter"), per_class),
        ("zurück", Some("zurück"), per_class),
        ("vor", Some("vor"), per_class),
        ("nein", Some("nein"), per_class),
        ("nächste", Some("nächste"), per_class),
        ("rechts", Some("rechts"), per_class),
        ("_other_", None, per_class * 3),
    ] {
        let mut files: Vec<_> = std::fs::read_dir(root.join(dir))
            .expect("run tools/prepare-mswc-de.sh")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        files.sort();
        files.truncate(cap);
        for p in files {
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

/// Two-word English commands built from Speech Commands words: "go" followed
/// by "forward" or "backward" (the same speaker where the test split has both,
/// else another speaker), a short pause between. Negatives: "go" followed by
/// "left", "right", "up" or "down" (another phrase that is no command). These
/// are **spliced recordings**, not natural phrases.
pub fn phrases_en() -> (Vec<Item>, CommandSet) {
    let root = Path::new("data/speech_commands/test");
    let list = |dir: &str| -> Vec<std::path::PathBuf> {
        let mut v: Vec<_> = std::fs::read_dir(root.join(dir))
            .expect("run tools/fetch-data.sh")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        v.sort();
        v
    };
    // Each recording is a second long with the word somewhere in it: cut it
    // to the word (energy above 4 % of the peak) with 40 ms around it.
    let load = |p: &Path| {
        let w = wav::read(p).expect("wav");
        let x = cstt::audio::resample(&w.samples, w.rate);
        let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let first = x.iter().position(|v| v.abs() > 0.04 * peak).unwrap_or(0);
        let last = x
            .iter()
            .rposition(|v| v.abs() > 0.04 * peak)
            .unwrap_or(x.len() - 1);
        x[first.saturating_sub(640)..(last + 640).min(x.len())].to_vec()
    };
    let speaker = |p: &Path| {
        p.file_name()
            .unwrap()
            .to_string_lossy()
            .split('_')
            .nth(1)
            .unwrap_or("")
            .to_string()
    };
    let word = |p: &Path| {
        p.file_name()
            .unwrap()
            .to_string_lossy()
            .split('_')
            .next()
            .unwrap_or("")
            .to_string()
    };
    let gos = list("go");
    let pick_go = |sp: &str, i: usize| {
        gos.iter()
            .find(|g| speaker(g) == sp)
            .cloned()
            .unwrap_or_else(|| gos[i % gos.len()].clone())
    };
    let mut items = Vec::new();
    let unknown = list("_unknown_");
    for (i, p) in unknown
        .iter()
        .filter(|p| matches!(word(p).as_str(), "forward" | "backward"))
        .enumerate()
    {
        let g = pick_go(&speaker(p), i);
        let mut pcm = load(&g);
        pcm.extend(vec![0.0f32; 160]);
        pcm.extend(load(p));
        let w = word(p);
        items.push(Item {
            id: format!("go {w} #{i}"),
            group: format!("go-{w}"),
            pcm,
            expect: Some(if w == "forward" { "next" } else { "back" }.into()),
        });
    }
    for (i, d) in ["left", "right", "up", "down"].iter().enumerate() {
        for (j, p) in list(d).iter().take(6).enumerate() {
            let g = pick_go(&speaker(p), i + j);
            let mut pcm = load(&g);
            pcm.extend(vec![0.0f32; 160]);
            pcm.extend(load(p));
            items.push(Item {
                id: format!("go {d} #{j}"),
                group: format!("go-{d}"),
                pcm,
                expect: None,
            });
        }
    }
    let commands = CommandSet::new()
        .command("next", &["go forward"], Some("en"))
        .command("back", &["go backward"], Some("en"));
    (items, commands)
}

/// Command phrases of a slide application, in both languages.
pub fn slide_commands() -> CommandSet {
    CommandSet::new()
        .command("next", &["next slide", "next", "go forward"], Some("en"))
        .command("back", &["previous slide", "go back", "back"], Some("en"))
        .command("first", &["first slide"], Some("en"))
        .command("last", &["last slide"], Some("en"))
        .command("start", &["start presentation"], Some("en"))
        .command("stop", &["stop"], Some("en"))
        .command("pause", &["pause"], Some("en"))
        .command("resume", &["resume"], Some("en"))
        .command("zoom_in", &["zoom in"], Some("en"))
        .command("zoom_out", &["zoom out"], Some("en"))
        .command("next", &["weiter", "nächste Folie"], Some("de"))
        .command("back", &["zurück", "vorherige Folie"], Some("de"))
        .command("first", &["erste Folie"], Some("de"))
        .command("last", &["letzte Folie"], Some("de"))
        .command("start", &["Präsentation starten"], Some("de"))
        .command("stop", &["stopp"], Some("de"))
        .command("pause", &["Pause"], Some("de"))
        .command("resume", &["fortsetzen"], Some("de"))
        .command("zoom_in", &["vergrößern"], Some("de"))
        .command("zoom_out", &["verkleinern"], Some("de"))
}

/// **Synthetic speech**: the phrases of the sibling library `ctts` (two
/// voices per language, rendered by its tiny-voca voices), 120 files. Phrases
/// in [`slide_commands`] are positives; the others ("louder", "go to slide
/// five", "yes", ...) are negatives. Synthetic speech is easier than real
/// speech: it is clean and regular.
pub fn synthetic() -> (Vec<Item>, CommandSet) {
    let commands = slide_commands();
    let mut files: Vec<_> = std::fs::read_dir("data/ctts-phrases")
        .expect("data/ctts-phrases")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "wav"))
        .collect();
    files.sort();
    let mut items = Vec::new();
    for p in files {
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        let mut parts = stem.splitn(3, '_');
        let _n = parts.next();
        let lang = parts.next().unwrap_or("en").to_string();
        let text = parts.next().unwrap_or("").replace('_', " ");
        let key = cstt::text::normalize(&text);
        let expect = commands
            .phrases()
            .find(|(_, ph)| ph.key == key && ph.language.as_deref() == Some(lang.as_str()))
            .map(|(n, _)| n.to_string());
        let w = wav::read(&p).expect("wav");
        items.push(Item {
            id: format!("{lang}: {text}"),
            group: lang,
            pcm: cstt::audio::resample(&w.samples, w.rate),
            expect,
        });
    }
    (items, commands)
}

/// Speech Commands v0.02 test set (Warden 2018, CC BY 4.0): up to `per_class`
/// clips of each of eight words, plus other words and silence as negatives.
pub fn speech_commands(per_class: usize) -> Vec<Item> {
    let root = Path::new("data/speech_commands/test");
    let mut items = Vec::new();
    for (dir, expect) in [
        ("stop", Some("stop")),
        ("go", Some("go")),
        ("up", Some("up")),
        ("down", Some("down")),
        ("left", Some("left")),
        ("right", Some("right")),
        ("yes", Some("yes")),
        ("no", Some("no")),
        ("_unknown_", None),
        ("_silence_", None),
    ] {
        let mut files: Vec<_> = std::fs::read_dir(root.join(dir))
            .expect("run tools/fetch-data.sh")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        files.sort();
        let step = (files.len() as f64 / per_class as f64).max(1.0);
        let picks: Vec<_> = (0..per_class.min(files.len()))
            .map(|i| files[(i as f64 * step) as usize].clone())
            .collect();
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
        fires.sort_by(|a, b| {
            b.command
                .confidence
                .partial_cmp(&a.command.confidence)
                .unwrap()
        });
        let extra = fires.len().saturating_sub(1);
        let to_fired = |f: &cstt::listener::CommandEvent| Fired {
            name: f.command.name.clone(),
            confidence: f.command.confidence,
            similarity: f.command.similarity,
            heard: f.command.heard.clone(),
            model: f.model.clone(),
        };
        let fired = fires.first().map(to_fired);
        let all_fires: Vec<Fired> = fires.iter().map(to_fired).collect();
        out.push(ItemResult {
            id: it.id.clone(),
            group: it.group.clone(),
            expect: it.expect.clone(),
            fired,
            heard,
            utterances,
            extra_fires: extra,
            all_fires,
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
    let mut s = Score {
        threshold,
        positives: 0,
        correct: 0,
        wrong: 0,
        missed: 0,
        negatives: 0,
        false_alarms: 0,
    };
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

/// A pipeline name is an engine and, optionally, a mode: `moonshine` (both
/// routes), `moonshine-text`, `moonshine-scored`, `whisper` (text only).
fn split_mode(name: &str) -> (&str, cstt::CommandMode) {
    match name.rsplit_once('-') {
        Some((e, "text")) => (e, cstt::CommandMode::Text),
        Some((e, "scored")) => (e, cstt::CommandMode::Scored),
        _ => (name, cstt::CommandMode::Either),
    }
}

pub fn pipeline(name: &str, opts: &cstt_local::Options) -> Vec<Box<dyn SpeechModel>> {
    let cache = crate::cache_dir();
    match split_mode(name).0 {
        "moonshine" => vec![
            Box::new(cstt_local::Moonshine::open(&cache, "en", opts).expect("en")),
            Box::new(cstt_local::Moonshine::open(&cache, "de", opts).expect("de")),
        ],
        "moonshine-en" => vec![Box::new(
            cstt_local::Moonshine::open(&cache, "en", opts).expect("en"),
        )],
        "whisper" => vec![Box::new(
            cstt_local::Whisper::open(&cache, &["en", "de"], opts).expect("whisper"),
        )],
        other => panic!("unknown pipeline {other}"),
    }
}

pub fn listener(pipeline_name: &str, opts: &cstt_local::Options, commands: CommandSet) -> Listener {
    let vad = cstt_local::SileroVad::open(&crate::cache_dir()).expect("silero");
    let lo = ListenerOptions {
        min_confidence: 0.0,
        ..Default::default()
    };
    Listener::new(Box::new(vad), pipeline(pipeline_name, opts), lo).with_commands(commands)
}

#[allow(dead_code)]
pub fn unused() {
    let _ = sets::fleurs;
}

/// Phrases of the default command set, as plain words, for filtering ordinary
/// speech so that it contains none of them.
fn contains_command_word(text: &str, commands: &CommandSet) -> bool {
    let t = format!(" {} ", cstt::text::normalize(text));
    commands
        .phrases()
        .any(|(_, p)| t.contains(&format!(" {} ", p.key)))
}

/// Ordinary speech with no command in it: FLEURS clips of one language
/// (`en` or `de`) whose text holds none of the command phrases, joined with
/// pauses of 0.4 to 1.4 s into streams of `minutes` minutes. Returns one item
/// per stream and the seconds of audio in total.
pub fn speech_stream(lang: &str, minutes: f64, commands: &CommandSet) -> Vec<Item> {
    let clips = sets::fleurs(&format!("fleurs-{lang}"), usize::MAX);
    let mut pcm = Vec::new();
    let mut state = 0x9e37_79b9u32;
    let mut used = 0;
    let target = (minutes * 60.0 * 16000.0) as usize;
    // Spread through the split with a stride so that speakers and sentences vary.
    let stride = 7usize;
    let mut i = 0usize;
    while pcm.len() < target && used < clips.len() {
        let c = &clips[(i * stride) % clips.len()];
        i += 1;
        used += 1;
        if contains_command_word(&c.reference, commands) {
            continue;
        }
        let w = wav::read(&c.path).expect("wav");
        pcm.extend(cstt::audio::resample(&w.samples, w.rate));
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let gap = 0.4 + (state >> 16) as f32 / 65536.0;
        pcm.extend(vec![0.0f32; (gap * 16000.0) as usize]);
    }
    vec![Item {
        id: format!("stream-{lang}-{minutes}min"),
        group: format!("stream-{lang}"),
        pcm,
        expect: None,
    }]
}

/// Background noise alone (DEMAND kitchen and cafeteria), `minutes` of each.
pub fn noise_only(minutes: f64) -> Vec<Item> {
    noise::load_all()
        .into_iter()
        .map(|(name, n)| {
            let len = ((minutes * 60.0 * 16000.0) as usize).min(n.len());
            Item {
                id: format!("noise-{name}"),
                group: format!("noise-{name}"),
                pcm: n[..len].to_vec(),
                expect: None,
            }
        })
        .collect()
}
