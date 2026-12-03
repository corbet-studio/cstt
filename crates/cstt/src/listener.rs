// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The streaming front door: audio in, events out.

use crate::audio::{self, Resampler};
use crate::commands::{CommandMatch, CommandSet, MatchOptions};
use crate::model::{Session, SpeechModel, Transcript};
use crate::vad::{SegEvent, Segmenter, SegmenterOptions, Vad};
use crate::{Error, Result, SAMPLE_RATE};
use std::time::Duration;

/// A stopwatch that is a no-op where the platform has no clock (browser
/// WebAssembly).
struct Stopwatch(#[cfg(not(target_arch = "wasm32"))] std::time::Instant);

impl Stopwatch {
    fn start() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        return Stopwatch(std::time::Instant::now());
        #[cfg(target_arch = "wasm32")]
        Stopwatch()
    }
    fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        return self.0.elapsed();
        #[cfg(target_arch = "wasm32")]
        Duration::ZERO
    }
}

/// Finish every session; in parallel where threads exist, one after the other
/// where they do not.
fn finish_one(slot: Slot, asked: Vec<(usize, String)>) -> Result<Heard> {
    if asked.is_empty() {
        return Ok(Heard {
            transcript: slot.session.finish()?,
            scores: Vec::new(),
        });
    }
    let texts: Vec<String> = asked.iter().map(|(_, t)| t.clone()).collect();
    let (transcript, probs) = slot.session.finish_scored(&texts)?;
    let scores = match probs {
        Some(p) => asked.iter().map(|(i, _)| *i).zip(p).collect(),
        None => Vec::new(),
    };
    Ok(Heard { transcript, scores })
}

fn finish_all(slots: Vec<(Slot, Vec<(usize, String)>)>) -> Vec<(usize, Result<Heard>)> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::scope(|s| {
            let handles: Vec<_> = slots
                .into_iter()
                .map(|(slot, asked)| (slot.model, s.spawn(move || finish_one(slot, asked))))
                .collect();
            handles
                .into_iter()
                .map(|(m, h)| {
                    (
                        m,
                        h.join()
                            .unwrap_or_else(|_| Err(Error::Model("session panicked".into()))),
                    )
                })
                .collect()
        })
    }
    #[cfg(target_arch = "wasm32")]
    {
        slots
            .into_iter()
            .map(|(slot, asked)| (slot.model, finish_one(slot, asked)))
            .collect()
    }
}

/// How a command is recognised.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CommandMode {
    /// Transcribe, then compare the text with the phrases.
    Text,
    /// Ask each model how likely the utterance is each phrase (for models
    /// that can score; others fall back to [`CommandMode::Text`]).
    Scored,
    /// Either route; the more confident one wins.
    #[default]
    Either,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ListenerOptions {
    /// How an utterance is decided to be a command.
    pub command_mode: CommandMode,
    pub segmenter: SegmenterOptions,
    pub matching: MatchOptions,
    /// A command is reported only at or above this confidence.
    pub min_confidence: f32,
    /// Restrict recognition to these languages (ISO 639-1). `None`: every
    /// language of every model, a model that has several choosing by itself.
    pub languages: Option<Vec<String>>,
    /// Report [`Event::Partial`] while the person is still speaking, at most
    /// every `partial_interval_ms`, for models that can.
    pub partials: bool,
    pub partial_interval_ms: u32,
}

impl Default for ListenerOptions {
    fn default() -> Self {
        ListenerOptions {
            command_mode: CommandMode::default(),
            segmenter: SegmenterOptions::default(),
            matching: MatchOptions::default(),
            min_confidence: 0.6,
            languages: None,
            partials: false,
            partial_interval_ms: 300,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommandEvent {
    pub command: CommandMatch,
    /// The model whose transcript matched.
    pub model: String,
    /// Time from the end-of-speech decision to this event: the compute part of
    /// the delay (the rest is [`SegmenterOptions::hangover_ms`]).
    pub processing: Duration,
    pub speech_ms: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Utterance {
    /// The transcript chosen: the one that matched a command, else the one
    /// the model was most certain of.
    pub transcript: Transcript,
    pub model: String,
    /// What every model heard.
    pub candidates: Vec<(String, Transcript)>,
    pub speech_ms: u32,
    pub processing: Duration,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    SpeechStarted,
    Partial(Transcript),
    SpeechEnded {
        speech_ms: u32,
    },
    /// Only when a [`CommandSet`] was given and an utterance matched it.
    Command(CommandEvent),
    /// Every finished utterance, whether or not it was a command.
    Utterance(Utterance),
}

struct Slot {
    model: usize,
    session: Box<dyn Session>,
}

/// What one model made of an utterance: its transcript and, when asked and
/// able, the probability of each of the phrases it was given.
struct Heard {
    transcript: Transcript,
    /// `(index into CommandSet::phrases, probability)`.
    scores: Vec<(usize, f32)>,
}

/// Feed it audio; it finds the utterances, recognises them and matches
/// commands.
pub struct Listener {
    vad: Box<dyn Vad>,
    models: Vec<Box<dyn SpeechModel>>,
    commands: CommandSet,
    opts: ListenerOptions,
    segmenter: Segmenter,
    resampler: Option<(u32, Resampler)>,
    frame: Vec<f32>,
    slots: Vec<Slot>,
    last_partial: Option<(usize, String)>,
    since_partial: usize,
}

impl Listener {
    pub fn new(
        vad: Box<dyn Vad>,
        models: Vec<Box<dyn SpeechModel>>,
        opts: ListenerOptions,
    ) -> Self {
        let frame_len = vad.frame_len();
        Listener {
            segmenter: Segmenter::new(opts.segmenter, frame_len),
            vad,
            models,
            commands: CommandSet::new(),
            opts,
            resampler: None,
            frame: Vec::new(),
            slots: Vec::new(),
            last_partial: None,
            since_partial: 0,
        }
    }

    pub fn with_commands(mut self, commands: CommandSet) -> Self {
        self.commands = commands;
        self
    }

    pub fn set_commands(&mut self, commands: CommandSet) {
        self.commands = commands;
    }

    pub fn options(&self) -> &ListenerOptions {
        &self.opts
    }

    /// Whether an utterance is in progress.
    pub fn in_speech(&self) -> bool {
        self.segmenter.in_speech()
    }

    /// Interleaved 16-bit PCM at any rate.
    pub fn push_i16(&mut self, pcm: &[i16], rate: u32, channels: usize) -> Result<Vec<Event>> {
        self.push(&audio::i16_to_mono(pcm, channels), rate)
    }

    /// Mono `f32` PCM in `[-1, 1]` at any rate; chunks may be any size.
    pub fn push(&mut self, pcm: &[f32], rate: u32) -> Result<Vec<Event>> {
        if rate == 0 {
            return Err(Error::Audio("sample rate 0".into()));
        }
        if self.resampler.as_ref().is_none_or(|(r, _)| *r != rate) {
            self.resampler = Some((rate, Resampler::new(rate)));
        }
        let converted = self.resampler.as_mut().unwrap().1.push(pcm);
        self.frame.extend_from_slice(&converted);
        let n = self.vad.frame_len();
        let mut events = Vec::new();
        let mut off = 0;
        while self.frame.len() - off >= n {
            let frame: Vec<f32> = self.frame[off..off + n].to_vec();
            off += n;
            let p = self.vad.probability(&frame)?;
            for se in self.segmenter.push(&frame, p) {
                self.on_segment(se, &mut events)?;
            }
        }
        self.frame.drain(..off);
        Ok(events)
    }

    /// End of the stream: finish an utterance in progress.
    pub fn flush(&mut self) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        if self.segmenter.in_speech() {
            // Pad the rest of the frame with silence and add enough silence
            // for the hangover to run out.
            let pad = vec![0.0f32; SAMPLE_RATE as usize];
            let rate = self.resampler.as_ref().map_or(SAMPLE_RATE, |(r, _)| *r);
            let _ = rate;
            self.frame.clear();
            let n = self.vad.frame_len();
            for chunk in pad.chunks_exact(n) {
                let p = self.vad.probability(chunk)?;
                for se in self.segmenter.push(chunk, p) {
                    self.on_segment(se, &mut events)?;
                }
                if !self.segmenter.in_speech() {
                    break;
                }
            }
        }
        self.vad.reset();
        self.segmenter.reset();
        self.frame.clear();
        Ok(events)
    }

    fn open_sessions(&self) -> Result<Vec<Slot>> {
        let mut slots = Vec::new();
        for (i, m) in self.models.iter().enumerate() {
            let langs: Vec<&String> = m
                .languages()
                .iter()
                .filter(|l| {
                    self.opts
                        .languages
                        .as_ref()
                        .is_none_or(|want| want.contains(l))
                })
                .collect();
            if langs.is_empty() && self.opts.languages.is_some() {
                continue; // this model has none of the wanted languages
            }
            if m.languages().len() <= 1 {
                let l = langs.first().map(|s| s.as_str());
                slots.push(Slot {
                    model: i,
                    session: m.session(l)?,
                });
            } else if self.opts.languages.is_some() {
                for l in langs {
                    slots.push(Slot {
                        model: i,
                        session: m.session(Some(l))?,
                    });
                }
            } else {
                slots.push(Slot {
                    model: i,
                    session: m.session(None)?,
                });
            }
        }
        if slots.is_empty() {
            return Err(Error::Model(
                "no model covers the requested languages".into(),
            ));
        }
        Ok(slots)
    }

    fn on_segment(&mut self, se: SegEvent, events: &mut Vec<Event>) -> Result<()> {
        match se {
            SegEvent::Start { audio } => {
                self.slots = self.open_sessions()?;
                self.last_partial = None;
                self.since_partial = 0;
                events.push(Event::SpeechStarted);
                self.feed(&audio, events)?;
            }
            SegEvent::Audio(a) => self.feed(&a, events)?,
            SegEvent::End { speech_samples, .. } => {
                let speech_ms = (speech_samples * 1000 / SAMPLE_RATE as usize) as u32;
                events.push(Event::SpeechEnded { speech_ms });
                let t0 = Stopwatch::start();
                let slots = std::mem::take(&mut self.slots);
                let scored = self.opts.command_mode != CommandMode::Text;
                let slots: Vec<(Slot, Vec<(usize, String)>)> = slots
                    .into_iter()
                    .map(|slot| {
                        let langs = self.models[slot.model].languages();
                        let asked = if scored {
                            self.commands
                                .phrases()
                                .enumerate()
                                .filter(|(_, (_, p))| {
                                    p.language.as_ref().is_none_or(|l| langs.contains(l))
                                })
                                .map(|(i, (_, p))| (i, p.text.clone()))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        (slot, asked)
                    })
                    .collect();
                let results = finish_all(slots);
                let mut heard = Vec::new();
                for (m, r) in results {
                    heard.push((self.models[m].id().to_string(), r?));
                }
                let processing = t0.elapsed();
                self.report(heard, speech_ms, processing, events);
            }
        }
        Ok(())
    }

    fn feed(&mut self, pcm: &[f32], events: &mut Vec<Event>) -> Result<()> {
        for s in &mut self.slots {
            s.session.accept(pcm)?;
        }
        if self.opts.partials {
            self.since_partial += pcm.len();
            let interval = self.opts.partial_interval_ms as usize * SAMPLE_RATE as usize / 1000;
            if self.since_partial >= interval {
                self.since_partial = 0;
                for (i, s) in self.slots.iter_mut().enumerate() {
                    if let Some(t) = s.session.partial()? {
                        let changed = self
                            .last_partial
                            .as_ref()
                            .is_none_or(|(j, txt)| *j != i || *txt != t.text);
                        if changed && !t.text.is_empty() {
                            self.last_partial = Some((i, t.text.clone()));
                            events.push(Event::Partial(t));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn report(
        &self,
        heard: Vec<(String, Heard)>,
        speech_ms: u32,
        processing: Duration,
        events: &mut Vec<Event>,
    ) {
        let mut chosen: Option<usize> = None;
        if !self.commands.is_empty() {
            let mode = self.opts.command_mode;
            let mut best: Option<(usize, CommandMatch)> = None;
            let mut consider = |i: usize, m: CommandMatch| {
                if best
                    .as_ref()
                    .is_none_or(|(_, b)| m.confidence > b.confidence)
                {
                    best = Some((i, m));
                }
            };
            for (i, (_, h)) in heard.iter().enumerate() {
                let can_score = !h.scores.is_empty();
                if (mode != CommandMode::Scored || !can_score)
                    && let Some(m) = self.commands.best_match(&h.transcript, self.opts.matching)
                {
                    consider(i, m);
                }
                if mode != CommandMode::Text
                    && can_score
                    && let Some(m) = self.commands.best_scored(&h.scores, &h.transcript)
                {
                    consider(i, m);
                }
            }
            let candidates: Vec<(String, Transcript)> = heard
                .iter()
                .map(|(n, h)| (n.clone(), h.transcript.clone()))
                .collect();
            if let Some((i, m)) = best
                && m.confidence >= self.opts.min_confidence
            {
                chosen = Some(i);
                events.push(Event::Command(CommandEvent {
                    command: m,
                    model: candidates[i].0.clone(),
                    processing,
                    speech_ms,
                }));
            }
        }
        let candidates: Vec<(String, Transcript)> =
            heard.into_iter().map(|(n, h)| (n, h.transcript)).collect();
        let pick = chosen.unwrap_or_else(|| {
            candidates
                .iter()
                .enumerate()
                .filter(|(_, (_, t))| !t.text.trim().is_empty())
                .max_by(|a, b| {
                    a.1.1
                        .mean_logprob()
                        .partial_cmp(&b.1.1.mean_logprob())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map_or(0, |(i, _)| i)
        });
        if let Some((model, transcript)) = candidates.get(pick).cloned() {
            events.push(Event::Utterance(Utterance {
                transcript,
                model,
                candidates,
                speech_ms,
                processing,
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeModel, FakeVad};

    fn tone(ms: usize) -> Vec<f32> {
        (0..ms * 16).map(|i| 0.3 * (i as f32 * 0.2).sin()).collect()
    }

    fn quiet(ms: usize) -> Vec<f32> {
        vec![0.0; ms * 16]
    }

    fn commands() -> CommandSet {
        CommandSet::new()
            .command("next", &["next slide"], Some("en"))
            .command("next", &["weiter"], Some("de"))
    }

    fn listener(models: Vec<Box<dyn SpeechModel>>) -> Listener {
        Listener::new(Box::new(FakeVad), models, ListenerOptions::default())
            .with_commands(commands())
    }

    fn run(l: &mut Listener, audio: &[f32], rate: u32) -> Vec<Event> {
        let mut ev = Vec::new();
        for c in audio.chunks(1234) {
            ev.extend(l.push(c, rate).unwrap());
        }
        ev
    }

    fn scene() -> Vec<f32> {
        let mut a = quiet(500);
        a.extend(tone(800));
        a.extend(quiet(600));
        a
    }

    #[test]
    fn a_spoken_command_is_reported_once() {
        let mut l = listener(vec![Box::new(FakeModel::saying("Next slide.", "en"))]);
        let ev = run(&mut l, &scene(), 16_000);
        let kinds: Vec<&str> = ev
            .iter()
            .map(|e| match e {
                Event::SpeechStarted => "start",
                Event::Partial(_) => "partial",
                Event::SpeechEnded { .. } => "end",
                Event::Command(_) => "command",
                Event::Utterance(_) => "utterance",
            })
            .collect();
        assert_eq!(kinds, ["start", "end", "command", "utterance"]);
        let Event::Command(c) = &ev[2] else { panic!() };
        assert_eq!(c.command.name, "next");
        assert!(c.speech_ms >= 700 && c.speech_ms <= 900, "{}", c.speech_ms);
    }

    #[test]
    fn ordinary_talk_is_an_utterance_but_no_command() {
        let mut l = listener(vec![Box::new(FakeModel::saying("what a lovely day", "en"))]);
        let ev = run(&mut l, &scene(), 16_000);
        assert!(!ev.iter().any(|e| matches!(e, Event::Command(_))));
        assert!(
            ev.iter().any(
                |e| matches!(e, Event::Utterance(u) if u.transcript.text == "what a lovely day")
            )
        );
    }

    #[test]
    fn silence_produces_nothing() {
        let mut l = listener(vec![Box::new(FakeModel::saying("next slide", "en"))]);
        assert!(run(&mut l, &quiet(5000), 16_000).is_empty());
    }

    #[test]
    fn languages_are_listened_to_at_once() {
        let mut l = listener(vec![
            Box::new(FakeModel::saying("why to", "en")),
            Box::new(FakeModel::saying("weiter", "de")),
        ]);
        let ev = run(&mut l, &scene(), 16_000);
        let cmd = ev.iter().find_map(|e| match e {
            Event::Command(c) => Some(c),
            _ => None,
        });
        let c = cmd.expect("german command heard");
        assert_eq!(c.model, "fake-de");
        let u = ev.iter().find_map(|e| match e {
            Event::Utterance(u) => Some(u),
            _ => None,
        });
        assert_eq!(u.unwrap().candidates.len(), 2);
    }

    #[test]
    fn restricting_languages_skips_models() {
        let opts = ListenerOptions {
            languages: Some(vec!["de".into()]),
            ..Default::default()
        };
        let en = FakeModel::saying("next slide", "en");
        let en_heard = en.heard.clone();
        let mut l = Listener::new(
            Box::new(FakeVad),
            vec![Box::new(en), Box::new(FakeModel::saying("weiter", "de"))],
            opts,
        )
        .with_commands(commands());
        let ev = run(&mut l, &scene(), 16_000);
        assert!(en_heard.lock().unwrap().is_empty());
        assert!(
            ev.iter()
                .any(|e| matches!(e, Event::Command(c) if c.model == "fake-de"))
        );
    }

    #[test]
    fn any_input_rate_and_chunk_size_works() {
        for rate in [8_000u32, 44_100, 48_000] {
            let mut audio = Vec::new();
            for (d, f) in [(500usize, 0.0f32), (800, 0.3), (600, 0.0)] {
                for i in 0..(rate as usize * d / 1000) {
                    audio.push(f * (i as f32 * 0.2).sin());
                }
            }
            let mut l = listener(vec![Box::new(FakeModel::saying("next slide", "en"))]);
            let ev = run(&mut l, &audio, rate);
            assert!(
                ev.iter().any(|e| matches!(e, Event::Command(_))),
                "rate {rate}"
            );
        }
    }

    #[test]
    fn the_model_hears_the_whole_utterance() {
        let m = FakeModel::saying("next slide", "en");
        let heard = m.heard.clone();
        let mut l = listener(vec![Box::new(m)]);
        run(&mut l, &scene(), 16_000);
        let h = heard.lock().unwrap();
        assert_eq!(h.len(), 1);
        // 800 ms of tone + pre-roll + hangover, never less than the speech.
        assert!(h[0] >= 800 * 16, "{}", h[0]);
        assert!(h[0] <= 1_400 * 16, "{}", h[0]);
    }

    #[test]
    fn a_failing_model_is_an_error() {
        let mut l = listener(vec![Box::new(FakeModel::failing("en", "boom"))]);
        let mut err = None;
        for c in scene().chunks(1234) {
            if let Err(e) = l.push(c, 16_000) {
                err = Some(e);
            }
        }
        assert!(err.unwrap().to_string().contains("boom"));
    }

    #[test]
    fn flush_finishes_an_utterance_in_progress() {
        let mut l = listener(vec![Box::new(FakeModel::saying("next slide", "en"))]);
        let mut audio = quiet(300);
        audio.extend(tone(500));
        let mut ev = run(&mut l, &audio, 16_000);
        assert!(l.in_speech());
        ev.extend(l.flush().unwrap());
        assert!(ev.iter().any(|e| matches!(e, Event::Command(_))));
        assert!(!l.in_speech());
    }

    #[test]
    fn a_scored_phrase_is_a_command_even_when_the_text_is_off() {
        let m = || FakeModel::scoring("Nix slight", "next slide", "en");
        let mut l = listener(vec![Box::new(m())]);
        let ev = run(&mut l, &scene(), 16_000);
        let c = ev.iter().find_map(|e| match e {
            Event::Command(c) => Some(c),
            _ => None,
        });
        let c = c.expect("scored command");
        assert_eq!(c.command.source, crate::MatchSource::Scored);
        assert_eq!(c.command.name, "next");
        // Text only: not heard.
        let opts = ListenerOptions {
            command_mode: CommandMode::Text,
            ..Default::default()
        };
        let mut l =
            Listener::new(Box::new(FakeVad), vec![Box::new(m())], opts).with_commands(commands());
        assert!(
            !run(&mut l, &scene(), 16_000)
                .iter()
                .any(|e| matches!(e, Event::Command(_)))
        );
    }

    #[test]
    fn a_model_that_cannot_score_falls_back_to_the_text() {
        let opts = ListenerOptions {
            command_mode: CommandMode::Scored,
            ..Default::default()
        };
        let mut l = Listener::new(
            Box::new(FakeVad),
            vec![Box::new(FakeModel::saying("next slide", "en"))],
            opts,
        )
        .with_commands(commands());
        assert!(
            run(&mut l, &scene(), 16_000)
                .iter()
                .any(|e| matches!(e, Event::Command(_)))
        );
    }

    #[test]
    fn scoring_asks_only_for_the_models_languages() {
        // The German phrase is not scored by the English model.
        let mut l = listener(vec![
            Box::new(FakeModel::scoring("whatever", "weiter", "en")),
            Box::new(FakeModel::scoring("whatever", "weiter", "de")),
        ]);
        let ev = run(&mut l, &scene(), 16_000);
        let c = ev.iter().find_map(|e| match e {
            Event::Command(c) => Some(c),
            _ => None,
        });
        assert_eq!(c.expect("command").model, "fake-de");
    }

    #[test]
    fn low_confidence_is_not_a_command() {
        let opts = ListenerOptions {
            min_confidence: 0.99,
            ..Default::default()
        };
        let mut l = Listener::new(
            Box::new(FakeVad),
            vec![Box::new(FakeModel::saying("next slides", "en"))],
            opts,
        )
        .with_commands(commands());
        let ev = run(&mut l, &scene(), 16_000);
        assert!(!ev.iter().any(|e| matches!(e, Event::Command(_))));
    }
}
