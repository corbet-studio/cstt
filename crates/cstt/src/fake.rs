// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Stand-ins for a model and a detector, for the tests of applications and of
//! this library. They know nothing about audio beyond loudness.

use crate::model::{Session, SpeechModel, Transcript};
use crate::vad::Vad;
use crate::{Error, Result};
use std::sync::{Arc, Mutex};

/// Speech is any frame with a sample louder than 0.01.
#[derive(Default)]
pub struct FakeVad;

impl Vad for FakeVad {
    fn frame_len(&self) -> usize {
        512
    }
    fn probability(&mut self, frame: &[f32]) -> Result<f32> {
        Ok(if frame.iter().any(|v| v.abs() > 0.01) {
            1.0
        } else {
            0.0
        })
    }
    fn reset(&mut self) {}
}

/// A model that answers every utterance with the same text, or fails.
pub struct FakeModel {
    id: String,
    languages: Vec<String>,
    answer: std::result::Result<String, String>,
    /// When set, the model can score phrases: this is what it *means*
    /// (a phrase equal to it gets probability 0.9, others 0.01), whatever
    /// text it writes.
    meaning: Option<String>,
    /// Number of samples every session was given, per finished utterance.
    pub heard: Arc<Mutex<Vec<usize>>>,
}

impl FakeModel {
    pub fn saying(text: &str, language: &str) -> Self {
        FakeModel {
            id: format!("fake-{language}"),
            languages: vec![language.to_string()],
            answer: Ok(text.to_string()),
            meaning: None,
            heard: Default::default(),
        }
    }

    /// A model that writes `text` but, asked to score phrases, believes the
    /// utterance was `meaning`.
    pub fn scoring(text: &str, meaning: &str, language: &str) -> Self {
        let mut m = FakeModel::saying(text, language);
        m.meaning = Some(meaning.to_string());
        m
    }

    pub fn failing(language: &str, why: &str) -> Self {
        FakeModel {
            id: format!("fake-{language}"),
            languages: vec![language.to_string()],
            answer: Err(why.to_string()),
            meaning: None,
            heard: Default::default(),
        }
    }
}

struct FakeSession {
    language: String,
    answer: std::result::Result<String, String>,
    meaning: Option<String>,
    samples: usize,
    heard: Arc<Mutex<Vec<usize>>>,
}

impl Session for FakeSession {
    fn accept(&mut self, pcm: &[f32]) -> Result<()> {
        self.samples += pcm.len();
        Ok(())
    }
    fn finish_scored(
        self: Box<Self>,
        phrases: &[String],
    ) -> Result<(Transcript, Option<Vec<f32>>)> {
        let probs = self.meaning.as_ref().map(|m| {
            phrases
                .iter()
                .map(|p| {
                    if crate::text::normalize(p) == crate::text::normalize(m) {
                        0.9
                    } else {
                        0.01
                    }
                })
                .collect()
        });
        Ok((self.finish()?, probs))
    }

    fn finish(self: Box<Self>) -> Result<Transcript> {
        self.heard.lock().unwrap().push(self.samples);
        match &self.answer {
            Ok(t) => Ok(Transcript::new(t.clone(), Some(&self.language))),
            Err(e) => Err(Error::Model(e.clone())),
        }
    }
}

impl SpeechModel for FakeModel {
    fn id(&self) -> &str {
        &self.id
    }
    fn languages(&self) -> &[String] {
        &self.languages
    }
    fn session(&self, _language: Option<&str>) -> Result<Box<dyn Session>> {
        Ok(Box::new(FakeSession {
            language: self.languages[0].clone(),
            answer: self.answer.clone(),
            meaning: self.meaning.clone(),
            samples: 0,
            heard: self.heard.clone(),
        }))
    }
}
