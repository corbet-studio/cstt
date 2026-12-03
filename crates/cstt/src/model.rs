// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The interface a speech recognition model implements.

use crate::Result;

/// One decoded token with the model's log probability for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub text: String,
    /// Natural logarithm of the probability the model gave the chosen token
    /// when it chose it (greedy decoding), at most 0.
    pub logprob: f32,
}

/// What a model heard in one stretch of audio.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Transcript {
    pub text: String,
    /// ISO 639-1 code of the language the text is in, when known.
    pub language: Option<String>,
    pub tokens: Vec<Token>,
}

impl Transcript {
    pub fn new(text: impl Into<String>, language: Option<&str>) -> Self {
        Transcript {
            text: text.into(),
            language: language.map(str::to_string),
            tokens: Vec::new(),
        }
    }

    /// Mean token log probability; 0 when there are no tokens (unknown).
    pub fn mean_logprob(&self) -> f32 {
        if self.tokens.is_empty() {
            return 0.0;
        }
        self.tokens.iter().map(|t| t.logprob).sum::<f32>() / self.tokens.len() as f32
    }

    /// Mean log probability over the tokens that carry letters or digits;
    /// punctuation and spacing tokens (where a model is often unsure whether
    /// to write a full stop) are left out. Falls back to
    /// [`mean_logprob`](Transcript::mean_logprob).
    pub fn content_logprob(&self) -> f32 {
        let c: Vec<f32> = self
            .tokens
            .iter()
            .filter(|t| t.text.chars().any(char::is_alphanumeric))
            .map(|t| t.logprob)
            .collect();
        if c.is_empty() {
            self.mean_logprob()
        } else {
            c.iter().sum::<f32>() / c.len() as f32
        }
    }

    /// Lowest token log probability; 0 when there are no tokens.
    pub fn min_logprob(&self) -> f32 {
        self.tokens.iter().map(|t| t.logprob).fold(0.0f32, f32::min)
    }
}

/// One utterance being recognised. Audio is mono, 16 kHz, `f32` in `[-1, 1]`.
///
/// A streaming model does work in [`accept`](Session::accept) so that
/// [`finish`](Session::finish) is quick; a model that cannot stream just keeps
/// the audio.
pub trait Session: Send {
    fn accept(&mut self, pcm: &[f32]) -> Result<()>;
    /// The text so far, or `None` when the model cannot say before the end
    /// (it must not be expensive to call repeatedly).
    fn partial(&mut self) -> Result<Option<Transcript>> {
        Ok(None)
    }
    /// End of utterance: the final transcript. The session is spent.
    fn finish(self: Box<Self>) -> Result<Transcript>;

    /// End of utterance, with phrases to score: besides the transcript, the
    /// probability, in `[0, 1]`, that the utterance reads exactly as each
    /// phrase (case and final punctuation not counting). This is the
    /// small-vocabulary route for commands: it asks the model "is it one of
    /// these?" instead of "what is it?", and it is steadier on short words.
    /// `None` when the model cannot score.
    fn finish_scored(
        self: Box<Self>,
        phrases: &[String],
    ) -> Result<(Transcript, Option<Vec<f32>>)> {
        let _ = phrases;
        Ok((self.finish()?, None))
    }
}

/// A loaded speech recogniser.
pub trait SpeechModel: Send + Sync {
    /// A short stable name, such as `moonshine-tiny-streaming-de`.
    fn id(&self) -> &str;
    /// ISO 639-1 codes of the languages it transcribes.
    fn languages(&self) -> &[String];
    /// Start recognising one utterance. `language` selects one of
    /// [`languages`](SpeechModel::languages) for a model that has several;
    /// `None` lets the model choose.
    fn session(&self, language: Option<&str>) -> Result<Box<dyn Session>>;

    /// Convenience: transcribe a whole utterance.
    fn transcribe(&self, pcm: &[f32], language: Option<&str>) -> Result<Transcript> {
        let mut s = self.session(language)?;
        s.accept(pcm)?;
        s.finish()
    }
}
