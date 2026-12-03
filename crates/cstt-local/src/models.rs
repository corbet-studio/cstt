// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The convenient front door: pick languages, download once, get a
//! [`Listener`].

use crate::cache::{Pack, PackExt};
use crate::{Moonshine, Options, SileroVad, Whisper, moonshine, silero, whisper};
use cstt::{Error, Listener, ListenerOptions, Result, SpeechModel};
use std::path::{Path, PathBuf};

/// Which recogniser does the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Engine {
    /// Moonshine Tiny Streaming, one model per language (English, German):
    /// accurate for its size, quick, streams while the person speaks. The
    /// default.
    #[default]
    Moonshine,
    /// Whisper Tiny multilingual: one model for many languages, but
    /// markedly less accurate in German, slower, and it waits for the end of
    /// the utterance.
    Whisper,
}

/// A set of languages on one engine, with the voice activity detector.
#[derive(Clone, Debug)]
pub struct Models {
    cache: PathBuf,
    languages: Vec<String>,
    engine: Engine,
}

impl Models {
    /// Models kept in (and fetched into) `cache`; languages default to
    /// English and German.
    pub fn new(cache: impl Into<PathBuf>) -> Self {
        Models {
            cache: cache.into(),
            languages: vec!["en".into(), "de".into()],
            engine: Engine::default(),
        }
    }

    pub fn languages(mut self, languages: &[&str]) -> Self {
        self.languages = languages.iter().map(|s| s.to_string()).collect();
        self
    }

    pub fn engine(mut self, engine: Engine) -> Self {
        self.engine = engine;
        self
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    /// The packs this selection needs, with the voice activity detector.
    pub fn packs(&self) -> Result<Vec<&'static Pack>> {
        let mut v: Vec<&'static Pack> = vec![&silero::PACK];
        match self.engine {
            Engine::Moonshine => {
                for l in &self.languages {
                    v.push(moonshine::pack(l).ok_or_else(|| {
                        Error::Model(format!(
                            "Moonshine Tiny Streaming covers en and de, not {l:?}"
                        ))
                    })?);
                }
            }
            Engine::Whisper => v.push(&whisper::PACK),
        }
        Ok(v)
    }

    /// Bytes on disk of everything this selection loads.
    pub fn size(&self) -> Result<u64> {
        Ok(self.packs()?.iter().map(|p| p.size()).sum())
    }

    pub fn is_cached(&self) -> Result<bool> {
        Ok(self.packs()?.iter().all(|p| p.is_cached(&self.cache)))
    }

    /// Fetch what is missing from the official sources and verify it. This
    /// is the one call that uses the network; call it only with the person's
    /// consent. Everything else works offline afterwards.
    pub fn download(&self) -> Result<()> {
        for p in self.packs()? {
            p.download(&self.cache)?;
        }
        Ok(())
    }

    /// The speech models, opened on the device `opts` asks for.
    pub fn speech_models(&self, opts: &Options) -> Result<Vec<Box<dyn SpeechModel>>> {
        match self.engine {
            Engine::Moonshine => self
                .languages
                .iter()
                .map(|l| {
                    Moonshine::open(&self.cache, l, opts)
                        .map(|m| Box::new(m) as Box<dyn SpeechModel>)
                })
                .collect(),
            Engine::Whisper => {
                let langs: Vec<&str> = self.languages.iter().map(String::as_str).collect();
                Ok(vec![Box::new(Whisper::open(&self.cache, &langs, opts)?)])
            }
        }
    }

    /// A [`Listener`]: voice activity detection plus the speech models.
    pub fn listener(&self, opts: &Options, listener: ListenerOptions) -> Result<Listener> {
        let vad = SileroVad::open(&self.cache)?;
        Ok(Listener::new(
            Box::new(vad),
            self.speech_models(opts)?,
            listener,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_selection_is_both_languages_on_moonshine() {
        let m = Models::new("/nonexistent");
        let ids: Vec<_> = m.packs().unwrap().iter().map(|p| p.id).collect();
        assert_eq!(ids.len(), 3);
        assert!(ids[0].starts_with("silero"));
        assert!(ids[1].contains("-en-") && ids[2].contains("-de-"));
        // 2.1 + 43.3 + 30.7 MiB
        let mib = m.size().unwrap() as f64 / 1048576.0;
        assert!((mib - 76.1).abs() < 0.5, "{mib}");
    }

    #[test]
    fn an_unknown_language_is_an_error_not_a_silent_skip() {
        let e = Models::new("/x").languages(&["fr"]).packs().unwrap_err();
        assert!(e.to_string().contains("fr"));
        assert!(
            Models::new("/x")
                .engine(Engine::Whisper)
                .languages(&["fr"])
                .packs()
                .is_ok()
        );
    }

    #[test]
    fn nothing_is_opened_without_a_download() {
        let m = Models::new("/nonexistent/cstt-cache");
        assert!(!m.is_cached().unwrap());
        let e = m
            .listener(&Options::default(), ListenerOptions::default())
            .err()
            .unwrap();
        assert!(matches!(e, Error::NotCached(_)), "{e}");
    }
}
