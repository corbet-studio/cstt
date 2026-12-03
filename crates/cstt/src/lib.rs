// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cstt: speech to text for applications, without knowing a model or a product.
//!
//! The application streams PCM audio into a [`Listener`] and receives
//! [`Event`]s: speech started, partial and final text, and, when it gave a
//! [`CommandSet`], which command was said with a confidence. The library opens
//! no microphone (see the `cstt-mic` crate for an optional native helper).
//!
//! Everything model specific sits behind the [`SpeechModel`] and [`Vad`]
//! traits; the `cstt-local` crate provides ONNX Runtime implementations.
//! This crate has no dependency on a runtime and builds for WebAssembly.
//!
//! ```
//! use cstt::{CommandSet, Listener, ListenerOptions};
//! # use cstt::fake::{FakeModel, FakeVad};
//! let commands = CommandSet::new()
//!     .command("next", &["next slide", "next"], Some("en"))
//!     .command("next", &["weiter", "nächste folie"], Some("de"));
//! # let (vad, model) = (FakeVad::default(), FakeModel::saying("next slide", "en"));
//! let mut listener = Listener::new(Box::new(vad), vec![Box::new(model)], ListenerOptions::default())
//!     .with_commands(commands);
//! let silence = vec![0.0f32; 16_000];
//! for event in listener.push(&silence, 16_000).unwrap() {
//!     println!("{event:?}");
//! }
//! ```

pub mod audio;
pub mod commands;
pub mod fake;
pub mod listener;
pub mod model;
pub mod text;
pub mod vad;

pub use audio::{Resampler, SAMPLE_RATE};
pub use commands::{Command, CommandMatch, CommandSet, MatchOptions, MatchSource};
pub use listener::{CommandMode, Event, Listener, ListenerOptions};
pub use model::{Session, SpeechModel, Token, Transcript};
pub use vad::{EnergyVad, Segmenter, SegmenterOptions, Vad};

use std::fmt;

/// Every failure the library reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A model could not be found, loaded or run.
    Model(String),
    /// The audio given was not usable.
    Audio(String),
    /// A model file is missing from the cache and was not fetched.
    NotCached(String),
    /// A download or its checksum failed.
    Download(String),
    /// A device request could not be satisfied.
    Device(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(s) => write!(f, "model: {s}"),
            Error::Audio(s) => write!(f, "audio: {s}"),
            Error::NotCached(s) => write!(f, "not in the model cache: {s}"),
            Error::Download(s) => write!(f, "download: {s}"),
            Error::Device(s) => write!(f, "device: {s}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
