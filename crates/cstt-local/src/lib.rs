// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cstt-local: speech recognition models on ONNX Runtime, on the best
//! hardware the device has.
//!
//! * [`moonshine`]: Moonshine Tiny Streaming, English (43 MiB) and German
//!   (31 MiB), MIT.
//! * [`whisper`]: Whisper Tiny multilingual, int8 (41 MiB), MIT.
//! * [`silero`]: Silero VAD (0.6 MiB), MIT.
//!
//! Models are fetched on first use by an explicit call ([`cache::Pack::download`])
//! and verified by checksum; afterwards everything works offline.

pub mod cache;
mod canary;
pub mod device;
mod logmel;
pub mod models;
pub mod moonshine;
mod ort_env;
pub mod probe;
pub mod select;
pub mod silero;
mod tensors;
pub mod whisper;

pub use device::{Accelerator, DeviceRequest};
pub use models::{Engine, Models};
pub use moonshine::Moonshine;
pub use select::Selection;
pub use silero::SileroVad;
pub use whisper::Whisper;

/// How to run a model.
#[derive(Clone, Debug)]
pub struct Options {
    /// `auto`, `gpu`, `npu`, `cpu` or one accelerator; see docs/accelerators.md.
    pub device: DeviceRequest,
    /// Intra-op threads; 0 lets the runtime choose.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            device: DeviceRequest::Auto,
            threads: 4,
        }
    }
}

impl Options {
    pub fn device(mut self, d: DeviceRequest) -> Self {
        self.device = d;
        self
    }
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = n;
        self
    }
}
