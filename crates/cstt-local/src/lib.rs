// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cstt-local: speech recognition models on ONNX Runtime (through `cnnx`, the
//! ONNX back end of `chws`), on the best hardware the device has.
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
mod logmel;
pub mod models;
pub mod moonshine;
mod multi;
pub mod silero;
mod tensors;
pub mod whisper;

// Hardware selection is chws; the modules keep their old paths.
pub use chws::select::Selection;
pub use chws::{Accelerator, DeviceRequest, device, probe, select};
pub use models::{Engine, Models};
pub use moonshine::Moonshine;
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

/// Whether `auto` should look for a GPU or NPU for these models. Measured on
/// the build machine (docs/MEASUREMENTS.md, "Accelerators"): Whisper Tiny on
/// the RX 6800 through WebGPU is about three times slower than 4 CPU threads,
/// Moonshine Tiny Streaming does not open on WebGPU at all, and a phrase is a
/// second of audio, so the transfers cost more than the arithmetic saves.
/// `auto` therefore means the CPU for these models; `gpu`, `npu` and a named
/// accelerator are still honoured (and still checked by the canary). Flip this
/// when a larger model or a better provider changes the measurement.
pub const AUTO_USES_ACCELERATORS: bool = false;

/// The request actually planned: `auto` becomes the CPU unless
/// [`AUTO_USES_ACCELERATORS`].
pub(crate) fn effective(request: DeviceRequest) -> DeviceRequest {
    match request {
        DeviceRequest::Auto if !AUTO_USES_ACCELERATORS => DeviceRequest::Only(Accelerator::Cpu),
        r => r,
    }
}
