// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Silero VAD v5 (Silero Team, MIT) on ONNX Runtime, always on the CPU: one
//! 32 ms frame is a fraction of a millisecond of work, and a GPU round trip
//! would cost more than it saves.

use crate::cache::{FileSpec, Pack, PackExt};
use crate::tensors::{err, f32t, get_f32};
use chws::tensor::Tensor;
use chws::{Accelerator, Backend, OpenOptions, Session};
use cstt::{Error, Result, Vad};
use std::path::Path;

static FILES: [FileSpec; 1] = [FileSpec {
    name: "silero_vad.onnx",
    url_path: "onnx/model.onnx",
    sha256: "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808",
    size: 2243022,
}];

/// Silero VAD v5: 2.1 MiB.
pub static PACK: Pack = Pack {
    id: "silero-vad-v5-e71cae96",
    base_url: "https://huggingface.co/onnx-community/silero-vad/resolve/e71cae966052b992a7eca6b17738916ce0eca4ec",
    files: &FILES,
    licence: "MIT",
};

const FRAME: usize = 512;
const CONTEXT: usize = 64;

pub struct SileroVad {
    session: Box<dyn Session>,
    state: Vec<f32>,
    context: Vec<f32>,
}

impl SileroVad {
    pub fn open(cache: &Path) -> Result<SileroVad> {
        let dir = PACK.locate(cache)?;
        let session = cnnx::Cnnx::new()
            .open(
                &dir.join("silero_vad.onnx"),
                Accelerator::Cpu,
                &OpenOptions {
                    threads: 1,
                    profile: None,
                },
            )
            .map_err(Error::Model)?;
        Ok(SileroVad {
            session,
            state: vec![0.0; 2 * 128],
            context: vec![0.0; CONTEXT],
        })
    }

    fn run(&mut self, frame: &[f32]) -> std::result::Result<f32, String> {
        let mut input = Vec::with_capacity(CONTEXT + FRAME);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(frame);
        let input_t = f32t(&[1, CONTEXT + FRAME], input.clone())?;
        let state_t = f32t(&[2, 1, 128], self.state.clone())?;
        let sr = Tensor::i64(Vec::new(), vec![16000]).map_err(err)?;
        let out = self.session.run(
            &[("input", &input_t), ("state", &state_t), ("sr", &sr)],
            &["output", "stateN"],
        )?;
        let p = get_f32(&out, "output")?[0];
        self.state = get_f32(&out, "stateN")?.to_vec();
        self.context = input[input.len() - CONTEXT..].to_vec();
        Ok(p)
    }
}

impl Vad for SileroVad {
    fn frame_len(&self) -> usize {
        FRAME
    }

    fn probability(&mut self, frame: &[f32]) -> Result<f32> {
        if frame.len() != FRAME {
            return Err(Error::Audio(format!(
                "silero wants {FRAME} samples, got {}",
                frame.len()
            )));
        }
        self.run(frame).map_err(Error::Model)
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}
