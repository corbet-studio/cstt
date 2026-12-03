// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Silero VAD v5 (Silero Team, MIT) on ONNX Runtime, always on the CPU: one
//! 32 ms frame is a fraction of a millisecond of work, and a GPU round trip
//! would cost more than it saves.

use crate::cache::{FileSpec, Pack};
use crate::device::Accelerator;
use crate::ort_env::Loader;
use crate::tensors::{err, f32t};
use cstt::{Error, Result, Vad};
use ort::session::Session;
use ort::value::Tensor;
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
    session: Session,
    state: Vec<f32>,
    context: Vec<f32>,
}

impl SileroVad {
    pub fn open(cache: &Path) -> Result<SileroVad> {
        let dir = PACK.locate(cache)?;
        let session = Loader {
            accelerator: Accelerator::Cpu,
            threads: 1,
        }
        .load(&dir.join("silero_vad.onnx"))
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
        let out = self
            .session
            .run(ort::inputs![
                "input" => f32t(&[1, CONTEXT + FRAME], input.clone())?,
                "state" => f32t(&[2, 1, 128], self.state.clone())?,
                "sr" => Tensor::from_array((Vec::<usize>::new(), vec![16000i64])).map_err(err)?,
            ])
            .map_err(err)?;
        let p = out["output"].try_extract_tensor::<f32>().map_err(err)?.1[0];
        self.state = out["stateN"]
            .try_extract_tensor::<f32>()
            .map_err(err)?
            .1
            .to_vec();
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
