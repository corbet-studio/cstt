// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Optional helper: the default microphone, natively, feeding a
//! [`cstt::Listener`].
//!
//! cstt itself opens no microphone. This crate is the smallest bridge for
//! applications that want one (it uses `cpal`: ALSA/PipeWire on Linux,
//! WASAPI on Windows, CoreAudio on macOS). In a browser the equivalent is an
//! `AudioWorklet` that posts `Float32Array` chunks of `getUserMedia` audio to
//! the module that calls [`cstt::Listener::push`] (any sample rate is fine).

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Sample, SampleFormat};
use cstt::{Error, Event, Listener, Result};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

/// An open microphone stream. Dropping it stops the capture.
pub struct Microphone {
    _stream: cpal::Stream,
    rx: Receiver<Vec<f32>>,
    rate: u32,
    name: String,
}

fn audio_err<E: std::fmt::Display>(e: E) -> Error {
    Error::Audio(e.to_string())
}

impl Microphone {
    /// Open the default input device and start capturing.
    pub fn open_default() -> Result<Microphone> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| Error::Audio("no default input device".into()))?;
        let name = device.name().unwrap_or_else(|_| "unknown".into());
        let config = device.default_input_config().map_err(audio_err)?;
        let channels = config.channels() as usize;
        let rate = config.sample_rate().0;
        let (tx, rx) = mpsc::channel::<Vec<f32>>();
        let err_fn = |e| eprintln!("cstt-mic: stream error: {e}");
        let stream = match config.sample_format() {
            SampleFormat::F32 => device.build_input_stream(
                &config.into(),
                move |d: &[f32], _| {
                    let _ = tx.send(cstt::audio::f32_to_mono(d, channels));
                },
                err_fn,
                None,
            ),
            SampleFormat::I16 => device.build_input_stream(
                &config.into(),
                move |d: &[i16], _| {
                    let _ = tx.send(cstt::audio::i16_to_mono(d, channels));
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => device.build_input_stream(
                &config.into(),
                move |d: &[u16], _| {
                    let f: Vec<f32> = d.iter().map(|&s| f32::from_sample(s)).collect();
                    let _ = tx.send(cstt::audio::f32_to_mono(&f, channels));
                },
                err_fn,
                None,
            ),
            other => return Err(Error::Audio(format!("unsupported sample format {other:?}"))),
        }
        .map_err(audio_err)?;
        stream.play().map_err(audio_err)?;
        Ok(Microphone {
            _stream: stream,
            rx,
            rate,
            name,
        })
    }

    /// The device's name.
    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// The rate the device delivers; pass it to [`Listener::push`] (the
    /// listener resamples).
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// The next chunk of mono audio, waiting up to `timeout`.
    pub fn next_chunk(&self, timeout: Duration) -> Option<Vec<f32>> {
        match self.rx.recv_timeout(timeout) {
            Ok(c) => Some(c),
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => None,
        }
    }

    /// Feed the microphone to `listener` and hand every event to `on_event`
    /// until it returns `false` or the stream ends.
    pub fn run(
        &self,
        listener: &mut Listener,
        mut on_event: impl FnMut(Event) -> bool,
    ) -> Result<()> {
        loop {
            let Some(chunk) = self.next_chunk(Duration::from_secs(2)) else {
                return Err(Error::Audio(
                    "the microphone stopped delivering audio".into(),
                ));
            };
            for e in listener.push(&chunk, self.rate)? {
                if !on_event(e) {
                    return Ok(());
                }
            }
        }
    }
}
