# cstt

Speech to text on the device, on the best hardware it has. A small Rust
library for spoken **commands** ("next slide", "weiter") and for
**transcription** of short utterances, in English and German, with models
under 64 MiB, no cloud and no product knowledge. The sibling of `ctts`
(text to speech) and `cmbd` (embeddings).

Licensed under `LGPL-3.0-only WITH LGPL-3.0-linking-exception`; see `LICENSE.md`.

| Part | What |
| --- | --- |
| `crates/cstt` | The interface and everything model free: `Listener` (audio in, events out), voice activity segmentation, `CommandSet` matching, resampling, `SpeechModel`/`Vad` traits, fakes for tests. No runtime dependency; builds for `wasm32-unknown-unknown`. |
| `crates/cstt-local` | The model drivers on the common layer `chws` (device selection, the model store) and its ONNX back end `cnnx`: `auto`, `gpu`, `npu`, `cpu` or a named accelerator, canary check, step-by-step fallback to the CPU. Moonshine Tiny Streaming (English, German), Whisper Tiny, Silero VAD. Model download on request, by checksum. |
| `crates/cstt-mic` | Optional: the default microphone natively (`cpal`) feeding a `Listener`. |
| `crates/cstt-eval` | The measurement tool and the page generator (not for applications). |
| `docs/SURVEY.md` | The candidate models, one table and one paragraph each. |
| `docs/MEASUREMENTS.md` | What was measured, how, and the results. |
| `docs/accelerators.md` | Device selection, what comes from chws, what was verified. |
| `docs/CHWS-GAPS.md` | What cstt needed from chws and cnnx and did not find, with proposals. |

## Using it in ten lines

```rust
use cstt::{CommandSet, Event, ListenerOptions};
use cstt_local::{Models, Options};

let models = Models::new("/var/cache/cstt");           // English and German, Moonshine
if !models.is_cached()? { models.download()?; }        // 76 MiB, once, with the person's consent
let commands = CommandSet::new()
    .command("next", &["next slide", "next"], Some("en"))
    .command("next", &["weiter", "nächste Folie"], Some("de"))
    .command("back", &["go back", "previous slide"], Some("en"))
    .command("back", &["zurück"], Some("de"));
let mut listener = models.listener(&Options::default(), ListenerOptions::default())?.with_commands(commands);
for chunk in audio_chunks {                            // any rate, any chunk size, mono f32
    for event in listener.push(&chunk, 48_000)? {
        if let Event::Command(c) = event { println!("{} ({:.2})", c.command.name, c.command.confidence); }
    }
}
```

The application passes PCM chunks; the library finds the utterances itself
(voice activity detection), recognises them, and reports the command with a
confidence, or the text of an ordinary utterance as `Event::Utterance`. A command
is decided two ways, both on by default (`ListenerOptions::command_mode`): by
the **text** (what was heard, compared with the phrases) and by **scoring** (the
model is asked how likely the utterance is each phrase; Moonshine can, Whisper
cannot); the more confident one wins. Both
languages are listened to at once and the better match wins. A command fires
only if (nearly) the whole utterance is one of its phrases, so the same words
inside ordinary talk do not trigger it; `MatchOptions::extra_words` relaxes that.
`ListenerOptions::partials` adds running text while the person speaks.

**Microphone.** The library opens none. Natively, `cstt_mic::Microphone::open_default()`
captures it (`mic.run(&mut listener, |event| ...)`). In a browser, capture with
`getUserMedia` and an `AudioWorklet` and hand the `Float32Array` chunks to the
listener.

**Transcription only.** `Models::speech_models` gives `Box<dyn SpeechModel>`;
`model.transcribe(&pcm_16khz, Some("de"))` returns a `Transcript` with the
text, the language and per-token log probabilities.

**Another model.** Implement `cstt::SpeechModel` (and `Session`) and hand it to
`Listener::new`; nothing else changes.

## Where the models come from, and what they cost

Nothing is downloaded at build time or implicitly. `Models::download()` (or
`cstt-eval fetch`) fetches each file from its official source at a pinned
revision (Moonshine: `moonshine-ai/moonshine-voice-assets`, Silero and Whisper:
`onnx-community` on Hugging Face), verifies it by SHA-256 and moves it into the
cache; afterwards the library works offline. The cache is the directory given to
`Models::new`.

| | Size | Languages | Licence of the weights |
| --- | --- | --- | --- |
| Moonshine Tiny Streaming | EN 43.3 MiB, DE 30.7 MiB | English, German | MIT |
| Whisper Tiny (alternative engine) | 41.3 MiB | many, German weak | MIT |
| Silero VAD v5 | 2.1 MiB | any | MIT |

English plus German with Moonshine is 76.2 MiB on disk including the detector;
one language is 33 or 45 MiB. See `docs/MEASUREMENTS.md` for speed, memory and
accuracy, and `docs/SURVEY.md` for the choice.

## Hardware

`Options::default().device("auto".parse()?)` picks the best accelerator that
opens and passes a canary, falling back step by step to the CPU, exactly the
design of `chws` (`docs/accelerators.md`). The default build is CPU only
with the prebuilt static ONNX Runtime; features `webgpu`, `cuda`, `openvino`,
`directml`, `coreml`, `migraphx`, `qnn`, `tensorrt` and `load-dynamic` are those of
`cnnx`, forwarded.

## WebAssembly

`cstt` (listener, segmentation, matching, resampling) builds for
`wasm32-unknown-unknown`. `cstt-local` does not: it links the native ONNX
Runtime. A browser build means running the same ONNX/ORT models through ONNX
Runtime Web and giving `cstt` a `SpeechModel` that calls it; the Moonshine
streaming models are published for exactly that route by their makers, but this
repository has not built or tested it.

## Gates

```
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```

Tests that need a model run when the model is in `models/` (or `CSTT_CACHE`) and
are skipped otherwise.
