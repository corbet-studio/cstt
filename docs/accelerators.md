# Accelerators: choosing the hardware for cstt

The design is the one of `cmbd-local` (`cmbd/docs/accelerators.md`), reused
unchanged: ONNX Runtime is the engine on every device; what changes is the
execution provider, chosen at run time.

```rust
use cstt_local::{Models, Options};
let opts = Options::default().device("auto".parse()?);   // "auto" | "gpu" | "npu" | "cpu" | "webgpu" | ...
let models = Models::new("/var/cache/cstt").languages(&["en", "de"]);
let speech = models.speech_models(&opts)?;               // each model records what was chosen
```

`Moonshine::selection()` and `Whisper::selection()` return the record
(`why()` prints one line per accelerator tried and the verdict).

## Where the selection code lives

Device selection, the probe, the model store and the ONNX back end are the
common layer `chws` and `cnnx` (https://git.corbet.ch/corbet-ai/chws.git, pinned
by revision in the workspace `Cargo.toml`), shared with `cmbd` and `ctts`.
`cstt-local` keeps only what is its own: the model drivers (`moonshine.rs`,
`whisper.rs`, `silero.rs`), the DSP (`logmel.rs`) and the canary. A model of
several files is selected with `chws::select_set`, so one canary covers the whole
chain and all files end up on one accelerator. `auto` is `AutoPolicy::CpuOnly`
for these models (`cstt_local::AUTO_POLICY`, with the measurement in
MEASUREMENTS.md). The public paths `cstt_local::{device, probe, select}` are
re-exports of chws. What was asked of chws on the way is in `CHWS-GAPS.md`.

## What the canary is here

A fixed pseudo-random input goes through the Moonshine encoder, the adapter and the
cross-attention projection (and the frontend's weights model is run); 16 numbers of the result are compared with the
numbers the CPU gave (recorded in `moonshine.rs`, checked by a test when the
model is present), accepted at cosine 0.98. An accelerator whose answer differs
is refused and the next one is tried. Whisper's canary checks that the encoder
output is finite (no recorded reference yet).

## Defaults and features

Default build: CPU, prebuilt static ONNX Runtime, nothing else needed at run
time. Silero VAD always runs on the CPU (a 32 ms frame is a fraction of a
millisecond; a GPU round trip would cost more).

## Verified here

See MEASUREMENTS.md, section "Accelerators", for what ran on this machine:
the RX 6800 through WebGPU, where Moonshine fails to open (and `auto` fell back
to the CPU) and Whisper Tiny runs three times slower than on 4 CPU threads. For
that reason `cstt_local::AUTO_POLICY` is `CpuOnly`: `auto` is the CPU
for these models, and `gpu`/`npu`/a named accelerator are honoured.
Paths that never ran on real hardware in this work: CUDA, OpenVINO (NPU and
GPU), DirectML, Core ML, QNN, MIGraphX. They are compiled by features and
selected by the same table as in cmbd, where the same caveat applies.
