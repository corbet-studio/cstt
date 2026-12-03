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

## What is shared with cmbd, and what would be extracted

| File in `cstt-local` | Relation to `cmbd-local` |
| --- | --- |
| `device.rs` (`Accelerator`, `DeviceRequest`, `plan`, platform ordering) | byte-identical copy except one comment line |
| `probe.rs` (cheap look at device nodes) | byte-identical copy |
| `select.rs` (walk the plan, open, verify, fall back, `Selection`) | copy made **generic over what is opened** (`Backend<R>`, `verify: &dyn Fn(&R)`), so it serves a pair of sessions as well as a runner; the tests were adapted |
| `ort_env.rs` (provider table, `runtime_has`, session builder) | the provider table lines are a copy; the session builder is cstt's |

cmbd was not changed. To share the code, three files would move into a common
crate (say `corbet-accel`, no dependency on `ort` for `device`/`probe`/`select`,
the `ort` provider table behind a feature): `device.rs`, `probe.rs` and the
generic `select.rs`; `cmbd-local` would then implement `Backend<Box<dyn Runner>>`
and keep only its runner and canary. The change in cmbd is mechanical (the
`Runner` trait moves out of `select.rs`), which is why it was left to its owner.

## What the canary is here

A fixed pseudo-random input goes through the Moonshine encoder and the
cross-attention projection; 16 numbers of the result are compared with the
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
that reason `cstt_local::AUTO_USES_ACCELERATORS` is `false`: `auto` is the CPU
for these models, and `gpu`/`npu`/a named accelerator are honoured.
Paths that never ran on real hardware in this work: CUDA, OpenVINO (NPU and
GPU), DirectML, Core ML, QNN, MIGraphX. They are compiled by features and
selected by the same table as in cmbd, where the same caveat applies.
