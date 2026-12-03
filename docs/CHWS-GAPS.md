# What cstt needed from chws and cnnx and did not find

Found while porting `cstt-local` onto `chws` and `cnnx` at revision `8a4a2a0`.
chws and cnnx were not changed; each gap below is worked around in cstt and
says what, why, and a proposed signature.

## 1. A model of several files, selected once, checked as a chain

**What.** `select(request, platform, backend, model, opts, verify)` opens one
file. Moonshine is six ONNX files (frontend, frontend weights, encoder, adapter,
cross-attention projection, decoder) and Whisper two; all must run on the same
accelerator and the canary must run through the chain (encoder, adapter,
projection), not through one file. `DESIGN.md` suggests "select on the first,
then `backend.open(file, chosen, opts)` for the rest"; that leaves the canary
seeing only the first file's session, and a later file that fails on the chosen
accelerator (the frontend weights model does on WebGPU) is an error after the
choice instead of a fallback.

**Why it matters.** The failure mode is "a GPU gives other numbers or fails on
the second file" and chws's promise is that this is refused and the next device
tried.

**Workaround.** `cstt-local/src/multi.rs` (about 120 lines with its test): a
`Backend` wrapper whose `open` opens every file on the accelerator being tried
and returns one `Session` whose tensor names carry the part (`encoder/features`).
`select` and the canary then see the whole model.

**Proposal.** Either of

```rust
/// Several files opened on one accelerator; the verifier sees all of them.
pub struct ModelSet { /* named sessions */ }
impl ModelSet { pub fn get(&self, part: &str) -> Option<&dyn Session>; }
pub fn select_set(request, platform, backend: &dyn Backend,
                  files: &[(&str, &Path)], opts: &OpenOptions,
                  verify: &dyn Fn(&ModelSet) -> Result<String, String>)
    -> Result<(ModelSet, Selection), Selection>;
```

or, smaller, hand the verifier the accelerator being tried
(`verify: &dyn Fn(&dyn Session, Accelerator) -> ...`), so a library can open the
other files itself inside the verifier (they would then be opened twice).

## 2. Tensors are copied in and out on every run

**What.** `Session::run(&[(&str, &Tensor)], &[&str])` takes borrowed tensors, and
`cnnx::to_ort` clones each buffer into an ONNX Runtime value; outputs are copied
out again. A decoder loop passes its key/value cache through on every step.

**Measured here** (Ryzen 9 5950X, 4 threads, shared machine, 50 FLEURS English
clips, time per second of audio, before the port against after it, two runs
each): Moonshine Tiny Streaming 0.0162 and 0.0272 before, 0.0142 and 0.0143 after;
Whisper Tiny 0.0448 and 0.0456 before, 0.0429 and 0.0468 after. **No difference
that stands out of the run-to-run spread on the CPU**, for caches of a few
hundred KB per step. On WebGPU (Whisper, which `auto` does not choose) the
spread of the shared GPU is larger than any difference: 0.097 to 0.242 before,
0.139 to 0.416 after (the 0.416 is a run of 8 clips that includes the shader
start-up). So the cost is **not visible at the size of these models**; it would
be for a decoder with a cache of tens of MB per step.

**Proposal** (not needed for cstt today):

```rust
fn run_owned(&self, inputs: Vec<(String, Tensor)>, outputs: &[&str])
    -> Result<Vec<(String, Tensor)>, String>;   // moves the buffers, no clone
```

and, for caches, the opaque-state variant `DESIGN.md` already names.

## 3. `auto` has no hint that acceleration does not pay

**What.** `plan(Auto, platform)` always lists the GPUs before the CPU. For a model
that is one second of audio per call, measured on the RX 6800 through WebGPU:
Whisper Tiny 2 to 5 times slower than 4 CPU threads, Moonshine does not open
(a `Mul` node of its frontend fails in the provider). A device that works and is
slower is chosen by `auto` because the canary checks correctness, not speed.

**Workaround.** `cstt_local::AUTO_USES_ACCELERATORS = false`: `auto` is planned
as `DeviceRequest::Only(Cpu)`; `gpu`, `npu` and a named accelerator are honoured.
The selection record then reads "request cpu" for an `auto` request.

**Proposal.**

```rust
pub enum AutoPolicy { Accelerators, CpuOnly }
pub fn plan_with(request: DeviceRequest, platform: Platform, auto: AutoPolicy) -> Vec<Accelerator>;
// and select(..) taking the policy, so the record still says "request auto"
```

## 4. The canary of a chain does not fit `Case`

`conformance::Case` is one run of one session with recorded outputs. The cstt
canary is three runs in sequence over several files, compared with 16 recorded
numbers. It is written as the `verify` closure (`canary.rs`); only Silero VAD,
a single file, uses the chws suite (`tests/with_models.rs`). Covered by gap 1: a
`ModelSet` verifier could take `Case`s with part names.

## 5. Small things

* `Selection::why()` now begins each verdict with the back end
  (`cnnx (onnx), request cpu: running on cpu`); cstt's own line was
  `request cpu: running on cpu`. Not a gap, a difference.
* `Pack::locate`, `is_cached`, `fetch`, `verify` live on `Store`, not on `Pack`;
  cstt keeps its old calls as an extension trait (`cstt_local::cache::PackExt`),
  nothing missing.
* `chws::Tensor` scalars (`Tensor::i64(vec![], ..)`), zero-length dimensions and
  `bool` inputs all worked through cnnx unchanged.
