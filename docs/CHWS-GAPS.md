# What cstt asked of chws, and what is still open

The first port (chws and cnnx at `8a4a2a0`) found four gaps and worked around
them locally. chws `f0cfdbd` closed them and cstt now uses the new items:

| Gap | Was | Now |
| --- | --- | --- |
| A model of several files selected once, canary over the chain | `multi.rs`, a `Backend` wrapper presenting the files as one prefixed session | `chws::select_set` with a `ModelSet`; the verifier runs over the whole set and learns the accelerator; a part that fails to open or a chain that gives wrong numbers refuses the accelerator for the set |
| `auto` has no hint that acceleration does not pay | `AUTO_USES_ACCELERATORS`, `auto` planned as `Only(Cpu)` | `cstt_local::AUTO_POLICY = AutoPolicy::CpuOnly` passed as `SelectOptions`; the record says `request auto (policy: cpu only)` |
| Pack calls on a cache directory | extension trait over `Store::at(cache)` | `Pack::{dir_in, is_cached_in, locate_in, verify_in, fetch_in}`; `cstt_local::cache::PackExt` stays as a thin compatibility shim returning cstt's error type |
| Copying tensors on every `run` | not visible at these sizes (measured) | `run_owned` exists; not adopted, see below |

## Still open

* **`run_owned` is not used.** The decoder loops reuse the cross-attention
  tensors on every step, so moving them would mean cloning them first; the copy
  was not measurable at these model sizes (CPU, 50-clip sample, before and after
  the first port), so the loops keep `run`.
* **The chain canary is a closure, not a `Spec`.** It compares 16 numbers derived
  from three runs over three files with a recording from the CPU
  (`canary.rs`); chws's `Spec`/`Expect` describe one session run. Only Silero
  VAD (one file) uses the chws conformance suite (`tests/with_models.rs`). It
  works as it is and no extension is asked for.
