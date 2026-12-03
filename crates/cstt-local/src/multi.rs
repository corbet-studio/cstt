// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! A model of several files as one chws session.
//!
//! Moonshine is six ONNX files and Whisper two, and all of a model's files
//! must run on the same accelerator, checked by one canary over the whole
//! chain. chws selects on one file (`select(.., model, .., verify)`) and the
//! canary only sees that file's session; this module closes the gap locally:
//! [`Parts`] is a [`Backend`] that opens every file of the model on the
//! accelerator being tried and hands back one [`Session`] whose input and
//! output names carry the part they belong to (`encoder/features`). The
//! canary can then run the chain through it, and so can the driver. See
//! `docs/CHWS-GAPS.md` for the proposal that would make this unnecessary.

use chws::tensor::{Tensor, TensorInfo};
use chws::{Accelerator, Backend, Format, OpenOptions, Platform, Presence, Session};
use std::path::Path;

/// The files of one model: `(part name, file name)`, all in the directory of
/// the file given to `open`.
#[derive(Clone, Copy)]
pub(crate) struct Parts<'a> {
    pub inner: &'a dyn Backend,
    pub files: &'static [(&'static str, &'static str)],
}

impl Backend for Parts<'_> {
    fn id(&self) -> &'static str {
        self.inner.id()
    }

    fn format(&self) -> Format {
        self.inner.format()
    }

    fn accelerators(&self) -> &'static [Accelerator] {
        self.inner.accelerators()
    }

    fn available(&self, a: Accelerator) -> Result<(), String> {
        self.inner.available(a)
    }

    fn presence(&self, a: Accelerator, platform: Platform) -> Presence {
        self.inner.presence(a, platform)
    }

    fn open(
        &self,
        model: &Path,
        a: Accelerator,
        opts: &OpenOptions,
    ) -> Result<Box<dyn Session>, String> {
        let dir = model.parent().unwrap_or(Path::new("."));
        let mut parts = Vec::new();
        for (part, file) in self.files {
            parts.push((part.to_string(), self.inner.open(&dir.join(file), a, opts)?));
        }
        Ok(Box::new(Multi { parts }))
    }
}

/// Several sessions behind one, names prefixed with `part/`.
struct Multi {
    parts: Vec<(String, Box<dyn Session>)>,
}

fn prefixed(part: &str, mut i: TensorInfo) -> TensorInfo {
    i.name = format!("{part}/{}", i.name);
    i
}

impl Session for Multi {
    fn inputs(&self) -> Vec<TensorInfo> {
        self.parts
            .iter()
            .flat_map(|(p, s)| s.inputs().into_iter().map(|i| prefixed(p, i)))
            .collect()
    }

    fn outputs(&self) -> Vec<TensorInfo> {
        self.parts
            .iter()
            .flat_map(|(p, s)| s.outputs().into_iter().map(|i| prefixed(p, i)))
            .collect()
    }

    /// One run is one part's run: every input and every wanted output must
    /// name the same part.
    fn run(
        &self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String> {
        let split = |n: &str| -> Result<(String, String), String> {
            n.split_once('/')
                .map(|(p, r)| (p.to_string(), r.to_string()))
                .ok_or_else(|| format!("{n:?} names no part (want part/name)"))
        };
        let mut part: Option<String> = None;
        let mut ins = Vec::new();
        for (n, t) in inputs {
            let (p, r) = split(n)?;
            if part.get_or_insert_with(|| p.clone()) != &p {
                return Err(format!(
                    "inputs of two parts in one run ({p:?} and {part:?})"
                ));
            }
            ins.push((r, *t));
        }
        let mut outs = Vec::new();
        for n in outputs {
            let (p, r) = split(n)?;
            if part.get_or_insert_with(|| p.clone()) != &p {
                return Err(format!("output {n:?} is of another part than the inputs"));
            }
            outs.push(r);
        }
        let part = part.ok_or("a run names no part")?;
        let session = self
            .parts
            .iter()
            .find(|(p, _)| *p == part)
            .map(|(_, s)| s)
            .ok_or_else(|| format!("no part {part:?}"))?;
        let ins: Vec<(&str, &Tensor)> = ins.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        let outs: Vec<&str> = outs.iter().map(String::as_str).collect();
        let result = session.run(&ins, &outs)?;
        Ok(result
            .into_iter()
            .map(|(n, t)| (format!("{part}/{n}"), t))
            .collect())
    }

    fn end_profile(&self) -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chws::select::fake::{Behaviour, FakeBackend};

    #[test]
    fn a_run_goes_to_the_part_it_names() {
        // The fake back end answers every run with y = [value].
        let fake =
            FakeBackend::new(&[(Accelerator::Cpu, Presence::Present, Behaviour::Works(3.0))]);
        let parts = Parts {
            inner: &fake,
            files: &[("one", "a.bin"), ("two", "b.bin")],
        };
        let s = parts
            .open(
                Path::new("dir/a.bin"),
                Accelerator::Cpu,
                &OpenOptions::default(),
            )
            .unwrap();
        let x = Tensor::f32(vec![1], vec![1.0]).unwrap();
        let out = s.run(&[("two/x", &x)], &["two/y"]).unwrap();
        assert_eq!(out[0].0, "two/y");
        assert_eq!(out[0].1.as_f32().unwrap(), &[3.0]);
        assert!(s.run(&[("x", &x)], &[]).is_err(), "no part named");
        assert!(s.run(&[("three/x", &x)], &[]).is_err(), "unknown part");
        assert!(
            s.run(&[("one/x", &x), ("two/x", &x)], &[]).is_err(),
            "two parts"
        );
        assert!(s.run(&[], &[]).is_err());
    }
}
