// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The test sets: where the clips are and what they say.

use std::path::PathBuf;

pub struct Clip {
    pub id: String,
    pub path: PathBuf,
    /// ISO 639-1 code, when the set knows it.
    pub lang: Option<String>,
    pub reference: String,
}

/// FLEURS test split (Google, CC BY 4.0): `fleurs-en` or `fleurs-de`, clips of
/// at most 30 s. At most
/// `n` clips, spread evenly through the split (deterministic).
pub fn fleurs(set: &str, n: usize) -> Vec<Clip> {
    let lang = set.strip_prefix("fleurs-").unwrap_or("en");
    let dir = PathBuf::from("data/fleurs").join(lang);
    let tsv = std::fs::read_to_string(dir.join("test.tsv")).expect("run tools/fetch-data.sh");
    let mut all = Vec::new();
    for line in tsv.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            continue;
        }
        let path = dir.join("wav/test").join(f[1]);
        // Whisper takes 30 s at most; every model is scored on the same clips.
        let samples: usize = f.get(5).and_then(|v| v.parse().ok()).unwrap_or(0);
        if path.exists() && samples <= 30 * 16000 {
            all.push(Clip {
                id: f[1].trim_end_matches(".wav").to_string(),
                path,
                lang: Some(lang.to_string()),
                reference: f[3].to_string(),
            });
        }
    }
    if n >= all.len() {
        return all;
    }
    let step = all.len() as f64 / n as f64;
    (0..n)
        .map(|i| (i as f64 * step) as usize)
        .map(|i| all.swap_remove_clone(i))
        .collect()
}

trait Pick {
    fn swap_remove_clone(&self, i: usize) -> Clip;
}

impl Pick for Vec<Clip> {
    fn swap_remove_clone(&self, i: usize) -> Clip {
        let c = &self[i];
        Clip {
            id: c.id.clone(),
            path: c.path.clone(),
            lang: c.lang.clone(),
            reference: c.reference.clone(),
        }
    }
}
