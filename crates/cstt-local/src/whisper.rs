// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Whisper Tiny (OpenAI, MIT) in the multilingual int8 ONNX export of
//! `onnx-community/whisper-tiny`, on ONNX Runtime.
//!
//! Whisper cannot stream: the encoder always sees a 30 s window, so the work
//! of an utterance happens at its end. The decoder runs greedily with the
//! key/value cache of the merged decoder graph. The language is forced when
//! the caller names one, otherwise detected among the languages this value
//! was opened for.

use crate::Options;
use crate::cache::{FileSpec, Pack, PackExt};
use crate::logmel::{self, LogMel};
use crate::multi::Parts;
use crate::tensors::{argmax_logprob, err, f32t, get_f32, i64t, take};
use chws::select::{self, Selection};
use chws::tensor::{Data, Tensor};
use chws::{OpenOptions, Platform, Session};
use cstt::{Error, Result, Session as CsttSession, SpeechModel, Token, Transcript};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

const BASE: &str = "https://huggingface.co/onnx-community/whisper-tiny/resolve/ff4177021cc41f7db950912b73ea4fdf7d01d8e7";

static FILES: [FileSpec; 5] = [
    FileSpec {
        name: "encoder.onnx",
        url_path: "onnx/encoder_model_int8.onnx",
        sha256: "03ff3c99ce804f79a42afd6212c9492eb75e55625926de66f8fc192e9567d336",
        size: 10124977,
    },
    FileSpec {
        name: "decoder.onnx",
        url_path: "onnx/decoder_model_merged_int8.onnx",
        sha256: "25e807a962b6349356d0ea5d0dfe530b7e5bf0e2a484aeca0359d03143faddd3",
        size: 30719241,
    },
    FileSpec {
        name: "tokenizer.json",
        url_path: "tokenizer.json",
        sha256: "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
        size: 2480466,
    },
    FileSpec {
        name: "generation_config.json",
        url_path: "generation_config.json",
        sha256: "f5c67e5a4f7102f8cb4d058bc95da276bbc19eeec997267c3bb0f25ef68facd1",
        size: 3772,
    },
    FileSpec {
        name: "config.json",
        url_path: "config.json",
        sha256: "46aeea0a406afbeb563fc8e59ca10609203df4299af6a83f73752fef369efd2d",
        size: 2243,
    },
];

/// Whisper Tiny multilingual, int8: 41.3 MiB with the tokenizer.
pub static PACK: Pack = Pack {
    id: "whisper-tiny-int8-ff417702",
    base_url: BASE,
    files: &FILES,
    licence: "MIT",
};

const SOT: i64 = 50258;
const EOT: i64 = 50257;
const TRANSCRIBE: i64 = 50359;
const NO_TIMESTAMPS: i64 = 50363;
const LAYERS: usize = 4;
const HEADS: usize = 6;
const HEAD_DIM: usize = 64;
const ENC_LEN: usize = 1500;

/// The two files of the model, parts of one session.
const PARTS: &[(&str, &str)] = &[("encoder", "encoder.onnx"), ("decoder", "decoder.onnx")];

pub(crate) struct Inner {
    session: Box<dyn Session>,
    tokenizer: Tokenizer,
    suppress: Vec<usize>,
    lang_ids: Vec<(String, i64)>,
    logmel: LogMel,
}

/// The encoder on `pcm` (any length up to 30 s), through the parts of `s`.
fn encode_with(
    s: &dyn Session,
    logmel: &LogMel,
    pcm: &[f32],
) -> std::result::Result<Tensor, String> {
    let mel = f32t(&[1, logmel::N_MELS, logmel::FRAMES], logmel.compute(pcm))?;
    let mut out = s.run(
        &[("encoder/input_features", &mel)],
        &["encoder/last_hidden_state"],
    )?;
    let hidden = take(&mut out, "encoder/last_hidden_state")?;
    if hidden.shape.get(1) != Some(&ENC_LEN) {
        return Err(format!("encoder returned {:?} frames", hidden.shape.get(1)));
    }
    Ok(hidden)
}

fn bool_t(v: bool) -> std::result::Result<Tensor, String> {
    Tensor::new(vec![1], Data::Bool(vec![v])).map_err(err)
}

/// The names of the decoder's key/value inputs for layer `l`.
fn kv_names(l: usize) -> impl Iterator<Item = (String, &'static str, &'static str)> {
    ["decoder", "encoder"].into_iter().flat_map(move |kind| {
        ["key", "value"]
            .into_iter()
            .map(move |kv| (format!("{l}.{kind}.{kv}"), kind, kv))
    })
}

impl Inner {
    fn new(
        dir: &Path,
        languages: &[String],
        session: Box<dyn Session>,
    ) -> std::result::Result<Inner, String> {
        let genc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("generation_config.json")).map_err(err)?,
        )
        .map_err(err)?;
        let suppress = genc["suppress_tokens"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|x| x as usize))
                    .collect()
            })
            .unwrap_or_default();
        let mut lang_ids = Vec::new();
        for l in languages {
            let id = genc["lang_to_id"][format!("<|{l}|>")]
                .as_i64()
                .ok_or_else(|| format!("whisper has no language {l}"))?;
            lang_ids.push((l.clone(), id));
        }
        Ok(Inner {
            session,
            tokenizer: Tokenizer::from_file(dir.join("tokenizer.json"))
                .map_err(|e| e.to_string())?,
            suppress,
            lang_ids,
            logmel: LogMel::new(),
        })
    }

    fn encode(&self, pcm: &[f32]) -> std::result::Result<Tensor, String> {
        encode_with(self.session.as_ref(), &self.logmel, pcm)
    }

    /// One decoder call. `past` holds the key/value tensors of the calls so
    /// far (empty on the first call, which also returns the encoder's);
    /// returns the logits of the last position and keeps the new decoder
    /// cache in `past`. `enc_kv` is filled by the first call.
    fn call(
        &self,
        ids: &[i64],
        hidden: &Tensor,
        past: &mut HashMap<String, Tensor>,
        enc_kv: &mut HashMap<String, Tensor>,
        first: bool,
    ) -> std::result::Result<Vec<f32>, String> {
        let ids_t = i64t(&[1, ids.len()], ids.to_vec())?;
        let cache_branch = bool_t(!first)?;
        let empty = f32t(&[1, HEADS, 0, HEAD_DIM], Vec::new())?;
        let mut names: Vec<(String, &Tensor)> = vec![
            ("decoder/input_ids".to_string(), &ids_t),
            ("decoder/encoder_hidden_states".to_string(), hidden),
            ("decoder/use_cache_branch".to_string(), &cache_branch),
        ];
        let mut wanted = vec!["decoder/logits".to_string()];
        for l in 0..LAYERS {
            for (n, kind, _) in kv_names(l) {
                let t: &Tensor = if first {
                    &empty
                } else if kind == "decoder" {
                    past.get(&n).ok_or("missing past")?
                } else {
                    enc_kv.get(&n).ok_or("missing encoder cache")?
                };
                names.push((format!("decoder/past_key_values.{n}"), t));
                if kind == "decoder" || first {
                    wanted.push(format!("decoder/present.{n}"));
                }
            }
        }
        let inputs: Vec<(&str, &Tensor)> = names.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        let wanted_refs: Vec<&str> = wanted.iter().map(String::as_str).collect();
        let mut out = self.session.run(&inputs, &wanted_refs)?;
        let logits = {
            let t = crate::tensors::get(&out, "decoder/logits")?;
            let vocab = *t.shape.last().ok_or("logits have no shape")?;
            let n = t.shape.get(1).copied().unwrap_or(1);
            get_f32(&out, "decoder/logits")?[(n - 1) * vocab..n * vocab].to_vec()
        };
        for l in 0..LAYERS {
            for (n, kind, _) in kv_names(l) {
                if kind == "decoder" {
                    past.insert(n.clone(), take(&mut out, &format!("decoder/present.{n}"))?);
                } else if first {
                    enc_kv.insert(n.clone(), take(&mut out, &format!("decoder/present.{n}"))?);
                }
            }
        }
        Ok(logits)
    }

    /// Greedy decode. `language` is the language token to force, or `None`
    /// to detect among the opened languages. Returns the language used and
    /// the tokens with their log probabilities.
    fn decode(
        &self,
        hidden: &Tensor,
        language: Option<&str>,
        max_tokens: usize,
    ) -> std::result::Result<(String, Vec<(i64, f32)>), String> {
        // Pass 1: the start token alone when the language is to be detected,
        // otherwise the whole forced prefix.
        let mut prefix = vec![SOT];
        let mut lang = match language {
            Some(l) => {
                let id = self
                    .lang_ids
                    .iter()
                    .find(|(c, _)| c == l)
                    .ok_or_else(|| format!("language {l} was not opened"))?;
                prefix.extend([id.1, TRANSCRIBE, NO_TIMESTAMPS]);
                id.0.clone()
            }
            None => String::new(),
        };
        let mut past: HashMap<String, Tensor> = HashMap::new();
        let mut enc_kv: HashMap<String, Tensor> = HashMap::new();
        let mut logits = self.call(&prefix, hidden, &mut past, &mut enc_kv, true)?;
        if lang.is_empty() {
            // Language detection: the most likely of the opened languages.
            let best = self
                .lang_ids
                .iter()
                .max_by(|a, b| {
                    logits[a.1 as usize]
                        .partial_cmp(&logits[b.1 as usize])
                        .unwrap()
                })
                .ok_or("no languages")?
                .clone();
            lang = best.0;
            // Feed the rest of the prefix on the cache branch.
            let rest = [best.1, TRANSCRIBE, NO_TIMESTAMPS];
            logits = self.call(&rest, hidden, &mut past, &mut enc_kv, false)?;
        }
        let mut tokens: Vec<(i64, f32)> = Vec::new();
        for step in 0..max_tokens {
            // Suppress control tokens, the listed symbols and, first, a blank.
            let mut masked = logits.clone();
            for (i, v) in masked.iter_mut().enumerate() {
                if i > EOT as usize && i != EOT as usize {
                    *v = f32::NEG_INFINITY;
                }
            }
            for &i in &self.suppress {
                if i < masked.len() {
                    masked[i] = f32::NEG_INFINITY;
                }
            }
            if step == 0 {
                masked[220] = f32::NEG_INFINITY;
                masked[EOT as usize] = f32::NEG_INFINITY;
            }
            let (id, lp) = argmax_logprob(&masked);
            if id as i64 == EOT {
                break;
            }
            tokens.push((id as i64, lp));
            if cut_repetition(&mut tokens) {
                break;
            }
            logits = self.call(&[id as i64], hidden, &mut past, &mut enc_kv, false)?;
        }
        Ok((lang, tokens))
    }
}

/// Greedy decoding of a small Whisper can fall into a loop ("of the lecture of
/// the lecture ..."). When the tail of `tokens` is a block of 1 to 32 tokens
/// repeated three times in a row (four times for a block of up to 3 tokens,
/// which ordinary speech does produce), keep one copy of the block and report
/// that the decode should stop.
fn cut_repetition(tokens: &mut Vec<(i64, f32)>) -> bool {
    let n = tokens.len();
    for k in 1..=32usize {
        let times = if k <= 3 { 4 } else { 3 };
        if n < k * times {
            continue;
        }
        let tail = &tokens[n - k..];
        if (1..times).all(|r| {
            tokens[n - (r + 1) * k..n - r * k]
                .iter()
                .zip(tail)
                .all(|(a, b)| a.0 == b.0)
        }) {
            tokens.truncate(n - (times - 1) * k);
            return true;
        }
    }
    false
}

/// Whisper Tiny, loaded for a set of languages.
pub struct Whisper {
    languages: Vec<String>,
    inner: Arc<Inner>,
    selection: Selection,
}

impl Whisper {
    /// Open from the cache for these languages (ISO 639-1; the model knows
    /// 99, detection chooses among the ones named here).
    pub fn open(cache: &Path, languages: &[&str], opts: &Options) -> Result<Whisper> {
        let dir = PACK.locate(cache)?;
        let languages: Vec<String> = languages.iter().map(|s| s.to_string()).collect();
        let onnx = cnnx::Cnnx::new();
        let parts = Parts {
            inner: &onnx,
            files: PARTS,
        };
        let open = OpenOptions {
            threads: opts.threads,
            profile: None,
        };
        let logmel = LogMel::new();
        let verify = |s: &dyn Session| -> std::result::Result<String, String> {
            let t: Vec<f32> = (0..16000).map(|i| 0.1 * (i as f32 * 0.07).sin()).collect();
            let h = encode_with(s, &logmel, &t)?;
            if h.as_f32().is_none_or(|v| v.iter().any(|x| !x.is_finite())) {
                return Err("non-finite encoder output".into());
            }
            Ok("encoder finite".into())
        };
        let (session, selection) = select::select(
            crate::effective(opts.device),
            Platform::current(),
            &parts,
            &dir.join("encoder.onnx"),
            &open,
            &verify,
        )
        .map_err(|s| Error::Device(s.why()))?;
        let inner = Inner::new(&dir, &languages, session).map_err(Error::Model)?;
        Ok(Whisper {
            languages,
            inner: Arc::new(inner),
            selection,
        })
    }

    pub fn selection(&self) -> &Selection {
        &self.selection
    }
}

struct WhisperSession {
    inner: Arc<Inner>,
    language: Option<String>,
    pcm: Vec<f32>,
}

impl CsttSession for WhisperSession {
    fn accept(&mut self, pcm: &[f32]) -> Result<()> {
        self.pcm.extend_from_slice(pcm);
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<Transcript> {
        if self.pcm.is_empty() {
            return Ok(Transcript::default());
        }
        let secs = (self.pcm.len() as f32 / 16000.0).min(30.0);
        let max_tokens = ((secs * 8.0).ceil() as usize).clamp(8, 224);
        let m = &self.inner;
        let run = || -> std::result::Result<Transcript, String> {
            let hidden = m.encode(&self.pcm)?;
            let (lang, toks) = m.decode(&hidden, self.language.as_deref(), max_tokens)?;
            let ids: Vec<u32> = toks.iter().map(|t| t.0 as u32).collect();
            let text = m.tokenizer.decode(&ids, true).map_err(|e| e.to_string())?;
            let tokens = toks
                .iter()
                .map(|&(id, lp)| Token {
                    text: m.tokenizer.decode(&[id as u32], true).unwrap_or_default(),
                    logprob: lp,
                })
                .collect();
            Ok(Transcript {
                text: text.trim().to_string(),
                language: Some(lang),
                tokens,
            })
        };
        run().map_err(Error::Model)
    }
}

impl SpeechModel for Whisper {
    fn id(&self) -> &str {
        "whisper-tiny"
    }
    fn languages(&self) -> &[String] {
        &self.languages
    }
    fn session(&self, language: Option<&str>) -> Result<Box<dyn CsttSession>> {
        if let Some(l) = language
            && !self.languages.iter().any(|x| x == l)
        {
            return Err(Error::Model(format!(
                "whisper was opened for {:?}, not {l}",
                self.languages
            )));
        }
        Ok(Box::new(WhisperSession {
            inner: self.inner.clone(),
            language: language.map(str::to_string),
            pcm: Vec::new(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(ids: &[i64]) -> Vec<(i64, f32)> {
        ids.iter().map(|&i| (i, -0.1)).collect()
    }

    #[test]
    fn a_loop_is_cut_to_one_copy() {
        let mut t = toks(&[5, 6, 7, 1, 2, 1, 2, 1, 2, 1, 2]);
        assert!(cut_repetition(&mut t));
        assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), [5, 6, 7, 1, 2]);
        let mut t = toks(&[9, 9, 9, 9]);
        assert!(cut_repetition(&mut t));
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn a_long_block_repeated_three_times_is_a_loop() {
        let block: Vec<i64> = (100..114).collect();
        let mut ids = vec![1, 2];
        for _ in 0..3 {
            ids.extend(&block);
        }
        let mut t = toks(&ids);
        assert!(cut_repetition(&mut t));
        assert_eq!(t.len(), 2 + 14);
    }

    #[test]
    fn ordinary_text_is_left_alone() {
        let mut t = toks(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        assert!(
            !cut_repetition(&mut t),
            "three repeats of three tokens are fine"
        );
        let mut t = toks(&[1, 2, 3, 4, 5, 6, 7]);
        assert!(!cut_repetition(&mut t));
        assert_eq!(t.len(), 7);
    }
}
