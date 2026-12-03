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
use crate::cache::{FileSpec, Pack};
use crate::device::{Accelerator, Platform};
use crate::logmel::{self, LogMel};
use crate::ort_env::{self, Loader};
use crate::select::{self, Backend, Presence, Selection};
use crate::tensors::{argmax_logprob, err, f32t, i64t};
use cstt::{Error, Result, Session as CsttSession, SpeechModel, Token, Transcript};
use ort::session::Session;
use ort::value::{DynValue, Tensor};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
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

pub(crate) struct Inner {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    tokenizer: Tokenizer,
    suppress: Vec<usize>,
    lang_ids: Vec<(String, i64)>,
    logmel: LogMel,
}

fn lock<T>(m: &Mutex<T>) -> std::result::Result<std::sync::MutexGuard<'_, T>, String> {
    m.lock().map_err(|_| "session lock poisoned".to_string())
}

impl Inner {
    fn open(
        dir: &Path,
        loader: Loader,
        languages: &[String],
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
            encoder: Mutex::new(loader.load(&dir.join("encoder.onnx"))?),
            decoder: Mutex::new(loader.load(&dir.join("decoder.onnx"))?),
            tokenizer: Tokenizer::from_file(dir.join("tokenizer.json"))
                .map_err(|e| e.to_string())?,
            suppress,
            lang_ids,
            logmel: LogMel::new(),
        })
    }

    fn encode(&self, pcm: &[f32]) -> std::result::Result<Vec<f32>, String> {
        let mel = self.logmel.compute(pcm);
        let mut s = lock(&self.encoder)?;
        let out = s
            .run(ort::inputs!["input_features" => f32t(&[1, logmel::N_MELS, logmel::FRAMES], mel)?])
            .map_err(err)?;
        let (shape, d) = out["last_hidden_state"]
            .try_extract_tensor::<f32>()
            .map_err(err)?;
        if shape[1] as usize != ENC_LEN {
            return Err(format!("encoder returned {} frames", shape[1]));
        }
        Ok(d.to_vec())
    }

    /// Greedy decode. `language` is the language token to force, or `None`
    /// to detect among the opened languages. Returns the language used and
    /// the tokens with their log probabilities.
    fn decode(
        &self,
        hidden: &[f32],
        language: Option<&str>,
        max_tokens: usize,
    ) -> std::result::Result<(String, Vec<(i64, f32)>), String> {
        let mut s = lock(&self.decoder)?;
        let hidden_shape = [1usize, ENC_LEN, 384];
        let empty = |dim: usize| -> std::result::Result<DynValue, String> {
            Ok(f32t(&[1, HEADS, dim, HEAD_DIM], Vec::new())?.into_dyn())
        };
        // Pass 1: the start token alone when the language is to be detected,
        // otherwise the whole forced prefix.
        let mut prefix = vec![SOT];
        let lang = match language {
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
        let mut inputs: Vec<(std::borrow::Cow<str>, ort::session::SessionInputValue)> = ort::inputs![
            "input_ids" => i64t(&[1, prefix.len()], prefix.clone())?,
            "encoder_hidden_states" => f32t(&hidden_shape, hidden.to_vec())?,
            "use_cache_branch" => Tensor::from_array(([1usize], vec![false])).map_err(err)?,
        ];
        for l in 0..LAYERS {
            for kind in ["decoder", "encoder"] {
                for kv in ["key", "value"] {
                    inputs.push((
                        format!("past_key_values.{l}.{kind}.{kv}").into(),
                        empty(0)?.into(),
                    ));
                }
            }
        }
        let mut out = s.run(inputs).map_err(err)?;
        let vocab = out["logits"].try_extract_tensor::<f32>().map_err(err)?.0[2] as usize;
        let take_last =
            |out: &ort::session::SessionOutputs| -> std::result::Result<Vec<f32>, String> {
                let (shape, d) = out["logits"].try_extract_tensor::<f32>().map_err(err)?;
                let n = shape[1] as usize;
                Ok(d[(n - 1) * vocab..n * vocab].to_vec())
            };
        let mut logits = take_last(&out)?;
        let mut lang = lang;
        let mut past: HashMap<String, DynValue> = HashMap::new();
        let mut enc_kv: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let harvest = |out: &mut ort::session::SessionOutputs,
                       past: &mut HashMap<String, DynValue>,
                       enc_kv: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                       first: bool|
         -> std::result::Result<(), String> {
            for l in 0..LAYERS {
                for kv in ["key", "value"] {
                    let d = format!("{l}.decoder.{kv}");
                    past.insert(
                        d.clone(),
                        out.remove(format!("present.{d}"))
                            .ok_or("missing present")?,
                    );
                    if first {
                        let name = format!("present.{l}.encoder.{kv}");
                        let (shape, data) = out[name.as_str()]
                            .try_extract_tensor::<f32>()
                            .map_err(err)?;
                        enc_kv.insert(
                            format!("{l}.encoder.{kv}"),
                            (shape.iter().map(|&x| x as usize).collect(), data.to_vec()),
                        );
                    }
                }
            }
            Ok(())
        };
        harvest(&mut out, &mut past, &mut enc_kv, true)?;
        drop(out);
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
            let mut o = self.step(&mut s, &rest, hidden, &mut past, &enc_kv)?;
            logits = take_last(&o)?;
            harvest(&mut o, &mut past, &mut enc_kv, false)?;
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
            let mut o = self.step(&mut s, &[id as i64], hidden, &mut past, &enc_kv)?;
            logits = take_last(&o)?;
            harvest(&mut o, &mut past, &mut enc_kv, false)?;
        }
        Ok((lang, tokens))
    }

    fn step<'s>(
        &self,
        s: &'s mut Session,
        ids: &[i64],
        hidden: &[f32],
        past: &mut HashMap<String, DynValue>,
        enc_kv: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> std::result::Result<ort::session::SessionOutputs<'s>, String> {
        let mut inputs: Vec<(std::borrow::Cow<str>, ort::session::SessionInputValue)> = ort::inputs![
            "input_ids" => i64t(&[1, ids.len()], ids.to_vec())?,
            "encoder_hidden_states" => f32t(&[1, ENC_LEN, 384], hidden.to_vec())?,
            "use_cache_branch" => Tensor::from_array(([1usize], vec![true])).map_err(err)?,
        ];
        for l in 0..LAYERS {
            for kv in ["key", "value"] {
                let d = format!("{l}.decoder.{kv}");
                let v = past.remove(&d).ok_or("missing past")?;
                inputs.push((format!("past_key_values.{d}").into(), v.into()));
                let e = format!("{l}.encoder.{kv}");
                let (shape, data) = &enc_kv[&e];
                inputs.push((
                    format!("past_key_values.{e}").into(),
                    Tensor::from_array((shape.clone(), data.clone()))
                        .map_err(err)?
                        .into(),
                ));
            }
        }
        s.run(inputs).map_err(err)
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

struct OrtBackend<'a> {
    dir: &'a Path,
    threads: usize,
    platform: Platform,
    languages: &'a [String],
}

impl Backend<Inner> for OrtBackend<'_> {
    fn compiled(&self, a: Accelerator) -> bool {
        ort_env::compiled(a)
    }
    fn presence(&self, a: Accelerator) -> Presence {
        crate::probe::presence(a, self.platform)
    }
    fn open(&self, a: Accelerator) -> std::result::Result<Inner, String> {
        Inner::open(
            self.dir,
            Loader {
                accelerator: a,
                threads: self.threads,
            },
            self.languages,
        )
    }
}

impl Whisper {
    /// Open from the cache for these languages (ISO 639-1; the model knows
    /// 99, detection chooses among the ones named here).
    pub fn open(cache: &Path, languages: &[&str], opts: &Options) -> Result<Whisper> {
        let dir = PACK.locate(cache)?;
        let languages: Vec<String> = languages.iter().map(|s| s.to_string()).collect();
        let backend = OrtBackend {
            dir: &dir,
            threads: opts.threads,
            platform: Platform::current(),
            languages: &languages,
        };
        let verify = |m: &Inner| -> std::result::Result<String, String> {
            let t: Vec<f32> = (0..16000).map(|i| 0.1 * (i as f32 * 0.07).sin()).collect();
            let h = m.encode(&t)?;
            if h.iter().any(|v| !v.is_finite()) {
                return Err("non-finite encoder output".into());
            }
            Ok("encoder finite".into())
        };
        let (inner, selection) = select::select(
            crate::effective(opts.device),
            backend.platform,
            &backend,
            &verify,
        )
        .map_err(|s| Error::Device(s.why()))?;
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
