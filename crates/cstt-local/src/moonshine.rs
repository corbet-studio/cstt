// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Moonshine Tiny Streaming (Moonshine AI, MIT) on ONNX Runtime.
//!
//! The model is six sessions: a streaming `frontend` (raw audio to features,
//! with its convolution state carried between chunks), an `encoder`, an
//! `adapter`, `cross_kv` (the decoder's attention keys and values for the
//! encoded audio) and a `decoder_kv` that takes one token at a time with its
//! self-attention cache. Audio is fed through the frontend as it arrives, so
//! the work left at the end of an utterance is the encoder, the adapter, the
//! cross-attention projection and the greedy decode. The input/output
//! contract was read off the model files (the layout of
//! `quantized_26_11_07`) and the reference C++ in the Moonshine repository.

use crate::Options;
use crate::cache::{FileSpec, Pack, PackExt};
use crate::multi::Parts;
use crate::tensors::{argmax_logprob, err, f32t, get_f32, get_i64, i64t, take};
use chws::select::{self, Selection};
use chws::tensor::Tensor;
use chws::{OpenOptions, Platform, Session};
use cstt::{Error, Result, Session as CsttSession, SpeechModel, Token, Transcript};
use std::path::Path;
use std::sync::Arc;

const BASE: &str = "https://huggingface.co/moonshine-ai/moonshine-voice-assets/resolve/e318117203f245fda2ca0142db6b8c057d86671c/model";

macro_rules! file {
    ($dir:literal, $name:literal, $sha:literal, $size:literal) => {
        FileSpec {
            name: $name,
            url_path: concat!($dir, "/quantized_26_11_07/", $name),
            sha256: $sha,
            size: $size,
        }
    };
}

static EN_FILES: [FileSpec; 8] = [
    file!(
        "tiny-streaming-en",
        "adapter.ort",
        "c5f9f7cc98c27a965d8e200816f7e5c07b892712bb30cf07444bbde4ffd38199",
        1319616
    ),
    file!(
        "tiny-streaming-en",
        "cross_kv.ort",
        "5f68900da4ea20f40fbe67bbec36399f0d47faedbd7198b29abd9dc5f472ef9f",
        1287504
    ),
    file!(
        "tiny-streaming-en",
        "decoder_kv.ort",
        "6564f2c9a19de44195a53e336e07d05108f14babab57105d623bb68b79572d75",
        32748720
    ),
    file!(
        "tiny-streaming-en",
        "encoder.ort",
        "1d54417bdab3942b3faf953efaa9119443b95d9805129501541bc4c0580f3bca",
        7674856
    ),
    file!(
        "tiny-streaming-en",
        "frontend.model.ort",
        "5662679f0e5758646d8eade3bc4b5d9ebda875feb6e696c0cc5f1a08fea2219e",
        23392
    ),
    file!(
        "tiny-streaming-en",
        "frontend.weights.ort",
        "55c91d7efab9f7506d7d753131cba72145ff016be3447319fe414a31e13f25b4",
        2093416
    ),
    file!(
        "tiny-streaming-en",
        "streaming_config.json",
        "74fe5ddebd63b17caf59e8a3b18c17547ff7bce1642050edbb1c3962674f8950",
        509
    ),
    file!(
        "tiny-streaming-en",
        "tokenizer.bin",
        "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d",
        249974
    ),
];

static DE_FILES: [FileSpec; 8] = [
    file!(
        "tiny-streaming-de",
        "adapter.ort",
        "23b91142a35cfbc533a7f03ad8387d0b6d32856b465c6fe7a14ede44a254a345",
        1318472
    ),
    file!(
        "tiny-streaming-de",
        "cross_kv.ort",
        "25e6d9d4f16569c2ede7e23a381fe7c60cc4b0f141adc88580557d4530634f17",
        1288120
    ),
    file!(
        "tiny-streaming-de",
        "decoder_kv.ort",
        "768b1464074fc4fb7327e8b863fc13dcd12cb7bbe8d8e9428fa7292f7fd9ca6e",
        19717336
    ),
    file!(
        "tiny-streaming-de",
        "encoder.ort",
        "8e3b10d69f53e37eded238ceee7c8eaecd83e1c3741133cba7497c2413ea3eb9",
        7674856
    ),
    file!(
        "tiny-streaming-de",
        "frontend.model.ort",
        "4445bb4c2f41b0dd993999e06dc9367a0dde0d42a2e777116e7d93be102dc43d",
        23176
    ),
    file!(
        "tiny-streaming-de",
        "frontend.weights.ort",
        "233fda61d583403bbf13ea71b6ba2335fdf57eac71be85a97dcbb90a6c2f4186",
        2093280
    ),
    file!(
        "tiny-streaming-de",
        "streaming_config.json",
        "d31afd7c2dd5ee9ae3fa232312c5b42cb3e4fe1c6e9c53d885f2bea63023790a",
        509
    ),
    file!(
        "tiny-streaming-de",
        "tokenizer.bin",
        "5725ad3771a1339802f8cebeda0fa8f7723f5282b1ee726c2544774d7399b9a7",
        103319
    ),
];

/// Moonshine Tiny Streaming, English: 43.3 MiB.
pub static PACK_EN: Pack = Pack {
    id: "moonshine-tiny-streaming-en-26_11_07",
    base_url: BASE,
    files: &EN_FILES,
    licence: "MIT",
};

/// Moonshine Tiny Streaming, German: 30.7 MiB.
pub static PACK_DE: Pack = Pack {
    id: "moonshine-tiny-streaming-de-26_11_07",
    base_url: BASE,
    files: &DE_FILES,
    licence: "MIT",
};

/// The pack for a language code, if there is one.
pub fn pack(language: &str) -> Option<&'static Pack> {
    match language {
        "en" => Some(&PACK_EN),
        "de" => Some(&PACK_DE),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Config {
    pub(crate) encoder_dim: usize,
    depth: usize,
    nheads: usize,
    pub(crate) head_dim: usize,
    pub(crate) vocab_size: usize,
    bos_id: i64,
    eos_id: i64,
    d_model_frontend: usize,
    c1: usize,
}

impl Config {
    fn parse(json: &str) -> std::result::Result<Config, String> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(err)?;
        let get = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_i64())
                .ok_or_else(|| format!("streaming_config.json: no {k}"))
        };
        Ok(Config {
            encoder_dim: get("encoder_dim")? as usize,
            depth: get("depth")? as usize,
            nheads: get("nheads")? as usize,
            head_dim: get("head_dim")? as usize,
            vocab_size: get("vocab_size")? as usize,
            bos_id: get("bos_id")?,
            eos_id: get("eos_id")?,
            d_model_frontend: get("d_model_frontend")? as usize,
            c1: get("c1")? as usize,
        })
    }
}

/// The vocabulary: one byte string per token id (`tokenizer.bin`).
struct Vocab {
    tokens: Vec<Vec<u8>>,
    /// Spelling to the lowest id that has it (the merge rank), not counting
    /// the block of single-byte fallback entries at the start.
    ids: std::collections::HashMap<Vec<u8>, usize>,
    /// The fallback entries: one byte to its id (English vocabulary).
    raw_bytes: std::collections::HashMap<u8, usize>,
}

impl Vocab {
    fn new(tokens: Vec<Vec<u8>>) -> Vocab {
        let mut ids = std::collections::HashMap::new();
        let mut raw_bytes = std::collections::HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            if i < 3 + 256 && t.len() == 1 {
                raw_bytes.insert(t[0], i);
            } else {
                ids.entry(t.clone()).or_insert(i);
            }
        }
        Vocab {
            tokens,
            ids,
            raw_bytes,
        }
    }

    /// The id of one byte as the vocabulary spells it: a raw one-byte entry
    /// (English) or `<0xNN>` (German).
    fn byte_id(&self, b: u8) -> Option<usize> {
        self.raw_bytes
            .get(&b)
            .or_else(|| self.ids.get(format!("<0x{b:02X}>").as_bytes()))
            .copied()
    }

    /// Byte-pair encoding with a token's id as its merge rank: one piece per
    /// character, then repeatedly join the adjacent pair whose joined
    /// spelling has the lowest id. Spaces are written as the space marker.
    /// The same rule the Moonshine reference code uses for its streaming
    /// vocabularies. `None` when a character has no spelling at all.
    fn encode(&self, text: &str) -> Option<Vec<usize>> {
        let marked = format!("\u{2581}{}", text.trim().replace(' ', "\u{2581}"));
        let mut pieces: Vec<Vec<u8>> = marked.chars().map(|c| c.to_string().into_bytes()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None; // (id, position)
            for i in 0..pieces.len().saturating_sub(1) {
                let mut joined = pieces[i].clone();
                joined.extend(&pieces[i + 1]);
                if let Some(&id) = self.ids.get(&joined)
                    && best.is_none_or(|(b, _)| id < b)
                {
                    best = Some((id, i));
                }
            }
            let Some((_, i)) = best else { break };
            let next = pieces.remove(i + 1);
            pieces[i].extend(next);
        }
        let mut out = Vec::new();
        for p in pieces {
            match self.ids.get(&p) {
                Some(&id) => out.push(id),
                None => {
                    for b in p {
                        out.push(self.byte_id(b)?);
                    }
                }
            }
        }
        Some(out)
    }

    fn parse(d: &[u8]) -> std::result::Result<Vocab, String> {
        let mut off = 0usize;
        let mut count = usize::MAX;
        if d.len() > 16 && d[0] == 0xff && d[1] == 0xff && &d[2..6] == b"BTOK" {
            count = u32::from_le_bytes(d[8..12].try_into().unwrap()) as usize;
            off = 16;
        }
        let mut tokens = Vec::new();
        while off < d.len() && tokens.len() < count {
            let b = d[off] as usize;
            let len = if b < 128 {
                off += 1;
                b
            } else {
                let l = *d.get(off + 1).ok_or("tokenizer.bin truncated")? as usize * 128 + b - 128;
                off += 2;
                l
            };
            let piece = d.get(off..off + len).ok_or("tokenizer.bin truncated")?;
            tokens.push(piece.to_vec());
            off += len;
        }
        Ok(Vocab::new(tokens))
    }

    /// The bytes a token stands for: `<0xNN>` is the byte NN, other
    /// `<...>` entries are control tokens and say nothing.
    fn bytes(&self, id: usize) -> Vec<u8> {
        let Some(t) = self.tokens.get(id) else {
            return Vec::new();
        };
        if t.len() == 6
            && t.starts_with(b"<0x")
            && t[5] == b'>'
            && let Ok(s) = std::str::from_utf8(&t[3..5])
            && let Ok(v) = u8::from_str_radix(s, 16)
        {
            return vec![v];
        }
        if t.len() > 2 && t[0] == b'<' && t[t.len() - 1] == b'>' {
            return Vec::new();
        }
        t.clone()
    }

    fn text(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.bytes(i)).collect();
        String::from_utf8_lossy(&bytes)
            .replace('\u{2581}', " ")
            .trim()
            .to_string()
    }
}

/// The six files of the model; each is a part of the one session.
const PARTS: &[(&str, &str)] = &[
    ("frontend", "frontend.model.ort"),
    ("weights", "frontend.weights.ort"),
    ("encoder", "encoder.ort"),
    ("adapter", "adapter.ort"),
    ("cross_kv", "cross_kv.ort"),
    ("decoder", "decoder_kv.ort"),
];

/// The decoder's cross-attention keys and values for the encoded audio.
pub(crate) struct Cross {
    k: Tensor,
    v: Tensor,
    pub(crate) mem_len: usize,
}

/// Encoder, adapter and cross-attention projection for all features of an
/// utterance, through the parts of `s`. Used by the driver and by the canary.
pub(crate) fn encode_with(
    s: &dyn Session,
    c: &Config,
    features: &[f32],
) -> std::result::Result<Option<Cross>, String> {
    let t = features.len() / c.encoder_dim;
    if t == 0 {
        return Ok(None);
    }
    let features = f32t(&[1, t, c.encoder_dim], features.to_vec())?;
    let cache = f32t(
        &[c.depth, 1, 16, c.encoder_dim],
        vec![0.0; c.depth * 16 * c.encoder_dim],
    )?;
    let valid = f32t(&[16], vec![0.0; 16])?;
    let mut out = s.run(
        &[
            ("encoder/features", &features),
            ("encoder/cache", &cache),
            ("encoder/cache_valid", &valid),
        ],
        &["encoder/encoded"],
    )?;
    let encoded = take(&mut out, "encoder/encoded")?;
    let pos = i64t(&[1], vec![0])?;
    let mut out = s.run(
        &[("adapter/encoded", &encoded), ("adapter/pos_offset", &pos)],
        &["adapter/memory"],
    )?;
    let memory = take(&mut out, "adapter/memory")?;
    let mem_len = memory.shape.get(1).copied().unwrap_or(0);
    if mem_len == 0 {
        return Ok(None);
    }
    let mut out = s.run(
        &[("cross_kv/memory", &memory)],
        &["cross_kv/k_cross", "cross_kv/v_cross"],
    )?;
    Ok(Some(Cross {
        k: take(&mut out, "cross_kv/k_cross")?,
        v: take(&mut out, "cross_kv/v_cross")?,
        mem_len,
    }))
}

/// An opened model: the six files as one session on one accelerator.
pub(crate) struct Inner {
    cfg: Config,
    vocab: Vocab,
    session: Box<dyn Session>,
    /// The frontend's weight tensors, named as the frontend's inputs
    /// (`frontend/...`), read once from the `weights` part.
    frontend_weights: Vec<(String, Tensor)>,
}

/// The frontend's weights: they ship as a second model whose outputs are the
/// weight tensors; they are read once and passed as inputs on every run,
/// named as the frontend's inputs (`frontend/...`). Part of the canary too,
/// so an accelerator that cannot run the weights model is refused.
pub(crate) fn load_weights(s: &dyn Session) -> std::result::Result<Vec<(String, Tensor)>, String> {
    let names: Vec<String> = s
        .outputs()
        .into_iter()
        .map(|i| i.name)
        .filter(|n| n.starts_with("weights/"))
        .collect();
    let wanted: Vec<&str> = names.iter().map(String::as_str).collect();
    Ok(s.run(&[], &wanted)?
        .into_iter()
        .map(|(n, t)| (n.replacen("weights/", "frontend/", 1), t))
        .collect())
}

impl Inner {
    fn new(
        cfg: Config,
        vocab: Vocab,
        session: Box<dyn Session>,
    ) -> std::result::Result<Inner, String> {
        let frontend_weights = load_weights(session.as_ref())?;
        Ok(Inner {
            cfg,
            vocab,
            session,
            frontend_weights,
        })
    }

    fn encode(&self, features: &[f32]) -> std::result::Result<Option<Cross>, String> {
        encode_with(self.session.as_ref(), &self.cfg, features)
    }

    /// Greedy decoding with the self-attention cache.
    fn decode(&self, cross: &Cross) -> std::result::Result<Vec<(usize, f32)>, String> {
        let c = &self.cfg;
        let max_tokens = ((cross.mem_len as f32 * 0.02 * 6.5).ceil() as usize).clamp(4, 448);
        let cache_shape = [c.depth, 1, c.nheads, 0, c.head_dim];
        let mut k_self = f32t(&cache_shape, Vec::new())?;
        let mut v_self = f32t(&cache_shape, Vec::new())?;
        let mut token = c.bos_id;
        let mut out_tokens = Vec::new();
        for _ in 0..=max_tokens {
            let tok = i64t(&[1, 1], vec![token])?;
            let mut out = self.session.run(
                &[
                    ("decoder/token", &tok),
                    ("decoder/k_self", &k_self),
                    ("decoder/v_self", &v_self),
                    ("decoder/out_k_cross", &cross.k),
                    ("decoder/out_v_cross", &cross.v),
                ],
                &["decoder/logits", "decoder/out_k_self", "decoder/out_v_self"],
            )?;
            let (id, lp) = argmax_logprob(get_f32(&out, "decoder/logits")?);
            k_self = take(&mut out, "decoder/out_k_self")?;
            v_self = take(&mut out, "decoder/out_v_self")?;
            if id as i64 == c.eos_id {
                break;
            }
            out_tokens.push((id, lp));
            if out_tokens.len() >= max_tokens {
                break;
            }
            token = id as i64;
        }
        Ok(out_tokens)
    }
}

/// Final punctuation a transcript may end in; the probability of the end of
/// the text includes it.
const END_PUNCTUATION: [&str; 3] = [".", "!", "?"];

impl Inner {
    /// Probability that the audio reads exactly as `phrase`, case and final
    /// punctuation not counting: the product of the decoder's probabilities
    /// of the phrase's tokens, times the probability that the text ends there
    /// (end of text, or a full stop, exclamation or question mark that ends
    /// it), summed over the two spellings "as given" and "first letter
    /// capitalised". Tokens come from [`Vocab::encode`].
    fn phrase_probability(&self, cross: &Cross, phrase: &str) -> std::result::Result<f32, String> {
        let mut spellings = vec![phrase.trim().to_string()];
        let mut cap = phrase.trim().chars();
        if let Some(f) = cap.next() {
            let up: String = f.to_uppercase().chain(cap).collect();
            if up != spellings[0] {
                spellings.push(up);
            }
        }
        let mut total = 0.0f32;
        for sp in spellings {
            let Some(ids) = self.vocab.encode(&sp) else {
                continue;
            };
            let mut input = vec![self.cfg.bos_id];
            input.extend(ids.iter().map(|&i| i as i64));
            let logits = self.decode_forced(cross, &input)?;
            let v = self.cfg.vocab_size;
            let mut lp = 0.0f32;
            for (pos, &tok) in ids.iter().enumerate() {
                lp += crate::tensors::logprob_of(&logits[pos * v..(pos + 1) * v], tok);
            }
            let last = &logits[ids.len() * v..(ids.len() + 1) * v];
            let m = last.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = last.iter().map(|&x| (x - m).exp()).sum();
            let mut end = (last[self.cfg.eos_id as usize] - m).exp() / z;
            for p in END_PUNCTUATION {
                if let Some(pid) = self.vocab.ids.get(p.as_bytes()) {
                    end += (last[*pid] - m).exp() / z;
                }
            }
            total += lp.exp() * end.min(1.0);
        }
        Ok(total.min(1.0))
    }

    /// One decoder call with the tokens given (teacher forcing, empty cache):
    /// the logits of every position, `tokens.len() * vocab_size` numbers.
    fn decode_forced(
        &self,
        cross: &Cross,
        tokens: &[i64],
    ) -> std::result::Result<Vec<f32>, String> {
        let c = &self.cfg;
        let cache_shape = [c.depth, 1, c.nheads, 0, c.head_dim];
        let tok = i64t(&[1, tokens.len()], tokens.to_vec())?;
        let empty = f32t(&cache_shape, Vec::new())?;
        let out = self.session.run(
            &[
                ("decoder/token", &tok),
                ("decoder/k_self", &empty),
                ("decoder/v_self", &empty),
                ("decoder/out_k_cross", &cross.k),
                ("decoder/out_v_cross", &cross.v),
            ],
            &["decoder/logits"],
        )?;
        Ok(get_f32(&out, "decoder/logits")?.to_vec())
    }
}

/// One language of Moonshine Tiny Streaming, loaded.
pub struct Moonshine {
    id: String,
    languages: Vec<String>,
    inner: Arc<Inner>,
    selection: Selection,
}

impl Moonshine {
    /// Open a language of the model from the cache (it must be downloaded).
    pub fn open(cache: &Path, language: &str, opts: &Options) -> Result<Moonshine> {
        let pack = pack(language).ok_or_else(|| {
            Error::Model(format!(
                "Moonshine Tiny Streaming has no pack for {language:?}; have en, de"
            ))
        })?;
        let dir = pack.locate(cache)?;
        let model = |e: String| Error::Model(e);
        let cfg = Config::parse(
            &std::fs::read_to_string(dir.join("streaming_config.json"))
                .map_err(|e| model(err(e)))?,
        )
        .map_err(model)?;
        let vocab =
            Vocab::parse(&std::fs::read(dir.join("tokenizer.bin")).map_err(|e| model(err(e)))?)
                .map_err(model)?;
        let onnx = cnnx::Cnnx::new();
        let parts = Parts {
            inner: &onnx,
            files: PARTS,
        };
        let open = OpenOptions {
            threads: opts.threads,
            profile: None,
        };
        let verify = |s: &dyn Session| crate::canary::moonshine(s, &cfg);
        let (session, selection) = select::select(
            crate::effective(opts.device),
            Platform::current(),
            &parts,
            &dir.join("encoder.ort"),
            &open,
            &verify,
        )
        .map_err(|s| Error::Device(s.why()))?;
        let inner = Inner::new(cfg, vocab, session).map_err(model)?;
        Ok(Moonshine {
            id: format!("moonshine-tiny-streaming-{language}"),
            languages: vec![language.to_string()],
            inner: Arc::new(inner),
            selection,
        })
    }

    /// Which accelerator runs the model and why.
    pub fn selection(&self) -> &Selection {
        &self.selection
    }
}

struct MoonshineSession {
    inner: Arc<Inner>,
    language: String,
    // Frontend state.
    sample_buffer: Vec<f32>,
    sample_len: i64,
    conv1: Vec<f32>,
    conv2: Vec<f32>,
    frame_count: i64,
    features: Vec<f32>,
    /// Audio not yet given to the frontend: its convolution state needs at
    /// least four output frames (1280 samples) per call, except the last.
    pending: Vec<f32>,
}

/// Smallest chunk the frontend is run on before the end of the utterance.
const MIN_FRONTEND_CHUNK: usize = 1600;

impl MoonshineSession {
    fn new(inner: Arc<Inner>, language: &str) -> Self {
        let c = &inner.cfg;
        MoonshineSession {
            sample_buffer: vec![0.0; 79],
            sample_len: 0,
            conv1: vec![0.0; c.d_model_frontend * 4],
            conv2: vec![0.0; c.c1 * 4],
            frame_count: 0,
            features: Vec::new(),
            pending: Vec::new(),
            language: language.to_string(),
            inner,
        }
    }

    fn frontend(&mut self, pcm: &[f32]) -> std::result::Result<(), String> {
        if pcm.is_empty() {
            return Ok(());
        }
        let inner = self.inner.clone();
        let c = &inner.cfg;
        let audio = f32t(&[1, pcm.len()], pcm.to_vec())?;
        let sample_buffer = f32t(&[1, 79], self.sample_buffer.clone())?;
        let sample_len = i64t(&[1], vec![self.sample_len])?;
        let conv1 = f32t(&[1, c.d_model_frontend, 4], self.conv1.clone())?;
        let conv2 = f32t(&[1, c.c1, 4], self.conv2.clone())?;
        let frame_count = i64t(&[1], vec![self.frame_count])?;
        let mut inputs: Vec<(&str, &Tensor)> = vec![
            ("frontend/audio_chunk", &audio),
            ("frontend/sample_buffer", &sample_buffer),
            ("frontend/sample_len", &sample_len),
            ("frontend/conv1_buffer", &conv1),
            ("frontend/conv2_buffer", &conv2),
            ("frontend/frame_count", &frame_count),
        ];
        for (name, t) in &inner.frontend_weights {
            inputs.push((name.as_str(), t));
        }
        let out = inner.session.run(
            &inputs,
            &[
                "frontend/features",
                "frontend/sample_buffer_out",
                "frontend/sample_len_out",
                "frontend/conv1_buffer_out",
                "frontend/conv2_buffer_out",
                "frontend/frame_count_out",
            ],
        )?;
        self.features
            .extend_from_slice(get_f32(&out, "frontend/features")?);
        self.sample_buffer = get_f32(&out, "frontend/sample_buffer_out")?.to_vec();
        self.sample_len = get_i64(&out, "frontend/sample_len_out")?[0];
        self.conv1 = get_f32(&out, "frontend/conv1_buffer_out")?.to_vec();
        self.conv2 = get_f32(&out, "frontend/conv2_buffer_out")?.to_vec();
        self.frame_count = get_i64(&out, "frontend/frame_count_out")?[0];
        Ok(())
    }

    fn run(&mut self) -> std::result::Result<Transcript, String> {
        self.run_scored(&[]).map(|r| r.0)
    }

    fn run_scored(
        &mut self,
        phrases: &[String],
    ) -> std::result::Result<(Transcript, Vec<f32>), String> {
        let cross = self.inner.encode(&self.features)?;
        let (toks, probs) = match &cross {
            Some(c) => {
                let toks = self.inner.decode(c)?;
                let mut probs = Vec::new();
                for p in phrases {
                    probs.push(self.inner.phrase_probability(c, p)?);
                }
                (toks, probs)
            }
            None => (Vec::new(), vec![0.0; phrases.len()]),
        };
        let vocab = &self.inner.vocab;
        let ids: Vec<usize> = toks.iter().map(|t| t.0).collect();
        let tokens = toks
            .iter()
            .map(|&(id, lp)| Token {
                text: String::from_utf8_lossy(&vocab.bytes(id)).replace('\u{2581}', " "),
                logprob: lp,
            })
            .collect();
        Ok((
            Transcript {
                text: vocab.text(&ids),
                language: Some(self.language.clone()),
                tokens,
            },
            probs,
        ))
    }
}

impl CsttSession for MoonshineSession {
    fn accept(&mut self, pcm: &[f32]) -> Result<()> {
        self.pending.extend_from_slice(pcm);
        if self.pending.len() >= MIN_FRONTEND_CHUNK {
            let chunk = std::mem::take(&mut self.pending);
            self.frontend(&chunk).map_err(Error::Model)?;
        }
        Ok(())
    }

    fn partial(&mut self) -> Result<Option<Transcript>> {
        // Encoding the audio so far costs a few milliseconds per second of
        // speech; the frontend work is already done.
        if self.features.is_empty() {
            return Ok(None);
        }
        self.run().map(Some).map_err(Error::Model)
    }

    fn finish(mut self: Box<Self>) -> Result<Transcript> {
        let rest = std::mem::take(&mut self.pending);
        self.frontend(&rest).map_err(Error::Model)?;
        self.run().map_err(Error::Model)
    }

    fn finish_scored(
        mut self: Box<Self>,
        phrases: &[String],
    ) -> Result<(Transcript, Option<Vec<f32>>)> {
        let rest = std::mem::take(&mut self.pending);
        self.frontend(&rest).map_err(Error::Model)?;
        let (t, p) = self.run_scored(phrases).map_err(Error::Model)?;
        Ok((t, Some(p)))
    }
}

impl SpeechModel for Moonshine {
    fn id(&self) -> &str {
        &self.id
    }
    fn languages(&self) -> &[String] {
        &self.languages
    }
    fn session(&self, _language: Option<&str>) -> Result<Box<dyn CsttSession>> {
        Ok(Box::new(MoonshineSession::new(
            self.inner.clone(),
            &self.languages[0],
        )))
    }
}

/// Used by the canary: a short summary of the encoder path for `features`
/// (the mean over positions of 16 values of the first layer's cross keys).
pub(crate) fn encoder_summary(
    s: &dyn Session,
    c: &Config,
    features: &[f32],
) -> std::result::Result<Vec<f32>, String> {
    let cross = encode_with(s, c, features)?.ok_or("encoder produced no frames")?;
    let k = cross.k.as_f32().ok_or("cross keys are not f32")?;
    let len = cross.mem_len;
    // k is [depth, 1, nheads, len, head_dim]; layer 0, heads 0 and 1.
    let mut out = vec![0.0f32; 16];
    for (i, o) in out.iter_mut().enumerate() {
        let head = i / c.head_dim;
        let d = i % c.head_dim;
        let mut acc = 0.0;
        for p in 0..len {
            acc += k[head * len * c.head_dim + p * c.head_dim + d];
        }
        *o = acc / len as f32;
    }
    Ok(out)
}

/// What the CPU computes for the canary input, per pack; `None` until
/// recorded.
pub(crate) fn reference(c: &Config) -> Option<&'static [f32]> {
    match c.vocab_size {
        32768 => REFERENCE_EN,
        12288 => REFERENCE_DE,
        _ => None,
    }
}

const REFERENCE_EN: Option<&[f32]> = Some(&[
    1.311574,
    0.72084635,
    -0.8266374,
    0.09810268,
    2.639055,
    3.8101394,
    -0.7432638,
    -1.0532714,
    1.9743228,
    0.9920171,
    -0.59647846,
    -3.683138,
    -0.54772127,
    0.5615931,
    -0.82200164,
    -0.96743876,
]);
const REFERENCE_DE: Option<&[f32]> = Some(&[
    0.40711686,
    -0.4956085,
    0.5946373,
    -1.0564383,
    0.1934916,
    0.18667072,
    -0.28113356,
    2.7269015,
    0.27254298,
    0.8759483,
    -0.026145868,
    -0.25368235,
    0.7747101,
    -0.12323082,
    -0.25869825,
    0.41910258,
]);

#[cfg(test)]
mod tests {
    use super::*;
    use chws::DeviceRequest;
    use std::path::PathBuf;

    fn cache() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
    }

    #[test]
    fn vocabulary_text_follows_the_space_marker_and_byte_pieces() {
        let mut tokens: Vec<Vec<u8>> = vec![b"<unk>".to_vec(), b"<s>".to_vec(), b"</s>".to_vec()];
        tokens.push(b"<0xC3>".to_vec());
        tokens.push(b"<0xBC>".to_vec());
        tokens.push("\u{2581}Hall".as_bytes().to_vec());
        tokens.push(b"o".to_vec());
        let v = Vocab::new(tokens);
        assert_eq!(v.text(&[5, 6]), "Hallo");
        assert_eq!(v.text(&[3, 4]), "ü");
        assert_eq!(v.text(&[1, 5, 2]), "Hall", "control tokens say nothing");
    }

    #[test]
    fn flat_and_headed_tokenizer_files_parse() {
        let flat = [3u8, b'a', b'b', b'c', 1, b'x'];
        assert_eq!(
            Vocab::parse(&flat).unwrap().tokens,
            vec![b"abc".to_vec(), b"x".to_vec()]
        );
        let mut headed = vec![0xff, 0xff, b'B', b'T', b'O', b'K', 1, 0];
        headed.extend(1u32.to_le_bytes());
        headed.extend(0xFFFF_FFFFu32.to_le_bytes());
        headed.extend([2, b'h', b'i', 1, b'z']);
        assert_eq!(Vocab::parse(&headed).unwrap().tokens, vec![b"hi".to_vec()]);
        assert!(Vocab::parse(&[5, b'a']).is_err());
    }

    /// With the model in `models/`: record what the CPU computes for the
    /// canary (run with `--nocapture` to get the numbers for REFERENCE_*).
    #[test]
    fn canary_matches_the_recorded_reference() {
        for (lang, want) in [("en", REFERENCE_EN), ("de", REFERENCE_DE)] {
            let Ok(m) = Moonshine::open(
                &cache(),
                lang,
                &Options::default().device("cpu".parse::<DeviceRequest>().unwrap()),
            ) else {
                eprintln!("model {lang} not in models/, skipped");
                continue;
            };
            let c = &m.inner.cfg;
            let f = crate::canary::features(64, c.encoder_dim);
            let got = encoder_summary(m.inner.session.as_ref(), c, &f).unwrap();
            eprintln!("{lang}: {got:?}");
            if let Some(w) = want {
                assert!(crate::canary::cosine(&got, w) > 0.9999);
            }
        }
    }
}

#[cfg(test)]
mod tokenizer_tests {
    use super::*;

    fn en_vocab() -> Option<Vocab> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/moonshine-tiny-streaming-en-26_11_07/tokenizer.bin");
        Vocab::parse(&std::fs::read(p).ok()?).ok()
    }

    #[test]
    fn real_vocabulary_spells_words_as_the_decoder_does() {
        let Some(v) = en_vocab() else { return };
        assert_eq!(v.encode("Up"), Some(vec![5020]));
        assert_eq!(v.encode("Stop"), Some(vec![22303]));
        assert_eq!(v.encode("stop"), Some(vec![5040]));
        assert_eq!(v.text(&v.encode("Next slide").unwrap()), "Next slide");
    }
}
