# Survey: small speech-to-text models for cstt

Written 2026-12-03 from primary sources: model cards, repository listings,
licence files and papers. **Every figure is marked** `S` (stated by its source:
card, paper, repository listing) or `M` (measured by me on the build machine,
see [MEASUREMENTS.md](MEASUREMENTS.md)). Sizes are the files that would be
loaded, in MiB (1 MiB = 1,048,576 bytes); sizes from a repository listing are
exact byte counts, so they count as measured file sizes, but the speed and
accuracy columns of other people's models are theirs.

The bar (from the owner): at most **64 MiB** on disk in the form the library
loads (a language pack counts), real time or faster on a laptop CPU, **English
and German at least**, a licence that allows use in open and closed products.

## The table

| Candidate | Loaded form | MiB (S) | Languages | Weights licence (S) | Architecture | Streams | Fits 64 MiB with EN + DE | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Moonshine Tiny Streaming** (Moonshine AI) | `.ort` files, int8 | EN 43.3, DE 30.7 | English, German (also ar, es, ja, tl, vi, zh) | MIT | Streaming encoder with cache, adapter, 6-layer decoder; 34 M params | yes | each language yes, both together 74.0 (no) | **measured, recommended** |
| **Whisper Tiny** multilingual (OpenAI) | ONNX int8 (onnx-community) | 41.3 (enc 9.7, dec 29.3, tokenizer 2.4) | 99, German weak | MIT (card: Apache-2.0) | Encoder-decoder, 30 s window; 39 M params | no | yes (both languages in one) | **measured, runner-up** |
| Whisper Base multilingual (OpenAI) | ONNX int8 (onnx-community) | 75.7 (enc 22.1, dec 51.2, tokenizer 2.4) | 99 | MIT | as Tiny; 74 M params | no | no (11.7 over) | not measured: over the bar |
| Whisper Base (whisper.cpp) | ggml q5_1 | 56 | 99 | MIT | as above, other runtime | no | yes, but needs C++ whisper.cpp, not ONNX | not measured: other runtime, same accuracy class as Base |
| Moonshine Tiny / Base (v1, non-streaming) | ONNX int8 (onnx-community) | Tiny 30.5, Base 63.6 (with 3.6 tokenizer) | English only (German only through community fine-tunes) | MIT (English) | Encoder-decoder, raw audio in | no | English only: fails "German" | not measured: no German from the maker |
| Moonshine Small Streaming | `.ort` | DE 115.9 | en, de, es, ja | MIT | as Tiny, 123 M params | yes | no | over the bar |
| Kroko ASR streaming Zipformer (Banafo), via sherpa-onnx | ONNX encoder + decoder + joiner | 67.6 (enc 66.8) | EN, DE, ES, FR, IT, NL, SV, TR, HE | CC BY-SA ("community" models; a commercial model is sold separately) | Streaming Zipformer transducer | yes | no (3.6 over), **ShareAlike licence** | not measured: over the bar, copyleft licence |
| sherpa-onnx streaming Zipformer EN 20M | ONNX int8 | 41.5 | English | Apache-2.0 | Streaming Zipformer transducer, 20 M | yes | English only | not measured: no German |
| NeMo Conformer CTC small EN (via sherpa-onnx) | ONNX int8 | 44.2 | English | Apache-2.0 (card) | Conformer CTC, 13 M | no | English only | not measured: no German |
| Canary 180M Flash (NVIDIA, via sherpa-onnx) | ONNX int8 | 197.4 | en, es, de, fr | CC BY 4.0 | FastConformer encoder, Transformer decoder | no | no | over the bar |
| Vosk small (Alpha Cephei), Kaldi | Kaldi nnet3 | EN 40, DE 45 (each) | one model per language: en-us, de | Apache-2.0 | Kaldi chain TDNN, restricted vocabulary and grammar supported | yes | each yes, both 85 (no) | not measured: Kaldi runtime (C++ `libvosk`), no ONNX path; WER stated: 9.85 (LibriSpeech clean) EN, 13.75 (Tuda) DE |
| sherpa-onnx keyword spotting Zipformer 3M | ONNX int8 | about 4.6 (S: listing of the French export; 3 M params) | English, Chinese (community French, Spanish) | Apache-2.0 | Transducer, open vocabulary by token sequences | yes | no German | not measured: no German |
| openWakeWord | TFLite/ONNX | small | English only | code Apache-2.0, **models CC BY-NC-SA 4.0** | Fixed wake phrases, trained on synthetic speech | yes | no | rejected: fixed phrases, English, non-commercial weights |
| Moonshine Micro (SpellingCNN) | TFLite Micro | 1.3 | English letters and digits spelled out | MIT | CNN, microcontroller | yes | no | not a fit: spelling, not words |
| **Silero VAD v5** (Silero Team) | ONNX fp32 | 2.1 (int8 0.6) | language independent | MIT | small recurrent network over 32 ms frames | yes | yes | **used for voice activity detection** |

Not in the table because they are far over the bar: Whisper Small and larger,
Parakeet (NVIDIA, 110 M and up), Moonshine Medium (245 M), SenseVoice (Chinese,
Japanese, Korean, English, Cantonese; no German), GigaAM (Russian).

Two findings to read before the paragraphs:

1. **No model of the survey covers English and German in one file under 64 MiB
   except Whisper Tiny**, and Whisper Tiny's German is poor (see
   MEASUREMENTS). Moonshine Tiny Streaming is two models, 43.3 MiB for English
   and 30.7 MiB for German. Each language pack is under the bar; the two
   together are 74.0 MiB, which is over it by 10 MiB if both must be resident.
   An application that needs both languages at once carries 74 MiB; one that
   knows its language carries 31 or 43. Whether that satisfies "under 64 MiB"
   is the owner's call; the library lets the application choose.
2. **The only model with a copyleft weights licence among the candidates that
   come close is Kroko (CC BY-SA)**, which would also need a separate
   commercial licence for a closed product. It is not used.

## One paragraph per candidate

**Moonshine Tiny Streaming** (S: Moonshine AI, `moonshine-ai/moonshine`
repository and `moonshine-ai/moonshine-voice-assets` on Hugging Face, release
`quantized_26_11_07`). 34 M parameters (S), MIT for every streaming model in
every language (S: the repository's LICENSE lists only the older non-streaming
non-English models as Community Licence, non-commercial; none of them is used
here). Architecture: a streaming frontend (two strided convolutions with state
carried between audio chunks), an encoder with a per-layer cache of 16 frames
(the 26_11_07 release), an adapter that adds position information, a
cross-attention projection (`cross_kv`) and a six-layer decoder that decodes
one token at a time with its own cache; 12,288 tokens for German, 32,768 for
English. Stated error rates: English 12.00 % on the Open ASR leaderboard
average and 4.83 % on LibriSpeech test-clean for the shipped quantised model;
German 12.0 % on a 400-clip FLEURS plus MLS sample (S). Runs from Rust through
ONNX Runtime directly: the files are ORT-format models which the `ort` crate
loads unchanged (M). The frontend's weights ship as a second tiny model whose
outputs are the weight tensors; they are read once at load. It also runs in
browsers through ONNX Runtime Web and WebGPU (S, the project's own JavaScript
build).

**Whisper Tiny** (S: OpenAI, `github.com/openai/whisper`, MIT; the weights
card on Hugging Face says Apache-2.0, both are permissive). 39 M parameters,
trained on 680,000 hours in 99 languages. The ONNX export used is
`onnx-community/whisper-tiny` with int8 dynamic quantisation (S: file sizes
from the repository). It cannot stream: the encoder takes a 30 s window of log
mel features whatever the length of the speech, so a one-second command costs
the same encoder time as a thirty-second sentence (M). It needs a log-mel
front end (written here, 80 Slaney bands, the reference feature extractor's
numbers) and a byte-level BPE tokeniser (`tokenizer.json`, 2.4 MiB, counted in
the size). Greedy decoding of a model this small falls into repetition loops
and hallucinates on noise; the implementation cuts loops (M).

**Whisper Base** (S). 74 M parameters; the int8 ONNX files are 22.1 MiB
(encoder) and 51.2 MiB (merged decoder) plus the tokenizer: 75.7 MiB, over
the bar by 11.7 MiB. The only way under is pruning the 51,865-token embedding
matrix (about 26 MiB at int8) to the English and German tokens, which means
re-exporting the model and remapping the tokeniser; that is a research task,
not a download, and it would still be a non-streaming model with a 30 s
window. The whisper.cpp q5_1 file is 56 MiB and fits, but it is another
runtime (C++ with its own build) and the same architecture.

**Moonshine v1 (Tiny, Base, non-streaming)** (S). English only from the maker
(MIT); the non-English v1 models are under the non-commercial Moonshine
Community Licence (S: LICENSE). Community German fine-tunes of Tiny and Base
exist on Hugging Face (S, for example `dattazigzag/moonshine-tiny-de`, MIT,
inherited); they are not from the maker and were not evaluated.

**Kroko ASR** (S: `Banafo/Kroko-ASR`, sherpa-onnx exports by `csukuangfj`).
Streaming Zipformer transducers for nine languages including German and
English, 66.8 MiB encoder plus 0.8 MiB decoder and joiner. The model card
says the community models are CC BY-SA and that production models are
licensed separately; the card's own licence field reads "test". That is a
share-alike licence on weights (what ShareAlike means for a model's output or
for an application that embeds the weights is unsettled); it is a finding, not
something worked around. Over the bar by 3.6 MiB.

**sherpa-onnx models** (S: k2-fsa). The runtime is Apache-2.0 and offers
transducer, CTC and Whisper models, plus streaming keyword spotting. The
English streaming Zipformer 20M (41.5 MiB int8) and the NeMo small Conformer
CTC (44.2 MiB int8) fit but have no German; the German entries of the
catalogue are the Kroko models above and the NeMo/Canary models, 197 MiB at
int8. sherpa-onnx itself brings its own ONNX Runtime build, which would collide
with `ort` in one binary; it is not used as a dependency.

**Vosk** (S: alphacephei.com/vosk/models). Kaldi models, Apache-2.0: small
English (40 MB) and small German (45 MB) with stated word error rates of 9.85 %
(LibriSpeech test-clean) and 13.75 % (Tuda-de). Their strength for commands is
that a recogniser can be restricted to a grammar of a few phrases (the classic
small-vocabulary approach). They need the C++ `libvosk` library and are one
model per language; no ONNX route. Not measured here because that would mean
building or fetching an executable that is not a model file; the comparison of
a grammar-restricted recogniser against transcription is done instead with
Moonshine's own decoder (see MEASUREMENTS, "commands").

**Keyword spotting.** The open-vocabulary spotter of sherpa-onnx is English and
Chinese (community French and Spanish); there is no German model. openWakeWord
is English-only, detects fixed phrases ("alexa", "hey jarvis"), and its
pre-trained models are CC BY-NC-SA 4.0 (S: README), so it cannot ship in a
closed product. Moonshine Micro's SpellingCNN recognises spelled letters and
digits. A list of phrases supplied by the application at run time, in two
languages, is therefore served by a transcriber plus matching rather than by a
trained spotter.

**Silero VAD v5** (S: Silero Team, MIT; `onnx-community/silero-vad`, revision
`e71cae96`). Frames of 512 samples (32 ms) at 16 kHz with 64 samples of context
and a small recurrent state; 2.1 MiB in fp32 (an int8 export of 0.6 MiB exists).
Language independent. Moonshine's own repository also ships a 89 KiB
`TinyVadCNN` (MIT) for microcontrollers; not evaluated.

## How each candidate runs from Rust

| Route | Candidates | State |
| --- | --- | --- |
| ONNX Runtime through the `ort` crate (CPU default; WebGPU, CUDA, OpenVINO and others behind features, selection as in cmbd) | Moonshine (ORT format), Whisper (ONNX), Silero | **implemented**, see `crates/cstt-local` |
| C++ library with a Rust binding | Vosk (`libvosk`), whisper.cpp | not used |
| sherpa-onnx (own ONNX Runtime build, C API) | Kroko, Zipformer, NeMo, KWS | not used: second ONNX Runtime in the same binary |
