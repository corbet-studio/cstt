# Measurements

Build machine 2026-12-03: AMD Ryzen 9 5950X (16 cores, 32 threads), Radeon RX 6800,
Linux; the machine is shared with other workloads (load average between 7 and 44
while these ran), so **times are indicative, not benchmarks**. Everything runs
through `cstt-eval` (`crates/cstt-eval`) built in release mode; the commands that
reproduce each table are in `tools/` (`fetch-data.sh`, `fetch-mswc-de.sh`,
`prepare-mswc-de.sh`, `run-wer.sh`, `run-cmd.sh`, `report.py`). Raw results (one JSON
per run, including every clip's text) are in `out/results/` and are not committed.
Every number below is **measured by me** unless marked "stated".

## What was tested, and on what

| Test material | Source and licence | Used for |
| --- | --- | --- |
| FLEURS test split, English and German, 200 clips each of at most 30 s, evenly spread through the split | Google, CC BY 4.0 | word error rate (read sentences, many speakers) |
| Speech Commands v0.02 test set: stop go up down left right yes no (100 clips each, 800) plus other words and silence (200 negatives) | Pete Warden / Google, CC BY 4.0 | English command words |
| Multilingual Spoken Words Corpus, German test split (built from Mozilla Common Voice, CC0): weiter, zurück, vor, nein, nächste, rechts (525 clips) plus 300 other words | MLCommons, CC BY 4.0 | German command words |
| "go forward" / "go backward" built by joining two Speech Commands words (22), "go" plus another direction as negatives (24) | derived from Speech Commands | English phrases: **spliced, a rough test** |
| 120 phrases of the slide commands rendered by the sibling library `ctts` (two voices per language; 52 command phrases, 68 other phrases such as "louder", "yes", "go to slide five") | `ctts` tiny-voca voices, from `ctts-build/out/phrases` | **synthetic speech**: clean and regular, therefore easier than real speech; read as a ceiling |
| About five minutes each of English and German talk (FLEURS sentences whose text contains none of the command phrases, joined with pauses of 0.4 to 1.4 s) | FLEURS | false alarms on speech with no command in it |
| DEMAND kitchen (DKITCHEN) and cafeteria (PCAFETER) recordings, channel 1 | Thiemann, Ito, Vincent, CC BY 4.0 | background noise: mixed into any test at 15 dB or 5 dB speech-to-noise ratio, and three minutes of each alone |

**No recording of the owner exists**, so all of this is other people's speech.
Transcription accuracy is word error rate on the raw text: case and
punctuation are ignored, spelling is not ("100%" against "one hundred percent"
and "ae" against "ä" count as errors, for both models alike), so the figures
are higher than the makers' (stated for Moonshine: English 12.00 %, German 12.0 %
on their own, normalised panels). Whisper Tiny's repetition loops are cut by a
guard (a block of tokens repeated three or four times ends the decode); without
it the same model scored 35 % on English on the first 200 clips.

## Candidates measured

Moonshine Tiny Streaming (English 43.3 MiB, German 30.7 MiB) and Whisper Tiny
multilingual int8 (41.3 MiB), both with Silero VAD (2.1 MiB). Whisper Base is
75.7 MiB, over the bar, and was not run (SURVEY.md); the others in the survey
have no German or no ONNX route. A Moonshine German pack plus the English one is
74.0 MiB (76.2 MiB with the detector): the pair is over 64 MiB by 10 MiB, either
alone is under it.

### Word error rate (FLEURS test, 200 clips of at most 30 s per language, CPU, 4 threads)

| Model | Language | clean | 15 dB noise | 5 dB noise | words | speed (x real time) | load | peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moonshine-en | en | 18.6 % | 20.6 % | 32.5 % | 4545 | 73x | 95 ms | 558 MiB |
| whisper-tiny | en | 27.5 % | 35.5 % | 57.0 % | 4545 | 16x | 438 ms | 368 MiB |
| moonshine-de | de | 13.6 % | 19.1 % | 47.6 % | 4230 | 68x | 126 ms | 689 MiB |
| whisper-tiny | de | 51.6 % | 64.9 % | 83.2 % | 4230 | 20x | 824 ms | 356 MiB |

### Commands on recorded words (confidence >= 0.6): correct / positives, wrong command, false alarms on negatives

| Set | Pipeline | clean | 15 dB | 5 dB | wait after end of speech (median / p95) |
| --- | --- | --- | --- | --- | --- |
| speech-commands | moonshine-text | 601/800 (75 %), 0 wrong, FA 0/200 | 527/800 (66 %), 1 wrong, FA 2/200 | 433/800 (54 %), 2 wrong, FA 0/200 | 14 / 22 ms |
| speech-commands | moonshine-scored | 616/800 (77 %), 0 wrong, FA 0/200 | 561/800 (70 %), 1 wrong, FA 2/200 | 461/800 (58 %), 3 wrong, FA 0/200 | 50 / 70 ms |
| speech-commands | moonshine | 616/800 (77 %), 0 wrong, FA 0/200 | 561/800 (70 %), 1 wrong, FA 2/200 | 461/800 (58 %), 3 wrong, FA 0/200 | 36 / 42 ms |
| speech-commands | whisper | 123/320 (38 %), 0 wrong, FA 0/80 | 103/320 (32 %), 0 wrong, FA 0/80 | 67/320 (21 %), 0 wrong, FA 0/80 | 164 / 181 ms |
| mswc-de | moonshine-text | 296/525 (56 %), 0 wrong, FA 0/300 | 262/525 (50 %), 0 wrong, FA 0/300 | 214/525 (41 %), 0 wrong, FA 0/300 | 17 / 27 ms |
| mswc-de | moonshine-scored | 298/525 (57 %), 0 wrong, FA 0/300 | 269/525 (51 %), 0 wrong, FA 0/300 | 231/525 (44 %), 0 wrong, FA 0/300 | 33 / 48 ms |
| mswc-de | moonshine | 298/525 (57 %), 0 wrong, FA 0/300 | 269/525 (51 %), 0 wrong, FA 0/300 | 231/525 (44 %), 0 wrong, FA 0/300 | 32 / 39 ms |
| mswc-de | whisper | 0/240 (0 %), 0 wrong, FA 0/120 | 0/240 (0 %), 0 wrong, FA 0/120 | 0/240 (0 %), 0 wrong, FA 0/120 | 164 / 189 ms |
| phrases-en | moonshine-text | 8/22 (36 %), 0 wrong, FA 0/24 | 5/22 (23 %), 0 wrong, FA 0/24 | 1/22 (5 %), 0 wrong, FA 0/24 | 21 / 32 ms |
| phrases-en | moonshine-scored | 8/22 (36 %), 0 wrong, FA 0/24 | 5/22 (23 %), 0 wrong, FA 0/24 | 1/22 (5 %), 0 wrong, FA 0/24 | 23 / 30 ms |
| phrases-en | moonshine | 8/22 (36 %), 0 wrong, FA 0/24 | 5/22 (23 %), 0 wrong, FA 0/24 | 1/22 (5 %), 0 wrong, FA 0/24 | 27 / 35 ms |
| phrases-en | whisper | 5/22 (23 %), 0 wrong, FA 0/24 | 1/22 (5 %), 0 wrong, FA 0/24 | 1/22 (5 %), 0 wrong, FA 0/24 | 192 / 229 ms |

### Threshold sweep, Moonshine (both routes), clean

| Set | threshold | correct | wrong | missed | false alarms |
| --- | --- | --- | --- | --- | --- |
| speech-commands | 0.0 | 771/800 | 18 | 11 | 98/200 |
| speech-commands | 0.4 | 663/800 | 0 | 137 | 0/200 |
| speech-commands | 0.5 | 642/800 | 0 | 158 | 0/200 |
| speech-commands | 0.6 | 616/800 | 0 | 184 | 0/200 |
| speech-commands | 0.7 | 581/800 | 0 | 219 | 0/200 |
| speech-commands | 0.8 | 523/800 | 0 | 277 | 0/200 |
| speech-commands | 0.9 | 411/800 | 0 | 389 | 0/200 |
| mswc-de | 0.0 | 480/525 | 24 | 21 | 281/300 |
| mswc-de | 0.4 | 330/525 | 0 | 195 | 0/300 |
| mswc-de | 0.5 | 317/525 | 0 | 208 | 0/300 |
| mswc-de | 0.6 | 298/525 | 0 | 227 | 0/300 |
| mswc-de | 0.7 | 273/525 | 0 | 252 | 0/300 |
| mswc-de | 0.8 | 236/525 | 0 | 289 | 0/300 |
| mswc-de | 0.9 | 153/525 | 0 | 372 | 0/300 |

### Ordinary talk with no command in it (about five minutes each), and noise alone: commands fired at confidence >= 0.6 (>= 0.4 in brackets)

| Stream | Pipeline | clean | 15 dB | 5 dB | utterances (clean) |
| --- | --- | --- | --- | --- | --- |
| stream-en | moonshine-text | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 30 |
| stream-en | moonshine-scored | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 30 |
| stream-en | moonshine | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 30 |
| stream-en | whisper | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 0 (0) in 5.1 min | 30 |
| stream-de | moonshine-text | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 46 |
| stream-de | moonshine-scored | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 46 |
| stream-de | moonshine | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 46 |
| stream-de | whisper | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 0 (0) in 5.0 min | 46 |
| noise-kitchen | moonshine-text | 0 (0) in 3 min | | | 0 |
| noise-cafeteria | moonshine-text | 0 (0) in 3 min | | | 48 |
| noise-kitchen | moonshine-scored | 0 (0) in 3 min | | | 0 |
| noise-cafeteria | moonshine-scored | 0 (0) in 3 min | | | 48 |
| noise-kitchen | moonshine | 0 (0) in 3 min | | | 0 |
| noise-cafeteria | moonshine | 0 (0) in 3 min | | | 48 |
| noise-kitchen | whisper | 0 (0) in 3 min | | | 0 |
| noise-cafeteria | whisper | 0 (0) in 3 min | | | 48 |

Reading the tables:

* **Pipeline names.** `moonshine` is the library's default (both ways of deciding
  a command allowed, the more confident wins), `moonshine-text` the transcript only,
  `moonshine-scored` the phrase probabilities only. `whisper` has no scoring, so
  it is text only, and its language is detected among English and German per
  utterance. Moonshine ran 100 clips per word class, Whisper 40 (it is slow).
  Rows for `moonshine-text` and `moonshine-scored` and the noisy conditions were
  timed while the machine was busier; only the `moonshine` and `whisper` clean
  rows were re-run in a quieter minute, so compare latency within those rows.
* **A command fires at confidence 0.6** (the library default). Confidence is the
  probability that the utterance is exactly that phrase for the scored route, and
  the string similarity times the model's own certainty for the text route.
  Lowering it to 0.4 raised English words from 616 to 663 of 800 and German words
  from 298 to 330 of 525 with still no false alarm on clean audio over 500 negative words and
  10 minutes of talk (sweep above): the threshold is the application's choice.
* **False alarms are not zero in noise**: at 15 dB the English word set fired
  twice on "other words" (at 0.6; "eight" read as "right" is the kind of case),
  and a wrong command (the right word, the wrong command) fired once at 15 dB and
  three times at 5 dB out of 800. Clean audio and ordinary talk gave none. The
  talk streams contain no near-miss of a command, so they are a soft test; the
  single-word negatives are the sharper one.
* The synthetic row is the one closest to the slide use (whole phrases, in a
  known list); it is **a ceiling**. Real words cut tight out of sentences
  (Speech Commands, Multilingual Spoken Words) are the hard case: a tiny model
  without context writes "Vielen Dank" or "Bye" for a bare "vor" most of the
  time (85 of 100 missed), and the voice activity detector lets about one clip in twenty by. Longer
  phrases are far easier than one word (96 % of the synthetic phrases against
  57 to 77 % of the real single words).

## Speed and memory

* Moonshine Tiny Streaming runs 68 to 73 times faster than real time on 4 CPU
  threads over whole sentences (0.014 s of compute per second of audio). The
  frontend runs while the person speaks; the encoder, the cross-attention
  projection and the decode run when the phrase ends. After the end of a phrase
  of about a second the answer takes 30 to 80 ms (median) on top of the 224 ms of
  silence that ends the phrase: **about 0.3 s from the last word to the command**,
  under the half second asked for. The wait grows with the length of the
  utterance (a 10 s sentence is a few hundred ms) because the encoder is run once
  at the end; running it incrementally while speaking would shorten that (the
  model supports it: it takes a cache) and is not done.
* Whisper Tiny is 16 to 20 times faster than real time (0.05 to 0.06) but always
  pays for a 30 s window: 160 to 530 ms after the end of the phrase.
* Load: Moonshine 95 to 130 ms per language, Whisper 340 to 820 ms, Silero a few
  ms. The static binary of `cstt-eval` is 38 MiB (ONNX Runtime included).
* Peak memory is **much larger than the models**: Moonshine 270 to 340 MiB on
  short utterances, 560 to 690 MiB over 30 s sentences (the decoder's
  cross-attention caches are rebuilt each step in this implementation, and
  ONNX Runtime keeps its arenas); Whisper about 360 to 420 MiB. Not optimised.

## Accelerators

On the RX 6800 through the WebGPU provider (build with `--features webgpu`, the
Dawn library beside the binary), 60 FLEURS English clips, 4 CPU threads for the CPU
runs:

| Model | Device | speed (time per audio second) | WER | note |
| --- | --- | --- | --- | --- |
| Moonshine Tiny Streaming EN | CPU | 0.0125 | 16.4 % | |
| Moonshine Tiny Streaming EN | WebGPU | | | **does not open**: the first graph (the frontend) fails on a `Mul` node in the provider; `auto` recorded the failure and fell back to the CPU (that is the fallback working) |
| Whisper Tiny EN | CPU | 0.043 | 25.3 % | |
| Whisper Tiny EN | WebGPU | 0.127 (three times slower) | 23.5 % | opens, passes the canary (finite output) |

The decode loop makes a round trip per token, so for a phrase a second long the
transfers cost more than the arithmetic saves, and the numbers differ slightly
between devices (WER 23.5 against 25.3 %), which the finite-output canary of
Whisper cannot see (Moonshine's canary compares with the CPU's recorded
numbers). Decision, in `cstt_local::AUTO_POLICY` (`CpuOnly`): **`auto` means the
CPU for these models**; `gpu`, `npu` and a named accelerator are honoured. NPU,
CUDA, OpenVINO, DirectML, Core ML, QNN and MIGraphX never ran here: no such
hardware or runtime build on this machine.

## What was not measured

* Anything with the owner's voice, microphone or room.
* A browser run of the models (the `cstt` crate builds for WebAssembly; the models
  through ONNX Runtime Web were not run).
* Vosk and sherpa-onnx (Kroko, Zipformer) and Whisper Base: not run, see SURVEY.md
  for why (runtime, size, licence).
* Very long speech: utterances are cut at 15 s by the voice activity detector.
