#!/bin/sh
# Word error rate of every candidate on FLEURS (clean and with DEMAND noise).
# Run from the repository root after tools/fetch-data.sh.
set -e
N=${N:-200}
B=./target/release/cstt-eval
mkdir -p out/results
for cond in clean 15 5; do
  snr=""; [ "$cond" != clean ] && snr="--snr $cond"
  for pair in moonshine-en:en whisper-tiny:en moonshine-de:de whisper-tiny:de; do
    m=${pair%%:*}; l=${pair##*:}
    [ -s out/results/wer-$m-$l-$cond.json ] && [ -z "$FORCE" ] && continue; CSTT_CACHE=models $B wer $m fleurs-$l --n $N $snr --out out/results/wer-$m-$l-$cond.json | tail -1 | cut -c1-200
  done
done
