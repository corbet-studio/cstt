#!/bin/sh
# Command detection through the whole pipeline for every candidate, clean and
# with DEMAND noise at 15 and 5 dB. Run from the repository root after
# tools/fetch-data.sh, tools/fetch-mswc-de.sh and tools/prepare-mswc-de.sh.
set -e
cd "$(dirname "$0")/.."
B=./target/release/cstt-eval
mkdir -p out/results
for pipe in moonshine-text moonshine-scored moonshine whisper; do
  for set in synthetic speech-commands mswc-de phrases-en stream-en stream-de; do
    for cond in clean 15 5; do
      snr=""; [ "$cond" != clean ] && snr="--snr $cond"
      f=out/results/cmd-$set-$pipe-$cond.json
      [ -s $f ] && [ -z "$FORCE" ] && continue
      echo "== $set $pipe $cond"
      CSTT_CACHE=models $B cmd $pipe $set $snr --n ${N:-100} --out $f | grep -v "^thr 0.[0-3]\|^thr 0.[7-9]"
    done
  done
  f=out/results/cmd-noise-$pipe-clean.json
  [ -s $f ] && [ -z "$FORCE" ] || { echo "== noise $pipe"; CSTT_CACHE=models $B cmd $pipe noise --out $f | grep -E "^noise|^processing"; }
done
