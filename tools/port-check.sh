#!/bin/sh
# A 50-clip sample of the word error rate and the command tests, for comparing
# two builds: tools/port-check.sh <outdir>. Run from the repository root.
set -e
cd "$(dirname "$0")/.."
O=${1:?outdir}
B=${BIN:-./target/release/cstt-eval}
mkdir -p $O
for pair in moonshine-en:en whisper-tiny:en moonshine-de:de whisper-tiny:de; do
  m=${pair%%:*}; l=${pair##*:}
  CSTT_CACHE=$PWD/models $B wer $m fleurs-$l --n 50 --out $O/wer-$m-$l.json 2>/dev/null | cut -c1-60
done
for pipe in moonshine moonshine-text moonshine-scored whisper; do
  CSTT_CACHE=$PWD/models $B cmd $pipe synthetic --out $O/cmd-synthetic-$pipe.json 2>/dev/null | grep "^thr 0.6"
  CSTT_CACHE=$PWD/models $B cmd $pipe speech-commands --n 5 --out $O/cmd-sc-$pipe.json 2>/dev/null | grep "^thr 0.6"
  CSTT_CACHE=$PWD/models $B cmd $pipe mswc-de --n 8 --out $O/cmd-de-$pipe.json 2>/dev/null | grep "^thr 0.6"
done
