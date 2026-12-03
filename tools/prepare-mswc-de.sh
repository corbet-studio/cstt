#!/bin/sh
# Decode German command-word clips and some other words (negatives) to 16 kHz
# mono WAV: data/mswc-de/wav/<word>/NNN.wav and data/mswc-de/wav/_other_/.
# Needs ffmpeg and the files fetched by tools/fetch-mswc-de.sh.
set -e
cd "$(dirname "$0")/.."
OUT=data/mswc-de/wav
N=${N:-100}
CMD="weiter zurück vor nein nächste rechts"
for w in $CMD; do
  mkdir -p $OUT/$w
  i=0
  for f in $(ls data/mswc-de/cmd/${w}_common_voice_de_*.opus 2>/dev/null | head -$N); do
    ffmpeg -loglevel error -y -i "$f" -ar 16000 -ac 1 $OUT/$w/$(basename "$f" .opus).wav
    i=$((i+1))
  done
  echo "$w: $i"
done
mkdir -p $OUT/_other_
# Negatives: every 40th clip of shard 6 whose word is not a command word.
ls data/mswc-de/6/*.opus | grep -v -E "/(weiter|zurück|vor|nein|nächste|rechts)_common" | awk 'NR%40==0' | head -$((N*3)) | while read f; do
  ffmpeg -loglevel error -y -i "$f" -ar 16000 -ac 1 $OUT/_other_/$(basename "$f" .opus).wav
done
echo "other: $(ls $OUT/_other_ | wc -l)"
