#!/bin/sh
# German single-word clips from the Multilingual Spoken Words Corpus (MLCommons,
# CC BY 4.0, extracted from Mozilla Common Voice, CC0), test split: the command
# words from every shard into data/mswc-de/cmd, and all of shard 6 into
# data/mswc-de/6 (its other words are the negatives). About 2 GB downloaded.
# Run from the repository root.
set -e
cd "$(dirname "$0")/.."
U=https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/main/data/opus/de/test/audio
mkdir -p data/mswc-de/cmd data/mswc-de/6
for n in 0 1 2 3 4 5 6; do
  [ -f data/mswc-de/cmd/.shard$n ] && continue
  curl -sfL $U/$n.tar.gz | tar xz -C data/mswc-de/cmd --wildcards 'weiter_*' 'vor_*' 'zurück_*' 'nein_*' 'nächste_*' 'rechts_*' 2>/dev/null || true
  touch data/mswc-de/cmd/.shard$n
done
[ -f data/mswc-de/6/.done ] || { curl -sfL $U/6.tar.gz | tar xz -C data/mswc-de/6; touch data/mswc-de/6/.done; }
