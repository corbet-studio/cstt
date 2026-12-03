#!/bin/sh
# Test-data and model downloads for the evaluation; run from the repo root.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/fleurs/de data/fleurs/en data/speech_commands
B=https://huggingface.co/datasets/google/fleurs/resolve/main/data
for l in de_de:de en_us:en; do c=${l%%:*}; d=data/fleurs/${l##*:}
  [ -f $d/test.tar.gz ] || curl -sL -o $d/test.tar.gz $B/$c/audio/test.tar.gz
  [ -f $d/test.tsv ] || curl -sL -o $d/test.tsv $B/$c/test.tsv
done
[ -f data/speech_commands/test.tar.gz ] || curl -sL -o data/speech_commands/test.tar.gz http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz
# DEMAND noise (CC BY 4.0): kitchen and cafeteria, 16 kHz
mkdir -p data/demand
for n in DKITCHEN PCAFETER; do
  [ -f data/demand/${n}_16k.zip ] || curl -sL -o data/demand/${n}_16k.zip "https://zenodo.org/records/1227121/files/${n}_16k.zip?download=1"
  [ -d data/demand/$n ] || unzip -o -q data/demand/${n}_16k.zip -d data/demand/$n
done
for l in de en; do [ -d data/fleurs/$l/wav ] || { mkdir -p data/fleurs/$l/wav; tar xzf data/fleurs/$l/test.tar.gz -C data/fleurs/$l/wav; }; done
[ -d data/speech_commands/test ] || { mkdir -p data/speech_commands/test; tar xzf data/speech_commands/test.tar.gz -C data/speech_commands/test; }
