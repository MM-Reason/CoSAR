#!/bin/zsh
# Builds the train pool only (default bench/out/v3_train) from the train videos that are on the video node; the test and dev
# release in bench/out/v3_full stays frozen. Needs $O/videos_train.txt (one train video id per line). Runs locally
# (only video ids are needed; step 3 calls GPT through the API endpoint and reuses the v3_full cache).
#   O=bench/out/v3_train zsh bench/run_v3_train.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
SK=${SK:-$PY}
O=${O:-bench/out/v3_train}
HELD="stir / mix / whisk,slide object,metal / wood collision,cut / chop"
[ -s $O/videos_train.txt ] || { echo "missing $O/videos_train.txt"; exit 1; }
mkdir -p $O/step2
for c in paraphrase_cache.jsonl text_probe_cache.jsonl; do [ -f $O/$c ] || cp bench/out/v3_full/$c $O/$c; done
$PY bench/step2_groups.py --pool train --exclude_classes "$HELD" --out_dir $O/step2 --videos_list $O/videos_train.txt > $O/step2/build_train.log 2>&1
$PY bench/step5_query_times.py --in_dir $O/step2 --out_dir $O
$PY bench/step6_partition.py --apply $O
$PY bench/step3_paraphrase.py --dir $O
$SK bench/step4_probes.py --dir $O --no_text
$SK bench/step7_release.py --dir $O
echo "train release: $O/release/savr_train.jsonl"
