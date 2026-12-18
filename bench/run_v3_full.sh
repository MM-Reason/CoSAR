#!/bin/zsh
# Rebuilds SAVR-Bench v3 on every low-res EPIC video on a compute node (bench/out/v3_full). The steps need only the video ids
# (bench/out/v3_full/videos_eval.txt, from `ls $R/savr/epic_lowres` on that server), so they run locally; the
# GPT caches of v3_local are reused.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
SK=${SK:-$PY}
O=bench/out/v3_full
V="--videos_list $O/videos_eval.txt"
HELD="stir / mix / whisk,slide object,metal / wood collision,cut / chop"
mkdir -p $O/step2
for c in paraphrase_cache.jsonl text_probe_cache.jsonl; do [ -f $O/$c ] || cp bench/out/v3_local/$c $O/$c; done
$PY bench/step2_groups.py --pool train --exclude_classes "$HELD" --out_dir $O/step2 ${=V} > $O/step2/build_train.log 2>&1
$PY bench/step2_groups.py --pool dev --out_dir $O/step2 ${=V} > $O/step2/build_dev.log 2>&1
$PY bench/step2_groups.py --pool test --out_dir $O/step2 ${=V} > $O/step2/build_test.log 2>&1
$PY bench/step5_query_times.py --in_dir $O/step2 --out_dir $O
$PY bench/step6_partition.py --apply $O
$PY bench/step3_paraphrase.py --dir $O
(cd bench && $SK step4_probes.py --dir out/v3_full)
(cd bench && $SK step7_release.py --dir out/v3_full)
