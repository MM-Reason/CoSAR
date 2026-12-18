#!/bin/zsh
# Rebuilds SAVR-Bench v3 on the 51 local low-res EPIC videos (bench/out/v3_local). About 10 min; steps 3 and 4 call
# GPT via the OpenAI-compatible endpoint named in SAVR_ENV_FILE (cached in out/v3_local/*_cache.jsonl, so reruns cost nothing).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
SK=${SK:-$PY}
V="--videos_from ${VIDEO_DIRS:-data/videos_lowres}"
HELD="stir / mix / whisk,slide object,metal / wood collision,cut / chop"
[ -f bench/out/partition.json ] || $PY bench/step6_partition.py
mkdir -p bench/out/v3_local/step2
$PY bench/step2_groups.py --pool train --exclude_classes "$HELD" --out_dir bench/out/v3_local/step2 ${=V} > bench/out/v3_local/step2/build_train.log 2>&1
$PY bench/step2_groups.py --pool dev --out_dir bench/out/v3_local/step2 ${=V} > bench/out/v3_local/step2/build_dev.log 2>&1
$PY bench/step2_groups.py --pool test --out_dir bench/out/v3_local/step2 ${=V} > bench/out/v3_local/step2/build_test.log 2>&1
$PY bench/step5_query_times.py --in_dir bench/out/v3_local/step2 --out_dir bench/out/v3_local
$PY bench/step6_partition.py --apply bench/out/v3_local
$PY bench/step3_paraphrase.py --dir bench/out/v3_local
(cd bench && $SK step4_probes.py --dir out/v3_local)
(cd bench && $SK step7_release.py --dir out/v3_local)
