#!/usr/bin/env bash
# DATA_ROOT=$R/data bash download_external.sh <name|all>
# names: dave mmabench avhbench phostream streamingbench_omni dailyomni worldsense videomme
# (avconfusebench has an adapter but is not part of `all`: its videos are not public)
# Needs: hf (huggingface_hub CLI), git, unzip, tar, python with pandas/pyarrow, yt-dlp and ffmpeg for mmabench.
# File names and fields were checked against the public releases on 2026-12-17 (annotation files only).
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT}"
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
EXT="$DATA_ROOT/external"
PY="${PYTHON:-python}"

hfdl() { hf download "$1" --repo-type dataset --local-dir "$2" "${@:3}"; }

dl_avtrace() {
  # No public release found (arXiv 2609.19991). Place <split>.jsonl (train/dev/test) and videos/ by hand.
  mkdir -p "$EXT/avtrace"
  echo "avtrace: no public release known; copy train.jsonl dev.jsonl test.jsonl and media to $EXT/avtrace" >&2
}

dl_dave() {
  # Annotation json + media zips (the HF loading script needs datasets==3.6.0, so it is not used).
  local d="$EXT/dave"; mkdir -p "$d"
  hfdl gorjanradevski/dave "$d" --include "epic.json" "epic.zip" "ego4d.json" "ego4d.zip"
  (cd "$d" && unzip -q -n epic.zip && unzip -q -n ego4d.zip)
  # EPIC items on videos of our training pool are flagged and left out of the clean DAVE numbers.
  awk '{print $1}' "$REPO/bench/cluster/fetch_list_train.txt" > "$d/exclude_videos.txt"
  ls "$d/epic_files" | head -2 >&2
}

dl_mmabench() {
  # Annotations only; videos are cut from YouTube by prepare_mma.py (needs yt-dlp and network access to YouTube).
  local d="$EXT/mmabench"; mkdir -p "$d"
  hfdl dghadiya/MMA-Bench "$d" --include "mma_bench_va_alignment.jsonl"
  "$PY" "$REPO/scripts/download/prepare_mma.py" --root "$d" --workers 4
}

dl_avconfusebench() {
  # Not part of `all`. Task 1 json from the repo; the videos are not public: obtain them from the authors and put them in confused_video/.
  local d="$EXT/avconfusebench"; mkdir -p "$d"
  git clone --depth 1 https://github.com/rikeilong/AVConfusion "$d/code"
  find "$d/code" -name 'avconfusebench_test_m1.json' -exec cp {} "$d/" \;
  echo "avconfusebench: videos must be obtained from the authors; put them in $d/confused_video/<video_id>.mp4" >&2
}

dl_avhbench() {
  # Release: two Google Drive links in https://github.com/kaist-ami/AVHBench (QA json about 1.1 MB, video zip).
  local d="$EXT/avhbench"; mkdir -p "$d/videos"
  echo "avhbench: download both Drive files from the README; save the QA json as $d/AVHBench_text.json and unzip the videos so that $d/videos/<video_id>.mp4 exists" >&2
}

dl_phostream() {
  local d="$EXT/phostream"; mkdir -p "$d/videos"
  git clone --depth 1 https://github.com/Lucky-Lance/PhoStream "$d/code"
  mkdir -p "$d/dataset" && cp "$d/code/dataset/phostream_annotations.json" "$d/dataset/"
  hfdl lucky-lance/PhoStream "$d/hf"
  for f in "$d"/hf/*.tar.gz "$d"/hf/*/*.tar.gz; do [ -f "$f" ] && tar -xzf "$f" -C "$d/videos"; done
  # the tars unpack to <name>_2fps/; the symlinks make videos/<video_path> of the annotation resolve
  (cd "$d" && "$PY" code/setup_symlinks.py --video-root videos)
}

dl_streamingbench_omni() {
  local d="$EXT/streamingbench_omni"; mkdir -p "$d/videos" "$d/zips"
  hfdl mjuicem/StreamingBench "$d/hf" --include "StreamingBench/Omni_Source_Understanding.csv" \
    "Emotion Recognition.zip" "Scene Understanding_1-25.zip" "Scene Understanding_26-50.zip" \
    "Source Discrimination.zip" "Multimodal Alignment.zip"
  cp "$d/hf/StreamingBench/Omni_Source_Understanding.csv" "$d/"
  # flatten <zip>/.../sample_N/<file>.mp4 to videos/sample_N_<zip name with spaces as underscores>.mp4 (move_video.py)
  "$PY" - "$d" <<'PYEOF'
import sys, zipfile, re
from pathlib import Path
d = Path(sys.argv[1])
for z in sorted(Path(d, "hf").rglob("*.zip")):
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            # as move_video.py: <task folder>/sample_N/<file>.mp4 -> sample_N_<task folder with underscores>.mp4
            m = re.search(r"(?:^|/)([^/]+)/sample_(\d+)/[^/]+\.mp4$", name)
            if not m or "__MACOSX" in name:
                continue
            tag = m.group(1).replace(" ", "_")
            dst = d / "videos" / f"sample_{m.group(2)}_{tag}.mp4"
            if not dst.exists():
                with zf.open(name) as src, open(dst, "wb") as out:
                    out.write(src.read())
print(len(list((d / "videos").glob("*.mp4"))), "videos")
PYEOF
}

dl_dailyomni() {
  local d="$EXT/dailyomni"; mkdir -p "$d"
  hfdl liarliar/Daily-Omni "$d" --include "qa.json" "Videos.tar"
  tar -xf "$d/Videos.tar" -C "$d"
}

dl_worldsense() {
  local d="$EXT/worldsense"; mkdir -p "$d/videos"
  hfdl honglyhly/WorldSense "$d"   # gated dataset: accept the terms on the HF page and run `hf auth login` first
  for z in "$d"/worldsense_videos_*.zip; do unzip -q -n "$z" -d "$d/videos"; done
  unzip -q -n "$d/worldsense_subtitles.zip" -d "$d/subtitles" || true
}

dl_videomme() {
  # Only the short subset: 300 videos fetched from the 20 zips by range requests, not the 101 GB of zips.
  local d="$EXT/videomme"; mkdir -p "$d/data"
  hfdl lmms-lab/Video-MME "$d/hf" --include "videomme/test-00000-of-00001.parquet"
  "$PY" - "$d" <<'PYEOF'
import sys
import pandas as pd
d = sys.argv[1]
pd.read_parquet(d + "/hf/videomme/test-00000-of-00001.parquet").to_json(d + "/annotations.json", orient="records")
PYEOF
  "$PY" "$REPO/scripts/download/videomme_short.py" --ann "$d/annotations.json" --out "$d/data"
}

main() {
  local all=(dave mmabench avhbench phostream streamingbench_omni dailyomni worldsense videomme)
  local targets=("$@")
  [ "${targets[0]:-all}" = all ] && targets=("${all[@]}")
  for t in "${targets[@]}"; do
    echo "== $t" >&2
    "dl_$t"
  done
}
main "${@:-all}"
