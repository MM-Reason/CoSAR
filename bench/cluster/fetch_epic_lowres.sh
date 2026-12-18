#!/bin/bash
# Download EPIC-KITCHENS videos on a compute node and keep only the low-res copy used by the benchmark
# (640x360, 10 fps mpeg4, 16 kHz mono AAC; same as data/v2 and data/v4 in the repository). The source file is deleted after a
# successful transcode, so storage is about 0.5 GB per hour of video. Skips finished videos; resumes partial downloads.
#   bash fetch_epic_lowres.sh <list> [parallel=2]
# list lines: <video_id> <pool> <duration_s> <url1> [url2 ...]
W=${W:-${R:?export R=<node-local fast disk with conda_envs, checkpoints, savr, data>}/savr}
OUT=$W/epic_lowres
SRC=$W/epic_src_tmp
mkdir -p $OUT $SRC $W/logs
one() {
  vid=$1; pool=$2; dur=$3; shift 3
  out=$OUT/$vid.mp4
  [ -s "$out" ] && { echo "$vid skip"; return; }
  src=$SRC/$vid.MP4
  ok=0
  for u in "$@"; do
    code=$(curl -s -o /dev/null -I -w "%{http_code}" "$u")
    [ "$code" = "200" ] || continue
    t0=$(date +%s)
    curl -sSfL --retry 8 --retry-delay 20 -C - -o "$src" "$u" && ok=1
    t1=$(date +%s)
    break
  done
  [ $ok = 1 ] || { echo "$vid FAIL download"; return; }
  mb=$(( $(stat -c %s "$src") / 1048576 ))
  ffmpeg -nostdin -loglevel error -y -threads 6 -i "$src" -map 0:v:0 -map 0:a:0 -vf scale=640:-2,fps=10 -c:v mpeg4 -q:v 3 \
    -c:a aac -ac 1 -ar 16000 -write_tmcd 0 -map_metadata -1 "$OUT/$vid.part.mp4" || { echo "$vid FAIL transcode"; return; }
  d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT/$vid.part.mp4")
  if awk -v a="$d" -v b="$dur" 'BEGIN{exit !((a-b)^2 < 2.25)}'; then
    mv "$OUT/$vid.part.mp4" "$out"; rm -f "$src"
    echo "$vid ok pool=$pool dur=$d src_mb=$mb dl_s=$((t1-t0)) $(date +%H:%M:%S)"
  else
    echo "$vid FAIL duration $d vs $dur"
  fi
}
export -f one
export OUT SRC
xargs -P "${2:-2}" -L 1 bash -c 'one "$@"' _ < "$1"
echo "ALL DONE $(date)"
