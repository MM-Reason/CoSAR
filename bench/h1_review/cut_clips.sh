#!/bin/bash
# Run on the video node (test videos are node-local there; export R): cut the review clips listed in segments.txt and re-encode them to
# H.264 + AAC, which browsers play (the stored low-resolution videos are MPEG-4 part 2). About 2 min for 215 clips.
#   bash bench/h1_review/cut_clips.sh bench/h1_review/segments.txt $R/savr/h1_clips
SEG=$1; OUT=${2:-${R:?export R}/savr/h1_clips}; SRC=$R/savr/epic_lowres
mkdir -p $OUT
cut1() {
  /usr/bin/ffmpeg -nostdin -loglevel error -y -ss $3 -i $SRC/$2.mp4 -t $4 -map 0:v:0 -map 0:a:0 -c:v libx264 -preset veryfast \
    -crf 26 -pix_fmt yuv420p -c:a aac -b:a 64k -movflags +faststart $OUT/$1.mp4 && echo ok || echo "FAIL $1"
}
export -f cut1; export SRC OUT
xargs -P 12 -L 1 bash -c 'cut1 "$@"' _ < $SEG | sort | uniq -c
du -sh $OUT
