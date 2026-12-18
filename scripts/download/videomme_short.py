"""Fetch only the Video-MME videos of the chosen durations (default: short, 300 videos) from the 20 chunked zips on
Hugging Face by HTTP range requests, instead of downloading all 101 GB. Reads the central directory of each zip and
then the local entries of the wanted files. The videos are sorted by name across the zips, so every zip holds some.

python scripts/download/videomme_short.py --ann $R/data/external/videomme/annotations.json --out $R/data/external/videomme/data"""
import argparse
import json
import struct
import urllib.request
import zlib
from pathlib import Path

BASE = "https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/main/videos_chunked_{:02d}.zip"


def rng(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def entries(url):
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    tail = rng(url, size - 65536, size - 1)
    k = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[k + 12:k + 20])
    if 0xFFFFFFFF in (cd_size, cd_off):
        j = tail.rfind(b"PK\x06\x06")
        cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    p = 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        off, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hlen // 8), extra[q + 4:q + 4 + 8 * (hlen // 8)]))
                if usize == 0xFFFFFFFF:
                    usize = vals.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = vals.pop(0)
                if off == 0xFFFFFFFF:
                    off = vals.pop(0)
            q += 4 + hlen
        yield name, method, csize, off
        p += 46 + nlen + elen + clen


def fetch(url, method, csize, off, dst):
    head = rng(url, off, off + 29)
    nlen, elen = struct.unpack("<HH", head[26:30])
    start = off + 30 + nlen + elen
    data = rng(url, start, start + csize - 1)
    if method == 8:
        data = zlib.decompress(data, -15)
    elif method != 0:
        raise ValueError(f"compression method {method}")
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="annotations.json written from the parquet, or the parquet itself")
    ap.add_argument("--out", required=True)
    ap.add_argument("--durations", nargs="+", default=["short"])
    ap.add_argument("--chunks", type=int, default=20)
    args = ap.parse_args()
    if args.ann.endswith(".parquet"):
        import pandas as pd
        rows = pd.read_parquet(args.ann).to_dict("records")
    else:
        rows = json.load(open(args.ann))
    want = {r["videoID"] for r in rows if r["duration"] in args.durations}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in out.glob("*.mp4")}
    print(f"{len(want)} videos wanted, {len(want & have)} present", flush=True)
    for i in range(1, args.chunks + 1):
        url = BASE.format(i)
        for name, method, csize, off in entries(url):
            stem = name.split("/")[-1].rsplit(".", 1)[0]
            if stem in want and stem not in have:
                fetch(url, method, csize, off, out / f"{stem}.mp4")
                have.add(stem)
        print(f"chunk {i}: {len(want & have)}/{len(want)}", flush=True)
    missing = sorted(want - have)
    print(f"missing {len(missing)}: {missing[:10]}")


if __name__ == "__main__":
    main()
