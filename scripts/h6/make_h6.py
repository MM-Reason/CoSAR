"""H6 human reference (Appendix E): samples the items, renders the clips the models receive (same window, same mixed
audio) and writes the participant lists of a Latin square.

Sample: 3 (group, timing) units per family x query timing of test_sub (7 x 3 x 3 = 63 units, every member of the
group), 30 natural items (5 per family x timing of test_natural), 3 practice items from dev. Every unit and natural
item comes from a different video. Member k of unit u goes to list (k + o_u) mod L with a random offset o_u, so a
participant answers at most one member of a group and sees every video at most once; natural items are dealt to the
lists in turn. Participants P01..P(2L) get list ((i-1) mod L) + 1 and slot ((i-1) // L) + 1; the two slots of all
lists form two composite annotators, each of which answers every member of every unit (needed for GAcc).

python scripts/h6/make_h6.py --config configs/main/minicpmo45_zeroshot.yaml --out $R/h6 \\
    --set data.bench_out=bench/out/v3_full
The video pauses when the question appears and resumes on a key press, so reading time does not count toward the
answer time, as under the paused clock of the tables (--no_pause: real clock).
writes <out>/page/ (served to participants: index.html, clips/, lists/, practice.json, assignments.json, config.json) and
<out>/key.jsonl (answers and timing of every row; not served). Rerunning skips clips that exist."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from cosar.data.groups import render_meta  # noqa: E402
from cosar.data.media import SR  # noqa: E402
from cosar.data.stream import StreamBuilder  # noqa: E402
from cosar.eval.savr import build_media, load_items  # noqa: E402
from cosar.models.build import load_table  # noqa: E402
from cosar.paths import BENCH_RENDER, FFMPEG, resolve  # noqa: E402
from cosar.utils.config import load_config  # noqa: E402

FAMILIES = ("F1", "F2", "F3", "F4", "F6", "F7", "F8")
TIMINGS = ("retrospective", "realtime", "forward")
KEY_FIELDS = ("gid", "family", "k", "timing", "tau_q", "tau_ev", "tau_arr", "answer", "onscreen", "none_letter", "lag",
              "n_amb", "class_heldout", "t_start", "t_end")


def units_of(items):
    """(gid, timing) -> member items, only where every member of the group has this timing."""
    by = defaultdict(list)
    for it in items:
        by[(it.gid, it.timing)].append(it)
    return {u: sorted(v, key=lambda x: x.k) for u, v in by.items() if len(v) == len(v[0].group.members)}


def sample(units, fams, per_cell, used_videos, rng):
    cells = defaultdict(list)
    for (gid, timing), ms in units.items():
        cells[(ms[0].family, timing)].append((gid, timing))
    out = []
    for cell in [(f, t) for f in fams for t in TIMINGS]:
        cand = sorted(cells.get(cell, []))
        rng.shuffle(cand)
        n = 0
        for u in cand:
            vid = units[u][0].group.video_id
            if vid in used_videos:
                continue
            out.append(u)
            used_videos.add(vid)
            n += 1
            if n == per_cell:
                break
        if n < per_cell:
            print(f"cell {cell}: only {n} units with unused videos", flush=True)
    return out


def uid_of(it, salt):
    return hashlib.sha1(f"{salt}|{it.key()}".encode()).hexdigest()[:10]


def write_wav(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def render(builder, media, it, out):
    if out.exists():
        return
    tmp = out.with_suffix(".wav")
    write_wav(tmp, builder.member_audio(it, it.t_start, it.t_end))
    src = media.path(it.group.video_id)
    cmd = [FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{it.t_start:.3f}", "-t", f"{it.t_end - it.t_start:.3f}",
           "-i", str(src), "-i", str(tmp), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
           str(out)]
    subprocess.run(cmd, check=True)
    tmp.unlink()


def public(it, uid):
    return dict(uid=uid, clip=f"clips/{uid}.mp4", t_q=round(it.tau_q - it.t_start, 3), duration=round(it.t_end - it.t_start, 3),
                question=it.question, options=list(it.options))


def key_row(it, uid, part, lst):
    row = {f: getattr(it, f) for f in KEY_FIELDS}
    row["answer_true"] = row.pop("answer")
    row.update(uid=uid, part=part, list=lst, video_id=it.group.video_id, n_options=len(it.options))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default="test_sub")
    ap.add_argument("--natural_pool", default="test_natural")
    ap.add_argument("--practice_pool", default="dev")
    ap.add_argument("--per_cell", type=int, default=3)
    ap.add_argument("--natural_per_cell", type=int, default=5)
    ap.add_argument("--lists", type=int, default=4)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="sample and write the key and lists, render nothing")
    ap.add_argument("--no_pause", action="store_true",
                    help="real clock: the video keeps playing while the question is read (default: it pauses, as the "
                         "paused clock of the tables)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    table = load_table(cfg)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    page = out / "page"
    (page / "clips").mkdir(parents=True, exist_ok=True)
    (page / "lists").mkdir(exist_ok=True)
    used = set()
    nat = units_of(load_items(cfg, args.natural_pool, table=table))
    nat_units = sample(nat, ("F1", "F3"), args.natural_per_cell, used, rng)
    ctl = units_of(load_items(cfg, args.pool, table=table))
    ctl_units = sample(ctl, FAMILIES, args.per_cell, used, rng)
    dev = units_of(load_items(cfg, args.practice_pool, table=table))
    prac_units = sample({u: m for u, m in dev.items() if m[0].family in ("F1", "F3", "F7")}, ("F1", "F3", "F7"), 1,
                        set(used), rng)[:3]
    lists = defaultdict(list)
    key, todo = [], []
    for u in ctl_units:
        off = int(rng.integers(args.lists))
        for it in ctl[u]:
            uid = uid_of(it, args.seed)
            lst = (it.k + off) % args.lists + 1
            lists[lst].append(public(it, uid))
            key.append(key_row(it, uid, "controlled", lst))
            todo.append((it, uid))
    for j, u in enumerate(nat_units):
        it = nat[u][0]
        uid = uid_of(it, args.seed)
        lst = j % args.lists + 1
        lists[lst].append(public(it, uid))
        key.append(key_row(it, uid, "natural", lst))
        todo.append((it, uid))
    practice = []
    for u in prac_units:
        it = dev[u][0]
        uid = "p" + uid_of(it, args.seed)[:9]
        practice.append(dict(public(it, uid), answer=it.answer))
        todo.append((it, uid))
    for lst, its in lists.items():
        json.dump(its, open(page / "lists" / f"list{lst}.json", "w"), indent=1, ensure_ascii=False)
    json.dump(practice, open(page / "practice.json", "w"), indent=1, ensure_ascii=False)
    n_p = args.lists * args.slots
    json.dump({f"P{i:02d}": dict(list=(i - 1) % args.lists + 1, slot=(i - 1) // args.lists + 1) for i in range(1, n_p + 1)},
              open(page / "assignments.json", "w"), indent=1)
    with open(out / "key.jsonl", "w") as f:
        for r in key:
            f.write(json.dumps(r, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    shutil.copy(Path(__file__).with_name("page") / "index.html", page / "index.html")
    json.dump(dict(pause_at_question=not args.no_pause, seed=args.seed), open(page / "config.json", "w"))
    secs = {l: sum(x["duration"] for x in its) for l, its in lists.items()}
    print(json.dumps(dict(controlled_units=len(ctl_units), controlled_rows=sum(r["part"] == "controlled" for r in key),
                          natural=len(nat_units), practice=len(practice),
                          per_list={l: len(v) for l, v in sorted(lists.items())},
                          minutes_per_list={l: round(s / 60, 1) for l, s in sorted(secs.items())})), flush=True)
    if args.dry:
        return
    media = build_media(cfg)
    builder = StreamBuilder(media, table, chunk_s=cfg.get("stream", {}).get("chunk_s", 0.5),
                            render_meta_fn=lambda g: render_meta(g, resolve(cfg.get("data", {}).get("render_root") or BENCH_RENDER)))
    for i, (it, uid) in enumerate(todo):
        render(builder, media, it, page / "clips" / f"{uid}.mp4")
        if i % 20 == 0:
            print(f"rendered {i + 1}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
