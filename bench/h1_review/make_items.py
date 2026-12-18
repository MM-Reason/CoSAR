"""H1/H2/H5 review material (gist v9, human checks): every natural test item (H1 labels, H2 evidence time) and a
stratified sample of 50 accepted paraphrases (H5). Writes items.json, h5_items.json and segments.txt (one line per
clip: gid video_id start duration) for cut_clips.sh on the node that holds the test videos.

  python bench/h1_review/make_items.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "coupling_estimation"))
from coupling_lib import load  # noqa: E402

REL = ROOT / "bench/out/v3_full/release"
NONE = "none of the visible actions"
MIN_LEN, MAX_LEN, N_BATCH, N_H5 = 10.0, 45.0, 3, 50


def segment(g, m, rows, dur):
    ev = m["events"][0]
    t, te = ev["t"], ev["e"]
    if g["family"] == "F1":
        near = [r for r in rows if abs(r["s"] - t) <= 8]
        lo = min([t] + [r["s"] for r in near]) - 2
        hi = max([te] + [min(r["e"], t + 8) for r in near]) + 3
    else:
        A = rows[0]
        lo, hi = min(t, A["s"]) - 3, max(te, A["e"]) + 3
        if hi - lo > MAX_LEN:
            lab = m["label"]
            if lab == "after it ended":
                lo = A["e"] - 15
            elif lab == "before it started":
                hi = A["s"] + 15
            else:
                lo, hi = t - MAX_LEN / 2, t + MAX_LEN / 2
    if hi - lo < MIN_LEN:
        mid = (lo + hi) / 2
        lo, hi = mid - MIN_LEN / 2, mid + MIN_LEN / 2
    lo, hi = max(lo, 0.0), min(hi, dur)
    return round(lo, 2), round(hi, 2)


def main():
    A, _, dur, _, _ = load(ROOT / "data/raw")
    byA = {v: g for v, g in A.groupby("video_id")}
    gs = [json.loads(l) for l in open(REL / "savr_test_natural.jsonl")]
    rng = np.random.default_rng(0)
    order = defaultdict(list)
    for g in gs:
        order[g["family"]].append(g)
    for f in order:
        order[f] = [order[f][i] for i in rng.permutation(len(order[f]))]
    seq = []
    for f in order:
        n = len(order[f])
        seq += [((k + 0.5) / n, g) for k, g in enumerate(order[f])]
    seq = [g for _, g in sorted(seq, key=lambda x: x[0])]
    items, seg_lines = [], []
    for idx, g in enumerate(seq, 1):
        m = g["members"][0]
        c0, c1 = g["clip"]
        ga = byA[g["video_id"]]
        ov = ga[(ga.e > c0) & (ga.s < c1)]

        def row(n, role):
            r = ov[ov.narration.str.strip() == n.strip()].iloc[0]
            return dict(narration=n, s=float(r.s), e=float(r.e), role=role)

        if g["family"] == "F1":
            rows = [row(o, "answer" if o == m["label"] else "option") for o in g["options"] if o != NONE]
        else:
            rows = [row(g["action"], "anchor")]
        lo, hi = segment(g, m, rows, float(dur[g["video_id"]]))
        named = {r["narration"] for r in rows}
        others = ga[(ga.e > lo) & (ga.s < hi) & ~ga.narration.str.strip().isin(named)]
        rows += [dict(narration=r.narration, s=float(r.s), e=float(r.e), role="other") for r in others.itertuples()]
        ev = m["events"][0]
        rel = lambda x: round(x - lo, 2)
        items.append(dict(idx=idx, batch=1 + (idx - 1) * N_BATCH // len(seq), gid=g["gid"], family=g["family"],
                          video_id=g["video_id"], seg_start=lo, seg_len=round(hi - lo, 2), clip=f"clips/{g['gid']}.mp4",
                          question=g["question"], options=g["options"], answer=m["answer"], label=m["label"],
                          sound=dict(cls=ev["cls"], s=rel(ev["t"]), e=rel(ev["e"])),
                          actions=[dict(r, s=rel(r["s"]), e=rel(r["e"])) for r in sorted(rows, key=lambda r: r["s"])],
                          tau_ev=rel(m["tau_ev"]), eta=m.get("eta"), video_time=f"{int(ev['t'] // 60)}:{ev['t'] % 60:04.1f}"))
        seg_lines.append(f"{g['gid']} {g['video_id']} {lo:.2f} {hi - lo:.2f}")
    json.dump(items, open(HERE / "items.json", "w"), indent=1)
    (HERE / "segments.txt").write_text("\n".join(seg_lines) + "\n")

    pool = defaultdict(list)
    for name, natural in (("savr_test.jsonl", False), ("savr_test_natural.jsonl", True)):
        for l in open(REL / name):
            g = json.loads(l)
            fam = ("n" if natural else "") + g["family"]
            for form, tq, opts, ps in (("past", g["question"], g["options"], g.get("paraphrases") or []),
                                       ("present", g.get("question_stream"), g.get("options_stream"), g.get("paraphrases_stream") or [])):
                for p in ps:
                    pool[fam].append((form, tq, tuple(opts), p, g["gid"]))
    fams = sorted(pool)
    per = {f: N_H5 // len(fams) + (k < N_H5 % len(fams)) for k, f in enumerate(fams)}
    h5, seen = [], set()
    for f in fams:
        cand = pool[f]
        took = 0
        for i in rng.permutation(len(cand)):
            form, tq, opts, p, gid = cand[i]
            if (tq, p) in seen or tq in {x["template"] for x in h5}:
                continue
            seen.add((tq, p))
            h5.append(dict(family=f, form=form, template=tq, options=list(opts), paraphrase=p, gid=gid))
            took += 1
            if took == per[f]:
                break
    h5 = [h5[i] for i in rng.permutation(len(h5))]
    for k, x in enumerate(h5, 1):
        x["idx"] = k
    json.dump(h5, open(HERE / "h5_items.json", "w"), indent=1)
    lens = np.array([it["seg_len"] for it in items])
    print(f"H1/H2 items {len(items)} (batches {[sum(it['batch'] == b for it in items) for b in range(1, N_BATCH + 1)]}), "
          f"clip length median {np.median(lens):.1f} s, max {lens.max():.1f} s, total {lens.sum() / 60:.1f} min; "
          f"H5 items {len(h5)} over {per}")


if __name__ == "__main__":
    main()
