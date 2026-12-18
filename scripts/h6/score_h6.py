"""Scores H6: human answers in the row format of cosar.eval (one row per member and query timing) and the models on
the same rows, with the metrics of cosar/eval/metrics.py. GAcc needs every member of a (group, timing) unit; the
participants of one slot (P01-P04 for slot 1 with four lists) together answer every member once, so each slot forms
a composite annotator, and the human value is the mean over composites. Intervals resample units (group and timing)
1,000 times, with the same resamples for humans and models, which also gives the paired difference human - model.

python scripts/h6/score_h6.py --root $R/h6 \\
    --model zeroshot=runs/minicpmo45_zeroshot/eval/test_sub/immediate.jsonl,runs/minicpmo45_zeroshot/eval/test_natural/immediate.jsonl \\
    --model cosar=runs/minicpmo45_cosar/eval/test_sub/cha.jsonl,runs/minicpmo45_cosar/eval/test_natural/cha.jsonl \\
    --out $R/h6/return
writes E19-a.csv (metrics), E19-b.csv (participants), E19-c.csv (paired differences), E19-d.csv (agreement, flags)."""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from cosar.eval import metrics as M  # noqa: E402
from cosar.utils.io import read_jsonl  # noqa: E402

METRICS = ("Acc", "GAcc", "PR", "TWAq", "TWAq_rt", "TWA", "latency_s")
TIMING_TAG = {"retrospective": "retro", "realtime": "rt", "forward": "fwd"}


def human_rows(root, key):
    rows, people = [], {}
    assign = json.load(open(root / "page" / "assignments.json"))
    for p in sorted((root / "responses").glob("P*.csv")):
        pid = p.stem
        rt_file = root / "responses" / f"{pid}_rt.json"
        rts = json.load(open(rt_file))["rts"] if rt_file.exists() else []
        rt = statistics.median(rts[2:] or rts) / 1000 if rts else 0.0
        people[pid] = dict(assign[pid], rt_median_ms=round(rt * 1000), n_rt=len(rts))
        for r in csv.DictReader(open(p)):
            if r["practice"] in ("true", "True", "1") or r["uid"] not in key:
                continue
            k = key[r["uid"]]
            forced = int(r["forced"])
            tau = k["t_end"] if forced else k["t_start"] + float(r["t_rel"])
            shown = k["t_start"] + float(r["shown_at"])
            tau_rt = tau if forced else max(tau - rt, shown, k["tau_q"])
            rows.append(dict(k, answer_pred=r["answer"], tau=tau, tau_rt=tau_rt, correct=r["answer"] == k["answer_true"],
                             pid=pid, slot=assign[pid]["slot"], forced=forced, shown_delay=shown - k["tau_q"],
                             flag_audio=int(r["flag_audio"] or 0), flag_ambiguous=int(r["flag_ambiguous"] or 0),
                             stalls=int(r["stalls"] or 0), hidden=int(r["hidden"] or 0), controller="human", clock="real"))
    return rows, people


def unit(r):
    return (r["gid"], r["timing"])


def summarize(rows, sizes):
    if not rows:
        return {m: float("nan") for m in METRICS} | {"n": 0}
    rt_rows = [dict(r, tau=r.get("tau_rt", r["tau"])) for r in rows]
    return dict(n=len(rows), Acc=M.acc(rows), GAcc=M.gacc(rows, sizes), PR=M.premature_rate(rows), TWAq=M.twa_q(rows),
                TWAq_rt=M.twa_q(rt_rows) if "tau_rt" in rows[0] else float("nan"), TWA=M.twa(rows),
                latency_s=M.mean_latency(rows))


def subject_value(groups, units, sizes):
    """groups: list of row lists (one per composite annotator or a single model); mean over them."""
    vals = [summarize([r for u in units for r in g.get(u, [])], sizes) for g in groups]
    return {m: float(np.nanmean([v[m] for v in vals])) if vals else float("nan") for m in METRICS} | {
        "n": int(np.mean([v["n"] for v in vals])) if vals else 0}


def resample(groups, units, sizes, rng):
    pick = [units[i] for i in rng.integers(len(units), size=len(units))]
    out_groups, out_sizes = [], {}
    for g in groups:
        rs = []
        for j, u in enumerate(pick):
            for r in g.get(u, []):
                rs.append(dict(r, gid=f"{r['gid']}#{j}"))
            out_sizes[f"{u[0]}#{j}"] = sizes.get(u[0])
        out_groups.append(rs)
    return out_groups, out_sizes


def by_unit(rows):
    d = defaultdict(list)
    for r in rows:
        d[unit(r)].append(r)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", action="append", default=[], help="label=pred1.jsonl[,pred2.jsonl] (test_sub and natural)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keyrows = read_jsonl(root / "key.jsonl")
    key = {r["uid"]: r for r in keyrows}
    unit_size = defaultdict(int)
    for r in keyrows:
        unit_size[unit(r)] += 1
    sizes = {g: n for (g, t), n in unit_size.items()}
    hrows, people = human_rows(root, key)
    slots = sorted({p["slot"] for p in people.values()})
    want = {(r["gid"], r["k"], r["timing"]): r for r in keyrows}
    subjects = {}
    for s in slots:
        subjects[f"human_slot{s}"] = [by_unit([r for r in hrows if r["slot"] == s])]
    subjects["human"] = [g[0] for name, g in subjects.items() if name.startswith("human_slot")]
    for spec in args.model:
        label, paths = spec.split("=", 1)
        rows = []
        for p in paths.split(","):
            for r in read_jsonl(p):
                kk = (r["gid"], r["k"], r["timing"])
                if kk in want:
                    rows.append(dict(r, part=want[kk]["part"]))
        subjects[label] = [by_unit(rows)]
        print(f"{label}: {len(rows)} of {len(want)} rows found", flush=True)
    rng_seed = 0
    a_rows, c_rows = [], []
    for part in ("controlled", "natural"):
        for tim in ("all",) + tuple(TIMING_TAG):
            units = sorted({unit(r) for r in keyrows if r["part"] == part and (tim == "all" or r["timing"] == tim)})
            if not units:
                continue
            point = {name: subject_value(g, units, sizes) for name, g in subjects.items()}
            boots = defaultdict(lambda: defaultdict(list))
            rng = np.random.default_rng(rng_seed)
            for _ in range(args.boot):
                state = rng.bit_generator.state
                for name, g in subjects.items():
                    rng.bit_generator.state = state
                    rg, rs = resample(g, units, sizes, rng)
                    v = subject_value([by_unit(x) for x in rg], sorted({unit(r) for x in rg for r in x}), rs)
                    for m in METRICS:
                        boots[name][m].append(v[m])
            for name in subjects:
                row = dict(subject=name, part=part, timing=tim, n=point[name]["n"])
                for m in METRICS:
                    row[m] = point[name][m]
                    b = np.array(boots[name][m], float)
                    b = b[~np.isnan(b)]
                    row[f"{m}_lo"], row[f"{m}_hi"] = (np.quantile(b, 0.025), np.quantile(b, 0.975)) if len(b) else ("", "")
                a_rows.append(row)
            for name in subjects:
                if name.startswith("human"):
                    continue
                for m in ("Acc", "GAcc", "PR", "TWAq"):
                    d = np.array(boots["human"][m], float) - np.array(boots[name][m], float)
                    d = d[~np.isnan(d)]
                    c_rows.append(dict(a="human", b=name, part=part, timing=tim, metric=m,
                                       diff=point["human"][m] - point[name][m],
                                       lo=np.quantile(d, 0.025) if len(d) else "", hi=np.quantile(d, 0.975) if len(d) else ""))
    write(out / "E19-a.csv", a_rows)
    write(out / "E19-c.csv", c_rows)
    b_rows = []
    for pid, info in sorted(people.items()):
        rs = [r for r in hrows if r["pid"] == pid]
        s = summarize(rs, None)
        b_rows.append(dict(pid=pid, list=info["list"], slot=info["slot"], n=len(rs), Acc=s["Acc"], PR=s["PR"], TWAq=s["TWAq"],
                           TWAq_rt=s["TWAq_rt"], latency_s=s["latency_s"], rt_median_ms=info["rt_median_ms"],
                           forced_rate=np.mean([r["forced"] for r in rs]) if rs else "",
                           flag_audio_rate=np.mean([r["flag_audio"] for r in rs]) if rs else "",
                           flag_ambiguous_rate=np.mean([r["flag_ambiguous"] for r in rs]) if rs else "",
                           stalls=sum(r["stalls"] for r in rs), hidden=sum(r["hidden"] for r in rs),
                           shown_delay_max=max((r["shown_delay"] for r in rs), default="")))
    write(out / "E19-b.csv", b_rows)
    pairs = defaultdict(list)
    for r in hrows:
        pairs[r["uid"]].append(r)
    both = [v for v in pairs.values() if len(v) >= 2]
    d_rows = [dict(part=part, rows_two_answers=len([v for v in both if v[0]["part"] == part]),
                   agreement=np.mean([v[0]["answer_pred"] == v[1]["answer_pred"] for v in both if v[0]["part"] == part])
                   if any(v[0]["part"] == part for v in both) else "",
                   both_correct=np.mean([v[0]["correct"] and v[1]["correct"] for v in both if v[0]["part"] == part])
                   if any(v[0]["part"] == part for v in both) else "",
                   rows_flagged=len({r["uid"] for r in hrows if r["part"] == part and (r["flag_audio"] or r["flag_ambiguous"])}))
              for part in ("controlled", "natural")]
    write(out / "E19-d.csv", d_rows)
    flagged = sorted({(r["uid"], r["gid"], r["k"], r["timing"], r["family"]) for r in hrows if r["flag_audio"] or r["flag_ambiguous"]})
    write(out / "flagged_rows.csv", [dict(zip(("uid", "gid", "k", "timing", "family"), f)) for f in flagged])
    print(f"wrote {out}", flush=True)


def write(path, rows):
    if not rows:
        return
    cols = list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for c, v in r.items()})


if __name__ == "__main__":
    main()
