"""Step 4: single-cue probes and group filter (v3, local part).

A minimal contrast group shows the same frames, the same question and the same options to every member; only the
timing of the inserted sounds differs. A frames-only or text-only probe therefore gives one answer to all members, so
its group accuracy is 0 and its member accuracy is at most the share of the most frequent answer, and muting removes
the only difference between members, so the muted answers change for at least K-1 members by construction. The probes
that can separate members see where the inserted sounds are:

  position probe (here): gradient boosting on insertion times relative to the clip and the clip length, out-of-fold
    over all pools (5 folds grouped by video). A group is dropped if the probe is confidently correct on every member,
    i.e. its probability of the correct answer is at least (1 + 1/K) / 2, halfway between chance and certainty, for all
    K members. (Dropping every group the probe gets right would remove about (1/K)^K of the groups by luck alone,
    25% for K = 2, without removing any shortcut.)
    F2 is scored per inserted class; F1 and F8 are not scored (their answers name actions, which positions cannot map to).
  text-only probe (here): GPT via the API endpoint answers from the question and options alone; reported per family.
  audio-only and frames-only probes with an omni model (GPU cluster): scripts/probe_savr.sbatch, read back
    with --omni (retrospective query). A group is dropped if the audio-only probe is confidently correct on every
    member (probability of the correct option at least (1 + 1/n_options) / 2); frames-only is reported only, since
    it sees the same input for every member.
  natural items (bench/step2_natural.py, one member, no insertion): the position probe reads the natural sound onset;
    no item is dropped, since for a single item a confident correct probe answer cannot be told apart from the label
    prior; the probe accuracies are reported against the majority answer of the family.

  python bench/step4_probes.py --dir bench/out/v3_local
  python bench/step4_probes.py --dir bench/out/v3_full --omni runs/probes/v3_full/minicpmo45
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
POOLS = ("train", "dev", "test")
SCORED = ("F2", "F3", "F4", "F6", "F7")


def feats(ts, c0, c1):
    L = c1 - c0
    return [(t - c0) / L for t in ts] + [t - c0 for t in ts] + [c1 - t for t in ts] + [L]


def oof(X, y, vid):
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)
    return cross_val_predict(clf, np.asarray(X, float), np.asarray(y), groups=np.asarray(vid),
                             cv=GroupKFold(5), method="predict_proba")


def times(m):
    """Inserted onsets, or the natural sound onsets of a natural item (no insertion)."""
    return sorted(i["t"] for i in m["inserts"]) or sorted(e["t"] for e in m.get("events", []))


def thr(G):
    """Confidently correct on every member: halfway between chance 1/K and certainty. Not defined for a single item
    (natural part): without other members, a confident correct answer cannot be told apart from the label prior."""
    K = len(G["members"])
    return (1 + 1 / K) / 2 if K > 1 else float("inf")


def position_probe(gs, fam):
    """Returns {gid: [(correct, p_correct) per member]}."""
    if fam == "F2":
        X, y, vid, idx = [], [], [], []
        for G in gs:
            c0, c1 = G["clip"]
            none_t = {i["a"]: i["t"] for i in G["members"][-1]["inserts"]}
            for k, m in enumerate(G["members"]):
                ts = [i["t"] for i in m["inserts"]]
                for j, ins in enumerate(m["inserts"]):
                    others = sorted(ts[:j] + ts[j + 1:]) + [np.nan, np.nan]
                    X.append(feats([ins["t"]], c0, c1) + [(o - c0) / (c1 - c0) for o in others[:2]])
                    y.append(int(ins["t"] != none_t[ins["a"]]))
                    vid.append(G["video_id"])
                    idx.append((G["gid"], k))
        pr = oof(np.nan_to_num(np.array(X, float), nan=-1.0), y, vid)[:, 1]
        per = defaultdict(list)
        for p, yy, key in zip(pr, y, idx):
            per[key].append((p, yy))
        out = {}
        for G in gs:
            hits = []
            for k in range(len(G["members"])):
                pp = np.array([x[0] for x in per[(G["gid"], k)]])
                yy = [x[1] for x in per[(G["gid"], k)]]
                pred = -1 if pp.max() < 0.5 else int(pp.argmax())
                truth = yy.index(1) if 1 in yy else -1
                pc = float(np.prod(1 - pp)) if truth < 0 else float(pp[truth] * np.prod(np.delete(1 - pp, truth)))
                hits.append((pred == truth, pc))
            out[G["gid"]] = hits
        return out
    X, y, vid, idx = [], [], [], []
    width = max(len(times(m)) for G in gs for m in G["members"])
    for G in gs:
        for k, m in enumerate(G["members"]):
            ts = times(m)
            f = feats(ts, *G["clip"])
            X.append(f + [-1.0] * (3 * width + 1 - len(f)))
            y.append(m["label"])
            vid.append(G["video_id"])
            idx.append((G["gid"], k))
    labs = sorted(set(y))
    pr = oof(X, [labs.index(v) for v in y], vid)
    pred = np.array(labs)[pr.argmax(1)]
    out = defaultdict(list)
    for (gid, k), p, t, row in zip(idx, pred, y, pr):
        out[gid].append((bool(p == t), float(row[labs.index(t)])))
    return dict(out)


def text_probe(gs_all, cache_f):
    import step3_paraphrase as P3
    cache = {}
    if cache_f.exists():
        for l in open(cache_f):
            r = json.loads(l)
            cache[(r["q"], tuple(r["o"]))] = r["ans"]
    todo = sorted({(G["question"], tuple(G["options"])) for G in gs_all} - set(cache))
    from concurrent.futures import ThreadPoolExecutor

    def ask(qo):
        q, o = qo
        msg = (f"You cannot see or hear the video. Guess the most likely answer.\n{q}\n"
               + "\n".join(f"{'ABCD'[i]}. {x}" for i, x in enumerate(o)) + "\nAnswer with the option letter only.")
        r = P3.chat(msg).strip().upper()[:1]
        return q, o, r

    with ThreadPoolExecutor(6) as ex, open(cache_f, "a") as fc:
        for q, o, r in ex.map(ask, todo):
            cache[(q, o)] = r
            fc.write(json.dumps(dict(q=q, o=list(o), ans=r)) + "\n")
    return cache


def omni_probe(root, pool, probe):
    """Returns {gid: [(correct, p_correct) per member]} from the eval rows of one probe."""
    out = defaultdict(dict)
    for f in sorted((root / pool).glob(f"{probe}*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("timing", "retrospective") != "retrospective":
                continue
            pr = r.get("probs") or []
            i = "ABCDEFGH".find(str(r["answer_true"]))
            pc = float(pr[i]) if 0 <= i < len(pr) else float(r["correct"])
            out[r["gid"]][r["k"]] = (bool(r["correct"]), pc, len(pr) or 4, r.get("answer_pred"), pr)
    return out


def per_member(rows, G):
    """[(correct, p_correct, n_options)] for every member; a single row (frames-only, member 0) is the answer for all."""
    K = len(G["members"])
    if len(rows) == K:
        return [rows[k][:3] for k in range(K)]
    if set(rows) == {0} and K > 1:
        _, _, n, pred, pr = rows[0]
        return [(pred == m["answer"], float(pr["ABCDEFGH".find(m["answer"])]) if pr else float(pred == m["answer"]), n)
                for m in G["members"]]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "bench/out/v3_local")
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--omni", type=Path, default=None, help="probe_savr.sbatch output folder of one model")
    ap.add_argument("--omni_suffix", default="", help="pool folder suffix of the probe outputs, e.g. _natural")
    a = ap.parse_args()
    files = {(f.name[:2].upper(), f.stem.split("_")[-1]): f for f in a.dir.glob("f*_groups_*.jsonl")}
    data = {k: [json.loads(l) for l in open(f)] for k, f in files.items()}
    fams = sorted({k[0] for k in data})
    report = {}
    for fam in fams:
        gs = [G for p in POOLS for G in data.get((fam, p), [])]
        hits = position_probe(gs, fam) if fam in SCORED else {}
        for p in POOLS:
            for G in data.get((fam, p), []):
                h = hits.get(G["gid"])
                K = len(G["members"])
                G["probe"] = dict(G.get("probe", {}),
                                  position_solved=bool(h is not None and all(pc >= thr(G) for _, pc in h)),
                                  position_member_acc=None if h is None else round(float(np.mean([c for c, _ in h])), 3))
        for p in POOLS:
            gs_p = data.get((fam, p), [])
            if not gs_p:
                continue
            acc = [c for G in gs_p for c, _ in (hits.get(G["gid"]) or [])]
            if all(len(G["members"]) == 1 for G in gs_p):
                labs = [G["members"][0]["label"] for G in gs_p]
                fixed = len({tuple(sorted(G["options"])) for G in gs_p}) == 1
                chance = max(labs.count(x) for x in set(labs)) / len(labs) if fixed else np.mean([1 / len(G["options"]) for G in gs_p])
            else:
                chance = np.mean([1 / len(G["members"]) for G in gs_p])
            report[f"{fam}/{p}"] = dict(n=len(gs_p), pos_member_acc=round(float(np.mean(acc)), 3) if acc else None,
                                        chance=round(float(chance), 3),
                                        pos_solved=int(sum(G["probe"]["position_solved"] for G in gs_p)))
    if not a.no_text:
        ans = text_probe([G for v in data.values() for G in v], a.dir / "text_probe_cache.jsonl")
        for (fam, p), gs_p in data.items():
            hit = []
            for G in gs_p:
                r = ans.get((G["question"], tuple(G["options"])), "")
                G["probe"]["text_answer"] = r
                hit += [m["answer"] == r for m in G["members"]]
            report[f"{fam}/{p}"]["text_member_acc"] = round(float(np.mean(hit)), 3)
    if a.omni:
        for p in POOLS:
            res = {pr: omni_probe(a.omni, p + a.omni_suffix, pr) for pr in ("audio_only", "frames_only")}
            for (fam, pp), gs_p in data.items():
                if pp != p:
                    continue
                mem = {pr: {G["gid"]: per_member(hh[G["gid"]], G) for G in gs_p if G["gid"] in hh} for pr, hh in res.items()}
                for G in gs_p:
                    h = mem["audio_only"].get(G["gid"])
                    G["probe"]["audio_solved"] = bool(len(G["members"]) > 1 and h and all(pc >= (1 + 1 / n) / 2 for _, pc, n in h))
                    for pr, hh in mem.items():
                        if hh.get(G["gid"]):
                            G["probe"][f"{pr}_member_acc"] = round(float(np.mean([c for c, _, _ in hh[G["gid"]]])), 3)
                for pr, hh in mem.items():
                    acc = [c for G in gs_p for c, _, _ in (hh.get(G["gid"]) or [])]
                    report[f"{fam}/{p}"][f"{pr}_member_acc"] = round(float(np.mean(acc)), 3) if acc else None
                    report[f"{fam}/{p}"][f"{pr}_n"] = sum(bool(hh.get(G["gid"])) for G in gs_p)
                report[f"{fam}/{p}"]["audio_solved"] = int(sum(G["probe"].get("audio_solved", False) for G in gs_p))
    for k, f in files.items():
        with open(f, "w") as fo:
            for G in data[k]:
                fo.write(json.dumps(G) + "\n")
    json.dump(report, open(a.dir / "probe_report.json", "w"), indent=1)
    print(f"{'family/pool':12s} {'n':>4s} {'chance':>6s} {'pos':>6s} {'solved':>6s} {'text':>6s} {'audio':>6s} {'a_solv':>6s} {'frames':>6s}")
    for k in sorted(report):
        r = report[k]
        print(f"{k:12s} {r['n']:4d} {r['chance']:6.3f} {str(r['pos_member_acc']):>6s} {r['pos_solved']:6d} {str(r.get('text_member_acc')):>6s}"
              f" {str(r.get('audio_only_member_acc')):>6s} {str(r.get('audio_solved')):>6s} {str(r.get('frames_only_member_acc')):>6s}")


if __name__ == "__main__":
    main()
