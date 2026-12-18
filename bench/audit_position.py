"""Position-only probe (h_pos) on group metadata: can the answer be predicted from where the inserted sounds sit in
the clip, without the video? Gradient boosting with 5-fold cross-validation grouped by group id, on insertion times
relative to the clip start and end, their fraction of the clip, and the clip length. F2 is scored as: predict for
each inserted class whether it is the target, answer the most likely class, or "none" if no class exceeds 0.5.
F1 is scored only as on-screen vs no visible source (chance = majority rate 1 - 1/K); F8 is not scored (its answers are action narrations, which the
position alone cannot map to).
Run with an environment that has scikit-learn, e.g. python audit_position.py [dir]."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out/v2"


def feats(ts, c0, c1):
    L = c1 - c0
    return [(t - c0) / L for t in ts] + [t - c0 for t in ts] + [c1 - t for t in ts] + [L]


def cv(X, y, g):
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)
    return cross_val_predict(clf, np.array(X), np.array(y), groups=np.array(g), cv=GroupKFold(5), method="predict_proba")


for fam in ["f1", "f1v1", "f3", "f4", "f6", "f7"]:
    p = D / f"{fam}_groups_val.jsonl"
    if not p.exists():
        continue
    X, y, g, chance = [], [], [], []
    for gi, G in enumerate(json.loads(l) for l in open(p)):
        for m in G["members"]:
            ts = sorted(i["t"] for i in m["inserts"]) if "inserts" in m else [m["t_insert"]]
            X.append(feats(ts, *G["clip"]))
            y.append(m["label"] if not fam.startswith("f1") else m["label"] == "none of the visible actions")
            g.append(gi)
            chance.append(1 / len(G["members"]) if not fam.startswith("f1") else 1 - 1 / len(G["members"]))
    labs = sorted(set(y))
    pr = cv(X, [labs.index(v) for v in y], g)
    acc = np.mean(np.array(labs)[pr.argmax(1)] == np.array(y))
    print(f"{fam.upper()}: position-probe accuracy {acc:.3f}, chance {np.mean(chance):.3f}, n={len(y)}")

p = D / "f2_groups_val.jsonl"
if p.exists():
    gs = [json.loads(l) for l in open(p)]
    X, y, g = [], [], []
    for gi, G in enumerate(gs):
        c0, c1 = G["clip"]
        none_t = {i["a"]: i["t"] for i in G["members"][-1]["inserts"]}
        for m in G["members"]:
            ts = [i["t"] for i in m["inserts"]]
            for j, ins in enumerate(m["inserts"]):
                others = sorted(ts[:j] + ts[j + 1:]) + [np.nan, np.nan]
                X.append(feats([ins["t"]], c0, c1) + [(o - c0) / (c1 - c0) for o in others[:2]])
                y.append(int(ins["t"] != none_t[ins["a"]]))
                g.append(gi)
    X = np.nan_to_num(np.array(X, float), nan=-1.0)
    pr = cv(X, y, g)[:, 1]
    hit, chance, k = [], [], 0
    for G in gs:
        for m in G["members"]:
            n = len(m["inserts"])
            pp, yy = pr[k:k + n], y[k:k + n]
            k += n
            pred = -1 if pp.max() < 0.5 else int(pp.argmax())
            truth = yy.index(1) if 1 in yy else -1
            hit.append(pred == truth)
            chance.append(1 / len(G["members"]))
    print(f"F2: position-probe accuracy {np.mean(hit):.3f}, chance {np.mean(chance):.3f}, n={len(hit)}")
