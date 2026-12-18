"""Step 6: joint held-out partition by participant, video and sound class (v3), and the held-out refit of K.

EPIC-KITCHENS-100 and EPIC-Sounds publish labels for the train and validation splits only, so the test pool cannot be
the EPIC test split. Instead, all annotated videos (train and validation splits) of TEST_PARTICIPANTS form the test pool:
  test  = every video of a test participant
  dev   = validation-split videos of the other participants (calibration of a1 and a0, thresholds, model selection)
  train = train-split videos of the other participants (CIGT groups)
Inserted sounds are taken from videos of the same pool, so no test audio or test participant enters training.
Test participants are P18 and P32 (absent from the EPIC train split) and eight participants with little train footage.
Sound classes HELDOUT_CLASSES (every third class by frequency rank from rank 6, among the classes used for insertion)
never appear in training groups; test and dev groups carrying them are tagged class_heldout.

The coupling estimate used for construction is refitted on the train pool only (same EM, M = 6) and saved as
coupling_estimation/results/fit_sound_heldout.pkl; the original fit_sound.pkl is kept.

  python bench/step6_partition.py            # write bench/out/partition.json, refit K, compare with the full fit
  python bench/step6_partition.py --apply bench/out/v3_local   # check the invariants on built groups, tag class_heldout
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coupling_estimation"))
import coupling_lib as L  # noqa: E402

TEST_PARTICIPANTS = ["P05", "P06", "P11", "P13", "P18", "P20", "P24", "P29", "P30", "P32"]
HELDOUT_CLASSES = ["stir / mix / whisk", "slide object", "metal / wood collision", "cut / chop"]
OUT = ROOT / "bench/out/partition.json"
FIT_OUT = ROOT / "coupling_estimation/results/fit_sound_heldout.pkl"


def pools(a):
    v = a.groupby("video_id").split.first()
    p = v.index.str[:3]
    test = sorted(v.index[p.isin(TEST_PARTICIPANTS)])
    dev = sorted(v.index[~p.isin(TEST_PARTICIPANTS) & (v == "val")])
    train = sorted(v.index[~p.isin(TEST_PARTICIPANTS) & (v == "train")])
    return dict(train=train, dev=dev, test=test)


def apply(d):
    part = json.load(open(OUT))
    pool_of = {v: k for k, vs in part["pools"].items() for v in vs}
    held = set(part["heldout_classes"])
    seen_assets, parts, bad = {}, {}, []
    for f in sorted(d.glob("f*_groups_*.jsonl")):
        gs = [json.loads(l) for l in open(f)]
        for g in gs:
            p = g["split"]
            cls = {x["cls"] for x in g["assets"]}
            g["class_heldout"] = bool(cls & held)
            if pool_of.get(g["video_id"]) != p:
                bad.append((g["gid"], "anchor video outside pool"))
            for x in g["assets"]:
                if pool_of.get(x["video_id"]) != p:
                    bad.append((g["gid"], "asset outside pool"))
                key = (x["video_id"], round(x["s"], 2))
                if seen_assets.setdefault(key, p) != p:
                    bad.append((g["gid"], "asset clip shared across pools"))
                parts.setdefault(p, set()).add(x["video_id"][:3])
            parts.setdefault(p, set()).add(g["participant"])
            if p == "train" and g["class_heldout"]:
                bad.append((g["gid"], "held-out class in train"))
        with open(f, "w") as fo:
            for g in gs:
                fo.write(json.dumps(g) + "\n")
    tp = parts.get("test", set())
    for p in ("train", "dev"):
        if parts.get(p, set()) & tp:
            bad.append((p, f"participants shared with test: {sorted(parts[p] & tp)}"))
    print("participants per pool:", {k: sorted(v) for k, v in parts.items()})
    print("violations:", len(bad), bad[:10])


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--apply":
        return apply(Path(sys.argv[2]))
    a, s, dur, classes, verbs = L.load(ROOT / "data/raw")
    P = pools(a)
    hours = {k: round(float(dur.reindex(v).sum()) / 3600, 2) for k, v in P.items()}
    json.dump(dict(test_participants=TEST_PARTICIPANTS, heldout_classes=HELDOUT_CLASSES, hours=hours,
                   fit=str(FIT_OUT.relative_to(ROOT)), pools=P), open(OUT, "w"), indent=1)
    print("pools (h):", hours, "videos:", {k: len(v) for k, v in P.items()})
    trS = s[s.video_id.isin(P["train"])].reset_index(drop=True)
    trA = a[a.video_id.isin(P["train"])].reset_index(drop=True)
    C, V = len(classes), len(verbs)
    D = L.build(trS.s.values, trS.video_id.values, trS.cid.values, trA.s.values, trA.video_id.values, trA.vid_.values,
                -1, C, V)
    t = time.time()
    Ph = L.best_em(D, 6, seeds=(0, 1, 2, 3), iters=250)
    print(f"refit on {len(trS)} train-pool sound events in {time.time() - t:.0f} s, ll {Ph['ll']:.4f}")
    pickle.dump(dict(train=Ph, pools=hours, test_participants=TEST_PARTICIPANTS), open(FIT_OUT, "wb"))
    full = pickle.load(open(ROOT / "coupling_estimation/results/fit_sound.pkl", "rb"))["train"]
    g = np.linspace(-8, 8, 1601)
    n = trS["class"].value_counts()
    rows = []
    for c, name in enumerate(classes):
        if n.get(name, 0) < 300:
            continue
        q = []
        for F in (full, Ph):
            d = L.kern(g, F["mu"], F["bm"], F["bp"]) @ F["alpha"][c]
            cdf = np.cumsum(d) / d.sum()
            q.append([np.interp(x, cdf, g) for x in (0.1, 0.5, 0.9)])
        rows.append((name, full["pi"][c], Ph["pi"][c], *np.round(np.array(q[1]) - np.array(q[0]), 2)))
    print(f"{'class':32s} pi_full pi_held  d(q10) d(q50) d(q90)")
    for r in rows:
        print(f"{r[0]:32s} {r[1]:.3f}   {r[2]:.3f}   {r[3]:+.2f}  {r[4]:+.2f}  {r[5]:+.2f}")


if __name__ == "__main__":
    main()
