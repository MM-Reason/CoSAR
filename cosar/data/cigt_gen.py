"""Generation of CIGT training groups for the ablation variants of Table abl_cigt and the scaling rows of
Table transfer, on top of the read-only bench engine (bench/engine.py, bench/step2_groups.py).

  khat      lags sampled from K-hat (the bench default)
  uniform   lags uniform on [-W, W] (or the family's [lo, hi]); identifiability under K-hat is still required so that
            the labels stay correct
  --pad_extra 0      clips centred on the anchor (without cue independence C1, see the position audit of bench/README)
  --cap N            groups per video and family (scaling: cap 4 gives about 7.9k train groups; 1k/3k are subsamples)

Group distinctness (C2) and the group size K act on whole groups and are applied when the groups are loaded
(cosar.train.data, `group_mode` and `K`), not here.

python -m cosar.data.cigt_gen --variant uniform --pad_extra 0 --out_dir artifacts/cigt/uniform_noc1"""
import argparse
import sys

import numpy as np

from ..paths import BENCH, REPO


def uniform_sampler(E, W):
    def sample_lag(c, lo=-W, hi=W):
        lo, hi = max(lo, -W), min(hi, W)
        if hi <= lo:
            return None
        return float(E.rng.uniform(lo, hi))
    return sample_lag


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["khat", "uniform"], default="khat")
    ap.add_argument("--pool", default="train")
    ap.add_argument("--families", default="F1,F2,F3,F4,F6,F7,F8")
    ap.add_argument("--cap", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pad_extra", type=float, default=120.0)
    ap.add_argument("--exclude_classes", default="",
                    help="default for --pool train: heldout_classes of bench/out/partition.json (never in training)")
    ap.add_argument("--videos_from", nargs="*", default=None)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(BENCH))
    sys.path.insert(0, str(REPO))
    import engine
    import step2_groups
    if args.variant == "uniform":
        orig_init = engine.Engine.__init__

        def patched(self, *a, **kw):
            orig_init(self, *a, **kw)
            self.sample_lag = uniform_sampler(self, engine.W)
        engine.Engine.__init__ = patched
        step2_groups.Engine = engine.Engine
    fwd = ["--pool", args.pool, "--families", args.families, "--cap", str(args.cap), "--seed", str(args.seed),
           "--pad_extra", str(args.pad_extra), "--out_dir", args.out_dir]
    excl = args.exclude_classes
    if not excl and args.pool == "train":
        import json
        excl = ",".join(json.load(open(BENCH / "out/partition.json")).get("heldout_classes", []))
    if excl:
        fwd += ["--exclude_classes", excl]
    if args.videos_from:
        fwd += ["--videos_from", *args.videos_from]
    sys.argv = ["step2_groups.py", *fwd]
    np.random.seed(args.seed)
    step2_groups.main()


if __name__ == "__main__":
    main()
