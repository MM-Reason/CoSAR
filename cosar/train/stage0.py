"""Stage 0: the coupling table K-hat used by every later stage (Section 4.1).

Default: project the pilot fits (coupling_estimation/results/fit_sound_heldout.pkl, named in bench/out/partition.json,
and fit_visual.pkl) onto one kernel bank and save artifacts/coupling/khat.npz.

--refit_visual / --refit_sound re-run the EM of coupling_estimation (read-only import of coupling_lib) on the videos of the
train pool only. fit_visual.pkl was fitted on the whole EPIC train split, which overlaps the dev and test participants
of bench v3; the refit removes that overlap for the final runs.

python -m cosar.train.stage0 --out artifacts/coupling/khat.npz [--refit_visual] [--refit_sound] [--M 4]"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from ..coupling.table import from_pilot_fits, pilot_lib
from ..data.groups import load_partition
from ..paths import ARTIFACTS, COUPLING_PILOT, RAW, REPO


def refit(direction, vids, out_pkl, M=6, seeds=(0, 1, 2, 3), iters=250):
    """EM of coupling_estimation (coupling_lib.build and best_em, as in bench/step6_partition.py) on all
    events of the given videos. direction 'sound': sound anchors, action candidates; 'visual': the reverse."""
    lib = pilot_lib()
    a, s, dur, classes, verbs = lib.load(Path(RAW))
    a = a[a.video_id.isin(vids)].reset_index(drop=True)
    s = s[s.video_id.isin(vids)].reset_index(drop=True)
    C, V = len(classes), len(verbs)
    if direction == "sound":
        D = lib.build(s.s.values, s.video_id.values, s.cid.values, a.s.values, a.video_id.values, a.vid_.values, -1, C, V)
    else:
        D = lib.build(a.s.values, a.video_id.values, a.vid_.values, s.s.values, s.video_id.values, s.cid.values, +1, V, C)
    P = lib.best_em(D, M, seeds=seeds, iters=iters)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(train=P, n=np.bincount(D["c"], minlength=C if direction == "sound" else V), videos=sorted(vids)),
                open(out_pkl, "wb"))
    return out_pkl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ARTIFACTS / "coupling/khat.npz"))
    ap.add_argument("--fit_sound", default=None)
    ap.add_argument("--fit_visual", default=None)
    ap.add_argument("--refit_sound", action="store_true")
    ap.add_argument("--refit_visual", action="store_true")
    ap.add_argument("--pool", default="train")
    ap.add_argument("--M", type=int, default=None,
                    help="kernel-bank size for the M sweep: refits the visual direction, and the sound direction unless M=6 "
                         "(bench step 6 fitted fit_sound_heldout.pkl on the same train-pool videos with M=6)")
    args = ap.parse_args(argv)
    if args.M:
        args.refit_visual = True
        args.refit_sound = args.refit_sound or args.M != 6
    part = load_partition()
    fit_sound = Path(args.fit_sound) if args.fit_sound else (REPO / part["fit"] if part and part.get("fit")
                                                              else COUPLING_PILOT / "results/fit_sound_heldout.pkl")
    fit_visual = Path(args.fit_visual) if args.fit_visual else COUPLING_PILOT / "results/fit_visual.pkl"
    out = Path(args.out)
    if args.refit_sound or args.refit_visual:
        if not part:
            raise SystemExit("bench/out/partition.json is needed for the train-pool refit")
        vids = set(part["pools"][args.pool])
        if args.refit_sound:
            fit_sound = refit("sound", vids, out.parent / f"fit_sound_{args.pool}_M{args.M or 6}.pkl", M=args.M or 6)
        if args.refit_visual:
            fit_visual = refit("visual", vids, out.parent / f"fit_visual_{args.pool}_M{args.M or 6}.pkl", M=args.M or 6)
    table = from_pilot_fits(fit_sound, fit_visual, RAW)
    table.meta.update(fit_sound=str(fit_sound), fit_visual=str(fit_visual))
    table.save(out)
    print(json.dumps(dict(out=str(out), n_sound=table.n_sound, n_action=table.n_action, M=table.M,
                          **{k: v for k, v in table.meta.items() if "kl" in k}), default=str))


if __name__ == "__main__":
    main()
