"""Training data of Stages 1 and 2: whole CIGT groups (so that the group reward is computed within a batch) mixed with
natural data. The knobs of the CIGT ablation and of the sensitivity and scaling studies act here:

  cigt_root    folder of f*_groups_<pool>.jsonl (bench/out/v3_local, or a variant from cosar.data.cigt_gen)
  K            maximum members per group (members are subsampled, answers stay distinct)
  n_groups     number of CIGT groups (seeded subsample; scaling rows 1k/3k/10k/30k)
  group_mode   whole: one batch = one group; independent: one member per group, batches of members of different
               groups (without group distinctness C2)
  omega        share of natural batches in Stage 1
  rho          share of audio-necessary items (RQ2 sweep); when set, it replaces omega and the rest of the mixture is
               audio-unnecessary natural data
  natural      list of sources: {type: jsonl, path} or {type: epic_visual, n, videos_from_pool}
  timings      query timings sampled for training (one per group per visit)
  natural_only train only on natural data (first row of Table abl_cigt)"""
import numpy as np

from ..data.groups import load_groups, load_partition, timings_of
from ..data.natural import epic_visual_groups, load_natural_jsonl
from ..data.stream import build_items
from ..paths import BENCH_OUT, resolve


def _root(p):
    return resolve(p) if p else BENCH_OUT


def subsample_members(g, K, rng):
    if K is None or g.K <= K:
        return g
    keep = sorted(rng.choice(g.K, K, replace=False).tolist())
    g.members = [g.members[i] for i in keep]
    return g


class TrainData:
    def __init__(self, cfg, table, pool="train", seed=0):
        d = cfg.get("train_data", {})
        self.cfg, self.table, self.d = cfg, table, d
        self.rng = np.random.default_rng(seed)
        s = cfg.get("stream", {})
        self.context_s, self.max_wait_s = s.get("context_s", 60.0), s.get("max_wait_s", 20.0)
        self.timings = d.get("timings")
        self.group_mode = d.get("group_mode", "whole")
        groups = [] if d.get("natural_only") else load_groups(_root(d.get("cigt_root")), d.get("families"), [pool],
                                                               heldout_classes=None if d.get("keep_heldout_classes", True) else False)
        if d.get("n_groups"):
            idx = self.rng.permutation(len(groups))[: int(d["n_groups"])]
            groups = [groups[i] for i in sorted(idx)]
        self.groups = [subsample_members(g, d.get("K"), self.rng) for g in groups]
        self.natural = self._natural(d.get("natural") or [], pool)
        rho = d.get("rho")
        if rho is not None:
            self.p_nat = 1.0 - float(rho)
        elif d.get("natural_only"):
            self.p_nat = 1.0
        else:
            self.p_nat = float(d.get("omega", 0.3)) if self.natural else 0.0
        if not self.groups:
            self.p_nat = 1.0
        if self.p_nat > 0 and not self.natural:
            raise ValueError("natural data requested (omega, rho or natural_only) but train_data.natural is empty")

    def _natural(self, sources, pool):
        out = []
        for i, src in enumerate(sources):
            if src["type"] == "jsonl":
                out += load_natural_jsonl(_root(src["path"]))
            elif src["type"] == "epic_visual":
                part = load_partition()
                vids = part["pools"][src.get("videos_from_pool", pool)] if part else sorted({g.video_id for g in self.groups})
                out += epic_visual_groups(vids, int(src.get("n", 2000)), seed=int(src.get("seed", i)))
            else:
                raise ValueError(src["type"])
        return out

    def items_of(self, g, timing=None):
        tims = [timing] if timing else None
        return build_items([g], self.table, tims, self.context_s, self.max_wait_s, self.d.get("paraphrase"),
                           self.d.get("stream_form", True))

    def _timing(self, g):
        avail = [t for t in timings_of(g, 0) if all(m.query_times.get(t) is not None for m in g.members)]
        if self.timings:
            avail = [t for t in avail if t in self.timings] or avail
        return avail[self.rng.integers(len(avail))] if avail else None

    def group_batch(self):
        """Items of one whole group under one sampled timing (Stage 2 and Stage 1 with group_mode=whole)."""
        for _ in range(100):
            g = self.groups[self.rng.integers(len(self.groups))]
            t = self._timing(g)
            if t is None:
                continue
            items = self.items_of(g, t)
            if len(items) == g.K:
                return items
        raise RuntimeError("no group with a timing defined for all members")

    def independent_batch(self, size):
        out = []
        while len(out) < size:
            g = self.groups[self.rng.integers(len(self.groups))]
            k = int(self.rng.integers(g.K))
            tims = timings_of(g, k)
            if self.timings:
                tims = [t for t in tims if t in self.timings] or tims
            if not tims:
                continue
            items = [it for it in self.items_of(g, tims[self.rng.integers(len(tims))]) if it.k == k]
            out += items[:1]
        return out

    def natural_batch(self, size):
        out = []
        while len(out) < size:
            g = self.natural[self.rng.integers(len(self.natural))]
            out += self.items_of(g)[:1]
        return out

    def stage1_batch(self, nat_size=4):
        if self.rng.random() < self.p_nat:
            return "natural", self.natural_batch(nat_size)
        if self.group_mode == "independent":
            return "cigt", self.independent_batch(nat_size)
        return "cigt", self.group_batch()

    def summary(self):
        return dict(cigt_groups=len(self.groups), cigt_items=sum(g.K for g in self.groups), natural=len(self.natural),
                    p_nat=self.p_nat, group_mode=self.group_mode, K=self.d.get("K"))
