"""Annotated events inside a clip, in the type indices of the CouplingTable: EPIC-KITCHENS-100 actions (visual
events, verb class) and EPIC-Sounds events (audio events, sound class). They supervise the event and type heads
(Eq. det) together with the inserted sounds, and give the per-type statistics of the analyses."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..paths import RAW
from .media import ASSET_PAD


@dataclass
class Event:
    modality: str
    onset: float
    offset: float
    type: int
    source: str = "annotation"


@lru_cache(maxsize=1)
def _tables(raw=str(RAW)):
    from ..coupling.table import pilot_lib
    from pathlib import Path
    a, s, dur, classes, verbs = pilot_lib().load(Path(raw))
    return a, s, dur, classes, verbs


class Annotations:
    def __init__(self, table, raw=RAW):
        self.table = table
        self.a, self.s, self.dur, classes, verbs = _tables(str(raw))
        self.by_vid_a = {v: g for v, g in self.a.groupby("video_id")}
        self.by_vid_s = {v: g for v, g in self.s.groupby("video_id")}
        self.sound_map = np.array([table.sound_classes.index(c) if c in table.sound_classes else -1 for c in classes])
        self.verb_map = np.array([table.n_sound + table.action_classes.index(v) if v in table.action_classes else -1 for v in verbs])

    def actions(self, vid, t0, t1):
        g = self.by_vid_a.get(vid)
        if g is None:
            return []
        g = g[(g.e >= t0) & (g.s <= t1)]
        return [Event("visual", float(r.s), float(r.e), int(self.verb_map[r.vid_])) for r in g.itertuples()]

    def sounds(self, vid, t0, t1):
        g = self.by_vid_s.get(vid)
        if g is None:
            return []
        g = g[(g.e >= t0) & (g.s <= t1)]
        return [Event("audio", float(r.s), float(r.e), int(self.sound_map[r.cid])) for r in g.itertuples()]


def inserted_events(group, member, table):
    out = []
    for ins in member.inserts:
        a = group.assets[ins.a]
        c = table.sound_classes.index(a["cls"]) if a.get("cls") in table.sound_classes else -1
        out.append(Event("audio", ins.t + ASSET_PAD, ins.t + ASSET_PAD + (a["e"] - a["s"]), c, "insert"))
    return out
