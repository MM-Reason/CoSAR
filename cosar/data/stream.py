"""Streaming items (one member of one group under one query timing) and their 0.5 s chunks of frames and audio."""
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .annotations import inserted_events
from .groups import BINDING_FAMILIES, OFFSCREEN_FAMILIES, evidence_complete, question_for, timings_of
from .media import ASSET_PAD, SR, mix, prep, seeded_rng

SOUND_ANCHOR = {"F1", "F3", "F4", "F7", "F8"}


@dataclass
class Chunk:
    t0: float
    t1: float
    frames: np.ndarray
    frame_times: np.ndarray
    audio: np.ndarray


@dataclass
class StreamItem:
    gid: str
    family: str
    k: int
    timing: str
    tau_q: float
    question: str
    options: list
    answer: str
    tau_ev: float
    t_start: float
    t_end: float
    anchor_modality: str
    anchor_onset: float
    anchor_type: int
    tau_arr: float
    onscreen: bool = None
    lag: float = None
    n_amb: int = None
    none_letter: str = None
    complete_at_query: bool = None
    class_heldout: bool = False
    group: object = field(default=None, repr=False)
    member: object = field(default=None, repr=False)

    def key(self):
        return f"{self.gid}|{self.k}|{self.timing}"


def anchor_of(g, m, table):
    """Anchor event of the question and the arrival time of its matching evidence (inf if it never arrives).
    Natural items (bench/step2_natural.py) have no insertion; their anchor is the original sound in member `events`."""
    ins0 = m.inserts[0] if m.inserts else None
    ev0 = (m.extra.get("events") or [None])[0] if ins0 is None else None
    t_snd = ins0.t if ins0 else (ev0["t"] if ev0 else None)
    cls = g.assets[0].get("cls") if g.assets else ((ev0 or {}).get("cls") or g.sound_class)
    sound_type = table.sound_classes.index(cls) if cls in table.sound_classes else -1
    if g.family in SOUND_ANCHOR and t_snd is not None:
        modality, onset, typ = "audio", t_snd + (ASSET_PAD if ins0 else 0.0), sound_type
    else:
        modality, onset, typ = "visual", (g.action or {}).get("s") or (t_snd if t_snd is not None else m.tau_ev), -1
    if g.family in OFFSCREEN_FAMILIES and m.onscreen is False:
        arr = math.inf
    elif g.family in ("F1", "F4") and m.lag is not None and t_snd is not None:
        arr = t_snd - m.lag
    elif g.family == "F2" and m.lag is not None:
        arr = (g.action or {}).get("s", onset) + m.lag
    elif g.family == "F7" and g.action:
        arr = g.action["s"]
    else:
        arr = m.tau_ev - 0.5
    return modality, float(onset), int(typ), float(arr)


def build_items(groups, table, timings=None, context_s=60.0, max_wait_s=20.0, paraphrase=None, stream_form=True):
    out = []
    for g in groups:
        for k, m in enumerate(g.members):
            for timing in timings or timings_of(g, k):
                tq = m.query_times.get(timing)
                if tq is None:
                    continue
                q, opts = question_for(g, timing, paraphrase, stream_form)
                mod, onset, typ, arr = anchor_of(g, m, table)
                t_start = g.clip[0] if context_s is None else max(g.clip[0], tq - context_s)
                t_end = min(g.clip[1], max(tq, m.tau_ev) + max_wait_s)
                out.append(StreamItem(g.gid, g.family, k, timing, float(tq), q, opts, m.answer, m.tau_ev, t_start, max(t_end, tq),
                                      mod, onset, typ, arr, m.onscreen, m.lag, m.n_amb, g.none_letter(),
                                      evidence_complete(g, k, timing), g.class_heldout, g, m))
    return out


def chunk_stream(frames, frame_times, audio, t_start, t_end, chunk_s=0.5):
    n = max(int(math.ceil((t_end - t_start) / chunk_s - 1e-9)), 0)
    out = []
    for i in range(n):
        a, b = t_start + i * chunk_s, t_start + (i + 1) * chunk_s
        sel = (frame_times >= a - 1e-6) & (frame_times < b - 1e-6)
        s0, s1 = int(round((a - t_start) * SR)), int(round((b - t_start) * SR))
        seg = audio[s0:s1]
        if len(seg) < s1 - s0:
            seg = np.concatenate([seg, np.zeros(s1 - s0 - len(seg), np.float32)])
        out.append(Chunk(a, b, frames[sel], frame_times[sel], seg))
    return out


class StreamBuilder:
    """Loads the chunks of a StreamItem from a media source, with the input ablations of the probes:
    mute (zero audio), blank (frames replaced by zeros, audio kept)."""

    def __init__(self, media, table, annotations=None, chunk_s=0.5, render_meta_fn=None, train=False):
        self.media, self.table, self.ann = media, table, annotations
        self.chunk_s, self.render_meta_fn, self.train = chunk_s, render_meta_fn, train
        self._asset_cache = {}

    def _assets(self, g):
        out = []
        for a in g.assets:
            key = (a["video_id"], a["s"], a["e"])
            if key not in self._asset_cache:
                self._asset_cache[key] = prep(self.media.asset(a))
            out.append(self._asset_cache[key])
        return out

    @lru_cache(maxsize=8)
    def _base(self, vid, t0, t1):
        return self.media.audio(vid, t0, t1)

    def member_audio(self, item, t0, t1, rng=None):
        g, m = item.group, item.member
        base = self._base(g.video_id, round(t0, 3), round(t1, 3))
        gains = None
        meta = self.render_meta_fn(g) if (self.render_meta_fn and not self.train) else None
        if meta is not None:
            gains = [x["gain"] for x in meta["members"][item.k]["inserts"]]
        if rng is None:
            rng = np.random.default_rng() if self.train else seeded_rng(g.gid, item.k)
        y, _ = mix(base, t0, [(i.a, i.t) for i in m.inserts], self._assets(g), rng=rng, gains=gains)
        return y

    def events(self, item, t0, t1, mute=False):
        ev = [] if mute else [e for e in inserted_events(item.group, item.member, self.table) if e.onset < t1 and e.offset > t0]
        if self.ann is not None:
            ev += self.ann.actions(item.group.video_id, t0, t1)
            if not mute:
                ev += self.ann.sounds(item.group.video_id, t0, t1)
        return ev

    def load(self, item, t_end=None, mute=False, blank=False, rng=None):
        t0, t1 = item.t_start, item.t_end if t_end is None else t_end
        fr, ft = self.media.frames(item.group.video_id, t0, t1)
        if blank:
            fr = np.zeros_like(fr)
        au = np.zeros(int(round((t1 - t0) * SR)), np.float32) if mute else self.member_audio(item, t0, t1, rng)
        return chunk_stream(fr, ft, au, t0, t1, self.chunk_s), self.events(item, t0, t1, mute)
