"""Loader of SAVR-Bench / CIGT groups (bench/README.md schema, v2 and v3). Unknown fields are kept in `extra`;
missing optional fields get defaults, and query times fall back to a rule on the member evidence times when a file
predates bench v3.

Two file layouts: the release (`<root>/release/savr_<pool>.jsonl`, or `<root>/savr_<pool>.jsonl`; all families of a
pool, groups removed by the probe filter are absent) and the per-family step outputs (`<root>/f<n>_groups_<pool>.jsonl`,
also written by cosar.data.cigt_gen). layout="auto" takes the release whenever the root holds one."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..paths import BENCH_OUT, REPO

TIMINGS = ("retrospective", "realtime", "forward")
NONE_OPTIONS = ("none of the visible actions", "none of these sounds", "no")
BINDING_FAMILIES = ("F1", "F2")
OFFSCREEN_FAMILIES = ("F1", "F2", "F4")

_GROUP_KEYS = {"gid", "family", "split", "video_id", "participant", "clip", "question", "options", "assets", "members",
               "query_times", "question_stream", "options_stream", "paraphrases", "paraphrases_stream", "class_heldout",
               "probe", "sound_class", "action", "action_s", "action_e", "first_relevant_event", "source_action"}
_MEMBER_KEYS = {"label", "inserts", "tau_ev", "lag", "eta", "n_amb", "onscreen", "nearest_is_wrong", "answer",
                "query_times", "complete_at_query", "gap"}


@dataclass
class Insert:
    a: int
    t: float


@dataclass
class Member:
    k: int
    label: str
    answer: str
    inserts: list
    tau_ev: float
    lag: float = None
    eta: float = None
    n_amb: int = None
    onscreen: bool = None
    nearest_is_wrong: bool = None
    query_times: dict = field(default_factory=dict)
    complete_at_query: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


@dataclass
class Group:
    gid: str
    family: str
    split: str
    video_id: str
    clip: tuple
    question: str
    options: list
    assets: list
    members: list
    participant: str = ""
    query_times: dict = field(default_factory=dict)
    question_stream: str = None
    options_stream: list = None
    paraphrases: list = field(default_factory=list)
    paraphrases_stream: list = field(default_factory=list)
    class_heldout: bool = False
    probe: dict = field(default_factory=dict)
    sound_class: str = None
    action: dict = None
    first_relevant_event: float = None
    query_times_source: str = "bench"
    extra: dict = field(default_factory=dict)

    @property
    def K(self):
        return len(self.members)

    def none_letter(self):
        """Letter of the option that states that no visible source exists, if the family has one."""
        for i, o in enumerate(self.options):
            if o.strip().lower() in NONE_OPTIONS:
                return "ABCDEFGH"[i]
        return None

    def event_times(self):
        """Inserted onsets of all members and the anchor action onset, if known."""
        ts = [i.t for m in self.members for i in m.inserts]
        if self.action and self.action.get("s") is not None:
            ts.append(self.action["s"])
        return ts


def _member(k, d):
    ins = [Insert(int(x.get("a", 0)), float(x["t"])) for x in d.get("inserts") or []]
    if not ins and "t_insert" in d:
        ins = [Insert(0, float(d["t_insert"]))]
    return Member(k=k, label=d.get("label", ""), answer=d["answer"], inserts=ins, tau_ev=float(d["tau_ev"]),
                  lag=d.get("lag"), eta=d.get("eta"), n_amb=d.get("n_amb"), onscreen=d.get("onscreen"),
                  nearest_is_wrong=d.get("nearest_is_wrong"), query_times=dict(d.get("query_times") or {}),
                  complete_at_query=dict(d.get("complete_at_query") or {}),
                  extra={k2: v for k2, v in d.items() if k2 not in _MEMBER_KEYS or k2 == "gap"})


def group_from_dict(d, fallback_gid=None):
    members = [_member(k, m) for k, m in enumerate(d["members"])]
    action = d.get("action")
    if isinstance(action, str) or action is None:
        action = dict(narration=action, s=d.get("action_s"), e=d.get("action_e")) if (action or "action_s" in d) else None
    g = Group(gid=d.get("gid", fallback_gid), family=d["family"], split=d.get("split", ""), video_id=d["video_id"],
              participant=d.get("participant", d["video_id"].split("_")[0]), clip=tuple(d["clip"]),
              question=d["question"], options=list(d["options"]), assets=list(d.get("assets") or ([d["asset"]] if "asset" in d else [])),
              members=members, query_times=dict(d.get("query_times") or {}), question_stream=d.get("question_stream"),
              options_stream=d.get("options_stream"), paraphrases=list(d.get("paraphrases") or []),
              paraphrases_stream=list(d.get("paraphrases_stream") or []), class_heldout=bool(d.get("class_heldout", False)),
              probe=dict(d.get("probe") or {}), sound_class=d.get("sound_class"), action=action,
              first_relevant_event=d.get("first_relevant_event"),
              extra={k: v for k, v in d.items() if k not in _GROUP_KEYS})
    fill_query_times(g)
    return g


def fill_query_times(g):
    """Bench v3 writes query_times per group and per member; a null value means that the timing is not defined for
    the group and is skipped. Files without any query_times get a provisional rule: forward 2 s before the first
    relevant event, real-time halfway between it and the last evidence time, retrospective 1 s after the latter."""
    for m in g.members:
        for t in TIMINGS:
            if m.query_times.get(t) is None and g.query_times.get(t) is not None:
                m.query_times[t] = g.query_times[t]
    if g.query_times or any(m.query_times for m in g.members):
        drop_outside_clip(g)
        return
    first = g.first_relevant_event if g.first_relevant_event is not None else min(g.event_times())
    last = max(m.tau_ev for m in g.members)
    rule = dict(forward=max(g.clip[0], first - 2.0), realtime=0.5 * (first + last), retrospective=min(g.clip[1], last + 1.0))
    g.query_times = {t: round(v, 3) for t, v in rule.items()}
    for m in g.members:
        m.query_times = dict(g.query_times)
    g.query_times_source = "fallback"


def drop_outside_clip(g):
    """Bench step 5 sets a query time to null when it falls outside the clip; a real-time query placed after an option
    action that starts before the clip can still precede the clip start. Such times are dropped here and listed in
    g.extra["dropped_query_times"]."""
    c0, c1 = g.clip
    for t in TIMINGS:
        q = g.query_times.get(t)
        if q is not None and not (c0 <= q <= c1):
            g.extra.setdefault("dropped_query_times", {})[t] = q
            g.query_times[t] = None
            for m in g.members:
                m.query_times[t] = None
                m.complete_at_query.pop(t, None)


def timings_of(g, k=0):
    return [t for t in TIMINGS if g.members[k].query_times.get(t) is not None]


def query_time(g, k, timing):
    return float(g.members[k].query_times[timing])


def evidence_complete(g, k, timing):
    m = g.members[k]
    if timing in m.complete_at_query:
        return bool(m.complete_at_query[timing])
    return query_time(g, k, timing) >= m.tau_ev


def question_for(g, timing, paraphrase=None, stream_form=True):
    """Question text and options for a query timing. Forward and real-time queries use the present-tense stream form
    when the group carries one; paraphrase=i picks the i-th paraphrase of the matching form (None keeps the template)."""
    use_stream = stream_form and timing in ("forward", "realtime") and g.question_stream
    q = g.question_stream if use_stream else g.question
    opts = g.options_stream if use_stream and g.options_stream else g.options
    pool = g.paraphrases_stream if use_stream else g.paraphrases
    if paraphrase is not None and pool:
        q = pool[paraphrase % len(pool)]
    return q, list(opts)


def release_dir(root):
    root = Path(root)
    for d in (root / "release", root):
        if d.is_dir() and any(d.glob("savr_*.jsonl")):
            return d
    return None


def iter_group_files(root=None, families=None, pools=None, layout="auto"):
    root = Path(root or BENCH_OUT)
    rel = release_dir(root) if layout in ("auto", "release") else None
    if layout == "release" and rel is None:
        raise FileNotFoundError(f"no release files savr_<pool>.jsonl under {root} or {root / 'release'}")
    if rel is not None:
        for p in sorted(rel.glob("savr_*.jsonl")):
            if not pools or p.stem[len("savr_"):] in pools:
                yield p
        return
    for p in sorted(root.glob("f*_groups_*.jsonl")):
        m = re.match(r"(f\d)_groups_(\w+)\.jsonl", p.name)
        if not m:
            continue
        if families and m.group(1).upper() not in {f.upper() for f in families}:
            continue
        if pools and m.group(2) not in pools:
            continue
        yield p


def load_groups(root=None, families=None, pools=None, heldout_classes=None, paths=None, layout="auto"):
    """All groups under root (default $COSAR_BENCH_OUT or bench/out/v3_full), filtered by family and pool.
    heldout_classes: None keeps all; True keeps only class_heldout groups; False drops them."""
    fams = {f.upper() for f in families} if families else None
    out = []
    for p in paths or iter_group_files(root, families, pools, layout):
        for i, line in enumerate(open(p)):
            if line.strip():
                g = group_from_dict(json.loads(line), fallback_gid=f"{Path(p).stem}_{i:05d}")
                if fams and g.family.upper() not in fams:
                    continue
                if heldout_classes is None or g.class_heldout == heldout_classes:
                    out.append(g)
    return out


def load_partition(path=None):
    p = Path(path) if path else BENCH_OUT.parent / "partition.json"
    if not p.exists():
        return None
    part = json.load(open(p))
    if part.get("fit"):
        part["fit_path"] = str(REPO / part["fit"])
    return part


def render_meta(g, render_root):
    """meta.json written by bench/step2_render.py for this group (fixed gains for evaluation), or None."""
    for sub in ("", g.split, "val", "test", "dev", "train"):
        p = Path(render_root) / sub / g.gid / "meta.json"
        if p.exists():
            return json.load(open(p))
    return None
