"""Discover runs from configs/MANIFEST.tsv and the runs directory and turn them into one DataFrame per paper table.

Rate metrics are returned in percent, latencies in seconds. Missing runs give NaN, never an exception."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..eval import metrics as M
from ..paths import CODE, RUNS

MANIFEST = CODE / "configs" / "MANIFEST.tsv"
BACKBONES = {"minicpmo45": "MiniCPM-o 4.5", "qwen25omni7b": "Qwen2.5-Omni-7B", "qwen3omni30b": "Qwen3-Omni-30B-A3B"}
RATE_PREFIXES = ("Acc", "GAcc", "ARI", "BAcc", "OffF1", "OffECE", "PR", "TWA", "MuteGap", "AULC")  # TWA also covers TWAq
FIXED_TAGS = ("fixed1", "fixed2", "fixed4", "fixed8", "fixed16", "fixed32")
STREAMING_EXTERNAL = ("videollm_online", "dispider")
NAN = float("nan")

EXT_ALIASES = {
    "AVTrace": ("avtrace",), "DAVE": ("dave",), "MMA": ("mmabench", "mma"), "AV-Conf.": ("avconfusebench", "avconfuse", "avconf"),
    "AVH": ("avhbench", "avh"), "PhoStr.": ("phostream", "phostr"), "StrB-O": ("streamingbench", "strb"),
    "D-Omni": ("dailyomni", "domni"), "WorldS.": ("worldsense", "worlds"), "V-MME": ("videomme", "vmme"),
}
EXT_COLS = {"ext_av": ["AVTrace", "DAVE", "MMA", "AVH"], "ext_gen": ["PhoStr.", "StrB-O", "D-Omni", "WorldS.", "V-MME"]}

# (output column, kind, metric); kind: ctrl = pool at the row's deployment controller, orc = pool at `oracle`,
# nat / natorc = the same on the natural pool, aulc = sweep area. Main table: accuracy-type columns at
# `oracle`, PR and TWAq at the deployment controller.
SPECS = {
    "main": [(m, "orc", m) for m in ("Acc", "GAcc", "ARI", "BAcc", "OffF1")] + [("PR", "ctrl", "PR"), ("TWAq", "ctrl", "TWAq")]
            + [("nat_Acc", "natorc", "Acc"), ("nat_BAcc", "natorc", "BAcc"), ("nat_PR", "nat", "PR"), ("nat_TWAq", "nat", "TWAq")],
    "abl_cigt": [("GAcc", "ctrl", "GAcc"), ("ARI", "ctrl", "ARI"), ("nat_Acc", "nat", "Acc")],
    "abl_cpa": [("BAcc", "ctrl", "BAcc"), ("BAcc_namb>=5", "ctrl", "BAcc_namb>=5"), ("OffF1", "ctrl", "OffF1")],
    "abl_cha": [("PR", "ctrl", "PR"), ("TWAq", "ctrl", "TWAq"), ("AULC", "aulc", "AULC")],
    "factorial": [(m, "ctrl", m) for m in ("GAcc", "BAcc", "OffF1", "TWAq")],
    "transfer": [(m, "ctrl", m) for m in ("GAcc", "BAcc", "TWAq")],
}
AULC_LMAX = 30.0
MANIFEST_ID = {"main": "tab:main", "ext_av": "tab:main", "ext_gen": "tab:main", "efficiency": "tab:main", "abl_cigt": "tab:abl_cigt",
               "abl_cpa": "tab:abl_cpa", "abl_cha": "tab:abl_cha", "factorial": "tab:factorial", "transfer": "tab:transfer"}
TABLE_IDS = tuple(MANIFEST_ID)


def load_manifest(path=MANIFEST):
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    df["name"] = [Path(c).stem for c in df["config"]]
    df["controllers"] = [[t for t in c.split(";") if t] for c in df["controllers_evaluated"]]
    df["ids"] = [{p.strip() for p in t.split(" + ")} | {re.sub(r"\s*\(.*\)$", "", p.strip()) for p in t.split(" + ")}
                 for t in df["table_or_figure"]]
    return df


def entries(table_id, manifest=None):
    m = load_manifest() if manifest is None else manifest
    return m[[table_id in ids for ids in m["ids"]]].reset_index(drop=True)


def split_name(name):
    head, _, rest = name.partition("_")
    return (head, rest) if head in BACKBONES else ("", name)


def primary_tag(controllers):
    for t in ("cha", "trigger", "immediate"):
        if t in controllers:
            return t
    return controllers[0] if controllers else "immediate"


def read_jsonl_tolerant(path):
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def load_rows(runs, name, pool, tag, suffix=""):
    """Prediction rows of runs/<name>/eval/<pool>/<tag><suffix>.jsonl, or None."""
    p = Path(runs) / name / "eval" / pool / f"{tag}{suffix}.jsonl"
    try:
        rows = read_jsonl_tolerant(p) if p.exists() else None
    except OSError:
        rows = None
    return rows or None


def load_json(path):
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError):
        return None


def scaled(d):
    return {k: (v * 100 if k.startswith(RATE_PREFIXES) and isinstance(v, float) else v) for k, v in d.items()}


def metrics_of(rows, rows_mute=None, edges=None):
    """All metrics of summarize() (rates in percent); empty dict without rows."""
    return scaled(M.summarize(rows, rows_mute, edges=edges)) if rows else {}


def point(rows):
    """(mean latency, accuracy) of a controller run."""
    return (M.mean_latency(rows), M.acc(rows)) if rows else None


def sweep_points(runs, pool, sources, rows_filter=None):
    """sources: iterable of (name, tag); missing runs are skipped."""
    pts = []
    for name, tag in sources:
        rows = load_rows(runs, name, pool, tag)
        if rows and rows_filter:
            rows = [r for r in rows if rows_filter(r)]
        p = point(rows)
        if p:
            pts.append(p)
    return pts


def aulc_percent(pts):
    return 100 * M.aulc(pts, AULC_LMAX) if pts else NAN


def lambda_names(manifest):
    return list(manifest[manifest["config"].str.startswith("sweeps/lambda/")]["name"])


def _aulc_sources(tag, name, manifest):
    if tag in FIXED_TAGS or tag.startswith("fixed"):
        return [(n, t) for n in entries("tab:abl_cha", manifest)["name"] for t in FIXED_TAGS if n == t]
    if tag == "hazard_typed_offscreen":
        return [(name, tag)] + [(n, "cha") for n in lambda_names(manifest)]
    return [(name, tag)]


def ext_score(runs, name, aliases):
    d = Path(runs) / name / "ext"
    if not d.is_dir():
        return NAN
    for p in sorted(d.glob("*.jsonl")):
        stem = re.sub(r"[^a-z0-9]", "", p.stem.lower())
        if any(stem == a or stem.startswith(a) for a in aliases):
            rows = read_jsonl_tolerant(p)
            vals = [float(r["score"]) for r in rows if r.get("score") is not None]
            return 100 * float(np.mean(vals)) if vals else NAN
    return NAN


def efficiency_of(runs, name):
    e = load_json(Path(runs) / name / "efficiency.json")
    if not e:
        return {}
    lat = e.get("per_step_latency_ms")
    return {"ms/step": float(np.mean(lat)) if lat is not None else NAN, "Memory": e.get("peak_mem_gb", NAN),
            "Throughput": e.get("throughput_tok_s", NAN), "RTF": e.get("rtf", NAN), "+Params": e.get("extra_params", NAN)}


def _bootstrap(rows, metric, n):
    fn = {"Acc": M.acc, "GAcc": M.gacc, "ARI": M.ari, "PR": M.premature_rate, "TWA": M.twa, "TWAq": M.twa_q, "OffF1": M.off_f1,
          "BAcc": lambda r: M.bacc(r).get("BAcc", NAN)}.get(metric)
    if fn is None or not rows:
        return NAN, NAN
    lo, hi = M.bootstrap(rows, fn, n)
    return 100 * lo, 100 * hi


def _row_values(runs, name, tag, pool, natural_pool, spec, manifest, boot, filt=None):
    cache, out = {}, {}

    def get(kind):
        pl = natural_pool if kind in ("nat", "natorc") else pool
        tg = "oracle" if kind in ("orc", "natorc") else tag
        if (pl, tg) not in cache:
            rows = load_rows(runs, name, pl, tg)
            if rows is None and tg == "oracle" and split_name(name)[1] == "streamready":
                rows = load_rows(runs, split_name(name)[0] + "_zeroshot", pl, tg)  # frozen backbone: oracle answers = zero-shot
            if rows and filt:
                rows = [r for r in rows if r.get(filt)] or None
            cache[(pl, tg)] = (rows, metrics_of(rows))
        return cache[(pl, tg)]

    for col, kind, metric in spec:
        if kind == "aulc":
            rows, _ = get("ctrl")
            out[col] = aulc_percent(sweep_points(runs, pool, _aulc_sources(tag, name, manifest))) if rows else NAN
            continue
        rows, met = get(kind)
        out[col] = met.get(metric, NAN)
        if boot:
            out[col + "_lo"], out[col + "_hi"] = _bootstrap(rows, metric, boot)
    return out


def _synthetic_transfer(manifest):
    """Rows of tab:transfer that are not separate configs: other pools of the main CoSAR run and the three backbones."""
    rows = [dict(name="minicpmo45_cosar", row=lbl, pool_key=key, group="domain", tag="cha")
            for lbl, key in (("Inserted (in-domain)", "test"), ("Natural kitchen", "natural_kitchen"), ("Held-out sound classes", "heldout"))]
    rows += [dict(name=f"{b}_cosar", row=lbl, pool_key="test", group="size", tag="cha")
             for b, lbl in (("qwen25omni7b", "7B"), ("minicpmo45", "8B"), ("qwen3omni30b", "30B"))]
    return rows


def table_rows(table_id, pool="test", runs_root=None, natural_pool="natural", boot=0, manifest=None):
    """One row per manifest row of the table with the metric columns of the paper table (rates in percent).
    table_id: main, ext_av, ext_gen, abl_cigt, abl_cpa, abl_cha, factorial, transfer, efficiency (a leading 'tab:' is accepted)."""
    table_id = table_id.replace("tab:", "")
    runs = Path(runs_root) if runs_root else RUNS
    man = load_manifest() if manifest is None else manifest
    recs = []
    if table_id not in MANIFEST_ID:
        raise KeyError(f"unknown table {table_id}")
    ent = entries(MANIFEST_ID[table_id], man)
    for _, e in ent.iterrows():
        name, tag = e["name"], primary_tag(e["controllers"])
        bb, method = split_name(name)
        rec = dict(config=e["config"], name=name, row=e["row"], backbone=bb, method=method, tag=tag, group="")
        if table_id in EXT_COLS:
            rec.update({c: ext_score(runs, name, EXT_ALIASES[c]) for c in EXT_COLS[table_id]})
        elif table_id == "efficiency":
            if method in ("zeroshot", "cosar"):
                rec.update(efficiency_of(runs, name))
        else:
            rec.update(_row_values(runs, name, tag, pool, natural_pool, SPECS[table_id], man, boot))
            rec["n"] = len(load_rows(runs, name, pool, tag) or [])
        if table_id == "factorial":
            f = re.search(r"cigt(\d)_cpa(\d)_cha(\d)", name)
            rec.update(cigt=int(f[1]), cpa=int(f[2]), cha=int(f[3]))
        recs.append(rec)
    if table_id == "transfer":
        spec = SPECS["transfer"]
        for s in _synthetic_transfer(man):
            pl = pool if s["pool_key"] in ("test", "heldout") else s["pool_key"]
            rec = dict(config="", name=s["name"], row=s["row"], backbone=split_name(s["name"])[0], method="cosar", tag=s["tag"], group=s["group"])
            rec.update(_row_values(runs, s["name"], s["tag"], pl, natural_pool, spec, man, boot,
                                   filt="class_heldout" if s["pool_key"] == "heldout" else None))
            recs.append(rec)
        for r in recs:
            if not r["group"]:
                r["group"] = "ngroups"
    if table_id == "main":
        for ext in STREAMING_EXTERNAL:
            rows = load_rows(runs, ext, pool, "native")
            if rows is None:
                continue
            vals = _row_values(runs, ext, "native", pool, natural_pool, SPECS["main"], man, boot)
            for bb in BACKBONES:
                recs.append(dict(config="", name=ext, row=ext, backbone=bb, method=ext, tag="native", group="", n=len(rows), **vals))
    df = pd.DataFrame(recs)
    if table_id == "efficiency":
        for c in ("ms/step", "Memory", "Throughput", "RTF", "+Params"):
            if c not in df:
                df[c] = NAN
        df = df[df["method"].isin(["zeroshot", "cosar"])].reset_index(drop=True)
    return df
