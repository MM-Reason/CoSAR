"""Summarise the H1/H2 and H5 judgements (gist v9): H1 acceptance per family with a Wilson 95% interval (a family below
90% is rebuilt and resampled), the reasons for rejection, H2 accuracy of the evidence time within 1 s, and the H5
agreement rate with the templates that failed. Writes H1H2H5_results.md.
On the v2 page H2 defaults to accurate (stored as "default") and is changed only when the reviewer marks it early or late.

  python bench/h1_review/score_h1.py
"""
import csv
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
H1 = {"ok": "correct", "wrong": "wrong answer", "ambiguous": "ambiguous question", "no_sound": "sound not audible"}
H2 = {"ok": "accurate", "default": "accurate (default, unchanged)", "early": "early", "late": "late"}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rows(name):
    f = HERE / name
    return list(csv.DictReader(open(f))) if f.exists() else []


def main():
    items = json.load(open(HERE / "items.json"))
    total = Counter(it["family"] for it in items)
    j = [r for r in rows("H1H2_judgements.csv") if r["h1"] and r["h2"]]
    out = ["# H1, H2 and H5 results (natural part of the SAVR-Bench test pool)", ""]
    out += ["## H1: labels", "", "| Family | Judged / items | Accepted | Rate | 95% CI | " + " | ".join(H1[k] for k in list(H1)[1:]) + " |",
            "|---|---|---|---|---|" + "---|" * (len(H1) - 1)]
    by = defaultdict(list)
    for r in j:
        by[r["family"]].append(r)
    for fam in sorted(total):
        rs = by[fam]
        c = Counter(r["h1"] for r in rs)
        n, k = len(rs), c["ok"]
        lo, hi = wilson(k, n)
        out.append(f"| {fam} | {n} / {total[fam]} | {k} | {k / n:.3f} | {lo:.3f} to {hi:.3f} | "
                   + " | ".join(str(c[x]) for x in list(H1)[1:]) + " |" if n else f"| {fam} | 0 / {total[fam]} | | | | |")
    out += ["", "## H2: evidence time within 1 s", "", "| Family | Judged | Accurate | Rate | of which by default | Early | Late |", "|---|---|---|---|---|---|---|"]
    for fam in sorted(total):
        c = Counter(r["h2"] for r in by[fam])
        n = len(by[fam])
        if n:
            k = c["ok"] + c["default"]
            out.append(f"| {fam} | {n} | {k} | {k / n:.3f} | {c['default']} | {c['early']} | {c['late']} |")
    bad = [r for r in j if r["h1"] != "ok" or r["h2"] not in ("ok", "default") or r["note"]]
    if bad:
        out += ["", "### Rejected or annotated items", ""]
        out += [f"- {r['idx']} {r['gid']}: H1 {H1.get(r['h1'], r['h1'])}, H2 {H2.get(r['h2'], r['h2'])}; {r['note']}" for r in bad]
    h5i = {x["idx"]: x for x in json.load(open(HERE / "h5_items.json"))}
    h5 = [r for r in rows("H5_judgements.csv") if r["verdict"]]
    if h5:
        k = sum(r["verdict"] == "same" for r in h5)
        out += ["", "## H5: paraphrases", "", f"Agreement {k} / {len(h5)} = {k / len(h5):.3f} (items: {len(h5i)})."]
        for r in h5:
            if r["verdict"] != "same":
                x = h5i[int(r["idx"])]
                out.append(f"- {r['idx']} {x['family']} {x['form']}: template \"{x['template']}\"; paraphrase \"{x['paraphrase']}\"; {r['note']}")
    (HERE / "H1H2H5_results.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
