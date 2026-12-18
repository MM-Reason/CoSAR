"""Splits a prediction file written with --reason (explicit reasoning) into two files over the same rows: the direct
answer read at the answer step before any reasoning (<stem>_direct.jsonl) and the answer read after the reasoning
(<stem>_reasoned.jsonl, with the option probabilities after reasoning), so that both are scored by cosar.eval.score and
compared by cosar.eval.paired on identical rows and groups.

python -m cosar.eval.reason_split runs/<run>/eval/test_sub/oracle_reason256.jsonl"""
import argparse
from pathlib import Path

from ..utils.io import read_jsonl, write_jsonl

REASON_KEYS = ("reasoning", "probs_reason", "answer_direct", "n_reason_tokens", "reason_truncated")


def split(rows):
    """The reasoned file keeps the reasoning fields, so cosar.eval.score also reports the reasoning statistics."""
    direct, reasoned = [], []
    for r in rows:
        base = {k: v for k, v in r.items() if k not in REASON_KEYS}
        direct.append(dict(base, answer_pred=r["answer_direct"], correct=r["answer_direct"] == r["answer_true"]))
        reasoned.append(dict(r, probs=r.get("probs_reason", r.get("probs"))))
        reasoned[-1].pop("reasoning", None)
    return direct, reasoned


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    args = ap.parse_args(argv)
    p = Path(args.pred)
    rows = [r for r in read_jsonl(p) if "answer_direct" in r]
    direct, reasoned = split(rows)
    write_jsonl(p.with_name(p.stem + "_direct.jsonl"), direct)
    write_jsonl(p.with_name(p.stem + "_reasoned.jsonl"), reasoned)
    print(f"{len(rows)} rows -> {p.stem}_direct.jsonl, {p.stem}_reasoned.jsonl")


if __name__ == "__main__":
    main()
