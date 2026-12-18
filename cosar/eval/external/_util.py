"""Small parsing helpers shared by the external adapters."""
import ast
import csv
import json
import re
from pathlib import Path

from .base import LETTERS, read_json_or_jsonl, strip_letter


def load_table(path):
    """Rows of a .json / .jsonl / .csv / .parquet file."""
    path = Path(path)
    if path.suffix in (".json", ".jsonl"):
        return read_json_or_jsonl(path)
    if path.suffix == ".csv":
        return list(csv.DictReader(open(path, newline="")))
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"unsupported annotation file {path}")


def first_existing(*paths):
    for p in paths:
        if p and Path(p).exists():
            return str(p)
    return None


def pick(row, names, default=None):
    """First present, non-empty value among alternative field names."""
    for n in ([names] if isinstance(names, str) else names):
        if n in row and row[n] not in (None, ""):
            return row[n]
    return default


def hms_to_sec(s):
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return float(s)
    parts = [float(x) for x in str(s).strip().split(":")]
    out = 0.0
    for p in parts:
        out = out * 60 + p
    return out


def parse_options(opts):
    """Option texts without letters from a list, a JSON/Python-literal string or a lettered multi-line string."""
    if opts is None:
        return []
    if isinstance(opts, str):
        s = opts.strip()
        try:
            opts = json.loads(s)
        except ValueError:
            try:
                opts = ast.literal_eval(s)
            except (ValueError, SyntaxError):
                opts = [x for x in re.split(r"\n|(?<=\S)\s+(?=[A-J][\.\)]\s)", s) if x.strip()]
    if not isinstance(opts, (list, tuple)):
        opts = list(opts)
    return [strip_letter(str(o)) for o in opts]


def letter_of(ans, options=None):
    """Option letter from 'C', 'C. text', an integer index, or the text of an option."""
    if isinstance(ans, bool):
        return ""
    if isinstance(ans, int):
        return LETTERS[ans] if 0 <= ans < len(LETTERS) else ""
    ans = str(ans).strip()
    m = re.match(r"^\(?([A-J])(?:[\.\):]|\s|$)", ans)
    if m:
        return m.group(1)
    if options:
        for i, o in enumerate(options):
            if o.strip().lower() == strip_letter(ans).lower():
                return LETTERS[i]
    return ""


def yes_no(text):
    m = re.search(r"\b(yes|no)\b", (text or "").strip().lower())
    return m.group(1) if m else ""


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0
