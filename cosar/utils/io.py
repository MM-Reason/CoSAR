import json
import random
import sys
import time
from pathlib import Path

import numpy as np


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def write_jsonl(path, rows, mode="w"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r, default=_default) + "\n")


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


class Logger:
    def __init__(self, out_dir, name="log"):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.f = open(self.out / f"{name}.jsonl", "a")
        self.t0 = time.time()

    def __call__(self, **rec):
        rec = dict(rec, elapsed_min=round((time.time() - self.t0) / 60, 2))
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        line = json.dumps(rec, default=_default)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()
