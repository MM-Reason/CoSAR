"""YAML configs with single inheritance (`base: <relative path>`) and dotted command-line overrides (key.sub=value)."""
import copy
import json
from pathlib import Path

import yaml


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path, overrides=(), _top=True):
    path = Path(path)
    cfg = yaml.safe_load(open(path)) or {}
    bases = cfg.pop("base", None)
    if bases:
        merged = {}
        for b in [bases] if isinstance(bases, str) else bases:
            merged = deep_merge(merged, load_config(path.parent / b, (), False))
        cfg = deep_merge(merged, cfg)
    for o in overrides:
        set_dotted(cfg, *o.split("=", 1))
    if _top:
        cfg.setdefault("name", path.stem)
    return Cfg(cfg)


def set_dotted(cfg, key, value):
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(value)


class Cfg(dict):
    """dict with attribute access; nested dicts are wrapped on access."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError:
            raise AttributeError(k)
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def get(self, k, default=None):
        v = super().get(k, default)
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def dump(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(json.loads(json.dumps(self)), open(path, "w"), sort_keys=False)
