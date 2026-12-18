"""Construction and checkpointing of backbones and CoSAR models from configs."""
from pathlib import Path

import torch

from ..coupling.table import CouplingTable, from_pilot_fits, synthetic_table
from ..paths import ARTIFACTS, CKPT, COUPLING_PILOT, RAW, resolve
from .cosar import CoSAR


def load_table(cfg):
    c = cfg.get("coupling", {})
    src = c.get("table", "artifacts")
    if src == "synthetic":
        return synthetic_table(**c.get("synthetic", {}))
    path = resolve(c.get("path", ARTIFACTS / "coupling/khat.npz"))
    if path.exists() or path.with_suffix(".npz").exists():
        table = CouplingTable.load(path)
    else:
        fit_sound = resolve(c.get("fit_sound", COUPLING_PILOT / "results/fit_sound_heldout.pkl"))
        fit_visual = resolve(c.get("fit_visual", COUPLING_PILOT / "results/fit_visual.pkl"))
        table = from_pilot_fits(fit_sound, fit_visual, RAW)
        table.meta.update(fit_sound=str(fit_sound), fit_visual=str(fit_visual))
    if Path(str(table.meta.get("fit_sound", ""))).name == "fit_sound.pkl" and not c.get("allow_full_fit", False):
        raise ValueError("K-hat built from fit_sound.pkl, which was fitted on all EPIC videos including dev and test; "
                         "use fit_sound_heldout.pkl (bench step 6) or set coupling.allow_full_fit")
    return table


def build_backbone(cfg):
    b = cfg["backbone"]
    name = b["name"]
    if name == "stub":
        from .backbones.stub import StubBackbone
        return StubBackbone(**{k: v for k, v in b.items() if k not in ("name",)})
    path = str(resolve(b["path"]) if b.get("path") else CKPT / b["ckpt"])
    if name == "minicpmo45":
        from .backbones.minicpmo import MiniCPMoBackbone
        return MiniCPMoBackbone(path, b)
    if name in ("qwen25omni7b", "qwen3omni30b"):
        from .backbones.qwen_omni import QwenOmniBackbone
        return QwenOmniBackbone(path, b)
    raise ValueError(name)


def build_model(cfg, table=None):
    table = table or load_table(cfg)
    bb = build_backbone(cfg)
    model = CoSAR(bb, table, cfg)
    dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    return model, table


def cosar_state(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("bb.")}


def save_checkpoint(model, out_dir, extra=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(cosar=cosar_state(model), extra=extra or {}), out / "cosar_modules.pt")
    model.bb.save_adapter(out / "adapter")


def load_checkpoint(model, ckpt_dir, strict=False):
    ckpt_dir = Path(ckpt_dir)
    d = torch.load(ckpt_dir / "cosar_modules.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(d["cosar"], strict=False)
    model.bb.load_adapter(ckpt_dir / "adapter")
    return d.get("extra", {})
