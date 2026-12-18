"""Pieces shared by the training stages: model, data and media construction from a config, the teacher-forced
forward pass of one item, optimizer, checkpoint swap for the reference policy, and the run directory."""
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from ..data.annotations import Annotations
from ..data.groups import render_meta
from ..data.stream import StreamBuilder
from ..eval.savr import build_media
from ..models.build import build_model, load_checkpoint, save_checkpoint
from ..models.session import onset_targets, training_sequence
from ..paths import BENCH_RENDER, CODE, RUNS, resolve
from ..utils.config import load_config
from ..utils.io import Logger, seed_all
from .losses import det_loss, sft_loss, syncra_loss


def setup(argv_cfg, overrides, stage):
    cfg = load_config(argv_cfg, overrides)
    seed_all(int(cfg.get("seed", 0)))
    od = Path(cfg["out_dir"]) if cfg.get("out_dir") else RUNS / cfg.get("name", "run")
    out = (od if od.is_absolute() else CODE / od) / f"stage{stage}"
    out.mkdir(parents=True, exist_ok=True)
    cfg.dump(out / "config.yaml")
    return cfg, out, Logger(out)


def make_builder(cfg, table, train=True):
    ann = None
    if cfg.get("train", {}).get("det_annotations", True) and cfg.get("data", {}).get("media", "ffmpeg") != "synthetic":
        try:
            ann = Annotations(table)
        except FileNotFoundError:
            ann = None
    root = resolve(cfg.get("data", {}).get("render_root") or BENCH_RENDER)
    return StreamBuilder(build_media(cfg), table, ann, cfg.get("stream", {}).get("chunk_s", 0.5),
                         render_meta_fn=lambda g: render_meta(g, root), train=train)


def make_model(cfg, table=None, init_from=None):
    model, table = build_model(cfg, table)
    if init_from:
        load_checkpoint(model, init_from)
    return model, table


def optimizer(model, stage, cfg):
    t = cfg.get("train", {})
    params = [p for p in model.trainable(stage) if p.requires_grad]
    for p in params:
        p.requires_grad_(True)
    lr = float(t.get(f"lr_stage{stage}", t.get("lr", 1e-4)))
    return torch.optim.AdamW(params, lr=lr, weight_decay=float(t.get("weight_decay", 0.0))), params


def frame_s(cfg):
    return 1.0 / float(cfg.get("stream", {}).get("fps", 2.0))


def t_cut_of(item):
    """End of the teacher-forced prefix of Eq. (sft): the chunk boundary at or after max(tau_q, tau_ev)."""
    return max(item.tau_q, item.tau_ev)


def load_item(builder, item, t_cut=None, mute=False, blank=False, rng=None):
    """Chunks up to the chunk boundary at or after t_cut (default max(tau_q, tau_ev)) and the events inside them."""
    t_cut = t_cut_of(item) if t_cut is None else t_cut
    n = max(1, int(-(-(t_cut - item.t_start) // builder.chunk_s)))
    t_load = min(item.t_start + builder.chunk_s * n, max(item.t_end, t_cut))
    chunks, events = builder.load(item, t_end=t_load, mute=mute, blank=blank, rng=rng)
    return chunks, events, t_load


def forward_item(model, item, cfg, loaded, answer_text=None):
    """Teacher-forced pass of one item on loaded = load_item(...). Returns the loss terms the objectives combine."""
    chunks, events, t_load = loaded
    bb = model.bb
    seq, targets, ans_ids = training_sequence(bb, chunks, item, t_load, answer_text)
    model.new_sequence(record=False)
    hidden, ev, _, type_logits = model.forward_segment(seq, None, keep_graph=True)
    out = dict(seq=seq, hidden=hidden, ev=ev, n_tokens=len(seq), targets=targets, ans_ids=ans_ids)
    out["sft"], out["ans_logits"] = sft_loss(model, hidden, targets, ans_ids)
    onset, ctype = onset_targets(seq, events, frame_s(cfg), getattr(bb, "r_a", getattr(bb, "audio_token_s", 0.04)))
    out["det"] = det_loss(ev, type_logits, seq.modality, seq.frame, onset, ctype, model.prior.n_sound)
    out["syncra"] = syncra_loss(hidden, seq.modality, seq.time, cfg.get("stream", {}).get("chunk_s", 0.5))
    return out


def readout_logprobs(model, item, loaded):
    """Full-vocabulary log-probabilities of the first answer token after the readout prompt (Stage 2 policy)."""
    chunks, _, t_load = loaded
    seq, _, _ = training_sequence(model.bb, chunks, item, t_load, "")
    model.new_sequence(record=False)
    hidden, _, _, _ = model.forward_segment(seq, None, keep_graph=torch.is_grad_enabled())
    return torch.log_softmax(model.bb.logits(hidden[-1:]).float()[0], -1)


def answer_logprob(model, out):
    """Summed log-probability of the answer tokens of a forward_item output."""
    lp = torch.log_softmax(out["ans_logits"], -1)
    return lp[torch.arange(len(out["ans_ids"])), out["ans_ids"].to(lp.device)].sum()


def trainable_state(model, stage=1):
    names = {id(p) for p in model.trainable(stage)}
    return {n: p.detach().clone() for n, p in model.named_parameters() if id(p) in names}


@contextmanager
def swapped(model, state):
    """Temporarily load another value of the trainable parameters (the reference policy of Eq. grpo)."""
    params = dict(model.named_parameters())
    saved = {n: params[n].detach().clone() for n in state}
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v)
    try:
        yield
    finally:
        with torch.no_grad():
            for n, v in saved.items():
                params[n].copy_(v)


def finish(model, out, log, extra=None):
    save_checkpoint(model, out / "ckpt", extra)
    json.dump(extra or {}, open(out / "done.json", "w"), indent=1, default=str)
    log(event="saved", path=str(out / "ckpt"))
