"""CoSAR: a backbone with the coupling-prior module, CPA heads in the last L_b layers, the event head on the last CPA
layer and the distilled stop head (Sections 4.2 to 4.4). CPA can be switched off (factorial and baseline runs); the
coupling prior and the event head stay, because the hazard rule of CHA reads them."""
import json
import math

import torch
import torch.nn as nn

from ..paths import resolve
from .cpa import CPAContext
from .prior import AUDIO, TEXT, VISUAL, CouplingPrior


def resolve_layers(spec, n_layers, L_b):
    if isinstance(spec, (list, tuple)):
        return [int(i) % n_layers for i in spec]
    if spec == "all":
        return list(range(n_layers))
    start = {"deep": n_layers - L_b, "mid": (n_layers - L_b) // 2, "shallow": 0}[spec]
    return list(range(start, start + L_b))


class EventHead(nn.Module):
    """Onset logits for every audio token and every frame (frame mean of its visual tokens)."""

    def __init__(self, d):
        super().__init__()
        self.audio = nn.Linear(d, 1)
        self.visual = nn.Linear(d, 1)

    def forward(self, h, modality, frame):
        out = self.audio(h.float())[:, 0]
        vis = modality == VISUAL
        if vis.any():
            uniq, inv = torch.unique(frame[vis], return_inverse=True)
            s = torch.zeros(len(uniq), h.shape[-1], device=h.device).index_add_(0, inv, h[vis].float())
            c = torch.zeros(len(uniq), device=h.device).index_add_(0, inv, torch.ones(len(inv), device=h.device))
            out = out.clone()
            out[vis] = self.visual(s / c[:, None])[:, 0][inv]
        return torch.where((modality == AUDIO) | vis, out, torch.full_like(out, -30.0))


class TimeEncoding(nn.Module):
    """Additive encoding of the absolute stream time of audio and visual tokens, the OmniVinci-style temporal-encoding
    baseline (sinusoids with periods from 0.25 s to 512 s, projected by a zero-initialised linear map)."""

    def __init__(self, d, n_freq=12):
        super().__init__()
        self.register_buffer("w", 2 * math.pi / (0.25 * 2.0 ** torch.arange(n_freq).float()))
        self.proj = nn.Linear(2 * n_freq, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, time, modality):
        ang = time.float()[:, None] * self.w[None]
        e = self.proj(torch.cat([ang.sin(), ang.cos()], -1))
        return e * (modality != TEXT).float()[:, None]


class CoSAR(nn.Module):
    def __init__(self, backbone, table, cfg):
        super().__init__()
        c = cfg.get("cpa", {}) if isinstance(cfg, dict) else cfg.cpa
        self.bb = backbone
        self.cpa_on = bool(c.get("enabled", True))
        L_b, H_b = int(c.get("n_layers", 4)), int(c.get("n_heads", 4))
        self.cpa_layers = resolve_layers(c.get("layers", "deep"), backbone.n_layers, L_b)
        heads = c.get("head_index")
        hfile = c.get("head_index_file")
        if not heads and hfile:
            if resolve(hfile).exists():
                ranking = json.load(open(resolve(hfile)))["ranking"]
                heads = [ranking[str(li)][:H_b] for li in self.cpa_layers]
        self.cpa_head_index = [list(map(int, h)) for h in heads] if heads else [list(range(H_b)) for _ in self.cpa_layers]
        self.prior = CouplingPrior(table, backbone.d_model, c.get("prior_form", "type_conditioned"), c.get("init", "khat"), c.get("T_W", 8.0))
        self.prior.perturb = c.get("prior_perturb")
        dh = backbone.head_dim
        self.null_k = nn.ParameterList([nn.Parameter(torch.zeros(len(h), dh)) for h in self.cpa_head_index])
        self.null_v = nn.ParameterList([nn.Parameter(torch.zeros(len(h), dh)) for h in self.cpa_head_index])
        self.event_head = EventHead(backbone.d_model)
        self.stop_head = nn.Linear(backbone.d_model, 1)
        mcfg = cfg.get("model", {}) or {}
        self.time_enc = TimeEncoding(backbone.d_model) if mcfg.get("temporal_encoding") else None
        self.ctx = CPAContext(c.get("T_W", 8.0), c.get("p_min", 1e-3), bool(c.get("null_slot", True)))
        self.l0 = min(self.cpa_layers)
        self._keep_graph = False
        self._event_h = None
        self._type_logits = None
        layers = backbone.layers()
        layers[self.l0].register_forward_pre_hook(self._prior_hook, with_kwargs=True)
        layers[max(self.cpa_layers)].register_forward_hook(self._event_hook)
        if self.cpa_on:
            for slot, li in enumerate(self.cpa_layers):
                backbone.attention_modules()[li]._cosar = (self, slot)

    def cpa_heads_of(self, slot):
        return self.cpa_head_index[slot]

    def _prior_hook(self, module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        h = h[0] if h.dim() == 3 else h
        n = h.shape[0]
        sl = slice(len(self.ctx) - n, len(self.ctx))
        mod, frame = self.ctx.modality[sl].to(h.device), self.ctx.frame[sl].to(h.device)
        mass, pibar, la, lv = self.prior.token_prior(h, mod, frame)
        nb = self.prior.null_base(mass, pibar, mod)
        tid = torch.where(mod == AUDIO, la.argmax(-1), self.prior.n_sound + lv.argmax(-1))
        tid = torch.where((mod == AUDIO) | (mod == VISUAL), tid, torch.full_like(tid, -1))
        self.ctx.set_prior(mass, pibar, nb, tid, self._keep_graph)
        self._type_logits = (la, lv)

    def _event_hook(self, module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        self._event_h = h[0] if h.dim() == 3 else h

    def forward_segment(self, seg, cache, keep_graph=False):
        """Append a segment: returns final hidden states (n, d), event logits (n,), the cache, and the type logits."""
        self._keep_graph = keep_graph
        dev = next(self.parameters()).device
        self.ctx.begin(seg.modality.to(dev), seg.time.to(dev), seg.frame.to(dev))
        emb = self.bb.embed(seg)
        if self.time_enc is not None:
            emb = emb + self.time_enc(seg.time.to(dev), seg.modality.to(dev)).to(emb.dtype)
        hidden, cache = self.bb.run(emb, cache, seg)
        self.ctx.finish()
        ev = self.event_head(self._event_h, seg.modality.to(dev), seg.frame.to(dev))
        return hidden, ev, cache, self._type_logits

    def new_sequence(self, record=False):
        self.ctx.reset()
        self.ctx.record = record
        return self.bb.new_cache()

    def extra_parameters(self):
        """Parameters added by CoSAR on top of the backbone (Table efficiency, '+Params')."""
        mods = [self.prior, self.null_k, self.null_v, self.event_head, self.stop_head] + ([self.time_enc] if self.time_enc is not None else [])
        return sum(p.numel() for m in mods for p in m.parameters())

    def trainable(self, stage):
        groups = {"lora": self.bb.trainable_parameters(),
                  "prior": [self.prior.omega, self.prior.alpha_logit, self.prior.zeta, self.prior.global_alpha,
                            self.prior.sym_logit, self.prior.log_sigma, self.prior.global_zeta],
                  "heads": list(self.prior.type_audio.parameters()) + list(self.prior.type_visual.parameters())
                  + list(self.event_head.parameters()) + list(self.null_k) + list(self.null_v)
                  + (list(self.time_enc.parameters()) if self.time_enc is not None else []),
                  "stop": list(self.stop_head.parameters())}
        if stage == 3:
            return groups["stop"]
        return groups["lora"] + groups["prior"] + groups["heads"]
