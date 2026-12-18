"""Coupling-Prior Attention (Section 4.3): biased logits b_ij = 1[m_i != m_j] max(log p_i(Delta_ij), log p_min)
between audio and visual tokens, a null slot with logit q.k_null/sqrt(d) + log S_i(0) - log((1 - pibar_i) T_W / n_i),
and the binding posterior eta read from the renormalised attention weights.

The same function serves the stub backbone and the Hugging Face backbones (through the attention interface in
backbones/hf_common.py). Queries are always the last Lq of the Lk cached tokens (batch size one), so incremental
decoding with a key-value cache and a full forward pass go through the same code."""
import math

import torch
import torch.nn.functional as F

from ..coupling.kernels import BIN, NBIN, W
from .prior import AUDIO, TEXT, VISUAL


class CPAContext:
    """Metadata of every token in the sequence (modality, timestamp, frame id) and the cached coupling prior of each
    token, plus the binding posterior averaged over CPA heads when record=True."""

    def __init__(self, T_W=8.0, p_min=1e-3, null_slot=True, record=False, topk=32, q_block=1024):
        self.T_W, self.log_pmin, self.null_slot = T_W, math.log(p_min), null_slot
        self.record, self.topk, self.q_block = record, topk, q_block
        self.reset()

    def reset(self):
        self.modality = torch.zeros(0, dtype=torch.long)
        self.time = torch.zeros(0)
        self.frame = torch.zeros(0, dtype=torch.long)
        self.mass = torch.zeros(0, NBIN)
        self.pibar = torch.zeros(0)
        self.null_base = torch.zeros(0)
        self.type_id = torch.zeros(0, dtype=torch.long)
        self.type_logits = None
        self.eta_null = torch.zeros(0)
        self.eta_rows = {}
        self.readout_attn = None
        self.want_readout = False
        self._acc = None
        self.prior_ready = 0

    def __len__(self):
        return len(self.modality)

    def to(self, device):
        for k in ("modality", "time", "frame", "mass", "pibar", "null_base", "type_id", "eta_null"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def begin(self, modality, time, frame):
        dev = modality.device
        self.modality = torch.cat([self.modality.to(dev), modality])
        self.time = torch.cat([self.time.to(dev), time.float()])
        self.frame = torch.cat([self.frame.to(dev), frame])
        self._acc = None

    def set_prior(self, mass, pibar, null_base, type_id, keep_graph):
        if not keep_graph:
            mass, pibar, null_base = mass.detach(), pibar.detach(), null_base.detach()
        n_old = len(self.modality) - mass.shape[0]
        self.mass = torch.cat([self.mass[:n_old].to(mass.device), mass])
        self.pibar = torch.cat([self.pibar[:n_old].to(mass.device), pibar])
        self.null_base = torch.cat([self.null_base[:n_old].to(mass.device), null_base])
        self.type_id = torch.cat([self.type_id[:n_old].to(mass.device), type_id])
        self.prior_ready = len(self.mass)

    def log_prior(self, prior_module, sl):
        return prior_module.log_prior(self.mass[sl])

    def crop(self, n):
        for k in ("modality", "time", "frame", "mass", "pibar", "null_base", "type_id", "eta_null"):
            setattr(self, k, getattr(self, k)[:n])
        self.prior_ready = min(self.prior_ready, n)
        self.eta_rows = {i: v for i, v in self.eta_rows.items() if i < n}

    def accumulate(self, offset, eta_dense, eta_null):
        if self._acc is None:
            self._acc = [offset, eta_dense.detach(), eta_null.detach(), 1]
        else:
            self._acc[1] = self._acc[1] + eta_dense.detach()
            self._acc[2] = self._acc[2] + eta_null.detach()
            self._acc[3] += 1

    def finish(self):
        """Average the binding posterior over the CPA layers of this forward pass and store it sparsely per query."""
        if self._acc is None:
            return
        offset, dense, null, cnt = self._acc
        dense, null = dense / cnt, null / cnt
        old = self.eta_null[:offset].to(null.device)
        gap = torch.full((offset - len(old),), float("nan"), device=null.device)
        self.eta_null = torch.cat([old, gap, null])
        k = min(self.topk, dense.shape[-1])
        vals, idx = dense.topk(k, -1)
        for i in range(dense.shape[0]):
            keep = vals[i] > 1e-4
            if keep.any():
                self.eta_rows[offset + i] = (idx[i][keep].cpu(), vals[i][keep].cpu())
        self._acc = None


def causal_mask(Lq, Lk, device):
    off = Lk - Lq
    return torch.arange(Lk, device=device)[None, :] <= (off + torch.arange(Lq, device=device))[:, None]


def cpa_heads(q, k, v, k_null, v_null, ctx, log_prior, null_base, scaling, prior_form="type_conditioned"):
    """q: (Hb, Lq, dh); k, v: (Hb, Lk, dh); k_null, v_null: (Hb, dh); log_prior: (Lq, 64) log densities of the
    queries; null_base: (Lq,) from CouplingPrior.null_base. Returns the head outputs (Hb, Lq, dh)."""
    Hb, Lq, dh = q.shape
    Lk = k.shape[1]
    off = Lk - Lq
    mod, tim = ctx.modality[:Lk].to(q.device), ctx.time[:Lk].to(q.device)
    outs = []
    for b0 in range(0, Lq, ctx.q_block):
        b1 = min(Lq, b0 + ctx.q_block)
        mq, tq = mod[off + b0: off + b1], tim[off + b0: off + b1]
        s = torch.einsum("hqd,hkd->hqk", q[:, b0:b1].float(), k.float()) * scaling
        cross = (mq[:, None] != mod[None, :]) & (mq[:, None] != TEXT) & (mod[None, :] != TEXT)
        delta = torch.where(mq[:, None] == AUDIO, tq[:, None] - tim[None, :], tim[None, :] - tq[:, None])
        bins = torch.floor((delta + W) / BIN).long()
        valid = (bins >= 0) & (bins < NBIN)
        lp = torch.gather(log_prior[b0:b1].float(), 1, bins.clamp(0, NBIN - 1))
        lp = torch.where(valid, lp, torch.full_like(lp, -math.inf))
        bias = torch.where(cross, torch.clamp(lp, min=ctx.log_pmin), torch.zeros_like(lp))
        if prior_form == "none":
            bias = torch.zeros_like(bias)
        cm = torch.arange(Lk, device=q.device)[None, :] <= (off + torch.arange(b0, b1, device=q.device))[:, None]
        s = (s + bias[None]).masked_fill(~cm[None], -math.inf)
        lag = tq[:, None] - tim[None, :]
        inwin = cross & cm & (lag >= 0) & (lag <= ctx.T_W)
        if ctx.null_slot:
            n = inwin.sum(-1).clamp_min(1).float()
            zn = (q[:, b0:b1].float() @ k_null.float()[..., None])[..., 0] * scaling + null_base[b0:b1].float()[None] + n.log()[None]
            a = torch.softmax(torch.cat([s, zn[..., None]], -1), -1)
            a_keys, a_null = a[..., :Lk], a[..., Lk]
        else:
            a_keys = torch.softmax(s, -1)
            a_null = torch.zeros(a_keys.shape[:-1], device=q.device)
        o = torch.einsum("hqk,hkd->hqd", a_keys, v.float()) + a_null[..., None] * v_null.float()[:, None, :]
        outs.append(o.to(v.dtype))
        if ctx.record:
            ac = a_keys * inwin[None]
            den = ac.sum(-1) + a_null + 1e-12
            ctx_eta = (ac / den[..., None]).mean(0)
            ctx_null = torch.where(mq != TEXT, (a_null / den).mean(0), torch.full_like(den[0], float("nan")))
            if b0 == 0:
                rows, nulls = [ctx_eta], [ctx_null]
            else:
                rows.append(ctx_eta)
                nulls.append(ctx_null)
        if ctx.want_readout and b1 == Lq:
            ctx.readout_attn = a_keys.mean(0)[-1].detach()
    if ctx.record:
        ctx.accumulate(off, torch.cat(rows, 0), torch.cat(nulls, 0))
    return torch.cat(outs, 1)


def standard_attention(q, k, v, scaling):
    """Causal softmax attention for (H, Lq, dh) queries over (H, Lk, dh) keys, queries being the last Lq tokens."""
    Lq, Lk = q.shape[1], k.shape[1]
    mask = causal_mask(Lq, Lk, q.device)
    return F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask[None, None], scale=scaling)[0]


def probe_attention(probe, q, k, scaling):
    """Attention statistics of one layer for head selection and the RQ2 analysis, without changing the output.
    probe: dict with 'ctx' and lists 'cross' (per-head mass of audio and visual queries on in-window keys of the other
    modality) and/or 'audio_share' (mass of the readout token on audio keys, mean over heads). q, k: (H, Lq/Lk, dh)."""
    ctx = probe["ctx"]
    Lq, Lk = q.shape[1], k.shape[1]
    off = Lk - Lq
    mod, tim = ctx.modality[:Lk].to(q.device), ctx.time[:Lk].to(q.device)
    s = torch.einsum("hqd,hkd->hqk", q.float(), k.float()) * scaling
    s = s.masked_fill(~causal_mask(Lq, Lk, q.device)[None], -math.inf)
    a = torch.softmax(s, -1)
    mq, tq = mod[off:], tim[off:]
    if "cross" in probe:
        cross = (mq[:, None] != mod[None]) & (mq[:, None] != TEXT) & (mod[None] != TEXT)
        near = (tq[:, None] - tim[None]).abs() <= ctx.T_W
        sel = mq != TEXT
        if sel.any():
            probe["cross"].append((a * (cross & near)[None]).sum(-1)[:, sel].mean(-1).cpu())
    if "audio_share" in probe and ctx.want_readout:
        probe["audio_share"].append(float((a[:, -1] * (mod == AUDIO)[None]).sum(-1).mean()))
