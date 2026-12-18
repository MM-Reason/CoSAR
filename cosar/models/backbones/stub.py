"""A small causal transformer with byte-level text tokens and frozen toy encoders. It implements the Backbone
interface with a key-value cache, LoRA adapters and native CPA heads, so that the training stages, Algorithm 1 and
the real-clock harness run end to end on a CPU."""
import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..cpa import cpa_heads, probe_attention, standard_attention
from ..prior import AUDIO, TEXT, VISUAL
from .base import Backbone, Segment

SR = 16000


class LoRALinear(nn.Module):
    def __init__(self, d_in, d_out, r=4, alpha=8, owner=None):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=False)
        self.A = nn.Parameter(torch.randn(r, d_in) / math.sqrt(d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r
        self.owner = [owner]

    def forward(self, x):
        y = self.base(x)
        if self.owner[0] is None or self.owner[0].adapter_on:
            y = y + (x @ self.A.T @ self.B.T) * self.scale
        return y


def rope(x, pos, base=10000.0):
    d = x.shape[-1]
    inv = 1.0 / base ** (torch.arange(0, d, 2, device=x.device).float() / d)
    ang = pos.float()[:, None] * inv[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class StubAttention(nn.Module):
    def __init__(self, d, H, owner):
        super().__init__()
        self.H, self.dh = H, d // H
        self.q, self.k, self.v, self.o = (LoRALinear(d, d, owner=owner) for _ in range(4))
        self._cosar = None
        self._probe = None

    def forward(self, x, cache, pos):
        n = x.shape[0]
        q = rope(self.q(x).view(n, self.H, self.dh).transpose(0, 1), pos)
        k = rope(self.k(x).view(n, self.H, self.dh).transpose(0, 1), pos)
        v = self.v(x).view(n, self.H, self.dh).transpose(0, 1)
        if cache[0] is not None:
            k, v = torch.cat([cache[0], k], 1), torch.cat([cache[1], v], 1)
        cache[0], cache[1] = k, v
        scaling = 1.0 / math.sqrt(self.dh)
        out = standard_attention(q, k, v, scaling)
        if self._probe is not None:
            probe_attention(self._probe, q, k, scaling)
        if self._cosar is not None:
            model, slot = self._cosar
            heads = model.cpa_heads_of(slot)
            sl = slice(len(model.ctx) - n, len(model.ctx))
            o_cpa = cpa_heads(q[heads], k[heads], v[heads], model.null_k[slot], model.null_v[slot], model.ctx,
                              model.prior.log_prior(model.ctx.mass[sl]), model.ctx.null_base[sl], scaling, model.prior.form)
            out = out.clone()
            out[heads] = o_cpa
        return self.o(out.transpose(0, 1).reshape(n, -1))


class StubLayer(nn.Module):
    def __init__(self, d, H, owner):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn = StubAttention(d, H, owner)
        self.up, self.down = LoRALinear(d, 4 * d, owner=owner), LoRALinear(4 * d, d, owner=owner)

    def forward(self, h, cache, pos):
        h = h + self.attn(self.n1(h), cache, pos)
        return h + self.down(F.gelu(self.up(self.n2(h))))


class StubBackbone(Backbone):
    name = "stub"
    PREFIX = "<u>"
    READOUT = "<a>"

    def __init__(self, d_model=64, n_layers=4, n_heads=4, tokens_per_frame=4, audio_token_s=0.1, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.d_model, self.n_layers, self.n_heads, self.head_dim = d_model, n_layers, n_heads, d_model // n_heads
        self.n_kv_heads = n_heads
        self.vocab = 260
        self.tpf, self.r_a = tokens_per_frame, audio_token_s
        self.adapter_on = True
        self.tok = nn.Embedding(self.vocab, d_model)
        self.mod_emb = nn.Embedding(3, d_model)
        self.register_buffer("vis_proj", torch.randn(6, d_model) / math.sqrt(6))
        self.register_buffer("aud_proj", torch.randn(8, d_model) / math.sqrt(8))
        self.blocks = nn.ModuleList([StubLayer(d_model, n_heads, self) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d_model)
        for p in self.parameters():
            p.requires_grad_(False)
        for name, p in self.named_parameters():
            if name.endswith(".A") or name.endswith(".B"):
                p.requires_grad_(True)

    def token_id(self, s):
        return s.encode()[0]

    def text(self, text, time):
        ids = torch.tensor(list(text.encode("utf-8", "replace")), dtype=torch.long)
        n = len(ids)
        return Segment(ids, torch.zeros(n, dtype=torch.long), torch.full((n,), float(time)), torch.full((n,), -1, dtype=torch.long))

    def encode_chunk(self, chunk, frame_offset=0):
        toks, mods, times, frames = [], [], [], []
        for i, (f, t) in enumerate(zip(chunk.frames, chunk.frame_times)):
            x = torch.tensor(f, dtype=torch.float32) / 255.0
            H, Wd = x.shape[:2]
            quads = [x[:H // 2, :Wd // 2], x[:H // 2, Wd // 2:], x[H // 2:, :Wd // 2], x[H // 2:, Wd // 2:]][: self.tpf]
            for qd in quads:
                feat = torch.cat([qd.mean((0, 1)), qd.std((0, 1))])
                toks.append(feat @ self.vis_proj)
                mods.append(VISUAL)
                times.append(float(t))
                frames.append(frame_offset + i)
        n_a = int(round((chunk.t1 - chunk.t0) / self.r_a))
        seg = len(chunk.audio) // max(n_a, 1)
        for j in range(n_a):
            a = torch.tensor(np.asarray(chunk.audio[j * seg:(j + 1) * seg]), dtype=torch.float32)
            spec = torch.fft.rfft(a).abs() ** 2 if len(a) else torch.zeros(16)
            bands = torch.stack([b.mean() for b in torch.tensor_split(spec, 8)]) if len(spec) >= 8 else torch.zeros(8)
            toks.append(torch.log(bands + 1e-6) @ self.aud_proj / 10.0)
            mods.append(AUDIO)
            times.append(chunk.t0 + (j + 0.5) * self.r_a)
            frames.append(-1)
        if not toks:
            return Segment(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long), torch.zeros(0), torch.zeros(0, dtype=torch.long))
        order = np.argsort(np.array(times), kind="stable")
        emb = torch.stack(toks)[order]
        m = torch.tensor(mods)[order]
        return Segment(torch.full((len(order),), -1, dtype=torch.long), m, torch.tensor(times)[order], torch.tensor(frames)[order], emb)

    def embed(self, seg):
        e = self.tok(seg.ids.clamp_min(0))
        if seg.embeds is not None:
            mm = seg.ids < 0
            e = torch.where(mm[:, None], seg.embeds.to(e.dtype), e)
        return e + self.mod_emb(seg.modality)

    def layers(self):
        return list(self.blocks)

    def attention_modules(self):
        return [b.attn for b in self.blocks]

    def new_cache(self):
        return [[None, None] for _ in self.blocks]

    def cache_len(self, cache):
        return 0 if cache is None or cache[0][0] is None else cache[0][0].shape[1]

    def crop_cache(self, cache, n):
        for c in cache:
            if c[0] is not None:
                c[0], c[1] = c[0][:, :n], c[1][:, :n]
        return cache

    def run(self, embeds, cache, seg=None):
        cache = self.new_cache() if cache is None else cache
        pos = self.cache_len(cache) + torch.arange(embeds.shape[0])
        h = embeds
        for blk, c in zip(self.blocks, cache):
            h = blk(h, c, pos)
        return self.norm(h), cache

    def logits(self, hidden):
        return hidden @ self.tok.weight.T / math.sqrt(self.d_model)

    @contextmanager
    def disable_adapter(self):
        self.adapter_on = False
        try:
            yield
        finally:
            self.adapter_on = True

    def stop_ids(self):
        return {10}

    def decode(self, ids):
        return bytes(int(i) % 256 for i in ids).decode("utf-8", "replace")
