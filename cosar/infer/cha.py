"""Coupling-Hazard Answering (Section 4.4): event detection with non-maximum suppression, anchor selection, the
arrival state arr(t) of Eq. (arrival), and the hazard law of the anchor read from the cached token prior."""
import math
from dataclasses import dataclass

import numpy as np
import torch

from ..coupling.hazard import AUDIO as A_, VISUAL as V_, ArrivalLaw, arrival_mass
from ..models.prior import AUDIO, VISUAL


@dataclass
class Detected:
    modality: int
    onset: float
    prob: float
    type_id: int
    unit: list

    @property
    def mod_name(self):
        return "audio" if self.modality == AUDIO else "visual"


def detect_events(session, thr=0.5, nms_s=0.5, unit_s=0.5):
    ctx = session.m.ctx
    n = len(session.event_logit)
    mod, tim, frame = ctx.modality[:n].cpu(), ctx.time[:n].cpu(), ctx.frame[:n].cpu()
    prob = torch.sigmoid(session.event_logit[:n].float()).cpu()
    cands = []
    for i in torch.nonzero((mod == AUDIO) & (prob >= thr))[:, 0].tolist():
        cands.append((float(prob[i]), AUDIO, float(tim[i]), i))
    seen = set()
    for i in torch.nonzero((mod == VISUAL) & (prob >= thr))[:, 0].tolist():
        f = int(frame[i])
        if f not in seen:
            seen.add(f)
            cands.append((float(prob[i]), VISUAL, float(tim[i]), i))
    cands.sort(key=lambda x: -x[0])
    kept = []
    for p, m, t, i in cands:
        if any(k.modality == m and abs(k.onset - t) < nms_s for k in kept):
            continue
        if m == AUDIO:
            unit = torch.nonzero((mod == AUDIO) & (tim >= t - 1e-6) & (tim < t + unit_s))[:, 0].tolist()
        else:
            unit = torch.nonzero(frame == frame[i])[:, 0].tolist()
        kept.append(Detected(m, t, p, int(ctx.type_id[i]), unit))
    return sorted(kept, key=lambda d: d.onset)


def select_anchor(events, readout_attn, min_share=0.0):
    """The detected event with the largest attention mass from the readout tokens (which follow the question and the
    latest chunk under causal attention). Returns (anchor or None, scores)."""
    if not events or readout_attn is None:
        return None, []
    att = readout_attn.cpu()
    scores = np.array([float(att[e.unit].sum()) for e in events])
    share = scores / max(scores.sum(), 1e-12)
    k = int(np.argmax(scores))
    return (events[k] if share[k] >= min_share else None), scores.tolist()


def arrival_state(session, anchor, t):
    """arr(t) = max(1 - eta_null(anchor), max over later tokens j of the other modality of eta(j -> anchor))."""
    ctx = session.m.ctx
    en = ctx.eta_null[anchor.unit].float() if len(ctx.eta_null) > max(anchor.unit) else torch.tensor([float("nan")])
    own = 1 - float(torch.nanmean(en)) if not torch.isnan(en).all() else 0.0
    unit = set(anchor.unit)
    best = 0.0
    other = VISUAL if anchor.modality == AUDIO else AUDIO
    for j, (idx, val) in ctx.eta_rows.items():
        if int(ctx.modality[j]) != other or not (anchor.onset < float(ctx.time[j]) <= t + 1e-6):
            continue
        s = float(sum(v for i, v in zip(idx.tolist(), val.tolist()) if i in unit))
        best = max(best, s)
    return max(own, best)


def anchor_law(session, anchor, pooled=None):
    """Arrival law of the anchor's matching evidence from the cached token prior (mean over the anchor's tokens), or
    from a pooled type-agnostic prior {(modality): (lag mass, pi)} for the type-agnostic ablation."""
    ctx = session.m.ctx
    if pooled is not None:
        mass, pi = pooled[anchor.modality]
    else:
        mass = ctx.mass[anchor.unit].float().mean(0).cpu().numpy()
        pi = float(ctx.pibar[anchor.unit].float().mean())
    return ArrivalLaw(arrival_mass(mass, A_ if anchor.modality == AUDIO else V_), pi)


def pooled_prior(table, weights_sound=None, weights_action=None):
    ns, na = table.n_sound, table.n_action
    ws = np.ones(ns) / ns if weights_sound is None else np.asarray(weights_sound) / np.sum(weights_sound)
    wa = np.ones(na) / na if weights_action is None else np.asarray(weights_action) / np.sum(weights_action)
    ms = ws @ (table.alpha[:ns] @ table.psi)
    ma = wa @ (table.alpha[ns:] @ table.psi)
    return {AUDIO: (ms, float(ws @ table.pi[:ns])), VISUAL: (ma, float(wa @ table.pi[ns:]))}


def calibrated_confidence(logits, temperature):
    p = torch.softmax(logits.float() / temperature, -1)
    return float(p.max()), int(p.argmax()), p


def offscreen_decision(law, s_hat, t, eta_null_thr):
    p = float(law.offscreen_posterior(t - s_hat))
    return p, p >= eta_null_thr


def safe_theta(lam, a1, a0):
    return math.inf if a1 <= a0 else lam / (a1 - a0)
