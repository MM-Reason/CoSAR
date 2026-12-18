"""Answer controllers evaluated at every 0.5 s clock step after the query: CHA (Algorithm 1, rule-based and
distilled) and the timing baselines of Table abl_cha (immediate, fixed delay, confidence threshold, learned trigger,
type-agnostic hazard, hazard without the off-screen posterior, oracle)."""
import math
from dataclasses import dataclass, field

import torch

from ..coupling.hazard import deadline_argmax, deadline_crossing
from .cha import anchor_law, arrival_state, calibrated_confidence, detect_events, safe_theta, select_anchor

LETTERS = "ABCDEFGH"


@dataclass
class StepView:
    t: float
    item: object
    session: object
    read: dict
    calib: dict
    final: bool
    info: dict = field(default_factory=dict)

    def conf(self):
        return calibrated_confidence(self.read["logits"], self.calib.get("temperature", 1.0))


class Controller:
    name = "base"

    def reset(self, item):
        pass

    def decide(self, v):
        """Return an option letter to answer, or None to wait."""
        raise NotImplementedError

    def best(self, v):
        """Current best option letter; for open-ended items (no options) an empty string, and the free-form answer is
        generated after the decision (cosar.infer.algorithm1.run_item)."""
        if not v.item.options:
            v.info.update(conf=None, probs=None, best="")
            return ""
        c, k, p = v.conf()
        v.info.update(conf=c, probs=p.tolist(), best=LETTERS[k])
        return LETTERS[k]


class Immediate(Controller):
    name = "immediate"

    def decide(self, v):
        return self.best(v)


class FixedDelay(Controller):
    def __init__(self, delay):
        self.delay, self.name = float(delay), f"fixed_{delay:g}s"

    def decide(self, v):
        a = self.best(v)
        return a if (v.t >= v.item.tau_q + self.delay - 1e-6 or v.final) else None


class ConfidenceThreshold(Controller):
    def __init__(self, thr):
        self.thr, self.name = float(thr), f"conf_{thr:g}"

    def decide(self, v):
        a = self.best(v)
        return a if (v.info["conf"] >= self.thr or v.final) else None


class HeadTrigger(Controller):
    """Linear head on the last hidden state: the distilled stop head of CHA (trained toward 1[t >= T*]) or the
    StreamReady-style learned trigger (trained toward 1[t >= tau_ev])."""

    def __init__(self, weight, bias, thr=0.5, name="distilled"):
        self.w, self.b, self.thr, self.name = torch.as_tensor(weight).float(), float(bias), float(thr), name

    def prob(self, v):
        return float(torch.sigmoid(v.read["h_last"].float().cpu() @ self.w + self.b))

    def decide(self, v):
        a = self.best(v)
        p = self.prob(v)
        v.info["stop_prob"] = p
        return a if (p >= self.thr or v.final) else None


class CHA(Controller):
    """Algorithm 1. type_agnostic replaces the anchor's token prior by a pooled prior; offscreen=False never answers
    'no visible source' from the posterior pi/S; fallback is a controller used when no anchor is detected
    (the 'rule + distilled' row)."""

    def __init__(self, lam, eta_arr=0.5, eta_null=0.5, anchor_thr=0.5, anchor_min_share=0.0, nms_s=0.5, deadline="argmax",
                 offscreen=True, pooled=None, fallback=None, horizon=30.0, name=None):
        self.lam, self.eta_arr, self.eta_null = lam, eta_arr, eta_null
        self.anchor_thr, self.min_share, self.nms_s = anchor_thr, anchor_min_share, nms_s
        self.deadline, self.offscreen, self.pooled, self.fallback, self.horizon = deadline, offscreen, pooled, fallback, horizon
        self.name = name or ("cha" + ("_agnostic" if pooled is not None else "") + ("" if offscreen else "_nooff")
                             + (f"+{fallback.name}" if fallback else ""))

    def decide(self, v):
        a = self.best(v)
        if not v.item.options:
            raise ValueError("CHA needs option probabilities; use the distilled stop head for open-ended items")
        ev = detect_events(v.session, self.anchor_thr, self.nms_s)
        anchor, scores = select_anchor(ev, v.read.get("readout_attn"), self.min_share)
        if anchor is None:
            v.info.update(anchor=None)
            if self.fallback is not None:
                return self.fallback.decide(v)
            return a if v.final else None
        arr = arrival_state(v.session, anchor, v.t)
        law = anchor_law(v.session, anchor, self.pooled)
        fam = v.item.family
        a1 = v.info["conf"]
        a0 = v.calib.get("a0", {}).get(fam, v.calib.get("a0_default", 1.0 / max(len(v.item.options), 1)))
        theta = safe_theta(self.lam, a1, a0)
        fn = deadline_argmax if self.deadline == "argmax" else deadline_crossing
        T_star = fn(law, anchor.onset, v.t, theta, horizon=self.horizon)
        p_off = float(law.offscreen_posterior(v.t - anchor.onset))
        v.info.update(anchor=dict(onset=anchor.onset, modality=anchor.mod_name, type=anchor.type_id, prob=anchor.prob),
                      arr=arr, theta=theta, T_star=T_star, p_off=p_off, hazard=float(law.h(v.t - anchor.onset)))
        if arr >= self.eta_arr:
            v.info["reason"] = "arrived"
            return a
        if v.t >= T_star - 1e-6 or v.final:
            v.info["reason"] = "deadline" if not v.final else "max_wait"
            if self.offscreen and p_off >= self.eta_null and v.item.none_letter:
                return v.item.none_letter
            return a
        return None


class Oracle(Controller):
    """Answers at the first step at or after max(tau_q, tau_ev) with the model's current best answer."""
    name = "oracle"

    def decide(self, v):
        a = self.best(v)
        return a if (v.t >= max(v.item.tau_q, v.item.tau_ev) - 1e-6 or v.final) else None


def build_controller(spec, calib=None, table=None):
    """spec: dict with key 'type' and its arguments (configs/*.yaml, section controller)."""
    calib = calib or {}
    t = spec["type"]
    if t == "immediate":
        return Immediate()
    if t == "fixed":
        return FixedDelay(spec["delay"])
    if t == "confidence":
        return ConfidenceThreshold(spec["thr"])
    if t == "oracle":
        return Oracle()
    if t in ("distilled", "trigger"):
        h = calib[f"{t}_head"]
        return HeadTrigger(h["w"], h["b"], spec.get("thr", 0.5), t)
    if t == "cha":
        from .cha import pooled_prior
        pooled = pooled_prior(table) if spec.get("type_agnostic") else None
        fb = build_controller(spec["fallback"], calib, table) if spec.get("fallback") else None
        return CHA(spec.get("lam", calib.get("lam", 0.05)), spec.get("eta_arr", 0.5), spec.get("eta_null", 0.5),
                   spec.get("anchor_thr", 0.5), spec.get("anchor_min_share", 0.0), spec.get("nms_s", 0.5),
                   spec.get("deadline", "argmax"), spec.get("offscreen", True), pooled, fb, spec.get("horizon", 30.0))
    raise ValueError(t)


CONTROLLER_TAGS = {
    "immediate": dict(type="immediate"),
    "oracle": dict(type="oracle"),
    "fixed1": dict(type="fixed", delay=1), "fixed2": dict(type="fixed", delay=2),
    "fixed4": dict(type="fixed", delay=4), "fixed8": dict(type="fixed", delay=8),
    "fixed16": dict(type="fixed", delay=16), "fixed32": dict(type="fixed", delay=32),
    "conf": dict(type="confidence", thr=0.8),
    **{f"conf{t}": dict(type="confidence", thr=t) for t in (0.5, 0.6, 0.7, 0.9, 0.95)},
    "trigger": dict(type="trigger"),
    **{f"trigger{t}": dict(type="trigger", thr=t) for t in (0.3, 0.7, 0.9)},
    "distilled": dict(type="distilled"),
    "cha": dict(type="cha"),
    "hazard_agnostic": dict(type="cha", type_agnostic=True, offscreen=False),
    "hazard_typed": dict(type="cha", offscreen=False),
    "hazard_typed_offscreen": dict(type="cha"),
    "rule_distilled": dict(type="cha", fallback=dict(type="distilled")),
}


def controller_spec(arg, cfg_spec=None):
    """A JSON spec, a tag of CONTROLLER_TAGS (cha inherits lam and thresholds from the config), or None for the config."""
    import json
    if arg is None:
        return dict(cfg_spec or {"type": "immediate"})
    if arg.lstrip().startswith("{"):
        return json.loads(arg)
    spec = dict(CONTROLLER_TAGS[arg])
    if spec["type"] == "cha" and cfg_spec and cfg_spec.get("type") == "cha":
        spec = {**{k: v for k, v in cfg_spec.items() if k not in ("type_agnostic", "offscreen", "fallback")}, **spec}
    return spec
