"""Streaming inference (Algorithm 1) under the paused-clock and real-clock protocols (Section 5.2, Appendix
protocol). The stream is fed in 0.5 s chunks from the item's start; the question is appended after the chunk in
which it arrives; from then on the controller is consulted once per chunk.

Real clock: chunk k becomes available at its end time a_k; its processing (append, and after the query also readout
and decision) starts at max(a_k, finish_{k-1}) and lasts the measured compute time times `speed`; the answer time is
the finish time of the step that answers. With max_lag set, chunks that would start more than max_lag seconds late
are dropped and counted. Paused clock: compute time is ignored."""
import time

import torch

from ..models.session import Session
from .controllers import LETTERS, StepView


@torch.no_grad()
def run_item(model, builder, item, controller, calib=None, clock="paused", speed=1.0, max_lag=None, mute=False,
             blank=False, trace=False, record=True, reason=0, gen_tokens=128):
    """reason > 0: at the step where the controller answers, the model first reasons in text for at most `reason`
    tokens and the answer is re-read after the reasoning (Appendix results, explicit reasoning); the direct answer is
    kept in answer_direct. The answer time is unchanged, so only the paused clock is meaningful with reasoning.
    Open-ended items (no options, external streaming benchmarks): the controller decides the answer time from the
    readout of the open question, and the answer is then generated greedily (at most gen_tokens tokens)."""
    calib = calib or {}
    chunks, _ = builder.load(item, mute=mute, blank=blank)
    controller.reset(item)
    sess = Session(model, record=record)
    sess.start(item.t_start)
    finish, drops, asked, steps, compute = item.t_start, 0, False, [], 0.0
    answer, tau, info = None, None, {}
    for i, ch in enumerate(chunks):
        avail = ch.t1
        start = max(avail, finish) if clock == "real" else avail
        if clock == "real" and max_lag is not None and start - avail > max_lag and not (ch.t0 <= item.tau_q < ch.t1):
            drops += 1
            continue
        c0 = time.perf_counter()
        sess.append_chunk(ch)
        if not asked and ch.t1 > item.tau_q - 1e-6:
            sess.ask(item.question, item.options, item.tau_q)
            asked = True
        decided = None
        if asked:
            read = sess.readout(len(item.options))
            final = i == len(chunks) - 1
            v = StepView(ch.t1, item, sess, read, calib, final)
            decided = controller.decide(v)
            if trace:
                steps.append(dict(t=ch.t1, **v.info))
            info = v.info
        dt = (time.perf_counter() - c0) * speed
        compute += dt
        finish = start + dt if clock == "real" else avail
        if decided is not None:
            answer, tau = decided, finish
            break
    if answer is None:
        answer, tau = info.get("best", LETTERS[0]), finish
    rx = None
    if not item.options:
        answer = sess.generate(sess.bb.answer_open(), gen_tokens)[0].strip()
    elif reason:
        r = sess.reason_readout(len(item.options), reason)
        rx = dict(answer_direct=answer, reasoning=r["reasoning"][:2000], n_reason_tokens=r["n_tokens"],
                  reason_truncated=r["truncated"], probs_reason=torch.softmax(r["logits"], -1).tolist())
        answer = LETTERS[int(r["logits"].argmax())]
    row = dict(gid=item.gid, family=item.family, k=item.k, timing=item.timing, tau_q=item.tau_q, tau_ev=item.tau_ev,
               tau_arr=item.tau_arr, answer_true=item.answer, answer_pred=answer, tau=tau, correct=answer == item.answer,
               onscreen=item.onscreen, none_letter=item.none_letter, lag=item.lag, n_amb=item.n_amb,
               nearest_is_wrong=getattr(item.member, "nearest_is_wrong", None),
               class_heldout=item.class_heldout, complete_at_query=item.complete_at_query, conf=info.get("conf"),
               probs=info.get("probs"), p_off=info.get("p_off"), anchor=info.get("anchor"), reason=info.get("reason"),
               controller=controller.name, clock=clock, mute=mute, blank=blank, compute_s=compute, drops=drops,
               n_chunks=len(chunks))
    if trace:
        row["trace"] = steps
    if rx is not None:
        row.update(rx)
    return row
