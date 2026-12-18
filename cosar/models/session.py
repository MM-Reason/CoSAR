"""Streaming session over a CoSAR model: chunks are appended to the key-value cache in time order, the question is
appended after the chunk in which it arrives, and the answer distribution is read through a transient readout
prompt that is removed from the cache afterwards. Also builds the teacher-forced sequence of the training stages."""
import torch

from .backbones.base import Segment
from .prior import AUDIO, VISUAL


class Session:
    def __init__(self, model, record=True, keep_graph=False):
        self.m, self.bb = model, model.bb
        self.cache = model.new_sequence(record)
        self.keep_graph = keep_graph
        self.event_logit = torch.zeros(0)
        self.n_frames = 0
        self.t = None

    def __len__(self):
        return len(self.m.ctx)

    def append(self, seg):
        if not len(seg):
            return None
        hidden, ev, self.cache, _ = self.m.forward_segment(seg, self.cache, self.keep_graph)
        self.event_logit = torch.cat([self.event_logit.to(ev.device), ev.detach()])
        return hidden

    def append_text(self, text, time):
        return self.append(self.bb.text(text, time))

    def append_chunk(self, chunk):
        seg = self.bb.encode_chunk(chunk, self.n_frames)
        self.n_frames += len(chunk.frames)
        self.t = chunk.t1
        return self.append(seg)

    def start(self, t0):
        self.t = t0
        return self.append_text(self.bb.PREFIX, t0)

    def ask(self, question, options, time):
        text = self.bb.question_text(question, options) if options else self.bb.open_question_text(question)
        return self.append_text(text, time)

    @torch.no_grad()
    def readout(self, n_options):
        """Option log-probabilities, final hidden state of the last readout token, and the attention of that token over
        the sequence in the CPA heads (used to select the anchor event)."""
        n0 = len(self)
        self.m.ctx.want_readout = True
        rec = self.m.ctx.record
        self.m.ctx.record = False
        try:
            hidden = self.append_text(self.bb.READOUT, self.t)
        finally:
            self.m.ctx.want_readout = False
            self.m.ctx.record = rec
        logits = self.bb.logits(hidden[-1:]).float()[0]
        ids = self.bb.option_ids(n_options)
        out = dict(logits=logits[ids], logp=torch.log_softmax(logits[ids], -1), h_last=hidden[-1].float(),
                   readout_attn=self.m.ctx.readout_attn[:n0].clone() if self.m.ctx.readout_attn is not None else None)
        self.crop(n0)
        return out

    @torch.no_grad()
    def generate(self, opener, max_new_tokens=128, stop_ids=None, keep=False):
        """Greedy decoding after appending `opener` at the current stream time. Returns the text and the token ids; the
        cache is restored to its state before the call unless keep=True."""
        n0 = len(self)
        stop = self.bb.stop_ids() if stop_ids is None else set(stop_ids)
        rec = self.m.ctx.record
        self.m.ctx.record = False
        out = []
        try:
            hidden = self.append_text(opener, self.t)
            for _ in range(max_new_tokens):
                nid = int(self.bb.logits(hidden[-1:]).float()[0].argmax())
                if nid in stop:
                    break
                out.append(nid)
                hidden = self.append(self.bb.token_segment([nid], self.t))
        finally:
            self.m.ctx.record = rec
        if not keep:
            self.crop(n0)
        return self.bb.decode(out), out

    @torch.no_grad()
    def reason_readout(self, n_options, max_new_tokens=256):
        """Explicit reasoning before the answer: REASON_INSTR and REASON_OPEN are appended, the model reasons greedily
        until a stop token or the budget, REASON_CLOSE is appended and the option logits are read at the same position
        as in readout(). The cache is restored afterwards."""
        n0 = len(self)
        rec = self.m.ctx.record
        self.m.ctx.record = False
        try:
            text, ids = self.generate(self.bb.reason_open(), max_new_tokens, keep=True)
            hidden = self.append_text(self.bb.REASON_CLOSE, self.t)
        finally:
            self.m.ctx.record = rec
        logits = self.bb.logits(hidden[-1:]).float()[0]
        oid = self.bb.option_ids(n_options)
        out = dict(logits=logits[oid], logp=torch.log_softmax(logits[oid], -1), reasoning=text, n_tokens=len(ids),
                   truncated=len(ids) >= max_new_tokens)
        self.crop(n0)
        return out

    def crop(self, n):
        self.bb.crop_cache(self.cache, n)
        self.m.ctx.crop(n)
        self.event_logit = self.event_logit[:n]

    def token_frames(self):
        ctx = self.m.ctx
        return ctx.modality, ctx.time, ctx.frame


def training_sequence(bb, chunks, item, t_cut, answer_text=None):
    """Segments of the teacher-forced sequence: prefix, chunks up to tau_q, question, chunks up to t_cut, readout and
    the answer tokens. Returns the concatenated Segment and the positions whose next-token targets are the answer."""
    segs, nf = [bb.text(bb.PREFIX, item.t_start)], 0
    asked = False
    for ch in chunks:
        if ch.t0 >= t_cut - 1e-6:
            break
        if not asked and ch.t0 >= item.tau_q - 1e-6:
            segs.append(bb.text(bb.question_text(item.question, item.options), item.tau_q))
            asked = True
        segs.append(bb.encode_chunk(ch, nf))
        nf += len(ch.frames)
    if not asked:
        segs.append(bb.text(bb.question_text(item.question, item.options), item.tau_q))
    t_last = max(item.tau_q, t_cut)
    segs.append(bb.text(bb.READOUT, t_last))
    n_ctx = sum(len(s) for s in segs)
    ans = bb.text(answer_text if answer_text is not None else item.answer, t_last)
    segs.append(ans)
    seq = Segment.cat(segs)
    targets = torch.arange(n_ctx - 1, n_ctx - 1 + len(ans))
    return seq, targets, ans.ids


def onset_targets(seq, events, frame_s, audio_s):
    """Eq. (det) targets: o* marks audio tokens whose window contains an audio event onset and frames whose interval
    contains an action onset; c* is the type of the event that contains the token (-1 if none or unknown)."""
    mod, t = seq.modality, seq.time
    onset = torch.zeros(len(t))
    ctype = torch.full((len(t),), -1, dtype=torch.long)
    for e in events:
        if e.modality == "audio":
            sel = mod == AUDIO
            half = audio_s / 2
        else:
            sel = mod == VISUAL
            half = frame_s / 2
        hit = sel & (t - half <= e.onset) & (e.onset < t + half)
        onset[hit] = 1.0
        inside = sel & (t >= e.onset) & (t < e.offset)
        if e.type >= 0:
            ctype[inside] = e.type
    return onset, ctype
