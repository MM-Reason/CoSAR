"""Backbone interface shared by the stub (CPU tests) and the omni-modal language models.

A sequence is built from Segments: runs of tokens with their modality (0 text, 1 visual, 2 audio), stream timestamp
and frame id. Text segments carry token ids; multimodal segments carry the embeddings of the frozen encoders."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn

LETTERS = "ABCDEFGH"


@dataclass
class Segment:
    ids: torch.Tensor
    modality: torch.Tensor
    time: torch.Tensor
    frame: torch.Tensor
    embeds: torch.Tensor = None
    extra: dict = None

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def cat(segs):
        segs = [s for s in segs if len(s)]
        d = next((s.embeds.shape[-1] for s in segs if s.embeds is not None), None)
        emb = None
        if d is not None:
            ref = next(s.embeds for s in segs if s.embeds is not None)
            emb = torch.cat([s.embeds if s.embeds is not None else torch.zeros(len(s), d, dtype=ref.dtype, device=ref.device) for s in segs])
        extra = {}
        for s in segs:
            for k, v in (s.extra or {}).items():
                extra.setdefault(k, []).append(v)
        return Segment(torch.cat([s.ids for s in segs]), torch.cat([s.modality for s in segs]), torch.cat([s.time for s in segs]),
                       torch.cat([s.frame for s in segs]), emb, extra or None)


class Backbone(nn.Module):
    """Subclasses define: d_model, n_layers, n_heads, head_dim, text(), encode_chunk(), embed(), run(), logits(),
    layers(), attention_modules(), and the prompt strings PREFIX, READOUT and question_text()."""

    PREFIX = "user\n"
    READOUT = "\nassistant\n"
    name = "base"
    # Explicit reasoning (Appendix results) and free-form answers (open-ended external items). REASON_OPEN closes the
    # user turn with an instruction and opens the assistant turn; REASON_CLOSE ends the reasoning so that the next token
    # is the option letter, in the same position as after READOUT.
    REASON_INSTR = ("\nBefore answering, think step by step: which sound did you hear, which visible action or object "
                    "produced it, and when did each happen relative to the question? Keep the reasoning under 120 words.")
    REASON_OPEN = "<|im_end|>\n<|im_start|>assistant\n"
    REASON_CLOSE = "<|im_end|>\n<|im_start|>user\nNow answer with the option letter only.<|im_end|>\n<|im_start|>assistant\n"
    ANSWER_OPEN = None
    STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")

    def question_text(self, question, options):
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
        return f"\n{question}\nOptions:\n{opts}\nAnswer with the option letter only."

    def open_question_text(self, question):
        return f"\n{question}\nAnswer in one or two short sentences."

    def reason_open(self):
        return self.REASON_INSTR + self.REASON_OPEN

    def answer_open(self):
        return self.ANSWER_OPEN or self.READOUT

    def stop_ids(self):
        ids = set()
        for s in self.STOP_TOKENS:
            i = self.tok.convert_tokens_to_ids(s) if hasattr(self.tok, "convert_tokens_to_ids") else None
            if isinstance(i, int) and i >= 0 and i != getattr(self.tok, "unk_token_id", None):
                ids.add(i)
        eos = getattr(self.tok, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        return ids

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def token_segment(self, ids, time):
        n = len(ids)
        return Segment(torch.as_tensor(ids, dtype=torch.long), torch.zeros(n, dtype=torch.long),
                       torch.full((n,), float(time)), torch.full((n,), -1, dtype=torch.long))

    def option_ids(self, n):
        return [self.token_id(LETTERS[i]) for i in range(n)]

    def new_cache(self):
        return None

    def cache_len(self, cache):
        raise NotImplementedError

    def crop_cache(self, cache, n):
        raise NotImplementedError

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @contextmanager
    def disable_adapter(self):
        yield

    def save_adapter(self, path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save({n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}, path / "adapter.pt")

    def load_adapter(self, path):
        f = path / "adapter.pt"
        if f.exists():
            self.load_state_dict(torch.load(f, map_location="cpu"), strict=False)
