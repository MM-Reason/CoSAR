"""Shared pieces of the external streaming baselines (VideoLLM-online, Dispider).

Both models are video-only. The audio adaptation is ours: with audio_mode="audio_caption" each 2 s audio window is
captioned by an audio-language model and the caption is handed to the model at the window end; with
audio_mode="none" the model sees video only (lower bound).

A model wrapper implements respond(req, captions) -> (text or None, t_rel or None): the free-form response and the
stream time (seconds from the clip start) of the first response after the question was posed, None if it stayed silent.
"""
import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

LETTERS = "ABCDEFGHIJ"
CAPTION_WINDOW_S = 2.0
AUDIO_MODES = ("audio_caption", "none")
FALLBACK_LETTER = "A"


@dataclass
class Request:
    rid: str
    video: str
    clip_t0: float
    tau_q: float
    question: str
    options: List[str]
    max_wait_s: float
    extra: dict = field(default_factory=dict)

    @property
    def tau_q_rel(self) -> float:
        return self.tau_q - self.clip_t0

    @classmethod
    def from_dict(cls, d: dict) -> "Request":
        known = {"rid", "video", "clip_t0", "tau_q", "question", "options", "max_wait_s"}
        return cls(rid=str(d["rid"]), video=d["video"], clip_t0=float(d["clip_t0"]), tau_q=float(d["tau_q"]),
                   question=d["question"], options=list(d["options"]), max_wait_s=float(d["max_wait_s"]),
                   extra={k: v for k, v in d.items() if k not in known})


def read_requests(path) -> Iterator[Request]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield Request.from_dict(json.loads(line))


def done_rids(out_path) -> set:
    p = Path(out_path)
    if not p.exists():
        return set()
    with open(p) as f:
        return {json.loads(l)["rid"] for l in f if l.strip()}


def strip_option_prefix(option: str) -> str:
    return re.sub(r"^\s*\(?[A-J][\.\):]\s*", "", option).strip()


def format_options(options: List[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {strip_option_prefix(o)}" for i, o in enumerate(options))


def build_prompt(question: str, options: List[str], audio_context: str = "") -> str:
    head = f"{audio_context}\n" if audio_context else ""
    return (f"{head}{question}\n{format_options(options)}\n"
            "Answer with the letter of the correct option.")


def audio_context_text(captions: List[Tuple[float, float, str]], t_rel: float) -> str:
    """Captions of the windows that have ended by t_rel, as one text block."""
    lines = [f"[{t1:.0f}s] {txt}" for (t0, t1, txt) in captions if t1 <= t_rel + 1e-6 and txt]
    return "Audio captions so far:\n" + "\n".join(lines) if lines else ""


def map_response_to_letter(response: Optional[str], options: List[str]) -> str:
    """First standalone option letter; otherwise the option text closest to the response; "" if neither."""
    text = (response or "").strip()
    n = len(options)
    if not text or n == 0:
        return ""
    allowed = LETTERS[:n]
    for m in re.finditer(r"(?<![A-Za-z0-9])([%s])(?![A-Za-z0-9])" % allowed, text):
        letter = m.group(1)
        if letter == "A" and re.match(r"\s+[a-z]", text[m.end():]):
            continue
        return letter
    low = text.lower()
    best, best_score = "", 0.0
    for i, opt in enumerate(options):
        o = strip_option_prefix(opt).lower()
        if not o:
            continue
        score = 1.0 if o in low else difflib.SequenceMatcher(None, o, low).ratio()
        if score > best_score:
            best, best_score = LETTERS[i], score
    return best if best_score >= 0.5 else ""


def load_captions(path, rid) -> Optional[List[Tuple[float, float, str]]]:
    if not path or not Path(path).exists():
        return None
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d["rid"] == rid:
                    return [(w["t0"], w["t1"], w["text"]) for w in d["windows"]]
    return None


def make_row(req: Request, method: str, text: Optional[str], t_rel: Optional[float], last_text: Optional[str] = None) -> dict:
    responded = t_rel is not None
    guess_src = text if responded else last_text
    letter = map_response_to_letter(guess_src, req.options) or (FALLBACK_LETTER if not responded else "")
    tau = (req.clip_t0 + t_rel) if responded else req.tau_q + req.max_wait_s
    row = {"gid": req.extra.get("gid", req.rid), "k": req.extra.get("k"), "timing": req.extra.get("timing"),
           "tau_q": req.tau_q, "answer_pred": letter, "tau": tau, "method": method,
           "rid": req.rid, "responded": responded, "raw_response": text}
    return row


def process_requests(requests: Iterable[Request], out_path, model, method: str, audio_mode: str,
                     captioner: Optional[Callable] = None, captions_path: Optional[str] = None) -> int:
    """Streams every request through model.respond and appends one row per request; resumes by rid."""
    assert audio_mode in AUDIO_MODES, audio_mode
    skip = done_rids(out_path)
    n = 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as out:
        for req in requests:
            if req.rid in skip:
                continue
            caps = None
            if audio_mode == "audio_caption":
                caps = load_captions(captions_path, req.rid)
                if caps is None:
                    if captioner is None:
                        raise RuntimeError(f"no captions for {req.rid}: pass --captions or a captioner")
                    caps = captioner(req)
            text, t_rel = model.respond(req, caps)
            row = make_row(req, method, text, t_rel, getattr(model, "last_text", None))
            out.write(json.dumps(row) + "\n")
            out.flush()
            n += 1
    return n


def stream_end_rel(req: Request) -> float:
    return req.tau_q_rel + req.max_wait_s
