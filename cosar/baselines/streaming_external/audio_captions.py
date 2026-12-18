"""Audio window captioner for the audio_caption variant (our adaptation).

Default captioner: Qwen2-Audio-7B-Instruct via transformers, loaded on first use. Needs transformers >= 4.45, so
for Dispider (pinned to 4.41.2) captions are precomputed in the VideoLLM-online env:
    python -m cosar.baselines.streaming_external.audio_captions --requests R.jsonl --out captions.jsonl
and passed to the adapter with --captions.
"""
import argparse
import json
import subprocess
from typing import Callable, List, Tuple

import numpy as np

from .common import CAPTION_WINDOW_S, Request, read_requests

SR = 16000
PROMPT = "Describe the sounds and any speech in this audio in one short sentence."


def load_audio(video: str) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


class QwenAudioCaptioner:
    def __init__(self, device="cuda", name="Qwen/Qwen2-Audio-7B-Instruct", max_new_tokens=48):
        self.device, self.name, self.max_new_tokens = device, name, max_new_tokens
        self.model = self.processor = None

    def _load(self):
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(self.name)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            self.name, torch_dtype=torch.bfloat16).to(self.device).eval()

    def __call__(self, wav: np.ndarray) -> str:
        import torch
        if self.model is None:
            self._load()
        if len(wav) < SR // 10 or float(np.sqrt(np.mean(wav ** 2))) < 1e-4:
            return "silence"
        conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip.wav"},
                                             {"type": "text", "text": PROMPT}]}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        try:
            inputs = self.processor(text=text, audios=[wav], sampling_rate=SR, return_tensors="pt", padding=True)
        except TypeError:
            inputs = self.processor(text=text, audio=[wav], sampling_rate=SR, return_tensors="pt", padding=True)
        inputs = inputs.to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs.input_ids.size(1):], skip_special_tokens=True)[0].strip()


def caption_request(req: Request, captioner: Callable[[np.ndarray], str],
                    window_s: float = CAPTION_WINDOW_S) -> List[Tuple[float, float, str]]:
    """Windows of the clip up to the end of the waiting period; each caption is available at its window end."""
    wav = load_audio(req.video)
    end = min(len(wav) / SR, req.tau_q_rel + req.max_wait_s)
    wins, t = [], 0.0
    while t + 1e-6 < end:
        t1 = min(t + window_s, end)
        seg = wav[int(t * SR):int(t1 * SR)]
        wins.append((t, t1, captioner(seg)))
        t = t1
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cap = QwenAudioCaptioner(a.device)
    done = set()
    try:
        done = {json.loads(l)["rid"] for l in open(a.out) if l.strip()}
    except FileNotFoundError:
        pass
    with open(a.out, "a") as f:
        for req in read_requests(a.requests):
            if req.rid in done:
                continue
            wins = caption_request(req, cap)
            f.write(json.dumps({"rid": req.rid, "windows": [{"t0": s, "t1": e, "text": t} for s, e, t in wins]}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
