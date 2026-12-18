"""Dispider (Mark12Ding/Dispider) on SAVR-Bench streams.

Dispider fixes the question when the adapter is built and decides to react at the end of each window of 16 frames
(default 16 s, i.e. 1 fps). We build one adapter per request, push the clip at 1 fps in 2 s chunks and keep the first
event whose timestamp is at or after tau_q. Events before tau_q are discarded: the question cannot be withheld from
the model before tau_q in this API. The stream is flushed at tau_q + max_wait_s. tau has the granularity of the window
(--window_seconds); the official 16 s is the default.

Audio adaptation (ours): before each chunk, the adapter's question string is rebuilt as the question plus the captions
of all 2 s audio windows that ended so far. The decision KV cache is off so that the changing question is re-read.
"""
import argparse
from typing import List, Optional, Tuple

import numpy as np

from .common import (AUDIO_MODES, Request, audio_context_text, build_prompt, process_requests, read_requests,
                     stream_end_rel)

METHOD = "dispider"
CHUNK_S = 2.0


def sample_frames(video: str, upto_rel: float, fps: float = 1.0) -> Tuple[list, list]:
    from decord import VideoReader, cpu
    vr = VideoReader(video, ctx=cpu(0))
    avg = vr.get_avg_fps()
    dur = len(vr) / avg
    times = [i / fps for i in range(int(min(dur, upto_rel) * fps) + 1) if i / fps < dur]
    idx = [min(int(round(t * avg)), len(vr) - 1) for t in times]
    frames = list(vr.get_batch(idx).asnumpy())
    return frames, times


class Dispider:
    def __init__(self, repo: str, ckpt_dir: str, device: str, window_seconds: float = 16.0, max_new_tokens: int = 64):
        import sys
        sys.path.insert(0, repo)
        from dispider.streaming import DispiderStreamingAdapter, ReleasedPerceptionDecisionReactionBackend
        self.adapter_cls = DispiderStreamingAdapter
        self.runtime = ReleasedPerceptionDecisionReactionBackend.from_pretrained(
            ckpt_dir, device=device, device_map="auto", generation_kwargs={"max_new_tokens": max_new_tokens},
            cache_oracle_atol=0.125, cache_fallback_margin=0.125)
        self.window_seconds = window_seconds
        self.last_text = None

    def respond(self, req: Request, captions: Optional[List[Tuple[float, float, str]]]):
        self.last_text = None
        tq, end = req.tau_q_rel, stream_end_rel(req)
        frames, times = sample_frames(req.video, end)
        adapter = self.adapter_cls(self.runtime, build_prompt(req.question, req.options),
                                   enable_decision_kv_cache=False, verify_cache_with_oracle=False)
        session = adapter.new_session(window_seconds=self.window_seconds, frames_per_window=16,
                                      max_history_windows=8)
        events = []
        t_chunk = CHUNK_S
        i = 0
        while i < len(frames):
            j = i
            while j < len(frames) and times[j] < t_chunk:
                j += 1
            if captions is not None:
                adapter.question = build_prompt(req.question, req.options, audio_context_text(captions, t_chunk))
            if j > i:
                events += session.push_frames(frames[i:j], times[i:j])
            if any(e.timestamp_s >= tq - 1e-6 for e in events):
                break
            i, t_chunk = j, t_chunk + CHUNK_S
        else:
            events += session.flush()
        for e in events:
            if e.timestamp_s >= tq - 1e-6:
                self.last_text = e.answer
                return e.answer, e.timestamp_s
        return None, None


def run(requests_jsonl, out_jsonl, ckpt_dir, audio_mode="audio_caption", device="cuda", repo=None,
        captions=None, window_seconds=16.0, captioner=None):
    model = Dispider(repo, ckpt_dir, device, window_seconds)
    return process_requests(read_requests(requests_jsonl), out_jsonl, model, f"{METHOD}+{audio_mode}", audio_mode,
                            captioner=captioner, captions_path=captions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt_dir", required=True, help="local dir of Mar2Ding/Dispider")
    ap.add_argument("--repo", required=True, help="clone of Mark12Ding/Dispider")
    ap.add_argument("--audio_mode", choices=AUDIO_MODES, default="audio_caption")
    ap.add_argument("--captions", default=None,
                    help="precomputed caption JSONL (audio_captions.py, run in the videollm-online env: this env pins "
                         "transformers 4.41.2, which has no Qwen2-Audio)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--window_seconds", type=float, default=16.0)
    a = ap.parse_args()
    if a.audio_mode == "audio_caption" and not a.captions:
        ap.error("audio_caption needs --captions for Dispider")
    n = run(a.requests, a.out, a.ckpt_dir, a.audio_mode, a.device, a.repo, a.captions, a.window_seconds)
    print(f"wrote {n} rows to {a.out}")


if __name__ == "__main__":
    main()
