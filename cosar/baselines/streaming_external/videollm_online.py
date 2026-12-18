"""VideoLLM-online (LIVE, showlab/videollm-online) on SAVR-Bench streams.

The clip is resampled to the model's native rate and resolution and fed frame by frame through the official
LiveInfer demo class. The question is queued at tau_q. The model answers when its stream-prompt head emits a
non-interval token, so tau is the stream time of the first response at or after tau_q.

Audio adaptation (ours): captions of the 2 s audio windows that ended before tau_q are queued as user turns at their
time (their replies are discarded); the caption ending at tau_q is prefixed to the question. Captions after tau_q are not
inserted, because every queued text is a user turn that forces a reply in this model.
"""
import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

from .common import (AUDIO_MODES, Request, audio_context_text, build_prompt, process_requests, read_requests,
                     stream_end_rel)

METHOD = "videollm_online"
_PREFIX = re.compile(r"^\s*\(Video Time = [^)]*\)\s*(User|Assistant):\s*")


def resample(src: str, dst: str, fps: float, res: int) -> None:
    vf = (f"fps={fps},scale={res}:{res}:force_original_aspect_ratio=decrease,"
          f"pad={res}:{res}:(ow-iw)/2:(oh-ih)/2")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-vf", vf, dst], check=True)


class VideoLLMOnline:
    def __init__(self, repo: str, ckpt_dir: str, device: str, audio_mode: str, attn: str = "sdpa",
                 llm: Optional[str] = None):
        assert device.startswith("cuda"), "LiveInfer moves the model to 'cuda' itself"
        sys.path.insert(0, repo)
        os.chdir(repo)
        argv = ["videollm_online", "--resume_from_checkpoint", ckpt_dir, "--attn_implementation", attn]
        if llm:
            argv += ["--llm_pretrained", llm]
        sys.argv = argv
        from demo.inference import LiveInfer
        self.live = LiveInfer()
        self.audio_mode = audio_mode
        self.last_text = None

    def respond(self, req: Request, captions: Optional[List[Tuple[float, float, str]]]):
        live = self.live
        self.last_text = None
        tq, end = req.tau_q_rel, stream_end_rel(req)
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "clip.mp4")
            resample(req.video, dst, live.frame_fps, int(live.frame_resolution))
            live.reset()
            live.load_video(dst)
            dt = 1.0 / live.frame_fps
            n_steps = min(live.num_video_frames, int(math.floor(end / dt)) + 1)
            pending = [c for c in (captions or []) if c[1] < tq - 1e-6]
            boundary = [c for c in (captions or []) if tq - 1e-6 <= c[1] <= tq + 1e-6]
            asked = False
            for i in range(n_steps):
                t = i * dt
                while pending and pending[0][1] <= t + 1e-6:
                    _, t1, txt = pending.pop(0)
                    live.input_query_stream(f"[Audio at {t1:.0f}s] {txt}", video_time=t)
                if not asked and t >= tq - 1e-6:
                    ctx = audio_context_text(boundary, tq) if boundary else ""
                    live.input_query_stream(build_prompt(req.question, req.options, ctx), video_time=t)
                    asked = True
                live.input_video_stream(t)
                query, response = live()
                if response is None or not asked or t < tq - 1e-6:
                    continue
                text = _PREFIX.sub("", response).strip()
                self.last_text = text
                return text, t
        return None, None


def run(requests_jsonl, out_jsonl, ckpt_dir, audio_mode="audio_caption", device="cuda", repo=None,
        captions=None, attn="sdpa", llm=None, captioner=None):
    model = VideoLLMOnline(repo, ckpt_dir, device, audio_mode, attn, llm)
    cap = None
    if audio_mode == "audio_caption" and captioner is None and not captions:
        from .audio_captions import QwenAudioCaptioner, caption_request
        q = QwenAudioCaptioner(device)
        cap = lambda req: caption_request(req, q)
    elif captioner is not None:
        cap = captioner
    return process_requests(read_requests(requests_jsonl), out_jsonl, model, f"{METHOD}+{audio_mode}", audio_mode,
                            captioner=cap, captions_path=captions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt_dir", required=True, help="local dir of chenjoya/videollm-online-8b-v1plus")
    ap.add_argument("--repo", required=True, help="clone of showlab/videollm-online")
    ap.add_argument("--audio_mode", choices=AUDIO_MODES, default="audio_caption")
    ap.add_argument("--captions", default=None, help="precomputed caption JSONL (audio_captions.py)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--llm", default=None, help="local path of Meta-Llama-3-8B-Instruct, if not in the HF cache")
    a = ap.parse_args()
    n = run(a.requests, a.out, a.ckpt_dir, a.audio_mode, a.device, a.repo, a.captions, a.attn, a.llm)
    print(f"wrote {n} rows to {a.out}")


if __name__ == "__main__":
    main()
