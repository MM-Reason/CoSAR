"""Frames and audio of a member clip. The member audio is the base track plus the group assets at the member's
insertion times, mixed with the gain rule of bench/step2_render.py: 10 ms fades, asset RMS (frames at or above the
median) set to the 90th percentile of the 50 ms frame RMS of the base track, jittered by U(-3, +1) dB, and the mix
renormalised if its peak exceeds 0.99. Training draws fresh jitter per epoch; evaluation uses the gains of the
rendered meta.json when present, otherwise a jitter seeded by the group id."""
import hashlib
import subprocess
from pathlib import Path

import numpy as np

from ..paths import FFMPEG, VIDEO_DIRS

SR = 16000
ASSET_PAD = 0.05


def frame_rms(x, n=800):
    k = len(x) // n
    return np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12) if k else np.array([np.sqrt((x ** 2).mean() + 1e-12)])


def prep(snd):
    fade = min(int(0.01 * SR), len(snd) // 2)
    ramp = np.ones(len(snd), np.float32)
    if fade:
        ramp[:fade] = np.linspace(0, 1, fade)
        ramp[-fade:] = np.linspace(1, 0, fade)
    snd = snd * ramp
    act = frame_rms(snd)
    return snd, float(np.sqrt((act[act >= np.percentile(act, 50)] ** 2).mean()))


def seeded_rng(*keys):
    h = hashlib.sha1("|".join(map(str, keys)).encode()).hexdigest()
    return np.random.default_rng(int(h[:12], 16))


def mix(base, base_t0, inserts, snds, rng=None, gains=None, jitter=(-3.0, 1.0)):
    """inserts: list of (asset index, absolute onset t); snds: list of prepared (signal, active rms).
    gains: optional list of linear gains (one per insertion) that replaces the jittered rule."""
    y = base.astype(np.float32).copy()
    ref = float(np.percentile(frame_rms(base), 90)) if len(base) else 0.0
    used = []
    for j, (a, t) in enumerate(inserts):
        snd, s_rms = snds[a]
        if gains is not None:
            g = float(gains[j])
        else:
            g = ref / max(s_rms, 1e-6) * 10 ** (float(rng.uniform(*jitter)) / 20)
        i0 = int(round((t - base_t0) * SR))
        if i0 >= len(y) or i0 + len(snd) <= 0:
            used.append(g)
            continue
        s0 = max(0, -i0)
        seg = snd[s0: max(s0, min(len(snd), len(y) - i0))] * g
        y[max(i0, 0): max(i0, 0) + len(seg)] += seg
        used.append(g)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 0.99:
        y *= 0.99 / peak
    return y, used


class FFmpegMedia:
    """Decodes frames and 16 kHz mono audio from the low-resolution EPIC proxies (<dir>/<video_id>.mp4)."""

    def __init__(self, video_dirs=None, fps=2.0, frame_hw=(224, 400)):
        self.dirs = [Path(d) for d in (video_dirs or VIDEO_DIRS)]
        self.fps, self.hw = fps, tuple(frame_hw)

    def path(self, vid):
        if Path(str(vid)).is_file():
            return Path(str(vid))
        for d in self.dirs:
            for ext in (".mp4", ".mkv", ".MP4"):
                p = d / f"{vid}{ext}"
                if p.exists():
                    return p
        raise FileNotFoundError(f"{vid} not found in {self.dirs}")

    def frames(self, vid, t0, t1):
        h, w = self.hw
        cmd = [FFMPEG, "-nostdin", "-loglevel", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(self.path(vid)),
               "-vf", f"fps={self.fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
        return fr, t0 + np.arange(len(fr)) / self.fps

    def audio(self, vid, t0, t1):
        cmd = [FFMPEG, "-nostdin", "-loglevel", "error", "-ss", f"{max(t0, 0):.3f}", "-t", f"{t1 - max(t0, 0):.3f}",
               "-i", str(self.path(vid)), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
        return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()

    def asset(self, a):
        return self.audio(a["video_id"], max(0.0, a["s"] - ASSET_PAD), a["e"] + ASSET_PAD)


class SyntheticMedia:
    """Deterministic stand-in for CPU tests: frames whose colour changes at every annotated action onset passed in
    `events` and low-level noise audio; assets are short tone bursts whose pitch depends on the class name."""

    def __init__(self, fps=2.0, frame_hw=(16, 16), events=None):
        self.fps, self.hw, self.events = fps, tuple(frame_hw), events or {}

    def frames(self, vid, t0, t1):
        n = max(int(np.floor((t1 - t0) * self.fps + 1e-9)), 0)
        times = t0 + np.arange(n) / self.fps
        fr = np.zeros((n, *self.hw, 3), np.uint8)
        rng = seeded_rng(vid)
        base = rng.integers(0, 255, 3)
        for i, t in enumerate(times):
            k = sum(1 for s in self.events.get(vid, []) if s <= t)
            fr[i] = (base + 37 * k) % 255
        return fr, times

    def audio(self, vid, t0, t1):
        n = int(round((t1 - t0) * SR))
        return (0.01 * seeded_rng(vid, round(t0, 2)).standard_normal(n)).astype(np.float32)

    def asset(self, a):
        n = int(round((a["e"] - a["s"] + 2 * ASSET_PAD) * SR))
        f0 = 300 + (int(hashlib.sha1(a.get("cls", "x").encode()).hexdigest()[:4], 16) % 1500)
        t = np.arange(n) / SR
        return (0.3 * np.sin(2 * np.pi * f0 * t) * np.exp(-3 * t)).astype(np.float32)
