"""Locations of the repository inputs (read-only) and of run outputs. Every path can be overridden by an environment
variable so that the same configs run locally and on the compute nodes."""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("COSAR_REPO", CODE))

BENCH = REPO / "bench"
BENCH_OUT = Path(os.environ.get("COSAR_BENCH_OUT", BENCH / "out/v3_full"))
BENCH_RENDER = Path(os.environ.get("COSAR_BENCH_RENDER", BENCH / "render_v2_local"))
COUPLING_PILOT = REPO / "coupling_estimation"
RAW = Path(os.environ.get("COSAR_RAW", REPO / "data/raw"))
VIDEO_DIRS = [Path(p) for p in os.environ.get(
    "COSAR_VIDEO_DIRS", str(REPO / 'data/videos_lowres')).split(":") if p]

RUNS = Path(os.environ.get("COSAR_RUNS", CODE / "runs"))
ARTIFACTS = Path(os.environ.get("COSAR_ARTIFACTS", CODE / "artifacts"))
_R = Path(os.environ.get("R", CODE / "local"))
CKPT = Path(os.environ.get("COSAR_CKPT", _R / "checkpoints"))
DATA_ROOT = Path(os.environ.get("COSAR_DATA_ROOT", _R / "data"))

FFMPEG = os.environ.get("COSAR_FFMPEG", "ffmpeg")


def resolve(p):
    """Absolute paths as given; relative paths against the code root if they exist there, else the repository root."""
    p = Path(p)
    if p.is_absolute():
        return p
    return CODE / p if (CODE / p).exists() else REPO / p
