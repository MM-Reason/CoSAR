"""On-the-fly insertion mix (as bench/step2_render.py): the onset of every inserted sound lies within 0.1 s of its
metadata time, and the stream builder cuts consistent 0.5 s chunks."""
import numpy as np

from cosar.data.media import ASSET_PAD, SR, SyntheticMedia, mix, prep
from cosar.data.stream import chunk_stream


def onset(y, base, t0, win=0.005):
    """First 5 ms window where the mix departs from the background by more than 20% of the inserted peak."""
    d = np.abs(y - base)
    n = int(win * SR)
    e = np.array([d[i:i + n].max() for i in range(0, len(d) - n, n)])
    k = np.nonzero(e > 0.2 * e.max())[0]
    return t0 + k[0] * win if len(k) else None


def test_insert_onsets_within_100ms():
    media = SyntheticMedia()
    base = media.audio("P01_01", 10.0, 20.0)
    asset = dict(video_id="P02_01", s=0.0, e=0.4, cls="click")
    snd = prep(media.asset(asset))
    rng = np.random.default_rng(0)
    for t in (11.3, 14.05, 18.7):
        y, gains = mix(base, 10.0, [(0, t)], [snd], rng)
        on = onset(y, base, 10.0)
        assert on is not None and abs(on - (t + ASSET_PAD)) < 0.1
        assert len(gains) == 1 and np.abs(y).max() <= 0.99 + 1e-6


def test_chunks_cover_stream():
    media = SyntheticMedia(2.0, (8, 8))
    fr, ft = media.frames("v", 3.0, 8.0)
    au = media.audio("v", 3.0, 8.0)
    ch = chunk_stream(fr, ft, au, 3.0, 8.0, 0.5)
    assert len(ch) == 10
    assert all(len(c.audio) == SR // 2 for c in ch)
    assert sum(len(c.frames) for c in ch) == len(fr)
    assert all(c.t0 <= t < c.t1 for c in ch for t in c.frame_times)
