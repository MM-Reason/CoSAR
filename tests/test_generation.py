from pathlib import Path

import numpy as np
import torch

from cosar.data.stream import chunk_stream
from cosar.models.build import build_model, load_table
from cosar.models.session import Session
from cosar.utils.config import load_config

CFG = Path(__file__).resolve().parents[1] / "configs/smoke/stub_cosar.yaml"


def _session():
    cfg = load_config(CFG)
    model, _ = build_model(cfg, load_table(cfg))
    model.eval()
    rng = np.random.default_rng(0)
    ft = np.arange(0, 4, 0.5)
    frames = rng.integers(0, 255, (len(ft), 32, 48, 3), dtype=np.uint8)
    audio = rng.normal(0, 0.1, 4 * 16000).astype(np.float32)
    sess = Session(model, record=False)
    sess.start(0.0)
    for ch in chunk_stream(frames, ft, audio, 0.0, 4.0):
        sess.append_chunk(ch)
    sess.ask("Which action made the sound?", ["a", "b", "c", "d"], 4.0)
    return sess


@torch.no_grad()
def test_generate_and_reason_restore_cache():
    sess = _session()
    n0 = len(sess)
    before = sess.readout(4)["logits"]
    text, ids = sess.generate(sess.bb.answer_open(), max_new_tokens=5)
    assert len(ids) <= 5 and isinstance(text, str) and len(sess) == n0
    r = sess.reason_readout(4, max_new_tokens=7)
    assert r["n_tokens"] <= 7 and r["logits"].shape == (4,) and len(sess) == n0
    assert torch.allclose(sess.readout(4)["logits"], before, atol=1e-5)


def test_reason_split():
    from cosar.eval.reason_split import split
    rows = [dict(gid="g", k=0, timing="forward", answer_true="B", answer_pred="B", answer_direct="A", correct=True,
                 probs=[0.6, 0.4], probs_reason=[0.1, 0.9], reasoning="x", n_reason_tokens=3, reason_truncated=False)]
    d, r = split(rows)
    assert d[0]["answer_pred"] == "A" and not d[0]["correct"] and d[0]["probs"] == [0.6, 0.4] and "reasoning" not in d[0]
    assert r[0]["answer_pred"] == "B" and r[0]["correct"] and r[0]["probs"] == [0.1, 0.9] and r[0]["n_reason_tokens"] == 3
    assert "n_reason_tokens" not in d[0] and r[0]["answer_direct"] == "A" and "reasoning" not in r[0]
    from cosar.eval.score import reasoning_stats
    st = reasoning_stats(r)
    assert st["changed"] == 1.0 and st["wrong_to_right"] == 1.0 and st["Acc_direct"] == 0.0
