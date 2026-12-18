import json
import shutil
from pathlib import Path

import pytest

from cosar.eval import external_run
from cosar.eval.external import REGISTRY
from cosar.eval.external.base import Adapter, ExtItem
from cosar.paths import FFMPEG, REPO
from cosar.utils.config import load_config

CLIP = REPO / "data/pilotB_clips/q0090.mp4"
CFG = Path(__file__).resolve().parents[1] / "configs/smoke/stub_cosar.yaml"


def test_query_inside_stream():
    cfg = load_config(CFG)
    off = external_run.to_stream_item(ExtItem("x", "1", None, "q", ["a", "b"], "A"), cfg, 20.064)
    assert off.t_end == 20.0 and off.tau_q == 20.0
    st = external_run.to_stream_item(ExtItem("x", "2", None, "q", ["a", "b"], "A", tau_q=19.9), cfg, 20.064)
    assert st.tau_q <= st.t_end and abs((st.t_end - st.t_start) / 0.5 - round((st.t_end - st.t_start) / 0.5)) < 1e-6


@pytest.mark.skipif(not CLIP.exists() or not (Path(FFMPEG).exists() or shutil.which(FFMPEG)), reason="needs a local clip and ffmpeg")
def test_external_run_fake_adapter(tmp_path):
    class Fake(Adapter):
        name = "fake_test"

        def items(self, root, split="test"):
            yield ExtItem("fake_test", "off", str(CLIP), "q", ["a", "b", "c", "d"], "B")
            yield ExtItem("fake_test", "str", str(CLIP), "q", ["a", "b", "c", "d"], "C", tau_q=3.0, task="s")
            yield ExtItem("fake_test", "long", str(CLIP), "q", ["a", "b"], "A", clip=(0.0, 4.0), task="l")

    REGISTRY["fake_test"] = Fake
    out = tmp_path / "ext.jsonl"
    try:
        external_run.main(["--config", str(CFG), "--set", "ext.max_dense_s=3.0", "ext.n_sparse=4", "--benchmark", "fake_test",
                           "--root", str(tmp_path), "--out", str(out)])
    finally:
        REGISTRY.pop("fake_test")
    rows = [json.loads(l) for l in open(out)]
    assert [r["item_id"] for r in rows] == ["off", "str", "long"]
    assert all(r["conf"] is not None for r in rows)
    assert rows[1]["controller"] == "cha" and rows[0]["controller"] == "immediate"
    assert json.load(open(out.with_suffix(".summary.json")))["n"] == 3


@pytest.mark.skipif(not CLIP.exists() or not (Path(FFMPEG).exists() or shutil.which(FFMPEG)), reason="needs a local clip and ffmpeg")
def test_external_run_open_ended(tmp_path):
    class FakeOpen(Adapter):
        name = "fake_open"
        streaming = True
        open_ended = True

        def items(self, root, split="test"):
            yield ExtItem("fake_open", "f1", str(CLIP), "What happens next?", [], "a cup falls", tau_q=2.0, tau_ev=3.0,
                          task="forward")

        def score(self, item, prediction):
            return 0.0

    REGISTRY["fake_open"] = FakeOpen
    out = tmp_path / "open.jsonl"
    try:
        assert external_run.main(["--config", str(CFG), "--benchmark", "fake_open", "--root", str(tmp_path), "--check"]) == 0
        external_run.main(["--config", str(CFG), "--benchmark", "fake_open", "--root", str(tmp_path), "--controller",
                           "immediate", "--gen_tokens", "4", "--out", str(out)])
    finally:
        REGISTRY.pop("fake_open")
    r = json.loads(open(out).readline())
    assert isinstance(r["answer_pred"], str) and r["tau_ev"] == 3.0 and r["question"] == "What happens next?"
    assert abs(r["tau"] - 2.0) < 1e-6


def test_judge_offline_rules():
    from cosar.eval import judge
    assert judge.parse_score('{"explanation": "ok", "score": 4}') == 4 and judge.parse_score("nothing") == 0
    early = dict(task="forward", tau_q=36.0, tau_ev=42.0, tau=37.0, answer_pred="she goes early", item_id="x")
    r = judge.judge_row(early, "http://127.0.0.1:9", None, "m")
    assert r["timing_category"] == "early" and r["judge_score"] == 0
    silent = dict(task="instant", tau_q=5.0, tau_ev=5.0, tau=5.0, answer_pred="Silent.", item_id="y")
    assert judge.judge_row(silent, "http://127.0.0.1:9", None, "m")["judge_score"] == 0
