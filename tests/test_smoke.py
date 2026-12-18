"""End-to-end CPU smoke run on the stub backbone and synthetic media: Stages 1 to 3 on bench groups, Algorithm 1
under the paused and the real clock with every controller, the input ablations, and scoring."""
import json
from pathlib import Path

import pytest

from cosar.eval import savr, score
from cosar.paths import BENCH, CODE
from cosar.train import stage1, stage2, stage3
from cosar.utils.io import read_jsonl

CFG = str(CODE / "configs/smoke/stub_cosar.yaml")
pytestmark = pytest.mark.skipif(not (BENCH / "out/v3_local").exists(), reason="bench/out/v3_local not present")


def test_stages_and_eval(tmp_path):
    out = f"out_dir={tmp_path}"
    stage1.main(["--config", CFG, "--set", out])
    stage2.main(["--config", CFG, "--set", out, "--init_from", str(tmp_path / "stage1/ckpt")])
    stage3.main(["--config", CFG, "--set", out, "--init_from", str(tmp_path / "stage2/ckpt")])
    calib = json.load(open(tmp_path / "stage3/calib.json"))
    assert {"temperature", "a0", "distilled_head", "trigger_head"} <= set(calib)
    ck, cb = str(tmp_path / "stage3/ckpt"), str(tmp_path / "stage3/calib.json")
    common = ["--config", CFG, "--pool", "test", "--families", "F3,F4", "--limit", "4", "--ckpt", ck, "--calib", cb]
    ctrls = ['{"type":"cha"}', '{"type":"cha","type_agnostic":true}', '{"type":"immediate"}', '{"type":"fixed","delay":1}',
             '{"type":"confidence","thr":0.5}', '{"type":"distilled"}', '{"type":"trigger"}',
             '{"type":"cha","fallback":{"type":"distilled"}}', '{"type":"oracle"}']
    for i, c in enumerate(ctrls):
        p = tmp_path / f"pred_{i}.jsonl"
        savr.main(common + ["--controller", c, "--out", str(p)])
        rows = read_jsonl(p)
        assert len(rows) == 4
        assert all(r["tau"] >= r["tau_q"] - 1e-6 for r in rows)
    savr.main(common + ["--clock", "real", "--mute", "--out", str(tmp_path / "pred_real_mute.jsonl")])
    savr.main(common + ["--blank_frames", "--out", str(tmp_path / "pred_blank.jsonl")])
    savr.main(common + ["--random", "--out", str(tmp_path / "pred_random.jsonl")])
    real = read_jsonl(tmp_path / "pred_real_mute.jsonl")
    assert all(r["clock"] == "real" and r["mute"] for r in real)
    savr.main(common + ["--controller", ctrls[0], "--out", str(tmp_path / "pred_0.jsonl")])
    assert len(read_jsonl(tmp_path / "pred_0.jsonl")) == 4
    res = score.score(read_jsonl(tmp_path / "pred_0.jsonl"), real, boot=10)
    assert res["all"]["n"] == 4 and "MuteGap" in res["all"]
    savr.main(common + ["--controller", "oracle", "--reason", "6", "--out", str(tmp_path / "pred_reason.jsonl")])
    rr = read_jsonl(tmp_path / "pred_reason.jsonl")
    assert len(rr) == 4 and all(0 <= r["n_reason_tokens"] <= 6 and r["answer_direct"] in "ABCDEFGH" for r in rr)
    direct = {(r["gid"], r["k"], r["timing"]): r["answer_pred"] for r in read_jsonl(tmp_path / "pred_8.jsonl")}
    assert all(direct[(r["gid"], r["k"], r["timing"])] == r["answer_direct"] for r in rr)
    st = score.score(rr)["reasoning"]
    assert st["n"] == 4 and 0 <= st["changed"] <= 1


def test_baseline_objectives(tmp_path):
    for obj in ("answer_sft", "syncra", "acpo"):
        stage1.main(["--config", CFG, "--set", f"out_dir={tmp_path / obj}", f"train.objective={obj}", "train.steps=1",
                     "cpa.enabled=false"])
        assert (tmp_path / obj / "stage1/ckpt/cosar_modules.pt").exists()
    stage1.main(["--config", CFG, "--set", f"out_dir={tmp_path / 'tenc'}", "train.objective=answer_sft", "train.steps=1",
                 "model.temporal_encoding=true", "cpa.enabled=false"])
    stage1.main(["--config", CFG, "--set", f"out_dir={tmp_path / 'indep'}", "train.steps=1", "train_data.group_mode=independent",
                 "train_data.K=2"])
