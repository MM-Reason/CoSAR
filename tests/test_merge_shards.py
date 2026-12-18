import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("merge_shards", Path(__file__).resolve().parents[1] / "scripts/merge_shards.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_merge_in_shard_order(tmp_path):
    s = tmp_path / "run/eval/dev/shards"
    for i in range(3):
        _write(s / f"cha_s{i}of3.jsonl", [dict(i=i, k=k) for k in range(2)])
        _write(s / f"cha__mute_s{i}of3.jsonl", [dict(i=i)])
    ms.main([str(tmp_path / "run"), "--no-score"])
    rows = [json.loads(x) for x in open(tmp_path / "run/eval/dev/cha.jsonl")]
    assert [r["i"] for r in rows] == [0, 0, 1, 1, 2, 2]
    assert len(open(tmp_path / "run/eval/dev/cha__mute.jsonl").readlines()) == 3


def test_missing_shard_stops(tmp_path):
    s = tmp_path / "run/eval/dev/shards"
    _write(s / "oracle_s0of2.jsonl", [dict(a=1)])
    with pytest.raises(SystemExit):
        ms.main([str(tmp_path / "run"), "--no-score"])
    assert not (tmp_path / "run/eval/dev/oracle.jsonl").exists()


def test_mixed_splits_stop(tmp_path):
    s = tmp_path / "run/eval/dev/shards"
    _write(s / "cha_s0of1.jsonl", [dict(a=1)])
    _write(s / "cha_s0of2.jsonl", [dict(a=1)])
    _write(s / "cha_s1of2.jsonl", [dict(a=2)])
    with pytest.raises(SystemExit):
        ms.main([str(tmp_path / "run"), "--no-score"])
