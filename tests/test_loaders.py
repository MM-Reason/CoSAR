"""Group loader on the real bench JSONL (v2_local and v3_local) and on synthetic rows with missing and extra fields."""
import json

import pytest

from cosar.coupling.table import synthetic_table
from cosar.data.groups import TIMINGS, group_from_dict, load_groups, load_partition, question_for, timings_of
from cosar.data.stream import build_items
from cosar.paths import BENCH

V2, V3 = BENCH / "out/v2_local", BENCH / "out/v3_local"


@pytest.mark.skipif(not V3.exists(), reason="bench/out/v3_local not present")
def test_v3_pools_and_fields():
    gs = load_groups(V3)
    assert len(gs) > 100
    pools = {g.split for g in gs} | {p.stem.split("_")[-1] for p in V3.glob("f*_groups_*.jsonl")}
    assert {"train", "dev", "test"} <= pools
    for g in gs:
        assert len({m.answer for m in g.members}) == g.K
        assert g.query_times_source == "bench"
        for k in range(g.K):
            for t in timings_of(g, k):
                assert g.members[k].query_times[t] is not None
        q, opts = question_for(g, "forward")
        assert q and len(opts) == len(g.options)
    part = load_partition(BENCH / "out/partition.json")
    if part:
        test_vids = set(part["pools"]["test"])
        assert all(g.video_id in test_vids for g in load_groups(V3, pools=["test"]))


@pytest.mark.skipif(not V2.exists(), reason="bench/out/v2_local not present")
def test_v2_fallback_query_times():
    gs = load_groups(V2)
    assert len(gs) > 100
    assert all(g.query_times_source == "fallback" for g in gs)
    for g in gs[:50]:
        qt = g.members[0].query_times
        assert qt["forward"] <= qt["realtime"] <= qt["retrospective"]


def minimal():
    return dict(family="F4", video_id="P01_01", clip=[10.0, 70.0], question="Is it visible?", options=["yes", "no"],
                assets=[dict(video_id="P02_01", s=1.0, e=1.5, cls="click")],
                members=[dict(answer="A", tau_ev=31.0, inserts=[dict(a=0, t=30.0)]),
                         dict(answer="B", tau_ev=41.0, inserts=[dict(a=0, t=40.0)], onscreen=False)])


def test_missing_and_extra_fields():
    d = minimal()
    d["unknown_field"] = {"x": 1}
    d["members"][0]["mystery"] = 3
    g = group_from_dict(d, fallback_gid="f4_x_0")
    assert g.gid == "f4_x_0" and g.participant == "P01"
    assert g.extra["unknown_field"] == {"x": 1} and g.members[0].extra["mystery"] == 3
    assert set(g.query_times) == set(TIMINGS)
    items = build_items([g], synthetic_table(), context_s=20.0, max_wait_s=5.0)
    assert len(items) == 6
    assert all(it.t_start >= 10.0 and it.t_end <= 70.0 for it in items)


def test_null_timing_is_skipped():
    d = minimal()
    d["query_times"] = dict(forward=None, realtime=35.0, retrospective=45.0)
    g = group_from_dict(d)
    assert set(timings_of(g, 0)) == {"realtime", "retrospective"}
    items = build_items([g], synthetic_table())
    assert {it.timing for it in items} == {"realtime", "retrospective"}


def test_legacy_single_insert():
    d = minimal()
    d["asset"] = d.pop("assets")[0]
    d["members"][0] = dict(answer="A", tau_ev=31.0, t_insert=30.0)
    g = group_from_dict(json.loads(json.dumps(d)))
    assert g.members[0].inserts[0].t == 30.0 and len(g.assets) == 1
