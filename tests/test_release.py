"""Loader and eval-runner checks on the SAVR-Bench v3 release (bench/out/v3_local/release/savr_<pool>.jsonl) and on the
source of K-hat. Expected counts are read from the release's own stats.md, so a rerun of the bench chain keeps them valid."""
import json
import re
from collections import Counter

import numpy as np
import pytest

from cosar.coupling.table import synthetic_table
from cosar.data.groups import TIMINGS, group_from_dict, load_groups, load_partition, question_for, release_dir, timings_of
from cosar.eval.savr import load_items
from cosar.models.build import load_table
from cosar.paths import BENCH, CODE, COUPLING_PILOT
from cosar.utils.config import load_config

V3 = BENCH / "out/v3_local"
REL = V3 / "release"
POOLS = ("test", "dev", "train")
PROBE_KEYS = {"position_solved", "position_member_acc", "text_answer"}
pytestmark = pytest.mark.skipif(not (REL / "savr_test.jsonl").exists(), reason="bench/out/v3_local/release not present")


def stats_table():
    rows = {}
    for line in open(REL / "stats.md"):
        m = re.match(r"\|\s*(test|dev|train)\s*\|\s*(F\d)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", line)
        if m and (m[1], m[2]) not in rows:
            rows[(m[1], m[2])] = (int(m[3]), int(m[4]))
    return rows


@pytest.fixture(scope="module")
def release():
    return {p: load_groups(V3, pools=[p]) for p in POOLS}


def test_root_resolves_to_release():
    assert release_dir(V3) == REL and release_dir(REL) == REL
    with pytest.raises(FileNotFoundError):
        load_groups(CODE / "configs", pools=["test"], layout="release")


def test_counts_match_stats(release):
    expected = stats_table()
    assert expected, "per-family table not found in stats.md"
    text = open(REL / "stats.md").read()
    for p in POOLS:
        gs = release[p]
        n_lines = sum(1 for l in open(REL / f"savr_{p}.jsonl") if l.strip())
        assert len(gs) == n_lines
        fam = Counter(g.family for g in gs)
        mem = Counter()
        for g in gs:
            mem[g.family] += g.K
        for (pool, f), (n_g, n_m) in expected.items():
            if pool == p:
                assert (fam[f], mem[f]) == (n_g, n_m), (p, f)
        m = re.search(rf"{p} total: (\d+) groups, (\d+) members", text)
        assert m and (len(gs), sum(g.K for g in gs)) == (int(m[1]), int(m[2]))
        assert {g.split for g in gs} == {p}


def test_v3_schema(release):
    for p, gs in release.items():
        assert len({g.gid for g in gs}) == len(gs)
        for g in gs:
            assert g.query_times_source == "bench" and set(g.query_times) == set(TIMINGS)
            assert all(v is None or isinstance(v, float) for v in g.query_times.values())
            assert g.question_stream and len(g.options_stream) == len(g.options)
            assert 1 <= len(g.paraphrases) <= 2 and 1 <= len(g.paraphrases_stream) <= 2
            assert set(g.probe) == PROBE_KEYS
            assert isinstance(g.class_heldout, bool)
            assert len({m.answer for m in g.members}) == g.K
            assert all(m.answer in "ABCDEFGH"[: len(g.options)] for m in g.members)
            for m in g.members:
                for t in TIMINGS:
                    q = g.query_times[t]
                    assert m.query_times.get(t) == q
                    if q is not None:
                        assert m.complete_at_query[t] == (m.tau_ev <= q)
                        assert g.clip[0] <= q <= g.clip[1]
            if g.query_times["forward"] is not None and g.query_times["realtime"] is not None:
                assert g.query_times["forward"] < g.query_times["realtime"]
    assert not any(g.class_heldout for g in release["train"])


def test_partition_pools(release):
    part = load_partition(BENCH / "out/partition.json")
    if part is None:
        pytest.skip("bench/out/partition.json not present")
    for p, gs in release.items():
        assert {g.video_id for g in gs} <= set(part["pools"][p])


def test_release_is_filtered_subset(release):
    for p, gs in release.items():
        full = {g.gid for g in load_groups(V3, pools=[p], layout="per_family")}
        if not full:
            continue
        rel = {g.gid for g in gs}
        assert rel <= full and len(rel) < len(full)


def test_null_query_times(release):
    gs = [g for p in POOLS for g in release[p]]
    share = np.mean([g.query_times["forward"] is None for g in gs])
    assert 0.0 < share < 0.15
    g = next(g for g in gs if g.query_times["forward"] is None)
    assert "forward" not in timings_of(g, 0)


def test_query_times_inside_clip(release):
    """Bench step 5 (fixed 2026-12-10) places every query time in [clip start + 2 s, clip end], so the loader guard
    (drop_outside_clip) never fires on the release."""
    for p in POOLS:
        assert not any(g.extra.get("dropped_query_times") for g in release[p])
        for line in open(REL / f"savr_{p}.jsonl"):
            d = json.loads(line)
            c0, c1 = d["clip"]
            assert all(c0 + 2.0 - 1e-6 <= v <= c1 for v in d["query_times"].values() if v is not None), d["gid"]


def test_guard_drops_outside_clip():
    g = group_from_dict(dict(family="F6", video_id="P01_01", clip=[87.393, 239.31], question="q", options=["0", "1"],
                             assets=[], members=[dict(answer="A", tau_ev=150.0, inserts=[dict(a=0, t=140.0)]),
                                                 dict(answer="B", tau_ev=160.0, inserts=[dict(a=0, t=150.0)])],
                             query_times=dict(forward=None, realtime=78.041, retrospective=170.0)))
    assert g.extra["dropped_query_times"] == {"realtime": 78.041}
    assert timings_of(g, 0) == ["retrospective"] and timings_of(g, 1) == ["retrospective"]


def test_paraphrases(release):
    g = release["test"][0]
    assert question_for(g, "retrospective", paraphrase=0)[0] == g.paraphrases[0]
    assert question_for(g, "forward", paraphrase=0)[0] == g.paraphrases_stream[0]
    assert question_for(g, "forward")[0] == g.question_stream


def test_eval_runner_reads_release(release):
    cfg = load_config(CODE / "configs/main/minicpmo45_cosar.yaml")
    assert cfg["data"]["bench_layout"] == "release"
    table = synthetic_table()
    for p in ("test", "dev"):
        items = load_items(cfg, p, table=table)
        expected = sum(len(timings_of(g, k)) for g in release[p] for k in range(g.K))
        assert len(items) == expected
        assert {it.gid for it in items} == {g.gid for g in release[p]}
    f3 = load_items(cfg, "test", families=["F3"], timings=["retrospective"], table=table)
    assert f3 and {it.family for it in f3} == {"F3"} and {it.timing for it in f3} == {"retrospective"}


def test_khat_from_heldout_fit():
    part = load_partition(BENCH / "out/partition.json")
    if part:
        assert part["fit"].endswith("fit_sound_heldout.pkl")
    cfg = load_config(CODE / "configs/main/minicpmo45_cosar.yaml")
    assert cfg["coupling"]["fit_sound"].endswith("fit_sound_heldout.pkl")
    if not (COUPLING_PILOT / "results/fit_sound_heldout.pkl").exists():
        pytest.skip("pilot fits not present")
    t = load_table(cfg)
    assert t.meta["fit_sound"].endswith("fit_sound_heldout.pkl")
    no_artifact = load_table(load_config(CODE / "configs/main/minicpmo45_cosar.yaml", ["coupling.path=/nonexistent/khat.npz"]))
    assert no_artifact.meta["fit_sound"].endswith("fit_sound_heldout.pkl")


def test_full_fit_is_refused(tmp_path):
    t = synthetic_table()
    t.meta["fit_sound"] = str(COUPLING_PILOT / "results/fit_sound.pkl")
    t.save(tmp_path / "khat.npz")
    cfg = load_config(CODE / "configs/main/minicpmo45_cosar.yaml", [f"coupling.path={tmp_path / 'khat.npz'}"])
    with pytest.raises(ValueError, match="fit_sound_heldout"):
        load_table(cfg)
