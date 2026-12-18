"""Natural part of SAVR-Bench (bench/step2_natural.py; release/savr_<pool>_natural.jsonl): one member per item, the
original EPIC audio and no insertion, so the question anchor is the sound in member `events`."""
import pytest

from cosar.coupling.table import synthetic_table
from cosar.data.groups import group_from_dict, load_groups
from cosar.data.stream import anchor_of
from cosar.paths import BENCH

REL = BENCH / "out/v3_full/release"


def natural_dict(family="F1"):
    m = dict(label="open fridge", answer="B", inserts=[], events=[dict(t=50.0, e=50.4, cls="open / close")],
             tau_ev=50.5, lag=1.2 if family == "F1" else None, onscreen=True if family == "F1" else False,
             query_times=dict(forward=None, realtime=48.0, retrospective=56.0))
    return dict(gid=f"n{family.lower()}_test_00000", family=family, split="test", video_id="P01_01", clip=[20.0, 80.0],
                question="Which visible action produced the opening or closing sound?",
                options=["take milk", "open fridge", "put down cup", "none of the visible actions"], assets=[],
                members=[m], natural=True, sound_class="open / close", action="put down cup", action_s=52.0, action_e=55.0)


@pytest.mark.parametrize("family", ["F1", "F3"])
def test_anchor_is_the_natural_sound(family):
    table = synthetic_table()
    table.sound_classes = ["water", "open / close"]
    g = group_from_dict(natural_dict(family))
    modality, onset, typ, arr = anchor_of(g, g.members[0], table)
    assert (modality, onset, typ) == ("audio", 50.0, 1)
    assert arr == pytest.approx(48.8 if family == "F1" else 50.0)


@pytest.mark.skipif(not (REL / "savr_test_natural.jsonl").exists(), reason="natural release not present")
def test_natural_release():
    for pool in ("test_natural", "dev_natural"):
        gs = load_groups(BENCH / "out/v3_full", pools=[pool])
        assert gs and all(g.K == 1 and not g.assets and g.extra.get("natural") for g in gs)
        assert {g.family for g in gs} <= {"F1", "F3"}
        for g in gs:
            m = g.members[0]
            assert not m.inserts and len(m.extra["events"]) == 1
            assert g.clip[0] < m.extra["events"][0]["t"] < g.clip[1]
            assert g.extra["virtual_first"] <= m.tau_ev <= g.extra["virtual_last"] + 1e-6
