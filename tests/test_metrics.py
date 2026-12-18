import math

import numpy as np

from cosar.eval import metrics as M


def row(gid, k, pred, true, timing="retrospective", family="F1", tau=5.0, tau_ev=4.0, tau_q=3.0, onscreen=True, lag=0.5,
        n_amb=1, none_letter="D", probs=None):
    return dict(gid=gid, k=k, answer_pred=pred, answer_true=true, timing=timing, family=family, tau=tau, tau_ev=tau_ev,
                tau_q=tau_q, onscreen=onscreen, lag=lag, n_amb=n_amb, none_letter=none_letter, probs=probs)


def test_acc_gacc_ari():
    rows = [row("g1", 0, "A", "A"), row("g1", 1, "B", "B"), row("g1", 2, "A", "C"),
            row("g2", 0, "A", "A"), row("g2", 1, "B", "B")]
    assert math.isclose(M.acc(rows), 4 / 5)
    assert math.isclose(M.gacc(rows), 0.5)
    assert math.isclose(M.ari(rows), np.mean([2 / 3, 1.0]))
    assert math.isclose(M.gacc(rows, {"g1": 3, "g2": 3}), 0.0)
    same = [row("g", k, "A", "ABC"[k]) for k in range(3)]
    assert M.ari(same) == 0.0 and M.gacc(same) == 0.0


def test_groups_split_by_timing():
    rows = [row("g", 0, "A", "A", "forward"), row("g", 1, "B", "B", "forward"),
            row("g", 0, "A", "A", "retrospective"), row("g", 1, "A", "B", "retrospective")]
    assert math.isclose(M.gacc(rows), 0.5)


def test_bacc_strata():
    rows = [row("g", 0, "A", "A", lag=0.1, n_amb=1), row("g", 1, "A", "B", lag=-0.2, n_amb=2),
            row("h", 0, "A", "A", lag=1.0, n_amb=3), row("h", 1, "B", "B", lag=2.0, n_amb=4),
            row("x", 0, "A", "B", family="F3", lag=None)]
    b = M.bacc(rows, edges=[0, 0.5, 1.5, 10])
    assert b["n_binding"] == 4 and math.isclose(b["BAcc"], 0.75)
    assert math.isclose(b["BAcc_absq1"], 0.5) and b["BAcc_absq2"] == 1.0 and b["BAcc_absq3"] == 1.0
    assert b["BAcc_neg"] == 0.0 and b["BAcc_pos"] == 1.0
    assert b["BAcc_namb1"] == 1.0 and b["BAcc_namb2"] == 0.0 and b["BAcc_namb>=3"] == 1.0


def test_off_f1_and_ece():
    rows = [row("a", 0, "D", "D", onscreen=False, probs=[0, 0, 0, 0.9]), row("a", 1, "D", "A", onscreen=True, probs=[0.4, 0, 0, 0.6]),
            row("b", 0, "A", "D", onscreen=False, probs=[0.7, 0, 0, 0.3]), row("b", 1, "A", "A", onscreen=True, probs=[0.9, 0, 0, 0.1])]
    assert math.isclose(M.off_f1(rows), 2 * 1 / (2 * 1 + 1 + 1))
    assert M.ece([0.9, 0.1], [1, 0]) < 0.11
    assert 0 <= M.off_ece(rows) <= 1


def test_timing_metrics():
    rows = [row("a", 0, "A", "A", tau=4.0, tau_ev=4.0), row("a", 1, "A", "A", tau=7.0, tau_ev=4.0),
            row("b", 0, "A", "A", tau=3.0, tau_ev=4.0), row("b", 1, "B", "A", tau=5.0, tau_ev=4.0)]
    assert math.isclose(M.premature_rate(rows), 0.25)
    assert math.isclose(M.twa(rows, 3.0), (1 + math.exp(-1)) / 4)
    assert math.isclose(M.mean_latency(rows), np.mean([1, 4, 0, 2]))


def test_aulc():
    assert math.isclose(M.aulc([(0.0, 1.0)], 10), 1.0, rel_tol=1e-3)
    assert math.isclose(M.aulc([(5.0, 1.0)], 10), 0.5, rel_tol=1e-2)
    assert M.aulc([(1.0, 0.5), (2.0, 0.8)], 10) > M.aulc([(1.0, 0.5)], 10)


def test_bootstrap_interval_contains_point():
    rows = [row(f"g{i}", 0, "A", "A" if i % 3 else "B") for i in range(60)]
    lo, hi = M.bootstrap(rows, M.acc, 200)
    assert lo <= M.acc(rows) <= hi


def test_bootstrap_paired():
    a = [row(f"g{i}", 0, "A", "A" if i % 3 else "B") for i in range(60)]
    b = [row(f"g{i}", 0, "A", "A" if i % 2 else "B") for i in range(60)]
    res = M.bootstrap_paired(a, b, {"Acc": M.acc}, 200)
    d, lo, hi = res["Acc"]
    assert math.isclose(d, M.acc(a) - M.acc(b)) and lo <= d <= hi
    d0, lo0, hi0 = M.bootstrap_paired(a, a, {"Acc": M.acc}, 50)["Acc"]
    assert d0 == lo0 == hi0 == 0.0
