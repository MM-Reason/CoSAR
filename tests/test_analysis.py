import json
import math

import numpy as np
import pytest

from cosar.analysis import collect, errors, figures, rq1, tables

LETTERS = "ABCD"


def synth_rows(n_groups=6, acc=0.75, delay=1.0, seed=0, trace=False, with_anchor=True):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for k in range(2):
            for timing in ("retrospective", "realtime", "forward"):
                tq = 10.0 + g
                ev = tq + (2.0 if timing == "forward" else -1.0)
                ok = (g * 2 + k) % 4 != 3 if acc == 0.75 else bool(rng.random() < acc)
                onscreen = k == 0
                pred = "A" if ok else "B"
                tau = max(tq, ev) + delay
                r = dict(gid=f"g{g}", family="F1" if g % 2 == 0 else "F3", k=k, timing=timing, tau_q=tq, tau_ev=ev, tau_arr=ev - 0.5,
                         answer_true="A", answer_pred=pred, tau=tau, correct=ok, onscreen=onscreen, none_letter="D", lag=1.5 * (k + 1),
                         n_amb=1 + g % 3, nearest_is_wrong=False, class_heldout=False, conf=0.5, probs=[0.4, 0.3, 0.2, 0.1],
                         p_off=0.2 if onscreen else 0.7, anchor=dict(onset=ev - 0.5, modality=0, type=g % 3, prob=0.9) if with_anchor else None,
                         controller="cha", clock="paused", mute=False, blank=False)
                if trace:
                    r["trace"] = [dict(t=tq + 0.5 * i, conf=0.5, best="A", arr=0.1, theta=0.5, T_star=tq + 2.0, p_off=r["p_off"], hazard=0.1, stop_prob=0.2)
                                  for i in range(1, 5)]
                rows.append(r)
    return rows


def write(runs, name, tag, rows, pool="test", suffix=""):
    p = runs / name / "eval" / pool / f"{tag}{suffix}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


@pytest.fixture
def runs(tmp_path):
    r = tmp_path / "runs"
    cha = synth_rows(trace=True)
    write(r, "minicpmo45_cosar", "cha", cha)
    write(r, "minicpmo45_cosar", "cha", synth_rows(delay=2.0, seed=1), suffix="__real")
    for d in (1, 2, 4, 8):
        write(r, "minicpmo45_cosar", f"fixed{d}", synth_rows(delay=float(d), seed=d))
    write(r, "minicpmo45_cosar", "immediate", synth_rows(delay=0.0, seed=9))
    write(r, "minicpmo45_cosar", "cha", synth_rows(n_groups=3), pool="natural")
    write(r, "minicpmo45_cosar", "oracle", synth_rows(trace=True))
    write(r, "minicpmo45_zeroshot", "oracle", synth_rows(acc=0.5, seed=2, with_anchor=False))
    write(r, "minicpmo45_zeroshot", "immediate", synth_rows(acc=0.5, seed=2, with_anchor=False))
    write(r, "minicpmo45_zeroshot", "immediate", synth_rows(acc=0.2, seed=3, with_anchor=False), suffix="__mute")
    write(r, "full", "oracle", synth_rows())
    write(r, "no_prior", "oracle", synth_rows(acc=0.5, seed=4))
    for n in ("K2", "K3", "omega0.3", "Lb1", "Lb2", "M2", "Hb4"):
        write(r, n, "oracle", synth_rows(seed=hash(n) % 100, acc=0.6))
    for lam in ("lam0.01", "lam0.1"):
        write(r, lam, "cha", synth_rows(delay=3.0 if lam == "lam0.01" else 1.0, seed=7))
    for t in ("fixed1", "fixed2", "fixed4", "fixed8", "conf", "hazard_typed_offscreen"):
        write(r, t, t, synth_rows(delay=1.0, seed=5))
    for i in range(3):
        write(r, f"rho{['0', '0.1', '1'][i]}", "cha", synth_rows(seed=10 + i))
    (r / "minicpmo45_cosar").mkdir(exist_ok=True)
    (r / "minicpmo45_cosar" / "efficiency.json").write_text(json.dumps(dict(per_step_latency_ms=[10, 20], peak_mem_gb=18.5, throughput_tok_s=50, rtf=0.4, extra_params=3.2e6)))
    ext = r / "minicpmo45_cosar" / "ext"
    ext.mkdir()
    (ext / "avtrace.jsonl").write_text("\n".join(json.dumps(dict(benchmark="avtrace", score=s)) for s in (1, 0, 1, 1)) + "\n")
    attn = r / "minicpmo45_cosar" / "attn"
    attn.mkdir()
    rng = np.random.default_rng(0)
    np.savez(attn / "test.npz", layer_audio_share=rng.random((10, 12)), lag_profile_bins=np.linspace(-8, 8, 64), lag_profile_mass=rng.random((3, 64)),
             eta_null=rng.random(50), offscreen_label=rng.integers(0, 2, 50), kernels=rng.random((3, 64)), kernels_hat=rng.random((3, 64)))
    return r


def test_known_accuracy_in_table_rows(runs):
    df = collect.table_rows("main", "test", runs)
    assert math.isclose(df[df.name == "minicpmo45_cosar"].iloc[0]["Acc"], 75.0)
    assert math.isclose(df[df.name == "minicpmo45_zeroshot"].iloc[0]["Acc"], 50.0, abs_tol=30)
    cpa = collect.table_rows("abl_cpa", "test", runs)
    assert math.isclose(cpa[cpa.name == "full"].iloc[0]["BAcc"], 100.0)
    df = cpa
    assert df[df.name == "gauss0"]["BAcc"].isna().all()
    assert len(df) == len(collect.entries("tab:abl_cpa"))


def test_missing_runs_do_not_crash(tmp_path):
    for t in collect.TABLE_IDS:
        df = collect.table_rows(t, "test", tmp_path)
        assert len(df) > 0


def test_tables_written(runs, tmp_path):
    out = tmp_path / "tables"
    done = tables.write_tables(runs, out)
    assert set(done) == set(collect.TABLE_IDS)
    import pandas as pd
    cpa = pd.read_csv(out / "abl_cpa.csv")
    assert math.isclose(cpa[cpa.name == "full"]["BAcc"].iloc[0], 100.0)
    tex = (out / "abl_cpa.tex").read_text()
    assert r"\textbf{100.0}" in tex and r"\\" in tex
    main = pd.read_csv(out / "main.csv")
    assert math.isclose(main[(main.backbone == "minicpmo45") & (main.row == "CoSAR")]["Acc"].iloc[0], 75.0)
    assert math.isclose(main[(main.backbone == "minicpmo45") & (main.row == "Zero-shot")]["GAcc"].iloc[0] >= 0, True)
    ext = pd.read_csv(out / "ext_av.csv")
    assert math.isclose(ext[(ext.backbone == "minicpmo45") & (ext.row == "CoSAR")]["AVTrace"].iloc[0], 75.0)
    eff = pd.read_csv(out / "efficiency.csv")
    assert math.isclose(eff[eff.method == "cosar"]["ms/step"].iloc[0], 15.0)
    cha = pd.read_csv(out / "abl_cha.csv")
    assert len(cha) == 9


def test_figures_written(runs, tmp_path):
    out = tmp_path / "figs"
    paths = figures.make_figures(runs, out, thresholds=dict(kappa=0.05, gamma=0.5))
    assert len(paths) == 5
    for p in paths:
        assert p.exists() and p.read_bytes()[:4] == b"%PDF"


def test_figures_with_empty_runs(tmp_path):
    paths = figures.make_figures(tmp_path / "none", tmp_path / "figs")
    assert all(p.exists() for p in paths)


def test_errors_and_rq1(runs, tmp_path):
    f, m = errors.error_tables(runs)
    assert len(m) > 0 and set(errors.CATEGORIES) <= set(m.columns)
    assert (m[list(errors.CATEGORIES)].sum(axis=1) == m["n_wrong"]).all()
    mg, bn = rq1.run(runs, tmp_path / "rq1")
    assert not mg.empty and not bn.empty
    assert (tmp_path / "rq1" / "fig_diag_bind.pdf").exists()


def test_categorize():
    base = dict(answer_true="A", answer_pred="B", tau_arr=10.0, tau_q=11.0, none_letter="D", onscreen=True, n_amb=1, lag=1.0,
                anchor=dict(onset=10.2))
    assert errors.categorize(dict(base, answer_pred="A")) is None
    assert errors.categorize(dict(base, anchor=None)) == "anchor"
    assert errors.categorize(dict(base, anchor=dict(onset=12.0))) == "anchor"
    assert errors.categorize(dict(base, answer_pred="D")) == "offscreen"
    assert errors.categorize(dict(base, n_amb=3)) == "dense"
    assert errors.categorize(dict(base, lag=9.0)) == "lag_window"
    assert errors.categorize(base) == "other"
    assert errors.categorize(dict(base, anchor=None), anchor_head=False) == "other"
