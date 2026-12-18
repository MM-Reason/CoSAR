"""CPA logit bias, null slot and binding posterior (Eqs. bias, null and Theorem 1 at the level of one head), the prior
forms of the ablation, and equality of incremental streaming and a full pass on the stub backbone."""
import math

import numpy as np
import torch

from cosar.coupling.kernels import BIN, NBIN, W, ZERO_BIN
from cosar.coupling.posterior import binding_posterior
from cosar.coupling.table import synthetic_table
from cosar.data.media import SyntheticMedia
from cosar.data.stream import Chunk
from cosar.models.backbones.base import Segment
from cosar.models.cosar import CoSAR
from cosar.models.cpa import CPAContext, cpa_heads
from cosar.models.prior import AUDIO, TEXT, VISUAL, CouplingPrior
from cosar.models.session import Session, training_sequence
from cosar.models.backbones.stub import StubBackbone


def one_sided_mass(seed=0):
    """Lag law with all mass at Delta >= 0, so that S(0) = pi for an audio query (every source already visible)."""
    rng = np.random.default_rng(seed)
    m = np.zeros(NBIN)
    m[ZERO_BIN:] = rng.uniform(0.2, 1.0, NBIN - ZERO_BIN)
    return m / m.sum()


def build_query(n=4, pi=0.3, T_W=8.0, seed=0):
    rng = np.random.default_rng(seed)
    lags = np.sort(rng.uniform(0.1, T_W - 0.1, n))[::-1]
    llr = rng.normal(size=n)
    t_vis = -lags
    times = torch.tensor(list(t_vis) + [0.0])
    mod = torch.tensor([VISUAL] * n + [AUDIO])
    ctx = CPAContext(T_W=T_W, p_min=1e-9, null_slot=True, record=True)
    ctx.begin(mod, times, torch.tensor(list(range(n)) + [-1]))
    mass = torch.tensor(one_sided_mass(seed), dtype=torch.float32)[None].repeat(n + 1, 1)
    log_prior = torch.log(mass / BIN)
    surv0 = pi
    null_base = torch.full((n + 1,), math.log(surv0) - math.log((1 - pi) * T_W))
    dh = n + 2
    k = torch.zeros(1, n + 1, dh)
    for j in range(n):
        k[0, j, j] = 1.0
    k[0, n, n] = 1.0
    q = torch.zeros(1, n + 1, dh)
    q[0, n, :n] = torch.tensor(llr, dtype=torch.float32)
    v = torch.randn(1, n + 1, dh)
    return ctx, q, k, v, log_prior, null_base, lags, llr, mass[0].numpy(), pi, T_W


def test_cpa_weights_equal_bayes_posterior():
    ctx, q, k, v, lp, nb, lags, llr, mass, pi, T_W = build_query()
    n = len(lags)
    cpa_heads(q, k, v, torch.zeros(1, q.shape[-1]), torch.zeros(1, q.shape[-1]), ctx, lp, nb, 1.0)
    ctx.finish()
    idx, val = ctx.eta_rows[n]
    eta = np.zeros(n)
    eta[idx.numpy()] = val.numpy()
    bins = np.floor((lags + W) / BIN).astype(int)
    e_ref, e0_ref = binding_posterior(llr, np.log(mass[bins] / BIN), pi, T_W, n)
    assert np.allclose(eta, e_ref, atol=1e-5)
    assert abs(float(ctx.eta_null[n]) - e0_ref) < 1e-5


def test_bias_only_between_modalities_and_masked_future():
    ctx = CPAContext(T_W=8.0, p_min=1e-3, null_slot=False, record=False)
    mod = torch.tensor([TEXT, VISUAL, VISUAL, AUDIO, AUDIO])
    ctx.begin(mod, torch.tensor([0.0, 0.5, 1.0, 1.2, 1.4]), torch.tensor([-1, 0, 1, -1, -1]))
    lp = torch.log(torch.full((5, NBIN), 1.0 / NBIN) / BIN)
    lp[:, ZERO_BIN + 1] = 3.0
    q, k = torch.zeros(1, 5, 2), torch.zeros(1, 5, 2)
    v = torch.randn(1, 5, 2)
    out = cpa_heads(q, k, v, torch.zeros(1, 2), torch.zeros(1, 2), ctx, lp, torch.zeros(5), 1.0)
    base = math.log(1.0 / NBIN / BIN)
    w = torch.softmax(torch.tensor([0.0, base, 3.0, 0.0, 0.0]), 0)
    assert torch.allclose(out[0, 4], (w[:, None] * v[0]).sum(0), atol=1e-5)
    assert torch.allclose(out[0, 0], v[0, 0], atol=1e-6)
    w1 = torch.softmax(torch.tensor([0.0, 0.0]), 0)
    assert torch.allclose(out[0, 1], (w1[:, None] * v[0, :2]).sum(0), atol=1e-5)


def test_null_slot_masked_for_text_and_none_form():
    table = synthetic_table()
    pr = CouplingPrior(table, 8, "type_conditioned")
    mass = torch.softmax(torch.randn(3, NBIN), -1)
    pibar = torch.tensor([0.2, 0.3, 0.4])
    nb = pr.null_base(mass, pibar, torch.tensor([TEXT, AUDIO, VISUAL]))
    assert nb[0] == -math.inf
    s_a = 0.3 + 0.7 * mass[1, :ZERO_BIN].sum()
    assert torch.isclose(nb[1], torch.log(s_a) - math.log(0.7 * 8.0))
    s_v = 0.4 + 0.6 * mass[2, ZERO_BIN:].sum()
    assert torch.isclose(nb[2], torch.log(s_v) - math.log(0.6 * 8.0))
    for form in ("type_agnostic", "sym_learned", "gauss0", "none"):
        p = CouplingPrior(table, 8, form)
        m, pb, _, _ = p.token_prior(torch.randn(4, 8), torch.tensor([AUDIO, AUDIO, VISUAL, VISUAL]), torch.tensor([-1, -1, 0, 0]))
        assert torch.allclose(m.sum(-1), torch.ones(4), atol=1e-5)
        assert torch.allclose(m[0], m[1]) and torch.allclose(m[2], m[3])
    sym = CouplingPrior(table, 8, "sym_learned")._agnostic_mass(1)
    assert torch.allclose(sym, sym.flip(0))


def test_prior_loss_zero_at_khat_init():
    pr = CouplingPrior(synthetic_table(), 8, "type_conditioned", init="khat")
    assert pr.loss().item() < 1e-5
    pr2 = CouplingPrior(synthetic_table(), 8, "type_conditioned", init="random")
    assert pr2.loss().item() > 0.1


def stub_model(cpa=True, null=True):
    torch.manual_seed(0)
    bb = StubBackbone(d_model=32, n_layers=3, n_heads=4)
    cfg = dict(cpa=dict(enabled=cpa, n_layers=2, n_heads=2, null_slot=null, T_W=8.0))
    m = CoSAR(bb, synthetic_table(), cfg)
    with torch.no_grad():
        for p in m.null_k:
            p.normal_()
    return m.eval()


def make_chunks(t0=0.0, n=6):
    media = SyntheticMedia(2.0, (8, 8), {"v": [1.0, 2.2]})
    fr, ft = media.frames("v", t0, t0 + n * 0.5)
    au = media.audio("v", t0, t0 + n * 0.5)
    au[int(1.3 * 16000):int(1.4 * 16000)] += 0.5
    from cosar.data.stream import chunk_stream
    return chunk_stream(fr, ft, au, t0, t0 + n * 0.5)


class _Item:
    question, options, tau_q, t_start, answer = "Which?", ["x", "y", "z"], 3.0, 0.0, "A"


def test_incremental_equals_full_pass():
    for cpa in (True, False):
        m = stub_model(cpa)
        chunks = make_chunks()
        sess = Session(m, record=True)
        sess.start(0.0)
        for ch in chunks:
            sess.append_chunk(ch)
        sess.ask(_Item.question, _Item.options, _Item.tau_q)
        lp_inc = sess.readout(3)["logp"]
        seq, _, _ = training_sequence(m.bb, chunks, _Item, chunks[-1].t1 + 1e-3, "")
        m.new_sequence(False)
        with torch.no_grad():
            h, _, _, _ = m.forward_segment(seq, None)
        lg = m.bb.logits(h[-1:])[0][m.bb.option_ids(3)]
        assert torch.allclose(lp_inc, torch.log_softmax(lg.float(), -1), atol=1e-4)


def test_readout_is_removed_from_cache():
    m = stub_model()
    sess = Session(m)
    sess.start(0.0)
    for ch in make_chunks():
        sess.append_chunk(ch)
    n = len(sess)
    sess.readout(3)
    assert len(sess) == n and m.bb.cache_len(sess.cache) == n


def test_eta_rows_normalised():
    m = stub_model()
    sess = Session(m, record=True)
    sess.start(0.0)
    for ch in make_chunks():
        sess.append_chunk(ch)
    ctx = m.ctx
    for i, (idx, val) in ctx.eta_rows.items():
        tot = float(val.sum()) + float(ctx.eta_null[i])
        assert tot <= 1.0 + 1e-4
        assert int(ctx.modality[i]) != TEXT
        assert all(int(ctx.modality[j]) != int(ctx.modality[i]) for j in idx.tolist())
