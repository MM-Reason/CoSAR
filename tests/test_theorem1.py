"""Theorem 1 (Bayes binding posterior) and its corollaries on data simulated from the binding model."""
import numpy as np

from cosar.coupling.kernels import al_density
from cosar.coupling.posterior import BindingWorld, al_sampler, binding_posterior, causal_binding_posterior

W = 8.0


def world(pi=0.3, mu=0.4, bm=0.2, bp=0.8, sep=1.5, seed=0):
    sample, logpdf = al_sampler(mu, bm, bp, W)
    return BindingWorld(sample, logpdf, pi, W=W, d=4, sep=sep, seed=seed), logpdf


def simulate_windowed(n_draws=20000, n=4, **kw):
    w, logpdf = world(**kw)
    eta, eta0, src = [], [], []
    for _ in range(n_draws):
        lags, llr, s = w.windowed(n)
        e, e0 = binding_posterior(llr, logpdf(lags), w.pi, 2 * W, n)
        eta.append(e)
        eta0.append(e0)
        src.append(s)
    return np.array(eta), np.array(eta0), np.array(src), w


def test_posterior_algebra():
    rng = np.random.default_rng(0)
    llr, lp = rng.normal(size=5), np.log(rng.uniform(0.01, 0.5, 5))
    pi, T_W, n = 0.2, 16.0, 5
    eta, e0 = binding_posterior(llr, lp, pi, T_W, n)
    num = np.exp(llr + lp) * (1 - pi) * T_W / n
    assert np.allclose(eta, num / (pi + num.sum()))
    assert np.isclose(e0, pi / (pi + num.sum()))
    assert np.isclose(eta.sum() + e0, 1.0)


def test_null_mass_matches_offscreen_rate():
    eta, eta0, src, w = simulate_windowed()
    assert abs(eta0.mean() - w.pi) < 0.01
    assert abs(eta0.mean() - (src < 0).mean()) < 0.015


def test_reliability():
    """Among draws with posterior about p for candidate j, j is the source a fraction p of the time."""
    eta, eta0, src, _ = simulate_windowed()
    p = eta.ravel()
    hit = (src[:, None] == np.arange(eta.shape[1])[None]).ravel()
    bins = np.digitize(p, np.linspace(0, 1, 11)[1:-1])
    for b in range(10):
        sel = bins == b
        if sel.sum() > 500:
            assert abs(p[sel].mean() - hit[sel].mean()) < 0.03


def test_bayes_beats_nearest_and_feature_only():
    eta, eta0, src, w = simulate_windowed(n_draws=8000, seed=1)
    w2, logpdf = world(seed=1)
    nearest, feat, bayes = [], [], []
    for _ in range(8000):
        lags, llr, s = w2.windowed(4)
        if s < 0:
            continue
        e, _ = binding_posterior(llr, logpdf(lags), w2.pi, 2 * W, 4)
        bayes.append(int(np.argmax(e)) == s)
        nearest.append(int(np.argmin(np.abs(lags))) == s)
        feat.append(int(np.argmax(llr)) == s)
    assert np.mean(bayes) > np.mean(nearest) + 0.02
    assert np.mean(bayes) > np.mean(feat) + 0.02


def test_causal_posterior_calibrated():
    w, logpdf = world(pi=0.25, seed=2)
    mu, bm, bp = 0.4, 0.2, 0.8
    from cosar.coupling.kernels import al_cdf
    p_later = float(al_cdf(np.array(0.0), np.array([mu]), np.array([bm]), np.array([bp]), W)[..., 0])
    surv0 = w.pi + (1 - w.pi) * p_later
    rate = 0.5
    e0s, empty = [], []
    for _ in range(20000):
        lags, llr, s = w.causal(rate)
        if len(lags) == 0:
            e0 = 1.0
        else:
            _, e0 = causal_binding_posterior(llr, logpdf(lags), w.pi, surv0, rate)
        e0s.append(e0)
        empty.append(s < 0)
    assert abs(np.mean(e0s) - np.mean(empty)) < 0.015


def test_corollary1_bound():
    """Perturbing every logit by at most eps moves the posterior by at most 4 eps in L1."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        z = rng.normal(size=6)
        eps = rng.uniform(0, 0.3)
        zh = z + rng.uniform(-eps, eps, 6)
        p, ph = np.exp(z - z.max()), np.exp(zh - zh.max())
        p, ph = p / p.sum(), ph / ph.sum()
        assert np.abs(p - ph).sum() <= 2 * (1 - np.exp(-2 * eps)) + 1e-12 <= 4 * eps + 1e-12


def test_corollary2_symmetric_prior():
    """A zero-centred symmetric prior ranks by |Delta|: it matches Bayes for a symmetric unimodal lag law and loses
    accuracy for an asymmetric one."""
    def acc(mu, bm, bp, seed):
        sample, logpdf = al_sampler(mu, bm, bp, W)
        w = BindingWorld(sample, logpdf, 0.0, W=W, d=4, sep=0.0, seed=seed)
        b, s_ = [], []
        for _ in range(6000):
            lags, llr, s = w.windowed(3)
            b.append(int(np.argmax(logpdf(lags))) == s)
            s_.append(int(np.argmin(np.abs(lags))) == s)
        return np.mean(b), np.mean(s_)
    b_sym, s_sym = acc(0.0, 0.5, 0.5, 4)
    b_asym, s_asym = acc(1.0, 0.2, 1.0, 5)
    assert abs(b_sym - s_sym) < 0.02
    assert b_asym > s_asym + 0.05
