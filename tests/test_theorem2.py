"""Theorem 2 (optimal answer time) and Corollary 3 on arrival laws built from asymmetric Laplace kernels."""
import numpy as np

from cosar.coupling.hazard import AUDIO, VISUAL, ArrivalLaw, arrival_mass, deadline_argmax, deadline_crossing, theta_of
from cosar.coupling.kernels import al_bin_mass


def law(pi=0.3, mu=0.5, bm=0.2, bp=1.0, anchor=VISUAL):
    return ArrivalLaw(arrival_mass(al_bin_mass(np.array([mu]), np.array([bm]), np.array([bp]))[0], anchor), pi)


def test_survival_and_hazard_identities():
    L = law()
    d = np.linspace(-7.9, 7.9, 400)
    assert np.all(np.diff(L.S(d)) <= 1e-12)
    assert np.allclose(L.S(-8.0), 1.0) and np.isclose(L.S(8.0), L.pi)
    h = L.h(d)
    assert np.allclose(h * L.S(d), (1 - L.pi) * L.f(d))
    assert np.allclose(L.offscreen_posterior(d), L.pi / L.S(d))


def test_audio_anchor_reverses_lags():
    m = al_bin_mass(np.array([1.0]), np.array([0.3]), np.array([0.6]))[0]
    a, v = arrival_mass(m, AUDIO), arrival_mass(m, VISUAL)
    assert np.allclose(a, v[::-1])


def test_utility_slope_matches_finite_difference():
    L = law()
    s, tq, a0, a1, lam = 0.0, 0.0, 0.3, 0.9, 0.05
    T = np.linspace(0.3, 7.5, 50)
    eps = 1e-4
    fd = (L.utility(T + eps, s, tq, a0, a1, lam) - L.utility(T - eps, s, tq, a0, a1, lam)) / (2 * eps)
    an = L.utility_slope(T, s, a0, a1, lam)
    edges = L.edges
    away = np.min(np.abs(T[:, None] - edges[None]), 1) > 1e-3
    assert np.allclose(fd[away], an[away], atol=1e-5)


def test_crossing_equals_argmax_for_decreasing_hazard():
    """For a law whose density decreases after the anchor (decreasing hazard), the first hazard crossing is the
    maximiser of J on the clock grid."""
    L = law(pi=0.3, mu=0.0, bm=0.05, bp=1.5)
    for theta in (0.05, 0.1, 0.2, 0.4, 0.8):
        a = deadline_argmax(L, 0.0, 0.0, theta, step=0.5, horizon=12)
        c = deadline_crossing(L, 0.0, 0.0, theta, step=0.5, horizon=12)
        assert abs(a - c) <= 0.5 + 1e-9


def test_finite_deadline_with_offscreen_mass():
    L = law(pi=0.3)
    for theta in (0.01, 0.05, 0.2):
        assert np.isfinite(deadline_argmax(L, 0.0, 0.0, theta, horizon=30))


def test_infinite_deadline_without_offscreen_mass():
    """pi = 0 and a hazard above theta beyond the horizon: waiting stays worth it."""
    L = law(pi=0.0, mu=6.0, bm=3.0, bp=0.1)
    assert deadline_argmax(L, 0.0, 0.0, 1e-3, horizon=4.0) == np.inf


def test_no_value_of_evidence_answers_now():
    L = law()
    assert theta_of(0.05, 0.4, 0.5) == np.inf
    assert deadline_argmax(L, 0.0, 2.0, np.inf) == 2.0
    assert deadline_crossing(L, 0.0, 2.0, np.inf) == 2.0


def test_fixed_delay_regret_nonnegative():
    """Corollary 3 (i): no fixed delay on the grid beats the optimal deadline of the law."""
    L = law(pi=0.2)
    s, tq, a0, a1, lam = 0.0, 0.0, 0.3, 0.9, 0.05
    T_star = deadline_argmax(L, s, tq, theta_of(lam, a1, a0), step=0.5, horizon=20)
    J_star = L.utility(T_star, s, tq, a0, a1, lam)
    for d in np.arange(0, 20.5, 0.5):
        assert L.utility(tq + d, s, tq, a0, a1, lam) <= J_star + 1e-9


def test_offscreen_posterior_monotone():
    """Corollary 3 (ii): without arrival, the posterior that the source is unobservable rises to one at pi > 0."""
    L = law(pi=0.2)
    d = np.linspace(-8, 8, 200)
    p = L.offscreen_posterior(d)
    assert np.all(np.diff(p) >= -1e-12) and np.isclose(p[-1], 1.0) and np.isclose(p[0], 0.2)


def test_monte_carlo_utility():
    """J(T) equals the simulated expected reward of answering at min(arrival, T)."""
    L = law(pi=0.25)
    rng = np.random.default_rng(0)
    a0, a1, lam, T = 0.3, 0.9, 0.05, 2.0
    k = rng.choice(len(L.mass), size=200000, p=L.mass)
    D = L.edges[k] + rng.uniform(0, 1, len(k)) * L.width[k]
    D[rng.random(len(k)) < L.pi] = np.inf
    stop = np.minimum(np.maximum(D, 0.0), T)
    reward = np.where(D <= T, a1, a0) - lam * stop
    assert abs(reward.mean() - L.utility(T, 0.0, 0.0, a0, a1, lam)) < 0.005
