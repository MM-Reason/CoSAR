"""Bayes binding posterior of Theorem 1 and a simulator of the binding model M (assumptions A1 to A3).

Two observation models are covered. In the windowed model of Theorem 1 the n candidates lie in a window of length T_W
around the sound and the empty source has prior pi. In the causal model used by the CPA heads, non-source candidates
form a Poisson process of rate rho, only candidates before the query are visible, and the empty outcome also covers
sources that have not appeared yet, so its prior mass is the survival S(0) = pi + (1 - pi) P(source later)."""
import numpy as np


def binding_posterior(log_lr, log_p, pi, T_W, n=None):
    """Eq. posterior/lambda: eta_j = exp(Lambda_j) / (pi + sum_k exp(Lambda_k)), eta_null = pi / (same)."""
    log_lr, log_p = np.asarray(log_lr, float), np.asarray(log_p, float)
    n = len(log_lr) if n is None else n
    lam = log_lr + log_p + np.log((1 - pi) * T_W / max(n, 1))
    z = np.concatenate([lam, [np.log(pi)]])
    w = np.exp(z - z.max())
    w /= w.sum()
    return w[:-1], w[-1]


def causal_binding_posterior(log_lr, log_p, pi, surv0, rate):
    """Visible candidate j: (1 - pi) p(Delta_j) LR_j / rate; empty outcome: surv0."""
    log_lr, log_p = np.asarray(log_lr, float), np.asarray(log_p, float)
    z = np.concatenate([log_lr + log_p + np.log((1 - pi) / rate), [np.log(surv0)]])
    w = np.exp(z - z.max())
    w /= w.sum()
    return w[:-1], w[-1]


class BindingWorld:
    """Generative model M for one sound type: lag density p (callable, support [-W, W], sampler), off-screen
    probability pi, features in d dimensions: q(.|c) = N(m_c, I), q0 = N(0, I), so log LR = m_c.phi - |m_c|^2 / 2."""

    def __init__(self, lag_sampler, lag_logpdf, pi, W=8.0, d=4, sep=1.0, seed=0):
        self.sample_lag, self.logp, self.pi, self.W = lag_sampler, lag_logpdf, pi, W
        self.rng = np.random.default_rng(seed)
        self.m = np.zeros(d)
        self.m[0] = sep

    def log_lr(self, phi):
        return phi @ self.m - 0.5 * self.m @ self.m

    def windowed(self, n):
        """Theorem 1 setting: n candidates in [s_a - W, s_a + W] (T_W = 2W), sound at 0. Returns lags, log LR, source."""
        rng = self.rng
        src = -1 if rng.random() < self.pi else int(rng.integers(n))
        t = rng.uniform(-self.W, self.W, n)
        phi = rng.normal(size=(n, len(self.m)))
        if src >= 0:
            t[src] = -self.sample_lag(rng)
            phi[src] += self.m
        return -t, self.log_lr(phi), src

    def causal(self, rate):
        """Causal setting: non-sources Poisson(rate) on [-W, 0]; only candidates with time <= 0 are observed."""
        rng = self.rng
        k = rng.poisson(rate * self.W)
        t = list(rng.uniform(-self.W, 0, k))
        phi = list(rng.normal(size=(k, len(self.m))))
        src = -1
        if rng.random() >= self.pi:
            ts = -self.sample_lag(rng)
            if ts <= 0:
                t.append(ts)
                phi.append(rng.normal(size=len(self.m)) + self.m)
                src = len(t) - 1
        t, phi = np.array(t), np.array(phi).reshape(len(t), len(self.m))
        return -t, self.log_lr(phi) if len(t) else np.zeros(0), src


def al_sampler(mu, bm, bp, W=8.0):
    """Sampler and log-density of one asymmetric Laplace kernel truncated to [-W, W] (rejection sampling)."""
    from .kernels import al_density

    def sample(rng):
        while True:
            x = mu - rng.exponential(bm) if rng.random() < bm / (bm + bp) else mu + rng.exponential(bp)
            if -W <= x <= W:
                return x

    def logpdf(x):
        return np.log(al_density(x, np.array([mu]), np.array([bm]), np.array([bp]), W)[..., 0] + 1e-300)

    return sample, logpdf
