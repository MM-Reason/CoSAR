"""Arrival law of the matching evidence (Eq. hazard) and the optimal answer deadline (Theorem 2, Corollary 3).

For an anchor of type c with lag law p(Delta | c) and off-screen probability pi, the arrival offset is D = -Delta for a
sound anchor and D = Delta for a visual anchor. The lag density is piecewise constant on bins, so F_D is piecewise
linear and everything below (survival, hazard, the expected waiting time and the utility J) is exact."""
import numpy as np

from .kernels import EDGES

AUDIO, VISUAL = "audio", "visual"


def arrival_mass(lag_mass, anchor):
    """Bin masses of D from bin masses of Delta on a grid symmetric around zero."""
    lag_mass = np.asarray(lag_mass, float)
    return lag_mass[..., ::-1].copy() if anchor == AUDIO else lag_mass.copy()


class ArrivalLaw:
    """D with P(D in bin k) = (1 - pi) * mass[k] and P(D = inf) = pi (the source is never observed)."""

    def __init__(self, mass, pi, edges=EDGES):
        self.edges = np.asarray(edges, float)
        m = np.asarray(mass, float)
        self.mass = m / m.sum() if m.sum() > 0 else m
        self.pi = float(pi)
        self.width = np.diff(self.edges)
        self.dens = self.mass / self.width
        self.F_edges = np.concatenate([[0.0], np.cumsum(self.mass)])
        trap = 0.5 * (self.F_edges[:-1] + self.F_edges[1:]) * self.width
        self.G_edges = np.concatenate([[0.0], np.cumsum(trap)])

    def F(self, d):
        return np.interp(d, self.edges, self.F_edges, left=0.0, right=1.0)

    def f(self, d):
        d = np.asarray(d, float)
        k = np.searchsorted(self.edges, d, side="right") - 1
        inside = (k >= 0) & (k < len(self.dens))
        return np.where(inside, self.dens[np.clip(k, 0, len(self.dens) - 1)], 0.0)

    def S(self, d):
        return self.pi + (1 - self.pi) * (1 - self.F(d))

    def h(self, d):
        s = self.S(d)
        num = (1 - self.pi) * self.f(d)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(s > 1e-12, num / np.maximum(s, 1e-300), np.where(num > 0, np.inf, 0.0))

    def offscreen_posterior(self, d):
        """P(source not observable | no arrival up to offset d) = pi / S(d) (Corollary 3 ii)."""
        s = self.S(d)
        return np.where(s > 1e-12, self.pi / np.maximum(s, 1e-300), 1.0)

    def int_F(self, d):
        """integral of F from edges[0] to d."""
        d = np.asarray(d, float)
        e0, e1 = self.edges[0], self.edges[-1]
        x = np.clip(d, e0, e1)
        k = np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(self.width) - 1)
        u = x - self.edges[k]
        part = self.F_edges[k] * u + 0.5 * self.dens[k] * u ** 2
        return self.G_edges[k] + part + np.maximum(d - e1, 0.0)

    def int_S(self, d0, d1):
        """integral of S over [d0, d1]."""
        return (d1 - d0) - (1 - self.pi) * (self.int_F(d1) - self.int_F(d0))

    def utility(self, T, s_hat, tau_q, a0, a1, lam):
        """J(T) of the deadline policy answering at min(max(tau_arr, tau_q), T), for T >= tau_q (proof of Thm. 2)."""
        T = np.asarray(T, float)
        return a0 + (a1 - a0) * (1 - self.pi) * self.F(T - s_hat) - lam * self.int_S(tau_q - s_hat, T - s_hat)

    def utility_slope(self, T, s_hat, a0, a1, lam):
        """J'(T) = S (theta-free form of Eq. jprime): S(T - s) [(a1 - a0) h(T - s) - lam]."""
        d = np.asarray(T, float) - s_hat
        return (a1 - a0) * (1 - self.pi) * self.f(d) - lam * self.S(d)


def theta_of(lam, a1, a0):
    return np.inf if a1 <= a0 else lam / (a1 - a0)


def deadline_argmax(law, s_hat, t_now, theta, step=0.5, horizon=30.0):
    """Optimal deadline on the clock grid t_now, t_now + step, ... given no arrival before t_now. J is proportional to
    (1 - pi) F - theta * int S after dividing by (a1 - a0), so only theta matters. Returns inf if waiting is never worth
    stopping within the horizon (J still increasing at the end). theta = inf (a1 <= a0: the evidence does not help)
    answers at t_now."""
    if not np.isfinite(theta):
        return float(t_now)
    T = t_now + step * np.arange(int(round(horizon / step)) + 1)
    J = (1 - law.pi) * law.F(T - s_hat) - theta * law.int_S(t_now - s_hat, T - s_hat)
    k = int(np.argmax(J))
    if k == len(T) - 1 and law.utility_slope(T[-1], s_hat, 0.0, 1.0, theta) > 0:
        return np.inf
    return float(T[k])


def deadline_crossing(law, s_hat, t_now, theta, step=0.5, horizon=30.0):
    """Hazard-threshold rule of Theorem 2 (ii): the first clock time >= t_now at which the hazard is at most theta."""
    if not np.isfinite(theta):
        return float(t_now)
    T = t_now + step * np.arange(int(round(horizon / step)) + 1)
    below = np.nonzero(law.h(T - s_hat) <= theta)[0]
    return float(T[below[0]]) if len(below) else np.inf
