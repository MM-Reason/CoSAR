"""Asymmetric Laplace lag kernels (Eq. almix) and their discretisation into the 64-bin kernel bank (Eq. kernel).
The kernel and its normaliser on [-W, W] are the ones of coupling_estimation/coupling_lib.py, so densities computed here
match the EM fit and bench/engine.py."""
import numpy as np

W = 8.0
NBIN = 64
BIN = 2 * W / NBIN
EDGES = np.linspace(-W, W, NBIN + 1)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
ZERO_BIN = NBIN // 2


def _norm(mu, bm, bp, w=W):
    return bm * (1 - np.exp(-(mu + w) / bm)) + bp * (1 - np.exp(-(w - mu) / bp))


def al_density(x, mu, bm, bp, w=W):
    """(..., M) densities of the M kernels at x, each normalised on [-w, w]."""
    x = np.asarray(x, float)[..., None]
    g = np.where(x < mu, (x - mu) / bm, -(x - mu) / bp)
    inside = (x >= -w) & (x <= w)
    return np.where(inside, np.exp(g) / _norm(mu, bm, bp, w), 0.0)


def al_cdf(x, mu, bm, bp, w=W):
    """(..., M) distribution functions of the kernels on [-w, w], in closed form."""
    x = np.clip(np.asarray(x, float), -w, w)[..., None]
    left = bm * (np.exp((np.minimum(x, mu) - mu) / bm) - np.exp((-w - mu) / bm))
    right = np.where(x > mu, bp * (1 - np.exp(-(x - mu) / bp)), 0.0)
    return (left + right) / _norm(mu, bm, bp, w)


def al_bin_mass(mu, bm, bp, edges=EDGES):
    """(M, nbin) probability mass of every kernel in every bin; rows sum to one when edges span [-W, W]."""
    c = al_cdf(edges, np.asarray(mu), np.asarray(bm), np.asarray(bp))
    return np.diff(c, axis=0).T


def kernel_logits(mass, eps=1e-8):
    m = np.maximum(mass, eps)
    return np.log(m / m.sum(-1, keepdims=True))


def project_weights(target, psi, iters=500, w0=None):
    """Mixture weights a >= 0, sum 1, minimising KL(target || a @ psi) over fixed components psi (M, nbin), by EM."""
    target = np.asarray(target, float)
    target = target / target.sum()
    a = np.full(psi.shape[0], 1.0 / psi.shape[0]) if w0 is None else np.asarray(w0, float)
    for _ in range(iters):
        mix = a @ psi + 1e-300
        a = a * (psi @ (target / mix))
        a /= a.sum()
    return a
