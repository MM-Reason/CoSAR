"""Coupling-prior module (Section 4.2): kernel bank psi_m over 64 lag bins, per-type mixture weights alpha_c and
off-screen logits zeta_c, type heads on the hidden state at the first CPA layer, and the per-token lag prior and
unobserved mass of Eq. (prior). Also the prior loss of Eq. (priorloss) and the prior forms of the CPA ablation."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..coupling.kernels import BIN, CENTERS, NBIN, ZERO_BIN

TEXT, VISUAL, AUDIO = 0, 1, 2
PRIOR_FORMS = ("type_conditioned", "type_agnostic", "sym_learned", "gauss0", "none")


def perturb_kernels(k, centers, shift=0.0, scale=1.0):
    """Kernels moved by `shift` seconds and dilated by `scale` around zero lag: k'(x) = k((x - shift) / scale) / scale,
    linearly interpolated on the bin grid and renormalised (robustness test of Corollary 1.1)."""
    u = (centers - shift) / scale
    pos = (u - centers[0]) / (centers[1] - centers[0])
    lo = pos.floor().long()
    w = (pos - lo.float()).clamp(0, 1)
    ok = (lo >= 0) & (lo + 1 < len(centers))
    lo_c, hi_c = lo.clamp(0, len(centers) - 1), (lo + 1).clamp(0, len(centers) - 1)
    out = (k[..., lo_c] * (1 - w) + k[..., hi_c] * w) * ok.float()
    return out.clamp_min(1e-12) / out.clamp_min(1e-12).sum(-1, keepdim=True)


class CouplingPrior(nn.Module):
    def __init__(self, table, d_model, form="type_conditioned", init="khat", T_W=8.0, seed=0):
        super().__init__()
        if form not in PRIOR_FORMS:
            raise ValueError(form)
        self.form, self.T_W = form, T_W
        self.n_sound, self.n_action, M = table.n_sound, table.n_action, table.M
        psi = torch.tensor(table.psi, dtype=torch.float32).clamp_min(1e-8)
        alpha = torch.tensor(table.alpha, dtype=torch.float32).clamp_min(1e-8)
        pi = torch.tensor(table.pi, dtype=torch.float32).clamp(1e-4, 1 - 1e-4)
        self.register_buffer("psi_hat", psi / psi.sum(-1, keepdim=True))
        self.register_buffer("alpha_hat", alpha / alpha.sum(-1, keepdim=True))
        self.register_buffer("pi_hat", pi)
        if init == "khat":
            omega, a_logit = self.psi_hat.log(), self.alpha_hat.log()
        else:
            g = torch.Generator().manual_seed(seed)
            omega, a_logit = 0.1 * torch.randn(M, NBIN, generator=g), torch.zeros_like(alpha)
        self.omega = nn.Parameter(omega.clone())
        self.alpha_logit = nn.Parameter(a_logit.clone())
        self.zeta = nn.Parameter(torch.logit(pi).clone())
        self.type_audio = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.n_sound))
        self.type_visual = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.n_action))
        freq_a = torch.ones(self.n_sound) / self.n_sound
        freq_v = torch.ones(self.n_action) / self.n_action
        glob_a = (freq_a[:, None] * self.alpha_hat[: self.n_sound]).sum(0)
        glob_v = (freq_v[:, None] * self.alpha_hat[self.n_sound:]).sum(0)
        self.global_alpha = nn.Parameter(torch.stack([glob_v, glob_a]).log())
        sym = 0.5 * (self.mix_mass(glob_a[None])[0] + self.mix_mass(glob_a[None])[0].flip(0))
        self.sym_logit = nn.Parameter(sym[ZERO_BIN:].clamp_min(1e-8).log().clone())
        self.log_sigma = nn.Parameter(torch.zeros(2))
        pbar = torch.stack([self.pi_hat[self.n_sound:].mean(), self.pi_hat[: self.n_sound].mean()])
        self.global_zeta = nn.Parameter(torch.logit(pbar))
        self.register_buffer("centers", torch.tensor(CENTERS, dtype=torch.float32))

    def kernels(self):
        k = torch.softmax(self.omega, -1)
        pert = getattr(self, "perturb", None)
        return perturb_kernels(k, self.centers, **pert) if pert else k

    def mix_mass(self, w):
        return w @ (self.kernels() if hasattr(self, "omega") else self.psi_hat)

    def type_logits(self, h, modality, frame):
        """Audio tokens: logits over sound types from their own state. Visual tokens: logits over action types from the
        mean state of their frame, broadcast back to the frame's tokens. Returns (logits_audio, logits_visual) as
        dense (L, C) tensors whose rows are only meaningful for the matching modality."""
        la = self.type_audio(h)
        hv = h
        vis = modality == VISUAL
        if vis.any():
            fid = frame.clone()
            fid[~vis] = -1
            uniq, inv = torch.unique(fid[vis], return_inverse=True)
            sums = torch.zeros(len(uniq), h.shape[-1], dtype=h.dtype, device=h.device).index_add_(0, inv, h[vis])
            cnt = torch.zeros(len(uniq), dtype=h.dtype, device=h.device).index_add_(0, inv, torch.ones_like(inv, dtype=h.dtype))
            hv = h.clone()
            hv[vis] = (sums / cnt[:, None])[inv]
        lv = self.type_visual(hv)
        return la, lv

    def token_prior(self, h, modality, frame):
        """Per-token lag mass over the 64 bins (L, 64), unobserved mass pibar (L,), and the type logits."""
        la, lv = self.type_logits(h.float(), modality, frame)
        L = h.shape[0]
        mass = torch.full((L, NBIN), 1.0 / NBIN, device=h.device)
        pibar = torch.full((L,), 0.5, device=h.device)
        for mod, logits, lo, hi, gi in ((AUDIO, la, 0, self.n_sound, 1), (VISUAL, lv, self.n_sound, self.n_sound + self.n_action, 0)):
            sel = modality == mod
            if not sel.any():
                continue
            p = torch.softmax(logits[sel], -1)
            if self.form == "type_conditioned":
                w = p @ torch.softmax(self.alpha_logit[lo:hi], -1)
                mass[sel] = w @ self.kernels()
                pibar[sel] = p @ torch.sigmoid(self.zeta[lo:hi])
            else:
                pibar[sel] = torch.sigmoid(self.global_zeta[gi]).expand(int(sel.sum()))
                mass[sel] = self._agnostic_mass(gi).expand(int(sel.sum()), NBIN)
        return mass, pibar, la, lv

    def _agnostic_mass(self, gi):
        if self.form == "type_agnostic":
            return torch.softmax(self.global_alpha[gi], -1) @ self.kernels()
        if self.form == "sym_learned":
            half = torch.softmax(self.sym_logit, -1)
            return 0.5 * torch.cat([half.flip(0), half])
        if self.form == "gauss0":
            sig = self.log_sigma[gi].exp() + 0.05
            m = torch.exp(-0.5 * (self.centers / sig) ** 2)
            return m / m.sum()
        return torch.full((NBIN,), 1.0 / NBIN, device=self.omega.device)

    def log_prior(self, mass):
        """log density over bins; the 'none' form gives a flat zero bias."""
        if self.form == "none":
            return torch.zeros_like(mass)
        return torch.log(mass.clamp_min(1e-12) / BIN)

    def null_base(self, mass, pibar, modality):
        """log S_i(0) - log((1 - pibar_i) T_W) of Eq. (null); the + log n_i term is added inside attention. S_i(0) is the
        mass of sources not observable at the query time: off-screen, or on the later side of the lag
        (Delta < 0 for an audio query, Delta > 0 for a visual query)."""
        later = torch.where(modality == AUDIO, mass[:, :ZERO_BIN].sum(-1), mass[:, ZERO_BIN:].sum(-1))
        surv0 = pibar + (1 - pibar) * later
        out = torch.log(surv0.clamp_min(1e-12)) - torch.log(((1 - pibar) * self.T_W).clamp_min(1e-12))
        if self.form == "none":
            out = torch.full_like(out, math.log(0.5) - math.log(0.5 * self.T_W))
        return torch.where(modality == TEXT, torch.full_like(out, -math.inf), out)

    def loss(self):
        """Eq. (priorloss): KL(psi_hat || psi) + sum_c KL(alpha_hat_c || alpha_c) + KL_B(pi_hat(c) || sigma(zeta_c))."""
        lk = F.kl_div(F.log_softmax(self.omega, -1), self.psi_hat, reduction="sum")
        la = F.kl_div(F.log_softmax(self.alpha_logit, -1), self.alpha_hat, reduction="sum")
        p, q = self.pi_hat, torch.sigmoid(self.zeta).clamp(1e-6, 1 - 1e-6)
        lb = (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).sum()
        return lk + la + lb

    def n_params(self):
        """Extra parameters of the prior itself: M x 64 + C (M + 1), as counted in Section 4.3."""
        return self.omega.numel() + self.alpha_logit.numel() + self.zeta.numel()


def arrival_from_token(mass, pibar, modality):
    """Arrival law (numpy) of the matching evidence of a token: D = -Delta for audio, D = Delta for visual."""
    from ..coupling.hazard import AUDIO as A, VISUAL as V, ArrivalLaw, arrival_mass
    m = np.asarray(mass, float)
    return ArrivalLaw(arrival_mass(m, A if modality == AUDIO else V), float(pibar))
