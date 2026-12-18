"""The estimate K_hat as one table: a shared bank of M lag kernels over 64 bins, per-type mixture weights and
off-screen probabilities for sound types (first n_sound rows) and action types (next n_action rows).

Sound types come from the sound-anchor fit (EPIC-Sounds classes); action types from the visual-anchor fit (EPIC verb
classes), whose own kernels are projected onto the shared bank by KL minimisation."""
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .kernels import BIN, EDGES, NBIN, al_bin_mass, al_density, project_weights


@dataclass
class CouplingTable:
    sound_classes: list
    action_classes: list
    mu: np.ndarray
    bm: np.ndarray
    bp: np.ndarray
    psi: np.ndarray
    alpha: np.ndarray
    pi: np.ndarray
    q_ratio: np.ndarray = None
    meta: dict = field(default_factory=dict)

    @property
    def n_sound(self):
        return len(self.sound_classes)

    @property
    def n_action(self):
        return len(self.action_classes)

    @property
    def n_types(self):
        return self.n_sound + self.n_action

    @property
    def M(self):
        return len(self.mu)

    def sound_id(self, name):
        return self.sound_classes.index(name)

    def action_id(self, name):
        return self.n_sound + self.action_classes.index(name)

    def lag_mass(self, t):
        """Bin masses of p(Delta | type t) on the 64 bins of [-8, 8]."""
        return self.alpha[t] @ self.psi

    def lag_density_bins(self, t):
        return self.lag_mass(t) / BIN

    def sound_density(self, c, x):
        """Continuous fitted density of a sound type (as bench/engine.py Engine.pdens)."""
        return al_density(x, self.mu, self.bm, self.bp) @ self.alpha[c]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, bm=self.bm, bp=self.bp, psi=self.psi, alpha=self.alpha, pi=self.pi,
                 q_ratio=self.q_ratio if self.q_ratio is not None else np.zeros((0, 0)))
        json.dump(dict(sound_classes=self.sound_classes, action_classes=self.action_classes, meta=self.meta),
                  open(path.with_suffix(".json"), "w"), indent=1)

    @classmethod
    def load(cls, path):
        path = Path(path)
        z = np.load(path if path.suffix == ".npz" else path.with_suffix(".npz"))
        j = json.load(open(path.with_suffix(".json")))
        q = z["q_ratio"] if z["q_ratio"].size else None
        return cls(j["sound_classes"], j["action_classes"], z["mu"], z["bm"], z["bp"], z["psi"], z["alpha"], z["pi"], q,
                   j.get("meta", {}))


def pilot_lib():
    import sys
    from ..paths import COUPLING_PILOT
    if str(COUPLING_PILOT) not in sys.path:
        sys.path.insert(0, str(COUPLING_PILOT))
    import coupling_lib
    return coupling_lib


def from_pilot_fits(fit_sound, fit_visual, raw, part="train"):
    """Build the table from the EM fits of coupling_estimation (fit_sound.pkl or fit_sound_heldout.pkl, fit_visual.pkl).
    Class order and the verb prior q0 follow coupling_lib.load and bench/engine.py."""
    S = pickle.load(open(fit_sound, "rb"))[part]
    V = pickle.load(open(fit_visual, "rb"))[part]
    a, _, _, sound_classes, verbs = pilot_lib().load(Path(raw))
    psi = al_bin_mass(S["mu"], S["bm"], S["bp"])
    vis_mass = al_bin_mass(V["mu"], V["bm"], V["bp"])
    vis_alpha = V["alpha"] / V["alpha"].sum(1, keepdims=True)
    proj = np.stack([project_weights(vis_alpha[v] @ vis_mass, psi) for v in range(len(vis_alpha))])
    alpha_s = S["alpha"] / S["alpha"].sum(1, keepdims=True)
    if len(alpha_s) != len(sound_classes) or len(proj) != len(verbs):
        raise ValueError("class lists of the fits and of the annotations disagree")
    q0 = np.bincount(a.vid_, minlength=len(verbs)) + 1.0
    q_ratio = S["q"] / (q0 / q0.sum())[None, :]
    kl = [float(np.sum(t * np.log((t + 1e-12) / (proj[v] @ psi + 1e-12)))) for v, t in enumerate(vis_alpha @ vis_mass)]
    return CouplingTable(sound_classes, verbs, S["mu"].copy(), S["bm"].copy(), S["bp"].copy(), psi,
                         np.concatenate([alpha_s, proj]), np.concatenate([S["pi"], V["pi"]]), q_ratio,
                         dict(fit_sound=str(fit_sound), fit_visual=str(fit_visual), nbin=NBIN, edges=EDGES.tolist(),
                              visual_projection_kl_max=max(kl), visual_projection_kl_median=float(np.median(kl))))


def synthetic_table(n_sound=4, n_action=3, M=3, seed=0):
    """Small random table for CPU tests and the stub smoke run."""
    rng = np.random.default_rng(seed)
    mu = np.sort(rng.uniform(-2, 3, M))
    bm, bp = rng.uniform(0.2, 1.0, M), rng.uniform(0.3, 1.5, M)
    psi = al_bin_mass(mu, bm, bp)
    alpha = rng.dirichlet(np.ones(M), n_sound + n_action)
    pi = rng.uniform(0.1, 0.5, n_sound + n_action)
    return CouplingTable([f"s{i}" for i in range(n_sound)], [f"v{i}" for i in range(n_action)], mu, bm, bp, psi, alpha, pi,
                         rng.uniform(0.5, 5, (n_sound, n_action)), dict(synthetic=True))
