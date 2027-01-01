"""Mechanistic simulator for an enzyme-catalyzed reaction.

IMPORTANT: this generates *synthetic* data from a plausible mechanistic
model (temperature/pH optima, Michaelis-Menten saturation, substrate
inhibition, enzyme loading, reaction time, cosolvent effect) plus noise.
It exists so the ML/optimization pipeline can be developed and validated
before real lab data is available. Replace ``simulate_yield`` with measured
yields from your own experiments and the rest of the pipeline is unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "temperature_c",      # 25-60
    "ph",                 # 5.0-9.0
    "substrate_mm",       # 1-100 mM
    "enzyme_loading_pct", # 0.1-5 % w/w
    "reaction_time_h",    # 0.5-24 h
    "cosolvent_pct",      # 0-30 %
]
BOUNDS = np.array([
    [25, 60], [5.0, 9.0], [1, 100], [0.1, 5], [0.5, 24], [0, 30]
], dtype=float)


def simulate_yield(X: np.ndarray, rng: np.random.Generator | None = None,
                   noise: float = 1.5) -> np.ndarray:
    """True (hidden) yield % for conditions X, shape (n, 6)."""
    X = np.atleast_2d(X)
    temp, ph, substrate, enzyme, time_h, cosolvent = X.T
    # Bell-shaped temperature and pH optima; optimum shifts slightly with pH.
    temp_opt = 42 + 1.5 * (ph - 7.2)
    f_temp = np.exp(-((temp - temp_opt) ** 2) / (2 * 8.5 ** 2))
    f_ph = np.exp(-((ph - 7.2) ** 2) / (2 * 1.05 ** 2))
    # Michaelis-Menten saturation with substrate inhibition at high loading.
    f_sub = substrate / (12 + substrate + substrate ** 2 / 220) / 0.68
    # Enzyme loading and time: saturating returns.
    f_enz = 1 - np.exp(-enzyme / 1.2)
    f_time = 1 - np.exp(-time_h / 6.0)
    # Cosolvent helps solubility up to ~10%, then denatures.
    f_cos = np.exp(-((cosolvent - 10) ** 2) / (2 * 11.0 ** 2))
    yield_pct = 98 * (0.25 + 0.75 * f_temp) * (0.25 + 0.75 * f_ph) * \
        (0.45 + 0.55 * np.minimum(f_sub, 1)) * (0.35 + 0.65 * f_enz) * \
        (0.4 + 0.6 * f_time) * (0.65 + 0.35 * f_cos)
    if rng is not None and noise > 0:
        yield_pct = yield_pct + rng.normal(0, noise, size=len(yield_pct))
    return np.clip(yield_pct, 0, 100)


def make_dataset(n: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], size=(n, len(FEATURES)))
    # Log-scale sampling for substrate/enzyme/time is more lab-realistic.
    for j in (2, 3, 4):
        X[:, j] = np.exp(rng.uniform(np.log(BOUNDS[j, 0]), np.log(BOUNDS[j, 1]), n))
    y = simulate_yield(X, rng)
    df = pd.DataFrame(X, columns=FEATURES)
    df["yield_pct"] = np.round(y, 2)
    return df.round(3)
