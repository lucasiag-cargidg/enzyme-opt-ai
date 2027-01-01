"""Bayesian optimization: recommend the next experiment to run.

A Gaussian Process surrogate learns yield(conditions) from past experiments
and Expected Improvement balances exploiting known-good regions with
exploring uncertain ones. This is the standard approach for expensive
lab experiments where each run costs hours and reagents.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings('ignore', category=ConvergenceWarning)
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from .data import BOUNDS, FEATURES, simulate_yield


def _expected_improvement(mu, sigma, best, xi=0.01):
    sigma = np.maximum(sigma, 1e-9)
    improvement = mu - best - xi
    z = improvement / sigma
    return improvement * norm.cdf(z) + sigma * norm.pdf(z)


class BayesianOptimizer:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.X: list[np.ndarray] = []
        self.y: list[float] = []

    def observe(self, x: np.ndarray, y: float) -> None:
        self.X.append(np.asarray(x, dtype=float))
        self.y.append(float(y))

    def suggest(self, n_candidates: int = 20000) -> np.ndarray:
        X = np.array(self.X); y = np.array(self.y)
        scaler = StandardScaler().fit(BOUNDS.T)  # scale by parameter ranges
        kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(len(FEATURES)),
                                              nu=2.5) + WhiteKernel(0.1)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                      n_restarts_optimizer=2,
                                      random_state=int(self.rng.integers(1e6)))
        gp.fit(scaler.transform(X), y)
        candidates = self.rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1],
                                      size=(n_candidates, len(FEATURES)))
        mu, sigma = gp.predict(scaler.transform(candidates), return_std=True)
        ei = _expected_improvement(mu, sigma, best=y.max())
        return candidates[int(np.argmax(ei))]

    @property
    def best_yield(self) -> float:
        return max(self.y)

    @property
    def best_conditions(self) -> dict:
        return dict(zip(FEATURES, self.X[int(np.argmax(self.y))].round(3)))


def run_campaign(n_init: int = 8, n_iter: int = 25, seed: int = 0,
                 strategy: str = "bayesian") -> dict:
    """Simulate an optimization campaign against the hidden true function."""
    rng = np.random.default_rng(seed)
    opt = BayesianOptimizer(seed=seed)
    history = []
    for i in range(n_init + n_iter):
        if i < n_init or strategy == "random":
            x = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1])
        else:
            x = opt.suggest()
        y = float(simulate_yield(x, rng)[0])
        opt.observe(x, y)
        history.append(opt.best_yield)
    return {"history": history, "best_yield": opt.best_yield,
            "best_conditions": opt.best_conditions}


def compare_strategies(n_seeds: int = 10, n_init: int = 8, n_iter: int = 25) -> dict:
    """Bayesian optimization vs random search, averaged over seeds."""
    result = {}
    for strategy in ("bayesian", "random"):
        finals, curves = [], []
        for seed in range(n_seeds):
            run = run_campaign(n_init, n_iter, seed=seed, strategy=strategy)
            finals.append(run["best_yield"]); curves.append(run["history"])
        result[strategy] = {
            "final_best_mean": float(np.mean(finals)),
            "final_best_std": float(np.std(finals)),
            "mean_curve": np.mean(curves, axis=0).tolist(),
        }
    return result
