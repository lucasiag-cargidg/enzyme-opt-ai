import unittest

import numpy as np

from enzyme_opt.data import BOUNDS, FEATURES, make_dataset, simulate_yield
from enzyme_opt.model import evaluate
from enzyme_opt.optimize import BayesianOptimizer, run_campaign


class DataTest(unittest.TestCase):
    def test_dataset_shape_and_range(self):
        df = make_dataset(100, seed=1)
        self.assertEqual(list(df.columns), FEATURES + ["yield_pct"])
        self.assertTrue(df["yield_pct"].between(0, 100).all())

    def test_optimum_beats_poor_conditions(self):
        good = np.array([[42, 7.2, 50, 3, 18, 10]])
        poor = np.array([[28, 5.5, 2, 0.2, 1, 28]])
        self.assertGreater(simulate_yield(good)[0], simulate_yield(poor)[0] + 40)


class ModelTest(unittest.TestCase):
    def test_models_learn_signal(self):
        scores = evaluate(make_dataset(400, seed=2))
        self.assertGreater(scores.iloc[0]["cv_r2_mean"], 0.6)


class OptimizeTest(unittest.TestCase):
    def test_suggestion_within_bounds(self):
        opt = BayesianOptimizer(seed=0)
        rng = np.random.default_rng(0)
        for _ in range(6):
            x = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1])
            opt.observe(x, float(simulate_yield(x, rng)[0]))
        suggestion = opt.suggest(n_candidates=2000)
        self.assertTrue((suggestion >= BOUNDS[:, 0]).all())
        self.assertTrue((suggestion <= BOUNDS[:, 1]).all())

    def test_bayesian_campaign_improves(self):
        run = run_campaign(n_init=8, n_iter=15, seed=3, strategy="bayesian")
        self.assertGreater(run["best_yield"], run["history"][7])


if __name__ == "__main__":
    unittest.main()
