"""Tests for the Python replacement of the former Stata lagged regressions."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.datasets import grunfeld

from src.causal_dialogue import KEYS, PROBABILITIES, VARIABLES, split_panels, validate_and_transform
from src.esm_validation import CACHE, MOODS
from src.lagged_panel import add_lags, clustered_ols, lagged_regressions

ROOT = Path(__file__).resolve().parents[1]

# Output of Stata `regress invest mvalue kstock, vce(cluster company)` on the
# Grunfeld investment panel (10 firms, 200 firm-years), as recorded in the
# statsmodels test suite (results_grunfeld_ols_robust_cluster.py).
# Columns: b, se, t, p, ci_low, ci_high. Rows: mvalue, kstock, _cons.
STATA_GRUNFELD = np.array([
    [.11556215606596, .01589433647768, 7.2706499090564, .00004710548549,
     .07960666895505, .15151764317688],
    [.23067848754982, .08496711097464, 2.7149150406994, .02380515903536,
     .03846952885627, .42288744624337],
    [-42.714369016733, 20.425202580078, -2.0912580352272, .06604843284516,
     -88.919387334862, 3.4906493013959],
])
STATA_GRUNFELD_DF_R = 9


def cr1_numpy(y, x, groups):
    """Independent CR1 sandwich written directly from Stata's formula."""
    n, k = x.shape
    g = len(np.unique(groups))
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    bread = np.linalg.inv(x.T @ x)
    scores = pd.DataFrame(x * (y - x @ beta)[:, None]).groupby(groups).sum().to_numpy()
    cov = bread @ scores.T @ scores @ bread * g / (g - 1) * (n - 1) / (n - k)
    return beta, np.sqrt(np.diag(cov))


def simulated_panel(units=60, length=25, seed=0):
    """Known lag-1 effects: a -> b is 0.5, b -> a is 0, both self-lags 0.4."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(units):
        a = b = 0.0
        for t in range(length):
            a, b = 0.4 * a + rng.normal(), 0.4 * b + 0.5 * a + rng.normal()
            rows.append([unit, t, a, b])
    return pd.DataFrame(rows, columns=["unit", "t", "a", "b"])


class TestAgainstStata(unittest.TestCase):
    def test_matches_published_stata_cluster_output(self):
        data = grunfeld.load_pandas().data.iloc[:200]
        x = np.column_stack([data.value, data.capital, np.ones(len(data))])
        fit = clustered_ols(data.invest.to_numpy(), x, pd.factorize(data.firm)[0])
        ours = np.column_stack([fit.params, fit.bse, fit.tvalues, fit.pvalues, fit.conf_int()])
        np.testing.assert_allclose(ours, STATA_GRUNFELD, rtol=1e-6)
        self.assertEqual(fit.df_resid_inference, STATA_GRUNFELD_DF_R)

    def test_matches_independent_cr1_formula(self):
        data = add_lags(simulated_panel(), "unit", "t", ["a", "b"], 2).dropna()
        x = np.column_stack([data[["l1_a", "l2_a", "l1_b", "l2_b"]], np.ones(len(data))])
        groups = data.unit.to_numpy()
        fit = clustered_ols(data.b.to_numpy(), x, groups)
        beta, se = cr1_numpy(data.b.to_numpy(), x, groups)
        np.testing.assert_allclose(fit.params, beta, rtol=1e-10)
        np.testing.assert_allclose(fit.bse, se, rtol=1e-10)


class TestLags(unittest.TestCase):
    def test_lags_follow_stata_time_operator(self):
        df = pd.DataFrame({"u": [1, 1, 1, 2, 2], "t": [0, 1, 3, 0, 1],
                           "x": [10., 11., 13., 20., 21.]})
        out = add_lags(df.sample(frac=1, random_state=1), "u", "t", ["x"], 2)
        # t=3 has no t=2 row, so L1 is missing; L2 is t=1. Unit 2 never sees unit 1.
        np.testing.assert_array_equal(out.l1_x.to_numpy(), [np.nan, 10, np.nan, np.nan, 20])
        np.testing.assert_array_equal(out.l2_x.to_numpy(), [np.nan, np.nan, 11, np.nan, np.nan])

    def test_rejects_bad_panels(self):
        df = pd.DataFrame({"u": [1, 1], "t": [0, 0], "x": [1., 2.]})
        with self.assertRaisesRegex(ValueError, "uniquely"):
            add_lags(df, "u", "t", ["x"], 1)
        with self.assertRaisesRegex(ValueError, "positive"):
            add_lags(df, "u", "t", ["x"], 0)
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            add_lags(df, "u", "t", ["y"], 1)


class TestLaggedRegressions(unittest.TestCase):
    def test_recovers_known_effects(self):
        links = lagged_regressions(simulated_panel(), "unit", "t", ["a", "b"], 1).set_index(
            ["source", "target", "lag"])
        self.assertEqual(len(links), 4)
        self.assertAlmostEqual(links.loc[("a", "b", 1), "beta"], .5, delta=.08)
        self.assertLess(links.loc[("a", "b", 1), "q"], 1e-6)
        self.assertGreater(links.loc[("b", "a", 1), "q"], .05)
        for v in "ab":
            self.assertAlmostEqual(links.loc[(v, v, 1), "beta"], .4, delta=.08)
        self.assertTrue((links.ci_low < links.beta).all() and (links.beta < links.ci_high).all())

    def test_minimum_clusters_and_missing_values(self):
        panel = simulated_panel(units=10)
        with self.assertRaisesRegex(ValueError, "clusters"):
            lagged_regressions(panel, "unit", "t", ["a", "b"], 1)
        panel.loc[3, "a"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            lagged_regressions(panel, "unit", "t", ["a", "b"], 1, min_clusters=2)

    def test_reproduces_recorded_dialogue_holdout(self):
        meta = json.loads((ROOT / "results/causal/summary.json").read_text())
        df = validate_and_transform(pd.read_csv(ROOT / meta["source"], usecols=KEYS + PROBABILITIES))
        _, holdout = split_panels(df, meta["tau_max"], meta["seed"])
        ours = lagged_regressions(holdout, "dialog_id", "turn", VARIABLES, meta["tau_max"],
                                  min_time=2 * meta["tau_max"])
        recorded = pd.read_csv(ROOT / "results/causal/python_holdout.csv")
        merged = ours.merge(recorded, on=["source", "target", "lag"], validate="one_to_one")
        self.assertEqual(len(merged), 72)
        self.assertEqual(set(merged.observations_x), {1079})
        self.assertEqual(set(merged.clusters_x), {223})
        for a, b in [("beta", "python_beta"), ("se", "clustered_se"), ("ci_low", "low95"),
                     ("ci_high", "high95"), ("p_x", "p_y"), ("q_x", "q_y")]:
            np.testing.assert_allclose(merged[a], merged[b], rtol=1e-9, atol=1e-12)


@unittest.skipUnless((ROOT / CACHE).exists(), "run python -m src.esm_validation once to download")
class TestPublishedESM(unittest.TestCase):
    def test_recorded_esm_results(self):
        from src.esm_validation import load

        panel = load(ROOT / CACHE)
        links = lagged_regressions(panel, "day", "beep", list(MOODS.values()), 1)
        recorded = pd.read_csv(ROOT / "results/esm_validation/esm_lag1_links.csv")
        merged = links.merge(recorded, on=["source", "target", "lag"], validate="one_to_one")
        np.testing.assert_allclose(merged.beta_x, merged.beta_y, rtol=1e-8)
        np.testing.assert_allclose(merged.se_x, merged.se_y, rtol=1e-8)
        self.assertEqual(links.observations.iloc[0], 876)
        inertia = links[links.source == links.target]
        self.assertTrue((inertia.beta > 0).all())


if __name__ == "__main__":
    unittest.main()
