"""Tests for the early-warning and forecasting code on synthetic series with known answers."""
import unittest

import numpy as np
import pandas as pd

from src.early_warning import (ar1_surrogates, early_warning, gaussian_detrend, lag1_pairs,
                               mean_shift, rolling_origin, shift_pvalue)


def diary(phi_start, phi_end, days=120, beeps=8, seed=0):
    """Mood-diary-shaped data whose within-day AR(1) moves from phi_start to phi_end."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        phi = phi_start + (phi_end - phi_start) * d / (days - 1)
        x = rng.normal()
        for b in range(1, beeps + 1):
            if rng.random() < 0.15:  # missed prompt
                x = rng.normal()
                continue
            rows.append([d, b, x])
            x = phi * x + np.sqrt(1 - phi ** 2) * rng.normal()
    return pd.DataFrame(rows, columns=["day", "beep", "na"])


class TestChangePoint(unittest.TestCase):
    def test_recovers_known_split(self):
        rng = np.random.default_rng(1)
        y = np.r_[rng.normal(0, 1, 90), rng.normal(1.0, 1, 60)]
        k, shift = mean_shift(y)
        self.assertLessEqual(abs(k - 90), 5)
        self.assertGreater(shift, 0.6)
        self.assertLess(shift_pvalue(y, n_perm=300), 0.01)

    def test_no_shift_is_not_significant(self):
        y = np.random.default_rng(2).normal(size=150)
        self.assertGreater(shift_pvalue(y, n_perm=300), 0.05)


class TestIndicators(unittest.TestCase):
    def test_pairs_never_cross_the_night_or_a_missed_beep(self):
        day = np.array([0, 0, 0, 1, 1, 1])
        beep = np.array([1, 2, 4, 1, 2, 3])
        self.assertEqual(lag1_pairs(day, beep).tolist(), [0, 3, 4])

    def test_detrend_removes_a_slow_trend(self):
        t = np.arange(200.0)
        resid = gaussian_detrend(0.05 * t + np.sin(t), t, bandwidth=10)
        self.assertLess(abs(np.polyfit(t[20:-20], resid[20:-20], 1)[0]), 0.005)

    def test_surrogates_keep_autocorrelation_and_variance(self):
        frame = diary(0.6, 0.6, seed=3)
        day, beep, x = frame.day.to_numpy(), frame.beep.to_numpy(), frame.na.to_numpy()
        sur = ar1_surrogates(x, day, beep, n=50)
        p = lag1_pairs(day, beep)
        phis = [np.corrcoef(s[p], s[p + 1])[0, 1] for s in sur]
        self.assertAlmostEqual(np.mean(phis), 0.6, delta=0.05)
        self.assertAlmostEqual(sur.std(), x.std(), delta=0.1 * x.std())

    def test_rising_inertia_is_detected(self):
        frame = diary(0.0, 0.8, seed=4)
        run = early_warning(frame, end_day=120, bandwidth=20, n_surrogates=100)
        self.assertGreater(run["tau"]["ar1"], 0.5)
        self.assertLess(run["p_surrogate"]["ar1"], 0.05)

    def test_constant_inertia_is_not_flagged(self):
        frame = diary(0.4, 0.4, seed=5)
        run = early_warning(frame, end_day=120, bandwidth=20, n_surrogates=100)
        self.assertGreater(run["p_surrogate"]["ar1"], 0.05)


class TestForecast(unittest.TestCase):
    def series(self, seed=6, n=120):
        rng = np.random.default_rng(seed)
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.6 * y[t - 1] + rng.normal()
        s = pd.Series(y)
        s.iloc[[30, 70, 71]] = np.nan
        return s

    def test_no_look_ahead(self):
        y = self.series()
        a = rolling_origin(y, start=40)
        changed = y.copy()
        changed.iloc[100:] += 50  # only the future changes
        b = rolling_origin(changed, start=40)
        cols = ["persistence", "mean_all", "mean7", "ar1", "ridge"]
        pd.testing.assert_frame_equal(a[a.day <= 100][cols], b[b.day <= 100][cols])

    def test_ar1_beats_the_mean_on_an_ar1_process(self):
        fc = rolling_origin(self.series(n=300), start=40)
        mae = lambda m: np.mean(np.abs(fc[m] - fc.actual))
        self.assertLess(mae("ar1"), mae("mean_all"))
        self.assertLess(mae("ar1"), mae("persistence"))
        self.assertTrue(fc.actual.notna().all())


if __name__ == "__main__":
    unittest.main()
