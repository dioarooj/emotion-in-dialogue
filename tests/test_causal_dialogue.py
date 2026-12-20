"""Regression tests for the Tigramite extension and its held-out check."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.causal_dialogue import (
    PROBABILITIES, VARIABLES, bh_adjust, compare, discover, panel_arrays,
    run, split_panels, synthetic_predictions, validate_and_transform,
)


class TestCausalDialogue(unittest.TestCase):
    def setUp(self):
        self.raw = synthetic_predictions(dialogues=12, turns=8)

    def test_logratios_and_sorted_panels(self):
        df = validate_and_transform(self.raw.sample(frac=1, random_state=4))
        expected = np.log(df["p_anger"] / df["p_neutral"])
        np.testing.assert_allclose(df["lr_anger"], expected)
        panels = panel_arrays(df)
        self.assertEqual(len(panels), 12)
        self.assertEqual(panels[0].shape, (8, len(VARIABLES)))

    def test_reject_duplicate_and_gap(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_and_transform(pd.concat([self.raw, self.raw.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            validate_and_transform(self.raw.iloc[1:])

    def test_reject_invalid_probabilities(self):
        data = self.raw.copy()
        data.loc[0, PROBABILITIES[0]] = 5
        with self.assertRaisesRegex(ValueError, "Probabilities"):
            validate_and_transform(data)

    def test_split_is_deterministic_and_disjoint(self):
        frame = validate_and_transform(self.raw)
        a, b = split_panels(frame, 2, 42)
        aa, bb = split_panels(frame, 2, 42)
        self.assertFalse(set(a.dialog_id) & set(b.dialog_id))
        self.assertEqual(len(a) + len(b), len(frame))
        pd.testing.assert_frame_equal(a, aa)
        pd.testing.assert_frame_equal(b, bb)
        with self.assertRaisesRegex(ValueError, "eligible"):
            split_panels(frame, 4, 42)

    def test_bh(self):
        np.testing.assert_allclose(bh_adjust(np.array([.04, .01, .05, .002])),
                                   [.05, .02, .05, .008])

    def test_pcmci_recovers_simulated_edge_and_exports_holdout(self):
        raw = synthetic_predictions(seed=42)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            info = run(raw, path, 1, 42, .2, .05, "synthetic")
            links = pd.read_csv(path / "pcmci_links.csv")
            edge = links.query("source == 'lr_anger' and target == 'lr_sadness' and lag == 1").iloc[0]
            self.assertTrue(edge.selected)
            self.assertGreater(edge.mci_partial_r, 0)
            self.assertEqual(info["tested_links"], 36)
            held = pd.read_csv(path / "holdout.csv")
            pd.testing.assert_frame_equal(pd.read_stata(path / "holdout.dta"), held,
                                          check_dtype=False)
            self.assertEqual(len(held), info["holdout_turns"])
            self.assertEqual(list(held.columns), ["dialog_id", "turn", *VARIABLES])
            comparison = pd.read_csv(path / "comparison.csv")
            self.assertEqual(len(comparison), 36)
            edge = comparison.query("source == 'lr_anger' and target == 'lr_sadness' and lag == 1").iloc[0]
            self.assertTrue(edge.replicated)

    def test_comparison_requires_matching_link_sets(self):
        pcmci = pd.DataFrame([{"source": "a", "target": "b", "lag": 1,
                               "mci_partial_r": .4, "pcmci_q": .01}])
        holdout = pd.DataFrame([{"source": "a", "target": "b", "lag": 1, "beta": .3, "q": .02}])
        row = compare(pcmci, holdout).iloc[0]
        self.assertTrue(row.same_sign and row.replicated)
        self.assertFalse(compare(pcmci, holdout.assign(beta=-.3)).iloc[0].replicated)
        with self.assertRaisesRegex(ValueError, "same links"):
            compare(pcmci, holdout.assign(lag=2))


if __name__ == "__main__":
    unittest.main()
