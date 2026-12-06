"""Threshold search used by compare and train."""
import unittest

import numpy as np

from scipy import stats

from src.evaluate import (best_threshold, conformal_margins, corrected_paired_ttest, cross_validate_pipeline,
                          interval_scores, spend_range)


class CorrectedPairedTtestTest(unittest.TestCase):
    def test_matches_nadeau_bengio_formula(self):
        a, b = np.array([0.75, 0.76, 0.74, 0.77, 0.73]), np.array([0.73, 0.75, 0.74, 0.74, 0.72])
        t, p = corrected_paired_ttest(a, b, train_rows=3000, val_rows=800)
        d = a - b
        expected_t = d.mean() / np.sqrt(d.var(ddof=1) * (1 / 5 + 800 / 3000))
        self.assertAlmostEqual(t, expected_t)
        self.assertAlmostEqual(p, 2 * stats.t.sf(abs(expected_t), df=4))
        # the correction makes it more conservative than a plain paired t-test
        self.assertGreater(p, stats.ttest_rel(a, b).pvalue)

    def test_identical_and_constant_differences(self):
        a = np.array([0.7, 0.8, 0.75])
        self.assertEqual(corrected_paired_ttest(a, a, 100, 50), (0.0, 1.0))
        self.assertEqual(corrected_paired_ttest(a + 0.01, a, 100, 50)[1], 0.0)


class BestThresholdTest(unittest.TestCase):
    def test_finds_the_threshold_that_separates_the_classes(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        probability = np.array([0.10, 0.20, 0.30, 0.35, 0.60, 0.90])
        threshold, f1 = best_threshold(y, probability)
        self.assertTrue(0.30 < threshold <= 0.35)  # the lowest threshold that still rejects every 0
        self.assertEqual(f1, 1.0)

    def test_low_threshold_when_almost_everyone_returns(self):
        y = np.array([1, 1, 1, 1, 0])
        probability = np.array([0.20, 0.25, 0.30, 0.40, 0.45])  # uninformative, all below 0.5
        threshold, f1 = best_threshold(y, probability)
        self.assertEqual(threshold, 0.05)  # predicting "returns" for everyone beats any cut-off
        self.assertAlmostEqual(f1, 2 * 4 / (2 * 4 + 1))


class SpendRangeTest(unittest.TestCase):
    def test_conformal_margins_restore_the_target_share_on_each_side(self):
        rng = np.random.default_rng(0)
        y = rng.exponential(1000, 20000)
        lower, upper = np.full_like(y, 300.0), np.full_like(y, 1200.0)  # a badly placed raw range
        for log in (False, True):  # margins in EUR, or ratios on log(1 + EUR)
            margins = conformal_margins(y, lower, upper, [0.1, 0.9], log)
            scores = interval_scores(y, *spend_range(lower, upper, margins, log))
            self.assertAlmostEqual(scores["below_lower"], 0.1, delta=0.005)
            self.assertAlmostEqual(scores["above_upper"], 0.1, delta=0.005)

    def test_crossed_and_negative_bounds_are_ordered_and_clipped(self):
        lower, upper = spend_range(np.array([500.0, -20.0]), np.array([100.0, -5.0]))
        np.testing.assert_array_equal(lower, [100.0, 0.0])
        np.testing.assert_array_equal(upper, [500.0, 0.0])


class GapSignTest(unittest.TestCase):
    def test_overfitting_gives_a_positive_gap_for_both_tasks(self):
        # a 1-nearest-neighbour model memorises its training rows: perfect on train, worse on validation
        from sklearn.model_selection import KFold
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        from sklearn.pipeline import make_pipeline
        import pandas as pd

        rng = np.random.default_rng(0)
        X = pd.DataFrame({"x": rng.normal(size=200)})
        noisy = X["x"] + rng.normal(size=200)
        cv = KFold(3)
        regression = cross_validate_pipeline(make_pipeline(KNeighborsRegressor(1)), X, noisy, cv, "regression",
                                             {"selection_metric": "rmse", "metrics": ["rmse"]})
        classification = cross_validate_pipeline(make_pipeline(KNeighborsClassifier(1)), X, (noisy > 0).astype(int), cv,
                                                 "classification",
                                                 {"selection_metric": "f1", "metrics": ["f1"], "threshold": 0.5})
        r2 = cross_validate_pipeline(make_pipeline(KNeighborsRegressor(1)), X, noisy, cv, "regression",
                                     {"selection_metric": "r2", "metrics": ["r2"]})  # a score: higher is better
        self.assertTrue((regression["gap"] > 0).all())
        self.assertTrue((classification["gap"] > 0).all())
        self.assertTrue((r2["gap"] > 0).all())


class DeliveredSpendScoreTest(unittest.TestCase):
    def test_regression_is_scored_on_the_clipped_rounded_spend(self):
        from src.evaluate import score_model

        class Negative:  # predicts a negative spend, which predict and client deliver as 0
            def predict(self, X):
                return np.array([-100.0, 50.004])

        scores = score_model(Negative(), None, np.array([0.0, 50.0]), "regression",
                             {"metrics": ["rmse", "mae"]})
        self.assertAlmostEqual(scores["rmse"], 0.0)
        self.assertAlmostEqual(scores["mae"], 0.0)


if __name__ == "__main__":
    unittest.main()
