"""Temporal feature selection: gap boundaries, metadata isolation and positional alignment."""
import copy
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from src.data import load_config
from src.features import split_features_target
from src.model import build_pipeline
from src.selection import FeatureSelector


class TemporalSelectionTest(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"signal": np.arange(60, dtype=float),
                               "random_noise": np.random.default_rng(42).normal(size=60)},
                              index=pd.date_range("2020-01-01", periods=60, freq="15D"))
        self.y = pd.Series(np.arange(60) % 2, index=self.X.index)
        self.selector = FeatureSelector(
            "classification", {"categorical_features": [], "scaler": "none"},
            forest_params={"n_estimators": 3, "min_samples_leaf": 1},
            n_splits=3, n_repeats=1, random_state=42, gap_days=90)

    def test_strict_gap_duplicates_unsorted_rows_and_probe_validation(self):
        # Includes a training candidate exactly 90 days before a boundary and duplicate dates.
        X = self.X.copy()
        X.index = X.index.where(np.arange(len(X)) != 16, X.index[15])
        order = np.random.default_rng(1).permutation(len(X))
        X, y = X.iloc[order], self.y.iloc[order]
        splits = self.selector._temporal_splits(X, y.reset_index(drop=True))
        observed = []

        def inspect(probe, validation, targets, **kwargs):
            observed.append(validation.index)
            self.assertEqual(list(probe.feature_names_in_), ["signal", "random_noise"])
            np.testing.assert_array_equal(targets.to_numpy(),
                                          (validation["signal"].to_numpy().astype(int) % 2))
            return permutation_importance(probe, validation, targets, **kwargs)

        with patch("src.selection.permutation_importance", side_effect=inspect):
            fitted = self.selector.fit(X, y)
        self.assertEqual(len(observed), 3)
        for (train, val), dates in zip(splits, observed):
            boundary = X.index[val].min() - pd.Timedelta(days=90)
            self.assertTrue((X.index[train] < boundary).all())
            self.assertFalse(set(train) & set(val))
            self.assertEqual(list(dates), list(X.index[val]))
        pd.testing.assert_index_equal(fitted.transform(X).index, X.index)
        self.assertNotIn("purchase_date", fitted.selected_)
        summary = fitted.inner_splits_
        self.assertTrue((summary.train_end < summary.val_start - pd.Timedelta(days=90)).all())

    def test_reduces_folds_without_reducing_gap(self):
        X = self.X.iloc[:30].copy()
        X.index = pd.date_range("2020-01-01", periods=30, freq="11D")
        selector = clone(self.selector).set_params(n_splits=5)
        with self.assertWarnsRegex(UserWarning, "from 5 to 2"):
            selector.fit(X, self.y.iloc[:30])
        self.assertEqual(len(selector.inner_splits_), 2)
        self.assertEqual(selector.gap_days, 90)

    def test_shuffled_option_matches_previous_inner_folds(self):
        selector = clone(self.selector).set_params(cv_strategy="shuffled")
        expected = list(KFold(3, shuffle=True, random_state=42).split(self.X))
        seen = []

        def inspect(probe, validation, targets, **kwargs):
            seen.append(validation.index)
            return permutation_importance(probe, validation, targets, **kwargs)

        with patch.object(FeatureSelector, "_temporal_splits", side_effect=AssertionError("temporal split used")), \
                patch("src.selection.permutation_importance", side_effect=inspect):
            selector.fit(self.X, self.y)
        for (_, positions), dates in zip(expected, seen):
            pd.testing.assert_index_equal(dates, self.X.index[positions])
        with self.assertRaisesRegex(ValueError, "cv_strategy"):
            clone(selector).set_params(cv_strategy="invalid").fit(self.X, self.y)

    def test_invalid_dates_insufficient_history_and_single_class_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "valid purchase dates"):
            self.selector.fit(self.X.reset_index(drop=True), self.y)
        X = self.X.copy()
        X.index = pd.date_range("2020-01-01", periods=60, freq="D")
        with self.assertRaisesRegex(ValueError, "at least two.*90-day gap"):
            self.selector.fit(X, self.y)
        with self.assertRaisesRegex(ValueError, "both classes"):
            self.selector.fit(self.X, np.ones(60))
        X.index = pd.DatetimeIndex([pd.NaT] + list(X.index[1:]))
        with self.assertRaisesRegex(ValueError, "valid purchase dates"):
            self.selector.fit(X, self.y)

    def test_pipeline_metadata_cache_and_prediction_without_dates(self):
        config = copy.deepcopy(load_config())
        config["preprocessing"] = {"categorical_features": [], "scaler": "none"}
        config["classification"].pop("preprocessing", None)
        config["feature_selection"].update(n_splits=3, n_repeats=1,
                                            params={"n_estimators": 3, "min_samples_leaf": 1})
        rows = self.X.reset_index(names="purchase_date").assign(repeat_purchase_90d=self.y.to_numpy())
        # Date is removed even if a custom drop_columns configuration omits it.
        config["drop_columns"] = []
        X, y = split_features_target(rows, config, "classification")
        self.assertIsInstance(X.index, pd.DatetimeIndex)
        self.assertNotIn("purchase_date", X.columns)
        pd.testing.assert_index_equal(X.index, y.index)
        with tempfile.TemporaryDirectory() as directory:
            config["paths"]["outputs_dir"] = directory
            p = build_pipeline("classification", config,
                               {"type": "random_forest", "params": {"n_estimators": 3}}).fit(X, y)
            self.assertEqual(p.named_steps["select"].gap_days, config["validation"]["gap_days"])
            self.assertNotIn("purchase_date", p.named_steps["prep"].feature_names_in_)
            # Joblib's initial input repr can materialise pandas datetime display state,
            # changing the first key. Once materialised, identical inputs must reuse selection.
            clone(p).fit(X, y)
            with patch("src.selection.permutation_importance", side_effect=AssertionError("cache not reused")):
                clone(p).fit(X, y)
            # Inference only selects columns; it does not need dates or rerun the probe.
            future = X.iloc[:3].reset_index(drop=True)
            expected = p.predict_proba(future)
            path = directory + "/model.joblib"
            joblib.dump(p, path)
            np.testing.assert_allclose(joblib.load(path).predict_proba(future), expected)


if __name__ == "__main__":
    unittest.main()
