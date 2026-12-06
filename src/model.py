"""
Build preprocessing and the configured estimator together in one pipeline.
A new algorithm is one entry in the registry below.
"""
import os

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              IsolationForest, RandomForestClassifier, RandomForestRegressor,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from src.preprocessing import build_preprocessor
from src.selection import FeatureSelector

_MODELS = {
    "classification": {
        "dummy": DummyClassifier,
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "hist_gradient_boosting": HistGradientBoostingClassifier,
        "xgboost": XGBClassifier,
        "lightgbm": LGBMClassifier,
        "catboost": CatBoostClassifier,
    },
    "regression": {
        "dummy": DummyRegressor,
        "ridge": Ridge,
        "random_forest": RandomForestRegressor,
        "hist_gradient_boosting": HistGradientBoostingRegressor,
        "xgboost": XGBRegressor,
        "lightgbm": LGBMRegressor,
        "catboost": CatBoostRegressor,
    },
}

# The floor every model must beat: the best answer that ignores the features.
#   classification: "returns" for everyone (best for F1, because returning is the more frequent class)
#   regression: the mean spend of the training rows (best constant for RMSE)
FLOOR = {
    "classification": {"type": "dummy", "params": {"strategy": "constant", "constant": 1}},
    "regression": {"type": "dummy", "params": {"strategy": "mean"}},
}


class OutlierRemoval(BaseEstimator):
    """
    Fits `model` without the training rows an Isolation Forest flags as outliers: the `contamination` share of the
    (preprocessed) rows it is given. Only training rows are removed; every row still gets a prediction.
    """

    def __init__(self, model, contamination=0.05, random_state=None):
        self.model = model
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X, y):
        keep = IsolationForest(contamination=self.contamination, random_state=self.random_state).fit_predict(X) == 1
        self.n_removed_ = int((~keep).sum())
        self.model_ = clone(self.model).fit(X[keep], np.asarray(y)[keep])
        if hasattr(self.model_, "classes_"):
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def task_preprocessing(config: dict, task: str) -> dict:
    """The task's preprocessing: the shared `preprocessing` settings, with `<task>.preprocessing` overriding them."""
    return {**config["preprocessing"], **(config[task].get("preprocessing") or {})}


def build_estimator(task: str, config: dict, model_config: dict):
    """
    The unfitted model of one `models` entry. Type "voting" (classification) averages the predicted probabilities
    of the configured models named in params.members (soft voting); each member is built from its own entry.
    """
    model_type = model_config["type"]
    params = dict(model_config.get("params") or {})
    if model_type == "voting":
        if task != "classification":
            raise ValueError("Soft voting is configured for classification only")
        members = params.pop("members")
        estimators = [(name, build_estimator(task, config, {"type": name, **config[task]["models"][name]}))
                      for name in members]
        return VotingClassifier(estimators, voting="soft", **params)
    registry = _MODELS[task]
    if model_type not in registry:
        raise ValueError(f"Unknown {task} model: {model_type}. Options: {list(registry) + ['voting']}")
    model = registry[model_type](**params)
    if "random_state" not in params:
        try:
            model.set_params(random_state=config["seed"])
        except ValueError:  # Some estimators, such as DummyRegressor, have no seed.
            pass
    if model_config.get("log_target"):
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


def interval_pipelines(config: dict) -> list:
    """
    Unfitted pipelines for the lower and upper spend percentile (regression.interval): LightGBM, quantile loss. With
    log_target they are fitted on log(1 + spend); a percentile of the log is the log of the percentile, so they
    still predict the spend percentiles, in EUR.
    """
    interval = config["regression"]["interval"]
    return [build_pipeline("regression", config, {"type": "lightgbm", "log_target": interval.get("log_target", False),
                                                  "params": {**interval["params"], "objective": "quantile", "alpha": q}})
            for q in interval["quantiles"]]


def build_pipeline(task: str, config: dict, model_config: dict) -> Pipeline:
    """Build an unfitted preprocessing/model pipeline from explicit model settings.

    `model_config` contains "type", optional "params", and optional "log_target".
    Each fold fits its own preprocessing. The seed is used unless params already
    specify random_state. A log-target regressor converts predictions back to EUR.
    Steps: "select" (per-fold feature selection, when feature_selection.method is "permutation"), "prep", "model"
    ("model" is wrapped in OutlierRemoval when outliers.method is "isolation_forest").
    """
    model_type = model_config["type"]
    model = build_estimator(task, config, model_config)
    outliers = config.get("outliers") or {}
    if outliers.get("method", "none") == "isolation_forest" and model_type != "dummy":
        model = OutlierRemoval(model, outliers["contamination"], random_state=config["seed"])
    elif outliers.get("method", "none") != "none":
        raise ValueError(f"Unknown outliers.method: {outliers['method']}. Options: none, isolation_forest")

    preprocessing = task_preprocessing(config, task)
    preprocessor = build_preprocessor(preprocessing)
    selection = config.get("feature_selection") or {}
    if selection.get("method", "none") == "none" or model_type == "dummy":
        return Pipeline([("prep", preprocessor), ("model", model)])
    selector = FeatureSelector(
        task, preprocessing, forest_params=selection.get("params"), n_splits=selection["n_splits"],
        n_repeats=selection["n_repeats"], corr_threshold=selection["corr_threshold"],
        reference=selection["reference"], min_importance=selection["min_importance"][task],
        random_state=config["seed"])
    # Fitted steps are cached on disk, keyed by their settings and input rows. The folds are fixed, so each fold's
    # selection is computed once and reused by every model, every `compare`/`train` run and every tuning trial.
    # ponytail: the key ignores code; delete outputs/cache after editing src/selection.py or src/preprocessing.py
    return Pipeline([("select", selector), ("prep", preprocessor), ("model", model)],
                    memory=os.path.join(config["paths"]["outputs_dir"], "cache"))
