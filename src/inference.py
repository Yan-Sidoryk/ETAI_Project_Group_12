"""Load saved artifacts and apply the shared classification and spend policies."""
import os

import joblib
import numpy as np

from src.evaluate import spend_range
from src.features import prepare, split_features_target

MODEL_FILES = {"classification": "classifier.joblib", "regression": "regressor.joblib"}


def load_model(config: dict, task: str) -> dict:
    """Load a trained artifact; report the required training command if absent."""
    path = os.path.join(config["paths"]["models_dir"], MODEL_FILES[task])
    if not os.path.exists(path):
        raise SystemExit(f"No saved model at {path}. Run first: python main.py train --task {task}")
    model = joblib.load(path)
    if not isinstance(model, dict) or model.get("task") != task:  # a swapped, foreign or outdated file
        raise SystemExit(f"{path} is not a {task} model saved by this pipeline. "
                         f"Run again: python main.py train --task {task}")
    return model


def classify(model: dict, purchases, clients):
    """Return probabilities and binary decisions using the artifact's settings."""
    rows = prepare(purchases, clients, model["config"])
    X, _ = split_features_target(rows, model["config"], "classification")
    probability = model["pipeline"].predict_proba(X[model["features"]])[:, 1]
    decision = (probability >= model["threshold"]).astype(int)
    return probability, decision


def predict_spend(model: dict, purchases, clients):
    """Predict conditional 90-day spend in EUR, clipped at zero and rounded to cents."""
    rows = prepare(purchases, clients, model["config"])
    X, _ = split_features_target(rows, model["config"], "regression")
    spend = model["pipeline"].predict(X[model["features"]])
    return np.clip(spend, 0, None).round(2)


def predict_spend_range(model: dict, purchases, clients) -> tuple:
    """(lower, upper) spend percentiles in EUR (config regression.interval), with the saved conformal margins,
    ordered, clipped at zero and rounded."""
    rows = prepare(purchases, clients, model["config"])
    X, _ = split_features_target(rows, model["config"], "regression")
    lower, upper = (pipeline.predict(X[model["features"]]) for pipeline in model["interval"])
    return tuple(bound.round(2) for bound in spend_range(lower, upper, model["interval_margins"], model["interval_log"]))
