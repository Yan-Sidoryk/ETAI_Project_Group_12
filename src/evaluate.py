"""
Model assessment. The test file is later in time than the training file, so every split here
is ordered by purchase date: models are always fitted on the past and scored on the future.
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score,
                             root_mean_squared_error)

def split_holdout(df: pd.DataFrame, date_col: str, fraction: float, gap_days: int):
    """
    Returns (dev, holdout) sorted by date.
    The 'dev' set ends `gap_days` days before the first purchase in the 'holdout' set, preventing leakage.
    """
    ordered = df.sort_values(date_col, key=pd.to_datetime, kind="stable").reset_index(drop=True)
    cut = len(ordered) - round(len(ordered) * fraction)
    
    holdout = ordered.iloc[cut:].reset_index(drop=True)
    holdout_start_date = pd.to_datetime(holdout[date_col].min())
    
    # Apply the gap_days embargo
    cutoff_date = holdout_start_date - pd.Timedelta(days=gap_days)
    
    dev = ordered[pd.to_datetime(ordered[date_col]) < cutoff_date].reset_index(drop=True)
    return dev, holdout

class TimeCalendarSplit:
    """
    Replaces the standard TimeSeriesSplit. Imposes a strict calendar time gap 
    instead of row count, ensuring isolation between blocks.
    """
    def __init__(self, date_series, n_splits, gap_days):
        self.date_series = pd.to_datetime(date_series).reset_index(drop=True)
        self.n_splits = n_splits
        self.gap_days = gap_days

    def split(self, X, y=None, groups=None):
        indices = np.arange(len(X))
        fold_size = len(X) // (self.n_splits + 1)

        for i in range(1, self.n_splits + 1):
            val_end = (i + 1) * fold_size if i < self.n_splits else len(X)
            val_start = i * fold_size
            val_idx = indices[val_start:val_end]
            
            val_start_date = self.date_series.iloc[val_start]
            
            # Training ends strictly gap_days before validation starts
            cutoff_date = val_start_date - pd.Timedelta(days=self.gap_days)
            train_idx = indices[(self.date_series < cutoff_date) & (indices < val_start)]
            
            yield train_idx, val_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


# name -> function(y_true, predicted label, predicted probability of returning)
_METRICS = {
    "f1": lambda y, label, proba: f1_score(y, label, zero_division=0),
    "precision": lambda y, label, proba: precision_score(y, label, zero_division=0),
    "recall": lambda y, label, proba: recall_score(y, label, zero_division=0),
    "accuracy": lambda y, label, proba: accuracy_score(y, label),
    "balanced_accuracy": lambda y, label, proba: balanced_accuracy_score(y, label),
    "roc_auc": lambda y, label, proba: roc_auc_score(y, proba),
    "average_precision": lambda y, label, proba: average_precision_score(y, proba),
}


# name -> function(y_true, predicted spend), in EUR except r2
_REGRESSION_METRICS = {"rmse": root_mean_squared_error, "mae": mean_absolute_error, "r2": r2_score}
LOWER_IS_BETTER = {"rmse", "mae"}  # errors; every other metric (r2 and all classification metrics) is a score


def delivered_spend(predicted) -> np.ndarray:
    """The spend that is delivered (predict, client) and scored: no negative spend, rounded to cents."""
    return np.clip(np.asarray(predicted, dtype=float), 0, None).round(2)


def score_model(model, X, y, task: str, task_config: dict) -> dict:
    """Score a fitted model using configured metrics and classification threshold.
    Regression is scored on the delivered spend (clipped at 0, rounded), exactly what `predict` writes.
    """
    metrics = task_config["metrics"]
    if task == "regression":
        spend = delivered_spend(model.predict(X))
        return {name: _REGRESSION_METRICS[name](y, spend) for name in metrics}

    probability = model.predict_proba(X)[:, 1]
    label = (probability >= task_config["threshold"]).astype(int)
    return {name: _METRICS[name](y, label, probability) for name in metrics}


THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_threshold(y, probability) -> tuple:
    """(threshold, F1) for the threshold in THRESHOLDS that gives the highest F1 on these rows."""
    scores = [f1_score(y, probability >= t, zero_division=0) for t in THRESHOLDS]
    best = int(np.argmax(scores))
    return float(THRESHOLDS[best]), float(scores[best])


def cross_validate_pipeline(pipeline, X, y, cv, task: str, task_config: dict) -> pd.DataFrame:
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training rows and
    scores it on that fold's validation rows. One row per fold: every metric on the validation
    rows, plus the train score and train-validation gap of `selection_metric` (positive = overfitting, for both
    tasks: regression errors are flipped so a lower train RMSE gives a positive gap), and the kept features
    when the pipeline selects them. Classification also records each fold's best threshold and F1 there,
    and the fold's validation labels and probabilities (see validation_predictions).
    """
    selection_metric = task_config["selection_metric"]
    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        validation = score_model(model, X.iloc[val_idx], y.iloc[val_idx], task, task_config)
        train = score_model(model, X.iloc[train_idx], y.iloc[train_idx], task, task_config)[selection_metric]
        rows.append({"fold": fold, "train_rows": len(train_idx), "val_rows": len(val_idx), "train": train,
                     "validation": validation[selection_metric],
                     # positive = better on train than on validation (overfitting), for scores and errors alike
                     "gap": (train - validation[selection_metric]) * (-1 if selection_metric in LOWER_IS_BETTER else 1),
                     **validation})
        if "select" in model.named_steps:  # the features this fold's selection kept
            rows[-1]["kept"] = model.named_steps["select"].selected_
        if task == "classification":
            probability = model.predict_proba(X.iloc[val_idx])[:, 1]
            rows[-1]["best_threshold"], rows[-1]["f1_at_best"] = best_threshold(y.iloc[val_idx], probability)
            rows[-1]["y_val"], rows[-1]["probability"] = np.asarray(y.iloc[val_idx]), probability
    return pd.DataFrame(rows)


def _scale(values, log: bool):
    """EUR, or log(1 + EUR) when the range is calibrated on the log scale (margins become relative, not fixed EUR)."""
    values = np.clip(np.asarray(values, dtype=float), 0, None)
    return np.log1p(values) if log else values


def spend_range(lower, upper, margins=(0.0, 0.0), log: bool = False) -> tuple:
    """
    (lower, upper) in EUR: each bound moved by its conformal margin (lower - margin_low, upper + margin_high), on the
    log(1 + EUR) scale when `log`, then ordered (separately fitted quantile models can cross) and clipped at zero.
    """
    lower, upper = _scale(lower, log) - margins[0], _scale(upper, log) + margins[1]
    if log:
        lower, upper = np.expm1(lower), np.expm1(upper)
    return np.clip(np.minimum(lower, upper), 0, None), np.clip(np.maximum(lower, upper), 0, None)


def conformal_margins(y, lower, upper, quantiles, log: bool = False) -> tuple:
    """
    Conformalized quantile regression (Romano, Patterson & Candes, NeurIPS 2019), one margin per side. From rows the
    quantile models did not see: margin_low is the (1 - q_low) quantile of (lower - y), margin_high the q_high
    quantile of (y - upper), so moving the bounds by them leaves q_low of those rows below and 1 - q_high above.
    Positive margins widen the range, negative ones narrow it. With `log` they are computed on log(1 + EUR), so a
    margin is a ratio (e.g. 0.3 = about 35% higher) instead of a fixed amount of EUR.
    """
    y, lower, upper = _scale(y, log), _scale(lower, log), _scale(upper, log)
    return float(np.quantile(lower - y, 1 - quantiles[0])), float(np.quantile(y - upper, quantiles[1]))


def interval_scores(y, lower, upper) -> dict:
    """How often the real spend falls inside, below and above the predicted range, and the range's median width."""
    y = np.asarray(y)
    return {"coverage": np.mean((y >= lower) & (y <= upper)), "below_lower": np.mean(y < lower),
            "above_upper": np.mean(y > upper), "median_width": np.median(upper - lower)}


def cross_validate_interval(pipelines: list, X, y, cv, quantiles, log: bool = False) -> tuple:
    """
    Out-of-fold quantile predictions, with the lower and upper pipelines fitted on each fold's training rows only.
    Returns (per-fold scores, margins from all folds). Each fold is scored raw, and calibrated with margins from the
    EARLIER folds only (the first fold has none), so its calibration never uses its own or later rows.
    """
    folds, rows = [], []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
        lower, upper = (clone(p).fit(X.iloc[train_idx], y.iloc[train_idx]).predict(X.iloc[val_idx]) for p in pipelines)
        y_val = y.iloc[val_idx].to_numpy()
        row = {"fold": fold, **interval_scores(y_val, *spend_range(lower, upper))}
        if folds:
            earlier = [np.concatenate(part) for part in zip(*folds)]
            margins = conformal_margins(*earlier, quantiles, log)
            row.update({f"calibrated_{k}": v
                        for k, v in interval_scores(y_val, *spend_range(lower, upper, margins, log)).items()})
        folds.append((y_val, lower, upper))
        rows.append(row)
    return pd.DataFrame(rows), conformal_margins(*[np.concatenate(part) for part in zip(*folds)], quantiles, log)


def fold_f1_at(fold_scores: pd.DataFrame, threshold: float) -> np.ndarray:
    """F1 of every fold's validation rows at one fixed threshold."""
    return np.array([f1_score(y, p >= threshold, zero_division=0)
                     for y, p in zip(fold_scores["y_val"], fold_scores["probability"])])


def corrected_paired_ttest(a, b, train_rows: float, val_rows: float) -> tuple:
    """
    (t, two-sided p) for the per-fold scores `a` and `b` of two models on the same folds.

    Nadeau & Bengio's correction: folds share training rows, so their differences are correlated and a plain
    paired t-test is overconfident. The variance is inflated from 1/k to 1/k + val_rows/train_rows.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    k = len(d)
    variance = d.var(ddof=1) * (1 / k + val_rows / train_rows)
    if variance == 0:
        return (0.0, 1.0) if d.mean() == 0 else (np.inf * np.sign(d.mean()), 0.0)
    t = d.mean() / np.sqrt(variance)
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def validation_predictions(fold_scores: pd.DataFrame) -> tuple:
    """(labels, probabilities) of every validation row, pooled over the folds of cross_validate_pipeline."""
    return np.concatenate(fold_scores["y_val"].to_list()), np.concatenate(fold_scores["probability"].to_list())


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    return "\n".join([
        f"{title} ({len(fold_scores)} time-ordered folds, selection metric: {selection_metric})",
        "",
        fold_scores.drop(columns=["kept", "y_val", "probability"], errors="ignore")
        .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ])
