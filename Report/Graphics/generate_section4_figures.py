"""Rebuild the Results figures from saved evidence without fitting models.

Run: python -m Report.Graphics.generate_section4_figures
"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, PercentFormatter, StrMethodFormatter


GRAPHICS = Path(__file__).resolve().parent
ROOT = GRAPHICS.parents[1]
EVIDENCE = ROOT / "docs" / "section4_evidence_data"
BLUE = "#3e6278"
INK = "#263238"
GREY = "#e3e7ea"
RUST = "#94634f"
SLATE = "#666e75"
EUROS = StrMethodFormatter("{x:,.0f}")


def save(fig, name):
    fig.savefig(GRAPHICS / f"results_{name}.pdf")
    plt.close(fig)


def style(axis, grid="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GREY, linewidth=0.55)


def feature_stability():
    archived = pd.read_csv(EVIDENCE / "archived_feature_stability.csv")
    runs = {"classification": "20261206_154758", "regression": "20261206_154805"}
    fig, (counts, frequency) = plt.subplots(1, 2, figsize=(6.15, 2.30), layout="constrained")
    folds, retained = np.arange(1, 6), np.arange(6)
    for (task, run), colour, marker, linestyle, offset in zip(
        runs.items(), [BLUE, RUST], ["o", "s"], ["-", "--"], [-0.19, 0.19]
    ):
        log = (ROOT / "outputs" / f"run_{run}.txt").read_text()
        match = re.search(r"kept per fold: ([\d, ]+) of (\d+)", log)
        fold_counts = [int(value) for value in match[1].split(",")]
        candidates = int(match[2])
        rows = archived.loc[archived["task"].eq(task) & archived["run"].astype(str).eq(run)]
        every = re.search(r"kept in every fold \(\d+\): (.+)", log)[1].split(", ")
        some = re.search(r"kept in some folds \(\d+\): (.+)", log)[1].split(", ")
        never = re.search(r"never kept \(\d+\): (.+)", log)[1].split(", ")
        logged = dict.fromkeys(every, 5) | dict.fromkeys(never, 0)
        for entry in some:
            feature, count = entry.rsplit(" ", 1)
            logged[feature] = int(count.removesuffix("/5"))
        csv_counts = rows.set_index("feature")["folds_retained"].to_dict()
        if (len(rows) != candidates or csv_counts != logged
                or sum(csv_counts.values()) != sum(fold_counts)):
            raise ValueError(f"{task} stability evidence disagrees with the archived log")
        distribution = rows["folds_retained"].value_counts().reindex(retained, fill_value=0)
        counts.plot(folds, fold_counts, color=colour, marker=marker, markersize=4,
                    linestyle=linestyle, linewidth=1.15, label=task.capitalize())
        frequency.bar(retained + offset, distribution, width=0.36, color=colour,
                      edgecolor=INK, linewidth=0.4,
                      hatch="//" if task == "regression" else "")
    counts.axhline(candidates, color=SLATE, linestyle=(0, (3, 3)), linewidth=0.75)
    counts.text(1, candidates + 1.6, f"{candidates} candidates", fontsize=8.5, color=SLATE)
    counts.set(xlabel="Development fold",
               ylabel="Features retained", xticks=folds, ylim=(0, 68), yticks=[0, 20, 40, 60])
    frequency.set(xlabel="Number of folds retained",
                  ylabel="Number of features", xticks=retained)
    counts.set_title("A   Retention by fold", loc="left", fontweight="bold")
    frequency.set_title("B   Retention frequency", loc="left", fontweight="bold")
    for axis in (counts, frequency):
        style(axis)
    counts.legend(loc="upper left", bbox_to_anchor=(-0.03, 0.84), frameon=False, fontsize=8.7)
    save(fig, "selection_stability")


def classification_thresholds():
    log = (ROOT / "outputs" / "run_20261206_154758.txt").read_text()
    per_fold = re.search(r"^  best per fold: +([0-9. ]+) +F1 there:", log, re.MULTILINE)
    configured = re.search(r"^Threshold \(configured: ([0-9.]+)\)$", log, re.MULTILINE)
    if per_fold is None or configured is None:
        raise ValueError("Missing threshold diagnostics from the original December 6 run")
    optima = [float(value) for value in per_fold[1].split()]
    if len(optima) != 5:
        raise ValueError("Expected five development-fold thresholds")

    selected = float(configured[1])
    folds = list(range(1, len(optima) + 1))
    fig, axis = plt.subplots(figsize=(6.15, 2.45), layout="constrained")
    axis.axhline(0.50, color=SLATE, linestyle="--", linewidth=1.0, label="Default (0.50)")
    axis.axhline(selected, color=BLUE, linestyle=":", linewidth=1.2,
                 label=f"Selected ({selected:.2f})")
    axis.plot(folds, optima, color=BLUE, marker="o", markersize=4.5, linewidth=1.4,
              label="Fold optimum", zorder=3)
    for fold, optimum in zip(folds, optima):
        axis.annotate(f"{optimum:.2f}", (fold, optimum), xytext=(0, 7),
                      textcoords="offset points", ha="center", color=INK, fontsize=8.5)
    axis.set(xticks=folds, xticklabels=[f"Fold {fold}" for fold in folds],
             ylabel="Return-probability threshold", xlim=(0.6, 5.4), ylim=(0.356, 0.522),
             yticks=np.arange(0.36, 0.53, 0.02))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    style(axis)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                ncol=3, frameon=False, fontsize=8.5)
    save(fig, "classification_threshold")


def complexity_scores():
    notebook = json.loads((ROOT / "notebooks" / "07_regression_limits.ipynb").read_text())
    cell = next(cell for cell in notebook["cells"] if "sweep.round(3)" in "".join(cell["source"]))
    data = next(output["data"]["text/plain"] for output in cell["outputs"]
                if "text/plain" in output.get("data", {}))
    table = "".join(data).split("CV MAE")[0]
    keys = {
        "floor (training mean)": "Training-mean baseline",
        "ridge": "Ridge regression",
        "LightGBM, 4 leaves, min 100 rows": "LightGBM · 4 leaves, min. 100 rows",
        "LightGBM, strong regularisation": "LightGBM · 8 leaves, min. 100 rows, L2 = 10",
        "LightGBM, 100 trees": "LightGBM · 100 trees",
        "LightGBM tuned (saved)": "Tuned LightGBM · 350 trees",
        "LightGBM, 1,000 trees": "LightGBM · 1,000 trees",
        "LightGBM, 63 leaves, min 10 rows": "LightGBM · 63 leaves, min. 10 rows",
    }
    scores = []
    for key in keys:
        match = re.search(rf"^{re.escape(key)}\s+(\d+\.\d+)\s+(\d+\.\d+)", table, re.M)
        scores.append(tuple(map(float, match.groups())))
    return list(keys.values()), np.array(scores)


def regression_complexity():
    labels, scores = complexity_scores()
    train, validation = scores.T
    order = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(6.15, 2.55), layout="constrained")
    axis.axvline(validation[5], color=SLATE, linestyle=(0, (3, 3)), linewidth=0.75,
                 label="Tuned validation RMSE")
    axis.hlines(order, train, validation, color="#a5adb3", linewidth=1.0, zorder=2)
    axis.scatter(train, order, facecolors="white", edgecolors=BLUE, s=23,
                 linewidths=1, label="Training", zorder=3)
    axis.scatter(validation, order, color=RUST, marker="D", s=21,
                 linewidths=0, label="Validation", zorder=3)
    axis.set(yticks=order, yticklabels=labels, xlim=(0, 2600), xlabel="Mean RMSE (EUR)")
    axis.invert_yaxis()
    axis.tick_params(axis="y", length=0, labelsize=9.4)
    axis.xaxis.set_major_formatter(EUROS)
    style(axis, grid="x")
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, frameon=False,
                fontsize=8.7, columnspacing=1.1, handlelength=1.8)
    save(fig, "regression_complexity")


def confusion_matrix():
    from main import load_training_splits
    from src.data import load_config

    config = load_config(ROOT / "config.yaml", ROOT / "diagnosis.yaml")
    for key in ("train", "clients"):
        config["paths"][key] = str(ROOT / config["paths"][key])
    _, _, holdout, _ = load_training_splits(config, "classification")
    actual = holdout[config["targets"]["classification"]]
    positives = int(actual.sum())
    negatives = len(actual) - positives

    run = "20261206_154758"
    log = (ROOT / "outputs" / f"run_{run}.txt").read_text()
    metrics = re.search(
        r"^  xgboost_tuned:  f1 = ([0-9.]+)   precision = ([0-9.]+)"
        r"   recall = ([0-9.]+)   accuracy = ([0-9.]+)",
        log, re.MULTILINE,
    )
    if metrics is None:
        raise ValueError("Missing December 6 XGBoost holdout metrics")
    scoreboard = pd.read_csv(ROOT / "outputs" / "runs.csv", dtype={"run": str})
    exact_f1 = scoreboard.loc[scoreboard["run"].eq(run), "holdout"].item()

    # F1 = 2 * true positives / (actual positives + predicted positives).
    candidates = []
    for true_positives in range(1, positives + 1):
        predicted_positives = round(2 * true_positives / exact_f1 - positives)
        false_positives = predicted_positives - true_positives
        if not 0 <= false_positives <= negatives:
            continue
        true_negatives = negatives - false_positives
        false_negatives = positives - true_positives
        f1 = 2 * true_positives / (positives + predicted_positives)
        precision = true_positives / predicted_positives
        recall = true_positives / positives
        accuracy = (true_positives + true_negatives) / len(actual)
        rounded = tuple(f"{value:.3f}" for value in (f1, precision, recall, accuracy))
        if np.isclose(f1, exact_f1, rtol=0, atol=1e-12) and rounded == metrics.groups():
            candidates.append([[true_negatives, false_positives], [false_negatives, true_positives]])
    if len(candidates) != 1:
        raise ValueError("December 6 metrics do not identify a unique confusion matrix")
    matrix = np.asarray(candidates[0])
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    fig, axis = plt.subplots(figsize=(3.42, 1.52), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("report_blue", ["#f1f4f6", BLUE])
    for (row, column), count in np.ndenumerate(matrix):
        share = shares[row, column]
        axis.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1,
                                 facecolor=cmap(share), edgecolor="white", linewidth=1))
        colour = "white" if share > 0.65 else INK
        axis.text(column, row - 0.13, str(count), ha="center", va="center",
                  color=colour, fontsize=12, weight="bold")
        axis.text(column, row + 0.17, f"{share:.1%}", ha="center", va="center", color=colour)
    axis.set(xlim=(-0.5, 1.5), ylim=(1.5, -0.5),
             xticks=[0, 1], xticklabels=["No return", "Return"], xlabel="Predicted outcome",
             yticks=[0, 1], yticklabels=["No return", "Return"], ylabel="Actual outcome")
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    save(fig, "classification_confusion")


def regression_holdout_errors():
    holdout = pd.read_csv(EVIDENCE / "regression_holdout_predictions.csv")
    bands = pd.read_csv(EVIDENCE / "regression_expenditure_bands.csv")
    local = bands.query("split == 'holdout' and cutoff_basis == 'holdout_local_cutoffs' and score == 'delivered'")
    names = ["bottom_50", "p50_to_p75", "p75_to_p90", "p90_to_p95", "top_5"]
    shares = local.set_index("band").loc[names, "squared_error_share"]
    if len(holdout) != 692 or local["n"].sum() != len(holdout) or not np.isclose(shares.sum(), 1):
        raise ValueError("Incomplete holdout expenditure evidence")
    fig, (scatter, bars) = plt.subplots(1, 2, figsize=(6.15, 2.53), layout="constrained",
                                       width_ratios=(1.03, 1))
    actual, predicted = holdout["actual"], holdout["delivered_prediction"]
    limit = np.ceil(max(actual.max(), predicted.max()) / 1000) * 1000 + 500
    scatter.plot([0, limit], [0, limit], color=SLATE, linestyle=(0, (4, 3)), linewidth=0.75)
    scatter.scatter(actual, predicted, color=BLUE, s=8, linewidths=0, alpha=0.38, zorder=3)
    scatter.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
                xlabel="Actual expenditure (EUR)", ylabel="Predicted expenditure (EUR)")
    for axis in (scatter.xaxis, scatter.yaxis):
        axis.set_major_locator(FixedLocator([0, 10_000, 20_000]))
        axis.set_major_formatter(EUROS)
    style(scatter, grid="both")
    bars.barh(np.arange(len(shares)), shares, height=0.58, color=[BLUE] * 4 + [RUST],
              edgecolor=INK, linewidth=0.4)
    for y, value in enumerate(shares):
        bars.text(value + 0.018, y, f"{value:.1%}", va="center", fontsize=9.4)
    bars.set(yticks=range(5), yticklabels=["Bottom 50%", "50–75%", "75–90%", "90–95%", "Top 5%"],
             xlim=(0, 0.92), xticks=[0, 0.25, 0.5, 0.75], xlabel="Share of total squared error")
    bars.invert_yaxis()
    bars.tick_params(axis="y", length=0, labelsize=9.2)
    bars.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    scatter.set_title("A   Actual and predicted expenditure", loc="left", fontweight="bold")
    bars.set_title("B   By actual expenditure band", loc="left", fontweight="bold")
    style(bars, grid="x")
    save(fig, "regression_holdout_errors")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.55,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "hatch.linewidth": 0.45,
        "pdf.fonttype": 42,
    })
    feature_stability()
    classification_thresholds()
    regression_complexity()
    confusion_matrix()
    regression_holdout_errors()
