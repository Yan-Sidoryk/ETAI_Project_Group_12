"""Compare three selection policies on development data; never score holdout or save models.

Run from the repository root: python scripts/compare_feature_selection.py
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import load_training_splits
from src.data import load_config
from src.evaluate import best_threshold, cross_validate_pipeline, validation_predictions
from src.features import split_features_target
from src.model import build_pipeline


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(config_path, tasks, directory):
    config = load_config(config_path)
    directory.mkdir(parents=True, exist_ok=False)
    artifacts = {str(p): fingerprint(p) for p in Path(config["paths"]["models_dir"]).glob("*.joblib")}
    manifest = {
        "config_path": str(config_path), "config": config,
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_hashes": {str(p): fingerprint(p) for p in [Path("main.py"), Path(__file__), *Path("src").glob("*.py")]},
        "data_hashes": {config["paths"][key]: fingerprint(config["paths"][key]) for key in ("train", "clients")},
        "saved_models_before": artifacts,
        "classification_policy": "Primary: mean fold F1 at configured threshold. Secondary: pooled best-threshold F1 (optimistic).",
    }
    summaries = []
    for task in tasks:
        _, dev, holdout, cv = load_training_splits(config, task)
        X, y = split_features_target(dev, config, task)
        splits = list(cv.split(X))
        if any(not len(a) or not len(b) for a, b in splits):
            raise ValueError("Every outer training and validation block must be non-empty.")
        task_dir = directory / task
        task_dir.mkdir()
        date_col = config["validation"]["date_col"]
        boundaries = [
            {"fold": i, "train_ids": dev.iloc[a]["ID"].tolist(), "validation_ids": dev.iloc[b]["ID"].tolist(),
             "train_end": str(X.index[a].max()), "validation_start": str(X.index[b].min())}
            for i, (a, b) in enumerate(splits, 1)]
        (task_dir / "outer_splits.json").write_text(json.dumps({
            "development_rows": len(dev), "holdout_start": str(holdout[date_col].min()),
            "holdout_scored": False, "folds": boundaries}, indent=2))
        name = config[task]["model"]
        estimator = {"type": name, **config[task]["models"][name]}
        for mode in ("shuffled", "temporal", "none"):
            candidate = copy.deepcopy(config)
            candidate["paths"]["outputs_dir"] = str(task_dir / mode)
            candidate["feature_selection"]["method"] = "none" if mode == "none" else "permutation"
            candidate["feature_selection"]["cv_strategy"] = "temporal" if mode == "none" else mode
            (task_dir / f"config_{mode}.yaml").write_text(yaml.safe_dump(candidate, sort_keys=False))

            class FixedCV:
                def split(self, X):
                    for i, pair in enumerate(splits, 1):
                        print(f"{task} / {name} / {mode}: outer fold {i}/{len(splits)}", flush=True)
                        yield pair

            started = time.perf_counter()
            scores = cross_validate_pipeline(build_pipeline(task, candidate, estimator), X, y, FixedCV(), task, config[task])
            if not np.isfinite(scores[config[task]["metrics"]].to_numpy()).all():
                raise ValueError(f"Non-finite metrics: {task}/{mode}")
            summary = {"task": task, "model": name, "selection": mode,
                       "seconds": time.perf_counter() - started,
                       "features_mean": scores["kept"].map(len).mean() if "kept" in scores else X.shape[1],
                       "features_per_fold": json.dumps(scores["kept"].map(len).tolist() if "kept" in scores else [X.shape[1]] * len(splits))}
            for metric in config[task]["metrics"]:
                summary[f"{metric}_mean"] = scores[metric].mean()
                summary[f"{metric}_std"] = scores[metric].std(ddof=1)
            if task == "classification":
                summary["configured_threshold"] = config[task]["threshold"]
                summary["pooled_best_threshold"], summary["pooled_f1_at_best"] = best_threshold(*validation_predictions(scores))
                predictions = pd.concat([
                    pd.DataFrame({"fold": i, "ID": dev.iloc[b]["ID"].to_numpy(), "actual": actual, "probability": probability})
                    for i, ((_, b), actual, probability) in enumerate(zip(splits, scores.y_val, scores.probability), 1)])
                predictions.to_csv(task_dir / f"predictions_{mode}.csv", index=False)
            export = scores.drop(columns=["y_val", "probability"], errors="ignore").copy()
            if "kept" in export:
                export["feature_count"] = export.kept.map(len)
                export["kept"] = export.kept.map(json.dumps)
            else:
                export["feature_count"] = X.shape[1]
            export.to_csv(task_dir / f"folds_{mode}.csv", index=False)
            summaries.append(summary)
            pd.DataFrame(summaries).to_csv(directory / "summary.csv", index=False)
            print(f"Completed {task}/{mode}: {summary}", flush=True)
    manifest["saved_models_after"] = {str(p): fingerprint(p) for p in Path(config["paths"]["models_dir"]).glob("*.joblib")}
    if artifacts != manifest["saved_models_after"]:
        raise RuntimeError("Saved artifacts changed during the experiment.")
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"Saved results: {directory}", flush=True)
    return pd.DataFrame(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--task", choices=["classification", "regression"], help="Default: both tasks")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / f"feature_selection_comparison_{datetime.now():%Y%m%d_%H%M%S}")
    args = parser.parse_args()
    run(args.config, [args.task] if args.task else ["classification", "regression"], args.output_dir)
