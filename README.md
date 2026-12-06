# ETAI Project - Group 12

"Everything & Then Some": predict whether a customer buys again within 90 days, and how much they spend.
See [docs/guidelines.md](docs/guidelines.md) for the full brief.

## Structure

```
main.py         entry point: compare | experiment | tune | train | predict | explain | client
config.yaml     paths, seed, validation, preprocessing, models, hyperparameters, outputs
diagnosis.yaml  data-cleaning rules (ranges, placeholder values, consistency checks and their fixes)
src/
  data.py           load config.yaml + diagnosis.yaml, read the CSVs
  cleaning.py       rule checks and repairs from diagnosis.yaml; training-only empty-row removal
  features.py       prepare(): clean, join clientes.csv, add_features(); split X and y
  selection.py      per-fold feature selection, the first pipeline step (permutation importance + correlation)
  preprocessing.py  configurable imputation, scaling, one-hot encoding (fitted inside the model pipeline)
  model.py          model registry per task (including soft voting), baseline ("floor") models, build_pipeline()
  evaluate.py       time-ordered hold-out and CV folds with a calendar gap, metrics, threshold search, corrected t-test
  experiments.py    preprocessing grid search, summaries, fold scores
  tuning.py         Optuna hyperparameter search on the development folds
  inference.py      load saved models; shared classify / predict_spend for predict and client
  explain.py        SHAP explanations of the saved models (global and per purchase)
  results.py        scoreboard, run reports, feature-selection report
tests/          preprocessing, experiments, evaluation, tuning and command integration tests
examples/       client inputs: returning_customer.json, new_customer.json
data/           raw input CSVs (train, test, clientes, sample_submission)
docs/           project brief (PDF + guidelines.md) and column descriptions
notebooks/      01 data audit (exploration and cleaning rationale), 02 feature selection (method walkthrough),
                03 customer history of outcomes (tested, not adopted), 04 other model families and voting,
                05 spend range (open-ended objective, with the business charts), 06 outlier removal (tested, not adopted),
                07 regression limits (overfitting check, top spenders, attempts that did not help)
models/         saved models (generated, git-ignored)
outputs/        submissions, predictions, run reports (generated; the files the README cites are committed)
```

## Setup

Requires Python 3.12.

### With uv (recommended)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo root (same on Mac and Windows):
```bash
uv sync                 # creates .venv with Python 3.12 and the locked dependencies
uv run jupyter lab      # or: uv run python <script>
```
Add a package with `uv add <pkg>==<version>`, and add the same pin to `requirements.txt` so pip users get it too.

### With pip

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the pipeline

From the repo root, with the environment active (or prefix each command with `uv run`). The commands are the same on
Mac and Windows. Saved models are not in the repository, so run the two `train` commands first, in either order:
```bash
python main.py compare --task classification # optional: cross-validates every model in config.yaml
python main.py compare --task regression
python main.py tune --task classification --model xgboost   # optional: Optuna search; prints params to copy
python main.py train --task classification   # saves models/classifier.joblib
python main.py train --task regression       # saves models/regressor.joblib
python main.py predict                       # needs both models
python main.py client --input examples/returning_customer.json   # one purchase, needs both models
python main.py explain --task classification   # SHAP: outputs/shap_<task>_global.csv and _beeswarm.png
python main.py explain --task regression
```

`predict` writes three files:
- `outputs/submission.csv`: the Kaggle file, one row per test purchase with `repeat_purchase_90d`.
- `outputs/regression_predictions.csv`: predicted `spend_next_90d` for the purchases predicted to return.
- `outputs/spend_intervals.csv`: the same rows plus `spend_p10` and `spend_p90`, the range that should hold 80% of real
  spends (see "Spend range" below). It is a separate file so the two required files keep exactly their columns.

`client` reads one purchase from a JSON file whose fields are the columns of `data/test.csv`, and prints the probability
of buying again, the decision and the expected 90-day spend (0 when the decision is "does not return"), with its likely
range when the customer is predicted to return.
It also lists the five features that moved the probability and the spend most (SHAP).
Any field can be left out, but a missing `prior_purchase_count` means "first purchase": leave out the history fields
and `customer_id` only for a genuinely new customer, as in `examples/new_customer.json`. For a returning customer,
fill in the history fields as `test.csv` provides them. The file is checked before any prediction: unknown fields,
text where a number is expected, a number where a category is expected, or a date not written as YYYY-MM-DD are all
reported together, as a message. Each saved model also records its task, so a swapped or outdated model file is
refused with the `train` command to run.

`compare` prints the task's table, best model first, and saves it to `outputs/comparison_<task>.csv`.
`train` saves the model named by `classification.model` / `regression.model` in `config.yaml`.

Each `train` run prints its cross-validation and hold-out scores against the floor model, adds a row to `outputs/runs.csv`
and writes the full report to `outputs/run_<id>.txt`.
Models, preprocessing, feature selection, metrics and the threshold are set in `config.yaml`; no code edits are needed.
Runs are reproducible: the seed is `seed` in `config.yaml`, and two runs from the raw data give identical
`submission.csv` and `regression_predictions.csv` (checked on Windows, 17 Nov 2026).

Integration tests (temporary models, quick settings; they never overwrite `models/` or `outputs/`):
```bash
python -m unittest discover -s tests -v   # or: python -m pytest -q
```

## Project planning

**Deadline:** 22 December 2026, 18:00. Early delivery earns +0.15 per day (max +1); each day late costs 1 point.
**Deliverables:** this repository, `Group12_ETAI_2627.zip`, and a final Kaggle submission produced by `predict`.
Grading and rules are in [docs/guidelines.md](docs/guidelines.md).

### How the pipeline works

Training, batch prediction and the client all prepare a purchase through the same `prepare()`:

```
raw rows ──> clean (diagnosis.yaml) ──> join clientes.csv ──> add_features ──> X ──> Pipeline(select, prep, model)
└──────────── prepare(): row by row, learns nothing ─────────────────────┘     └──── fitted, saved with joblib ────┘
```

- `prepare()` learns nothing from the data, so a test purchase uses only itself, the training data and `clientes.csv`
  (brief rule 1). Everything learned (feature selection, imputation, encoding, scaling) sits inside the
  scikit-learn `Pipeline`, so it is refitted in every CV fold and saved with the model.
- **Each row is one purchase**, scored on its own. A customer's past is seen only through the history columns of that
  row (`prior_*`, `spend_*d`, `purchase_count_*d`, gaps). `customer_id` is used only to join `clientes.csv`.
- **Hold-out:** the most recent 20% of training rows (from 17 Jun 2023), never used for a choice. Development rows
  end `validation.gap_days` (90) days before it, because a purchase's label looks 90 days ahead.
- **Cross-validation:** 5 time-ordered folds on the development rows, with the same 90-day gap before each validation
  block. Test purchases are all later than training, so shuffled folds would leak the future.
- **Saved model:** refitted on all usable training rows (hold-out included) after assessment.
- **Classification:** selected on F1, the Kaggle metric, at each model's best threshold; the saved model predicts
  "returns" when the probability is at least `classification.threshold` (0.43).
- **Regression:** trained only on returners with an observed spend (3,425 rows; 229 returners have none, so a
  missing spend is not zero).
- **Coherence:** spend is predicted only where the classifier says "returns"; the regression file holds exactly
  those IDs and the client shows 0 EUR otherwise.
- **Feature selection** is the first pipeline step (`src/selection.py`), fitted on each fold's training rows only and
  separately per task, so validation rows never influence which features are used. Fitted steps are cached in
  `outputs/cache` (the folds are fixed): a fold's selection is computed once, then reused by every model, rerun and
  tuning trial. **Delete `outputs/cache` after editing `src/selection.py` or `src/preprocessing.py`**, because the cache
  does not see code changes.
- **Not used as features:** IDs, `purchase_date` (splitting only), both targets, and the
  `clientes.csv` columns other than `country_or_region`, `commercial_region` and `customer_since_year`
  (mostly missing or almost unique per customer).

### Configuring preprocessing

`preprocessing` in `config.yaml` holds the shared settings; `classification.preprocessing` or
`regression.preprocessing` override them for one task (regression uses `encoder: onehot`). Each component accepts a
name or `{type: name, params: {...}}` with scikit-learn constructor parameters; examples are in `config.yaml`.

| Setting | Supported names | Defaults / behavior |
| --- | --- | --- |
| `scaler` | `standard`, `minmax`, `robust`, `maxabs`, `normalize`, `power`, `quantile`, `none` | Applied after numeric imputation; `normalize` normalizes each row, `power` defaults to Yeo-Johnson, `quantile` to a uniform distribution |
| `numeric_imputer` | `median`, `mean`, `most_frequent`, `constant`, `knn`, `none` | Missingness indicators enabled except for `none`; `constant` fills with 0 |
| `categorical_imputer` | `constant`, `most_frequent`, `none` | `constant` fills with `"missing"` |
| `encoder` | `onehot`, `ordinal` | One-hot ignores unseen levels; ordinal uses -1 for unseen levels |

`min_frequency` (20) groups rare category levels for both encoders; `encoder.params.min_frequency` overrides it
(`null` disables grouping). `none` skips a step and leaves missing values to the estimator. KNN imputation runs before
scaling, so feature units affect its neighbours. Saved models keep their fitted preprocessing: after editing the YAML,
run `train` again.

### Comparing preprocessing (`experiment`)

```bash
python main.py experiment --task classification
python main.py experiment --task regression --models ridge catboost   # optional: several configured models
```

Every combination of the lists in `preprocessing_experiment.candidates` is cross-validated on the same development
folds (the current settings are always included; duplicates removed). Feature selection is fitted once per fold with
the task's current preprocessing and shared by every candidate, so only the model's own preprocessing varies. The
hold-out is never scored and saved models are not touched. Each run writes `outputs/preprocessing_<task>_<timestamp>/`
with `summary.csv` (ranked: classification by F1 at each candidate's own best threshold, `f1_at_best`, as in
`compare`; RMSE lowest first; failed candidates at the bottom with their error)
and `folds.csv`; `outputs/preprocessing_<task>_summary.csv` always holds the latest run. Copy the chosen settings into
`config.yaml`, then `train`.

### Status (6 Dec 2026)

Done: cleaning, engineered features, gapped splits, 6 algorithms per task plus soft voting, per-fold feature
selection, preprocessing grid, threshold choice, statistical model comparison, Optuna tuning, regression loss
comparison, SHAP explanations, all seven commands, integration tests, reproducibility on Windows.

| Task | Model | CV (5 folds) | Floor | Hold-out |
|---|---|---|---|---|
| Classification (F1) | XGBoost (tuned, `xgboost_tuned`), threshold 0.43 | 0.752 ± 0.017 | 0.712 | 0.787 (floor 0.753), ROC-AUC 0.811 |
| Regression (RMSE, EUR) | LightGBM (tuned, `lightgbm_tuned`) | 1,935 ± 182 | 2,472 | 2,540 (floor 3,289), MAE 1,258, R² 0.40 |

Figures from the 6 Dec 2026 runs (`outputs/run_20261206_154758.txt` classification,
`outputs/run_20261206_154805.txt` regression, `outputs/runs.csv`). Until 6 Dec the classifier was the untuned
random forest (300 trees, `min_samples_leaf` 5) at threshold 0.41: CV 0.751, hold-out 0.788, ROC-AUC 0.805, but a
train-validation gap of 0.134 against 0.018 for tuned XGBoost. Kaggle (public leaderboard), earlier submissions:
random forest 0.809 at threshold 0.5 and 0.799 at 0.41; tuned random forest 0.803, tuned XGBoost 0.809, soft voting
0.808. The current submission (tuned XGBoost at 0.43) is not scored yet.

**Engineered features** (19 Nov 2026, `add_features()`): recency (`overdue_ratio`, `purchase_rate`), trend
(`spend_trend_90d`, `count_trend_90d`), `value_vs_usual`, `margin_rate`, `discount_rate`, `value_per_line`,
`shipping_rate`. A zero denominator gives a missing value.
Added 26 Nov 2026: non-overlapping windows (`spend_30_90d`, `spend_90_180d`, `spend_180_365d` and the same three
for `purchase_count`), because the nested rolling windows are near-copies that the collinearity step collapses, plus
`gap_regularity`, `value_variability`, `recent_share`, `days_overdue`, `tax_rate` (definitions in
[docs/column_descriptions.md](docs/column_descriptions.md)). All are candidates for the feature selection; every one
except `purchase_count_30_90d` was kept in at least one task. CV on the development folds: classification
(random forest) 0.752 -> 0.752, regression (`lightgbm_tuned`) 1,955 -> 1,932 EUR (p 0.55, within fold noise).
`spend_180_365d` ranks in the top 4 for both tasks. The feature counts and selection figures below predate them.

**Feature selection** (25 Nov 2026), per fold and per task (`feature_selection` in `config.yaml`). Choosing a drop list
on the development rows (notebook 02, 24 Nov) was leakage, because CV then validated on rows that helped choose the
features. The notebook now only walks through the method. Inside each fold's training rows:
- each raw column is ranked by permutation importance through a probe (preprocessing plus a random forest, 5 inner
  folds × 2 shuffles), so a categorical is judged as a whole and after preprocessing;
- a column is dropped when its importance is not above max(`random_noise`, `min_importance`), or when it is a weaker
  member of a numeric family with Spearman |r| >= 0.9;
- `min_importance` is 0 for classification (ROC-AUC) and 5 EUR of RMSE for regression.

Classification keeps 23-27 of 49 features per fold (11 in every fold, 29 in the final model); regression keeps 8-20
(4 in every fold, 19 in the final model). `random_noise` is dropped in every fold of both tasks. The first `train`
run takes about 4 min; repeated runs about 1 min (cache). CV with per-fold selection against all features, before
tuning:

| Classification (F1) | Selected | All | Regression (RMSE, EUR) | Selected | All |
|---|---|---|---|---|---|
| random forest | **0.748** | 0.744 | random forest | **1,976** | 1,967 |
| XGBoost | 0.733 | 0.729 | XGBoost | 2,005 | 1,993 |
| CatBoost | 0.729 | 0.727 | ridge | 2,006 | 2,216 |
| hist gradient boosting | 0.726 | 0.721 | LightGBM | 2,008 | 2,008 |
| LightGBM | 0.725 | 0.723 | CatBoost | 2,018 | 2,001 |
| logistic regression | 0.722 | 0.712 | hist gradient boosting | 2,054 | 2,049 |
| floor | 0.712 | 0.712 | floor | 2,472 | 2,472 |

Selection helps every classifier slightly and the linear models most (ridge 2,216 → 2,006); for the regression tree
models it is neutral, always within one fold std.

**Selection re-checked on the tuned models** (6 Dec 2026). Same development folds; classification is F1 at each
setup's own best CV threshold, p is the corrected paired t-test (as in `compare`):

| Task | Model | Selected | All features | All − selected | p |
|---|---|---|---|---|---|
| Classification (F1) | `xgboost_tuned` (saved) | **0.7515** | 0.7495 | −0.002 | 0.81 |
| Classification (F1) | `random_forest_tuned` | **0.7522** | 0.7499 | −0.002 | 0.57 |
| Regression (RMSE, EUR) | `lightgbm_tuned` (saved) | **1,935** | 1,947 | +11 | 0.17 |
| Regression (RMSE, EUR) | `random_forest_tuned` | 2,004 | **1,973** | −31 | 0.14 |

No difference is significant: with tuned tree models, selection neither helps nor hurts. The kept features vary
between folds (15-38 of 60 for classification), but the scores do not, because several groups of correlated
features carry the same signal and the models score the same with any member of a group. Selection stays on: it
matches or beats all features for both saved models, and it leaves fewer inputs to explain.
The fair summary is "selection doesn't hurt, and it leaves fewer features to explain."
To reproduce: run `compare` for both tasks, set `feature_selection.method: none` in `config.yaml`, run them again
(same folds, same seed), and compare the two `outputs/comparison_<task>.csv` tables; then set it back to
`permutation`.

**Preprocessing** (25 Nov 2026): `robust` scaler, `median` imputer, `constant` for missing categories; encoder
`ordinal` for classification and `onehot` for regression. The grid (`experiment`, random forest) put all 24
classification setups within 0.007 F1 of each other (noise), while for regression one-hot beat ordinal in every fold,
by 43 EUR on average.

**Preprocessing grid on the leading models** (6 Dec 2026). The same 24 combinations for the three best distinct models
per task, with per-fold feature selection and, for classification, each setup at its own best CV threshold (144 runs,
none failed; `experiment --models ...`). Current = the setup in `config.yaml`; p: corrected paired t-test, best
against current.

| Classification (F1) | Current | Best | Worst | Range | Best − current (p) |
|---|---|---|---|---|---|
| `xgboost_tuned` (saved) | **0.7519** | the current setup | 0.7506 | 0.001 | 0 |
| `random_forest_tuned` | 0.7528 | tied with current | 0.7506 | 0.002 | 0 (0.91) |
| `catboost` | 0.7438 | 0.7520 (one-hot, threshold 0.34) | 0.7380 | 0.014 | +0.008 (0.25) |

| Regression (RMSE, EUR) | Current | Best | Worst | Range | Best − current (p) |
|---|---|---|---|---|---|
| `lightgbm_tuned` (saved) | **1,935** | the current setup | 1,967 | 32 | 0 |
| `lightgbm_huber` | 2,000 | 1,997 | 2,014 | 18 | −3 (0.52) |
| `random_forest_tuned` | 2,004 | 1,999 | 2,016 | 18 | −5 (0.71) |

For both saved models the current preprocessing is already the best of the 24. Tree models barely react to it (all
24 XGBoost setups within 0.001 F1): they ignore scaling, and imputation choices hardly move them. Only CatBoost
gains, with one-hot encoding, and then only ties XGBoost. Nothing changes. Results:
`outputs/preprocessing_classification_summary.csv` and `outputs/preprocessing_regression_summary.csv`.

**Threshold** (25 Nov 2026): 0.41, chosen on training data only. `compare` reports each model's best threshold on the
pooled validation rows and F1 there; `train` adds the best threshold per fold and the hold-out F1 at the configured
threshold. Every model's best threshold is below 0.5 (0.31-0.41). Random forest per validation block, oldest to
newest: 0.38, 0.42, 0.36, 0.42, 0.42 (no drift). Pooled F1 is within 0.003 of its best from 0.38 to 0.42, and 0.5 is
lower in every fold (pooled 0.743 vs 0.752; hold-out 0.771 vs 0.791). The return rate per block (59, 54, 58, 55, 50%,
hold-out ~60%) shows no trend. On Kaggle 0.5 scored higher (0.809 vs 0.799): a difference the size of the fold noise,
not explained by the training data, so the threshold stays 0.41.

Update (6 Dec 2026), with `xgboost_tuned` as the classifier: 0.43, its best threshold on the pooled validation rows
(CV F1 0.752; 0.750 at 0.41). Per block: 0.45, 0.39, 0.40, 0.43, 0.44, again no drift. On the hold-out 0.41 is a
little higher (0.795 vs 0.787), but the hold-out is never used for choices (R1), so the threshold stays the CV one.

**Model selection** (25 Nov 2026): `compare` ranks classification by F1 at each model's best threshold and tests every
model against the best with the corrected paired t-test (Nadeau & Bengio) on the same 5 folds (`p_vs_best`).
- Classification: random forest 0.752; XGBoost 0.745 (p 0.20), CatBoost 0.742 (p 0.36) and hist gradient boosting
  (p 0.14) are not distinguishable from it; LightGBM (p 0.021), logistic regression (p 0.043) and the floor (p 0.032)
  are significantly worse.
- Regression: random forest 1,975; no model differs significantly (all p >= 0.18; even the floor, +497 EUR, has
  p 0.053). With 5 folds and noisy RMSE the test has little power: "not significant" means "cannot tell apart".

**Tuning** (25 Nov 2026): `tune` runs Optuna (40 trials, seeded) on the development folds; the configured params are
scored first as the score to beat. The best params are in `config.yaml` as `<name>_tuned` entries and were checked
with `compare` (best of 40 trials is slightly optimistic):
- Classification: random forest gained nothing (0.752 both). XGBoost 0.745 -> 0.750 with shallow trees (`max_depth`
  2), its train-validation gap falling from 0.139 to 0.012. Soft voting of random forest and tuned XGBoost
  (`soft_voting`): 0.749, no gain (p 0.61). Classification stayed random forest until 6 Dec 2026, when it moved to
  `xgboost_tuned`: the same CV F1 (0.752 at each model's own threshold), a far smaller train-validation gap (0.018
  against 0.134), the same hold-out F1 (0.787 vs 0.788 at their thresholds) with a higher ROC-AUC (0.811 vs 0.805) and the best
  Kaggle score of the tuned models (0.809 vs 0.803 for the tuned forest).
- Regression: LightGBM 2,002 -> 1,955 (best CV, about 10x faster than random forest), random forest 1,975 -> 1,964;
  not significantly different (p 0.69). Regression saves `lightgbm_tuned`, chosen on CV (its hold-out is mixed
  against random forest: RMSE 2,528 vs 2,501, MAE 1,273 vs 1,298).

**Other model families and voting** (6 Dec 2026, classification, [notebook 04](notebooks/04_model_families.ipynb)). Soft voting gains only when members make
different mistakes, and the two current members are both tree models. Non-tree models (one-hot encoding; SVM, kNN and
MLP plugged into the same pipeline, so selection and folds are identical) were scored on the development folds, each
alone and averaged with `xgboost_tuned` (the average of fold probabilities is exactly soft voting). Error correlation:
Pearson r of the residuals (y − p) with those of `xgboost_tuned` on the pooled validation rows. Votes: equal weights
(1:1) and XGBoost weighted 2 (2:1), each at its own best CV threshold; p: corrected paired t-test against
`xgboost_tuned` alone (F1 0.752).

| Model | Family | F1 alone | Error corr. with XGBoost | Vote 1:1 F1 (p) | Vote 2:1 F1 (p) |
|---|---|---|---|---|---|
| MLP (64-32) | neural network | 0.733 | 0.943 | 0.752 (0.97) | 0.753 (0.88) |
| SVM (RBF) | kernel | 0.737 | 0.947 | 0.750 (0.73) | 0.753 (0.93) |
| logistic regression | linear | 0.735 | 0.949 | 0.748 (0.45) | 0.752 (0.95) |
| kNN (k = 50, distance-weighted) | distance | 0.742 | 0.958 | 0.752 (0.98) | 0.753 (0.98) |
| CatBoost | tree | 0.744 | 0.963 | 0.749 (0.66) | 0.752 (0.97) |
| random forest | tree | 0.753 | 0.988 | 0.755 (0.78) | 0.754 (0.77) |

The non-tree models do err differently (r 0.94-0.95 against 0.99 for the random forest), but not enough to make up
for being about 0.015 F1 weaker, so every vote stays within 0.003 of XGBoost alone and none is significant; ROC-AUC
moves from 0.780 to at most 0.785. Seven models of four families reach 0.733-0.753 F1 and make nearly the same
mistakes, so the limit is the information in the features, not the algorithm. The classifier stays `xgboost_tuned`.

**Customer history of outcomes** (6 Dec 2026, [notebook 03](notebooks/03_customer_history.ipynb)). Brief rule 1
lets a test row use the training data, so the same customer's past **outcomes** (did they return, how much they
spent) could be features. To avoid leakage they are computed as of the purchase date (a row dated *d* uses the
customer's labels from purchases dated <= *d* − 90 days, when they were known) by a step fitted on each fold's
training rows only, so validation rows never see each other's labels, as test rows will only see the training file.
Four features: number of known outcomes, past return rate, mean spend after earlier purchases, age of the newest known
outcome. The notebook checks that no row's features change when its own label changes.

The signal is real: 79% of validation rows have a known past outcome, and the return rate rises with the past return
rate (29%, 46%, 64%, 82% for past rates of 0-25, 25-50, 50-75, 75-100%; ROC-AUC 0.756 alone). But it is already in
the existing features, which are also fresher (computed up to the current purchase; the outcomes stop at least 90
days earlier, up to about 20 months for the latest test rows):

| Existing feature | Spearman with past return rate | ROC-AUC alone |
|---|---|---|
| `purchase_rate` | +0.89 | 0.774 |
| `prior_mean_gap_days` | −0.89 | 0.757 |
| `purchase_count_365d` | +0.75 | 0.774 |
| past return rate (new) | 1 | 0.756 |

Returning within 90 days after purchase *k* means the gap to purchase *k* + 1 was at most 90 days, and the gap features
summarise exactly that. With the four features added to the saved pipelines (same folds): `xgboost_tuned` F1 0.7515
-> 0.7518 (p 0.96), `lightgbm_tuned` RMSE 1,935 -> 1,945 EUR (p 0.72), and feature selection keeps none of them in every
fold. They are not added.

**Regression target and loss** (25 Nov 2026). Spend is right-skewed (median 959 vs mean 1,838 EUR) and higher in the
hold-out (mean 2,206). A few large spenders dominate RMSE: the top 1% of rows carry 26% of the squared deviation in
the development rows and 40% (7 rows, up to 25,654 EUR) in the hold-out, which is why hold-out RMSE (~2,500) is far
above CV (~1,955). The extremes are plausible business customers, so they are kept. Loss variants of
`lightgbm_tuned` (CV RMSE / MAE): squared error 1,955 / 1,242 (kept); Huber 2,016 / 1,253; tweedie 2,027 / 1,232;
gamma 2,050 / 1,228; log target 2,204 / 1,282. Every loss that downweights the extremes lowers MAE slightly and raises
RMSE, because RMSE is minimised by the mean; outlier removal and target clipping would act the same way. All
differences are within fold noise (p >= 0.07).

**Outlier removal** (6 Dec 2026, [notebook 06](notebooks/06_outliers.ipynb), `outliers` in `config.yaml`, `OutlierRemoval` in `src/model.py`). An Isolation
Forest, fitted on each fold's preprocessed training rows, removes a share of them before the model is fitted; every row
still gets a prediction. Saved models, same CV folds, against no removal:

| Removed | Classification F1 (`xgboost_tuned`) | p | Regression RMSE (`lightgbm_tuned`) | p |
|---|---|---|---|---|
| none (kept) | **0.7519** | | **1,935** | |
| 1% | 0.7525 | 0.91 | 1,943 | 0.74 |
| 2% | 0.7528 | 0.87 | 1,944 | 0.71 |
| 5% | 0.7512 | 0.76 | 1,981 | 0.13 |
| 10% | 0.7512 | 0.83 | 1,986 | 0.27 |

Classification moves by about 0.001 F1 (noise). Regression gets worse as more rows go (5%: worse in 4 of 5 folds), though
no level is significant (p >= 0.13). The flagged rows are unusual but valid purchases, not errors and not mainly large
spenders (at 5%: lower median spend, 645 vs 970 EUR, and 4.5% of the squared deviation); removing them only leaves
fewer examples of the unusual purchases the model must still predict. `method: none` stays. Per-fold scores and the
check of the flagged rows: [notebook 06](notebooks/06_outliers.ipynb); summary table: `outputs/outliers_cv.csv`.

**Regression limits** (6 Dec 2026, [notebook 07](notebooks/07_regression_limits.ipynb)). `train` reports a
train-validation gap of +775 EUR RMSE for `lightgbm_tuned`, and hold-out RMSE (2,540) is far above CV (1,935). Is it
overfitting, and can the model get better? Same development folds; every validation row predicted.

Complexity sweep (CV, EUR):

| Model | Train RMSE | CV RMSE | Gap |
|---|---|---|---|
| floor (training mean) | 1,935 | 2,472 | +537 |
| ridge | 1,530 | 2,117 | +588 |
| LightGBM, 4 leaves, min 100 rows | 1,432 | 1,947 | +515 |
| LightGBM, strong regularisation | 1,364 | 1,958 | +594 |
| LightGBM, 100 trees | 1,452 | 2,005 | +552 |
| **`lightgbm_tuned` (saved)** | 1,161 | **1,935** | +775 |
| LightGBM, 1,000 trees | 856 | 1,970 | +1,114 |
| LightGBM, 63 leaves, min 10 rows | 487 | 2,000 | +1,513 |

- **Not overfitting in the usual sense.** The floor learns nothing and still has a +537 gap: later validation blocks
  have more spread-out spend than their training rows. CV RMSE is U-shaped and the tuned model is at its bottom, so
  more regularisation makes it worse.
- **The hold-out jump is the data.** Hold-out spend is larger (mean 2,206 vs 1,838 EUR; 99th percentile 17,939 vs
  11,228; maximum 25,654, above every development row), and the floor jumps by the same ratio (x1.33 vs x1.31).
- **The error is the top spenders.** On the out-of-fold predictions, the top 5% (110 rows, >= 6,836 EUR) carry 51%
  of the squared error and are predicted at 3,968 EUR against 9,611 real; without them RMSE is 1,398.

Attempts to improve (CV RMSE; p: corrected paired t-test against the saved model; top 5% bias: mean prediction −
real spend on each fold's top 5% of validation spenders):

| Variant | CV RMSE | vs saved | Folds better | p | Top 5% bias |
|---|---|---|---|---|---|
| **saved** | **1,935** | | | | −5,789 |
| drop top 1% of training spenders | 1,996 | +61 | 1/5 | 0.43 | −6,231 |
| drop top 5% | 2,154 | +218 | 0/5 | 0.02 | −6,988 |
| cap training spend at 99th percentile | 1,955 | +20 | 2/5 | 0.60 | −5,935 |
| cap at 95th percentile | 2,032 | +97 | 0/5 | 0.21 | −6,403 |
| separate model for top 10%, soft (gate ROC-AUC 0.85) | 2,011 | +76 | 1/5 | 0.21 | −6,233 |
| separate model for top 10%, hard switch | 2,196 | +260 | 0/5 | 0.05 | −6,710 |
| separate model for top 5%, soft (gate ROC-AUC 0.82) | 2,042 | +107 | 1/5 | 0.15 | −6,381 |
| recency weights, half-life 1 / 2 / 4 years | 1,977 / 1,958 / 1,958 | +42 / +22 / +23 | 0-1/5 | >= 0.18 | about −5,900 |
| mean of LightGBM + random forest | 1,955 | +20 | 2/5 | 0.50 | |
| mean of LightGBM + CatBoost / all three | 1,977 / 1,979 | +42 / +44 | 0-1/5 | >= 0.15 | |

Nothing beats the saved model. Dropping or capping the top spenders deepens their under-prediction (RMSE is minimised
by the mean, which includes them, and validation still contains them). The separate model's gate finds *who* is a top
spender (ROC-AUC 0.85), but about 250 rows cannot teach *how much*, and a wrong hard switch costs thousands of EUR.
Recency weights do not fix the drift: trees cannot predict above the spends they have seen. Averaging adds models
that make the same errors. With the earlier tests (losses, outlier removal, tuning, selection, the preprocessing grid,
customer history), the limit is the information in the features, not the model; `lightgbm_tuned` stays. For the
business, the predictable part (who could spend a lot) is served by the spend range's upper bound (notebook 05).

**Explainability** (25 Nov 2026, `src/explain.py`, SHAP TreeExplainer on the saved models). Rows pass through the saved
pipeline's own selection and preprocessing; one-hot levels and missing flags are summed back into their raw feature,
and base value + contributions equals each prediction exactly (checked in the tests). XGBoost's trees output
log-odds, so the classifier is explained in probability space against 100 fixed training rows (average 55.5%);
before 6 Dec the client printed log-odds as percentage points.
- Global (`explain`, on the 986 test purchases): classification is driven by purchase frequency and recent activity
  (`purchase_count_365d`, `purchase_rate`, `spend_365d`, all raising the probability), then margin and discounts;
  longer gaps (`days_since_previous_purchase`, `prior_std_gap_days`) and newer customers (`customer_since_year`) lower
  it. Regression is driven by past spend (`spend_365d`, about 590 EUR average effect; `prior_total_spend`, typical
  order size) and the purchase month (seasonality).
- Per purchase (`client`): the five features that moved the probability (percentage points) and the spend (EUR) most
  from the average prediction, e.g. a new customer is pulled down by having no purchases in the last year.

**Spend range: the open-ended objective** (6 Dec 2026, `regression.interval` in `config.yaml`,
[notebook 05](notebooks/05_spend_range.ipynb)). One expected spend
hides how uncertain it is: spend is right-skewed and the point model's typical error is large (hold-out MAE about
1,260 EUR). For account management, a range is more useful: "this customer will most likely spend between 540 and
5,760 EUR" instead of "2,765 EUR". Goal: a range that holds the real spend for **80%** of returning customers, with
10% falling below it and 10% above, and that adapts to the customer.

- **Two percentile models.** LightGBM with the quantile (pinball) loss, one for the 10th and one for the 90th
  percentile, with `lightgbm_tuned`'s parameters and the same per-fold feature selection and preprocessing as the
  point model, fitted on log(1 + spend). A percentile of the log is the log of the percentile, so they still predict
  spend percentiles in EUR. `train --task regression` assesses and saves them with the point model.
- **Conformal calibration.** Raw quantile models are too narrow: only 66% of real spends fell inside on CV, with 13%
  below and 21% above. Conformalized quantile regression (Romano, Patterson & Candès, NeurIPS 2019) fixes this from
  rows the models did not see: on the out-of-fold predictions, each bound gets a margin so that 10% of real spends
  fall below the lower bound and 10% above the upper one. On the log scale the margins are ratios: from the
  development folds, (1 + lower bound) × 0.76 and (1 + upper bound) × 1.42.
- **Honest check.** On CV, fold *k* is calibrated with margins from earlier folds only. On the hold-out, the margins
  come from the development folds only and the models are fitted on the development rows.

| Spend range (target 80% inside) | Inside | Below | Above | Median width |
|---|---|---|---|---|
| CV, raw (5 folds) | 65.9% | 13.1% | 21.0% | 2,200 EUR |
| CV, calibrated (folds 2-5) | 79.6% | 14.1% | 6.3% | 3,766 EUR |
| Hold-out, raw | 75.1% | 10.8% | 14.0% | 2,459 EUR |
| **Hold-out, calibrated** | **87.4%** | 7.4% | 5.2% | 3,622 EUR |

**Is it better than no model?** The baseline gives every customer the same range, the 10th-90th percentile of past
spends (on CV, of each fold's training rows). Margins in EUR (fixed amounts, the first version) are shown too:

| Range | CV inside | CV median width | Hold-out inside | Hold-out median width |
|---|---|---|---|---|
| Same for everyone | 76.8% | 3,979 EUR | 81.5% | 4,731 EUR |
| Model, margins in EUR | 77.7% | 3,834 EUR | 84.8% | 3,464 EUR |
| **Model, margins as ratios (saved)** | **79.6%** | **3,766 EUR** | 87.4% | 3,622 EUR |

Hold-out, split into thirds by the predicted upper bound:

| Customers | Inside, EUR margins | Inside, ratio margins | Median width, ratio margins | Median real spend |
|---|---|---|---|---|
| small | 89.6% | 88.3% | 1,805 EUR | 381 EUR |
| medium | 87.0% | 88.3% | 3,622 EUR | 1,180 EUR |
| large | 77.9% | 85.7% | 6,969 EUR | 3,347 EUR |

- **Against the baseline:** about as wide on CV and 23% narrower on the hold-out, at higher coverage. The overall width
  barely improves; the gain is that the range **adapts**: a small customer gets about 1,800 EUR, a large one about
  7,000, where the baseline gives everyone the same 4,700.
- **Ratio margins over EUR margins:** a fixed +854 EUR on the upper bound was too much for small customers and too
  little for large ones (78% inside). Ratios suit right-skewed spend: coverage is even across sizes (86-88%), small
  customers get narrower ranges and CV coverage meets the target.
- **Limits:** the hold-out over-covers (87% against 80%, the safe side), the lower bound is exceeded too often on CV
  (14% below against 10%) though not on the hold-out (7%), and the quantile models reuse the point model's parameters
  instead of being tuned for the pinball loss.

**Business meaning:** the ranges are wide (test purchases: median 231 to 4,698 EUR around a median expected spend of
1,836 EUR). A single expected spend is a rough guide, so retention effort should weigh the upper bound (who **could**
be a large spender), not only the point estimate. `predict` writes the ranges to `outputs/spend_intervals.csv`;
`client` prints them, e.g. "Likely range (80% of similar purchases): 540.45 to 5,761.39 EUR" for
`examples/returning_customer.json`.

**Both models together** ([notebook 05](notebooks/05_spend_range.ipynb), with the charts for this section). The
brief's business use: customers unlikely to return get incentives, high spenders get retention / account management.
Mapping the 986 test purchases by the classifier's probability (split at the 0.43 threshold) and the upper spend
bound *if they return* (split at the top quarter, 5,751 EUR):

| Action | Purchases | Mean probability | Median expected spend | Median upper bound |
|---|---|---|---|---|
| Account management (likely to return, high potential) | 246 | 0.80 | 4,041 EUR | 9,452 EUR |
| No extra action (likely to return, lower potential) | 493 | 0.68 | 1,379 EUR | 3,859 EUR |
| Small incentive (unlikely to return, lower potential) | 246 | 0.32 | 576 EUR | 1,695 EUR |
| Strong incentive (unlikely to return, high potential) | 1 | 0.40 | 2,899 EUR | 5,839 EUR |

Potential and loyalty go together: of the 247 purchases in the top quarter of potential, 246 are already predicted
to return, and the customers at risk are mostly small spenders. Incentives for them should be small and cheap; the
most valuable effort is keeping the frequent, high-spending customers who already return.

### Next steps

1. **Report:** metric choice and interpretation (why F1, why a threshold below 0.5, what precision and recall mean
   for incentive spending); business meaning of the spend range and the action map (notebook 05); the negative results
   (selection, voting, model families, customer history, preprocessing grid, regression limits in notebook 07) as one
   finding: about 0.75 F1 and 1,935 EUR RMSE are what the information supports. Peer-reviewed sources only.
2. **Kaggle:** submit the current `outputs/submission.csv` (tuned XGBoost at 0.43, not scored yet).
3. **Before delivery** (target 15 Dec for the full early-delivery bonus): final `train` for both tasks, `predict`,
   re-run notebooks 03-07, then a clean clone running every command of this README in order (`uv sync`, tests,
   `train`, `predict`, `client`, `explain`, notebooks), build `Group12_ETAI_2627.zip`, commit and push.
4. **Defense:** every member can explain every file, including `src/evaluate.py` and notebooks 03-07.

### Known issues

| # | Issue | Fix |
|---|---|---|
| R1 | Every `train` run prints the hold-out score, so it can drift into choices | Choose models, features and the threshold from CV only |
| R2 | `compare` sorts every regression metric ascending: correct for RMSE/MAE, backwards for R² | Store a direction per metric |
| R3 | Scores use raw spend; delivered spend is clipped at 0 and rounded | Score the clipped values, or measure the difference |

### Decisions on the former open questions (6 Dec 2026)

1. **Coherence:** spend is predicted **only for purchases the classifier says will return** (0 EUR otherwise, in
   `predict` and `client`). The two outputs can then never disagree: every row of `regression_predictions.csv` is a
   predicted returner, and no predicted non-returner gets a spend. Probability × spend was not adopted: it mixes two
   questions (will they return, how much if they do) into one number that matches neither target. The potential of
   customers predicted not to return is still shown where it helps decisions: notebook 05 maps every test purchase
   by probability and spend range.
2. **Customer's past outcomes as a feature:** tested in notebook 03 with an as-of, per-fold step (no leakage). Real
   signal, but already carried by `purchase_rate` and the gap features (Spearman 0.89); no gain, so not added.
3. **Client input:** stays a JSON file, now validated with clear messages. The open-ended part is the spend range
   (notebook 05) instead of a UI.

### Coding rules

- Only the libraries the brief allows: scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, LIME,
  imbalanced-learn, TensorFlow, Keras, PyTorch. No AutoML-style tools.
- No leakage: nothing in `prepare()` may use other test rows; nothing learned may sit outside the `Pipeline`.
- Every command must run on a fresh clone; run the tests before pushing.
- Keep code small and explainable.
- A new dependency goes into both `pyproject.toml` and `requirements.txt` with the same pin.
- Update the status in readme if you change anything
