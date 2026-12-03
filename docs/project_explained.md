# The project explained simply

1. Validate the customer table, including unique customer_id values.
2. Join customer attributes to purchase records.
3. Clean the combined raw fields, using rules for both purchase and customer data.
4. Create engineered features from those cleaned values.
5. Validate engineered features, checking for infinity and invalid ranges.
6. Run learned preprocessing, including imputation, encoding and scaling.

Reviewed against the code, configuration and local data on 3 December 2026.

## 1. What the project does

This project helps a wholesaler understand what a customer might do after a purchase. It answers two questions:

1. **Will the customer buy again in the next 90 days?** A classification model gives a probability and a yes/no decision.
2. **How much will they spend if they return?** A regression model estimates their next 90 days of spending in euros.

The two models work together. The client interface shows a spend estimate only when the classifier predicts a return; otherwise it shows zero. For example, with the current threshold of **0.41**, a return probability of 0.60 produces a “returns” decision and allows the spend prediction through.

That spend is a **conditional estimate for a returning customer**. The displayed value is not a probability-weighted estimate across all possible outcomes. This distinction matters when using the result for sales forecasts.

## 2. The data going in

The project reads three main CSV files:

- `data/train.csv`: 6,534 purchase occasions, with targets used for learning.
- `data/test.csv`: 986 purchase occasions to predict.
- `data/clientes.csv`: customer attributes attached using `customer_id`.

Each row represents a purchase occasion, so one customer can appear more than once. Inputs describe the current purchase, previous purchases, recent spending and purchase frequency. The customer table adds country/region, commercial region and the year the customer relationship began.

The targets are `repeat_purchase_90d` and `spend_next_90d`. Both targets and the identifier columns are excluded from model inputs. The raw purchase date is excluded too, after it has supplied a month feature and the dates needed for validation.

In the raw training file, 3,654 rows have a positive return label. Of those, 3,425 have a recorded spend target. Non-returners have no spend target. The regression route keeps rows with known spend, which in the current data means returners with an observed amount. It does not reconstruct the missing amounts.

## 3. How a purchase moves through the pipeline

```text
Purchase records + customer table
                 |
       Clean invalid values
                 |
 Join customer information and create features
                 |
 Select features -> fill missing values -> encode/scale
                 |
       Return model + spend model
                 |
   Return probability -> threshold -> yes/no
                 |
      Yes: estimated spend | No: zero
```

### Cleaning

`diagnosis.yaml` defines the cleaning rules, and `src/cleaning.py` applies them. The pipeline replaces large placeholder values with missing values, repairs known sign errors in two historical spending fields, removes invalid values by marking them missing, and repairs selected inconsistencies. It also recomputes historical mean purchase value from total spend and purchase count.

Cleaning follows this order:

| Step                        | What happens                                                                                 | Example                                                                                                                                 |
| --------------------------- | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Remove placeholders      | Very large values used as error codes become missing (`NaN`).                                | Values ≥ 100 million in `prior_mean_purchase_value` or `spend_365d`.                                                                    |
| 2. Repair known sign errors | Negative values in two specific historical fields become positive.                           | `spend_365d = -500` becomes `500`. This applies only to `prior_mean_purchase_value` and `spend_365d`, identified as having sign errors. |
| 3. Check allowed ranges     | Values outside their allowed range become missing.                                           | Negative shipping costs or a purchase-line count below 1.                                                                               |
| 4. Check consistency        | Selected contradictions between fields cause unreliable values to become missing.            | Annual spend exceeding total historical spend makes annual spend missing.                                                               |
| 5. Rebuild historical mean  | Historical average purchase value is recalculated whenever prior purchase count is positive. | €1,000 across 5 previous purchases gives a mean of €200.                                                                                |

The order matters: known sign errors are repaired before range checks, so those values can be recovered instead of discarded. Cleaning does not add missing-value indicator columns; numeric preprocessing adds those later when filling missing values.

Some consistency rules only report a problem; they do not repair it. The rules therefore distinguish between an issue the project knows how to fix and one it only detects.

Training removes rows whose raw input features are all missing. Prediction preserves input rows so every purchase can receive an answer. Cleaning operates on each purchase independently and does not learn statistics from the prediction batch.

### Customer information and new features

`src/features.py` joins customer information and creates 11 features:

- **Customer stage and season:** first-purchase flag and purchase month.
- **Purchase timing:** time since the last purchase relative to the usual gap, and historical purchases per day of customer tenure.
- **Recent activity:** 90-day spend compared with an average quarter of annual spend, and the share of annual purchases made in the last 90 days.
- **Current basket:** purchase value relative to the customer's usual value, margin rate, discount rate, value per line and shipping rate.

Ratios with zero denominators become missing rather than infinite. The later imputation step handles them. These features use the supplied purchase history fields; the pipeline does not build a customer's history by reading other test rows.

### Feature selection

The model does not automatically keep every available column. Inside each training fold, a random forest probe checks how much its score gets worse when each feature is shuffled. A large deterioration suggests the feature is useful.

Features must beat both a minimum usefulness threshold and the `random_noise` reference column. For highly correlated numerical features, the selector keeps the strongest member of the group. Classification usefulness is measured with ROC-AUC; regression usefulness is measured with RMSE. Reports show which features survive consistently across folds.

#### How the selector works

The probe is a random forest regardless of the final model being trained. Classification and regression use separate probes and select separate feature sets. The current probe has 100 trees and a minimum of 5 samples per leaf.

Within each outer training fold, selection follows these steps:

1. Split that fold's training rows into five shuffled inner folds. Fit the probe, including its preprocessing, on four parts and assess it on the remaining part.
2. Shuffle each raw feature twice on the inner validation rows and measure the deterioration in score. Average the importance measurements across the five inner folds and two shuffles.
3. Keep features whose importance is strictly greater than the cutoff below. If none pass, retain the single highest-ranked feature as a fallback.
4. Group the surviving numeric features by absolute Spearman correlation using complete-linkage clustering. Keep the highest-importance member of each group. This correlation filter does not apply to categorical columns.

Selection operates on original and engineered columns before the final encoding and missing-value indicators are created. The probe evaluates those columns through its own preprocessing, so shuffling a raw column also affects the representations derived from it. The selected columns then pass through the final model's preprocessing.

#### Selection thresholds

| Task / check | Current rule | Meaning |
|---|---|---|
| Classification importance | Importance must exceed `max(random_noise importance, 0)` | Shuffling a retained feature must reduce ROC-AUC by more than the cutoff. |
| Regression importance | Importance must exceed `max(random_noise importance, 5)` | Shuffling a retained feature must increase RMSE by more than the cutoff, measured in euros. |
| Numeric redundancy | Absolute Spearman correlation threshold of 0.90, with complete-linkage clustering | Keep the strongest feature in each correlated group. |

These are feature-selection thresholds. The **0.41 return-probability threshold** is a separate setting used to turn classification probabilities into decisions. The selection cutoff is a usefulness rule, not a statistical significance test.

#### How many features are selected?

Running only the selectors on all usable training rows with the configuration and local files reviewed on 3 December 2026 gave:

| Task | Candidate columns | Selected columns | Measured noise importance | Effective importance cutoff |
|---|---:|---:|---:|---:|
| Classification | 49 | **30** | Approximately −0.000497 ROC-AUC points | 0 ROC-AUC points |
| Regression | 49 | **19** | Approximately −€1.84 in RMSE deterioration | €5 in RMSE deterioration |

These counts describe selection for a final refit on all usable rows. Each validation fold can retain a different number because it learns selection from its own training rows. One-hot encoding and missing-value indicators can subsequently increase the number of inputs received by the estimator.

The existing local classifier artifact inspected during this review is older, from run `20261124_145511`: it has 39 input columns and no feature-selection step. The 30/19 counts above describe the reviewed configuration; they do not describe that saved classifier. Computing the counts did not retrain or overwrite either final model.

#### Is the same selector appropriate for every model?

It is a reasonable shared starting point, but it does not guarantee the best feature subset for every algorithm:

- **Probe dependence:** a random forest can favor nonlinear relationships and interactions. Logistic regression or Ridge may benefit from a different subset, and other tree algorithms may also rank features differently.
- **Correlated inputs:** related features can share predictive information, reducing their individual permutation importance. Removing correlated columns can also discard useful complementary information.
- **Metric mismatch:** classification selection uses ROC-AUC, while the final model is selected primarily using F1. A feature useful for one metric may matter less for the other.
- **Temporal mismatch:** the selector's inner folds are shuffled, while outer evaluation and deployment are time-based. Time-ordered inner folds with a calendar gap would better match the intended use.

The practical next step is to compare **selection versus no selection for each model** on identical temporal development folds. Model-specific selection should be adopted where it improves those results. Keep the holdout reserved for final assessment.

### Filling gaps and preparing values

The default numerical preparation fills missing values with the training median, adds missing-value indicators and applies robust scaling. Categorical gaps become `missing`, and categories are converted into numbers.

Classification currently uses ordinal encoding; regression overrides this with one-hot encoding. Rare categories are grouped using a minimum frequency of 20. Unseen categories are handled by the encoders. Alternative imputers, scalers and encoders are configurable.

Feature selection and learned preprocessing are fitted using each fold's training rows, then saved with the estimator. This prevents validation rows from determining imputation values or category mappings.

## 4. How models are compared and trained

### Test on later purchases

The most recent 20% of usable purchase rows become a holdout. Development data ends **more than 90 days before** that holdout starts, keeping training target windows away from future evaluation purchases. Five expanding, time-ordered folds apply the same calendar gap within development data.

With the current files and settings, classification has 5,024 development rows and 1,294 holdout rows. Regression has 2,656 development rows and 692 holdout rows after keeping known spend targets. Rows in the gap are excluded from development assessment but can be used in the final refit.

#### How the holdout is made

1. Prepare usable purchase rows and sort them by `purchase_date`.
2. Reserve the latest 20% of rows as the holdout. This is a percentage of purchases, not a percentage of the calendar timeline.
3. Find the earliest holdout purchase date. Development rows must have dates **strictly earlier than that date minus 90 days**.

For example, if the holdout starts on **1 October**, development purchases must be dated **before 3 July**. Purchases from 3 July up to the holdout boundary are excluded from this assessment. The strict comparison means a purchase exactly 90 days before the boundary is excluded too.

```text
Earlier purchases                                      Later purchases
[ Development data ] [ Excluded calendar gap ] [ Holdout: latest 20% ]
```

Development and holdout contain **different purchase rows**. The same customer can appear in both through different purchase occasions, because the split is based on time rather than customer groups. The gap prevents the development purchases' 90-day target windows from reaching into the holdout period.

The holdout boundary is determined on the prepared purchase data before regression filters out missing spend targets. Both tasks therefore share the same holdout date boundary, although they have different row counts.

#### How the five validation folds work

The holdout stays outside cross-validation. Inside development data, each task's rows are already ordered by purchase date. `TimeCalendarSplit` divides them into six consecutive blocks, each containing approximately one-sixth of the rows. The last block receives any remainder. The first block provides initial training history; blocks 2–6 are the five validation blocks.

| Fold | Earlier blocks eligible for training | Validation block |
|---|---|---|
| 1 | Block 1 | Block 2 |
| 2 | Blocks 1–2 | Block 3 |
| 3 | Blocks 1–3 | Block 4 |
| 4 | Blocks 1–4 | Block 5 |
| 5 | Blocks 1–5 | Block 6 |

“Eligible” means the blocks are considered first; the 90-day gap then removes their most recent rows. In every fold, a training purchase must be **more than 90 days before the first purchase in that fold's validation block**. The excluded gap can cross block boundaries, because blocks are based on row counts while the gap is based on calendar days.

Each fold trains a fresh copy of the pipeline on its own training rows, including feature selection, imputation, encoding, scaling and the estimator. It then scores predictions on that fold's validation rows. The fitted estimator is not carried forward to the next fold; the next fold starts again with a larger historical training set.

A purchase used for validation in an early fold can become a training example in a later fold, once it is sufficiently far in the past. This is intentional: it simulates repeatedly training on available history and predicting a later period. No purchase is used for both training and validation within the same fold.

The measured sizes for the reviewed data and configuration are:

| Fold | Classification training | Classification validation | Regression training | Regression validation |
|---|---:|---:|---:|---:|
| 1 | 750 | 837 | 382 | 442 |
| 2 | 1,511 | 837 | 813 | 442 |
| 3 | 2,347 | 837 | 1,225 | 442 |
| 4 | 3,185 | 837 | 1,674 | 442 |
| 5 | 3,936 | 839 | 2,090 | 446 |

Regression constructs its six blocks after retaining known spend targets, so its fold date boundaries need not match classification's. Validation blocks have similar row counts but can span different lengths of time. The pipeline reports per-fold scores and their mean and standard deviation to show performance and variation across periods. Classification comparison additionally pools validation predictions to select each candidate's best F1 threshold.

These are the **outer assessment folds**. Feature selection separately uses five shuffled inner folds within each outer training set, as described above; those inner folds currently do not enforce a temporal gap.

#### Holdout evaluation versus the final saved model

After settings are chosen using development folds, `train` fits the configured pipeline on development data and evaluates it on the unseen holdout. Repeatedly choosing settings after inspecting holdout results would compromise its independence.

After that evaluation, the pipeline fits again on **all usable training-file rows**, including the holdout and gap rows, and saves this final model. The reported holdout score belongs to the development-trained model. It is not a separate evaluation of the final refitted artifact. Neither stage uses the external `test.csv` targets, which are unavailable.

The commands have different jobs:

- **`compare`** evaluates configured algorithms and simple baselines on development folds.
- **`experiment`** compares combinations of preprocessing settings on identical development splits. The current grid has 24 combinations per selected model. It saves results and records failed combinations.
- **`tune`** uses Optuna to search model parameters, with 40 trials by default. It prints parameters for manual transfer into the configuration.
- **`train`** evaluates the configured model and baseline, scores the holdout, then refits on all usable training rows and saves the result.

Comparison and tuning do not automatically change the selected model in `config.yaml`. Currently, the selected classifier is **random forest**, and the selected regressor is **tuned LightGBM**.

### Algorithms and scores

Classification includes logistic regression, random forest, histogram gradient boosting, XGBoost, LightGBM and CatBoost, plus tuned variants and a soft-voting option. Regression includes Ridge and the same five tree-based algorithm families, with tuned and alternative-loss variants.

The classification baseline predicts that everyone returns. Models are compared primarily by **F1 at a threshold chosen from pooled validation predictions**. Precision, recall, accuracy and ROC-AUC are also reported. The deployed threshold remains the value explicitly configured and saved with the model.

The regression baseline predicts the training mean spend. **RMSE** is the main selection metric, with MAE and R² also reported. These scores apply to rows with observed spend, not the complete population after classification gating. Evaluation uses raw regression predictions; inference additionally clips negative amounts to zero and rounds to cents.

Comparison tables include variation across folds, training-versus-validation gaps, runtime and a corrected paired t-test against the leading model. Treat the statistical comparisons as supporting evidence: there are only five temporal folds, and model and threshold selection also use these results.

### Hyperparameter tuning

Tuning searches for better model settings, called **hyperparameters**: for example, the number of trees in a random forest or the maximum depth of each tree. `src/tuning.py` uses Optuna, with search ranges defined under `tuning.spaces` in `config.yaml`.

The process is:

1. Select one task and model.
2. Score its currently configured parameters as a baseline, separately from the search trials. Parameters outside the search space keep their configured values.
3. Run **40 trials by default**. Each trial proposes values from the configured integer, continuous or categorical ranges. Some continuous ranges use a logarithmic scale. Optuna's seeded TPE sampler uses completed trials to guide later proposals.
4. Evaluate every proposed combination using the same five time-ordered development folds, with 90-day gaps. **The holdout is not used.**
5. Save a ranked CSV of trials, scores, parameter values and recorded diagnostics. Print the best parameters and their score alongside the configured baseline's score.

| Task | Tuning objective | How it is calculated |
|---|---|---|
| Classification | Maximize F1 | Pool predictions from the five validation blocks, search thresholds from 0.05 to 0.95 in steps of 0.01, and use the highest pooled F1 for that trial. |
| Regression | Minimize RMSE | Average the five validation-fold RMSE values in euros. |

For classification, each trial therefore searches model parameters and selects a decision threshold from its validation predictions. The best trial's threshold is saved in the trial CSV; it does not automatically replace `classification.threshold`. The reported best-trial score is somewhat optimistic because the same development predictions help choose the winning trial and, for classification, its threshold.

The current search spaces cover:

| Model | Settings searched |
|---|---|
| Random forest | Number of trees, minimum samples per leaf, maximum depth and features considered per split |
| XGBoost | Number of trees, learning rate, maximum depth, minimum child weight, row/column sampling fractions and L2 regularization |
| LightGBM | Number of trees, learning rate, number of leaves, minimum child samples, column sampling fraction and L2 regularization |

Example commands:

```bash
python main.py tune --task classification --model random_forest
python main.py tune --task regression --model lightgbm --trials 60
```

The command requires the model name to appear in both the task's model entries and `tuning.spaces`. The currently selected regression model, `lightgbm_tuned`, has no matching search-space entry, so use **`--model lightgbm` explicitly** with the reviewed configuration.

Tuning searches final-estimator parameters. Preprocessing combinations are evaluated separately with `experiment`; feature-selection settings are not included in this parameter search. Each outer fold still fits its own selector, but cached selection can be reused across trials because it does not depend on the final estimator's parameters. The cache must be invalidated after relevant selector/preprocessor code changes.

Tuning **does not update `config.yaml` or save a final trained model**. After reviewing whether the winning trial improves on the configured baseline:

1. Copy the chosen parameters into a model entry, optionally using an alias such as `lightgbm_tuned` with `type: lightgbm`.
2. Check the candidate using `compare` on development folds.
3. Set the selected model and, for classification, the chosen probability threshold in the configuration.
4. Run `train` for final holdout assessment and the all-data refit.

Comparing a tuned candidate again on the same development folds confirms its configured behavior but does not provide an independent performance estimate. Reserve the holdout for assessment after choices are frozen.

### Searching preprocessing choices

**Encoders, scalers and imputers are reasonable choices to tune**, because their usefulness depends on the model. Scaling is particularly relevant to logistic regression and Ridge, while most tree models are much less sensitive to it. Encoding changes how a model represents categorical relationships, and imputation changes how missing information is represented.

The current project manages preprocessing and estimator tuning through separate searches:

| Command | What it searches | What stays fixed |
|---|---|---|
| `experiment` | Scaler, numeric imputer, categorical imputer and encoder | Estimator hyperparameters and feature-selection settings |
| `tune` | Estimator hyperparameters; classification also selects a probability threshold | Preprocessing and feature-selection settings |

The configured preprocessing grid contains **24 combinations per selected model**:

| Component | Candidates | Number of choices |
|---|---|---:|
| Scaler | None, standard, robust | 3 |
| Numeric imputer | Median, mean | 2 |
| Categorical imputer | Constant `missing`, most frequent | 2 |
| Encoder | One-hot, ordinal | 2 |

That gives `3 × 2 × 2 × 2 = 24` combinations, or 120 outer-fold fits per model with five folds. The current task-specific preprocessing is always included as a reference and duplicates are removed; the total could therefore change if that reference or the candidate lists change. By default, `experiment` evaluates the task's selected model; `--models` can specify multiple configured model names.

```bash
python main.py experiment --task classification --models logistic_regression random_forest
python main.py experiment --task regression --models ridge lightgbm
```

Both searches use temporal development folds with 90-day gaps and leave the holdout out. Imputation values, scaling statistics and category mappings are learned separately from each fold's training rows. Neither command automatically applies the winning preprocessing configuration.

There is an important detail in `src/experiments.py`: **the feature selector's probe keeps the current configured preprocessing**, while the preprocessing after selection varies between candidates. Within a fold, candidates therefore use the same selected columns. This makes the comparison controlled and allows cached selection to be reused, but does not measure how a different probe preprocessing choice might change feature selection. After applying a new preprocessing configuration, ordinary comparison, tuning or training uses that configuration for the selector too, so the selected set can change.

Classification also has a scoring difference between commands. `experiment` ranks candidates by mean fold F1 at the **configured threshold**, whereas `tune` maximizes pooled validation F1 at each trial's **best threshold**. The resulting rankings answer slightly different questions and are not directly interchangeable.

#### Separate versus joint tuning

A joint Optuna search could choose compatible preprocessing components and estimator parameters together. It may discover interactions missed by separate searches, but increases the search space and computation. Changing the selector's preprocessing can also require fitting new feature selectors rather than reusing the existing cached results.

The existing separate approach is reasonable for this project. A practical development-only workflow is:

1. Compare preprocessing choices for each promising model.
2. Apply the chosen preprocessing settings manually, using task-specific overrides where appropriate.
3. Tune that model's hyperparameters.
4. Recheck a few promising preprocessing alternatives with the tuned model, because their relative performance may change.
5. Freeze preprocessing, selection, model parameters and the classification threshold before assessing the holdout.

Use a consistent classification threshold-scoring policy across these comparisons. Any iterative or joint search still selects on development data; its winning development score should not be presented as an independent performance estimate.

## 5. Using the trained pipeline

Run commands from the repository root after installing the project's dependencies:

```bash
python main.py train --task classification
python main.py train --task regression
python main.py predict
python main.py client --input examples/new_customer.json
python main.py client --input examples/returning_customer.json
```

Training saves `models/classifier.joblib` and `models/regressor.joblib`. Each artifact contains its fitted pipeline, input feature names, configuration snapshot, run identifier and classification threshold where applicable. Prediction loads these artifacts without retraining or reading the training CSV.

Batch prediction produces:

- `outputs/submission.csv`: an ID and binary return decision for every test purchase.
- `outputs/regression_predictions.csv`: an ID, positive return decision and spend estimate for purchases predicted to return.

The client command reads one purchase from JSON and prints its probability, decision, gated spend and leading SHAP factors. It rejects unknown fields. If the prior purchase count is omitted, it assumes a first purchase and supplies zeros for selected history fields. Other missing inputs are left for preprocessing. Returning-customer history must be provided in the record; the interface does not retrieve it from training purchases.

`explain --task classification` and `explain --task regression` generate global importance CSVs and SHAP beeswarm plots. Encoded category contributions and missing-value indicators are grouped back into their source features. SHAP describes how the fitted model arrived at a prediction; it does not establish that changing a feature will cause a customer to return.

Training also writes a score history and detailed run reports. Tests cover preprocessing, tuning, comparison, prediction consistency, client behavior and explanation additivity for selected stand-in models.

## 6. Areas to improve

These are recommendations from reviewing the current implementation, not changes made by this document.

1. **Make inner feature selection time-aware — high priority.** The outer validation has a 90-day gap, but `FeatureSelector` uses shuffled `KFold` internally. Future rows within an outer training block can therefore help rank features for earlier rows in that block. Pass dates into selection and use time-ordered, gapped inner folds. The outer validation remains separate, but the inner procedure should match deployment conditions more closely.

2. **Evaluate the two models together — high priority.** Current spend metrics assess the regressor on observed returner spending. Add an evaluation of final gated predictions over a common holdout, including lost spend when the classifier misses a returner. For an all-customer spend metric, first confirm that missing spend for a true non-returner means zero; keep genuinely unknown returner spend missing. Report new and returning customers separately.

3. **Clarify the spend output — high priority.** The client calls its gated amount “expected spend,” although it is a conditional prediction controlled by a yes/no decision. Label it clearly. If business forecasting is required, separately evaluate a probability-weighted estimate, `return probability × conditional spend`, together with probability calibration.

4. **Protect the holdout and threshold selection — high priority.** Every `train` invocation scores the holdout, so repeatedly changing settings after reading those scores would turn it into another development set. Freeze choices before final assessment. Thresholds chosen and scored on the same pooled validation predictions are optimistic; use nested temporal assessment or a separate threshold-selection period when an unbiased development estimate is needed.

5. **Validate input structure explicitly — high priority.** The customer join can multiply purchases if customer keys are duplicated. The current customer file has no duplicate keys, but the code should enforce a many-to-one join and check row counts. Validate dates, required fields and target values too. Missing prior count currently means “new customer,” which can silently misclassify incomplete returning-customer input. Add clear errors for empty folds or folds lacking both classes.

6. **Make explanation support match model support — medium priority.** Training supports more estimators than SHAP currently explains. The explanation code uses `TreeExplainer`, rejects voting models, and has no dedicated linear-model path. Some boosting classifiers explain raw margins rather than probability, and log-target regressors are explained on the log scale while output labels still say euros. Check additivity against each model's actual explained output, label units correctly and add suitable explainers or explicit capability checks.

7. **Tie results and caches to their exact source — medium priority.** Artifacts store configuration, but lack data hashes, a code revision and dependency metadata. Existing local score history predates this review and uses settings different from the current configuration; it is not evidence of current performance. Version the artifacts and include source fingerprints in reports and cache invalidation. The code currently instructs users to delete the cache after selector/preprocessor edits.

8. **Improve operational consistency — medium priority.** Add `--config` support to `predict`, `client` and `explain`, which currently load the default file. Give the client an explicit input schema so it can run without loading `test.csv` for column names and types. Use unique report names containing the task as well as a timestamp, and create both export parent directories independently for configurable output paths.

9. **Extend targeted validation and business reporting — medium priority.** Add tests for temporal boundaries, duplicate customer joins, malformed records and explanation units across supported models. Report calibration, confusion matrices, high-spend errors and performance over time. Prediction intervals and monitoring for changes in customer behavior would make the tool more useful beyond the assignment.

10. **Assess tuning and threshold selection independently — high priority.** The best of many tuning trials tends to look better on the development folds that selected it. Classification also chooses its threshold on the same pooled validation predictions used to score it. Use nested temporal validation when an unbiased development estimate is required: choose parameters and thresholds inside each outer training set, then score them on its later outer validation block. Alternatively, reserve a separate chronological threshold-selection period with appropriate 90-day gaps. Keep the final holdout untouched until all choices are frozen; repeating `compare` on the same folds is not independent confirmation.

11. **Make tuned settings easier to apply correctly — medium priority.** Resolve tuning spaces through a model entry's underlying `type`, so aliases such as `lightgbm_tuned` can be tuned without a duplicate search-space entry. Export a reviewable candidate configuration containing the chosen parameters and classification threshold together, reducing manual copying errors. Retain the configured baseline when the best searched trial does not improve on it, and record which settings were chosen before final training.

12. **Evaluate preprocessing and selection alongside model parameters — medium priority.** The current workflow searches these choices in separate stages. Compare selection versus no selection for each algorithm and consider a limited joint or iterative search over compatible preprocessing, feature-selection settings and estimator parameters. Use identical temporal development splits, a fixed search budget and an appropriate nested assessment if reporting search-independent scores. More trials alone do not guarantee better future performance.

13. **Align preprocessing-search and tuning scores — medium priority.** Classification `experiment` ranks mean fold F1 at the configured threshold, while `tune` ranks pooled F1 after optimizing a threshold for each trial. Adopt a consistent policy for both commands, covering threshold selection and whether fold scores are averaged or predictions pooled. State the policy in saved results. This makes preprocessing and estimator comparisons easier to interpret while retaining independent final assessment.

14. **Make the selector/preprocessing interaction explicit — medium priority.** Preprocessing experiments currently freeze the selector's probe preprocessing, but applying the winning configuration can change the selector during later runs. Keep the controlled experiment as a useful diagnostic, then re-evaluate the complete pipeline under the proposed settings on development folds. If a joint search is introduced, define whether probe preprocessing changes with each candidate and account for the additional selection cost.

### Scope of this review

This explanation was checked against `main.py`, the `src/` modules, configuration files, test code, project requirements and local CSVs. A lightweight data/split check confirmed the counts above and non-empty default validation folds. The feature selectors were also fitted on all usable training rows to measure the selected-feature counts; this fits their random forest probes but does not train or save the final estimators. Full model searches, final-model retraining and the automated test suite were not run for this documentation review. At the time of inspection, a local classifier artifact existed, but a regressor artifact was absent; both training commands are needed to create a current pair before batch/client use. The project already provides a separate [detailed training walkthrough](training_pipeline.md).

## 7. Pipeline feature table

| Feature                          | What it does                                                                   | Current implementation / location                              |
| -------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| Return classification            | Predicts a return within 90 days                                               | `repeat_purchase_90d`; selected random forest                  |
| Spend regression                 | Predicts spending conditional on return                                        | `spend_next_90d`; selected tuned LightGBM                      |
| Configurable workflow            | Controls paths, validation, preparation, models and searches                   | `config.yaml`; cleaning rules in `diagnosis.yaml`              |
| Purchase and customer inputs     | Loads CSV purchases and joins customer attributes                              | `src/data.py`, `src/features.py`                               |
| Rule-based cleaning              | Handles placeholders, sign errors, invalid ranges and selected inconsistencies | `src/cleaning.py`; other rules are diagnostic only             |
| Empty training-row removal       | Removes rows with no raw input features                                        | Training only; prediction preserves rows                       |
| Engineered features              | Adds 11 timing, activity, customer-stage and basket features                   | `src/features.py`                                              |
| Target and ID exclusion          | Removes both targets and identifiers from model inputs                         | `split_features_target()`                                      |
| Independent purchase preparation | Uses each purchase's supplied history without aggregating other test rows      | Shared `prepare()` path                                        |
| Feature selection | Uses random forest permutation importance, a noise reference and correlation groups | Five shuffled inner folds, two shuffles; measured full-data counts: 30 classification / 19 regression out of 49 candidates |
| Feature-selection thresholds | Requires importance above both noise and a minimum effect; removes numeric redundancy | Classification: > max(noise, 0 ROC-AUC); regression: > max(noise, €5 RMSE); absolute Spearman correlation threshold 0.90 |
| Missing-value handling           | Imputes numeric/category gaps; adds numeric missingness flags                  | `src/preprocessing.py`                                         |
| Category encoding                | Handles rare and unseen categories                                             | Ordinal classification; one-hot regression                     |
| Numeric scaling                  | Supports several configurable transformations                                  | Robust scaling currently selected                              |
| Temporal holdout                 | Reserves the latest 20% of usable purchase rows                                | 90-day calendar gap before holdout                             |
| Temporal cross-validation        | Evaluates on later purchases in five expanding folds                           | `TimeCalendarSplit`; 90-day gaps                               |
| Simple baselines                 | Checks improvement over feature-free predictions                               | Always-return classifier; mean-spend regressor                 |
| Algorithm comparison             | Compares six base algorithms per task plus variants                            | `compare`; development data only                               |
| Preprocessing experiments        | Compares 24 configured combinations per selected model                         | `experiment`; checkpoints successes and failures               |
| Hyperparameter tuning | Searches configurable estimator parameters on five gapped development folds | `tune`; seeded Optuna TPE, default 40 trials; pooled threshold-optimized F1 or mean RMSE |
| Tuning results and adoption | Saves ranked trials and compares against configured parameters | CSV output; manually apply parameters and classification threshold before `train`; model aliases currently need matching search-space names |
| Classification threshold search  | Finds F1-maximizing validation thresholds                                      | Grid 0.05–0.95; saved operational threshold currently 0.41     |
| Classification metrics           | Reports F1, precision, recall, accuracy and ROC-AUC                            | `src/evaluate.py`                                              |
| Regression metrics               | Reports RMSE, MAE and R² on known spend targets                                | RMSE selects the model                                         |
| Comparison diagnostics           | Reports fold variation, score gaps, runtime and corrected paired tests         | `compare`; interpret tests cautiously                          |
| Alternative model strategies     | Supports soft voting and spend-loss/log-target variants                        | Optional configured candidates                                 |
| Final model training             | Evaluates selected settings, then learns from all usable training rows         | `train --task ...`                                             |
| Saved inference artifacts        | Stores fitted preparation/model, configuration, features and threshold         | Joblib files in `models/`                                      |
| Cached pipeline steps            | Reuses fitted feature selection and preprocessing                              | `outputs/cache`; manual invalidation after relevant code edits |
| Batch export                     | Produces Kaggle labels and spend rows for predicted returners                  | `predict`                                                      |
| Coherent spend policy            | Shows zero for negative decisions; clips spend to non-negative cents           | `main.py`, `src/inference.py`                                  |
| Single-purchase interface        | Accepts JSON for new or returning customers                                    | `client --input ...`; history supplied by caller               |
| Global explanations              | Saves feature importance and beeswarm plots                                    | `explain --task ...`; supported tree models                    |
| Individual explanations          | Prints leading feature contributions for one purchase                          | Client SHAP; spend explained for positive decisions            |
| Run records                      | Saves score history, fold metrics and selection reports                        | `src/results.py`, `outputs/`                                   |
| Automated checks                 | Covers preparation, experiments, tuning and core routes                        | `tests/`; not executed in this review                          |
| Exploration notebooks            | Supports data auditing and feature-selection investigation                     | `notebooks/01_data_audit.ipynb`, `02_feature_selection.ipynb`  |
