# Report writing and improvement plan

Reviewed on 10 December 2026 against the LaTeX report sources, README, `docs/`, configuration, Python implementation, tests, notebook source and saved outputs. This is a writing review, not a new model assessment: models were not retrained, notebooks were not rerun and the test suite was not executed. The compiled PDF was not visually reviewed. Existing edits to the introduction were left untouched.

## Main assessment

The report currently explains the data preparation and modelling process much more fully than it demonstrates the results. The largest remaining task is to turn the existing experimental evidence into a clear argument for the final pipelines. Results, explainability, limitations, abstract and conclusion are still largely placeholders. Deployment is substantially written but needs final execution evidence. More experimentation is a lower priority than completing and reconciling this evidence.

The grading brief assigns 45% to classification and regression optimisation and another 15% to explainability and the additional objective. Give those sections the most attention. The implemented spend intervals are already a substantial additional contribution; they deserve a proper evaluation rather than another proposed extension.

| Priority | Section | Main action |
|---|---|---|
| Essential | Results and Discussion | Populate comparisons, explain model choices, quantify effects of experiments and discuss errors. |
| Essential | Explainability and Additional Analysis | Explain both final models globally and locally; report spend-interval results and limitations. |
| Essential | Evidence consistency | Resolve unsupported experiment descriptions, outdated documentation and result provenance. |
| Essential | Limitations and Future Improvements | Write the actual limitations, especially holdout reuse, calibration timing and conditional spend. |
| Essential | References | Add relevant peer-reviewed sources and in-text citations; the bibliography is currently only comments. |
| High | Deployment and Reproducibility | Confirm the complete final workflow and distinguish saved outputs from newly verified execution. |
| High | Appendix | Supply experiment details, feature formulas, boundaries and final configuration. |
| High | Introduction, Abstract and Conclusion | Finish and polish after the results are settled. |
| Final pass | Presentation | Remove drafting labels, fill title-page details, rebuild and inspect the PDF. |

## 1. Results and Discussion — the largest writing gap

File: [Report/Chapters/Results.tex](Report/Chapters/Results.tex). Every subsection still contains a completion prompt, and both tables contain placeholder values.

### 1.1 Cleaning and feature-selection outcomes

Keep the cleaning summary short because the data chapter already reports 65 excluded training rows and 418 changed training values. Refer back to that chapter instead of repeating its full narrative. Add any remaining diagnostic violations and explain why they were not automatically repaired; `diagnosis.yaml` distinguishes diagnostic checks from rules that actually change values.

Write a task-specific selection summary from the 6 December run reports:

| Outcome | Classification | Regression |
|---|---|---|
| Candidate features | 60 | 60 |
| Retained in folds 1–5 | 15, 25, 31, 22, 38 | 7, 19, 23, 24, 25 |
| Retained in final full-data fit | 40 | 25 |
| Retained in every development fold | 5 | 3 |
| `random_noise` retained in development folds | 0/5 | 0/5 |

Explain that different subsets reflect different training periods and tasks. A feature absent from a fold can still be selected by the final fit on all data. Selection importance comes from a random forest probe; it is not the final estimator's SHAP importance. Do not copy the older 49-feature or 29/19-feature summaries as the current result.

Evidence: [classification run](outputs/run_20261206_154758.txt), [regression run](outputs/run_20261206_154805.txt), [selection implementation](src/selection.py).

### 1.2 Classification comparison and final choice

Replace the three-row skeleton with the baseline and all six initial algorithms, followed by tuned candidates and soft voting. The brief requires at least five classification algorithms. Use [comparison_classification.csv](outputs/comparison_classification.csv).

Label the score columns carefully:

- `f1` and `f1_std` are mean and sample standard deviation across folds at the configured threshold, currently 0.43.
- `f1_at_best` is F1 on pooled validation predictions at that candidate's chosen threshold.
- These are different summaries. Do not attach `f1_std` to pooled threshold-optimised F1 as though they describe the same statistic. Recompute fold scores at the candidate threshold if that variation is needed.

Explain why tuned XGBoost was selected even though soft voting ranks first by pooled optimised F1: soft voting reaches about 0.7548 versus XGBoost's 0.7519, while XGBoost has a much smaller recorded train–validation F1 gap, approximately 0.018 versus 0.086. Explain the tradeoff and the uncertainty; a smaller gap alone does not establish better future generalisation. The CSV's `p_vs_best` compares each candidate against the table leader, soft voting, not against the chosen XGBoost model.

Use the following as recorded headline evidence, explicitly dated to the saved runs rather than presented as a fresh rerun:

| Metric | Tuned XGBoost | Baseline |
|---|---|---|
| Development mean F1 at 0.43 | 0.752 ± 0.017 | 0.712 |
| Holdout F1 | 0.787 | 0.753 |
| Holdout precision / recall | 0.756 / 0.821 | Add only if verified |
| Holdout ROC-AUC | 0.811 | Add only if verified |

State that the holdout contains 1,294 purchase occasions. Interpret false positives and false negatives in the retention context. F1 is the competition objective, but threshold 0.43 is not proven to maximise business profit or minimise incentive cost.

### 1.3 Regression comparison and final choice

Include the mean-spend baseline, the six initial algorithms, tuned alternatives and a compact summary of alternative losses. The brief requires at least four regression algorithms. Use [comparison_regression.csv](outputs/comparison_regression.csv).

Explain the tradeoff: tuned LightGBM has the best recorded mean RMSE, approximately EUR 1,935, while Gamma and Tweedie have slightly lower MAE in the comparison file. Select using the declared primary metric, rather than suggesting the chosen model wins every metric.

| Metric | Tuned LightGBM | Baseline |
|---|---|---|
| Development RMSE | EUR 1,935 ± 182 | EUR 2,472 |
| Development MAE / R² | EUR 1,244 / 0.336 | EUR 1,636 / −0.050 |
| Holdout RMSE | EUR 2,540 | EUR 3,289 |
| Holdout MAE / R² | EUR 1,258 / 0.396 | Add only if verified |

State that holdout regression uses 692 observed spend labels from actual returners, independently of the classifier's decision. These are conditional regression results, not an evaluation of the combined delivered spend predictions. The recorded RMSE reduction is about 22% on development and 23% on holdout.

### 1.4 Effects of preprocessing, features, tuning and rejected alternatives

The methodology describes many experiments but currently sends readers to an empty Results chapter. For each experiment, write: question → controlled comparison → score change and variation → decision. A compact decision table will work better than a long chronological diary.

Cover these existing lines of investigation:

- Preprocessing: 24 combinations for each of three configurations per task, 72 per task and 144 across both tasks. Explain why ordinal classification and one-hot regression were retained, and whether differences were meaningful. The current summary files contain 72 rows each.
- Selection versus all features: report tuned-model comparisons and selection stability. Selection is not shown to provide a large universal accuracy gain; discuss compactness and task/model dependence.
- Engineering expansion from 11 to 22 features: quantify its measured effect and identify the pipeline version used.
- Optuna: show initial versus tuned scores, search budgets, selected settings and whether the selected trial improved on its starting configuration.
- Other classifier families and voting: discuss whether diversity translated into better predictions, using [notebook 04](notebooks/04_model_families.ipynb). Its code cells currently have no saved outputs; retain/export the evidence needed to substantiate its narrative.
- Historical outcome features: explain their delayed availability and why they were not adopted, using [notebook 03](notebooks/03_customer_history.ipynb).
- Isolation Forest removal: explain why retaining unusual but valid purchases performed at least as well, using [notebook 06](notebooks/06_outliers.ipynb).
- Regression losses, complexity, trimming/capping, separate high-spender models, recency weights and ensembles: summarise the useful negative findings from [notebook 07](notebooks/07_regression_limits.ipynb).

Keep earlier experiments clearly labelled with their corresponding feature set, estimator and scoring policy. The report already acknowledges that earlier regression experiments scored raw predictions, whereas current evaluation clips negative predictions and rounds to cents. Do not silently combine these as an identical assessment.

Avoid claiming the experiments prove an information ceiling of 0.75 F1 or EUR 1,935 RMSE. They show that the tested alternatives did not materially improve the current development results.

### 1.5 Holdout and error analysis

Add a classification confusion matrix and a regression actual-versus-predicted or residual plot if the corresponding assessment predictions are available or can be regenerated. Existing text summaries alone are insufficient to construct these plots. Do not calculate assessment errors from the final full-data models, which have already trained on holdout labels.

Discuss the disproportionate squared error from high spenders and compare target distributions across periods. The baseline's worsening RMSE supports distribution shift as one contributor; it does not prove that overfitting is absent. Likewise, trees' difficulty extrapolating should be described for the tested models rather than as an absolute rule about every boosted regressor.

Where feasible, report first-purchase versus history-bearing purchase performance, with sample sizes. This split differs from customers unseen in training: a customer's later purchase can have history while the customer remains unseen by the fitted model. If these analyses are not performed, list them as future work instead of implying they were measured.

### 1.6 Kaggle and business interpretation

Record the final submitted file, producing model runs, threshold, submission date and verified public score. The README says the current tuned-XGBoost submission at 0.43 is not yet scored. Earlier scores around 0.809 must remain attributed to the actual earlier submissions.

The saved exports currently contain 986 classification rows and 739 spend/interval rows. These counts match the deployment chapter, but do not prove which code revision produced the files. Preserve submission evidence before claiming final competition performance.

Frame retention actions as possible applications. Prediction and SHAP do not establish which incentive changes purchasing behaviour or yields a positive return on investment.

## 2. Explainability and Additional Analysis — write the evidence and interpretation

File: [Report/Chapters/Explainability.tex](Report/Chapters/Explainability.tex). All four subsections are placeholders.

### 2.1 Method, population and units

Describe the actual route in [src/explain.py](src/explain.py): saved selection and preprocessing, TreeExplainer, then summation of one-hot levels and missingness contributions into source features. Engineered features remain their own named features; contributions are not all mapped back into original CSV columns.

The current classifier path explicitly explains probability using a seeded sample of up to 100 training background rows. Contributions are probability points, not XGBoost raw log-odds. The final untransformed LightGBM point regressor is explained in euros. Alternative log-target regressors would be explained on the inner model's log scale by the current implementation, despite generic euro labels; do not extend the final-model explanation claim to every supported training configuration. Voting is explicitly unsupported by this explainer, and linear models have no dedicated explanation route.

Global explanations generated by `explain` use all 986 test purchases, including regression explanations for purchases that the classifier would reject. State that population and distinguish it from the 739 exported spend predictions. Explanations on unlabelled test data describe model behaviour, not test accuracy.

### 2.2 Global explanations of both models

Include the existing [classification beeswarm](outputs/shap_classification_beeswarm.png) and [regression beeswarm](outputs/shap_regression_beeswarm.png), after checking that they correspond to the final artifacts. Explain three to five patterns per task and their limits.

Use the CSV evidence rather than copying the older README narrative:

- Classification: `purchase_count_365d`, `purchase_rate` and `spend_365d` lead the saved mean absolute contributions; the first has mean absolute SHAP about 0.0819, or 8.19 percentage points.
- Regression: `spend_180_365d` leads at approximately EUR 374.78, followed by `spend_365d` at EUR 315.73 and `prior_total_spend` at EUR 254.99. The README's statement that `spend_365d` leads with about EUR 590 does not match the saved CSV.

Evidence: [classification SHAP CSV](outputs/shap_classification_global.csv), [regression SHAP CSV](outputs/shap_regression_global.csv). Their filenames do not encode a producing run, so establish provenance before presenting them as definitive final explanations.

Explain that mean absolute contribution measures magnitude, not direction. A Spearman association between feature values and SHAP contributions is a summary, not a monotonic law. In particular, a numeric purchase-month correlation is insufficient evidence of seasonality. Correlated and derived historical variables can share attribution, and none of these relationships demonstrates causation.

### 2.3 Individual explanations

Run the new- and returning-customer examples with the final model pair and include concise output tables or screenshots. Report probability, threshold, decision, conditional spend and interval where applicable, together with the strongest positive and negative contributions.

Include a positive classification example to demonstrate the regressor locally. If both supplied examples do not cover the needed cases, add an explicitly identified real purchase example rather than inventing output. Explain that zero delivered spend for a negative decision is caused by gating; it is not a regressor estimate of zero. If showing only five contributions, include the remainder or say that the five alone do not reconstruct the prediction.

### 2.4 Additional contribution: adaptive spend intervals

Use the implemented spend-range extension as the main additional objective. Its method is already described in Methodology §3.9.2; put its measured results and business discussion here to avoid duplicating the method.

Report target 80% coverage, lower/upper miss rates and median width. From the saved regression run:

| Assessment | Coverage | Below lower | Above upper | Median width |
|---|---|---|---|---|
| Development, raw, folds 1–5 | 65.9% | 13.1% | 21.0% | EUR 2,200 |
| Development, adjusted, folds 2–5 | 79.6% | 14.1% | 6.3% | EUR 3,766 |
| Holdout, raw | 75.1% | 10.8% | 14.0% | EUR 2,459 |
| Holdout, adjusted | 87.4% | 7.4% | 5.2% | EUR 3,622 |

Explain that development summaries average fold statistics and use different fold sets before and after calibration. Compare like-for-like rows when making a direct improvement claim. The earlier-fold calibration also has an outcome-availability issue already acknowledged in the methodology: preceding validation rows can still have unclosed 90-day windows at the next assessment date. The 79.6% result needs that qualification.

Add the fixed training-quantile interval baseline and the small/medium/large group comparison from [notebook 05](notebooks/05_spend_range.ipynb), verifying each value. Discuss adaptivity and the coverage–width tradeoff: 87.4% holdout coverage exceeds the nominal target, with potentially costly wide ranges. A nominal 80% interval is not a guaranteed 80% probability statement for each customer.

The implementation uses empirical one-sided residual quantiles from out-of-fold predictions. Explain that design, temporal dependence, drift and lack of an explicit finite-sample quantile correction before making any claim of formal conformal coverage guarantees. Intervals describe spend conditional on returning with an observed label; they do not include uncertainty about whether a return occurs.

The notebook's action map estimates conditional potential even for predicted non-returners, whereas the required batch interface exports spend only for predicted returners. Make that distinction explicit. Its top-quartile cutoff is a descriptive analysis of the test cohort, not a threshold used to generate the required independent per-row predictions. Suggested incentive sizes remain business hypotheses requiring costs and intervention evidence.

## 3. Limitations and Future Improvements — replace generic prompts

File: [Report/Chapters/Limitations.tex](Report/Chapters/Limitations.tex).

Write about these concrete limitations, stating what is confirmed and what remains uncertain:

1. **Holdout reuse.** Methodology explicitly says several configurations were assessed on it. Introduction and README still describe it as separate from every choice. Retain the honest qualification: these are later-period assessment results with limited independence after reuse. Further reruns cannot restore that independence.
2. **Development selection optimism.** Model comparisons, preprocessing, tuning and threshold choice repeatedly use the same five folds. Threshold-optimised pooled F1 is a selection score. Five correlated folds and many comparisons also limit interpretation of corrected t-tests; non-significance is not proof of equivalence.
3. **Inner selection design.** Shuffled inner `KFold` ranks features inside each outer training set. Outer validation is excluded, but the inner ranking does not reproduce deployment chronology or enforce label maturity. The forest probe can also favour features suitable for forests over another estimator.
4. **Missing spend labels.** There are 229 raw positive labels without spend, reduced to 196 after empty-row removal. Regression uses the 3,425 observed labels. Missingness may be selective; performance on this population may not generalise to every returning customer.
5. **Customer dependence and drift.** Repeated purchases from the same customers and overlapping outcome windows create dependence. Excluding IDs does not eliminate customer-specific information in histories. Report observed distribution differences, and acknowledge uncertainty for genuinely new customers and later business conditions.
6. **Information availability.** Supplied histories and the customer snapshot cannot be fully audited against underlying transactions or historical attribute versions. The target observation cutoff is not independently established by the repository.
7. **Combined spend quality.** The regressor's scores exclude classifier mistakes. A false negative suppresses potentially substantial spend. The displayed gated conditional amount is also different from probability-weighted expected spend, `p(return) × conditional spend`.
8. **Intervals and explanations.** Cover calibration timing, empirical coverage under temporal drift, width, the conditional population, correlated attribution and supported explanation configurations.
9. **Operational scope.** The client requires supplied customer history and currently treats missing prior purchase count as a first purchase. It is a local CLI, with no demonstrated production monitoring, automated history retrieval or measured retention impact.

Fill the prioritised-improvements table with specific work and a verification method: date-aware inner selection; calibration using only mature outcomes; combined spend evaluation on a shared holdout population; calibration/subgroup monitoring; and artifact provenance. Mark these as proposed work where not implemented. Avoid making a large new modelling programme a prerequisite to finishing the report.

For responsible use, explain human review of incentive decisions, customer-data minimisation and access controls, and checking performance across relevant customer groups where sample sizes allow. Do not claim fairness or regulatory compliance was evaluated.

## 4. Methodology — good coverage, but reconcile evidence

File: [Report/Chapters/methodology.tex](Report/Chapters/methodology.tex).

- **Trace experiments to executable evidence.** The text claims random forest proximity imputation, five-dataset MICE, Isolation Forest/Local Outlier Factor anomaly-score features, two additional 24-trial searches and an earlier-fold threshold procedure. I could not locate matching implementations in the inspected `src/` modules or notebook cell sources. Restore the relevant scripts/notebooks, configurations and results if these were performed elsewhere, or remove/reframe the claims. They should not be written as completed experiments based on narrative alone. The guidelines require all decision-making code in the deliverable.
- **Separate selection and assessment.** Keep the existing distinction between configured-threshold fold scores and pooled threshold optimisation. Current `experiment` also computes and ranks by `f1_at_best`; the older explanation in `docs/project_explained.md` says otherwise.
- **Explain preprocessing evidence precisely.** The selector's probe preprocessing is frozen during a preprocessing grid. Applying the winner can change the selector in later ordinary runs; say whether the complete final pipeline was rechecked after adoption.
- **Keep boundary details reproducible.** The common initial holdout starts on 17 June 2023; task-specific regression filtering happens afterward. Keep strict 90-day exclusion and task-specific development-fold dates explicit. Put full boundaries in the appendix.
- **Support the final choice with Results.** Every paragraph saying “results are presented in Section 4” needs a corresponding result or a narrower method description. Use LaTeX labels rather than hard-coded section numbers.

## 5. Data chapter — refine rather than expand

File: [Report/Chapters/Body.tex](Report/Chapters/Body.tex). This is one of the most complete chapters. Preserve its treatment of the observation unit, missing spend versus zero, history availability, join validation and 22 engineered features.

Add or clarify only where useful:

- A brief duplicate-audit outcome: unique purchase IDs, empty-row duplicates, customer-key uniqueness and whether any non-empty duplicates remain. Do not imply generic deduplication occurs if the code only removes feature-empty training rows.
- A compact raw-to-cleaned missingness table and the most consequential remaining diagnostic violations, with full counts in the appendix.
- The distinction between customers unseen in training and first recorded purchases, especially when discussing the 22 test-only customers and their later purchases.
- The target-observation-window assumption: the 98-day train/test gap supports label maturity relative to test start, but is not independent proof of how source labels were constructed.

The total of 60 candidate features is consistent with the code: 35 supplied purchase predictors, three joined attributes and 22 engineered features. Keep that count consistent elsewhere.

## 6. Deployment and Reproducibility — finish verification and provenance

File: [Report/Chapters/Deployment.tex](Report/Chapters/Deployment.tex). The structure, commands, output schemas and saved row counts are already useful.

- Preserve the distinction between tests using small temporary models and verification of the full final configuration. The report records 31 passing tests with one optimisation test excluded; this review did not rerun or independently confirm that claim. Supply the test command, date and exclusion reason.
- Run and record a clean-environment final workflow: install, train both tasks, predict, run both client examples and explain both tasks. Confirm the current version on Windows if claiming Windows reproducibility; an older Windows result is historical evidence.
- At review time, `models/` contains a classifier but no regressor. This is compatible with generated models being ignored, but a fresh clone must train both before inference. Do not imply the complete final model pair is available in this checkout.
- Associate saved predictions, metrics and SHAP figures with exact model runs and a code revision. Add configuration/data identifiers where feasible. Existing run reports do not establish the producing revision for every export.
- Document cache invalidation after selector/preprocessor code changes. A fixed seed does not by itself guarantee bitwise equality across operating systems or dependency versions.
- Keep the practical dependencies clear: batch prediction does not load training data; classifier SHAP does, so the client also needs it for explanations. The client uses `test.csv` as an input schema.
- Note that inference/explanation commands load the default configuration, while development/training commands accept `--config`. Use commands that actually work with the delivered configuration.

For any additional end-to-end spend evaluation, align purchase rows across tasks, use assessment models fitted without holdout labels, preserve unknown returner spend as missing, and explicitly justify assigning zero to true non-returners. Report its population separately from conditional regression scores.

## 7. Introduction, Abstract and Conclusion

### Introduction

File: [Report/Chapters/Introduction.tex](Report/Chapters/Introduction.tex).

- Consolidate repeated definitions of the classification task and shorten the business-use paragraphs.
- Correct spelling such as “retenion”, “priotised”, “decison” and “account-managemen”.
- Explain that F1-driven threshold choice reflects the assignment, while economic optimisation would require intervention costs and outcomes.
- Qualify the claim of independent holdout assessment to agree with the methodology's disclosure of reuse.
- Write the report-organisation paragraph once the chapter structure is final.

### Abstract

File: [Report/Chapters/Absctract.tex](Report/Chapters/Absctract.tex). Write last, around 150–200 words unless the course specifies otherwise: business question, purchase-level data, temporal assessment with 90-day gaps, selected models, headline later-period metrics, adaptive spend intervals and the main limitation. Use only results established in the body and label assessment results appropriately.

### Conclusion

File: [Report/Chapters/Conclusion.tex](Report/Chapters/Conclusion.tex). Answer both prediction questions, quantify improvement over baselines, state how gating ensures coherent outputs and summarise the interval contribution. End with the main limitation and one or two practical next steps. Do not claim deployment readiness, optimal incentive allocation or an irreducible accuracy ceiling without evidence.

## 8. References, appendix and final presentation

[Report/references.bib](Report/references.bib) currently contains comments only, and the report has no substantive source citations. Add a small set of relevant peer-reviewed sources supporting the methods actually used: SHAP, the chosen boosting methods, Optuna/TPE, corrected resampling comparisons and conformalised quantile regression. Verify publication details and cite them where the methods are introduced. The brief requires peer-reviewed sources and discourages textbook explanations of material covered in class; focus citations on actual methodological choices.

Complete the empty parts of [Report/Chapters/appendix.tex](Report/Chapters/appendix.tex):

- Full model/preprocessing comparisons and Optuna ranges, budgets and selected parameters.
- Definitions/formulas for all 22 engineered features, including zero-denominator behaviour.
- Cleaning thresholds, diagnostic-only checks and before/after counts.
- Fold and holdout date ranges, row counts, seed, final configuration and result identifiers.
- Supporting explanations, error cases and interval subgroup results.
- Execution commands and evidence, final output names and Kaggle submission details.

Before delivery, complete authors' names/IDs and the coordinator field in [Report/title.tex](Report/title.tex). Remove the “Report blueprint” title/header, completion instructions and drafting labels such as “WRITTEN BY AI” and “ENTIRE SECTION WRITTEN BY AI” after the authors have reviewed and taken responsibility for the content, following any course disclosure requirements. Replace all placeholder macros and bracketed improvement-table entries. Rebuild the bibliography and report, inspect every page for clipped tables, awkward page breaks and unreadable plots, and confirm the submitted PDF matches the sources.

## 9. Documentation corrections to make alongside the report

The documentation is useful background, but parts describe older pipeline versions. Use current code/configuration for behaviour and identified saved runs for historical results.

| Location | Correction needed |
|---|---|
| `docs/training_pipeline.md` | Replace claims of selected CatBoost regression, threshold 0.5, absent join validation and ungapped development counts with current behaviour. Its 13-fit account also omits the additional interval-model fits. |
| `docs/project_explained.md` | Update the selected random forest/0.41 references, 49-feature counts, earlier final feature counts, old preprocessing-ranking description and recommendations for changes already implemented. |
| `README.md` | Label historical threshold/feature summaries clearly; align the “never used for any choice” holdout claim with actual reuse and update the regression SHAP summary. |
| Notebook conclusions | Replace categorical claims that the information limit is proven or overfitting ruled out with conclusions limited to the tested alternatives. Retain outputs or linked result tables for material claims. |

## Suggested completion order

1. Establish which runs and exports are final; resolve experiment descriptions that lack located code/results.
2. Fill Results from the saved comparisons and run reports; add the model-selection argument and error discussion.
3. Write global/local explainability and spend-interval evaluation using identifiable final artifacts.
4. Write limitations and reconcile holdout, scoring and calibration claims throughout the report and docs.
5. Complete appendix and references; verify the final terminal workflow and preserve submission evidence.
6. Finish the introduction, abstract and conclusion; rebuild and visually inspect the final PDF.

The most valuable improvement is a report in which each final choice has a traceable result, each result names its assessment population, and each limitation is stated without overstating what the experiments establish.
