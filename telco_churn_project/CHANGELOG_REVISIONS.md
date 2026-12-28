# Revision Changelog — Standardization of Phases 1–5

This document records the changes made while reviewing the original project and completing the reproducible Phase 5 model-validation workflow. Original notebooks and model artifacts are retained under `archive/` for traceability; the files under `notebooks/` are the canonical execution path.

## Project-wide changes

- Established one canonical sequence of five notebooks with consistent names and project-root path resolution.
- Added a reusable source package under `src/telco_churn/` instead of duplicating data-cleaning, feature-engineering, and preprocessing logic across notebooks.
- Added a single pinned `requirements.txt` covering every dependency used by Phases 1–5, including XGBoost, LightGBM, CatBoost, plotting, Jupyter, and testing.
- Added automated tests under `tests/` for data cleaning, feature engineering, and end-to-end inference.
- Added a `.gitignore` for Python caches, notebook checkpoints, and local environments.
- Replaced the old root README with a run guide, project map, current model results, inference instructions, and explicit limitations.
- Added this change log and a dedicated Phase 5 report.
- Preserved historical notebooks, models, and old processed-data files in `archive/` rather than deleting them.

## Phase 1 — Data Loading, Cleaning & Audit

### Changes

- Centralized raw loading and cleaning in `src/telco_churn/data.py`.
- Kept `TotalCharges` as text until blank values and malformed nonblank values could be distinguished. Nonblank, nonnumeric values now raise an error instead of being silently coerced and imputed.
- Verified that the 11 blank `TotalCharges` values occur only for zero-tenure customers. Only those values are set to `0.0`; missing charges for customers with positive tenure stop the workflow for investigation.
- Added validation for required columns, unique/non-null `customerID`, valid target labels, numeric ranges, categorical levels, and bidirectional phone/internet service consistency. The validator rejects malformed nonblank `TotalCharges` even when called before cleaning.
- Added an audit JSON containing the row/column counts, missingness before/after imputation, consistency violations, churn prevalence, tenure range, and SHA-256 hash of the raw source file.
- Retained all 7,043 records; no records were dropped.

### Why

Missing-value treatment is now based on a verified domain rule, not a generic mean/median imputation. The raw-file hash and audit report make it possible to confirm which source file produced the cleaned dataset.

### Current output

- `Data/Processed/telco_customer_churn_cleaned.csv`
- `reports/phase1_data_audit.json`

## Phase 2 — Exploratory Data Analysis

### Changes

- Rebuilt the supervised EDA so churn-group comparisons, category churn rates, association tests, and the high-risk segment are calculated on the training partition only.
- Kept full-dataset feature distributions and overall target prevalence as descriptive dataset summaries; they are not used to select or tune a model.
- Used churn **rates** within categories rather than raw churn counts, avoiding the error of equating large segment size with high risk.
- Used point-biserial correlation for numeric features against the binary target.
- Used bias-corrected Cramér's V for nominal categorical features and applied Benjamini–Hochberg false-discovery-rate correction across the association tests.
- Kept IQR outlier detection descriptive; no valid customer was automatically removed as an outlier.
- Recomputed the four-condition segment on the training partition: 906 customers, 581 churners, and approximately 64.13% churn rate, compared with approximately 26.54% for all training customers.
- Reworded interpretations to distinguish association from causation and to avoid statements that imply tenure or contract type has been proven to cause retention.
- Added explicit plot colors to avoid a Seaborn/Matplotlib color-cycle compatibility error in the tested environment.

### Why

This preserves the original exploratory questions while avoiding test-set-driven feature selection and causal overinterpretation. The association tests also account for the fact that many features are being tested at once.

### Current outputs

- `reports/phase2_association_summary.csv`
- `reports/phase2_segment_summary.csv`
- `reports/phase2_outlier_summary.csv`

## Phase 3 — Feature Engineering & Preprocessing

### Changes

- Created the fixed stratified 80/20 split before feature engineering and preprocessing. The split uses `random_state=42` and `stratify=y`.
- Saved raw predictor splits as well as engineered feature splits and labels. Added a customer-level split manifest so membership can be audited.
- Centralized row-wise feature generation in `src/telco_churn/features.py`.
- Kept 19 original predictors and six engineered analysis features:
  - `ActiveServiceCount`
  - `IsNewCustomer`
  - `AvgMonthlyCharges`
  - `ChargeDiscrepancy`
  - `HasTechProtection`
  - `TenureGroup`
- Replaced the ambiguous service-count name with `ActiveServiceCount` and explicitly documented its nine indicator components. Phone service, multiple lines, internet access, and internet add-ons are counted as distinct active indicators; it is not a financial or contractual bundle count.
- Preserved structural missingness in `AvgMonthlyCharges` and `ChargeDiscrepancy` for zero-tenure customers until the imputer is fitted on training data.
- Documented that `IsNewCustomer` is largely redundant with `tenure` and applies to only 11 rows in this dataset.
- Documented that `ChargeDiscrepancy` is a cross-sectional difference, not evidence of a recent price increase.
- Built a reusable `ColumnTransformer` factory. Numeric imputation, structural-missing handling, and one-hot encoding are fitted inside each CV fold. Scaling is enabled for Logistic Regression and not for tree-based models.
- Added an encoded-feature-name report and retained the preprocessing preview as a diagnostic only; the preview transformer is not reused as a model's fitted preprocessor.

### Why

The split now precedes any modeling transformations, and all learned preprocessing remains fold-local. The raw split files also support an end-to-end inference parity check.

### Current outputs

- `Data/Processed/X_train_raw.csv`, `X_test_raw.csv`
- `Data/Processed/X_train_fe.csv`, `X_test_fe.csv`
- `Data/Processed/y_train.csv`, `y_test.csv`
- `Data/Processed/split_manifest.csv`
- `reports/phase3_encoded_feature_names.csv`

## Phase 4 — Model Exploration & Benchmarking

### Changes

- Rebuilt the benchmark to use the same five stratified folds and training rows for all six candidates: Logistic Regression, Random Forest, Extra Trees, XGBoost, LightGBM, and CatBoost.
- Embedded preprocessing in each model pipeline so each fold fits its own imputer, scaler (where needed), and encoder.
- Corrected the Logistic Regression comparison to scale numeric predictors. Tree models continue to use unscaled numeric inputs.
- Kept class-imbalance handling explicit: balanced class weights for supported estimators and the negative/positive class ratio for XGBoost.
- Used Average Precision as the primary model-ranking metric. ROC-AUC and Brier Score are secondary diagnostics; Accuracy is not used as the primary selection metric because the target is imbalanced.
- Stored per-fold and summary results. Error bars in the benchmark plot show fold standard deviation, not confidence intervals.
- Added `CatBoostClassifierAdapter` to provide the current scikit-learn estimator-tag protocol required by scikit-learn 1.8 while delegating training and prediction to CatBoost 1.2.8. The final inference model remains a native CatBoost classifier.
- Documented that CatBoost is benchmarked with one-hot encoded categories here; native CatBoost categorical handling has not been compared.
- Explicitly kept the test split out of Phase 4.

### Current benchmark result

| Model | Mean CV AP | Fold SD |
|---|---:|---:|
| CatBoost | 0.66863 | 0.02070 |
| XGBoost | 0.66578 | 0.02476 |
| Logistic Regression (scaled) | 0.66205 | 0.01451 |
| LightGBM | 0.65230 | 0.02794 |
| Random Forest | 0.64256 | 0.02768 |
| Extra Trees | 0.62103 | 0.03039 |

### Why

The revised comparison is more defensible because it applies the same folds and fold-local preprocessing to all candidates. The small CatBoost/XGBoost gap is reported without overstating statistical certainty.

### Current outputs

- `models/phase4_cv_model_comparison.csv`
- `models/phase4_cv_fold_metrics.csv`
- `reports/phase4_model_benchmark.png`

## Phase 5 — Model Validation, Ablation, Calibration & Packaging

### Changes

- Recompared the original CatBoost configuration, historically tuned CatBoost, and scaled Logistic Regression on identical folds.
- Confirmed that historical hyperparameter tuning did not improve mean CV AP over the original CatBoost configuration.
- Ran a five-way feature-ablation study using the same model configuration and folds.
- Applied a one-standard-error **parsimony heuristic**: select the smallest feature set whose mean AP is within one estimated standard error of the best set. This selects the 19 original predictors, rather than claiming the 19-feature set had the numerically highest mean AP. The 23-feature set without the two financial engineered fields had a slightly higher mean AP (0.67062 versus 0.66973), but the difference is small relative to fold variability.
- Generated OOF predictions for the selected feature set and selected a provisional raw probability threshold by maximizing F2 on training OOF scores. The chosen raw threshold is 0.30.
- Fitted Platt scaling on training OOF scores and saved the equivalent calibrated threshold (approximately 0.14152). Calibration is reported separately from ranking; AP and ROC-AUC remain unchanged under the monotonic calibration mapping.
- Evaluated the frozen model and operating points on the historical test split. Because that split had already been inspected in the earlier project, the metrics are labelled revalidation/consistency evidence rather than pristine external validation.
- Built `TelcoChurnPredictor`, an end-to-end inference wrapper that accepts the 19 original raw fields, validates input values and service consistency, transforms features, predicts with CatBoost, calibrates the probability, and applies the calibrated threshold.
- Added an inference parity check in the notebook and automated tests for the final model artifact.

### Current test revalidation

- AP: 0.66537
- ROC-AUC: 0.84606
- Raw Brier Score: 0.16318; calibrated: 0.13508
- Raw Log Loss: 0.48322; calibrated: 0.41440
- Raw ECE: 0.14115; calibrated: 0.01457
- At raw threshold 0.30: Precision 44.16%, Recall 90.91%, TN=605, FP=430, FN=34, TP=340.

### Why

This phase now separates ranking quality, probability calibration, and classification policy. It also makes the inference input contract explicit and avoids presenting a high-recall threshold as an economic optimum.

### Current outputs

- `models/final_churn_predictor.joblib`
- `models/final_preprocessor.joblib`
- `models/final_catboost_model.cbm`
- `models/phase5_model_metadata.json`
- `models/phase5_*.csv`
- `reports/phase5_threshold_tradeoff.png`
- `reports/phase5_calibration_curve.png`

## Automated verification

The following checks passed in the tested environment:

- All five canonical notebooks executed from top to bottom (each notebook was executed independently in a fresh kernel).
- `pytest -q`: 7 tests passed.
- The final joblib predictor loaded in a fresh Python process and returned finite two-class probabilities summing to one.
- The wrapper's predictions matched the saved notebook predictions on the same held-out rows.
- The predictor accepts a zero-tenure row with blank `TotalCharges` by applying the documented zero-charge rule, and rejects unknown categories.

## What has deliberately not been claimed or changed

- No causal effects have been established. EDA associations, model importance, and SHAP explain patterns, not causes.
- No production forecasting claim is made because the dataset has no event timestamps, observation windows, or churn prediction horizon.
- No business-optimal threshold has been selected because campaign capacity, contact cost, retention uplift, and customer value have not been supplied.
- No original raw data was edited. Historical notebooks and models were archived rather than deleted.
