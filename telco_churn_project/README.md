# Telco Customer Churn Analysis

An end-to-end **Data Analytics and Predictive Modeling** portfolio project using the Telco Customer Churn dataset. The project moves from data quality and exploratory analysis to customer segmentation, churn-risk modeling, and business-oriented retention analysis.

> **Portfolio focus:** Data Analyst / Business Analytics. Predictive modeling is used as an analytical tool; the main emphasis is on turning customer data into interpretable findings and decision support.

## Business context

Customer churn can reduce recurring revenue and increase replacement-acquisition costs. This project investigates customer and service characteristics associated with churn, evaluates how well customers can be ranked by churn risk, and translates model outputs into illustrative retention-planning metrics.

The analysis addresses questions such as:

- Which customer, contract, service, and billing characteristics are associated with churn?
- Which customer segments show elevated observed churn rates?
- How effectively can a model prioritize customers for limited retention capacity?
- How can churn risk be combined with monthly charges to estimate probability-weighted revenue exposure?
- What assumptions and experiments are required before a retention campaign can be considered economically effective?

## Project workflow

| Phase | Notebook | Main work |
|---|---|---|
| 1. Data Loading & Audit | `01_data_loading_and_audit.ipynb` | Load source data, inspect schema and missingness, clean and validate records, create audit outputs. |
| 2. Exploratory Data Analysis | `02_exploratory_data_analysis.ipynb` | Univariate and bivariate analysis, churn rates, associations, segment comparisons, outlier review. |
| 3. Feature Engineering & Preprocessing | `03_feature_engineering_and_preprocessing.ipynb` | Create analytical features, establish a stratified train/test split, prepare fold-safe preprocessing. |
| 4. Model Exploration & Benchmarking | `04_model_exploration_and_benchmarking.ipynb` | Compare candidate classifiers using stratified cross-validation and ranking metrics. |
| 5. Model Validation & Final Evaluation | `05_model_validation_and_final_evaluation.ipynb` | Feature ablation, final CatBoost selection, threshold analysis, Platt calibration, inference packaging. |
| 6. Business Impact & Retention Strategy | `06_business_Impact_analysis_and_retention_strategy.ipynb` | Reproducibility checks, calibration review, lift/gains, risk-value segmentation, revenue-at-risk, campaign scenarios, break-even analysis and recommendations. |

## Selected findings

### Data and customer behavior

- The source dataset contains **7,043 customer records** and 21 original columns.
- The target is `Churn` (`Yes` / `No`).
- The overall churn prevalence is approximately **26.54%**.
- The 11 blank `TotalCharges` values occur for customers with zero tenure and are handled as documented in the data-audit workflow.
- Contract type, tenure, internet/service options and payment method show notable associations with observed churn. These are descriptive associations, not causal effects.

### Predictive model

The selected classifier is the **CatBoost baseline**, using the 19 original input features. A one-standard-error parsimony rule was used in feature ablation to prefer the smaller feature set when its cross-validation score was within one standard error of the best result.

| Evaluation item | Result |
|---|---:|
| Mean cross-validation Average Precision | 0.66973 |
| CV Average Precision standard deviation | 0.02216 |
| Historical test Average Precision | 0.66537 |
| Historical test ROC-AUC | 0.84606 |
| Raw Brier Score | 0.16318 |
| Platt-calibrated Brier Score | 0.13508 |
| Raw Log Loss | 0.48322 |
| Platt-calibrated Log Loss | 0.41440 |

Platt calibration improved probability-based metrics on the historical holdout while preserving ranking metrics. The holdout has previously been inspected during project development, so these results are **historical revalidation**, not a pristine external estimate.

### Operating point

A high-recall operating point was selected using training out-of-fold predictions by maximizing F2:

- Raw CatBoost threshold: **0.30**
- Equivalent calibrated probability threshold: **approximately 0.14152**
- Historical test recall: **90.91%**
- Historical test precision: **44.16%**
- Historical test customers flagged: **54.65%**

Threshold selection is a business trade-off. The selected point favors recall and may create a substantial contact workload; a real operating threshold must also consider campaign capacity, intervention cost, customer economics and the cost of missed churn.

### Business analysis

Phase 6 extends model evaluation into decision support:

- Decile-level churn concentration, cumulative gains and lift.
- Customer segmentation by relative churn risk and monthly-charge proxy.
- Probability-weighted monthly revenue exposure.
- Scenario-based retention campaign economics.
- Break-even and sensitivity analysis.
- Proposed segment-specific retention actions and an A/B testing framework.

Financial outputs are illustrative. `MonthlyCharges` is treated as a recurring-revenue proxy, not contribution margin or verified profit. Campaign effectiveness is assumed in scenarios because the dataset contains no treatment/control campaign outcomes.

## Repository structure

```text
telco_churn_project/
├── Data/
│   ├── Raw/
│   └── Processed/
├── notebooks/
│   ├── 01_data_loading_and_audit.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_feature_engineering_and_preprocessing.ipynb
│   ├── 04_model_exploration_and_benchmarking.ipynb
│   ├── 05_model_validation_and_final_evaluation.ipynb
│   └── 06_business_Impact_analysis_and_retention_strategy.ipynb
├── src/telco_churn/
├── models/
├── reports/
├── tests/
├── telco_churn_pipeline.py
├── requirements.txt
├── .python-version
├── .gitignore
└── README.md
```

## Setup

The repository pins dependencies in `requirements.txt` and specifies the intended Python version in `.python-version`.

```bash
git clone <YOUR_PUBLIC_REPOSITORY_URL>
cd telco_churn_project

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Launch JupyterLab from the repository root:

```bash
jupyter lab
```

Run the six notebooks in numeric order. Some later phases depend on data, model artifacts and outputs generated by earlier phases. Use a fresh kernel for each notebook when validating the workflow.

Run automated tests from the project root:

```bash
pytest -q
```

## Loading the final predictor

The inference artifact is stored at `models/final_churn_predictor.joblib`. Its custom class definition must be importable from `telco_churn_pipeline.py`.

```python
import joblib
import pandas as pd

predictor = joblib.load("models/final_churn_predictor.joblib")

new_customers = pd.read_csv("new_customers.csv")
predictions = predictor.predict_frame(new_customers)

print(predictions.head())
```

The predictor expects the 19 original feature columns. `customerID` is optional and may be retained in the output; `Churn` must not be provided as an input. Review the class implementation and notebook documentation for the exact validation and output contract before integrating it elsewhere.

## Quality assurance status

The repository includes notebook execution outputs, a historical validation summary and automated tests. The project owner has additionally confirmed that all six notebooks were rerun from the beginning successfully after the latest analytical revisions.

The committed QA summary distinguishes recorded automated checks from the owner's latest full-notebook rerun confirmation. Re-run `pytest -q` and the notebooks in a clean environment before relying on the results in another environment or making material code changes.

## Important limitations

1. **Cross-sectional source data:** there are no event timestamps, observation windows or explicit prediction horizon. The model is a retrospective churn classifier, not a validated forward-looking churn forecast.
2. **Historical test-set reuse:** the same holdout has been inspected previously; it is not an untouched external validation cohort.
3. **Association is not causation:** EDA associations and feature importance do not establish causal churn drivers.
4. **Calibration generalization:** calibration performance must be rechecked on fresh, temporally appropriate data.
5. **Financial proxy:** `MonthlyCharges` is not contribution margin, profit or customer lifetime value. Revenue-at-risk figures apply to the analyzed cohort and should not be extrapolated to a full company population without a representative sampling and scaling method.
6. **Campaign effectiveness:** retention success rates in campaign simulations are assumptions, not measured treatment effects. A randomized experiment is required to estimate incremental retention.
7. **Production readiness:** temporal validation, feature-availability controls, monitoring, privacy review and operational testing are required before production use.

## Data source and usage notice

The included Telco Customer Churn data is commonly distributed as an IBM sample dataset through public data repositories. Before publishing this repository publicly, verify the specific source page and its current license/redistribution terms, and retain the source's required attribution. Do not assume that public availability automatically grants redistribution rights. If redistribution is not permitted, remove the raw data from the public repository and provide instructions for obtaining it from the authorized source.

## Contact

Add your preferred professional contact details or portfolio link here before publishing.

