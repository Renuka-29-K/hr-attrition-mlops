# Employee Attrition Intelligence: Reproducible ML + MLOps Case Study

A local-first, leakage-aware employee attrition classification and batch-scoring project built for the Sutherland Associate Manager – Data Analytics / AI & ML Ops practical case study.

> **Responsible-use boundary:** this model is an analytical decision-support prototype for aggregate workforce planning and voluntary, human-led retention conversations. It must not be used to automatically rank, penalise, terminate, deny promotion to, or otherwise make adverse decisions about employees. Any real deployment requires HR/legal review, privacy controls, fairness evaluation, employee transparency, and a validated business process.

## 1. What this repository demonstrates

- Reproducible Python modules rather than a notebook-only submission.
- Data-quality checks and explicit leakage controls.
- Domain-driven feature hypotheses implemented as a scikit-learn transformer.
- Correct separation of ordinal and nominal categorical variables.
- A Logistic Regression baseline and XGBoost comparisons with/without engineered features.
- Stratified cross-validation and a focused randomized hyperparameter search.
- Threshold selection from out-of-fold training predictions, not from the test set.
- Final test evaluation using PR-AUC, ROC-AUC, precision, recall, F1 and confusion matrix.
- SHAP global and local explanations.
- Pre-label drift checks using PSI, KS and Chi-square/Cramér's V, including a controlled income-shift simulation.
- A validated batch inference CLI and Docker image.

## 2. Repository structure

```text
hr-attrition-mlops/
├── src/
│   ├── __init__.py
│   ├── data_audit.py
│   ├── features.py
│   ├── train.py
│   ├── explain_and_monitor.py
│   └── predict.py
├── tests/
│   └── test_features.py
├── data/                         # local only; excluded from Git
│   ├── train.csv
│   └── test.csv
├── artifacts/                    # reports/models generated locally
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

## 3. Dataset facts and controls

The supplied files contain 59,598 training rows and 14,900 test rows, each with 24 columns including `Employee ID` and `Attrition`. The positive class is `Left`. The training positive rate is approximately 47.6%, so the initial model does not need class weighting purely to correct a severe class imbalance. Verify this against the generated audit report rather than assuming it for a new dataset.

`Employee ID` is retained only to identify scored records. It is excluded from all model inputs because an identifier can let a model memorise row/order artefacts without learning a transferable HR relationship. The provided test labels are held back from model selection, feature ablation, tuning and threshold selection. They are used once for the final offline metric report. Do not use `test.csv` as an unlabeled production feed in this demo without acknowledging that it contains labels.

No raw CSVs or ZIPs should be committed. The `.gitignore` excludes them. The dataset's provenance and real-world representativeness should be verified before operational use; public benchmark data may be synthetic or constructed and should not be treated as a representative workforce sample.

## 4. Setup

Use Python 3.11 in a virtual environment.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the provided `train.csv` and `test.csv` in `data/`. Keep the filenames as shown.

## 5. Run the project locally

```powershell
# 1) Data audit
python -m src.data_audit --train data/train.csv --test data/test.csv

# 2) Unit tests
python -m pytest -q

# 3) Train, compare, tune and evaluate
python -m src.train --train data/train.csv --test data/test.csv --folds 5 --trials 15

# 4) SHAP explanations and drift reports
python -m src.explain_and_monitor --train data/train.csv --test data/test.csv --sample 2000

# 5) Batch inference (writes ID, probability and risk flag)
python -m src.predict --input data/test.csv --output artifacts/predictions_cli.csv
```

The training search may take several minutes depending on CPU/RAM. For a quick smoke test, use `--folds 3 --trials 2`; use the full 5-fold/15-trial run for the final assessment evidence. Run commands from the repository root. The training module saves the fitted pipeline to `artifacts/attrition_pipeline.joblib`.

## 6. Feature engineering: hypotheses, not assumed truths

Five candidate features are generated. Each is an observable proxy, not a causal construct:

1. `promotions_per_company_year`: promotions divided by years at company (minimum denominator 1). Hypothesis: promotion velocity may carry information beyond raw tenure. It is not time since last promotion.
2. `early_tenure_flag`: whether years at company is three or fewer. Hypothesis: early-tenure attrition may differ from later tenure. Three years is an initial operational boundary, not a universal HR truth.
3. `overtime_poor_wlb`: overtime combined with Poor/Fair work-life balance. Hypothesis: a workload/wellbeing interaction may be more informative than either field alone.
4. `income_to_role_level_median`: employee monthly income divided by the median for the same Job Role + Job Level. Hypothesis: relative pay position may matter more than absolute income. The median is learned inside each training fold, preventing validation leakage; unseen groups fall back to the fold's global median.
5. `tenure_without_promotion_proxy`: years at company divided by promotions + 1. Hypothesis: longer tenure with fewer promotions may signal a career-progression pattern. It is not a true measure of promotion stagnation.

The code compares XGBoost with raw fields against XGBoost with engineered fields. Keep features only if validation evidence supports their incremental value and the feature is available at scoring time. `Years at Company` and `Company Tenure` have distinct names and ranges; their exact business definitions are not established by the supplied schema, so they are not treated as interchangeable.

## 7. Encoding and leakage decisions

- Ordered scales (e.g. Work-Life Balance Poor → Fair → Good → Excellent) use explicit ordinal mappings.
- Unordered labels (e.g. Job Role, Gender, Marital Status) use one-hot encoding; arbitrary numeric ordering would invent relationships.
- Numeric values are median-imputed and scaled. Scaling is particularly useful for Logistic Regression; it is not essential to tree splits but keeps preprocessing consistent.
- All preprocessing is inside the model pipeline and therefore refitted within each CV fold.
- The target and employee identifier are removed before training.
- No target-derived feature, test-fitted statistic or post-outcome field is used.

## 8. Validation, tuning and decision threshold

The split is stratified because the target is binary and the class ratio should remain reasonably consistent across folds. The Logistic Regression baseline provides a simple, interpretable reference. XGBoost is evaluated both with and without engineered features. RandomizedSearchCV then explores a bounded set of tree depth, learning rate, estimator count, sampling and regularisation values; PR-AUC (average precision) is the search objective because it evaluates precision/recall ranking quality.

The model's default 0.50 probability threshold is not assumed to be the right operational choice. The script generates out-of-fold training probabilities and selects the highest-recall threshold that maintains at least 0.70 precision, if such a threshold exists. If it does not, it selects the maximum-F1 threshold and records that fact. The 0.70 precision floor is a proposed operating constraint for this exercise, not a validated business requirement; it should be agreed with HR stakeholders using the relative cost of missed cases and unnecessary outreach.

The test set is not used to pick the model, features, hyperparameters or threshold. Its metrics are reported only after those choices are frozen. Read `artifacts/training_report.json` for the actual run results. Do not quote metrics from a smoke test as final results.
### Final test results

The final tuned XGBoost model achieved the following results on the untouched test set:

| Metric | Result |
|---|---:|
| PR-AUC | 0.8419 |
| ROC-AUC | 0.8531 |
| Precision | 0.6970 |
| Recall | 0.8383 |
| F1-score | 0.7611 |
| Decision threshold | 0.4048 |

The threshold was selected using out-of-fold training predictions to target at least 0.70 precision while maximising recall. On the untouched test set, precision was approximately 0.697, slightly below that target. This illustrates why threshold constraints must be validated on unseen data.

The test confusion matrix (TN, FP, FN, TP) was:

| | Predicted Stayed | Predicted Left |
|---|---:|---:|
| Actual Stayed | 5,305 | 2,563 |
| Actual Left | 1,137 | 5,895 |

## 9. Explainability

`explain_and_monitor.py` writes:

- `artifacts/shap_global_top10.csv`: mean absolute SHAP importance across up to 2,000 sampled training records.
- `artifacts/shap_local_examples.json`: top three feature contributions
  by absolute SHAP impact for three high-scoring test examples,
  keyed by Employee ID.

SHAP values explain how model features contributed to a particular model output relative to the explainer's baseline. They do not establish why an employee may leave, prove causation, or justify an employment action. Review explanations for proxy discrimination, unstable patterns and implausible relationships. Do not expose identifiable employee-level explanations to unauthorised users.
### Local explanation findings

Three high-scoring test examples were selected for local SHAP analysis. Across these examples, the strongest positive contributions were consistently associated with `Marital Status_Single`, `Job Level`, and `Work-Life Balance`.

The consistency of these drivers is an observation about the fitted model, not evidence of causal relationships. In particular, marital status requires careful review because it is a sensitive personal attribute and may introduce inappropriate discrimination or proxy effects.

Local explanations are intended for model validation and controlled technical review. Employee-level explanations and identifiers must not be exposed to unauthorised users or used to justify adverse employment decisions.
## 10. Pre-label drift monitoring

The monitor compares training-reference feature distributions with the test batch and then simulates a 20% increase in Monthly Income. It does not use target labels for drift detection.

- Numeric: PSI and two-sample Kolmogorov–Smirnov statistic.
- Categorical: Chi-square test plus Cramér's V effect size.
- Initial PSI bands: below 0.10 stable; 0.10–0.25 warning; 0.25 or higher critical.
- Initial categorical Cramér's V bands: below 0.10 stable; 0.10–0.25 warning; 0.25 or higher critical.

These are starting thresholds, not universal standards. A p-value alone is not a useful severity score because it is sensitive to sample size. Review effect size, sample count, business context and persistence. Drift means the input distribution changed; it does not by itself prove model quality declined. When labels become available later, monitor delayed performance and calibration separately. See `artifacts/drift_report.json`.

### Actual drift experiment results

The baseline comparison between the training and test partitions showed stable feature distributions across the monitored variables. No feature crossed the configured PSI or Cramér's V warning thresholds.

A controlled simulation increased `Monthly Income` in the test batch by 20% to verify that the monitor could detect a meaningful distribution change.

| Monitoring scenario | Feature | PSI | KS statistic | Status |
|---|---|---:|---:|---|
| Baseline train vs test | Monthly Income | 0.0007 | 0.0081 | Stable |
| Simulated +20% income | Monthly Income | 0.4158 | 0.2505 | Critical |

The simulated shift correctly triggered a critical alert because PSI exceeded the 0.25 threshold. This validates the monitor's ability to detect a controlled numerical distribution shift.

All categorical features remained stable in the baseline comparison. The full per-feature results are available in `artifacts/drift_report.json`.

**Operational response:** A warning should trigger investigation and closer monitoring. A critical alert should trigger data-quality checks, investigation of the underlying business or pipeline change, and review before relying on predictions from the affected batch. Drift alone should not automatically trigger model retraining.

## 11. Batch scoring contract

```powershell
python -m src.predict --input data/new_batch.csv --output artifacts/new_predictions.csv
```

Input must contain the model's expected feature columns and `Employee ID`. Output columns are `Employee ID`, `attrition_probability`, and `high_risk_flag`. The threshold is read from the training report so batch scoring uses the same decision rule selected during training. The CLI validates missing columns and reports ignored extras.

### Input validation and operational considerations

The scoring CLI requires the `Employee ID` column for output traceability and validates the expected model feature columns before inference. Unexpected additional columns are reported and ignored.

The output probability represents the model-estimated likelihood of the `Left` class. The high-risk flag applies the frozen decision threshold; it is a prioritisation signal for governed HR review, not an employment decision.

For production use, batch runs should additionally record execution timestamps, model version, input batch identifiers, row counts and validation failures. Employee-level outputs should be access-controlled because they contain sensitive workforce information.

## 12. Docker

Build from the repository root:

```powershell
docker build -t hr-attrition-mlops:local .
```

Run the batch job (mount local input/output folders):

```powershell
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/artifacts:/app/artifacts" hr-attrition-mlops:local --input /app/data/test.csv --output /app/artifacts/docker_predictions.csv
```

The Docker image contains code and the saved model artifact but not raw employee data. The `artifacts/` folder must contain the trained model and `training_report.json` before the image is built.

### Container validation

The Docker batch workflow was executed successfully against the supplied test dataset.

- Input records processed: 14,900
- Output records generated: 14,900
- Output columns: `Employee ID`, `attrition_probability`, `high_risk_flag`
- High-risk records: 8,458
- Local CLI and Docker outputs: identical employee IDs and risk flags, with maximum probability difference approximately 1 × 10⁻⁷.

This confirms that the containerised inference workflow reproduces the local batch-scoring behaviour.

## 13. Production architecture: GCP + Microsoft Fabric

A credible production design separates data ingestion, training, batch inference, monitoring and consumption:

1. **Ingestion and storage:** approved HR source extracts land in a restricted Google Cloud Storage bucket. Data contracts validate schema, row counts, null rates and permitted fields. Encrypt at rest and in transit; use least-privilege IAM and retention policies.
2. **Warehouse:** curated, access-controlled employee snapshots and scoring outputs are stored in BigQuery. Keep raw identifiers in a restricted zone and use pseudonymous keys in modelling tables where possible.
3. **Training and registry:** GitHub Actions or Cloud Build runs tests and builds a container; Artifact Registry stores versioned images. Vertex AI Pipelines (or a controlled Cloud Run Job for a simpler batch) performs training/evaluation. Register only models passing metric, fairness, schema and reproducibility gates.
4. **Batch inference:** Cloud Run Jobs or Vertex AI batch prediction loads a versioned model and reads an approved BigQuery/GCS batch. Write predictions, model version, feature timestamp and run ID back to a restricted BigQuery table.
5. **Monitoring:** scheduled jobs compute schema/data quality and feature drift. Once delayed outcomes arrive (e.g. after 60–90 days, if the HR process supports that delay), compute performance, calibration and subgroup metrics. Drift alerts should trigger investigation, not automatic retraining.
6. **Secrets and security:** Secret Manager for credentials; workload identity/service accounts; private networking where required; audit logs; encryption; no secrets in source control or container layers.
7. **Microsoft Fabric:** approved curated BigQuery outputs can be made available to Fabric/OneLake through a governed integration or scheduled export. Power BI reports should present aggregate trends and suppress small groups to reduce re-identification risk.

Cost controls include scheduled batch execution rather than always-on serving, bounded training trials, autoscaling/scale-to-zero compute, storage lifecycle policies and avoiding duplicate data copies. Exact service selection depends on enterprise cloud standards, data residency and licensing. This is a proposed architecture, not a claim of an already deployed cloud system. 

### Deployment decision

For the initial production release, I would favour scheduled Cloud Run Jobs for predictable batch scoring if model-training requirements remain relatively simple. I would introduce Vertex AI Pipelines when experiment tracking, managed training, model evaluation and registry integration justify the additional operational complexity.

## 14. Fairness, privacy and governance

Before any real use, evaluate precision, recall, calibration and error rates across legally and ethically appropriate groups, including age bands and gender where permitted. Removing sensitive columns does not remove proxy effects. Apply access control, purpose limitation, data minimisation, retention limits, documented human review and a route for employees to contest or correct data. Do not use this prototype for automated employment decisions.

## 15. Sensible V2 improvements

- Establish a reliable feature dictionary and definitions for tenure-related columns with HR/data owners.
- Add schema/data-contract tests and train/serve feature parity tests.
- Add probability calibration and decision-curve/cost analysis with HR stakeholders.
- Add subgroup fairness and stability tests to CI.
- Add delayed-label monitoring, model registry, champion/challenger evaluation and controlled rollback.
- Prefer longitudinal, consented and purpose-limited signals only where legally permitted and demonstrably useful.

## 16. Interview walkthrough sequence

1. Start with the objective and responsible-use boundary.
2. Show the audit report: row counts, target balance, missingness, duplicates, ID overlap.
3. Explain why Employee ID is excluded and why preprocessing lives inside CV.
4. Explain ordinal vs nominal encoding and one engineered feature with its hypothesis.
5. Compare Logistic Regression, raw-feature XGBoost and engineered-feature XGBoost using CV results.
6. Explain the 15-trial tuning design, PR-AUC objective and why threshold is selected from out-of-fold predictions.
7. Show the frozen test metrics; explain the confusion matrix in business terms.
8. Show SHAP global and one local example; state clearly that SHAP is not causality.
9. Show baseline and simulated drift; explain warning/critical actions and delayed-label monitoring.
10. Run CLI and Docker batch scoring; close with the production architecture and fairness controls.

Use the generated artifacts as evidence. Be transparent about what is local prototype work versus a proposed cloud production design.
