# Exploratory Data Analysis — Findings and Decisions

## Dataset profile
- Training: 59,598 rows × 24 columns.
- Test: 14,900 rows × 24 columns.
- Target: `Attrition` with `Stayed` and `Left`.
- Training `Left` rate: 47.55%; test `Left` rate: 47.19%.
- No missing values or duplicate rows were observed in either supplied file.
- No Employee ID overlap was observed between the supplied train and test partitions.
- `Employee ID` is excluded from model features.

## Important observations
- `Years at Company` ranges from 1 to 51; `Company Tenure` ranges from 2 to 128.
- Their Pearson correlation is approximately 0.442, so they are not interchangeable.
- Exact business definitions are not provided. Both will be retained as separate raw inputs pending clarification; derived ratios will be labelled as proxies.
- The target is not severely imbalanced, but threshold-aware precision/recall and PR-AUC remain relevant.
- Work-life balance, job level, marital status and remote work show different unadjusted attrition rates. These are associations, not causal findings.

## Feature hypotheses to test
1. `promotions_per_company_year`: promotion count relative to years at company; proxy for promotion frequency, not promotion stagnation.
2. `early_tenure_flag`: employees with up to three years at the company may have a distinct risk profile. The three-year boundary is a hypothesis to validate, not a universal HR rule.
3. `overtime_poor_wlb`: interaction between overtime and poor/fair work-life balance.
4. `income_to_role_level_median`: monthly income relative to the training-fold median for the same job role and level. Medians must be learned inside each CV training fold.
5. `tenure_without_promotion_proxy`: years at company divided by one plus promotion count. This is a coarse proxy, not time since last promotion.

## Validation and leakage controls
- The target is never passed into the feature transformer.
- Employee ID is not a predictor.
- Group income medians are fitted only on the current training fold by the pipeline.
- The test set is held back for one final evaluation after all model and threshold choices.
- Feature usefulness will be assessed with ablation using training-only cross-validation.

## Cautions
- The public dataset's real-world representativeness is not established.
- Group-level rates are unadjusted and do not imply causation.
- Gender and age require fairness analysis and governance; dropping them alone does not guarantee fairness.
- Predictions should support carefully governed HR review, never automated adverse employment decisions.
