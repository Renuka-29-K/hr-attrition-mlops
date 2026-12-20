import pandas as pd
from src.features import HRFeatureEngineer

def sample():
    return pd.DataFrame({
        "Job Role": ["Technology", "Finance"],
        "Job Level": ["Entry", "Senior"],
        "Monthly Income": [4000, 9000],
        "Years at Company": [2, 10],
        "Number of Promotions": [0, 2],
        "Overtime": ["Yes", "No"],
        "Work-Life Balance": ["Poor", "Excellent"],
    })

def test_engineered_features_and_training_fit():
    X = sample()
    transformer = HRFeatureEngineer().fit(X)
    result = transformer.transform(X)
    assert result.loc[0, "early_tenure_flag"] == 1
    assert result.loc[1, "early_tenure_flag"] == 0
    assert result.loc[0, "overtime_poor_wlb"] == 1
    assert result.loc[1, "overtime_poor_wlb"] == 0
    assert result.loc[0, "promotions_per_company_year"] == 0
    assert result.loc[1, "promotions_per_company_year"] == 0.2
    assert "income_to_role_level_median" in result.columns

def test_transform_uses_fit_medians_for_unseen_group():
    X = sample()
    transformer = HRFeatureEngineer().fit(X)
    new = X.iloc[[0]].copy()
    new.loc[:, "Job Role"] = "Unseen"
    new.loc[:, "Job Level"] = "Entry"
    result = transformer.transform(new)
    assert result["income_to_role_level_median"].notna().all()
