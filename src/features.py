"""Leakage-aware HR feature engineering and preprocessing."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder

TARGET = "Attrition"
ID_COLUMN = "Employee ID"
ORDINAL_CATEGORIES = {
    "Work-Life Balance": ["Poor", "Fair", "Good", "Excellent"],
    "Job Satisfaction": ["Low", "Medium", "High", "Very High"],
    "Performance Rating": ["Low", "Below Average", "Average", "High"],
    "Education Level": ["High School", "Associate Degree", "Bachelor's Degree", "Master's Degree", "PhD"],
    "Job Level": ["Entry", "Mid", "Senior"],
    "Company Size": ["Small", "Medium", "Large"],
    "Company Reputation": ["Poor", "Fair", "Good", "Excellent"],
    "Employee Recognition": ["Low", "Medium", "High", "Very High"],
}
NOMINAL_COLUMNS = ["Gender", "Job Role", "Marital Status", "Overtime", "Remote Work", "Leadership Opportunities", "Innovation Opportunities"]
NUMERIC_COLUMNS = ["Age", "Years at Company", "Monthly Income", "Number of Promotions", "Distance from Home", "Number of Dependents", "Company Tenure"]
ENGINEERED_COLUMNS = ["promotions_per_company_year", "early_tenure_flag", "overtime_poor_wlb", "income_to_role_level_median", "tenure_without_promotion_proxy"]

class HRFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain features; learned group medians come only from fit data."""
    def __init__(self, early_tenure_years: int = 3): self.early_tenure_years = early_tenure_years
    def fit(self, X, y=None):
        X = self._frame(X)
        self.income_medians_ = X.groupby(["Job Role", "Job Level"], observed=True)["Monthly Income"].median().to_dict()
        self.global_income_median_ = float(X["Monthly Income"].median())
        return self
    @staticmethod
    def _frame(X):
        if not isinstance(X, pd.DataFrame): raise TypeError("HRFeatureEngineer expects a pandas DataFrame.")
        return X.copy()
    def transform(self, X):
        out = self._frame(X)
        tenure = out["Years at Company"].clip(lower=1)
        out["promotions_per_company_year"] = out["Number of Promotions"] / tenure
        out["early_tenure_flag"] = (out["Years at Company"] <= self.early_tenure_years).astype(int)
        wlb = out["Work-Life Balance"].map({"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3}).fillna(-1)
        out["overtime_poor_wlb"] = ((out["Overtime"].astype(str) == "Yes") & (wlb <= 1)).astype(int)
        keys = list(zip(out["Job Role"], out["Job Level"]))
        medians = np.array([self.income_medians_.get(k, self.global_income_median_) for k in keys], dtype=float)
        out["income_to_role_level_median"] = out["Monthly Income"].to_numpy(dtype=float) / np.maximum(medians, 1.0)
        out["tenure_without_promotion_proxy"] = out["Years at Company"] / (out["Number of Promotions"] + 1.0)
        return out

def build_preprocessor(include_engineered=True):
    ordinal_cols = list(ORDINAL_CATEGORIES)
    numeric_cols = NUMERIC_COLUMNS + (ENGINEERED_COLUMNS if include_engineered else [])
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    ordinal_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OrdinalEncoder(categories=[ORDINAL_CATEGORIES[c] for c in ordinal_cols], handle_unknown="use_encoded_value", unknown_value=-1))])
    nominal_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric_cols), ("ordinal", ordinal_pipe, ordinal_cols), ("nominal", nominal_pipe, NOMINAL_COLUMNS)], remainder="drop", verbose_feature_names_out=False)

def build_feature_pipeline(estimator, include_engineered=True):
    steps = []
    if include_engineered: steps.append(("hr_features", HRFeatureEngineer()))
    steps.extend([("preprocess", build_preprocessor(include_engineered)), ("model", estimator)])
    return Pipeline(steps)
