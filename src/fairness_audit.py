
"""Group-level fairness audit for the HR attrition model."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.features import TARGET, ID_COLUMN

ROOT = Path(__file__).resolve().parents[1]


def calculate_group_metrics(y_true, y_pred):
    """Calculate classification and error-rate metrics for one group."""

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "sample_size": int(len(y_true)),
        "actual_attrition_rate": float(np.mean(y_true)),
        "predicted_high_risk_rate": float(np.mean(y_pred)),
        "precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, y_pred, zero_division=0
        )),
        "f1": float(f1_score(
            y_true, y_pred, zero_division=0
        )),
        "false_positive_rate": float(
            fp / (fp + tn)
        ) if (fp + tn) else 0.0,
        "false_negative_rate": float(
            fn / (fn + tp)
        ) if (fn + tp) else 0.0,
    }


def audit_group(data, group_column):
    """Calculate metrics separately for each group."""

    results = {}

    for group in sorted(data[group_column].dropna().unique()):
        subset = data[data[group_column] == group]

        if len(subset) == 0:
            continue

        results[str(group)] = calculate_group_metrics(
            subset["actual"],
            subset["predicted"],
        )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run group-level fairness diagnostics."
    )

    parser.add_argument(
        "--test",
        default="data/test.csv",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold. Defaults to training report threshold.",
    )

    args = parser.parse_args()

    test = pd.read_csv(ROOT / args.test)

    model = joblib.load(
        ROOT / "artifacts" / "attrition_pipeline.joblib"
    )

    with open(
        ROOT / "artifacts" / "training_report.json",
        encoding="utf-8",
    ) as file:
        training_report = json.load(file)

    threshold = (
        args.threshold
        if args.threshold is not None
        else training_report["threshold_selection"]["threshold"]
    )

    X_test = test.drop(columns=[TARGET, ID_COLUMN])

    y_true = test[TARGET].eq("Left").astype(int).to_numpy()

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    audit_data = test.copy()
    audit_data["actual"] = y_true
    audit_data["predicted"] = predictions

    # Create age groups for comparison.
    audit_data["Age Group"] = pd.cut(
        audit_data["Age"],
        bins=[17, 29, 39, 49, np.inf],
        labels=["18-29", "30-39", "40-49", "50+"],
    )

    results = {
        "threshold": float(threshold),
        "overall": calculate_group_metrics(
            y_true, predictions
        ),
        "gender": audit_group(audit_data, "Gender"),
        "age_group": audit_group(audit_data, "Age Group"),
        "limitations": [
            "Group-level metric differences are diagnostic signals, not proof of discrimination.",
            "Small groups require cautious interpretation.",
            "This audit does not establish legal or regulatory fairness compliance.",
            "Sensitive attributes can have proxy relationships with other model features.",
            "The model is for governed decision support, not automated adverse HR decisions.",
        ],
    }

    output_path = ROOT / "artifacts" / "fairness_report.json"

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("Fairness audit completed.")
    print(f"Decision threshold: {threshold:.4f}")
    print("\nGender metrics:")

    for group, metrics in results["gender"].items():
        print(group, metrics)

    print("\nAge-group metrics:")

    for group, metrics in results["age_group"].items():
        print(group, metrics)

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
