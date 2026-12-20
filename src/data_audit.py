"""Dataset contract and initial profiling for the employee attrition case study."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

TARGET = "Attrition"
ID_COLUMN = "Employee ID"

def audit_data(train_path: str, test_path: str) -> dict:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if TARGET not in train or TARGET not in test:
        raise ValueError(f"Both files must contain the target column {TARGET!r} for this supplied offline split.")
    if set(train.columns) != set(test.columns):
        raise ValueError("Train/test schemas differ.")
    if train.columns.tolist() != test.columns.tolist():
        test = test[train.columns]
    return {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "columns": train.columns.tolist(),
        "train_missing": train.isna().sum().to_dict(),
        "test_missing": test.isna().sum().to_dict(),
        "train_duplicates": int(train.duplicated().sum()),
        "test_duplicates": int(test.duplicated().sum()),
        "id_overlap": len(set(train[ID_COLUMN]) & set(test[ID_COLUMN])),
        "train_target_distribution": train[TARGET].value_counts(normalize=True).to_dict(),
        "test_target_distribution": test[TARGET].value_counts(normalize=True).to_dict(),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="artifacts/data_audit_runtime.json")
    args = parser.parse_args()
    report = audit_data(args.train, args.test)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))

if __name__ == "__main__":
    main()
