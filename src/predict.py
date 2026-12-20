"""Validated batch inference CLI."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.features import TARGET, ID_COLUMN
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description='Score employee records with the trained attrition pipeline.')
    ap.add_argument('--input',required=True); ap.add_argument('--output',required=True); ap.add_argument('--model',default='artifacts/attrition_pipeline.joblib'); args=ap.parse_args()
    source=Path(args.input); model_path=ROOT/args.model
    if not source.exists(): raise FileNotFoundError(f'Input file not found: {source}')
    data=pd.read_csv(source)
    model=joblib.load(model_path)
    if ID_COLUMN not in data: raise ValueError(f'Missing required identifier column: {ID_COLUMN}')
    required=list(model.feature_names_in_) if hasattr(model,'feature_names_in_') else None
    if required:
        missing=sorted(set(required)-set(data.columns)); extra=sorted(set(data.columns)-set(required)-{ID_COLUMN,TARGET})
        if missing: raise ValueError(f'Missing model input columns: {missing}')
        if extra: print(f'Ignoring extra columns: {extra}')
        X=data[required]
    else: X=data.drop(columns=[ID_COLUMN,TARGET],errors='ignore')
    probability=model.predict_proba(X)[:,1]
    import json
    report=json.loads((ROOT/'artifacts/training_report.json').read_text()); threshold=report['threshold_selection']['threshold']
    result=pd.DataFrame({ID_COLUMN:data[ID_COLUMN],'attrition_probability':probability,'high_risk_flag':probability>=threshold})
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); result.to_csv(out,index=False)
    print(f'Scored {len(result):,} rows -> {out}; high-risk threshold={threshold:.4f}')
if __name__=='__main__': main()
