"""SHAP explanations and pre-label feature drift monitoring."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
import joblib
import shap
from src.features import TARGET, ID_COLUMN
ROOT=Path(__file__).resolve().parents[1]

def psi(expected, actual, bins=10):
    expected=np.asarray(expected,dtype=float); actual=np.asarray(actual,dtype=float)
    edges=np.unique(np.quantile(expected,np.linspace(0,1,bins+1)))
    if len(edges)<3: return 0.0
    edges[0]=-np.inf; edges[-1]=np.inf
    e=np.histogram(expected,bins=edges)[0]/len(expected); a=np.histogram(actual,bins=edges)[0]/len(actual)
    e=np.clip(e,1e-6,None); a=np.clip(a,1e-6,None)
    return float(np.sum((a-e)*np.log(a/e)))
def drift_report(reference,current):
    results={}
    for col in reference.columns:
        if pd.api.types.is_numeric_dtype(reference[col]):
            val=psi(reference[col].dropna(),current[col].dropna())
            ks=float(ks_2samp(reference[col].dropna(),current[col].dropna()).statistic)
            status='critical' if val>=.25 else 'warning' if val>=.10 else 'stable'
            results[col]={'type':'numeric','psi':val,'ks_statistic':ks,'status':status}
        else:
            cats=sorted(set(reference[col].astype(str))|set(current[col].astype(str)))
            r=reference[col].astype(str).value_counts().reindex(cats,fill_value=0)
            c=current[col].astype(str).value_counts().reindex(cats,fill_value=0)
            table=np.vstack([r.values,c.values]); chi2,p,_,_=chi2_contingency(table)
            # Cramer's V gives a scale-aware categorical shift effect size.
            n=table.sum(); denom=max(1,min(table.shape[0]-1,table.shape[1]-1))
            v=float(np.sqrt(chi2/(n*denom))) if n else 0.0
            status='critical' if v>=.25 else 'warning' if v>=.10 else 'stable'
            results[col]={'type':'categorical','chi_square_p_value':float(p),'cramers_v':v,'status':status}
    return results

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--train',default='data/train.csv'); ap.add_argument('--test',default='data/test.csv'); ap.add_argument('--sample',type=int,default=2000); args=ap.parse_args()
    train=pd.read_csv(ROOT/args.train); test=pd.read_csv(ROOT/args.test)
    model=joblib.load(ROOT/'artifacts/attrition_pipeline.joblib')
    X_train=train.drop(columns=[TARGET,ID_COLUMN]); X_test=test.drop(columns=[TARGET,ID_COLUMN])
    # Explain the transformed feature space. TreeExplainer operates on XGBoost after preprocessing.
    feature_pipe=model.named_steps['hr_features']; prep=model.named_steps['preprocess']; tree=model.named_steps['model']
    engineered=feature_pipe.transform(X_train.sample(min(args.sample,len(X_train)),random_state=42))
    matrix=prep.transform(engineered)
    names=prep.get_feature_names_out()
    explainer=shap.TreeExplainer(tree); sv=explainer.shap_values(matrix)
    if isinstance(sv,list): sv=sv[1]
    importance=np.abs(sv).mean(axis=0)
    top=pd.DataFrame({'feature':names,'mean_abs_shap':importance}).sort_values('mean_abs_shap',ascending=False).head(10)
    top.to_csv(ROOT/'artifacts/shap_global_top10.csv',index=False)
    sample_idx = np.argsort(model.predict_proba(X_test)[:, 1])[-3:]
    local = []
    for idx in sample_idx:
        row = X_test.iloc[[idx]]

        transformed_row = prep.transform(feature_pipe.transform(row))
        shap_values = explainer.shap_values(transformed_row)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        shap_values = np.asarray(shap_values).reshape(-1)

        # Get the values actually supplied to the XGBoost model.
        if hasattr(transformed_row, "toarray"):
            transformed_values = transformed_row.toarray().reshape(-1)
        else:
            transformed_values = np.asarray(transformed_row).reshape(-1)

        impacts = pd.DataFrame({
            "feature": names,
            "transformed_value": transformed_values,
            "shap_value": shap_values
        })

        impacts["abs_impact"] = impacts["shap_value"].abs()
        impacts["direction"] = np.where(
            impacts["shap_value"] > 0,
            "Pushes prediction towards Left",
            "Pushes prediction towards Stayed"
        )

        impacts = impacts.sort_values(
            "abs_impact", ascending=False
        ).head(3)

        local.append({
            "Employee ID": int(test.iloc[idx][ID_COLUMN]),
            "predicted_probability": float(
                model.predict_proba(row)[0, 1]
            ),
            "top_drivers": impacts[
                ["feature", "transformed_value", "shap_value", "direction"]
            ].to_dict("records")
        })

    (ROOT / "artifacts/shap_local_examples.json").write_text(
        json.dumps(local, indent=2)
    )
    reference=X_train.copy(); current=X_test.copy()
    base=drift_report(reference,current)
    # Controlled pre-label drift simulation: shift income distribution upward by 20%.
    simulated=current.copy(); simulated['Monthly Income']=simulated['Monthly Income']*1.20
    simulated_report=drift_report(reference,simulated)
    out={'thresholds':{'psi_stable':'<0.10','psi_warning':'0.10–0.25','psi_critical':'>=0.25','categorical_cramers_v_warning':0.10,'categorical_cramers_v_critical':0.25},'baseline_train_vs_test':base,'simulated_income_plus_20_percent':simulated_report,'limitations':['Drift indicates a change in feature distributions, not model performance degradation or causality.','The test split is an offline reference comparison, not a production monitoring stream.','Thresholds are pragmatic starting points and should be calibrated to sample size and business impact.','KS p-values are sample-size sensitive; interpret with effect sizes and operational context.']}
    (ROOT/'artifacts/drift_report.json').write_text(json.dumps(out,indent=2))
    print('Saved SHAP and drift reports to artifacts/.')
if __name__=='__main__': main()
