"""Train, compare, tune and evaluate the attrition model."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve)
from xgboost import XGBClassifier
from src.features import TARGET, ID_COLUMN, build_feature_pipeline

ROOT = Path(__file__).resolve().parents[1]
def positive_probability(model, X):
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(1)]
def metric_summary(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)), "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)), "threshold": float(threshold), "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y, pred).tolist()}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--train',default='data/train.csv'); ap.add_argument('--test',default='data/test.csv'); ap.add_argument('--trials',type=int,default=15); ap.add_argument('--folds',type=int,default=5); args=ap.parse_args()
    train=pd.read_csv(ROOT/args.train); test=pd.read_csv(ROOT/args.test)
    y=(train[TARGET]=='Left').astype(int); y_test=(test[TARGET]=='Left').astype(int)
    X=train.drop(columns=[TARGET,ID_COLUMN]); X_test=test.drop(columns=[TARGET,ID_COLUMN])
    cv=StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=42)
    scoring={'pr_auc':'average_precision','roc_auc':'roc_auc','f1':'f1','precision':'precision','recall':'recall'}
    lr=build_feature_pipeline(LogisticRegression(max_iter=1500,class_weight=None),include_engineered=True)
    xgb_base=build_feature_pipeline(XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,reg_lambda=2,eval_metric='logloss',tree_method='hist',n_jobs=4,random_state=42),True)
    raw_xgb=build_feature_pipeline(XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,reg_lambda=2,eval_metric='logloss',tree_method='hist',n_jobs=4,random_state=42),False)
    comparisons={}
    for name,pipe in [('logistic_regression_engineered',lr),('xgboost_raw_features',raw_xgb),('xgboost_engineered_features',xgb_base)]:
        scores=cross_validate(pipe,X,y,cv=cv,scoring=scoring,n_jobs=1,return_train_score=False)
        comparisons[name]={k:{'mean':float(np.mean(v)),'std':float(np.std(v))} for k,v in scores.items() if k.startswith('test_')}
        print(name, comparisons[name]['test_pr_auc'] if 'test_pr_auc' in comparisons[name] else comparisons[name].get('test_average_precision'))
    param={ 'model__n_estimators':[100,150,220,300], 'model__max_depth':[3,4,5], 'model__learning_rate':[.025,.04,.06,.08], 'model__min_child_weight':[1,3,5,7], 'model__subsample':[.75,.85,1.0], 'model__colsample_bytree':[.7,.85,1.0], 'model__reg_lambda':[1,2,5,10], 'model__gamma':[0,.1,.3] }
    search=RandomizedSearchCV(xgb_base,param_distributions=param,n_iter=args.trials,scoring='average_precision',cv=cv,random_state=42,n_jobs=1,verbose=1,refit=True)
    search.fit(X,y); best=search.best_estimator_
    # OOF probabilities choose threshold; untouched test labels are not used here.
    oof=cross_val_predict(best,X,y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    # Operational target: maximize recall while maintaining >= 0.70 precision, if achievable.
    precision,recall,thresholds=precision_recall_curve(y,oof)
    candidates=[(recall[i],thresholds[i],precision[i]) for i in range(len(thresholds)) if precision[i]>=.70]
    if candidates: _,threshold,_=max(candidates,key=lambda z:z[0]); rationale='Highest out-of-fold recall among thresholds with precision >= 0.70.'
    else:
        f1s=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12); idx=int(np.argmax(f1s)); threshold=float(thresholds[idx]); rationale='No threshold reached 0.70 precision; selected maximum out-of-fold F1.'
    # Final test evaluation: baseline Logistic Regression vs tuned XGBoost.
    # Both models are fitted only on training data.
    lr.fit(X, y)
    p_lr_test = positive_probability(lr, X_test)

    best.fit(X, y)
    p_test = positive_probability(best, X_test)

    # Logistic Regression uses the standard 0.50 threshold.
    baseline_test_metrics = metric_summary(y_test, p_lr_test, 0.50)
    report={'run_configuration':{'folds':args.folds,'trials':args.trials,'full_assessment_run':bool(args.folds>=5 and args.trials>=15)},'dataset':{'train_rows':len(train),'test_rows':len(test),'positive_class':'Left','positive_rate_train':float(y.mean()),'positive_rate_test':float(y_test.mean())},'cv':comparisons,'tuning':{'trials':args.trials,'folds':args.folds,'best_cv_pr_auc':float(search.best_score_),'best_params':search.best_params_},'threshold_selection':{'threshold':float(threshold),'rationale':rationale,'oof_pr_auc':float(average_precision_score(y,oof))},'test_metrics':metric_summary(y_test,p_test,threshold),'baseline_test_metrics': baseline_test_metrics,'note':'Test metrics are a single final offline evaluation. Test labels were not used for tuning or threshold selection.'}
    (ROOT/'artifacts').mkdir(exist_ok=True); (ROOT/'artifacts/training_report.json').write_text(json.dumps(report,indent=2))
    import joblib; joblib.dump(best,ROOT/'artifacts/attrition_pipeline.joblib')
    pred=pd.DataFrame({'Employee ID':test[ID_COLUMN],'attrition_probability':p_test,'high_risk_flag':p_test>=threshold})
    pred.to_csv(ROOT/'artifacts/predictions_test.csv',index=False)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
