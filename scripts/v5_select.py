"""Cross-fitted meta-validation for a conservative final daily submission."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.special import logit,expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as auc
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parents[1];out=root/'artifacts/v005';old=root/'artifacts/improvements/predictions'
prev=root/'artifacts/v003';v4=root/'artifacts/v004'
with np.load(v4/'selected_validation.npz') as z:ids,y,reference=z['id'],z['y'],z['probability']
base_names=['lgb_leaves15','cat_depth7','net','plain','cross','smooth','offset','additive']
new_names=['xgb3','xgb5','tanh','interactions']
if '--source' in sys.argv:new_names.append('source_boost')
def bank(test=False):
    target_ids=pd.read_csv(root/'sample_submission.csv').id.to_numpy() if test else ids
    data={}
    for n in base_names+new_names:
        folder=old if n in base_names[:2] else prev if n=='net' else v4 if n in base_names else out
        path=folder/(n+('_test' if test else '' if n in base_names[:2] else '_val')+'.npz')
        with np.load(path) as f:
            assert np.array_equal(f['id'],target_ids)
            p=f['probability' if 'probability' in f else 'p']
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        data[n]=logit(np.clip(p,1e-6,1-1e-6))
    return np.column_stack([data[n] for n in base_names+new_names]),target_ids

def fit(x,y):return LogisticRegression(C=.03,max_iter=600,tol=1e-8).fit(x,y)
def run():
    X,_=bank()
    print('individual',dict(zip(base_names+new_names,[auc(y,p) for p in X.T])),flush=True)
    # One fixed enlarged meta-model; no search for subset or regularization.
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
    pred=np.zeros(len(y));base=np.zeros(len(y));scores=[]
    for j,(i,k) in enumerate(folds):
        m=fit(X[i],y[i]);p=m.predict_proba(X[k])[:,1]
        b=fit(X[i,:8],y[i]).predict_proba(X[k,:8])[:,1]
        pred[k]=p;base[k]=b
        scores.append({'fold':j+1,'baseline':auc(y[k],b),'candidate':auc(y[k],p),'gain':auc(y[k],p)-auc(y[k],b)})
    df=pd.DataFrame(scores);df.to_csv(out/'folds.csv',index=False)
    print(df.to_string(index=False),flush=True)
    print('old',auc(y,base),'new',auc(y,pred),flush=True)
    # Retain a 25% incumbent contribution to limit influence of new coefficients.
    # AUC assessed on honest held-out meta-folds for each candidate.
    final=expit(.25*logit(base.clip(1e-6,1-1e-6))+.75*logit(pred.clip(1e-6,1-1e-6)))
    gain=auc(y,final)-auc(y,base)
    np.savez_compressed(out/'selected_validation.npz',id=ids,y=y,probability=final)
    print('conservative candidate',auc(y,final),'gain',gain,flush=True)
    m=fit(X,y);b=fit(X[:,:8],y)
    meta=dict(base_auc=auc(y,base),new_auc=auc(y,pred),selected_auc=auc(y,final),gain=gain,
        incumbent_weight=.25,expanded_weight=.75,coefficients=dict(zip(base_names+new_names,m.coef_[0])),
        intercept=m.intercept_[0],holdout_used=False,refit_rows=594735,folds=scores)
    (out/'selection.json').write_text(json.dumps(meta,indent=2))
    if 'export' not in sys.argv:return
    assert gain>0,'Candidate does not improve meta-validation; do not recommend submission'
    T,test_ids=bank(True)
    p=expit(.25*b.decision_function(T[:,:8])+.75*m.decision_function(T))
    dest=root/'submissions/submission_v005.csv'
    pd.DataFrame({'id':test_ids,'attrition':p}).to_csv(dest,index=False)
    d=pd.read_csv(dest);template=pd.read_csv(root/'sample_submission.csv')
    assert d.shape==template.shape and d.columns.equals(template.columns) and d.id.equals(template.id) and d.id.is_unique
    assert np.isfinite(d.attrition).all() and d.attrition.between(0,1).all()
    assert np.max(abs(d.attrition-p))<1e-12
    meta.update(rows=len(d),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),kaggle_score=None,kaggle_rank=None)
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print('SUBMISSION VERIFIED',dest,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
