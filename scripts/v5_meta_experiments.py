"""Compare conditional/rank-aware meta-learners via fixed five folds."""
import v5_select as s
import numpy as np
import pandas as pd
from scipy.special import expit,ndtri
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as auc
from threadpoolctl import threadpool_limits
import json,sys,hashlib

def design(X,frame,kind):
    if kind=='normal':
        return np.column_stack([ndtri((rankdata(c)-.5)/len(c)) for c in X.T])
    if kind=='conditional':
        delta=X-X.mean(axis=1,keepdims=True)
        mode=frame.work_mode.to_numpy()
        return np.column_stack([X]+[delta*(mode==c)[:,None] for c in ['Onsite','Remote']])
    return X

def pairfit(X,y):
    # Sample a fixed balanced set of positive/negative pairs for smooth AUC loss.
    rng=np.random.default_rng(834)
    pos=np.where(y==1)[0];neg=np.where(y==0)[0]
    count=250000
    difference=X[rng.choice(pos,count)]-X[rng.choice(neg,count)]
    def objective(b):
        score=difference@b
        return np.logaddexp(0,-score).mean()+.005*(b@b),-(difference.T@expit(-score))/count+.01*b
    res=minimize(objective,np.full(X.shape[1],1/X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100})
    return res.x

def main():
    X,_=s.bank();raw=pd.read_csv(s.root/'train.csv');splits=np.load(s.root/'artifacts/splits/split_indices.npz')
    frame=raw.iloc[splits['validation']].reset_index(drop=True);del raw
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,s.y))
    all_predictions={};table=[]
    for kind in ['conditional','normal','pairwise']:
        M=design(X,frame,kind);pred=np.zeros(len(s.y))
        for i,k in folds:
            if kind=='pairwise':
                b=pairfit(M[i],s.y[i]);pred[k]=expit(M[k]@b)
            else:
                model=LogisticRegression(C=.01,max_iter=500,tol=1e-8).fit(M[i],s.y[i]);pred[k]=model.predict_proba(M[k])[:,1]
        all_predictions[kind]=pred
        score=auc(s.y,pred)
        deltas=[auc(s.y[k],pred[k])-auc(s.y[k],s.reference[k]) for _,k in folds]
        table.append(dict(method=kind,auc=score,fold_gains=deltas))
        print(kind,score,deltas,flush=True)
        np.savez_compressed(s.out/f'{kind}_meta_val.npz',id=s.ids,y=s.y,p=pred)
    (s.out/'meta_comparison.json').write_text(json.dumps(table,indent=2))
    if 'export' not in sys.argv:return
    # Freeze selection by meta-fold AUC, then fit full meta-training set.
    kind=max(table,key=lambda r:r['auc'])['method']
    best=next(r for r in table if r['method']==kind)
    baseline=json.loads((s.out/'selection.json').read_text())
    if best['auc']<=baseline['selected_auc']:
        print('Retain previous conservative candidate',flush=True);return
    T,ids=s.bank(True);test=pd.read_csv(s.root/'test.csv')
    A,B=design(X,frame,kind),design(T,test,kind)
    if kind=='pairwise':p=expit(B@pairfit(A,s.y))
    else:p=LogisticRegression(C=.01,max_iter=500,tol=1e-8).fit(A,s.y).predict_proba(B)[:,1]
    path=s.root/'submissions/submission_v005.csv';pd.DataFrame({'id':ids,'attrition':p}).to_csv(path,index=False)
    check=pd.read_csv(path);sample=pd.read_csv(s.root/'sample_submission.csv')
    assert check.shape==(299867,2) and check.columns.equals(sample.columns) and check.id.equals(sample.id)
    assert np.isfinite(check.attrition).all() and check.attrition.between(0,1).all()
    np.savez_compressed(s.out/'selected_validation.npz',id=s.ids,y=s.y,probability=all_predictions[kind])
    meta=dict(strategy=kind,selected_auc=best['auc'],fold_gains=best['fold_gains'],rows=len(p),
        refit_rows=594735,holdout_used=False,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        kaggle_score=None,kaggle_rank=None,warning='Meta-method selection uses same development folds; not independent test performance.')
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print('Selected',meta,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
