"""Cross-fit the meta-model only, conditional on stored base predictions."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parents[1]
out=root/'artifacts/v004'
sub=root/'submissions'
old=root/'artifacts/improvements/predictions'
prev=root/'artifacts/v003'
with np.load(prev/'selected_validation.npz') as z:
    ids,y,ref=z['id'],z['y'],z['probability']
names=['lgb_leaves15','cat_depth7','net','plain','cross','smooth','offset','additive']
def matrix(test,target_ids):
    data=[]
    for n in names:
        if n in names[:2]:
            path=old/(n+('_test' if test else '')+'.npz')
        else:
            path=(prev if n=='net' else out)/(n+('_test' if test else '_val')+'.npz')
        with np.load(path) as f:
            assert np.array_equal(f['id'],target_ids)
            p=f['probability' if 'probability' in f else 'p']
            assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
            data.append(logit(p.clip(1e-6,1-1e-6)))
    return np.column_stack(data)

def run():
    x=matrix(False,ids)
    print('AUC',dict(zip(names,[round(auc(y,c),7) for c in x.T])))
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y))
    def fit(i):
        return LogisticRegression(C=.03,max_iter=500,tol=1e-8).fit(x[i],y[i])
    pred=np.zeros(len(ids))
    scores=[]
    for j,(i,k) in enumerate(folds):
        model=fit(i)
        pred[k]=model.predict_proba(x[k])[:,1]
        scores.append([j+1,auc(y[k],ref[k]),auc(y[k],pred[k])])
    df=pd.DataFrame(scores,columns=['fold','v003','v004'])
    df['gain']=df.v004-df.v003
    df.to_csv(out/'folds.csv',index=False)
    print(df.to_string(index=False))
    model=fit(np.arange(len(y)))
    print('weights',model.coef_,flush=True)
    a,b=auc(y,ref),auc(y,pred)
    print('v003',a,'v004',b,'delta',b-a,flush=True)
    np.savez_compressed(out/'selected_validation.npz',id=ids,y=y,probability=pred)
    if 'export' not in sys.argv:return
    assert b>a
    template=pd.read_csv(root/'sample_submission.csv')
    p=model.predict_proba(matrix(True,template.id.to_numpy()))[:,1]
    path=sub/'submission_v004.csv'
    pd.DataFrame({'id':template.id,'attrition':p}).to_csv(path,index=False)
    d=pd.read_csv(path)
    assert d.shape==(299867,2) and d.columns.equals(template.columns) and d.id.is_unique and d.id.equals(template.id)
    assert d.attrition.between(0,1).all() and np.max(abs(d.attrition-p))<1e-12
    meta=dict(auc_v003=a,meta_oof_auc=b,gain=b-a,coefficients=dict(zip(names,model.coef_[0])),
              intercept=model.intercept_[0],holdout_used=False,rows=len(p),refit_rows=594735,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print('verified',path.name,meta['sha256'])
with threadpool_limits(limits=1):run()
