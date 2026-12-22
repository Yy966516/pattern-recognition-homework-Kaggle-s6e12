"""Two fixed GLM-initialized XGBoost trials on v008's encoded feature view."""
from pathlib import Path
import json,time
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score
from scipy.special import logit
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
from v7_experiments import load,inputs

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/v009_xgb'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frame,test,i,k=load()
    (a,b,t),y=inputs(frame,test,i,k,encoding_seed=43,smoothing=20)
    old=joblib.load(ROOT/'artifacts/v008/s43_standard.joblib')
    init=[old['glm'].decision_function(old['scaler'].transform(x.astype('float32'))) for x in [a,b,t]]
    vals=[];tests=[]
    for depth,rounds in [(3,1400),(4,1000)]:
        name=f'glm_xgb_d{depth}'
        if not (OUT/(name+'.json')).exists():
            params=dict(n_estimators=rounds,max_depth=depth,learning_rate=.035,min_child_weight=100,
                colsample_bytree=.5,reg_lambda=20,reg_alpha=1,tree_method='hist',enable_categorical=True,
                max_cat_to_onehot=40,n_jobs=3,random_state=943,eval_metric='logloss')
            print('FIT',name,flush=True);start=time.perf_counter()
            model=XGBClassifier(**params)
            model.fit(a,y[i],base_margin=init[0])
            p=model.predict_proba(b,base_margin=init[1])[:,1]
            tp=model.predict_proba(t,base_margin=init[2])[:,1]
            np.savez_compressed(OUT/(name+'_val.npz'),id=frame.id.to_numpy()[k],y=y[k],probability=p)
            np.savez_compressed(OUT/(name+'_test.npz'),id=test.id.to_numpy(),probability=tp)
            # XGBoost 2.1's sklearn wrapper expects _estimator_type, removed by
            # newer sklearn; native booster export avoids that wrapper-only issue.
            model.get_booster().save_model(OUT/(name+'.ubj'))
            meta=dict(params=params,auc=roc_auc_score(y[k],p),seconds=time.perf_counter()-start,
                      training_rows=len(i),features=a.shape[1],holdout_used=False,
                      glm_source='artifacts/v008/s43_standard.joblib; matched encoding seed 43')
            (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2));print('DONE',name,meta,flush=True)
        with np.load(OUT/(name+'_val.npz')) as z:vals.append(logit(z['probability'].clip(1e-6,1-1e-6)))
        with np.load(OUT/(name+'_test.npz')) as z:tests.append(logit(z['probability'].clip(1e-6,1-1e-6)))
    pool=np.mean(vals,axis=0)
    np.savez_compressed(OUT/'pool_val.npz',id=frame.id.to_numpy()[k],y=y[k],score=pool)
    np.savez_compressed(OUT/'pool_test.npz',id=test.id.to_numpy(),score=np.mean(tests,axis=0))
    print('POOL AUC',roc_auc_score(y[k],pool),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):main()
