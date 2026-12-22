"""Small predeclared seed/config ensemble; no final holdout use, no public forecasts."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import train_test_split,StratifiedKFold
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
import joblib
from v7_experiments import load,inputs,normal

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v008'
CONFIGS=[dict(seed=43,smoothing=20,leaves=8,rounds=850,glm_C=.5),
         dict(seed=137,smoothing=20,leaves=8,rounds=850,glm_C=.5),
         dict(seed=2026,smoothing=50,leaves=12,rounds=1050,glm_C=.2)]
WEIGHTS=[.35,.50,.65,.80]

def read(path,ids,key='probability'):
    with np.load(path) as z:
        assert np.array_equal(z['id'],ids)
        return z[key].copy()

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    config=dict(models=CONFIGS,weights=WEIGHTS,new_pool='equal log-odds mean of previous two and all six new models',
                selection_seed=842,selection_fraction=.5,minimum_gain=.00002,minimum_positive_blocks=4)
    cf=OUT/'config.json'
    if cf.exists():assert json.loads(cf.read_text())==config
    else:cf.write_text(json.dumps(config,indent=2))
    frame,test,i,k=load();ids=frame.id.to_numpy()[k];y=frame.attrition.eq('Yes').to_numpy(dtype='int32')
    names=[]
    for cfg in CONFIGS:
        names.extend([f's{cfg["seed"]}_standard',f's{cfg["seed"]}_extra'])
        if all((OUT/(n+'_val.npz')).exists() for n in names[-2:]):continue
        start=time.perf_counter();print('START preprocessing',cfg,flush=True)
        (a,b,t),_=inputs(frame,test,i,k,encoding_seed=cfg['seed'],smoothing=cfg['smoothing'])
        scale=StandardScaler().fit(a.astype('float32'))
        glm=LogisticRegression(C=cfg['glm_C'],max_iter=700,tol=1e-6).fit(scale.transform(a.astype('float32')),y[i])
        init=[glm.decision_function(scale.transform(x.astype('float32'))) for x in [a,b,t]]
        for extra in [False,True]:
            name=f's{cfg["seed"]}_'+('extra' if extra else 'standard')
            if (OUT/(name+'_val.npz')).exists():continue
            params=dict(n_estimators=cfg['rounds'],learning_rate=.035,num_leaves=cfg['leaves'],max_depth=4,
                min_child_samples=200,reg_lambda=20,colsample_bytree=.7,extra_trees=extra,n_jobs=6,
                random_state=cfg['seed'],verbosity=-1,force_col_wise=True)
            model=LGBMClassifier(**params);model.fit(a,y[i],init_score=init[0])
            p=expit(init[1]+model.predict(b,raw_score=True));tp=expit(init[2]+model.predict(t,raw_score=True))
            np.savez_compressed(OUT/(name+'_val.npz'),id=ids,y=y[k],probability=p)
            np.savez_compressed(OUT/(name+'_test.npz'),id=test.id.to_numpy(),probability=tp)
            joblib.dump(dict(model=model,glm=glm,scaler=scale),OUT/(name+'.joblib'))
            meta=dict(config=cfg,params=params,auc=auc(y[k],p),seconds_since_preprocessing=time.perf_counter()-start,
                      training_rows=len(i),validation_rows=len(k),holdout_used=False)
            (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2));print(name,meta['auc'],flush=True)
    pools=[];pools_test=[]
    for folder,nameset in [(ROOT/'artifacts/v007',['glm_lgb','glm_lgb_extra']),(OUT,names)]:
        for name in nameset:
            pools.append(logit(read(folder/(name+'_val.npz'),ids).clip(1e-6,1-1e-6)))
            pools_test.append(logit(read(folder/(name+'_test.npz'),test.id).clip(1e-6,1-1e-6)))
    pool=np.mean(pools,axis=0);test_pool=np.mean(pools_test,axis=0)
    np.savez_compressed(OUT/'pool_val.npz',id=ids,y=y[k],score=pool)
    np.savez_compressed(OUT/'pool_test.npz',id=test.id.to_numpy(),score=test_pool)
    with np.load(ROOT/'artifacts/v006/common_selected_validation.npz') as z:
        assert np.array_equal(z['id'],ids);base=normal(z['probability'])
    incumbent=.65*base+.35*normal(read(ROOT/'artifacts/v007/glm_lgb_val.npz',ids))
    assert abs(auc(y[k],incumbent)-.8379134602677151)<1e-10
    choose,check=train_test_split(np.arange(len(k)),test_size=.5,stratify=y[k],random_state=842)
    rows=[];candidates={}
    for w in WEIGHTS:
        score=(1-w)*base+w*normal(pool);candidates[w]=score
        gains=[]
        for _,b in StratifiedKFold(5,shuffle=True,random_state=842).split(k,y[k]):
            gains.append(auc(y[k][b],score[b])-auc(y[k][b],incumbent[b]))
        rows.append(dict(weight=w,auc=auc(y[k],score),gain=auc(y[k],score)-auc(y[k],incumbent),
            selection_gain=auc(y[k][choose],score[choose])-auc(y[k][choose],incumbent[choose]),
            check_gain=auc(y[k][check],score[check])-auc(y[k][check],incumbent[check]),block_gains=gains,
            positive_blocks=sum(g>0 for g in gains)))
    # Pick on one half only, require positive change on other half and >=4/5 historical blocks.
    best=max(rows,key=lambda r:r['selection_gain']);score=candidates[best['weight']]
    print('COMPARISON',rows,flush=True)
    passed=best['gain']>config['minimum_gain'] and best['check_gain']>0 and best['positive_blocks']>=4
    result=dict(candidates=rows,selected=best,accepted=passed,holdout_used=False,
        limitation='Both halves and blocks are reused development validation; not a fresh independent test or nested CV.')
    (OUT/'selection.json').write_text(json.dumps(result,indent=2))
    if not passed:print('NO EXPORT: retain submitted v007.',flush=True);return
    reference=pd.read_csv(ROOT/'submissions/submission_v006.csv');assert reference.id.equals(test.id)
    w=best['weight'];s=(1-w)*normal(reference.attrition)+w*normal(test_pool)
    p=np.empty(len(s));p[np.argsort(s,kind='stable')]=np.sort(reference.attrition)
    dest=ROOT/'submissions/submission_v008.csv'
    if dest.exists():raise FileExistsError('Preserve prior v008; use a new explicit version')
    pd.DataFrame({'id':test.id,'attrition':p}).to_csv(dest,index=False)
    saved=pd.read_csv(dest);template=pd.read_csv(ROOT/'sample_submission.csv')
    assert saved.shape==template.shape and saved.columns.equals(template.columns) and saved.id.equals(template.id)
    assert saved.id.is_unique and np.isfinite(saved.attrition).all() and saved.attrition.between(0,1).all()
    meta=dict(**best,rows=len(p),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),kaggle_score=None,kaggle_rank=None,
        holdout_used=False,incumbent='v007',base='v006',new_pool_members=len(pools),new_model_training_rows=len(i),
        limitation=result['limitation'])
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    np.savez_compressed(OUT/'selected_validation.npz',id=ids,y=y[k],score=score)
    print('READY',dest,meta,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=6):main()
