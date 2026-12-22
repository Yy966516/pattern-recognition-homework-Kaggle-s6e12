"""Full-training RealMLP complementarity experiment. Final holdout excluded."""
from pathlib import Path
import json,time,hashlib,argparse
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import train_test_split,StratifiedKFold
from threadpoolctl import threadpool_limits
from v7_experiments import load,inputs,normal,REAL

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/v009'
WEIGHTS=[.10,.20,.35,.50]
CONFIGS=[dict(view='A',seed=42,lr=.073),dict(view='B',seed=43,lr=.05)]

def fit_models():
    import torch,cloudpickle
    from pytabkit import RealMLP_TD_Classifier
    torch.set_num_threads(6)
    frame,test,i,k=load()
    for cfg in CONFIGS:
        name=f"realmlp_{cfg['view']}_s{cfg['seed']}"
        if (OUT/(name+'.json')).exists():continue
        start=time.perf_counter()
        print('START',name,'preprocessing',flush=True)
        (a,b,t),y=inputs(frame,test,i,k,view=cfg['view'])
        params=dict(REAL,n_ens=8,lr=cfg['lr'],random_state=cfg['seed'])
        print('FIT',name,a.shape,'members',params['n_ens'],flush=True)
        model=RealMLP_TD_Classifier(**params)
        model.fit(a,y[i])
        print('PREDICT',name,flush=True)
        p=model.predict_proba(b)[:,1];tp=model.predict_proba(t)[:,1]
        np.savez_compressed(OUT/(name+'_val.npz'),id=frame.id.to_numpy()[k],y=y[k],probability=p)
        np.savez_compressed(OUT/(name+'_test.npz'),id=test.id.to_numpy(),probability=tp)
        with (OUT/(name+'.pkl')).open('wb') as f:cloudpickle.dump(model,f)
        meta=dict(config=cfg,params=params,auc=auc(y[k],p),seconds=time.perf_counter()-start,
                  training_rows=len(i),validation_rows=len(k),features=a.shape[1],holdout_used=False,
                  scope='Full fixed training partition; two views, one seed each, not full reference fivefold reproduction.')
        (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2))
        print('DONE',name,meta,flush=True)
        del model,a,b,t

def select():
    with np.load(ROOT/'artifacts/v008/selected_validation.npz') as z:
        ids,y,base=(z[n].copy() for n in ['id','y','score'])
    test=pd.read_csv(ROOT/'test.csv',usecols=['id'])
    ps=[];ts=[];names=[]
    for cfg in CONFIGS:
        name=f"realmlp_{cfg['view']}_s{cfg['seed']}"
        with np.load(OUT/(name+'_val.npz')) as z:
            assert np.array_equal(ids,z['id']) and np.array_equal(y,z['y'])
            ps.append(logit(z['probability'].clip(1e-6,1-1e-6)))
        with np.load(OUT/(name+'_test.npz')) as z:
            assert np.array_equal(test.id,z['id'])
            ts.append(logit(z['probability'].clip(1e-6,1-1e-6)))
        names.append(name)
    # The two-view mean is fixed in advance; do not select individual view by validation.
    pool=np.mean(ps,axis=0);test_pool=np.mean(ts,axis=0)
    np.savez_compressed(OUT/'pool_val.npz',id=ids,y=y,score=pool)
    np.savez_compressed(OUT/'pool_test.npz',id=test.id,score=test_pool)
    choose,check=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=942)
    rows=[];predictions={}
    for w in WEIGHTS:
        p=(1-w)*normal(base)+w*normal(pool);predictions[w]=p
        groups=[auc(y[b],p[b])-auc(y[b],base[b]) for _,b in StratifiedKFold(5,shuffle=True,random_state=942).split(y,y)]
        rows.append(dict(weight=w,auc=auc(y,p),gain=auc(y,p)-auc(y,base),
            selection_gain=auc(y[choose],p[choose])-auc(y[choose],base[choose]),
            check_gain=auc(y[check],p[check])-auc(y[check],base[check]),
            block_gains=groups,positive_blocks=sum(g>0 for g in groups)))
    best=max(rows,key=lambda r:r['selection_gain'])
    accepted=best['gain']>=.00005 and best['check_gain']>0 and best['positive_blocks']>=4
    result=dict(baseline_auc=auc(y,base),pool_auc=auc(y,pool),candidates=rows,selected=best,accepted=accepted,
                limitation='Repeated historical development validation, not new independent CV; final holdout excluded.')
    (OUT/'selection.json').write_text(json.dumps(result,indent=2));print('SELECTION',result,flush=True)
    if not accepted:
        print('NO EXPORT: keep submitted v008.',flush=True);return
    prior=pd.read_csv(ROOT/'submissions/submission_v008.csv')
    assert prior.id.equals(test.id)
    # Reconstruct original pre-mapping v008 test score to match validation composition.
    oldmeta=json.loads((ROOT/'submissions/submission_v008.json').read_text())
    v6=pd.read_csv(ROOT/'submissions/submission_v006.csv')
    with np.load(ROOT/'artifacts/v008/pool_test.npz') as z:
        assert np.array_equal(test.id,z['id'])
        oldscore=(1-oldmeta['weight'])*normal(v6.attrition)+oldmeta['weight']*normal(z['score'])
    w=best['weight'];s=(1-w)*normal(oldscore)+w*normal(test_pool)
    p=np.empty(len(s));p[np.argsort(s,kind='stable')]=np.sort(prior.attrition)
    path=ROOT/'submissions/submission_v009.csv'
    if path.exists():raise FileExistsError('Preserve previous v009')
    pd.DataFrame(dict(id=test.id,attrition=p)).to_csv(path,index=False)
    saved=pd.read_csv(path);template=pd.read_csv(ROOT/'sample_submission.csv')
    assert saved.shape==template.shape and saved.columns.equals(template.columns)
    assert saved.id.equals(template.id) and saved.id.is_unique
    assert np.isfinite(saved.attrition).all() and saved.attrition.between(0,1).all()
    meta=dict(**best,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(saved),models=names,
              kaggle_score=None,kaggle_rank=None,incumbent='v008',holdout_used=False,limitation=result['limitation'])
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    np.savez_compressed(OUT/'selected_validation.npz',id=ids,y=y,score=predictions[w])
    print('READY',path,flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(models=CONFIGS,n_ens=8,n_epochs=3,weights=WEIGHTS,min_gain=.00005,split_seed=942)
    path=OUT/'config.json'
    if path.exists():assert json.loads(path.read_text())==config
    else:path.write_text(json.dumps(config,indent=2))
    with threadpool_limits(limits=6):
        fit_models();select()

if __name__=='__main__':main()
