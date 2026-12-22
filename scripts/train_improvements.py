"""Full training-partition models and validation-selected rank/probability blend.

Never evaluates or trains on the final holdout partition. Trial predictions and
all blend searches are retained; public leaderboard is not the tuning objective.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'8')
from pathlib import Path
import hashlib
import json
import time
import warnings
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder,SplineTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,brier_score_loss
from pandas.api.types import is_numeric_dtype,is_bool_dtype
from lightgbm import LGBMClassifier,early_stopping,record_evaluation
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/improvements'


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def scores(y,p):
    return dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
                log_loss=log_loss(y,p),brier_score=brier_score_loss(y,p))


def prepare(x,kind,cats):
    x=x.copy()
    if kind=='catboost':
        for c in cats:x[c]=x[c].astype(str)
    elif kind=='lightgbm':
        for c in cats:x[c]=pd.Categorical(x[c].astype(str),categories=category_levels[c])
    return x


def build(trial,x,cats,rounds=None):
    params=dict(trial['params']);kind=trial['kind']
    if kind=='spline':
        numeric=[c for c in x if c not in cats]
        # A regularized generalized additive classifier; no ID or target encodings.
        numeric_pipe=Pipeline([('spline',SplineTransformer(n_knots=params['n_knots'],degree=3,
            knots='quantile',include_bias=False,extrapolation='linear',sparse_output=True)),
            ('scale',StandardScaler(with_mean=False))])
        pre=ColumnTransformer([('numeric',numeric_pipe,numeric),('category',OneHotEncoder(
            handle_unknown='ignore',sparse_output=True),cats)],sparse_threshold=1.0)
        return Pipeline([('preprocessor',pre),('model',LogisticRegression(C=params['C'],
            max_iter=500,solver='lbfgs',tol=1e-5,random_state=42))])
    if kind=='lightgbm':
        if rounds:params['n_estimators']=rounds
        return LGBMClassifier(**params,objective='binary',verbosity=-1,n_jobs=8,
                              random_state=42,deterministic=True,force_col_wise=True)
    if rounds:params['iterations']=rounds
    return CatBoostClassifier(**params,loss_function='Logloss',eval_metric='AUC',
        thread_count=8,random_seed=42,cat_features=cats,verbose=False,allow_writing_files=False)


def main():
    global category_levels
    cfg=json.loads((ROOT/'configs/improvement_models.json').read_text(encoding='utf-8'))
    base=json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
    for folder in [OUT,OUT/'models',OUT/'predictions',OUT/'curves']:folder.mkdir(parents=True,exist_ok=True)
    manifest={'config_sha256':sha(ROOT/'configs/improvement_models.json'),'data_sha256':sha(ROOT/'train.csv'),
        'split_sha256':sha(ROOT/base['split']['output']),'script_sha256':sha(Path(__file__)),
        'scope':'70% train fitting; 15% validation selection; final 15% holdout untouched',
        'python':sys.version}
    mp=OUT/'manifest.json'
    if mp.exists():
        old=json.loads(mp.read_text(encoding='utf-8'))
        if old!=manifest:raise ValueError('Run configuration changed; archive prior run first')
    else:write(mp,manifest)
    with np.load(ROOT/base['split']['output']) as z:ti=z['train'];vi=z['validation'];hi=z['holdout']
    assert not np.intersect1d(np.r_[ti,vi],hi).size
    raw=pd.read_csv(ROOT/'train.csv')
    features=[c for c in raw if c not in ['id','attrition']]
    x=raw.iloc[ti][features].reset_index(drop=True);xv=raw.iloc[vi][features].reset_index(drop=True)
    mapping=base['data']['target_mapping']
    y=raw.iloc[ti].attrition.map(mapping).to_numpy();yv=raw.iloc[vi].attrition.map(mapping).to_numpy()
    ids=raw.iloc[vi].id.to_numpy()
    # Do not extract holdout labels; refit below reconstructs only train + validation.
    del raw
    cats=[c for c in features if not is_numeric_dtype(x[c]) or is_bool_dtype(x[c])]
    category_levels={c:sorted(x[c].astype(str).unique()) for c in cats}
    write(OUT/'category_levels.json',category_levels)
    results=[];predictions={}
    for trial in cfg['trials']:
        name=trial['name'];kind=trial['kind'];rp=OUT/f'{name}.json'
        if rp.exists():
            result=json.loads(rp.read_text(encoding='utf-8'))
            with np.load(OUT/'predictions'/f'{name}.npz') as z:predictions[name]=z['probability']
            results.append(result);print('RESUME',name,result['roc_auc'],flush=True);continue
        print('START',name,flush=True);start=time.perf_counter()
        a=prepare(x,kind,cats);b=prepare(xv,kind,cats);model=build(trial,a,cats)
        curves={}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if kind=='lightgbm':model.fit(a,y,eval_set=[(b,yv)],eval_metric='auc',
                callbacks=[early_stopping(cfg['early_stopping_rounds'],first_metric_only=True,verbose=False),record_evaluation(curves)])
            elif kind=='catboost':
                model.fit(a,y,eval_set=(b,yv),early_stopping_rounds=cfg['early_stopping_rounds'],use_best_model=True)
                curves=model.get_evals_result()
            else:model.fit(a,y)
        fit_time=time.perf_counter()-start
        start=time.perf_counter();p=model.predict_proba(b)[:,1];predict_time=time.perf_counter()-start
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        rounds=int(model.best_iteration_) if kind=='lightgbm' else int(model.tree_count_) if kind=='catboost' else None
        result={'model':name,'kind':kind,'training_rows':len(y),'validation_rows':len(yv),
            **scores(yv,p),'train_seconds':fit_time,'validation_prediction_seconds':predict_time,
            'best_rounds':rounds,'parameters':trial['params'],'warnings':sorted(set(str(w.message) for w in caught))}
        joblib.dump(model,OUT/'models'/f'{name}.joblib',compress=3)
        np.savez_compressed(OUT/'predictions'/f'{name}.npz',id=ids,y=yv,probability=p)
        write(OUT/'curves'/f'{name}.json',curves);write(rp,result)
        predictions[name]=p;results.append(result)
        pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in results]).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
        print(f'DONE {name} AUC={result["roc_auc"]:.7f} AP={result["average_precision"]:.6f} fit={fit_time:.1f}s rounds={rounds}',flush=True)
        del a,b,model

    best=max(results,key=lambda r:r['roc_auc'])
    selected={'method':'single','models':[best['model']],'weight_second':0.0,'validation_auc':best['roc_auc']}
    # Predeclared exhaustive pairs, two blend types, nine interior weights.
    names=list(predictions);search=[]
    ranked={n:rankdata(p,method='average')/len(p) for n,p in predictions.items()}
    for i,n1 in enumerate(names):
        for n2 in names[i+1:]:
            for method in cfg['blend']['methods']:
                bank=predictions if method=='probability' else ranked
                for w in np.arange(cfg['blend']['weight_step'],1,cfg['blend']['weight_step']):
                    p=(1-w)*bank[n1]+w*bank[n2];auc=roc_auc_score(yv,p)
                    row={'method':method,'models':[n1,n2],'weight_second':round(float(w),2),'validation_auc':auc}
                    search.append(row)
                    if auc>selected['validation_auc'] and auc>best['roc_auc']+cfg['blend']['minimum_validation_gain']:selected=row
    pd.DataFrame(search).to_csv(OUT/'blend_search.csv',index=False,encoding='utf-8-sig')
    write(OUT/'selected_strategy.json',selected)
    print('SELECTED',json.dumps(selected),flush=True)
    if selected['method']=='single':pv=predictions[selected['models'][0]]
    else:
        bank=predictions if selected['method']=='probability' else ranked
        n1,n2=selected['models'];w=selected['weight_second'];pv=(1-w)*bank[n1]+w*bank[n2]
    np.savez_compressed(OUT/'predictions/selected_validation.npz',id=ids,y=yv,probability=pv)

    # New submission uses all DEVELOPMENT rows, never holdout rows; fixed tree counts.
    raw=pd.read_csv(ROOT/'train.csv');dev=np.sort(np.r_[ti,vi])
    xd=raw.iloc[dev][features].reset_index(drop=True);yd=raw.iloc[dev].attrition.map(mapping).to_numpy();del raw
    test=pd.read_csv(ROOT/'test.csv');template=pd.read_csv(ROOT/'sample_submission.csv')
    assert test.id.equals(template.id)
    pt={};refit=[]
    for name in selected['models']:
        trial=next(t for t in cfg['trials'] if t['name']==name)
        result=next(r for r in results if r['model']==name)
        dest=OUT/'models'/f'{name}_development_refit.joblib'
        predfile=OUT/'predictions'/f'{name}_test.npz'
        if dest.exists() and predfile.exists():
            with np.load(predfile) as z:pt[name]=z['probability']
            continue
        print('REFIT',name,'rows',len(yd),flush=True);start=time.perf_counter()
        a=prepare(xd,trial['kind'],cats);b=prepare(test[features],trial['kind'],cats)
        model=build(trial,a,cats,result['best_rounds']);model.fit(a,yd)
        p=model.predict_proba(b)[:,1];pt[name]=p
        np.savez_compressed(predfile,id=test.id.to_numpy(),probability=p)
        joblib.dump(model,dest,compress=3)
        refit.append({'model':name,'seconds':time.perf_counter()-start,'rows':len(yd)})
        print('REFIT DONE',name,'seconds',refit[-1]['seconds'],flush=True)
        del model,a,b
    if selected['method']=='single':p=pt[selected['models'][0]]
    else:
        bank=pt if selected['method']=='probability' else {n:rankdata(p,method='average')/len(p) for n,p in pt.items()}
        n1,n2=selected['models'];w=selected['weight_second'];p=(1-w)*bank[n1]+w*bank[n2]
    dest=ROOT/'submissions/submission_v002_improved.csv'
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    pd.DataFrame({'id':test.id,'attrition':p}).to_csv(dest,index=False)
    written=pd.read_csv(dest)
    assert list(written)==['id','attrition'] and written.id.equals(template.id) and len(written)==299867
    write(dest.with_suffix('.json'),{'file':dest.name,'strategy':selected,'refit_training_rows':len(yd),
        'holdout_used':False,'rows':len(p),'sha256':sha(dest),'probability_min':float(p.min()),
        'probability_max':float(p.max()),'refit_runs':refit,'kaggle_score':None,'kaggle_rank':None,
        'note':'Validation score belongs to 70% training fits; submission refits on train+validation. Rank blending outputs ranking scores, not calibrated risk probabilities.'})
    print('SUBMISSION READY',dest,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=8):main()
