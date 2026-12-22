"""Fixed sample and hyperparameters isolate feature block effects."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/report_analysis';OUT.mkdir(exist_ok=True)
def main():
    raw=pd.read_csv(ROOT/'train.csv');split=np.load(ROOT/'artifacts/splits/split_indices.npz')
    ti,_=train_test_split(split['train'],train_size=100000,stratify=raw.iloc[split['train']].attrition,random_state=941)
    vi=split['validation'];cols=[c for c in raw if c not in ['id','attrition']]
    a=raw.iloc[ti][cols].copy();b=raw.iloc[vi][cols].copy();y=raw.iloc[ti].attrition.eq('Yes').to_numpy();yv=raw.iloc[vi].attrition.eq('Yes').to_numpy()
    nums=list(a.select_dtypes(include='number'));cats=[c for c in cols if c not in nums]
    encoded_a=a.astype(str);encoded_b=b.astype(str)
    for c in cats:
        dtype=pd.CategoricalDtype(categories=a[c].unique());a[c]=a[c].astype(dtype);b[c]=b[c].astype(dtype)
    params=dict(n_estimators=650,learning_rate=.035,num_leaves=15,min_child_samples=200,reg_lambda=20,
                n_jobs=6,random_state=941,verbosity=-1,force_col_wise=True,deterministic=True)
    rows=[]
    for name in ['raw','raw_plus_stair','raw_plus_stair_plus_TE']:
        if name=='raw_plus_stair':
            for c in nums:
                for frame in [a,b]:
                    integer=np.floor(frame[c]);frame[c+'__int']=integer;frame[c+'__frac']=np.round(frame[c]-integer,5)
        if name.endswith('_TE'):
            encoder=TargetEncoder(target_type='binary',smooth=100.,cv=StratifiedKFold(5,shuffle=True,random_state=941))
            ea=encoder.fit_transform(encoded_a,y);eb=encoder.transform(encoded_b)
            for j,c in enumerate(cols):a[c+'__TE']=ea[:,j];b[c+'__TE']=eb[:,j]
        start=time.perf_counter();model=LGBMClassifier(**params);model.fit(a,y)
        p=model.predict_proba(b)[:,1];r=dict(variant=name,train_rows=len(y),validation_rows=len(yv),features=a.shape[1],
            roc_auc=roc_auc_score(yv,p),average_precision=average_precision_score(yv,p),log_loss=log_loss(yv,p),seconds=time.perf_counter()-start)
        rows.append(r);np.savez_compressed(OUT/(name+'_ablation_validation.npz'),id=raw.iloc[vi].id.to_numpy(),y=yv,p=p)
        print(r,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'controlled_ablation.csv',index=False,encoding='utf-8-sig')
    (OUT/'controlled_ablation_config.json').write_text(json.dumps(dict(parameters=params,seed=941,train_rows=100000,
        encoding='five internal folds; all raw values converted to str; smoothing 100',final_holdout_used=False),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=6):main()
