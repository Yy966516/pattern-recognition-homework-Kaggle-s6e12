"""Five outer folds, five inner folds for exact-value target encoding.

Uses only development rows (train + validation). Final holdout remains excluded.
Static feature vocabulary uses development/test values, but no test labels.
"""
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v006';OUT.mkdir(exist_ok=True)
CFG={'outer_folds':5,'inner_encoding_folds':5,'seed':62026,'smoothing':100.,
     'lgb_raw':{'n_estimators':1050,'learning_rate':.035,'num_leaves':15,'max_depth':4,'min_child_samples':250,'reg_lambda':20.,'colsample_bytree':.9},
     'lgb_te':{'n_estimators':850,'learning_rate':.035,'num_leaves':11,'max_depth':4,'min_child_samples':350,'reg_lambda':25.,'colsample_bytree':.9}}

def main():
    start=time.perf_counter()
    raw=pd.read_csv(ROOT/'train.csv');test=pd.read_csv(ROOT/'test.csv')
    with np.load(ROOT/'artifacts/splits/split_indices.npz') as z:
        dev=np.sort(np.r_[z['train'],z['validation']]);holdout=z['holdout']
    assert not np.intersect1d(dev,holdout).size
    frame=raw.iloc[dev].reset_index(drop=True);del raw
    y=frame.attrition.eq('Yes').to_numpy(dtype='int32');ids=frame.id.to_numpy()
    cols=[c for c in frame if c not in ['id','attrition']]
    nums=list(frame[cols].select_dtypes(include='number'));cats=[c for c in cols if c not in nums]
    n=len(frame)
    joined=pd.concat([frame[cols],test[cols]],ignore_index=True)
    code_columns=[];encoding_names=[]
    for c in cols:
        code_columns.append(pd.factorize(joined[c],sort=False)[0]);encoding_names.append(c)
    stair=[];stair_names=[]
    for c in nums:
        values=joined[c].to_numpy(dtype='float64')
        integer=np.floor(values);fraction=np.round(values-integer,5)
        stair.extend([integer,fraction]);stair_names.extend([c+'__int',c+'__frac'])
        if joined[c].nunique()>20:
            code_columns.append(pd.factorize(integer,sort=False)[0]);encoding_names.append(c+'__int')
    codes=np.column_stack(code_columns).astype('int32')
    numeric=joined[nums].to_numpy(dtype='float32')
    catcodes=codes[:,[cols.index(c) for c in cats]].astype('float32')
    static=np.column_stack([numeric,catcodes,np.column_stack(stair)]).astype('float32')
    groups=(joined.department.astype(str)+'|'+joined.job_level.astype(str))
    group_codes=pd.factorize(groups,sort=False)[0]
    surprise_cols=['engagement_score','burnout_score','overtime_hours_per_week','manager_support_score','work_life_balance_score']
    def surprises(train_rows):
        result=[]
        for c in surprise_cols:
            data=joined[c].to_numpy(dtype=float)
            med=pd.Series(data[train_rows]).groupby(group_codes[train_rows]).median()
            expected=med.reindex(group_codes).fillna(np.median(data[train_rows])).to_numpy()
            result.append(data-expected)
        return np.column_stack(result).astype('float32')
    def encode(train_rows,eval_rows,fold):
        inner=list(StratifiedKFold(5,shuffle=True,random_state=CFG['seed']+fold).split(train_rows,y[train_rows]))
        a=np.empty((len(train_rows),codes.shape[1]),dtype='float32')
        b=np.empty((len(eval_rows),codes.shape[1]),dtype='float32')
        t=np.empty((len(test),codes.shape[1]),dtype='float32')
        for j in range(codes.shape[1]):
            c=codes[:,j];size=int(c.max())+1
            def mapping(rows):
                prior=y[rows].mean();ct=np.bincount(c[rows],minlength=size);sy=np.bincount(c[rows],weights=y[rows],minlength=size)
                return (sy+CFG['smoothing']*prior)/(ct+CFG['smoothing'])
            full=mapping(train_rows);b[:,j]=full[c[eval_rows]];t[:,j]=full[c[n:]]
            for i,k in inner:a[k,j]=mapping(train_rows[i])[c[train_rows[k]]]
        return a,b,t
    config_path=OUT/'config.json'
    if config_path.exists():assert json.loads(config_path.read_text())==CFG
    else:config_path.write_text(json.dumps(CFG,indent=2))
    fold_id=np.full(n,-1,dtype='int8');pred={k:np.zeros(n) for k in ['glm','raw_stair','value_te']};test_pred={k:[] for k in pred};metrics=[]
    folds=list(StratifiedKFold(5,shuffle=True,random_state=CFG['seed']).split(dev,y))
    for f,(i,k) in enumerate(folds):
        path=OUT/f'fold_{f+1}.npz';fold_id[k]=f
        if path.exists():
            with np.load(path) as z:
                assert np.array_equal(z['validation_id'],ids[k])
                for name in pred:pred[name][k]=z[name+'_val'];test_pred[name].append(z[name+'_test'])
            print('RESUME',f+1,flush=True);continue
        print('START outer fold',f+1,'seconds',round(time.perf_counter()-start),flush=True)
        A,B,T=encode(i,k,f)
        A=logit(np.clip(A,1e-5,1-1e-5));B=logit(np.clip(B,1e-5,1-1e-5));T=logit(np.clip(T,1e-5,1-1e-5))
        scaler=StandardScaler().fit(A)
        model=LogisticRegression(C=.1,max_iter=600,tol=1e-6)
        model.fit(scaler.transform(A),y[i])
        pred['glm'][k]=model.predict_proba(scaler.transform(B))[:,1]
        test_pred['glm'].append(model.predict_proba(scaler.transform(T))[:,1])
        sup=surprises(i)
        base=np.column_stack([static,sup])
        for name,key in [('raw_stair','lgb_raw'),('value_te','lgb_te')]:
            model=LGBMClassifier(**CFG[key],objective='binary',n_jobs=6,random_state=CFG['seed']+f,
                verbosity=-1,force_col_wise=True,deterministic=True)
            if name=='raw_stair':train_x,valid_x,test_x=base[i],base[k],base[n:]
            else:train_x,valid_x,test_x=np.column_stack([base[i],A]),np.column_stack([base[k],B]),np.column_stack([base[n:],T])
            # Fixed tree count, no outer-fold early stopping.
            model.fit(train_x,y[i],categorical_feature=list(range(len(nums),len(nums)+len(cats))))
            pred[name][k]=model.predict_proba(valid_x)[:,1];test_pred[name].append(model.predict_proba(test_x)[:,1])
            print('FOLD',f+1,name,'AUC',roc_auc_score(y[k],pred[name][k]),flush=True)
        checkpoint={'validation_id':ids[k]}
        for name in pred:
            checkpoint[name+'_val']=pred[name][k];checkpoint[name+'_test']=test_pred[name][-1]
        np.savez_compressed(path,**checkpoint)
        print('SAVED fold',f+1,'elapsed',round(time.perf_counter()-start),flush=True)
    assert np.all(fold_id>=0)
    for name in pred:
        np.savez_compressed(OUT/(name+'_oof.npz'),id=ids,y=y,fold=fold_id,p=pred[name])
        np.savez_compressed(OUT/(name+'_test.npz'),id=test.id.to_numpy(),p=np.mean(test_pred[name],axis=0))
        metrics.append(dict(model=name,outer_oof_auc=roc_auc_score(y,pred[name]),log_loss=log_loss(y,pred[name])))
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
    (OUT/'manifest.json').write_text(json.dumps(dict(development_rows=n,final_holdout_rows=len(holdout),
        holdout_used=False,encoding_features=encoding_names,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        train_indices_sha256=hashlib.sha256(dev.astype('<i8').tobytes()).hexdigest(),seconds=time.perf_counter()-start),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=6):main()
