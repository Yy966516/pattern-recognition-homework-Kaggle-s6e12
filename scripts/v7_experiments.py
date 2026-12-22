"""v007: bounded new-representation trials. Historical validation, holdout excluded.

References are recipes only: all predictions here are fitted locally.
"""
from pathlib import Path
import argparse,json,time,hashlib,warnings
import numpy as np
import pandas as pd
from scipy.special import logit,expit,ndtri
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
import joblib

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v007'
NOMINAL=['gender','marital_status','education_level','department','job_role','work_mode','uses_ai_tools_at_work']
SCORES=['manager_support_score','burnout_score','engagement_score','work_life_balance_score','last_review_score','perceived_ai_job_risk']
PAIRS=[('engagement_score','performance_rating'),('overtime_hours_per_week','work_life_balance_score'),('engagement_score','salary_hike_pct')]
INT_PAIRS=[('engagement_score','overtime_hours_per_week'),('burnout_score','overtime_hours_per_week'),('overtime_hours_per_week','perceived_ai_job_risk'),('overtime_hours_per_week','work_mode'),('overtime_hours_per_week','job_level'),('overtime_hours_per_week','performance_rating'),('burnout_score','work_life_balance_score'),('engagement_score','manager_support_score')]
REAL=dict(device='cpu',verbosity=0,val_fraction=0.,use_early_stopping=False,n_ens=4,n_epochs=3,batch_size=288,
    lr=.073,wd=.038,sq_mom=.988,lr_sched='flat_anneal',wd_sched='cos_log_15',first_layer_lr_factor=.25,
    embedding_size=5,max_one_hot_cat_size=16,hidden_sizes=[512,256,128],act='silu',p_drop=.05,p_drop_sched='pow5',
    plr_hidden_1=16,plr_hidden_2=8,plr_act_name='gelu',plr_lr_factor=.1151,plr_sigma=.75,ls_eps=.01,
    ls_eps_sched='sqrt_cos',add_front_scale=False,bias_init_mode='neg-uniform-dynamic-2',
    tfms=['one_hot','median_center','robust_scale','smooth_clip','embedding','l2_normalize'])

def normal(p):return ndtri((rankdata(p)-.5)/len(p))

def load():
    raw=pd.read_csv(ROOT/'train.csv');test=pd.read_csv(ROOT/'test.csv')
    split=np.load(ROOT/'artifacts/splits/split_indices.npz')
    tr,va=split['train'],split['validation'];dev=np.sort(np.r_[tr,va])
    assert not np.intersect1d(dev,split['holdout']).size
    # Discard holdout feature rows and labels before constructing any model inputs.
    frame=raw.iloc[dev].reset_index(drop=True);del raw
    index=pd.Series(np.arange(len(frame)),index=dev)
    return frame,test,index.loc[tr].to_numpy(),index.loc[va].to_numpy()

def inputs(frame,test,i,k,view='B',encoding_seed=742,smoothing=20):
    cols=[c for c in frame if c not in ['id','attrition']]
    full=pd.concat([frame[cols],test[cols]],ignore_index=True);n=len(frame)
    nums=[c for c in cols if c not in NOMINAL];decs=[c for c in nums if full[c].dtype.kind=='f']
    base=full[nums].astype('float32').copy()
    cats=['gender','marital_status','department','job_role','work_mode']
    base['education_ord']=full.education_level.map({'High School':0,'Bachelors':1,'Masters':2,'PhD':3})
    base['uses_ai_tools']=full.uses_ai_tools_at_work.astype(str).str.lower().eq('true').astype(int)
    for c in cats:base[c]=pd.factorize(full[c],sort=True)[0]
    stairs=SCORES+['overtime_hours_per_week']
    if view=='B':stairs+=['salary_hike_pct','years_at_company','total_working_years','years_since_promotion']
    for c in stairs:
        base[c+'__int']=np.floor(full[c]+1e-9)
        base[c+'__frac']=(full[c]-base[c+'__int']).round(1)
        base[c+'__is_int']=base[c+'__frac'].eq(0).astype('int8')
    keys={c:pd.factorize(full[c])[0] for c in cols}
    for c in decs:
        keys[c+'__int']=pd.factorize(np.floor(full[c]+1e-9))[0]
        keys[c+'__digit']=pd.factorize(np.rint(full[c]*10).astype('int64')%10)[0]
    for a,b in PAIRS:keys[a+'__x__'+b]=pd.factorize(full[a].astype(str)+'|'+full[b].astype(str))[0]
    if view=='B':
        for a,b in INT_PAIRS:
            def iv(c):return np.floor(full[c]+1e-9).astype('int64').astype(str) if c in decs else full[c].astype(str)
            keys[a+'__x__'+b+'__int']=pd.factorize(iv(a)+'|'+iv(b))[0]
    y=frame.attrition.eq('Yes').to_numpy(dtype='int32')
    inner=list(StratifiedKFold(5,shuffle=True,random_state=encoding_seed).split(i,y[i]))
    arrays=[np.empty((len(r),len(keys)),dtype='float32') for r in [i,k,np.arange(n,len(full))]]
    for j,codes in enumerate(keys.values()):
        size=int(codes.max())+1
        def rates(rows):
            ct=np.bincount(codes[rows],minlength=size);s=np.bincount(codes[rows],weights=y[rows],minlength=size)
            return (s+smoothing*y[rows].mean())/(ct+smoothing)
        for a,b in inner:arrays[0][b,j]=rates(i[a])[codes[i[b]]]
        mapping=rates(i)
        arrays[1][:,j]=mapping[codes[k]];arrays[2][:,j]=mapping[codes[n:]]
    result=[]
    for rows,encoded in zip([i,k,np.arange(n,len(full))],arrays):
        x=base.iloc[rows].reset_index(drop=True).copy()
        for j,name in enumerate(keys):x['te_'+name]=logit(np.clip(encoded[:,j],1e-6,1-1e-6))
        for c in cats+['education_ord','uses_ai_tools']:x[c]=pd.Categorical(x[c],categories=sorted(base[c].unique()))
        result.append(x)
    return result,y

def save(name,frame,test,k,p,t,meta):
    np.savez_compressed(OUT/(name+'_val.npz'),id=frame.id.to_numpy()[k],y=frame.attrition.eq('Yes').to_numpy()[k],probability=p)
    np.savez_compressed(OUT/(name+'_test.npz'),id=test.id.to_numpy(),probability=t)
    meta.update(validation_auc=auc(frame.attrition.eq('Yes').to_numpy()[k],p),holdout_used=False,
        evaluation_scope='reused historical validation; not independent final evaluation')
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2))
    print(name,meta,flush=True)

def trees(frame,test,i,k):
    y=frame.attrition.eq('Yes').to_numpy(dtype='int32')
    cols=[c for c in test if c!='id'];cats=[c for c in cols if c in NOMINAL]
    for digit in [False,True]:
        name='cat_digit' if digit else 'cat_raw'
        if (OUT/(name+'_val.npz')).exists():continue
        start=time.perf_counter();x=frame[cols].copy();t=test[cols].copy()
        for z in [x,t]:
            for c in cats:z[c]=z[c].astype(str)
            if digit:
                for c in frame[cols].select_dtypes(include='float'):z[c+'__digit']=np.rint(z[c]*10).astype('int64')%10
                z['income_digit']=z.monthly_income%10
        model=CatBoostClassifier(iterations=650,depth=6,learning_rate=.07,l2_leaf_reg=8,loss_function='Logloss',
              random_seed=42,thread_count=6,allow_writing_files=False,verbose=False,one_hot_max_size=32)
        print('START',name,flush=True);model.fit(x.iloc[i],y[i],cat_features=cats)
        p=model.predict_proba(x.iloc[k])[:,1];tp=model.predict_proba(t)[:,1]
        joblib.dump(model,OUT/(name+'.joblib'))
        save(name,frame,test,k,p,tp,dict(seconds=time.perf_counter()-start,training_rows=len(i),features=x.shape[1],params=model.get_params()))
    (a,b,t),y=inputs(frame,test,i,k)
    scaler=StandardScaler().fit(a.astype('float32'))
    glm=LogisticRegression(C=.5,max_iter=700,tol=1e-6).fit(scaler.transform(a.astype('float32')),y[i])
    init=[glm.decision_function(scaler.transform(x.astype('float32'))) for x in [a,b,t]]
    for extra in [False,True]:
        name='glm_lgb_extra' if extra else 'glm_lgb'
        if (OUT/(name+'_val.npz')).exists():continue
        start=time.perf_counter();print('START',name,a.shape,flush=True)
        model=LGBMClassifier(n_estimators=850,learning_rate=.035,num_leaves=8,max_depth=4,min_child_samples=200,
              reg_lambda=20,colsample_bytree=.7,extra_trees=extra,n_jobs=6,random_state=742,verbosity=-1,force_col_wise=True)
        model.fit(a,y[i],init_score=init[0])
        p=expit(init[1]+model.predict(b,raw_score=True));tp=expit(init[2]+model.predict(t,raw_score=True))
        joblib.dump(dict(model=model,glm=glm,scaler=scaler),OUT/(name+'.joblib'))
        save(name,frame,test,k,p,tp,dict(seconds=time.perf_counter()-start,training_rows=len(i),features=a.shape[1],params=model.get_params()))

def real(frame,test,i,k,pilot=False):
    import torch
    from pytabkit import RealMLP_TD_Classifier
    torch.set_num_threads(6)
    name='realmlp_pilot' if pilot else 'realmlp'
    if (OUT/(name+'_val.npz')).exists():return
    if pilot:
        from sklearn.model_selection import train_test_split
        i,_=train_test_split(i,train_size=100000,stratify=frame.attrition.iloc[i],random_state=742)
    start=time.perf_counter();print('START',name,'preprocessing',flush=True)
    (a,b,t),y=inputs(frame,test,i,k,view='A')
    print('START',name,'FIT',a.shape,'seconds',time.perf_counter()-start,flush=True)
    model=RealMLP_TD_Classifier(**REAL,random_state=42)
    model.fit(a,y[i])
    p=model.predict_proba(b)[:,1];tp=model.predict_proba(t)[:,1]
    save(name,frame,test,k,p,tp,dict(seconds=time.perf_counter()-start,training_rows=len(i),features=a.shape[1],params=REAL,
         adaptation='single input view A, single seed, four ensemble members; not full reference reproduction'))
    import cloudpickle
    with (OUT/(name+'.pkl')).open('wb') as stream:cloudpickle.dump(model,stream)

def select(frame,test,k):
    with np.load(ROOT/'artifacts/v006/common_selected_validation.npz') as z:
        ids,y,inc=z['id'],z['y'],z['probability']
    assert np.array_equal(ids,frame.id.to_numpy()[k])
    incumbent=pd.read_csv(ROOT/'submissions/submission_v006.csv')
    assert incumbent.id.equals(test.id)
    rows=[];best=None
    for path in sorted(OUT.glob('*_val.npz')):
        name=path.name[:-8]
        if 'pilot' in name or name=='selected':continue
        with np.load(path) as z:
            assert np.array_equal(z['id'],ids) and np.array_equal(z['y'],y)
            p=z['probability']
        base=normal(inc);candidate=normal(p)
        for w in [.05,.10,.20,.35]:
            score=(1-w)*base+w*candidate;gain=auc(y,score)-auc(y,inc)
            folds=list(StratifiedKFold(5,shuffle=True,random_state=742).split(y,y))
            gains=[auc(y[b],score[b])-auc(y[b],inc[b]) for a,b in folds]
            row=dict(name=name,weight=w,auc=auc(y,score),gain=gain,positive_blocks=sum(g>0 for g in gains),block_gains=gains)
            rows.append(row)
            # All blocks are historical development diagnostics, not fresh held-out folds.
            if gain>1e-5 and sum(g>0 for g in gains)>=4 and (best is None or gain>best['gain']):best=row
    (OUT/'blend_comparison.json').write_text(json.dumps(rows,indent=2))
    pd.DataFrame([{k:v for k,v in r.items() if k!='block_gains'} for r in rows]).to_csv(OUT/'blend_comparison.csv',index=False)
    print('TOP',sorted(rows,key=lambda r:r['auc'],reverse=True)[:6],flush=True)
    if best is None:
        print('No sufficiently consistent development gain; retain v006.',flush=True);return
    with np.load(OUT/(best['name']+'_test.npz')) as z:
        assert np.array_equal(z['id'],test.id)
        score=(1-best['weight'])*normal(incumbent.attrition)+best['weight']*normal(z['probability'])
    p=np.empty(len(score));p[np.argsort(score,kind='stable')]=np.sort(incumbent.attrition)
    dest=ROOT/'submissions/submission_v007.csv'
    if dest.exists():
        previous=json.loads(dest.with_suffix('.json').read_text())
        if previous.get('name')!=best['name'] or previous.get('weight')!=best['weight']:
            dest=ROOT/'submissions/submission_v008.csv'
    pd.DataFrame({'id':test.id,'attrition':p}).to_csv(dest,index=False)
    check=pd.read_csv(dest);assert check.id.equals(test.id) and check.id.is_unique
    assert check.shape==(len(test),2) and np.isfinite(check.attrition).all() and check.attrition.between(0,1).all()
    meta=dict(**best,rows=len(p),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),kaggle_score=None,kaggle_rank=None,
         holdout_used=False,incumbent='v006',new_model_training_rows=489782,
         limitation='Candidate and weights selected on reused historical validation. Block stability is diagnostic, not fresh CV. New model not refitted on validation.')
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    with np.load(OUT/(best['name']+'_val.npz')) as z:
        s=(1-best['weight'])*normal(inc)+best['weight']*normal(z['probability'])
    np.savez_compressed(OUT/(dest.stem+'_validation.npz'),id=ids,y=y,score=s)
    print('READY',dest,meta,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['trees','pilot','real','select']);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);frame,test,i,k=load()
    with threadpool_limits(limits=6):
        if args.mode=='trees':trees(frame,test,i,k)
        elif args.mode in ['pilot','real']:real(frame,test,i,k,pilot=args.mode=='pilot')
        else:select(frame,test,k)

if __name__=='__main__':main()
