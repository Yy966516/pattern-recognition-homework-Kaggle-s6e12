"""V4. Run python scripts/v4_train.py net|cat [refit]."""
import sys,time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v3_models import raw,tr,va,dev,test,root,y,cols,nums,cats,OneHotEncoder,StandardScaler,MLPClassifier,hstack,csr_matrix,roc_auc_score

out=root/'artifacts/v004'
out.mkdir(exist_ok=True)
refit='refit' in sys.argv
idx=dev if refit else tr
b=test if refit else raw.iloc[va]
a=raw.iloc[idx]
suffix='test' if refit else 'val'
start=time.perf_counter()

def save(name,p):
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    np.savez_compressed(out/f'{name}_{suffix}.npz',id=b.id.to_numpy(),p=p)
    print(name,suffix,round(time.perf_counter()-start,1),'' if refit else roc_auc_score(y[va],p),flush=True)

def extra(d):
    v=d[cols].copy()
    v['prior_years']=d.total_working_years-d.years_at_company
    v['start_age']=d.age-d.total_working_years
    v['pay_level']=np.log(d.monthly_income)-.19*d.job_level
    v['strain']=d.burnout_score-d.engagement_score
    v['engagement_resid']=d.engagement_score+.55*d.burnout_score-.32*d.manager_support_score
    v['workload']=d.overtime_hours_per_week+3*d.work_life_balance_score
    v['support_gap']=d.manager_support_score-d.engagement_score
    v['rating_gap']=d.last_review_score-1.2*d.performance_rating
    return v

def train_cat():
    from catboost import CatBoostClassifier
    for name,fun,depth,it,seed in [('plain',lambda d:d[cols].copy(),6,1250,53),('cross',extra,5,1550,97)]:
        u,v=fun(a),fun(b)
        for c in cats:
            u[c]=u[c].astype(str)
            v[c]=v[c].astype(str)
        model=CatBoostClassifier(iterations=it,depth=depth,learning_rate=.059,l2_leaf_reg=5,
            one_hot_max_size=40,random_seed=seed,thread_count=6,verbose=400,allow_writing_files=False)
        model.fit(u,y[idx],cat_features=cats)
        save(name,model.predict_proba(v)[:,1])

def train_net():
    # Continuous values plus exact levels and multiple resolutions of cumulative thresholds.
    u,v=extra(a),extra(b)
    densecols=[c for c in u if c not in cats]
    scaler=StandardScaler()
    dense=[scaler.fit_transform(u[densecols]),scaler.transform(v[densecols])]
    def values(d):
        w=d[cols].copy()
        w['monthly_income']=w.monthly_income//150
        return w
    ohe=OneHotEncoder(handle_unknown='ignore',min_frequency=60,dtype=np.float32)
    sparse=[ohe.fit_transform(values(a)),ohe.transform(values(b))]
    qs=u[nums].quantile([.05,.15,.3,.5,.7,.85,.95]).T.to_numpy(dtype='float32')
    xs=[]
    for i,d in enumerate([u,v]):
        z=d[nums].to_numpy(dtype='float32')
        # Smooth cumulative indicators approximate monotone or threshold changes.
        cuts=np.clip((z[:,:,None]-qs)/(scaler.scale_[:len(nums)].astype('float32')[None,:,None]*.35),-1,1)
        xs.append(hstack([sparse[i],csr_matrix(dense[i].astype('float32')),csr_matrix(cuts.reshape(len(z),-1)*.32)],format='csr'))
    X,Z=xs
    def run_seed(seed):
        preds=[]
        net=MLPClassifier(hidden_layer_sizes=(48,24),activation='relu',learning_rate_init=.003,
             batch_size=2048,alpha=.65,random_state=seed,shuffle=False)
        rng=np.random.default_rng(seed)
        for epoch in range(1,8):
            order=rng.permutation(len(idx))
            net.partial_fit(X[order],y[idx][order],classes=[0,1])
            if epoch>=3:
                preds.append(net.predict_proba(Z)[:,1].astype(float))
        print('finished',seed,round(time.perf_counter()-start),flush=True)
        return preds
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3 if refit else 1) as pool:
        preds=list(pool.map(run_seed,[7,31,61,87,123,501]))
    save('smooth',np.mean(np.vstack(preds),axis=0))

if __name__=='__main__':
    if sys.argv[1]=='cat':train_cat()
    else:
        with threadpool_limits(limits=1):train_net()
