"""Train independent value-sensitive tabular networks. Holdout excluded."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1]
out = root/'artifacts/v003'
out.mkdir(exist_ok=True)
split = np.load(root/'artifacts/splits/split_indices.npz')
tr, va = split['train'], split['validation']
dev = np.sort(np.r_[tr, va])
assert len(np.unique(dev)) == len(dev) and not np.intersect1d(dev, split['holdout']).size
raw = pd.read_csv(root/'train.csv')
cols = list(raw.drop(columns=['attrition','id']))
nums = list(raw[cols].select_dtypes(include='number'))
cats = [c for c in cols if c not in nums]
test = pd.read_csv(root/'test.csv')
y = raw.attrition.eq('Yes').to_numpy(dtype='int32')

def features(a,b):
    # Learn exact-value deviations alongside smooth numerical trends.
    enc = OneHotEncoder(handle_unknown='ignore',dtype=np.float32,min_frequency=30)
    scaler = StandardScaler()
    def values(d):
        v = d[nums].copy()
        v['monthly_income'] = v.monthly_income//100
        return pd.concat([v,d[cats]],axis=1)
    u,v = values(a),values(b)
    one = enc.fit_transform(u),enc.transform(v)
    dense = scaler.fit_transform(a[nums]),scaler.transform(b[nums])
    return [hstack([s,csr_matrix(d.astype('float32'))],format='csr') for s,d in zip(one,dense)]

def fit_net(a,b,refit=False):
    start=time.perf_counter()
    X,Z=features(raw.iloc[a],b)
    print('network',X.shape,flush=True)
    pred=[]
    for seed in [42,137,2026]:
        net=MLPClassifier(hidden_layer_sizes=(32,16),learning_rate_init=.003,
                          batch_size=2048,alpha=.2,random_state=seed,shuffle=False)
        rng=np.random.default_rng(seed)
        snapshots=[]
        for epoch in range(1,9):
            order=rng.permutation(len(a))
            net.partial_fit(X[order],y[a][order],classes=[0,1])
            if epoch>=4:
                p=net.predict_proba(Z)[:,1].astype(float)
                snapshots.append(p)
                if not refit:
                    print(seed,epoch,round(roc_auc_score(y[va],p),7),flush=True)
        pred.append(np.mean(snapshots,axis=0))
        print('seed done',seed,round(time.perf_counter()-start,1),flush=True)
    save('net',b,np.mean(pred,axis=0),refit)

def save(name,b,p,refit):
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    np.savez_compressed(out/(name+('_test' if refit else '_val')+'.npz'),id=b.id.to_numpy(),p=p)
    if not refit:
        print(name,'AUC',roc_auc_score(y[va],p),flush=True)

if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        if 'refit' in sys.argv:
            fit_net(dev,test,True)
        else:
            fit_net(tr,raw.iloc[va])
