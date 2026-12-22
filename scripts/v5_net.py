"""Independent tanh network ensemble, fixed schedule."""
from v3_models import *
import sys
from concurrent.futures import ThreadPoolExecutor
out=root/'artifacts/v005';out.mkdir(exist_ok=True)
refit='refit' in sys.argv
idx=dev if refit else tr
b=test if refit else raw.iloc[va]
with threadpool_limits(limits=1):
    X,Z=features(raw.iloc[idx],b)
    def run(seed):
        net=MLPClassifier(hidden_layer_sizes=(48,),activation='tanh',learning_rate_init=.0015,
             batch_size=4096,alpha=1.0,random_state=seed,shuffle=False)
        rng=np.random.default_rng(seed);p=[]
        for epoch in range(1,13):
            order=rng.permutation(len(idx))
            net.partial_fit(X[order],y[idx][order],classes=[0,1])
            if epoch>=6:p.append(net.predict_proba(Z)[:,1].astype(float))
        print('tanh seed done',seed,flush=True)
        return np.mean(p,axis=0)
    with ThreadPoolExecutor(max_workers=3) as pool:p=np.mean(list(pool.map(run,[19,85,239,391,887,1091])),axis=0)
    np.savez_compressed(out/f'tanh_{"test" if refit else "val"}.npz',id=b.id.to_numpy(),p=p)
    print('tanh AUC',None if refit else roc_auc_score(y[va],p),flush=True)
