from v3_models import raw, tr, va, dev, test, cols, cats, nums, y, save
from lightgbm import LGBMClassifier
import pandas as pd
import sys

def train(a,b,refit):
    x=raw.iloc[a][cols].copy()
    z=b[cols].copy()
    for c in cats:
        types=pd.CategoricalDtype(categories=x[c].unique())
        x[c]=x[c].astype(types)
        z[c]=z[c].astype(types)
    for c in nums:
        freq=x[c].value_counts(normalize=True)
        for d in (x,z):
            d[c+'_freq']=d[c].map(freq).fillna(0)
            if 20<len(freq)<400:
                d[c+'_value']=pd.Categorical(d[c],categories=freq.index)
    preds=[]
    for seed in (17,73):
        m=LGBMClassifier(n_estimators=620,learning_rate=.045,num_leaves=15,
            min_child_samples=180,reg_lambda=8,colsample_bytree=.58,
            max_cat_threshold=64,cat_smooth=45,cat_l2=20,
            random_state=seed,n_jobs=7,verbosity=-1,force_col_wise=True)
        m.fit(x,y[a])
        preds.append(m.predict_proba(z)[:,1])
        print('tree',seed,'done',flush=True)
    save('tree',b,sum(preds)/len(preds),refit)

if 'refit' in sys.argv:
    train(dev,test,True)
else:
    train(tr,raw.iloc[va],False)
