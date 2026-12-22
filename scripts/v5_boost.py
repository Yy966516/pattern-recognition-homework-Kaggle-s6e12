"""XGBoost candidates, early stopping on development validation only."""
from v3_models import *
from xgboost import XGBClassifier
import sys
out=root/'artifacts/v005';out.mkdir(exist_ok=True)
refit='refit' in sys.argv
index=dev if refit else tr
a=raw.iloc[index][cols].copy();b=(test if refit else raw.iloc[va])[cols].copy()
ids=(test if refit else raw.iloc[va]).id.to_numpy()
for c in cats:
    levels=sorted(raw.iloc[tr][c].astype(str).unique())
    a[c]=pd.Categorical(a[c].astype(str),categories=levels)
    b[c]=pd.Categorical(b[c].astype(str),categories=levels)
for depth in [3,5]:
    name=f'xgb{depth}'
    meta=out/f'{name}.json'
    rounds=json.loads(meta.read_text())['rounds'] if refit else 2100
    params=dict(n_estimators=rounds,max_depth=depth,learning_rate=.035,
                min_child_weight=80,reg_lambda=30,reg_alpha=1,colsample_bytree=.85,
                tree_method='hist',enable_categorical=True,max_cat_to_onehot=40,
                n_jobs=6,random_state=509,eval_metric='auc')
    if not refit:params['early_stopping_rounds']=100
    model=XGBClassifier(**params)
    t=time.perf_counter();print('START',name,refit,flush=True)
    model.fit(a,y[index],eval_set=None if refit else [(b,y[va])],verbose=False)
    p=model.predict_proba(b)[:,1]
    np.savez_compressed(out/f'{name}_{"test" if refit else "val"}.npz',id=ids,p=p)
    if not refit:
        m=dict(rounds=model.best_iteration+1,auc=roc_auc_score(y[va],p),seconds=time.perf_counter()-t)
        meta.write_text(json.dumps(m,indent=2))
        print(name,m,flush=True)
    else:print(name,'refit done',time.perf_counter()-t,flush=True)
