"""Auxiliary predictions from the original dataset linked by the competition."""
from v3_models import *
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier,early_stopping
from sklearn.neighbors import NearestNeighbors
import zipfile,sys
out=root/'artifacts/v005';refit='refit' in sys.argv
with zipfile.ZipFile(out/'original_dataset_download.tmp') as z:source=pd.read_csv(z.open('employee_attrition_hr_2026.csv'))
source_y=source.attrition.eq('Yes').to_numpy()
def clean(d):
    d=d[cols].copy()
    for c in cats:d[c]=d[c].astype(str)
    return d
s=clean(source)
teacher=CatBoostClassifier(iterations=700,depth=4,learning_rate=.025,l2_leaf_reg=12,
                           cat_features=cats,thread_count=5,random_seed=42,verbose=False,
                           allow_writing_files=False)
teacher.fit(s,source_y)
print('Source teacher trained',flush=True)
scaler=StandardScaler().fit(source[nums]);nearest=NearestNeighbors(n_neighbors=20,n_jobs=5).fit(scaler.transform(source[nums]))
idx=dev if refit else tr
a=raw.iloc[idx].copy();b=(test if refit else raw.iloc[va]).copy()
start=time.perf_counter()
def augment(d):
    result=d[cols].copy()
    result['source_teacher']=teacher.predict_proba(clean(d))[:,1]
    distances,indices=nearest.kneighbors(scaler.transform(d[nums]))
    result['source_nearest_distance']=distances[:,0]
    for k in [1,5,20]:result[f'source_neighbors_{k}']=source_y[indices[:,:k]].mean(axis=1)
    for c in cats:
        levels=sorted(raw.iloc[tr][c].astype(str).unique())
        result[c]=pd.Categorical(result[c].astype(str),categories=levels)
    return result
A,B=augment(a),augment(b)
meta=out/'source_boost.json';rounds=json.loads(meta.read_text())['rounds'] if refit else 1500
model=LGBMClassifier(n_estimators=rounds,learning_rate=.03,num_leaves=15,min_child_samples=200,
                    reg_lambda=15,colsample_bytree=.9,n_jobs=6,random_state=42,verbosity=-1,force_col_wise=True)
if refit:model.fit(A,y[idx])
else:model.fit(A,y[idx],eval_set=[(B,y[va])],eval_metric='auc',callbacks=[early_stopping(100,first_metric_only=True,verbose=False)])
p=model.predict_proba(B)[:,1]
np.savez_compressed(out/f'source_boost_{"test" if refit else "val"}.npz',id=b.id.to_numpy(),p=p)
if not refit:
    meta.write_text(json.dumps(dict(rounds=model.best_iteration_,auc=roc_auc_score(y[va],p),source_rows=len(source),source_url='https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026'),indent=2))
print('source boost',refit,'AUC',None if refit else roc_auc_score(y[va],p),'seconds',time.perf_counter()-start,flush=True)
