from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold

root=Path(__file__).resolve().parents[1]
out=root/'artifacts/v003'
sub=root/'submissions'
with np.load(root/'artifacts/improvements/predictions/selected_validation.npz') as z:
    ids,y,base=z['id'],z['y'],z['probability']
assert len(ids)==len(set(ids))==104953
def read(name,ids):
    with np.load(out/(name+'.npz')) as f:
        s=pd.Series(f['p'],index=f['id'])
        assert s.index.is_unique and len(s)==len(ids)
        p=s.loc[ids].to_numpy()
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        return p

def blend(a,b,w,method):
    if method=='prob':return (1-w)*a+w*b
    def transform(p):
        r=(rankdata(p)-.5)/len(p)
        return ndtri(r) if method=='normal' else r
    z=(1-w)*transform(a)+w*transform(b)
    p=np.empty_like(a)
    p[np.argsort(z,kind='stable')]=np.sort(a)
    return p

parts=[i for _,i in StratifiedKFold(5,shuffle=True,random_state=42).split(ids,y)]
ref=auc(y,base)
scores=[auc(y[i],base[i]) for i in parts]
print('base',ref)
rows=[]
for name in ['net','tree']:
    p=read(name+'_val',ids)
    for method in ['normal','percentile','prob']:
        for w in [.025,.1,.2,.3,.4,.5]:
            v=blend(base,p,w,method)
            rows.append(dict(name=name,method=method,w=w,auc=auc(y,v),**{
                'part'+str(j+1):auc(y[i],v[i])-scores[j] for j,i in enumerate(parts)}))
table=pd.DataFrame(rows).sort_values('auc',ascending=False)
table.to_csv(out/'comparison.csv',index=False)
print(table.groupby(['name','method']).head(1).to_string(index=False))
if 'export' not in sys.argv:sys.exit()
r=table.iloc[0]
assert r.auc>ref
v=blend(base,read(r['name']+'_val',ids),r.w,r.method)
np.savez_compressed(out/'selected_validation.npz',id=ids,y=y,probability=v)
tem=pd.read_csv(root/'sample_submission.csv')
old=pd.read_csv(sub/'submission_v002_improved.csv')
assert old.id.equals(tem.id) and old.id.is_unique
a=old.attrition.to_numpy()
t=blend(a,read(r['name']+'_test',tem.id),r.w,r.method)
path=sub/'submission_v003.csv'
pd.DataFrame({'id':tem.id,'attrition':t}).to_csv(path,index=False)
s=pd.read_csv(path)
assert s.shape==(299867,2) and s.columns.equals(tem.columns) and s.id.equals(tem.id)
assert s.attrition.between(0,1).all() and np.max(abs(t-s.attrition))<1e-13
meta=dict(selected=r.to_dict(),base_auc=ref,rows=len(s),refit_rows=594735,holdout_used=False,
          mean_rank_change=float(np.mean(abs(rankdata(t)-rankdata(a)))),
          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
print(meta)
