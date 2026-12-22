"""Compare three prespecified family pools; all scores are historical diagnostics."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import train_test_split,StratifiedKFold
from v7_experiments import normal

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v009_joint'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base=np.load(ROOT/'artifacts/v008/selected_validation.npz')
    ids,y,baseline=(base[n] for n in ['id','y','score'])
    test=pd.read_csv(ROOT/'sample_submission.csv')
    vp={};tp={}
    for family,folder in [('neural','v009'),('xgb','v009_xgb')]:
        with np.load(ROOT/f'artifacts/{folder}/pool_val.npz') as z:
            assert np.array_equal(ids,z['id']) and np.array_equal(y,z['y'])
            vp[family]=normal(z['score'])
        with np.load(ROOT/f'artifacts/{folder}/pool_test.npz') as z:
            assert np.array_equal(test.id,z['id']);tp[family]=normal(z['score'])
    vp['equal_families']=normal(.5*vp['neural']+.5*vp['xgb'])
    tp['equal_families']=normal(.5*tp['neural']+.5*tp['xgb'])
    choose,check=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=942)
    rows=[];predictions={}
    for family in vp:
        for w in [.10,.20,.35,.50]:
            score=(1-w)*normal(baseline)+w*vp[family];predictions[(family,w)]=score
            groups=[auc(y[b],score[b])-auc(y[b],baseline[b]) for _,b in StratifiedKFold(5,shuffle=True,random_state=942).split(y,y)]
            rows.append(dict(family=family,weight=w,auc=auc(y,score),gain=auc(y,score)-auc(y,baseline),
                selection_gain=auc(y[choose],score[choose])-auc(y[choose],baseline[choose]),
                check_gain=auc(y[check],score[check])-auc(y[check],baseline[check]),
                block_gains=groups,positive_blocks=sum(g>0 for g in groups)))
    best=max(rows,key=lambda r:r['selection_gain'])
    accepted=best['gain']>=.00005 and best['check_gain']>0 and best['positive_blocks']>=4
    result=dict(candidates=rows,selected=best,accepted=accepted,
        limitation='Reused historical validation; 12 comparisons, no independent final test. Family choice adds selection uncertainty.')
    (OUT/'selection.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    if not accepted:print('Retain submitted v008.',flush=True);return
    v9=ROOT/'submissions/submission_v009.csv'
    if best['family']=='neural' and v9.exists():
        meta=json.loads(v9.with_suffix('.json').read_text())
        if meta['weight']==best['weight']:
            result['submission']=str(v9.relative_to(ROOT))
            (OUT/'selection.json').write_text(json.dumps(result,indent=2))
            print('READY existing neural candidate',v9,flush=True);return
    prior=pd.read_csv(ROOT/'submissions/submission_v008.csv')
    oldmeta=json.loads((ROOT/'submissions/submission_v008.json').read_text())
    v6=pd.read_csv(ROOT/'submissions/submission_v006.csv')
    with np.load(ROOT/'artifacts/v008/pool_test.npz') as z:
        assert np.array_equal(test.id,z['id']) and prior.id.equals(test.id) and v6.id.equals(test.id)
        previous=(1-oldmeta['weight'])*normal(v6.attrition)+oldmeta['weight']*normal(z['score'])
    w=best['weight'];s=(1-w)*normal(previous)+w*tp[best['family']]
    p=np.empty(len(s));p[np.argsort(s,kind='stable')]=np.sort(prior.attrition)
    dest=ROOT/'submissions/submission_v010.csv'
    if dest.exists():raise FileExistsError('Preserve existing v010')
    pd.DataFrame(dict(id=test.id,attrition=p)).to_csv(dest,index=False)
    saved=pd.read_csv(dest)
    assert saved.shape==test.shape and saved.columns.equals(test.columns)
    assert saved.id.equals(test.id) and saved.id.is_unique
    assert np.isfinite(saved.attrition).all() and saved.attrition.between(0,1).all()
    meta=dict(**best,rows=len(saved),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        kaggle_score=None,kaggle_rank=None,holdout_used=False,incumbent='v008',limitation=result['limitation'])
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    np.savez_compressed(OUT/'selected_validation.npz',id=ids,y=y,score=predictions[(best['family'],w)])
    result['submission']=str(dest.relative_to(ROOT))
    (OUT/'selection.json').write_text(json.dumps(result,indent=2));print('READY',dest,flush=True)

if __name__=='__main__':main()
