"""Audit accepted v009, or confirm recorded rejection; no holdout evaluation."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as auc

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/v009'

def normal(p):return ndtri((rankdata(p)-.5)/len(p))

def main():
    result=json.loads((OUT/'selection.json').read_text())
    previous=ROOT/'submissions/submission_v008.csv'
    oldmeta=json.loads(previous.with_suffix('.json').read_text())
    assert hashlib.sha256(previous.read_bytes()).hexdigest()==oldmeta['sha256']
    split=np.load(ROOT/'artifacts/splits/split_indices.npz')
    assert not np.intersect1d(np.r_[split['train'],split['validation']],split['holdout']).size
    ids=pd.read_csv(ROOT/'train.csv',usecols=['id']).id.to_numpy()
    baseline=np.load(ROOT/'artifacts/v008/selected_validation.npz')
    pool=np.load(OUT/'pool_val.npz')
    assert np.array_equal(pool['id'],ids[split['validation']])
    assert np.array_equal(pool['id'],baseline['id']) and np.array_equal(pool['y'],baseline['y'])
    y=pool['y'];w=result['selected']['weight']
    score=(1-w)*normal(baseline['score'])+w*normal(pool['score'])
    assert abs(auc(y,score)-result['selected']['auc'])<1e-12
    audit=dict(status='passed',accepted=result['accepted'],baseline_preserved=True,
               holdout_evaluated=False,validation_auc=auc(y,score),gain=result['selected']['gain'])
    if result['accepted']:
        path=ROOT/'submissions/submission_v009.csv'
        frame=pd.read_csv(path);template=pd.read_csv(ROOT/'sample_submission.csv')
        meta=json.loads(path.with_suffix('.json').read_text())
        assert frame.shape==template.shape and frame.columns.equals(template.columns)
        assert frame.id.equals(template.id) and frame.id.is_unique
        assert np.isfinite(frame.attrition).all() and frame.attrition.between(0,1).all()
        digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==meta['sha256']
        oldpool=np.load(ROOT/'artifacts/v008/pool_test.npz')
        newpool=np.load(OUT/'pool_test.npz')
        base=pd.read_csv(ROOT/'submissions/submission_v006.csv')
        assert base.id.equals(frame.id)
        assert np.array_equal(oldpool['id'],frame.id) and np.array_equal(newpool['id'],frame.id)
        oldscore=(1-oldmeta['weight'])*normal(base.attrition)+oldmeta['weight']*normal(oldpool['score'])
        testscore=(1-w)*normal(oldscore)+w*normal(newpool['score'])
        reference=pd.read_csv(previous)
        p=np.empty(len(frame));p[np.argsort(testscore,kind='stable')]=np.sort(reference.attrition)
        assert np.allclose(frame.attrition,p,rtol=0,atol=1e-15)
        audit.update(rows=len(frame),sha256=digest,
            changed_predictions_vs_v008=int((np.abs(frame.attrition-reference.attrition)>1e-12).sum()))
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
