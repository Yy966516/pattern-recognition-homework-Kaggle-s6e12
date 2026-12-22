"""Audit submission integrity and fixed-prediction AUC gain, without holdout labels."""
from pathlib import Path
import json,hashlib,importlib.metadata
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v007'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    path=ROOT/'submissions/submission_v007.csv';meta=json.loads(path.with_suffix('.json').read_text())
    frame=pd.read_csv(path);template=pd.read_csv(ROOT/'sample_submission.csv')
    assert frame.shape==(299867,2) and list(frame)==['id','attrition'] and frame.id.equals(template.id)
    assert frame.id.is_unique and frame.attrition.between(0,1).all() and np.isfinite(frame.attrition).all()
    assert sha(path)==meta['sha256']
    old=np.load(ROOT/'artifacts/v006/common_selected_validation.npz')
    newpath=OUT/'submission_v007_validation.npz'
    new=np.load(newpath if newpath.exists() else OUT/'selected_validation.npz')
    assert np.array_equal(old['id'],new['id']) and np.array_equal(old['y'],new['y'])
    y=new['y']==1
    def place(p):
        r=rankdata(p)
        return (r[y]-rankdata(p[y]))/(~y).sum(),1-(r[~y]-rankdata(p[~y]))/y.sum()
    diffs=[a-b for a,b in zip(place(new['score']),place(old['probability']))]
    gain=diffs[0].mean();se=np.sqrt(sum(d.var(ddof=1)/len(d) for d in diffs))
    assert abs(gain-meta['gain'])<1e-10
    raw_ids=pd.read_csv(ROOT/'train.csv',usecols=['id']).id.to_numpy()
    split=np.load(ROOT/'artifacts/splits/split_indices.npz')
    assert np.array_equal(old['id'],raw_ids[split['validation']])
    assert not np.intersect1d(np.r_[split['train'],split['validation']],split['holdout']).size
    assert not np.intersect1d(old['id'],raw_ids[split['holdout']]).size
    sources=[dict(file=str(p.relative_to(ROOT)),sha256=sha(p)) for p in sorted((ROOT/'references/v007').glob('*.txt'))]
    models={p.stem:json.loads(p.read_text()) for p in OUT.glob('*.json') if p.stem in ['cat_raw','cat_digit','glm_lgb','glm_lgb_extra','realmlp_pilot','realmlp']}
    audit=dict(status='passed',submission=str(path.relative_to(ROOT)),sha256=sha(path),rows=len(frame),
         validation_auc=roc_auc_score(y,new['score']),validation_gain=float(gain),
         conditional_fixed_prediction_ci95=[float(gain-1.96*se),float(gain+1.96*se)],
         selection_caveat='Interval excludes model/weight selection uncertainty. Historical validation reused; no final holdout evaluation.',
         holdout_used=False,training_rows=len(split['train']),validation_rows=len(y),
         prediction_range=[frame.attrition.min(),frame.attrition.max()],models=models,source_files=sources,
         script_hashes={p.name:sha(p) for p in [ROOT/'scripts/v7_experiments.py',Path(__file__)]},
         packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn','catboost','lightgbm','torch','pytabkit']})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    print('PASS: CSV integrity, matched validation IDs, holdout separation, source/model provenance',flush=True)
    print('AUC',audit['validation_auc'],'gain',gain,'conditional CI95',audit['conditional_fixed_prediction_ci95'],flush=True)

if __name__=='__main__':main()
