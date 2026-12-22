"""Check v008's exported predictions, recorded metrics and split separation."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / 'artifacts/v008'
    result = json.loads((out / 'selection.json').read_text())
    assert result['accepted'], 'No accepted v008 candidate to audit.'
    path = ROOT / 'submissions/submission_v008.csv'
    saved = pd.read_csv(path)
    template = pd.read_csv(ROOT / 'sample_submission.csv')
    previous = pd.read_csv(ROOT / 'submissions/submission_v007.csv')
    meta = json.loads(path.with_suffix('.json').read_text())
    assert saved.shape == template.shape
    assert saved.columns.equals(template.columns)
    assert saved.id.equals(template.id) and saved.id.is_unique
    assert saved.id.equals(previous.id)
    assert np.isfinite(saved.attrition).all()
    assert saved.attrition.between(0, 1).all()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == meta['sha256']
    previous_meta = json.loads((ROOT / 'submissions/submission_v007.json').read_text())
    assert hashlib.sha256((ROOT / 'submissions/submission_v007.csv').read_bytes()).hexdigest() == previous_meta['sha256']
    with np.load(ROOT / 'artifacts/splits/split_indices.npz') as z:
        train, validation, holdout = (z[n].copy() for n in ['train', 'validation', 'holdout'])
    assert not np.intersect1d(train, validation).size
    assert not np.intersect1d(np.r_[train, validation], holdout).size
    all_ids = pd.read_csv(ROOT / 'train.csv', usecols=['id']).id.to_numpy()
    with np.load(out / 'selected_validation.npz') as z:
        ids, y, score = (z[n].copy() for n in ['id', 'y', 'score'])
    assert np.array_equal(ids, all_ids[validation])
    measured = roc_auc_score(y, score)
    assert abs(measured - meta['auc']) < 1e-12
    def normal(p):
        return ndtri((rankdata(p) - .5) / len(p))
    pool = np.load(out / 'pool_test.npz')
    assert np.array_equal(pool['id'], saved.id.to_numpy())
    base = pd.read_csv(ROOT / 'submissions/submission_v006.csv')
    w = meta['weight']
    test_score = (1 - w) * normal(base.attrition) + w * normal(pool['score'])
    expected = np.empty(len(saved))
    expected[np.argsort(test_score, kind='stable')] = np.sort(base.attrition)
    assert np.allclose(saved.attrition, expected, rtol=0, atol=1e-15)
    changed = int(np.sum(np.abs(saved.attrition - previous.attrition) > 1e-12))
    assert changed > 0
    audit = dict(status='passed', rows=len(saved), sha256=digest,
                 validation_auc=measured, changed_predictions_vs_v007=changed,
                 train_rows=len(train), validation_rows=len(validation),
                 isolated_holdout_rows=len(holdout), holdout_evaluated=False,
                 v007_preserved=True)
    (out / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
