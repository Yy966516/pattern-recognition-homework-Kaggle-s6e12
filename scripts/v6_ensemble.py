"""Nested model-selection on genuinely cross-fitted development predictions."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import finish, model_color, VERSIONS, FUSIONS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v006'
names=['glm','raw_stair','value_te']

def normal(x):return ndtri((rankdata(x)-.5)/len(x))

def main():
    data={}
    for name in names:
        with np.load(OUT/(name+'_oof.npz')) as z:data[name]={k:z[k] for k in z.files}
    first=data[names[0]];ids,y,fold=first['id'],first['y'],first['fold']
    for d in data.values():assert np.array_equal(d['id'],ids) and np.array_equal(d['y'],y)
    # Nonnegative weight grid, including all single models and convex blends.
    candidates=[]
    for a in range(11):
        for b in range(11-a):candidates.append(np.array([a,b,10-a-b])/10)
    bank=np.column_stack([normal(data[n]['p']) for n in names])
    # Select weights on four OOF folds, score the remaining OOF fold.
    nested=np.zeros(len(y));selection=[]
    for f in np.unique(fold):
        fit=fold!=f;check=~fit
        best=max(candidates,key=lambda w:auc(y[fit],bank[fit]@w))
        nested[check]=bank[check]@best
        selection.append(dict(fold=int(f+1),weights=best.tolist(),auc=auc(y[check],nested[check])))
    best=max(candidates,key=lambda w:auc(y,bank@w))
    score=bank@best
    np.savez_compressed(OUT/'ensemble_oof.npz',id=ids,y=y,fold=fold,p=score,nested_score=nested)
    print('fixed CV',auc(y,score),'nested selection CV',auc(y,nested),'weights',best,flush=True)
    split=np.load(ROOT/'artifacts/splits/split_indices.npz');raw=pd.read_csv(ROOT/'train.csv',usecols=['id'])
    valid_ids=raw.iloc[split['validation']].id.to_numpy()
    selected=pd.Series(score,index=ids).loc[valid_ids].to_numpy()
    with np.load(ROOT/'artifacts/v004/selected_validation.npz') as z:
        assert np.array_equal(z['id'],valid_ids)
        reference=z['probability'];yv=z['y']
    common=[]
    for w in [0,.1,.2,.3,.4,.5,.75,1]:
        p=(1-w)*normal(reference)+w*normal(selected)
        common.append(dict(new_weight=w,auc=auc(yv,p)))
    pd.DataFrame(common).to_csv(OUT/'common_validation_comparison.csv',index=False)
    print('common validation',common,flush=True)
    test_ids=pd.read_csv(ROOT/'sample_submission.csv').id.to_numpy();test_bank=[]
    for name in names:
        with np.load(OUT/(name+'_test.npz')) as z:
            assert np.array_equal(z['id'],test_ids)
            test_bank.append(normal(z['p']))
    test_score=np.column_stack(test_bank)@best
    # Fixed incumbent blend. No holdout rows included in either lineage.
    incumbent=pd.read_csv(ROOT/'submissions/submission_v004.csv')
    assert incumbent.id.equals(pd.Series(test_ids))
    new_weight=.5
    final_score=(1-new_weight)*normal(incumbent.attrition.to_numpy())+new_weight*normal(test_score)
    p=np.empty(len(test_ids));p[np.argsort(final_score,kind='stable')]=np.sort(incumbent.attrition.to_numpy())
    dest=ROOT/'submissions/submission_v006.csv';pd.DataFrame({'id':test_ids,'attrition':p}).to_csv(dest,index=False)
    check=pd.read_csv(dest);template=pd.read_csv(ROOT/'sample_submission.csv')
    assert check.shape==(299867,2) and check.columns.equals(template.columns) and check.id.equals(template.id)
    assert check.id.is_unique and np.isfinite(check.attrition).all() and check.attrition.between(0,1).all()
    meta=dict(own_ensemble_oof_auc=auc(y,score),nested_selection_auc=auc(y,nested),
        weights=dict(zip(names,best)),own_ensemble_weight=new_weight,incumbent='v004',
        rows=len(p),holdout_used=False,development_rows=len(ids),fold_selection=selection,
        common_validation=common,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        kaggle_score=None,kaggle_rank=None,
        limitation='Outer-fold fits overlap with meta-fold training models; nested weights diagnostic is not fully nested retraining. Incumbent blend lacks fully matched OOF.')
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    vals=[auc(y,data[n]['p']) for n in names]+[auc(y,score)]
    axes[0].barh(names+['ensemble'],vals,color=[model_color(n) for n in names]+[VERSIONS['v006']]);axes[0].set(xlim=(min(vals)-.003,max(vals)+.001),title='基础模型五折折外 AUC')
    axes[1].plot([r['new_weight'] for r in common],[r['auc'] for r in common],'o-',color=FUSIONS['normal'])
    axes[1].set(xlabel='新五折集成权重',ylabel='原调参验证集 AUC',title='与 v004 的共同样本比较')
    finish(fig,OUT/'crossfit_comparison')
    print('READY',dest,flush=True)

if __name__=='__main__':main()
