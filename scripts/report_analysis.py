"""Report tables and model explanation. No new figures or holdout evaluation."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import joblib
from catboost import Pool
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,brier_score_loss,precision_recall_curve,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/report_analysis';OUT.mkdir(exist_ok=True)

def save(df,name):df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def metrics(y,p):
    return dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),log_loss=log_loss(y,p),brier=brier_score_loss(y,p))
def ranking_metrics(y,p):
    return dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p))
def main():
    rows=[];banks={};scores={}
    # All these files refer to the same historical validation sample.
    # v003 and v006-v009 store rank-normal fusion scores rather than probabilities.
    sources=[('v001',ROOT/'artifacts/baselines/predictions/LogisticRegression_validation.npz','probability'),
             ('v002',ROOT/'artifacts/improvements/predictions/selected_validation.npz','probability'),
             ('v003',ROOT/'artifacts/v003/selected_validation.npz','probability'),
             ('v004',ROOT/'artifacts/v004/selected_validation.npz','probability'),
             ('v005',ROOT/'artifacts/v005/selected_validation.npz','probability'),
             ('v006',ROOT/'artifacts/v006/common_selected_validation.npz','probability'),
             ('v007',ROOT/'artifacts/v007/selected_validation.npz','score'),
             ('v008',ROOT/'artifacts/v008/selected_validation.npz','score'),
             ('v009',ROOT/'artifacts/v009/selected_validation.npz','score')]
    rank_anchors={'v003':'v001','v006':'v004','v007':'v004','v008':'v004','v009':'v004'}
    scopes={'v001':'reused development validation','v002':'reused development validation',
            'v003':'reused development validation','v004':'reused development validation',
            'v005':'reused development validation; meta OOF','v006':'reused development validation; OOF blend',
            'v007':'reused historical validation; rank-fusion score',
            'v008':'reused historical validation; rank-fusion score',
            'v009':'reused historical validation; rank-fusion score'}
    ids=None
    for version,path,key in sources:
        with np.load(path) as z:
            if ids is None:ids=z['id'];y=z['y']
            assert np.array_equal(z['id'],ids) and np.array_equal(z['y'],y)
            p=z[key]
        scores[version]=p.copy()
        if version in rank_anchors:
            # Saved arrays contain Gaussian rank scores. Reproduce a marginal
            # probability mapping for descriptive loss metrics; AUC/AP are invariant.
            anchor=banks[rank_anchors[version]]
            mapped=np.empty(len(p));mapped[np.argsort(p,kind='stable')]=np.sort(anchor)
            p=mapped
        banks[version]=p
        meta=json.loads((ROOT/'submissions'/('submission_v001_baseline.json' if version=='v001' else 'submission_v002_improved.json' if version=='v002' else f'submission_{version}.json')).read_text())
        rank_metrics=ranking_metrics(y,scores[version]);prob_metrics=metrics(y,p)
        rows.append(dict(version=version,evaluation_rows=len(y),roc_auc=rank_metrics['roc_auc'],
                         average_precision=rank_metrics['average_precision'],log_loss=prob_metrics['log_loss'],
                         brier=prob_metrics['brier'],public_auc=meta.get('kaggle_score'),public_rank=meta.get('kaggle_rank'),
                         public_rank_total=meta.get('kaggle_total_teams'),
                         probability_caveat='rank-remapped; not proven calibrated' if version in rank_anchors else 'not independently calibrated',
                         evaluation_scope=scopes[version]))
    save(pd.DataFrame(rows),'version_metrics_common_validation.csv')
    # Conditional fixed-prediction AUC uncertainty for later version increments.
    # This does not account for repeated validation use or model/weight selection.
    from scipy.stats import rankdata
    def place(p):
        r=rankdata(p)
        return (r[y==1]-rankdata(p[y==1]))/(y==0).sum(),1-(r[y==0]-rankdata(p[y==0]))/(y==1).sum()
    uncertainty=[]
    for baseline,new in [('v006','v007'),('v007','v008'),('v008','v009')]:
        diffs=[a-b for a,b in zip(place(scores[new]),place(scores[baseline]))]
        gain=float(diffs[0].mean());se=float(np.sqrt(sum(d.var(ddof=1)/len(d) for d in diffs)))
        uncertainty.append(dict(baseline=baseline,candidate=new,auc_baseline=ranking_metrics(y,scores[baseline])['roc_auc'],
                                auc_candidate=ranking_metrics(y,scores[new])['roc_auc'],gain=gain,
                                ci95_low=gain-1.96*se,ci95_high=gain+1.96*se,
                                note='Conditional on fixed predictions; excludes model/weight selection and repeated validation use'))
    save(pd.DataFrame(uncertainty),'historical_gain_uncertainty.csv')
    # Threshold selection on one half, reporting on the other half.
    choose,evaluate=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=731)
    thresholds=[];calibration=[];subgroups=[];errors=[]
    raw=pd.read_csv(ROOT/'train.csv')
    validation=raw.set_index('id').loc[ids].reset_index()
    for version in ['v004','v006']:
        p=banks[version]
        pr,re,th=precision_recall_curve(y[choose],p[choose])
        f1=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-15)
        best=float(th[np.argmax(f1)])
        for rule,t in [('default_0.5',.5),('F1_selected_on_other_half',best)]:
            pred=p[evaluate]>=t;yy=y[evaluate]
            tn,fp,fn,tp=confusion_matrix(yy,pred).ravel()
            thresholds.append(dict(version=version,rule=rule,threshold=t,selection_rows=len(choose),evaluation_rows=len(evaluate),
                true_negative=int(tn),false_positive=int(fp),false_negative=int(fn),true_positive=int(tp),
                precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1)))
        buckets=pd.qcut(pd.Series(p),10,duplicates='drop')
        for label,ix in pd.Series(np.arange(len(y))).groupby(buckets,observed=True):
            k=ix.to_numpy();calibration.append(dict(version=version,bin=str(label),n=len(k),mean_score=p[k].mean(),observed_rate=y[k].mean()))
        for field in ['work_mode','department']:
            for group,ix in validation.groupby(field).groups.items():
                k=np.asarray(list(ix));subgroups.append(dict(version=version,field=field,group=str(group),n=len(k),positive_rate=y[k].mean(),**metrics(y[k],p[k])))
        # Examples from historical validation. They are simulated records, not actual employees.
        for kind,mask,order in [('high_score_negative',y==0,-p),('low_score_positive',y==1,p)]:
            k=np.flatnonzero(mask);chosen=k[np.argsort(order[k])[:5]]
            for i in chosen:
                record=validation.iloc[i].to_dict();record.update(version=version,error_type=kind,score=float(p[i]));errors.append(record)
    save(pd.DataFrame(thresholds),'threshold_tradeoffs.csv');save(pd.DataFrame(calibration),'score_calibration_bins.csv')
    save(pd.DataFrame(subgroups),'subgroup_metrics.csv');save(pd.DataFrame(errors),'error_examples.csv')
    # Explain the saved 70%-training CatBoost, not its development-refitted version.
    model=joblib.load(ROOT/'artifacts/improvements/models/cat_depth7.joblib')
    features=list(model.feature_names_);cat_indices=model.get_cat_feature_indices()
    xx=validation[features].copy()
    for i in cat_indices:xx[features[i]]=xx[features[i]].astype(str)
    _,sample=train_test_split(np.arange(len(y)),test_size=2000,stratify=y,random_state=731)
    pool=Pool(xx.iloc[sample],cat_features=cat_indices)
    shap_values=model.get_feature_importance(pool,type='ShapValues',thread_count=6)
    log_odds=model.predict(pool,prediction_type='RawFormulaVal',thread_count=6)
    assert np.allclose(shap_values.sum(axis=1),log_odds,atol=1e-7)
    np.savez_compressed(OUT/'catboost_shap_values.npz',id=ids[sample],y=y[sample],feature_names=np.array(features),values=shap_values)
    summary=pd.DataFrame(dict(feature=features,mean_absolute_shap=np.abs(shap_values[:,:-1]).mean(axis=0),mean_shap=shap_values[:,:-1].mean(axis=0))).sort_values('mean_absolute_shap',ascending=False)
    save(summary,'catboost_shap_global.csv')
    # Two repeated permutations on a fixed separate sample, descriptive only.
    _,perm=train_test_split(np.arange(len(y)),test_size=12000,stratify=y,random_state=932)
    part=xx.iloc[perm].copy();base=roc_auc_score(y[perm],model.predict_proba(part,thread_count=6)[:,1]);permutations=[]
    rng=np.random.default_rng(932)
    for feature in features:
        gains=[]
        for repetition in range(2):
            shuffled=part.copy();shuffled[feature]=rng.permutation(shuffled[feature].to_numpy())
            gains.append(base-roc_auc_score(y[perm],model.predict_proba(shuffled,thread_count=6)[:,1]))
        permutations.append(dict(feature=feature,mean_auc_drop=np.mean(gains),repeat1=gains[0],repeat2=gains[1]))
    save(pd.DataFrame(permutations).sort_values('mean_auc_drop',ascending=False),'catboost_permutation_importance.csv')
    audit=dict(scope='historical validation only; no final holdout predictions',shap_model='cat_depth7 trained on 489782 rows',
        shap_rows=2000,permutation_rows=12000,permutation_repeats=2,shap_additivity_passed=True,
        threshold_note='threshold chosen on half validation, evaluated on other half; models and versions already selected using development data',
        limitations=['CatBoost explanations describe one component, not final rank ensemble','Permutation may undervalue correlated features','SHAP is in log-odds units and does not establish causation','v006 OOF and original validation are different evaluation scopes'])
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    print(pd.DataFrame(rows)[['version','roc_auc','public_auc']].to_string(index=False),flush=True)
    print('SHAP top features',summary.head(6).to_string(index=False),flush=True)
    print('Tables and explanation arrays saved; no new plots',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=6):main()
