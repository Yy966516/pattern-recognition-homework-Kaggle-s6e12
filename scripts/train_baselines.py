"""Reproducible baseline comparison and a provisional Kaggle submission.

Does not access holdout rows or their labels for model fitting/evaluation.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
os.environ.setdefault('MKL_NUM_THREADS', '8')
from pathlib import Path
import copy
import hashlib
import json
import platform
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from pandas.api.types import is_numeric_dtype, is_bool_dtype
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss, brier_score_loss,
                             accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/baselines'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def make_preprocessor(x):
    nums=[c for c in x if is_numeric_dtype(x[c]) and not is_bool_dtype(x[c])]
    cats=[c for c in x if c not in nums]
    return ColumnTransformer([('numeric',StandardScaler(),nums),
        ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float64),cats)])


def metrics(y,p):
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid probabilities')
    pred=(p>=.5).astype(int)
    return {'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),
        'log_loss':log_loss(y,p),'brier_score':brier_score_loss(y,p),'accuracy_at_0_5':accuracy_score(y,pred),
        'precision_at_0_5':precision_score(y,pred,zero_division=0),
        'recall_at_0_5':recall_score(y,pred),'f1_at_0_5':f1_score(y,pred),
        'confusion_matrix_at_0_5':confusion_matrix(y,pred).tolist()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'models').mkdir(exist_ok=True)
    (OUT/'predictions').mkdir(exist_ok=True)
    cfg=json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
    settings=json.loads((ROOT/'configs/baseline_models.json').read_text(encoding='utf-8'))
    fingerprint={'experiment_config':digest(ROOT/'configs/experiment.json'),
                 'baseline_config':digest(ROOT/'configs/baseline_models.json'),
                 'training_file':digest(ROOT/'train.csv'),'split':digest(ROOT/cfg['split']['output']),
                 'script':digest(Path(__file__))}
    manifest=OUT/'run_manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8'))['fingerprint']!=fingerprint:
            raise ValueError('Existing run differs; archive artifacts/baselines before a new configuration')
    else:write_json(manifest,{'fingerprint':fingerprint,'configs':settings,'seed':cfg['seed'],
                            'python':sys.version,'sklearn':sklearn.__version__,'platform':platform.platform(),
                            'data_scope':'common_train fitting; validation evaluation; holdout untouched'})
    with np.load(ROOT/cfg['split']['output']) as z:
        ti=z['common_train'];vi=z['validation']
        if np.intersect1d(ti,vi).size or np.intersect1d(np.r_[ti,vi],z['holdout']).size:
            raise ValueError('Split leakage')
    raw=pd.read_csv(ROOT/'train.csv')
    columns=[c for c in raw if c not in ['id','attrition']]
    x=raw.iloc[ti][columns].reset_index(drop=True)
    y=raw.iloc[ti]['attrition'].map(cfg['data']['target_mapping']).to_numpy()
    xv=raw.iloc[vi][columns].reset_index(drop=True)
    yv=raw.iloc[vi]['attrition'].map(cfg['data']['target_mapping']).to_numpy()
    ids=raw.iloc[vi]['id'].to_numpy()
    del raw
    results=[]
    for name in ['GaussianNB','LogisticRegression','MLP','RBF_SVM']:
        path=OUT/f'{name}.json'
        if path.exists():
            result=json.loads(path.read_text(encoding='utf-8'));results.append(result)
            print(f'RESUME {name}: AUC={result["roc_auc"]:.6f}',flush=True);continue
        print(f'START {name}',flush=True)
        started=time.perf_counter()
        pre=make_preprocessor(x)
        caught=[]; history=[]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if name=='MLP':
                internal=settings['mlp_training']
                fit_idx,stop_idx=train_test_split(np.arange(len(y)),test_size=internal['internal_validation_fraction'],
                                                stratify=y,random_state=cfg['seed'])
                # Select epochs on an INTERNAL split; outer validation remains evaluation-only here.
                inner_pre=make_preprocessor(x)
                a=inner_pre.fit_transform(x.iloc[fit_idx]);b=inner_pre.transform(x.iloc[stop_idx])
                net=MLPClassifier(**settings[name],random_state=cfg['seed'])
                best=-np.inf; best_epoch=0; stale=0
                for epoch in range(1,internal['max_epochs']+1):
                    net.partial_fit(a,y[fit_idx],classes=np.array([0,1]))
                    auc=roc_auc_score(y[stop_idx],net.predict_proba(b)[:,1])
                    history.append({'epoch':epoch,'training_loss':float(net.loss_),'internal_validation_auc':auc})
                    if auc>best+internal['minimum_auc_improvement']:
                        best=auc;best_epoch=epoch;stale=0
                    else:stale+=1
                    if epoch%10==0:print(f'MLP epoch={epoch} internal_AUC={auc:.6f} best_epoch={best_epoch}',flush=True)
                    if stale>=internal['patience']:break
                pd.DataFrame(history).to_csv(OUT/'mlp_learning_curve.csv',index=False)
                # Refit preprocessing and network on ALL 20k rows for the selected number of epochs.
                transformed=pre.fit_transform(x)
                model=MLPClassifier(**settings[name],random_state=cfg['seed'])
                for epoch in range(best_epoch):model.partial_fit(transformed,y,classes=np.array([0,1]))
                estimator=Pipeline([('preprocessor',pre),('model',model)])
                extra={'selected_epochs':best_epoch,'internal_best_auc':best,
                       'epoch_selection_fit_rows':len(fit_idx),'epoch_selection_validation_rows':len(stop_idx)}
            else:
                constructor={'GaussianNB':GaussianNB,'LogisticRegression':LogisticRegression,'RBF_SVM':SVC}[name]
                params=dict(settings[name])
                if name!='GaussianNB':params['random_state']=cfg['seed']
                model=constructor(**params)
                estimator=Pipeline([('preprocessor',pre),('model',model)])
                estimator.fit(x,y)
                extra={}
        train_seconds=time.perf_counter()-started
        started=time.perf_counter()
        p=estimator.predict_proba(xv)[:,list(estimator.classes_).index(1)]
        prediction_seconds=time.perf_counter()-started
        result={'model':name,'training_rows':len(x),'validation_rows':len(xv),
                'transformed_features':len(estimator.named_steps['preprocessor'].get_feature_names_out()),
                'train_seconds':train_seconds,'validation_prediction_seconds':prediction_seconds,
                **metrics(yv,p),**extra,'parameters':model.get_params(),
                'warnings':sorted(set(str(w.message) for w in caught))}
        if name=='RBF_SVM':
            # Native SVC probabilities are calibrated internally using training data only.
            result['validation_decision_roc_auc']=roc_auc_score(yv,estimator.decision_function(xv))
            result['probability_note']='libsvm internal five-fold probability calibration; no outer validation labels used'
        joblib.dump(estimator,OUT/'models'/f'{name}.joblib',compress=3)
        np.savez_compressed(OUT/'predictions'/f'{name}_validation.npz',id=ids,y=yv,probability=p)
        write_json(path,result);results.append(result)
        table=pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in results])
        table.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
        print(f'DONE {name}: AUC={result["roc_auc"]:.6f} AP={result["average_precision"]:.6f} fit={train_seconds:.1f}s predict={prediction_seconds:.1f}s',flush=True)

    # Provisional submission: use an already fitted baseline, not the final all-data model.
    best=max(results,key=lambda r:r['roc_auc'])
    destination=ROOT/'submissions';destination.mkdir(exist_ok=True)
    output=destination/'submission_v001_baseline.csv'
    estimator=joblib.load(OUT/'models'/f'{best["model"]}.joblib')
    test=pd.read_csv(ROOT/'test.csv');template=pd.read_csv(ROOT/'sample_submission.csv')
    if not test['id'].equals(template['id']):raise ValueError('Submission ID mismatch')
    p=estimator.predict_proba(test[columns])[:,list(estimator.classes_).index(1)]
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid test probabilities')
    pd.DataFrame({'id':test['id'],'attrition':p}).to_csv(output,index=False)
    check=pd.read_csv(output)
    if list(check.columns)!=['id','attrition'] or len(check)!=len(template) or not check.id.equals(template.id):
        raise ValueError('Written submission failed validation')
    write_json(destination/'submission_v001_baseline.json',{'file':output.name,'model':best['model'],
        'training_rows':len(x),'validation_auc':best['roc_auc'],'rows':len(check),
        'probability_min':float(p.min()),'probability_max':float(p.max()),'sha256':digest(output),
        'status':'ready_for_user_upload','kaggle_score':None,'kaggle_rank':None,
        'note':'Provisional model trained on common_train only; holdout not evaluated; not final full-data fit'})
    print(f'SUBMISSION READY: {output} model={best["model"]} validation_AUC={best["roc_auc"]:.6f}',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=8):main()
