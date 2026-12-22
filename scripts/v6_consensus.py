"""Diagnostic of consistent rank shifts on matched development predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v006'
def normal(p):return ndtri((rankdata(p)-.5)/len(p))
def main():
    with np.load(ROOT/'artifacts/v004/selected_validation.npz') as z:ids,y,p=z['id'],z['y'],z['probability']
    baseline=normal(p);deltas=[]
    for name in ['glm','raw_stair','value_te']:
        with np.load(OUT/(name+'_oof.npz')) as z:
            aligned=pd.Series(z['p'],index=z['id']).loc[ids].to_numpy()
        d=normal(aligned)-baseline;cap=np.quantile(abs(d),.975)
        deltas.append(np.clip(d,-cap,cap))
    D=np.column_stack(deltas);net=D.mean(axis=1)
    votes=(np.sign(D)==np.sign(net[:,None])).sum(axis=1)
    agreement=abs(D.sum(axis=1))/(abs(D).sum(axis=1)+1e-12)
    direction=np.where(votes==3,net*agreement,0)
    result=[]
    for dose in [0,.1,.25,.5]:
        score=baseline+dose*direction
        result.append(dict(dose=dose,auc=roc_auc_score(y,score),fraction_unanimous=float((votes==3).mean())))
    pd.DataFrame(result).to_csv(OUT/'consensus_diagnostic.csv',index=False)
    print(pd.DataFrame(result).to_string(index=False))
if __name__=='__main__':main()
