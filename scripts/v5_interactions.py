"""Pairwise binned indicators and exact levels in regularized classifier."""
from v3_models import *
from scipy.optimize import minimize
from scipy.special import expit
import sys
out=root/'artifacts/v005';out.mkdir(exist_ok=True)
refit='refit' in sys.argv
index=dev if refit else tr
a=raw.iloc[index];b=test if refit else raw.iloc[va]
key=['manager_support_score','burnout_score','engagement_score','work_life_balance_score',
     'overtime_hours_per_week','salary_hike_pct','years_since_promotion','perceived_ai_job_risk']
def make(d,edges):
    z=d[cols].copy()
    z.monthly_income=z.monthly_income//100
    bins={c:np.searchsorted(edges[c],d[c]) for c in key}
    for i,c in enumerate(key):
        for e in key[i+1:]:z[c+'__'+e]=bins[c]*20+bins[e]
    return z
edges={c:np.unique(a[c].quantile(np.linspace(0,1,13)[1:-1]).to_numpy()) for c in key}
enc=OneHotEncoder(handle_unknown='ignore',min_frequency=25)
scale=StandardScaler()
with threadpool_limits(limits=2):
    X,Z=[hstack([s,csr_matrix(d),np.ones((len(d),1))],format='csr') for s,d in zip(
        (enc.fit_transform(make(a,edges)),enc.transform(make(b,edges))),
        (scale.fit_transform(a[nums]),scale.transform(b[nums])))]
    # Pair interactions strongly regularized, allowing smooth marginal estimates.
    source=[len(v) for v in enc.categories_]
    count=len(cols)
    # infrequent columns require actual output widths rather than raw category sizes.
    names=enc.get_feature_names_out()
    penalty=np.r_[np.array([400. if '__' in n else 160. for n in names]),np.full(len(nums),2.),0.]
    precondition=(np.asarray(X.power(2).sum(axis=0)).ravel()*.13+penalty)**(-.5)
    target=y[index]
    def obj(t):
        beta=t*precondition;z=X@beta
        return np.logaddexp(0,z).sum()-target@z+.5*(beta*penalty)@beta,(X.T@(expit(z)-target)+penalty*beta)*precondition
    t=time.perf_counter()
    res=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':220,'ftol':1e-9})
    p=expit(Z@(res.x*precondition))
    np.savez_compressed(out/f'interactions_{"test" if refit else "val"}.npz',id=b.id.to_numpy(),p=p)
    print(res.message,res.nit,flush=True)
    print('Interactions',refit,'seconds',time.perf_counter()-t,'AUC',None if refit else roc_auc_score(y[va],p),flush=True)
    (out/f'interactions_{"test" if refit else "val"}.json').write_text(json.dumps(dict(success=bool(res.success),iterations=res.nit,seconds=time.perf_counter()-t,features=X.shape[1]),indent=2))
