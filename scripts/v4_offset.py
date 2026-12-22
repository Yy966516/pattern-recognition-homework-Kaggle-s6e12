"""Regularized per-value log odds followed by boosted residuals."""
from v4_train import *
from scipy.optimize import minimize
from scipy.special import expit
from lightgbm import LGBMClassifier
with threadpool_limits(limits=2):
    def prep(d):
        u=d[cols].copy()
        u.monthly_income=u.monthly_income//100
        return u
    enc=OneHotEncoder(handle_unknown='ignore')
    scaler=StandardScaler()
    X,Z=[hstack([s,csr_matrix(d),np.ones((len(d),1))],format='csr') for s,d in zip(
        (enc.fit_transform(prep(a)),enc.transform(prep(b))),
        (scaler.fit_transform(a[nums]),scaler.transform(b[nums])))]
    # Precondition to reduce the effect of differences in column counts.
    penalty=np.r_[np.full(X.shape[1]-len(nums)-1,120.),np.full(len(nums),2.),0.]
    scale=(np.asarray(X.power(2).sum(axis=0)).ravel()*.13+penalty)**(-.5)
    target=y[idx]
    def obj(t):
        beta=t*scale
        z=X@beta
        loss=np.logaddexp(0,z).sum()-target@z+.5*(beta*penalty)@beta
        return loss,(X.T@(expit(z)-target)+penalty*beta)*scale
    res=minimize(obj,np.zeros(len(scale)),jac=True,method='L-BFGS-B',options={'maxiter':120})
    print(res.message,res.nit,flush=True)
    init=X@(res.x*scale)
    z=Z@(res.x*scale)
    save('additive',expit(z))
    u,v=a[cols].copy(),b[cols].copy()
    for c in cats:
        dtype=pd.CategoricalDtype(categories=u[c].unique())
        u[c]=u[c].astype(dtype)
        v[c]=v[c].astype(dtype)
    model=LGBMClassifier(n_estimators=440,learning_rate=.04,num_leaves=11,min_child_samples=400,
             reg_lambda=18,colsample_bytree=.8,random_state=71,n_jobs=4,verbosity=-1,force_col_wise=True)
    model.fit(u,target,init_score=init)
    save('offset',expit(z+model.predict(v,raw_score=True)))
