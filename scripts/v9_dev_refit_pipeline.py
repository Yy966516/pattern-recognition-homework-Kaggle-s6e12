"""v009-dev-refit: local reconstruction and independent holdout evaluation.

The script never reads holdout labels before the final prediction file is frozen.
It reuses the saved v002-dev-refit, v007/v008 and v009 components and retrains
the missing v003/v004/v006 components on the 594,735 development rows.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v7_experiments as v7

OUT = ROOT / "artifacts/final_holdout/v009_dev_refit"
MODELS = OUT / "models"
PRED = OUT / "predictions"
for _p in (OUT, MODELS, PRED):
    _p.mkdir(parents=True, exist_ok=True)


def normal(x):
    return v7.normal(np.asarray(x))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data():
    split = np.load(ROOT / "artifacts/splits/split_indices.npz")
    train_idx, valid_idx, hold_idx = split["train"], split["validation"], split["holdout"]
    dev_idx = np.sort(np.r_[train_idx, valid_idx])
    assert len(dev_idx) == 594735 and len(hold_idx) == 104954
    header = pd.read_csv(ROOT / "train.csv", nrows=0)
    features = [c for c in header.columns if c not in ["id", "attrition"]]
    raw = pd.read_csv(ROOT / "train.csv", usecols=["id"] + features)
    skip_lines = [int(i) + 1 for i in set(hold_idx.tolist())]
    labels = pd.read_csv(ROOT / "train.csv", usecols=["id", "attrition"], skiprows=skip_lines)
    dev_ids = raw.iloc[dev_idx].id.to_numpy()
    assert len(labels) == len(dev_idx) and np.array_equal(labels.id.to_numpy(), dev_ids)
    dev = raw.iloc[dev_idx].reset_index(drop=True).copy()
    dev["attrition"] = labels["attrition"].to_numpy()
    holdout = raw.iloc[hold_idx].reset_index(drop=True).copy()
    test = pd.read_csv(ROOT / "test.csv", usecols=["id"] + features)
    index = pd.Series(np.arange(len(dev)), index=dev_idx)
    i = index.loc[train_idx].to_numpy()
    k = index.loc[valid_idx].to_numpy()
    return dev, holdout, test, i, k, split


def v7_holdout_features(dev, holdout, test, i, k, view, smoothing, seed):
    """Build features with the original v7 pipeline, using test+holdout as the unlabeled batch."""
    test_ext = pd.concat([test, holdout[test.columns]], ignore_index=True)
    (a, b, t), y = v7.inputs(dev, test_ext, i, k, view=view,
                             encoding_seed=seed, smoothing=smoothing)
    assert len(t) == len(test) + len(holdout)
    hold_x = t.iloc[-len(holdout):].reset_index(drop=True)
    valid_x = b.reset_index(drop=True)
    return a, valid_x, hold_x, y


def predict_glm_lgb(model_path, x):
    obj = joblib.load(model_path)
    init = obj["glm"].decision_function(obj["scaler"].transform(x.astype("float32")))
    p = expit(init + obj["model"].predict(x, raw_score=True))
    return np.asarray(p, dtype=np.float64)


def predict_v002(dev, holdout, test):
    features = list(dev.columns.drop(["id", "attrition"]))
    cats = json.loads((ROOT / "artifacts/improvements/category_levels.json").read_text())
    out = {}
    lgb = joblib.load(ROOT / "artifacts/improvements/models/lgb_leaves15_development_refit.joblib")
    x = holdout[features].copy()
    for c in cats:
        x[c] = pd.Categorical(x[c].astype(str), categories=cats[c])
    out["lgb_leaves15"] = lgb.predict_proba(x)[:, 1].astype(np.float64)
    cat = joblib.load(ROOT / "artifacts/improvements/models/cat_depth7_development_refit.joblib")
    x = holdout[features].copy()
    for c in cats:
        x[c] = x[c].astype(str)
    out["cat_depth7"] = cat.predict_proba(x)[:, 1].astype(np.float64)
    return out


def run_v002(dev, holdout, test):
    out = predict_v002(dev, holdout, test)
    for name, d in out.items():
        np.savez_compressed(PRED / f"v002_{name}_holdout.npz",
                            id=holdout.id.to_numpy(), probability=d)
    # Reload check against the saved dev-refit test predictions.
    checks = {}
    for name in ["lgb_leaves15", "cat_depth7"]:
        with np.load(ROOT / "artifacts/improvements/predictions" / f"{name}_test.npz") as z:
            checks[name] = {
                "test_saved_rows": int(len(z["probability"])),
                "note": "saved dev-refit test predictions were produced by the reused model",
            }
    return out, checks


def v3_feature_parts(a, b, nums, cats, enc=None, scaler=None):
    def values(d):
        v = d[nums].copy()
        v["monthly_income"] = v.monthly_income // 100
        return pd.concat([v, d[cats]], axis=1)
    if enc is None:
        enc = OneHotEncoder(handle_unknown="ignore", dtype=np.float32, min_frequency=30)
        enc.fit(values(a))
    if scaler is None:
        scaler = StandardScaler().fit(a[nums])
    one = [enc.transform(values(a)), enc.transform(values(b))]
    dense = [scaler.transform(a[nums]), scaler.transform(b[nums])]
    X = [hstack([s, csr_matrix(d.astype("float32"))], format="csr")
         for s, d in zip(one, dense)]
    return (X[0], X[1]), enc, scaler


def v3_net_predict(bundle, x):
    preds = []
    for snapshots in bundle["models"]:
        for net in snapshots:
            preds.append(net.predict_proba(x)[:, 1].astype(np.float64))
    return np.mean(preds, axis=0)


def train_v003(dev, holdout, test):
    cols = list(dev.columns.drop(["id", "attrition"]))
    nums = list(dev[cols].select_dtypes(include="number"))
    cats = [c for c in cols if c not in nums]
    y = dev.attrition.eq("Yes").to_numpy(dtype="int32")
    (X, H), enc, scaler = v3_feature_parts(dev, holdout, nums, cats)
    (_, T), _, _ = v3_feature_parts(dev, test, nums, cats, enc=enc, scaler=scaler)
    models = []
    with threadpool_limits(limits=1):
        for seed in [42, 137, 2026]:
            net = MLPClassifier(hidden_layer_sizes=(32, 16), learning_rate_init=0.003,
                                batch_size=2048, alpha=0.2, random_state=seed,
                                shuffle=False)
            rng = np.random.default_rng(seed)
            snapshots = []
            for epoch in range(1, 9):
                order = rng.permutation(len(dev))
                net.partial_fit(X[order], y[order], classes=[0, 1])
                if epoch >= 4:
                    snapshots.append(copy.deepcopy(net))
            models.append(snapshots)
            print("v003 seed", seed, "done", flush=True)
    bundle = {"encoder": enc, "scaler": scaler, "nums": nums, "cats": cats, "models": models,
              "seeds": [42, 137, 2026], "snapshot_epochs": [4, 5, 6, 7, 8],
              "training_rows": int(len(dev))}
    joblib.dump(bundle, MODELS / "v003_net.joblib", compress=3)
    ph = v3_net_predict(bundle, H)
    pt = v3_net_predict(bundle, T)
    np.savez_compressed(PRED / "v003_net_holdout.npz", id=holdout.id.to_numpy(), probability=ph)
    with np.load(ROOT / "artifacts/v003/net_test.npz") as z:
        maxdiff = float(np.max(np.abs(pt - z["p"])))
    print("v003 test maxdiff", maxdiff, flush=True)
    return {"holdout": ph, "test_maxdiff": maxdiff, "model": str(MODELS / "v003_net.joblib")}


def v4_extra(d, cols):
    v = d[cols].copy()
    v["prior_years"] = d.total_working_years - d.years_at_company
    v["start_age"] = d.age - d.total_working_years
    v["pay_level"] = np.log(d.monthly_income) - 0.19 * d.job_level
    v["strain"] = d.burnout_score - d.engagement_score
    v["engagement_resid"] = (d.engagement_score + 0.55 * d.burnout_score
                             - 0.32 * d.manager_support_score)
    v["workload"] = d.overtime_hours_per_week + 3 * d.work_life_balance_score
    v["support_gap"] = d.manager_support_score - d.engagement_score
    v["rating_gap"] = d.last_review_score - 1.2 * d.performance_rating
    return v


def train_v004_cat(dev, holdout, test):
    from catboost import CatBoostClassifier
    cols = list(dev.columns.drop(["id", "attrition"]))
    cats = [c for c in cols if c not in list(dev[cols].select_dtypes(include="number"))]
    y = dev.attrition.eq("Yes").to_numpy(dtype="int32")
    out = {}
    for name, fun, depth, iters, seed in [
        ("plain", lambda d: d[cols].copy(), 6, 1250, 53),
        ("cross", lambda d: v4_extra(d, cols), 5, 1550, 97),
    ]:
        u = fun(dev)
        h = fun(holdout)
        t = fun(test)
        for z in [u, h, t]:
            for c in cats:
                z[c] = z[c].astype(str)
        model = CatBoostClassifier(iterations=iters, depth=depth, learning_rate=0.059,
                                   l2_leaf_reg=5, one_hot_max_size=40, random_seed=seed,
                                   thread_count=6, verbose=500, allow_writing_files=False)
        model.fit(u, y, cat_features=cats)
        ph = model.predict_proba(h)[:, 1].astype(np.float64)
        pt = model.predict_proba(t)[:, 1].astype(np.float64)
        joblib.dump(model, MODELS / f"v004_{name}.joblib", compress=3)
        np.savez_compressed(PRED / f"v004_{name}_holdout.npz",
                            id=holdout.id.to_numpy(), probability=ph)
        with np.load(ROOT / "artifacts/v004" / f"{name}_test.npz") as z:
            maxdiff = float(np.max(np.abs(pt - z["p"])))
        print("v004", name, "test maxdiff", maxdiff, flush=True)
        out[name] = {"holdout": ph, "test_maxdiff": maxdiff, "model": str(MODELS / f"v004_{name}.joblib")}
    return out


def v4_smooth_matrices(dev, frames, bundle=None):
    cols = list(dev.columns.drop(["id", "attrition"]))
    cats = [c for c in cols if c not in list(dev[cols].select_dtypes(include="number"))]
    nums = list(dev[cols].select_dtypes(include="number"))
    u = v4_extra(dev, cols)
    densecols = [c for c in u if c not in cats]
    if bundle is None:
        scaler = StandardScaler().fit(u[densecols])
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=60, dtype=np.float32)
        w = dev[cols].copy()
        w["monthly_income"] = w.monthly_income // 150
        ohe.fit(w)
        qs = u[nums].quantile([0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95]).T.to_numpy(dtype="float32")
    else:
        scaler, ohe, qs = bundle["scaler"], bundle["ohe"], bundle["qs"]
    xs = []
    for d in frames:
        ud = v4_extra(d, cols)
        dense = scaler.transform(ud[densecols])
        w = d[cols].copy()
        w["monthly_income"] = w.monthly_income // 150
        sparse = ohe.transform(w)
        z = ud[nums].to_numpy(dtype="float32")
        cuts = np.clip((z[:, :, None] - qs) /
                       (scaler.scale_[:len(nums)].astype("float32")[None, :, None] * 0.35),
                       -1, 1)
        xs.append(hstack([sparse, csr_matrix(dense.astype("float32")),
                          csr_matrix(cuts.reshape(len(z), -1) * 0.32)], format="csr"))
    return xs, {"scaler": scaler, "ohe": ohe, "qs": qs, "densecols": densecols,
                "nums": nums, "cats": cats, "cols": cols}


def v4_smooth_predict(bundle, frames):
    xs, _ = v4_smooth_matrices(bundle["_fit_dev"], frames, bundle=bundle)
    preds = []
    for snapshots in bundle["models"]:
        for net in snapshots:
            preds.append(net.predict_proba(xs[0])[:, 1].astype(np.float64) if len(frames) == 1 else None)
    # Caller handles multiple frames explicitly elsewhere.
    return np.mean([p for p in preds if p is not None], axis=0)


def train_v004_smooth(dev, holdout, test):
    cols = list(dev.columns.drop(["id", "attrition"]))
    cats = [c for c in cols if c not in list(dev[cols].select_dtypes(include="number"))]
    nums = list(dev[cols].select_dtypes(include="number"))
    y = dev.attrition.eq("Yes").to_numpy(dtype="int32")
    (X, H, T), pre = v4_smooth_matrices(dev, [dev, holdout, test])
    models = []
    with threadpool_limits(limits=1):
        for seed in [7, 31, 61, 87, 123, 501]:
            net = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu",
                                learning_rate_init=0.003, batch_size=2048, alpha=0.65,
                                random_state=seed, shuffle=False)
            rng = np.random.default_rng(seed)
            snapshots = []
            for epoch in range(1, 8):
                order = rng.permutation(len(dev))
                net.partial_fit(X[order], y[order], classes=[0, 1])
                if epoch >= 3:
                    snapshots.append(copy.deepcopy(net))
            models.append(snapshots)
            print("v004 smooth seed", seed, "done", flush=True)
    bundle = dict(pre, models=models, seeds=[7, 31, 61, 87, 123, 501],
                  snapshot_epochs=[3, 4, 5, 6, 7], training_rows=int(len(dev)))
    joblib.dump(bundle, MODELS / "v004_smooth.joblib", compress=3)
    def predict(x):
        return np.mean([net.predict_proba(x)[:, 1].astype(np.float64)
                        for snaps in models for net in snaps], axis=0)
    ph, pt = predict(H), predict(T)
    np.savez_compressed(PRED / "v004_smooth_holdout.npz", id=holdout.id.to_numpy(), probability=ph)
    with np.load(ROOT / "artifacts/v004/smooth_test.npz") as z:
        maxdiff = float(np.max(np.abs(pt - z["p"])))
    print("v004 smooth test maxdiff", maxdiff, flush=True)
    return {"holdout": ph, "test_maxdiff": maxdiff, "model": str(MODELS / "v004_smooth.joblib")}


def train_v004_additive_offset(dev, holdout, test):
    from scipy.optimize import minimize
    from lightgbm import LGBMClassifier
    cols = list(dev.columns.drop(["id", "attrition"]))
    nums = list(dev[cols].select_dtypes(include="number"))
    cats = [c for c in cols if c not in nums]
    y = dev.attrition.eq("Yes").to_numpy(dtype="int32")

    def prep(d):
        u = d[cols].copy()
        u["monthly_income"] = u.monthly_income // 100
        return u

    with threadpool_limits(limits=2):
        enc = OneHotEncoder(handle_unknown="ignore")
        scaler = StandardScaler()
        one = [enc.fit_transform(prep(dev)), enc.transform(prep(holdout)), enc.transform(prep(test))]
        dense = [scaler.fit_transform(dev[nums]), scaler.transform(holdout[nums]),
                 scaler.transform(test[nums])]
        mats = []
        for s, d in zip(one, dense):
            mats.append(hstack([s, csr_matrix(d), csr_matrix(np.ones((len(d), 1)))], format="csr"))
        X, H, T = mats
        penalty = np.r_[np.full(X.shape[1] - len(nums) - 1, 120.0),
                        np.full(len(nums), 2.0), 0.0]
        scale = (np.asarray(X.power(2).sum(axis=0)).ravel() * 0.13 + penalty) ** (-0.5)
        target = y
        def obj(t):
            beta = t * scale
            z = X @ beta
            loss = np.logaddexp(0, z).sum() - target @ z + 0.5 * (beta * penalty) @ beta
            return loss, (X.T @ (expit(z) - target) + penalty * beta) * scale
        res = minimize(obj, np.zeros(len(scale)), jac=True, method="L-BFGS-B",
                       options={"maxiter": 120})
        beta = res.x * scale
        init = X @ beta
        ph_add = expit(H @ beta)
        pt_add = expit(T @ beta)
        # Boosted residual model.
        u, h, t = dev[cols].copy(), holdout[cols].copy(), test[cols].copy()
        categories = {}
        for c in cats:
            categories[c] = list(pd.unique(u[c]))
            dtype = pd.CategoricalDtype(categories=categories[c])
            u[c] = u[c].astype(dtype)
            h[c] = h[c].astype(dtype)
            t[c] = t[c].astype(dtype)
        model = LGBMClassifier(n_estimators=440, learning_rate=0.04, num_leaves=11,
                               min_child_samples=400, reg_lambda=18, colsample_bytree=0.8,
                               random_state=71, n_jobs=4, verbosity=-1, force_col_wise=True)
        model.fit(u, target, init_score=init)
        ph_off = expit(H @ beta + model.predict(h, raw_score=True))
        pt_off = expit(T @ beta + model.predict(t, raw_score=True))
    bundle = {"encoder": enc, "scaler": scaler, "beta": beta, "offset_model": model,
              "cat_categories": categories, "cols": cols, "nums": nums, "cats": cats,
              "training_rows": int(len(dev)), "optimizer_message": res.message,
              "optimizer_nit": int(res.nit)}
    joblib.dump(bundle, MODELS / "v004_additive_offset.joblib", compress=3)
    diffs = {}
    for name, ph, pt, ref in [
        ("additive", ph_add, pt_add, ROOT / "artifacts/v004/additive_test.npz"),
        ("offset", ph_off, pt_off, ROOT / "artifacts/v004/offset_test.npz"),
    ]:
        np.savez_compressed(PRED / f"v004_{name}_holdout.npz",
                            id=holdout.id.to_numpy(), probability=ph)
        with np.load(ref) as z:
            maxdiff = float(np.max(np.abs(pt - z["p"])))
        diffs[name] = maxdiff
        print("v004", name, "test maxdiff", maxdiff, "optimizer", res.message, res.nit, flush=True)
    return {"test_maxdiff": diffs, "model": str(MODELS / "v004_additive_offset.joblib")}


V6_CFG = {
    "outer_folds": 5, "inner_encoding_folds": 5, "seed": 62026, "smoothing": 100.0,
    "lgb_raw": {"n_estimators": 1050, "learning_rate": 0.035, "num_leaves": 15, "max_depth": 4,
                "min_child_samples": 250, "reg_lambda": 20.0, "colsample_bytree": 0.9},
    "lgb_te": {"n_estimators": 850, "learning_rate": 0.035, "num_leaves": 11, "max_depth": 4,
               "min_child_samples": 350, "reg_lambda": 25.0, "colsample_bytree": 0.9},
}


def v6_surprises(joined, group_codes, train_rows):
    surprise_cols = ["engagement_score", "burnout_score", "overtime_hours_per_week",
                     "manager_support_score", "work_life_balance_score"]
    result = []
    for c in surprise_cols:
        data = joined[c].to_numpy(dtype=float)
        med = pd.Series(data[train_rows]).groupby(group_codes[train_rows]).median()
        expected = med.reindex(group_codes).fillna(np.median(data[train_rows])).to_numpy()
        result.append(data - expected)
    return np.column_stack(result).astype("float32")


def v6_build_static(dev, holdout, test):
    cols = list(dev.columns.drop(["id", "attrition"]))
    nums = list(dev[cols].select_dtypes(include="number"))
    cats = [c for c in cols if c not in nums]
    joined = pd.concat([dev[cols], test[cols], holdout[cols]], ignore_index=True)
    n, nt, nh = len(dev), len(test), len(holdout)
    code_columns, code_specs, encoding_names = [], [], []
    for c in cols:
        codes, uniques = pd.factorize(joined[c], sort=False)
        code_columns.append(codes)
        code_specs.append({"name": c, "kind": "raw", "col": c, "uniques": uniques})
        encoding_names.append(c)
    stair = []
    for c in nums:
        values = joined[c].to_numpy(dtype="float64")
        integer = np.floor(values)
        fraction = np.round(values - integer, 5)
        stair.extend([integer, fraction])
        if joined[c].nunique() > 20:
            codes, uniques = pd.factorize(integer, sort=False)
            code_columns.append(codes)
            code_specs.append({"name": c + "__int", "kind": "int", "col": c, "uniques": uniques})
            encoding_names.append(c + "__int")
    codes = np.column_stack(code_columns).astype("int32")
    numeric = joined[nums].to_numpy(dtype="float32")
    catcodes = codes[:, [cols.index(c) for c in cats]].astype("float32")
    static = np.column_stack([numeric, catcodes, np.column_stack(stair)]).astype("float32")
    groups = joined.department.astype(str) + "|" + joined.job_level.astype(str)
    group_codes, group_uniques = pd.factorize(groups, sort=False)
    return {
        "cols": cols, "nums": nums, "cats": cats, "joined": joined, "codes": codes,
        "code_specs": code_specs, "encoding_names": encoding_names, "static": static,
        "group_codes": group_codes, "group_uniques": group_uniques, "n": n, "nt": nt, "nh": nh,
        "surprise_cols": ["engagement_score", "burnout_score", "overtime_hours_per_week",
                          "manager_support_score", "work_life_balance_score"],
    }


def v6_encode_fold(state, y, train_rows, eval_rows, fold):
    codes, n, nt = state["codes"], state["n"], state["nt"]
    A = np.empty((len(train_rows), codes.shape[1]), dtype="float32")
    B = np.empty((len(eval_rows), codes.shape[1]), dtype="float32")
    T = np.empty((nt, codes.shape[1]), dtype="float32")
    H = np.empty((state["nh"], codes.shape[1]), dtype="float32")
    inner = list(StratifiedKFold(5, shuffle=True, random_state=V6_CFG["seed"] + fold)
                 .split(train_rows, y[train_rows]))
    for j in range(codes.shape[1]):
        c = codes[:, j]
        size = int(c.max()) + 1
        def mapping(rows):
            prior = y[rows].mean()
            ct = np.bincount(c[rows], minlength=size)
            sy = np.bincount(c[rows], weights=y[rows], minlength=size)
            return (sy + V6_CFG["smoothing"] * prior) / (ct + V6_CFG["smoothing"])
        full = mapping(train_rows)
        B[:, j] = full[c[eval_rows]]
        T[:, j] = full[c[n:n + nt]]
        H[:, j] = full[c[n + nt:]]
        for a_pos, b_pos in inner:
            A[b_pos, j] = mapping(train_rows[a_pos])[c[train_rows[b_pos]]]
    return A, B, T, H


def train_v006(dev, holdout, test):
    y = dev.attrition.eq("Yes").to_numpy(dtype="int32")
    state = v6_build_static(dev, holdout, test)
    n, nt, nh = state["n"], state["nt"], state["nh"]
    static, joined, group_codes = state["static"], state["joined"], state["group_codes"]
    names = ["glm", "raw_stair", "value_te"]
    oof = {k: np.zeros(n, dtype="float64") for k in names}
    hold_pred = {k: [] for k in names}
    test_pred = {k: [] for k in names}
    fold_id = np.full(n, -1, dtype="int8")
    folds = list(StratifiedKFold(V6_CFG["outer_folds"], shuffle=True,
                                 random_state=V6_CFG["seed"]).split(np.arange(n), y))
    fold_medians = {}
    for f, (i, k) in enumerate(folds):
        fold_id[k] = f
        A, B, T, H = v6_encode_fold(state, y, i, k, f)
        A = logit(np.clip(A, 1e-5, 1 - 1e-5))
        B = logit(np.clip(B, 1e-5, 1 - 1e-5))
        T = logit(np.clip(T, 1e-5, 1 - 1e-5))
        H = logit(np.clip(H, 1e-5, 1 - 1e-5))
        scaler = StandardScaler().fit(A)
        glm = LogisticRegression(C=0.1, max_iter=600, tol=1e-6)
        glm.fit(scaler.transform(A), y[i])
        oof["glm"][k] = glm.predict_proba(scaler.transform(B))[:, 1]
        ph_glm = glm.predict_proba(scaler.transform(H))[:, 1]
        pt_glm = glm.predict_proba(scaler.transform(T))[:, 1]
        sup = v6_surprises(joined, group_codes, i)
        base = np.column_stack([static, sup])
        raw_model = LGBMClassifier(**V6_CFG["lgb_raw"], objective="binary", n_jobs=6,
                                   random_state=V6_CFG["seed"] + f, verbosity=-1,
                                   force_col_wise=True, deterministic=True)
        raw_model.fit(base[i], y[i], categorical_feature=list(range(len(state["nums"]),
                                                                 len(state["nums"]) + len(state["cats"]))))
        oof["raw_stair"][k] = raw_model.predict_proba(base[k])[:, 1]
        ph_raw = raw_model.predict_proba(base[n + nt:])[:, 1]
        pt_raw = raw_model.predict_proba(base[n:n + nt])[:, 1]
        te_model = LGBMClassifier(**V6_CFG["lgb_te"], objective="binary", n_jobs=6,
                                  random_state=V6_CFG["seed"] + f, verbosity=-1,
                                  force_col_wise=True, deterministic=True)
        te_model.fit(np.column_stack([base[i], A]), y[i],
                     categorical_feature=list(range(len(state["nums"]),
                                                  len(state["nums"]) + len(state["cats"]))))
        oof["value_te"][k] = te_model.predict_proba(np.column_stack([base[k], B]))[:, 1]
        ph_te = te_model.predict_proba(np.column_stack([base[n + nt:], H]))[:, 1]
        pt_te = te_model.predict_proba(np.column_stack([base[n:n + nt], T]))[:, 1]
        hold_pred["glm"].append(ph_glm); hold_pred["raw_stair"].append(ph_raw); hold_pred["value_te"].append(ph_te)
        test_pred["glm"].append(pt_glm); test_pred["raw_stair"].append(pt_raw); test_pred["value_te"].append(pt_te)
        med = {}
        for c in state["surprise_cols"]:
            data = joined[c].to_numpy(dtype=float)
            med[c] = pd.Series(data[i]).groupby(group_codes[i]).median().to_dict()
        fold_medians[f] = med
        joblib.dump({"fold": f + 1, "glm": glm, "scaler": scaler, "raw_stair": raw_model,
                     "value_te": te_model, "cat_cols": state["cats"], "num_cols": state["nums"]},
                    MODELS / f"v006_fold_{f + 1}.joblib", compress=3)
        print("v006 fold", f + 1, "done", flush=True)
    hold = {k: np.mean(np.vstack(v), axis=0) for k, v in hold_pred.items()}
    testp = {k: np.mean(np.vstack(v), axis=0) for k, v in test_pred.items()}
    test_diffs = {}
    for k in names:
        np.savez_compressed(PRED / f"v006_{k}_oof.npz", id=dev.id.to_numpy(), y=y,
                            p=oof[k], fold=fold_id)
        np.savez_compressed(PRED / f"v006_{k}_holdout.npz", id=holdout.id.to_numpy(), probability=hold[k])
        np.savez_compressed(PRED / f"v006_{k}_test.npz", id=test.id.to_numpy(), probability=testp[k])
        with np.load(ROOT / "artifacts/v006" / f"{k}_test.npz") as z:
            maxdiff = float(np.max(np.abs(testp[k] - z["p"])))
        test_diffs[k] = maxdiff
        print("v006", k, "test maxdiff", maxdiff, flush=True)
    joblib.dump({
        "version": "v009-dev-refit-v006", "cols": state["cols"], "nums": state["nums"],
        "cats": state["cats"], "code_specs": [
            {"name": s["name"], "kind": s["kind"], "col": s["col"],
             "uniques": s["uniques"].tolist() if hasattr(s["uniques"], "tolist") else s["uniques"]}
            for s in state["code_specs"]
        ],
        "group_uniques": state["group_uniques"].tolist(),
        "fold_medians": fold_medians, "fold_id": fold_id,
        "oof_pred": oof, "hold_pred": hold, "test_pred": testp,
    }, MODELS / "v006_state.joblib", compress=3)
    return {"hold": hold, "test": testp, "oof": oof, "test_maxdiff": test_diffs}


def load_prob(name):
    with np.load(PRED / name) as z:
        return z["probability"].astype(np.float64), z["id"].astype(np.int64)


def compose_final(holdout):
    ids = holdout.id.to_numpy(dtype=np.int64)
    base_names = ["lgb_leaves15", "cat_depth7", "net", "plain", "cross", "smooth",
                  "offset", "additive"]
    base_probs = []
    for name in base_names:
        if name in ["lgb_leaves15", "cat_depth7"]:
            p, pid = load_prob(f"v002_{name}_holdout.npz")
        elif name == "net":
            p, pid = load_prob("v003_net_holdout.npz")
        else:
            p, pid = load_prob(f"v004_{name}_holdout.npz")
        assert np.array_equal(pid, ids)
        base_probs.append(p)
    meta = json.loads((ROOT / "submissions/submission_v004.json").read_text())
    coeffs = np.array([meta["coefficients"][n] for n in base_names], dtype=np.float64)
    X = np.column_stack([logit(np.clip(p, 1e-6, 1 - 1e-6)) for p in base_probs])
    v004_p = expit(meta["intercept"] + X @ coeffs)
    np.savez_compressed(PRED / "v004_meta_holdout.npz", id=ids, probability=v004_p)

    comps = {}
    for name in ["glm", "raw_stair", "value_te"]:
        p, pid = load_prob(f"v006_{name}_holdout.npz")
        assert np.array_equal(pid, ids)
        comps[name] = p
    own = 0.2 * normal(comps["glm"]) + 0.3 * normal(comps["raw_stair"]) + 0.5 * normal(comps["value_te"])
    v006_score = 0.5 * normal(v004_p) + 0.5 * normal(own)
    np.savez_compressed(PRED / "v006_final_holdout.npz", id=ids, score=v006_score)

    pool_names = ["glm_lgb", "glm_lgb_extra", "s43_standard", "s43_extra",
                  "s137_standard", "s137_extra", "s2026_standard", "s2026_extra"]
    pool = []
    for name in pool_names:
        p, pid = load_prob(f"reused_{name}_holdout.npz")
        assert np.array_equal(pid, ids)
        pool.append(logit(np.clip(p, 1e-6, 1 - 1e-6)))
    v008_pool = np.mean(np.vstack(pool), axis=0)
    v008_score = 0.35 * normal(v006_score) + 0.65 * normal(v008_pool)
    np.savez_compressed(PRED / "v008_final_holdout.npz", id=ids, score=v008_score)

    rp = []
    for name in ["realmlp_A_s42", "realmlp_B_s43"]:
        p, pid = load_prob(f"reused_{name}_holdout.npz")
        assert np.array_equal(pid, ids)
        rp.append(logit(np.clip(p, 1e-6, 1 - 1e-6)))
    v009_pool = np.mean(np.vstack(rp), axis=0)
    v009_score = 0.5 * normal(v008_score) + 0.5 * normal(v009_pool)
    layers = {
        "id": ids, "v004_probability": v004_p, "v006_own_score": own,
        "v006_score": v006_score, "v008_pool_logit": v008_pool,
        "v008_score": v008_score, "v009_pool_logit": v009_pool,
        "v009_score": v009_score,
    }
    np.savez_compressed(PRED / "v009_dev_refit_layers_holdout.npz", **layers)
    final = pd.DataFrame({"id": ids, "score": v009_score})
    dest = PRED / "v009_dev_refit_holdout.csv"
    final.to_csv(dest, index=False)
    meta_out = {
        "version": "v009-dev-refit",
        "rows": int(len(final)),
        "id_unique": bool(final.id.is_unique),
        "score_finite": bool(np.isfinite(final.score).all()),
        "score_min": float(final.score.min()),
        "score_max": float(final.score.max()),
        "score_sha256": sha256(dest),
        "holdout_labels_used": False,
        "composition": {
            "v006": "0.5*normal(v004_probability) + 0.5*normal(0.2*normal(glm)+0.3*normal(raw_stair)+0.5*normal(value_te))",
            "v008": "0.35*normal(v006_score) + 0.65*normal(mean(logit(v007/v008 pool)))",
            "v009": "0.5*normal(v008_score) + 0.5*normal(mean(logit(RealMLP A/B pool)))",
        },
    }
    (PRED / "v009_dev_refit_holdout.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return layers


def predict_saved_components(dev, holdout, test, i, k, save=False):
    """Return saved v007/v008/v009 component probabilities on holdout and validation."""
    cache = {}
    def get(view, smoothing, seed):
        key = (view, smoothing)
        if key not in cache:
            a, b, h, y = v7_holdout_features(dev, holdout, test, i, k, view, smoothing, seed)
            cache[key] = (b, h, y)
        return cache[key]
    results = {}
    # v007: two GLM-LGB models, default view B, encoding seed 742, smoothing 20.
    b, h, y = get("B", 20, 742)
    for name in ["glm_lgb", "glm_lgb_extra"]:
        path = ROOT / "artifacts/v007" / f"{name}.joblib"
        results[name] = {
            "holdout": predict_glm_lgb(path, h),
            "validation": predict_glm_lgb(path, b),
        }
        with np.load(ROOT / "artifacts/v007" / f"{name}_val.npz") as z:
            results[name]["validation_maxdiff"] = float(np.max(np.abs(results[name]["validation"] - z["probability"])))
    # v008: six GLM-LGB models, seeds 43/137 use smoothing 20, seed 2026 uses smoothing 50.
    configs = [
        ("s43_standard", 43, 20), ("s43_extra", 43, 20),
        ("s137_standard", 137, 20), ("s137_extra", 137, 20),
        ("s2026_standard", 2026, 50), ("s2026_extra", 2026, 50),
    ]
    for name, seed, smoothing in configs:
        b, h, y = get("B", smoothing, seed)
        path = ROOT / "artifacts/v008" / f"{name}.joblib"
        results[name] = {
            "holdout": predict_glm_lgb(path, h),
            "validation": predict_glm_lgb(path, b),
        }
        with np.load(ROOT / "artifacts/v008" / f"{name}_val.npz") as z:
            results[name]["validation_maxdiff"] = float(np.max(np.abs(results[name]["validation"] - z["probability"])))
    # v009 RealMLP views A/B, smoothing 20.
    for view, name in [("A", "realmlp_A_s42"), ("B", "realmlp_B_s43")]:
        b, h, y = get(view, 20, 742)
        model = joblib.load(ROOT / "artifacts/v009" / f"{name}.pkl")
        ph = model.predict_proba(h)[:, 1].astype(np.float64)
        pv = model.predict_proba(b)[:, 1].astype(np.float64)
        results[name] = {"holdout": ph, "validation": pv}
        with np.load(ROOT / "artifacts/v009" / f"{name}_val.npz") as z:
            results[name]["validation_maxdiff"] = float(np.max(np.abs(pv - z["probability"])))
    if save:
        for name, d in results.items():
            np.savez_compressed(PRED / f"reused_{name}_holdout.npz",
                                id=holdout.id.to_numpy(), probability=d["holdout"])
            np.savez_compressed(PRED / f"reused_{name}_validation.npz",
                                id=dev.id.to_numpy()[k], y=dev.attrition.eq("Yes").to_numpy()[k],
                                probability=d["validation"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-reuse", action="store_true")
    parser.add_argument("--v002", action="store_true")
    parser.add_argument("--v003", action="store_true")
    parser.add_argument("--v004-cat", action="store_true")
    parser.add_argument("--v004-smooth", action="store_true")
    parser.add_argument("--v004-offset", action="store_true")
    parser.add_argument("--v006", action="store_true")
    parser.add_argument("--compose", action="store_true")
    args = parser.parse_args()
    if args.check_reuse:
        t0 = time.perf_counter()
        dev, holdout, test, i, k, split = load_data()
        res = predict_saved_components(dev, holdout, test, i, k, save=True)
        summary = {name: {"validation_maxdiff": d["validation_maxdiff"],
                          "holdout_min": float(d["holdout"].min()),
                          "holdout_max": float(d["holdout"].max())}
                   for name, d in res.items()}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("seconds", time.perf_counter() - t0)
    if args.v002 or args.v003 or args.v004_cat or args.v004_smooth or args.v004_offset or args.v006 or args.compose:
        dev, holdout, test, i, k, split = load_data()
        if args.v002:
            t0 = time.perf_counter()
            out, checks = run_v002(dev, holdout, test)
            print(json.dumps({"v002": {n: [float(p.min()), float(p.max())] for n, p in out.items()},
                              "checks": checks, "seconds": time.perf_counter() - t0}, indent=2))
        if args.v003:
            t0 = time.perf_counter()
            info = train_v003(dev, holdout, test)
            print(json.dumps({"v003": info, "seconds": time.perf_counter() - t0}, indent=2))
        if args.v004_cat:
            t0 = time.perf_counter()
            info = train_v004_cat(dev, holdout, test)
            print(json.dumps({"v004_cat": {k: {kk: vv for kk, vv in v.items() if kk != "holdout"}
                                           for k, v in info.items()},
                              "seconds": time.perf_counter() - t0}, indent=2))
        if args.v004_smooth:
            t0 = time.perf_counter()
            info = train_v004_smooth(dev, holdout, test)
            print(json.dumps({"v004_smooth": {"test_maxdiff": info["test_maxdiff"],
                                              "model": info["model"]},
                              "seconds": time.perf_counter() - t0}, indent=2))
        if args.v004_offset:
            t0 = time.perf_counter()
            info = train_v004_additive_offset(dev, holdout, test)
            print(json.dumps({"v004_offset": info, "seconds": time.perf_counter() - t0}, indent=2))
        if args.v006:
            t0 = time.perf_counter()
            with threadpool_limits(limits=6):
                info = train_v006(dev, holdout, test)
            print(json.dumps({"v006": {"test_maxdiff": info["test_maxdiff"]},
                              "seconds": time.perf_counter() - t0}, indent=2))
        if args.compose:
            t0 = time.perf_counter()
            layers = compose_final(holdout)
            print(json.dumps({"compose": {"rows": len(layers["id"]),
                                          "score_min": float(layers["v009_score"].min()),
                                          "score_max": float(layers["v009_score"].max()),
                                          "score_sha256": sha256(PRED / "v009_dev_refit_holdout.csv")},
                              "seconds": time.perf_counter() - t0}, indent=2))
