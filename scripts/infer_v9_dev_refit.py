"""Unified inference entry for the frozen v009-dev-refit pipeline.

Example:
    python scripts/infer_v9_dev_refit.py --check
    python scripts/infer_v9_dev_refit.py --input new_rows.csv --output new_scores.csv

The training data are used only to rebuild the frozen feature vocabularies and
target-encoding tables. Holdout labels are never read.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v9_dev_refit_pipeline as p

OUT = p.OUT
MODELS = p.MODELS
PRED = p.PRED


def v6_new_te(state, y, train_rows):
    codes, n, nt = state["codes"], state["n"], state["nt"]
    H = np.empty((state["nh"], codes.shape[1]), dtype="float32")
    for j in range(codes.shape[1]):
        c = codes[:, j]
        size = int(c.max()) + 1
        prior = y[train_rows].mean()
        ct = np.bincount(c[train_rows], minlength=size)
        sy = np.bincount(c[train_rows], weights=y[train_rows], minlength=size)
        rate = (sy + p.V6_CFG["smoothing"] * prior) / (ct + p.V6_CFG["smoothing"])
        H[:, j] = rate[c[n + nt:]]
    return logit(np.clip(H, 1e-5, 1 - 1e-5))


def predict_v006(dev, new, test, i, k):
    y = dev.attrition.eq("Yes").to_numpy(dtype="int32")
    state = p.v6_build_static(dev, new, test)
    n, nt = state["n"], state["nt"]
    folds = list(StratifiedKFold(p.V6_CFG["outer_folds"], shuffle=True,
                                 random_state=p.V6_CFG["seed"]).split(np.arange(n), y))
    hp = {k: [] for k in ["glm", "raw_stair", "value_te"]}
    for f, (tr, _) in enumerate(folds):
        H = v6_new_te(state, y, tr)
        sup = p.v6_surprises(state["joined"], state["group_codes"], tr)
        base = np.column_stack([state["static"], sup])
        base_h = base[n + nt:]
        bundle = __import__("joblib").load(MODELS / f"v006_fold_{f + 1}.joblib")
        hp["glm"].append(bundle["glm"].predict_proba(
            bundle["scaler"].transform(H))[:, 1])
        hp["raw_stair"].append(bundle["raw_stair"].predict_proba(base_h)[:, 1])
        hp["value_te"].append(bundle["value_te"].predict_proba(
            np.column_stack([base_h, H]))[:, 1])
    return {k: np.mean(np.vstack(v), axis=0) for k, v in hp.items()}


def predict_v004(dev, new):
    cols = list(dev.columns.drop(["id", "attrition"]))
    cats = [c for c in cols if c not in list(dev[cols].select_dtypes(include="number"))]
    v002 = p.predict_v002(dev, new, None)
    v003_bundle = __import__("joblib").load(MODELS / "v003_net.joblib")
    (_, X3), _, _ = p.v3_feature_parts(dev, new, v003_bundle["nums"], v003_bundle["cats"],
                                       enc=v003_bundle["encoder"], scaler=v003_bundle["scaler"])
    v003 = p.v3_net_predict(v003_bundle, X3)
    cat_plain = __import__("joblib").load(MODELS / "v004_plain.joblib")
    cat_cross = __import__("joblib").load(MODELS / "v004_cross.joblib")
    xp = new[cols].copy(); xc = p.v4_extra(new, cols)
    for z in [xp, xc]:
        for c in cats:
            z[c] = z[c].astype(str)
    plain = cat_plain.predict_proba(xp)[:, 1]
    cross = cat_cross.predict_proba(xc)[:, 1]
    smooth_bundle = __import__("joblib").load(MODELS / "v004_smooth.joblib")
    xs, _ = p.v4_smooth_matrices(dev, [new], bundle=smooth_bundle)
    smooth = np.mean([net.predict_proba(xs[0])[:, 1]
                      for snaps in smooth_bundle["models"] for net in snaps], axis=0)
    add_bundle = __import__("joblib").load(MODELS / "v004_additive_offset.joblib")
    def prep(d):
        u = d[cols].copy(); u.monthly_income = u.monthly_income // 100
        return u
    one = add_bundle["encoder"].transform(prep(new))
    dense = add_bundle["scaler"].transform(new[add_bundle["nums"]])
    mat = hstack([one, csr_matrix(dense), csr_matrix(np.ones((len(new), 1)))], format="csr")
    additive = expit(mat @ add_bundle["beta"])
    v = new[cols].copy()
    for c in cats:
        v[c] = v[c].astype(pd.CategoricalDtype(categories=add_bundle["cat_categories"][c]))
    offset = expit(mat @ add_bundle["beta"] + add_bundle["offset_model"].predict(v, raw_score=True))
    return v002, v003, {"plain": plain, "cross": cross, "smooth": smooth,
                        "additive": additive, "offset": offset}


def infer_final(dev, new, test, i, k):
    v002, v003, v004 = predict_v004(dev, new)
    names = ["lgb_leaves15", "cat_depth7", "net", "plain", "cross", "smooth", "offset", "additive"]
    probs = [v002["lgb_leaves15"], v002["cat_depth7"], v003,
             v004["plain"], v004["cross"], v004["smooth"], v004["offset"], v004["additive"]]
    meta = json.loads((ROOT / "submissions/submission_v004.json").read_text())
    coef = np.array([meta["coefficients"][n] for n in names])
    X = np.column_stack([logit(np.clip(x, 1e-6, 1 - 1e-6)) for x in probs])
    v004_meta = expit(meta["intercept"] + X @ coef)
    v006 = predict_v006(dev, new, test, i, k)
    own = 0.2 * p.normal(v006["glm"]) + 0.3 * p.normal(v006["raw_stair"]) + 0.5 * p.normal(v006["value_te"])
    v006_score = 0.5 * p.normal(v004_meta) + 0.5 * p.normal(own)
    reused = p.predict_saved_components(dev, new, test, i, k, save=False)
    pool_names = ["glm_lgb", "glm_lgb_extra", "s43_standard", "s43_extra",
                  "s137_standard", "s137_extra", "s2026_standard", "s2026_extra"]
    pool = np.mean([logit(np.clip(reused[n]["holdout"], 1e-6, 1 - 1e-6))
                    for n in pool_names], axis=0)
    v008_score = 0.35 * p.normal(v006_score) + 0.65 * p.normal(pool)
    rp = np.mean([logit(np.clip(reused[n]["holdout"], 1e-6, 1 - 1e-6))
                  for n in ["realmlp_A_s42", "realmlp_B_s43"]], axis=0)
    v009 = 0.5 * p.normal(v008_score) + 0.5 * p.normal(rp)
    return v009, {"v004_probability": v004_meta, "v006_glm": v006["glm"],
                  "v006_raw_stair": v006["raw_stair"], "v006_value_te": v006["value_te"],
                  "v006_score": v006_score, "v008_score": v008_score, "v009_score": v009}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="CSV with id and training feature columns")
    ap.add_argument("--output", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    dev, holdout, test, i, k, split = p.load_data()
    new = holdout if args.input is None else pd.read_csv(args.input)
    if args.input is not None:
        ids = new.id.to_numpy(dtype=np.int64)
    else:
        ids = holdout.id.to_numpy(dtype=np.int64)
    t0 = time.perf_counter()
    score, layers = infer_final(dev, new, test, i, k)
    out = pd.DataFrame({"id": ids, "score": score})
    dest = PRED / "v009_dev_refit_holdout_reload.csv" if args.output is None else Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    summary = {"rows": len(out), "score_min": float(score.min()),
               "score_max": float(score.max()), "seconds": time.perf_counter() - t0,
               "output": str(dest), "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    if args.check:
        frozen = pd.read_csv(PRED / "v009_dev_refit_holdout.csv")
        assert np.array_equal(frozen.id.to_numpy(), out.id.to_numpy())
        summary["max_abs_diff_vs_frozen"] = float(np.max(np.abs(
            frozen.score.to_numpy() - out.score.to_numpy())))
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
