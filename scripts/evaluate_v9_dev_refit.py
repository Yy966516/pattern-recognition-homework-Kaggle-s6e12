"""Score frozen v009-dev-refit holdout predictions; labels are read only here."""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final_holdout/v009_dev_refit"
PRED = OUT / "predictions"
FIG = ROOT / "report/figures"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()
    cfg = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
    pred_path = PRED / "v009_dev_refit_holdout.csv"
    pred = pd.read_csv(pred_path)
    assert pred.shape == (104954, 2) and list(pred.columns) == ["id", "score"]
    assert pred.id.is_unique and np.isfinite(pred.score).all()
    assert sha(pred_path) == cfg["prediction"]["sha256"]
    labels = pd.read_csv(ROOT / "train.csv", usecols=["id", "attrition"])
    merged = pred.merge(labels, on="id", how="left", validate="one_to_one")
    assert len(merged) == len(pred) and merged.attrition.notna().all()
    y = merged.attrition.eq("Yes").to_numpy(dtype=np.int8)
    s = merged.score.to_numpy(dtype=np.float64)
    results = {}
    auc = roc_auc_score(y, s)
    ap = average_precision_score(y, s)
    results["roc_auc"] = float(auc)
    results["average_precision"] = float(ap)
    results["rows"] = int(len(y))
    results["positives"] = int(y.sum())
    results["negatives"] = int(len(y) - y.sum())
    results["positive_rate"] = float(y.mean())
    # Stratified bootstrap, fixed method/seed, fixed predictions only.
    rng = np.random.default_rng(args.seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    aucs = np.empty(args.bootstrap, dtype=np.float64)
    for b in range(args.bootstrap):
        idx = np.r_[rng.choice(pos, size=len(pos), replace=True),
                    rng.choice(neg, size=len(neg), replace=True)]
        aucs[b] = roc_auc_score(y[idx], s[idx])
    results["auc_ci_low"] = float(np.quantile(aucs, 0.025))
    results["auc_ci_high"] = float(np.quantile(aucs, 0.975))
    results["bootstrap_resamples"] = int(args.bootstrap)
    results["bootstrap_seed"] = int(args.seed)
    results["bootstrap_method"] = "stratified, fixed predictions, percentile interval"
    results["log_loss_brier_calibration_reported"] = False
    results["threshold_metrics_reported"] = False
    results["version"] = "v009-dev-refit"
    results["original_kaggle_v009_public_auc"] = 0.83807
    results["original_kaggle_v009_rank"] = "951/2418"
    results["note"] = "independent local holdout of the reconstructed v009-dev-refit; not the original Kaggle submission"
    (OUT / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{"metric": "roc_auc", "value": results["roc_auc"],
                   "ci_low": results["auc_ci_low"], "ci_high": results["auc_ci_high"]},
                  {"metric": "average_precision", "value": results["average_precision"]}]
                 ).to_csv(OUT / "metrics.csv", index=False)
    np.savez_compressed(OUT / "bootstrap_auc.npz", auc=aucs, seed=args.seed)
    fpr, tpr, _ = roc_curve(y, s)
    precision, recall, _ = precision_recall_curve(y, s)
    np.savez_compressed(OUT / "curves.npz", fpr=fpr, tpr=tpr,
                        precision=precision, recall=recall)
    # Curves in the project's paper style.
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from plot_style import setup, finish, VERSIONS
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), layout="constrained")
    axes[0].plot(fpr, tpr, color=VERSIONS["v009"], label=f"AUC={results['roc_auc']:.5f}")
    axes[0].plot([0, 1], [0, 1], color="#888888", lw=1, ls="--")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="假阳性率", ylabel="真阳性率",
                title="ROC 曲线")
    axes[0].legend(loc="lower right", frameon=False)
    axes[1].plot(recall, precision, color=VERSIONS["v009"],
                 label=f"AP={results['average_precision']:.5f}")
    axes[1].axhline(results["positive_rate"], color="#888888", lw=1, ls="--")
    axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="召回率", ylabel="精确率",
                title="精确率-召回率曲线")
    axes[1].legend(loc="upper right", frameon=False)
    finish(fig, FIG / "09_final_holdout_roc_pr")
    print(json.dumps(results, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
