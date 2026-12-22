"""Freeze the v009-dev-refit evaluation configuration before reading holdout labels."""
from pathlib import Path
import hashlib, json, shutil, sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final_holdout/v009_dev_refit"
PRED = OUT / "predictions"
FROZEN_SCRIPTS = OUT / "frozen_scripts"
FROZEN_SCRIPTS.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    pred = PRED / "v009_dev_refit_holdout.csv"
    assert pred.exists()
    code = ROOT / "scripts/v9_dev_refit_pipeline.py"
    shutil.copy2(code, FROZEN_SCRIPTS / code.name)
    shutil.copy2(ROOT / "scripts/v7_experiments.py",
                 FROZEN_SCRIPTS / "v7_experiments.py")
    cfg = {
        "version": "v009-dev-refit",
        "not_original_kaggle_v009": True,
        "original_kaggle_reference": {
            "version": "v009", "public_auc": 0.83807, "public_rank": "951/2418",
            "note": "user-reported; not used for holdout selection",
        },
        "evaluation_scope": "independent final holdout; after label-free prediction freeze",
        "split": {
            "file": "artifacts/splits/split_indices.npz",
            "sha256": sha(ROOT / "artifacts/splits/split_indices.npz"),
            "train_rows": 489782, "validation_rows": 104953, "development_rows": 594735,
            "holdout_rows": 104954, "seed": 42, "stratified": True,
        },
        "source_data_sha256": {
            "train.csv": sha(ROOT / "train.csv"),
            "test.csv": sha(ROOT / "test.csv"),
        },
        "training_scope": {
            "development_rows": 594735,
            "holdout_labels_used_for_training_or_selection": False,
            "note": "v009-dev-refit reuses saved, holdout-free components where available and retrains only missing v003/v004/v006 components. It is not a uniform all-development retrain.",
        },
        "components": {
            "v002_lgb_leaves15": {"status": "reused", "training_rows": 594735,
                                  "training_range": "development",
                                  "source": "artifacts/improvements/models/lgb_leaves15_development_refit.joblib"},
            "v002_cat_depth7": {"status": "reused", "training_rows": 594735,
                                "training_range": "development",
                                "source": "artifacts/improvements/models/cat_depth7_development_refit.joblib"},
            "v003_net": {"status": "retrained", "training_rows": 594735,
                         "training_range": "development",
                         "model": "models/v003_net.joblib",
                         "test_maxdiff_vs_saved_dev_refit": 2.3841858043383013e-08,
                         "seeds": [42, 137, 2026], "snapshot_epochs": [4, 5, 6, 7, 8]},
            "v004_plain": {"status": "retrained", "training_rows": 594735,
                           "training_range": "development", "model": "models/v004_plain.joblib",
                           "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v004_cross": {"status": "retrained", "training_rows": 594735,
                           "training_range": "development", "model": "models/v004_cross.joblib",
                           "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v004_smooth": {"status": "retrained", "training_rows": 594735,
                            "training_range": "development", "model": "models/v004_smooth.joblib",
                            "test_maxdiff_vs_saved_dev_refit": 1.4901161193847656e-08},
            "v004_additive": {"status": "retrained", "training_rows": 594735,
                              "training_range": "development",
                              "model": "models/v004_additive_offset.joblib",
                              "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v004_offset": {"status": "retrained", "training_rows": 594735,
                            "training_range": "development",
                            "model": "models/v004_additive_offset.joblib",
                            "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v006_glm": {"status": "retrained", "training_rows": 594735,
                         "training_range": "development",
                         "note": "five outer folds, five inner target-encoding folds",
                         "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v006_raw_stair": {"status": "retrained", "training_rows": 594735,
                               "training_range": "development",
                               "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v006_value_te": {"status": "retrained", "training_rows": 594735,
                              "training_range": "development",
                              "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v007_glm_lgb": {"status": "reused", "training_rows": 489782,
                             "training_range": "train", "source": "artifacts/v007/glm_lgb.joblib"},
            "v007_glm_lgb_extra": {"status": "reused", "training_rows": 489782,
                                   "training_range": "train", "source": "artifacts/v007/glm_lgb_extra.joblib"},
            "v008_s43_standard": {"status": "reused", "training_rows": 489782,
                                  "training_range": "train"},
            "v008_s43_extra": {"status": "reused", "training_rows": 489782,
                               "training_range": "train"},
            "v008_s137_standard": {"status": "reused", "training_rows": 489782,
                                   "training_range": "train"},
            "v008_s137_extra": {"status": "reused", "training_rows": 489782,
                                "training_range": "train"},
            "v008_s2026_standard": {"status": "reused", "training_rows": 489782,
                                    "training_range": "train"},
            "v008_s2026_extra": {"status": "reused", "training_rows": 489782,
                                 "training_range": "train"},
            "v009_realmlp_A": {"status": "reused", "training_rows": 489782,
                               "training_range": "train", "source": "artifacts/v009/realmlp_A_s42.pkl"},
            "v009_realmlp_B": {"status": "reused", "training_rows": 489782,
                               "training_range": "train", "source": "artifacts/v009/realmlp_B_s43.pkl"},
        },
        "v004_meta": {
            "source": "submissions/submission_v004.json",
            "source_sha256": sha(ROOT / "submissions/submission_v004.json"),
            "feature_order": ["lgb_leaves15", "cat_depth7", "net", "plain", "cross",
                              "smooth", "offset", "additive"],
            "transform": "logit(clip(probability, 1e-6, 1-1e-6))",
            "coefficients": {
                "lgb_leaves15": 0.1713609008866271,
                "cat_depth7": 0.1511449167979268,
                "net": 0.10034975988988062,
                "plain": 0.06965734702608212,
                "cross": 0.13486910046489048,
                "smooth": 0.0747774582295252,
                "offset": 0.3893226048073816,
                "additive": -0.0793372472420079,
            },
            "intercept": 0.019861027867068396,
            "refit": False,
            "note": "frozen; v004 base components are dev-refit and meta coefficients are the final fitted values",
        },
        "fusion": {
            "rank_normal": "ndtri((rankdata(x, method='average') - 0.5) / len(x))",
            "ties": "average ranks",
            "v006_component_order": ["glm", "raw_stair", "value_te"],
            "v006_component_weights": [0.2, 0.3, 0.5],
            "v006_component_score": "0.2*normal(glm) + 0.3*normal(raw_stair) + 0.5*normal(value_te)",
            "v006_blend": "0.5*normal(v004_probability) + 0.5*normal(v006_component_score)",
            "v008_pool": "mean(logit(clip(p,1e-6,1-1e-6))) over 8 GLM-LightGBM probabilities",
            "v008_blend": "0.35*normal(v006_score) + 0.65*normal(v008_pool)",
            "v009_pool": "mean(logit(clip(p,1e-6,1-1e-6))) over RealMLP A and B",
            "v009_blend": "0.5*normal(v008_score) + 0.5*normal(v009_pool)",
            "each_layer_reranked": True,
            "final_score_is_probability": False,
        },
        "target_encoding": {
            "v006": "five inner folds on the outer training portion; outer validation/test/holdout use the outer training mapping",
            "v007_v008_v009": "original v7 inputs target-encoding code; no holdout labels used",
            "feature_vocab": "category vocabularies follow the original transductive v7/v6 construction; no holdout labels",
        },
        "metrics": {
            "primary": "ROC-AUC",
            "secondary": "Average Precision (AP, not trapezoidal PR-AUC)",
            "auc_ci": "stratified bootstrap 2000, fixed seed 20261222, percentile 2.5/97.5",
            "bootstrap_resamples": 2000,
            "bootstrap_seed": 20261222,
            "log_loss_brier_calibration": "not reported: final score is a rank-fusion score, not a probability",
            "threshold_metrics": "not reported: no threshold was frozen; no holdout threshold tuning",
        },
        "prediction": {
            "file": "predictions/v009_dev_refit_holdout.csv",
            "rows": 104954,
            "sha256": sha(pred),
            "labels_in_file": False,
        },
        "code_sha256": {
            "scripts/v9_dev_refit_pipeline.py": sha(code),
            "scripts/v7_experiments.py": sha(ROOT / "scripts/v7_experiments.py"),
            "frozen_scripts/v9_dev_refit_pipeline.py": sha(FROZEN_SCRIPTS / code.name),
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    dest = OUT / "frozen_config.json"
    dest.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frozen_config": str(dest), "sha256": sha(dest),
                      "prediction_sha256": cfg["prediction"]["sha256"]}, indent=2))

if __name__ == "__main__":
    main()
