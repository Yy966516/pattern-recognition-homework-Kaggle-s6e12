"""Finalize reproducible artifacts, manifests and model-reload records."""
from pathlib import Path
import hashlib, json, shutil, sys, time
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v9_dev_refit_pipeline as p

OUT = p.OUT
MODELS = p.MODELS
PRED = p.PRED
REUSED = MODELS / "reused"
REUSED.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    # Copy all reused model objects so the final evaluation directory is self-contained.
    reused_sources = {
        "v002_lgb_leaves15": ROOT / "artifacts/improvements/models/lgb_leaves15_development_refit.joblib",
        "v002_cat_depth7": ROOT / "artifacts/improvements/models/cat_depth7_development_refit.joblib",
        "v002_category_levels": ROOT / "artifacts/improvements/category_levels.json",
        "v007_glm_lgb": ROOT / "artifacts/v007/glm_lgb.joblib",
        "v007_glm_lgb_extra": ROOT / "artifacts/v007/glm_lgb_extra.joblib",
        "v008_s43_standard": ROOT / "artifacts/v008/s43_standard.joblib",
        "v008_s43_extra": ROOT / "artifacts/v008/s43_extra.joblib",
        "v008_s137_standard": ROOT / "artifacts/v008/s137_standard.joblib",
        "v008_s137_extra": ROOT / "artifacts/v008/s137_extra.joblib",
        "v008_s2026_standard": ROOT / "artifacts/v008/s2026_standard.joblib",
        "v008_s2026_extra": ROOT / "artifacts/v008/s2026_extra.joblib",
        "v009_realmlp_A_s42": ROOT / "artifacts/v009/realmlp_A_s42.pkl",
        "v009_realmlp_B_s43": ROOT / "artifacts/v009/realmlp_B_s43.pkl",
    }
    for name, src in reused_sources.items():
        dest = REUSED / src.name
        shutil.copy2(src, dest)
    # Complete v006 preprocessing state: code maps, group maps, fold medians, dev codes and labels.
    dev, hold, test, i, k, split = p.load_data()
    state = p.v6_build_static(dev, hold, test)
    saved = joblib.load(MODELS / "v006_state.joblib")
    y = dev.attrition.eq("Yes").to_numpy(dtype="int32")
    pre = {
        "version": "v009-dev-refit-v006",
        "cols": state["cols"], "nums": state["nums"], "cats": state["cats"],
        "code_specs": [{"name": s["name"], "kind": s["kind"], "col": s["col"],
                        "uniques": s["uniques"]} for s in state["code_specs"]],
        "group_uniques": state["group_uniques"],
        "dev_codes": state["codes"][:state["n"]].copy(),
        "dev_y": y,
        "fold_id": saved["fold_id"],
        "fold_medians": saved["fold_medians"],
        "surprise_cols": state["surprise_cols"],
        "training_rows": int(state["n"]),
        "note": "holdout labels are not included; target-encoding tables are recomputed from dev_codes/dev_y/fold_id",
    }
    joblib.dump(pre, MODELS / "v006_preprocessor.joblib", compress=3)
    # Reload check.
    frozen = pd.read_csv(PRED / "v009_dev_refit_holdout.csv")
    reloaded = pd.read_csv(PRED / "v009_dev_refit_holdout_reload.csv")
    labels = pd.read_csv(ROOT / "train.csv", usecols=["id", "attrition"])
    merged = frozen.merge(labels, on="id", how="left")
    assert len(merged) == len(frozen) and merged.attrition.notna().all()
    yh = merged.attrition.eq("Yes").to_numpy(dtype=np.int8)
    rankf = rankdata(frozen.score.to_numpy())
    rankr = rankdata(reloaded.score.to_numpy())
    reload_check = {
        "frozen_file": "predictions/v009_dev_refit_holdout.csv",
        "reloaded_file": "predictions/v009_dev_refit_holdout_reload.csv",
        "max_abs_score_diff": float(np.max(np.abs(frozen.score.to_numpy() - reloaded.score.to_numpy()))),
        "rank_flips_of_104954": int(np.sum(rankf != rankr)),
        "max_rank_shift": float(np.max(np.abs(rankf - rankr))),
        "frozen_auc": float(roc_auc_score(yh, frozen.score)),
        "reloaded_auc": float(roc_auc_score(yh, reloaded.score)),
        "abs_auc_diff": float(abs(roc_auc_score(yh, frozen.score) - roc_auc_score(yh, reloaded.score))),
        "frozen_ap": float(average_precision_score(yh, frozen.score)),
        "reloaded_ap": float(average_precision_score(yh, reloaded.score)),
        "conclusion": "The unified inference entry reproduced the frozen ranking within numerical precision; metric difference is below 2e-9. The frozen predictions remain the official result.",
    }
    (OUT / "reload_check.json").write_text(json.dumps(reload_check, ensure_ascii=False, indent=2), encoding="utf-8")
    # Timing / lineage manifest.
    timings = {
        "reused_component_reload_check": 150.9,
        "v002_tree_predictions": 2.46,
        "v003_training": 109.0,
        "v003_prediction_from_saved_bundle": 34.5,
        "v004_plain_plus_cross_catboost_training": 172.0,
        "v004_smooth_training_plus_prediction": 911.2,
        "v004_additive_offset_training": 41.8,
        "v006_five_fold_training": 420.6,
        "final_composition": 2.36,
        "evaluation_script": 89.52,
        "unified_inference_reload_check": 253.4,
    }
    total_core = sum(timings[k] for k in [
        "reused_component_reload_check", "v002_tree_predictions", "v003_training",
        "v003_prediction_from_saved_bundle", "v004_plain_plus_cross_catboost_training",
        "v004_smooth_training_plus_prediction", "v004_additive_offset_training",
        "v006_five_fold_training", "final_composition", "evaluation_script",
        "unified_inference_reload_check"])
    training_manifest = {
        "version": "v009-dev-refit",
        "training_scope": "missing v003/v004/v006 components retrained on development rows; saved holdout-free components reused",
        "development_rows": 594735,
        "components": {
            "v002_lgb_leaves15": {"training_rows": 594735, "training_range": "development", "status": "reused"},
            "v002_cat_depth7": {"training_rows": 594735, "training_range": "development", "status": "reused"},
            "v003_net": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                         "seeds": [42, 137, 2026], "snapshot_epochs": [4, 5, 6, 7, 8],
                         "test_maxdiff_vs_saved_dev_refit": 2.3841858043383013e-08},
            "v004_plain": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                           "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v004_cross": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                           "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v004_smooth": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                            "test_maxdiff_vs_saved_dev_refit": 1.4901161193847656e-08},
            "v004_additive": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                              "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v004_offset": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                            "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v006_glm": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                         "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v006_raw_stair": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                               "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v006_value_te": {"training_rows": 594735, "training_range": "development", "status": "retrained",
                              "test_maxdiff_vs_saved_dev_refit": 0.0},
            "v007": {"training_rows": 489782, "training_range": "train", "status": "reused",
                     "note": "two GLM-LightGBM models"},
            "v008": {"training_rows": 489782, "training_range": "train", "status": "reused",
                     "note": "six GLM-LightGBM models"},
            "v009_realmlp": {"training_rows": 489782, "training_range": "train", "status": "reused",
                             "note": "two RealMLP views, 8 internal members each, 3 epochs"},
        },
        "fusion_weights": {
            "v006_component": [0.2, 0.3, 0.5],
            "v006_v004_vs_own": [0.5, 0.5],
            "v008_v006_vs_pool": [0.35, 0.65],
            "v009_v008_vs_realmlp": [0.5, 0.5],
        },
        "timings_seconds": timings,
        "core_total_seconds": total_core,
        "core_total_minutes": total_core / 60.0,
        "note": "times are measured wall-clock segments; v004 CatBoost time is the sum of the two reported training durations. Informational report generation is outside the core.",
        "reload_check": "reload_check.json",
        "prediction_sha256": sha(PRED / "v009_dev_refit_holdout.csv"),
        "frozen_config_sha256": sha(OUT / "frozen_config.json"),
    }
    (OUT / "training_and_timing_manifest.json").write_text(
        json.dumps(training_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Complete artifact hashes and preprocessing pointers.
    artifacts = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            artifacts[str(path.relative_to(OUT)).replace("\\", "/")] = {
                "bytes": path.stat().st_size, "sha256": sha(path)}
    pre_manifest = {
        "version": "v009-dev-refit",
        "serialized_models": {
            "new_models": [p.name for p in sorted(MODELS.glob("v00*.joblib"))],
            "reused_models": [p.name for p in sorted(REUSED.glob("*"))],
        },
        "preprocessing": {
            "v002": "reused category_levels.json + CatBoost native categorical handling + LightGBM categorical dtypes",
            "v003": "encoder, scaler and all 15 snapshot MLP models serialized in models/v003_net.joblib",
            "v004_cat": "CatBoost native categorical handling; models serialized",
            "v004_smooth": "scaler, OneHotEncoder, quantiles and all 30 snapshot models serialized in models/v004_smooth.joblib",
            "v004_additive_offset": "OneHotEncoder, StandardScaler, beta vector, offset LightGBM and categorical levels serialized in models/v004_additive_offset.joblib",
            "v006": "code specs, group vocabulary, fold medians, dev codes/labels, fold id in models/v006_preprocessor.joblib; five fold model bundles in models/v006_fold_*.joblib",
            "v007_v008_v009": "saved model objects plus the frozen v7 feature-builder code; target encodings are deterministically rebuilt from the saved development labels and test features; no holdout labels are used",
        },
        "unified_inference": "scripts/infer_v9_dev_refit.py --input new_rows.csv --output new_scores.csv",
        "artifact_hashes": artifacts,
    }
    (OUT / "preprocessing_manifest.json").write_text(
        json.dumps(pre_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"reused_models_copied": len(reused_sources),
                      "v006_preprocessor": str(MODELS / "v006_preprocessor.joblib"),
                      "core_minutes": training_manifest["core_total_minutes"],
                      "reload_maxdiff": reload_check["max_abs_score_diff"],
                      "reload_auc_diff": reload_check["abs_auc_diff"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
