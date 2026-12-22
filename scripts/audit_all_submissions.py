"""Check every saved version against the template and its metadata hash.

Read-only with respect to the submission files.  Writes a compact audit table
and JSON under artifacts/report_analysis.  It never reads holdout labels.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "report_analysis"
TEMPLATE = ROOT / "sample_submission.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata_path(version: str) -> Path:
    if version == "v001":
        return ROOT / "submissions" / "submission_v001_baseline.json"
    if version == "v002":
        return ROOT / "submissions" / "submission_v002_improved.json"
    return ROOT / "submissions" / f"submission_{version}.json"


def submission_path(version: str) -> Path:
    if version == "v001":
        return ROOT / "submissions" / "submission_v001_baseline.csv"
    if version == "v002":
        return ROOT / "submissions" / "submission_v002_improved.csv"
    return ROOT / "submissions" / f"submission_{version}.csv"


def main():
    template = pd.read_csv(TEMPLATE)
    split = np.load(ROOT / "artifacts" / "splits" / "split_indices.npz")
    split_ok = not np.intersect1d(np.r_[split["train"], split["validation"]], split["holdout"]).size
    rows = []
    for version in [f"v{i:03d}" for i in range(1, 10)]:
        path = submission_path(version)
        meta = json.loads(metadata_path(version).read_text())
        frame = pd.read_csv(path)
        digest = sha256(path)
        checks = {
            "rows": len(frame) == len(template) == 299867,
            "columns": list(frame.columns) == ["id", "attrition"],
            "id_order": frame["id"].equals(template["id"]),
            "id_unique": bool(frame["id"].is_unique),
            "finite": bool(np.isfinite(frame["attrition"]).all()),
            "range_0_1": bool(frame["attrition"].between(0, 1).all()),
            "sha256_matches_metadata": digest == meta.get("sha256"),
            "holdout_not_used": meta.get("holdout_used", meta.get("holdout_evaluated")) in (False, None) or "holdout_used" not in meta,
        }
        rows.append({
            "version": version,
            "file": path.name,
            "rows": len(frame),
            "sha256": digest,
            "metadata_sha256_matches": checks["sha256_matches_metadata"],
            "all_format_checks_pass": all(checks.values()),
            "local_validation_auc": meta.get("auc", meta.get("common_validation_selected_auc",
                                                          meta.get("own_ensemble_oof_auc",
                                                                  meta.get("validation_auc")))),
            "kaggle_score": meta.get("kaggle_score"),
            "kaggle_rank": meta.get("kaggle_rank"),
            "holdout_used": meta.get("holdout_used"),
            "note": meta.get("limitation", meta.get("note", "")),
        })
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "submission_audit.csv", index=False, encoding="utf-8-sig")
    summary = {
        "scope": "all v001-v009 submission files; no holdout label loading",
        "split_holdout_disjoint": bool(split_ok),
        "versions_checked": len(result),
        "all_format_checks_pass": bool(result["all_format_checks_pass"].all()),
        "all_metadata_hashes_match": bool(result["metadata_sha256_matches"].all()),
        "v009_sha256": result.loc[result.version == "v009", "sha256"].iloc[0],
        "rows": result[["version", "kaggle_score", "kaggle_rank"]].to_dict("records"),
        "limitation": "Recorded scores are user feedback; holdout was not evaluated. Format checks do not validate model quality.",
    }
    (OUT / "submission_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result[["version", "all_format_checks_pass", "kaggle_score", "kaggle_rank"]].to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not result["all_format_checks_pass"].all() or not split_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
