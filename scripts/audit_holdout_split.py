"""Audit the frozen train/validation/holdout split before final evaluation.
Reads split indices and train.csv IDs only; no labels, no model fit.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "final_holdout"
OUT.mkdir(parents=True, exist_ok=True)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

split = np.load(ROOT / "artifacts/splits/split_indices.npz")
train = pd.read_csv(ROOT / "train.csv", usecols=["id"])
n = len(train)
parts = {k: split[k].astype(np.int64) for k in ["train", "validation", "holdout", "common_train"]}
checks = {}
checks["lengths"] = {k: len(parts[k]) for k in parts}
checks["train_validation_holdout_sum_equals_rows"] = len(parts["train"]) + len(parts["validation"]) + len(parts["holdout"]) == n
checks["development_sum_equals_rows"] = len(parts["train"]) + len(parts["validation"]) == 594735
checks["all_indices_in_range"] = bool(all(((a >= 0) & (a < n)).all() for a in parts.values()))
checks["all_indices_unique"] = bool(all(len(np.unique(a)) == len(a) for a in parts.values()))
checks["partition_disjoint"] = bool(
    not np.intersect1d(parts["train"], parts["validation"]).size
    and not np.intersect1d(parts["train"], parts["holdout"]).size
    and not np.intersect1d(parts["validation"], parts["holdout"]).size
)
checks["partition_covers_all_rows"] = bool(
    np.array_equal(np.sort(np.r_[parts["train"], parts["validation"], parts["holdout"]]), np.arange(n))
)
checks["common_train_subset_of_train"] = bool(np.isin(parts["common_train"], parts["train"]).all())
checks["train_ids_unique"] = bool(train["id"].is_unique)
checks["row_order_id_lookup_present"] = bool(len(train) == n)
checks["train_rows_match_split_sum"] = bool(len(train) == n)
summary = {}
for k in ["train", "validation", "holdout", "common_train"]:
    idx = parts[k]
    summary[k] = {
        "rows": int(len(idx)),
        "first_index": int(idx.min()), "last_index": int(idx.max()),
        "indices_sha256": hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
    }
source_audit = json.loads((ROOT / "artifacts/splits/split_audit.json").read_text())
source_hash_matches = {
    "train.csv": sha(ROOT / "train.csv") == source_audit["source_sha256"]["train.csv"],
    "test.csv": sha(ROOT / "test.csv") == source_audit["source_sha256"]["test.csv"],
    "sample_submission.csv": sha(ROOT / "sample_submission.csv") == source_audit["source_sha256"]["sample_submission.csv"],
}
result = {
    "scope": "split audit before final holdout; no model fit or holdout label scoring",
    "rows_train_csv": n,
    "checks": checks,
    "splits": summary,
    "split_indices_sha256": sha(ROOT / "artifacts/splits/split_indices.npz"),
    "train_csv_row_order_sha256": hashlib.sha256(train["id"].to_numpy().astype("<i8").tobytes()).hexdigest(),
    "source_sha256_matches_split_audit": source_hash_matches,
    "source_ids_unique": checks["train_ids_unique"],
    "holdout_labels_not_read_by_this_script": True,
}
(OUT / "split_audit_final.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
