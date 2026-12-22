"""Create and audit deterministic splits. Does not train or evaluate a model."""
from pathlib import Path
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    config_path = ROOT / "configs/experiment.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    dc = cfg["data"]
    train_path = ROOT / dc["train"]
    test_path = ROOT / dc["test"]
    sample_path = ROOT / dc["submission_template"]
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)
    target, id_col = dc["target_column"], dc["id_column"]
    require(set(train[target].unique()) == set(dc["target_mapping"]), "Unexpected target values")
    y = train[target].map(dc["target_mapping"]).to_numpy(dtype=np.int8)
    features = [c for c in train.columns if c not in (target, id_col)]
    require([c for c in test.columns if c != id_col] == features, "Feature schema mismatch")
    require(list(sample.columns) == [id_col, target], "Submission schema mismatch")
    require(test[id_col].equals(sample[id_col]), "Submission IDs or order mismatch")
    require(train[id_col].is_unique and test[id_col].is_unique, "Duplicate IDs")
    require(not train[id_col].isin(test[id_col]).any(), "Overlapping train/test IDs")
    require(not train.isna().any().any() and not test.isna().any().any(), "Missing values; revisit preprocessing")

    seed = cfg["seed"]
    sc = cfg["split"]
    require(np.isclose(sc["train_fraction"] + sc["validation_fraction"] + sc["holdout_fraction"], 1), "Invalid split fractions")
    positions = np.arange(len(train), dtype=np.int64)
    training, remainder = train_test_split(
        positions, train_size=sc["train_fraction"], random_state=seed, stratify=y
    )
    validation, holdout = train_test_split(
        remainder,
        test_size=sc["holdout_fraction"] / (sc["validation_fraction"] + sc["holdout_fraction"]),
        random_state=seed, stratify=y[remainder]
    )
    common, _ = train_test_split(
        training, train_size=cfg["comparison"]["common_training_subset_size"],
        random_state=seed, stratify=y[training]
    )
    splits = {"train": np.sort(training), "validation": np.sort(validation),
              "holdout": np.sort(holdout), "common_train": np.sort(common)}
    combined = np.concatenate([splits[k] for k in ("train", "validation", "holdout")])
    require(np.array_equal(np.sort(combined), positions), "Splits must partition the source rows")
    require(np.isin(splits["common_train"], splits["train"]).all(), "Common subset leaked outside training")
    for name, idx in splits.items():
        require(abs(float(y[idx].mean()) - float(y.mean())) < 0.001, f"Class ratio shifted: {name}")

    output = ROOT / sc["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with np.load(output) as old:
            require(set(old.files) == set(splits), "Existing split names differ; refusing overwrite")
            for name, idx in splits.items():
                require(np.array_equal(old[name], idx), "Existing splits differ; refusing overwrite")
    else:
        np.savez_compressed(output, **splits)

    audit = {
        "status": "passed",
        "seed": seed,
        "index_semantics": "zero-based positional row indices in train.csv, excluding the header; use iloc, not id",
        "train_shape": list(train.shape), "test_shape": list(test.shape),
        "submission_shape": list(sample.shape), "features": features,
        "excluded_features": [id_col], "positive_label": "Yes",
        "source_sha256": {p.name: sha256(p) for p in (train_path, test_path, sample_path)},
        "config_sha256": sha256(config_path),
        "splits": {name: {"rows": len(idx), "positive": int(y[idx].sum()),
                           "negative": int(len(idx) - y[idx].sum()),
                           "positive_rate": float(y[idx].mean()),
                           "indices_sha256": hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()}
                   for name, idx in splits.items()},
        "checks": ["schemas_match", "IDs_unique_and_disjoint", "submission_ID_order_matches",
                   "no_missing_cells", "partition_complete_and_disjoint", "common_subset_train_only",
                   "stratification_preserved", "existing_indices_reproduced_if_present"],
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
    }
    (output.parent / "split_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": audit["status"], "splits": audit["splits"]}, indent=2))


if __name__ == "__main__":
    main()
