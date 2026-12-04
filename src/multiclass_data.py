"""EC5203: multi-class task (8-class sublabel) - raw data -> cleaned, split, engineered, saved.

Flow
----
data/raw/Data Warehouse Multiclass.csv(.zip)          (never modified)
    -> load_raw() + clean()       same cleaning as the binary task (src.binary_data)
    -> prepare predictors         team exclusion list (src.preprocessing.EXCLUDED_COLUMNS);
                                  target = sublabel (8 classes); label etc. are dropped
    -> split_three_ways()         team-approved grouped 70/15/15, seed 42
    -> engineer()                 the four row-wise clinical ratios, added to each split
    -> save to data/processed/multiclass/

The split is made on the original 24 predictors (before engineering), exactly as in
notebooks 02-04, so the saved train/validation/test files contain the same rows the
team's experiments used.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.binary_data import clean, engineer, load_raw
from src.preprocessing import EXCLUDED_COLUMNS, TARGET as TEAM_TARGET
from src.three_way_split import split_three_ways

TARGET = TEAM_TARGET            # "sublabel"
CLASS_ORDER = ["N", "DI", "HY", "HT", "DI_HY", "DI_HT", "HT_HY", "DI_HT_HY"]
SPLIT_FILES = {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"}


def build_processed_dataset(raw_path, out_dir, random_state: int = 42, verbose: bool = True):
    """Run raw -> processed for the 8-class task. Returns the six split objects (engineered X)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, report = clean(load_raw(raw_path), verbose=verbose)
    missing = [c for c in [TARGET, *EXCLUDED_COLUMNS] if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns missing: {missing}")
    X = df.drop(columns=[TARGET, *EXCLUDED_COLUMNS])
    y = df[TARGET].copy()
    report["target"] = TARGET
    report["excluded_columns"] = EXCLUDED_COLUMNS

    X_train, X_val, X_test, y_train, y_val, y_test = split_three_ways(X, y, random_state=random_state)
    report["rows_after_predictor_dedup"] = int(len(X_train) + len(X_val) + len(X_test))

    full = []
    for name, Xs, ys in [("train", X_train, y_train), ("validation", X_val, y_val),
                         ("test", X_test, y_test)]:
        part = engineer(Xs)
        part[TARGET] = ys.to_numpy()
        part.to_csv(out_dir / SPLIT_FILES[name], index=False)
        report[f"{name}_rows"] = int(len(part))
        report[f"{name}_class_counts"] = {c: int((ys == c).sum()) for c in CLASS_ORDER}
        full.append(part.assign(split=name))
    report["predictors"] = [c for c in full[0].columns if c not in (TARGET, "split")]
    pd.concat(full).sort_index().to_csv(out_dir / "cleaned_engineered.csv", index_label="row_id")

    (out_dir / "processing_report.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print(f"\nSaved to {out_dir}: cleaned_engineered.csv, "
              + ", ".join(SPLIT_FILES.values()) + ", processing_report.json")
    return engineer(X_train), engineer(X_val), engineer(X_test), y_train, y_val, y_test


def load_processed(out_dir):
    """Read the saved splits back: returns X_train, X_val, X_test, y_train, y_val, y_test."""
    out_dir = Path(out_dir)
    parts = []
    for name in ("train", "validation", "test"):
        path = out_dir / SPLIT_FILES[name]
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing - run build_processed_dataset() first.")
        d = pd.read_csv(path)
        parts += [d.drop(columns=TARGET), d[TARGET]]
    X_train, y_train, X_val, y_val, X_test, y_test = parts
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw" / "Data Warehouse Multiclass.csv"
    if not raw.is_file():
        raw = raw.with_name(raw.name + ".zip")
    build_processed_dataset(raw, root / "data" / "processed" / "multiclass")
