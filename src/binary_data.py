"""EC5203: binary task (Normal vs Abnormal) - raw data -> cleaned, engineered, split, saved.

Flow
----
data/raw/Data Warehouse Multiclass.csv(.zip)          (never modified)
    -> load_raw()        read CSV or zip
    -> clean()           tidy text, check missing/placeholders, remove exact duplicates,
                         flag (not delete) implausible values
    -> make_binary_target()  target = 1 if label == "Abnormal" else 0
    -> drop excluded columns  (team list in src.preprocessing + "sublabel")
    -> engineer()        row-wise clinical ratios (src.feature_engineering)
    -> split_three_ways()    team-approved grouped 70/15/15 split, seed 42
    -> save to data/processed/binary/

Only row-wise feature engineering happens here (each new value is computed from one
patient's own columns, so nothing is learnt from other rows and nothing leaks between
splits). Anything that learns from data - scaling, encoding, imputation - stays inside
the model pipelines and is fitted on the training split only.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import ClinicalFeatureEngineer
from src.preprocessing import EXCLUDED_COLUMNS
from src.three_way_split import split_three_ways

TARGET = "target"                 # 1 = Abnormal (has diabetes and/or heart disease and/or hypertension)
POSITIVE_NAME, NEGATIVE_NAME = "Abnormal", "Normal"
CLASS_NAMES = [NEGATIVE_NAME, POSITIVE_NAME]   # index 0 / 1
DROP_COLUMNS = [*EXCLUDED_COLUMNS, "sublabel"]  # label becomes the target; sublabel would leak it
ENGINEERED = ["cholesterol_hdl_ratio", "triglycerides_hdl_ratio",
              "non_hdl_cholesterol", "age_bmi_interaction"]
SPLIT_FILES = {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"}


def load_raw(path) -> pd.DataFrame:
    """Read the raw CSV, or the CSV inside the zip (skipping the __MACOSX entry)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist()
                        if n.endswith(".csv") and not n.startswith("__MACOSX"))
            with z.open(name) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


def clean(df: pd.DataFrame, verbose: bool = True):
    """Return (cleaned dataframe, cleaning report dict). The input is not modified."""
    df = df.copy()
    report = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1])}

    # 1. text columns: strip stray spaces so "Male" and "Male " are not two categories
    text_cols = df.select_dtypes(exclude="number").columns
    for c in text_cols:
        df[c] = df[c].astype(str).str.strip()

    # 2. missing values and placeholder zeros
    report["missing_cells"] = int(df.isna().sum().sum())
    must_be_positive = ["age", "bmi", "systolic_bp", "diastolic_bp", "glucose",
                        "HbA1c_level", "cholesterol", "hdl", "heart_rate"]
    report["placeholder_zeros"] = {c: int((df[c] <= 0).sum()) for c in must_be_positive}

    # 3. exact duplicate rows
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["exact_duplicates_removed"] = int(before - len(df))

    # 4. plausibility flags (reported, NOT deleted - see data_quality_report.md)
    report["flag_bmi_over_60"] = int((df["bmi"] > 60).sum())
    report["flag_diastolic_ge_systolic"] = int((df["diastolic_bp"] >= df["systolic_bp"]).sum())
    report["flag_age_under_18"] = int((df["age"] < 18).sum())
    report["clean_rows"] = int(len(df))

    if verbose:
        print("=== CLEANING ===")
        print(f"Raw shape: {report['raw_rows']:,} x {report['raw_columns']}")
        print("Missing cells:", report["missing_cells"])
        print("Zero/negative values in must-be-positive columns:",
              sum(report["placeholder_zeros"].values()))
        print(f"Exact duplicates removed: {report['exact_duplicates_removed']:,}")
        print(f"Flagged (kept): BMI>60 = {report['flag_bmi_over_60']}, "
              f"diastolic>=systolic = {report['flag_diastolic_ge_systolic']:,}, "
              f"age<18 = {report['flag_age_under_18']:,}")
        print(f"Clean rows: {report['clean_rows']:,}")
    return df, report


def make_binary_target(df: pd.DataFrame) -> pd.Series:
    """1 = Abnormal, 0 = Normal. Checked against sublabel so a mismatch fails loudly."""
    y = (df["label"] == POSITIVE_NAME).astype(int).rename(TARGET)
    if not ((y == 0) == (df["sublabel"] == "N")).all():
        raise ValueError("label and sublabel disagree - check the raw file.")
    return y


def engineer(X: pd.DataFrame) -> pd.DataFrame:
    """Add the team's four row-wise clinical features (no fitting involved)."""
    return ClinicalFeatureEngineer().fit(X).transform(X)


def build_processed_dataset(raw_path, out_dir, random_state: int = 42, verbose: bool = True):
    """Run raw -> processed and write everything to out_dir. Returns the six split objects."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(raw_path)
    df, report = clean(raw, verbose=verbose)
    y = make_binary_target(df)

    missing = [c for c in DROP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns missing: {missing}")
    X = df.drop(columns=DROP_COLUMNS)
    X = engineer(X)
    report["excluded_columns"] = DROP_COLUMNS
    report["engineered_features"] = ENGINEERED
    report["predictors"] = X.columns.tolist()

    # identical predictor rows with different targets (label noise) - kept, grouped together by the split
    key = pd.util.hash_pandas_object(X, index=False)
    conflicts = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"].nunique()
    report["predictor_groups_with_conflicting_target"] = int((conflicts > 1).sum())

    X_train, X_val, X_test, y_train, y_val, y_test = split_three_ways(X, y, random_state=random_state)
    report["rows_after_predictor_dedup"] = int(len(X_train) + len(X_val) + len(X_test))

    full = []
    for name, Xs, ys in [("train", X_train, y_train), ("validation", X_val, y_val),
                         ("test", X_test, y_test)]:
        part = Xs.copy()
        part[TARGET] = ys.to_numpy()
        part.to_csv(out_dir / SPLIT_FILES[name], index=False)
        report[f"{name}_rows"] = int(len(part))
        report[f"{name}_abnormal_share"] = round(float(ys.mean()), 4)
        full.append(part.assign(split=name))
    pd.concat(full).sort_index().to_csv(out_dir / "cleaned_engineered.csv", index_label="row_id")

    (out_dir / "processing_report.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print(f"\nSaved to {out_dir}: cleaned_engineered.csv, "
              + ", ".join(SPLIT_FILES.values()) + ", processing_report.json")
    return X_train, X_val, X_test, y_train, y_val, y_test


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
    build_processed_dataset(raw, root / "data" / "processed" / "binary")
