"""Shared leak-free preprocessing utilities for DSAA2011 Rain in Australia (Tasks 4, 5, 6A, 6B)."""

import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.30
N_SPLITS = 5

# Columns with >35% missing rate in weatherAUS.csv
HIGH_MISSING_COLS = ["Evaporation", "Sunshine", "Cloud9am", "Cloud3pm"]

NUM_COLS = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm", "Month",
]

BIN_COLS = [
    "RainToday",
    "Evaporation_is_missing",
    "Sunshine_is_missing",
    "Cloud9am_is_missing",
    "Cloud3pm_is_missing",
]

CAT_COLS = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm"]


def stateless_clean(df: pd.DataFrame):
    """Apply row-level stateless cleaning only (zero data leakage).

    Operations:
    1. Drop rows with missing target (RainTomorrow).
    2. Encode RainTomorrow (No->0, Yes->1) and drop RISK_MM if present.
    3. Extract Month from Date and drop Date.
    4. Map RainToday (No->0.0, Yes->1.0) while preserving NaN for pipeline imputation.
    5. Create binary missingness indicator columns for high-missing features (>35%).
    """
    cleaned = df.dropna(subset=["RainTomorrow"]).copy()
    y = cleaned["RainTomorrow"].map({"No": 0, "Yes": 1}).astype(int)

    drop_cols = [c for c in ["RainTomorrow", "RISK_MM"] if c in cleaned.columns]
    X = cleaned.drop(columns=drop_cols).copy()

    if "Date" in X.columns:
        X["Month"] = pd.to_datetime(X["Date"]).dt.month
        X = X.drop(columns=["Date"])

    if "RainToday" in X.columns:
        X["RainToday"] = X["RainToday"].map({"No": 0.0, "Yes": 1.0})

    for col in HIGH_MISSING_COLS:
        if col in X.columns:
            X[f"{col}_is_missing"] = X[col].isna().astype(int)

    ordered_cols = [c for c in NUM_COLS + BIN_COLS + CAT_COLS if c in X.columns]
    extra_cols = [c for c in X.columns if c not in ordered_cols]
    X = X[ordered_cols + extra_cols].reset_index(drop=True)
    y = y.reset_index(drop=True)
    return X, y


def build_preprocessor(X_sample: pd.DataFrame | None = None) -> ColumnTransformer:
    """Build the shared leak-free ColumnTransformer for Tasks 4, 5, 6A, and 6B.

    Fits median imputation + StandardScaler on numerical columns,
    mode imputation on binary columns, and mode imputation + OneHotEncoder(drop='first')
    on categorical columns. Always wrap this inside sklearn.pipeline.Pipeline.
    """
    if X_sample is not None:
        num_cols = [c for c in NUM_COLS if c in X_sample.columns]
        bin_cols = [c for c in BIN_COLS if c in X_sample.columns]
        cat_cols = [c for c in CAT_COLS if c in X_sample.columns]
    else:
        num_cols, bin_cols, cat_cols = NUM_COLS, BIN_COLS, CAT_COLS

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    bin_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("bin", bin_pipe, bin_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        verbose_feature_names_out=False,
    )


def _find_file(filename: str) -> str:
    for path in [os.path.join("data", filename), filename]:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Cannot find {filename}. Put it in ./data/ or the current directory."
    )


def load_supervised_split(x_path: str | None = None, y_path: str | None = None):
    """Load X_raw_cleaned.csv & y_cleaned.csv and return the shared 70/30 split + 5-fold CV."""
    x_file = x_path or _find_file("X_raw_cleaned.csv")
    y_file = y_path or _find_file("y_cleaned.csv")

    X_raw = pd.read_csv(x_file)
    y = pd.read_csv(y_file).iloc[:, 0]

    if len(X_raw) != len(y):
        raise ValueError(f"Row mismatch: X has {len(X_raw)} rows, y has {len(y)} rows.")

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return X_train, X_test, y_train, y_test, cv
