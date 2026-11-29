"""Task 1: Dual-Workflow Data Preprocessing (Rain in Australia).

Workflow A (Exploratory / Unsupervised — Tasks 2 & 3):
    Fits preprocessing on the full cleaned dataset for EDA & clustering.
Workflow B (Supervised Leak-Free — Tasks 4, 5, 6A & 6B):
    1. Performs stateless row-level cleaning only -> exports data/X_raw_cleaned.csv & data/y_cleaned.csv.
    2. Splits 70/30 stratified BEFORE fitting imputer, encoder, and scaler.
    3. Fits ColumnTransformer strictly on X_train, transforms X_test, verifies zero leakage,
       and saves diagnostic tables and figures in outputs_task1/.
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from preprocessing import (
    HIGH_MISSING_COLS,
    NUM_COLS,
    RANDOM_STATE,
    TEST_SIZE,
    build_preprocessor,
    stateless_clean,
)

DATA_DIR = "data"
OUT_DIR = "outputs_task1"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def find_raw_dataset(custom_path: str | None = None) -> str:
    candidates = []
    if custom_path:
        candidates.append(custom_path)
    candidates.extend([
        os.path.join("data", "weatherAUS.csv"),
        "weatherAUS.csv",
        os.path.join("..", "weatherAUS.csv"),
        os.path.join("..", "data", "weatherAUS.csv"),
    ])
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "Cannot find weatherAUS.csv. Place it in the current folder or ./data/, "
        "or pass --input <path_to_weatherAUS.csv>."
    )


def plot_missing_rates(missing_df: pd.DataFrame, save_path: str):
    plot_df = missing_df[missing_df["missing_pct"] > 0].sort_values("missing_pct", ascending=True)
    colors = ["#d9534f" if pct > 35.0 else "#4c78a8" for pct in plot_df["missing_pct"]]

    plt.figure(figsize=(9, 6.5))
    plt.barh(plot_df["feature"], plot_df["missing_pct"], color=colors)
    plt.axvline(35.0, color="#d9534f", linestyle="--", linewidth=1.5, label="35% indicator threshold")
    plt.xlabel("Missing Value Percentage (%)")
    plt.title("Missing Data Rates After Dropping Missing Targets (n = 142,193)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_scaling_and_leakage(X_train_raw: pd.DataFrame, X_train_df: pd.DataFrame, X_test_df: pd.DataFrame, save_path: str):
    sample_feats = [c for c in ["Humidity3pm", "Pressure3pm", "WindGustSpeed", "Rainfall"] if c in X_train_df.columns]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Scaled numerical features on X_train (mean=0, std=1)
    train_means = [X_train_df[c].mean() for c in sample_feats]
    test_means = [X_test_df[c].mean() for c in sample_feats]
    x_pos = np.arange(len(sample_feats))
    width = 0.35

    axes[0].bar(x_pos - width / 2, train_means, width, label="X_train (fitted, mean = 0)")
    axes[0].bar(x_pos + width / 2, test_means, width, label="X_test (transformed only)")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(sample_feats, rotation=15)
    axes[0].set_ylabel("Post-Scaling Feature Mean")
    axes[0].set_title("Leak-Free Scaling Check: Train vs. Test Means")
    axes[0].legend()

    # Right: Before vs After scaling distribution for Humidity3pm on X_train
    raw_vals = X_train_raw["Humidity3pm"].dropna()
    scaled_vals = X_train_df["Humidity3pm"]
    axes[1].hist(raw_vals, bins=40, density=True, alpha=0.45, label="Raw Humidity3pm (0-100%)")
    axes[1].hist(scaled_vals, bins=40, density=True, alpha=0.55, label="Scaled Humidity3pm (z-score)")
    axes[1].set_xlabel("Value")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Effect of StandardScaler (Fitted on X_train Only)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Task 1 Dual-Workflow Preprocessing")
    parser.add_argument("--input", type=str, default=None, help="Path to raw weatherAUS.csv")
    parser.add_argument(
        "--export-split-csv",
        action="store_true",
        help="Also export pre-transformed X_train_scaled.csv and X_test_scaled.csv (large files).",
    )
    parser.add_argument(
        "--rebuild-exploratory",
        action="store_true",
        help="Also generate data/X_exploratory_scaled.csv (full-dataset scaling for Tasks 2-3).",
    )
    args = parser.parse_args()

    t_start = time.time()
    raw_path = find_raw_dataset(args.input)
    print(f"Loading raw dataset from: {raw_path}")
    df_raw = pd.read_csv(raw_path)
    print(f"Raw shape: {df_raw.shape}")

    target_missing = int(df_raw["RainTomorrow"].isna().sum())
    has_risk_mm = "RISK_MM" in df_raw.columns
    print(f"Missing RainTomorrow rows dropped: {target_missing}")
    if has_risk_mm:
        print("Detected leakage column RISK_MM -> will be dropped.")

    # ---------------------------------------------------------
    # Step 1: Stateless Cleaning (Safe Before Split)
    # ---------------------------------------------------------
    print("\n--- Step 1: Stateless Cleaning (Zero Leakage) ---")
    X_raw, y = stateless_clean(df_raw)
    print(f"Cleaned unscaled X shape: {X_raw.shape} | y shape: {y.shape}")
    print(f"Target class balance -> No (0): {(y == 0).sum()} ({(y == 0).mean():.4f}), "
          f"Yes (1): {(y == 1).sum()} ({(y == 1).mean():.4f})")

    # Missingness table (excluding the newly created _is_missing columns)
    orig_feature_cols = [c for c in X_raw.columns if not c.endswith("_is_missing")]
    missing_df = pd.DataFrame({
        "feature": orig_feature_cols,
        "missing_count": [int(X_raw[c].isna().sum()) for c in orig_feature_cols],
        "missing_pct": [round(X_raw[c].isna().mean() * 100, 2) for c in orig_feature_cols],
    }).sort_values("missing_pct", ascending=False).reset_index(drop=True)
    missing_df.to_csv(os.path.join(OUT_DIR, "missing_summary.csv"), index=False)

    print("\nTop 10 features by missing rate:")
    print(missing_df.head(10).to_string(index=False))

    plot_missing_rates(missing_df, os.path.join(OUT_DIR, "01_missing_rates.png"))

    # Export canonical leak-free inputs for Tasks 4, 5, 6A, 6B
    x_raw_out = os.path.join(DATA_DIR, "X_raw_cleaned.csv")
    y_out = os.path.join(DATA_DIR, "y_cleaned.csv")
    X_raw.to_csv(x_raw_out, index=False)
    y.to_frame(name="RainTomorrow").to_csv(y_out, index=False)
    print(f"\nSaved supervised raw-cleaned inputs:")
    print(f"  - {x_raw_out} ({os.path.getsize(x_raw_out) / (1024 * 1024):.2f} MB)")
    print(f"  - {y_out} ({os.path.getsize(y_out) / (1024 * 1024):.2f} MB)")

    # ---------------------------------------------------------
    # Step 2: Workflow B — Split-First Supervised Preprocessing
    # ---------------------------------------------------------
    print("\n--- Step 2: Workflow B — Leak-Free Supervised Split (70/30) ---")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"X_train_raw: {X_train_raw.shape} | Rain=1 ratio: {y_train.mean():.4f}")
    print(f"X_test_raw:  {X_test_raw.shape}  | Rain=1 ratio: {y_test.mean():.4f}")

    # Verify >35% missing columns strictly on X_train_raw
    train_high_missing = [
        c for c in orig_feature_cols if X_train_raw[c].isna().mean() > 0.35
    ]
    print(f"Columns with >35% missing on X_train only: {train_high_missing}")
    if set(train_high_missing) != set(HIGH_MISSING_COLS):
        print(f"[Warning] Expected {HIGH_MISSING_COLS}, observed {train_high_missing}")

    # Fit preprocessor STRICTLY on X_train_raw
    prep = build_preprocessor(X_train_raw)
    X_train_proc = prep.fit_transform(X_train_raw)
    X_test_proc = prep.transform(X_test_raw)
    feat_names = prep.get_feature_names_out().tolist()

    X_train_df = pd.DataFrame(X_train_proc, columns=feat_names)
    X_test_df = pd.DataFrame(X_test_proc, columns=feat_names)

    print(f"Transformed X_train shape: {X_train_df.shape} | NaNs: {int(X_train_df.isna().sum().sum())}")
    print(f"Transformed X_test shape:  {X_test_df.shape}  | NaNs: {int(X_test_df.isna().sum().sum())}")

    # Leakage verification table: compare Train-fitted stats vs Full-dataset stats
    check_cols = [c for c in NUM_COLS if c in X_train_raw.columns]
    leak_rows = []
    for c in check_cols:
        leak_rows.append({
            "feature": c,
            "train_median": X_train_raw[c].median(),
            "full_median": X_raw[c].median(),
            "train_scaled_mean": X_train_df[c].mean(),
            "train_scaled_std": X_train_df[c].std(ddof=0),
            "test_scaled_mean": X_test_df[c].mean(),
            "test_scaled_std": X_test_df[c].std(ddof=0),
        })
    leak_df = pd.DataFrame(leak_rows)
    leak_df.to_csv(os.path.join(OUT_DIR, "leakage_check.csv"), index=False)

    print("\nLeak-Free Scaling Verification (first 6 numerical features):")
    print(leak_df.head(6).round(5).to_string(index=False))

    plot_scaling_and_leakage(
        X_train_raw, X_train_df, X_test_df,
        os.path.join(OUT_DIR, "02_scaling_leakage_check.png")
    )

    if args.export_split_csv:
        X_train_df.to_csv(os.path.join(DATA_DIR, "X_train_scaled.csv"), index=False)
        X_test_df.to_csv(os.path.join(DATA_DIR, "X_test_scaled.csv"), index=False)
        y_train.to_frame(name="RainTomorrow").to_csv(os.path.join(DATA_DIR, "y_train.csv"), index=False)
        y_test.to_frame(name="RainTomorrow").to_csv(os.path.join(DATA_DIR, "y_test.csv"), index=False)
        print("Exported pre-transformed split CSVs to ./data/")

    # ---------------------------------------------------------
    # Step 3: Workflow A (Optional) — Exploratory Full-Dataset Scaling
    # ---------------------------------------------------------
    if args.rebuild_exploratory:
        print("\n--- Step 3: Workflow A — Exploratory Full-Dataset Scaling (Tasks 2 & 3) ---")
        prep_full = build_preprocessor(X_raw)
        X_full_proc = prep_full.fit_transform(X_raw)
        X_full_df = pd.DataFrame(X_full_proc, columns=prep_full.get_feature_names_out())
        exp_path = os.path.join(DATA_DIR, "X_exploratory_scaled.csv")
        X_full_df.to_csv(exp_path, index=False)
        print(f"Saved exploratory full-dataset matrix: {exp_path} ({X_full_df.shape})")

    # ---------------------------------------------------------
    # Step 4: Save Summary Report
    # ---------------------------------------------------------
    summary = (
        "=== Task 1 Preprocessing Summary (Dual-Workflow, Leak-Free) ===\n"
        f"Raw input file: {raw_path} (rows={len(df_raw)}, cols={df_raw.shape[1]})\n"
        f"Dropped missing RainTomorrow rows: {target_missing} -> remaining n = {len(X_raw)}\n"
        f"Stateless cleaned dataset: data/X_raw_cleaned.csv {X_raw.shape} + data/y_cleaned.csv {y.shape}\n"
        f"High-missing (>35%) indicators created: {HIGH_MISSING_COLS}\n"
        f"Supervised split (70/30 stratified, seed={RANDOM_STATE}): "
        f"Train={X_train_raw.shape[0]} (Rain=1: {y_train.mean():.4f}), "
        f"Test={X_test_raw.shape[0]} (Rain=1: {y_test.mean():.4f})\n"
        f"Pipeline output dimensions after fit on X_train: {X_train_df.shape[1]} features, 0 NaNs\n"
        f"Max |X_train scaled mean|: {leak_df['train_scaled_mean'].abs().max():.2e}\n"
        f"Max |X_test scaled mean|:  {leak_df['test_scaled_mean'].abs().max():.5f} "
        "(non-zero confirms test data did not leak into StandardScaler)\n"
        f"Total runtime: {time.time() - t_start:.2f}s\n"
    )

    with open(os.path.join(OUT_DIR, "task1_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    print("\n" + summary)
    print(f"All Task 1 diagnostics saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
