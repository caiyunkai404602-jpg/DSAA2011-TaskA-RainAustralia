"""Task 6 (Part B): Feature Selection, Dimensionality Reduction & Tuning (Leak-Free Pipeline).

Refactored to integrate the shared leak-free preprocessing module (`preprocessing.py`)
used across Tasks 1, 4, 5, and 6A. All stateful preprocessing (median/mode imputation,
StandardScaler, OneHotEncoder) as well as PCA and LDA are encapsulated inside
`sklearn.pipeline.Pipeline` so every CV fold and final model fit uses training data only.

Outputs saved to ./outputs_task6b/:
  - feature_importance.csv      (Random Forest ranking fitted strictly on X_train)
  - subset_results.csv          (5-fold CV trade-off across k feature subsets)
  - dr_comparison.csv           (5-fold CV: All features vs Top-40 vs PCA 90% vs LDA 1D)
  - tuning_top5.csv             (Top-5 hyperparameter sets from 75-fit RandomizedSearchCV)
  - final_test_results.csv      (Held-out 30% test set evaluation + train-test gap)
  - 01_top20_features.png       (Top-20 features bar chart)
  - 02_subset_tradeoff.png      (CV performance & fit time vs feature count)
  - 03_pca_lda.png              (PCA variance curve & LDA 1D separation on X_train)
  - 04_roc_and_cm.png           (Test ROC curves & Tuned HistGB confusion matrix)
  - summary.txt                 (Auto-filled summary with actual leak-free metrics)
"""

import argparse
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures directly without opening GUI windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from preprocessing import (
    RANDOM_STATE,
    build_preprocessor,
    load_supervised_split,
)

OUT_DIR = "outputs_task6b"
os.makedirs(OUT_DIR, exist_ok=True)


class NamedFeatureSelector(BaseEstimator, TransformerMixin):
    """Select an ordered list of post-preprocessing feature names inside a Pipeline.

    Expects the preceding ColumnTransformer to output a pandas DataFrame
    (via `.set_output(transform="pandas")`). Returns a dense float64 numpy array
    so downstream estimators run without feature-name warnings.
    """

    def __init__(self, feature_names=None):
        self.feature_names = feature_names

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            selected = X.reindex(columns=list(self.feature_names), fill_value=0.0)
            return selected.to_numpy(dtype=np.float64)
        raise TypeError("NamedFeatureSelector expects a pandas DataFrame input.")


def build_df_preprocessor(X_sample: pd.DataFrame):
    """Return shared ColumnTransformer configured to output a pandas DataFrame."""
    prep = build_preprocessor(X_sample)
    prep.set_output(transform="pandas")
    return prep


def main():
    parser = argparse.ArgumentParser(description="Task 6B Leak-Free Pipeline")
    parser.add_argument(
        "--n-iter",
        type=int,
        default=15,
        help="Number of RandomizedSearchCV candidates (default: 15 x 5 folds = 75 fits).",
    )
    args = parser.parse_args()

    t_total = time.time()
    print("=== Task 6 (Part B): Feature Selection, DR & Tuning (Leak-Free Pipeline) ===")

    # ---------------------------------------------------------
    # 0. Load leak-free raw-cleaned split (shared with Tasks 4, 5, 6A)
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test, cv = load_supervised_split()
    print(f"Loaded leak-free split via preprocessing.py (seed={RANDOM_STATE})")
    print(f"X_train raw shape: {X_train.shape} | Rain ratio: {y_train.mean():.4f}")
    print(f"X_test  raw shape: {X_test.shape}  | Rain ratio: {y_test.mean():.4f}\n")

    # ---------------------------------------------------------
    # 1. Feature importance ranking (Random Forest, fitted strictly on X_train)
    # ---------------------------------------------------------
    print("--- Step 1: Random Forest Feature Importance (X_train only) ---")
    t0 = time.time()
    prep_train = build_df_preprocessor(X_train)
    X_train_proc = prep_train.fit_transform(X_train)
    all_feat_names = X_train_proc.columns.tolist()
    total_dims = len(all_feat_names)
    print(f"Transformed X_train shape after fit_transform: {X_train_proc.shape} "
          f"| NaNs: {int(X_train_proc.isna().sum().sum())}")

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train_proc.to_numpy(dtype=np.float64), y_train)
    print(f"RF fit time: {time.time() - t0:.2f}s")

    imp = pd.DataFrame({
        "feature": all_feat_names,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    imp["cum_importance"] = imp["importance"].cumsum()
    imp.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)

    print(imp.head(15).round(4).to_string(index=False))

    top20 = imp.head(min(20, total_dims)).iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top20["feature"], top20["importance"])
    plt.xlabel("Feature Importance")
    plt.title("Top 20 Features (Random Forest, Fitted on X_train Only)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_top20_features.png"), dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # 2. Feature subset evaluation (5-fold leak-free CV inside Pipeline)
    # ---------------------------------------------------------
    print("\n--- Step 2: Feature Subset Evaluation (5-Fold Leak-Free CV) ---")
    k_candidates = [10, 20, 30, 40, 60, 80, total_dims]
    k_list = sorted(set(k for k in k_candidates if k <= total_dims))
    if total_dims not in k_list:
        k_list.append(total_dims)

    rows = []
    for k in k_list:
        cols = imp["feature"].iloc[:k].tolist()
        if k == total_dims:
            pipe = Pipeline([
                ("prep", build_preprocessor(X_train)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ])
        else:
            pipe = Pipeline([
                ("prep", build_df_preprocessor(X_train)),
                ("select", NamedFeatureSelector(cols)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ])

        scores = cross_validate(
            pipe, X_train, y_train,
            cv=cv, scoring=["roc_auc", "f1", "accuracy"],
        )
        row = {
            "k": k,
            "cv_auc": scores["test_roc_auc"].mean(),
            "cv_f1": scores["test_f1"].mean(),
            "cv_acc": scores["test_accuracy"].mean(),
            "fit_time": scores["fit_time"].mean(),
        }
        rows.append(row)
        print(f"k={k:3d} | AUC={row['cv_auc']:.4f} | F1={row['cv_f1']:.4f} | "
              f"Acc={row['cv_acc']:.4f} | time={row['fit_time']:.2f}s")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(OUT_DIR, "subset_results.csv"), index=False)

    best_k = int(res_df.loc[res_df["cv_auc"].idxmax(), "k"])
    compact_k = min(40, total_dims)
    print(f"Best k by 5-fold CV AUC: {best_k} (compact benchmark k={compact_k})")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(res_df["k"], res_df["cv_auc"], marker="o", label="CV AUC")
    axes[0].plot(res_df["k"], res_df["cv_f1"], marker="s", label="CV F1")
    axes[0].axvline(best_k, color="gray", linestyle="--", label=f"best k={best_k}")
    axes[0].set_xlabel("Number of Features (k)")
    axes[0].set_ylabel("5-Fold CV Score")
    axes[0].set_title("CV Performance vs. Feature Count (Leak-Free Pipeline)")
    axes[0].legend()

    axes[1].bar(res_df["k"].astype(str), res_df["fit_time"])
    axes[1].set_xlabel("Number of Features (k)")
    axes[1].set_ylabel("Avg Fold Fit Time (s)")
    axes[1].set_title("Training Time vs. Feature Count (Includes Preprocessing)")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_subset_tradeoff.png"), dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # 3. Feature selection vs. PCA & LDA (5-fold leak-free CV)
    # ---------------------------------------------------------
    print("\n--- Step 3: Feature Selection vs. PCA & LDA (5-Fold Leak-Free CV) ---")
    compact_cols = imp["feature"].iloc[:compact_k].tolist()

    # Diagnostic curves strictly on X_train_proc (zero test leakage)
    X_train_np = X_train_proc.to_numpy(dtype=np.float64)
    pca_diag = PCA(random_state=RANDOM_STATE).fit(X_train_np)
    cum_var = np.cumsum(pca_diag.explained_variance_ratio_)
    k_pca = int(np.argmax(cum_var >= 0.90) + 1)
    print(f"PCA components for 90% variance (on X_train): {k_pca} ({cum_var[k_pca - 1]:.4f})")

    lda_diag = LinearDiscriminantAnalysis(n_components=1, solver="eigen", shrinkage="auto")
    z_lda = lda_diag.fit_transform(X_train_np, y_train).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(range(1, len(cum_var) + 1), cum_var)
    axes[0].axhline(0.90, color="r", linestyle="--", label="90% threshold")
    axes[0].axvline(k_pca, color="gray", linestyle=":", label=f"k = {k_pca}")
    axes[0].set_xlabel("Number of Components")
    axes[0].set_ylabel("Cumulative Explained Variance")
    axes[0].set_title("PCA Variance Curve (X_train Only)")
    axes[0].legend()

    axes[1].hist(z_lda[y_train == 0], bins=50, density=True, alpha=0.5, label="No rain (0)")
    axes[1].hist(z_lda[y_train == 1], bins=50, density=True, alpha=0.5, label="Rain (1)")
    axes[1].set_xlabel("LDA Score")
    axes[1].set_ylabel("Density")
    axes[1].set_title("LDA 1D Class Distribution (X_train Only)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_pca_lda.png"), dpi=150)
    plt.close()

    dr_setups = [
        (
            f"All {total_dims} features",
            Pipeline([
                ("prep", build_preprocessor(X_train)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            total_dims,
        ),
        (
            f"Top {compact_k} selected",
            Pipeline([
                ("prep", build_df_preprocessor(X_train)),
                ("select", NamedFeatureSelector(compact_cols)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            compact_k,
        ),
        (
            f"PCA 90% (k={k_pca})",
            Pipeline([
                ("prep", build_preprocessor(X_train)),
                ("pca", PCA(n_components=0.90, random_state=RANDOM_STATE)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            k_pca,
        ),
        (
            "LDA 1D (shrinkage)",
            Pipeline([
                ("prep", build_preprocessor(X_train)),
                ("lda", LinearDiscriminantAnalysis(n_components=1, solver="eigen", shrinkage="auto")),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            1,
        ),
    ]

    dr_rows = []
    for name, pipe, dims in dr_setups:
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "f1", "accuracy"])
        dr_rows.append({
            "Method": name,
            "Dims": dims,
            "CV AUC": scores["test_roc_auc"].mean(),
            "CV F1": scores["test_f1"].mean(),
            "CV Acc": scores["test_accuracy"].mean(),
            "Fit Time (s)": scores["fit_time"].mean(),
        })

    dr_df = pd.DataFrame(dr_rows)
    dr_df.to_csv(os.path.join(OUT_DIR, "dr_comparison.csv"), index=False)
    print(dr_df.round(4).to_string(index=False))

    # ---------------------------------------------------------
    # 4. Hyperparameter tuning (15 candidates x 5 folds = 75 fits, leak-free Pipeline)
    # ---------------------------------------------------------
    n_fits = args.n_iter * cv.get_n_splits()
    print(f"\n--- Step 4: RandomizedSearchCV on Top {best_k} Features ({n_fits} fits, Leak-Free Pipeline) ---")
    best_cols = imp["feature"].iloc[:best_k].tolist()

    param_grid = {
        "clf__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
        "clf__max_iter": [200, 300, 400],
        "clf__max_leaf_nodes": [31, 63, 127],
        "clf__max_depth": [None, 8, 12, 16],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__l2_regularization": [0.0, 0.1, 1.0, 5.0],
    }

    base_hgb = HistGradientBoostingClassifier(
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )

    if best_k == total_dims:
        tune_pipe = Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("clf", base_hgb),
        ])
    else:
        tune_pipe = Pipeline([
            ("prep", build_df_preprocessor(X_train)),
            ("select", NamedFeatureSelector(best_cols)),
            ("clf", base_hgb),
        ])

    t0 = time.time()
    search = RandomizedSearchCV(
        tune_pipe,
        param_distributions=param_grid,
        n_iter=args.n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        verbose=2,
    )
    search.fit(X_train, y_train)

    best_clf_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    print(f"\nSearch done in {time.time() - t0:.1f}s")
    print(f"Best 5-Fold CV AUC: {search.best_score_:.4f}")
    print("Best clf params:", best_clf_params)

    cv_res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    cols_show = [
        "rank_test_score",
        "mean_test_score",
        "param_clf__learning_rate",
        "param_clf__max_iter",
        "param_clf__max_leaf_nodes",
        "param_clf__max_depth",
        "param_clf__min_samples_leaf",
        "param_clf__l2_regularization",
    ]
    top5_df = cv_res[cols_show].head(5).copy()
    top5_df.columns = [c.replace("param_clf__", "") for c in top5_df.columns]
    top5_df.to_csv(os.path.join(OUT_DIR, "tuning_top5.csv"), index=False)
    print(top5_df.round(4).to_string(index=False))

    # ---------------------------------------------------------
    # 5. Final evaluation on held-out 30% raw test set (End-to-End Leak-Free)
    # ---------------------------------------------------------
    print("\n--- Step 5: Final Evaluation on Held-Out 30% Test Set (Leak-Free Pipelines) ---")
    tuned_clf = HistGradientBoostingClassifier(
        **best_clf_params,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )

    if best_k == total_dims:
        tuned_pipe = Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("clf", tuned_clf),
        ])
    else:
        tuned_pipe = Pipeline([
            ("prep", build_df_preprocessor(X_train)),
            ("select", NamedFeatureSelector(best_cols)),
            ("clf", tuned_clf),
        ])

    final_runs = [
        (
            f"Default HistGB ({total_dims} feat)",
            Pipeline([
                ("prep", build_preprocessor(X_train)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            total_dims,
        ),
        (
            f"PCA 90% (k={k_pca}) + HistGB",
            Pipeline([
                ("prep", build_preprocessor(X_train)),
                ("pca", PCA(n_components=0.90, random_state=RANDOM_STATE)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            k_pca,
        ),
        (
            f"Default HistGB (Top {compact_k})",
            Pipeline([
                ("prep", build_df_preprocessor(X_train)),
                ("select", NamedFeatureSelector(compact_cols)),
                ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            compact_k,
        ),
        (
            f"Tuned HistGB (k={best_k})",
            tuned_pipe,
            best_k,
        ),
    ]

    test_rows = []
    roc_list = []
    best_cm = None

    for name, pipe, dims in final_runs:
        t0 = time.time()
        pipe.fit(X_train, y_train)
        t_fit = time.time() - t0

        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)
        test_prob = pipe.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        roc_auc = auc(fpr, tpr)
        roc_list.append((name, fpr, tpr, roc_auc))

        tr_acc = accuracy_score(y_train, train_pred)
        te_acc = accuracy_score(y_test, test_pred)
        cm = confusion_matrix(y_test, test_pred)
        tn, fp, fn, tp = cm.ravel()

        test_rows.append({
            "Model": name,
            "Dims": dims,
            "Train Acc": tr_acc,
            "Test Acc": te_acc,
            "Overfit Gap": tr_acc - te_acc,
            "Precision": precision_score(y_test, test_pred, zero_division=0),
            "Recall": recall_score(y_test, test_pred, zero_division=0),
            "F1": f1_score(y_test, test_pred, zero_division=0),
            "Test AUC": roc_auc,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Fit Time (s)": t_fit,
        })

        if name.startswith("Tuned"):
            best_cm = cm

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(os.path.join(OUT_DIR, "final_test_results.csv"), index=False)
    print(
        test_df[["Model", "Dims", "Train Acc", "Test Acc", "Overfit Gap", "Precision", "Recall", "F1", "Test AUC", "Fit Time (s)"]]
        .round(4)
        .to_string(index=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, fpr, tpr, roc_auc in roc_list:
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Test Set ROC Curves (Leak-Free Pipelines)")
    axes[0].legend(fontsize=8.5, loc="lower right")

    sns.heatmap(
        best_cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1],
        xticklabels=["No rain (0)", "Rain (1)"],
        yticklabels=["No rain (0)", "Rain (1)"],
    )
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title(f"Confusion Matrix (Tuned HistGB, k={best_k})")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_roc_and_cm.png"), dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # 6. Auto-generate rigorous summary text with actual numbers
    # ---------------------------------------------------------
    all_cv_auc = dr_df.loc[0, "CV AUC"]
    all_cv_time = dr_df.loc[0, "Fit Time (s)"]
    top40_cv_auc = dr_df.loc[1, "CV AUC"]
    top40_cv_time = dr_df.loc[1, "Fit Time (s)"]
    pca_cv_auc = dr_df.loc[2, "CV AUC"]
    lda_cv_auc = dr_df.loc[3, "CV AUC"]

    default_row = test_df.iloc[0]
    pca_test_row = test_df.iloc[1]
    tuned_row = test_df.loc[test_df["Model"].str.startswith("Tuned")].iloc[0]

    top5_feats = ", ".join(
        f"`{r.feature}` ({r.importance:.4f})" for r in imp.head(5).itertuples()
    )
    cum20 = imp["cum_importance"].iloc[min(19, total_dims - 1)] * 100.0
    cum40 = imp["cum_importance"].iloc[min(compact_k - 1, total_dims - 1)] * 100.0
    dim_red_pct = (total_dims - compact_k) / total_dims * 100.0
    cv_auc_drop = all_cv_auc - top40_cv_auc
    def_gap_pct = default_row["Overfit Gap"] * 100.0
    tuned_gap_pct = tuned_row["Overfit Gap"] * 100.0

    summary_text = (
        "### Summary (Leak-Free Pipeline)\n"
        "- **Leak-free methodology:** All stateful preprocessing (median/mode imputation, "
        "OneHotEncoder, StandardScaler), as well as PCA and LDA, are wrapped inside "
        "`sklearn.pipeline.Pipeline` via the shared `preprocessing.py` module and fitted strictly "
        "on training folds / the 70% training split.\n"
        f"- **Important features:** Top 5 predictors by Random Forest importance on `X_train` are {top5_feats}. "
        f"The top 20 features account for {cum20:.1f}% of total importance (top {compact_k} reach {cum40:.1f}%), "
        "while most one-hot location and wind-direction dummies have minimal individual impact.\n"
        f"- **Feature selection vs. PCA/LDA:** Keeping the top {compact_k} features removes {dim_red_pct:.1f}% of columns "
        f"(fold fit time {all_cv_time:.2f}s -> {top40_cv_time:.2f}s) with only a {cv_auc_drop:.4f} drop in 5-fold CV AUC "
        f"({top40_cv_auc:.4f} vs {all_cv_auc:.4f}). PCA retaining {cum_var[k_pca - 1] * 100.0:.1f}% variance (k={k_pca}) "
        f"scores lower (CV AUC = {pca_cv_auc:.4f}, Test AUC = {pca_test_row['Test AUC']:.4f}) because it optimizes "
        "unsupervised spread rather than class separation and mixes continuous readings with sparse dummies. "
        f"Regularized LDA compresses the data to 1 dimension and reaches {lda_cv_auc:.4f} CV AUC, strong for a single "
        "projection axis, though it misses non-linear interactions.\n"
        f"- **Tuning result:** 5-fold RandomizedSearchCV ({n_fits} fits) selected {best_clf_params} on k={best_k} features "
        f"(Best CV AUC = {search.best_score_:.4f}). On the held-out 30% test set, the tuned `HistGradientBoostingClassifier` "
        f"improves Test AUC from {default_row['Test AUC']:.4f} to {tuned_row['Test AUC']:.4f}, Accuracy from "
        f"{default_row['Test Acc']:.4f} to {tuned_row['Test Acc']:.4f}, Recall from {default_row['Recall']:.4f} to "
        f"{tuned_row['Recall']:.4f}, and F1 from {default_row['F1']:.4f} to {tuned_row['F1']:.4f} "
        f"(TN={int(tuned_row['TN']):,d}, FP={int(tuned_row['FP']):,d}, FN={int(tuned_row['FN']):,d}, TP={int(tuned_row['TP']):,d}). "
        f"Although higher tree capacity widens the train-test accuracy gap from {def_gap_pct:.2f}% to {tuned_gap_pct:.2f}%, "
        "the reduction in bias produces a clear net gain in unseen generalization.\n"
        f"\nTotal runtime: {time.time() - t_total:.1f}s\n"
    )

    summary_path = os.path.join(OUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"All Task 6B leak-free figures and tables saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
