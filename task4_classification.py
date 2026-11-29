"""Task 4: Prediction — Training and Testing (Complete Leak-Free Pipeline).

Reproduces and fixes all 4 existing model configurations from Task 4 (Parts A & B)
using the shared leak-free preprocessing pipeline (preprocessing.py):
  1. Logistic Regression            (max_iter=1000, random_state=42)
  2. Ridge Linear Classifier        (alpha=1.0, random_state=42)
  3. Decision Tree (depth=3)        (max_depth=3, random_state=42)
  4. Decision Tree (depth=None)     (max_depth=None, random_state=42)

All stateful preprocessing (median/mode imputation, OneHotEncoder, StandardScaler)
is encapsulated inside sklearn.pipeline.Pipeline and fitted STRICTLY on X_train.

Task 5 can directly reuse this exact setup:
    from preprocessing import load_supervised_split
    from task4_classification import get_task4_pipelines, get_score_vector
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocessing import (
    NUM_COLS,
    RANDOM_STATE,
    build_preprocessor,
    load_supervised_split,
)

OUT_DIR = "outputs_task4"
os.makedirs(OUT_DIR, exist_ok=True)

SHALLOW_DEPTH = 3
DEEP_DEPTH = None


def get_task4_estimators() -> dict:
    """Return the exact 4 existing model configurations for Task 4 & Task 5."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Ridge Linear Classifier": RidgeClassifier(
            alpha=1.0, random_state=RANDOM_STATE
        ),
        f"Decision Tree (depth={SHALLOW_DEPTH})": DecisionTreeClassifier(
            max_depth=SHALLOW_DEPTH, random_state=RANDOM_STATE
        ),
        "Decision Tree (depth=None)": DecisionTreeClassifier(
            max_depth=DEEP_DEPTH, random_state=RANDOM_STATE
        ),
    }


def get_task4_pipelines(X_sample: pd.DataFrame | None = None) -> dict:
    """Build leak-free sklearn Pipelines for all 4 Task 4 models.

    Designed for direct reuse in Task 5 (ROC/AUC, 5-fold CV, hyperparameter tuning).
    """
    pipelines = {}
    for name, est in get_task4_estimators().items():
        pipelines[name] = Pipeline([
            ("prep", build_preprocessor(X_sample)),
            ("clf", est),
        ])
    return pipelines


def get_score_vector(fitted_pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Extract continuous positive-class scores for ROC/AUC evaluation.

    Supports both probabilistic models (predict_proba) and RidgeClassifier
    (decision_function).
    """
    if hasattr(fitted_pipeline, "predict_proba"):
        return fitted_pipeline.predict_proba(X)[:, 1]
    if hasattr(fitted_pipeline, "decision_function"):
        return fitted_pipeline.decision_function(X)
    return fitted_pipeline.predict(X)


def evaluate_on_dataset(fitted_pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> tuple[dict, np.ndarray]:
    y_pred = fitted_pipeline.predict(X)
    y_score = get_score_vector(fitted_pipeline, X)
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1-Score": f1_score(y, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, y_score),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    return metrics, cm


def plot_single_model_cms(
    model_name: str,
    cm_dict: dict,
    metrics_dict: dict,
    cmap: str,
    save_path: str,
):
    """Plot 1x3 confusion matrices across Training, Testing, and Entire datasets."""
    set_order = ["Training Set (70%)", "Testing Set (30%)", "Entire Set (100%)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    fig.suptitle(f"{model_name} — Confusion Matrices Across Datasets", fontsize=14, fontweight="bold")

    for idx, set_name in enumerate(set_order):
        cm = cm_dict[set_name]
        m = metrics_dict[set_name]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmap, cbar=False, ax=axes[idx],
            xticklabels=["No Rain (0)", "Rain (1)"],
            yticklabels=["No Rain (0)", "Rain (1)"],
        )
        axes[idx].set_title(f"{set_name}\nAcc: {m['Accuracy']:.4f} | F1: {m['F1-Score']:.4f}")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("Actual Label")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_test_cm_grid(cm_store: dict, metrics_store: dict, model_names: list[str], save_path: str):
    """Plot 2x2 Test-Set confusion matrices for compact report/slide display."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
    axes_flat = axes.ravel()

    for idx, m_name in enumerate(model_names):
        ax = axes_flat[idx]
        cm = cm_store[(m_name, "Testing Set (30%)")]
        m = metrics_store[(m_name, "Testing Set (30%)")]
        cmap = "Blues" if "Tree" not in m_name else "Greens"
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmap, cbar=False, ax=ax,
            xticklabels=["No Rain (0)", "Rain (1)"],
            yticklabels=["No Rain (0)", "Rain (1)"],
        )
        ax.set_title(
            f"{m_name} (Test Set)\nAcc: {m['Accuracy']:.4f} | F1: {m['F1-Score']:.4f} | AUC: {m['ROC-AUC']:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    plt.suptitle("Task 4 Test-Set Confusion Matrices (Leak-Free Pipeline)", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_2d_decision_boundaries(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: str,
) -> tuple[str, str, pd.DataFrame]:
    """Leak-free 2D Decision Boundary comparison (Logistic Regression vs Decision Tree, Depth=4)."""
    cont_cols = [c for c in NUM_COLS if c in X_train.columns and c != "Month"]
    corr_rows = []
    for col in cont_cols:
        r = X_train[col].corr(y_train)
        corr_rows.append({"feature": col, "pearson_r": r, "abs_r": abs(r)})
    corr_df = pd.DataFrame(corr_rows).sort_values("abs_r", ascending=False).reset_index(drop=True)
    corr_df.to_csv(os.path.join(OUT_DIR, "top2_feature_correlations.csv"), index=False)

    # Use Humidity3pm & Sunshine if present (matching original Task 4A); otherwise top-2 by train correlation
    if "Humidity3pm" in X_train.columns and "Sunshine" in X_train.columns:
        feat1, feat2 = "Humidity3pm", "Sunshine"
    else:
        feat1, feat2 = corr_df["feature"].iloc[0], corr_df["feature"].iloc[1]

    print(f"2D Boundary features: {feat1} (train r={X_train[feat1].corr(y_train):.4f}), "
          f"{feat2} (train r={X_train[feat2].corr(y_train):.4f})")
    print("Top-5 continuous feature correlations on X_train:")
    print(corr_df.head(5).round(4).to_string(index=False))

    # Fit imputer + scaler STRICTLY on X_train[[feat1, feat2]]
    prep_2d = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_train_2d = prep_2d.fit_transform(X_train[[feat1, feat2]])
    X_test_2d = prep_2d.transform(X_test[[feat1, feat2]])
    y_train_2d = y_train.to_numpy()
    y_test_2d = y_test.to_numpy()

    # Subsample 2,000 test points for clear scatter visualization (unseen data)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_n = min(2000, len(X_test_2d))
    sample_idx = rng.choice(len(X_test_2d), size=sample_n, replace=False)
    X_plot, y_plot = X_test_2d[sample_idx], y_test_2d[sample_idx]

    x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
    y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 250),
        np.linspace(y_min, y_max, 250),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    boundary_classifiers = [
        ("Logistic Regression (Linear Boundary)", LogisticRegression(random_state=RANDOM_STATE)),
        ("Decision Tree (Axis-Aligned Boundary, Depth=4)", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (title, clf) in zip(axes, boundary_classifiers):
        clf.fit(X_train_2d, y_train_2d)
        acc_2d = accuracy_score(y_test_2d, clf.predict(X_test_2d))
        Z = clf.predict(grid).reshape(xx.shape)

        ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
        scatter = ax.scatter(
            X_plot[:, 0], X_plot[:, 1], c=y_plot, cmap="coolwarm",
            edgecolor="k", s=20, alpha=0.75,
        )
        ax.set_title(f"{title}\n(2D Test Acc: {acc_2d:.4f})", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"{feat1} (Standardized on X_train)")
        ax.set_ylabel(f"{feat2} (Standardized on X_train)")
        ax.legend(handles=scatter.legend_elements()[0], labels=["No Rain (0)", "Rain (1)"], title="Actual Class")
        ax.grid(alpha=0.2)

    plt.suptitle("2D Decision Boundary Comparison on Top Weather Features (Leak-Free)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    return feat1, feat2, corr_df


def plot_comparison_charts(all_results: pd.DataFrame, save_bars_path: str, save_overfit_path: str):
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    set_order = ["Training Set (70%)", "Testing Set (30%)", "Entire Set (100%)"]

    # Chart 1: grouped bars across Train, Test, Entire
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, set_name in zip(axes, set_order):
        sub = all_results[all_results["Dataset"] == set_name].set_index("Model")[metrics]
        sub.plot(kind="bar", ax=ax, width=0.8, edgecolor="k")
        ax.set_title(set_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.set_xticklabels([t.get_text().replace(" (", "\n(") for t in ax.get_xticklabels()], rotation=0, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Score")
    plt.suptitle("Model Comparison: Linear vs Tree Classifiers (Leak-Free Pipeline)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_bars_path, dpi=150)
    plt.close()

    # Chart 2: Train vs Test Accuracy and F1-Score (overfitting check)
    pivot = all_results.pivot(index="Model", columns="Dataset", values=["Accuracy", "F1-Score"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, m in zip(axes, ["Accuracy", "F1-Score"]):
        pivot[m][["Training Set (70%)", "Testing Set (30%)"]].plot(kind="bar", ax=ax, edgecolor="k", width=0.7)
        ax.set_title(f"Train vs Test {m}", fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.set_xticklabels([t.get_text().replace(" (", "\n(") for t in ax.get_xticklabels()], rotation=0, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_overfit_path, dpi=150)
    plt.close()


def main():
    t_total = time.time()
    print("=== Task 4: Prediction — Training and Testing (Leak-Free Pipeline) ===")

    # 1. Load leak-free split (70/30 stratified, seed=42) from preprocessing.py
    X_train, X_test, y_train, y_test, _ = load_supervised_split()
    X_full = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)
    y_full = pd.concat([y_train, y_test], axis=0).reset_index(drop=True)

    # Verify post-preprocessing dimensions strictly on X_train
    prep_check = build_preprocessor(X_train)
    n_transformed_feats = prep_check.fit_transform(X_train).shape[1]

    print(f"Entire Dataset shape:   X_raw = {X_full.shape}, y = {y_full.shape}")
    print(f"Training Set (70%):     X_train = {X_train.shape}, Rain proportion = {y_train.mean():.4f}")
    print(f"Testing Set (30%):      X_test  = {X_test.shape},  Rain proportion = {y_test.mean():.4f}")
    print(f"Features after Pipeline fit on X_train only: {n_transformed_feats}\n")

    eval_datasets = {
        "Training Set (70%)": (X_train, y_train),
        "Testing Set (30%)": (X_test, y_test),
        "Entire Set (100%)": (X_full, y_full),
    }

    # 2. Train all 4 existing model configurations strictly on X_train inside leak-free Pipelines
    pipelines = get_task4_pipelines(X_train)
    model_names = list(pipelines.keys())

    cm_filenames = {
        "Logistic Regression": "01_cm_logistic_regression.png",
        "Ridge Linear Classifier": "02_cm_ridge_linear_classifier.png",
        f"Decision Tree (depth={SHALLOW_DEPTH})": "03_cm_decision_tree_depth3.png",
        "Decision Tree (depth=None)": "04_cm_decision_tree_depthNone.png",
    }

    all_rows = []
    cm_store = {}
    metrics_store = {}
    tree_stats = {}

    for model_name, pipe in pipelines.items():
        print(f"--- Fitting {model_name} (strictly on X_train) ---")
        t0 = time.time()
        pipe.fit(X_train, y_train)
        fit_time = time.time() - t0

        clf_step = pipe.named_steps["clf"]
        if isinstance(clf_step, DecisionTreeClassifier):
            depth = clf_step.get_depth()
            leaves = clf_step.get_n_leaves()
            tree_stats[model_name] = (depth, leaves)
            print(f"  {model_name}: actual depth = {depth}, leaves = {leaves}")

        single_cms = {}
        single_metrics = {}
        for set_name, (X_eval, y_eval) in eval_datasets.items():
            m, cm = evaluate_on_dataset(pipe, X_eval, y_eval)
            single_cms[set_name] = cm
            single_metrics[set_name] = m
            cm_store[(model_name, set_name)] = cm
            metrics_store[(model_name, set_name)] = m

            all_rows.append({
                "Model": model_name,
                "Dataset": set_name,
                **m,
                "Fit Time (s)": fit_time,
            })
            print(
                f"  {set_name:18s} | Acc={m['Accuracy']:.4f} | Prec={m['Precision']:.4f} | "
                f"Rec={m['Recall']:.4f} | F1={m['F1-Score']:.4f} | AUC={m['ROC-AUC']:.4f} | "
                f"FN={m['FN']:,d} | FP={m['FP']:,d}"
            )
        print(f"  Fit time: {fit_time:.2f}s\n")

        cmap = "Blues" if "Tree" not in model_name else "Greens"
        plot_single_model_cms(
            model_name, single_cms, single_metrics, cmap,
            os.path.join(OUT_DIR, cm_filenames[model_name]),
        )

    # 3. Organize and save full results, test table, and train-test gap table
    set_order = ["Training Set (70%)", "Testing Set (30%)", "Entire Set (100%)"]
    all_results = pd.DataFrame(all_rows)
    all_results["Dataset"] = pd.Categorical(all_results["Dataset"], categories=set_order, ordered=True)
    all_results = all_results.sort_values(["Model", "Dataset"]).reset_index(drop=True)
    all_results.to_csv(os.path.join(OUT_DIR, "task4_all_results.csv"), index=False)

    test_cols = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "FN", "FP", "Fit Time (s)"]
    test_df = all_results[all_results["Dataset"] == "Testing Set (30%)"][test_cols].reset_index(drop=True)
    test_df.to_csv(os.path.join(OUT_DIR, "task4_test_summary.csv"), index=False)

    pivot = all_results.pivot(index="Model", columns="Dataset", values=["Accuracy", "F1-Score"])
    gap_df = pd.DataFrame({
        "Train Acc": pivot["Accuracy"]["Training Set (70%)"],
        "Test Acc": pivot["Accuracy"]["Testing Set (30%)"],
        "Train F1": pivot["F1-Score"]["Training Set (70%)"],
        "Test F1": pivot["F1-Score"]["Testing Set (30%)"],
    })
    gap_df["Acc gap (train-test)"] = gap_df["Train Acc"] - gap_df["Test Acc"]
    gap_df["F1 gap (train-test)"] = gap_df["Train F1"] - gap_df["Test F1"]
    gap_df.to_csv(os.path.join(OUT_DIR, "task4_overfit_gap.csv"))

    print("=== Full Comparison Table (4 Models x 3 Datasets) ===")
    print(all_results[["Model", "Dataset", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].round(4).to_string(index=False))

    print("\n=== Testing-Set Comparison (Unseen 30% Test Data) ===")
    print(test_df.round(4).to_string(index=False))

    print("\n=== Train-Test Overfitting Gap Table ===")
    print(gap_df.round(4).to_string())

    # 4. Generate remaining plots
    print("\n--- Generating 2x2 Test CM Grid, 2D Decision Boundaries & Comparison Charts ---")
    plot_test_cm_grid(cm_store, metrics_store, model_names, os.path.join(OUT_DIR, "05_cm_test_2x2.png"))
    feat1, feat2, _ = plot_2d_decision_boundaries(
        X_train, y_train, X_test, y_test,
        os.path.join(OUT_DIR, "06_decision_boundaries_2d.png"),
    )
    plot_comparison_charts(
        all_results,
        os.path.join(OUT_DIR, "07_model_comparison_bars.png"),
        os.path.join(OUT_DIR, "08_overfitting_check.png"),
    )

    # 5. Auto-generate updated Markdown Analysis (matching original Task4_combined Cell 15 style)
    lr = test_df.loc[test_df["Model"] == "Logistic Regression"].iloc[0]
    rg = test_df.loc[test_df["Model"] == "Ridge Linear Classifier"].iloc[0]
    dt3 = test_df.loc[test_df["Model"] == f"Decision Tree (depth={SHALLOW_DEPTH})"].iloc[0]
    dtn = test_df.loc[test_df["Model"] == "Decision Tree (depth=None)"].iloc[0]

    dtn_tr = all_results[(all_results["Model"] == "Decision Tree (depth=None)") & (all_results["Dataset"] == "Training Set (70%)")].iloc[0]
    dtn_en = all_results[(all_results["Model"] == "Decision Tree (depth=None)") & (all_results["Dataset"] == "Entire Set (100%)")].iloc[0]
    dt3_tr = all_results[(all_results["Model"] == f"Decision Tree (depth={SHALLOW_DEPTH})") & (all_results["Dataset"] == "Training Set (70%)")].iloc[0]

    dt3_depth, dt3_leaves = tree_stats[f"Decision Tree (depth={SHALLOW_DEPTH})"]
    dtn_depth, dtn_leaves = tree_stats["Decision Tree (depth=None)"]
    dtn_train_errors = int(dtn_tr["FP"] + dtn_tr["FN"])
    rain_pct = y_full.mean() * 100.0
    no_rain_pct = 100.0 - rain_pct

    analysis_md = (
        "## Analysis: Linear vs Tree Models (Leak-Free Pipeline)\n\n"
        f"**Setup.** Only about {rain_pct:.1f}% of days are \"Rain\", so a model that always predicts \"No Rain\" "
        f"would already get about {no_rain_pct:.1f}% accuracy. Accuracy alone is therefore a weak signal here, "
        "and the Rain-class **recall and F1** matter more. All stateful preprocessing (imputation, one-hot encoding, "
        "and scaling) was fitted strictly inside `Pipeline` on the 70% training split to prevent data leakage. "
        "All comparisons below use the **testing set**, because the entire-set scores include the training data.\n\n"
        "| Model (test set) | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed rainy days (FN) | False alarms (FP) |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"| Logistic Regression | {lr['Accuracy']:.4f} | {lr['Precision']:.4f} | {lr['Recall']:.4f} | **{lr['F1-Score']:.4f}** | **{lr['ROC-AUC']:.4f}** | {int(lr['FN']):,d} | {int(lr['FP']):,d} |\n"
        f"| Ridge Linear Classifier | {rg['Accuracy']:.4f} | {rg['Precision']:.4f} | {rg['Recall']:.4f} | {rg['F1-Score']:.4f} | {rg['ROC-AUC']:.4f} | {int(rg['FN']):,d} | {int(rg['FP']):,d} |\n"
        f"| Decision Tree (depth={SHALLOW_DEPTH}) | {dt3['Accuracy']:.4f} | {dt3['Precision']:.4f} | {dt3['Recall']:.4f} | {dt3['F1-Score']:.4f} | {dt3['ROC-AUC']:.4f} | {int(dt3['FN']):,d} | {int(dt3['FP']):,d} |\n"
        f"| Decision Tree (depth=None) | {dtn['Accuracy']:.4f} | {dtn['Precision']:.4f} | {dtn['Recall']:.4f} | {dtn['F1-Score']:.4f} | {dtn['ROC-AUC']:.4f} | {int(dtn['FN']):,d} | {int(dtn['FP']):,d} |\n\n"
        f"**Linear models.** Logistic Regression is the best model overall, with the highest test accuracy ({lr['Accuracy']:.4f}), "
        f"F1 ({lr['F1-Score']:.4f}), and ROC-AUC ({lr['ROC-AUC']:.4f}). Ridge is close behind (F1 {rg['F1-Score']:.4f}, "
        f"AUC {rg['ROC-AUC']:.4f}). It is slightly more cautious: it has higher precision ({rg['Precision']:.4f}) but lower "
        f"recall ({rg['Recall']:.4f}), so it misses more rainy days ({int(rg['FN']):,d} FN). Both models score almost identically "
        "on the training, testing, and entire sets (the absolute F1 gap is under 0.01), so they generalize well and neither overfits. "
        f"Their weakness is that they still miss roughly half of the rainy days (recall about {rg['Recall']:.2f}-{lr['Recall']:.2f}). "
        "A single linear boundary may be too simple, and the class imbalance pushes them toward predicting \"No Rain\".\n\n"
        f"**Shallow tree (depth={SHALLOW_DEPTH}).** It generalizes consistently (train F1 {dt3_tr['F1-Score']:.4f} vs "
        f"test F1 {dt3['F1-Score']:.4f}), but it is **underfitting**. With only {dt3_leaves} leaves it is too simple, and it has "
        f"the lowest recall ({dt3['Recall']:.4f}), missing {int(dt3['FN']):,d} rainy days on the test set. Its predictions are "
        f"conservative: it has the fewest false alarms ({int(dt3['FP']):,d}), but its F1 ({dt3['F1-Score']:.4f}) is the lowest of all four models.\n\n"
        f"**Deep tree (depth=None).** This is a clear case of **overfitting**. The tree grows to depth {dtn_depth} with "
        f"{dtn_leaves:,d} leaves and nearly memorizes the training set (accuracy {dtn_tr['Accuracy']:.4f}, F1 {dtn_tr['F1-Score']:.4f}, "
        f"with only {dtn_train_errors:,d} training mistakes). On unseen data it drops to accuracy {dtn['Accuracy']:.4f} and F1 {dtn['F1-Score']:.4f}, "
        f"a train-test F1 gap of {gap_df.loc['Decision Tree (depth=None)', 'F1 gap (train-test)']:.4f} and barely above the {no_rain_pct:.1f}% "
        f"always-\"No Rain\" baseline. Its recall is the highest ({dtn['Recall']:.4f}), but its precision falls to {dtn['Precision']:.4f} "
        f"({int(dtn['FP']):,d} false alarms). Its entire-set scores (accuracy {dtn_en['Accuracy']:.4f}, F1 {dtn_en['F1-Score']:.4f}) "
        "look impressive only because 70% of that set is data the tree has already memorized.\n\n"
        f"**Comparison and takeaway.** The ranking by test F1 is Logistic Regression ({lr['F1-Score']:.4f}) > "
        f"Ridge ({rg['F1-Score']:.4f}) > Deep tree ({dtn['F1-Score']:.4f}) > Shallow tree ({dt3['F1-Score']:.4f}). "
        "The pattern follows the bias-variance trade-off: the shallow tree has **high bias**, the deep tree has **high variance**, "
        "and the linear models sit in a stable middle ground.\n\n"
        "**Next steps for Task 5 & Task 6.** Reuse these exact leak-free `Pipeline` objects in Task 5 for ROC/AUC curves, "
        "5-fold cross-validation, and hyperparameter tuning (e.g., tuning `clf__C`, `clf__alpha`, `clf__max_depth` in 5-12, "
        "`clf__min_samples_leaf`, or `clf__ccp_alpha`), and explore class weighting / threshold tuning and ensemble models in Task 6.\n"
    )

    with open(os.path.join(OUT_DIR, "task4_analysis_markdown.md"), "w", encoding="utf-8") as f:
        f.write(analysis_md)

    summary_txt = (
        "=== Task 4 Summary (Leak-Free Pipeline) ===\n"
        f"Best Test F1:  {gap_df['Test F1'].idxmax()} ({gap_df['Test F1'].max():.4f})\n"
        f"Best Test Acc: {gap_df['Test Acc'].idxmax()} ({gap_df['Test Acc'].max():.4f})\n"
        f"Best Test AUC: {test_df.loc[test_df['ROC-AUC'].idxmax(), 'Model']} ({test_df['ROC-AUC'].max():.4f})\n"
        f"Largest F1 Overfit Gap: {gap_df['F1 gap (train-test)'].idxmax()} ({gap_df['F1 gap (train-test)'].max():.4f})\n"
        f"2D Boundary Features: {feat1} vs {feat2} (fitted strictly on X_train)\n"
        f"Total runtime: {time.time() - t_total:.2f}s\n\n"
        "Task 5 Direct Import Interface:\n"
        "  from preprocessing import load_supervised_split\n"
        "  from task4_classification import get_task4_pipelines, get_score_vector\n"
        "  X_train, X_test, y_train, y_test, cv = load_supervised_split()\n"
        "  pipelines = get_task4_pipelines(X_train)\n"
    )

    with open(os.path.join(OUT_DIR, "task4_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_txt)

    print("\n" + summary_txt)
    print(f"All Task 4 outputs saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
