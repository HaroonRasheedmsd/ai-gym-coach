"""
Phases 5, 6 & 7: Train, Evaluate, Visualize, and Save Five Supervised ML Models
------------------------------------------------------------------------------
Trains the 5 proposal-specified classifiers on data/processed/X_train.csv:
1. Logistic Regression
2. Decision Tree
3. Random Forest Classifier
4. Support Vector Machine (RBF Kernel)
5. K-Nearest Neighbors (KNN)

Evaluates all models on the 20% stratified hold-out test set using:
- Accuracy
- Precision (Macro & Weighted)
- Recall (Macro & Weighted)
- F1-Score (Macro & Weighted)
- Confusion Matrix Heatmaps & Model Comparison Bar Charts

Saves all trained models, the best model (models/best_model.joblib),
comparison CSV, classification reports, and figures to reports/.
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42


def build_models() -> dict:
    """Instantiate the 5 proposed supervised classification algorithms."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=16,
            min_samples_split=5,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=22,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1,
        ),
    }


def slugify(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )


def plot_dataset_distribution(engineered_csv: Path, out_path: Path) -> None:
    """Generate class distribution bar chart for Lab 14 report."""
    df = pd.read_csv(engineered_csv)
    counts = df["target_label"].value_counts().sort_index()

    plt.figure(figsize=(11, 5))
    ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False)
    plt.title("Dataset Class Distribution (Post-Preprocessing)", fontsize=14, fontweight="bold")
    plt.xlabel("Target Class (Exercise + Posture Form)")
    plt.ylabel("Frame Count")
    plt.xticks(rotation=25, ha="right")
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], model_name: str, out_path: Path
) -> None:
    """Save an annotated confusion matrix heatmap."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing Accuracy, Macro F1, and Weighted F1."""
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "F1-Score (Weighted)"],
        var_name="Metric",
        value_name="Score",
    )

    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2")
    plt.title("Model Performance Comparison on 20% Stratified Test Set", fontsize=14, fontweight="bold")
    plt.ylim(0, 1.08)
    plt.ylabel("Score")
    plt.xlabel("Classifier")
    plt.xticks(rotation=15)
    plt.legend(loc="lower right", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def train_and_evaluate() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv").to_numpy(dtype=np.float64)
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv").to_numpy(dtype=np.float64)
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")["target"].to_numpy()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")["target"].to_numpy()

    label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    class_names = list(label_encoder.classes_)

    plot_dataset_distribution(
        PROCESSED_DIR / "engineered_dataset.csv",
        FIGURES_DIR / "dataset_class_distribution.png",
    )

    models = build_models()
    results = []
    report_blocks = []

    best_model = None
    best_model_name = None
    best_macro_f1 = -1.0

    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        infer_ms = ((time.perf_counter() - t1) / len(X_test)) * 1000.0

        acc = accuracy_score(y_test, y_pred)
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        results.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision (Macro)": round(prec_macro, 4),
                "Precision (Weighted)": round(prec_weighted, 4),
                "Recall (Macro)": round(rec_macro, 4),
                "Recall (Weighted)": round(rec_weighted, 4),
                "F1-Score (Macro)": round(f1_macro, 4),
                "F1-Score (Weighted)": round(f1_weighted, 4),
                "Train Time (s)": round(train_sec, 3),
                "Inference (ms/frame)": round(infer_ms, 4),
            }
        )

        cls_rep = classification_report(y_test, y_pred, target_names=class_names, digits=4)
        report_blocks.append(f"=== {name} ===\n{cls_rep}\n")

        cm = confusion_matrix(y_test, y_pred)
        plot_confusion_matrix(
            cm,
            class_names,
            name,
            FIGURES_DIR / f"cm_{slugify(name)}.png",
        )

        # Save each individual model
        joblib.dump(model, MODELS_DIR / f"{slugify(name)}.joblib")

        print(
            f"Accuracy={acc:.4f} | Macro-F1={f1_macro:.4f} | Weighted-F1={f1_weighted:.4f} | "
            f"Train={train_sec:.2f}s | Infer={infer_ms:.4f} ms/frame"
        )

        if f1_macro > best_macro_f1:
            best_macro_f1 = f1_macro
            best_model = model
            best_model_name = name

    results_df = pd.DataFrame(results).sort_values(by="F1-Score (Macro)", ascending=False)
    results_csv = REPORTS_DIR / "model_comparison.csv"
    results_df.to_csv(results_csv, index=False)

    reports_txt = REPORTS_DIR / "classification_reports.txt"
    reports_txt.write_text("\n".join(report_blocks), encoding="utf-8")

    plot_model_comparison(results_df, FIGURES_DIR / "model_comparison.png")

    # Save best model + metadata (Phase 7)
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    best_row = results_df.iloc[0].to_dict()
    metadata = {
        "best_model_name": best_model_name,
        "metrics": best_row,
        "classes": class_names,
        "n_train_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
    }
    (MODELS_DIR / "best_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n=== Final Model Comparison ===")
    print(results_csv)
    print(results_df.to_string(index=False))
    print(f"\nBest Model Selected & Saved: {best_model_name} (Macro F1 = {best_macro_f1:.4f})")


if __name__ == "__main__":
    train_and_evaluate()
