"""
models/ml_benchmark.py
=======================
ML Subject Benchmark — trains and compares all 4 required models:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. SVM

Usage (from project root):
    python -m models.ml_benchmark --train data/drugsComTrain_raw.csv --test data/drugsComTest_raw.csv
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.preprocessing import clean_review, load_and_filter
from models.baseline_models import TFIDFLogisticRegression
from ML_Model.ml_models import DecisionTreeModel, RandomForestModel, SVMModel

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "models" / "saved" / "ml_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm   = confusion_matrix(y_true, y_pred, labels=class_names)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12)
    plt.xticks(rotation=15, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fname = model_name.lower().replace(" ", "_").replace("+", "").replace("/", "")
    path  = RESULTS_DIR / f"cm_{fname}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved -> {path}")


def plot_comparison_bar(results):
    models   = [r["model"] for r in results]
    accuracy = [r["accuracy"] for r in results]
    f1_macro = [r["f1_macro"] for r in results]
    x        = np.arange(len(models))
    width    = 0.35
    fig, ax  = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, accuracy, width, label="Accuracy",   color="#1976D2", edgecolor="white")
    bars2 = ax.bar(x + width/2, f1_macro,  width, label="F1 (macro)", color="#388E3C", edgecolor="white")
    ax.set_ylabel("Score")
    ax.set_title("ML Model Comparison - Accuracy vs F1 Score", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10, ha="right")
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    path = RESULTS_DIR / "model_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Comparison chart saved -> {path}")


def plot_training_time(results):
    models = [r["model"] for r in results]
    times  = [r["train_time_s"] for r in results]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(models, times, color="#F57C00", edgecolor="white")
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison", fontsize=12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{t:.1f}s", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=10, ha="right")
    plt.tight_layout()
    path = RESULTS_DIR / "training_time.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Training time chart saved -> {path}")


def plot_metrics_heatmap(results):
    models  = [r["model"] for r in results]
    metrics = ["accuracy", "precision", "recall", "f1_macro", "f1_weighted"]
    data    = np.array([[r[m] for m in metrics] for r in results])
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(data, cmap="YlGn", aspect="auto", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1 Macro", "F1 Weighted"], fontsize=9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=9)
    ax.set_title("Model Performance Heatmap", fontsize=12)
    for i in range(len(models)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=9, color="black")
    plt.colorbar(im, ax=ax, fraction=0.03)
    plt.tight_layout()
    path = RESULTS_DIR / "metrics_heatmap.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Metrics heatmap saved -> {path}")


def print_comparison_table(results):
    print("\n" + "=" * 95)
    print("  ML BENCHMARK - COMPARATIVE ANALYSIS TABLE")
    print("=" * 95)
    print(f"  {'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1 Macro':>10} {'F1 Weighted':>12} {'Time(s)':>9}")
    print("-" * 95)
    for r in results:
        print(f"  {r['model']:<22} {r['accuracy']:>10.4f} {r['precision']:>10.4f} "
              f"{r['recall']:>8.4f} {r['f1_macro']:>10.4f} {r['f1_weighted']:>12.4f} {r['train_time_s']:>9.1f}")
    print("=" * 95)
    best = max(results, key=lambda x: x["f1_macro"])
    print(f"\n  Best Model   : {best['model']}")
    print(f"  Accuracy     : {best['accuracy']:.4f}")
    print(f"  Precision    : {best['precision']:.4f}")
    print(f"  Recall       : {best['recall']:.4f}")
    print(f"  F1 Macro     : {best['f1_macro']:.4f}")
    print(f"  F1 Weighted  : {best['f1_weighted']:.4f}")
    print(f"  Train Time   : {best['train_time_s']}s\n")


def run_ml_benchmark(train_path: str, test_path: str):

    print("\n[ML Benchmark] Loading data...")
    train_df, test_df = load_and_filter(train_path, test_path)

    print("[ML Benchmark] Cleaning reviews...")
    train_df["clean"] = train_df["review"].apply(clean_review)
    test_df["clean"]  = test_df["review"].apply(clean_review)

    X_train     = train_df["clean"].tolist()
    y_train     = train_df["condition"].tolist()
    X_test      = test_df["clean"].tolist()
    y_test      = test_df["condition"].tolist()
    class_names = sorted(set(y_train))

    print(f"[ML Benchmark] Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"[ML Benchmark] Classes: {class_names}\n")

    models_to_run = [
        ("Logistic Regression", TFIDFLogisticRegression()),
        ("Decision Tree",       DecisionTreeModel()),
        ("Random Forest",       RandomForestModel(n_estimators=100)),
        ("SVM",                 SVMModel()),
    ]

    save_paths = {
        "Logistic Regression": ROOT / "models" / "saved" / "tfidf_lr" / "tfidf_lr.pkl",
        "Decision Tree":       ROOT / "models" / "saved" / "decision_tree" / "dt.pkl",
        "Random Forest":       ROOT / "models" / "saved" / "random_forest" / "rf.pkl",
        "SVM":                 ROOT / "models" / "saved" / "svm" / "svm.pkl",
    }

    results = []

    for model_name, model in models_to_run:
        print(f"\n{'-'*60}")
        print(f"  Training: {model_name}")
        print(f"{'-'*60}")

        t0         = time.time()
        model.fit(X_train, y_train)
        train_time = round(time.time() - t0, 1)

        metrics   = model.evaluate(X_test, y_test)
        y_pred    = metrics["predictions"]
        precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
        recall    = recall_score(y_test,    y_pred, average="macro", zero_division=0)

        print(f"  Accuracy   : {metrics['accuracy']:.4f}")
        print(f"  Precision  : {precision:.4f}")
        print(f"  Recall     : {recall:.4f}")
        print(f"  F1 Macro   : {metrics['f1_macro']:.4f}")
        print(f"  F1 Weighted: {metrics['f1_weighted']:.4f}")
        print(f"  Train time : {train_time}s")
        print(f"\n{metrics['report']}")

        plot_confusion_matrix(y_test, y_pred, class_names, model_name)
        model.save(str(save_paths[model_name]))

        results.append({
            "model":        model_name,
            "accuracy":     round(metrics["accuracy"],    4),
            "precision":    round(precision,              4),
            "recall":       round(recall,                 4),
            "f1_macro":     round(metrics["f1_macro"],    4),
            "f1_weighted":  round(metrics["f1_weighted"], 4),
            "train_time_s": train_time,
            "report":       metrics["report"],
            "predictions":  list(y_pred),
        })

    print(f"\n{'-'*60}")
    print("  Generating charts...")
    plot_comparison_bar(results)
    plot_training_time(results)
    plot_metrics_heatmap(results)

    print_comparison_table(results)

    summary   = [{k: v for k, v in r.items() if k not in ("report", "predictions")} for r in results]
    json_path = RESULTS_DIR / "ml_benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[ML Benchmark] All files saved to -> {RESULTS_DIR}/")
    print(f"  ml_benchmark_results.json")
    print(f"  model_comparison.png")
    print(f"  training_time.png")
    print(f"  metrics_heatmap.png")
    print(f"  cm_logistic_regression.png")
    print(f"  cm_decision_tree.png")
    print(f"  cm_random_forest.png")
    print(f"  cm_svm.png")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the 4-model ML benchmark")
    parser.add_argument("--train", required=True, help="Path to drugsComTrain_raw.csv")
    parser.add_argument("--test",  required=True, help="Path to drugsComTest_raw.csv")
    args = parser.parse_args()
    run_ml_benchmark(args.train, args.test)