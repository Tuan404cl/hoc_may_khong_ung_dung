"""Step 4 & 5: Run all 5 independent ML model modules and generate comparative charts & scientific analyses."""

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATASET_CSV_PATH, RESULTS_DIR, POSE_CLASSES
from src.models import MODEL_REGISTRY


def evaluate_all_independent_models(run_full_analysis: bool = True) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    all_metrics = {}

    print("=" * 80)
    print("TRAINING & EVALUATING ALL 5 INDEPENDENT MACHINE LEARNING MODULES")
    print("=" * 80)

    for key, cls in MODEL_REGISTRY.items():
        mod = cls()
        m = mod.train_and_evaluate(csv_path=DATASET_CSV_PATH, run_cv=True)
        all_metrics[key] = m
        summary_rows.append(
            {
                "Model Key": key.upper(),
                "Model Name": m["model_name"],
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision Macro (%)": round(m["precision_macro"] * 100, 2),
                "Recall Macro (%)": round(m["recall_macro"] * 100, 2),
                "F1-Score Macro (%)": round(m["f1_macro"] * 100, 2),
                "CV Accuracy (%)": round(m["cv_accuracy_mean"] * 100, 2),
                "CV Std (%)": round(m["cv_accuracy_std"] * 100, 2),
                "Train Time (ms)": m["train_time_ms"],
                "Inference (ms/sample)": m["inference_per_sample_ms"],
                "Single Infer (ms)": m["single_inference_ms"],
            }
        )

    comp_df = pd.DataFrame(summary_rows)
    comp_csv = RESULTS_DIR / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)
    print("\n[Comparison Table Saved]:", comp_csv)
    print(comp_df.to_string(index=False))

    _plot_comparison_bar_chart(comp_df)
    _plot_combined_confusion_matrices(all_metrics)

    if run_full_analysis:
        from src.analysis import run_full_scientific_analysis

        df = pd.read_csv(DATASET_CSV_PATH)
        run_full_scientific_analysis(comp_df, all_metrics, df, results_dir=RESULTS_DIR)

    return comp_df


def _plot_comparison_bar_chart(comp_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 6.2))
    x = np.arange(len(comp_df))
    width = 0.16

    metrics_cols = [
        ("Accuracy (%)", "#2563eb"),
        ("Precision Macro (%)", "#16a34a"),
        ("Recall Macro (%)", "#d97706"),
        ("F1-Score Macro (%)", "#dc2626"),
        ("CV Accuracy (%)", "#7c3aed"),
    ]

    for idx, (col, color) in enumerate(metrics_cols):
        vals = comp_df[col].to_numpy()
        yerr = comp_df["CV Std (%)"].to_numpy() if col == "CV Accuracy (%)" else None
        bars = ax.bar(
            x + (idx - 2.0) * width,
            vals,
            width,
            yerr=yerr,
            capsize=3 if yerr is not None else 0,
            label=col.replace(" (%)", ""),
            color=color,
        )
        for idx_b, bar in enumerate(bars):
            h = bar.get_height()
            err_offset = float(yerr[idx_b]) if yerr is not None else 0.0
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h + err_offset),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Model Key"] + "\n(" + comp_df["Model Name"].str.split("(").str[0].str.strip() + ")")
    min_bar = float(
        min(
            comp_df["Accuracy (%)"].min(),
            comp_df["Precision Macro (%)"].min(),
            comp_df["Recall Macro (%)"].min(),
            comp_df["F1-Score Macro (%)"].min(),
            comp_df["CV Accuracy (%)"].min(),
        )
    )
    ax.set_ylim(max(0.0, min_bar - 8.0), 104.0)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        f"5 Independent ML Models: Holdout vs. 5-Fold Group CV ({len(POSE_CLASSES)} Orthogonal Gestures)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "model_comparison_chart.png", dpi=180)
    plt.close(fig)


def _plot_combined_confusion_matrices(all_metrics: dict):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes_flat = axes.flatten()
    short_labels = [str(k) for k in POSE_CLASSES.keys()]

    for idx, (key, m) in enumerate(all_metrics.items()):
        ax = axes_flat[idx]
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(int(cm[i, j]), "d"),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=7.5,
                )
        ax.set_xticks(np.arange(len(short_labels)))
        ax.set_yticks(np.arange(len(short_labels)))
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_yticklabels(short_labels, fontsize=8)
        ax.set_title(
            f"{key.upper()}: Holdout={m['accuracy']*100:.2f}% | CV={m['cv_accuracy_mean']*100:.2f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Class ID")
        ax.set_ylabel("True Class ID")

    ax_legend = axes_flat[5]
    ax_legend.axis("off")
    legend_text = f"{len(POSE_CLASSES)} Natural Ergonomic Hand Pose Classes:\n\n" + "\n".join(
        f"Class {k}: {v}" for k, v in POSE_CLASSES.items()
    )
    ax_legend.text(0.05, 0.92, legend_text, va="top", ha="left", fontsize=10.5, family="monospace")

    plt.suptitle("Confusion Matrices of All 5 ML Models (Zero-Leakage Unseen-Skeleton Test)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "all_confusion_matrices.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & evaluate all 5 independent ML gesture recognition models.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip full scientific analysis suite (hyperparameter curves, ablation, PCA/t-SNE, McNemar)",
    )
    args = parser.parse_args()
    evaluate_all_independent_models(run_full_analysis=not args.fast)
