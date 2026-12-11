"""
Paper-Grade Scientific Analysis Suite:
1. 5-Fold Group-CV Hyperparameter Validation Curves (all 5 ML models)
2. 3-Tier Feature Ablation Study (40D Coords -> 56D +Fingers/Dist -> 66D +Joint Flexion Cosines)
3. Feature Importance (Permutation Importance + Decision Tree Gini Importance)
4. 2D PCA & t-SNE Cluster Visualization across the 10 Pose Classes
5. Misclassified Hand Skeleton Gallery (Real Test Errors)
6. Pareto Frontier (CV Accuracy vs Single-Sample Latency) + McNemar Significance Matrix
7. One-Euro vs EMA Smoothing Quantitative Benchmark Plot
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import POSE_CLASSES, RESULTS_DIR, CV_N_SPLITS
from src.features import get_feature_names, get_feature_tier_indices
from src.hand_tracker import HAND_CONNECTIONS
from src.models import MODEL_REGISTRY
from src.smoothing import run_smoothing_benchmark


def _cv_score_estimator(estimator_fn, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    sgkf = StratifiedGroupKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=42)
    scores = []
    for tr_idx, te_idx in sgkf.split(X, y, groups):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", estimator_fn())])
        pipe.fit(X[tr_idx], y[tr_idx])
        scores.append(float(accuracy_score(y[te_idx], pipe.predict(X[te_idx]))))
    return float(np.mean(scores)), float(np.std(scores))


def run_hyperparameter_study(df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> dict:
    """Evaluate 5-Fold Group CV sensitivity across hyperparameter grids for all 5 models."""
    feature_cols = get_feature_names()
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=int)
    groups = df["skeleton_group_id"].to_numpy()

    grids = {
        "KNN (n_neighbors)": {
            "params": [1, 3, 5, 7, 9, 11],
            "chosen": 7,
            "fn": lambda p: (lambda: KNeighborsClassifier(n_neighbors=p, weights="distance")),
            "log_x": False,
        },
        "Decision Tree (max_depth)": {
            "params": [4, 6, 8, 10, 12, 16, 20],
            "chosen": 10,
            "fn": lambda p: (
                lambda: DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=p,
                    min_samples_leaf=10,
                    min_samples_split=20,
                    random_state=42,
                )
            ),
            "log_x": False,
        },
        "Naive Bayes (var_smoothing)": {
            "params": [1e-3, 1e-2, 0.05, 0.12, 0.25, 0.5],
            "chosen": 0.12,
            "fn": lambda p: (lambda: GaussianNB(var_smoothing=p)),
            "log_x": True,
        },
        "Logistic Reg (C)": {
            "params": [0.05, 0.2, 0.5, 1.5, 5.0, 15.0],
            "chosen": 0.5,
            "fn": lambda p: (lambda: LogisticRegression(C=p, max_iter=1500, random_state=42)),
            "log_x": True,
        },
        "SVM RBF (C)": {
            "params": [0.2, 0.5, 1.0, 3.0, 10.0],
            "chosen": 1.0,
            "fn": lambda p: (lambda: SVC(kernel="rbf", C=p, gamma="scale", random_state=42)),
            "log_x": True,
        },
    }

    summary = {}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()

    for idx, (title, cfg) in enumerate(grids.items()):
        ax = axes_flat[idx]
        means, stds = [], []
        for p in cfg["params"]:
            m, s = _cv_score_estimator(cfg["fn"](p), X, y, groups)
            means.append(m * 100.0)
            stds.append(s * 100.0)

        px = np.array(cfg["params"], dtype=float)
        ym = np.array(means)
        ys = np.array(stds)
        ax.plot(px, ym, marker="o", linewidth=2, color="#2563eb", label="5-Fold Group CV")
        ax.fill_between(px, ym - ys, ym + ys, color="#93c5fd", alpha=0.35)

        chosen_idx = cfg["params"].index(cfg["chosen"])
        ax.scatter([cfg["chosen"]], [ym[chosen_idx]], color="#dc2626", s=110, zorder=5, label=f"Selected={cfg['chosen']}")
        ax.axvline(cfg["chosen"], color="#dc2626", linestyle="--", alpha=0.5)
        if cfg["log_x"]:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("CV Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="lower right", fontsize=8)

        summary[title] = {
            "params": cfg["params"],
            "cv_acc_mean_pct": [round(float(v), 2) for v in ym],
            "cv_acc_std_pct": [round(float(v), 2) for v in ys],
            "selected": cfg["chosen"],
        }

    axes_flat[5].axis("off")
    axes_flat[5].text(
        0.05,
        0.85,
        "Hyperparameter Selection Protocol:\n\n"
        "- Metric: 5-Fold StratifiedGroupKFold\n"
        "  (Zero skeleton leakage across folds)\n"
        "- Scaler fit strictly per-fold\n"
        "- Shaded band: +- 1 std dev\n"
        "- Red marker: Production hyperparameter",
        fontsize=10.5,
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#cbd5e1"),
    )

    plt.suptitle("Hyperparameter Validation Curves Across All 5 ML Models (5-Fold Group CV)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(results_dir / "hyperparameter_curves.png", dpi=170)
    plt.close(fig)
    return summary


def run_ablation_study(df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Compare 3 feature tiers (40D Coords -> 56D +Fingers/Dist -> 66D +Joint Angles) across all 5 models."""
    feature_cols = get_feature_names()
    X_full = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=int)
    groups = df["skeleton_group_id"].to_numpy()
    tiers = get_feature_tier_indices()

    tier_labels = {
        "tier1_coords_40d": "Tier 1: Palm Coords (40D)",
        "tier2_coords_fingers_dist_56d": "Tier 2: +Fingers & Dist (56D)",
        "tier3_full_66d": "Tier 3: +Joint Angles (66D)",
    }

    rows = []
    for key, cls in MODEL_REGISTRY.items():
        mod = cls()
        for t_key, cols_idx in tiers.items():
            m, s = _cv_score_estimator(mod.build_estimator, X_full[:, cols_idx], y, groups)
            rows.append(
                {
                    "Model Key": key.upper(),
                    "Tier Key": t_key,
                    "Feature Tier": tier_labels[t_key],
                    "Dim": len(cols_idx),
                    "CV Accuracy (%)": round(m * 100.0, 2),
                    "CV Std (%)": round(s * 100.0, 2),
                }
            )

    abl_df = pd.DataFrame(rows)
    abl_df.to_csv(results_dir / "ablation_study.csv", index=False)

    fig, ax = plt.subplots(figsize=(11.5, 6))
    models_order = [k.upper() for k in MODEL_REGISTRY]
    x = np.arange(len(models_order))
    width = 0.25
    colors = ["#94a3b8", "#3b82f6", "#16a34a"]

    for idx, (t_key, color) in enumerate(zip(tiers.keys(), colors)):
        sub = abl_df[abl_df["Tier Key"] == t_key].set_index("Model Key").loc[models_order]
        vals = sub["CV Accuracy (%)"].to_numpy()
        errs = sub["CV Std (%)"].to_numpy()
        bars = ax.bar(x + (idx - 1) * width, vals, width, yerr=errs, capsize=3, label=tier_labels[t_key], color=color)
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h + err),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models_order, fontsize=10, fontweight="bold")
    min_val = float(abl_df["CV Accuracy (%)"].min())
    ax.set_ylim(max(0.0, min_val - 6.0), 103.0)
    ax.set_ylabel("5-Fold Group CV Accuracy (%)")
    ax.set_title("Feature Engineering Ablation Study (40D -> 56D -> 66D Full Invariant Features)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    fig.savefig(results_dir / "ablation_study.png", dpi=170)
    plt.close(fig)
    return abl_df


def run_feature_importance_study(df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> dict:
    """Compute Top 15 Permutation Importance (Logistic Regression) & Gini Importance (Decision Tree)."""
    feature_cols = get_feature_names()
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=int)
    groups = df["skeleton_group_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=42)
    tr_idx, te_idx = next(sgkf.split(X, y, groups))
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr_idx])
    X_te = scaler.transform(X[te_idx])

    lr = LogisticRegression(C=0.5, max_iter=1500, random_state=42).fit(X_tr, y[tr_idx])
    perm = permutation_importance(lr, X_te, y[te_idx], n_repeats=8, random_state=42, n_jobs=-1)
    perm_idx = np.argsort(perm.importances_mean)[::-1][:15]

    dt = DecisionTreeClassifier(
        criterion="gini", max_depth=10, min_samples_leaf=10, min_samples_split=20, random_state=42
    ).fit(X_tr, y[tr_idx])
    gini_idx = np.argsort(dt.feature_importances_)[::-1][:15]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.5))

    y_pos = np.arange(15)
    ax1.barh(y_pos, perm.importances_mean[perm_idx][::-1] * 100.0, color="#2563eb")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([feature_cols[i] for i in perm_idx[::-1]], fontsize=8.5)
    ax1.set_xlabel("Accuracy Drop on Permutation (%)")
    ax1.set_title("Top 15 Permutation Importance (Logistic Regression)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.45)

    ax2.barh(y_pos, dt.feature_importances_[gini_idx][::-1] * 100.0, color="#16a34a")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([feature_cols[i] for i in gini_idx[::-1]], fontsize=8.5)
    ax2.set_xlabel("Gini Impurity Reduction (%)")
    ax2.set_title("Top 15 Split Importance (Decision Tree CART)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)

    plt.suptitle("Feature Importance Analysis Across 66 Geometric & Kinematic Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=170)
    plt.close(fig)

    return {
        "top_permutation_features": [
            {"feature": feature_cols[i], "drop_pct": round(float(perm.importances_mean[i] * 100.0), 3)}
            for i in perm_idx[:10]
        ],
        "top_gini_features": [
            {"feature": feature_cols[i], "importance_pct": round(float(dt.feature_importances_[i] * 100.0), 3)}
            for i in gini_idx[:10]
        ],
    }


def run_cluster_visualization(df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> dict:
    """Generate 2D PCA and 2D t-SNE projections of the 11-class 66-D feature space."""
    feature_cols = get_feature_names()
    # Stratified sample of ~1,650 points for crisp t-SNE runtime and clear scatter plot
    sample_df = pd.concat(
        [g.sample(n=min(150, len(g)), random_state=42) for _, g in df.groupby("label")],
        ignore_index=True,
    )
    X = StandardScaler().fit_transform(sample_df[feature_cols].to_numpy(dtype=np.float64))
    y = sample_df["label"].to_numpy(dtype=int)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    tsne = TSNE(n_components=2, perplexity=30, max_iter=600, init="pca", learning_rate="auto", random_state=42)
    X_tsne = tsne.fit_transform(X)

    cmap = plt.get_cmap("tab20")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.5))

    for cid, cname in POSE_CLASSES.items():
        mask = y == cid
        short = f"{cid}: {cname.replace('_POSE', '')}"
        ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], s=14, alpha=0.72, color=cmap(cid % 20), label=short)
        ax2.scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=14, alpha=0.72, color=cmap(cid % 20), label=short)

    var_sum = 100.0 * float(np.sum(pca.explained_variance_ratio_))
    ax1.set_title(f"2D PCA Projection (Explained Variance: {var_sum:.1f}%)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.set_title(f"2D t-SNE Manifold Projection ({len(POSE_CLASSES)} Hand Pose Classes)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("t-SNE Dim 1")
    ax2.set_ylabel("t-SNE Dim 2")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=True)

    plt.suptitle("Latent Space Separability of the 66-D Hand Gesture Dataset", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(results_dir / "pca_tsne_clusters.png", dpi=170)
    plt.close(fig)
    return {"pca_2d_explained_variance_pct": round(var_sum, 2)}


def render_misclassified_gallery(results_dir: Path = RESULTS_DIR) -> int:
    """Render 2x4 visual gallery of actual misclassified test hand skeletons and top deviating features."""
    samples: list[tuple[str, dict]] = []
    for key in ("svm", "lr", "knn", "dt"):
        p = results_dir / key / "misclassified.json"
        if p.exists():
            recs = json.loads(p.read_text(encoding="utf-8"))
            for r in recs:
                samples.append((key.upper(), r))
        if len(samples) >= 8:
            break

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))
    axes_flat = axes.flatten()

    for idx in range(8):
        ax = axes_flat[idx]
        if idx >= len(samples):
            ax.axis("off")
            continue

        model_tag, rec = samples[idx]
        coords = rec["coords_40"]
        # Reconstruct 21 palm-frame points: LM0=(0,0), LM1..20 from coords_40 (u, -v for upright display)
        pts_xy = [(0.0, 0.0)]
        for k in range(20):
            u_val = float(coords[2 * k])
            v_val = float(coords[2 * k + 1])
            pts_xy.append((u_val, v_val))

        for a, b in HAND_CONNECTIONS:
            ax.plot([pts_xy[a][0], pts_xy[b][0]], [pts_xy[a][1], pts_xy[b][1]], color="#16a34a", linewidth=1.8)
        xs = [p[0] for p in pts_xy]
        ys = [p[1] for p in pts_xy]
        ax.scatter(xs, ys, s=22, color="#2563eb", zorder=4)
        # Highlight fingertips
        for tip in (4, 8, 12, 16, 20):
            ax.scatter([pts_xy[tip][0]], [pts_xy[tip][1]], s=40, color="#dc2626", zorder=5)

        top_f = rec["top_deviating_features"][0]
        t_short = rec["true_name"].replace("_POSE", "")
        p_short = rec["pred_name"].replace("_POSE", "")
        ax.set_title(
            f"[{model_tag}] Conf: {rec['confidence']*100:.0f}%\n"
            f"True: {t_short}\nPred: {p_short}",
            fontsize=8.5,
            fontweight="bold",
            color="#991b1b",
        )
        ax.set_xlabel(f"Dev: {top_f['feature']} ({top_f['z_diff']:+.1f}σ)", fontsize=7.5)
        ax.set_aspect("equal")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-0.35, 1.15)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle("Actual Misclassified Test Skeletons (Palm-Basis Normalized Gallery)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(results_dir / "misclassified_gallery.png", dpi=170)
    plt.close(fig)
    return min(len(samples), 8)


def run_pareto_and_mcnemar(comp_df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> dict:
    """Plot CV Accuracy vs Single-Sample Latency Pareto + McNemar significance p-value heatmap."""
    keys = [k.lower() for k in comp_df["Model Key"]]
    preds_map = {}
    y_true = None
    for k in keys:
        npz = np.load(results_dir / k / "predictions.npz")
        y_true = npz["y_test"]
        preds_map[k] = npz["y_pred"]

    n = len(keys)
    pmat = np.ones((n, n), dtype=float)
    mcnemar_pairs = {}
    for i in range(n):
        for j in range(i + 1, n):
            c_i = preds_map[keys[i]] == y_true
            c_j = preds_map[keys[j]] == y_true
            n01 = int(np.sum((~c_i) & c_j))
            n10 = int(np.sum(c_i & (~c_j)))
            if n01 + n10 > 0:
                res = binomtest(min(n01, n10), n=n01 + n10, p=0.5, alternative="two-sided")
                pval = float(res.pvalue)
            else:
                pval = 1.0
            pmat[i, j] = pval
            pmat[j, i] = pval
            mcnemar_pairs[f"{keys[i].upper()}_vs_{keys[j].upper()}"] = round(pval, 6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    lat = comp_df["Single Infer (ms)"].to_numpy(dtype=float)
    acc = comp_df["CV Accuracy (%)"].to_numpy(dtype=float)
    colors = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#dc2626"]
    for idx, row in comp_df.iterrows():
        ax1.scatter(lat[idx], acc[idx], s=140, color=colors[idx % len(colors)], zorder=5)
        offset_xy = (-95, -14) if row["Model Key"] == "SVM" else (6, 4 if idx % 2 == 0 else -12)
        ax1.annotate(
            f"{row['Model Key']} ({acc[idx]:.2f}%, {lat[idx]:.3f}ms)",
            xy=(lat[idx], acc[idx]),
            xytext=offset_xy,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xscale("log")
    ax1.set_xlim(float(np.min(lat)) * 0.7, float(np.max(lat)) * 1.9)
    ax1.set_xlabel("Single-Frame Inference Latency (ms/frame, log scale)")
    ax1.set_ylabel("5-Fold Group CV Accuracy (%)")
    ax1.set_title("Accuracy vs. Latency Tradeoff (Real-Time Pareto)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)

    im = ax2.imshow(pmat, cmap="RdYlGn", vmin=0.0, vmax=0.10)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="McNemar Exact p-value")
    upper_keys = [k.upper() for k in keys]
    ax2.set_xticks(np.arange(n))
    ax2.set_yticks(np.arange(n))
    ax2.set_xticklabels(upper_keys, fontweight="bold")
    ax2.set_yticklabels(upper_keys, fontweight="bold")
    for i in range(n):
        for j in range(n):
            txt = "-" if i == j else (f"{pmat[i,j]:.4f}" if pmat[i, j] >= 0.0001 else "<0.0001")
            ax2.text(j, i, txt, ha="center", va="center", fontsize=8.5, color="black", fontweight="bold" if pmat[i, j] < 0.05 and i != j else "normal")
    ax2.set_title("McNemar Test p-value Matrix (p < 0.05 = Significant)", fontsize=11.5, fontweight="bold")

    plt.suptitle("Statistical Significance & Real-Time Deployment Efficiency", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(results_dir / "pareto_accuracy_latency.png", dpi=170)
    plt.close(fig)
    return mcnemar_pairs


def plot_smoothing_comparison(results_dir: Path = RESULTS_DIR) -> dict:
    """Plot Raw vs Paper EMA (alpha=8) vs One-Euro Filter benchmark."""
    bench = run_smoothing_benchmark()
    t = np.array(bench["t_sec"])
    ideal = np.array(bench["ideal"])
    noisy = np.array(bench["noisy"])
    ema = np.array(bench["ema"])
    oe = np.array(bench["one_euro"])
    m = bench["metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    ax1.plot(t, noisy, color="#cbd5e1", linewidth=1.0, label="Raw Noisy Input")
    ax1.plot(t, ideal, color="#0f172a", linestyle="--", linewidth=1.5, label="Ideal Target")
    ax1.plot(t, ema, color="#f59e0b", linewidth=2.0, label=f"Paper EMA (alpha=8) | Lag={m['ema']['step_lag_rmse_px']}px")
    ax1.plot(t, oe, color="#2563eb", linewidth=2.2, label=f"One-Euro Filter | Lag={m['one_euro']['step_lag_rmse_px']}px")
    ax1.set_title("Step Response + Static Hover Trajectory", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Screen X Position (px)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Zoomed-in static hover region (1.8s .. 3.0s)
    mask = t >= 1.8
    ax2.plot(t[mask], noisy[mask], color="#cbd5e1", linewidth=1.0, label=f"Raw (Jitter={m['raw']['hover_jitter_px']}px)")
    ax2.plot(t[mask], ideal[mask], color="#0f172a", linestyle="--", linewidth=1.4, label="Target (1300px)")
    ax2.plot(t[mask], ema[mask], color="#f59e0b", linewidth=1.8, label=f"EMA (Jitter={m['ema']['hover_jitter_px']}px)")
    ax2.plot(t[mask], oe[mask], color="#2563eb", linewidth=2.2, label=f"One-Euro (Jitter={m['one_euro']['hover_jitter_px']}px)")
    ax2.set_title("Zoomed Hover Precision (1.8s - 3.0s)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Screen X Position (px)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("HMI Cursor Filtering Benchmark: Raw vs. Paper EMA vs. One-Euro Filter", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(results_dir / "smoothing_comparison.png", dpi=170)
    plt.close(fig)
    return m


def run_full_scientific_analysis(
    comp_df: pd.DataFrame,
    all_metrics: dict,
    df: pd.DataFrame,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Orchestrate all paper-grade analyses and export consolidated JSON summary."""
    results_dir.mkdir(parents=True, exist_ok=True)
    print("\n[Analysis] Running 5-Fold Group CV Hyperparameter Curves...")
    hp_summary = run_hyperparameter_study(df, results_dir)

    print("[Analysis] Running 3-Tier Feature Ablation Study (40D -> 56D -> 66D)...")
    abl_df = run_ablation_study(df, results_dir)

    print("[Analysis] Running Permutation & Gini Feature Importance...")
    fi_summary = run_feature_importance_study(df, results_dir)

    print("[Analysis] Generating 2D PCA & t-SNE Cluster Projections...")
    cluster_summary = run_cluster_visualization(df, results_dir)

    print("[Analysis] Rendering Misclassified Hand Skeleton Gallery...")
    n_gallery = render_misclassified_gallery(results_dir)

    print("[Analysis] Computing Pareto Frontier & McNemar Significance Matrix...")
    mcnemar_summary = run_pareto_and_mcnemar(comp_df, results_dir)

    print("[Analysis] Benchmarking One-Euro vs Paper EMA Cursor Smoothing...")
    smooth_summary = plot_smoothing_comparison(results_dir)

    summary = {
        "dataset_total_samples": int(len(df)),
        "dataset_features": int(len(get_feature_names())),
        "dataset_groups": int(df["skeleton_group_id"].nunique()) if "skeleton_group_id" in df.columns else 0,
        "models": {
            k: {
                "model_name": m["model_name"],
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
                "cv_accuracy_mean": m["cv_accuracy_mean"],
                "cv_accuracy_std": m["cv_accuracy_std"],
                "cv_f1_mean": m["cv_f1_mean"],
                "train_time_ms": m["train_time_ms"],
                "inference_per_sample_ms": m["inference_per_sample_ms"],
                "single_inference_ms": m["single_inference_ms"],
                "test_samples": m["test_samples"],
            }
            for k, m in all_metrics.items()
        },
        "hyperparameters": hp_summary,
        "ablation": abl_df.to_dict(orient="records"),
        "feature_importance": fi_summary,
        "clusters": cluster_summary,
        "misclassified_gallery_count": n_gallery,
        "mcnemar_pvalues": mcnemar_summary,
        "smoothing_benchmark": smooth_summary,
    }
    (results_dir / "full_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Analysis] Full scientific analysis saved to {results_dir / 'full_analysis_summary.json'}")
    return summary
