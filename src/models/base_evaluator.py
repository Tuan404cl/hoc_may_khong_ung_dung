"""Base evaluation, persistence, Group-CV, and data-driven error analysis engine for each ML model module."""

import csv
import json
import pickle
import time
from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATASET_CSV_PATH, MODELS_DIR, RESULTS_DIR, POSE_CLASSES, CV_N_SPLITS
from src.features import get_feature_names


class BaseGestureModelModule(ABC):
    """Abstract base class for each independent Machine Learning gesture recognition module."""

    model_key: str = ""
    model_display_name: str = ""

    def __init__(self, model_dir: Path = MODELS_DIR, results_dir: Path = RESULTS_DIR):
        self.model_dir = Path(model_dir)
        self.results_dir = Path(results_dir) / self.model_key
        self.model = None
        self.scaler = None

    @abstractmethod
    def build_estimator(self):
        """Construct and return the scikit-learn classifier instance."""
        raise NotImplementedError

    @property
    def model_path(self) -> Path:
        return self.model_dir / f"{self.model_key}_model.pkl"

    @property
    def scaler_path(self) -> Path:
        return self.model_dir / f"{self.model_key}_scaler.pkl"

    def _split_train_test(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None,
        test_size: float,
        random_state: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        """Split data using StratifiedGroupKFold (zero skeleton leakage) when group IDs are available."""
        if groups is not None and len(np.unique(groups)) >= CV_N_SPLITS:
            sgkf = StratifiedGroupKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=random_state)
            train_idx, test_idx = next(sgkf.split(X, y, groups))
            return X[train_idx], X[test_idx], y[train_idx], y[test_idx], f"StratifiedGroupKFold(n_splits={CV_N_SPLITS})"
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        return X_train, X_test, y_train, y_test, "StratifiedTrainTestSplit"

    def _run_group_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None,
        random_state: int,
    ) -> dict:
        """Run 5-Fold Cross-Validation with leak-free per-fold scaling."""
        if groups is not None and len(np.unique(groups)) >= CV_N_SPLITS:
            splitter = StratifiedGroupKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=random_state)
            split_iter = splitter.split(X, y, groups)
        else:
            splitter = StratifiedKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=random_state)
            split_iter = splitter.split(X, y)

        accs, precs, recs, f1s = [], [], [], []
        for tr_idx, te_idx in split_iter:
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", self.build_estimator())])
            pipe.fit(X[tr_idx], y[tr_idx])
            yp = pipe.predict(X[te_idx])
            accs.append(float(accuracy_score(y[te_idx], yp)))
            precs.append(float(precision_score(y[te_idx], yp, average="macro", zero_division=0)))
            recs.append(float(recall_score(y[te_idx], yp, average="macro", zero_division=0)))
            f1s.append(float(f1_score(y[te_idx], yp, average="macro", zero_division=0)))

        return {
            "cv_n_splits": CV_N_SPLITS,
            "cv_accuracy_mean": round(float(np.mean(accs)), 4),
            "cv_accuracy_std": round(float(np.std(accs)), 4),
            "cv_precision_mean": round(float(np.mean(precs)), 4),
            "cv_precision_std": round(float(np.std(precs)), 4),
            "cv_recall_mean": round(float(np.mean(recs)), 4),
            "cv_recall_std": round(float(np.std(recs)), 4),
            "cv_f1_mean": round(float(np.mean(f1s)), 4),
            "cv_f1_std": round(float(np.std(f1s)), 4),
            "cv_fold_accuracies": [round(a, 4) for a in accs],
        }

    def _measure_single_inference_ms(self, X_test_scaled: np.ndarray, n_calls: int = 200) -> float:
        """Measure realistic single-frame inference latency (ms/frame) across n_calls individual samples."""
        if len(X_test_scaled) == 0:
            return 0.0
        n_eval = min(n_calls, len(X_test_scaled))
        # Warm-up
        _ = self.model.predict(X_test_scaled[0:1])
        t0 = time.perf_counter()
        for idx in range(n_eval):
            sample = X_test_scaled[idx : idx + 1]
            _ = self.model.predict(sample)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return float(elapsed_ms / max(n_eval, 1))

    def _predict_probs_batch(self, X_scaled: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(X_scaled), dtype=np.float64)
        if hasattr(self.model, "decision_function"):
            scores = np.asarray(self.model.decision_function(X_scaled), dtype=np.float64)
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            return exp_s / np.sum(exp_s, axis=1, keepdims=True)
        n = len(X_scaled)
        probs = np.zeros((n, len(POSE_CLASSES)), dtype=np.float64)
        preds = self.model.predict(X_scaled)
        for i, p in enumerate(preds):
            probs[i, int(p)] = 1.0
        return probs

    def train_and_evaluate(
        self,
        csv_path: Path = DATASET_CSV_PATH,
        test_size: float = 0.20,
        random_state: int = 42,
        run_cv: bool = True,
    ) -> dict:
        """Train this independent model, compute Group-CV + holdout metrics, CM, and real sample error diagnostics."""
        import pandas as pd

        df = pd.read_csv(csv_path)
        feature_cols = get_feature_names()
        X = df[feature_cols].to_numpy(dtype=np.float64)
        y = df["label"].to_numpy(dtype=int)
        groups = df["skeleton_group_id"].to_numpy() if "skeleton_group_id" in df.columns else None

        X_train, X_test, y_train, y_test, split_method = self._split_train_test(
            X, y, groups, test_size=test_size, random_state=random_state
        )

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model = self.build_estimator()

        t0 = time.perf_counter()
        self.model.fit(X_train_scaled, y_train)
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_pred = self.model.predict(X_test_scaled)
        infer_total_ms = (time.perf_counter() - t1) * 1000.0
        infer_per_sample_ms = infer_total_ms / max(len(X_test_scaled), 1)
        single_infer_ms = self._measure_single_inference_ms(X_test_scaled)
        y_prob = self._predict_probs_batch(X_test_scaled)

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=list(POSE_CLASSES.keys()))

        cls_report_dict = classification_report(
            y_test,
            y_pred,
            labels=list(POSE_CLASSES.keys()),
            target_names=[POSE_CLASSES[i] for i in POSE_CLASSES],
            output_dict=True,
            zero_division=0,
        )

        cv_stats = (
            self._run_group_cv(X, y, groups, random_state=random_state)
            if run_cv
            else {
                "cv_n_splits": 0,
                "cv_accuracy_mean": round(acc, 4),
                "cv_accuracy_std": 0.0,
                "cv_precision_mean": round(prec_macro, 4),
                "cv_precision_std": 0.0,
                "cv_recall_mean": round(rec_macro, 4),
                "cv_recall_std": 0.0,
                "cv_f1_mean": round(f1_macro, 4),
                "cv_f1_std": 0.0,
                "cv_fold_accuracies": [round(acc, 4)],
            }
        )

        # Save trained model & scaler
        self.model_dir.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(self.model, f)
        with open(self.scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)

        # Save metrics, predictions, misclassified diagnostics, confusion matrix, and error analysis
        self.results_dir.mkdir(parents=True, exist_ok=True)
        metrics = {
            "model_key": self.model_key,
            "model_name": self.model_display_name,
            "split_method": split_method,
            "feature_count": int(X.shape[1]),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "accuracy": round(acc, 4),
            "precision_macro": round(prec_macro, 4),
            "recall_macro": round(rec_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "precision_weighted": round(prec_weighted, 4),
            "recall_weighted": round(rec_weighted, 4),
            "f1_weighted": round(f1_weighted, 4),
            "train_time_ms": round(train_time_ms, 2),
            "inference_per_sample_ms": round(infer_per_sample_ms, 4),
            "single_inference_ms": round(single_infer_ms, 4),
            "confusion_matrix": cm.tolist(),
            "per_class_report": cls_report_dict,
            **cv_stats,
        }

        (self.results_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        np.savez(
            self.results_dir / "predictions.npz",
            y_test=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
        )

        mis_records = self._build_misclassified_diagnostics(
            X_train_scaled, y_train, X_test_scaled, y_test, y_pred, y_prob, feature_cols
        )
        (self.results_dir / "misclassified.json").write_text(
            json.dumps(mis_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        self._plot_confusion_matrix(cm, acc, f1_macro)
        self._write_error_analysis(y_test, y_pred, cm, metrics, mis_records)

        print(
            f"[{self.model_display_name}] Holdout Acc={acc*100:.2f}% | "
            f"CV Acc={cv_stats['cv_accuracy_mean']*100:.2f}%+-{cv_stats['cv_accuracy_std']*100:.2f}% | "
            f"F1={f1_macro*100:.2f}% | SingleInfer={single_infer_ms:.4f}ms"
        )
        return metrics

    def _build_misclassified_diagnostics(
        self,
        X_train_scaled: np.ndarray,
        y_train: np.ndarray,
        X_test_scaled: np.ndarray,
        y_test: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        feature_cols: list[str],
    ) -> list[dict]:
        """Record actual misclassified test samples with top deviating z-scored features vs true class centroid."""
        centroids: dict[int, np.ndarray] = {}
        for cid in POSE_CLASSES:
            mask = y_train == cid
            if np.any(mask):
                centroids[cid] = np.mean(X_train_scaled[mask], axis=0)
            else:
                centroids[cid] = np.zeros(X_train_scaled.shape[1], dtype=np.float64)

        records: list[dict] = []
        wrong_indices = np.where(y_test != y_pred)[0]
        for idx in wrong_indices:
            t_id = int(y_test[idx])
            p_id = int(y_pred[idx])
            conf = float(np.max(y_prob[idx]))
            diff = X_test_scaled[idx] - centroids[t_id]
            top_feat_indices = np.argsort(np.abs(diff))[::-1][:4]
            top_deviating = [
                {
                    "feature": feature_cols[f_i],
                    "z_diff": round(float(diff[f_i]), 2),
                }
                for f_i in top_feat_indices
            ]
            # Store unscaled 40D palm-frame coords for direct skeleton gallery visualization
            x_unscaled = self.scaler.inverse_transform(X_test_scaled[idx : idx + 1])[0]
            records.append(
                {
                    "test_idx": int(idx),
                    "true_id": t_id,
                    "true_name": POSE_CLASSES[t_id],
                    "pred_id": p_id,
                    "pred_name": POSE_CLASSES[p_id],
                    "confidence": round(conf, 4),
                    "top_deviating_features": top_deviating,
                    "coords_40": [round(float(v), 4) for v in x_unscaled[:40]],
                }
            )
        return records

    def _plot_confusion_matrix(self, cm: np.ndarray, acc: float, f1_macro: float):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [f"{k}: {v.replace('_POSE', '')}" for k, v in POSE_CLASSES.items()]
        fig, ax = plt.subplots(figsize=(10.5, 8.5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        row_sums = cm.sum(axis=1, keepdims=True)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                cnt = int(cm[i, j])
                pct = (100.0 * cnt / row_sums[i, 0]) if row_sums[i, 0] > 0 else 0.0
                txt = f"{cnt}\n({pct:.0f}%)" if cnt > 0 else "0"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    color="white" if cnt > thresh else "black",
                    fontsize=7.5,
                    fontweight="bold" if i == j else "normal",
                )

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(
            f"Confusion Matrix - {self.model_display_name}\n"
            f"(Holdout Acc: {acc*100:.2f}%, Macro F1: {f1_macro*100:.2f}%)",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Gesture Class", fontsize=10)
        ax.set_ylabel("True Gesture Class", fontsize=10)
        plt.tight_layout()
        fig.savefig(self.results_dir / "confusion_matrix.png", dpi=160)
        plt.close(fig)

    def _write_error_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        cm: np.ndarray,
        metrics: dict,
        mis_records: list[dict],
    ):
        mis_pairs: list[tuple[int, int, int]] = []
        n_classes = len(POSE_CLASSES)
        for i in range(n_classes):
            for j in range(n_classes):
                if i != j and cm[i, j] > 0:
                    mis_pairs.append((int(cm[i, j]), i, j))
        mis_pairs.sort(reverse=True)

        total_errors = int(np.sum(y_true != y_pred))
        lines = [
            f"# Phân tích Kết quả & Trường hợp Dự đoán sai - {self.model_display_name}",
            "",
            "## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)",
            f"- **Phương pháp chia dữ liệu:** `{metrics.get('split_method', 'StratifiedGroupKFold')}`",
            f"- **Holdout Accuracy:** `{metrics['accuracy']*100:.2f}%` | **5-Fold Group CV:** `{metrics['cv_accuracy_mean']*100:.2f}% ± {metrics['cv_accuracy_std']*100:.2f}%`",
            f"- **Precision (Macro):** `{metrics['precision_macro']*100:.2f}%` (CV: `{metrics['cv_precision_mean']*100:.2f}%`)",
            f"- **Recall (Macro):** `{metrics['recall_macro']*100:.2f}%` (CV: `{metrics['cv_recall_mean']*100:.2f}%`)",
            f"- **F1-Score (Macro):** `{metrics['f1_macro']*100:.2f}%` (CV: `{metrics['cv_f1_mean']*100:.2f}%`)",
            f"- **Tổng số mẫu kiểm thử:** `{metrics['test_samples']}` mẫu (`{total_errors}` mẫu dự đoán sai)",
            f"- **Độ trễ suy luận đơn khung hình:** `{metrics['single_inference_ms']:.4f} ms/frame`",
            "",
            "## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế",
            "| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |",
            "| :--- | :--- | :--- | :---: | :---: | :--- |",
        ]

        if not mis_pairs:
            lines.append("| - | *Không có mẫu sai* | *-* | **0** | - | Mô hình phân tách 100% tập kiểm thử. |")
        else:
            for rank, (cnt, true_i, pred_j) in enumerate(mis_pairs[:8], start=1):
                pair_recs = [r for r in mis_records if r["true_id"] == true_i and r["pred_id"] == pred_j]
                mean_conf = (
                    f"{100.0 * np.mean([r['confidence'] for r in pair_recs]):.1f}%"
                    if pair_recs
                    else "-"
                )
                feat_counts: dict[str, list[float]] = {}
                for r in pair_recs:
                    for item in r["top_deviating_features"]:
                        feat_counts.setdefault(item["feature"], []).append(item["z_diff"])
                top_f = sorted(feat_counts.items(), key=lambda kv: len(kv[1]), reverse=True)[:2]
                feat_summary = ", ".join(
                    f"`{fname}` ({np.mean(vals):+.2f}σ)" for fname, vals in top_f
                )
                lines.append(
                    f"| {rank} | `{POSE_CLASSES[true_i]}` | `{POSE_CLASSES[pred_j]}` | **{cnt}** | {mean_conf} | {feat_summary} |"
                )

        (self.results_dir / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    def _fast_refit_from_bundled_csv(self, csv_path: Path = DATASET_CSV_PATH) -> bool:
        """Rebuild model and scaler offline from bundled CSV without requiring pandas or matplotlib."""
        csv_path = Path(csv_path)
        if not csv_path.exists():
            return False
        feature_cols = get_feature_names()
        rows_x: list[list[float]] = []
        rows_y: list[int] = []
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "label" not in reader.fieldnames:
                return False
            if not all(col in reader.fieldnames for col in feature_cols):
                return False
            for row in reader:
                rows_x.append([float(row[col]) for col in feature_cols])
                rows_y.append(int(float(row["label"])))
        if not rows_x:
            return False
        X = np.asarray(rows_x, dtype=np.float64)
        y = np.asarray(rows_y, dtype=int)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.model = self.build_estimator()
        self.model.fit(X_scaled, y)
        try:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            with open(self.model_path, "wb") as f:
                pickle.dump(self.model, f)
            with open(self.scaler_path, "wb") as f:
                pickle.dump(self.scaler, f)
        except OSError as exc:
            print(f"[Model] Khong ghi duoc cache '{self.model_key}' ({exc}); giu trong RAM.")
        return True

    def load_trained(self):
        """Load persisted model and scaler from disk, self-healing offline if missing or incompatible."""
        expected_dim = len(get_feature_names())
        needs_rebuild = not self.model_path.exists() or not self.scaler_path.exists()
        if not needs_rebuild:
            try:
                with open(self.model_path, "rb") as f:
                    self.model = pickle.load(f)
                with open(self.scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)
                if getattr(self.scaler, "n_features_in_", expected_dim) != expected_dim:
                    needs_rebuild = True
                else:
                    probe = np.zeros((1, expected_dim), dtype=np.float64)
                    self._predict_probs_batch(self.scaler.transform(probe))
            except Exception as exc:
                print(f"[Model] Incompatible cached weights for '{self.model_key}' ({exc}).")
                needs_rebuild = True

        if needs_rebuild:
            print(f"[Model] Rebuilding compatible '{self.model_key}' weights from bundled dataset...")
            if self._fast_refit_from_bundled_csv(DATASET_CSV_PATH):
                return
            self.train_and_evaluate()

    def predict_proba_vector(self, features: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Predict class ID (0..10), max confidence (0..1), and full probability distribution."""
        if self.model is None or self.scaler is None:
            self.load_trained()
        x = np.asarray(features, dtype=np.float64).reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        probs = self._predict_probs_batch(x_scaled)[0]
        best_idx = int(np.argmax(probs))
        classes = getattr(self.model, "classes_", None)
        pred_id = int(classes[best_idx]) if classes is not None and best_idx < len(classes) else best_idx
        conf = float(probs[best_idx])
        return pred_id, conf, probs

    def predict_pose(self, features: np.ndarray) -> tuple[int, float]:
        """Predict static pose class ID (0..9) and confidence score (0.0..1.0) for a single 66-D feature vector."""
        pred_id, conf, _ = self.predict_proba_vector(features)
        return pred_id, conf
