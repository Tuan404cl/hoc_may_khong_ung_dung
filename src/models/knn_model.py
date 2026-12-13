"""Independent Module 1: K-Nearest Neighbors (KNN) Gesture Classifier."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.models.base_evaluator import BaseGestureModelModule


class KNNModelModule(BaseGestureModelModule):
    model_key = "knn"
    model_display_name = "K-Nearest Neighbors (KNN, k=7)"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fast_cache: dict | None = None
        self._fast_cache_key: tuple[int, int] | None = None

    def build_estimator(self):
        return KNeighborsClassifier(n_neighbors=7, weights="distance", metric="minkowski", p=2)

    def load_trained(self):
        super().load_trained()
        self._build_fast_cache()

    def _build_fast_cache(self):
        self._fast_cache = None
        self._fast_cache_key = None
        if self.model is None or self.scaler is None:
            return
        if not hasattr(self.model, "_fit_X") or not hasattr(self.model, "_y"):
            return
        if getattr(self.model, "metric", None) != "minkowski" or getattr(self.model, "p", None) != 2:
            return
        X_f64 = np.ascontiguousarray(self.model._fit_X, dtype=np.float64)
        if X_f64.ndim != 2 or len(X_f64) == 0:
            return
        X_f32 = np.ascontiguousarray(X_f64, dtype=np.float32)
        mean = np.asarray(self.scaler.mean_, dtype=np.float64)
        scale = np.where(self.scaler.scale_ == 0.0, 1.0, self.scaler.scale_).astype(np.float64)
        self._fast_cache = {
            "X_f64": X_f64,
            "X_f32": X_f32,
            "X_norm2_f32": np.sum(X_f32 * X_f32, axis=1),
            "y_idx": np.asarray(self.model._y, dtype=np.int64),
            "classes": np.asarray(self.model.classes_, dtype=np.int64),
            "k": int(self.model.n_neighbors),
            "weights": str(self.model.weights),
            "mean": mean,
            "inv_scale": 1.0 / scale,
        }
        self._fast_cache_key = (id(self.model), id(self.scaler))

    def predict_proba_vector(self, features: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Fast single-frame KNN inference via float32 GEMV candidate shortlist + exact float64 rerank."""
        if self.model is None or self.scaler is None:
            self.load_trained()
        if self._fast_cache is None or self._fast_cache_key != (id(self.model), id(self.scaler)):
            self._build_fast_cache()
        c = self._fast_cache
        if c is None:
            return super().predict_proba_vector(features)

        x_f64 = (np.asarray(features, dtype=np.float64).reshape(-1) - c["mean"]) * c["inv_scale"]
        n_train = len(c["X_f32"])
        k = min(c["k"], n_train)
        shortlist_m = min(max(k * 8, 64), n_train)

        if shortlist_m < n_train:
            x_f32 = x_f64.astype(np.float32)
            d2_approx = c["X_norm2_f32"] + float(np.dot(x_f32, x_f32)) - 2.0 * (c["X_f32"] @ x_f32)
            cand_idx = np.argpartition(d2_approx, shortlist_m - 1)[:shortlist_m]
        else:
            cand_idx = np.arange(n_train, dtype=np.int64)

        diff = c["X_f64"][cand_idx] - x_f64
        d2_exact = np.sum(diff * diff, axis=1)
        if len(cand_idx) > k:
            local_k = np.argpartition(d2_exact, k - 1)[:k]
        else:
            local_k = np.arange(len(cand_idx), dtype=np.int64)

        # Deterministic sort by (d2_exact, original train index) matching sklearn
        order = np.lexsort((cand_idx[local_k], d2_exact[local_k]))
        top_cand = cand_idx[local_k[order]]
        d_exact = np.sqrt(np.maximum(d2_exact[local_k[order]], 0.0))

        if c["weights"] == "distance":
            zero_mask = d_exact == 0.0
            if np.any(zero_mask):
                w = zero_mask.astype(np.float64)
            else:
                w = 1.0 / d_exact
        else:
            w = np.ones(k, dtype=np.float64)

        n_classes = len(c["classes"])
        probs = np.bincount(c["y_idx"][top_cand], weights=w, minlength=n_classes).astype(np.float64)
        total_w = float(probs.sum())
        if total_w > 0.0:
            probs /= total_w
        else:
            probs[:] = 1.0 / max(n_classes, 1)

        best_idx = int(np.argmax(probs))
        pred_id = int(c["classes"][best_idx])
        conf = float(probs[best_idx])
        return pred_id, conf, probs


if __name__ == "__main__":
    module = KNNModelModule()
    module.train_and_evaluate()
