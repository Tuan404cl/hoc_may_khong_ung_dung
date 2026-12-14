import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATASET_CSV_PATH
from src.features import get_feature_names
from src.models import get_model_module


def test_knn_fast_gemv_exact_parity_with_sklearn():
    if not Path(DATASET_CSV_PATH).exists():
        pytest.skip("Dataset CSV not found")

    df = pd.read_csv(DATASET_CSV_PATH)
    X = df[get_feature_names()].to_numpy(dtype=np.float64)
    sample_idx = np.linspace(0, len(X) - 1, 100, dtype=int)

    knn = get_model_module("knn")
    knn.load_trained()

    max_diff = 0.0
    mismatches = 0
    for idx in sample_idx:
        feat = X[idx]
        x_scaled = knn.scaler.transform(feat.reshape(1, -1))
        sk_id = int(knn.model.predict(x_scaled)[0])
        sk_probs = knn.model.predict_proba(x_scaled)[0]

        fast_id, fast_conf, fast_probs = knn.predict_proba_vector(feat)
        if fast_id != sk_id:
            mismatches += 1
        max_diff = max(max_diff, float(np.max(np.abs(fast_probs - sk_probs))))
        assert fast_conf == pytest.approx(float(np.max(fast_probs)), abs=1e-9)

    assert mismatches == 0
    assert max_diff < 1e-6


def test_knn_fast_gemv_low_cpu_latency():
    knn = get_model_module("knn")
    knn.load_trained()
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=66).astype(np.float64)

    for _ in range(15):
        knn.predict_pose(x)

    n = 150
    t_cpu0 = time.process_time()
    for _ in range(n):
        knn.predict_pose(x)
    cpu_ms = (time.process_time() - t_cpu0) * 1000.0 / n
    assert cpu_ms < 4.0
