import json
import subprocess
import sys
import numpy as np
import pytest

from src.config import DATASET_CSV_PATH, POSE_CLASSES, FEATURE_COUNT
from src.download_dataset import generate_clean_pose_landmarks
from src.features import compute_palm_basis, extract_features, get_feature_names
from src.models.knn_model import KNNModelModule
from src.models.decision_tree_model import DecisionTreeModelModule
from src.models.naive_bayes_model import NaiveBayesModelModule
from src.models.logistic_regression_model import LogisticRegressionModelModule
from src.models.svm_model import SVMModelModule


@pytest.mark.parametrize(
    "module_cls,expected_key",
    [
        (KNNModelModule, "knn"),
        (DecisionTreeModelModule, "dt"),
        (NaiveBayesModelModule, "nb"),
        (LogisticRegressionModelModule, "lr"),
        (SVMModelModule, "svm"),
    ],
)
def test_independent_model_module_train_evaluate_and_predict(module_cls, expected_key, tmp_path):
    mod = module_cls(model_dir=tmp_path / "models", results_dir=tmp_path / "results")
    assert mod.model_key == expected_key

    metrics = mod.train_and_evaluate(csv_path=DATASET_CSV_PATH, run_cv=True)
    assert metrics["feature_count"] == FEATURE_COUNT
    assert "StratifiedGroupKFold" in metrics["split_method"]
    assert "cv_accuracy_mean" in metrics
    assert "cv_accuracy_std" in metrics
    assert "single_inference_ms" in metrics
    assert "confusion_matrix" in metrics

    # Thresholds for unfiltered 11-class HaGRIDv2 user-independent Group-CV & Holdout
    min_acc = {"nb": 0.80, "dt": 0.85}.get(expected_key, 0.90)
    assert metrics["accuracy"] >= min_acc
    assert metrics["cv_accuracy_mean"] >= min_acc
    assert len(metrics["confusion_matrix"]) == len(POSE_CLASSES)

    # Check saved artifacts for this independent module
    assert (tmp_path / "models" / f"{expected_key}_model.pkl").exists()
    assert (tmp_path / "results" / expected_key / "metrics.json").exists()
    assert (tmp_path / "results" / expected_key / "confusion_matrix.png").exists()
    assert (tmp_path / "results" / expected_key / "error_analysis.md").exists()
    assert (tmp_path / "results" / expected_key / "misclassified.json").exists()
    assert (tmp_path / "results" / expected_key / "predictions.npz").exists()

    # Check probability vector and independent inference
    dummy_features = np.zeros(len(get_feature_names()), dtype=np.float64)
    assert len(dummy_features) == 66
    pred_label, confidence, probs = mod.predict_proba_vector(dummy_features)
    assert pred_label in POSE_CLASSES
    assert 0.0 <= confidence <= 1.0
    assert pytest.approx(float(np.sum(probs)), abs=1e-4) == 1.0

    # Check SVM/KNN/LR accurately classify clean canonical control poses (0..9)
    if expected_key in ("svm", "knn", "lr"):
        correct = 0
        for pid in range(10):
            pts = generate_clean_pose_landmarks(pid)
            p_pred, _ = mod.predict_pose(extract_features(pts))
            if p_pred == pid:
                correct += 1
        assert correct >= 9, f"{expected_key} only got {correct}/10 clean canonical poses"

    # Check LR/SVM classify canonical & 3/4-yaw tilted OK-sign (Class 1) and Middle-OK (Class 2) (>=0.60)
    if expected_key in ("lr", "svm"):
        for yaw_u, pu, pv in ((1.0, 0.22, 0.30), (0.76, 0.30, 0.24), (0.72, 0.34, 0.18)):
            pts = [list(p) for p in generate_clean_pose_landmarks(1)]
            (ux, uy), (vx, vy), _ = compute_palm_basis(pts)
            wx, wy = pts[0]
            for k in range(1, 21):
                dx, dy = pts[k][0] - wx, pts[k][1] - wy
                p_u, p_v = dx * ux + dy * uy, dx * vx + dy * vy
                pts[k] = [wx + p_u * yaw_u * ux + p_v * vx, wy + p_u * yaw_u * uy + p_v * vy]
            (ux, uy), (vx, vy), palm = compute_palm_basis(pts)
            px = pts[5][0] + pu * palm * ux + pv * palm * vx
            py = pts[5][1] + pu * palm * uy + pv * palm * vy
            pts[6] = [pts[5][0] + 0.16 * palm * ux + 0.36 * palm * vx, pts[5][1] + 0.16 * palm * uy + 0.36 * palm * vy]
            pts[8] = [px - 0.02 * palm * ux + 0.03 * palm * vx, py - 0.02 * palm * uy + 0.03 * palm * vy]
            pts[7] = [
                0.45 * pts[6][0] + 0.55 * pts[8][0] + 0.10 * palm * ux + 0.08 * palm * vx,
                0.45 * pts[6][1] + 0.55 * pts[8][1] + 0.10 * palm * uy + 0.08 * palm * vy,
            ]
            pts[2] = [pts[1][0] + 0.22 * palm * ux + 0.24 * palm * vx, pts[1][1] + 0.22 * palm * uy + 0.24 * palm * vy]
            pts[4] = [px + 0.02 * palm * ux - 0.03 * palm * vx, py + 0.02 * palm * uy - 0.03 * palm * vy]
            pts[3] = [0.48 * pts[2][0] + 0.52 * pts[4][0] - 0.06 * palm * vx, 0.48 * pts[2][1] + 0.52 * pts[4][1] - 0.06 * palm * vy]
            p_yaw, conf_yaw = mod.predict_pose(extract_features([(float(a), float(b)) for a, b in pts]))
            assert p_yaw == 1, f"{expected_key} misclassified 3/4-yaw OK-pinch as {p_yaw}"
            assert conf_yaw >= 0.60, f"{expected_key} low confidence {conf_yaw:.3f} on 3/4-yaw OK-pinch"

        pts_c2 = generate_clean_pose_landmarks(2)
        p_c2, conf_c2 = mod.predict_pose(extract_features(pts_c2))
        assert p_c2 == 2, f"{expected_key} misclassified canonical Middle-OK as {p_c2}"
        assert conf_c2 >= 0.60, f"{expected_key} low confidence {conf_c2:.3f} on canonical Middle-OK"


def test_load_trained_self_heals_corrupt_weights(tmp_path):
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "lr_model.pkl").write_bytes(b"corrupt-pickle-bytes")
    (model_dir / "lr_scaler.pkl").write_bytes(b"corrupt-scaler-bytes")

    mod = LogisticRegressionModelModule(model_dir=model_dir, results_dir=results_dir)
    mod.load_trained()

    assert mod.model is not None
    assert mod.scaler is not None
    pred_id, conf, probs = mod.predict_proba_vector(np.zeros(FEATURE_COUNT, dtype=np.float64))
    assert pred_id in POSE_CLASSES
    assert 0.0 <= conf <= 1.0
    assert pytest.approx(float(np.sum(probs)), abs=1e-4) == 1.0


def test_runtime_import_does_not_require_matplotlib_or_pandas(tmp_path):
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name in ('matplotlib', 'pandas') or name.startswith(('matplotlib.', 'pandas.')):\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import src.models.base_evaluator, src.virtual_mouse\n"
        "from src.models.logistic_regression_model import LogisticRegressionModelModule\n"
        f"m = LogisticRegressionModelModule(model_dir=Path({str(tmp_path)!r}), results_dir=Path({str(tmp_path)!r}))\n"
        "m.load_trained()\n"
        "assert 'matplotlib' not in sys.modules and 'pandas' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr: {res.stderr}"
