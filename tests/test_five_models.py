import json
import numpy as np
import pytest

from src.config import DATASET_CSV_PATH, POSE_CLASSES, FEATURE_COUNT
from src.download_dataset import generate_clean_pose_landmarks
from src.features import extract_features, get_feature_names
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

    min_acc = {"nb": 0.84, "dt": 0.90}.get(expected_key, 0.94)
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

    # Check SVM/KNN/LR accurately classify clean canonical poses across all 10 classes
    if expected_key in ("svm", "knn", "lr"):
        correct = 0
        for pid in POSE_CLASSES:
            pts = generate_clean_pose_landmarks(pid)
            p_pred, _ = mod.predict_pose(extract_features(pts))
            if p_pred == pid:
                correct += 1
        assert correct >= 9, f"{expected_key} only got {correct}/10 clean canonical poses"
