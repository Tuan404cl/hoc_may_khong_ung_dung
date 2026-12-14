from pathlib import Path

import cv2
import numpy as np
import pytest

from src.hand_tracker import MediaPipeHandTracker, create_hand_tracker
from src.onnx_hand_tracker import OnnxHandTracker, _generate_palm_anchors


def test_blaze_palm_anchors_shape_and_bounds():
    anchors = _generate_palm_anchors()
    assert anchors.shape == (2016, 2)
    assert anchors.dtype == np.float32
    assert float(anchors.min()) > 0.0
    assert float(anchors.max()) < 1.0
    assert anchors[0, 0] == pytest.approx(0.020833334, abs=1e-6)
    assert anchors[-1, 0] == pytest.approx(0.9583333, abs=1e-6)


def test_onnx_hand_tracker_gpu_detection_and_temporal_tracking():
    palm_dir = Path("data/benchmarks/hagrid_v2_512_test/images/palm")
    sample_imgs = sorted(palm_dir.glob("*.jpg"))
    if not sample_imgs:
        pytest.skip("HaGRID benchmark images not found")

    tracker = OnnxHandTracker(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        require_gpu=True,
    )
    assert "gpu" in tracker.active_backend
    assert tracker.provider_name in ("DmlExecutionProvider", "CUDAExecutionProvider")

    img = cv2.imread(str(sample_imgs[0]))
    assert img is not None

    lms1, out1 = tracker.detect(img.copy(), draw=True)
    assert lms1 is not None and len(lms1) == 21
    assert out1.shape == img.shape
    assert tracker._tracked_palm is not None

    # Second consecutive frame reuses temporal palm tracking (skips Stage 1)
    lms2, _ = tracker.detect(img.copy(), draw=False)
    assert lms2 is not None and len(lms2) == 21
    mean_delta = float(np.mean(np.linalg.norm(np.asarray(lms1) - np.asarray(lms2), axis=1)))
    assert mean_delta < 15.0

    # Blank frame must clear temporal tracking
    blank = np.zeros_like(img)
    lms_blank, _ = tracker.detect(blank, draw=False)
    assert lms_blank is None
    assert tracker._tracked_palm is None
    tracker.close()


def test_create_hand_tracker_cpu_gpu_and_fallback(monkeypatch):
    t_cpu = create_hand_tracker(backend="cpu")
    assert isinstance(t_cpu, MediaPipeHandTracker)
    assert t_cpu.active_backend == "cpu (MediaPipe)"
    t_cpu.close()

    t_gpu = create_hand_tracker(backend="gpu")
    assert isinstance(t_gpu, OnnxHandTracker)
    assert "gpu" in t_gpu.active_backend
    t_gpu.close()

    # Force OnnxHandTracker failure to verify graceful CPU fallback
    import src.onnx_hand_tracker as oht

    def _boom(**kwargs):
        raise RuntimeError("Simulated GPU error")

    monkeypatch.setattr(oht, "OnnxHandTracker", _boom)
    t_fb = create_hand_tracker(backend="gpu")
    assert isinstance(t_fb, MediaPipeHandTracker)
    t_fb.close()
