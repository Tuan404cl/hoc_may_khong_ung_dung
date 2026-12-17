from pathlib import Path

import cv2
import numpy as np
import pytest

from src.controller import VirtualMouseController
from src.features import compute_3d_pinch_metrics, euclidean_distance_3d
from src.hand_tracker import MediaPipeHandTracker
from src.onnx_hand_tracker import OnnxHandTracker
from src.smoothing import LandmarkOneEuroSmoother
from tests.test_controller import feed_pose, make_middle_ok_hand, make_ok_pinch_hand
from tests.test_features import make_base_hand, set_finger_extended


def _to_3d(pts_2d, z_overrides: dict[int, float] | None = None) -> list[tuple[float, float, float]]:
    ov = z_overrides or {}
    return [(float(x), float(y), float(ov.get(i, 0.0))) for i, (x, y) in enumerate(pts_2d)]


def _to_world_m(pts_2d, z_overrides: dict[int, float] | None = None) -> list[tuple[float, float, float]]:
    """Convert pixel template (~50 px palm_ref) to realistic metric world space (~0.095 m palm_ref)."""
    ox, oy = pts_2d[0]
    palm_px = max(float(np.hypot(pts_2d[9][0] - ox, pts_2d[9][1] - oy)), 1.0)
    scale_m = 0.095 / palm_px
    ov = z_overrides or {}
    return [
        (float((x - ox) * scale_m), float((y - oy) * scale_m), float(ov.get(i, 0.0)))
        for i, (x, y) in enumerate(pts_2d)
    ]


def test_landmark_one_euro_smoother_reduces_jitter_in_2d_3d_and_world():
    rng = np.random.default_rng(123)
    base_2d = np.asarray(make_base_hand(320.0, 240.0), dtype=np.float64)
    base_3d = np.column_stack([base_2d, np.zeros(21, dtype=np.float64)])
    base_world = np.asarray(_to_world_m(make_base_hand(320.0, 240.0)), dtype=np.float64)

    for base, noise_std in ((base_2d, 2.2), (base_3d, 2.2), (base_world, 0.0035)):
        smoother = LandmarkOneEuroSmoother()
        raw_seq = []
        filt_seq = []
        for k in range(60):
            noisy = base + rng.normal(0.0, noise_std, size=base.shape)
            raw_seq.append(noisy)
            filt = np.asarray(smoother.update(noisy, now=k / 30.0), dtype=np.float64)
            filt_seq.append(filt)

        raw_arr = np.asarray(raw_seq[15:])
        filt_arr = np.asarray(filt_seq[15:])
        raw_jitter = float(np.std(np.diff(raw_arr, axis=0)))
        filt_jitter = float(np.std(np.diff(filt_arr, axis=0)))
        assert filt_jitter < raw_jitter * 0.45


def test_landmark_one_euro_smoother_fast_step_gap_jump_and_toggle():
    smoother = LandmarkOneEuroSmoother()
    pts_a = _to_3d(make_base_hand(200.0, 200.0))
    pts_b = _to_3d(make_base_hand(260.0, 200.0))  # ~1.2x palm_ref shift -> smooths without snap reset

    out0 = smoother.update(pts_a, now=1.0)
    assert np.allclose(out0, pts_a)

    # Fast deliberate move over several frames tracks closely without heavy lag
    out = out0
    for step in range(1, 6):
        interp = [
            (
                pts_a[i][0] + (pts_b[i][0] - pts_a[i][0]) * (step / 5.0),
                pts_a[i][1] + (pts_b[i][1] - pts_a[i][1]) * (step / 5.0),
                0.0,
            )
            for i in range(21)
        ]
        out = smoother.update(interp, now=1.0 + step * (1.0 / 30.0))
    assert abs(out[8][0] - pts_b[8][0]) < 12.0

    # Time gap > max_gap_sec triggers exact snap reset
    pts_c = _to_3d(make_base_hand(420.0, 320.0))
    out_gap = smoother.update(pts_c, now=2.0)
    assert np.allclose(out_gap, pts_c)

    # Large centroid jump (> snap_jump_ratio * palm_ref) triggers exact snap reset
    pts_jump = _to_3d(make_base_hand(620.0, 320.0))
    out_jump = smoother.update(pts_jump, now=2.03)
    assert np.allclose(out_jump, pts_jump)

    # Disabled passthrough returns exact input coordinates
    smoother.set_enabled(False)
    pts_raw = _to_3d(make_base_hand(150.0, 180.0))
    assert np.allclose(smoother.update(pts_raw, now=2.06), pts_raw)


def test_compute_3d_pinch_metrics_prefers_world_and_falls_back():
    assert compute_3d_pinch_metrics(None, None) is None

    pts_ok = make_ok_pinch_hand(320.0, 240.0)
    lms_3d = _to_3d(pts_ok, {4: 0.0, 8: -45.0})  # large Z separation in image_3d
    world_lms = _to_world_m(pts_ok, {4: 0.0, 8: 0.002})  # true 3D pinch in world_3d

    # Prefers world_landmarks when both are supplied
    metrics_world = compute_3d_pinch_metrics(landmarks_3d=lms_3d, world_landmarks=world_lms)
    assert metrics_world is not None
    assert metrics_world["source"] == "world_3d"
    assert metrics_world["pinch_index_mm"] is not None and metrics_world["pinch_index_mm"] < 20.0
    assert metrics_world["pinch_index_3d_ratio"] < 0.25

    # Falls back cleanly to landmarks_3d when world_landmarks is None
    metrics_img = compute_3d_pinch_metrics(landmarks_3d=lms_3d, world_landmarks=None)
    assert metrics_img is not None
    assert metrics_img["source"] == "image_3d"
    assert metrics_img["pinch_index_mm"] is None
    assert metrics_img["pinch_index_z_ratio"] > 0.7
    assert euclidean_distance_3d((0.0, 0.0, 0.0), (3.0, 4.0, 12.0)) == pytest.approx(13.0)


def test_controller_3d_depth_guard_blocks_2d_occluded_pinch_and_freeze():
    # 1. Class 1 (Index Pinch): true 3D pinch clicks; 2D-occluded pinch with large Z gap is blocked
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, time_fn=lambda: clock[0], enable_depth_guard=True)
    ok_2d = make_ok_pinch_hand(320.0, 240.0)

    # False 2D overlap (thumb & index separated by 0.06 m along Z vs 0.095 m palm_ref -> ~0.63 > 0.42)
    false_world = _to_world_m(ok_2d, {4: 0.03, 8: -0.03})
    for _ in range(3):
        clock[0] += 0.02
        res = ctrl.process_frame(pose_id=1, landmarks_px=ok_2d, confidence=0.95, world_landmarks=false_world)
    assert res["action"] == "PINCH_GUARDED"
    assert res["pinch_guarded"] is True
    assert res["depth_guarded"] is True
    assert ctrl.pinch_active is False

    # True 3D pinch passes guard cleanly
    true_world = _to_world_m(ok_2d, {4: 0.0, 8: 0.002})
    clock[0] += 0.02
    res_true = ctrl.process_frame(pose_id=1, landmarks_px=ok_2d, confidence=0.95, world_landmarks=true_world)
    assert res_true["action"] == "PINCH_HOLDING"
    assert res_true["depth_guarded"] is False
    assert ctrl.pinch_active is True

    # 2. Class 2 (Middle Pinch): 2D-occluded middle pinch is blocked when Z gap is large
    ctrl.reset_states()
    mid_2d = make_middle_ok_hand(320.0, 240.0)
    false_mid_world = _to_world_m(mid_2d, {4: 0.03, 12: -0.03})
    for _ in range(3):
        clock[0] += 0.02
        res_mid = ctrl.process_frame(pose_id=2, landmarks_px=mid_2d, confidence=0.95, world_landmarks=false_mid_world)
    assert res_mid["action"] == "PINCH_GUARDED"
    assert res_mid["pinch_guarded"] is True
    assert res_mid["depth_guarded"] is True
    assert ctrl.right_click_latched is False

    # 3. Class 0 (POINT_POSE): 2D-occluded pinch-approach does NOT freeze cursor when Z separation is large
    ctrl.reset_states()
    pt_2d = make_base_hand(320.0, 240.0)
    set_finger_extended(pt_2d, 1, True)
    pt_2d[4] = (297.0, 175.0)
    pt_2d[8] = (295.0, 170.0)  # small 2D gap (< 0.45 * palm_ref)
    pt_false_world = _to_world_m(pt_2d, {4: 0.03, 8: -0.03})
    for _ in range(3):
        clock[0] += 0.02
        res_pt = ctrl.process_frame(pose_id=0, landmarks_px=pt_2d, confidence=0.95, world_landmarks=pt_false_world)
    assert res_pt["action"] == "CURSOR_MOVE"
    assert res_pt["pinch_frozen"] is False

    # 4. Disabling depth guard restores pure-2D pinch acceptance
    ctrl.set_depth_guard(False)
    for _ in range(3):
        clock[0] += 0.02
        res_off = ctrl.process_frame(pose_id=1, landmarks_px=ok_2d, confidence=0.95, world_landmarks=false_world)
    assert res_off["action"] == "PINCH_HOLDING"
    assert res_off["depth_guarded"] is False


def test_trackers_populate_and_clear_3d_and_world_landmarks():
    palm_dir = Path("data/benchmarks/hagrid_v2_512_test/images/palm")
    sample_imgs = sorted(palm_dir.glob("*.jpg"))
    if not sample_imgs:
        pytest.skip("HaGRID benchmark images not found")

    img = cv2.imread(str(sample_imgs[0]))
    assert img is not None
    blank = np.zeros_like(img)

    # CPU MediaPipe tracker
    mp_tracker = MediaPipeHandTracker(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    lms, _ = mp_tracker.detect(img.copy(), draw=False)
    assert lms is not None and len(lms) == 21
    assert mp_tracker.last_landmarks_3d is not None and len(mp_tracker.last_landmarks_3d) == 21
    assert len(mp_tracker.last_landmarks_3d[0]) == 3
    assert mp_tracker.last_world_landmarks is not None and len(mp_tracker.last_world_landmarks) == 21
    palm_m = euclidean_distance_3d(mp_tracker.last_world_landmarks[0], mp_tracker.last_world_landmarks[9])
    assert 0.04 <= palm_m <= 0.20

    mp_tracker.detect(blank, draw=False)
    assert mp_tracker.last_landmarks_3d is None
    assert mp_tracker.last_world_landmarks is None
    mp_tracker.close()

    # GPU ONNX tracker (if GPU provider available)
    try:
        onnx_tracker = OnnxHandTracker(min_detection_confidence=0.5, min_tracking_confidence=0.5, require_gpu=True)
    except RuntimeError:
        pytest.skip("ONNX GPU ExecutionProvider not available")

    olms, _ = onnx_tracker.detect(img.copy(), draw=False)
    assert olms is not None and len(olms) == 21
    assert onnx_tracker.last_landmarks_3d is not None and len(onnx_tracker.last_landmarks_3d) == 21
    assert len(onnx_tracker.last_landmarks_3d[0]) == 3
    assert onnx_tracker.last_world_landmarks is not None and len(onnx_tracker.last_world_landmarks) == 21
    opalm_m = euclidean_distance_3d(onnx_tracker.last_world_landmarks[0], onnx_tracker.last_world_landmarks[9])
    assert 0.04 <= opalm_m <= 0.20

    onnx_tracker.detect(blank, draw=False)
    assert onnx_tracker.last_landmarks_3d is None
    assert onnx_tracker.last_world_landmarks is None
    onnx_tracker.close()


def test_mediapipe_cpu_preserves_aspect_ratio():
    mp_tracker = MediaPipeHandTracker(inference_width=256, inference_height=256)
    assert mp_tracker._compute_inference_dims(640, 480) == (341, 256)
    mp_tracker.set_inference_size(192)
    assert mp_tracker._compute_inference_dims(640, 480) == (256, 192)
    assert mp_tracker._compute_inference_dims(256, 192) == (256, 192)
    mp_tracker.close()


def test_landmark_smoother_survives_wrist_collapse():
    smoother = LandmarkOneEuroSmoother()
    pts = _to_3d(make_base_hand(320.0, 240.0))
    smoother.update(pts, now=1.0)

    # Collapse LM0 (wrist) upward toward LM9 (middle MCP) while hand stays still
    collapsed = list(pts)
    collapsed[0] = (pts[9][0], pts[9][1] - 2.0, 0.0)
    out = smoother.update(collapsed, now=1.0 + 1.0 / 30.0)
    # Knuckle width keeps palm_ref stable and anchor centered so no false snap reset occurs
    assert abs(out[8][0] - pts[8][0]) < 1.0
    assert abs(out[0][1] - pts[0][1]) < abs(collapsed[0][1] - pts[0][1])


def test_onnx_hand_tracker_wrist_cut_continuity_and_border_roi():
    one_dir = Path("data/benchmarks/hagrid_v2_512_test/images/one")
    sample_imgs = sorted(one_dir.glob("*.jpg"))
    if not sample_imgs:
        pytest.skip("HaGRID 'one' benchmark images not found")

    try:
        tracker = OnnxHandTracker(require_gpu=True, enable_landmark_smoothing=True)
    except RuntimeError:
        pytest.skip("ONNX GPU ExecutionProvider not available")

    img = cv2.imread(str(sample_imgs[0]))
    assert img is not None
    lms_init, _ = tracker.detect(img.copy(), draw=False)
    if lms_init is None:
        tracker.close()
        pytest.skip("Sample hand not detected on full image")

    pts = np.asarray(lms_init)
    bh = max(float(pts[:, 1].max() - pts[:, 1].min()), 40.0)
    scale = 240.0 / bh
    big = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
    pts_s = pts * scale
    cx = int(np.mean(pts_s[:, 0]))
    wy = int(pts_s[0, 1])

    def _grab(y_wrist_target: int) -> np.ndarray:
        x0 = max(0, min(big.shape[1] - 640, cx - 320))
        y0 = max(0, min(big.shape[0] - 480, wy - y_wrist_target))
        crop = big[y0 : y0 + 480, x0 : x0 + 640]
        return crop if crop.shape[:2] == (480, 640) else cv2.resize(crop, (640, 480))

    f_full = _grab(410)
    f_cut = _grab(505)  # Wrist ~25px below bottom border
    tracker.detect(f_full.copy(), draw=False)

    rng = np.random.default_rng(7)
    cut_outputs = []
    for _ in range(12):
        dx, dy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
        jittered = cv2.warpAffine(f_cut, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 480))
        lms_cut, _ = tracker.detect(jittered, draw=False)
        cut_outputs.append(lms_cut)
    tracker.close()

    det_count = sum(x is not None for x in cut_outputs)
    assert det_count >= int(0.9 * len(cut_outputs))
    jumps = [
        float(np.mean(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)))
        for a, b in zip(cut_outputs, cut_outputs[1:])
        if a is not None and b is not None
    ]
    assert jumps and float(np.mean(jumps)) < 10.0

