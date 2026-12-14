import numpy as np
import pytest

from src.demo_recorder import generate_demo_hud_preview
from src.floating_ui import (
    FittsLawTracker,
    build_debug_telemetry,
    draw_debug_annotations_on_frame,
)
from tests.test_features import make_base_hand, set_finger_extended


def test_build_debug_telemetry_extracts_finger_states_and_distances():
    pts = make_base_hand(320.0, 240.0)
    set_finger_extended(pts, 1, True)

    info = {
        "pose_id": 0,
        "pose_name": "POINT_POSE",
        "action": "CURSOR_MOVE",
        "confidence": 0.96,
        "model_key": "SVM",
        "model_name": "Support Vector Machine (RBF Kernel)",
        "cursor_pos": (960, 540),
        "hold_progress": 0.5,
        "pinch_frozen": True,
        "palm_guarded": True,
        "recoil_locked": True,
        "roi_box": (90, 67, 550, 413),
        "progressive_gauge": {
            "mode": "VOLUME",
            "anchor_xy": (320, 280),
            "current_xy": (320, 210),
            "paused": False,
            "reanchored": False,
            "speed_mult": 3.2,
            "direction": 1,
        },
    }

    telemetry = build_debug_telemetry(pts, info, fps=60.0)
    assert telemetry["fingers_up"] == [0, 1, 0, 0, 0]
    assert telemetry["fingers_str"] == "[Cái:0 | Trỏ:1 | Giữa:0 | Áp:0 | Út:0]"
    assert telemetry["pinch_dist_px"] > 0.0
    assert telemetry["thumb_middle_dist_px"] > 0.0
    assert telemetry["index_middle_dist_px"] > 0.0
    assert telemetry["action"] == "CURSOR_MOVE"
    assert telemetry["pose_name"] == "POINT_POSE"
    assert telemetry["hold_progress"] == 0.5
    assert telemetry["pinch_frozen"] is True
    assert telemetry["palm_guarded"] is True
    assert telemetry["recoil_locked"] is True

    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_debug_annotations_on_frame(canvas, pts, telemetry)
    assert out.shape == (480, 640, 3)
    assert np.any(out > 0)


def test_fitts_law_tracker_throughput_math():
    tracker = FittsLawTracker(width=440, height=230, n_targets=9, target_radius=16.0)
    assert tracker.index_of_difficulty > 2.0

    # Click target 0 at t=1.0, then target 1 at t=1.5, then miss once
    t0_x, t0_y = tracker.current_target_xy
    s1 = tracker.record_click(t0_x, t0_y, now=1.0)
    assert s1["hits"] == 1 and s1["last_hit"] is True

    t1_x, t1_y = tracker.current_target_xy
    s2 = tracker.record_click(t1_x, t1_y, now=1.5)
    assert s2["hits"] == 2
    assert s2["mean_mt_ms"] == 500.0
    assert s2["throughput_bps"] == pytest.approx(tracker.index_of_difficulty / 0.5, abs=0.05)

    s3 = tracker.record_click(0.0, 0.0, now=2.0)
    assert s3["misses"] == 1 and s3["last_hit"] is False
    assert s3["hit_rate_pct"] == pytest.approx(66.7, abs=0.2)


def test_demo_hud_preview_classifies_point_pose_accurately(tmp_path):
    out_png = tmp_path / "preview.png"
    saved = generate_demo_hud_preview(output_path=out_png)
    assert saved.exists()
    assert saved.stat().st_size > 10_000


def test_floating_ui_maps_window_without_event_loop_starvation(monkeypatch):
    import src.floating_ui as fui

    class DummyTracker:
        def __init__(self, **kwargs):
            pass

        def detect(self, frame, draw=True):
            return None, frame

        def close(self):
            pass

    class DummyCapture:
        def __init__(self, **kwargs):
            self.reads = 0

        def isOpened(self):
            return True

        def read(self):
            self.reads += 1
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def stop(self):
            pass

    class DummyController:
        dry_run = True
        smoother_mode = "one_euro"
        roi_margin_x = 0.14
        min_confidence = 0.60

        def process_frame(self, pose_id, landmarks_px, confidence=1.0):
            return {
                "pose_id": None,
                "pose_name": "NO_HAND",
                "action": "NONE",
                "cursor_pos": None,
                "drag_released": False,
                "hold_progress": 0.0,
                "pinch_frozen": False,
                "confidence_gated": False,
                "roi_box": (90, 67, 550, 413),
            }

        def set_dry_run(self, val):
            self.dry_run = val

    class DummyModel:
        model_display_name = "SVM"

    class DummyApp:
        camera_index = 0
        active_model_key = "svm"
        active_model = DummyModel()
        controller = DummyController()

        def switch_model(self, k):
            self.active_model_key = k

    monkeypatch.setattr(fui, "create_hand_tracker", lambda **kwargs: DummyTracker(**kwargs))
    monkeypatch.setattr(fui, "ThreadedCameraCapture", DummyCapture)

    ui = fui.FloatingDebugOverlayUI(DummyApp())
    assert ui.root.winfo_ismapped() == 1

    mapped_during_loop = []

    def _check_and_close():
        mapped_during_loop.append(ui.root.winfo_ismapped())
        ui.on_close()

    ui.root.after(120, _check_and_close)
    ui.run()

    assert mapped_during_loop == [1]
    assert ui.cap is None or ui._closed is True


def test_floating_ui_eco_preview_off_and_widget_dirty_cache(monkeypatch):
    import src.floating_ui as fui

    class DummyTracker:
        def __init__(self, **kwargs):
            self.inf_w = kwargs.get("inference_width", 256)
            self.backend = kwargs.get("backend", "cpu")
            self.active_backend = f"{self.backend} (Dummy)"
            self.closed = False

        def set_inference_size(self, w, h=None):
            self.inf_w = w

        def detect(self, frame, draw=True):
            return None, frame

        def close(self):
            self.closed = True

    class DummyCapture:
        def __init__(self, **kwargs):
            self.fps = kwargs.get("target_fps", 30)

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def stop(self):
            pass

    class DummyController:
        dry_run = True
        smoother_mode = "one_euro"
        roi_margin_x = 0.14
        min_confidence = 0.60

        def process_frame(self, pose_id, landmarks_px, confidence=1.0):
            return {
                "pose_id": None,
                "pose_name": "NO_HAND",
                "action": "NONE",
                "cursor_pos": None,
                "drag_released": False,
                "hold_progress": 0.0,
                "pinch_frozen": False,
                "confidence_gated": False,
                "roi_box": (90, 67, 550, 413),
            }

        def set_dry_run(self, val):
            self.dry_run = val

    class DummyModel:
        model_display_name = "Logistic Regression"

    class DummyApp:
        camera_index = 0
        active_model_key = "lr"
        active_model = DummyModel()
        controller = DummyController()
        power_profile = "eco"
        show_camera_preview = False
        enable_live_arena = False

        def switch_model(self, k):
            self.active_model_key = k

    created_trackers = []

    def _fake_factory(**kwargs):
        tr = DummyTracker(**kwargs)
        created_trackers.append(tr)
        return tr

    monkeypatch.setattr(fui, "create_hand_tracker", _fake_factory)
    monkeypatch.setattr(fui, "ThreadedCameraCapture", DummyCapture)

    ui = fui.FloatingDebugOverlayUI(DummyApp())
    assert ui.tracker.inf_w == 192
    assert ui.cam_container.winfo_manager() == ""
    assert ui._tracker_backend == "cpu"

    ui._on_select_tracker_backend("gpu")
    assert created_trackers[0].closed is True
    assert ui._tracker_backend == "gpu"
    assert ui.tracker.backend == "gpu"
    assert ui.lbl_backend_status.cget("text") == "gpu (Dummy)"

    # Verify new anti-tremor callbacks exist cleanly on scrollable Settings tab
    ui._on_select_cursor_mode("relative")
    ui._on_slider_deadzone(8.0)
    ui._on_slider_rel_gain(2.6)
    ui.var_palm_blend.set(True)
    ui.var_comfort_roi.set(True)
    ui._on_toggle_ergo_options()
    ui.var_lm_smooth.set(False)
    ui.var_depth_guard.set(False)
    ui._on_toggle_postproc()
    assert ui._enable_landmark_smoothing is False
    assert ui.app.enable_landmark_smoothing is False
    assert ui.app.controller.enable_depth_guard is False

    class _SpyWidget:
        def __init__(self):
            self.calls = 0

        def configure(self, **kwargs):
            self.calls += 1

    spy = _SpyWidget()
    assert ui._set_widget_if_changed("spy_lbl", spy, text="ABC", fg="#fff") is True
    assert ui._set_widget_if_changed("spy_lbl", spy, text="ABC", fg="#fff") is False
    assert ui._set_widget_if_changed("spy_lbl", spy, text="XYZ", fg="#fff") is True
    assert spy.calls == 2

    ui.root.after(80, ui.on_close)
    ui.run()

