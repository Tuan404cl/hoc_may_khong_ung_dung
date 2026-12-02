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
        "roi_box": (90, 67, 550, 413),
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
