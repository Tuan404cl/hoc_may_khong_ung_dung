from pathlib import Path
import csv
import json
import pytest

from src.config import POSE_CLASSES
from src.test_dataset_io import (
    ACTION_LABEL_SPECS,
    POSE_LABEL_SPECS,
    TestSessionManifest,
    get_label_spec,
    get_label_specs,
    sanitize_session_name,
)


def test_label_catalog_completeness():
    assert len(POSE_LABEL_SPECS) == 11
    pose_ids = [s.pose_id for s in POSE_LABEL_SPECS]
    assert pose_ids == list(range(10)) + [-1]
    assert POSE_LABEL_SPECS[-1].label_key == "NO_GESTURE"

    for pid, pname in POSE_CLASSES.items():
        if pid == 10:
            continue
        spec = get_label_spec("pose", pname)
        assert spec.pose_id == pid
        assert spec.pose_name == pname
        assert spec.guide_vi.strip() != ""

    assert len(ACTION_LABEL_SPECS) == 25
    action_keys = [s.label_key for s in ACTION_LABEL_SPECS]
    assert len(set(action_keys)) == 25
    for spec in ACTION_LABEL_SPECS:
        assert spec.label_type == "action"
        assert spec.pose_id in POSE_CLASSES
        assert spec.action_name == spec.label_key
        assert len(spec.expected_controller_actions) >= 1
        assert spec.guide_vi.strip() != ""

    assert get_label_specs("pose") == POSE_LABEL_SPECS
    assert get_label_specs("action") == ACTION_LABEL_SPECS
    assert sanitize_session_name("  Buổi Test 01 / Sáng! ") != ""


def test_session_manifest_crud_and_csv_sync(tmp_path: Path):
    session = TestSessionManifest.create_session(
        root_dir=tmp_path,
        session_name="my_session_01",
        default_subject="tuan",
        default_lighting="bright",
    )
    assert (session.session_dir / "manifest.json").exists()
    assert (session.session_dir / "labels.csv").exists()

    cid1, p1 = session.allocate_clip_path("pose", "POINT_POSE")
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_bytes(b"fake_mp4_1")
    session.add_clip(
        clip_id=cid1,
        video_path=p1,
        label_type="pose",
        label_key="POINT_POSE",
        fps=30.0,
        width=640,
        height=480,
        frame_count=90,
        duration_sec=3.0,
    )

    cid2, p2 = session.allocate_clip_path("action", "LEFT_CLICK")
    p2.write_bytes(b"fake_mp4_2")
    session.add_clip(
        clip_id=cid2,
        video_path=p2,
        label_type="action",
        label_key="LEFT_CLICK",
        fps=25.0,
        width=640,
        height=480,
        frame_count=100,
        duration_sec=4.0,
    )

    reloaded = TestSessionManifest.load_session(session.session_dir)
    assert len(reloaded.clips) == 2
    assert reloaded.clips[0]["pose_id"] == 0
    assert reloaded.clips[1]["action_name"] == "LEFT_CLICK"

    with open(session.session_dir / "labels.csv", "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["label_key"] == "POINT_POSE"
    assert rows[1]["label_key"] == "LEFT_CLICK"

    # Cross-tier relabel
    updated = reloaded.relabel_clip(cid1, "action", "WIN_TASK_VIEW")
    assert updated["label_type"] == "action"
    assert updated["label_key"] == "WIN_TASK_VIEW"
    assert updated["pose_id"] == 5
    assert updated["action_name"] == "WIN_TASK_VIEW"

    counts_action = reloaded.count_by_label("action")
    assert counts_action["WIN_TASK_VIEW"] == 1
    assert counts_action["LEFT_CLICK"] == 1

    # Delete clip + remove mp4 file
    assert reloaded.delete_clip(cid2, remove_file=True) is True
    assert not p2.exists()
    assert len(reloaded.clips) == 1

    cov = reloaded.coverage_summary()
    assert cov["total_clips"] == 1
    assert cov["action_covered"] == 1
    assert cov["pose_covered"] == 0

    data = json.loads((session.session_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(data["clips"]) == 1


def test_recorder_ui_does_not_import_ml_on_startup():
    import subprocess
    import sys

    code = (
        "import sys, src.test_recorder_ui; "
        "forbidden = ('sklearn', 'src.models', 'src.virtual_mouse', 'src.controller'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden ML modules imported: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_recorder_ui_recording_saves_clean_raw_frames_and_cancel_leaves_no_orphan(tmp_path: Path, monkeypatch):
    import cv2
    import numpy as np
    import src.test_recorder_ui as rui

    raw_bgr = np.full((480, 640, 3), (12, 34, 56), dtype=np.uint8)

    class DummyCamera:
        def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
            self.camera_index = camera_index
            self.width = width
            self.height = height
            self._opened = True

        def isOpened(self) -> bool:
            return self._opened

        def read(self):
            return True, raw_bgr.copy()

        def stop(self):
            self._opened = False

    class DummyTracker:
        closed = False

        def __init__(self, **kwargs):
            pass

        def detect(self, frame, draw=True):
            # Intentionally mutate preview frame if called, to prove saved MP4 stays raw
            out = frame.copy()
            if draw:
                cv2.circle(out, (320, 240), 40, (0, 255, 0), -1)
            return [(320.0, 240.0)] * 21, out

        def close(self):
            DummyTracker.closed = True

    monkeypatch.setattr(rui, "RawCameraCapture", DummyCamera)
    monkeypatch.setattr(rui, "_create_mediapipe_tracker", lambda: DummyTracker())
    monkeypatch.setattr(rui, "_play_beep", lambda *args, **kwargs: None)

    app = rui.WebcamTestRecorderUI(camera_index=0, root_dir=tmp_path)
    try:
        app.show_roi_var.set(True)
        app.show_skeleton_var.set(True)
        app._on_toggle_skeleton()
        assert app._skeleton_tracker is not None

        app.countdown_var.set(0)
        app.duration_var.set("Thủ công")
        app.set_tier("action")
        app.select_label("LEFT_CLICK")

        app.start_or_stop_recording()
        assert app.state == "RECORDING"
        for _ in range(8):
            app._tick_once()

        saved_entry = app.stop_recording(save=True)
        assert saved_entry is not None
        assert app.state == "IDLE"
        assert len(app.manifest.clips) == 1
        assert saved_entry["label_type"] == "action"
        assert saved_entry["label_key"] == "LEFT_CLICK"

        mp4_path = app.manifest.resolve_clip_path(saved_entry)
        assert mp4_path.exists()
        cap = cv2.VideoCapture(str(mp4_path))
        ok, frame0 = cap.read()
        cap.release()
        assert ok and frame0 is not None
        # Pixel values must stay close to raw (12, 34, 56) — no green skeleton circle or amber ROI box
        diff = np.abs(frame0.astype(np.int16) - raw_bgr.astype(np.int16))
        assert float(np.max(diff)) < 15.0

        # Cancel during countdown must leave zero orphaned MP4 files
        app.countdown_var.set(3)
        app.start_or_stop_recording()
        assert app.state == "COUNTDOWN"
        app.cancel_active()
        assert app.state == "IDLE"
        assert len(app.manifest.clips) == 1
        assert len(list(app.manifest.clips_dir.glob("*.mp4"))) == 1

        # Toggle skeleton off releases tracker
        app.show_skeleton_var.set(False)
        app._on_toggle_skeleton()
        assert app._skeleton_tracker is None
        assert DummyTracker.closed is True
    finally:
        app.on_close()


def _write_synthetic_mp4(path: Path, n_frames: int, fps: float = 30.0, width: int = 640, height: int = 480):
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    frame = np.full((height, width, 3), (30, 35, 45), dtype=np.uint8)
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()


def test_eval_custom_test_mixed_dataset_and_overlays(tmp_path: Path):
    from src.download_dataset import generate_clean_pose_landmarks
    from src.eval_custom_test import evaluate_custom_test_set, load_pretrained_models

    session = TestSessionManifest.create_session(root_dir=tmp_path / "datasets", session_name="eval_mix")

    # Build synthetic landmark sequences keyed by frame count / clip_id order
    point_seq = [generate_clean_pose_landmarks(0, cx=320.0, cy=280.0, scale=145.0) for _ in range(10)]
    no_hand_seq = [None for _ in range(8)]
    left_click_seq = (
        [generate_clean_pose_landmarks(0, cx=320.0, cy=280.0, scale=145.0) for _ in range(5)]
        + [generate_clean_pose_landmarks(1, cx=320.0, cy=280.0, scale=145.0) for _ in range(4)]
        + [generate_clean_pose_landmarks(0, cx=320.0, cy=280.0, scale=145.0) for _ in range(5)]
    )
    # THREE_FINGER_POSE moving upward (dy > VERTICAL_MOTION_THRESHOLD) -> WIN_TASK_VIEW
    task_view_seq = [
        generate_clean_pose_landmarks(5, cx=320.0, cy=340.0 - i * 8.0, scale=145.0) for i in range(12)
    ]
    # Intentionally wrong action clip (FIST_IDLE instead of RIGHT_CLICK)
    wrong_right_click_seq = [generate_clean_pose_landmarks(9, cx=320.0, cy=280.0, scale=145.0) for _ in range(10)]

    clip_specs = [
        ("pose", "POINT_POSE", point_seq),
        ("pose", "NO_GESTURE", no_hand_seq),
        ("action", "LEFT_CLICK", left_click_seq),
        ("action", "WIN_TASK_VIEW", task_view_seq),
        ("action", "RIGHT_CLICK", wrong_right_click_seq),
    ]

    sequences_in_order = []
    for ltype, lkey, seq in clip_specs:
        cid, cpath = session.allocate_clip_path(ltype, lkey)
        _write_synthetic_mp4(cpath, len(seq), fps=30.0)
        session.add_clip(
            clip_id=cid,
            video_path=cpath,
            label_type=ltype,
            label_key=lkey,
            fps=30.0,
            width=640,
            height=480,
            frame_count=len(seq),
            duration_sec=len(seq) / 30.0,
        )
        sequences_in_order.append(seq)

    # Note: evaluate_pose_clips runs pose clips first (idx 0, 1), then evaluate_action_clips runs action clips (idx 2, 3, 4),
    # then export_failed_overlays runs failed clips (idx 4 again). Use frame-count or explicit tracker sequence queue.
    seq_queue = [
        point_seq,
        no_hand_seq,
        left_click_seq,
        task_view_seq,
        wrong_right_click_seq,
        wrong_right_click_seq,  # overlay export pass
    ]

    class SeqStubTracker:
        def __init__(self, seq):
            self.seq = seq
            self.idx = 0

        def detect(self, frame, draw=True):
            pts = self.seq[self.idx] if self.idx < len(self.seq) else None
            self.idx += 1
            return pts, frame

        def close(self):
            pass

    def tracker_factory():
        return SeqStubTracker(seq_queue.pop(0))

    models = load_pretrained_models()
    out_dir = tmp_path / "eval_out"
    report = evaluate_custom_test_set(
        dataset_dir=session.session_dir,
        output_dir=out_dir,
        model_key="svm",
        export_overlays=True,
        models=models,
        tracker_factory=tracker_factory,
    )

    assert report["pose_eval"]["models"]["svm"]["frame_accuracy_pct"] == pytest.approx(100.0)
    assert report["pose_eval"]["models"]["svm"]["clip_majority_accuracy_pct"] == pytest.approx(100.0)
    assert report["pose_eval"]["no_gesture"]["hand_false_detection_rate_pct"] == pytest.approx(0.0)

    action_clips = {c["label_key"]: c for c in report["action_eval"]["by_model"]["svm"]["per_clip"]}
    assert action_clips["LEFT_CLICK"]["hit"] is True
    assert action_clips["LEFT_CLICK"]["time_to_trigger_sec"] is not None
    assert action_clips["LEFT_CLICK"]["time_to_trigger_sec"] > 0.0
    assert action_clips["WIN_TASK_VIEW"]["hit"] is True
    assert action_clips["RIGHT_CLICK"]["hit"] is False

    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "clip_predictions.csv").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "confusion_matrices_5models.png").exists()
    assert (out_dir / "action_hit_rate.png").exists()
    overlays = list((out_dir / "overlays").glob("*.mp4"))
    assert len(overlays) == 1


def test_eval_custom_test_edge_cases_pose_only_and_zero_detections(tmp_path: Path):
    from src.eval_custom_test import evaluate_custom_test_set, load_pretrained_models

    session = TestSessionManifest.create_session(root_dir=tmp_path / "datasets", session_name="pose_only")
    cid, cpath = session.allocate_clip_path("pose", "OPEN_PALM_POSE")
    _write_synthetic_mp4(cpath, 6, fps=20.0)
    session.add_clip(
        clip_id=cid,
        video_path=cpath,
        label_type="pose",
        label_key="OPEN_PALM_POSE",
        fps=20.0,
        width=640,
        height=480,
        frame_count=6,
        duration_sec=0.3,
    )

    class ZeroHandTracker:
        def detect(self, frame, draw=True):
            return None, frame

        def close(self):
            pass

    out_dir = tmp_path / "eval_zero"
    report = evaluate_custom_test_set(
        dataset_dir=session.session_dir,
        output_dir=out_dir,
        models=load_pretrained_models(),
        tracker_factory=ZeroHandTracker,
    )
    assert report["pose_eval"]["gesture_clip_count"] == 1
    assert report["pose_eval"]["models"]["svm"]["hand_detection_rate_pct"] == 0.0
    assert report["action_eval"]["action_clip_count"] == 0
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "summary.md").exists()


