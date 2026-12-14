import builtins
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import FEATURE_COUNT, POSE_CLASSES, PROJECT_ROOT
from src.controller import VirtualMouseController
from src.demo_recorder import FrameVideoRecorder
from src.hand_tracker import MediaPipeHandTracker, ThreadedCameraCapture, create_hand_tracker
from src.models.base_evaluator import BaseGestureModelModule
from src.models.logistic_regression_model import LogisticRegressionModelModule
from src.user_settings import load_user_settings


def test_clean_runtime_imports_without_dev_packages(tmp_path: Path):
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "BLOCKED = ('pandas', 'onnxruntime', 'seaborn', 'requests', 'tqdm', 'gdown', 'docx', 'pptx')\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        root = name.split('.')[0]\n"
        "        if root in BLOCKED:\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import src.virtual_mouse, src.floating_ui, src.test_recorder_ui, src.controller, src.hand_tracker\n"
        "app = src.virtual_mouse.TouchlessVirtualMouseApp(initial_model_key='lr', dry_run=True)\n"
        "assert app.active_model_key == 'lr'\n"
        "m_dir = Path(" + repr(str(tmp_path / 'models')) + ")\n"
        "r_dir = Path(" + repr(str(tmp_path / 'results')) + ")\n"
        "m_dir.mkdir(parents=True, exist_ok=True)\n"
        "(m_dir / 'lr_model.pkl').write_bytes(b'corrupt')\n"
        "(m_dir / 'lr_scaler.pkl').write_bytes(b'corrupt')\n"
        "mod = src.models.logistic_regression_model.LogisticRegressionModelModule(model_dir=m_dir, results_dir=r_dir)\n"
        "mod.load_trained()\n"
        "assert mod.model is not None and mod.scaler is not None\n"
        "assert 'pandas' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def test_mediapipe_hand_tracker_loads_from_unicode_path(tmp_path: Path, monkeypatch):
    import src.hand_tracker as ht

    src_model = PROJECT_ROOT / "models" / "hand_landmarker.task"
    if not src_model.exists():
        pytest.skip("hand_landmarker.task not found")

    unicode_dir = tmp_path / "tieng_viet_tuấn_khách_hàng"
    unicode_dir.mkdir(parents=True, exist_ok=True)
    dst_model = unicode_dir / "hand_landmarker.task"
    shutil.copy2(src_model, dst_model)

    monkeypatch.setattr(ht, "HAND_LANDMARKER_TASK_PATH", dst_model)
    monkeypatch.setattr(ht, "ensure_hand_landmarker_model", lambda target_path=dst_model: dst_model)
    tracker = ht.MediaPipeHandTracker()
    try:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        lms, out = tracker.detect(blank, draw=False)
        assert lms is None
        assert out.shape == (480, 640, 3)
    finally:
        tracker.close()


def test_onnx_tracker_fails_fast_before_download_without_gpu_runtime(monkeypatch):
    import src.onnx_hand_tracker as oht

    def _forbid_download(*args, **kwargs):
        raise AssertionError("must not download before checking GPU runtime")

    monkeypatch.setattr(oht, "ensure_onnx_hand_models", _forbid_download)

    class _CpuOnlyOrt:
        @staticmethod
        def get_available_providers():
            return ["CPUExecutionProvider"]

    monkeypatch.setitem(sys.modules, "onnxruntime", _CpuOnlyOrt)
    with pytest.raises(RuntimeError):
        oht.OnnxHandTracker(require_gpu=True)

    t_gpu = create_hand_tracker(backend="gpu")
    assert isinstance(t_gpu, MediaPipeHandTracker)
    t_gpu.close()

    t_auto = create_hand_tracker(backend="auto")
    assert isinstance(t_auto, MediaPipeHandTracker)
    t_auto.close()


def test_default_shipped_user_settings_is_safe_for_driverless_client():
    settings = load_user_settings(PROJECT_ROOT / "data" / "user_settings.json")
    assert settings["tracker_backend"] == "cpu"
    assert settings["power_profile"] == "balanced"
    assert settings["model_key"] == "lr"


def test_no_webcam_driver_handling_across_capture_and_uis(tmp_path: Path, monkeypatch, capsys):
    import src.floating_ui as fui
    import src.hand_tracker as ht
    import src.test_recorder_ui as rui
    from src.virtual_mouse import TouchlessVirtualMouseApp

    class UnopenedVideoCapture:
        def __init__(self, *args, **kwargs):
            pass

        def isOpened(self) -> bool:
            return False

        def read(self):
            return False, None

        def set(self, *args, **kwargs):
            raise RuntimeError("No camera driver")

        def release(self):
            pass

    monkeypatch.setattr(ht.cv2, "VideoCapture", UnopenedVideoCapture)
    cam = ThreadedCameraCapture(camera_index=99)
    assert cam.isOpened() is False
    assert cam.camera_error is not None
    assert cam._thread is None or not cam._thread.is_alive()
    cam.stop()

    # Classic CV webcam runner must return False and print an error when no webcam exists
    app = TouchlessVirtualMouseApp(initial_model_key="lr", dry_run=True)
    ok_run = app.run_webcam()
    captured = capsys.readouterr()
    assert ok_run is False
    assert "LOI" in captured.out or "Webcam" in captured.out

    # FloatingDebugOverlayUI: unopened camera shows missing-camera message without spinning _open_camera
    open_calls = []

    class UnopenedCamStub:
        def __init__(self, **kwargs):
            open_calls.append(1)
            self.camera_error = "Khong mo duoc webcam"

        def isOpened(self):
            return False

        def read_if_new(self, last_id):
            return False, None, last_id

        def read(self):
            return False, None

        def stop(self):
            pass

    class CrashOnceGpuTracker:
        active_backend = "gpu (DmlExecutionProvider)"

        def detect(self, frame, draw=True):
            raise RuntimeError("Simulated DirectML failure")

        def close(self):
            pass

    monkeypatch.setattr(fui, "ThreadedCameraCapture", UnopenedCamStub)
    monkeypatch.setattr(fui, "create_hand_tracker", lambda **kwargs: CrashOnceGpuTracker())
    ui = fui.FloatingDebugOverlayUI(app)
    try:
        assert len(open_calls) == 1
        for _ in range(5):
            ui._update_loop()
        assert len(open_calls) == 1
        assert ui._cam_err_shown is True

        # Now simulate a valid frame while GPU tracker throws RuntimeError -> must fall back to CPU cleanly
        class OneFrameCamStub(UnopenedCamStub):
            def isOpened(self):
                return True

            def read_if_new(self, last_id):
                return True, np.zeros((480, 640, 3), dtype=np.uint8), last_id + 1

        cpu_fallback_tracker = MediaPipeHandTracker()
        monkeypatch.setattr(
            fui,
            "create_hand_tracker",
            lambda **kwargs: cpu_fallback_tracker if kwargs.get("backend") == "cpu" else CrashOnceGpuTracker(),
        )
        ui.cap = OneFrameCamStub()
        ui._update_loop()
        assert isinstance(ui.tracker, MediaPipeHandTracker)
        assert ui._closed is False
    finally:
        ui.on_close()

    # WebcamTestRecorderUI: unopened RawCameraCapture must block recording and show missing camera status
    monkeypatch.setattr(rui.cv2, "VideoCapture", UnopenedVideoCapture)
    rec_ui = rui.WebcamTestRecorderUI(camera_index=99, root_dir=tmp_path / "rec_sets")
    try:
        assert rec_ui.cap is None or not rec_ui.cap.isOpened()
        rec_ui._tick_once()
        assert "Camera" in rec_ui.status_lbl.cget("text")
        rec_ui.countdown_var.set(0)
        rec_ui.start_or_stop_recording()
        assert rec_ui.state == "IDLE"
        assert len(rec_ui.manifest.clips) == 0
    finally:
        rec_ui.on_close()


def test_no_brightness_audio_touchpad_drivers_and_low_res_sync(monkeypatch):
    import src.test_recorder_ui as rui

    ctrl = VirtualMouseController(dry_run=True, screen_width=1920, screen_height=1080)

    class FailingPyAutoGui:
        FAILSAFE = False
        PAUSE = 0.0

        @staticmethod
        def size():
            return (800, 600)

        @staticmethod
        def moveTo(*args, **kwargs):
            raise RuntimeError("No mouse driver")

        @staticmethod
        def click(*args, **kwargs):
            raise RuntimeError("No mouse driver")

        @staticmethod
        def rightClick(*args, **kwargs):
            raise RuntimeError("No mouse driver")

        @staticmethod
        def doubleClick(*args, **kwargs):
            raise RuntimeError("No mouse driver")

        @staticmethod
        def mouseDown(*args, **kwargs):
            raise RuntimeError("No mouse driver")

        @staticmethod
        def mouseUp(*args, **kwargs):
            raise RuntimeError("No mouse driver")

        @staticmethod
        def scroll(*args, **kwargs):
            raise RuntimeError("No touchpad driver")

        @staticmethod
        def hscroll(*args, **kwargs):
            raise RuntimeError("No precision touchpad hscroll")

        @staticmethod
        def press(*args, **kwargs):
            raise RuntimeError("No keyboard driver")

        @staticmethod
        def hotkey(*args, **kwargs):
            raise RuntimeError("No keyboard driver")

    sbc_calls = []

    class FailingSbc:
        @staticmethod
        def set_brightness(val):
            sbc_calls.append(val)
            raise RuntimeError("No WMI/DDC-CI driver")

    monkeypatch.setitem(sys.modules, "pyautogui", FailingPyAutoGui)
    monkeypatch.setitem(sys.modules, "screen_brightness_control", FailingSbc)

    ctrl.set_dry_run(False)
    assert ctrl.screen_width == 800 and ctrl.screen_height == 600
    assert ctrl.relative_mapper.screen_width == 800 and ctrl.relative_mapper.screen_height == 600

    # Replace win32 SetCursorPos with a failing callable to verify _os_move_to guard too
    ctrl._win32_set_cursor_pos = lambda x, y: (_ for _ in ()).throw(OSError("win32 error"))
    ctrl._os_move_to(100, 100)
    ctrl._os_click("left")
    ctrl._os_click("right")
    ctrl._os_double_click()
    ctrl._os_mouse_down()
    ctrl._os_mouse_up()
    ctrl._os_scroll_vertical(10)
    ctrl._os_scroll_horizontal(10)
    ctrl._os_press_key("volumeup")
    ctrl._os_hotkey("win", "tab")

    # Trigger brightness 5 times -> worker must stop probing after 3 failures
    try:
        for _ in range(5):
            ctrl._os_adjust_brightness(2)
            time.sleep(0.08)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and ctrl._brightness_supported:
            time.sleep(0.03)
        assert ctrl._brightness_supported is False
        assert len(sbc_calls) <= 3
    finally:
        ctrl.close()

    # Audio driver failure must not raise in _play_beep
    class FailingWinsound:
        @staticmethod
        def Beep(*args, **kwargs):
            raise RuntimeError("No audio driver")

    monkeypatch.setattr(rui, "winsound", FailingWinsound)
    rui._play_beep(880, 50)
    time.sleep(0.05)


def test_video_recorder_failed_codecs_and_readonly_model_refit(tmp_path: Path, monkeypatch):
    class UnopenedWriter:
        def isOpened(self):
            return False

        def write(self, frame):
            pass

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", lambda *args, **kwargs: UnopenedWriter())
    rec = FrameVideoRecorder()
    started = rec.start(tmp_path / "out.mp4", fps=20.0, frame_size=(640, 480))
    assert started is False
    assert rec.is_recording is False

    # Read-only directory during _fast_refit_from_bundled_csv must still keep working in-memory model/scaler
    model_dir = tmp_path / "readonly_models"
    results_dir = tmp_path / "readonly_results"
    mod = LogisticRegressionModelModule(model_dir=model_dir, results_dir=results_dir)
    orig_open = builtins.open

    def readonly_open(file, mode="r", *args, **kwargs):
        if "w" in mode and Path(file).parent == model_dir:
            raise PermissionError("Read-only installation directory")
        return orig_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", readonly_open)
    ok = mod._fast_refit_from_bundled_csv()
    assert ok is True
    assert mod.model is not None and mod.scaler is not None
    pred_id, conf, probs = mod.predict_proba_vector(np.zeros(FEATURE_COUNT, dtype=np.float64))
    assert pred_id in POSE_CLASSES
    assert 0.0 <= conf <= 1.0
    assert pytest.approx(float(np.sum(probs)), abs=1e-4) == 1.0


def test_demo_hud_preview_saves_to_unicode_path(tmp_path: Path):
    from src.demo_recorder import generate_demo_hud_preview

    out_png = tmp_path / "thư_mục_tiếng_việt_tuấn" / "demo_hud_preview.png"
    saved = generate_demo_hud_preview(output_path=out_png)
    assert saved.exists()
    assert saved.stat().st_size > 10_000


def test_launcher_batch_scripts_enforce_python310_tkinter_and_prefer_binary():
    req_text = (PROJECT_ROOT / "requirements-runtime.txt").read_text(encoding="utf-8")
    assert "pandas" in req_text, "requirements-runtime.txt missing pandas"
    assert "onnxruntime" in req_text, "requirements-runtime.txt missing onnxruntime"
    for fname in ("run_demo.bat", "run_recorder.bat"):
        text = (PROJECT_ROOT / fname).read_text(encoding="utf-8")
        assert "(3, 10)" in text or "(3,10)" in text, f"{fname} missing Python >= 3.10 check"
        assert "tkinter" in text, f"{fname} missing tkinter check"
        assert "pandas" in text, f"{fname} missing pandas probe"
        assert "onnxruntime" in text, f"{fname} missing onnxruntime probe"
        assert "--prefer-binary" in text, f"{fname} missing --prefer-binary flag"
