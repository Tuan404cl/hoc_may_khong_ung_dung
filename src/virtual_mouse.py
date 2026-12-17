"""
Step 6b: Real-Time Touchless Virtual Mouse & Windows Touchscreen Interface
Supports independent execution and live hot-swapping across all 5 Machine Learning modules:
  Key '1' -> KNN
  Key '2' -> Decision Tree
  Key '3' -> Gaussian Naive Bayes
  Key '4' -> Logistic Regression
  Key '5' -> Support Vector Machine (SVM)
  Key 'd' -> Toggle Dry-Run Mode (Safe preview vs Active OS Mouse/Keyboard Control)
  Key 'q' / ESC -> Exit
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

import argparse
import sys
import time
from pathlib import Path
import cv2
import numpy as np

from src.config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    AVAILABLE_MODELS,
    CURSOR_MODES,
    DEFAULT_COMFORT_ROI,
    DEFAULT_CURSOR_MODE,
    DEFAULT_DEADZONE_PX,
    DEFAULT_ENABLE_DEPTH_GUARD,
    DEFAULT_INTERACTION_PROFILE,
    DEFAULT_LANDMARK_SMOOTHING,
    DEFAULT_MODEL_KEY,
    DEFAULT_PALM_BLEND,
    DEFAULT_POWER_PROFILE,
    DEFAULT_RELATIVE_GAIN,
    DEFAULT_SCROLL_SENSITIVITY,
    DEFAULT_TRACKER_BACKEND,
    DRAG_HOLD_DURATION,
    IDLE_STANDBY_DELAY_SEC,
    MIN_ML_CONFIDENCE,
    MULTITASK_MIN_ML_CONFIDENCE,
    POWER_PROFILES,
    RESULTS_DIR,
    ROI_MARGIN_X,
    TRACKER_BACKENDS,
)
from src.features import extract_features
from src.models import get_model_module
from src.controller import VirtualMouseController
from src.user_settings import DEFAULT_USER_SETTINGS, load_user_settings, save_user_settings

HOTKEY_TO_MODEL = {
    ord("1"): "knn",
    ord("2"): "dt",
    ord("3"): "nb",
    ord("4"): "lr",
    ord("5"): "svm",
}


class TouchlessVirtualMouseApp:
    """Five-stage processing pipeline from camera capture to ML classification and OS control."""

    def __init__(
        self,
        initial_model_key: str = DEFAULT_MODEL_KEY,
        camera_index: int = 0,
        dry_run: bool = False,
        smoother_mode: str = "one_euro",
        use_roi: bool = True,
        interaction_profile: str = DEFAULT_INTERACTION_PROFILE,
        roi_margin: float = ROI_MARGIN_X,
        min_confidence: float = MIN_ML_CONFIDENCE,
        multitask_min_confidence: float = MULTITASK_MIN_ML_CONFIDENCE,
        drag_hold_duration: float = DRAG_HOLD_DURATION,
        scroll_sensitivity: float = DEFAULT_SCROLL_SENSITIVITY,
        enable_velocity_gate: bool = True,
        enable_pinch_guard: bool = True,
        enable_live_arena: bool = False,
        power_profile: str = DEFAULT_POWER_PROFILE,
        tracker_backend: str = DEFAULT_TRACKER_BACKEND,
        cursor_mode: str = DEFAULT_CURSOR_MODE,
        deadzone_px: float = DEFAULT_DEADZONE_PX,
        enable_palm_blend: bool = DEFAULT_PALM_BLEND,
        enable_comfort_roi: bool = DEFAULT_COMFORT_ROI,
        relative_gain: float = DEFAULT_RELATIVE_GAIN,
        enable_landmark_smoothing: bool = DEFAULT_LANDMARK_SMOOTHING,
        enable_depth_guard: bool = DEFAULT_ENABLE_DEPTH_GUARD,
        show_camera_preview: bool = True,
        window_opacity: float = 1.0,
        persist_settings: bool = False,
    ):
        self.camera_index = camera_index
        self.dry_run = dry_run
        self.enable_live_arena = bool(enable_live_arena)
        self.enable_landmark_smoothing = bool(enable_landmark_smoothing)
        self.power_profile = power_profile if power_profile in POWER_PROFILES else DEFAULT_POWER_PROFILE
        self.tracker_backend = tracker_backend if tracker_backend in TRACKER_BACKENDS else DEFAULT_TRACKER_BACKEND
        self.show_camera_preview = bool(show_camera_preview)
        self.window_opacity = float(np.clip(window_opacity, 0.55, 1.0))
        self.persist_settings = bool(persist_settings)

        self.active_model_key = initial_model_key.lower()
        if self.active_model_key not in AVAILABLE_MODELS:
            raise ValueError(f"Invalid model '{initial_model_key}'. Choose from {list(AVAILABLE_MODELS.keys())}")

        # Lazy-load active model first; load secondary models only when Live Arena or hot-swap needs them
        self.loaded_models = {}
        self._ensure_model_loaded(self.active_model_key)
        if self.enable_live_arena:
            self.ensure_all_models_loaded()

        screen_w, screen_h = 1920, 1080
        if not dry_run:
            try:
                import pyautogui
                screen_w, screen_h = pyautogui.size()
            except Exception:
                pass

        self.controller = VirtualMouseController(
            screen_width=screen_w,
            screen_height=screen_h,
            camera_width=CAMERA_WIDTH,
            camera_height=CAMERA_HEIGHT,
            dry_run=dry_run,
            smoother_mode=smoother_mode,
            use_roi=use_roi,
            roi_margin_x=roi_margin,
            roi_margin_y=roi_margin,
            min_confidence=min_confidence,
            multitask_min_confidence=multitask_min_confidence,
            drag_hold_duration=drag_hold_duration,
            scroll_sensitivity=scroll_sensitivity,
            enable_velocity_gate=enable_velocity_gate,
            enable_pinch_guard=enable_pinch_guard,
            enable_palm_guard=enable_pinch_guard,
            interaction_profile=interaction_profile,
            cursor_mode=cursor_mode,
            deadzone_px=deadzone_px,
            enable_palm_blend=enable_palm_blend,
            enable_comfort_roi=enable_comfort_roi,
            relative_gain=relative_gain,
            enable_depth_guard=enable_depth_guard,
        )
        self.last_active_action: str = "NONE"

    def get_user_settings(self) -> dict:
        return {
            "model_key": self.active_model_key,
            "interaction_profile": self.controller.interaction_profile,
            "power_profile": self.power_profile,
            "tracker_backend": self.tracker_backend,
            "cursor_mode": self.controller.cursor_mode,
            "deadzone_px": round(self.controller.deadzone_px, 4),
            "enable_palm_blend": self.controller.enable_palm_blend,
            "enable_comfort_roi": self.controller.enable_comfort_roi,
            "relative_gain": round(self.controller.relative_gain, 4),
            "smoother_mode": self.controller.smoother_mode,
            "use_roi": self.controller.use_roi,
            "roi_margin": round(self.controller.roi_margin_x, 4),
            "min_confidence": round(self.controller.min_confidence, 4),
            "multitask_min_confidence": round(self.controller.multitask_min_confidence, 4),
            "drag_hold_duration": round(self.controller.drag_hold_duration, 4),
            "scroll_sensitivity": round(self.controller.scroll_sensitivity, 4),
            "enable_velocity_gate": self.controller.enable_velocity_gate,
            "enable_pinch_guard": self.controller.enable_pinch_guard,
            "enable_landmark_smoothing": self.enable_landmark_smoothing,
            "enable_depth_guard": self.controller.enable_depth_guard,
            "enable_live_arena": self.enable_live_arena,
            "show_camera_preview": self.show_camera_preview,
            "window_opacity": round(self.window_opacity, 4),
        }

    def save_current_settings(self):
        if self.persist_settings:
            save_user_settings(self.get_user_settings())

    def _ensure_model_loaded(self, key: str):
        k = key.lower()
        if k in AVAILABLE_MODELS and k not in self.loaded_models:
            mod = get_model_module(k)
            mod.load_trained()
            self.loaded_models[k] = mod

    def ensure_all_models_loaded(self):
        for k in AVAILABLE_MODELS:
            self._ensure_model_loaded(k)

    @property
    def active_model(self):
        self._ensure_model_loaded(self.active_model_key)
        return self.loaded_models[self.active_model_key]

    def switch_model(self, new_key: str):
        k = new_key.lower()
        if k in AVAILABLE_MODELS:
            self._ensure_model_loaded(k)
            self.active_model_key = k
            self.controller.reset_states()
            self.save_current_settings()
            print(f"[Model Switched] Now testing independent module: {self.active_model.model_display_name}")

    def predict_all_models(self, landmarks_px: list[tuple[float, float]]) -> tuple[dict[str, dict], float]:
        """Run all 5 independent ML models on the same 66-D feature vector for Live Arena comparison."""
        self.ensure_all_models_loaded()
        feats = extract_features(landmarks_px)
        t0 = time.perf_counter()
        arena: dict[str, dict] = {}
        for key, mod in self.loaded_models.items():
            pid, conf = mod.predict_pose(feats)
            arena[key] = {"pose_id": pid, "confidence": conf}
        total_ms = (time.perf_counter() - t0) * 1000.0
        return arena, total_ms

    def process_landmarks(
        self,
        landmarks_px: list[tuple[float, float]],
        include_arena: bool = False,
        landmarks_3d: list[tuple[float, float, float]] | None = None,
        world_landmarks: list[tuple[float, float, float]] | None = None,
    ) -> dict:
        """Run Stage 3 (Feature Extraction), Stage 4 (ML Classification), and Stage 5 (Action Control)."""
        t0 = time.perf_counter()
        feats = extract_features(landmarks_px)
        pose_id, confidence = self.active_model.predict_pose(feats)
        t1 = time.perf_counter()
        ctrl_out = self.controller.process_frame(
            pose_id=pose_id,
            landmarks_px=landmarks_px,
            confidence=confidence,
            landmarks_3d=landmarks_3d,
            world_landmarks=world_landmarks,
        )
        t2 = time.perf_counter()

        if ctrl_out["action"] not in ("NONE", "HAND_LOSS_GRACE"):
            self.last_active_action = ctrl_out["action"]

        ctrl_out["confidence"] = confidence
        ctrl_out["model_key"] = self.active_model_key.upper()
        ctrl_out["model_name"] = self.active_model.model_display_name
        ctrl_out["ml_ms"] = (t1 - t0) * 1000.0
        ctrl_out["ctrl_ms"] = (t2 - t1) * 1000.0

        if include_arena:
            self.ensure_all_models_loaded()
            arena_preds: dict[str, dict] = {}
            for key, mod in self.loaded_models.items():
                if key == self.active_model_key:
                    arena_preds[key] = {"pose_id": pose_id, "confidence": confidence}
                else:
                    pid, pconf = mod.predict_pose(feats)
                    arena_preds[key] = {"pose_id": pid, "confidence": pconf}
            ctrl_out["arena_preds"] = arena_preds

        return ctrl_out

    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        info: dict,
    ) -> np.ndarray:
        """Render visual feedback overlay (Paper Section III-G) + Independent ML Module selector."""
        h, w, _ = frame.shape
        x1, y1, x2, y2 = self.controller.get_roi_box()
        if self.controller.use_roi:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (56, 189, 248), 1, cv2.LINE_AA)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 108), (20, 24, 35), -1)
        cv2.rectangle(overlay, (0, h - 38), (w, h), (20, 24, 35), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        mode_str = "DRY-RUN (SAFE PREVIEW)" if self.controller.dry_run else "LIVE OS CONTROL"
        mode_color = (0, 215, 255) if self.controller.dry_run else (80, 255, 80)

        cv2.putText(
            frame,
            f"Model [{info['model_key']}]: {info['model_name']} | FPS: {fps:.1f}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Pose: {info['pose_name']} ({info['confidence']*100:.1f}%) | Action: {info['action']}",
            (12, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (100, 255, 180),
            2,
        )
        cv2.putText(
            frame,
            f"Mode: {mode_str} | Prof: {self.controller.interaction_profile.upper()} | Filter: {self.controller.smoother_mode.upper()} | Drag: {'ON' if self.controller.is_dragging else 'OFF'}",
            (12, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            mode_color,
            2,
        )
        cv2.putText(
            frame,
            "Hotkeys: [1..5]Model | [d]DryRun [m]Profile [s]Smoother [q]Quit",
            (12, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (210, 220, 240),
            1,
        )
        return frame

    def run_webcam(self):
        from src.hand_tracker import ThreadedCameraCapture, create_hand_tracker

        cv2.setNumThreads(1)
        prof = POWER_PROFILES.get(self.power_profile, POWER_PROFILES[DEFAULT_POWER_PROFILE])
        inf_sz = int(prof["inference_size"])

        tracker = create_hand_tracker(
            backend=self.tracker_backend,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            inference_width=inf_sz,
            inference_height=inf_sz,
            enable_landmark_smoothing=self.enable_landmark_smoothing,
        )

        cap = ThreadedCameraCapture(
            camera_index=self.camera_index,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            target_fps=int(prof["camera_fps"]),
        )
        if not cap.isOpened():
            print(
                f"[LOI] Khong tim thay Webcam (camera={self.camera_index}) hoac thieu driver Camera.",
                flush=True,
            )
            self.controller.close()
            tracker.close()
            cap.stop()
            return False

        prev_time = time.perf_counter()
        last_hand_seen = prev_time
        last_frame_id = -1
        smooth_fps = float(prof["target_fps"])
        print("=== TOUCHLESS VIRTUAL MOUSE & WINDOWS TOUCHSCREEN GESTURES STARTED ===")
        print(
            f"Active Model: {self.active_model.model_display_name} | "
            f"Backend: {getattr(tracker, 'active_backend', self.tracker_backend)} | "
            f"Power: {self.power_profile} | Smoother: {self.controller.smoother_mode}"
        )
        print("Press keys 1..5 on the camera window to test each ML model independently.")

        while cap.isOpened():
            t0 = time.perf_counter()
            ok, frame, fid = cap.read_if_new(last_frame_id)
            if not ok or frame is None:
                time.sleep(0.008)
                continue
            last_frame_id = fid

            landmarks_px, frame = tracker.detect(frame, draw=True)

            if landmarks_px is not None:
                last_hand_seen = time.perf_counter()
                info = self.process_landmarks(
                    landmarks_px,
                    landmarks_3d=getattr(tracker, "last_landmarks_3d", None),
                    world_landmarks=getattr(tracker, "last_world_landmarks", None),
                )
            else:
                self.controller.process_frame(None, None)
                info = {
                    "pose_id": None,
                    "pose_name": "NO_HAND",
                    "action": "NONE",
                    "confidence": 0.0,
                    "model_key": self.active_model_key.upper(),
                    "model_name": self.active_model.model_display_name,
                }

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            smooth_fps = 0.85 * smooth_fps + 0.15 * inst_fps

            self.draw_hud(frame, smooth_fps, info)
            cv2.imshow("Touchless Virtual Mouse & Windows Gestures", frame)

            is_idle = (now - last_hand_seen) >= IDLE_STANDBY_DELAY_SEC
            target_fps = prof["idle_fps"] if is_idle else prof["target_fps"]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            wait_ms = max(1, int(round(1000.0 / max(target_fps, 1) - elapsed_ms)))

            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (27, ord("q")):
                break
            elif key in HOTKEY_TO_MODEL:
                self.switch_model(HOTKEY_TO_MODEL[key])
            elif key == ord("d"):
                self.controller.set_dry_run(not self.controller.dry_run)
            elif key == ord("m"):
                next_p = "minimal" if self.controller.interaction_profile == "full" else "full"
                self.controller.set_interaction_profile(next_p)
            elif key == ord("s"):
                next_mode = "ema" if self.controller.smoother_mode == "one_euro" else "one_euro"
                self.controller.set_smoother_mode(next_mode)

        self.controller.close()
        tracker.close()
        cap.stop()
        cv2.destroyAllWindows()
        return True


def generate_demo_preview_image(output_path: Path = RESULTS_DIR / "demo_hud_preview.png"):
    """Generate a visual preview image demonstrating the HUD and 5-Model Live Arena."""
    from src.demo_recorder import generate_demo_hud_preview
    return generate_demo_hud_preview(output_path=output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-Time Hand Gesture Virtual Mouse & Windows Touchscreen Controller (5 Independent ML Models)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=list(AVAILABLE_MODELS.keys()),
        help="Select which independent ML model module to run ('knn', 'dt', 'nb', 'lr', 'svm')",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in safe preview mode without moving real OS cursor or triggering hotkeys",
    )
    parser.add_argument(
        "--smoother",
        type=str,
        default=None,
        choices=["one_euro", "ema"],
        help="Cursor smoothing filter ('one_euro' adaptive CHI 2012 or 'ema' paper alpha=8)",
    )
    parser.add_argument(
        "--no-roi",
        action="store_true",
        help="Disable Active ROI margin mapping and use full camera frame",
    )
    parser.add_argument(
        "--benchmark-demo",
        action="store_true",
        help="Generate HUD preview image without opening webcam",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=["full", "minimal"],
        help="Interaction profile: 'full' (11 classes) or 'minimal' (Point/Pinch/Scroll/Idle)",
    )
    parser.add_argument(
        "--power",
        type=str,
        default=None,
        choices=list(POWER_PROFILES.keys()),
        help="CPU power profile: 'eco' (20 FPS), 'balanced' (30 FPS, default), or 'performance' (60 FPS)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=list(TRACKER_BACKENDS.keys()),
        help="Hand tracker backend: 'cpu' (MediaPipe, default), 'gpu' (ONNX DirectML/CUDA), or 'auto'",
    )
    parser.add_argument(
        "--classic-cv",
        action="store_true",
        help="Use basic OpenCV window instead of the Always-On-Top Floating Windows Debug UI",
    )
    args = parser.parse_args()

    if args.benchmark_demo:
        generate_demo_preview_image()
    else:
        saved = load_user_settings()
        eff_model = args.model or saved["model_key"]
        eff_smoother = args.smoother or saved["smoother_mode"]
        eff_profile = args.profile or saved["interaction_profile"]
        eff_power = args.power or saved["power_profile"]
        eff_backend = args.backend or saved["tracker_backend"]
        eff_use_roi = False if args.no_roi else bool(saved["use_roi"])
        print(
            f"[App] Đang tải mô hình {eff_model.upper()} (Backend: {eff_backend}, Power: {eff_power}) & khởi động giao diện Debug UI...",
            flush=True,
        )
        app = TouchlessVirtualMouseApp(
            initial_model_key=eff_model,
            camera_index=args.camera,
            dry_run=args.dry_run,
            smoother_mode=eff_smoother,
            use_roi=eff_use_roi,
            interaction_profile=eff_profile,
            roi_margin=saved["roi_margin"],
            min_confidence=saved["min_confidence"],
            multitask_min_confidence=saved["multitask_min_confidence"],
            drag_hold_duration=saved["drag_hold_duration"],
            scroll_sensitivity=saved["scroll_sensitivity"],
            enable_velocity_gate=saved["enable_velocity_gate"],
            enable_pinch_guard=saved["enable_pinch_guard"],
            enable_live_arena=saved["enable_live_arena"],
            power_profile=eff_power,
            tracker_backend=eff_backend,
            cursor_mode=saved["cursor_mode"],
            deadzone_px=saved["deadzone_px"],
            enable_palm_blend=saved["enable_palm_blend"],
            enable_comfort_roi=saved["enable_comfort_roi"],
            relative_gain=saved["relative_gain"],
            enable_landmark_smoothing=saved["enable_landmark_smoothing"],
            enable_depth_guard=saved["enable_depth_guard"],
            show_camera_preview=saved["show_camera_preview"],
            window_opacity=saved["window_opacity"],
            persist_settings=True,
        )
        if args.classic_cv:
            sys.exit(0 if app.run_webcam() else 1)
        else:
            from src.floating_ui import FloatingDebugOverlayUI
            ui = FloatingDebugOverlayUI(app)
            ui.run()
