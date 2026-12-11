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
    DEFAULT_INTERACTION_PROFILE,
    DEFAULT_MODEL_KEY,
    RESULTS_DIR,
)
from src.features import extract_features
from src.models import get_model_module
from src.controller import VirtualMouseController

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
    ):
        self.camera_index = camera_index
        self.dry_run = dry_run

        # Pre-load all 5 independent ML model modules so user can switch instantaneously with keys 1..5
        self.loaded_models = {}
        for key in AVAILABLE_MODELS:
            mod = get_model_module(key)
            mod.load_trained()
            self.loaded_models[key] = mod

        self.active_model_key = initial_model_key.lower()
        if self.active_model_key not in self.loaded_models:
            raise ValueError(f"Invalid model '{initial_model_key}'. Choose from {list(AVAILABLE_MODELS.keys())}")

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
            interaction_profile=interaction_profile,
        )
        self.last_active_action: str = "NONE"

    @property
    def active_model(self):
        return self.loaded_models[self.active_model_key]

    def switch_model(self, new_key: str):
        if new_key in self.loaded_models:
            self.active_model_key = new_key
            self.controller.reset_states()
            print(f"[Model Switched] Now testing independent module: {self.active_model.model_display_name}")

    def predict_all_models(self, landmarks_px: list[tuple[float, float]]) -> tuple[dict[str, dict], float]:
        """Run all 5 independent ML models on the same 66-D feature vector for Live Arena comparison."""
        feats = extract_features(landmarks_px)
        t0 = time.perf_counter()
        arena: dict[str, dict] = {}
        for key, mod in self.loaded_models.items():
            pid, conf = mod.predict_pose(feats)
            arena[key] = {"pose_id": pid, "confidence": conf}
        total_ms = (time.perf_counter() - t0) * 1000.0
        return arena, total_ms

    def process_landmarks(self, landmarks_px: list[tuple[float, float]], include_arena: bool = False) -> dict:
        """Run Stage 3 (Feature Extraction), Stage 4 (ML Classification), and Stage 5 (Action Control)."""
        t0 = time.perf_counter()
        feats = extract_features(landmarks_px)
        pose_id, confidence = self.active_model.predict_pose(feats)
        t1 = time.perf_counter()
        ctrl_out = self.controller.process_frame(pose_id=pose_id, landmarks_px=landmarks_px, confidence=confidence)
        t2 = time.perf_counter()

        if ctrl_out["action"] not in ("NONE", "HAND_LOSS_GRACE"):
            self.last_active_action = ctrl_out["action"]

        ctrl_out["confidence"] = confidence
        ctrl_out["model_key"] = self.active_model_key.upper()
        ctrl_out["model_name"] = self.active_model.model_display_name
        ctrl_out["ml_ms"] = (t1 - t0) * 1000.0
        ctrl_out["ctrl_ms"] = (t2 - t1) * 1000.0

        if include_arena:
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
        from src.hand_tracker import MediaPipeHandTracker, ThreadedCameraCapture

        tracker = MediaPipeHandTracker(
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

        cap = ThreadedCameraCapture(
            camera_index=self.camera_index,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
        )

        prev_time = time.perf_counter()
        smooth_fps = 30.0
        print("=== TOUCHLESS VIRTUAL MOUSE & WINDOWS TOUCHSCREEN GESTURES STARTED ===")
        print(f"Active Model: {self.active_model.model_display_name} | Smoother: {self.controller.smoother_mode}")
        print("Press keys 1..5 on the camera window to test each ML model independently.")

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            landmarks_px, frame = tracker.detect(frame, draw=True)

            if landmarks_px is not None:
                info = self.process_landmarks(landmarks_px)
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

            key = cv2.waitKey(1) & 0xFF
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

        tracker.close()
        cap.stop()
        cv2.destroyAllWindows()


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
        default=DEFAULT_MODEL_KEY,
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
        default="one_euro",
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
        default=DEFAULT_INTERACTION_PROFILE,
        choices=["full", "minimal"],
        help="Interaction profile: 'full' (11 classes) or 'minimal' (Point/Pinch/Scroll/Idle)",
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
        print(f"[App] Đang tải 5 mô hình ML (chọn: {args.model.upper()}) & khởi động giao diện Debug UI...", flush=True)
        app = TouchlessVirtualMouseApp(
            initial_model_key=args.model,
            camera_index=args.camera,
            dry_run=args.dry_run,
            smoother_mode=args.smoother,
            use_roi=not args.no_roi,
            interaction_profile=args.profile,
        )
        if args.classic_cv:
            app.run_webcam()
        else:
            from src.floating_ui import FloatingDebugOverlayUI
            ui = FloatingDebugOverlayUI(app)
            ui.run()
