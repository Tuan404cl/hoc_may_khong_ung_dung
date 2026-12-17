"""
Demo Media Generator & Video Recorder:
1. `FrameVideoRecorder`: Records live webcam/HUD frames to MP4 (`results/recordings/`).
2. `render_hud_frame`: Reusable HUD renderer with Active ROI, skeleton, pinch lines,
   circular Hold Progress Ring, PINCH FREEZE / LOW CONF badges, and 5-Model Live Arena strip.
3. `generate_demo_hud_preview`: Verifies real SVM + 5-Model Arena on clean POINT_POSE -> CURSOR_MOVE
   and exports `results/demo_hud_preview.png`.
4. `generate_demo_showcase`: Generates animated 10-gesture walkthrough video (`demo_showcase.mp4`)
   and GIF (`demo_showcase.gif`).
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence
import cv2
import numpy as np
from PIL import Image

from src.config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    RESULTS_DIR,
    POSE_CLASSES,
    AVAILABLE_MODELS,
    DEFAULT_MODEL_KEY,
)
from src.features import euclidean_distance
from src.hand_tracker import MediaPipeHandTracker


class FrameVideoRecorder:
    """Simple OpenCV MP4 video writer for demo & webcam session recording."""

    def __init__(self):
        self._writer: Optional[cv2.VideoWriter] = None
        self.output_path: Optional[Path] = None
        self.frame_size: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT)
        self.is_recording: bool = False

    def start(self, output_path: Path, fps: float = 20.0, frame_size: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT)) -> bool:
        self.stop()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        candidates = [
            ("mp4v", output_path),
            ("XVID", output_path.with_suffix(".avi")),
            ("MJPG", output_path.with_suffix(".avi")),
        ]
        opened_writer: Optional[cv2.VideoWriter] = None
        chosen_path = output_path
        for fourcc_str, target in candidates:
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*fourcc_str), float(fps), frame_size)
            if writer is not None and writer.isOpened():
                opened_writer = writer
                chosen_path = target
                break
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass

        if opened_writer is None:
            self._writer = None
            self.output_path = None
            self.is_recording = False
            print(f"[Recorder] Khong mo duoc VideoWriter cho {output_path} (thieu codec/driver).")
            return False

        self._writer = opened_writer
        self.output_path = chosen_path
        self.frame_size = frame_size
        self.is_recording = True
        return True

    def write(self, frame_bgr: np.ndarray):
        if self.is_recording and self._writer is not None:
            if (frame_bgr.shape[1], frame_bgr.shape[0]) != self.frame_size:
                frame_bgr = cv2.resize(frame_bgr, self.frame_size)
            self._writer.write(frame_bgr)

    def stop(self) -> Optional[Path]:
        saved = self.output_path
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self.is_recording = False
        return saved


def render_hud_frame(
    frame_bgr: np.ndarray,
    landmarks_px: Optional[Sequence[Sequence[float]]],
    info: dict,
    telemetry: dict,
    arena_preds: Optional[dict[str, dict]] = None,
    fps: float = 60.0,
) -> np.ndarray:
    """Render full HMI HUD frame including ROI, skeleton, Hold Ring, badges, and 5-Model Arena bar."""
    from src.floating_ui import draw_debug_annotations_on_frame

    canvas = frame_bgr.copy()
    h, w, _ = canvas.shape

    if landmarks_px is not None:
        MediaPipeHandTracker.draw_skeleton(canvas, list(landmarks_px))
    draw_debug_annotations_on_frame(canvas, landmarks_px, telemetry)

    # Top and bottom translucent bars
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (15, 23, 42), -1)
    bar_bottom_h = 54 if arena_preds else 30
    cv2.rectangle(overlay, (0, h - bar_bottom_h), (w, h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)

    mkey = info.get("model_key", "LR")
    mname = info.get("model_name", "Logistic Regression")
    prof = str(info.get("profile", "full")).upper()
    conf_pct = float(info.get("confidence", 0.0)) * 100.0
    pose_name = info.get("pose_name", "NO_HAND")
    action = info.get("action", "NONE")

    cv2.putText(
        canvas,
        f"[{mkey}][{prof}] {mname} | FPS: {fps:.1f}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    act_color = (56, 189, 248) if action == "CURSOR_MOVE" else (74, 222, 128)
    cv2.putText(
        canvas,
        f"Pose: {pose_name} ({conf_pct:.1f}%) -> {action}",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        act_color,
        2,
        cv2.LINE_AA,
    )

    if arena_preds:
        cv2.putText(
            canvas,
            "5-MODEL LIVE ARENA:",
            (10, h - 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        col_w = w // 5
        for idx, k in enumerate(("knn", "dt", "nb", "lr", "svm")):
            pred = arena_preds.get(k, {})
            pid = pred.get("pose_id", None)
            pconf = float(pred.get("confidence", 0.0)) * 100.0
            short_pose = POSE_CLASSES.get(pid, "NONE").replace("_POSE", "")[:9] if pid is not None else "NONE"
            is_match = (pid == info.get("pose_id"))
            txt_col = (74, 222, 128) if is_match else (251, 191, 36)
            cv2.putText(
                canvas,
                f"{k.upper()}:{short_pose} {pconf:.0f}%",
                (10 + idx * col_w, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.37,
                txt_col,
                1,
                cv2.LINE_AA,
            )

    return canvas


def generate_demo_hud_preview(output_path: Path = RESULTS_DIR / "demo_hud_preview.png") -> Path:
    """
    Generate `results/demo_hud_preview.png` using real trained models on clean POINT_POSE,
    explicitly asserting accurate POINT_POSE -> CURSOR_MOVE classification.
    """
    from src.download_dataset import generate_clean_pose_landmarks
    from src.virtual_mouse import TouchlessVirtualMouseApp
    from src.floating_ui import build_debug_telemetry

    app = TouchlessVirtualMouseApp(initial_model_key=DEFAULT_MODEL_KEY, dry_run=True)
    canvas = np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), (30, 36, 48), dtype=np.uint8)

    pts = generate_clean_pose_landmarks(0, cx=320.0, cy=305.0, scale=148.0)
    info = {}
    for _ in range(app.controller.confirm_frames):
        info = app.process_landmarks(pts, include_arena=True)

    assert info["pose_name"] == "POINT_POSE", f"Expected POINT_POSE, got {info['pose_name']}"
    assert info["action"] == "CURSOR_MOVE", f"Expected CURSOR_MOVE, got {info['action']}"

    telemetry = build_debug_telemetry(pts, info, fps=60.0)
    rendered = render_hud_frame(
        canvas,
        pts,
        info=info,
        telemetry=telemetry,
        arena_preds=info.get("arena_preds"),
        fps=60.0,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix or ".png"
    ok_enc, buf = cv2.imencode(ext, rendered)
    if not ok_enc:
        raise RuntimeError(f"Failed to encode preview image to {ext}")
    output_path.write_bytes(buf.tobytes())
    print(f"[Demo HUD Preview Saved]: {output_path} ({info['pose_name']} -> {info['action']})")
    return output_path


def _interpolate_landmarks(
    pts_a: list[tuple[float, float]],
    pts_b: list[tuple[float, float]],
    t: float,
) -> list[tuple[float, float]]:
    return [
        (a[0] * (1.0 - t) + b[0] * t, a[1] * (1.0 - t) + b[1] * t)
        for a, b in zip(pts_a, pts_b)
    ]


def generate_demo_showcase(
    mp4_path: Path = RESULTS_DIR / "demo_showcase.mp4",
    gif_path: Path = RESULTS_DIR / "demo_showcase.gif",
) -> tuple[Path, Path]:
    """
    Generate an animated showcase video (`demo_showcase.mp4`) and lightweight GIF (`demo_showcase.gif`)
    demonstrating all 11 poses (10 control gestures + NO_GESTURE_IDLE), live 5-Model Arena inference,
    ROI cursor path, Hold Progress Ring, and Windows action triggers.
    """
    from src.download_dataset import generate_clean_pose_landmarks
    from src.virtual_mouse import TouchlessVirtualMouseApp
    from src.floating_ui import build_debug_telemetry

    app = TouchlessVirtualMouseApp(initial_model_key=DEFAULT_MODEL_KEY, dry_run=True)
    clock = [0.0]
    app.controller.time_fn = lambda: clock[0]
    app.controller.debouncer.time_fn = lambda: clock[0]
    app.controller.one_euro_smoother.time_fn = lambda: clock[0]

    # Scripted realistic sequence covering all 11 classes + motions
    sequence = [
        (0, (250, 290), (380, 270), 16, "1. POINT_POSE: Di chuot & Pinch Freeze"),
        (1, (380, 270), (380, 270), 6, "2. PINCH_INDEX: Cham nhanh = Left Click"),
        (0, (380, 270), (350, 295), 5, "   Tha ngon = LEFT_CLICK"),
        (1, (350, 295), (385, 310), 14, "   Giu >= 0.35s = Drag & Drop"),
        (2, (320, 300), (320, 300), 10, "3. PINCH_MIDDLE: Right Click"),
        (3, (320, 320), (320, 250), 12, "4. TWO_FINGER_SCROLL: Cuon trang Touchpad"),
        (4, (320, 300), (320, 300), 12, "5. ZOOM_L_POSE: Khep/Mo Zoom In-Out"),
        (5, (320, 325), (320, 255), 14, "6. THREE_FINGER: Win Task View / Hold Search"),
        (6, (275, 300), (365, 300), 14, "7. FOUR_FINGER: Virtual Desktop / Action Center"),
        (7, (320, 325), (320, 260), 12, "8. OPEN_PALM: Am luong / Widgets"),
        (8, (320, 325), (320, 260), 12, "9. SHAKA_BRIGHTNESS: Do sang man hinh"),
        (9, (320, 300), (320, 300), 10, "10. FIST_IDLE: Nghi tay an toan (Clutch)"),
        (10, (320, 300), (320, 300), 10, "11. NO_GESTURE_IDLE: Chong cham nham Midas Touch"),
    ]

    recorder = FrameVideoRecorder()
    recorder.start(mp4_path, fps=15.0, frame_size=(CAMERA_WIDTH, CAMERA_HEIGHT))
    gif_frames: list[Image.Image] = []
    prev_pts: Optional[list[tuple[float, float]]] = None

    for idx_step, (pose_id, start_xy, end_xy, n_frames, caption) in enumerate(sequence):
        for f_i in range(n_frames):
            clock[0] += 0.06
            frac = f_i / max(n_frames - 1, 1)
            cx = start_xy[0] + (end_xy[0] - start_xy[0]) * frac
            cy = start_xy[1] + (end_xy[1] - start_xy[1]) * frac
            target_pts = generate_clean_pose_landmarks(pose_id, cx=cx, cy=cy, scale=145.0)
            if pose_id == 4:
                # Animate thumb-index L spread
                target_pts[4] = (target_pts[4][0] - 28.0 * frac, target_pts[4][1])

            if prev_pts is not None and f_i < 2:
                pts = _interpolate_landmarks(prev_pts, target_pts, (f_i + 1) / 3.0)
            else:
                pts = target_pts
            prev_pts = pts

            info = app.process_landmarks(pts, include_arena=True)
            telemetry = build_debug_telemetry(pts, info, fps=60.0)
            canvas = np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), (26, 32, 44), dtype=np.uint8)
            frame_out = render_hud_frame(
                canvas,
                pts,
                info=info,
                telemetry=telemetry,
                arena_preds=info.get("arena_preds"),
                fps=60.0,
            )
            cv2.putText(
                frame_out,
                caption,
                (12, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (251, 191, 36),
                1,
                cv2.LINE_AA,
            )
            recorder.write(frame_out)
            if (f_i % 2 == 0):
                small_rgb = cv2.cvtColor(cv2.resize(frame_out, (480, 360)), cv2.COLOR_BGR2RGB)
                gif_frames.append(Image.fromarray(small_rgb))

    actual_mp4 = recorder.stop()
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=130,
            loop=0,
            optimize=True,
        )
    print(f"[Demo Showcase Saved]: MP4={actual_mp4} | GIF={gif_path} ({len(gif_frames)} gif frames)")
    return actual_mp4, gif_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate demo HUD preview image and animated showcase MP4/GIF.")
    parser.add_argument("--preview-only", action="store_true", help="Only generate demo_hud_preview.png")
    args = parser.parse_args()
    generate_demo_hud_preview()
    if not args.preview_only:
        generate_demo_showcase()
