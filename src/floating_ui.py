"""
Always-On-Top Floating Windows Debug UI for Touchless Virtual Mouse & Windows Touchscreen Gestures.
Features:
- Live camera feed with Active ROI overlay, MediaPipe skeleton, pinch lines, & Hold Progress Ring
- 5-Model Live Arena strip (KNN, DT, NB, LR, SVM live consensus & confidence)
- 4-Tab Notebook:
  1. Live Monitor (Action banner, 5-finger visual pills, distances, FPS & latency breakdown, log)
  2. 10 Gestures Cheat Sheet (auto-highlights active pose)
  3. HMI Settings (One-Euro vs EMA toggle, ROI Margin, Confidence Gate, Opacity)
  4. Fitts's Law Sandbox (ISO 9241-9 9-target interactive precision & throughput test)
- Top bar controls: Topmost Pin, Dry-Run/Live OS toggle (lazy backend init), REC MP4 button, Mini mode
"""

from collections import deque
from datetime import datetime
import atexit
import ctypes
import math
import sys
import time
import tkinter as tk
from tkinter import ttk
from typing import Optional, Sequence
import cv2
import numpy as np
from PIL import Image, ImageTk

from src.config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    PINCH_THRESHOLD,
    AVAILABLE_MODELS,
    POSE_CLASSES,
    POSE_GUIDE_VI,
    RESULTS_DIR,
)
from src.demo_recorder import FrameVideoRecorder
from src.features import euclidean_distance, fingers_up, compute_hand_scale
from src.hand_tracker import MediaPipeHandTracker, ThreadedCameraCapture


ACTION_DESCRIPTIONS_VI: dict[str, str] = {
    "NONE": "Đang chờ / Ổn định khung hình",
    "HAND_LOSS_GRACE": "Giữ an toàn kéo thả khi mất tay thoáng qua (<150ms)",
    "CURSOR_MOVE": "Di chuyển chuột (1 Ngón Trỏ)",
    "PINCH_HOLDING": "Đang chụm Cái-Trỏ (Thả=Click | Giữ>=0.35s=Kéo thả)",
    "LEFT_CLICK": "Click Chuột Trái (Thả Chụm Cái-Trỏ)",
    "DOUBLE_CLICK": "Click Đúp Chuột (Chụm Cái-Trỏ 2 Lần)",
    "RIGHT_CLICK": "Click Chuột Phải (Chụm Cái-Giữa)",
    "DRAG_START": "Bắt đầu Kéo Thả / Giữ Chuột (Drag Start)",
    "DRAG_MOVE": "Đang Kéo Thả Chuột (Dragging...)",
    "DRAG_RELEASE": "Đã Thả Chuột (Drag Release)",
    "SCROLL_READY": "2 Ngón Trỏ-Giữa (Sẵn sàng Cuộn Dọc/Ngang)",
    "SCROLL_VERTICAL": "Cuộn Dọc Trang (Vertical Scroll)",
    "SCROLL_HORIZONTAL": "Cuộn Ngang Trang (Horizontal Scroll)",
    "ZOOM_READY": "Chữ L (Cái-Trỏ mở: Khép/Mở để Zoom)",
    "ZOOM_IN": "Phóng To Màn Hình (Zoom In: Ctrl + '+')",
    "ZOOM_OUT": "Thu Nhỏ Màn Hình (Zoom Out: Ctrl + '-')",
    "THREE_FINGER_READY": "3 Ngón (Vuốt Lên/Xuống/Ngang | Giữ 0.85s=Search)",
    "WIN_TASK_VIEW": "Windows 3 Ngón Lên: Mở Task View (Win+Tab)",
    "WIN_SHOW_DESKTOP": "Windows 3 Ngón Xuống: Hiện Desktop (Win+D)",
    "WIN_SWITCH_WINDOW_NEXT": "Windows 3 Ngón Phải: Chuyển Cửa Sổ (Alt+Tab)",
    "WIN_SWITCH_WINDOW_PREV": "Windows 3 Ngón Trái: Lùi Cửa Sổ (Alt+Shift+Tab)",
    "WIN_SEARCH": "Windows 3 Ngón Giữ 0.85s: Mở Tìm Kiếm (Win+S)",
    "FOUR_FINGER_READY": "4 Ngón (Vuốt Ngang/Lên/Xuống | Giữ 0.85s=Action Center)",
    "WIN_VIRTUAL_DESKTOP_RIGHT": "Windows 4 Ngón Phải: Màn Hình Ảo Kế (Win+Ctrl+Right)",
    "WIN_VIRTUAL_DESKTOP_LEFT": "Windows 4 Ngón Trái: Màn Hình Ảo Trước (Win+Ctrl+Left)",
    "WIN_SNAP_MAXIMIZE": "Windows 4 Ngón Lên: Phóng To Cửa Sổ (Win+Up)",
    "WIN_SNAP_MINIMIZE": "Windows 4 Ngón Xuống: Thu Nhỏ Cửa Sổ (Win+Down)",
    "WIN_ACTION_CENTER": "Windows 4 Ngón Giữ 0.85s: Action Center (Win+A)",
    "OPEN_PALM_READY": "Bàn Tay Mở (Lên/Xuống: Âm lượng | Phải: Widgets)",
    "VOLUME_INCREASE": "Tăng Âm Lượng Hệ Thống (Volume Up)",
    "VOLUME_DECREASE": "Giảm Âm Lượng Hệ Thống (Volume Down)",
    "WIN_WIDGETS_PANEL": "Windows Vuốt Trái->Phải: Mở Widgets (Win+W)",
    "BRIGHTNESS_READY": "Shaka Cái+Út (Đưa Lên/Xuống chỉnh Độ Sáng)",
    "BRIGHTNESS_INCREASE": "Tăng Độ Sáng Màn Hình (Brightness Up)",
    "BRIGHTNESS_DECREASE": "Giảm Độ Sáng Màn Hình (Brightness Down)",
    "CLUTCH_IDLE": "Nắm Đấm: Tạm Dừng / Nghỉ Tay (An Toàn)",
    "NO_GESTURE_IDLE": "Không cử chỉ / Chuyển tiếp (Chống chạm nhầm Midas Touch)",
    "VELOCITY_GATED": "Khóa Kích Hoạt (Cổ Tay Di Chuyển Nhanh >2.5 palm/s)",
    "PINCH_GUARDED": "Chặn Chụm Giả (Khoảng Cách Ngón Chưa Chụm Thực Sự)",
    "PROFILE_IDLE": "Chế Độ Minimal Mouse (Khóa Cử Chỉ Đa Nhiệm 4..8)",
}


class FittsLawTracker:
    """ISO 9241-9 Multi-Directional 9-Target Fitts's Law Benchmark Engine."""

    def __init__(self, width: int = 440, height: int = 230, n_targets: int = 9, target_radius: float = 16.0):
        self.width = width
        self.height = height
        self.n_targets = n_targets
        self.target_radius = float(target_radius)
        cx, cy = width / 2.0, height / 2.0
        ring_r = min(width, height) * 0.36
        self.ring_diameter = ring_r * 2.0
        self.targets: list[tuple[float, float]] = []
        for i in range(n_targets):
            ang = 2.0 * math.pi * i / n_targets - math.pi / 2.0
            self.targets.append((cx + ring_r * math.cos(ang), cy + ring_r * math.sin(ang)))
        # ISO 9241-9 alternating star order across the circle
        self.order: list[int] = [(i * (n_targets // 2 + 1)) % n_targets for i in range(n_targets)]
        self.reset()

    def reset(self):
        self.step_idx: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.movement_times_s: list[float] = []
        self._last_hit_time: Optional[float] = None

    @property
    def current_target_idx(self) -> int:
        return self.order[self.step_idx % len(self.order)]

    @property
    def current_target_xy(self) -> tuple[float, float]:
        return self.targets[self.current_target_idx]

    @property
    def index_of_difficulty(self) -> float:
        return math.log2(self.ring_diameter / (2.0 * self.target_radius) + 1.0)

    def record_click(self, x: float, y: float, now: Optional[float] = None) -> dict:
        t = time.monotonic() if now is None else float(now)
        tx, ty = self.current_target_xy
        dist = math.hypot(x - tx, y - ty)
        is_hit = dist <= self.target_radius
        if is_hit:
            self.hits += 1
            if self._last_hit_time is not None:
                self.movement_times_s.append(max(t - self._last_hit_time, 0.05))
            self._last_hit_time = t
            self.step_idx = (self.step_idx + 1) % len(self.order)
        else:
            self.misses += 1
        return self.get_stats(last_hit=is_hit)

    def get_stats(self, last_hit: Optional[bool] = None) -> dict:
        total = self.hits + self.misses
        hit_rate = (100.0 * self.hits / total) if total > 0 else 0.0
        mean_mt_s = float(np.mean(self.movement_times_s)) if self.movement_times_s else 0.0
        id_bits = self.index_of_difficulty
        throughput = (id_bits / mean_mt_s) if mean_mt_s > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(hit_rate, 1),
            "mean_mt_ms": round(mean_mt_s * 1000.0, 0),
            "id_bits": round(id_bits, 2),
            "throughput_bps": round(throughput, 2),
            "last_hit": last_hit,
        }


def build_debug_telemetry(
    landmarks_px: Optional[Sequence[Sequence[float]]],
    info: dict,
    fps: float,
) -> dict:
    """Compute detailed geometric and state telemetry for the floating debug UI."""
    if landmarks_px is None or len(landmarks_px) != 21:
        return {
            "hand_detected": False,
            "fingers_up": [0, 0, 0, 0, 0],
            "fingers_str": "[Không thấy bàn tay trong khung hình]",
            "pinch_dist_px": 0.0,
            "thumb_middle_dist_px": 0.0,
            "index_middle_dist_px": 0.0,
            "hand_scale_px": 0.0,
            "wrist_xy": (0, 0),
            "index_tip_xy": (0, 0),
            "pose_id": None,
            "pose_name": "NO_HAND",
            "confidence": 0.0,
            "action": "NONE",
            "action_vi": "Không phát hiện bàn tay",
            "model_key": info.get("model_key", ""),
            "model_name": info.get("model_name", ""),
            "hold_progress": float(info.get("hold_progress", 0.0)),
            "pinch_frozen": bool(info.get("pinch_frozen", False)),
            "confidence_gated": bool(info.get("confidence_gated", False)),
            "velocity_gated": bool(info.get("velocity_gated", False)),
            "pinch_guarded": bool(info.get("pinch_guarded", False)),
            "wrist_velocity_norm": float(info.get("wrist_velocity_norm", 0.0)),
            "profile": str(info.get("profile", "full")),
            "roi_box": info.get("roi_box"),
            "ml_ms": float(info.get("ml_ms", 0.0)),
            "ctrl_ms": float(info.get("ctrl_ms", 0.0)),
            "arena_preds": info.get("arena_preds"),
            "fps": fps,
        }

    f_up = fingers_up(landmarks_px)
    f_str = f"[Cái:{f_up[0]} | Trỏ:{f_up[1]} | Giữa:{f_up[2]} | Áp:{f_up[3]} | Út:{f_up[4]}]"
    d_pinch = euclidean_distance(landmarks_px[4], landmarks_px[8])
    d_thumb_mid = euclidean_distance(landmarks_px[4], landmarks_px[12])
    d_idx_mid = euclidean_distance(landmarks_px[8], landmarks_px[12])
    h_scale = compute_hand_scale(landmarks_px)
    action_code = info.get("action", "NONE")

    return {
        "hand_detected": True,
        "fingers_up": f_up,
        "fingers_str": f_str,
        "pinch_dist_px": round(d_pinch, 1),
        "thumb_middle_dist_px": round(d_thumb_mid, 1),
        "index_middle_dist_px": round(d_idx_mid, 1),
        "hand_scale_px": round(h_scale, 1),
        "wrist_xy": (int(landmarks_px[0][0]), int(landmarks_px[0][1])),
        "index_tip_xy": (int(landmarks_px[8][0]), int(landmarks_px[8][1])),
        "pose_id": info.get("pose_id"),
        "pose_name": info.get("pose_name", "NO_HAND"),
        "confidence": float(info.get("confidence", 0.0)),
        "action": action_code,
        "action_vi": ACTION_DESCRIPTIONS_VI.get(action_code, action_code),
        "model_key": info.get("model_key", ""),
        "model_name": info.get("model_name", ""),
        "cursor_pos": info.get("cursor_pos"),
        "hold_progress": float(info.get("hold_progress", 0.0)),
        "pinch_frozen": bool(info.get("pinch_frozen", False)),
        "confidence_gated": bool(info.get("confidence_gated", False)),
        "velocity_gated": bool(info.get("velocity_gated", False)),
        "pinch_guarded": bool(info.get("pinch_guarded", False)),
        "wrist_velocity_norm": float(info.get("wrist_velocity_norm", 0.0)),
        "profile": str(info.get("profile", "full")),
        "roi_box": info.get("roi_box"),
        "ml_ms": float(info.get("ml_ms", 0.0)),
        "ctrl_ms": float(info.get("ctrl_ms", 0.0)),
        "arena_preds": info.get("arena_preds"),
        "fps": fps,
    }


def draw_debug_annotations_on_frame(
    frame_bgr: np.ndarray,
    landmarks_px: Optional[Sequence[Sequence[float]]],
    telemetry: dict,
) -> np.ndarray:
    """Draw Active ROI box, pinch distance lines, Hold Progress Ring, and status badges on frame."""
    roi_box = telemetry.get("roi_box")
    if roi_box is not None and len(roi_box) == 4:
        x1, y1, x2, y2 = [int(v) for v in roi_box]
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (248, 189, 56), 1, cv2.LINE_AA)
        cv2.putText(
            frame_bgr,
            "ACTIVE ROI",
            (x1 + 6, y1 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (248, 189, 56),
            1,
            cv2.LINE_AA,
        )

    if landmarks_px is None or len(landmarks_px) != 21:
        return frame_bgr

    prof = str(telemetry.get("profile", "full")).upper()
    if roi_box is not None and len(roi_box) == 4:
        prof_col = (56, 189, 248) if prof == "FULL" else (251, 191, 36)
        cv2.putText(
            frame_bgr,
            f"PROFILE: {prof}",
            (max(int(roi_box[2]) - 108, 10), int(roi_box[1]) + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            prof_col,
            1,
            cv2.LINE_AA,
        )

    p_thumb = (int(landmarks_px[4][0]), int(landmarks_px[4][1]))
    p_index = (int(landmarks_px[8][0]), int(landmarks_px[8][1]))
    p_middle = (int(landmarks_px[12][0]), int(landmarks_px[12][1]))
    p_palm = (int(landmarks_px[9][0]), int(landmarks_px[9][1]))

    # 1. Draw Thumb-Index pinch line
    d_pinch = telemetry["pinch_dist_px"]
    pinch_color = (0, 255, 255) if d_pinch < PINCH_THRESHOLD else (160, 160, 160)
    cv2.line(frame_bgr, p_thumb, p_index, pinch_color, 2, cv2.LINE_AA)
    mid_pinch = ((p_thumb[0] + p_index[0]) // 2, (p_thumb[1] + p_index[1]) // 2)
    cv2.putText(
        frame_bgr,
        f"pIdx:{d_pinch:.0f}px",
        (mid_pinch[0] - 24, mid_pinch[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        pinch_color,
        1,
        cv2.LINE_AA,
    )

    # 2. Draw Thumb-Middle Right-Click pinch line
    d_tm = telemetry["thumb_middle_dist_px"]
    tm_color = (255, 80, 255) if d_tm < PINCH_THRESHOLD else (140, 120, 160)
    cv2.line(frame_bgr, p_thumb, p_middle, tm_color, 2, cv2.LINE_AA)
    mid_tm = ((p_thumb[0] + p_middle[0]) // 2, (p_thumb[1] + p_middle[1]) // 2)
    cv2.putText(
        frame_bgr,
        f"pMid:{d_tm:.0f}px",
        (mid_tm[0] - 24, mid_tm[1] + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        tm_color,
        1,
        cv2.LINE_AA,
    )

    # 3. Circular Hold Progress Ring (Drag 0.35s / Win Search-Action Center 0.85s)
    hold_prog = float(telemetry.get("hold_progress", 0.0))
    if hold_prog > 0.01:
        ring_center = p_index if telemetry.get("pose_id") == 1 else p_palm
        cv2.ellipse(frame_bgr, ring_center, (22, 22), -90, 0, 360, (71, 85, 105), 3, cv2.LINE_AA)
        ring_color = (74, 222, 128) if hold_prog >= 0.99 else (0, 215, 255)
        cv2.ellipse(
            frame_bgr,
            ring_center,
            (22, 22),
            -90,
            0,
            int(round(360.0 * min(hold_prog, 1.0))),
            ring_color,
            4,
            cv2.LINE_AA,
        )

    # 4. Pinch Freeze / Low Confidence status badges
    if telemetry.get("pinch_frozen"):
        cv2.putText(
            frame_bgr,
            "PINCH FREEZE 4x",
            (p_index[0] + 14, p_index[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (56, 189, 248),
            2,
            cv2.LINE_AA,
        )
    if telemetry.get("confidence_gated"):
        cv2.putText(
            frame_bgr,
            "LOW CONFIDENCE GATE",
            (16, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
    if telemetry.get("velocity_gated"):
        cv2.putText(
            frame_bgr,
            f"VEL-GATE ({telemetry.get('wrist_velocity_norm', 0.0):.1f})",
            (16, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )
    if telemetry.get("pinch_guarded"):
        cv2.putText(
            frame_bgr,
            "PINCH-GUARD",
            (16, 158),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (56, 110, 255),
            2,
            cv2.LINE_AA,
        )

    return frame_bgr


class FloatingDebugOverlayUI:
    """
    Always-on-top Windows Debug UI showing live webcam feed, 5-Model Live Arena,
    4-tab HMI diagnostics/settings/Fitts's Law Sandbox, and MP4 recording.
    """

    def __init__(self, app):
        self.app = app
        self.root = tk.Tk()
        self.root.title("📌 Touchless HMI Virtual Mouse - Pro Debug & Demo UI")
        self.root.configure(bg="#0f172a")

        self.is_topmost = tk.BooleanVar(value=True)
        self.is_mini = False
        self.root.attributes("-topmost", True)

        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        win_w = 520
        win_h = min(820, max(scr_h - 70, 620))
        pos_x = max((scr_w - win_w) // 2, 20)
        pos_y = max((scr_h - win_h) // 2, 20)
        self.win_pos = (pos_x, pos_y, win_w, win_h)
        self.full_geom = f"{win_w}x{win_h}+{pos_x}+{pos_y}"
        self.mini_geom = f"{win_w}x390+{pos_x}+{pos_y}"
        self.root.geometry(self.full_geom)

        self.command_history: deque[str] = deque(maxlen=10)
        self.last_logged_action: str = "NONE"
        self.last_meaningful_action: str = "NONE"
        self.last_meaningful_time: str = "--:--:--"
        self.failed_reads_count: int = 0
        self._closed: bool = False
        self._last_highlighted_pose: Optional[int] = None
        self._frame_counter: int = 0
        self._cached_arena_preds: Optional[dict[str, dict]] = None
        self.recorder = FrameVideoRecorder()
        self.fitts = FittsLawTracker()

        self._photo_image = None
        self._build_widgets()
        self._bring_to_front()
        print(f"[UI] Đã mở cửa sổ Debug UI tại ({pos_x}, {pos_y}) ({win_w}x{win_h}) - Bấm 'q' hoặc đóng cửa sổ để thoát.")

        self.tracker = MediaPipeHandTracker(
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self.cap = None
        self._open_camera()
        atexit.register(self._release_resources)

        self.prev_time = time.perf_counter()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.root.bind("1", lambda _e: self._on_select_model("knn"))
        self.root.bind("2", lambda _e: self._on_select_model("dt"))
        self.root.bind("3", lambda _e: self._on_select_model("nb"))
        self.root.bind("4", lambda _e: self._on_select_model("lr"))
        self.root.bind("5", lambda _e: self._on_select_model("svm"))
        self.root.bind("d", lambda _e: self._toggle_dry_run())
        self.root.bind("m", lambda _e: self._toggle_profile())
        self.root.bind("q", lambda _e: self.on_close())

    def _build_widgets(self):
        # 1. Top Control Bar
        top_bar = tk.Frame(self.root, bg="#1e293b", padx=8, pady=5)
        top_bar.pack(fill=tk.X)

        self.pin_btn = tk.Checkbutton(
            top_bar,
            text="📌 Ghim nổi",
            variable=self.is_topmost,
            command=self._toggle_topmost,
            bg="#1e293b",
            fg="#60a5fa",
            selectcolor="#0f172a",
            activebackground="#1e293b",
            font=("Segoe UI", 8, "bold"),
        )
        self.pin_btn.pack(side=tk.LEFT)

        self.mini_btn = tk.Button(
            top_bar,
            text="Mini",
            command=self._toggle_mini_mode,
            bg="#334155",
            fg="#e2e8f0",
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=2,
            relief=tk.FLAT,
        )
        self.mini_btn.pack(side=tk.RIGHT, padx=(4, 0))

        self.profile_btn = tk.Button(
            top_bar,
            text="",
            command=self._toggle_profile,
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=2,
            relief=tk.FLAT,
        )
        self.profile_btn.pack(side=tk.RIGHT, padx=(4, 0))

        self.rec_btn = tk.Button(
            top_bar,
            text="● REC",
            command=self._toggle_recording,
            bg="#334155",
            fg="#f87171",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            relief=tk.FLAT,
        )
        self.rec_btn.pack(side=tk.RIGHT, padx=(4, 0))

        self.mode_btn = tk.Button(
            top_bar,
            text="",
            command=self._toggle_dry_run,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            relief=tk.FLAT,
        )
        self.mode_btn.pack(side=tk.RIGHT)
        self._refresh_mode_btn_style()
        self._refresh_profile_btn_style()

        # 2. Camera Viewport
        cam_container = tk.Frame(self.root, bg="#000000", bd=2, relief=tk.GROOVE)
        cam_container.pack(padx=8, pady=(4, 3))
        init_canvas = np.full((280, 480, 3), (24, 30, 42), dtype=np.uint8)
        cv2.putText(
            init_canvas,
            "Dang khoi dong Camera...",
            (115, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (120, 220, 255),
            2,
            cv2.LINE_AA,
        )
        self._photo_image = ImageTk.PhotoImage(image=Image.fromarray(init_canvas))
        self.cam_label = tk.Label(cam_container, image=self._photo_image, bg="#000000", width=480, height=280)
        self.cam_label.pack()

        # 3. 5-Model Live Arena (Parallel Real-Time Comparison Cards)
        arena_frame = tk.Frame(self.root, bg="#0f172a", padx=8, pady=2)
        arena_frame.pack(fill=tk.X)
        self.arena_cards: dict[str, tk.Button] = {}
        for idx, key in enumerate(["knn", "dt", "nb", "lr", "svm"], start=1):
            btn = tk.Button(
                arena_frame,
                text=f"[{idx}] {key.upper()}\n--\n0%",
                command=lambda k=key: self._on_select_model(k),
                font=("Consolas", 7, "bold"),
                width=12,
                pady=3,
                relief=tk.FLAT,
                bd=1,
            )
            btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
            self.arena_cards[key] = btn
        self._refresh_model_buttons()

        # 4. 4-Tab Notebook
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background="#0f172a", borderwidth=0)
        style.configure("TNotebook.Tab", background="#1e293b", foreground="#cbd5e1", padding=[8, 4], font=("Segoe UI", 8, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "#2563eb")], foreground=[("selected", "#ffffff")])

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 8))

        self.tab_monitor = tk.Frame(self.notebook, bg="#0f172a")
        self.tab_gestures = tk.Frame(self.notebook, bg="#0f172a")
        self.tab_settings = tk.Frame(self.notebook, bg="#0f172a")
        self.tab_fitts = tk.Frame(self.notebook, bg="#0f172a")

        self.notebook.add(self.tab_monitor, text="Live Monitor")
        self.notebook.add(self.tab_gestures, text="11 Poses (10+Idle)")
        self.notebook.add(self.tab_settings, text="HMI Settings")
        self.notebook.add(self.tab_fitts, text="Fitts's Law")

        self._build_tab_monitor()
        self._build_tab_gestures()
        self._build_tab_settings()
        self._build_tab_fitts()

    def _build_tab_monitor(self):
        cmd_frame = tk.Frame(self.tab_monitor, bg="#1e293b", padx=8, pady=6)
        cmd_frame.pack(fill=tk.X, pady=(4, 3))

        self.lbl_current_action = tk.Label(
            cmd_frame,
            text="NONE",
            bg="#090d16",
            fg="#38bdf8",
            font=("Consolas", 14, "bold"),
            pady=4,
        )
        self.lbl_current_action.pack(fill=tk.X)

        self.lbl_action_desc = tk.Label(
            cmd_frame,
            text="Đang chờ cử chỉ...",
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Segoe UI", 9, "italic"),
            anchor="w",
        )
        self.lbl_action_desc.pack(fill=tk.X, pady=(2, 0))

        self.lbl_last_triggered = tk.Label(
            cmd_frame,
            text="Lệnh gần nhất: Chưa có",
            bg="#1e293b",
            fg="#fbbf24",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.lbl_last_triggered.pack(fill=tk.X)

        # 5-finger pill bar
        pills_frame = tk.Frame(self.tab_monitor, bg="#0f172a", pady=2)
        pills_frame.pack(fill=tk.X)
        self.finger_pills: list[tk.Label] = []
        for fname in ("Cái", "Trỏ", "Giữa", "Áp", "Út"):
            lbl = tk.Label(
                pills_frame,
                text=f"{fname}: 0",
                bg="#1e293b",
                fg="#94a3b8",
                font=("Consolas", 8, "bold"),
                pady=3,
            )
            lbl.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
            self.finger_pills.append(lbl)

        self.lbl_pose_conf = tk.Label(
            self.tab_monitor,
            text="Pose: NO_HAND (0.0%) | FPS: 0.0 | ML: 0.0ms",
            bg="#0f172a",
            fg="#4ade80",
            font=("Consolas", 9, "bold"),
            anchor="w",
        )
        self.lbl_pose_conf.pack(fill=tk.X, pady=(2, 0))

        self.lbl_distances = tk.Label(
            self.tab_monitor,
            text="d(Cái-Trỏ)=0.0px | d(Cái-Giữa)=0.0px",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Consolas", 8),
            anchor="w",
        )
        self.lbl_distances.pack(fill=tk.X)

        self.log_listbox = tk.Listbox(
            self.tab_monitor,
            bg="#090d16",
            fg="#a7f3d0",
            font=("Consolas", 8),
            height=7,
            bd=0,
            highlightthickness=0,
        )
        self.log_listbox.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def _build_tab_gestures(self):
        self.gesture_rows: dict[int, tk.Label] = {}
        for pid, pname in POSE_CLASSES.items():
            pattern, desc = POSE_GUIDE_VI[pid]
            lbl = tk.Label(
                self.tab_gestures,
                text=f"[{pid}] {pname.replace('_POSE', ''):<16s} | {pattern}\n    -> {desc}",
                bg="#1e293b",
                fg="#e2e8f0",
                font=("Consolas", 7),
                anchor="w",
                justify=tk.LEFT,
                padx=6,
                pady=2,
            )
            lbl.pack(fill=tk.X, pady=1)
            self.gesture_rows[pid] = lbl

    def _build_tab_settings(self):
        self.var_profile = tk.StringVar(value=getattr(self.app.controller, "interaction_profile", "full"))
        self.var_smoother = tk.StringVar(value=self.app.controller.smoother_mode)
        self.var_roi = tk.DoubleVar(value=self.app.controller.roi_margin_x)
        self.var_conf = tk.DoubleVar(value=self.app.controller.min_confidence)
        self.var_alpha = tk.DoubleVar(value=1.0)

        tk.Label(self.tab_settings, text="Chế độ tương tác (Interaction Profile):", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill=tk.X, pady=(6, 2))
        p_row = tk.Frame(self.tab_settings, bg="#0f172a")
        p_row.pack(fill=tk.X)
        for p_val, p_txt in (("full", "Full Touchpad (11 lớp)"), ("minimal", "Minimal Mouse (Point/Pinch/Scroll)")):
            tk.Radiobutton(
                p_row,
                text=p_txt,
                variable=self.var_profile,
                value=p_val,
                command=lambda: self._on_select_profile(self.var_profile.get()),
                bg="#0f172a",
                fg="#93c5fd",
                selectcolor="#1e293b",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        tk.Label(self.tab_settings, text="Bộ lọc làm mượt con trỏ:", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill=tk.X, pady=(6, 2))
        f_row = tk.Frame(self.tab_settings, bg="#0f172a")
        f_row.pack(fill=tk.X)
        for mode_val, mode_txt in (("one_euro", "One-Euro Filter (Mặc định CHI 2012)"), ("ema", "Paper EMA (alpha=8)")):
            tk.Radiobutton(
                f_row,
                text=mode_txt,
                variable=self.var_smoother,
                value=mode_val,
                command=lambda: self.app.controller.set_smoother_mode(self.var_smoother.get()),
                bg="#0f172a",
                fg="#93c5fd",
                selectcolor="#1e293b",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        def _add_slider(label_txt: str, var: tk.DoubleVar, frm: float, to: float, res: float, cmd):
            tk.Label(self.tab_settings, text=label_txt, bg="#0f172a", fg="#cbd5e1", font=("Segoe UI", 8), anchor="w").pack(fill=tk.X, pady=(6, 0))
            tk.Scale(
                self.tab_settings,
                variable=var,
                from_=frm,
                to=to,
                resolution=res,
                orient=tk.HORIZONTAL,
                command=cmd,
                bg="#1e293b",
                fg="#f8fafc",
                highlightthickness=0,
                troughcolor="#090d16",
            ).pack(fill=tk.X)

        _add_slider("Lề vùng Active ROI (0.00 - 0.30):", self.var_roi, 0.0, 0.30, 0.02, lambda v: self.app.controller.set_roi_margin(float(v)))
        _add_slider("Ngưỡng ML Confidence Gate (0.40 - 0.90):", self.var_conf, 0.40, 0.90, 0.05, lambda v: setattr(self.app.controller, "min_confidence", float(v)))
        _add_slider("Độ trong suốt cửa sổ (Opacity):", self.var_alpha, 0.55, 1.0, 0.02, lambda v: self.root.attributes("-alpha", float(v)))

    def _build_tab_fitts(self):
        top = tk.Frame(self.tab_fitts, bg="#0f172a", pady=4)
        top.pack(fill=tk.X)
        self.lbl_fitts_stats = tk.Label(
            top,
            text="ISO 9241-9 Fitts's Law Test: Nhấp vào vòng tròn xanh!",
            bg="#0f172a",
            fg="#38bdf8",
            font=("Consolas", 8, "bold"),
            anchor="w",
        )
        self.lbl_fitts_stats.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(
            top,
            text="Reset",
            command=self._reset_fitts,
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=6,
        ).pack(side=tk.RIGHT)

        self.fitts_canvas = tk.Canvas(
            self.tab_fitts,
            width=self.fitts.width,
            height=self.fitts.height,
            bg="#090d16",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.fitts_canvas.pack(pady=4)
        self.fitts_canvas.bind("<Button-1>", self._on_fitts_click)
        self._redraw_fitts_canvas()

    def _reset_fitts(self):
        self.fitts.reset()
        self._redraw_fitts_canvas()
        self.lbl_fitts_stats.configure(text="ISO 9241-9 Fitts's Law Test: Nhấp vào vòng tròn xanh!")

    def _on_fitts_click(self, event):
        stats = self.fitts.record_click(event.x, event.y)
        self._redraw_fitts_canvas()
        self.lbl_fitts_stats.configure(
            text=(
                f"Hits: {stats['hits']}/{stats['hits']+stats['misses']} ({stats['hit_rate_pct']}%) | "
                f"MT: {stats['mean_mt_ms']:.0f}ms | TP: {stats['throughput_bps']:.2f} bits/s"
            )
        )

    def _redraw_fitts_canvas(self):
        self.fitts_canvas.delete("all")
        r = self.fitts.target_radius
        active_i = self.fitts.current_target_idx
        for i, (tx, ty) in enumerate(self.fitts.targets):
            if i == active_i:
                fill, outline, width = "#22c55e", "#f8fafc", 2
            else:
                fill, outline, width = "#1e293b", "#475569", 1
            self.fitts_canvas.create_oval(tx - r, ty - r, tx + r, ty + r, fill=fill, outline=outline, width=width)

    def _bring_to_front(self):
        try:
            self.root.update_idletasks()
            self.root.state("normal")
            self.root.deiconify()
            self.root.attributes("-topmost", bool(self.is_topmost.get()))
            self.root.lift()
            self.root.focus_force()
            self.root.update()
            if sys.platform == "win32":
                user32 = ctypes.windll.user32
                wid = self.root.winfo_id()
                hwnd = user32.GetParent(wid) or wid
                user32.ShowWindow(hwnd, 5)  # SW_SHOW
                hwnd_insert = -1 if bool(self.is_topmost.get()) else -2
                user32.SetWindowPos(hwnd, hwnd_insert, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040)
        except Exception:
            pass

    def _toggle_topmost(self):
        self.root.attributes("-topmost", bool(self.is_topmost.get()))

    def _toggle_mini_mode(self):
        self.is_mini = not self.is_mini
        if self.is_mini:
            self.notebook.pack_forget()
            self.root.geometry(self.mini_geom)
            self.mini_btn.configure(text="Full")
        else:
            self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 8))
            self.root.geometry(self.full_geom)
            self.mini_btn.configure(text="Mini")

    def _toggle_recording(self):
        if self.recorder.is_recording:
            saved = self.recorder.stop()
            self.rec_btn.configure(text="● REC", bg="#334155", fg="#f87171")
            if saved is not None:
                self.lbl_last_triggered.configure(text=f"Đã lưu video demo: {saved.name}")
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = RESULTS_DIR / "recordings" / f"demo_rec_{ts}.mp4"
            self.recorder.start(out_path, fps=20.0, frame_size=(CAMERA_WIDTH, CAMERA_HEIGHT))
            self.rec_btn.configure(text="■ STOP", bg="#dc2626", fg="#ffffff")

    def _toggle_dry_run(self):
        self.app.controller.set_dry_run(not self.app.controller.dry_run)
        self._refresh_mode_btn_style()

    def _refresh_mode_btn_style(self):
        if self.app.controller.dry_run:
            self.mode_btn.configure(text="🛡️ Dry-Run: BẬT", bg="#d97706", fg="#ffffff")
        else:
            self.mode_btn.configure(text="🖱️ Live OS: BẬT", bg="#16a34a", fg="#ffffff")

    def _toggle_profile(self):
        cur_p = getattr(self.app.controller, "interaction_profile", "full")
        next_p = "minimal" if cur_p == "full" else "full"
        self._on_select_profile(next_p)

    def _on_select_profile(self, profile: str):
        if hasattr(self.app.controller, "set_interaction_profile"):
            self.app.controller.set_interaction_profile(profile)
        cur_p = getattr(self.app.controller, "interaction_profile", profile)
        if hasattr(self, "var_profile"):
            self.var_profile.set(cur_p)
        self._refresh_profile_btn_style()

    def _refresh_profile_btn_style(self):
        if getattr(self.app.controller, "interaction_profile", "full") == "full":
            self.profile_btn.configure(text="Full 11", bg="#1e40af", fg="#e0f2fe")
        else:
            self.profile_btn.configure(text="Minimal", bg="#475569", fg="#fef08a")

    def _on_select_model(self, model_key: str):
        self.app.switch_model(model_key)
        self._refresh_model_buttons()

    def _refresh_model_buttons(self):
        for k, btn in self.arena_cards.items():
            if k == self.app.active_model_key:
                btn.configure(bg="#1d4ed8", fg="#ffffff")
            else:
                btn.configure(bg="#1e293b", fg="#cbd5e1")

    def _append_command_log(self, action: str, pose_name: str, conf: float):
        if action in (
            "NONE",
            "HAND_LOSS_GRACE",
            "SCROLL_READY",
            "ZOOM_READY",
            "THREE_FINGER_READY",
            "FOUR_FINGER_READY",
            "OPEN_PALM_READY",
            "BRIGHTNESS_READY",
            "PINCH_HOLDING",
            "VELOCITY_GATED",
            "PINCH_GUARDED",
            "PROFILE_IDLE",
        ):
            return
        if action in ("CURSOR_MOVE", "DRAG_MOVE", "CLUTCH_IDLE", "NO_GESTURE_IDLE") and self.last_logged_action == action:
            return

        now_str = datetime.now().strftime("%H:%M:%S.%f")[:-4]
        entry = f"[{now_str}] {action:<22s} <- {pose_name} ({conf*100:.0f}%)"
        self.command_history.appendleft(entry)
        self.last_logged_action = action
        self.last_meaningful_action = action
        self.last_meaningful_time = now_str

        self.log_listbox.delete(0, tk.END)
        for item in self.command_history:
            self.log_listbox.insert(tk.END, item)

    def _open_camera(self):
        if self.cap is not None:
            try:
                self.cap.stop()
            except Exception:
                pass
        self.cap = ThreadedCameraCapture(
            camera_index=self.app.camera_index,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
        )
        self.failed_reads_count = 0

    def _update_loop(self):
        if self._closed:
            return

        try:
            ok, frame = (False, None)
            if self.cap is not None and self.cap.isOpened():
                ok, frame = self.cap.read()

            if ok and frame is not None:
                self.failed_reads_count = 0
                t_mp0 = time.perf_counter()
                landmarks_px, frame = self.tracker.detect(frame, draw=True)
                mp_ms = (time.perf_counter() - t_mp0) * 1000.0

                if landmarks_px is not None:
                    self._frame_counter += 1
                    refresh_arena = (self._frame_counter % 3 == 1) or (self._cached_arena_preds is None)
                    info = self.app.process_landmarks(landmarks_px, include_arena=refresh_arena)
                    if refresh_arena:
                        self._cached_arena_preds = info.get("arena_preds")
                    else:
                        info["arena_preds"] = self._cached_arena_preds
                else:
                    ctrl_res = self.app.controller.process_frame(None, None)
                    info = {
                        **ctrl_res,
                        "confidence": 0.0,
                        "model_key": self.app.active_model_key.upper(),
                        "model_name": self.app.active_model.model_display_name,
                        "ml_ms": 0.0,
                        "ctrl_ms": 0.0,
                        "arena_preds": None,
                    }

                now = time.perf_counter()
                inst_fps = 1.0 / max(now - self.prev_time, 1e-6)
                self.prev_time = now
                self.smooth_fps = 0.85 * getattr(self, "smooth_fps", inst_fps) + 0.15 * inst_fps

                telemetry = build_debug_telemetry(landmarks_px, info, self.smooth_fps)
                draw_debug_annotations_on_frame(frame, landmarks_px, telemetry)

                if self.recorder.is_recording:
                    self.recorder.write(frame)

                preview_bgr = cv2.resize(frame, (480, 280), interpolation=cv2.INTER_NEAREST)
                preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
                self._photo_image = ImageTk.PhotoImage(image=Image.fromarray(preview_rgb))
                self.cam_label.configure(image=self._photo_image)

                # Update 5-Model Live Arena cards
                arena = telemetry.get("arena_preds") or {}
                active_pid = telemetry.get("pose_id")
                for idx, key in enumerate(["knn", "dt", "nb", "lr", "svm"], start=1):
                    btn = self.arena_cards[key]
                    p = arena.get(key)
                    if p is None:
                        btn.configure(text=f"[{idx}] {key.upper()}\nNO_HAND\n--")
                    else:
                        pid = p["pose_id"]
                        short = POSE_CLASSES[pid].replace("_POSE", "")[:9]
                        pconf = p["confidence"] * 100.0
                        btn.configure(text=f"[{idx}] {key.upper()}\n{short}\n{pconf:.0f}%")
                        if key == self.app.active_model_key:
                            btn.configure(bg="#1d4ed8", fg="#ffffff")
                        elif pid == active_pid:
                            btn.configure(bg="#14532d", fg="#bbf7d0")
                        else:
                            btn.configure(bg="#78350f", fg="#fde68a")

                act = telemetry["action"]
                act_color = "#94a3b8" if act in ("NONE", "CLUTCH_IDLE") else ("#38bdf8" if act == "CURSOR_MOVE" else "#fbbf24")
                self.lbl_current_action.configure(text=act, fg=act_color)
                self.lbl_action_desc.configure(text=telemetry["action_vi"])

                self._append_command_log(act, telemetry["pose_name"], telemetry["confidence"])
                if self.last_meaningful_action != "NONE":
                    self.lbl_last_triggered.configure(
                        text=f"Lệnh gần nhất: {self.last_meaningful_action} (lúc {self.last_meaningful_time})"
                    )

                f_names = ("Cái", "Trỏ", "Giữa", "Áp", "Út")
                for f_lbl, fname, f_val in zip(self.finger_pills, f_names, telemetry["fingers_up"]):
                    if f_val:
                        f_lbl.configure(text=f"{fname}: 1", bg="#14532d", fg="#86efac")
                    else:
                        f_lbl.configure(text=f"{fname}: 0", bg="#1e293b", fg="#64748b")

                self.lbl_pose_conf.configure(
                    text=(
                        f"[{telemetry['model_key']}] {telemetry['pose_name']} ({telemetry['confidence']*100:.1f}%) | "
                        f"{self.smooth_fps:.1f} FPS | MP:{mp_ms:.1f}ms ML:{telemetry['ml_ms']:.2f}ms"
                    )
                )
                self.lbl_distances.configure(
                    text=f"d(Cái-Trỏ)={telemetry['pinch_dist_px']:4.1f}px | d(Cái-Giữa)={telemetry['thumb_middle_dist_px']:4.1f}px"
                )

                # Dirty-check gesture row highlight to avoid redundant Tk configure calls
                if active_pid != self._last_highlighted_pose:
                    for pid, r_lbl in self.gesture_rows.items():
                        if pid == active_pid:
                            r_lbl.configure(bg="#1d4ed8", fg="#ffffff")
                        else:
                            r_lbl.configure(bg="#1e293b", fg="#e2e8f0")
                    self._last_highlighted_pose = active_pid
            else:
                self.failed_reads_count += 1
                if self.failed_reads_count > 20:
                    err_canvas = np.full((280, 480, 3), (45, 20, 25), dtype=np.uint8)
                    cv2.putText(err_canvas, "Dang ket noi Camera...", (125, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 200, 255), 2, cv2.LINE_AA)
                    err_rgb = cv2.cvtColor(err_canvas, cv2.COLOR_BGR2RGB)
                    self._photo_image = ImageTk.PhotoImage(image=Image.fromarray(err_rgb))
                    self.cam_label.configure(image=self._photo_image)
                if self.failed_reads_count % 90 == 0:
                    self._open_camera()
        except tk.TclError:
            return

        if not self._closed:
            self.root.after(16, self._update_loop)

    def run(self):
        self._bring_to_front()
        self.root.after(16, self._update_loop)
        self.root.mainloop()

    def _release_resources(self):
        try:
            self.recorder.stop()
        except Exception:
            pass
        try:
            if self.tracker is not None:
                self.tracker.close()
        except Exception:
            pass
        try:
            if self.cap is not None:
                self.cap.stop()
                self.cap = None
        except Exception:
            pass

    def on_close(self):
        self._closed = True
        self._release_resources()
        try:
            self.root.destroy()
        except Exception:
            pass
