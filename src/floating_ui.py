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
    PINCH_INDEX_MAX_RATIO,
    PINCH_MIDDLE_MAX_RATIO,
    AVAILABLE_MODELS,
    CURSOR_MODES,
    DEFAULT_COMFORT_ROI,
    DEFAULT_CURSOR_MODE,
    DEFAULT_DEADZONE_PX,
    DEFAULT_ENABLE_DEPTH_GUARD,
    DEFAULT_LANDMARK_SMOOTHING,
    DEFAULT_PALM_BLEND,
    DEFAULT_POWER_PROFILE,
    DEFAULT_RELATIVE_GAIN,
    DEFAULT_TRACKER_BACKEND,
    IDLE_STANDBY_DELAY_SEC,
    POSE_CLASSES,
    POSE_GUIDE_VI,
    POWER_PROFILES,
    RESULTS_DIR,
    TRACKER_BACKENDS,
)
from src.demo_recorder import FrameVideoRecorder
from src.features import euclidean_distance, fingers_up, compute_hand_scale
from src.hand_tracker import MediaPipeHandTracker, ThreadedCameraCapture, create_hand_tracker


ACTION_DESCRIPTIONS_VI: dict[str, str] = {
    "NONE": "Đang chờ / Ổn định khung hình",
    "HAND_LOSS_GRACE": "Giữ an toàn kéo thả khi mất tay thoáng qua (<150ms)",
    "CURSOR_MOVE": "Di chuyển chuột (1 Ngón Trỏ)",
    "PINCH_HOLDING": "Đang chụm Cái-Trỏ dáng OK (Thả=Click | Giữ>=0.35s=Kéo thả)",
    "LEFT_CLICK": "Click Chuột Trái (Thả Chụm Cái-Trỏ dáng OK)",
    "DOUBLE_CLICK": "Click Đúp Chuột (Chụm Cái-Trỏ dáng OK 2 Lần)",
    "RIGHT_CLICK": "Click Chuột Phải (Chụm Cái-Giữa, 3 ngón duỗi)",
    "DRAG_START": "Bắt đầu Kéo Thả / Giữ Chuột (Drag Start)",
    "DRAG_MOVE": "Đang Kéo Thả Chuột (Dragging...)",
    "DRAG_RELEASE": "Đã Thả Chuột (Drag Release)",
    "SCROLL_READY": "2 Ngón Trỏ-Giữa (Sẵn sàng Cuộn Dọc/Ngang)",
    "SCROLL_VERTICAL": "Cuộn Dọc Trang (Vertical Scroll)",
    "SCROLL_HORIZONTAL": "Cuộn Ngang Trang (Horizontal Scroll)",
    "ZOOM_READY": "Chữ L (Neo điểm: Đưa Lên=Phóng to | Xuống=Thu nhỏ | Dừng=Ngừng)",
    "ZOOM_IN": "Phóng To Tịnh Tiến (Ctrl + '+')",
    "ZOOM_OUT": "Thu Nhỏ Tịnh Tiến (Ctrl + '-')",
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
    "OPEN_PALM_READY": "Bàn Tay Mở (Neo điểm: Lên/Xuống Âm lượng tịnh tiến | Phải: Widgets)",
    "VOLUME_INCREASE": "Tăng Âm Lượng Tịnh Tiến (Volume Up)",
    "VOLUME_DECREASE": "Giảm Âm Lượng Tịnh Tiến (Volume Down)",
    "WIN_WIDGETS_PANEL": "Windows Vuốt Trái->Phải: Mở Widgets (Win+W)",
    "BRIGHTNESS_READY": "Shaka Cái+Út (Neo điểm: Lên/Xuống Độ Sáng +-2% tịnh tiến)",
    "BRIGHTNESS_INCREASE": "Tăng Độ Sáng Tịnh Tiến (+2%)",
    "BRIGHTNESS_DECREASE": "Giảm Độ Sáng Tịnh Tiến (-2%)",
    "CLUTCH_IDLE": "Nắm Đấm: Tạm Dừng / Nghỉ Tay (An Toàn)",
    "NO_GESTURE_IDLE": "Không cử chỉ / Chuyển tiếp (Chống chạm nhầm Midas Touch)",
    "VELOCITY_GATED": "Khóa Kích Hoạt (Cổ Tay Di Chuyển Nhanh >2.5 palm/s)",
    "PINCH_GUARDED": "Chặn Chụm Giả (Khoảng Cách Ngón Chưa Chụm Thực Sự)",
    "PALM_GUARDED": "Chặn Xòe Tay Giả (Chưa Mở Đủ 4/5 Ngón Tay)",
    "RECOIL_LOCKED": "Khóa Hồi Tay (Chặn Lệnh Ngược Chiều Sau Khi Vuốt)",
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
            "depth_guarded": bool(info.get("depth_guarded", False)),
            "palm_guarded": bool(info.get("palm_guarded", False)),
            "recoil_locked": bool(info.get("recoil_locked", False)),
            "wrist_velocity_norm": float(info.get("wrist_velocity_norm", 0.0)),
            "profile": str(info.get("profile", "full")),
            "roi_box": info.get("roi_box"),
            "progressive_gauge": info.get("progressive_gauge"),
            "depth_metrics": info.get("depth_metrics"),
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
        "depth_guarded": bool(info.get("depth_guarded", False)),
        "palm_guarded": bool(info.get("palm_guarded", False)),
        "recoil_locked": bool(info.get("recoil_locked", False)),
        "wrist_velocity_norm": float(info.get("wrist_velocity_norm", 0.0)),
        "profile": str(info.get("profile", "full")),
        "roi_box": info.get("roi_box"),
        "progressive_gauge": info.get("progressive_gauge"),
        "depth_metrics": info.get("depth_metrics"),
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

    palm_ref = max(euclidean_distance(landmarks_px[0], landmarks_px[9]), 1e-6)
    p_thumb = (int(landmarks_px[4][0]), int(landmarks_px[4][1]))
    p_index = (int(landmarks_px[8][0]), int(landmarks_px[8][1]))
    p_middle = (int(landmarks_px[12][0]), int(landmarks_px[12][1]))
    p_palm = (int(landmarks_px[9][0]), int(landmarks_px[9][1]))

    # 1. Draw Thumb-Index pinch line (scale-invariant against palm_ref)
    d_pinch = telemetry["pinch_dist_px"]
    pinch_color = (0, 255, 255) if (d_pinch / palm_ref) <= PINCH_INDEX_MAX_RATIO else (160, 160, 160)
    cv2.line(frame_bgr, p_thumb, p_index, pinch_color, 2, cv2.LINE_AA)
    mid_pinch = ((p_thumb[0] + p_index[0]) // 2, (p_thumb[1] + p_index[1]) // 2)
    dm = telemetry.get("depth_metrics")
    idx_mm = dm.get("pinch_index_mm") if isinstance(dm, dict) else None
    pinch_lbl = f"pIdx:{d_pinch:.0f}px ({idx_mm:.0f}mm)" if idx_mm is not None else f"pIdx:{d_pinch:.0f}px"
    cv2.putText(
        frame_bgr,
        pinch_lbl,
        (mid_pinch[0] - 24, mid_pinch[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        pinch_color,
        1,
        cv2.LINE_AA,
    )

    # 2. Draw Thumb-Middle Right-Click pinch line (scale-invariant against palm_ref)
    d_tm = telemetry["thumb_middle_dist_px"]
    tm_color = (255, 80, 255) if (d_tm / palm_ref) <= PINCH_MIDDLE_MAX_RATIO else (140, 120, 160)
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
    if telemetry.get("palm_guarded"):
        cv2.putText(
            frame_bgr,
            "PALM-GUARD",
            (16, 182),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (147, 51, 234),
            2,
            cv2.LINE_AA,
        )
    if telemetry.get("recoil_locked"):
        cv2.putText(
            frame_bgr,
            "RECOIL-LOCK",
            (16, 206),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (20, 184, 166),
            2,
            cv2.LINE_AA,
        )

    gauge = telemetry.get("progressive_gauge")
    if isinstance(gauge, dict) and gauge.get("anchor_xy") is not None and gauge.get("current_xy") is not None:
        ax, ay = [int(round(v)) for v in gauge["anchor_xy"]]
        cx, cy = [int(round(v)) for v in gauge["current_xy"]]
        mode = str(gauge.get("mode", "PROG"))
        paused = bool(gauge.get("paused", False))
        reanchored = bool(gauge.get("reanchored", False))
        mult = float(gauge.get("speed_mult", 0.0))
        direction = int(gauge.get("direction", 0))

        # Anchor baseline tick + vertical tether to current palm position
        cv2.line(frame_bgr, (ax - 18, ay), (ax + 18, ay), (250, 204, 21), 2, cv2.LINE_AA)
        cv2.circle(frame_bgr, (ax, ay), 4, (250, 204, 21), -1, cv2.LINE_AA)
        bar_col = (148, 163, 184) if paused else ((34, 197, 94) if direction >= 0 else (249, 115, 22))
        cv2.line(frame_bgr, (ax, ay), (ax, cy), bar_col, 3, cv2.LINE_AA)
        cv2.circle(frame_bgr, (ax, cy), 5, bar_col, -1, cv2.LINE_AA)

        if paused:
            badge = f"{mode}: PAUSED" + (" [RE-ANCHOR]" if reanchored else "")
        elif direction != 0:
            arrow = "^" if direction > 0 else "v"
            badge = f"{mode} {arrow} {mult:.1f}x"
        else:
            badge = f"{mode}: READY"
        cv2.putText(
            frame_bgr,
            badge,
            (16, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            bar_col,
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
        cv2.setNumThreads(1)
        self.root = tk.Tk()
        self.root.title("📌 Touchless HMI Virtual Mouse - Pro Debug & Demo UI")
        self.root.configure(bg="#0f172a")

        self.is_topmost = tk.BooleanVar(value=True)
        self.is_mini = False
        self.root.attributes("-topmost", True)

        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        win_w = min(520, max(scr_w - 20, 320))
        win_h = min(820, max(min(scr_h - 70, 820), min(scr_h - 40, 480)))
        mini_h = min(390, max(scr_h - 60, 260))
        pos_x = max((scr_w - win_w) // 2, 0)
        pos_y = max((scr_h - win_h) // 2, 0)
        self.win_pos = (pos_x, pos_y, win_w, win_h)
        self.full_geom = f"{win_w}x{win_h}+{pos_x}+{pos_y}"
        self.mini_geom = f"{win_w}x{mini_h}+{pos_x}+{pos_y}"
        self.root.geometry(self.full_geom)

        self.command_history: deque[str] = deque(maxlen=10)
        self.last_logged_action: str = "NONE"
        self.last_meaningful_action: str = "NONE"
        self.last_meaningful_time: str = "--:--:--"
        self.failed_reads_count: int = 0
        self._cam_err_shown: bool = False
        self._cam_retry_attempts: int = 0
        self._last_cam_retry_ts: float = time.monotonic()
        self._closed: bool = False
        self._last_highlighted_pose: Optional[int] = None
        self._frame_counter: int = 0
        self._preview_counter: int = 0
        self._last_frame_id: int = -1
        self._last_hand_seen_time: float = time.perf_counter()
        self._widget_cache: dict[str, tuple] = {}
        raw_pp = str(getattr(self.app, "power_profile", DEFAULT_POWER_PROFILE)).lower()
        self._power_profile: str = raw_pp if raw_pp in POWER_PROFILES else DEFAULT_POWER_PROFILE
        raw_tb = str(getattr(self.app, "tracker_backend", DEFAULT_TRACKER_BACKEND)).lower()
        self._tracker_backend: str = raw_tb if raw_tb in TRACKER_BACKENDS else DEFAULT_TRACKER_BACKEND
        self._enable_landmark_smoothing: bool = bool(
            getattr(self.app, "enable_landmark_smoothing", DEFAULT_LANDMARK_SMOOTHING)
        )
        self._cached_arena_preds: Optional[dict[str, dict]] = None
        self.recorder = FrameVideoRecorder()
        self.fitts = FittsLawTracker()

        self._photo_image = None
        self._build_widgets()
        self._apply_camera_preview_visibility()
        init_opacity = float(getattr(self.app, "window_opacity", 1.0))
        if init_opacity < 0.999:
            self.root.attributes("-alpha", init_opacity)
        self._bring_to_front()
        print(f"[UI] Đã mở cửa sổ Debug UI tại ({pos_x}, {pos_y}) ({win_w}x{win_h}) - Bấm 'q' hoặc đóng cửa sổ để thoát.")

        prof = POWER_PROFILES[self._power_profile]
        inf_sz = int(prof["inference_size"])
        self.tracker = create_hand_tracker(
            backend=self._tracker_backend,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            inference_width=inf_sz,
            inference_height=inf_sz,
            enable_landmark_smoothing=self._enable_landmark_smoothing,
        )
        if getattr(self.tracker, "fallback_reason", None):
            self._tracker_backend = "cpu"
            setattr(self.app, "tracker_backend", "cpu")
            if hasattr(self, "var_backend"):
                self.var_backend.set("cpu")
            backend_label = f"{getattr(self.tracker, 'active_backend', 'cpu')} (GPU fallback)"
        else:
            backend_label = getattr(self.tracker, "active_backend", self._tracker_backend)
        if hasattr(self, "lbl_backend_status"):
            self.lbl_backend_status.configure(text=backend_label)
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
        self.root.bind("s", lambda _e: self._toggle_smoother())
        self.root.bind("p", lambda _e: self._toggle_camera_preview())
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

        self.var_show_preview = tk.BooleanVar(value=bool(getattr(self.app, "show_camera_preview", True)))
        self.cam_preview_btn = tk.Button(
            top_bar,
            text="",
            command=self._toggle_camera_preview,
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=2,
            relief=tk.FLAT,
        )
        self.cam_preview_btn.pack(side=tk.RIGHT, padx=(4, 0))
        self._refresh_cam_preview_btn_style()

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
        self.cam_container = tk.Frame(self.root, bg="#000000", bd=2, relief=tk.GROOVE)
        self.cam_container.pack(padx=8, pady=(4, 3))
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
        self.cam_label = tk.Label(self.cam_container, image=self._photo_image, bg="#000000", width=480, height=280)
        self.cam_label.pack()

        # 3. 5-Model Live Arena (Parallel Real-Time Comparison Cards)
        self.arena_frame = tk.Frame(self.root, bg="#0f172a", padx=8, pady=2)
        self.arena_frame.pack(fill=tk.X)
        self.arena_cards: dict[str, tk.Button] = {}
        for idx, key in enumerate(["knn", "dt", "nb", "lr", "svm"], start=1):
            btn = tk.Button(
                self.arena_frame,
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
        ctrl = self.app.controller
        self.var_profile = tk.StringVar(value=getattr(ctrl, "interaction_profile", "full"))
        self.var_power = tk.StringVar(value=self._power_profile)
        self.var_backend = tk.StringVar(value=self._tracker_backend)
        self.var_cursor_mode = tk.StringVar(value=getattr(ctrl, "cursor_mode", DEFAULT_CURSOR_MODE))
        self.var_palm_blend = tk.BooleanVar(value=bool(getattr(ctrl, "enable_palm_blend", DEFAULT_PALM_BLEND)))
        self.var_comfort_roi = tk.BooleanVar(value=bool(getattr(ctrl, "enable_comfort_roi", DEFAULT_COMFORT_ROI)))
        self.var_deadzone = tk.DoubleVar(value=float(getattr(ctrl, "deadzone_px", DEFAULT_DEADZONE_PX)))
        self.var_rel_gain = tk.DoubleVar(value=float(getattr(ctrl, "relative_gain", DEFAULT_RELATIVE_GAIN)))
        self.var_smoother = tk.StringVar(value=getattr(ctrl, "smoother_mode", "one_euro"))
        self.var_live_arena = tk.BooleanVar(value=bool(getattr(self.app, "enable_live_arena", False)))
        self.var_vel_gate = tk.BooleanVar(value=bool(getattr(ctrl, "enable_velocity_gate", True)))
        self.var_geom_guards = tk.BooleanVar(value=bool(getattr(ctrl, "enable_pinch_guard", True)))
        self.var_lm_smooth = tk.BooleanVar(value=bool(self._enable_landmark_smoothing))
        self.var_depth_guard = tk.BooleanVar(
            value=bool(getattr(ctrl, "enable_depth_guard", DEFAULT_ENABLE_DEPTH_GUARD))
        )
        self.var_roi = tk.DoubleVar(value=float(getattr(ctrl, "roi_margin_x", 0.14)))
        self.var_conf = tk.DoubleVar(value=float(getattr(ctrl, "min_confidence", 0.60)))
        self.var_scroll = tk.DoubleVar(value=float(getattr(ctrl, "scroll_sensitivity", 2.5)))
        self.var_drag = tk.DoubleVar(value=float(getattr(ctrl, "drag_hold_duration", 0.35)))
        self.var_alpha = tk.DoubleVar(value=float(getattr(self.app, "window_opacity", 1.0)))

        # Scrollable container so anti-tremor + GPU + Power + Tuning settings never clip
        s_canvas = tk.Canvas(self.tab_settings, bg="#0f172a", highlightthickness=0)
        s_scroll = tk.Scrollbar(self.tab_settings, orient=tk.VERTICAL, command=s_canvas.yview)
        s_inner = tk.Frame(s_canvas, bg="#0f172a")
        s_inner_id = s_canvas.create_window((0, 0), window=s_inner, anchor="nw")
        s_canvas.configure(yscrollcommand=s_scroll.set)
        s_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        s_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        s_inner.bind("<Configure>", lambda _e: s_canvas.configure(scrollregion=s_canvas.bbox("all")))
        s_canvas.bind("<Configure>", lambda e: s_canvas.itemconfigure(s_inner_id, width=e.width))
        s_canvas.bind(
            "<Enter>",
            lambda _e: s_canvas.bind_all(
                "<MouseWheel>", lambda ev: s_canvas.yview_scroll(int(-ev.delta / 120), "units")
            ),
        )
        s_canvas.bind("<Leave>", lambda _e: s_canvas.unbind_all("<MouseWheel>"))

        hdr_row = tk.Frame(s_inner, bg="#0f172a")
        hdr_row.pack(fill=tk.X, pady=(2, 0))
        tk.Label(hdr_row, text="Chế độ tương tác:", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 8, "bold"), anchor="w").pack(side=tk.LEFT)
        tk.Button(
            hdr_row,
            text="Khôi phục mặc định",
            command=self._reset_settings_to_defaults,
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 7, "bold"),
            padx=6,
            pady=1,
            relief=tk.FLAT,
        ).pack(side=tk.RIGHT)

        p_row = tk.Frame(s_inner, bg="#0f172a")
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

        tk.Label(s_inner, text="Chế độ CPU (Power Profile):", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X, pady=(2, 0))
        pp_row = tk.Frame(s_inner, bg="#0f172a")
        pp_row.pack(fill=tk.X)
        for pp_val, pp_txt in (("eco", "Eco 20fps"), ("balanced", "Balanced 30fps"), ("performance", "Perf 60fps")):
            tk.Radiobutton(
                pp_row,
                text=pp_txt,
                variable=self.var_power,
                value=pp_val,
                command=lambda: self._on_select_power_profile(self.var_power.get()),
                bg="#0f172a",
                fg="#93c5fd",
                selectcolor="#1e293b",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        tb_hdr = tk.Frame(s_inner, bg="#0f172a")
        tb_hdr.pack(fill=tk.X, pady=(2, 0))
        tk.Label(tb_hdr, text="Backend nhận diện tay:", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 8, "bold"), anchor="w").pack(side=tk.LEFT)
        self.lbl_backend_status = tk.Label(
            tb_hdr,
            text=self._tracker_backend,
            bg="#0f172a",
            fg="#38bdf8",
            font=("Segoe UI", 7, "bold"),
            anchor="e",
        )
        self.lbl_backend_status.pack(side=tk.RIGHT)
        tb_row = tk.Frame(s_inner, bg="#0f172a")
        tb_row.pack(fill=tk.X)
        for tb_val, tb_txt in (("cpu", "CPU (MediaPipe)"), ("gpu", "GPU (ONNX RTX)"), ("auto", "Auto")):
            tk.Radiobutton(
                tb_row,
                text=tb_txt,
                variable=self.var_backend,
                value=tb_val,
                command=lambda: self._on_select_tracker_backend(self.var_backend.get()),
                bg="#0f172a",
                fg="#93c5fd",
                selectcolor="#1e293b",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        tk.Label(s_inner, text="Chế độ con trỏ & Chống mỏi tay:", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X, pady=(2, 0))
        cm_row = tk.Frame(s_inner, bg="#0f172a")
        cm_row.pack(fill=tk.X)
        for cm_val, cm_txt in (("absolute", "Absolute ROI"), ("relative", "Relative Trackpad (Tựa tay)")):
            tk.Radiobutton(
                cm_row,
                text=cm_txt,
                variable=self.var_cursor_mode,
                value=cm_val,
                command=lambda: self._on_select_cursor_mode(self.var_cursor_mode.get()),
                bg="#0f172a",
                fg="#93c5fd",
                selectcolor="#1e293b",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        ergo_row = tk.Frame(s_inner, bg="#0f172a")
        ergo_row.pack(fill=tk.X, pady=(1, 1))
        for var, txt, cmd in (
            (self.var_palm_blend, "Palm-Blend (Giảm rung ngón)", self._on_toggle_ergo_options),
            (self.var_comfort_roi, "Comfort ROI (Hạ thấp vùng tay)", self._on_toggle_ergo_options),
        ):
            tk.Checkbutton(
                ergo_row,
                text=txt,
                variable=var,
                command=cmd,
                bg="#0f172a",
                fg="#cbd5e1",
                selectcolor="#1e293b",
                activebackground="#0f172a",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(s_inner, text="Bộ lọc làm mượt con trỏ:", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X, pady=(2, 0))
        f_row = tk.Frame(s_inner, bg="#0f172a")
        f_row.pack(fill=tk.X)
        for mode_val, mode_txt in (("one_euro", "2D One-Euro + Deadzone"), ("ema", "Paper EMA (alpha=8)")):
            tk.Radiobutton(
                f_row,
                text=mode_txt,
                variable=self.var_smoother,
                value=mode_val,
                command=self._on_change_smoother,
                bg="#0f172a",
                fg="#93c5fd",
                selectcolor="#1e293b",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        chk_row = tk.Frame(s_inner, bg="#0f172a")
        chk_row.pack(fill=tk.X, pady=(2, 1))
        for var, txt, cmd in (
            (self.var_live_arena, "Live Arena (5 ML)", self._on_toggle_live_arena),
            (self.var_vel_gate, "Velocity Gate", self._on_toggle_guards),
            (self.var_geom_guards, "Geometric Guards", self._on_toggle_guards),
        ):
            tk.Checkbutton(
                chk_row,
                text=txt,
                variable=var,
                command=cmd,
                bg="#0f172a",
                fg="#cbd5e1",
                selectcolor="#1e293b",
                activebackground="#0f172a",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=(0, 8))

        post_row = tk.Frame(s_inner, bg="#0f172a")
        post_row.pack(fill=tk.X, pady=(0, 1))
        for var, txt in (
            (self.var_lm_smooth, "Landmark 1€ Smooth (21 khớp)"),
            (self.var_depth_guard, "3D Depth Guard (Z/World)"),
        ):
            tk.Checkbutton(
                post_row,
                text=txt,
                variable=var,
                command=self._on_toggle_postproc,
                bg="#0f172a",
                fg="#93c5fd",
                selectcolor="#1e293b",
                activebackground="#0f172a",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=(0, 8))

        def _add_slider(label_txt: str, var: tk.DoubleVar, frm: float, to: float, res: float, cmd):
            row = tk.Frame(s_inner, bg="#0f172a")
            row.pack(fill=tk.X, pady=0)
            tk.Label(row, text=label_txt, width=25, bg="#0f172a", fg="#cbd5e1", font=("Segoe UI", 8), anchor="w").pack(side=tk.LEFT)
            tk.Scale(
                row,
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
                sliderlength=16,
                width=10,
            ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        _add_slider("Khóa rung Deadzone (0-15px):", self.var_deadzone, 0.0, 15.0, 0.5, self._on_slider_deadzone)
        _add_slider("Độ nhạy Trackpad (0.8-4.0x):", self.var_rel_gain, 0.8, 4.0, 0.2, self._on_slider_rel_gain)
        _add_slider("Lề Active ROI (0.00-0.30):", self.var_roi, 0.0, 0.30, 0.02, self._on_slider_roi)
        _add_slider("ML Confidence (0.40-0.90):", self.var_conf, 0.40, 0.90, 0.05, self._on_slider_conf)
        _add_slider("Tốc độ cuộn (1.0-5.0):", self.var_scroll, 1.0, 5.0, 0.25, self._on_slider_scroll)
        _add_slider("Giữ Drag (0.20-0.65s):", self.var_drag, 0.20, 0.65, 0.05, self._on_slider_drag)
        _add_slider("Độ trong suốt (0.55-1.00):", self.var_alpha, 0.55, 1.0, 0.02, self._on_slider_alpha)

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
            started = self.recorder.start(out_path, fps=20.0, frame_size=(CAMERA_WIDTH, CAMERA_HEIGHT))
            if started and self.recorder.is_recording:
                self.rec_btn.configure(text="■ STOP", bg="#dc2626", fg="#ffffff")
            else:
                self.rec_btn.configure(text="● REC", bg="#334155", fg="#f87171")
                self.lbl_last_triggered.configure(text="Không mở được codec ghi video (MP4/AVI)")

    def _toggle_dry_run(self):
        self.app.controller.set_dry_run(not self.app.controller.dry_run)
        self._refresh_mode_btn_style()

    def _set_widget_if_changed(self, cache_key: str, widget, **kwargs) -> bool:
        """Skip redundant Tk .configure() calls when text/colors have not changed."""
        sig = tuple(sorted(kwargs.items()))
        if self._widget_cache.get(cache_key) == sig:
            return False
        self._widget_cache[cache_key] = sig
        widget.configure(**kwargs)
        return True

    def _toggle_camera_preview(self):
        if hasattr(self, "var_show_preview"):
            self.var_show_preview.set(not bool(self.var_show_preview.get()))
            setattr(self.app, "show_camera_preview", bool(self.var_show_preview.get()))
        self._apply_camera_preview_visibility()
        self._refresh_cam_preview_btn_style()
        self._persist_ui_settings()

    def _refresh_cam_preview_btn_style(self):
        if not hasattr(self, "cam_preview_btn"):
            return
        shown = bool(getattr(self, "var_show_preview", None) is None or self.var_show_preview.get())
        if shown:
            self.cam_preview_btn.configure(text="👁 Cam", bg="#334155", fg="#e2e8f0")
        else:
            self.cam_preview_btn.configure(text="🙈 Cam OFF", bg="#475569", fg="#fde68a")

    def _apply_camera_preview_visibility(self):
        if not hasattr(self, "cam_container"):
            return
        shown = bool(getattr(self, "var_show_preview", None) is None or self.var_show_preview.get())
        if shown:
            if not self.cam_container.winfo_manager():
                self.cam_container.pack(before=self.arena_frame, padx=8, pady=(4, 3))
        else:
            if self.cam_container.winfo_manager():
                self.cam_container.pack_forget()

    def _on_select_power_profile(self, profile: str):
        pp = profile.lower()
        if pp not in POWER_PROFILES:
            return
        self._power_profile = pp
        setattr(self.app, "power_profile", pp)
        if hasattr(self, "var_power"):
            self.var_power.set(pp)
        prof = POWER_PROFILES[pp]
        if hasattr(self, "tracker") and hasattr(self.tracker, "set_inference_size"):
            self.tracker.set_inference_size(int(prof["inference_size"]))
        if hasattr(self, "cap") and self.cap is not None and hasattr(self.cap, "set_target_fps"):
            self.cap.set_target_fps(int(prof["camera_fps"]))
        self._persist_ui_settings()

    def _on_select_tracker_backend(self, backend: str):
        tb = str(backend).lower()
        if tb not in TRACKER_BACKENDS:
            return
        prof = POWER_PROFILES.get(self._power_profile, POWER_PROFILES[DEFAULT_POWER_PROFILE])
        inf_sz = int(prof["inference_size"])
        old_tracker = getattr(self, "tracker", None)
        if old_tracker is not None and hasattr(old_tracker, "close"):
            try:
                old_tracker.close()
            except Exception:
                pass
        self.tracker = create_hand_tracker(
            backend=tb,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            inference_width=inf_sz,
            inference_height=inf_sz,
            enable_landmark_smoothing=self._enable_landmark_smoothing,
        )
        self._tracker_backend = tb
        setattr(self.app, "tracker_backend", tb)
        if hasattr(self, "var_backend"):
            self.var_backend.set(tb)
        if hasattr(self, "lbl_backend_status"):
            self.lbl_backend_status.configure(text=getattr(self.tracker, "active_backend", tb))
        self._persist_ui_settings()

    def _persist_ui_settings(self):
        if hasattr(self.app, "save_current_settings"):
            self.app.save_current_settings()

    def _toggle_smoother(self):
        next_mode = "ema" if self.app.controller.smoother_mode == "one_euro" else "one_euro"
        self.app.controller.set_smoother_mode(next_mode)
        if hasattr(self, "var_smoother"):
            self.var_smoother.set(self.app.controller.smoother_mode)
        self._persist_ui_settings()

    def _on_select_cursor_mode(self, mode: str):
        if hasattr(self.app.controller, "set_cursor_mode"):
            self.app.controller.set_cursor_mode(mode)
        if hasattr(self, "var_cursor_mode"):
            self.var_cursor_mode.set(getattr(self.app.controller, "cursor_mode", mode))
        self._persist_ui_settings()

    def _on_toggle_ergo_options(self):
        ctrl = self.app.controller
        if hasattr(ctrl, "set_palm_blend"):
            ctrl.set_palm_blend(bool(self.var_palm_blend.get()))
        if hasattr(ctrl, "set_comfort_roi"):
            ctrl.set_comfort_roi(bool(self.var_comfort_roi.get()))
        self._persist_ui_settings()

    def _on_slider_deadzone(self, v):
        if hasattr(self.app.controller, "set_deadzone_px"):
            self.app.controller.set_deadzone_px(float(v))
        self._persist_ui_settings()

    def _on_slider_rel_gain(self, v):
        if hasattr(self.app.controller, "set_relative_gain"):
            self.app.controller.set_relative_gain(float(v))
        self._persist_ui_settings()

    def _on_change_smoother(self):
        if hasattr(self.app.controller, "set_smoother_mode"):
            self.app.controller.set_smoother_mode(self.var_smoother.get())
        self._persist_ui_settings()

    def _on_toggle_live_arena(self):
        val = bool(self.var_live_arena.get())
        setattr(self.app, "enable_live_arena", val)
        if not val:
            self._cached_arena_preds = None
        self._persist_ui_settings()

    def _on_toggle_guards(self):
        ctrl = self.app.controller
        ctrl.enable_velocity_gate = bool(self.var_vel_gate.get())
        geom = bool(self.var_geom_guards.get())
        ctrl.enable_pinch_guard = geom
        ctrl.enable_palm_guard = geom
        self._persist_ui_settings()

    def _on_toggle_postproc(self):
        lm_smooth = bool(self.var_lm_smooth.get())
        depth_guard = bool(self.var_depth_guard.get())
        self._enable_landmark_smoothing = lm_smooth
        setattr(self.app, "enable_landmark_smoothing", lm_smooth)
        if hasattr(self.tracker, "set_landmark_smoothing"):
            self.tracker.set_landmark_smoothing(lm_smooth)
        ctrl = self.app.controller
        if hasattr(ctrl, "set_depth_guard"):
            ctrl.set_depth_guard(depth_guard)
        else:
            setattr(ctrl, "enable_depth_guard", depth_guard)
        self._persist_ui_settings()

    def _on_slider_roi(self, v):
        if hasattr(self.app.controller, "set_roi_margin"):
            self.app.controller.set_roi_margin(float(v))
        self._persist_ui_settings()

    def _on_slider_conf(self, v):
        self.app.controller.min_confidence = float(v)
        self._persist_ui_settings()

    def _on_slider_scroll(self, v):
        self.app.controller.scroll_sensitivity = float(v)
        self._persist_ui_settings()

    def _on_slider_drag(self, v):
        self.app.controller.drag_hold_duration = float(v)
        self._persist_ui_settings()

    def _on_slider_alpha(self, v):
        val = float(v)
        self.root.attributes("-alpha", val)
        setattr(self.app, "window_opacity", val)
        self._persist_ui_settings()

    def _reset_settings_to_defaults(self):
        from src.user_settings import DEFAULT_USER_SETTINGS
        d = DEFAULT_USER_SETTINGS
        ctrl = self.app.controller
        self._on_select_profile(d["interaction_profile"])
        if hasattr(ctrl, "set_smoother_mode"):
            ctrl.set_smoother_mode(d["smoother_mode"])
        if hasattr(ctrl, "set_roi_margin"):
            ctrl.set_roi_margin(d["roi_margin"])
        ctrl.min_confidence = d["min_confidence"]
        ctrl.multitask_min_confidence = d["multitask_min_confidence"]
        ctrl.drag_hold_duration = d["drag_hold_duration"]
        ctrl.scroll_sensitivity = d["scroll_sensitivity"]
        ctrl.enable_velocity_gate = d["enable_velocity_gate"]
        ctrl.enable_pinch_guard = d["enable_pinch_guard"]
        ctrl.enable_palm_guard = d["enable_pinch_guard"]
        self._enable_landmark_smoothing = d["enable_landmark_smoothing"]
        setattr(self.app, "enable_landmark_smoothing", d["enable_landmark_smoothing"])
        if hasattr(self.tracker, "set_landmark_smoothing"):
            self.tracker.set_landmark_smoothing(d["enable_landmark_smoothing"])
        if hasattr(ctrl, "set_depth_guard"):
            ctrl.set_depth_guard(d["enable_depth_guard"])
        else:
            setattr(ctrl, "enable_depth_guard", d["enable_depth_guard"])
        setattr(self.app, "enable_live_arena", d["enable_live_arena"])
        setattr(self.app, "show_camera_preview", d["show_camera_preview"])
        setattr(self.app, "window_opacity", d["window_opacity"])
        self.root.attributes("-alpha", d["window_opacity"])

        self.var_profile.set(d["interaction_profile"])
        self._on_select_power_profile(d["power_profile"])
        if self._tracker_backend != d["tracker_backend"]:
            self._on_select_tracker_backend(d["tracker_backend"])
        else:
            self.var_backend.set(d["tracker_backend"])
        self._on_select_cursor_mode(d["cursor_mode"])
        if hasattr(ctrl, "set_palm_blend"):
            ctrl.set_palm_blend(d["enable_palm_blend"])
        if hasattr(ctrl, "set_comfort_roi"):
            ctrl.set_comfort_roi(d["enable_comfort_roi"])
        if hasattr(ctrl, "set_deadzone_px"):
            ctrl.set_deadzone_px(d["deadzone_px"])
        if hasattr(ctrl, "set_relative_gain"):
            ctrl.set_relative_gain(d["relative_gain"])
        self.var_palm_blend.set(d["enable_palm_blend"])
        self.var_comfort_roi.set(d["enable_comfort_roi"])
        self.var_deadzone.set(d["deadzone_px"])
        self.var_rel_gain.set(d["relative_gain"])
        self.var_show_preview.set(d["show_camera_preview"])
        self._apply_camera_preview_visibility()
        self._refresh_cam_preview_btn_style()
        self.var_smoother.set(d["smoother_mode"])
        self.var_live_arena.set(d["enable_live_arena"])
        self.var_vel_gate.set(d["enable_velocity_gate"])
        self.var_geom_guards.set(d["enable_pinch_guard"])
        self.var_lm_smooth.set(d["enable_landmark_smoothing"])
        self.var_depth_guard.set(d["enable_depth_guard"])
        self.var_roi.set(d["roi_margin"])
        self.var_conf.set(d["min_confidence"])
        self.var_scroll.set(d["scroll_sensitivity"])
        self.var_drag.set(d["drag_hold_duration"])
        self.var_alpha.set(d["window_opacity"])
        self._persist_ui_settings()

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
        self._persist_ui_settings()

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
            "PALM_GUARDED",
            "RECOIL_LOCKED",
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
        prof = POWER_PROFILES.get(self._power_profile, POWER_PROFILES[DEFAULT_POWER_PROFILE])
        self.cap = ThreadedCameraCapture(
            camera_index=self.app.camera_index,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            target_fps=int(prof["camera_fps"]),
        )
        self._last_frame_id = -1
        self.failed_reads_count = 0

    def _update_loop(self):
        if self._closed:
            return

        t_loop0 = time.perf_counter()
        prof = POWER_PROFILES.get(self._power_profile, POWER_PROFILES[DEFAULT_POWER_PROFILE])

        try:
            ok, frame = (False, None)
            no_new_frame_yet = False
            if self.cap is not None and self.cap.isOpened():
                if hasattr(self.cap, "read_if_new"):
                    ok, frame, fid = self.cap.read_if_new(self._last_frame_id)
                    if ok:
                        self._last_frame_id = fid
                    elif getattr(self.cap, "_ok", False):
                        no_new_frame_yet = True
                else:
                    ok, frame = self.cap.read()

            if no_new_frame_yet:
                if not self._closed:
                    self.root.after(10, self._update_loop)
                return

            if ok and frame is not None:
                self.failed_reads_count = 0
                self._cam_err_shown = False
                self._cam_retry_attempts = 0
                show_preview = bool(getattr(self, "var_show_preview", None) is None or self.var_show_preview.get())
                self._preview_counter += 1
                should_render_preview = self.recorder.is_recording or (
                    show_preview and (self._preview_counter % max(int(prof["preview_stride"]), 1) == 0)
                )

                t_mp0 = time.perf_counter()
                try:
                    landmarks_px, frame = self.tracker.detect(frame, draw=should_render_preview)
                except Exception as exc:
                    if not isinstance(self.tracker, MediaPipeHandTracker):
                        print(f"[Tracker] Loi runtime ({exc}); chuyen ve CPU (MediaPipe)...")
                        try:
                            self.tracker.close()
                        except Exception:
                            pass
                        inf_sz = int(prof["inference_size"])
                        self.tracker = create_hand_tracker(
                            backend="cpu",
                            max_num_hands=MAX_NUM_HANDS,
                            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
                            inference_width=inf_sz,
                            inference_height=inf_sz,
                            enable_landmark_smoothing=self._enable_landmark_smoothing,
                        )
                        self._tracker_backend = "cpu"
                        setattr(self.app, "tracker_backend", "cpu")
                        if hasattr(self, "var_backend"):
                            self.var_backend.set("cpu")
                        if hasattr(self, "lbl_backend_status"):
                            self.lbl_backend_status.configure(
                                text=f"{getattr(self.tracker, 'active_backend', 'cpu')} (runtime fallback)"
                            )
                        try:
                            landmarks_px, frame = self.tracker.detect(frame, draw=should_render_preview)
                        except Exception:
                            landmarks_px = None
                    else:
                        landmarks_px = None
                mp_ms = (time.perf_counter() - t_mp0) * 1000.0

                if landmarks_px is not None:
                    self._last_hand_seen_time = time.perf_counter()
                    self._frame_counter += 1
                    lms_3d = getattr(self.tracker, "last_landmarks_3d", None)
                    world_lms = getattr(self.tracker, "last_world_landmarks", None)
                    arena_enabled = bool(getattr(self, "var_live_arena", None) is None or self.var_live_arena.get())
                    if arena_enabled:
                        refresh_arena = (self._frame_counter % 3 == 1) or (self._cached_arena_preds is None)
                        info = self.app.process_landmarks(
                            landmarks_px,
                            include_arena=refresh_arena,
                            landmarks_3d=lms_3d,
                            world_landmarks=world_lms,
                        )
                        if refresh_arena:
                            self._cached_arena_preds = info.get("arena_preds")
                        else:
                            info["arena_preds"] = self._cached_arena_preds
                    else:
                        info = self.app.process_landmarks(
                            landmarks_px,
                            include_arena=False,
                            landmarks_3d=lms_3d,
                            world_landmarks=world_lms,
                        )
                        info["arena_preds"] = None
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
                if should_render_preview:
                    draw_debug_annotations_on_frame(frame, landmarks_px, telemetry)
                    if self.recorder.is_recording:
                        self.recorder.write(frame)
                    if show_preview:
                        preview_bgr = cv2.resize(frame, (480, 280), interpolation=cv2.INTER_NEAREST)
                        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
                        self._photo_image = ImageTk.PhotoImage(image=Image.fromarray(preview_rgb))
                        self.cam_label.configure(image=self._photo_image)

                # Update 5-Model Live Arena cards (dirty-checked)
                arena = telemetry.get("arena_preds") or {}
                active_pid = telemetry.get("pose_id")
                arena_enabled = bool(getattr(self, "var_live_arena", None) is None or self.var_live_arena.get())
                for idx, key in enumerate(["knn", "dt", "nb", "lr", "svm"], start=1):
                    btn = self.arena_cards[key]
                    p = arena.get(key)
                    if not arena_enabled and key != self.app.active_model_key:
                        self._set_widget_if_changed(
                            f"arena_{key}", btn, text=f"[{idx}] {key.upper()}\nOFF\n--", bg="#1e293b", fg="#64748b"
                        )
                    elif p is None:
                        bg_c = "#1d4ed8" if key == self.app.active_model_key else "#1e293b"
                        fg_c = "#ffffff" if key == self.app.active_model_key else "#cbd5e1"
                        self._set_widget_if_changed(
                            f"arena_{key}", btn, text=f"[{idx}] {key.upper()}\n--\n--", bg=bg_c, fg=fg_c
                        )
                    else:
                        pid = p["pose_id"]
                        short = POSE_CLASSES[pid].replace("_POSE", "")[:9]
                        pconf = p["confidence"] * 100.0
                        if key == self.app.active_model_key:
                            bg_c, fg_c = "#1d4ed8", "#ffffff"
                        elif pid == active_pid:
                            bg_c, fg_c = "#14532d", "#bbf7d0"
                        else:
                            bg_c, fg_c = "#78350f", "#fde68a"
                        self._set_widget_if_changed(
                            f"arena_{key}",
                            btn,
                            text=f"[{idx}] {key.upper()}\n{short}\n{pconf:.0f}%",
                            bg=bg_c,
                            fg=fg_c,
                        )

                act = telemetry["action"]
                self._append_command_log(act, telemetry["pose_name"], telemetry["confidence"])

                selected_tab = ""
                if not self.is_mini:
                    try:
                        selected_tab = str(self.notebook.select())
                    except Exception:
                        selected_tab = ""

                if not self.is_mini and selected_tab == str(self.tab_monitor):
                    act_color = "#94a3b8" if act in ("NONE", "CLUTCH_IDLE") else ("#38bdf8" if act == "CURSOR_MOVE" else "#fbbf24")
                    self._set_widget_if_changed("lbl_act", self.lbl_current_action, text=act, fg=act_color)
                    self._set_widget_if_changed("lbl_desc", self.lbl_action_desc, text=telemetry["action_vi"])
                    if self.last_meaningful_action != "NONE":
                        self._set_widget_if_changed(
                            "lbl_last",
                            self.lbl_last_triggered,
                            text=f"Lệnh gần nhất: {self.last_meaningful_action} (lúc {self.last_meaningful_time})",
                        )

                    f_names = ("Cái", "Trỏ", "Giữa", "Áp", "Út")
                    for idx_p, (f_lbl, fname, f_val) in enumerate(zip(self.finger_pills, f_names, telemetry["fingers_up"])):
                        if f_val:
                            self._set_widget_if_changed(
                                f"pill_{idx_p}", f_lbl, text=f"{fname}: 1", bg="#14532d", fg="#86efac"
                            )
                        else:
                            self._set_widget_if_changed(
                                f"pill_{idx_p}", f_lbl, text=f"{fname}: 0", bg="#1e293b", fg="#64748b"
                            )

                    self._set_widget_if_changed(
                        "lbl_pose_conf",
                        self.lbl_pose_conf,
                        text=(
                            f"[{telemetry['model_key']}] {telemetry['pose_name']} ({telemetry['confidence']*100:.1f}%) | "
                            f"{self.smooth_fps:.1f} FPS | MP:{mp_ms:.1f}ms ML:{telemetry['ml_ms']:.2f}ms"
                        ),
                    )
                    self._set_widget_if_changed(
                        "lbl_distances",
                        self.lbl_distances,
                        text=f"d(Cái-Trỏ)={telemetry['pinch_dist_px']:4.1f}px | d(Cái-Giữa)={telemetry['thumb_middle_dist_px']:4.1f}px",
                    )

                if not self.is_mini and selected_tab == str(self.tab_gestures) and active_pid != self._last_highlighted_pose:
                    for pid, r_lbl in self.gesture_rows.items():
                        if pid == active_pid:
                            r_lbl.configure(bg="#1d4ed8", fg="#ffffff")
                        else:
                            r_lbl.configure(bg="#1e293b", fg="#e2e8f0")
                    self._last_highlighted_pose = active_pid
            else:
                self.failed_reads_count += 1
                cam_unopened = self.cap is None or not self.cap.isOpened()
                if (cam_unopened or self.failed_reads_count > 20) and not self._cam_err_shown:
                    self._cam_err_shown = True
                    if bool(getattr(self, "var_show_preview", None) is None or self.var_show_preview.get()):
                        err_canvas = np.full((280, 480, 3), (45, 20, 25), dtype=np.uint8)
                        msg = (
                            "Khong tim thay Webcam / thieu driver"
                            if cam_unopened
                            else "Dang cho tin hieu Camera..."
                        )
                        cv2.putText(
                            err_canvas,
                            msg,
                            (38 if cam_unopened else 105, 145),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.62,
                            (100, 200, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        err_rgb = cv2.cvtColor(err_canvas, cv2.COLOR_BGR2RGB)
                        self._photo_image = ImageTk.PhotoImage(image=Image.fromarray(err_rgb))
                        self.cam_label.configure(image=self._photo_image)
                    if cam_unopened and hasattr(self, "lbl_last_triggered"):
                        self.lbl_last_triggered.configure(
                            text="Không tìm thấy Webcam / thiếu driver Camera"
                        )
                if cam_unopened and self._cam_retry_attempts < 2:
                    now_retry = time.monotonic()
                    if (now_retry - self._last_cam_retry_ts) >= 5.0:
                        self._cam_retry_attempts += 1
                        self._last_cam_retry_ts = now_retry
                        self._open_camera()
                        self._cam_err_shown = False
        except tk.TclError:
            return
        except Exception as exc:
            print(f"[UI] Loi vong lap cap nhat: {exc}")

        if not self._closed:
            is_idle = (time.perf_counter() - self._last_hand_seen_time) >= IDLE_STANDBY_DELAY_SEC
            target_fps = prof["idle_fps"] if is_idle else prof["target_fps"]
            work_ms = (time.perf_counter() - t_loop0) * 1000.0
            delay_ms = max(8, int(round(1000.0 / max(target_fps, 1) - work_ms)))
            self.root.after(delay_ms, self._update_loop)

    def run(self):
        self._bring_to_front()
        self.root.after(16, self._update_loop)
        self.root.mainloop()

    def _release_resources(self):
        try:
            if hasattr(self.app, "controller") and hasattr(self.app.controller, "close"):
                self.app.controller.close()
        except Exception:
            pass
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
