"""
Standalone Lightweight Webcam Test-Set Recorder UI.

Zero ML imports at startup (no sklearn, no src.models, no src.controller).
MediaPipeHandTracker is lazy-loaded only when the user enables "Skeleton MediaPipe".
Saved MP4 clips contain 100% clean, raw mirrored BGR frames (no ROI/countdown/skeleton overlays).
"""

import argparse
from collections import deque
import math
import os
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Optional
import cv2
import numpy as np
from PIL import Image, ImageTk

from src.config import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    ROI_MARGIN_X,
    ROI_MARGIN_Y,
)
from src.test_dataset_io import (
    DEFAULT_TEST_SETS_DIR,
    LabelSpec,
    TestSessionManifest,
    get_label_spec,
    get_label_specs,
)

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None


BG_DARK = "#0f172a"
BG_PANEL = "#1e293b"
BG_ELEVATED = "#334155"
FG_PRIMARY = "#f8fafc"
FG_MUTED = "#cbd5e1"
ACCENT_CYAN = "#0284c7"
ACCENT_CYAN_LIGHT = "#38bdf8"
ACCENT_GREEN = "#16a34a"
ACCENT_GREEN_DIM = "#166534"
ACCENT_RED = "#dc2626"
ACCENT_AMBER = "#d97706"


def _play_beep(freq: int = 880, duration_ms: int = 90) -> None:
    """Play a short non-blocking beep on Windows without blocking the UI thread."""
    if winsound is None:
        return

    def _run():
        try:
            winsound.Beep(int(freq), int(duration_ms))
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def _create_mediapipe_tracker():
    """Lazy-import MediaPipeHandTracker only when user enables skeleton preview."""
    from src.hand_tracker import MediaPipeHandTracker

    return MediaPipeHandTracker(
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )


class RawCameraCapture:
    """Pure-OpenCV threaded webcam reader with horizontal mirroring matching runtime."""

    def __init__(self, camera_index: int = 0, width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT):
        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)
        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._ok: bool = False
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self.start()

    def start(self) -> None:
        self.stop()
        self._ok = False
        self._latest_frame = None
        if sys.platform == "win32":
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(self.camera_index)
        else:
            self.cap = cv2.VideoCapture(self.camera_index)
        if self.cap is None or not self.cap.isOpened():
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            return
        for prop, val in (
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
            (cv2.CAP_PROP_FRAME_WIDTH, self.width),
            (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
            (cv2.CAP_PROP_FPS, 30),
            (cv2.CAP_PROP_BUFFERSIZE, 1),
        ):
            try:
                self.cap.set(prop, val)
            except Exception:
                pass
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running and self.cap is not None and self.cap.isOpened():
            ok, frame = self.cap.read()
            if ok and frame is not None:
                flipped = cv2.flip(frame, 1)
                with self._lock:
                    self._ok = True
                    self._latest_frame = flipped
            else:
                time.sleep(0.005)

    def isOpened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if not self._ok or self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


class RawVideoWriter:
    """Pure-OpenCV MP4 writer for clean raw webcam test clips."""

    def __init__(self):
        self._writer: Optional[cv2.VideoWriter] = None
        self.output_path: Optional[Path] = None
        self.frame_size: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT)
        self.is_recording: bool = False
        self.frame_count: int = 0

    def start(self, output_path: Path, fps: float = 25.0, frame_size: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT)) -> None:
        self.stop()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), frame_size)
        if not writer.isOpened():
            alt_path = output_path.with_suffix(".avi")
            writer = cv2.VideoWriter(str(alt_path), cv2.VideoWriter_fourcc(*"XVID"), float(fps), frame_size)
            output_path = alt_path
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {output_path}")
        self._writer = writer
        self.output_path = output_path
        self.frame_size = frame_size
        self.is_recording = True
        self.frame_count = 0

    def write(self, frame_bgr: np.ndarray) -> None:
        if self.is_recording and self._writer is not None:
            if (frame_bgr.shape[1], frame_bgr.shape[0]) != self.frame_size:
                frame_bgr = cv2.resize(frame_bgr, self.frame_size)
            self._writer.write(frame_bgr)
            self.frame_count += 1

    def stop(self) -> Optional[Path]:
        saved = self.output_path
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self.is_recording = False
        return saved


class WebcamTestRecorderUI:
    """Standalone desktop UI for recording labeled webcam test sets."""

    def __init__(
        self,
        camera_index: int = 0,
        root_dir: Path = DEFAULT_TEST_SETS_DIR,
        session_dir: Optional[Path] = None,
        auto_open_camera: bool = True,
    ):
        self.root_dir = Path(root_dir)
        if session_dir is not None and (Path(session_dir) / "manifest.json").exists():
            self.manifest = TestSessionManifest.load_session(Path(session_dir))
        else:
            self.manifest = TestSessionManifest.create_session(root_dir=self.root_dir)

        self.root = tk.Tk()
        self.root.title("Touchless HMI — Ghi Bộ Test Webcam Độc Lập")
        self.root.configure(bg=BG_DARK)
        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        win_w = min(1200, max(scr_w - 40, 640))
        win_h = min(780, max(scr_h - 60, 480))
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.minsize(min(1060, win_w), min(700, win_h))

        self.camera_index_var = tk.IntVar(value=int(camera_index))
        self.subject_var = tk.StringVar(value=self.manifest.default_subject)
        self.lighting_var = tk.StringVar(value=self.manifest.default_lighting or "normal")
        self.beep_var = tk.BooleanVar(value=True)
        self.show_roi_var = tk.BooleanVar(value=True)
        self.show_skeleton_var = tk.BooleanVar(value=False)

        self.active_tier: str = "pose"
        self.active_label_key: str = get_label_specs("pose")[0].label_key
        self.combo_label_var = tk.StringVar(value=self.active_label_key)
        self.countdown_var = tk.IntVar(value=3)
        self.duration_var = tk.StringVar(value="3s")
        self.filter_mode_var = tk.StringVar(value="all")

        self.state: str = "IDLE"  # IDLE | COUNTDOWN | RECORDING | REPLAY
        self._closed: bool = False
        self._after_id: Optional[str] = None
        self._photo_image = None

        self.cap: Optional[RawCameraCapture] = None
        self._no_cam_rendered: bool = False
        self.writer = RawVideoWriter()
        self._skeleton_tracker = None

        self._frame_times: deque[float] = deque(maxlen=40)
        self._countdown_end: float = 0.0
        self._last_beep_sec: Optional[int] = None
        self._rec_start_time: float = 0.0
        self._rec_target_sec: Optional[float] = None
        self._pending_clip_id: Optional[str] = None
        self._pending_clip_path: Optional[Path] = None
        self._pending_spec: Optional[LabelSpec] = None
        self._rec_frame_size: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT)

        self._replay_cap: Optional[cv2.VideoCapture] = None
        self._replay_clip: Optional[dict] = None
        self._replay_next_ts: float = 0.0
        self._replay_fps: float = 25.0

        self._chip_buttons: dict[str, tk.Button] = {}
        self._build_styles()
        self._build_widgets()
        self._bind_hotkeys()
        self._sync_label_ui()
        self._refresh_clip_table()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        if auto_open_camera:
            self._open_camera()

    def _build_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.Treeview",
            background=BG_DARK,
            foreground=FG_PRIMARY,
            fieldbackground=BG_DARK,
            rowheight=24,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=BG_ELEVATED,
            foreground=FG_PRIMARY,
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Dark.Treeview", background=[("selected", ACCENT_CYAN)])

    def _build_widgets(self) -> None:
        # 1. Top Session & Camera Bar
        top_bar = tk.Frame(self.root, bg=BG_PANEL, padx=10, pady=7)
        top_bar.pack(fill=tk.X)

        self.session_lbl = tk.Label(
            top_bar,
            text=f"📁 Session: {self.manifest.session_name}",
            bg=BG_PANEL,
            fg=ACCENT_CYAN_LIGHT,
            font=("Segoe UI", 10, "bold"),
        )
        self.session_lbl.pack(side=tk.LEFT, padx=(0, 8))

        for txt, cmd in (
            ("Session mới", self._on_new_session),
            ("Mở session", self._on_open_session),
            ("Mở thư mục", self._on_open_folder),
        ):
            tk.Button(
                top_bar,
                text=txt,
                command=cmd,
                bg=BG_ELEVATED,
                fg=FG_PRIMARY,
                relief=tk.FLAT,
                padx=8,
                pady=3,
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.LEFT, padx=2)

        tk.Label(top_bar, text="Cam:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(12, 2))
        tk.Spinbox(
            top_bar,
            from_=0,
            to=5,
            width=3,
            textvariable=self.camera_index_var,
            bg=BG_DARK,
            fg=FG_PRIMARY,
            buttonbackground=BG_ELEVATED,
            relief=tk.FLAT,
        ).pack(side=tk.LEFT)
        tk.Button(
            top_bar,
            text="Đổi Cam",
            command=self._open_camera,
            bg=BG_ELEVATED,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=6,
            pady=2,
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(3, 10))

        tk.Label(top_bar, text="Người quay:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Entry(
            top_bar,
            textvariable=self.subject_var,
            width=10,
            bg=BG_DARK,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
        ).pack(side=tk.LEFT, padx=(3, 8))

        tk.Label(top_bar, text="Ánh sáng:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        ttk.Combobox(
            top_bar,
            textvariable=self.lighting_var,
            values=("normal", "bright", "low_light", "backlit", "mixed"),
            width=9,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(3, 10))

        for txt, var, cmd in (
            ("Beep", self.beep_var, None),
            ("Khung ROI", self.show_roi_var, None),
            ("Skeleton MediaPipe", self.show_skeleton_var, self._on_toggle_skeleton),
        ):
            tk.Checkbutton(
                top_bar,
                text=txt,
                variable=var,
                command=cmd,
                bg=BG_PANEL,
                fg=FG_PRIMARY,
                selectcolor=BG_DARK,
                activebackground=BG_PANEL,
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.LEFT, padx=3)

        # 2. Main Split Content
        body = tk.Frame(self.root, bg=BG_DARK, padx=10, pady=8)
        body.pack(fill=tk.BOTH, expand=True)

        left_col = tk.Frame(body, bg=BG_DARK)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)

        right_col = tk.Frame(body, bg=BG_PANEL, padx=8, pady=8)
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))

        # 2a. Camera / Replay Viewport
        cam_frame = tk.Frame(left_col, bg="#020617", bd=1, relief=tk.SOLID)
        cam_frame.pack()
        self.video_lbl = tk.Label(cam_frame, bg="#020617", width=CAMERA_WIDTH, height=CAMERA_HEIGHT)
        self.video_lbl.pack()

        # 2b. 2-Tier Label Selector Bar (Thanh lựa chọn nhãn hành động)
        selector_box = tk.Frame(left_col, bg=BG_PANEL, padx=8, pady=6)
        selector_box.pack(fill=tk.X, pady=(6, 0))

        row_top = tk.Frame(selector_box, bg=BG_PANEL)
        row_top.pack(fill=tk.X)

        self.pose_tier_btn = tk.Button(
            row_top,
            text="🎯 Pose (11)",
            command=lambda: self.set_tier("pose"),
            bg=ACCENT_CYAN,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        )
        self.pose_tier_btn.pack(side=tk.LEFT)

        self.action_tier_btn = tk.Button(
            row_top,
            text="⚡ Action OS (25)",
            command=lambda: self.set_tier("action"),
            bg=BG_ELEVATED,
            fg=FG_MUTED,
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        )
        self.action_tier_btn.pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(row_top, text="Nhãn:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.label_combo = ttk.Combobox(row_top, textvariable=self.combo_label_var, state="readonly", width=28)
        self.label_combo.pack(side=tk.LEFT, padx=4)
        self.label_combo.bind("<<ComboboxSelected>>", self._on_combo_selected)

        tk.Button(
            row_top,
            text="◀ Trước",
            command=lambda: self.step_label(-1),
            bg=BG_ELEVATED,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=7,
            pady=3,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=2)
        tk.Button(
            row_top,
            text="Tiếp ▶",
            command=lambda: self.step_label(1),
            bg=BG_ELEVATED,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=7,
            pady=3,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=2)

        self.guide_lbl = tk.Label(
            selector_box,
            text="",
            bg="#0b1220",
            fg="#fde68a",
            anchor=tk.W,
            justify=tk.LEFT,
            padx=8,
            pady=5,
            wraplength=615,
            font=("Segoe UI", 9),
        )
        self.guide_lbl.pack(fill=tk.X, pady=(6, 5))

        # Scrollable Chip Grid for quick 1-click label selection & count visibility
        chip_container = tk.Frame(selector_box, bg=BG_DARK, height=92)
        chip_container.pack(fill=tk.X)
        chip_container.pack_propagate(False)

        self.chip_canvas = tk.Canvas(chip_container, bg=BG_DARK, highlightthickness=0)
        chip_scroll = ttk.Scrollbar(chip_container, orient=tk.VERTICAL, command=self.chip_canvas.yview)
        self.chip_inner = tk.Frame(self.chip_canvas, bg=BG_DARK)
        self.chip_inner.bind(
            "<Configure>",
            lambda _e: self.chip_canvas.configure(scrollregion=self.chip_canvas.bbox("all")),
        )
        self.chip_canvas.create_window((0, 0), window=self.chip_inner, anchor="nw")
        self.chip_canvas.configure(yscrollcommand=chip_scroll.set)
        self.chip_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        chip_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # 2c. Recording Controls Bar
        rec_bar = tk.Frame(left_col, bg=BG_PANEL, padx=8, pady=7)
        rec_bar.pack(fill=tk.X, pady=(6, 0))

        tk.Label(rec_bar, text="Đếm ngược:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        ttk.Combobox(
            rec_bar,
            textvariable=self.countdown_var,
            values=(0, 2, 3, 5),
            width=4,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(3, 10))

        tk.Label(rec_bar, text="Thời lượng:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.duration_combo = ttk.Combobox(
            rec_bar,
            textvariable=self.duration_var,
            values=("2s", "3s", "4s", "5s", "Thủ công"),
            width=9,
            state="readonly",
        )
        self.duration_combo.pack(side=tk.LEFT, padx=(3, 12))

        self.rec_btn = tk.Button(
            rec_bar,
            text="● BẮT ĐẦU GHI [Space]",
            command=self.start_or_stop_recording,
            bg=ACCENT_RED,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=14,
            pady=5,
            font=("Segoe UI", 9, "bold"),
        )
        self.rec_btn.pack(side=tk.LEFT, padx=3)

        self.cancel_btn = tk.Button(
            rec_bar,
            text="✕ Hủy [Esc]",
            command=self.cancel_active,
            bg=BG_ELEVATED,
            fg=FG_MUTED,
            relief=tk.FLAT,
            padx=10,
            pady=5,
            font=("Segoe UI", 9, "bold"),
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=3)

        self.status_lbl = tk.Label(
            rec_bar,
            text="Sẵn sàng",
            bg=BG_PANEL,
            fg=ACCENT_CYAN_LIGHT,
            font=("Segoe UI", 8, "bold"),
        )
        self.status_lbl.pack(side=tk.RIGHT)

        # 3. Right Column: Coverage + Clip Table + Actions
        self.coverage_lbl = tk.Label(
            right_col,
            text="Tổng: 0 clip",
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            anchor=tk.W,
            font=("Segoe UI", 9, "bold"),
        )
        self.coverage_lbl.pack(fill=tk.X, pady=(0, 6))

        filter_row = tk.Frame(right_col, bg=BG_PANEL)
        filter_row.pack(fill=tk.X, pady=(0, 6))
        for txt, val in (("Tất cả clip", "all"), ("Chỉ nhãn đang chọn", "current")):
            tk.Radiobutton(
                filter_row,
                text=txt,
                value=val,
                variable=self.filter_mode_var,
                command=self._refresh_clip_table,
                bg=BG_PANEL,
                fg=FG_MUTED,
                selectcolor=BG_DARK,
                activebackground=BG_PANEL,
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=(0, 8))

        self.back_cam_btn = tk.Button(
            filter_row,
            text="⬅ Quay lại Camera",
            command=self.stop_replay,
            bg=ACCENT_CYAN,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=8,
            pady=2,
            font=("Segoe UI", 8, "bold"),
        )

        tree_frame = tk.Frame(right_col, bg=BG_DARK)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("clip_id", "tier", "label", "dur", "fps", "subject")
        self.clip_tree = ttk.Treeview(tree_frame, columns=cols, show="headings", style="Dark.Treeview")
        for col, title, w in (
            ("clip_id", "ID", 76),
            ("tier", "Tầng", 56),
            ("label", "Nhãn", 168),
            ("dur", "Giây", 48),
            ("fps", "FPS", 46),
            ("subject", "Người", 68),
        ):
            self.clip_tree.heading(col, text=title)
            self.clip_tree.column(col, width=w, anchor=tk.W)

        tree_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.clip_tree.yview)
        self.clip_tree.configure(yscrollcommand=tree_scroll.set)
        self.clip_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        clip_actions = tk.Frame(right_col, bg=BG_PANEL)
        clip_actions.pack(fill=tk.X, pady=(8, 0))
        for txt, cmd, col in (
            ("▶ Phát lại", self._on_replay_selected, ACCENT_CYAN),
            ("🏷 Đổi sang nhãn đang chọn", self._on_relabel_selected, ACCENT_AMBER),
            ("🗑 Xóa clip", self._on_delete_selected, ACCENT_RED),
        ):
            tk.Button(
                clip_actions,
                text=txt,
                command=cmd,
                bg=col,
                fg=FG_PRIMARY,
                relief=tk.FLAT,
                padx=8,
                pady=5,
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)

        tk.Label(
            right_col,
            text="Phím tắt: [Space] Quay/Dừng | [Esc] Hủy | [←/→] Đổi nhãn | [F2] Đổi Pose/Action",
            bg=BG_PANEL,
            fg="#94a3b8",
            font=("Segoe UI", 8),
        ).pack(fill=tk.X, pady=(6, 0))

    def _is_text_input_focused(self, event) -> bool:
        return isinstance(getattr(event, "widget", None), (tk.Entry, ttk.Entry, tk.Spinbox, ttk.Combobox))

    def _bind_hotkeys(self) -> None:
        self.root.bind("<space>", lambda e: None if self._is_text_input_focused(e) else self.start_or_stop_recording())
        self.root.bind("<Escape>", lambda _e: self.cancel_active())
        self.root.bind("<Left>", lambda e: None if self._is_text_input_focused(e) else self.step_label(-1))
        self.root.bind("<Right>", lambda e: None if self._is_text_input_focused(e) else self.step_label(1))
        self.root.bind("<F2>", lambda _e: self.set_tier("action" if self.active_tier == "pose" else "pose"))

    def _open_camera(self) -> None:
        if self.cap is not None:
            self.cap.stop()
            self.cap = None
        self._no_cam_rendered = False
        self.cap = RawCameraCapture(camera_index=self.camera_index_var.get(), width=CAMERA_WIDTH, height=CAMERA_HEIGHT)
        self._frame_times.clear()
        if self.cap is None or not self.cap.isOpened():
            self._show_missing_camera_notice()

    def _show_missing_camera_notice(self) -> None:
        if not self._no_cam_rendered:
            self._no_cam_rendered = True
            err_frame = np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), (35, 20, 24), dtype=np.uint8)
            cv2.putText(
                err_frame,
                "Khong tim thay Webcam / thieu driver Camera",
                (55, CAMERA_HEIGHT // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (120, 210, 255),
                2,
                cv2.LINE_AA,
            )
            self._render_preview_image(err_frame)
        self.status_lbl.configure(text="Không tìm thấy Camera / thiếu driver")

    def _on_toggle_skeleton(self) -> None:
        if self.show_skeleton_var.get():
            if self._skeleton_tracker is None:
                self._skeleton_tracker = _create_mediapipe_tracker()
        else:
            if self._skeleton_tracker is not None:
                try:
                    self._skeleton_tracker.close()
                except Exception:
                    pass
                self._skeleton_tracker = None

    def set_tier(self, tier: str) -> None:
        if tier not in ("pose", "action"):
            return
        self.active_tier = tier
        specs = get_label_specs(tier)
        self.active_label_key = specs[0].label_key
        if self.duration_var.get() != "Thủ công":
            self.duration_var.set("3s" if tier == "pose" else "4s")
        self._sync_label_ui()
        if self.filter_mode_var.get() == "current":
            self._refresh_clip_table()

    def select_label(self, label_key: str) -> None:
        get_label_spec(self.active_tier, label_key)
        self.active_label_key = label_key
        self._sync_label_ui()
        if self.filter_mode_var.get() == "current":
            self._refresh_clip_table()

    def step_label(self, delta: int) -> None:
        specs = get_label_specs(self.active_tier)
        keys = [s.label_key for s in specs]
        idx = keys.index(self.active_label_key) if self.active_label_key in keys else 0
        self.select_label(keys[(idx + delta) % len(keys)])

    def _on_combo_selected(self, _event=None) -> None:
        val = self.combo_label_var.get()
        if val:
            self.select_label(val)

    def _sync_label_ui(self) -> None:
        if self.active_tier == "pose":
            self.pose_tier_btn.configure(bg=ACCENT_CYAN, fg=FG_PRIMARY)
            self.action_tier_btn.configure(bg=BG_ELEVATED, fg=FG_MUTED)
        else:
            self.pose_tier_btn.configure(bg=BG_ELEVATED, fg=FG_MUTED)
            self.action_tier_btn.configure(bg=ACCENT_CYAN, fg=FG_PRIMARY)

        specs = get_label_specs(self.active_tier)
        keys = [s.label_key for s in specs]
        self.label_combo.configure(values=keys)
        self.combo_label_var.set(self.active_label_key)

        spec = get_label_spec(self.active_tier, self.active_label_key)
        self.guide_lbl.configure(text=f"Hướng dẫn ({spec.label_key}): {spec.guide_vi}")
        self._rebuild_label_chips(specs)

    def _rebuild_label_chips(self, specs: list[LabelSpec]) -> None:
        for child in self.chip_inner.winfo_children():
            child.destroy()
        self._chip_buttons.clear()

        counts = self.manifest.count_by_label(self.active_tier)
        cols = 3 if self.active_tier == "action" else 4
        for idx, spec in enumerate(specs):
            cnt = counts.get(spec.label_key, 0)
            is_active = spec.label_key == self.active_label_key
            if is_active:
                bg = ACCENT_CYAN
                fg = FG_PRIMARY
            elif cnt > 0:
                bg = ACCENT_GREEN_DIM
                fg = FG_PRIMARY
            else:
                bg = BG_ELEVATED
                fg = FG_MUTED

            short = spec.display_name if self.active_tier == "pose" else spec.label_key
            btn = tk.Button(
                self.chip_inner,
                text=f"{short} [{cnt}]",
                command=lambda k=spec.label_key: self.select_label(k),
                bg=bg,
                fg=fg,
                relief=tk.FLAT,
                padx=6,
                pady=3,
                anchor=tk.W,
                font=("Segoe UI", 8, "bold" if is_active else "normal"),
            )
            btn.grid(row=idx // cols, column=idx % cols, padx=2, pady=2, sticky="ew")
            self._chip_buttons[spec.label_key] = btn
        for c in range(cols):
            self.chip_inner.grid_columnconfigure(c, weight=1)

    def _refresh_clip_table(self) -> None:
        cov = self.manifest.coverage_summary()
        self.coverage_lbl.configure(
            text=(
                f"Tổng: {cov['total_clips']} clip | "
                f"Pose: {cov['pose_covered']}/{cov['pose_total']} ({cov['pose_clips']} clip) | "
                f"Action: {cov['action_covered']}/{cov['action_total']} ({cov['action_clips']} clip)"
            )
        )
        self.session_lbl.configure(text=f"📁 Session: {self.manifest.session_name}")

        for item in self.clip_tree.get_children():
            self.clip_tree.delete(item)

        only_current = self.filter_mode_var.get() == "current"
        for clip in reversed(self.manifest.clips):
            if only_current and (
                clip.get("label_type") != self.active_tier or clip.get("label_key") != self.active_label_key
            ):
                continue
            self.clip_tree.insert(
                "",
                tk.END,
                iid=clip["clip_id"],
                values=(
                    clip["clip_id"],
                    clip["label_type"],
                    clip["label_key"],
                    f"{float(clip.get('duration_sec', 0.0)):.1f}s",
                    f"{float(clip.get('fps', 0.0)):.0f}",
                    clip.get("subject", ""),
                ),
            )
        self._rebuild_label_chips(get_label_specs(self.active_tier))

    def _parse_duration_sec(self) -> Optional[float]:
        raw = self.duration_var.get().strip().lower()
        if raw.endswith("s"):
            try:
                return float(raw[:-1])
            except ValueError:
                return None
        return None

    def _estimate_live_fps(self) -> float:
        if len(self._frame_times) >= 5:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 0.05:
                fps = (len(self._frame_times) - 1) / span
                return float(np.clip(fps, 10.0, 30.0))
        return 25.0

    def start_or_stop_recording(self) -> None:
        if self.state == "REPLAY":
            self.stop_replay()
        if self.state == "IDLE":
            if self.cap is None or not self.cap.isOpened():
                self.status_lbl.configure(text="Không thể ghi: chưa kết nối Camera")
                return
            cd = max(int(self.countdown_var.get()), 0)
            self._pending_spec = get_label_spec(self.active_tier, self.active_label_key)
            if cd > 0:
                self.state = "COUNTDOWN"
                self._countdown_end = time.monotonic() + cd
                self._last_beep_sec = None
                self.rec_btn.configure(text="⏳ ĐANG ĐẾM NGƯỢC...", bg=ACCENT_AMBER)
                self.status_lbl.configure(text=f"Chuẩn bị {self._pending_spec.label_key}...")
            else:
                self._begin_recording()
        elif self.state == "COUNTDOWN":
            self.cancel_active()
        elif self.state == "RECORDING":
            self.stop_recording(save=True)

    def _begin_recording(self) -> None:
        if self._pending_spec is None:
            self._pending_spec = get_label_spec(self.active_tier, self.active_label_key)
        spec = self._pending_spec
        clip_id, out_path = self.manifest.allocate_clip_path(spec.label_type, spec.label_key)
        frame_size = (CAMERA_WIDTH, CAMERA_HEIGHT)
        if self.cap is not None:
            ok, probe = self.cap.read()
            if ok and probe is not None:
                frame_size = (int(probe.shape[1]), int(probe.shape[0]))
        self._rec_frame_size = frame_size
        fps_init = self._estimate_live_fps()
        self.writer.start(out_path, fps=fps_init, frame_size=frame_size)
        self._pending_clip_id = clip_id
        self._pending_clip_path = self.writer.output_path
        self._rec_start_time = time.monotonic()
        self._rec_target_sec = self._parse_duration_sec()
        self.state = "RECORDING"
        self.rec_btn.configure(text="■ DỪNG & LƯU [Space]", bg=ACCENT_AMBER)
        self.status_lbl.configure(text=f"Đang ghi {spec.label_key}...")
        if self.beep_var.get():
            _play_beep(1175, 130)

    def stop_recording(self, save: bool = True) -> Optional[dict]:
        if self.state != "RECORDING":
            return None
        elapsed = max(time.monotonic() - self._rec_start_time, 0.01)
        frame_count = self.writer.frame_count
        saved_path = self.writer.stop()
        clip_id = self._pending_clip_id
        spec = self._pending_spec
        self._pending_clip_id = None
        self._pending_clip_path = None
        self._pending_spec = None
        self.state = "IDLE"
        self.rec_btn.configure(text="● BẮT ĐẦU GHI [Space]", bg=ACCENT_RED)

        if not save or frame_count == 0 or saved_path is None or clip_id is None or spec is None:
            if saved_path is not None and Path(saved_path).exists():
                Path(saved_path).unlink()
            self.status_lbl.configure(text="Đã hủy clip")
            return None

        measured_fps = float(np.clip(frame_count / elapsed, 5.0, 60.0))
        entry = self.manifest.add_clip(
            clip_id=clip_id,
            video_path=saved_path,
            label_type=spec.label_type,
            label_key=spec.label_key,
            fps=measured_fps,
            width=self._rec_frame_size[0],
            height=self._rec_frame_size[1],
            frame_count=frame_count,
            duration_sec=elapsed,
            mirrored=True,
            subject=self.subject_var.get(),
            lighting=self.lighting_var.get(),
        )
        if self.beep_var.get():
            _play_beep(660, 110)
        self.status_lbl.configure(text=f"Đã lưu {clip_id} ({frame_count}f)")
        self._refresh_clip_table()
        return entry

    def cancel_active(self) -> None:
        if self.state == "COUNTDOWN":
            self.state = "IDLE"
            self._pending_spec = None
            self.rec_btn.configure(text="● BẮT ĐẦU GHI [Space]", bg=ACCENT_RED)
            self.status_lbl.configure(text="Đã hủy đếm ngược")
        elif self.state == "RECORDING":
            self.stop_recording(save=False)
        elif self.state == "REPLAY":
            self.stop_replay()

    def _on_new_session(self) -> None:
        if self.state != "IDLE":
            return
        name = simpledialog.askstring("Session mới", "Nhập tên session (để trống = tự động):", parent=self.root)
        if name is None:
            return
        self.manifest = TestSessionManifest.create_session(
            root_dir=self.root_dir,
            session_name=name or None,
            default_subject=self.subject_var.get(),
            default_lighting=self.lighting_var.get(),
        )
        self._refresh_clip_table()

    def _on_open_session(self) -> None:
        if self.state != "IDLE":
            return
        chosen = filedialog.askdirectory(initialdir=str(self.root_dir), title="Chọn thư mục session")
        if not chosen:
            return
        try:
            self.manifest = TestSessionManifest.load_session(Path(chosen))
            self.subject_var.set(self.manifest.default_subject)
            self.lighting_var.set(self.manifest.default_lighting or "normal")
            self._refresh_clip_table()
        except Exception as exc:
            messagebox.showerror("Không mở được session", str(exc), parent=self.root)

    def _on_open_folder(self) -> None:
        try:
            os.startfile(str(self.manifest.session_dir))
        except Exception as exc:
            messagebox.showinfo("Đường dẫn session", f"{self.manifest.session_dir}\n({exc})", parent=self.root)

    def _selected_clip_id(self) -> Optional[str]:
        sel = self.clip_tree.selection()
        return str(sel[0]) if sel else None

    def _on_replay_selected(self) -> None:
        cid = self._selected_clip_id()
        if not cid:
            return
        clip = self.manifest.get_clip(cid)
        if clip is None:
            return
        path = self.manifest.resolve_clip_path(clip)
        if not path.exists():
            messagebox.showerror("Thiếu file", f"Không tìm thấy {path}", parent=self.root)
            return
        self.cancel_active()
        self._replay_cap = cv2.VideoCapture(str(path))
        if not self._replay_cap.isOpened():
            self._replay_cap = None
            return
        self._replay_clip = clip
        self._replay_fps = float(clip.get("fps") or self._replay_cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self._replay_next_ts = time.monotonic()
        self.state = "REPLAY"
        self.back_cam_btn.pack(side=tk.RIGHT)
        self.status_lbl.configure(text=f"Phát lại {cid}")

    def stop_replay(self) -> None:
        if self._replay_cap is not None:
            self._replay_cap.release()
            self._replay_cap = None
        self._replay_clip = None
        if self.state == "REPLAY":
            self.state = "IDLE"
        self.back_cam_btn.pack_forget()
        self.status_lbl.configure(text="Sẵn sàng")

    def _on_relabel_selected(self) -> None:
        cid = self._selected_clip_id()
        if not cid:
            return
        self.manifest.relabel_clip(cid, self.active_tier, self.active_label_key)
        self._refresh_clip_table()
        self.status_lbl.configure(text=f"Đã đổi nhãn {cid} -> {self.active_label_key}")

    def _on_delete_selected(self) -> None:
        cid = self._selected_clip_id()
        if not cid:
            return
        if self.state == "REPLAY" and self._replay_clip and self._replay_clip.get("clip_id") == cid:
            self.stop_replay()
        self.manifest.delete_clip(cid, remove_file=True)
        self._refresh_clip_table()
        self.status_lbl.configure(text=f"Đã xóa {cid}")

    def _render_preview_image(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo_image = ImageTk.PhotoImage(image=img)
        self.video_lbl.configure(image=self._photo_image, width=frame_bgr.shape[1], height=frame_bgr.shape[0])

    def _draw_preview_overlays(self, frame_bgr: np.ndarray) -> np.ndarray:
        preview = frame_bgr.copy()
        h, w = preview.shape[:2]

        if self.show_roi_var.get():
            x1 = int(w * ROI_MARGIN_X)
            y1 = int(h * ROI_MARGIN_Y)
            x2 = int(w * (1.0 - ROI_MARGIN_X))
            y2 = int(h * (1.0 - ROI_MARGIN_Y))
            cv2.rectangle(preview, (x1, y1), (x2, y2), (56, 189, 248), 1, cv2.LINE_AA)
            cv2.putText(preview, "ACTIVE ROI", (x1 + 6, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (56, 189, 248), 1)

        if self.show_skeleton_var.get() and self._skeleton_tracker is not None:
            _, preview = self._skeleton_tracker.detect(preview, draw=True)

        if self.state == "COUNTDOWN":
            rem = max(self._countdown_end - time.monotonic(), 0.0)
            sec = max(int(math.ceil(rem)), 1)
            overlay = preview.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (15, 23, 42), -1)
            cv2.addWeighted(overlay, 0.45, preview, 0.55, 0, preview)
            label_txt = self._pending_spec.label_key if self._pending_spec else self.active_label_key
            cv2.putText(preview, str(sec), (w // 2 - 28, h // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (56, 189, 248), 6)
            cv2.putText(preview, f"Chuan bi: {label_txt}", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (248, 250, 252), 2)
        elif self.state == "RECORDING":
            elapsed = max(time.monotonic() - self._rec_start_time, 0.0)
            target_str = f"/ {self._rec_target_sec:.1f}s" if self._rec_target_sec else "(Thu cong)"
            label_txt = self._pending_spec.label_key if self._pending_spec else self.active_label_key
            cv2.rectangle(preview, (2, 2), (w - 3, h - 3), (38, 38, 220), 4)
            cv2.rectangle(preview, (0, 0), (w, 38), (15, 23, 42), -1)
            cv2.circle(preview, (20, 19), 7, (38, 38, 239), -1)
            cv2.putText(
                preview,
                f"REC {elapsed:.1f}s {target_str} | {label_txt}",
                (36, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (248, 250, 252),
                2,
            )
            if self._rec_target_sec and self._rec_target_sec > 0:
                frac = min(elapsed / self._rec_target_sec, 1.0)
                cv2.rectangle(preview, (0, h - 8), (int(w * frac), h), (38, 38, 239), -1)

        return preview

    def _tick_once(self) -> None:
        if self._closed:
            return
        now = time.monotonic()

        if self.state == "REPLAY" and self._replay_cap is not None:
            if now >= self._replay_next_ts:
                ok, frame = self._replay_cap.read()
                if not ok or frame is None:
                    self._replay_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._replay_cap.read()
                if ok and frame is not None:
                    clip = self._replay_clip or {}
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (15, 23, 42), -1)
                    cv2.putText(
                        frame,
                        f"REPLAY: {clip.get('clip_id', '')} | {clip.get('label_key', '')}",
                        (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (56, 189, 248),
                        1,
                    )
                    self._render_preview_image(frame)
                self._replay_next_ts = now + 1.0 / max(self._replay_fps, 5.0)
            return

        if self.cap is None or not self.cap.isOpened():
            self._show_missing_camera_notice()
            return
        ok, raw_frame = self.cap.read()
        if not ok or raw_frame is None:
            return
        self._no_cam_rendered = False

        self._frame_times.append(now)

        if self.state == "COUNTDOWN":
            rem = self._countdown_end - now
            if rem <= 0.0:
                self._begin_recording()
            else:
                sec = int(math.ceil(rem))
                if sec != self._last_beep_sec:
                    self._last_beep_sec = sec
                    if self.beep_var.get():
                        _play_beep(784, 70)

        if self.state == "RECORDING":
            # CRITICAL: Write clean unmodified raw frame BEFORE drawing preview overlays.
            self.writer.write(raw_frame)
            if self._rec_target_sec is not None and (now - self._rec_start_time) >= self._rec_target_sec:
                self.stop_recording(save=True)

        preview = self._draw_preview_overlays(raw_frame)
        self._render_preview_image(preview)

    def _schedule_loop(self) -> None:
        if self._closed:
            return
        self._tick_once()
        self._after_id = self.root.after(15, self._schedule_loop)

    def run(self) -> None:
        self._schedule_loop()
        self.root.mainloop()

    def on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.state == "RECORDING":
            self.stop_recording(save=False)
        self.stop_replay()
        if self.cap is not None:
            self.cap.stop()
            self.cap = None
        if self._skeleton_tracker is not None:
            try:
                self._skeleton_tracker.close()
            except Exception:
                pass
            self._skeleton_tracker = None
        try:
            self.root.destroy()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Webcam Test-Set Recorder UI (Pose & OS Actions).")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--root", type=str, default=str(DEFAULT_TEST_SETS_DIR), help="Root directory for test sessions")
    parser.add_argument("--session", type=str, default=None, help="Existing session directory to resume")
    args = parser.parse_args()

    ui = WebcamTestRecorderUI(
        camera_index=args.camera,
        root_dir=Path(args.root),
        session_dir=Path(args.session) if args.session else None,
    )
    ui.run()


if __name__ == "__main__":
    main()
