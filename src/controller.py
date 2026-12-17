"""
Step 6a: System Control, One-Euro & EMA Smoothing, Active ROI Mapping,
Temporal Stabilization, Confidence Gating, Pinch-Anchor Lock, and Scale-Invariant Motion Management
for the 10-Class Natural Ergonomic Gesture System (Point & Pinch + Windows Touch).
"""

import ctypes
import math
import sys
import threading
import time
from typing import Callable, Optional, Sequence
import numpy as np

from src.config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    SMOOTHING_ALPHA,
    ACTION_DELAY,
    VERTICAL_MOTION_THRESHOLD,
    HORIZONTAL_MOTION_THRESHOLD,
    CONFIRM_FRAMES,
    DRAG_HOLD_DURATION,
    DOUBLE_PINCH_WINDOW,
    STATIC_HOLD_DURATION,
    PINCH_APPROACH_RATIO,
    NOMINAL_PALM_REF_PX,
    MIN_ML_CONFIDENCE,
    MULTITASK_MIN_ML_CONFIDENCE,
    MULTITASK_POSE_IDS,
    OPEN_PALM_EXTENDED_MEAN_MIN,
    OPEN_PALM_EXTENDED_COUNT_MIN,
    SWIPE_RECOIL_LOCK_SEC,
    SCROLL_DEADZONE_PX,
    DEFAULT_SCROLL_SENSITIVITY,
    HAND_LOSS_GRACE_SEC,
    ROI_MARGIN_X,
    ROI_MARGIN_Y,
    ONE_EURO_MIN_CUTOFF,
    ONE_EURO_BETA,
    ONE_EURO_D_CUTOFF,
    WRIST_VELOCITY_GATE_MAX,
    PINCH_INDEX_MAX_RATIO,
    PINCH_MIDDLE_MAX_RATIO,
    PINCH_RELEASE_RATIO,
    DRAG_RELEASE_RATIO,
    PINCH_MIDDLE_RELEASE_RATIO,
    POST_PINCH_SUPPRESS_SEC,
    PINCH_EXTENDED_MEAN_MIN,
    INTERACTION_PROFILES,
    DEFAULT_INTERACTION_PROFILE,
    POSE_CLASSES,
    CURSOR_MODES,
    DEFAULT_CURSOR_MODE,
    DEFAULT_DEADZONE_PX,
    DEFAULT_PALM_BLEND,
    DEFAULT_COMFORT_ROI,
    COMFORT_ROI_Y_TOP,
    COMFORT_ROI_Y_BOTTOM,
    DEFAULT_RELATIVE_GAIN,
    DEFAULT_ENABLE_DEPTH_GUARD,
    PINCH_INDEX_3D_MAX_RATIO,
    PINCH_MIDDLE_3D_MAX_RATIO,
    PINCH_3D_MAX_Z_RATIO,
    PINCH_APPROACH_3D_RATIO,
    PROGRESSIVE_DEAD_NORM,
    PROGRESSIVE_MAX_NORM,
    PROGRESSIVE_GAMMA,
    PROGRESSIVE_STOP_VEL_NORM,
    PROGRESSIVE_STOP_REANCHOR_SEC,
    ZOOM_RATE_MIN,
    ZOOM_RATE_MAX,
    VOLUME_RATE_MIN,
    VOLUME_RATE_MAX,
    BRIGHTNESS_RATE_MIN,
    BRIGHTNESS_RATE_MAX,
    BRIGHTNESS_STEP_PCT,
)
from src.features import compute_3d_pinch_metrics, euclidean_distance, soft_finger_extensions
from src.smoothing import (
    CursorSmoother,
    LandmarkOneEuroSmoother,
    OneEuroCursorSmoother,
    RelativeTrackpadMapper,
)

__all__ = [
    "CursorSmoother",
    "LandmarkOneEuroSmoother",
    "OneEuroCursorSmoother",
    "RelativeTrackpadMapper",
    "ProgressiveRateController",
    "ActionDebouncer",
    "VirtualMouseController",
]


class ActionDebouncer:
    """
    Paper Section III-E: Time-based debouncing enforcing a minimum interval (0.4s = 400ms)
    between discrete action triggers to prevent accidental double-activations.
    """

    def __init__(self, delay: float = ACTION_DELAY, time_fn: Callable[[], float] = time.monotonic):
        self.delay = float(delay)
        self.time_fn = time_fn
        self.last_action_time: float = -1e9

    def allow_action(self) -> bool:
        now = float(self.time_fn())
        if now - self.last_action_time >= self.delay:
            self.last_action_time = now
            return True
        return False


class ProgressiveRateController:
    """
    Anchored progressive rate-controller for continuous vertical hand adjustments (Zoom / Volume / Brightness):
    - Stores an origin anchor when entering the pose.
    - Scales step repetition rate smoothly via `R_min + (R_max - R_min) * u^gamma` (gamma=1.6)
      as normalized distance from anchor grows from `dead_norm` (0.22) to `max_norm` (1.65 palm_ref).
    - Stops output immediately when hand velocity falls below `stop_vel_norm` (0.18 palm_ref/s),
      and re-anchors automatically after `stop_reanchor_sec` (0.20s) stationary so the next motion
      restarts cleanly at `R_min`.
    - Re-anchors immediately at the turning point upon deliberate direction reversal.
    """

    def __init__(
        self,
        dead_norm: float = PROGRESSIVE_DEAD_NORM,
        max_norm: float = PROGRESSIVE_MAX_NORM,
        gamma: float = PROGRESSIVE_GAMMA,
        stop_vel_norm: float = PROGRESSIVE_STOP_VEL_NORM,
        stop_reanchor_sec: float = PROGRESSIVE_STOP_REANCHOR_SEC,
    ):
        self.dead_norm = float(dead_norm)
        self.max_norm = max(float(max_norm), self.dead_norm + 0.05)
        self.gamma = float(gamma)
        self.stop_vel_norm = float(stop_vel_norm)
        self.stop_reanchor_sec = float(stop_reanchor_sec)
        self.reset()

    def reset(self):
        self.anchor_x: Optional[float] = None
        self.anchor_y: Optional[float] = None
        self.last_x: Optional[float] = None
        self.last_y: Optional[float] = None
        self.last_t: Optional[float] = None
        self.vel_ema: float = 0.0
        self._has_moved: bool = False
        self._still_streak: int = 0
        self.stopped_since: Optional[float] = None
        self.accum: float = 0.0
        self.active_dir: int = 0
        self.paused: bool = False
        self.reanchored: bool = False

    def update(
        self,
        pos_x: float,
        pos_y: float,
        palm_ref: float,
        now: float,
        rate_min: float,
        rate_max: float,
    ) -> dict:
        px, py = float(pos_x), float(pos_y)
        ref = max(float(palm_ref), 1.0)
        t = float(now)

        if self.anchor_y is None or self.anchor_x is None or self.last_y is None or self.last_t is None:
            self.anchor_x = px
            self.anchor_y = py
            self.last_x = px
            self.last_y = py
            self.last_t = t
            self.vel_ema = 0.0
            self._has_moved = False
            self._still_streak = 0
            self.stopped_since = None
            self.accum = 0.0
            self.active_dir = 0
            self.paused = False
            self.reanchored = True
            return {
                "steps": 0,
                "direction": 0,
                "paused": False,
                "reanchored": True,
                "anchor_xy": (self.anchor_x, self.anchor_y),
                "current_xy": (px, py),
                "norm_offset": 0.0,
                "progress": 0.0,
                "rate_hz": 0.0,
                "speed_mult": 0.0,
            }

        prev_x = self.last_x if self.last_x is not None else px
        prev_y = self.last_y
        dt = float(np.clip(t - self.last_t, 1e-3, 0.5))
        # Upward motion (smaller image Y) is positive
        inst_vel = ((prev_y - py) / ref) / dt
        self.last_x = px
        self.last_y = py
        self.last_t = t

        if abs(inst_vel) < self.stop_vel_norm:
            self._still_streak += 1
        else:
            self._still_streak = 0

        if not self._has_moved and abs(inst_vel) > 1e-3:
            self.vel_ema = inst_vel
            self._has_moved = True
        elif self._still_streak >= 2:
            # Eliminates EMA exponential tail so stopping hand pauses immediately
            self.vel_ema = 0.0
        else:
            alpha_v = dt / (0.06 + dt)
            self.vel_ema = (1.0 - alpha_v) * self.vel_ema + alpha_v * inst_vel

        reanchored = False

        # Instant re-anchor at the turning point when user reverses active direction
        if self.active_dir != 0 and (
            (self.vel_ema * self.active_dir) < -self.stop_vel_norm
            or (inst_vel * self.active_dir) < -(self.stop_vel_norm * 1.5)
        ):
            self.anchor_x = prev_x
            self.anchor_y = prev_y
            self.vel_ema = inst_vel
            self.accum = 0.0
            self.active_dir = 0
            self.stopped_since = None
            reanchored = True

        # Signed upward normalized displacement from anchor
        d = (self.anchor_y - py) / ref

        # Instant stop-on-pause + delayed auto re-anchor after stop_reanchor_sec
        if abs(self.vel_ema) < self.stop_vel_norm:
            if self.stopped_since is None:
                self.stopped_since = t
            elif (t - self.stopped_since) >= self.stop_reanchor_sec:
                self.anchor_x = px
                self.anchor_y = py
                self.accum = 0.0
                self.active_dir = 0
                d = 0.0
                reanchored = True
            self.paused = True
            self.reanchored = reanchored
            return {
                "steps": 0,
                "direction": 0,
                "paused": True,
                "reanchored": reanchored,
                "anchor_xy": (self.anchor_x, self.anchor_y),
                "current_xy": (px, py),
                "norm_offset": round(d, 3),
                "progress": 0.0,
                "rate_hz": 0.0,
                "speed_mult": 0.0,
            }

        self.stopped_since = None
        self.paused = False

        if abs(d) <= self.dead_norm:
            self.reanchored = reanchored
            return {
                "steps": 0,
                "direction": 0,
                "paused": False,
                "reanchored": reanchored,
                "anchor_xy": (self.anchor_x, self.anchor_y),
                "current_xy": (px, py),
                "norm_offset": round(d, 3),
                "progress": 0.0,
                "rate_hz": 0.0,
                "speed_mult": 0.0,
            }

        direction = 1 if d > 0 else -1
        if (self.vel_ema * direction) <= 0.0:
            self.reanchored = reanchored
            return {
                "steps": 0,
                "direction": 0,
                "paused": True,
                "reanchored": reanchored,
                "anchor_xy": (self.anchor_x, self.anchor_y),
                "current_xy": (px, py),
                "norm_offset": round(d, 3),
                "progress": 0.0,
                "rate_hz": 0.0,
                "speed_mult": 0.0,
            }

        u = float(np.clip((abs(d) - self.dead_norm) / (self.max_norm - self.dead_norm), 0.0, 1.0))
        rate_hz = float(rate_min) + (float(rate_max) - float(rate_min)) * (u ** self.gamma)
        speed_mult = rate_hz / max(float(rate_min), 1e-6)

        if self.active_dir != direction:
            self.active_dir = direction
            self.accum = max(self.accum, 1.0)
        else:
            self.accum += rate_hz * dt

        steps = min(int(self.accum), 3)
        self.accum -= float(steps)
        self.reanchored = reanchored
        return {
            "steps": steps,
            "direction": direction,
            "paused": False,
            "reanchored": reanchored,
            "anchor_xy": (self.anchor_x, self.anchor_y),
            "current_xy": (px, py),
            "norm_offset": round(d, 3),
            "progress": round(u, 3),
            "rate_hz": round(rate_hz, 2),
            "speed_mult": round(speed_mult, 2),
        }


class VirtualMouseController:
    """
    Maps the 11 stabilized Natural Ergonomic Hand Poses + Temporal States into System Actions:
    - 0: POINT_POSE              -> CURSOR_MOVE (One-Euro / EMA + Pinch-Approach Freeze + Active ROI)
    - 1: PINCH_INDEX_POSE        -> Quick Tap=LEFT_CLICK, Double Tap=DOUBLE_CLICK, Hold>=0.35s=DRAG_START/MOVE/RELEASE
    - 2: PINCH_MIDDLE_POSE       -> RIGHT_CLICK (latched once per pinch)
    - 3: TWO_FINGER_SCROLL_POSE  -> SCROLL_VERTICAL & SCROLL_HORIZONTAL
    - 4: ZOOM_L_POSE             -> ZOOM_IN & ZOOM_OUT (L-shape Thumb-Index spread/pinch)
    - 5: THREE_FINGER_POSE       -> WIN_TASK_VIEW, WIN_SHOW_DESKTOP, WIN_SWITCH_WINDOW_NEXT/PREV, WIN_SEARCH (0.85s hold)
    - 6: FOUR_FINGER_POSE        -> WIN_VIRTUAL_DESKTOP_LEFT/RIGHT, WIN_SNAP_MAXIMIZE/MINIMIZE, WIN_ACTION_CENTER (0.85s hold)
    - 7: OPEN_PALM_POSE          -> VOLUME_INCREASE, VOLUME_DECREASE, WIN_WIDGETS_PANEL
    - 8: SHAKA_BRIGHTNESS_POSE   -> BRIGHTNESS_INCREASE, BRIGHTNESS_DECREASE (no Zoom conflict)
    - 9: FIST_IDLE_POSE          -> CLUTCH_IDLE (Safe Rest / Pause cursor)
    - 10: NO_GESTURE_IDLE        -> NO_GESTURE_IDLE (Resting/Transitional Midas Touch Shield)
    """

    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
        camera_width: int = CAMERA_WIDTH,
        camera_height: int = CAMERA_HEIGHT,
        dry_run: bool = False,
        confirm_frames: int = CONFIRM_FRAMES,
        time_fn: Callable[[], float] = time.monotonic,
        smoother_mode: str = "one_euro",
        use_roi: bool = True,
        roi_margin_x: float = ROI_MARGIN_X,
        roi_margin_y: float = ROI_MARGIN_Y,
        min_confidence: float = MIN_ML_CONFIDENCE,
        hand_loss_grace_sec: float = HAND_LOSS_GRACE_SEC,
        interaction_profile: str = DEFAULT_INTERACTION_PROFILE,
        wrist_velocity_gate_max: float = WRIST_VELOCITY_GATE_MAX,
        pinch_index_max_ratio: float = PINCH_INDEX_MAX_RATIO,
        pinch_middle_max_ratio: float = PINCH_MIDDLE_MAX_RATIO,
        enable_velocity_gate: bool = True,
        enable_pinch_guard: bool = True,
        post_pinch_suppress_sec: float = POST_PINCH_SUPPRESS_SEC,
        multitask_min_confidence: float = MULTITASK_MIN_ML_CONFIDENCE,
        drag_hold_duration: float = DRAG_HOLD_DURATION,
        scroll_sensitivity: float = DEFAULT_SCROLL_SENSITIVITY,
        recoil_lock_sec: float = SWIPE_RECOIL_LOCK_SEC,
        enable_palm_guard: bool = True,
        cursor_mode: str = DEFAULT_CURSOR_MODE,
        deadzone_px: float = DEFAULT_DEADZONE_PX,
        enable_palm_blend: bool = DEFAULT_PALM_BLEND,
        enable_comfort_roi: bool = DEFAULT_COMFORT_ROI,
        relative_gain: float = DEFAULT_RELATIVE_GAIN,
        enable_depth_guard: bool = DEFAULT_ENABLE_DEPTH_GUARD,
    ):
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.dry_run = bool(dry_run)
        self.confirm_frames = max(int(confirm_frames), 1)
        self.time_fn = time_fn

        self.smoother_mode = smoother_mode if smoother_mode in ("one_euro", "ema") else "one_euro"
        self.use_roi = bool(use_roi)
        self.roi_margin_x = float(np.clip(roi_margin_x, 0.0, 0.35))
        self.roi_margin_y = float(np.clip(roi_margin_y, 0.0, 0.35))
        self.min_confidence = float(np.clip(min_confidence, 0.0, 0.99))
        self.hand_loss_grace_sec = max(float(hand_loss_grace_sec), 0.0)

        self.interaction_profile = (
            interaction_profile if interaction_profile in INTERACTION_PROFILES else DEFAULT_INTERACTION_PROFILE
        )
        self.wrist_velocity_gate_max = max(float(wrist_velocity_gate_max), 0.1)
        self.pinch_index_max_ratio = max(float(pinch_index_max_ratio), 0.05)
        self.pinch_middle_max_ratio = max(float(pinch_middle_max_ratio), 0.05)
        self.enable_velocity_gate = bool(enable_velocity_gate)
        self.enable_pinch_guard = bool(enable_pinch_guard)
        self.enable_palm_guard = bool(enable_palm_guard)
        self.enable_depth_guard = bool(enable_depth_guard)
        self.pinch_index_3d_max_ratio = float(PINCH_INDEX_3D_MAX_RATIO)
        self.pinch_middle_3d_max_ratio = float(PINCH_MIDDLE_3D_MAX_RATIO)
        self.pinch_3d_max_z_ratio = float(PINCH_3D_MAX_Z_RATIO)
        self.cursor_mode = str(cursor_mode).lower() if str(cursor_mode).lower() in CURSOR_MODES else DEFAULT_CURSOR_MODE
        self.deadzone_px = float(np.clip(deadzone_px, 0.0, 15.0))
        self.enable_palm_blend = bool(enable_palm_blend)
        self.enable_comfort_roi = bool(enable_comfort_roi)
        self.relative_gain = float(np.clip(relative_gain, 0.8, 4.0))
        self.post_pinch_suppress_sec = max(float(post_pinch_suppress_sec), 0.0)
        self.multitask_min_confidence = float(np.clip(multitask_min_confidence, 0.0, 0.99))
        self.drag_hold_duration = float(np.clip(drag_hold_duration, 0.15, 1.0))
        self.scroll_sensitivity = float(np.clip(scroll_sensitivity, 0.5, 6.0))
        self.recoil_lock_sec = max(float(recoil_lock_sec), 0.0)
        self._last_pinch_release_time: float = -1e9
        self._prev_wrist_pos: Optional[tuple[float, float]] = None
        self._prev_wrist_time: Optional[float] = None
        self.last_wrist_velocity_norm: float = 0.0

        self.ema_smoother = CursorSmoother(alpha=SMOOTHING_ALPHA)
        self.one_euro_smoother = OneEuroCursorSmoother(
            min_cutoff=ONE_EURO_MIN_CUTOFF,
            beta=ONE_EURO_BETA,
            d_cutoff=ONE_EURO_D_CUTOFF,
            deadzone_px=self.deadzone_px,
            time_fn=time_fn,
        )
        self.relative_mapper = RelativeTrackpadMapper(
            screen_width=self.screen_width,
            screen_height=self.screen_height,
            base_gain=self.relative_gain,
            deadzone_px=self.deadzone_px,
            min_cutoff=ONE_EURO_MIN_CUTOFF,
            beta=ONE_EURO_BETA,
            d_cutoff=ONE_EURO_D_CUTOFF,
            time_fn=time_fn,
        )
        # Keep `self.smoother` attribute for backward compatibility
        self.smoother = self.ema_smoother
        self.debouncer = ActionDebouncer(delay=ACTION_DELAY, time_fn=time_fn)

        # Temporal Pose Stabilizer (eliminates 1-frame ghost clicks on pose transitions)
        self._candidate_pose: Optional[int] = None
        self._candidate_streak: int = 0
        self._confirmed_pose: Optional[int] = None

        # Pinch Click / Double-Click / Drag state machine + Pinch-Anchor Lock
        self.pinch_active: bool = False
        self.pinch_start_time: float = 0.0
        self.last_pinch_tap_time: float = -1e9
        self.is_dragging: bool = False
        self.right_click_latched: bool = False
        self.last_cursor_pos: Optional[tuple[int, int]] = None
        self.pinch_anchor_cursor: Optional[tuple[int, int]] = None
        self._hand_lost_since: Optional[float] = None

        # Motion tracking state variables
        self.scroll_start: Optional[tuple[float, float]] = None
        self._scroll_accum_x: float = 0.0
        self._scroll_accum_y: float = 0.0
        self._scroll_axis_lock: Optional[str] = None
        self.motion_start_pos: Optional[tuple[float, float]] = None
        self.zoom_start_span: Optional[float] = None
        self.zoom_enter_time: float = 0.0
        self.motion_pose_id: Optional[int] = None
        self._prog_ctrl = ProgressiveRateController()
        self._palm_axis_lock: Optional[str] = None
        self.hold_start_time: float = 0.0
        self.hold_triggered: bool = False
        self._last_swipe_pose: Optional[int] = None
        self._last_swipe_dir: Optional[str] = None
        self._last_swipe_time: float = -1e9
        self.current_brightness: int = 50
        self._brightness_lock = threading.Lock()
        self._brightness_event = threading.Event()
        self._pending_brightness: Optional[int] = None
        self._brightness_stop: bool = False
        self._brightness_thread: Optional[threading.Thread] = None
        self._brightness_fail_count: int = 0
        self._brightness_supported: bool = True

        self._pyautogui = None
        self._sbc = None
        self._win32_set_cursor_pos = None
        if not self.dry_run:
            self._init_os_backends()

    def _init_os_backends(self):
        if sys.platform == "win32":
            try:
                self._win32_set_cursor_pos = ctypes.windll.user32.SetCursorPos
            except Exception:
                self._win32_set_cursor_pos = None

        try:
            import pyautogui
            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0.0
            self._pyautogui = pyautogui
        except Exception:
            self._pyautogui = None

        try:
            import screen_brightness_control as sbc
            self._sbc = sbc
        except Exception:
            self._sbc = None

    def _ensure_os_backends(self):
        """Lazily initialize OS mouse/keyboard backends if user switched from Dry-Run to Live OS."""
        if not self.dry_run and self._pyautogui is None:
            self._init_os_backends()
            if self._pyautogui is not None:
                try:
                    w, h = self._pyautogui.size()
                    if w > 0 and h > 0:
                        self.screen_width, self.screen_height = int(w), int(h)
                        self.relative_mapper.screen_width = self.screen_width
                        self.relative_mapper.screen_height = self.screen_height
                except Exception:
                    pass

    def set_dry_run(self, enabled: bool):
        """Toggle Dry-Run mode safely, ensuring OS backends initialize when going Live."""
        self.dry_run = bool(enabled)
        if self.dry_run and self.is_dragging:
            self._os_mouse_up()
            self.is_dragging = False
        if not self.dry_run:
            self._ensure_os_backends()

    def set_smoother_mode(self, mode: str):
        if mode in ("one_euro", "ema") and mode != self.smoother_mode:
            self.smoother_mode = mode
            self.ema_smoother.reset()
            self.one_euro_smoother.reset()

    def set_roi_margin(self, margin_x: float, margin_y: Optional[float] = None):
        self.roi_margin_x = float(np.clip(margin_x, 0.0, 0.35))
        self.roi_margin_y = float(np.clip(margin_x if margin_y is None else margin_y, 0.0, 0.35))

    def set_interaction_profile(self, profile: str):
        """Switch between 'full' (all 11 classes) and 'minimal' (Point/Pinch/Scroll/Idle)."""
        if profile in INTERACTION_PROFILES and profile != self.interaction_profile:
            self.interaction_profile = profile
            self.reset_states()

    def set_cursor_mode(self, mode: str):
        m = str(mode).lower()
        if m in CURSOR_MODES and m != self.cursor_mode:
            self.cursor_mode = m
            if m == "relative":
                if self.last_cursor_pos is not None:
                    self.relative_mapper.sync_cursor(*self.last_cursor_pos)
                self.relative_mapper.release_clutch()
            else:
                self.ema_smoother.reset()
                self.one_euro_smoother.reset()

    def set_deadzone_px(self, deadzone_px: float):
        self.deadzone_px = float(np.clip(deadzone_px, 0.0, 15.0))
        self.one_euro_smoother.set_deadzone(self.deadzone_px)
        self.relative_mapper.set_deadzone(self.deadzone_px)

    def set_palm_blend(self, enabled: bool):
        self.enable_palm_blend = bool(enabled)

    def set_comfort_roi(self, enabled: bool):
        self.enable_comfort_roi = bool(enabled)

    def set_relative_gain(self, gain: float):
        self.relative_gain = float(np.clip(gain, 0.8, 4.0))
        self.relative_mapper.set_base_gain(self.relative_gain)

    def set_depth_guard(self, enabled: bool):
        self.enable_depth_guard = bool(enabled)

    def get_roi_box(self) -> tuple[int, int, int, int]:
        """Return active control ROI (x1, y1, x2, y2) in camera pixel coordinates."""
        if not self.use_roi:
            return (0, 0, self.camera_width, self.camera_height)
        x1 = int(round(self.roi_margin_x * self.camera_width))
        x2 = int(round((1.0 - self.roi_margin_x) * self.camera_width))
        if self.enable_comfort_roi:
            y1 = int(round(COMFORT_ROI_Y_TOP * self.camera_height))
            y2 = int(round(COMFORT_ROI_Y_BOTTOM * self.camera_height))
        else:
            y1 = int(round(self.roi_margin_y * self.camera_height))
            y2 = int(round((1.0 - self.roi_margin_y) * self.camera_height))
        return (x1, y1, max(x2, x1 + 10), max(y2, y1 + 10))

    _OPPOSITE_DIR: dict[str, str] = {
        "up": "down",
        "down": "up",
        "left": "right",
        "right": "left",
    }

    def _reset_motion_anchors(self):
        self.scroll_start = None
        self._scroll_accum_x = 0.0
        self._scroll_accum_y = 0.0
        self._scroll_axis_lock = None
        self.motion_start_pos = None
        self.zoom_start_span = None
        self.zoom_enter_time = 0.0
        self._prog_ctrl.reset()
        self._palm_axis_lock = None
        self.hold_start_time = 0.0
        self.hold_triggered = False

    def _is_opposite_recoil(self, pose_id: int, direction: str, now: float) -> bool:
        return (
            self._last_swipe_pose == pose_id
            and self._last_swipe_dir == self._OPPOSITE_DIR.get(direction)
            and (now - self._last_swipe_time) < self.recoil_lock_sec
        )

    def _record_swipe(self, pose_id: int, direction: str, now: float):
        self._last_swipe_pose = pose_id
        self._last_swipe_dir = direction
        self._last_swipe_time = now

    @staticmethod
    def _is_open_palm_extended(f_ext: Sequence[float]) -> bool:
        """Verify at least 4 of 5 fingers are clearly open and mean extension > 0.30."""
        mean_val = sum(f_ext) / 5.0
        ext_cnt = sum(1 for v in f_ext if v > 0.10)
        return mean_val > OPEN_PALM_EXTENDED_MEAN_MIN and ext_cnt >= OPEN_PALM_EXTENDED_COUNT_MIN

    @staticmethod
    def _other_fingers_extended(f_ext: Sequence[float], indices: tuple[int, int, int]) -> bool:
        """Check balanced extension of the 3 non-pinching fingers (tolerates 3/4-yaw tilt)."""
        vals = [f_ext[i] for i in indices]
        mean_val = sum(vals) / len(vals)
        ext_cnt = sum(1 for v in vals if v > -0.05)
        return mean_val > PINCH_EXTENDED_MEAN_MIN and ext_cnt >= 2

    def _complete_pinch_exit(self, now: float, result: dict, next_pose: Optional[int]) -> dict:
        """Complete pinch exit (Drag Release vs Left/Double Click) and synchronize stabilizer."""
        self.pinch_active = False
        self._last_pinch_release_time = now
        self._reset_motion_anchors()
        if next_pose is not None:
            self._candidate_pose = next_pose
            self._candidate_streak = 1
            self._confirmed_pose = next_pose
            self.motion_pose_id = next_pose
            result["pose_id"] = next_pose
            result["pose_name"] = POSE_CLASSES.get(next_pose, "NO_HAND")
        else:
            self._candidate_pose = None
            self._candidate_streak = 0
            self._confirmed_pose = None
            self.motion_pose_id = None
            result["pose_id"] = None
            result["pose_name"] = "TRANSITIONAL_RELEASE"

        if self.is_dragging:
            self._os_mouse_up()
            self.is_dragging = False
            self.pinch_anchor_cursor = None
            result["drag_released"] = True
            result["action"] = "DRAG_RELEASE"
        else:
            if self.pinch_anchor_cursor is not None:
                self._os_move_to(*self.pinch_anchor_cursor)
                result["cursor_pos"] = self.pinch_anchor_cursor
            self.pinch_anchor_cursor = None
            if now - self.last_pinch_tap_time <= DOUBLE_PINCH_WINDOW:
                self._os_double_click()
                self.last_pinch_tap_time = -1e9
                result["action"] = "DOUBLE_CLICK"
            else:
                self._os_click("left")
                self.last_pinch_tap_time = now
                result["action"] = "LEFT_CLICK"
        return result

    def reset_states(self):
        """Reset all stabilizer, pinch, smoother, and multi-frame motion tracking states."""
        if self.is_dragging:
            self._os_mouse_up()
            self.is_dragging = False
        self.pinch_active = False
        self.pinch_start_time = 0.0
        self.pinch_anchor_cursor = None
        self.right_click_latched = False
        self._last_pinch_release_time = -1e9
        self._hand_lost_since = None
        self._candidate_pose = None
        self._candidate_streak = 0
        self._confirmed_pose = None
        self.motion_pose_id = None
        self._prev_wrist_pos = None
        self._prev_wrist_time = None
        self.last_wrist_velocity_norm = 0.0
        self._last_swipe_pose = None
        self._last_swipe_dir = None
        self._last_swipe_time = -1e9
        self.relative_mapper.release_clutch()
        self._reset_motion_anchors()

    def _get_pointer_cam_xy(self, landmarks_px: Sequence[Sequence[float]]) -> tuple[float, float]:
        """Compute raw camera pointer coordinate (index tip, optionally blended 35% with index MCP)."""
        ix, iy = float(landmarks_px[8][0]), float(landmarks_px[8][1])
        if self.enable_palm_blend:
            mx, my = float(landmarks_px[5][0]), float(landmarks_px[5][1])
            return (0.65 * ix + 0.35 * mx, 0.65 * iy + 0.35 * my)
        return (ix, iy)

    def map_to_screen(
        self,
        cam_x: float,
        cam_y: float,
        alpha_override: Optional[float] = None,
        freeze: bool = False,
        palm_ref: float = NOMINAL_PALM_REF_PX,
    ) -> tuple[int, int]:
        """
        Map camera space (Absolute Active ROI or Relative Trackpad) to screen coordinates
        with 2D One-Euro + Adaptive Deadzone (default) or EMA smoothing.
        """
        if self.cursor_mode == "relative" and alpha_override is None:
            now = float(self.time_fn())
            smooth_x, smooth_y = self.relative_mapper.update(
                cam_x, cam_y, palm_ref=palm_ref, now=now, freeze=freeze
            )
        else:
            x1, y1, x2, y2 = self.get_roi_box()
            sx = float(np.interp(cam_x, [x1, x2], [0, self.screen_width]))
            sy = float(np.interp(cam_y, [y1, y2], [0, self.screen_height]))

            if self.smoother_mode == "ema" or alpha_override is not None:
                eff_alpha = alpha_override if alpha_override is not None else (
                    self.ema_smoother.alpha * 4.0 if freeze else self.ema_smoother.alpha
                )
                smooth_x, smooth_y = self.ema_smoother.update(sx, sy, alpha_override=eff_alpha)
            else:
                now = float(self.time_fn())
                smooth_x, smooth_y = self.one_euro_smoother.update(sx, sy, now=now, freeze=freeze)

        clipped = (
            int(np.clip(smooth_x, 0, self.screen_width - 1)),
            int(np.clip(smooth_y, 0, self.screen_height - 1)),
        )
        self.last_cursor_pos = clipped
        return clipped

    def process_frame(
        self,
        pose_id: Optional[int],
        landmarks_px: Optional[Sequence[Sequence[float]]],
        confidence: float = 1.0,
        landmarks_3d: Optional[Sequence[Sequence[float]]] = None,
        world_landmarks: Optional[Sequence[Sequence[float]]] = None,
    ) -> dict:
        """
        Execute stabilized Stage 5 (Action Mapping & System Control) for the current frame.
        """
        now = float(self.time_fn())
        result = {
            "pose_id": pose_id,
            "pose_name": POSE_CLASSES.get(pose_id, "NO_HAND") if pose_id is not None else "NO_HAND",
            "action": "NONE",
            "cursor_pos": None,
            "drag_released": False,
            "hold_progress": 0.0,
            "pinch_frozen": False,
            "confidence_gated": False,
            "velocity_gated": False,
            "pinch_guarded": False,
            "depth_guarded": False,
            "palm_guarded": False,
            "recoil_locked": False,
            "wrist_velocity_norm": 0.0,
            "profile": self.interaction_profile,
            "roi_box": self.get_roi_box(),
            "progressive_gauge": None,
            "depth_metrics": None,
        }

        if pose_id is None or landmarks_px is None or len(landmarks_px) != 21:
            if self.is_dragging or self.pinch_active:
                if self._hand_lost_since is None:
                    self._hand_lost_since = now
                if (now - self._hand_lost_since) <= self.hand_loss_grace_sec:
                    result["action"] = "HAND_LOSS_GRACE"
                    result["pose_name"] = "GRACE_HOLD"
                    return result
            if self.is_dragging:
                result["drag_released"] = True
            self.reset_states()
            return result

        self._hand_lost_since = None
        depth_metrics = compute_3d_pinch_metrics(
            landmarks_3d=landmarks_3d,
            world_landmarks=world_landmarks,
        )
        result["depth_metrics"] = depth_metrics

        palm_ref = max(euclidean_distance(landmarks_px[0], landmarks_px[9]), 1e-6)
        wrist_xy = (float(landmarks_px[0][0]), float(landmarks_px[0][1]))
        v_norm = 0.0
        if self._prev_wrist_pos is not None and self._prev_wrist_time is not None:
            dt = now - self._prev_wrist_time
            if 1e-4 < dt <= 0.5:
                v_norm = euclidean_distance(wrist_xy, self._prev_wrist_pos) / (palm_ref * dt)
        self._prev_wrist_pos = wrist_xy
        self._prev_wrist_time = now
        self.last_wrist_velocity_norm = v_norm
        result["wrist_velocity_norm"] = round(v_norm, 3)
        is_fast_wrist = self.enable_velocity_gate and (v_norm > self.wrist_velocity_gate_max)

        req_conf = (
            max(self.min_confidence, self.multitask_min_confidence)
            if pose_id in MULTITASK_POSE_IDS
            else self.min_confidence
        )

        # Asymmetric Pinch Hysteresis Release: keep 3-frame ML confirmation to ENTER pinch,
        # but release in 1 frame when thumb-index opens clearly past hysteresis threshold.
        if self.pinch_active and pose_id != 1:
            d48_ratio = euclidean_distance(landmarks_px[4], landmarks_px[8]) / palm_ref
            release_ratio = DRAG_RELEASE_RATIO if self.is_dragging else PINCH_RELEASE_RATIO
            if d48_ratio > release_ratio:
                next_pose = pose_id if float(confidence) >= req_conf else None
                return self._complete_pinch_exit(now, result, next_pose=next_pose)

        # Asymmetric Release Hysteresis for PINCH_MIDDLE_POSE (Class 2)
        if self.right_click_latched and pose_id != 2:
            d412_ratio = euclidean_distance(landmarks_px[4], landmarks_px[12]) / palm_ref
            if d412_ratio > PINCH_MIDDLE_RELEASE_RATIO:
                self.right_click_latched = False
                self._last_pinch_release_time = now

        # ML Confidence Gating: ignore low-confidence transitional predictions
        if float(confidence) < req_conf:
            result["confidence_gated"] = True
            if self._confirmed_pose is None:
                result["pose_name"] = "LOW_CONFIDENCE"
                return result
            result["pose_id"] = self._confirmed_pose
            result["pose_name"] = f"{POSE_CLASSES.get(self._confirmed_pose, 'NO_HAND')} (LOW_CONF)"
            return result

        # Temporal Majority / Streak Pose Stabilizer
        if pose_id == self._candidate_pose:
            self._candidate_streak += 1
        else:
            self._candidate_pose = pose_id
            self._candidate_streak = 1

        if self._candidate_streak >= self.confirm_frames:
            self._confirmed_pose = pose_id

        if self._confirmed_pose is None:
            result["pose_name"] = "STABILIZING"
            return result

        active_pose = self._confirmed_pose
        result["pose_id"] = active_pose
        result["pose_name"] = POSE_CLASSES.get(active_pose, "NO_HAND")

        # Handle exit from PINCH_INDEX_POSE (Class 1): Drag Release vs Tap Left/Double Click
        if self.pinch_active and active_pose != 1:
            return self._complete_pinch_exit(now, result, next_pose=active_pose)

        if self.right_click_latched and active_pose != 2:
            d412_ratio = euclidean_distance(landmarks_px[4], landmarks_px[12]) / palm_ref
            if d412_ratio > PINCH_MIDDLE_RELEASE_RATIO or active_pose in (3, 5, 6, 7, 8):
                self.right_click_latched = False
                self._last_pinch_release_time = now

        in_post_pinch_grace = (now - self._last_pinch_release_time) < self.post_pinch_suppress_sec

        # Interaction Profile Filter (after pinch release so un-pinching never gets stuck)
        allowed_poses = INTERACTION_PROFILES.get(self.interaction_profile, INTERACTION_PROFILES["full"])
        if active_pose not in allowed_poses:
            self._reset_motion_anchors()
            self.motion_pose_id = active_pose
            result["action"] = "PROFILE_IDLE"
            return result

        # Reset motion anchors if stabilized pose changed
        if self.motion_pose_id != active_pose:
            self._reset_motion_anchors()
            self.motion_pose_id = active_pose

        if active_pose not in (0, 1):
            self.relative_mapper.release_clutch()

        pointer_xy = self._get_pointer_cam_xy(landmarks_px)
        palm_center = (float(landmarks_px[9][0]), float(landmarks_px[9][1]))
        scale_factor = float(np.clip(palm_ref / NOMINAL_PALM_REF_PX, 0.5, 2.2))

        v_thresh = VERTICAL_MOTION_THRESHOLD * scale_factor
        h_thresh = HORIZONTAL_MOTION_THRESHOLD * scale_factor
        static_jitter_thresh = 15.0 * scale_factor

        # ---------------------------------------------------------------------
        # CLASS 0: POINT_POSE -> Cursor Move (+ Pinch-Approach Cursor Freeze)
        # ---------------------------------------------------------------------
        if active_pose == 0:
            pinch_ratio = euclidean_distance(landmarks_px[4], landmarks_px[8]) / palm_ref
            is_frozen = pinch_ratio < PINCH_APPROACH_RATIO
            if is_frozen and self.enable_depth_guard and depth_metrics is not None:
                is_frozen = (
                    depth_metrics["pinch_index_3d_ratio"] < PINCH_APPROACH_3D_RATIO
                    and depth_metrics["pinch_index_z_ratio"] <= self.pinch_3d_max_z_ratio
                )
            if self.smoother_mode == "one_euro" or self.cursor_mode == "relative":
                scr_x, scr_y = self.map_to_screen(
                    pointer_xy[0], pointer_xy[1], freeze=is_frozen, palm_ref=palm_ref
                )
            else:
                alpha_ov = self.ema_smoother.alpha * 4.0 if is_frozen else None
                scr_x, scr_y = self.map_to_screen(
                    pointer_xy[0], pointer_xy[1], alpha_override=alpha_ov, palm_ref=palm_ref
                )
            self._os_move_to(scr_x, scr_y)
            result["action"] = "CURSOR_MOVE"
            result["cursor_pos"] = (scr_x, scr_y)
            result["pinch_frozen"] = is_frozen
            return result

        # ---------------------------------------------------------------------
        # CLASS 1: PINCH_INDEX_POSE (OK-sign) -> Tap/DoubleClick on release; >=0.35s: Drag & Drop
        # ---------------------------------------------------------------------
        if active_pose == 1:
            if not self.pinch_active:
                d48_px = euclidean_distance(landmarks_px[4], landmarks_px[8])
                d412_px = euclidean_distance(landmarks_px[4], landmarks_px[12])
                pinch_idx_ratio = d48_px / palm_ref
                f_ext = soft_finger_extensions(landmarks_px)
                invalid_pinch_geom = (
                    pinch_idx_ratio > self.pinch_index_max_ratio
                    or (d412_px > 1e-6 and d48_px >= d412_px)
                    or not self._other_fingers_extended(f_ext, (2, 3, 4))
                )
                invalid_depth = bool(
                    self.enable_depth_guard
                    and depth_metrics is not None
                    and (
                        depth_metrics["pinch_index_3d_ratio"] > self.pinch_index_3d_max_ratio
                        or depth_metrics["pinch_index_z_ratio"] > self.pinch_3d_max_z_ratio
                    )
                )
                if self.enable_pinch_guard and (invalid_pinch_geom or invalid_depth):
                    result["pinch_guarded"] = True
                    result["depth_guarded"] = invalid_depth
                    result["action"] = "PINCH_GUARDED"
                    return result
                if is_fast_wrist:
                    result["velocity_gated"] = True
                    result["action"] = "VELOCITY_GATED"
                    return result
                self.pinch_active = True
                self.pinch_start_time = now
                if self.last_cursor_pos is None:
                    self.last_cursor_pos = self.map_to_screen(
                        pointer_xy[0], pointer_xy[1], freeze=True, palm_ref=palm_ref
                    )
                self.pinch_anchor_cursor = self.last_cursor_pos
                result["cursor_pos"] = self.pinch_anchor_cursor
                result["action"] = "PINCH_HOLDING"
                result["hold_progress"] = 0.0
                return result

            held = now - self.pinch_start_time
            if not self.is_dragging:
                if held >= self.drag_hold_duration:
                    self._os_mouse_down()
                    self.is_dragging = True
                    self.pinch_anchor_cursor = None
                    scr_x, scr_y = self.map_to_screen(pointer_xy[0], pointer_xy[1], palm_ref=palm_ref)
                    result["cursor_pos"] = (scr_x, scr_y)
                    result["action"] = "DRAG_START"
                    result["hold_progress"] = 1.0
                else:
                    result["cursor_pos"] = self.pinch_anchor_cursor
                    result["action"] = "PINCH_HOLDING"
                    result["hold_progress"] = float(np.clip(held / max(self.drag_hold_duration, 1e-6), 0.0, 1.0))
            else:
                scr_x, scr_y = self.map_to_screen(pointer_xy[0], pointer_xy[1], palm_ref=palm_ref)
                self._os_move_to(scr_x, scr_y)
                result["cursor_pos"] = (scr_x, scr_y)
                result["action"] = "DRAG_MOVE"
                result["hold_progress"] = 1.0
            return result

        # ---------------------------------------------------------------------
        # CLASS 2: PINCH_MIDDLE_POSE (Middle-OK) -> Right Click (latched once per pinch)
        # ---------------------------------------------------------------------
        if active_pose == 2:
            if not self.right_click_latched:
                d48_px = euclidean_distance(landmarks_px[4], landmarks_px[8])
                d412_px = euclidean_distance(landmarks_px[4], landmarks_px[12])
                pinch_mid_ratio = d412_px / palm_ref
                f_ext = soft_finger_extensions(landmarks_px)
                invalid_mid_geom = (
                    pinch_mid_ratio > self.pinch_middle_max_ratio
                    or (d48_px > 1e-6 and d412_px >= d48_px)
                    or f_ext[1] <= 0.0
                    or not self._other_fingers_extended(f_ext, (1, 3, 4))
                )
                invalid_mid_depth = bool(
                    self.enable_depth_guard
                    and depth_metrics is not None
                    and (
                        depth_metrics["pinch_middle_3d_ratio"] > self.pinch_middle_3d_max_ratio
                        or depth_metrics["pinch_middle_z_ratio"] > self.pinch_3d_max_z_ratio
                    )
                )
                if self.enable_pinch_guard and (invalid_mid_geom or invalid_mid_depth):
                    result["pinch_guarded"] = True
                    result["depth_guarded"] = invalid_mid_depth
                    result["action"] = "PINCH_GUARDED"
                    return result
                if is_fast_wrist:
                    result["velocity_gated"] = True
                    result["action"] = "VELOCITY_GATED"
                    return result
                if self.debouncer.allow_action():
                    self._os_click("right")
                    self.right_click_latched = True
                    result["action"] = "RIGHT_CLICK"
            return result

        # ---------------------------------------------------------------------
        # CLASS 3: TWO_FINGER_SCROLL_POSE -> Smooth Proportional 2-Finger Scroll
        # ---------------------------------------------------------------------
        if active_pose == 3:
            two_mid = (
                0.5 * (float(landmarks_px[8][0]) + float(landmarks_px[12][0])),
                0.5 * (float(landmarks_px[8][1]) + float(landmarks_px[12][1])),
            )
            if self.scroll_start is None:
                self.scroll_start = two_mid
                self._scroll_accum_x = 0.0
                self._scroll_accum_y = 0.0
                self._scroll_axis_lock = None
                result["action"] = "SCROLL_READY"
                return result

            dx = two_mid[0] - self.scroll_start[0]
            dy = two_mid[1] - self.scroll_start[1]
            scroll_v_dead = SCROLL_DEADZONE_PX * scale_factor
            scroll_h_dead = (SCROLL_DEADZONE_PX * 1.2) * scale_factor

            if self._scroll_axis_lock == "v" or (
                self._scroll_axis_lock is None and abs(dy) >= abs(dx) and abs(dy) > scroll_v_dead
            ):
                if abs(dy) > scroll_v_dead:
                    self._scroll_axis_lock = "v"
                    self._scroll_accum_y += (-dy / scale_factor) * self.scroll_sensitivity
                    scroll_amount = int(round(self._scroll_accum_y))
                    self.scroll_start = two_mid
                    if scroll_amount != 0:
                        self._scroll_accum_y -= scroll_amount
                        self._os_scroll_vertical(scroll_amount)
                        result["action"] = "SCROLL_VERTICAL"
            elif self._scroll_axis_lock == "h" or (
                self._scroll_axis_lock is None and abs(dx) > abs(dy) and abs(dx) > scroll_h_dead
            ):
                if abs(dx) > scroll_h_dead:
                    self._scroll_axis_lock = "h"
                    self._scroll_accum_x += (dx / scale_factor) * self.scroll_sensitivity
                    hscroll_amount = int(round(self._scroll_accum_x))
                    self.scroll_start = two_mid
                    if hscroll_amount != 0:
                        self._scroll_accum_x -= hscroll_amount
                        self._os_scroll_horizontal(hscroll_amount)
                        result["action"] = "SCROLL_HORIZONTAL"
            return result

        # ---------------------------------------------------------------------
        # CLASS 4: ZOOM_L_POSE -> Anchored Progressive Vertical Zoom In / Zoom Out
        # ---------------------------------------------------------------------
        if active_pose == 4:
            if in_post_pinch_grace:
                self._prog_ctrl.reset()
                return result
            was_unarmed = self._prog_ctrl.anchor_y is None
            prog = self._prog_ctrl.update(
                palm_center[0], palm_center[1], palm_ref, now, ZOOM_RATE_MIN, ZOOM_RATE_MAX
            )
            result["progressive_gauge"] = {"mode": "ZOOM", **prog}
            if was_unarmed:
                result["action"] = "ZOOM_READY"
                return result
            if prog["steps"] > 0:
                if prog["direction"] > 0:
                    for _ in range(prog["steps"]):
                        self._os_hotkey("ctrl", "+")
                    result["action"] = "ZOOM_IN"
                else:
                    for _ in range(prog["steps"]):
                        self._os_hotkey("ctrl", "-")
                    result["action"] = "ZOOM_OUT"
            return result

        # ---------------------------------------------------------------------
        # CLASS 5: THREE_FINGER_POSE -> Windows Touch 3-Finger Swipes + 0.85s Search
        # ---------------------------------------------------------------------
        if active_pose == 5:
            if self.motion_start_pos is None:
                self.motion_start_pos = palm_center
                self.hold_start_time = now
                self.hold_triggered = False
                result["action"] = "THREE_FINGER_READY"
                return result

            dx = palm_center[0] - self.motion_start_pos[0]
            dy = palm_center[1] - self.motion_start_pos[1]

            if abs(dy) >= v_thresh and abs(dy) >= abs(dx):
                direction = "up" if dy < 0 else "down"
                if self._is_opposite_recoil(active_pose, direction, now):
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    result["recoil_locked"] = True
                    result["action"] = "RECOIL_LOCKED"
                    return result
                if self.debouncer.allow_action():
                    if dy < 0:
                        self._os_hotkey("win", "tab")
                        result["action"] = "WIN_TASK_VIEW"
                    else:
                        self._os_hotkey("win", "d")
                        result["action"] = "WIN_SHOW_DESKTOP"
                    self._record_swipe(active_pose, direction, now)
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    self.hold_triggered = True
                return result

            if abs(dx) >= h_thresh and abs(dx) > abs(dy):
                direction = "right" if dx > 0 else "left"
                if self._is_opposite_recoil(active_pose, direction, now):
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    result["recoil_locked"] = True
                    result["action"] = "RECOIL_LOCKED"
                    return result
                if self.debouncer.allow_action():
                    if dx > 0:
                        self._os_hotkey("alt", "tab")
                        result["action"] = "WIN_SWITCH_WINDOW_NEXT"
                    else:
                        self._os_hotkey("alt", "shift", "tab")
                        result["action"] = "WIN_SWITCH_WINDOW_PREV"
                    self._record_swipe(active_pose, direction, now)
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    self.hold_triggered = True
                return result

            if is_fast_wrist or math.hypot(dx, dy) >= static_jitter_thresh:
                self.hold_start_time = now
                result["hold_progress"] = 0.0
                if is_fast_wrist:
                    result["velocity_gated"] = True
            elif not self.hold_triggered:
                held = now - self.hold_start_time
                result["hold_progress"] = float(np.clip(held / max(STATIC_HOLD_DURATION, 1e-6), 0.0, 1.0))
                if held >= STATIC_HOLD_DURATION and self.debouncer.allow_action():
                    self._os_hotkey("win", "s")
                    result["action"] = "WIN_SEARCH"
                    result["hold_progress"] = 1.0
                    self.hold_triggered = True
            return result

        # ---------------------------------------------------------------------
        # CLASS 6: FOUR_FINGER_POSE -> Windows Touch 4-Finger Swipes + 0.85s Action Center
        # ---------------------------------------------------------------------
        if active_pose == 6:
            if self.motion_start_pos is None:
                self.motion_start_pos = palm_center
                self.hold_start_time = now
                self.hold_triggered = False
                result["action"] = "FOUR_FINGER_READY"
                return result

            dx = palm_center[0] - self.motion_start_pos[0]
            dy = palm_center[1] - self.motion_start_pos[1]

            if abs(dx) >= h_thresh and abs(dx) >= abs(dy):
                direction = "right" if dx > 0 else "left"
                if self._is_opposite_recoil(active_pose, direction, now):
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    result["recoil_locked"] = True
                    result["action"] = "RECOIL_LOCKED"
                    return result
                if self.debouncer.allow_action():
                    if dx > 0:
                        self._os_hotkey("win", "ctrl", "right")
                        result["action"] = "WIN_VIRTUAL_DESKTOP_RIGHT"
                    else:
                        self._os_hotkey("win", "ctrl", "left")
                        result["action"] = "WIN_VIRTUAL_DESKTOP_LEFT"
                    self._record_swipe(active_pose, direction, now)
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    self.hold_triggered = True
                return result

            if abs(dy) >= v_thresh and abs(dy) > abs(dx):
                direction = "up" if dy < 0 else "down"
                if self._is_opposite_recoil(active_pose, direction, now):
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    result["recoil_locked"] = True
                    result["action"] = "RECOIL_LOCKED"
                    return result
                if self.debouncer.allow_action():
                    if dy < 0:
                        self._os_hotkey("win", "up")
                        result["action"] = "WIN_SNAP_MAXIMIZE"
                    else:
                        self._os_hotkey("win", "down")
                        result["action"] = "WIN_SNAP_MINIMIZE"
                    self._record_swipe(active_pose, direction, now)
                    self.motion_start_pos = palm_center
                    self.hold_start_time = now
                    self.hold_triggered = True
                return result

            if is_fast_wrist or math.hypot(dx, dy) >= static_jitter_thresh:
                self.hold_start_time = now
                result["hold_progress"] = 0.0
                if is_fast_wrist:
                    result["velocity_gated"] = True
            elif not self.hold_triggered:
                held = now - self.hold_start_time
                result["hold_progress"] = float(np.clip(held / max(STATIC_HOLD_DURATION, 1e-6), 0.0, 1.0))
                if held >= STATIC_HOLD_DURATION and self.debouncer.allow_action():
                    self._os_hotkey("win", "a")
                    result["action"] = "WIN_ACTION_CENTER"
                    result["hold_progress"] = 1.0
                    self.hold_triggered = True
            return result

        # ---------------------------------------------------------------------
        # CLASS 7: OPEN_PALM_POSE -> Anchored Progressive Volume + Win Widgets Swipe Right
        # ---------------------------------------------------------------------
        if active_pose == 7:
            if in_post_pinch_grace:
                self.motion_start_pos = None
                self._prog_ctrl.reset()
                self._palm_axis_lock = None
                return result
            if self.enable_pinch_guard and self.enable_palm_guard:
                f_ext = soft_finger_extensions(landmarks_px)
                if not self._is_open_palm_extended(f_ext):
                    self.motion_start_pos = None
                    self._prog_ctrl.reset()
                    self._palm_axis_lock = None
                    result["palm_guarded"] = True
                    result["action"] = "PALM_GUARDED"
                    return result
            if self.motion_start_pos is None or self._prog_ctrl.anchor_y is None:
                self.motion_start_pos = palm_center
                self._palm_axis_lock = None
                prog = self._prog_ctrl.update(
                    palm_center[0], palm_center[1], palm_ref, now, VOLUME_RATE_MIN, VOLUME_RATE_MAX
                )
                result["progressive_gauge"] = {"mode": "VOLUME", **prog}
                result["action"] = "OPEN_PALM_READY"
                return result

            dx = palm_center[0] - self.motion_start_pos[0]
            dy = palm_center[1] - self.motion_start_pos[1]

            if self._palm_axis_lock is None:
                if dx >= h_thresh and abs(dx) > 1.6 * abs(dy):
                    self._palm_axis_lock = "h"
                    if self.debouncer.allow_action():
                        self._os_hotkey("win", "w")
                        result["action"] = "WIN_WIDGETS_PANEL"
                        self._record_swipe(active_pose, "right", now)
                        self.motion_start_pos = palm_center
                    return result
                if abs(dy) >= PROGRESSIVE_DEAD_NORM * palm_ref:
                    self._palm_axis_lock = "v"

            if self._palm_axis_lock != "h":
                prog = self._prog_ctrl.update(
                    palm_center[0], palm_center[1], palm_ref, now, VOLUME_RATE_MIN, VOLUME_RATE_MAX
                )
                result["progressive_gauge"] = {"mode": "VOLUME", **prog}
                if prog["steps"] > 0:
                    if prog["direction"] > 0:
                        for _ in range(prog["steps"]):
                            self._os_press_key("volumeup")
                        result["action"] = "VOLUME_INCREASE"
                    else:
                        for _ in range(prog["steps"]):
                            self._os_press_key("volumedown")
                        result["action"] = "VOLUME_DECREASE"
            return result

        # ---------------------------------------------------------------------
        # CLASS 8: SHAKA_BRIGHTNESS_POSE -> Anchored Progressive Brightness (+-2% Async Worker)
        # ---------------------------------------------------------------------
        if active_pose == 8:
            was_unarmed = self._prog_ctrl.anchor_y is None
            prog = self._prog_ctrl.update(
                palm_center[0], palm_center[1], palm_ref, now, BRIGHTNESS_RATE_MIN, BRIGHTNESS_RATE_MAX
            )
            result["progressive_gauge"] = {"mode": "BRIGHTNESS", **prog}
            if was_unarmed:
                result["action"] = "BRIGHTNESS_READY"
                return result
            if prog["steps"] > 0:
                delta_pct = prog["direction"] * BRIGHTNESS_STEP_PCT * prog["steps"]
                self._os_adjust_brightness(delta_pct)
                result["action"] = "BRIGHTNESS_INCREASE" if prog["direction"] > 0 else "BRIGHTNESS_DECREASE"
            return result

        # ---------------------------------------------------------------------
        # CLASS 9: FIST_IDLE_POSE -> Safe Rest / Clutch (Zero OS Actions)
        # ---------------------------------------------------------------------
        if active_pose == 9:
            result["action"] = "CLUTCH_IDLE"
            return result

        # ---------------------------------------------------------------------
        # CLASS 10: NO_GESTURE_IDLE -> Midas Touch Shield (Zero OS Actions)
        # ---------------------------------------------------------------------
        if active_pose == 10:
            result["action"] = "NO_GESTURE_IDLE"
            return result

        return result

    # =========================================================================
    # Low-level OS Execution Wrappers (Bypassed safely when dry_run=True)
    # =========================================================================
    def _os_move_to(self, x: int, y: int):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._win32_set_cursor_pos is not None:
                try:
                    self._win32_set_cursor_pos(int(x), int(y))
                    return
                except Exception:
                    pass
            if self._pyautogui is not None:
                try:
                    self._pyautogui.moveTo(x, y)
                except Exception:
                    pass

    def _os_click(self, button: str = "left"):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    if button == "right":
                        self._pyautogui.rightClick()
                    else:
                        self._pyautogui.click()
                except Exception:
                    pass

    def _os_double_click(self):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    self._pyautogui.doubleClick()
                except Exception:
                    pass

    def _os_mouse_down(self):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    self._pyautogui.mouseDown()
                except Exception:
                    pass

    def _os_mouse_up(self):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    self._pyautogui.mouseUp()
                except Exception:
                    pass

    def _os_scroll_vertical(self, amount: int):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    self._pyautogui.scroll(amount)
                except Exception:
                    pass

    def _os_scroll_horizontal(self, amount: int):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    self._pyautogui.hscroll(amount)
                except Exception:
                    pass

    def _os_press_key(self, key: str):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    self._pyautogui.press(key)
                except Exception:
                    pass

    def _os_hotkey(self, *keys: str):
        if not self.dry_run:
            self._ensure_os_backends()
            if self._pyautogui is not None:
                try:
                    self._pyautogui.hotkey(*keys)
                except Exception:
                    pass

    def _ensure_brightness_worker(self):
        if self._brightness_stop or self.dry_run or self._sbc is None or not self._brightness_supported:
            return
        if self._brightness_thread is not None and self._brightness_thread.is_alive():
            return
        self._brightness_thread = threading.Thread(
            target=self._brightness_worker_loop, daemon=True, name="brightness-worker"
        )
        self._brightness_thread.start()

    def _brightness_worker_loop(self):
        while not self._brightness_stop:
            self._brightness_event.wait(timeout=0.5)
            self._brightness_event.clear()
            while not self._brightness_stop:
                with self._brightness_lock:
                    val = self._pending_brightness
                    self._pending_brightness = None
                if val is None or not self._brightness_supported:
                    break
                if self._sbc is not None and not self.dry_run:
                    try:
                        self._sbc.set_brightness(int(val))
                        self._brightness_fail_count = 0
                    except Exception as exc:
                        self._brightness_fail_count += 1
                        if self._brightness_fail_count >= 3:
                            self._brightness_supported = False
                            print(
                                f"[Brightness] Man hinh/driver khong ho tro WMI/DDC-CI ({exc}); "
                                "tam tat dieu chinh do sang OS."
                            )
                            break

    def close(self):
        """Shut down background OS worker threads cleanly."""
        self._brightness_stop = True
        self._brightness_event.set()
        if self._brightness_thread is not None and self._brightness_thread.is_alive():
            self._brightness_thread.join(timeout=0.5)
        self._brightness_thread = None

    def _os_adjust_brightness(self, delta: int):
        self.current_brightness = int(np.clip(self.current_brightness + delta, 10, 100))
        if not self.dry_run and self._brightness_supported:
            self._ensure_os_backends()
            if self._sbc is not None:
                self._ensure_brightness_worker()
                with self._brightness_lock:
                    self._pending_brightness = self.current_brightness
                self._brightness_event.set()
