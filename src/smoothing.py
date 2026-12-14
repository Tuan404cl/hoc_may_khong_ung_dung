"""
Cursor Smoothing Filters:
1. `CursorSmoother`: Paper Section III-D Eq. (4) Exponential Moving Average (EMA, alpha=8).
2. `OneEuroCursorSmoother`: Casiez et al. (CHI 2012) adaptive low-pass filter combining rock-solid
   static hover precision with near-zero lag during fast cursor movements.
3. `run_smoothing_benchmark`: Quantitative comparison of Raw vs EMA vs One-Euro Filter.
"""

import math
import time
from typing import Callable, Optional
import numpy as np

from src.config import (
    SMOOTHING_ALPHA,
    ONE_EURO_MIN_CUTOFF,
    ONE_EURO_BETA,
    ONE_EURO_D_CUTOFF,
    LANDMARK_ONE_EURO_MIN_CUTOFF,
    LANDMARK_ONE_EURO_BETA,
    LANDMARK_ONE_EURO_D_CUTOFF,
    LANDMARK_SMOOTH_MAX_GAP_SEC,
    LANDMARK_SMOOTH_SNAP_JUMP_RATIO,
)


class CursorSmoother:
    """
    Paper Section III-D Eq. (4): Exponential Moving Average (EMA) smoothing for cursor coordinates.
    x_smooth_t = x_smooth_{t-1} + (1 / alpha) * (x_raw_t - x_smooth_{t-1})
    Supports temporary higher alpha (Pinch-Approach Cursor Freeze) before clicking.
    """

    def __init__(self, alpha: float = SMOOTHING_ALPHA):
        if alpha <= 0:
            raise ValueError("Smoothing factor alpha must be > 0")
        self.alpha = float(alpha)
        self.smooth_x: Optional[float] = None
        self.smooth_y: Optional[float] = None

    def reset(self):
        self.smooth_x = None
        self.smooth_y = None

    def update(self, raw_x: float, raw_y: float, alpha_override: Optional[float] = None) -> tuple[float, float]:
        eff_alpha = float(alpha_override) if alpha_override is not None and alpha_override > 0 else self.alpha
        if self.smooth_x is None or self.smooth_y is None:
            self.smooth_x = float(raw_x)
            self.smooth_y = float(raw_y)
        else:
            self.smooth_x = self.smooth_x + (float(raw_x) - self.smooth_x) / eff_alpha
            self.smooth_y = self.smooth_y + (float(raw_y) - self.smooth_y) / eff_alpha
        return self.smooth_x, self.smooth_y


class _LowPass1D:
    def __init__(self):
        self.y: Optional[float] = None

    def reset(self):
        self.y = None

    def filter(self, x: float, alpha: float) -> float:
        if self.y is None:
            self.y = float(x)
        else:
            self.y = alpha * float(x) + (1.0 - alpha) * self.y
        return self.y


class OneEuroCursorSmoother:
    """
    2D Vector One-Euro Filter (Casiez et al., CHI 2012) + Adaptive Hysteresis Deadzone:
    - Uses combined 2D speed magnitude `hypot(edx, edy)` so diagonal pointer curves stay isotropically smooth.
    - When `deadzone_px > 0`, pins static pointer jitter (0 px) inside an anchor radius until deliberate
      exit (`1.6 * deadzone_px`) with soft edge subtraction so unlocking never jumps.
    - freeze=True (Pinch-Approach Freeze): drops cutoff strongly to lock pointer during click.
    """

    def __init__(
        self,
        min_cutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
        d_cutoff: float = ONE_EURO_D_CUTOFF,
        deadzone_px: float = 0.0,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.deadzone_px = max(float(deadzone_px), 0.0)
        self.time_fn = time_fn
        self._x_lp = _LowPass1D()
        self._y_lp = _LowPass1D()
        self._dx_lp = _LowPass1D()
        self._dy_lp = _LowPass1D()
        self._last_t: Optional[float] = None
        self._last_raw_x: Optional[float] = None
        self._last_raw_y: Optional[float] = None
        self._dz_anchor_x: Optional[float] = None
        self._dz_anchor_y: Optional[float] = None
        self._dz_locked: bool = True
        self._dz_still_since: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / max(2.0 * math.pi * cutoff, 1e-6)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def set_deadzone(self, deadzone_px: float):
        self.deadzone_px = max(float(deadzone_px), 0.0)

    def reset(self):
        self._x_lp.reset()
        self._y_lp.reset()
        self._dx_lp.reset()
        self._dy_lp.reset()
        self._last_t = None
        self._last_raw_x = None
        self._last_raw_y = None
        self._dz_anchor_x = None
        self._dz_anchor_y = None
        self._dz_locked = True
        self._dz_still_since = None

    def update(
        self,
        raw_x: float,
        raw_y: float,
        now: Optional[float] = None,
        freeze: bool = False,
    ) -> tuple[float, float]:
        rx, ry = float(raw_x), float(raw_y)
        t = float(self.time_fn()) if now is None else float(now)

        if self._last_t is None or self._last_raw_x is None or self._last_raw_y is None:
            self._last_t = t
            self._last_raw_x = rx
            self._last_raw_y = ry
            self._dx_lp.filter(0.0, 1.0)
            self._dy_lp.filter(0.0, 1.0)
            sx = self._x_lp.filter(rx, 1.0)
            sy = self._y_lp.filter(ry, 1.0)
            self._dz_anchor_x = sx
            self._dz_anchor_y = sy
            self._dz_locked = True
            self._dz_still_since = t
            return sx, sy

        dt = max(t - self._last_t, 1e-3)
        self._last_t = t

        dx = (rx - self._last_raw_x) / dt
        dy = (ry - self._last_raw_y) / dt
        self._last_raw_x = rx
        self._last_raw_y = ry

        a_d = self._alpha(self.d_cutoff, dt)
        edx = self._dx_lp.filter(dx, a_d)
        edy = self._dy_lp.filter(dy, a_d)
        speed = math.hypot(edx, edy)

        if freeze:
            eff_cutoff = 0.25
        else:
            eff_cutoff = self.min_cutoff + self.beta * speed

        a_pos = self._alpha(eff_cutoff, dt)
        sx = self._x_lp.filter(rx, a_pos)
        sy = self._y_lp.filter(ry, a_pos)

        if self.deadzone_px <= 0.0:
            return sx, sy

        if self._dz_anchor_x is None or self._dz_anchor_y is None:
            self._dz_anchor_x, self._dz_anchor_y = sx, sy
            self._dz_locked = True
            self._dz_still_since = t
            return sx, sy

        ax, ay = self._dz_anchor_x, self._dz_anchor_y
        dist = math.hypot(sx - ax, sy - ay)
        exit_r = 1.6 * self.deadzone_px

        if self._dz_locked:
            fast_escape = speed > 180.0 and dist > self.deadzone_px
            if dist <= exit_r and not fast_escape:
                return ax, ay
            self._dz_locked = False
            self._dz_still_since = None
            step = max(dist - self.deadzone_px, 0.0)
            ux = (sx - ax) / max(dist, 1e-6)
            uy = (sy - ay) / max(dist, 1e-6)
            self._dz_anchor_x = ax + ux * step
            self._dz_anchor_y = ay + uy * step
            return self._dz_anchor_x, self._dz_anchor_y

        self._dz_anchor_x, self._dz_anchor_y = sx, sy
        if speed < 45.0:
            if self._dz_still_since is None:
                self._dz_still_since = t
            elif (t - self._dz_still_since) >= 0.06:
                self._dz_locked = True
        else:
            self._dz_still_since = None
        return sx, sy


class LandmarkOneEuroSmoother:
    """
    Vectorized, palm-scale-invariant One-Euro Filter for all 21 hand landmarks (2D or 3D).
    - Normalizes velocity by `palm_ref = ||LM9 - LM0||` so both pixel-space (~90 px) and
      metric world-space (~0.095 m) landmarks use identical cutoff tuning.
    - Auto-resets on tracking gaps (`> max_gap_sec`), dimension changes, or sudden hand jumps
      (`> snap_jump_ratio * palm_ref`) so fast re-entries never lag behind.
    """

    def __init__(
        self,
        min_cutoff: float = LANDMARK_ONE_EURO_MIN_CUTOFF,
        beta: float = LANDMARK_ONE_EURO_BETA,
        d_cutoff: float = LANDMARK_ONE_EURO_D_CUTOFF,
        max_gap_sec: float = LANDMARK_SMOOTH_MAX_GAP_SEC,
        snap_jump_ratio: float = LANDMARK_SMOOTH_SNAP_JUMP_RATIO,
        enabled: bool = True,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.max_gap_sec = max(float(max_gap_sec), 1e-3)
        self.snap_jump_ratio = max(float(snap_jump_ratio), 0.5)
        self.enabled = bool(enabled)
        self.time_fn = time_fn
        self._prev_raw: Optional[np.ndarray] = None
        self._prev_filt: Optional[np.ndarray] = None
        self._prev_edv: Optional[np.ndarray] = None
        self._last_t: Optional[float] = None

    def reset(self):
        self._prev_raw = None
        self._prev_filt = None
        self._prev_edv = None
        self._last_t = None

    def set_enabled(self, enabled: bool):
        new_val = bool(enabled)
        if new_val != self.enabled:
            self.enabled = new_val
            self.reset()

    @staticmethod
    def _alpha_scalar(cutoff: float, dt: float) -> float:
        tau = 1.0 / max(2.0 * math.pi * cutoff, 1e-6)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def update(
        self,
        landmarks: Sequence[Sequence[float]],
        now: Optional[float] = None,
    ) -> list[tuple[float, ...]]:
        if not self.enabled:
            return [tuple(float(v) for v in pt) for pt in landmarks]

        arr = np.asarray(landmarks, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 21 or arr.shape[1] < 2:
            raise ValueError(f"Expected (21, D>=2) landmarks array, got {arr.shape}")

        t = float(self.time_fn()) if now is None else float(now)
        palm_ref = max(
            float(np.linalg.norm(arr[9] - arr[0])),
            float(np.linalg.norm(arr[5] - arr[17])),
            1e-4,
        )

        need_reset = (
            self._prev_raw is None
            or self._prev_filt is None
            or self._prev_edv is None
            or self._last_t is None
            or self._prev_raw.shape != arr.shape
        )
        if not need_reset:
            dt_gap = t - self._last_t
            cur_knuckle = 0.5 * (arr[5] + arr[9])
            prev_knuckle = 0.5 * (self._prev_raw[5] + self._prev_raw[9])
            jump_dist = float(np.linalg.norm(cur_knuckle - prev_knuckle))
            if dt_gap > self.max_gap_sec or jump_dist > (self.snap_jump_ratio * palm_ref):
                need_reset = True

        if need_reset:
            self._prev_raw = arr.copy()
            self._prev_filt = arr.copy()
            self._prev_edv = np.zeros_like(arr)
            self._last_t = t
            return [tuple(float(v) for v in row) for row in arr]

        dt = max(t - self._last_t, 1e-3)
        self._last_t = t

        dv = (arr - self._prev_raw) / dt
        self._prev_raw = arr.copy()

        a_d = self._alpha_scalar(self.d_cutoff, dt)
        edv = a_d * dv + (1.0 - a_d) * self._prev_edv
        self._prev_edv = edv

        speed_norm = np.linalg.norm(edv, axis=1) / palm_ref
        fc = self.min_cutoff + self.beta * speed_norm
        tau = 1.0 / np.maximum(2.0 * math.pi * fc, 1e-6)
        a_pos = (1.0 / (1.0 + tau / dt))[:, np.newaxis]

        filt = a_pos * arr + (1.0 - a_pos) * self._prev_filt
        self._prev_filt = filt
        return [tuple(float(v) for v in row) for row in filt]


class RelativeTrackpadMapper:
    """
    Ergonomic Relative Trackpad pointer mapper with CD-Gain Pointer Acceleration and Clutching:
    - Converts normalized hand deltas into screen deltas so arm/elbow can rest on the desk.
    - Slow movements use low gain (0.6x) to reject physiological tremor; fast flicks accelerate up to 3.0x.
    - Releasing clutch (`FIST` / hand loss) preserves cursor position seamlessly for arm repositioning.
    """

    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
        base_gain: float = 2.0,
        deadzone_px: float = 5.0,
        min_cutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
        d_cutoff: float = ONE_EURO_D_CUTOFF,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.screen_width = max(int(screen_width), 1)
        self.screen_height = max(int(screen_height), 1)
        self.base_gain = float(np.clip(base_gain, 0.5, 5.0))
        self.deadzone_px = max(float(deadzone_px), 0.0)
        self.time_fn = time_fn
        self.cur_x: float = self.screen_width * 0.5
        self.cur_y: float = self.screen_height * 0.5
        self._last_out_x: float = self.cur_x
        self._last_out_y: float = self.cur_y
        self._prev_cam: Optional[tuple[float, float]] = None
        self._prev_t: Optional[float] = None
        self._smoother = OneEuroCursorSmoother(
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
            deadzone_px=0.0,
            time_fn=time_fn,
        )

    def set_deadzone(self, deadzone_px: float):
        self.deadzone_px = max(float(deadzone_px), 0.0)

    def set_base_gain(self, gain: float):
        self.base_gain = float(np.clip(gain, 0.5, 5.0))

    def release_clutch(self):
        """Release camera anchor while keeping the smoothed cursor position intact."""
        self.cur_x = float(np.clip(self._last_out_x, 0.0, self.screen_width - 1))
        self.cur_y = float(np.clip(self._last_out_y, 0.0, self.screen_height - 1))
        self._prev_cam = None
        self._prev_t = None
        self._smoother.reset()

    def sync_cursor(self, x: float, y: float):
        """Synchronize internal cursor coordinate when switching from Absolute ROI mode."""
        self.cur_x = float(np.clip(x, 0.0, self.screen_width - 1))
        self.cur_y = float(np.clip(y, 0.0, self.screen_height - 1))
        self._last_out_x = self.cur_x
        self._last_out_y = self.cur_y
        self._smoother.reset()

    def reset(self):
        self.cur_x = self.screen_width * 0.5
        self.cur_y = self.screen_height * 0.5
        self._last_out_x = self.cur_x
        self._last_out_y = self.cur_y
        self._prev_cam = None
        self._prev_t = None
        self._smoother.reset()

    def update(
        self,
        cam_x: float,
        cam_y: float,
        palm_ref: float,
        now: Optional[float] = None,
        freeze: bool = False,
    ) -> tuple[float, float]:
        t = float(self.time_fn()) if now is None else float(now)
        if self._prev_cam is None or self._prev_t is None:
            self._prev_cam = (float(cam_x), float(cam_y))
            self._prev_t = t
            ox, oy = self._smoother.update(self.cur_x, self.cur_y, now=t, freeze=freeze)
            self._last_out_x, self._last_out_y = ox, oy
            return ox, oy

        dt = float(np.clip(t - self._prev_t, 1e-3, 0.25))
        px, py = self._prev_cam
        self._prev_cam = (float(cam_x), float(cam_y))
        self._prev_t = t

        ref = max(float(palm_ref), 1.0)
        dx_norm = (float(cam_x) - px) / ref
        dy_norm = (float(cam_y) - py) / ref
        v_norm = math.hypot(dx_norm, dy_norm) / dt

        # Non-linear CD Gain: low gain on tiny tremor, high gain on deliberate flicks
        t_acc = float(np.clip((v_norm - 0.35) / (2.20 - 0.35), 0.0, 1.0))
        accel = 0.60 + 2.40 * (t_acc ** 1.4)
        if freeze:
            accel *= 0.20

        scale_px = 0.28 * self.screen_width * self.base_gain * accel
        step_x = dx_norm * scale_px
        step_y = dy_norm * scale_px

        if self.deadzone_px > 0.0 and math.hypot(step_x, step_y) < self.deadzone_px * 0.45 and v_norm < 0.25:
            ox, oy = self._smoother.update(self.cur_x, self.cur_y, now=t, freeze=True)
            self._last_out_x, self._last_out_y = ox, oy
            return ox, oy

        self.cur_x = float(np.clip(self.cur_x + step_x, 0.0, self.screen_width - 1))
        self.cur_y = float(np.clip(self.cur_y + step_y, 0.0, self.screen_height - 1))
        ox, oy = self._smoother.update(self.cur_x, self.cur_y, now=t, freeze=freeze)
        self._last_out_x, self._last_out_y = ox, oy
        return ox, oy


def run_smoothing_benchmark(seed: int = 42, fps: float = 60.0) -> dict:
    """
    Simulate realistic cursor trajectory (static hover with camera noise + fast target step + hover)
    and compare Raw vs Paper EMA (alpha=8) vs One-Euro Filter quantitatively.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    n_frames = 180  # 3.0 seconds
    t_arr = np.arange(n_frames) * dt

    # Ideal target: hover at 400px (0..1s), step quickly to 1300px (1..1.25s), hover at 1300px (1.25..3s)
    ideal = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        if i < 60:
            ideal[i] = 400.0
        elif i < 75:
            frac = (i - 60) / 15.0
            ideal[i] = 400.0 + 900.0 * frac
        else:
            ideal[i] = 1300.0

    noisy = ideal + rng.normal(0.0, 5.5, size=n_frames)

    ema = CursorSmoother(alpha=SMOOTHING_ALPHA)
    one_euro = OneEuroCursorSmoother()

    ema_out = np.zeros(n_frames, dtype=np.float64)
    oe_out = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        ex, _ = ema.update(noisy[i], 500.0)
        ox, _ = one_euro.update(noisy[i], 500.0, now=float(t_arr[i]), freeze=False)
        ema_out[i] = ex
        oe_out[i] = ox

    hover_mask = (np.arange(n_frames) >= 95)
    step_mask = (np.arange(n_frames) >= 60) & (np.arange(n_frames) <= 95)

    def _metrics(arr: np.ndarray) -> dict:
        hover_rmse = float(np.sqrt(np.mean((arr[hover_mask] - ideal[hover_mask]) ** 2)))
        step_rmse = float(np.sqrt(np.mean((arr[step_mask] - ideal[step_mask]) ** 2)))
        jitter = float(np.mean(np.abs(np.diff(arr[hover_mask]))))
        # Settling time after step end (frame 75) within 15px of 1300
        settled = np.where((np.arange(n_frames) >= 75) & (np.abs(arr - 1300.0) <= 15.0))[0]
        settling_ms = float((settled[0] - 75) * dt * 1000.0) if len(settled) > 0 else float("nan")
        return {
            "hover_rmse_px": round(hover_rmse, 2),
            "step_lag_rmse_px": round(step_rmse, 2),
            "hover_jitter_px": round(jitter, 2),
            "settling_ms": round(settling_ms, 1),
        }

    return {
        "t_sec": t_arr.tolist(),
        "ideal": ideal.tolist(),
        "noisy": noisy.tolist(),
        "ema": ema_out.tolist(),
        "one_euro": oe_out.tolist(),
        "metrics": {
            "raw": _metrics(noisy),
            "ema": _metrics(ema_out),
            "one_euro": _metrics(oe_out),
        },
    }
