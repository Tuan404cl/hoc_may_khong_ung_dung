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
    One-Euro Filter (Casiez et al., CHI 2012) for 2D cursor coordinates.
    Adapts cutoff frequency dynamically to cursor velocity:
    - Low speed (hovering over small UI buttons): heavy smoothing eliminates jitter.
    - High speed (crossing screen): high cutoff eliminates lag.
    - freeze=True (Pinch-Approach Freeze): drops cutoff strongly to lock pointer during click.
    """

    def __init__(
        self,
        min_cutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
        d_cutoff: float = ONE_EURO_D_CUTOFF,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.time_fn = time_fn
        self._x_lp = _LowPass1D()
        self._y_lp = _LowPass1D()
        self._dx_lp = _LowPass1D()
        self._dy_lp = _LowPass1D()
        self._last_t: Optional[float] = None
        self._last_raw_x: Optional[float] = None
        self._last_raw_y: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / max(2.0 * math.pi * cutoff, 1e-6)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self):
        self._x_lp.reset()
        self._y_lp.reset()
        self._dx_lp.reset()
        self._dy_lp.reset()
        self._last_t = None
        self._last_raw_x = None
        self._last_raw_y = None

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
            return self._x_lp.filter(rx, 1.0), self._y_lp.filter(ry, 1.0)

        dt = max(t - self._last_t, 1e-3)
        self._last_t = t

        dx = (rx - self._last_raw_x) / dt
        dy = (ry - self._last_raw_y) / dt
        self._last_raw_x = rx
        self._last_raw_y = ry

        a_d = self._alpha(self.d_cutoff, dt)
        edx = self._dx_lp.filter(dx, a_d)
        edy = self._dy_lp.filter(dy, a_d)

        if freeze:
            eff_cutoff_x = 0.25
            eff_cutoff_y = 0.25
        else:
            eff_cutoff_x = self.min_cutoff + self.beta * abs(edx)
            eff_cutoff_y = self.min_cutoff + self.beta * abs(edy)

        sx = self._x_lp.filter(rx, self._alpha(eff_cutoff_x, dt))
        sy = self._y_lp.filter(ry, self._alpha(eff_cutoff_y, dt))
        return sx, sy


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
