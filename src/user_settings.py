"""Persistent user settings loader, validator, and writer (`data/user_settings.json`)."""

import json
from pathlib import Path
from typing import Any, Optional

from src.config import (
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
    INTERACTION_PROFILES,
    MIN_ML_CONFIDENCE,
    MULTITASK_MIN_ML_CONFIDENCE,
    POWER_PROFILES,
    ROI_MARGIN_X,
    TRACKER_BACKENDS,
    USER_SETTINGS_PATH,
)

DEFAULT_USER_SETTINGS: dict[str, Any] = {
    "model_key": DEFAULT_MODEL_KEY,
    "interaction_profile": DEFAULT_INTERACTION_PROFILE,
    "power_profile": DEFAULT_POWER_PROFILE,
    "tracker_backend": DEFAULT_TRACKER_BACKEND,
    "cursor_mode": DEFAULT_CURSOR_MODE,
    "deadzone_px": float(DEFAULT_DEADZONE_PX),
    "enable_palm_blend": DEFAULT_PALM_BLEND,
    "enable_comfort_roi": DEFAULT_COMFORT_ROI,
    "relative_gain": float(DEFAULT_RELATIVE_GAIN),
    "smoother_mode": "one_euro",
    "use_roi": True,
    "roi_margin": float(ROI_MARGIN_X),
    "min_confidence": float(MIN_ML_CONFIDENCE),
    "multitask_min_confidence": float(MULTITASK_MIN_ML_CONFIDENCE),
    "drag_hold_duration": float(DRAG_HOLD_DURATION),
    "scroll_sensitivity": float(DEFAULT_SCROLL_SENSITIVITY),
    "enable_velocity_gate": True,
    "enable_pinch_guard": True,
    "enable_landmark_smoothing": DEFAULT_LANDMARK_SMOOTHING,
    "enable_depth_guard": DEFAULT_ENABLE_DEPTH_GUARD,
    "enable_live_arena": False,
    "show_camera_preview": True,
    "window_opacity": 1.0,
}

_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "roi_margin": (0.0, 0.30),
    "min_confidence": (0.40, 0.90),
    "multitask_min_confidence": (0.50, 0.95),
    "drag_hold_duration": (0.20, 0.65),
    "scroll_sensitivity": (1.0, 5.0),
    "deadzone_px": (0.0, 15.0),
    "relative_gain": (0.8, 4.0),
    "window_opacity": (0.55, 1.0),
}

_BOOL_KEYS: tuple[str, ...] = (
    "use_roi",
    "enable_velocity_gate",
    "enable_pinch_guard",
    "enable_landmark_smoothing",
    "enable_depth_guard",
    "enable_live_arena",
    "show_camera_preview",
    "enable_palm_blend",
    "enable_comfort_roi",
)


def sanitize_user_settings(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Validate and clamp raw settings dict onto safe bounds, filling missing keys from defaults."""
    out = dict(DEFAULT_USER_SETTINGS)
    if not isinstance(raw, dict):
        return out

    mk = str(raw.get("model_key", out["model_key"])).lower()
    if mk in AVAILABLE_MODELS:
        out["model_key"] = mk

    prof = str(raw.get("interaction_profile", out["interaction_profile"])).lower()
    if prof in INTERACTION_PROFILES:
        out["interaction_profile"] = prof

    pp = str(raw.get("power_profile", out["power_profile"])).lower()
    if pp in POWER_PROFILES:
        out["power_profile"] = pp

    tb = str(raw.get("tracker_backend", out["tracker_backend"])).lower()
    if tb in TRACKER_BACKENDS:
        out["tracker_backend"] = tb

    cm = str(raw.get("cursor_mode", out["cursor_mode"])).lower()
    if cm in CURSOR_MODES:
        out["cursor_mode"] = cm

    sm = str(raw.get("smoother_mode", out["smoother_mode"])).lower()
    if sm in ("one_euro", "ema"):
        out["smoother_mode"] = sm

    for bkey in _BOOL_KEYS:
        if bkey in raw and isinstance(raw[bkey], (bool, int)):
            out[bkey] = bool(raw[bkey])

    for fkey, (lo, hi) in _FLOAT_BOUNDS.items():
        if fkey in raw:
            try:
                val = float(raw[fkey])
                if val == val:  # exclude NaN
                    out[fkey] = round(max(lo, min(hi, val)), 4)
            except (TypeError, ValueError):
                pass

    return out


def load_user_settings(path: Path = USER_SETTINGS_PATH) -> dict[str, Any]:
    """Load persisted settings from JSON, falling back cleanly to defaults if missing or corrupt."""
    p = Path(path)
    if not p.exists():
        return dict(DEFAULT_USER_SETTINGS)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return dict(DEFAULT_USER_SETTINGS)
    return sanitize_user_settings(raw)


def save_user_settings(settings: dict[str, Any], path: Path = USER_SETTINGS_PATH) -> Path:
    """Sanitize and persist settings to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_user_settings(settings)
    p.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    return p
