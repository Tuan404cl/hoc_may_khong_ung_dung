import json

from src.user_settings import (
    DEFAULT_USER_SETTINGS,
    load_user_settings,
    sanitize_user_settings,
    save_user_settings,
)


def test_load_missing_or_corrupt_returns_defaults(tmp_path):
    assert DEFAULT_USER_SETTINGS["power_profile"] == "balanced"
    assert DEFAULT_USER_SETTINGS["tracker_backend"] == "cpu"
    assert DEFAULT_USER_SETTINGS["cursor_mode"] == "absolute"
    assert DEFAULT_USER_SETTINGS["deadzone_px"] == 5.0
    assert DEFAULT_USER_SETTINGS["enable_palm_blend"] is False
    assert DEFAULT_USER_SETTINGS["enable_comfort_roi"] is False
    assert DEFAULT_USER_SETTINGS["relative_gain"] == 2.0
    assert DEFAULT_USER_SETTINGS["enable_live_arena"] is False
    assert DEFAULT_USER_SETTINGS["enable_landmark_smoothing"] is True
    assert DEFAULT_USER_SETTINGS["enable_depth_guard"] is True
    assert DEFAULT_USER_SETTINGS["show_camera_preview"] is True

    missing = tmp_path / "missing_settings.json"
    assert load_user_settings(missing) == DEFAULT_USER_SETTINGS

    corrupt = tmp_path / "corrupt_settings.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    assert load_user_settings(corrupt) == DEFAULT_USER_SETTINGS


def test_save_and_load_roundtrip_and_sanitization(tmp_path):
    cfg_path = tmp_path / "user_settings.json"
    dirty = {
        "model_key": "SVM",
        "interaction_profile": "MINIMAL",
        "power_profile": "ECO",
        "tracker_backend": "GPU",
        "cursor_mode": "RELATIVE",
        "deadzone_px": 25.0,
        "enable_palm_blend": True,
        "enable_comfort_roi": True,
        "relative_gain": 3.2,
        "smoother_mode": "invalid_filter",
        "roi_margin": 0.99,
        "min_confidence": 0.10,
        "multitask_min_confidence": 0.80,
        "drag_hold_duration": 0.45,
        "scroll_sensitivity": 3.5,
        "enable_velocity_gate": False,
        "enable_pinch_guard": True,
        "enable_landmark_smoothing": False,
        "enable_depth_guard": False,
        "enable_live_arena": True,
        "show_camera_preview": False,
        "window_opacity": 0.25,
    }
    save_user_settings(dirty, path=cfg_path)
    loaded = load_user_settings(cfg_path)

    assert loaded["model_key"] == "svm"
    assert loaded["interaction_profile"] == "minimal"
    assert loaded["power_profile"] == "eco"
    assert loaded["tracker_backend"] == "gpu"
    assert loaded["cursor_mode"] == "relative"
    assert loaded["deadzone_px"] == 15.0
    assert loaded["enable_palm_blend"] is True
    assert loaded["enable_comfort_roi"] is True
    assert loaded["relative_gain"] == 3.2
    assert sanitize_user_settings({"cursor_mode": "invalid"})["cursor_mode"] == "absolute"
    assert sanitize_user_settings({"tracker_backend": "invalid"})["tracker_backend"] == "cpu"
    assert sanitize_user_settings({"tracker_backend": "auto"})["tracker_backend"] == "auto"
    assert loaded["smoother_mode"] == DEFAULT_USER_SETTINGS["smoother_mode"]
    assert loaded["roi_margin"] == 0.30
    assert loaded["min_confidence"] == 0.40
    assert loaded["multitask_min_confidence"] == 0.80
    assert loaded["drag_hold_duration"] == 0.45
    assert loaded["scroll_sensitivity"] == 3.5
    assert loaded["enable_velocity_gate"] is False
    assert loaded["enable_pinch_guard"] is True
    assert loaded["enable_landmark_smoothing"] is False
    assert loaded["enable_depth_guard"] is False
    assert loaded["enable_live_arena"] is True
    assert loaded["show_camera_preview"] is False
    assert loaded["window_opacity"] == 0.55

    raw_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw_json == sanitize_user_settings(dirty)
