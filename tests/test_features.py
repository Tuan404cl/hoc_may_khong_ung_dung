import math
import numpy as np
import pytest
from src.config import (
    POSE_CLASSES,
    FEATURE_COUNT,
    SMOOTHING_ALPHA,
    ACTION_DELAY,
    PINCH_THRESHOLD,
    CONFIRM_FRAMES,
    DRAG_HOLD_DURATION,
    DOUBLE_PINCH_WINDOW,
    STATIC_HOLD_DURATION,
    MIN_ML_CONFIDENCE,
)
from src.features import (
    euclidean_distance,
    fingers_up,
    soft_finger_extensions,
    extract_features,
    get_feature_names,
    get_feature_tier_indices,
)


def make_base_hand(offset_x: float = 300.0, offset_y: float = 350.0, scale: float = 1.0) -> list[tuple[float, float]]:
    """Create a 21-landmark hand template with configurable anatomical finger states (all folded by default)."""
    pts = [(offset_x, offset_y)] * 21
    pts[0] = (offset_x, offset_y)
    # Thumb (1..4) anatomically folded inward toward middle PIP (LM10)
    pts[1] = (offset_x - 20 * scale, offset_y - 18 * scale)
    pts[2] = (offset_x - 32 * scale, offset_y - 40 * scale)
    pts[3] = (offset_x - 30 * scale, offset_y - 60 * scale)
    pts[4] = (offset_x - 18 * scale, offset_y - 65 * scale)
    # Fingers (5..8 Index, 9..12 Middle, 13..16 Ring, 17..20 Pinky)
    finger_x_offsets = [-25, -8, 10, 28]
    for f_idx, fx in enumerate(finger_x_offsets):
        base = 5 + f_idx * 4
        bx = offset_x + fx * scale
        pts[base] = (bx, offset_y - 50 * scale)       # MCP
        pts[base + 1] = (bx, offset_y - 75 * scale)   # PIP
        pts[base + 2] = (bx, offset_y - 65 * scale)   # DIP (folded down)
        pts[base + 3] = (bx, offset_y - 55 * scale)   # TIP (folded down)
    return pts


def set_finger_extended(pts: list[tuple[float, float]], finger_idx: int, extended: bool = True, scale: float = 1.0):
    """finger_idx: 0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Pinky"""
    ox, oy = pts[0]
    if finger_idx == 0:
        if extended:
            pts[3] = (ox - 48 * scale, oy - 55 * scale)
            pts[4] = (ox - 68 * scale, oy - 68 * scale)
        else:
            pts[3] = (ox - 30 * scale, oy - 60 * scale)
            pts[4] = (ox - 18 * scale, oy - 65 * scale)
    else:
        base = 5 + (finger_idx - 1) * 4
        bx, pip_y = pts[base + 1]
        if extended:
            pts[base + 2] = (bx, pip_y - 20 * scale)
            pts[base + 3] = (bx, pip_y - 40 * scale)
        else:
            pts[base + 2] = (bx, pip_y + 10 * scale)
            pts[base + 3] = (bx, pip_y + 20 * scale)


def rotate_landmarks(pts: list[tuple[float, float]], angle_deg: float) -> list[tuple[float, float]]:
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    wx, wy = pts[0]
    return [
        (wx + (px - wx) * cos_a - (py - wy) * sin_a, wy + (px - wx) * sin_a + (py - wy) * cos_a)
        for (px, py) in pts
    ]


def test_config_constants():
    assert len(POSE_CLASSES) == 11
    assert FEATURE_COUNT == 66
    assert SMOOTHING_ALPHA == 8.0
    assert ACTION_DELAY == 0.4
    assert PINCH_THRESHOLD == 30.0
    assert CONFIRM_FRAMES == 3
    assert DRAG_HOLD_DURATION == 0.35
    assert DOUBLE_PINCH_WINDOW == 0.45
    assert STATIC_HOLD_DURATION == 0.85
    assert MIN_ML_CONFIDENCE == 0.60


def test_euclidean_distance():
    assert pytest.approx(euclidean_distance((0.0, 0.0), (3.0, 4.0))) == 5.0
    assert pytest.approx(euclidean_distance((10.0, 20.0), (10.0, 20.0))) == 0.0


def test_fingers_up_all_configurations():
    pts = make_base_hand()
    assert fingers_up(pts) == [0, 0, 0, 0, 0]

    set_finger_extended(pts, 1, True)
    assert fingers_up(pts) == [0, 1, 0, 0, 0]

    set_finger_extended(pts, 2, True)
    assert fingers_up(pts) == [0, 1, 1, 0, 0]

    for i in range(5):
        set_finger_extended(pts, i, True)
    assert fingers_up(pts) == [1, 1, 1, 1, 1]


def test_extract_features_shape_and_translation_invariance():
    assert len(get_feature_names()) == FEATURE_COUNT

    pts1 = make_base_hand(offset_x=100.0, offset_y=200.0, scale=1.0)
    set_finger_extended(pts1, 1, True)

    pts2 = make_base_hand(offset_x=450.0, offset_y=380.0, scale=1.0)
    set_finger_extended(pts2, 1, True)

    feat1 = extract_features(pts1)
    feat2 = extract_features(pts2)

    assert feat1.shape == (66,)
    assert np.allclose(feat1, feat2, atol=1e-5)


@pytest.mark.parametrize(
    "expected_state",
    [
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ],
)
def test_mirror_and_handedness_invariance(expected_state):
    pts = make_base_hand(offset_x=300.0, offset_y=350.0, scale=1.2)
    for idx, flag in enumerate(expected_state):
        set_finger_extended(pts, idx, bool(flag), scale=1.2)

    mirrored_pts = [(640.0 - px, py) for (px, py) in pts]

    assert fingers_up(pts) == expected_state
    assert fingers_up(mirrored_pts) == expected_state

    feat_orig = extract_features(pts)
    feat_mirror = extract_features(mirrored_pts)
    assert feat_orig.shape == (66,)
    assert np.allclose(feat_orig, feat_mirror, atol=1e-5)


@pytest.mark.parametrize("angle_deg", [-25.0, 25.0])
def test_rotation_invariance(angle_deg):
    pts = make_base_hand(offset_x=320.0, offset_y=320.0, scale=1.25)
    set_finger_extended(pts, 1, True, scale=1.25)
    set_finger_extended(pts, 2, True, scale=1.25)

    rotated = rotate_landmarks(pts, angle_deg)
    assert fingers_up(rotated) == [0, 1, 1, 0, 0]
    feat_orig = extract_features(pts)
    feat_rot = extract_features(rotated)
    assert feat_rot.shape == (66,)
    assert np.allclose(feat_orig, feat_rot, atol=1e-5)


def test_feature_tiers():
    tiers = get_feature_tier_indices()
    assert len(tiers["tier1_coords_40d"]) == 40
    assert len(tiers["tier2_coords_fingers_dist_56d"]) == 56
    assert len(tiers["tier3_full_66d"]) == 66
    names = get_feature_names()
    assert names[40:45] == ["thumb_ext", "index_ext", "middle_ext", "ring_ext", "pinky_ext"]


def test_soft_finger_extensions_continuous_and_invariance():
    pts = make_base_hand(offset_x=260.0, offset_y=320.0, scale=1.15)
    set_finger_extended(pts, 1, True, scale=1.15)
    set_finger_extended(pts, 2, True, scale=1.15)

    ext = soft_finger_extensions(pts)
    assert len(ext) == 5
    assert all(-1.0 <= v <= 1.0 for v in ext)
    # Index & middle are extended (> 0), others folded (< 0)
    assert ext[1] > 0.0 and ext[2] > 0.0
    assert ext[3] < 0.0 and ext[4] < 0.0

    # Translation invariance
    translated = [(px + 120.0, py - 45.0) for (px, py) in pts]
    assert np.allclose(ext, soft_finger_extensions(translated), atol=1e-5)

    # Uniform scale invariance
    wx, wy = pts[0]
    scaled = [(wx + (px - wx) * 1.4, wy + (py - wy) * 1.4) for (px, py) in pts]
    assert np.allclose(ext, soft_finger_extensions(scaled), atol=1e-5)

    # Horizontal mirror invariance
    mirrored = [(640.0 - px, py) for (px, py) in pts]
    assert np.allclose(ext, soft_finger_extensions(mirrored), atol=1e-5)

    # Wrist rotation invariance
    rotated = rotate_landmarks(pts, -25.0)
    assert np.allclose(ext, soft_finger_extensions(rotated), atol=1e-5)
