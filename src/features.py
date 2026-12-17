"""Step 3: Data Preprocessing and 66-D Rotation-, Scale-, Translation-, and Mirror-Invariant Feature Extraction."""

import math
from typing import Optional, Sequence
import numpy as np


FINGER_JOINT_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (1, 2, 3),    # Thumb CMC-MCP-IP
    (2, 3, 4),    # Thumb MCP-IP-TIP
    (5, 6, 7),    # Index MCP-PIP-DIP
    (6, 7, 8),    # Index PIP-DIP-TIP
    (9, 10, 11),  # Middle MCP-PIP-DIP
    (10, 11, 12), # Middle PIP-DIP-TIP
    (13, 14, 15), # Ring MCP-PIP-DIP
    (14, 15, 16), # Ring PIP-DIP-TIP
    (17, 18, 19), # Pinky MCP-PIP-DIP
    (18, 19, 20), # Pinky PIP-DIP-TIP
)

JOINT_ANGLE_NAMES: list[str] = [
    "angle_cos_thumb_mcp",
    "angle_cos_thumb_ip",
    "angle_cos_index_pip",
    "angle_cos_index_dip",
    "angle_cos_middle_pip",
    "angle_cos_middle_dip",
    "angle_cos_ring_pip",
    "angle_cos_ring_dip",
    "angle_cos_pinky_pip",
    "angle_cos_pinky_dip",
]

DISTANCE_FEATURE_NAMES: list[str] = [
    "dist_thumb_index_norm",
    "dist_thumb_middle_norm",
    "dist_thumb_ring_norm",
    "dist_index_middle_norm",
    "dist_middle_ring_norm",
    "dist_ring_pinky_norm",
    "dist_thumb_pinky_norm",
    "thumb_outward_ratio",
    "index_tip_palm_ratio",
    "middle_tip_palm_ratio",
    "pinch_index_vs_middle_ratio",
]


def euclidean_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Paper Eq. (3): Euclidean distance between two 2D points."""
    return math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]))


def euclidean_distance_3d(p1: Sequence[float], p2: Sequence[float]) -> float:
    """3D Euclidean distance when both points expose (x, y, z); falls back to 2D otherwise."""
    dx = float(p2[0]) - float(p1[0])
    dy = float(p2[1]) - float(p1[1])
    if len(p1) >= 3 and len(p2) >= 3:
        dz = float(p2[2]) - float(p1[2])
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    return math.hypot(dx, dy)


def compute_3d_pinch_metrics(
    landmarks_3d: Optional[Sequence[Sequence[float]]] = None,
    world_landmarks: Optional[Sequence[Sequence[float]]] = None,
) -> Optional[dict]:
    """
    Compute palm-normalized 3D Euclidean & Z-separation pinch metrics from metric world landmarks
    (preferred) or image-space 3D landmarks. Returns None if no valid 3D coordinates are available.
    """
    pts: Optional[Sequence[Sequence[float]]] = None
    source = ""
    if (
        world_landmarks is not None
        and len(world_landmarks) == 21
        and all(len(pt) >= 3 for pt in world_landmarks)
    ):
        pts = world_landmarks
        source = "world_3d"
    elif (
        landmarks_3d is not None
        and len(landmarks_3d) == 21
        and all(len(pt) >= 3 for pt in landmarks_3d)
    ):
        pts = landmarks_3d
        source = "image_3d"
    else:
        return None

    palm_ref_3d = euclidean_distance_3d(pts[0], pts[9])
    if palm_ref_3d < 1e-6:
        return None

    d_idx_3d = euclidean_distance_3d(pts[4], pts[8])
    d_mid_3d = euclidean_distance_3d(pts[4], pts[12])
    z_idx = abs(float(pts[4][2]) - float(pts[8][2]))
    z_mid = abs(float(pts[4][2]) - float(pts[12][2]))

    return {
        "source": source,
        "palm_ref_3d": float(palm_ref_3d),
        "pinch_index_3d_ratio": float(d_idx_3d / palm_ref_3d),
        "pinch_middle_3d_ratio": float(d_mid_3d / palm_ref_3d),
        "pinch_index_z_ratio": float(z_idx / palm_ref_3d),
        "pinch_middle_z_ratio": float(z_mid / palm_ref_3d),
        "pinch_index_mm": round(d_idx_3d * 1000.0, 1) if source == "world_3d" else None,
        "pinch_middle_mm": round(d_mid_3d * 1000.0, 1) if source == "world_3d" else None,
    }


def compute_palm_basis(
    landmarks_px: Sequence[Sequence[float]],
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """
    Compute an orthonormal, mirror- and rotation-invariant palm basis (u, v, palm_ref):
    - v: unit vector from Wrist (LM0) toward Middle MCP (LM9) (upward palm axis).
    - u: Gram-Schmidt orthogonalized unit vector from Pinky MCP (LM17) toward Index MCP (LM5)
         (lateral outward axis toward thumb side; flips sign naturally under horizontal mirroring).
    - palm_ref: ||LM9 - LM0|| used as anatomical palm scale.
    """
    if len(landmarks_px) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks_px)}")

    vx_raw = float(landmarks_px[9][0]) - float(landmarks_px[0][0])
    vy_raw = float(landmarks_px[9][1]) - float(landmarks_px[0][1])
    palm_ref = max(math.hypot(vx_raw, vy_raw), 1e-6)
    vx, vy = vx_raw / palm_ref, vy_raw / palm_ref

    ux_raw = float(landmarks_px[5][0]) - float(landmarks_px[17][0])
    uy_raw = float(landmarks_px[5][1]) - float(landmarks_px[17][1])
    dot_uv = ux_raw * vx + uy_raw * vy
    ux_orth = ux_raw - dot_uv * vx
    uy_orth = uy_raw - dot_uv * vy
    u_norm = math.hypot(ux_orth, uy_orth)
    if u_norm < 1e-6:
        # Degenerate fallback: perpendicular to v
        ux, uy = -vy, vx
    else:
        ux, uy = ux_orth / u_norm, uy_orth / u_norm

    return (ux, uy), (vx, vy), palm_ref


def joint_angle_cos(
    p_a: Sequence[float],
    p_b: Sequence[float],
    p_c: Sequence[float],
) -> float:
    """Return cosine of joint angle at p_b between (p_a - p_b) and (p_c - p_b), clipped to [-1.0, 1.0]."""
    ax = float(p_a[0]) - float(p_b[0])
    ay = float(p_a[1]) - float(p_b[1])
    cx = float(p_c[0]) - float(p_b[0])
    cy = float(p_c[1]) - float(p_b[1])
    norm_a = math.hypot(ax, ay)
    norm_c = math.hypot(cx, cy)
    if norm_a < 1e-6 or norm_c < 1e-6:
        return 0.0
    cos_val = (ax * cx + ay * cy) / (norm_a * norm_c)
    return float(max(-1.0, min(1.0, cos_val)))


def fingers_up(landmarks_px: Sequence[Sequence[float]]) -> list[int]:
    """
    Determine rotation-, mirror-, and handedness-invariant binary finger extension vector
    [Thumb, Index, Middle, Ring, Pinky] in the anatomical palm basis (u, v).
    - Thumb: projection of (LM4 - LM3) onto lateral axis u > 0 AND anatomical distance ratios.
    - Other 4 fingers: projection of (tip - pip) onto upward palm axis v > 0 AND d(0, tip) > d(0, pip).
    """
    if len(landmarks_px) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks_px)}")

    (ux, uy), (vx, vy), palm_ref = compute_palm_basis(landmarks_px)
    state: list[int] = []

    proj_4_3 = (float(landmarks_px[4][0]) - float(landmarks_px[3][0])) * ux + (
        float(landmarks_px[4][1]) - float(landmarks_px[3][1])
    ) * uy
    d_4_17 = euclidean_distance(landmarks_px[4], landmarks_px[17])
    d_3_17 = max(euclidean_distance(landmarks_px[3], landmarks_px[17]), 1e-6)
    d_4_10 = euclidean_distance(landmarks_px[4], landmarks_px[10])

    thumb_extended = 1 if (proj_4_3 > 0.0 and d_4_17 > 1.06 * d_3_17 and d_4_10 > 0.45 * palm_ref) else 0
    state.append(thumb_extended)

    # Index (8 vs 6), Middle (12 vs 10), Ring (16 vs 14), Pinky (20 vs 18)
    for tip_idx in (8, 12, 16, 20):
        pip_idx = tip_idx - 2
        proj_tip_pip = (float(landmarks_px[tip_idx][0]) - float(landmarks_px[pip_idx][0])) * vx + (
            float(landmarks_px[tip_idx][1]) - float(landmarks_px[pip_idx][1])
        ) * vy
        extended = (
            1
            if (
                proj_tip_pip > 0.0
                and euclidean_distance(landmarks_px[0], landmarks_px[tip_idx])
                > euclidean_distance(landmarks_px[0], landmarks_px[pip_idx])
            )
            else 0
        )
        state.append(extended)

    return state


def soft_finger_extensions(landmarks_px: Sequence[Sequence[float]]) -> list[float]:
    """
    Compute rotation-, scale-, translation-, and mirror-invariant continuous finger extension scores
    in [-1.0, 1.0] for [Thumb, Index, Middle, Ring, Pinky] to eliminate hard 0/1 boundary flipping.
    """
    if len(landmarks_px) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks_px)}")

    (ux, uy), (vx, vy), palm_ref = compute_palm_basis(landmarks_px)
    scores: list[float] = []

    proj_4_3 = (float(landmarks_px[4][0]) - float(landmarks_px[3][0])) * ux + (
        float(landmarks_px[4][1]) - float(landmarks_px[3][1])
    ) * uy
    d_4_17 = euclidean_distance(landmarks_px[4], landmarks_px[17])
    d_3_17 = max(euclidean_distance(landmarks_px[3], landmarks_px[17]), 1e-6)
    d_4_10 = euclidean_distance(landmarks_px[4], landmarks_px[10])

    thumb_score = math.tanh(
        2.5 * (proj_4_3 / palm_ref)
        + 2.0 * (d_4_17 / d_3_17 - 1.06)
        + 1.5 * (d_4_10 / palm_ref - 0.45)
    )
    scores.append(float(thumb_score))

    for tip_idx in (8, 12, 16, 20):
        pip_idx = tip_idx - 2
        proj_tip_pip = (float(landmarks_px[tip_idx][0]) - float(landmarks_px[pip_idx][0])) * vx + (
            float(landmarks_px[tip_idx][1]) - float(landmarks_px[pip_idx][1])
        ) * vy
        d_wrist_tip = euclidean_distance(landmarks_px[0], landmarks_px[tip_idx])
        d_wrist_pip = euclidean_distance(landmarks_px[0], landmarks_px[pip_idx])
        f_score = math.tanh(
            2.5 * (proj_tip_pip / palm_ref) + 1.5 * ((d_wrist_tip - d_wrist_pip) / palm_ref)
        )
        scores.append(float(f_score))

    return scores


def compute_hand_scale(landmarks_px: Sequence[Sequence[float]]) -> float:
    """Compute reference hand scale (max distance from wrist) to normalize coordinates."""
    wrist_x, wrist_y = float(landmarks_px[0][0]), float(landmarks_px[0][1])
    max_dist = max(
        math.hypot(float(pt[0]) - wrist_x, float(pt[1]) - wrist_y)
        for pt in landmarks_px
    )
    return max(max_dist, 1e-6)


def extract_features(landmarks_px: Sequence[Sequence[float]]) -> np.ndarray:
    """
    Extract a 66-dimensional translation-, scale-, rotation-, and mirror/chirality-invariant feature vector:
    - [0..39] (40 values): LM1..LM20 projected onto orthonormal palm basis (u, v), normalized by hand scale
    - [40..44] (5 values): Continuous soft finger extension scores in [-1, 1] [Thumb, Index, Middle, Ring, Pinky]
    - [45..54] (10 values): Joint flexion cosines across 5 fingers x 2 joints
    - [55..65] (11 values): Key normalized geometric distances & pinch discrimination ratios
    """
    if len(landmarks_px) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks_px)}")

    wrist_x, wrist_y = float(landmarks_px[0][0]), float(landmarks_px[0][1])
    scale = compute_hand_scale(landmarks_px)
    (ux, uy), (vx, vy), palm_ref = compute_palm_basis(landmarks_px)

    # 1. 40 palm-frame projected relative coordinates (LM1..LM20; LM0 is always (0, 0))
    rel_coords: list[float] = []
    for i in range(1, 21):
        dx = float(landmarks_px[i][0]) - wrist_x
        dy = float(landmarks_px[i][1]) - wrist_y
        rel_coords.append((dx * ux + dy * uy) / scale)
        rel_coords.append((dx * vx + dy * vy) / scale)

    # 2. 5 continuous soft finger extension scores (prevents brittle 0/1 shortcut learning)
    f_ext = soft_finger_extensions(landmarks_px)

    # 3. 10 joint flexion cosines
    angles = [
        joint_angle_cos(landmarks_px[a], landmarks_px[b], landmarks_px[c])
        for (a, b, c) in FINGER_JOINT_TRIPLETS
    ]

    # 4. 11 normalized geometric distances & pinch ratios
    d_thumb_index_px = euclidean_distance(landmarks_px[4], landmarks_px[8])
    d_thumb_middle_px = euclidean_distance(landmarks_px[4], landmarks_px[12])
    d_thumb_index = d_thumb_index_px / palm_ref
    d_thumb_middle = d_thumb_middle_px / palm_ref
    d_thumb_ring = euclidean_distance(landmarks_px[4], landmarks_px[16]) / palm_ref
    d_index_middle = euclidean_distance(landmarks_px[8], landmarks_px[12]) / palm_ref
    d_middle_ring = euclidean_distance(landmarks_px[12], landmarks_px[16]) / palm_ref
    d_ring_pinky = euclidean_distance(landmarks_px[16], landmarks_px[20]) / palm_ref
    d_thumb_pinky = euclidean_distance(landmarks_px[4], landmarks_px[20]) / palm_ref
    thumb_outward_ratio = euclidean_distance(landmarks_px[4], landmarks_px[17]) / max(
        euclidean_distance(landmarks_px[3], landmarks_px[17]), 1e-6
    )
    index_tip_palm_ratio = euclidean_distance(landmarks_px[8], landmarks_px[0]) / palm_ref
    middle_tip_palm_ratio = euclidean_distance(landmarks_px[12], landmarks_px[0]) / palm_ref
    pinch_index_vs_middle_ratio = min(d_thumb_index_px / max(d_thumb_middle_px, 1e-6), 5.0)

    distances = [
        d_thumb_index,
        d_thumb_middle,
        d_thumb_ring,
        d_index_middle,
        d_middle_ring,
        d_ring_pinky,
        d_thumb_pinky,
        thumb_outward_ratio,
        index_tip_palm_ratio,
        middle_tip_palm_ratio,
        pinch_index_vs_middle_ratio,
    ]

    return np.array(rel_coords + f_ext + angles + distances, dtype=np.float64)


def get_feature_names() -> list[str]:
    """Return human-readable names for all 66 features."""
    names: list[str] = []
    for i in range(1, 21):
        names.append(f"lm{i}_u")
        names.append(f"lm{i}_v")
    names.extend(["thumb_ext", "index_ext", "middle_ext", "ring_ext", "pinky_ext"])
    names.extend(JOINT_ANGLE_NAMES)
    names.extend(DISTANCE_FEATURE_NAMES)
    return names


def get_feature_tier_indices() -> dict[str, list[int]]:
    """Return column indices for 3-tier feature ablation studies (40D -> 56D -> 66D)."""
    return {
        "tier1_coords_40d": list(range(0, 40)),
        "tier2_coords_fingers_dist_56d": list(range(0, 45)) + list(range(55, 66)),
        "tier3_full_66d": list(range(0, 66)),
    }
