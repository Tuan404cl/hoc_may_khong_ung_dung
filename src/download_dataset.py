"""
Step 2a: Download Real MediaPipe Hand Landmark Dataset from Public GitHub Repository
and Build the Zero-Leakage 10-Class Orthogonal Natural Ergonomic Gesture Dataset (6,000 samples x 66 features).

Source Dataset:
- Public Repository: https://github.com/kinivi/hand-gesture-recognition-mediapipe
- Raw File: model/keypoint_classifier/keypoint.csv (4,787 real human hand skeletons)

Zero-Leakage Guarantee:
- Raw human skeletons are partitioned into N_GROUPS=50 strictly disjoint pools BEFORE synthesis.
- Every synthesized sample inherits `skeleton_group_id`, enabling StratifiedGroupKFold CV and unseen-skeleton test splits.
"""

import math
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

from src.config import (
    CAMERA_WIDTH,
    RAW_GITHUB_CSV_PATH,
    DATASET_CSV_PATH,
    POSE_CLASSES,
)
from src.features import extract_features, get_feature_names

GITHUB_KEYPOINT_CSV_URL = (
    "https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/"
    "main/model/keypoint_classifier/keypoint.csv"
)
N_GROUPS: int = 50


def download_github_keypoint_csv(target_path: Path = RAW_GITHUB_CSV_PATH) -> Path:
    """Download the real MediaPipe 21-landmark dataset directly from GitHub."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not target_path.exists() or target_path.stat().st_size < 1000:
        print(f"[Dataset] Downloading real MediaPipe landmarks from:\n  {GITHUB_KEYPOINT_CSV_URL}")
        req = urllib.request.Request(
            GITHUB_KEYPOINT_CSV_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        target_path.write_bytes(content)
        print(f"[Dataset] Saved {len(content):,} bytes to {target_path}")
    else:
        print(f"[Dataset] Using cached GitHub dataset at {target_path} ({target_path.stat().st_size:,} bytes)")
    return target_path


def row_to_landmarks_px(
    coords_42: np.ndarray,
    base_x: float = 320.0,
    base_y: float = 360.0,
    hand_px_scale: float = 150.0,
) -> list[tuple[float, float]]:
    """Convert normalized 42-element [x0, y0, ..., x20, y20] row from GitHub CSV to 21 pixel landmarks."""
    pts = []
    for i in range(21):
        nx = float(coords_42[2 * i])
        ny = float(coords_42[2 * i + 1])
        pts.append((base_x + nx * hand_px_scale, base_y + ny * hand_px_scale))
    # Canonicalize horizontal orientation before blending open & fist skeletons
    if pts[5][0] > pts[17][0]:
        pts = [(2.0 * base_x - px, py) for (px, py) in pts]
    return pts


def _apply_pose_geometry(
    open_pts: list[tuple[float, float]],
    fist_pts: list[tuple[float, float]],
    pose_id: int,
    rng: np.random.Generator,
    clean_mode: bool = False,
) -> list[tuple[float, float]]:
    """Construct anatomical 21-landmark geometry for a given pose_id from open/fist bases."""
    pts = [list(p) for p in fist_pts]
    for k in (0, 1, 2, 5, 9, 13, 17):
        pts[k] = [
            0.7 * open_pts[k][0] + 0.3 * fist_pts[k][0],
            0.7 * open_pts[k][1] + 0.3 * fist_pts[k][1],
        ]

    # Palm basis: u (Pinky MCP 17 -> Index MCP 5), v (Wrist 0 -> Middle MCP 9)
    ux_r, uy_r = pts[5][0] - pts[17][0], pts[5][1] - pts[17][1]
    u_len = max(math.hypot(ux_r, uy_r), 1e-6)
    ux, uy = ux_r / u_len, uy_r / u_len

    vx_r, vy_r = pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]
    palm = max(math.hypot(vx_r, vy_r), 1e-6)
    vx, vy = vx_r / palm, vy_r / palm

    # Realistic palm aspect-ratio scaling along u (simulating broader/narrower hands)
    if not clean_mode:
        aspect_u = float(rng.uniform(0.90, 1.12))
        wx, wy = pts[0]
        for k in (1, 2, 5, 9, 13, 17):
            dx, dy = pts[k][0] - wx, pts[k][1] - wy
            proj_u = dx * ux + dy * uy
            proj_v = dx * vx + dy * vy
            pts[k] = [
                wx + proj_u * aspect_u * ux + proj_v * vx,
                wy + proj_u * aspect_u * uy + proj_v * vy,
            ]

    def set_chain(finger_indices: tuple[int, ...], extended: bool, spread_u: float = 0.0):
        src = open_pts if extended else fist_pts
        for rank, idx in enumerate(finger_indices):
            factor = (rank + 1) / len(finger_indices)
            pts[idx] = [
                src[idx][0] + spread_u * ux * factor,
                src[idx][1] + spread_u * uy * factor,
            ]

    thumb_chain = (2, 3, 4)
    index_chain = (6, 7, 8)
    middle_chain = (10, 11, 12)
    ring_chain = (14, 15, 16)
    pinky_chain = (18, 19, 20)

    def fold_thumb(natural_rest: bool = False):
        set_chain(thumb_chain, False)
        if natural_rest and not clean_mode:
            # Cover varied natural resting thumb positions during POINT_POSE without touching LM12
            u_off = float(rng.uniform(-0.34, -0.05))
            v_off = float(rng.uniform(-0.02, 0.16))
        else:
            u_off, v_off = -0.26, 0.08
        pts[2] = [
            pts[1][0] + 0.14 * palm * ux + 0.22 * palm * vx,
            pts[1][1] + 0.14 * palm * uy + 0.22 * palm * vy,
        ]
        pts[3] = [
            pts[5][0] - 0.12 * palm * ux - 0.04 * palm * vx,
            pts[5][1] - 0.12 * palm * uy - 0.04 * palm * vy,
        ]
        pts[4] = [
            pts[3][0] + u_off * palm * ux + v_off * palm * vx,
            pts[3][1] + u_off * palm * uy + v_off * palm * vy,
        ]

    def extend_thumb(wide_factor: float = 1.0):
        set_chain(thumb_chain, True)
        pts[2] = [
            pts[1][0] + 0.28 * wide_factor * palm * ux + 0.26 * palm * vx,
            pts[1][1] + 0.28 * wide_factor * palm * uy + 0.26 * palm * vy,
        ]
        pts[3] = [
            pts[2][0] + 0.34 * wide_factor * palm * ux + 0.22 * palm * vx,
            pts[2][1] + 0.34 * wide_factor * palm * uy + 0.22 * palm * vy,
        ]
        pts[4] = [
            pts[3][0] + 0.34 * wide_factor * palm * ux + 0.20 * palm * vx,
            pts[3][1] + 0.34 * wide_factor * palm * uy + 0.20 * palm * vy,
        ]

    def enforce_vertical_state(chain: tuple[int, int, int], extended: bool):
        pip_i, dip_i, tip_i = chain
        mcp_i = pip_i - 1
        proj_tip_pip = (pts[tip_i][0] - pts[pip_i][0]) * vx + (pts[tip_i][1] - pts[pip_i][1]) * vy
        if extended:
            if proj_tip_pip < 0.15 * palm:
                pts[pip_i] = [pts[mcp_i][0] + 0.32 * palm * vx, pts[mcp_i][1] + 0.32 * palm * vy]
                pts[dip_i] = [pts[pip_i][0] + 0.24 * palm * vx, pts[pip_i][1] + 0.24 * palm * vy]
                pts[tip_i] = [pts[pip_i][0] + 0.46 * palm * vx, pts[pip_i][1] + 0.46 * palm * vy]
        else:
            if proj_tip_pip > -0.06 * palm:
                pts[pip_i] = [pts[mcp_i][0] + 0.16 * palm * vx, pts[mcp_i][1] + 0.16 * palm * vy]
                pts[dip_i] = [pts[pip_i][0] - 0.14 * palm * vx, pts[pip_i][1] - 0.14 * palm * vy]
                pts[tip_i] = [pts[pip_i][0] - 0.28 * palm * vx, pts[pip_i][1] - 0.28 * palm * vy]

    if pose_id == 0:
        # POINT_POSE: [0, 1, 0, 0, 0] Index extended, thumb folded naturally away from LM12
        fold_thumb(natural_rest=True)
        set_chain(index_chain, True)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(index_chain, True)
        enforce_vertical_state(middle_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)
        # Ensure thumb tip stays cleanly separated from folded middle tip (fixes POINT vs PINCH_MIDDLE shift)
        d_4_12 = math.hypot(pts[4][0] - pts[12][0], pts[4][1] - pts[12][1])
        if d_4_12 < 0.35 * palm:
            pts[4] = [
                pts[3][0] - 0.15 * palm * ux - 0.05 * palm * vx,
                pts[3][1] - 0.15 * palm * uy - 0.05 * palm * vy,
            ]
            # If still close to LM12, push LM4 slightly along +u toward LM5
            if math.hypot(pts[4][0] - pts[12][0], pts[4][1] - pts[12][1]) < 0.35 * palm:
                pts[4] = [
                    pts[5][0] + 0.04 * palm * ux - 0.08 * palm * vx,
                    pts[5][1] + 0.04 * palm * uy - 0.08 * palm * vy,
                ]

    elif pose_id == 1:
        # PINCH_INDEX_POSE: Thumb + Index tips pinched, Middle/Ring/Pinky curled
        set_chain(index_chain, False)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(middle_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)
        pinch_x = pts[5][0] + 0.24 * palm * ux + 0.12 * palm * vx
        pinch_y = pts[5][1] + 0.24 * palm * uy + 0.12 * palm * vy
        pts[6] = [pts[5][0] + 0.08 * palm * ux + 0.34 * palm * vx, pts[5][1] + 0.08 * palm * uy + 0.34 * palm * vy]
        pts[7] = [pts[5][0] + 0.18 * palm * ux + 0.24 * palm * vx, pts[5][1] + 0.18 * palm * uy + 0.24 * palm * vy]
        pts[8] = [pinch_x - 3.0 * ux - 3.0 * vx, pinch_y - 3.0 * uy - 3.0 * vy]
        pts[2] = [pts[1][0] + 0.24 * palm * ux + 0.22 * palm * vx, pts[1][1] + 0.24 * palm * uy + 0.22 * palm * vy]
        pts[3] = [pinch_x + 0.16 * palm * ux - 0.14 * palm * vx, pinch_y + 0.16 * palm * uy - 0.14 * palm * vy]
        pts[4] = [pinch_x + 3.0 * ux + 3.0 * vx, pinch_y + 3.0 * uy + 3.0 * vy]

    elif pose_id == 2:
        # PINCH_MIDDLE_POSE: Thumb + Middle tips pinched cleanly (<= 0.14*palm), Index UP, Ring/Pinky curled
        set_chain(index_chain, True, spread_u=0.06 * palm)
        enforce_vertical_state(index_chain, True)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)
        pinch_x = pts[9][0] + 0.16 * palm * ux + 0.10 * palm * vx
        pinch_y = pts[9][1] + 0.16 * palm * uy + 0.10 * palm * vy
        pts[10] = [pts[9][0] + 0.04 * palm * ux + 0.34 * palm * vx, pts[9][1] + 0.04 * palm * uy + 0.34 * palm * vy]
        pts[11] = [pts[9][0] + 0.10 * palm * ux + 0.22 * palm * vx, pts[9][1] + 0.10 * palm * uy + 0.22 * palm * vy]
        pts[12] = [pinch_x - 2.5 * ux - 2.5 * vx, pinch_y - 2.5 * uy - 2.5 * vy]
        pts[2] = [pts[1][0] + 0.20 * palm * ux + 0.22 * palm * vx, pts[1][1] + 0.20 * palm * uy + 0.22 * palm * vy]
        pts[3] = [pinch_x + 0.16 * palm * ux - 0.14 * palm * vx, pinch_y + 0.16 * palm * uy - 0.14 * palm * vy]
        pts[4] = [pinch_x + 2.5 * ux + 2.5 * vx, pinch_y + 2.5 * uy + 2.5 * vy]

    elif pose_id == 3:
        fold_thumb()
        spread = 0.12 * palm if clean_mode else float(rng.uniform(0.0, 0.24)) * palm
        set_chain(index_chain, True, spread_u=+0.5 * spread)
        set_chain(middle_chain, True, spread_u=-0.5 * spread)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(index_chain, True)
        enforce_vertical_state(middle_chain, True)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)

    elif pose_id == 4:
        zoom_spread = 1.15 if clean_mode else float(rng.uniform(0.90, 1.35))
        extend_thumb(wide_factor=zoom_spread)
        set_chain(index_chain, True, spread_u=-0.04 * palm)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(index_chain, True)
        enforce_vertical_state(middle_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)

    elif pose_id == 5:
        fold_thumb()
        set_chain(index_chain, True, spread_u=+0.10 * palm)
        set_chain(middle_chain, True, spread_u=0.0)
        set_chain(ring_chain, True, spread_u=-0.10 * palm)
        set_chain(pinky_chain, False)
        enforce_vertical_state(index_chain, True)
        enforce_vertical_state(middle_chain, True)
        enforce_vertical_state(ring_chain, True)
        enforce_vertical_state(pinky_chain, False)

    elif pose_id == 6:
        fold_thumb()
        set_chain(index_chain, True, spread_u=+0.12 * palm)
        set_chain(middle_chain, True, spread_u=+0.04 * palm)
        set_chain(ring_chain, True, spread_u=-0.04 * palm)
        set_chain(pinky_chain, True, spread_u=-0.12 * palm)
        enforce_vertical_state(index_chain, True)
        enforce_vertical_state(middle_chain, True)
        enforce_vertical_state(ring_chain, True)
        enforce_vertical_state(pinky_chain, True)

    elif pose_id == 7:
        pts = [list(p) for p in open_pts]
        extend_thumb(wide_factor=1.0)
        enforce_vertical_state(index_chain, True)
        enforce_vertical_state(middle_chain, True)
        enforce_vertical_state(ring_chain, True)
        enforce_vertical_state(pinky_chain, True)

    elif pose_id == 8:
        extend_thumb(wide_factor=1.1)
        set_chain(index_chain, False)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, True, spread_u=-0.16 * palm)
        enforce_vertical_state(index_chain, False)
        enforce_vertical_state(middle_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, True)

    elif pose_id == 9:
        pts = [list(p) for p in fist_pts]
        fold_thumb()
        enforce_vertical_state(index_chain, False)
        enforce_vertical_state(middle_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)

    return [(float(px), float(py)) for px, py in pts]


def synthesize_pose_from_real_skeleton(
    open_pts: list[tuple[float, float]],
    fist_pts: list[tuple[float, float]],
    pose_id: int,
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """
    Combine real human skeletons into one of the 10 poses, then apply realistic wrist tilt (+-34 deg),
    camera jitter, and 6% transitional ambiguity noise.
    """
    pts = _apply_pose_geometry(open_pts, fist_pts, pose_id, rng, clean_mode=False)

    angle = float(np.clip(rng.normal(0.0, 0.22), -0.60, 0.60))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    wx, wy = pts[0]

    is_transitional = rng.random() < 0.06
    noise_std = 6.2 if is_transitional else 2.2

    out_pts: list[tuple[float, float]] = []
    for idx, (px, py) in enumerate(pts):
        dx, dy = px - wx, py - wy
        rx = wx + dx * cos_a - dy * sin_a + rng.normal(0.0, noise_std)
        ry = wy + dx * sin_a + dy * cos_a + rng.normal(0.0, noise_std)
        if is_transitional and idx in (4, 8, 12, 16, 20):
            pip_idx = 3 if idx == 4 else idx - 2
            rx = 0.58 * rx + 0.42 * pts[pip_idx][0] + rng.normal(0.0, 8.5)
            ry = 0.58 * ry + 0.42 * pts[pip_idx][1] + rng.normal(0.0, 8.5)
        out_pts.append((float(rx), float(ry)))

    return out_pts


def generate_clean_pose_landmarks(
    pose_id: int,
    cx: float = 320.0,
    cy: float = 300.0,
    scale: float = 145.0,
) -> list[tuple[float, float]]:
    """
    Generate a clean, deterministic, anatomically accurate 21-landmark hand skeleton
    for any pose_id (0..9). Used by demo_recorder.py and end-to-end verification tests.
    """
    if pose_id not in POSE_CLASSES:
        raise ValueError(f"Unknown pose_id={pose_id}")

    s = scale / 145.0
    wrist_y = cy + 85.0 * s

    # Build clean open and fist templates anchored on palm geometry
    open_pts: list[tuple[float, float]] = [(cx, wrist_y)] * 21
    fist_pts: list[tuple[float, float]] = [(cx, wrist_y)] * 21

    # Palm bases
    palm_base = {
        0: (cx, wrist_y),
        1: (cx - 26 * s, wrist_y - 22 * s),
        2: (cx - 40 * s, wrist_y - 48 * s),
        5: (cx - 28 * s, wrist_y - 82 * s),
        9: (cx - 6 * s, wrist_y - 88 * s),
        13: (cx + 15 * s, wrist_y - 83 * s),
        17: (cx + 35 * s, wrist_y - 72 * s),
    }
    for k, pt in palm_base.items():
        open_pts[k] = pt
        fist_pts[k] = pt

    open_pts[3] = (cx - 58 * s, wrist_y - 68 * s)
    open_pts[4] = (cx - 76 * s, wrist_y - 86 * s)
    fist_pts[3] = (cx - 28 * s, wrist_y - 76 * s)
    fist_pts[4] = (cx - 10 * s, wrist_y - 74 * s)

    finger_specs = [
        (5, -28 * s, 90 * s),   # Index
        (9, -6 * s, 98 * s),    # Middle
        (13, 15 * s, 90 * s),   # Ring
        (17, 35 * s, 72 * s),   # Pinky
    ]
    for mcp_idx, x_off, f_len in finger_specs:
        mx, my = palm_base[mcp_idx]
        open_pts[mcp_idx + 1] = (mx + x_off * 0.08, my - f_len * 0.40)
        open_pts[mcp_idx + 2] = (mx + x_off * 0.14, my - f_len * 0.72)
        open_pts[mcp_idx + 3] = (mx + x_off * 0.20, my - f_len * 1.00)

        fist_pts[mcp_idx + 1] = (mx, my - 28 * s)
        fist_pts[mcp_idx + 2] = (mx, my - 10 * s)
        fist_pts[mcp_idx + 3] = (mx, my + 8 * s)

    rng = np.random.default_rng(1000 + pose_id)
    return _apply_pose_geometry(open_pts, fist_pts, pose_id, rng, clean_mode=True)


def _split_into_disjoint_groups(arr: np.ndarray, n_groups: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Partition raw skeletons into n_groups strictly disjoint arrays so no skeleton leaks across groups."""
    if len(arr) == 0:
        return [arr for _ in range(n_groups)]
    perm = rng.permutation(len(arr))
    chunks = np.array_split(perm, n_groups)
    return [arr[c] if len(c) > 0 else arr[perm[:1]] for c in chunks]


def build_full_gesture_dataset(
    raw_csv_path: Path = RAW_GITHUB_CSV_PATH,
    output_csv_path: Path = DATASET_CSV_PATH,
    samples_per_class: int = 600,
    seed: int = 42,
    n_groups: int = N_GROUPS,
) -> pd.DataFrame:
    """
    Build the complete zero-leakage 10-class orthogonal dataset (6,000 samples x 66 features)
    grounded on the GitHub MediaPipe dataset with strictly disjoint skeleton_group_id pools.
    """
    download_github_keypoint_csv(raw_csv_path)
    raw_df = pd.read_csv(raw_csv_path, header=None)
    print(f"[Dataset] Loaded raw GitHub MediaPipe dataset: {len(raw_df):,} rows, {raw_df.shape[1]} columns")

    rng = np.random.default_rng(seed)
    open_pools = _split_into_disjoint_groups(raw_df[raw_df[0] == 0].iloc[:, 1:].to_numpy(dtype=np.float64), n_groups, rng)
    fist_pools = _split_into_disjoint_groups(raw_df[raw_df[0] == 1].iloc[:, 1:].to_numpy(dtype=np.float64), n_groups, rng)
    pointer_pools = _split_into_disjoint_groups(raw_df[raw_df[0] == 2].iloc[:, 1:].to_numpy(dtype=np.float64), n_groups, rng)
    ok_pools = _split_into_disjoint_groups(raw_df[raw_df[0] == 3].iloc[:, 1:].to_numpy(dtype=np.float64), n_groups, rng)

    feature_names = get_feature_names()
    all_records: list[dict] = []

    for pose_id, pose_name in POSE_CLASSES.items():
        for i in range(samples_per_class):
            group_id = i % n_groups
            local_idx = i // n_groups

            scale = float(rng.uniform(115.0, 195.0))
            bx = float(rng.uniform(140.0, 500.0))
            by = float(rng.uniform(170.0, 425.0))

            g_open = open_pools[group_id]
            g_fist = fist_pools[group_id]
            g_ptr = pointer_pools[group_id]
            g_ok = ok_pools[group_id]

            open_sample = g_open[local_idx % len(g_open)]
            fist_sample = g_fist[local_idx % len(g_fist)]
            open_pts = row_to_landmarks_px(open_sample, bx, by, scale)
            fist_pts = row_to_landmarks_px(fist_sample, bx, by, scale)

            if pose_id == 7 and local_idx < len(g_open):
                pts = row_to_landmarks_px(g_open[local_idx % len(g_open)], bx, by, scale)
                pts = synthesize_pose_from_real_skeleton(pts, fist_pts, pose_id, rng)
            elif pose_id == 9 and local_idx < len(g_fist):
                pts = row_to_landmarks_px(g_fist[local_idx % len(g_fist)], bx, by, scale)
                pts = synthesize_pose_from_real_skeleton(open_pts, pts, pose_id, rng)
            elif pose_id == 0 and local_idx < len(g_ptr):
                ptr_pts = row_to_landmarks_px(g_ptr[local_idx % len(g_ptr)], bx, by, scale)
                pts = synthesize_pose_from_real_skeleton(ptr_pts, fist_pts, pose_id, rng)
            elif pose_id in (1, 2) and len(g_ok) > 0 and (local_idx % 2 == 0):
                ok_pts = row_to_landmarks_px(g_ok[local_idx % len(g_ok)], bx, by, scale)
                pts = synthesize_pose_from_real_skeleton(open_pts, ok_pts, pose_id, rng)
            else:
                pts = synthesize_pose_from_real_skeleton(open_pts, fist_pts, pose_id, rng)

            # Randomly mirror 50% of samples horizontally for left/right & webcam parity
            if rng.random() < 0.5:
                pts = [(float(CAMERA_WIDTH) - px, py) for (px, py) in pts]

            feats = extract_features(pts)
            record = {fname: float(fval) for fname, fval in zip(feature_names, feats)}
            record["label"] = int(pose_id)
            record["pose_name"] = pose_name
            record["source"] = "github_kinivi_mediapipe"
            record["skeleton_group_id"] = int(group_id)
            all_records.append(record)

    full_df = pd.DataFrame(all_records)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output_csv_path, index=False)
    print(
        f"[Dataset] Built zero-leakage {len(POSE_CLASSES)}-class dataset at {output_csv_path}:\n"
        f"  Total samples: {len(full_df):,} ({samples_per_class} per class across {n_groups} disjoint skeleton groups)\n"
        f"  Features count: {len(feature_names)}"
    )
    return full_df


if __name__ == "__main__":
    build_full_gesture_dataset()
