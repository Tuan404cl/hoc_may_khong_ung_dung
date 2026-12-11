"""
Step 2a: Download & Build the 11-Class Anti-Overfit Hand Gesture Dataset
from Real Human MediaPipe Hand Landmarks (HaGRIDv2 `train` split ONLY — zero test leakage):
1. Primary (`--source hagrid`, default): HaGRIDv2 `annotations/train/*.json` (100% disjoint
   from HaGRIDv2 `test` and IPN Hand `test`) WITHOUT hard `fingers_up` selection-bias filtering,
   plus real `no_gesture` hands (Class 10: `NO_GESTURE_IDLE`) and mild landmark-drift jitter.
2. Fallback (`--source kinivi`): Lightweight GitHub `kinivi/hand-gesture-recognition-mediapipe`
   CSV -> 50 disjoint `skeleton_group_id` pools.
"""

import argparse
import json
import math
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import pandas as pd

from src.config import (
    CAMERA_WIDTH,
    DATA_DIR,
    RAW_GITHUB_CSV_PATH,
    DATASET_CSV_PATH,
    POSE_CLASSES,
)
from src.features import compute_palm_basis, euclidean_distance, extract_features, get_feature_names

GITHUB_KEYPOINT_CSV_URL = (
    "https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/"
    "main/model/keypoint_classifier/keypoint.csv"
)
HAGRID_ZIP_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
    "hagrid_v2/annotations_with_landmarks/annotations.zip"
)
HAGRID_ZIP_PATH = DATA_DIR / "hagrid_v2_annotations.zip"
CLEANING_REPORT_PATH = DATA_DIR / "dataset_cleaning_report.json"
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


def download_hagrid_annotations_zip(target_path: Path = HAGRID_ZIP_PATH) -> Path:
    """Download HaGRIDv2 annotations_with_landmarks/annotations.zip (~685.7 MB) if not cached."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 600_000_000:
        print(f"[HaGRIDv2] Using cached annotations archive at {target_path} ({target_path.stat().st_size:,} bytes)")
        return target_path

    print(f"[HaGRIDv2] Downloading real human landmark annotations (~685.7 MB) from:\n  {HAGRID_ZIP_URL}")
    req = urllib.request.Request(
        HAGRID_ZIP_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, open(target_path, "wb") as out_f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 10:
                    print(f"  -> {done/(1024*1024):.1f} / {total/(1024*1024):.1f} MB ({pct}%)", flush=True)
                    last_pct = pct
    print(f"[HaGRIDv2] Downloaded {target_path.stat().st_size:,} bytes to {target_path}")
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

    ux_r, uy_r = pts[5][0] - pts[17][0], pts[5][1] - pts[17][1]
    u_len = max(math.hypot(ux_r, uy_r), 1e-6)
    ux, uy = ux_r / u_len, uy_r / u_len

    vx_r, vy_r = pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]
    palm = max(math.hypot(vx_r, vy_r), 1e-6)
    vx, vy = vx_r / palm, vy_r / palm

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
            u_off = float(rng.uniform(-0.32, -0.08))
            v_off = float(rng.uniform(-0.02, 0.14))
        else:
            u_off, v_off = -0.22, 0.06
        pts[2] = [
            pts[1][0] + 0.14 * palm * ux + 0.22 * palm * vx,
            pts[1][1] + 0.14 * palm * uy + 0.22 * palm * vy,
        ]
        pts[3] = [
            pts[5][0] - 0.10 * palm * ux - 0.04 * palm * vx,
            pts[5][1] - 0.10 * palm * uy - 0.04 * palm * vy,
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
        fold_thumb(natural_rest=True)
        set_chain(index_chain, True)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(index_chain, True)
        enforce_vertical_state(middle_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)
        # Keep thumb folded beside Index PIP/MCP (u-proj < 0, higher along +v) while LM12 curls low (-v)
        d_4_12 = math.hypot(pts[4][0] - pts[12][0], pts[4][1] - pts[12][1])
        if d_4_12 < 0.34 * palm or clean_mode:
            pts[3] = [
                pts[5][0] + 0.06 * palm * ux + 0.05 * palm * vx,
                pts[5][1] + 0.06 * palm * uy + 0.05 * palm * vy,
            ]
            pts[4] = [
                pts[5][0] - 0.10 * palm * ux + 0.15 * palm * vx,
                pts[5][1] - 0.10 * palm * uy + 0.15 * palm * vy,
            ]
            pts[11] = [pts[9][0], pts[9][1] - 0.12 * palm * vy]
            pts[12] = [pts[9][0], pts[9][1] - 0.28 * palm * vy]

    elif pose_id == 1:
        set_chain(index_chain, False)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(middle_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)
        pinch_x = pts[5][0] + 0.22 * palm * ux + 0.30 * palm * vx
        pinch_y = pts[5][1] + 0.22 * palm * uy + 0.30 * palm * vy
        gap = 0.06 * palm
        pts[6] = [pts[5][0] + 0.10 * palm * ux + 0.38 * palm * vx, pts[5][1] + 0.10 * palm * uy + 0.38 * palm * vy]
        pts[8] = [pinch_x - 0.35 * gap * ux + 0.5 * gap * vx, pinch_y - 0.35 * gap * uy + 0.5 * gap * vy]
        pts[7] = [
            0.45 * pts[6][0] + 0.55 * pts[8][0] + 0.08 * palm * ux + 0.10 * palm * vx,
            0.45 * pts[6][1] + 0.55 * pts[8][1] + 0.08 * palm * uy + 0.10 * palm * vy,
        ]
        pts[2] = [pts[1][0] + 0.22 * palm * ux + 0.26 * palm * vx, pts[1][1] + 0.22 * palm * uy + 0.26 * palm * vy]
        pts[4] = [pinch_x + 0.35 * gap * ux - 0.5 * gap * vx, pinch_y + 0.35 * gap * uy - 0.5 * gap * vy]
        pts[3] = [
            0.48 * pts[2][0] + 0.52 * pts[4][0] - 0.06 * palm * vx,
            0.48 * pts[2][1] + 0.52 * pts[4][1] - 0.06 * palm * vy,
        ]

    elif pose_id == 2:
        set_chain(index_chain, True, spread_u=0.06 * palm)
        enforce_vertical_state(index_chain, True)
        set_chain(middle_chain, False)
        set_chain(ring_chain, False)
        set_chain(pinky_chain, False)
        enforce_vertical_state(ring_chain, False)
        enforce_vertical_state(pinky_chain, False)
        pinch_x = pts[9][0] + 0.32 * palm * ux + 0.28 * palm * vx
        pinch_y = pts[9][1] + 0.32 * palm * uy + 0.28 * palm * vy
        gap = 0.06 * palm
        pts[10] = [pts[9][0] + 0.10 * palm * ux + 0.38 * palm * vx, pts[9][1] + 0.10 * palm * uy + 0.38 * palm * vy]
        pts[12] = [pinch_x - 0.35 * gap * ux + 0.5 * gap * vx, pinch_y - 0.35 * gap * uy + 0.5 * gap * vy]
        pts[11] = [
            0.45 * pts[10][0] + 0.55 * pts[12][0] + 0.08 * palm * ux + 0.08 * palm * vx,
            0.45 * pts[10][1] + 0.55 * pts[12][1] + 0.08 * palm * uy + 0.08 * palm * vy,
        ]
        pts[2] = [pts[1][0] + 0.14 * palm * ux + 0.24 * palm * vx, pts[1][1] + 0.14 * palm * uy + 0.24 * palm * vy]
        pts[4] = [pinch_x + 0.35 * gap * ux - 0.5 * gap * vx, pinch_y + 0.35 * gap * uy - 0.5 * gap * vy]
        pts[3] = [
            0.48 * pts[2][0] + 0.52 * pts[4][0] - 0.02 * palm * ux - 0.08 * palm * vx,
            0.48 * pts[2][1] + 0.52 * pts[4][1] - 0.02 * palm * uy - 0.08 * palm * vy,
        ]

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

    elif pose_id == 10:
        # Relaxed neutral resting hand (half-relaxed fingers, non-command)
        pts = [list(p) for p in fist_pts]
        fold_thumb(natural_rest=True)
        for mcp_i in (5, 9, 13, 17):
            pts[mcp_i + 1] = [pts[mcp_i][0], pts[mcp_i][1] + 0.12 * palm * vy]
            pts[mcp_i + 2] = [pts[mcp_i + 1][0], pts[mcp_i + 1][1] - 0.08 * palm * vy]
            pts[mcp_i + 3] = [pts[mcp_i][0], pts[mcp_i][1] - 0.06 * palm * vy]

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

    open_pts: list[tuple[float, float]] = [(cx, wrist_y)] * 21
    fist_pts: list[tuple[float, float]] = [(cx, wrist_y)] * 21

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
        (5, -28 * s, 90 * s),
        (9, -6 * s, 98 * s),
        (13, 15 * s, 90 * s),
        (17, 35 * s, 72 * s),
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


def _synthesize_pinch_middle_from_real_one(
    real_one_pts: list[tuple[float, float]],
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """
    Anchor PINCH_MIDDLE_POSE (Class 2) onto a real HaGRIDv2 human `one` skeleton
    (preserving real subject palm geometry, wrist tilt, and extended index finger),
    forming an anatomical thumb-middle arch covering both flat front-view and 3/4 hover poses.
    """
    pts = [list(p) for p in real_one_pts]
    (ux, uy), (vx, vy), palm = compute_palm_basis(pts)

    pinch_u = float(rng.uniform(0.16, 0.58)) * palm
    pinch_v = float(rng.uniform(0.08, 0.44)) * palm
    pinch_x = pts[9][0] + pinch_u * ux + pinch_v * vx
    pinch_y = pts[9][1] + pinch_u * uy + pinch_v * vy
    gap = float(rng.uniform(0.02, 0.14)) * palm

    # Middle arch LM9 -> LM10 (PIP) -> LM11 (DIP) -> LM12 (TIP)
    pts[10] = [
        pts[9][0] + float(rng.uniform(0.04, 0.16)) * palm * ux + float(rng.uniform(0.32, 0.44)) * palm * vx,
        pts[9][1] + float(rng.uniform(0.04, 0.16)) * palm * uy + float(rng.uniform(0.32, 0.44)) * palm * vy,
    ]
    pts[12] = [pinch_x - 0.35 * gap * ux + 0.5 * gap * vx, pinch_y - 0.35 * gap * uy + 0.5 * gap * vy]
    pts[11] = [
        0.45 * pts[10][0] + 0.55 * pts[12][0] + float(rng.uniform(0.04, 0.12)) * palm * ux + float(rng.uniform(0.05, 0.12)) * palm * vx,
        0.45 * pts[10][1] + 0.55 * pts[12][1] + float(rng.uniform(0.04, 0.12)) * palm * uy + float(rng.uniform(0.05, 0.12)) * palm * vy,
    ]

    # Monotonic outward/upward thumb arch LM1 -> LM2 -> LM3 -> LM4
    pts[2] = [
        pts[1][0] + float(rng.uniform(0.06, 0.20)) * palm * ux + float(rng.uniform(0.18, 0.30)) * palm * vx,
        pts[1][1] + float(rng.uniform(0.06, 0.20)) * palm * uy + float(rng.uniform(0.18, 0.30)) * palm * vy,
    ]
    pts[4] = [pinch_x + 0.35 * gap * ux - 0.5 * gap * vx, pinch_y + 0.35 * gap * uy - 0.5 * gap * vy]
    pts[3] = [
        0.48 * pts[2][0] + 0.52 * pts[4][0] + float(rng.uniform(-0.06, 0.02)) * palm * ux - float(rng.uniform(0.05, 0.12)) * palm * vx,
        0.48 * pts[2][1] + 0.52 * pts[4][1] + float(rng.uniform(-0.06, 0.02)) * palm * uy - float(rng.uniform(0.05, 0.12)) * palm * vy,
    ]

    noise_std = 1.4
    return [
        (float(px + rng.normal(0.0, noise_std)), float(py + rng.normal(0.0, noise_std)))
        for px, py in pts
    ]


def _synthesize_pinch_index_front_from_real_one(
    real_one_pts: list[tuple[float, float]],
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """
    Anchor front-facing PINCH_INDEX_POSE (Class 1) onto a real HaGRIDv2 human `one` skeleton
    (preserving real palm geometry and curled middle/ring/pinky fingers 10..20),
    forming an anatomical Thumb+Index pinch arch covering both flat front-facing and
    3/4-yaw ergonomic webcam clicks/drags with varied index flexion.
    """
    pts = [list(p) for p in real_one_pts]
    (ux, uy), (vx, vy), palm = compute_palm_basis(pts)

    # Apply realistic 3/4 yaw perspective foreshortening along lateral palm axis on 50% of samples
    if rng.random() < 0.50:
        yaw_u_scale = float(rng.uniform(0.65, 0.90))
        wx, wy = pts[0]
        for k in range(1, 21):
            dx, dy = pts[k][0] - wx, pts[k][1] - wy
            pu = dx * ux + dy * uy
            pv = dx * vx + dy * vy
            pts[k] = [wx + pu * yaw_u_scale * ux + pv * vx, wy + pu * yaw_u_scale * uy + pv * vy]
        (ux, uy), (vx, vy), palm = compute_palm_basis(pts)

    pinch_u = float(rng.uniform(0.12, 0.48)) * palm
    pinch_v = float(rng.uniform(0.10, 0.44)) * palm
    pinch_x = pts[5][0] + pinch_u * ux + pinch_v * vx
    pinch_y = pts[5][1] + pinch_u * uy + pinch_v * vy
    gap = float(rng.uniform(0.02, 0.10)) * palm

    # Index arch LM5 -> LM6 (PIP) -> LM7 (DIP) -> LM8 (TIP)
    pip_u = float(rng.uniform(0.06, 0.24)) * palm
    pip_v = float(rng.uniform(0.28, 0.46)) * palm
    pts[6] = [pts[5][0] + pip_u * ux + pip_v * vx, pts[5][1] + pip_u * uy + pip_v * vy]
    pts[8] = [pinch_x - 0.35 * gap * ux + 0.5 * gap * vx, pinch_y - 0.35 * gap * uy + 0.5 * gap * vy]
    pts[7] = [
        0.45 * pts[6][0] + 0.55 * pts[8][0] + float(rng.uniform(0.05, 0.16)) * palm * ux + float(rng.uniform(0.04, 0.14)) * palm * vx,
        0.45 * pts[6][1] + 0.55 * pts[8][1] + float(rng.uniform(0.05, 0.16)) * palm * uy + float(rng.uniform(0.04, 0.14)) * palm * vy,
    ]

    # Monotonic outward/upward thumb arch LM1 -> LM2 -> LM3 -> LM4
    pts[2] = [
        pts[1][0] + float(rng.uniform(0.14, 0.30)) * palm * ux + float(rng.uniform(0.18, 0.32)) * palm * vx,
        pts[1][1] + float(rng.uniform(0.14, 0.30)) * palm * uy + float(rng.uniform(0.18, 0.32)) * palm * vy,
    ]
    pts[4] = [pinch_x + 0.35 * gap * ux - 0.5 * gap * vx, pinch_y + 0.35 * gap * uy - 0.5 * gap * vy]
    pts[3] = [
        0.48 * pts[2][0] + 0.52 * pts[4][0] + float(rng.uniform(-0.04, 0.06)) * palm * ux - float(rng.uniform(0.04, 0.10)) * palm * vx,
        0.48 * pts[2][1] + 0.52 * pts[4][1] + float(rng.uniform(-0.04, 0.06)) * palm * uy - float(rng.uniform(0.04, 0.10)) * palm * vy,
    ]

    noise_std = 1.4
    return [
        (float(px + rng.normal(0.0, noise_std)), float(py + rng.normal(0.0, noise_std)))
        for px, py in pts
    ]


def _synthesize_pinch_index_front_from_real_skeleton(
    open_pts: list[tuple[float, float]],
    fist_pts: list[tuple[float, float]],
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """
    Generate realistic front-facing Thumb+Index pinch (Class 1: PINCH_INDEX_POSE) anchored on
    real front-facing human skeletons (`raw_keypoint_github.csv`), covering varied pinch-arch
    heights, thumb-index tightness (0.04..0.22 * palm), middle/ring/pinky curl depth,
    and wrist tilt (+-28 deg) so front-facing webcam left-clicks never collide with FIST_IDLE.
    """
    pts = [list(p) for p in fist_pts]
    for k in (0, 1, 2, 5, 9, 13, 17):
        pts[k] = [
            0.6 * open_pts[k][0] + 0.4 * fist_pts[k][0],
            0.6 * open_pts[k][1] + 0.4 * fist_pts[k][1],
        ]

    vx_r, vy_r = pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]
    palm = max(math.hypot(vx_r, vy_r), 1e-6)
    vx, vy = vx_r / palm, vy_r / palm

    ux_r, uy_r = pts[5][0] - pts[17][0], pts[5][1] - pts[17][1]
    dot_uv = ux_r * vx + uy_r * vy
    ux_o, uy_o = ux_r - dot_uv * vx, uy_r - dot_uv * vy
    u_len = max(math.hypot(ux_o, uy_o), 1e-6)
    ux, uy = ux_o / u_len, uy_o / u_len

    # Tuck middle, ring, and pinky down with natural front-facing variance
    for mcp_i in (9, 13, 17):
        curl_v = float(rng.uniform(-0.26, -0.02))
        pts[mcp_i + 1] = [pts[mcp_i][0] + 0.16 * palm * vx, pts[mcp_i][1] + 0.16 * palm * vy]
        pts[mcp_i + 2] = [pts[mcp_i + 1][0] - 0.15 * palm * vx, pts[mcp_i + 1][1] - 0.15 * palm * vy]
        pts[mcp_i + 3] = [pts[mcp_i][0] + curl_v * palm * vx, pts[mcp_i][1] + curl_v * palm * vy]

    # Front-facing / 3/4-yaw arched Thumb + Index pinch (monotonic thumb & raised index arch)
    pinch_u = float(rng.uniform(0.12, 0.48)) * palm
    pinch_v = float(rng.uniform(0.10, 0.44)) * palm
    pinch_x = pts[5][0] + pinch_u * ux + pinch_v * vx
    pinch_y = pts[5][1] + pinch_u * uy + pinch_v * vy

    gap = float(rng.uniform(0.02, 0.10)) * palm
    pts[6] = [
        pts[5][0] + float(rng.uniform(0.06, 0.24)) * palm * ux + float(rng.uniform(0.28, 0.46)) * palm * vx,
        pts[5][1] + float(rng.uniform(0.06, 0.24)) * palm * uy + float(rng.uniform(0.28, 0.46)) * palm * vy,
    ]
    pts[8] = [pinch_x - 0.35 * gap * ux + 0.5 * gap * vx, pinch_y - 0.35 * gap * uy + 0.5 * gap * vy]
    pts[7] = [
        0.45 * pts[6][0] + 0.55 * pts[8][0] + float(rng.uniform(0.05, 0.16)) * palm * ux + float(rng.uniform(0.04, 0.14)) * palm * vx,
        0.45 * pts[6][1] + 0.55 * pts[8][1] + float(rng.uniform(0.05, 0.16)) * palm * uy + float(rng.uniform(0.04, 0.14)) * palm * vy,
    ]

    pts[2] = [
        pts[1][0] + float(rng.uniform(0.14, 0.30)) * palm * ux + float(rng.uniform(0.18, 0.32)) * palm * vx,
        pts[1][1] + float(rng.uniform(0.14, 0.30)) * palm * uy + float(rng.uniform(0.18, 0.32)) * palm * vy,
    ]
    pts[4] = [pinch_x + 0.35 * gap * ux - 0.5 * gap * vx, pinch_y + 0.35 * gap * uy - 0.5 * gap * vy]
    pts[3] = [
        0.48 * pts[2][0] + 0.52 * pts[4][0] + float(rng.uniform(-0.04, 0.06)) * palm * ux - float(rng.uniform(0.04, 0.10)) * palm * vx,
        0.48 * pts[2][1] + 0.52 * pts[4][1] + float(rng.uniform(-0.04, 0.06)) * palm * uy - float(rng.uniform(0.04, 0.10)) * palm * vy,
    ]

    # Apply realistic wrist tilt (+-22 deg) & mild camera noise
    angle = float(np.clip(rng.normal(0.0, 0.15), -0.40, 0.40))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    wx, wy = pts[0]
    out_pts: list[tuple[float, float]] = []
    for px, py in pts:
        dx, dy = px - wx, py - wy
        rx = wx + dx * cos_a - dy * sin_a + float(rng.normal(0.0, 1.2))
        ry = wy + dx * sin_a + dy * cos_a + float(rng.normal(0.0, 1.2))
        out_pts.append((rx, ry))
    return out_pts


def _build_front_pinch_records(
    n_samples: int,
    start_group_id: int,
    n_groups: int = 60,
    seed: int = 42,
) -> list[dict]:
    """Build `n_samples` front-facing PINCH_INDEX_POSE records in disjoint skeleton groups."""
    download_github_keypoint_csv(RAW_GITHUB_CSV_PATH)
    raw_df = pd.read_csv(RAW_GITHUB_CSV_PATH, header=None)
    rng = np.random.default_rng(seed)

    open_pools = _split_into_disjoint_groups(raw_df[raw_df[0] == 0].iloc[:, 1:].to_numpy(dtype=np.float64), n_groups, rng)
    fist_pools = _split_into_disjoint_groups(raw_df[raw_df[0] == 1].iloc[:, 1:].to_numpy(dtype=np.float64), n_groups, rng)
    ok_pools = _split_into_disjoint_groups(raw_df[raw_df[0] == 3].iloc[:, 1:].to_numpy(dtype=np.float64), n_groups, rng)

    feature_names = get_feature_names()
    records: list[dict] = []
    for i in range(n_samples):
        g_local = i % n_groups
        local_idx = i // n_groups
        scale = float(rng.uniform(115.0, 195.0))
        bx = float(rng.uniform(150.0, 490.0))
        by = float(rng.uniform(180.0, 420.0))

        g_open = open_pools[g_local]
        g_fist = fist_pools[g_local]
        g_ok = ok_pools[g_local]
        open_pts = row_to_landmarks_px(g_open[local_idx % len(g_open)], bx, by, scale)
        fist_src = g_ok[local_idx % len(g_ok)] if (len(g_ok) > 0 and local_idx % 2 == 0) else g_fist[local_idx % len(g_fist)]
        fist_pts = row_to_landmarks_px(fist_src, bx, by, scale)

        pts_use = _synthesize_pinch_index_front_from_real_skeleton(open_pts, fist_pts, rng)
        if rng.random() < 0.5:
            pts_use = [(float(CAMERA_WIDTH) - px, py) for (px, py) in pts_use]

        feats = extract_features(pts_use)
        rec = {fname: float(fval) for fname, fval in zip(feature_names, feats)}
        rec["label"] = 1
        rec["pose_name"] = POSE_CLASSES[1]
        rec["source"] = "kinivi_front_pinch_anchored"
        rec["skeleton_group_id"] = int(start_group_id + g_local)
        records.append(rec)
    return records


def enrich_hagrid_pinch_index_front_view(
    csv_path: Path = DATASET_CSV_PATH,
    report_path: Path = CLEANING_REPORT_PATH,
    n_front: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Replace `n_front` side-view HaGRIDv2 `grip` rows in Class 1 (PINCH_INDEX_POSE) with
    `n_front` front-facing PINCH_INDEX_POSE samples anchored on real front-facing human skeletons
    so both side-view and front-facing webcam left-clicks classify accurately.
    """
    df = pd.read_csv(csv_path)
    c1_indices = df.index[df["label"] == 1].to_numpy()
    keep_c1 = len(c1_indices) - n_front
    if keep_c1 < 0:
        raise ValueError(f"n_front={n_front} exceeds Class 1 count={len(c1_indices)}")

    rng = np.random.default_rng(seed)
    drop_indices = rng.choice(c1_indices, size=n_front, replace=False)
    df_kept = df.drop(index=drop_indices).reset_index(drop=True)

    max_gid = int(df_kept["skeleton_group_id"].max()) if "skeleton_group_id" in df_kept.columns else 0
    front_records = _build_front_pinch_records(
        n_samples=n_front,
        start_group_id=max_gid + 1,
        n_groups=60,
        seed=seed,
    )
    df_final = pd.concat([df_kept, pd.DataFrame(front_records)], ignore_index=True)
    df_final = df_final.sort_values("label", kind="mergesort").reset_index(drop=True)
    df_final.to_csv(csv_path, index=False)

    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        rep["unique_real_users_total"] = int(df_final["skeleton_group_id"].nunique())
        if "PINCH_INDEX_POSE" in rep.get("per_class", {}):
            rep["per_class"]["PINCH_INDEX_POSE"]["hagrid_sources"] = ["grip (side/angled)", "kinivi_front_pinch_anchored"]
            rep["per_class"]["PINCH_INDEX_POSE"]["kept_samples"] = int((df_final["label"] == 1).sum())
            rep["per_class"]["PINCH_INDEX_POSE"]["front_facing_pinch_samples"] = int(n_front)
            rep["per_class"]["PINCH_INDEX_POSE"]["hagrid_grip_samples"] = int(keep_c1)
            rep["per_class"]["PINCH_INDEX_POSE"]["data_origin"] = "85pct_hagrid_grip_15pct_front_pinch_anchored"
        report_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Dataset] Enriched Class 1 (PINCH_INDEX_POSE) with {n_front} front-facing + {keep_c1} HaGRIDv2 grip samples "
        f"(Total rows: {len(df_final):,}, Unique groups: {df_final['skeleton_group_id'].nunique():,})"
    )
    return df_final


def _ensure_hagrid_train_annotations(needed_files: list[str], zip_path: Path) -> dict[str, Path]:
    """
    Cache ONLY `annotations/train/<cls>.json` locally (never touches `val` or `test` splits).
    Extracts from `zip_path` if cached locally; otherwise fetches via HTTP Range from SberCloud OBS.
    """
    train_annot_dir = DATA_DIR / "benchmarks" / "hagrid_v2_train_annotations"
    train_annot_dir.mkdir(parents=True, exist_ok=True)
    out_paths: dict[str, Path] = {}
    missing: list[str] = []
    for cls in needed_files:
        p = train_annot_dir / f"{cls}.json"
        if p.exists() and p.stat().st_size > 100:
            out_paths[cls] = p
        else:
            missing.append(cls)
    if not missing:
        return out_paths

    if zip_path.exists() and zip_path.stat().st_size > 600_000_000:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for cls in missing:
                data = zf.read(f"annotations/train/{cls}.json")
                p = train_annot_dir / f"{cls}.json"
                p.write_bytes(data)
                out_paths[cls] = p
        return out_paths

    from src.benchmark_datasets import (
        HAGRID_TEST_ROOT,
        _make_retrying_session,
        fetch_remote_zip_entry,
        load_remote_zip_central_directory,
    )

    sess = _make_retrying_session(pool_size=8)
    try:
        cd_cache = HAGRID_TEST_ROOT / "_annot_cd_cache.bin"
        cd_entries = load_remote_zip_central_directory(HAGRID_ZIP_URL, cache_path=cd_cache, session=sess)
        for cls in missing:
            entry_name = f"annotations/train/{cls}.json"
            if entry_name not in cd_entries:
                raise KeyError(f"Missing {entry_name} in remote HaGRIDv2 annotations archive")
            data = fetch_remote_zip_entry(sess, HAGRID_ZIP_URL, cd_entries[entry_name])
            p = train_annot_dir / f"{cls}.json"
            p.write_bytes(data)
            out_paths[cls] = p
            print(f"[HaGRIDv2 Train] Cached {entry_name} ({len(data) / (1024 * 1024):.2f} MB)")
    finally:
        sess.close()
    return out_paths


def build_hagrid_gesture_dataset(
    zip_path: Path = HAGRID_ZIP_PATH,
    output_csv_path: Path = DATASET_CSV_PATH,
    report_path: Path = CLEANING_REPORT_PATH,
    samples_per_class: int = 1500,
    seed: int = 42,
    cleanup_zip: bool = True,
) -> pd.DataFrame:
    """
    Build the 11-class anti-overfit real-human dataset (16,500 samples x 66 features) strictly from
    HaGRIDv2 `annotations/train/*.json` WITHOUT hard `fingers_up` pre-filtering, preserving natural
    wrist tilts, partially curled fingers, and real `no_gesture` resting hands (Class 10).
    """
    rng = np.random.default_rng(seed)

    # HaGRIDv2 train source mapping (10/11 classes 100% real; Class 2 anchored on real `one` hands)
    class_sources: dict[int, list[str]] = {
        0: ["one"],
        1: ["grip"],
        2: ["one"],  # Anchored on real `one` user skeletons
        3: ["two_up", "peace"],
        4: ["thumb_index"],
        5: ["three"],
        6: ["four"],
        7: ["palm", "stop"],
        8: ["call"],
        9: ["fist"],
        10: ["no_gesture"],
    }

    def _passes_basic_sanity(pts: list[tuple[float, float]]) -> bool:
        if len(pts) != 21:
            return False
        for px, py in pts:
            if not (math.isfinite(px) and math.isfinite(py)):
                return False
        palm_ref = euclidean_distance(pts[0], pts[9])
        return 10.0 <= palm_ref <= 500.0

    user_id_to_group: dict[str, int] = {}

    def _get_group_id(uid: str) -> int:
        if uid not in user_id_to_group:
            user_id_to_group[uid] = len(user_id_to_group)
        return user_id_to_group[uid]

    needed_files = sorted({f for flist in class_sources.values() for f in flist})
    train_json_paths = _ensure_hagrid_train_annotations(needed_files, zip_path)

    candidates_by_file: dict[str, list[tuple[str, list[tuple[float, float]]]]] = {}
    secondary_no_gesture: list[tuple[str, list[tuple[float, float]]]] = []
    cleaning_stats: dict[str, dict] = {}

    print("[HaGRIDv2 Train] Loading unfiltered real landmarks from `annotations/train/*.json` ...")
    for hagrid_cls in needed_files:
        scanned = 0
        invalid_lm = 0
        valid_samples: list[tuple[str, list[tuple[float, float]]]] = []
        raw_json = json.loads(train_json_paths[hagrid_cls].read_text(encoding="utf-8"))
        for img_id, rec in raw_json.items():
            uid = str(rec.get("user_id", img_id))
            labels = rec.get("labels", [])
            lms_list = rec.get("hand_landmarks", [])
            for lbl, lms in zip(labels, lms_list):
                if lbl == "no_gesture" and hagrid_cls != "no_gesture":
                    if lms and len(lms) == 21:
                        pts_ng = [(float(p[0]) * 512.0, float(p[1]) * 640.0) for p in lms]
                        if _passes_basic_sanity(pts_ng):
                            secondary_no_gesture.append((uid, pts_ng))
                    continue
                if lbl != hagrid_cls:
                    continue
                scanned += 1
                if not lms or len(lms) != 21:
                    invalid_lm += 1
                    continue
                # Scale portrait-normalized HaGRIDv2 coords to isotropic 512x640 pixel space
                pts = [(float(p[0]) * 512.0, float(p[1]) * 640.0) for p in lms]
                if _passes_basic_sanity(pts):
                    valid_samples.append((uid, pts))
                else:
                    invalid_lm += 1
        candidates_by_file[hagrid_cls] = valid_samples
        cleaning_stats[hagrid_cls] = {"scanned": scanned, "invalid_lm": invalid_lm, "valid_21": len(valid_samples)}

    # Merge secondary `no_gesture` hands from gesture frames into the `no_gesture` pool (unfiltered)
    candidates_by_file["no_gesture"].extend(secondary_no_gesture)
    cleaning_stats["no_gesture"]["secondary_harvested"] = len(secondary_no_gesture)
    cleaning_stats["no_gesture"]["total_pool"] = len(candidates_by_file["no_gesture"])

    def _select_user_capped(
        pool: list[tuple[str, list[tuple[float, float]]]],
        ordered_indices: np.ndarray,
        target_count: int,
    ) -> list[tuple[str, list[tuple[float, float]]]]:
        selected_items: list[tuple[str, list[tuple[float, float]]]] = []
        user_counts: dict[str, int] = {}
        for cap_per_user in (1, 2, 4, 10):
            for idx in ordered_indices:
                if len(selected_items) >= target_count:
                    break
                uid, pts = pool[int(idx)]
                cnt = user_counts.get(uid, 0)
                if cnt < cap_per_user:
                    user_counts[uid] = cnt + 1
                    selected_items.append((uid, pts))
            if len(selected_items) >= target_count:
                break
        if len(selected_items) < target_count:
            raise RuntimeError(f"Only found {len(selected_items)} valid samples, expected {target_count}")
        return selected_items

    one_pool = candidates_by_file["one"]
    one_perm = rng.permutation(len(one_pool))
    one_split_1 = len(one_perm) // 3
    one_split_2 = (2 * len(one_perm)) // 3

    feature_names = get_feature_names()
    all_records: list[dict] = []
    per_class_report: dict[str, dict] = {}

    for pose_id, pose_name in POSE_CLASSES.items():
        pool: list[tuple[str, list[tuple[float, float]]]] = []
        for hagrid_cls in class_sources[pose_id]:
            pool.extend(candidates_by_file[hagrid_cls])

        class_users = set()
        if pose_id == 1:
            n_front_pinch = max(1, int(round(samples_per_class * 0.40)))
            n_grip = samples_per_class - n_front_pinch
            grip_perm = rng.permutation(len(pool))
            selected_grip = _select_user_capped(pool, grip_perm, n_grip)
            selected_front = _select_user_capped(one_pool, one_perm[one_split_1:one_split_2], n_front_pinch)

            tagged_items: list[tuple[str, list[tuple[float, float]], str]] = [
                (uid, pts, "hagrid_v2_train_unfiltered") for uid, pts in selected_grip
            ] + [
                (uid, pts, "hagrid_v2_anchored_one_front_pinch") for uid, pts in selected_front
            ]

            for uid, pts, item_tag in tagged_items:
                class_users.add(uid)
                gid = _get_group_id(uid)
                if item_tag == "hagrid_v2_anchored_one_front_pinch":
                    pts_use = _synthesize_pinch_index_front_from_real_one(pts, rng)
                else:
                    pts_use = pts

                if rng.random() < 0.30:
                    pts_use = [
                        (float(px + rng.normal(0.0, 1.6)), float(py + rng.normal(0.0, 1.6)))
                        for (px, py) in pts_use
                    ]

                if rng.random() < 0.5:
                    pts_use = [(float(CAMERA_WIDTH) - px, py) for (px, py) in pts_use]

                feats = extract_features(pts_use)
                record = {fname: float(fval) for fname, fval in zip(feature_names, feats)}
                record["label"] = int(pose_id)
                record["pose_name"] = pose_name
                record["source"] = item_tag
                record["skeleton_group_id"] = int(gid)
                all_records.append(record)

            per_class_report[pose_name] = {
                "pose_id": int(pose_id),
                "hagrid_sources": ["grip (side/angled)", "one (front/3-4-pinch anchored)"],
                "unfiltered_pool_size": len(pool),
                "dropped_anatomical_conflict": 0,
                "kept_samples": len(tagged_items),
                "hagrid_grip_samples": int(n_grip),
                "front_facing_pinch_samples": int(n_front_pinch),
                "unique_real_users": len(class_users),
                "data_origin": "60pct_hagrid_grip_40pct_hagrid_one_front_pinch_anchored",
            }
            print(
                f"  [Class {pose_id:2d}: {pose_name:<22s}] Kept {n_grip:,} grip + {n_front_pinch:,} front-pinch "
                f"({len(class_users):,} unique real users)"
            )
            continue

        if pose_id == 0:
            ordered_indices = one_perm[:one_split_1]
        elif pose_id == 2:
            ordered_indices = one_perm[one_split_2:]
        else:
            ordered_indices = rng.permutation(len(pool))

        selected = _select_user_capped(pool, ordered_indices, samples_per_class)

        for uid, pts in selected:
            class_users.add(uid)
            gid = _get_group_id(uid)
            if pose_id == 2:
                pts_use = _synthesize_pinch_middle_from_real_one(pts, rng)
                src_tag = "hagrid_v2_anchored_one"
            else:
                pts_use = pts
                src_tag = "hagrid_v2_train_unfiltered"

            # Mild MediaPipe landmark-drift / motion-blur jitter (sigma=1.6px) on 30% of samples
            if rng.random() < 0.30:
                pts_use = [
                    (float(px + rng.normal(0.0, 1.6)), float(py + rng.normal(0.0, 1.6)))
                    for (px, py) in pts_use
                ]

            # 50% horizontal mirror for left/right & mirrored webcam parity
            if rng.random() < 0.5:
                pts_use = [(float(CAMERA_WIDTH) - px, py) for (px, py) in pts_use]

            feats = extract_features(pts_use)
            record = {fname: float(fval) for fname, fval in zip(feature_names, feats)}
            record["label"] = int(pose_id)
            record["pose_name"] = pose_name
            record["source"] = src_tag
            record["skeleton_group_id"] = int(gid)
            all_records.append(record)

        per_class_report[pose_name] = {
            "pose_id": int(pose_id),
            "hagrid_sources": class_sources[pose_id],
            "unfiltered_pool_size": len(pool),
            "dropped_anatomical_conflict": 0,
            "kept_samples": len(selected),
            "unique_real_users": len(class_users),
            "data_origin": "real_hagrid_anchored" if pose_id == 2 else "100pct_real_hagrid_v2_train_unfiltered",
        }
        print(
            f"  [Class {pose_id:2d}: {pose_name:<22s}] Kept {len(selected):,} / {len(pool):,} unfiltered "
            f"({len(class_users):,} unique real users)"
        )

    full_df = pd.DataFrame(all_records)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output_csv_path, index=False)

    report_data = {
        "dataset_version": "v2_anti_overfit_11class",
        "dataset_source": "HaGRIDv2 train split ONLY (unfiltered + no_gesture + 30pct drift jitter)",
        "total_samples": int(len(full_df)),
        "samples_per_class": int(samples_per_class),
        "feature_count": int(len(feature_names)),
        "unique_real_users_total": int(len(user_id_to_group)),
        "raw_files_scanned": cleaning_stats,
        "per_class": per_class_report,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")

    if cleanup_zip and zip_path.exists():
        zip_path.unlink()
        print(f"[HaGRIDv2] Cleaned up temporary archive {zip_path.name} to keep workspace lightweight.")

    print(
        f"[Dataset] Built 11-class anti-overfit dataset at {output_csv_path}:\n"
        f"  Total samples: {len(full_df):,} | Unique groups: {full_df['skeleton_group_id'].nunique():,} | Features: {len(feature_names)}"
    )
    return full_df


def _split_into_disjoint_groups(arr: np.ndarray, n_groups: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Partition raw skeletons into n_groups strictly disjoint arrays so no skeleton leaks across groups."""
    if len(arr) == 0:
        return [arr for _ in range(n_groups)]
    perm = rng.permutation(len(arr))
    chunks = np.array_split(perm, n_groups)
    return [arr[c] if len(c) > 0 else arr[perm[:1]] for c in chunks]


def build_kinivi_dataset(
    raw_csv_path: Path = RAW_GITHUB_CSV_PATH,
    output_csv_path: Path = DATASET_CSV_PATH,
    samples_per_class: int = 600,
    seed: int = 42,
    n_groups: int = N_GROUPS,
) -> pd.DataFrame:
    """Legacy/lightweight GitHub `kinivi` fallback builder (3.6 MB)."""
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

            open_pts = row_to_landmarks_px(g_open[local_idx % len(g_open)], bx, by, scale)
            fist_pts = row_to_landmarks_px(g_fist[local_idx % len(g_fist)], bx, by, scale)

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
    print(f"[Dataset] Built kinivi fallback dataset at {output_csv_path} ({len(full_df):,} rows)")
    return full_df


def build_full_gesture_dataset(
    source: str = "hagrid",
    samples_per_class: int = 1500,
    seed: int = 42,
    cleanup_zip: bool = True,
) -> pd.DataFrame:
    if source == "hagrid":
        return build_hagrid_gesture_dataset(
            samples_per_class=samples_per_class,
            seed=seed,
            cleanup_zip=cleanup_zip,
        )
    if source == "kinivi":
        return build_kinivi_dataset(samples_per_class=samples_per_class, seed=seed)
    raise ValueError(f"Unknown dataset source '{source}'. Choose 'hagrid' or 'kinivi'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and build the 11-class anti-overfit hand gesture dataset.")
    parser.add_argument("--source", choices=["hagrid", "kinivi"], default="hagrid", help="Dataset source (default: hagrid)")
    parser.add_argument("--samples-per-class", type=int, default=1500, help="Samples per class (default: 1500)")
    parser.add_argument("--keep-zip", action="store_true", help="Keep downloaded HaGRIDv2 zip archive after extraction")
    args = parser.parse_args()
    build_full_gesture_dataset(
        source=args.source,
        samples_per_class=args.samples_per_class,
        cleanup_zip=not args.keep_zip,
    )
