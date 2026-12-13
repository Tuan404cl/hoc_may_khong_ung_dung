"""
Zero-Shot Real-World Benchmark Suite (No Retraining):
Evaluates the existing MediaPipe HandLandmarker + 66-D feature pipeline +
5 pre-trained ML models (`knn`, `dt`, `nb`, `lr`, `svm`) + `VirtualMouseController` on:
1. HaGRIDv2 512px Official Raw RGB Test Split (9 native classes + `no_gesture`, RunningMode.IMAGE).
2. IPN Hand Official Test Split (52 continuous 640x480@30fps MP4 videos, RunningMode.VIDEO).

Outputs all tables, charts, error gallery, 3 MP4 overlay demos, and Markdown report to:
`results/real_world_benchmark/`
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from typing import Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

from src.benchmark_datasets import (
    HAGRID_TEST_ROOT,
    IPN_CLASS_DESCRIPTIONS,
    IPN_CLASS_ORDER,
    IPN_ROOT,
    IPN_SEMANTIC_POSE_MAP,
    build_frame_label_array,
    download_hagrid_v2_512_test,
    download_ipn_hand_test,
    load_hagrid_v2_test_manifest,
    load_ipn_hand_test_annotations,
)
from src.config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL_KEY,
    IDLE_POSE_IDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_ML_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    POSE_CLASSES,
    RESULTS_DIR,
)
from src.controller import VirtualMouseController
from src.features import euclidean_distance, extract_features, fingers_up
from src.hand_tracker import MediaPipeHandTracker, ensure_hand_landmarker_model
from src.models import get_model_module

BENCHMARK_RESULTS_DIR = RESULTS_DIR / "real_world_benchmark"
NATIVE_HAGRID_POSE_IDS: list[int] = [0, 1, 3, 4, 5, 6, 7, 8, 9]
MODEL_KEYS: list[str] = list(AVAILABLE_MODELS.keys())

NEUTRAL_CONTROLLER_ACTIONS = frozenset(
    {
        "NONE",
        "CLUTCH_IDLE",
        "NO_GESTURE_IDLE",
        "HAND_LOSS_GRACE",
        "VELOCITY_GATED",
        "PINCH_GUARDED",
        "PALM_GUARDED",
        "RECOIL_LOCKED",
        "PROFILE_IDLE",
    }
)
READY_CONTROLLER_ACTIONS = frozenset(
    {
        "SCROLL_READY",
        "ZOOM_READY",
        "THREE_FINGER_READY",
        "FOUR_FINGER_READY",
        "OPEN_PALM_READY",
        "BRIGHTNESS_READY",
    }
)
DISCRETE_OS_TRIGGER_ACTIONS = frozenset(
    {
        "LEFT_CLICK",
        "DOUBLE_CLICK",
        "RIGHT_CLICK",
        "DRAG_START",
        "DRAG_RELEASE",
        "SCROLL_VERTICAL",
        "SCROLL_HORIZONTAL",
        "ZOOM_IN",
        "ZOOM_OUT",
        "WIN_TASK_VIEW",
        "WIN_SHOW_DESKTOP",
        "WIN_SWITCH_WINDOW_NEXT",
        "WIN_SWITCH_WINDOW_PREV",
        "WIN_SEARCH",
        "WIN_VIRTUAL_DESKTOP_LEFT",
        "WIN_VIRTUAL_DESKTOP_RIGHT",
        "WIN_SNAP_MAXIMIZE",
        "WIN_SNAP_MINIMIZE",
        "WIN_ACTION_CENTER",
        "VOLUME_INCREASE",
        "VOLUME_DECREASE",
        "WIN_WIDGETS_PANEL",
        "BRIGHTNESS_INCREASE",
        "BRIGHTNESS_DECREASE",
    }
)

# Worker global for ProcessPoolExecutor MediaPipe IMAGE mode
_WORKER_LANDMARKER = None


def _init_image_landmarker_worker(model_path_str: str, min_det: float, min_track: float):
    global _WORKER_LANDMARKER
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    base_options = mp_python.BaseOptions(model_asset_path=model_path_str)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_det,
        min_hand_presence_confidence=min_track,
        min_tracking_confidence=min_track,
    )
    _WORKER_LANDMARKER = mp_vision.HandLandmarker.create_from_options(options)


def _process_image_chunk_worker(chunk: list[tuple[int, str]]) -> list[tuple[int, bool, list[list[float]], float, int, int]]:
    global _WORKER_LANDMARKER
    results = []
    zeros_21 = [[0.0, 0.0]] * 21
    for idx, img_path in chunk:
        img = cv2.imread(img_path)
        if img is None:
            results.append((idx, False, zeros_21, 0.0, 0, 0))
            continue
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        res = _WORKER_LANDMARKER.detect(mp_image)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        if res.hand_landmarks:
            hand_lms = res.hand_landmarks[0]
            pts = [[float(lm.x * w), float(lm.y * h)] for lm in hand_lms]
            results.append((idx, True, pts, float(infer_ms), int(w), int(h)))
        else:
            results.append((idx, False, zeros_21, float(infer_ms), int(w), int(h)))
    return results


def load_pretrained_models() -> dict[str, object]:
    """Load all 5 existing pre-trained models strictly read-only (zero-shot)."""
    loaded = {}
    for key in MODEL_KEYS:
        mod = get_model_module(key)
        if not (mod.model_path.exists() and mod.scaler_path.exists()):
            raise FileNotFoundError(
                f"Pre-trained model artifacts missing for '{key}': {mod.model_path}. "
                "Zero-shot benchmark refuses to retrain."
            )
        mod.load_trained()
        loaded[key] = mod
    return loaded


def passes_anatomical_clean_check(pose_id: int, pts: list[tuple[float, float]]) -> bool:
    """Diagnostic predicate matching src/download_dataset.py to separate clean-view vs hard/occluded frames."""
    palm_ref = euclidean_distance(pts[0], pts[9])
    if palm_ref < 8.0 or palm_ref > 500.0:
        return False
    fup = fingers_up(pts)
    d48 = euclidean_distance(pts[4], pts[8]) / palm_ref
    d412 = euclidean_distance(pts[4], pts[12]) / palm_ref

    if pose_id == 0:
        return fup == [0, 1, 0, 0, 0] and d412 >= 0.30
    if pose_id == 1:
        return fup[2:] == [1, 1, 1] and d48 <= 0.35
    if pose_id == 3:
        return fup == [0, 1, 1, 0, 0]
    if pose_id == 4:
        return fup == [1, 1, 0, 0, 0] and d48 >= 0.55
    if pose_id == 5:
        return fup == [0, 1, 1, 1, 0]
    if pose_id == 6:
        return fup == [0, 1, 1, 1, 1]
    if pose_id == 7:
        return fup == [1, 1, 1, 1, 1]
    if pose_id == 8:
        return fup == [1, 0, 0, 0, 1]
    if pose_id == 9:
        return fup == [0, 0, 0, 0, 0] and d48 >= 0.28
    return False


def _predict_batch_all_models(models: dict[str, object], X_feat: np.ndarray) -> dict[str, dict]:
    """Run vectorized prediction across all 5 pre-trained models on a 2D feature array [N, 66]."""
    out: dict[str, dict] = {}
    n = len(X_feat)
    for key, mod in models.items():
        if n == 0:
            out[key] = {"pred": np.zeros(0, dtype=int), "conf": np.zeros(0, dtype=np.float64), "ms_per_sample": 0.0}
            continue
        X_scaled = mod.scaler.transform(X_feat)
        t0 = time.perf_counter()
        pred = np.asarray(mod.model.predict(X_scaled), dtype=int)
        probs = mod._predict_probs_batch(X_scaled)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        conf = probs[np.arange(n), np.clip(pred, 0, probs.shape[1] - 1)]
        out[key] = {
            "pred": pred,
            "conf": np.asarray(conf, dtype=np.float64),
            "ms_per_sample": float(elapsed_ms / max(n, 1)),
        }
    return out


def _annotate_thumbnail(
    frame_bgr: np.ndarray,
    landmarks_px: Optional[list[tuple[float, float]]],
    title_top: str,
    title_bottom: str,
    target_size: tuple[int, int] = (320, 240),
) -> np.ndarray:
    canvas = frame_bgr.copy()
    if landmarks_px is not None:
        MediaPipeHandTracker.draw_skeleton(canvas, landmarks_px)
    resized = cv2.resize(canvas, target_size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (target_size[0], 30), (20, 20, 28), -1)
    cv2.putText(resized, title_top[:42], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 120), 1, cv2.LINE_AA)
    cv2.rectangle(resized, (0, target_size[1] - 28), (target_size[0], target_size[1]), (20, 20, 28), -1)
    cv2.putText(
        resized,
        title_bottom[:42],
        (6, target_size[1] - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 130, 130),
        1,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


# =============================================================================
# Part A: HaGRIDv2 512px Raw RGB Test Evaluation (RunningMode.IMAGE)
# =============================================================================


def _manifest_signature(manifest: list[dict]) -> str:
    h = hashlib.sha256()
    h.update(str(len(manifest)).encode("utf-8"))
    for item in manifest:
        h.update(item["image_path"].encode("utf-8"))
    return h.hexdigest()[:16]


def _extract_or_load_hagrid_landmarks(
    manifest: list[dict],
    cache_path: Path,
    workers: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sig = _manifest_signature(manifest)
    prev_map: dict[str, tuple[bool, np.ndarray, float, int, int]] = {}
    prev_backup = cache_path.parent / "test_manifest_prev.json"

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if str(data["sig"]) == sig and len(data["detected"]) == len(manifest):
            print(f"[HaGRIDv2 Eval] Loaded cached MediaPipe IMAGE landmarks from {cache_path}")
            return (
                data["detected"],
                data["landmarks"],
                data["infer_ms"],
                data["widths"],
                data["heights"],
            )
        prev_paths: Optional[list[str]] = None
        if "image_paths" in data.files and len(data["image_paths"]) == len(data["detected"]):
            prev_paths = [str(p) for p in data["image_paths"]]
        elif prev_backup.exists():
            prev_manifest = json.loads(prev_backup.read_text(encoding="utf-8"))
            if len(prev_manifest) == len(data["detected"]):
                prev_paths = [str(item["image_path"]) for item in prev_manifest]
        if prev_paths is not None:
            for p_str, det, lm, ms, w, h in zip(
                prev_paths, data["detected"], data["landmarks"], data["infer_ms"], data["widths"], data["heights"]
            ):
                prev_map[p_str] = (bool(det), lm, float(ms), int(w), int(h))

    model_path = ensure_hand_landmarker_model()
    n = len(manifest)
    detected = np.zeros(n, dtype=bool)
    landmarks = np.zeros((n, 21, 2), dtype=np.float32)
    infer_ms = np.zeros(n, dtype=np.float32)
    widths = np.zeros(n, dtype=np.int32)
    heights = np.zeros(n, dtype=np.int32)

    missing_items: list[tuple[int, str]] = []
    reused_count = 0
    for i, item in enumerate(manifest):
        p_str = str(item["image_path"])
        cached = prev_map.get(p_str)
        if cached is not None:
            detected[i], landmarks[i], infer_ms[i], widths[i], heights[i] = cached
            reused_count += 1
        else:
            missing_items.append((i, p_str))

    if reused_count > 0:
        print(f"[HaGRIDv2 Eval] Reused {reused_count:,} cached MediaPipe landmarks; running {len(missing_items):,} new images ...")

    if missing_items:
        n_workers = workers if workers > 0 else min(10, max(1, (os.cpu_count() or 4) // 2))
        chunk_size = 100
        chunks = [missing_items[i : i + chunk_size] for i in range(0, len(missing_items), chunk_size)]

        print(f"[HaGRIDv2 Eval] Running MediaPipe IMAGE mode on {len(missing_items):,} raw RGB images ({n_workers} workers) ...")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_image_landmarker_worker,
            initargs=(str(model_path), MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE),
        ) as pool:
            for chunk_res in tqdm(pool.map(_process_image_chunk_worker, chunks), total=len(chunks), desc="HaGRIDv2 MediaPipe", unit="chunk"):
                for idx, det, pts, ms, w, h in chunk_res:
                    detected[idx] = det
                    landmarks[idx] = pts
                    infer_ms[idx] = ms
                    widths[idx] = w
                    heights[idx] = h

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        sig=np.array(sig),
        image_paths=np.array([str(item["image_path"]) for item in manifest]),
        detected=detected,
        landmarks=landmarks,
        infer_ms=infer_ms,
        widths=widths,
        heights=heights,
    )
    if prev_backup.exists():
        prev_backup.unlink()
    return detected, landmarks, infer_ms, widths, heights


def evaluate_hagrid_raw_rgb(
    models: dict[str, object],
    root: Path = HAGRID_TEST_ROOT,
    workers: int = 0,
) -> tuple[dict, list[np.ndarray]]:
    """Run 3-tier zero-shot evaluation on the HaGRIDv2 512px Raw RGB Test Split."""
    manifest = load_hagrid_v2_test_manifest(root)
    cache_path = Path(root) / "mediapipe_landmarks_cache.npz"
    detected, landmarks, infer_ms, widths, heights = _extract_or_load_hagrid_landmarks(
        manifest, cache_path, workers=workers
    )

    y_true_all = np.array([int(item["target_pose_id"]) for item in manifest], dtype=int)
    hagrid_cls_all = [item["hagrid_cls"] for item in manifest]

    # Tier 1: MediaPipe Detection Rate & Latency
    valid_ms = infer_ms[infer_ms > 0]
    mean_mp_ms = float(np.mean(valid_ms)) if len(valid_ms) > 0 else 0.0
    mp_fps = float(1000.0 / mean_mp_ms) if mean_mp_ms > 0 else 0.0

    per_class_det: dict[str, dict] = {}
    for pid in NATIVE_HAGRID_POSE_IDS + [-1]:
        mask = y_true_all == pid
        tot = int(np.sum(mask))
        det_cnt = int(np.sum(detected & mask))
        pname = "NO_GESTURE" if pid == -1 else POSE_CLASSES[pid]
        per_class_det[pname] = {
            "total_images": tot,
            "detected_hands": det_cnt,
            "detection_rate_pct": round(100.0 * det_cnt / max(tot, 1), 2),
        }

    # Extract 66-D features for ALL detected images (both gesture & no_gesture)
    det_indices = np.where(detected)[0]
    feat_rows = np.zeros((len(det_indices), 66), dtype=np.float64)
    clean_flags = np.zeros(len(det_indices), dtype=bool)
    gt_drifts = np.full(len(det_indices), np.nan, dtype=np.float64)

    for k, m_idx in enumerate(tqdm(det_indices, desc="HaGRIDv2 66D Features", unit="hand")):
        pts = [(float(landmarks[m_idx, j, 0]), float(landmarks[m_idx, j, 1])) for j in range(21)]
        feat_rows[k] = extract_features(pts)
        pid = int(y_true_all[m_idx])
        if pid >= 0:
            clean_flags[k] = passes_anatomical_clean_check(pid, pts)
        gt_lms = manifest[m_idx].get("gt_landmarks")
        if gt_lms is not None and widths[m_idx] > 0 and heights[m_idx] > 0:
            w, h = float(widths[m_idx]), float(heights[m_idx])
            gt_px = [(float(p[0]) * w, float(p[1]) * h) for p in gt_lms]
            palm_ref = max(euclidean_distance(gt_px[0], gt_px[9]), 1e-6)
            l2s = [euclidean_distance(pts[j], gt_px[j]) / palm_ref for j in range(21)]
            gt_drifts[k] = float(np.mean(l2s))

    preds_by_model = _predict_batch_all_models(models, feat_rows)

    det_y_true = y_true_all[det_indices]
    gesture_mask = det_y_true >= 0
    nogest_mask = det_y_true == -1

    y_gesture_true = det_y_true[gesture_mask]
    clean_gesture_mask = clean_flags[gesture_mask]
    hard_gesture_mask = ~clean_gesture_mask

    all_pose_ids = list(POSE_CLASSES.keys())
    model_metrics: dict[str, dict] = {}
    svm_wrong_gallery: list[np.ndarray] = []

    for key in MODEL_KEYS:
        pred_all = preds_by_model[key]["pred"]
        conf_all = preds_by_model[key]["conf"]

        # Tier 2: Unfiltered Raw across 9 native classes
        y_g_pred = pred_all[gesture_mask]
        acc_raw = float(accuracy_score(y_gesture_true, y_g_pred)) if len(y_gesture_true) else 0.0
        prec_raw = float(
            precision_score(y_gesture_true, y_g_pred, labels=NATIVE_HAGRID_POSE_IDS, average="macro", zero_division=0)
        )
        rec_raw = float(
            recall_score(y_gesture_true, y_g_pred, labels=NATIVE_HAGRID_POSE_IDS, average="macro", zero_division=0)
        )
        f1_raw = float(
            f1_score(y_gesture_true, y_g_pred, labels=NATIVE_HAGRID_POSE_IDS, average="macro", zero_division=0)
        )

        # Clean vs Hard breakdown (diagnostic)
        acc_clean = (
            float(accuracy_score(y_gesture_true[clean_gesture_mask], y_g_pred[clean_gesture_mask]))
            if np.any(clean_gesture_mask)
            else 0.0
        )
        acc_hard = (
            float(accuracy_score(y_gesture_true[hard_gesture_mask], y_g_pred[hard_gesture_mask]))
            if np.any(hard_gesture_mask)
            else 0.0
        )

        # 9x11 Confusion Matrix (rows = 9 native true classes, cols = 0..10 predicted) + no_gesture row -> 10x11
        cm_full = confusion_matrix(y_gesture_true, y_g_pred, labels=all_pose_ids)
        cm_9x11 = cm_full[NATIVE_HAGRID_POSE_IDS, :]

        per_class_acc: dict[str, dict] = {}
        for pid in NATIVE_HAGRID_POSE_IDS:
            pmask = y_gesture_true == pid
            n_p = int(np.sum(pmask))
            p_acc = float(np.mean(y_g_pred[pmask] == pid)) if n_p > 0 else 0.0
            per_class_acc[POSE_CLASSES[pid]] = {
                "samples": n_p,
                "accuracy_pct": round(100.0 * p_acc, 2),
            }

        # Tier 3: no_gesture Anti-Midas-Touch FPR + Class 10 Recall
        ng_pred = pred_all[nogest_mask]
        ng_conf = conf_all[nogest_mask]
        n_ng_det = int(len(ng_pred))
        ng_row_counts = [int(np.sum(ng_pred == cid)) for cid in all_pose_ids]
        cm_10x11 = np.vstack([cm_9x11, np.array(ng_row_counts, dtype=int)])
        ng_raw_active = int(np.sum(~np.isin(ng_pred, list(IDLE_POSE_IDS)))) if n_ng_det else 0
        ng_gated_active = (
            int(np.sum((~np.isin(ng_pred, list(IDLE_POSE_IDS))) & (ng_conf >= MIN_ML_CONFIDENCE)))
            if n_ng_det
            else 0
        )
        ng_class10_hits = int(np.sum(ng_pred == 10)) if n_ng_det else 0

        model_metrics[key] = {
            "unfiltered_raw": {
                "samples": int(len(y_gesture_true)),
                "accuracy_pct": round(100.0 * acc_raw, 2),
                "precision_macro_pct": round(100.0 * prec_raw, 2),
                "recall_macro_pct": round(100.0 * rec_raw, 2),
                "f1_macro_pct": round(100.0 * f1_raw, 2),
                "confusion_matrix_10x11": cm_10x11.tolist(),
                "per_class": per_class_acc,
            },
            "clean_view_subset": {
                "samples": int(np.sum(clean_gesture_mask)),
                "share_pct": round(100.0 * float(np.mean(clean_gesture_mask)), 2) if len(clean_gesture_mask) else 0.0,
                "accuracy_pct": round(100.0 * acc_clean, 2),
            },
            "hard_subset": {
                "samples": int(np.sum(hard_gesture_mask)),
                "share_pct": round(100.0 * float(np.mean(hard_gesture_mask)), 2) if len(hard_gesture_mask) else 0.0,
                "accuracy_pct": round(100.0 * acc_hard, 2),
            },
            "no_gesture_fpr": {
                "detected_hands": n_ng_det,
                "no_gesture_recall_pct": round(100.0 * ng_class10_hits / max(n_ng_det, 1), 2),
                "raw_active_count": ng_raw_active,
                "raw_active_fpr_among_detected_pct": round(100.0 * ng_raw_active / max(n_ng_det, 1), 2),
                "gated_active_count": ng_gated_active,
                "gated_active_fpr_among_detected_pct": round(100.0 * ng_gated_active / max(n_ng_det, 1), 2),
            },
            "batch_infer_ms_per_sample": round(preds_by_model[key]["ms_per_sample"], 5),
        }

        # Collect primary-model landmark drift & 6 diverse visual error gallery thumbnails
        if key == DEFAULT_MODEL_KEY:
            g_drifts = gt_drifts[gesture_mask]
            correct_mask = y_g_pred == y_gesture_true
            valid_drift = ~np.isnan(g_drifts)
            drift_correct = (
                float(np.mean(g_drifts[valid_drift & correct_mask]))
                if np.any(valid_drift & correct_mask)
                else None
            )
            drift_wrong = (
                float(np.mean(g_drifts[valid_drift & (~correct_mask)]))
                if np.any(valid_drift & (~correct_mask))
                else None
            )
            model_metrics[DEFAULT_MODEL_KEY]["landmark_drift_vs_gt"] = {
                "mean_norm_l2_correct": round(drift_correct, 4) if drift_correct is not None else None,
                "mean_norm_l2_wrong": round(drift_wrong, 4) if drift_wrong is not None else None,
            }

            g_det_indices = det_indices[gesture_mask]
            g_conf = conf_all[gesture_mask]
            wrong_pos = np.where(~correct_mask)[0]
            wrong_sorted = sorted(wrong_pos, key=lambda idx: float(g_conf[idx]), reverse=True)
            seen_classes = set()
            chosen_wrong: list[int] = []
            for pos_i in wrong_sorted:
                t_cls = int(y_gesture_true[pos_i])
                if t_cls not in seen_classes:
                    seen_classes.add(t_cls)
                    chosen_wrong.append(int(pos_i))
                if len(chosen_wrong) >= 6:
                    break
            if len(chosen_wrong) < 6:
                for pos_i in wrong_sorted:
                    if int(pos_i) not in chosen_wrong:
                        chosen_wrong.append(int(pos_i))
                    if len(chosen_wrong) >= 6:
                        break
            for pos_i in chosen_wrong:
                m_idx = int(g_det_indices[pos_i])
                img = cv2.imread(manifest[m_idx]["image_path"])
                if img is None:
                    continue
                pts = [(float(landmarks[m_idx, j, 0]), float(landmarks[m_idx, j, 1])) for j in range(21)]
                t_name = POSE_CLASSES[int(y_gesture_true[pos_i])].replace("_POSE", "")
                p_name = POSE_CLASSES[int(y_g_pred[pos_i])].replace("_POSE", "")
                thumb = _annotate_thumbnail(
                    img,
                    pts,
                    f"HaGRID ({hagrid_cls_all[m_idx]}): GT={t_name}",
                    f"{DEFAULT_MODEL_KEY.upper()} Pred={p_name} ({g_conf[pos_i]*100:.0f}%)",
                )
                svm_wrong_gallery.append(thumb)

    total_images = len(manifest)
    total_detected = int(np.sum(detected))
    gesture_total = int(np.sum(y_true_all >= 0))
    gesture_det = int(np.sum(detected & (y_true_all >= 0)))
    ng_total = int(np.sum(y_true_all == -1))
    ng_det = int(np.sum(detected & (y_true_all == -1)))

    summary = {
        "dataset": "HaGRIDv2 512px Official Test Split (Unfiltered Raw RGB)",
        "total_images": total_images,
        "gesture_images": gesture_total,
        "gesture_detected": gesture_det,
        "gesture_detection_rate_pct": round(100.0 * gesture_det / max(gesture_total, 1), 2),
        "no_gesture_images": ng_total,
        "no_gesture_detected": ng_det,
        "no_gesture_false_detection_rate_pct": round(100.0 * ng_det / max(ng_total, 1), 2),
        "overall_detected": total_detected,
        "overall_detection_rate_pct": round(100.0 * total_detected / max(total_images, 1), 2),
        "mediapipe_image_mean_ms": round(mean_mp_ms, 3),
        "mediapipe_image_fps": round(mp_fps, 1),
        "per_class_detection": per_class_det,
        "models": model_metrics,
    }
    return summary, svm_wrong_gallery


# =============================================================================
# Part B: IPN Hand Continuous Video Evaluation (RunningMode.VIDEO + Controller)
# =============================================================================


def compute_ipn_metrics_from_logs(
    frame_records: list[dict],
    segment_records: list[dict],
) -> dict:
    """
    Pure metric computation helper for IPN Hand frame & segment logs (also unit-tested directly).
    `frame_records` items: {
        "gt_ipn": str, "detected": bool,
        "preds": {k: int|None}, "confs": {k: float},
        "ctrl_poses": {k: int|None}, "ctrl_actions": {k: str},
    }
    `segment_records` items: {
        "gt_ipn": str, "fps": float, "n_frames": int,
        "raw_switches": {k: int}, "ctrl_switches": {k: int},
        "expected_action_emitted": {k: bool},
    }
    """
    ipn_idx_map = {lbl: idx for idx, lbl in enumerate(IPN_CLASS_ORDER)}
    total_frames = len(frame_records)
    det_frames = sum(1 for r in frame_records if r["detected"])

    per_ipn_det: dict[str, dict] = {}
    for lbl in IPN_CLASS_ORDER:
        sub = [r for r in frame_records if r["gt_ipn"] == lbl]
        d = sum(1 for r in sub if r["detected"])
        per_ipn_det[lbl] = {
            "description": IPN_CLASS_DESCRIPTIONS[lbl],
            "total_frames": len(sub),
            "detected_frames": d,
            "detection_rate_pct": round(100.0 * d / max(len(sub), 1), 2),
        }

    models_out: dict[str, dict] = {}
    semantic_labels = sorted(IPN_SEMANTIC_POSE_MAP.keys())
    semantic_pose_ids = sorted(set(IPN_SEMANTIC_POSE_MAP.values()))

    for key in MODEL_KEYS:
        # 1. Semantic-overlap accuracy (B0A->0, B0B->3, G10/G11->4)
        sem_y_true = []
        sem_y_raw = []
        sem_y_ctrl = []
        zoom_plus_pinch_hits = 0
        zoom_total = 0

        # 2. Full 14 x 10 IPN-to-Project matrix on detected frames
        dist_14x10 = np.zeros((len(IPN_CLASS_ORDER), len(POSE_CLASSES)), dtype=int)

        # 3. D0X Non-Gesture FPR
        d0x_total = 0
        d0x_detected = 0
        d0x_raw_active = 0
        d0x_gated_active = 0
        d0x_ctrl_any_active = 0
        d0x_ctrl_os_triggers = 0
        d0x_duration_sec = 0.0

        for r in frame_records:
            gt = r["gt_ipn"]
            det = r["detected"]
            pred = r["preds"][key]
            conf = r["confs"][key]
            c_pose = r["ctrl_poses"][key]
            c_act = r["ctrl_actions"][key]

            if det and pred is not None and gt in ipn_idx_map:
                dist_14x10[ipn_idx_map[gt], int(pred)] += 1

            if gt in IPN_SEMANTIC_POSE_MAP and det and pred is not None:
                target_pid = IPN_SEMANTIC_POSE_MAP[gt]
                sem_y_true.append(target_pid)
                sem_y_raw.append(int(pred))
                sem_y_ctrl.append(int(c_pose) if c_pose is not None else -1)
                if gt in ("G10", "G11"):
                    zoom_total += 1
                    if int(pred) in (4, 1):
                        zoom_plus_pinch_hits += 1

            if gt == "D0X":
                d0x_total += 1
                d0x_duration_sec += 1.0 / max(float(r.get("fps", 30.0)), 1.0)
                if det and pred is not None:
                    d0x_detected += 1
                    if int(pred) not in IDLE_POSE_IDS:
                        d0x_raw_active += 1
                        if float(conf) >= MIN_ML_CONFIDENCE:
                            d0x_gated_active += 1
                if c_act not in NEUTRAL_CONTROLLER_ACTIONS:
                    d0x_ctrl_any_active += 1
                if c_act in DISCRETE_OS_TRIGGER_ACTIONS:
                    d0x_ctrl_os_triggers += 1

        raw_acc = float(accuracy_score(sem_y_true, sem_y_raw)) if sem_y_true else 0.0
        raw_f1 = (
            float(f1_score(sem_y_true, sem_y_raw, labels=semantic_pose_ids, average="macro", zero_division=0))
            if sem_y_true
            else 0.0
        )
        ctrl_acc = float(np.mean([1.0 if t == p else 0.0 for t, p in zip(sem_y_true, sem_y_ctrl)])) if sem_y_true else 0.0

        per_sem_class = {}
        for lbl in semantic_labels:
            tgt = IPN_SEMANTIC_POSE_MAP[lbl]
            idx_l = [
                i
                for i, r in enumerate(frame_records)
                if r["gt_ipn"] == lbl and r["detected"] and r["preds"][key] is not None
            ]
            if idx_l:
                r_hit = float(np.mean([1.0 if frame_records[i]["preds"][key] == tgt else 0.0 for i in idx_l]))
                c_hit = float(np.mean([1.0 if frame_records[i]["ctrl_poses"][key] == tgt else 0.0 for i in idx_l]))
            else:
                r_hit, c_hit = 0.0, 0.0
            per_sem_class[lbl] = {
                "target_pose": POSE_CLASSES[tgt],
                "detected_frames": len(idx_l),
                "raw_acc_pct": round(100.0 * r_hit, 2),
                "ctrl_acc_pct": round(100.0 * c_hit, 2),
            }

        # 4. Flicker Rate on B0A / B0B segments (>= 10 frames)
        pointing_segs = [s for s in segment_records if s["gt_ipn"] in ("B0A", "B0B") and s["n_frames"] >= 10]
        total_p_sec = sum(s["n_frames"] / max(s["fps"], 1.0) for s in pointing_segs)
        raw_sw = sum(s["raw_switches"][key] for s in pointing_segs)
        ctrl_sw = sum(s["ctrl_switches"][key] for s in pointing_segs)
        raw_sw_rate = raw_sw / max(total_p_sec, 1e-6)
        ctrl_sw_rate = ctrl_sw / max(total_p_sec, 1e-6)
        flicker_red = 100.0 * (1.0 - ctrl_sw_rate / raw_sw_rate) if raw_sw_rate > 0 else 0.0

        # 5. Dynamic segment expected action emission rate
        dyn_rates = {}
        for lbl in semantic_labels:
            l_segs = [s for s in segment_records if s["gt_ipn"] == lbl]
            hit_segs = sum(1 for s in l_segs if s["expected_action_emitted"][key])
            dyn_rates[lbl] = {
                "segments": len(l_segs),
                "emitted_expected_action": hit_segs,
                "rate_pct": round(100.0 * hit_segs / max(len(l_segs), 1), 2),
            }

        d0x_minutes = max(d0x_duration_sec / 60.0, 1e-6)
        models_out[key] = {
            "semantic_overlap": {
                "detected_frames": len(sem_y_true),
                "raw_accuracy_pct": round(100.0 * raw_acc, 2),
                "raw_macro_f1_pct": round(100.0 * raw_f1, 2),
                "ctrl_accuracy_pct": round(100.0 * ctrl_acc, 2),
                "zoom_including_pinch_pct": round(100.0 * zoom_plus_pinch_hits / max(zoom_total, 1), 2),
                "per_ipn_class": per_sem_class,
            },
            "d0x_non_gesture_fpr": {
                "total_frames": d0x_total,
                "detected_frames": d0x_detected,
                "raw_active_fpr_among_detected_pct": round(100.0 * d0x_raw_active / max(d0x_detected, 1), 2),
                "gated_active_fpr_among_detected_pct": round(100.0 * d0x_gated_active / max(d0x_detected, 1), 2),
                "ctrl_any_active_fpr_all_frames_pct": round(100.0 * d0x_ctrl_any_active / max(d0x_total, 1), 2),
                "ctrl_os_triggers_count": d0x_ctrl_os_triggers,
                "ctrl_os_triggers_per_min": round(d0x_ctrl_os_triggers / d0x_minutes, 2),
            },
            "temporal_stability": {
                "pointing_segments": len(pointing_segs),
                "raw_switches_per_sec": round(raw_sw_rate, 3),
                "ctrl_switches_per_sec": round(ctrl_sw_rate, 3),
                "flicker_reduction_pct": round(flicker_red, 2),
            },
            "dynamic_segment_action_rates": dyn_rates,
            "ipn_14x10_distribution": dist_14x10.tolist(),
        }

    return {
        "total_frames": total_frames,
        "detected_frames": det_frames,
        "overall_detection_rate_pct": round(100.0 * det_frames / max(total_frames, 1), 2),
        "per_ipn_class_detection": per_ipn_det,
        "models": models_out,
    }


def _select_overlay_videos(video_records: list[dict], k: int = 3) -> list[dict]:
    """Select up to k diverse test videos from different subjects with the most unique gesture classes."""
    scored = []
    for rec in video_records:
        subj = rec["video_name"].split("_")[0]
        uniq_labels = len({s["label"] for s in rec["segments"] if s["label"] != "D0X"})
        scored.append((uniq_labels, subj, rec))
    scored.sort(key=lambda x: x[0], reverse=True)

    picked: list[dict] = []
    used_subj = set()
    for _, subj, rec in scored:
        if subj not in used_subj:
            used_subj.add(subj)
            picked.append(rec)
        if len(picked) >= k:
            break
    if len(picked) < k:
        for _, _, rec in scored:
            if rec not in picked:
                picked.append(rec)
            if len(picked) >= k:
                break
    return picked


def _render_overlay_video(
    rec: dict,
    models: dict[str, object],
    out_mp4: Path,
) -> dict:
    """Render an annotated overlay MP4 demo comparing IPN GT vs SVM + 5-Model Live Arena + Controller."""
    cap = cv2.VideoCapture(str(rec["video_path"]))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or rec["expected_frames"])
    frame_labels = build_frame_label_array(rec["segments"], max(total_frames, 1))

    clock = {"t": 0.0}
    ctrl = VirtualMouseController(
        screen_width=1920,
        screen_height=1080,
        camera_width=w,
        camera_height=h,
        dry_run=True,
        time_fn=lambda: clock["t"],
    )
    tracker = MediaPipeHandTracker(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            gt_lbl = frame_labels[written] if written < len(frame_labels) else "D0X"
            clock["t"] = written / fps
            lms, annotated = tracker.detect(frame, draw=True)

            # Draw Active ROI box
            rx1, ry1, rx2, ry2 = ctrl.get_roi_box()
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (90, 180, 255), 1)

            arena_txt = []
            svm_pose_txt = "NO_HAND"
            svm_conf = 0.0
            ctrl_out = None
            status_color = (180, 180, 180)

            if lms is not None:
                feats = extract_features(lms)
                arena_preds = {}
                for mkey, mod in models.items():
                    pid, conf = mod.predict_pose(feats)
                    arena_preds[mkey] = (pid, conf)
                    short_p = POSE_CLASSES[pid].replace("_POSE", "")[:8]
                    arena_txt.append(f"{mkey.upper()}:{short_p}")
                svm_pid, svm_conf = arena_preds[DEFAULT_MODEL_KEY]
                svm_pose_txt = POSE_CLASSES[svm_pid].replace("_POSE", "")
                ctrl_out = ctrl.process_frame(svm_pid, lms, svm_conf)

                if gt_lbl in IPN_SEMANTIC_POSE_MAP:
                    expected_pid = IPN_SEMANTIC_POSE_MAP[gt_lbl]
                    status_color = (60, 230, 100) if svm_pid == expected_pid else (70, 70, 255)
                elif gt_lbl == "D0X":
                    status_color = (60, 230, 100) if ctrl_out["action"] in NEUTRAL_CONTROLLER_ACTIONS else (0, 180, 255)
                else:
                    status_color = (0, 200, 255)
            else:
                ctrl_out = ctrl.process_frame(None, None, 0.0)
                arena_txt = [f"{k.upper()}:--" for k in MODEL_KEYS]

            # Top HUD banner
            cv2.rectangle(annotated, (0, 0), (w, 54), (15, 18, 28), -1)
            gt_desc = IPN_CLASS_DESCRIPTIONS.get(gt_lbl, gt_lbl)
            cv2.putText(
                annotated,
                f"Video: {rec['video_name']} | GT: {gt_lbl} ({gt_desc})",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"{DEFAULT_MODEL_KEY.upper()}: {svm_pose_txt} ({svm_conf*100:.0f}%) | Ctrl: {ctrl_out['action']}",
                (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                status_color,
                1,
                cv2.LINE_AA,
            )
            # Bottom 5-Model Arena bar
            cv2.rectangle(annotated, (0, h - 28), (w, h), (15, 18, 28), -1)
            cv2.putText(
                annotated,
                " | ".join(arena_txt),
                (8, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (210, 230, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(annotated)
            written += 1
    finally:
        tracker.close()
        cap.release()
        writer.release()

    return {
        "video_name": rec["video_name"],
        "output_path": str(out_mp4),
        "frames_written": written,
        "fps": round(fps, 2),
    }


_WORKER_MODELS: Optional[dict[str, object]] = None


def _init_ipn_video_worker():
    global _WORKER_MODELS
    _WORKER_MODELS = load_pretrained_models()


def _evaluate_single_ipn_video_worker(rec: dict) -> dict:
    """Process one IPN Hand video: cached MediaPipe VIDEO -> 66-D -> 5 ML batch -> Full & Minimal Controllers."""
    global _WORKER_MODELS
    models = _WORKER_MODELS if _WORKER_MODELS is not None else load_pretrained_models()

    lm_cache_path = IPN_ROOT / "landmarks_cache" / f"{rec['video_name']}.npz"
    lms_list: list[Optional[list[tuple[float, float]]]] = []
    det_indices: list[int] = []
    det_feats: list[np.ndarray] = []
    candidate_err_frames: list[tuple[int, np.ndarray, list[tuple[float, float]], str]] = []

    if lm_cache_path.exists():
        z = np.load(lm_cache_path, allow_pickle=False)
        det_arr = z["detected"]
        lm_arr = z["landmarks"]
        fps = float(z["fps"])
        w, h = int(z["wh"][0]), int(z["wh"][1])
        mp_lat_sum = float(z["mp_lat_sum"])
        mp_lat_cnt = int(z["mp_lat_cnt"])
        gt_list = build_frame_label_array(rec["segments"], len(det_arr))
        for f_idx, is_det in enumerate(det_arr):
            if bool(is_det):
                pts = [(float(p[0]), float(p[1])) for p in lm_arr[f_idx]]
                lms_list.append(pts)
                det_indices.append(f_idx)
                det_feats.append(extract_features(pts))
            else:
                lms_list.append(None)
    else:
        cap = cv2.VideoCapture(str(rec["video_path"]))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open IPN Hand video: {rec['video_path']}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or rec["expected_frames"])
        frame_labels = build_frame_label_array(rec["segments"], max(total_frames, 1))

        tracker = MediaPipeHandTracker(
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

        gt_list = []
        mp_lat_sum = 0.0
        mp_lat_cnt = 0
        f_idx = 0
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                gt_ipn = frame_labels[f_idx] if f_idx < len(frame_labels) else "D0X"
                t0 = time.perf_counter()
                lms, _ = tracker.detect(frame_bgr, draw=False)
                mp_lat_sum += (time.perf_counter() - t0) * 1000.0
                mp_lat_cnt += 1

                lms_list.append(lms)
                gt_list.append(gt_ipn)
                if lms is not None:
                    det_indices.append(f_idx)
                    det_feats.append(extract_features(lms))
                    if gt_ipn in IPN_SEMANTIC_POSE_MAP and f_idx % 10 == 0 and len(candidate_err_frames) < 40:
                        candidate_err_frames.append((f_idx, frame_bgr.copy(), lms, gt_ipn))
                f_idx += 1
        finally:
            tracker.close()
            cap.release()

        # Persist per-video landmark cache so future controller/threshold runs take seconds
        lm_cache_path.parent.mkdir(parents=True, exist_ok=True)
        n_f = len(lms_list)
        det_np = np.array([x is not None for x in lms_list], dtype=bool)
        lm_np = np.zeros((n_f, 21, 2), dtype=np.float32)
        for idx_l, pts_l in enumerate(lms_list):
            if pts_l is not None:
                lm_np[idx_l] = np.asarray(pts_l, dtype=np.float32)
        np.savez_compressed(
            lm_cache_path,
            detected=det_np,
            landmarks=lm_np,
            fps=np.float64(fps),
            wh=np.array([w, h], dtype=np.int32),
            mp_lat_sum=np.float64(mp_lat_sum),
            mp_lat_cnt=np.int64(mp_lat_cnt),
        )

    X_det = np.asarray(det_feats, dtype=np.float64) if det_feats else np.zeros((0, 66), dtype=np.float64)
    batch_preds = _predict_batch_all_models(models, X_det)
    det_pos_map = {frame_i: pos_i for pos_i, frame_i in enumerate(det_indices)}

    # Sample thumbnails on first semantic error frames from disk video when landmark cache is used
    if not candidate_err_frames and det_indices:
        primary_pids = batch_preds[DEFAULT_MODEL_KEY]["pred"]
        sampled_frames: dict[str, int] = {}
        for f_i, pos_i in det_pos_map.items():
            gt_i = gt_list[f_i]
            if gt_i in IPN_SEMANTIC_POSE_MAP and gt_i not in sampled_frames and f_i % 10 == 0:
                if int(primary_pids[pos_i]) != IPN_SEMANTIC_POSE_MAP[gt_i]:
                    sampled_frames[gt_i] = f_i
                    if len(sampled_frames) >= 2:
                        break
        if sampled_frames:
            cap_t = cv2.VideoCapture(str(rec["video_path"]))
            for gt_i, f_i in sampled_frames.items():
                cap_t.set(cv2.CAP_PROP_POS_FRAMES, f_i)
                ok_t, f_bgr = cap_t.read()
                if ok_t and f_bgr is not None and lms_list[f_i] is not None:
                    candidate_err_frames.append((f_i, f_bgr, lms_list[f_i], gt_i))
            cap_t.release()

    clock = {"t": 0.0}
    controllers = {
        k: VirtualMouseController(
            screen_width=1920,
            screen_height=1080,
            camera_width=w,
            camera_height=h,
            dry_run=True,
            interaction_profile="full",
            time_fn=lambda: clock["t"],
        )
        for k in MODEL_KEYS
    }
    min_controllers = {
        k: VirtualMouseController(
            screen_width=1920,
            screen_height=1080,
            camera_width=w,
            camera_height=h,
            dry_run=True,
            interaction_profile="minimal",
            time_fn=lambda: clock["t"],
        )
        for k in MODEL_KEYS
    }
    min_counts = {
        k: {
            "d0x_total": 0,
            "d0x_ctrl_any": 0,
            "d0x_os_triggers": 0,
            "d0x_duration_sec": 0.0,
            "sem_det": 0,
            "sem_ctrl_hit": 0,
        }
        for k in MODEL_KEYS
    }

    vid_frame_logs: list[dict] = []
    for i in range(len(lms_list)):
        clock["t"] = i / fps
        lms = lms_list[i]
        gt_ipn = gt_list[i]
        preds: dict[str, Optional[int]] = {}
        confs: dict[str, float] = {}
        ctrl_poses: dict[str, Optional[int]] = {}
        ctrl_actions: dict[str, str] = {}

        if lms is not None:
            pos_i = det_pos_map[i]
            for k in MODEL_KEYS:
                pid = int(batch_preds[k]["pred"][pos_i])
                conf = float(batch_preds[k]["conf"][pos_i])
                preds[k] = pid
                confs[k] = conf
                cout = controllers[k].process_frame(pid, lms, conf)
                ctrl_poses[k] = cout["pose_id"]
                ctrl_actions[k] = str(cout["action"])

                mc_out = min_controllers[k].process_frame(pid, lms, conf)
                if gt_ipn == "D0X":
                    min_counts[k]["d0x_total"] += 1
                    min_counts[k]["d0x_duration_sec"] += 1.0 / max(fps, 1.0)
                    if str(mc_out["action"]) not in NEUTRAL_CONTROLLER_ACTIONS:
                        min_counts[k]["d0x_ctrl_any"] += 1
                    if str(mc_out["action"]) in DISCRETE_OS_TRIGGER_ACTIONS:
                        min_counts[k]["d0x_os_triggers"] += 1
                elif gt_ipn in IPN_SEMANTIC_POSE_MAP:
                    min_counts[k]["sem_det"] += 1
                    if mc_out["pose_id"] == IPN_SEMANTIC_POSE_MAP[gt_ipn]:
                        min_counts[k]["sem_ctrl_hit"] += 1
        else:
            for k in MODEL_KEYS:
                preds[k] = None
                confs[k] = 0.0
                cout = controllers[k].process_frame(None, None, 0.0)
                ctrl_poses[k] = cout["pose_id"]
                ctrl_actions[k] = str(cout["action"])

                mc_out = min_controllers[k].process_frame(None, None, 0.0)
                if gt_ipn == "D0X":
                    min_counts[k]["d0x_total"] += 1
                    min_counts[k]["d0x_duration_sec"] += 1.0 / max(fps, 1.0)
                    if str(mc_out["action"]) not in NEUTRAL_CONTROLLER_ACTIONS:
                        min_counts[k]["d0x_ctrl_any"] += 1
                    if str(mc_out["action"]) in DISCRETE_OS_TRIGGER_ACTIONS:
                        min_counts[k]["d0x_os_triggers"] += 1

        vid_frame_logs.append(
            {
                "gt_ipn": gt_ipn,
                "fps": fps,
                "detected": lms is not None,
                "preds": preds,
                "confs": confs,
                "ctrl_poses": ctrl_poses,
                "ctrl_actions": ctrl_actions,
            }
        )

    vid_segment_logs: list[dict] = []
    for seg in rec["segments"]:
        s_i = max(0, int(seg["t_start"]) - 1)
        e_i = min(len(vid_frame_logs) - 1, int(seg["t_end"]) - 1)
        if e_i < s_i:
            continue
        seg_slice = vid_frame_logs[s_i : e_i + 1]
        lbl = seg["label"]
        raw_sw = {}
        ctrl_sw = {}
        exp_emit = {}
        for k in MODEL_KEYS:
            raw_seq = [fr["preds"][k] for fr in seg_slice if fr["preds"][k] is not None]
            ctrl_seq = [fr["ctrl_poses"][k] for fr in seg_slice if fr["ctrl_poses"][k] is not None]
            raw_sw[k] = sum(1 for a, b in zip(raw_seq, raw_seq[1:]) if a != b)
            ctrl_sw[k] = sum(1 for a, b in zip(ctrl_seq, ctrl_seq[1:]) if a != b)
            acts = {fr["ctrl_actions"][k] for fr in seg_slice}
            if lbl == "B0A":
                exp_emit[k] = "CURSOR_MOVE" in acts
            elif lbl == "B0B":
                exp_emit[k] = bool(acts & {"SCROLL_VERTICAL", "SCROLL_HORIZONTAL", "SCROLL_READY"})
            elif lbl in ("G10", "G11"):
                exp_emit[k] = bool(acts & {"ZOOM_IN", "ZOOM_OUT", "ZOOM_READY"})
            else:
                exp_emit[k] = False
        vid_segment_logs.append(
            {
                "gt_ipn": lbl,
                "fps": fps,
                "n_frames": len(seg_slice),
                "raw_switches": raw_sw,
                "ctrl_switches": ctrl_sw,
                "expected_action_emitted": exp_emit,
            }
        )

    # Pick up to 2 diverse primary-model error thumbnails from this video
    local_thumbs: list[tuple[str, np.ndarray]] = []
    seen_lbls = set()
    for f_i, f_bgr, lms, gt_ipn in candidate_err_frames:
        fr = vid_frame_logs[f_i]
        pred_svm = fr["preds"][DEFAULT_MODEL_KEY]
        conf_svm = fr["confs"][DEFAULT_MODEL_KEY]
        if pred_svm is not None and pred_svm != IPN_SEMANTIC_POSE_MAP[gt_ipn] and gt_ipn not in seen_lbls:
            seen_lbls.add(gt_ipn)
            t_name = POSE_CLASSES[IPN_SEMANTIC_POSE_MAP[gt_ipn]].replace("_POSE", "")
            p_name = POSE_CLASSES[int(pred_svm)].replace("_POSE", "")
            thumb = _annotate_thumbnail(
                f_bgr,
                lms,
                f"IPN ({gt_ipn}): GT={t_name}",
                f"{DEFAULT_MODEL_KEY.upper()} Pred={p_name} ({conf_svm*100:.0f}%)",
            )
            local_thumbs.append((gt_ipn, thumb))
            if len(local_thumbs) >= 2:
                break

    return {
        "frame_logs": vid_frame_logs,
        "segment_logs": vid_segment_logs,
        "min_counts": min_counts,
        "mp_lat_sum": mp_lat_sum,
        "mp_lat_cnt": mp_lat_cnt,
        "local_thumbs": local_thumbs,
    }


def evaluate_ipn_hand_videos(
    models: dict[str, object],
    root: Path = IPN_ROOT,
    out_dir: Path = BENCHMARK_RESULTS_DIR,
    max_videos: int = 0,
    render_overlays: bool = True,
    workers: int = 0,
) -> tuple[dict, list[np.ndarray]]:
    """Run 3-tier zero-shot evaluation across all 52 IPN Hand official Test videos."""
    root = Path(root)
    video_records = load_ipn_hand_test_annotations(root)
    if max_videos > 0:
        video_records = video_records[:max_videos]

    cache_json = root / "ipn_eval_cache.json"
    cache_thumbs = root / "ipn_err_thumbs.npz"
    if cache_json.exists() and cache_thumbs.exists():
        cached = json.loads(cache_json.read_text(encoding="utf-8"))
        overlays_ok = (not render_overlays) or (
            len(cached.get("overlay_videos", [])) >= 1
            and all(Path(o["output_path"]).exists() for o in cached.get("overlay_videos", []))
        )
        if cached.get("videos_evaluated") == len(video_records) and overlays_ok:
            print(f"[IPN Hand Eval] Loaded cached evaluation ({len(video_records)} videos) from {cache_json}")
            npz = np.load(cache_thumbs, allow_pickle=False)
            thumbs = [npz["thumbs"][i] for i in range(len(npz["thumbs"]))] if "thumbs" in npz and len(npz["thumbs"]) > 0 else []
            return cached, thumbs

    frame_logs: list[dict] = []
    segment_logs: list[dict] = []
    mp_lat_sum_total = 0.0
    mp_lat_cnt_total = 0
    svm_wrong_gallery: list[np.ndarray] = []
    captured_gallery_classes = set()

    n_workers = workers if workers > 0 else min(8, max(1, (os.cpu_count() or 4) // 2))
    print(f"[IPN Hand Eval] Processing {len(video_records)} continuous test videos ({n_workers} workers) ...")

    if n_workers == 1 or len(video_records) <= 2:
        _init_ipn_video_worker()
        vid_results = [
            _evaluate_single_ipn_video_worker(rec)
            for rec in tqdm(video_records, desc="IPN Hand Videos", unit="video")
        ]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_ipn_video_worker) as pool:
            vid_results = list(
                tqdm(
                    pool.map(_evaluate_single_ipn_video_worker, video_records),
                    total=len(video_records),
                    desc="IPN Hand Videos",
                    unit="video",
                )
            )

    for vres in vid_results:
        frame_logs.extend(vres["frame_logs"])
        segment_logs.extend(vres["segment_logs"])
        mp_lat_sum_total += vres["mp_lat_sum"]
        mp_lat_cnt_total += vres["mp_lat_cnt"]
        for gt_ipn, thumb in vres["local_thumbs"]:
            if len(svm_wrong_gallery) < 6 and gt_ipn not in captured_gallery_classes:
                captured_gallery_classes.add(gt_ipn)
                svm_wrong_gallery.append(thumb)
    if len(svm_wrong_gallery) < 6:
        for vres in vid_results:
            for _, thumb in vres["local_thumbs"]:
                if len(svm_wrong_gallery) < 6:
                    svm_wrong_gallery.append(thumb)

    agg = compute_ipn_metrics_from_logs(frame_logs, segment_logs)
    min_profile_models: dict[str, dict] = {}
    for k in MODEL_KEYS:
        d0x_tot = sum(v["min_counts"][k]["d0x_total"] for v in vid_results)
        d0x_any = sum(v["min_counts"][k]["d0x_ctrl_any"] for v in vid_results)
        d0x_os = sum(v["min_counts"][k]["d0x_os_triggers"] for v in vid_results)
        d0x_sec = max(sum(v["min_counts"][k]["d0x_duration_sec"] for v in vid_results), 1e-6)
        sem_det = sum(v["min_counts"][k]["sem_det"] for v in vid_results)
        sem_hit = sum(v["min_counts"][k]["sem_ctrl_hit"] for v in vid_results)
        min_profile_models[k] = {
            "semantic_ctrl_acc_pct": round(100.0 * sem_hit / max(sem_det, 1), 2),
            "d0x_ctrl_any_active_fpr_all_frames_pct": round(100.0 * d0x_any / max(d0x_tot, 1), 2),
            "d0x_ctrl_os_triggers_count": d0x_os,
            "d0x_ctrl_os_triggers_per_min": round(d0x_os / (d0x_sec / 60.0), 2),
        }

    mean_mp_ms = float(mp_lat_sum_total / max(mp_lat_cnt_total, 1))
    # Measure single-frame ML latency accurately on 200 synthetic samples
    dummy_batch = np.zeros((200, 66), dtype=np.float64)
    for k in MODEL_KEYS:
        mod = models[k]
        x_sc = mod.scaler.transform(dummy_batch)
        m_ms = mod._measure_single_inference_ms(x_sc, n_calls=200)
        agg["models"][k]["mean_infer_ms"] = round(m_ms, 4)
        agg["models"][k]["pipeline_fps"] = round(1000.0 / max(mean_mp_ms + m_ms, 1e-6), 1)

    overlay_infos: list[dict] = []
    if render_overlays and video_records:
        selected = _select_overlay_videos(video_records, k=3)
        for idx_o, rec in enumerate(selected, start=1):
            out_mp4 = out_dir / f"overlay_sample_{idx_o}.mp4"
            print(f"[IPN Hand Overlay] Rendering {out_mp4.name} from {rec['video_name']} ...")
            overlay_infos.append(_render_overlay_video(rec, models, out_mp4))

    summary = {
        "dataset": "IPN Hand Official Test Split (52 Continuous Videos)",
        "videos_evaluated": len(video_records),
        "mediapipe_video_mean_ms": round(mean_mp_ms, 3),
        "mediapipe_video_fps": round(1000.0 / max(mean_mp_ms, 1e-6), 1),
        "overlay_videos": overlay_infos,
        "minimal_profile_models": min_profile_models,
        **agg,
    }
    cache_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if svm_wrong_gallery:
        np.savez_compressed(cache_thumbs, thumbs=np.stack(svm_wrong_gallery, axis=0))
    else:
        np.savez_compressed(cache_thumbs, thumbs=np.zeros((0, 240, 320, 3), dtype=np.uint8))
    return summary, svm_wrong_gallery


# =============================================================================
# Part C: Comparative Tables, Plots, Error Gallery & Standalone Report
# =============================================================================


def _load_holdout_baseline() -> dict[str, dict]:
    csv_path = RESULTS_DIR / "model_comparison.csv"
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    out = {}
    for _, row in df.iterrows():
        out[str(row["Model Key"]).strip().lower()] = {
            "accuracy_pct": float(row["Accuracy (%)"]),
            "cv_accuracy_pct": float(row["CV Accuracy (%)"]),
            "f1_pct": float(row["F1-Score Macro (%)"]),
        }
    return out


def _plot_sim2real_gap_chart(comp_df: pd.DataFrame, out_path: Path):
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    x = np.arange(len(comp_df))
    width = 0.19

    series = [
        ("Holdout CSV Acc (%)", "#2563eb", "Holdout CSV (Landmarks)"),
        ("HaGRID Clean-View Acc (%)", "#16a34a", "HaGRIDv2 Raw RGB (Clean View)"),
        ("HaGRID Raw RGB Acc (%)", "#d97706", "HaGRIDv2 Raw RGB (Unfiltered All)"),
        ("IPN Semantic Ctrl Acc (%)", "#dc2626", "IPN Hand Video (Semantic + Ctrl)"),
    ]
    for idx, (col, color, label) in enumerate(series):
        vals = comp_df[col].to_numpy(dtype=float)
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Model Key"], fontsize=11, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title(
        "Sim-to-Real Zero-Shot Evaluation: Holdout CSV vs HaGRIDv2 Raw RGB vs IPN Hand Video",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", framealpha=0.92)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_hagrid_confusion_matrices(hagrid_summary: dict, out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5))
    axes_flat = axes.flatten()
    row_ids = NATIVE_HAGRID_POSE_IDS + [10]
    row_labels = [
        f"{pid}: {POSE_CLASSES[pid].replace('_POSE', '').replace('_IDLE', '')[:10]}"
        for pid in row_ids
    ]
    col_labels = [f"{pid}:{POSE_CLASSES[pid].replace('_POSE', '').replace('_IDLE', '')[:6]}" for pid in POSE_CLASSES]

    for idx, key in enumerate(MODEL_KEYS):
        ax = axes_flat[idx]
        m = hagrid_summary["models"][key]
        cm_raw = m["unfiltered_raw"].get("confusion_matrix_10x11") or m["unfiltered_raw"].get("confusion_matrix_9x10")
        cm = np.array(cm_raw, dtype=float)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_pct = 100.0 * cm / row_sums

        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for r in range(cm_pct.shape[0]):
            for c in range(cm_pct.shape[1]):
                val = cm_pct[r, c]
                if val >= 1.0:
                    ax.text(
                        c,
                        r,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        color="white" if val > 55 else "black",
                        fontsize=6.3,
                        fontweight="bold" if row_ids[r] == c else "normal",
                    )
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_yticks(np.arange(cm_pct.shape[0]))
        ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(row_labels[: cm_pct.shape[0]], fontsize=7.5)
        ax.set_title(
            f"{AVAILABLE_MODELS[key]} | Raw Acc={m['unfiltered_raw']['accuracy_pct']:.2f}%",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel(f"Predicted Pose (0..{len(POSE_CLASSES)-1})")
        ax.set_ylabel("True HaGRIDv2 Class (+ no_gesture)")

    axes_flat[-1].axis("off")
    fig.suptitle(
        "HaGRIDv2 512px Unfiltered Raw RGB Test — Normalized Confusion Matrices (Row %, incl. Class 10 NO_GESTURE)",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _plot_ipn_confusion_and_fpr(ipn_summary: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 7.0), gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Left: Primary model 14 IPN classes x 11 Project Poses normalized distribution
    primary_key = DEFAULT_MODEL_KEY
    svm_dist = np.array(ipn_summary["models"][primary_key]["ipn_14x10_distribution"], dtype=float)
    row_sums = np.maximum(svm_dist.sum(axis=1, keepdims=True), 1.0)
    svm_pct = 100.0 * svm_dist / row_sums
    y_labels = [f"{lbl} ({IPN_CLASS_DESCRIPTIONS[lbl]})" for lbl in IPN_CLASS_ORDER]
    x_labels = [f"{pid}: {POSE_CLASSES[pid].replace('_POSE', '').replace('_IDLE', '')[:9]}" for pid in POSE_CLASSES]

    ax1.imshow(svm_pct, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for r in range(svm_pct.shape[0]):
        for c in range(svm_pct.shape[1]):
            val = svm_pct[r, c]
            if val >= 2.0:
                ax1.text(
                    c,
                    r,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if val > 55 else "black",
                    fontsize=6.8,
                )
    ax1.set_xticks(np.arange(len(x_labels)))
    ax1.set_yticks(np.arange(len(y_labels)))
    ax1.set_xticklabels(x_labels, rotation=38, ha="right", fontsize=8)
    ax1.set_yticklabels(y_labels, fontsize=8)
    ax1.set_title(
        f"{primary_key.upper()} Distribution Across All 14 IPN Hand Classes (Row %)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Predicted Project Pose Class")

    # Right: D0X Non-Gesture FPR (Raw ML vs Controller) & Flicker Rate reduction
    x = np.arange(len(MODEL_KEYS))
    w = 0.25
    raw_fpr = [ipn_summary["models"][k]["d0x_non_gesture_fpr"]["raw_active_fpr_among_detected_pct"] for k in MODEL_KEYS]
    ctrl_fpr = [ipn_summary["models"][k]["d0x_non_gesture_fpr"]["ctrl_any_active_fpr_all_frames_pct"] for k in MODEL_KEYS]
    flicker_red = [ipn_summary["models"][k]["temporal_stability"]["flicker_reduction_pct"] for k in MODEL_KEYS]

    b1 = ax2.bar(x - w, raw_fpr, w, label="D0X Raw ML Active FPR (%)", color="#ef4444")
    b2 = ax2.bar(x, ctrl_fpr, w, label="D0X Controller Active FPR (%)", color="#f59e0b")
    b3 = ax2.bar(x + w, flicker_red, w, label="Pointing Flicker Reduction (%)", color="#10b981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([k.upper() for k in MODEL_KEYS], fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("IPN Hand Controller Safety: D0X FPR & Flicker Reduction", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def _plot_error_gallery(
    hagrid_thumbs: list[np.ndarray],
    ipn_thumbs: list[np.ndarray],
    out_path: Path,
):
    thumbs = (hagrid_thumbs[:6] + ipn_thumbs[:6])[:12]
    if not thumbs:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No misclassified samples captured.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    rows, cols = 3, 4
    fig, axes = plt.subplots(rows, cols, figsize=(14, 9.5))
    axes_flat = axes.flatten()
    for i, ax in enumerate(axes_flat):
        if i < len(thumbs):
            ax.imshow(thumbs[i])
        ax.axis("off")
    fig.suptitle(
        "Real-World Misclassified Sample Gallery (SVM Zero-Shot: HaGRIDv2 Raw RGB & IPN Hand Video)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def _plot_before_vs_after_v1_v2(v1_summary: dict, v2_summary: dict, out_path: Path):
    """Plot 4-panel Before (v1 Overfit) vs After (v2 Anti-Overfit) comparison across all 5 ML models."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    x = np.arange(len(MODEL_KEYS))
    w = 0.34
    labels = [k.upper() for k in MODEL_KEYS]

    panels = [
        (
            axes[0, 0],
            "HaGRIDv2 Unfiltered Raw RGB Accuracy (%) ↑",
            [v1_summary["hagrid_v2_raw_rgb"]["models"][k]["unfiltered_raw"]["accuracy_pct"] for k in MODEL_KEYS],
            [v2_summary["hagrid_v2_raw_rgb"]["models"][k]["unfiltered_raw"]["accuracy_pct"] for k in MODEL_KEYS],
        ),
        (
            axes[0, 1],
            "HaGRIDv2 `no_gesture` Gated Active FPR (%) ↓",
            [v1_summary["hagrid_v2_raw_rgb"]["models"][k]["no_gesture_fpr"]["gated_active_fpr_among_detected_pct"] for k in MODEL_KEYS],
            [v2_summary["hagrid_v2_raw_rgb"]["models"][k]["no_gesture_fpr"]["gated_active_fpr_among_detected_pct"] for k in MODEL_KEYS],
        ),
        (
            axes[1, 0],
            "IPN Hand Semantic Video + Controller Acc (%) ↑",
            [v1_summary["ipn_hand_video"]["models"][k]["semantic_overlap"]["ctrl_accuracy_pct"] for k in MODEL_KEYS],
            [v2_summary["ipn_hand_video"]["models"][k]["semantic_overlap"]["ctrl_accuracy_pct"] for k in MODEL_KEYS],
        ),
        (
            axes[1, 1],
            "IPN Hand `D0X` Controller Active FPR (%) ↓",
            [v1_summary["ipn_hand_video"]["models"][k]["d0x_non_gesture_fpr"]["ctrl_any_active_fpr_all_frames_pct"] for k in MODEL_KEYS],
            [v2_summary["ipn_hand_video"]["models"][k]["d0x_non_gesture_fpr"]["ctrl_any_active_fpr_all_frames_pct"] for k in MODEL_KEYS],
        ),
    ]

    for ax, title, vals_v1, vals_v2 in panels:
        b1 = ax.bar(x - w / 2, vals_v1, w, label="Before (v1: Filtered + 10-Class)", color="#94a3b8")
        b2 = ax.bar(x + w / 2, vals_v2, w, label="After (v2: Unfiltered + 11-Class + SoftExt)", color="#2563eb")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 114)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Before (v1) vs After (v2): Eliminating Selection-Bias Overfitting & Midas Touch on Real-World Benchmarks",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def _write_markdown_report(
    summary: dict,
    comp_df: pd.DataFrame,
    out_path: Path,
    v1_baseline: Optional[dict] = None,
):
    hag = summary["hagrid_v2_raw_rgb"]
    ipn = summary["ipn_hand_video"]
    pk = DEFAULT_MODEL_KEY
    pk_upper = pk.upper()
    pk_hag = hag["models"][pk]
    pk_ipn = ipn["models"][pk]
    drift = pk_hag.get("landmark_drift_vs_gt", {})

    lines = [
        "# BÁO CÁO ĐÁNH GIÁ ZERO-SHOT TRÊN DỮ LIỆU THỰC TẾ (REAL-WORLD BENCHMARK)",
        "",
        f"> **Nguyên tắc kiểm định:** Giữ nguyên toàn bộ trọng số 5 mô hình ML (`models/*.pkl`) và mô hình MediaPipe (`models/hand_landmarker.task`), **không huấn luyện lại trên tập Test** và **không lọc trước ảnh lỗi** để đo chính xác độ tổng quát hóa ngoài thực tế. Mô hình mặc định hiện tại: **`{pk_upper}`**.",
        "",
        "---",
        "",
        "## 1. TỔNG QUAN BỘ DỮ LIỆU KIỂM THỬ",
        f"- **HaGRIDv2 512px Official Test Split (RGB tĩnh, `RunningMode.IMAGE`):** `{hag['total_images']:,}` ảnh (`{hag['gesture_images']:,}` ảnh thuộc 9 lớp gốc + `{hag['no_gesture_images']:,}` ảnh `no_gesture`), tách biệt 100% với split `train`.",
        f"- **IPN Hand Official Test Split (Video webcam 640×480 @ 30fps, `RunningMode.VIDEO`):** `{ipn['videos_evaluated']}` video liên tục từ 13 người dùng mới (`{ipn['total_frames']:,}` khung hình).",
        "",
        "---",
        "",
        "## 2. TẦNG 1 — TỶ LỆ PHÁT HIỆN BÀN TAY & HIỆU NĂNG MEDIAPIPE",
        f"- **HaGRIDv2 Raw RGB (`RunningMode.IMAGE`):** Phát hiện được `{hag['gesture_detected']:,}/{hag['gesture_images']:,}` ảnh cử chỉ (**{hag['gesture_detection_rate_pct']:.2f}%**); độ trễ TB `{hag['mediapipe_image_mean_ms']:.2f} ms/ảnh` (~`{hag['mediapipe_image_fps']:.1f} FPS`); tỷ lệ MediaPipe phát hiện tay trên ảnh `no_gesture`: **{hag['no_gesture_false_detection_rate_pct']:.2f}%**.",
        f"- **IPN Hand Video (`RunningMode.VIDEO`):** Phát hiện được `{ipn['detected_frames']:,}/{ipn['total_frames']:,}` khung hình (**{ipn['overall_detection_rate_pct']:.2f}%**); độ trễ TB `{ipn['mediapipe_video_mean_ms']:.2f} ms/frame` (~`{ipn['mediapipe_video_fps']:.1f} FPS`).",
        "",
        "---",
        "",
        "## 3. TẦNG 2 & TẦNG 3 — SO SÁNH 5 MÔ HÌNH ML & CONTROLLER (SIM-TO-REAL GAP)",
        "",
        comp_df.to_markdown(index=False),
        "",
        f"### 3.1. Phân tách nguyên nhân suy giảm trên HaGRIDv2 Raw RGB ({pk_upper})",
        f"- **Toàn tập không lọc (Unfiltered Raw, `{pk_hag['unfiltered_raw']['samples']:,}` ảnh):** `{pk_hag['unfiltered_raw']['accuracy_pct']:.2f}%` (Macro-F1: `{pk_hag['unfiltered_raw']['f1_macro_pct']:.2f}%`).",
        f"- **Nhóm góc nhìn chuẩn giải phẫu (`{pk_hag['clean_view_subset']['samples']:,}` ảnh, chiếm `{pk_hag['clean_view_subset']['share_pct']:.1f}%`):** **`{pk_hag['clean_view_subset']['accuracy_pct']:.2f}%`**.",
        f"- **Nhóm góc nghiêng nặng / che khuất / gập lửng (`{pk_hag['hard_subset']['samples']:,}` ảnh, chiếm `{pk_hag['hard_subset']['share_pct']:.1f}%`):** **`{pk_hag['hard_subset']['accuracy_pct']:.2f}%`**.",
        f"- **Nhận diện `no_gesture` vào Lớp 10 (`NO_GESTURE_IDLE`):** Recall `{pk_hag['no_gesture_fpr'].get('no_gesture_recall_pct', 0.0):.2f}%` | Gated Active FPR: `{pk_hag['no_gesture_fpr']['gated_active_fpr_among_detected_pct']:.2f}%`.",
        f"- **Sai lệch tọa độ MediaPipe so với GT (`||mp - gt|| / L_palm`):** Ca đoán đúng = `{drift.get('mean_norm_l2_correct')}` | Ca đoán sai = `{drift.get('mean_norm_l2_wrong')}`.",
        "",
        "### 3.2. Hiệu quả ổn định hóa & chống chạm nhầm (Anti-Midas-Touch) trên IPN Hand",
        f"- **Lớp trùng ngữ nghĩa (`B0A -> POINT`, `B0B -> TWO_FINGER_SCROLL`, `G10/G11 -> ZOOM_L`):**",
        f"  - {pk_upper} Per-frame Raw: `{pk_ipn['semantic_overlap']['raw_accuracy_pct']:.2f}%` | Sau Controller (`CONFIRM_FRAMES=3` + `MIN_ML_CONFIDENCE=0.60`): `{pk_ipn['semantic_overlap']['ctrl_accuracy_pct']:.2f}%`.",
        f"  - Độ rung chuyển nhãn (*Flicker Rate*) khi trỏ (`B0A`/`B0B`) giảm **{pk_ipn['temporal_stability']['flicker_reduction_pct']:.2f}%** (`{pk_ipn['temporal_stability']['raw_switches_per_sec']:.2f}` -> `{pk_ipn['temporal_stability']['ctrl_switches_per_sec']:.2f}` lần/giây).",
        f"- **Trên đoạn không cử chỉ (`D0X`):**",
        f"  - Tỷ lệ dự đoán sang lệnh hoạt động thô (Raw ML): `{pk_ipn['d0x_non_gesture_fpr']['raw_active_fpr_among_detected_pct']:.2f}%` -> Sau Confidence Gate: `{pk_ipn['d0x_non_gesture_fpr']['gated_active_fpr_among_detected_pct']:.2f}%`.",
        f"  - Tỷ lệ kích hoạt hành động Controller trên toàn bộ khung `D0X`: `{pk_ipn['d0x_non_gesture_fpr']['ctrl_any_active_fpr_all_frames_pct']:.2f}%` (lệnh OS rời rạc nhầm: `{pk_ipn['d0x_non_gesture_fpr']['ctrl_os_triggers_per_min']:.2f}` lần/phút).",
    ]

    if v1_baseline is not None:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. SO SÁNH BEFORE (v1 OVERFIT) VS AFTER (v2 ANTI-OVERFIT)",
                "",
                "| Mô hình | HaGRID Raw (v1 → v2) | HaGRID Hard (v1 → v2) | `no_gesture` FPR (v1 → v2) | IPN Semantic Ctrl (v1 → v2) | IPN `D0X` Ctrl FPR (v1 → v2) |",
                "| :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k in MODEL_KEYS:
            v1h = v1_baseline["hagrid_v2_raw_rgb"]["models"][k]
            v2h = hag["models"][k]
            v1i = v1_baseline["ipn_hand_video"]["models"][k]
            v2i = ipn["models"][k]
            lines.append(
                f"| **{k.upper()}** | "
                f"{v1h['unfiltered_raw']['accuracy_pct']:.2f}% → **{v2h['unfiltered_raw']['accuracy_pct']:.2f}%** | "
                f"{v1h['hard_subset']['accuracy_pct']:.2f}% → **{v2h['hard_subset']['accuracy_pct']:.2f}%** | "
                f"{v1h['no_gesture_fpr']['gated_active_fpr_among_detected_pct']:.2f}% → **{v2h['no_gesture_fpr']['gated_active_fpr_among_detected_pct']:.2f}%** | "
                f"{v1i['semantic_overlap']['ctrl_accuracy_pct']:.2f}% → **{v2i['semantic_overlap']['ctrl_accuracy_pct']:.2f}%** | "
                f"{v1i['d0x_non_gesture_fpr']['ctrl_any_active_fpr_all_frames_pct']:.2f}% → **{v2i['d0x_non_gesture_fpr']['ctrl_any_active_fpr_all_frames_pct']:.2f}%** |"
            )

    min_prof = ipn.get("minimal_profile_models") or {}
    v2_pre_path = BENCHMARK_RESULTS_DIR / "benchmark_summary_v2_pre_guards.json"
    v2_pre = json.loads(v2_pre_path.read_text(encoding="utf-8")) if v2_pre_path.exists() else None
    if min_prof:
        lines.extend(
            [
                "",
                "### 4.1. Hiệu quả Controller Safeguards v2.1 (Wrist-Velocity Gate + Geometric Pinch Guard + Minimal Profile) trên IPN Hand",
                "",
                "| Mô hình | v2 Pre-Guards `D0X` FPR | v2.1 Full + Guards `D0X` FPR | v2.1 Minimal + Guards `D0X` FPR | OS Triggers/phút (v2 → Full → Minimal) |",
                "| :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k in MODEL_KEYS:
            cur_d = ipn["models"][k]["d0x_non_gesture_fpr"]
            min_d = min_prof.get(k, {})
            pre_d = (v2_pre or {}).get("ipn_hand_video", {}).get("models", {}).get(k, {}).get("d0x_non_gesture_fpr", {})
            pre_fpr = f"{pre_d['ctrl_any_active_fpr_all_frames_pct']:.2f}%" if pre_d else "N/A"
            pre_os = f"{pre_d['ctrl_os_triggers_per_min']:.2f}" if pre_d else "N/A"
            lines.append(
                f"| **{k.upper()}** | {pre_fpr} | **{cur_d['ctrl_any_active_fpr_all_frames_pct']:.2f}%** | "
                f"**{min_d.get('d0x_ctrl_any_active_fpr_all_frames_pct', 0.0):.2f}%** | "
                f"`{pre_os}` → `{cur_d['ctrl_os_triggers_per_min']:.2f}` → **`{min_d.get('d0x_ctrl_os_triggers_per_min', 0.0):.2f}`** |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. MINH CHỨNG TRỰC QUAN",
            "- Biểu đồ Sim-to-Real Gap: `sim2real_gap_chart.png`",
            "- Biểu đồ Before (v1) vs After (v2): `before_vs_after_v1_v2.png`",
            "- Ma trận nhầm lẫn 5 mô hình trên HaGRIDv2 Raw RGB: `hagrid_raw_confusion_matrices.png`",
            "- Phân bố 14 lớp IPN Hand & FPR / Flicker: `ipn_hand_confusion_and_fpr.png`",
            "- Gallery 12 mẫu dự đoán sai thực tế: `error_gallery.png`",
            "- 3 Video Overlay kiểm chứng trực tiếp: `overlay_sample_1.mp4`, `overlay_sample_2.mp4`, `overlay_sample_3.mp4`",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_real_world_benchmark(
    download: bool = True,
    hagrid_max_per_class: int = 0,
    ipn_max_videos: int = 0,
    workers: int = 0,
    render_overlays: bool = True,
    out_dir: Path = BENCHMARK_RESULTS_DIR,
    stage: str = "all",
) -> dict:
    """Execute the full zero-shot real-world benchmark across HaGRIDv2 Raw RGB & IPN Hand Video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if download:
        if stage in ("all", "ipn-only"):
            download_ipn_hand_test(IPN_ROOT)
        if stage in ("all", "hagrid-only"):
            download_hagrid_v2_512_test(HAGRID_TEST_ROOT, max_per_class=hagrid_max_per_class)

    models = load_pretrained_models()

    if stage == "ipn-only":
        ipn_summary, _ = evaluate_ipn_hand_videos(
            models,
            root=IPN_ROOT,
            out_dir=out_dir,
            max_videos=ipn_max_videos,
            render_overlays=render_overlays,
        )
        return {"ipn_hand_video": ipn_summary}

    if stage == "hagrid-only":
        hagrid_summary, _ = evaluate_hagrid_raw_rgb(models, root=HAGRID_TEST_ROOT, workers=workers)
        return {"hagrid_v2_raw_rgb": hagrid_summary}

    holdout_baseline = _load_holdout_baseline()

    hagrid_summary, hagrid_err_thumbs = evaluate_hagrid_raw_rgb(models, root=HAGRID_TEST_ROOT, workers=workers)
    ipn_summary, ipn_err_thumbs = evaluate_ipn_hand_videos(
        models,
        root=IPN_ROOT,
        out_dir=out_dir,
        max_videos=ipn_max_videos,
        render_overlays=render_overlays,
    )

    comp_rows = []
    for key in MODEL_KEYS:
        base_acc = holdout_baseline.get(key, {}).get("accuracy_pct", 0.0)
        h_raw = hagrid_summary["models"][key]["unfiltered_raw"]
        h_clean = hagrid_summary["models"][key]["clean_view_subset"]
        h_ng = hagrid_summary["models"][key]["no_gesture_fpr"]
        i_sem = ipn_summary["models"][key]["semantic_overlap"]
        i_d0x = ipn_summary["models"][key]["d0x_non_gesture_fpr"]
        i_stab = ipn_summary["models"][key]["temporal_stability"]

        comp_rows.append(
            {
                "Model Key": key.upper(),
                "Holdout CSV Acc (%)": round(base_acc, 2),
                "HaGRID Raw RGB Acc (%)": h_raw["accuracy_pct"],
                "HaGRID Raw F1 (%)": h_raw["f1_macro_pct"],
                "HaGRID Clean-View Acc (%)": h_clean["accuracy_pct"],
                "HaGRID Sim2Real Gap (%)": round(base_acc - h_raw["accuracy_pct"], 2),
                "HaGRID no_gesture Gated FPR (%)": h_ng["gated_active_fpr_among_detected_pct"],
                "IPN Semantic Raw Acc (%)": i_sem["raw_accuracy_pct"],
                "IPN Semantic Ctrl Acc (%)": i_sem["ctrl_accuracy_pct"],
                "IPN D0X Raw FPR (%)": i_d0x["raw_active_fpr_among_detected_pct"],
                "IPN D0X Ctrl Active FPR (%)": i_d0x["ctrl_any_active_fpr_all_frames_pct"],
                "IPN Flicker Reduction (%)": i_stab["flicker_reduction_pct"],
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_csv = out_dir / "model_sim2real_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    summary = {
        "holdout_csv_baseline": holdout_baseline,
        "hagrid_v2_raw_rgb": hagrid_summary,
        "ipn_hand_video": ipn_summary,
    }
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_sim2real_gap_chart(comp_df, out_dir / "sim2real_gap_chart.png")
    _plot_hagrid_confusion_matrices(hagrid_summary, out_dir / "hagrid_raw_confusion_matrices.png")
    _plot_ipn_confusion_and_fpr(ipn_summary, out_dir / "ipn_hand_confusion_and_fpr.png")
    _plot_error_gallery(hagrid_err_thumbs, ipn_err_thumbs, out_dir / "error_gallery.png")

    v1_path = out_dir / "benchmark_summary_v1_baseline.json"
    v1_baseline = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else None
    if v1_baseline is not None:
        _plot_before_vs_after_v1_v2(v1_baseline, summary, out_dir / "before_vs_after_v1_v2.png")

    _write_markdown_report(summary, comp_df, out_dir / "REAL_WORLD_BENCHMARK_REPORT.md", v1_baseline=v1_baseline)

    print("\n" + "=" * 88)
    print("ZERO-SHOT REAL-WORLD BENCHMARK SUMMARY")
    print("=" * 88)
    print(comp_df.to_string(index=False))
    print(f"\n[Saved] All outputs written to {out_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Zero-Shot Real-World Benchmark (IPN Hand + HaGRIDv2 Raw RGB)")
    parser.add_argument("--no-download", action="store_true", help="Skip dataset download and use local cache only")
    parser.add_argument("--hagrid-max-per-class", type=int, default=0, help="Cap test images per HaGRID class (0=all)")
    parser.add_argument("--ipn-max-videos", type=int, default=0, help="Cap IPN Hand test videos (0=all 52)")
    parser.add_argument("--workers", type=int, default=0, help="MediaPipe IMAGE worker processes (0=auto)")
    parser.add_argument("--no-overlays", action="store_true", help="Skip rendering 3 overlay MP4 videos")
    parser.add_argument(
        "--stage",
        choices=["all", "ipn-only", "hagrid-only"],
        default="all",
        help="Run only IPN Hand, only HaGRIDv2, or full combined benchmark",
    )
    args = parser.parse_args()

    run_real_world_benchmark(
        download=not args.no_download,
        hagrid_max_per_class=args.hagrid_max_per_class,
        ipn_max_videos=args.ipn_max_videos,
        workers=args.workers,
        render_overlays=not args.no_overlays,
        stage=args.stage,
    )


if __name__ == "__main__":
    main()
