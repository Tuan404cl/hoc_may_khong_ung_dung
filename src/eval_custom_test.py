"""
Independent CLI Evaluator for Custom Webcam-Recorded Test Sets.

Evaluates:
1. Pose clips (10 POSE_CLASSES): all 5 pre-trained ML models (KNN, DT, NB, LR, SVM)
   — Frame Accuracy, Macro-F1, Clip Majority-Vote Accuracy, Mean Confidence,
   Hand Detection Rate, Latency (ms/frame), Per-Class Recall, and 10x10 Confusion Matrix.
2. NO_GESTURE clips (pose_id == -1): Hand False Detection Rate, Raw Active Rate,
   Confidence-Gated Active Rate, and Controller OS Trigger Rate.
3. Action OS clips (25 controller actions): VirtualMouseController(dry_run=True) driven
   with a simulated video-FPS clock (`frame_idx / clip_fps`) — Hit Rate, Spurious Trigger Rate,
   and Time-to-Trigger (s).

Outputs tables to terminal plus `metrics.json`, `clip_predictions.csv`, `summary.md`,
charts, and optional HUD overlays for failed clips under `results/custom_test_eval/<session>/`.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time
from typing import Callable, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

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
from src.demo_recorder import render_hud_frame
from src.eval_real_world_benchmark import DISCRETE_OS_TRIGGER_ACTIONS, load_pretrained_models
from src.features import extract_features
from src.floating_ui import build_debug_telemetry
from src.hand_tracker import MediaPipeHandTracker
from src.test_dataset_io import TestSessionManifest, get_label_spec

DEFAULT_EVAL_OUTPUT_DIR: Path = RESULTS_DIR / "custom_test_eval"
MODEL_KEYS: list[str] = list(AVAILABLE_MODELS.keys())


def _default_tracker_factory() -> MediaPipeHandTracker:
    return MediaPipeHandTracker(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )


def _extract_clip_landmarks(
    video_path: Path,
    clip_fps_hint: float,
    tracker_factory: Callable[[], object],
) -> tuple[list[Optional[list[tuple[float, float]]]], float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open clip video: {video_path}")

    cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = float(clip_fps_hint) if clip_fps_hint and clip_fps_hint > 1.0 else (cap_fps if cap_fps > 1.0 else 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    tracker = tracker_factory()
    landmarks_seq: list[Optional[list[tuple[float, float]]]] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            lms, _ = tracker.detect(frame, draw=False)
            landmarks_seq.append(lms)
    finally:
        tracker.close()
        cap.release()

    return landmarks_seq, fps, w, h


def _predict_sequence_all_models(
    landmarks_seq: list[Optional[list[tuple[float, float]]]],
    models: dict[str, object],
) -> tuple[dict[str, dict[str, list]], float]:
    """Run batch prediction across all 5 ML models on detected frames in a sequence."""
    n = len(landmarks_seq)
    det_indices = [i for i, lms in enumerate(landmarks_seq) if lms is not None]
    out: dict[str, dict[str, list]] = {
        k: {"preds": [None] * n, "confs": [0.0] * n, "ms_per_frame": 0.0} for k in MODEL_KEYS
    }
    if not det_indices:
        return out, 0.0

    X_feat = np.asarray([extract_features(landmarks_seq[i]) for i in det_indices], dtype=np.float32)
    for k in MODEL_KEYS:
        mod = models[k]
        X_scaled = mod.scaler.transform(X_feat)
        t0 = time.perf_counter()
        preds = np.asarray(mod.model.predict(X_scaled), dtype=int)
        probs = mod._predict_probs_batch(X_scaled)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        confs = probs[np.arange(len(det_indices)), np.clip(preds, 0, probs.shape[1] - 1)]

        out[k]["ms_per_frame"] = elapsed_ms / max(len(det_indices), 1)
        for pos, f_idx in enumerate(det_indices):
            out[k]["preds"][f_idx] = int(preds[pos])
            out[k]["confs"][f_idx] = float(confs[pos])

    return out, len(det_indices) / max(n, 1)


def evaluate_pose_clips(
    clips: list[dict],
    session_dir: Path,
    models: dict[str, object],
    tracker_factory: Optional[Callable[[], object]] = None,
) -> dict:
    """Evaluate all Pose clips (0..9 across 5 ML models) and NO_GESTURE clips (-1 FPR)."""
    factory = tracker_factory or _default_tracker_factory
    manifest_dir = Path(session_dir)

    gesture_y_true: list[int] = []
    gesture_preds: dict[str, list[int]] = {k: [] for k in MODEL_KEYS}
    gesture_confs: dict[str, list[float]] = {k: [] for k in MODEL_KEYS}
    gesture_latencies: dict[str, list[float]] = {k: [] for k in MODEL_KEYS}
    gesture_total_frames = 0
    gesture_detected_frames = 0

    ng_total_frames = 0
    ng_detected_frames = 0
    ng_raw_active: dict[str, int] = {k: 0 for k in MODEL_KEYS}
    ng_gated_active: dict[str, int] = {k: 0 for k in MODEL_KEYS}
    ng_os_triggers: dict[str, int] = {k: 0 for k in MODEL_KEYS}

    per_clip: list[dict] = []
    gesture_clip_count = 0
    no_gesture_clip_count = 0

    for clip in clips:
        rel = Path(clip["video_relpath"])
        vpath = rel if rel.is_absolute() else (manifest_dir / rel)
        lms_seq, fps, w, h = _extract_clip_landmarks(vpath, float(clip.get("fps") or 0.0), factory)
        seq_preds, det_rate = _predict_sequence_all_models(lms_seq, models)

        gt_pose_id = int(clip["pose_id"])
        n_frames = len(lms_seq)
        n_det = sum(1 for lms in lms_seq if lms is not None)

        if gt_pose_id == -1:
            no_gesture_clip_count += 1
            ng_total_frames += n_frames
            ng_detected_frames += n_det
            clip_models = {}
            for k in MODEL_KEYS:
                clock = {"t": 0.0}
                ctrl = VirtualMouseController(
                    camera_width=w,
                    camera_height=h,
                    dry_run=True,
                    time_fn=lambda c=clock: c["t"],
                )
                raw_act = 0
                gated_act = 0
                os_trig = 0
                for idx, lms in enumerate(lms_seq):
                    clock["t"] = idx / fps
                    pid = seq_preds[k]["preds"][idx]
                    conf = seq_preds[k]["confs"][idx]
                    if pid is not None and pid not in IDLE_POSE_IDS:
                        raw_act += 1
                        if conf >= MIN_ML_CONFIDENCE:
                            gated_act += 1
                    res = ctrl.process_frame(pid, lms, conf)
                    if res["action"] in DISCRETE_OS_TRIGGER_ACTIONS:
                        os_trig += 1
                ng_raw_active[k] += raw_act
                ng_gated_active[k] += gated_act
                ng_os_triggers[k] += os_trig
                clip_models[k] = {
                    "raw_active_frames": raw_act,
                    "gated_active_frames": gated_act,
                    "os_trigger_frames": os_trig,
                }
            per_clip.append(
                {
                    "clip_id": clip["clip_id"],
                    "label_type": "pose",
                    "label_key": clip["label_key"],
                    "pose_id": gt_pose_id,
                    "n_frames": n_frames,
                    "detected_frames": n_det,
                    "detection_rate_pct": round(det_rate * 100.0, 2),
                    "models": clip_models,
                    "svm_correct": ng_os_triggers[DEFAULT_MODEL_KEY] == 0 and ng_gated_active[DEFAULT_MODEL_KEY] == 0,
                }
            )
            continue

        gesture_clip_count += 1
        gesture_total_frames += n_frames
        gesture_detected_frames += n_det
        clip_models = {}
        for k in MODEL_KEYS:
            valid_preds = [p for p in seq_preds[k]["preds"] if p is not None]
            valid_confs = [c for p, c in zip(seq_preds[k]["preds"], seq_preds[k]["confs"]) if p is not None]
            if valid_preds:
                gesture_y_true.extend([gt_pose_id] * len(valid_preds)) if k == MODEL_KEYS[0] else None
                gesture_preds[k].extend(valid_preds)
                gesture_confs[k].extend(valid_confs)
                gesture_latencies[k].append(seq_preds[k]["ms_per_frame"])
                maj_pose_id = Counter(valid_preds).most_common(1)[0][0]
                maj_correct = maj_pose_id == gt_pose_id
                frame_acc = sum(1 for p in valid_preds if p == gt_pose_id) / len(valid_preds)
                mean_conf = float(np.mean(valid_confs))
            else:
                maj_pose_id = None
                maj_correct = False
                frame_acc = 0.0
                mean_conf = 0.0

            clip_models[k] = {
                "majority_pose_id": maj_pose_id,
                "majority_pose_name": POSE_CLASSES[maj_pose_id] if maj_pose_id is not None else "NO_HAND",
                "majority_correct": maj_correct,
                "frame_accuracy_pct": round(frame_acc * 100.0, 2),
                "mean_confidence": round(mean_conf, 4),
            }

        per_clip.append(
            {
                "clip_id": clip["clip_id"],
                "label_type": "pose",
                "label_key": clip["label_key"],
                "pose_id": gt_pose_id,
                "n_frames": n_frames,
                "detected_frames": n_det,
                "detection_rate_pct": round(det_rate * 100.0, 2),
                "models": clip_models,
                "svm_correct": clip_models[DEFAULT_MODEL_KEY]["majority_correct"],
            }
        )

    present_classes = sorted(set(gesture_y_true))
    gesture_clips_only = [c for c in per_clip if c["pose_id"] >= 0]
    models_summary: dict[str, dict] = {}
    det_rate_overall = 100.0 * gesture_detected_frames / max(gesture_total_frames, 1)

    for k in MODEL_KEYS:
        yp = gesture_preds[k]
        if gesture_y_true and yp:
            frame_acc = float(accuracy_score(gesture_y_true, yp)) * 100.0
            macro_f1 = float(f1_score(gesture_y_true, yp, labels=present_classes, average="macro", zero_division=0)) * 100.0
            cm = confusion_matrix(gesture_y_true, yp, labels=list(range(len(POSE_CLASSES)))).tolist()
            mean_conf = float(np.mean(gesture_confs[k])) * 100.0
        else:
            frame_acc = 0.0
            macro_f1 = 0.0
            cm = np.zeros((len(POSE_CLASSES), len(POSE_CLASSES)), dtype=int).tolist()
            mean_conf = 0.0

        maj_hits = sum(1 for c in gesture_clips_only if c["models"][k]["majority_correct"])
        maj_acc = 100.0 * maj_hits / max(len(gesture_clips_only), 1)
        mean_lat = float(np.mean(gesture_latencies[k])) if gesture_latencies[k] else 0.0

        per_class_recall = {}
        for pid in present_classes:
            cls_total = sum(1 for y in gesture_y_true if y == pid)
            cls_hit = sum(1 for yt, ypred in zip(gesture_y_true, yp) if yt == pid and ypred == pid)
            per_class_recall[POSE_CLASSES[pid]] = round(100.0 * cls_hit / max(cls_total, 1), 2)

        models_summary[k] = {
            "model_name": AVAILABLE_MODELS[k],
            "frame_accuracy_pct": round(frame_acc, 2),
            "macro_f1_pct": round(macro_f1, 2),
            "clip_majority_accuracy_pct": round(maj_acc, 2),
            "mean_confidence_pct": round(mean_conf, 2),
            "hand_detection_rate_pct": round(det_rate_overall, 2),
            "mean_ml_ms_per_frame": round(mean_lat, 3),
            "per_class_recall_pct": per_class_recall,
            "confusion_matrix": cm,
        }

    no_gesture_summary = {
        "clip_count": no_gesture_clip_count,
        "total_frames": ng_total_frames,
        "detected_frames": ng_detected_frames,
        "hand_false_detection_rate_pct": round(100.0 * ng_detected_frames / max(ng_total_frames, 1), 2),
        "by_model": {
            k: {
                "raw_active_rate_pct": round(100.0 * ng_raw_active[k] / max(ng_total_frames, 1), 2),
                "gated_active_rate_pct": round(100.0 * ng_gated_active[k] / max(ng_total_frames, 1), 2),
                "os_trigger_rate_pct": round(100.0 * ng_os_triggers[k] / max(ng_total_frames, 1), 2),
                "os_trigger_count": ng_os_triggers[k],
            }
            for k in MODEL_KEYS
        },
    }

    return {
        "gesture_clip_count": gesture_clip_count,
        "gesture_total_frames": gesture_total_frames,
        "gesture_detected_frames": gesture_detected_frames,
        "present_pose_ids": present_classes,
        "models": models_summary,
        "no_gesture": no_gesture_summary,
        "per_clip": per_clip,
    }


def evaluate_action_clips(
    clips: list[dict],
    session_dir: Path,
    models: dict[str, object],
    model_keys: list[str],
    tracker_factory: Optional[Callable[[], object]] = None,
) -> dict:
    """Evaluate OS Action clips end-to-end through VirtualMouseController using video-FPS time."""
    factory = tracker_factory or _default_tracker_factory
    manifest_dir = Path(session_dir)

    cached_clips: list[tuple[dict, list, float, int, int, dict]] = []
    for clip in clips:
        rel = Path(clip["video_relpath"])
        vpath = rel if rel.is_absolute() else (manifest_dir / rel)
        lms_seq, fps, w, h = _extract_clip_landmarks(vpath, float(clip.get("fps") or 0.0), factory)
        seq_preds, _ = _predict_sequence_all_models(lms_seq, models)
        cached_clips.append((clip, lms_seq, fps, w, h, seq_preds))

    by_model: dict[str, dict] = {}
    for mkey in model_keys:
        per_clip_rows: list[dict] = []
        per_action_stats: dict[str, dict] = {}

        for clip, lms_seq, fps, w, h, seq_preds in cached_clips:
            spec = get_label_spec("action", clip["label_key"])
            expected = set(spec.expected_controller_actions)
            clock = {"t": 0.0}
            ctrl = VirtualMouseController(
                camera_width=w,
                camera_height=h,
                dry_run=True,
                time_fn=lambda c=clock: c["t"],
            )

            emitted_counts: Counter = Counter()
            first_hit_sec: Optional[float] = None
            spurious_counts: Counter = Counter()

            for idx, lms in enumerate(lms_seq):
                t_sec = idx / fps
                clock["t"] = t_sec
                pid = seq_preds[mkey]["preds"][idx]
                conf = seq_preds[mkey]["confs"][idx]
                out = ctrl.process_frame(pid, lms, conf)
                act = str(out["action"])
                emitted_counts[act] += 1

                if first_hit_sec is None and act in expected:
                    first_hit_sec = t_sec
                if act in DISCRETE_OS_TRIGGER_ACTIONS and act not in expected:
                    spurious_counts[act] += 1

            if spec.label_key == "DRAG_DROP":
                hit = emitted_counts.get("DRAG_START", 0) > 0
            elif spec.label_key == "CLUTCH_IDLE":
                hit = emitted_counts.get("CLUTCH_IDLE", 0) > 0 and sum(spurious_counts.values()) == 0
            else:
                hit = any(emitted_counts.get(a, 0) > 0 for a in expected)

            n_frames = len(lms_seq)
            n_det = sum(1 for lms in lms_seq if lms is not None)
            row = {
                "clip_id": clip["clip_id"],
                "label_type": "action",
                "label_key": spec.label_key,
                "expected_actions": sorted(expected),
                "hit": bool(hit),
                "spurious_trigger_count": int(sum(spurious_counts.values())),
                "spurious_actions": dict(spurious_counts),
                "time_to_trigger_sec": round(first_hit_sec, 3) if first_hit_sec is not None else None,
                "n_frames": n_frames,
                "detected_frames": n_det,
                "detection_rate_pct": round(100.0 * n_det / max(n_frames, 1), 2),
                "emitted_actions": dict(emitted_counts),
                "drag_released": emitted_counts.get("DRAG_RELEASE", 0) > 0,
            }
            per_clip_rows.append(row)

            st = per_action_stats.setdefault(
                spec.label_key,
                {"total": 0, "hits": 0, "spurious_clips": 0, "ttt_values": []},
            )
            st["total"] += 1
            if hit:
                st["hits"] += 1
            if row["spurious_trigger_count"] > 0:
                st["spurious_clips"] += 1
            if row["time_to_trigger_sec"] is not None:
                st["ttt_values"].append(row["time_to_trigger_sec"])

        per_action_summary = {}
        for act_key, st in per_action_stats.items():
            per_action_summary[act_key] = {
                "total_clips": st["total"],
                "hits": st["hits"],
                "hit_rate_pct": round(100.0 * st["hits"] / max(st["total"], 1), 2),
                "spurious_clip_rate_pct": round(100.0 * st["spurious_clips"] / max(st["total"], 1), 2),
                "mean_time_to_trigger_sec": round(float(np.mean(st["ttt_values"])), 3) if st["ttt_values"] else None,
            }

        total_clips = len(per_clip_rows)
        total_hits = sum(1 for r in per_clip_rows if r["hit"])
        spurious_clips = sum(1 for r in per_clip_rows if r["spurious_trigger_count"] > 0)
        all_ttt = [r["time_to_trigger_sec"] for r in per_clip_rows if r["time_to_trigger_sec"] is not None]

        by_model[mkey] = {
            "model_name": AVAILABLE_MODELS[mkey],
            "total_clips": total_clips,
            "total_hits": total_hits,
            "overall_hit_rate_pct": round(100.0 * total_hits / max(total_clips, 1), 2),
            "spurious_clip_rate_pct": round(100.0 * spurious_clips / max(total_clips, 1), 2),
            "mean_time_to_trigger_sec": round(float(np.mean(all_ttt)), 3) if all_ttt else None,
            "per_action": per_action_summary,
            "per_clip": per_clip_rows,
        }

    return {
        "action_clip_count": len(clips),
        "by_model": by_model,
    }


def export_failed_overlays(
    failed_clips: list[dict],
    session_dir: Path,
    output_dir: Path,
    models: dict[str, object],
    model_key: str = DEFAULT_MODEL_KEY,
    tracker_factory: Optional[Callable[[], object]] = None,
) -> list[str]:
    """Render diagnostic HUD overlay MP4 videos for failed clips."""
    if not failed_clips:
        return []
    factory = tracker_factory or _default_tracker_factory
    overlays_dir = Path(output_dir) / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[str] = []

    for clip in failed_clips:
        rel = Path(clip["video_relpath"])
        vpath = rel if rel.is_absolute() else (Path(session_dir) / rel)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue

        cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = float(clip.get("fps") or cap_fps or 25.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        out_mp4 = overlays_dir / f"{clip['clip_id']}_{clip['label_key']}_failed.mp4"
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        tracker = factory()
        clock = {"t": 0.0}
        ctrl = VirtualMouseController(
            camera_width=w,
            camera_height=h,
            dry_run=True,
            time_fn=lambda c=clock: c["t"],
        )

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                clock["t"] = frame_idx / fps
                lms, _ = tracker.detect(frame, draw=False)
                arena_preds: dict[str, dict] = {}
                pid = None
                conf = 0.0
                if lms is not None:
                    feats = extract_features(lms)
                    for mk, m in models.items():
                        mpid, mconf = m.predict_pose(feats)
                        arena_preds[mk] = {"pose_id": mpid, "confidence": mconf}
                    pid = arena_preds[model_key]["pose_id"]
                    conf = arena_preds[model_key]["confidence"]

                info = ctrl.process_frame(pid, lms, conf)
                info["model_key"] = model_key.upper()
                info["model_name"] = AVAILABLE_MODELS[model_key]
                info["confidence"] = conf
                telemetry = build_debug_telemetry(lms, info, fps=fps)
                rendered = render_hud_frame(frame, lms, info=info, telemetry=telemetry, arena_preds=arena_preds, fps=fps)
                cv2.putText(
                    rendered,
                    f"GT: {clip['label_type'].upper()}={clip['label_key']} [FAILED]",
                    (12, 92),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (80, 80, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(rendered)
                frame_idx += 1
        finally:
            tracker.close()
            cap.release()
            writer.release()

        if out_mp4.exists():
            written_paths.append(str(out_mp4))
    return written_paths


def _plot_pose_confusion_matrices(pose_eval: dict, out_png: Path) -> Optional[Path]:
    if pose_eval.get("gesture_clip_count", 0) == 0 or not pose_eval.get("present_pose_ids"):
        return None
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.4), dpi=130)
    short_labels = [POSE_CLASSES[i].replace("_POSE", "")[:6] for i in range(len(POSE_CLASSES))]
    for ax, k in zip(axes, MODEL_KEYS):
        m = pose_eval["models"][k]
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(f"{k.upper()} ({m['frame_accuracy_pct']:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(short_labels)))
        ax.set_yticks(range(len(short_labels)))
        ax.set_xticklabels(short_labels, rotation=65, fontsize=6.5)
        ax.set_yticklabels(short_labels, fontsize=6.5)
    fig.suptitle("Custom Test Set — 5-Model Pose Confusion Matrices", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _plot_action_hit_rates(action_eval: dict, primary_model: str, out_png: Path) -> Optional[Path]:
    mdata = action_eval.get("by_model", {}).get(primary_model)
    if not mdata or not mdata.get("per_action"):
        return None
    items = sorted(mdata["per_action"].items(), key=lambda kv: kv[1]["hit_rate_pct"])
    names = [k for k, _ in items]
    rates = [v["hit_rate_pct"] for _, v in items]

    fig_h = max(3.5, 0.36 * len(names) + 1.2)
    fig, ax = plt.subplots(figsize=(9, fig_h), dpi=130)
    colors = ["#22c55e" if r >= 80.0 else ("#f59e0b" if r >= 40.0 else "#ef4444") for r in rates]
    ax.barh(names, rates, color=colors)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Trigger Hit Rate (%)")
    ax.set_title(f"Custom Test Set — OS Action Hit Rate ({primary_model.upper()})", fontweight="bold")
    for idx, r in enumerate(rates):
        ax.text(min(r + 1.5, 101), idx, f"{r:.0f}%", va="center", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _plot_action_models_comparison(action_eval: dict, out_png: Path) -> Optional[Path]:
    by_model = action_eval.get("by_model", {})
    if len(by_model) <= 1:
        return None
    keys = [k for k in MODEL_KEYS if k in by_model]
    if not keys:
        keys = list(by_model.keys())
    labels = [k.upper() for k in keys]
    hit_rates = [by_model[k]["overall_hit_rate_pct"] for k in keys]
    spurious_rates = [by_model[k]["spurious_clip_rate_pct"] for k in keys]

    x = np.arange(len(keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=130)
    b1 = ax.bar(x - width / 2, hit_rates, width, label="Overall Hit Rate (%)", color="#22c55e")
    b2 = ax.bar(x + width / 2, spurious_rates, width, label="Spurious Clip Rate (%)", color="#f59e0b")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Custom Test Set — 5-Model End-to-End OS Action Comparison", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _write_clip_predictions_csv(pose_eval: dict, action_eval: dict, primary_model: str, out_csv: Path) -> Path:
    fieldnames = [
        "clip_id",
        "label_type",
        "label_key",
        "n_frames",
        "detected_frames",
        "detection_rate_pct",
        "primary_model",
        "passed",
        "prediction_detail",
        "time_to_trigger_sec",
        "spurious_trigger_count",
    ]
    rows: list[dict] = []
    for c in pose_eval.get("per_clip", []):
        if c["pose_id"] == -1:
            detail = f"os_triggers={c['models'][primary_model]['os_trigger_frames']}"
            passed = c["svm_correct"] if primary_model == "svm" else (c["models"][primary_model]["os_trigger_frames"] == 0)
        else:
            m = c["models"][primary_model]
            detail = f"maj={m['majority_pose_name']} ({m['frame_accuracy_pct']:.1f}%)"
            passed = m["majority_correct"]
        rows.append(
            {
                "clip_id": c["clip_id"],
                "label_type": "pose",
                "label_key": c["label_key"],
                "n_frames": c["n_frames"],
                "detected_frames": c["detected_frames"],
                "detection_rate_pct": c["detection_rate_pct"],
                "primary_model": primary_model,
                "passed": passed,
                "prediction_detail": detail,
                "time_to_trigger_sec": "",
                "spurious_trigger_count": "",
            }
        )

    act_m = action_eval.get("by_model", {}).get(primary_model, {})
    for c in act_m.get("per_clip", []):
        rows.append(
            {
                "clip_id": c["clip_id"],
                "label_type": "action",
                "label_key": c["label_key"],
                "n_frames": c["n_frames"],
                "detected_frames": c["detected_frames"],
                "detection_rate_pct": c["detection_rate_pct"],
                "primary_model": primary_model,
                "passed": c["hit"],
                "prediction_detail": json.dumps(c["emitted_actions"], ensure_ascii=False),
                "time_to_trigger_sec": c["time_to_trigger_sec"] if c["time_to_trigger_sec"] is not None else "",
                "spurious_trigger_count": c["spurious_trigger_count"],
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def _write_markdown_summary(report: dict, out_md: Path) -> Path:
    lines: list[str] = [
        f"# Custom Webcam Test Evaluation — `{report['session_name']}`",
        "",
        f"- **Dataset:** `{report['dataset_dir']}`",
        f"- **Total Clips:** {report['total_clips']} (Pose: {report['pose_eval']['gesture_clip_count']}, "
        f"NO_GESTURE: {report['pose_eval']['no_gesture']['clip_count']}, "
        f"Action OS: {report['action_eval']['action_clip_count']})",
        f"- **Primary Controller Model:** `{report['primary_model']}`",
        "",
    ]

    if report["pose_eval"]["gesture_clip_count"] > 0:
        lines.extend(
            [
                "## 1. 5-Model Pose Classification Results",
                "",
                "| Model | Frame Acc (%) | Macro-F1 (%) | Clip Majority Acc (%) | Mean Conf (%) | Latency (ms/frame) |",
                "|-------|--------------:|-------------:|----------------------:|--------------:|-------------------:|",
            ]
        )
        for k in MODEL_KEYS:
            m = report["pose_eval"]["models"][k]
            lines.append(
                f"| `{k.upper()}` | {m['frame_accuracy_pct']:.2f} | {m['macro_f1_pct']:.2f} | "
                f"{m['clip_majority_accuracy_pct']:.2f} | {m['mean_confidence_pct']:.2f} | {m['mean_ml_ms_per_frame']:.3f} |"
            )
        lines.append("")

    ng = report["pose_eval"]["no_gesture"]
    if ng["clip_count"] > 0:
        lines.extend(
            [
                "## 2. NO_GESTURE False Positive Analysis",
                "",
                f"- Hand False Detection Rate: **{ng['hand_false_detection_rate_pct']:.2f}%** "
                f"({ng['detected_frames']}/{ng['total_frames']} frames)",
                "",
                "| Model | Raw Active (%) | Gated Active (%) | OS Trigger Rate (%) |",
                "|-------|---------------:|-----------------:|--------------------:|",
            ]
        )
        for k in MODEL_KEYS:
            mng = ng["by_model"][k]
            lines.append(
                f"| `{k.upper()}` | {mng['raw_active_rate_pct']:.2f} | "
                f"{mng['gated_active_rate_pct']:.2f} | {mng['os_trigger_rate_pct']:.2f} |"
            )
        lines.append("")

    act_eval = report["action_eval"]
    if act_eval["action_clip_count"] > 0:
        lines.extend(["## 3. End-to-End OS Action Trigger Results", ""])
        if len(act_eval["by_model"]) > 1:
            lines.extend(
                [
                    "| Model | Hits | Overall Hit Rate (%) | Spurious Clip Rate (%) | Mean TTT (s) |",
                    "|-------|-----:|---------------------:|-----------------------:|-------------:|",
                ]
            )
            for mkey, mdata in act_eval["by_model"].items():
                mttt = (
                    f"{mdata['mean_time_to_trigger_sec']:.3f}"
                    if mdata["mean_time_to_trigger_sec"] is not None
                    else "-"
                )
                lines.append(
                    f"| `{mkey.upper()}` | {mdata['total_hits']}/{mdata['total_clips']} | "
                    f"{mdata['overall_hit_rate_pct']:.2f} | {mdata['spurious_clip_rate_pct']:.2f} | {mttt} |"
                )
            lines.append("")
        for mkey, mdata in act_eval["by_model"].items():
            lines.append(
                f"### Model `{mkey.upper()}` — Overall Hit Rate: **{mdata['overall_hit_rate_pct']:.2f}%** "
                f"({mdata['total_hits']}/{mdata['total_clips']}), Spurious Clip Rate: {mdata['spurious_clip_rate_pct']:.2f}%"
            )
            lines.extend(
                [
                    "",
                    "| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |",
                    "|--------|------:|-----:|-------------:|-------------:|-------------:|",
                ]
            )
            for act_name, st in sorted(mdata["per_action"].items()):
                ttt = f"{st['mean_time_to_trigger_sec']:.3f}" if st["mean_time_to_trigger_sec"] is not None else "-"
                lines.append(
                    f"| `{act_name}` | {st['total_clips']} | {st['hits']} | {st['hit_rate_pct']:.2f} | "
                    f"{st['spurious_clip_rate_pct']:.2f} | {ttt} |"
                )
            lines.append("")

    if report.get("exported_overlays"):
        lines.extend(["## 4. Exported Failed-Clip Overlays", ""])
        for p in report["exported_overlays"]:
            lines.append(f"- `{p}`")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def _print_terminal_summary(report: dict) -> None:
    print(f"\n=== CUSTOM TEST EVALUATION: {report['session_name']} ===")
    pm = report["primary_model"]
    pe = report["pose_eval"]
    if pe["gesture_clip_count"] > 0:
        print(f"[Pose Clips: {pe['gesture_clip_count']} | Hand Det: {pe['models'][pm]['hand_detection_rate_pct']:.1f}%]")
        for k in MODEL_KEYS:
            m = pe["models"][k]
            print(
                f"  {k.upper():<4} | FrameAcc={m['frame_accuracy_pct']:6.2f}% | "
                f"MacroF1={m['macro_f1_pct']:6.2f}% | ClipMaj={m['clip_majority_accuracy_pct']:6.2f}% | "
                f"{m['mean_ml_ms_per_frame']:.3f} ms/f"
            )
    if pe["no_gesture"]["clip_count"] > 0:
        ng = pe["no_gesture"]
        print(
            f"[NO_GESTURE Clips: {ng['clip_count']} | HandFPR={ng['hand_false_detection_rate_pct']:.2f}% | "
            f"{pm.upper()} OS Trigger={ng['by_model'][pm]['os_trigger_rate_pct']:.2f}%]"
        )
    ae = report["action_eval"]
    if ae["action_clip_count"] > 0:
        if len(ae["by_model"]) > 1:
            print(f"[Action Clips (Primary={pm.upper()}, {ae['action_clip_count']} clips across {len(ae['by_model'])} models)]")
            for k, mdata in ae["by_model"].items():
                ttt_str = f"{mdata['mean_time_to_trigger_sec']:.3f}s" if mdata["mean_time_to_trigger_sec"] is not None else "-"
                print(
                    f"  {k.upper():<4} | Hits={mdata['total_hits']}/{mdata['total_clips']} "
                    f"({mdata['overall_hit_rate_pct']:6.2f}%) | Spurious={mdata['spurious_clip_rate_pct']:6.2f}% | "
                    f"MeanTTT={ttt_str}"
                )
        else:
            mdata = ae["by_model"][pm]
            print(
                f"[Action Clips ({pm.upper()}): {mdata['total_hits']}/{mdata['total_clips']} hits "
                f"({mdata['overall_hit_rate_pct']:.2f}%) | Spurious={mdata['spurious_clip_rate_pct']:.2f}%]"
            )
    print(f"Saved report -> {report['output_dir']}")


def evaluate_custom_test_set(
    dataset_dir: Path,
    output_dir: Optional[Path] = None,
    model_key: str = DEFAULT_MODEL_KEY,
    all_models_for_actions: bool = False,
    export_overlays: bool = False,
    models: Optional[dict[str, object]] = None,
    tracker_factory: Optional[Callable[[], object]] = None,
) -> dict:
    """Run full pose + action evaluation on a recorded custom test session."""
    manifest = TestSessionManifest.load_session(Path(dataset_dir))
    primary_model = model_key.lower().strip()
    if primary_model not in MODEL_KEYS:
        raise ValueError(f"Unknown model key '{model_key}'. Choose from {MODEL_KEYS}.")

    out_dir = Path(output_dir) if output_dir else (DEFAULT_EVAL_OUTPUT_DIR / manifest.session_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded_models = models if models is not None else load_pretrained_models()

    pose_clips = [c for c in manifest.clips if c.get("label_type") == "pose"]
    action_clips = [c for c in manifest.clips if c.get("label_type") == "action"]

    pose_eval = evaluate_pose_clips(pose_clips, manifest.session_dir, loaded_models, tracker_factory=tracker_factory)
    action_model_keys = MODEL_KEYS if all_models_for_actions else [primary_model]
    action_eval = evaluate_action_clips(
        action_clips,
        manifest.session_dir,
        loaded_models,
        model_keys=action_model_keys,
        tracker_factory=tracker_factory,
    )

    exported_overlays: list[str] = []
    if export_overlays:
        overlays_dir = out_dir / "overlays"
        if overlays_dir.exists():
            for stale_mp4 in overlays_dir.glob("*_failed.mp4"):
                stale_mp4.unlink()
        failed_ids: set[str] = set()
        for c in pose_eval["per_clip"]:
            if c["pose_id"] >= 0 and not c["models"][primary_model]["majority_correct"]:
                failed_ids.add(c["clip_id"])
            elif c["pose_id"] == -1 and c["models"][primary_model]["os_trigger_frames"] > 0:
                failed_ids.add(c["clip_id"])
        for c in action_eval["by_model"][primary_model]["per_clip"]:
            if not c["hit"]:
                failed_ids.add(c["clip_id"])
        failed_clip_dicts = [c for c in manifest.clips if c["clip_id"] in failed_ids]
        exported_overlays = export_failed_overlays(
            failed_clip_dicts,
            manifest.session_dir,
            out_dir,
            loaded_models,
            model_key=primary_model,
            tracker_factory=tracker_factory,
        )

    cm_png = _plot_pose_confusion_matrices(pose_eval, out_dir / "confusion_matrices_5models.png")
    act_png = _plot_action_hit_rates(action_eval, primary_model, out_dir / "action_hit_rate.png")
    act_cmp_png = _plot_action_models_comparison(action_eval, out_dir / "action_models_comparison.png")
    csv_path = _write_clip_predictions_csv(pose_eval, action_eval, primary_model, out_dir / "clip_predictions.csv")

    report = {
        "session_name": manifest.session_name,
        "dataset_dir": str(manifest.session_dir),
        "output_dir": str(out_dir),
        "primary_model": primary_model,
        "total_clips": len(manifest.clips),
        "pose_eval": pose_eval,
        "action_eval": action_eval,
        "charts": {
            "confusion_matrices_5models": str(cm_png) if cm_png else None,
            "action_hit_rate": str(act_png) if act_png else None,
            "action_models_comparison": str(act_cmp_png) if act_cmp_png else None,
        },
        "clip_predictions_csv": str(csv_path),
        "exported_overlays": exported_overlays,
    }

    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_summary(report, out_dir / "summary.md")
    _print_terminal_summary(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate custom webcam-recorded test sets across 5 ML models & Controller.")
    parser.add_argument("--dataset", required=True, type=str, help="Path to recorded test session directory")
    parser.add_argument("--output", type=str, default=None, help="Output report directory")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_KEY, choices=MODEL_KEYS, help="Primary controller model")
    parser.add_argument("--all-models-for-actions", action="store_true", help="Evaluate action clips with all 5 models")
    parser.add_argument("--export-overlays", action="store_true", help="Export HUD overlay MP4s for failed clips")
    args = parser.parse_args()

    evaluate_custom_test_set(
        dataset_dir=Path(args.dataset),
        output_dir=Path(args.output) if args.output else None,
        model_key=args.model,
        all_models_for_actions=args.all_models_for_actions,
        export_overlays=args.export_overlays,
    )


if __name__ == "__main__":
    main()
