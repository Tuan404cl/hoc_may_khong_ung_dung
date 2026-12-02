"""Step 2b: Guided Interactive Webcam Calibration & Gesture Collection Wizard."""

import argparse
import cv2
import pandas as pd

from src.config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    DATASET_CSV_PATH,
    POSE_CLASSES,
    POSE_GUIDE_VI,
)
from src.features import extract_features, get_feature_names
from src.hand_tracker import MediaPipeHandTracker


def run_collection(
    camera_index: int = 0,
    output_csv: str = str(DATASET_CSV_PATH),
    burst_count: int = 25,
    retrain: bool = False,
):
    tracker = MediaPipeHandTracker(
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    feature_names = get_feature_names()
    collected_rows: list[dict] = []
    class_counts: dict[int, int] = {k: 0 for k in POSE_CLASSES}
    active_target: int = 0
    burst_remaining: int = 0

    print("=== GUIDED WEBCAM CALIBRATION & DATA COLLECTOR ===")
    for k, name in POSE_CLASSES.items():
        print(f"  Class {k}: {name} -> {POSE_GUIDE_VI[k][0]}")
    print("Controls: [SPACE]=Burst capture | [n/p]=Next/Prev Pose | [0..9]=Single capture | [q/ESC]=Save & Quit")

    def _record_sample(landmarks_px, cls_id: int):
        feats = extract_features(landmarks_px)
        row = {fname: float(val) for fname, val in zip(feature_names, feats)}
        row["label"] = int(cls_id)
        row["pose_name"] = POSE_CLASSES[cls_id]
        row["source"] = "webcam_user"
        row["skeleton_group_id"] = -1
        collected_rows.append(row)
        class_counts[cls_id] += 1

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        landmarks_px, frame = tracker.detect(frame, draw=True)

        if burst_remaining > 0 and landmarks_px is not None:
            _record_sample(landmarks_px, active_target)
            burst_remaining -= 1

        # Draw guided calibration HUD overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (CAMERA_WIDTH, 86), (15, 23, 42), -1)
        cv2.rectangle(overlay, (0, CAMERA_HEIGHT - 34), (CAMERA_WIDTH, CAMERA_HEIGHT), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        pattern_str, _ = POSE_GUIDE_VI.get(active_target, ("", ""))
        status_tag = f"BURST: {burst_remaining} left" if burst_remaining > 0 else "READY"
        cv2.putText(
            frame,
            f"Target [{active_target}]: {POSE_CLASSES[active_target]} ({class_counts[active_target]} samples) | {status_tag}",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (56, 189, 248) if burst_remaining == 0 else (74, 222, 128),
            2,
        )
        cv2.putText(
            frame,
            f"Guide: {pattern_str} | Total new: {len(collected_rows)}",
            (10, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (226, 232, 240),
            1,
        )
        cv2.putText(
            frame,
            "[SPACE] Burst 25x | [n/p] Next/Prev Pose | [0-9] Single | [q] Save & Exit",
            (10, CAMERA_HEIGHT - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (203, 213, 225),
            1,
        )
        cv2.imshow("Guided Hand Gesture Calibration", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord(" "):
            burst_remaining = burst_count
        elif key == ord("n"):
            active_target = (active_target + 1) % len(POSE_CLASSES)
            burst_remaining = 0
        elif key == ord("p"):
            active_target = (active_target - 1) % len(POSE_CLASSES)
            burst_remaining = 0
        elif ord("0") <= key <= ord("9"):
            candidate = key - ord("0")
            if candidate in POSE_CLASSES and landmarks_px is not None:
                active_target = candidate
                _record_sample(landmarks_px, candidate)
                print(f"[Recorded] Class {candidate} ({POSE_CLASSES[candidate]}) - Total new: {len(collected_rows)}")

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()

    if collected_rows:
        new_df = pd.DataFrame(collected_rows)
        try:
            existing_df = pd.read_csv(output_csv)
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        except FileNotFoundError:
            combined_df = new_df
        combined_df.to_csv(output_csv, index=False)
        print(f"Saved {len(collected_rows)} new calibration samples to {output_csv} (Total: {len(combined_df)})")

        if retrain:
            from src.evaluate_all import evaluate_all_independent_models
            print("[Calibration] Re-training all 5 ML models with your calibrated samples...")
            evaluate_all_independent_models(run_full_analysis=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Guided webcam calibration to collect custom hand gesture samples.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--output", type=str, default=str(DATASET_CSV_PATH), help="Output CSV path")
    parser.add_argument("--burst", type=int, default=25, help="Number of frames recorded per SPACE burst (default: 25)")
    parser.add_argument("--retrain", action="store_true", help="Automatically re-train all 5 models after saving")
    args = parser.parse_args()
    run_collection(args.camera, args.output, burst_count=args.burst, retrain=args.retrain)
