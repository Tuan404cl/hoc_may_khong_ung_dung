# Standalone Webcam Test-Set Recorder UI & CLI Evaluator Design Spec

**Date:** 2026-12-02  
**Status:** Approved

## 1. Goal & Scope
Build an independent, lightweight desktop webcam test-set recording UI with a 2-tier action/pose label selector bar (`Pose` 11 classes + `Action OS` 25 classes) to capture clean raw `.mp4` test clips, paired with an independent CLI evaluator (`src/eval_custom_test.py`) that benchmarks all 5 pre-trained ML models (`knn`, `dt`, `nb`, `lr`, `svm`) and `VirtualMouseController`.

### Non-Goals & Anti-Goals
- Do not modify `src/virtual_mouse.py`, `src/floating_ui.py`, `src/controller.py`, `models/*.pkl`, or `data/hand_gestures_dataset.csv`.
- Do not draw ROI boxes, countdown numbers, REC overlays, or MediaPipe skeletons onto saved `.mp4` frames (saved clips must remain 100% raw mirrored BGR frames).
- Do not import `sklearn`, `src.models`, `src.virtual_mouse`, or `src.controller` in `src/test_recorder_ui.py` at startup.
- Do not run MediaPipe in the recorder UI unless the user explicitly enables the `Skeleton MediaPipe` preview toggle.

---

## 2. Architecture (3 Independent Modules)

### 2.1 `src/test_dataset_io.py` — 2-Tier Label Catalog & Manifest I/O
- **Pose Tier (`"pose"`, 11 labels):**
  - `0..9` from `src.config.POSE_CLASSES` and `src.config.POSE_GUIDE_VI` (`default_duration_sec=3.0`).
  - `-1`: `NO_GESTURE` (background/non-gesture clips for False Positive Rate evaluation, `default_duration_sec=3.0`).
- **Action OS Tier (`"action"`, 25 labels):**
  - Canonical OS actions matching `VirtualMouseController`: `CURSOR_MOVE`, `LEFT_CLICK`, `DOUBLE_CLICK`, `DRAG_DROP`, `RIGHT_CLICK`, `SCROLL_VERTICAL`, `SCROLL_HORIZONTAL`, `ZOOM_IN`, `ZOOM_OUT`, `WIN_TASK_VIEW`, `WIN_SHOW_DESKTOP`, `WIN_SWITCH_WINDOW_NEXT`, `WIN_SWITCH_WINDOW_PREV`, `WIN_SEARCH`, `WIN_VIRTUAL_DESKTOP_RIGHT`, `WIN_VIRTUAL_DESKTOP_LEFT`, `WIN_SNAP_MAXIMIZE`, `WIN_SNAP_MINIMIZE`, `WIN_ACTION_CENTER`, `VOLUME_INCREASE`, `VOLUME_DECREASE`, `WIN_WIDGETS_PANEL`, `BRIGHTNESS_INCREASE`, `BRIGHTNESS_DECREASE`, `CLUTCH_IDLE` (`default_duration_sec=4.0`).
- **Session Storage Layout (`data/custom_test_sets/<session_name>/`):**
  - `manifest.json` (schema v1.0): session metadata + `next_seq` + `clips[]` (each with `clip_id`, `video_relpath`, `label_type`, `label_key`, `pose_id`, `pose_name`, `action_name`, `fps`, `width`, `height`, `frame_count`, `duration_sec`, `mirrored`, `subject`, `lighting`, `notes`, `recorded_at`).
  - `labels.csv`: flat UTF-8 CSV automatically regenerated whenever `manifest.json` is saved.
  - `clips/<clip_id>_<label_type>_<label_key>.mp4`: raw mirrored BGR frames.

### 2.2 `src/test_recorder_ui.py` + `run_recorder.bat` — Standalone Recorder UI
- Pure OpenCV + Pillow + Tkinter desktop UI (Dark Slate theme matching `src/floating_ui.py`), with zero ML imports and lazy MediaPipe loading only when `Skeleton MediaPipe` preview is enabled.
- **Label Selector Bar**:
  - Tier toggle (`Pose (11)` / `Action OS (25)`), `Combobox`, `◀ Trước` / `Tiếp ▶` navigation, Vietnamese gesture guide box, and clickable chip grid showing live `[n]` clip counts.
- **Recording Workflow**:
  - Select label → configure countdown (`0/2/3/5s`) & auto-stop duration (`2/3/4/5s/Thủ công`) → Start (`Space`) → Countdown (optional `winsound` beep) → Record raw `.mp4` → Auto-stop & save to `manifest.json` + `labels.csv`.
  - Cancel (`Esc`) during countdown or recording discards without leaving orphaned `.mp4` files or manifest entries.
- **Clip Management**:
  - Live coverage summary, filter (`Tất cả` / `Chỉ nhãn đang chọn`), Replay in viewport, Relabel to currently selected label, Delete clip + `.mp4`.

### 2.3 `src/eval_custom_test.py` — Independent CLI Evaluator
- Command: `python -m src.eval_custom_test --dataset data/custom_test_sets/<session> [--model svm] [--all-models-for-actions] [--export-overlays]`
- **Pose Clips (`pose_id in 0..9`)**: Evaluates all 5 pre-trained models (`knn`, `dt`, `nb`, `lr`, `svm`) — Frame Accuracy, Macro-F1, Clip Majority-Vote Accuracy, Mean Confidence, Hand Detection Rate, Mean ML Latency, Per-Class Recall, and 10×10 Confusion Matrices.
- **`NO_GESTURE` Clips (`pose_id == -1`)**: Evaluates Hand False Detection Rate, Raw Active Rate, Confidence-Gated Active Rate, and Controller OS Trigger Rate.
- **Action OS Clips**: Drives `VirtualMouseController(dry_run=True)` with simulated video-FPS clock (`frame_idx / clip_fps`) to measure Hit Rate, Spurious Trigger Rate, and Time-to-Trigger (s).
- **Outputs (`results/custom_test_eval/<session>/`)**: terminal summary tables, `metrics.json`, `clip_predictions.csv`, `summary.md`, `confusion_matrices_5models.png`, `action_hit_rate.png`, and optional `overlays/*.mp4` for failed clips.
