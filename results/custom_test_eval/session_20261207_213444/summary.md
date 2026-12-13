# Custom Webcam Test Evaluation — `session_20261207_213444`

- **Dataset:** `data\custom_test_sets\session_20261207_213444`
- **Total Clips:** 36 (Pose: 10, NO_GESTURE: 1, Action OS: 25)
- **Primary Controller Model:** `lr`

## 1. 5-Model Pose Classification Results

| Model | Frame Acc (%) | Macro-F1 (%) | Clip Majority Acc (%) | Mean Conf (%) | Latency (ms/frame) |
|-------|--------------:|-------------:|----------------------:|--------------:|-------------------:|
| `KNN` | 74.65 | 72.80 | 80.00 | 93.73 | 0.505 |
| `DT` | 87.53 | 85.06 | 90.00 | 95.84 | 0.005 |
| `NB` | 81.72 | 78.99 | 80.00 | 99.66 | 0.016 |
| `LR` | 87.40 | 84.95 | 90.00 | 93.89 | 0.006 |
| `SVM` | 76.04 | 74.14 | 80.00 | 95.63 | 0.339 |

## 2. NO_GESTURE False Positive Analysis

- Hand False Detection Rate: **100.00%** (75/75 frames)

| Model | Raw Active (%) | Gated Active (%) | OS Trigger Rate (%) |
|-------|---------------:|-----------------:|--------------------:|
| `KNN` | 5.33 | 0.00 | 0.00 |
| `DT` | 6.67 | 5.33 | 0.00 |
| `NB` | 37.33 | 37.33 | 0.00 |
| `LR` | 4.00 | 4.00 | 0.00 |
| `SVM` | 0.00 | 0.00 | 0.00 |

## 3. End-to-End OS Action Trigger Results

| Model | Hits | Overall Hit Rate (%) | Spurious Clip Rate (%) | Mean TTT (s) |
|-------|-----:|---------------------:|-----------------------:|-------------:|
| `KNN` | 22/25 | 88.00 | 28.00 | 0.846 |
| `DT` | 24/25 | 96.00 | 28.00 | 0.890 |
| `NB` | 23/25 | 92.00 | 32.00 | 0.885 |
| `LR` | 24/25 | 96.00 | 36.00 | 0.890 |
| `SVM` | 23/25 | 92.00 | 36.00 | 0.874 |

### Model `KNN` — Overall Hit Rate: **88.00%** (22/25), Spurious Clip Rate: 28.00%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `BRIGHTNESS_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.621 |
| `BRIGHTNESS_INCREASE` | 1 | 1 | 100.00 | 0.00 | 1.938 |
| `CLUTCH_IDLE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `DRAG_DROP` | 1 | 1 | 100.00 | 0.00 | 1.243 |
| `LEFT_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.617 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 0.00 | 0.512 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.552 |
| `VOLUME_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.473 |
| `VOLUME_INCREASE` | 1 | 1 | 100.00 | 0.00 | 0.864 |
| `WIN_ACTION_CENTER` | 1 | 1 | 100.00 | 0.00 | 0.935 |
| `WIN_SEARCH` | 1 | 0 | 0.00 | 100.00 | - |
| `WIN_SHOW_DESKTOP` | 1 | 1 | 100.00 | 100.00 | 1.382 |
| `WIN_SNAP_MAXIMIZE` | 1 | 1 | 100.00 | 100.00 | 0.758 |
| `WIN_SNAP_MINIMIZE` | 1 | 1 | 100.00 | 0.00 | 0.872 |
| `WIN_SWITCH_WINDOW_NEXT` | 1 | 1 | 100.00 | 0.00 | 0.838 |
| `WIN_SWITCH_WINDOW_PREV` | 1 | 1 | 100.00 | 100.00 | 1.383 |
| `WIN_TASK_VIEW` | 1 | 1 | 100.00 | 0.00 | 0.752 |
| `WIN_VIRTUAL_DESKTOP_LEFT` | 1 | 1 | 100.00 | 100.00 | 1.361 |
| `WIN_VIRTUAL_DESKTOP_RIGHT` | 1 | 1 | 100.00 | 0.00 | 0.629 |
| `WIN_WIDGETS_PANEL` | 1 | 1 | 100.00 | 0.00 | 0.665 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 0.00 | 1.492 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.555 |

### Model `DT` — Overall Hit Rate: **96.00%** (24/25), Spurious Clip Rate: 28.00%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `BRIGHTNESS_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.621 |
| `BRIGHTNESS_INCREASE` | 1 | 1 | 100.00 | 0.00 | 2.368 |
| `CLUTCH_IDLE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `DOUBLE_CLICK` | 1 | 1 | 100.00 | 100.00 | 1.053 |
| `DRAG_DROP` | 1 | 1 | 100.00 | 100.00 | 1.285 |
| `LEFT_CLICK` | 1 | 1 | 100.00 | 100.00 | 1.223 |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.617 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 0.00 | 0.512 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.552 |
| `VOLUME_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.473 |
| `VOLUME_INCREASE` | 1 | 1 | 100.00 | 0.00 | 0.864 |
| `WIN_ACTION_CENTER` | 1 | 1 | 100.00 | 0.00 | 0.935 |
| `WIN_SEARCH` | 1 | 0 | 0.00 | 0.00 | - |
| `WIN_SHOW_DESKTOP` | 1 | 1 | 100.00 | 100.00 | 1.382 |
| `WIN_SNAP_MAXIMIZE` | 1 | 1 | 100.00 | 100.00 | 0.758 |
| `WIN_SNAP_MINIMIZE` | 1 | 1 | 100.00 | 0.00 | 0.872 |
| `WIN_SWITCH_WINDOW_NEXT` | 1 | 1 | 100.00 | 0.00 | 0.838 |
| `WIN_SWITCH_WINDOW_PREV` | 1 | 1 | 100.00 | 100.00 | 1.383 |
| `WIN_TASK_VIEW` | 1 | 1 | 100.00 | 0.00 | 0.752 |
| `WIN_VIRTUAL_DESKTOP_LEFT` | 1 | 1 | 100.00 | 100.00 | 1.361 |
| `WIN_VIRTUAL_DESKTOP_RIGHT` | 1 | 1 | 100.00 | 0.00 | 0.629 |
| `WIN_WIDGETS_PANEL` | 1 | 1 | 100.00 | 0.00 | 0.665 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 0.00 | 1.492 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.555 |

### Model `NB` — Overall Hit Rate: **92.00%** (23/25), Spurious Clip Rate: 32.00%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `BRIGHTNESS_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.621 |
| `BRIGHTNESS_INCREASE` | 1 | 1 | 100.00 | 100.00 | 1.938 |
| `CLUTCH_IDLE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `DRAG_DROP` | 1 | 1 | 100.00 | 0.00 | 1.757 |
| `LEFT_CLICK` | 1 | 1 | 100.00 | 100.00 | 1.223 |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.617 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 0.00 | 0.512 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.552 |
| `VOLUME_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.473 |
| `VOLUME_INCREASE` | 1 | 1 | 100.00 | 0.00 | 0.864 |
| `WIN_ACTION_CENTER` | 1 | 1 | 100.00 | 0.00 | 0.935 |
| `WIN_SEARCH` | 1 | 0 | 0.00 | 100.00 | - |
| `WIN_SHOW_DESKTOP` | 1 | 1 | 100.00 | 100.00 | 1.382 |
| `WIN_SNAP_MAXIMIZE` | 1 | 1 | 100.00 | 100.00 | 0.758 |
| `WIN_SNAP_MINIMIZE` | 1 | 1 | 100.00 | 0.00 | 0.872 |
| `WIN_SWITCH_WINDOW_NEXT` | 1 | 1 | 100.00 | 0.00 | 0.838 |
| `WIN_SWITCH_WINDOW_PREV` | 1 | 1 | 100.00 | 100.00 | 1.383 |
| `WIN_TASK_VIEW` | 1 | 1 | 100.00 | 0.00 | 0.752 |
| `WIN_VIRTUAL_DESKTOP_LEFT` | 1 | 1 | 100.00 | 100.00 | 1.361 |
| `WIN_VIRTUAL_DESKTOP_RIGHT` | 1 | 1 | 100.00 | 0.00 | 0.629 |
| `WIN_WIDGETS_PANEL` | 1 | 1 | 100.00 | 0.00 | 0.665 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 0.00 | 1.492 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.555 |

### Model `LR` — Overall Hit Rate: **96.00%** (24/25), Spurious Clip Rate: 36.00%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `BRIGHTNESS_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.621 |
| `BRIGHTNESS_INCREASE` | 1 | 1 | 100.00 | 100.00 | 1.938 |
| `CLUTCH_IDLE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `DOUBLE_CLICK` | 1 | 1 | 100.00 | 100.00 | 1.053 |
| `DRAG_DROP` | 1 | 1 | 100.00 | 100.00 | 1.243 |
| `LEFT_CLICK` | 1 | 1 | 100.00 | 100.00 | 1.223 |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.617 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 0.00 | 0.512 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.552 |
| `VOLUME_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.473 |
| `VOLUME_INCREASE` | 1 | 1 | 100.00 | 0.00 | 0.864 |
| `WIN_ACTION_CENTER` | 1 | 1 | 100.00 | 0.00 | 0.935 |
| `WIN_SEARCH` | 1 | 0 | 0.00 | 100.00 | - |
| `WIN_SHOW_DESKTOP` | 1 | 1 | 100.00 | 100.00 | 1.382 |
| `WIN_SNAP_MAXIMIZE` | 1 | 1 | 100.00 | 100.00 | 0.758 |
| `WIN_SNAP_MINIMIZE` | 1 | 1 | 100.00 | 0.00 | 0.872 |
| `WIN_SWITCH_WINDOW_NEXT` | 1 | 1 | 100.00 | 0.00 | 0.838 |
| `WIN_SWITCH_WINDOW_PREV` | 1 | 1 | 100.00 | 100.00 | 1.383 |
| `WIN_TASK_VIEW` | 1 | 1 | 100.00 | 0.00 | 0.752 |
| `WIN_VIRTUAL_DESKTOP_LEFT` | 1 | 1 | 100.00 | 100.00 | 1.361 |
| `WIN_VIRTUAL_DESKTOP_RIGHT` | 1 | 1 | 100.00 | 0.00 | 0.629 |
| `WIN_WIDGETS_PANEL` | 1 | 1 | 100.00 | 0.00 | 0.665 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 0.00 | 1.961 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.555 |

### Model `SVM` — Overall Hit Rate: **92.00%** (23/25), Spurious Clip Rate: 36.00%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `BRIGHTNESS_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.621 |
| `BRIGHTNESS_INCREASE` | 1 | 1 | 100.00 | 100.00 | 1.938 |
| `CLUTCH_IDLE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.085 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `DRAG_DROP` | 1 | 1 | 100.00 | 100.00 | 1.243 |
| `LEFT_CLICK` | 1 | 1 | 100.00 | 100.00 | 1.223 |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.617 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 0.00 | 0.512 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.552 |
| `VOLUME_DECREASE` | 1 | 1 | 100.00 | 0.00 | 0.473 |
| `VOLUME_INCREASE` | 1 | 1 | 100.00 | 0.00 | 0.864 |
| `WIN_ACTION_CENTER` | 1 | 1 | 100.00 | 0.00 | 0.935 |
| `WIN_SEARCH` | 1 | 0 | 0.00 | 100.00 | - |
| `WIN_SHOW_DESKTOP` | 1 | 1 | 100.00 | 100.00 | 1.382 |
| `WIN_SNAP_MAXIMIZE` | 1 | 1 | 100.00 | 100.00 | 0.758 |
| `WIN_SNAP_MINIMIZE` | 1 | 1 | 100.00 | 0.00 | 0.872 |
| `WIN_SWITCH_WINDOW_NEXT` | 1 | 1 | 100.00 | 0.00 | 0.838 |
| `WIN_SWITCH_WINDOW_PREV` | 1 | 1 | 100.00 | 100.00 | 1.383 |
| `WIN_TASK_VIEW` | 1 | 1 | 100.00 | 0.00 | 0.752 |
| `WIN_VIRTUAL_DESKTOP_LEFT` | 1 | 1 | 100.00 | 100.00 | 1.361 |
| `WIN_VIRTUAL_DESKTOP_RIGHT` | 1 | 1 | 100.00 | 0.00 | 0.629 |
| `WIN_WIDGETS_PANEL` | 1 | 1 | 100.00 | 0.00 | 0.665 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 0.00 | 1.748 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.555 |

## 4. Exported Failed-Clip Overlays

- `E:\Hoc tap\Hoc_tap\Hoc_ki_7\HMI\Touch_less_screen_cuoi_ki\results\custom_test_eval\session_20261207_213444\overlays\clip_0004_TWO_FINGER_SCROLL_POSE_failed.mp4`
- `E:\Hoc tap\Hoc_tap\Hoc_ki_7\HMI\Touch_less_screen_cuoi_ki\results\custom_test_eval\session_20261207_213444\overlays\clip_0026_WIN_SEARCH_failed.mp4`
