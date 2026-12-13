# Custom Webcam Test Evaluation — `session_20261202_232346`

- **Dataset:** `data\custom_test_sets\session_20261202_232346`
- **Total Clips:** 9 (Pose: 0, NO_GESTURE: 0, Action OS: 9)
- **Primary Controller Model:** `lr`

## 3. End-to-End OS Action Trigger Results

| Model | Hits | Overall Hit Rate (%) | Spurious Clip Rate (%) | Mean TTT (s) |
|-------|-----:|---------------------:|-----------------------:|-------------:|
| `KNN` | 6/9 | 66.67 | 22.22 | 0.791 |
| `DT` | 7/9 | 77.78 | 44.44 | 0.946 |
| `NB` | 7/9 | 77.78 | 44.44 | 0.791 |
| `LR` | 7/9 | 77.78 | 33.33 | 0.825 |
| `SVM` | 7/9 | 77.78 | 33.33 | 0.975 |

### Model `KNN` — Overall Hit Rate: **66.67%** (6/9), Spurious Clip Rate: 22.22%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.061 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 0.00 | - |
| `DRAG_DROP` | 1 | 0 | 0.00 | 0.00 | - |
| `LEFT_CLICK` | 1 | 0 | 0.00 | 0.00 | - |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.332 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 100.00 | 0.634 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.593 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 100.00 | 2.477 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.652 |

### Model `DT` — Overall Hit Rate: **77.78%** (7/9), Spurious Clip Rate: 44.44%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.061 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `DRAG_DROP` | 1 | 1 | 100.00 | 0.00 | 0.879 |
| `LEFT_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.302 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 100.00 | 0.634 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.593 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 100.00 | 3.503 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.652 |

### Model `NB` — Overall Hit Rate: **77.78%** (7/9), Spurious Clip Rate: 44.44%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.061 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `DRAG_DROP` | 1 | 1 | 100.00 | 0.00 | 0.791 |
| `LEFT_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.332 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 100.00 | 0.634 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.593 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 100.00 | 2.477 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.652 |

### Model `LR` — Overall Hit Rate: **77.78%** (7/9), Spurious Clip Rate: 33.33%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.061 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 100.00 | - |
| `DRAG_DROP` | 1 | 1 | 100.00 | 0.00 | 1.026 |
| `LEFT_CLICK` | 1 | 0 | 0.00 | 0.00 | - |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.332 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 100.00 | 0.634 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.593 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 100.00 | 2.477 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.652 |

### Model `SVM` — Overall Hit Rate: **77.78%** (7/9), Spurious Clip Rate: 33.33%

| Action | Clips | Hits | Hit Rate (%) | Spurious (%) | Mean TTT (s) |
|--------|------:|-----:|-------------:|-------------:|-------------:|
| `CURSOR_MOVE` | 1 | 1 | 100.00 | 0.00 | 0.061 |
| `DOUBLE_CLICK` | 1 | 0 | 0.00 | 0.00 | - |
| `DRAG_DROP` | 1 | 0 | 0.00 | 100.00 | - |
| `LEFT_CLICK` | 1 | 1 | 100.00 | 0.00 | 1.565 |
| `RIGHT_CLICK` | 1 | 1 | 100.00 | 0.00 | 0.332 |
| `SCROLL_HORIZONTAL` | 1 | 1 | 100.00 | 100.00 | 0.634 |
| `SCROLL_VERTICAL` | 1 | 1 | 100.00 | 0.00 | 0.593 |
| `ZOOM_IN` | 1 | 1 | 100.00 | 100.00 | 2.990 |
| `ZOOM_OUT` | 1 | 1 | 100.00 | 0.00 | 0.652 |

## 4. Exported Failed-Clip Overlays

- `E:\Hoc tap\Hoc_tap\Hoc_ki_7\HMI\Touch_less_screen_cuoi_ki\results\custom_test_eval\session_20261202_232346\overlays\clip_0008_LEFT_CLICK_failed.mp4`
- `E:\Hoc tap\Hoc_tap\Hoc_ki_7\HMI\Touch_less_screen_cuoi_ki\results\custom_test_eval\session_20261202_232346\overlays\clip_0009_DOUBLE_CLICK_failed.mp4`
