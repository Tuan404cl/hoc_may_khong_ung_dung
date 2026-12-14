# Phân tích Kết quả & Trường hợp Dự đoán sai - K-Nearest Neighbors (KNN, k=7)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `98.18%` | **5-Fold Group CV:** `98.22% ± 0.12%`
- **Precision (Macro):** `98.22%` (CV: `98.25%`)
- **Recall (Macro):** `98.18%` (CV: `98.22%`)
- **F1-Score (Macro):** `98.17%` (CV: `98.21%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`60` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.9736 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **19** | 86.1% | `lm17_u` (-1.55σ), `lm1_u` (+0.02σ) |
| 2 | `NO_GESTURE_IDLE` | `FIST_IDLE_POSE` | **6** | 78.8% | `lm9_v` (+2.77σ), `lm13_u` (-4.45σ) |
| 3 | `NO_GESTURE_IDLE` | `SHAKA_BRIGHTNESS_POSE` | **4** | 77.5% | `lm7_u` (-4.37σ), `lm6_u` (-4.34σ) |
| 4 | `NO_GESTURE_IDLE` | `POINT_POSE` | **3** | 85.9% | `dist_index_middle_norm` (+2.04σ), `pinch_index_vs_middle_ratio` (+1.73σ) |
| 5 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **3** | 71.4% | `dist_ring_pinky_norm` (-1.73σ), `angle_cos_pinky_pip` (-1.94σ) |
| 6 | `ZOOM_L_POSE` | `FIST_IDLE_POSE` | **3** | 95.1% | `lm10_v` (+3.55σ), `lm13_v` (+4.38σ) |
| 7 | `FOUR_FINGER_POSE` | `OPEN_PALM_POSE` | **2** | 54.0% | `thumb_outward_ratio` (+2.62σ), `lm13_u` (+1.72σ) |
| 8 | `ZOOM_L_POSE` | `NO_GESTURE_IDLE` | **2** | 64.8% | `lm13_u` (+3.86σ), `lm1_u` (-3.84σ) |