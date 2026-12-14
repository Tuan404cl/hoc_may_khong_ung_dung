# Phân tích Kết quả & Trường hợp Dự đoán sai - Decision Tree (CART, depth=10, leaf>=10)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `96.61%` | **5-Fold Group CV:** `96.65% ± 0.15%`
- **Precision (Macro):** `96.65%` (CV: `96.68%`)
- **Recall (Macro):** `96.61%` (CV: `96.65%`)
- **F1-Score (Macro):** `96.62%` (CV: `96.65%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`112` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.0724 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `OPEN_PALM_POSE` | `NO_GESTURE_IDLE` | **17** | 92.7% | `lm5_u` (+0.26σ), `lm8_u` (-0.59σ) |
| 2 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **12** | 78.8% | `lm17_u` (-1.46σ), `lm18_u` (-1.33σ) |
| 3 | `FOUR_FINGER_POSE` | `OPEN_PALM_POSE` | **7** | 89.0% | `thumb_outward_ratio` (+1.21σ), `lm4_u` (+0.85σ) |
| 4 | `NO_GESTURE_IDLE` | `POINT_POSE` | **5** | 73.6% | `lm14_u` (-0.26σ), `dist_index_middle_norm` (+2.04σ) |
| 5 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **5** | 89.5% | `angle_cos_pinky_pip` (-1.75σ), `thumb_outward_ratio` (+0.91σ) |
| 6 | `FIST_IDLE_POSE` | `SHAKA_BRIGHTNESS_POSE` | **4** | 47.7% | `lm2_u` (-2.66σ), `thumb_outward_ratio` (+3.73σ) |
| 7 | `SHAKA_BRIGHTNESS_POSE` | `NO_GESTURE_IDLE` | **4** | 94.9% | `lm8_u` (-1.94σ), `lm7_v` (+1.92σ) |
| 8 | `PINCH_INDEX_POSE` | `NO_GESTURE_IDLE` | **4** | 82.9% | `lm4_v` (+1.31σ), `lm3_v` (+1.16σ) |