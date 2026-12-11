# Phân tích Kết quả & Trường hợp Dự đoán sai - Logistic Regression (Multinomial L2)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `98.21%` | **5-Fold Group CV:** `98.12% ± 0.25%`
- **Precision (Macro):** `98.21%` (CV: `98.12%`)
- **Recall (Macro):** `98.21%` (CV: `98.12%`)
- **F1-Score (Macro):** `98.21%` (CV: `98.11%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`59` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.1604 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **8** | 70.4% | `lm5_u` (+0.11σ), `dist_thumb_ring_norm` (+1.75σ) |
| 2 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **7** | 86.8% | `angle_cos_pinky_pip` (-1.96σ), `pinky_ext` (+1.87σ) |
| 3 | `NO_GESTURE_IDLE` | `FIST_IDLE_POSE` | **5** | 66.3% | `lm9_v` (+3.68σ), `lm1_v` (+3.42σ) |
| 4 | `PINCH_INDEX_POSE` | `NO_GESTURE_IDLE` | **5** | 80.9% | `angle_cos_index_dip` (-1.98σ), `lm8_u` (-5.54σ) |
| 5 | `NO_GESTURE_IDLE` | `PINCH_INDEX_POSE` | **4** | 77.9% | `lm8_u` (-1.02σ), `lm5_v` (+3.48σ) |
| 6 | `OPEN_PALM_POSE` | `NO_GESTURE_IDLE` | **4** | 59.6% | `angle_cos_index_dip` (+3.23σ), `lm13_u` (-1.68σ) |
| 7 | `NO_GESTURE_IDLE` | `FOUR_FINGER_POSE` | **3** | 71.4% | `lm12_u` (-2.94σ), `lm17_v` (-2.98σ) |
| 8 | `POINT_POSE` | `NO_GESTURE_IDLE` | **3** | 99.2% | `middle_tip_palm_ratio` (+3.37σ), `lm16_u` (-2.91σ) |