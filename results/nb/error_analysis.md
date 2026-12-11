# Phân tích Kết quả & Trường hợp Dự đoán sai - Gaussian Naive Bayes (GNB)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `94.85%` | **5-Fold Group CV:** `94.58% ± 0.24%`
- **Precision (Macro):** `94.81%` (CV: `94.58%`)
- **Recall (Macro):** `94.85%` (CV: `94.58%`)
- **F1-Score (Macro):** `94.71%` (CV: `94.45%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`170` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.4922 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `PINCH_INDEX_POSE` | **40** | 97.6% | `lm8_u` (+1.54σ), `lm9_v` (+2.56σ) |
| 2 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **31** | 94.8% | `lm5_u` (+0.55σ), `dist_thumb_middle_norm` (+1.74σ) |
| 3 | `PINCH_INDEX_POSE` | `NO_GESTURE_IDLE` | **16** | 98.9% | `lm1_u` (-4.52σ), `lm2_u` (-4.70σ) |
| 4 | `NO_GESTURE_IDLE` | `FOUR_FINGER_POSE` | **8** | 82.2% | `lm16_u` (-2.12σ), `lm12_u` (-2.29σ) |
| 5 | `NO_GESTURE_IDLE` | `FIST_IDLE_POSE` | **7** | 96.3% | `lm6_v` (+2.29σ), `lm9_v` (+3.53σ) |
| 6 | `PINCH_INDEX_POSE` | `FIST_IDLE_POSE` | **7** | 94.2% | `lm17_v` (-1.98σ), `lm18_u` (-1.28σ) |
| 7 | `POINT_POSE` | `NO_GESTURE_IDLE` | **7** | 98.6% | `lm1_u` (-5.25σ), `lm2_u` (-4.57σ) |
| 8 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **6** | 100.0% | `angle_cos_pinky_pip` (-1.96σ), `pinky_ext` (+1.87σ) |