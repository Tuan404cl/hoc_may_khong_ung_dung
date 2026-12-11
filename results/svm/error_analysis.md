# Phân tích Kết quả & Trường hợp Dự đoán sai - Support Vector Machine (RBF Kernel)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `98.61%` | **5-Fold Group CV:** `98.36% ± 0.22%`
- **Precision (Macro):** `98.62%` (CV: `98.38%`)
- **Recall (Macro):** `98.61%` (CV: `98.36%`)
- **F1-Score (Macro):** `98.61%` (CV: `98.37%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`46` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `2.6341 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **6** | 97.8% | `lm13_u` (-1.47σ), `dist_thumb_ring_norm` (+1.66σ) |
| 2 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **6** | 97.5% | `angle_cos_pinky_pip` (-1.96σ), `pinky_ext` (+1.87σ) |
| 3 | `PINCH_INDEX_POSE` | `NO_GESTURE_IDLE` | **5** | 90.0% | `lm9_u` (-20.05σ), `lm18_u` (+2.09σ) |
| 4 | `POINT_POSE` | `NO_GESTURE_IDLE` | **4** | 95.5% | `middle_tip_palm_ratio` (+3.37σ), `lm16_u` (-2.91σ) |
| 5 | `NO_GESTURE_IDLE` | `PINCH_INDEX_POSE` | **3** | 97.8% | `lm8_u` (+3.12σ), `angle_cos_pinky_dip` (+5.26σ) |
| 6 | `THREE_FINGER_POSE` | `NO_GESTURE_IDLE` | **3** | 94.7% | `thumb_ext` (+2.23σ), `angle_cos_thumb_mcp` (+1.14σ) |
| 7 | `NO_GESTURE_IDLE` | `SHAKA_BRIGHTNESS_POSE` | **2** | 92.8% | `lm5_u` (+2.56σ), `angle_cos_index_pip` (+2.28σ) |
| 8 | `NO_GESTURE_IDLE` | `POINT_POSE` | **2** | 94.9% | `middle_tip_palm_ratio` (-1.72σ), `lm5_u` (+1.41σ) |