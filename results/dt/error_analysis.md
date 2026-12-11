# Phân tích Kết quả & Trường hợp Dự đoán sai - Decision Tree (CART, depth=10, leaf>=10)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `95.97%` | **5-Fold Group CV:** `95.78% ± 0.34%`
- **Precision (Macro):** `95.98%` (CV: `95.78%`)
- **Recall (Macro):** `95.97%` (CV: `95.78%`)
- **F1-Score (Macro):** `95.95%` (CV: `95.76%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`133` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.1043 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `PINCH_INDEX_POSE` | **22** | 86.0% | `lm12_u` (-0.62σ), `lm8_u` (-1.23σ) |
| 2 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **8** | 94.9% | `lm13_u` (-1.03σ), `lm17_u` (-1.04σ) |
| 3 | `OPEN_PALM_POSE` | `NO_GESTURE_IDLE` | **8** | 82.1% | `lm9_v` (-0.90σ), `angle_cos_ring_dip` (+3.45σ) |
| 4 | `OPEN_PALM_POSE` | `FOUR_FINGER_POSE` | **8** | 73.8% | `thumb_ext` (-1.44σ), `angle_cos_thumb_ip` (+1.99σ) |
| 5 | `FIST_IDLE_POSE` | `PINCH_INDEX_POSE` | **7** | 67.0% | `angle_cos_pinky_dip` (+5.28σ), `lm5_u` (-2.95σ) |
| 6 | `PINCH_INDEX_POSE` | `NO_GESTURE_IDLE` | **7** | 87.9% | `lm16_u` (+1.97σ), `lm1_u` (+0.28σ) |
| 7 | `NO_GESTURE_IDLE` | `SHAKA_BRIGHTNESS_POSE` | **6** | 83.3% | `lm7_v` (-8.16σ), `lm8_v` (-5.94σ) |
| 8 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **6** | 98.1% | `angle_cos_pinky_pip` (-1.99σ), `pinky_ext` (+1.96σ) |