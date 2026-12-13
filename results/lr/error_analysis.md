# Phân tích Kết quả & Trường hợp Dự đoán sai - Logistic Regression (Multinomial L2)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `98.52%` | **5-Fold Group CV:** `98.52% ± 0.22%`
- **Precision (Macro):** `98.56%` (CV: `98.53%`)
- **Recall (Macro):** `98.52%` (CV: `98.52%`)
- **F1-Score (Macro):** `98.51%` (CV: `98.51%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`49` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.0810 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **18** | 73.0% | `dist_thumb_middle_norm` (+2.04σ), `lm18_u` (-1.50σ) |
| 2 | `NO_GESTURE_IDLE` | `FIST_IDLE_POSE` | **4** | 78.8% | `lm9_v` (+3.18σ), `lm5_u` (+3.56σ) |
| 3 | `NO_GESTURE_IDLE` | `POINT_POSE` | **2** | 76.3% | `dist_index_middle_norm` (+1.83σ), `pinch_index_vs_middle_ratio` (+1.73σ) |
| 4 | `OPEN_PALM_POSE` | `NO_GESTURE_IDLE` | **2** | 54.5% | `lm8_u` (+0.32σ), `lm11_u` (-1.00σ) |
| 5 | `FOUR_FINGER_POSE` | `OPEN_PALM_POSE` | **2** | 54.2% | `angle_cos_thumb_ip` (+6.21σ), `lm3_u` (+1.63σ) |
| 6 | `ZOOM_L_POSE` | `FIST_IDLE_POSE` | **2** | 98.9% | `lm13_v` (+4.38σ), `lm9_v` (+4.33σ) |
| 7 | `POINT_POSE` | `TWO_FINGER_SCROLL_POSE` | **2** | 59.4% | `lm14_u` (-3.83σ), `lm10_u` (-3.69σ) |
| 8 | `NO_GESTURE_IDLE` | `SHAKA_BRIGHTNESS_POSE` | **1** | 88.8% | `angle_cos_index_dip` (+9.49σ), `angle_cos_middle_dip` (+4.55σ) |