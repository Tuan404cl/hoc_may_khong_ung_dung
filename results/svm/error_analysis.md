# Phân tích Kết quả & Trường hợp Dự đoán sai - Support Vector Machine (RBF Kernel)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `98.82%` | **5-Fold Group CV:** `98.66% ± 0.13%`
- **Precision (Macro):** `98.84%` (CV: `98.68%`)
- **Recall (Macro):** `98.82%` (CV: `98.66%`)
- **F1-Score (Macro):** `98.82%` (CV: `98.66%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`39` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `1.4105 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **12** | 98.1% | `lm18_u` (-1.50σ), `lm17_u` (-1.45σ) |
| 2 | `NO_GESTURE_IDLE` | `FIST_IDLE_POSE` | **3** | 98.5% | `lm9_v` (+2.91σ), `lm5_u` (+2.50σ) |
| 3 | `ZOOM_L_POSE` | `FIST_IDLE_POSE` | **3** | 96.4% | `lm10_v` (+3.55σ), `lm13_v` (+4.38σ) |
| 4 | `FIST_IDLE_POSE` | `NO_GESTURE_IDLE` | **2** | 86.2% | `lm14_u` (+5.91σ), `lm18_u` (+5.46σ) |
| 5 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **2** | 97.3% | `angle_cos_pinky_pip` (-1.98σ), `thumb_outward_ratio` (+1.94σ) |
| 6 | `ZOOM_L_POSE` | `NO_GESTURE_IDLE` | **2** | 95.0% | `lm13_u` (+3.86σ), `lm1_u` (-3.84σ) |
| 7 | `POINT_POSE` | `NO_GESTURE_IDLE` | **2** | 95.9% | `lm14_u` (-3.83σ), `lm10_u` (-3.69σ) |
| 8 | `NO_GESTURE_IDLE` | `POINT_POSE` | **1** | 98.6% | `dist_index_middle_norm` (+1.83σ), `pinch_index_vs_middle_ratio` (+1.73σ) |