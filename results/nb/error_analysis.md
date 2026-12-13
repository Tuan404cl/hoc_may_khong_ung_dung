# Phân tích Kết quả & Trường hợp Dự đoán sai - Gaussian Naive Bayes (GNB)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `96.58%` | **5-Fold Group CV:** `96.56% ± 0.24%`
- **Precision (Macro):** `96.74%` (CV: `96.68%`)
- **Recall (Macro):** `96.58%` (CV: `96.56%`)
- **F1-Score (Macro):** `96.55%` (CV: `96.53%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`113` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.1892 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **43** | 98.6% | `lm1_u` (+0.39σ), `lm12_u` (-1.67σ) |
| 2 | `ZOOM_L_POSE` | `POINT_POSE` | **13** | 91.5% | `dist_thumb_ring_norm` (-1.55σ), `lm5_u` (-1.57σ) |
| 3 | `NO_GESTURE_IDLE` | `FIST_IDLE_POSE` | **11** | 100.0% | `lm9_v` (+2.66σ), `angle_cos_index_pip` (+2.58σ) |
| 4 | `FOUR_FINGER_POSE` | `OPEN_PALM_POSE` | **7** | 95.4% | `thumb_outward_ratio` (+1.83σ), `angle_cos_thumb_mcp` (-1.49σ) |
| 5 | `POINT_POSE` | `NO_GESTURE_IDLE` | **4** | 97.0% | `lm10_u` (+0.81σ), `lm1_u` (-5.54σ) |
| 6 | `FIST_IDLE_POSE` | `NO_GESTURE_IDLE` | **3** | 99.9% | `lm18_v` (-3.05σ), `lm14_v` (-2.92σ) |
| 7 | `ZOOM_L_POSE` | `NO_GESTURE_IDLE` | **3** | 99.9% | `dist_index_middle_norm` (-2.34σ), `angle_cos_ring_dip` (+6.84σ) |
| 8 | `ZOOM_L_POSE` | `FIST_IDLE_POSE` | **3** | 100.0% | `lm10_v` (+3.55σ), `lm13_v` (+4.38σ) |