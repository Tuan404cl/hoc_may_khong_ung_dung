# Phân tích Kết quả & Trường hợp Dự đoán sai - Support Vector Machine (RBF Kernel)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `97.92%` | **5-Fold Group CV:** `97.42% ± 0.63%`
- **Precision (Macro):** `97.93%` (CV: `97.45%`)
- **Recall (Macro):** `97.92%` (CV: `97.42%`)
- **F1-Score (Macro):** `97.92%` (CV: `97.42%`)
- **Tổng số mẫu kiểm thử:** `1200` mẫu (`25` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `1.5457 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `POINT_POSE` | `ZOOM_L_POSE` | **4** | 80.4% | `lm10_u` (+0.33σ), `dist_index_middle_norm` (+4.29σ) |
| 2 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **3** | 92.7% | `lm17_v` (-3.36σ), `lm18_v` (-3.32σ) |
| 3 | `PINCH_MIDDLE_POSE` | `POINT_POSE` | **3** | 89.6% | `angle_cos_middle_dip` (+2.93σ), `lm2_v` (-2.38σ) |
| 4 | `FIST_IDLE_POSE` | `THREE_FINGER_POSE` | **1** | 90.7% | `ring_up` (+2.13σ), `index_up` (+2.05σ) |
| 5 | `FIST_IDLE_POSE` | `TWO_FINGER_SCROLL_POSE` | **1** | 61.8% | `lm13_v` (-3.58σ), `lm17_v` (-3.34σ) |
| 6 | `FIST_IDLE_POSE` | `PINCH_MIDDLE_POSE` | **1** | 90.2% | `angle_cos_index_dip` (+3.35σ), `index_up` (+2.05σ) |
| 7 | `THREE_FINGER_POSE` | `TWO_FINGER_SCROLL_POSE` | **1** | 94.4% | `angle_cos_ring_dip` (+3.18σ), `ring_up` (-2.09σ) |
| 8 | `ZOOM_L_POSE` | `PINCH_MIDDLE_POSE` | **1** | 94.9% | `angle_cos_index_dip` (+3.35σ), `angle_cos_ring_dip` (+2.42σ) |