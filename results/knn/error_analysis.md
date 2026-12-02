# Phân tích Kết quả & Trường hợp Dự đoán sai - K-Nearest Neighbors (KNN, k=5)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `95.67%` | **5-Fold Group CV:** `95.02% ± 0.78%`
- **Precision (Macro):** `95.73%` (CV: `95.12%`)
- **Recall (Macro):** `95.67%` (CV: `95.02%`)
- **F1-Score (Macro):** `95.67%` (CV: `95.03%`)
- **Tổng số mẫu kiểm thử:** `1200` mẫu (`52` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `1.0042 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `POINT_POSE` | `ZOOM_L_POSE` | **6** | 56.0% | `lm9_v` (-0.57σ), `lm13_v` (-0.52σ) |
| 2 | `SHAKA_BRIGHTNESS_POSE` | `PINCH_INDEX_POSE` | **5** | 66.7% | `angle_cos_index_dip` (+2.97σ), `lm17_v` (-2.75σ) |
| 3 | `ZOOM_L_POSE` | `POINT_POSE` | **5** | 51.4% | `lm4_v` (-3.94σ), `lm3_v` (-3.32σ) |
| 4 | `ZOOM_L_POSE` | `PINCH_INDEX_POSE` | **4** | 56.1% | `angle_cos_index_dip` (+3.63σ), `angle_cos_middle_dip` (+2.45σ) |
| 5 | `POINT_POSE` | `PINCH_MIDDLE_POSE` | **4** | 64.0% | `angle_cos_middle_dip` (+0.20σ), `lm7_u` (+0.34σ) |
| 6 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **3** | 33.5% | `lm19_v` (-3.88σ), `lm17_v` (-3.92σ) |
| 7 | `FOUR_FINGER_POSE` | `THREE_FINGER_POSE` | **2** | 66.1% | `lm13_v` (-2.37σ), `lm17_v` (-2.28σ) |
| 8 | `THREE_FINGER_POSE` | `TWO_FINGER_SCROLL_POSE` | **2** | 77.8% | `angle_cos_ring_dip` (+3.18σ), `ring_up` (-2.09σ) |