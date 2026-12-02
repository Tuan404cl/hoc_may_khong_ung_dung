# Phân tích Kết quả & Trường hợp Dự đoán sai - Logistic Regression (Multinomial L2)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `97.42%` | **5-Fold Group CV:** `97.05% ± 0.44%`
- **Precision (Macro):** `97.44%` (CV: `97.09%`)
- **Recall (Macro):** `97.42%` (CV: `97.05%`)
- **F1-Score (Macro):** `97.42%` (CV: `97.05%`)
- **Tổng số mẫu kiểm thử:** `1200` mẫu (`31` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.0846 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `PINCH_MIDDLE_POSE` | `POINT_POSE` | **3** | 63.1% | `angle_cos_middle_dip` (+2.93σ), `lm2_v` (-2.38σ) |
| 2 | `FIST_IDLE_POSE` | `PINCH_MIDDLE_POSE` | **2** | 73.0% | `angle_cos_index_dip` (+3.42σ), `angle_cos_thumb_mcp` (+0.75σ) |
| 3 | `FIST_IDLE_POSE` | `POINT_POSE` | **2** | 76.3% | `lm18_v` (-2.88σ), `lm14_v` (-2.77σ) |
| 4 | `OPEN_PALM_POSE` | `SHAKA_BRIGHTNESS_POSE` | **2** | 66.9% | `angle_cos_middle_dip` (+3.17σ), `lm17_u` (-3.75σ) |
| 5 | `OPEN_PALM_POSE` | `FOUR_FINGER_POSE` | **2** | 89.1% | `lm4_u` (-3.39σ), `lm3_u` (-3.50σ) |
| 6 | `ZOOM_L_POSE` | `PINCH_MIDDLE_POSE` | **2** | 66.5% | `angle_cos_index_dip` (+3.16σ), `pinky_up` (+2.18σ) |
| 7 | `POINT_POSE` | `TWO_FINGER_SCROLL_POSE` | **2** | 71.8% | `dist_index_middle_norm` (+4.99σ), `dist_thumb_index_norm` (+2.96σ) |
| 8 | `FIST_IDLE_POSE` | `THREE_FINGER_POSE` | **1** | 86.8% | `ring_up` (+2.13σ), `index_up` (+2.05σ) |