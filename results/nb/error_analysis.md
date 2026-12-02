# Phân tích Kết quả & Trường hợp Dự đoán sai - Gaussian Naive Bayes (GNB)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `86.00%` | **5-Fold Group CV:** `86.40% ± 1.35%`
- **Precision (Macro):** `87.57%` (CV: `88.14%`)
- **Recall (Macro):** `86.00%` (CV: `86.40%`)
- **F1-Score (Macro):** `85.93%` (CV: `86.30%`)
- **Tổng số mẫu kiểm thử:** `1200` mẫu (`168` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.1673 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `PINCH_INDEX_POSE` | `FIST_IDLE_POSE` | **45** | 94.0% | `lm2_u` (+1.49σ), `lm3_u` (+1.32σ) |
| 2 | `ZOOM_L_POSE` | `POINT_POSE` | **26** | 94.7% | `thumb_up` (-1.69σ), `lm18_u` (+1.67σ) |
| 3 | `FOUR_FINGER_POSE` | `OPEN_PALM_POSE` | **17** | 94.6% | `lm15_v` (+1.07σ), `lm16_v` (+1.15σ) |
| 4 | `POINT_POSE` | `ZOOM_L_POSE` | **9** | 96.5% | `lm10_u` (+1.45σ), `lm2_v` (-2.82σ) |
| 5 | `POINT_POSE` | `PINCH_MIDDLE_POSE` | **8** | 81.7% | `pinch_index_vs_middle_ratio` (+2.43σ), `lm18_v` (+0.31σ) |
| 6 | `TWO_FINGER_SCROLL_POSE` | `FIST_IDLE_POSE` | **5** | 87.9% | `lm13_u` (-2.13σ), `lm17_u` (-2.06σ) |
| 7 | `PINCH_MIDDLE_POSE` | `FIST_IDLE_POSE` | **5** | 81.2% | `lm17_u` (-1.77σ), `lm5_u` (+1.80σ) |
| 8 | `PINCH_MIDDLE_POSE` | `POINT_POSE` | **5** | 83.7% | `pinch_index_vs_middle_ratio` (-2.59σ), `angle_cos_index_pip` (+2.05σ) |