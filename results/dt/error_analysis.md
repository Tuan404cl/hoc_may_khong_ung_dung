# Phân tích Kết quả & Trường hợp Dự đoán sai - Decision Tree (CART, max_depth=12)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `92.50%` | **5-Fold Group CV:** `92.40% ± 0.66%`
- **Precision (Macro):** `92.60%` (CV: `92.48%`)
- **Recall (Macro):** `92.50%` (CV: `92.40%`)
- **F1-Score (Macro):** `92.51%` (CV: `92.40%`)
- **Tổng số mẫu kiểm thử:** `1200` mẫu (`90` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `0.0683 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **7** | 100.0% | `lm13_v` (-1.48σ), `ring_up` (-2.09σ) |
| 2 | `POINT_POSE` | `PINCH_MIDDLE_POSE` | **7** | 100.0% | `lm9_v` (-2.70σ), `pinch_index_vs_middle_ratio` (+2.59σ) |
| 3 | `OPEN_PALM_POSE` | `FOUR_FINGER_POSE` | **6** | 99.8% | `lm2_u` (-2.65σ), `lm3_u` (-2.82σ) |
| 4 | `ZOOM_L_POSE` | `POINT_POSE` | **6** | 94.4% | `angle_cos_index_dip` (+3.13σ), `angle_cos_middle_dip` (+2.35σ) |
| 5 | `FIST_IDLE_POSE` | `PINCH_INDEX_POSE` | **5** | 100.0% | `angle_cos_index_dip` (+3.50σ), `lm1_u` (-2.04σ) |
| 6 | `TWO_FINGER_SCROLL_POSE` | `FIST_IDLE_POSE` | **4** | 100.0% | `lm18_u` (+0.19σ), `angle_cos_index_pip` (+1.69σ) |
| 7 | `FIST_IDLE_POSE` | `THREE_FINGER_POSE` | **3** | 66.7% | `angle_cos_thumb_mcp` (+3.68σ), `ring_up` (+2.13σ) |
| 8 | `FIST_IDLE_POSE` | `PINCH_MIDDLE_POSE` | **3** | 100.0% | `angle_cos_index_dip` (+2.85σ), `index_up` (+2.05σ) |