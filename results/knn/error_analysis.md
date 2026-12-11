# Phân tích Kết quả & Trường hợp Dự đoán sai - K-Nearest Neighbors (KNN, k=7)

## 1. Chỉ số Đánh giá Tổng quát (Tập Test Độc lập Nhóm Khung xương & 5-Fold Group CV)
- **Phương pháp chia dữ liệu:** `StratifiedGroupKFold(n_splits=5)`
- **Holdout Accuracy:** `98.18%` | **5-Fold Group CV:** `97.81% ± 0.25%`
- **Precision (Macro):** `98.19%` (CV: `97.82%`)
- **Recall (Macro):** `98.18%` (CV: `97.81%`)
- **F1-Score (Macro):** `98.17%` (CV: `97.79%`)
- **Tổng số mẫu kiểm thử:** `3300` mẫu (`60` mẫu dự đoán sai)
- **Độ trễ suy luận đơn khung hình:** `1.4307 ms/frame`

## 2. Top các Cặp Cử chỉ Nhầm lẫn & Đặc trưng Lệch Thực tế
| Hạng | Nhãn Thực tế | Dự đoán Nhầm | Số mẫu | Độ tin cậy TB | Đặc trưng lệch mạnh nhất (z-score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `NO_GESTURE_IDLE` | `OPEN_PALM_POSE` | **10** | 78.1% | `lm5_u` (-0.71σ), `lm13_u` (-1.47σ) |
| 2 | `THREE_FINGER_POSE` | `FOUR_FINGER_POSE` | **7** | 96.0% | `angle_cos_pinky_pip` (-1.96σ), `pinky_ext` (+1.87σ) |
| 3 | `NO_GESTURE_IDLE` | `SHAKA_BRIGHTNESS_POSE` | **4** | 78.5% | `lm12_u` (-5.14σ), `lm16_u` (-4.82σ) |
| 4 | `NO_GESTURE_IDLE` | `PINCH_INDEX_POSE` | **4** | 71.4% | `lm5_v` (+3.48σ), `lm9_v` (+3.25σ) |
| 5 | `PINCH_INDEX_POSE` | `NO_GESTURE_IDLE` | **4** | 70.3% | `lm1_u` (-1.33σ), `lm16_u` (+1.69σ) |
| 6 | `NO_GESTURE_IDLE` | `POINT_POSE` | **3** | 51.1% | `lm1_v` (-8.03σ), `lm2_v` (-7.92σ) |
| 7 | `POINT_POSE` | `NO_GESTURE_IDLE` | **3** | 100.0% | `middle_tip_palm_ratio` (+3.37σ), `lm16_u` (-2.91σ) |
| 8 | `NO_GESTURE_IDLE` | `FIST_IDLE_POSE` | **2** | 71.1% | `lm9_v` (+3.81σ), `lm13_v` (+4.69σ) |