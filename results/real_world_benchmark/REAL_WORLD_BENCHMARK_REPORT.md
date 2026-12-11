# BÁO CÁO ĐÁNH GIÁ ZERO-SHOT TRÊN DỮ LIỆU THỰC TẾ (REAL-WORLD BENCHMARK)

> **Nguyên tắc kiểm định:** Giữ nguyên toàn bộ trọng số 5 mô hình ML (`models/*.pkl`) và mô hình MediaPipe (`models/hand_landmarker.task`), **không huấn luyện lại trên tập Test** và **không lọc trước ảnh lỗi** để đo chính xác độ tổng quát hóa ngoài thực tế. Mô hình mặc định hiện tại: **`LR`**.

---

## 1. TỔNG QUAN BỘ DỮ LIỆU KIỂM THỬ
- **HaGRIDv2 512px Official Test Split (RGB tĩnh, `RunningMode.IMAGE`):** `55,500` ảnh (`55,000` ảnh thuộc 9 lớp gốc + `500` ảnh `no_gesture`), tách biệt 100% với split `train`.
- **IPN Hand Official Test Split (Video webcam 640×480 @ 30fps, `RunningMode.VIDEO`):** `52` video liên tục từ 13 người dùng mới (`212,478` khung hình).

---

## 2. TẦNG 1 — TỶ LỆ PHÁT HIỆN BÀN TAY & HIỆU NĂNG MEDIAPIPE
- **HaGRIDv2 Raw RGB (`RunningMode.IMAGE`):** Phát hiện được `47,812/55,000` ảnh cử chỉ (**86.93%**); độ trễ TB `28.48 ms/ảnh` (~`35.1 FPS`); tỷ lệ MediaPipe phát hiện tay trên ảnh `no_gesture`: **90.00%**.
- **IPN Hand Video (`RunningMode.VIDEO`):** Phát hiện được `166,525/212,478` khung hình (**78.37%**); độ trễ TB `18.82 ms/frame` (~`53.1 FPS`).

---

## 3. TẦNG 2 & TẦNG 3 — SO SÁNH 5 MÔ HÌNH ML & CONTROLLER (SIM-TO-REAL GAP)

| Model Key   |   Holdout CSV Acc (%) |   HaGRID Raw RGB Acc (%) |   HaGRID Raw F1 (%) |   HaGRID Clean-View Acc (%) |   HaGRID Sim2Real Gap (%) |   HaGRID no_gesture Gated FPR (%) |   IPN Semantic Raw Acc (%) |   IPN Semantic Ctrl Acc (%) |   IPN D0X Raw FPR (%) |   IPN D0X Ctrl Active FPR (%) |   IPN Flicker Reduction (%) |
|:------------|----------------------:|-------------------------:|--------------------:|----------------------------:|--------------------------:|----------------------------------:|---------------------------:|----------------------------:|----------------------:|------------------------------:|----------------------------:|
| KNN         |                 98.18 |                    90.34 |               93.98 |                       98.59 |                      7.84 |                             16.44 |                      60.94 |                       64.95 |                 28.3  |                          6.21 |                       63.36 |
| DT          |                 95.97 |                    89.59 |               93.26 |                       98.07 |                      6.38 |                             20.22 |                      52.81 |                       62.31 |                 36.54 |                         10.35 |                       64.06 |
| NB          |                 94.85 |                    90.14 |               92.76 |                       98.39 |                      4.71 |                             53.33 |                      51.22 |                       53.27 |                 53.94 |                         18.69 |                       55.2  |
| LR          |                 98.21 |                    90.35 |               94.19 |                       98.55 |                      7.86 |                             11.78 |                      64.79 |                       68.93 |                 33.09 |                          8.89 |                       62.75 |
| SVM         |                 98.61 |                    90.3  |               94.19 |                       98.49 |                      8.31 |                             12.67 |                      53.65 |                       55.4  |                 23.87 |                          8.23 |                       56.64 |

### 3.1. Phân tách nguyên nhân suy giảm trên HaGRIDv2 Raw RGB (LR)
- **Toàn tập không lọc (Unfiltered Raw, `47,812` ảnh):** `90.35%` (Macro-F1: `94.19%`).
- **Nhóm góc nhìn chuẩn giải phẫu (`37,864` ảnh, chiếm `79.2%`):** **`98.55%`**.
- **Nhóm góc nghiêng nặng / che khuất / gập lửng (`9,948` ảnh, chiếm `20.8%`):** **`59.11%`**.
- **Nhận diện `no_gesture` vào Lớp 10 (`NO_GESTURE_IDLE`):** Recall `78.89%` | Gated Active FPR: `11.78%`.
- **Sai lệch tọa độ MediaPipe so với GT (`||mp - gt|| / L_palm`):** Ca đoán đúng = `0.048` | Ca đoán sai = `8.7363`.

### 3.2. Hiệu quả ổn định hóa & chống chạm nhầm (Anti-Midas-Touch) trên IPN Hand
- **Lớp trùng ngữ nghĩa (`B0A -> POINT`, `B0B -> TWO_FINGER_SCROLL`, `G10/G11 -> ZOOM_L`):**
  - LR Per-frame Raw: `64.79%` | Sau Controller (`CONFIRM_FRAMES=3` + `MIN_ML_CONFIDENCE=0.60`): `68.93%`.
  - Độ rung chuyển nhãn (*Flicker Rate*) khi trỏ (`B0A`/`B0B`) giảm **62.75%** (`4.19` -> `1.56` lần/giây).
- **Trên đoạn không cử chỉ (`D0X`):**
  - Tỷ lệ dự đoán sang lệnh hoạt động thô (Raw ML): `33.09%` -> Sau Confidence Gate: `25.43%`.
  - Tỷ lệ kích hoạt hành động Controller trên toàn bộ khung `D0X`: `8.89%` (lệnh OS rời rạc nhầm: `23.11` lần/phút).

---

## 4. SO SÁNH BEFORE (v1 OVERFIT) VS AFTER (v2 ANTI-OVERFIT)

| Mô hình | HaGRID Raw (v1 → v2) | HaGRID Hard (v1 → v2) | `no_gesture` FPR (v1 → v2) | IPN Semantic Ctrl (v1 → v2) | IPN `D0X` Ctrl FPR (v1 → v2) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | 90.53% → **90.34%** | 56.62% → **58.94%** | 90.89% → **16.44%** | 64.03% → **64.95%** | 13.64% → **6.21%** |
| **DT** | 80.76% → **89.59%** | 7.96% → **57.33%** | 84.67% → **20.22%** | 53.42% → **62.31%** | 20.42% → **10.35%** |
| **NB** | 86.98% → **90.14%** | 39.63% → **58.75%** | 99.11% → **53.33%** | 47.79% → **53.27%** | 37.50% → **18.69%** |
| **LR** | 87.81% → **90.35%** | 42.27% → **59.11%** | 82.89% → **11.78%** | 66.92% → **68.93%** | 16.38% → **8.89%** |
| **SVM** | 87.39% → **90.30%** | 41.88% → **59.11%** | 93.78% → **12.67%** | 52.85% → **55.40%** | 24.80% → **8.23%** |

### 4.1. Hiệu quả Controller Safeguards v2.1 (Wrist-Velocity Gate + Geometric Pinch Guard + Minimal Profile) trên IPN Hand

| Mô hình | v2 Pre-Guards `D0X` FPR | v2.1 Full + Guards `D0X` FPR | v2.1 Minimal + Guards `D0X` FPR | OS Triggers/phút (v2 → Full → Minimal) |
| :---: | :---: | :---: | :---: | :---: |
| **KNN** | 6.17% | **6.21%** | **5.68%** | `17.56` → `17.94` → **`14.75`** |
| **DT** | 7.12% | **10.35%** | **9.85%** | `19.26` → `25.55` → **`22.92`** |
| **NB** | 14.90% | **18.69%** | **17.85%** | `30.91` → `33.19` → **`28.01`** |
| **LR** | 8.18% | **8.89%** | **8.44%** | `21.09` → `23.11` → **`19.96`** |
| **SVM** | 6.36% | **8.23%** | **7.85%** | `16.58` → `19.77` → **`18.03`** |

---

## 5. MINH CHỨNG TRỰC QUAN
- Biểu đồ Sim-to-Real Gap: `sim2real_gap_chart.png`
- Biểu đồ Before (v1) vs After (v2): `before_vs_after_v1_v2.png`
- Ma trận nhầm lẫn 5 mô hình trên HaGRIDv2 Raw RGB: `hagrid_raw_confusion_matrices.png`
- Phân bố 14 lớp IPN Hand & FPR / Flicker: `ipn_hand_confusion_and_fpr.png`
- Gallery 12 mẫu dự đoán sai thực tế: `error_gallery.png`
- 3 Video Overlay kiểm chứng trực tiếp: `overlay_sample_1.mp4`, `overlay_sample_2.mp4`, `overlay_sample_3.mp4`
