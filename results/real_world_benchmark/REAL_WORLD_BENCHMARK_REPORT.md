# BÁO CÁO ĐÁNH GIÁ ZERO-SHOT TRÊN DỮ LIỆU THỰC TẾ (REAL-WORLD BENCHMARK)

> **Nguyên tắc kiểm định:** Giữ nguyên toàn bộ trọng số 5 mô hình ML (`models/*.pkl`) và mô hình MediaPipe (`models/hand_landmarker.task`), **không huấn luyện lại trên tập Test** và **không lọc trước ảnh lỗi** để đo chính xác độ tổng quát hóa ngoài thực tế. Mô hình mặc định hiện tại: **`LR`**.

---

## 1. TỔNG QUAN BỘ DỮ LIỆU KIỂM THỬ
- **HaGRIDv2 512px Official Test Split (RGB tĩnh, `RunningMode.IMAGE`):** `55,500` ảnh (`55,000` ảnh thuộc 9 lớp gốc + `500` ảnh `no_gesture`), tách biệt 100% với split `train`.
- **IPN Hand Official Test Split (Video webcam 640×480 @ 30fps, `RunningMode.VIDEO`):** `52` video liên tục từ 13 người dùng mới (`212,478` khung hình).

---

## 2. TẦNG 1 — TỶ LỆ PHÁT HIỆN BÀN TAY & HIỆU NĂNG MEDIAPIPE
- **HaGRIDv2 Raw RGB (`RunningMode.IMAGE`):** Phát hiện được `47,811/55,000` ảnh cử chỉ (**86.93%**); độ trễ TB `28.30 ms/ảnh` (~`35.3 FPS`); tỷ lệ MediaPipe phát hiện tay trên ảnh `no_gesture`: **90.00%**.
- **IPN Hand Video (`RunningMode.VIDEO`):** Phát hiện được `166,525/212,478` khung hình (**78.37%**); độ trễ TB `18.82 ms/frame` (~`53.1 FPS`).

---

## 3. TẦNG 2 & TẦNG 3 — SO SÁNH 5 MÔ HÌNH ML & CONTROLLER (SIM-TO-REAL GAP)

| Model Key   |   Holdout CSV Acc (%) |   HaGRID Raw RGB Acc (%) |   HaGRID Raw F1 (%) |   HaGRID Clean-View Acc (%) |   HaGRID Sim2Real Gap (%) |   HaGRID no_gesture Gated FPR (%) |   IPN Semantic Raw Acc (%) |   IPN Semantic Ctrl Acc (%) |   IPN D0X Raw FPR (%) |   IPN D0X Ctrl Active FPR (%) |   IPN Flicker Reduction (%) |
|:------------|----------------------:|-------------------------:|--------------------:|----------------------------:|--------------------------:|----------------------------------:|---------------------------:|----------------------------:|----------------------:|------------------------------:|----------------------------:|
| KNN         |                 98.18 |                    91.05 |               94.51 |                       98.69 |                      7.13 |                             16.89 |                      60.93 |                       63.86 |                 17.41 |                          2.56 |                       60.13 |
| DT          |                 96.61 |                    89.96 |               93.73 |                       97.89 |                      6.65 |                              8.89 |                      63.14 |                       68.46 |                 21.19 |                          2.91 |                       64.16 |
| NB          |                 96.58 |                    90.92 |               93.9  |                       98.64 |                      5.66 |                             45.78 |                      50.81 |                       51.89 |                 18.43 |                          2.75 |                       51.4  |
| LR          |                 98.52 |                    91.05 |               94.66 |                       98.68 |                      7.47 |                             11.33 |                      65.58 |                       68.31 |                 16.91 |                          2.96 |                       61.56 |
| SVM         |                 98.82 |                    91.04 |               94.69 |                       98.65 |                      7.78 |                             12.22 |                      54.14 |                       55.44 |                 10.83 |                          2.46 |                       54.87 |

### 3.1. Phân tách nguyên nhân suy giảm trên HaGRIDv2 Raw RGB (LR)
- **Toàn tập không lọc (Unfiltered Raw, `47,811` ảnh):** `91.05%` (Macro-F1: `94.66%`).
- **Nhóm góc nhìn chuẩn giải phẫu (`39,556` ảnh, chiếm `82.7%`):** **`98.68%`**.
- **Nhóm góc nghiêng nặng / che khuất / gập lửng (`8,255` ảnh, chiếm `17.3%`):** **`54.52%`**.
- **Nhận diện `no_gesture` vào Lớp 10 (`NO_GESTURE_IDLE`):** Recall `82.22%` | Gated Active FPR: `11.33%`.
- **Sai lệch tọa độ MediaPipe so với GT (`||mp - gt|| / L_palm`):** Ca đoán đúng = `0.0433` | Ca đoán sai = `8.4759`.

### 3.2. Hiệu quả ổn định hóa & chống chạm nhầm (Anti-Midas-Touch) trên IPN Hand
- **Lớp trùng ngữ nghĩa (`B0A -> POINT`, `B0B -> TWO_FINGER_SCROLL`, `G10/G11 -> ZOOM_L`):**
  - LR Per-frame Raw: `65.58%` | Sau Controller (`CONFIRM_FRAMES=3` + `MIN_ML_CONFIDENCE=0.60`): `68.31%`.
  - Độ rung chuyển nhãn (*Flicker Rate*) khi trỏ (`B0A`/`B0B`) giảm **61.56%** (`3.46` -> `1.33` lần/giây).
- **Trên đoạn không cử chỉ (`D0X`):**
  - Tỷ lệ dự đoán sang lệnh hoạt động thô (Raw ML): `16.91%` -> Sau Confidence Gate: `12.98%`.
  - Tỷ lệ kích hoạt hành động Controller trên toàn bộ khung `D0X`: `2.96%` (lệnh OS rời rạc nhầm: `13.83` lần/phút).

---

## 4. SO SÁNH BEFORE (v1 OVERFIT) VS AFTER (v2 ANTI-OVERFIT)

| Mô hình | HaGRID Raw (v1 → v2) | HaGRID Hard (v1 → v2) | `no_gesture` FPR (v1 → v2) | IPN Semantic Ctrl (v1 → v2) | IPN `D0X` Ctrl FPR (v1 → v2) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | 90.53% → **91.05%** | 56.62% → **54.48%** | 90.89% → **16.89%** | 64.03% → **63.86%** | 13.64% → **2.56%** |
| **DT** | 80.76% → **89.96%** | 7.96% → **51.98%** | 84.67% → **8.89%** | 53.42% → **68.46%** | 20.42% → **2.91%** |
| **NB** | 86.98% → **90.92%** | 39.63% → **53.94%** | 99.11% → **45.78%** | 47.79% → **51.89%** | 37.50% → **2.75%** |
| **LR** | 87.81% → **91.05%** | 42.27% → **54.52%** | 82.89% → **11.33%** | 66.92% → **68.31%** | 16.38% → **2.96%** |
| **SVM** | 87.39% → **91.04%** | 41.88% → **54.57%** | 93.78% → **12.22%** | 52.85% → **55.44%** | 24.80% → **2.46%** |

### 4.1. Hiệu quả Controller Safeguards v2.1 (Wrist-Velocity Gate + Geometric Pinch Guard + Minimal Profile) trên IPN Hand

| Mô hình | v2 Pre-Guards `D0X` FPR | v2.1 Full + Guards `D0X` FPR | v2.1 Minimal + Guards `D0X` FPR | OS Triggers/phút (v2 → Full → Minimal) |
| :---: | :---: | :---: | :---: | :---: |
| **KNN** | 6.17% | **2.56%** | **2.11%** | `17.56` → `15.66` → **`13.36`** |
| **DT** | 7.12% | **2.91%** | **2.48%** | `19.26` → `15.88` → **`13.70`** |
| **NB** | 14.90% | **2.75%** | **1.95%** | `30.91` → `16.36` → **`12.31`** |
| **LR** | 8.18% | **2.96%** | **2.61%** | `21.09` → `13.83` → **`12.25`** |
| **SVM** | 6.36% | **2.46%** | **2.05%** | `16.58` → `13.77` → **`12.54`** |

---

## 5. MINH CHỨNG TRỰC QUAN
- Biểu đồ Sim-to-Real Gap: `sim2real_gap_chart.png`
- Biểu đồ Before (v1) vs After (v2): `before_vs_after_v1_v2.png`
- Ma trận nhầm lẫn 5 mô hình trên HaGRIDv2 Raw RGB: `hagrid_raw_confusion_matrices.png`
- Phân bố 14 lớp IPN Hand & FPR / Flicker: `ipn_hand_confusion_and_fpr.png`
- Gallery 12 mẫu dự đoán sai thực tế: `error_gallery.png`
- 3 Video Overlay kiểm chứng trực tiếp: `overlay_sample_1.mp4`, `overlay_sample_2.mp4`, `overlay_sample_3.mp4`
