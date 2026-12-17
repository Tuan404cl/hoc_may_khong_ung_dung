<div align="center">

# Touchless Virtual Mouse & Windows Touchscreen Gestures

**Hệ thống Cử chỉ Tự nhiên 11 Lớp Chuẩn HMI (v2.4) — MediaPipe / ONNX GPU + 5 Mô hình Học máy Độc lập**

Nâng cấp toàn diện bài báo *Koduru et al. (IJCOPE 2026)* lên tương tác không chạm chuẩn *Point & Pinch* + *Windows Precision Touchpad*, tích hợp bộ lọc One-Euro 21-Landmark, 3D Depth Guard, Progressive Anchored Rate-Control và gói chạy ngay không cần tải lại dữ liệu.

![Version](https://img.shields.io/badge/Version-v2.4-2563eb?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![OS](https://img.shields.io/badge/OS-Windows%2010%2F11-0078d6?style=flat-square&logo=windows&logoColor=white)
![Gestures](https://img.shields.io/badge/Gestures-11%20Classes-10b981?style=flat-square)
![ML Models](https://img.shields.io/badge/ML%20Models-KNN%20%7C%20DT%20%7C%20NB%20%7C%20LR%20%7C%20SVM-f59e0b?style=flat-square)
![Tests](https://img.shields.io/badge/Pytest-86%20Passed-16a34a?style=flat-square)

[⚡ Chạy ngay](#-chạy-ngay-trong-30-giây--zero-driver-client) •
[🖐️ Bảng 11 Cử chỉ](#️-bảng-tra-cứu-11-cử-chỉ-gesture-reference) •
[📊 So sánh 5 Mô hình](#-kiến-trúc-nổi-bật--so-sánh-5-mô-hình-học-máy) •
[📁 Cấu trúc Dự án](#-cấu-trúc-dự-án--bộ-sản-phẩm-nộp) •
[🛠️ Lệnh CLI & Kiểm thử](#️-hướng-dẫn-cli--kiểm-thử)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/presentation_assets/hero_touchless.png" width="420" alt="Minh họa hệ thống nhận diện bàn tay không chạm 21 điểm mốc trên màn hình Windows">
      <br><sub><b>Tương tác không chạm 21-Landmark</b> — Nhận diện thời gian thực qua Webcam</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/demo_hud_preview.png" width="420" alt="Giao diện HUD Pinned Debug UI và bảng đấu trực tiếp 5 mô hình ML">
      <br><sub><b>Pinned Debug UI & 5-Model Live Arena</b> — Theo dõi độ tin cậy & Active ROI</sub>
    </td>
  </tr>
</table>

</div>

---

## ⚡ Chạy ngay trong 30 giây — Zero-Driver Client

Repo đã đóng gói sẵn **toàn bộ trọng số 5 mô hình đã huấn luyện** (`models/*.pkl`), **mô hình theo dõi bàn tay** (`models/hand_landmarker.task`, `models/*.onnx`) và **bộ dữ liệu 16,500 mẫu** (`data/hand_gestures_dataset.csv`) để tự động tái tạo trọng số offline (*self-healing refit*) nếu phiên bản `scikit-learn` giữa các máy khác nhau.

```powershell
git clone --depth 1 https://github.com/Tuan404cl/hoc_may_khong_ung_dung.git
cd hoc_may_khong_ung_dung
.\run_demo.bat
```

- Lần đầu chạy, `run_demo.bat` sẽ tự tạo môi trường `.venv` (ưu tiên Python 3.10–3.12 có Tkinter), cài đặt gọn nhẹ `requirements-runtime.txt` và mở giao diện điều khiển ngay lập tức.
- Bạn cũng có thể **nhấp đúp `run_demo.bat`** trong File Explorer để khởi chạy ứng dụng, hoặc chạy **`run_recorder.bat`** để mở công cụ ghi & đánh giá bộ test Webcam thực tế.

---

## 🖐️ Bảng tra cứu 11 Cử chỉ (Gesture Reference)

Hệ thống chuẩn hóa **11 lớp tư thế trực giao** (`POSE_CLASSES` 0–10): tách biệt rõ giữa nhóm điều khiển con trỏ cốt lõi (`0–3`), nhóm đa nhiệm/hệ thống Windows (`4–8`) và nhóm khóa nghỉ chống chạm nhầm (`9–10`).

<div align="center">
  <img src="docs/presentation_assets/gesture_skeletons_grid.png" width="820" alt="Sơ đồ khung xương giải phẫu 11 lớp cử chỉ tay từ mẫu thực tế HaGRIDv2">
</div>

| ID | Tên lớp (`Class`) | Tư thế tay (Ngón tay) | Thao tác / Chuyển động | Hành động Windows (`OS Action`) | Profile |
| :---: | :--- | :--- | :--- | :--- | :---: |
| `0` | `POINT_POSE` | `[0,1,0,0,0]` Chỉ 1 ngón Trỏ | Di chuyển đầu ngón trỏ (tự đóng băng khi chuẩn bị chụm) | Di chuyển con trỏ chuột (*Absolute ROI* / *Relative Trackpad*) | `Full & Minimal` |
| `1` | `PINCH_INDEX_POSE` | Chụm Cái + Trỏ (Giữa, Áp út, Út duỗi — dáng OK) | Chạm nhanh / Chụm 2 nhịp (`≤ 0.45s`) / Giữ `≥ 0.35s` + kéo | **Left Click** / **Double Click** / **Drag & Drop** (khóa neo con trỏ) | `Full & Minimal` |
| `2` | `PINCH_MIDDLE_POSE` | Chụm Cái + Giữa (Trỏ, Áp út, Út duỗi) | Chạm chụm (chốt 1 lệnh mỗi nhịp chụm) | **Right Click** (Menu chuột phải) | `Full & Minimal` |
| `3` | `TWO_FINGER_SCROLL_POSE` | `[0,1,1,0,0]` Giơ 2 ngón Trỏ + Giữa | Di chuyển lên/xuống hoặc trái/phải | **Cuộn Dọc / Cuộn Ngang** tỷ lệ thuận chuẩn *Precision Touchpad* | `Full & Minimal` |
| `4` | `ZOOM_L_POSE` | `[1,1,0,0,0]` Dáng chữ L (Cái + Trỏ) | Nâng/Hạ tay tịnh tiến (dừng `0.20s` = ngừng & đặt lại gốc) | **Phóng to (`Ctrl +`) / Thu nhỏ (`Ctrl -`)** lũy tiến | `Full` |
| `5` | `THREE_FINGER_POSE` | `[0,1,1,1,0]` Giơ 3 ngón (Trỏ + Giữa + Áp út) | Vuốt 4 hướng hoặc Giữ tĩnh `0.85s` | Lên: **Task View (`Win+Tab`)** · Xuống: **Desktop (`Win+D`)** · Phải/Trái: **`Alt+Tab` / `Alt+Shift+Tab`** · Giữ: **Search (`Win+S`)** | `Full` |
| `6` | `FOUR_FINGER_POSE` | `[0,1,1,1,1]` Giơ 4 ngón (trừ Cái) | Vuốt 4 hướng hoặc Giữ tĩnh `0.85s` | Phải/Trái: **Virtual Desktop (`Win+Ctrl+←/→`)** · Lên/Xuống: **Snap (`Win+↑/↓`)** · Giữ: **Action Center (`Win+A`)** | `Full` |
| `7` | `OPEN_PALM_POSE` | `[1,1,1,1,1]` Xòe 5 ngón tay | Nâng/Hạ tay tịnh tiến hoặc Vuốt sang Phải | Lên/Xuống: **Tăng / Giảm Âm lượng** · Vuốt Phải: **Widgets (`Win+W`)** | `Full` |
| `8` | `SHAKA_BRIGHTNESS_POSE` | `[1,0,0,0,1]` Dáng Shaka (Cái + Út) | Nâng/Hạ tay tịnh tiến (dừng `0.20s` = ngừng & đặt lại gốc) | **Tăng / Giảm Độ sáng màn hình (`±2%`/bước)** bất đồng bộ | `Full` |
| `9` | `FIST_IDLE_POSE` | `[0,0,0,0,0]` Nắm đấm | Giữ tay nghỉ / đặt lại vị trí (*Clutch*) | **Khóa an toàn (`CLUTCH_IDLE`)** — không phát lệnh OS | `Full & Minimal` |
| `10` | `NO_GESTURE_IDLE` | Tay nghỉ tự nhiên / chuyển tiếp | Trạng thái trung gian không ra lệnh | **Khiên Midas Touch (`NO_GESTURE_IDLE`)** — khóa mọi lệnh OS | `Full & Minimal` |

> [!TIP]
> **Cơ chế bảo vệ HMI & Phím tắt điều khiển nhanh:**
> - **Chống chạm nhầm & Giảm rung:** Tích hợp **3D Depth Guard** (lọc chụm ảo theo chiều sâu trục Z), **Pinch-Approach Freeze** (đóng băng con trỏ trước khi chạm), **Progressive Anchored Rate-Control** (điều chỉnh tốc độ Zoom/Âm lượng/Độ sáng theo khoảng cách từ tâm neo), xác nhận liên tiếp **3 frame**, **Wrist Velocity Gate**, **Swipe Recoil Lock (`0.90s`)** và **Post-Pinch Suppression (`0.45s`)**.
> - **Profile `Full` vs `Minimal`:** `Minimal` chỉ bật 6 lớp cốt lõi (`0, 1, 2, 3, 9, 10`) cho thao tác chuột mượt mà; `Full` mở toàn bộ 11 lớp đa nhiệm Windows.
> - **Phím tắt khi chạy chế độ OpenCV (`--classic-cv`):** `1`–`5` chuyển mô hình (`KNN/DT/NB/LR/SVM`), `m` đổi Profile (`Full ↔ Minimal`), `d` bật/tắt `Dry-Run`, `s` chuyển bộ lọc (`One-Euro ↔ EMA`), `q` / `ESC` để thoát.

---

## 📊 Kiến trúc Nổi bật & So sánh 5 Mô hình Học máy

- **66 đặc trưng bất biến xoay & lật gương:** Chuẩn hóa hệ trục trực giao Gram-Schmidt trên bàn tay + 5 độ duỗi mềm ngón tay (`soft_finger_extensions`) và bộ đo chụm 3D (`compute_3d_pinch_metrics`).
- **Làm mượt 2 tầng One-Euro:** Bộ lọc `LandmarkOneEuroSmoother` cho cả 21 mốc xương tay kết hợp `OneEuroCursorSmoother` + *Adaptive Hysteresis Deadzone* (hỗ trợ *Absolute ROI* và *Relative Trackpad*).
- **Dual Hand Tracker & Power Profiles:** Hỗ trợ chuyển đổi giữa **CPU MediaPipe** (`VIDEO` mode) và **GPU ONNX** (`DirectML/CUDA` kèm *Wrist-Occlusion ROI tracking*), cùng 3 cấu hình năng lượng `eco` (20 FPS) / `balanced` (30 FPS) / `performance` (60 FPS) và *Idle Standby*.
- **Dữ liệu chống rò rỉ (Anti-Leakage):** 16,500 mẫu (`1,500 × 11 lớp`) từ 9,388 `user_id` của HaGRIDv2 `train` split, đánh giá bằng **5-Fold `StratifiedGroupKFold`**.
- **Kiểm chứng Zero-Shot ngoài thực tế:** Đo kiểm trực tiếp trên **55,500 ảnh HaGRIDv2 Official Test** và **52 video IPN Hand Test** (giảm thiểu hiện tượng nhấp nháy & kích hoạt nhầm *D0X*).

| Mô hình | Holdout Acc (%) | 5-Fold Group CV (%) | HaGRID Clean-View (%) | IPN Hand Ctrl (%) | Single Infer (ms) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `KNN` (`k=7`, GEMV float32) | 98.18 | 98.22 ± 0.12 | 98.69 | 63.86 | 0.974 | Tối ưu suy luận ma trận GEMV |
| `DT` (`CART`, depth=10) | 96.61 | 96.65 ± 0.15 | 97.89 | 68.46 | 0.072 | Rẻ tính toán nhất, dễ diễn giải |
| `NB` (`Gaussian NB`) | 96.58 | 96.56 ± 0.24 | 98.64 | 51.89 | 0.189 | Baseline xác suất nhẹ |
| **`LR` (`Multinomial L2`) [Mặc định]** | **98.52** | **98.52 ± 0.22** | **98.68** | **68.31** | **0.081** | **Cân bằng tối ưu Độ chính xác / Độ trễ / Sim2Real** |
| `SVM` (`RBF Kernel`) | 98.82 | 98.66 ± 0.13 | 98.65 | 55.44 | 1.411 | Accuracy Holdout cao nhất, độ trễ cao hơn |

<details>
<summary>📈 Xem biểu đồ So sánh 5 Mô hình, Pareto Accuracy–Latency & Cải thiện Sim2Real (v1 → v2)</summary>

<div align="center">
  <img src="results/model_comparison_chart.png" width="760" alt="Biểu đồ cột so sánh độ chính xác 5 mô hình ML kèm sai số 5-Fold Group CV">
  <br><br>
  <img src="results/pareto_accuracy_latency.png" width="760" alt="Biểu đồ Pareto Accuracy vs Latency và kiểm định McNemar giữa 5 mô hình">
  <br><br>
  <img src="results/real_world_benchmark/before_vs_after_v1_v2.png" width="760" alt="So sánh kết quả kiểm thử Zero-Shot Before v1 vs After v2 trên HaGRIDv2 và IPN Hand">
</div>

</details>

---

## 📁 Cấu trúc Dự án & Bộ Sản phẩm Nộp

```text
Touch_less_screen_cuoi_ki/
├── run_demo.bat                          # Tự bootstrap .venv & mở Floating Debug UI (Windows Desktop)
├── run_recorder.bat                      # Mở công cụ ghi & đánh giá bộ test Webcam thực tế
├── requirements-runtime.txt              # Thư viện tối thiểu gọn nhẹ để chạy app (Zero-Driver Client)
├── requirements.txt                      # Đầy đủ thư viện train, benchmark và xuất báo cáo Word/PPTX
├── README.md                             # Tài liệu tổng quan, bảng 11 cử chỉ và hướng dẫn sử dụng
├── data/
│   ├── hand_gestures_dataset.csv         # Bộ dữ liệu 16,500 mẫu (1,500 x 11 lớp) x 66 đặc trưng từ 9,388 user_id
│   ├── dataset_cleaning_report.json      # Thống kê xây dựng dataset chống leakage & selection-bias
│   ├── user_settings.json                # Cấu hình HMI/Tracker lưu tự động theo người dùng
│   └── raw_keypoint_github.csv           # Dữ liệu dự phòng tải từ GitHub (kinivi)
├── models/                               # Trọng số 5 mô hình ML (.pkl & scaler), hand_landmarker.task & *.onnx
├── results/
│   ├── <knn|dt|nb|lr|svm>/               # metrics.json, confusion_matrix.png, error_analysis.md, misclassified.json
│   ├── real_world_benchmark/             # Báo cáo Zero-Shot 55,500 ảnh HaGRIDv2 + 52 video IPN Hand & biểu đồ Sim2Real
│   ├── model_comparison.csv              # Bảng tổng hợp Holdout & 5-Fold Group CV
│   ├── model_comparison_chart.png        # Biểu đồ cột so sánh 5 mô hình
│   ├── pareto_accuracy_latency.png       # Biểu đồ Pareto Accuracy vs Latency & kiểm định McNemar
│   ├── all_confusion_matrices.png        # Ma trận nhầm lẫn 11 lớp của 5 mô hình
│   ├── ablation_study.png                # Nghiên cứu cắt lớp đặc trưng (40D -> 56D -> 66D)
│   ├── smoothing_comparison.png          # Benchmark Raw vs EMA vs One-Euro Filter
│   └── demo_hud_preview.png              # Minh họa giao diện HUD & 5-Model Live Arena
├── docs/
│   ├── BAO_CAO_THUC_NGHIEM.md / .docx    # Báo cáo thực nghiệm 7 bước + Related Work (Markdown & Word VNU-UET)
│   ├── TAI_LIEU_TONG_HOP_TOAN_DIEN.md / .pdf # Tài liệu tổng hợp toàn diện hệ thống (Markdown & PDF)
│   ├── Thuyet_trinh_HMI_Touchless.pptx   # Bộ Slide thuyết trình PowerPoint 16:9 hoàn chỉnh
│   ├── SLIDE_OUTLINE.md                  # Dàn ý chi tiết các slides + Speaker Notes
│   ├── KICH_BAN_THUYET_TRINH.md          # Kịch bản thuyết trình bảo vệ đồ án
│   ├── QNA_BAO_VE.md                     # 20 câu hỏi phản biện & trả lời mẫu
│   └── presentation_assets/              # Bộ ảnh minh họa đồ họa phục vụ báo cáo & slide
├── src/
│   ├── config.py                         # Cấu hình 11 lớp (POSE_CLASSES), Power/Cursor Profiles & Guards
│   ├── user_settings.py                  # Đọc/lưu & kiểm định cấu hình người dùng
│   ├── features.py                       # 66 đặc trưng bất biến xoay (Gram-Schmidt) & 3D pinch metrics
│   ├── smoothing.py                      # EMA, 2D One-Euro + Adaptive Deadzone, 21-LM LandmarkOneEuroSmoother
│   ├── hand_tracker.py                   # Camera đa luồng, MediaPipe VIDEO mode & factory CPU/GPU backend
│   ├── onnx_hand_tracker.py              # GPU Hand Tracker (ONNX DirectML/CUDA + Wrist-Occlusion ROI)
│   ├── models/                           # 5 Module ML độc lập (KNN GEMV float32 + self-healing refit offline)
│   ├── controller.py                     # State Machine v2.4: Depth/Velocity/Pinch Guards & Progressive Rate
│   ├── floating_ui.py                    # Pinned Floating UI (5-Model Arena, Power/Backend/Cursor Modes, REC)
│   ├── virtual_mouse.py                  # Ứng dụng Webcam Real-time chính
│   ├── download_dataset.py               # Tạo dataset v2 từ HaGRIDv2 train split (chống leakage)
│   ├── collect_data.py                   # Hiệu chuẩn Webcam nhanh (burst SPACE + --retrain)
│   ├── evaluate_all.py & analysis.py     # Huấn luyện, đánh giá & xuất bộ biểu đồ khoa học
│   ├── benchmark_datasets.py & eval_real_world_benchmark.py # Kiểm chứng Zero-Shot HaGRIDv2 & IPN Hand
│   ├── test_dataset_io.py, test_recorder_ui.py & eval_custom_test.py # Ghi & chấm điểm test Webcam
│   ├── demo_recorder.py                  # Tạo ảnh HUD preview & video/GIF demo
│   └── build_deliverables.py             # Đồng bộ tự động .md, .docx, .pptx, Q&A từ results/
└── tests/                                # Bộ 86 Unit & Integration Tests tự động (pytest)
```

---

## 🛠️ Hướng dẫn CLI & Kiểm thử

### 1. Chạy Ứng dụng bằng dòng lệnh (PowerShell)

```powershell
# Chế độ xem thử an toàn với mô hình mặc định LR (chuyển sang Live OS ngay trên UI):
python -m src.virtual_mouse --model lr --dry-run

# Điều khiển chuột & cử chỉ Windows thật (Full 11 lớp + Guards):
python -m src.virtual_mouse --model lr --profile full

# Chế độ Minimal Mouse (chỉ Point/Pinch/Scroll/Idle, tắt cử chỉ đa nhiệm 4..8):
python -m src.virtual_mouse --model lr --profile minimal --dry-run

# Tùy chọn Power Profile (eco / balanced / performance) và Tracker Backend (cpu / gpu / auto):
python -m src.virtual_mouse --model lr --power balanced --backend auto --dry-run

# So sánh với SVM, bộ lọc EMA gốc bài báo hoặc cửa sổ OpenCV cổ điển:
python -m src.virtual_mouse --model svm --dry-run
python -m src.virtual_mouse --model lr --smoother ema --dry-run
python -m src.virtual_mouse --model lr --classic-cv --dry-run
```

### 2. Chạy Kiểm thử Tự động (86 Unit & Integration Tests)

```powershell
python -m pytest tests/ -v
```

<details>
<summary>⚙️ Tùy chọn nâng cao: Cài thư viện đầy đủ, tải lại Dataset, Train lại 5 Mô hình, Benchmark Zero-Shot & Xuất Báo cáo</summary>

#### Cài đặt đầy đủ thư viện nghiên cứu & xuất báo cáo
```powershell
pip install -r requirements.txt
```

#### Tải dữ liệu người thật HaGRIDv2 (`train` split) & Xây dựng Dataset 16,500 mẫu
```powershell
python -m src.download_dataset --source hagrid --samples-per-class 1500
# Hoặc dùng bộ GitHub nhẹ (3.6 MB):
# python -m src.download_dataset --source kinivi --samples-per-class 600
# Hoặc hiệu chuẩn riêng bàn tay qua Webcam:
# python -m src.collect_data --retrain
```

#### Huấn luyện & Đánh giá độc lập 5 Mô hình + Phân tích Khoa học
```powershell
python -m src.models.knn_model
python -m src.models.decision_tree_model
python -m src.models.naive_bayes_model
python -m src.models.logistic_regression_model
python -m src.models.svm_model

# Tổng hợp cả 5 mô hình & xuất toàn bộ biểu đồ khoa học (thêm --fast để bỏ qua phân tích sâu):
python -m src.evaluate_all
```

#### Kiểm chứng Zero-Shot Thực tế (55,500 ảnh HaGRIDv2 Test + 52 Video IPN Hand)
```powershell
python -m src.eval_real_world_benchmark --no-download --stage all
```

#### Sinh lại HUD Preview & Toàn bộ Bộ Sản phẩm Nộp (`.md`, `.docx`, `.pptx`)
```powershell
python -m src.demo_recorder
python -m src.build_deliverables
```

</details>
