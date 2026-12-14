# Touchless Virtual Mouse & Windows Touchscreen Gestures (MediaPipe + 5 Independent ML Models)

Dự án tái hiện và nâng cấp toàn diện bài báo khoa học **"Real-Time Hand Gesture Recognition for Touchless Computer Interaction: A MediaPipe-Based Virtual Mouse Implementation" (Koduru et al., IJCOPE 2026)** lên **Hệ thống Cử chỉ Tự nhiên 11 Lớp Chuẩn HMI (*Point & Pinch* + *Windows Precision Touchpad* + `NO_GESTURE_IDLE`)**, tích hợp **5 Module Thuật toán Học máy Độc lập có Regularization** (`KNN`, `Decision Tree`, `Naïve Bayes`, `Logistic Regression [Mặc định]`, `SVM`), **bộ dữ liệu chống rò rỉ & Selection-Bias (`StratifiedGroupKFold`, chỉ dùng split `train` của HaGRIDv2)**, **66 đặc trưng liên tục bất biến xoay/lật gương (`soft_finger_extensions`)**, **bộ lọc One-Euro thích nghi (CHI 2012)**, **Active ROI**, **5-Model Live Arena**, **kiểm chứng Zero-Shot thực tế (55,500 ảnh HaGRIDv2 + 52 video IPN Hand)** và **bộ sản phẩm nộp hoàn chỉnh (`.md`, `.docx`, `.pptx`)**.

---

## ⚡ Chạy ngay sau khi Clone (Không cần tải dataset / Không cần train lại)

Repo đã đóng gói sẵn **toàn bộ mô hình đã huấn luyện** (`models/*.pkl`, `models/hand_landmarker.task`, `models/*.onnx`) và **bộ dữ liệu 16,500 mẫu** (`data/hand_gestures_dataset.csv`) để tự động tái tạo trọng số offline nếu phiên bản `scikit-learn` giữa các máy khác nhau.

Chỉ cần **1 lệnh clone** và mở `run_demo.bat` (lần đầu chạy sẽ tự tạo `.venv` và cài gói gọn nhẹ trong `requirements-runtime.txt`):

```powershell
git clone --depth 1 https://github.com/Tuan404cl/hoc_may_khong_ung_dung.git
cd hoc_may_khong_ung_dung
.\run_demo.bat
```

*(Hoặc dùng `git clone https://github.com/Tuan404cl/hoc_may_khong_ung_dung.git` đầy đủ, sau đó nhấp đúp **`run_demo.bat`** trong File Explorer. Để mở công cụ ghi bộ test webcam, chạy **`run_recorder.bat`**.)*

---

## 1. Cấu trúc Dự án

```text
Touch_less_screen_cuoi_ki/
├── run_demo.bat                      # Bấm đúp để mở ngay giao diện Debug UI (Windows Desktop)
├── requirements.txt                  # Các thư viện Python cần thiết
├── README.md                         # Hướng dẫn cài đặt và chạy toàn bộ hệ thống
├── data/
│   ├── dataset_cleaning_report.json  # Thống kê xây dựng dataset v2 (anti-overfit 11 lớp) từ HaGRIDv2 train split
│   ├── raw_keypoint_github.csv       # Dữ liệu dự phòng tải từ GitHub (kinivi)
│   ├── benchmarks/                   # Cache kiểm thử ngoài thực tế (55,500 ảnh HaGRIDv2 Test & 52 video IPN Hand Test, gitignored)
│   └── hand_gestures_dataset.csv     # Bộ dữ liệu 16,500 mẫu (1,500 x 11 lớp) x 66 đặc trưng từ 8,979 user_id thật
├── models/                           # Trọng số đã huấn luyện riêng của 5 mô hình ML & hand_landmarker.task
├── results/                          # Kết quả thực nghiệm, biểu đồ khoa học & video demo
│   ├── <knn|dt|nb|lr|svm>/           # metrics.json, confusion_matrix.png, error_analysis.md, misclassified.json
│   ├── real_world_benchmark/         # Báo cáo Zero-Shot 55,500 ảnh HaGRIDv2 + 52 video IPN Hand, biểu đồ Before v1 vs After v2 & overlay videos
│   ├── model_comparison.csv          # Bảng tổng hợp Holdout & 5-Fold Group CV
│   ├── model_comparison_chart.png    # Biểu đồ cột so sánh 5 mô hình (kèm sai số CV)
│   ├── all_confusion_matrices.png    # Ma trận nhầm lẫn 11 lớp của 5 mô hình
│   ├── hyperparameter_curves.png     # Đường cong thẩm định siêu tham số (5-Fold Group CV)
│   ├── ablation_study.png            # Nghiên cứu cắt lớp đặc trưng (40D -> 56D -> 66D)
│   ├── feature_importance.png        # Permutation & Gini Feature Importance
│   ├── pca_tsne_clusters.png         # Trực quan hóa 2D PCA & t-SNE (11 lớp)
│   ├── misclassified_gallery.png     # Gallery khung xương tay dự đoán sai thực tế
│   ├── pareto_accuracy_latency.png   # Pareto Accuracy vs Latency & kiểm định McNemar
│   ├── smoothing_comparison.png      # Benchmark Raw vs EMA vs One-Euro Filter
│   ├── demo_hud_preview.png          # Minh họa giao diện HUD & 5-Model Live Arena
│   ├── demo_showcase.mp4             # Video minh họa tự động 11 tư thế (10 cử chỉ + NO_GESTURE_IDLE)
│   └── demo_showcase.gif             # GIF minh họa nhẹ nhúng trực tiếp
├── docs/
│   ├── BAO_CAO_THUC_NGHIEM.md        # Báo cáo thực nghiệm 7 bước + Related Work (Markdown)
│   ├── BAO_CAO_THUC_NGHIEM.docx      # Báo cáo Word VNU-UET hoàn chỉnh kèm biểu đồ (kể cả Before v1 vs After v2.1)
│   ├── SLIDE_OUTLINE.md              # Dàn ý chi tiết 17 slides + Speaker Notes
│   ├── Thuyet_trinh_HMI_Touchless.pptx # Bộ Slide thuyết trình PowerPoint 16:9 hoàn chỉnh (17 slides)
│   └── QNA_BAO_VE.md                 # 20 câu hỏi phản biện & trả lời mẫu
├── src/
│   ├── config.py                     # Cấu hình 11 lớp (10+Idle), DEFAULT_MODEL_KEY='lr', Profile Full/Minimal & Guards
│   ├── features.py                   # 66 đặc trưng liên tục bất biến xoay (Gram-Schmidt + soft_finger_extensions), tỷ lệ & gương
│   ├── smoothing.py                  # Paper EMA (alpha=8), One-Euro Filter & benchmark
│   ├── download_dataset.py           # Tạo dataset v2 16,500 mẫu từ HaGRIDv2 train split (chống leakage & selection-bias)
│   ├── collect_data.py               # Trình hiệu chuẩn Webcam nhanh (burst SPACE + --retrain)
│   ├── hand_tracker.py               # Camera đa luồng & MediaPipe VIDEO mode tốc độ cao
│   ├── models/                       # 5 Module Học máy Độc lập có Regularization + base_evaluator (Group-CV)
│   ├── analysis.py                   # Suite thực nghiệm khoa học (Ablation, McNemar, PCA/t-SNE, Gallery)
│   ├── evaluate_all.py               # Huấn luyện & đánh giá cả 5 mô hình (--fast để chạy nhanh)
│   ├── eval_real_world_benchmark.py  # Kiểm chứng Zero-Shot trên 55,500 ảnh HaGRIDv2 Test & 52 video IPN Hand Test
│   ├── controller.py                 # Stabilizer, Confidence Gate, Wrist-Velocity Gate, Pinch Guard, Profile Full/Minimal, ROI
│   ├── floating_ui.py                # Pinned Floating UI (5-Model Arena, Full/Minimal toggle, VEL-GATE/PINCH-GUARD, Fitts's Law, REC)
│   ├── demo_recorder.py              # Tạo demo_hud_preview.png, demo_showcase.mp4/.gif & recorder
│   ├── build_deliverables.py         # Tự động xuất đồng bộ .md, .docx, .pptx (17 slides), QNA (20 câu) từ results/
│   └── virtual_mouse.py              # Ứng dụng Webcam Real-time
└── tests/                            # Bộ Unit & Integration Tests (pytest)
```

---

## 2. Hướng dẫn Chạy Thủ Công & Tùy chọn Nâng cao

> **Lưu ý:** Nếu bạn chỉ muốn chạy ứng dụng ngay sau khi clone, không cần làm Bước 2–5 bên dưới — hãy chạy thẳng `.\run_demo.bat` ở mục trên. Các bước dưới đây dành cho trường hợp muốn tải lại dữ liệu HaGRIDv2, huấn luyện lại mô hình, chạy benchmark hoặc xuất lại báo cáo.

### Bước 1: Cài đặt thư viện
```powershell
# Chỉ cài thư viện để chạy app (gọn nhẹ):
pip install -r requirements-runtime.txt

# Hoặc cài đầy đủ cả bộ công cụ train, benchmark và xuất báo cáo Word/PPTX:
pip install -r requirements.txt
```

### Bước 2 *(Tùy chọn nâng cao)*: Tải dữ liệu người thật HaGRIDv2 (train split) & Xây dựng Dataset 16,500 mẫu
```powershell
python -m src.download_dataset --source hagrid --samples-per-class 1500
# Hoặc dùng bộ GitHub nhẹ (3.6 MB) nếu không muốn tải archive HaGRIDv2:
# python -m src.download_dataset --source kinivi --samples-per-class 600
```
*(Tùy chọn hiệu chuẩn riêng bàn tay của bạn qua Webcam: `python -m src.collect_data --retrain`)*

### Bước 3 *(Tùy chọn nâng cao)*: Huấn luyện & Kiểm tra Độc lập 5 Mô hình + Chạy Suite Phân tích Khoa học
Chạy độc lập từng mô hình:
```powershell
python -m src.models.knn_model
python -m src.models.decision_tree_model
python -m src.models.naive_bayes_model
python -m src.models.logistic_regression_model
python -m src.models.svm_model
```
Chạy tổng hợp cả 5 mô hình và xuất trọn bộ biểu đồ khoa học:
```powershell
python -m src.evaluate_all
# Hoặc chạy nhanh bỏ qua phân tích chuyên sâu:
python -m src.evaluate_all --fast
```

### Bước 4 *(Tùy chọn nâng cao)*: Kiểm chứng Zero-Shot Thực tế (HaGRIDv2 55,500 ảnh Test + IPN Hand 52 Video)
```powershell
# Chạy toàn bộ benchmark zero-shot (dùng --no-download nếu đã cache dataset trong data/benchmarks/):
python -m src.eval_real_world_benchmark --no-download --stage all
```

### Bước 5 *(Tùy chọn nâng cao)*: Sinh Video/GIF Demo & Toàn bộ Bộ Sản phẩm Nộp (Word, PowerPoint, Báo cáo)
```powershell
python -m src.demo_recorder
python -m src.build_deliverables
```

### Bước 6: Chạy Ứng dụng Virtual Mouse & Pinned Debug UI (Real-Time Webcam)
> **Mở nhanh bằng 1 click:** Nhấp đúp file **`run_demo.bat`** trong File Explorer (hoặc chạy từ Windows PowerShell bên ngoài IDE để cửa sổ hiển thị trên Desktop chính).
```powershell
# Chế độ xem thử an toàn với mô hình mặc định LR (chuyển sang Live OS bất kỳ lúc nào ngay trên UI):
python -m src.virtual_mouse --model lr --dry-run

# Điều khiển chuột & cử chỉ Windows thật với LR + Full Touchpad (11 lớp) + Guards:
python -m src.virtual_mouse --model lr --profile full

# Chế độ Minimal Mouse (chỉ Point/Pinch/Scroll/Idle, tắt cử chỉ đa nhiệm 4..8):
python -m src.virtual_mouse --model lr --profile minimal --dry-run

# So sánh với SVM, bộ lọc EMA gốc bài báo hoặc cửa sổ OpenCV cổ điển:
python -m src.virtual_mouse --model svm --dry-run
python -m src.virtual_mouse --model lr --smoother ema --dry-run
python -m src.virtual_mouse --model lr --classic-cv --dry-run
```
**Phím tắt khi chạy:** `1`..`5` chuyển mô hình (`KNN/DT/NB/LR/SVM`), `m` chuyển Profile (`Full 11 ↔ Minimal`), `d` bật/tắt `Dry-Run`, `q`/`ESC` thoát.

### Bước 7: Chạy Kiểm thử Tự động (Unit & Integration Tests)
```powershell
python -m pytest tests/ -v
```
