# Touchless Virtual Mouse & Windows Touchscreen Gestures (MediaPipe + 5 Independent ML Models)

Dự án tái hiện và nâng cấp toàn diện bài báo khoa học **"Real-Time Hand Gesture Recognition for Touchless Computer Interaction: A MediaPipe-Based Virtual Mouse Implementation" (Koduru et al., IJCOPE 2026)** lên **Hệ thống Cử chỉ Tự nhiên Chuẩn HMI (*Point & Pinch* + *Windows Precision Touchpad*)**, tích hợp **5 Module Thuật toán Học máy Độc lập** (`KNN`, `Decision Tree`, `Naïve Bayes`, `Logistic Regression`, `SVM`), **bộ dữ liệu chống rò rỉ khung xương (`StratifiedGroupKFold`)**, **66 đặc trưng bất biến xoay/lật gương**, **bộ lọc One-Euro thích nghi (CHI 2012)**, **Active ROI**, **5-Model Live Arena** và **bộ sản phẩm nộp hoàn chỉnh (`.md`, `.docx`, `.pptx`, `.mp4`, `.gif`)**.

---

## 1. Cấu trúc Dự án

```text
Touch_less_screen_cuoi_ki/
├── requirements.txt                  # Các thư viện Python cần thiết
├── README.md                         # Hướng dẫn cài đặt và chạy toàn bộ hệ thống
├── data/
│   ├── raw_keypoint_github.csv       # Dữ liệu gốc tải trực tiếp từ GitHub (4,787 mẫu thật)
│   └── hand_gestures_dataset.csv     # Bộ dữ liệu 6,000 mẫu x 66 đặc trưng (50 nhóm khung xương tách biệt)
├── models/                           # Trọng số đã huấn luyện riêng của 5 mô hình ML & hand_landmarker.task
├── results/                          # Kết quả thực nghiệm, biểu đồ khoa học & video demo
│   ├── <knn|dt|nb|lr|svm>/           # metrics.json, confusion_matrix.png, error_analysis.md, misclassified.json
│   ├── model_comparison.csv          # Bảng tổng hợp Holdout & 5-Fold Group CV
│   ├── model_comparison_chart.png    # Biểu đồ cột so sánh 5 mô hình (kèm sai số CV)
│   ├── all_confusion_matrices.png    # Ma trận nhầm lẫn của 5 mô hình
│   ├── hyperparameter_curves.png     # Đường cong thẩm định siêu tham số (5-Fold Group CV)
│   ├── ablation_study.png            # Nghiên cứu cắt lớp đặc trưng (40D -> 56D -> 66D)
│   ├── feature_importance.png        # Permutation & Gini Feature Importance
│   ├── pca_tsne_clusters.png         # Trực quan hóa 2D PCA & t-SNE
│   ├── misclassified_gallery.png     # Gallery khung xương tay dự đoán sai thực tế
│   ├── pareto_accuracy_latency.png   # Pareto Accuracy vs Latency & kiểm định McNemar
│   ├── smoothing_comparison.png      # Benchmark Raw vs EMA vs One-Euro Filter
│   ├── demo_hud_preview.png          # Minh họa giao diện HUD & 5-Model Live Arena
│   ├── demo_showcase.mp4             # Video minh họa tự động 10 cử chỉ
│   └── demo_showcase.gif             # GIF minh họa nhẹ nhúng trực tiếp
├── docs/
│   ├── BAO_CAO_THUC_NGHIEM.md        # Báo cáo thực nghiệm 6 bước (Markdown)
│   ├── BAO_CAO_THUC_NGHIEM.docx      # Báo cáo Word VNU-UET hoàn chỉnh kèm biểu đồ
│   ├── SLIDE_OUTLINE.md              # Dàn ý chi tiết 15 slides + Speaker Notes
│   ├── Thuyet_trinh_HMI_Touchless.pptx # Bộ Slide thuyết trình PowerPoint 16:9 hoàn chỉnh
│   └── QNA_BAO_VE.md                 # 15 câu hỏi phản biện & trả lời mẫu
├── src/
│   ├── config.py                     # Cấu hình 10 lớp tư thế, ROI, One-Euro & hằng số HMI
│   ├── features.py                   # 66 đặc trưng bất biến xoay (Gram-Schmidt), tỷ lệ & gương
│   ├── smoothing.py                  # Paper EMA (alpha=8), One-Euro Filter & benchmark
│   ├── download_dataset.py           # Tạo dataset 6,000 mẫu chống rò rỉ khung xương
│   ├── collect_data.py               # Trình hiệu chuẩn Webcam nhanh (burst SPACE + --retrain)
│   ├── hand_tracker.py               # Camera đa luồng & MediaPipe VIDEO mode tốc độ cao
│   ├── models/                       # 5 Module Học máy Độc lập + base_evaluator (Group-CV)
│   ├── analysis.py                   # Suite thực nghiệm khoa học (Ablation, McNemar, PCA/t-SNE, Gallery)
│   ├── evaluate_all.py               # Huấn luyện & đánh giá cả 5 mô hình (--fast để chạy nhanh)
│   ├── controller.py                 # Stabilizer, Confidence Gate, Active ROI, Anchor Lock, Grace Period
│   ├── floating_ui.py                # Pinned Floating UI (5-Model Arena, 4 Tabs, Fitts's Law, REC)
│   ├── demo_recorder.py              # Tạo demo_hud_preview.png, demo_showcase.mp4/.gif & recorder
│   ├── build_deliverables.py         # Tự động xuất đồng bộ .md, .docx, .pptx, QNA từ results/
│   └── virtual_mouse.py              # Ứng dụng Webcam Real-time
└── tests/                            # Bộ Unit & Integration Tests (pytest)
```

---

## 2. Hướng dẫn Cài đặt & Chạy Từng Bước

### Bước 1: Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Bước 2: Tải dữ liệu thật & Xây dựng Dataset 6,000 mẫu (66 đặc trưng, chống Leakage)
```powershell
python -m src.download_dataset
```
*(Tùy chọn hiệu chuẩn riêng bàn tay của bạn qua Webcam: `python -m src.collect_data --retrain`)*

### Bước 3: Huấn luyện & Kiểm tra Độc lập 5 Mô hình + Chạy Suite Phân tích Khoa học
Chạy độc lập từng mô hình:
```powershell
python -m src.models.knn_model
python -m src.models.decision_tree_model
python -m src.models.naive_bayes_model
python -m src.models.logistic_regression_model
python -m src.models.svm_model
```
Chạy tổng hợp cả 5 mô hình và xuất trọn bộ 9 biểu đồ khoa học:
```powershell
python -m src.evaluate_all
# Hoặc chạy nhanh bỏ qua phân tích chuyên sâu:
python -m src.evaluate_all --fast
```

### Bước 4: Sinh Video/GIF Demo & Toàn bộ Bộ Sản phẩm Nộp (Word, PowerPoint, Báo cáo)
```powershell
python -m src.demo_recorder
python -m src.build_deliverables
```

### Bước 5: Chạy Ứng dụng Virtual Mouse & Pinned Debug UI (Real-Time Webcam)
```powershell
# Chế độ xem thử an toàn (Dry-Run, chuyển sang Live OS bất kỳ lúc nào ngay trên UI):
python -m src.virtual_mouse --model svm --dry-run

# Điều khiển chuột & cử chỉ Windows thật với One-Euro Filter + Active ROI:
python -m src.virtual_mouse --model svm

# So sánh với bộ lọc EMA gốc bài báo hoặc cửa sổ OpenCV cổ điển:
python -m src.virtual_mouse --model svm --smoother ema --dry-run
python -m src.virtual_mouse --model svm --classic-cv --dry-run
```
**Phím tắt khi chạy:** `1`..`5` chuyển mô hình (`KNN/DT/NB/LR/SVM`), `d` bật/tắt `Dry-Run`, `q`/`ESC` thoát.

### Bước 6: Chạy Kiểm thử Tự động (Unit & Integration Tests)
```powershell
python -m pytest tests/ -v
```
