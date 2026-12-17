# BÁCH KHOA TOÀN THƯ DỰ ÁN: HỆ THỐNG TƯƠNG TÁC MÁY TÍNH KHÔNG CHẠM THỜI GIAN THỰC (TOUCHLESS VIRTUAL MOUSE & WINDOWS GESTURES v2.4)

> **Mục đích tài liệu:** Tổng hợp **toàn bộ kiến thức từ con số 0 (cho người chưa biết gì)** đến **nguyên lý toán học, thiết kế học thuật, chi tiết cài đặt kỹ thuật trong từng file mã nguồn, đánh giá thống kê và phản biện hội đồng** — không bỏ sót bất kỳ bước nào của dự án.
>
> **Cơ sở đối chiếu khoa học:** *Real-Time Hand Gesture Recognition for Touchless Computer Interaction: A MediaPipe-Based Virtual Mouse Implementation* (Koduru et al., IJCOPE 2026).  
> **Đơn vị:** Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET) · Học phần Tương tác Người - Máy (HMI).

---

## MỤC LỤC TỔNG THỂ

- [CHƯƠNG 1: BỨC TRANH TỔNG QUAN (TỪ CON SỐ 0)](#chương-1-bức-tranh-tổng-quan-từ-con-số-0)
- [CHƯƠNG 2: THIẾT KẾ HMI & TỪ VỰNG 11 LỚP CỬ CHỈ TRỰC GIAO](#chương-2-thiết-kế-hmi--từ-vựng-11-lớp-cử-chỉ-trực-giao)
- [CHƯƠNG 3: TẦNG THU NHẬN CAMERA & THEO DÕI 21 KHỚP XƯƠNG TAY](#chương-3-tầng-thu-nhận-camera--theo-dõi-21-khớp-xương-tay)
- [CHƯƠNG 4: QUY TRÌNH DỮ LIỆU, CHỐNG DATA LEAKAGE & SELECTION-BIAS](#chương-4-quy-trình-dữ-liệu-chống-data-leakage--selection-bias)
- [CHƯƠNG 5: TOÁN HỌC TRÍCH CHỌN 66 ĐẶC TRƯNG LIÊN TỤC BẤT BIẾN](#chương-5-toán-học-trích-chọn-66-đặc-trưng-liên-tục-bất-biến)
- [CHƯƠNG 6: NGUYÊN LÝ TOÁN HỌC & CÀI ĐẶT 5 MÔ HÌNH HỌC MÁY](#chương-6-nguyên-lý-toán-học--cài-đặt-5-mô-hình-học-máy)
- [CHƯƠNG 7: ĐÁNH GIÁ KHOA HỌC, MCNEMAR & PHÂN TÍCH LỖI 5 MÔ HÌNH](#chương-7-đánh-giá-khoa-học-mcnemar--phân-tích-lỗi-5-mô-hình)
- [CHƯƠNG 8: XỬ LÝ TÍN HIỆU & BỘ LỌC LÀM MƯỢT CON TRỎ](#chương-8-xử-lý-tín-hiểu--bộ-lọc-làm-mượt-con-trỏ)
- [CHƯƠNG 9: MÁY TRẠNG THÁI CONTROLLER HMI v2.4 & 6 LỚP KHIÊN BẢO VỆ](#chương-9-máy-trạng-thái-controller-hmi-v24--6-lớp-khiên-bảo-vệ)
- [CHƯƠNG 10: KIỂM CHỨNG THỰC TẾ ZERO-SHOT & KHẮC PHỤC OVERFITTING](#chương-10-kiểm-chứng-thực-tế-zero-shot--khắc-phục-overfitting)
- [CHƯƠNG 11: FLOATING UI, FITTS'S LAW, ZERO-DRIVER CLIENT & KIỂM THỬ](#chương-11-floating-ui-fittss-law-zero-driver-client--kiểm-thử)
- [CHƯƠNG 12: HƯỚNG DẪN CHẠY & TÁI LẬP TOÀN BỘ THỰC NGHIỆM (CLI)](#chương-12-hướng-dẫn-chạy--tái-lập-toàn-bộ-thực-nghiệm-cli)
- [CHƯƠNG 13: BỘ 20 CÂU HỎI PHẢN BIỆN HỌC THUẬT & KỸ THUẬT](#chương-13-bộ-20-câu-hỏi-phản-biện-học-thuật--kỹ-thuật)
- [CHƯƠNG 14: TỪ ĐIỂN THUẬT NGỮ CỐT LÕI (GLOSSARY)](#chương-14-từ-điển-thuật-ngữ-cốt-lõi-glossary)

---

## CHƯƠNG 1: BỨC TRANH TỔNG QUAN (TỪ CON SỐ 0)

### 1.1. Dự án này làm gì? (Giải thích bằng ngôn ngữ đời thường)
Hãy tưởng tượng bạn đang đứng trước máy tính hoặc màn hình chiếu mà **không cầm chuột, không chạm touchpad và không chạm màn hình cảm ứng**. Bạn chỉ cần đưa **một bàn tay** lên trước chiếc webcam bình thường của laptop:
- Giơ **1 ngón trỏ** → con trỏ chuột di chuyển theo đầu ngón tay mượt mà.
- Làm **dáng OK** (chụm ngón cái và ngón trỏ) → chạm nhanh là **Click Trái**, chụm 2 lần là **Double Click**, giữ lâu $\ge 0.35\text{ s}$ là **Kéo thả file/cửa sổ (Drag & Drop)**.
- Chụm ngón cái với ngón giữa → **Click Chuột Phải**.
- Giơ **2 ngón, 3 ngón, 4 ngón, xòe 5 ngón, dáng Shaka** → cuộn trang, phóng to/thu nhỏ, chuyển cửa sổ `Alt+Tab`, đổi Desktop ảo, tăng giảm âm lượng, độ sáng màn hình.
- **Nắm đấm** hoặc **thả lỏng tay tự nhiên** → hệ thống tự khóa an toàn, không bao giờ bấm nhầm lung tung.

### 1.2. Tại sao cần hệ thống này & Đáp ứng yêu cầu học phần ra sao?
1. **Ứng dụng thực tế:**
   - **Y tế vô trùng:** Bác sĩ trong phòng mổ xem phim X-quang / CT trên màn hình mà không phải chạm vào chuột phím mang vi khuẩn.
   - **Thuyết trình & giảng dạy:** Người nói điều khiển máy tính từ xa tự nhiên mà không bị trói buộc vào bục giảng.
   - **Trợ năng (Accessibility):** Hỗ trợ người khuyết tật vận động tinh hoặc khó cầm nắm chuột vật lý.
2. **Tuân thủ trọn vẹn quy trình 6 bước học phần HMI VNU-UET** ([yeu_cau_can_dat_duoc.jpg](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/yeu_cau_can_dat_duoc.jpg)):
   - **Bước 1:** Xác định bài toán và mục tiêu đầu ra.
   - **Bước 2:** Thu thập / chọn bộ dữ liệu phù hợp.
   - **Bước 3:** Tiền xử lý dữ liệu và trích chọn đặc trưng.
   - **Bước 4:** Huấn luyện và so sánh ít nhất 3 mô hình → dự án làm **cả 5 mô hình** (`KNN`, `Decision Tree`, `Naïve Bayes`, `Logistic Regression`, `SVM`).
   - **Bước 5:** Đánh giá bằng `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix` (và bổ sung `5-Fold StratifiedGroupKFold CV`, `McNemar Test`).
   - **Bước 6:** Phân tích lỗi dự đoán sai, hoàn thiện demo và báo cáo/slide.
   - **Bước 7 (Mở rộng vượt chuẩn):** Kiểm chứng Zero-Shot trên 55,500 ảnh HaGRIDv2 Test + 52 video IPN Hand Test ngoài đời thực.

### 1.3. Bài báo gốc & 6 Điểm yếu Cốt lõi Nhóm đã Phát hiện
Khi tái hiện nguyên bản bài báo *Koduru et al. (IJCOPE 2026)*, nhóm nhận thấy nếu chỉ làm theo đúng bài báo thì hệ thống **không thể dùng ổn định ngoài thực tế** do 6 lỗi nghiêm trọng sau:

| STT | Điểm yếu trong hệ thống gốc | Bản chất lỗi là gì? | Giải pháp triệt để ở phiên bản v2.4 |
| :---: | :--- | :--- | :--- |
| **1** | **Xung đột lớp ML `[0,1,1,0,0]`** | Hai lớp `MOVE_POSE` và `TWO_FINGER_CLOSE_POSE` có cùng dáng giơ 2 ngón (trỏ + giữa), chỉ tách bởi ngưỡng `40 px`, khiến KNN/SVM/NB nhầm lẫn liên tục. | Thiết kế lại **11 lớp trực giao** (mỗi lớp một cấu hình giải phẫu riêng biệt). |
| **2** | **Công thái học kém** | Bắt giơ riêng ngón giữa để Click Trái, giơ ngón út để Double Click → mỏi cơ duỗi ngón và phản cảm khi thuyết trình. | Chuẩn **Point & Pinch** 1 tay (nén Click / Double / Drag vào dáng OK Cái–Trỏ theo thời gian giữ). |
| **3** | **Trôi con trỏ khi Click (*Pinch Drift*)** | Khi gập ngón trỏ xuống để bấm, đầu ngón trỏ bị kéo lệch xuống dưới khỏi nút bấm nhỏ. | **Pinch-Approach Freeze** (ngón cái tiến lại gần trỏ $< 0.45 L_{\text{palm}}$ thì đóng băng mượt) + **Pinch-Anchor Lock** (khóa tọa độ bấm). |
| **4** | **Hội chứng chạm nhầm (*Midas Touch*)** | Thiếu lớp nhận diện tay thả lỏng/chuyển tiếp → cứ đưa tay ngang webcam là hệ thống ép vào một lệnh nào đó và tự bấm. | Thêm **Lớp 10 `NO_GESTURE_IDLE`** từ 53,043 bàn tay không cử chỉ thật + `FIST_IDLE_POSE` + 6 lớp khiên bảo vệ. |
| **5** | **Lỗi lật gương & xoay cổ tay** | Luật cứng `x_tip(4) > x_ip(3)` đúng cho tay phải camera thường nhưng sai toàn bộ khi đổi sang tay trái, bật gương webcam, hoặc nghiêng cổ tay $\pm 25^\circ\text{–}35^\circ$. | Gắn **hệ trục trực giao Gram-Schmidt $(\mathbf{u}, \mathbf{v})$** ngay tại cổ tay `LM0` → bất biến tịnh tiến, tỷ lệ, xoay $\pm 35^\circ$ và lật gương. |
| **6** | **Data Leakage & Selection-Bias Overfitting** | Chia train/test ngẫu nhiên khiến xương cùng 1 người xuất hiện ở cả Train và Test (điểm cao ảo); đồng thời lọc bỏ các mẫu không thỏa mãn `fingers_up` nhị phân khiến mô hình "học vẹt" và gãy khi ra đời thật. | Gom nhóm theo `user_id` + **`StratifiedGroupKFold`**, bỏ bộ lọc cứng, thay bit `0/1` bằng **`soft_finger_extensions` ($\tanh$)**, gắn Regularization cho cả 5 mô hình. |

### 1.4. Đường ống 5 Tầng (5-Stage Real-Time Pipeline)
```text
[Tầng 1] Webcam RGB (640x480, ThreadedCameraCapture, lật gương ngang)
    │
    ▼
[Tầng 2] Hand Tracker (CPU MediaPipe VIDEO mode / GPU ONNX DirectML-CUDA)
    │    → Trích 21 khớp xương 2D + 3D world_landmarks
    │    → Làm mượt 21 khớp: LandmarkOneEuroSmoother (bất biến theo palm_ref)
    ▼
[Tầng 3] Feature Extractor (src/features.py)
    │    → Hệ trục Gram-Schmidt (u, v) tại cổ tay LM0
    │    → Vector 66 đặc trưng liên tục: [40 tọa độ] + [5 tanh] + [10 cos(góc)] + [11 khoảng cách]
    ▼
[Tầng 4] ML Classifier (1 trong 5 mô hình độc lập, mặc định: Logistic Regression)
    │    → StandardScaler -> Predict (pose_id 0..10, confidence 0..1)
    │    → (Tùy chọn) 5-Model Live Arena chạy song song cả 5 mô hình
    ▼
[Tầng 5] HMI State Machine Controller (src/controller.py)
         → 6 lớp khiên bảo vệ (Conf Gate, 3-Frame, Velocity Gate, 2D+3D Depth Guard...)
         → Làm mượt con trỏ (2D One-Euro + Adaptive Deadzone / Relative Trackpad)
         → Phát lệnh Windows OS (SetCursorPos / PyAutoGUI / Async Brightness)
```

### 1.5. Bản đồ Toàn bộ Mã nguồn & Tài liệu Dự án
| Thư mục / File | Vai trò cụ thể trong hệ thống |
| :--- | :--- |
| [run_demo.bat](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/run_demo.bat), [run_recorder.bat](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/run_recorder.bat) | Zero-Driver Client: tự tìm Python 3.10+, tự tạo `.venv`, cài `requirements-runtime.txt` và mở ứng dụng / công cụ ghi clip test. |
| [requirements-runtime.txt](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/requirements-runtime.txt), [requirements.txt](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/requirements.txt) | Danh sách thư viện chạy app gọn nhẹ (`runtime`) và bộ đầy đủ để train, benchmark, xuất Word/PPTX. |
| [src/config.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/config.py) | Trung tâm cấu hình toàn bộ hằng số: 11 lớp cử chỉ, ngưỡng bảo vệ, Power Profiles, Cursor Modes, `DEFAULT_MODEL_KEY = "lr"`. |
| [src/user_settings.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/user_settings.py) | Đọc/lưu & kiểm định cấu hình cá nhân vào `data/user_settings.json`. |
| [src/hand_tracker.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/hand_tracker.py) | `ThreadedCameraCapture`, `MediaPipeHandTracker` (`VIDEO` mode, Unicode-safe), factory chọn CPU/GPU/Auto. |
| [src/onnx_hand_tracker.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/onnx_hand_tracker.py) | GPU Hand Tracker dùng ONNX Runtime (DirectML/CUDA) chạy BlazePalm + HandPose + Temporal ROI tracking. |
| [src/features.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/features.py) | Trích chọn 66 đặc trưng bất biến Gram-Schmidt, `soft_finger_extensions`, `compute_3d_pinch_metrics`. |
| [src/download_dataset.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/download_dataset.py), [src/collect_data.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/collect_data.py) | Tạo bộ 16,500 mẫu từ HaGRIDv2 train split (hoặc `kinivi` fallback) và wizard hiệu chuẩn webcam cá nhân. |
| [src/models/](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/models) | `base_evaluator.py` + 5 module độc lập: `knn_model.py`, `decision_tree_model.py`, `naive_bayes_model.py`, `logistic_regression_model.py`, `svm_model.py`. |
| [src/evaluate_all.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/evaluate_all.py), [src/analysis.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/analysis.py) | Huấn luyện & đánh giá cả 5 mô hình; sinh Ablation, Hyperparameter Curves, Feature Importance, PCA/t-SNE, McNemar, Pareto, Misclassified Gallery. |
| [src/smoothing.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/smoothing.py) | `CursorSmoother` (EMA), `OneEuroCursorSmoother` (+ Adaptive Deadzone), `LandmarkOneEuroSmoother`, `RelativeTrackpadMapper`. |
| [src/controller.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/controller.py) | `ActionDebouncer`, `ProgressiveRateController`, `VirtualMouseController` (State Machine v2.4). |
| [src/floating_ui.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/floating_ui.py), [src/virtual_mouse.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/virtual_mouse.py) | Giao diện Pinned Floating UI (5-Model Live Arena, 4 Tab, Fitts's Law Sandbox) và điểm vào ứng dụng real-time. |
| [src/benchmark_datasets.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/benchmark_datasets.py), [src/eval_real_world_benchmark.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/eval_real_world_benchmark.py) | Tải & kiểm chứng Zero-Shot trên 55,500 ảnh HaGRIDv2 Official Test và 52 video IPN Hand Test. |
| [src/test_dataset_io.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/test_dataset_io.py), [src/test_recorder_ui.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/test_recorder_ui.py), [src/eval_custom_test.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/eval_custom_test.py) | Ghi clip test webcam thực tế và đánh giá end-to-end 5 mô hình trên tập tự thu. |
| [src/demo_recorder.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/demo_recorder.py), [src/build_deliverables.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/build_deliverables.py) | Tạo video/GIF demo và tự động xuất `.md`, `.docx`, `.pptx`, `QNA_BAO_VE.md` từ số liệu thực trong `results/`. |
| `data/`, `models/`, `results/`, `docs/`, `tests/` | Dữ liệu 16,500 mẫu, trọng số `.pkl`/`.task`/`.onnx`, biểu đồ/báo cáo kết quả, tài liệu thuyết trình và 12 file `pytest` (86 tests). |

---

## CHƯƠNG 2: THIẾT KẾ HMI & TỪ VỰNG 11 LỚP CỬ CHỈ TRỰC GIAO

### 2.1. Triết lý Thiết kế Công thái học trong Tương tác Người - Máy (HMI)
Một bộ nhận diện cử chỉ tốt không chỉ đo bằng % chính xác trên thuật toán mà phải giải quyết 4 bài toán kinh điển của lĩnh vực HMI:
1. **Tính trực giao hình học (*Orthogonality*):** Hai lệnh khác nhau tuyệt đối không dùng chung cấu hình ngón tay. Các lớp trong v2.4 tách biệt rõ ràng cả về số ngón mở lẫn khoảng cách chụm.
2. **Nén thao tác (*Interaction Chunking / Point & Pinch*):** Giống chuẩn của *Apple visionOS* và *AirMouse*, người dùng không cần nhớ 3 dáng tay khác nhau cho Click Trái, Double Click và Kéo thả. Cả 3 được nén vào **cùng 1 động tác chụm Cái–Trỏ (dáng OK)** và phân biệt tự nhiên bằng **thời gian giữ**:
   - Chạm thả nhanh ($< 0.35\text{ s}$) $\to$ `LEFT_CLICK`.
   - Hai lần chụm cách nhau $\le 0.45\text{ s}$ (`DOUBLE_PINCH_WINDOW`) $\to$ `DOUBLE_CLICK`.
   - Giữ chụm $\ge 0.35\text{ s}$ (`DRAG_HOLD_DURATION`) $\to$ `DRAG_START` / `DRAG_MOVE` $\to$ thả tay ra là `DRAG_RELEASE`.
3. **Chống mỏi cánh tay (*Gorilla Arm Syndrome*):** Thao tác hoàn toàn bằng **1 bàn tay** với biên độ cổ tay vừa phải nhờ hộp *Active ROI* (chỉ cần di chuyển trong vùng nhỏ ở giữa camera là tới 4 góc màn hình) và tùy chọn **Relative Trackpad** cho phép đặt khuỷu tay nghỉ trên bàn.
4. **Cơ chế nghỉ tay tường minh (*Explicit & Implicit Clutching*):**
   - **Khóa chủ động:** Lớp 9 `FIST_IDLE_POSE` (nắm đấm).
   - **Khóa thụ động (Khiên hấp thụ):** Lớp 10 `NO_GESTURE_IDLE` (tay thả lỏng hoặc đang chuyển đổi giữa các cử chỉ).

### 2.2. Bảng Toàn bộ 11 Lớp Tư thế (`POSE_CLASSES` trong `src/config.py`)

| ID | Tên Lớp (`Pose Class`) | Cấu hình Giải phẫu | Nhóm | Hành động Hệ thống (`System Action`) | Có trong `Minimal`? |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **0** | `POINT_POSE` | `[0,1,0,0,0]` Chỉ 1 ngón Trỏ | Chuột cốt lõi | Di chuyển con trỏ mượt + tự đóng băng khi sắp chụm (`d(4,8)/palm_ref < 0.45`) | Có |
| **1** | `PINCH_INDEX_POSE` | Chụm Cái + Trỏ, 3 ngón Giữa+Áp+Út duỗi (**OK**) | Chuột cốt lõi | Chạm = `LEFT_CLICK` \| 2 lần = `DOUBLE_CLICK` \| Giữ $\ge 0.35\text{ s}$ = `DRAG` | Có |
| **2** | `PINCH_MIDDLE_POSE` | Chụm Cái + Giữa, 3 ngón Trỏ+Áp+Út duỗi (**Middle-OK**) | Chuột cốt lõi | `RIGHT_CLICK` (chốt 1 lần mỗi nhịp chụm, hysteresis nhả `0.46`) | Có |
| **3** | `TWO_FINGER_SCROLL_POSE` | `[0,1,1,0,0]` Trỏ + Giữa | Chuột cốt lõi | Cuộn Dọc & Cuộn Ngang tỷ lệ mượt chuẩn Precision Touchpad (khóa trục thông minh) | Có |
| **4** | `ZOOM_L_POSE` | `[1,1,0,0,0]` Chữ L (Cái + Trỏ) | Đa nhiệm | Đưa Lên/Xuống: Phóng to (`Ctrl + '+'`) / Thu nhỏ (`Ctrl + '-'`) tịnh tiến theo điểm neo | Không |
| **5** | `THREE_FINGER_POSE` | `[0,1,1,1,0]` 3 ngón (Trỏ+Giữa+Áp) | Đa nhiệm | Lên: Task View (`Win+Tab`) \| Xuống: Desktop (`Win+D`) \| Phải/Trái: `Alt+Tab` / `Alt+Shift+Tab` \| Giữ `0.85s`: Search (`Win+S`) | Không |
| **6** | `FOUR_FINGER_POSE` | `[0,1,1,1,1]` 4 ngón | Đa nhiệm | Phải/Trái: Virtual Desktop (`Win+Ctrl+Right/Left`) \| Lên/Xuống: Snap (`Win+Up/Down`) \| Giữ `0.85s`: Action Center (`Win+A`) | Không |
| **7** | `OPEN_PALM_POSE` | `[1,1,1,1,1]` Xòe 5 ngón | Đa nhiệm | Lên/Xuống: Âm lượng tịnh tiến (`Volume Up/Down`) \| Vuốt Phải: Widgets (`Win+W`) | Không |
| **8** | `SHAKA_BRIGHTNESS_POSE` | `[1,0,0,0,1]` Shaka (Cái + Út) | Đa nhiệm | Lên/Xuống: Độ sáng màn hình $\pm 2\%$ tịnh tiến theo khoảng cách neo | Không |
| **9** | `FIST_IDLE_POSE` | `[0,0,0,0,0]` Nắm đấm | An toàn | `CLUTCH_IDLE` — Khóa mọi lệnh OS; giữ nguyên vị trí chuột (nhả clutch trong Relative Mode) | Có |
| **10** | `NO_GESTURE_IDLE` | Tay nghỉ / Chuyển tiếp tự nhiên | An toàn | `NO_GESTURE_IDLE` — Khiên hấp thụ chặn hội chứng Midas Touch, khóa mọi lệnh OS | Có |

> **Chế độ Interaction Profile (`INTERACTION_PROFILES`):**
> - `"full"`: Kích hoạt toàn bộ `0..10` (11 lớp).
> - `"minimal"`: Chỉ giữ `{0, 1, 2, 3, 9, 10}` (Chuột cốt lõi + Khóa an toàn), tắt hoàn toàn nhóm đa nhiệm `4..8` để đạt độ ổn định cao nhất khi làm việc văn phòng hoặc lập trình.

### 2.3. Đối sánh Học thuật với các Hệ thống Tương đồng (*Related Work*)

| Hệ thống / Nghiên cứu | Kiến trúc Phân loại | Cách chia Hành động & Thao tác | Cơ chế Nghỉ tay / Chống Chạm nhầm (*Clutching*) |
| :--- | :--- | :--- | :--- |
| *AI Virtual Mouse* (Murtaza) | Luật hình học 21 landmarks | 3–4 lệnh: 1 ngón trỏ di chuyển, chụm cái–trỏ Click trái, cái–giữa Click phải | Không có (phải đưa tay ra ngoài vùng ROI) |
| *Proton* (`Viral-Doshi`) | Bitwise ngón tay + **2 tay** | Chia `PINCH_MAJOR` / `PINCH_MINOR` (tay phụ chỉnh âm lượng/độ sáng) + `V_GEST` + Voice | `FIST` hoặc lệnh giọng nói (dễ mỏi *Gorilla Arm* vì giơ 2 tay) |
| *AirMouse* (`Rcidshacker`) | Landmarks + State Machine + One-Euro | Nén Click trái / Double Click / Drag vào **chụm cái–trỏ** theo thời gian giữ; 2 ngón cuộn | Mở rộng ngón / ngừng chụm |
| `kinivi` (MediaPipe TFLite) | 2 mạng MLP tách biệt (Tĩnh + Quỹ đạo) | `keypoint_classifier` (4 pose tĩnh) + `point_history` (quỹ đạo ngón trỏ) | Tư thế `Open` / `Close` tĩnh |
| *IPN Hand* (ICPR 2020) | 14 lớp video liên tục (Temporal) | Gán nhãn trực tiếp hành động động `B0A`/`B0B`, `G01–G11` | Có lớp nền tường minh **`D0X`** (Non-gesture) |
| *Ultraleap TouchFree* | Camera độ sâu 3D (IR Stereo) | Tránh Pinch mid-air; dùng đẩy tiến (**Air Push**) hoặc *Hover & Hold* | Kéo tay lùi sâu theo trục Z |
| *Apple visionOS* / *Meta Quest* | Eye-gaze + Pinch / Raycast + Pinch | Nhìn hoặc chiếu tia chọn mục tiêu, micro-pinch để tap/drag/scroll | Thả chụm (*Un-pinch*) tức thì |
| **Hệ thống đề xuất (v2.4)** | **11 lớp ML + 66D liên tục + State Machine** | **1 tay: Nén `Point & Pinch` + `Windows Touchpad` + `Progressive Rate` + `Full/Minimal` + `Absolute/Relative`** | **`FIST_IDLE` + `NO_GESTURE_IDLE` + `Wrist-Velocity Gate` + `Geometric & 3D Depth Guard`** |

---

## CHƯƠNG 3: TẦNG THU NHẬN CAMERA & THEO DÕI 21 KHỚP XƯƠNG TAY

### 3.1. Hiểu đơn giản
Máy tính không thể "nhìn" trực tiếp bức ảnh 640×480 (hơn 921,000 giá trị màu R-G-B) bằng các thuật toán nhẹ như Logistic Regression hay KNN được, vì nền phòng, màu áo, ánh sáng sẽ làm rối tung mô hình. Do đó, tầng Hand Tracker đóng vai trò như **một bác sĩ giải phẫu điện tử**: nhìn vào ảnh webcam và trả về chính xác tọa độ của **21 điểm khớp xương trên bàn tay**.

### 3.2. Thu nhận Camera Đa luồng (`ThreadedCameraCapture` trong `src/hand_tracker.py`)
Nếu đọc camera tuần tự trong cùng luồng với giao diện UI và suy luận AI, chương trình sẽ bị khựng mỗi khi USB webcam chờ phơi sáng. `ThreadedCameraCapture` khắc phục bằng kiến trúc Producer–Consumer:
- **Khởi tạo trên Windows:** Ưu tiên backend `cv2.CAP_DSHOW` (DirectShow) để mở camera nhanh và giảm độ trễ buffer; fallback sang backend mặc định nếu lỗi.
- **Ép thông số tối ưu độ trễ thấp:**
  - `CAP_PROP_FOURCC = MJPG`: truyền khung hình nén MJPEG qua USB thay vì YUY2 thô, giúp đạt 30–60 FPS ổn định.
  - `CAP_PROP_FRAME_WIDTH = 640`, `CAP_PROP_FRAME_HEIGHT = 480`, `CAP_PROP_BUFFERSIZE = 1` (chỉ giữ khung mới nhất trong hàng đợi phần cứng, tránh hiện tượng "trễ bóng ma" 2–3 frame cũ).
- **Luồng nền (`_reader_loop`, daemon thread):** Liên tục đọc `cap.read()` và cập nhật `_latest_frame` + tăng `_frame_id` dưới khóa `threading.Lock()`.
- **Đọc không dư thừa (`read_if_new`):** Chỉ trả về khung hình khi `_frame_id != last_frame_id` và thực hiện **`cv2.flip(raw, 1)`** (lật gương ngang để chuyển động tay trên màn hình thuận mắt người dùng như soi gương).

### 3.3. Giải phẫu 21 Landmarks & 21 Cạnh nối xương (`HAND_CONNECTIONS`)
Mỗi bàn tay được biểu diễn bởi 21 điểm $\text{LM}_0 \dots \text{LM}_{20}$:
- **Cổ tay (Wrist):** `0`
- **Ngón cái (Thumb):** `1` (CMC) $\to$ `2` (MCP) $\to$ `3` (IP) $\to$ `4` (TIP)
- **Ngón trỏ (Index):** `5` (MCP) $\to$ `6` (PIP) $\to$ `7` (DIP) $\to$ `8` (TIP)
- **Ngón giữa (Middle):** `9` (MCP) $\to$ `10` (PIP) $\to$ `11` (DIP) $\to$ `12` (TIP)
- **Ngón áp út (Ring):** `13` (MCP) $\to$ `14` (PIP) $\to$ `15` (DIP) $\to$ `16` (TIP)
- **Ngón út (Pinky):** `17` (MCP) $\to$ `18` (PIP) $\to$ `19` (DIP) $\to$ `20` (TIP)
- **Cung lòng bàn tay:** `(5, 9)`, `(9, 13)`, `(13, 17)`, `(0, 17)`, `(0, 5)`.

### 3.4. Hai Backend Song hành: CPU MediaPipe vs GPU ONNX Runtime
Hệ thống có factory `create_hand_tracker(backend="cpu"|"gpu"|"auto")` trong `src/hand_tracker.py` tự động chọn hoặc fallback về CPU nếu máy không có GPU:

#### A. Backend CPU — `MediaPipeHandTracker` (`src/hand_tracker.py`)
1. **Chế độ `RunningMode.VIDEO` (`detect_for_video`):** Thay vì chạy tìm bàn tay từ đầu trên mọi khung hình (`IMAGE` mode), `VIDEO` mode tái sử dụng vùng tay của khung hình trước, giúp tăng tốc **2.5× – 3.5×**.
2. **An toàn đường dẫn Unicode Windows:** Tải file `models/hand_landmarker.task` vào bộ nhớ qua `Path.read_bytes()` rồi truyền vào `BaseOptions(model_asset_buffer=...)`, tránh hoàn toàn lỗi của thư viện C++ MediaPipe khi thư mục dự án chứa dấu tiếng Việt hoặc dấu cách.
3. **Giữ nguyên tỷ lệ khi giảm phân giải suy luận (`_compute_inference_dims`):** Dùng `scale = min(1.0, max(inf_w / w, inf_h / h))` để thu nhỏ khung hình đưa vào mạng neural (theo Power Profile) mà **không làm méo tỷ lệ 4:3 hoặc 16:9** của bàn tay, rồi nhân ngược về tọa độ pixel gốc `(640, 480)`.
4. **Lưu đồng thời 2D và 3D:** Trích cả `hand_landmarks` (chuẩn hóa ảnh + trục Z tương đối) và `hand_world_landmarks` (tọa độ mét thực tâm tại lòng bàn tay) phục vụ **3D Depth Guard**.

#### B. Backend GPU — `OnnxGpuHandTracker` (`src/onnx_hand_tracker.py`)
Chạy hai mô hình ONNX chính thức từ OpenCV Zoo trên **ONNX Runtime** với thứ tự ưu tiên Execution Provider: `CUDAExecutionProvider` (NVIDIA) $\to$ `DmlExecutionProvider` (DirectML cho GPU tích hợp Intel/AMD/NVIDIA trên Windows) $\to$ fallback CPU. Thiết lập `ORT_ENABLE_ALL` và **`enable_mem_pattern = False`** (bắt buộc để tránh lỗi cấp phát bộ nhớ trên DirectML).
- **Stage 1 — `palm_detection_mediapipe_2023feb.onnx` (BlazePalm `192×192`):**
  - Sinh chính xác **2,016 anchor boxes** trên 2 tầng feature map: lưới `24×24 × 2 anchors = 1,152` + lưới `12×12 × 6 anchors = 864`.
  - Giải mã xác suất qua hàm sigmoid $\sigma(z) = 1/(1+e^{-z})$, lọc ngưỡng `MIN_DETECTION_CONFIDENCE = 0.60`, chạy Non-Maximum Suppression `cv2.dnn.NMSBoxes(..., 0.3)`, ưu tiên hộp tay gần vị trí neo trước đó (`preferred_xy` trong vòng `0.6s`).
  - Dùng 7 điểm mốc lòng bàn tay để tính **ROI xoay** `(cx, cy, box_size * 2.6, rad)` căn thẳng bàn tay theo trục dọc.
- **Stage 2 — `handpose_estimation_mediapipe_2023feb.onnx` (`224×224`):**
  - Cắt và xoay vùng ROI bằng phép biến đổi Affine (`cv2.warpAffine`) với ma trận $M$ đưa bàn tay về thẳng đứng.
  - Hồi quy ra **21 điểm 3D ảnh** + **21 điểm `world_landmarks`** + độ tự tin tracking (`>= 0.50`).
  - Biến đổi nghịch đảo từ tọa độ crop về lại không gian pixel gốc của ảnh webcam.
- **Temporal 21-Landmark ROI Tracking:** Khi đã khóa được bàn tay, khung hình tiếp theo **bỏ qua Stage 1 BlazePalm**, tính trực tiếp ROI xoay (`1.65 × max(w_r, h_r)`) từ 21 điểm thô (**unsmoothed**) của frame trước để **độ trễ crop bằng 0**, còn đầu ra trả về cho người dùng và ML mới đi qua `LandmarkOneEuroSmoother`!

### 3.5. Ba Chế độ Năng lượng (`POWER_PROFILES` v2.3) & Idle Standby
| Profile | `target_fps` (Khi có tay) | `idle_fps` (Khi vắng tay $> 0.5\text{ s}$) | `camera_fps` | `preview_stride` | `inference_size` | Mục đích |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`eco`** | `20 FPS` | `8 FPS` | `30` | `2` | `192 px` | Tiết kiệm pin laptop / chạy nền nhẹ CPU |
| **`balanced`** *(Mặc định)* | `30 FPS` | `10 FPS` | `30` | `2` | `224 px` | Cân bằng mượt mà và tải CPU thấp |
| **`performance`** | `60 FPS` | `15 FPS` | `60` | `1` | `256 px` | Độ mượt tối đa cho demo / game / Fitts's Law |

---

## CHƯƠNG 4: QUY TRÌNH DỮ LIỆU, CHỐNG DATA LEAKAGE & SELECTION-BIAS

### 4.1. Hiểu đơn giản
Nếu bạn ôn thi bằng cách **học thuộc lòng đề thi có sẵn cả đáp án**, bạn sẽ được 10 điểm khi thi lại đúng đề đó, nhưng gặp đề mới tinh ngoài thực tế thì trượt thẳng cẳng. Trong Học máy bàn tay, có 2 cái bẫy tương tự:
1. **Rò rỉ khung xương (*Skeleton Leakage*):** Chụp 50 bức ảnh bàn tay của cùng 1 người, lấy 40 ảnh đi dạy (Train) và 10 ảnh đi thi (Test). Máy chỉ cần "nhớ tỷ lệ chiều dài ngón tay của người đó" là đoán trúng 99.9%, nhưng đưa tay người khác vào là sai!
2. **Thiên lệch chọn lọc (*Selection-Bias Overfitting* ở bản v1):** Chỉ giữ lại các ảnh "đẹp chuẩn như sách giáo khoa" (lọc cứng bằng luật `fingers_up`), vứt bỏ hết ảnh tay hơi nghiêng hoặc gập lửng. Khi ra webcam thật, tay người dùng nghiêng nhẹ là mô hình sụp đổ!

### 4.2. Nguồn Dữ liệu Thật & Thống kê Xây dựng Dataset v2 (`data/dataset_cleaning_report.json`)
Toàn bộ bộ dữ liệu `data/hand_gestures_dataset.csv` (`16,500` mẫu × `66` đặc trưng, từ **`9,388` người dùng thật `user_id` khác nhau**) được `src/download_dataset.py` trích xuất **DUY NHẤT từ split `train`** của **HaGRIDv2** (`annotations/train/*.json`), **tách biệt 100%** với 55,500 ảnh split `test` và 52 video IPN Hand dùng ở Chương 10.

Bảng kiểm kê quét thô từ `dataset_cleaning_report.json` (tổng hợp 12 file nguồn HaGRIDv2 train):

| Nguồn HaGRIDv2 (`train/*.json`) | Số mẫu quét (`scanned`) | Lỗi landmark (`invalid_lm`) | Hợp lệ 21 khớp (`valid_21`) | Ánh xạ vào Lớp của Hệ thống |
| :--- | :---: | :---: | :---: | :--- |
| `one` | 23,872 | 398 | 23,474 | **0:** `POINT_POSE` (1,500 mẫu / 1,500 `user_id`) |
| `ok` | 23,153 | 140 | 23,013 | **1:** `PINCH_INDEX_POSE` (**100% ảnh thật `ok`**, 1,500 mẫu / 1,500 `user_id`) |
| `palm` + `stop` (lát cắt riêng) | — | — | 23,263 (pool) | **2:** `PINCH_MIDDLE_POSE` (**0% trùng `user_id`** với `OPEN_PALM_POSE`) |
| `two_up` + `peace` | 22,688 + 23,801 | 272 + 385 | 45,832 | **3:** `TWO_FINGER_SCROLL_POSE` (hợp nhất 1 lớp thống nhất) |
| `thumb_index` | 38,997 | 467 | 38,530 | **4:** `ZOOM_L_POSE` |
| `three` | 22,721 | 306 | 22,415 | **5:** `THREE_FINGER_POSE` |
| `four` | 23,436 | 173 | 23,263 | **6:** `FOUR_FINGER_POSE` |
| `palm` + `stop` | 23,710 + 23,268 | 68 + 182 | 23,465 (pool) | **7:** `OPEN_PALM_POSE` |
| `call` | 20,062 | 218 | 19,844 | **8:** `SHAKA_BRIGHTNESS_POSE` |
| `fist` | 23,543 | 863 | 22,680 | **9:** `FIST_IDLE_POSE` |
| `no_gesture` + tay phụ không cử chỉ | 1,928 (+ 51,208 secondary) | 93 | **53,043** | **10:** `NO_GESTURE_IDLE` (1,500 mẫu / 1,500 `user_id`) |

*(Lưu ý: ở cả 11 lớp, `dropped_anatomical_conflict = 0` — hoàn toàn bỏ lọc cứng Selection-Bias!)*

### 4.3. Năm Biện pháp Chống Leakage & Anti-Overfitting trong Xây dựng Dữ liệu
1. **Tách `train` / `test` theo nguồn cấp archive:** Chỉ dùng `annotations/train/*.json` của HaGRIDv2 để tạo `hand_gestures_dataset.csv`; tuyệt đối không đụng vào `test` split.
2. **Định danh người dùng (`skeleton_group_id`):** Mỗi mẫu lưu kèm `user_id` gốc (có 9,388 nhóm người dùng thật). Khi chia Holdout 80/20 hay chạy 5-Fold Cross-Validation trong `src/models/base_evaluator.py`, hệ thống bắt buộc dùng **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`** → bảo đảm **100% `user_id` ở Test chưa từng xuất hiện ở Train**, đồng thời `StandardScaler` luôn được đặt bên trong `Pipeline` để **chỉ fit trên từng fold Train**.
3. **Bỏ lọc Selection-Bias + Bơm 30% nhiễu khớp thực tế (`1.6 px`):** Giữ lại cả những bàn tay nghiêng/gập lửng tự nhiên từ webcam người thật và mô phỏng sai số jitter nhỏ của MediaPipe (`~1.6 px` trên 30% mẫu) để mô hình bền vững ngoài đời.
4. **Lật gương 50% trái/phải:** Đảm bảo cân bằng giữa tay trái và tay phải.
5. **Tái thiết kế Class 1 & Class 2:** Class 1 (`PINCH_INDEX_POSE`) chuyển sang **100% ảnh thật HaGRIDv2 `ok`** (chụm Cái+Trỏ, 3 ngón Giữa+Áp+Út duỗi) để loại bỏ "hố hút OOD" của dữ liệu tổng hợp cũ; Class 2 (`PINCH_MIDDLE_POSE`) neo trên lát cắt `user_id` hoàn toàn tách biệt khỏi `OPEN_PALM_POSE`.

*(Chế độ dự phòng `--source kinivi` dùng bộ CSV 3.6 MB trên GitHub chia 50 `skeleton_group_id`; ngoài ra người dùng có thể hiệu chuẩn riêng bàn tay mình qua `python -m src.collect_data --retrain` bằng phím `SPACE` chụp burst 25 khung hình/tư thế).*

---

## CHƯƠNG 5: TOÁN HỌC TRÍCH CHỌN 66 ĐẶC TRƯNG LIÊN TỤC BẤT BIẾN

### 5.1. Tại sao không dùng thẳng tọa độ $(x_i, y_i)$ thô?
Nếu đưa thẳng tọa độ pixel $(x_0, y_0, \dots, x_{20}, y_{20})$ vào mô hình:
- Đưa tay từ trái qua phải màn hình $\to$ toàn bộ $x_i$ cộng thêm 300 px (**không bất biến tịnh tiến**).
- Đưa tay lại gần hoặc ra xa webcam $\to$ khoảng cách các khớp phóng to/thu nhỏ (**không bất biến tỷ lệ**).
- Nghiêng cổ tay $30^\circ$ $\to$ tọa độ bị xoay theo ma trận quay $R(\theta)$ (**không bất biến xoay**).
- Đổi từ tay phải sang tay trái $\to$ trục ngang bị đảo dấu (**không bất biến lật gương / chirality**).

### 5.2. Hệ trục Trực giao Giải phẫu Gram-Schmidt $(\mathbf{u}, \mathbf{v})$ tại Cổ tay `LM0` (`compute_palm_basis` trong `src/features.py`)
**Hiểu đơn giản:** Thay vì đo tọa độ theo mép màn hình webcam, ta **gắn luôn một cái thước chữ L vuông góc dính chặt lên lòng bàn tay**. Dù bạn xoay tay, đưa sang góc nào hay đổi tay trái/phải, cái thước này luôn xoay và lật theo bàn tay!

**Công thức toán học chính xác (`lines 112–142`):**
1. Định nghĩa **trục dọc bàn tay $\mathbf{v}$** hướng từ cổ tay (`LM0`) tới khớp gốc ngón giữa (`LM9`), và thước chuẩn giải phẫu $L_{\text{palm}}$:
   $$L_{\text{palm}} = \max\!\left(\|\text{LM}_9 - \text{LM}_0\|_2,\; 10^{-6}\right), \qquad \mathbf{v} = \frac{\text{LM}_9 - \text{LM}_0}{L_{\text{palm}}}$$
2. Lấy vector thô ngang bàn tay từ gốc ngón út (`LM17`) hướng sang gốc ngón trỏ (`LM5`, tức về phía ngón cái):
   $$\mathbf{u}_{\text{raw}} = \text{LM}_5 - \text{LM}_{17}$$
3. **Trực giao hóa Gram-Schmidt** để khử thành phần chiếu lên $\mathbf{v}$, đảm bảo $\mathbf{u} \perp \mathbf{v}$ tuyệt đối:
   $$\mathbf{u}_{\text{orth}} = \mathbf{u}_{\text{raw}} - (\mathbf{u}_{\text{raw}} \cdot \mathbf{v})\mathbf{v}, \qquad \mathbf{u} = \frac{\mathbf{u}_{\text{orth}}}{\|\mathbf{u}_{\text{orth}}\|_2}$$
   *(Trường hợp suy biến $\|\mathbf{u}_{\text{orth}}\| < 10^{-6}$, fallback sang $(-v_y, v_x)$).*

**Chứng minh 4 tính chất bất biến (đã kiểm chứng bằng unit test trong `tests/test_features.py`):**
- **Tịnh tiến:** Mọi điểm đều trừ $\text{LM}_0 \implies \text{LM}_i - \text{LM}_0$ triệt tiêu mọi dịch chuyển $(\Delta x, \Delta y)$.
- **Tỷ lệ:** Chia cho bán kính tay $S = \max_i \|\text{LM}_i - \text{LM}_0\|_2$ hoặc $L_{\text{palm}} \implies$ nhân toàn bàn tay với hệ số $k > 0$ cho kết quả không đổi.
- **Xoay trong mặt phẳng (In-plane rotation $R_\theta$):** Vì $\mathbf{u}, \mathbf{v}$ cũng quay đúng góc $\theta$ cùng bàn tay, tích vô hướng $(R_\theta \mathbf{d}_i)\cdot(R_\theta \mathbf{u}) = \mathbf{d}_i^\top R_\theta^\top R_\theta \mathbf{u} = \mathbf{d}_i \cdot \mathbf{u}$ **bất biến tuyệt đối** với mọi góc xoay!
- **Lật gương / Tay trái–phải:** Khi phản xạ ngang $x \mapsto -x$, cả $\text{LM}_i - \text{LM}_0$ lẫn $\text{LM}_5 - \text{LM}_{17}$ đều đảo dấu trục ngang $\implies$ tích vô hướng $(\mathbf{d}_i \cdot \mathbf{u})$ giữ nguyên dấu dương về phía ngón cái!

### 5.3. Chi tiết Toàn bộ Vector 66 Đặc trưng Liên tục (`extract_features`)
Vector đầu ra `np.ndarray` kiểu `float64` gồm **3 tầng (66 chiều)**:

#### Tầng 1 (`[0..39]` — 40 đặc trưng): Tọa độ Chiếu Chuẩn hóa
Với mỗi điểm $i \in \{1, 2, \dots, 20\}$ (bỏ `LM0` vì luôn bằng $(0, 0)$):
$$\text{lm}i\_u = \frac{(\text{LM}_i - \text{LM}_0) \cdot \mathbf{u}}{S}, \qquad \text{lm}i\_v = \frac{(\text{LM}_i - \text{LM}_0) \cdot \mathbf{v}}{S}$$
trong đó $S = \max_{j=0..20}\|\text{LM}_j - \text{LM}_0\|_2$.

#### Tầng 2a (`[40..44]` — 5 đặc trưng): Chỉ số Duỗi Ngón Liên tục `soft_finger_extensions`
Ở phiên bản v1 cũ, 5 bit `fingers_up` chỉ nhận giá trị rời rạc `0` hoặc `1` — chỉ cần đầu ngón gập lửng qua ngưỡng là giá trị nhảy vọt từ `1` sang `0`, làm cây quyết định hoặc mô hình tuyến tính sai hàng loạt. Ở v2, nhóm thay thế hoàn toàn bằng hàm trơn $\tanh \in [-1, 1]$ (`lines 206–243`):
- **Ngón cái (`thumb_ext`):** Kết hợp 3 thước đo giải phẫu: độ vươn ngang trên trục $\mathbf{u}$, tỷ lệ khoảng cách tới gốc út `LM17` và khoảng cách tới khớp giữa `LM10`:
  $$\text{thumb\_ext} = \tanh\!\left(2.5\,\frac{(\text{LM}_4 - \text{LM}_3)\cdot \mathbf{u}}{L_{\text{palm}}} + 2.0\left(\frac{d(4,17)}{d(3,17)} - 1.06\right) + 1.5\left(\frac{d(4,10)}{L_{\text{palm}}} - 0.45\right)\right)$$
- **4 ngón Trỏ (`8/6`), Giữa (`12/10`), Áp út (`16/14`), Út (`20/18`):**
  $$f_{\text{ext}} = \tanh\!\left(2.5\,\frac{(\text{tip} - \text{pip})\cdot \mathbf{v}}{L_{\text{palm}}} + 1.5\,\frac{d(0, \text{tip}) - d(0, \text{pip})}{L_{\text{palm}}}\right)$$

#### Tầng 3 (`[45..54]` — 10 đặc trưng): Cosin Góc Gập Khớp (`joint_angle_cos`)
Trên 10 bộ ba khớp `FINGER_JOINT_TRIPLETS` = `(1,2,3), (2,3,4), (5,6,7), (6,7,8), (9,10,11), (10,11,12), (13,14,15), (14,15,16), (17,18,19), (18,19,20)`:
$$\cos\theta_B = \text{clip}\!\left(\frac{(A - B)\cdot(C - B)}{\|A - B\|_2\,\|C - B\|_2},\; -1.0,\; 1.0\right)$$
(Ngón duỗi thẳng $\to \cos 180^\circ \approx -1$; gập $90^\circ \to 0$; gập sát $\to +1$).

#### Tầng 2b (`[55..65]` — 11 đặc trưng): Khoảng cách & Tỷ lệ Hình học Chuẩn hóa
1. `dist_thumb_index_norm` $= d(4, 8) / L_{\text{palm}}$
2. `dist_thumb_middle_norm` $= d(4, 12) / L_{\text{palm}}$
3. `dist_thumb_ring_norm` $= d(4, 16) / L_{\text{palm}}$
4. `dist_index_middle_norm` $= d(8, 12) / L_{\text{palm}}$
5. `dist_middle_ring_norm` $= d(12, 16) / L_{\text{palm}}$
6. `dist_ring_pinky_norm` $= d(16, 20) / L_{\text{palm}}$
7. `dist_thumb_pinky_norm` $= d(4, 20) / L_{\text{palm}}$
8. `thumb_outward_ratio` $= d(4, 17) / \max(d(3, 17), 10^{-6})$
9. `index_tip_palm_ratio` $= d(8, 0) / L_{\text{palm}}$
10. `middle_tip_palm_ratio` $= d(12, 0) / L_{\text{palm}}$
11. `pinch_index_vs_middle_ratio` $= \min\!\left(\frac{d(4, 8)}{\max(d(4, 12), 10^{-6})},\; 5.0\right)$ — đặc trưng phân tách sắc bén giữa `PINCH_INDEX` (gần `0`) và `PINCH_MIDDLE` (lớn).

### 5.4. Đặc trưng 3D Chống Chụm Giả (`compute_3d_pinch_metrics`)
Dùng cho **3D Depth Guard** ở tầng điều khiển, ưu tiên `world_landmarks` (đơn vị mét thực) hoặc fallback sang `landmarks_3d`:
$$L_{\text{palm,3D}} = \|\text{LM}_9 - \text{LM}_0\|_3$$
$$\text{pinch\_index\_3d\_ratio} = \frac{\|\text{LM}_4 - \text{LM}_8\|_3}{L_{\text{palm,3D}}}, \qquad \text{pinch\_index\_z\_ratio} = \frac{|z_4 - z_8|}{L_{\text{palm,3D}}}$$
$$\text{pinch\_middle\_3d\_ratio} = \frac{\|\text{LM}_4 - \text{LM}_{12}\|_3}{L_{\text{palm,3D}}}, \qquad \text{pinch\_middle\_z\_ratio} = \frac{|z_4 - z_{12}|}{L_{\text{palm,3D}}}$$
Nếu lấy từ `world_3d`, hệ thống còn quy đổi trực tiếp khoảng cách kẹp ngón sang milimét (`pinch_index_mm`, `pinch_middle_mm`).

### 5.5. Nghiên cứu Cắt lớp (Ablation Study), Feature Importance & Không gian Ẩn
Từ `results/full_analysis_summary.json` (đánh giá bằng 5-Fold `StratifiedGroupKFold`):

| Mô hình | Tier 1: Tọa độ 40D (`[0..39]`) | Tier 2: +Ngón & Khoảng cách 56D | Tier 3: Full 66D (+10 Góc khớp) | Biến thiên (40D $\to$ 66D) |
| :---: | :---: | :---: | :---: | :---: |
| **KNN** | `98.28% ± 0.11%` | `98.36% ± 0.11%` | **`98.22% ± 0.12%`** | `-0.06%` |
| **DT** | `96.49% ± 0.34%` | `96.67% ± 0.30%` | **`96.65% ± 0.15%`** | `+0.16%` *(giảm std còn 0.15%)* |
| **NB** | `95.26% ± 0.34%` | `96.81% ± 0.21%` | **`96.56% ± 0.24%`** | **`+1.30%`** |
| **LR** | `98.32% ± 0.16%` | `98.56% ± 0.14%` | **`98.52% ± 0.22%`** | **`+0.20%`** |
| **SVM** | `98.70% ± 0.18%` | `98.80% ± 0.20%` | **`98.66% ± 0.13%`** | `-0.04%` *(giảm std còn 0.13%)* |

- **Top 5 Permutation Importance (Logistic Regression — % sụt giảm Accuracy khi xáo trộn cột):**
  1. `middle_tip_palm_ratio` (`5.739%`)
  2. `lm12_v` (`4.303%`)
  3. `lm8_v` (`3.318%`)
  4. `index_ext` (`2.311%`)
  5. `pinky_ext` (`2.246%`)
- **Top 5 Gini Split Importance (Decision Tree CART — % giảm tạp Gini):**
  1. `pinch_index_vs_middle_ratio` (**`19.911%`**)
  2. `thumb_ext` (**`19.656%`**)
  3. `middle_tip_palm_ratio` (`11.068%`)
  4. `dist_middle_ring_norm` (`9.756%`)
  5. `index_tip_palm_ratio` (`9.685%`)
- **PCA & t-SNE (`results/pca_tsne_clusters.png`):** 2 thành phần PCA đầu giải thích **36.96%** phương sai (`PC1: 20.9%`, `PC2: 16.0%`); phép chiếu phi tuyến t-SNE tách rõ ràng cả 11 cụm tư thế thành 11 vùng tách biệt.

---

## CHƯƠNG 6: NGUYÊN LÝ TOÁN HỌC & CÀI ĐẶT 5 MÔ HÌNH HỌC MÁY

Cả 5 mô hình kế thừa `BaseGestureModelModule` ([base_evaluator.py](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/src/models/base_evaluator.py)), dùng chung chuẩn hóa Z-score `StandardScaler` ($x'_j = \frac{x_j - \mu_j}{\sigma_j}$).

### 6.1. K-Nearest Neighbors (`src/models/knn_model.py`)
- **Hiểu đơn giản:** Gặp một tư thế tay mới, máy lục lại toàn bộ thư viện ảnh đã lưu, tìm **$k=7$ người giống nhất** và cho bỏ phiếu; người nào càng giống (khoảng cách càng gần) thì lá phiếu càng nặng ký.
- **Công thức:** Khoảng cách Euclid trong không gian chuẩn hóa $\mathbb{R}^{66}$: $d(\mathbf{x}, \mathbf{x}_i) = \|\mathbf{x} - \mathbf{x}_i\|_2$. Trọng số bỏ phiếu $w_i = 1 / d(\mathbf{x}, \mathbf{x}_i)$ (`weights="distance"`, `p=2`).
- **Tối ưu suy luận thời gian thực (`predict_proba_vector`):** Nếu dùng `sklearn` mặc định trên 13,200 mẫu, suy luận đơn khung hình bị chậm. Nhóm viết lại thuật toán tìm kiếm 2 pha cho ra **kết quả giống hệt `sklearn` (`tests/test_knn_fast.py`)**:
  1. *Pha 1 (Shortlist bằng float32 GEMV):* Khai triển bình phương khoảng cách:
     $$\|\mathbf{x}_i - \mathbf{q}\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{q}\|_2^2 - 2\mathbf{x}_i^\top \mathbf{q}$$
     trong đó $\|\mathbf{x}_i\|_2^2$ được tính trước (`X_norm2_f32`), phép $\mathbf{X}_{f32} \mathbf{q}_{f32}$ là 1 lệnh nhân ma trận-vector BLAS tốc độ cao, dùng `np.argpartition` lấy `shortlist_m = max(k*8, 64) = 64` ứng viên gần nhất trong thời gian $O(1)$ python overhead.
  2. *Pha 2 (Rerank chính xác float64):* Tính lại khoảng cách `float64` chuẩn xác trên đúng 64 ứng viên, sắp xếp tất định `np.lexsort((cand_idx, d2_exact))`, tính xác suất theo `np.bincount(..., weights=1/d_exact)`.
- **Đường cong Validation (5-Fold Group CV cho $k \in \{1,3,5,7,9,11\}$):** `98.19% → 98.30% → 98.31% → [Chọn k=7: 98.22%] → 98.15% → 98.10%`. Chọn $k=7$ để giảm nhạy nhiễu ngoài thực tế.

### 6.2. Decision Tree CART (`src/models/decision_tree_model.py`)
- **Hiểu đơn giản:** Như trò chơi hỏi đáp "20 câu hỏi": ở mỗi nhánh chỉ hỏi 1 câu dạng *"Tỷ lệ chụm cái-trỏ / cái-giữa có $\le 0.45$ không?"*, chia nhánh cho đến khi phân loại xong.
- **Công thức:** Tại mỗi nút $t$, chọn cặp $(j, \theta)$ cực đại hóa độ giảm bất thuần **Gini**:
  $$G(t) = 1 - \sum_{c=0}^{10} p_{t,c}^2, \qquad \Delta G = G(t) - \frac{N_L}{N}G(t_L) - \frac{N_R}{N}G(t_R)$$
- **Siêu tham số Regularization:** `criterion="gini"`, `max_depth=10`, `min_samples_leaf=10`, `min_samples_split=20` (cắt tỉa mạnh chống học vẹt nhánh sâu).
- **Đường cong Validation (`max_depth` $\in \{4,6,8,10,12,16,20\}$):** `62.67% → 80.53% → 95.82% → [Chọn depth=10: 96.65% ± 0.15%] → 96.80% → 96.83% → 96.83%`. Điểm gập (*elbow*) nằm ở `depth=10`, sâu hơn chỉ tăng biên độ lệch chuẩn (`0.27%`) và dễ overfit.
- **Điểm yếu bản chất:** Chia không gian bằng các mặt phẳng song song trục tọa độ (axis-aligned) $\to$ tạo đường biên **bậc thang**, kém mượt khi bàn tay xoay nghiêng liên tục.

### 6.3. Gaussian Naïve Bayes (`src/models/naive_bayes_model.py`)
- **Hiểu đơn giản:** Giả vờ rằng cả 66 đặc trưng của bàn tay hoạt động **độc lập hoàn toàn với nhau** (như tung 66 đồng xu riêng lẻ), tính xác suất từng đặc trưng theo đường cong hình chuông (phân phối Chuẩn) rồi nhân lại theo định lý Bayes.
- **Công thức:**
  $$P(y=c \mid \mathbf{x}) \propto P(y=c) \prod_{j=1}^{66} \frac{1}{\sqrt{2\pi(\sigma_{c,j}^2 + \epsilon)}} \exp\!\left(-\frac{(x_j - \mu_{c,j})^2}{2(\sigma_{c,j}^2 + \epsilon)}\right)$$
- **Siêu tham số Regularization:** `var_smoothing=0.12` (cộng thêm $\epsilon = 0.12 \times \max_j \text{Var}(X_j)$ vào phương sai để tránh chia cho phương sai quá nhỏ ở các đặc trưng ít biến thiên và giảm sự "quá tự tin" khi khớp bị che khuất).
- **Đường cong Validation (`var_smoothing` $\in \{0.001, 0.01, 0.05, 0.12, 0.25, 0.5\}$):** `96.41% → 96.61% → 96.65% → [Chọn 0.12: 96.56%] → 96.10% → 95.36%`.

### 6.4. Logistic Regression — MÔ HÌNH MẶC ĐỊNH (`src/models/logistic_regression_model.py`)
- **Hiểu đơn giản:** Mỗi lớp cử chỉ được đại diện bởi một "tổng điểm có trọng số" trên 66 đặc trưng. Lớp nào có điểm cao nhất sau khi đi qua hàm Softmax sẽ thắng, kèm độ tự tin xác suất chuẩn xác.
- **Công thức (Multinomial Logistic Regression + Phạt L2):**
  $$P(y=c \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_c^\top \mathbf{x} + b_c)}{\sum_{k=0}^{10} \exp(\mathbf{w}_k^\top \mathbf{x} + b_k)}$$
  Hàm mục tiêu tối thiểu hóa Cross-Entropy kèm điều chuẩn L2:
  $$\mathcal{L}(\mathbf{W}, \mathbf{b}) = -\frac{1}{N}\sum_{i=1}^{N}\log P(y_i \mid \mathbf{x}_i) + \frac{1}{2C}\sum_{c=0}^{10}\|\mathbf{w}_c\|_2^2$$
- **Siêu tham số Regularization:** `C=0.5`, `max_iter=1500`, `random_state=42`.
- **Đường cong Validation (`C` $\in \{0.05, 0.2, 0.5, 1.5, 5.0, 15.0\}$):** `98.32% → 98.45% → [Chọn C=0.5: 98.52% ± 0.22%] → 98.48% → 98.47% → 98.41%`. Đạt **đỉnh tối ưu toàn cục** tại `C=0.5`!
- **Ưu thế suy luận:** Chỉ là 1 phép nhân ma trận $(1 \times 66) \times (66 \times 11)$ $\to$ tốn đúng **`0.0810 ms/frame`** trên CPU!

### 6.5. Support Vector Machine — RBF Kernel (`src/models/svm_model.py`)
- **Hiểu đơn giản:** Chiếu 66 đặc trưng lên không gian siêu chiều (vô hạn chiều) để các lớp cong phức tạp có thể tách nhau bằng một mặt phẳng phẳng lì có **bề rộng hành lang an toàn (margin) lớn nhất có thể**.
- **Công thức:** Nhân Radial Basis Function (RBF):
  $$K(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|_2^2\right), \qquad f_m(\mathbf{x}) = \sum_{i \in \text{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b$$
  Bọc trong `CalibratedClassifierCV(base_svc, cv=3, method="sigmoid", ensemble=False)` (Platt Scaling) để quy đổi khoảng cách tới siêu phẳng thành xác suất chuẩn $P(y \mid \mathbf{x}) \in [0, 1]$ phục vụ Confidence Gate.
- **Siêu tham số Regularization:** `kernel="rbf"`, `C=1.0`, `gamma="scale"` (giảm `C` từ `3.0` ở v1 xuống `1.0` để chấp nhận vài mẫu ngoại lai thay vì uốn cong biên quá sát).
- **Đường cong Validation (`C` $\in \{0.2, 0.5, 1.0, 3.0, 10.0\}$):** `98.13% → 98.47% → [Chọn C=1.0: 98.66%] → 98.79% → 98.89%`. Không chọn `C=10.0` vì uốn biên quá chặt dễ kém tổng quát ngoài đời (chứng minh ở IPN Hand Chương 10).

### 6.6. Cơ chế Tự phục hồi Trọng số (`load_trained` & `_fast_refit_from_bundled_csv`)
Vì tệp `.pkl` của `scikit-learn` có thể lỗi khi chạy trên máy khác phiên bản Python/`scikit-learn`, `BaseGestureModelModule.load_trained()` tự động thử tải `models/<key>_model.pkl` & `_scaler.pkl` và chạy kiểm tra vector `probe` 66 chiều. Nếu lỗi hoặc không tương thích, nó tự động đọc `data/hand_gestures_dataset.csv` bằng `csv.DictReader` thuần Python (không cần `pandas` hay `matplotlib` trong gói runtime!) và tái huấn luyện lại trọng số offline trong vài trăm mili-giây!

---

## CHƯƠNG 7: ĐÁNH GIÁ KHOA HỌC, MCNEMAR & PHÂN TÍCH LỖI 5 MÔ HÌNH

### 7.1. Định nghĩa & Công thức Các Chỉ số Đánh giá
Trên tập Holdout tách nhóm (`3,300` mẫu từ người dùng mới hoàn toàn) và `5-Fold StratifiedGroupKFold CV` (`16,500` mẫu):
- **Accuracy:** $\frac{\text{Số mẫu đoán đúng}}{N}$.
- **Precision (Macro):** Trung bình không trọng số trên cả 11 lớp: $\frac{1}{11}\sum_{c=0}^{10} \frac{TP_c}{TP_c + FP_c}$ — đo *"khi máy bảo đây là cử chỉ $c$, tỷ lệ đúng thực tế là bao nhiêu?"* (quan trọng để chống bấm nhầm).
- **Recall (Macro):** $\frac{1}{11}\sum_{c=0}^{10} \frac{TP_c}{TP_c + FN_c}$ — đo *"trong các lần người dùng làm cử chỉ $c$, máy bắt được bao nhiêu %?"*.
- **F1-Score (Macro):** $\frac{1}{11}\sum_{c=0}^{10} \frac{2\cdot\text{Prec}_c\cdot\text{Rec}_c}{\text{Prec}_c + \text{Rec}_c}$.
- **Single-Frame Inference Latency (`ms/frame`):** Đo bằng `time.perf_counter()` trên **200 lần gọi đơn lẻ** `predict(sample[i:i+1])` sau warm-up — phản ánh đúng tải thực tế khi webcam chạy từng khung hình!

### 7.2. Bảng Đối sánh Toàn diện 5 Mô hình (`results/model_comparison.csv` & `full_analysis_summary.json`)

| Mã | Mô hình Học máy | Holdout Acc (%) | 5-Fold Group CV (%) | Precision Macro (%) | Recall Macro (%) | F1 Macro (%) | Train Time (ms) | Batch Infer (ms/mẫu) | Single Infer (ms/frame) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | K-Nearest Neighbors (`k=7`) | `98.18%` | `98.22% ± 0.12%` | `98.22%` | `98.18%` | `98.17%` | `1.07` | `0.0251` | `0.9736` |
| **DT** | Decision Tree (`CART, depth=10, leaf>=10`) | `96.61%` | `96.65% ± 0.15%` | `96.65%` | `96.61%` | `96.62%` | `565.72` | `0.0002` | **`0.0724`** |
| **NB** | Gaussian Naive Bayes (`var_smoothing=0.12`) | `96.58%` | `96.56% ± 0.24%` | `96.74%` | `96.58%` | `96.55%` | `8.10` | `0.0059` | `0.1892` |
| **LR ★** | **Logistic Regression (`Multinomial L2, C=0.5`)** | **`98.52%`** | **`98.52% ± 0.22%`** | **`98.56%`** | **`98.52%`** | **`98.51%`** | `316.66` | `0.0002` | **`0.0810`** |
| **SVM** | Support Vector Machine (`RBF, C=1.0 + CalibratedCV`) | **`98.82%`** | **`98.66% ± 0.13%`** | **`98.84%`** | **`98.82%`** | **`98.82%`** | `1923.57` | `0.0824` | `1.4105` |

### 7.3. Kiểm định Ý nghĩa Thống kê McNemar & Lý do Chọn `LR` Mặc định
**Hiểu đơn giản:** SVM hơn LR `0.30%` trên 3,300 mẫu (tương đương chênh 10 mẫu). Làm sao biết `0.30%` đó là hơn thật hay chỉ do ngẫu nhiên của tập kiểm thử? Ta dùng **kiểm định McNemar** trên bảng $2\times 2$ đếm số mẫu mà Mô hình A đúng–B sai ($n_{10}$) so với A sai–B đúng ($n_{01}$), tính thống kê $\chi^2$ hoặc phân phối nhị thức chính xác với ngưỡng ý nghĩa $\alpha = 0.05$:

**Ma trận p-value đầy đủ cả 10 cặp mô hình (`results/full_analysis_summary.json`):**

| Cặp so sánh | p-value (McNemar) | Kết luận thống kê ($\alpha = 0.05$) |
| :--- | :---: | :--- |
| **`LR` vs `SVM`** | **`0.087159`** | **$p > 0.05 \implies$ Chênh lệch 0.30% KHÔNG có ý nghĩa thống kê!** |
| **`KNN` vs `LR`** | **`0.126289`** | **$p > 0.05 \implies$ KNN và LR tương đương về mặt thống kê.** |
| `DT` vs `NB` | `1.000000` | Không khác biệt thống kê (`96.61%` vs `96.58%`). |
| `KNN` vs `SVM` | `0.000192` | SVM vượt KNN có ý nghĩa thống kê. |
| `KNN` vs `DT` / `KNN` vs `NB` | `< 0.0001` (`0.0`) | KNN vượt trội rõ rệt so với DT & NB. |
| `LR` vs `DT` / `LR` vs `NB` | `< 0.0001` (`0.0`) | LR vượt trội rõ rệt so với DT & NB. |
| `SVM` vs `DT` / `SVM` vs `NB` | `< 0.0001` (`0.0`) | SVM vượt trội rõ rệt so với DT & NB. |

**Tổng hợp 4 lý do chọn `Logistic Regression (LR)` làm `DEFAULT_MODEL_KEY = "lr"`:**
1. **Không thua SVM về thống kê:** `98.52%` vs `98.82%` ($p = 0.0872 > 0.05$).
2. **Nhanh gấp 17.4 lần SVM:** `0.0810 ms/frame` vs `1.4105 ms/frame` (đứng thứ 2 chỉ sau DT `0.0724 ms`, nhưng vượt DT `+1.91%` trên Holdout và `+1.09%` trên HaGRIDv2 Raw).
3. **Tổng quát hóa xuất sắc trên video thực tế (Chương 10):** Đạt **`68.31%`** trên IPN Hand Semantic+Ctrl, vượt xa SVM (`55.44%`) tới **`+12.87%`**.
4. **Cân bằng tốt trên HaGRIDv2 Raw:** Đạt **`91.05%`** (đồng hạng cao nhất với KNN) và giữ FPR trên `no_gesture` thấp (**`11.33%`**).

### 7.4. Phân tích Lỗi Dự đoán Sai Thực tế của Cả 5 Mô hình (`results/<model>/error_analysis.md`)
Mỗi module tự động trích xuất các ca đoán sai trên `3,300` mẫu Holdout và đo **z-score độ lệch đặc trưng** $(x_{\text{sample}} - \mu_{\text{true\_class}})/\sigma_{\text{true\_class}}$:

1. **SVM (`39` lỗi / `3,300`, `98.82%`):**
   - Cặp nhầm #1: `NO_GESTURE_IDLE` $\to$ `OPEN_PALM_POSE` (**12 mẫu**, độ tự tin TB `98.1%`, lệch `lm18_u: -1.50σ`, `lm17_u: -1.45σ`) — những bàn tay thả lỏng có 4–5 ngón hơi mở tự nhiên nằm ngay ranh giới của `OPEN_PALM`.
   - Cặp nhầm #2–#3: `NO_GESTURE_IDLE` $\to$ `FIST_IDLE` (**3 mẫu**) và `ZOOM_L_POSE` $\to$ `FIST_IDLE` (**3 mẫu**, `lm13_v: +4.38σ`).
2. **Logistic Regression (`49` lỗi / `3,300`, `98.52%`):**
   - Cặp nhầm #1: `NO_GESTURE_IDLE` $\to$ `OPEN_PALM_POSE` (**18 mẫu**, độ tự tin TB `73.0%` — ôn hòa hơn SVM `98.1%` nhiều, lệch `dist_thumb_middle_norm: +2.04σ`, `lm18_u: -1.50σ`).
   - Các cặp còn lại rất rải rác (`2–4` mẫu): `NO_GESTURE` $\to$ `FIST` (`4` mẫu), `POINT` $\to$ `TWO_FINGER_SCROLL` (`2` mẫu, `59.4%`), `FOUR_FINGER` $\to$ `OPEN_PALM` (`2` mẫu, `54.2%`, `angle_cos_thumb_ip: +6.21σ`).
3. **KNN (`60` lỗi / `3,300`, `98.18%`):**
   - Cặp nhầm #1: `NO_GESTURE_IDLE` $\to$ `OPEN_PALM_POSE` (**19 mẫu**, `86.1%`, `lm17_u: -1.55σ`).
   - Cặp #2–#5: `NO_GESTURE` $\to$ `FIST` (**6 mẫu**), `NO_GESTURE` $\to$ `SHAKA` (**4 mẫu**), `NO_GESTURE` $\to$ `POINT` (**3 mẫu**), `THREE_FINGER` $\to$ `FOUR_FINGER` (**3 mẫu**, `dist_ring_pinky_norm: -1.73σ`).
4. **Decision Tree (`112` lỗi / `3,300`, `96.61%`):**
   - Cặp nhầm #1: `OPEN_PALM_POSE` $\to$ `NO_GESTURE_IDLE` (**17 mẫu**, `92.7%`, `lm5_u: +0.26σ`, `lm8_u: -0.59σ`).
   - Cặp #2–#5: `NO_GESTURE` $\to$ `OPEN_PALM` (**12 mẫu**), `FOUR_FINGER` $\to$ `OPEN_PALM` (**7 mẫu**), `NO_GESTURE` $\to$ `POINT` (**5 mẫu**), `THREE_FINGER` $\to$ `FOUR_FINGER` (**5 mẫu**, `angle_cos_pinky_pip: -1.75σ`).
   - *Nguyên nhân gốc:* Ranh giới bậc thang song song trục tọa độ khiến những bàn tay xoay nghiêng hoặc mở ngón hơi lệch ngưỡng bị rẽ sang nhánh sai.
5. **Gaussian Naive Bayes (`113` lỗi / `3,300`, `96.58%`):**
   - Cặp nhầm #1: `NO_GESTURE_IDLE` $\to$ `OPEN_PALM_POSE` (**43 mẫu**, độ tự tin TB **`98.6%`!**).
   - Cặp #2–#4: `ZOOM_L` $\to$ `POINT` (**13 mẫu**, `91.5%`, `dist_thumb_ring_norm: -1.55σ`), `NO_GESTURE` $\to$ `FIST` (**11 mẫu**, **`100.0%`**), `FOUR_FINGER` $\to$ `OPEN_PALM` (**7 mẫu**, `95.4%`).
   - *Nguyên nhân gốc:* Giả định độc lập $\prod_j P(x_j \mid y)$ bị vi phạm nặng bởi 40 tọa độ chiếu và 10 góc khớp tương quan chặt $\implies$ nhân dồn 66 xác suất làm mô hình **quá tự tin (98.6–100%)** ngay cả khi đoán sai.

---

## CHƯƠNG 8: XỬ LÝ TÍN HIỆU & BỘ LỌC LÀM MƯỢT CON TRỎ (`src/smoothing.py`)

### 8.1. Hiểu đơn giản
Webcam 30–60 FPS luôn có nhiễu rung tọa độ khớp tay khoảng `5–6 px` ngay cả khi bạn giữ tay bất động. Nếu không lọc, con trỏ chuột trên màn hình sẽ rung bần bật không bấm trúng nút nhỏ được.
- **Cách cũ (EMA cố định của bài báo):** Giống như gắn lò xo rất nặng vào con trỏ — đứng yên thì êm, nhưng khi bạn lia nhanh tay sang góc bên kia màn hình, con trỏ **lết theo phía sau chậm tới gần nửa giây**!
- **Giải pháp (One-Euro Filter — CHI 2012):** Là bộ lọc **biết nhìn tốc độ**: tay đứng yên thì nó làm nặng tay lọc sạch rung; tay lia nhanh thì nó lập tức thả nhẹ cho con trỏ bay sát theo tay tức thì!

### 8.2. Hệ Phương trình One-Euro Filter 2D & Adaptive Hysteresis Deadzone
Trong `OneEuroCursorSmoother` (`src/smoothing.py`):
1. Tính hệ số lọc thông thấp bậc 1 theo tần số cắt $f_c$ (Hz) và chu kỳ khung hình $\Delta t = \max(t - t_{\text{prev}}, 10^{-3})$:
   $$\tau(f_c) = \frac{1}{2\pi f_c}, \qquad \alpha(f_c, \Delta t) = \frac{1}{1 + \tau(f_c)/\Delta t}$$
2. Ước lượng và làm mượt vận tốc 2D (đẳng hướng theo độ lớn vector `speed = hypot(edx, edy)` để di chuyển chéo mượt như ngang/dọc) với `d_cutoff = 1.0 Hz`:
   $$v_{x,t} = \frac{x_t - x_{t-1}}{\Delta t}, \quad v_{y,t} = \frac{y_t - y_{t-1}}{\Delta t}, \quad \hat{\mathbf{v}}_t = \alpha_d \mathbf{v}_t + (1 - \alpha_d)\hat{\mathbf{v}}_{t-1}$$
3. **Tần số cắt thích nghi** (`min_cutoff = 0.65 Hz`, `beta = 0.015`):
   $$f_c = \begin{cases} 0.25\text{ Hz} & \text{nếu } \text{freeze} = \text{True (Pinch-Approach Freeze)} \\ f_{c,\min} + \beta \cdot \|\hat{\mathbf{v}}_t\|_2 & \text{ngược lại} \end{cases}$$
4. Lọc vị trí: $\hat{\mathbf{p}}_t = \alpha(f_c, \Delta t)\mathbf{p}_t + (1 - \alpha(f_c, \Delta t))\hat{\mathbf{p}}_{t-1}$.
5. **Adaptive Hysteresis Deadzone (`deadzone_px = 5.0 px`):**
   - Khi đang khóa tĩnh (`_dz_locked = True`), giữ nguyên neo $(\text{ax}, \text{ay})$ (**0 px rung**) nếu khoảng cách lệch $\le 1.6 \times \text{deadzone\_px}$ (`8.0 px`) và chưa thoát nhanh (`speed > 180 px/s` & `dist > 5 px`).
   - Khi mở khóa, trừ mềm `step = dist - deadzone_px` theo hướng di chuyển nên con trỏ trượt ra êm mượt **không bị giật nhảy cóc**.
   - Khi tốc độ giảm dưới `45.0 px/s` liên tục trong `>= 0.06 s`, tự động khóa neo lại.

### 8.3. Bộ lọc 21 Khớp xương (`LandmarkOneEuroSmoother`)
Áp dụng trước khi tính đặc trưng ở tầng Tracking (`min_cutoff = 1.5`, `beta = 4.0`, `d_cutoff = 1.0`):
- **Chuẩn hóa tốc độ theo kích thước tay:** $\text{speed\_norm} = \|\hat{\mathbf{v}}_t\|_2 / L_{\text{palm}}$ $\implies$ dùng chung một bộ tham số cho cả tọa độ pixel 2D (`~90 px`) lẫn `world_landmarks` 3D (`~0.095 m`).
- **Tự reset thông minh:** Nếu mất tay lâu hơn `max_gap_sec = 0.35 s`, đổi số chiều, hoặc tay nhảy đột ngột `jump_dist > 2.5 * palm_ref`, bộ lọc reset ngay để không bị kéo vệt trễ khi tay xuất hiện lại.

### 8.4. Bộ ánh xạ Trackpad Tương đối (`RelativeTrackpadMapper`)
Dành cho chế độ `Relative Trackpad` (tựa khuỷu tay trên bàn như dùng touchpad laptop):
- Tính độ dịch chuyển chuẩn hóa $\Delta x_{\text{norm}}, \Delta y_{\text{norm}}$ chia cho `palm_ref`, và vận tốc chuẩn hóa $v_{\text{norm}}$.
- **Gia tốc CD-Gain phi tuyến:**
  $$t_{\text{acc}} = \text{clip}\!\left(\frac{v_{\text{norm}} - 0.35}{2.20 - 0.35},\; 0,\; 1\right), \qquad \text{accel} = 0.60 + 2.40 \cdot t_{\text{acc}}^{1.4}$$
  (Di chuyển chậm dùng hệ số thấp `0.60×` lọc rung sinh lý; vẩy tay nhanh tăng tốc lên tới `3.00×` dễ đi hết màn hình rộng. Nắm đấm `FIST_IDLE` nhả clutch giữ nguyên vị trí chuột).

### 8.5. Kết quả Benchmark Làm mượt Định lượng (`smoothing_comparison.png`)
Mô phỏng 180 khung hình ở `60 FPS` (đứng yên ở `400 px`, bước nhảy nhanh tới `1300 px`, rồi đứng yên với nhiễu camera $\sigma = 5.5\text{ px}$):

| Phương pháp lọc | Sai số Hover (`Hover RMSE`) | Độ rung tĩnh (`Hover Jitter`) | Độ trễ bước nhảy (`Step Lag RMSE`) | Thời gian ổn định (`Settling`) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Noisy Input (không lọc) | `5.37 px` | `5.74 px` | `4.06 px` | `0.0 ms` |
| Paper EMA ($\alpha = 8$) | `6.57 px` | `0.75 px` | **`204.75 px`** | **`433.3 ms`** |
| **One-Euro Filter (CHI 2012)** | **`1.84 px`** | **`0.82 px`** | **`16.66 px`** *(giảm 12.3×)* | **`0.0 ms`** |

---

## CHƯƠNG 9: MÁY TRẠNG THÁI CONTROLLER HMI v2.4 & 6 LỚP KHIÊN BẢO VỆ (`src/controller.py`)

### 9.1. Bảng Toàn bộ Hằng số Điều khiển Cốt lõi (`src/config.py`)
| Nhóm | Hằng số | Giá trị | Ý nghĩa kỹ thuật |
| :--- | :--- | :---: | :--- |
| Ổn định thời gian | `CONFIRM_FRAMES` | `3` | Số khung liên tiếp để xác nhận chuyển sang cử chỉ mới |
| | `ACTION_DELAY` | `0.4 s` | Thời gian chống lặp (*debouncing*) giữa 2 lệnh rời rạc |
| | `HAND_LOSS_GRACE_SEC` | `0.15 s` | Giữ trạng thái Drag qua chớp mất tracking 150 ms |
| Pinch & Hold | `DRAG_HOLD_DURATION` | `0.35 s` | Giữ chụm Cái–Trỏ $\ge 0.35\text{ s}$ chuyển từ Tap sang Drag |
| | `DOUBLE_PINCH_WINDOW` | `0.45 s` | Khoảng cách tối đa giữa 2 nhịp chụm để phát `DOUBLE_CLICK` |
| | `STATIC_HOLD_DURATION` | `0.85 s` | Giữ yên 3/4 ngón `0.85 s` để mở Search / Action Center |
| | `PINCH_APPROACH_RATIO` | `0.45` | $d(4,8)/L_{\text{palm}} < 0.45$ kích hoạt Pinch-Approach Freeze |
| Ngưỡng tin cậy & Gate | `MIN_ML_CONFIDENCE` | `0.60` | Ngưỡng tự tin tối thiểu cho chuột cốt lõi (`0..3, 9, 10`) |
| | `MULTITASK_MIN_ML_CONFIDENCE` | `0.75` | Ngưỡng tự tin khắt khe hơn cho cử chỉ đa nhiệm (`4..8`) |
| | `WRIST_VELOCITY_GATE_MAX` | `2.5` | Tốc độ cổ tay (`palm_ref/s`) khóa khởi tạo bấm/giữ mới |
| Hình học & 3D Depth | `PINCH_INDEX_MAX_RATIO` / `RELEASE` | `0.42` / `0.44` (Drag `0.50`) | Ngưỡng $d(4,8)/L_{\text{palm}}$ vào và nhả (Hysteresis bất đối xứng) |
| | `PINCH_MIDDLE_MAX_RATIO` / `RELEASE` | `0.45` / `0.46` | Ngưỡng $d(4,12)/L_{\text{palm}}$ vào và nhả Click Phải |
| | `PINCH_INDEX_3D_MAX_RATIO` / `Z` | `0.55` / `0.42` | Ngưỡng 3D Euclidean và độ lệch trục Z (`compute_3d_pinch_metrics`) |
| | `OPEN_PALM_EXTENDED_MEAN_MIN` / `COUNT` | `0.30` / `4` | Trung bình `soft_ext > 0.30` và $\ge 4/5$ ngón mở cho Lớp 7 |
| Chống dội & Cuộn | `POST_PINCH_SUPPRESS_SEC` | `0.45 s` | Chặn bung ngón nhầm thành `OPEN_PALM`/`ZOOM_OUT` sau khi nhả chụm |
| | `SWIPE_RECOIL_LOCK_SEC` | `0.90 s` | Khóa lệnh ngược chiều trong `0.9 s` sau khi vuốt |
| | `SCROLL_DEADZONE_PX` / `SENSITIVITY` | `4.0 px` / `2.5` | Vùng chết và hệ số cuộn tỷ lệ 2 ngón |
| Không gian ROI & Deadzone | `ROI_MARGIN_X` / `ROI_MARGIN_Y` | `0.14` / `0.14` | Lề 14% mỗi bên cho Active ROI Box (`COMFORT_ROI` Y: `0.22–0.88`) |
| | `DEFAULT_DEADZONE_PX` | `5.0 px` | Bán kính Adaptive Hysteresis Deadzone |
| Progressive Rate | `PROGRESSIVE_DEAD_NORM` / `MAX` / `GAMMA` | `0.22` / `1.65` / `1.6` | Ngưỡng chết, ngưỡng tối đa và số mũ $\gamma=1.6$ |

### 9.2. Phân tích 6 Lớp Khiên Bảo vệ trong `VirtualMouseController.process_frame()`
Mỗi khung hình đi qua tuần tự các chốt kiểm tra:
1. **Lớp 1 — Vùng hấp thụ an toàn & Khóa nghỉ (`NO_GESTURE_IDLE` + `FIST_IDLE_POSE`):** Bất kỳ trạng thái tay thả lỏng/chuyển tiếp nào bị hút vào Lớp 10 hoặc Nắm đấm Lớp 9 đều không kích hoạt lệnh OS.
2. **Lớp 2 — Temporal Stabilizer & Confidence Gate phân tầng:**
   - Phải có độ tự tin $\ge 0.60$ (nhóm cơ bản) hoặc $\ge 0.75$ (nhóm đa nhiệm `4..8`), nếu thấp hơn sẽ giữ nguyên trạng thái ổn định trước đó (`LOW_CONF`).
   - Phải giữ vững chuỗi `CONFIRM_FRAMES = 3` khung liên tiếp mới được xác nhận đổi lớp (trừ **nhả Pinch bất đối xứng**: khi ngón cái-trỏ mở vượt ngưỡng hysteresis `0.44` hoặc `0.50` khi Drag, hệ thống nhả trong **1 frame** để thao tác bấm nhanh nhạy tức thì!).
3. **Lớp 3 — Wrist-Velocity Gate (`v_norm > 2.5 palm_ref/s`):**
   - Đo vận tốc chuẩn hóa của cổ tay `LM0`: $v_{\text{norm}} = \frac{\|\text{LM}_0(t) - \text{LM}_0(t-1)\|}{L_{\text{palm}} \cdot \Delta t}$.
   - Khi người dùng đang vung/giơ/hạ tay nhanh, khóa việc **bắt đầu** bấm mới (`PINCH_INDEX`, `PINCH_MIDDLE`, `Static Hold`), **hoàn toàn không cản** di chuyển chuột `POINT_POSE` hay `DRAG_MOVE` đã giữ từ trước!
4. **Lớp 4 — Geometric Pinch/Palm Guard & 3D Depth Guard:**
   - **Pinch Index (`ID 1`):** Bắt buộc $d(4,8)/L_{\text{palm}} \le 0.42$, $d(4,8) < d(4,12)$, và 3 ngón Giữa/Áp/Út đạt `mean(soft_ext) > 0.0` với ít nhất 2/3 ngón $> -0.05$.
   - **Pinch Middle (`ID 2`):** Bắt buộc $d(4,12)/L_{\text{palm}} \le 0.45$, $d(4,12) < d(4,8)$, 3 ngón Trỏ/Áp/Út duỗi.
   - **3D Depth Guard (`enable_depth_guard = True`):** Dùng `compute_3d_pinch_metrics()` kiểm tra thêm khoảng cách 3D ($\le 0.55$ cho trỏ, $\le 0.58$ cho giữa) và **độ lệch trục sâu Z** ($|z_4 - z_{\text{tip}}| / L_{\text{palm,3D}} \le 0.42$). Nếu trên ảnh 2D hai đầu ngón trông trùng nhau nhưng trên trục Z thực tế tách xa nhau $\implies$ chặn hoàn toàn cú click giả (`depth_guarded = True`)!
   - **Open Palm Guard (`ID 7`):** Cần $\ge 4/5$ ngón có `soft_ext > 0.10` và trung bình $> 0.30$.
5. **Lớp 5 — Chống trôi, Chống rớt Drag & Chống dội ngược:**
   - *Pinch-Approach Freeze + Pinch-Anchor Lock:* Khi `POINT_POSE` thấy ngón cái lại gần ngón trỏ (`< 0.45`), đóng băng mượt (`0.25 Hz`); khi vào chụm lưu `pinch_anchor_cursor` và trả con trỏ về đúng tọa độ neo đó lúc nhả click nhanh.
   - *Hand-Loss Grace (`0.15s`):* Giữ nguyên `DRAG` qua 1–2 frame mất tay thoáng qua.
   - *Post-Pinch Suppression (`0.45s`):* Chặn bung tay sau click biến nhầm thành `OPEN_PALM` hay `ZOOM_OUT`.
   - *Directional Anti-Recoil (`0.90s`):* Sau khi vuốt (ví dụ 3 ngón sang Trái), khóa lệnh ngược chiều (Phải) trong `0.90s` để lúc rút tay về không bị lật ngược lại.
6. **Lớp 6 — Scale-Invariant Thresholds & Progressive Anchored Rate-Control:**
   - Mọi ngưỡng vuốt đều nhân với `scale_factor = clip(palm_ref / 90.0, 0.5, 2.2)` $\implies$ đứng gần hay xa camera đều đồng nhất.
   - **ProgressiveRateController** (dùng cho Lớp 4 `Zoom`, Lớp 7 `Volume`, Lớp 8 `Brightness ±2%` qua luồng nền bất đồng bộ `_brightness_thread`):
     Khi bắt đầu giữ tư thế, lưu điểm neo dọc `anchor_y`. Với độ dịch chuyển chuẩn hóa $d = (\text{anchor\_y} - y)/L_{\text{palm}}$:
     $$u = \text{clip}\!\left(\frac{|d| - 0.22}{1.65 - 0.22},\; 0,\; 1\right), \qquad R(u) = R_{\min} + (R_{\max} - R_{\min})\cdot u^{1.6}$$
     Nếu tốc độ tay giảm dưới `0.18 palm_ref/s` (dừng tay), xung dừng ngay lập tức (không bị đuôi EMA), và sau `0.20s` tự động đặt lại điểm neo mới. Đảo chiều tay cũng tự đặt lại neo ngay tại điểm quay đầu!
   - **Ánh xạ màn hình & Win32 Speed:** Active ROI lề `14%` (hoặc Comfort ROI `y: 0.22–0.88`), tùy chọn Palm Blend (`0.65 * LM8 + 0.35 * LM5`), gọi thẳng `ctypes.windll.user32.SetCursorPos` để đạt độ trễ hệ điều hành thấp nhất.

---

## CHƯƠNG 10: KIỂM CHỨNG THỰC TẾ ZERO-SHOT & KHẮC PHỤC OVERFITTING (BƯỚC 7)

### 10.1. Giao thức Kiểm chứng Không Thiên vị (`src/eval_real_world_benchmark.py`)
Giữ nguyên 100% trọng số 5 mô hình (`models/*.pkl`) và MediaPipe (`models/hand_landmarker.task`), **không huấn luyện lại trên tập Test**, **không lọc trước ảnh lỗi**:
1. **HaGRIDv2 Official Test Split (`RunningMode.IMAGE`):** **`55,500` ảnh RGB tĩnh** (`55,000` ảnh 9 lớp gốc + `500` ảnh `no_gesture`), tách biệt 100% khỏi split `train`.
   - Tỷ lệ phát hiện tay MediaPipe: **`47,811 / 55,000` (`86.93%`)**, độ trễ TB **`28.30 ms/ảnh` (`~35.3 FPS`)**; phát hiện tay trên ảnh `no_gesture`: **`90.00%`**.
2. **IPN Hand Official Test Split (`RunningMode.VIDEO`):** **`52` video webcam 640×480 @ 30fps** từ **13 người dùng mới hoàn toàn** (`212,478` khung hình liên tục có mờ chuyển động).
   - Tỷ lệ phát hiện tay MediaPipe: **`166,525 / 212,478` (`78.37%`)**, độ trễ TB **`18.82 ms/frame` (`~53.1 FPS`)**.

### 10.2. Bảng Kết quả Zero-Shot Đầy đủ của Cả 5 Mô hình (`model_sim2real_comparison.csv`)

| Model | Holdout CSV Acc | HaGRID Raw RGB Acc | HaGRID Raw Macro F1 | HaGRID Clean-View Acc | HaGRID Sim2Real Gap | HaGRID `no_gesture` FPR | IPN Semantic Raw Acc | IPN Semantic Ctrl Acc | IPN `D0X` Raw FPR | IPN `D0X` Ctrl FPR | IPN Flicker Reduction |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | 98.18% | **91.05%** | 94.51% | **98.69%** | 7.13% | 16.89% | 60.93% | 63.86% | 17.41% | 2.56% | 60.13% |
| **DT** | 96.61% | 89.96% | 93.73% | 97.89% | 6.65% | **8.89%** | 63.14% | **68.46%** | 21.19% | 2.91% | **64.16%** |
| **NB** | 96.58% | 90.92% | 93.90% | 98.64% | **5.66%** | 45.78% | 50.81% | 51.89% | 18.43% | 2.75% | 51.40% |
| **LR ★** | **98.52%** | **91.05%** | 94.66% | **98.68%** | 7.47% | **11.33%** | **65.58%** | **68.31%** | 16.91% | **2.96%** | **61.56%** |
| **SVM** | 98.82% | 91.04% | **94.69%** | 98.65% | 7.78% | 12.22% | 54.14% | 55.44% | **10.83%** | **2.46%** | 54.87% |

### 10.3. Giải mã Nguyên nhân Sim-to-Real Gap trên `LR`
- **Toàn tập không lọc (`47,811` ảnh):** `91.05%` (Macro-F1: `94.66%`).
- **82.7% ảnh góc nhìn chuẩn giải phẫu (`39,556` ảnh):** **`98.68%`** — **bằng đúng Holdout CSV!**
- **17.3% ảnh góc nghiêng nặng / che khuất / gập lửng (`8,255` ảnh):** `54.52%`.
- **Bằng chứng định lượng về nút cổ chai:** Độ lệch chuẩn hóa giữa khung xương MediaPipe dự đoán với Ground Truth của bộ HaGRID ($\|\text{mp} - \text{gt}\| / L_{\text{palm}}$) ở **ca đoán đúng là `0.0433`**, còn ở **ca đoán sai vọt lên `8.4759`** (lệch gấp ~196 lần!). $\implies$ *Kết luận khoa học: Mô hình ML không suy giảm năng lực phân tách; giới hạn nằm ở tầng ước lượng 2D landmark của MediaPipe khi tay bị che khuất nặng.*
- **Trên IPN Hand:** Controller giảm độ rung nhảy nhãn (*Flicker Rate*) ở `LR` từ **`3.46` xuống `1.33` lần/giây** (**`-61.56%`**) và nâng độ chính xác Semantic từ `65.58%` $\to$ `68.31%`.

### 10.4. Bằng chứng Khắc phục Overfitting: Before (`v1`) $\to$ After (`v2` & `v2.1`)

| Mô hình | HaGRID Raw (v1 $\to$ v2) | HaGRID Hard-View (v1 $\to$ v2) | HaGRID `no_gesture` FPR (v1 $\to$ v2) | IPN Semantic Ctrl (v1 $\to$ v2) | IPN `D0X` Pre-Guards (v2) | IPN `D0X` Full+Guards (v2.1) | IPN `D0X` Minimal+Guards | OS Triggers/phút (v2 $\to$ Full $\to$ Min) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | 90.53% $\to$ **91.05%** | 56.62% $\to$ 54.48% | 90.89% $\to$ **16.89%** | 64.03% $\to$ 63.86% | 6.17% | **2.56%** | **2.11%** | 17.56 $\to$ 15.66 $\to$ **13.36** |
| **DT** | 80.76% $\to$ **89.96%** | **7.96% $\to$ 51.98%** | 84.67% $\to$ **8.89%** | 53.42% $\to$ **68.46%** | 7.12% | **2.91%** | **2.48%** | 19.26 $\to$ 15.88 $\to$ **13.70** |
| **NB** | 86.98% $\to$ **90.92%** | 39.63% $\to$ **53.94%** | 99.11% $\to$ **45.78%** | 47.79% $\to$ **51.89%** | 14.90% | **2.75%** | **1.95%** | 30.91 $\to$ 16.36 $\to$ **12.31** |
| **LR ★** | 87.81% $\to$ **91.05%** | 42.27% $\to$ **54.52%** | 82.89% $\to$ **11.33%** | 66.92% $\to$ **68.31%** | 8.18% | **2.96%** | **2.61%** | 21.09 $\to$ 13.83 $\to$ **12.25** |
| **SVM** | 87.39% $\to$ **91.04%** | 41.88% $\to$ **54.57%** | 93.78% $\to$ **12.22%** | 52.85% $\to$ **55.44%** | 6.36% | **2.46%** | **2.05%** | 16.58 $\to$ 13.77 $\to$ **12.54** |

---

## CHƯƠNG 11: FLOATING UI, FITTS'S LAW, ZERO-DRIVER CLIENT & KIỂM THỬ

### 11.1. Pinned Floating Debug UI (`src/floating_ui.py`)
Giao diện Tkinter nổi luôn trên cùng (*Always-on-top*, điều chỉnh được độ trong suốt *Opacity* và chế độ thu gọn *Mini mode*), gồm:
- **Camera Live Feed + Overlay:** Vẽ hộp **Active ROI**, 21 điểm khớp xương, đường nối chụm ngón cái–trỏ/giữa kèm khoảng cách pixel/tỷ lệ và **Hold Progress Ring** (vòng tròn đếm ngược `0.35s` Drag hoặc `0.85s` Search/Action Center).
- **5-Model Live Arena:** Thanh so sánh trực tiếp ở đáy cửa sổ hiển thị đồng thời nhãn dự đoán và % tự tin của cả 5 mô hình (`KNN`, `DT`, `NB`, `LR`, `SVM`) trên cùng bàn tay webcam; bấm nút để chuyển mô hình nóng ngay lập tức.
- **Top Bar Controls:** Ghim cửa sổ (*Topmost Pin*), bật/tắt **Dry-Run ↔ Live OS** (khởi tạo backend PyAutoGUI/Win32 lười chỉ khi bật Live), nút **REC MP4** ghi video demo kèm HUD, chuyển Profile (`Full` ↔ `Minimal`), Power (`Eco` / `Balanced` / `Performance`), Backend (`CPU` / `GPU` / `Auto`), Cursor Mode (`Absolute ROI` ↔ `Relative Trackpad`).
- **Lưu cấu hình tự động (`src/user_settings.py`):** Mọi thiết lập HMI/Tracker được kiểm định hợp lệ và lưu vào `data/user_settings.json`.
- **Notebook 4 Tab:**
  1. *Live Monitor:* Biểu ngữ hành động tiếng Việt, trạng thái 5 ngón, khoảng cách 2D/3D, phân tích độ trễ từng tầng & log sự kiện.
  2. *10/11 Gestures Cheat Sheet:* Tự động tô sáng cử chỉ đang thực hiện.
  3. *HMI Settings:* Tùy chỉnh One-Euro vs EMA, ROI Margin, Comfort ROI, Confidence Gate, Deadzone, Palm Blend, 21-LM Smoothing, 3D Depth Guard.
  4. *Fitts's Law Sandbox:* Bài kiểm thử tương tác chuẩn **ISO 9241-9**.

### 11.2. Fitts's Law Sandbox (Chuẩn ISO 9241-9 — `FittsLawTracker`)
Để đo định lượng chất lượng điều khiển con trỏ trong HMI thay vì cảm tính, tab 4 dựng vòng tròn **9 mục tiêu** (`target_radius = 16 px`, thứ tự nhảy hình ngôi sao luân phiên qua tâm vòng tròn):
- **Chỉ số Độ khó (Index of Difficulty — ID):**
  $$ID = \log_2\!\left(\frac{D}{W} + 1\right) \quad (\text{bits})$$
  trong đó $D$ là đường kính vòng tròn mục tiêu (`ring_diameter`) và $W = 2 \cdot \text{target\_radius}$ là bề rộng mục tiêu.
- **Các chỉ số đầu ra:** `Hit Rate (%)`, `Movement Time (MT, ms)`, và **Throughput (`TP = ID / mean_MT`, bits/s)** — thước đo vàng quốc tế để so sánh hiệu năng trỏ chuột giữa các thiết bị và bộ lọc.

### 11.3. Công cụ Ghi & Đánh giá Bộ Test Webcam Thực tế (`run_recorder.bat`)
- `src/test_recorder_ui.py` & `src/test_dataset_io.py`: Cho phép người dùng tự quay từng clip ngắn gắn nhãn đúng theo 11 lớp trên chính webcam và ánh sáng phòng mình.
- `src/eval_custom_test.py`: Chấm điểm end-to-end cả 5 mô hình trên các phiên test tự thu và xuất báo cáo vào `results/custom_test_eval/`.

### 11.4. Đóng gói Zero-Driver Client & Hệ thống 86 Kiểm thử Tự động
- **Zero-Driver Client (`run_demo.bat`):**
  1. Tự dò tìm Python `>= 3.10` (`py -3` hoặc `python`).
  2. Kiểm tra môi trường; nếu chưa có thư viện sẽ tự tạo `.venv` và cài gói gọn nhẹ từ `requirements-runtime.txt` (không cần cài bộ train/Office nặng).
  3. Kết hợp cơ chế **self-healing model refit** (`_fast_refit_from_bundled_csv`) + đọc `hand_landmarker.task` qua buffer byte để chạy an toàn trên mọi máy Windows kể cả thư mục chứa ký tự Unicode tiếng Việt.
- **Deliverables Builder (`src/build_deliverables.py`):** Đọc số liệu thật từ `results/` để xuất đồng bộ `.md`, `.docx`, `.pptx`, `SLIDE_OUTLINE.md`, `QNA_BAO_VE.md`.
- **12 Bộ Kiểm thử Tự động (`tests/`, 86 Unit & Integration Tests chạy bằng `pytest`):**
  - `test_features.py`: kiểm chứng bất biến tịnh tiến, tỷ lệ, xoay $\pm 25^\circ$, lật gương và `soft_finger_extensions`.
  - `test_five_models.py`, `test_knn_fast.py`: kiểm chứng pipeline Group-CV 11 lớp, refit offline, và độ khớp tuyệt đối giữa fast GEMV KNN với `sklearn`.
  - `test_controller.py`, `test_landmark_postproc.py`: kiểm chứng toàn bộ máy trạng thái, `NO_GESTURE_IDLE`, `ProgressiveRateController`, `3D Depth Guard`, `21-LM One-Euro`, `RelativeTrackpadMapper`, Hysteresis & ROI.
  - `test_hand_tracker.py`, `test_onnx_hand_tracker.py`: kiểm chứng MediaPipe `VIDEO` mode, Unicode buffer, Power Profiles, ONNX anchors & ROI tracking.
  - `test_floating_ui.py`, `test_user_settings.py`, `test_custom_test_recorder.py`, `test_real_world_benchmark.py`, `test_zero_driver_client.py`: kiểm chứng UI, Fitts's Law, lưu cấu hình, Zero-Driver packaging và real-world evaluator.

---

## CHƯƠNG 12: HƯỚNG DẪN CHẠY & TÁI LẬP TOÀN BỘ THỰC NGHIỆM (CLI CHEAT SHEET)

```powershell
# 1. Chạy ngay sau khi clone (tự tạo .venv & mở Floating UI ở chế độ Dry-Run an toàn):
.\run_demo.bat

# 2. Mở trực tiếp bằng Python với các tùy chọn nâng cao:
python -m src.virtual_mouse --model lr --dry-run
python -m src.virtual_mouse --model lr --profile full
python -m src.virtual_mouse --model lr --profile minimal --power balanced --backend auto --dry-run
python -m src.virtual_mouse --model svm --smoother one_euro --classic-cv --dry-run
# Phím tắt trên --classic-cv: 1..5 đổi model (KNN/DT/NB/LR/SVM), m đổi Full/Minimal, d đổi Dry-Run, s đổi One-Euro/EMA, q/ESC thoát

# 3. Hiệu chuẩn riêng bàn tay qua Webcam (chụp SPACE burst 25 frame/lớp & train lại):
python -m src.collect_data --retrain

# 4. Tải lại HaGRIDv2 (train split) & xây dựng lại Dataset 16,500 mẫu:
python -m src.download_dataset --source hagrid --samples-per-class 1500
# Hoặc bộ GitHub kinivi nhẹ 3.6 MB:
python -m src.download_dataset --source kinivi --samples-per-class 600

# 5. Huấn luyện & đánh giá độc lập từng mô hình hoặc tổng hợp cả 5 mô hình + biểu đồ khoa học:
python -m src.models.knn_model
python -m src.models.decision_tree_model
python -m src.models.naive_bayes_model
python -m src.models.logistic_regression_model
python -m src.models.svm_model
python -m src.evaluate_all          # Đầy đủ (kèm Ablation, McNemar, PCA/t-SNE, Gallery)
python -m src.evaluate_all --fast   # Bỏ qua phân tích chuyên sâu

# 6. Chạy kiểm chứng Zero-Shot thực tế (55,500 ảnh HaGRIDv2 + 52 video IPN Hand):
python -m src.eval_real_world_benchmark --no-download --stage all

# 7. Ghi & đánh giá bộ test Webcam tự thu:
.\run_recorder.bat
python -m src.eval_custom_test

# 8. Sinh video/GIF demo, xuất lại toàn bộ tài liệu và chạy 86 tests:
python -m src.demo_recorder
python -m src.build_deliverables
python -m pytest tests/ -v
```

---

## CHƯƠNG 13: BỘ 20 CÂU HỎI PHẢN BIỆN HỌC THUẬT & KỸ THUẬT

1. **Vì sao không dùng Deep Learning (CNN/LSTM) mà dùng 5 thuật toán ML cổ điển?**  
   Đúng yêu cầu học phần (`KNN`, `DT`, `NB`, `LR`, `SVM`), đồng thời MediaPipe đã rút ảnh thô thành 21 điểm khớp gọn nhẹ. Trên 66 đặc trưng hình học liên tục, `SVM` đạt **98.82%** và `LR` đạt **98.52%** với độ trễ chỉ **`0.0810 ms/frame`** ngay trên CPU laptop.
2. **Skeleton Leakage là gì và nhóm đã xử lý triệt để ra sao?**  
   Nếu nhiều mẫu của cùng một người nằm ở cả Train và Test, mô hình sẽ "học thuộc" tỷ lệ tay người đó và cho điểm cao ảo. Nhóm trích xuất chỉ từ split `train` HaGRIDv2: **`16,500` mẫu từ `9,388` `user_id` thật khác nhau**, tách biệt 100% khỏi 55,500 ảnh HaGRIDv2 Test & 52 video IPN Hand, và đánh giá bằng **`StratifiedGroupKFold`**.
3. **Tại sao nâng cấp lên 66 đặc trưng liên tục hoàn toàn? Khác biệt lớn nhất là gì?**  
   Hệ trục trực giao **Gram-Schmidt $(\mathbf{u}, \mathbf{v})$** giúp bất biến lật gương/tay trái–phải và góc xoay $\pm 35^\circ$; đồng thời thay 5 bit nhị phân `0/1` cứng nhắc bằng **5 chỉ số `soft_finger_extensions` ($\tanh \in [-1, 1]$)** + 10 góc gập khớp ($\cos\theta$) + tỷ lệ `pinch_index_vs_middle_ratio`, giúp không bị gãy ngưỡng trên tay gập lửng ngoài đời.
4. **Vì sao Naive Bayes yếu hơn SVM/LR ở tầng 40D tọa độ nhưng lại tăng vọt khi lên 66 đặc trưng?**  
   Gaussian NB giả định các đặc trưng độc lập có điều kiện $\prod_j P(x_j \mid y)$. Ở tầng 40D, 40 tọa độ tương quan rất chặt nên vi phạm giả định; khi thêm 5 `soft_finger_extensions` và 11 tỷ lệ khoảng cách (56D $\to$ 66D), các lớp tách nhau rõ hơn theo từng chiều giúp NB tăng **`+1.30%`** (`95.26%` $\to$ `96.56%`).
5. **Điểm hạn chế của Decision Tree (`96.61%`) so với Logistic Regression (`98.52%`) là gì?**  
   CART chia không gian bằng các nhát cắt song song trục tọa độ (axis-aligned), tạo biên bậc thang nên kém mượt khi cổ tay xoay liên tục. Nhờ cắt tỉa chống overfit (`max_depth=10, min_samples_leaf=10`) và 66 đặc trưng liên tục, độ chính xác nhóm ảnh khó trên HaGRIDv2 của DT vẫn nhảy vọt từ `7.96%` lên `51.98%`.
6. **Vì sao chọn Logistic Regression (`LR`) làm mặc định thay vì SVM dù SVM cao hơn ở Holdout CSV?**  
   Dựa trên cân bằng tổng thể khi kiểm chứng thực tế: (1) McNemar $p = 0.0872 > 0.05$ (chênh `0.30%` không có ý nghĩa thống kê); (2) `LR` suy luận `0.0810 ms/frame`, **nhanh gấp 17.4×** `SVM` (`1.4105 ms`); (3) trên HaGRIDv2 Raw đồng hạng nhất (`91.05%`), FPR `no_gesture` thấp (`11.33%`), và trên IPN Hand đạt `68.31%` (vượt `SVM` `55.44%` tới `+12.87%`).
7. **Làm sao biết sự chênh lệch giữa 5 mô hình không phải do may mắn ngẫu nhiên?**  
   Dùng đồng thời **5-Fold `StratifiedGroupKFold` CV (`mean ± std`)**, **kiểm định McNemar** (`p = 0.087` giữa LR–SVM; `p < 0.0001` khi so `{KNN, LR, SVM}` với `{DT, NB}`), và kiểm chứng Zero-Shot trên 55,500 ảnh + 52 video.
8. **One-Euro Filter tốt hơn EMA ($\alpha = 8$) của bài báo gốc ở điểm nào?**  
   EMA cố định hệ số làm mượt nên mượt lúc đứng yên thì bị trễ lúc lia nhanh (`204.75 px`, settling `433.3 ms`). One-Euro tự điều chỉnh tần số cắt theo vận tốc, giữ hover jitter `0.82 px` trong khi giảm step lag xuống **`16.66 px`** (12.3× nhanh hơn) và settling **`0.0 ms`**. Bản v2.4 còn lọc cả **21 khớp xương** kèm **Adaptive Hysteresis Deadzone (`5.0 px`)**.
9. **Làm sao chống lỗi "bấm nhầm / trôi chuột" (*Midas Touch* & *Pinch Drift*)?**  
   Kết hợp 6 lớp khiên: Lớp 10 `NO_GESTURE_IDLE`, `FIST_IDLE_POSE`, Temporal Stabilizer 3 frame + Confidence Gate (`0.60/0.75`), **3D Depth Guard (`compute_3d_pinch_metrics`)**, Pinch-Approach Freeze (`< 0.45`) + Pinch-Anchor Lock + Adaptive Deadzone.
10. **Nếu tay đang kéo thả (Drag) mà mất nhận diện 1–2 khung hình thì sao?**  
    Cơ chế **Hand-Loss Grace Period (`150 ms`)** giữ trạng thái kéo thả qua các chớp mất tracking ngắn và chỉ nhả chuột an toàn khi tay rời camera lâu hơn `0.15 s`.
11. **Nếu đứng gần hoặc xa camera, ngưỡng vuốt 3/4 ngón có bị thay đổi không?**  
    Không. Mọi ngưỡng chuyển động tự co giãn theo `scale_factor = clip(palm_ref / 90.0, 0.5, 2.2)`.
12. **Active ROI Box giúp gì cho trải nghiệm người dùng?**  
    Ánh xạ vùng trung tâm camera (lề `14%`) ra 100% màn hình giúp dễ chạm tới Taskbar, nút Start, nút Đóng (`X`) ở 4 góc mà tay không bị trượt khỏi góc nhìn webcam.
13. **Người dùng có bàn tay khác biệt có thể tự hiệu chuẩn nhanh không?**  
    Có. Chạy `python -m src.collect_data --retrain`, bấm `SPACE` chụp burst 25 khung hình mỗi cử chỉ và tự động tái huấn luyện cả 5 mô hình.
14. **Fitts's Law Sandbox trong ứng dụng dùng để đánh giá gì?**  
    Thực thi chuẩn **ISO 9241-9** với 9 mục tiêu vòng tròn luân phiên để đo định lượng `Hit Rate (%)`, `Movement Time (ms)` và `Throughput (bits/s)`.
15. **Kiểm chứng phần mềm được đảm bảo như thế nào?**  
    Toàn bộ bất biến hình học, Group-CV 11 lớp, State Machine (`NO_GESTURE_IDLE`, `ProgressiveRateController`, `3D Depth Guard`, `Relative Trackpad`), 2D/21-LM One-Euro, GPU ONNX tracker, Zero-Driver Client và Real-World Benchmark đều có **86 Unit/Integration Tests** tự động trong `tests/`.
16. **Sim-to-Real Gap trên 55,500 ảnh HaGRIDv2 và 52 video IPN Hand cho thấy điều gì?**  
    Trên `82.7%` ảnh góc nhìn chuẩn, `LR` đạt **`98.68%`**, chỉ tụt ở `17.3%` ảnh nghiêng nặng/che khuất (nơi sai số MediaPipe lên tới `8.48` vs `0.043` $L_{\text{palm}}$). Controller (`3 frames + 0.60`) giảm **`61.56%`** hiện tượng rung nhảy nhãn (*flicker*) trên video IPN Hand.
17. **Overfitting ở v1 xuất phát từ đâu và xử lý như thế nào ở v2?**  
    Từ 3 nguyên nhân: (1) lọc trước train theo `fingers_up` nhị phân (*Selection-Bias*); (2) Class 1 trộn mẫu tổng hợp tạo hố hút OOD; (3) thiếu lớp `no_gesture`. Bản v2 bỏ lọc cứng, dùng `soft_finger_extensions`, 100% ảnh thật HaGRIDv2 `ok` cho Class 1, lát cắt `user_id` tách biệt cho Class 2, gắn Regularization và thêm Lớp 10.
18. **Tại sao phải thêm Lớp 10 `NO_GESTURE_IDLE` khi đã có Confidence Gate `0.60` và `FIST_IDLE`?**  
    Hệ đóng 10 lớp ép tay thả lỏng rơi vào 1 trong 10 lớp điều khiển với xác suất $> 0.60$ (`82.89%` FPR ở v1). Lớp 10 từ 53,043 tay không cử chỉ tạo vùng hấp thụ an toàn, kéo FPR còn `11.33%` (HaGRID) và `2.96%` / `2.61%` (IPN `D0X`).
19. **Cách chia hành động của nhóm khác gì với AirMouse, Proton, Ultraleap và Apple visionOS?**  
    Thao tác **1 tay** (tránh *Gorilla Arm* của *Proton* 2 tay), kết hợp nén Click/Double/Drag chuẩn *Point & Pinch* (*AirMouse*/*visionOS*) với cử chỉ đa ngón *Windows Precision Touchpad*, *Progressive Rate-Control*, lớp nền `D0X` kiểu *IPN Hand* và tùy chọn *Minimal Mouse* / *Relative Trackpad*.
20. **Wrist-Velocity Gate, Geometric/3D Depth Guard và Power Profiles/ONNX GPU hoạt động ra sao?**  
    *Wrist-Velocity Gate* khóa mở bấm/giữ mới khi cổ tay vung nhanh (`> 2.5 palm_ref/s`) nhưng không cản `POINT` hay `DRAG` đang giữ; kết hợp *Pinch Guard 2D*, *3D Depth Guard*, *Hysteresis nhả ID 2*, *Post-Pinch Suppression `0.45s`*, Dual Backend (CPU MediaPipe / GPU ONNX DirectML-CUDA) và 3 Power Profiles (`eco`/`balanced`/`performance`) tự hạ FPS khi vắng tay.

---

## CHƯƠNG 14: TỪ ĐIỂN THUẬT NGỮ CỐT LÕI (GLOSSARY)

| Thuật ngữ | Giải thích ngắn gọn, dễ hiểu |
| :--- | :--- |
| **HMI (*Human-Machine Interaction*)** | Ngành nghiên cứu cách con người giao tiếp với máy tính tự nhiên, chính xác và thoải mái nhất. |
| **Landmark (Điểm mốc xương)** | 21 điểm tọa độ giải phẫu trên bàn tay (`LM0` cổ tay $\to$ `LM20` đầu ngón út) do MediaPipe ước lượng. |
| **Orthogonal Basis (Hệ trục trực giao)** | Hai trục tọa độ $\mathbf{u}, \mathbf{v}$ có độ dài bằng `1` và vuông góc với nhau ($\mathbf{u} \cdot \mathbf{v} = 0$). |
| **Gram-Schmidt** | Thuật toán đại số tuyến tính biến 2 vector bất kỳ thành 2 vector vuông góc nhau — dùng để dựng trục $\mathbf{u} \perp \mathbf{v}$ gắn trên bàn tay. |
| **Invariance (Tính bất biến)** | Đặc trưng giữ nguyên giá trị dù bàn tay dịch chuyển (tịnh tiến), phóng to/nhỏ (tỷ lệ), xoay cổ tay hay lật trái/phải. |
| **Skeleton / User Leakage** | Lỗi rò rỉ dữ liệu khi ảnh của cùng một người xuất hiện ở cả tập Train và tập Test, làm điểm số cao giả tạo. |
| **Selection-Bias Overfitting** | Lỗi chỉ giữ các mẫu "quá đẹp" lúc huấn luyện nên mô hình bị gãy khi gặp ảnh nghiêng/xấu ngoài thực tế. |
| **`StratifiedGroupKFold`** | Kỹ thuật chia K-Fold vừa giữ đều tỷ lệ các lớp (Stratified), vừa giữ nguyên vẹn từng `user_id` trong một tập (Group) để chống leakage. |
| **Regularization** | Kỹ thuật phạt/kiềm chế mô hình (như giảm $C$, cắt tỉa độ sâu cây, tăng `var_smoothing`, tăng $k$) để tránh học thuộc nhiễu. |
| **Ablation Study (Nghiên cứu cắt lớp)** | Bóc tách từng nhóm đặc trưng (`40D` $\to$ `56D` $\to$ `66D`) để đo định lượng xem mỗi nhóm đóng góp thêm bao nhiêu %. |
| **McNemar Test** | Kiểm định thống kê phi tham số so sánh tỷ lệ lỗi của 2 mô hình trên cùng một tập dữ liệu để xem chênh lệch có ý nghĩa thống kê hay không. |
| **Pareto Frontier** | Tập các mô hình tối ưu nhất khi cân bằng giữa 2 mục tiêu đối nghịch (Độ chính xác cao vs Độ trễ thấp). |
| **Midas Touch Problem** | Hội chứng chạm nhầm: camera nhìn thấy mọi cử động tay bình thường (thả lỏng, vẫy tay) và tưởng nhầm là lệnh điều khiển. |
| **Pinch Drift** | Hiện tượng con trỏ bị giật lệch khỏi nút bấm đúng khoảnh khắc ngón trỏ gập xuống để chạm ngón cái. |
| **Clutching** | Cơ chế "ngắt ly hợp" (như nắm đấm `FIST_IDLE`) cho phép di chuyển hoặc nghỉ tay mà con trỏ không chạy theo. |
| **Gorilla Arm Syndrome** | Hiện tượng mỏi nhức cánh tay/vai khi phải giơ tay giữa không trung quá lâu (đặc biệt khi dùng cả 2 tay). |
| **One-Euro Filter** | Bộ lọc thông thấp thích nghi theo vận tốc (CHI 2012): đứng yên lọc sạch rung, lia nhanh bám sát không trễ. |
| **Hysteresis (Độ trễ chuyển trạng thái)** | Đặt ngưỡng *vào* khắt khe hơn ngưỡng *nhả* (ví dụ vào chụm `0.42`, nhả kéo thả `0.50`) để tránh nhảy bật tắt liên tục tại biên. |
| **Sim-to-Real Gap** | Khoảng cách chênh lệch độ chính xác giữa tập dữ liệu thí nghiệm sạch (CSV) và môi trường thực tế bên ngoài (HaGRIDv2 / IPN Hand). |
| **Zero-Shot Evaluation** | Đem mô hình đã huấn luyện đi chấm điểm trực tiếp trên bộ dữ liệu thực tế hoàn toàn mới mà **không train/tinh chỉnh lại**. |
| **FPR (*False Positive Rate*)** | Tỷ lệ báo động giả — ví dụ phần trăm khung hình không cử chỉ (`no_gesture` / `D0X`) bị máy bấm nhầm thành lệnh. |
| **Fitts's Law (ISO 9241-9)** | Mô hình toán học định chuẩn quốc tế đo tốc độ và độ chính xác thao tác trỏ chuột qua chỉ số `Throughput (bits/s)`. |
