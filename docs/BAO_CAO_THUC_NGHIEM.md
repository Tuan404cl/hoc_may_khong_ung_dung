# BÁO CÁO THỰC NGHIỆM DỰ ÁN HỌC PHẦN TƯƠNG TÁC NGƯỜI - MÁY (HMI)

**Đề tài:** Nhận diện Cử chỉ Tay Thời gian thực cho Tương tác Máy tính Không chạm – Chuẩn *Point & Pinch* và *Windows Precision Touchpad* dựa trên MediaPipe & 5 Thuật toán Học máy  
**Đơn vị:** Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET)  
**Sinh viên / Nhóm thực hiện:** `[Họ và tên / Tên nhóm]` — `[Mã sinh viên]` — `[Lớp học phần]`  
**Giảng viên hướng dẫn:** `[Giảng viên hướng dẫn]`  
**Cơ sở đối chiếu:** *Real-Time Hand Gesture Recognition for Touchless Computer Interaction: A MediaPipe-Based Virtual Mouse Implementation (Koduru et al., IJCOPE 2026)*

---

## BƯỚC 1: XÁC ĐỊNH BÀI TOÁN VÀ MỤC TIÊU ĐẦU RA

### 1.1. Đặt vấn đề & 6 Điểm yếu Cốt lõi của Hệ thống Gốc
Các thiết bị trỏ truyền thống (chuột, touchpad, màn hình cảm ứng tiếp xúc trực tiếp) hạn chế hiệu quả trong môi trường vô trùng y tế, thuyết trình từ xa hoặc hỗ trợ người hạn chế vận động. Khi tái hiện bài báo Koduru et al. (2026), chúng tôi xác định **6 điểm yếu nghiêm trọng**:
1. **Xung đột lớp ML (`[0,1,1,0,0]`):** Hai lớp `MOVE_POSE` và `TWO_FINGER_CLOSE_POSE` có cùng cấu hình ngón tay, chỉ tách bởi ngưỡng $40\text{px}$, gây phần lớn lỗi ở KNN/SVM/NB.
2. **Công thái học kém:** Giơ riêng ngón giữa để Click trái hay ngón út để Double Click gây mỏi cơ và phản cảm khi thuyết trình.
3. **Trôi con trỏ khi Click:** Gập ngón trỏ khi bấm làm đầu ngón lệch khỏi mục tiêu nhỏ.
4. **Hội chứng chạm nhầm (*Midas Touch*):** Thiếu lớp nhận diện tay thả lỏng/không cử chỉ (`NO_GESTURE_IDLE`) và khóa nghỉ an toàn (`FIST_IDLE`).
5. **Lỗi lật gương & góc xoay cổ tay:** Luật `x_tip(4) > x_ip(3)` sai với tay trái, camera lật gương và cổ tay nghiêng $\pm 25^\circ$–$35^\circ$.
6. **Rò rỉ dữ liệu & Overfitting chọn lọc:** Chia train/test ngẫu nhiên làm rò rỉ khung xương gốc, đồng thời lọc trước mẫu bằng feature nhị phân gây học vẹt ngoài thực tế.

### 1.2. Từ vựng 11 Lớp Tư thế Trực giao (*Point & Pinch + Windows Touch + NO_GESTURE_IDLE*)
| Mã | Tên Lớp (`Pose Class`) | Cấu hình Ngón tay | Hành động Hệ thống (`System Action`) |
| :---: | :--- | :--- | :--- |
| **0** | `POINT_POSE` | [0,1,0,0,0] Chỉ 1 ngón Trỏ | Di chuyển chuột mượt + tự đóng băng khi chuẩn bị chụm |
| **1** | `PINCH_INDEX_POSE` | Chụm Cái + Trỏ (3 ngón Giữa+Áp+Út duỗi - OK) | Chạm=Left Click | Chụm 2 lần=Double Click | Giữ >=0.35s=Kéo thả |
| **2** | `PINCH_MIDDLE_POSE` | Chụm Cái + Giữa (3 ngón Trỏ+Áp+Út duỗi) | Click Chuột Phải (1 lần mỗi nhịp chụm) |
| **3** | `TWO_FINGER_SCROLL_POSE` | [0,1,1,0,0] Trỏ + Giữa | Cuộn Dọc & Cuộn Ngang chuẩn Precision Touchpad |
| **4** | `ZOOM_L_POSE` | [1,1,0,0,0] Chữ L (Cái+Trỏ) | Lên/Xuống: Phóng to / Thu nhỏ tịnh tiến (Dừng tay = Ngừng & đặt lại gốc) |
| **5** | `THREE_FINGER_POSE` | [0,1,1,1,0] 3 Ngón | Lên: Task View | Xuống: Desktop | Trái/Phải: Alt+Tab | Giữ 0.85s: Search |
| **6** | `FOUR_FINGER_POSE` | [0,1,1,1,1] 4 Ngón | Trái/Phải: Virtual Desktop | Lên/Xuống: Snap | Giữ 0.85s: Action Center |
| **7** | `OPEN_PALM_POSE` | [1,1,1,1,1] Xòe 5 Ngón | Lên/Xuống: Âm lượng tịnh tiến (Dừng = Ngừng) | Vuốt Phải: Widgets (Win+W) |
| **8** | `SHAKA_BRIGHTNESS_POSE` | [1,0,0,0,1] Shaka (Cái+Út) | Lên/Xuống: Độ sáng +-2% tịnh tiến theo khoảng cách (Dừng = Ngừng & đặt lại gốc) |
| **9** | `FIST_IDLE_POSE` | [0,0,0,0,0] Nắm đấm | Nghỉ tay an toàn (Clutch Idle) - khóa mọi lệnh OS |
| **10** | `NO_GESTURE_IDLE` | Tay nghỉ / Chuyển tiếp | Không cử chỉ - chống chạm nhầm Midas Touch, khóa mọi lệnh OS |

### 1.3. Đối sánh với các Dự án & Chuẩn Tương đồng (*Related Work*)
| Hệ thống / Nghiên cứu | Kiến trúc Phân loại | Cách chia Hành động & Thao tác | Cơ chế Nghỉ tay / Chống Chạm nhầm (*Clutching*) |
| :--- | :--- | :--- | :--- |
| *AI Virtual Mouse* (Murtaza) | Luật hình học 21 landmarks | 3–4 lệnh: 1 ngón trỏ di chuyển, chụm cái–trỏ Click trái, cái–giữa Click phải | Không có (rời tay khỏi vùng ROI) |
| *Proton* (`Viral-Doshi`) | Bitwise ngón tay + **2 tay** | Chia `PINCH_MAJOR`/`PINCH_MINOR` (tay phụ chỉnh âm lượng/độ sáng) + `V_GEST` + Voice | `FIST` hoặc lệnh giọng nói |
| *AirMouse* (`Rcidshacker`) | Landmarks + State Machine + One-Euro | Nén Click trái / Double Click / Drag vào **chụm cái–trỏ** theo thời gian giữ; 2 ngón cuộn | Mở rộng ngón / ngừng chụm |
| `kinivi` (MediaPipe TFLite) | 2 MLP tách biệt (Tĩnh + Quỹ đạo) | `keypoint_classifier` (4 pose tĩnh) + `point_history` (quỹ đạo ngón trỏ) | Tư thế `Open` / `Close` tĩnh |
| *IPN Hand* (ICPR 2020) | 14 lớp video liên tục (Temporal) | Gán nhãn trực tiếp hành động động `B0A`/`B0B`, `G01–G11` | Lớp nền tường minh **`D0X`** |
| *Ultraleap TouchFree* | Camera độ sâu 3D (IR Stereo) | Tránh Pinch mid-air; dùng đẩy tiến (**Air Push**) hoặc *Hover & Hold* | Kéo tay lùi sâu theo trục Z |
| *Apple visionOS* / *Meta Quest* | Eye-gaze + Pinch / Raycast + Pinch | Nhìn hoặc chiếu tia chọn, micro-pinch để tap/drag/scroll | Thả chụm (*Un-pinch*) tức thì |
| **Hệ thống đề xuất (v2.4)** | **11 lớp ML + 66D liên tục + State Machine** | **Nén Click/Double/Drag theo `Point & Pinch` + Progressive Rate + Touchpad + Mode `Full/Minimal`** | **`FIST_IDLE` + `NO_GESTURE_IDLE` + `Wrist-Velocity Gate` + `3D Depth/Pinch Guard`** |

---

## BƯỚC 2: THU THẬP VÀ CHUẨN HÓA DỮ LIỆU THẬT CHỐNG RÒ RỈ & ANTI-OVERFITTING (HAGRIDV2 TRAIN SPLIT)

### 2.1. Quy trình Xây dựng Bộ Dữ liệu v2 (`src/download_dataset.py` & `src/collect_data.py`)
- **Nguồn dữ liệu người thật quy mô lớn (chỉ tách từ split `train` của HaGRIDv2):** Trích xuất trực tiếp từ **HaGRIDv2 `annotations/train/*.json`** qua [`hukenovs/hagrid`](https://github.com/hukenovs/hagrid), tách biệt hoàn toàn với 55,500 ảnh `test` và 52 video IPN Hand Test. Bao gồm 9 nguồn cử chỉ thật (`one`, `ok` cho dáng OK của `PINCH_INDEX_POSE`, `two_up`/`peace`, `thumb_index`, `three`, `four`, `palm`/`stop`, `call`, `fist`), lớp `PINCH_MIDDLE_POSE` (Middle-OK: chụm Cái+Giữa, 3 ngón Trỏ/Áp/Út duỗi) neo trên lát cắt `user_id` tách biệt của `palm`/`stop`, và lớp **10 (`NO_GESTURE_IDLE`)** lấy từ **53,043 bàn tay `no_gesture` / tay phụ không cử chỉ thật**.
- **Loại bỏ *Selection-Bias Overfitting*:** Bỏ bộ lọc cứng theo `fingers_up` trong bước lấy mẫu (vốn cắt bỏ các bàn tay nghiêng/gập lửng ngoài đời), giữ lại cả các mẫu góc nghiêng thực tế + `30%` nhiễu vị trí khớp (`1.6px`), giúp tập huấn luyện phản ánh đúng phân bố webcam thật.
- **Chuẩn hóa `PINCH_INDEX_POSE` & `PINCH_MIDDLE_POSE` sang dáng 3 ngón duỗi (OK / Middle-OK):** `PINCH_INDEX_POSE` sử dụng **100% ảnh người thật HaGRIDv2 `ok`** (Cái+Trỏ chạm, Giữa+Áp+Út duỗi) ở cả Train và Test, trong khi `PINCH_MIDDLE_POSE` dùng lát cắt `user_id` tách biệt của `palm`/`stop` (0% rò rỉ người dùng với `OPEN_PALM_POSE`), giúp tay tự nhiên khi chuyển từ `POINT` sang `OPEN_PALM` rồi chụm nhẹ.
- **Chống Leakage theo Người dùng thật (`user_id`):** Toàn bộ **`16,500` mẫu** (`1,500 mẫu/lớp x 11 lớp`) được lấy từ **`9,388` người dùng thật khác nhau (`skeleton_group_id`)**, lật gương 50% trái/phải và đánh giá bằng `StratifiedGroupKFold` — bảo đảm **100% người ở tập Test chưa từng xuất hiện ở Train**.
- **Công cụ hiệu chuẩn cá nhân (`collect_data.py`):** Hỗ trợ chế độ chụp nhanh `SPACE` burst 25 khung hình/tư thế và tái huấn luyện ngay (`--retrain`).

---

## BƯỚC 3: TRÍCH CHỌN 66 ĐẶC TRƯNG LIÊN TỤC BẤT BIẾN XOAY, TỶ LỆ & LẬT GƯƠNG (`src/features.py`)

Để khắc phục hoàn toàn hiện tượng sai lệch khi nghiêng cổ tay hay đổi tay trái/phải và loại bỏ vách ngăn gián đoạn của ngưỡng nhị phân, chúng tôi xây dựng **hệ tọa độ giải phẫu trực giao Gram-Schmidt** $(\mathbf{u}, \mathbf{v})$ tại cổ tay (`LM0`):
$$\mathbf{v} = \frac{\text{LM}_9 - \text{LM}_0}{\|\text{LM}_9 - \text{LM}_0\|}, \quad \mathbf{u} = \text{normalize}\big((\text{LM}_5 - \text{LM}_{17}) - ((\text{LM}_5 - \text{LM}_{17})\cdot \mathbf{v})\mathbf{v}\big)$$
Vector đặc trưng liên tục hoàn toàn **`66` chiều** gồm 3 tầng:
1. **Tầng 1 (40 đặc trưng):** Chiếu `LM1..LM20` lên $(\mathbf{u}, \mathbf{v})$ và chuẩn hóa theo bán kính bàn tay $S$ (loại bỏ `LM0` luôn bằng 0).
2. **Tầng 2 (16 đặc trưng):** **5 đặc trưng duỗi ngón liên tục `soft_finger_extensions`** (`thumb_ext..pinky_ext`, dùng $\tanh \in [-1, 1]$ thay cho 5 bit nhị phân `0/1` gián đoạn ở v1) + 11 khoảng cách/tỷ lệ chuẩn hóa theo $L_{\text{palm}}$ (nổi bật `pinch_index_vs_middle_ratio = d(4,8)/d(4,12)`).
3. **Tầng 3 (10 đặc trưng):** Cosin góc gập khớp ($\cos \theta$) tại 10 khớp MCP/PIP/IP/DIP của 5 ngón tay.

### Kết quả Nghiên cứu Cắt lớp Đặc trưng (Feature Ablation — 5-Fold Group CV)
| Mô hình | Tier 1: Tọa độ 40D (%) | Tier 2: +Ngón & Khoảng cách 56D (%) | Tier 3: +Góc gập khớp 66D (%) | Tăng trưởng (40D → 66D) |
| :---: | :---: | :---: | :---: | :---: |
| **KNN** | 98.28% | 98.36% | **98.22%** | `-0.06%` |
| **DT** | 96.49% | 96.67% | **96.65%** | `+0.16%` |
| **NB** | 95.26% | 96.81% | **96.56%** | `+1.30%` |
| **LR** | 98.32% | 98.56% | **98.52%** | `+0.20%` |
| **SVM** | 98.70% | 98.80% | **98.66%** | `-0.04%` |

- **Độ quan trọng đặc trưng (`results/feature_importance.png`):**
  - *Top Permutation Importance (LR):* `middle_tip_palm_ratio` (5.74%), `lm12_v` (4.30%), `lm8_v` (3.32%), `index_ext` (2.31%), `pinky_ext` (2.25%).
  - *Top Gini Split Importance (DT):* `pinch_index_vs_middle_ratio` (19.91%), `thumb_ext` (19.66%), `middle_tip_palm_ratio` (11.07%), `dist_middle_ring_norm` (9.76%), `index_tip_palm_ratio` (9.69%).
- **Khả năng phân tách không gian ẩn (`results/pca_tsne_clusters.png`):** 2 thành phần PCA đầu giải thích **36.96%** phương sai; phép chiếu t-SNE cho thấy 11 cụm tư thế tách biệt rõ rệt (bao gồm `NO_GESTURE_IDLE`).

---

## BƯỚC 4: 5 MODULE THUẬT TOÁN HỌC MÁY ĐỘC LẬP CÓ REGULARIZATION (`src/models/`)

| Module | Thuật toán | Siêu tham số v2 (Chống Overfitting) & Lý do lựa chọn (5-Fold Group CV) |
| :--- | :--- | :--- |
| `knn_model.py` | **KNN** | `n_neighbors=7`, `weights='distance'`, Euclid: mở rộng lân cận so với `k=5` để giảm nhạy nhiễu ngoài thực tế; tối ưu suy luận thời gian thực bằng float32 GEMV shortlist + rerank float64. |
| `decision_tree_model.py` | **Decision Tree** | CART `gini`, `max_depth=10`, `min_samples_leaf=10`, `min_samples_split=20`: cắt tỉa mạnh chống học vẹt nhánh sâu. |
| `naive_bayes_model.py` | **Gaussian NB** | `var_smoothing=0.12`: tăng làm mượt phương sai giảm quá tự tin khi khớp bị che khuất. |
| `logistic_regression_model.py` | **Logistic Reg (Mặc định `LR`)** | Multinomial L2, `C=0.5`, `max_iter=1500`: biên tuyến tính mượt, tổng quát hóa thực tế cân bằng nhất & độ trễ siêu thấp (`0.0810 ms`, đứng thứ 2 chỉ sau DT). |
| `svm_model.py` | **SVM (RBF)** | `SVC(kernel='rbf', C=1.0, gamma='scale')` + `CalibratedClassifierCV(cv=3)`: giảm `C` từ `3.0` xuống `1.0` để tránh ôm sát ngoại lai. |

---

## BƯỚC 5: ĐÁNH GIÁ KHOA HỌC (ZERO-LEAKAGE HOLDOUT + 5-FOLD GROUP CV + MCNEMAR)

| Mã | Mô hình Học máy | Holdout Acc (%) | 5-Fold Group CV (%) | Precision (%) | Recall (%) | F1 Macro (%) | Single Infer (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | K-Nearest Neighbors (KNN, k=7) | **98.18%** | `98.22% ± 0.12%` | 98.22% | 98.18% | 98.17% | `0.9736` |
| **DT** | Decision Tree (CART, depth=10, leaf>=10) | **96.61%** | `96.65% ± 0.15%` | 96.65% | 96.61% | 96.62% | `0.0724` |
| **NB** | Gaussian Naive Bayes (GNB) | **96.58%** | `96.56% ± 0.24%` | 96.74% | 96.58% | 96.55% | `0.1892` |
| **LR** | Logistic Regression (Multinomial L2) | **98.52%** | `98.52% ± 0.22%` | 98.56% | 98.52% | 98.51% | `0.0810` |
| **SVM** | Support Vector Machine (RBF Kernel) | **98.82%** | `98.66% ± 0.13%` | 98.84% | 98.82% | 98.82% | `1.4105` |

- **So sánh thống kê & lựa chọn mô hình mặc định (`LR`):** Trên tập CSV giữ người dùng (`16,500` mẫu, `9,388` `user_id`), `SVM` đạt Holdout **`98.82%`** (`98.66% ± 0.13%` CV), còn `LR` đạt **`98.52%`** (`98.52% ± 0.22%` CV) và độ trễ chỉ **`0.0810 ms/frame`** (~17.4× nhanh hơn `SVM` `1.4105 ms`). Khi kiểm chứng zero-shot ngoài thực tế (Bước 7), **`LR` đạt sự cân bằng tổng quát hóa tốt nhất** (HaGRIDv2 Raw `91.05%` đồng hạng cao nhất với `KNN`, FPR `no_gesture` `11.33%`, IPN Semantic+Ctrl `68.31%`, đồng thời vượt `DT` **`+1.91%`** trên Holdout CSV và **`+1.09%`** trên HaGRIDv2 Raw), do đó được chọn làm `DEFAULT_MODEL_KEY = "lr"`.
- **Biểu đồ đính kèm trong `results/`:** `model_comparison_chart.png`, `all_confusion_matrices.png`, `hyperparameter_curves.png`, `ablation_study.png`, `feature_importance.png`, `pca_tsne_clusters.png`, `pareto_accuracy_latency.png`.

---

## BƯỚC 6: PHÂN TÍCH LỖI DỰ ĐOÁN SAI, TỐI ƯU HMI & ĐÁNH GIÁ HÀNH VI

### 6.1. Phân tích Trường hợp Dự đoán Sai Thực tế (`results/misclassified_gallery.png`)
- **SVM (`39` lỗi / `3300` mẫu test) & LR (`49` lỗi):** Vì tập dữ liệu v2 giữ nguyên các mẫu nghiêng/khó không qua lọc cứng nên độ chính xác Holdout giảm nhẹ từ 99.9% xuống **`98.52–98.82%`** một cách lành mạnh, đổi lại độ bền vượt trội trước biến thiên thực tế; lỗi còn lại chủ yếu là các tay thả lỏng ở ranh giới với các tư thế đa ngón hoặc chụm lửng.
- **KNN (`60` lỗi / `3300` mẫu test):** Đạt `98.18%`, độ trễ suy luận đơn khung hình `0.9736 ms` (được tăng tốc trong runtime bằng float32 GEMV shortlist + exact float64 rerank).
- **Gaussian Naive Bayes (`113` lỗi / `3300` mẫu test):** Giả định độc lập có điều kiện $\prod_j P(x_j|y)$ bị vi phạm bởi 40 tọa độ khớp tương quan chặt và 10 góc khớp, khiến các cặp có cấu hình ngón gần nhau dễ nhầm khi tay xoay nghiêng.
- **Decision Tree (`112` lỗi):** Chia trực giao theo từng trục đơn lẻ tạo đường biên bậc thang (`96.61%`).

### 6.2. Tối ưu Trải nghiệm Tương tác HMI (`src/smoothing.py`, `src/controller.py` & Hệ thống v2.4)
| Bộ lọc Con trỏ | Độ rung khi đứng yên (`Hover Jitter`) | Sai số Hover (`RMSE`) | Độ trễ khi lia nhanh (`Step Lag RMSE`) | Thời gian ổn định (`Settling`) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Noisy Input | `5.74 px` | `5.37 px` | `4.06 px` | `0.0 ms` |
| Paper EMA ($\alpha=8$) | `0.75 px` | `6.57 px` | `204.75 px` | `433.3 ms` |
| **One-Euro Filter (CHI 2012)** | **`0.82 px`** | **`1.84 px`** | **`16.66 px`** | **`0.0 ms`** |

Ngoài ra tầng điều khiển & runtime hiện tại (**v2.4**) tích hợp đầy đủ:
- **Làm mượt & Bảo vệ Chiều sâu (21-Landmark + 3D Depth Guard):** **21-Landmark One-Euro Smoothing** (`LandmarkOneEuroSmoother` bất biến theo `palm_ref`, tự reset khi mất tay/nhảy khung) + **3D Depth Guard** (`compute_3d_pinch_metrics` dùng `world_landmarks`/`landmarks_3d` kiểm tra khoảng cách 3D và độ lệch trục Z để chặn chụm giả 2D) + **Wrist-Occlusion ROI Tracking**.
- **Điều khiển Cử chỉ & Chống chạm nhầm (v2.1–v2.2):** **Active ROI Box** (lề 14% vươn tới 4 góc + **Comfort ROI** tùy chọn `y: 0.22–0.88`), **Ngưỡng tỷ lệ theo `palm_ref`**, **Lớp `10: NO_GESTURE_IDLE` + `FIST_IDLE`**, **ML Confidence Gate phân tầng (`0.60` chuột cốt lõi / `0.75` đa nhiệm `4..8`)**, **Wrist-Velocity Gate (`> 2.5 palm_ref/s`)**, **Geometric Pinch & Palm Guard** (`d(4,8)/L_palm <= 0.42`, `d(4,12)/L_palm <= 0.45`, kiểm tra 3 ngón duỗi cho ID 1/ID 2 & >=4/5 ngón mở cho ID 7), **Hysteresis nhả ID 2**, **Post-Pinch Suppression (`0.45s`)**, **Directional Anti-Recoil (`0.90s`)**, và **Progressive Anchored Rate-Control (`ProgressiveRateController`)** điều khiển tịnh tiến theo độ dịch chuyển dọc cho Zoom L (Lớp 4), Âm lượng Open Palm (Lớp 7) và Độ sáng Shaka `+-2%` async worker (Lớp 8).
- **Chế độ Con trỏ & Hiệu năng Phần cứng (v2.3–v2.4):** **Dual Hand-Tracker Backend** (CPU MediaPipe `RunningMode.VIDEO` & GPU ONNX Runtime DirectML/CUDA qua `src/onnx_hand_tracker.py`, `--backend cpu|gpu|auto`, tự động fallback CPU), **Low-CPU Power Profiles** (`eco` 20 FPS/192px, `balanced` 30 FPS/224px, `performance` 60 FPS/256px + Idle Standby `8/10/15 FPS`), **Cursor Modes** (`Absolute ROI` ↔ `Relative Trackpad` với `relative_gain`), **Adaptive Hysteresis Deadzone** (`deadzone_px = 5.0`), **Palm Blend**, **Cuộn 2 ngón tỷ lệ mượt + Win32 `SetCursorPos`**, **Lưu cấu hình `user_settings.json` + bật/tắt Live Arena**, **Interaction Profile (`Full` ↔ `Minimal`)**, **Pinch-Anchor Lock**, **Grace Period `150ms`**, **Hold Progress Ring** và bài kiểm thử **Fitts's Law (ISO 9241-9)**.
- **Đóng gói Zero-Driver Client & Kiểm thử:** Script khởi chạy tự động (`run_demo.bat`, `run_recorder.bat`) tự tạo `.venv` + cài `requirements-runtime.txt`, cơ chế **self-healing model refit** khi khác phiên bản `scikit-learn`, xử lý an toàn đường dẫn Unicode, công cụ ghi & đánh giá webcam thực tế (`test_recorder_ui.py`, `eval_custom_test.py`), và **86 Unit/Integration Tests** (`pytest`).

---

## BƯỚC 7: KIỂM CHỨNG THỰC TẾ ZERO-SHOT (55,500 ẢNH HAGRIDV2 + 52 VIDEO IPN HAND) & KHẮC PHỤC OVERFITTING (BEFORE v1 → AFTER v2.1)

Để đánh giá không thiên vị hiện tượng *Sim-to-Real Gap* và hiệu quả khắc phục *Selection-Bias Overfitting*, toàn bộ 5 mô hình được giữ nguyên trọng số và kiểm định zero-shot trên **55,500 ảnh RGB gốc HaGRIDv2 Official Test** (`RunningMode.IMAGE`, không lọc trước) và **52 video webcam liên tục IPN Hand Test** (`212,478` frames, 13 người dùng mới, `RunningMode.VIDEO`):

> **Lưu ý phạm vi benchmark:** Bảng đối chiếu dưới đây ghi nhận kết quả đo trên lõi ML 5 mô hình + Controller **v2.1/v2.2**; các nâng cấp **v2.3–v2.4** (Power Profiles, GPU ONNX tracker, 21-Landmark One-Euro Smoothing, 3D Depth Guard, Progressive Rate-Control, Relative Trackpad & Adaptive Deadzone) giữ nguyên 5 mô hình ML đã kiểm chứng và bổ sung khả năng vận hành mượt, chống rung và tiết kiệm CPU trên webcam thật.

| Mô hình | HaGRID Raw RGB Acc (v1 → v2) | HaGRID Hard-View Acc (v1 → v2) | HaGRID `no_gesture` Gated FPR (v1 → v2) | IPN Semantic+Ctrl Acc (v1 → v2) | IPN `D0X` Ctrl FPR (v1 → v2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KNN** | 90.53% -> 91.05% | 56.62% -> 54.48% | 90.89% -> 16.89% | 64.03% -> 63.86% | 13.64% -> 2.56% |
| **DT** | 80.76% -> 89.96% | 7.96% -> 51.98% | 84.67% -> 8.89% | 53.42% -> 68.46% | 20.42% -> 2.91% |
| **NB** | 86.98% -> 90.92% | 39.63% -> 53.94% | 99.11% -> 45.78% | 47.79% -> 51.89% | 37.50% -> 2.75% |
| **LR (Default)** | 87.81% -> 91.05% | 42.27% -> 54.52% | 82.89% -> 11.33% | 66.92% -> 68.31% | 16.38% -> 2.96% |
| **SVM** | 87.39% -> 91.04% | 41.88% -> 54.57% | 93.78% -> 12.22% | 52.85% -> 55.44% | 24.80% -> 2.46% |

### 7.1. Hiệu quả Tầng Bảo vệ Tương tác v2.1 (*Wrist-Velocity Gate* + *Geometric Pinch Guard* + *Minimal Profile*) trên IPN Hand
| Mô hình | v2 Pre-Guards `D0X` FPR | v2.1 Full + Guards `D0X` FPR | v2.1 Minimal + Guards `D0X` FPR | OS Triggers/phút (v2 → Full → Minimal) |
| :--- | :---: | :---: | :---: | :---: |
| **KNN** | 6.17% | **2.56%** | **2.11%** | `17.56` → `15.66` → **`13.36`** |
| **DT** | 7.12% | **2.91%** | **2.48%** | `19.26` → `15.88` → **`13.70`** |
| **NB** | 14.90% | **2.75%** | **1.95%** | `30.91` → `16.36` → **`12.31`** |
| **LR** | 8.18% | **2.96%** | **2.61%** | `21.09` → `13.83` → **`12.25`** |
| **SVM** | 6.36% | **2.46%** | **2.05%** | `16.58` → `13.77` → **`12.54`** |

- **Triệt tiêu Overfitting & hố hút OOD:** Decision Tree trên nhóm góc khó/nghiêng của HaGRIDv2 nhảy vọt từ **`7.96%`** (v1) lên **`51.98%`** (v2/v2.1); lỗi hút nhầm của `PINCH_INDEX` trên `B0A`/`D0X` được loại bỏ nhờ chuyển Class 1 sang **100% ảnh thật HaGRIDv2 `ok`** kết hợp **Geometric Pinch Guard đối xứng** & **Post-Pinch Transition Suppression (`0.45s`)**.
- **Chống chạm nhầm (Anti-Midas-Touch):** Nhờ Lớp `10: NO_GESTURE_IDLE`, tỷ lệ kích hoạt nhầm trên ảnh `no_gesture` HaGRIDv2 ở mô hình mặc định `LR` giảm từ **`82.89%`** (v1) xuống còn **`11.33%`**. Trên 52 video IPN Hand, Semantic+Ctrl tăng từ **`66.92%`** lên **`68.31%`**; FPR trên `D0X` giảm từ **`16.38%`** xuống **`2.96%`** ở chế độ `Full` và còn **`2.61%`** (`12.25` OS triggers/phút) ở chế độ `Minimal Mouse`.
- **Biểu đồ & Báo cáo chi tiết:** Xem `results/real_world_benchmark/before_vs_after_v1_v2.png`, `results/real_world_benchmark/ipn_hand_confusion_and_fpr.png` và `results/real_world_benchmark/REAL_WORLD_BENCHMARK_REPORT.md`.
