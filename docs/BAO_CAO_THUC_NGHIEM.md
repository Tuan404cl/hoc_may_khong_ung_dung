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
4. **Hội chứng chạm nhầm (*Midas Touch*):** Thiếu tư thế nghỉ tay an toàn (*Safe Clutch*).
5. **Lỗi lật gương & góc xoay cổ tay:** Luật `x_tip(4) > x_ip(3)` sai với tay trái, camera lật gương và cổ tay nghiêng $\pm 25^\circ$–$35^\circ$.
6. **Rò rỉ dữ liệu & nhiễu khung hình:** Chia train/test ngẫu nhiên làm rò rỉ khung xương gốc, thiếu bộ lọc thích nghi tốc độ (*One-Euro*) và đếm frame cứng thay vì đồng hồ thực.

### 1.2. Từ vựng 10 Lớp Tư thế Trực giao (*Point & Pinch + Windows Touch*)
| Mã | Tên Lớp (`Pose Class`) | Cấu hình Ngón tay | Hành động Hệ thống (`System Action`) |
| :---: | :--- | :--- | :--- |
| **0** | `POINT_POSE` | [0,1,0,0,0] Chỉ 1 ngón Trỏ | Di chuyển chuột mượt + tự đóng băng khi chuẩn bị chụm |
| **1** | `PINCH_INDEX_POSE` | Chụm Cái + Trỏ | Chạm=Left Click | Chụm 2 lần=Double Click | Giữ >=0.35s=Kéo thả |
| **2** | `PINCH_MIDDLE_POSE` | Chụm Cái + Giữa (Trỏ duỗi) | Click Chuột Phải (1 lần mỗi nhịp chụm) |
| **3** | `TWO_FINGER_SCROLL_POSE` | [0,1,1,0,0] Trỏ + Giữa | Cuộn Dọc & Cuộn Ngang chuẩn Precision Touchpad |
| **4** | `ZOOM_L_POSE` | [1,1,0,0,0] Chữ L (Cái+Trỏ) | Khép/Mở khoảng cách Cái-Trỏ để Zoom Out / Zoom In |
| **5** | `THREE_FINGER_POSE` | [0,1,1,1,0] 3 Ngón | Lên: Task View | Xuống: Desktop | Trái/Phải: Alt+Tab | Giữ 0.85s: Search |
| **6** | `FOUR_FINGER_POSE` | [0,1,1,1,1] 4 Ngón | Trái/Phải: Virtual Desktop | Lên/Xuống: Snap | Giữ 0.85s: Action Center |
| **7** | `OPEN_PALM_POSE` | [1,1,1,1,1] Xòe 5 Ngón | Lên/Xuống: Tăng/Giảm Âm lượng | Vuốt Phải: Widgets (Win+W) |
| **8** | `SHAKA_BRIGHTNESS_POSE` | [1,0,0,0,1] Shaka (Cái+Út) | Đưa Lên/Xuống: Tăng/Giảm Độ sáng màn hình +-10% |
| **9** | `FIST_IDLE_POSE` | [0,0,0,0,0] Nắm đấm | Nghỉ tay an toàn (Clutch Idle) - khóa mọi lệnh OS |

---

## BƯỚC 2: THU THẬP VÀ CHUẨN HÓA DỮ LIỆU CHỐNG RÒ RỈ (ZERO-LEAKAGE)

### 2.1. Quy trình Xây dựng Bộ Dữ liệu (`src/download_dataset.py` & `src/collect_data.py`)
- **Nguồn dữ liệu thật:** Tải trực tiếp `data/raw_keypoint_github.csv` từ kho mã nguồn mở [`kinivi/hand-gesture-recognition-mediapipe`](https://github.com/kinivi/hand-gesture-recognition-mediapipe) gồm **4,787 mẫu bàn tay người thật** (21 landmarks).
- **Chống Skeleton Leakage tuyệt đối:** Trước khi tổng hợp 10 lớp, toàn bộ khung xương gốc được phân vùng thành **`50` nhóm tách biệt hoàn toàn (`skeleton_group_id`)**. Mỗi mẫu sinh ra kế thừa `skeleton_group_id` của bàn tay gốc, đảm bảo khi chạy `StratifiedGroupKFold` không có khung xương nào xuất hiện đồng thời ở Train và Test.
- **Quy mô & Đa dạng thực tế:** **`6,000` mẫu** (`600 mẫu/lớp x 10 lớp`), bao gồm biến thiên tỷ lệ bàn tay (`0.90–1.12`), góc nghiêng cổ tay $\pm 34^\circ$, lật gương 50% trái/phải và 6% nhiễu chuyển tiếp tư thế.
- **Công cụ hiệu chuẩn cá nhân (`collect_data.py`):** Hỗ trợ chế độ chụp nhanh `SPACE` burst 25 khung hình/tư thế và tái huấn luyện ngay (`--retrain`).

---

## BƯỚC 3: TRÍCH CHỌN 66 ĐẶC TRƯNG BẤT BIẾN XOAY, TỶ LỆ & LẬT GƯƠNG (`src/features.py`)

Để khắc phục hoàn toàn hiện tượng sai lệch khi nghiêng cổ tay hay đổi tay trái/phải, chúng tôi xây dựng **hệ tọa độ giải phẫu trực giao Gram-Schmidt** $(\mathbf{u}, \mathbf{v})$ tại cổ tay (`LM0`):
$$\mathbf{v} = \frac{\text{LM}_9 - \text{LM}_0}{\|\text{LM}_9 - \text{LM}_0\|}, \quad \mathbf{u} = \text{normalize}\big((\text{LM}_5 - \text{LM}_{17}) - ((\text{LM}_5 - \text{LM}_{17})\cdot \mathbf{v})\mathbf{v}\big)$$
Vector đặc trưng **`66` chiều** gồm 3 tầng:
1. **Tầng 1 (40 đặc trưng):** Chiếu `LM1..LM20` lên $(\mathbf{u}, \mathbf{v})$ và chuẩn hóa theo bán kính bàn tay $S$ (loại bỏ `LM0` luôn bằng 0).
2. **Tầng 2 (16 đặc trưng):** 5 trạng thái duỗi ngón tay bất biến góc xoay + 11 khoảng cách/tỷ lệ chuẩn hóa theo $L_{\text{palm}}$ (nổi bật `pinch_index_vs_middle_ratio = d(4,8)/d(4,12)`).
3. **Tầng 3 (10 đặc trưng):** Cosin góc gập khớp ($\cos \theta$) tại 10 khớp MCP/PIP/IP/DIP của 5 ngón tay.

### Kết quả Nghiên cứu Cắt lớp Đặc trưng (Feature Ablation — 5-Fold Group CV)
| Mô hình | Tier 1: Tọa độ 40D (%) | Tier 2: +Ngón & Khoảng cách 56D (%) | Tier 3: +Góc gập khớp 66D (%) | Tăng trưởng (40D → 66D) |
| :---: | :---: | :---: | :---: | :---: |
| **KNN** | 89.23% | 93.93% | **95.02%** | `+5.79%` |
| **DT** | 83.05% | 92.97% | **92.40%** | `+9.35%` |
| **NB** | 58.30% | 82.90% | **86.40%** | `+28.10%` |
| **LR** | 95.18% | 96.95% | **97.05%** | `+1.87%` |
| **SVM** | 96.17% | 96.75% | **97.42%** | `+1.25%` |

- **Độ quan trọng đặc trưng (`results/feature_importance.png`):**
  - *Top Permutation Importance (LR):* `lm3_v` (6.42%), `pinch_index_vs_middle_ratio` (6.15%), `lm6_v` (4.48%), `lm11_v` (3.95%), `lm2_v` (3.56%).
  - *Top Gini Split Importance (DT):* `pinky_up` (17.90%), `index_up` (10.31%), `middle_up` (10.29%), `dist_thumb_middle_norm` (10.29%), `lm4_u` (10.22%).
- **Khả năng phân tách không gian ẩn (`results/pca_tsne_clusters.png`):** 2 thành phần PCA đầu giải thích **31.82%** phương sai; phép chiếu t-SNE cho thấy 10 cụm tư thế tách biệt rõ rệt.

---

## BƯỚC 4: 5 MODULE THUẬT TOÁN HỌC MÁY ĐỘC LẬP (`src/models/`)

| Module | Thuật toán | Siêu tham số & Lý do lựa chọn (Xác nhận qua 5-Fold Group CV) |
| :--- | :--- | :--- |
| `knn_model.py` | **KNN** | `n_neighbors=5`, `weights='distance'`, Euclid: cân bằng giữa nhiễu biên (`k=1`) và làm mờ ranh giới (`k>=9`). |
| `decision_tree_model.py` | **Decision Tree** | CART `gini`, `max_depth=12`, `min_samples_split=4`: đủ sâu tách 10 lớp mà không overfitting. |
| `naive_bayes_model.py` | **Gaussian NB** | `var_smoothing=0.08`: ổn định phương sai cho 5 biến nhị phân `fingers_up` và các biến góc tương quan. |
| `logistic_regression_model.py` | **Logistic Reg** | Multinomial L2, `C=1.5`, `max_iter=1000`: ranh giới tuyến tính mượt, độ trễ suy luận nhỏ nhất (`0.0846 ms`). |
| `svm_model.py` | **SVM (RBF)** | `SVC(kernel='rbf', C=3.0, gamma='scale')` bọc trong `CalibratedClassifierCV(cv=3)` để xuất xác suất tin cậy đã hiệu chỉnh. |

---

## BƯỚC 5: ĐÁNH GIÁ KHOA HỌC (ZERO-LEAKAGE HOLDOUT + 5-FOLD GROUP CV + MCNEMAR)

| Mã | Mô hình Học máy | Holdout Acc (%) | 5-Fold Group CV (%) | Precision (%) | Recall (%) | F1 Macro (%) | Single Infer (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | K-Nearest Neighbors (KNN, k=5) | **95.67%** | `95.02% ± 0.78%` | 95.73% | 95.67% | 95.67% | `1.0042` |
| **DT** | Decision Tree (CART, max_depth=12) | **92.50%** | `92.40% ± 0.66%` | 92.60% | 92.50% | 92.51% | `0.0683` |
| **NB** | Gaussian Naive Bayes (GNB) | **86.00%** | `86.40% ± 1.35%` | 87.57% | 86.00% | 85.93% | `0.1673` |
| **LR** | Logistic Regression (Multinomial L2) | **97.42%** | `97.05% ± 0.44%` | 97.44% | 97.42% | 97.42% | `0.0846` |
| **SVM** | Support Vector Machine (RBF Kernel) | **97.92%** | `97.42% ± 0.63%` | 97.93% | 97.92% | 97.92% | `1.5457` |

- **So sánh thống kê (McNemar Exact Test):** `SVM` đạt độ chính xác Holdout **`97.92%`** và 5-Fold Group CV **`97.42% ± 0.63%`**, vượt trội có ý nghĩa thống kê so với `DT` và `NB` ($p < 0.001$), trong khi `LR` (`97.42%`, `0.0846 ms/frame`) đạt tỷ lệ Accuracy/Latency tối ưu cho thiết bị yếu.
- **Biểu đồ đính kèm trong `results/`:** `model_comparison_chart.png`, `all_confusion_matrices.png`, `hyperparameter_curves.png`, `ablation_study.png`, `feature_importance.png`, `pca_tsne_clusters.png`, `pareto_accuracy_latency.png`.

---

## BƯỚC 6: PHÂN TÍCH LỖI DỰ ĐOÁN SAI, TỐI ƯU HMI & ĐÁNH GIÁ HÀNH VI

### 6.1. Phân tích Trường hợp Dự đoán Sai Thực tế (`results/misclassified_gallery.png`)
- **SVM (`25` lỗi / `1200` mẫu test) & LR (`31` lỗi):** Nhờ 66 đặc trưng góc gập khớp và hệ trục lòng bàn tay, lỗi chủ yếu chỉ còn ở 6% mẫu chuyển tiếp biên giữa các tư thế đa ngón (`THREE_FINGER`, `FOUR_FINGER`, `OPEN_PALM`) hoặc giai đoạn chụm lửng.
- **Gaussian Naive Bayes (`168` lỗi / `1200` mẫu test):** Giả định độc lập có điều kiện $\prod_j P(x_j|y)$ bị vi phạm bởi 40 tọa độ khớp tương quan chặt và 10 góc khớp, khiến các cặp có cấu hình ngón gần nhau (`FIST_IDLE` vs `PINCH_INDEX`, `POINT` vs `PINCH_MIDDLE`) dễ nhầm khi tay xoay nghiêng.
- **Decision Tree (`90` lỗi):** Chia trực giao theo từng trục đơn lẻ nên đường biên bậc thang kém mượt ở các tư thế có biến thiên tỷ lệ bàn tay và xoay cổ tay liên tục (`92.50%`).

### 6.2. Tối ưu Trải nghiệm Tương tác HMI (`src/smoothing.py` & `src/controller.py`)
| Bộ lọc Con trỏ | Độ rung khi đứng yên (`Hover Jitter`) | Sai số Hover (`RMSE`) | Độ trễ khi lia nhanh (`Step Lag RMSE`) | Thời gian ổn định (`Settling`) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Noisy Input | `5.74 px` | `5.37 px` | `4.06 px` | `0.0 ms` |
| Paper EMA ($\alpha=8$) | `0.75 px` | `6.57 px` | `204.75 px` | `433.3 ms` |
| **One-Euro Filter (CHI 2012)** | **`0.82 px`** | **`1.84 px`** | **`16.66 px`** | **`0.0 ms`** |

Ngoài ra tầng điều khiển tích hợp: **Active ROI Box** (lề 14% vươn tới 4 góc màn hình), **Ngưỡng tỷ lệ theo `palm_ref`**, **ML Confidence Gate (`0.60`)**, **Pinch-Anchor Lock** chống lệch mục tiêu khi bấm, **Grace Period `150ms`** chống rơi Drag & Drop, **5-Model Live Arena**, **Hold Progress Ring** và bài kiểm thử **Fitts's Law (ISO 9241-9)** tích hợp ngay trên giao diện Demo.
