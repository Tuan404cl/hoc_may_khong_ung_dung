# KỊCH BẢN THUYẾT TRÌNH HỌC THUẬT & KỸ THUẬT (23 SLIDES — NHÓM 7)

**Nhóm thực hiện:** **Nhóm 7**  
**Học phần:** **Học máy ứng dụng** — Trường Đại học Công nghệ – ĐHQGHN (VNU-UET)  
**Slide trình chiếu:** [Thuyet_trinh_HMI_Touchless.pptx](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/docs/Thuyet_trinh_HMI_Touchless.pptx)  
**Đề tài:** Nhận diện Cử chỉ Tay Thời gian thực cho Tương tác Máy tính Không chạm với MediaPipe & 5 Thuật toán Học máy (Phiên bản v2.4)

---

## 1. PHÂN BỔ THỜI GIAN & GỢI Ý CHIA VAI (NHÓM 7)

| Chặng | Slides | Chủ đề học thuật & kỹ thuật | Thời lượng | Chia vai gợi ý |
| :--- | :---: | :--- | :---: | :--- |
| **Mở đầu & Bài toán** | 1 – 4 | Trang bìa, Phát biểu bài toán ML, Đối sánh Related Work, 11 lớp trực giao | `2:40` | Thành viên A |
| **Kiến trúc & Dữ liệu** | 5 – 7 | Kiến trúc 5 tầng (CPU/GPU ONNX), Dữ liệu HaGRIDv2 chống Leakage, PCA/t-SNE | `2:05` | Thành viên A / B |
| **Đặc trưng 66D** | 8 – 11 | Hệ trục Gram-Schmidt $(\mathbf{u},\mathbf{v})$, 66D + $\tanh$, Ablation Study, Feature Importance | `2:40` | Thành viên B |
| **5 Mô hình ML & Đánh giá** | 12 – 17 | Nguyên lý toán học 5 ML, Hyperparameter Curves, Đối sánh & LR, Confusion Matrix, Pareto & McNemar, Z-Score Error Analysis | `4:10` | Thành viên C |
| **Tín hiệu, FSM & Thực tế** | 18 – 21 | One-Euro Filter + Deadzone, FSM 6 khiên & 3D Depth Guard, Sim-to-Real Zero-Shot (55.5K ảnh + 52 video), Chống Overfitting v1→v2.1 | `3:10` | Thành viên D |
| **Hệ thống, Demo & Kết luận** | 22 – 23 + Live | Floating HUD + Fitts's Law + Demo `run_demo.bat` + Tổng kết & Phản biện | `2:15` | Điều phối nhóm |
| **TỔNG THỜI LƯỢNG** | **23 Slides** | **~30–45 giây / slide (1 ý chính / 1 slide, cực kỳ dễ trình bày)** | **~17 phút** | *(Có thể rút gọn còn 12 phút bằng cách lướt nhanh Slide 7, 15)* |

---

## 2. LỜI THOẠI CHI TIẾT ĐỒNG BỘ 1-1 TỪNG SLIDE (SLIDE 1 → SLIDE 23)

### Slide 1 — Trang Bìa (`0:30`)
> "Kính chào Thầy/Cô và các bạn. Em đại diện **Nhóm 7** xin trình bày đồ án môn **Học máy ứng dụng**: **Nhận diện Cử chỉ Tay Thời gian thực cho Tương tác Máy tính Không chạm với MediaPipe và 5 Thuật toán Học máy**.
> Hệ thống giải quyết bài toán phân loại đa lớp 11 cử chỉ tay trực giao theo thời gian thực trên webcam phổ thông, sử dụng vector 66 đặc trưng bất biến hình học dựa trên hệ trục Gram-Schmidt, đạt độ chính xác **98.52%** với Logistic Regression ở độ trễ **0.081 ms/frame**, và đã được kiểm chứng Zero-Shot trên **55,500 ảnh HaGRIDv2** cùng **52 video IPN Hand**."

### Slide 2 — Đặt vấn đề, Phát biểu Bài toán & Ràng buộc Kỹ thuật (`0:45`)
> "Về mặt ứng dụng, tương tác không chạm rất cần thiết trong phòng mổ y tế vô trùng, thuyết trình giảng dạy và hỗ trợ người hạn chế vận động.
> Về mặt học thuật, Nhóm 7 phát biểu đây là bài toán phân loại đa lớp có giám sát: từ khung hình $I_t$, bộ trích xuất ước lượng 21 điểm mốc giải phẫu $P_t \in \mathbb{R}^{21 \times 3}$, ánh xạ qua hàm $\Phi(P_t) = \mathbf{x}_t \in \mathbb{R}^{66}$, học mô hình $f_\theta: \mathbb{R}^{66} \to \{0,\dots,10\}$ kèm xác suất hậu nghiệm $P(y \mid \mathbf{x}_t)$.
> Hệ thống phải đáp ứng 4 ràng buộc kỹ thuật: xử lý thời gian thực dưới 33 ms/frame, bất biến biến đổi hình học 4 chiều, tổng quát hóa sang người dùng mới (Zero Skeleton Leakage) và kiểm soát chặt kích hoạt giả."

### Slide 3 — Đối sánh với các Hệ thống & Nghiên cứu Hiện hành (`0:45`)
> "Khi đối sánh với các hệ thống hiện hành: các công cụ dùng luật hình học như *AI Virtual Mouse* hay mạng MLP nhỏ như *kinivi* có tập lệnh hẹp và thiếu cơ chế chống chạm nhầm; *Proton* bắt sử dụng 2 tay gây mỏi vai *Gorilla Arm*; *Ultraleap TouchFree* hay *Apple visionOS* đạt độ mượt cao nhưng đòi hỏi cảm biến IR 3D hoặc kính XR đắt tiền; còn *IPN Hand* có lớp nền `D0X` rất giá trị nhưng dùng mạng video nặng GPU.
> Giải pháp của **Nhóm 7** kế thừa chuẩn *Point & Pinch* 1 tay kết hợp *Windows Precision Touchpad*, bổ sung lớp nền tường minh `NO_GESTURE_IDLE` và chạy thời gian thực ngay trên webcam laptop phổ thông."

### Slide 4 — Thiết kế Không gian Nhãn: 11 Lớp Cử chỉ Trực giao (`0:40`)
> "Nhóm thiết kế không gian nhãn gồm 11 lớp trực giao tách biệt hoàn toàn về hình thái giải phẫu:
> - **Nhóm 0–3 (Chuột cốt lõi):** `POINT_POSE` di chuyển chuột; `PINCH_INDEX_POSE` (dáng OK) nén Click Trái, Double Click và Kéo thả theo thời gian giữ; `PINCH_MIDDLE_POSE` Click Phải; `TWO_FINGER_SCROLL` cuộn Dọc/Ngang.
> - **Nhóm 4–8 (Đa nhiệm & Hệ thống):** `ZOOM_L`, `THREE_FINGER`, `FOUR_FINGER`, `OPEN_PALM` (âm lượng & Widgets) và `SHAKA_BRIGHTNESS` (độ sáng $\pm 2\%$).
> - **Nhóm 9–10 (An toàn):** `FIST_IDLE_POSE` khóa nghỉ chủ động và `NO_GESTURE_IDLE` hấp thụ tay thả lỏng."

### Slide 5 — Kiến trúc 5 Tầng & Theo dõi Khớp xương Song song CPU / GPU (`0:45`)
> "Đường ống xử lý gồm 5 tầng tuần tự: từ luồng camera bất đồng bộ `ThreadedCameraCapture` (`CAP_DSHOW`, `MJPG`, `BUFFERSIZE=1`), đi qua tầng tracking 21 khớp hỗ trợ cả **CPU MediaPipe (`VIDEO` mode tăng tốc 2.5–3.5×)** và **GPU ONNX Runtime (DirectML/CUDA)**.
> Trên backend GPU ONNX, Stage 1 BlazePalm 192×192 (2,016 anchor boxes) chỉ chạy khi khởi tạo dấu vết tay; từ khung sau hệ thống khóa ROI xoay `1.65×` đưa thẳng vào Stage 2 HandPose 224×224 qua `warpAffine` để tiết kiệm tính toán, kèm 3 Power Profiles tự hạ FPS khi không có tay."

### Slide 6 — Xây dựng Tập dữ liệu Thực tế & Giao thức Chống Rò rỉ (`0:45`)
> "Nhóm xây dựng tập dữ liệu gồm **16,500 mẫu** cân bằng tuyệt đối (1,500 mẫu/lớp) từ **9,388 người dùng thật (`user_id`)** thuộc **split `train` của HaGRIDv2**, tách biệt 100% khỏi 55,500 ảnh Test và 52 video IPN Hand.
> Để bảo đảm tính nghiêm ngặt khoa học: (1) nhóm chia tập bằng **`StratifiedGroupKFold` 5-Fold theo `user_id`** và chỉ fit `StandardScaler` trong từng fold Train để triệt tiêu *Skeleton Leakage*; (2) loại bỏ hoàn toàn *Selection-Bias* (giữ nguyên các góc nghiêng tự nhiên + 30% nhiễu 1.6 px + 50% lật gương); (3) bổ sung Lớp 10 từ **53,043 bàn tay `no_gesture` thật**."

### Slide 7 — Phân tách Không gian Ẩn (PCA & t-SNE) (`0:35`)
> "Quan sát phép chiếu không gian 66D: trên **PCA 2D**, hai thành phần đầu chỉ giải thích **36.96%** phương sai (`PC1: 20.9%`, `PC2: 16.0%`), cho thấy bài toán mang cấu trúc phi tuyến nhiều chiều.
> Khi dùng **t-SNE** bảo toàn lân cận phi tuyến, cả 11 lớp tách thành 11 cụm độc lập rất rõ ràng — kể cả Lớp 10 `NO_GESTURE_IDLE` — chứng minh hệ đặc trưng 66D đã mã hóa chính xác hình thái từng cử chỉ."

### Slide 8 — Chuẩn hóa Hình học: Hệ trục Trực giao Gram-Schmidt $(\mathbf{u}, \mathbf{v})$ (`0:45`)
> "Thay vì dùng tọa độ pixel thô nhạy với vị trí và góc quay, Nhóm 7 xây dựng hệ cơ sở trực chuẩn $(\mathbf{u}, \mathbf{v})$ gắn lên cổ tay `LM0`: trục $\mathbf{v}$ chuẩn hóa từ `LM0` lên `LM9` (lấy $L_{\text{palm}}$ làm thước chuẩn), còn trục $\mathbf{u}$ nhận được bằng **trực giao hóa Gram-Schmidt** của vector `LM17 → LM5` đối với $\mathbf{v}$.
> Nhờ hệ trục xoay và đảo dấu đồng bộ cùng bàn tay, toàn bộ biểu diễn đạt **4 tính chất bất biến**: tịnh tiến, tỷ lệ, xoay trong mặt phẳng $\pm 35^\circ$ và lật gương tay trái–phải."

### Slide 9 — Cấu trúc Vector 66 Đặc trưng Liên tục & Biến đổi Mềm $\tanh$ (`0:45`)
> "Vector $\mathbf{x} \in \mathbb{R}^{66}$ gồm 3 tầng:
> - **Tầng 1 `[0..39]`:** 40 tọa độ chiếu `(lm{i}_u, lm{i}_v)` chuẩn hóa theo bán kính $S$.
> - **Tầng 2a `[40..44]`:** 5 chỉ số `soft_finger_extensions` dùng hàm trơn $\tanh \in [-1, 1]$ thay cho biến nhị phân `0/1`, loại bỏ hiện tượng nhảy bậc tại ranh giới gập lửng.
> - **Tầng 3 `[45..54]`:** 10 cosin góc gập khớp tại các khớp MCP/PIP/IP/DIP.
> - **Tầng 2b `[55..65]`:** 11 khoảng cách và tỷ lệ chuẩn $L_{\text{palm}}$, nổi bật là `pinch_index_vs_middle_ratio`. Ngoài ra còn có `compute_3d_pinch_metrics` phục vụ kiểm tra chiều sâu 3D."

### Slide 10 — Nghiên cứu Cắt lớp Đặc trưng (Feature Ablation Study) (`0:40`)
> "Thí nghiệm cắt lớp `40D → 56D → 66D` trên 5-Fold Group CV cho thấy giá trị thực nghiệm rõ rệt: **Gaussian Naive Bayes tăng vọt `+1.30%`** (từ `95.26%` lên `96.56%`) nhờ tầng hình học giúp giảm phụ thuộc vào tương quan tọa độ; Logistic Regression tăng từ `98.32%` lên `98.52%`, đồng thời phương sai CV của Decision Tree (`0.34% → 0.15%`) và SVM (`0.18% → 0.13%`) giảm mạnh khi bổ sung 10 góc khớp."

### Slide 11 — Phân tích Độ quan trọng Đặc trưng (`0:35`)
> "Đối chiếu theo hai góc độ: trên Logistic Regression dùng *Permutation Importance*, top đặc trưng đóng góp đều quanh `2.2%–5.7%` (dẫn đầu là `middle_tip_palm_ratio 5.74%`), cho thấy mô hình phân bổ trọng số toàn cục rất bền trước nhiễu cục bộ. Trên Decision Tree dùng *Gini Impurity Reduction*, hai đặc trưng tự thiết kế là `pinch_index_vs_middle_ratio` (`19.91%`) và `thumb_ext` (`19.66%`) chiếm gần 40% quyền chia nhánh."

### Slide 12 — Nguyên lý Toán học 5 Thuật toán Học máy & Tối ưu Kỹ thuật (`0:50`)
> "Nhóm cài đặt và điều chuẩn độc lập cả 5 thuật toán:
> - **KNN (`k=7`, Euclid):** Tối ưu runtime bằng float32 GEMV shortlist (`64` ứng viên) + rerank float64 chính xác 100%.
> - **Decision Tree CART:** Cắt tỉa Gini (`max_depth=10, min_samples_leaf=10`).
> - **Gaussian NB:** Làm mượt phương sai `var_smoothing=0.12`.
> - **Logistic Regression (Mặc định):** Multinomial Softmax + điều chuẩn L2 (`C=0.5`), độ phức tạp suy luận $O(D\cdot K)$ chỉ `0.0810 ms/frame`.
> - **SVM RBF:** `C=1.0`, `gamma='scale'` bọc trong `CalibratedClassifierCV(cv=3)` để xuất xác suất chuẩn Platt scaling. Tất cả đều hỗ trợ *Self-Healing Offline Refit*."

### Slide 13 — Tối ưu Siêu tham số & Đường cong Validation (`0:40`)
> "Các siêu tham số được chọn theo điểm gập và cực trị trên đường cong 5-Fold Group CV: Logistic Regression đạt **đỉnh toàn cục tại `C = 0.5` (`98.52%`)**; Decision Tree chọn điểm gập `max_depth = 10` (`96.65% ± 0.15%`); SVM chọn `C = 1.0` (`98.66%`) thay vì `C = 10.0` để giữ hành lang biên rộng, tránh bám ngoại lai."

### Slide 14 — Đối sánh Hiệu năng 5 Mô hình (`0:45`)
> "Trên tập Holdout 3,300 mẫu tách người dùng, SVM đạt `98.82%`, **LR đạt `98.52%`**, KNN `98.18%`, DT `96.61%` và NB `96.58%`. Nhóm 7 chọn **Logistic Regression** làm mặc định vì 3 lý do định lượng: (1) đạt `98.52%` ổn định; (2) suy luận `0.0810 ms/frame` — **nhanh gấp 17.4× SVM** (`1.4105 ms`); (3) dẫn đầu khả năng tổng quát hóa trên video thực tế IPN Hand (`68.31%` vs SVM `55.44%`)."

### Slide 15 — Ma trận Nhầm lẫn 11 Lớp (`0:35`)
> "Ma trận nhầm lẫn 11×11 trên 3,300 mẫu Holdout cho thấy đường chéo chính rất đậm ở LR, SVM và KNN (`295–299/300` mẫu đúng mỗi lớp). Hoàn toàn không còn xung đột giữa `POINT` với `TWO_FINGER_SCROLL` hay `PINCH_INDEX` với `PINCH_MIDDLE`; số ít ca nhầm lẫn tập trung tại ranh giới tự nhiên `NO_GESTURE_IDLE ↔ OPEN_PALM_POSE`."

### Slide 16 — Đường biên Pareto & Kiểm định Thống kê McNemar (`0:40`)
> "Trên đường biên Pareto Độ chính xác – Độ trễ, **LR** nằm tại điểm tối ưu trên-trái. Quan trọng hơn, kiểm định phi tham số **McNemar ($\alpha = 0.05$)** cho kết quả **`p = 0.0872 > 0.05`** giữa LR và SVM — khẳng định chênh lệch `0.30%` không có ý nghĩa thống kê; trong khi `{KNN, LR, SVM}` đều vượt trội rõ rệt ($p < 0.0001$) so với DT và NB."

### Slide 17 — Phân tích Lỗi Dự đoán Sai & Độ lệch Đặc trưng (`0:45`)
> "Truy vết z-score trên các ca đoán sai: SVM (`39` lỗi) và LR (`49` lỗi) tập trung ở cặp `NO_GESTURE → OPEN_PALM`, nhưng LR chỉ có độ tự tin TB `73.0%` (thấp hơn Gate `0.75` nên được Controller lọc bỏ, còn SVM tự tin tới `98.1%`). Decision Tree (`112` lỗi) bị giới hạn bởi biên bậc thang; Gaussian NB (`113` lỗi) có 43 ca `NO_GESTURE → OPEN_PALM` với độ tự tin `98.6%` do vi phạm giả định độc lập trên 40 tọa độ tương quan."

### Slide 18 — Lọc Tín hiệu Thích nghi: One-Euro Filter & Deadzone (`0:40`)
> "Để xử lý nhiễu camera (`5.74 px` Jitter), bộ lọc thông thấp thích nghi **One-Euro (CHI 2012)** tự biến thiên tần số cắt theo vận tốc: giữ yên đạt Hover Jitter **`0.63 px`**, khi lia nhanh giảm Step Lag RMSE xuống chỉ **`17.15 px`** (giảm **11.9×** so với Fixed-Alpha EMA `204.75 px`, Settling Time `0.0 ms`). Kết hợp lọc 21 khớp `LandmarkOneEuroSmoother`, `Hysteresis Deadzone 5.0 px` và chế độ `Relative Trackpad` gia tốc CD-Gain."

### Slide 19 — Máy Trạng thái Hữu hạn (FSM) & 6 Tầng Bảo vệ (`0:50`)
> "Controller v2.4 là một máy trạng thái hữu hạn với 6 tầng khiên nối tiếp: (1) Lớp 10 + `FIST_IDLE`; (2) Xác nhận 3 frame + Confidence Gate phân tầng (`0.60`/`0.75`); (3) **Wrist-Velocity Gate** (`> 2.5 palm_ref/s`) khóa khởi tạo bấm mới khi vung tay; (4) **Geometric & 3D Depth Guard** dùng `world_landmarks` kiểm tra $d_{\text{3D}} \le 0.55$ và $|\Delta z|/L_{\text{palm}} \le 0.42$ chặn chụm giả 2D; (5) Pinch Freeze + Grace `150ms` + Post-Pinch Suppress `0.45s` + Anti-Recoil `0.90s`; (6) `ProgressiveRateController` ($R \propto u^{1.6}$) + Active ROI `14%`."

### Slide 20 — Kiểm chứng Zero-Shot Thực tế & Giải mã Sim-to-Real Gap (`0:55`)
> "Giữ nguyên trọng số và kiểm thử Zero-Shot trên **55,500 ảnh HaGRIDv2 Test** cùng **52 video IPN Hand (`212,478` frames)**:
> Trên **82.7% ảnh góc nhìn chuẩn**, LR đạt **`98.68%`** ngang Holdout! Phần suy giảm xuống `91.05%` nằm ở 17.3% ảnh che khuất/nghiêng nặng — nơi độ lệch tọa độ MediaPipe so với Ground Truth vọt lên **`8.4759`** so với **`0.0433`** ở ca đoán đúng (gấp ~196×), chứng minh nút cổ chai nằm ở tầng tracking 2D chứ không phải mô hình ML."

### Slide 21 — Hiệu quả Chống Overfitting & Kiểm soát Midas Touch (`0:45`)
> "So sánh nội bộ từ v1 lên v2/v2.1 chứng minh hiệu quả của việc xóa Selection-Bias, dùng $\tanh$ và Lớp 10: Decision Tree ở nhóm góc khó nhảy từ **`7.96%` lên `51.98%`** (+6.5×); tỷ lệ bấm nhầm `no_gesture` của LR giảm **7.3×** (`82.89% → 11.33%`); trên 52 video IPN Hand, FPR đoạn nghỉ `D0X` giảm xuống **`2.96%` (Full)** và **`2.61%` (Minimal)**, đồng thời giảm **`61.56%`** hiện tượng rung nhãn (*Flicker*)."

### Slide 22 — Ứng dụng Thời gian thực, 5-Model Live Arena & Fitts's Law (`0:35` + Demo)
> "Sản phẩm hoàn thiện chạy trực tiếp qua `run_demo.bat` với giao diện Pinned Floating HUD: tích hợp **5-Model Live Arena**, chuyển nóng *Dry-Run/Live OS*, *Full/Minimal*, *Absolute/Relative*, **Fitts's Law Sandbox (ISO 9241-9)** đo *Throughput (bits/s)*, cùng **86 kiểm thử tự động `pytest`**. Ngay sau đây **Nhóm 7** xin trình diễn Demo trực tiếp."

### Slide 23 — Kết luận, Đóng góp Khoa học & Hướng Phát triển (`0:30`)
> "Tổng kết lại, **Nhóm 7** đã hoàn thành toàn diện đề tài môn **Học máy ứng dụng** từ quy trình dữ liệu sạch chuẩn mực, đặc trưng bất biến Gram-Schmidt 66D, đối sánh thống kê McNemar 5 thuật toán ML, kỹ thuật lọc One-Euro/FSM đến kiểm chứng Zero-Shot quy mô lớn. Hướng mở rộng tiếp theo là mô hình chuỗi thời gian hai tay và hợp nhất cảm biến chiều sâu phần cứng. Nhóm 7 xin chân thành cảm ơn và kính mời Hội đồng đặt câu hỏi."

---

## 3. KỊCH BẢN DEMO TRỰC TIẾP (`1:30` – `2:00`) & PLAN B

1. Chạy `.\run_demo.bat` (mặc định mở ở **`Dry-Run`** an toàn).
2. **Màn 1 (`Dry-Run` — 25s):** Giơ lần lượt `POINT` → `PINCH_INDEX (OK)` → `OPEN_PALM` → `FIST_IDLE`, chỉ vào thanh **5-Model Live Arena** ở đáy HUD cho Hội đồng thấy 5 mô hình dự đoán song song theo thời gian thực.
3. **Màn 2 (`Live OS` — 45s):** Bật **`Live OS`**, di chuột bằng `POINT`, bấm chọn bằng dáng OK `PINCH_INDEX`, rồi nắm đấm `FIST_IDLE` chứng minh ngắt ly hợp an toàn; mở tab **Fitts's Law Sandbox** (ISO 9241-9) click 2–3 mục tiêu để hiển thị *Hit Rate* và *Throughput (bits/s)*.
4. Tắt `Live OS` về `Dry-Run` trước khi chốt Slide 23.
5. **Plan B (Dự phòng):** Nếu điều kiện ánh sáng hoặc webcam trục trặc, mở ngay [demo_showcase.mp4](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/results/demo_showcase.mp4) hoặc [overlay_sample_1.mp4](file:///e:/Hoc%20tap/Hoc_tap/Hoc_ki_7/HMI/Touch_less_screen_cuoi_ki/results/real_world_benchmark/overlay_sample_1.mp4).

---

## 4. TOP 10 CÂU HỎI PHẢN BIỆN HỌC THUẬT (TRẢ LỜI TRONG 20 GIÂY)

1. **SVM đạt 98.82% cao nhất trên Holdout, tại sao chọn Logistic Regression (98.52%)?**  
   McNemar $p = 0.0872 > 0.05$ (chênh `0.30%` không có ý nghĩa thống kê); `LR` nhanh gấp **17.4×** (`0.081 ms` vs `1.411 ms`) và trên 52 video IPN Hand thực tế đạt **`68.31%`** vượt trội SVM (`55.44%`).
2. **Vì sao dùng 5 thuật toán ML cổ điển thay vì Deep Learning (CNN/LSTM)?**  
   Đúng phạm vi môn **Học máy ứng dụng**, đồng thời MediaPipe đã trích xuất gọn 21 khớp giải phẫu nên trên 66 đặc trưng hình học liên tục, LR/SVM đạt `98.5–98.8%` với độ trễ `< 0.1 ms` ngay trên CPU laptop.
3. **Skeleton Leakage là gì và xử lý thế nào?**  
   Rò rỉ khung xương cùng cá nhân giữa Train và Test. Nhóm dùng `16,500` mẫu từ `9,388` `user_id` trong HaGRIDv2 train split, chia `StratifiedGroupKFold(5)` theo `user_id` và fit `StandardScaler` riêng từng fold.
4. **Chứng minh hệ trục Gram-Schmidt $(\mathbf{u}, \mathbf{v})$ bất biến ra sao?**  
   Trừ gốc `LM0` (bất biến tịnh tiến), chia bán kính $S$ / $L_{\text{palm}}$ (bất biến tỷ lệ), tích vô hướng theo cơ sở xoay cùng bàn tay (bất biến xoay $\pm 35^\circ$), trực giao hóa từ `LM17 → LM5` tự đảo dấu khi lật tay trái/phải.
5. **Tại sao thay bit `0/1` bằng `soft_finger_extensions` ($\tanh$)?**  
   Bit `0/1` nhảy bậc gián đoạn tại ngưỡng gây gãy biên trên tay gập lửng; hàm $\tanh \in [-1, 1]$ biến thiên trơn liên tục giúp cây quyết định và mô hình tuyến tính ổn định hơn ngoài thực tế.
6. **Vì sao Naive Bayes tăng `+1.30%` khi lên 66D trong khi 40D yếu hơn?**  
   40 tọa độ tương quan chặt vi phạm giả định độc lập của GNB; khi bổ sung 5 `soft_ext` và 11 khoảng cách/tỷ lệ trực quan, các lớp tách nhau rõ hơn theo từng chiều riêng lẻ.
7. **Vì sao HaGRIDv2 thô đạt 91.05% chứ không phải 98.5%?**  
   Trên `82.7%` ảnh góc nhìn chuẩn, LR đạt **`98.68%`**. Phần sụt nằm ở `17.3%` ảnh che khuất/nghiêng nặng — nơi sai số MediaPipe lên tới `8.4759` vs `0.0433 L_palm` (nút cổ chai tại tracking 2D).
8. **Chống chạm nhầm khi đưa ngón cái che ngang ngón trỏ trên ảnh 2D thế nào?**  
   Dùng **3D Depth Guard** (`compute_3d_pinch_metrics` trên `world_landmarks`) kiểm tra cả khoảng cách 3D ($\le 0.55$) và độ lệch trục sâu Z ($|\Delta z|/L_{\text{palm}} \le 0.42$), kết hợp Wrist-Velocity Gate (`> 2.5 palm_ref/s`).
9. **Vì sao đã có Confidence Gate và `FIST_IDLE` vẫn cần Lớp 10 `NO_GESTURE_IDLE`?**  
   Bộ phân loại đóng 10 lớp ép tay thả lỏng vào một lớp điều khiển với xác suất $> 0.60$ (`82.89%` FPR ở v1). Lớp 10 từ 53,043 tay nền tạo vùng hấp thụ an toàn, kéo FPR xuống `11.33%` (HaGRID) và `2.96%` / `2.61%` (IPN `D0X`).
10. **One-Euro Filter giải quyết bài toán tín hiệu nào so với Fixed-Alpha EMA?**  
    Fixed EMA làm mượt đứng yên thì bị trễ động nặng (`204.75 px`). One-Euro tăng tần số cắt theo vận tốc nên giữ Hover Jitter **`0.63 px`** mà giảm Step Lag xuống **`17.15 px`** (gần 12×) với Settling Time `0.0 ms`.
