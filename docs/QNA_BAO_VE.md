# BỘ 20 CÂU HỎI PHẢN BIỆN & TRẢ LỜI MẪU (VNU-UET HMI)

1. **Vì sao không dùng Deep Learning (CNN/LSTM) mà dùng 5 thuật toán ML cổ điển?**  
   - Đúng yêu cầu học phần (`KNN`, `DT`, `NB`, `LR`, `SVM`), đồng thời dữ liệu đầu vào đã được MediaPipe trích xuất thành 21 điểm mốc xương gọn nhẹ. Trên 66 đặc trưng hình học liên tục, `SVM` đạt **98.82%** và `LR` đạt **98.52%** với độ trễ chỉ **`0.0810 ms/frame`** trên CPU.

2. **Skeleton Leakage là gì và nhóm đã xử lý triệt để ra sao?**  
   - Nếu nhiều mẫu của cùng một người dùng xuất hiện ở cả Train và Test, mô hình sẽ "học thuộc" tỷ lệ bàn tay người đó và cho điểm cao giả tạo. Nhóm trích xuất chỉ từ split `train` của HaGRIDv2: **`16,500` mẫu từ `9,388` người dùng thật (`user_id`) khác nhau**, tách biệt 100% khỏi 55,500 ảnh HaGRIDv2 Test & 52 video IPN Hand, và đánh giá bằng `StratifiedGroupKFold`.

3. **Tại sao nâng cấp lên 66 đặc trưng liên tục hoàn toàn? Khác biệt lớn nhất là gì?**  
   - Thứ nhất, hệ trục trực giao Gram-Schmidt $(\mathbf{u}, \mathbf{v})$ thay cho `x > x_17` giúp bất biến với cả lật gương/tay trái-phải và **góc xoay cổ tay $\pm 35^\circ$**. Thứ hai, nhóm thay thế 5 cờ nhị phân `0/1` cứng nhắc bằng **5 chỉ số duỗi ngón liên tục `soft_finger_extensions` ($\tanh \in [-1, 1]$)** cùng **10 góc gập khớp ($\cos\theta$)** và tỷ lệ `pinch_index_vs_middle_ratio`, giúp mô hình không bị gãy ngưỡng trên các bàn tay gập lửng ngoài đời.

4. **Vì sao Naive Bayes yếu hơn SVM/LR ở tầng 40D tọa độ nhưng lại tăng vọt khi lên 66 đặc trưng?**  
   - Gaussian Naive Bayes giả định các đặc trưng độc lập có điều kiện với nhau. Trên 40 tọa độ khớp tương quan mạnh (Tier 1), giả định này bị vi phạm; khi bổ sung 5 chỉ số `soft_finger_extensions`, tỷ lệ khoảng cách và 10 góc gập khớp (Tier 3 = 66D), các lớp trở nên tách biệt rõ ràng giúp GNB đạt **`96.58%`**, vẫn thấp hơn `SVM` (**`98.82%`**) và `LR` (**`98.52%`**).

5. **Điểm hạn chế của Decision Tree (`96.61%`) so với Logistic Regression (`98.52%`) là gì?**  
   - Cây quyết định CART chia không gian bằng các lát cắt song song trục tọa độ (axis-aligned), tạo biên bậc thang nên kém mượt hơn trước biến thiên liên tục của tỷ lệ bàn tay và góc xoay cổ tay. Khi được cắt tỉa chống overfitting (`max_depth=10, min_samples_leaf=10`) và dùng 66 đặc trưng liên tục, độ chính xác nhóm khó trên HaGRIDv2 của DT đã tăng mạnh từ `7.96%` lên `51.98%`.

6. **Vì sao chọn Logistic Regression (`LR`) làm mô hình mặc định thay vì SVM dù SVM cao hơn ở Holdout CSV?**  
   - Chọn mô hình mặc định dựa trên **sự cân bằng tổng thể khi kiểm chứng thực tế (Zero-Shot Benchmark)** chứ không nhìn mỗi CSV nội bộ: `LR` đạt Holdout **`98.52%`** (`98.52% ± 0.22%` CV), HaGRIDv2 Raw cao nhất cùng `KNN` (**`91.05%`**), FPR trên `no_gesture` thấp (**`11.33%`**, chỉ sau `DT` `8.89%`), độ chính xác IPN Hand Semantic+Ctrl đạt **`68.31%`** (chỉ sau `DT` `68.46%` nhưng vượt `DT` `+1.91%` Holdout & `+1.09%` HaGRIDv2 Raw), và suy luận chỉ **`0.0810 ms/frame`** (~17.4× nhanh hơn `SVM`).

7. **Làm sao biết sự chênh lệch giữa 5 mô hình không phải do may mắn ngẫu nhiên?**  
   - Nhóm sử dụng đồng thời **5-Fold `StratifiedGroupKFold` CV (`mean ± std`)**, **kiểm định McNemar** trên tập Test tách nhóm (`results/pareto_accuracy_latency.png`), và kiểm chứng lại trên 55,500 ảnh Test HaGRIDv2 + 52 video IPN Hand.

8. **One-Euro Filter tốt hơn EMA ($\alpha=8$) của bài báo gốc ở điểm nào?**  
   - EMA cố định hệ số làm mượt nên mượt lúc đứng yên thì bị trễ lúc lia nhanh. One-Euro tự động hạ tần số cắt khi tốc độ thấp (hover jitter chỉ **`0.82 px`**) và nâng tần số cắt khi lia nhanh (step lag giảm từ **`204.8 px`** xuống **`16.7 px`**). Hiện hệ thống v2.4 còn áp dụng **21-Landmark One-Euro Smoothing (`LandmarkOneEuroSmoother`)** ngay ở tầng tracking và **Adaptive Hysteresis Deadzone (`5.0 px`)** ở tầng con trỏ.

9. **Làm sao chống lỗi "bấm nhầm / trôi chuột" (Midas Touch & Pinch Drift)?**  
   - Kết hợp 6 lớp bảo vệ: (1) Lớp `10: NO_GESTURE_IDLE` cho tay thả lỏng tự nhiên, (2) `FIST_IDLE_POSE` làm khóa nghỉ an toàn, (3) Temporal Stabilizer 3 frame + Confidence Gate phân tầng (`0.60` cốt lõi / `0.75` đa nhiệm), (4) **3D Depth Guard (`compute_3d_pinch_metrics`)** kiểm tra khoảng cách 3D và độ lệch trục Z để chặn chụm giả 2D, (5) Pinch-Approach Freeze tự giảm cutoff khi ngón cái tiến sát ngón trỏ, và (6) **Pinch-Anchor Lock** + **Adaptive Deadzone** giữ nguyên tọa độ bấm lúc chạm nhanh.

10. **Nếu tay đang kéo thả (Drag) mà mất nhận diện 1–2 khung hình thì sao?**  
    - Cơ chế **Hand-Loss Grace Period (`150 ms`)** giữ trạng thái kéo thả an toàn qua các chớp mất tracking ngắn và chỉ nhả chuột an toàn nếu tay rời camera hẳn.

11. **Nếu đứng gần hoặc xa camera, ngưỡng vuốt 3/4 ngón có bị thay đổi không?**  
    - Không. Tất cả ngưỡng chuyển động đều tự động co giãn theo tỷ lệ `palm_ref / 90.0` (kẹp trong `[0.5, 2.2]`).

12. **Active ROI Box giúp gì cho trải nghiệm người dùng?**  
    - Ánh xạ vùng trung tâm camera (lề 14%) ra 100% màn hình giúp người dùng dễ dàng chạm tới thanh Taskbar, nút Start hay nút Đóng (`X`) ở 4 góc mà tay không bị trượt khỏi góc nhìn webcam.

13. **Người dùng có bàn tay khác biệt có thể tự hiệu chuẩn nhanh không?**  
    - Có. Chạy `python -m src.collect_data --retrain`, bấm `SPACE` để chụp burst 25 khung hình mỗi cử chỉ và hệ thống tự tái huấn luyện cả 5 mô hình.

14. **Fitts's Law Sandbox trong ứng dụng dùng để đánh giá gì?**  
    - Thực thi chuẩn **ISO 9241-9** với 9 mục tiêu vòng tròn luân phiên để đo định lượng **Hit Rate (%)**, **Movement Time (ms)** và **Throughput (bits/s)** của thao tác Point & Pinch.

15. **Kiểm chứng phần mềm được đảm bảo như thế nào?**  
    - Toàn bộ tính chất bất biến (tịnh tiến, lật gương, xoay $\pm 25^\circ$, `soft_finger_extensions`), Group-CV 5 mô hình (11 lớp), máy trạng thái Controller (gồm `NO_GESTURE_IDLE`, `ProgressiveRateController`, `3D Depth Guard`, `Relative Trackpad`), 2D/21-Landmark One-Euro, ROI, Confidence Gate, GPU ONNX tracker, Zero-Driver Client (`run_demo.bat` / Unicode paths) và Real-World Benchmark đều có **86 Unit/Integration Tests tự động** trong `tests/` chạy bằng `pytest`.

16. **Sim-to-Real Gap trên 55,500 ảnh HaGRIDv2 và 52 video IPN Hand cho thấy điều gì?**  
    - Độ chính xác trên góc nhìn chuẩn giải phẫu đạt **`98.68%`**, nhưng giảm ở **`17.3%`** ảnh nghiêng nặng/bị che khuất hoặc khung hình mờ chuyển động webcam 30fps trên IPN Hand — chứng minh tầm quan trọng của Controller (`CONFIRM_FRAMES=3` + `MIN_ML_CONFIDENCE=0.60`), vốn giúp giảm **`61.56%`** hiện tượng rung nhãn (*flicker*).

17. **Overfitting ở phiên bản v1 xuất phát từ đâu và nhóm đã xử lý như thế nào ở v2?**  
    - Xuất phát từ 3 nguyên nhân: (1) lọc trước dữ liệu train bằng điều kiện `fingers_up` nhị phân (*Selection-Bias*) khiến mô hình không học các góc nghiêng/gập lửng; (2) Class 1 (`PINCH_INDEX`) ở v1 trộn mẫu tổng hợp rộng tạo "hố hút OOD"; (3) thiếu lớp nền `no_gesture`. Phiên bản mới bỏ lọc cứng, thay 5 bit nhị phân bằng `soft_finger_extensions` liên tục, dùng **100% dữ liệu người thật HaGRIDv2 `ok`** cho `PINCH_INDEX` (dáng OK) và lát cắt `user_id` tách biệt của `palm`/`stop` cho `PINCH_MIDDLE` (Middle-OK), áp dụng Regularization cho cả 5 mô hình và bổ sung Lớp 10 `NO_GESTURE_IDLE`.

18. **Tại sao phải thêm Lớp `10: NO_GESTURE_IDLE` khi đã có Confidence Gate `0.60` và `FIST_IDLE`?**  
    - Với hệ phân loại đóng 10 lớp, các bàn tay thả lỏng/đưa ngang trong IPN `D0X` hoặc HaGRID `no_gesture` vẫn dễ rơi sâu vào một lớp điều khiển với xác suất >0.60 (gây `no_gesture` Gated FPR tới 82–99% ở v1). Bổ sung Lớp `10: NO_GESTURE_IDLE` từ 53,043 bàn tay không cử chỉ thật tạo một "vùng hấp thụ an toàn", kéo FPR xuống chỉ còn **`11.33%`** trên HaGRID `no_gesture` và **`2.96%`** (`Full`) / **`2.61%`** (`Minimal`) trên IPN `D0X` (`LR`).

19. **Cách chia hành động của nhóm khác gì so với AirMouse, Proton, Ultraleap TouchFree và Apple visionOS?**  
    - So với *AI Virtual Mouse* hay *kinivi* (chỉ 3–4 lệnh cơ bản, thiếu lớp nghỉ), hệ thống v2.4 cung cấp đủ 10 cử chỉ điều khiển + lớp `NO_GESTURE_IDLE`. So với *Proton* (dùng 2 tay dễ gây mỏi *Gorilla Arm*), hệ thống thao tác bằng **1 tay** theo chuẩn *Point & Pinch* (giống *AirMouse* / *visionOS* khi nén Click/Double-Click/Drag vào cùng động tác chụm cái–trỏ) kết hợp phân tầng số ngón của *Windows Precision Touchpad*, điều khiển tịnh tiến neo điểm (`ProgressiveRateController`) cho Zoom/Âm lượng/Độ sáng và lớp nền `D0X` của *IPN Hand*, đồng thời hỗ trợ chế độ **Minimal Mouse** và **Relative Trackpad** khi cần thao tác gọn nhẹ.

20. **Wrist-Velocity Gate, Geometric/3D Depth Guard và Power Profiles/ONNX GPU hoạt động ra sao để vừa giảm `D0X` FPR vừa mượt trên nhiều cấu hình máy?**  
    - *Wrist-Velocity Gate* đo vận tốc chuẩn hóa của cổ tay (`||LM0_t - LM0_{t-1}|| / (palm_ref * dt)`): nếu vượt **`2.5 palm_ref/s`** (tay đang đưa lên/hạ xuống), hệ thống chỉ khóa việc **bắt đầu** bấm/giữ rời rạc (`PINCH_INDEX`, `PINCH_MIDDLE`, `Static Hold`), hoàn toàn không cản `POINT_POSE` hay `DRAG_MOVE` đã giữ trước đó. Kết hợp với *Geometric Pinch Guard đối xứng* (`d(4,8)/palm_ref <= 0.42`, `d(4,12)/palm_ref <= 0.45`, 3 ngón còn lại duỗi), *3D Depth Guard*, *Hysteresis nhả ID 2*, và *Post-Pinch Suppression 0.45s* chặn `OPEN_PALM`/`ZOOM_OUT` giả, tỷ lệ chạm nhầm trên `D0X` ở `LR` giảm xuống **`2.96%`** (`Full`) và **`2.61%`** (`12.25` OS triggers/phút ở `Minimal`). Ngoài ra hệ thống hỗ trợ **Dual Backend** (CPU MediaPipe / GPU ONNX DirectML-CUDA) và 3 **Power Profiles** (`eco`/`balanced`/`performance`) tự hạ FPS khi không có tay.
