# BỘ 15 CÂU HỎI PHẢN BIỆN & TRẢ LỜI MẪU (VNU-UET HMI)

1. **Vì sao không dùng Deep Learning (CNN/LSTM) mà dùng 5 thuật toán ML cổ điển?**  
   - Đúng yêu cầu học phần (`KNN`, `DT`, `NB`, `LR`, `SVM`), đồng thời dữ liệu đầu vào đã được MediaPipe trích xuất thành 21 điểm mốc xương gọn nhẹ. Trên 66 đặc trưng hình học, `SVM` đạt **97.92%** và `LR` đạt **97.42%** với độ trễ chỉ **`0.0846 ms/frame`** trên CPU.

2. **Skeleton Leakage là gì và nhóm đã xử lý triệt để ra sao?**  
   - Nếu sinh nhiều biến thể từ cùng một bàn tay gốc rồi chia `train_test_split` ngẫu nhiên, cùng một bàn tay sẽ lọt vào cả Train và Test gây ảo giác độ chính xác cao. Nhóm đã chia 4,787 bàn tay thật từ GitHub thành **50 nhóm `skeleton_group_id` tách biệt hoàn toàn trước khi tổng hợp** và dùng `StratifiedGroupKFold` cho cả Holdout và 5-Fold CV.

3. **Tại sao nâng cấp từ 54 lên 66 đặc trưng? Khác biệt lớn nhất là gì?**  
   - Thứ nhất, hệ trục trực giao Gram-Schmidt $(\mathbf{u}, \mathbf{v})$ thay cho `x > x_17` giúp bất biến không chỉ với lật gương/tay trái-phải mà cả **góc xoay cổ tay $\pm 35^\circ$**. Thứ hai, bổ sung **10 góc gập khớp ($\cos\theta$)** và tỷ lệ `pinch_index_vs_middle_ratio` giúp phân biệt sắc nét `POINT_POSE`, `PINCH_INDEX` và `PINCH_MIDDLE`. Kết quả Ablation Study xác nhận độ chính xác Group-CV tăng rõ rệt từ 40D $\to$ 56D $\to$ 66D ở cả 5 mô hình.

4. **Vì sao Naive Bayes chỉ đạt `86.00%` trong khi SVM đạt `97.92%`?**  
   - Gaussian Naive Bayes giả định 66 đặc trưng độc lập có điều kiện với nhau. Thực tế 40 tọa độ khớp và 10 góc khớp tương quan rất mạnh, khiến các cặp có cấu hình ngón giống nhau (`FIST_IDLE` vs `PINCH_INDEX`, `POINT` vs `PINCH_MIDDLE`) bị nhiễu khi tính tích xác suất. Ngược lại `SVM (RBF)` học ranh giới phi tuyến trên không gian tương quan đầy đủ.

5. **Tại sao Decision Tree đạt `92.50%`, thấp hơn LR (`97.42%`)?**  
   - Cây quyết định CART chia không gian bằng các lát cắt song song trục tọa độ (axis-aligned), tạo biên bậc thang nên nhạy cảm khi bàn tay xoay nghiêng liên tục và tỷ lệ xương biến thiên.

6. **Nếu chỉ chọn 1 mô hình để chạy thực tế trên laptop yếu, chọn SVM hay LR?**  
   - Chọn **SVM** khi ưu tiên độ chính xác tối đa (`97.42%` CV), và chọn **Logistic Regression** khi ưu tiên độ trễ cực thấp (`0.0846 ms/frame`, nhanh hơn SVM ~15 lần mà Accuracy vẫn đạt `97.42%`, $p$-value McNemar không chênh lệch đáng kể).

7. **Làm sao biết sự chênh lệch giữa 5 mô hình không phải do may mắn ngẫu nhiên?**  
   - Nhóm sử dụng đồng thời **5-Fold `StratifiedGroupKFold` CV (`mean ± std`)** và **kiểm định McNemar** trên cùng tập Test tách nhóm (`results/pareto_accuracy_latency.png`).

8. **One-Euro Filter tốt hơn EMA ($lpha=8$) của bài báo gốc ở điểm nào?**  
   - EMA cố định hệ số làm mượt nên mượt lúc đứng yên thì bị trễ lúc lia nhanh. One-Euro tự động hạ tần số cắt khi tốc độ thấp (hover jitter chỉ **`0.82 px`**) và nâng tần số cắt khi lia nhanh (step lag giảm từ **`204.8 px`** xuống **`16.7 px`**).

9. **Làm sao chống lỗi "bấm nhầm / trôi chuột" (Midas Touch & Pinch Drift)?**  
   - Kết hợp 4 lớp bảo vệ: (1) `FIST_IDLE_POSE` làm khóa nghỉ an toàn, (2) Temporal Stabilizer 3 frame + Confidence Gate `0.60`, (3) Pinch-Approach Freeze tự giảm cutoff khi ngón cái tiến sát ngón trỏ, và (4) **Pinch-Anchor Lock** giữ nguyên tọa độ bấm lúc chạm nhanh.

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
    - Toàn bộ tính chất bất biến (tịnh tiến, lật gương, xoay $\pm 25^\circ$), Group-CV 5 mô hình, máy trạng thái Controller, One-Euro, ROI, Confidence Gate và Demo HUD đều có Unit/Integration Tests tự động trong `tests/` chạy bằng `pytest`.
