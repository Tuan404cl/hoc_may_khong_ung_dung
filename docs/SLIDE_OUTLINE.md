# DÀN Ý CHI TIẾT SLIDE THUYẾT TRÌNH (17 SLIDES - CHUẨN VNU-UET HMI)

## Slide 1: Trang Bìa
- Tên đề tài, thông tin VNU-UET & các điểm nhấn kết quả v2
- *Speaker Notes:* Giới thiệu đề tài và mục tiêu hệ thống.

## Slide 2: Bài toán & 6 điểm yếu gốc
- Phân tích 6 lỗi về xung đột lớp, công thái học, trôi chuột, Midas Touch, lật gương, và overfitting
- *Speaker Notes:* Giải thích động lực nâng cấp v2.

## Slide 3: Bộ 11 lớp tư thế trực giao
- [0] POINT: Di chuyển chuột mượt + tự đóng băng khi chuẩn bị chụm
- [1] PINCH_INDEX: Chạm=Left Click | Chụm 2 lần=Double Click | Giữ >=0.35s=Kéo thả
- [2] PINCH_MIDDLE: Click Chuột Phải (1 lần mỗi nhịp chụm)
- [3] TWO_FINGER_SCROLL: Cuộn Dọc & Cuộn Ngang chuẩn Precision Touchpad
- [4] ZOOM_L: Khép/Mở khoảng cách Cái-Trỏ để Zoom Out / Zoom In
- [5] THREE_FINGER: Lên: Task View | Xuống: Desktop | Trái/Phải: Alt+Tab | Giữ 0.85s: Search
- [6] FOUR_FINGER: Trái/Phải: Virtual Desktop | Lên/Xuống: Snap | Giữ 0.85s: Action Center
- [7] OPEN_PALM: Lên/Xuống: Tăng/Giảm Âm lượng | Vuốt Phải: Widgets (Win+W)
- [8] SHAKA_BRIGHTNESS: Đưa Lên/Xuống: Tăng/Giảm Độ sáng màn hình +-10%
- [9] FIST_IDLE: Nghỉ tay an toàn (Clutch Idle) - khóa mọi lệnh OS
- [10] NO_GESTURE_IDLE: Không cử chỉ - chống chạm nhầm Midas Touch, khóa mọi lệnh OS
- *Speaker Notes:* Trình bày bảng ánh xạ 11 lớp.

## Slide 4: Đối sánh Dự án Tương đồng (Related Work)
- So sánh 4 trường phái chia hành động và cơ chế Clutching
- *Speaker Notes:* Đặt dự án trong bối cảnh nghiên cứu và công nghiệp.

## Slide 5: Dữ liệu thật HaGRIDv2 v2 & Không gian PCA/t-SNE
- 16,500 mẫu, 8,979 user_id thật, t-SNE tách cụm 11 lớp
- *Speaker Notes:* Nhấn mạnh chống leakage & chống selection-bias.

## Slide 6: 66 Đặc trưng Liên tục & Độ quan trọng
- Gram-Schmidt (u,v), soft_finger_extensions, Permutation & Gini Importance
- *Speaker Notes:* Giải thích cơ chế bất biến và trơn biên.

## Slide 7: Ablation Study (40D -> 56D -> 66D)
- SVM: 98.33% (40D) -> 98.25% (56D) -> 98.17% (66D) [+-0.16%]
- LR: 97.35% (40D) -> 97.84% (56D) -> 97.75% (66D) [+0.40%]
- KNN: 97.62% (40D) -> 97.50% (56D) -> 97.36% (66D) [+-0.26%]
- DT: 94.65% (40D) -> 94.97% (56D) -> 94.97% (66D) [+0.32%]
- NB: 91.32% (40D) -> 93.45% (56D) -> 93.45% (66D) [+2.13%]
- *Speaker Notes:* Chứng minh giá trị của từng nhóm đặc trưng.

## Slide 8: 5 Module ML Regularized & Siêu tham số
- Giải thích cơ chế Regularization và đường cong CV của 5 mô hình
- *Speaker Notes:* Trình bày cách chọn siêu tham số chống overfit.

## Slide 9: Kết quả Đối sánh 5 Mô hình
- KNN: Holdout 96.97% | CV 97.36%+-0.41% | F1 96.95% | 1.0109ms
- DT: Holdout 94.36% | CV 94.97%+-0.57% | F1 94.37% | 0.0796ms
- NB: Holdout 93.94% | CV 93.45%+-0.61% | F1 93.84% | 0.1713ms
- LR: Holdout 97.58% | CV 97.75%+-0.17% | F1 97.56% | 0.0952ms
- SVM: Holdout 97.94% | CV 98.17%+-0.37% | F1 97.94% | 1.5749ms
- *Speaker Notes:* Đọc bảng số liệu Holdout và Group CV.

## Slide 10: Ma trận Nhầm lẫn 5 Mô hình (11 lớp)
- Hiển thị all_confusion_matrices.png
- *Speaker Notes:* Chỉ ra sự vượt trội của đường chéo chính.

## Slide 11: Pareto & McNemar Significance
- Biểu đồ Pareto và ma trận p-value McNemar
- *Speaker Notes:* Trình bày kiểm định thống kê chuẩn học thuật.

## Slide 12: Phân tích Lỗi Dự đoán Sai Thực tế
- Gallery khung xương sai và nguyên nhân hình học/thuật toán
- *Speaker Notes:* Giải thích sâu từng mô hình sai vì sao.

## Slide 13: One-Euro Filter & Bảo vệ Tương tác Controller v2.1
- Raw vs EMA vs One-Euro + Velocity Gate + Pinch Guard + Profile Full/Minimal
- *Speaker Notes:* Giải thích cơ chế bảo vệ chống Midas Touch đa tầng.

## Slide 14: Kiến trúc Pipeline & Hiệu năng
- 5 stage pipeline từ camera đa luồng đến Controller v2.1 & Live Arena
- *Speaker Notes:* Giải thích cách đạt FPS cao và an toàn.

## Slide 15: Minh họa Demo HUD & Fitts's Law
- Preview demo_hud_preview.png & tính năng Sandbox
- *Speaker Notes:* Giới thiệu phần demo trực tiếp / video.

## Slide 16: Kiểm chứng Thực tế & Khắc phục Overfitting (v1 -> v2.1)
- So sánh Before v1 vs After v2.1 (Full & Minimal) trên HaGRIDv2 & IPN Hand
- *Speaker Notes:* Chứng minh mô hình tổng quát hóa ngoài đời thực.

## Slide 17: Kết luận & Hướng phát triển
- Tổng kết kết quả, kiểm chứng thực tế và hướng mở rộng
- *Speaker Notes:* Lời kết và mời câu hỏi.
