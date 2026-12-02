# DÀN Ý CHI TIẾT SLIDE THUYẾT TRÌNH (15 SLIDES - CHUẨN VNU-UET HMI)

## Slide 1: Trang Bìa
- Tên đề tài, thông tin VNU-UET & các điểm nhấn kết quả
- *Speaker Notes:* Giới thiệu đề tài và mục tiêu hệ thống.

## Slide 2: Bài toán & 6 điểm yếu gốc
- Phân tích 6 lỗi về xung đột lớp, công thái học, trôi chuột, lật gương, và leakage
- *Speaker Notes:* Giải thích động lực nâng cấp.

## Slide 3: Bộ 10 lớp tư thế trực giao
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
- *Speaker Notes:* Trình bày bảng ánh xạ 10 cử chỉ tự nhiên.

## Slide 4: Dữ liệu Zero-Leakage & Không gian PCA/t-SNE
- 6,000 mẫu, 50 nhóm khung xương, t-SNE tách cụm 10 lớp
- *Speaker Notes:* Nhấn mạnh tính trung thực không leakage.

## Slide 5: 66 Đặc trưng & Độ quan trọng
- Gram-Schmidt (u,v), 3 tầng đặc trưng, Permutation & Gini Importance
- *Speaker Notes:* Giải thích cơ chế bất biến xoay và gương.

## Slide 6: Ablation Study (40D -> 56D -> 66D)
- SVM: 96.17% (40D) -> 96.75% (56D) -> 97.42% (66D) [+1.25%]
- LR: 95.18% (40D) -> 96.95% (56D) -> 97.05% (66D) [+1.87%]
- KNN: 89.23% (40D) -> 93.93% (56D) -> 95.02% (66D) [+5.79%]
- DT: 83.05% (40D) -> 92.97% (56D) -> 92.40% (66D) [+9.35%]
- NB: 58.30% (40D) -> 82.90% (56D) -> 86.40% (66D) [+28.10%]
- *Speaker Notes:* Chứng minh giá trị của từng nhóm đặc trưng.

## Slide 7: 5 Module ML & Siêu tham số
- Giải thích cơ chế và đường cong CV của 5 mô hình
- *Speaker Notes:* Trình bày cách chọn siêu tham số có cơ sở.

## Slide 8: Kết quả Đối sánh 5 Mô hình
- KNN: Holdout 95.67% | CV 95.02%+-0.78% | F1 95.67% | 1.0042ms
- DT: Holdout 92.50% | CV 92.40%+-0.66% | F1 92.51% | 0.0683ms
- NB: Holdout 86.00% | CV 86.40%+-1.35% | F1 85.93% | 0.1673ms
- LR: Holdout 97.42% | CV 97.05%+-0.44% | F1 97.42% | 0.0846ms
- SVM: Holdout 97.92% | CV 97.42%+-0.63% | F1 97.92% | 1.5457ms
- *Speaker Notes:* Đọc bảng số liệu Holdout và Group CV.

## Slide 9: Ma trận Nhầm lẫn 5 Mô hình
- Hiển thị all_confusion_matrices.png
- *Speaker Notes:* Chỉ ra sự vượt trội của đường chéo chính.

## Slide 10: Pareto & McNemar Significance
- Biểu đồ Pareto và ma trận p-value McNemar
- *Speaker Notes:* Trình bày kiểm định thống kê chuẩn học thuật.

## Slide 11: Phân tích Lỗi Dự đoán Sai Thực tế
- Gallery khung xương sai và nguyên nhân hình học/thuật toán
- *Speaker Notes:* Giải thích sâu từng mô hình sai vì sao.

## Slide 12: One-Euro Filter & Nâng cấp HMI Controller
- So sánh định lượng Raw vs EMA vs One-Euro + Active ROI + Anchor Lock
- *Speaker Notes:* Giải thích tác động trực tiếp đến trải nghiệm người dùng.

## Slide 13: Kiến trúc Pipeline & Hiệu năng
- 5 stage pipeline từ camera đa luồng đến Live Arena
- *Speaker Notes:* Giải thích cách đạt FPS cao và ổn định.

## Slide 14: Minh họa Demo HUD & Fitts's Law
- Preview demo_hud_preview.png đã sửa lỗi & tính năng Sandbox
- *Speaker Notes:* Giới thiệu phần demo trực tiếp / video.

## Slide 15: Kết luận & Hướng phát triển
- Tổng kết kết quả, kiểm thử và hướng mở rộng
- *Speaker Notes:* Lời kết và mời câu hỏi.
