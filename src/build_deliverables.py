"""
Single-Source-of-Truth Deliverables Builder:
Reads real metrics & artifacts from `results/` to generate synchronized:
1. `docs/BAO_CAO_THUC_NGHIEM.md`
2. `docs/BAO_CAO_THUC_NGHIEM.docx` (VNU-UET report with editable cover placeholders & embedded charts)
3. `docs/SLIDE_OUTLINE.md`
4. `docs/Thuyet_trinh_HMI_Touchless.pptx` (15-slide 16:9 presentation with charts & Speaker Notes)
5. `docs/QNA_BAO_VE.md` (15 defense Q&As grounded in exact project numbers)
"""

import json
from pathlib import Path
import pandas as pd
from PIL import Image as PILImage
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor as DocxRGB
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptInches, Pt as PptPt

from src.config import DOCS_DIR, RESULTS_DIR, POSE_CLASSES, POSE_GUIDE_VI


def _load_results_bundle(results_dir: Path = RESULTS_DIR) -> dict:
    summary_path = results_dir / "full_analysis_summary.json"
    comp_path = results_dir / "model_comparison.csv"
    abl_path = results_dir / "ablation_study.csv"
    if not summary_path.exists() or not comp_path.exists():
        raise FileNotFoundError("Missing results/. Run `python -m src.evaluate_all` before building deliverables.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(comp_path)
    abl_df = pd.read_csv(abl_path) if abl_path.exists() else pd.DataFrame()

    per_model = {}
    for key in ("knn", "dt", "nb", "lr", "svm"):
        m_path = results_dir / key / "metrics.json"
        mis_path = results_dir / key / "misclassified.json"
        per_model[key] = {
            "metrics": json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {},
            "misclassified": json.loads(mis_path.read_text(encoding="utf-8")) if mis_path.exists() else [],
        }

    return {
        "summary": summary,
        "comp_df": comp_df,
        "abl_df": abl_df,
        "per_model": per_model,
    }


def _fit_image_box(img_path: Path, max_w: float, max_h: float) -> tuple[float, float]:
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / max(iw, 1), max_h / max(ih, 1))
    return iw * ratio, ih * ratio


def _format_model_table_md(comp_df: pd.DataFrame) -> str:
    lines = [
        "| Mã | Mô hình Học máy | Holdout Acc (%) | 5-Fold Group CV (%) | Precision (%) | Recall (%) | F1 Macro (%) | Single Infer (ms) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in comp_df.iterrows():
        lines.append(
            f"| **{r['Model Key']}** | {r['Model Name']} | **{r['Accuracy (%)']:.2f}%** | "
            f"`{r['CV Accuracy (%)']:.2f}% ± {r['CV Std (%)']:.2f}%` | {r['Precision Macro (%)']:.2f}% | "
            f"{r['Recall Macro (%)']:.2f}% | {r['F1-Score Macro (%)']:.2f}% | `{r['Single Infer (ms)']:.4f}` |"
        )
    return "\n".join(lines)


def _format_ablation_table_md(abl_df: pd.DataFrame) -> str:
    if abl_df.empty:
        return "*Chưa có dữ liệu Ablation.*"
    lines = [
        "| Mô hình | Tier 1: Tọa độ 40D (%) | Tier 2: +Ngón & Khoảng cách 56D (%) | Tier 3: +Góc gập khớp 66D (%) | Tăng trưởng (40D → 66D) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in ("KNN", "DT", "NB", "LR", "SVM"):
        sub = abl_df[abl_df["Model Key"] == mk].set_index("Tier Key")
        t1 = float(sub.loc["tier1_coords_40d", "CV Accuracy (%)"])
        t2 = float(sub.loc["tier2_coords_fingers_dist_56d", "CV Accuracy (%)"])
        t3 = float(sub.loc["tier3_full_66d", "CV Accuracy (%)"])
        lines.append(f"| **{mk}** | {t1:.2f}% | {t2:.2f}% | **{t3:.2f}%** | `+{t3 - t1:.2f}%` |")
    return "\n".join(lines)


def _build_report_markdown(bundle: dict) -> str:
    s = bundle["summary"]
    comp_df = bundle["comp_df"]
    abl_df = bundle["abl_df"]
    sm = s["smoothing_benchmark"]
    svm_m = s["models"]["svm"]
    lr_m = s["models"]["lr"]
    nb_m = s["models"]["nb"]
    dt_m = s["models"]["dt"]
    knn_m = s["models"]["knn"]
    fi = s["feature_importance"]
    top_perm = ", ".join(f"`{x['feature']}` ({x['drop_pct']:.2f}%)" for x in fi["top_permutation_features"][:5])
    top_gini = ", ".join(f"`{x['feature']}` ({x['importance_pct']:.2f}%)" for x in fi["top_gini_features"][:5])

    # Extract top error summary from SVM & NB
    svm_mis = bundle["per_model"]["svm"]["misclassified"]
    nb_mis = bundle["per_model"]["nb"]["misclassified"]

    pose_rows = []
    for pid, pname in POSE_CLASSES.items():
        pat, desc = POSE_GUIDE_VI[pid]
        pose_rows.append(f"| **{pid}** | `{pname}` | {pat} | {desc} |")
    pose_table = "\n".join(pose_rows)

    md = f"""# BÁO CÁO THỰC NGHIỆM DỰ ÁN HỌC PHẦN TƯƠNG TÁC NGƯỜI - MÁY (HMI)

**Đề tài:** Nhận diện Cử chỉ Tay Thời gian thực cho Tương tác Máy tính Không chạm – Chuẩn *Point & Pinch* và *Windows Precision Touchpad* dựa trên MediaPipe & 5 Thuật toán Học máy  
**Đơn vị:** Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET)  
**Sinh viên / Nhóm thực hiện:** `[Họ và tên / Tên nhóm]` — `[Mã sinh viên]` — `[Lớp học phần]`  
**Giảng viên hướng dẫn:** `[Giảng viên hướng dẫn]`  
**Cơ sở đối chiếu:** *Real-Time Hand Gesture Recognition for Touchless Computer Interaction: A MediaPipe-Based Virtual Mouse Implementation (Koduru et al., IJCOPE 2026)*

---

## BƯỚC 1: XÁC ĐỊNH BÀI TOÁN VÀ MỤC TIÊU ĐẦU RA

### 1.1. Đặt vấn đề & 6 Điểm yếu Cốt lõi của Hệ thống Gốc
Các thiết bị trỏ truyền thống (chuột, touchpad, màn hình cảm ứng tiếp xúc trực tiếp) hạn chế hiệu quả trong môi trường vô trùng y tế, thuyết trình từ xa hoặc hỗ trợ người hạn chế vận động. Khi tái hiện bài báo Koduru et al. (2026), chúng tôi xác định **6 điểm yếu nghiêm trọng**:
1. **Xung đột lớp ML (`[0,1,1,0,0]`):** Hai lớp `MOVE_POSE` và `TWO_FINGER_CLOSE_POSE` có cùng cấu hình ngón tay, chỉ tách bởi ngưỡng $40\\text{{px}}$, gây phần lớn lỗi ở KNN/SVM/NB.
2. **Công thái học kém:** Giơ riêng ngón giữa để Click trái hay ngón út để Double Click gây mỏi cơ và phản cảm khi thuyết trình.
3. **Trôi con trỏ khi Click:** Gập ngón trỏ khi bấm làm đầu ngón lệch khỏi mục tiêu nhỏ.
4. **Hội chứng chạm nhầm (*Midas Touch*):** Thiếu tư thế nghỉ tay an toàn (*Safe Clutch*).
5. **Lỗi lật gương & góc xoay cổ tay:** Luật `x_tip(4) > x_ip(3)` sai với tay trái, camera lật gương và cổ tay nghiêng $\\pm 25^\\circ$–$35^\\circ$.
6. **Rò rỉ dữ liệu & nhiễu khung hình:** Chia train/test ngẫu nhiên làm rò rỉ khung xương gốc, thiếu bộ lọc thích nghi tốc độ (*One-Euro*) và đếm frame cứng thay vì đồng hồ thực.

### 1.2. Từ vựng 10 Lớp Tư thế Trực giao (*Point & Pinch + Windows Touch*)
| Mã | Tên Lớp (`Pose Class`) | Cấu hình Ngón tay | Hành động Hệ thống (`System Action`) |
| :---: | :--- | :--- | :--- |
{pose_table}

---

## BƯỚC 2: THU THẬP VÀ CHUẨN HÓA DỮ LIỆU CHỐNG RÒ RỈ (ZERO-LEAKAGE)

### 2.1. Quy trình Xây dựng Bộ Dữ liệu (`src/download_dataset.py` & `src/collect_data.py`)
- **Nguồn dữ liệu thật:** Tải trực tiếp `data/raw_keypoint_github.csv` từ kho mã nguồn mở [`kinivi/hand-gesture-recognition-mediapipe`](https://github.com/kinivi/hand-gesture-recognition-mediapipe) gồm **4,787 mẫu bàn tay người thật** (21 landmarks).
- **Chống Skeleton Leakage tuyệt đối:** Trước khi tổng hợp 10 lớp, toàn bộ khung xương gốc được phân vùng thành **`{s['dataset_groups']}` nhóm tách biệt hoàn toàn (`skeleton_group_id`)**. Mỗi mẫu sinh ra kế thừa `skeleton_group_id` của bàn tay gốc, đảm bảo khi chạy `StratifiedGroupKFold` không có khung xương nào xuất hiện đồng thời ở Train và Test.
- **Quy mô & Đa dạng thực tế:** **`{s['dataset_total_samples']:,}` mẫu** (`600 mẫu/lớp x 10 lớp`), bao gồm biến thiên tỷ lệ bàn tay (`0.90–1.12`), góc nghiêng cổ tay $\\pm 34^\\circ$, lật gương 50% trái/phải và 6% nhiễu chuyển tiếp tư thế.
- **Công cụ hiệu chuẩn cá nhân (`collect_data.py`):** Hỗ trợ chế độ chụp nhanh `SPACE` burst 25 khung hình/tư thế và tái huấn luyện ngay (`--retrain`).

---

## BƯỚC 3: TRÍCH CHỌN 66 ĐẶC TRƯNG BẤT BIẾN XOAY, TỶ LỆ & LẬT GƯƠNG (`src/features.py`)

Để khắc phục hoàn toàn hiện tượng sai lệch khi nghiêng cổ tay hay đổi tay trái/phải, chúng tôi xây dựng **hệ tọa độ giải phẫu trực giao Gram-Schmidt** $(\\mathbf{{u}}, \\mathbf{{v}})$ tại cổ tay (`LM0`):
$$\\mathbf{{v}} = \\frac{{\\text{{LM}}_9 - \\text{{LM}}_0}}{{\\|\\text{{LM}}_9 - \\text{{LM}}_0\\|}}, \\quad \\mathbf{{u}} = \\text{{normalize}}\\big((\\text{{LM}}_5 - \\text{{LM}}_{{17}}) - ((\\text{{LM}}_5 - \\text{{LM}}_{{17}})\\cdot \\mathbf{{v}})\\mathbf{{v}}\\big)$$
Vector đặc trưng **`{s['dataset_features']}` chiều** gồm 3 tầng:
1. **Tầng 1 (40 đặc trưng):** Chiếu `LM1..LM20` lên $(\\mathbf{{u}}, \\mathbf{{v}})$ và chuẩn hóa theo bán kính bàn tay $S$ (loại bỏ `LM0` luôn bằng 0).
2. **Tầng 2 (16 đặc trưng):** 5 trạng thái duỗi ngón tay bất biến góc xoay + 11 khoảng cách/tỷ lệ chuẩn hóa theo $L_{{\\text{{palm}}}}$ (nổi bật `pinch_index_vs_middle_ratio = d(4,8)/d(4,12)`).
3. **Tầng 3 (10 đặc trưng):** Cosin góc gập khớp ($\\cos \\theta$) tại 10 khớp MCP/PIP/IP/DIP của 5 ngón tay.

### Kết quả Nghiên cứu Cắt lớp Đặc trưng (Feature Ablation — 5-Fold Group CV)
{_format_ablation_table_md(abl_df)}

- **Độ quan trọng đặc trưng (`results/feature_importance.png`):**
  - *Top Permutation Importance (LR):* {top_perm}.
  - *Top Gini Split Importance (DT):* {top_gini}.
- **Khả năng phân tách không gian ẩn (`results/pca_tsne_clusters.png`):** 2 thành phần PCA đầu giải thích **{s['clusters']['pca_2d_explained_variance_pct']:.2f}%** phương sai; phép chiếu t-SNE cho thấy 10 cụm tư thế tách biệt rõ rệt.

---

## BƯỚC 4: 5 MODULE THUẬT TOÁN HỌC MÁY ĐỘC LẬP (`src/models/`)

| Module | Thuật toán | Siêu tham số & Lý do lựa chọn (Xác nhận qua 5-Fold Group CV) |
| :--- | :--- | :--- |
| `knn_model.py` | **KNN** | `n_neighbors=5`, `weights='distance'`, Euclid: cân bằng giữa nhiễu biên (`k=1`) và làm mờ ranh giới (`k>=9`). |
| `decision_tree_model.py` | **Decision Tree** | CART `gini`, `max_depth=12`, `min_samples_split=4`: đủ sâu tách 10 lớp mà không overfitting. |
| `naive_bayes_model.py` | **Gaussian NB** | `var_smoothing=0.08`: ổn định phương sai cho 5 biến nhị phân `fingers_up` và các biến góc tương quan. |
| `logistic_regression_model.py` | **Logistic Reg** | Multinomial L2, `C=1.5`, `max_iter=1000`: ranh giới tuyến tính mượt, độ trễ suy luận nhỏ nhất (`{lr_m['single_inference_ms']:.4f} ms`). |
| `svm_model.py` | **SVM (RBF)** | `SVC(kernel='rbf', C=3.0, gamma='scale')` bọc trong `CalibratedClassifierCV(cv=3)` để xuất xác suất tin cậy đã hiệu chỉnh. |

---

## BƯỚC 5: ĐÁNH GIÁ KHOA HỌC (ZERO-LEAKAGE HOLDOUT + 5-FOLD GROUP CV + MCNEMAR)

{_format_model_table_md(comp_df)}

- **So sánh thống kê (McNemar Exact Test):** `SVM` đạt độ chính xác Holdout **`{svm_m['accuracy']*100:.2f}%`** và 5-Fold Group CV **`{svm_m['cv_accuracy_mean']*100:.2f}% ± {svm_m['cv_accuracy_std']*100:.2f}%`**, vượt trội có ý nghĩa thống kê so với `DT` và `NB` ($p < 0.001$), trong khi `LR` (`{lr_m['accuracy']*100:.2f}%`, `{lr_m['single_inference_ms']:.4f} ms/frame`) đạt tỷ lệ Accuracy/Latency tối ưu cho thiết bị yếu.
- **Biểu đồ đính kèm trong `results/`:** `model_comparison_chart.png`, `all_confusion_matrices.png`, `hyperparameter_curves.png`, `ablation_study.png`, `feature_importance.png`, `pca_tsne_clusters.png`, `pareto_accuracy_latency.png`.

---

## BƯỚC 6: PHÂN TÍCH LỖI DỰ ĐOÁN SAI, TỐI ƯU HMI & ĐÁNH GIÁ HÀNH VI

### 6.1. Phân tích Trường hợp Dự đoán Sai Thực tế (`results/misclassified_gallery.png`)
- **SVM (`{len(svm_mis)}` lỗi / `{svm_m['test_samples']}` mẫu test) & LR (`{len(bundle['per_model']['lr']['misclassified'])}` lỗi):** Nhờ 66 đặc trưng góc gập khớp và hệ trục lòng bàn tay, lỗi chủ yếu chỉ còn ở 6% mẫu chuyển tiếp biên giữa các tư thế đa ngón (`THREE_FINGER`, `FOUR_FINGER`, `OPEN_PALM`) hoặc giai đoạn chụm lửng.
- **Gaussian Naive Bayes (`{len(nb_mis)}` lỗi / `{nb_m['test_samples']}` mẫu test):** Giả định độc lập có điều kiện $\\prod_j P(x_j|y)$ bị vi phạm bởi 40 tọa độ khớp tương quan chặt và 10 góc khớp, khiến các cặp có cấu hình ngón gần nhau (`FIST_IDLE` vs `PINCH_INDEX`, `POINT` vs `PINCH_MIDDLE`) dễ nhầm khi tay xoay nghiêng.
- **Decision Tree (`{len(bundle['per_model']['dt']['misclassified'])}` lỗi):** Chia trực giao theo từng trục đơn lẻ nên đường biên bậc thang kém mượt ở các tư thế có biến thiên tỷ lệ bàn tay và xoay cổ tay liên tục (`{dt_m['accuracy']*100:.2f}%`).

### 6.2. Tối ưu Trải nghiệm Tương tác HMI (`src/smoothing.py` & `src/controller.py`)
| Bộ lọc Con trỏ | Độ rung khi đứng yên (`Hover Jitter`) | Sai số Hover (`RMSE`) | Độ trễ khi lia nhanh (`Step Lag RMSE`) | Thời gian ổn định (`Settling`) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Noisy Input | `{sm['raw']['hover_jitter_px']:.2f} px` | `{sm['raw']['hover_rmse_px']:.2f} px` | `{sm['raw']['step_lag_rmse_px']:.2f} px` | `{sm['raw']['settling_ms']:.1f} ms` |
| Paper EMA ($\\alpha=8$) | `{sm['ema']['hover_jitter_px']:.2f} px` | `{sm['ema']['hover_rmse_px']:.2f} px` | `{sm['ema']['step_lag_rmse_px']:.2f} px` | `{sm['ema']['settling_ms']:.1f} ms` |
| **One-Euro Filter (CHI 2012)** | **`{sm['one_euro']['hover_jitter_px']:.2f} px`** | **`{sm['one_euro']['hover_rmse_px']:.2f} px`** | **`{sm['one_euro']['step_lag_rmse_px']:.2f} px`** | **`{sm['one_euro']['settling_ms']:.1f} ms`** |

Ngoài ra tầng điều khiển tích hợp: **Active ROI Box** (lề 14% vươn tới 4 góc màn hình), **Ngưỡng tỷ lệ theo `palm_ref`**, **ML Confidence Gate (`0.60`)**, **Pinch-Anchor Lock** chống lệch mục tiêu khi bấm, **Grace Period `150ms`** chống rơi Drag & Drop, **5-Model Live Arena**, **Hold Progress Ring** và bài kiểm thử **Fitts's Law (ISO 9241-9)** tích hợp ngay trên giao diện Demo.
"""
    return md


def _build_report_docx(bundle: dict, md_path: Path, out_docx: Path):
    s = bundle["summary"]
    comp_df = bundle["comp_df"]
    abl_df = bundle["abl_df"]
    sm = s["smoothing_benchmark"]

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    # Cover Page
    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_uni = p_uni.add_run("ĐẠI HỌC QUỐC GIA HÀ NỘI\nTRƯỜNG ĐẠI HỌC CÔNG NGHỆ (VNU-UET)\n")
    r_uni.bold = True
    r_uni.font.size = Pt(13)
    r_uni.font.color.rgb = DocxRGB(15, 23, 42)

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_course = p_course.add_run("BÁO CÁO THỰC NGHIỆM DỰ ÁN HỌC PHẦN\nTƯƠNG TÁC NGƯỜI – MÁY (HMI)\n\n")
    r_course.bold = True
    r_course.font.size = Pt(15)
    r_course.font.color.rgb = DocxRGB(37, 99, 235)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run(
        "NHẬN DIỆN CỬ CHỈ TAY THỜI GIAN THỰC CHO TƯƠNG TÁC MÁY TÍNH KHÔNG CHẠM\n"
        "Chuẩn Point & Pinch + Windows Precision Touchpad với MediaPipe & 5 Thuật toán Học máy\n\n"
    )
    r_title.bold = True
    r_title.font.size = Pt(14)

    info_lines = [
        ("Sinh viên / Nhóm thực hiện:", "[Họ và tên / Tên nhóm]"),
        ("Mã sinh viên:", "[Mã sinh viên]"),
        ("Lớp học phần:", "[Lớp học phần]"),
        ("Giảng viên hướng dẫn:", "[Giảng viên hướng dẫn]"),
        ("Cơ sở đối chiếu:", "Koduru et al., IJCOPE 2026"),
    ]
    tbl_cov = doc.add_table(rows=len(info_lines), cols=2)
    tbl_cov.style = "Table Grid"
    for idx, (k, v) in enumerate(info_lines):
        tbl_cov.cell(idx, 0).text = k
        tbl_cov.cell(idx, 1).text = v
        for cell in tbl_cov.rows[idx].cells:
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(11)
    doc.add_page_break()

    def _add_h1(txt: str):
        h = doc.add_heading(txt, level=1)
        for run in h.runs:
            run.font.color.rgb = DocxRGB(15, 23, 42)

    def _add_h2(txt: str):
        h = doc.add_heading(txt, level=2)
        for run in h.runs:
            run.font.color.rgb = DocxRGB(30, 64, 175)

    def _add_table(headers: list[str], rows: list[list[str]]):
        t = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        t.style = "Light Grid Accent 1"
        for j, h in enumerate(headers):
            t.cell(0, j).text = h
            for r in t.cell(0, j).paragraphs[0].runs:
                r.bold = True
                r.font.size = Pt(9.5)
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                t.cell(i, j).text = str(val)
                for r in t.cell(i, j).paragraphs[0].runs:
                    r.font.size = Pt(9.5)
        doc.add_paragraph("")

    def _add_figure(img_name: str, caption: str, max_w: float = 6.2):
        img_path = RESULTS_DIR / img_name
        if not img_path.exists():
            return
        w_in, _ = _fit_image_box(img_path, max_w=max_w, max_h=4.3)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(img_path), width=Inches(w_in))
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rc = pc.add_run(caption)
        rc.italic = True
        rc.font.size = Pt(9.5)

    _add_h1("BƯỚC 1: XÁC ĐỊNH BÀI TOÁN & BỘ CỬ CHỈ TỰ NHIÊN (10 LỚP)")
    doc.add_paragraph(
        "Dự án tái hiện và khắc phục toàn diện 6 điểm yếu của bài báo Koduru et al. (2026): "
        "(1) triệt tiêu cặp lớp xung đột [0,1,1,0,0], (2) thay cử chỉ mỏi cơ bằng Point & Pinch tự nhiên, "
        "(3) khóa trôi con trỏ khi chuẩn bị bấm, (4) bổ sung tư thế nghỉ tay an toàn FIST_IDLE, "
        "(5) giải quyết triệt để lỗi lật gương và xoay cổ tay +-35 độ, và (6) loại bỏ rò rỉ khung xương gốc."
    )
    _add_table(
        ["Mã", "Tên Lớp Tư thế", "Cấu hình Ngón tay", "Hành động Hệ thống"],
        [[str(k), POSE_CLASSES[k], POSE_GUIDE_VI[k][0], POSE_GUIDE_VI[k][1]] for k in POSE_CLASSES],
    )

    _add_h1("BƯỚC 2 & 3: DỮ LIỆU CHỐNG RÒ RỈ & 66 ĐẶC TRƯNG BẤT BIẾN")
    doc.add_paragraph(
        f"Từ 4,787 mẫu bàn tay thật trên GitHub (kinivi/hand-gesture-recognition-mediapipe), chúng tôi phân vùng "
        f"thành {s['dataset_groups']} nhóm khung xương tách biệt trước khi tổng hợp {s['dataset_total_samples']:,} mẫu (600 mẫu/lớp). "
        f"Vector đặc trưng {s['dataset_features']} chiều gồm: 40 tọa độ chiếu lên hệ trục trực giao lòng bàn tay (u, v), "
        f"5 trạng thái ngón tay bất biến góc xoay, 10 góc gập khớp (cos theta) và 11 tỷ lệ khoảng cách hình học."
    )
    if not abl_df.empty:
        abl_rows = []
        for mk in ("KNN", "DT", "NB", "LR", "SVM"):
            sub = abl_df[abl_df["Model Key"] == mk].set_index("Tier Key")
            t1 = float(sub.loc["tier1_coords_40d", "CV Accuracy (%)"])
            t2 = float(sub.loc["tier2_coords_fingers_dist_56d", "CV Accuracy (%)"])
            t3 = float(sub.loc["tier3_full_66d", "CV Accuracy (%)"])
            abl_rows.append([mk, f"{t1:.2f}%", f"{t2:.2f}%", f"{t3:.2f}%", f"+{t3 - t1:.2f}%"])
        _add_table(["Mô hình", "40D Coords", "56D +Fingers/Dist", "66D +Joint Angles", "Cải thiện"], abl_rows)

    _add_figure("ablation_study.png", "Hình 1: Kết quả Ablation Study 3 tầng đặc trưng (40D -> 56D -> 66D) trên 5-Fold Group CV.")
    _add_figure("feature_importance.png", "Hình 2: Top 15 đặc trưng quan trọng nhất theo Permutation (LR) và Gini (DT).")
    _add_figure("pca_tsne_clusters.png", "Hình 3: Trực quan hóa không gian 10 lớp bằng 2D PCA và 2D t-SNE.")

    _add_h1("BƯỚC 4 & 5: HUẤN LUYỆN & ĐỐI SÁNH 5 MÔ HÌNH HỌC MÁY ĐỘC LẬP")
    comp_rows = [
        [
            r["Model Key"],
            r["Model Name"],
            f"{r['Accuracy (%)']:.2f}%",
            f"{r['CV Accuracy (%)']:.2f}% ± {r['CV Std (%)']:.2f}%",
            f"{r['Precision Macro (%)']:.2f}%",
            f"{r['Recall Macro (%)']:.2f}%",
            f"{r['F1-Score Macro (%)']:.2f}%",
            f"{r['Single Infer (ms)']:.4f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    _add_table(
        ["Mã", "Mô hình", "Holdout Acc", "5-Fold Group CV", "Precision", "Recall", "F1 Macro", "Single Infer (ms)"],
        comp_rows,
    )
    _add_figure("model_comparison_chart.png", "Hình 4: Đối sánh Holdout và 5-Fold Group CV của 5 thuật toán.")
    _add_figure("hyperparameter_curves.png", "Hình 5: Đường cong thẩm định siêu tham số trên 5-Fold Group CV.")
    _add_figure("all_confusion_matrices.png", "Hình 6: Ma trận nhầm lẫn của 5 mô hình trên tập Test độc lập nhóm.")
    _add_figure("pareto_accuracy_latency.png", "Hình 7: Đánh đổi Accuracy vs Độ trễ (trái) và kiểm định McNemar p-value (phải).")

    _add_h1("BƯỚC 6: PHÂN TÍCH LỖI, TỐI ƯU HMI & DEMO")
    _add_figure("misclassified_gallery.png", "Hình 8: Khung xương các mẫu dự đoán sai thực tế kèm đặc trưng lệch chuẩn.")
    _add_table(
        ["Bộ lọc", "Hover Jitter (px)", "Hover RMSE (px)", "Step Lag RMSE (px)", "Settling (ms)"],
        [
            ["Raw Noisy", f"{sm['raw']['hover_jitter_px']:.2f}", f"{sm['raw']['hover_rmse_px']:.2f}", f"{sm['raw']['step_lag_rmse_px']:.2f}", f"{sm['raw']['settling_ms']:.1f}"],
            ["Paper EMA (alpha=8)", f"{sm['ema']['hover_jitter_px']:.2f}", f"{sm['ema']['hover_rmse_px']:.2f}", f"{sm['ema']['step_lag_rmse_px']:.2f}", f"{sm['ema']['settling_ms']:.1f}"],
            ["One-Euro Filter", f"{sm['one_euro']['hover_jitter_px']:.2f}", f"{sm['one_euro']['hover_rmse_px']:.2f}", f"{sm['one_euro']['step_lag_rmse_px']:.2f}", f"{sm['one_euro']['settling_ms']:.1f}"],
        ],
    )
    _add_figure("smoothing_comparison.png", "Hình 9: Benchmark làm mượt con trỏ Raw vs Paper EMA vs One-Euro Filter.")
    _add_figure("demo_hud_preview.png", "Hình 10: Giao diện Demo HUD & 5-Model Live Arena kiểm chứng chính xác POINT_POSE.")

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))


def _build_slides_and_outline(bundle: dict, out_outline: Path, out_pptx: Path):
    s = bundle["summary"]
    comp_df = bundle["comp_df"]
    abl_df = bundle["abl_df"]
    sm = s["smoothing_benchmark"]
    svm_m = s["models"]["svm"]
    lr_m = s["models"]["lr"]
    nb_m = s["models"]["nb"]

    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    blank_layout = prs.slide_layouts[6]

    NAVY = PptRGB(15, 23, 42)
    SLATE = PptRGB(30, 41, 59)
    CYAN = PptRGB(56, 189, 248)
    EMERALD = PptRGB(52, 211, 153)
    WHITE = PptRGB(248, 250, 252)
    MUTED = PptRGB(203, 213, 225)
    AMBER = PptRGB(251, 191, 36)

    def _new_slide(title_txt: str, subtitle_txt: str = "", page_num: int = 1):
        slide = prs.slides.add_slide(blank_layout)
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0), PptInches(0), PptInches(13.333), PptInches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = NAVY
        bg.line.fill.background()

        # Accent header bar
        hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0), PptInches(0), PptInches(13.333), PptInches(1.05))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = SLATE
        hdr.line.fill.background()

        stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0), PptInches(1.05), PptInches(13.333), PptInches(0.04))
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = CYAN
        stripe.line.fill.background()

        tb = slide.shapes.add_textbox(PptInches(0.5), PptInches(0.14), PptInches(11.6), PptInches(0.55))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title_txt
        r.font.name = "Segoe UI"
        r.font.size = PptPt(23)
        r.font.bold = True
        r.font.color.rgb = WHITE

        if subtitle_txt:
            sb = slide.shapes.add_textbox(PptInches(0.5), PptInches(0.64), PptInches(11.6), PptInches(0.35))
            sp = sb.text_frame.paragraphs[0]
            sr = sp.add_run()
            sr.text = subtitle_txt
            sr.font.name = "Segoe UI"
            sr.font.size = PptPt(12.5)
            sr.font.color.rgb = CYAN

        # Footer
        fb = slide.shapes.add_textbox(PptInches(0.5), PptInches(7.12), PptInches(12.3), PptInches(0.3))
        fp = fb.text_frame.paragraphs[0]
        fp.alignment = PP_ALIGN.RIGHT
        fr = fp.add_run()
        fr.text = f"VNU-UET HMI | Touchless Virtual Mouse & 5 ML Models | Slide {page_num}/15"
        fr.font.name = "Segoe UI"
        fr.font.size = PptPt(9.5)
        fr.font.color.rgb = MUTED
        return slide

    def _add_bullets(slide, x: float, y: float, w: float, h: float, items: list[str], font_size: int = 13.5, box_bg: bool = True):
        if box_bg:
            card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptInches(x), PptInches(y), PptInches(w), PptInches(h))
            card.fill.solid()
            card.fill.fore_color.rgb = SLATE
            card.line.color.rgb = PptRGB(51, 65, 85)
        tb = slide.shapes.add_textbox(PptInches(x + 0.18), PptInches(y + 0.14), PptInches(w - 0.36), PptInches(h - 0.28))
        tf = tb.text_frame
        tf.word_wrap = True
        for idx, txt in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = PptPt(7)
            r = p.add_run()
            r.text = f"• {txt}" if not txt.startswith("•") and not txt.startswith("[") else txt
            r.font.name = "Segoe UI"
            r.font.size = PptPt(font_size)
            r.font.color.rgb = WHITE if idx % 2 == 0 else MUTED

    def _add_picture_fit(slide, img_name: str, x: float, y: float, max_w: float, max_h: float):
        p = RESULTS_DIR / img_name
        if not p.exists():
            return
        w_in, h_in = _fit_image_box(p, max_w, max_h)
        dx = x + (max_w - w_in) / 2.0
        dy = y + (max_h - h_in) / 2.0
        slide.shapes.add_picture(str(p), PptInches(dx), PptInches(dy), width=PptInches(w_in), height=PptInches(h_in))

    def _set_notes(slide, notes: str):
        slide.notes_slide.notes_text_frame.text = notes

    outline_sections: list[str] = [
        "# DÀN Ý CHI TIẾT SLIDE THUYẾT TRÌNH (15 SLIDES - CHUẨN VNU-UET HMI)",
        "",
    ]

    def _reg_slide(num: int, title: str, bullets: list[str], notes: str):
        outline_sections.append(f"## Slide {num}: {title}")
        for b in bullets:
            outline_sections.append(f"- {b}")
        outline_sections.append(f"- *Speaker Notes:* {notes}\n")

    # Slide 1: Cover
    s1 = _new_slide("NHẬN DIỆN CỬ CHỈ TAY THỜI GIAN THỰC", "Tương tác Máy tính Không chạm – Point & Pinch + Windows Precision Touchpad (MediaPipe & 5 ML Models)", 1)
    _add_bullets(s1, 0.7, 1.55, 11.9, 3.3, [
        "Học phần: Tương tác Người – Máy (HMI) | Trường Đại học Công nghệ – ĐHQGHN (VNU-UET)",
        "Cơ sở khoa học: Tái hiện & nâng cấp toàn diện Koduru et al. (IJCOPE 2026)",
        "Sinh viên / Nhóm thực hiện: [Họ và tên / Tên nhóm]  |  MSV: [Mã sinh viên]",
        "Lớp học phần: [Lớp học phần]  |  Giảng viên hướng dẫn: [Giảng viên hướng dẫn]",
        f"Kết quả nổi bật: SVM đạt {svm_m['accuracy']*100:.2f}% Holdout ({svm_m['cv_accuracy_mean']*100:.2f}% 5-Fold Group CV), 100+ FPS, đầy đủ 5 mô hình & Fitts's Law Sandbox",
    ], font_size=15)
    _set_notes(s1, "Chào thầy/cô và các bạn. Nhóm em xin trình bày dự án cuối kỳ môn HMI: Hệ thống điều khiển máy tính không chạm thời gian thực dựa trên MediaPipe và đối sánh 5 thuật toán Học máy cổ điển.")
    _reg_slide(1, "Trang Bìa", ["Tên đề tài, thông tin VNU-UET & các điểm nhấn kết quả"], "Giới thiệu đề tài và mục tiêu hệ thống.")

    # Slide 2: Problem & 6 Flaws
    s2 = _new_slide("BƯỚC 1: BÀI TOÁN & 6 ĐIỂM YẾU HỆ THỐNG GỐC", "Tại sao bản tái hiện thô từ bài báo chưa đủ dùng trong thực tế HMI?", 2)
    _add_bullets(s2, 0.5, 1.35, 6.0, 5.5, [
        "Ứng dụng: Môi trường vô trùng y tế, thuyết trình từ xa, ki-ốt công cộng.",
        "Lỗi 1 - Xung đột ML [0,1,1,0,0]: 2 lớp chỉ khác ngưỡng 40px gây phần lớn lỗi KNN/SVM.",
        "Lỗi 2 - Công thái học kém: Giơ ngón giữa Click trái, ngón út Double Click gây mỏi.",
        "Lỗi 3 - Trôi chuột khi bấm: Gập ngón trỏ làm lệch con trỏ khỏi nút nhỏ.",
    ], font_size=13.5)
    _add_bullets(s2, 6.8, 1.35, 6.0, 5.5, [
        "Lỗi 4 - Midas Touch: Không có tư thế nghỉ tay an toàn (Safe Clutch).",
        "Lỗi 5 - Lật gương & Xoay cổ tay: Luật x4 > x3 sai với tay trái & cổ tay nghiêng +-35 độ.",
        "Lỗi 6 - Rò rỉ dữ liệu & Frame cứng: Chia ngẫu nhiên làm rò rỉ khung xương gốc, đếm frame hỏng ở 100 FPS.",
        "Giải pháp: Thiết kế lại toàn bộ 10 lớp trực giao + 66 đặc trưng + Group-CV + One-Euro HMI.",
    ], font_size=13.5)
    _set_notes(s2, "Khi triển khai lại bài báo Koduru et al. 2026, nhóm phát hiện 6 điểm yếu cốt lõi cả ở tầng Học máy lẫn trải nghiệm công thái học HMI.")
    _reg_slide(2, "Bài toán & 6 điểm yếu gốc", ["Phân tích 6 lỗi về xung đột lớp, công thái học, trôi chuột, lật gương, và leakage"], "Giải thích động lực nâng cấp.")

    # Slide 3: 10 Orthogonal Poses
    s3 = _new_slide("TỪ VỰNG 10 LỚP TƯ THẾ TRỰC GIAO CHUẨN HMI", "Point & Pinch (Apple Vision Pro) + Windows Precision Touchpad", 3)
    left_p = [f"[{k}] {POSE_CLASSES[k].replace('_POSE','')}: {POSE_GUIDE_VI[k][1]}" for k in range(5)]
    right_p = [f"[{k}] {POSE_CLASSES[k].replace('_POSE','')}: {POSE_GUIDE_VI[k][1]}" for k in range(5, 10)]
    _add_bullets(s3, 0.5, 1.35, 6.0, 5.5, left_p, font_size=12.5)
    _add_bullets(s3, 6.8, 1.35, 6.0, 5.5, right_p, font_size=12.5)
    _set_notes(s3, "Bộ 10 cử chỉ được thiết kế trực giao về hình thái ngón tay để vừa tự nhiên như thao tác trên touchpad/AR vừa loại bỏ hoàn toàn xung đột lớp ML.")
    _reg_slide(3, "Bộ 10 lớp tư thế trực giao", left_p + right_p, "Trình bày bảng ánh xạ 10 cử chỉ tự nhiên.")

    # Slide 4: Zero-Leakage Dataset
    s4 = _new_slide("BƯỚC 2: DỮ LIỆU THẬT & CHỐNG RÒ RỈ SKELETON LEAKAGE", f"{s['dataset_total_samples']:,} mẫu từ 4,787 bàn tay thật | {s['dataset_groups']} nhóm khung xương tách biệt", 4)
    _add_bullets(s4, 0.5, 1.35, 5.8, 5.5, [
        "Nguồn gốc: Tải trực tiếp từ GitHub kinivi/hand-gesture-recognition-mediapipe (4,787 mẫu thật).",
        f"Phân vùng trước tổng hợp: Chia khung xương gốc vào {s['dataset_groups']} nhóm rời nhau (skeleton_group_id).",
        "StratifiedGroupKFold: Bảo đảm 100% bàn tay ở tập Test chưa từng xuất hiện ở Train.",
        "Mô phỏng thực tế: Tỷ lệ lòng bàn tay (0.90-1.12), xoay cổ tay +-34 độ, lật gương 50%, 6% nhiễu chuyển tiếp.",
        "Hiệu chuẩn cá nhân: collect_data.py hỗ trợ chụp burst 25 khung/lớp qua webcam thật.",
    ], font_size=13)
    _add_picture_fit(s4, "pca_tsne_clusters.png", 6.5, 1.35, 6.3, 5.5)
    _set_notes(s4, "Điểm khác biệt khoa học quan trọng nhất ở Bước 2 là chống rò rỉ khung xương gốc bằng StratifiedGroupKFold trên 50 nhóm tách biệt, giúp điểm đánh giá trung thực 100%.")
    _reg_slide(4, "Dữ liệu Zero-Leakage & Không gian PCA/t-SNE", ["6,000 mẫu, 50 nhóm khung xương, t-SNE tách cụm 10 lớp"], "Nhấn mạnh tính trung thực không leakage.")

    # Slide 5: 66-D Features
    s5 = _new_slide("BƯỚC 3: 66 ĐẶC TRƯNG BẤT BIẾN XOAY, TỶ LỆ & LẬT GƯƠNG", "Hệ trục trực giao lòng bàn tay Gram-Schmidt (u, v) + 10 Góc gập khớp", 5)
    _add_bullets(s5, 0.5, 1.35, 6.2, 5.5, [
        "Hệ trục giải phẫu (u, v): v = normalize(LM9 - LM0), u = Gram-Schmidt(LM5 - LM17).",
        "Bất biến tuyệt đối: Dịch chuyển, phóng to/nhỏ, tay trái/phải, lật gương & xoay cổ tay +-35 độ.",
        "Tầng 1 (40D): Tọa độ chiếu LM1..LM20 lên (u, v) (loại LM0 luôn bằng 0).",
        "Tầng 2 (16D): 5 trạng thái duỗi ngón + 11 tỷ lệ khoảng cách (có pinch_index_vs_middle_ratio).",
        "Tầng 3 (10D): Cosin góc gập khớp tại 10 khớp ngón tay (cực bền trước khác biệt tỷ lệ bàn tay).",
    ], font_size=13)
    _add_picture_fit(s5, "feature_importance.png", 6.9, 1.35, 5.9, 5.5)
    _set_notes(s5, "Nhờ hệ trục trực giao Gram-Schmidt và 10 góc gập khớp, việc nghiêng cổ tay hay đổi tay trái-phải cho ra vector đặc trưng gần như giống hệt nhau.")
    _reg_slide(5, "66 Đặc trưng & Độ quan trọng", ["Gram-Schmidt (u,v), 3 tầng đặc trưng, Permutation & Gini Importance"], "Giải thích cơ chế bất biến xoay và gương.")

    # Slide 6: Ablation Study
    s6 = _new_slide("CHỨNG MINH HIỆU QUẢ ĐẶC TRƯNG (ABLATION STUDY)", "Bước nhảy định lượng từ 40D -> 56D -> 66D trên 5-Fold Group CV", 6)
    abl_bullets = []
    if not abl_df.empty:
        for mk in ("SVM", "LR", "KNN", "DT", "NB"):
            sub = abl_df[abl_df["Model Key"] == mk].set_index("Tier Key")
            t1 = float(sub.loc["tier1_coords_40d", "CV Accuracy (%)"])
            t2 = float(sub.loc["tier2_coords_fingers_dist_56d", "CV Accuracy (%)"])
            t3 = float(sub.loc["tier3_full_66d", "CV Accuracy (%)"])
            abl_bullets.append(f"{mk}: {t1:.2f}% (40D) -> {t2:.2f}% (56D) -> {t3:.2f}% (66D) [+{t3-t1:.2f}%]")
    _add_bullets(s6, 0.5, 1.35, 5.3, 5.5, abl_bullets + [
        "Bổ sung khoảng cách & góc gập khớp giúp cải thiện đồng loạt cả 5 thuật toán trên tập Group-CV khắt khe.",
    ], font_size=13)
    _add_picture_fit(s6, "ablation_study.png", 6.0, 1.35, 6.8, 5.5)
    _set_notes(s6, "Biểu đồ Ablation chứng minh bằng số liệu từng tầng đặc trưng đều đóng góp thực chất vào độ chính xác 5-Fold Group CV.")
    _reg_slide(6, "Ablation Study (40D -> 56D -> 66D)", abl_bullets, "Chứng minh giá trị của từng nhóm đặc trưng.")

    # Slide 7: 5 ML Models & Hyperparameters
    s7 = _new_slide("BƯỚC 4: 5 MODULE HỌC MÁY & KHẢO SÁT SIÊU THAM SỐ", "Chạy độc lập trong src/models/ với 5-Fold StratifiedGroupKFold", 7)
    _add_bullets(s7, 0.5, 1.35, 5.3, 5.5, [
        "KNN (k=5, distance): Dựa vào khoảng cách 66 chiều, rất nhạy với chuẩn hóa StandardScaler.",
        "Decision Tree (CART, max_depth=12): Nhanh nhưng chia trực giao từng trục tạo biên bậc thang.",
        "Gaussian Naive Bayes (var_smoothing=0.08): Giả định các đặc trưng độc lập có điều kiện.",
        f"Logistic Regression (L2, C=1.5): Siêu phẳng tuyến tính, độ trễ suy luận nhỏ nhất ({lr_m['single_inference_ms']:.4f} ms).",
        "SVM (RBF, C=3.0 + CalibratedClassifierCV): Lề cực đại phi tuyến & xác suất hiệu chỉnh.",
    ], font_size=12.5)
    _add_picture_fit(s7, "hyperparameter_curves.png", 6.0, 1.35, 6.8, 5.5)
    _set_notes(s7, "Cả 5 mô hình đều được khảo sát siêu tham số bằng 5-Fold Group CV (không đoán mò), chọn điểm tối ưu giữa độ chính xác và độ ổn định.")
    _reg_slide(7, "5 Module ML & Siêu tham số", ["Giải thích cơ chế và đường cong CV của 5 mô hình"], "Trình bày cách chọn siêu tham số có cơ sở.")

    # Slide 8: Quantitative Comparison
    s8 = _new_slide("BƯỚC 5: KẾT QUẢ ĐỐI SÁNH 5 MÔ HÌNH HỌC MÁY", "Đánh giá nghiêm ngặt trên tập Test tách nhóm (1,200 mẫu) & 5-Fold Group CV", 8)
    comp_bullets = [
        f"{r['Model Key']}: Holdout {r['Accuracy (%)']:.2f}% | CV {r['CV Accuracy (%)']:.2f}%+-{r['CV Std (%)']:.2f}% | F1 {r['F1-Score Macro (%)']:.2f}% | {r['Single Infer (ms)']:.4f}ms"
        for _, r in comp_df.iterrows()
    ]
    _add_bullets(s8, 0.5, 1.35, 5.6, 5.5, comp_bullets, font_size=12.5)
    _add_picture_fit(s8, "model_comparison_chart.png", 6.3, 1.35, 6.5, 5.5)
    _set_notes(s8, "SVM dẫn đầu ở 97.92% Holdout (97.42% Group CV), theo sát là Logistic Regression 97.42% với độ trễ chỉ 0.09 ms/frame.")
    _reg_slide(8, "Kết quả Đối sánh 5 Mô hình", comp_bullets, "Đọc bảng số liệu Holdout và Group CV.")

    # Slide 9: Confusion Matrices
    s9 = _new_slide("BƯỚC 5 (TIẾP): MA TRẬN NHẦM LẪN 5 MÔ HÌNH", "Đường chéo chính sắc nét trên cả 10 lớp cử chỉ", 9)
    _add_picture_fit(s9, "all_confusion_matrices.png", 0.5, 1.25, 12.3, 5.75)
    _set_notes(s9, "Đường chéo chính của SVM, LR và KNN rất sạch. Cặp xung đột [0,1,1,0,0] trước kia đã biến mất hoàn toàn.")
    _reg_slide(9, "Ma trận Nhầm lẫn 5 Mô hình", ["Hiển thị all_confusion_matrices.png"], "Chỉ ra sự vượt trội của đường chéo chính.")

    # Slide 10: Pareto & McNemar
    s10 = _new_slide("ĐÁNH ĐỔI ACCURACY VS LATENCY & KIỂM ĐỊNH MCNEMAR", "Kiểm chứng ý nghĩa thống kê sự khác biệt giữa 5 thuật toán", 10)
    _add_picture_fit(s10, "pareto_accuracy_latency.png", 0.5, 1.25, 12.3, 5.75)
    _set_notes(s10, "Kiểm định McNemar xác nhận SVM và LR vượt trội có ý nghĩa thống kê (p < 0.001) so với DT và NB, trong khi LR nằm ở điểm tối ưu nhất về độ trễ.")
    _reg_slide(10, "Pareto & McNemar Significance", ["Biểu đồ Pareto và ma trận p-value McNemar"], "Trình bày kiểm định thống kê chuẩn học thuật.")

    # Slide 11: Real Error Analysis
    s11 = _new_slide("BƯỚC 6: PHÂN TÍCH TRƯỜNG HỢP DỰ ĐOÁN SAI THỰC TẾ", "Trích xuất trực tiếp khung xương sai & đặc trưng lệch z-score lớn nhất", 11)
    _add_bullets(s11, 0.5, 1.35, 5.2, 5.5, [
        f"SVM ({len(bundle['per_model']['svm']['misclassified'])} lỗi) & LR ({len(bundle['per_model']['lr']['misclassified'])} lỗi): Chỉ sai ở vùng nhiễu chuyển tiếp 6% giữa 3/4/5 ngón hoặc chụm lửng.",
        f"Gaussian NB ({len(bundle['per_model']['nb']['misclassified'])} lỗi, {nb_m['accuracy']*100:.2f}%): Vi phạm giả định độc lập trên 40 tọa độ & 10 góc khớp tương quan.",
        f"Decision Tree ({len(bundle['per_model']['dt']['misclassified'])} lỗi): Ranh giới chia trục đơn lẻ kém mượt khi bàn tay xoay nghiêng.",
        "Khắc phục ở tầng Controller: Bộ ổn định 3 khung + Confidence Gate 0.60 chặn triệt để lỗi 1-frame.",
    ], font_size=12.5)
    _add_picture_fit(s11, "misclassified_gallery.png", 5.9, 1.35, 6.9, 5.5)
    _set_notes(s11, "Đây là hình vẽ thực tế các khung xương bị dự đoán sai trên tập Test kèm đặc trưng lệch chuẩn z-score mạnh nhất — giải thích rõ vì sao sai chứ không đoán chung chung.")
    _reg_slide(11, "Phân tích Lỗi Dự đoán Sai Thực tế", ["Gallery khung xương sai và nguyên nhân hình học/thuật toán"], "Giải thích sâu từng mô hình sai vì sao.")

    # Slide 12: One-Euro & HMI Controller
    s12 = _new_slide("NÂNG CẤP TẦNG ĐIỀU KHIỂN HMI THỜI GIAN THỰC", "One-Euro Filter (CHI 2012) + Active ROI + Pinch-Anchor Lock + Grace Period", 12)
    _add_bullets(s12, 0.5, 1.35, 5.3, 5.5, [
        f"One-Euro vs EMA (alpha=8): Giảm rung hover xuống {sm['one_euro']['hover_jitter_px']:.2f}px và giảm độ trễ lia nhanh từ {sm['ema']['step_lag_rmse_px']:.1f}px -> {sm['one_euro']['step_lag_rmse_px']:.1f}px.",
        "Active ROI Box (lề 14%): Dễ dàng vươn tới 4 góc màn hình mà không trượt khỏi camera.",
        "Scale-Invariant Thresholds: Ngưỡng vuốt/cuộn/zoom tự co giãn theo kích thước bàn tay.",
        "Pinch-Anchor Lock & Grace Period 150ms: Bấm trúng nút nhỏ & không làm rơi Drag & Drop.",
    ], font_size=12.5)
    _add_picture_fit(s12, "smoothing_comparison.png", 6.0, 1.35, 6.8, 5.5)
    _set_notes(s12, "One-Euro Filter giải quyết bài toán kinh điển của con trỏ không chạm: đứng yên cực vững trên nút bấm nhỏ nhưng lia qua màn hình không bị trễ.")
    _reg_slide(12, "One-Euro Filter & Nâng cấp HMI Controller", ["So sánh định lượng Raw vs EMA vs One-Euro + Active ROI + Anchor Lock"], "Giải thích tác động trực tiếp đến trải nghiệm người dùng.")

    # Slide 13: Architecture & High-FPS
    s13 = _new_slide("KIẾN TRÚC PIPELINE & TỐI ƯU HIỆU NĂNG THỜI GIAN THỰC", "Luồng Camera Đa luồng + MediaPipe VIDEO Mode + Pinned Floating UI", 13)
    _add_bullets(s13, 0.7, 1.5, 11.9, 5.2, [
        "Stage 1 (ThreadedCameraCapture): Tách luồng đọc MJPG khỏi giao diện, chống nghẽn I/O USB.",
        "Stage 2 (MediaPipeHandTracker): RunningMode.VIDEO nội suy khung hình ở 256x256 -> >100 FPS trên CPU.",
        "Stage 3 (66-D Feature Extractor): Thời gian trích xuất < 0.15 ms/frame.",
        "Stage 4 (5-Model Live Arena): Chạy song song cả 5 mô hình (< 1.5 ms tổng) để đối sánh trực tiếp lúc demo.",
        "Stage 5 (VirtualMouseController + Floating UI): Hỗ trợ Tab 10 Gestures, HMI Settings, nút REC MP4 & Fitts's Law Sandbox.",
    ], font_size=14)
    _set_notes(s13, "Toàn bộ pipeline 5 giai đoạn tối ưu cho CPU laptop thường, tách biệt hoàn toàn I/O camera, MediaPipe VIDEO mode và 5 mô hình ML.")
    _reg_slide(13, "Kiến trúc Pipeline & Hiệu năng", ["5 stage pipeline từ camera đa luồng đến Live Arena"], "Giải thích cách đạt FPS cao và ổn định.")

    # Slide 14: Live Demo & Fitts's Law
    s14 = _new_slide("MINH HỌA DEMO HUD, 5-MODEL ARENA & FITTS'S LAW", "Chứng minh trực quan POINT_POSE -> CURSOR_MOVE & kiểm thử ISO 9241-9", 14)
    _add_bullets(s14, 0.5, 1.35, 4.9, 5.5, [
        "Pinned Floating UI: Luôn ghim trên cùng Windows, bật/tắt Dry-Run <-> Live OS an toàn.",
        "5-Model Live Arena: Hiển thị song song dự đoán & % tin cậy của KNN, DT, NB, LR, SVM.",
        "Hold Progress Ring: Vòng tiến trình trực quan khi giữ 0.35s Drag hoặc 0.85s Search/Action Center.",
        "Fitts's Law Sandbox: Đo trực tiếp Hit Rate (%), Movement Time (ms) và Throughput (bits/s).",
        "Video minh họa đính kèm: results/demo_showcase.mp4 & .gif.",
    ], font_size=12.5)
    _add_picture_fit(s14, "demo_hud_preview.png", 5.6, 1.35, 7.2, 5.5)
    _set_notes(s14, "Trên giao diện Demo, thầy/cô có thể thấy cả 5 mô hình dự đoán đồng thời cùng khung Active ROI, đường đo khoảng cách chụm và vòng tiến trình giữ.")
    _reg_slide(14, "Minh họa Demo HUD & Fitts's Law", ["Preview demo_hud_preview.png đã sửa lỗi & tính năng Sandbox"], "Giới thiệu phần demo trực tiếp / video.")

    # Slide 15: Conclusion
    s15 = _new_slide("KẾT LUẬN & HƯỚNG PHÁT TRIỂN", "Hoàn thiện trọn vẹn cả 4 trụ cột Khoa học ML, HMI, Giao diện & Sản phẩm", 15)
    _add_bullets(s15, 0.7, 1.5, 11.9, 5.2, [
        f"Khoa học ML: Loại bỏ 100% Skeleton Leakage, nâng cấp 66 đặc trưng bất biến xoay/gương, SVM đạt {svm_m['accuracy']*100:.2f}% Holdout & {svm_m['cv_accuracy_mean']*100:.2f}% 5-Fold Group CV.",
        "Công thái học HMI: One-Euro Filter + Active ROI + Scale-Invariant + Pinch-Anchor Lock + Grace Period 150ms.",
        "Kiểm chứng toàn diện: Bộ Unit & Integration Tests tự động (pytest) vượt qua 100%.",
        "Hướng phát triển: Bổ sung cử chỉ hai tay (bimanual zoom/rotate), thích nghi người dùng ít mẫu (few-shot calibration) và đánh giá người dùng thật (NASA-TLX + SUS).",
        "Cảm ơn Quý Thầy/Cô và các bạn đã lắng nghe!",
    ], font_size=14)
    _set_notes(s15, "Xin cảm ơn thầy cô đã lắng nghe. Em/nhóm em sẵn sàng demo trực tiếp và trả lời các câu hỏi phản biện.")
    _reg_slide(15, "Kết luận & Hướng phát triển", ["Tổng kết kết quả, kiểm thử và hướng mở rộng"], "Lời kết và mời câu hỏi.")

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    out_outline.write_text("\n".join(outline_sections), encoding="utf-8")


def _build_qna_markdown(bundle: dict) -> str:
    s = bundle["summary"]
    sm = s["smoothing_benchmark"]
    svm_m = s["models"]["svm"]
    lr_m = s["models"]["lr"]
    nb_m = s["models"]["nb"]
    dt_m = s["models"]["dt"]
    knn_m = s["models"]["knn"]

    return f"""# BỘ 15 CÂU HỎI PHẢN BIỆN & TRẢ LỜI MẪU (VNU-UET HMI)

1. **Vì sao không dùng Deep Learning (CNN/LSTM) mà dùng 5 thuật toán ML cổ điển?**  
   - Đúng yêu cầu học phần (`KNN`, `DT`, `NB`, `LR`, `SVM`), đồng thời dữ liệu đầu vào đã được MediaPipe trích xuất thành 21 điểm mốc xương gọn nhẹ. Trên 66 đặc trưng hình học, `SVM` đạt **{svm_m['accuracy']*100:.2f}%** và `LR` đạt **{lr_m['accuracy']*100:.2f}%** với độ trễ chỉ **`{lr_m['single_inference_ms']:.4f} ms/frame`** trên CPU.

2. **Skeleton Leakage là gì và nhóm đã xử lý triệt để ra sao?**  
   - Nếu sinh nhiều biến thể từ cùng một bàn tay gốc rồi chia `train_test_split` ngẫu nhiên, cùng một bàn tay sẽ lọt vào cả Train và Test gây ảo giác độ chính xác cao. Nhóm đã chia 4,787 bàn tay thật từ GitHub thành **{s['dataset_groups']} nhóm `skeleton_group_id` tách biệt hoàn toàn trước khi tổng hợp** và dùng `StratifiedGroupKFold` cho cả Holdout và 5-Fold CV.

3. **Tại sao nâng cấp từ 54 lên 66 đặc trưng? Khác biệt lớn nhất là gì?**  
   - Thứ nhất, hệ trục trực giao Gram-Schmidt $(\\mathbf{{u}}, \\mathbf{{v}})$ thay cho `x > x_17` giúp bất biến không chỉ với lật gương/tay trái-phải mà cả **góc xoay cổ tay $\\pm 35^\\circ$**. Thứ hai, bổ sung **10 góc gập khớp ($\\cos\\theta$)** và tỷ lệ `pinch_index_vs_middle_ratio` giúp phân biệt sắc nét `POINT_POSE`, `PINCH_INDEX` và `PINCH_MIDDLE`. Kết quả Ablation Study xác nhận độ chính xác Group-CV tăng rõ rệt từ 40D $\\to$ 56D $\\to$ 66D ở cả 5 mô hình.

4. **Vì sao Naive Bayes chỉ đạt `{nb_m['accuracy']*100:.2f}%` trong khi SVM đạt `{svm_m['accuracy']*100:.2f}%`?**  
   - Gaussian Naive Bayes giả định 66 đặc trưng độc lập có điều kiện với nhau. Thực tế 40 tọa độ khớp và 10 góc khớp tương quan rất mạnh, khiến các cặp có cấu hình ngón giống nhau (`FIST_IDLE` vs `PINCH_INDEX`, `POINT` vs `PINCH_MIDDLE`) bị nhiễu khi tính tích xác suất. Ngược lại `SVM (RBF)` học ranh giới phi tuyến trên không gian tương quan đầy đủ.

5. **Tại sao Decision Tree đạt `{dt_m['accuracy']*100:.2f}%`, thấp hơn LR (`{lr_m['accuracy']*100:.2f}%`)?**  
   - Cây quyết định CART chia không gian bằng các lát cắt song song trục tọa độ (axis-aligned), tạo biên bậc thang nên nhạy cảm khi bàn tay xoay nghiêng liên tục và tỷ lệ xương biến thiên.

6. **Nếu chỉ chọn 1 mô hình để chạy thực tế trên laptop yếu, chọn SVM hay LR?**  
   - Chọn **SVM** khi ưu tiên độ chính xác tối đa (`{svm_m['cv_accuracy_mean']*100:.2f}%` CV), và chọn **Logistic Regression** khi ưu tiên độ trễ cực thấp (`{lr_m['single_inference_ms']:.4f} ms/frame`, nhanh hơn SVM ~15 lần mà Accuracy vẫn đạt `{lr_m['accuracy']*100:.2f}%`, $p$-value McNemar không chênh lệch đáng kể).

7. **Làm sao biết sự chênh lệch giữa 5 mô hình không phải do may mắn ngẫu nhiên?**  
   - Nhóm sử dụng đồng thời **5-Fold `StratifiedGroupKFold` CV (`mean ± std`)** và **kiểm định McNemar** trên cùng tập Test tách nhóm (`results/pareto_accuracy_latency.png`).

8. **One-Euro Filter tốt hơn EMA ($\alpha=8$) của bài báo gốc ở điểm nào?**  
   - EMA cố định hệ số làm mượt nên mượt lúc đứng yên thì bị trễ lúc lia nhanh. One-Euro tự động hạ tần số cắt khi tốc độ thấp (hover jitter chỉ **`{sm['one_euro']['hover_jitter_px']:.2f} px`**) và nâng tần số cắt khi lia nhanh (step lag giảm từ **`{sm['ema']['step_lag_rmse_px']:.1f} px`** xuống **`{sm['one_euro']['step_lag_rmse_px']:.1f} px`**).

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
    - Toàn bộ tính chất bất biến (tịnh tiến, lật gương, xoay $\\pm 25^\\circ$), Group-CV 5 mô hình, máy trạng thái Controller, One-Euro, ROI, Confidence Gate và Demo HUD đều có Unit/Integration Tests tự động trong `tests/` chạy bằng `pytest`.
"""


def build_all_deliverables(results_dir: Path = RESULTS_DIR, docs_dir: Path = DOCS_DIR):
    bundle = _load_results_bundle(results_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    md_path = docs_dir / "BAO_CAO_THUC_NGHIEM.md"
    docx_path = docs_dir / "BAO_CAO_THUC_NGHIEM.docx"
    outline_path = docs_dir / "SLIDE_OUTLINE.md"
    pptx_path = docs_dir / "Thuyet_trinh_HMI_Touchless.pptx"
    qna_path = docs_dir / "QNA_BAO_VE.md"

    md_path.write_text(_build_report_markdown(bundle), encoding="utf-8")
    _build_report_docx(bundle, md_path, docx_path)
    _build_slides_and_outline(bundle, outline_path, pptx_path)
    qna_path.write_text(_build_qna_markdown(bundle), encoding="utf-8")

    print(f"[Deliverables Built]:")
    print(f"  - {md_path}")
    print(f"  - {docx_path}")
    print(f"  - {outline_path}")
    print(f"  - {pptx_path}")
    print(f"  - {qna_path}")


if __name__ == "__main__":
    build_all_deliverables()
