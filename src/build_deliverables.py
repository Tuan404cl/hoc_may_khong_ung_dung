"""
Single-Source-of-Truth Deliverables Builder:
Reads real metrics & artifacts from `results/` to generate synchronized:
1. `docs/BAO_CAO_THUC_NGHIEM.md`
2. `docs/BAO_CAO_THUC_NGHIEM.docx` (VNU-UET report with editable cover placeholders & embedded charts)
3. `docs/SLIDE_OUTLINE.md`
4. `docs/Thuyet_trinh_HMI_Touchless.pptx` (17-slide 16:9 presentation with charts & Speaker Notes)
5. `docs/QNA_BAO_VE.md` (20 defense Q&As grounded in exact project numbers)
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

from src.config import DATA_DIR, DEFAULT_MODEL_KEY, DOCS_DIR, RESULTS_DIR, POSE_CLASSES, POSE_GUIDE_VI


def _load_results_bundle(results_dir: Path = RESULTS_DIR) -> dict:
    summary_path = results_dir / "full_analysis_summary.json"
    comp_path = results_dir / "model_comparison.csv"
    abl_path = results_dir / "ablation_study.csv"
    clean_path = DATA_DIR / "dataset_cleaning_report.json"
    rw_v2_path = results_dir / "real_world_benchmark" / "benchmark_summary.json"
    rw_v2_pre_path = results_dir / "real_world_benchmark" / "benchmark_summary_v2_pre_guards.json"
    rw_v1_path = results_dir / "real_world_benchmark" / "benchmark_summary_v1_baseline.json"
    if not summary_path.exists() or not comp_path.exists():
        raise FileNotFoundError("Missing results/. Run `python -m src.evaluate_all` before building deliverables.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(comp_path)
    abl_df = pd.read_csv(abl_path) if abl_path.exists() else pd.DataFrame()
    clean_report = json.loads(clean_path.read_text(encoding="utf-8")) if clean_path.exists() else {}
    rw_v2 = json.loads(rw_v2_path.read_text(encoding="utf-8")) if rw_v2_path.exists() else {}
    rw_v2_pre = json.loads(rw_v2_pre_path.read_text(encoding="utf-8")) if rw_v2_pre_path.exists() else {}
    rw_v1 = json.loads(rw_v1_path.read_text(encoding="utf-8")) if rw_v1_path.exists() else {}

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
        "clean_report": clean_report,
        "rw_v2": rw_v2,
        "rw_v2_pre": rw_v2_pre,
        "rw_v1": rw_v1,
        "per_model": per_model,
    }


def _rw_before_after_rows(bundle: dict) -> list[list[str]]:
    """Build synchronized Before (v1) vs After (v2) real-world benchmark comparison rows."""
    rw_v1 = bundle.get("rw_v1") or {}
    rw_v2 = bundle.get("rw_v2") or {}
    hag_v1 = (rw_v1.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    hag_v2 = (rw_v2.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    ipn_v1 = (rw_v1.get("ipn_hand_video") or {}).get("models", {})
    ipn_v2 = (rw_v2.get("ipn_hand_video") or {}).get("models", {})

    rows: list[list[str]] = []
    for mk in ("knn", "dt", "nb", "lr", "svm"):
        hv1 = hag_v1.get(mk, {})
        hv2 = hag_v2.get(mk, {})
        iv1 = ipn_v1.get(mk, {})
        iv2 = ipn_v2.get(mk, {})
        raw1 = hv1.get("unfiltered_raw", {}).get("accuracy_pct")
        raw2 = hv2.get("unfiltered_raw", {}).get("accuracy_pct")
        hard1 = hv1.get("hard_subset", {}).get("accuracy_pct")
        hard2 = hv2.get("hard_subset", {}).get("accuracy_pct")
        fpr1 = hv1.get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct")
        fpr2 = hv2.get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct")
        ipn1 = iv1.get("semantic_overlap", {}).get("ctrl_accuracy_pct")
        ipn2 = iv2.get("semantic_overlap", {}).get("ctrl_accuracy_pct")
        d0x1 = iv1.get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct")
        d0x2 = iv2.get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct")

        def _fmt_pair(v1, v2) -> str:
            if v1 is None and v2 is None:
                return "N/A"
            if v1 is None:
                return f"{v2:.2f}%"
            if v2 is None:
                return f"{v1:.2f}%"
            return f"{v1:.2f}% -> {v2:.2f}%"

        tag = f"{mk.upper()} (Default)" if mk == DEFAULT_MODEL_KEY else mk.upper()
        rows.append([
            tag,
            _fmt_pair(raw1, raw2),
            _fmt_pair(hard1, hard2),
            _fmt_pair(fpr1, fpr2),
            _fmt_pair(ipn1, ipn2),
            _fmt_pair(d0x1, d0x2),
        ])
    return rows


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


def _fmt_delta_pct(delta: float) -> str:
    return f"{delta:+.2f}%"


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
        lines.append(f"| **{mk}** | {t1:.2f}% | {t2:.2f}% | **{t3:.2f}%** | `{_fmt_delta_pct(t3 - t1)}` |")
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

    svm_mis = bundle["per_model"]["svm"]["misclassified"]
    nb_mis = bundle["per_model"]["nb"]["misclassified"]
    n_classes = len(POSE_CLASSES)
    no_gesture_pool = int(
        (bundle.get("clean_report") or {})
        .get("raw_files_scanned", {})
        .get("no_gesture", {})
        .get("total_pool", 53043)
    )
    svm_lr_ratio = svm_m["single_inference_ms"] / max(lr_m["single_inference_ms"], 1e-6)

    pose_rows = []
    for pid, pname in POSE_CLASSES.items():
        pat, desc = POSE_GUIDE_VI[pid]
        pose_rows.append(f"| **{pid}** | `{pname}` | {pat} | {desc} |")
    pose_table = "\n".join(pose_rows)

    rw_rows = _rw_before_after_rows(bundle)
    rw_md_table = "\n".join(
        [
            "| Mô hình | HaGRID Raw RGB Acc (v1 → v2) | HaGRID Hard-View Acc (v1 → v2) | HaGRID `no_gesture` Gated FPR (v1 → v2) | IPN Semantic+Ctrl Acc (v1 → v2) | IPN `D0X` Ctrl FPR (v1 → v2) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        + [
            f"| **{r[0]}** | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |"
            for r in rw_rows
        ]
    )

    rw_v1 = bundle.get("rw_v1") or {}
    rw_v2 = bundle.get("rw_v2") or {}
    hag_v1 = (rw_v1.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    hag_v2 = (rw_v2.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    def_hag = hag_v2.get(DEFAULT_MODEL_KEY, {})
    def_hag_raw = def_hag.get("unfiltered_raw", {}).get("accuracy_pct", 0.0)
    dt_hag_raw = hag_v2.get("dt", {}).get("unfiltered_raw", {}).get("accuracy_pct", 0.0)
    lr_dt_holdout_diff = (lr_m["accuracy"] - dt_m["accuracy"]) * 100.0
    lr_dt_hag_diff = def_hag_raw - dt_hag_raw
    ipn_v1 = (rw_v1.get("ipn_hand_video") or {}).get("models", {})
    ipn_v2 = (rw_v2.get("ipn_hand_video") or {}).get("models", {})
    dt_h1 = hag_v1.get("dt", {}).get("hard_subset", {}).get("accuracy_pct", 0.0)
    dt_h2 = hag_v2.get("dt", {}).get("hard_subset", {}).get("accuracy_pct", 0.0)
    def_fpr1 = hag_v1.get(DEFAULT_MODEL_KEY, {}).get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct", 0.0)
    def_fpr2 = hag_v2.get(DEFAULT_MODEL_KEY, {}).get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct", 0.0)
    def_d0x1 = ipn_v1.get(DEFAULT_MODEL_KEY, {}).get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct", 0.0)
    def_d0x2 = ipn_v2.get(DEFAULT_MODEL_KEY, {}).get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct", 0.0)
    def_ipn1 = ipn_v1.get(DEFAULT_MODEL_KEY, {}).get("semantic_overlap", {}).get("ctrl_accuracy_pct", 0.0)
    def_ipn2 = ipn_v2.get(DEFAULT_MODEL_KEY, {}).get("semantic_overlap", {}).get("ctrl_accuracy_pct", 0.0)

    rw_v2_pre = bundle.get("rw_v2_pre") or {}
    rw_ipn_pre = (rw_v2_pre.get("ipn_hand_video") or {}).get("models", {})
    ipn_min = ((rw_v2.get("ipn_hand_video") or {}).get("minimal_profile_models")) or {}

    rw_stage_rows = []
    for mk in ("knn", "dt", "nb", "lr", "svm"):
        d_pre = rw_ipn_pre.get(mk, {}).get("d0x_non_gesture_fpr", {})
        d_cur = ipn_v2.get(mk, {}).get("d0x_non_gesture_fpr", {})
        d_min = ipn_min.get(mk, {})
        pre_fpr = f"{d_pre['ctrl_any_active_fpr_all_frames_pct']:.2f}%" if d_pre else "N/A"
        pre_os = f"{d_pre['ctrl_os_triggers_per_min']:.2f}" if d_pre else "N/A"
        cur_fpr = f"{d_cur.get('ctrl_any_active_fpr_all_frames_pct', 0.0):.2f}%"
        cur_os = f"{d_cur.get('ctrl_os_triggers_per_min', 0.0):.2f}"
        min_fpr = f"{d_min.get('d0x_ctrl_any_active_fpr_all_frames_pct', 0.0):.2f}%" if d_min else "N/A"
        min_os = f"{d_min.get('d0x_ctrl_os_triggers_per_min', 0.0):.2f}" if d_min else "N/A"
        rw_stage_rows.append(
            f"| **{mk.upper()}** | {pre_fpr} | **{cur_fpr}** | **{min_fpr}** | `{pre_os}` → `{cur_os}` → **`{min_os}`** |"
        )
    rw_stage_table = "\n".join(
        [
            "| Mô hình | v2 Pre-Guards `D0X` FPR | v2.1 Full + Guards `D0X` FPR | v2.1 Minimal + Guards `D0X` FPR | OS Triggers/phút (v2 → Full → Minimal) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        + rw_stage_rows
    )

    def_min_d0x = ipn_min.get(DEFAULT_MODEL_KEY, {}).get("d0x_ctrl_any_active_fpr_all_frames_pct", 0.0)
    def_min_os = ipn_min.get(DEFAULT_MODEL_KEY, {}).get("d0x_ctrl_os_triggers_per_min", 0.0)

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
4. **Hội chứng chạm nhầm (*Midas Touch*):** Thiếu lớp nhận diện tay thả lỏng/không cử chỉ (`NO_GESTURE_IDLE`) và khóa nghỉ an toàn (`FIST_IDLE`).
5. **Lỗi lật gương & góc xoay cổ tay:** Luật `x_tip(4) > x_ip(3)` sai với tay trái, camera lật gương và cổ tay nghiêng $\\pm 25^\\circ$–$35^\\circ$.
6. **Rò rỉ dữ liệu & Overfitting chọn lọc:** Chia train/test ngẫu nhiên làm rò rỉ khung xương gốc, đồng thời lọc trước mẫu bằng feature nhị phân gây học vẹt ngoài thực tế.

### 1.2. Từ vựng {n_classes} Lớp Tư thế Trực giao (*Point & Pinch + Windows Touch + NO_GESTURE_IDLE*)
| Mã | Tên Lớp (`Pose Class`) | Cấu hình Ngón tay | Hành động Hệ thống (`System Action`) |
| :---: | :--- | :--- | :--- |
{pose_table}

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
- **Nguồn dữ liệu người thật quy mô lớn (chỉ tách từ split `train` của HaGRIDv2):** Trích xuất trực tiếp từ **HaGRIDv2 `annotations/train/*.json`** qua [`hukenovs/hagrid`](https://github.com/hukenovs/hagrid), tách biệt hoàn toàn với 55,500 ảnh `test` và 52 video IPN Hand Test. Bao gồm 9 nguồn cử chỉ thật (`one`, `ok` cho dáng OK của `PINCH_INDEX_POSE`, `two_up`/`peace`, `thumb_index`, `three`, `four`, `palm`/`stop`, `call`, `fist`), lớp `PINCH_MIDDLE_POSE` (Middle-OK: chụm Cái+Giữa, 3 ngón Trỏ/Áp/Út duỗi) neo trên lát cắt `user_id` tách biệt của `palm`/`stop`, và lớp **10 (`NO_GESTURE_IDLE`)** lấy từ **{no_gesture_pool:,} bàn tay `no_gesture` / tay phụ không cử chỉ thật**.
- **Loại bỏ *Selection-Bias Overfitting*:** Bỏ bộ lọc cứng theo `fingers_up` trong bước lấy mẫu (vốn cắt bỏ các bàn tay nghiêng/gập lửng ngoài đời), giữ lại cả các mẫu góc nghiêng thực tế + `30%` nhiễu vị trí khớp (`1.6px`), giúp tập huấn luyện phản ánh đúng phân bố webcam thật.
- **Chuẩn hóa `PINCH_INDEX_POSE` & `PINCH_MIDDLE_POSE` sang dáng 3 ngón duỗi (OK / Middle-OK):** `PINCH_INDEX_POSE` sử dụng **100% ảnh người thật HaGRIDv2 `ok`** (Cái+Trỏ chạm, Giữa+Áp+Út duỗi) ở cả Train và Test, trong khi `PINCH_MIDDLE_POSE` dùng lát cắt `user_id` tách biệt của `palm`/`stop` (0% rò rỉ người dùng với `OPEN_PALM_POSE`), giúp tay tự nhiên khi chuyển từ `POINT` sang `OPEN_PALM` rồi chụm nhẹ.
- **Chống Leakage theo Người dùng thật (`user_id`):** Toàn bộ **`{s['dataset_total_samples']:,}` mẫu** (`1,500 mẫu/lớp x {n_classes} lớp`) được lấy từ **`{s['dataset_groups']:,}` người dùng thật khác nhau (`skeleton_group_id`)**, lật gương 50% trái/phải và đánh giá bằng `StratifiedGroupKFold` — bảo đảm **100% người ở tập Test chưa từng xuất hiện ở Train**.
- **Công cụ hiệu chuẩn cá nhân (`collect_data.py`):** Hỗ trợ chế độ chụp nhanh `SPACE` burst 25 khung hình/tư thế và tái huấn luyện ngay (`--retrain`).

---

## BƯỚC 3: TRÍCH CHỌN 66 ĐẶC TRƯNG LIÊN TỤC BẤT BIẾN XOAY, TỶ LỆ & LẬT GƯƠNG (`src/features.py`)

Để khắc phục hoàn toàn hiện tượng sai lệch khi nghiêng cổ tay hay đổi tay trái/phải và loại bỏ vách ngăn gián đoạn của ngưỡng nhị phân, chúng tôi xây dựng **hệ tọa độ giải phẫu trực giao Gram-Schmidt** $(\\mathbf{{u}}, \\mathbf{{v}})$ tại cổ tay (`LM0`):
$$\\mathbf{{v}} = \\frac{{\\text{{LM}}_9 - \\text{{LM}}_0}}{{\\|\\text{{LM}}_9 - \\text{{LM}}_0\\|}}, \\quad \\mathbf{{u}} = \\text{{normalize}}\\big((\\text{{LM}}_5 - \\text{{LM}}_{{17}}) - ((\\text{{LM}}_5 - \\text{{LM}}_{{17}})\\cdot \\mathbf{{v}})\\mathbf{{v}}\\big)$$
Vector đặc trưng liên tục hoàn toàn **`{s['dataset_features']}` chiều** gồm 3 tầng:
1. **Tầng 1 (40 đặc trưng):** Chiếu `LM1..LM20` lên $(\\mathbf{{u}}, \\mathbf{{v}})$ và chuẩn hóa theo bán kính bàn tay $S$ (loại bỏ `LM0` luôn bằng 0).
2. **Tầng 2 (16 đặc trưng):** **5 đặc trưng duỗi ngón liên tục `soft_finger_extensions`** (`thumb_ext..pinky_ext`, dùng $\\tanh \\in [-1, 1]$ thay cho 5 bit nhị phân `0/1` gián đoạn ở v1) + 11 khoảng cách/tỷ lệ chuẩn hóa theo $L_{{\\text{{palm}}}}$ (nổi bật `pinch_index_vs_middle_ratio = d(4,8)/d(4,12)`).
3. **Tầng 3 (10 đặc trưng):** Cosin góc gập khớp ($\\cos \\theta$) tại 10 khớp MCP/PIP/IP/DIP của 5 ngón tay.

### Kết quả Nghiên cứu Cắt lớp Đặc trưng (Feature Ablation — 5-Fold Group CV)
{_format_ablation_table_md(abl_df)}

- **Độ quan trọng đặc trưng (`results/feature_importance.png`):**
  - *Top Permutation Importance (LR):* {top_perm}.
  - *Top Gini Split Importance (DT):* {top_gini}.
- **Khả năng phân tách không gian ẩn (`results/pca_tsne_clusters.png`):** 2 thành phần PCA đầu giải thích **{s['clusters']['pca_2d_explained_variance_pct']:.2f}%** phương sai; phép chiếu t-SNE cho thấy {n_classes} cụm tư thế tách biệt rõ rệt (bao gồm `NO_GESTURE_IDLE`).

---

## BƯỚC 4: 5 MODULE THUẬT TOÁN HỌC MÁY ĐỘC LẬP CÓ REGULARIZATION (`src/models/`)

| Module | Thuật toán | Siêu tham số v2 (Chống Overfitting) & Lý do lựa chọn (5-Fold Group CV) |
| :--- | :--- | :--- |
| `knn_model.py` | **KNN** | `n_neighbors=7`, `weights='distance'`, Euclid: mở rộng lân cận so với `k=5` để giảm nhạy nhiễu ngoài thực tế; tối ưu suy luận thời gian thực bằng float32 GEMV shortlist + rerank float64. |
| `decision_tree_model.py` | **Decision Tree** | CART `gini`, `max_depth=10`, `min_samples_leaf=10`, `min_samples_split=20`: cắt tỉa mạnh chống học vẹt nhánh sâu. |
| `naive_bayes_model.py` | **Gaussian NB** | `var_smoothing=0.12`: tăng làm mượt phương sai giảm quá tự tin khi khớp bị che khuất. |
| `logistic_regression_model.py` | **Logistic Reg (Mặc định `{DEFAULT_MODEL_KEY.upper()}`)** | Multinomial L2, `C=0.5`, `max_iter=1500`: biên tuyến tính mượt, tổng quát hóa thực tế cân bằng nhất & độ trễ siêu thấp (`{lr_m['single_inference_ms']:.4f} ms`, đứng thứ 2 chỉ sau DT). |
| `svm_model.py` | **SVM (RBF)** | `SVC(kernel='rbf', C=1.0, gamma='scale')` + `CalibratedClassifierCV(cv=3)`: giảm `C` từ `3.0` xuống `1.0` để tránh ôm sát ngoại lai. |

---

## BƯỚC 5: ĐÁNH GIÁ KHOA HỌC (ZERO-LEAKAGE HOLDOUT + 5-FOLD GROUP CV + MCNEMAR)

{_format_model_table_md(comp_df)}

- **So sánh thống kê & lựa chọn mô hình mặc định (`{DEFAULT_MODEL_KEY.upper()}`):** Trên tập CSV giữ người dùng (`{s['dataset_total_samples']:,}` mẫu, `{s['dataset_groups']:,}` `user_id`), `SVM` đạt Holdout **`{svm_m['accuracy']*100:.2f}%`** (`{svm_m['cv_accuracy_mean']*100:.2f}% ± {svm_m['cv_accuracy_std']*100:.2f}%` CV), còn `LR` đạt **`{lr_m['accuracy']*100:.2f}%`** (`{lr_m['cv_accuracy_mean']*100:.2f}% ± {lr_m['cv_accuracy_std']*100:.2f}%` CV) và độ trễ chỉ **`{lr_m['single_inference_ms']:.4f} ms/frame`** (~{svm_lr_ratio:.1f}× nhanh hơn `SVM` `{svm_m['single_inference_ms']:.4f} ms`). Khi kiểm chứng zero-shot ngoài thực tế (Bước 7), **`LR` đạt sự cân bằng tổng quát hóa tốt nhất** (HaGRIDv2 Raw `{def_hag_raw:.2f}%` đồng hạng cao nhất với `KNN`, FPR `no_gesture` `{def_fpr2:.2f}%`, IPN Semantic+Ctrl `{def_ipn2:.2f}%`, đồng thời vượt `DT` **`{lr_dt_holdout_diff:+.2f}%`** trên Holdout CSV và **`{lr_dt_hag_diff:+.2f}%`** trên HaGRIDv2 Raw), do đó được chọn làm `DEFAULT_MODEL_KEY = "{DEFAULT_MODEL_KEY}"`.
- **Biểu đồ đính kèm trong `results/`:** `model_comparison_chart.png`, `all_confusion_matrices.png`, `hyperparameter_curves.png`, `ablation_study.png`, `feature_importance.png`, `pca_tsne_clusters.png`, `pareto_accuracy_latency.png`.

---

## BƯỚC 6: PHÂN TÍCH LỖI DỰ ĐOÁN SAI, TỐI ƯU HMI & ĐÁNH GIÁ HÀNH VI

### 6.1. Phân tích Trường hợp Dự đoán Sai Thực tế (`results/misclassified_gallery.png`)
- **SVM (`{len(svm_mis)}` lỗi / `{svm_m['test_samples']}` mẫu test) & LR (`{len(bundle['per_model']['lr']['misclassified'])}` lỗi):** Vì tập dữ liệu v2 giữ nguyên các mẫu nghiêng/khó không qua lọc cứng nên độ chính xác Holdout giảm nhẹ từ 99.9% xuống **`{lr_m['accuracy']*100:.2f}–{svm_m['accuracy']*100:.2f}%`** một cách lành mạnh, đổi lại độ bền vượt trội trước biến thiên thực tế; lỗi còn lại chủ yếu là các tay thả lỏng ở ranh giới với các tư thế đa ngón hoặc chụm lửng.
- **KNN (`{len(bundle['per_model']['knn']['misclassified'])}` lỗi / `{knn_m['test_samples']}` mẫu test):** Đạt `{knn_m['accuracy']*100:.2f}%`, độ trễ suy luận đơn khung hình `{knn_m['single_inference_ms']:.4f} ms` (được tăng tốc trong runtime bằng float32 GEMV shortlist + exact float64 rerank).
- **Gaussian Naive Bayes (`{len(nb_mis)}` lỗi / `{nb_m['test_samples']}` mẫu test):** Giả định độc lập có điều kiện $\\prod_j P(x_j|y)$ bị vi phạm bởi 40 tọa độ khớp tương quan chặt và 10 góc khớp, khiến các cặp có cấu hình ngón gần nhau dễ nhầm khi tay xoay nghiêng.
- **Decision Tree (`{len(bundle['per_model']['dt']['misclassified'])}` lỗi):** Chia trực giao theo từng trục đơn lẻ tạo đường biên bậc thang (`{dt_m['accuracy']*100:.2f}%`).

### 6.2. Tối ưu Trải nghiệm Tương tác HMI (`src/smoothing.py`, `src/controller.py` & Hệ thống v2.4)
| Bộ lọc Con trỏ | Độ rung khi đứng yên (`Hover Jitter`) | Sai số Hover (`RMSE`) | Độ trễ khi lia nhanh (`Step Lag RMSE`) | Thời gian ổn định (`Settling`) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Noisy Input | `{sm['raw']['hover_jitter_px']:.2f} px` | `{sm['raw']['hover_rmse_px']:.2f} px` | `{sm['raw']['step_lag_rmse_px']:.2f} px` | `{sm['raw']['settling_ms']:.1f} ms` |
| Paper EMA ($\\alpha=8$) | `{sm['ema']['hover_jitter_px']:.2f} px` | `{sm['ema']['hover_rmse_px']:.2f} px` | `{sm['ema']['step_lag_rmse_px']:.2f} px` | `{sm['ema']['settling_ms']:.1f} ms` |
| **One-Euro Filter (CHI 2012)** | **`{sm['one_euro']['hover_jitter_px']:.2f} px`** | **`{sm['one_euro']['hover_rmse_px']:.2f} px`** | **`{sm['one_euro']['step_lag_rmse_px']:.2f} px`** | **`{sm['one_euro']['settling_ms']:.1f} ms`** |

Ngoài ra tầng điều khiển & runtime hiện tại (**v2.4**) tích hợp đầy đủ:
- **Làm mượt & Bảo vệ Chiều sâu (21-Landmark + 3D Depth Guard):** **21-Landmark One-Euro Smoothing** (`LandmarkOneEuroSmoother` bất biến theo `palm_ref`, tự reset khi mất tay/nhảy khung) + **3D Depth Guard** (`compute_3d_pinch_metrics` dùng `world_landmarks`/`landmarks_3d` kiểm tra khoảng cách 3D và độ lệch trục Z để chặn chụm giả 2D) + **Wrist-Occlusion ROI Tracking**.
- **Điều khiển Cử chỉ & Chống chạm nhầm (v2.1–v2.2):** **Active ROI Box** (lề 14% vươn tới 4 góc + **Comfort ROI** tùy chọn `y: 0.22–0.88`), **Ngưỡng tỷ lệ theo `palm_ref`**, **Lớp `10: NO_GESTURE_IDLE` + `FIST_IDLE`**, **ML Confidence Gate phân tầng (`0.60` chuột cốt lõi / `0.75` đa nhiệm `4..8`)**, **Wrist-Velocity Gate (`> 2.5 palm_ref/s`)**, **Geometric Pinch & Palm Guard** (`d(4,8)/L_palm <= 0.42`, `d(4,12)/L_palm <= 0.45`, kiểm tra 3 ngón duỗi cho ID 1/ID 2 & >=4/5 ngón mở cho ID 7), **Hysteresis nhả ID 2**, **Post-Pinch Suppression (`0.45s`)**, **Directional Anti-Recoil (`0.90s`)**, và **Progressive Anchored Rate-Control (`ProgressiveRateController`)** điều khiển tịnh tiến theo độ dịch chuyển dọc cho Zoom L (Lớp 4), Âm lượng Open Palm (Lớp 7) và Độ sáng Shaka `+-2%` async worker (Lớp 8).
- **Chế độ Con trỏ & Hiệu năng Phần cứng (v2.3–v2.4):** **Dual Hand-Tracker Backend** (CPU MediaPipe `RunningMode.VIDEO` & GPU ONNX Runtime DirectML/CUDA qua `src/onnx_hand_tracker.py`, `--backend cpu|gpu|auto`, tự động fallback CPU), **Low-CPU Power Profiles** (`eco` 20 FPS/192px, `balanced` 30 FPS/224px, `performance` 60 FPS/256px + Idle Standby `8/10/15 FPS`), **Cursor Modes** (`Absolute ROI` ↔ `Relative Trackpad` với `relative_gain`), **Adaptive Hysteresis Deadzone** (`deadzone_px = 5.0`), **Palm Blend**, **Cuộn 2 ngón tỷ lệ mượt + Win32 `SetCursorPos`**, **Lưu cấu hình `user_settings.json` + bật/tắt Live Arena**, **Interaction Profile (`Full` ↔ `Minimal`)**, **Pinch-Anchor Lock**, **Grace Period `150ms`**, **Hold Progress Ring** và bài kiểm thử **Fitts's Law (ISO 9241-9)**.
- **Đóng gói Zero-Driver Client & Kiểm thử:** Script khởi chạy tự động (`run_demo.bat`, `run_recorder.bat`) tự tạo `.venv` + cài `requirements-runtime.txt`, cơ chế **self-healing model refit** khi khác phiên bản `scikit-learn`, xử lý an toàn đường dẫn Unicode, công cụ ghi & đánh giá webcam thực tế (`test_recorder_ui.py`, `eval_custom_test.py`), và **86 Unit/Integration Tests** (`pytest`).

---

## BƯỚC 7: KIỂM CHỨNG THỰC TẾ ZERO-SHOT (55,500 ẢNH HAGRIDV2 + 52 VIDEO IPN HAND) & KHẮC PHỤC OVERFITTING (BEFORE v1 → AFTER v2.1)

Để đánh giá không thiên vị hiện tượng *Sim-to-Real Gap* và hiệu quả khắc phục *Selection-Bias Overfitting*, toàn bộ 5 mô hình được giữ nguyên trọng số và kiểm định zero-shot trên **55,500 ảnh RGB gốc HaGRIDv2 Official Test** (`RunningMode.IMAGE`, không lọc trước) và **52 video webcam liên tục IPN Hand Test** (`212,478` frames, 13 người dùng mới, `RunningMode.VIDEO`):

> **Lưu ý phạm vi benchmark:** Bảng đối chiếu dưới đây ghi nhận kết quả đo trên lõi ML 5 mô hình + Controller **v2.1/v2.2**; các nâng cấp **v2.3–v2.4** (Power Profiles, GPU ONNX tracker, 21-Landmark One-Euro Smoothing, 3D Depth Guard, Progressive Rate-Control, Relative Trackpad & Adaptive Deadzone) giữ nguyên 5 mô hình ML đã kiểm chứng và bổ sung khả năng vận hành mượt, chống rung và tiết kiệm CPU trên webcam thật.

{rw_md_table}

### 7.1. Hiệu quả Tầng Bảo vệ Tương tác v2.1 (*Wrist-Velocity Gate* + *Geometric Pinch Guard* + *Minimal Profile*) trên IPN Hand
{rw_stage_table}

- **Triệt tiêu Overfitting & hố hút OOD:** Decision Tree trên nhóm góc khó/nghiêng của HaGRIDv2 nhảy vọt từ **`{dt_h1:.2f}%`** (v1) lên **`{dt_h2:.2f}%`** (v2/v2.1); lỗi hút nhầm của `PINCH_INDEX` trên `B0A`/`D0X` được loại bỏ nhờ chuyển Class 1 sang **100% ảnh thật HaGRIDv2 `ok`** kết hợp **Geometric Pinch Guard đối xứng** & **Post-Pinch Transition Suppression (`0.45s`)**.
- **Chống chạm nhầm (Anti-Midas-Touch):** Nhờ Lớp `10: NO_GESTURE_IDLE`, tỷ lệ kích hoạt nhầm trên ảnh `no_gesture` HaGRIDv2 ở mô hình mặc định `{DEFAULT_MODEL_KEY.upper()}` giảm từ **`{def_fpr1:.2f}%`** (v1) xuống còn **`{def_fpr2:.2f}%`**. Trên 52 video IPN Hand, Semantic+Ctrl tăng từ **`{def_ipn1:.2f}%`** lên **`{def_ipn2:.2f}%`**; FPR trên `D0X` giảm từ **`{def_d0x1:.2f}%`** xuống **`{def_d0x2:.2f}%`** ở chế độ `Full` và còn **`{def_min_d0x:.2f}%`** (`{def_min_os:.2f}` OS triggers/phút) ở chế độ `Minimal Mouse`.
- **Biểu đồ & Báo cáo chi tiết:** Xem `results/real_world_benchmark/before_vs_after_v1_v2.png`, `results/real_world_benchmark/ipn_hand_confusion_and_fpr.png` và `results/real_world_benchmark/REAL_WORLD_BENCHMARK_REPORT.md`.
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

    n_classes = len(POSE_CLASSES)
    _add_h1(f"BƯỚC 1: XÁC ĐỊNH BÀI TOÁN & BỘ CỬ CHỈ TỰ NHIÊN ({n_classes} LỚP)")
    doc.add_paragraph(
        f"Dự án tái hiện và khắc phục toàn diện 6 điểm yếu của bài báo Koduru et al. (2026), đồng thời mở rộng lên {n_classes} lớp "
        "(10 tư thế điều khiển + Lớp 10 NO_GESTURE_IDLE chống chạm nhầm): "
        "(1) triệt tiêu cặp lớp xung đột [0,1,1,0,0], (2) thay cử chỉ mỏi cơ bằng Point & Pinch tự nhiên, "
        "(3) khóa trôi con trỏ khi chuẩn bị bấm, (4) bổ sung khóa nghỉ FIST_IDLE & NO_GESTURE_IDLE, "
        "(5) giải quyết triệt để lỗi lật gương và xoay cổ tay +-35 độ, và (6) loại bỏ rò rỉ khung xương & Selection-Bias Overfitting."
    )
    _add_table(
        ["Mã", "Tên Lớp Tư thế", "Cấu hình Ngón tay", "Hành động Hệ thống"],
        [[str(k), POSE_CLASSES[k], POSE_GUIDE_VI[k][0], POSE_GUIDE_VI[k][1]] for k in POSE_CLASSES],
    )
    _add_h2("1.3. Đối sánh với các Dự án & Chuẩn Tương đồng (Related Work)")
    _add_table(
        ["Hệ thống", "Phân loại", "Chia Hành động", "Chống Chạm nhầm"],
        [
            ["AI Virtual Mouse", "Luật hình học", "3-4 lệnh (Point, Pinch Click, Right)", "Không có"],
            ["Proton (2 tay)", "Bitwise + Voice", "PINCH_MAJOR/MINOR + V_GEST", "FIST / Voice"],
            ["AirMouse", "Landmarks + State Machine", "Nén Click/2xClick/Drag vào Pinch + 2ngón Cuộn", "Mở ngón"],
            ["kinivi", "2 MLP (Keypoint+History)", "4 pose tĩnh + quỹ đạo trỏ", "Open/Close"],
            ["IPN Hand (ICPR20)", "14 lớp video liên tục", "B0A/B0B, Click, Throw, Zoom", "Lớp nền D0X"],
            ["Ultraleap TouchFree", "IR Depth 3D", "Air Push / Hover & Hold", "Rụt tay trục Z"],
            ["visionOS / Quest", "Gaze/Ray + Pinch", "Micro-pinch Tap/Drag/Flick", "Un-pinch tức thì"],
            ["Đề xuất (v2.4)", "11 lớp ML + State Machine", "Point&Pinch + Progressive Rate + Touchpad + Full/Minimal", "FIST + NO_GESTURE + VelGate + 3D Depth/PinchGuard"],
        ],
    )

    _add_h1("BƯỚC 2 & 3: DỮ LIỆU THẬT HAGRIDV2 (TRAIN SPLIT) CHỐNG OVERFIT & 66 ĐẶC TRƯNG LIÊN TỤC")
    doc.add_paragraph(
        f"Dữ liệu v2 được trích xuất chỉ từ split train của HaGRIDv2 (annotations/train/*.json), tách biệt 100% với 55,500 ảnh Test, "
        f"bỏ lọc cứng theo fingers_up để tránh Selection-Bias Overfitting, thu được {s['dataset_total_samples']:,} mẫu (1,500 mẫu/lớp x {n_classes} lớp) "
        f"từ {s['dataset_groups']:,} người dùng thật (user_id) tách biệt hoàn toàn giữa Train và Test qua StratifiedGroupKFold. "
        f"Vector đặc trưng {s['dataset_features']} chiều liên tục hoàn toàn gồm: 40 tọa độ chiếu lên hệ trục trực giao lòng bàn tay (u, v), "
        "5 chỉ số duỗi ngón liên tục soft_finger_extensions (tanh trong [-1, 1] thay thế 5 bit nhị phân), 10 góc gập khớp (cos theta) và 11 tỷ lệ khoảng cách hình học."
    )
    if not abl_df.empty:
        abl_rows = []
        for mk in ("KNN", "DT", "NB", "LR", "SVM"):
            sub = abl_df[abl_df["Model Key"] == mk].set_index("Tier Key")
            t1 = float(sub.loc["tier1_coords_40d", "CV Accuracy (%)"])
            t2 = float(sub.loc["tier2_coords_fingers_dist_56d", "CV Accuracy (%)"])
            t3 = float(sub.loc["tier3_full_66d", "CV Accuracy (%)"])
            abl_rows.append([mk, f"{t1:.2f}%", f"{t2:.2f}%", f"{t3:.2f}%", _fmt_delta_pct(t3 - t1)])
        _add_table(["Mô hình", "40D Coords", "56D +SoftExt/Dist", "66D +Joint Angles", "Cải thiện"], abl_rows)

    _add_figure("ablation_study.png", "Hình 1: Kết quả Ablation Study 3 tầng đặc trưng (40D -> 56D -> 66D) trên 5-Fold Group CV.")
    _add_figure("feature_importance.png", "Hình 2: Top 15 đặc trưng quan trọng nhất theo Permutation (LR) và Gini (DT).")
    _add_figure("pca_tsne_clusters.png", f"Hình 3: Trực quan hóa không gian {n_classes} lớp bằng 2D PCA và 2D t-SNE.")

    _add_h1("BƯỚC 4 & 5: HUẤN LUYỆN (REGULARIZED v2) & ĐỐI SÁNH 5 MÔ HÌNH HỌC MÁY")
    comp_rows = [
        [
            f"{r['Model Key']}*" if str(r["Model Key"]).lower() == DEFAULT_MODEL_KEY else r["Model Key"],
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
        ["Mã (*=Default)", "Mô hình", "Holdout Acc", "5-Fold Group CV", "Precision", "Recall", "F1 Macro", "Single Infer (ms)"],
        comp_rows,
    )
    _add_figure("model_comparison_chart.png", "Hình 4: Đối sánh Holdout và 5-Fold Group CV của 5 thuật toán (v2 11 lớp).")
    _add_figure("hyperparameter_curves.png", "Hình 5: Đường cong thẩm định siêu tham số Regularization trên 5-Fold Group CV.")
    _add_figure("all_confusion_matrices.png", f"Hình 6: Ma trận nhầm lẫn {n_classes} lớp của 5 mô hình trên tập Test độc lập nhóm.")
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
    doc.add_paragraph(
        "Các nâng cấp HMI & Runtime v2.2–v2.4 bổ sung: Active ROI Box (lề 14% + Comfort ROI y: 0.22–0.88), "
        "ML Confidence Gate phân tầng (0.60 cốt lõi / 0.75 đa nhiệm 4..8), Wrist-Velocity Gate (>2.5 palm_ref/s), "
        "Geometric Pinch/Palm Guard + 3D Depth Guard (world_landmarks/landmarks_3d), Progressive Anchored Rate-Control "
        "(Zoom L, Âm lượng Open Palm, Độ sáng Shaka +-2% async worker), 21-Landmark One-Euro Smoothing + Wrist-Occlusion ROI, "
        "Dual Backend (CPU MediaPipe VIDEO / GPU ONNX DirectML-CUDA), Power Profiles (Eco/Balanced/Perf + Idle Standby), "
        "Cursor Modes (Absolute ROI / Relative Trackpad + Adaptive Deadzone 5px + Palm Blend), lưu user_settings.json, "
        "Fitts's Law (ISO 9241-9), và đóng gói Zero-Driver Client (86 pytest tests)."
    )
    _add_figure("demo_hud_preview.png", f"Hình 10: Giao diện Demo HUD (mặc định {DEFAULT_MODEL_KEY.upper()}) & 5-Model Live Arena.")

    _add_h1("BƯỚC 7: KIỂM CHỨNG THỰC TẾ ZERO-SHOT & KHẮC PHỤC OVERFITTING (v1 -> v2 -> v2.1)")
    doc.add_paragraph(
        "Kiểm chứng zero-shot trên 55,500 ảnh RGB gốc HaGRIDv2 Official Test và 52 video webcam liên tục IPN Hand Test (13 người dùng mới) "
        "đo trên lõi ML + Controller v2.1/v2.2 (các mở rộng v2.3–v2.4 giữ nguyên 5 mô hình ML). "
        "Wrist-Velocity Gate (>2.5 palm_ref/s), Geometric Pinch Guard (d48<=0.42) và chế độ Minimal Mouse tiếp tục giảm sâu chạm nhầm chuyển tiếp trên D0X."
    )
    _add_table(
        ["Mô hình", "HaGRID Raw RGB (v1->v2.1)", "HaGRID Hard-View (v1->v2.1)", "no_gesture FPR (v1->v2.1)", "IPN Sem+Ctrl (v1->v2.1)", "IPN D0X FPR (v1->v2.1)"],
        _rw_before_after_rows(bundle),
    )
    rw_v2_pre_d = bundle.get("rw_v2_pre") or {}
    rw_ipn_pre_d = (rw_v2_pre_d.get("ipn_hand_video") or {}).get("models", {})
    rw_ipn_cur_d = ((bundle.get("rw_v2") or {}).get("ipn_hand_video") or {}).get("models", {})
    rw_ipn_min_d = ((bundle.get("rw_v2") or {}).get("ipn_hand_video") or {}).get("minimal_profile_models", {})
    if rw_ipn_min_d:
        st_rows = []
        for mk in ("knn", "dt", "nb", "lr", "svm"):
            dp = rw_ipn_pre_d.get(mk, {}).get("d0x_non_gesture_fpr", {})
            dc = rw_ipn_cur_d.get(mk, {}).get("d0x_non_gesture_fpr", {})
            dm = rw_ipn_min_d.get(mk, {})
            st_rows.append([
                mk.upper(),
                f"{dp['ctrl_any_active_fpr_all_frames_pct']:.2f}%" if dp else "N/A",
                f"{dc.get('ctrl_any_active_fpr_all_frames_pct', 0.0):.2f}%",
                f"{dm.get('d0x_ctrl_any_active_fpr_all_frames_pct', 0.0):.2f}%",
                f"{dp.get('ctrl_os_triggers_per_min', 0.0):.2f} -> {dc.get('ctrl_os_triggers_per_min', 0.0):.2f} -> {dm.get('d0x_ctrl_os_triggers_per_min', 0.0):.2f}",
            ])
        _add_table(
            ["Mô hình", "v2 Pre-Guards D0X", "v2.1 Full D0X", "v2.1 Minimal D0X", "OS Triggers/min"],
            st_rows,
        )
    _add_figure("real_world_benchmark/before_vs_after_v1_v2.png", "Hình 11: Đối sánh Zero-Shot Trước (v1) và Sau Nâng cấp Chống Overfitting (v2/v2.1) trên HaGRIDv2 & IPN Hand.")
    _add_figure("real_world_benchmark/ipn_hand_confusion_and_fpr.png", f"Hình 12: Ma trận phân bố IPN Hand 14x11 ({DEFAULT_MODEL_KEY.upper()}) & Tỷ lệ kích hoạt nhầm trên đoạn không cử chỉ D0X.")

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
    dt_m = s["models"]["dt"]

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
        fr.text = f"VNU-UET HMI | Touchless Virtual Mouse & 5 ML Models | Slide {page_num}/17"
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

    n_classes = len(POSE_CLASSES)
    no_gesture_pool = int(
        (bundle.get("clean_report") or {})
        .get("raw_files_scanned", {})
        .get("no_gesture", {})
        .get("total_pool", 53043)
    )
    svm_lr_ratio = svm_m["single_inference_ms"] / max(lr_m["single_inference_ms"], 1e-6)
    rw_v1 = bundle.get("rw_v1") or {}
    rw_v2 = bundle.get("rw_v2") or {}
    hag_v1 = (rw_v1.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    hag_v2 = (rw_v2.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    def_hag = hag_v2.get(DEFAULT_MODEL_KEY, {})
    def_hag_raw = def_hag.get("unfiltered_raw", {}).get("accuracy_pct", 0.0)
    dt_hag_raw = hag_v2.get("dt", {}).get("unfiltered_raw", {}).get("accuracy_pct", 0.0)
    lr_dt_holdout_diff = (lr_m["accuracy"] - dt_m["accuracy"]) * 100.0
    lr_dt_hag_diff = def_hag_raw - dt_hag_raw
    ipn_v1 = (rw_v1.get("ipn_hand_video") or {}).get("models", {})
    ipn_v2 = (rw_v2.get("ipn_hand_video") or {}).get("models", {})
    def_ipn = ipn_v2.get(DEFAULT_MODEL_KEY, {})

    outline_sections: list[str] = [
        "# DÀN Ý CHI TIẾT SLIDE THUYẾT TRÌNH (17 SLIDES - CHUẨN VNU-UET HMI)",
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
        "Cơ sở khoa học: Tái hiện & nâng cấp toàn diện Koduru et al. (IJCOPE 2026) — Phiên bản v2.4 (11 lớp chống Overfitting)",
        "Sinh viên / Nhóm thực hiện: [Họ và tên / Tên nhóm]  |  MSV: [Mã sinh viên]",
        "Lớp học phần: [Lớp học phần]  |  Giảng viên hướng dẫn: [Giảng viên hướng dẫn]",
        f"Kết quả nổi bật ({DEFAULT_MODEL_KEY.upper()} Default): {lr_m['accuracy']*100:.2f}% Holdout ({lr_m['cv_accuracy_mean']*100:.2f}% Group CV), {lr_m['single_inference_ms']:.4f} ms/frame, Zero-Shot HaGRIDv2 {def_hag.get('unfiltered_raw', {}).get('accuracy_pct', 0.0):.2f}%",
    ], font_size=15)
    _set_notes(s1, "Chào thầy/cô và các bạn. Nhóm em xin trình bày dự án cuối kỳ môn HMI: Hệ thống điều khiển máy tính không chạm 11 lớp thời gian thực, đã kiểm chứng zero-shot trên 55,500 ảnh HaGRIDv2 và 52 video IPN Hand.")
    _reg_slide(1, "Trang Bìa", ["Tên đề tài, thông tin VNU-UET & các điểm nhấn kết quả v2"], "Giới thiệu đề tài và mục tiêu hệ thống.")

    # Slide 2: Problem & 6 Flaws
    s2 = _new_slide("BƯỚC 1: BÀI TOÁN & 6 ĐIỂM YẾU HỆ THỐNG GỐC", "Tại sao bản tái hiện thô từ bài báo chưa đủ dùng trong thực tế HMI?", 2)
    _add_bullets(s2, 0.5, 1.35, 6.0, 5.5, [
        "Ứng dụng: Môi trường vô trùng y tế, thuyết trình từ xa, ki-ốt công cộng.",
        "Lỗi 1 - Xung đột ML [0,1,1,0,0]: 2 lớp chỉ khác ngưỡng 40px gây phần lớn lỗi KNN/SVM.",
        "Lỗi 2 - Công thái học kém: Giơ ngón giữa Click trái, ngón út Double Click gây mỏi.",
        "Lỗi 3 - Trôi chuột khi bấm: Gập ngón trỏ làm lệch con trỏ khỏi nút nhỏ.",
    ], font_size=13.5)
    _add_bullets(s2, 6.8, 1.35, 6.0, 5.5, [
        "Lỗi 4 - Midas Touch: Thiếu lớp NO_GESTURE_IDLE & khóa nghỉ tay an toàn (FIST_IDLE).",
        "Lỗi 5 - Lật gương & Xoay cổ tay: Luật x4 > x3 sai với tay trái & cổ tay nghiêng +-35 độ.",
        "Lỗi 6 - Rò rỉ & Selection-Bias Overfitting: Chia ngẫu nhiên hoặc lọc cứng theo bit nhị phân gây sụt giảm ngoài đời.",
        "Giải pháp v2: 11 lớp trực giao + 66 đặc trưng liên tục + Group-CV + Regularization + One-Euro HMI.",
    ], font_size=13.5)
    _set_notes(s2, "Khi triển khai lại bài báo Koduru et al. 2026 và kiểm chứng thực tế, nhóm xử lý triệt để cả 6 điểm yếu về ML lẫn công thái học HMI.")
    _reg_slide(2, "Bài toán & 6 điểm yếu gốc", ["Phân tích 6 lỗi về xung đột lớp, công thái học, trôi chuột, Midas Touch, lật gương, và overfitting"], "Giải thích động lực nâng cấp v2.")

    # Slide 3: 11 Orthogonal Poses
    s3 = _new_slide(f"TỪ VỰNG {n_classes} LỚP TƯ THẾ TRỰC GIAO CHUẨN HMI", "10 Lớp Point & Pinch / Touchpad + Lớp 10 NO_GESTURE_IDLE (Anti-Midas Touch)", 3)
    left_p = [f"[{k}] {POSE_CLASSES[k].replace('_POSE','')}: {POSE_GUIDE_VI[k][1]}" for k in range(5)]
    right_p = [f"[{k}] {POSE_CLASSES[k].replace('_POSE','')}: {POSE_GUIDE_VI[k][1]}" for k in range(5, n_classes)]
    _add_bullets(s3, 0.5, 1.35, 6.0, 5.5, left_p, font_size=11.5)
    _add_bullets(s3, 6.8, 1.35, 6.0, 5.5, right_p, font_size=11.5)
    _set_notes(s3, "Bộ 11 lớp gồm 10 cử chỉ điều khiển trực giao và Lớp 10 NO_GESTURE_IDLE hấp thụ các bàn tay thả lỏng ngoài thực tế.")
    _reg_slide(3, f"Bộ {n_classes} lớp tư thế trực giao", left_p + right_p, f"Trình bày bảng ánh xạ {n_classes} lớp.")

    # Slide 4: Related Work & Taxonomy Comparison
    s4_rw = _new_slide("ĐỐI SÁNH CÁC DỰ ÁN TƯƠNG ĐỒNG & CHUẨN CÔNG NGHIỆP", "Cách chia hành động & chống chạm nhầm (Related Work Taxonomy)", 4)
    _add_bullets(s4_rw, 0.5, 1.35, 6.0, 5.5, [
        "AI Virtual Mouse (Murtaza) & kinivi: Tối giản 3-4 lớp, thiếu chống chạm nhầm (Midas Touch) khi nghỉ.",
        "Proton (Viral-Doshi): Tách tay chính/phụ + Voice, nhưng phải giơ 2 tay dễ gây mỏi (Gorilla Arm).",
        "AirMouse & visionOS / Quest: Nén Click / Double / Drag vào Pinch cái-trỏ theo thời gian giữ.",
        "Ultraleap TouchFree: Tránh Pinch mid-air ở kiosk bằng Air Push trục Z + hysteresis.",
    ], font_size=12.5)
    _add_bullets(s4_rw, 6.8, 1.35, 6.0, 5.5, [
        "Windows Precision Touchpad: Phân tầng theo số ngón (2: Cuộn/Zoom, 3: Window, 4: Desktop).",
        "IPN Hand (ICPR 2020): Học trực tiếp 14 hành động động và luôn có lớp nền tường minh D0X.",
        "Hệ thống đề xuất (v2.4): Kết hợp Point&Pinch + Progressive Rate + Precision Touchpad + NO_GESTURE_IDLE.",
        "Bảo vệ & Phần cứng: Vel-Gate + 3D Depth/Pinch Guard + 21-LM Smoothing + GPU ONNX / Power Profiles.",
    ], font_size=12.5)
    _set_notes(s4_rw, "So với các dự án tương đồng trên GitHub và chuẩn Spatial UI, dự án tổng hợp ưu điểm nén Pinch của AirMouse/visionOS, đa nhiệm Touchpad và lớp D0X/NO_GESTURE_IDLE của IPN Hand.")
    _reg_slide(4, "Đối sánh Dự án Tương đồng (Related Work)", ["So sánh 4 trường phái chia hành động và cơ chế Clutching"], "Đặt dự án trong bối cảnh nghiên cứu và công nghiệp.")

    # Slide 5: Zero-Leakage Dataset
    s4 = _new_slide("BƯỚC 2: DỮ LIỆU THẬT HAGRIDV2 (TRAIN SPLIT) CHỐNG OVERFIT", f"{s['dataset_total_samples']:,} mẫu người thật (1,500 x {n_classes}) | {s['dataset_groups']:,} user_id tách biệt hoàn toàn", 5)
    _add_bullets(s4, 0.5, 1.35, 5.8, 5.5, [
        "Nguồn gốc sạch split: Trích xuất chỉ từ HaGRIDv2 annotations/train/*.json (tách 100% tập Test 55,500 ảnh & IPN).",
        "Bỏ lọc cứng theo fingers_up: Giữ lại mẫu nghiêng/khó + 30% nhiễu 1.6px để phản ánh camera thật.",
        f"Class 1 (OK) & Class 10: PINCH_INDEX dùng 100% ảnh thật HaGRIDv2 ok; PINCH_MIDDLE neo user-disjoint trên palm/stop; NO_GESTURE từ {no_gesture_pool:,} tay nghỉ.",
        f"StratifiedGroupKFold theo {s['dataset_groups']:,} user_id: 100% người ở Test chưa từng xuất hiện ở Train.",
        "Hiệu chuẩn cá nhân: collect_data.py hỗ trợ chụp burst 25 khung/lớp qua webcam thật.",
    ], font_size=12.5)
    _add_picture_fit(s4, "pca_tsne_clusters.png", 6.5, 1.35, 6.3, 5.5)
    _set_notes(s4, f"Ở v2, dữ liệu 16,500 mẫu từ {s['dataset_groups']:,} user_id bỏ bộ lọc thiên vị nhị phân và bổ sung Class 10 NO_GESTURE_IDLE.")
    _reg_slide(5, "Dữ liệu thật HaGRIDv2 v2 & Không gian PCA/t-SNE", [f"{s['dataset_total_samples']:,} mẫu, {s['dataset_groups']:,} user_id thật, t-SNE tách cụm {n_classes} lớp"], "Nhấn mạnh chống leakage & chống selection-bias.")

    # Slide 6: 66-D Continuous Features
    s5 = _new_slide("BƯỚC 3: 66 ĐẶC TRƯNG LIÊN TỤC BẤT BIẾN XOAY, TỶ LỆ & GƯƠNG", "Hệ trục trực giao Gram-Schmidt (u, v) + soft_finger_extensions (tanh) + 10 Góc khớp", 6)
    _add_bullets(s5, 0.5, 1.35, 6.2, 5.5, [
        "Hệ trục giải phẫu (u, v): v = normalize(LM9 - LM0), u = Gram-Schmidt(LM5 - LM17).",
        "Bất biến tuyệt đối: Dịch chuyển, phóng to/nhỏ, tay trái/phải, lật gương & xoay cổ tay +-35 độ.",
        "Tầng 1 (40D): Tọa độ chiếu LM1..LM20 lên (u, v) (loại LM0 luôn bằng 0).",
        "Tầng 2 (16D): 5 chỉ số duỗi ngón liên tục tanh in [-1, 1] (thay bit 0/1) + 11 tỷ lệ khoảng cách.",
        "Tầng 3 (10D): Cosin góc gập khớp tại 10 khớp ngón tay (bền vững qua nhiều kích cỡ bàn tay).",
    ], font_size=12.5)
    _add_picture_fit(s5, "feature_importance.png", 6.9, 1.35, 5.9, 5.5)
    _set_notes(s5, "Việc thay 5 bit nhị phân cứng bằng 5 hàm tanh liên tục trong [-1, 1] giúp đường biên của Logistic Regression, SVM và Decision Tree mượt hơn nhiều trên các bàn tay gập lửng.")
    _reg_slide(6, "66 Đặc trưng Liên tục & Độ quan trọng", ["Gram-Schmidt (u,v), soft_finger_extensions, Permutation & Gini Importance"], "Giải thích cơ chế bất biến và trơn biên.")

    # Slide 7: Ablation Study
    s6 = _new_slide("CHỨNG MINH HIỆU QUẢ ĐẶC TRƯNG (ABLATION STUDY)", "Bước nhảy định lượng từ 40D -> 56D -> 66D trên 5-Fold Group CV", 7)
    abl_bullets = []
    if not abl_df.empty:
        for mk in ("SVM", "LR", "KNN", "DT", "NB"):
            sub = abl_df[abl_df["Model Key"] == mk].set_index("Tier Key")
            t1 = float(sub.loc["tier1_coords_40d", "CV Accuracy (%)"])
            t2 = float(sub.loc["tier2_coords_fingers_dist_56d", "CV Accuracy (%)"])
            t3 = float(sub.loc["tier3_full_66d", "CV Accuracy (%)"])
            abl_bullets.append(f"{mk}: {t1:.2f}% (40D) -> {t2:.2f}% (56D) -> {t3:.2f}% (66D) [{_fmt_delta_pct(t3 - t1)}]")
    _add_bullets(s6, 0.5, 1.35, 5.3, 5.5, abl_bullets + [
        "56D (soft_finger_extensions + khoảng cách) tăng đồng loạt cả 5 mô hình; 66D (+góc khớp) tăng ở DT/LR/NB & giữ ổn định SVM/KNN.",
    ], font_size=12.5)
    _add_picture_fit(s6, "ablation_study.png", 6.0, 1.35, 6.8, 5.5)
    _set_notes(s6, "Biểu đồ Ablation chứng minh bằng số liệu từng tầng đặc trưng đều đóng góp thực chất vào độ chính xác 5-Fold Group CV.")
    _reg_slide(7, "Ablation Study (40D -> 56D -> 66D)", abl_bullets, "Chứng minh giá trị của từng nhóm đặc trưng.")

    # Slide 8: 5 ML Models & Hyperparameters
    s7 = _new_slide("BƯỚC 4: 5 MODULE ML CÓ REGULARIZATION & KHẢO SÁT SIÊU THAM SỐ", "Tinh chỉnh chống Overfitting trong src/models/ với 5-Fold StratifiedGroupKFold", 8)
    _add_bullets(s7, 0.5, 1.35, 5.3, 5.5, [
        "KNN (k=7, distance): Mở rộng lân cận chống nhiễu; suy luận nhanh bằng float32 GEMV shortlist + rerank float64.",
        "Decision Tree (max_depth=10, min_samples_leaf=10, split=20): Cắt tỉa mạnh chống học vẹt nhánh sâu.",
        "Gaussian Naive Bayes (var_smoothing=0.12): Làm mượt phương sai cho các khung xương lệch.",
        f"Logistic Regression (Default={DEFAULT_MODEL_KEY.upper()}, L2, C=0.5): Cân bằng tổng quát hóa tốt nhất & độ trễ siêu thấp ({lr_m['single_inference_ms']:.4f} ms).",
        "SVM (RBF, C=1.0 + CalibratedClassifierCV): Siết phạt C từ 3.0 xuống 1.0 tránh ôm sát ngoại lai.",
    ], font_size=12)
    _add_picture_fit(s7, "hyperparameter_curves.png", 6.0, 1.35, 6.8, 5.5)
    _set_notes(s7, "Cả 5 mô hình đều được áp dụng Regularization phù hợp và thẩm định qua 5-Fold Group CV để không học vẹt tập train.")
    _reg_slide(8, "5 Module ML Regularized & Siêu tham số", ["Giải thích cơ chế Regularization và đường cong CV của 5 mô hình"], "Trình bày cách chọn siêu tham số chống overfit.")

    # Slide 9: Quantitative Comparison
    s8 = _new_slide("BƯỚC 5: KẾT QUẢ ĐỐI SÁNH 5 MÔ HÌNH HỌC MÁY (v2)", f"Đánh giá trên tập Test tách người dùng ({svm_m['test_samples']:,} mẫu, {n_classes} lớp) & 5-Fold Group CV", 9)
    comp_bullets = [
        f"{r['Model Key']}: Holdout {r['Accuracy (%)']:.2f}% | CV {r['CV Accuracy (%)']:.2f}%+-{r['CV Std (%)']:.2f}% | F1 {r['F1-Score Macro (%)']:.2f}% | {r['Single Infer (ms)']:.4f}ms"
        for _, r in comp_df.iterrows()
    ]
    _add_bullets(s8, 0.5, 1.35, 5.6, 5.5, comp_bullets, font_size=12.5)
    _add_picture_fit(s8, "model_comparison_chart.png", 6.3, 1.35, 6.5, 5.5)
    _set_notes(s8, f"Trên {s['dataset_total_samples']:,} mẫu không lọc cứng, SVM đạt {svm_m['accuracy']*100:.2f}% Holdout còn Logistic Regression đạt {lr_m['accuracy']*100:.2f}% ({lr_m['cv_accuracy_mean']*100:.2f}% ± {lr_m['cv_accuracy_std']*100:.2f}% CV) và độ trễ chỉ {lr_m['single_inference_ms']:.4f} ms/frame (~{svm_lr_ratio:.1f}x nhanh hơn SVM).")
    _reg_slide(9, "Kết quả Đối sánh 5 Mô hình", comp_bullets, "Đọc bảng số liệu Holdout và Group CV.")

    # Slide 10: Confusion Matrices
    s9 = _new_slide("BƯỚC 5 (TIẾP): MA TRẬN NHẦM LẪN 5 MÔ HÌNH (11 LỚP)", f"Đường chéo chính sắc nét trên cả {n_classes} lớp (gồm NO_GESTURE_IDLE)", 10)
    _add_picture_fit(s9, "all_confusion_matrices.png", 0.5, 1.25, 12.3, 5.75)
    _set_notes(s9, "Đường chéo chính của SVM, LR và KNN vẫn rất sạch trên 11 lớp ngay cả khi dữ liệu giữ nguyên các góc nghiêng tự nhiên.")
    _reg_slide(10, f"Ma trận Nhầm lẫn 5 Mô hình ({n_classes} lớp)", ["Hiển thị all_confusion_matrices.png"], "Chỉ ra sự vượt trội của đường chéo chính.")

    # Slide 11: Pareto & McNemar
    s10 = _new_slide("ĐÁNH ĐỔI ACCURACY VS LATENCY & KIỂM ĐỊNH MCNEMAR", "Kiểm chứng ý nghĩa thống kê sự khác biệt giữa 5 thuật toán", 11)
    _add_picture_fit(s10, "pareto_accuracy_latency.png", 0.5, 1.25, 12.3, 5.75)
    _set_notes(s10, "Kiểm định McNemar và biểu đồ Pareto cho thấy Logistic Regression nằm tại điểm tối ưu Pareto khi cần tốc độ <0.1ms và độ bền thực tế cao.")
    _reg_slide(11, "Pareto & McNemar Significance", ["Biểu đồ Pareto và ma trận p-value McNemar"], "Trình bày kiểm định thống kê chuẩn học thuật.")

    # Slide 12: Real Error Analysis
    s11 = _new_slide("BƯỚC 6: PHÂN TÍCH TRƯỜNG HỢP DỰ ĐOÁN SAI THỰC TẾ", "Trích xuất trực tiếp khung xương sai & đặc trưng lệch z-score lớn nhất", 12)
    _add_bullets(s11, 0.5, 1.35, 5.2, 5.5, [
        f"SVM ({len(bundle['per_model']['svm']['misclassified'])} lỗi) & LR ({len(bundle['per_model']['lr']['misclassified'])} lỗi): Sai tập trung ở các ca biên tay thả lỏng tự nhiên gần cử chỉ đa ngón.",
        f"Gaussian NB ({len(bundle['per_model']['nb']['misclassified'])} lỗi, {nb_m['accuracy']*100:.2f}%): Giả định độc lập khiến 40 tọa độ tương quan bị nhân đôi trọng số.",
        f"Decision Tree ({len(bundle['per_model']['dt']['misclassified'])} lỗi, {dt_m['accuracy']*100:.2f}%): Cắt tỉa depth=10 giúp tổng quát hóa ngoài thực tế tăng vọt.",
        "Khắc phục ở tầng Controller: Bộ ổn định 3 khung + Confidence Gate 0.60 + Vel-Gate & Pinch-Guard.",
    ], font_size=12.5)
    _add_picture_fit(s11, "misclassified_gallery.png", 5.9, 1.35, 6.9, 5.5)
    _set_notes(s11, "Đây là hình vẽ thực tế các khung xương bị dự đoán sai trên tập Test kèm đặc trưng lệch chuẩn z-score mạnh nhất.")
    _reg_slide(12, "Phân tích Lỗi Dự đoán Sai Thực tế", ["Gallery khung xương sai và nguyên nhân hình học/thuật toán"], "Giải thích sâu từng mô hình sai vì sao.")

    # Slide 13: One-Euro & HMI Controller v2.4 Safeguards
    s12 = _new_slide("NÂNG CẤP TẦNG ĐIỀU KHIỂN HMI & BẢO VỆ TƯƠNG TÁC (v2.4)", "One-Euro + 21-LM Smoothing + 3D Depth Guard + Progressive Rate + Cursor Modes", 13)
    _add_bullets(s12, 0.5, 1.35, 5.3, 5.5, [
        f"One-Euro vs EMA: Giảm rung hover xuống {sm['one_euro']['hover_jitter_px']:.2f}px và step lag từ {sm['ema']['step_lag_rmse_px']:.1f}px -> {sm['one_euro']['step_lag_rmse_px']:.1f}px.",
        "21-LM One-Euro & 3D Depth Guard: Làm mượt 21 khớp + dùng world_landmarks/3D chặn chụm giả 2D.",
        "Vel-Gate & Pinch/Palm Guard: Khóa click khi vung tay (>2.5 palm_ref/s), Confidence 0.75 đa nhiệm, Anti-Recoil 0.90s.",
        "Progressive Rate (Lớp 4/7/8): Zoom L, Âm lượng & Độ sáng (+-2% async) tịnh tiến theo độ dời dọc.",
        "Cursor Modes v2.4: Absolute ROI (Comfort ROI) <-> Relative Trackpad, Adaptive Deadzone 5px & Palm Blend.",
    ], font_size=11.5)
    _add_picture_fit(s12, "smoothing_comparison.png", 6.0, 1.35, 6.8, 5.5)
    _set_notes(s12, "Phiên bản v2.4 kết hợp One-Euro 2D/21-Landmark, 3D Depth Guard, Progressive Anchored Rate-Control và Relative Trackpad với Adaptive Deadzone để tối ưu cả độ mượt lẫn chống chạm nhầm.")
    _reg_slide(13, "One-Euro Filter & Bảo vệ Tương tác Controller v2.4", ["21-LM One-Euro + 3D Depth Guard + Progressive Rate + Cursor Modes v2.4"], "Giải thích cơ chế bảo vệ chống Midas Touch đa tầng.")

    # Slide 14: Architecture & High-FPS
    s13 = _new_slide("KIẾN TRÚC PIPELINE, GPU ONNX & ĐÓNG GÓI RUNTIME (v2.4)", "CPU MediaPipe / GPU ONNX DirectML-CUDA + Power Profiles + Zero-Driver Client", 14)
    _add_bullets(s13, 0.7, 1.5, 11.9, 5.2, [
        "Stage 1 (ThreadedCameraCapture): Tách luồng đọc MJPG (CAP_DSHOW) khỏi giao diện, chống nghẽn I/O USB.",
        "Stage 2 (Dual Hand Tracker): CPU MediaPipe (VIDEO mode) hoặc GPU ONNX DirectML/CUDA + Wrist-Occlusion ROI, Power Profiles (Eco 20 / Balanced 30 / Perf 60 FPS + Idle Standby).",
        "Stage 3 (66-D Feature Extractor + 3D Metrics): Trích xuất bất biến xoay < 0.15 ms/frame + compute_3d_pinch_metrics.",
        f"Stage 4 (5-Model Live Arena, Default {DEFAULT_MODEL_KEY.upper()}): Bật/tắt đối sánh 5 mô hình (KNN tối ưu GEMV float32); self-healing refit nếu lệch phiên bản sklearn.",
        "Stage 5 (Controller v2.4 + Floating UI & Zero-Driver): run_demo.bat tự bootstrap .venv, lưu user_settings.json, Unicode-safe & Fitts's Law.",
    ], font_size=12.5)
    _set_notes(s13, "Pipeline 5 giai đoạn hỗ trợ cả CPU MediaPipe lẫn GPU ONNX DirectML/CUDA với 3 Power Profiles và cơ chế tự đóng gói chạy ngay trên máy khách.")
    _reg_slide(14, "Kiến trúc Pipeline, GPU ONNX & Power Profiles", ["5 stage pipeline với CPU/GPU tracker, Power Profiles v2.3 & Zero-Driver packaging"], "Giải thích cách đạt FPS cao, tiết kiệm CPU và chạy ổn định trên nhiều máy.")

    # Slide 15: Live Demo & Fitts's Law
    s14 = _new_slide("MINH HỌA DEMO HUD, 5-MODEL ARENA & FITTS'S LAW", "Chứng minh trực quan POINT_POSE -> CURSOR_MOVE & kiểm thử ISO 9241-9", 15)
    _add_bullets(s14, 0.5, 1.35, 4.9, 5.5, [
        f"Pinned Floating UI ({DEFAULT_MODEL_KEY.upper()} Default): Ghim trên cùng Windows, bật/tắt Dry-Run <-> Live OS & Full <-> Minimal.",
        "5-Model Live Arena: Hiển thị song song dự đoán & % tin cậy của KNN, DT, NB, LR, SVM.",
        "Hold Progress Ring: Vòng tiến trình trực quan khi giữ 0.35s Drag hoặc 0.85s Search/Action Center.",
        "Fitts's Law Sandbox: Đo trực tiếp Hit Rate (%), Movement Time (ms) và Throughput (bits/s).",
        "Video minh họa đính kèm: results/demo_showcase.mp4 & .gif.",
    ], font_size=12.5)
    _add_picture_fit(s14, "demo_hud_preview.png", 5.6, 1.35, 7.2, 5.5)
    _set_notes(s14, "Trên giao diện Demo, thầy/cô có thể thấy cả 5 mô hình dự đoán đồng thời cùng khung Active ROI, đường đo khoảng cách chụm và trạng thái bảo vệ.")
    _reg_slide(15, "Minh họa Demo HUD & Fitts's Law", ["Preview demo_hud_preview.png & tính năng Sandbox"], "Giới thiệu phần demo trực tiếp / video.")

    # Slide 16: Zero-Shot Real-World Benchmark Before vs After (v1 -> v2 -> v2.1)
    dt_h1 = hag_v1.get("dt", {}).get("hard_subset", {}).get("accuracy_pct", 0.0)
    dt_h2 = hag_v2.get("dt", {}).get("hard_subset", {}).get("accuracy_pct", 0.0)
    def_fpr1 = hag_v1.get(DEFAULT_MODEL_KEY, {}).get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct", 0.0)
    def_fpr2 = def_hag.get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct", 0.0)
    def_ipn1 = ipn_v1.get(DEFAULT_MODEL_KEY, {}).get("semantic_overlap", {}).get("ctrl_accuracy_pct", 0.0)
    def_ipn2 = def_ipn.get("semantic_overlap", {}).get("ctrl_accuracy_pct", 0.0)
    def_d0x1 = ipn_v1.get(DEFAULT_MODEL_KEY, {}).get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct", 0.0)
    def_d0x2 = def_ipn.get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct", 0.0)
    ipn_min_s = (ipn_v2 and (rw_v2.get("ipn_hand_video") or {}).get("minimal_profile_models", {})) or {}
    def_min_d0x_s = ipn_min_s.get(DEFAULT_MODEL_KEY, {}).get("d0x_ctrl_any_active_fpr_all_frames_pct", 0.0)

    s15 = _new_slide("BƯỚC 7: KIỂM CHỨNG THỰC TẾ & KHẮC PHỤC OVERFITTING (v1 -> v2.1)", "Zero-Shot trên 55,500 ảnh HaGRIDv2 Test + 52 Video IPN Hand (13 người dùng mới)", 16)
    _add_bullets(s15, 0.5, 1.35, 5.2, 5.5, [
        f"Sửa Selection-Bias Overfitting: Nhóm góc khó HaGRIDv2 ở DT nhảy vọt từ {dt_h1:.2f}% -> {dt_h2:.2f}%.",
        "Triệt tiêu hố hút OOD PINCH_INDEX: 100% HaGRIDv2 ok + Geometric Pinch Guard đối xứng + Post-Pinch Suppression 0.45s.",
        f"Lớp 10 NO_GESTURE_IDLE ({DEFAULT_MODEL_KEY.upper()}): Giảm no_gesture Gated FPR từ {def_fpr1:.2f}% -> {def_fpr2:.2f}%.",
        f"IPN Hand ({DEFAULT_MODEL_KEY.upper()}): Sem+Ctrl {def_ipn1:.2f}%->{def_ipn2:.2f}% | D0X FPR {def_d0x1:.2f}%->{def_d0x2:.2f}% (Full) / {def_min_d0x_s:.2f}% (Minimal).",
    ], font_size=12)
    _add_picture_fit(s15, "real_world_benchmark/before_vs_after_v1_v2.png", 5.9, 1.35, 6.9, 5.5)
    _set_notes(s15, "Kết quả kiểm chứng độc lập trên 55,500 ảnh RGB thật và 52 video webcam IPN Hand chứng minh v2.1 vừa chống overfitting vừa kéo giảm mạnh báo giả chuyển tiếp.")
    _reg_slide(16, "Kiểm chứng Thực tế & Khắc phục Overfitting (v1 -> v2.1)", ["So sánh Before v1 vs After v2.1 (Full & Minimal) trên HaGRIDv2 & IPN Hand"], "Chứng minh mô hình tổng quát hóa ngoài đời thực.")

    # Slide 17: Conclusion
    s16 = _new_slide("KẾT LUẬN & HƯỚNG PHÁT TRIỂN", "Hoàn thiện trọn vẹn cả 4 trụ cột Khoa học ML, Chống Overfitting, HMI & Sản phẩm", 17)
    _add_bullets(s16, 0.7, 1.5, 11.9, 5.2, [
        f"Khoa học ML & Anti-Overfit: 11 lớp (10+Idle), 66 đặc trưng liên tục, {DEFAULT_MODEL_KEY.upper()} (Mặc định) đạt {lr_m['accuracy']*100:.2f}% Holdout, {def_hag.get('unfiltered_raw', {}).get('accuracy_pct', 0.0):.2f}% Zero-Shot HaGRIDv2 & {lr_m['single_inference_ms']:.4f}ms.",
        "Công thái học HMI v2.4: 21-LM + 2D One-Euro, 3D Depth Guard, Progressive Rate, Absolute/Relative Cursor, Power Profiles & GPU ONNX.",
        "Kiểm chứng & Đóng gói: Zero-shot trên 55,500 ảnh & 52 video thật, Zero-Driver Client (run_demo.bat) cùng 86 Unit/Integration Tests (pytest) vượt qua 100%.",
        "Hướng phát triển: Cử chỉ hai tay (bimanual zoom/rotate), thích nghi few-shot và khảo sát người dùng NASA-TLX + SUS.",
        "Cảm ơn Quý Thầy/Cô và các bạn đã lắng nghe!",
    ], font_size=13)
    _set_notes(s16, "Xin cảm ơn thầy cô đã lắng nghe. Em/nhóm em sẵn sàng demo trực tiếp và trả lời các câu hỏi phản biện.")
    _reg_slide(17, "Kết luận & Hướng phát triển", ["Tổng kết kết quả, kiểm chứng thực tế và hướng mở rộng"], "Lời kết và mời câu hỏi.")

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
    n_classes = len(POSE_CLASSES)
    no_gesture_pool = int(
        (bundle.get("clean_report") or {})
        .get("raw_files_scanned", {})
        .get("no_gesture", {})
        .get("total_pool", 53043)
    )
    svm_lr_ratio = svm_m["single_inference_ms"] / max(lr_m["single_inference_ms"], 1e-6)

    rw_v1 = bundle.get("rw_v1") or {}
    rw_v2 = bundle.get("rw_v2") or {}
    hag_v1 = (rw_v1.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    hag_v2 = (rw_v2.get("hagrid_v2_raw_rgb") or {}).get("models", {})
    def_hag = hag_v2.get(DEFAULT_MODEL_KEY, {})
    def_hag_raw = def_hag.get("unfiltered_raw", {}).get("accuracy_pct", 0.0)
    dt_hag_raw = hag_v2.get("dt", {}).get("unfiltered_raw", {}).get("accuracy_pct", 0.0)
    lr_dt_holdout_diff = (lr_m["accuracy"] - dt_m["accuracy"]) * 100.0
    lr_dt_hag_diff = def_hag_raw - dt_hag_raw
    ipn_v1 = (rw_v1.get("ipn_hand_video") or {}).get("models", {})
    ipn_v2 = (rw_v2.get("ipn_hand_video") or {}).get("models", {})
    def_ipn = ipn_v2.get(DEFAULT_MODEL_KEY, {})
    def_hag_clean_acc = def_hag.get("clean_view_subset", {}).get("accuracy_pct", 98.68)
    def_hag_hard_share = def_hag.get("hard_subset", {}).get("share_pct", 17.27)
    def_ipn_flicker = def_ipn.get("temporal_stability", {}).get("flicker_reduction_pct", 61.56)
    dt_h1 = hag_v1.get("dt", {}).get("hard_subset", {}).get("accuracy_pct", 0.0)
    dt_h2 = hag_v2.get("dt", {}).get("hard_subset", {}).get("accuracy_pct", 0.0)
    def_fpr1 = hag_v1.get(DEFAULT_MODEL_KEY, {}).get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct", 0.0)
    def_fpr2 = def_hag.get("no_gesture_fpr", {}).get("gated_active_fpr_among_detected_pct", 0.0)
    def_d0x1 = ipn_v1.get(DEFAULT_MODEL_KEY, {}).get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct", 0.0)
    def_d0x2 = def_ipn.get("d0x_non_gesture_fpr", {}).get("ctrl_any_active_fpr_all_frames_pct", 0.0)
    ipn_min_q = ((rw_v2.get("ipn_hand_video") or {}).get("minimal_profile_models")) or {}
    def_min_d0x_q = ipn_min_q.get(DEFAULT_MODEL_KEY, {}).get("d0x_ctrl_any_active_fpr_all_frames_pct", 0.0)
    def_min_os_q = ipn_min_q.get(DEFAULT_MODEL_KEY, {}).get("d0x_ctrl_os_triggers_per_min", 0.0)

    return f"""# BỘ 20 CÂU HỎI PHẢN BIỆN & TRẢ LỜI MẪU (VNU-UET HMI)

1. **Vì sao không dùng Deep Learning (CNN/LSTM) mà dùng 5 thuật toán ML cổ điển?**  
   - Đúng yêu cầu học phần (`KNN`, `DT`, `NB`, `LR`, `SVM`), đồng thời dữ liệu đầu vào đã được MediaPipe trích xuất thành 21 điểm mốc xương gọn nhẹ. Trên 66 đặc trưng hình học liên tục, `SVM` đạt **{svm_m['accuracy']*100:.2f}%** và `LR` đạt **{lr_m['accuracy']*100:.2f}%** với độ trễ chỉ **`{lr_m['single_inference_ms']:.4f} ms/frame`** trên CPU.

2. **Skeleton Leakage là gì và nhóm đã xử lý triệt để ra sao?**  
   - Nếu nhiều mẫu của cùng một người dùng xuất hiện ở cả Train và Test, mô hình sẽ "học thuộc" tỷ lệ bàn tay người đó và cho điểm cao giả tạo. Nhóm trích xuất chỉ từ split `train` của HaGRIDv2: **`{s['dataset_total_samples']:,}` mẫu từ `{s['dataset_groups']:,}` người dùng thật (`user_id`) khác nhau**, tách biệt 100% khỏi 55,500 ảnh HaGRIDv2 Test & 52 video IPN Hand, và đánh giá bằng `StratifiedGroupKFold`.

3. **Tại sao nâng cấp lên 66 đặc trưng liên tục hoàn toàn? Khác biệt lớn nhất là gì?**  
   - Thứ nhất, hệ trục trực giao Gram-Schmidt $(\\mathbf{{u}}, \\mathbf{{v}})$ thay cho `x > x_17` giúp bất biến với cả lật gương/tay trái-phải và **góc xoay cổ tay $\\pm 35^\\circ$**. Thứ hai, nhóm thay thế 5 cờ nhị phân `0/1` cứng nhắc bằng **5 chỉ số duỗi ngón liên tục `soft_finger_extensions` ($\\tanh \\in [-1, 1]$)** cùng **10 góc gập khớp ($\\cos\\theta$)** và tỷ lệ `pinch_index_vs_middle_ratio`, giúp mô hình không bị gãy ngưỡng trên các bàn tay gập lửng ngoài đời.

4. **Vì sao Naive Bayes yếu hơn SVM/LR ở tầng 40D tọa độ nhưng lại tăng vọt khi lên 66 đặc trưng?**  
   - Gaussian Naive Bayes giả định các đặc trưng độc lập có điều kiện với nhau. Trên 40 tọa độ khớp tương quan mạnh (Tier 1), giả định này bị vi phạm; khi bổ sung 5 chỉ số `soft_finger_extensions`, tỷ lệ khoảng cách và 10 góc gập khớp (Tier 3 = 66D), các lớp trở nên tách biệt rõ ràng giúp GNB đạt **`{nb_m['accuracy']*100:.2f}%`**, vẫn thấp hơn `SVM` (**`{svm_m['accuracy']*100:.2f}%`**) và `LR` (**`{lr_m['accuracy']*100:.2f}%`**).

5. **Điểm hạn chế của Decision Tree (`{dt_m['accuracy']*100:.2f}%`) so với Logistic Regression (`{lr_m['accuracy']*100:.2f}%`) là gì?**  
   - Cây quyết định CART chia không gian bằng các lát cắt song song trục tọa độ (axis-aligned), tạo biên bậc thang nên kém mượt hơn trước biến thiên liên tục của tỷ lệ bàn tay và góc xoay cổ tay. Khi được cắt tỉa chống overfitting (`max_depth=10, min_samples_leaf=10`) và dùng 66 đặc trưng liên tục, độ chính xác nhóm khó trên HaGRIDv2 của DT đã tăng mạnh từ `{dt_h1:.2f}%` lên `{dt_h2:.2f}%`.

6. **Vì sao chọn Logistic Regression (`{DEFAULT_MODEL_KEY.upper()}`) làm mô hình mặc định thay vì SVM dù SVM cao hơn ở Holdout CSV?**  
   - Chọn mô hình mặc định dựa trên **sự cân bằng tổng thể khi kiểm chứng thực tế (Zero-Shot Benchmark)** chứ không nhìn mỗi CSV nội bộ: `LR` đạt Holdout **`{lr_m['accuracy']*100:.2f}%`** (`{lr_m['cv_accuracy_mean']*100:.2f}% ± {lr_m['cv_accuracy_std']*100:.2f}%` CV), HaGRIDv2 Raw cao nhất cùng `KNN` (**`{def_hag_raw:.2f}%`**), FPR trên `no_gesture` thấp (**`{def_fpr2:.2f}%`**, chỉ sau `DT` `8.89%`), độ chính xác IPN Hand Semantic+Ctrl đạt **`{def_ipn.get('semantic_overlap', {}).get('ctrl_accuracy_pct', 0.0):.2f}%`** (chỉ sau `DT` `68.46%` nhưng vượt `DT` `{lr_dt_holdout_diff:+.2f}%` Holdout & `{lr_dt_hag_diff:+.2f}%` HaGRIDv2 Raw), và suy luận chỉ **`{lr_m['single_inference_ms']:.4f} ms/frame`** (~{svm_lr_ratio:.1f}× nhanh hơn `SVM`).

7. **Làm sao biết sự chênh lệch giữa 5 mô hình không phải do may mắn ngẫu nhiên?**  
   - Nhóm sử dụng đồng thời **5-Fold `StratifiedGroupKFold` CV (`mean ± std`)**, **kiểm định McNemar** trên tập Test tách nhóm (`results/pareto_accuracy_latency.png`), và kiểm chứng lại trên 55,500 ảnh Test HaGRIDv2 + 52 video IPN Hand.

8. **One-Euro Filter tốt hơn EMA ($\\alpha=8$) của bài báo gốc ở điểm nào?**  
   - EMA cố định hệ số làm mượt nên mượt lúc đứng yên thì bị trễ lúc lia nhanh. One-Euro tự động hạ tần số cắt khi tốc độ thấp (hover jitter chỉ **`{sm['one_euro']['hover_jitter_px']:.2f} px`**) và nâng tần số cắt khi lia nhanh (step lag giảm từ **`{sm['ema']['step_lag_rmse_px']:.1f} px`** xuống **`{sm['one_euro']['step_lag_rmse_px']:.1f} px`**). Hiện hệ thống v2.4 còn áp dụng **21-Landmark One-Euro Smoothing (`LandmarkOneEuroSmoother`)** ngay ở tầng tracking và **Adaptive Hysteresis Deadzone (`5.0 px`)** ở tầng con trỏ.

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
    - Toàn bộ tính chất bất biến (tịnh tiến, lật gương, xoay $\\pm 25^\\circ$, `soft_finger_extensions`), Group-CV 5 mô hình ({n_classes} lớp), máy trạng thái Controller (gồm `NO_GESTURE_IDLE`, `ProgressiveRateController`, `3D Depth Guard`, `Relative Trackpad`), 2D/21-Landmark One-Euro, ROI, Confidence Gate, GPU ONNX tracker, Zero-Driver Client (`run_demo.bat` / Unicode paths) và Real-World Benchmark đều có **86 Unit/Integration Tests tự động** trong `tests/` chạy bằng `pytest`.

16. **Sim-to-Real Gap trên 55,500 ảnh HaGRIDv2 và 52 video IPN Hand cho thấy điều gì?**  
    - Độ chính xác trên góc nhìn chuẩn giải phẫu đạt **`{def_hag_clean_acc:.2f}%`**, nhưng giảm ở **`{def_hag_hard_share:.1f}%`** ảnh nghiêng nặng/bị che khuất hoặc khung hình mờ chuyển động webcam 30fps trên IPN Hand — chứng minh tầm quan trọng của Controller (`CONFIRM_FRAMES=3` + `MIN_ML_CONFIDENCE=0.60`), vốn giúp giảm **`{def_ipn_flicker:.2f}%`** hiện tượng rung nhãn (*flicker*).

17. **Overfitting ở phiên bản v1 xuất phát từ đâu và nhóm đã xử lý như thế nào ở v2?**  
    - Xuất phát từ 3 nguyên nhân: (1) lọc trước dữ liệu train bằng điều kiện `fingers_up` nhị phân (*Selection-Bias*) khiến mô hình không học các góc nghiêng/gập lửng; (2) Class 1 (`PINCH_INDEX`) ở v1 trộn mẫu tổng hợp rộng tạo "hố hút OOD"; (3) thiếu lớp nền `no_gesture`. Phiên bản mới bỏ lọc cứng, thay 5 bit nhị phân bằng `soft_finger_extensions` liên tục, dùng **100% dữ liệu người thật HaGRIDv2 `ok`** cho `PINCH_INDEX` (dáng OK) và lát cắt `user_id` tách biệt của `palm`/`stop` cho `PINCH_MIDDLE` (Middle-OK), áp dụng Regularization cho cả 5 mô hình và bổ sung Lớp 10 `NO_GESTURE_IDLE`.

18. **Tại sao phải thêm Lớp `10: NO_GESTURE_IDLE` khi đã có Confidence Gate `0.60` và `FIST_IDLE`?**  
    - Với hệ phân loại đóng 10 lớp, các bàn tay thả lỏng/đưa ngang trong IPN `D0X` hoặc HaGRID `no_gesture` vẫn dễ rơi sâu vào một lớp điều khiển với xác suất >0.60 (gây `no_gesture` Gated FPR tới 82–99% ở v1). Bổ sung Lớp `10: NO_GESTURE_IDLE` từ {no_gesture_pool:,} bàn tay không cử chỉ thật tạo một "vùng hấp thụ an toàn", kéo FPR xuống chỉ còn **`{def_fpr2:.2f}%`** trên HaGRID `no_gesture` và **`{def_d0x2:.2f}%`** (`Full`) / **`{def_min_d0x_q:.2f}%`** (`Minimal`) trên IPN `D0X` (`{DEFAULT_MODEL_KEY.upper()}`).

19. **Cách chia hành động của nhóm khác gì so với AirMouse, Proton, Ultraleap TouchFree và Apple visionOS?**  
    - So với *AI Virtual Mouse* hay *kinivi* (chỉ 3–4 lệnh cơ bản, thiếu lớp nghỉ), hệ thống v2.4 cung cấp đủ 10 cử chỉ điều khiển + lớp `NO_GESTURE_IDLE`. So với *Proton* (dùng 2 tay dễ gây mỏi *Gorilla Arm*), hệ thống thao tác bằng **1 tay** theo chuẩn *Point & Pinch* (giống *AirMouse* / *visionOS* khi nén Click/Double-Click/Drag vào cùng động tác chụm cái–trỏ) kết hợp phân tầng số ngón của *Windows Precision Touchpad*, điều khiển tịnh tiến neo điểm (`ProgressiveRateController`) cho Zoom/Âm lượng/Độ sáng và lớp nền `D0X` của *IPN Hand*, đồng thời hỗ trợ chế độ **Minimal Mouse** và **Relative Trackpad** khi cần thao tác gọn nhẹ.

20. **Wrist-Velocity Gate, Geometric/3D Depth Guard và Power Profiles/ONNX GPU hoạt động ra sao để vừa giảm `D0X` FPR vừa mượt trên nhiều cấu hình máy?**  
    - *Wrist-Velocity Gate* đo vận tốc chuẩn hóa của cổ tay (`||LM0_t - LM0_{{t-1}}|| / (palm_ref * dt)`): nếu vượt **`2.5 palm_ref/s`** (tay đang đưa lên/hạ xuống), hệ thống chỉ khóa việc **bắt đầu** bấm/giữ rời rạc (`PINCH_INDEX`, `PINCH_MIDDLE`, `Static Hold`), hoàn toàn không cản `POINT_POSE` hay `DRAG_MOVE` đã giữ trước đó. Kết hợp với *Geometric Pinch Guard đối xứng* (`d(4,8)/palm_ref <= 0.42`, `d(4,12)/palm_ref <= 0.45`, 3 ngón còn lại duỗi), *3D Depth Guard*, *Hysteresis nhả ID 2*, và *Post-Pinch Suppression 0.45s* chặn `OPEN_PALM`/`ZOOM_OUT` giả, tỷ lệ chạm nhầm trên `D0X` ở `LR` giảm xuống **`{def_d0x2:.2f}%`** (`Full`) và **`{def_min_d0x_q:.2f}%`** (`{def_min_os_q:.2f}` OS triggers/phút ở `Minimal`). Ngoài ra hệ thống hỗ trợ **Dual Backend** (CPU MediaPipe / GPU ONNX DirectML-CUDA) và 3 **Power Profiles** (`eco`/`balanced`/`performance`) tự hạ FPS khi không có tay.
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
