"""
2-Tier Label Catalog & Atomic Session Manifest I/O for Standalone Webcam Test-Set Recording.

Pure data layer (zero UI, zero ML, zero MediaPipe imports):
- Pose Tier ("pose", 11 labels): 10 POSE_CLASSES (0..9) + NO_GESTURE (-1).
- Action OS Tier ("action", 25 labels): all VirtualMouseController OS actions.
- Atomic persistence for `manifest.json` (schema v1.0) and synchronized `labels.csv`.
"""

import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Optional

from src.config import DATA_DIR, POSE_CLASSES, POSE_GUIDE_VI

DEFAULT_TEST_SETS_DIR: Path = DATA_DIR / "custom_test_sets"
SCHEMA_VERSION: str = "1.0"

CSV_FIELDNAMES: list[str] = [
    "clip_id",
    "video_relpath",
    "label_type",
    "label_key",
    "pose_id",
    "pose_name",
    "action_name",
    "fps",
    "width",
    "height",
    "frame_count",
    "duration_sec",
    "mirrored",
    "subject",
    "lighting",
    "notes",
    "recorded_at",
]


@dataclass(frozen=True)
class LabelSpec:
    """Metadata and evaluation mapping for a single Pose or OS Action test label."""

    label_type: str
    label_key: str
    display_name: str
    pose_id: Optional[int]
    pose_name: str
    action_name: Optional[str]
    expected_controller_actions: tuple[str, ...]
    guide_vi: str
    default_duration_sec: float


def _build_pose_label_specs() -> list[LabelSpec]:
    specs: list[LabelSpec] = []
    for pid in sorted(POSE_CLASSES.keys()):
        if pid == 10:
            continue
        pname = POSE_CLASSES[pid]
        pattern_vi, desc_vi = POSE_GUIDE_VI.get(pid, (pname, ""))
        specs.append(
            LabelSpec(
                label_type="pose",
                label_key=pname,
                display_name=f"[{pid}] {pname.replace('_POSE', '')}",
                pose_id=pid,
                pose_name=pname,
                action_name=None,
                expected_controller_actions=(),
                guide_vi=f"{pattern_vi} — {desc_vi}",
                default_duration_sec=3.0,
            )
        )
    specs.append(
        LabelSpec(
            label_type="pose",
            label_key="NO_GESTURE",
            display_name="NO_GESTURE",
            pose_id=-1,
            pose_name="NO_GESTURE",
            action_name=None,
            expected_controller_actions=(),
            guide_vi="Không cử chỉ / Nền / Chuyển tiếp — dùng đo tỉ lệ báo giả (False Positive)",
            default_duration_sec=3.0,
        )
    )
    return specs


def _action_spec(
    action_key: str,
    pose_id: int,
    guide_vi: str,
    expected_actions: Optional[tuple[str, ...]] = None,
) -> LabelSpec:
    return LabelSpec(
        label_type="action",
        label_key=action_key,
        display_name=action_key,
        pose_id=pose_id,
        pose_name=POSE_CLASSES[pose_id],
        action_name=action_key,
        expected_controller_actions=expected_actions or (action_key,),
        guide_vi=guide_vi,
        default_duration_sec=4.0,
    )


POSE_LABEL_SPECS: list[LabelSpec] = _build_pose_label_specs()

ACTION_LABEL_SPECS: list[LabelSpec] = [
    _action_spec("CURSOR_MOVE", 0, "Giữ 1 ngón Trỏ và di chuyển quanh khung hình để điều khiển con trỏ."),
    _action_spec("LEFT_CLICK", 1, "Từ Trỏ (0) chụm nhanh Cái+Trỏ rồi mở ra (<0.35s) để Click Trái."),
    _action_spec("DOUBLE_CLICK", 1, "Chụm-mở Cái+Trỏ 2 lần liên tiếp trong vòng 0.45s để Double Click."),
    _action_spec(
        "DRAG_DROP",
        1,
        "Chụm giữ Cái+Trỏ >=0.35s để bắt đầu kéo, di chuyển tay rồi mở ra để thả.",
        expected_actions=("DRAG_START", "DRAG_MOVE", "DRAG_RELEASE"),
    ),
    _action_spec("RIGHT_CLICK", 2, "Duỗi ngón Trỏ, chụm nhanh Cái+Giữa rồi mở ra để Click Phải."),
    _action_spec("SCROLL_VERTICAL", 3, "Giơ 2 ngón Trỏ+Giữa, di chuyển lên hoặc xuống để Cuộn dọc."),
    _action_spec("SCROLL_HORIZONTAL", 3, "Giơ 2 ngón Trỏ+Giữa, di chuyển sang trái hoặc phải để Cuộn ngang."),
    _action_spec("ZOOM_IN", 4, "Giơ chữ L (Cái+Trỏ) rồi mở rộng khoảng cách hai đầu ngón để Zoom In."),
    _action_spec("ZOOM_OUT", 4, "Giơ chữ L (Cái+Trỏ) rồi thu hẹp khoảng cách hai đầu ngón để Zoom Out."),
    _action_spec("WIN_TASK_VIEW", 5, "Giơ 3 ngón (Trỏ+Giữa+Áp), vuốt Lên trên để mở Task View."),
    _action_spec("WIN_SHOW_DESKTOP", 5, "Giơ 3 ngón, vuốt Xuống dưới để hiện Desktop (Win+D)."),
    _action_spec("WIN_SWITCH_WINDOW_NEXT", 5, "Giơ 3 ngón, vuốt sang Phải để chuyển cửa sổ tiếp (Alt+Tab)."),
    _action_spec("WIN_SWITCH_WINDOW_PREV", 5, "Giơ 3 ngón, vuốt sang Trái để lùi cửa sổ (Alt+Shift+Tab)."),
    _action_spec("WIN_SEARCH", 5, "Giơ 3 ngón giữ yên vị trí >=0.85s để mở Windows Search (Win+S)."),
    _action_spec("WIN_VIRTUAL_DESKTOP_RIGHT", 6, "Giơ 4 ngón, vuốt sang Phải để sang Virtual Desktop kế."),
    _action_spec("WIN_VIRTUAL_DESKTOP_LEFT", 6, "Giơ 4 ngón, vuốt sang Trái để về Virtual Desktop trước."),
    _action_spec("WIN_SNAP_MAXIMIZE", 6, "Giơ 4 ngón, vuốt Lên trên để phóng to cửa sổ (Win+Up)."),
    _action_spec("WIN_SNAP_MINIMIZE", 6, "Giơ 4 ngón, vuốt Xuống dưới để thu nhỏ cửa sổ (Win+Down)."),
    _action_spec("WIN_ACTION_CENTER", 6, "Giơ 4 ngón giữ yên vị trí >=0.85s để mở Action Center (Win+A)."),
    _action_spec("VOLUME_INCREASE", 7, "Xòe 5 ngón tay, đưa Lên trên để tăng Âm lượng."),
    _action_spec("VOLUME_DECREASE", 7, "Xòe 5 ngón tay, đưa Xuống dưới để giảm Âm lượng."),
    _action_spec("WIN_WIDGETS_PANEL", 7, "Xòe 5 ngón tay, vuốt sang Phải để mở Widgets (Win+W)."),
    _action_spec("BRIGHTNESS_INCREASE", 8, "Giơ dáng Shaka (Cái+Út), đưa Lên trên để tăng Độ sáng."),
    _action_spec("BRIGHTNESS_DECREASE", 8, "Giơ dáng Shaka (Cái+Út), đưa Xuống dưới để giảm Độ sáng."),
    _action_spec("CLUTCH_IDLE", 9, "Nắm chặt tay (Nắm đấm) để giữ trạng thái nghỉ an toàn (Clutch Idle)."),
]

_POSE_BY_KEY: dict[str, LabelSpec] = {s.label_key: s for s in POSE_LABEL_SPECS}
_ACTION_BY_KEY: dict[str, LabelSpec] = {s.label_key: s for s in ACTION_LABEL_SPECS}


def get_label_specs(label_type: str) -> list[LabelSpec]:
    """Return ordered list of LabelSpec entries for 'pose' or 'action'."""
    if label_type == "pose":
        return POSE_LABEL_SPECS
    if label_type == "action":
        return ACTION_LABEL_SPECS
    raise ValueError(f"Unsupported label_type '{label_type}'. Expected 'pose' or 'action'.")


def get_label_spec(label_type: str, label_key: str) -> LabelSpec:
    """Look up a LabelSpec by (label_type, label_key)."""
    if label_type == "pose":
        if label_key in _POSE_BY_KEY:
            return _POSE_BY_KEY[label_key]
    elif label_type == "action":
        if label_key in _ACTION_BY_KEY:
            return _ACTION_BY_KEY[label_key]
    else:
        raise ValueError(f"Unsupported label_type '{label_type}'.")
    raise KeyError(f"Unknown label ({label_type}, {label_key}).")


def sanitize_session_name(name: str) -> str:
    """Sanitize a user-provided session name into a safe directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    cleaned = cleaned.strip("._-")
    return cleaned or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _extract_seq_num(clip_id: str) -> int:
    match = re.search(r"(\d+)$", str(clip_id))
    return int(match.group(1)) if match else 0


class TestSessionManifest:
    """Manages a recorded custom test session (`manifest.json` + `labels.csv` + `clips/*.mp4`)."""

    __test__ = False

    def __init__(
        self,
        session_dir: Path,
        session_name: str,
        created_at: str,
        updated_at: str,
        default_subject: str = "",
        default_lighting: str = "normal",
        notes: str = "",
        next_seq: int = 1,
        clips: Optional[list[dict]] = None,
    ):
        self.session_dir = Path(session_dir)
        self.session_name = session_name
        self.created_at = created_at
        self.updated_at = updated_at
        self.default_subject = default_subject
        self.default_lighting = default_lighting
        self.notes = notes
        self.next_seq = max(int(next_seq), 1)
        self.clips: list[dict] = list(clips) if clips else []

    @property
    def manifest_path(self) -> Path:
        return self.session_dir / "manifest.json"

    @property
    def labels_csv_path(self) -> Path:
        return self.session_dir / "labels.csv"

    @property
    def clips_dir(self) -> Path:
        return self.session_dir / "clips"

    @classmethod
    def create_session(
        cls,
        root_dir: Path = DEFAULT_TEST_SETS_DIR,
        session_name: Optional[str] = None,
        default_subject: str = "",
        default_lighting: str = "normal",
        notes: str = "",
    ) -> "TestSessionManifest":
        root_dir = Path(root_dir)
        root_dir.mkdir(parents=True, exist_ok=True)
        base_name = sanitize_session_name(session_name or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        candidate = root_dir / base_name
        suffix = 2
        while candidate.exists() and (candidate / "manifest.json").exists():
            candidate = root_dir / f"{base_name}_{suffix}"
            suffix += 1
        candidate.mkdir(parents=True, exist_ok=True)
        (candidate / "clips").mkdir(parents=True, exist_ok=True)

        now = _now_iso()
        manifest = cls(
            session_dir=candidate,
            session_name=candidate.name,
            created_at=now,
            updated_at=now,
            default_subject=default_subject.strip(),
            default_lighting=default_lighting.strip() or "normal",
            notes=notes.strip(),
            next_seq=1,
            clips=[],
        )
        manifest.save()
        return manifest

    @classmethod
    def load_session(cls, session_dir: Path) -> "TestSessionManifest":
        session_dir = Path(session_dir)
        mpath = session_dir / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"manifest.json not found in {session_dir}")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        clips = list(data.get("clips", []))
        max_existing = max((_extract_seq_num(c.get("clip_id", "")) for c in clips), default=0)
        next_seq = max(int(data.get("next_seq", max_existing + 1)), max_existing + 1)
        (session_dir / "clips").mkdir(parents=True, exist_ok=True)
        return cls(
            session_dir=session_dir,
            session_name=data.get("session_name", session_dir.name),
            created_at=data.get("created_at", _now_iso()),
            updated_at=data.get("updated_at", _now_iso()),
            default_subject=data.get("default_subject", ""),
            default_lighting=data.get("default_lighting", "normal"),
            notes=data.get("notes", ""),
            next_seq=next_seq,
            clips=clips,
        )

    def allocate_clip_path(self, label_type: str, label_key: str) -> tuple[str, Path]:
        """Generate the next unique clip ID and target MP4 path without mutating saved clips."""
        spec = get_label_spec(label_type, label_key)
        max_existing = max((_extract_seq_num(c.get("clip_id", "")) for c in self.clips), default=0)
        seq = max(self.next_seq, max_existing + 1)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        while True:
            clip_id = f"clip_{seq:04d}"
            filename = f"{clip_id}_{spec.label_type}_{spec.label_key}.mp4"
            out_path = self.clips_dir / filename
            if not out_path.exists():
                self.next_seq = seq + 1
                return clip_id, out_path
            seq += 1

    def add_clip(
        self,
        clip_id: str,
        video_path: Path,
        label_type: str,
        label_key: str,
        fps: float,
        width: int,
        height: int,
        frame_count: int,
        duration_sec: float,
        mirrored: bool = True,
        subject: Optional[str] = None,
        lighting: Optional[str] = None,
        notes: str = "",
    ) -> dict:
        spec = get_label_spec(label_type, label_key)
        video_path = Path(video_path)
        try:
            rel = video_path.resolve().relative_to(self.session_dir.resolve()).as_posix()
        except ValueError:
            rel = video_path.as_posix()

        entry = {
            "clip_id": str(clip_id),
            "video_relpath": rel,
            "label_type": spec.label_type,
            "label_key": spec.label_key,
            "pose_id": spec.pose_id,
            "pose_name": spec.pose_name,
            "action_name": spec.action_name or "",
            "fps": round(float(fps), 3),
            "width": int(width),
            "height": int(height),
            "frame_count": int(frame_count),
            "duration_sec": round(float(duration_sec), 3),
            "mirrored": bool(mirrored),
            "subject": (subject if subject is not None else self.default_subject).strip(),
            "lighting": (lighting if lighting is not None else self.default_lighting).strip() or "normal",
            "notes": notes.strip(),
            "recorded_at": _now_iso(),
        }
        self.clips.append(entry)
        self.next_seq = max(self.next_seq, _extract_seq_num(clip_id) + 1)
        self.updated_at = _now_iso()
        self.save()
        return entry

    def get_clip(self, clip_id: str) -> Optional[dict]:
        for clip in self.clips:
            if clip.get("clip_id") == clip_id:
                return clip
        return None

    def resolve_clip_path(self, clip: dict) -> Path:
        rel = Path(clip["video_relpath"])
        return rel if rel.is_absolute() else (self.session_dir / rel)

    def relabel_clip(self, clip_id: str, new_label_type: str, new_label_key: str) -> dict:
        spec = get_label_spec(new_label_type, new_label_key)
        clip = self.get_clip(clip_id)
        if clip is None:
            raise KeyError(f"Clip '{clip_id}' not found in session.")
        clip["label_type"] = spec.label_type
        clip["label_key"] = spec.label_key
        clip["pose_id"] = spec.pose_id
        clip["pose_name"] = spec.pose_name
        clip["action_name"] = spec.action_name or ""
        self.updated_at = _now_iso()
        self.save()
        return clip

    def delete_clip(self, clip_id: str, remove_file: bool = True) -> bool:
        for idx, clip in enumerate(self.clips):
            if clip.get("clip_id") == clip_id:
                if remove_file:
                    target = self.resolve_clip_path(clip)
                    if target.exists():
                        target.unlink()
                self.clips.pop(idx)
                self.updated_at = _now_iso()
                self.save()
                return True
        return False

    def count_by_label(self, label_type: Optional[str] = None) -> dict[str, int]:
        if label_type is not None:
            counts = {spec.label_key: 0 for spec in get_label_specs(label_type)}
        else:
            counts = {}
        for clip in self.clips:
            if label_type is not None and clip.get("label_type") != label_type:
                continue
            key = str(clip.get("label_key", ""))
            counts[key] = counts.get(key, 0) + 1
        return counts

    def coverage_summary(self) -> dict:
        pose_counts = self.count_by_label("pose")
        action_counts = self.count_by_label("action")
        return {
            "total_clips": len(self.clips),
            "pose_clips": sum(pose_counts.values()),
            "action_clips": sum(action_counts.values()),
            "pose_covered": sum(1 for v in pose_counts.values() if v > 0),
            "pose_total": len(POSE_LABEL_SPECS),
            "action_covered": sum(1 for v in action_counts.values() if v > 0),
            "action_total": len(ACTION_LABEL_SPECS),
        }

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "session_name": self.session_name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "default_subject": self.default_subject,
            "default_lighting": self.default_lighting,
            "notes": self.notes,
            "next_seq": self.next_seq,
            "clips": self.clips,
        }

    def save(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)

        tmp_json = self.session_dir / "manifest.json.tmp"
        tmp_json.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_json, self.manifest_path)

        tmp_csv = self.session_dir / "labels.csv.tmp"
        with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            for clip in self.clips:
                row = {k: clip.get(k, "") for k in CSV_FIELDNAMES}
                writer.writerow(row)
        os.replace(tmp_csv, self.labels_csv_path)
