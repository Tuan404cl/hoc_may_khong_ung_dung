"""
Zero-Shot Real-World Benchmark Dataset Downloaders & Loaders:
1. IPN Hand Official Test Split (52 continuous 640x480@30fps webcam MP4 videos, 13 unseen subjects).
2. HaGRIDv2 512px Official Test Split (raw RGB test images across 9 native classes + `no_gesture`).

All downloaded datasets are cached under `data/benchmarks/` (gitignored).
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import struct
import tarfile
import time
from typing import Callable, Optional
import urllib.request
import zipfile
import zlib

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable
from urllib3.util.retry import Retry

from src.config import DATA_DIR, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE, POSE_CLASSES

BENCHMARK_DATA_DIR = DATA_DIR / "benchmarks"
IPN_ROOT = BENCHMARK_DATA_DIR / "ipn_hand"
HAGRID_TEST_ROOT = BENCHMARK_DATA_DIR / "hagrid_v2_512_test"

# Verified from https://gibranbenitez.github.io/IPN_Hand/
IPN_ANNOT_FOLDER_ID = "1-mihJEIFoNDpfo1puF8xAMJz6PGVKsBD"
IPN_MP4_FOLDER_ID = "1O4Fn_jbAEcKIksXHmQIMcHTyaDw4wt9x"
IPN_MP4_ARCHIVE_IDS: dict[str, str] = {
    "videos01.tgz": "1HylyDnApIRNMloREqvKYWWhB88q7Z1Cg",
    "videos02.tgz": "1tqR2FF8OlXGmYACw3TSxyS6QGDit_s3a",
    "videos03.tgz": "1Dk7l-jAAvNLlb0faypAco88XYLWPa9g_",
    "videos04.tgz": "1x0mDr-QHQtDkfcQAm9bKdWBR7Lj3fLcV",
    "videos05.tgz": "1PCjldH6hmVYV7EObPf-jtNWCtDK60o6n",
}

IPN_CLASS_ORDER: list[str] = [
    "D0X",
    "B0A",
    "B0B",
    "G01",
    "G02",
    "G03",
    "G04",
    "G05",
    "G06",
    "G07",
    "G08",
    "G09",
    "G10",
    "G11",
]

IPN_CLASS_DESCRIPTIONS: dict[str, str] = {
    "D0X": "Non-gesture / Transition",
    "B0A": "Pointing 1 finger",
    "B0B": "Pointing 2 fingers",
    "G01": "Click 1 finger",
    "G02": "Click 2 fingers",
    "G03": "Throw up",
    "G04": "Throw down",
    "G05": "Throw left",
    "G06": "Throw right",
    "G07": "Open twice",
    "G08": "Double click 1 finger",
    "G09": "Double click 2 fingers",
    "G10": "Zoom in",
    "G11": "Zoom out",
}

# Direct semantic overlap between IPN Hand labels and our 10-class system
IPN_SEMANTIC_POSE_MAP: dict[str, int] = {
    "B0A": 0,  # POINT_POSE
    "B0B": 3,  # TWO_FINGER_SCROLL_POSE
    "G10": 4,  # ZOOM_L_POSE (Zoom in)
    "G11": 4,  # ZOOM_L_POSE (Zoom out)
}

# HaGRIDv2 official source URLs (HTTP Range supported)
HAGRID_ANNOT_ZIP_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
    "hagrid_v2/annotations_with_landmarks/annotations.zip"
)
HAGRID_512_ZIP_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
    "hagrid_v2/hagridv2_512.zip"
)

# 9 native HaGRIDv2 gesture classes + no_gesture (-1)
# (Class 2 PINCH_MIDDLE_POSE has no native HaGRIDv2 source; anchored on `palm`/`stop` during training)
HAGRID_TEST_CLASS_MAP: dict[int, list[str]] = {
    0: ["one"],
    1: ["ok"],
    3: ["two_up", "peace"],
    4: ["thumb_index"],
    5: ["three"],
    6: ["four"],
    7: ["palm", "stop"],
    8: ["call"],
    9: ["fist"],
    -1: ["no_gesture"],
}


@dataclass(frozen=True)
class ZipEntryMeta:
    """Central Directory metadata for a single ZIP/ZIP64 entry."""

    name: str
    method: int
    crc: int
    comp_size: int
    uncomp_size: int
    fn_len: int
    local_header_offset: int


def _make_retrying_session(pool_size: int = 24) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET"],
    )
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    return session


# =============================================================================
# IPN Hand Test Split Downloader & Annotation Parsers
# =============================================================================


def parse_ipn_video_list(video_list_path: Path) -> list[tuple[str, int]]:
    """Parse IPN Hand `Video_TestList.txt` into [(video_name, frame_count), ...]."""
    videos: list[tuple[str, int]] = []
    for raw_line in video_list_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.replace(",", "\t").split()
        video_name = parts[0].strip()
        n_frames = int(parts[1]) if len(parts) > 1 else 0
        if video_name.lower() in ("video", "name"):
            continue
        videos.append((video_name, n_frames))
    return videos


def parse_ipn_annot_list(annot_list_path: Path) -> dict[str, list[dict]]:
    """
    Parse IPN Hand `Annot_TestList.txt` into {video_name: [segment_dict, ...]}.
    Format: `video,label,id,t_start,t_end,frames` (1-based inclusive frame indices).
    """
    by_video: dict[str, list[dict]] = {}
    for raw_line in annot_list_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in (line.split(",") if "," in line else line.split())]
        if len(parts) < 5:
            continue
        if parts[0].lower() in ("video", "video_name"):
            continue
        video_name = parts[0]
        label = parts[1]
        label_id = int(parts[2])
        t_start = int(parts[3])
        t_end = int(parts[4])
        frames = int(parts[5]) if len(parts) > 5 else (t_end - t_start + 1)
        by_video.setdefault(video_name, []).append(
            {
                "label": label,
                "label_id": label_id,
                "t_start": t_start,
                "t_end": t_end,
                "frames": frames,
            }
        )
    for segs in by_video.values():
        segs.sort(key=lambda s: s["t_start"])
    return by_video


def build_frame_label_array(segments: list[dict], total_frames: int) -> list[str]:
    """Map 1-based inclusive IPN Hand segments to a 0-based per-frame label array."""
    labels = ["D0X"] * max(total_frames, 0)
    for seg in segments:
        start_idx = max(0, int(seg["t_start"]) - 1)
        end_idx = min(total_frames - 1, int(seg["t_end"]) - 1)
        lbl = str(seg["label"])
        for idx in range(start_idx, end_idx + 1):
            labels[idx] = lbl
    return labels


def _is_valid_video(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened()
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if ok else 0
    cap.release()
    return ok and frames > 0


def _find_cached_video(videos_dir: Path, video_name: str) -> Optional[Path]:
    for ext in (".avi", ".mp4"):
        candidate = videos_dir / f"{video_name}{ext}"
        if _is_valid_video(candidate):
            return candidate
    return None


def _is_valid_targz(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    try:
        with open(path, "rb") as f:
            magic = f.read(2)
        if magic != b"\x1f\x8b":
            return False
        with tarfile.open(path, "r:gz") as tf:
            _ = tf.next()
        return True
    except Exception:
        return False


def _download_and_extract_ipn_videos(
    root: Path,
    list_filename: str,
    target_subdir: str,
    expected_count: int,
) -> Path:
    """
    Shared downloader/extractor for IPN Hand official Train (148) or Test (52) video splits.
    Downloads `videos01..05.tgz` into `root/archives/`, extracts only matching videos into
    `root/<target_subdir>/`, verifies readability, and removes temporary `.tgz` files.
    """
    import gdown

    root = Path(root)
    annot_dir = root / "annotations"
    archives_dir = root / "archives"
    videos_dir = root / target_subdir
    annot_dir.mkdir(parents=True, exist_ok=True)
    archives_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)

    video_list_path = annot_dir / list_filename
    if not video_list_path.exists():
        print("[IPN Hand] Downloading official annotations from Google Drive ...")
        gdown.download_folder(
            id=IPN_ANNOT_FOLDER_ID,
            output=str(annot_dir),
            quiet=False,
            use_cookies=False,
        )

    split_videos = parse_ipn_video_list(video_list_path)
    expected_names = {name for name, _ in split_videos}
    if len(expected_names) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} IPN Hand videos in {video_list_path}, found {len(expected_names)}"
        )

    missing_names = {name for name in expected_names if _find_cached_video(videos_dir, name) is None}
    if not missing_names:
        print(f"[IPN Hand] All {len(expected_names)} videos already cached in {videos_dir}")
        return root

    print(f"[IPN Hand] Need {len(missing_names)}/{len(expected_names)} videos for {target_subdir}. Fetching archives ...")
    archive_items: list[tuple[str, str]] = list(IPN_MP4_ARCHIVE_IDS.items())
    try:
        folder_entries = gdown.download_folder(
            id=IPN_MP4_FOLDER_ID,
            skip_download=True,
            quiet=True,
            use_cookies=False,
        )
        if folder_entries:
            resolved = [(Path(entry.path).name, entry.id) for entry in folder_entries if entry.path.endswith(".tgz")]
            if resolved:
                archive_items = sorted(resolved, key=lambda x: x[0])
    except Exception as exc:
        print(f"[IPN Hand] Folder listing fallback used ({exc})")

    for fname, fid in archive_items:
        if not missing_names:
            break
        tgz_path = archives_dir / fname
        if not _is_valid_targz(tgz_path):
            if tgz_path.exists():
                tgz_path.unlink()
            print(f"[IPN Hand] Downloading {fname} (Google Drive ID: {fid}) ...")
            out = gdown.download(id=fid, output=str(tgz_path), quiet=False, resume=True, retries=3, use_cookies=False)
            if out is None or not _is_valid_targz(tgz_path):
                raise RuntimeError(
                    f"Failed to download valid gzip archive {fname} (id={fid}). "
                    "Google Drive may have rate-limited or returned an HTML error page."
                )

        extracted_now = 0
        with tarfile.open(tgz_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                stem = Path(member.name).stem
                ext = Path(member.name).suffix.lower()
                if stem in missing_names and ext in (".avi", ".mp4"):
                    target_vid = videos_dir / f"{stem}{ext}"
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        with open(target_vid, "wb") as dst_f:
                            while True:
                                chunk = src_f.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst_f.write(chunk)
                        if _is_valid_video(target_vid):
                            missing_names.discard(stem)
                            extracted_now += 1
        print(f"[IPN Hand] Extracted {extracted_now} {target_subdir} videos from {fname} ({len(missing_names)} remaining)")

    if missing_names:
        raise RuntimeError(f"Missing {len(missing_names)} IPN Hand videos after extraction: {sorted(missing_names)[:5]}")

    for tgz_path in archives_dir.glob("*.tgz"):
        try:
            tgz_path.unlink()
        except OSError:
            pass
    print(f"[IPN Hand] Verified all {expected_count} videos in {videos_dir}")
    return root


def download_ipn_hand_test(root: Path = IPN_ROOT) -> Path:
    """Download and extract the 52 official IPN Hand Test videos into `root/videos_test/`."""
    return _download_and_extract_ipn_videos(root, "Video_TestList.txt", "videos_test", 52)


def _ipn_subject_id(video_name: str) -> str:
    parts = video_name.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else parts[0]


def _extract_ipn_train_video_worker(task: tuple[str, str, int, list[dict], int]) -> tuple[list, list[int], list[str], list[str]]:
    """Extract strided MediaPipe VIDEO landmarks from one IPN Hand train video for B0A/B0B/D0X."""
    from src.hand_tracker import MediaPipeHandTracker

    video_name, video_path_str, expected_frames, segments, stride = task
    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        return [], [], [], []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or expected_frames)
    # Trim 5 frames from segment edges to avoid noisy label transitions
    target_map = {"B0A": 0, "B0B": 3, "D0X": 10}
    keep_label: dict[int, tuple[int, str]] = {}
    for seg in segments:
        lbl = str(seg["label"])
        if lbl not in target_map:
            continue
        s_i = max(0, int(seg["t_start"]) - 1 + 5)
        e_i = min(total_frames - 1, int(seg["t_end"]) - 1 - 5)
        if e_i < s_i:
            continue
        pid = target_map[lbl]
        for fi in range(s_i, e_i + 1):
            if fi % stride == 0:
                keep_label[fi] = (pid, lbl)

    tracker = MediaPipeHandTracker(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    subj = f"ipn_{_ipn_subject_id(video_name)}"
    lms_out: list = []
    lbl_out: list[int] = []
    subj_out: list[str] = []
    code_out: list[str] = []

    f_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            # Feed sequential frames so MediaPipe VIDEO tracking remains consistent
            lms, _ = tracker.detect(frame_bgr, draw=False)
            if f_idx in keep_label and lms is not None:
                pid, code = keep_label[f_idx]
                lms_out.append([[float(x), float(y)] for (x, y) in lms])
                lbl_out.append(pid)
                subj_out.append(subj)
                code_out.append(code)
            f_idx += 1
    finally:
        tracker.close()
        cap.release()

    return lms_out, lbl_out, subj_out, code_out


def download_and_extract_ipn_hand_train_landmarks(
    root: Path = IPN_ROOT,
    stride: int = 3,
    workers: int = 0,
) -> Path:
    """
    Extract MediaPipe VIDEO landmarks from the 148 IPN Hand Train videos (37 subjects strictly
    disjoint from the 13 Test subjects) for `B0A -> 0 (POINT)`, `B0B -> 3 (TWO_FINGER_SCROLL)`,
    and `D0X -> 10 (NO_GESTURE_IDLE)` and cache to `root/ipn_train_landmarks.npz`.
    """
    root = Path(root)
    cache_path = root / "ipn_train_landmarks.npz"
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        print(f"[IPN Hand Train] Using cached train landmarks at {cache_path}")
        return cache_path

    _download_and_extract_ipn_videos(root, "Video_TrainList.txt", "videos_train", 148)

    train_videos = parse_ipn_video_list(root / "annotations" / "Video_TrainList.txt")
    test_videos = parse_ipn_video_list(root / "annotations" / "Video_TestList.txt")
    train_names = {n for n, _ in train_videos}
    test_names = {n for n, _ in test_videos}
    if not train_names.isdisjoint(test_names):
        raise RuntimeError("Data leakage detected between IPN Hand Train and Test video lists!")

    train_subjects = {_ipn_subject_id(n) for n in train_names}
    test_subjects = {_ipn_subject_id(n) for n in test_names}
    if not train_subjects.isdisjoint(test_subjects):
        raise RuntimeError(f"Subject leakage detected: {train_subjects & test_subjects}")

    annot_map = parse_ipn_annot_list(root / "annotations" / "Annot_TrainList.txt")
    videos_dir = root / "videos_train"
    tasks: list[tuple[str, str, int, list[dict], int]] = []
    for vname, exp_f in train_videos:
        vp = _find_cached_video(videos_dir, vname)
        if vp is not None:
            tasks.append((vname, str(vp), exp_f, annot_map.get(vname, []), stride))

    n_workers = workers if workers > 0 else min(10, max(1, (os.cpu_count() or 4) // 2))
    print(
        f"[IPN Hand Train] Extracting MediaPipe VIDEO landmarks from {len(tasks)} train videos "
        f"({len(train_subjects)} disjoint train subjects, stride={stride}, {n_workers} workers) ..."
    )

    all_lms: list = []
    all_lbls: list[int] = []
    all_subjs: list[str] = []
    all_codes: list[str] = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for lms_l, lbl_l, subj_l, code_l in tqdm(
            pool.map(_extract_ipn_train_video_worker, tasks),
            total=len(tasks),
            desc="IPN Train MediaPipe",
            unit="video",
        ):
            all_lms.extend(lms_l)
            all_lbls.extend(lbl_l)
            all_subjs.extend(subj_l)
            all_codes.extend(code_l)

    arr_lms = np.asarray(all_lms, dtype=np.float32)
    arr_lbls = np.asarray(all_lbls, dtype=np.int32)
    arr_subjs = np.asarray(all_subjs)
    arr_codes = np.asarray(all_codes)

    np.savez_compressed(
        cache_path,
        landmarks=arr_lms,
        labels=arr_lbls,
        subject_ids=arr_subjs,
        ipn_codes=arr_codes,
    )
    print(
        f"[IPN Hand Train] Saved {len(arr_lbls):,} real webcam frames -> {cache_path} "
        f"(B0A={int(np.sum(arr_lbls == 0)):,}, B0B={int(np.sum(arr_lbls == 3)):,}, D0X={int(np.sum(arr_lbls == 10)):,})"
    )

    # Clean up raw 148 train .avi files once compact .npz cache is verified
    if cache_path.exists() and len(arr_lbls) > 1000 and videos_dir.exists():
        shutil.rmtree(videos_dir, ignore_errors=True)
        print(f"[IPN Hand Train] Cleaned temporary {videos_dir} directory.")

    return cache_path


def load_ipn_hand_test_annotations(root: Path = IPN_ROOT) -> list[dict]:
    """Load the 52 official IPN Hand test videos and their frame-level gesture segments."""
    root = Path(root)
    video_list = parse_ipn_video_list(root / "annotations" / "Video_TestList.txt")
    annot_map = parse_ipn_annot_list(root / "annotations" / "Annot_TestList.txt")
    videos_dir = root / "videos_test"

    records: list[dict] = []
    for video_name, expected_frames in video_list:
        vpath = _find_cached_video(videos_dir, video_name)
        if vpath is None:
            raise FileNotFoundError(f"Missing IPN Hand test video for {video_name} in {videos_dir}")
        records.append(
            {
                "video_name": video_name,
                "video_path": vpath,
                "expected_frames": expected_frames,
                "segments": annot_map.get(video_name, []),
            }
        )
    return records


# =============================================================================
# ZIP64 Central Directory & HTTP Range Partial-Fetch Engine (HaGRIDv2)
# =============================================================================


def parse_central_directory(cd_bytes: bytes) -> dict[str, ZipEntryMeta]:
    """
    Parse a ZIP / ZIP64 Central Directory buffer into {entry_name: ZipEntryMeta}.
    Properly decodes ZIP64 Extended Information Extra Field (tag 0x0001) when
    uncompressed size, compressed size, or local header offset equals 0xFFFFFFFF.
    """
    entries: dict[str, ZipEntryMeta] = {}
    pos = 0
    total_len = len(cd_bytes)

    while pos + 46 <= total_len:
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack("<H", cd_bytes[pos + 10 : pos + 12])[0]
        crc, comp_sz, uncomp_sz = struct.unpack("<III", cd_bytes[pos + 16 : pos + 28])
        fn_len, ex_len, cm_len = struct.unpack("<HHH", cd_bytes[pos + 28 : pos + 34])
        lh_off = struct.unpack("<I", cd_bytes[pos + 42 : pos + 46])[0]

        name_start = pos + 46
        extra_start = name_start + fn_len
        next_pos = extra_start + ex_len + cm_len
        if next_pos > total_len:
            break

        name = cd_bytes[name_start:extra_start].decode("utf-8", errors="replace")
        extra = cd_bytes[extra_start : extra_start + ex_len]

        if uncomp_sz == 0xFFFFFFFF or comp_sz == 0xFFFFFFFF or lh_off == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                tag, sz = struct.unpack("<HH", extra[ep : ep + 4])
                ep += 4
                chunk = extra[ep : ep + sz]
                ep += sz
                if tag == 0x0001:
                    cp = 0
                    if uncomp_sz == 0xFFFFFFFF and cp + 8 <= len(chunk):
                        uncomp_sz = struct.unpack("<Q", chunk[cp : cp + 8])[0]
                        cp += 8
                    if comp_sz == 0xFFFFFFFF and cp + 8 <= len(chunk):
                        comp_size_64 = struct.unpack("<Q", chunk[cp : cp + 8])[0]
                        comp_sz = comp_size_64
                        cp += 8
                    if lh_off == 0xFFFFFFFF and cp + 8 <= len(chunk):
                        lh_off = struct.unpack("<Q", chunk[cp : cp + 8])[0]
                        cp += 8
                    break

        entries[name] = ZipEntryMeta(
            name=name,
            method=method,
            crc=crc,
            comp_size=int(comp_sz),
            uncomp_size=int(uncomp_sz),
            fn_len=int(fn_len),
            local_header_offset=int(lh_off),
        )
        pos = next_pos

    return entries


def parse_eocd_tail(tail_bytes: bytes) -> tuple[int, int]:
    """
    Locate ZIP64 EOCD (PK\\x06\\x06) or ZIP32 EOCD (PK\\x05\\x06) inside the trailing bytes
    of a ZIP archive and return (cd_size, cd_offset).
    """
    idx64 = tail_bytes.rfind(b"PK\x06\x06")
    if idx64 != -1 and idx64 + 56 <= len(tail_bytes):
        cd_size, cd_offset = struct.unpack("<QQ", tail_bytes[idx64 + 40 : idx64 + 56])
        return int(cd_size), int(cd_offset)

    idx32 = tail_bytes.rfind(b"PK\x05\x06")
    if idx32 != -1 and idx32 + 22 <= len(tail_bytes):
        cd_size, cd_offset = struct.unpack("<II", tail_bytes[idx32 + 12 : idx32 + 20])
        if cd_size != 0xFFFFFFFF and cd_offset != 0xFFFFFFFF:
            return int(cd_size), int(cd_offset)

    raise ValueError("Could not locate valid ZIP32/ZIP64 EOCD record in archive tail.")


def extract_entry_from_local_bytes(local_bytes: bytes, entry: ZipEntryMeta) -> bytes:
    """Decompress and CRC-verify a single ZIP entry from its local header + payload bytes."""
    if len(local_bytes) < 30 or local_bytes[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid Local File Header signature for {entry.name}")
    l_fn, l_ex = struct.unpack("<HH", local_bytes[26:30])
    data_start = 30 + l_fn + l_ex
    data_end = data_start + entry.comp_size
    if data_end > len(local_bytes):
        raise ValueError(
            f"Truncated local entry buffer for {entry.name}: need {data_end}, got {len(local_bytes)}"
        )
    payload = local_bytes[data_start:data_end]
    if entry.method == 8:
        data = zlib.decompress(payload, -15)
    elif entry.method == 0:
        data = payload
    else:
        raise NotImplementedError(f"Unsupported ZIP compression method {entry.method} for {entry.name}")

    actual_crc = zlib.crc32(data) & 0xFFFFFFFF
    if actual_crc != entry.crc:
        raise ValueError(f"CRC32 mismatch for {entry.name}: expected {entry.crc:#x}, got {actual_crc:#x}")
    return data


def _fetch_range(session: requests.Session, url: str, start: int, end: int, timeout: int = 45) -> bytes:
    resp = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=timeout)
    if resp.status_code not in (200, 206):
        raise RuntimeError(f"HTTP Range {start}-{end} failed with status {resp.status_code} for {url}")
    return resp.content


def load_remote_zip_central_directory(
    url: str,
    cache_path: Optional[Path] = None,
    session: Optional[requests.Session] = None,
) -> dict[str, ZipEntryMeta]:
    """Fetch (or load cached) Central Directory of a remote ZIP/ZIP64 file via HTTP Range."""
    if cache_path is not None and cache_path.exists() and cache_path.stat().st_size > 1000:
        cd_bytes = cache_path.read_bytes()
        return parse_central_directory(cd_bytes)

    own_session = session is None
    sess = session or _make_retrying_session(pool_size=4)
    try:
        head = sess.head(url, timeout=30)
        head.raise_for_status()
        total_size = int(head.headers["Content-Length"])
        tail_start = max(0, total_size - 65536)
        tail_bytes = _fetch_range(sess, url, tail_start, total_size - 1, timeout=30)
        cd_size, cd_offset = parse_eocd_tail(tail_bytes)
        print(f"[RemoteZIP] Fetching Central Directory ({cd_size / (1024 * 1024):.2f} MB) from {Path(url).name} ...")
        # Fetch in 16 MB chunks so progress is responsive and resilient
        chunks: list[bytes] = []
        chunk_sz = 16 * 1024 * 1024
        pos = cd_offset
        end_all = cd_offset + cd_size - 1
        while pos <= end_all:
            chunk_end = min(pos + chunk_sz - 1, end_all)
            chunks.append(_fetch_range(sess, url, pos, chunk_end, timeout=60))
            pos = chunk_end + 1
        cd_bytes = b"".join(chunks)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(cd_bytes)
        return parse_central_directory(cd_bytes)
    finally:
        if own_session:
            sess.close()


def fetch_remote_zip_entry(
    session: requests.Session,
    url: str,
    entry: ZipEntryMeta,
    extra_pad: int = 512,
) -> bytes:
    """Download and decompress a single ZIP entry using HTTP Range with automatic header-padding fallback."""
    start = entry.local_header_offset
    end = start + 30 + entry.fn_len + extra_pad + entry.comp_size - 1
    buf = _fetch_range(session, url, start, end, timeout=45)
    l_fn, l_ex = struct.unpack("<HH", buf[26:30])
    needed_len = 30 + l_fn + l_ex + entry.comp_size
    if needed_len > len(buf):
        buf = _fetch_range(session, url, start, start + needed_len - 1, timeout=45)
    return extract_entry_from_local_bytes(buf, entry)


def _fetch_hagrid_test_annotations(
    root: Path,
    needed_classes: list[str],
    session: requests.Session,
) -> dict[str, Path]:
    """
    Ensure `annotations/test/<cls>.json` files are available locally under `root/annotations_test/`.
    Reuses `data/hagrid_v2_annotations.zip` if present; otherwise fetches only the needed test JSONs via HTTP Range.
    """
    annot_out_dir = root / "annotations_test"
    annot_out_dir.mkdir(parents=True, exist_ok=True)

    result_paths: dict[str, Path] = {}
    missing_classes = []
    for cls in needed_classes:
        p = annot_out_dir / f"{cls}.json"
        if p.exists() and p.stat().st_size > 100:
            result_paths[cls] = p
        else:
            missing_classes.append(cls)

    if not missing_classes:
        return result_paths

    local_zip = DATA_DIR / "hagrid_v2_annotations.zip"
    if not local_zip.exists():
        local_zip = root / "annotations.zip"

    if local_zip.exists() and local_zip.stat().st_size > 600_000_000:
        with zipfile.ZipFile(local_zip, "r") as zf:
            for cls in missing_classes:
                entry_name = f"annotations/test/{cls}.json"
                data = zf.read(entry_name)
                p = annot_out_dir / f"{cls}.json"
                p.write_bytes(data)
                result_paths[cls] = p
        return result_paths

    cd_entries = load_remote_zip_central_directory(
        HAGRID_ANNOT_ZIP_URL,
        cache_path=root / "_annot_cd_cache.bin",
        session=session,
    )
    for cls in missing_classes:
        entry_name = f"annotations/test/{cls}.json"
        if entry_name not in cd_entries:
            raise KeyError(f"Missing {entry_name} in remote annotations.zip")
        data = fetch_remote_zip_entry(session, HAGRID_ANNOT_ZIP_URL, cd_entries[entry_name])
        p = annot_out_dir / f"{cls}.json"
        p.write_bytes(data)
        result_paths[cls] = p
        print(f"[HaGRIDv2] Cached {entry_name} ({len(data)/(1024*1024):.2f} MB)")

    return result_paths


def download_hagrid_v2_512_test(
    root: Path = HAGRID_TEST_ROOT,
    max_per_class: int = 0,
    max_workers: int = 64,
) -> Path:
    """
    Download the HaGRIDv2 512px Official Test Split (9 native classes + `no_gesture`)
    using ZIP64 HTTP Range requests and save `test_manifest.json`.
    `max_per_class=0` downloads the full official test split.
    """
    root = Path(root)
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "test_manifest.json"

    class_entries: list[tuple[int, str]] = []
    for pose_id, cls_list in HAGRID_TEST_CLASS_MAP.items():
        for cls in cls_list:
            class_entries.append((pose_id, cls))
    needed_classes = [cls for _, cls in class_entries]

    session = _make_retrying_session(pool_size=max_workers + 16)
    try:
        annot_paths = _fetch_hagrid_test_annotations(root, needed_classes, session)

        # Build target image list from official test annotations
        manifest_items: list[dict] = []
        for pose_id, hagrid_cls in class_entries:
            raw_json = json.loads(annot_paths[hagrid_cls].read_text(encoding="utf-8"))
            img_ids = sorted(raw_json.keys())
            if max_per_class > 0:
                img_ids = img_ids[:max_per_class]
            for img_id in img_ids:
                rec = raw_json[img_id]
                labels = rec.get("labels", [])
                lms_list = rec.get("hand_landmarks", [])
                gt_lms = None
                for lbl, lms in zip(labels, lms_list):
                    if lbl == hagrid_cls and lms and len(lms) == 21:
                        gt_lms = [[float(pt[0]), float(pt[1])] for pt in lms]
                        break
                local_img = images_dir / hagrid_cls / f"{img_id}.jpg"
                manifest_items.append(
                    {
                        "image_id": img_id,
                        "hagrid_cls": hagrid_cls,
                        "target_pose_id": int(pose_id),
                        "target_pose_name": "NO_GESTURE" if pose_id == -1 else POSE_CLASSES[pose_id],
                        "user_id": str(rec.get("user_id", img_id)),
                        "num_hands": len(labels),
                        "gt_landmarks": gt_lms,
                        "image_path": str(local_img),
                    }
                )

        # Check which images still need fetching
        pending: list[dict] = [
            item
            for item in manifest_items
            if not (Path(item["image_path"]).exists() and Path(item["image_path"]).stat().st_size > 100)
        ]

        if not pending:
            if manifest_path.exists():
                prev_backup = root / "test_manifest_prev.json"
                if not prev_backup.exists():
                    prev_backup.write_bytes(manifest_path.read_bytes())
            manifest_path.write_text(json.dumps(manifest_items, ensure_ascii=False), encoding="utf-8")
            print(f"[HaGRIDv2 Test] All {len(manifest_items):,} raw RGB test images already cached.")
            return manifest_path

        print(f"[HaGRIDv2 Test] Need to fetch {len(pending):,} / {len(manifest_items):,} 512px test images via ZIP64 Range ...")
        cd_entries = load_remote_zip_central_directory(
            HAGRID_512_ZIP_URL,
            cache_path=root / "_hagrid512_cd_cache.bin",
            session=session,
        )

        # Build fast suffix lookup: (hagrid_cls, filename_stem_with_ext) -> ZipEntryMeta
        suffix_index: dict[tuple[str, str], ZipEntryMeta] = {}
        needed_cls_set = set(needed_classes)
        for entry_name, meta in cd_entries.items():
            if meta.comp_size == 0 and entry_name.endswith("/"):
                continue
            parts = entry_name.strip("/").split("/")
            if len(parts) >= 2 and parts[-2] in needed_cls_set:
                suffix_index[(parts[-2], parts[-1])] = meta

        tasks: list[tuple[dict, ZipEntryMeta]] = []
        missing_in_zip = 0
        for item in pending:
            key = (item["hagrid_cls"], f"{item['image_id']}.jpg")
            meta = suffix_index.get(key)
            if meta is None:
                missing_in_zip += 1
                continue
            tasks.append((item, meta))

        if missing_in_zip > 0:
            print(f"[HaGRIDv2 Test] Note: {missing_in_zip} annotated entries were not found in ZIP64 CD.")
        if not tasks and missing_in_zip == len(pending):
            sample_names = list(cd_entries.keys())[:10]
            raise RuntimeError(f"Zero pending images matched in hagridv2_512.zip CD. Sample names: {sample_names}")

        tasks.sort(key=lambda pair: pair[1].local_header_offset)
        for cls in needed_classes:
            (images_dir / cls).mkdir(parents=True, exist_ok=True)

        def _download_one(pair: tuple[dict, ZipEntryMeta]) -> bool:
            item, meta = pair
            out_path = Path(item["image_path"])
            if out_path.exists() and out_path.stat().st_size > 100:
                return True
            for attempt in range(3):
                try:
                    jpg_bytes = fetch_remote_zip_entry(session, HAGRID_512_ZIP_URL, meta)
                    out_path.write_bytes(jpg_bytes)
                    return True
                except Exception:
                    if attempt == 2:
                        return False
                    time.sleep(0.4 * (attempt + 1))
            return False

        ok_count = 0
        fail_count = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_download_one, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="HaGRIDv2 512px Test", unit="img"):
                if fut.result():
                    ok_count += 1
                else:
                    fail_count += 1

        print(f"[HaGRIDv2 Test] Fetched {ok_count:,} images ({fail_count} failed).")
        # Keep only items that exist locally
        valid_manifest = [
            item
            for item in manifest_items
            if Path(item["image_path"]).exists() and Path(item["image_path"]).stat().st_size > 100
        ]
        if manifest_path.exists():
            prev_backup = root / "test_manifest_prev.json"
            if not prev_backup.exists():
                prev_backup.write_bytes(manifest_path.read_bytes())
        manifest_path.write_text(json.dumps(valid_manifest, ensure_ascii=False), encoding="utf-8")
        print(f"[HaGRIDv2 Test] Saved manifest ({len(valid_manifest):,} images) -> {manifest_path}")
        return manifest_path
    finally:
        session.close()


def load_hagrid_v2_test_manifest(root: Path = HAGRID_TEST_ROOT) -> list[dict]:
    """Load the cached HaGRIDv2 512px test manifest JSON."""
    manifest_path = Path(root) / "test_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"HaGRIDv2 test manifest not found at {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))
