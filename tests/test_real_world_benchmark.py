import io
import struct
import zipfile
import zlib

import pytest

from src.benchmark_datasets import (
    ZipEntryMeta,
    build_frame_label_array,
    extract_entry_from_local_bytes,
    parse_central_directory,
    parse_eocd_tail,
    parse_ipn_annot_list,
    parse_ipn_video_list,
)
from src.controller import VirtualMouseController
from src.download_dataset import generate_clean_pose_landmarks
from src.eval_real_world_benchmark import MODEL_KEYS, compute_ipn_metrics_from_logs
from src.features import extract_features
from src.models import get_model_module


def test_ipn_hand_parsers_and_frame_label_mapping(tmp_path):
    vlist = tmp_path / "Video_TestList.txt"
    vlist.write_text("1CM1_1_R_#217\t10\n2CM1_2_R_#300\t6\n", encoding="utf-8")

    alist = tmp_path / "Annot_TestList.txt"
    alist.write_text(
        "1CM1_1_R_#217,D0X,1,1,2,2\n"
        "1CM1_1_R_#217,B0A,2,3,6,4\n"
        "1CM1_1_R_#217,G10,13,7,9,3\n",
        encoding="utf-8",
    )

    videos = parse_ipn_video_list(vlist)
    assert videos == [("1CM1_1_R_#217", 10), ("2CM1_2_R_#300", 6)]

    annots = parse_ipn_annot_list(alist)
    assert len(annots["1CM1_1_R_#217"]) == 3

    frame_labels = build_frame_label_array(annots["1CM1_1_R_#217"], total_frames=10)
    assert frame_labels == [
        "D0X",
        "D0X",
        "B0A",
        "B0A",
        "B0A",
        "B0A",
        "G10",
        "G10",
        "G10",
        "D0X",
    ]


def test_zip_and_zip64_central_directory_and_entry_extraction():
    # 1. Real standard deflated ZIP buffer
    buf = io.BytesIO()
    payload = b"hello-hagrid-raw-rgb-test-entry-" * 20
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("HaGRIDv2_dataset_512/one/sample_01.jpg", payload)
    raw_zip = buf.getvalue()

    cd_size, cd_offset = parse_eocd_tail(raw_zip)
    entries = parse_central_directory(raw_zip[cd_offset : cd_offset + cd_size])
    meta = entries["HaGRIDv2_dataset_512/one/sample_01.jpg"]
    extracted = extract_entry_from_local_bytes(raw_zip[meta.local_header_offset :], meta)
    assert extracted == payload

    # 2. Synthetic ZIP64 Central Directory entry with 0xFFFFFFFF placeholders + extra field 0x0001
    fname = b"HaGRIDv2_dataset_512/fist/big_offset.jpg"
    big_uncomp = 5_000_000_123
    big_comp = 4_000_000_456
    big_offset = 120_000_000_789
    extra_64 = struct.pack("<HHQQQ", 0x0001, 24, big_uncomp, big_comp, big_offset)

    cd_header = bytearray(46)
    cd_header[0:4] = b"PK\x01\x02"
    struct.pack_into("<H", cd_header, 10, 8)
    struct.pack_into("<III", cd_header, 16, 0x12345678, 0xFFFFFFFF, 0xFFFFFFFF)
    struct.pack_into("<HHH", cd_header, 28, len(fname), len(extra_64), 0)
    struct.pack_into("<I", cd_header, 42, 0xFFFFFFFF)
    cd_bytes = bytes(cd_header) + fname + extra_64

    parsed64 = parse_central_directory(cd_bytes)
    meta64 = parsed64[fname.decode("utf-8")]
    assert isinstance(meta64, ZipEntryMeta)
    assert meta64.uncomp_size == big_uncomp
    assert meta64.comp_size == big_comp
    assert meta64.local_header_offset == big_offset

    # 3. Synthetic ZIP64 EOCD tail
    z64_eocd = bytearray(56)
    z64_eocd[0:4] = b"PK\x06\x06"
    struct.pack_into("<QQ", z64_eocd, 40, 156_000_000, 128_000_000_000)
    parsed_cd_sz, parsed_cd_off = parse_eocd_tail(b"\x00" * 32 + bytes(z64_eocd))
    assert parsed_cd_sz == 156_000_000
    assert parsed_cd_off == 128_000_000_000


def test_ipn_metrics_and_controller_integration():
    models = {}
    for k in MODEL_KEYS:
        mod = get_model_module(k)
        mod.load_trained()
        models[k] = mod

    clock = {"t": 0.0}
    controllers = {
        k: VirtualMouseController(
            screen_width=1920,
            screen_height=1080,
            camera_width=640,
            camera_height=480,
            dry_run=True,
            time_fn=lambda: clock["t"],
        )
        for k in MODEL_KEYS
    }

    # Build a synthetic sequence: 10 frames D0X (fist + relaxed idle) -> 12 frames B0A (point) -> 10 frames B0B (two-finger)
    sequence = (
        [("D0X", generate_clean_pose_landmarks(9))] * 5
        + [("D0X", generate_clean_pose_landmarks(10))] * 5
        + [("B0A", generate_clean_pose_landmarks(0))] * 12
        + [("B0B", generate_clean_pose_landmarks(3))] * 10
    )

    frame_logs = []
    for idx, (gt_ipn, lms) in enumerate(sequence):
        clock["t"] = idx / 30.0
        feats = extract_features(lms)
        preds, confs, c_poses, c_acts = {}, {}, {}, {}
        for k, mod in models.items():
            pid, conf = mod.predict_pose(feats)
            preds[k] = pid
            confs[k] = conf
            cout = controllers[k].process_frame(pid, lms, conf)
            c_poses[k] = cout["pose_id"]
            c_acts[k] = str(cout["action"])
        frame_logs.append(
            {
                "gt_ipn": gt_ipn,
                "fps": 30.0,
                "detected": True,
                "preds": preds,
                "confs": confs,
                "ctrl_poses": c_poses,
                "ctrl_actions": c_acts,
            }
        )

    # Create segment logs matching the synthetic sequence
    seg_defs = [("D0X", 0, 10), ("B0A", 10, 22), ("B0B", 22, 32)]
    seg_logs = []
    for lbl, s_i, e_i in seg_defs:
        sl = frame_logs[s_i:e_i]
        raw_sw, ctrl_sw, exp_emit = {}, {}, {}
        for k in MODEL_KEYS:
            r_seq = [fr["preds"][k] for fr in sl]
            c_seq = [fr["ctrl_poses"][k] for fr in sl if fr["ctrl_poses"][k] is not None]
            raw_sw[k] = sum(1 for a, b in zip(r_seq, r_seq[1:]) if a != b)
            ctrl_sw[k] = sum(1 for a, b in zip(c_seq, c_seq[1:]) if a != b)
            acts = {fr["ctrl_actions"][k] for fr in sl}
            if lbl == "B0A":
                exp_emit[k] = "CURSOR_MOVE" in acts
            elif lbl == "B0B":
                exp_emit[k] = bool(acts & {"SCROLL_VERTICAL", "SCROLL_HORIZONTAL", "SCROLL_READY"})
            else:
                exp_emit[k] = False
        seg_logs.append(
            {
                "gt_ipn": lbl,
                "fps": 30.0,
                "n_frames": len(sl),
                "raw_switches": raw_sw,
                "ctrl_switches": ctrl_sw,
                "expected_action_emitted": exp_emit,
            }
        )

    res = compute_ipn_metrics_from_logs(frame_logs, seg_logs)
    assert res["total_frames"] == 32
    assert res["overall_detection_rate_pct"] == 100.0
    for key in ("lr", "svm"):
        assert res["models"][key]["semantic_overlap"]["raw_accuracy_pct"] >= 95.0
        assert res["models"][key]["d0x_non_gesture_fpr"]["ctrl_os_triggers_count"] == 0
        assert res["models"][key]["dynamic_segment_action_rates"]["B0A"]["rate_pct"] == 100.0
