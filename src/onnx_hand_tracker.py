"""
ONNX Runtime GPU Hand Tracker (DirectML / CUDA) using official OpenCV Zoo MediaPipe ONNX models:
- Stage 1: `palm_detection_mediapipe_2023feb.onnx` (BlazePalm 192x192)
- Stage 2: `handpose_estimation_mediapipe_2023feb.onnx` (21 hand landmarks 224x224)

Runs Stage 2 directly from temporally tracked palm landmarks while a hand is locked,
and only falls back to Stage 1 Palm Detection when no hand is currently tracked.
Returns 21 `(x, y)` pixel tuples in the input BGR frame coordinate space — a drop-in
replacement for `MediaPipeHandTracker`.
"""

from pathlib import Path
from typing import Optional
import urllib.request

import cv2
import numpy as np

from src.config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODELS_DIR,
)

PALM_DET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx"
)
HANDPOSE_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx"
)
PALM_DET_ONNX_PATH = MODELS_DIR / "palm_detection_mediapipe_2023feb.onnx"
HANDPOSE_ONNX_PATH = MODELS_DIR / "handpose_estimation_mediapipe_2023feb.onnx"

# Anatomical palm subset indices inside the 21-point MediaPipe hand skeleton
PALM_LANDMARK_IDS: tuple[int, ...] = (0, 5, 9, 13, 17, 1, 2)


def _download_file(url: str, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not target_path.exists() or target_path.stat().st_size < 100_000:
        print(f"[ONNX-GPU] Downloading {target_path.name} to {target_path} ...")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        target_path.write_bytes(data)
        print(f"[ONNX-GPU] Downloaded {target_path.name} ({len(data):,} bytes)")
    return target_path


def ensure_onnx_hand_models(
    palm_path: Path = PALM_DET_ONNX_PATH,
    handpose_path: Path = HANDPOSE_ONNX_PATH,
) -> tuple[Path, Path]:
    """Ensure both OpenCV Zoo MediaPipe ONNX models exist locally."""
    return (
        _download_file(PALM_DET_ONNX_URL, Path(palm_path)),
        _download_file(HANDPOSE_ONNX_URL, Path(handpose_path)),
    )


def _generate_palm_anchors() -> np.ndarray:
    """
    Generate the exact 2016 BlazePalm 192x192 normalized anchor centers (x, y) in [0, 1]:
    - 24x24 feature map with 2 anchors/cell = 1152
    - 12x12 feature map with 6 anchors/cell = 864
    """
    anchors = []
    for grid, num_anchors in ((24, 2), (12, 6)):
        step = 1.0 / float(grid)
        for gy in range(grid):
            cy = (gy + 0.5) * step
            for gx in range(grid):
                cx = (gx + 0.5) * step
                for _ in range(num_anchors):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


def _check_gpu_runtime(require_gpu: bool = True):
    """Fail fast before downloading ONNX models if onnxruntime or GPU EP is absent."""
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if require_gpu and not any(p in available for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        raise RuntimeError(
            f"No GPU ExecutionProvider available (found: {sorted(available)}). "
            "Install onnxruntime-directml or onnxruntime-gpu."
        )


def _create_ort_session(model_path: Path, require_gpu: bool = True):
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    providers = [p for p in preferred if p in available]
    if require_gpu and not any(p in providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        raise RuntimeError(
            f"No GPU ExecutionProvider available (found: {sorted(available)}). "
            "Install onnxruntime-directml or onnxruntime-gpu."
        )

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Required by DirectML to avoid memory-pattern arena glitches
    sess_options.enable_mem_pattern = False

    session = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)
    active_providers = session.get_providers()
    if require_gpu and not any(p in active_providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        raise RuntimeError(
            f"ONNX Runtime fell back to CPU only ({active_providers}); GPU EP failed to initialize."
        )
    return session


class OnnxHandTracker:
    """
    Drop-in GPU-accelerated 21-landmark hand tracker backed by ONNX Runtime
    (CUDAExecutionProvider / DmlExecutionProvider).
    """

    PALM_BOX_PRE_SHIFT_VECTOR = np.array([0.0, 0.0], dtype=np.float32)
    PALM_BOX_PRE_ENLARGE_FACTOR = 4.0
    PALM_BOX_SHIFT_VECTOR = np.array([0.0, -0.4], dtype=np.float32)
    PALM_BOX_ENLARGE_FACTOR = 3.0

    def __init__(
        self,
        max_num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        inference_width: int = 224,
        inference_height: int = 224,
        require_gpu: bool = True,
        palm_model_path: Optional[Path] = None,
        handpose_model_path: Optional[Path] = None,
    ):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.inference_width = max(int(inference_width), 96)
        self.inference_height = max(int(inference_height), 96)

        _check_gpu_runtime(require_gpu=require_gpu)

        palm_p, handpose_p = ensure_onnx_hand_models(
            palm_path=palm_model_path or PALM_DET_ONNX_PATH,
            handpose_path=handpose_model_path or HANDPOSE_ONNX_PATH,
        )

        self._palm_session = _create_ort_session(palm_p, require_gpu=require_gpu)
        self._handpose_session = _create_ort_session(handpose_p, require_gpu=require_gpu)

        self._palm_input_name = self._palm_session.get_inputs()[0].name
        self._handpose_input_name = self._handpose_session.get_inputs()[0].name

        # Bind outputs by exact shape so output order never causes silent mismatches
        palm_outs = self._palm_session.get_outputs()
        self._palm_reg_name = next(o.name for o in palm_outs if list(o.shape[-2:]) == [2016, 18])
        self._palm_cls_name = next(o.name for o in palm_outs if list(o.shape[-2:]) == [2016, 1])

        hp_outs = self._handpose_session.get_outputs()
        self._hp_landmarks_name = next(
            o.name for o in hp_outs if o.shape[-1] == 63 and "3" not in o.name
        )
        # Prefer Identity_1 for confidence score (Identity_1 = score, Identity_2 = handedness)
        score_candidates = [o.name for o in hp_outs if list(o.shape) == [1, 1]]
        self._hp_conf_name = "Identity_1" if "Identity_1" in score_candidates else score_candidates[0]

        self._palm_input_size = np.array([192, 192], dtype=np.int32)
        self._hp_input_size = np.array([224, 224], dtype=np.int32)
        self._anchors = _generate_palm_anchors()
        self._tracked_palm: Optional[np.ndarray] = None

        providers = self._handpose_session.get_providers()
        self.provider_name = providers[0] if providers else "CPUExecutionProvider"
        is_gpu = self.provider_name in ("CUDAExecutionProvider", "DmlExecutionProvider")
        self.active_backend = f"{'gpu' if is_gpu else 'cpu'} ({self.provider_name})"

    def set_inference_size(self, width: int, height: Optional[int] = None):
        """Accept Power Profile resize calls cleanly (ONNX graphs keep fixed native 192/224 shapes)."""
        self.inference_width = max(int(width), 96)
        self.inference_height = max(int(width if height is None else height), 96)

    def _preprocess_palm(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pad_bias = np.array([0.0, 0.0], dtype=np.float32)
        ratio = float(min(self._palm_input_size / np.array(image_bgr.shape[:2], dtype=np.float32)))
        work = image_bgr
        if work.shape[0] != self._palm_input_size[0] or work.shape[1] != self._palm_input_size[1]:
            ratio_h = max(int(work.shape[0] * ratio), 1)
            ratio_w = max(int(work.shape[1] * ratio), 1)
            work = cv2.resize(work, (ratio_w, ratio_h), interpolation=cv2.INTER_LINEAR)
            pad_h = int(self._palm_input_size[0]) - ratio_h
            pad_w = int(self._palm_input_size[1]) - ratio_w
            left = pad_w // 2
            top = pad_h // 2
            right = pad_w - left
            bottom = pad_h - top
            pad_bias[0] = left
            pad_bias[1] = top
            work = cv2.copyMakeBorder(work, top, bottom, left, right, cv2.BORDER_CONSTANT, None, (0, 0, 0))
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) * (1.0 / 255.0))[np.newaxis, :, :, :]
        pad_bias_px = (pad_bias / max(ratio, 1e-6)).astype(np.int32)
        return blob, pad_bias_px

    def _detect_palm(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        h, w, _ = image_bgr.shape
        blob, pad_bias = self._preprocess_palm(image_bgr)
        reg_out, cls_out = self._palm_session.run(
            [self._palm_reg_name, self._palm_cls_name],
            {self._palm_input_name: blob},
        )
        logits = np.clip(cls_out[0, :, 0].astype(np.float64), -80.0, 80.0)
        scores = 1.0 / (1.0 + np.exp(-logits))

        cand_mask = scores >= self.min_detection_confidence
        if not np.any(cand_mask):
            return None

        cand_indices = np.flatnonzero(cand_mask)
        cand_scores = scores[cand_indices]
        cand_reg = reg_out[0, cand_indices, :]
        cand_anchors = self._anchors[cand_indices]

        scale = float(max(w, h))
        cxy = cand_reg[:, :2] / self._palm_input_size + cand_anchors
        wh = cand_reg[:, 2:4] / self._palm_input_size
        xy1 = (cxy - 0.5 * wh) * scale - pad_bias
        xy2 = (cxy + 0.5 * wh) * scale - pad_bias

        boxes_xywh = np.column_stack([xy1[:, 0], xy1[:, 1], np.maximum(xy2[:, 0] - xy1[:, 0], 1.0), np.maximum(xy2[:, 1] - xy1[:, 1], 1.0)])
        keep_idx = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            cand_scores.tolist(),
            self.min_detection_confidence,
            0.3,
        )
        if len(keep_idx) == 0:
            return None

        keep_arr = np.asarray(keep_idx, dtype=np.int64).reshape(-1)
        best_local = keep_arr[int(np.argmax(cand_scores[keep_arr]))]

        best_box = np.concatenate([xy1[best_local], xy2[best_local]], axis=0)
        lm_delta = cand_reg[best_local, 4:18].reshape(7, 2) / self._palm_input_size
        best_landmarks = (lm_delta + cand_anchors[best_local]) * scale - pad_bias
        return np.r_[best_box, best_landmarks.reshape(-1), float(cand_scores[best_local])]

    def _crop_and_pad_from_palm(
        self, image: np.ndarray, palm_bbox: np.ndarray, for_rotation: bool = False
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        wh_palm = palm_bbox[1] - palm_bbox[0]
        shift_vec = self.PALM_BOX_PRE_SHIFT_VECTOR if for_rotation else self.PALM_BOX_SHIFT_VECTOR
        shifted = palm_bbox + shift_vec * wh_palm

        center = 0.5 * (shifted[0] + shifted[1])
        enlarge = self.PALM_BOX_PRE_ENLARGE_FACTOR if for_rotation else self.PALM_BOX_ENLARGE_FACTOR
        half_sz = 0.5 * (shifted[1] - shifted[0]) * enlarge

        box = np.array([center - half_sz, center + half_sz], dtype=np.int32)
        box[:, 0] = np.clip(box[:, 0], 0, image.shape[1])
        box[:, 1] = np.clip(box[:, 1], 0, image.shape[0])

        cropped = image[box[0, 1] : box[1, 1], box[0, 0] : box[1, 0], :]
        if cropped.shape[0] < 2 or cropped.shape[1] < 2:
            return None

        if for_rotation:
            side_len = int(np.ceil(np.linalg.norm(cropped.shape[:2])))
        else:
            side_len = int(max(cropped.shape[:2]))
        if side_len < 2:
            return None

        pad_h = max(side_len - cropped.shape[0], 0)
        pad_w = max(side_len - cropped.shape[1], 0)
        left = pad_w // 2
        top = pad_h // 2
        padded = cv2.copyMakeBorder(
            cropped, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, None, (0, 0, 0)
        )
        bias = box[0] - np.array([left, top], dtype=np.int32)
        return padded, box, bias

    def _estimate_handpose(
        self, image_bgr: np.ndarray, palm: np.ndarray
    ) -> Optional[list[tuple[float, float]]]:
        palm_bbox = palm[0:4].reshape(2, 2).copy()
        crop_res = self._crop_and_pad_from_palm(image_bgr, palm_bbox, for_rotation=True)
        if crop_res is None:
            return None
        work_bgr, palm_bbox, pad_bias = crop_res
        work_rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)

        palm_bbox_local = palm_bbox.astype(np.float32) - pad_bias
        palm_landmarks = palm[4:18].reshape(7, 2).astype(np.float32) - pad_bias

        p1 = palm_landmarks[0]  # wrist (id 0)
        p2 = palm_landmarks[2]  # middle MCP (id 9)
        radians = np.pi / 2.0 - np.arctan2(-(p2[1] - p1[1]), p2[0] - p1[0])
        radians = radians - 2.0 * np.pi * np.floor((radians + np.pi) / (2.0 * np.pi))
        angle = float(np.rad2deg(radians))

        center_palm = 0.5 * (palm_bbox_local[0] + palm_bbox_local[1])
        rot_mat = cv2.getRotationMatrix2D((float(center_palm[0]), float(center_palm[1])), angle, 1.0)
        rotated_img = cv2.warpAffine(work_rgb, rot_mat, (work_rgb.shape[1], work_rgb.shape[0]))

        homog = np.c_[palm_landmarks, np.ones(palm_landmarks.shape[0], dtype=np.float32)]
        rot_palm_lms = np.vstack([homog @ rot_mat[0], homog @ rot_mat[1]])  # shape (2, 7)
        rot_palm_bbox = np.array(
            [np.amin(rot_palm_lms, axis=1), np.amax(rot_palm_lms, axis=1)],
            dtype=np.float32,
        )

        crop2_res = self._crop_and_pad_from_palm(rotated_img, rot_palm_bbox, for_rotation=False)
        if crop2_res is None:
            return None
        hand_crop, rot_palm_bbox, _ = crop2_res

        blob = cv2.resize(
            hand_crop, (int(self._hp_input_size[0]), int(self._hp_input_size[1])), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        blob = (blob * (1.0 / 255.0))[np.newaxis, :, :, :]

        landmarks_out, conf_out = self._handpose_session.run(
            [self._hp_landmarks_name, self._hp_conf_name],
            {self._handpose_input_name: blob},
        )
        conf = float(conf_out[0][0])
        if conf < self.min_tracking_confidence:
            return None

        landmarks = landmarks_out[0].reshape(21, 3).astype(np.float32)
        wh_rot_palm = rot_palm_bbox[1] - rot_palm_bbox[0]
        scale_factor = float(np.max(wh_rot_palm / self._hp_input_size))
        landmarks[:, :2] = (landmarks[:, :2] - self._hp_input_size * 0.5) * scale_factor

        coords_rot = cv2.getRotationMatrix2D((0.0, 0.0), angle, 1.0)
        rot_xy = landmarks[:, :2] @ coords_rot[:, :2]

        rot_comp = np.array([[rot_mat[0, 0], rot_mat[1, 0]], [rot_mat[0, 1], rot_mat[1, 1]]], dtype=np.float64)
        trans_comp = np.array([rot_mat[0, 2], rot_mat[1, 2]], dtype=np.float64)
        inv_trans = np.array([-(rot_comp[0] @ trans_comp), -(rot_comp[1] @ trans_comp)], dtype=np.float64)
        inv_rot = np.c_[rot_comp, inv_trans]

        center = np.append(0.5 * (rot_palm_bbox[0] + rot_palm_bbox[1]), 1.0)
        orig_center = np.array([center @ inv_rot[0], center @ inv_rot[1]], dtype=np.float32)
        xy = rot_xy + orig_center + pad_bias

        return [(float(pt[0]), float(pt[1])) for pt in xy]

    @staticmethod
    def _palm_from_landmarks(landmarks_px: list[tuple[float, float]]) -> np.ndarray:
        pts = np.asarray([landmarks_px[i] for i in PALM_LANDMARK_IDS], dtype=np.float32)
        xy1 = np.amin(pts, axis=0)
        xy2 = np.amax(pts, axis=0)
        return np.r_[xy1, xy2, pts.reshape(-1), 1.0]

    def detect(self, frame_bgr: np.ndarray, draw: bool = True) -> tuple[Optional[list[tuple[float, float]]], np.ndarray]:
        """
        Detect 21 hand landmarks on `frame_bgr` using GPU ONNX sessions.
        Uses temporal palm tracking when a hand was detected in the previous frame
        to avoid running Stage 1 BlazePalm every frame.
        """
        landmarks_px: Optional[list[tuple[float, float]]] = None

        if self._tracked_palm is not None:
            landmarks_px = self._estimate_handpose(frame_bgr, self._tracked_palm)
            if landmarks_px is None:
                self._tracked_palm = None

        if landmarks_px is None:
            palm = self._detect_palm(frame_bgr)
            if palm is not None:
                landmarks_px = self._estimate_handpose(frame_bgr, palm)

        if landmarks_px is not None:
            self._tracked_palm = self._palm_from_landmarks(landmarks_px)
            if draw:
                self.draw_skeleton(frame_bgr, landmarks_px)
        else:
            self._tracked_palm = None

        return landmarks_px, frame_bgr

    @staticmethod
    def draw_skeleton(frame_bgr: np.ndarray, landmarks_px: list[tuple[float, float]]) -> None:
        from src.hand_tracker import MediaPipeHandTracker
        MediaPipeHandTracker.draw_skeleton(frame_bgr, landmarks_px)

    def close(self):
        self._tracked_palm = None
        self._palm_session = None
        self._handpose_session = None
