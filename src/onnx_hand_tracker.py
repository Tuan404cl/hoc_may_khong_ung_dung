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
import time
from typing import Optional, Sequence
import urllib.request

import cv2
import numpy as np

from src.config import (
    DEFAULT_LANDMARK_SMOOTHING,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODELS_DIR,
)
from src.smoothing import LandmarkOneEuroSmoother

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
        enable_landmark_smoothing: bool = DEFAULT_LANDMARK_SMOOTHING,
    ):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.inference_width = max(int(inference_width), 96)
        self.inference_height = max(int(inference_height), 96)
        self.enable_landmark_smoothing = bool(enable_landmark_smoothing)
        self._landmark_smoother = LandmarkOneEuroSmoother(enabled=self.enable_landmark_smoothing)
        self._world_smoother = LandmarkOneEuroSmoother(enabled=self.enable_landmark_smoothing)
        self.last_landmarks_3d: Optional[list[tuple[float, float, float]]] = None
        self.last_world_landmarks: Optional[list[tuple[float, float, float]]] = None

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
        self._hp_world_name = next(
            (o.name for o in hp_outs if o.shape[-1] == 63 and o.name != self._hp_landmarks_name),
            None,
        )
        # Prefer Identity_1 for confidence score (Identity_1 = score, Identity_2 = handedness)
        score_candidates = [o.name for o in hp_outs if list(o.shape) == [1, 1]]
        self._hp_conf_name = "Identity_1" if "Identity_1" in score_candidates else score_candidates[0]

        self._palm_input_size = np.array([192, 192], dtype=np.int32)
        self._hp_input_size = np.array([224, 224], dtype=np.int32)
        self._anchors = _generate_palm_anchors()
        self._tracked_palm: Optional[tuple[float, float, float, float]] = None
        self._last_hand_anchor_xy: Optional[tuple[float, float]] = None
        self._last_hand_anchor_t: float = 0.0

        providers = self._handpose_session.get_providers()
        self.provider_name = providers[0] if providers else "CPUExecutionProvider"
        is_gpu = self.provider_name in ("CUDAExecutionProvider", "DmlExecutionProvider")
        self.active_backend = f"{'gpu' if is_gpu else 'cpu'} ({self.provider_name})"

    def set_inference_size(self, width: int, height: Optional[int] = None):
        """Accept Power Profile resize calls cleanly (ONNX graphs keep fixed native 192/224 shapes)."""
        self.inference_width = max(int(width), 96)
        self.inference_height = max(int(width if height is None else height), 96)

    def set_landmark_smoothing(self, enabled: bool):
        """Enable or disable 21-landmark One-Euro post-smoothing."""
        self.enable_landmark_smoothing = bool(enabled)
        self._landmark_smoother.set_enabled(self.enable_landmark_smoothing)
        self._world_smoother.set_enabled(self.enable_landmark_smoothing)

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

    def _detect_palm(
        self,
        image_bgr: np.ndarray,
        preferred_xy: Optional[tuple[float, float]] = None,
    ) -> Optional[np.ndarray]:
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
        if len(keep_arr) > 1 and preferred_xy is not None:
            centers = 0.5 * (xy1[keep_arr] + xy2[keep_arr])
            sizes = np.maximum(xy2[keep_arr, 0] - xy1[keep_arr, 0], xy2[keep_arr, 1] - xy1[keep_arr, 1])
            dists = np.hypot(centers[:, 0] - preferred_xy[0], centers[:, 1] - preferred_xy[1])
            nearest_idx = int(np.argmin(dists))
            max_match_dist = 2.5 * max(float(sizes[nearest_idx]), 40.0)
            if float(dists[nearest_idx]) <= max_match_dist:
                best_local = keep_arr[nearest_idx]

        best_box = np.concatenate([xy1[best_local], xy2[best_local]], axis=0)
        lm_delta = cand_reg[best_local, 4:18].reshape(7, 2) / self._palm_input_size
        best_landmarks = (lm_delta + cand_anchors[best_local]) * scale - pad_bias
        return np.r_[best_box, best_landmarks.reshape(-1), float(cand_scores[best_local])]

    @staticmethod
    def _roi_from_palm(palm: np.ndarray) -> tuple[float, float, float, float]:
        """Compute rotated square ROI `(cx, cy, box_size, rad)` from Stage 1 BlazePalm detection."""
        x1, y1, x2, y2 = float(palm[0]), float(palm[1]), float(palm[2]), float(palm[3])
        lms7 = palm[4:18].reshape(7, 2)
        p1, p2 = lms7[0], lms7[2]
        rad = float(np.pi / 2.0 - np.arctan2(-(p2[1] - p1[1]), p2[0] - p1[0]))
        rad = rad - 2.0 * float(np.pi) * float(np.floor((rad + np.pi) / (2.0 * np.pi)))
        long_side = max(x2 - x1, y2 - y1, 10.0)
        cx0, cy0 = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        shift = -0.5 * long_side
        cx = cx0 - shift * float(np.sin(rad))
        cy = cy0 + shift * float(np.cos(rad))
        return float(cx), float(cy), float(long_side * 2.6), float(rad)

    @staticmethod
    def _roi_from_landmarks(landmarks_px: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
        """Compute Google HandLandmarksToRect-style rotated square ROI from all 21 landmarks."""
        pts = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
        p0 = pts[0]
        p_knuckle = 0.5 * (0.5 * (pts[5] + pts[17]) + pts[9])
        rad = float(np.pi / 2.0 - np.arctan2(-(p_knuckle[1] - p0[1]), p_knuckle[0] - p0[0]))
        rad = rad - 2.0 * float(np.pi) * float(np.floor((rad + np.pi) / (2.0 * np.pi)))
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rx = pts[:, 0] * c + pts[:, 1] * s
        ry = -pts[:, 0] * s + pts[:, 1] * c
        min_x, max_x = float(rx.min()), float(rx.max())
        min_y, max_y = float(ry.min()), float(ry.max())
        w_r, h_r = max_x - min_x, max_y - min_y
        cx_r = 0.5 * (min_x + max_x)
        cy_r = 0.5 * (min_y + max_y) - 0.1 * h_r
        cx = cx_r * c - cy_r * s
        cy = cx_r * s + cy_r * c
        box_size = max(w_r, h_r, 10.0) * 1.65
        return float(cx), float(cy), float(box_size), float(rad)

    def _estimate_handpose_roi(
        self, image_bgr: np.ndarray, roi: tuple[float, float, float, float]
    ) -> Optional[tuple[list[tuple[float, float, float]], Optional[list[tuple[float, float, float]]]]]:
        cx, cy, box_size, rad = roi
        hp_size = float(self._hp_input_size[0])
        half = 0.5 * hp_size
        s = hp_size / max(box_size, 1.0)
        c0, s0 = float(np.cos(rad)), float(np.sin(rad))
        c_s, sn_s = c0 * s, s0 * s
        M = np.array(
            [[c_s, sn_s, half - c_s * cx - sn_s * cy], [-sn_s, c_s, half + sn_s * cx - c_s * cy]],
            dtype=np.float32,
        )
        crop_bgr = cv2.warpAffine(
            image_bgr,
            M,
            (int(hp_size), int(hp_size)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        blob = (crop_rgb.astype(np.float32) * (1.0 / 255.0))[np.newaxis, :, :, :]

        run_names = [self._hp_landmarks_name, self._hp_conf_name]
        if self._hp_world_name is not None:
            run_names.append(self._hp_world_name)
        outs = self._handpose_session.run(
            run_names,
            {self._handpose_input_name: blob},
        )
        landmarks_out, conf_out = outs[0], outs[1]
        world_out = outs[2] if len(outs) > 2 else None
        conf = float(conf_out[0][0])
        if conf < self.min_tracking_confidence:
            return None

        landmarks = landmarks_out[0].reshape(21, 3).astype(np.float64)
        inv_s = box_size / hp_size
        dx_c = (landmarks[:, 0] - half) * inv_s
        dy_c = (landmarks[:, 1] - half) * inv_s
        x_img = c0 * dx_c - s0 * dy_c + cx
        y_img = s0 * dx_c + c0 * dy_c + cy
        z_px = landmarks[:, 2] * inv_s

        raw_3d = [(float(x_img[i]), float(y_img[i]), float(z_px[i])) for i in range(21)]
        raw_world: Optional[list[tuple[float, float, float]]] = None
        if world_out is not None:
            world = world_out[0].reshape(21, 3).astype(np.float64)
            wx = c0 * world[:, 0] - s0 * world[:, 1]
            wy = s0 * world[:, 0] + c0 * world[:, 1]
            raw_world = [(float(wx[i]), float(wy[i]), float(world[i, 2])) for i in range(21)]
        return raw_3d, raw_world

    def detect(self, frame_bgr: np.ndarray, draw: bool = True) -> tuple[Optional[list[tuple[float, float]]], np.ndarray]:
        """
        Detect 21 hand landmarks on `frame_bgr` using GPU ONNX sessions.
        Uses temporal 21-landmark ROI tracking when a hand was detected in the previous frame
        to avoid running Stage 1 BlazePalm every frame.
        Also populates `self.last_landmarks_3d` and `self.last_world_landmarks`.
        """
        est: Optional[tuple[list[tuple[float, float, float]], Optional[list[tuple[float, float, float]]]]] = None

        if self._tracked_palm is not None:
            est = self._estimate_handpose_roi(frame_bgr, self._tracked_palm)
            if est is None:
                self._tracked_palm = None

        if est is None:
            now_t = time.monotonic()
            preferred_xy = (
                self._last_hand_anchor_xy
                if self._last_hand_anchor_xy is not None and (now_t - self._last_hand_anchor_t) <= 0.6
                else None
            )
            palm = self._detect_palm(frame_bgr, preferred_xy=preferred_xy)
            if palm is not None:
                est = self._estimate_handpose_roi(frame_bgr, self._roi_from_palm(palm))

        landmarks_px: Optional[list[tuple[float, float]]] = None
        if est is not None:
            raw_3d, raw_world = est
            # Keep next-frame crop tracking driven by unsmoothed raw 21-landmark ROI for zero crop lag
            self._tracked_palm = self._roi_from_landmarks(raw_3d)
            self._last_hand_anchor_xy = (
                0.5 * (raw_3d[5][0] + raw_3d[9][0]),
                0.5 * (raw_3d[5][1] + raw_3d[9][1]),
            )
            self._last_hand_anchor_t = time.monotonic()
            smoothed_3d = self._landmark_smoother.update(raw_3d)
            self.last_landmarks_3d = [(float(pt[0]), float(pt[1]), float(pt[2])) for pt in smoothed_3d]
            landmarks_px = [(pt[0], pt[1]) for pt in self.last_landmarks_3d]
            if raw_world is not None:
                smoothed_world = self._world_smoother.update(raw_world)
                self.last_world_landmarks = [(float(pt[0]), float(pt[1]), float(pt[2])) for pt in smoothed_world]
            else:
                self._world_smoother.reset()
                self.last_world_landmarks = None
            if draw:
                self.draw_skeleton(frame_bgr, landmarks_px)
        else:
            self._tracked_palm = None
            self.last_landmarks_3d = None
            self.last_world_landmarks = None

        return landmarks_px, frame_bgr

    @staticmethod
    def draw_skeleton(frame_bgr: np.ndarray, landmarks_px: list[tuple[float, float]]) -> None:
        from src.hand_tracker import MediaPipeHandTracker
        MediaPipeHandTracker.draw_skeleton(frame_bgr, landmarks_px)

    def close(self):
        self._tracked_palm = None
        self._last_hand_anchor_xy = None
        self._landmark_smoother.reset()
        self._world_smoother.reset()
        self.last_landmarks_3d = None
        self.last_world_landmarks = None
        self._palm_session = None
        self._handpose_session = None
