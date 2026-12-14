import threading
import time
import numpy as np
from src.hand_tracker import MediaPipeHandTracker, ThreadedCameraCapture


def test_mediapipe_hand_tracker_initializes_and_processes_frame():
    tracker = MediaPipeHandTracker()
    tracker.set_inference_size(192)
    assert tracker.inference_width == 192 and tracker.inference_height == 192
    blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks_px, annotated = tracker.detect(blank_bgr, draw=True)
    assert landmarks_px is None
    assert annotated.shape == (480, 640, 3)
    tracker.close()


def test_threaded_camera_read_if_new_skips_duplicates_and_flips():
    cam = ThreadedCameraCapture.__new__(ThreadedCameraCapture)
    cam._lock = threading.Lock()
    cam._ok = True
    raw = np.zeros((4, 6, 3), dtype=np.uint8)
    raw[0, 0] = (10, 20, 30)  # top-left before horizontal flip -> top-right after flip
    cam._latest_frame = raw
    cam._frame_id = 5

    ok1, frame1, fid1 = cam.read_if_new(-1)
    assert ok1 is True and fid1 == 5 and frame1 is not None
    assert tuple(frame1[0, 5]) == (10, 20, 30)

    # Same frame_id must be skipped without allocating or flipping
    ok2, frame2, fid2 = cam.read_if_new(fid1)
    assert ok2 is False and frame2 is None and fid2 == 5

    cam._frame_id = 6
    ok3, frame3, fid3 = cam.read_if_new(fid2)
    assert ok3 is True and fid3 == 6 and frame3 is not None


def test_mediapipe_hand_tracker_high_fps_throughput():
    tracker = MediaPipeHandTracker()
    blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    # Warm up TFLite XNNPACK threadpool
    for _ in range(8):
        tracker.detect(blank_bgr, draw=False)
    n_frames = 50
    fps = 0.0
    for _ in range(2):
        t0 = time.perf_counter()
        for _ in range(n_frames):
            tracker.detect(blank_bgr, draw=False)
        elapsed = time.perf_counter() - t0
        fps = n_frames / max(elapsed, 1e-6)
        if fps > 30.0:
            break
    tracker.close()
    assert fps > 30.0
