"""Global configuration and constants from the paper & Windows Touchscreen specification."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"

RAW_GITHUB_CSV_PATH = DATA_DIR / "raw_keypoint_github.csv"
DATASET_CSV_PATH = DATA_DIR / "hand_gestures_dataset.csv"
USER_SETTINGS_PATH = DATA_DIR / "user_settings.json"

# Paper Section III-B & IV-B parameters
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
TARGET_FPS: int = 30
MAX_NUM_HANDS: int = 1
MIN_DETECTION_CONFIDENCE: float = 0.60
MIN_TRACKING_CONFIDENCE: float = 0.50

# Paper Section III-C, III-D, III-E & IV-E tuned parameters
SMOOTHING_ALPHA: float = 8.0            # Eq. (4): Exponential moving average factor alpha = 8
ACTION_DELAY: float = 0.4               # Section III-E: 400ms temporal debouncing
PINCH_THRESHOLD: float = 30.0           # Table I: d(thumb, index) < 30 pixels
CURSOR_SPACING_THRESHOLD: float = 40.0  # Legacy reference threshold

# Motion tracking & ergonomic stability parameters (nominal values at NOMINAL_PALM_REF_PX)
VERTICAL_MOTION_THRESHOLD: float = 28.0
HORIZONTAL_MOTION_THRESHOLD: float = 32.0
PINCH_SPREAD_DELTA_THRESHOLD: float = 18.0
CONFIRM_FRAMES: int = 3                 # Consecutive frames required to confirm pose change (anti-ghost click)
DRAG_HOLD_DURATION: float = 0.35        # Seconds holding Thumb+Index pinch before entering Drag & Drop
DOUBLE_PINCH_WINDOW: float = 0.45       # Max interval (s) between two quick pinches to emit Double Click
STATIC_HOLD_DURATION: float = 0.85      # Wall-clock hold duration (s) for 3/4-finger Search & Action Center
PINCH_APPROACH_RATIO: float = 0.45      # d(4,8)/palm_ref below which cursor smoothing freezes strongly

# Upgraded HMI & ML pipeline constants
FEATURE_COUNT: int = 66
NOMINAL_PALM_REF_PX: float = 90.0
MIN_ML_CONFIDENCE: float = 0.60
HAND_LOSS_GRACE_SEC: float = 0.15
ROI_MARGIN_X: float = 0.14
ROI_MARGIN_Y: float = 0.14
ONE_EURO_MIN_CUTOFF: float = 0.65
ONE_EURO_BETA: float = 0.015
ONE_EURO_D_CUTOFF: float = 1.0
CV_N_SPLITS: int = 5
DEFAULT_MODEL_KEY: str = "lr"

# Balanced v2.1 Interaction Safeguards & Profiles
WRIST_VELOCITY_GATE_MAX: float = 2.5   # palm_ref / sec above which click/pinch/hold entry is locked
PINCH_INDEX_MAX_RATIO: float = 0.42     # d(4,8)/palm_ref upper bound to accept PINCH_INDEX entry
PINCH_MIDDLE_MAX_RATIO: float = 0.45    # d(4,12)/palm_ref upper bound to accept PINCH_MIDDLE right-click
PINCH_RELEASE_RATIO: float = 0.44       # d(4,8)/palm_ref threshold for 1-frame tap pinch release
DRAG_RELEASE_RATIO: float = 0.50        # Wider d(4,8)/palm_ref threshold to prevent accidental drag drop
PINCH_MIDDLE_RELEASE_RATIO: float = 0.46  # d(4,12)/palm_ref threshold to unlatch PINCH_MIDDLE right-click
POST_PINCH_SUPPRESS_SEC: float = 0.45   # Post-pinch grace window blocking spurious OPEN_PALM/ZOOM_OUT triggers
PINCH_EXTENDED_MEAN_MIN: float = 0.0    # Min mean soft_finger_extensions of the 3 non-pinching fingers
ZOOM_MIN_START_RATIO: float = 0.65      # Min d(4,8)/palm_ref to arm ZOOM_L_POSE anchor
ZOOM_OUT_GRACE_SEC: float = 0.25        # Grace window after entering ZOOM_L_POSE to suppress pre-click ZOOM_OUT
ZOOM_PINCH_SUPPRESS_RATIO: float = 0.45 # Suppress ZOOM_OUT if d(4,8)/palm_ref plunges into pinch zone during grace window
INTERACTION_PROFILES: dict[str, frozenset[int]] = {
    "full": frozenset(range(11)),
    "minimal": frozenset({0, 1, 2, 3, 9, 10}),
}
DEFAULT_INTERACTION_PROFILE: str = "full"

# Balanced v2.2 Safeguards, Smooth Scroll & Multitask Gating
MULTITASK_MIN_ML_CONFIDENCE: float = 0.75  # Stricter confidence gate for multitasking poses (4..8)
MULTITASK_POSE_IDS: frozenset[int] = frozenset({4, 5, 6, 7, 8})
OPEN_PALM_EXTENDED_MEAN_MIN: float = 0.30  # Min mean soft_finger_extensions across all 5 fingers for Class 7
OPEN_PALM_EXTENDED_COUNT_MIN: int = 4      # Min fingers > 0.10 to accept Class 7 OPEN_PALM_POSE
SWIPE_RECOIL_LOCK_SEC: float = 0.90        # Opposite-direction cooldown after 3/4/5-finger or Shaka swipe
SCROLL_DEADZONE_PX: float = 4.0            # Proportional 2-finger scroll deadzone (at NOMINAL_PALM_REF_PX)
DEFAULT_SCROLL_SENSITIVITY: float = 2.5    # Default proportional scroll multiplier

# Balanced v2.3 Low-CPU Power Profiles & Idle Standby
POWER_PROFILES: dict[str, dict] = {
    "eco": {
        "label": "Eco (20 FPS)",
        "target_fps": 20,
        "idle_fps": 8,
        "camera_fps": 30,
        "preview_stride": 2,
        "inference_size": 192,
    },
    "balanced": {
        "label": "Balanced (30 FPS)",
        "target_fps": 30,
        "idle_fps": 10,
        "camera_fps": 30,
        "preview_stride": 2,
        "inference_size": 224,
    },
    "performance": {
        "label": "Perf (60 FPS)",
        "target_fps": 60,
        "idle_fps": 15,
        "camera_fps": 60,
        "preview_stride": 1,
        "inference_size": 256,
    },
}
DEFAULT_POWER_PROFILE: str = "balanced"
IDLE_STANDBY_DELAY_SEC: float = 0.5

TRACKER_BACKENDS: dict[str, str] = {
    "cpu": "CPU (MediaPipe)",
    "gpu": "GPU (ONNX DirectML/CUDA)",
    "auto": "Auto (GPU -> CPU)",
}
DEFAULT_TRACKER_BACKEND: str = "cpu"

# Anti-Tremor Cursor Modes & Ergonomic Calibration (v2.4)
CURSOR_MODES: dict[str, str] = {
    "absolute": "Absolute ROI",
    "relative": "Relative Trackpad",
}
DEFAULT_CURSOR_MODE: str = "absolute"
DEFAULT_DEADZONE_PX: float = 5.0
DEFAULT_PALM_BLEND: bool = False
DEFAULT_COMFORT_ROI: bool = False
COMFORT_ROI_Y_TOP: float = 0.22
COMFORT_ROI_Y_BOTTOM: float = 0.88
DEFAULT_RELATIVE_GAIN: float = 2.0

# Post-Processing: 21-Landmark One-Euro Smoothing & 3D Depth Guard (Item 2)
DEFAULT_LANDMARK_SMOOTHING: bool = True
LANDMARK_ONE_EURO_MIN_CUTOFF: float = 1.5
LANDMARK_ONE_EURO_BETA: float = 4.0
LANDMARK_ONE_EURO_D_CUTOFF: float = 1.0
LANDMARK_SMOOTH_MAX_GAP_SEC: float = 0.35
LANDMARK_SMOOTH_SNAP_JUMP_RATIO: float = 2.5
DEFAULT_ENABLE_DEPTH_GUARD: bool = True
PINCH_INDEX_3D_MAX_RATIO: float = 0.55
PINCH_MIDDLE_3D_MAX_RATIO: float = 0.58
PINCH_3D_MAX_Z_RATIO: float = 0.42
PINCH_APPROACH_3D_RATIO: float = 0.58

# Progressive Anchored Rate-Control (Zoom L / Volume / Brightness)
PROGRESSIVE_DEAD_NORM: float = 0.22
PROGRESSIVE_MAX_NORM: float = 1.65
PROGRESSIVE_GAMMA: float = 1.6
PROGRESSIVE_STOP_VEL_NORM: float = 0.18
PROGRESSIVE_STOP_REANCHOR_SEC: float = 0.20
ZOOM_RATE_MIN: float = 1.2
ZOOM_RATE_MAX: float = 6.5
VOLUME_RATE_MIN: float = 2.0
VOLUME_RATE_MAX: float = 14.0
BRIGHTNESS_RATE_MIN: float = 2.0
BRIGHTNESS_RATE_MAX: float = 12.0
BRIGHTNESS_STEP_PCT: int = 2

# 11 Natural Ergonomic Hand Pose Classes (10 Point & Pinch + Windows Touch poses + NO_GESTURE_IDLE)
POSE_CLASSES: dict[int, str] = {
    0: "POINT_POSE",              # [0,1,0,0,0] Index finger pointing -> Cursor Move (+ Pinch-Approach Freeze)
    1: "PINCH_INDEX_POSE",        # OK-sign: Thumb+Index touching, Middle+Ring+Pinky extended -> Tap=LeftClick, 2x=DoubleClick, Hold>=0.35s=Drag
    2: "PINCH_MIDDLE_POSE",       # Middle-OK: Thumb+Middle touching, Index+Ring+Pinky extended -> Right Click (latched once per pinch)
    3: "TWO_FINGER_SCROLL_POSE",  # [0,1,1,0,0] Index+Middle up (unified class) -> Vertical & Horizontal Scroll
    4: "ZOOM_L_POSE",             # [1,1,0,0,0] Thumb+Index L-shape open -> Spread/Pinch Zoom In / Zoom Out
    5: "THREE_FINGER_POSE",       # [0,1,1,1,0] Index+Middle+Ring up -> Win Touch 3-Finger Swipe & Search
    6: "FOUR_FINGER_POSE",        # [0,1,1,1,1] Four fingers up -> Win Touch 4-Finger Swipe & Action Center
    7: "OPEN_PALM_POSE",          # [1,1,1,1,1] All 5 fingers open -> Volume Up/Down & Win Widgets Swipe
    8: "SHAKA_BRIGHTNESS_POSE",   # [1,0,0,0,1] Thumb+Pinky extended -> Brightness Up/Down (zero conflict with Zoom)
    9: "FIST_IDLE_POSE",          # [0,0,0,0,0] Closed fist -> Safe Rest / Clutch (no OS action)
    10: "NO_GESTURE_IDLE",        # Natural resting/transitional non-gesture hand -> Midas Touch Shield (no OS action)
}

IDLE_POSE_IDS: frozenset[int] = frozenset({9, 10})

POSE_NAME_TO_ID: dict[str, int] = {v: k for k, v in POSE_CLASSES.items()}

POSE_GUIDE_VI: dict[int, tuple[str, str]] = {
    0: ("[0,1,0,0,0] Chỉ 1 ngón Trỏ", "Di chuyển chuột mượt + tự đóng băng khi chuẩn bị chụm"),
    1: ("Chụm Cái + Trỏ (3 ngón Giữa+Áp+Út duỗi - OK)", "Chạm=Left Click | Chụm 2 lần=Double Click | Giữ >=0.35s=Kéo thả"),
    2: ("Chụm Cái + Giữa (3 ngón Trỏ+Áp+Út duỗi)", "Click Chuột Phải (1 lần mỗi nhịp chụm)"),
    3: ("[0,1,1,0,0] Trỏ + Giữa", "Cuộn Dọc & Cuộn Ngang chuẩn Precision Touchpad"),
    4: ("[1,1,0,0,0] Chữ L (Cái+Trỏ)", "Lên/Xuống: Phóng to / Thu nhỏ tịnh tiến (Dừng tay = Ngừng & đặt lại gốc)"),
    5: ("[0,1,1,1,0] 3 Ngón", "Lên: Task View | Xuống: Desktop | Trái/Phải: Alt+Tab | Giữ 0.85s: Search"),
    6: ("[0,1,1,1,1] 4 Ngón", "Trái/Phải: Virtual Desktop | Lên/Xuống: Snap | Giữ 0.85s: Action Center"),
    7: ("[1,1,1,1,1] Xòe 5 Ngón", "Lên/Xuống: Âm lượng tịnh tiến (Dừng = Ngừng) | Vuốt Phải: Widgets (Win+W)"),
    8: ("[1,0,0,0,1] Shaka (Cái+Út)", "Lên/Xuống: Độ sáng +-2% tịnh tiến theo khoảng cách (Dừng = Ngừng & đặt lại gốc)"),
    9: ("[0,0,0,0,0] Nắm đấm", "Nghỉ tay an toàn (Clutch Idle) - khóa mọi lệnh OS"),
    10: ("Tay nghỉ / Chuyển tiếp", "Không cử chỉ - chống chạm nhầm Midas Touch, khóa mọi lệnh OS"),
}

# 5 Independent Machine Learning Models required by the course syllabus
AVAILABLE_MODELS: dict[str, str] = {
    "knn": "K-Nearest Neighbors (KNN)",
    "dt": "Decision Tree",
    "nb": "Gaussian Naive Bayes",
    "lr": "Logistic Regression",
    "svm": "Support Vector Machine (SVM)",
}
