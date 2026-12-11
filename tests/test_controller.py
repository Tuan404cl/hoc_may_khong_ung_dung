import pytest
from src.controller import (
    CursorSmoother,
    OneEuroCursorSmoother,
    ActionDebouncer,
    VirtualMouseController,
)
from src.smoothing import run_smoothing_benchmark
from tests.test_features import make_base_hand, set_finger_extended


def feed_pose(
    ctrl: VirtualMouseController,
    clock: list[float],
    pose_id: int,
    pts,
    frames: int = 3,
    dt: float = 0.02,
    confidence: float = 1.0,
):
    """Feed `frames` consecutive identical poses to pass Temporal Pose Stabilizer."""
    res = None
    for _ in range(frames):
        clock[0] += dt
        res = ctrl.process_frame(pose_id=pose_id, landmarks_px=pts, confidence=confidence)
    return res


def test_cursor_smoother_ema_formula():
    # Paper Eq. (4): x_smooth_t = x_smooth_{t-1} + (1 / alpha) * (x_raw_t - x_smooth_{t-1})
    smoother = CursorSmoother(alpha=8.0)
    x0, y0 = smoother.update(100.0, 200.0)
    assert (x0, y0) == (100.0, 200.0)

    x1, y1 = smoother.update(180.0, 280.0)
    assert pytest.approx(x1) == 110.0  # 100 + (180 - 100) / 8
    assert pytest.approx(y1) == 210.0  # 200 + (280 - 200) / 8

    # Pinch-approach Cursor Freeze (alpha_override = 32.0) slows cursor jump 4x more
    x2, y2 = smoother.update(174.0, 274.0, alpha_override=32.0)
    assert pytest.approx(x2) == 112.0  # 110 + (174 - 110) / 32
    assert pytest.approx(y2) == 212.0  # 210 + (274 - 210) / 32


def test_one_euro_smoother_reduces_hover_jitter_and_lag():
    bench = run_smoothing_benchmark()
    m = bench["metrics"]
    assert m["one_euro"]["hover_jitter_px"] < m["raw"]["hover_jitter_px"] * 0.35
    assert m["one_euro"]["hover_rmse_px"] <= m["ema"]["hover_rmse_px"] + 0.5
    assert m["one_euro"]["step_lag_rmse_px"] < m["ema"]["step_lag_rmse_px"]


def test_action_debouncer_400ms():
    clock = [10.0]
    debouncer = ActionDebouncer(delay=0.4, time_fn=lambda: clock[0])

    assert debouncer.allow_action() is True
    clock[0] = 10.2  # Only 200ms elapsed
    assert debouncer.allow_action() is False
    clock[0] = 10.45  # 450ms elapsed
    assert debouncer.allow_action() is True


def test_single_frame_ghost_noise_rejected():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])
    pts = make_base_hand(320.0, 240.0)

    # Establish steady POINT_POSE
    res_move = feed_pose(ctrl, clock, 0, pts, frames=3, dt=0.02)
    assert res_move["action"] == "CURSOR_MOVE"

    # Inject 2 noisy frames of PINCH_MIDDLE_POSE (Right Click) -> MUST NOT trigger click!
    clock[0] += 0.5
    r1 = ctrl.process_frame(pose_id=2, landmarks_px=pts)
    clock[0] += 0.02
    r2 = ctrl.process_frame(pose_id=2, landmarks_px=pts)
    assert r1["action"] == "CURSOR_MOVE"
    assert r2["action"] == "CURSOR_MOVE"

    # Also test 1-frame noise of PINCH_INDEX_POSE when starting from empty state
    ctrl.reset_states()
    clock[0] += 0.5
    r_init = ctrl.process_frame(pose_id=1, landmarks_px=pts)
    assert r_init["action"] == "NONE"


def test_set_dry_run_initializes_os_backends_lazily():
    ctrl = VirtualMouseController(dry_run=True)
    assert ctrl._pyautogui is None
    ctrl.set_dry_run(False)
    assert ctrl.dry_run is False
    assert ctrl._pyautogui is not None


def test_active_roi_reaches_all_screen_corners():
    ctrl = VirtualMouseController(
        screen_width=1920,
        screen_height=1080,
        camera_width=640,
        camera_height=480,
        dry_run=True,
        use_roi=True,
        roi_margin_x=0.14,
        roi_margin_y=0.14,
    )
    x1, y1, x2, y2 = ctrl.get_roi_box()
    assert (x1, y1) == (90, 67)
    # Moving finger inside camera (not hitting raw 0/640 border) reaches corners
    cx0, cy0 = ctrl.map_to_screen(float(x1), float(y1))
    assert (cx0, cy0) == (0, 0)
    ctrl.one_euro_smoother.reset()
    cx1, cy1 = ctrl.map_to_screen(float(x2), float(y2))
    assert (cx1, cy1) == (1919, 1079)


def test_confidence_gating_and_pinch_anchor_lock():
    clock = [0.0]
    ctrl = VirtualMouseController(
        dry_run=True,
        confirm_frames=3,
        min_confidence=0.60,
        time_fn=lambda: clock[0],
    )
    pts = make_base_hand(320.0, 240.0)
    set_finger_extended(pts, 1, True)

    # Low-confidence frames must be gated and never confirm pose
    r_low = feed_pose(ctrl, clock, 2, pts, frames=3, confidence=0.45)
    assert r_low["confidence_gated"] is True
    assert r_low["action"] == "NONE"

    # Establish POINT_POSE and check Pinch-Anchor Lock keeps click at initial pinch anchor
    r_pt = feed_pose(ctrl, clock, 0, pts, frames=3, confidence=0.95)
    assert r_pt["cursor_pos"] is not None
    pts_pinch = make_base_hand(320.0, 240.0)
    r_hold = feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.02, confidence=0.95)
    assert r_hold["action"] == "PINCH_HOLDING"
    anchor_pos = r_hold["cursor_pos"]

    # Even if hand shifts significantly while pinching, cursor remains locked at anchor_pos
    pts_shifted = make_base_hand(380.0, 290.0)
    clock[0] += 0.02
    r_hold2 = ctrl.process_frame(pose_id=1, landmarks_px=pts_shifted, confidence=0.95)
    assert r_hold2["action"] == "PINCH_HOLDING"
    assert r_hold2["cursor_pos"] == anchor_pos

    r_click = feed_pose(ctrl, clock, 0, pts_shifted, frames=3, dt=0.02, confidence=0.95)
    assert r_click["action"] == "LEFT_CLICK"
    assert r_click["cursor_pos"] == anchor_pos


def test_hand_loss_grace_period_preserves_drag_briefly():
    clock = [0.0]
    ctrl = VirtualMouseController(
        dry_run=True,
        confirm_frames=3,
        hand_loss_grace_sec=0.15,
        time_fn=lambda: clock[0],
    )
    pts = make_base_hand(320.0, 240.0)
    feed_pose(ctrl, clock, 1, pts, frames=3, dt=0.02)
    clock[0] += 0.36
    r_drag = ctrl.process_frame(pose_id=1, landmarks_px=pts)
    assert r_drag["action"] == "DRAG_START"
    assert ctrl.is_dragging is True

    # Brief 50ms hand loss keeps drag alive
    clock[0] += 0.05
    r_grace = ctrl.process_frame(pose_id=None, landmarks_px=None)
    assert r_grace["action"] == "HAND_LOSS_GRACE"
    assert ctrl.is_dragging is True

    # Extended >150ms hand loss safely releases drag
    clock[0] += 0.20
    r_lost = ctrl.process_frame(pose_id=None, landmarks_px=None)
    assert r_lost["drag_released"] is True
    assert ctrl.is_dragging is False


def test_ergonomic_10_poses_and_windows_touch_actions():
    clock = [0.0]
    ctrl = VirtualMouseController(
        screen_width=1920,
        screen_height=1080,
        dry_run=True,
        confirm_frames=3,
        time_fn=lambda: clock[0],
    )

    # 1. Class 0: POINT_POSE -> CURSOR_MOVE (+ Pinch-Approach Cursor Freeze)
    pts_far = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_far, 1, True)
    res_move = feed_pose(ctrl, clock, 0, pts_far, frames=3, dt=0.02)
    assert res_move["action"] == "CURSOR_MOVE"

    prev_pos = res_move["cursor_pos"]
    pts_approach = make_base_hand(420.0, 240.0)
    set_finger_extended(pts_approach, 1, True)
    pts_approach[4] = (pts_approach[8][0], pts_approach[8][1] + 15.0)
    clock[0] += 0.02
    res_frozen = ctrl.process_frame(pose_id=0, landmarks_px=pts_approach)
    assert res_frozen["action"] == "CURSOR_MOVE"
    assert res_frozen["pinch_frozen"] is True
    assert abs(res_frozen["cursor_pos"][0] - prev_pos[0]) < 15

    # 2. Class 1: PINCH_INDEX_POSE -> Quick Tap (<0.35s) & Release = LEFT_CLICK
    pts_pinch = make_base_hand(320.0, 240.0)
    res_hold = feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.02)
    assert res_hold["action"] == "PINCH_HOLDING"
    assert 0.0 <= res_hold["hold_progress"] < 1.0
    tap_rel_actions = []
    for _ in range(3):
        clock[0] += 0.02
        tap_rel_actions.append(ctrl.process_frame(pose_id=0, landmarks_px=pts_far)["action"])
    assert "LEFT_CLICK" in tap_rel_actions

    # 3. Quick 2nd Pinch Tap within 0.45s -> DOUBLE_CLICK
    feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.02)
    dbl_rel_actions = []
    for _ in range(3):
        clock[0] += 0.02
        dbl_rel_actions.append(ctrl.process_frame(pose_id=0, landmarks_px=pts_far)["action"])
    assert "DOUBLE_CLICK" in dbl_rel_actions

    # 4. Hold PINCH_INDEX_POSE >= 0.35s -> DRAG_START -> DRAG_MOVE -> DRAG_RELEASE
    ctrl.reset_states()
    feed_pose(ctrl, clock, 1, make_base_hand(300.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.36
    res_drag_start = ctrl.process_frame(pose_id=1, landmarks_px=make_base_hand(300.0, 240.0))
    assert res_drag_start["action"] == "DRAG_START"
    assert ctrl.is_dragging is True

    clock[0] += 0.03
    res_drag_move = ctrl.process_frame(pose_id=1, landmarks_px=make_base_hand(360.0, 260.0))
    assert res_drag_move["action"] == "DRAG_MOVE"

    res_drag_end = feed_pose(ctrl, clock, 0, make_base_hand(360.0, 260.0), frames=3, dt=0.02)
    assert ctrl.is_dragging is False
    assert res_drag_end["drag_released"] is True
    assert res_drag_end["action"] == "DRAG_RELEASE"

    # 5. Class 2: PINCH_MIDDLE_POSE -> RIGHT_CLICK (latched once per pinch)
    ctrl.reset_states()
    clock[0] += 0.5
    res_rc1 = feed_pose(ctrl, clock, 2, pts_far, frames=3, dt=0.02)
    assert res_rc1["action"] == "RIGHT_CLICK"
    clock[0] += 0.5
    res_rc2 = ctrl.process_frame(pose_id=2, landmarks_px=pts_far)
    assert res_rc2["action"] == "NONE"

    # 6. Class 3: TWO_FINGER_SCROLL_POSE -> SCROLL_VERTICAL & SCROLL_HORIZONTAL
    ctrl.reset_states()
    feed_pose(ctrl, clock, 3, make_base_hand(320.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.05
    res_sv = ctrl.process_frame(pose_id=3, landmarks_px=make_base_hand(320.0, 190.0))
    assert res_sv["action"] == "SCROLL_VERTICAL"

    ctrl.reset_states()
    feed_pose(ctrl, clock, 3, make_base_hand(320.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.05
    res_sh = ctrl.process_frame(pose_id=3, landmarks_px=make_base_hand(380.0, 240.0))
    assert res_sh["action"] == "SCROLL_HORIZONTAL"

    # 7. Class 4: ZOOM_L_POSE -> ZOOM_IN & ZOOM_OUT
    ctrl.reset_states()
    clock[0] += 0.5
    p_l1 = make_base_hand(320.0, 240.0)
    p_l1[4] = (280.0, 220.0)
    p_l1[8] = (290.0, 180.0)
    feed_pose(ctrl, clock, 4, p_l1, frames=3, dt=0.02)
    clock[0] += 0.5
    p_l2 = make_base_hand(320.0, 240.0)
    p_l2[4] = (240.0, 220.0)
    p_l2[8] = (300.0, 150.0)
    res_zi = ctrl.process_frame(pose_id=4, landmarks_px=p_l2)
    assert res_zi["action"] == "ZOOM_IN"

    clock[0] += 0.5
    res_zo = ctrl.process_frame(pose_id=4, landmarks_px=p_l1)
    assert res_zo["action"] == "ZOOM_OUT"

    # 8. Class 5: THREE_FINGER_POSE (Swipes + 0.85s wall-clock WIN_SEARCH + hold_progress)
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 5, make_base_hand(320.0, 250.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 200.0))["action"] == "WIN_TASK_VIEW"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 5, make_base_hand(320.0, 200.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 260.0))["action"] == "WIN_SHOW_DESKTOP"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 5, make_base_hand(300.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(360.0, 240.0))["action"] == "WIN_SWITCH_WINDOW_NEXT"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 5, make_base_hand(360.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(300.0, 240.0))["action"] == "WIN_SWITCH_WINDOW_PREV"

    # High-FPS guard: 6 fast frames at 100 FPS (0.06s) must NOT fire WIN_SEARCH; >=0.85s static hold DOES fire
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 5, make_base_hand(320.0, 240.0), frames=3, dt=0.01)
    for _ in range(6):
        clock[0] += 0.01
        r_fast = ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 240.0))
        assert r_fast["action"] == "NONE"
        assert 0.0 < r_fast["hold_progress"] < 1.0
    clock[0] += 0.85
    r_search = ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 240.0))
    assert r_search["action"] == "WIN_SEARCH"
    assert r_search["hold_progress"] == 1.0

    # 9. Class 6: FOUR_FINGER_POSE (Virtual Desktop + Snap + 0.85s WIN_ACTION_CENTER)
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 6, make_base_hand(300.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=6, landmarks_px=make_base_hand(360.0, 240.0))["action"] == "WIN_VIRTUAL_DESKTOP_RIGHT"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 6, make_base_hand(320.0, 250.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=6, landmarks_px=make_base_hand(320.0, 200.0))["action"] == "WIN_SNAP_MAXIMIZE"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 6, make_base_hand(320.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.90
    assert ctrl.process_frame(pose_id=6, landmarks_px=make_base_hand(320.0, 240.0))["action"] == "WIN_ACTION_CENTER"

    # 10. Class 7: OPEN_PALM_POSE -> VOLUME_INCREASE / DECREASE / WIN_WIDGETS_PANEL
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 7, make_base_hand(320.0, 260.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=7, landmarks_px=make_base_hand(320.0, 210.0))["action"] == "VOLUME_INCREASE"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 7, make_base_hand(320.0, 210.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=7, landmarks_px=make_base_hand(320.0, 260.0))["action"] == "VOLUME_DECREASE"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 7, make_base_hand(280.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=7, landmarks_px=make_base_hand(340.0, 240.0))["action"] == "WIN_WIDGETS_PANEL"

    # 11. Class 8: SHAKA_BRIGHTNESS_POSE -> Brightness Up/Down even when hand scale changes +20%
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 8, make_base_hand(320.0, 260.0, scale=1.0), frames=3, dt=0.02)
    clock[0] += 0.5
    res_br_up = ctrl.process_frame(pose_id=8, landmarks_px=make_base_hand(320.0, 210.0, scale=1.2))
    assert res_br_up["action"] == "BRIGHTNESS_INCREASE"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 8, make_base_hand(320.0, 210.0, scale=1.0), frames=3, dt=0.02)
    clock[0] += 0.5
    res_br_dn = ctrl.process_frame(pose_id=8, landmarks_px=make_base_hand(320.0, 260.0, scale=0.85))
    assert res_br_dn["action"] == "BRIGHTNESS_DECREASE"

    # 12. Class 9: FIST_IDLE_POSE -> CLUTCH_IDLE (Safe rest, no accidental OS actions)
    ctrl.reset_states()
    clock[0] += 0.5
    res_clutch = feed_pose(ctrl, clock, 9, make_base_hand(320.0, 240.0), frames=3, dt=0.02)
    assert res_clutch["action"] == "CLUTCH_IDLE"

    # 13. Class 10: NO_GESTURE_IDLE -> NO_GESTURE_IDLE (Safe idle, zero OS actions)
    ctrl.reset_states()
    clock[0] += 0.5
    res_idle = feed_pose(ctrl, clock, 10, make_base_hand(320.0, 240.0), frames=3, dt=0.02)
    assert res_idle["action"] == "NO_GESTURE_IDLE"


def test_geometric_pinch_guard_blocks_open_fingers_false_pinch():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # Index extended -> d(4,8)/palm_ref ~ 1.0 > 0.42 -> MUST guard PINCH_INDEX entry
    pts_open_idx = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_open_idx, 1, True)
    r_idx = feed_pose(ctrl, clock, 1, pts_open_idx, frames=3, dt=0.03)
    assert r_idx["pinch_guarded"] is True
    assert r_idx["action"] == "PINCH_GUARDED"
    assert ctrl.pinch_active is False

    # Middle extended -> d(4,12)/palm_ref > 0.45 -> MUST guard PINCH_MIDDLE right-click
    ctrl.reset_states()
    clock[0] += 0.5
    pts_open_mid = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_open_mid, 1, True)
    set_finger_extended(pts_open_mid, 2, True)
    r_mid = feed_pose(ctrl, clock, 2, pts_open_mid, frames=3, dt=0.03)
    assert r_mid["pinch_guarded"] is True
    assert r_mid["action"] == "PINCH_GUARDED"
    assert ctrl.right_click_latched is False


def test_wrist_velocity_gate_blocks_fast_entry_but_allows_drag_and_move():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # High wrist velocity (> 2.5 palm_ref/s): POINT_POSE still moves smoothly
    pts_fast_a = make_base_hand(200.0, 240.0)
    set_finger_extended(pts_fast_a, 1, True)
    feed_pose(ctrl, clock, 0, pts_fast_a, frames=2, dt=0.03)
    clock[0] += 0.03
    pts_fast_b = make_base_hand(260.0, 240.0)  # 60px in 0.03s = 2000px/s >> 2.5*50.6
    set_finger_extended(pts_fast_b, 1, True)
    r_move = ctrl.process_frame(pose_id=0, landmarks_px=pts_fast_b)
    assert r_move["action"] == "CURSOR_MOVE"

    # High wrist velocity MUST block PINCH_INDEX entry (transition anti-Midas-Touch)
    ctrl.reset_states()
    clock[0] += 0.5
    for i in range(3):
        clock[0] += 0.03
        r_vgate = ctrl.process_frame(pose_id=1, landmarks_px=make_base_hand(200.0 + i * 30.0, 240.0))
    assert r_vgate["velocity_gated"] is True
    assert r_vgate["action"] == "VELOCITY_GATED"
    assert ctrl.pinch_active is False

    # Once drag is already active at steady speed, fast wrist movement MUST NOT break DRAG_MOVE
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 1, make_base_hand(300.0, 240.0), frames=3, dt=0.03)
    clock[0] += 0.36
    assert ctrl.process_frame(pose_id=1, landmarks_px=make_base_hand(300.0, 240.0))["action"] == "DRAG_START"
    clock[0] += 0.03
    r_dmove = ctrl.process_frame(pose_id=1, landmarks_px=make_base_hand(380.0, 240.0))
    assert r_dmove["action"] == "DRAG_MOVE"


def test_interaction_profile_minimal_vs_full():
    clock = [0.0]
    ctrl = VirtualMouseController(
        dry_run=True,
        confirm_frames=3,
        interaction_profile="minimal",
        time_fn=lambda: clock[0],
    )
    assert ctrl.interaction_profile == "minimal"

    # Core mouse poses 0..3 & idle 9..10 still work
    pts_pt = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_pt, 1, True)
    assert feed_pose(ctrl, clock, 0, pts_pt, frames=3, dt=0.02)["action"] == "CURSOR_MOVE"

    # Multitasking poses 4..8 are safely mapped to PROFILE_IDLE (0 OS calls)
    for blocked_pid in (4, 5, 6, 7, 8):
        ctrl.reset_states()
        clock[0] += 0.5
        r_blk = feed_pose(ctrl, clock, blocked_pid, make_base_hand(320.0, 240.0), frames=3, dt=0.02)
        assert r_blk["action"] == "PROFILE_IDLE"
        assert r_blk["profile"] == "minimal"

    # Switching back to 'full' restores multitasking poses
    ctrl.set_interaction_profile("full")
    clock[0] += 0.5
    r_full = feed_pose(ctrl, clock, 5, make_base_hand(320.0, 240.0), frames=3, dt=0.02)
    assert r_full["action"] == "THREE_FINGER_READY"
    assert r_full["profile"] == "full"


def test_asymmetric_pinch_hysteresis_enables_fast_24fps_double_click():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])
    pts_pinch = make_base_hand(320.0, 240.0)
    pts_open = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_open, 1, True)

    # Tap 1 (3 frames at 24 FPS, dt=0.042s) -> 1-frame release -> Tap 2 (3 frames) -> 1-frame release
    assert feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.042)["action"] == "PINCH_HOLDING"
    clock[0] += 0.042
    r1 = ctrl.process_frame(pose_id=0, landmarks_px=pts_open, confidence=0.80)
    assert r1["action"] == "LEFT_CLICK"

    assert feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.042)["action"] == "PINCH_HOLDING"
    clock[0] += 0.042
    r2 = ctrl.process_frame(pose_id=0, landmarks_px=pts_open, confidence=0.80)
    assert r2["action"] == "DOUBLE_CLICK"


def test_drag_release_requires_wider_threshold_than_tap():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])
    pts_pinch = make_base_hand(320.0, 240.0)
    feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.03)
    clock[0] += 0.36
    assert ctrl.process_frame(pose_id=1, landmarks_px=pts_pinch)["action"] == "DRAG_START"

    # d(4,8)/palm = 0.46 (> 0.44 tap threshold, < 0.50 drag threshold) on 1 transitional frame MUST NOT drop drag
    pts_border = make_base_hand(320.0, 240.0)
    pts_border[4] = (pts_border[8][0], pts_border[8][1] + 23.3)  # ~0.46 * 50.6
    clock[0] += 0.03
    r_stay = ctrl.process_frame(pose_id=0, landmarks_px=pts_border, confidence=0.90)
    assert r_stay["action"] != "DRAG_RELEASE"
    assert ctrl.is_dragging is True

    # Wider open hand (d(4,8)/palm = 0.55 > 0.50) releases drag immediately
    pts_wide = make_base_hand(320.0, 240.0)
    pts_wide[4] = (pts_wide[8][0], pts_wide[8][1] + 28.0)  # ~0.55 * 50.6
    clock[0] += 0.03
    r_rel = ctrl.process_frame(pose_id=0, landmarks_px=pts_wide, confidence=0.90)
    assert r_rel["action"] == "DRAG_RELEASE"
    assert ctrl.is_dragging is False


def test_three_and_four_finger_swipes_latch_static_hold():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # 3-finger swipe up -> WIN_TASK_VIEW, then stay still 1.2s -> must NOT emit WIN_SEARCH
    clock[0] += 0.5
    feed_pose(ctrl, clock, 5, make_base_hand(320.0, 250.0), frames=3, dt=0.03)
    clock[0] += 0.5
    p_end3 = make_base_hand(320.0, 200.0)
    assert ctrl.process_frame(pose_id=5, landmarks_px=p_end3)["action"] == "WIN_TASK_VIEW"
    for _ in range(12):
        clock[0] += 0.1
        assert ctrl.process_frame(pose_id=5, landmarks_px=p_end3)["action"] == "NONE"

    # 4-finger swipe right -> WIN_VIRTUAL_DESKTOP_RIGHT, then stay still 1.2s -> must NOT emit WIN_ACTION_CENTER
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 6, make_base_hand(300.0, 240.0), frames=3, dt=0.03)
    clock[0] += 0.5
    p_end4 = make_base_hand(360.0, 240.0)
    assert ctrl.process_frame(pose_id=6, landmarks_px=p_end4)["action"] == "WIN_VIRTUAL_DESKTOP_RIGHT"
    for _ in range(12):
        clock[0] += 0.1
        assert ctrl.process_frame(pose_id=6, landmarks_px=p_end4)["action"] == "NONE"


def test_zoom_l_pre_click_closing_suppresses_spurious_zoom_out():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # Rapid close from L-shape down into pinch zone (<0.45) within 0.12s -> must suppress ZOOM_OUT
    p_open = make_base_hand(320.0, 240.0)
    p_open[4] = (260.0, 220.0)
    p_open[8] = (295.0, 175.0)  # d48/palm ~ 1.13
    clock[0] += 0.5
    assert feed_pose(ctrl, clock, 4, p_open, frames=3, dt=0.03)["action"] == "ZOOM_READY"

    p_closing = make_base_hand(320.0, 240.0)
    p_closing[4] = (290.0, 210.0)
    p_closing[8] = (295.0, 195.0)  # d48/palm ~ 0.31 < 0.45
    clock[0] += 0.06
    assert ctrl.process_frame(pose_id=4, landmarks_px=p_closing)["action"] == "NONE"

    # Deliberate zoom-out held >=0.30s and staying >=0.45 still fires ZOOM_OUT
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 4, p_open, frames=3, dt=0.03)
    clock[0] += 0.5
    p_zoom_out = make_base_hand(320.0, 240.0)
    p_zoom_out[4] = (280.0, 220.0)
    p_zoom_out[8] = (290.0, 185.0)  # d48/palm ~ 0.72 >= 0.45
    assert ctrl.process_frame(pose_id=4, landmarks_px=p_zoom_out)["action"] == "ZOOM_OUT"


def test_pinch_index_guard_blocks_extended_middle_or_closer_middle():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # Case A: Thumb+Index close (d48/palm < 0.42), but middle finger is extended -> MUST guard
    pts_mid_ext = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_mid_ext, 2, True)
    r_a = feed_pose(ctrl, clock, 1, pts_mid_ext, frames=3, dt=0.03)
    assert r_a["pinch_guarded"] is True
    assert r_a["action"] == "PINCH_GUARDED"

    # Case B: Thumb closer to middle than index (d48 >= d412) -> MUST guard
    ctrl.reset_states()
    clock[0] += 0.5
    pts_closer_mid = make_base_hand(320.0, 240.0)
    pts_closer_mid[4] = (pts_closer_mid[12][0], pts_closer_mid[12][1] - 2.0)  # right next to middle tip
    r_b = feed_pose(ctrl, clock, 1, pts_closer_mid, frames=3, dt=0.03)
    assert r_b["pinch_guarded"] is True
    assert r_b["action"] == "PINCH_GUARDED"
