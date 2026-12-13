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


def make_ok_pinch_hand(offset_x: float = 320.0, offset_y: float = 240.0, scale: float = 1.0) -> list[tuple[float, float]]:
    """OK-sign template for Class 1 (PINCH_INDEX_POSE): Thumb+Index touching, Middle+Ring+Pinky extended."""
    pts = make_base_hand(offset_x, offset_y, scale=scale)
    set_finger_extended(pts, 2, True, scale=scale)
    set_finger_extended(pts, 3, True, scale=scale)
    set_finger_extended(pts, 4, True, scale=scale)
    pts[4] = (offset_x - 22.0 * scale, offset_y - 68.0 * scale)
    pts[8] = (offset_x - 25.0 * scale, offset_y - 70.0 * scale)
    return pts


def make_middle_ok_hand(offset_x: float = 320.0, offset_y: float = 240.0, scale: float = 1.0) -> list[tuple[float, float]]:
    """Middle-OK template for Class 2 (PINCH_MIDDLE_POSE): Thumb+Middle touching, Index+Ring+Pinky extended."""
    pts = make_base_hand(offset_x, offset_y, scale=scale)
    set_finger_extended(pts, 1, True, scale=scale)
    set_finger_extended(pts, 3, True, scale=scale)
    set_finger_extended(pts, 4, True, scale=scale)
    pts[4] = (offset_x - 10.0 * scale, offset_y - 65.0 * scale)
    pts[12] = (offset_x - 8.0 * scale, offset_y - 68.0 * scale)
    return pts


def make_open_palm_hand(offset_x: float = 320.0, offset_y: float = 240.0, scale: float = 1.0) -> list[tuple[float, float]]:
    """All 5 fingers clearly extended for Class 7 (OPEN_PALM_POSE)."""
    pts = make_base_hand(offset_x, offset_y, scale=scale)
    for idx in range(5):
        set_finger_extended(pts, idx, True, scale=scale)
    return pts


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
    pts_pinch = make_ok_pinch_hand(320.0, 240.0)
    r_hold = feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.02, confidence=0.95)
    assert r_hold["action"] == "PINCH_HOLDING"
    anchor_pos = r_hold["cursor_pos"]

    # Even if hand shifts significantly while pinching, cursor remains locked at anchor_pos
    pts_shifted = make_ok_pinch_hand(380.0, 290.0)
    clock[0] += 0.02
    r_hold2 = ctrl.process_frame(pose_id=1, landmarks_px=pts_shifted, confidence=0.95)
    assert r_hold2["action"] == "PINCH_HOLDING"
    assert r_hold2["cursor_pos"] == anchor_pos

    pts_open_shifted = make_base_hand(380.0, 290.0)
    set_finger_extended(pts_open_shifted, 1, True)
    clock[0] += 0.02
    r_click = ctrl.process_frame(pose_id=0, landmarks_px=pts_open_shifted, confidence=0.95)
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
    pts = make_ok_pinch_hand(320.0, 240.0)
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

    # 2. Class 1: PINCH_INDEX_POSE (OK-sign) -> Quick Tap (<0.35s) & Release = LEFT_CLICK
    pts_pinch = make_ok_pinch_hand(320.0, 240.0)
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
    feed_pose(ctrl, clock, 1, make_ok_pinch_hand(300.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.36
    res_drag_start = ctrl.process_frame(pose_id=1, landmarks_px=make_ok_pinch_hand(300.0, 240.0))
    assert res_drag_start["action"] == "DRAG_START"
    assert ctrl.is_dragging is True

    clock[0] += 0.03
    res_drag_move = ctrl.process_frame(pose_id=1, landmarks_px=make_ok_pinch_hand(360.0, 260.0))
    assert res_drag_move["action"] == "DRAG_MOVE"

    pts_release_drag = make_base_hand(360.0, 260.0)
    set_finger_extended(pts_release_drag, 1, True)
    clock[0] += 0.02
    res_drag_end = ctrl.process_frame(pose_id=0, landmarks_px=pts_release_drag)
    assert ctrl.is_dragging is False
    assert res_drag_end["drag_released"] is True
    assert res_drag_end["action"] == "DRAG_RELEASE"

    # 5. Class 2: PINCH_MIDDLE_POSE (Middle-OK) -> RIGHT_CLICK (latched once per pinch)
    ctrl.reset_states()
    clock[0] += 0.5
    pts_mid_ok = make_middle_ok_hand(320.0, 240.0)
    res_rc1 = feed_pose(ctrl, clock, 2, pts_mid_ok, frames=3, dt=0.02)
    assert res_rc1["action"] == "RIGHT_CLICK"
    clock[0] += 0.5
    res_rc2 = ctrl.process_frame(pose_id=2, landmarks_px=pts_mid_ok)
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

    # 7. Class 4: ZOOM_L_POSE -> Anchored Progressive Vertical ZOOM_IN / ZOOM_OUT
    ctrl.reset_states()
    clock[0] += 0.5
    p_l1 = make_base_hand(320.0, 260.0)
    p_l1[4] = (280.0, 240.0)
    p_l1[8] = (290.0, 200.0)
    assert feed_pose(ctrl, clock, 4, p_l1, frames=3, dt=0.02)["action"] == "ZOOM_READY"
    clock[0] += 0.15
    p_l_up = make_base_hand(320.0, 210.0)
    p_l_up[4] = (280.0, 190.0)
    p_l_up[8] = (290.0, 150.0)
    res_zi = ctrl.process_frame(pose_id=4, landmarks_px=p_l_up)
    assert res_zi["action"] == "ZOOM_IN"

    clock[0] += 0.15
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
    feed_pose(ctrl, clock, 7, make_open_palm_hand(320.0, 260.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=7, landmarks_px=make_open_palm_hand(320.0, 210.0))["action"] == "VOLUME_INCREASE"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 7, make_open_palm_hand(320.0, 210.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=7, landmarks_px=make_open_palm_hand(320.0, 260.0))["action"] == "VOLUME_DECREASE"

    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 7, make_open_palm_hand(280.0, 240.0), frames=3, dt=0.02)
    clock[0] += 0.5
    assert ctrl.process_frame(pose_id=7, landmarks_px=make_open_palm_hand(340.0, 240.0))["action"] == "WIN_WIDGETS_PANEL"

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
        r_vgate = ctrl.process_frame(pose_id=1, landmarks_px=make_ok_pinch_hand(200.0 + i * 30.0, 240.0))
    assert r_vgate["velocity_gated"] is True
    assert r_vgate["action"] == "VELOCITY_GATED"
    assert ctrl.pinch_active is False

    # Once drag is already active at steady speed, fast wrist movement MUST NOT break DRAG_MOVE
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 1, make_ok_pinch_hand(300.0, 240.0), frames=3, dt=0.03)
    clock[0] += 0.36
    assert ctrl.process_frame(pose_id=1, landmarks_px=make_ok_pinch_hand(300.0, 240.0))["action"] == "DRAG_START"
    clock[0] += 0.03
    r_dmove = ctrl.process_frame(pose_id=1, landmarks_px=make_ok_pinch_hand(380.0, 240.0))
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
    pts_pinch = make_ok_pinch_hand(320.0, 240.0)
    pts_open = make_base_hand(320.0, 240.0)
    for idx in range(5):
        set_finger_extended(pts_open, idx, True)

    # Tap 1 (3 frames at 24 FPS, dt=0.042s) -> 1-frame release to OPEN_PALM -> Tap 2 (3 frames) -> 1-frame release
    assert feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.042)["action"] == "PINCH_HOLDING"
    clock[0] += 0.042
    r1 = ctrl.process_frame(pose_id=7, landmarks_px=pts_open, confidence=0.80)
    assert r1["action"] == "LEFT_CLICK"

    assert feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.042)["action"] == "PINCH_HOLDING"
    clock[0] += 0.042
    r2 = ctrl.process_frame(pose_id=7, landmarks_px=pts_open, confidence=0.80)
    assert r2["action"] == "DOUBLE_CLICK"


def test_drag_release_requires_wider_threshold_than_tap():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])
    pts_pinch = make_ok_pinch_hand(320.0, 240.0)
    feed_pose(ctrl, clock, 1, pts_pinch, frames=3, dt=0.03)
    clock[0] += 0.36
    assert ctrl.process_frame(pose_id=1, landmarks_px=pts_pinch)["action"] == "DRAG_START"

    # d(4,8)/palm = 0.46 (> 0.44 tap threshold, < 0.50 drag threshold) on 1 transitional frame MUST NOT drop drag
    pts_border = make_ok_pinch_hand(320.0, 240.0)
    pts_border[4] = (pts_border[8][0], pts_border[8][1] + 23.3)  # ~0.46 * 50.6
    clock[0] += 0.03
    r_stay = ctrl.process_frame(pose_id=0, landmarks_px=pts_border, confidence=0.90)
    assert r_stay["action"] != "DRAG_RELEASE"
    assert ctrl.is_dragging is True

    # Wider open hand (d(4,8)/palm = 0.55 > 0.50) releases drag immediately
    pts_wide = make_ok_pinch_hand(320.0, 240.0)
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

    # Closing thumb-index fingers without moving hand vertically stays inside deadzone -> NONE
    p_open = make_base_hand(320.0, 220.0)
    p_open[4] = (260.0, 200.0)
    p_open[8] = (295.0, 155.0)
    clock[0] += 0.5
    assert feed_pose(ctrl, clock, 4, p_open, frames=3, dt=0.03)["action"] == "ZOOM_READY"

    p_closing = make_base_hand(320.0, 220.0)
    p_closing[4] = (290.0, 190.0)
    p_closing[8] = (295.0, 175.0)
    clock[0] += 0.06
    assert ctrl.process_frame(pose_id=4, landmarks_px=p_closing)["action"] == "NONE"

    # Deliberate downward hand movement past vertical deadzone fires ZOOM_OUT
    ctrl.reset_states()
    clock[0] += 0.5
    feed_pose(ctrl, clock, 4, p_open, frames=3, dt=0.03)
    clock[0] += 0.15
    p_zoom_out = make_base_hand(320.0, 270.0)
    p_zoom_out[4] = (280.0, 250.0)
    p_zoom_out[8] = (290.0, 215.0)
    assert ctrl.process_frame(pose_id=4, landmarks_px=p_zoom_out)["action"] == "ZOOM_OUT"


def test_pinch_index_guard_blocks_curled_fingers_or_closer_middle():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # Case A: Thumb+Index close (d48/palm < 0.42), but Middle/Ring/Pinky curled (old grip/fist) -> MUST guard
    pts_curled = make_base_hand(320.0, 240.0)
    pts_curled[4] = (pts_curled[8][0], pts_curled[8][1] + 2.0)
    r_a = feed_pose(ctrl, clock, 1, pts_curled, frames=3, dt=0.03)
    assert r_a["pinch_guarded"] is True
    assert r_a["action"] == "PINCH_GUARDED"
    assert ctrl.pinch_active is False

    # Case B: Thumb closer to middle than index (d48 >= d412) -> MUST guard
    ctrl.reset_states()
    clock[0] += 0.5
    pts_closer_mid = make_middle_ok_hand(320.0, 240.0)
    pts_closer_mid[8] = (pts_closer_mid[4][0], pts_closer_mid[4][1] - 12.0)  # d48 < 0.42*palm, but d48 >= d412
    r_b = feed_pose(ctrl, clock, 1, pts_closer_mid, frames=3, dt=0.03)
    assert r_b["pinch_guarded"] is True
    assert r_b["action"] == "PINCH_GUARDED"

    # Case C: Balanced 3/4-yaw OK tolerance — 2 of 3 other fingers clearly extended & mean > 0 -> PASSES
    ctrl.reset_states()
    clock[0] += 0.5
    pts_tilted_ok = make_ok_pinch_hand(320.0, 240.0)
    # Slightly relax Ring finger toward neutral while Middle & Pinky remain clearly extended
    pts_tilted_ok[15] = (pts_tilted_ok[14][0], pts_tilted_ok[14][1] - 4.0)
    pts_tilted_ok[16] = (pts_tilted_ok[14][0], pts_tilted_ok[14][1] - 6.0)
    r_c = feed_pose(ctrl, clock, 1, pts_tilted_ok, frames=3, dt=0.03)
    assert r_c["pinch_guarded"] is False
    assert r_c["action"] == "PINCH_HOLDING"
    assert ctrl.pinch_active is True


def test_pinch_middle_guard_and_hysteresis_release():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # Case A: Ring & Pinky curled (not Middle-OK) -> MUST guard
    pts_bad = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_bad, 1, True)
    pts_bad[4] = (pts_bad[12][0], pts_bad[12][1] + 2.0)
    r_bad = feed_pose(ctrl, clock, 2, pts_bad, frames=3, dt=0.03)
    assert r_bad["pinch_guarded"] is True
    assert r_bad["action"] == "PINCH_GUARDED"
    assert ctrl.right_click_latched is False

    # Case B: Valid Middle-OK fires RIGHT_CLICK once
    ctrl.reset_states()
    clock[0] += 0.5
    pts_mid_ok = make_middle_ok_hand(320.0, 240.0)
    r_ok = feed_pose(ctrl, clock, 2, pts_mid_ok, frames=3, dt=0.03)
    assert r_ok["action"] == "RIGHT_CLICK"
    assert ctrl.right_click_latched is True

    # Brief flicker to NO_GESTURE while d(4,12) is still pinched (<0.46) must NOT unlatch or double-click
    pts_flicker = make_middle_ok_hand(320.0, 240.0)
    feed_pose(ctrl, clock, 10, pts_flicker, frames=3, dt=0.03)
    assert ctrl.right_click_latched is True
    clock[0] += 0.5  # Past debouncer 0.4s
    r_re = feed_pose(ctrl, clock, 2, pts_mid_ok, frames=3, dt=0.03)
    assert r_re["action"] == "NONE"

    # Opening d(4,12)/palm > 0.46 unlatches immediately and allows a new RIGHT_CLICK
    pts_open = make_base_hand(320.0, 240.0)
    for idx in range(5):
        set_finger_extended(pts_open, idx, True)
    feed_pose(ctrl, clock, 7, pts_open, frames=3, dt=0.03)
    assert ctrl.right_click_latched is False
    clock[0] += 0.5
    r_ok2 = feed_pose(ctrl, clock, 2, pts_mid_ok, frames=3, dt=0.03)
    assert r_ok2["action"] == "RIGHT_CLICK"


def test_post_pinch_release_suppresses_open_palm_and_zoom_out():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])
    pts_ok = make_ok_pinch_hand(320.0, 240.0)
    pts_open = make_base_hand(320.0, 240.0)
    for idx in range(5):
        set_finger_extended(pts_open, idx, True)

    # Tap OK-pinch -> release to OPEN_PALM -> must emit LEFT_CLICK, and moving OPEN_PALM within 0.45s MUST NOT trigger Volume/Widgets
    assert feed_pose(ctrl, clock, 1, pts_ok, frames=3, dt=0.03)["action"] == "PINCH_HOLDING"
    clock[0] += 0.03
    assert ctrl.process_frame(pose_id=7, landmarks_px=pts_open)["action"] == "LEFT_CLICK"

    # Move hand upward rapidly during 0.45s grace window under OPEN_PALM -> suppressed
    clock[0] += 0.10
    assert ctrl.process_frame(pose_id=7, landmarks_px=pts_open)["action"] == "NONE"
    clock[0] += 0.10
    pts_open_up = make_open_palm_hand(320.0, 180.0)
    assert ctrl.process_frame(pose_id=7, landmarks_px=pts_open_up)["action"] == "NONE"

    # Releasing into ZOOM_L_POSE within 0.45s grace window also suppresses spurious ZOOM_OUT
    clock[0] += 0.05
    p_zoom = make_base_hand(320.0, 240.0)
    p_zoom[4] = (275.0, 220.0)
    p_zoom[8] = (290.0, 175.0)
    assert feed_pose(ctrl, clock, 4, p_zoom, frames=3, dt=0.03)["action"] == "NONE"

    # Holding OPEN_PALM past 0.45s after pinch release arms OPEN_PALM_READY and triggers VOLUME_INCREASE normally
    clock[0] += 0.50
    assert feed_pose(ctrl, clock, 7, pts_open, frames=3, dt=0.03)["action"] == "OPEN_PALM_READY"
    clock[0] += 0.50
    assert ctrl.process_frame(pose_id=7, landmarks_px=pts_open_up)["action"] == "VOLUME_INCREASE"


def test_open_palm_guard_blocks_relaxed_hand_and_multitask_confidence_gate():
    clock = [0.0]
    ctrl = VirtualMouseController(
        dry_run=True,
        confirm_frames=3,
        min_confidence=0.60,
        multitask_min_confidence=0.75,
        time_fn=lambda: clock[0],
    )

    # Relaxed/curled hand misclassified as OPEN_PALM (even with high confidence) MUST be PALM_GUARDED
    pts_relaxed = make_base_hand(320.0, 240.0)
    r_guard = feed_pose(ctrl, clock, 7, pts_relaxed, frames=3, dt=0.03, confidence=0.95)
    assert r_guard["palm_guarded"] is True
    assert r_guard["action"] == "PALM_GUARDED"

    # Multitasking pose (e.g., OPEN_PALM) at confidence 0.68 (< 0.75) MUST be confidence-gated
    ctrl.reset_states()
    clock[0] += 0.5
    pts_open = make_open_palm_hand(320.0, 240.0)
    r_gate = feed_pose(ctrl, clock, 7, pts_open, frames=3, dt=0.03, confidence=0.68)
    assert r_gate["confidence_gated"] is True
    assert r_gate["action"] == "NONE"

    # Meanwhile core POINT_POSE (ID 0) at confidence 0.68 (>= 0.60) MUST work normally
    pts_pt = make_base_hand(320.0, 240.0)
    set_finger_extended(pts_pt, 1, True)
    r_pt = feed_pose(ctrl, clock, 0, pts_pt, frames=3, dt=0.03, confidence=0.68)
    assert r_pt["confidence_gated"] is False
    assert r_pt["action"] == "CURSOR_MOVE"


def test_directional_anti_recoil_blocks_opposite_but_allows_same_direction():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, recoil_lock_sec=0.90, time_fn=lambda: clock[0])

    # Discrete 3-finger swipe UP -> WIN_TASK_VIEW
    clock[0] += 0.5
    feed_pose(ctrl, clock, 5, make_base_hand(320.0, 260.0), frames=3, dt=0.02)
    clock[0] += 0.45
    assert ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 210.0))["action"] == "WIN_TASK_VIEW"

    # Same-direction repeat UP after debouncer (0.45s < 0.90s) MUST STILL FIRE!
    clock[0] += 0.45
    assert ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 160.0))["action"] == "WIN_TASK_VIEW"

    # Opposite-direction recoil DOWN within 0.90s (at +0.45s) MUST BE RECOIL_LOCKED!
    clock[0] += 0.45
    r_recoil = ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 220.0))
    assert r_recoil["recoil_locked"] is True
    assert r_recoil["action"] == "RECOIL_LOCKED"

    # After recoil_lock_sec (0.90s total), deliberate DOWN works normally
    clock[0] += 0.95
    assert ctrl.process_frame(pose_id=5, landmarks_px=make_base_hand(320.0, 280.0))["action"] == "WIN_SHOW_DESKTOP"


def test_smooth_proportional_scroll_deadzone_and_accumulation():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, scroll_sensitivity=2.5, time_fn=lambda: clock[0])

    p0 = make_base_hand(320.0, 240.0)
    assert feed_pose(ctrl, clock, 3, p0, frames=3, dt=0.02)["action"] == "SCROLL_READY"

    # Tiny jitter (1.5px < 4.0px * scale_factor) stays inside deadzone -> NONE
    clock[0] += 0.02
    assert ctrl.process_frame(pose_id=3, landmarks_px=make_base_hand(320.0, 238.5))["action"] == "NONE"

    # Smooth continuous movement (6px upward -> exceeds deadzone and emits proportional SCROLL_VERTICAL)
    clock[0] += 0.02
    assert ctrl.process_frame(pose_id=3, landmarks_px=make_base_hand(320.0, 232.0))["action"] == "SCROLL_VERTICAL"

    # Axis lock: small lateral drift while vertical axis is locked must NOT trigger SCROLL_HORIZONTAL
    clock[0] += 0.02
    assert ctrl.process_frame(pose_id=3, landmarks_px=make_base_hand(326.0, 232.0))["action"] == "NONE"


def test_adaptive_deadzone_pins_tremor_and_unlocks_smoothly():
    clock = [0.0]
    oe = OneEuroCursorSmoother(deadzone_px=6.0, time_fn=lambda: clock[0])
    x0, y0 = oe.update(500.0, 500.0, now=0.0)
    assert (x0, y0) == (500.0, 500.0)

    # Small physiological tremor (+-3px) must stay pinned at exact (500.0, 500.0)
    for i in range(1, 15):
        t = i * 0.03
        tx, ty = oe.update(500.0 + (3.0 if i % 2 else -3.0), 500.0 + (2.0 if i % 3 else -2.0), now=t)
        assert (tx, ty) == (500.0, 500.0)

    # Deliberate large step (> 1.6 * 6px) unlocks smoothly
    ex, ey = oe.update(640.0, 500.0, now=0.50)
    assert ex > 505.0


def test_relative_trackpad_cd_gain_and_clutch_persistence():
    clock = [0.0]
    ctrl = VirtualMouseController(
        dry_run=True,
        confirm_frames=1,
        cursor_mode="relative",
        deadzone_px=0.0,
        time_fn=lambda: clock[0],
    )
    pts0 = make_base_hand(320.0, 260.0)
    set_finger_extended(pts0, 1, True)
    r0 = feed_pose(ctrl, clock, 0, pts0, frames=1, dt=0.03)
    start_pos = r0["cursor_pos"]

    # Move hand upward gently -> cursor moves upward in relative mode without clipping
    pts1 = make_base_hand(320.0, 248.0)
    set_finger_extended(pts1, 1, True)
    clock[0] += 0.05
    r1 = ctrl.process_frame(pose_id=0, landmarks_px=pts1)
    assert 0 < r1["cursor_pos"][1] < start_pos[1]
    saved_y = r1["cursor_pos"][1]

    # Enter FIST clutch, reposition hand back down, resume POINT_POSE -> cursor stays near saved_y
    clock[0] += 0.03
    ctrl.process_frame(pose_id=9, landmarks_px=make_base_hand(320.0, 320.0))
    clock[0] += 0.03
    r2 = ctrl.process_frame(pose_id=0, landmarks_px=pts0)
    assert abs(r2["cursor_pos"][1] - saved_y) <= 2


def test_palm_blend_and_comfort_roi():
    ctrl = VirtualMouseController(dry_run=True, enable_palm_blend=True, enable_comfort_roi=True)
    _, y1, _, y2 = ctrl.get_roi_box()
    assert y1 == int(round(0.22 * ctrl.camera_height))
    assert y2 == int(round(0.88 * ctrl.camera_height))

    pts = make_base_hand(320.0, 240.0)
    set_finger_extended(pts, 1, True)
    bx, by = ctrl._get_pointer_cam_xy(pts)
    assert bx == pytest.approx(0.65 * pts[8][0] + 0.35 * pts[5][0])
    assert by == pytest.approx(0.65 * pts[8][1] + 0.35 * pts[5][1])


def test_progressive_rate_control_accelerates_pauses_reanchors_and_reverses():
    clock = [0.0]
    ctrl = VirtualMouseController(dry_run=True, confirm_frames=3, time_fn=lambda: clock[0])

    # 1. Brightness starts at 50; enter SHAKA (Class 8) at y=280 -> BRIGHTNESS_READY
    assert feed_pose(ctrl, clock, 8, make_base_hand(320.0, 280.0), frames=3, dt=0.03)["action"] == "BRIGHTNESS_READY"
    assert ctrl.current_brightness == 50

    # 2. Move slightly above deadzone (d ~ 0.40 palm_ref) vs far (d ~ 1.40 palm_ref): far rate_hz >> near rate_hz
    clock[0] += 0.05
    r_near = ctrl.process_frame(pose_id=8, landmarks_px=make_base_hand(320.0, 258.0))
    assert r_near["action"] == "BRIGHTNESS_INCREASE"
    assert ctrl.current_brightness == 52  # smooth +2% step
    near_rate = r_near["progressive_gauge"]["rate_hz"]

    clock[0] += 0.05
    r_far = ctrl.process_frame(pose_id=8, landmarks_px=make_base_hand(320.0, 200.0))
    far_rate = r_far["progressive_gauge"]["rate_hz"]
    assert far_rate > near_rate

    # 3. Stop moving hand -> pauses immediately (0 steps)
    for _ in range(4):
        clock[0] += 0.04
        r_stop = ctrl.process_frame(pose_id=8, landmarks_px=make_base_hand(320.0, 200.0))
    assert r_stop["action"] == "NONE"
    assert r_stop["progressive_gauge"]["paused"] is True

    # 4. Stay stopped >= 0.20s -> auto re-anchors at current palm_center (150.0 for offset_y=200.0)
    clock[0] += 0.25
    pts_hold = make_base_hand(320.0, 200.0)
    r_re = ctrl.process_frame(pose_id=8, landmarks_px=pts_hold)
    assert r_re["progressive_gauge"]["reanchored"] is True
    assert r_re["progressive_gauge"]["anchor_xy"][1] == pytest.approx(pts_hold[9][1], abs=1e-3)

    # 5. Reverse downward from new anchor y=200 -> BRIGHTNESS_DECREASE
    clock[0] += 0.05
    r_dn = ctrl.process_frame(pose_id=8, landmarks_px=make_base_hand(320.0, 226.0))
    assert r_dn["action"] == "BRIGHTNESS_DECREASE"
