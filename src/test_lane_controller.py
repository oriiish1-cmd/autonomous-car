from __future__ import annotations

import cv2
import numpy as np

from car_profile import apply_conservative_mode, load_car_profile
from lane_controller import VisionLaneController


def _make_track(curve_dx: int = 0, car_offset_x: int = 0, with_dash: bool = True) -> np.ndarray:
    img = np.full((360, 640, 3), 100, dtype=np.uint8)
    for y in range(190, 360):
        t = (359 - y) / 170.0
        cx = 320 - car_offset_x + int(curve_dx * (t ** 1.4))
        lx = max(20, cx - int(190 - 70 * t))
        rx = min(620, cx + int(190 - 70 * t))
        cv2.line(img, (lx, y), (rx, y), (210, 210, 210), 1)
        cv2.line(img, (lx, y), (lx, y), (15, 15, 15), 6)
        cv2.line(img, (rx, y), (rx, y), (15, 15, 15), 6)
    if with_dash:
        for y0, y1 in [(305, 352), (258, 282), (222, 240)]:
            t0, t1 = (359 - y0) / 170.0, (359 - y1) / 170.0
            x0 = 320 - car_offset_x + int(curve_dx * (t0 ** 1.4))
            x1 = 320 - car_offset_x + int(curve_dx * (t1 ** 1.4))
            cv2.line(img, (x0, y0), (x1, y1), (15, 15, 15), 6)
    return img


def test_off_board_blue_outside_roi_rejected() -> None:
    prof = load_car_profile("configs/default_fpv.json")
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    frame = _make_track(curve_dx=0, car_offset_x=0)
    # Paint a bright blue patch outside the ROI trapezoid (top-left corner of ROI)
    cv2.rectangle(frame, (0, 202), (35, 240), (255, 80, 0), -1)
    cmd, cx = ctrl.step(frame, dt=0.04)
    assert ctrl.last_debug.road_mask_roi is not None
    # Top-left corner of ROI must remain False in road_mask_roi
    assert not np.any(ctrl.last_debug.road_mask_roi[:15, :15])
    assert 300 <= cx <= 340 and 45.0 <= cmd.wheel <= 55.0


def test_left_margin_zero_without_dash_no_jump_to_85() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    # Establish a normal centered state first
    ctrl.step(_make_track(0, 0, with_dash=True), dt=0.04)
    # Now simulate left_margin == 0 without DASH backup (near_s weak/shifted far left, no dashes)
    frame = _make_track(0, -175, with_dash=False)
    cmd, _ = ctrl.step(frame, dt=0.04)
    assert cmd.wheel < 80.0, f"Expected no jump to 85% without DASH backup, got {cmd.wheel:.2f}"


def test_gentle_turn_no_regression_and_recovery() -> None:
    prof = load_car_profile("configs/default_fpv.json")
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    for _ in range(4):
        cmd_r, _ = ctrl.step(_make_track(curve_dx=45, car_offset_x=0), dt=0.04)
    assert 50.0 < cmd_r.wheel < 75.0
    assert cmd_r.speed >= prof.vision.min_speed

    # Simulate stopped state then clean recovery on straight track
    ctrl._was_stopped = True
    ctrl._smooth_wheel = 85.0
    cmd_rec, _ = ctrl.step(_make_track(curve_dx=0, car_offset_x=0), dt=0.04)
    assert cmd_rec.wheel < 72.0, f"Expected clean recovery from extreme wheel, got {cmd_rec.wheel:.2f}"


def test_prolonged_boundary_run_and_wheel_sync() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    ctrl.step(_make_track(0, 0), dt=0.04)

    # 1. At a 90-degree corner (one side open, mid/far open), car must NOT freeze at speed=0
    corner_frame = _make_track(0, -175, with_dash=False)
    cv2.rectangle(corner_frame, (190, 260), (350, 360), (20, 20, 20), -1)
    for _ in range(8):
        cmd_c, _ = ctrl.step(corner_frame, dt=0.04)
    assert cmd_c.speed > 0.0 and ctrl.last_debug.stop_reason == "", (
        f"Expected no corner freeze when side is open, got speed={cmd_c.speed}, stop={ctrl.last_debug.stop_reason}"
    )

    # 2. Genuine full-front blockage (shoe/wall across front, no mid/far open) must stop & sync wheel=50
    ctrl.reset()
    ctrl.step(_make_track(0, 0), dt=0.04)
    blocked_frame = _make_track(0, 0, with_dash=False)
    cv2.rectangle(blocked_frame, (40, 200), (600, 360), (20, 20, 20), -1)
    for _ in range(8):
        cmd, _ = ctrl.step(blocked_frame, dt=0.04)
    assert ctrl.last_debug.stop_reason in ("LOST", "OFF_TRACK", "BLOCKED", "BOUNDARY"), (
        f"Expected stop on full blockage, got {ctrl.last_debug.stop_reason}"
    )
    assert cmd.speed == 0.0 and cmd.wheel == 50.0, f"Expected wheel=50.0 synced on stop, got {cmd.wheel}"

    # Return to clean track: must recover cleanly without stuck extreme steering
    cmd_res, _ = ctrl.step(_make_track(0, 0), dt=0.04)
    assert 40.0 <= cmd_res.wheel <= 60.0, f"Expected clean centered resume, got {cmd_res.wheel}"


def test_curve_margin_switch_no_zigzag_and_solid_backup() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    # (b) SOLID backup when DASH is missing on a right curve
    cmd_sb, _ = ctrl.step(_make_track(curve_dx=80, car_offset_x=110, with_dash=False), dt=0.04)
    assert ctrl.last_debug.mode == "CORR" and ctrl.last_debug.lane_detected

    # (a) Sudden switch from right_margin=0 to left_margin=0 during active curve must not whip-saw to 85%
    for _ in range(3):
        cmd_r0, _ = ctrl.step(_make_track(curve_dx=80, car_offset_x=165, with_dash=False), dt=0.04)
    cmd_l0, _ = ctrl.step(_make_track(curve_dx=80, car_offset_x=-165, with_dash=False), dt=0.04)
    assert abs(cmd_l0.wheel - cmd_r0.wheel) <= 18.0 and cmd_l0.wheel < 50.0, (
        f"Expected bounded non-whipsaw reversal on margin switch, got {cmd_r0.wheel:.1f} -> {cmd_l0.wheel:.1f}"
    )

    # (d) dt=0.205s jump must damp d_error without wiping active turn wheel to 50.0
    ctrl.reset()
    for _ in range(4):
        cmd_pre, _ = ctrl.step(_make_track(curve_dx=60, car_offset_x=0), dt=0.05)
    cmd_dt, _ = ctrl.step(_make_track(curve_dx=60, car_offset_x=0), dt=0.205)
    assert abs(cmd_dt.wheel - cmd_pre.wheel) < 6.0


def test_sharp_curve_clearance_and_off_track() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    # Sharp right curve where road curves away from straight center box (|curvature| > 0.35)
    sharp_r = _make_track(curve_dx=220, car_offset_x=40, with_dash=False)
    for _ in range(4):
        cmd_sr, _ = ctrl.step(sharp_r, dt=0.05)
    assert ctrl.last_debug.clearance > 0.25, f"Expected curved clearance > 0.25, got {ctrl.last_debug.clearance}"
    assert ctrl.last_debug.stop_reason != "BOUNDARY"
    assert cmd_sr.wheel >= 50.0, f"Expected steering with right curve (>=50), got {cmd_sr.wheel}"

    # OFF_TRACK on grey floor (no mid_s/far_s, no DASH, only stray bottom patch)
    ctrl.reset()
    grey = np.full((360, 640, 3), 105, dtype=np.uint8)
    # Stray bright bottom-only patch with dark line
    cv2.rectangle(grey, (100, 315), (540, 360), (190, 190, 190), -1)
    cv2.line(grey, (100, 315), (540, 315), (20, 20, 20), 4)
    for _ in range(4):
        cmd_off, _ = ctrl.step(grey, dt=0.05)
    assert not ctrl.last_debug.lane_detected, "Expected OFF_TRACK/LOST on bottom-only floor patch"
    assert cmd_off.speed == 0.0 and cmd_off.wheel == 50.0


def test_moderate_slowdown_and_gentle_turn_response() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    # 1. Gentle turn (curve_dx=30) steers less than a sharp turn (curve_dx=140), while still responding > 50
    for _ in range(5):
        cmd_g, _ = ctrl.step(_make_track(curve_dx=30, car_offset_x=0), dt=0.05)
    ctrl.reset()
    for _ in range(5):
        cmd_sharp, _ = ctrl.step(_make_track(curve_dx=140, car_offset_x=0), dt=0.05)
    assert 50.5 <= cmd_g.wheel < cmd_sharp.wheel, (
        f"Expected gentle ({cmd_g.wheel:.2f}) < sharp ({cmd_sharp.wheel:.2f})"
    )

    # 2. Moderate slowdown near boundary when lane_ok=1 and not BOUNDARY (speed >= 0.70 * min_speed)
    ctrl.reset()
    near_wall = _make_track(curve_dx=30, car_offset_x=-110)
    for _ in range(6):
        cmd_nw, _ = ctrl.step(near_wall, dt=0.05)
    assert ctrl.last_debug.lane_detected and ctrl.last_debug.stop_reason == ""
    assert cmd_nw.speed >= prof.vision.min_speed * 0.70, (
        f"Expected moving floor >= {prof.vision.min_speed * 0.70:.1f}, got {cmd_nw.speed:.2f}"
    )

    # 3. Sharp curve with margin=0 must not lock to 85%
    ctrl.reset()
    sharp_edge = _make_track(curve_dx=120, car_offset_x=165, with_dash=False)
    for _ in range(4):
        cmd_se, _ = ctrl.step(sharp_edge, dt=0.05)
    assert 18.0 < cmd_se.wheel < 82.0, f"Expected no edge lockup on sharp curve, got {cmd_se.wheel:.2f}"


def test_uncertainty_slowdown() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    # Clear track with DASH + far lookahead
    for _ in range(5):
        cmd_clear, _ = ctrl.step(_make_track(curve_dx=0, car_offset_x=0, with_dash=True), dt=0.05)

    # Uncertain track: no DASH and no far_s (upper road occluded)
    uncertain = _make_track(curve_dx=0, car_offset_x=0, with_dash=False)
    cv2.rectangle(uncertain, (0, 200), (640, 255), (100, 100, 100), -1)
    for _ in range(5):
        cmd_unc, _ = ctrl.step(uncertain, dt=0.05)
    assert cmd_unc.speed < cmd_clear.speed, (
        f"Expected uncertainty slowdown ({cmd_unc.speed:.1f} < {cmd_clear.speed:.1f})"
    )


def test_early_sharp_turn_in_without_cutting_inside() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    # Approaching a sharp right U-turn: near_s still centered, far_s already curving sharply right
    for _ in range(3):
        cmd_early, _ = ctrl.step(_make_track(curve_dx=160, car_offset_x=0), dt=0.05)
    # Must initiate a clear right turn early (>= 58%), while not pinning to 85%
    assert 58.0 <= cmd_early.wheel < 82.0, (
        f"Expected moderate early turn-in [58..82), got {cmd_early.wheel:.2f}"
    )


def test_sharp_turn_brief_drop_recovery() -> None:
    prof = apply_conservative_mode(load_car_profile("configs/my_car.json"))
    ctrl = VisionLaneController.from_vision_config(prof.vision)
    sharp_r = _make_track(curve_dx=200, car_offset_x=0, with_dash=True)
    for _ in range(6):
        cmd_turn, _ = ctrl.step(sharp_r, dt=0.05)
    assert cmd_turn.wheel >= 65.0 and cmd_turn.speed > 0.0, (
        f"Expected sharp turn wheel>=65, got {cmd_turn.wheel:.2f}"
    )

    # Simulate 2 blank/lost frames mid-turn: must hold turn & moving torque without OFF_TRACK stop
    blank = np.full((360, 640, 3), 100, dtype=np.uint8)
    for _ in range(2):
        cmd_hold, _ = ctrl.step(blank, dt=0.05)
        assert ctrl.last_debug.stop_reason == "", f"Expected no early stop, got {ctrl.last_debug.stop_reason}"
        assert cmd_hold.speed > 0.0 and cmd_hold.wheel >= 60.0

    # Recover back onto the sharp turn smoothly
    cmd_rec, _ = ctrl.step(sharp_r, dt=0.05)
    assert ctrl.last_debug.lane_detected and cmd_rec.wheel >= 65.0 and cmd_rec.speed > 0.0

    # Prolonged loss (>= max_lost_frames) must still trigger OFF_TRACK stop
    for _ in range(prof.vision.max_lost_frames + 2):
        cmd_stop, _ = ctrl.step(blank, dt=0.05)
    assert cmd_stop.speed == 0.0 and ctrl.last_debug.stop_reason in ("LOST", "OFF_TRACK")


if __name__ == "__main__":
    test_off_board_blue_outside_roi_rejected()
    test_left_margin_zero_without_dash_no_jump_to_85()
    test_gentle_turn_no_regression_and_recovery()
    test_prolonged_boundary_run_and_wheel_sync()
    test_curve_margin_switch_no_zigzag_and_solid_backup()
    test_sharp_curve_clearance_and_off_track()
    test_moderate_slowdown_and_gentle_turn_response()
    test_uncertainty_slowdown()
    test_early_sharp_turn_in_without_cutting_inside()
    test_sharp_turn_brief_drop_recovery()
    print("ALL LANE CONTROLLER UNIT TESTS PASSED")
