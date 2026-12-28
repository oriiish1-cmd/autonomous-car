"""Interactive calibration & manual test tool for ANY WiFi FPV RC car.

Lift the car's wheels off the ground before testing steering/throttle!

Controls (click the OpenCV window, English keyboard layout):
  A / D      Steer left / right
  C          Center steering (includes trim)
  [ / ]      Adjust steering_trim (-1 / +1)
  I          Toggle steering_invert (if A/D are reversed on this car)
  W / S      Test forward / backward (backward is ONLY for manual testing)
  SPACE      Stop throttle (keep steering)
  X          Full stop + center steering
  - / =      Adjust throttle_forward_min (find the motor deadband!)
  T          Toggle throttle_invert (if forward/backward are reversed)
  F / V / R  Camera flip horizontal / flip vertical / rotate 90 deg
  P          Save screenshot to ./assets
  K          Save calibrated profile JSON to --save path
  Q / ESC    Quit safely (sends 10x stop + center packets)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

from car_profile import (
    DEFAULT_PROFILE_PATH,
    REPO_ROOT,
    apply_camera_transform,
    clamp_int,
    load_car_profile,
    map_wheel_to_byte,
    save_car_profile,
)
from rtsp_stream import AutoReconnectRTSP
from udp_sender import UdpCommandSender, UdpSenderConfig

SCREENSHOT_DIR = REPO_ROOT / "assets"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate and manually test a WiFi FPV RC car")
    parser.add_argument("--car", default=str(DEFAULT_PROFILE_PATH), help="Input car JSON profile")
    parser.add_argument("--save", default=None, help="Output JSON path when pressing K (defaults to --car)")
    parser.add_argument("--ip", default=None, help="Override car IP")
    parser.add_argument("--port", type=int, default=None, help="Override UDP control port")
    parser.add_argument("--rtsp", default=None, help="Override RTSP video URL")
    parser.add_argument("--dry-run", action="store_true", help="Do not send real UDP packets")
    parser.add_argument("--no-video", action="store_true", help="Use a blank status window (test UDP before RTSP)")
    return parser.parse_args()


def _make_blank_canvas(w: int = 640, h: int = 360) -> np.ndarray:
    return np.full((h, w, 3), (30, 32, 36), dtype=np.uint8)


def main() -> None:
    args = parse_args()
    profile = load_car_profile(args.car)
    save_path = Path(args.save) if args.save else Path(args.car)

    if args.ip:
        profile.network.car_ip = args.ip
    if args.port is not None:
        profile.network.control_port = args.port
    if args.rtsp:
        profile.network.rtsp_url = args.rtsp
    profile.name = save_path.stem

    rtsp: AutoReconnectRTSP | None = None
    if not args.no_video:
        rtsp = AutoReconnectRTSP(profile.network.rtsp_url).start()

    sender = UdpCommandSender(
        config=UdpSenderConfig(
            host=profile.network.car_ip,
            port=profile.network.control_port,
            dry_run=args.dry_run,
            heartbeat_interval_s=profile.protocol.heartbeat_interval_s,
            max_speed_cap=100.0,
            protocol="binary16",
            stop_repeats=profile.protocol.stop_repeats,
            stop_interval_s=profile.protocol.stop_interval_s,
        ),
        profile=profile,
    )
    sender.start()

    wheel_pct = 50.0  # 0=left, 50=center, 100=right
    throttle_mode = 0  # 0=stop, +1=forward_min test, -1=backward test
    saved_msg = ""
    saved_until = 0.0
    did_save = False

    def _current_bytes() -> tuple[int, int]:
        sb = map_wheel_to_byte(profile, wheel_pct)
        c = profile.control
        if throttle_mode == 0:
            tb = c.throttle_stop
        elif throttle_mode > 0:
            delta = abs(c.throttle_forward_min - c.throttle_stop)
            tb = clamp_int(c.throttle_stop + (-delta if c.throttle_invert else delta), 0, 255)
        else:
            delta = abs(c.throttle_stop - c.throttle_backward_test)
            tb = clamp_int(c.throttle_stop + (delta if c.throttle_invert else -delta), 0, 255)
        return sb, tb

    last_frame: np.ndarray | None = None
    last_frame_ts = 0.0
    print(__doc__)
    print(f"[INFO] Loaded: {args.car} | Save target: {save_path}")
    print(f"[INFO] Target UDP: {profile.network.car_ip}:{profile.network.control_port} | dry_run={args.dry_run}")

    try:
        while True:
            if rtsp is not None:
                is_new, fresh, ts = rtsp.read_latest()
                if is_new and fresh is not None:
                    last_frame = fresh
                    last_frame_ts = ts
                age_s = time.monotonic() - last_frame_ts if last_frame is not None else 999.0
                if last_frame is None or age_s > 2.5:
                    frame = _make_blank_canvas()
                    cv2.putText(frame, rtsp.status[:56], (20, 195),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 160, 255), 2)
                    cv2.putText(frame, f"RTSP: {profile.network.rtsp_url}", (20, 228),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
                else:
                    frame = apply_camera_transform(last_frame, profile.camera)
                    frame = cv2.resize(frame, (640, 360))
                    if age_s > 0.7:
                        cv2.putText(frame, f"Signal jitter ({age_s:.1f}s)...", (18, 342),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2)
            else:
                frame = _make_blank_canvas()
                cv2.putText(frame, "UDP test mode (--no-video)", (20, 195),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 180, 255), 2)
                cv2.putText(frame, f"RTSP: {profile.network.rtsp_url}", (20, 228),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

            sb, tb = _current_bytes()
            sender.send_raw_bytes(sb, tb)
            if sender.last_error:
                err_short = sender.last_error.split(" | ")[0][:68]
                cv2.putText(frame, f"UDP ERROR: {err_short}", (20, 268),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (60, 80, 255), 2)
                cv2.putText(frame, "Connect PC WiFi to the car (and stay connected without internet).", (20, 294),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 200, 255), 1)

            # HUD overlay
            panel = frame.copy()
            cv2.rectangle(panel, (10, 10), (630, 148), (15, 15, 15), -1)
            cv2.addWeighted(panel, 0.65, frame, 0.35, 0, frame)

            c = profile.control
            cv2.putText(
                frame,
                f"Car: {profile.name} | {profile.network.car_ip}:{profile.network.control_port} {'[DRY]' if args.dry_run else '[LIVE]'}",
                (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1,
            )
            cv2.putText(
                frame,
                f"wheel={wheel_pct:.0f}% (byte={sb}/0x{sb:02x})  trim={c.steering_trim:+d}  inv_steer={c.steering_invert}",
                (18, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 140), 1,
            )
            cv2.putText(
                frame,
                f"thr_mode={throttle_mode:+d} (byte={tb}/0x{tb:02x})  fwd_min={c.throttle_forward_min}  inv_thr={c.throttle_invert}",
                (18, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 140), 1,
            )
            cv2.putText(
                frame,
                f"cam: rot={profile.camera.rotate_deg} flipH={profile.camera.flip_h} flipV={profile.camera.flip_v}",
                (18, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1,
            )
            cv2.putText(
                frame,
                "A/D steer | C center | [/] trim | I invS | W/S drive | SPACE stop | -/= fwdMin | T invT | K save | Q quit",
                (18, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 220, 120), 1,
            )

            if time.monotonic() < saved_until and saved_msg:
                cv2.putText(frame, saved_msg, (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            cv2.imshow("WiFi Car Calibration - CLICK HERE", frame)
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if ord("A") <= key <= ord("Z"):
                key += ord("a") - ord("A")

            if key in (27, ord("q")):
                break
            elif key == ord("a"):
                wheel_pct = max(0.0, wheel_pct - 10.0)
            elif key == ord("d"):
                wheel_pct = min(100.0, wheel_pct + 10.0)
            elif key == ord("c"):
                wheel_pct = 50.0
            elif key == ord("["):
                c.steering_trim = clamp_int(c.steering_trim - 1, -30, 30)
            elif key == ord("]"):
                c.steering_trim = clamp_int(c.steering_trim + 1, -30, 30)
            elif key == ord("i"):
                c.steering_invert = not c.steering_invert
            elif key == ord("w"):
                throttle_mode = 1
            elif key == ord("s"):
                throttle_mode = -1
            elif key == ord(" "):
                throttle_mode = 0
            elif key == ord("x"):
                wheel_pct = 50.0
                throttle_mode = 0
            elif key == ord("-"):
                c.throttle_forward_min = clamp_int(c.throttle_forward_min - 1, 129, c.throttle_forward_max)
            elif key in (ord("="), ord("+")):
                c.throttle_forward_min = clamp_int(c.throttle_forward_min + 1, 129, c.throttle_forward_max)
            elif key == ord("t"):
                c.throttle_invert = not c.throttle_invert
            elif key == ord("f"):
                profile.camera.flip_h = not profile.camera.flip_h
            elif key == ord("v"):
                profile.camera.flip_v = not profile.camera.flip_v
            elif key == ord("r"):
                profile.camera.rotate_deg = (profile.camera.rotate_deg + 90) % 360
            elif key == ord("p"):
                os.makedirs(SCREENSHOT_DIR, exist_ok=True)
                out_file = SCREENSHOT_DIR / f"cal_{profile.name}_{int(time.time())}.png"
                cv2.imwrite(str(out_file), frame)
                saved_msg = f"Saved screenshot: {out_file.name}"
                saved_until = time.monotonic() + 2.5
                print(f"[INFO] {saved_msg}")
            elif key == ord("k"):
                written = save_car_profile(profile, save_path)
                did_save = True
                saved_msg = f"Saved profile: {written.name}"
                saved_until = time.monotonic() + 3.0
                print(f"[SAVED] {written.resolve()}")
    finally:
        print("[INFO] Stopping car safely (10x stop+center)...")
        sender.close()
        if rtsp is not None:
            rtsp.close()
        cv2.destroyAllWindows()
        if not did_save and not save_path.exists():
            print(
                f"[INFO] Profile was NOT saved to {save_path} "
                "(press 'K' in English layout inside the window to save)."
            )


if __name__ == "__main__":
    main()
