from __future__ import annotations

import argparse
import csv
import signal
import time
from pathlib import Path

import cv2

from car_profile import DEFAULT_PROFILE_PATH, apply_camera_transform, apply_conservative_mode, load_car_profile
from lane_controller import VisionLaneController
from rtsp_stream import AutoReconnectRTSP
from udp_sender import UdpCommandSender, UdpSenderConfig
from video_runner import SRC_DIR, _open_writer, draw_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live autonomous vision + UDP runner (multi-car profile support)")
    parser.add_argument("--car", default=str(DEFAULT_PROFILE_PATH), help="Path to car JSON profile (configs/*.json)")
    parser.add_argument("--source", default=None, help="Override video source (camera index, RTSP URL, or file path)")
    parser.add_argument("--run-name", default="live_run", help="Base name for logs in src/runs")
    parser.add_argument("--host", default=None, help="Override vehicle UDP IP")
    parser.add_argument("--port", type=int, default=None, help="Override vehicle UDP port")
    parser.add_argument("--protocol", choices=["binary16", "json", "csv"], default=None, help="Override UDP protocol")
    parser.add_argument("--dry-run", action="store_true", help="Log UDP packets without actually sending")
    parser.add_argument("--max-speed", type=float, default=None, help="Safety speed cap (0..100%%)")
    parser.add_argument("--conservative", action="store_true", help="Limit speed and damp steering to reduce rollover risk")
    parser.add_argument("--heartbeat", type=float, default=None, help="Heartbeat interval in seconds (default from profile)")
    parser.add_argument("--frame-timeout", type=float, default=0.50, help="Stop car if no frame for N seconds")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV preview window")
    return parser.parse_args()


def _resolve_source(raw: str) -> str | int:
    if raw.isdigit():
        return int(raw)
    return raw


def main() -> None:
    args = parse_args()
    profile = load_car_profile(args.car)
    if args.conservative:
        apply_conservative_mode(profile)

    # Apply explicit CLI overrides cleanly without mutating the saved JSON file
    host = args.host or profile.network.car_ip
    port = args.port if args.port is not None else profile.network.control_port
    source_raw = args.source if args.source is not None else profile.network.rtsp_url
    protocol = args.protocol or profile.protocol.type
    heartbeat = args.heartbeat if args.heartbeat is not None else profile.protocol.heartbeat_interval_s
    max_speed_cap = args.max_speed if args.max_speed is not None else profile.control.max_speed_cap

    stop_requested = False

    def _on_sigint(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sigint)
    for sig_name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _on_sigint)

    cap_source = _resolve_source(source_raw)
    is_rtsp = isinstance(cap_source, str) and cap_source.startswith("rtsp://")
    is_local_file = isinstance(cap_source, str) and not cap_source.startswith(("rtsp://", "http://", "https://")) and Path(cap_source).exists()
    print(f"[INFO] Car profile: {profile.name} | path={Path(args.car).resolve()} | steering_invert={profile.control.steering_invert}")
    print(f"[INFO] Video source: {cap_source}")
    print(f"[INFO] UDP target: {host}:{port} | protocol={protocol} | dry_run={args.dry_run} | max_speed_cap={max_speed_cap:.0f}%")

    cap = None
    rtsp = None
    if is_rtsp:
        rtsp = AutoReconnectRTSP(cap_source).start()
        fps = 25.0
        width = profile.camera.display_width or 640
        height = profile.camera.display_height or 360
    else:
        cap = cv2.VideoCapture(cap_source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open video source: {cap_source}\n"
                "  Check: 1) Computer connected to the car's WiFi?\n"
                "         2) RTSP URL correct for this car profile?\n"
                "         3) Does the same RTSP URL open in VLC Media Player?"
            )
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0:
            fps = 25.0
        width = profile.camera.display_width or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = profile.camera.display_height or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360

    out_dir = SRC_DIR / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.run_name}.csv"
    raw_writer, raw_path = _open_writer(out_dir / f"{args.run_name}_raw", fps, (width, height))
    overlay_writer, overlay_path = _open_writer(out_dir / f"{args.run_name}_overlay", fps, (width, height))

    controller = VisionLaneController.from_vision_config(profile.vision)
    sender = UdpCommandSender(
        config=UdpSenderConfig(
            host=host,
            port=port,
            dry_run=args.dry_run,
            heartbeat_interval_s=heartbeat,
            max_speed_cap=max_speed_cap,
            wheel_min=profile.vision.wheel_min,
            wheel_max=profile.vision.wheel_max,
            protocol=protocol,
            stop_repeats=profile.protocol.stop_repeats,
            stop_interval_s=profile.protocol.stop_interval_s,
        ),
        profile=profile,
    )

    sender.start()
    controller.reset()
    # Explicitly center steering and stop motors at the start of every run
    print("[INFO] Resetting steering to center & throttle to stop...")
    sender.stop_vehicle(repeats=5, interval_s=0.04)
    print(
        f"[INFO] Active steering: center={profile.control.steering_center} trim={profile.control.steering_trim:+d} "
        f"invert={profile.control.steering_invert} | throttle={profile.control.throttle_forward_min}..{profile.control.throttle_forward_max}"
    )
    last_ok_frame = time.monotonic()
    prev_step_time: float | None = None
    frame_idx = 0
    t0 = time.monotonic()

    print("[INFO] Running! Press Q or ESC in the video window (or Ctrl+C ONCE) to stop safely & finalize MP4.")
    print("[INFO] Do NOT close the terminal window with X while recording (or the MP4 won't open).")

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "time",
                "frame",
                "wheel",
                "speed",
                "sent_wheel",
                "sent_speed",
                "steering_byte",
                "throttle_byte",
                "lane_ok",
                "clearance",
                "curvature",
                "left_margin",
                "right_margin",
                "stop_reason",
                "boundary_run_len",
                "trap_hit_ratio",
            ])

            while not stop_requested:
                if rtsp is not None:
                    ok, frame, _ts = rtsp.read_latest()
                else:
                    ok, frame = cap.read()
                now = time.monotonic()

                if not ok or frame is None:
                    if is_local_file:
                        print("[INFO] End of local video file reached.")
                        break
                    if now - last_ok_frame >= args.frame_timeout:
                        sender.stop_vehicle(repeats=1)
                    if rtsp is not None and not args.no_show:
                        import numpy as np
                        blank = np.full((height, width, 3), (28, 30, 34), dtype=np.uint8)
                        cv2.putText(blank, rtsp.status[:54], (20, height // 2 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 160, 255), 2)
                        cv2.putText(blank, f"RTSP: {cap_source}", (20, height // 2 + 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                        if sender.last_error:
                            cv2.putText(blank, f"UDP: {sender.last_error.split(' | ')[0][:56]}",
                                        (20, height // 2 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 80, 255), 2)
                        cv2.imshow(f"Autonomous Car - {profile.name} (Q/ESC stop)", blank)
                        if (cv2.waitKey(20) & 0xFF) in (27, ord("q")):
                            break
                    else:
                        time.sleep(0.02)
                    continue

                last_ok_frame = now
                dt = (now - prev_step_time) if prev_step_time is not None else (1.0 / max(1.0, fps))
                prev_step_time = now
                frame = apply_camera_transform(frame, profile.camera)
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                cmd, center_x = controller.step(frame, dt=dt)
                dbg = controller.last_debug
                if dbg.stop_reason in ("LOST", "OFF_TRACK", "BLOCKED", "BOUNDARY") or cmd.speed <= 0.0:
                    reason = dbg.stop_reason or "ZERO_SPEED"
                    if dbg.stop_reason == "BOUNDARY" and (dbg.boundary_run_len == 1 or dbg.boundary_run_len % 30 == 0):
                        print(
                            f"[BOUNDARY] frame={frame_idx} boundary_run_len={dbg.boundary_run_len} "
                            f"trap_hit_ratio={dbg.trap_hit_ratio:.3f} L={dbg.left_margin:.2f} R={dbg.right_margin:.2f}"
                        )
                    sent_cmd = sender.safety_stop(reason=reason, repeats=3, interval_s=0.02)
                else:
                    sent_cmd = sender.send_command(cmd)
                overlay = draw_overlay(
                    frame,
                    sent_cmd,
                    center_x,
                    debug=dbg,
                    car_name=profile.name,
                    raw_bytes=(sender.last_steering_byte, sender.last_throttle_byte),
                )

                raw_writer.write(frame)
                overlay_writer.write(overlay)
                writer.writerow([
                    f"{now - t0:.3f}",
                    frame_idx,
                    f"{cmd.wheel:.2f}",
                    f"{cmd.speed:.2f}",
                    f"{sent_cmd.wheel:.2f}",
                    f"{sent_cmd.speed:.2f}",
                    sender.last_steering_byte,
                    sender.last_throttle_byte,
                    int(dbg.lane_detected),
                    f"{dbg.clearance:.3f}",
                    f"{dbg.curvature:.3f}",
                    f"{dbg.left_margin:.3f}",
                    f"{dbg.right_margin:.3f}",
                    dbg.stop_reason,
                    dbg.boundary_run_len,
                    f"{dbg.trap_hit_ratio:.3f}",
                ])
                if frame_idx % 10 == 0:
                    f.flush()

                if not args.no_show:
                    cv2.imshow(f"Autonomous Car - {profile.name} (Q/ESC stop)", overlay)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break

                frame_idx += 1
    finally:
        print("[INFO] Stopping car safely (repeated stop+center packets)...")
        sender.close()
        if rtsp is not None:
            rtsp.close()
        if cap is not None:
            cap.release()
        raw_writer.release()
        overlay_writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    print(f"[DONE] frames={frame_idx} | {raw_path}, {overlay_path}, {csv_path}")


if __name__ == "__main__":
    main()
