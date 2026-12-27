from __future__ import annotations

import argparse
import csv
import signal
import sys
import time
from pathlib import Path
import cv2

from lane_controller import DriveCommand, VisionLaneController
from udp_sender import UdpCommandSender, UdpSenderConfig
from video_runner import SRC_DIR, _open_writer, draw_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live vision + UDP runner for NO.6406")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0), stream URL, or video path")
    parser.add_argument("--run-name", default="live_run", help="Base name for logs in src/runs")
    parser.add_argument("--host", default="172.16.11.1", help="Vehicle UDP IP")
    parser.add_argument("--port", type=int, default=23458, help="Vehicle UDP port")
    parser.add_argument("--protocol", choices=["json", "csv"], default="json")
    parser.add_argument("--dry-run", action="store_true", help="Print UDP packets without sending")
    parser.add_argument("--max-speed", type=float, default=25.0, help="Safety speed cap (0..100)")
    parser.add_argument("--heartbeat", type=float, default=0.20, help="Heartbeat interval in seconds")
    parser.add_argument("--frame-timeout", type=float, default=0.50, help="Stop if no frame for N sec")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV window")
    return parser.parse_args()


def _resolve_source(raw: str) -> str | int:
    if raw.isdigit():
        return int(raw)
    return raw


def main() -> None:
    args = parse_args()
    stop_requested = False

    def _on_sigint(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sigint)

    cap_source = _resolve_source(args.source)
    cap = cv2.VideoCapture(cap_source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {cap_source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360

    out_dir = SRC_DIR / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.run_name}.csv"
    raw_writer, raw_path = _open_writer(out_dir / f"{args.run_name}_raw", fps, (width, height))
    overlay_writer, overlay_path = _open_writer(out_dir / f"{args.run_name}_overlay", fps, (width, height))

    controller = VisionLaneController()
    sender = UdpCommandSender(
        UdpSenderConfig(
            host=args.host,
            port=args.port,
            dry_run=args.dry_run,
            heartbeat_interval_s=args.heartbeat,
            max_speed_cap=args.max_speed,
            protocol=args.protocol,
        )
    )

    sender.start()
    last_ok_frame = time.monotonic()
    frame_idx = 0
    t0 = time.monotonic()

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "frame", "wheel", "speed", "sent_wheel", "sent_speed"])

            while not stop_requested:
                ok, frame = cap.read()
                now = time.monotonic()

                if not ok:
                    if now - last_ok_frame >= args.frame_timeout:
                        sender.stop_vehicle()
                    time.sleep(0.02)
                    continue

                last_ok_frame = now
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                cmd, center_x = controller.step(frame)
                sent_cmd = sender.send_command(cmd)
                overlay = draw_overlay(frame, sent_cmd, center_x)

                raw_writer.write(frame)
                overlay_writer.write(overlay)
                writer.writerow([
                    f"{now - t0:.3f}",
                    frame_idx,
                    f"{cmd.wheel:.2f}",
                    f"{cmd.speed:.2f}",
                    f"{sent_cmd.wheel:.2f}",
                    f"{sent_cmd.speed:.2f}",
                ])

                if not args.no_show:
                    cv2.imshow("NO.6406 Live", overlay)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                frame_idx += 1
    finally:
        sender.close()
        cap.release()
        raw_writer.release()
        overlay_writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    print(f"[DONE] frames={frame_idx} | {raw_path}, {overlay_path}, {csv_path}")


if __name__ == "__main__":
    main()