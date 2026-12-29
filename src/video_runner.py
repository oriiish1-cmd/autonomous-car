from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from car_profile import CarProfile, DEFAULT_PROFILE_PATH, apply_camera_transform, apply_conservative_mode, load_car_profile
from lane_controller import DriveCommand, LaneDebugInfo, VisionLaneController

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent


def draw_overlay(
    frame: np.ndarray,
    cmd: DriveCommand,
    center_x: int,
    debug: LaneDebugInfo | None = None,
    car_name: str | None = None,
    raw_bytes: tuple[int, int] | None = None,
) -> np.ndarray:
    out = frame.copy()
    h, w, _ = out.shape

    if debug is not None and debug.road_mask_roi is not None:
        y0 = debug.roi_top_px
        roi_h = h - y0
        if roi_h > 0:
            road_full = cv2.resize(
                debug.road_mask_roi.astype(np.uint8),
                (w, roi_h),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
            tint = out[y0:, :]
            tint[road_full] = (tint[road_full] * 0.65 + np.array([0, 175, 0]) * 0.35).astype(np.uint8)
            if debug.solid_mask_roi is not None and debug.dash_mask_roi is not None:
                solid_full = cv2.resize(
                    debug.solid_mask_roi.astype(np.uint8),
                    (w, roi_h),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
                dash_full = cv2.resize(
                    debug.dash_mask_roi.astype(np.uint8),
                    (w, roi_h),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
                tint[solid_full] = (tint[solid_full] * 0.45 + np.array([0, 0, 225]) * 0.55).astype(np.uint8)
                tint[dash_full] = (tint[dash_full] * 0.45 + np.array([255, 220, 0]) * 0.55).astype(np.uint8)
            elif debug.barrier_mask_roi is not None:
                bar_full = cv2.resize(
                    debug.barrier_mask_roi.astype(np.uint8),
                    (w, roi_h),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
                tint[bar_full] = (tint[bar_full] * 0.50 + np.array([0, 0, 210]) * 0.50).astype(np.uint8)

        row_colors = {
            "far": (255, 200, 0),
            "mid": (0, 255, 255),
            "near": (255, 120, 0),
        }
        prev_pt: tuple[int, int] | None = None
        for key in ("near", "mid", "far"):
            if key in debug.row_points:
                cx, ry, x0, x1 = debug.row_points[key]
                col = row_colors[key]
                cv2.line(out, (x0, ry), (x1, ry), col, 1)
                cv2.circle(out, (cx, ry), 4, col, -1)
                if prev_pt is not None and not debug.dash_points:
                    cv2.line(out, prev_pt, (cx, ry), (0, 255, 255), 2)
                prev_pt = (cx, ry)

        # Draw detected dashed-line chain (magenta = nearest dash, yellow = lookahead dashes)
        if debug.dash_points:
            if len(debug.dash_points) >= 2:
                cv2.polylines(out, [np.array(debug.dash_points, dtype=np.int32)], False, (255, 0, 255), 2)
            for idx_d, pt in enumerate(debug.dash_points):
                cv2.circle(out, pt, 7 if idx_d == 0 else 5, (255, 0, 255) if idx_d == 0 else (0, 255, 255), -1)

    # Center steering target vertical marker
    cv2.line(out, (center_x, int(h * 0.48)), (center_x, h - 1), (0, 255, 255), 2)
    # Image midline reference
    cv2.line(out, (w // 2, h - 35), (w // 2, h - 1), (220, 220, 220), 2)

    panel_h = 132 if (debug is not None or car_name or raw_bytes) else 88
    panel = out.copy()
    cv2.rectangle(panel, (12, 10), (350, panel_h), (18, 18, 18), -1)
    cv2.addWeighted(panel, 0.65, out, 0.35, 0, out)

    if debug is not None and debug.stop_reason:
        status_color = (0, 60, 255)
    elif debug is None or debug.lane_detected:
        status_color = (0, 255, 120)
    else:
        status_color = (0, 140, 255)
    cv2.putText(out, f"Wheel: {cmd.wheel:.0f}%", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, status_color, 2)
    cv2.putText(out, f"Speed: {cmd.speed:.0f}%", (22, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.72, status_color, 2)

    extra_parts: list[str] = []
    if debug is not None:
        tag = debug.mode if debug.mode else ("OK" if debug.lane_detected else "LOST")
        extra_parts.append(f"{tag} clr={debug.clearance:.2f} crv={debug.curvature:+.2f}")
        cls_tag = f"SOLID:{debug.solid_count} DASH:{debug.dash_count}"
        extra_parts.append(f"L={debug.left_margin:.2f} R={debug.right_margin:.2f} | {cls_tag}")
    if raw_bytes is not None and raw_bytes[0] >= 0:
        extra_parts.append(f"s=0x{raw_bytes[0]:02x} t=0x{raw_bytes[1]:02x}")
    if car_name:
        extra_parts.append(car_name)

    if extra_parts:
        cv2.putText(
            out,
            extra_parts[0],
            (22, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 230, 230),
            1,
        )
    if len(extra_parts) >= 2:
        cv2.putText(
            out,
            extra_parts[1],
            (22, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (180, 240, 255),
            1,
        )
    if len(extra_parts) >= 3:
        cv2.putText(
            out,
            " | ".join(extra_parts[2:]),
            (22, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 220, 255),
            1,
        )
    return out


def _open_writer(path_base: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    # Prefer H.264 (avc1) so Windows Media Player, VS Code, and browsers open the MP4 reliably
    candidates = [
        ("avc1", path_base.with_suffix(".mp4")),
        ("mp4v", path_base.with_suffix(".mp4")),
        ("XVID", path_base.with_suffix(".avi")),
    ]
    for codec, out_path in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, size)
        if writer.isOpened():
            return writer, out_path
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {path_base}")


def run_on_source(
    source: str | int,
    run_name: str = "video_run",
    show: bool = True,
    car_profile: CarProfile | None = None,
) -> None:
    profile = car_profile or load_car_profile(DEFAULT_PROFILE_PATH)

    if isinstance(source, str) and not source.startswith(("rtsp://", "http://")):
        src_path = Path(source)
        if not src_path.is_absolute():
            if not src_path.exists() and (REPO_ROOT / src_path).exists():
                src_path = REPO_ROOT / src_path
        if not src_path.exists():
            raise FileNotFoundError(f"Video file not found: {src_path.resolve()}")
        cap_source: str | int = str(src_path)
    else:
        cap_source = source

    cap = cv2.VideoCapture(cap_source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {cap_source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360

    out_dir = SRC_DIR / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{run_name}.csv"
    raw_writer, raw_path = _open_writer(out_dir / f"{run_name}_raw", fps, (width, height))
    overlay_writer, overlay_path = _open_writer(out_dir / f"{run_name}_overlay", fps, (width, height))

    print(f"[INFO] Source={cap_source} | {width}x{height} @ {fps:.1f} FPS | car={profile.name} | run_name={run_name}")

    controller = VisionLaneController.from_vision_config(profile.vision)
    frame_idx = 0

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "frame", "wheel", "speed", "lane_ok", "clearance", "curvature"])

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = apply_camera_transform(frame, profile.camera)
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                cmd, center_x = controller.step(frame, dt=1.0 / max(1.0, fps))
                dbg = controller.last_debug
                overlay = draw_overlay(frame, cmd, center_x, debug=dbg, car_name=profile.name)

                t = frame_idx / fps
                raw_writer.write(frame)
                overlay_writer.write(overlay)
                writer.writerow([
                    f"{t:.3f}",
                    frame_idx,
                    f"{cmd.wheel:.2f}",
                    f"{cmd.speed:.2f}",
                    int(dbg.lane_detected),
                    f"{dbg.clearance:.3f}",
                    f"{dbg.curvature:.3f}",
                ])

                if show:
                    cv2.imshow("FPV Overlay", overlay)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                frame_idx += 1
    finally:
        cap.release()
        raw_writer.release()
        overlay_writer.release()
        if show:
            cv2.destroyAllWindows()

    print(
        f"[DONE] Frames={frame_idx} | Saved: "
        f"{raw_path.resolve()}, {overlay_path.resolve()}, {csv_path.resolve()}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lane controller on a recorded video or stream")
    parser.add_argument("source", nargs="?", default="data/4.mp4", help="Video file path or RTSP URL")
    parser.add_argument("run_name", nargs="?", default="video_run", help="Base name for outputs in src/runs")
    parser.add_argument("--car", default=str(DEFAULT_PROFILE_PATH), help="Path to car JSON profile")
    parser.add_argument("--conservative", action="store_true", help="Limit speed and damp steering to reduce rollover risk")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV preview window")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prof = load_car_profile(args.car)
    if args.conservative:
        apply_conservative_mode(prof)
    print(f"[INFO] Car profile: {prof.name} | path={Path(args.car).resolve()} | steering_invert={prof.control.steering_invert}")
    run_on_source(args.source, run_name=args.run_name, show=not args.no_show, car_profile=prof)
