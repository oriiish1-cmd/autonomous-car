from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from lane_controller import DriveCommand, VisionLaneController

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent


def draw_overlay(frame: np.ndarray, cmd: DriveCommand, center_x: int) -> np.ndarray:
    out = frame.copy()
    h, _, _ = out.shape

    # רקע כהה קטן לקריאות טקסט בכל תאורה
    panel = out.copy()
    cv2.rectangle(panel, (12, 10), (235, 88), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.65, out, 0.35, 0, out)

    cv2.line(out, (center_x, int(h * 0.45)), (center_x, h - 1), (0, 255, 255), 3)
    cv2.putText(out, f"Wheel: {cmd.wheel:.0f}%", (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)
    cv2.putText(out, f"Speed: {cmd.speed:.0f}%", (22, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)
    return out


def _open_writer(path_base: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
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


def run_on_source(source: str | int, run_name: str = "video_run", show: bool = True) -> None:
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

    print(f"[INFO] Source={cap_source} | {width}x{height} @ {fps:.1f} FPS | run_name={run_name}")

    controller = VisionLaneController()
    frame_idx = 0

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "frame", "wheel", "speed"])

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                cmd, center_x = controller.step(frame)
                overlay = draw_overlay(frame, cmd, center_x)

                t = frame_idx / fps
                raw_writer.write(frame)
                overlay_writer.write(overlay)
                writer.writerow([f"{t:.3f}", frame_idx, f"{cmd.wheel:.2f}", f"{cmd.speed:.2f}"])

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


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        src = sys.argv[1]
        name = sys.argv[2] if len(sys.argv) >= 3 else "video_run"
        run_on_source(src, run_name=name)
    else:
        run_on_source("src/runs/video1_sim_raw.mp4", run_name="replay_sim")