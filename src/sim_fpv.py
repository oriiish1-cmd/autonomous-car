from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class CarState:
    x: float
    y: float
    angle: float


@dataclass
class DriveCommand:
    wheel: float  # 0..100 (50 = straight)
    speed: float  # 0..100 (0 = stop, no reverse)


def build_video1_track(width: int = 1100, height: int = 760) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """מסלול בהשראת video_1.mp4: משטח לבן, גבולות שחורים וקו אמצעי מקווקו שחור."""
    canvas = np.full((height, width, 3), (48, 44, 42), dtype=np.uint8)
    road_mask = np.zeros((height, width), dtype=np.uint8)

    center_pts = np.array([
        [170, 150], [560, 150], [880, 150], [970, 235],
        [930, 350], [720, 385], [600, 470], [790, 560],
        [950, 625], [820, 675], [220, 675], [130, 585],
        [150, 360], [130, 220],
    ], dtype=np.float32)

    smooth_center: list[tuple[float, float]] = []
    n = len(center_pts)
    for i in range(n):
        p0 = center_pts[(i - 1) % n]
        p1 = center_pts[i]
        p2 = center_pts[(i + 1) % n]
        p3 = center_pts[(i + 2) % n]
        for s in range(25):
            t = s / 25.0
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            smooth_center.append((float(pt[0]), float(pt[1])))

    pts_arr = np.array([(int(x), int(y)) for x, y in smooth_center], dtype=np.int32)
    lane_width_px = 128

    cv2.polylines(canvas, [pts_arr], True, (20, 20, 20), lane_width_px + 10)
    cv2.polylines(canvas, [pts_arr], True, (238, 240, 242), lane_width_px - 10)
    cv2.polylines(road_mask, [pts_arr], True, 255, lane_width_px - 18)

    for i in range(0, len(smooth_center) - 1, 8):
        p_a = (int(smooth_center[i][0]), int(smooth_center[i][1]))
        p_b = (int(smooth_center[min(i + 3, len(smooth_center) - 1)][0]), int(smooth_center[min(i + 3, len(smooth_center) - 1)][1]))
        cv2.line(canvas, p_a, p_b, (25, 25, 25), 5)

    return canvas, road_mask, np.array(smooth_center, dtype=np.float32)


def sample_fpv_view(track: np.ndarray, state: CarState, out_w: int = 640, out_h: int = 360) -> np.ndarray:
    horizon = int(out_h * 0.34)
    fpv = np.full((out_h, out_w, 3), (62, 58, 55), dtype=np.uint8)

    steps = 36
    fwd_x = math.cos(state.angle)
    fwd_y = math.sin(state.angle)
    right_x = -fwd_y
    right_y = fwd_x

    for i in range(steps):
        t = i / (steps - 1)
        dist = 24.0 + (1.0 - t) * 145.0
        half_span = 22.0 + t * 88.0

        cx = state.x + fwd_x * dist
        cy = state.y + fwd_y * dist

        lx = cx - right_x * half_span
        ly = cy - right_y * half_span
        rx = cx + right_x * half_span
        ry = cy + right_y * half_span

        xs = np.clip(np.linspace(lx, rx, out_w).astype(np.int32), 0, track.shape[1] - 1)
        ys = np.clip(np.linspace(ly, ry, out_w).astype(np.int32), 0, track.shape[0] - 1)

        y_start = int(horizon + t * (out_h - horizon))
        y_end = int(horizon + ((i + 1) / steps) * (out_h - horizon))
        row_colors = track[ys, xs]
        for y_dst in range(y_start, min(out_h, y_end)):
            fpv[y_dst, :] = row_colors

    return fpv


def compute_command_from_lookahead(state: CarState, path: np.ndarray, path_idx: int, lookahead: int = 12) -> tuple[DriveCommand, int, int]:
    n = len(path)
    target_idx = (path_idx + lookahead) % n
    tx, ty = float(path[target_idx, 0]), float(path[target_idx, 1])

    desired_angle = math.atan2(ty - state.y, tx - state.x)
    angle_err = (desired_angle - state.angle + math.pi) % (2 * math.pi) - math.pi

    wheel = float(np.clip(50.0 + (angle_err / 0.65) * 45.0, 5.0, 95.0))
    turn_penalty = min(1.0, abs(angle_err) / 0.7)
    speed = float(np.clip(72.0 * (1.0 - 0.52 * turn_penalty), 28.0, 76.0))

    # מיקום אופקי משוער של הקו הצהוב ב-FPV לפי שגיאת הזווית
    center_x = int(np.clip(320 + angle_err * 240, 60, 580))
    return DriveCommand(wheel=wheel, speed=speed), center_x, target_idx


def draw_overlay(fpv: np.ndarray, cmd: DriveCommand, center_x: int) -> np.ndarray:
    out = fpv.copy()
    h, _, _ = out.shape
    cv2.line(out, (center_x, int(h * 0.45)), (center_x, h - 1), (0, 255, 255), 3)
    cv2.putText(out, f"Wheel: {cmd.wheel:.0f}%", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 220, 0), 2)
    cv2.putText(out, f"Speed: {cmd.speed:.0f}%", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 220, 0), 2)
    return out


def run_sim(frames_count: int = 900, fps: float = 30.0) -> None:
    out_dir = Path("runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    track, _, path = build_video1_track()
    n = len(path)
    path_idx = 0
    start_pt = path[0]
    next_pt = path[1]
    state = CarState(x=float(start_pt[0]), y=float(start_pt[1]), angle=math.atan2(float(next_pt[1] - start_pt[1]), float(next_pt[0] - start_pt[0])))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_writer = cv2.VideoWriter(str(out_dir / "video1_sim_raw.mp4"), fourcc, fps, (640, 360))
    overlay_writer = cv2.VideoWriter(str(out_dir / "video1_sim_overlay.mp4"), fourcc, fps, (640, 360))

    with (out_dir / "video1_sim_run.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "frame", "wheel", "speed"])

        for idx in range(frames_count):
            t = idx / fps
            fpv = sample_fpv_view(track, state)
            cmd, center_x, target_idx = compute_command_from_lookahead(state, path, path_idx)
            overlay = draw_overlay(fpv, cmd, center_x)

            # התקדמות קדימה רציפה (ללא רוורס וללא קפיצה אחורה)
            step_px = (cmd.speed / 100.0) * 6.5
            tx, ty = float(path[target_idx, 0]), float(path[target_idx, 1])
            dx, dy = tx - state.x, ty - state.y
            dist = math.hypot(dx, dy) + 1e-6
            desired_angle = math.atan2(dy, dx)
            angle_diff = (desired_angle - state.angle + math.pi) % (2 * math.pi) - math.pi
            new_angle = state.angle + float(np.clip(angle_diff, -0.22, 0.22))

            move = min(step_px, dist)
            new_x = state.x + (dx / dist) * move
            new_y = state.y + (dy / dist) * move

            # קידום אינדקס המסלול קדימה בלבד
            while True:
                nxt = (path_idx + 1) % n
                d_curr = math.hypot(state.x - float(path[path_idx, 0]), state.y - float(path[path_idx, 1]))
                d_nxt = math.hypot(new_x - float(path[nxt, 0]), new_y - float(path[nxt, 1]))
                if d_nxt < d_curr or d_nxt < 22.0:
                    path_idx = nxt
                    if d_nxt >= 22.0:
                        break
                else:
                    break

            state = CarState(x=new_x, y=new_y, angle=new_angle)

            raw_writer.write(fpv)
            overlay_writer.write(overlay)
            writer.writerow([f"{t:.3f}", idx, f"{cmd.wheel:.2f}", f"{cmd.speed:.2f}"])

            map_view = track.copy()
            cv2.circle(map_view, (int(state.x), int(state.y)), 9, (0, 140, 255), -1)
            cv2.imshow("Video1 Track Map", map_view)
            cv2.imshow("Video1 FPV Overlay", overlay)
            if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == 27:
                break

    raw_writer.release()
    overlay_writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_sim()