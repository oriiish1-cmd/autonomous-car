# בקר נתיב מבוסס סגמנטציה סיבתית מלמטה למעלה (Bottom-Up Causal Corridor):
#
# 1. מאתרים את משטח המסלול הבהיר (בעזרת סף אדפטיבי + סינון רוויה להפחתת השתקפויות)
#    ואת קווי הגבול השחורים.
# 2. מבצעים מילוי סיבתי מלמטה למעלה (Bottom-Up):
#    - עובר חופשי דרך הרווחים שבקו המקווקו השחור (מותר לחצות קו מקווקו).
#    - נחסם על ידי הקווים הרציפים השחורים (אסור לצאת מהם), ואינו דולף ללולאות סמוכות!
# 3. דוגמים 3 שורות Lookahead (קרוב/אמצע/רחוק) + מרחק מקירות + מרווח קדמי פתוח,
#    ומחזירים DriveCommand(wheel, speed) ללא רוורס, מותאם ליעד של 4 הקפות בדקה.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class DriveCommand:
    wheel: float  # 0.0..100.0 (50.0 = straight)
    speed: float  # 0.0..100.0 (0.0 = stop, no reverse)


@dataclass
class LaneDebugInfo:
    lane_detected: bool = False
    curvature: float = 0.0
    clearance: float = 0.0
    error: float = 0.0
    left_margin: float = 0.5
    right_margin: float = 0.5
    p85: float = 0.0
    roi_top_px: int = 0
    row_points: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)  # name -> (cx, y, x0, x1)
    road_mask_roi: np.ndarray | None = None
    barrier_mask_roi: np.ndarray | None = None


def _find_runs_1d(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    m = mask_1d.astype(np.int8)
    diffs = np.diff(np.concatenate(([0], m, [0])))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


class VisionLaneController:
    def __init__(
        self,
        roi_top: float = 0.48,
        roi_bottom: float = 1.00,
        proc_width: int = 320,
        white_ratio: float = 0.72,
        dark_ratio: float = 0.48,
        max_saturation: int = 75,
        min_track_p85: float = 85.0,
        kp: float = 78.0,
        kd: float = 18.0,
        far_weight: float = 0.40,
        mid_weight: float = 0.42,
        near_weight: float = 0.18,
        wall_margin_ratio: float = 0.18,
        wall_push_gain: float = 28.0,
        smoothing: float = 0.45,
        max_wheel_step: float = 18.0,
        base_speed: float = 78.0,
        min_speed: float = 28.0,
        max_speed: float = 95.0,
        turn_slowdown: float = 0.62,
        clearance_slowdown_thresh: float = 0.42,
        lost_decay_per_frame: float = 0.08,
        max_lost_frames: int = 30,
        stop_on_lost: bool = True,
        wheel_min: float = 5.0,
        wheel_max: float = 95.0,
    ) -> None:
        self.roi_top = roi_top
        self.roi_bottom = roi_bottom
        self.proc_width = proc_width
        self.white_ratio = white_ratio
        self.dark_ratio = dark_ratio
        self.max_saturation = max_saturation
        self.min_track_p85 = min_track_p85
        self.kp = kp
        self.kd = kd
        self.far_weight = far_weight
        self.mid_weight = mid_weight
        self.near_weight = near_weight
        self.wall_margin_ratio = wall_margin_ratio
        self.wall_push_gain = wall_push_gain
        self.smoothing = smoothing
        self.max_wheel_step = max_wheel_step
        self.base_speed = base_speed
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.turn_slowdown = turn_slowdown
        self.clearance_slowdown_thresh = clearance_slowdown_thresh
        self.lost_decay_per_frame = lost_decay_per_frame
        self.max_lost_frames = max_lost_frames
        self.stop_on_lost = stop_on_lost
        self.wheel_min = wheel_min
        self.wheel_max = wheel_max

        self._prev_error = 0.0
        self._smooth_wheel = 50.0
        self._smooth_speed = 0.0
        self._smooth_center_x: float | None = None
        self._last_seed_x: float | None = None
        self._lost_frames = 0
        self.last_debug: LaneDebugInfo = LaneDebugInfo()

    @classmethod
    def from_vision_config(cls, cfg: Any) -> "VisionLaneController":
        valid = set(cls.__init__.__code__.co_varnames) - {"self"}
        kwargs = {k: getattr(cfg, k) for k in valid if hasattr(cfg, k)}
        return cls(**kwargs)

    def reset(self) -> None:
        self._prev_error = 0.0
        self._smooth_wheel = 50.0
        self._smooth_speed = 0.0
        self._smooth_center_x = None
        self._last_seed_x = None
        self._lost_frames = 0
        self.last_debug = LaneDebugInfo()

    def _segment_corridor(
        self, roi_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
        rh, rw, _ = roi_bgr.shape
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        sat = hsv[:, :, 1]

        bottom_gray = blur[int(rh * 0.35):, :]
        p85 = float(np.percentile(bottom_gray, 85))
        if p85 < self.min_track_p85:
            empty = np.zeros((rh, rw), dtype=bool)
            return empty, empty, p85, False

        white_thr = float(np.clip(p85 * self.white_ratio, 95.0, 210.0))
        dark_thr = float(np.clip(p85 * self.dark_ratio, 40.0, 125.0))

        barriers = (blur <= dark_thr).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        barriers = cv2.morphologyEx(barriers, cv2.MORPH_CLOSE, k_close)
        drivable = (blur >= white_thr) & (sat <= self.max_saturation) & (barriers == 0)

        road = np.zeros((rh, rw), dtype=np.uint8)
        min_seed_width = max(12, int(rw * 0.05))
        anchor_x = self._last_seed_x if self._last_seed_x is not None else (rw / 2.0)

        start_y = -1
        for y in range(rh - 1, max(0, rh - 14) - 1, -1):
            runs = _find_runs_1d(drivable[y, :])
            good = [r for r in runs if (r[1] - r[0]) >= min_seed_width]
            if not good:
                continue

            # Prefer the run containing anchor_x; otherwise closest to image center weighted slightly by anchor
            def _seed_cost(r: tuple[int, int]) -> float:
                s, e = r
                width_bonus = -0.08 * (e - s)
                if s <= anchor_x < e:
                    return width_bonus
                d_anchor = min(abs(s - anchor_x), abs(e - anchor_x))
                d_center = min(abs(s - rw / 2.0), abs(e - rw / 2.0))
                return 0.6 * d_center + 0.4 * d_anchor + width_bonus

            best_s, best_e = min(good, key=_seed_cost)
            road[y, best_s:best_e] = 1
            # Slightly smooth seed x toward current seed run center
            cur_seed = 0.5 * (best_s + best_e)
            if self._last_seed_x is None:
                self._last_seed_x = cur_seed
            else:
                self._last_seed_x = 0.7 * self._last_seed_x + 0.3 * cur_seed
            start_y = y
            break

        if start_y < 0:
            return np.zeros((rh, rw), dtype=bool), barriers > 0, p85, False

        # Bottom-up causal propagation: row y can only fill white runs that overlap row y+1 (or y+2).
        # Never flows downward from the far horizon into adjacent track loops!
        min_overlap = max(2, int(rw * 0.008))
        for y in range(start_y - 1, -1, -1):
            prev = road[y + 1, :] > 0
            if not np.any(prev):
                break
            cur = drivable[y, :]
            if not np.any(cur):
                continue
            prev_support = prev if (y + 2 >= rh) else (prev | (road[y + 2, :] > 0))
            for s, e in _find_runs_1d(cur):
                if int(np.sum(prev_support[s:e])) >= min_overlap:
                    road[y, s:e] = 1

        road_mask = road > 0
        min_area = int(rh * rw * 0.025)
        if int(np.sum(road_mask)) < min_area:
            return road_mask, barriers > 0, p85, False

        return road_mask, barriers > 0, p85, True

    def _sample_row_segment(
        self, road_mask: np.ndarray, row_frac: float, band_half: int = 2
    ) -> tuple[float, int, int, int] | None:
        rh, rw = road_mask.shape
        ry = int(np.clip(rh * row_frac, 0, rh - 1))
        y0 = max(0, ry - band_half)
        y1 = min(rh, ry + band_half + 1)
        band = road_mask[y0:y1, :]
        hits = np.where(np.mean(band, axis=0) > 0.35)[0]
        min_hits = max(6, int(rw * 0.03))
        if len(hits) < min_hits:
            return None
        # Compute centroid and outer boundaries of our connected corridor on this row
        x_left = int(hits[0])
        x_right = int(hits[-1])
        cx = float(np.mean(hits))
        return cx, ry, x_left, x_right

    def step(self, frame: np.ndarray) -> tuple[DriveCommand, int]:
        h, w, _ = frame.shape
        y0 = int(np.clip(h * self.roi_top, 0, h - 2))
        y1 = int(np.clip(h * self.roi_bottom, y0 + 1, h))
        roi_full = frame[y0:y1, :]

        # Downscale ROI for fast, real-time processing (>200 FPS on CPU)
        scale = self.proc_width / float(w)
        proc_w = max(120, int(round(w * scale)))
        proc_h = max(60, int(round(roi_full.shape[0] * scale)))
        roi_small = cv2.resize(roi_full, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

        road_mask, barrier_mask, p85, lane_detected = self._segment_corridor(roi_small)

        row_points_full: dict[str, tuple[int, int, int, int]] = {}
        curvature = 0.0
        clearance = 0.0
        error = 0.0
        left_margin = 0.5
        right_margin = 0.5

        if lane_detected:
            # Forward clearance in the central corridor directly ahead of the car
            c_x0 = int(proc_w * 0.42)
            c_x1 = int(proc_w * 0.58)
            col_clear = np.mean(road_mask[:, c_x0:c_x1], axis=1)
            open_rows = np.where(col_clear > 0.35)[0]
            if len(open_rows) > 0:
                farthest_open_y = int(open_rows[0])
                clearance = float(np.clip(1.0 - (farthest_open_y / max(1.0, proc_h)), 0.0, 1.0))

            near_s = self._sample_row_segment(road_mask, 0.72)
            mid_s = self._sample_row_segment(road_mask, 0.44)
            far_s = self._sample_row_segment(road_mask, 0.24)

            for name, sample in (("near", near_s), ("mid", mid_s), ("far", far_s)):
                if sample is not None:
                    scx, sry, sx0, sx1 = sample
                    row_points_full[name] = (
                        int(round(scx / scale)),
                        y0 + int(round(sry / scale)),
                        int(round(sx0 / scale)),
                        int(round(sx1 / scale)),
                    )

            # Weighted lookahead target (prioritizes mid/far for early turn-in)
            weighted_sum = 0.0
            total_wt = 0.0
            for sample, wt in (
                (near_s, self.near_weight),
                (mid_s, self.mid_weight),
                (far_s, self.far_weight),
            ):
                if sample is not None:
                    weighted_sum += sample[0] * wt
                    total_wt += wt

            if total_wt <= 0.0:
                # Fallback: centroid of upper half of detected road mask (useful in ultra-sharp hairpins)
                ys, xs = np.where(road_mask[: int(proc_h * 0.75), :])
                if len(xs) > 0:
                    raw_center_small = float(np.mean(xs))
                else:
                    lane_detected = False
            else:
                raw_center_small = weighted_sum / total_wt

            if lane_detected:
                # If forward wall is very close, shift target strongly toward whichever side has more open road
                if clearance < self.clearance_slowdown_thresh:
                    upper = road_mask[: int(proc_h * 0.75), :]
                    left_area = float(np.sum(upper[:, : proc_w // 2]))
                    right_area = float(np.sum(upper[:, proc_w // 2 :]))
                    denom = left_area + right_area + 1e-6
                    side_bias = (right_area - left_area) / denom  # -1..+1
                    # Blend stronger toward open side when clearance shrinks
                    urgency = float(
                        np.clip(
                            (self.clearance_slowdown_thresh - clearance) / max(0.05, self.clearance_slowdown_thresh),
                            0.0,
                            1.0,
                        )
                    )
                    raw_center_small = (1.0 - 0.55 * urgency) * raw_center_small + (0.55 * urgency) * (
                        proc_w * 0.5 + side_bias * proc_w * 0.48
                    )

                if near_s is not None:
                    _, _, nx0, nx1 = near_s
                    left_margin = max(0.0, (proc_w * 0.5 - nx0) / (proc_w * 0.5))
                    right_margin = max(0.0, (nx1 - proc_w * 0.5) / (proc_w * 0.5))

                if far_s is not None and near_s is not None:
                    curvature = (far_s[0] - near_s[0]) / (proc_w * 0.5)
                elif mid_s is not None and near_s is not None:
                    curvature = (mid_s[0] - near_s[0]) / (proc_w * 0.5)

        if lane_detected:
            self._lost_frames = 0
            raw_center_x = raw_center_small / scale
            if self._smooth_center_x is None:
                self._smooth_center_x = raw_center_x
            else:
                self._smooth_center_x = 0.45 * self._smooth_center_x + 0.55 * raw_center_x
            center_x = int(np.clip(round(self._smooth_center_x), 0, w - 1))

            error = (center_x - (w / 2.0)) / (w / 2.0)  # -1.0..+1.0
            d_error = error - self._prev_error
            self._prev_error = error

            # Wall-proximity safety push away from solid outer line
            wall_push = 0.0
            if left_margin < self.wall_margin_ratio:
                wall_push += ((self.wall_margin_ratio - left_margin) / self.wall_margin_ratio) * self.wall_push_gain
            if right_margin < self.wall_margin_ratio:
                wall_push -= ((self.wall_margin_ratio - right_margin) / self.wall_margin_ratio) * self.wall_push_gain

            target_wheel = float(
                np.clip(
                    50.0 + error * self.kp + d_error * self.kd + wall_push,
                    self.wheel_min,
                    self.wheel_max,
                )
            )

            turn_penalty = min(1.0, abs(target_wheel - 50.0) / 45.0)
            curv_penalty = min(1.0, abs(curvature) / 0.65)
            clear_penalty = 0.0
            if clearance < self.clearance_slowdown_thresh:
                clear_penalty = (self.clearance_slowdown_thresh - clearance) / max(0.05, self.clearance_slowdown_thresh)
            slow_factor = max(turn_penalty, 0.85 * curv_penalty, clear_penalty)
            target_speed = float(
                np.clip(
                    self.base_speed * (1.0 - self.turn_slowdown * slow_factor),
                    self.min_speed,
                    self.max_speed,
                )
            )
        else:
            # Lost lane: hold reduced steering briefly (for sharp corner recovery), then decay and stop safely
            self._lost_frames += 1
            decay = max(0.0, 1.0 - self.lost_decay_per_frame * self._lost_frames)
            self._prev_error *= decay
            center_x = (
                int(np.clip(round(self._smooth_center_x), 0, w - 1))
                if self._smooth_center_x is not None
                else (w // 2)
            )
            target_wheel = float(
                np.clip(50.0 + (self._smooth_wheel - 50.0) * max(decay, 0.25), self.wheel_min, self.wheel_max)
            )
            if self.stop_on_lost and self._lost_frames >= self.max_lost_frames:
                target_speed = 0.0
            else:
                target_speed = float(np.clip(self.min_speed * max(decay, 0.35), 0.0, self.max_speed))

        blended_wheel = self.smoothing * self._smooth_wheel + (1.0 - self.smoothing) * target_wheel
        delta_wheel = float(
            np.clip(blended_wheel - self._smooth_wheel, -self.max_wheel_step, self.max_wheel_step)
        )
        self._smooth_wheel = float(np.clip(self._smooth_wheel + delta_wheel, self.wheel_min, self.wheel_max))

        if target_speed == 0.0 and self._lost_frames >= self.max_lost_frames:
            self._smooth_speed = 0.0
        else:
            self._smooth_speed = float(
                np.clip(0.65 * self._smooth_speed + 0.35 * target_speed, 0.0, self.max_speed)
            )

        self.last_debug = LaneDebugInfo(
            lane_detected=lane_detected,
            curvature=curvature,
            clearance=clearance,
            error=error,
            left_margin=left_margin,
            right_margin=right_margin,
            p85=p85,
            roi_top_px=y0,
            row_points=row_points_full,
            road_mask_roi=road_mask,
            barrier_mask_roi=barrier_mask,
        )
        return DriveCommand(wheel=self._smooth_wheel, speed=self._smooth_speed), center_x
