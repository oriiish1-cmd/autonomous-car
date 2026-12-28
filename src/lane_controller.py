# בקר נתיב היברידי: מעקב אחר הקו המקווקו (ראשי) + מסדרון קווים רציפים (בטיחות וגיבוי)
#
# 1. סגמנטציה סיבתית מלמטה למעלה (Bottom-Up) מוצאת את משטח המסלול הלבן שבין
#    הקווים הרציפים השחורים בלבד (לא דולפת ללולאות סמוכות!).
# 2. בתוך המסדרון הבטוח בלבד, מאתרים את מקטעי הקו המקווקו השחור ומחברים אותם
#    לשרשרת חלקה מלמטה (הקרוב) למעלה (המבט קדימה).
# 3. היגוי ראשי: עוקב אחרי שרשרת המקווקוים (קרוב + מבט קדימה) — מדויק ומהיר הרבה יותר!
#    בטיחות וגיבוי: אם הקו המקווקו נעלם (רווח/קצה), נופלים אוטומטית למרכז המסדרון.
#    דחייה מקירות רציפים פעילה תמיד כדי לא לצאת מהקווים הרציפים השחורים.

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
    mode: str = "LOST"  # "DASH" | "CORR" | "LOST"
    curvature: float = 0.0
    clearance: float = 0.0
    error: float = 0.0
    left_margin: float = 0.5
    right_margin: float = 0.5
    p85: float = 0.0
    roi_top_px: int = 0
    row_points: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    dash_points: list[tuple[int, int]] = field(default_factory=list)  # full-frame (x, y) near->far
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
        roi_top: float = 0.56,
        roi_bottom: float = 1.00,
        proc_width: int = 480,
        white_ratio: float = 0.72,
        dark_ratio: float = 0.62,
        adaptive_line_c: int = 18,
        max_saturation: int = 65,
        min_track_p85: float = 85.0,
        use_dash_tracking: bool = False,
        dash_near_weight: float = 0.35,
        dash_mid_weight: float = 0.40,
        dash_far_weight: float = 0.25,
        kp: float = 68.0,
        kd: float = 16.0,
        far_weight: float = 0.14,
        mid_weight: float = 0.48,
        near_weight: float = 0.38,
        wall_margin_ratio: float = 0.18,
        wall_push_gain: float = 28.0,
        smoothing: float = 0.42,
        max_wheel_step: float = 20.0,
        base_speed: float = 92.0,
        min_speed: float = 36.0,
        max_speed: float = 100.0,
        turn_slowdown: float = 0.58,
        clearance_slowdown_thresh: float = 0.40,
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
        self.adaptive_line_c = adaptive_line_c
        self.max_saturation = max_saturation
        self.min_track_p85 = min_track_p85
        self.use_dash_tracking = use_dash_tracking
        self.dash_near_weight = dash_near_weight
        self.dash_mid_weight = dash_mid_weight
        self.dash_far_weight = dash_far_weight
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
        self._last_dash_target: float | None = None
        self._dash_miss_frames = 0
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
        self._last_dash_target = None
        self._dash_miss_frames = 0
        self._lost_frames = 0
        self.last_debug = LaneDebugInfo()

    def _segment_corridor(
        self, roi_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
        rh, rw, _ = roi_bgr.shape
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        sat = hsv[:, :, 1]

        bottom_gray = blur[int(rh * 0.30):, :]
        p85 = float(np.percentile(bottom_gray, 85))
        if p85 < self.min_track_p85:
            empty = np.zeros((rh, rw), dtype=bool)
            return empty, empty, p85, False

        white_thr = float(np.clip(p85 * self.white_ratio, 95.0, 215.0))
        dark_thr = float(np.clip(p85 * self.dark_ratio, 50.0, 145.0))

        # Combine global dark threshold + local adaptive dark-line detector so thin marker lines
        # on bright white foamboard stay 100% solid even when slightly anti-aliased / grayed out.
        adap = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, self.adaptive_line_c
        )
        barriers = ((blur <= dark_thr) | (adap > 0)).astype(np.uint8)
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
            cur_seed = 0.5 * (best_s + best_e)
            if self._last_seed_x is None:
                self._last_seed_x = cur_seed
            else:
                self._last_seed_x = 0.7 * self._last_seed_x + 0.3 * cur_seed
            start_y = y
            break

        if start_y < 0:
            return np.zeros((rh, rw), dtype=bool), barriers > 0, p85, False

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

    def _detect_dash_chain(
        self, road_mask: np.ndarray, barrier_mask: np.ndarray
    ) -> list[tuple[float, float]]:
        """Detect black dashed-line blobs strictly inside road_mask and chain them near -> far."""
        rh, rw = road_mask.shape
        # Close small gaps caused by dashes so they fall inside the white corridor interior
        k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11))
        road_closed = cv2.morphologyEx(road_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_fill)
        # Erode slightly to exclude solid outer boundary lines touching the road edge
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        interior = cv2.erode(road_closed, k_er) > 0
        dash_cand = (barrier_mask & interior).astype(np.uint8)

        n, _lbl, st, centroids = cv2.connectedComponentsWithStats(dash_cand, connectivity=8)
        candidates: list[tuple[float, float, int]] = []
        min_area = max(5, int(rh * rw * 0.00022))
        max_area = int(rh * rw * 0.045)

        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            bw = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            top = int(st[i, cv2.CC_STAT_TOP])
            if area < min_area or area > max_area:
                continue
            if bw > rw * 0.24 or bh > rh * 0.42:
                continue
            # Reject fragments stuck to the very top horizon edge
            if top <= 2:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            candidates.append((cx, cy, area))

        if not candidates:
            return []

        # Sort bottom (nearest to car) -> top (farther ahead)
        candidates.sort(key=lambda d: -d[1])

        # Pick nearest seed dash preferring bottom-central area (avoids stray far-side solid-line specks)
        seed_pool = [d for d in candidates if d[1] >= rh * 0.35] or candidates
        ref_x = self._last_dash_target if self._last_dash_target is not None else (rw * 0.5)

        def _start_cost(d: tuple[float, float, int]) -> float:
            cx, cy, _area = d
            dist_bottom = (rh - cy) / float(rh)
            dist_x = abs(cx - (0.65 * (rw * 0.5) + 0.35 * ref_x)) / float(rw)
            return dist_bottom * 0.9 + dist_x * 1.1

        first = min(seed_pool, key=_start_cost)
        chain: list[tuple[float, float]] = [(first[0], first[1])]
        prev_x, prev_y = first[0], first[1]

        # Build smooth upward chain: allow generous lateral curve proportional to vertical step,
        # but reject wild jumps across the entire track to a stray opposite-side solid-line fragment.
        for cx, cy, _area in candidates:
            if cy >= prev_y - 3.0:
                continue
            dy = prev_y - cy
            dx = abs(cx - prev_x)
            max_dx = max(rw * 0.16, dy * 2.2)
            if dx <= max_dx and dy <= rh * 0.42:
                chain.append((cx, cy))
                prev_x, prev_y = cx, cy
                if len(chain) >= 6:
                    break

        return chain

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
        return float(np.mean(hits)), ry, int(hits[0]), int(hits[-1])

    def step(self, frame: np.ndarray) -> tuple[DriveCommand, int]:
        h, w, _ = frame.shape
        y0 = int(np.clip(h * self.roi_top, 0, h - 2))
        y1 = int(np.clip(h * self.roi_bottom, y0 + 1, h))
        roi_full = frame[y0:y1, :]

        scale = self.proc_width / float(w)
        proc_w = max(120, int(round(w * scale)))
        proc_h = max(60, int(round(roi_full.shape[0] * scale)))
        roi_small = cv2.resize(roi_full, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

        road_mask, barrier_mask, p85, lane_detected = self._segment_corridor(roi_small)

        row_points_full: dict[str, tuple[int, int, int, int]] = {}
        dash_points_full: list[tuple[int, int]] = []
        mode = "LOST"
        curvature = 0.0
        clearance = 0.0
        error = 0.0
        left_margin = 0.5
        right_margin = 0.5
        raw_center_small: float | None = None

        if lane_detected:
            # Forward clearance in the central corridor directly ahead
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

            if near_s is not None:
                _, _, nx0, nx1 = near_s
                left_margin = max(0.0, (proc_w * 0.5 - nx0) / (proc_w * 0.5))
                right_margin = max(0.0, (nx1 - proc_w * 0.5) / (proc_w * 0.5))

            # --- PRIMARY: dashed centerline chain inside the safe corridor ---
            dash_chain = self._detect_dash_chain(road_mask, barrier_mask) if self.use_dash_tracking else []
            if dash_chain:
                self._dash_miss_frames = 0
                for dcx, dcy in dash_chain:
                    dash_points_full.append((int(round(dcx / scale)), y0 + int(round(dcy / scale))))

                n_d = len(dash_chain)
                if n_d == 1:
                    raw_center_small = dash_chain[0][0]
                    curvature = 0.0
                elif n_d == 2:
                    raw_center_small = (
                        self.dash_near_weight * dash_chain[0][0]
                        + (1.0 - self.dash_near_weight) * dash_chain[1][0]
                    )
                    curvature = (dash_chain[1][0] - dash_chain[0][0]) / (proc_w * 0.5)
                else:
                    near_d = dash_chain[0][0]
                    mid_d = dash_chain[min(1, n_d - 1)][0]
                    far_d = dash_chain[min(3, n_d - 1)][0]
                    w_sum = self.dash_near_weight + self.dash_mid_weight + self.dash_far_weight
                    raw_center_small = (
                        self.dash_near_weight * near_d
                        + self.dash_mid_weight * mid_d
                        + self.dash_far_weight * far_d
                    ) / max(1e-6, w_sum)
                    curvature = (far_d - near_d) / (proc_w * 0.5)

                self._last_dash_target = raw_center_small
                mode = "DASH"
            else:
                self._dash_miss_frames += 1
                # --- FALLBACK: safe corridor lookahead (handles dash gaps & sharp outer edge recovery) ---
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

                if total_wt > 0.0:
                    corr_center = weighted_sum / total_wt
                else:
                    ys, xs = np.where(road_mask[: int(proc_h * 0.75), :])
                    corr_center = float(np.mean(xs)) if len(xs) > 0 else None

                if corr_center is None:
                    lane_detected = False
                else:
                    # Brief continuity across a 1-3 frame gap between dashes
                    if self._last_dash_target is not None and self._dash_miss_frames <= 3:
                        raw_center_small = 0.55 * self._last_dash_target + 0.45 * corr_center
                    else:
                        raw_center_small = corr_center

                    if far_s is not None and near_s is not None:
                        curvature = (far_s[0] - near_s[0]) / (proc_w * 0.5)
                    elif mid_s is not None and near_s is not None:
                        curvature = (mid_s[0] - near_s[0]) / (proc_w * 0.5)
                    mode = "CORR"

            # If forward solid wall is closing in fast, bias strongly toward the open side
            if lane_detected and raw_center_small is not None and clearance < self.clearance_slowdown_thresh:
                upper = road_mask[: int(proc_h * 0.75), :]
                left_area = float(np.sum(upper[:, : proc_w // 2]))
                right_area = float(np.sum(upper[:, proc_w // 2 :]))
                side_bias = (right_area - left_area) / (left_area + right_area + 1e-6)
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

        if lane_detected and raw_center_small is not None:
            self._lost_frames = 0
            raw_center_x = raw_center_small / scale
            if self._smooth_center_x is None:
                self._smooth_center_x = raw_center_x
            else:
                alpha = 0.35 if mode == "DASH" else 0.45
                self._smooth_center_x = alpha * self._smooth_center_x + (1.0 - alpha) * raw_center_x
            center_x = int(np.clip(round(self._smooth_center_x), 0, w - 1))

            error = (center_x - (w / 2.0)) / (w / 2.0)  # -1.0..+1.0
            d_error = error - self._prev_error
            self._prev_error = error

            # Solid-line guardrail push (always active so we don't cross solid outer boundaries)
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
            curv_penalty = min(1.0, abs(curvature) / 0.60)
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
            mode = "LOST"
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
                np.clip(0.60 * self._smooth_speed + 0.40 * target_speed, 0.0, self.max_speed)
            )

        self.last_debug = LaneDebugInfo(
            lane_detected=lane_detected,
            mode=mode,
            curvature=curvature,
            clearance=clearance,
            error=error,
            left_margin=left_margin,
            right_margin=right_margin,
            p85=p85,
            roi_top_px=y0,
            row_points=row_points_full,
            dash_points=dash_points_full,
            road_mask_roi=road_mask,
            barrier_mask_roi=barrier_mask,
        )
        return DriveCommand(wheel=self._smooth_wheel, speed=self._smooth_speed), center_x
