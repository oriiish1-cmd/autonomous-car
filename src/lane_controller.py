# בקר נתיב היברידי: מעקב אחר הקו המקווקו (ראשי) + מסדרון קווים רציפים (בטיחות וגיבוי)
#
# 1. סגמנטציה סיבתית מלמטה למעלה (Bottom-Up) מוצאת את משטח המסלול הלבן שבין
#    הקווים הרציפים השחורים בלבד (לא דולפת ללולאות סמוכות או לרצפה האפורה).
# 2. הבחנה בין קו רציף ארוך (אסור לחצות — דחייה חזקה ומניעת זליגת seed)
#    לבין קו מקווקו (מותר לחצות ומאותת על מרכז הנתיב).
# 3. היגוי ממקסם מרווח משני הצדדים (היצמדות למרכז המסדרון הפעיל + מעקב מקווקו),
#    עם הגנת קפיצות dt, ריסון רעידות, סינון חסימות קרובות ועצירה אוטומטית.

from __future__ import annotations

import math
import time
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
    mode: str = "LOST"  # "DASH" | "CORR" | "LOST" | "BLOCKED"
    blocked: bool = False
    stop_reason: str = ""  # "" | "LOST" | "BLOCKED"
    curvature: float = 0.0
    clearance: float = 0.0
    error: float = 0.0
    left_margin: float = 0.5
    right_margin: float = 0.5
    solid_count: int = 0
    dash_count: int = 0
    p85: float = 0.0
    roi_top_px: int = 0
    row_points: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    dash_points: list[tuple[int, int]] = field(default_factory=list)  # full-frame (x, y) near->far
    road_mask_roi: np.ndarray | None = None
    barrier_mask_roi: np.ndarray | None = None
    solid_mask_roi: np.ndarray | None = None
    dash_mask_roi: np.ndarray | None = None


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
        white_ratio: float = 0.78,
        dark_ratio: float = 0.62,
        adaptive_line_c: int = 18,
        max_saturation: int = 65,
        min_track_p85: float = 115.0,
        use_dash_tracking: bool = True,
        dash_near_weight: float = 0.35,
        dash_mid_weight: float = 0.40,
        dash_far_weight: float = 0.25,
        kp: float = 48.0,
        kd: float = 12.0,
        far_weight: float = 0.14,
        mid_weight: float = 0.48,
        near_weight: float = 0.38,
        wall_margin_ratio: float = 0.28,
        wall_push_gain: float = 42.0,
        smoothing: float = 0.56,
        max_wheel_step: float = 11.0,
        base_speed: float = 55.0,
        min_speed: float = 25.0,
        max_speed: float = 65.0,
        turn_slowdown: float = 0.60,
        clearance_slowdown_thresh: float = 0.42,
        block_clearance_thresh: float = 0.14,
        max_blocked_frames: int = 4,
        max_dt_jump_s: float = 0.12,
        lost_decay_per_frame: float = 0.15,
        max_lost_frames: int = 4,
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
        self.block_clearance_thresh = block_clearance_thresh
        self.max_blocked_frames = max_blocked_frames
        self.max_dt_jump_s = max_dt_jump_s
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
        self._blocked_frames = 0
        self._was_stopped = False
        self._last_min_margin = 0.5
        self._last_step_time: float | None = None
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
        self._blocked_frames = 0
        self._was_stopped = False
        self._last_min_margin = 0.5
        self._last_step_time = None
        self.last_debug = LaneDebugInfo()

    def _classify_barriers(
        self, barriers: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Split barrier pixels into long solid boundary lines (forbidden) and short dashes (crossable)."""
        rh, rw = barriers.shape
        n, labels, st, _ = cv2.connectedComponentsWithStats(barriers, connectivity=8)
        solid = np.zeros((rh, rw), dtype=np.uint8)
        dash = np.zeros((rh, rw), dtype=np.uint8)

        min_area = max(4, int(rh * rw * 0.00018))
        solid_count = 0
        dash_count = 0

        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            bw = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            top = int(st[i, cv2.CC_STAT_TOP])
            diag = math.hypot(bw, bh)

            is_solid = (
                bh >= rh * 0.50
                or diag >= min(rh, rw) * 0.52
                or (bw >= rw * 0.32 and area >= rh * rw * 0.005)
                or area >= rh * rw * 0.025
            )
            if is_solid:
                solid[labels == i] = 1
                solid_count += 1
            elif bw <= rw * 0.24 and bh < rh * 0.50 and top > 2:
                dash[labels == i] = 1
                dash_count += 1
            else:
                # Top-edge or ambiguous wide fragment: treat conservatively as barrier
                solid[labels == i] = 1

        # Close tiny pinholes along solid lines so flood-fill cannot leak across them
        k_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k_solid)
        return solid > 0, dash > 0, solid_count, dash_count

    def _segment_corridor(
        self, roi_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, float, bool]:
        rh, rw, _ = roi_bgr.shape
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        sat = hsv[:, :, 1]

        bottom_gray = blur[int(rh * 0.30):, :]
        p85 = float(np.percentile(bottom_gray, 85))
        p90 = float(np.percentile(bottom_gray, 90))
        p15 = float(np.percentile(bottom_gray, 15))
        # Use p90 for mid-turn shadow resilience while still rejecting dark scenes & flat grey floor
        if p90 < self.min_track_p85 or (p90 - p15) < 22.0:
            empty = np.zeros((rh, rw), dtype=bool)
            return empty, empty, empty, empty, 0, 0, p85, False

        white_thr = float(np.clip(p85 * self.white_ratio, 108.0, 210.0))
        dark_thr = float(np.clip(p85 * self.dark_ratio, 50.0, 145.0))

        # Combine global dark threshold + local adaptive dark-line detector
        adap = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, self.adaptive_line_c
        )
        barriers = ((blur <= dark_thr) | (adap > 0)).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        barriers = cv2.morphologyEx(barriers, cv2.MORPH_CLOSE, k_close)

        solid_mask, dash_mask, solid_count, dash_count = self._classify_barriers(barriers)

        # Solid lines are forbidden barriers; dashed lines are allowed to be crossed
        drivable = (blur >= white_thr) & (sat <= self.max_saturation) & (~solid_mask)

        road = np.zeros((rh, rw), dtype=np.uint8)
        min_seed_width = max(14, int(rw * 0.06))
        anchor_x = self._last_seed_x if self._last_seed_x is not None else (rw / 2.0)

        start_y = -1
        for y in range(rh - 1, max(0, rh - 14) - 1, -1):
            runs = _find_runs_1d(drivable[y, :])
            good = [r for r in runs if (r[1] - r[0]) >= min_seed_width]
            if not good:
                continue

            def _seed_cost(r: tuple[int, int]) -> float:
                s, e = r
                cx = 0.5 * (s + e)
                width_bonus = -0.06 * (e - s)
                # Penalize jumping across a solid line from the previous seed
                solid_cross_penalty = 0.0
                if self._last_seed_x is not None:
                    x_lo = int(clamp_idx(min(anchor_x, cx), 0, rw - 1))
                    x_hi = int(clamp_idx(max(anchor_x, cx), 0, rw - 1))
                    if x_hi > x_lo and np.any(solid_mask[y, x_lo:x_hi]):
                        solid_cross_penalty = rw * 0.85
                if s <= anchor_x < e and solid_cross_penalty == 0.0:
                    return width_bonus
                d_anchor = min(abs(s - anchor_x), abs(e - anchor_x))
                d_center = min(abs(s - rw / 2.0), abs(e - rw / 2.0))
                return 0.55 * d_center + 0.45 * d_anchor + width_bonus + solid_cross_penalty

            best_s, best_e = min(good, key=_seed_cost)
            road[y, best_s:best_e] = 1
            # Also seed adjacent drivable runs on the same bottom row if NOT separated by solid_mask
            # (prevents a bottom perspective dash from splitting the corridor in half)
            for s, e in good:
                if (s, e) == (best_s, best_e):
                    continue
                x_lo = min(best_e, e)
                x_hi = max(best_s, s)
                if x_hi > x_lo and not np.any(solid_mask[y, x_lo:x_hi]):
                    road[y, s:e] = 1
            cur_seed = 0.5 * (best_s + best_e)
            if self._last_seed_x is None:
                self._last_seed_x = cur_seed
            else:
                self._last_seed_x = 0.7 * self._last_seed_x + 0.3 * cur_seed
            start_y = y
            break

        if start_y < 0:
            empty = np.zeros((rh, rw), dtype=bool)
            return empty, barriers > 0, solid_mask, dash_mask, solid_count, dash_count, p85, False

        min_overlap = max(3, int(rw * 0.01))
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
        min_area = int(rh * rw * 0.03)
        has_lines = int(np.sum(solid_mask | dash_mask)) >= max(20, int(rh * rw * 0.001))
        if int(np.sum(road_mask)) < min_area or not has_lines:
            return road_mask, barriers > 0, solid_mask, dash_mask, solid_count, dash_count, p85, False

        return road_mask, barriers > 0, solid_mask, dash_mask, solid_count, dash_count, p85, True

    def _detect_dash_chain(
        self, road_mask: np.ndarray, dash_mask: np.ndarray, solid_mask: np.ndarray
    ) -> list[tuple[float, float]]:
        """Detect black dashed-line segments strictly inside road_mask, rejecting jumps or solid-line crossings."""
        rh, rw = road_mask.shape
        k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11))
        road_closed = cv2.morphologyEx(road_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_fill)
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        interior = cv2.erode(road_closed, k_er) > 0
        dash_cand = (dash_mask & interior).astype(np.uint8)

        n, _lbl, st, centroids = cv2.connectedComponentsWithStats(dash_cand, connectivity=8)
        candidates: list[tuple[float, float, int]] = []
        min_area = max(5, int(rh * rw * 0.00022))
        max_area = int(rh * rw * 0.03)

        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            bw = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            top = int(st[i, cv2.CC_STAT_TOP])
            if area < min_area or area > max_area:
                continue
            if bw > rw * 0.24 or bh >= rh * 0.50 or top <= 2:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            candidates.append((cx, cy, area))

        if not candidates:
            return []

        candidates.sort(key=lambda d: -d[1])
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

        for cx, cy, _area in candidates:
            if cy >= prev_y - 3.0:
                continue
            dy = prev_y - cy
            dx = abs(cx - prev_x)
            max_dx = min(rw * 0.22, max(rw * 0.10, dy * 1.45))
            if dx > max_dx or dy > rh * 0.42:
                continue
            # Reject if the segment from (prev_x, prev_y) to (cx, cy) crosses any solid_mask pixel
            steps = max(4, int(math.hypot(dx, dy) / 2.0))
            xs = np.clip(np.round(np.linspace(prev_x, cx, steps)).astype(int), 0, rw - 1)
            ys = np.clip(np.round(np.linspace(prev_y, cy, steps)).astype(int), 0, rh - 1)
            if np.any(solid_mask[ys, xs]):
                continue
            chain.append((cx, cy))
            prev_x, prev_y = cx, cy
            if len(chain) >= 6:
                break

        return chain

    def _compute_forward_clearance(
        self, road_mask: np.ndarray, near_s: tuple[float, int, int, int] | None
    ) -> float:
        """Compute continuous bottom-up forward clearance, filtering close obstacles (shoes/legs)."""
        rh, rw = road_mask.shape
        c_x0 = int(rw * 0.38)
        c_x1 = int(rw * 0.62)
        col_clear = np.mean(road_mask[:, c_x0:c_x1], axis=1)

        # Near-field obstacle check: if lower central band is heavily occluded, never report clearance=1.0
        near_y0 = int(rh * 0.58)
        near_x0 = int(rw * 0.30)
        near_x1 = int(rw * 0.70)
        near_open_ratio = float(np.mean(road_mask[near_y0:, near_x0:near_x1]))
        if near_open_ratio < 0.28 or near_s is None or (near_s[3] - near_s[2]) < rw * 0.14:
            return float(np.clip(near_open_ratio * 0.35, 0.0, 0.12))

        # Walk continuously from bottom (car) upward; stop when blocked for >= 3 consecutive rows
        farthest_open_y = rh - 1
        blocked_streak = 0
        started = False
        for y in range(rh - 1, -1, -1):
            if col_clear[y] > 0.35:
                started = True
                blocked_streak = 0
                farthest_open_y = y
            elif started:
                blocked_streak += 1
                if blocked_streak >= 3:
                    break
            elif y < int(rh * 0.75):
                # Bottom 25% has no open road at all -> blocked right in front of car
                return 0.0

        if not started:
            return 0.0
        return float(np.clip(1.0 - (farthest_open_y / max(1.0, rh - 1)), 0.0, 1.0))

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

    def step(self, frame: np.ndarray, dt: float | None = None) -> tuple[DriveCommand, int]:
        now = time.monotonic()
        if dt is None:
            dt = (now - self._last_step_time) if self._last_step_time is not None else 0.033
        self._last_step_time = now
        dt_jump = dt > self.max_dt_jump_s

        h, w, _ = frame.shape
        y0 = int(np.clip(h * self.roi_top, 0, h - 2))
        y1 = int(np.clip(h * self.roi_bottom, y0 + 1, h))
        roi_full = frame[y0:y1, :]

        scale = self.proc_width / float(w)
        proc_w = max(120, int(round(w * scale)))
        proc_h = max(60, int(round(roi_full.shape[0] * scale)))
        roi_small = cv2.resize(roi_full, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

        (
            road_mask,
            barrier_mask,
            solid_mask,
            dash_mask,
            solid_count,
            dash_count,
            p85,
            lane_detected,
        ) = self._segment_corridor(roi_small)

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
            near_s = self._sample_row_segment(road_mask, 0.72)
            mid_s = self._sample_row_segment(road_mask, 0.44)
            far_s = self._sample_row_segment(road_mask, 0.24)

            clearance = self._compute_forward_clearance(road_mask, near_s)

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
            if mid_s is not None:
                _, _, mx0, mx1 = mid_s
                mid_l = max(0.0, (proc_w * 0.5 - mx0) / (proc_w * 0.5))
                mid_r = max(0.0, (mx1 - proc_w * 0.5) / (proc_w * 0.5))
                left_margin = min(left_margin, 0.7 * left_margin + 0.3 * mid_l)
                right_margin = min(right_margin, 0.7 * right_margin + 0.3 * mid_r)

            # Active corridor center maximizing margin from both solid boundaries
            weighted_sum = 0.0
            total_wt = 0.0
            for sample, wt in (
                (near_s, self.near_weight),
                (mid_s, self.mid_weight),
                (far_s, self.far_weight),
            ):
                if sample is not None:
                    # Midpoint of [x0, x1] maximizes symmetric clearance to solid walls
                    seg_mid = 0.5 * (sample[2] + sample[3])
                    weighted_sum += seg_mid * wt
                    total_wt += wt

            if total_wt > 0.0:
                corr_center: float | None = weighted_sum / total_wt
            else:
                _, xs = np.where(road_mask[: int(proc_h * 0.75), :])
                corr_center = float(np.mean(xs)) if len(xs) > 0 else None

            dash_chain = self._detect_dash_chain(road_mask, dash_mask, solid_mask) if self.use_dash_tracking else []
            if dash_chain:
                self._dash_miss_frames = 0
                for dcx, dcy in dash_chain:
                    dash_points_full.append((int(round(dcx / scale)), y0 + int(round(dcy / scale))))

                n_d = len(dash_chain)
                if n_d == 1:
                    dash_target = dash_chain[0][0]
                    curvature = 0.0
                elif n_d == 2:
                    dash_target = (
                        self.dash_near_weight * dash_chain[0][0]
                        + (1.0 - self.dash_near_weight) * dash_chain[1][0]
                    )
                    curvature = (dash_chain[1][0] - dash_chain[0][0]) / (proc_w * 0.5)
                else:
                    near_d = dash_chain[0][0]
                    mid_d = dash_chain[min(1, n_d - 1)][0]
                    far_d = dash_chain[min(3, n_d - 1)][0]
                    w_sum = self.dash_near_weight + self.dash_mid_weight + self.dash_far_weight
                    dash_target = (
                        self.dash_near_weight * near_d
                        + self.dash_mid_weight * mid_d
                        + self.dash_far_weight * far_d
                    ) / max(1e-6, w_sum)
                    curvature = (far_d - near_d) / (proc_w * 0.5)

                self._last_dash_target = dash_target
                # Blend dash centerline with active corridor center to maximize margin on both sides
                if corr_center is not None:
                    min_m = min(left_margin, right_margin)
                    if min_m >= self.wall_margin_ratio:
                        corr_blend = 0.35
                    else:
                        urgency_m = (self.wall_margin_ratio - min_m) / max(0.05, self.wall_margin_ratio)
                        corr_blend = 0.35 + 0.35 * urgency_m
                    raw_center_small = (1.0 - corr_blend) * dash_target + corr_blend * corr_center
                else:
                    raw_center_small = dash_target
                mode = "DASH"
            else:
                self._dash_miss_frames += 1
                if corr_center is None:
                    lane_detected = False
                else:
                    if self._last_dash_target is not None and self._dash_miss_frames <= 3:
                        raw_center_small = 0.45 * self._last_dash_target + 0.55 * corr_center
                    else:
                        raw_center_small = corr_center

                    if far_s is not None and near_s is not None:
                        curvature = (far_s[0] - near_s[0]) / (proc_w * 0.5)
                    elif mid_s is not None and near_s is not None:
                        curvature = (mid_s[0] - near_s[0]) / (proc_w * 0.5)
                    mode = "CORR"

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
                raw_center_small = (1.0 - 0.50 * urgency) * raw_center_small + (0.50 * urgency) * (
                    proc_w * 0.5 + side_bias * proc_w * 0.45
                )

        blocked = False
        stop_reason = ""

        if lane_detected and raw_center_small is not None:
            self._lost_frames = 0
            min_margin = min(left_margin, right_margin)
            self._last_min_margin = min_margin
            boundary_doubt = min_margin < 0.05 and clearance < self.block_clearance_thresh
            if clearance < self.block_clearance_thresh or boundary_doubt:
                self._blocked_frames += 1
            else:
                self._blocked_frames = 0

            raw_center_x = raw_center_small / scale
            if self._smooth_center_x is None or dt_jump:
                self._smooth_center_x = raw_center_x
            else:
                alpha = 0.42 if mode == "DASH" else 0.48
                self._smooth_center_x = alpha * self._smooth_center_x + (1.0 - alpha) * raw_center_x
            center_x = int(np.clip(round(self._smooth_center_x), 0, w - 1))

            raw_error = (center_x - (w / 2.0)) / (w / 2.0)  # -1.0..+1.0
            error = 0.0 if abs(raw_error) < 0.025 else raw_error

            if dt_jump:
                # Zero derivative kick after a dt spike (e.g. 0.267s frame drop)
                d_error = 0.0
            else:
                raw_d = error - self._prev_error
                d_error = 0.0 if abs(raw_d) < 0.015 else float(np.clip(raw_d, -0.22, 0.22))
            self._prev_error = error

            # Progressive strong solid-line guardrail repulsion (starts earlier & pushes harder inward)
            wall_push = 0.0
            if left_margin < self.wall_margin_ratio:
                r_l = (self.wall_margin_ratio - left_margin) / max(0.05, self.wall_margin_ratio)
                wall_push += (0.50 * r_l + 0.50 * r_l * r_l) * (self.wall_push_gain * 0.72)
            if right_margin < self.wall_margin_ratio:
                r_r = (self.wall_margin_ratio - right_margin) / max(0.05, self.wall_margin_ratio)
                wall_push -= (0.50 * r_r + 0.50 * r_r * r_r) * (self.wall_push_gain * 0.72)

            raw_wheel = 50.0 + error * self.kp + d_error * self.kd + wall_push
            # Soft-compress near steering limits to prevent hard 5%/95% or 15%/85% lockups
            dev = raw_wheel - 50.0
            max_dev = max(5.0, min(50.0 - self.wheel_min, self.wheel_max - 50.0))
            if abs(dev) > max_dev * 0.78:
                excess = abs(dev) - max_dev * 0.78
                dev = math.copysign(max_dev * 0.78 + excess * 0.35, dev)
            target_wheel = float(np.clip(50.0 + dev, self.wheel_min, self.wheel_max))

            if self._blocked_frames >= self.max_blocked_frames:
                blocked = True
                mode = "BLOCKED"
                stop_reason = "BOUNDARY" if boundary_doubt else "BLOCKED"
                target_speed = 0.0
                self._was_stopped = True
            else:
                self._was_stopped = False
                turn_penalty = min(1.0, abs(target_wheel - 50.0) / 45.0)
                curv_penalty = min(1.0, abs(curvature) / 0.60)
                clear_penalty = 0.0
                if clearance < self.clearance_slowdown_thresh:
                    clear_penalty = (self.clearance_slowdown_thresh - clearance) / max(0.05, self.clearance_slowdown_thresh)
                wall_penalty = 0.0
                if min_margin < self.wall_margin_ratio:
                    wall_penalty = (self.wall_margin_ratio - min_margin) / max(0.05, self.wall_margin_ratio)
                slow_factor = max(turn_penalty, 0.85 * curv_penalty, clear_penalty, 0.90 * wall_penalty)
                target_speed = float(
                    np.clip(
                        self.base_speed * (1.0 - self.turn_slowdown * slow_factor),
                        self.min_speed,
                        self.max_speed,
                    )
                )
                # Early proactive slowdown when min_margin < 0.20 (before hitting 0)
                if min_margin < 0.20:
                    margin_scale = float(np.clip((min_margin - 0.04) / 0.16, 0.0, 1.0))
                    target_speed = min(target_speed, self.min_speed * (0.35 + 0.65 * margin_scale))
        else:
            mode = "LOST"
            self._lost_frames += 1
            self._blocked_frames = 0
            decay = max(0.0, 1.0 - self.lost_decay_per_frame * self._lost_frames)
            self._prev_error *= decay
            center_x = (
                int(np.clip(round(self._smooth_center_x), 0, w - 1))
                if self._smooth_center_x is not None
                else (w // 2)
            )
            # Gentle steering reset toward center on LOST
            steer_decay = max(0.0, 1.0 - 0.22 * self._lost_frames)
            target_wheel = float(
                np.clip(50.0 + (self._smooth_wheel - 50.0) * steer_decay, self.wheel_min, self.wheel_max)
            )
            # Prefer fast stop on LOST (and immediate stop if already stopped/near boundary)
            target_speed = 0.0
            if self.stop_on_lost and (
                self._lost_frames >= self.max_lost_frames
                or self._was_stopped
                or self._last_min_margin < 0.08
            ):
                stop_reason = "LOST"
                self._was_stopped = True

        blended_wheel = self.smoothing * self._smooth_wheel + (1.0 - self.smoothing) * target_wheel
        delta_wheel = float(
            np.clip(blended_wheel - self._smooth_wheel, -self.max_wheel_step, self.max_wheel_step)
        )
        self._smooth_wheel = float(np.clip(self._smooth_wheel + delta_wheel, self.wheel_min, self.wheel_max))

        if target_speed == 0.0 and stop_reason in ("LOST", "BLOCKED", "BOUNDARY"):
            self._smooth_speed = 0.0
        elif target_speed == 0.0:
            self._smooth_speed = float(np.clip(0.35 * self._smooth_speed, 0.0, self.max_speed))
        else:
            self._smooth_speed = float(
                np.clip(0.60 * self._smooth_speed + 0.40 * target_speed, 0.0, self.max_speed)
            )

        self.last_debug = LaneDebugInfo(
            lane_detected=lane_detected,
            mode=mode,
            blocked=blocked,
            stop_reason=stop_reason,
            curvature=curvature,
            clearance=clearance,
            error=error,
            left_margin=left_margin,
            right_margin=right_margin,
            solid_count=solid_count,
            dash_count=dash_count,
            p85=p85,
            roi_top_px=y0,
            row_points=row_points_full,
            dash_points=dash_points_full,
            road_mask_roi=road_mask,
            barrier_mask_roi=barrier_mask,
            solid_mask_roi=solid_mask,
            dash_mask_roi=dash_mask,
        )
        return DriveCommand(wheel=self._smooth_wheel, speed=self._smooth_speed), center_x


def clamp_idx(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))
