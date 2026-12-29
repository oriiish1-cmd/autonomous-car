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
    boundary_run_len: int = 0
    trap_hit_ratio: float = 0.0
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
        max_dt_jump_s: float = 0.15,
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
        self._last_valid_target_x: float | None = None
        self._last_valid_curvature: float = 0.0
        self._dash_miss_frames = 0
        self._lost_frames = 0
        self._blocked_frames = 0
        self._boundary_run_len = 0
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
        self._last_valid_target_x = None
        self._last_valid_curvature = 0.0
        self._dash_miss_frames = 0
        self._lost_frames = 0
        self._blocked_frames = 0
        self._boundary_run_len = 0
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
        k_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k_solid)
        return solid > 0, dash > 0, solid_count, dash_count

    def _segment_corridor(
        self, roi_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, float, float, bool]:
        rh, rw, _ = roi_bgr.shape
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        bottom_gray = blur[int(rh * 0.30):, :]
        p85 = float(np.percentile(bottom_gray, 85))
        p90 = float(np.percentile(bottom_gray, 90))
        p15 = float(np.percentile(bottom_gray, 15))
        # Use p90 for mid-turn shadow resilience while still rejecting dark scenes & flat grey floor
        if p90 < self.min_track_p85 or (p90 - p15) < 22.0:
            empty = np.zeros((rh, rw), dtype=bool)
            return empty, empty, empty, empty, 0, 0, p85, 0.0, False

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

        # Tighten HSV saturation (S) & brightness (V) + MORPH_OPEN to filter shadows/grey floor
        sat_limit = min(self.max_saturation, 55)
        val_limit = max(105, int(white_thr))
        drivable_raw = (
            (blur >= white_thr)
            & (val >= val_limit)
            & (sat <= sat_limit)
            & (~solid_mask)
        ).astype(np.uint8)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        drivable = cv2.morphologyEx(drivable_raw, cv2.MORPH_OPEN, k_open) > 0

        # Lower ROI trapezoid mask: keeps bottom full-width and tapers top corners outside the board
        trap_mask = np.zeros((rh, rw), dtype=np.uint8)
        trap_pts = np.array(
            [
                [int(rw * 0.04), 0],
                [int(rw * 0.96), 0],
                [rw - 1, rh - 1],
                [0, rh - 1],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(trap_mask, [trap_pts], 1)
        pre_trap_count = int(np.sum(drivable))
        drivable = drivable & (trap_mask > 0)
        trap_hit_ratio = float(max(0, pre_trap_count - int(np.sum(drivable))) / max(1, pre_trap_count))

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
                # Strongly penalize jumping across a solid line from the previous seed
                solid_cross_penalty = 0.0
                if self._last_seed_x is not None:
                    x_lo = int(clamp_idx(min(anchor_x, cx), 0, rw - 1))
                    x_hi = int(clamp_idx(max(anchor_x, cx), 0, rw - 1))
                    if x_hi > x_lo and np.any(solid_mask[max(0, y - 4) : min(rh, y + 1), x_lo:x_hi]):
                        solid_cross_penalty = rw * 1.5
                # Prefer runs that have dash segments ahead (real lane) over empty outer white margins
                dash_ahead = np.any(dash_mask[max(0, y - int(rh * 0.45)) : y + 1, s:e])
                dash_bonus = -rw * 0.25 if dash_ahead else 0.0
                if s <= anchor_x < e and solid_cross_penalty == 0.0:
                    return width_bonus + dash_bonus
                d_anchor = min(abs(s - anchor_x), abs(e - anchor_x))
                d_center = min(abs(s - rw / 2.0), abs(e - rw / 2.0))
                return 0.50 * d_center + 0.50 * d_anchor + width_bonus + dash_bonus + solid_cross_penalty

            best_s, best_e = min(good, key=_seed_cost)
            road[y, best_s:best_e] = 1
            # Only merge adjacent bottom-row runs across a narrow centered dash gap (<= 6% of width),
            # never across a wide gap or solid_mask
            max_dash_gap = max(12, int(rw * 0.06))
            for s, e in good:
                if (s, e) == (best_s, best_e):
                    continue
                x_lo = min(best_e, e)
                x_hi = max(best_s, s)
                if 0 < (x_hi - x_lo) <= max_dash_gap and not np.any(solid_mask[max(0, y - 2) : y + 1, x_lo:x_hi]):
                    road[y, s:e] = 1
            cur_seed = 0.5 * (best_s + best_e)
            if self._last_seed_x is None:
                self._last_seed_x = cur_seed
            else:
                # Only update _last_seed_x normally if we didn't cross a solid line
                x_lo = int(clamp_idx(min(self._last_seed_x, cur_seed), 0, rw - 1))
                x_hi = int(clamp_idx(max(self._last_seed_x, cur_seed), 0, rw - 1))
                if x_hi <= x_lo or not np.any(solid_mask[y, x_lo:x_hi]):
                    self._last_seed_x = 0.7 * self._last_seed_x + 0.3 * cur_seed
            start_y = y
            break

        if start_y < 0:
            empty = np.zeros((rh, rw), dtype=bool)
            return empty, barriers > 0, solid_mask, dash_mask, solid_count, dash_count, p85, trap_hit_ratio, False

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

        road = cv2.bitwise_and(road, trap_mask)
        # Require minimum contour area to reject stray off-board patches
        min_contour_area = max(40, int(rh * rw * 0.02))
        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
        filtered_road = np.zeros((rh, rw), dtype=np.uint8)
        for ci in range(1, n_cc):
            if int(cc_st[ci, cv2.CC_STAT_AREA]) >= min_contour_area:
                filtered_road[cc_lbl == ci] = 1
        road_mask = filtered_road > 0
        # Restrict dash_mask strictly to the *interior* of road_mask so outer solid-line fragments
        # bordering the grey floor are never misclassified as cyan DASH segments
        k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11))
        road_closed = cv2.morphologyEx(filtered_road, cv2.MORPH_CLOSE, k_fill)
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        interior_road = cv2.erode(road_closed, k_er) > 0
        edge_dashes = dash_mask & (~interior_road)
        if np.any(edge_dashes):
            solid_mask = solid_mask | edge_dashes
        dash_mask = dash_mask & (trap_mask > 0) & interior_road
        min_area = int(rh * rw * 0.03)
        has_lines = int(np.sum(solid_mask | dash_mask)) >= max(20, int(rh * rw * 0.001))
        if int(np.sum(road_mask)) < min_area or not has_lines:
            return road_mask, barriers > 0, solid_mask, dash_mask, solid_count, dash_count, p85, trap_hit_ratio, False

        return road_mask, barriers > 0, solid_mask, dash_mask, solid_count, dash_count, p85, trap_hit_ratio, True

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
        min_area = max(10, int(rh * rw * 0.00045))
        max_area = int(rh * rw * 0.03)

        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            bw = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            top = int(st[i, cv2.CC_STAT_TOP])
            bottom = top + bh
            if area < min_area or area > max_area:
                continue
            if bw > rw * 0.24 or bh >= rh * 0.50 or top <= 2:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            # Reject outer-corner boundary fragments entering from bottom edge
            if bottom >= rh - 3 and abs(cx - rw * 0.5) > rw * 0.28:
                continue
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

        # Try top-3 seed candidates and prefer a multi-dash chain over an isolated single speck
        ranked_seeds = sorted(seed_pool, key=_start_cost)[:3]
        best_chain: list[tuple[float, float]] = []
        for first in ranked_seeds:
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
                steps = max(4, int(math.hypot(dx, dy) / 2.0))
                xs = np.clip(np.round(np.linspace(prev_x, cx, steps)).astype(int), 0, rw - 1)
                ys = np.clip(np.round(np.linspace(prev_y, cy, steps)).astype(int), 0, rh - 1)
                if np.any(solid_mask[ys, xs]):
                    continue
                chain.append((cx, cy))
                prev_x, prev_y = cx, cy
                if len(chain) >= 6:
                    break
            if len(chain) > len(best_chain):
                best_chain = chain

        return best_chain

    def _compute_forward_clearance(
        self,
        road_mask: np.ndarray,
        near_s: tuple[float, int, int, int] | None,
        mid_s: tuple[float, int, int, int] | None = None,
        far_s: tuple[float, int, int, int] | None = None,
    ) -> float:
        """Compute continuous bottom-up forward clearance, following curved corridor if open ahead."""
        rh, rw = road_mask.shape
        c_x0 = int(rw * 0.38)
        c_x1 = int(rw * 0.62)
        col_clear = np.mean(road_mask[:, c_x0:c_x1], axis=1)

        # Near-field obstacle check: if lower central band is heavily occluded, never report clearance=1.0
        near_y0 = int(rh * 0.58)
        near_x0 = int(rw * 0.30)
        near_x1 = int(rw * 0.70)
        near_open_ratio = float(np.mean(road_mask[near_y0:, near_x0:near_x1]))
        # On a sharp curve, road shifts laterally; if mid_s or far_s is open, don't fake-block on straight box
        has_curved_lookahead = (mid_s is not None) or (far_s is not None)
        if not has_curved_lookahead and (
            near_open_ratio < 0.28 or near_s is None or (near_s[3] - near_s[2]) < rw * 0.14
        ):
            return float(np.clip(near_open_ratio * 0.35, 0.0, 0.12))

        if has_curved_lookahead and near_open_ratio < 0.28:
            # Measure clearance along the curved mid/far corridor instead of the straight center box
            ref_x = far_s[0] if far_s is not None else mid_s[0]
            cx0 = int(np.clip(ref_x - rw * 0.12, 0, rw - 2))
            cx1 = int(np.clip(ref_x + rw * 0.12, cx0 + 1, rw))
            col_clear = np.maximum(col_clear, np.mean(road_mask[:, cx0:cx1], axis=1))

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
            trap_hit_ratio,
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

            clearance = self._compute_forward_clearance(road_mask, near_s, mid_s=mid_s, far_s=far_s)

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
            # In sharp 90/180-deg corners, the road top can dip below mid_s (0.44) while still filling
            # the lower half with a wide white corridor and solid lines. Check low_mid_s (0.62) before OFF_TRACK.
            if (mid_s is None and far_s is None) and not dash_chain:
                low_mid_s = self._sample_row_segment(road_mask, 0.62)
                road_ratio = float(np.mean(road_mask))
                near_wide = (near_s is not None) and ((near_s[3] - near_s[2]) >= proc_w * 0.22)
                near_turn = (near_s is not None) and ((near_s[3] - near_s[2]) >= proc_w * 0.08)
                if low_mid_s is not None and near_wide and road_ratio >= 0.14 and solid_count >= 1:
                    mid_s = low_mid_s
                    # Recompute corr_center including low_mid_s
                    seg_mids = []
                    wts = []
                    for s_item, w_item in ((near_s, self.near_weight), (mid_s, self.mid_weight)):
                        if s_item is not None:
                            seg_mids.append(0.5 * (s_item[2] + s_item[3]) * w_item)
                            wts.append(w_item)
                    if wts:
                        corr_center = sum(seg_mids) / sum(wts)
                elif near_turn and road_ratio >= 0.08 and solid_count >= 1 and (
                    abs(self._last_valid_curvature) >= 0.15 or max(left_margin, right_margin) >= 0.45
                ):
                    # Still clearly on the white track inside a sharp turn: steer strongly into the turn
                    turn_dir = (
                        np.sign(self._last_valid_curvature)
                        if abs(self._last_valid_curvature) >= 0.15
                        else (1.0 if right_margin > left_margin else -1.0)
                    )
                    near_mid = 0.5 * (near_s[2] + near_s[3])
                    corr_center = float(np.clip(near_mid + turn_dir * proc_w * 0.22, 0.0, proc_w - 1.0))
                else:
                    lane_detected = False

            if not lane_detected:
                pass
            elif dash_chain:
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
                    if far_s is not None and near_s is not None:
                        curvature = (far_s[0] - near_s[0]) / (proc_w * 0.5)
                    elif mid_s is not None and near_s is not None:
                        curvature = (mid_s[0] - near_s[0]) / (proc_w * 0.5)
                    else:
                        curvature = 0.85 * self._last_valid_curvature

                    # SOLID boundary backup when DASH is missing: anchor inward from nearest solid edge
                    # with a safety margin offset, blended with last curve direction
                    solid_backup = corr_center
                    if near_s is not None:
                        _, _, nx0, nx1 = near_s
                        lane_w = max(proc_w * 0.20, float(nx1 - nx0))
                        if left_margin < right_margin and left_margin < 0.25:
                            solid_backup = min(float(nx1) - 0.15 * lane_w, float(nx0) + 0.58 * lane_w)
                        elif right_margin < left_margin and right_margin < 0.25:
                            solid_backup = max(float(nx0) + 0.15 * lane_w, float(nx1) - 0.58 * lane_w)
                    curve_bias = float(np.clip(curvature, -0.35, 0.35)) * (proc_w * 0.12)
                    corr_with_solid = 0.65 * corr_center + 0.35 * (solid_backup + curve_bias)

                    if self._last_dash_target is not None and self._dash_miss_frames <= 3:
                        raw_center_small = 0.45 * self._last_dash_target + 0.55 * corr_with_solid
                    else:
                        raw_center_small = corr_with_solid
                    mode = "CORR"

            # Adaptive early turn-in when a sharp curve is detected ahead (|curvature| >= 0.18):
            # shift target moderately toward mid/far lookahead (up to 45%) to compensate for camera+UDP latency
            if lane_detected and raw_center_small is not None and abs(curvature) >= 0.18:
                ahead_x: float | None = None
                if dash_points_full and len(dash_chain) >= 3:
                    mid_dx = dash_chain[min(1, len(dash_chain) - 1)][0]
                    far_dx = dash_chain[min(3, len(dash_chain) - 1)][0]
                    ahead_x = 0.50 * mid_dx + 0.50 * far_dx
                elif far_s is not None and mid_s is not None:
                    ahead_x = 0.55 * (0.5 * (mid_s[2] + mid_s[3])) + 0.45 * (0.5 * (far_s[2] + far_s[3]))
                elif far_s is not None:
                    ahead_x = 0.5 * (far_s[2] + far_s[3])
                elif mid_s is not None:
                    ahead_x = 0.5 * (mid_s[2] + mid_s[3])
                if ahead_x is not None:
                    early_blend = float(np.clip((abs(curvature) - 0.16) / 0.35, 0.0, 1.0)) * 0.45
                    raw_center_small = (1.0 - early_blend) * raw_center_small + early_blend * ahead_x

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
            was_stopped_recovering = self._was_stopped or (self._lost_frames > 0)
            self._lost_frames = 0
            self._last_valid_curvature = 0.7 * self._last_valid_curvature + 0.3 * curvature
            min_margin = min(left_margin, right_margin)
            max_margin = max(left_margin, right_margin)
            self._last_min_margin = min_margin
            has_dash_backup = len(dash_points_full) > 0
            near_weak = (near_s is None) or ((near_s[3] - near_s[2]) < proc_w * 0.14)

            if (not near_weak) and min_margin >= 0.08:
                self._last_valid_target_x = raw_center_small
            elif not has_dash_backup and self._last_valid_target_x is not None:
                # Weak/empty near mask without DASH backup: decay last valid target instead of hard edge clamp
                self._last_valid_target_x = 0.70 * self._last_valid_target_x + 0.30 * raw_center_small
                raw_center_small = self._last_valid_target_x

            # At a 90-degree corner, straight-ahead clearance can be low while mid/far or one side is open:
            # only treat as a genuine blockage/boundary-stop if NO mid/far lookahead and no open side!
            corner_open = (mid_s is not None) or (far_s is not None) or (max_margin >= 0.22) or (abs(curvature) >= 0.22)
            boundary_doubt = (min_margin < 0.05 and clearance < self.block_clearance_thresh and not corner_open)
            if self._boundary_run_len > 0:
                if corner_open or (min_margin >= 0.08 and clearance >= (self.block_clearance_thresh + 0.06)):
                    self._blocked_frames = 0
                    self._boundary_run_len = 0
                else:
                    self._blocked_frames += 1
            elif (clearance < self.block_clearance_thresh and not corner_open) or boundary_doubt:
                self._blocked_frames += 1
            else:
                self._blocked_frames = 0
                self._boundary_run_len = 0

            raw_center_x = raw_center_small / scale
            if self._smooth_center_x is None or was_stopped_recovering:
                self._smooth_center_x = raw_center_x
                if self._was_stopped:
                    # Clean recovery after stop: do not leave extreme steering stuck
                    self._smooth_wheel = 0.5 * 50.0 + 0.5 * self._smooth_wheel
            else:
                # Reduce smoothing lag when there is a consistent turn trend or DASH tracking
                if abs(curvature) >= 0.05:
                    alpha = 0.28
                elif mode == "DASH":
                    alpha = 0.30
                else:
                    alpha = 0.38
                self._smooth_center_x = alpha * self._smooth_center_x + (1.0 - alpha) * raw_center_x
            center_x = int(np.clip(round(self._smooth_center_x), 0, w - 1))

            raw_error = (center_x - (w / 2.0)) / (w / 2.0)  # -1.0..+1.0
            error = 0.0 if abs(raw_error) < 0.012 else raw_error

            if was_stopped_recovering or dt_jump:
                # Zero derivative kick on stop recovery or after a dt spike (without resetting wheel on dt_jump)
                d_error = 0.0
            else:
                raw_d = error - self._prev_error
                d_error = 0.0 if abs(raw_d) < 0.010 else float(np.clip(raw_d, -0.22, 0.22))
            self._prev_error = error

            # Progressive solid-line guardrail repulsion; on sharp curves (|crv| > 0.35),
            # never let the inside-corner margin==0 push the car outward against the curve!
            wall_push = 0.0
            push_cap = self.wall_push_gain * (0.72 if has_dash_backup or not near_weak else 0.40)
            if left_margin < self.wall_margin_ratio:
                r_l = (self.wall_margin_ratio - left_margin) / max(0.05, self.wall_margin_ratio)
                if curvature < -0.35 and right_margin > 0.20:
                    curve_scale_l = 0.0
                elif curvature < -0.14:
                    curve_scale_l = 0.45
                else:
                    curve_scale_l = 1.0
                wall_push += (0.50 * r_l + 0.50 * r_l * r_l) * push_cap * curve_scale_l
            if right_margin < self.wall_margin_ratio:
                r_r = (self.wall_margin_ratio - right_margin) / max(0.05, self.wall_margin_ratio)
                if curvature > 0.35 and left_margin > 0.20:
                    curve_scale_r = 0.0
                elif curvature > 0.14:
                    curve_scale_r = 0.45
                else:
                    curve_scale_r = 1.0
                wall_push -= (0.50 * r_r + 0.50 * r_r * r_r) * push_cap * curve_scale_r

            # Cap wall_push only on moderate/wide margin to prevent zigzag, but allow full push if min_margin < 0.08
            if abs(curvature) >= 0.14 and 0.05 <= min_margin < 0.08:
                wall_push = float(np.clip(wall_push, -24.0, 24.0))

            # Progressive steering: gentler response on mild turns, stronger response on sharp turns
            turn_mag = max(abs(error), abs(curvature))
            if turn_mag < 0.20:
                eff_error = error * 0.78
                curve_ff = float(np.clip(curvature * 8.0, -5.0, 5.0))
            elif turn_mag < 0.35:
                eff_error = error * 1.02
                ff_gain = 18.0 if abs(curvature) >= 0.22 else 14.0
                curve_ff = float(np.clip(curvature * ff_gain, -12.0, 12.0))
            else:
                eff_error = error * 1.35
                curve_ff = float(np.clip(curvature * 32.0, -26.0, 26.0))
            eff_kd = self.kd * (0.75 if abs(curvature) >= 0.05 else 1.0)
            raw_wheel = 50.0 + eff_error * self.kp + d_error * eff_kd + curve_ff + wall_push
            # On sharp curves (|crv| > 0.35), ensure steering does not fight the detected curve direction
            if curvature > 0.35 and raw_wheel < 50.0:
                raw_wheel = 50.0 + min(26.0, curvature * 34.0)
            elif curvature < -0.35 and raw_wheel > 50.0:
                raw_wheel = 50.0 + max(-26.0, curvature * 34.0)
            # Soft-compress near steering limits on gentle/moderate turns; allow full lock on sharp curves
            dev = raw_wheel - 50.0
            max_dev = max(5.0, min(50.0 - self.wheel_min, self.wheel_max - 50.0))
            if abs(curvature) < 0.32 and abs(dev) > max_dev * 0.78:
                excess = abs(dev) - max_dev * 0.78
                dev = math.copysign(max_dev * 0.78 + excess * 0.40, dev)
            target_wheel = float(np.clip(50.0 + dev, self.wheel_min, self.wheel_max))

            max_boundary_hold = 12
            if self._blocked_frames >= self.max_blocked_frames:
                is_boundary = boundary_doubt or self._boundary_run_len > 0
                if is_boundary:
                    self._boundary_run_len += 1
                # Controlled unfreeze after prolonged BOUNDARY hold if one side is clearly open
                if is_boundary and self._boundary_run_len > max_boundary_hold and max_margin >= 0.35:
                    blocked = False
                    mode = "CORR"
                    stop_reason = ""
                    inward_dir = 1.0 if left_margin < right_margin else -1.0
                    target_wheel = float(np.clip(50.0 + inward_dir * 16.0, self.wheel_min, self.wheel_max))
                    target_speed = float(np.clip(self.min_speed * 0.45, 0.0, self.max_speed))
                    self._was_stopped = False
                    self._blocked_frames = 0
                    self._boundary_run_len = 0
                else:
                    blocked = True
                    mode = "BLOCKED"
                    stop_reason = "BOUNDARY" if is_boundary else "BLOCKED"
                    target_speed = 0.0
                    target_wheel = 50.0
                    self._prev_error = 0.0
                    self._was_stopped = True
            else:
                self._was_stopped = False
                turn_penalty = min(1.0, abs(target_wheel - 50.0) / 45.0)
                peak_crv = max(abs(curvature), 0.85 * abs(self._last_valid_curvature))
                curv_penalty = min(1.0, peak_crv / 0.50)
                clear_penalty = 0.0
                if clearance < self.clearance_slowdown_thresh:
                    clear_penalty = (self.clearance_slowdown_thresh - clearance) / max(0.05, self.clearance_slowdown_thresh)
                wall_penalty = 0.0
                if min_margin < self.wall_margin_ratio:
                    wall_penalty = (self.wall_margin_ratio - min_margin) / max(0.05, self.wall_margin_ratio)
                slow_factor = max(turn_penalty, 0.90 * curv_penalty, 0.50 * clear_penalty, 0.65 * wall_penalty)
                moving_floor = self.min_speed * 0.72
                target_speed = float(
                    np.clip(
                        self.base_speed * (1.0 - self.turn_slowdown * slow_factor),
                        self.min_speed,
                        self.max_speed,
                    )
                )
                # Pre-corner braking: when a big curve is ahead (peak_crv >= 0.22 or clearance < 0.70 while turning),
                # slow down BEFORE entering the corner so steering has time to turn.
                if peak_crv >= 0.22 or (clearance < 0.70 and peak_crv >= 0.14):
                    target_speed = min(target_speed, self.min_speed * 0.88)
                # Moderate proactive slowdown when min_margin < 0.18 while keeping a moving speed floor
                if min_margin < 0.18:
                    margin_scale = float(np.clip((min_margin - 0.05) / 0.13, 0.0, 1.0))
                    target_speed = max(moving_floor, min(target_speed, self.min_speed * (0.72 + 0.28 * margin_scale)))

                # Slow down when uncertain, but keep enough torque (0.78 * min_speed) to turn in sharp corners
                if not has_dash_backup:
                    if mid_s is None:
                        target_speed = max(moving_floor, min(target_speed, self.min_speed * 0.78))
                    elif far_s is None or self._dash_miss_frames >= 4 or near_weak:
                        target_speed = max(moving_floor, min(target_speed, self.min_speed * 0.82))
        else:
            self._lost_frames += 1
            self._blocked_frames = 0
            self._boundary_run_len = 0
            sharp_turn_active = (
                abs(self._smooth_wheel - 50.0) > 25.0
                or abs(self._last_valid_curvature) >= 0.18
            )
            in_recovery_hold = (
                sharp_turn_active
                and self._lost_frames <= 2
                and self._lost_frames < self.max_lost_frames
                and (not self._was_stopped)
                and self._last_min_margin >= 0.08
            )
            mode = "OFF_TRACK" if (self._lost_frames >= 2 and not in_recovery_hold) else "LOST"
            decay = max(0.0, 1.0 - self.lost_decay_per_frame * self._lost_frames)
            self._prev_error *= decay
            center_x = (
                int(np.clip(round(self._smooth_center_x), 0, w - 1))
                if self._smooth_center_x is not None
                else (w // 2)
            )
            if in_recovery_hold:
                # Brief sharp-turn recovery hold: keep turning using last valid curvature and low torque
                turn_dir = (
                    math.copysign(1.0, self._last_valid_curvature)
                    if abs(self._last_valid_curvature) >= 0.18
                    else math.copysign(1.0, self._smooth_wheel - 50.0)
                )
                target_wheel = float(
                    np.clip(
                        50.0 + (self._smooth_wheel - 50.0) * 0.90 + turn_dir * 6.0,
                        self.wheel_min,
                        self.wheel_max,
                    )
                )
                target_speed = float(np.clip(self.min_speed * 0.72, 0.0, self.max_speed))
            else:
                # Gentle steering reset toward center on LOST/OFF_TRACK
                steer_decay = max(0.0, 1.0 - 0.22 * self._lost_frames)
                target_wheel = float(
                    np.clip(50.0 + (self._smooth_wheel - 50.0) * steer_decay, self.wheel_min, self.wheel_max)
                )
                # Prefer fast stop on LOST/OFF_TRACK (and immediate stop if already stopped/near boundary)
                target_speed = 0.0
                if self.stop_on_lost and (
                    self._lost_frames >= self.max_lost_frames
                    or self._was_stopped
                    or self._last_min_margin < 0.08
                ):
                    stop_reason = "OFF_TRACK" if mode == "OFF_TRACK" else "LOST"
                    target_wheel = 50.0
                    self._prev_error = 0.0
                    self._was_stopped = True

        blended_wheel = self.smoothing * self._smooth_wheel + (1.0 - self.smoothing) * target_wheel
        step_limit = self.max_wheel_step
        # When approaching a solid boundary or in a sharp curve, allow faster steering
        if lane_detected and (min(left_margin, right_margin) < 0.12 or abs(curvature) >= 0.30):
            step_limit = self.max_wheel_step * 1.35
        # Rate-limit sharp steering reversals across center ONLY when safely inside the lane (min_margin >= 0.16)
        elif lane_detected and abs(curvature) >= 0.12 and min(left_margin, right_margin) >= 0.16:
            crossing_center = (self._smooth_wheel - 50.0) * (blended_wheel - 50.0) < 0.0
            if crossing_center and abs(blended_wheel - self._smooth_wheel) > 5.5:
                step_limit = min(step_limit, 5.5)
        delta_wheel = float(np.clip(blended_wheel - self._smooth_wheel, -step_limit, step_limit))
        self._smooth_wheel = float(np.clip(self._smooth_wheel + delta_wheel, self.wheel_min, self.wheel_max))

        if target_speed == 0.0 and stop_reason in ("LOST", "OFF_TRACK", "BLOCKED", "BOUNDARY"):
            self._smooth_speed = 0.0
            brief_boundary_turn = (
                stop_reason == "BOUNDARY"
                and self._boundary_run_len <= 3
                and abs(self._last_valid_curvature) >= 0.18
            )
            if not brief_boundary_turn:
                # Keep internal wheel synced with sent_wheel=50.0 during safety stop so resume never starts biased
                self._smooth_wheel = 50.0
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
            boundary_run_len=self._boundary_run_len,
            trap_hit_ratio=trap_hit_ratio,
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
