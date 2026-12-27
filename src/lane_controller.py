# חותכים אזור תחתון/קדמי ב-ROI (איפה שהנתיב קרוב וברור).
#
# מזהים את משטח המסלול הבהיר ומחשבים מרכז כובד אופקי (center_x).
#
# מחשבים שגיאה יחסית למרכז התמונה (עם רכיב PD וטיפול מדורג באיבוד נתיב),
# מחליקים עם EMA + הגבלת קפיצה, ומחזירים DriveCommand(wheel, speed) ללא רוורס.

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class DriveCommand:
    wheel: float  # 0.0..100.0 (50.0 = straight)
    speed: float  # 0.0..100.0 (0.0 = stop, no reverse)


class VisionLaneController:
    def __init__(
        self,
        white_threshold: int = 175,
        min_lane_ratio: float = 0.35,
        min_active_cols: int = 20,
        roi_top: float = 0.60,
        roi_bottom: float = 0.92,
        kp: float = 46.0,
        kd: float = 11.0,
        smoothing: float = 0.72,
        center_smoothing: float = 0.60,
        max_wheel_step: float = 8.0,
        base_speed: float = 65.0,
        min_speed: float = 25.0,
        max_speed: float = 85.0,
        lost_decay_per_frame: float = 0.05,
        max_lost_frames: int = 45,
        stop_on_lost: bool = False,
        wheel_min: float = 5.0,
        wheel_max: float = 95.0,
    ) -> None:
        self.white_threshold = white_threshold
        self.min_lane_ratio = min_lane_ratio
        self.min_active_cols = min_active_cols
        self.roi_top = roi_top
        self.roi_bottom = roi_bottom
        self.kp = kp
        self.kd = kd
        self.smoothing = smoothing
        self.center_smoothing = center_smoothing
        self.max_wheel_step = max_wheel_step
        self.base_speed = base_speed
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.lost_decay_per_frame = lost_decay_per_frame
        self.max_lost_frames = max_lost_frames
        self.stop_on_lost = stop_on_lost
        self.wheel_min = wheel_min
        self.wheel_max = wheel_max

        self._prev_error = 0.0
        self._smooth_wheel = 50.0
        self._smooth_speed = 0.0
        self._smooth_center_x: float | None = None
        self._lost_frames = 0

    def reset(self) -> None:
        self._prev_error = 0.0
        self._smooth_wheel = 50.0
        self._smooth_speed = 0.0
        self._smooth_center_x = None
        self._lost_frames = 0

    def step(self, frame: np.ndarray) -> tuple[DriveCommand, int]:
        h, w, _ = frame.shape
        y0 = int(np.clip(h * self.roi_top, 0, h - 2))
        y1 = int(np.clip(h * self.roi_bottom, y0 + 1, h))
        roi = frame[y0:y1, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        white_profile = np.mean(blur > self.white_threshold, axis=0)
        active_cols = np.where(white_profile > self.min_lane_ratio)[0]

        lane_detected = len(active_cols) >= self.min_active_cols

        if lane_detected:
            self._lost_frames = 0
            weights = white_profile[active_cols]
            total_w = float(np.sum(weights))
            raw_center = (
                float(np.average(active_cols, weights=weights))
                if total_w > 0.0
                else float(np.mean(active_cols))
            )

            if self._smooth_center_x is None:
                self._smooth_center_x = raw_center
            else:
                self._smooth_center_x = (
                    self.center_smoothing * self._smooth_center_x
                    + (1.0 - self.center_smoothing) * raw_center
                )
            center_x = int(np.clip(round(self._smooth_center_x), 0, w - 1))

            error = (center_x - (w / 2.0)) / (w / 2.0)  # -1.0..1.0
            d_error = error - self._prev_error
            self._prev_error = error

            target_wheel = float(
                np.clip(50.0 + error * self.kp + d_error * self.kd, self.wheel_min, self.wheel_max)
            )
            turn_penalty = min(1.0, abs(target_wheel - 50.0) / 50.0)
            target_speed = float(
                np.clip(self.base_speed * (1.0 - 0.55 * turn_penalty), self.min_speed, self.max_speed)
            )
        else:
            # איבוד נתיב: דעיכה מתונה של השגיאה וההגה, והאטה מבוקרת ללא רוורס
            self._lost_frames += 1
            decay = max(0.0, 1.0 - self.lost_decay_per_frame * self._lost_frames)

            self._prev_error *= decay
            center_x = (
                int(np.clip(round(self._smooth_center_x), 0, w - 1))
                if self._smooth_center_x is not None
                else (w // 2)
            )

            target_wheel = float(
                np.clip(50.0 + (self._smooth_wheel - 50.0) * decay, self.wheel_min, self.wheel_max)
            )

            if self.stop_on_lost and self._lost_frames >= self.max_lost_frames:
                target_speed = 0.0
            else:
                target_speed = float(np.clip(self.min_speed * max(decay, 0.35), 0.0, self.max_speed))

        blended_wheel = (
            self.smoothing * self._smooth_wheel
            + (1.0 - self.smoothing) * target_wheel
        )
        delta_wheel = float(
            np.clip(blended_wheel - self._smooth_wheel, -self.max_wheel_step, self.max_wheel_step)
        )
        self._smooth_wheel = float(
            np.clip(self._smooth_wheel + delta_wheel, self.wheel_min, self.wheel_max)
        )

        if target_speed == 0.0 and self._lost_frames >= self.max_lost_frames:
            self._smooth_speed = 0.0
        else:
            self._smooth_speed = float(
                np.clip(0.75 * self._smooth_speed + 0.25 * target_speed, 0.0, self.max_speed)
            )

        return DriveCommand(wheel=self._smooth_wheel, speed=self._smooth_speed), center_x