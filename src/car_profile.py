from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_PROFILE_PATH = CONFIGS_DIR / "default_fpv.json"


def clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def clamp_float(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


@dataclass
class NetworkConfig:
    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"


@dataclass
class ProtocolConfig:
    type: str = "binary16"  # "binary16" | "json" | "csv"
    base_packet_hex: str = "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
    steering_offset: int = 9
    throttle_offset: int = 10
    checksum_offset: int = 14
    checksum_input_offsets: list[int] = field(default_factory=lambda: [9, 10, 11])
    heartbeat_interval_s: float = 0.05  # 20 Hz per guide
    stop_repeats: int = 10
    stop_interval_s: float = 0.05

    def base_packet_bytes(self) -> bytearray:
        return bytearray.fromhex(self.base_packet_hex)


@dataclass
class ControlConfig:
    steering_center: int = 0x80      # 128
    steering_min: int = 0x40         # 64
    steering_max: int = 0xC0         # 192
    steering_trim: int = 0           # fine physical alignment offset in byte units
    steering_invert: bool = False    # True if wheel=0 turns right instead of left
    throttle_stop: int = 0x80        # 128
    throttle_forward_min: int = 137 # deadband: smallest byte that actually rolls forward
    throttle_forward_max: int = 160 # calm starting top byte (raise toward 185-205 once stable)
    throttle_backward_test: int = 0x76  # only used by manual calibrate_car.py
    throttle_invert: bool = False    # True if values < 0x80 drive forward on this car
    max_speed_cap: float = 100.0     # safety cap in 0..100% (override via CLI for first test)


@dataclass
class CameraConfig:
    flip_h: bool = False
    flip_v: bool = False
    rotate_deg: int = 0  # 0 | 90 | 180 | 270
    display_width: int = 640
    display_height: int = 360


@dataclass
class VisionConfig:
    roi_top: float = 0.50
    roi_bottom: float = 1.00
    proc_width: int = 480
    white_ratio: float = 0.78
    dark_ratio: float = 0.62
    adaptive_line_c: int = 18
    max_saturation: int = 65
    min_track_p85: float = 115.0
    kp: float = 48.0
    kd: float = 12.0
    far_weight: float = 0.14
    mid_weight: float = 0.48
    near_weight: float = 0.38
    wall_margin_ratio: float = 0.28
    wall_push_gain: float = 42.0
    smoothing: float = 0.56
    max_wheel_step: float = 11.0
    base_speed: float = 55.0
    min_speed: float = 25.0
    max_speed: float = 65.0
    turn_slowdown: float = 0.60
    clearance_slowdown_thresh: float = 0.42
    block_clearance_thresh: float = 0.14
    max_blocked_frames: int = 4
    max_dt_jump_s: float = 0.15
    lost_decay_per_frame: float = 0.15
    max_lost_frames: int = 4
    stop_on_lost: bool = True
    use_dash_tracking: bool = True
    dash_near_weight: float = 0.35
    dash_mid_weight: float = 0.40
    dash_far_weight: float = 0.25
    wheel_min: float = 5.0
    wheel_max: float = 95.0


@dataclass
class CarProfile:
    name: str = "default_fpv"
    notes: str = "Tech FPV Car 16-byte UDP protocol (ca 47 d5 ... 99)"
    network: NetworkConfig = field(default_factory=NetworkConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.protocol.type not in ("binary16", "json", "csv"):
            raise ValueError(f"Unsupported protocol.type: {self.protocol.type}")
        pkt = self.protocol.base_packet_bytes()
        if self.protocol.type == "binary16":
            n = len(pkt)
            if n < 1:
                raise ValueError("protocol.base_packet_hex must not be empty")
            for label, off in (
                ("steering_offset", self.protocol.steering_offset),
                ("throttle_offset", self.protocol.throttle_offset),
                ("checksum_offset", self.protocol.checksum_offset),
            ):
                if not (0 <= off < n):
                    raise ValueError(f"{label}={off} out of bounds for packet length {n}")
            for off in self.protocol.checksum_input_offsets:
                if not (0 <= off < n):
                    raise ValueError(f"checksum_input_offsets entry {off} out of bounds for packet length {n}")
        if self.camera.rotate_deg not in (0, 90, 180, 270):
            raise ValueError(f"camera.rotate_deg must be 0/90/180/270, got {self.camera.rotate_deg}")
        if self.control.steering_min >= self.control.steering_max:
            raise ValueError("control.steering_min must be < steering_max")


def _update_dataclass(cls: type, raw: dict[str, Any] | None) -> Any:
    obj = cls()
    if not raw:
        return obj
    valid_fields = set(obj.__dataclass_fields__.keys())
    for k, v in raw.items():
        if k in valid_fields:
            setattr(obj, k, v)
    return obj


def load_car_profile(path: str | Path | None = None) -> CarProfile:
    target = Path(path) if path else DEFAULT_PROFILE_PATH
    if not target.is_absolute() and not target.exists():
        candidate = REPO_ROOT / target
        if candidate.exists():
            target = candidate
    if not target.exists():
        available = sorted(p.name for p in CONFIGS_DIR.glob("*.json")) if CONFIGS_DIR.exists() else []
        avail_msg = f"Available in configs/: {', '.join(available)}" if available else "No profiles found in configs/."
        raise FileNotFoundError(
            f"Car profile not found: {target.resolve()}\n"
            f"  {avail_msg}\n"
            "  Tip: press 'K' (English layout) inside calibrate_car.py to save a new profile,\n"
            "       or pass --car configs/default_fpv.json."
        )

    raw = json.loads(target.read_text(encoding="utf-8"))
    profile = CarProfile(
        name=raw.get("name", target.stem),
        notes=raw.get("notes", ""),
        network=_update_dataclass(NetworkConfig, raw.get("network")),
        protocol=_update_dataclass(ProtocolConfig, raw.get("protocol")),
        control=_update_dataclass(ControlConfig, raw.get("control")),
        camera=_update_dataclass(CameraConfig, raw.get("camera")),
        vision=_update_dataclass(VisionConfig, raw.get("vision")),
    )
    profile.validate()
    return profile


def save_car_profile(profile: CarProfile, path: str | Path) -> Path:
    profile.validate()
    target = Path(path)
    if not target.is_absolute():
        target = REPO_ROOT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def apply_conservative_mode(profile: CarProfile) -> CarProfile:
    """Clamp speed and damp steering on any profile to reduce rollover risk during tests."""
    profile.control.max_speed_cap = min(profile.control.max_speed_cap, 32.0)
    v = profile.vision
    v.roi_top = min(v.roi_top, 0.50)
    v.base_speed = min(v.base_speed, 26.0)
    v.max_speed = min(v.max_speed, 30.0)
    v.min_speed = min(v.min_speed, 18.0)
    v.kp = min(v.kp, 48.0)
    v.kd = min(v.kd, 11.0)
    v.wall_margin_ratio = max(v.wall_margin_ratio, 0.30)
    v.wall_push_gain = max(v.wall_push_gain, 44.0)
    v.smoothing = max(v.smoothing, 0.52)
    v.max_wheel_step = min(v.max_wheel_step, 12.0)
    v.turn_slowdown = max(v.turn_slowdown, 0.72)
    v.max_blocked_frames = min(v.max_blocked_frames, 3)
    v.max_lost_frames = min(v.max_lost_frames, 3)
    v.wheel_min = min(v.wheel_min, 5.0)
    v.wheel_max = max(v.wheel_max, 95.0)
    return profile


def map_wheel_to_byte(profile: CarProfile, wheel_pct: float) -> int:
    """Map wheel percentage [0..100] (50=straight) to raw car steering byte."""
    c = profile.control
    w = clamp_float(wheel_pct, 0.0, 100.0)
    norm = (w - 50.0) / 50.0  # -1.0 (left) .. +1.0 (right)
    if c.steering_invert:
        norm = -norm

    center = c.steering_center + c.steering_trim
    if norm >= 0.0:
        raw = center + norm * (c.steering_max - c.steering_center)
    else:
        raw = center + norm * (c.steering_center - c.steering_min)
    return clamp_int(round(raw), c.steering_min, c.steering_max)


def map_speed_to_byte(profile: CarProfile, speed_pct: float) -> int:
    """Map forward speed percentage [0..100] (0=stop, NO reverse) to raw throttle byte."""
    c = profile.control
    s = clamp_float(speed_pct, 0.0, 100.0)
    if s <= 0.5:
        return clamp_int(c.throttle_stop, 0, 255)

    # Distance from stop to forward min/max (handles deadband and inversion cleanly)
    delta_min = abs(c.throttle_forward_min - c.throttle_stop)
    delta_max = abs(c.throttle_forward_max - c.throttle_stop)
    if delta_max < delta_min:
        delta_max = delta_min

    frac = (s - 0.5) / 99.5
    delta = delta_min + frac * (delta_max - delta_min)
    direction = -1.0 if c.throttle_invert else 1.0
    return clamp_int(round(c.throttle_stop + direction * delta), 0, 255)


def build_binary_packet(profile: CarProfile, steering_byte: int, throttle_byte: int) -> bytearray:
    """Build a control packet using the profile's template, offsets, and XOR checksum."""
    p = profile.protocol
    packet = p.base_packet_bytes()
    packet[p.steering_offset] = clamp_int(steering_byte, 0, 255)
    packet[p.throttle_offset] = clamp_int(throttle_byte, 0, 255)

    checksum = 0
    for offset in p.checksum_input_offsets:
        checksum ^= packet[offset]
    packet[p.checksum_offset] = checksum
    return packet


def apply_camera_transform(frame: np.ndarray, camera: CameraConfig) -> np.ndarray:
    """Normalize camera orientation for cars whose module is rotated or mirrored."""
    out = frame
    if camera.rotate_deg == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif camera.rotate_deg == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif camera.rotate_deg == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if camera.flip_h and camera.flip_v:
        out = cv2.flip(out, -1)
    elif camera.flip_h:
        out = cv2.flip(out, 1)
    elif camera.flip_v:
        out = cv2.flip(out, 0)
    return out
