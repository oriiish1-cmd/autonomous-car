from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable

from car_profile import (
    CarProfile,
    build_binary_packet,
    map_speed_to_byte,
    map_wheel_to_byte,
)
from lane_controller import DriveCommand


@dataclass
class UdpSenderConfig:
    host: str = "172.16.11.1"
    port: int = 23458
    dry_run: bool = True
    heartbeat_interval_s: float = 0.05  # 20 Hz per course guide
    max_speed_cap: float = 30.0
    wheel_min: float = 5.0
    wheel_max: float = 95.0
    protocol: str = "binary16"  # "binary16" | "json" | "csv"
    stop_repeats: int = 10
    stop_interval_s: float = 0.05


class UdpCommandSender:
    """שולח פקודות היגוי/מהירות לרכב ב-UDP (תומך בפרוטוקול 16 הבתים האמיתי) עם Heartbeat ועצירה בטוחה."""

    def __init__(
        self,
        config: UdpSenderConfig | None = None,
        profile: CarProfile | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.profile = profile or CarProfile()
        if config is None:
            self.config = UdpSenderConfig(
                host=self.profile.network.car_ip,
                port=self.profile.network.control_port,
                dry_run=True,
                heartbeat_interval_s=self.profile.protocol.heartbeat_interval_s,
                max_speed_cap=self.profile.control.max_speed_cap,
                wheel_min=self.profile.vision.wheel_min,
                wheel_max=self.profile.vision.wheel_max,
                protocol=self.profile.protocol.type,
                stop_repeats=self.profile.protocol.stop_repeats,
                stop_interval_s=self.profile.protocol.stop_interval_s,
            )
        else:
            self.config = config

        self._on_log = on_log or print
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._last_cmd = DriveCommand(wheel=50.0, speed=0.0)
        self._last_send_time = 0.0
        self._thread: threading.Thread | None = None
        self.last_steering_byte: int = self.profile.control.steering_center
        self.last_throttle_byte: int = self.profile.control.throttle_stop
        self.last_packet_hex: str = ""
        self.last_error: str | None = None
        self._last_error_log_time = 0.0
        self._last_safety_log_time = 0.0
        self._raw_override: tuple[int, int] | None = None

        if not self.config.dry_run:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.5)
            self._sock = sock

    def _clamp_command(self, cmd: DriveCommand) -> DriveCommand:
        wheel = max(self.config.wheel_min, min(self.config.wheel_max, float(cmd.wheel)))
        speed = max(0.0, min(self.config.max_speed_cap, float(cmd.speed)))
        return DriveCommand(wheel=wheel, speed=speed)

    def _encode_cmd(self, cmd: DriveCommand, is_heartbeat: bool) -> tuple[bytes, int, int]:
        if self.config.protocol == "binary16":
            steering_byte = map_wheel_to_byte(self.profile, cmd.wheel)
            throttle_byte = map_speed_to_byte(self.profile, cmd.speed)
            pkt = build_binary_packet(self.profile, steering_byte, throttle_byte)
            return bytes(pkt), steering_byte, throttle_byte

        if self.config.protocol == "csv":
            kind = "HB" if is_heartbeat else "CMD"
            payload = f"{kind},{cmd.wheel:.2f},{cmd.speed:.2f}\n"
            return payload.encode("utf-8"), -1, -1

        doc = {
            "type": "heartbeat" if is_heartbeat else "drive",
            "wheel": round(cmd.wheel, 2),
            "speed": round(cmd.speed, 2),
            "ts": round(time.monotonic(), 3),
        }
        return json.dumps(doc, separators=(",", ":")).encode("utf-8"), -1, -1

    def _send_bytes(
        self,
        data: bytes,
        label: str,
        steering_byte: int,
        throttle_byte: int,
        desc: str,
    ) -> None:
        target = (self.config.host, self.config.port)
        pkt_hex = data.hex(" ") if self.config.protocol == "binary16" else data.decode("utf-8", errors="replace").strip()
        with self._lock:
            self.last_steering_byte = steering_byte
            self.last_throttle_byte = throttle_byte
            self.last_packet_hex = pkt_hex
            if self.config.dry_run or self._sock is None:
                if label != "HB":
                    self._on_log(f"[DRY-RUN UDP -> {target[0]}:{target[1]}] {label}: {desc} | {pkt_hex}")
            else:
                try:
                    self._sock.sendto(data, target)
                    self.last_error = None
                except OSError as exc:
                    win_err = getattr(exc, "winerror", None)
                    hint = ""
                    if win_err == 10051 or "unreachable" in str(exc).lower():
                        hint = " | Check PC is connected to the car's WiFi network!"
                    self.last_error = f"{exc}{hint}"
                    now = time.monotonic()
                    if now - self._last_error_log_time >= 2.0:
                        self._on_log(f"[WARN] UDP send failed ({target[0]}:{target[1]}): {self.last_error}")
                        self._last_error_log_time = now
            self._last_send_time = time.monotonic()

    def _send_raw(self, cmd: DriveCommand, is_heartbeat: bool) -> None:
        safe_cmd = self._clamp_command(cmd)
        data, sb, tb = self._encode_cmd(safe_cmd, is_heartbeat=is_heartbeat)
        label = "HB" if is_heartbeat else "CMD"
        desc = f"wheel={safe_cmd.wheel:.1f}% speed={safe_cmd.speed:.1f}% (s=0x{max(sb,0):02x} t=0x{max(tb,0):02x})"
        self._send_bytes(data, label, sb, tb, desc)

    def send_raw_bytes(self, steering_byte: int, throttle_byte: int, is_heartbeat: bool = False) -> None:
        """Send raw steering/throttle byte values directly (used by interactive calibrate_car.py)."""
        with self._lock:
            self._raw_override = (steering_byte, throttle_byte)
        pkt = bytes(build_binary_packet(self.profile, steering_byte, throttle_byte))
        label = "HB" if is_heartbeat else "RAW"
        desc = f"s={steering_byte} (0x{steering_byte:02x}) t={throttle_byte} (0x{throttle_byte:02x})"
        self._send_bytes(pkt, label, steering_byte, throttle_byte, desc)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._heartbeat_loop, name="udp-heartbeat", daemon=True)
        self._thread.start()

    def send_command(self, cmd: DriveCommand) -> DriveCommand:
        safe_cmd = self._clamp_command(cmd)
        with self._lock:
            self._raw_override = None
            self._last_cmd = safe_cmd
        self._send_raw(safe_cmd, is_heartbeat=False)
        return safe_cmd

    def _heartbeat_loop(self) -> None:
        interval = max(0.02, float(self.config.heartbeat_interval_s))
        while not self._stop_event.wait(interval):
            with self._lock:
                override = self._raw_override
                cmd = self._last_cmd
                elapsed = time.monotonic() - self._last_send_time
            if elapsed >= interval * 0.9:
                if override is not None:
                    self.send_raw_bytes(override[0], override[1], is_heartbeat=True)
                else:
                    self._send_raw(cmd, is_heartbeat=True)

    def safety_stop(self, reason: str = "SAFETY", repeats: int = 3, interval_s: float = 0.02) -> DriveCommand:
        """Issue an immediate stop_vehicle() on prolonged blockage or track loss without closing the sender."""
        now = time.monotonic()
        if now - self._last_safety_log_time >= 1.0:
            self._on_log(f"[SAFETY STOP] reason={reason} -> speed=0.0 + stop_vehicle")
            self._last_safety_log_time = now
        self.stop_vehicle(repeats=repeats, interval_s=interval_s)
        return DriveCommand(wheel=50.0, speed=0.0)

    def stop_vehicle(self, repeats: int = 1, interval_s: float = 0.05) -> None:
        stop_cmd = DriveCommand(wheel=50.0, speed=0.0)
        with self._lock:
            self._raw_override = None
            self._last_cmd = stop_cmd
        count = max(1, int(repeats))
        for i in range(count):
            if self.config.protocol == "binary16":
                sb = self.profile.control.steering_center + self.profile.control.steering_trim
                tb = self.profile.control.throttle_stop
                pkt = bytes(build_binary_packet(self.profile, sb, tb))
                self._send_bytes(pkt, "STOP", sb, tb, f"stop+center ({i + 1}/{count})")
            else:
                self._send_raw(stop_cmd, is_heartbeat=False)
            if i + 1 < count and interval_s > 0:
                time.sleep(interval_s)

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        try:
            self.stop_vehicle(
                repeats=self.config.stop_repeats,
                interval_s=self.config.stop_interval_s,
            )
        finally:
            with self._lock:
                if self._sock is not None:
                    self._sock.close()
                    self._sock = None
