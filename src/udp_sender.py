from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable

from lane_controller import DriveCommand


@dataclass
class UdpSenderConfig:
    host: str = "172.16.11.1"
    port: int = 23458
    dry_run: bool = True
    heartbeat_interval_s: float = 0.20
    max_speed_cap: float = 30.0  # תקרת בטיחות לבדיקות ראשונות על הרכב
    wheel_min: float = 5.0
    wheel_max: float = 95.0
    protocol: str = "json"  # "json" או "csv"


class UdpCommandSender:
    """שולח פקודות היגוי/מהירות לרכב ב-UDP ושומר על Heartbeat קבוע."""

    def __init__(
        self,
        config: UdpSenderConfig | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or UdpSenderConfig()
        self._on_log = on_log or print

        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._last_cmd = DriveCommand(wheel=50.0, speed=0.0)
        self._last_send_time = 0.0
        self._thread: threading.Thread | None = None

        if not self.config.dry_run:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.5)
            self._sock = sock

    def _clamp_command(self, cmd: DriveCommand) -> DriveCommand:
        wheel = max(self.config.wheel_min, min(self.config.wheel_max, float(cmd.wheel)))
        speed = max(0.0, min(self.config.max_speed_cap, float(cmd.speed)))
        return DriveCommand(wheel=wheel, speed=speed)

    def _encode(self, cmd: DriveCommand, is_heartbeat: bool) -> bytes:
        if self.config.protocol == "csv":
            kind = "HB" if is_heartbeat else "CMD"
            payload = f"{kind},{cmd.wheel:.2f},{cmd.speed:.2f}\n"
            return payload.encode("utf-8")

        doc = {
            "type": "heartbeat" if is_heartbeat else "drive",
            "wheel": round(cmd.wheel, 2),
            "speed": round(cmd.speed, 2),
            "ts": round(time.monotonic(), 3),
        }
        return json.dumps(doc, separators=(",", ":")).encode("utf-8")

    def _send_raw(self, cmd: DriveCommand, is_heartbeat: bool) -> None:
        safe_cmd = self._clamp_command(cmd)
        data = self._encode(safe_cmd, is_heartbeat=is_heartbeat)
        target = (self.config.host, self.config.port)

        with self._lock:
            if self.config.dry_run or self._sock is None:
                tag = "HB" if is_heartbeat else "CMD"
                self._on_log(
                    f"[DRY-RUN UDP -> {target[0]}:{target[1]}] {tag}: "
                    f"wheel={safe_cmd.wheel:.1f}% speed={safe_cmd.speed:.1f}%"
                )
            else:
                self._sock.sendto(data, target)
            self._last_send_time = time.monotonic()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._heartbeat_loop, name="udp-heartbeat", daemon=True)
        self._thread.start()

    def send_command(self, cmd: DriveCommand) -> DriveCommand:
        safe_cmd = self._clamp_command(cmd)
        with self._lock:
            self._last_cmd = safe_cmd
        self._send_raw(safe_cmd, is_heartbeat=False)
        return safe_cmd

    def _heartbeat_loop(self) -> None:
        interval = max(0.05, self.config.heartbeat_interval_s)
        while not self._stop_event.wait(interval):
            with self._lock:
                cmd = self._last_cmd
                elapsed = time.monotonic() - self._last_send_time
            if elapsed >= interval * 0.9:
                self._send_raw(cmd, is_heartbeat=True)

    def stop_vehicle(self) -> None:
        stop_cmd = DriveCommand(wheel=50.0, speed=0.0)
        with self._lock:
            self._last_cmd = stop_cmd
        self._send_raw(stop_cmd, is_heartbeat=False)

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        try:
            self.stop_vehicle()
        finally:
            with self._lock:
                if self._sock is not None:
                    self._sock.close()
                    self._sock = None