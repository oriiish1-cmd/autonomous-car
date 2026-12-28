"""Low-latency, auto-reconnecting RTSP stream reader for WiFi FPV RC cars.

Why this exists:
- OpenCV's VideoCapture(rtsp_url) can block for 10-30s when the car WiFi isn't connected.
- Some FPV cameras require RTSP over TCP while others only work over UDP.
- Once a single read fails, plain VideoCapture stays stuck on 'frame lost' forever.
- Reading frames in a background thread guarantees we always control on the newest frame
  (no multi-second lag while aiming for 4 laps/minute).
"""

from __future__ import annotations

import os
import socket
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np


def _probe_rtsp_host(rtsp_url: str, timeout_s: float = 0.8) -> tuple[bool, str]:
    parsed = urlparse(rtsp_url)
    host = parsed.hostname
    port = parsed.port or 554
    if not host:
        return False, f"Invalid RTSP URL: {rtsp_url}"
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True, ""
    except OSError as exc:
        return False, f"Cannot reach {host}:{port} ({exc})"


class AutoReconnectRTSP:
    """Thread-safe RTSP camera reader with fast pre-check, TCP/UDP fallback, and auto-reconnect."""

    def __init__(self, rtsp_url: str, reconnect_interval_s: float = 1.5, probe_timeout_s: float = 0.8) -> None:
        self.rtsp_url = rtsp_url
        self.reconnect_interval_s = reconnect_interval_s
        self.probe_timeout_s = probe_timeout_s

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0
        self._last_delivered_seq: int = -1
        self._connected: bool = False
        self._status: str = "Starting RTSP reader..."
        self._transport_idx: int = 0
        self._transports = ("tcp", "udp")
        self._preferred_transport: str | None = None
        self._fps: float = 25.0
        self._size: tuple[int, int] = (640, 360)
        self._thread: threading.Thread | None = None

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    @property
    def size(self) -> tuple[int, int]:
        with self._lock:
            return self._size

    def start(self) -> "AutoReconnectRTSP":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="rtsp-reader", daemon=True)
        self._thread.start()
        return self

    def read_latest(self) -> tuple[bool, np.ndarray | None, float]:
        """Return (is_new_frame, frame_copy, monotonic_ts)."""
        with self._lock:
            if self._latest_frame is None or self._latest_seq == self._last_delivered_seq:
                return False, None, self._latest_ts
            self._last_delivered_seq = self._latest_seq
            return True, self._latest_frame.copy(), self._latest_ts

    def _set_status(self, connected: bool, msg: str) -> None:
        with self._lock:
            self._connected = connected
            self._status = msg

    def _open_capture(self, transport: str) -> cv2.VideoCapture:
        # Low-latency FFmpeg options with socket timeout (microseconds)
        extra = "|max_delay;500000|reorder_queue_size;0" if transport == "udp" else ""
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{transport}|fflags;nobuffer|flags;low_delay|stimeout;5000000{extra}"
        )
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self) -> None:
        while not self._stop.is_set():
            reachable, err = _probe_rtsp_host(self.rtsp_url, timeout_s=self.probe_timeout_s)
            if not reachable:
                self._set_status(False, f"Waiting for car WiFi... ({err})")
                self._stop.wait(self.reconnect_interval_s)
                continue

            if self._preferred_transport is not None:
                transport = self._preferred_transport
            else:
                transport = self._transports[self._transport_idx % len(self._transports)]
                self._transport_idx += 1
            self._set_status(False, f"Connecting RTSP ({transport.upper()})...")

            cap = self._open_capture(transport)
            if not cap.isOpened():
                cap.release()
                if self._preferred_transport == transport:
                    self._preferred_transport = None
                self._set_status(False, f"RTSP open failed ({transport.upper()}), retrying...")
                self._stop.wait(self.reconnect_interval_s)
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps and fps > 1.0:
                with self._lock:
                    self._fps = float(fps)

            fail_streak = 0
            got_any_frame = False
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    fail_streak += 1
                    # Switch transport quickly if no frame arrives; tolerate brief WiFi jitter once live
                    limit = 10 if not got_any_frame else 45
                    if fail_streak >= limit:
                        if not got_any_frame and self._preferred_transport == transport:
                            self._preferred_transport = None
                        self._set_status(False, f"Stream lost ({transport.upper()}), reconnecting...")
                        break
                    time.sleep(0.02)
                    continue

                fail_streak = 0
                if not got_any_frame:
                    got_any_frame = True
                    self._preferred_transport = transport
                    h, w = frame.shape[:2]
                    with self._lock:
                        self._size = (w, h)
                now = time.monotonic()
                with self._lock:
                    self._latest_frame = frame
                    self._latest_ts = now
                    self._latest_seq += 1
                    self._connected = True
                    self._status = f"Live ({transport.upper()}) {frame.shape[1]}x{frame.shape[0]}"

            cap.release()
            if not self._stop.is_set():
                self._stop.wait(0.3)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
