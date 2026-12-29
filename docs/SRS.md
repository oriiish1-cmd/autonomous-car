# SRS — Software Requirements Specification

## 1. Purpose & Scope
The system provides real-time autonomous control for an FPV mini RC car, supporting execution on a 2D simulation, recorded FPV videos, and the physical RC car.
- **Track independence**: Control decisions are computed purely from the current video frame without memorizing or mapping a specific track layout.
- **No reverse**: Autonomous mode outputs forward speed (`> 0`) or stop (`0`) only.

## 2. Users & Operating Environment
- **Users**: Students, teaching assistants, and evaluators during live class demos.
- **Environment**: PC running Python 3.8+, `opencv-python`, `numpy`, connected via WiFi/RTSP/UDP to the RC car (or reading local video/simulation).

## 3. Functional Requirements
- **FR-1 (Video Input)**: Read frames from RTSP or video files with minimal buffering (`CAP_PROP_BUFFERSIZE=1`, latest-frame reader) to avoid stale latency.
- **FR-2 (Control Computation)**: Compute lane centerline, curvature, and boundary margins in real time and output `Wheel` (`0..100%`, `50%` = straight) and `Speed` (`0..100%`).
- **FR-3 (Overlay)**: Render the detected road corridor, solid/dashed line classification, target centerline, and `Wheel`/`Speed` telemetry onto the video frame.
- **FR-4 (Vehicle Actuation)**: Transmit UDP commands (16-byte binary packet with XOR checksum) with a continuous 20 Hz heartbeat and repeated stop+center packets on exit or safety trigger.
- **FR-5 (Run Recording)**: Save the original raw video, overlay video, and CSV log (`time,frame,wheel,speed,...`) at the source frame rate (see `final result/`).

## 4. Non-Functional Requirements
- **NFR-1 (Performance)**: Real-time processing without frame-queue buildup.
- **NFR-2 (Reliability & Safety)**: Continuous heartbeat, bounded steering/speed outputs, automatic safety stop on prolonged `LOST`/`OFF_TRACK`/`BLOCKED`, and clean shutdown on `Ctrl+C`/`Q`/`ESC`.
- **NFR-3 (Simplicity — KISS)**: Modular Python codebase and JSON car profiles (`configs/`) easy to calibrate and explain.
- **NFR-4 (Track Goal)**: Complete at least one full loop in under 60 seconds without crossing solid black boundary lines.

## 5. Risks & Mitigations
- **Hardware/firmware differences across cars**: Solved via `configs/*.json` profiles and `src/calibrate_car.py`.
- **Lighting, shadows, and grey-floor reflections**: Solved via adaptive thresholding, HSV saturation/brightness filtering, `MORPH_OPEN`, and ROI trapezoid masking.
- **UDP packet loss / WiFi drop**: Mitigated by 20 Hz heartbeat and repeated `stop_vehicle()` packets.
