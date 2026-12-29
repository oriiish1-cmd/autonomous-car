# Optimal Simulation Design & Relation to the Physical RC Car

## 1. Simulation Choice
We built a lightweight Python + OpenCV + NumPy FPV simulator (`src/sim_fpv.py`):
- Draws closed tracks with straights, S-bends, and sharp U-turns (solid black borders + dashed centerline on a white board over a grey floor).
- Projects a low-angle forward FPV camera view matching the physical car's mounted camera perspective.
- Produces the exact same artifacts as a live race: raw video, overlay video, and CSV (`time,frame,wheel,speed`).

## 2. Motion & Control Model
- **Vehicle state**: `(x, y, heading)` updated per step from `DriveCommand(wheel, speed)`.
- **No reverse**: `speed` in `0..100%` (`0` = stop).
- **Steering**: `wheel` in `0..100%` (`50%` = straight), mapped to raw car bytes only at the UDP boundary (`src/car_profile.py`).
- **Closed-loop controller**: `VisionLaneController` (`src/lane_controller.py`) operates identically on simulated FPV frames and real camera frames.

## 3. Relation to the Physical Car
- **Adapter separation**: The same `DriveCommand(wheel, speed)` interface drives both `sim_fpv.py` and `UdpCommandSender` (`src/udp_sender.py`).
- **Hardware calibration (`src/calibrate_car.py`)**:
  1. Verify RTSP video feed and UDP IP/port.
  2. Verify `steering_invert`, `steering_trim`, and `throttle_forward_min` with wheels off the ground.
  3. Save calibration to a JSON profile (`configs/my_car.json`) without modifying control logic.
- **Safety**: 20 Hz UDP heartbeat and repeated `stop_vehicle()` packets on exit or prolonged track loss.

## 4. Known Simulation Limitations
- Does not model tire slip, carpet/floor friction changes, or 3D obstacles under tables.
- Therefore, simulation is used for rapid tuning and regression checks, followed by recorded-video replay and conservative live floor tests.
