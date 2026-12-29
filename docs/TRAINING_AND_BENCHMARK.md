# Training Mechanism & Benchmark

## 1. Training & Tuning Mechanism
The system uses a deterministic computer-vision controller (`VisionLaneController` in `src/lane_controller.py`) parameterized by JSON profiles (`configs/`). Tuning follows a 4-stage loop:
1. **Stage 1 — Simulation (`src/sim_fpv.py`)**: Tune lookahead weights (`roi_top`, `near_weight`, `mid_weight`, `far_weight`) and steering gains (`kp`, `kd`, `smoothing`, `max_wheel_step`) on S-bends and U-turns.
2. **Stage 2 — Recorded Video Replay (`src/video_runner.py`)**: Validate `SOLID` vs. `DASH` classification, grey-floor rejection, and `center_x` stability on real FPV recordings (`data/4.mp4` and captured runs).
3. **Stage 3 — Conservative Live Run (`src/live_runner.py --conservative`)**: Test on the physical track with capped speed (`max_speed_cap = 32%`) while recording `raw.mp4`, `overlay.mp4`, and `.csv`.
4. **Stage 4 — Race Tuning (`configs/my_car.json`)**: Gradually raise `base_speed` and `max_speed` based on measured lap times and corner stability.

## 2. Benchmark Metrics
Every simulation, video replay, and live run is evaluated on:
- **Lane Detection Continuity (`lane_ok %`)**: Percentage of frames with valid corridor tracking inside solid boundaries.
- **Lap Time**: Pass threshold — 1 full loop in under 60 seconds; race target — up to 4 laps per minute (~15 s/lap).
- **Steering Stability**: Minimal `5%`/`95%` edge lockups and smooth corner transitions without zigzagging.
- **Safety Compliance**: Automatic `speed = 0` + `stop_vehicle()` on prolonged `LOST`/`OFF_TRACK` or `BLOCKED`.
