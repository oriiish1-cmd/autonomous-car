# autonomous-car (Ex4: The Amazing Race)

Real-time autonomous control system for an FPV mini RC car.
The system reads a live or recorded FPV video stream (RTSP from the car, recorded video, or the 2D FPV simulator), computes the lane center while staying strictly inside solid black boundary lines (and tracking the dashed centerline), and sends steering and speed commands (`Wheel`, `Speed`, no reverse) over UDP using the 16-byte binary protocol (with XOR checksum).

## Problem & Scope
- **Goal**: Complete a full autonomous loop on a closed track without crossing solid black boundary lines (minimum requirement: 1 full loop in under 60 seconds; race goal: maximize laps per minute, up to 4 laps/min).
- **Principles**: No human-in-the-loop during autonomous driving, no reverse in autonomous mode, track-independent frame-by-frame control, and quick multi-car switching via JSON profiles (`configs/`).

## Project Structure
- `src/` — Core system code:
  - `lane_controller.py` — Lane controller (`VisionLaneController`): bottom-up causal segmentation, `SOLID` vs. `DASH` classification, progressive steering, pre-corner braking, and safety guards.
  - `live_runner.py` — Live autonomous runner on the physical car, recording `raw.mp4`, `overlay.mp4`, and `.csv`.
  - `video_runner.py` — Offline runner and overlay renderer for recorded videos (e.g., `data/4.mp4`).
  - `sim_fpv.py` — 2D FPV simulator producing matching raw video, overlay video, and CSV logs.
  - `udp_sender.py` — UDP command sender (`binary16` / `json` / `csv`) with 20 Hz heartbeat and safe stop.
  - `car_profile.py` — Car profile loader/saver, binary packet builder, and steering/throttle/camera mapping.
  - `calibrate_car.py` — Interactive calibration tool for any new car (wheels off the ground).
  - `rtsp_stream.py` — Auto-reconnecting RTSP reader keeping only the latest frame.
  - `test_lane_controller.py` — Automated unit tests for the lane controller.
- `configs/` — Vehicle JSON profiles (`default_fpv.json`, `my_car.json`, `conservative_test.json`, and [configs/README.md](configs/README.md)).
- `data/` — Reference test video (`4.mp4`).
- `assets/` — Recorded class demo video ([autonomous-car_demo.mp4](assets/autonomous-car_demo.mp4)).
- `final result/` — Final full-lap autonomous run outputs:
  - [full_loop_________.csv](final%20result/full_loop_________.csv)
  - [full_loop__________raw.mp4](final%20result/full_loop__________raw.mp4)
  - [full_loop__________overlay.mp4](final%20result/full_loop__________overlay.mp4)
- `docs/` — Assignment documentation:
  - [SRS.md](docs/SRS.md) — Software Requirements Specification
  - [SIMULATIONS_REVIEW.md](docs/SIMULATIONS_REVIEW.md) — Short technical review of related simulations
  - [SIMULATION_DESIGN.md](docs/SIMULATION_DESIGN.md) — Optimal simulation design and relation to the physical RC car
  - [TRAINING_AND_BENCHMARK.md](docs/TRAINING_AND_BENCHMARK.md) — Training mechanism and benchmark
  - [TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) — Testing strategy
  - [RESULTS.md](docs/RESULTS.md) — Conclusion and framework results

## Installation & Quick Start
```bash
pip install opencv-python numpy
```

1. **Run unit tests**:
   ```bash
   python src/test_lane_controller.py
   ```
2. **Run the 2D FPV simulation**:
   ```bash
   python src/sim_fpv.py
   ```
3. **Run on a recorded video (with overlay)**:
   ```bash
   python src/video_runner.py data/4.mp4 check_4 --car configs/my_car.json
   ```
4. **Calibrate and run live on the RC car**:
   ```bash
   python src/calibrate_car.py --car configs/default_fpv.json --save configs/my_car.json
   python src/live_runner.py --car configs/my_car.json --conservative --run-name full_loop
   ```
