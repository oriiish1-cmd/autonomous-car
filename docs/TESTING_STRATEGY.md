# Testing Strategy

Verification is organized into four progressive layers, from fast isolated checks to full live track acceptance:

1. **Automated Unit Tests (`src/test_lane_controller.py`)**
   - Run `python src/test_lane_controller.py` (9 automated tests).
   - Verifies: rejection of off-board pixels outside the ROI trapezoid, no edge lockup when `left_margin == 0` without `DASH`, gentle-turn responsiveness, `BOUNDARY`/`LOST`/`OFF_TRACK` safety stops and clean wheel sync (`50.0`), `SOLID` backup, early sharp turn-in, uncertainty slowdown, and brief sharp-turn drop recovery.

2. **Simulation Tests (`src/sim_fpv.py`)**
   - Run `python src/sim_fpv.py` to verify closed-loop steering, `raw`/`overlay` video generation, and CSV output (`time,frame,wheel,speed`).

3. **Recorded Video Replay (`src/video_runner.py`)**
   - Run `python src/video_runner.py data/4.mp4 check_4 --car configs/my_car.json --no-show`.
   - Visually inspect the overlay to confirm the green road mask stays inside solid red borders, dashed segments are tracked in cyan/magenta, and `Wheel`/`Speed` match the road curvature.

4. **Live Vehicle Acceptance (`src/calibrate_car.py` + `src/live_runner.py`)**
   - Air-calibration (`calibrate_car.py`) to confirm `steering_invert`, `throttle_forward_min`, and camera orientation.
   - Floor test with `--conservative` before full-speed runs, archiving `raw.mp4`, `overlay.mp4`, and `.csv` (see `final result/` and `assets/autonomous-car_demo.mp4`).
