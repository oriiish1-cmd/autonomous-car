# Car Profiles (`configs/`)

Each RC car gets its own JSON profile — no changes to the control code required.

Included profiles:
- `default_fpv.json` — Default Tech FPV WiFi Car profile (`binary16` UDP protocol).
- `my_car.json` — Active calibrated car profile (`roi_top=0.50`, `use_dash_tracking=true`).
- `conservative_test.json` — Speed-capped (`max_speed_cap=32%`) profile for safe initial track testing.

## Switching to a New Car in 3 Steps

1. **Connect to the car's WiFi** and verify the RTSP stream opens (e.g., in VLC).
2. **Run interactive calibration** (with the wheels off the ground!):
   ```bash
   python src/calibrate_car.py --car configs/default_fpv.json --save configs/friend_car.json
   ```
   If the car uses a different IP, port, or RTSP URL:
   ```bash
   python src/calibrate_car.py --car configs/default_fpv.json --ip 192.168.1.1 --port 23458 --rtsp rtsp://192.168.1.1/live/ch00_1 --save configs/friend_car.json
   ```
   Press `I` to invert steering, `[` / `]` to adjust trim, `T` to invert throttle, `-` / `=` to find `throttle_forward_min`, `F`/`V`/`R` to flip/rotate the camera, and `S` (or `K`) to save.
3. **Run autonomous driving with the saved profile:**
   ```bash
   # Initial floor test (conservative speed cap):
   python src/live_runner.py --car configs/friend_car.json --conservative --run-name test1

   # Full race run:
   python src/live_runner.py --car configs/friend_car.json --run-name race1
   ```

## Configurable Parameters (JSON)
- `network`: `car_ip`, `control_port`, `rtsp_url`
- `protocol`: `type` (`binary16`/`json`/`csv`), `base_packet_hex`, byte offsets (`steering_offset`, `throttle_offset`, `checksum_offset`, `checksum_input_offsets`), `heartbeat_interval_s`, `stop_repeats`
- `control`: `steering_center`, `steering_min`, `steering_max`, `steering_trim`, `steering_invert`, `throttle_stop`, `throttle_forward_min`, `throttle_forward_max`, `throttle_invert`, `max_speed_cap`
- `camera`: `flip_h`, `flip_v`, `rotate_deg`
- `vision`: `roi_top`, `kp`, `kd`, `base_speed`, `min_speed`, `max_speed`, `use_dash_tracking`, etc.
