# פרופילי רכב (`configs/`)

כל רכב של מישהו אחר מקבל קובץ JSON משלו — בלי לגעת בקוד הבקרה!

## החלפת רכב ב-3 שלבים

1. **התחבר ל-WiFi של הרכב** וודא שכתובת ה-RTSP נפתחת (למשל ב-VLC).
2. **הרץ כיול ובדיקה ידנית** (כשהרכב מורם באוויר!):
   ```bash
   python src/calibrate_car.py --car configs/default_fpv.json --save configs/friend_car.json
   ```
   אם לרכב יש IP / פורט / RTSP אחרים:
   ```bash
   python src/calibrate_car.py --car configs/default_fpv.json --ip 192.168.1.1 --port 23458 --rtsp rtsp://192.168.1.1/live/ch00_1 --save configs/friend_car.json
   ```
   לחץ `I` להיפוך היגוי, `[` / `]` לתיקון יישור (`trim`), `T` להיפוך כיוון מנוע, `-` / `=` למציאת סף ההתחלה (`throttle_forward_min`), `F`/`V`/`R` להיפוך מצלמה, ו-`S` לשמירה!
3. **הרץ נסיעה אוטונומית עם הפרופיל של הרכב:**
   ```bash
   # בדיקה ראשונה על הרצפה (עם מגבלת מהירות):
   python src/live_runner.py --car configs/friend_car.json --max-speed 35 --run-name test1

   # לאחר שהכל מכויל (ריצת 4 הקפות בדקה):
   python src/live_runner.py --car configs/friend_car.json --run-name race1
   ```

## מה ניתן להתאים לכל רכב בלי לשנות קוד
- `network`: `car_ip`, `control_port`, `rtsp_url`
- `protocol`: `type` (`binary16`/`json`/`csv`), `base_packet_hex`, היסט בייטים (`steering_offset`, `throttle_offset`, `checksum_offset`, `checksum_input_offsets`), `heartbeat_interval_s`, `stop_repeats`
- `control`: `steering_center`, `steering_min`, `steering_max`, `steering_trim`, `steering_invert`, `throttle_stop`, `throttle_forward_min`, `throttle_forward_max`, `throttle_invert`
- `camera`: `flip_h`, `flip_v`, `rotate_deg`
- `vision`: כיוונון `roi_top`, `kp`, `kd`, `base_speed`, `min_speed`, `max_speed` וכו'
