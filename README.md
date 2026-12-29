# autonomous-car (Ex4: The Amazing Race)

מערכת בקרה אוטונומית בזמן אמת למיני-מכונית RC עם מצלמת FPV.
המערכת קוראת זרם וידאו בזמן אמת (RTSP מהרכב, וידאו מוקלט או סימולטור FPV), מחשבת את מרכז הנתיב תוך שמירה על גבולות הקווים הרציפים השחורים (ומעקב אחרי הקו המקווקו), ושולחת פקודות היגוי ומהירות (`Wheel`, `Speed` ללא רוורס) ב-UDP בפרוטוקול 16 בתים (עם XOR checksum).

## מטרה והיקף (Problem & Scope)
- **היעד**: הקפה אוטונומית מלאה של מסלול סגור ללא יציאה מהקווים השחורים הרציפים (מינימום הקפה אחת מתחת ל-60 שניות; יעד מרוץ: מקסימום הקפות בדקה, עד 4 הקפות).
- **עקרונות**: ללא התערבות אדם בזמן נסיעה (No human-in-the-loop), ללא רוורס במצב אוטונומי, אי-תלות במסלול קבוע, ותמיכה בהחלפת רכב מהירה דרך פרופילי JSON (`configs/`).

## מבנה הפרויקט
- `src/` — קוד המערכת:
  - `lane_controller.py` — בקר הנתיב (`VisionLaneController`): סגמנטציה סיבתית, סיווג `SOLID` מול `DASH`, בקרת היגוי פרוגרסיבית, האטה מוקדמת בסיבובים והגנות בטיחות.
  - `live_runner.py` — הרצה אוטונומית חיה על הרכב עם תיעוד `raw.mp4`, `overlay.mp4` ו-`.csv`.
  - `video_runner.py` — הרצה וציור Overlay על קובץ וידאו מוקלט (למשל `data/4.mp4`).
  - `sim_fpv.py` — סימולטור FPV דו-ממדי המייצר וידאו ולוג תואמים לרכב.
  - `udp_sender.py` — שולח UDP (`binary16` / `json` / `csv`) עם `heartbeat` ב-20Hz ועצירה בטוחה.
  - `car_profile.py` — טעינה/שמירה של פרופילי רכב ומיפוי היגוי/מצערת/מצלמה.
  - `calibrate_car.py` — כלי אינטראקטיבי לכיול רכב חדש באוויר.
  - `rtsp_stream.py` — קליטת וידאו RTSP עם חיבור מחדש אוטומטי ושמירה על הפריים העדכני.
  - `test_lane_controller.py` — בדיקות יחידה לבקר הנתיב.
- `configs/` — פרופילי רכב (`default_fpv.json`, `my_car.json`, `conservative_test.json`, והנחיות ב-[configs/README.md](configs/README.md)).
- `data/` — סרטון ייחוס לבדיקות (`4.mp4`).
- `docs/` — מסמכי המטלה:
  - [SRS.md](docs/SRS.md) — מפרט דרישות תוכנה
  - [SIMULATIONS_REVIEW.md](docs/SIMULATIONS_REVIEW.md) — סקירה טכנית של סימולציות קיימות
  - [SIMULATION_DESIGN.md](docs/SIMULATION_DESIGN.md) — תכנון הסימולציה האופטימלית והקשר לרכב הפיזי
  - [TRAINING_AND_BENCHMARK.md](docs/TRAINING_AND_BENCHMARK.md) — מנגנון אימון ובנצ'מרק
  - [TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) — אסטרטגיית בדיקות
  - [RESULTS.md](docs/RESULTS.md) — סיכום ותוצאות המסגרת (כולל ריצת `full_loop_________`)

## התקנה והרצה מהירה
```bash
pip install opencv-python numpy
```

1. **בדיקות יחידה**:
   ```bash
   python src/test_lane_controller.py
   ```
2. **הרצת סימולציה**:
   ```bash
   python src/sim_fpv.py
   ```
3. **בדיקה על וידאו מוקלט (עם Overlay)**:
   ```bash
   python src/video_runner.py data/4.mp4 check_4 --car configs/my_car.json
   ```
4. **כיול והרצה חיה על הרכב**:
   ```bash
   python src/calibrate_car.py --car configs/default_fpv.json --save configs/my_car.json
   python src/live_runner.py --car configs/my_car.json --conservative --run-name full_loop
   ```
