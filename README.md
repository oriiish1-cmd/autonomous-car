# autonomous-car

מערכת בקרה אוטונומית בזמן אמת למיני-מכונית RC עם מצלמת FPV.
מבוססת על פרוטוקול ה-UDP הבינארי (16 בתים + XOR checksum) וזרם ה-RTSP של הרכב, ותומכת בעבודה קלה עם **רכב שונה בכל פעם** באמצעות קובצי פרופיל JSON (`configs/`).

## היעד
- השלמת **4 הקפות בדקה** (כ-15 שניות להקפה) מבלי לצאת מהקווים הרציפים השחורים (מותר לחצות את הקווים המקווקוים).
- ללא רוורס במצב אוטונומי וללא שינון מסלול מראש.

## מבנה הפרויקט
- `configs/default_fpv.json` — פרופיל רכב ברירת מחדל (IP, פורט, RTSP, פקטת 16 בתים, כיול היגוי/מצערת/מצלמה, פרמטרי בקרה).
- `configs/README.md` — מדריך קצר להחלפת רכב וכיול.
- `src/car_profile.py` — טעינה/שמירה של פרופילי רכב, בניית פקטות בינאריות ומיפוי היגוי/מהירות/מצלמה.
- `src/udp_sender.py` — שליחת פקודות UDP (תומך ב-`binary16`, `json`, `csv`) עם `heartbeat` ב-20Hz ועצירה בטוחה (10 פקטות עצירה ומרכוז ביציאה).
- `src/lane_controller.py` — בקר נתיב מבוסס סגמנטציה סיבתית מלמטה למעלה (נחסם בקווים רציפים שחורים, חוצה קווים מקווקוים, מתאים עצמו לתאורה משתנה, 3 שורות Lookahead + האטה מוקדמת בסיבובים).
- `src/calibrate_car.py` — כלי אינטראקטיבי לכיול ובדיקה ידנית של כל רכב חדש (כיוון היגוי, Trim, סף מנוע, היפוך מצלמה ושמירה ל-JSON).
- `src/live_runner.py` — הרצה אוטונומית חיה על הרכב עם הקלטת וידאו + Overlay + CSV.
- `src/video_runner.py` — הרצה ובדיקה על וידאו מוקלט (למשל `data/4.mp4`).
- `src/sim_fpv.py` — סימולטור FPV דו-ממדי לבדיקה מהירה.

## התקנה
```bash
pip install opencv-python numpy
```

## הרצה — מעבר לרכב חדש (ב-3 צעדים)
1. **כיול ובדיקה ידנית** (כשהגלגלים באוויר!):
   ```bash
   python src/calibrate_car.py --car configs/default_fpv.json --save configs/my_car.json
   ```
   (ניתן להוסיף `--ip ... --port ... --rtsp ...` לרכב עם כתובת רשת שונה.)
2. **בדיקה ראשונה על הרצפה עם מגבלת מהירות:**
   ```bash
   python src/live_runner.py --car configs/my_car.json --max-speed 35 --run-name test1
   ```
3. **ריצת אמת (4 הקפות בדקה):**
   ```bash
   python src/live_runner.py --car configs/my_car.json --run-name race1
   ```

## בדיקה על וידאו מוקלט (ללא רכב)
```bash
python src/video_runner.py data/4.mp4 improved_4
```
