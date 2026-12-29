# אסטרטגיית בדיקות (Testing Strategy)

הבדיקות במערכת בנויות בארבע שכבות, מהמהיר והמבודד ועד להרצה חיה על המסלול:

1. **בדיקות יחידה אוטומטיות (`src/test_lane_controller.py`)**
   - מריצים `python src/test_lane_controller.py` (9 בדיקות אוטומטיות).
   - מוודאות: סינון פיקסלים מחוץ ל-ROI/רצפה אפורה, מניעת קפיצה לקצה כש-`left_margin == 0` בלי `DASH`, שמירה על פניות מתונות, התאוששות מתקלות `BOUNDARY`/`LOST`/`OFF_TRACK` קצרות, גיבוי `SOLID`, פנייה מוקדמת בעיקול חד, והאטה באי-ודאות.

2. **בדיקות סימולציה (`src/sim_fpv.py`)**
   - מריצים `python src/sim_fpv.py` לבדיקת לולאת הבקרה הסגורה, קצב הפקת הווידאו (`raw` + `overlay`) וקובץ ה-CSV (`time,frame,wheel,speed`).

3. **בדיקות Replay על וידאו אמיתי (`src/video_runner.py`)**
   - מריצים `python src/video_runner.py data/4.mp4 check_4 --car configs/my_car.json --no-show`.
   - בודקים חזותית על ה-Overlay שהקו הירוק נשאר בתוך הגבולות הרציפים (אדום), שהמקווקו מזוהה בתכלת/מג'נטה, וש-`Wheel`/`Speed` תואמים את הפנייה.

4. **בדיקת קבלה חיה על הרכב (`src/calibrate_car.py` + `src/live_runner.py`)**
   - כיול באוויר (`calibrate_car.py`) לאימות `steering_invert`, `throttle_forward_min` והיפוך מצלמה.
   - הרצה שמרנית על הרצפה (`--conservative`) לפני מעבר למהירות מלאה, תוך שמירת `raw.mp4`, `overlay.mp4` ו-`.csv` לכל מקצה.
