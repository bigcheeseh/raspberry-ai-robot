import cv2
import mediapipe as mp
import numpy as np
from picamera2 import Picamera2
from base_servo import BaseServo

# ---------------------------------------------------------------------------
# Настройки наведения
# ---------------------------------------------------------------------------
GAIN_PAN  = 0.34   # FOV 62° / 180°
GAIN_TILT = 0.27   # FOV 49° / 180°
INV_PAN   = -1     # меняй на +1 если серво уезжает в противоположную сторону
INV_TILT  = +1
DEADZONE  = 0.04   # игнорировать микро-дрожание в центре

FRAME_W, FRAME_H = 640, 480
CENTER_X, CENTER_Y = FRAME_W // 2, FRAME_H // 2

# ---------------------------------------------------------------------------
# MediaPipe — детектор лиц (быстрый, работает на CPU)
# ---------------------------------------------------------------------------
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(
    model_selection=1,        # 0 = до 2м, 1 = до 5м
    min_detection_confidence=0.5
)

# ---------------------------------------------------------------------------
# OpenCV — детектор животных (кошки через Haar)
# Запускаем реже чем face, так как медленнее
# ---------------------------------------------------------------------------
cat_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
)

# ---------------------------------------------------------------------------
# Камера
# ---------------------------------------------------------------------------
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"format": "XRGB8888", "size": (FRAME_W, FRAME_H)}
)
picam2.configure(config)
picam2.start()

# ---------------------------------------------------------------------------
# Серво
# ---------------------------------------------------------------------------
pan_servo  = BaseServo(pin=13, initial_pos=0.0, alpha=0.35)
tilt_servo = BaseServo(pin=12, initial_pos=0.0, alpha=0.35)

# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def move_to(cx, cy):
    """Повернуть камеру к точке (cx, cy) в пикселях."""
    err_x = (cx - CENTER_X) / CENTER_X
    err_y = (cy - CENTER_Y) / CENTER_Y

    if abs(err_x) > DEADZONE:
        pan_servo.set_position(pan_servo.current_pos + INV_PAN * err_x * GAIN_PAN)

    if abs(err_y) > DEADZONE:
        tilt_servo.set_position(tilt_servo.current_pos + INV_TILT * err_y * GAIN_TILT)


def detect_faces(rgb_frame):
    """
    Возвращает список (cx, cy, area) для каждого найденного лица.
    MediaPipe отдаёт нормализованные координаты → переводим в пиксели.
    """
    results = face_detector.process(rgb_frame)
    faces = []
    if results.detections:
        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            x = int(bb.xmin * FRAME_W)
            y = int(bb.ymin * FRAME_H)
            w = int(bb.width  * FRAME_W)
            h = int(bb.height * FRAME_H)
            faces.append((x + w // 2, y + h // 2, w * h))
    return faces


def detect_animals(gray_frame):
    """
    Возвращает список (cx, cy, area) для кошек/котов.
    Haar медленнее — вызываем раз в несколько кадров.
    """
    animals = []
    cats = cat_cascade.detectMultiScale(
        gray_frame, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
    )
    for (x, y, w, h) in (cats if len(cats) > 0 else []):
        animals.append((x + w // 2, y + h // 2, w * h))
    return animals


# ---------------------------------------------------------------------------
# Главный цикл
# ---------------------------------------------------------------------------
ANIMAL_EVERY_N = 5   # проверять животных каждые N кадров (экономия CPU)
frame_count = 0

print("--- Слежение запущено (MediaPipe + животные) ---")
print("Ctrl+C для остановки")

try:
    while True:
        frame = picam2.capture_array()
        frame_count += 1

        # MediaPipe требует RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)

        # --- Приоритет 1: Лица (каждый кадр) ---
        faces = detect_faces(rgb)

        if faces:
            # Ближайшее = самое большое по площади bbox
            cx, cy, area = max(faces, key=lambda f: f[2])
            move_to(cx, cy)
            print(f"[FACE]   cx={cx:3d} cy={cy:3d} area={area}")
            continue  # лицо найдено — животных не ищем в этом кадре

        # --- Приоритет 2: Животные (раз в ANIMAL_EVERY_N кадров) ---
        if frame_count % ANIMAL_EVERY_N == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
            animals = detect_animals(gray)

            if animals:
                cx, cy, area = max(animals, key=lambda a: a[2])
                move_to(cx, cy)
                print(f"[ANIMAL] cx={cx:3d} cy={cy:3d} area={area}")

except KeyboardInterrupt:
    print("\nОстановка...")
finally:
    picam2.stop()
    pan_servo.release()
    tilt_servo.release()
    face_detector.close()