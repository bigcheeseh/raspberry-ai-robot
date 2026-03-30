import cv2
import numpy as np
import sys
import time
from pathlib import Path
from picamera2 import Picamera2
from ultralytics import YOLO

# Добавляем путь к родительской директории
script_dir = Path(__file__).resolve().parent
sys.path.append(str(script_dir.parent))

try:
    from base_servo import BaseServo
except ImportError:
    print("Ошибка: Не удалось найти base_servo.py.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------
FRAME_W, FRAME_H = 640, 480
CENTER_X, CENTER_Y = FRAME_W // 2, FRAME_H // 2

# Порог уверенности. 0.25 позволит ловить "части" тела (плечо, голову)
CONF_THRESHOLD = 0.3 
# Через сколько секунд без цели начинать поиск
SEARCH_TIMEOUT = 5.0
# Скорость сканирования (шаг серво)
SCAN_STEP = 0.04 

DEADZONE = 0.1
INV_PAN = -1 
# ---------------------------------------------------------------------------
# Инициализация
# ---------------------------------------------------------------------------
TARGET_CLASSES = [0, 15, 16] 
model = YOLO('yolo11n.pt') 

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"format": "XRGB8888", "size": (FRAME_W, FRAME_H)}
)
picam2.configure(config)
picam2.start()

pan_servo = BaseServo(pin=13, initial_pos=0.0, step=0.12)
tilt_servo = BaseServo(pin=12, initial_pos=0.0, step=0.12)
search_direction = 1
# Глобальные переменные для поиска
last_seen_time = time.time()

def move_to(cx, cy):
    """Наведение на цель."""
    err_x = (cx - CENTER_X) / FRAME_W
    if abs(err_x) > DEADZONE:
        # Используем твою логику (она быстрее)
        print("err_x", err_x)
        # new_pan = pan_servo.current_pos + (INV_PAN * err_x)
        if(err_x < 0):
            pan_servo.increment()
        else:
            pan_servo.decrement()

def search_mode():
    """Логика патрулирования, если никого нет."""
    global search_direction
    global SEARCH_TIMEOUT
    current = pan_servo.current_pos
    if(current <= -0.98):
        search_direction = -1
        SEARCH_TIMEOUT += SEARCH_TIMEOUT
    if(current >= 0.98):
        search_direction = 1
    
    # Разворот в крайних точках
    if(search_direction == -1):
        pan_servo.increment()
    else:
        pan_servo.decrement()

    # time.sleep(0.5) # Небольшая задержка для плавности поиска
    print("--- Слежение + Поиск запущены ---")

try:
    while True:
        frame = picam2.capture_array()
        img = frame[:, :, :3]

        # Предикт с пониженным conf для детекции частей тела
        results = model.predict(img, conf=CONF_THRESHOLD, classes=TARGET_CLASSES, verbose=False)

        best_target = None
        max_area = 0

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    best_target = (int(x1 + (x2-x1)/2), int(y1 + (y2-y1)/2), model.names[int(box.cls[0])])

        # if time.time() - last_seen_time > SEARCH_TIMEOUT:
        #     search_mode()
        
        if best_target:
            cx, cy, label = best_target
            move_to(cx, cy)
            last_seen_time = time.time() # Обновляем время последнего обнаружения
            print(f"[{label.upper()}] Наведен на {cx}, {cy}")
            SEARCH_TIMEOUT = 5.0
            # Уменьшил sleep, чтобы не было дерготни при детекции
            # time.sleep(0.5) 
        else:
            # Если прошло больше SEARCH_TIMEOUT сек — ищем
            if time.time() - last_seen_time > SEARCH_TIMEOUT:
                search_mode()
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nОстановка...")
finally:
    picam2.stop()
    pan_servo.release()
    tilt_servo.release()