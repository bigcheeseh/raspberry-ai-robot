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
CONF_FACE = 0.5
# Через сколько секунд без цели начинать поиск
SEARCH_TIMEOUT = 5.0
# Скорость сканирования (шаг серво)
SCAN_STEP = 0.04 

DEADZONE = 0.2
FACE_DEADZONE = 0.2
INV_PAN = -1 
# ---------------------------------------------------------------------------
# Инициализация
# ---------------------------------------------------------------------------
TARGET_CLASSES = [0, 15, 16] 
model = YOLO('yolo11n.pt') 
model_face = YOLO('yolov8n-face.pt')

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"format": "XRGB8888", "size": (FRAME_W, FRAME_H)}
)
picam2.configure(config)
picam2.start()

pan_servo = BaseServo(pin=13, initial_pos=0.0, step=0.15)
tilt_servo = BaseServo(pin=12, initial_pos=0.0, step=0.15)
search_direction = 1
# Глобальные переменные для поиска
last_seen_time = time.time()

def move_to(cx, cy):
    if cx == None:
        return
    
    err_x = (cx - CENTER_X) / FRAME_W
    if abs(err_x) > DEADZONE:
        # Используем твою логику (она быстрее)
        if(err_x < 0):
            pan_servo.increment()
        else:
            pan_servo.decrement()
            
    if cy == None:
        return
    
    err_y = (cy - CENTER_Y) / FRAME_H
    if abs(err_y) > FACE_DEADZONE:
        if(err_y < 0):
            tilt_servo.increment()
        else:
            tilt_servo.decrement()


def search_mode():
    """Логика патрулирования, если никого нет."""
    global SEARCH_TIMEOUT
    tilt_servo_pos = tilt_servo.current_pos
    if(tilt_servo_pos != 0):
        tilt_servo.set_position(0)

    global search_direction
    pan_servo_pos = pan_servo.current_pos
    if(pan_servo_pos <= -0.98):
        search_direction = -1
        # Плохая идея: таймаут будет расти бесконечно. Лучше += 1 или ограничить min()
        SEARCH_TIMEOUT += SEARCH_TIMEOUT 
    if(pan_servo_pos >= 0.98):
        search_direction = 1
    
    # Разворот в крайних точках
    if(search_direction == -1):
        pan_servo.increment()
    else:
        pan_servo.decrement()

    print("--- Поиск цели ---")

try:
    while True:
        frame = picam2.capture_array()
        img = frame[:, :, :3]

        # Предикт лиц
        face_results = model_face.predict(img, conf=CONF_FACE, verbose=False)
        is_face_found = len(face_results[0].boxes) > 0
        
        results = None
        if is_face_found == False:
            results = model.predict(img, conf=CONF_THRESHOLD, classes=TARGET_CLASSES, verbose=False)
        else:
            results = face_results
            
        best_x_target = None
        best_face_y = None
        label = ""
        max_area = 0

        # Поиск лучшей цели по площади (X координата)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    best_x_target = int(x1 + (x2-x1)/2)
                    label = model.names[int(box.cls[0])] if not is_face_found else "Face"

        # Улучшенная наводка на глаза
        if is_face_found:
            for i, r in enumerate(face_results):
                for j, box in enumerate(r.boxes):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    w, h = x2 - x1, y2 - y1
                    area = w * h
                    if area >= max_area: # Привязываемся к той же самой крупной цели
                        # Пытаемся взять глаза из ключевых точек (YOLOv8-face: 0-левый, 1-правый)
                        if r.keypoints is not None:
                            kpts = r.keypoints.xy[j]
                            if len(kpts) >= 2 and kpts[0][1] > 0 and kpts[1][1] > 0:
                                # Среднее по Y между двумя глазами
                                best_face_y = int((kpts[0][1] + kpts[1][1]) / 2)
                            else:
                                # Фолбек: 40% от верха рамки лица
                                best_face_y = int(y1 + h * 0.4)
                        else:
                            best_face_y = int(y1 + h * 0.4)
        else:
            # Если это не лицо, а человек/животное, берем 20% от верха (район головы)
            if best_x_target:
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        best_face_y = int(y1 + (y2 - y1) * 0.2)

        if best_x_target:
            move_to(best_x_target, best_face_y)
            last_seen_time = time.time()
            SEARCH_TIMEOUT = 5.0
        else:
            if time.time() - last_seen_time > SEARCH_TIMEOUT:
                search_mode()
                
        # Пауза 0.5с делает слежение очень медленным. Рекомендую 0.05 или 0.1
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nОстановка...")
finally:
    picam2.stop()
    pan_servo.release()
    tilt_servo.release()