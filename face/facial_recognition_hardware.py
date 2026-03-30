import cv2
import numpy as np
import sys
from pathlib import Path
from picamera2 import Picamera2
from ultralytics import YOLO
from time import sleep
# Добавляем родительскую директорию в путь поиска модулей, чтобы найти base_servo
script_dir = Path(__file__).resolve().parent
sys.path.append(str(script_dir.parent))

try:
    from base_servo import BaseServo
except ImportError:
    print("Ошибка: Не удалось найти base_servo.py в родительской директории.")
    sys.exit(1)
# ---------------------------------------------------------------------------
# Настройки наведения
# ---------------------------------------------------------------------------
GAIN_PAN  = 0.5 
GAIN_TILT = 0.28
INV_PAN   = -1    
INV_TILT  = 1
DEADZONE  = 0.1

FRAME_W, FRAME_H = 640, 480
CENTER_X, CENTER_Y = FRAME_W // 2, FRAME_H // 2

# ---------------------------------------------------------------------------
# Инициализация YOLO
# ---------------------------------------------------------------------------
# Модель 'n' (nano) — самая быстрая. 
# Классы в COCO: 0: person, 15: cat, 16: dog
TARGET_CLASSES = [0, 15, 16] 
model = YOLO('yolo11n.pt') 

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
pan_servo  = BaseServo(pin=13, step=0.2)
tilt_servo = BaseServo(pin=12, step=0.2)

def move_to(cx, cy):
    """Обновление позиции сервоприводов."""
    err_x = (cx - CENTER_X) / FRAME_W
    err_y = (cy - CENTER_Y) / CENTER_Y

    if abs(err_x) > DEADZONE:
        print("err_x", err_x)
        new_pan = pan_servo.current_pos + (INV_PAN * err_x)
        print("new_pan", new_pan)
        print("new_pan round", round(new_pan, 2))
        pan_servo.set_position(round(new_pan, 2))

    # if abs(err_y) > DEADZONE:
    #     new_tilt = tilt_servo.current_pos + (INV_TILT * err_y * GAIN_TILT)
    #     tilt_servo.set_position(new_tilt)

print("--- Слежение YOLOv11 запущено ---")

try:
    while True:
        # Захват кадра
        frame = picam2.capture_array()
        
        # YOLO работает с BGR (OpenCV default) или RGB. 
        # Picamera2 в формате XRGB8888 отдает 4 канала, обрезаем до 3.
        img = frame[:, :, :3]

        # Детекция (stream=True для экономии памяти, classes для фильтрации)
        results = model.predict(img, conf=0.4, classes=TARGET_CLASSES, verbose=False)

        best_target = None
        max_area = 0

        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Получаем координаты xyxy
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w, h = x2 - x1, y2 - y1
                area = w * h
                
                # Ищем самую крупную цель в кадре
                if area > max_area:
                    max_area = area
                    cx = int(x1 + w / 2)
                    cy = int(y1 + h / 2)
                    cls = int(box.cls[0])
                    label = model.names[cls]
                    best_target = (cx, cy, label)

        if best_target:
            cx, cy, label = best_target
            move_to(cx, cy)
            sleep(0.3)
            print(f"[{label.upper()}] x={cx} y={cy} area={int(max_area)}")

except KeyboardInterrupt:
    print("\nОстановка...")
finally:
    picam2.stop()
    pan_servo.release()
    tilt_servo.release()