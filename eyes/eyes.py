import sys
import time
import cv2
import base64
import threading
import numpy as np
from pathlib import Path
from picamera2 import Picamera2
from ultralytics import YOLO

# Пути для импорта Joint
script_dir = Path(__file__).resolve().parent
sys.path.append(str(script_dir.parent))

try:
    from joint.joint import Joint
except ImportError:
    print("Ошибка: Не удалось найти base_servo.py.")
    sys.exit(1)

class Eyes:
    def __init__(self, frame_w=640, frame_h=480):
        # Настройки из твоего кода
        self.FRAME_W, self.FRAME_H = frame_w, frame_h
        self.CENTER_X, self.CENTER_Y = self.FRAME_W // 2, self.FRAME_H // 2
        self.CONF_THRESHOLD = 0.3
        self.CONF_FACE = 0.5
        self.SEARCH_TIMEOUT = 5.0
        self.SCAN_STEP = 0.04
        self.DEADZONE = 0.1
        self.FACE_DEADZONE = 0.1
        self.TARGET_CLASSES = [0, 15, 16]

        # Инициализация моделей
        self.model = YOLO('yolo11n.pt')
        self.model_face = YOLO('yolov8n-face.pt')

        # Камера
        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(
            main={"format": "XRGB8888", "size": (self.FRAME_W, self.FRAME_H)}
        )
        self.picam2.configure(config)
        self.picam2.start()

        # Сервоприводы
        self.pan_servo = Joint(pin=13, initial_pos=0.0, step=0.05)
        self.tilt_servo = Joint(pin=12, initial_pos=0.0, step=0.05)
        
        # Состояние
        self.search_direction = 1
        self.last_seen_time = time.time()
        self.current_frame = None
        self.running = True
        self.lock = threading.Lock()

        # Запуск главного лупа в потоке
        self.thread = threading.Thread(target=self._main_loop, daemon=True)
        self.thread.start()

    def _main_loop(self):
        try:
            while self.running:
                # 1. Захват кадра
                frame_data = self.picam2.capture_array()
                img = frame_data[:, :, :3]
                
                with self.lock:
                    self.current_frame = img.copy()

                # 2. Детекция (Твоя логика)
                face_results = self.model_face.predict(img, conf=self.CONF_FACE, verbose=False)
                is_face_found = len(face_results[0].boxes) > 0
                
                results = face_results if is_face_found else self.model.predict(
                    img, conf=self.CONF_THRESHOLD, classes=self.TARGET_CLASSES, verbose=False
                )

                best_x_target = None
                best_face_y = None
                max_area = 0

                # Поиск цели
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        area = (x2 - x1) * (y2 - y1)
                        if area > max_area:
                            max_area = area
                            best_x_target = int(x1 + (x2-x1)/2)

                # Наводка на глаза/голову
                if is_face_found:
                    for j, box in enumerate(face_results[0].boxes):
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        w, h = x2 - x1, y2 - y1
                        if (w * h) >= max_area:
                            if face_results[0].keypoints is not None:
                                kpts = face_results[0].keypoints.xy[j]
                                if len(kpts) >= 2 and kpts[0][1] > 0 and kpts[1][1] > 0:
                                    best_face_y = int((kpts[0][1] + kpts[1][1]) / 2)
                                else:
                                    best_face_y = int(y1 + h * 0.4)
                            else:
                                best_face_y = int(y1 + h * 0.4)
                elif best_x_target:
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            if int(x1 + (x2-x1)/2) == best_x_target:
                                best_face_y = int(y1 + (y2 - y1) * 0.2)

                # 3. Движение
                if best_x_target:
                    self._move_to(best_x_target, best_face_y)
                    self.last_seen_time = time.time()
                    self.SEARCH_TIMEOUT = 5.0
                # else:
                #     if time.time() - self.last_seen_time > self.SEARCH_TIMEOUT:
                #         self._search_mode()
                time.sleep(0.4)


        except Exception as e:
            print(f"[ERROR] Loop failed: {e}")
        finally:
            self.stop()

    def _move_to(self, cx, cy):
        if cx is None or cy is None: return
        
        err_x = (cx - self.CENTER_X) / self.FRAME_W
        if abs(err_x) > self.DEADZONE:
            if err_x < 0: self.pan_servo.increment()
            else: self.pan_servo.decrement()
            
        err_y = (cy - self.CENTER_Y) / self.FRAME_H
        if abs(err_y) > self.FACE_DEADZONE:
            if err_y < 0: self.tilt_servo.increment()
            else: self.tilt_servo.decrement()

    def _search_mode(self):
        if self.tilt_servo.current_pos != 0:
            self.tilt_servo.set_position(0)

        pos = self.pan_servo.current_pos
        if pos <= -0.98: self.search_direction = -1
        elif pos >= 0.98: self.search_direction = 1
        
        if self.search_direction == -1: self.pan_servo.increment()
        else: self.pan_servo.decrement()

    # --- Публичные методы ---

    def get_frame(self):
        """Возвращает текущий кадр (BGR)."""
        with self.lock:
            return self.current_frame.copy() if self.current_frame is not None else None

    def get_frame_b64(self):
        """Возвращает кадр в base64 для API."""
        frame = self.get_frame()
        if frame is None: return None
        _, buffer = cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer).decode('utf-8')

    def get_frame_raw(self):
        """Return (rgb_bytes, (width, height)) for pipecat InputImageRawFrame."""
        frame = self.get_frame()
        if frame is None:
            return None, None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return rgb.tobytes(), (w, h)

    def stop(self):
        """Полная остановка систем."""
        self.running = False
        self.picam2.stop()
        self.pan_servo.release()
        self.tilt_servo.release()
        print("[INFO] Eyes systems stopped.")