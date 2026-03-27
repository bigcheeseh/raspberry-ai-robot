import cv2
import numpy as np
import os

class MotionTracker:
    def __init__(self, width=640, height=480, min_area=1500, mode="face"):
        self.width = width
        self.height = height
        self.min_area = min_area
        self.mode = mode  # "motion" или "face"
        self.center_x = width // 2
        self.center_y = height // 2
        
        # 1. Детектор движения (классика)
        self.fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)

        # 2. Детектор лиц (Haar Cascades - не требует ML либ, только OpenCV)
        # Файл каскада обычно лежит в системных папках opencv
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if not os.path.exists(cascade_path):
             print("Ошибка: Файл каскада не найден. Переустанови: sudo apt install python3-opencv")
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def process_frame(self, frame):
        if frame is None: return None, 0
        
        if self.mode == "face":
            return self._detect_face(frame)
        else:
            return self._detect_motion(frame)

    def _detect_motion(self, frame):
        """Детектор любого движения"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fgmask = self.fgbg.apply(gray)
        thresh = cv2.threshold(fgmask, 25, 255, cv2.THRESH_BINARY)[1]
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours: return None, 0
        
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < self.min_area: return None, 0

        (x, y, w, h) = cv2.boundingRect(c)
        return (x + w // 2, y + h // 2), area

    def _detect_face(self, frame):
        """Детектор лиц через Haar Cascades (OpenCV встроенный)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Оптимизация: уменьшаем кадр для скорости детекции
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))
        
        if len(faces) == 0:
            return None, 0
            
        # Берем самое большое лицо (обычно оно ближе всех)
        (x, y, w, h) = max(faces, key=lambda f: f[2]*f[3])
        center = (x + w // 2, y + h // 2)
        area = w * h
        
        return center, area

    def calculate_error(self, target_center):
        if target_center is None: return 0, 0
        err_x = (target_center[0] - self.center_x) / self.center_x
        err_y = (target_center[1] - self.center_y) / self.center_y
        return err_x, err_y