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
    print("Ошибка: Не удалось найти joint.py.")
    sys.exit(1)


class Eyes:
    """
    Camera + servo tracking system with automatic detection and following.

    Default behaviour (IDLE mode):
      1. Capture frames, run face + object detection.
      2. If something detected → follow it (move servos to center target).
      3. If target lost for SEARCH_TIMEOUT → scan room horizontally (2 sweeps).
      4. If still nothing found after scanning → return to idle.

    Manual overrides:
      face_focus()          — track faces only
      object_focus(target)  — track a specific YOLO class only
      search(target)        — immediately start scanning for a target
      idle()                — stop tracking, passive detect + auto-follow
    """

    # Modes
    MODE_IDLE = "idle"
    MODE_FACE = "face"
    MODE_OBJECT = "object"
    MODE_SEARCH = "search"

    # YOLO classes to auto-detect in idle mode (person, cat, dog)
    AUTO_DETECT_CLASSES = [0, 15, 16]

    def __init__(self, frame_w=640, frame_h=480):
        self.FRAME_W, self.FRAME_H = frame_w, frame_h
        self.CENTER_X, self.CENTER_Y = self.FRAME_W // 2, self.FRAME_H // 2
        self.CONF_THRESHOLD = 0.3
        self.CONF_FACE = 0.5
        self.SEARCH_TIMEOUT = 5.0
        self.DEADZONE = 0.15
        self.FACE_DEADZONE = 0.15
        self.MAX_SCAN_SWEEPS = 4  # 4 half-sweeps = 2 full sweeps

        # Models
        self.model = YOLO('yolo11n.pt')
        self.model_face = YOLO('yolov8n-face.pt')
        self._class_map = {name: idx for idx, name in self.model.names.items()}

        # Camera
        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(
            main={"format": "XRGB8888", "size": (self.FRAME_W, self.FRAME_H)}
        )
        self.picam2.configure(config)
        self.picam2.start()

        # Servos
        self.pan_servo = Joint(pin=13, initial_pos=0.0, step=0.1)
        self.tilt_servo = Joint(pin=12, initial_pos=0.0, step=0.05)

        # State
        self.mode = self.MODE_IDLE
        self.target_class = None       # for MODE_OBJECT
        self.search_target = None      # what SEARCH is looking for ("any", "face", or class name)
        self._return_mode = None       # mode to resume if search finds something
        self.search_direction = 1
        self.scan_sweeps = 0
        self._was_tracking = False     # idle was following something before losing it
        self.last_seen_time = time.time()
        self.current_frame = None
        self.running = True
        self.lock = threading.Lock()

        # Main loop thread
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ─────────────────────────────────────────────────────
    #  Public API — mode switching
    # ─────────────────────────────────────────────────────

    def face_focus(self):
        """Track the nearest face. Scans if lost, returns to idle after 2 sweeps."""
        self.mode = self.MODE_FACE
        self.last_seen_time = time.time()

    def object_focus(self, target: str):
        """Track a specific object class (e.g. 'cat', 'dog'). Scans if lost."""
        if target not in self._class_map:
            print(f"[EYES] Unknown class '{target}'. Available: {list(self._class_map.keys())}")
            return
        self.target_class = target
        self.mode = self.MODE_OBJECT
        self.last_seen_time = time.time()

    def search(self, target: str = "face"):
        """Immediately start scanning for a target ('face', object name, or 'any')."""
        if target not in ("face", "any") and target not in self._class_map:
            print(f"[EYES] Unknown target '{target}'. Use 'face', 'any', or: {list(self._class_map.keys())}")
            return
        self._start_scan(target, return_mode=self.MODE_IDLE)

    def idle(self):
        """Return to idle: passive detect + auto-follow."""
        self.mode = self.MODE_IDLE
        self._was_tracking = False

    # ─────────────────────────────────────────────────────
    #  Main loop
    # ─────────────────────────────────────────────────────

    def _loop(self):
        try:
            while self.running:
                frame = self._capture()
                if frame is None:
                    time.sleep(0.1)
                    continue

                if self.mode == self.MODE_IDLE:
                    self._process_idle(frame)
                elif self.mode == self.MODE_FACE:
                    self._process_face(frame)
                elif self.mode == self.MODE_OBJECT:
                    self._process_object(frame)
                elif self.mode == self.MODE_SEARCH:
                    self._process_search(frame)

                time.sleep(0.3)
        except Exception as e:
            print(f"[EYES] Loop error: {e}")
        finally:
            self.stop()

    # ─────────────────────────────────────────────────────
    #  Frame capture
    # ─────────────────────────────────────────────────────

    def _capture(self):
        frame_data = self.picam2.capture_array()
        img = frame_data[:, :, :3]
        with self.lock:
            self.current_frame = img.copy()
        return img

    # ─────────────────────────────────────────────────────
    #  Mode processors
    # ─────────────────────────────────────────────────────

    def _process_idle(self, img):
        """Passive detect: auto-follow faces/objects. Scan if lost."""
        target = self._detect_any(img)
        if target:
            self._move_to(*target)
            self.last_seen_time = time.time()
            self._was_tracking = True
        elif self._was_tracking and time.time() - self.last_seen_time > self.SEARCH_TIMEOUT:
            self._was_tracking = False
            self._start_scan("any", return_mode=self.MODE_IDLE)

    def _process_face(self, img):
        """Track the largest face; scan if lost."""
        results = self.model_face.predict(img, conf=self.CONF_FACE, verbose=False)
        target = self._find_best_face(results)
        if target:
            self._move_to(*target)
            self.last_seen_time = time.time()
        elif time.time() - self.last_seen_time > self.SEARCH_TIMEOUT:
            self._start_scan("face", return_mode=self.MODE_FACE)

    def _process_object(self, img):
        """Track the largest instance of target_class; scan if lost."""
        cls_id = self._class_map.get(self.target_class)
        if cls_id is None:
            return
        results = self.model.predict(img, conf=self.CONF_THRESHOLD, classes=[cls_id], verbose=False)
        target = self._find_best_box(results)
        if target:
            self._move_to(*target)
            self.last_seen_time = time.time()
        elif time.time() - self.last_seen_time > self.SEARCH_TIMEOUT:
            self._start_scan(self.target_class, return_mode=self.MODE_OBJECT)

    def _process_search(self, img):
        """Scan left/right while detecting. If found → return to previous mode. After 2 sweeps → idle."""
        target = self._detect_for_search(img)
        if target:
            self._move_to(*target)
            self.last_seen_time = time.time()
            self.mode = self._return_mode or self.MODE_IDLE
            self._was_tracking = True
            return

        # Scan one step
        hit_limit = self._scan_step()
        if hit_limit:
            self.scan_sweeps += 1
        if self.scan_sweeps >= self.MAX_SCAN_SWEEPS:
            self.scan_sweeps = 0
            self.mode = self.MODE_IDLE
            self._was_tracking = False

    # ─────────────────────────────────────────────────────
    #  Scan helpers
    # ─────────────────────────────────────────────────────

    def _start_scan(self, target: str, return_mode: str):
        """Begin scanning for target."""
        self.search_target = target
        self._return_mode = return_mode
        self.scan_sweeps = 0
        self.mode = self.MODE_SEARCH

    def _scan_step(self) -> bool:
        """Move one step in scan direction. Returns True if hit a limit (half-sweep done)."""
        if self.tilt_servo.current_pos != 0:
            self.tilt_servo.set_position(0)

        pos = self.pan_servo.current_pos
        hit_limit = False
        if pos >= 0.98:
            self.search_direction = -1   # reached right limit → go left
            hit_limit = True
        elif pos <= -0.98:
            self.search_direction = 1    # reached left limit → go right
            hit_limit = True

        self.pan_servo.move(self.search_direction)
        return hit_limit

    def _detect_for_search(self, img):
        """Run detection matching the current search_target."""
        if self.search_target == "face":
            results = self.model_face.predict(img, conf=self.CONF_FACE, verbose=False)
            return self._find_best_face(results)
        elif self.search_target == "any":
            return self._detect_any(img)
        else:
            cls_id = self._class_map.get(self.search_target)
            if cls_id is None:
                return None
            results = self.model.predict(img, conf=self.CONF_THRESHOLD, classes=[cls_id], verbose=False)
            return self._find_best_box(results)

    def _detect_any(self, img):
        """Detect faces first, then objects from AUTO_DETECT_CLASSES."""
        # Face detection (priority)
        face_results = self.model_face.predict(img, conf=self.CONF_FACE, verbose=False)
        target = self._find_best_face(face_results)
        if target:
            return target
        # Object detection
        results = self.model.predict(img, conf=self.CONF_THRESHOLD, classes=self.AUTO_DETECT_CLASSES, verbose=False)
        return self._find_best_box(results)

    # ─────────────────────────────────────────────────────
    #  Detection helpers
    # ─────────────────────────────────────────────────────

    def _find_best_face(self, results):
        """Find the largest face, return (cx, cy) targeting eye level, or None."""
        if not results or len(results[0].boxes) == 0:
            return None

        best_cx, best_cy = None, None
        max_area = 0

        for i, box in enumerate(results[0].boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w, h = x2 - x1, y2 - y1
            area = w * h
            if area > max_area:
                max_area = area
                best_cx = int(x1 + w / 2)
                # Try eye keypoints for Y, fallback to 40% from top
                if results[0].keypoints is not None:
                    kpts = results[0].keypoints.xy[i]
                    if len(kpts) >= 2 and kpts[0][1] > 0 and kpts[1][1] > 0:
                        best_cy = int((kpts[0][1] + kpts[1][1]) / 2)
                    else:
                        best_cy = int(y1 + h * 0.4)
                else:
                    best_cy = int(y1 + h * 0.4)

        return (best_cx, best_cy) if best_cx is not None else None

    def _find_best_box(self, results):
        """Find the largest detection box, return (cx, cy) or None."""
        best_cx, best_cy = None, None
        max_area = 0

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w, h = x2 - x1, y2 - y1
                area = w * h
                if area > max_area:
                    max_area = area
                    best_cx = int(x1 + w / 2)
                    best_cy = int(y1 + h / 2)

        return (best_cx, best_cy) if best_cx is not None else None

    # ─────────────────────────────────────────────────────
    #  Movement
    # ─────────────────────────────────────────────────────

    def _move_to(self, cx, cy):
        """Move servos to center target in frame.

        Pan:  -1.0 = left, +1.0 = right
        Tilt: +1.0 = up,   -1.0 = down
        Image Y: 0 = top, FRAME_H = bottom
        """
        if cx is None or cy is None:
            return

        err_x = (cx - self.CENTER_X) / self.FRAME_W
        print("err_x", err_x)
        if abs(err_x) > self.DEADZONE:
            if err_x < 0:
                self.pan_servo.increment()   # target left → pan left
            else:
                self.pan_servo.decrement()   # target right → pan right

        err_y = (cy - self.CENTER_Y) / self.FRAME_H
        if abs(err_y) > self.FACE_DEADZONE:
            if err_y < 0:
                self.tilt_servo.increment()  # target above → tilt up
            else:
                self.tilt_servo.decrement()  # target below → tilt down

    # ─────────────────────────────────────────────────────
    #  Public frame access
    # ─────────────────────────────────────────────────────

    def get_frame(self):
        """Return current frame (BGR)."""
        with self.lock:
            return self.current_frame.copy() if self.current_frame is not None else None

    def get_frame_b64(self):
        """Return frame as base64 JPEG string."""
        frame = self.get_frame()
        if frame is None:
            return None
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
        """Full shutdown: camera + servos."""
        self.running = False
        self.picam2.stop()
        self.pan_servo.release()
        self.tilt_servo.release()
        print("[INFO] Eyes systems stopped.")
