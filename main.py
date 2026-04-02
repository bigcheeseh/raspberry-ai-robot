from camera_tilt import CameraTilt
from display.face_oled import FaceOLED
from pathlib import Path

# Инициализация (Пин 32 на гребенке = GPIO 12)
tilt = CameraTilt(pin=12, step=0.2)
rotate = CameraTilt(pin=13, step=0.2)
# cap = cv2.VideoCapture(0)

print("--- Управление камерой (Headless режим) ---")
print("Введите 'w' (вверх), 's' (вниз), 'q' (выход) и нажмите Enter")

oled = FaceOLED()

BASE_DIR = Path(__file__).resolve().parent
idle_path = BASE_DIR / "display" / "animation_frames" / "idle"
speaking_path = BASE_DIR / "display" / "animation_frames" / "speaking"

oled.load_animation("idle", str(idle_path))
oled.load_animation("speaking", str(speaking_path))
oled.set_animation("idle")

try:
    while True:
        # Читаем команду из консоли
        cmd = input("Команда: ").lower()
        print("run servo")
        if cmd == "w":
            tilt.camera_decrement()
        elif cmd == "s":
            tilt.camera_increment()
        elif cmd == "a":
            rotate.camera_decrement()
        elif cmd == "d":
            rotate.camera_increment()
        elif cmd == "idle":
            oled.set_animation("idle")
        elif cmd == "speak":
            oled.set_animation("speaking")
        elif cmd == "q":
            break
finally:
    tilt.release()
    rotate.release()
    print("Программа завершена.")
