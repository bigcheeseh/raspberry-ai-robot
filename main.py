from joint.joint import Joint
from face.face import FaceOLED
from pathlib import Path

# Инициализация (Пин 32 на гребенке = GPIO 12)
tilt = Joint(pin=12, step=0.2)
rotate = Joint(pin=13, step=0.2)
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
            tilt.decrement()
        elif cmd == "s":
            tilt.increment()
        elif cmd == "a":
            rotate.decrement()
        elif cmd == "d":
            rotate.increment()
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
