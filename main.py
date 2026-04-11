from joint.joint import Joint
from face.face import Face
from pathlib import Path

# Инициализация (Пин 32 на гребенке = GPIO 12)
tilt = Joint(pin=12, step=0.05)
rotate = Joint(pin=13, step=0.05)
# cap = cv2.VideoCapture(0)

print("--- Управление камерой (Headless режим) ---")
print("Введите 'w' (down), 's' (up),  'q' (quit), 'c' (center) and press Enter")

oled = Face()

BASE_DIR = Path(__file__).resolve().parent
idle_path = BASE_DIR / "face" / "animation_frames" / "idle"
speaking_path = BASE_DIR / "face" / "animation_frames" / "speaking"

oled.load_animation("idle", str(idle_path))
oled.load_animation("speaking", str(speaking_path))
oled.set_animation("idle")

try:
    while True:
        # Читаем команду из консоли
        cmd = input("Команда: ").lower().split()
        key = cmd[0] if cmd else ""
        steps = int(cmd[1]) if len(cmd) > 1 else 1
        print("run servo")
        if key == "w":
            tilt.move(-steps)
        elif key == "s":
            tilt.move(steps)
        elif key == "a":
            rotate.move(-steps)
        elif key == "d":
            rotate.move(steps)
        elif key == "c":
            tilt.set_position(0.0)
            rotate.set_position(0.0)
        elif key == "idle":
            oled.set_animation("idle")
        elif key == "speak":
            oled.set_animation("speaking")
        elif key == "q":
            break
finally:
    tilt.release()
    rotate.release()
    print("Программа завершена.")
