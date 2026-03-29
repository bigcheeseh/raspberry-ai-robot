import cv2
from camera_tilt import CameraTilt
from time import sleep

# Инициализация (Пин 32 на гребенке = GPIO 12)
tilt = CameraTilt(pin=12, step=0.2)
rotate = CameraTilt(pin=13, step=0.2)
cap = cv2.VideoCapture(0)

print("--- Управление камерой (Headless режим) ---")
print("Введите 'w' (вверх), 's' (вниз), 'q' (выход) и нажмите Enter")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Ошибка камеры")
            break

        # Мы НЕ вызываем cv2.imshow(), чтобы не было ошибки дисплея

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
        elif cmd == "q":
            break
finally:
    cap.release()
    tilt.release()
    rotate.release()
    print("Программа завершена.")
