from luma.core.interface.serial import spi
from luma.oled.device import ssd1351
from luma.core.render import canvas
from PIL import ImageFont
import time
import os

# Для Raspberry Pi 5 крайне желательно иметь установленный gpiod:
# pip install gpiod

def manual_reset(pin):
    """
    Ручной сброс через системные файлы, если библиотека лагает на RPi 5.
    RST пин должен быть GPIO 27 (Pin 13).
    """
    try:
        # Пытаемся сделать сброс через экспорт GPIO (старый метод, но часто работает как фолбек)
        if not os.path.exists(f"/sys/class/gpio/gpio{pin}"):
            with open("/sys/class/gpio/export", "w") as f:
                f.write(str(pin))
        
        with open(f"/sys/class/gpio/gpio{pin}/direction", "w") as f:
            f.write("out")
            
        print(f"[DEBUG] Выполняю Hard Reset (GPIO {pin})...")
        with open(f"/sys/class/gpio/gpio{pin}/value", "w") as f:
            f.write("0")
        time.sleep(0.2)
        with open(f"/sys/class/gpio/gpio{pin}/value", "w") as f:
            f.write("1")
        time.sleep(0.2)
    except:
        print("[DEBUG] Системный сброс не удался, полагаемся на библиотеку.")

def main():
    if not os.path.exists('/dev/spidev0.0'):
        print("[CRITICAL] SPI не включен в raspi-config!")
        return

    # Настройки
    RST_PIN = 27 # GPIO 27 (Pin 13)
    DC_PIN = 25  # GPIO 25 (Pin 22)

    # Делаем ручной сброс перед стартом
    manual_reset(RST_PIN)

    try:
        print("[INFO] Инициализация SPI...")
        # Пониженная частота для исключения наводок
        serial = spi(device=0, port=0, bus_speed_hz=8000000, gpio_DC=DC_PIN, gpio_RST=RST_PIN)
        
        print("[INFO] Инициализация SSD1351...")
        # У Waveshare часто порядок BGR
        device = ssd1351(serial, width=128, height=128, rotate=0)

        # Принудительно включаем дисплей (некоторые ревизии требуют явной команды)
        device.show()
        device.contrast(255) # Максимальная яркость

        print("[INFO] Отрисовка...")
        with canvas(device) as draw:
            # Заливка фона для проверки питания пикселей
            draw.rectangle((0, 0, 127, 127), fill="blue")
            # Контрастная рамка
            draw.rectangle((5, 5, 122, 122), outline="white")
            # Текст
            draw.text((30, 50), "RPi 5 OK", fill="yellow")
            draw.text((30, 70), "SPI BUS 0", fill="white")

        print("[SUCCESS] Если экран все еще черный:")
        print(f"1. Проверьте питание: VCC на 3.3V (Pin 1), а не 5V!")
        print(f"2. Проверьте CS (Orange): должен быть на Pin 24.")
        print(f"3. Проверьте DIN (Blue): должен быть на Pin 19.")
        print(f"4. Проверьте CLK (Yellow): должен быть на Pin 23.")
        
        while True:
            time.sleep(1)

    except Exception as e:
        print(f"[ERROR] {e}")

if __name__ == "__main__":
    main()