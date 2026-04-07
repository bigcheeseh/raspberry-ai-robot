import subprocess
import time
import os
from luma.core.interface.serial import spi
from luma.oled.device import ssd1351
from luma.core.render import canvas
from PIL import Image

def pi5_reset(rst_pin, dc_pin):
    """
    Принудительный сброс через pinctrl (специфично для RPi 5).
    """
    print(f"[DEBUG] Hard Reset через pinctrl (GPIO {rst_pin}, {dc_pin})...")
    try:
        subprocess.run(["sudo", "pinctrl", "set", str(rst_pin), "op", "dl"], check=True)
        time.sleep(0.2)
        subprocess.run(["sudo", "pinctrl", "set", str(rst_pin), "op", "dh"], check=True)
        subprocess.run(["sudo", "pinctrl", "set", str(dc_pin), "op"], check=True)
        print("[DEBUG] Сброс завершен.")
    except Exception as e:
        print(f"[ERROR] Не удалось выполнить pinctrl: {e}")

def main():
    RST_PIN = 27
    DC_PIN = 25

    if not os.path.exists('/dev/spidev0.0'):
        print("[CRITICAL] SPI выключен! Запустите sudo raspi-config")
        return

    # 1. Железный сброс
    pi5_reset(RST_PIN, DC_PIN)

    try:
        # 2. Инициализация (низкая скорость для стабильности)
        serial = spi(device=0, port=0, bus_speed_hz=2000000, gpio_DC=DC_PIN, gpio_RST=RST_PIN)
        device = ssd1351(serial, width=128, height=128)
        
        device.show()
        print("[INFO] Экран инициализирован. Заливка цветом...")

        # 3. Тестовая картинка
        with canvas(device) as draw:
            draw.rectangle((0, 0, 127, 127), fill="red")
            draw.text((30, 55), "PI 5 ALIVE!", fill="white")

        print("[SUCCESS] Дисплей должен гореть КРАСНЫМ.")
        time.sleep(10)

    except Exception as e:
        print(f"[ERROR] Ошибка инициализации: {e}")
        print("\nСОВЕТ: Попробуй поменять местами DC и RST в коде (иногда они инвертированы на плате).")

if __name__ == "__main__":
    main()