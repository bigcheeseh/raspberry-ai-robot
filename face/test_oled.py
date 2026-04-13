import time
import sys
from luma.core.interface.serial import spi
from luma.oled.device import ssd1327  # Используем драйвер для монохромных/grayscale экранов
from luma.core.render import canvas
from PIL import Image, ImageDraw

# Параметры подключения для RPi 5
# DC=25, RST=27 (как в твоем oled_wiring_guide.md)
def run_test():
    try:
        print("[1/3] Инициализация SPI интерфейса...")
        # Уменьшаем скорость до 8MHz для стабильности на длинных проводах
        serial = spi(device=0, port=0, bus_speed_hz=8000000, gpio_DC=25, gpio_RST=27)
        
        print("[2/3] Инициализация SSD1327 (128x128, Monochrome/Grayscale)...")
        # Для черно-белого 1.5" экрана Waveshare обычно нужен ssd1327
        device = ssd1327(serial, width=128, height=128)
        
        print("[3/3] Отрисовка тестовой графики...")
        with canvas(device) as draw:
            # Рисуем рамку (белая на черном)
            draw.rectangle((0, 0, 127, 127), outline="white", fill="black")
            
            # Рисуем круги с разной заливкой для проверки градаций (если экран поддерживает)
            draw.ellipse((10, 10, 50, 50), outline="white", fill="white")
            draw.ellipse((70, 10, 110, 50), outline="white", fill=None)
            
            # Текст
            draw.text((30, 70), "MONO READY", fill="white")
            draw.text((15, 90), "RPi 5 + SSD1327", fill="white")
            
        print("[OK] Если на экране виден текст и фигуры — всё работает.")
        time.sleep(5)
        
    except Exception as e:
        print(f"[ERROR] Тест провален: {e}")
        print("\nВозможные причины:")
        print("1. Чип может быть другим (ssd1306 или sh1106) — проверь маркировку на плате.")
        print("2. SPI не включен (sudo raspi-config).")
        print("3. Провода DIN (MOSI) и CLK (SCLK) перепутаны местами.")

if __name__ == "__main__":
    run_test()