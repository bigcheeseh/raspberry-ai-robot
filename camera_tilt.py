from gpiozero import Servo
from gpiozero.pins.lgpio import LGPIOFactory
from base_servo import BaseServo

class CameraTilt(BaseServo):
    def __init__(self, pin=12, **kwargs):
        # По умолчанию пин 12 для вертикали (Tilt)
        super().__init__(pin, **kwargs)

    def camera_decrement(self):
        """Движение вверх (обычно это уменьшение значения в Servo)"""
        self.decrement()

    def camera_increment(self):
        """Движение вниз"""
        self.increment()

    def look_straight(self):
        self.set_position(0.0)
