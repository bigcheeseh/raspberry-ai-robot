from gpiozero import Servo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep

# На Raspberry Pi 5 gpiozero сама выберет lgpio, если она установлена в системе.
# Если будет дрожание (jitter), тогда вернемся к ручной настройке.

class BaseServo:
    def __init__(self, pin, min_p=0.0005, max_p=0.0025, initial_pos=0.0, step=0.2):
        # Используем номер BCM (для пина 32 это 12)
        self.servo = Servo(pin, min_pulse_width=min_p, max_pulse_width=max_p)
        self.current_pos = initial_pos
        self.step = step
        self.servo.value = self.current_pos

    def set_position(self, value):
        self.current_pos = max(-1.0, min(1.0, value))
        self.servo.value = self.current_pos
        print(f"Position: {self.current_pos:.2f}")

    def increment(self):
        self.set_position(self.current_pos + self.step)

    def decrement(self):
        self.set_position(self.current_pos - self.step)

    def release(self):
        self.servo.detach()
