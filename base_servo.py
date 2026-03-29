from gpiozero import Servo
from gpiozero.pins.lgpio import LGPIOFactory
import threading

class BaseServo:
    _factory = None

    def __init__(self, pin, min_p=0.0005, max_p=0.0025, initial_pos=0.0, step=0.2, timeout=0.5):
        if BaseServo._factory is None:
            BaseServo._factory = LGPIOFactory()

        self.servo = Servo(
            pin,
            pin_factory=BaseServo._factory,
            min_pulse_width=min_p,
            max_pulse_width=max_p
        )
        self.current_pos = initial_pos
        self.step = step
        self.timeout = timeout
        self.release_timer = None

        self.servo.value = self.current_pos
        self._start_release_timer()

    def set_position(self, value):
        self.current_pos = max(-1.0, min(1.0, value))
        self.servo.value = self.current_pos
        self._start_release_timer()

    def _start_release_timer(self):
        if self.release_timer:
            self.release_timer.cancel()
        self.release_timer = threading.Timer(self.timeout, self.release)
        self.release_timer.start()

    def increment(self):
        self.set_position(self.current_pos + self.step)

    def decrement(self):
        self.set_position(self.current_pos - self.step)

    def release(self):
        try:
            self.servo.detach()
        except:
            pass