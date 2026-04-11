from gpiozero import Servo
from gpiozero.pins.rpigpio import RPiGPIOFactory
import threading
import warnings


class Joint:
    _factory = None

    def __init__(self, pin, min_p=0.0005, max_p=0.0025, initial_pos=0.0, step=0.1, timeout=0.2):
        if Joint._factory is None:
            Joint._factory = RPiGPIOFactory()

        self.servo = Servo(
            pin,
            pin_factory=Joint._factory,
            min_pulse_width=min_p,
            max_pulse_width=max_p
        )
        self.current_pos = initial_pos
        self.step = step
        self.timeout = timeout
        self.release_timer = None
        self._closed = False

        self.servo.value = self.current_pos
        self._start_release_timer()

    def set_position(self, value):
        if self._closed:
            return
        new_pos = round(max(-1.0, min(1.0, value)), 2)
        distance = abs(new_pos - self.current_pos)
        self.current_pos = new_pos
        print("self.current_pos", self.current_pos)
        self.servo.value = self.current_pos
        self._start_release_timer(distance)

    def _start_release_timer(self, distance: float = 0.0):
        if self.release_timer:
            self.release_timer.cancel()
        # Scale timeout: base timeout for small moves, longer for large jumps
        timeout = self.timeout + distance * 0.4
        self.release_timer = threading.Timer(timeout, self._detach)
        self.release_timer.start()

    def _detach(self):
        """Stop sending PWM signal (reduces jitter), but keep the pin allocated."""
        try:
            self.servo.detach()
        except:
            pass

    def increment(self):
        self.set_position(self.current_pos + self.step)

    def decrement(self):
        self.set_position(self.current_pos - self.step)

    def move(self, steps: int = 1):
        """Move by multiple steps at once. Positive = increment, negative = decrement."""
        self.set_position(self.current_pos + steps * self.step)

    def release(self):
        """Fully release: cancel timer, detach, and close the servo (frees GPIO pin)."""
        self._closed = True
        if self.release_timer:
            self.release_timer.cancel()
            self.release_timer = None
        try:
            self.servo.detach()
        except:
            pass
        try:
            self.servo.close()
        except:
            pass
