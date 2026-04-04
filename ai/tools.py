from face.face import Face
from eyes.eyes import Eyes


class RobotHardwareTools:
    def __init__(self, oled_instance: Face):
        self.oled = oled_instance

        # Initialize eyes (camera + servos on pins 12 & 13)
        self.eyes = Eyes()

        # Reuse servos from Eyes — do NOT create duplicates
        self.tilt = self.eyes.tilt_servo
        self.pan = self.eyes.pan_servo
        print("[INFO] Servos initialized (shared with Eyes).")

    def get_camera_frame(self):
        """Captures a frame and returns it as a base64 string for the LLM."""
        return self.eyes.get_frame_b64()

    def get_camera_frame_raw(self):
        """Captures a frame and returns raw JPEG bytes + size for pipecat."""
        import cv2
        frame = self.eyes.get_frame()
        if frame is None:
            return None, None
        _, buffer = cv2.imencode('.jpg', frame)
        h, w = frame.shape[:2]
        return buffer.tobytes(), (w, h)

    def play_audio_chunk(self, pcm_data: bytes):
        """
        Plays raw PCM16 24kHz audio.
        Placeholder for audio output implementation.
        """
        # TODO: Implement audio output using PyAudio or similar
        pass

    def set_display_state(self, state: str):
        """Switch between 'idle' and 'speaking' animations."""
        if not self.oled:
            return "OLED not active"

        if state == "speaking":
            self.oled.set_animation("speaking", fps=10)
        else:
            self.oled.set_animation("idle", fps=7)
        return f"Display set to {state}"

    def move_neck(self, direction: str):
        """Moves the robot neck: 'up', 'down', 'left', 'right', 'center'."""
        if not self.tilt or not self.pan:
            return "Servos not active"

        if direction == "up":
            self.tilt.decrement()
        elif direction == "down":
            self.tilt.increment()
        elif direction == "left":
            self.pan.increment()
        elif direction == "right":
            self.pan.decrement()
        elif direction == "center":
            self.tilt.set_position(0.0)
            self.pan.set_position(0.0)

        return f"Neck moved {direction}"

    def close(self):
        self.eyes.stop()
        if self.oled:
            self.oled.clear()
        # Don't release servos separately — Eyes.stop() already does it
