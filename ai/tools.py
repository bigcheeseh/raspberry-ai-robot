from face.face import Face
from joint.joint import Joint
from eyes.eyes import Eyes

class RobotHardwareTools:
    def __init__(self, oled_instance: Face):
        self.oled = oled_instance
        
        # Initialize eyes (camera)
        self.eyes = Eyes()

        # Initialize neck servos
        try:
            self.tilt = Joint(pin=12, initial_pos=0.0, step=0.1)
            self.pan = Joint(pin=13, initial_pos=0.0, step=0.1)
            print("[INFO] Servos initialized.")
        except Exception as e:
            print(f"[ERROR] Servos failed: {e}")
            self.tilt = None
            self.pan = None

    def get_camera_frame(self):
        """Captures a frame and returns it as a base64 string for the LLM."""
        return self.eyes.get_frame_b64()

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
        if self.tilt:
            self.tilt.release()
        if self.pan:
            self.pan.release()
