import cv2
import numpy as np
import base64
import wave
import threading
from pathlib import Path
from picamera2 import Picamera2
from display.face_oled import FaseOLED

class RobotHardwareTools:
    def __init__(self, oled_instance: FaseOLED):
        self.oled = oled_instance
        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(main={"format": "XRGB8888", "size": (640, 480)})
        self.picam2.configure(config)
        self.picam2.start()
        
        self.is_playing_audio = False

    def get_camera_frame(self):
        """Captures a frame and returns it as a base64 string for the LLM."""
        frame = self.picam2.capture_array()
        img = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buffer).decode('utf-8')

    def play_audio_chunk(self, pcm_data: bytes):
        """
        Plays raw PCM16 24kHz audio. 
        In a real scenario, use PyAudio or simpleaudio here.
        """
        # Implementation depends on your audio HAT (e.g., ReSpeaker)
        pass

    def set_display_state(self, state: str):
        """Switch between 'idle' and 'speaking' animations."""
        if state == "speaking":
            self.oled.set_animation("speaking", fps=10)
        else:
            self.oled.set_animation("idle", fps=7)
        return f"Display set to {state}"

    def close(self):
        self.picam2.stop()
        self.oled.clear()