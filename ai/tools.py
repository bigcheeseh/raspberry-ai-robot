"""
All robot hardware + LLM tool definitions in one place.
tools.py owns: hardware init, tool functions, and tool registration.
"""

from datetime import datetime
from face.face import Face
from eyes.eyes import Eyes
from mouth.mouth import Mouth
from ears.ears import Ears


class RobotHardwareTools:
    def __init__(self, oled_instance: Face):
        self.oled = oled_instance

        # Initialize eyes (camera + servos on pins 12 & 13)
        self.eyes = Eyes()

        # Initialize mouth (audio output + face animation sync)
        self.mouth = Mouth(face=oled_instance)

        # Initialize ears (mic input with AEC linked to mouth)
        self.ears = Ears(mouth=self.mouth)

        # Reuse servos from Eyes — do NOT create duplicates
        self.tilt = self.eyes.tilt_servo
        self.pan = self.eyes.pan_servo
        print("[INFO] Hardware initialized: Eyes, Mouth, Ears, Servos.")

    # --- Hardware methods (used by tools and pipeline) ---

    def get_camera_frame(self):
        """Captures a frame and returns it as a base64 string for the LLM."""
        return self.eyes.get_frame_b64()

    def get_camera_frame_raw(self):
        """Captures a frame and returns raw RGB bytes + size for pipecat.
        Pipecat's Image.frombytes() expects raw pixel data, NOT JPEG.
        """
        import cv2
        frame = self.eyes.get_frame()
        if frame is None:
            return None, None
        # OpenCV gives BGR, pipecat/PIL expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return rgb.tobytes(), (w, h)

    def play_audio_chunk(self, pcm_data: bytes):
        """
        Sends raw PCM16 24kHz mono audio to the Bluetooth speaker
        and synchronizes OLED face animation via RMS analysis.
        """
        self.mouth.play(pcm_data)

    def set_display_state(self, state: str):
        print("set_display_state", state)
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
        self.ears.close()
        self.mouth.close()
        self.eyes.stop()
        if self.oled:
            self.oled.clear()


# ─────────────────────────────────────────────────────────
#  LLM Tool functions — called by Gemini via pipecat
# ─────────────────────────────────────────────────────────

def create_tool_functions(hardware: RobotHardwareTools):
    """
    Create all async tool functions bound to the given hardware instance.
    Returns a dict of {name: async_function} ready for llm.register_function().
    """
    from pipecat.services.llm_service import FunctionCallParams

    async def change_emotion(params: FunctionCallParams):
        """Change the robot's facial expression on the OLED display."""
        emotion = params.arguments.get("emotion", "idle")
        result = hardware.set_display_state(emotion)
        await params.result_callback({"status": "success", "emotion": emotion, "result": result})

    async def move_neck(params: FunctionCallParams):
        """Move the robot's neck in a direction."""
        direction = params.arguments.get("direction", "center")
        result = hardware.move_neck(direction)
        await params.result_callback({"status": "success", "direction": direction, "result": result})

    async def get_visual_context(params: FunctionCallParams):
        """Capture a photo from the robot's camera and return it."""
        frame_b64 = hardware.get_camera_frame()
        await params.result_callback({"image_data": frame_b64 or "no frame available"})

    async def debug_log(params: FunctionCallParams):
        """Print a debug message to the robot's console. Use for diagnostics."""
        message = params.arguments.get("message", "")
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[AI DEBUG {timestamp}] {message}")
        await params.result_callback({"status": "logged", "message": message})

    return {
        "change_emotion": change_emotion,
        "move_neck": move_neck,
        "get_visual_context": get_visual_context,
        "debug_log": debug_log,
    }


def register_tools(llm, hardware: RobotHardwareTools):
    """
    Register ALL tool functions on the LLM service.
    Call this once from ai.py after creating the LLM and hardware.
    """
    tools = create_tool_functions(hardware)
    for name, func in tools.items():
        llm.register_function(name, func)
    print(f"[INFO] Registered {len(tools)} tools: {', '.join(tools.keys())}")
