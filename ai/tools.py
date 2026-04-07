"""
Robot hardware + LLM tool definitions.
"""

from datetime import datetime
from face.face import Face
from eyes.eyes import Eyes
from mouth.mouth import Mouth
from ears.ears import Ears


class RobotHardwareTools:
    def __init__(self, oled_instance: Face):
        self.oled = oled_instance
        self.eyes = Eyes()
        self.mouth = Mouth(face=oled_instance)
        self.ears = Ears(mouth=self.mouth)
        self.tilt = self.eyes.tilt_servo
        self.pan = self.eyes.pan_servo
        print("[INFO] Hardware initialized.")

    def get_camera_frame(self):
        return self.eyes.get_frame_b64()

    def get_camera_frame_raw(self):
        import cv2
        frame = self.eyes.get_frame()
        if frame is None:
            return None, None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return rgb.tobytes(), (w, h)

    def play_audio_chunk(self, pcm_data: bytes):
        self.mouth.play(pcm_data)

    def move_neck(self, direction: str):
        if not self.tilt or not self.pan:
            return "Servos not active"
        moves = {
            "up": lambda: self.tilt.decrement(),
            "down": lambda: self.tilt.increment(),
            "left": lambda: self.pan.increment(),
            "right": lambda: self.pan.decrement(),
            "center": lambda: (self.tilt.set_position(0.0), self.pan.set_position(0.0)),
        }
        if direction in moves:
            moves[direction]()
        return f"Neck moved {direction}"

    def close(self):
        self.ears.close()
        self.mouth.close()
        self.eyes.stop()
        if self.oled:
            self.oled.clear()


# ─────────────────────────────────────────────────────────
#  LLM Tools — called by Gemini via pipecat
# ─────────────────────────────────────────────────────────

def create_tool_functions(hw: RobotHardwareTools):
    from pipecat.services.llm_service import FunctionCallParams

    async def set_mood(params: FunctionCallParams):
        """Change the robot's facial expression / mood on the OLED eyes.
        Available moods: default, tired, angry, happy, frozen, scary, curious."""
        mood = params.arguments.get("mood", "default")
        hw.oled.set_mood(mood)
        await params.result_callback({"status": "ok", "mood": mood})

    async def look_at(params: FunctionCallParams):
        """Move the robot's eyes to look in a direction.
        Directions: N, NE, E, SE, S, SW, W, NW, center."""
        direction = params.arguments.get("direction", "center")
        hw.oled.set_position(direction)
        await params.result_callback({"status": "ok", "direction": direction})

    async def eye_action(params: FunctionCallParams):
        """Trigger a one-shot eye animation.
        Actions: blink, laugh, confuse, wink_left, wink_right."""
        action = params.arguments.get("action", "blink")
        if action == "blink":
            hw.oled.blink()
        elif action == "laugh":
            hw.oled.laugh()
        elif action == "confuse":
            hw.oled.confuse()
        elif action == "wink_left":
            hw.oled.blink(left=True, right=False)
        elif action == "wink_right":
            hw.oled.blink(left=False, right=True)
        await params.result_callback({"status": "ok", "action": action})

    async def move_neck(params: FunctionCallParams):
        """Move the robot's neck. Directions: up, down, left, right, center."""
        direction = params.arguments.get("direction", "center")
        result = hw.move_neck(direction)
        await params.result_callback({"status": "ok", "result": result})

    async def get_visual_context(params: FunctionCallParams):
        """Capture a photo from the robot's camera."""
        frame_b64 = hw.get_camera_frame()
        await params.result_callback({"image_data": frame_b64 or "no frame"})

    async def debug_log(params: FunctionCallParams):
        """Print a debug message to the console."""
        msg = params.arguments.get("message", "")
        print(f"[AI {datetime.now().strftime('%H:%M:%S')}] {msg}")
        await params.result_callback({"status": "logged"})

    return {
        "set_mood": set_mood,
        "look_at": look_at,
        "eye_action": eye_action,
        "move_neck": move_neck,
        "get_visual_context": get_visual_context,
        "debug_log": debug_log,
    }


def register_tools(llm, hw: RobotHardwareTools):
    tools = create_tool_functions(hw)
    for name, func in tools.items():
        llm.register_function(name, func)
    print(f"[INFO] Registered {len(tools)} tools: {', '.join(tools.keys())}")
