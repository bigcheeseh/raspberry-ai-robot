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

    def move_neck(self, direction: str, steps: int = 1):
        """Move neck by direction. Each step is ~0.05 servo units."""
        if not self.tilt or not self.pan:
            return "Servos not active"
        for _ in range(steps):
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
        return f"Neck moved {direction} x{steps}, pos=({self.pan.current_pos:.2f}, {self.tilt.current_pos:.2f})"

    def set_neck_position(self, pan: float = None, tilt: float = None):
        """Set exact servo positions. Range: -1.0 (left/up) to 1.0 (right/down)."""
        if pan is not None and self.pan:
            self.pan.set_position(pan)
        if tilt is not None and self.tilt:
            self.tilt.set_position(tilt)
        return f"Neck at pan={self.pan.current_pos:.2f} tilt={self.tilt.current_pos:.2f}"

    def nod(self):
        """Quick nod (yes) animation."""
        import time
        if not self.tilt:
            return "Tilt servo not active"
        orig = self.tilt.current_pos
        for pos in [orig - 0.15, orig + 0.1, orig - 0.1, orig]:
            self.tilt.set_position(pos)
            time.sleep(0.15)
        return "Nodded"

    def shake(self):
        """Quick shake (no) animation."""
        import time
        if not self.pan:
            return "Pan servo not active"
        orig = self.pan.current_pos
        for pos in [orig - 0.15, orig + 0.15, orig - 0.1, orig]:
            self.pan.set_position(pos)
            time.sleep(0.15)
        return "Shook head"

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
        """Move the robot's neck incrementally.
        direction: up, down, left, right, center.
        steps: how many steps to move (1-10, default 1). Each step ≈ 3°."""
        direction = params.arguments.get("direction", "center")
        steps = int(params.arguments.get("steps", 1))
        result = hw.move_neck(direction, steps=max(1, min(10, steps)))
        await params.result_callback({"status": "ok", "result": result})

    async def set_neck_position(params: FunctionCallParams):
        """Set exact neck servo positions.
        pan: left-right, -1.0 (full left) to 1.0 (full right). 0 = center.
        tilt: up-down, -1.0 (full up) to 1.0 (full down). 0 = center."""
        pan = params.arguments.get("pan")
        tilt = params.arguments.get("tilt")
        pan_f = float(pan) if pan is not None else None
        tilt_f = float(tilt) if tilt is not None else None
        result = hw.set_neck_position(pan=pan_f, tilt=tilt_f)
        await params.result_callback({"status": "ok", "result": result})

    async def neck_gesture(params: FunctionCallParams):
        """Perform a neck gesture animation.
        gesture: 'nod' (yes) or 'shake' (no)."""
        gesture = params.arguments.get("gesture", "nod")
        if gesture == "nod":
            result = hw.nod()
        elif gesture == "shake":
            result = hw.shake()
        else:
            result = f"Unknown gesture: {gesture}"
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
        "set_neck_position": set_neck_position,
        "neck_gesture": neck_gesture,
        "get_visual_context": get_visual_context,
        "debug_log": debug_log,
    }


def register_tools(llm, hw: RobotHardwareTools):
    tools = create_tool_functions(hw)
    for name, func in tools.items():
        llm.register_function(name, func)
    print(f"[INFO] Registered {len(tools)} tools: {', '.join(tools.keys())}")
