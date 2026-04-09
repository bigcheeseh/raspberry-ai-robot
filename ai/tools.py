"""
Robot hardware + LLM tool definitions.
Tool schemas defined with zon (validation) + FunctionSchema (LLM interface).
"""

from datetime import datetime
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import zon

from face.face import Face
from eyes.eyes import Eyes
from mouth.mouth import Mouth
from ears.ears import Ears
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema


# ─────────────────────────────────────────────────────────
#  Hardware
# ─────────────────────────────────────────────────────────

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
        if pan is not None and self.pan:
            self.pan.set_position(pan)
        if tilt is not None and self.tilt:
            self.tilt.set_position(tilt)
        return f"Neck at pan={self.pan.current_pos:.2f} tilt={self.tilt.current_pos:.2f}"

    def nod(self):
        import time
        if not self.tilt:
            return "Tilt servo not active"
        orig = self.tilt.current_pos
        for pos in [orig - 0.15, orig + 0.1, orig - 0.1, orig]:
            self.tilt.set_position(pos)
            time.sleep(0.15)
        return "Nodded"

    def shake(self):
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
#  Tool Definition — zon schema + JSON Schema + handler
# ─────────────────────────────────────────────────────────

@dataclass
class ToolDef:
    """Single tool: name, description, zon validator, JSON Schema props, handler."""
    name: str
    description: str
    validator: zon.Zon                  # zon schema for runtime validation
    properties: Dict[str, Any]          # JSON Schema properties for LLM
    required: List[str]                 # required param names
    handler: Callable = None            # async handler (set during registration)

    def to_function_schema(self) -> FunctionSchema:
        return FunctionSchema(
            name=self.name,
            description=self.description,
            properties=self.properties,
            required=self.required,
        )

    def validate(self, args: dict) -> dict:
        """Validate & return args. On failure, return args as-is with a warning."""
        ok, result = self.validator.safe_validate(args)
        if not ok:
            print(f"[TOOL] {self.name} validation warning: {result}")
            return args  # pass through — LLM may send slightly off types
        return result


# ─────────────────────────────────────────────────────────
#  Tool Definitions
# ─────────────────────────────────────────────────────────

MOODS = ["default", "tired", "angry", "happy", "frozen", "scary", "curious"]
DIRECTIONS_EYE = ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "center"]
EYE_ACTIONS = ["blink", "laugh", "confuse", "wink_left", "wink_right"]
NECK_DIRS = ["up", "down", "left", "right", "center"]
GESTURES = ["nod", "shake"]

TOOLS: List[ToolDef] = [
    ToolDef(
        name="set_mood",
        description="Change the robot's facial expression on the OLED eyes.",
        validator=zon.record({"mood": zon.enum(MOODS)}),
        properties={
            "mood": {
                "type": "string",
                "description": "The mood/expression to show.",
                "enum": MOODS,
            }
        },
        required=["mood"],
    ),
    ToolDef(
        name="look_at",
        description="Move the robot's OLED eyes to look in a direction.",
        validator=zon.record({"direction": zon.enum(DIRECTIONS_EYE)}),
        properties={
            "direction": {
                "type": "string",
                "description": "Direction to look.",
                "enum": DIRECTIONS_EYE,
            }
        },
        required=["direction"],
    ),
    ToolDef(
        name="eye_action",
        description="Trigger a one-shot eye animation on the OLED.",
        validator=zon.record({"action": zon.enum(EYE_ACTIONS)}),
        properties={
            "action": {
                "type": "string",
                "description": "The eye animation to perform.",
                "enum": EYE_ACTIONS,
            }
        },
        required=["action"],
    ),
    ToolDef(
        name="move_neck",
        description="Move the robot's neck incrementally. Each step is about 3 degrees.",
        validator=zon.record({
            "direction": zon.enum(NECK_DIRS),
            "steps": zon.number().min(1).max(10).optional(),
        }),
        properties={
            "direction": {
                "type": "string",
                "description": "Direction to move the neck.",
                "enum": NECK_DIRS,
            },
            "steps": {
                "type": "integer",
                "description": "Number of steps to move (1-10). Default 1.",
            },
        },
        required=["direction"],
    ),
    ToolDef(
        name="set_neck_position",
        description="Set exact neck servo positions for precise head positioning.",
        validator=zon.record({
            "pan": zon.number().min(-1.0).max(1.0).optional(),
            "tilt": zon.number().min(-1.0).max(1.0).optional(),
        }),
        properties={
            "pan": {
                "type": "number",
                "description": "Left-right: -1.0 = full left, 0 = center, 1.0 = full right.",
            },
            "tilt": {
                "type": "number",
                "description": "Up-down: -1.0 = full up, 0 = center, 1.0 = full down.",
            },
        },
        required=[],
    ),
    ToolDef(
        name="neck_gesture",
        description="Perform a neck gesture animation — nod for yes, shake for no.",
        validator=zon.record({"gesture": zon.enum(GESTURES)}),
        properties={
            "gesture": {
                "type": "string",
                "description": "The gesture to perform.",
                "enum": GESTURES,
            }
        },
        required=["gesture"],
    ),
    ToolDef(
        name="get_visual_context",
        description="Capture a photo from the robot's camera and return it as base64 JPEG.",
        validator=zon.record({}),
        properties={},
        required=[],
    ),
    ToolDef(
        name="debug_log",
        description="Print a debug message to the robot's console (not spoken to user).",
        validator=zon.record({"message": zon.string()}),
        properties={
            "message": {
                "type": "string",
                "description": "The debug message to log.",
            }
        },
        required=["message"],
    ),
]

# Index by name for quick lookup
_TOOLS_BY_NAME: Dict[str, ToolDef] = {t.name: t for t in TOOLS}


def get_tools_schema() -> ToolsSchema:
    """Return ToolsSchema (JSON Schema) to pass to LLM constructor."""
    return ToolsSchema(standard_tools=[t.to_function_schema() for t in TOOLS])


# ─────────────────────────────────────────────────────────
#  Tool Handlers — called by Gemini via pipecat
# ─────────────────────────────────────────────────────────

def register_tools(llm, hw: RobotHardwareTools):
    """Create handler functions and register them with the LLM."""
    from pipecat.services.llm_service import FunctionCallParams

    async def set_mood(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["set_mood"].validate(params.arguments)
        mood = args.get("mood", "default")
        hw.oled.set_mood(mood)
        await params.result_callback({"status": "ok", "mood": mood})

    async def look_at(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["look_at"].validate(params.arguments)
        direction = args.get("direction", "center")
        hw.oled.set_position(direction)
        await params.result_callback({"status": "ok", "direction": direction})

    async def eye_action(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["eye_action"].validate(params.arguments)
        action = args.get("action", "blink")
        actions = {
            "blink": lambda: hw.oled.blink(),
            "laugh": lambda: hw.oled.laugh(),
            "confuse": lambda: hw.oled.confuse(),
            "wink_left": lambda: hw.oled.blink(left=True, right=False),
            "wink_right": lambda: hw.oled.blink(left=False, right=True),
        }
        if action in actions:
            actions[action]()
        await params.result_callback({"status": "ok", "action": action})

    async def move_neck(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["move_neck"].validate(params.arguments)
        direction = args.get("direction", "center")
        steps = int(args.get("steps", 1))
        result = hw.move_neck(direction, steps=max(1, min(10, steps)))
        await params.result_callback({"status": "ok", "result": result})

    async def set_neck_position(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["set_neck_position"].validate(params.arguments)
        pan = args.get("pan")
        tilt = args.get("tilt")
        pan_f = float(pan) if pan is not None else None
        tilt_f = float(tilt) if tilt is not None else None
        result = hw.set_neck_position(pan=pan_f, tilt=tilt_f)
        await params.result_callback({"status": "ok", "result": result})

    async def neck_gesture(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["neck_gesture"].validate(params.arguments)
        gesture = args.get("gesture", "nod")
        if gesture == "nod":
            result = hw.nod()
        elif gesture == "shake":
            result = hw.shake()
        else:
            result = f"Unknown gesture: {gesture}"
        await params.result_callback({"status": "ok", "result": result})

    async def get_visual_context(params: FunctionCallParams):
        frame_b64 = hw.get_camera_frame()
        await params.result_callback({"image_data": frame_b64 or "no frame"})

    async def debug_log(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["debug_log"].validate(params.arguments)
        msg = args.get("message", "")
        print(f"[AI {datetime.now().strftime('%H:%M:%S')}] {msg}")
        await params.result_callback({"status": "logged"})

    handlers = {
        # "set_mood": set_mood,
        # "look_at": look_at,
        # "eye_action": eye_action,
        "move_neck": move_neck,
        "set_neck_position": set_neck_position,
        "neck_gesture": neck_gesture,
        "get_visual_context": get_visual_context,
        "debug_log": debug_log,
    }

    for name, func in handlers.items():
        llm.register_function(name, func)
    print(f"[INFO] Registered {len(handlers)} tools: {', '.join(handlers.keys())}")
