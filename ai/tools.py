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
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema


# ─────────────────────────────────────────────────────────
#  Hardware reference holder for tools
# ─────────────────────────────────────────────────────────

class RobotHardware:
    """Holds references to hardware owned by the transport."""

    def __init__(self, face: Face, eyes: Eyes):
        self.face = face
        self.eyes = eyes
        self.tilt = eyes.tilt_servo
        self.pan = eyes.pan_servo

    def get_camera_frame(self):
        return self.eyes.get_frame_b64()

    # ── Neck movement ──

    def move_neck(self, direction: str, steps: int = 1):
        if not self.tilt or not self.pan:
            return "Servos not active"
        if direction == "up":
            self.tilt.move(steps)
        elif direction == "down":
            self.tilt.move(-steps)
        elif direction == "left":
            self.pan.move(-steps)
        elif direction == "right":
            self.pan.move(steps)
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

    # ── Camera Eyes modes ──

    def set_camera_mode(self, mode: str, target: str = None):
        print("camera mode", mode)
        """Switch camera tracking mode."""
        if mode == "face":
            self.eyes.face_focus()
            return f"Camera mode: face tracking. Current pos=({self.pan.current_pos:.2f}, {self.tilt.current_pos:.2f})"
        elif mode == "object":
            if not target:
                return "Error: 'target' required for object mode (e.g. cat, dog, person)"
            self.eyes.object_focus(target)
            return f"Camera mode: tracking '{target}'. Current pos=({self.pan.current_pos:.2f}, {self.tilt.current_pos:.2f})"
        elif mode == "search":
            search_target = target or "face"
            self.eyes.search(search_target)
            return f"Camera mode: searching for '{search_target}'. Current pos=({self.pan.current_pos:.2f}, {self.tilt.current_pos:.2f})"
        elif mode == "idle":
            self.eyes.idle()
            return f"Camera mode: idle (auto-detect). Current pos=({self.pan.current_pos:.2f}, {self.tilt.current_pos:.2f})"
        else:
            return f"Unknown mode: {mode}"

    def get_camera_status(self):
        """Return current camera mode and servo positions."""
        return {
            "mode": self.eyes.mode,
            "pan": round(self.pan.current_pos, 2),
            "tilt": round(self.tilt.current_pos, 2),
            "target_class": self.eyes.target_class,
            "search_target": self.eyes.search_target,
        }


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
CAMERA_MODES = ["face", "object", "search", "idle"]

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
                "description": "Up-down: 1.0 = full up, 0 = center, -1.0 = full down.",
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
        name="set_camera_mode",
        description=(
            "Control the robot's camera tracking behaviour. "
            "Modes: 'face' = track nearest face, 'object' = track a specific object (requires target), "
            "'search' = actively scan the room looking for a target, 'idle' = passive auto-detect and follow."
        ),
        validator=zon.record({
            "mode": zon.enum(CAMERA_MODES),
            "target": zon.string().optional(),
        }),
        properties={
            "mode": {
                "type": "string",
                "description": "Camera tracking mode.",
                "enum": CAMERA_MODES,
            },
            "target": {
                "type": "string",
                "description": (
                    "Target to track or search for. Required for 'object' mode, optional for 'search' "
                    "(defaults to 'face'). Examples: 'cat', 'dog', 'person', 'face'."
                ),
            },
        },
        required=["mode"],
    ),
    ToolDef(
        name="get_camera_status",
        description="Get the current camera tracking mode, servo positions, and what is being tracked.",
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


def get_openai_tools_schema() -> List[Dict[str, Any]]:
    """Return tools in OpenAI function-calling format (for local LLM / vLLM)."""
    result = []
    for t in TOOLS:
        result.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": {
                    "type": "object",
                    "properties": t.properties,
                    "required": t.required,
                },
            },
        })
    return result


# ─────────────────────────────────────────────────────────
#  Direct tool execution (no pipecat, for manual / local LLM)
# ─────────────────────────────────────────────────────────

def execute_tool(hw: RobotHardware, name: str, args: dict) -> dict:
    """Execute a tool directly on hardware. Returns result dict."""
    if name not in _TOOLS_BY_NAME:
        return {"error": f"Unknown tool: {name}"}

    tool_def = _TOOLS_BY_NAME[name]
    args = tool_def.validate(args)

    if name == "set_mood":
        mood = args.get("mood", "default")
        hw.face.set_mood(mood)
        return {"status": "ok", "mood": mood}

    elif name == "look_at":
        direction = args.get("direction", "center")
        hw.face.set_position(direction)
        return {"status": "ok", "direction": direction}

    elif name == "eye_action":
        action = args.get("action", "blink")
        action_map = {
            "blink": lambda: hw.face.blink(),
            "laugh": lambda: hw.face.laugh(),
            "confuse": lambda: hw.face.confuse(),
            "wink_left": lambda: hw.face.blink(left=True, right=False),
            "wink_right": lambda: hw.face.blink(left=False, right=True),
        }
        if action in action_map:
            action_map[action]()
        return {"status": "ok", "action": action}

    elif name == "move_neck":
        direction = args.get("direction", "center")
        steps = int(args.get("steps", 1))
        result = hw.move_neck(direction, steps=max(1, min(10, steps)))
        return {"status": "ok", "result": result}

    elif name == "set_neck_position":
        pan = args.get("pan")
        tilt = args.get("tilt")
        pan_f = float(pan) if pan is not None else None
        tilt_f = float(tilt) if tilt is not None else None
        result = hw.set_neck_position(pan=pan_f, tilt=tilt_f)
        return {"status": "ok", "result": result}

    elif name == "neck_gesture":
        gesture = args.get("gesture", "nod")
        if gesture == "nod":
            result = hw.nod()
        elif gesture == "shake":
            result = hw.shake()
        else:
            result = f"Unknown gesture: {gesture}"
        return {"status": "ok", "result": result}

    elif name == "set_camera_mode":
        mode = args.get("mode", "idle")
        target = args.get("target")
        result = hw.set_camera_mode(mode, target=target)
        return {"status": "ok", "result": result}

    elif name == "get_camera_status":
        status = hw.get_camera_status()
        return {"status": "ok", **status}

    elif name == "debug_log":
        msg = args.get("message", "")
        print(f"[DEBUG {datetime.now().strftime('%H:%M:%S')}] {msg}")
        return {"status": "logged"}

    return {"error": f"No handler for: {name}"}


def stop_robot(hw: RobotHardware):
    """Emergency stop — center servos, reset face, idle camera."""
    try:
        hw.set_neck_position(pan=0.0, tilt=0.0)
    except Exception:
        pass
    try:
        hw.face.set_mood("default")
        hw.face.set_position("center")
    except Exception:
        pass
    try:
        hw.set_camera_mode("idle")
    except Exception:
        pass
    print("🛑 Robot stopped — servos centered, face reset, camera idle.")


# ─────────────────────────────────────────────────────────
#  Tool Handlers — called by Gemini via pipecat
# ─────────────────────────────────────────────────────────

def register_tools(llm, hw: RobotHardware):
    """Create handler functions and register them with the LLM."""
    from pipecat.services.llm_service import FunctionCallParams

    async def set_mood(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["set_mood"].validate(params.arguments)
        mood = args.get("mood", "default")
        hw.face.set_mood(mood)
        await params.result_callback({"status": "ok", "mood": mood})

    async def look_at(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["look_at"].validate(params.arguments)
        direction = args.get("direction", "center")
        hw.face.set_position(direction)
        await params.result_callback({"status": "ok", "direction": direction})

    async def eye_action(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["eye_action"].validate(params.arguments)
        action = args.get("action", "blink")
        actions = {
            "blink": lambda: hw.face.blink(),
            "laugh": lambda: hw.face.laugh(),
            "confuse": lambda: hw.face.confuse(),
            "wink_left": lambda: hw.face.blink(left=True, right=False),
            "wink_right": lambda: hw.face.blink(left=False, right=True),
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

    async def set_camera_mode(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["set_camera_mode"].validate(params.arguments)
        mode = args.get("mode", "idle")
        target = args.get("target")
        result = hw.set_camera_mode(mode, target=target)
        await params.result_callback({"status": "ok", "result": result})

    async def get_camera_status(params: FunctionCallParams):
        status = hw.get_camera_status()
        await params.result_callback({"status": "ok", **status})

    async def debug_log(params: FunctionCallParams):
        args = _TOOLS_BY_NAME["debug_log"].validate(params.arguments)
        msg = args.get("message", "")
        print(f"[AI {datetime.now().strftime('%H:%M:%S')}] {msg}")
        await params.result_callback({"status": "logged"})

    handlers = {
        "set_mood": set_mood,
        "look_at": look_at,
        "eye_action": eye_action,
        "move_neck": move_neck,
        "set_neck_position": set_neck_position,
        "neck_gesture": neck_gesture,
        "set_camera_mode": set_camera_mode,
        "get_camera_status": get_camera_status,
        "debug_log": debug_log,
    }

    for name, func in handlers.items():
        llm.register_function(name, func)
    print(f"[INFO] Registered {len(handlers)} tools: {', '.join(handlers.keys())}")
