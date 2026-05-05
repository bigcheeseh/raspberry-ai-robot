"""
Manual control mode — execute robot tools directly from the terminal (no LLM).
"""

import json
import os
import sys
from pathlib import Path

# Ensure project root is on path
_project_root = str(Path(__file__).resolve().parent.parent)
_ai_dir = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _ai_dir]
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
os.chdir(_project_root)

from ai.tools import (
    RobotHardware,
    TOOLS,
    _TOOLS_BY_NAME,
    execute_tool,
    stop_robot,
)


def _print_tools_help():
    """Print all available tools with their parameters."""
    print("\n\033[1m── Available Tools ──\033[0m\n")
    for t in TOOLS:
        params = ", ".join(t.required) if t.required else "(no required params)"
        optional = [k for k in t.properties if k not in t.required]
        opt_str = f"  optional: {', '.join(optional)}" if optional else ""
        print(f"  \033[96m{t.name}\033[0m  — {t.description}")
        print(f"    required: {params}{opt_str}")
        # Show enum values for quick reference
        for pname, pdef in t.properties.items():
            if "enum" in pdef:
                print(f"    {pname}: {' | '.join(pdef['enum'])}")
        print()


def _parse_simple_args(text: str) -> dict:
    """Parse 'key=value key2=value2' or JSON string into a dict."""
    text = text.strip()
    if not text:
        return {}

    # Try JSON first
    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    # Fallback: key=value parsing
    args = {}
    for pair in text.split():
        if "=" in pair:
            k, v = pair.split("=", 1)
            # Try to parse numeric values
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
            args[k] = v
        else:
            # Single word — guess it's the first required param of the tool
            args["_positional"] = pair
    return args


def run_manual(hw: RobotHardware):
    """Interactive manual tool control loop."""
    print("\n\033[1m── Manual Control Mode ──\033[0m")
    print("Control the robot directly. Commands:\n")
    print("  \033[96mhelp\033[0m             — list all tools and parameters")
    print("  \033[96m<tool> <args>\033[0m     — run a tool  (e.g.  set_mood mood=happy)")
    print("  \033[96m<tool> {json}\033[0m     — run with JSON args  (e.g.  move_neck {\"direction\":\"up\",\"steps\":3})")
    print("  \033[96mstop\033[0m             — emergency stop (center servos, reset face)")
    print("  \033[96mquit\033[0m             — return to main menu\n")

    # Shortcut aliases for quick use
    ALIASES = {
        "mood": "set_mood",
        "look": "look_at",
        "eye": "eye_action",
        "neck": "move_neck",
        "neckpos": "set_neck_position",
        "gesture": "neck_gesture",
        "cam": "set_camera_mode",
        "camstat": "get_camera_status",
        "log": "debug_log",
    }

    while True:
        try:
            raw = input("\033[93mmanual>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue

        parts = raw.split(None, 1)
        command = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""

        # Built-in commands
        if command in ("quit", "exit", "q"):
            break
        elif command in ("help", "h", "?"):
            _print_tools_help()
            continue
        elif command == "stop":
            stop_robot(hw)
            continue
        elif command == "status":
            result = execute_tool(hw, "get_camera_status", {})
            print(f"  → {json.dumps(result, indent=2)}")
            continue

        # Resolve alias
        tool_name = ALIASES.get(command, command)

        if tool_name not in _TOOLS_BY_NAME:
            print(f"  ❓ Unknown command: '{command}'. Type 'help' for available tools.")
            continue

        # Parse arguments
        tool_def = _TOOLS_BY_NAME[tool_name]
        args = _parse_simple_args(rest)

        # Handle single positional argument — map to first required param
        if "_positional" in args and tool_def.required:
            val = args.pop("_positional")
            args[tool_def.required[0]] = val

        # Check required params
        missing = [r for r in tool_def.required if r not in args]
        if missing:
            print(f"  ⚠  Missing required params: {', '.join(missing)}")
            print(f"     Usage: {tool_name} {' '.join(r + '=<value>' for r in tool_def.required)}")
            continue

        # Execute
        result = execute_tool(hw, tool_name, args)
        print(f"  ✅ {json.dumps(result, ensure_ascii=False)}")

    print("Exiting manual mode.\n")
