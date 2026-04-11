"""
Interactive test for Eyes tracking modes.

Commands:
  face          — track faces only
  obj <name>    — track a specific object class (e.g. obj cat, obj dog)
  search <t>    — scan for target: face, any, or class name (default: face)
  idle          — passive detect + auto-follow (default mode)
  classes       — list all available YOLO class names
  status        — show current mode, servo positions, and state
  center        — center both servos
  q             — quit

Default behaviour (idle):
  Detects faces/objects → follows → scans 2x if lost → back to idle.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eyes.eyes import Eyes


def main():
    print("Initializing Eyes (camera + models)...")
    eyes = Eyes()
    print("Ready! Starting in idle mode (auto-detect + follow).\n")
    print(__doc__)

    try:
        while True:
            raw = input("eyes> ").strip().lower()
            if not raw:
                continue

            parts = raw.split()
            cmd = parts[0]
            arg = parts[1] if len(parts) > 1 else None

            if cmd == "face":
                eyes.face_focus()
                print("[MODE] face — tracking faces only")

            elif cmd == "obj":
                if not arg:
                    print("Usage: obj <class_name>  (e.g. obj cat)")
                    continue
                eyes.object_focus(arg)
                print(f"[MODE] object — tracking '{arg}'")

            elif cmd == "search":
                target = arg or "face"
                eyes.search(target)
                print(f"[MODE] search — scanning for '{target}'")

            elif cmd == "idle":
                eyes.idle()
                print("[MODE] idle — passive detect + auto-follow")

            elif cmd == "classes":
                names = sorted(eyes._class_map.keys())
                print(f"Available classes ({len(names)}):")
                for i in range(0, len(names), 8):
                    print("  " + ", ".join(names[i:i + 8]))

            elif cmd == "status":
                print(f"  mode:            {eyes.mode}")
                print(f"  pan:             {eyes.pan_servo.current_pos:.2f}")
                print(f"  tilt:            {eyes.tilt_servo.current_pos:.2f}")
                print(f"  was_tracking:    {eyes._was_tracking}")
                print(f"  scan_sweeps:     {eyes.scan_sweeps}/{eyes.MAX_SCAN_SWEEPS}")
                if eyes.mode == eyes.MODE_OBJECT:
                    print(f"  target_class:    {eyes.target_class}")
                elif eyes.mode == eyes.MODE_SEARCH:
                    print(f"  search_target:   {eyes.search_target}")
                    print(f"  return_mode:     {eyes._return_mode}")

            elif cmd == "center":
                eyes.pan_servo.set_position(0.0)
                eyes.tilt_servo.set_position(0.0)
                print("Centered both servos")

            elif cmd in ("q", "quit", "exit"):
                break

            else:
                print(f"Unknown command: {cmd}")
                print("Commands: face, obj <name>, search <target>, idle, classes, status, center, q")

    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        eyes.stop()
        print("Done.")


if __name__ == "__main__":
    main()
