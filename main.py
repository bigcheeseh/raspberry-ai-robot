#!/usr/bin/env python3
"""
Robot Control — main entry point.

Presents an interactive menu to choose between:
  1. Gemini Live  — multimodal voice + camera (pipecat pipeline)
  2. Local LLM    — text chat via OpenAI-compatible API (e.g. vLLM on your PC)
  3. Manual        — direct tool execution from terminal (no LLM)
  4. Stop & Exit
"""

import asyncio
import os
import sys
from pathlib import Path

# Ensure project root
_project_root = str(Path(__file__).resolve().parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
os.chdir(_project_root)

from dotenv import load_dotenv
load_dotenv()

# ─── Shared hardware (lazy-init so menu appears instantly) ───

_hw = None          # RobotHardware instance (shared across modes)
_face = None
_eyes = None


def _init_hardware():
    """Initialize hardware once and reuse across modes."""
    global _hw, _face, _eyes
    if _hw is not None:
        return _hw

    from face.face import Face
    from eyes.eyes import Eyes
    from ai.tools import RobotHardware

    print("🔌 Initializing hardware (face + eyes + servos)...")
    _face = Face()
    _eyes = Eyes()
    _hw = RobotHardware(face=_face, eyes=_eyes)
    print("✅ Hardware ready.\n")
    return _hw


def _cleanup_hardware():
    """Cleanup hardware on exit."""
    global _hw, _face, _eyes
    if _eyes:
        try:
            _eyes.stop()
        except Exception:
            pass
    if _face:
        try:
            _face.clear()
        except Exception:
            pass
    _hw = None
    _face = None
    _eyes = None


# ─── Mode runners ───

def run_gemini():
    """Launch Gemini Live multimodal pipeline (existing ai/ai.py)."""
    print("\n🚀 Starting Gemini Live mode...")
    from ai.ai import main as gemini_main
    asyncio.run(gemini_main())


def run_local_llm():
    """Launch local LLM pipeline (VAD → base64 audio → REST API → streaming audio)."""
    print("\n🚀 Starting Local LLM mode (native audio via REST API)...")
    print(f"   LLM: {os.getenv('LOCAL_LLM_IP', '192.168.1.151')}:{os.getenv('LOCAL_LLM_PORT', '8000')}")
    print(f"   Model: {os.getenv('LOCAL_LLM_MODEL', 'google/gemma-4-9b-it')}")
    from ai.local_llm import main as local_llm_main
    asyncio.run(local_llm_main())


def run_manual():
    """Launch manual control mode."""
    hw = _init_hardware()
    from ai.manual import run_manual as _run
    _run(hw)


def run_stop():
    """Stop the robot (center servos, reset face). Only if hardware is initialized."""
    if _hw is not None:
        from ai.tools import stop_robot
        stop_robot(_hw)
    else:
        print("  (no hardware initialized — nothing to stop)")


# ─── Menu ───

MENU = """
\033[1m╔══════════════════════════════════════╗
║        🤖  Robot Control Menu        ║
╠══════════════════════════════════════╣
║  1 │ Gemini Live  (voice + camera)   ║
║  2 │ Local LLM    (voice + camera)   ║
║  3 │ Manual       (direct control)   ║
║  4 │ Stop robot                      ║
║  5 │ Exit                            ║
╚══════════════════════════════════════╝\033[0m"""

LOCAL_LLM_INFO = (
    f"     LLM: {os.getenv('LOCAL_LLM_IP', '192.168.1.151')}:"
    f"{os.getenv('LOCAL_LLM_PORT', '8000')}  "
    f"model={os.getenv('LOCAL_LLM_MODEL', 'google/gemma-4-9b-it')}"
)


def main():
    print(MENU)
    print(LOCAL_LLM_INFO)
    print()

    while True:
        try:
            choice = input("\033[1mSelect mode [1-5]:\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            choice = "5"

        if choice == "1":
            try:
                run_gemini()
            except KeyboardInterrupt:
                print("\n⏹  Gemini mode interrupted.")
            except Exception as e:
                print(f"❌ Gemini error: {e}")
            print(MENU)

        elif choice == "2":
            try:
                run_local_llm()
            except KeyboardInterrupt:
                print("\n⏹  Local LLM mode interrupted.")
            except Exception as e:
                print(f"❌ Local LLM error: {e}")
            print(MENU)

        elif choice == "3":
            try:
                run_manual()
            except KeyboardInterrupt:
                print("\n⏹  Manual mode interrupted.")
            except Exception as e:
                print(f"❌ Manual mode error: {e}")
            print(MENU)

        elif choice == "4":
            run_stop()

        elif choice in ("5", "q", "quit", "exit"):
            print("👋 Shutting down...")
            run_stop()
            _cleanup_hardware()
            print("Bye!")
            break

        else:
            print("  ❓ Invalid choice. Enter 1-5.")


if __name__ == "__main__":
    main()
