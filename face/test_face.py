"""
Test script for Face (SSD1327 monochrome OLED).
Cycles through moods, positions, and animations.

Usage:
    python face/test_face.py
"""

import sys
import time
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face.face import Face, MOODS, DIRS


def test_moods(face: Face):
    """Cycle through all moods, 3s each."""
    print("\n=== Testing moods ===")
    for mood in MOODS:
        print(f"  mood: {mood}")
        face.set_mood(mood)
        time.sleep(3)
    face.set_mood("default")


def test_positions(face: Face):
    """Cycle through all eye positions, 1.5s each."""
    print("\n=== Testing positions ===")
    for direction in DIRS:
        print(f"  look: {direction}")
        face.set_position(direction)
        time.sleep(1.5)
    face.set_position("center")


def test_animations(face: Face):
    """Test one-shot animations."""
    print("\n=== Testing animations ===")

    print("  blink (both)")
    face.blink()
    time.sleep(1)

    print("  wink left")
    face.blink(left=True, right=False)
    time.sleep(1)

    print("  wink right")
    face.blink(left=False, right=True)
    time.sleep(1)

    print("  laugh")
    face.laugh()
    time.sleep(1)

    print("  confuse")
    face.confuse()
    time.sleep(1)


def test_compat(face: Face):
    """Test backward-compat methods (set_animation, load_animation)."""
    print("\n=== Testing backward compat ===")

    print("  set_animation('speaking')")
    face.set_animation("speaking")
    time.sleep(2)

    print("  set_animation('idle')")
    face.set_animation("idle")
    time.sleep(2)

    print("  load_animation (no-op)")
    face.load_animation("test", "/fake/path")


def main():
    print("Initializing Face on SSD1327...")
    face = Face()

    if not face.active:
        print("[ERROR] OLED not active — check wiring / SPI config.")
        sys.exit(1)

    print("Face active! Running tests (Ctrl+C to stop)...\n")
    time.sleep(2)  # let eyes open

    try:
        test_moods(face)
        test_positions(face)
        test_animations(face)
        test_compat(face)
        print("\n=== All tests done! Idling... ===")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        face.clear()
        print("Done.")


if __name__ == "__main__":
    main()
