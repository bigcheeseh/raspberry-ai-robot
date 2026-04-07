"""Test RoboEyes face on OLED — cycles through moods, positions, animations."""
import time
import sys
sys.path.insert(0, "/home/pi/robot")
from face.face import Face

face = Face()
time.sleep(2)  # let eyes open

print("--- Moods ---")
for mood in ["happy", "angry", "tired", "scary", "frozen", "curious", "default"]:
    print(f"  {mood}")
    face.set_mood(mood)
    time.sleep(2)

print("--- Positions ---")
for d in ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "center"]:
    print(f"  look {d}")
    face.set_position(d)
    time.sleep(1)

print("--- Actions ---")
face.set_mood("default")
time.sleep(0.5)

print("  blink")
face.blink()
time.sleep(1.5)

print("  laugh")
face.laugh()
time.sleep(1.5)

print("  confuse")
face.confuse()
time.sleep(1.5)

print("  wink left")
face.blink(left=True, right=False)
time.sleep(1.5)

print("  wink right")
face.blink(left=False, right=True)
time.sleep(1.5)

print("Done — idle mode running. Ctrl+C to exit.")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    face.clear()
    print("Bye.")
