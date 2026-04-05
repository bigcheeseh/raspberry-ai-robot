"""
Standalone test for the Mouth class.
Plays a 440Hz sine tone through the Bluetooth speaker for 2 seconds.

Usage:
    source venv/bin/activate
    python mouth/test_mouth.py
"""

import struct
import math
import time
import sys

# Allow running from the project root
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mouth.mouth import Mouth


def generate_sine(frequency=440, duration=2.0, rate=24000, amplitude=0.4):
    """Generate a sine wave as raw PCM16 mono bytes."""
    n_samples = int(rate * duration)
    pcm = bytearray(n_samples * 2)
    for i in range(n_samples):
        val = int(32767 * amplitude * math.sin(2 * math.pi * frequency * i / rate))
        struct.pack_into("<h", pcm, i * 2, val)
    return bytes(pcm)


def main():
    print("=== Mouth Speaker Test ===")
    print("Target: PipeWire sink 81 (8Bitdo Cude Bluetooth)")
    print()

    # Open mouth without an OLED face
    mouth = Mouth(face=None, sink_target="81")

    if not mouth._active:
        print("[FAIL] Could not open audio stream. Check PipeWire and Bluetooth.")
        return

    print("Generating 440 Hz tone (2 seconds)...")
    pcm = generate_sine(frequency=440, duration=2.0)

    # Send in 100ms chunks to simulate streaming (same as Gemini API)
    chunk_size = Mouth.SAMPLE_RATE * Mouth.SAMPLE_WIDTH // 10  # 100ms
    total_chunks = (len(pcm) + chunk_size - 1) // chunk_size

    for i, offset in enumerate(range(0, len(pcm), chunk_size)):
        chunk = pcm[offset : offset + chunk_size]
        rms = Mouth._compute_rms(chunk)
        mouth.play(chunk)
        bar = "█" * int(rms / 1000)
        print(f"  Chunk {i+1:2d}/{total_chunks}  RMS={rms:5.0f}  {bar}")

    # Let the last chunk finish playing
    time.sleep(0.5)
    mouth.close()

    print()
    print("✓ Test complete. Did you hear a beep from the Bluetooth speaker?")


if __name__ == "__main__":
    main()
