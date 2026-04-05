"""
Standalone test for the Ears + Mouth classes.
Records 5 seconds from the USB microphone, then plays it back through the BT speaker.

Usage:
    source venv/bin/activate
    python ears/test_ears.py
"""

import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ears.ears import Ears
from mouth.mouth import Mouth


def main():
    print("=== Ears → Mouth Loopback Test ===")
    print("Mic:     PipeWire source 88 (PCM2902 USB Mic)")
    print("Speaker: PipeWire sink 81 (8Bitdo Cude Bluetooth)")
    print("Format:  PCM16, 24000 Hz, mono")
    print()

    # No AEC for this test (mouth=None) so we record everything
    ears = Ears(mouth=None, source_target="88")

    if not ears._active:
        print("[FAIL] Could not open audio capture. Check PipeWire and USB mic.")
        return

    # --- Phase 1: Record ---
    duration = 5.0
    chunk_duration = ears.chunk_samples / Ears.SAMPLE_RATE
    total_chunks = int(duration / chunk_duration)

    print(f"🎙  RECORDING {duration}s — speak into the mic!")
    print()

    recorded_chunks = []

    for i in range(total_chunks):
        data, rms = ears.listen_raw()

        if data is None:
            continue

        recorded_chunks.append(data)

        bar_len = int(rms / 500)
        bar = "█" * min(bar_len, 40)
        tag = "VOICE" if rms >= Ears.VAD_THRESHOLD else "quiet"
        print(f"  Chunk {i+1:3d}/{total_chunks}  RMS={rms:6.0f}  [{tag}]  {bar}")

    ears.close()

    total_bytes = sum(len(c) for c in recorded_chunks)
    print()
    print(f"  Recorded {len(recorded_chunks)} chunks ({total_bytes} bytes)")

    if not recorded_chunks:
        print("[FAIL] No audio captured!")
        return

    # --- Phase 2: Playback ---
    print()
    print("🔊  PLAYING BACK through Bluetooth speaker...")
    print()

    mouth = Mouth(face=None, sink_target="81")

    if not mouth._active:
        print("[FAIL] Could not open audio stream. Check PipeWire and Bluetooth.")
        return

    for i, chunk in enumerate(recorded_chunks):
        rms = Mouth._compute_rms(chunk)
        mouth.play(chunk)
        bar_len = int(rms / 500)
        bar = "█" * min(bar_len, 40)
        print(f"  Chunk {i+1:3d}/{len(recorded_chunks)}  RMS={rms:6.0f}  {bar}")

    time.sleep(0.5)
    mouth.close()

    print()
    print("✓ Test complete. Did you hear your voice from the Bluetooth speaker?")


if __name__ == "__main__":
    main()
