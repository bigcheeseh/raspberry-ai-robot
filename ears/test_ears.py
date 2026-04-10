"""
Microphone test — uses the SAME Ears class and read_chunk() method as the AI pipeline.

Records 5 seconds from the USB mic via Ears.read_chunk(),
then plays it back through the BT speaker via Mouth.write().

These are the exact same calls used by:
  - RobotInputTransport._mic_loop() → ears.read_chunk()
  - RobotOutputTransport.write_audio_frame() → mouth.write()

Usage:
    source venv/bin/activate
    python ears/test_ears.py
"""

import struct
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ears.ears import Ears
from mouth.mouth import Mouth


RECORD_SECONDS = 5
PLAYBACK_GAIN = 8  # Mic records at low volume for SNR — amplify for playback


def compute_rms(pcm_data: bytes) -> float:
    """RMS of PCM16 audio."""
    n = len(pcm_data) // 2
    if n == 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm_data)
    return (sum(s * s for s in samples) / n) ** 0.5


def amplify(pcm_data: bytes, gain: int) -> bytes:
    """Amplify PCM16 audio by gain factor, clamp to int16 range."""
    n = len(pcm_data) // 2
    samples = struct.unpack(f"<{n}h", pcm_data)
    amplified = [max(-32768, min(32767, s * gain)) for s in samples]
    return struct.pack(f"<{n}h", *amplified)


def main():
    print("=" * 60)
    print("  Ears → Mouth Loopback Test")
    print("  Uses SAME classes/methods as AI pipeline")
    print(f"  Format: PCM16, 24000 Hz, mono")
    print(f"  Chunk size: {Ears.CHUNK_SIZE} bytes (~85ms)")
    print(f"  Playback gain: {PLAYBACK_GAIN}x")
    print("=" * 60)
    print()

    # --- 1. Open mic (same as RobotTransport.__init__) ---
    print("[1/4] Opening microphone (Ears)...")
    ears = Ears()

    if not ears._active:
        print("[FAIL] Could not open mic. Check PipeWire and USB mic.")
        return

    print(f"  ✓ Mic open: node={ears._node}, vol={ears.MIC_VOLUME}")
    print(f"  ✓ pw-cat PID={ears._process.pid}")
    print()

    # --- 2. Record using read_chunk() — same call as _mic_loop ---
    chunk_bytes = ears.CHUNK_SIZE
    bytes_per_sec = ears.SAMPLE_RATE * ears.CHANNELS * 2  # 16-bit = 2 bytes
    chunk_duration = chunk_bytes / bytes_per_sec
    total_chunks = int(RECORD_SECONDS / chunk_duration)

    print(f"[2/4] RECORDING {RECORD_SECONDS}s — speak into the mic!")
    print(f"       ({total_chunks} chunks × {chunk_bytes}B × {chunk_duration:.3f}s each)")
    print()

    recorded = []
    max_rms = 0.0
    dropped = 0

    for i in range(total_chunks):
        # === Same call as ai/transport.py _mic_loop: ears.read_chunk() ===
        data = ears.read_chunk()

        if data is None:
            dropped += 1
            print(f"  Chunk {i+1:3d}/{total_chunks}  [DROPPED]")
            continue

        recorded.append(data)
        rms = compute_rms(data)
        max_rms = max(max_rms, rms)

        bar = "█" * min(int(rms / 100), 50)
        tag = "VOICE" if rms > 500 else "quiet"
        print(f"  Chunk {i+1:3d}/{total_chunks}  RMS={rms:6.0f}  [{tag}]  {bar}")

    ears.close()

    total_bytes = sum(len(c) for c in recorded)
    print()
    print(f"  Recorded: {len(recorded)} chunks, {total_bytes} bytes")
    print(f"  Dropped:  {dropped}")
    print(f"  Peak RMS: {max_rms:.0f}")

    if not recorded:
        print("[FAIL] No audio captured!")
        return

    if max_rms < 500:
        print("[WARN] No speech detected — were you speaking?")

    # --- 3. Open speaker (same as RobotTransport.__init__) ---
    print()
    print("[3/4] Opening speaker (Mouth)...")
    mouth = Mouth()

    if not mouth._active:
        print("[FAIL] Could not open speaker. Check PipeWire and Bluetooth.")
        return

    print(f"  ✓ Speaker open: node={mouth._node}")

    # Boost volume for test
    if mouth._wpctl_id != "0":
        import subprocess
        subprocess.run(["wpctl", "set-volume", mouth._wpctl_id, "0.7"],
                       capture_output=True, timeout=3)
        print("  ✓ Volume boosted to 0.7 for test")

    # --- 4. Playback using write() — same call as write_audio_frame ---
    print()
    print(f"[4/4] PLAYING BACK ({PLAYBACK_GAIN}x amplified)...")
    print()

    for i, chunk in enumerate(recorded):
        loud = amplify(chunk, PLAYBACK_GAIN)
        # === Same call as ai/transport.py write_audio_frame: mouth.write(audio) ===
        mouth.write(loud)
        rms = compute_rms(loud)
        bar = "█" * min(int(rms / 500), 50)
        print(f"  Play {i+1:3d}/{len(recorded)}  RMS={rms:6.0f}  {bar}")

    # Wait for BT speaker buffer to drain
    time.sleep(2.0)

    # Restore volume
    if mouth._wpctl_id != "0":
        subprocess.run(["wpctl", "set-volume", mouth._wpctl_id, "0.3"],
                       capture_output=True, timeout=3)

    mouth.close()

    print()
    print("=" * 60)
    print("  ✓ Test complete.")
    print(f"  Mic volume: {ears.MIC_VOLUME}")
    print(f"  Playback gain: {PLAYBACK_GAIN}x")
    print("  Did you hear your voice from the speaker?")
    print("=" * 60)


if __name__ == "__main__":
    main()
