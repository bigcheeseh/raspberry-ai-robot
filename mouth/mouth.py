"""
Mouth module — sends audio to the Bluetooth speaker via PipeWire (pw-cat)
and synchronizes OLED face animations based on audio volume (RMS).

The 8Bitdo Cude speaker is connected as PipeWire sink 81.
Audio format: PCM16 signed little-endian, 24000 Hz, mono.
"""

import os
import struct
import math
import subprocess
import threading

class Mouth:
    """
    Streams raw PCM audio to the Bluetooth speaker via pw-cat subprocess
    and drives OLED mouth animation based on real-time RMS analysis.
    """

    # Audio format constants (Gemini Live API output format)
    SAMPLE_RATE = 24000
    SAMPLE_WIDTH = 2        # 16-bit = 2 bytes
    CHANNELS = 1            # mono
    FORMAT = "s16"          # signed 16-bit little-endian

    # Default PipeWire sink target (8Bitdo Cude)
    DEFAULT_SINK = "81"

    # RMS threshold to decide "talking vs silent"
    RMS_THRESHOLD = 500

    def __init__(self, face= None, sink_target=None):
        """
        Initialize the Mouth audio output.

        Args:
            face: Face (OLED) instance for animation sync. None to disable.
            sink_target: PipeWire sink ID or name. Defaults to sink 81 (8Bitdo Cude).
        """
        self.face = face
        self.sink_target = sink_target or self.DEFAULT_SINK
        self._is_talking = False
        self._lock = threading.Lock()
        self._process = None
        self._active = False

        # Ensure PipeWire can be reached
        if not os.environ.get("XDG_RUNTIME_DIR"):
            os.environ["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"

        self._start_stream()

    def _start_stream(self):
        """
        Launch the pw-cat subprocess for persistent audio streaming.
        Reads raw PCM from stdin and plays to the target BT sink.
        """
        try:
            self._process = subprocess.Popen(
                [
                    "pw-cat",
                    "--playback",
                    "--raw",
                    "--target", self.sink_target,
                    "--format", self.FORMAT,
                    "--rate", str(self.SAMPLE_RATE),
                    "--channels", str(self.CHANNELS),
                    "-",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._active = True
            print(f"[MOUTH] Audio stream opened → PipeWire sink {self.sink_target}")
        except FileNotFoundError:
            print("[MOUTH ERROR] pw-cat not found. Is PipeWire installed?")
            self._active = False
        except Exception as e:
            print(f"[MOUTH ERROR] Failed to start audio stream: {e}")
            self._active = False

    def _ensure_stream(self):
        """Restart the pw-cat process if it died."""
        if self._process is None or self._process.poll() is not None:
            self._active = False
            print("[MOUTH] Stream lost, reconnecting...")
            self._start_stream()

    @staticmethod
    def _compute_rms(pcm_data: bytes) -> float:
        """
        Calculate Root Mean Square (volume level) of 16-bit PCM audio.

        Replaces audioop.rms() which was removed in Python 3.13.

        Args:
            pcm_data: Raw PCM16 LE bytes.

        Returns:
            RMS value as float. Higher = louder.
        """
        n_samples = len(pcm_data) // 2
        if n_samples == 0:
            return 0.0

        # Unpack all int16 samples at once
        fmt = f"<{n_samples}h"
        try:
            samples = struct.unpack(fmt, pcm_data[:n_samples * 2])
        except struct.error:
            return 0.0

        # RMS = sqrt(mean(samples^2))
        sum_sq = sum(s * s for s in samples)
        return math.sqrt(sum_sq / n_samples)

    def _update_face(self, rms: float):
        """
        Switch OLED animation between 'speaking' and 'idle'
        based on the current audio volume level.
        """
        if self.face is None:
            return
                  
        if rms > self.RMS_THRESHOLD:
            if not self._is_talking:
                self.face.set_animation("speaking", fps=12)
                self._is_talking = True
        else:
            if self._is_talking:
                self.face.set_animation("idle", fps=7)
                self._is_talking = False

    def play(self, pcm_data: bytes):
        """
        Main method: analyze audio for mouth animation, then send to speaker.

        This performs two actions on every chunk:
          1. RMS analysis → drives OLED face animation
          2. Write PCM bytes → pw-cat → PipeWire → Bluetooth speaker

        Args:
            pcm_data: Raw PCM16 24kHz mono bytes from the AI response.
        """
        if not pcm_data:
            return

        # Step 1: Analyze volume for face animation
        rms = self._compute_rms(pcm_data)
        self._update_face(rms)

        # Step 2: Send audio to Bluetooth speaker
        with self._lock:
            self._ensure_stream()
            if not self._active:
                return

            try:
                self._process.stdin.write(pcm_data)
                self._process.stdin.flush()
            except BrokenPipeError:
                print("[MOUTH] Broken pipe — speaker disconnected?")
                self._active = False
            except Exception as e:
                print(f"[MOUTH ERROR] Write failed: {e}")
                self._active = False

    def stop_speaking(self):
        """
        Force the face back to idle state.
        Call this when the bot finishes its turn.
        """
        self._is_talking = False
        if self.face:
            self.face.set_animation("idle", fps=7)

    def close(self):
        """
        Shut down the audio stream and clean up.
        """
        self._active = False
        self._is_talking = False

        if self._process and self._process.poll() is None:
            try:
                self._process.stdin.close()
                self._process.wait(timeout=3)
            except Exception:
                self._process.kill()
            print("[MOUTH] Audio stream closed.")

        self._process = None
