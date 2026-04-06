"""
Mouth module — sends audio to the Bluetooth speaker via PipeWire (pw-cat)
and synchronizes OLED face animations based on audio volume (RMS).

The 8Bitdo Cude speaker is auto-detected from PipeWire.
Audio format: PCM16 signed little-endian, 24000 Hz, mono.
"""

import os
import re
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

    # BT speaker name to auto-detect (8Bitdo Cude/Cube)
    SPEAKER_NAME = "8Bitdo"

    # RMS threshold to decide "talking vs silent"
    RMS_THRESHOLD = 500

    def __init__(self, face=None, sink_target=None):
        """
        Initialize the Mouth audio output.

        Args:
            face: Face (OLED) instance for animation sync. None to disable.
            sink_target: PipeWire node name for the speaker. Auto-detects BT speaker if None.
        """
        self.face = face
        self._is_talking = False
        self._lock = threading.Lock()
        self._process = None
        self._active = False

        # Ensure PipeWire can be reached BEFORE auto-detect
        if not os.environ.get("XDG_RUNTIME_DIR"):
            os.environ["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"

        if sink_target:
            self.sink_node_name = sink_target
            self.sink_wpctl_id = sink_target
        else:
            self.sink_wpctl_id, self.sink_node_name = self._find_sink()

        self._start_stream()

    @classmethod
    def _find_sink(cls):
        """
        Auto-detect the BT speaker from PipeWire.
        Returns (wpctl_id, node_name):
            - wpctl_id: numeric ID for wpctl set-volume
            - node_name: PipeWire node.name for pw-cat --target
        """
        try:
            # Step 1: Find numeric ID from wpctl status
            result = subprocess.run(
                ["wpctl", "status"],
                capture_output=True, text=True, timeout=5,
            )
            wpctl_id = None
            in_sinks = False
            for line in result.stdout.splitlines():
                if "Sinks:" in line:
                    in_sinks = True
                    continue
                if in_sinks:
                    if "Sources:" in line or "Filters:" in line or line.strip() == "":
                        in_sinks = False
                        continue
                    if cls.SPEAKER_NAME in line:
                        match = re.search(r"(\d+)\.", line)
                        if match:
                            wpctl_id = match.group(1)
                            break

            if not wpctl_id:
                print(f"[MOUTH] Speaker '{cls.SPEAKER_NAME}' not found in wpctl status")
                return "0", "0"

            # Step 2: Get node.name from wpctl inspect
            result = subprocess.run(
                ["wpctl", "inspect", wpctl_id],
                capture_output=True, text=True, timeout=5,
            )
            node_name = None
            for line in result.stdout.splitlines():
                line = line.strip()
                if line.startswith("* node.name") or line.startswith("node.name"):
                    match = re.search(r'"(.+)"', line)
                    if match:
                        node_name = match.group(1)
                        break

            if not node_name:
                print(f"[MOUTH] Could not get node.name for sink {wpctl_id}")
                return wpctl_id, wpctl_id

            print(f"[MOUTH] Auto-detected speaker: ID={wpctl_id}, node={node_name}")
            return wpctl_id, node_name

        except Exception as e:
            print(f"[MOUTH] Auto-detect failed: {e}")
            return "0", "0"

    def _start_stream(self):
        """
        Launch the pw-cat subprocess for persistent audio streaming.
        Uses node.name for --target (numeric IDs don't work correctly with pw-cat).
        Also sets the sink volume to 100% to prevent silent startup.
        """
        try:
            self._process = subprocess.Popen(
                [
                    "pw-cat",
                    "--playback",
                    "--raw",
                    "--target", self.sink_node_name,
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
            self._set_volume()
            print(f"[MOUTH] Audio stream opened → {self.sink_node_name}")
        except FileNotFoundError:
            print("[MOUTH ERROR] pw-cat not found. Is PipeWire installed?")
            self._active = False
        except Exception as e:
            print(f"[MOUTH ERROR] Failed to start audio stream: {e}")
            self._active = False

    def _set_volume(self):
        """Set sink volume to 100% so the speaker is never silent on startup."""
        try:
            subprocess.run(
                ["wpctl", "set-volume", self.sink_wpctl_id, "0.6"],
                capture_output=True, timeout=3,
            )
            print(f"[MOUTH] Sink {self.sink_wpctl_id} volume → 100%")
        except Exception as e:
            print(f"[MOUTH] Could not set volume: {e}")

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

    _play_count = 0

    def play(self, pcm_data: bytes):
        """
        Main method: analyze audio for mouth animation, then send to speaker.
        Optimized hot path — minimal overhead per chunk.
        """
        if not pcm_data or not self._active:
            return

        Mouth._play_count += 1

        # Face animation (cheap — only switches on threshold crossings)
        rms = self._compute_rms(pcm_data)
        self._update_face(rms)

        # Write directly to pw-cat stdin — no lock needed (single caller)
        try:
            self._process.stdin.write(pcm_data)
            self._process.stdin.flush()
        except (BrokenPipeError, OSError):
            print("[MOUTH] Pipe broken — reconnecting...")
            self._active = False
            self._start_stream()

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
