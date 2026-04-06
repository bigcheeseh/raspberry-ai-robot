"""
Ears module — captures audio from the USB microphone via PipeWire (pw-cat)
and provides PCM chunks for streaming to the Gemini Live API.

The USB mic (PCM2902 Audio Codec) is auto-detected from PipeWire.
PipeWire resamples from 44100Hz → 24000Hz natively.
Audio format: PCM16 signed little-endian, 24000 Hz, mono.
"""

import os
import re
import struct
import math
import subprocess
import threading


class Ears:
    """
    Captures raw PCM audio from the USB microphone via pw-cat subprocess.
    Includes Voice Activity Detection (VAD) and Acoustic Echo Cancellation (AEC).
    """

    # Audio format constants (Gemini Live API expected input)
    SAMPLE_RATE = 24000
    SAMPLE_WIDTH = 2        # 16-bit = 2 bytes
    CHANNELS = 1            # mono
    FORMAT = "s16"          # signed 16-bit little-endian

    # USB mic name for auto-detection in wpctl output
    MIC_NAME = "PCM2902"

    # Chunk size in samples (2048 samples = ~85ms at 24kHz)
    DEFAULT_CHUNK_SAMPLES = 2048

    # RMS threshold for Voice Activity Detection
    # Below this = silence, don't send to API
    VAD_THRESHOLD = 300

    def __init__(self, mouth=None, source_target=None, chunk_samples=None):
        """
        Initialize the Ears audio input.

        Args:
            mouth: Mouth instance for AEC (mute mic while speaker is active). None to disable.
            source_target: PipeWire node name for the mic. Auto-detects USB mic if None.
            chunk_samples: Number of samples per chunk. Defaults to 2048 (~85ms).
        """
        self.mouth = mouth
        self.chunk_samples = chunk_samples or self.DEFAULT_CHUNK_SAMPLES
        self.chunk_bytes = self.chunk_samples * self.SAMPLE_WIDTH

        self._process = None
        self._active = False
        self._lock = threading.Lock()

        # Ensure PipeWire can be reached BEFORE auto-detect
        if not os.environ.get("XDG_RUNTIME_DIR"):
            os.environ["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"

        if source_target:
            self.source_node_name = source_target
            self.source_wpctl_id = source_target
        else:
            self.source_wpctl_id, self.source_node_name = self._find_source()

        self._start_capture()

    @classmethod
    def _find_source(cls):
        """
        Auto-detect the USB mic from PipeWire.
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
            in_audio_sources = False
            for line in result.stdout.splitlines():
                if "Sources:" in line:
                    in_audio_sources = True
                    continue
                if in_audio_sources:
                    if "Filters:" in line or "Streams:" in line or line.strip() == "":
                        in_audio_sources = False
                        continue
                    if cls.MIC_NAME in line:
                        match = re.search(r"(\d+)\.", line)
                        if match:
                            wpctl_id = match.group(1)
                            break

            if not wpctl_id:
                print(f"[EARS] Mic '{cls.MIC_NAME}' not found in wpctl status")
                return "88", "88"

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
                print(f"[EARS] Could not get node.name for source {wpctl_id}")
                return wpctl_id, wpctl_id

            print(f"[EARS] Auto-detected mic: ID={wpctl_id}, node={node_name}")
            return wpctl_id, node_name

        except Exception as e:
            print(f"[EARS] Auto-detect failed: {e}")
            return "88", "88"

    def _start_capture(self):
        """
        Launch the pw-cat subprocess for persistent audio capture.
        Uses node.name for --target (numeric IDs don't work correctly with pw-cat).
        Also sets the source volume to 100% to prevent silent mic.
        """
        try:
            self._process = subprocess.Popen(
                [
                    "pw-cat",
                    "--record",
                    "--raw",
                    "--target", self.source_node_name,
                    "--format", self.FORMAT,
                    "--rate", str(self.SAMPLE_RATE),
                    "--channels", str(self.CHANNELS),
                    "-",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._active = True
            self._set_volume()
            print(f"[EARS] Audio capture opened ← {self.source_node_name}")
        except FileNotFoundError:
            print("[EARS ERROR] pw-cat not found. Is PipeWire installed?")
            self._active = False
        except Exception as e:
            print(f"[EARS ERROR] Failed to start audio capture: {e}")
            self._active = False

    def _set_volume(self):
        """Set source (mic) volume to 100% so audio is never silent on startup."""
        try:
            subprocess.run(
                ["wpctl", "set-volume", self.source_wpctl_id, "1.0"],
                capture_output=True, timeout=3,
            )
            print(f"[EARS] Source {self.source_wpctl_id} volume → 100%")
        except Exception as e:
            print(f"[EARS] Could not set volume: {e}")

    def _ensure_capture(self):
        """Restart the pw-cat process if it died."""
        if self._process is None or self._process.poll() is not None:
            self._active = False
            print("[EARS] Capture lost, reconnecting...")
            self._start_capture()

    @staticmethod
    def compute_rms(pcm_data: bytes) -> float:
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

        fmt = f"<{n_samples}h"
        try:
            samples = struct.unpack(fmt, pcm_data[:n_samples * 2])
        except struct.error:
            return 0.0

        sum_sq = sum(s * s for s in samples)
        return math.sqrt(sum_sq / n_samples)

    @property
    def is_muted_by_aec(self) -> bool:
        """
        Check if the mic should be muted due to speaker playback (AEC).
        When the Mouth is talking, the mic picks up the speaker output —
        we suppress that by returning True.
        """
        if self.mouth is None:
            return False
        return self.mouth._is_talking

    def listen(self) -> bytes | None:
        """
        Read a single chunk of audio data from the microphone.

        Returns:
            Raw PCM16 bytes if voice detected, None if silent/muted/error.

        Behavior:
            - Auto-reconnects if pw-cat process died
            - Reads and DISCARDS if the Mouth is currently playing (AEC)
              (must keep reading to prevent pw-cat buffer from filling up)
            - Returns None if audio is below VAD threshold (silence)
            - Returns PCM bytes if voice is detected
        """
        with self._lock:
            self._ensure_capture()
            if not self._active:
                return None

            try:
                data = self._process.stdout.read(self.chunk_bytes)
                if not data or len(data) < self.chunk_bytes:
                    self._active = False
                    return None
            except Exception as e:
                print(f"[EARS ERROR] Read failed: {e}")
                self._active = False
                return None

        # AEC: discard audio captured during speaker playback
        if self.is_muted_by_aec:
            return None

        # VAD: only return audio with voice activity
        rms = self.compute_rms(data)
        if rms < self.VAD_THRESHOLD:
            return None

        return data

    def listen_raw(self) -> tuple[bytes | None, float]:
        """
        Read a chunk and return both data and RMS (bypasses VAD/AEC).
        Useful for testing and debugging.

        Returns:
            Tuple of (pcm_data, rms_value). pcm_data is None on error.
        """
        with self._lock:
            self._ensure_capture()
            if not self._active:
                return None, 0.0

            try:
                data = self._process.stdout.read(self.chunk_bytes)
                if not data or len(data) < self.chunk_bytes:
                    return None, 0.0
            except Exception as e:
                print(f"[EARS ERROR] Read failed: {e}")
                self._active = False
                return None, 0.0

        rms = self.compute_rms(data)
        return data, rms

    def close(self):
        """
        Shut down the audio capture and clean up.
        """
        self._active = False

        if self._process and self._process.poll() is None:
            try:
                self._process.terminate()
                self._process.wait(timeout=3)
            except Exception:
                self._process.kill()
            print("[EARS] Audio capture closed.")

        self._process = None
