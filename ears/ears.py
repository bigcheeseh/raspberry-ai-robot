"""
Ears module — captures audio from the USB microphone via PipeWire (pw-cat)
and provides PCM chunks for streaming to the Gemini Live API.

The USB mic (PCM2902 Audio Codec) is PipeWire source 88.
PipeWire resamples from 44100Hz → 24000Hz natively.
Audio format: PCM16 signed little-endian, 24000 Hz, mono.
"""

import os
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

    # Default PipeWire source target (PCM2902 USB mic)
    DEFAULT_SOURCE = "88"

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
            source_target: PipeWire source ID or name. Defaults to source 88 (USB mic).
            chunk_samples: Number of samples per chunk. Defaults to 2048 (~85ms).
        """
        self.mouth = mouth
        self.source_target = source_target or self.DEFAULT_SOURCE
        self.chunk_samples = chunk_samples or self.DEFAULT_CHUNK_SAMPLES
        self.chunk_bytes = self.chunk_samples * self.SAMPLE_WIDTH

        self._process = None
        self._active = False
        self._lock = threading.Lock()

        # Ensure PipeWire can be reached
        if not os.environ.get("XDG_RUNTIME_DIR"):
            os.environ["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"

        self._start_capture()

    def _start_capture(self):
        """
        Launch the pw-cat subprocess for persistent audio capture.
        Writes raw PCM to stdout from the target USB mic source.
        PipeWire handles 44100Hz → 24000Hz resampling.
        """
        try:
            self._process = subprocess.Popen(
                [
                    "pw-cat",
                    "--record",
                    "--raw",
                    "--target", self.source_target,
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
            print(f"[EARS] Audio capture opened ← PipeWire source {self.source_target}")
        except FileNotFoundError:
            print("[EARS ERROR] pw-cat not found. Is PipeWire installed?")
            self._active = False
        except Exception as e:
            print(f"[EARS ERROR] Failed to start audio capture: {e}")
            self._active = False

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
            - Returns None if the Mouth is currently playing (AEC)
            - Returns None if audio is below VAD threshold (silence)
            - Returns PCM bytes if voice is detected
        """
        # AEC: skip capture while speaker is active
        if self.is_muted_by_aec:
            return None

        with self._lock:
            self._ensure_capture()
            if not self._active:
                return None

            try:
                data = self._process.stdout.read(self.chunk_bytes)
                if not data or len(data) < self.chunk_bytes:
                    return None
            except Exception as e:
                print(f"[EARS ERROR] Read failed: {e}")
                self._active = False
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
