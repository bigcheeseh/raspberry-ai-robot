"""Speaker output via PipeWire. PCM16 24kHz mono."""

import os, re, struct, math, subprocess, threading, time

if not os.environ.get("XDG_RUNTIME_DIR"):
    os.environ["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"

from ears.ears import _find_node


class Mouth:
    SAMPLE_RATE = 24000
    CHANNELS = 1
    SPEAKING_TIMEOUT = 30  # safety: auto-reset _bot_speaking after 30s

    def __init__(self, face=None):
        self.face = face
        self._process = None
        self._active = False
        self._bot_speaking = False
        self._speaking_since = 0  # monotonic time when speaking started
        self._write_lock = threading.Lock()  # serialize pw-cat writes

        wid, name = _find_node("8Bitdo", "Sinks")
        self._wpctl_id = wid or "0"
        self._node = name or "0"
        print(f"[MOUTH] speaker: id={self._wpctl_id} node={self._node}")

        self._open()

    def _open(self):
        if self._process and self._process.poll() is None:
            self._process.kill()
        self._process = subprocess.Popen(
            ["pw-cat", "--playback", "--raw",
             "--target", self._node,
             "--format", "s16", "--rate", "24000", "--channels", "1", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        self._active = True
        # set speaker volume
        subprocess.run(["wpctl", "set-volume", self._wpctl_id, "0.3"],
                        capture_output=True, timeout=3)
        print(f"[MOUTH] opened, vol=0.3")

    def play(self, pcm_data: bytes):
        """Send PCM audio to speaker + animate face. Thread-safe via lock."""
        if not pcm_data or not self._active:
            return
        # face animation
        if self.face:
            n = len(pcm_data) // 2
            if n > 0:
                samples = struct.unpack(f"<{n}h", pcm_data)
                rms = math.sqrt(sum(s * s for s in samples) / n)
                if rms > 500:
                    self.face.set_animation("speaking", fps=12)
                else:
                    self.face.set_animation("idle", fps=7)
        # write to pw-cat (serialized by lock)
        with self._write_lock:
            try:
                self._process.stdin.write(pcm_data)
                self._process.stdin.flush()
            except (BrokenPipeError, OSError):
                print("[MOUTH] pipe broken, restarting")
                self._open()

    def start_speaking(self):
        self._bot_speaking = True
        self._speaking_since = time.monotonic()

    def stop_speaking(self):
        """Unmute mic after 0.5s grace period (speaker tail)."""
        if self.face:
            self.face.set_animation("idle", fps=7)

        def _delayed():
            time.sleep(0.5)
            self._bot_speaking = False
        threading.Thread(target=_delayed, daemon=True).start()

    def close(self):
        self._active = False
        if self._process and self._process.poll() is None:
            try:
                self._process.stdin.close()
                self._process.wait(timeout=2)
            except:
                self._process.kill()
        print("[MOUTH] closed")
