"""Speaker output via PipeWire. PCM16 24kHz mono."""

import os, re, subprocess, threading

if not os.environ.get("XDG_RUNTIME_DIR"):
    os.environ["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"

from ears.ears import _find_node


class Mouth:
    SAMPLE_RATE = 24000
    CHANNELS = 1

    def __init__(self):
        self._process = None
        self._active = False
        self._write_lock = threading.Lock()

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
        subprocess.run(["wpctl", "set-volume", self._wpctl_id, "0.3"],
                        capture_output=True, timeout=3)
        print("[MOUTH] opened, vol=0.3")

    def write(self, pcm_data: bytes):
        """Write PCM audio to speaker. Thread-safe."""
        if not pcm_data or not self._active:
            return
        with self._write_lock:
            try:
                if self._process.poll() is not None:
                    print(f"[MOUTH] pw-cat dead (exit={self._process.returncode}), restarting")
                    self._open()
                self._process.stdin.write(pcm_data)
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                print(f"[MOUTH] pipe error: {e}, restarting")
                self._open()
                try:
                    self._process.stdin.write(pcm_data)
                    self._process.stdin.flush()
                except Exception as e2:
                    print(f"[MOUTH] retry failed: {e2}")

    def close(self):
        self._active = False
        if self._process and self._process.poll() is None:
            try:
                self._process.stdin.close()
                self._process.wait(timeout=2)
            except:
                self._process.kill()
        print("[MOUTH] closed")
