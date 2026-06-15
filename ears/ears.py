"""Mic input via PipeWire. PCM16 24kHz mono."""

import os, re,subprocess

if not os.environ.get("XDG_RUNTIME_DIR"):
    os.environ["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"


def _find_node(keyword, section="Sources"):
    """Find PipeWire node name by keyword in wpctl status."""
    r = subprocess.run(["wpctl", "status"], capture_output=True, text=True, timeout=5)
    in_section = False
    for line in r.stdout.splitlines():
        if section + ":" in line:
            in_section = True
            continue
        if in_section:
            if any(s in line for s in ["Filters:", "Streams:", "Sinks:", "Sources:"]):
                if section + ":" not in line:
                    in_section = False
                    continue
            if keyword in line:
                m = re.search(r"(\d+)\.", line)
                if m:
                    wid = m.group(1)
                    r2 = subprocess.run(["wpctl", "inspect", wid], capture_output=True, text=True, timeout=5)
                    for l2 in r2.stdout.splitlines():
                        if "node.name" in l2:
                            m2 = re.search(r'"(.+)"', l2)
                            if m2:
                                return wid, m2.group(1)
    return None, None



class Ears:
    CHANNELS = 1
    CHUNK_SIZE = 4096  # ~85ms at 24kHz s16 mono
    MIC_VOLUME = "0.4"  # Low volume = better SNR on this USB sound card

    def __init__(self, sample_rate: int = 24000):
        self.SAMPLE_RATE = sample_rate
        self._process = None
        self._active = False

        wid, name = _find_node("PCM2902", "Sources")
        self._wpctl_id = wid or "88"
        self._node = name or "88"
        print(f"[EARS] mic: id={self._wpctl_id} node={self._node}")

        self._open()

    def _open(self):
        if self._process and self._process.poll() is None:
            self._process.kill()
        self._process = subprocess.Popen(
            ["pw-cat", "--record", "--raw",
             "--target", self._node,
             "--format", "s16", "--rate", str(self.SAMPLE_RATE), "--channels", "1", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._active = True
        subprocess.run(["wpctl", "set-volume", self._wpctl_id, self.MIC_VOLUME],
                        capture_output=True, timeout=3)
        print(f"[EARS] opened, vol={self.MIC_VOLUME}")

    def read_chunk(self) -> bytes | None:
        """Read one audio chunk from mic. Blocks until data available.
        Returns PCM bytes or None on error."""
        if not self._active:
            return None
        if self._process.poll() is not None:
            print("[EARS] pw-cat died, restarting")
            self._open()

        data = self._process.stdout.read(self.CHUNK_SIZE)
        if not data or len(data) < self.CHUNK_SIZE:
            return None
        return data

    def close(self):
        self._active = False
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except:
                self._process.kill()
        print("[EARS] closed")
