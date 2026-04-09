"""Mic input via PipeWire. PCM16 24kHz mono."""

import os, re, subprocess, time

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
    SAMPLE_RATE = 24000
    CHANNELS = 1

    def __init__(self, mouth=None):
        self.mouth = mouth
        self._process = None
        self._active = False
        self._was_muted = False  # track AEC transitions to drain stale audio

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
             "--format", "s16", "--rate", "24000", "--channels", "1", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._active = True
        # set mic volume between 0 - 1
        VOLUME=0.8
        subprocess.run(["wpctl", "set-volume", self._wpctl_id, VOLUME],
                        capture_output=True, timeout=3)
        print(f"[EARS] opened, vol=${VOLUME}")

    @property
    def is_muted_by_aec(self):
        """Mute mic while bot speaks to prevent echo → self-interruption.
        Safety: auto-unmute after SPEAKING_TIMEOUT to prevent stuck state."""
        if self.mouth is None or not self.mouth._bot_speaking:
            return False
        # Safety timeout — if speaking flag stuck, force-reset it
        elapsed = time.monotonic() - self.mouth._speaking_since
        if elapsed > self.mouth.SPEAKING_TIMEOUT:
            print(f"[EARS] AEC safety timeout ({elapsed:.0f}s) — force unmuting")
            self.mouth._bot_speaking = False
            return False
        return True

    def listen(self):
        """Read one chunk. Returns PCM bytes or None.
        No client-side VAD — Gemini Live has its own VAD,
        it needs continuous audio stream to work properly."""
        if not self._active:
            return None
        if self._process.poll() is not None:
            print("[EARS] pw-cat died, restarting")
            self._open()

        data = self._process.stdout.read(4096)
        if not data or len(data) < 4096:
            return None

        # AEC: skip while bot talks, mark as muted
        if self.is_muted_by_aec:
            self._was_muted = True
            return None

        # After AEC unmutes, drain stale audio from pipe buffer
        # to avoid sending echoed bot speech to Gemini
        if self._was_muted:
            self._was_muted = False
            # Discard ~0.5s of stale buffered audio (12 chunks × 4096 = ~1s at 24kHz s16)
            for _ in range(12):
                try:
                    self._process.stdout.read(4096)
                except Exception:
                    break
            return None  # skip this cycle, fresh audio next time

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
