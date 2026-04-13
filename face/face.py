"""
Procedural animated robot eyes on SSD1327 128x128 Monochrome/Grayscale OLED.
Ported from FluxGarage/mchobby RoboEyes (MicroPython) to CPython + Pillow + luma.oled.

Usage:
    face = Face()
    face.set_mood("happy")
    face.set_position("E")      # look right
    face.blink()
    face.laugh()
    face.clear()                # shutdown
"""

import time
import threading
from random import randint
from PIL import Image, ImageDraw
from luma.core.interface.serial import spi
from luma.oled.device import ssd1327

# --- Mood constants ---
MOODS = {
    "default": 0, "tired": 1, "angry": 2, "happy": 3,
    "frozen": 4, "scary": 5, "curious": 6,
}

# --- Direction constants ---
DIRS = {
    "N": 1, "NE": 2, "E": 3, "SE": 4,
    "S": 5, "SW": 6, "W": 7, "NW": 8, "center": 0,
}

# --- Colors (RGB tuples — SSD1327 converts to 4-bit greyscale internally) ---
BG = (0, 0, 0)           # black background
FG = (255, 255, 255)     # white eyes


class Face:
    """Animated robot eyes on SSD1327 OLED. Runs draw loop in background thread."""

    def __init__(self, width=128, height=128, fps=25,
                 port=0, device_id=0, bus_speed=8000000, dc=25, rst=27):
        # --- OLED hardware ---
        try:
            serial = spi(port=port, device=device_id, bus_speed_hz=bus_speed,
                         gpio_DC=dc, gpio_RST=rst)
            self.device = ssd1327(serial, width=width, height=height)
            self.active = True
        except Exception as e:
            print(f"[FACE] OLED init failed: {e}")
            self.active = False
            return

        self.W = width
        self.H = height
        self.frame_interval = 1.0 / fps

        # --- Eye geometry defaults ---
        self.space = 10                  # space between eyes
        self.ew = 36                     # eye width (both)
        self.eh = 36                     # eye height (both)
        self.er = 8                      # border radius

        # --- Current animated values (tweened each frame) ---
        # Heights start at 1 = closed, will open on first frames
        self._lw = self.ew;  self._lh = 1;  self._lr = self.er
        self._rw = self.ew;  self._rh = 1;  self._rr = self.er
        # Target heights
        self._lh_t = self.eh;  self._rh_t = self.eh
        self._lw_t = self.ew;  self._rw_t = self.ew
        # Positions (left eye origin — right eye computed from it)
        # Eyes constrained to bottom half of the screen (y >= H//2)
        self._y_min = self.H // 2           # top of bottom half
        self._lx = (self.W - (self.ew * 2 + self.space)) // 2
        self._ly = self._y_min + (self.H // 2 - self.eh) // 2
        self._lx_t = self._lx;  self._ly_t = self._ly
        self._sp = self.space;  self._sp_t = self.space

        # --- Mood state ---
        self._mood = "default"
        self._tired = False
        self._angry = False
        self._happy = False
        self._curious = False
        self._cyclops = False

        # Eyelid overlay heights (animated)
        self._tired_h = 0;  self._tired_t = 0
        self._angry_h = 0;  self._angry_t = 0
        self._happy_h = 0;  self._happy_t = 0

        # Flicker
        self._hflicker = False;  self._hflicker_amp = 2;  self._hflicker_alt = False
        self._vflicker = False;  self._vflicker_amp = 10; self._vflicker_alt = False

        # Eye open state (for blink animation)
        self._l_open = True
        self._r_open = True

        # Curious height offsets
        self._lh_off = 0;  self._rh_off = 0

        # --- Auto-blink ---
        self._autoblink = True
        self._blink_interval = 1.0
        self._blink_variation = 4.0
        self._blink_next = time.monotonic() + 2.0  # first blink after 2s

        # --- Idle mode ---
        self._idle = True
        self._idle_interval = 1.0
        self._idle_variation = 3.0
        self._idle_next = time.monotonic() + 1.0

        # --- One-shot animations ---
        self._confused = False;  self._confused_end = 0
        self._laughing = False;  self._laughing_end = 0

        # --- Background thread ---
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[FACE] RoboEyes started")

    # ---------------------------------------------------------------
    #  Public API
    # ---------------------------------------------------------------

    def set_mood(self, mood: str):
        """Set mood: default, tired, angry, happy, frozen, scary, curious."""
        mood = mood.lower()
        if mood not in MOODS:
            mood = "default"

        # Reset flicker if leaving frozen/scary
        if self._mood in ("frozen", "scary") and mood not in ("frozen", "scary"):
            self._hflicker = False
            self._vflicker = False
        # Reset curious
        if self._mood == "curious" and mood != "curious":
            self._curious = False

        self._tired = mood == "tired" or mood == "scary"
        self._angry = mood == "angry"
        self._happy = mood == "happy"
        self._curious = mood == "curious"

        if mood == "frozen":
            self._hflicker = True;  self._hflicker_amp = 2
            self._vflicker = False
        elif mood == "scary":
            self._vflicker = True;  self._vflicker_amp = 2
            self._hflicker = False

        self._mood = mood

    def set_position(self, direction: str):
        """Move eyes: N, NE, E, SE, S, SW, W, NW, center.
        Eyes are constrained to the bottom half of the screen."""
        d = DIRS.get(direction, 0)
        max_x = self.W - self._lw - self._sp - self._rw
        min_y = self._y_min                # top of bottom half
        max_y = self.H - self.eh           # bottom limit
        mid_y = (min_y + max_y) // 2       # center of bottom half

        positions = {
            1: (max_x // 2, min_y),        # N
            2: (max_x, min_y),             # NE
            3: (max_x, mid_y),             # E
            4: (max_x, max_y),             # SE
            5: (max_x // 2, max_y),        # S
            6: (0, max_y),                 # SW
            7: (0, mid_y),                 # W
            8: (0, min_y),                 # NW
            0: (max_x // 2, mid_y),        # center
        }
        self._lx_t, self._ly_t = positions[d]

    def blink(self, left=True, right=True):
        """Trigger a blink (close then reopen)."""
        if left:
            self._lh_t = 1;  self._l_open = True
        if right:
            self._rh_t = 1;  self._r_open = True

    def laugh(self):
        """One-shot laughing animation (~500ms)."""
        self._laughing = True
        self._laughing_end = time.monotonic() + 0.5

    def confuse(self):
        """One-shot confused animation (~500ms)."""
        self._confused = True
        self._confused_end = time.monotonic() + 0.5

    def set_idle(self, active: bool):
        self._idle = active

    def set_auto_blink(self, active: bool):
        self._autoblink = active

    @property
    def current_anim(self):
        """Backward compat with old Face — returns mood name."""
        return self._mood

    def set_animation(self, name, fps=None):
        """Backward compat: 'speaking' → happy, 'idle' → default."""
        if name == "speaking":
            self.set_mood("happy")
        else:
            self.set_mood("default")

    def load_animation(self, *args, **kwargs):
        """No-op — backward compat with old sprite-based Face."""
        pass

    def clear(self):
        """Stop thread and clear display."""
        self._running = False
        if self.active:
            self.device.clear()
        print("[FACE] cleared")

    # ---------------------------------------------------------------
    #  Background draw loop
    # ---------------------------------------------------------------

    def _loop(self):
        while self._running and self.active:
            t0 = time.monotonic()
            self._draw()
            elapsed = time.monotonic() - t0
            sleep = self.frame_interval - elapsed
            if sleep > 0:
                time.sleep(sleep)

    # ---------------------------------------------------------------
    #  Drawing (called every frame)
    # ---------------------------------------------------------------

    def _draw(self):
        now = time.monotonic()

        # --- Curious height offsets ---
        if self._curious:
            max_x = self.W - self._lw - self._sp - self._rw
            self._lh_off = 8 if self._lx_t <= 10 else 0
            self._rh_off = 8 if (self._lx_t + self._lw + self._sp) >= (self.W - self._rw - 10) else 0
        else:
            self._lh_off = 0;  self._rh_off = 0

        # --- Tween eye sizes ---
        self._lh = (self._lh + self._lh_t + self._lh_off) // 2
        self._rh = (self._rh + self._rh_t + self._rh_off) // 2
        self._lw = (self._lw + self._lw_t) // 2
        self._rw = (self._rw + self._rw_t) // 2
        self._sp = (self._sp + self._sp_t) // 2

        # --- Reopen eyes after blink ---
        if self._l_open and self._lh <= (1 + self._lh_off):
            self._lh_t = self.eh
        if self._r_open and self._rh <= (1 + self._rh_off):
            self._rh_t = self.eh

        # --- Tween positions ---
        self._lx = (self._lx + self._lx_t) // 2
        self._ly = (self._ly + self._ly_t) // 2

        # Right eye derived from left
        rx = self._lx + self._lw + self._sp
        ry = self._ly

        # Vertical centering when height changes
        ly_draw = self._ly + (self.eh - self._lh) // 2 - self._lh_off // 2
        ry_draw = ry + (self.eh - self._rh) // 2 - self._rh_off // 2

        # --- Auto-blink ---
        if self._autoblink and now >= self._blink_next:
            self.blink()
            self._blink_next = now + self._blink_interval + randint(0, int(self._blink_variation))

        # --- Idle (eyes constrained to bottom half) ---
        if self._idle and now >= self._idle_next:
            max_x = max(1, self.W - self._lw - self._sp - self._rw)
            min_y = self._y_min
            max_y = max(min_y, self.H - self.eh)
            self._lx_t = randint(0, max_x)
            self._ly_t = randint(min_y, max_y)
            self._idle_next = now + self._idle_interval + randint(0, int(self._idle_variation))

        # --- One-shot: laugh (vertical flicker) ---
        if self._laughing:
            if now < self._laughing_end:
                self._vflicker = True;  self._vflicker_amp = 5
            else:
                self._vflicker = False
                self._laughing = False

        # --- One-shot: confused (horizontal flicker) ---
        if self._confused:
            if now < self._confused_end:
                self._hflicker = True;  self._hflicker_amp = 20
            else:
                self._hflicker = False
                self._confused = False

        # --- Apply flicker offsets ---
        lx_draw = self._lx
        rx_draw = rx
        if self._hflicker:
            off = self._hflicker_amp if self._hflicker_alt else -self._hflicker_amp
            lx_draw += off;  rx_draw += off
            self._hflicker_alt = not self._hflicker_alt
        if self._vflicker:
            off = self._vflicker_amp if self._vflicker_alt else -self._vflicker_amp
            ly_draw += off;  ry_draw += off
            self._vflicker_alt = not self._vflicker_alt

        # --- Eyelid mood targets ---
        self._tired_t = self._lh // 2 if self._tired else 0
        self._angry_t = self._lh // 2 if self._angry else 0
        self._happy_t = self._lh // 2 if self._happy else 0
        # Tween
        self._tired_h = (self._tired_h + self._tired_t) // 2
        self._angry_h = (self._angry_h + self._angry_t) // 2
        self._happy_h = (self._happy_h + self._happy_t) // 2

        # --- Draw to Pillow image ---
        img = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(img)

        # Left eye
        if self._lh > 1:
            d.rounded_rectangle(
                [lx_draw, ly_draw, lx_draw + self._lw, ly_draw + self._lh],
                radius=self.er, fill=FG,
            )
        # Right eye (skip in cyclops mode)
        if not self._cyclops and self._rh > 1:
            d.rounded_rectangle(
                [rx_draw, ry_draw, rx_draw + self._rw, ry_draw + self._rh],
                radius=self.er, fill=FG,
            )

        # --- Tired eyelids (diagonal from outer top) ---
        if self._tired_h > 1:
            # Left eye: droops from left
            d.polygon([
                (lx_draw, ly_draw - 1),
                (lx_draw + self._lw, ly_draw - 1),
                (lx_draw, ly_draw + self._tired_h),
            ], fill=BG)
            # Right eye: droops from right
            if not self._cyclops:
                d.polygon([
                    (rx_draw, ry_draw - 1),
                    (rx_draw + self._rw, ry_draw - 1),
                    (rx_draw + self._rw, ry_draw + self._tired_h),
                ], fill=BG)

        # --- Angry eyelids (diagonal from inner top) ---
        if self._angry_h > 1:
            # Left eye: droops from right
            d.polygon([
                (lx_draw, ly_draw - 1),
                (lx_draw + self._lw, ly_draw - 1),
                (lx_draw + self._lw, ly_draw + self._angry_h),
            ], fill=BG)
            # Right eye: droops from left
            if not self._cyclops:
                d.polygon([
                    (rx_draw, ry_draw - 1),
                    (rx_draw + self._rw, ry_draw - 1),
                    (rx_draw, ry_draw + self._angry_h),
                ], fill=BG)

        # --- Happy bottom eyelids ---
        if self._happy_h > 1:
            # Clip bottom of eyes with rounded rect overlay
            clip_y = ly_draw + self._lh - self._happy_h + 1
            d.rounded_rectangle(
                [lx_draw - 1, clip_y, lx_draw + self._lw + 1, clip_y + self.eh],
                radius=self.er, fill=BG,
            )
            if not self._cyclops:
                clip_y_r = ry_draw + self._rh - self._happy_h + 1
                d.rounded_rectangle(
                    [rx_draw - 1, clip_y_r, rx_draw + self._rw + 1, clip_y_r + self.eh],
                    radius=self.er, fill=BG,
                )

        # --- Push to OLED ---
        self.device.display(img)
