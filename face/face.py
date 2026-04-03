from luma.core.interface.serial import spi
from luma.oled.device import ssd1351
from luma.core.render import canvas
from PIL import ImageFont, Image
import time
import os
import threading

class FaceOLED:
    def __init__(self, port=0, device=0, bus_speed=8000000, dc=25, rst=27):
        """Initialize OLED with a background animation thread."""
        try:
            self.serial = spi(
                port=port, 
                device=device, 
                bus_speed_hz=bus_speed, 
                gpio_DC=dc, 
                gpio_RST=rst
            )
            self.device = ssd1351(self.serial, width=128, height=128)
            self.active = True
            
            # Animation state
            self.animations = {}
            self.current_anim = None
            self.frame_idx = 0
            self.target_fps = 7
            
            # Threading control
            self.running = True
            self.thread = threading.Thread(target=self._animation_loop, daemon=True)
            self.thread.start()
            
            print("[INFO] OLED started with background thread.")
        except Exception as e:
            print(f"[ERROR] OLED startup failed: {e}")
            self.active = False

    def load_animation(self, anim_name, folder_path):
        """Pre-load frames into memory."""
        if not self.active: return
        frames = []
        try:
            files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg'))])
            for f in files:
                path = os.path.join(folder_path, f)
                img = Image.open(path).resize((128, 128)).convert("RGB")
                frames.append(img)
            self.animations[anim_name] = frames
            print(f"[INFO] Loaded {len(frames)} frames for '{anim_name}'.")
        except Exception as e:
            print(f"[ERROR] Failed to load '{anim_name}': {e}")

    def set_animation(self, anim_name, fps=7):
        """Switch current animation and set its speed."""
        if anim_name in self.animations and self.current_anim != anim_name:
            self.current_anim = anim_name
            self.frame_idx = 0
            self.target_fps = fps

    def _animation_loop(self):
        """Background thread loop for smooth, non-blocking animation."""
        while self.running:
            if self.active and self.current_anim:
                frames = self.animations.get(self.current_anim)
                if frames:
                    # Push current frame
                    self.device.display(frames[self.frame_idx])
                    # Move to next
                    self.frame_idx = (self.frame_idx + 1) % len(frames)
            
            # Control timing based on target FPS
            time.sleep(1.0 / self.target_fps)

    def clear(self):
        """Stop thread and clear screen."""
        self.running = False
        if self.active:
            self.device.clear()
