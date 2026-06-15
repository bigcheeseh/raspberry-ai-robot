"""
Custom pipecat transport for robot hardware.
Wraps pw-cat mic (Ears), pw-cat speaker (Mouth), and PiCamera (Eyes).
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

from loguru import logger

from pipecat.frames.frames import (
    InputAudioRawFrame,
    InputImageRawFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

from ears.ears import Ears, _find_node
from mouth.mouth import Mouth
from eyes.eyes import Eyes
from face.face import Face


class RobotTransportParams(TransportParams):
    """Params for robot hardware transport."""
    face: Optional[Face] = None


# Pre-allocated silence for mic muting during bot speech
_MIC_SILENCE = b'\x00' * 4096

# Module-level shared state for echo suppression.
# [0] = bot is speaking (bool), [1] = unmute-at timestamp (float)
_echo_gate = [False, 0.0]


class RobotInputTransport(BaseInputTransport):
    """Reads audio from USB mic (pw-cat) and video from PiCamera."""

    def __init__(self, params: RobotTransportParams, ears: Ears, eyes: Eyes):
        super().__init__(params)
        self._ears = ears
        self._eyes = eyes
        self._running = False
        # Separate executors so camera work never blocks mic reads
        self._mic_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mic")
        self._cam_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cam")

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._running = True
        # Start mic reader thread
        self._mic_task = asyncio.create_task(self._mic_loop())
        # Start camera reader thread (if video enabled)
        if self._params.video_in_enabled:
            self._cam_task = asyncio.create_task(self._cam_loop())
        await self.set_transport_ready(frame)

    async def cleanup(self):
        self._running = False
        self._mic_executor.shutdown(wait=False)
        self._cam_executor.shutdown(wait=False)
        await super().cleanup()

    async def _mic_loop(self):
        """Read audio from pw-cat mic and push to pipeline.
        
        read_chunk() blocks for ~85ms waiting for data, so no sleep needed.
        While bot is speaking, sends silence to prevent acoustic echo from
        triggering Gemini's VAD and interrupting the bot's own speech.
        """
        loop = asyncio.get_event_loop()
        count = 0
        muted = 0
        none_count = 0
        logger.info("mic: loop started")
        while self._running:
            try:
                chunk = await loop.run_in_executor(self._mic_executor, self._ears.read_chunk)
                if chunk:
                    count += 1
                    none_count = 0
                    # Suppress echo: send silence while bot speaks
                    # Auto-unmute when unmute_at timestamp passes
                    now = time.time()
                    if _echo_gate[0] and now > _echo_gate[1]:
                        _echo_gate[0] = False
                    if _echo_gate[0]:
                        muted += 1
                        chunk = _MIC_SILENCE
                        if muted == 1:
                            logger.debug("mic: muted (bot speaking)")
                    elif muted > 0:
                        logger.debug(f"mic: unmuted after {muted} silent frames")
                        muted = 0
                    frame = InputAudioRawFrame(
                        audio=chunk,
                        sample_rate=self._ears.SAMPLE_RATE,
                        num_channels=self._ears.CHANNELS,
                    )
                    await self.push_audio_frame(frame)
                    if count % 200 == 1:
                        logger.info(f"mic: pushed {count} frames (muted={muted})")
                else:
                    none_count += 1
                    if none_count % 10 == 1:
                        logger.warning(f"mic: read_chunk returned None ({none_count}x)")
                    await asyncio.sleep(0.05)
            except Exception as e:
                if self._running:
                    logger.error(f"mic: {e}", exc_info=True)
                await asyncio.sleep(0.1)
        logger.info(f"mic: loop ended after {count} frames")

    async def _cam_loop(self):
        """Read camera frames and push to pipeline."""
        loop = asyncio.get_event_loop()
        count = 0
        while self._running:
            try:
                raw, size = await loop.run_in_executor(self._cam_executor, self._eyes.get_frame_raw)
                if raw and size:
                    count += 1
                    frame = InputImageRawFrame(image=raw, size=size, format="RGB")
                    await self.push_video_frame(frame)
                    if count % 10 == 1:
                        logger.debug(f"cam: pushed {count} video frames ({size[0]}x{size[1]})")
            except Exception as e:
                if self._running:
                    logger.error(f"cam: {e}")
            await asyncio.sleep(0.2)  # 5 fps


class RobotOutputTransport(BaseOutputTransport):
    """Writes audio to BT speaker (pw-cat) and animates face."""

    def __init__(self, params: RobotTransportParams, mouth: Mouth, face: Optional[Face]):
        super().__init__(params)
        self._mouth = mouth
        self._face = face
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._is_speaking = False      # track state to avoid redundant mood switches
        self._silence_since = 0.0      # when RMS last dropped below threshold

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def cleanup(self):
        _echo_gate[0] = False
        await super().cleanup()
        if self._face:
            self._face.set_mood("default")

    _out_count = 0
    _last_write_time = 0

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write audio to BT speaker via pw-cat + animate face."""
        if not frame.audio:
            return False
        self._out_count += 1
        now = time.time()
        # Mark bot as speaking — mic loop will send silence to suppress echo
        # [0] = speaking flag, [1] = unmute-at timestamp (300ms after last audio frame)
        _echo_gate[0] = True
        _echo_gate[1] = now + 0.3
        if self._out_count % 50 == 1 or (now - self._last_write_time > 5):
            pw_alive = self._mouth._process and self._mouth._process.poll() is None
            logger.info(f"speaker: frame #{self._out_count} ({len(frame.audio)}B, pw-cat alive={pw_alive})")
        self._last_write_time = now

        # Face mood: only switch on state transitions (not every frame)
        if self._face:
            if len(frame.audio) >= 2:
                samples = np.frombuffer(frame.audio, dtype=np.int16)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                if rms > 500:
                    self._silence_since = 0.0
                    if not self._is_speaking:
                        self._is_speaking = True
                        self._face.set_mood("happy")
                else:
                    if self._silence_since == 0.0:
                        self._silence_since = now
                    # Only switch back to default after 200ms of silence
                    # (avoids flicker during natural speech pauses)
                    if self._is_speaking and (now - self._silence_since > 0.2):
                        self._is_speaking = False
                        self._face.set_mood("default")

        # Write to pw-cat (non-blocking)
        await self.get_event_loop().run_in_executor(
            self._executor, self._mouth.write, frame.audio
        )
        return True


class RobotTransport(BaseTransport):
    """Complete robot transport: USB mic → pipeline → BT speaker."""

    def __init__(self, params: RobotTransportParams):
        super().__init__()
        self._params = params
        self._face = params.face

        # Hardware
        self._ears = Ears(sample_rate=params.audio_in_sample_rate or 24000)
        self._eyes = Eyes()
        self._mouth = Mouth()

        self._input: Optional[RobotInputTransport] = None
        self._output: Optional[RobotOutputTransport] = None

    def input(self) -> FrameProcessor:
        if not self._input:
            self._input = RobotInputTransport(self._params, self._ears, self._eyes)
        return self._input

    def output(self) -> FrameProcessor:
        if not self._output:
            self._output = RobotOutputTransport(self._params, self._mouth, self._face)
        return self._output

    async def cleanup(self):
        self._ears.close()
        self._mouth.close()
        self._eyes.stop()
