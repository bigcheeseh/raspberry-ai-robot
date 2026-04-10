"""
Custom pipecat transport for robot hardware.
Wraps pw-cat mic (Ears), pw-cat speaker (Mouth), and PiCamera (Eyes).
"""

import asyncio
import struct
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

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


class RobotInputTransport(BaseInputTransport):
    """Reads audio from USB mic (pw-cat) and video from PiCamera."""

    def __init__(self, params: RobotTransportParams, ears: Ears, eyes: Eyes):
        super().__init__(params)
        self._ears = ears
        self._eyes = eyes
        self._running = False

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
        await super().cleanup()

    async def _mic_loop(self):
        """Read audio from pw-cat mic and push to pipeline."""
        loop = asyncio.get_event_loop()
        count = 0
        while self._running:
            try:
                chunk = await loop.run_in_executor(None, self._ears.read_chunk)
                if chunk:
                    count += 1
                    frame = InputAudioRawFrame(
                        audio=chunk,
                        sample_rate=self._ears.SAMPLE_RATE,
                        num_channels=self._ears.CHANNELS,
                    )
                    await self.push_audio_frame(frame)
                    if count % 100 == 1:
                        logger.debug(f"mic: pushed {count} audio frames")
            except Exception as e:
                if self._running:
                    logger.error(f"mic: {e}")
            await asyncio.sleep(0.01)

    async def _cam_loop(self):
        """Read camera frames and push to pipeline."""
        loop = asyncio.get_event_loop()
        count = 0
        while self._running:
            try:
                raw, size = await loop.run_in_executor(None, self._eyes.get_frame_raw)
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

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def cleanup(self):
        await super().cleanup()
        if self._face:
            self._face.set_animation("idle", fps=7)

    _out_count = 0

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write audio to BT speaker via pw-cat + animate face."""
        if not frame.audio:
            return False
        self._out_count += 1
        if self._out_count % 50 == 1:
            logger.debug(f"speaker: writing frame #{self._out_count} ({len(frame.audio)} bytes)")

        # Face animation based on audio amplitude
        if self._face:
            n = len(frame.audio) // 2
            if n > 0:
                samples = struct.unpack(f"<{n}h", frame.audio)
                rms = math.sqrt(sum(s * s for s in samples) / n)
                if rms > 500:
                    self._face.set_animation("speaking", fps=12)
                else:
                    self._face.set_animation("idle", fps=7)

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
        self._ears = Ears()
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
