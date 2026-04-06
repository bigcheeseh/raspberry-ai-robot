"""
Main AI pipeline — Gemini Live + robot hardware.
All tool definitions live in ai/tools.py.
"""

import asyncio
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# Only show robot and pipecat INFO+, silence noisy websocket/urllib debug
logging.basicConfig(level=logging.WARNING)
logging.getLogger("pipecat").setLevel(logging.INFO)
logger = logging.getLogger("robot")
logger.setLevel(logging.DEBUG)

# Pipecat core
from pipecat.frames.frames import (
    Frame,
    AudioRawFrame,
    InputAudioRawFrame,
    InputImageRawFrame,
    InputTextRawFrame,
    LLMContextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    TTSAudioRawFrame,
    EndFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.processors.aggregators.llm_context import LLMContext

# Pipecat Google Service
from pipecat.services.google.gemini_live import GeminiLiveLLMService

# All hardware + tools in one place
from ai.tools import RobotHardwareTools, register_tools
from face.face import Face

load_dotenv()

# --- Hardware init ---
oled = Face()
BASE_DIR = Path(__file__).resolve().parent.parent
oled.load_animation("idle", str(BASE_DIR / "face" / "animation_frames" / "idle"))
oled.load_animation("speaking", str(BASE_DIR / "face" / "animation_frames" / "speaking"))
oled.set_animation("idle")

hardware = RobotHardwareTools(oled)

# Debug counters
_dbg = {
    "audio_in": 0,
    "video_in": 0,
    "text_in": 0,
    "audio_out": 0,
    "frames_seen": 0,
}


# --- Debug output processor — logs EVERY frame flowing through ---

class RobotAudioOutput(FrameProcessor):
    """Sends audio to BT speaker and syncs OLED face."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            logger.info("🔊 BOT STARTED SPEAKING")
            hardware.mouth.start_speaking()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            logger.info("🔇 BOT STOPPED SPEAKING")
            hardware.mouth.stop_speaking()
        elif isinstance(frame, TTSAudioRawFrame):
            _dbg["audio_out"] += 1
            # Offload blocking write to thread so we don't block the event loop
            loop = asyncio.get_event_loop()
            loop.run_in_executor(None, hardware.play_audio_chunk, frame.audio)
        elif isinstance(frame, AudioRawFrame):
            _dbg["audio_out"] += 1
            loop = asyncio.get_event_loop()
            loop.run_in_executor(None, hardware.play_audio_chunk, frame.audio)

        await self.push_frame(frame, direction)


async def main():
    # 1. Gemini Live service
    llm = GeminiLiveLLMService(
        api_key=os.getenv("GEMINI_API_KEY"),
        system_instruction=(
            "You are a helpful robot with an OLED face and camera eyes. "
            "You can change your facial expression, move your neck, and see through your camera. "
            "You have a debug_log tool to print messages to the console. "
            "Use tools when appropriate."
        ),
        settings=GeminiLiveLLMService.Settings(
            model="gemini-3.1-flash-live-preview",
            voice="Puck",
            temperature=0.7,
        ),
    )

    # 2. Register ALL tools from tools.py
    register_tools(llm, hardware)

    # 3. Build pipeline
    audio_output = RobotAudioOutput()
    pipeline = Pipeline([llm, audio_output])
    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

    # CRITICAL: Send initial empty context to unlock realtime input.
    logger.info("📤 Queuing initial LLMContextFrame to unlock realtime input...")
    await task.queue_frame(LLMContextFrame(context=LLMContext()))

    # Shared shutdown flag
    shutting_down = False

    # 4. Video push loop — camera frames to LLM
    async def video_push_loop():
        while not shutting_down:
            try:
                raw_bytes, size = hardware.get_camera_frame_raw()
                if raw_bytes and size:
                    _dbg["video_in"] += 1
                    if _dbg["video_in"] <= 3 or _dbg["video_in"] % 20 == 0:
                        logger.info(f"📷 Video frame #{_dbg['video_in']}: {len(raw_bytes)} bytes, {size}")
                    await task.queue_frame(
                        InputImageRawFrame(image=raw_bytes, size=size, format="RGB")
                    )
            except Exception as e:
                if not shutting_down:
                    logger.error(f"Video push error: {e}")
            await asyncio.sleep(0.5)

    # 5. Audio push loop — mic audio to LLM
    async def audio_push_loop():
        loop = asyncio.get_event_loop()
        _audio_none_count = 0
        while not shutting_down:
            try:
                audio_chunk = await loop.run_in_executor(None, hardware.ears.listen)
                if audio_chunk:
                    _dbg["audio_in"] += 1
                    _audio_none_count = 0
                    if _dbg["audio_in"] <= 5 or _dbg["audio_in"] % 100 == 0:
                        logger.info(f"🎙 Audio in #{_dbg['audio_in']}: {len(audio_chunk)} bytes")
                    await task.queue_frame(
                        InputAudioRawFrame(
                            audio=audio_chunk,
                            sample_rate=hardware.ears.SAMPLE_RATE,
                            num_channels=hardware.ears.CHANNELS,
                        )
                    )
                else:
                    _audio_none_count += 1
                    if _audio_none_count == 100:
                        logger.warning(
                            f"🎙 Mic silent for ~100 chunks. "
                            f"active={hardware.ears._active} "
                            f"aec={hardware.ears.is_muted_by_aec}"
                        )
                        _audio_none_count = 0
            except Exception as e:
                if not shutting_down:
                    logger.error(f"Audio push error: {e}")
            await asyncio.sleep(0.01)

    # 6. Terminal input loop
    async def terminal_loop():
        nonlocal shutting_down
        loop = asyncio.get_event_loop()

        HELP_TEXT = (
            "\n--- Robot Terminal ---\n"
            "  Type text  → sends text prompt to AI\n"
            "  quit       → shutdown robot\n"
            "  status     → show system status\n"
            "  debug      → show frame counters\n"
            "  idle       → set face to idle\n"
            "  speak      → set face to speaking\n"
            "  mute       → mute mic (disable ears)\n"
            "  unmute     → unmute mic (enable ears)\n"
            "  help       → show this help\n"
            "------------------------\n"
        )
        print(HELP_TEXT)

        while not shutting_down:
            try:
                cmd = await loop.run_in_executor(None, input, "robot> ")
                cmd = cmd.strip()
                if not cmd:
                    continue

                if cmd in ("quit", "exit", "q"):
                    print("[CMD] Shutting down...")
                    shutting_down = True
                    hardware.close()
                    print("[SUCCESS] Robot powered down.")
                    os._exit(0)

                elif cmd == "debug":
                    print(f"[DEBUG COUNTERS]")
                    print(f"  Audio IN (mic→Gemini):  {_dbg['audio_in']}")
                    print(f"  Video IN (cam→Gemini):  {_dbg['video_in']}")
                    print(f"  Text  IN (term→Gemini): {_dbg['text_in']}")
                    print(f"  Audio OUT (Gemini→spk): {_dbg['audio_out']}")
                    print(f"  Total frames processed: {_dbg['frames_seen']}")

                elif cmd == "status":
                    ts = datetime.now().strftime("%H:%M:%S")
                    ear_poll = hardware.ears._process.poll() if hardware.ears._process else "no process"
                    mouth_poll = hardware.mouth._process.poll() if hardware.mouth._process else "no process"
                    print(f"[STATUS {ts}]")
                    print(f"  Ears:   {'active' if hardware.ears._active else 'INACTIVE'}  pw-cat={ear_poll}")
                    print(f"  Mouth:  {'active' if hardware.mouth._active else 'INACTIVE'}  pw-cat={mouth_poll}")
                    print(f"  AEC:    {'MUTED' if hardware.ears.is_muted_by_aec else 'listening'}")
                    print(f"  Audio: in={_dbg['audio_in']} out={_dbg['audio_out']}")

                elif cmd == "idle":
                    hardware.set_display_state("idle")
                    print("[CMD] Face → idle")

                elif cmd == "speak":
                    hardware.set_display_state("speaking")
                    print("[CMD] Face → speaking")

                elif cmd == "mute":
                    hardware.ears._active = False
                    print("[CMD] Mic muted")

                elif cmd == "unmute":
                    hardware.ears._open()
                    print(f"[CMD] Mic unmuted (active={hardware.ears._active})")

                elif cmd == "help":
                    print(HELP_TEXT)

                else:
                    # Send text prompt to AI
                    _dbg["text_in"] += 1
                    logger.info(f"📝 Text prompt #{_dbg['text_in']}: \"{cmd}\"")
                    await task.queue_frame(InputTextRawFrame(text=cmd))

            except EOFError:
                break
            except Exception as e:
                if not shutting_down:
                    print(f"[TERMINAL ERROR] {e}")

    # 7. Run all loops
    runner = PipelineRunner()

    try:
        await asyncio.gather(
            runner.run(task),
            video_push_loop(),
            audio_push_loop(),
            terminal_loop(),
        )
    except asyncio.CancelledError:
        pass
    except KeyboardInterrupt:
        print("\n[INFO] Ctrl+C received.")
    finally:
        if not shutting_down:
            print("[CLEANUP] Shutting down...")
            hardware.close()
            print("[SUCCESS] Robot powered down.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        hardware.close()
    except SystemExit:
        pass
