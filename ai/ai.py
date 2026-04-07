"""
Robot AI pipeline — Gemini Live multimodal with mic, speaker, camera, OLED face.
Manual audio/video push (no transport — raw hardware via pw-cat).
"""

import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InputImageRawFrame,
    InputTextRawFrame,
    LLMContextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.gemini_live import GeminiLiveLLMService

from ai.tools import RobotHardwareTools, register_tools
from face.face import Face

load_dotenv()

# --- Logging ---
logging.basicConfig(level=logging.WARNING)
logging.getLogger("pipecat").setLevel(logging.INFO)
log = logging.getLogger("robot")
log.setLevel(logging.DEBUG)

# --- Hardware ---
oled = Face()
hw = RobotHardwareTools(oled)

# --- Counters ---
count = {"audio_in": 0, "audio_out": 0, "video_in": 0, "text_in": 0}


# ---------------------------------------------------------------------------
# Output processor — catches TTS audio from Gemini, sends to BT speaker
# ---------------------------------------------------------------------------
class SpeakerOutput(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            hw.mouth.start_speaking()

        elif isinstance(frame, BotStoppedSpeakingFrame):
            hw.mouth.stop_speaking()

        elif isinstance(frame, TTSAudioRawFrame):
            count["audio_out"] += 1
            # Offload blocking pw-cat write to thread
            asyncio.get_event_loop().run_in_executor(None, hw.mouth.play, frame.audio)

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
async def main():
    shutting_down = False

    # 1. LLM
    llm = GeminiLiveLLMService(
        api_key=os.getenv("GEMINI_API_KEY"),
        system_instruction=(
            "You are a friendly robot with animated OLED eyes and a camera. "
            "Your eyes show moods and look around. Use your tools expressively:\n"
            "- set_mood: change expression (default, tired, angry, happy, frozen, scary, curious)\n"
            "- look_at: move eyes (N, NE, E, SE, S, SW, W, NW, center)\n"
            "- eye_action: blink, laugh, confuse, wink_left, wink_right\n"
            "- move_neck: turn head (up, down, left, right, center)\n"
            "- get_visual_context: take a photo with your camera\n"
            "React with appropriate moods — look happy when greeting, confused when puzzled, "
            "angry when frustrated. Look toward the person speaking. Blink naturally."
        ),
        settings=GeminiLiveLLMService.Settings(
            model="gemini-3.1-flash-live-preview",
            voice="Puck",
            temperature=0.7,
        ),
    )
    register_tools(llm, hw)

    # 2. Pipeline: LLM → Speaker
    task = PipelineTask(
        Pipeline([llm, SpeakerOutput()]),
        params=PipelineParams(allow_interruptions=True),
    )
    # Unlock Gemini realtime input with empty context
    await task.queue_frame(LLMContextFrame(context=LLMContext()))

    # ------------------------------------------------------------------
    # Mic → Gemini (continuous PCM stream, no client-side VAD)
    # ------------------------------------------------------------------
    async def mic_loop():
        loop = asyncio.get_event_loop()
        while not shutting_down:
            try:
                chunk = await loop.run_in_executor(None, hw.ears.listen)
                if chunk:
                    count["audio_in"] += 1
                    await task.queue_frame(InputAudioRawFrame(
                        audio=chunk,
                        sample_rate=hw.ears.SAMPLE_RATE,
                        num_channels=hw.ears.CHANNELS,
                    ))
            except Exception as e:
                if not shutting_down:
                    log.error(f"mic: {e}")
            await asyncio.sleep(0.01)

    # ------------------------------------------------------------------
    # Camera → Gemini (one frame every 0.5s)
    # ------------------------------------------------------------------
    async def cam_loop():
        while not shutting_down:
            try:
                raw, size = hw.get_camera_frame_raw()
                if raw and size:
                    count["video_in"] += 1
                    await task.queue_frame(
                        InputImageRawFrame(image=raw, size=size, format="RGB")
                    )
            except Exception as e:
                if not shutting_down:
                    log.error(f"cam: {e}")
            await asyncio.sleep(0.5)

    # ------------------------------------------------------------------
    # Terminal — user commands + text prompts
    # ------------------------------------------------------------------
    async def terminal():
        nonlocal shutting_down
        loop = asyncio.get_event_loop()

        HELP = (
            "\n--- Robot Terminal ---\n"
            "  <text>   send text prompt to AI\n"
            "  status   show system status\n"
            "  mute     mute mic\n"
            "  unmute   unmute mic\n"
            "  idle     face → idle\n"
            "  speak    face → speaking\n"
            "  quit     shutdown\n"
            "  help     show this\n"
            "------------------------\n"
        )
        print(HELP)

        while not shutting_down:
            try:
                cmd = (await loop.run_in_executor(None, input, "robot> ")).strip()
                if not cmd:
                    continue

                if cmd in ("quit", "exit", "q"):
                    shutting_down = True
                    hw.close()
                    print("Bye.")
                    os._exit(0)

                elif cmd == "status":
                    ep = hw.ears._process.poll() if hw.ears._process else "X"
                    mp = hw.mouth._process.poll() if hw.mouth._process else "X"
                    aec = "MUTED" if hw.ears.is_muted_by_aec else "ok"
                    print(f"  ears={ep}  mouth={mp}  aec={aec}")
                    print(f"  audio_in={count['audio_in']}  audio_out={count['audio_out']}  video={count['video_in']}")

                elif cmd == "mute":
                    hw.ears._active = False
                    print("  muted")

                elif cmd == "unmute":
                    hw.ears._open()
                    print("  unmuted")

                elif cmd == "idle":
                    hw.oled.set_mood("default")
                    print("  mood → default")

                elif cmd == "speak":
                    hw.oled.set_mood("happy")
                    print("  mood → happy")

                elif cmd == "help":
                    print(HELP)

                else:
                    count["text_in"] += 1
                    log.info(f"text #{count['text_in']}: {cmd}")
                    await task.queue_frame(InputTextRawFrame(text=cmd))

            except EOFError:
                break
            except Exception as e:
                if not shutting_down:
                    print(f"  error: {e}")

    # ------------------------------------------------------------------
    # Run everything
    # ------------------------------------------------------------------
    runner = PipelineRunner()
    try:
        await asyncio.gather(
            runner.run(task),
            mic_loop(),
            cam_loop(),
            terminal(),
        )
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        if not shutting_down:
            hw.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        hw.close()
