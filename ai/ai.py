"""
Robot AI pipeline — Gemini Live multimodal via pipecat transport.
Uses RobotTransport for mic (pw-cat) → Gemini → speaker (pw-cat) + camera.
"""

import asyncio
import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.google.gemini_live import GeminiLiveLLMService
from pipecat.services.google.gemini_live.llm import (
    GeminiVADParams,
    GeminiMediaResolution,
    StartSensitivity,
    EndSensitivity,
)

# Ensure project root is on path and takes priority
import sys
from pathlib import Path
_project_root = str(Path(__file__).resolve().parent.parent)
# Remove ai/ dir from path if present (avoids 'ai' resolving to current file)
_ai_dir = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _ai_dir]
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
os.chdir(_project_root)

from ai.tools import RobotHardware, register_tools, get_tools_schema
from ai.transport import RobotTransport, RobotTransportParams
from face.face import Face

load_dotenv()


# ─── System instruction ───
SYSTEM_INSTRUCTION = (
    "You are a robot assistant. You communicate ONLY through speech — your audio output IS your voice.\n\n"
    "CRITICAL RULES:\n"
    "1. ONLY speak when you have something meaningful to say in response to the user.\n"
    "2. Keep responses concise and natural. No filler, no narration.\n"
    "3. NEVER announce or describe your tool calls out loud. Tools are internal — "
    "call them silently. Do NOT say things like 'Let me look happy' or 'I'm nodding now'.\n"
    "4. Do NOT repeat yourself. Say it once, clearly.\n"
    "5. When the user is not talking to you, stay quiet. Do not comment on silence.\n\n"
    "You have tools to control your physical body and face. "
    "Use them naturally like a person uses body language — without narrating it. "
    "For example: if you agree, just nod (neck_gesture) while responding. "
    "Never tell the user you are using a tool — just use it.\n\n"
    "You already see the camera feed continuously — just describe what you see from the video stream.\n\n"
    "Available tools:\n"
    "- set_mood: change OLED face expression (default, tired, angry, happy, frozen, scary, curious)\n"
    "- look_at: move OLED eyes direction (N, NE, E, SE, S, SW, W, NW, center)\n"
    "- eye_action: trigger eye animation (blink, laugh, confuse, wink_left, wink_right)\n"
    "- move_neck: move neck incrementally (up/down/left/right/center, 1-10 steps)\n"
    "- set_neck_position: set exact pan/tilt servo positions (-1.0 to 1.0)\n"
    "- neck_gesture: nod or shake head\n"
    "- set_camera_mode: control camera tracking (face/object/search/idle)\n"
    "- get_camera_status: check camera mode and servo positions\n"
    "- debug_log: log a message to console (not spoken)"
)


async def main():
    # --- Hardware ---
    face = Face()

    # --- Transport: mic + speaker + camera ---
    transport = RobotTransport(
        RobotTransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=24000,
            audio_in_channels=1,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
            audio_out_channels=1,
            video_in_enabled=True,
            face=face,
        )
    )

    # --- LLM ---
    llm = GeminiLiveLLMService(
        api_key=os.getenv("GEMINI_API_KEY"),
        tools=get_tools_schema(),
        system_instruction=SYSTEM_INSTRUCTION,
        settings=GeminiLiveLLMService.Settings(
            model="gemini-3.1-flash-live-preview",
            voice="Puck",
            temperature=0.4,
            media_resolution=GeminiMediaResolution.LOW,
            language="ru",
            vad=GeminiVADParams(
                start_sensitivity=StartSensitivity.START_SENSITIVITY_LOW,
                end_sensitivity=EndSensitivity.END_SENSITIVITY_LOW,
                prefix_padding_ms=300,
                silence_duration_ms=1500,
            ),
        ),
    )

    # --- Register tools ---
    hw = RobotHardware(face=face, eyes=transport._eyes)

    register_tools(llm, hw)

    # --- Context + aggregators ---
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    # --- Pipeline ---
    pipeline = Pipeline(
        [
            transport.input(),
            user_aggregator,
            llm,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_function_call_interruption=False,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=0,  # disable idle timeout (local hardware, always running)
    )

    # --- Start ---
    # Kick off conversation with initial LLM run
    await task.queue_frames([LLMRunFrame()])

    # Unpause audio/video after LLM connects (give it 3s to establish session)
    async def unpause_after_connect():
        await asyncio.sleep(3)
        logger.info("Unpausing audio and video input")
        llm.set_audio_input_paused(False)
        llm.set_video_input_paused(False)

    asyncio.create_task(unpause_after_connect())

    # --- Run ---
    runner = PipelineRunner(handle_sigint=True)
    try:
        await runner.run(task)
    finally:
        await transport.cleanup()
        face.clear()


if __name__ == "__main__":
    asyncio.run(main())
