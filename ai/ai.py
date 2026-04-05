import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv

# Pipecat core
from pipecat.frames.frames import (
    Frame,
    AudioRawFrame,
    InputImageRawFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection

# Pipecat Google Service
from pipecat.services.google.gemini_live import GeminiLiveLLMService

# Pipecat function call params
from pipecat.services.llm_service import FunctionCallParams

# Custom modules
from ai.tools import RobotHardwareTools
from face.face import Face

load_dotenv()

# --- Hardware init ---
oled = Face()
BASE_DIR = Path(__file__).resolve().parent.parent
oled.load_animation("idle", str(BASE_DIR / "face" / "animation_frames" / "idle"))
oled.load_animation("speaking", str(BASE_DIR / "face" / "animation_frames" / "speaking"))
oled.set_animation("idle")

hardware = RobotHardwareTools(oled)

# --- Tool functions (new FunctionCallParams style) ---

async def change_emotion_tool(params: FunctionCallParams):
    emotion = params.arguments.get("emotion", "idle")
    hardware.set_display_state(emotion)
    await params.result_callback({"status": "success", "emotion": emotion})

async def move_neck_tool(params: FunctionCallParams):
    direction = params.arguments.get("direction", "center")
    result = hardware.move_neck(direction)
    await params.result_callback({"status": "success", "result": result})

async def get_visual_context_tool(params: FunctionCallParams):
    frame_b64 = hardware.get_camera_frame()
    await params.result_callback({"image_data": frame_b64 or "no frame"})


# --- Custom audio/display output processor ---

class RobotAudioOutput(FrameProcessor):
    """Handles audio output and face animation based on bot speaking state."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStoppedSpeakingFrame):
            # Ensure face returns to idle when the bot finishes speaking
            hardware.mouth.stop_speaking()
        elif isinstance(frame, AudioRawFrame):
            # Mouth.play() handles both: BT speaker output + RMS face animation
            hardware.play_audio_chunk(frame.audio)

        # Always push the frame downstream
        await self.push_frame(frame, direction)


async def main():
    # 1. Initialize Gemini Live service
    llm = GeminiLiveLLMService(
        api_key=os.getenv("GOOGLE_API_KEY"),
        system_instruction=(
            "You are a helpful robot with an OLED face and camera eyes. "
            "You can change your facial expression, move your neck, and see through your camera. "
            "Use tools when appropriate."
        ),
        settings=GeminiLiveLLMService.Settings(
            model="gemini-3.1-flash-live-preview",
            voice="Puck",
            temperature=0.7,
        ),
    )

    # Register tool functions (new single-param style)
    llm.register_function("change_emotion", change_emotion_tool)
    llm.register_function("move_neck", move_neck_tool)
    llm.register_function("get_visual_context", get_visual_context_tool)

    # 2. Audio + face animation output processor
    audio_output = RobotAudioOutput()

    # 3. Build pipeline
    pipeline = Pipeline([
        llm,
        audio_output,
    ])

    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

    # 4. Video push loop — sends camera frames to the LLM
    async def video_push_loop():
        while True:
            try:
                raw_bytes, size = hardware.get_camera_frame_raw()
                if raw_bytes and size:
                    await task.queue_frame(
                        InputImageRawFrame(image=raw_bytes, size=size, format="jpeg")
                    )
            except Exception as e:
                print(f"[WARN] Video push error: {e}")
            await asyncio.sleep(0.5)  # ~2 FPS

    # 5. Run
    runner = PipelineRunner()

    try:
        await asyncio.gather(
            runner.run(task),
            video_push_loop(),
        )
    except asyncio.CancelledError:
        print("[INFO] Task cancelled.")
    except KeyboardInterrupt:
        print("[INFO] Stop signal received (Ctrl+C).")
    finally:
        print("[CLEANUP] Shutting down systems...")
        hardware.close()
        print("[SUCCESS] Robot powered down.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        hardware.close()
