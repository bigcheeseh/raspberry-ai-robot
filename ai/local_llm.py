"""
Local LLM pipeline — connects to a local OpenAI-compatible REST API
with native multimodal audio support (e.g. vLLM serving Gemma-4).

Pipeline:  transport.input() → VAD → LocalMultimodalLLM → transport.output()

How it works:
  1. VAD detects speech start/end
  2. Audio is accumulated during speech, encoded to base64 WAV
  3. Latest camera frame is captured as base64 JPEG
  4. POST to /v1/chat/completions with {"type":"input_audio"} + streaming
  5. Audio chunks from SSE are played immediately (no TTS needed)
  6. Tool calls are executed and results sent back for follow-up
"""

import asyncio
import base64
import io
import json
import os
import struct
import sys
import wave
from pathlib import Path

import httpx
from loguru import logger
from PIL import Image

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InputImageRawFrame,
    OutputAudioRawFrame,
    StartFrame,
    EndFrame,
    CancelFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.audio.vad.silero import SileroVADAnalyzer

# Ensure project root is on path
_project_root = str(Path(__file__).resolve().parent.parent)
_ai_dir = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _ai_dir]
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
os.chdir(_project_root)

from dotenv import load_dotenv

load_dotenv()

from ai.tools import RobotHardware, register_tools, get_openai_tools_schema, execute_tool
from ai.transport import RobotTransport, RobotTransportParams
from face.face import Face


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
    "Use them naturally like a person uses body language — without narrating it.\n\n"
    "You already see the camera feed continuously — just describe what you see.\n\n"
    "Available tools:\n"
    "- set_mood, look_at, eye_action, move_neck, set_neck_position,\n"
    "  neck_gesture, set_camera_mode, get_camera_status, debug_log"
)


# ═══════════════════════════════════════════════════════════════════
#  Custom processor: captures audio + video, talks to REST API
# ═══════════════════════════════════════════════════════════════════

class LocalMultimodalLLM(FrameProcessor):
    """
    Pipecat FrameProcessor that:
      - Accumulates audio between VAD speech events
      - Encodes audio → base64 WAV, camera frame → base64 JPEG
      - Sends to /v1/chat/completions with streaming
      - Pushes audio response chunks for immediate playback
      - Handles tool calls
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "sk-not-needed",
        system_instruction: str = "",
        tools: list | None = None,
        hw: RobotHardware | None = None,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._tools = tools or []
        self._hw = hw
        self._input_sample_rate = input_sample_rate    # mic rate (for WAV encoding)
        self._output_sample_rate = output_sample_rate  # speaker rate (for playback)

        # Audio accumulation
        self._audio_buffer = bytearray()
        self._is_speaking = False

        # Latest camera frame (RGB raw bytes + size)
        self._latest_image_bytes: bytes | None = None
        self._latest_image_size: tuple | None = None

        # Conversation history
        self._messages: list[dict] = []
        if system_instruction:
            self._messages.append({"role": "system", "content": system_instruction})

        # HTTP client (created lazily)
        self._client: httpx.AsyncClient | None = None
        self._processing = False

        # Debug counters
        self._audio_frame_count = 0
        self._image_frame_count = 0
        self._other_frame_count = 0

    # ── lifecycle ──

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            self._audio_buffer = bytearray()
            self._is_speaking = True
            logger.info("🎤 VAD: Speech STARTED — recording")

        elif isinstance(frame, InputAudioRawFrame):
            self._audio_frame_count += 1
            if self._audio_frame_count % 100 == 1:
                logger.debug(f"🔊 Audio frame #{self._audio_frame_count} "
                             f"({len(frame.audio)}B, {frame.sample_rate}Hz, speaking={self._is_speaking})")
            if self._is_speaking:
                self._audio_buffer.extend(frame.audio)

        elif isinstance(frame, InputImageRawFrame):
            self._image_frame_count += 1
            # Keep latest camera frame for next turn
            self._latest_image_bytes = frame.image
            self._latest_image_size = frame.size

        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._is_speaking = False
            if len(self._audio_buffer) > 512:  # ignore tiny clicks
                logger.info(f"🎤 VAD: Speech ENDED — {len(self._audio_buffer)} bytes captured, sending to LLM...")
                asyncio.create_task(self._process_turn())
            else:
                logger.info(f"🎤 VAD: Speech ended but too short ({len(self._audio_buffer)} bytes), ignored")

        else:
            self._other_frame_count += 1
            if self._other_frame_count <= 5:
                logger.debug(f"📦 Passthrough frame: {type(frame).__name__}")
            # Pass through system frames (Start, End, Cancel, etc.)
            await self.push_frame(frame, direction)

    async def cleanup(self):
        if self._client:
            await self._client.aclose()
        await super().cleanup()

    # ── helpers ──

    def _ensure_client(self):
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(120.0, connect=10.0)
            )

    def _encode_audio_wav_b64(self, pcm_data: bytes) -> str:
        """Encode raw PCM16 audio to base64 WAV."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(self._input_sample_rate)
            wf.writeframes(pcm_data)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _encode_image_jpeg_b64(self) -> str | None:
        """Encode latest RGB camera frame to base64 JPEG."""
        if self._latest_image_bytes is None or self._latest_image_size is None:
            return None
        try:
            w, h = self._latest_image_size
            img = Image.frombytes("RGB", (w, h), self._latest_image_bytes)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=70)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as e:
            logger.warning(f"Image encoding failed: {e}")
            return None

    # ── main turn processing ──

    async def _process_turn(self):
        """Send accumulated audio + image to LLM, stream audio response back."""
        if self._processing:
            logger.warning("Already processing a turn, skipping")
            return

        self._processing = True
        self._ensure_client()

        try:
            # Build user message content
            audio_b64 = self._encode_audio_wav_b64(bytes(self._audio_buffer))
            content: list[dict] = [
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
            ]

            image_b64 = self._encode_image_jpeg_b64()
            if image_b64:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                })

            self._messages.append({"role": "user", "content": content})

            # Stream LLM response
            await self._stream_completion()

        except Exception as e:
            logger.error(f"Turn processing error: {e}")
        finally:
            self._processing = False

    async def _stream_completion(self):
        """Make streaming POST to /v1/chat/completions and handle response."""
        body = {
            "model": self._model,
            "messages": self._messages,
            "modalities": ["audio", "text"],
            "audio": {"voice": "alloy", "format": "pcm16"},
            "stream": True,
        }
        if self._tools:
            body["tools"] = self._tools

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        assistant_text = ""
        assistant_audio_id = None
        tool_calls_acc: dict[int, dict] = {}

        try:
            async with self._client.stream(
                "POST",
                f"{self._base_url}/v1/chat/completions",
                json=body,
                headers=headers,
            ) as response:
                if response.status_code != 200:
                    error_body = await response.aread()
                    logger.error(f"LLM API error {response.status_code}: {error_body.decode()[:500]}")
                    return

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break

                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})

                    # ── Audio chunks → immediate playback ──
                    audio_data = delta.get("audio", {})
                    if isinstance(audio_data, dict) and "data" in audio_data:
                        try:
                            pcm = base64.b64decode(audio_data["data"])
                            await self.push_frame(OutputAudioRawFrame(
                                audio=pcm,
                                sample_rate=self._output_sample_rate,
                                num_channels=1,
                            ))
                        except Exception as e:
                            logger.warning(f"Audio decode error: {e}")
                    if isinstance(audio_data, dict) and "id" in audio_data:
                        assistant_audio_id = audio_data["id"]

                    # ── Text content ──
                    text_chunk = delta.get("content")
                    if text_chunk:
                        assistant_text += text_chunk

                    # ── Tool calls (accumulated across chunks) ──
                    for tc in delta.get("tool_calls", []):
                        idx = tc.get("index", 0)
                        if idx not in tool_calls_acc:
                            tool_calls_acc[idx] = {
                                "id": tc.get("id", ""),
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        if tc.get("id"):
                            tool_calls_acc[idx]["id"] = tc["id"]
                        fn = tc.get("function", {})
                        if "name" in fn and fn["name"]:
                            tool_calls_acc[idx]["function"]["name"] += fn["name"]
                        if "arguments" in fn and fn["arguments"]:
                            tool_calls_acc[idx]["function"]["arguments"] += fn["arguments"]

        except httpx.ConnectError as e:
            logger.error(f"Cannot connect to LLM at {self._base_url}: {e}")
            return
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            return

        # ── Save assistant message in history ──
        assistant_msg: dict = {"role": "assistant"}
        if assistant_text:
            assistant_msg["content"] = assistant_text
            logger.info(f"🤖 Text: {assistant_text[:100]}...")
        if assistant_audio_id:
            assistant_msg["audio"] = {"id": assistant_audio_id}
        if tool_calls_acc:
            assistant_msg["tool_calls"] = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
        self._messages.append(assistant_msg)

        # ── Execute tool calls if any ──
        if tool_calls_acc and self._hw:
            await self._execute_tool_calls(tool_calls_acc)

    # ── tool execution ──

    async def _execute_tool_calls(self, tool_calls_acc: dict):
        """Execute tool calls and send results back to LLM."""
        for idx in sorted(tool_calls_acc):
            tc = tool_calls_acc[idx]
            fn_name = tc["function"]["name"]
            try:
                fn_args = json.loads(tc["function"]["arguments"])
            except json.JSONDecodeError:
                fn_args = {}

            logger.info(f"🔧 Tool: {fn_name}({fn_args})")
            result = execute_tool(fn_name, fn_args, self._hw)

            self._messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(result) if isinstance(result, dict) else str(result),
            })

        # Send tool results back for follow-up response
        await self._stream_completion()


# ═══════════════════════════════════════════════════════════════════
#  Pipeline entry point
# ═══════════════════════════════════════════════════════════════════

async def main():
    """Run the local LLM pipeline."""

    local_ip = os.getenv("LOCAL_LLM_IP", "192.168.1.151")
    local_port = os.getenv("LOCAL_LLM_PORT", "8000")
    local_model = os.getenv("LOCAL_LLM_MODEL", "google/gemma-4-9b-it")
    base_url = f"http://{local_ip}:{local_port}"

    logger.info(f"Local LLM: {base_url}/v1/chat/completions  model={local_model}")

    # --- Pre-flight: check server reachable ---
    try:
        check = httpx.get(f"{base_url}/v1/models", timeout=5)
        if check.status_code == 200:
            models = check.json().get("data", [])
            model_ids = [m.get("id", "?") for m in models]
            logger.info(f"✅ LLM server reachable. Models: {model_ids}")
        else:
            logger.warning(f"⚠️ LLM server returned {check.status_code}: {check.text[:200]}")
    except Exception as e:
        logger.error(f"❌ Cannot reach LLM server at {base_url}: {e}")
        logger.error("   Make sure vLLM/LM Studio is running and firewall allows port access")
        return

    # --- Hardware ---
    face = Face()

    # --- Transport: mic + speaker + camera ---
    # Silero VAD requires 16kHz input, so mic runs at 16kHz
    transport = RobotTransport(
        RobotTransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_in_channels=1,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
            audio_out_channels=1,
            video_in_enabled=True,
            face=face,
        )
    )

    # --- VAD (Silero) — detects speech start / end ---
    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer(sample_rate=16000))

    # --- Custom multimodal LLM processor ---
    hw = RobotHardware(face=face, eyes=transport._eyes)
    llm = LocalMultimodalLLM(
        base_url=base_url,
        model=local_model,
        api_key="sk-not-needed",
        system_instruction=SYSTEM_INSTRUCTION,
        tools=get_openai_tools_schema(),
        hw=hw,
        input_sample_rate=16000,
        output_sample_rate=24000,
    )

    # --- Pipeline ---
    #  mic + camera → VAD → custom LLM (REST + streaming audio) → speaker
    pipeline = Pipeline(
        [
            transport.input(),   # audio + video from hardware
            vad,                 # voice activity detection
            llm,                 # REST API with base64 audio ↔ streaming audio
            transport.output(),  # audio to speaker + face animation
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
        ),
        idle_timeout_secs=0,
    )

    # --- Run ---
    runner = PipelineRunner(handle_sigint=True)
    try:
        await runner.run(task)
    finally:
        await transport.cleanup()
        face.clear()


if __name__ == "__main__":
    asyncio.run(main())
