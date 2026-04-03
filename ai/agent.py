import asyncio
import os
from google import genai
from ai.robot_hardware_tools import RobotHardwareTools
from display.face_oled import FaseOLED
from langchain_core.tools import tool

# 1. Tool Definitions (Hardware access)
@tool
def change_emotion(emotion: str):
    """
    Changes the robot's facial expression on the OLED display.
    Supported emotions: 'idle', 'speaking'.
    """
    return hardware.set_display_state(emotion)

@tool
def get_visual_context():
    """
    Captures a real-time image from the camera to see what is happening.
    Returns base64 encoded image.
    """
    return hardware.get_camera_frame()

# 2. Agent Orchestration using Gemini Multimodal Live API
async def main():
    # Setup hardware
    oled = FaseOLED()
    oled.load_animation("idle", "./display/animation_frames/idle")
    oled.load_animation("speaking", "./display/animation_frames/speaking")
    
    global hardware
    hardware = RobotHardwareTools(oled)
    
    # Initialize Gemini Live Client
    # API key is provided by the environment
    client = genai.Client(api_key="") 
    
    # Configuration for Live API
    config = {
        "tools": [change_emotion, get_visual_context],
        "response_modalities": ["AUDIO"], # Model replies with voice
        "system_instruction": (
            "You are a helpful robot with an OLED face. "
            "IMPORTANT: Always trigger 'change_emotion(emotion=\"speaking\")' at the very beginning of your response "
            "and 'change_emotion(emotion=\"idle\")' at the very end of your response. "
            "Use 'get_visual_context' if the user asks what you see."
        )
    }

    try:
        async with client.aio.live.connect(model="gemini-2.5-flash-preview-09-2025", config=config) as session:
            # Task: Send camera frames periodically (e.g., 1 FPS)
            async def send_video():
                while True:
                    frame_b64 = hardware.get_camera_frame()
                    await session.send(input={"inline_data": {"data": frame_b64, "mime_type": "image/jpeg"}})
                    await asyncio.sleep(1.0)

            # Task: Receive and handle audio/tool calls
            async def receive_loop():
                async for message in session.receive():
                    # Handle turn-based state updates for animations
                    if message.server_content:
                        model_turn = message.server_content.model_turn
                        if model_turn:
                            for part in model_turn.parts:
                                if part.inline_data:
                                    # Output audio from model
                                    hardware.play_audio_chunk(part.inline_data.data)
                    
                    # Handle Tool Calls (including emotion changes)
                    if message.tool_call:
                        for fc in message.tool_call.function_calls:
                            if fc.name == "change_emotion":
                                # Handle emotion tool call
                                result = change_emotion.invoke(fc.args)
                                await session.send(tool_response={
                                    "function_responses": [{
                                        "name": fc.name, 
                                        "id": fc.id, 
                                        "response": {"result": result}
                                    }]
                                })
                            elif fc.name == "get_visual_context":
                                # Handle visual context tool call
                                result = get_visual_context.invoke(fc.args)
                                await session.send(tool_response={
                                    "function_responses": [{
                                        "name": fc.name, 
                                        "id": fc.id, 
                                        "response": {"result": result}
                                    }]
                                })

            await asyncio.gather(send_video(), receive_loop())

    except Exception as e:
        print(f"Error: {e}")
    finally:
        hardware.close()

if __name__ == "__main__":
    asyncio.run(main())