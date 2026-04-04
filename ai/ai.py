import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv

# Pipecat core
from pipecat.frames.frames import Frame, AudioRawFrame, ImageRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
# from pipecat.processors.aggregators.llm_response import LLMContext

# Pipecat Google Service
from pipecat.services.google.gemini_live import GeminiLiveLLMService

# Твои кастомные модули
from ai.tools import RobotHardwareTools
from face.face import Face

load_dotenv()

# --- Инициализация железа (как было) ---
oled = Face()
BASE_DIR = Path(__file__).resolve().parent.parent
oled.load_animation("idle", str(BASE_DIR / "face" / "animation_frames" / "idle"))
oled.load_animation("speaking", str(BASE_DIR / "face" / "animation_frames" / "speaking"))
oled.set_animation("idle")

hardware = RobotHardwareTools(oled)

# --- Настройка инструментов для Pipecat ---
# Pipecat автоматически регистрирует функции, если передать их в сервис
async def change_emotion_tool(llm, emotion: str):
    hardware.set_display_state(emotion)
    return {"status": "success"}

async def move_neck_tool(llm, direction: str):
    hardware.move_neck(direction)
    return {"status": "success"}

async def get_visual_context_tool(llm):
    # В Pipecat видео обычно идет отдельным потоком, 
    # но можно оставить и как инструмент для "внимательного" взгляда
    frame = hardware.get_camera_frame()
    return {"image_data": frame}

async def main():
    # 1. Настройка контекста и системной инструкции
    # context = LLMContext(messages=[
    #     {
    #         "role": "system",
    #         "content": (
    #             "You are a helpful robot with an OLED face and camera eyes. "
    #             "Change face to 'speaking' when talking and 'idle' when not. "
    #             "Use tools to move and see."
    #         )
    #     }
    # ])

    # 2. Инициализация сервиса Gemini Live
    # Используем модель из твоего документа
    llm = GeminiLiveLLMService(
        api_key=os.getenv("GOOGLE_API_KEY"),
        settings=GeminiLiveLLMService.Settings(
            model="gemini-3.1-flash-live-preview", # или 2.5 если доступна
            voice="Puck",
            temperature=0.7,
        )
    )

    # Регистрируем инструменты
    llm.register_function("change_emotion", change_emotion_tool)
    llm.register_function("move_neck", move_neck_tool)
    llm.register_function("get_visual_context", get_visual_context_tool)

    # 3. Настройка вывода аудио
    # Т.к. у тебя кастомный hardware.play_audio_chunk, 
    # мы создадим простой процессор для этого
    from pipecat.processors.frame_processor import FrameProcessor

    class RobotAudioOutput(FrameProcessor):
        async def process_frame(self, frame: Frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, AudioRawFrame):
                hardware.play_audio_chunk(frame.audio)
            elif isinstance(frame, ImageRawFrame):
                # Если модель что-то рисует или шлет (редко для Bidi)
                pass

    audio_output = RobotAudioOutput()

    # 4. Сборка пайплайна
    # В Pipecat данные текут: LLM -> AudioOutput
    pipeline = Pipeline([
        llm,
        audio_output
    ])

    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

    # 5. Цикл отправки видео (Input)
    async def video_push_loop():
        while True:
            frame_b64 = hardware.get_camera_frame()
            if frame_b64:
                # В Pipecat мы пушим кадры в задачу
                await task.queue_frame(ImageRawFrame(image=frame_b64, format="jpeg"))
            await asyncio.sleep(0.5) # 2 FPS

    # 6. Обработка анимаций лица через события пайплайна
    @llm.event_handler("on_start_talking")
    async def start_talking(llm):
        hardware.set_display_state("speaking")

    @llm.event_handler("on_stop_talking")
    async def stop_talking(llm):
        hardware.set_display_state("idle")

    # Запуск
    runner = PipelineRunner()

    try:
        # Запускаем всё вместе
        await asyncio.gather(
            runner.run(task),
            video_push_loop()
        )
    except asyncio.CancelledError:
        print("[INFO] Задача отменена.")
    except KeyboardInterrupt:
        print("[INFO] Получен сигнал остановки (Ctrl+C).")
    finally:
        # ПОРЯДОК ОТКЛЮЧЕНИЯ:
        
        print("[CLEANUP] Выключаю системы...")
        
        hardware.close() 

        print("[SUCCESS] Робот полностью обесточен.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        hardware.close()