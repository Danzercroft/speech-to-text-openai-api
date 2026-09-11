import os
import sys
from openai import OpenAI
from dotenv import load_dotenv
from pydub import AudioSegment

# Загружаем переменные окружения
load_dotenv()

# Инициализация клиента OpenAI
# Убедитесь, что OPENAI_API_KEY установлен в .env файле или в переменных среды
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

def format_time(seconds):
    """Преобразует секунды в формат MM:SS"""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02}:{secs:02}"

def transcribe_large_file(file_path):
    """
    Разбивает большой файл на части и транскрибирует их последовательно.
    """
    try:
        audio = AudioSegment.from_file(file_path)
    except Exception as e:
        print(f"Ошибка при загрузке аудио для разбиения: {e}")
        return None

    # Разбиваем на чанки по 10 минут (600,000 мс)
    # Whisper API лимит 25MB. 10 минут mp3 обычно занимают около 10-15MB.
    chunk_length_ms = 10 * 60 * 1000 
    chunks = [audio[i:i + chunk_length_ms] for i in range(0, len(audio), chunk_length_ms)]
    
    full_transcript = []
    
    print(f"Аудио разбито на {len(chunks)} частей. Начинаем транскрибацию...")
    
    for i, chunk in enumerate(chunks):
        chunk_name = f"temp_chunk_{i}.mp3"
        print(f"Обработка части {i+1} из {len(chunks)}...")
        max_retries = 5
        
        # Смещение времени для текущего чанка в секундах
        time_offset = (i * chunk_length_ms) / 1000.0
        
        try:
            chunk.export(chunk_name, format="mp3")

            for attempt in range(max_retries + 1):
                try:
                    with open(chunk_name, "rb") as audio_file:
                        transcript = client.audio.transcriptions.create(
                            model="whisper-1",
                            file=audio_file,
                            language="ru",
                            response_format="verbose_json",
                            timestamp_granularities=["segment"]
                        )
                    break
                except Exception as e:
                    if getattr(e, "status_code", None) != 500 or attempt == max_retries:
                        raise
                    print(
                        f"Ошибка 500 для части {i+1}. "
                        f"Повторная попытка {attempt + 1} из {max_retries}..."
                    )
            
            # Обработка сегментов с учетом смещения времени
            if hasattr(transcript, 'segments'):
                for segment in transcript.segments:
                    start_time = (segment.get('start') if isinstance(segment, dict) else segment.start) + time_offset
                    end_time = (segment.get('end') if isinstance(segment, dict) else segment.end) + time_offset
                    text = (segment.get('text') if isinstance(segment, dict) else segment.text).strip()
                    full_transcript.append(f"[{format_time(start_time)} - {format_time(end_time)}] {text}")
            else:
                # Fallback если сегментов нет
                full_transcript.append(transcript.text)
            
        except Exception as e:
            print(f"Ошибка при обработке части {i+1}: {e}")
        finally:
            if os.path.exists(chunk_name):
                os.remove(chunk_name)
    
    return "\n".join(full_transcript)

def transcribe_audio(audio_file_path):
    """
    Транскрибирует аудиофайл с помощью OpenAI Whisper API.
    """
    if not os.path.exists(audio_file_path):
        print(f"Ошибка: Файл '{audio_file_path}' не найден.")
        return None

    # Ограничение OpenAI API - 25 MB (оставляем небольшой запас - 24 MB)
    MAX_SIZE_BYTES = 24 * 1024 * 1024
    file_size = os.path.getsize(audio_file_path)

    if file_size > MAX_SIZE_BYTES:
        print(f"Файл слишком большой ({file_size / (1024*1024):.2f} MB). Используем поблочную транскрибацию.")
        return transcribe_large_file(audio_file_path)

    try:
        print(f"Транскрибация файла: {audio_file_path}...")
        with open(audio_file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1", 
                file=audio_file,
                language="ru",
                response_format="verbose_json",
                timestamp_granularities=["segment"]
            )
        
        formatted_result = []
        if hasattr(transcript, 'segments'):
            for segment in transcript.segments:
                start_time = segment.get('start') if isinstance(segment, dict) else segment.start
                end_time = segment.get('end') if isinstance(segment, dict) else segment.end
                text = (segment.get('text') if isinstance(segment, dict) else segment.text).strip()
                formatted_result.append(f"[{format_time(start_time)} - {format_time(end_time)}] {text}")
            return "\n".join(formatted_result)
        else:
            return transcript.text

    except Exception as e:
        print(f"Произошла ошибка при транскрибации: {e}")
        return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python transcribe.py <путь_к_аудиофайлу>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    result = transcribe_audio(file_path)
    
    if result:
        print("\n--- Результат транскрибации ---\n")
        print(result)
        
        # Опционально: сохранение в файл
        output_file = file_path + ".txt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"\nРезультат также сохранен в: {output_file}")
