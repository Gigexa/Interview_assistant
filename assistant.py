import sounddevice as sd
import numpy as np
import queue
import time
import io
from scipy.io.wavfile import write
from openai import OpenAI
import threading
import traceback

# ================= CONFIG =================
DEVICE_ID = 14
SAMPLE_RATE = 48000

SILENCE_THRESHOLD = 0.0015
SILENCE_SECONDS = 1.0
CHANNELS = 1
try:
    with open('config.txt') as f:

        data = f.readlines()
        API_KEY = data[0].rstrip('\n').lstrip('apiKey-')
        POSITION = data[1].rstrip('\n').lstrip("Position-")
except FileNotFoundError:
    print("Config file is not there. please create one.")

# =========================================
try:
    client = OpenAI(api_key=API_KEY)
except NameError:
    print("API KEY MISSING please edit config file")
audio_queue = queue.Queue()

# ================= STATE CONTROL =================
processing = False  # 🔒 locks input while AI is responding

SYSTEM_PROMPT = SYSTEM_PROMPT = f"""
You are a {POSITION}.
You are being interviewed. The user is the interviewer and will ask technical questions.

Answer concisely, slightly lazy in tone (like you don't want to overexplain), but still correct and meaningful.

Do not be overly formal. Keep answers short, practical, and slightly casual. 
example: 

📝 Question: Tell us more about your last experience, what you have built, what tools you used, etc.

🤖 AI: So, in my last role, I worked on a media analytics platform. We built an ETL pipeline to pull data from Google Ads and Meta APIs. I used Python and SQL to clean and transform the data, then loaded it into a data warehouse. We set up Airflow for workflow orchestration, keeping everything on schedule.

I also integrated an LLM for analyzing ad copy performance, which involved some webhooks for automating Slack notifications. The whole thing was hosted on AWS, using Docker for containerization, and we made sure to have proper schema management and freshness monitoring in place. Pretty solid setup.
 
"""

# ================= AUDIO CALLBACK =================
def callback(indata, frames, time_info, status):
    audio_queue.put(indata.copy())

# ================= AI CALL =================
def ask_ai(question: str):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ]
    )
    return response.choices[0].message.content

# ================= AUDIO → WAV BYTES =================
def audio_to_bytes(audio):
    buffer = io.BytesIO()
    write(buffer, SAMPLE_RATE, (audio * 32767).astype(np.int16))
    buffer.seek(0)
    buffer.name = "audio.wav"
    return buffer

# ================= WORKER (BLOCKING PIPELINE) =================
def process_pipeline(audio):
    global processing

    processing = True  # 🔒 lock system

    # 1. TRANSCRIBE
    transcript = client.audio.transcriptions.create(
        model="gpt-4o-mini-transcribe",
        file=audio
    )

    text = transcript.text
    print("\n📝 Question:", text)

    # 2. ASK AI
    answer = ask_ai(text)
    print("\n🤖 AI:", answer, "\n")

    processing = False  # 🔓 unlock system

# ================= MAIN =================
with sd.InputStream(
    device=DEVICE_ID,
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    callback=callback
):
    print("🎧 Listening...")

    buffer = []
    silence_start = None
    speaking = False

    while True:
        data = audio_queue.get()
        mono = data[:, 0]

        # 🚨 ignore audio while AI is answering
        if processing:
            continue

        level = np.sqrt(np.mean(mono ** 2))

        # ================= START =================
        if level > SILENCE_THRESHOLD:
            if not speaking:
                speaking = True
                buffer = []
                print("🟢 START RECORDING")

            buffer.append(mono)
            silence_start = None

        # ================= SILENCE =================
        else:
            if speaking:
                buffer.append(mono)

                if silence_start is None:
                    silence_start = time.time()

                elif time.time() - silence_start > SILENCE_SECONDS:
                    if len(buffer) > 5:
                        audio = np.concatenate(buffer)
                        audio_buffer = audio_to_bytes(audio)

                        process_pipeline(audio_buffer)  # 🔥 BLOCK until done

                    print("🔴 END RECORDING")

                    buffer = []
                    silence_start = None
                    speaking = False
