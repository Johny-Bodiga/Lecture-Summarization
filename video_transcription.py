import whisper
import subprocess
import os

model = whisper.load_model("tiny", device="cuda")

def transcribe_video(video_path):

    audio_path = "audio.wav"

    # extract audio
    command = f'ffmpeg -y -i "{video_path}" -vn -acodec pcm_s16le -ar 16000 -ac 1 "{audio_path}"'
    subprocess.run(command, shell=True)

    # check if audio exists
    if not os.path.exists(audio_path):
        return "Audio extraction failed."

    if os.path.getsize(audio_path) == 0:
        return "Video has no readable audio."

    result = model.transcribe(audio_path)

    if result["text"].strip() == "":
        return "No speech detected in the video."

    return result["text"]