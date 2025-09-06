import sounddevice as sd
import soundfile as sf
import numpy as np
import time
import os
import sys
import whisper

#install this conda install -c conda-forge ffmpeg

print(sd.query_devices())  # Debug: see devices

# Recording parameters
samplerate = 10000
channels = 2   # change to 1 if device only supports mono
blocksize = 1024

# Ensure "recordings" folder exists
recordings_dir = os.path.join(os.getcwd(), "recordings")
os.makedirs(recordings_dir, exist_ok=True)

# Placeholder for audio data
recorded_frames = []

print("🎙️ Recording started... Press Ctrl+C to stop.\n")

start_time = time.time()

def callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    recorded_frames.append(indata.copy())

try:
    with sd.InputStream(samplerate=samplerate,
                        channels=channels,
                        blocksize=blocksize,
                        callback=callback):
        while True:
            elapsed = int(time.time() - start_time)
            mins, secs = divmod(elapsed, 60)
            timer = f"\r⏱️ Elapsed: {mins:02}:{secs:02}"
            print(timer, end="", flush=True)
            time.sleep(1)

except KeyboardInterrupt:
    print("\n\n🛑 Recording stopped.")
    title = input("Enter a title for this recording: ").strip()
    if not title:
        title = "untitled"
    filename = os.path.join(recordings_dir, f"{title}.wav")

    # Convert list of chunks into one array
    audio_data = np.concatenate(recorded_frames, axis=0)

    # Save to WAV
    sf.write(filename, audio_data, samplerate)
    print(f"✅ Saved recording as: {filename}")

    # 🔹 Transcription step
    print("🔍 Transcribing with Whisper (this may take a while)...")
    model = whisper.load_model("base")  # you can use "small", "medium", "large"
    result = model.transcribe(filename, fp16=False)


    # Save transcript
    transcript_file = os.path.join(recordings_dir, f"{title}.txt")
    with open(transcript_file, "w", encoding="utf-8") as f:
        f.write(result["text"])

    print(f"✅ Transcription saved as: {transcript_file}")
