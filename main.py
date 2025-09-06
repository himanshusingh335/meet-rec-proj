import sounddevice as sd
import soundfile as sf
import numpy as np
import time
import os
import sys
import whisper

print(sd.query_devices())  # Debug: see devices

# Recording parameters
samplerate = 16000
channels = 1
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

    # Create a subfolder for this recording
    rec_dir = os.path.join(recordings_dir, title)
    os.makedirs(rec_dir, exist_ok=True)

    filename = os.path.join(rec_dir, f"{title}.wav")

    # Convert list of chunks into one array
    audio_data = np.concatenate(recorded_frames, axis=0)

    # Save to WAV
    sf.write(filename, audio_data, samplerate)
    print(f"✅ Saved recording as: {filename}")

    # 🔹 Transcription step (with 1-minute timestamps)
    print("🔍 Transcribing with Whisper (this may take a while)...")
    model = whisper.load_model("base")
    result = model.transcribe(filename, fp16=False, verbose=False)

    segments = result.get("segments", [])
    full_text = result.get("text", "").strip()

    minute_buckets = {}
    max_minute = 0

    for seg in segments:
        start = float(seg.get("start", 0.0))
        text = seg.get("text", "").strip()
        minute = int(start // 60)
        if text:
            minute_buckets.setdefault(minute, []).append(text)
            if minute > max_minute:
                max_minute = minute

    if segments:
        lines = []
        for m in range(0, max_minute + 1):
            chunk_text = " ".join(minute_buckets.get(m, [])).strip()
            if not chunk_text:
                continue
            # new paragraph for each timestamp
            lines.append(f"[{m:02d}:00] {chunk_text}")
        transcript_text = "\n\n".join(lines)
    else:
        transcript_text = f"[00:00] {full_text}"

    # Save TXT inside the same folder
    transcript_file = os.path.join(rec_dir, f"{title}.txt")
    with open(transcript_file, "w", encoding="utf-8") as f:
        f.write(transcript_text)
    print(f"✅ Transcription saved as: {transcript_file}")
