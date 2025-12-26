import whisper

# Load the whisper model
model = whisper.load_model("base")

# Transcribe the audio file
result = model.transcribe("lesson_recording.mp3", fp16 = False)

# Print the transcribe
print("Transcribe:", result["text"])
