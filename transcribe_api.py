from openai import OpenAI

# Initialize the OpenAI client (reads API key from environment)
client = OpenAI()

# Open the audio file and create a transcription
with open("lesson_recording.mp3", "rb") as f:
    trascript = client.audio.transcriptions.create(
            model = "whisper-1",
            file = f
            )

# Print the transcript
print("Transcript:", transcript.text)
