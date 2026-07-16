import whisper

model = whisper.load_model("base")
result = model.transcribe("input.wav")

text = result["text"]
print("TRANSCRIPT:", text)

with open("text.txt", "w") as f:
    f.write(text)
