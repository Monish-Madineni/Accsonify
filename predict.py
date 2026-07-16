import whisper
import torch
import joblib
import numpy as np

# Load saved components
clf = joblib.load("svm_model.pkl")
le = joblib.load("label_encoder.pkl")

device = "cuda" if torch.cuda.is_available() else "cpu"

whisper_model = whisper.load_model("base").to(device)
whisper_model.eval()

def extract_embedding(audio_path):
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(device)

    with torch.no_grad():
        enc = whisper_model.encoder(mel.unsqueeze(0))

    return enc.mean(dim=1).cpu().numpy().squeeze()

def predict(audio_path):
    emb = extract_embedding(audio_path)
    pred = clf.predict([emb])
    label = le.inverse_transform(pred)
    return label[0]

print(predict("hindi9.mp3"))
print(predict("afrikaans1.mp3"))