import whisper
import torch
import joblib
import librosa
import numpy as np
import edge_tts
import asyncio
import os

# LOAD CLASSIFIER

clf = joblib.load("svm_model.pkl")
le = joblib.load("label_encoder.pkl")

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

whisper_model = whisper.load_model("base").to(device)
whisper_model.eval()

# ACCENT MAP

region_to_accent = {
    "South_Asia": "indian",
    "Middle_East": "british",
    "Africa": "australian",
    "East_Asia": "american"
}

accent_voice_map = {
    "indian": {
        "male": "en-IN-PrabhatNeural",
        "female": "en-IN-NeerjaNeural"
    },
    "british": {
        "male": "en-GB-RyanNeural",
        "female": "en-GB-SoniaNeural"
    },
    "american": {
        "male": "en-US-GuyNeural",
        "female": "en-US-JennyNeural"
    },
    "australian": {
        "male": "en-AU-WilliamNeural",
        "female": "en-AU-NatashaNeural"
    }
}

# EMBEDDING EXTRACTION

def extract_embedding(audio_path):
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(device)

    with torch.no_grad():
        enc = whisper_model.encoder(mel.unsqueeze(0))

    return enc.mean(dim=1).cpu().numpy().squeeze()

# ACCENT PREDICTION

def predict_accent(audio_path):
    emb = extract_embedding(audio_path)
    pred = clf.predict([emb])
    label = le.inverse_transform(pred)[0]
    print("Detected Region:", label)
    return label

# STYLE EXTRACTION

def extract_speaker_style(audio_path):
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    pitch_values = librosa.yin(y, fmin=50, fmax=300)
    avg_pitch = np.nanmean(pitch_values)

    frame_energy = librosa.feature.rms(y=y)[0]
    speaking_rate = np.mean(frame_energy) * 1000

    return avg_pitch, speaking_rate

def detect_gender_from_audio(audio_path):
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    pitch = np.nanmean(librosa.yin(y, fmin=50, fmax=300))
    return "female" if pitch > 165 else "male"

# CONVERSION FUNCTION

async def convert_accent(
    text,
    sample_audio,
    target_accent,
    output_file="converted_output.mp3"
):
    pitch, speaking_rate = extract_speaker_style(sample_audio)
    gender = detect_gender_from_audio(sample_audio)

    voice = accent_voice_map[target_accent][gender]

    rate_value = int((speaking_rate - 1.5) * 5)
    rate_value = max(min(rate_value, 10), -10)
    rate = f"{rate_value:+d}%"

    pitch_value = int((pitch - 150) / 150 * 5)
    pitch_value = max(min(pitch_value, 5), -5)
    pitch_shift = f"{pitch_value:+d}Hz"

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch_shift
    )

    await communicate.save(output_file)

    print("\nConversion Complete")
    print("Target Accent :", target_accent)
    print("Detected Gender :", gender)
    print("Voice Used :", voice)
    print("Output File :", output_file)

# MAIN PIPELINE

if __name__ == "__main__":

    sample_audio_file = "afrikaans1.mp3"

    if not os.path.exists(sample_audio_file):
        print("Audio file not found.")
        exit()

    # Step 1: Detect Accent
    detected_region = predict_accent(sample_audio_file)

    # Step 2: Map region to accent name
    sample_accent = region_to_accent.get(detected_region, "american")

    # Step 3: Choose target accent
    target_accent = input("Enter target accent (indian/british/american/australian): ")

    # Step 4: Text to speak

    model = whisper.load_model("base")
    result = whisper_model.transcribe(sample_audio_file)

    text = result["text"]
    print("TRANSCRIPT:", text)

    text_of_audio = text

    # Step 5: Convert
    asyncio.run(
        convert_accent(
            text=text_of_audio,
            sample_audio=sample_audio_file,
            target_accent=target_accent,
            output_file="final_output.mp3"
        )
    )