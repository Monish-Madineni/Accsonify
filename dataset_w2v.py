import os
import torch
import librosa
from torch.utils.data import Dataset


class AccentWav2VecDataset(Dataset):
    def __init__(self, df, audio_dir, sr=16000, max_len=16000*5):
        self.df = df.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.sr = sr
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_name = f"{row['filename']}.mp3"
        audio_path = os.path.join(self.audio_dir, audio_name)

        y, _ = librosa.load(audio_path, sr=self.sr)

        # Pad / truncate raw waveform
        if len(y) < self.max_len:
            y = torch.nn.functional.pad(
                torch.tensor(y),
                (0, self.max_len - len(y))
            )
        else:
            y = torch.tensor(y[:self.max_len])

        label = torch.tensor(row["accent_id"], dtype=torch.long)
        return y, label
