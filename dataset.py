import os
import librosa
import torch
import pandas as pd
from torch.utils.data import Dataset
import random


class AccentDataset(Dataset):
    def __init__(self, df, audio_dir, sr=16000, n_mfcc=40):
        self.df = df.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.sr = sr
        self.n_mfcc = n_mfcc

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        audio_name = f"{row['filename']}.mp3"
        audio_path = os.path.join(self.audio_dir, audio_name)

        try:
            y, _ = librosa.load(audio_path, sr=self.sr)
            mfcc = librosa.feature.mfcc(
                y=y, sr=self.sr, n_mfcc=self.n_mfcc
            )

            MAX_LEN = 300
            if mfcc.shape[1] < MAX_LEN:
                mfcc = torch.nn.functional.pad(
                    mfcc, (0, MAX_LEN - mfcc.shape[1])
                )
            else:
                mfcc = mfcc[:, :MAX_LEN]

            mfcc = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)
            label = torch.tensor(row["accent_id"], dtype=torch.long)

            return mfcc, label

        except Exception:
            new_idx = random.randint(0, len(self.df) - 1)
            return self.__getitem__(new_idx)
