import csv
import hashlib
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from audio import BANDS, FRAMES
from model import GENRES

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "tracks.csv"
DATA = ROOT / "data" / "jamendo"
FEATURES = DATA / "mel_10s_128"


def manifest_hash():
    text = MANIFEST.read_text(encoding="utf-8").replace("\n", "\r\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class JamendoDataset(Dataset):

    def __init__(self, split):
        if split not in ("train", "valid", "test"):
            raise ValueError(f"Неизвестная выборка {split}")
        with MANIFEST.open(encoding="utf-8", newline="") as file:
            self.tracks = [row for row in csv.DictReader(file) if row["split"] == split]
        if not FEATURES.is_dir():
            raise FileNotFoundError("Подготовьте спектрограммы с помощью prepare.py")
        self.random_clip = split == "train"
        self.lengths = [int(row["clips"]) for row in self.tracks]
        self.ends = list(accumulate(self.lengths))
        self.labels = [GENRES.index(row["genre"]) for row in self.tracks]
        self._last_track = None
        self._array = None
        self.clip_indices = [0] * len(self.tracks)

    def select_epoch(self, epoch, seed):
        for track, length in enumerate(self.lengths):
            cycle, position = divmod(epoch - 1, length)
            rng = np.random.default_rng([seed, track, cycle])
            self.clip_indices[track] = int(rng.permutation(length)[position])

    def __len__(self):
        return len(self.tracks) if self.random_clip else self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.random_clip:
            track = index
            clip = self.clip_indices[track]
        else:
            track = bisect_right(self.ends, index)
            clip = index - (self.ends[track - 1] if track else 0)
        name = self.tracks[track]["track"]
        if self._last_track != track:
            array = np.load(FEATURES / f"{name}.npy", mmap_mode="r")
            if array.shape != (self.lengths[track], BANDS, FRAMES):
                raise ValueError(f"Неправильный размер признаков {name}")
            self._array = array
            self._last_track = track
        x = torch.from_numpy(self._array[clip].astype(np.float32)).unsqueeze(0)
        return x, self.labels[track]

    def class_weights(self):
        counts = Counter(self.labels)
        weights = [len(self) / (len(GENRES) * counts[i]) for i in range(len(GENRES))]
        return torch.tensor(weights).sqrt()
