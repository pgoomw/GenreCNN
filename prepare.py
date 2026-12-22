import argparse
import csv
import hashlib
import time

import numpy as np
import requests
import torch
from tqdm import tqdm

from audio import BANDS, FRAMES, audio_features, mel_settings
from dataset import DATA, FEATURES, MANIFEST, manifest_hash

REVISION = "259bf7803a3abc66473811d103d8e916940f1042"
URL = f"https://huggingface.co/datasets/m-a-p/MTG/resolve/{REVISION}/audio"
EXPECTED_HASH = "9449d02daab88f4e031d59e9ee205e0e44c27d2410e0499a309efef2ec3247ce"


def check_audio(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Контрольная сумма не совпадает для {path}")


def download(row, path, session):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    for attempt in range(5):
        try:
            with session.get(f"{URL}/{row['path']}", stream=True, timeout=(15, 75)) as response:
                response.raise_for_status()
                with temp.open("wb") as file:
                    for chunk in response.iter_content(256 * 1024):
                        file.write(chunk)
            check_audio(temp, row["sha256"])
            temp.replace(path)
            return
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** (attempt + 1))


def prepare(test_only=False, allow_download=False):
    if manifest_hash() != EXPECTED_HASH:
        raise ValueError("Список треков изменился. Восстановите исходный tracks.csv.")
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if not test_only or r["split"] == "test"]

    FEATURES.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    filters, window = mel_settings(device)
    with requests.Session() as session:
        for row in tqdm(rows, desc="Спектрограммы"):
            dest = FEATURES / (row["track"] + ".npy")
            shape = (int(row["clips"]), BANDS, FRAMES)
            if dest.exists():
                cached = np.load(dest, mmap_mode="r")
                if cached.shape != shape or cached.dtype != np.float16:
                    raise ValueError(f"Проверьте сохранённую спектрограмму {dest}")
                continue

            path = DATA / "audio" / row["path"]
            if path.exists():
                check_audio(path, row["sha256"])
            elif allow_download:
                download(row, path, session)
            else:
                raise SystemExit(f"Нет файла {path}. Для загрузки добавьте --download.")

            features = audio_features(path, filters, window, float(row["seconds"]))
            if features.shape != shape:
                raise ValueError(f"Число фрагментов не совпадает для {path}")
            temp = dest.with_suffix(".tmp")
            with temp.open("wb") as file:
                np.save(file, features, allow_pickle=False)
            temp.replace(dest)
    print(f"Готово треков — {len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Подготовка спектрограмм по фиксированному разбиению MTG-Jamendo.")
    parser.add_argument("--test-only", action="store_true", help="Подготовить только 837 тестовых треков")
    parser.add_argument("--download", action="store_true", help="Скачать недостающие записи MTG-Jamendo")
    args = parser.parse_args()
    prepare(args.test_only, args.download)
