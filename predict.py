import argparse
from pathlib import Path

import soundfile as sf
import torch

from audio import audio_features, mel_settings
from model import GENRES, load_model, track_probabilities

BEST = Path(__file__).resolve().parent / "best.pt"


@torch.inference_mode()
def predict(path, weights=BEST):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = load_model(state, device)

    features = audio_features(path, *mel_settings(device))
    clips = torch.from_numpy(features).unsqueeze(1)
    logits = torch.cat([model(x.to(device, dtype=torch.float32)) for x in clips.split(32)])
    scores = track_probabilities(logits, [len(clips)])[0]
    return sorted(zip(GENRES, scores.tolist()), key=lambda pair: pair[1], reverse=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Определение жанра по записи длиной от 10 секунд.")
    parser.add_argument("file", nargs="?", help="Путь к WAV, MP3, FLAC или M4A")
    parser.add_argument("--weights", type=Path, default=BEST, help="Файл best.pt")
    args = parser.parse_args()
    path = args.file if args.file is not None else input("Путь к песне (MP3, WAV, FLAC, M4A): ")
    song = Path(path.strip().strip('"'))
    if not song.is_file():
        parser.error(f"Запись не найдена: {song}")
    if not args.weights.is_file():
        parser.error(f"Веса не найдены: {args.weights}")
    print("Файл:", song.name)
    print("Модель:", args.weights)
    try:
        ranking = predict(song, args.weights)
    except (sf.LibsndfileError, OSError, ValueError) as error:
        parser.exit(1, f"Ошибка чтения: {error}\n")
    print("Жанр:", ranking[0][0])
    for name, score in ranking[:3]:
        print(f"{name:15} {score:.1%}")
