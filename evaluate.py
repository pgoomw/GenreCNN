import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ROOT, JamendoDataset, manifest_hash
from model import GENRES, load_model, track_probabilities

WEIGHTS = ROOT / "best.pt"
RESULTS = ROOT / "results"


def save_table(table, path):
    table.to_csv(path, index=False, sep=";", encoding="utf-8-sig",
                 decimal=",", float_format="%.8f")


@torch.inference_mode()
def test_tracks(weights=WEIGHTS):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    config = state["config"]
    if manifest_hash() != config["manifest_sha256"]:
        raise ValueError("Разбиение данных изменилось после обучения")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(state, device)
    data = JamendoDataset("test")
    loader = DataLoader(data, batch_size=config["batch_size"], shuffle=False)
    print(f"Эпоха {state['epoch']}, {device}, треков {len(data.tracks)}, фрагментов {len(data)}")

    outputs = []
    for x, _ in tqdm(loader, desc="Тестирование", mininterval=5):
        outputs.append(model(x.to(device)).cpu())
    scores = track_probabilities(torch.cat(outputs), data.lengths)
    if not torch.isfinite(scores).all():
        raise ValueError("Некорректные вероятности при тестировании")

    tracks = pd.DataFrame(data.tracks)[["track", "artist", "genre", "clips"]].copy()
    tracks["predicted"] = [GENRES[i] for i in scores.argmax(dim=1).tolist()]
    return tracks, state["epoch"]


def report(tracks, epoch, folder=RESULTS):
    actual, predicted = tracks["genre"], tracks["predicted"]
    matrix = confusion_matrix(actual, predicted, labels=GENRES)
    if matrix.sum() != len(tracks) or not tracks["track"].is_unique:
        raise ValueError("Проверьте жанры и уникальность тестовых треков")
    precision, recall, f1, counts = precision_recall_fscore_support(
        actual, predicted, labels=GENRES, average=None, zero_division=0)
    if (counts == 0).any():
        raise ValueError("В тестовой выборке отсутствует один из жанров")

    correct = int(matrix.trace())
    accuracy = correct / len(tracks)
    summary = dict(epoch=epoch, tracks=len(tracks), correct=correct,
                   accuracy=accuracy, macro_precision=precision.mean(),
                   macro_recall=recall.mean(), macro_f1=f1.mean(),
                   weighted_f1=np.average(f1, weights=counts))
    folder.mkdir(parents=True, exist_ok=True)
    save_table(tracks, folder / "predictions.csv")
    save_table(pd.DataFrame([summary]), folder / "metrics.csv")
    genres = pd.DataFrame(dict(genre=GENRES, tracks=counts, correct=matrix.diagonal(),
                               predicted=matrix.sum(axis=0), precision=precision,
                               recall=recall, F1=f1))
    save_table(genres, folder / "genres.csv")
    print(f"Верно {correct} из {len(tracks)} | Accuracy {accuracy:.2%} | Macro F1 {f1.mean():.4f}")
    print(genres.round(4).to_string(index=False))

    for name, values in [("counts", matrix), ("percent", 100 * matrix / counts[:, None])]:
        table = pd.DataFrame(values, index=GENRES, columns=GENRES)
        save_table(table.rename_axis("actual").reset_index(), folder / f"matrix_{name}.csv")
        plot_matrix(values, counts, name, summary, folder)


def plot_matrix(values, counts, name, summary, folder):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    percent = name == "percent"
    unit = "доля внутри жанра, %" if percent else "число треков"
    labels = [g.capitalize() for g in GENRES]
    labels[GENRES.index("hiphop")] = "Hip-hop"
    labels[GENRES.index("easylistening")] = "Easy listening"
    ink, green, red = "#132e46", "#006856", "#b63c18"
    fig = Figure(figsize=(16, 10), dpi=180, facecolor="white")
    fig.text(.04, .938, f"Матрица ошибок   /   {unit}", fontsize=23, weight="bold", color=ink)
    subtitle = (f"GenreCNN   •   8 свёрточных слоёв   •   Эпоха {summary['epoch']}   •   "
                f"Тест MTG-Jamendo   •   {summary['tracks']} треков")
    fig.text(.04, .893, subtitle, fontsize=14, color=ink)
    fig.text(.72, .942, "■  Верные ответы", color=green, weight="bold", fontsize=13)
    fig.text(.86, .942, "■  Ошибки", color=red, weight="bold", fontsize=13)
    fig.text(.04, .836, "Истинный жанр (треков)", fontsize=12, weight="bold", color=ink)
    ax = fig.add_axes([.19, .187, .79, .638])

    palette = LinearSegmentedColormap.from_list("answers", [red, "#f2f6f9", green], N=257)
    scale = 100 if percent else values.max()
    shades = np.sqrt(values / scale)
    diagonal = np.eye(len(labels), dtype=bool)
    ax.imshow(np.where(diagonal, shades, -shades), cmap=palette, aspect="auto",
              interpolation="nearest", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)), [f"{g}  ({n})" for g, n in zip(labels, counts)])
    ax.tick_params(length=0, pad=8, colors=ink, labelsize=12)
    ax.spines[:].set_visible(False)
    for k in range(len(labels) - 1):
        ax.axhline(k + .5, color="white", lw=1.5)
        ax.axvline(k + .5, color="white", lw=1.5)
    for (i, j), number in np.ndenumerate(values):
        if not number and i != j:
            continue
        text = f"{number:.1f}".replace(".", ",") if percent else str(number)
        ax.text(j, i, text, ha="center", va="center", fontsize=12,
                weight="bold" if i == j else "normal",
                color="white" if shades[i, j] > .58 else ink)
    fig.text(.585, .046, "Предсказанный жанр", ha="center", fontsize=13, weight="bold", color=ink)
    fig.text(.04, .046, "Пустая ячейка означает ноль", fontsize=11, color=ink)
    fig.savefig(folder / f"matrix_{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Итоговая оценка модели GenreCNN по целым трекам.")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="Файл с весами модели")
    args = parser.parse_args()
    tracks, epoch = test_tracks(args.weights)
    report(tracks, epoch)
