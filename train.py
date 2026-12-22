import argparse
import csv
import math
from time import perf_counter

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ROOT, JamendoDataset, manifest_hash
from model import GENRES, GenreCNN, track_probabilities

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 18


def spec_augment(x):
    for axis, limit in [(2, 8), (3, 40)]:
        length = x.size(axis)
        width = torch.randint(0, limit + 1, (len(x), 1), device=x.device)
        start = (torch.rand(len(x), 1, device=x.device) * (length - width + 1)).long()
        positions = torch.arange(length, device=x.device)
        mask = (positions >= start) & (positions < start + width)
        shape = [len(x), 1, 1, 1]
        shape[axis] = length
        x = x.masked_fill(mask.view(shape), 0)
    return x


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = torch.zeros((), device=device)
    weight_sum = torch.zeros((), device=device)
    for x, y in tqdm(loader, desc="Обучение", mininterval=10, leave=False, disable=None):
        x, y = x.to(device), y.to(device)
        x = spec_augment(x)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

        weight = criterion.weight[y].sum()
        loss_sum += loss.detach() * weight
        weight_sum += weight
    return (loss_sum / weight_sum).item()


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    outputs = []
    for x, _ in tqdm(loader, desc="Валидация", mininterval=10, leave=False, disable=None):
        outputs.append(model(x.to(device)).cpu())
    data = loader.dataset
    scores = track_probabilities(torch.cat(outputs), data.lengths)
    if not torch.isfinite(scores).all():
        raise ValueError("Некорректные вероятности при валидации")
    predicted = scores.argmax(dim=1).tolist()
    accuracy = accuracy_score(data.labels, predicted)
    macro_f1 = f1_score(data.labels, predicted, labels=range(len(GENRES)),
                        average="macro", zero_division=0)
    return float(accuracy), float(macro_f1)


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def train(epochs=100, resume=False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = JamendoDataset("train")
    valid_data = JamendoDataset("valid")
    validation = DataLoader(valid_data, batch_size=BATCH_SIZE, shuffle=False)
    model = GenreCNN().to(device)
    criterion = nn.CrossEntropyLoss(weight=train_data.class_weights()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, threshold=0, min_lr=0.00001)

    folder = ROOT / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / "last.pt"
    best = folder / "best.pt"
    history = []
    best_f1, best_epoch = -1.0, 0
    config = dict(genres=GENRES, seed=SEED, batch_size=BATCH_SIZE, patience=PATIENCE,
                  lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, frequency_mask=8, time_mask=40,
                  manifest_sha256=manifest_hash())

    if resume:
        if not last.exists() or not best.exists():
            raise SystemExit(f"Нет сохранённого запуска в {folder}")
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise SystemExit("Параметры запуска или выборка изменились")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best_f1, best_epoch = state["best_f1"], state["best_epoch"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    elif last.exists() or best.exists():
        raise SystemExit(f"В {folder} уже есть веса. Для продолжения добавьте --resume.")

    print(f"GenreCNN: {sum(p.numel() for p in model.parameters())} параметров, {device}")
    print(f"Обучение: {len(train_data)} треков. Валидация: {len(valid_data.tracks)} трека.")
    for epoch in range(len(history) + 1, epochs + 1):
        if len(history) - best_epoch >= PATIENCE:
            print(f"Ранняя остановка после {PATIENCE} эпох без улучшения Macro F1.")
            break
        start = perf_counter()
        train_data.select_epoch(epoch, SEED)
        training = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
        lr = optimizer.param_groups[0]["lr"]
        loss = train_epoch(model, training, criterion, optimizer, device)
        if not math.isfinite(loss):
            raise ValueError("Ошибка обучения не является конечным числом")
        accuracy, macro_f1 = validate(model, validation, device)
        scheduler.step(macro_f1)
        elapsed = round(perf_counter() - start, 1)
        history.append(dict(epoch=epoch, train_loss=loss, valid_accuracy=accuracy,
                            valid_macro_f1=macro_f1, lr=lr,
                            seconds=elapsed))
        print(f"Эпоха {epoch}/{epochs} | loss {loss:.4f} | accuracy {accuracy:.2%} | "
              f"macro F1 {macro_f1:.4f} | lr {lr:g} | {elapsed} с", flush=True)

        checkpoint = dict(model=model.state_dict(), config=config, epoch=epoch, macro_f1=macro_f1)
        if macro_f1 > best_f1:
            best_f1, best_epoch = macro_f1, epoch
            save_checkpoint(best, checkpoint)
        save_checkpoint(last, dict(**checkpoint, optimizer=optimizer.state_dict(),
                                   scheduler=scheduler.state_dict(),
                                   history=history, best_f1=best_f1, best_epoch=best_epoch,
                                   rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None))
        write_table(folder / "history.csv", history)
    print(f"Лучшая эпоха: {best_epoch}, Macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение GenreCNN. Критерий выбора модели — Macro F1 на валидационных треках.")
    parser.add_argument("--epochs", type=int, default=100, help="Общее число эпох с учётом уже завершённых")
    parser.add_argument("--resume", action="store_true", help="Продолжить с последней завершённой эпохи")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100:
        parser.error("Укажите число эпох от 1 до 100")
    train(args.epochs, args.resume)
