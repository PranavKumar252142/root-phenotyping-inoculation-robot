"""Train the U-Net on dish crops of the synthetic plates: random 256 px patches, BCE + Dice loss.

The best epoch (highest root F1 on the full-size validation crops) is saved as a state dict. A CSV with the
loss and F1 per epoch is written next to it.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .dish import crop, find_dish
from .model import CLASSES, build_model


def load_split(folder: Path):
    """Dish crops of every photo in folder/images with their masks stacked as (3, side, side) 0/1."""
    items = []
    for p in sorted((folder / "images").glob("*.png")):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        box = find_dish(gray)
        masks = [crop(cv2.imread(str(folder / "masks" / f"{p.stem}_{c}_mask.png"), cv2.IMREAD_GRAYSCALE), box) > 127
                 for c in CLASSES]
        items.append((crop(gray, box), np.stack(masks).astype(np.float32)))
    return items


def sample_patches(items, n, size, rng):
    """n random patches; three in four are centred on a plant pixel, so the thin roots are not drowned out."""
    xs, ys = [], []
    for _ in range(n):
        img, m = items[rng.integers(len(items))]
        side = img.shape[0]
        fg = np.argwhere(m.any(0))
        if len(fg) and rng.random() < 0.75:
            cy, cx = fg[rng.integers(len(fg))]
        else:
            cy, cx = rng.integers(0, side, 2)
        y = int(np.clip(cy - size // 2, 0, side - size))
        x = int(np.clip(cx - size // 2, 0, side - size))
        pi, pm = img[y:y + size, x:x + size], m[:, y:y + size, x:x + size]
        if rng.random() < 0.5:  # mirror left-right: roots look the same either way
            pi, pm = pi[:, ::-1], pm[:, :, ::-1]
        xs.append(pi[None].astype(np.float32) / 255.0)
        ys.append(pm.copy())
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def loss_fn(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (prob.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict_crop(model, img: np.ndarray, device) -> np.ndarray:
    """Probabilities (3, side, side) for one dish crop, padded to a multiple of 16."""
    side = img.shape[0]
    pad = (-side) % 16
    x = np.pad(img, ((0, pad), (0, pad)), mode="edge").astype(np.float32) / 255.0
    logits = model(torch.from_numpy(x)[None, None].to(device))
    return torch.sigmoid(logits)[0, :, :side, :side].float().cpu().numpy()


def f1(pred: np.ndarray, true: np.ndarray) -> float:
    tp = np.logical_and(pred, true).sum()
    return float(2 * tp / max(1, pred.sum() + true.sum()))


def train(data: str | Path, out: str | Path, epochs: int = 30, steps: int = 60, batch: int = 12, size: int = 256,
          lr: float = 1e-3, seed: int = 0) -> float:
    data, out = Path(data), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_items, val_items = load_split(data / "train"), load_split(data / "val")
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    best, log = -1.0, []
    print(f"training on {device}: {len(train_items)} train and {len(val_items)} validation plates")
    for epoch in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for _ in range(steps):
            x, y = sample_patches(train_items, batch, size, rng)
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        model.eval()
        scores = [f1(predict_crop(model, img, device)[0] > 0.5, m[0] > 0.5) for img, m in val_items]
        val_f1 = float(np.mean(scores))
        log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_root_f1": val_f1, "seconds": time.time() - t0})
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val root F1 {val_f1:.4f}  ({time.time() - t0:.0f} s)")
        if val_f1 > best:
            best = val_f1
            torch.save(model.state_dict(), out)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    print(f"best validation root F1 {best:.4f} -> {out}")
    return best
