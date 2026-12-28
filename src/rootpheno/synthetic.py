"""Synthetic Petri dish photos of seedlings, with masks and the true primary root lengths.

The original project used real plate photos from a client, which may not be published. This module draws
plates that look like them in the ways that matter for the pipeline: a square dish on a dark background, five
seedlings sown in a row near the top, a seed, a shoot and a primary root per seedling that grows down with
gravity, lateral roots on older plants, condensation drops and sensor noise. Every plate comes with three
masks (root, shoot, seed, 0/255) and a table with each plant's primary root length and root tip in pixels.

Everything here is generated from a random seed, so the data set is reproducible and free to share.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

HEIGHT, WIDTH = 1152, 1600  # photo size in pixels (rows, columns)
SLOTS = (0.2, 0.35, 0.5, 0.65, 0.8)  # sowing positions, as a fraction of the dish width
SOWING_ROW = 0.17  # sowing row, as a fraction of the dish height below its top edge


@dataclass
class Plant:
    slot: int
    length: float  # true primary root length in pixels (0: the seed did not germinate)
    tip: tuple[float, float]  # (x, y) of the primary root tip in the photo, in pixels


def _polyline_length(points: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))) if len(points) > 1 else 0.0


def _grow(rng, start, angle, length, step=3.0, wander=0.12, pull=0.06, down=math.pi / 2):
    """A root as a polyline: it wanders a little and bends back towards 'down' (gravitropism)."""
    pts, a = [np.array(start, float)], angle
    for _ in range(max(1, int(length / step))):
        a += rng.normal(0, wander) + pull * math.sin(down - a)
        pts.append(pts[-1] + step * np.array([math.cos(a), math.sin(a)]))
    return np.array(pts)


def _draw_root(img, mask, pts, width, shade):
    p = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [p], False, int(shade), int(width), lineType=cv2.LINE_AA)
    cv2.polylines(mask, [p], False, 255, int(width), lineType=cv2.LINE_8)


def make_plate(seed: int):
    """One synthetic plate: (photo uint8 HxW, {'root','shoot','seed'} masks uint8 0/255, list of Plant)."""
    rng = np.random.default_rng(seed)
    img = np.full((HEIGHT, WIDTH), rng.uniform(15, 35), np.float32)
    masks = {k: np.zeros((HEIGHT, WIDTH), np.uint8) for k in ("root", "shoot", "seed")}

    # the dish: a bright square with a rim, somewhere near the middle; some photos have a grey bar on the right
    side = int(rng.uniform(0.86, 0.92) * HEIGHT)
    x0 = int(WIDTH / 2 - side / 2 + rng.uniform(-60, 60))
    y0 = int(HEIGHT / 2 - side / 2 + rng.uniform(-20, 20))
    agar = rng.uniform(150, 180)
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
    vignette = 1 - 0.12 * (((xx - side / 2) ** 2 + (yy - side / 2) ** 2) / (side / 2) ** 2)
    img[y0:y0 + side, x0:x0 + side] = agar * vignette
    cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), float(agar + 45), int(rng.integers(6, 12)))
    if rng.random() < 0.5:
        bar = np.linspace(40, 240, HEIGHT, dtype=np.float32)[:, None]
        img[:, WIDTH - 40:WIDTH - 10] = bar

    canvas = img.copy()
    plants = []
    root_shade = agar - rng.uniform(55, 85)
    for k, fx in enumerate(SLOTS):
        sx = x0 + fx * side + rng.uniform(-18, 18)
        sy = y0 + SOWING_ROW * side + rng.uniform(-12, 12)
        cv2.ellipse(canvas, (int(sx), int(sy)), (5, 4), 0, 0, 360, float(root_shade - 10), -1, cv2.LINE_AA)
        cv2.ellipse(masks["seed"], (int(sx), int(sy)), (5, 4), 0, 0, 360, 255, -1)
        if rng.random() < 0.06:  # this seed did not germinate
            plants.append(Plant(k, 0.0, (sx, sy)))
            continue
        length = float(np.exp(rng.uniform(np.log(25), np.log(720))))  # young and old plants
        # shoot: leaves above the seed, larger on older plants
        n_leaves, leaf = int(rng.integers(2, 5)), 6 + 14 * min(1.0, length / 500)
        for j in range(n_leaves):
            a = math.pi + j * math.pi / max(1, n_leaves - 1) + rng.normal(0, 0.2)
            cx, cy = sx + 0.9 * leaf * math.cos(a), sy - 6 + 0.6 * leaf * math.sin(a)
            axes = (int(leaf), int(leaf * rng.uniform(0.45, 0.65)))
            cv2.ellipse(canvas, (int(cx), int(cy)), axes, math.degrees(a), 0, 360, float(root_shade - 15), -1, cv2.LINE_AA)
            cv2.ellipse(masks["shoot"], (int(cx), int(cy)), axes, math.degrees(a), 0, 360, 255, -1)
        # primary root from just below the seed, then lateral roots on older plants
        primary = _grow(rng, (sx, sy + 5), math.pi / 2 + rng.normal(0, 0.25), length)
        width = 3 if length > 120 else 2
        _draw_root(canvas, masks["root"], primary, width, root_shade)
        if length > 220:
            for _ in range(int(rng.integers(1, 7))):
                i = int(rng.uniform(0.2, 0.8) * (len(primary) - 1))
                rest = _polyline_length(primary[i:])  # laterals stay shorter than the primary below them
                side_a = math.pi / 2 + rng.choice([-1, 1]) * rng.uniform(0.7, 1.2)
                lateral = _grow(rng, primary[i], side_a, rng.uniform(0.15, 0.7) * rest, pull=0.03)
                _draw_root(canvas, masks["root"], lateral, 2, root_shade + 15)
        plants.append(Plant(k, _polyline_length(primary), (float(primary[-1, 0]), float(primary[-1, 1]))))

    # condensation drops in the top part of the dish, then blur and sensor noise
    for _ in range(int(rng.integers(0, 25))):
        c = (int(x0 + rng.uniform(0.05, 0.95) * side), int(y0 + rng.uniform(0.02, 0.35) * side))
        cv2.circle(canvas, c, int(rng.integers(3, 14)), float(agar + rng.uniform(10, 40)), -1, cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.8) + rng.normal(0, rng.uniform(2, 6), canvas.shape)
    for k in ("shoot", "seed"):  # roots are what the root mask shows; shoot and seed pixels win where they overlap
        masks["root"][masks[k] > 0] = 0
    return np.clip(canvas, 0, 255).astype(np.uint8), masks, plants


def write_split(out: Path, n: int, first_seed: int) -> None:
    """Write n plates to out/images, out/masks and the true lengths to out/truth.csv."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    with open(out / "truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plant_id", "length_px", "tip_x", "tip_y"])
        for i in range(n):
            name = f"plate_{first_seed + i:05d}"
            img, masks, plants = make_plate(first_seed + i)
            cv2.imwrite(str(out / "images" / f"{name}.png"), img)
            for k, m in masks.items():
                cv2.imwrite(str(out / "masks" / f"{name}_{k}_mask.png"), m)
            for p in plants:
                w.writerow([f"{name}_plant_{p.slot + 1}", f"{p.length:.2f}", f"{p.tip[0]:.1f}", f"{p.tip[1]:.1f}"])


def make_dataset(out: str | Path, n_train=160, n_val=24, n_test=12) -> None:
    out = Path(out)
    write_split(out / "train", n_train, 0)
    write_split(out / "val", n_val, 100_000)
    write_split(out / "test", n_test, 200_000)
