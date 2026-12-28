"""The whole computer vision pipeline: a folder of plate photos in, one CSV row per plant out.

photo -> dish crop (classical CV) -> U-Net masks -> plants, primary roots and root tips -> CSV
No training happens here; the pipeline only loads a trained model.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .dish import crop, find_dish
from .measure import measure_crop
from .model import build_model
from .train import predict_crop


def load_model(path: str | Path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval(), device


def run(images: str | Path, model_path: str | Path, out_csv: str | Path, keep: dict | None = None) -> pd.DataFrame:
    """Measure every *.png in images; write plant_id, length_px, tip_x, tip_y (photo pixels) to out_csv.

    If keep is a dict, it receives the photo, box, probabilities and measurements per photo (for figures).
    """
    model, device = load_model(model_path)
    rows = []
    for p in sorted(Path(images).glob("*.png")):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        box = find_dish(gray)
        probs = predict_crop(model, crop(gray, box), device)
        plants = measure_crop(probs)
        for r in plants:
            tip = (r["tip"][0] + box[0], r["tip"][1] + box[1]) if r["tip"] else (np.nan, np.nan)
            rows.append({"plant_id": f"{p.stem}_plant_{r['slot'] + 1}", "length_px": round(r["length"], 2),
                         "tip_x": round(tip[0], 1), "tip_y": round(tip[1], 1)})
        if keep is not None:
            keep[p.stem] = {"photo": gray, "box": box, "probs": probs, "plants": plants}
    out = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    return out


def smape(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Symmetric absolute percentage error per plant, in %, with 0 for a plant measured 0 that is 0."""
    denom = (np.abs(pred) + np.abs(true)) / 2
    return np.where(denom == 0, 0.0, 100 * np.abs(pred - true) / np.where(denom == 0, 1, denom))


def evaluate(pred_csv: str | Path, truth_csv: str | Path) -> dict:
    pred, true = pd.read_csv(pred_csv), pd.read_csv(truth_csv)
    m = true.merge(pred, on="plant_id", suffixes=("_true", "_pred"))
    err = smape(m["length_px_pred"].to_numpy(), m["length_px_true"].to_numpy())
    both = (m["length_px_true"] > 0) & (m["length_px_pred"] > 0)
    tip_err = np.hypot(m.loc[both, "tip_x_pred"] - m.loc[both, "tip_x_true"], m.loc[both, "tip_y_pred"] - m.loc[both, "tip_y_true"])
    young = m["length_px_true"] < 100
    return {"plants": int(len(m)), "smape_percent": float(err.mean()),
            "smape_under_100px": float(err[young].mean()) if young.any() else float("nan"),
            "smape_100px_and_over": float(err[~young].mean()) if (~young).any() else float("nan"),
            "median_tip_error_px": float(np.median(tip_err)) if len(tip_err) else float("nan")}
