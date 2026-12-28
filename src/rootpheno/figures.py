"""Figures for the README: one plate through the pipeline, predicted vs true lengths, the robot's path."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .dish import crop  # noqa: E402
from .robot.inoculate import PLATE_ORIGIN, PLATE_SIDE  # noqa: E402

ORANGE, BLUE, GREEN, RED = "#EE7622", "#00406B", "#76BC20", "#D7263D"


def pipeline_example(item: dict, out: Path) -> None:
    photo, box, probs, plants = item["photo"], item["box"], item["probs"], item["plants"]
    dish = crop(photo, box)
    overlay = np.dstack([dish] * 3).astype(float) / 255 * 0.55
    for k, colour in enumerate((BLUE, GREEN, ORANGE)):
        rgb = np.array(matplotlib.colors.to_rgb(colour))
        overlay[probs[k] > 0.5] = 0.15 + 0.85 * rgb
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    ax[0].imshow(photo, cmap="gray")
    x, y, s = box
    ax[0].add_patch(plt.Rectangle((x, y), s, s, fill=False, ec=ORANGE, lw=2))
    ax[0].set_title("1. Synthetic photo and the dish found")
    ax[1].imshow(overlay)
    ax[1].set_title("2. U-Net: root (blue), shoot (green), seed (orange)")
    ax[2].imshow(dish, cmap="gray")
    for p in plants:
        if len(p["path"]):
            ax[2].plot(p["path"][:, 1], p["path"][:, 0], color=RED, lw=1.6)
            ax[2].plot(*p["tip"], "o", ms=6, mfc="none", mec=ORANGE, mew=2)
            ax[2].text(p["tip"][0], p["tip"][1] + 40, f"{p['length']:.0f} px", color=RED, ha="center", fontsize=9)
    ax[2].set_title("3. Primary roots (red) and root tips (circles)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def length_scatter(pred_csv: Path, truth_csv: Path, out: Path) -> None:
    m = pd.read_csv(truth_csv).merge(pd.read_csv(pred_csv), on="plant_id", suffixes=("_true", "_pred"))
    fig, ax = plt.subplots(figsize=(5, 5))
    lim = max(m["length_px_true"].max(), m["length_px_pred"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#9DA3A9", lw=1)
    ax.scatter(m["length_px_true"], m["length_px_pred"], s=18, color=BLUE)
    ax.set(xlabel="true primary root length [px]", ylabel="measured [px]", xlim=(0, lim), ylim=(0, lim),
           title="Measured vs true length (synthetic test plates)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def training_curve(log_csv: Path, out: Path) -> None:
    log = pd.read_csv(log_csv)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(log["epoch"], log["train_loss"], color=BLUE, label="training loss (BCE + Dice)")
    ax2 = ax.twinx()
    ax2.plot(log["epoch"], log["val_root_f1"], color=ORANGE, label="validation root F1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax2.set_ylabel("F1")
    fig.legend(loc="center right", bbox_to_anchor=(0.86, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def robot_path(results: pd.DataFrame, path: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.add_patch(plt.Rectangle((PLATE_ORIGIN[0], PLATE_ORIGIN[1] - PLATE_SIDE), PLATE_SIDE, PLATE_SIDE,
                               fill=False, ec="#9DA3A9", lw=1.5))
    if len(path):
        ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=0.8, label="pipette path")
    ax.scatter(results["goal_x_m"], results["goal_y_m"], s=22, color=ORANGE, zorder=3, label="root tips")
    ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal",
           title=f"PID: {len(results)} tips, mean drop error {results['drop_error_mm'].mean():.2f} mm")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
