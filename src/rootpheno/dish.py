"""Find the Petri dish in a photo and crop it to a square, with classical computer vision (no model).

The dish is the largest bright region: threshold with Otsu on a 4x downscaled copy, open away thin bright
things (a grey bar at the edge, dust), keep the largest connected component and square its bounding box.
"""
from __future__ import annotations

import cv2
import numpy as np


def find_dish(gray: np.ndarray, scale: int = 4) -> tuple[int, int, int]:
    """Return (x, y, side) of the square dish crop in the photo's pixels."""
    small = cv2.resize(gray, (gray.shape[1] // scale, gray.shape[0] // scale), interpolation=cv2.INTER_AREA)
    _, bright = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n < 2:  # nothing bright: use the largest centred square
        side = min(gray.shape)
        return (gray.shape[1] - side) // 2, (gray.shape[0] - side) // 2, side
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(v) * scale for v in stats[k, :4])
    side = min(max(w, h), *gray.shape)
    cx, cy = x + w // 2, y + h // 2
    x = int(np.clip(cx - side // 2, 0, gray.shape[1] - side))
    y = int(np.clip(cy - side // 2, 0, gray.shape[0] - side))
    return x, y, side


def crop(gray: np.ndarray, box: tuple[int, int, int]) -> np.ndarray:
    x, y, side = box
    return gray[y:y + side, x:x + side]
