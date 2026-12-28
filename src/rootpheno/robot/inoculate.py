"""Drive the pipette from root tip to root tip and record where the droplet would land.

Root tips come from the CV pipeline in photo pixels. A fixed calibration turns them into robot coordinates:
the dish crop is a square of PLATE_SIDE metres whose top-left corner sits at PLATE_ORIGIN on the deck (in a
real set-up, measure this by driving the pipette to the plate's corners). For each tip the controller drives
the pipette to the tip at drop height and drops when it is within 0.3 mm and slower than 1 mm/s, as in my
course system; after 10 s it drops wherever it is.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .gantry import DT, GantrySim
from .pid import PIDController

PLATE_ORIGIN = np.array([-0.05, 0.15])  # [m] robot (x, y) of the dish crop's top-left corner
PLATE_SIDE = 0.15  # [m] the dish crop's side on the deck
DROP_Z = 0.17  # [m]
POSITION_TOL, SPEED_TOL, TIMEOUT = 0.0003, 0.001, 10.0  # [m], [m/s], [s]


def pixel_to_robot(u: float, v: float, box: tuple[int, int, int]) -> np.ndarray:
    """Photo pixel (u right, v down) -> robot (x, y, z) at drop height. box = (x, y, side) of the dish crop."""
    x0, y0, side = box
    fx, fy = (u - x0) / side, (v - y0) / side
    return np.array([PLATE_ORIGIN[0] + fx * PLATE_SIDE, PLATE_ORIGIN[1] - fy * PLATE_SIDE, DROP_Z])


def inoculate(tips: pd.DataFrame, boxes: dict, controller=None):
    """tips: plant_id, tip_x, tip_y (photo px). boxes: photo name -> dish box. Returns (results, trajectory)."""
    sim, controller = GantrySim(), controller or PIDController()
    state, rows, path = sim.reset(), [], []
    for r in tips.dropna(subset=["tip_x"]).itertuples():
        goal = pixel_to_robot(r.tip_x, r.tip_y, boxes[r.plant_id.rsplit("_plant_", 1)[0]])
        controller.reset()
        t = 0.0
        while t < TIMEOUT:
            state = sim.step(controller.act(state, goal))
            t += DT
            path.append(state.axis_position[0].copy())
            err = np.linalg.norm(state.axis_position[0] - goal)
            if err < POSITION_TOL and np.linalg.norm(state.axis_velocity[0]) < SPEED_TOL:
                break
        rows.append({"plant_id": r.plant_id, "goal_x_m": goal[0], "goal_y_m": goal[1],
                     "drop_error_mm": 1000 * float(np.linalg.norm(state.axis_position[0] - goal)),
                     "time_s": round(t, 2), "settled": bool(t < TIMEOUT)})
    return pd.DataFrame(rows), np.array(path)
