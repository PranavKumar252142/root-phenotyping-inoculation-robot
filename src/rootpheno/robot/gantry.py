"""A small simulated 3-axis pipette gantry, written for this demo (it is not the course's digital twin).

Each axis has a DC motor driven by a voltage between -24 V and 24 V. A motor's speed follows its voltage with
a short lag, and does not move below a breakaway voltage (static friction). The z axis sinks under gravity
unless a holding voltage is applied. The numbers below are of the same order as the ones I measured on the
OT-2 digital twin in the course (top speed about 0.5 m/s, breakaway about 0.6 V, z holding voltage about 1.5 V),
so a controller tuned for one behaves similarly on the other. The interface mirrors the twin's: step()
returns a state with axis_position and axis_velocity arrays of shape (1, 3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DT = 0.01  # [s] one control step
V_SUPPLY = 24.0  # [V]
TOP_SPEED = np.array([0.5, 0.5, 0.5])  # [m/s] at 24 V
BREAKAWAY = np.array([0.68, 0.56, 1.2])  # [V] no motion below this (after gravity on z)
HOLD = np.array([0.0, 0.0, 1.53])  # [V] z needs this to stay up
LAG = 0.04  # [s] time constant of the motors' speed
ENVELOPE = np.array([[-0.187, -0.170, 0.139], [0.260, 0.219, 0.260]])  # [m] min and max corner


@dataclass
class State:
    axis_position: np.ndarray  # (1, 3) [m]
    axis_velocity: np.ndarray  # (1, 3) [m/s]


class GantrySim:
    def __init__(self, start=(0.0, 0.0, 0.2)):
        self.start = np.array(start, float)
        self.reset()

    def reset(self) -> State:
        self.position, self.velocity = self.start.copy(), np.zeros(3)
        return self.state()

    def state(self) -> State:
        return State(self.position[None].copy(), self.velocity[None].copy())

    def step(self, voltage) -> State:
        v = np.clip(np.asarray(voltage, float), -V_SUPPLY, V_SUPPLY) - HOLD
        drive = np.sign(v) * np.maximum(np.abs(v) - BREAKAWAY, 0.0)
        target = TOP_SPEED * drive / (V_SUPPLY - BREAKAWAY)
        self.velocity += (target - self.velocity) * DT / LAG
        self.position += self.velocity * DT
        low, high = self.position < ENVELOPE[0], self.position > ENVELOPE[1]
        self.position = np.clip(self.position, ENVELOPE[0], ENVELOPE[1])
        self.velocity[low | high] = 0.0
        return self.state()
