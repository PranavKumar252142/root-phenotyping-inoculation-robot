"""My PID controller for the pipette, one PID per axis (from my course work, unchanged apart from comments).

voltage = Kp * error + Ki * integral(error) - Kd * velocity + feed-forward

- The D term acts on the measured velocity, so a new goal gives no kick.
- The integral only builds up within 5 mm of the goal and never adds more than 3 V (anti-windup), and not
  while the output is saturated in the direction of the error.
- The z axis gets a constant feed-forward that holds it up against gravity.
- The output is clamped to the motors' supply, -24 V to 24 V.

The gains were tuned on the course's digital twin: a Kp-Kd grid per axis, then a Ki sweep.
"""
from __future__ import annotations

import numpy as np

DT = 0.01
V_MAX = 24.0
KP = np.array([3000.0, 2000.0, 8000.0])  # [V/m]
KI = np.array([1000.0, 500.0, 500.0])  # [V/(m s)]
KD = np.array([100.0, 50.0, 25.0])  # [V s/m]
FEED_FORWARD = np.array([0.0, 0.0, 1.53])  # [V]
I_ZONE = 0.005  # [m]
I_LIMIT = 3.0  # [V]


class PIDController:
    def __init__(self, kp=KP, ki=KI, kd=KD, feed_forward=FEED_FORWARD, i_zone=I_ZONE, i_limit=I_LIMIT):
        self.kp, self.ki, self.kd = (np.asarray(g, float) for g in (kp, ki, kd))
        self.feed_forward = np.asarray(feed_forward, float)
        self.i_zone = i_zone
        self.integral_limit = np.divide(i_limit, self.ki, out=np.zeros(3), where=self.ki > 0)
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)

    def act(self, state, goal):
        position, velocity = state.axis_position[0], state.axis_velocity[0]
        error = np.asarray(goal, float) - position
        p_term, d_term = self.kp * error, -self.kd * velocity
        output = p_term + self.ki * self.integral + d_term + self.feed_forward
        saturated = (np.abs(output) >= V_MAX) & (np.sign(output) == np.sign(error))
        integrate = (np.abs(error) < self.i_zone) & ~saturated
        self.integral = np.where(integrate, self.integral + error * DT, self.integral)
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        output = p_term + self.ki * self.integral + d_term + self.feed_forward
        return np.clip(output, -V_MAX, V_MAX)
