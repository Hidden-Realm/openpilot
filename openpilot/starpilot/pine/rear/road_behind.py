"""The lane lines behind the car, which the driving model saw when they were ahead of it.

The comma tells a few times a second how far to each side of it the lines and edges are, just ahead of the car. Fixed to the road and carried
backward as the car drives, they are what the rear camera looks at a moment later: the same four lines and two edges that the
front cameras' programs expect, seen from a camera that looks the other way. Only numpy.
"""

from __future__ import annotations

import math

import numpy as np

AHEAD = 6.75  # m ahead of the comma, where the driving model's lines are taken (receiver.NEAR)
MODEL_X = 192.0 * (np.arange(33) / 32.0) ** 2
STEP = 1.0  # m between two places that are kept
PLACES = 160
JUMPS = 0.9  # m from one place to the next at which a line is another one
SLACK = 1.0  # m before our own place from which a line behind us is looked up


class RoadBehind:
  def __init__(self):
    self.place, self.heading = np.zeros(2), 0.0
    self.travel, self._last = 0.0, -1e9
    self._at = np.zeros((0, 2))  # where the car was, the newest first
    self._way = np.zeros(0)  # which way it went there
    self._lines = np.zeros((0, 6))  # four lines and two edges, m to the left of there
    self._sure = np.zeros((0, 6))  # how sure the model was of the lines, and how unsure of the edges
    self.width = 3.6

  def move(self, speed: float, turn: float, dt: float) -> None:
    middle = self.heading + turn * dt / 2
    self.place = self.place + np.array((math.cos(middle), math.sin(middle))) * speed * dt
    self.heading += turn * dt
    self.travel += speed * dt

  def add(self, lanes, edges) -> None:
    """What the model sees now. Each is how far to the left, and for a line how sure, for an edge how unsure."""
    now = np.array([value for value, _ in (*lanes, *edges)], np.float64)
    sure = np.array([value for _, value in (*lanes, *edges)], np.float64)
    if now.shape != (6,) or not np.isfinite(now).all() or not np.isfinite(sure).all():
      return
    if min(sure[1], sure[2]) > 0.5 and 2.4 < now[1] - now[2] < 4.8:
      self.width += (now[1] - now[2] - self.width) * 0.1
    if len(self._at):
      if self.travel < self._last:  # backing up: what lies there is in front of us again
        keep = self._along(self._at) < 0.5
        self._at, self._way, self._lines, self._sure = self._at[keep], self._way[keep], self._lines[keep], self._sure[keep]
        self._last = self.travel
        return
      if self.travel - self._last < STEP:
        return
      self._renumber(now)
    self._last = self.travel
    forward = np.array((math.cos(self.heading), math.sin(self.heading)))
    self._at = np.concatenate(((self.place + forward * AHEAD)[None], self._at))[:PLACES]
    self._way = np.concatenate(((self.heading,), self._way))[:PLACES]
    self._lines = np.concatenate((now[None], self._lines))[:PLACES]
    self._sure = np.concatenate((sure[None], self._sure))[:PLACES]

  def _renumber(self, now: np.ndarray) -> None:
    """In a lane change the model begins to count from another line: the ones behind us are counted the same way."""
    held = self._lines[0]
    for shift, new, old in ((1, 2, 1), (-1, 1, 2)):
      if abs(now[new] - held[old]) < 0.7 and abs(now[1] - held[1]) > 1.6:
        lines, sure = self._lines.copy(), self._sure.copy()
        gone = 0 if shift > 0 else 3  # the line that was not known before
        for number in range(4):
          before = number - shift
          if 0 <= before < 4:
            lines[:, number], sure[:, number] = self._lines[:, before], self._sure[:, before]
        beside = gone + shift
        lines[:, gone], sure[:, gone] = lines[:, beside] + shift * self.width, 0.0
        self._lines, self._sure = lines, sure
        return

  def _along(self, points: np.ndarray) -> np.ndarray:
    """How far ahead of the comma places are."""
    return (points - self.place) @ (math.cos(self.heading), math.sin(self.heading))

  def seen_backward(self, camera: tuple[float, float]):
    """Lines (4, 33), how sure, edges (2, 33), how unsure, and our own way as x (33) and y (33), at MODEL_X behind a camera that looks back.
    Its left is the car's right, so the first line there is the car's last. ``camera`` is where it is, in meters ahead and to the left of
    the comma. None when nothing is known."""
    if len(self._at) < 4:
      return None
    c, s = math.cos(self.heading), math.sin(self.heading)
    normal = np.stack((-np.sin(self._way), np.cos(self._way)), axis=1)
    # Each line's own points, as the camera has them: x away from it and y to its left
    points = self._at[:, None] + normal[:, None] * self._lines[..., None] - self.place
    x = camera[0] - (points @ (c, s))
    y = camera[1] - (points @ (-s, c))
    own = self._at - self.place
    own_x, own_y = camera[0] - own @ (c, s), camera[1] - own @ (-s, c)
    lines, sure = np.empty((6, len(MODEL_X))), np.empty((6, len(MODEL_X)))
    for number in range(6):
      ahead = np.maximum.accumulate(x[:, number]) + np.arange(len(x)) * 1e-6
      # A step to the side is another line that took over this number: what lies beyond it is not this one.
      jumped = np.flatnonzero(abs(np.diff(y[:, number]) - np.diff(own_y)) > JUMPS)
      known = ahead[jumped[0]] if len(jumped) else ahead[-1]
      lines[number] = np.interp(MODEL_X, ahead, y[:, number])
      beyond = MODEL_X > ahead[-1]
      if beyond.any():
        slope = (y[-1, number] - y[-4, number]) / max(ahead[-1] - ahead[-4], 0.5)
        lines[number, beyond] = y[-1, number] + slope * (MODEL_X[beyond] - ahead[-1])
      sure[number] = np.interp(MODEL_X, ahead, self._sure[:, number])
      if number < 4:
        sure[number, MODEL_X > max(known, 0.0) + 1.0] = 0.0
    near = (MODEL_X > 1.0) & (MODEL_X < 30.0)
    # From the camera's left to its right
    order = [3, 2, 1, 0]
    trust = sure[order][:, near].mean(axis=1)
    path_x = np.maximum.accumulate(np.concatenate(((0.0,), np.interp(np.linspace(1, len(own_x) - 1, 32), np.arange(len(own_x)), np.maximum(own_x, 0.0)))))
    path_y = np.interp(path_x, np.maximum.accumulate(own_x) + np.arange(len(own_x)) * 1e-6, own_y)
    return lines[order], trust, lines[[5, 4]], sure[[5, 4]][:, near].mean(axis=1), path_x, path_y
