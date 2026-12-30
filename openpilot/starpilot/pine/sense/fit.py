"""Where a vehicle stands, from the box around it in the picture.

A box alone does not say how far away something is, how large it is or which way it faces. But a vehicle
stands on the road, has a usual size, and mostly points along the road or across it. So for each of
those cases, and halfway between them when it looks that way, a box of that size is moved over the road
until its outline in the picture matches, and the case that matches best wins. What is drawn is then
what the camera saw, by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

# Usual length, width and height in meters.
SIZES = {"car": (4.7, 1.85, 1.53), "pickup": (5.7, 2.0, 1.88), "van": (5.7, 2.05, 2.45), "truck": (8.5, 2.5, 3.4), "bus": (11.5, 2.55, 3.1),
         "motorcycle": (2.2, 0.8, 1.6), "bicycle": (1.8, 0.6, 1.7), "person": (0.5, 0.6, 1.7)}
# What a detector's word can stand for, and how much worse than the others it must fit to be ruled out by habit.
MEANINGS = {"car": (("car", 0.0), ("van", 14.0), ("pickup", 14.0)),
            "truck": (("pickup", 0.0), ("truck", 0.0), ("van", 1.0)), "bus": (("bus", 0.0), ("van", 1.0))}
VARIES = {"car": 0.08, "pickup": 0.06, "van": 0.10, "truck": 0.18, "bus": 0.10}  # how much sizes differ
SAID = 3.0  # how much the word of the network that looks at one vehicle alone counts
EIGHTH = math.pi / 4  # directions are counted in eighths of a full turn, to the left from the road's own
STRAIGHT = (0, 2)  # along and across; 1 and 3 are the diagonals
NOD = 0.0035  # radians the camera nods over bumps
STEPS = 6
IN_LANE = 0.45  # m that a vehicle in a lane is usually off its middle
SETTLED = 0.01  # m, a step this small is the last


def _shape(foot: tuple[float, float], belt: tuple[float, float], roof: tuple[float, float], height: float) -> np.ndarray:
  """The outermost points of a body, in parts of its length, width and height: a car is no brick, and its wheels stand inside its bumpers."""
  return np.array([(a * long, b * wide, up) for (long, wide), up in ((foot, 0.0), (belt, height), (roof, 1.0)) for a in (-0.5, 0.5) for b in (-0.5, 0.5)])


SEDAN, BRICK = _shape((0.80, 0.94), (0.97, 0.94), (0.42, 0.74), 0.42), _shape((0.90, 0.96), (1.0, 1.0), (0.97, 0.96), 0.4)
BODIES = {"car": SEDAN, "pickup": SEDAN}


@dataclass
class Fit:
  kind: str
  turn: int  # eighths it is turned to the left from the road's direction; its front and back look alike here, so 0 to 3
  x: float  # its middle
  y: float
  cover: np.ndarray  # how unsure x and y are
  scale: float  # its size against the usual one
  misfit: float


def outlines(camera, x, y, scale, yaw, size, body, shift):
  """Left, top, right and bottom (n, 4) of boxes in the picture."""
  return Outlines(camera, yaw, size, body, shift)(x, y, scale)


class Outlines:
  """The outlines of vehicles that are turned and shaped alike all along, wherever they are moved."""

  def __init__(self, camera, yaw, size, body, shift):
    """``shift`` is how many picture points lower than on the flat road the calibration knows the ground is, for all or for each."""
    part = body * size[:, None, :]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    # Each point from the middle on the road, along the picture's axes (right, down, forward), at the usual size.
    self._points = np.stack((part[..., 0] * c - part[..., 1] * s, part[..., 0] * s + part[..., 1] * c, part[..., 2]), axis=-1) @ camera.rotation.T
    self._axes = camera.rotation.T  # what a meter forward, left and up is in the picture's axes
    self._raised = camera.rotation[:, 2] * camera.up
    self._camera = camera
    self._middle = np.empty((len(yaw), 4))
    self._middle[:, ::2], self._middle[:, 1::2] = camera.width / 2, camera.height / 2 + np.broadcast_to(shift, len(yaw))[:, None]

  def _points_at(self, x, y, scale):
    at = x[:, None] * self._axes[0] + y[:, None] * self._axes[1] - self._raised
    return at[:, None, :] + self._points * scale[:, None, None]

  def __call__(self, x, y, scale) -> np.ndarray:
    flat = self._camera.flatten(self._points_at(x, y, scale))
    return np.concatenate((flat.min(axis=1), flat.max(axis=1)), axis=1) + self._middle

  def slopes(self, x, y, scale) -> tuple[np.ndarray, np.ndarray]:
    """The outlines, and how each side moves with x, y and the scale (n, 4, 3): the way the one point does that it goes through."""
    points = self._points_at(x, y, scale)
    flat, moves = self._camera.flatten(points, slopes=True)
    rows, point = np.arange(len(x))[:, None], np.concatenate((flat.argmin(axis=1), flat.argmax(axis=1)), axis=1)
    side = np.array((0, 1, 0, 1))
    move, grows = moves[rows, point, side], self._points[rows, point]  # (n, 4, 3) both
    steps = np.stack((move @ self._axes[0], move @ self._axes[1], (move * grows).sum(axis=-1)), axis=-1)
    return flat[rows, point, side] + self._middle, steps


def fit(boxes: np.ndarray, seen: np.ndarray, kinds: list[str], guess: np.ndarray, camera, way, shift, leads,
        turns: list[tuple[int, ...]] | None = None, said: list[dict[str, float] | None] | None = None,
        lanes: list[float | None] | None = None) -> list[list[Fit]]:
  """``boxes`` (n, 4) with ``seen`` telling which sides are not cut off, by the picture's edge or something in front; the vehicle
  reaches at least that far there. ``guess`` is a first distance along the ray.

  ``way(x, y)`` is the road's direction there, and ``turns`` which ways of standing to try for each box. ``shift`` is
  how many picture points lower the ground is than the calibration says, for each box or all. ``leads`` holds a surer distance of the
  middle for some of them, or None, ``said`` how likely each kind is by its looks, and ``lanes`` the middle of the lane
  that some are most likely in, m to the left, for those along the road. Returns one ``Fit`` for each way of standing, the best first."""
  rows, names, turn, habit = [], [], [], []
  for number, kind in enumerate(kinds):
    looks = said[number] if said is not None else None
    for name, cost in MEANINGS[kind]:
      if looks is not None:
        cost = 0.5 * cost - SAID * max(looks[name], -4.0)
      elif name == "pickup" and kind == "car":
        continue  # too alike in outline to be told apart by that alone
      for side in STRAIGHT if turns is None else turns[number]:
        rows.append(number)
        names.append(name)
        turn.append(side)
        habit.append(cost)
  rows, turn, habit = np.array(rows), np.array(turn), np.array(habit)
  if not len(rows):
    return []
  target, use = boxes[rows], seen[rows]
  size = np.array([SIZES[name] for name in names])
  body = np.stack([BODIES.get(name, BRICK) for name in names])
  varies = np.array([VARIES[name] for name in names])
  middle = (boxes[:, 0] + boxes[:, 2]) / 2
  bearing = np.array([math.atan2(*camera.direction(u, camera.height / 2)[1::-1]) for u in middle])[rows]
  x, y, scale = guess[rows] * np.cos(bearing), guess[rows] * np.sin(bearing), np.ones(len(rows))
  yaw = np.array([way(*place)[0] for place in zip(x.tolist(), y.tolist(), strict=True)]) + turn * EIGHTH
  wide, tall = target[:, 2] - target[:, 0], target[:, 3] - target[:, 1]
  # How exactly each side can be compared: the detector's own error, and for the bottom the camera's nodding.
  loose = np.stack((0.035 * wide + 1.5, 0.05 * tall + 1.5, 0.035 * wide + 1.5, np.hypot(0.035 * tall + 1.5, camera.focal * NOD)), axis=1)
  weight = 1 / loose
  outward = np.array((1.0, 1.0, -1.0, -1.0))

  def off(here: np.ndarray) -> np.ndarray:
    """How far each side is off; one that is cut off may be anywhere farther out."""
    error = (target - here) * weight
    return np.where(use | (error * outward < 0), error, 0.0)
  sure_x = np.array([np.nan if leads[number] is None else leads[number] for number in rows], float)
  known = np.isfinite(sure_x)
  pull = np.where(known, 1 / (0.4 + 0.02 * np.nan_to_num(sure_x)), 0.0)
  normal = None
  outline, small = Outlines(camera, yaw, size, body, np.broadcast_to(shift, len(boxes))[rows]), np.eye(3) * 1e-6
  lane = np.array([np.nan if lanes is None or lanes[number] is None or side != 0 else lanes[number] for number, side in zip(rows, turn, strict=True)], float)
  laned = np.isfinite(lane)
  steer, lane = np.where(laned, 1 / IN_LANE, 0.0), np.nan_to_num(lane)
  usual = np.where(known, np.nan_to_num(sure_x) + (size[:, 0] - SIZES["car"][0]) / 2, 0.0)
  for _ in range(STEPS):
    here, slopes = outline.slopes(x, y, scale)
    error = off(here)
    slopes *= np.where(use | (error != 0), weight, 0.0)[..., None]
    normal = slopes.transpose(0, 2, 1) @ slopes + small
    toward = (error[:, None, :] @ slopes)[:, 0]
    normal[:, 2, 2] += 1 / varies ** 2
    toward[:, 2] += (1 - scale) / varies ** 2
    normal[:, 0, 0] += pull ** 2
    toward[:, 0] += pull ** 2 * np.where(known, usual - x, 0.0)
    normal[:, 1, 1] += steer ** 2
    toward[:, 1] += steer ** 2 * (lane - y)
    change = np.linalg.solve(normal, toward[..., None])[..., 0]
    most = 0.35 * np.maximum(np.hypot(x, y), 4.0)
    x, y = x + np.clip(change[:, 0], -most, most), y + np.clip(change[:, 1], -most, most)
    scale = np.clip(scale + change[:, 2], 0.7, 1.4)
    far = np.hypot(x, y)
    limit = np.clip(far, 2.0, 130.0) / np.maximum(far, 1e-3)
    x, y = x * limit, y * limit
    if abs(change[:, :2]).max() < SETTLED:
      break
  error = off(outline(x, y, scale))
  misfit = (error ** 2).sum(axis=1) + ((scale - 1) / varies) ** 2 + habit
  cover = np.linalg.inv(normal)[:, :2, :2]
  result: list[list[Fit]] = []
  for number in range(len(kinds)):
    mine = np.flatnonzero(rows == number)
    options = []
    for side in np.unique(turn[mine]):
      best = min(mine[turn[mine] == side], key=lambda m: misfit[m])
      options.append(Fit(names[best], int(side), float(x[best]), float(y[best]), cover[best], float(scale[best]), float(misfit[best])))
    result.append(sorted(options, key=lambda option: option.misfit))
  return result
