"""Where a vehicle stands, from the box around it in the picture.

A box alone does not say how far away something is, how large it is or which way it faces. But a vehicle
stands on the road, has a usual size, and nearly always points along the road or across it. So for each
of those cases a box of that size is moved over the road until its outline in the picture matches, and
the case that matches best wins. What is drawn is then what the camera saw, by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

# Usual length, width and height in meters.
SIZES = {"car": (4.7, 1.85, 1.53), "pickup": (5.7, 2.0, 1.88), "van": (5.7, 2.05, 2.45), "truck": (8.5, 2.5, 3.4), "bus": (11.5, 2.55, 3.1),
         "motorcycle": (2.2, 0.8, 1.6), "bicycle": (1.8, 0.6, 1.7), "person": (0.5, 0.6, 1.7)}
# What a detector's word can stand for, and how much worse than the others it must fit to be ruled out by habit.
MEANINGS = {"car": (("car", 0.0), ("van", 14.0)), "truck": (("pickup", 0.0), ("truck", 0.0), ("van", 1.0)), "bus": (("bus", 0.0), ("van", 1.0))}
VARIES = {"car": 0.08, "pickup": 0.06, "van": 0.10, "truck": 0.18, "bus": 0.10}  # how much sizes differ
ACROSS_IS_RARE = 1.5
NOD = 0.0035  # radians the camera nods over bumps
STEPS = 5


def _shape(foot: tuple[float, float], belt: tuple[float, float], roof: tuple[float, float], height: float) -> np.ndarray:
  """The outermost points of a body, in parts of its length, width and height: a car is no brick, and its wheels stand inside its bumpers."""
  return np.array([(a * long, b * wide, up) for (long, wide), up in ((foot, 0.0), (belt, height), (roof, 1.0)) for a in (-0.5, 0.5) for b in (-0.5, 0.5)])


SEDAN, BRICK = _shape((0.80, 0.94), (0.97, 0.94), (0.42, 0.74), 0.42), _shape((0.90, 0.96), (1.0, 1.0), (0.97, 0.96), 0.4)
BODIES = {"car": SEDAN, "pickup": SEDAN}


@dataclass
class Fit:
  kind: str
  across: bool  # it stands across the road
  x: float  # its middle
  y: float
  cover: np.ndarray  # how unsure x and y are
  scale: float  # its size against the usual one
  misfit: float
  other: Fit | None = None  # the same turned the other way


def outlines(camera, x, y, scale, yaw, size, body, shift):
  """Left, top, right and bottom (n, 4) of boxes in the picture."""
  part = body * (size * scale[:, None])[:, None, :]
  c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
  px = x[:, None] + part[..., 0] * c - part[..., 1] * s
  py = y[:, None] + part[..., 0] * s + part[..., 1] * c
  r, pz = camera.rotation, part[..., 2] - camera.up
  right, down, ahead = (r[i, 0] * px + r[i, 1] * py + r[i, 2] * pz for i in range(3))
  ahead = np.maximum(ahead, 0.7)
  u, v = camera.focal * right / ahead + camera.width / 2, camera.focal * down / ahead + camera.height / 2 + shift
  return np.stack((u.min(axis=1), v.min(axis=1), u.max(axis=1), v.max(axis=1)), axis=1)


def fit(boxes: np.ndarray, seen: np.ndarray, kinds: list[str], guess: np.ndarray, camera, road_heading, shift: float, leads) -> list[Fit]:
  """``boxes`` (n, 4) with ``seen`` telling which sides are not cut off by the picture's edge; ``guess`` is a first distance along the ray.

  ``shift`` is how many picture points the horizon is lower than the calibration says. ``leads`` holds a
  surer distance of the middle for some of them, or None."""
  rows, names, across, habit = [], [], [], []
  for number, kind in enumerate(kinds):
    for name, cost in MEANINGS[kind]:
      for side in (False, True):
        rows.append(number)
        names.append(name)
        across.append(side)
        habit.append(cost + ACROSS_IS_RARE * side)
  rows, across, habit = np.array(rows), np.array(across), np.array(habit)
  if not len(rows):
    return []
  target, use = boxes[rows], seen[rows].astype(float)
  size = np.array([SIZES[name] for name in names])
  body = np.stack([BODIES.get(name, BRICK) for name in names])
  varies = np.array([VARIES[name] for name in names])
  middle = (boxes[:, 0] + boxes[:, 2]) / 2
  bearing = np.array([math.atan2(*camera.direction(u, camera.height / 2)[1::-1]) for u in middle])[rows]
  x, y, scale = guess[rows] * np.cos(bearing), guess[rows] * np.sin(bearing), np.ones(len(rows))
  yaw = np.array([road_heading(value) for value in x]) + across * math.pi / 2
  wide, tall = target[:, 2] - target[:, 0], target[:, 3] - target[:, 1]
  # How exactly each side can be compared: the detector's own error, and for the bottom the camera's nodding.
  loose = np.stack((0.035 * wide + 1.5, 0.05 * tall + 1.5, 0.035 * wide + 1.5, np.hypot(0.035 * tall + 1.5, camera.focal * NOD)), axis=1)
  weight = use / loose
  sure_x = np.array([np.nan if leads[number] is None else leads[number] for number in rows], float)
  known = np.isfinite(sure_x)
  pull = np.where(known, 1 / (0.4 + 0.02 * np.nan_to_num(sure_x)), 0.0)
  normal = None
  for _ in range(STEPS):
    here = outlines(camera, x, y, scale, yaw, size, body, shift)
    step = 0.02 * np.maximum(np.hypot(x, y), 4.0)
    slopes = np.stack(((outlines(camera, x + step, y, scale, yaw, size, body, shift) - here) / step[:, None],
                       (outlines(camera, x, y + step, scale, yaw, size, body, shift) - here) / step[:, None],
                       (outlines(camera, x, y, scale + 0.03, yaw, size, body, shift) - here) / 0.03), axis=2) * weight[..., None]
    error = (target - here) * weight
    normal = np.einsum("nki,nkj->nij", slopes, slopes) + np.eye(3) * 1e-6
    toward = np.einsum("nki,nk->ni", slopes, error)
    normal[:, 2, 2] += 1 / varies ** 2
    toward[:, 2] += (1 - scale) / varies ** 2
    normal[:, 0, 0] += pull ** 2
    toward[:, 0] += pull ** 2 * np.where(known, np.nan_to_num(sure_x) + (size[:, 0] - SIZES["car"][0]) / 2 - x, 0.0)
    change = np.linalg.solve(normal, toward[..., None])[..., 0]
    most = 0.35 * np.maximum(np.hypot(x, y), 4.0)
    x, y = x + np.clip(change[:, 0], -most, most), y + np.clip(change[:, 1], -most, most)
    scale = np.clip(scale + change[:, 2], 0.7, 1.4)
    far = np.hypot(x, y)
    limit = np.clip(far, 2.0, 130.0) / np.maximum(far, 1e-3)
    x, y = x * limit, y * limit
  error = (target - outlines(camera, x, y, scale, yaw, size, body, shift)) * weight
  misfit = (error ** 2).sum(axis=1) + ((scale - 1) / varies) ** 2 + habit
  cover = np.linalg.inv(normal)[:, :2, :2]
  result: list[Fit] = []
  for number in range(len(kinds)):
    mine = np.flatnonzero(rows == number)
    best = mine[misfit[mine].argmin()]
    # The same vehicle turned the other way, for a track that already knows better.
    turned = next(m for m in mine if across[m] != across[best] and names[m] == names[best])
    one, two = (Fit(names[m], bool(across[m]), float(x[m]), float(y[m]), cover[m], float(scale[m]), float(misfit[m])) for m in (best, turned))
    one.other = two
    result.append(one)
  return result
