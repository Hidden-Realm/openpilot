"""Vehicles beside and just behind us, seen by the cabin camera through the side windows.

It looks backward through a fisheye, so a car in the next lane passes through its picture between the rear window's edge and the
windshield's, exactly where no road camera looks. A small network (see assets/README.md) marks what is a vehicle in each window. From the
angle at which that is seen, and the lane beside ours, follows where it is. Nothing is stored, and nobody in the car is looked at.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from openpilot.starpilot.pine.sense.view_from import _ANGLES, _RADII

ASSETS = Path(__file__).with_name("assets")
SHAPE = (128, 160)
CELL = 8
# What the network looks at, in focal lengths from the picture's middle: outward, and up and down.
INNER, OUTER, HALF = 0.2, 1.5735, 0.6
SURE = 0.55  # of a cell
LEAST, WIDE = 9, 4  # cells, and columns of them, something must fill to be a vehicle beside us and not one farther off
ASIDE = 2.7  # m to the near side of a vehicle in the next lane
LENGTH = 4.7
FRAMES = math.radians(40), math.radians(80)  # from straight behind, about where a side window begins and ends
LEVEL = -1.3  # m, the middle of one that fills the window
AHEAD, BACK = 1.5, -9.0  # m from the camera to the middle of what is reported
TALL = (math.radians(13), 7), (math.radians(17), 3)  # above the horizon, and cells: only a truck or a bus next to us fills so much up to there
HIGH = 3  # cells one above the other in the two highest columns; less is farther away than the next lane
SEEN, GONE = 0.35, 0.45  # s over which it is believed that something is there, or no longer
SHOWN, HIDDEN = 0.62, 0.30
SETTLES = 0.35  # s


@dataclass
class Glimpse:
  """One look through one window."""
  x: float  # m ahead of the camera, its middle
  tall: bool


def _places() -> tuple[np.ndarray, np.ndarray]:
  """For each cell the direction, from straight behind to straight beside, and how far above the horizon it is, in radians."""
  rows, columns = SHAPE[0] // CELL, SHAPE[1] // CELL
  out = INNER + (np.arange(columns) + 0.5) / columns * (OUTER - INNER)
  up = HALF - (np.arange(rows) + 0.5) / rows * 2 * HALF
  right, high = np.meshgrid(out, up)
  far = np.hypot(right, high)
  angle = np.interp(far, _RADII, _ANGLES)
  sideways, upward, behind = right / far * np.sin(angle), high / far * np.sin(angle), np.cos(angle)
  return np.arctan2(sideways, behind), np.arcsin(upward)


AROUND, ABOVE = _places()


def window(y: np.ndarray, uv: np.ndarray, focal: float, left: bool) -> np.ndarray:
  """One side of the picture as the network wants it: as if every window were on the right. Our left is the picture's right."""
  height, width = y.shape
  x0, x1 = round((width / 2 + INNER * focal) / 2), round((width / 2 + OUTER * focal) / 2)
  y0, y1 = round((height / 2 - HALF * focal) / 2), round((height / 2 + HALF * focal) / 2)
  if not left:
    x0, x1 = width // 2 - x1, width // 2 - x0
  a, b, c, d = max(x0, 0), min(x1, uv.shape[1]), max(y0, 0), min(y1, uv.shape[0])
  light, color = y[2 * c:2 * d, 2 * a:2 * b], uv[c:d, a:b]
  if (a, b, c, d) != (x0, x1, y0, y1):
    edges = c - y0, y1 - d, a - x0, x1 - b
    light = cv2.copyMakeBorder(light, *(2 * edge for edge in edges), cv2.BORDER_REPLICATE)
    color = cv2.copyMakeBorder(color, *edges, cv2.BORDER_REPLICATE)
  picture = cv2.cvtColorTwoPlane(cv2.resize(light, SHAPE[::-1], interpolation=cv2.INTER_AREA),
                                 cv2.resize(color, (SHAPE[1] // 2, SHAPE[0] // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_YUV2BGR_NV12)
  return picture if left else picture[:, ::-1]


def glimpse(marked: np.ndarray, tilt: float = 0.0) -> Glimpse | None:
  """``marked`` is how surely each cell shows a vehicle, ``tilt`` how far the cabin camera looks up, in radians."""
  there = marked > SURE
  columns = np.flatnonzero(there.sum(axis=0) >= 2)
  if there.sum() < LEAST or len(columns) < WIDE or np.sort(there.sum(axis=0))[-2] < HIGH:
    return None
  around = AROUND[there]
  first, last = float(np.quantile(around, 0.06)), float(np.quantile(around, 0.94))
  # An end that is well inside the window is the vehicle's own; one at the window's frame only says that it goes on behind that.
  front, back = -ASIDE / math.tan(min(last, 1.62)), -ASIDE / math.tan(max(first, 0.25))
  sees_back, sees_front = min(max((first - FRAMES[0]) / 0.2, 0.0), 1.0), min(max((FRAMES[1] - last) / 0.2, 0.0), 1.0)
  x = (sees_back * (back + LENGTH / 2) + sees_front * (front - LENGTH / 2) + 0.3 * LEVEL) / (sees_back + sees_front + 0.3)
  tall = all(int((there & (ABOVE + tilt > above)).sum()) >= cells for above, cells in TALL)
  return Glimpse(min(max(x, BACK), AHEAD), tall)


@dataclass
class Side:
  """What was seen through one window over the last second."""
  there: float = 0.0
  x: float = 0.0
  tall: float = 0.0
  shown: bool = False
  looks: int = 0

  def update(self, seen: Glimpse | None, dt: float) -> None:
    if seen is not None:
      part = 1.0 if self.there < 0.05 else 1 - math.exp(-dt / SETTLES)
      self.x += (seen.x - self.x) * part
      self.tall += (float(seen.tall) - self.tall) * (1 - math.exp(-dt / 0.8))
    self.looks = self.looks + 1 if seen is not None else 0
    self.there += (float(seen is not None) - self.there) * (1 - math.exp(-dt / (SEEN if seen is not None else GONE)))
    self.shown = self.there > HIDDEN if self.shown else self.there > SHOWN and self.looks > 1


class Windows:
  def __init__(self, path: Path = ASSETS / "windows.onnx"):
    self._net = cv2.dnn.readNetFromONNX(str(path))
    self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    self.sides = Side(), Side()

  def mark(self, picture: np.ndarray) -> np.ndarray:
    self._net.setInput(np.ascontiguousarray(picture).transpose(2, 0, 1)[None].astype(np.float32))
    answer = np.asarray(self._net.forward(), np.float32).reshape(SHAPE[0] // CELL, SHAPE[1] // CELL)
    return 1 / (1 + np.exp(-np.clip(np.nan_to_num(answer, nan=-9.0), -9, 9)))

  def look(self, y: np.ndarray, uv: np.ndarray, focal: float, tilt: float, dt: float) -> None:
    for side, left in zip(self.sides, (True, False), strict=True):
      side.update(glimpse(self.mark(window(y, uv, focal, left)), tilt), dt)

  def rest(self, dt: float) -> None:
    """No picture: what was there is forgotten."""
    for side in self.sides:
      side.update(None, dt)

  @property
  def beside(self) -> tuple[bool, bool]:
    return self.sides[0].shown, self.sides[1].shown

  def report(self) -> list:
    """For each side None, or how far ahead the middle of a vehicle is, and whether it is a truck."""
    return [[round(side.x, 1), side.tall > 0.6] if side.shown else None for side in self.sides]
