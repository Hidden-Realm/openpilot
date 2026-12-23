"""What the drive view shows: a road made of strips and a short list of things standing on it.

Meters, relative to the camera behind the windshield: x forward, y left, z up. Only numpy and
the standard library, so the scene can be tested without a screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Strip kinds, which are also the shader's color numbers.
ROAD, SOLID, DASHED, EDGE, ACTIVE, IDLE, STOP, SHADOW = range(8)
# Rows, in drawing order: the road ahead and behind, its edges, the lane lines, the path and up to three stop lines.
ROW_ROAD, ROW_ROAD_BEHIND, ROW_EDGES, ROW_EDGES_BEHIND = 0, 1, slice(2, 4), slice(4, 6)
ROW_LANES, ROW_LANES_BEHIND, ROW_PATH, ROW_STOPS = slice(6, 10), slice(10, 14), 14, slice(15, 18)
ROWS = 18
COLUMNS = 40
# Where the strips ahead are sampled: dense near the car, sparse far away.
DISTANCE = (122.0 * (np.arange(COLUMNS) / (COLUMNS - 1)) ** 1.6).astype(np.float32)


@dataclass
class Thing:
  model: str
  x: float
  y: float
  yaw: float = 0.0
  z: float = 0.0
  scale: float = 1.0
  fade: float = 1.0
  glow: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # tail, left, right, head
  shadow: tuple[float, float] | None = None  # half length and half width of its shadow
  number: str = ""


@dataclass
class Scene:
  strips: np.ndarray = field(default_factory=lambda: np.zeros((ROWS, COLUMNS, 2, 7), np.float32))
  things: list[Thing] = field(default_factory=list)
  eye: tuple[float, float, float] = (-12.6, 0.0, 5.0)
  look: tuple[float, float, float] = (13.0, 0.0, 0.0)


def ribbon(strips: np.ndarray, rows, x: np.ndarray, y: np.ndarray, half_width, kinds, alpha, along) -> None:
  """Fill ``rows`` with ribbons along the curves ``x``, ``y`` (rows, COLUMNS), however tight, square to their direction."""
  step_x, step_y = np.gradient(x, axis=-1), np.gradient(y, axis=-1)
  reach = np.asarray(half_width, np.float32) / np.maximum(np.hypot(step_x, step_y), 1e-6)
  side_x, side_y = -step_y * reach, step_x * reach
  target = strips[rows]
  for side, sign in ((0, 1.0), (1, -1.0)):
    target[..., side, 0], target[..., side, 1], target[..., side, 3] = x + side_x * sign, y + side_y * sign, sign
  _finish(target, kinds, alpha, along)


def band(strips: np.ndarray, row: int, left, right, kind: int, alpha, along) -> None:
  """Fill one row with the area between two edges, each a pair of x and y over COLUMNS."""
  target = strips[row]
  for side, (edge, sign) in enumerate(((left, 1.0), (right, -1.0))):
    target[:, side, 0], target[:, side, 1], target[:, side, 3] = edge[0], edge[1], sign
  _finish(target, kind, alpha, along)


def _finish(target: np.ndarray, kinds, alpha, along) -> None:
  target[..., 2] = 0.0
  target[..., 4] = np.asarray(along)[..., None]
  target[..., 5] = np.asarray(kinds, np.float32)[..., None]
  target[..., 6] = np.asarray(alpha, np.float32)[..., None]
