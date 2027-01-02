"""What the drive view shows: a road made of strips and a short list of things standing on it.

Meters, relative to the camera behind the windshield: x forward, y left, z up. Only numpy and
the standard library, so the scene can be tested without a screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools

import numpy as np

# Strip kinds, which are also the shader's color numbers. TURN is a turn lane between yellow lines, MEDIAN a painted median, WALK a crosswalk.
# ROUTE where the navigation goes.
ROAD, SOLID, DASHED, EDGE, ACTIVE, IDLE, STOP, SHADOW, TURN, MEDIAN, YELLOW_PAINT, WALK, ROUTE = range(13)
TINT_COUNT = 13
# A line whose paint was read has kind PAINT plus these bits.
PAINT = 16
LEFT_DASHED, RIGHT_DASHED, DOUBLE, YELLOW = 1, 2, 4, 8
# Of what comes from the map, and of our own road among that.
MAPPED, OURS = 32, 64
# Lane lines: the driving model's four from left to right, then up to two beyond them on the left and on the right.
LANES = 8
# Rows, in drawing order: the road ahead and behind, the area between two yellow lines, the road's edges, the lane lines,
# the path and up to three stop lines.
ROW_ROAD, ROW_ROAD_BEHIND, ROW_MEDIAN, ROW_MEDIAN_BEHIND, ROW_EDGES, ROW_EDGES_BEHIND = 0, 1, 2, 3, slice(4, 6), slice(6, 8)
ROW_LANES, ROW_LANES_BEHIND, ROW_PATH, ROW_STOPS = slice(8, 16), slice(16, 24), 24, slice(25, 28)
ROWS = 28
SURFACE_ROWS = 2  # the first ones, below all paint
COLUMNS = 40
STRIP_VALUES = 7  # x, y, z, across, along, kind, alpha
MAX_QUADS = 40  # shadows
# Where the strips ahead are sampled: dense near the car, sparse far away.
DISTANCE = (122.0 * (np.arange(COLUMNS) / (COLUMNS - 1)) ** 1.6).astype(np.float32)


_numbers = itertools.count(1)


def fresh() -> int:
  """A number no other piece of any scene has had, by which the renderer knows what it has on the graphics chip."""
  return next(_numbers)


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


def _flat_shapes() -> np.ndarray:
  ground = np.zeros((ROWS * COLUMNS * 2, STRIP_VALUES), np.float32)
  ground[::2, 3], ground[1::2, 3] = 1.0, -1.0
  return ground


@dataclass
class MapScene:
  """The mapped roads, or a road that was drawn before: triangles that stay the same until ``number`` changes, and where they are now."""
  triangles: object = None  # mapped.Triangles
  number: int = 0
  place: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # cosine and sine of the turn, then the shift
  alpha: float = 0.0
  near: float = 0.0  # m ahead from where our own road is drawn from the map
  far: float = 1.0
  back: float = 1e3  # m behind us from where it is drawn from the map again


@dataclass
class Remembered:
  """A road drawn before. ``paint`` is how much of its paint lies on top of the road that is seen now, ``lines`` how much of
  each painted line is there at all, ahead and behind us."""
  scene: MapScene
  paint: float
  lines: np.ndarray


@dataclass
class Scene:
  """``ground`` is all strips, as the renderer uploads them whenever ``version`` has changed; ``place`` is where they are now."""
  ground: np.ndarray = field(default_factory=_flat_shapes)
  things: list[Thing] = field(default_factory=list)
  mapped: MapScene = field(default_factory=MapScene)
  route: MapScene = field(default_factory=MapScene)
  version: int = 0
  place: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
  kept: list[Remembered] = field(default_factory=list)
  eye: tuple[float, float, float] = (-12.6, 0.0, 5.0)
  look: tuple[float, float, float] = (13.0, 0.0, 0.0)
  zoom: float = 1.0  # a longer lens above 1, a shorter one below

  def __post_init__(self):
    self.strips = self.ground.reshape(ROWS, COLUMNS, 2, STRIP_VALUES)


def ribbon(strips: np.ndarray, rows, x: np.ndarray, y: np.ndarray, half_width, kinds, alpha, along) -> None:
  """Fill ``rows`` with ribbons along the curves ``x``, ``y`` (rows, COLUMNS), however tight, square to their direction."""
  step_x, step_y = np.empty_like(y), np.empty_like(y)
  for step, value in ((step_x, x), (step_y, y)):
    step[..., 1:-1] = value[..., 2:] - value[..., :-2]
    step[..., 0], step[..., -1] = value[..., 1] - value[..., 0], value[..., -1] - value[..., -2]
  reach = half_width / np.maximum(np.sqrt(step_x * step_x + step_y * step_y), 1e-6)
  side_x, side_y = step_y * reach, step_x * reach
  target = strips[rows]
  target[..., 0, 0], target[..., 0, 1] = x - side_x, y + side_y
  target[..., 1, 0], target[..., 1, 1] = x + side_x, y - side_y
  _finish(target, kinds, alpha, along)


def band(strips: np.ndarray, row: int, left, right, kind, alpha, along) -> None:
  """Fill one row with the area between two edges, each a pair of x and y over COLUMNS."""
  target = strips[row]
  target[:, 0, 0], target[:, 0, 1], target[:, 1, 0], target[:, 1, 1] = left[0], left[1], right[0], right[1]
  _finish(target, kind, alpha, along)


def _finish(target: np.ndarray, kinds, alpha, along) -> None:
  # Height and "across" never change; they were set once.
  for index, value in ((4, along), (5, kinds), (6, alpha)):
    target[..., index] = value[..., None] if isinstance(value, np.ndarray) else value
