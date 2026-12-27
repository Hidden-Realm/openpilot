"""The mapped roads as the 3D view draws them: cross streets, junctions, the other side of a divided road, the road beyond what the cameras see.

``sense/roadmap.py`` matches the map to the cameras in the reader's process and sends each piece of it once, in
meters east and north of a fixed point, and with every report where the car is on it. Here a piece becomes
one set of triangles that stays on the graphics chip as it is; only the car's place on it changes from frame
to frame. What the cameras see is drawn over it.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from openpilot.starpilot.pine.scene import (DOUBLE, EDGE, LEFT_DASHED, MAPPED, OURS, PAINT, RIGHT_DASHED, ROAD, STRIP_VALUES,
                                                                  WALK, YELLOW, MapScene, Thing, fresh)
from openpilot.starpilot.pine.snap import Streets

OUR_ROAD, OPPOSITE, ONE_WAY, RAMP, SMALL, LANE = 1, 2, 4, 8, 16, 32  # a road's flags
SURFACE, LEFT, MIDDLE, RIGHT = 8, 4, 2, 1  # what of it is there at a point
LANE_WIDTH = 3.6
EDGE_HALF, DASH_HALF, DOUBLE_HALF, WALK_HALF = 0.15, 0.13, 0.24, 1.3  # wider than real: they are far off to the side
OWN_EDGE_HALF, OWN_DASH_HALF, OWN_DOUBLE_HALF = 0.09, 0.075, 0.20  # and these go on where the lines of the road that is seen end
MOST_VERTICES = 60_000
SETTLE, JUMP = 0.5, 6.0  # s over which a new place is taken on; m from which it is another place
KEEP = 2.0  # s without a report before the map fades
LIGHT_HEIGHT, LIGHT_SCALE = 3.1, 1.5
LIGHTS_AHEAD = (4.0, 105.0)
STATES = ("red", "yellow", "green")
SWITCHED_OFF = "gray"


def turned(angle: float) -> float:
  return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Triangles:
  vertices: np.ndarray  # (n, STRIP_VALUES)
  indices: np.ndarray
  over: int  # the first index of what lies on top of everything else on the ground: crosswalks


class _Builder:
  def __init__(self):
    self.vertices: list[np.ndarray] = []
    self.indices: list[np.ndarray] = []
    self.count = 0

  def ribbon(self, points: np.ndarray, side: np.ndarray, half, kind: int, alpha: np.ndarray, along: np.ndarray) -> None:
    n = len(points)
    if n < 2 or self.count + 2 * n > MOST_VERTICES or not alpha.any():
      return
    block = np.zeros((n, 2, STRIP_VALUES), np.float32)
    reach = side * (half[:, None] if isinstance(half, np.ndarray) else half)
    block[:, 0, :2], block[:, 1, :2] = points + reach, points - reach
    block[:, 0, 3], block[:, 1, 3] = 1.0, -1.0
    block[..., 4], block[..., 5], block[..., 6] = along[:, None], kind, alpha[:, None]
    first = np.arange(n - 1) * 2 + self.count
    self.vertices.append(block.reshape(-1, STRIP_VALUES))
    self.indices.append(np.stack((first, first + 2, first + 1, first + 1, first + 2, first + 3), axis=1).reshape(-1))
    self.count += 2 * n

  def drawn(self) -> int:
    return sum(len(part) for part in self.indices)

  def done(self, over: int) -> Triangles | None:
    if not self.count:
      return None
    return Triangles(np.concatenate(self.vertices), np.concatenate(self.indices).astype(np.uint16), over)


def _where(there: np.ndarray) -> np.ndarray:
  """Lines of one lane count reach up to where the next begins: half way there."""
  there = there.astype(float)
  other = np.maximum(np.append(there[1:], 0.0), np.append(0.0, there[:-1]))
  return np.maximum(there, 0.5 * other)


def _markings(builder: _Builder, points, side, half, alpha, along, flags: int, mark: int, lanes: int) -> None:
  """The lines between a road's lanes, where it has ``lanes`` of them; 0 when nobody has counted."""
  dash, double = (OWN_DASH_HALF, OWN_DOUBLE_HALF) if flags & OUR_ROAD else (DASH_HALF, DOUBLE_HALF)
  def line(offset: float, width: float, kind: int) -> None:
    builder.ribbon(points + side * offset, side, width, PAINT | kind | mark, alpha * (half - abs(offset) > 0.8), along)
  if flags & ONE_WAY:
    for number in range(1, lanes):
      line((number - lanes / 2) * LANE_WIDTH, dash, LEFT_DASHED | RIGHT_DASHED)
    return
  if flags & RAMP or lanes == 1 or flags & LANE and lanes < 3:
    return  # a small street has no line in its middle
  # The files count both directions together. An odd one is a lane in the middle for turning left, as is usual in the US.
  turn = lanes >= 3 and lanes % 2
  if turn:
    line(LANE_WIDTH / 2, double, DOUBLE | YELLOW | RIGHT_DASHED)
    line(-LANE_WIDTH / 2, double, DOUBLE | YELLOW | LEFT_DASHED)
  else:
    line(0.0, double, DOUBLE | YELLOW)
  for number in range(1, lanes // 2):
    for sign in (1, -1):
      line(sign * (number + turn / 2) * LANE_WIDTH, dash, LEFT_DASHED | RIGHT_DASHED)


def build(drawing: dict) -> Triangles | None:
  """Triangles of one piece of map: all surfaces, then the paint, and crosswalks last."""
  builder, painted = _Builder(), []
  for road in reversed(drawing["roads"]):  # the nearest and our own on top
    points = np.array(road["p"], np.float64).reshape(-1, 2) / 10
    half = np.array(road["w"], np.float64) / 10
    there = np.array([int(value, 16) for value in road["m"]])
    if len(points) < 2 or not len(points) == len(half) == len(there):
      continue
    step = np.gradient(points, axis=0)
    size = np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-6)
    side = np.stack((-step[:, 1], step[:, 0]), axis=1) / size[:, None]
    along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))))
    flags = road["f"]
    mark = MAPPED | (OURS if flags & OUR_ROAD else 0)
    surface = (there & SURFACE > 0).astype(float)
    builder.ribbon(points, side, half, ROAD | mark, surface * (0.62 if flags & SMALL else 1.0), along)
    painted.append((points, side, half, there, surface, along, flags, mark,
                    np.broadcast_to(np.array(road.get("n", 0), int), len(points))))
  for points, side, half, there, surface, along, flags, mark, counted in painted:
    clear = 0.35 if flags & SMALL else 1.0
    edge = OWN_EDGE_HALF if flags & OUR_ROAD else EDGE_HALF
    for bit, sign in ((LEFT, 1.0), (RIGHT, -1.0)):
      builder.ribbon(points + side * (sign * (half - edge))[:, None], side, edge, EDGE | mark, surface * clear * (there & bit > 0), along)
    middle = surface * (there & MIDDLE > 0)
    if flags & SMALL:
      continue
    for lanes in np.unique(counted).tolist():
      _markings(builder, points, side, half, middle * _where(counted == lanes), along, flags, mark, lanes)
  over = builder.drawn()
  for x1, y1, x2, y2 in drawing.get("walks", ()):
    a, b = np.array((x1, y1)), np.array((x2, y2))
    length = float(np.hypot(*(b - a)))
    if length > 1:
      way = (b - a) / length
      builder.ribbon(np.stack((a, b)), np.tile((-way[1], way[0]), (2, 1)), WALK_HALF, WALK | MAPPED, np.ones(2), np.array((0.0, length)))
  return builder.done(over)


class Anchored:
  """Something that lies still on the ground, and where the car is on that: in meters from a fixed point, by the reader's reports."""

  def __init__(self):
    self._x = self._y = self._heading = 0.0
    self._off = (0.0, 0.0, 0.0)
    self._placed = False

  def stand(self, at, age: float, speed: float, turn: float, hidden: bool) -> bool:
    """The car was at ``at`` ``age`` seconds ago. True when that is another place than was thought, and it is there at once."""
    x, y, heading = at
    middle = heading + turn * age / 2
    x, y, heading = x + math.cos(middle) * speed * age, y + math.sin(middle) * speed * age, heading + turn * age
    if not self._placed or hidden or math.hypot(x - self._x, y - self._y) > JUMP:
      self._x, self._y, self._heading, self._off, self._placed = x, y, heading, (0.0, 0.0, 0.0), True
      return True
    self._off = x - self._x, y - self._y, turned(heading - self._heading)
    return False

  def glide(self, speed: float, turn: float, dt: float) -> None:
    middle = self._heading + turn * dt / 2
    part = 1 - math.exp(-dt / SETTLE)
    dx, dy, way = (value * part for value in self._off)
    self._x += math.cos(middle) * speed * dt + dx
    self._y += math.sin(middle) * speed * dt + dy
    self._heading = turned(self._heading + turn * dt + way)
    self._off = tuple(value * (1 - part) for value in self._off)

  def from_ground(self) -> tuple[float, float, float, float]:
    """From there to the car: turned back by its heading, then shifted."""
    c, s = math.cos(self._heading), math.sin(self._heading)
    return c, -s, -(c * self._x + s * self._y), s * self._x - c * self._y


class MapLayer(Anchored):
  def __init__(self):
    super().__init__()
    self.scene = MapScene()
    self.on = True  # the driver's choice
    self._state = STATES[0]
    self.why = ""
    self.fade = 0.0
    self._age = 1e3
    self._id = None
    self._lights: list = []
    self._pieces: tuple | None = None  # every road, straight piece by straight piece, for snap.Streets
    self._ours: tuple[np.ndarray, np.ndarray] | None = None  # points of our own road, and where its left edge, right edge and lane lines are there

  @property
  def state(self) -> str:
    return self._state if self.on else SWITCHED_OFF

  def report(self, report: dict, age: float, speed: float, turn: float) -> None:
    """What the reader says about a picture taken ``age`` seconds ago."""
    state = report.get("state")
    self._state, self.why = state if state in STATES else STATES[0], str(report.get("why", ""))
    self._age = 0.0
    if (drawing := report.get("map")) is not None and drawing["id"] != self._id:
      self._id, self._lights = drawing["id"], drawing["lights"]
      self.scene.triangles, self.scene.number = build(drawing), fresh()
      self._ours, self._pieces = self._own_paint(drawing), self._straight(drawing)
    if "at" not in report or report.get("id") != self._id:
      return
    if self.stand(report["at"], age, speed, turn, self.fade < 0.05):
      self.fade = min(self.fade, 0.05)  # another place: come back there instead of sliding over

  def advance(self, speed: float, turn: float, dt: float) -> None:
    self._age += dt
    if self._age > KEEP:
      self._state, self.why = STATES[0], "no reports"
    self.glide(speed, turn, dt)
    shown = self.state == STATES[2] and self._placed and self.scene.triangles is not None
    self.fade += ((1.0 if shown else 0.0) - self.fade) * (1 - math.exp(-dt / (0.5 if shown else 0.3)))
    self.scene.place = self.from_ground()
    self.scene.alpha = self.fade if self.fade > 0.01 else 0.0

  @staticmethod
  def _own_paint(drawing: dict):
    for road in drawing["roads"]:
      if road["f"] & OUR_ROAD:
        there = np.array([int(value, 16) for value in road["m"]])
        left, right = there & LEFT > 0, there & RIGHT > 0
        return np.array(road["p"], np.float64).reshape(-1, 2) / 10, np.stack((left, right, left | right)).astype(float)
    return None

  @staticmethod
  def _straight(drawing: dict) -> tuple | None:
    starts, steps, halves, one_way = [], [], [], []
    for road in drawing["roads"]:
      points = np.array(road["p"], np.float64).reshape(-1, 2) / 10
      if len(points) < 2:
        continue
      starts.append(points[:-1])
      steps.append(np.diff(points, axis=0))
      wide = np.array(road["w"], np.float64) / 10
      halves.append((wide[:-1] + wide[1:]) / 2)
      one_way.append(np.full(len(points) - 1, road["f"] & ONE_WAY > 0))
    return (np.concatenate(starts), np.concatenate(steps), np.concatenate(halves), np.concatenate(one_way)) if starts else None

  def streets(self) -> Streets | None:
    """The roads of the map as they lie around the car now; None while the map is not drawn."""
    if self._pieces is None or self.fade < 0.5:
      return None
    starts, steps, halves, one_way = self._pieces
    c, s = math.cos(self._heading), math.sin(self._heading)
    dx, dy = starts[:, 0] - self._x, starts[:, 1] - self._y
    lengths = np.maximum(np.hypot(steps[:, 0], steps[:, 1]), 1e-6)
    return Streets(np.stack((c * dx + s * dy, c * dy - s * dx), axis=1),
                   np.stack((c * steps[:, 0] + s * steps[:, 1], c * steps[:, 1] - s * steps[:, 0]), axis=1) / lengths[:, None], lengths, halves, one_way)

  def openings(self, places: np.ndarray) -> np.ndarray | None:
    """Where other roads join ours: how much of our left edge, right edge and lane lines remains at ``places`` meters ahead. (3, n)"""
    if self._ours is None or self.fade < 0.05:
      return None
    points, there = self._ours
    c, s = math.cos(self._heading), math.sin(self._heading)
    dx, dy = points[:, 0] - self._x, points[:, 1] - self._y
    ahead, left = c * dx + s * dy, c * dy - s * dx
    if ahead[-1] < ahead[0]:  # drawn against the way we go
      ahead, left, there = ahead[::-1], left[::-1], there[[1, 0, 2]][:, ::-1]
    near = int(np.hypot(ahead, left).argmin())
    first, last = near, near + 1
    while first > 0 and ahead[first - 1] < ahead[first]:
      first -= 1
    while last < len(ahead) and ahead[last] > ahead[last - 1]:
      last += 1
    if last - first < 2:
      return None
    return np.stack([1 - self.fade * (1 - np.interp(places, ahead[first:last], row[first:last])) for row in there])

  def begin(self, near: float, far: float) -> None:
    """Our own road is drawn from the map where what is seen of it ends: from ``near``, fully from ``far``, in meters ahead."""
    self.scene.near, self.scene.far = near, max(far, near + 0.5)

  def end(self, back: float) -> None:
    """And behind us, where we have not driven yet since the view was opened."""
    self.scene.back = back

  def lights(self) -> list[Thing]:
    """Traffic lights known from the map; whether they are red it does not say, so they are dark."""
    if self.fade < 0.05:
      return []
    c, s = math.cos(self._heading), math.sin(self._heading)
    found = []
    for x, y, way in self._lights:
      dx, dy = x - self._x, y - self._y
      ahead, left = c * dx + s * dy, c * dy - s * dx
      if LIGHTS_AHEAD[0] < ahead < LIGHTS_AHEAD[1] and abs(left) < 40:
        found.append(Thing("traffic_light", ahead, left, z=LIGHT_HEIGHT, yaw=turned(way - self._heading), fade=self.fade, scale=LIGHT_SCALE))
    return found
