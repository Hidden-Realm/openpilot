"""The route on the road: a ribbon in our lane that leaves it where the navigation turns off.

``sense/route.py`` sends the next stretch of it, in meters on the ground the map is matched on, and where the car is there.
That place is off by some meters when no map holds it, and a route is a line in the middle of a road and not in
a lane. So the ribbon is put to the side where the car drives, lies on the path the driving model sees as far as the road goes on
with it, and keeps that correction beyond, through the turn. It stays where it is on the ground and is laid anew a few times a second.
"""

from __future__ import annotations

import math

import numpy as np

from openpilot.starpilot.pine.mapped import Anchored, _Builder
from openpilot.starpilot.pine.scene import ROAD, ROUTE, MapScene, fresh

LAY_EVERY = 0.35  # s
KEEP = 4.0  # s without a report before it goes
STEP = 2.5  # m between its points
FROM, UPTO = -6.0, 260.0  # m from the car
ROUND = 4  # points on either side a corner is rounded over
HALF, ROAD_HALF = 1.12, 3.9
LANE_SIDE = -1.8  # m from a road's middle to our lane, on a road that is not known yet
ASIDE = 9.0  # m the car may be beside the route and still be on its road
CORNER = 0.6  # radians within some meters that are a turn and not a bend
STRAYS = 2.0, 0.07  # m, and per meter ahead, that the route may lie beside the path and still mean the same road
FADES = 60.0  # m over which a correction ends where the map says how roads lie


class RouteLayer(Anchored):
  def __init__(self):
    super().__init__()
    self.scene = MapScene()
    self.fade = 0.0
    self._age = 1e3
    self._id = None
    self._line: np.ndarray | None = None  # evenly spaced points
    self._along = np.empty(0)
    self._ends = False
    self._mapped = False
    self._laid = 1e3
    self.turn_at: float | None = None  # m to where it turns off our road

  @property
  def there(self) -> bool:
    return self._line is not None and self._age < KEEP

  def report(self, report: dict, age: float, speed: float, turn: float) -> None:
    if not report["id"]:
      self._age = max(self._age, KEEP)
      return
    if (points := report.get("p")) is not None and report["id"] != self._id:
      line = np.array(points, np.float64).reshape(-1, 2) / 10
      along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))
      if len(line) < 2 or along[-1] < 2 * STEP or not np.isfinite(line).all():
        return
      places = np.arange(0.0, along[-1], STEP)
      line = np.stack([np.interp(places, along, line[:, axis]) for axis in (0, 1)], axis=1)
      self._line, self._along, self._id, self._laid = self._rounded(line), places, report["id"], 1e3
    if report["id"] != self._id:
      self._age = max(self._age, KEEP)  # another route, whose points are still to come: better none than the old one
      return
    self._age, self._ends, self._mapped = 0.0, bool(report.get("end")), bool(report.get("map"))
    if self.stand(report["at"], age, speed, turn, self.fade < 0.05):
      self._laid = 1e3

  @staticmethod
  def _rounded(line: np.ndarray) -> np.ndarray:
    """Cars take corners in an arc."""
    count = min(ROUND, (len(line) - 1) // 2)
    if count < 1:
      return line
    longer = np.vstack((np.repeat(line[:1], count, axis=0), line, np.repeat(line[-1:], count, axis=0)))
    sums = np.cumsum(np.vstack((np.zeros((1, 2)), longer)), axis=0)
    smooth = (sums[2 * count + 1:] - sums[:-2 * count - 1]) / (2 * count + 1)
    smooth[:count], smooth[-count:] = line[:count], line[-count:]
    return smooth

  def advance(self, speed: float, turn: float, dt: float) -> None:
    self._age += dt
    self._laid += dt
    self.glide(speed, turn, dt)
    shown = self.there and self._placed and self.scene.triangles is not None
    self.fade += ((1.0 if shown else 0.0) - self.fade) * (1 - math.exp(-dt / 0.35))
    self.scene.place, self.scene.alpha = self.from_ground(), self.fade if self.fade > 0.01 else 0.0
    if not self.there and self.fade < 0.02:
      self._line, self._id, self.scene.triangles, self.turn_at = None, None, None, None

  def lay(self, distance: np.ndarray, path: np.ndarray, reach: float, map_shown: bool) -> None:
    """Fit it to the road that is seen: ``path`` meters to the left at ``distance``, good up to ``reach``."""
    if self._line is None or not self._placed or self._laid < LAY_EVERY:
      return
    self._laid = 0.0
    c, s = math.cos(self._heading), math.sin(self._heading)
    dx, dy = self._line[:, 0] - self._x, self._line[:, 1] - self._y
    x, y = c * dx + s * dy, c * dy - s * dx
    step_x, step_y = np.gradient(x), np.gradient(y)
    size = np.maximum(np.hypot(step_x, step_y), 1e-6)
    way_x, way_y = step_x / size, step_y / size
    near = int((np.hypot(x, y) + 12.0 * (1 - way_x)).argmin())
    ahead = self._along - self._along[near] + x[near] * way_x[near] + y[near] * way_y[near]
    keep = (ahead > FROM) & (ahead < UPTO)
    if keep.sum() < 3:
      self.scene.triangles = None
      return
    heading = np.unwrap(np.arctan2(way_y, way_x))
    span = 4
    bend = np.zeros(len(x))
    bend[span:-span] = abs(heading[2 * span:] - heading[:-2 * span])
    turns = np.flatnonzero((bend > CORNER) & (ahead > -2.0))
    turn_at = float(ahead[turns[0]]) if len(turns) else math.inf
    self.turn_at = turn_at if turn_at < UPTO else None
    # To the side where the car is, and after a turn to the usual one.
    aside = min(max(way_y[near] * x[near] - way_x[near] * y[near], -ASIDE), ASIDE)
    after = np.clip((ahead - turn_at - 5.0) / 10.0, 0.0, 1.0) if len(turns) else np.zeros(len(x))
    offset = aside + (LANE_SIDE - aside) * after
    x, y = x - way_y * offset, y + way_x * offset
    # On the path, as far as that goes the same way.
    seen = np.interp(x, distance, path)
    off = seen - y
    same = (x > 0) & (x < reach) & (ahead < turn_at - 6.0) & (abs(off) < STRAYS[0] + STRAYS[1] * np.maximum(x, 0.0)) & (way_x > 0.8)
    same &= np.cumsum((~same) & (ahead > 1.0)) == 0  # and never again after it left
    if same.any():
      last = int(np.flatnonzero(same)[-1])
      beyond = off[max(last - 2, 0):last + 1][same[max(last - 2, 0):last + 1]].mean()
      rest = np.clip(1 - (ahead - ahead[last]) / FADES, 0.0, 1.0) if map_shown else 1.0
      first = off[int(np.flatnonzero(same)[0])]
      y = y + np.where(same, off, np.where(ahead < ahead[last], first, beyond * rest))
    points = np.stack((x, y), axis=1)[keep]
    ahead = ahead[keep]
    step = np.gradient(points, axis=0)
    side = np.stack((-step[:, 1], step[:, 0]), axis=1) / np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-6)[:, None]
    along = self._along[keep]
    clear = np.clip((ahead - 2.0) / 10.0, 0.0, 1.0)
    clear = clear * np.clip((ahead[-1] - ahead) / (6.0 if self._ends else 60.0), 0.0, 1.0)
    builder = _Builder()
    if not map_shown:
      # Where nothing says what the next road looks like, there is at least one.
      there = np.clip((ahead - min(turn_at, reach + 10.0) + 2.0) / 10.0, 0.0, 1.0)
      builder.ribbon(points - side * LANE_SIDE, side, ROAD_HALF, ROAD, 0.85 * clear * there, along)
    builder.ribbon(points, side, HALF, ROUTE, clear, along)
    made = builder.done(builder.drawn())
    if made is not None:
      # Back to the ground, where it stays.
      px, py = made.vertices[:, 0].astype(np.float64), made.vertices[:, 1].astype(np.float64)
      made.vertices[:, 0], made.vertices[:, 1] = c * px - s * py + self._x, s * px + c * py + self._y
    self.scene.triangles, self.scene.number = made, fresh()
