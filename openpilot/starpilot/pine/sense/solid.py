"""Where the way ends: walls, pillars and whatever else stands on the ground, from how the picture moves while the car does.

The driving model tells of lanes and edges, not of what closes the road off, and in a parking garage it still sees a road going on where
there is a wall. But a point on a wall comes nearer in the picture than the ground behind it would. Slowly driving, points are followed over
about half a meter to a meter, which gives each its distance and its height above the road. What is higher than a curb and is found
there again and again is solid; what is seen through is not.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

SLOW = 7.0  # m/s, faster than this no road ends at a wall a few meters away
POINTS, APART = 170, 9  # followed at a time, and points of the small picture between them
WIDTH = 640  # points of the small picture, about
STEP = 0.55  # m driven after which the points are compared and new ones are taken up
FURTHEST, LONGEST = 3.5, 6.0  # m and s that a point is followed at most
AXLE = 1.6  # m from the rear axle, around which a car turns, to the camera
PIXEL = 0.6  # of a small point, how exactly one is followed
ROUGH, EXACT = 0.16, 0.06  # share of its distance that a point may be unsure, and from where following it longer is of no use
CELL = 0.5  # m
CURB, HEAD = 0.35, 2.1  # m above the road: solid between them
REACH = 28.0  # m
SURE, MOST = 3, 9  # times something was found in a place and around it to count, and the most that is remembered
FORGET = 25.0  # s without seeing it again, or its place
PASSED = 12.0  # m behind us
SEGMENTS = 8
FEWEST = 12  # points that are worth comparing
THICK, LONG, GAP = 0.45, 2.0, 2.6  # m, how straight a wall is, the shortest that is told, and the longest hole in it
SQUARE = math.radians(12)  # walls that are nearly at right angles, or side by side, are
OPTIONS = {"winSize": (13, 13), "maxLevel": 3, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)}


def rays(camera, points: np.ndarray) -> np.ndarray:
  """Unit directions in the road's axes of picture points (n, 2)."""
  from openpilot.starpilot.pine.sense.view_from import _ANGLES, _RADII
  at = (points - np.array((camera.width / 2, camera.height / 2))) / camera.focal
  if camera.round:
    out = np.maximum(np.hypot(at[:, 0], at[:, 1]), 1e-9)
    angle = np.interp(out, _RADII, _ANGLES)
    toward = np.column_stack((at * (np.sin(angle) / out)[:, None], np.cos(angle)))
  else:
    toward = np.column_stack((at, np.ones(len(at))))
  toward = toward @ camera.rotation
  return toward / np.linalg.norm(toward, axis=1)[:, None]


def _turned(angle: float) -> np.ndarray:
  c, s = math.cos(angle), math.sin(angle)
  return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """As numpy's, without its care for other shapes, which takes longer than the work."""
  ax, ay, az, bx, by, bz = a[..., 0], a[..., 1], a[..., 2], b[..., 0], b[..., 1], b[..., 2]
  return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), axis=-1)


def straighten(first: np.ndarray, second: np.ndarray, shift: np.ndarray) -> np.ndarray:
  """The camera also nods and rolls, and how far it turned is only known roughly: the small rotation after which both views of
  most points (n, 3) lie in one plane with the way it went. Returns ``second`` with that taken out."""
  way = shift / np.linalg.norm(shift)
  weight = np.ones(len(first))
  for _ in range(4):
    across = _cross(second, way)
    error = (across * first).sum(axis=1)  # second . (way x first)
    rows = _cross(second, _cross(first, way))
    size = np.maximum(np.linalg.norm(across, axis=1) * np.linalg.norm(_cross(way, first), axis=1), 0.05)
    w = weight / size ** 2
    small = np.linalg.solve((rows * w[:, None]).T @ rows + np.eye(3) * 1e-3 * w.sum(), (rows * w[:, None]).T @ error)
    second = second + _cross(small, second)
    second = second / np.linalg.norm(second, axis=1)[:, None]
    left = np.abs((_cross(second, way) * first).sum(axis=1)) / size
    weight = 1 / (1 + (left / 0.004) ** 2)
  return second


def places(first: np.ndarray, second: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Points (n, 3) from the first camera where the two views of each cross, by how many radians they miss, and the angle between them."""
  dot = (first * second).sum(axis=1)
  bottom = np.maximum(1 - dot * dot, 1e-9)
  a, b = first @ shift, second @ shift
  one, two = (a - dot * b) / bottom, (dot * a - b) / bottom
  near, other = first * one[:, None], shift + second * two[:, None]
  middle = (near + other) / 2
  miss = np.linalg.norm(near - other, axis=1) / np.maximum(np.abs(one), 0.5)
  miss[(one < 0.3) | (two < 0.3)] = 9.0
  return middle, miss, np.sqrt(bottom)


@dataclass
class _Taken:
  """Points that were taken up together."""
  place: np.ndarray  # of the camera then, on the map
  toward: np.ndarray  # (n, 3), where each was seen then, in the map's axes
  now: np.ndarray  # (n, 2), in the newest small picture
  since: float


class Solid:
  def __init__(self):
    self.cells: dict[tuple[int, int], list[float]] = {}  # on the map: times found, when last, and the middle of what was found
    self.clock = 0.0
    self.place, self.heading = np.zeros(2), 0.0
    self._small: np.ndarray | None = None
    self._factor = 1
    self._taken: list[_Taken] = []
    self._last = np.zeros(2)  # where the points were compared last
    self._walls: list[tuple[np.ndarray, np.ndarray]] = []  # on the map

  def move(self, speed: float, turn: float, dt: float) -> None:
    middle = self.heading + turn * dt / 2
    # The rear axle goes straight ahead; the camera, in front of it, also swings aside in a turn.
    self.place = self.place + np.array((math.cos(middle), math.sin(middle))) * speed * dt
    self.heading += turn * dt
    self.clock += dt

  def _camera(self) -> np.ndarray:
    return self.place + AXLE * np.array((math.cos(self.heading), math.sin(self.heading)))

  def rest(self) -> None:
    """No pictures for a while, or too fast. What was found stays for as long as it is near."""
    self._small, self._taken = None, []
    if self.cells:
      self._forget()
    if not self.cells:
      self._walls = []

  def look(self, y: np.ndarray, camera, hidden=()) -> None:
    """The next picture of a camera, always the same one. ``hidden`` are boxes in it of what drives by itself."""
    k = max(int(round(y.shape[1] / WIDTH)), 1)
    tall, wide = y.shape[0] // k, y.shape[1] // k
    small = cv2.resize(y[:tall * k, :wide * k], (wide, tall), interpolation=cv2.INTER_AREA) if k > 1 else y.copy()
    if self._small is None or self._small.shape != small.shape:
      self._small, self._factor, self._taken = small, k, []
      self._take_up(camera, hidden)
      return
    last, self._small = self._small, small
    if points := sum(len(taken.now) for taken in self._taken):
      there, found, error = cv2.calcOpticalFlowPyrLK(last, small, np.concatenate([taken.now for taken in self._taken])[:, None], None, **OPTIONS)
      there = there[:, 0]
      good = (found[:, 0] == 1) & (error[:, 0] < 16) & (there > 3).all(axis=1) & (there < np.array((wide - 4, tall - 4))).all(axis=1)
      for left, up, right, down in hidden:
        good &= ~((there[:, 0] > left / k) & (there[:, 0] < right / k) & (there[:, 1] > up / k) & (there[:, 1] < down / k))
      first = 0
      for taken in self._taken:
        part = slice(first, first + len(taken.now))
        first += len(taken.now)
        taken.now, taken.toward = there[part][good[part]], taken.toward[good[part]]
    if points and float(np.hypot(*(self._camera() - self._last))) < STEP:
      return
    kept = []
    for taken in self._taken:
      gone = float(np.hypot(*(self._camera() - taken.place)))
      if len(taken.now) >= FEWEST and gone < FURTHEST and self.clock - taken.since < LONGEST:
        if gone > 0.4:
          self._compare(taken, camera)
        kept.append(taken)
    self._taken = kept
    self._forget()
    self._fit()
    self._take_up(camera, hidden)

  def _take_up(self, camera, hidden) -> None:
    self._last, k, small = self._camera(), self._factor, self._small
    held = sum(len(taken.now) for taken in self._taken)
    if held > POINTS - FEWEST:
      return
    tall, wide = small.shape
    mask = np.zeros_like(small)
    horizon = float(camera.project(1e4, 0.0)[1]) / k
    top, bottom = int(np.clip(horizon - 0.16 * tall, 0, tall)), int(np.clip(float(camera.project(3.2, 0.0)[1]) / k, 0, tall))
    mask[top:bottom, 6:wide - 6] = 255
    for left, up, right, down in hidden:
      mask[max(int(up / k) - 2, 0):max(int(down / k) + 3, 0), max(int(left / k) - 2, 0):max(int(right / k) + 3, 0)] = 0
    for taken in self._taken:
      for x, y in taken.now.astype(int).tolist():
        mask[max(y - APART, 0):y + APART, max(x - APART, 0):x + APART] = 0
    found = cv2.goodFeaturesToTrack(small, POINTS - held, 0.012, APART, mask=mask, blockSize=5)
    if found is not None and len(found) >= FEWEST:
      now = found[:, 0].astype(np.float32)
      self._taken.append(_Taken(self._camera(), self._rays(camera, now), now, self.clock))

  def _rays(self, camera, points: np.ndarray) -> np.ndarray:
    return rays(camera, (points + 0.5) * self._factor - 0.5) @ _turned(self.heading).T

  def _compare(self, taken: _Taken, camera) -> None:
    before, shift = taken.place, np.append(self._camera() - taken.place, 0.0)
    second = straighten(taken.toward, self._rays(camera, taken.now), shift)
    points, miss, angle = places(taken.toward, second, shift)
    unsure = PIXEL * self._factor * math.sqrt(2) / camera.focal / np.maximum(angle, 1e-6)  # share of the distance
    far = np.hypot(points[:, 0], points[:, 1])
    good = (miss < 0.012) & (unsure < ROUGH) & (far > 1.5) & (far < REACH)
    height = points[:, 2] + camera.up
    above = height - 1.5 * unsure * np.abs(points[:, 2])  # surely higher than this
    stands = good & (above > CURB) & (height < HEAD)
    seen: set[tuple[int, int]] = set()
    for (x, y, _), up, reach, solid in zip(points[good].tolist(), height[good].tolist(), far[good].tolist(), stands[good].tolist(), strict=True):
      # On the way there nothing stood as high as the line of sight passes.
      for step in np.arange(1.0, reach - 1.2 - 0.15 * reach, CELL).tolist():
        if camera.up + (up - camera.up) * step / reach < 1.5:
          cell = math.floor((before[0] + x * step / reach) / CELL), math.floor((before[1] + y * step / reach) / CELL)
          if cell in self.cells and cell not in seen:
            seen.add(cell)
            self.cells[cell][0] -= 1.0
      if solid:
        x, y = before[0] + x, before[1] + y
        found = self.cells.setdefault((math.floor(x / CELL), math.floor(y / CELL)), [0.0, 0.0, x, y])
        found[0], found[1] = min(found[0] + 1, MOST), self.clock
        found[2] += (x - found[2]) / max(found[0], 1.0)
        found[3] += (y - found[3]) / max(found[0], 1.0)
    # What is known well makes room for others.
    keep = ~(good & (unsure < EXACT)) & (miss < 0.05)
    taken.now, taken.toward = taken.now[keep], taken.toward[keep]

  def _forget(self) -> None:
    c, s = math.cos(self.heading), math.sin(self.heading)
    x, y = self._camera()
    self.cells = {cell: found for cell, found in self.cells.items() if found[0] > 0 and self.clock - found[1] < FORGET and
                  (found[2] - x) * c + (found[3] - y) * s > -PASSED}

  def _fit(self) -> None:
    """Walls through what was found. A lone find counts for nothing: walls have neighbors."""
    kept = []
    for (i, j), found in self.cells.items():
      if sum(self.cells[i + a, j + b][0] for a in (-1, 0, 1) for b in (-1, 0, 1) if (i + a, j + b) in self.cells) >= SURE:
        kept.append((found[2], found[3], found[0]))
    self._walls = straight(np.array(kept)) if len(kept) >= 4 else []

  def report(self) -> list[list[float]]:
    """The walls seen from the camera, each from and to, m ahead and to the left."""
    turn, here = _turned(self.heading)[:2, :2], self._camera()
    return [[round(float(value), 2) for value in (*((a - here) @ turn), *((b - here) @ turn))] for a, b in self._walls]


def straight(points: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
  """The straight pieces, from and to, that ``points`` (n, 3), x, y and weight, lie on. The strongest gives the direction of a building."""
  found: list[tuple[np.ndarray, np.ndarray]] = []
  main = None
  at, weight = points[:, :2], points[:, 2]
  for _ in range(SEGMENTS):
    if len(at) < 4:
      break
    i, j = np.triu_indices(len(at), 1)
    if len(i) > 500:
      pick = np.linspace(0, len(i) - 1, 500).astype(int)
      i, j = i[pick], j[pick]
    way = at[j] - at[i]
    long = np.hypot(*way.T)
    far = (long > 1.2) & (long < 9.0)
    i, way = i[far], way[far] / long[far, None]
    if main is not None:
      # First as the building stands; what does not, comes after that.
      angle = (np.arctan2(way[:, 1], way[:, 0]) - main + math.pi / 4) % (math.pi / 2) - math.pi / 4
      close = np.abs(angle) < SQUARE
      c, s = np.cos(-angle * close), np.sin(-angle * close)
      way = np.column_stack((c * way[:, 0] - s * way[:, 1], s * way[:, 0] + c * way[:, 1]))
    if not len(i):
      break
    off = np.abs((at[None, :, 0] - at[i, None, 0]) * way[:, None, 1] - (at[None, :, 1] - at[i, None, 1]) * way[:, None, 0])
    votes = ((off < THICK) * weight).sum(axis=1)
    best = None
    for number in np.argsort(-votes)[:8].tolist():
      near = np.flatnonzero(off[number] < THICK)
      along = at[near] @ way[number]
      order = np.argsort(along)
      for part in np.split(order, np.flatnonzero(np.diff(along[order]) > GAP) + 1):
        size = float(along[part[-1]] - along[part[0]])
        worth = float(weight[near[part]].sum())
        # A wall is found all along; a heap of finds is a car or a bush.
        if len(part) >= 4 and size > LONG and len(part) > 0.7 * size and (best is None or worth > best[0]):
          best = worth, near[part], way[number]
    if best is None:
      break
    _, mine, way = best
    middle = np.average(at[mine], axis=0, weights=weight[mine])
    if main is None:
      _, _, axes = np.linalg.svd((at[mine] - middle) * np.sqrt(weight[mine])[:, None])
      way = axes[0]
      main = math.atan2(way[1], way[0])
    along = (at[mine] - middle) @ way
    a, b = middle + way * along.min(), middle + way * along.max()
    found.append((a, b))
    # What lies next to it is the same wall, seen less exactly.
    where = (at - middle) @ way
    beside = np.abs((at - middle) @ np.array((-way[1], way[0]))) < 3.4 * THICK
    left = ~(beside & (where > along.min() - 0.8) & (where < along.max() + 0.8))
    at, weight = at[left], weight[left]
  return found
