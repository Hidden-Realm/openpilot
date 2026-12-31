"""What has been drawn of the road stays where it is while the driving model looks for the next one.

In a turn or a lane change the model loses the lines for a second or two, and with them the view would lose
the road. So the last good picture of the road is kept on the ground, and the car drives on over it and
away from it. What is seen again is drawn on top, and takes the place of the same line as it was remembered;
the old road goes once the car has left it behind.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from openpilot.starpilot.pine.mapped import Triangles
from openpilot.starpilot.pine.scene import (COLUMNS, OURS, ROW_EDGES, ROW_EDGES_BEHIND, ROW_LANES, ROW_LANES_BEHIND, ROW_MEDIAN,
                                                  ROW_MEDIAN_BEHIND, ROW_ROAD, STRIP_VALUES, MapScene, fresh)

LOOK_AGAIN = 0.35  # s between two pictures that may be kept
RECENT = 5  # how many of them the best is chosen from
WORTH = 0.9  # how much of a road there must be to see for it to be kept
LOST = 0.6  # share of that below which the road is losing its lines
LEFT = math.radians(14)  # the car has turned away from it
SAME = math.radians(9)  # still the same road
FAR, OLD = 55.0, 45.0  # m from it and s after which it is forgotten
MOST = 3
BETTER, NEAR = 0.3, 25.0  # a kept picture that is worth this much more stays for so many meters
ROWS = (ROW_ROAD, ROW_MEDIAN, *range(ROW_EDGES.start, ROW_EDGES.stop), *range(ROW_LANES.start, ROW_LANES.stop))
SURFACES = 1  # of these rows; the others are paint
PAINT_ROWS = list(ROWS[SURFACES:])
BEHIND_ROWS = [ROW_MEDIAN_BEHIND, *range(ROW_EDGES_BEHIND.start, ROW_EDGES_BEHIND.stop), *range(ROW_LANES_BEHIND.start, ROW_LANES_BEHIND.stop)]
CLEAR = 0.45, 0.36  # how clearly a line must be seen to take the place of the remembered one, and below what that one comes back
OUTDO = 3.0  # how much sooner the other one is left out than the remembered one is all there
TWICE_BEHIND = 0.05, 0.10  # how clearly the road we drove shows a line, on average, for the remembered one to begin to go, and how much more to be gone
YIELDS = 0.03  # s
ONE_LINE = 1.5  # m apart, a line that is seen and one that is remembered are the same
OTHER_WAY = 3.5, math.radians(40)  # m beside the road that is seen now, and the largest turn away from it, at which it is that road, drawn wrongly
LOOKED_AT = slice(0, 30, 2)  # points along a remembered line where that is checked


@dataclass
class Look:
  """The road ahead as it was drawn, and where the car was then."""
  strips: np.ndarray
  place: tuple[float, float, float]
  worth: float
  at: float


@dataclass
class Kept:
  look: Look
  scene: MapScene
  line: np.ndarray  # points along the road, to tell how far away it is
  since: float
  going: bool = False
  replaced: bool = False
  fade: float = 1.0
  paint: float = 0.0  # how much of its paint is drawn on top of the road that is seen now
  rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 2)))  # points of each painted line
  alpha: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # how clearly they were seen there
  clear: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # which of them are seen clearly now
  shown: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # how much each of them is not seen now, ahead and behind us


@dataclass
class Memory:
  kept: list[Kept] = field(default_factory=list)
  _looks: deque = field(default_factory=lambda: deque(maxlen=RECENT))
  _clock: float = 0.0
  _poor: float = 0.0

  def update(self, strips: np.ndarray, worth: float, place: tuple[float, float, float], dt: float, jumped: bool = False,
             closed=None) -> None:
    """``strips`` is the road as drawn now and ``worth`` how much of it is seen; ``place`` is x, y and heading of the car on the ground.
    ``closed(x, y)`` tells whether there is a wall across a road along these points."""
    self._clock += dt
    best = max(self._looks, key=lambda look: look.worth - 0.06 * (self._clock - look.at), default=None)
    if best is not None and best.worth >= WORTH:
      self._poor = self._poor + dt if worth < LOST * best.worth else 0.0
      turned = abs(_turned(place[2] - best.place[2]))
      if self._poor > 0.08 or turned > LEFT or jumped:
        self._keep(best)
        self._looks.clear()
        self._poor = 0.0
    if worth >= WORTH and (not self._looks or self._clock - self._looks[-1].at >= LOOK_AGAIN):
      self._looks.append(Look(strips[list(ROWS)].copy(), place, worth, self._clock))
    for item in self.kept:
      self._follow(item, worth, place, dt)
      if worth >= WORTH * LOST and self._branches(item, strips[ROW_ROAD]):
        item.replaced = True
      if closed is not None and len(item.line):
        c, s, x, y = item.scene.place
        item.replaced = item.replaced or closed(c * item.line[:, 0] - s * item.line[:, 1] + x, s * item.line[:, 0] + c * item.line[:, 1] + y)
      self._yield(item, strips, dt)
    self.kept = [item for item in self.kept if item.fade > 0.02]

  def _keep(self, look: Look) -> None:
    if any(not item.going and not item.replaced and item.look.worth > look.worth + BETTER and abs(_turned(item.look.place[2] - look.place[2])) < SAME and
           math.dist(item.look.place[:2], look.place[:2]) < NEAR for item in self.kept):
      return  # what is kept of this road already is clearer
    for item in self.kept:
      # The same road seen again from farther along replaces what was kept of it.
      item.replaced = item.replaced or abs(_turned(item.look.place[2] - look.place[2])) < SAME
    self.kept = self.kept[-(MOST - 1):]
    road = look.strips[0]
    line = (road[::4, 0, :2] + road[::4, 1, :2])[road[::4, 0, 6] > 0.1] / 2
    triangles, shown = _triangles(look.strips)
    lines = look.strips[[row for row in shown if row >= SURFACES]][:, LOOKED_AT]
    self.kept.append(Kept(look, MapScene(triangles, fresh()), line, self._clock, paint=1.0, rows=lines[..., :2].mean(axis=2),
                          alpha=lines[:, :, 0, 6].copy(), clear=np.ones(len(lines), bool), shown=np.zeros((len(lines), 2))))

  @staticmethod
  def _branches(item: Kept, road: np.ndarray) -> bool:
    """Whether it would seem to lead off the road that is seen now, by an angle no street has. Then the model was wrong about how the road
    goes on, before or now, and the newer look is the better one."""
    if len(item.line) < 3:
      return False
    c, s, x, y = item.scene.place
    if abs(math.atan2(s, c)) > OTHER_WAY[1]:
      return False  # a street we turned off from
    ahead, left = c * item.line[:, 0] - s * item.line[:, 1] + x, s * item.line[:, 0] + c * item.line[:, 1] + y
    there = (ahead > 4.0) & (ahead < 45.0)
    seen = road[:, 0, 6] > 0.3
    if there.sum() < 2 or seen.sum() < 3:
      return False
    middle = np.interp(ahead[there], road[seen, :, 0].mean(axis=1), road[seen, :, 1].mean(axis=1))
    return bool(abs(left[there] - middle).max() > OTHER_WAY[0] + abs(road[0, 0, 1] - road[0, 1, 1]) / 8)

  def glide(self, place: tuple[float, float, float]) -> None:
    for item in self.kept:
      self._place(item, place)

  @staticmethod
  def _place(item: Kept, place: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, heading = item.look.place
    way = place[2] - heading
    c, s = math.cos(heading), math.sin(heading)
    dx, dy = place[0] - x, place[1] - y
    ahead, left = c * dx + s * dy, c * dy - s * dx  # the car, seen from where it was
    c, s = math.cos(way), math.sin(way)
    item.scene.place = c, -s, -(c * ahead + s * left), s * ahead - c * left
    return ahead, left, way

  def _follow(self, item: Kept, worth: float, place: tuple[float, float, float], dt: float) -> None:
    ahead, left, way = self._place(item, place)
    away = np.hypot(item.line[:, 0] - ahead, item.line[:, 1] - left).min() if len(item.line) else FAR + 1
    again = min(worth / max(item.look.worth, WORTH), 1.0)
    if away > FAR or self._clock - item.since > OLD or again > 0.8 and abs(_turned(way)) < SAME and self._clock - item.since > 0.6:
      item.going = True
    item.fade += (float(not (item.going or item.replaced)) - item.fade) * (1 - math.exp(-dt / (0.1 if item.replaced else 0.5)))
    item.paint += (1.0 - np.clip((again - 0.60) / 0.3, 0, 1) - item.paint) * (1 - math.exp(-dt / 0.2))
    item.scene.alpha = item.fade

  @staticmethod
  def _yield(item: Kept, strips: np.ndarray, dt: float) -> None:
    """A line is never drawn twice, a little beside where it was remembered. Ahead, the remembered one stays, and the other is left
    out, until that is seen clearly. Behind us the road that we drove goes first."""
    if not len(item.rows):
      return
    c, s, x, y = item.scene.place
    ahead = c * item.rows[..., 0] - s * item.rows[..., 1] + x
    left = s * item.rows[..., 0] + c * item.rows[..., 1] + y
    goal = np.ones(item.shown.shape)
    part = 1 - math.exp(-dt / YIELDS)
    drawn_now = [(row, strips[row, :, :, :2].mean(axis=1), strips[row, :, 0, 6]) for row in (*PAINT_ROWS, *BEHIND_ROWS)]
    for half, (rows, there) in enumerate(((PAINT_ROWS, (ahead > 0.0) & (ahead < 45.0)), (BEHIND_ROWS, (ahead <= 0.0) & (ahead > -25.0)))):
      if not there.any():
        continue
      twice = np.zeros(ahead.shape)
      same: list[tuple[int, int]] = []
      for row, line, alpha in drawn_now:
        if row not in rows or alpha[:20].max() <= 0.05:
          continue
        along = abs(line[:, 0])  # both begin at the car
        beside = there & (abs(np.interp(abs(ahead), along, line[:, 1]) - left) < ONE_LINE)
        twice = np.maximum(twice, beside * np.interp(abs(ahead), along, alpha))
        if half == 0:
          same += [(number, row) for number in np.flatnonzero(beside.any(axis=1)).tolist()]
      if half:
        goal[:, 1] = 1.0 - np.clip((twice.sum(axis=1) / np.maximum(there.sum(axis=1), 1) - TWICE_BEHIND[0]) / TWICE_BEHIND[1], 0, 1)
        continue
      item.clear = twice.max(axis=1) > np.where(item.clear, CLEAR[1], CLEAR[0])
      goal[:, 0] = ~item.clear
      item.shown[:, 0] = goal[:, 0]  # at once: they are nearly in the same place
      for number, row in same:
        kept = np.minimum(OUTDO * item.shown[number, 0] * item.fade * item.paint * item.alpha[number], 1.0)
        order = np.argsort(ahead[number])
        strips[row, :, :, 6] *= 1.0 - np.interp(strips[row, :, :, 0].mean(axis=1), ahead[number][order], kept[order], left=0.0, right=0.0)[:, None]
    item.shown[:, 1] += (goal[:, 1] - item.shown[:, 1]) * part


def _turned(angle: float) -> float:
  return (angle + math.pi) % (2 * math.pi) - math.pi


def _triangles(strips: np.ndarray) -> tuple[Triangles, list[int]]:
  """The rows that show anything, as one set of triangles, the road first and its paint from ``over`` on; and which they are."""
  shown = [row for row in range(len(strips)) if strips[row, :, 0, 6].max() > 0.02]
  vertices = strips[shown].astype(np.float32)
  vertices[sum(row < SURFACES for row in shown):, ..., 5] += OURS  # its halves are drawn apart
  vertices = vertices.reshape(-1, STRIP_VALUES)
  first = np.arange(COLUMNS - 1) * 2
  strip = np.stack((first, first + 2, first + 1, first + 1, first + 2, first + 3), axis=1).reshape(-1)
  indices = (strip[None] + np.arange(len(shown))[:, None] * COLUMNS * 2).reshape(-1).astype(np.uint16)
  return Triangles(vertices, indices, len(strip) * sum(row < SURFACES for row in shown)), shown
