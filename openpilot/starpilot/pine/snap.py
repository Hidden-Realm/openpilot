"""Where a vehicle belongs on the road, for one that was seen about there.

One camera says how far to the side a car is within half a meter near us and a meter or two farther on, and that
is enough to put it on a line, half in the next lane or across a curb, where no car drives. The road is known much
better: from the lines the driving model and the paint reader see, and from the map beyond them. So a vehicle that moves
along the road is drawn in the lane it was seen in, on the side its traffic uses; one that stands is turned the
way its road, side street or driveway runs. A place that no error explains is left alone: a car that
really is on our side of the yellow line is drawn there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np

LANE = 3.6
UNSURE = (0.7, 0.03, 1.6)  # m sideways a place may be wrong by: beside us, more per meter away, at most
HOLDS = 0.7  # m nearer another lane has to be than the one a vehicle was in, to change over
STRAYS = 0.18, 0.3  # of its distance from the middle of its lane a vehicle keeps, and m at most
ALONG = math.radians(38)  # from the road's direction: that way or the other, and not across
CURB = 2.7  # m from the road's edge within which a vehicle that stands is parked there
CLEAR = 0.2  # m between it and the nearest line
BESIDE = 2.5  # m beyond the road's edge that still belong to it
SMALL_HALF = 3.0  # m, half of a road that is too narrow for two lanes


def turned(angle: float) -> float:
  return (angle + math.pi) % (2 * math.pi) - math.pi


def unsure(x: float, y: float) -> float:
  return min(UNSURE[0] + UNSURE[1] * math.hypot(x, y), UNSURE[2])


@dataclass
class Behind:
  """The same road where the car has come from, as it was seen then."""
  places: np.ndarray  # (lines, points) m ahead, so below zero, falling
  sides: np.ndarray  # (lines, points) m to the left
  known: np.ndarray  # (lines, points) how clearly each was seen, 0 to 1
  rows: list[int]  # which of these are the road's ``lines``, in the same order
  yellow: int | None

  @property
  def end(self) -> float:
    return float(self.places[0, -1])

  def at(self, row: int, x: float) -> float | None:
    """How far to the left a line is there, or None where it was not seen."""
    if row > 1 and np.interp(-x, -self.places[row], self.known[row]) < 0.3:
      return None
    return float(np.interp(-x, -self.places[row], self.sides[row]))

  def heading(self, x: float) -> float:
    """By the lines, which run as the road does; its sides may only get wider there."""
    first, last = min(x + 5.0, 0.0), max(x - 5.0, self.end)
    steps = [(one, other) for row in self.rows if (one := self.at(row, first)) is not None and (other := self.at(row, last)) is not None]
    if not steps:
      steps = [(self.at(row, first) or 0.0, self.at(row, last) or 0.0) for row in (0, 1)]
    return math.atan2(sum(one - other for one, other in steps) / len(steps), max(first - last, 1.0))


@dataclass
class Road:
  """Our own road as it is seen now, in functions of the distance ahead."""
  lines: list[np.ndarray]  # every line that is clearly seen, at ``places``
  yellow: np.ndarray | None  # the one between us and oncoming traffic
  left: np.ndarray  # its edges
  right: np.ndarray
  sure: tuple[bool, bool]  # whether those are seen
  heading: Callable[[float], float]
  places: np.ndarray
  end: float  # m ahead up to which any of this holds
  shared: tuple[np.ndarray, np.ndarray] | None = None  # both sides of a lane that both directions turn from
  behind: Behind | None = None


@dataclass
class Fit:
  y: float
  yaw: float
  x: float
  lane: float | None = None  # the middle of the lane it is in, if it is in one
  bend: float = 0.0  # 1 / m, how the road turns to the left there for whoever drives the way it points


def _split(lines: list[float]) -> list[float]:
  """The middles of the lanes between lines, from left to right; a wide gap has a line in it that is not seen."""
  middles = []
  for a, b in zip(lines, lines[1:], strict=False):
    count = round((a - b) / LANE) if a - b >= 2.3 else 0
    middles += [a + (b - a) * (index + 0.5) / count for index in range(min(count, 5))]
  return middles


def on_road(road: Road, x: float, y: float, yaw: float, moving: bool, half: float, was: float | None) -> Fit | None:
  """On our own road. ``was`` is the lane it was in before."""
  past = road.behind if road.behind is not None and x < -3.0 else None
  if not (-25.0 if past is None else past.end) < x < road.end:
    return None
  ahead = max(x, 0.0)

  def at(line: np.ndarray) -> float:
    return float(np.interp(ahead, road.places, line))
  left, right = (at(road.left), at(road.right)) if past is None else (past.at(0, x), past.at(1, x))
  if not right - BESIDE < y < left + BESIDE:
    return None
  heading = road.heading(ahead) if past is None else past.heading(x)
  bend = (road.heading(ahead + 6.0) - road.heading(ahead)) / 6.0 if past is None else (past.heading(x + 3.0) - past.heading(x - 3.0)) / 6.0
  off = turned(yaw - heading)
  theirs = abs(off) > math.pi / 2
  if abs(off if not theirs else turned(off + math.pi)) > ALONG:
    return None
  way, bend = (turned(heading + math.pi), -bend) if theirs else (heading, bend)
  error = unsure(x, y)
  lines = sorted((at(line) for line in road.lines) if past is None else (side for row in past.rows if (side := past.at(row, x)) is not None), reverse=True)
  if not moving and (y > left - CURB or y < right + CURB):
    # Parked at the side: out of the lane it would reach into, and no farther.
    sign = 1.0 if y > (left + right) / 2 else -1.0
    inner = max((line * sign for line in lines if line * sign < y * sign + half), default=None)
    if inner is not None and 0 < (need := inner + half + CLEAR - y * sign) < error and inner + 2 * half < max(left * sign, right * sign) + 1.5:
      y += need * sign
    return Fit(y, way, x, None, bend)
  yellow = None if road.yellow is None else at(road.yellow) if past is None else None if past.yellow is None else past.at(past.yellow, x)
  edges = [value for value, sure in ((left, road.sure[0]), (right, road.sure[1])) if sure]
  known = sorted({round(value, 2) for value in lines + [edge for edge in edges if all(abs(edge - line) > 2.3 for line in lines)]}, reverse=True)
  if not known:
    return Fit(y, way, x, None, bend)
  # Beyond the last line there may be another lane.
  middles = [known[0] + LANE / 2, *_split(known), known[-1] - LANE / 2]
  if yellow is not None:
    middles = [middle for middle in middles if (middle > yellow) == theirs]
    if theirs:
      middles += [yellow + LANE * (index + 0.5) for index in range(2) if all(abs(yellow + LANE * (index + 0.5) - middle) > 1.8 for middle in middles)]
      if y < yellow + half - error:
        return Fit(y, way, x, None, bend)  # truly on our side
  if road.shared is not None and past is None:
    one, other = at(road.shared[0]), at(road.shared[1])
    middles = [middle for middle in middles if not other < middle < one] + [(one + other) / 2]
  if not middles:
    return Fit(y, way, x, None, bend)
  middle = min(middles, key=lambda middle: abs(middle - y) - (HOLDS if was is not None and abs(middle - was) < 1.2 else 0.0))
  off = y - middle
  if abs(off) > LANE / 2 + error:
    return Fit(y, way, x, None, bend)
  return Fit(middle + min(max(off * STRAYS[0], -STRAYS[1]), STRAYS[1]), way, x, middle, bend)


@dataclass
class Streets:
  """The other roads of the map around us, piece by piece, where the car is the origin."""
  starts: np.ndarray  # (n, 2)
  ways: np.ndarray  # (n, 2), of length one
  lengths: np.ndarray
  halves: np.ndarray
  one_way: np.ndarray  # bool

  def fit(self, x: float, y: float, yaw: float, moving: bool, half: float) -> Fit | None:
    """On a side street, in a driveway or on the far side of a divided road."""
    if not len(self.starts):
      return None
    dx, dy = x - self.starts[:, 0], y - self.starts[:, 1]
    along = np.clip(dx * self.ways[:, 0] + dy * self.ways[:, 1], 0.0, self.lengths)
    apart = np.hypot(dx - along * self.ways[:, 0], dy - along * self.ways[:, 1])
    same = self.ways @ (math.cos(yaw), math.sin(yaw))
    apart = np.where(abs(same) > math.cos(ALONG), apart - self.halves, np.inf)  # at a crossing, the one it points along
    best = int(apart.argmin())
    width = float(self.halves[best])
    if apart[best] > BESIDE:
      return None
    way = turned(math.atan2(float(self.ways[best, 1]), float(self.ways[best, 0])) + (math.pi if same[best] < 0 else 0.0))
    # To the left of the road's middle, looking the way the vehicle does.
    c, s = math.cos(way), math.sin(way)
    px, py = (float(value) for value in self.starts[best] + along[best] * self.ways[best])
    aside = c * (y - py) - s * (x - px)
    goal, error = aside, unsure(x, y)
    if width < SMALL_HALF:
      goal = aside if abs(aside) > error + 0.5 else aside * 0.3
    elif self.one_way[best]:
      goal = min(max(aside, half - width), width - half)
    elif moving:
      lanes = max(round(width / LANE), 1)
      middles = [-(index + 0.5) * min(width / lanes, LANE + 0.4) for index in range(lanes)]
      goal = min(middles, key=lambda middle: abs(middle - aside))
    else:
      goal = min(max(aside, half - width), width - half)
    if abs(goal - aside) > error + 1.0:
      goal = aside
    return Fit(y + c * (goal - aside), way, x - s * (goal - aside), None)
