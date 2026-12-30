"""How each lane line is painted, as the camera reader saw it, and where its dashes are right now."""

from __future__ import annotations

import math

import numpy as np

from openpilot.starpilot.pine.scene import DASHED, DOUBLE, LANES, LEFT_DASHED, MEDIAN, PAINT, RIGHT_DASHED, SOLID, TURN, YELLOW

PERIOD = 12.0  # m between dashes in the shader's own measure
DASH_MIDDLE = 2.25  # where in that measure the middle of a dash is
# The order of the lines from left to right.
ORDER = (5, 4, 0, 1, 2, 3, 6, 7)
WIDE = (1.6, 6.2)  # m between two yellow lines that have a turn lane or a median between them
SURE_AFTER = 1.2  # s two lines must look like the sides of a turn lane or a median
DRIVEN = 20.0  # s after a vehicle drove between two lines in which that is no median
TAKEN_BACK = 30  # frames in a row that must say otherwise before a line thought to be dashed is solid, or the reverse
FORGET = 4.0  # s without a report before the paint is unknown again


class Markings:
  """For the model's lines 0-3, and the further ones: 4 and 5 to the left, 6 and 7 to the right, each counted outward."""

  def __init__(self):
    self.style: list[int | None] = [None] * LANES
    self.scale = np.ones(LANES)  # the shader's meters per real one
    self.clock = np.zeros(LANES)  # the shader's position along the road, beside the car
    self.base = [0, 1, 2, 3, 0, 0, 3, 3]
    self.offset = np.zeros(LANES)
    self.fade = np.zeros(LANES)  # further lines only
    self._goal = np.zeros(LANES)
    self._there = [True] * 4 + [False] * 4
    self.age = 1e3
    self.between: tuple[int, int, int] | None = None  # left line, right line and kind of the area between two yellow lines
    self.between_fade = 0.0
    self._between_for = 0.0
    self._driven: dict[int, float] = {}  # left line of a pair that a vehicle drove between, and s until that is forgotten
    self._dashed: list[bool | None] = [None, None]  # the two lines of our own lane, as guessed from what lies beyond them
    self._otherwise = [0, 0]

  def renumber(self, shift: int) -> None:
    """A lane change: line n of the model is now what n - shift was."""
    old = self.style[:4], self.scale[:4].copy(), self.clock[:4].copy()
    for number in range(4):
      came = number - shift
      known = 0 <= came < 4
      self.style[number] = old[0][came] if known else None
      self.scale[number], self.clock[number] = (old[1][came], old[2][came]) if known else (1.0, old[2][number])
    self._there[4:] = [False] * 4
    self.fade[4:] = 0.0
    self.between, self.between_fade, self._between_for = None, 0.0, 0.0
    self._driven.clear()

  def report(self, lines: list, moved: float) -> None:
    """``moved`` is how far the car has driven since the picture was taken."""
    self.age = 0.0
    beyond: dict[int, list] = {4: [], 6: []}
    for number, offset, style, period, middle in lines:
      if abs(offset) < 0.9:
        self._paint(number, style, period, middle - moved)
      else:
        beyond[4 if offset > 0 else 6].append((abs(offset), number, offset, style, period, middle - moved))
    self._there[4:] = [False] * 4
    for first, found in beyond.items():
      for row, (_, number, offset, style, period, middle) in enumerate(sorted(found)[:2], first):
        if self.base[row] != number or abs(self.offset[row] - offset) > 1.3 or self.fade[row] < 0.02:
          self.base[row], self.offset[row] = number, offset
        self._goal[row], self._there[row] = offset, True
        if first == 4 and style is not None and style & YELLOW and not style & DOUBLE and self.style[1] is not None and not self.style[1] & YELLOW:
          # Beyond a white line of our own direction it is where the road ends or oncoming traffic begins: nobody crosses it,
          # and what looks like gaps from two lanes away is wear.
          style &= ~(LEFT_DASHED | RIGHT_DASHED)
        self._paint(row, style, period, middle)

  def _paint(self, row: int, style: int | None, period: float, middle: float) -> None:
    self.style[row] = style
    if style is None or not style & (LEFT_DASHED | RIGHT_DASHED):
      return
    before = self.scale[row]
    self.scale[row] = PERIOD / max(period, 3.0)
    # Turn the clock to the measured dash the short way round, all at once only when the spacing was wrong too.
    error = (DASH_MIDDLE - middle * self.scale[row] - self.clock[row] + PERIOD / 2) % PERIOD - PERIOD / 2
    self.clock[row] += error * (0.35 if abs(before / self.scale[row] - 1) < 0.08 else 1.0)

  def move(self, meters: float, dt: float) -> None:
    self.clock += self.scale * meters
    self.age += dt
    if self.age > FORGET:
      self.style = [None] * LANES
      self._there[4:] = [False] * 4
    part = 1 - math.exp(-dt / 0.35)
    self.offset += (self._goal - self.offset) * part
    self.fade[4:] += (np.array(self._there[4:], np.float64) - self.fade[4:]) * part

  def places(self, lanes: np.ndarray) -> np.ndarray:
    """The further lines beside the model line each is counted from: (4, COLUMNS)."""
    return lanes[self.base[4:]] + self.offset[4:, None]

  def kinds(self, seen: np.ndarray) -> np.ndarray:
    """The strip kind of every line. One whose paint is not known is dashed when there is another beyond it."""
    for side, (own, beyond) in enumerate(((1, 0), (2, 3))):
      dashed = bool(seen[beyond] > 0.5)
      if self._dashed[side] is None:
        self._dashed[side] = dashed
      # The outer lines fade first in a lane change, which says nothing about ours.
      self._otherwise[side] = self._otherwise[side] + 1 if dashed != self._dashed[side] and seen[own] > 0.6 else 0
      if self._otherwise[side] > TAKEN_BACK:
        self._dashed[side] = dashed
    guess = (SOLID, *(DASHED if dashed else SOLID for dashed in self._dashed), SOLID) + (SOLID,) * 4
    return np.array([guess[row] if style is None else PAINT + style for row, style in enumerate(self.style)], np.float64)

  def find_between(self, beside: np.ndarray, shown: np.ndarray, dt: float, traffic=()) -> None:
    """Two neighboring yellow lines have a turn lane between them when they are dashed on the inside, and a painted median when both
    are double and solid. Two single ones may as well be the edges of two roads, or white ones in yellow light: nothing is drawn then.
    ``traffic`` is how far to the left vehicles drive near us."""
    found = None
    self._driven = {row: left - dt for row, left in self._driven.items() if left > dt}
    order = [row for row in ORDER if shown[row] > 0.3]
    for left, right in zip(order, order[1:], strict=False):
      one, two = self.style[left], self.style[right]
      if one is None or two is None or not one & two & YELLOW or not WIDE[0] < beside[left] - beside[right] < WIDE[1]:
        continue
      if any(beside[right] + 0.5 < y < beside[left] - 0.5 for y in traffic):
        self._driven[left] = DRIVEN
      if one & RIGHT_DASHED or two & LEFT_DASHED:
        kind = TURN
      elif one & two & DOUBLE and (left, right) != (1, 2) and left not in self._driven:  # nobody drives on a median, and we do not either
        kind = MEDIAN
      else:
        continue
      found = left, right, kind
      if one & two & DOUBLE:
        break
    if found is not None and (self.between is None or self.between_fade < 0.05 or self.between[:2] == found[:2]):
      self.between = found
    self._between_for = self._between_for + dt if found is not None and self.between == found else 0.0
    same = self._between_for > SURE_AFTER
    self.between_fade += (float(same) - self.between_fade) * (1 - math.exp(-dt / 0.4))
