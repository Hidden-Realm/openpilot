"""Reads the paint of lane lines: white or yellow, solid or dashed, single or double, and lines further out.

The driving model says where four lane lines are but not what they look like, and nothing about lanes
beyond the next one. This looks at the picture only along those lines and where another line could be.

What is seen is kept on a ``Tape``: one strip per line, fixed to the road, so a dash pattern is judged
over tens of meters and not from one picture. A line the camera cannot see clearly has no style, and
is then drawn the way it was before.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

STEP = 0.5  # m between looks along the road
AHEAD = np.arange(6.0, 46.0, STEP)
ACROSS = np.arange(-0.80, 0.801, 0.05)  # m from where the line should be
TAPE = 200  # looks kept per line: 100 m
PERIODS = np.arange(5.5, 17.0, 0.3)  # m from one dash to the next
WAVES = np.exp(-2j * np.pi * np.arange(TAPE)[None] * STEP / PERIODS[:, None]).astype(np.complex64)
JUDGED = (-30.0, 34.0)  # m from the car, the stretch a style is judged on
KNOWN = 26.0  # m of that must have been seen
LANE = (2.6, 4.5)  # m between two lines of one lane
FURTHER = np.arange(1.6, 9.51, 0.1)  # m beyond the outermost line the model is sure of
SURE = 0.30  # model probability of a line that others may be counted from
CONFIRM = 14.0  # m the car must drive past a further line before it is believed
FADES = 40.0  # m after the last look at a line at which its paint is no longer known
LASTS = 15.0  # m another style must be seen for before a line gets it
BROAD = 0.5  # m, wider than two lines side by side
CONTRAST = 7.0  # brightness steps a line must stand out by
# How yellow paint is, against the road next to it, set by 2100 painted lines in comma's public pictures: white lies around 0, yellow from 0.3 up.
TINT = 0.25  # how much of the road's own color white paint shares: more would be noise in the dark, less mistakes dusk and street lamps for paint
HUE, HUE_RIGHT = 0.22, 0.36  # to the right of us yellow is rare, so it must be clearer: one line in fifty there is
HUE_SLACK = 0.05  # a line keeps its color within this of the limit
HUE_LOOKS = 6.0  # looks that count, about; the last ones the most
HUE_LEAST = 45.0  # brightness steps, summed over looks, before a color is believed: near black there are too few of them to tell

# Style bits
LEFT_DASHED, RIGHT_DASHED, DOUBLE, YELLOW = 1, 2, 4, 8


@dataclass
class Picture:
  """One camera picture: brightness, and color at half the size (as a video frame stores it)."""
  y: np.ndarray
  uv: np.ndarray  # (height / 2, width / 2, 2)
  camera: object  # view_from.Camera


@dataclass
class Tape:
  """What was seen of one line, by place on the road. Column 0 is the paint's left half, 1 its right half."""
  start: int = 0
  seen: np.ndarray = field(default_factory=lambda: np.zeros(TAPE, np.float32))
  paint: np.ndarray = field(default_factory=lambda: np.zeros((TAPE, 2), np.float32))

  def move_to(self, start: int) -> None:
    gone = start - self.start
    if gone:
      if 0 < gone < TAPE:
        for held in (self.seen, self.paint):
          held[:-gone] = held[gone:].copy()
          held[-gone:] = 0
      elif -TAPE < gone < 0:  # a camera that looks back: the road comes into its picture close by and goes away from it
        for held in (self.seen, self.paint):
          held[-gone:] = held[:gone].copy()
          held[:-gone] = 0
      else:
        self.seen[:], self.paint[:] = 0, 0
      self.start = start

  def add(self, places: np.ndarray, weight: np.ndarray, paint: np.ndarray) -> None:
    index = places - self.start
    inside = (index >= 0) & (index < TAPE) & (weight > 0)
    index, weight, paint = index[inside], weight[inside], paint[inside]
    np.add.at(self.seen, index, weight)
    np.add.at(self.paint, index, weight[:, None] * paint)
    # Recent, closer looks count more than old, distant ones.
    full = self.seen > 6.0
    self.paint[full] *= (6.0 / self.seen[full])[:, None]
    self.seen[full] = 6.0


def pattern(paint: np.ndarray, seen: np.ndarray) -> tuple[str, float, float]:
  """"solid", "dashed" or "" for one strip; for dashes also their spacing and where on the strip (m) the middle of one is."""
  known = seen > 0.25
  if known.sum() * STEP < KNOWN:
    return "", 0.0, 0.0
  on = paint[known] / seen[known]
  share = float(on.mean())
  if share > 0.82:
    return "solid", 0.0, 0.0
  if share > 0.06:
    # Dashes repeat. Spacing differs from road to road (7 m in towns, 12 to 15 m on highways), so try them all.
    values = on - share
    waves = WAVES[:, :len(paint)][:, known] @ values
    strength = np.abs(waves) / max(float(np.sqrt((values ** 2).sum() * known.sum() / 2)), 1e-6)
    best = int(strength.argmax())
    # At speed and in the dark dashes run into each other: then their rhythm must be all the clearer.
    if strength[best] > (0.50 if share < 0.68 else 0.70):
      return "dashed", float(PERIODS[best]), float(-np.angle(waves[best]) / (2 * np.pi) * PERIODS[best]) % float(PERIODS[best])
  return ("solid", 0.0, 0.0) if share > 0.58 else ("", 0.0, 0.0)


@dataclass
class Line:
  """One lane line the reader follows."""
  tape: Tape = field(default_factory=Tape)
  yellow: float = 0.0  # above 0 yellow, below 0 white
  dye: float = 0.0  # what of its brightness is yellow, summed over looks, and that brightness
  light: float = 0.0
  right: bool = False  # to the right of us
  read: float = -1e9  # where on the road it was last seen
  double: float = 0.0
  style: int | None = None
  period: float = 12.2  # m between dashes
  phase: float = 0.0  # m along the road to the middle of a dash
  since: float | None = None  # where on the road it began to look like another style
  # Further lines only: which model line it is counted from, how far beyond it, and for how many meters it has been there.
  base: int = 0
  offset: float = 0.0
  proven: float = 0.0


class PaintReader:
  """``update`` looks once. ``result`` lists what is known: model lines by number, further ones by side."""
  judged = JUDGED
  rarely_yellow = "right"  # the side of us where yellow paint is rare

  def __init__(self):
    self.lines: dict[int, Line] = {}  # the model's, 0-3 from left to right
    self.further: dict[str, list[Line]] = {"left": [], "right": []}
    self._profile = {side: np.zeros(len(FURTHER), np.float32) for side in self.further}
    self._base = {"left": 1, "right": 2}
    self._held = np.zeros(4)  # where each model line was beside the car
    self.travel = 0.0
    self._looked = 0.0
    self._rise = np.zeros(len(AHEAD))

  def move(self, meters: float) -> None:
    self.travel += meters

  def update(self, picture: Picture, lines: np.ndarray, sure, edges: np.ndarray, edge_spread, blocked=(), dt: float = 0.2,
             rise: np.ndarray | None = None) -> None:
    """``lines`` (4, AHEAD) and ``edges`` (2, AHEAD) are meters to the left; ``blocked`` are boxes in the picture that hide the road.
    ``rise`` (AHEAD) is how high the road lies there above the plane we stand on: over a crest, or while the car nods, a line two
    lanes away is a meter from where it would be on flat ground."""
    self._rise = np.zeros(len(AHEAD)) if rise is None else rise
    self._renumber(lines[:, 0])
    driven, self._looked = abs(self.travel - self._looked), self.travel
    for number in range(4):
      if sure[number] > 0.15:
        self._read(self.lines.setdefault(number, Line(right=self._rarely(number >= 2))), picture, lines[number], blocked, dt)
    for side, sign, outer, inner, edge in (("left", 1.0, 0, 1, 0), ("right", -1.0, 3, 2, 1)):
      base = outer if sure[outer] > SURE else inner
      if sure[base] <= SURE:
        for line in self.further[side]:
          line.proven = max(line.proven - driven, 0.0)
        continue
      if base != self._base[side]:
        # Counted from another line now: the same paint is at another distance.
        self._rebase(side, base, float((lines[base, 0] - lines[self._base[side], 0]) * sign))
      room = float(np.median((edges[edge] - lines[base]) * sign)) if edge_spread[edge] < 1.6 else 6.0
      self._search(side, sign, base, picture, lines[base], room, blocked, driven, dt)

  def _renumber(self, now: np.ndarray) -> None:
    """After a lane change the model's line 2 is what was line 1 or 3: move what is known with it."""
    shift = next((step for step in (1, -1) if abs(now[2 if step > 0 else 1] - self._held[1 if step > 0 else 2]) < 0.7 and
                  abs(now[1] - self._held[1]) > 1.6), 0)
    if shift:
      self.lines = {number + shift: line for number, line in self.lines.items() if 0 <= number + shift < 4}
      for number, line in self.lines.items():
        line.right = self._rarely(number >= 2)
      self.further = {"left": [], "right": []}
      for profile in self._profile.values():
        profile[:] = 0
    self._held = np.array(now, np.float64)

  def _rarely(self, right: bool) -> bool:
    return right == (self.rarely_yellow == "right")

  def _rebase(self, side: str, base: int, moved: float) -> None:
    self._base[side] = base
    self._profile[side][:] = 0
    kept = []
    for line in self.further[side]:
      line.base, line.offset = base, line.offset - moved
      if line.offset > FURTHER[0]:
        kept.append(line)
    self.further[side] = kept

  def _search(self, side: str, sign: float, base: int, picture: Picture, middle: np.ndarray, room: float, blocked, driven: float, dt: float) -> None:
    """Paint that runs along the road, one or two lanes beyond the last line the model is sure of."""
    light, _, _, good = self._look(picture, middle, FURTHER * sign, blocked)
    background = np.maximum(np.roll(light, 4, 1), np.roll(light, -4, 1))
    stand = np.where(good, np.clip(light - background, 0, 40), 0)
    stand[:, :4] = stand[:, -4:] = 0
    stand[stand < CONTRAST] = 0
    # The far rows blur together; the near ones leave the picture first. Judge a place by the rows that show it.
    shown = good.sum(axis=0)
    now = np.where(shown > 14, np.minimum(stand, 25).sum(axis=0) / np.maximum(shown, 1), 0)
    profile = self._profile[side]
    if driven > 0.3:
      profile += (cv2.blur(now[None].astype(np.float32), (3, 1))[0] - profile) * min(driven / 15.0, 0.4)
    found: list[float] = []
    last = 0.0
    for _ in range(2):
      window = np.flatnonzero((FURTHER > last + LANE[0]) & (FURTHER < min(last + LANE[1], room - 0.7)))
      if not len(window):
        break
      best = window[profile[window].argmax()]
      if profile[best] < max(1.0, 3.0 * float(np.median(profile))) or profile[best] < profile[max(best - 1, 0):best + 2].max():
        break
      last = float(FURTHER[best])
      found.append(last)
    held = self.further[side]
    for place in found:
      line = next((line for line in held if abs(line.offset - place) < 0.9), None)
      if line is None:
        line = Line(base=base, offset=place, right=self._rarely(sign < 0))
        held.append(line)
      line.offset += (place - line.offset) * 0.3
      line.proven = min(line.proven + driven, 2.5 * CONFIRM)
    for line in held:
      if not any(abs(line.offset - place) < 0.9 for place in found):
        line.proven -= driven
      self._read(line, picture, middle + sign * line.offset, blocked, dt)
    self.further[side] = sorted((line for line in held if line.proven > 0 or driven < 0.3), key=lambda line: line.offset)[:2]

  def result(self) -> list[tuple]:
    """(model line, meters left of it, style or None, dash spacing, where a dash's middle is) per line; styles are the bits above."""
    known = [(number, 0.0, line.style, line.period, line.phase - self.travel) for number, line in self.lines.items() if abs(self.travel - line.read) < FADES]
    for side, sign in (("left", 1.0), ("right", -1.0)):
      known += [(line.base, sign * line.offset, line.style, line.period, line.phase - self.travel)
                for line in self.further[side] if line.proven >= CONFIRM and line.style is not None]
    return known

  # Looking

  def _look(self, picture: Picture, middle: np.ndarray, across: np.ndarray, blocked):
    """Brightness (AHEAD, across) around a line, and the picture places it came from."""
    # Square to the road is close enough to square to the line.
    u, v, ahead = picture.camera.project(AHEAD[:, None], middle[:, None] + across[None], self._rise[:, None])
    height, width = picture.y.shape
    good = (ahead > 0) & (u > 2) & (u < width - 3) & (v > 2) & (v < height - 3)
    u32, v32 = np.nan_to_num(u, nan=-9).astype(np.float32), np.nan_to_num(v, nan=-9).astype(np.float32)
    for left, top, right, bottom in blocked:
      good &= ~((u > left) & (u < right) & (v > top) & (v < bottom))
    return cv2.remap(picture.y, u32, v32, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), u32, v32, good

  def _read(self, line: Line, picture: Picture, middle: np.ndarray, blocked, dt: float) -> None:
    """One look at one line."""
    light, u, v, good = self._look(picture, middle, ACROSS, blocked)
    rows = good.all(axis=1)
    if rows.sum() < 12:
      return
    road = np.median(light, axis=1, keepdims=True)
    noise = np.median(np.abs(light - road), axis=1, keepdims=True)
    # Paint is narrow: brighter than the road a hand's width to both sides of it.
    wide = cv2.blur(light, (9, 1))
    stand = cv2.blur(light, (3, 1)) - np.maximum(road, np.minimum(np.roll(wide, 7, 1), np.roll(wide, -7, 1)))
    stand[:, :3] = stand[:, -3:] = 0
    limit = np.maximum(CONTRAST, 2.5 * noise)
    # Crosswalks, stop lines, arrows and the edge of a shadow are wider than any line: where one lies, nothing is known of the line.
    broad = (light - road > np.maximum(0.5 * stand.max(axis=1, keepdims=True), limit)).sum(axis=1) > BROAD / 0.05
    rows &= ~broad
    if rows.sum() < 12:
      return
    peak = np.where(rows, stand.argmax(axis=1), 0)
    strong = rows & (stand[np.arange(len(AHEAD)), peak] > limit[:, 0])
    # The model's line is off by a few tens of centimeters; the paint itself shows where it really is.
    line.read = self.travel
    if strong.sum() >= 3:
      near = strong & (AHEAD < 30)
      center = float(np.median(ACROSS[peak[near]])) if near.sum() >= 3 else float(np.median(ACROSS[peak[strong]]))
    else:
      center = 0.0
    inside = np.abs(ACROSS - center) < 0.32
    painted = stand * inside > limit
    halves = np.stack((painted[:, ACROSS > center + 0.02].any(axis=1), painted[:, ACROSS < center - 0.02].any(axis=1)), axis=1)
    if not self._is_double(line):
      halves |= painted.any(axis=1)[:, None]

    first = int(np.floor((self.travel + self.judged[0] - 20.0) / STEP))
    line.tape.move_to(first)
    places = np.round((self.travel + AHEAD) / STEP).astype(int)
    line.tape.add(places, rows * np.interp(AHEAD, (6, 20, 46), (1.0, 1.0, 0.25)), halves.astype(np.float32))

    close = strong & (AHEAD < 26) & (np.abs(ACROSS[peak] - center) < 0.35)
    if close.sum() >= 3:
      row = np.flatnonzero(close)
      self._color(line, picture, u, v, row, peak[row], light, road, dt)
      self._pair(line, light[row[AHEAD[row] < 17]], center)
    self._judge(line)

  @staticmethod
  def _is_double(line: Line) -> bool:
    return line.double > (0.25 if line.style is not None and line.style & DOUBLE else 0.5)

  @staticmethod
  def _color(line: Line, picture: Picture, u, v, row, peak, light, road, dt: float) -> None:
    def chroma(column):
      x = np.clip(np.round(u[row, column] / 2 - 0.25).astype(int), 0, picture.uv.shape[1] - 1)
      y = np.clip(np.round(v[row, column] / 2 - 0.25).astype(int), 0, picture.uv.shape[0] - 1)
      return picture.uv[y, x].astype(np.float32)
    side = np.where(peak > len(ACROSS) // 2, peak - 8, peak + 8)
    beside = chroma(np.clip(side, 0, len(ACROSS) - 1))
    change = chroma(peak) - beside
    lift = np.maximum(light[row, peak] - road[row, 0], CONTRAST)
    # Yellow paint has much less blue than the road next to it, whatever light falls on both. One look at a dim road tells a step
    # or two of color, so what counts is the sum of many.
    tint = (beside.mean(axis=0) - 128.0) / max(float(road[row, 0].mean()) - 16.0, 14.0) * TINT
    change = change - lift[:, None] * tint
    keep = 1.0 - 1.0 / HUE_LOOKS
    line.dye = line.dye * keep + float((0.4 * change[:, 1] - change[:, 0]).mean())
    line.light = line.light * keep + float(lift.mean())
    if line.light > HUE_LEAST:
      line.yellow = line.dye / line.light - (HUE_RIGHT if line.right else HUE)

  @staticmethod
  def _pair(line: Line, light: np.ndarray, center: float) -> None:
    """Two lines side by side have a gap of road between them. Only near the car is that gap wide enough to see."""
    if len(light) < 3:
      return
    lift = np.clip(light - np.median(light, axis=1, keepdims=True), 0, None)
    lift = lift / np.maximum(lift.max(axis=1, keepdims=True), 1.0)
    # Line the rows up on their own paint first; the model's line wanders a little.
    middle = np.abs(ACROSS - center) < 0.55
    weight = lift * middle
    here = np.round((weight * np.arange(len(ACROSS))).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-6)).astype(int)
    index = np.clip(here[:, None] + np.arange(-9, 10)[None], 0, len(ACROSS) - 1)
    profile = np.median(np.take_along_axis(lift, index, axis=1), axis=0)
    left, right = profile[:9], profile[10:]
    dip = profile[8:11].min()
    double = float(min(left.max(), right.max()) > 0.35 and dip < 0.6 * min(left.max(), right.max()))
    # The gap closes from farther off, in the dark and on worn paint, but nothing makes one line look like two.
    # Two yellow ones are common, so they are believed for longer than they are seen.
    line.double += (double - line.double) * (0.12 if double or line.yellow <= 0 else 0.03)

  def _judge(self, line: Line) -> None:
    tape = line.tape
    here = (self.travel / STEP) - tape.start
    a, b = max(int(here + self.judged[0] / STEP), 0), min(int(here + self.judged[1] / STEP), TAPE)
    seen = tape.seen[a:b]
    sides = [pattern(tape.paint[a:b, side], seen) for side in (0, 1)]
    if not all(side[0] for side in sides):
      return
    style = 0
    if self._is_double(line):
      style |= DOUBLE | LEFT_DASHED * (sides[0][0] == "dashed") | RIGHT_DASHED * (sides[1][0] == "dashed")
    else:
      style |= (LEFT_DASHED | RIGHT_DASHED) * (sides[0][0] == "dashed" or sides[1][0] == "dashed")
    if line.yellow > HUE_SLACK or line.yellow > -HUE_SLACK and line.style is not None and line.style & YELLOW:
      style |= YELLOW
    if line.style is None or style == line.style:
      line.since = None
    elif line.since is None:
      line.since = self.travel
    if line.since is not None and abs(self.travel - line.since) < LASTS:
      return
    line.style, line.since = style, None
    for kind, period, shift in sides:
      if kind == "dashed":
        line.period, line.phase = period, (tape.start + a) * STEP + shift
