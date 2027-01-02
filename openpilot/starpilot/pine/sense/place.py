"""Turns boxes in a picture into sightings on the road."""

from __future__ import annotations

import math

import numpy as np

from openpilot.starpilot.pine.sense.detector import Found
from openpilot.starpilot.pine.sense.fit import EIGHTH, SIZES, STRAIGHT, Fit, fit
from openpilot.starpilot.pine.sense.tracks import FAR, LIGHT_HOUSING, NEAR, VEHICLES, WOBBLE, Sighting

LEVEL_LIMIT = 0.02  # 1 / m
WORST = 40.0  # a box that no vehicle fits is something else
BORDER = 4.0  # picture points from an edge at which a box is cut off by it
SLANTED = 0.3  # how likely it must look halfway between along and across for those directions to be tried
LAMPS = np.cos(np.arange(8) * EIGHTH)  # which directions tail lights speak for, and headlights against
LANED = 24.0  # m, up to which the lanes are known well enough to say where across the road a vehicle is
PILLAR = math.radians(42)  # to the side, from which the windshield's frame or the comma's mount may hide the rest of a vehicle
HOOD = math.radians(10.5)  # below the horizon, from which our own hood or dashboard may
SHAPE = 0.25  # how much a worse fitting outline speaks against a direction; its own error is not random from picture to picture


def lamps(y: np.ndarray, uv: np.ndarray, found: Found) -> float:
  """Tail lights glow red on both sides of a car's back, headlights white: 1 surely a back, -1 surely a front, 0 unclear."""
  top, bottom = (int(found.top + (found.bottom - found.top) * part) // 2 for part in (0.30, 0.80))
  left, right = int(found.left) // 2, int(found.right) // 2
  patch = uv[max(top, 0):bottom, max(left, 0):right].astype(np.int16)
  if patch.shape[0] < 4 or patch.shape[1] < 8:
    return 0.0
  red = (patch[..., 1] > 152) & (patch[..., 0] < 134)
  third = patch.shape[1] // 3
  sides = float(red[:, :third].mean()), float(red[:, -third:].mean())
  if min(sides) > 0.012 and max(sides) < 0.5:
    return 1.0
  light = y[max(top, 0) * 2:bottom * 2, max(left, 0) * 2:right * 2]
  bright = light > 245
  halves = float(bright[:, :light.shape[1] // 3].mean()), float(bright[:, -(light.shape[1] // 3):].mean())
  dark = float(np.median(light)) < 90
  return -1.0 if dark and min(halves) > 0.02 and float(red.mean()) < 0.004 else 0.0


def lit(y: np.ndarray, uv: np.ndarray, found: Found) -> str:
  """Which lamp of a traffic light is on. Only the middle of the housing is looked at: next to it is sky, and that is blue-green too."""
  margin = 0.22 * (found.right - found.left)
  top, bottom = int(found.top) // 2, int(found.bottom) // 2 + 1
  left, right = int(found.left + margin) // 2, int(found.right - margin) // 2 + 1
  color = uv[max(top, 0):bottom, max(left, 0):right].astype(np.float32) - 128.0
  light = y[max(top, 0) * 2:bottom * 2:2, max(left, 0) * 2:right * 2:2]
  rows, columns = min(color.shape[0], light.shape[0]), min(color.shape[1], light.shape[1])
  if rows < 4 or columns < 2:
    return ""
  blue, red, light = color[:rows, :columns, 0], color[:rows, :columns, 1], light[:rows, :columns]
  hot = (red > 26) & (red > abs(blue)) & (light > 60)
  cool = (red < -16) & (blue < -0.45 * red) & (light > 90)
  amber = (red > 26) & (blue < -red) & (light > 90)
  if hot.sum() < 2 and cool.sum() < 2 and amber.sum() >= 2:
    # Many housings are painted yellow: a lamp is only a part of it, in the middle.
    height = float(np.flatnonzero(amber.any(axis=1)).mean()) / rows
    return "yellow" if amber.mean() < 0.35 and 0.35 < height < 0.65 else ""
  if max(hot.sum(), cool.sum()) < 2 or 0.5 < hot.sum() / max(cool.sum(), 1) < 2:
    return ""
  if cool.sum() > hot.sum():
    # Green is the lowest lamp; higher up it is sky in the gaps of a light seen from behind.
    return "green" if float(np.flatnonzero(cool.any(axis=1)).mean()) / rows > 0.42 else ""
  # Red and amber look alike to a camera at night; the lamp's place in the housing tells them apart.
  height = float(np.flatnonzero(hot.any(axis=1)).mean()) / rows
  return "yellow" if height > 0.42 and float(blue[hot].mean()) < -20 else "red"


class Level:
  """How far the road's slope and the car's own nod put the horizon off, learned from cars whose size gives their distance too.

  Without it, a third of a degree draws a car 40 m away a quarter too close. The error is the same
  number for every distance when it is counted in 1 / meters."""

  def __init__(self):
    self.off = 0.0
    self._seen = 0

  def learn(self, on_road: float, by_size: float) -> None:
    if not (9.0 < by_size < 60.0 and 0.3 < on_road / by_size < 3.5):
      return
    error = min(max(1 / on_road - 1 / by_size - self.off, -0.012), 0.012)
    self._seen += 1
    self.off = min(max(self.off + error / min(self._seen + 8, 60), -LEVEL_LIMIT), LEVEL_LIMIT)

  def correct(self, on_road: float) -> float:
    return 1 / max(1 / on_road - self.off, 1 / FAR / 2)


def reaches(found: Found, camera, rows: tuple[int, int]) -> tuple[float | None, float | None]:
  """Meters along the ray to something, from where it meets the road and from how tall it looks; None where the box is cut off."""
  tall, middle = found.bottom - found.top, (found.left + found.right) / 2
  low = found.bottom >= min(rows[1], camera.height) - BORDER
  ground = None if low else camera.on_ground(middle, found.bottom)
  size = None
  if not low and found.top > rows[0] + BORDER:
    size = min(camera.tall(middle), 3.3 * camera.focal) * SIZES[found.kind][2] / tall
  return None if ground is None else math.hypot(*ground), size


def place(found: list[Found], camera, y: np.ndarray, uv: np.ndarray, rows: tuple[int, int], way, lead=None,
          level: Level | None = None, faces=None, lane=None, depth=None) -> list[Sighting]:
  """``lead`` is the driving model's own (distance, left, sureness) of the car ahead: far better than a box can tell.
  ``way(x, y)`` is the road's direction there, along which or across which vehicles stand, and which way its traffic goes.
  ``faces(y, uv, boxes)`` tells from which side each vehicle is seen, see ``faces.py``, ``lane(x, y)`` the middle of the lane there,
  and ``depth(x)`` how far below the camera the road is there, which is not the same everywhere on hills."""
  level = level or Level()

  def dip(reach: float) -> float:
    """What a road that is not flat adds to 1 / meters at some distance."""
    return 0.0 if depth is None else (min(max(depth(reach) / camera.up, 0.3), 2.5) - 1) / max(reach, 4.0)
  found = [one for one in found if one.right - one.left >= 6 and one.bottom - one.top >= 6]
  result = [sighting for one in found if one.kind == "light" and (sighting := _light(one, camera, y, uv, rows)) is not None]
  vehicles = []
  for one in found:
    if one.kind == "light":
      continue
    on_road, by_size = reaches(one, camera, rows)
    if on_road is not None and depth is not None:
      flat = 1 / on_road
      for _ in range(3):
        on_road = 1 / max(flat - dip(min(on_road, FAR)), 0.5 / FAR)
    cut = one.left <= BORDER or one.right >= camera.width - BORDER
    if not one.track and on_road is not None and by_size is not None and one.kind == "car" and one.sure > 0.5 and not cut:
      level.learn(on_road, by_size)
    guesses = []
    if on_road is not None:
      reach = level.correct(on_road)
      guesses.append((reach, reach * reach / camera.up * WOBBLE + 0.03 * reach + 0.3))
    if by_size is not None:
      guesses.append((by_size, 0.16 * by_size + 0.3))
    if not guesses:  # its foot and its top are both out of the picture: right beside us
      guesses.append((camera.focal * SIZES[one.kind][2] / (one.bottom - one.top), 4.0))
    weight = sum(1 / spread ** 2 for _, spread in guesses)
    reach, along = sum(value / spread ** 2 for value, spread in guesses) / weight, math.sqrt(1 / weight)
    if one.kind in VEHICLES:
      vehicles.append((one, reach))
    elif NEAR < reach < FAR:
      ray = camera.direction((one.left + one.right) / 2, (one.top + one.bottom) / 2)
      bearing = math.atan2(ray[1], ray[0])
      x, side = reach * math.cos(bearing), reach * math.sin(bearing)
      result.append(Sighting(one.kind, one.sure, x, side, 0.0, along + 0.3, 0.012 * reach + (0.9 if cut else 0.25),
                             way=way(x, side), box=(one.left, one.top, one.right, one.bottom), track=one.track))
  if vehicles:
    result += _vehicles(vehicles, camera, y, uv, rows, way, lead, level, faces, lane, dip)
  return result


def _vehicles(vehicles, camera, y, uv, rows, way, lead, level: Level, faces, lane, dip) -> list[Sighting]:
  boxes = np.array([(one.left, one.top, one.right, one.bottom) for one, _ in vehicles])
  whole = np.stack((boxes[:, 0] > BORDER, boxes[:, 1] > rows[0] + BORDER, boxes[:, 2] < camera.width - BORDER,
                    boxes[:, 3] < min(rows[1], camera.height) - BORDER), axis=1)
  whole &= ~_covered(boxes) & ~_framed(boxes, camera)
  views = faces(y, uv, boxes) if faces is not None else [None] * len(boxes)
  leads, looks, tried, said, lanes = [], [], [], [], []
  for (one, reach), view, sides in zip(vehicles, views, whole, strict=True):
    ray = camera.direction((one.left + one.right) / 2, one.bottom)
    bearing = math.atan2(ray[1], ray[0])
    ours = (lead is not None and lead[2] > 0.6 and 0.6 < lead[0] / max(reach, 1.0) < 1.6 and
            abs(bearing - math.atan2(lead[1], lead[0])) * lead[0] < 1.3)
    leads.append(lead[0] + SIZES["car"][0] / 2 if ours else None)
    lanes.append(lane(reach * math.cos(bearing), reach * math.sin(bearing)) if lane is not None and reach < LANED else None)
    look, turns = 1.2 * (0.0 if one.track else lamps(y, uv, one)) * LAMPS, STRAIGHT
    if view is not None:
      # Of something half out of the picture the network sees too little.
      trust = 1.0 if (~sides).sum() < 2 and (sides[0] or sides[2]) else 0.3
      look = look + trust * _on_road(view[0], way(reach * math.cos(bearing), reach * math.sin(bearing))[0] - bearing)
      share = np.exp(look - look.max())
      share = (share[:4] + share[4:]) / share.sum()
      turns = tuple(side for side in range(4) if side in STRAIGHT or share[side] > SLANTED and trust == 1.0)
    looks.append(look)
    tried.append(turns)
    said.append(None if view is None else view[1])
  fits = fit(boxes, whole, [one.kind for one, _ in vehicles], np.array([reach + 1.5 for _, reach in vehicles]), camera, way,
             camera.focal * camera.up * (level.off + np.array([dip(reach) for _, reach in vehicles])), leads, tried, said, lanes)
  result = []
  for (one, _), options, sides, look, known in zip(vehicles, fits, whole, looks, lanes, strict=True):
    # The outline and the look of it together choose; an outline that is cut off says little.
    trust = SHAPE if sides[0] and sides[2] else 0.05
    shape = np.full(8, -trust * 12.0)
    for option in options:
      shape[[option.turn, option.turn + 4]] = -trust * min(option.misfit - options[0].misfit, 12.0)
    look = look + shape
    best = max(options, key=lambda option: max(look[option.turn], look[option.turn + 4] - 0.1) - 0.7 * (option.turn != 0))
    reach = math.hypot(best.x, best.y)
    if not NEAR < reach < FAR or best.misfit > WORST:
      continue
    # Without its foot only its size tells how near it is, and what kind it is may be wrong too; or its lane and its front do.
    vague = 0.0 if sides[3] else (0.25 if known is None else 0.06) * reach
    x, side, along, aside = _spread(best, vague)
    result.append(Sighting(best.kind, one.sure, x, side, 0.0, along, aside, tuple((option.turn, _spread(option, vague)) for option in options),
                           look - look.max(), way(x, side), (one.left, one.top, one.right, one.bottom), best.scale, track=one.track))
  return result


def _on_road(view: np.ndarray, road: float) -> np.ndarray:
  """How likely each direction on the road is, from how likely each side is seen; ``road`` is the road's direction from the line of sight."""
  at = (road / EIGHTH + np.arange(8)) % 8
  low = at.astype(int) % 8
  part = at - np.floor(at)
  return view[low] * (1 - part) + view[(low + 1) % 8] * part


def _framed(boxes: np.ndarray, camera) -> np.ndarray:
  """Which sides (n, 4) may be hidden by our own car, however clearly the box ends there."""
  hidden = np.zeros(boxes.shape, bool)
  if camera.clear:
    return hidden
  for number, (left, _, right, bottom) in enumerate(boxes):
    one, other = (math.atan2(*camera.direction(u, camera.height / 2)[1::-1]) for u in (left, right))
    hidden[number, 0], hidden[number, 2] = one > PILLAR, other < -PILLAR
    down = camera.direction((left + right) / 2, bottom)
    hidden[number, 3] = -down[2] > math.sin(HOOD)
  return hidden


def _covered(boxes: np.ndarray) -> np.ndarray:
  """Which sides (n, 4) of each box are hidden behind a nearer vehicle, one that meets the road lower in the picture."""
  hidden = np.zeros(boxes.shape, bool)
  for number, (left, top, right, bottom) in enumerate(boxes):
    for other, (l, t, r, b) in enumerate(boxes):
      if other == number or b <= bottom + 0.05 * (b - t) or t >= bottom:
        continue
      height = min(bottom, b) - max(top, t)
      if min(right, r) - max(left, l) > 0.35 * (right - left):
        hidden[number, 3] = True
      if height > 0.4 * (bottom - top):
        hidden[number, 0] |= l < left < r
        hidden[number, 2] |= l < right < r
  return hidden


def _spread(option: Fit, vague: float = 0.0) -> tuple[float, float, float, float]:
  """x, y and how unsure it is along the line of sight and across it."""
  bearing = math.atan2(option.y, option.x)
  ray, side = np.array((math.cos(bearing), math.sin(bearing))), np.array((-math.sin(bearing), math.cos(bearing)))
  reach = math.hypot(option.x, option.y)
  return (option.x, option.y, math.sqrt(max(float(ray @ option.cover @ ray), 0.0)) + 0.02 * reach + 0.2 + vague,
          math.sqrt(max(float(side @ option.cover @ side), 0.0)) + 0.004 * reach + 0.12)


def _light(found: Found, camera, y: np.ndarray, uv: np.ndarray, rows: tuple[int, int]) -> Sighting | None:
  wide, tall = found.right - found.left, found.bottom - found.top
  if tall < 1.2 * wide or found.top <= rows[0] + BORDER:
    return None
  ray = camera.direction((found.left + found.right) / 2, (found.top + found.bottom) / 2)
  distance = camera.focal * LIGHT_HOUSING / tall
  point = ray * distance / max(ray[0], 0.2)
  up = camera.up + point[2]
  if not 6 < point[0] < 85 or abs(point[1]) > 16 or not 2.0 < up < 9.0:
    return None
  return Sighting("light", found.sure, float(point[0]), float(point[1]), float(up), 0.12 * distance + 0.5, 0.02 * distance + 0.2, lamp=lit(y, uv, found))
