"""The mapped roads around the car, and whether they agree with what the cameras see.

GPS puts the car within a few meters of where it is and the map is off by about as much, so neither
is drawn as it comes. The road the car is on is found first, by place and direction. Then what the driving
model sees of that road (its yellow line, its edges, how it bends) moves the map into place, and
says at the same time whether the map can be right. Only a map that has agreed for a while is drawn; one
that does not fit is never bent to fit.

Everything here is in meters east and north of an anchor near the car. ``Roads`` is one piece of map,
``RoadMap`` follows the car on it. Neither reads messages nor files, so both can be tested alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math

import numpy as np

from openpilot.starpilot.navigation.road_detail import BRIDGE, CLASSES, CROSSWALK, FIRST_LINK, LINKS, ONE_WAY, SIGNALS, TUNNEL, Detail
from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, EXTENT, TileKey, meters_per_tile, tiles_in_radius, world_xy

OFF, CONFLICT, AGREES = "red", "yellow", "green"  # the map's state, as the badge on the screen shows it
LANE = 3.6
# Half of what a road of each class usually measures between its edges, for one-way and two-way traffic.
HALF = {"motorway": (5.6, 9.0), "trunk": (5.4, 8.0), "primary": (5.2, 7.2), "secondary": (4.6, 6.0), "tertiary": (4.0, 4.6), "street": (3.2, 4.0),
        "street_limited": (3.0, 3.8), "service": (2.2, 2.8), "track": (1.8, 2.0)}
LINK_HALF = 2.9
# Where the lanes are counted a road is as wide as they are, and this much more on each side: shoulders of a highway, a curb elsewhere.
SHOULDER = {"motorway": 2.0, "trunk": 1.8, "motorway_link": 1.1, "trunk_link": 1.1}
CURB = 0.4
MOST_LANES = 12
COUNT_WITHIN, COUNT_AGREES = 14.0, math.cos(math.radians(20))  # m and direction in which a counted road is the same road
COUNT_EVERY, COUNT_KEEPS = 10.0, 25.0  # m between the places where lanes are looked up; m a count has to last
WIDENS = 12.0  # m over half of which a road gets another lane
SERVICE, STREETS = CLASSES.index("service"), CLASSES.index("tertiary")
REACH = 175.0  # m around the car a piece of map covers; the picture ends at 120
AGAIN = 35.0  # m driven until the next piece is made
SPACING = 5.0  # m between the points of a road
MOST_ROADS = 44
TOUCHES = 2.5  # m between the edges of two roads, from which they meet
SIDE_STREET, SIDE_DRIVEWAY, SIDE_AISLE = 70.0, 16.0, 40.0  # m of what joins our road that are drawn, from our road's edge; the last on a parking lot
BRIDGE_ENDS = 45.0  # m
BESIDE = 14.0  # m between the edges: a road that runs along ours no farther away is drawn too
JOINS = 1.6  # m apart, two ends are one place
SEARCH = 32.0  # m from the car within which its road is looked for
LOST = 14.0  # m, a road this far from where the car should be is another road
WITHIN = math.radians(35)
ALONG_FORGETS = 4.0  # s
BIAS_MOST = 8.0  # m the map and the GPS together may be off
TWIST_MOST = math.radians(8)
AGREE_AT, DISAGREE_AT = 0.75, 0.35
DECIDES = 2.0  # s of comparing before a map that does not agree yet is said to be wrong
GPS_SETTLES, BEARING_SETTLES = 1.0, 1.2  # s
LATEST = 3.0  # s a fix may be older or newer than the picture it is compared with
GPS_KEEPS = 8.0  # s without a fix, such as under a bridge, during which speed and turning carry the place on
FIRST_BEARING = 4.0  # m/s, slower the GPS cannot tell the direction
# How unsure the place is, in meters. A phone's fix or one from between tall buildings is much worse than the comma's usual one, and
# roads drawn from it join ours where there are none.
GOOD_FIX = 3.0  # m, a fix this exact is taken as it comes
DRIFTS = 0.25, 0.022  # m for each second, and for each meter driven, without a fix
SURE_ENOUGH = 9.0  # m, up to which roads are drawn at all
ROUGH = 1.2  # times as unsure as what is known already, a fix is of no use
OUTLIER, INSISTS = 3.0, 2.5  # times what is unsure a fix may be off; s of others that agree with it after which it is believed anyway
FIRST_WAY = 14.0  # m driven that tell the direction where the GPS says none, such as on a parking lot
STAYS_ON = 1.0  # s without a fix from which the car is taken to stay on the road it is on


def turned(angle):
  return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Chain:
  """A road without gaps: the pieces that lead straight on into each other are one."""
  points: np.ndarray  # (n, 2)
  half: np.ndarray  # half its width at each point
  levels: np.ndarray  # from each point to the next: a bridge is often just two points
  kind: int
  one_way: bool
  name: str
  opposite: bool = False  # the other side of the divided road we are on
  tunnel: bool = False
  lanes: np.ndarray | None = None  # at each point, both directions of a two-way road; 0 where nobody has counted them

  def __post_init__(self):
    if self.lanes is None:
      self.lanes = np.zeros(len(self.points), int)
    steps = np.diff(self.points, axis=0)
    self.lengths = np.maximum(np.hypot(steps[:, 0], steps[:, 1]), 1e-6)
    self.along = np.concatenate(([0.0], np.cumsum(self.lengths)))
    self.ways = steps / self.lengths[:, None]

  def levels_at(self, places) -> np.ndarray:
    return self.levels[np.clip(np.searchsorted(self.along, places, "right") - 1, 0, len(self.along) - 2)]

  def lanes_at(self, places) -> np.ndarray:
    """Lanes do not come in parts: those of the nearest point."""
    after = np.clip(np.searchsorted(self.along, places), 1, len(self.along) - 1)
    return self.lanes[after - (places - self.along[after - 1] < self.along[after] - places)]


def _clip(points: np.ndarray, low: float, high: float) -> list[np.ndarray]:
  """The parts of a line inside a square. Neighboring tiles repeat each other's roads a little past their edge."""
  inside = ((points >= low) & (points <= high)).all(axis=1)
  if inside.all():
    return [points]
  parts, current = [], []
  for a, b in zip(points[:-1], points[1:], strict=True):
    first, last, step = 0.0, 1.0, b - a
    for axis in (0, 1):
      if abs(step[axis]) < 1e-9:
        if not low <= a[axis] <= high:
          first, last = 1.0, 0.0
        continue
      one, two = sorted(((low - a[axis]) / step[axis], (high - a[axis]) / step[axis]))
      first, last = max(first, one), min(last, two)
    if first >= last:
      if len(current) > 1:
        parts.append(np.array(current))
      current = []
      continue
    if not current or first > 0:
      if len(current) > 1:
        parts.append(np.array(current))
      current = [a + first * step]
    current.append(a + last * step)
    if last < 1:
      parts.append(np.array(current))
      current = []
  if len(current) > 1:
    parts.append(np.array(current))
  return parts


def _half(kind: int, one_way: bool, lanes: int = 0) -> float:
  if lanes:
    return min(lanes, MOST_LANES) * LANE / 2 + SHOULDER.get(CLASSES[kind], CURB)
  return LINK_HALF if kind in LINKS else HALF[CLASSES[kind]][0 if one_way else 1]


def _near(points: np.ndarray, starts: np.ndarray, ways: np.ndarray, lengths: np.ndarray):
  """Distance (n, m) from each point to each piece of line, and how far along it that is."""
  dx, dy = points[:, None, 0] - starts[None, :, 0], points[:, None, 1] - starts[None, :, 1]
  along = np.clip(dx * ways[:, 0] + dy * ways[:, 1], 0.0, lengths)
  return np.hypot(dx - along * ways[:, 0], dy - along * ways[:, 1]), along


def _counted(piece: np.ndarray, kind: int, one_way: bool, counts) -> tuple[np.ndarray, np.ndarray]:
  """A line and the lanes at each of its points, with points added where their number changes. ``counts`` are pieces of road
  with known lanes: starts, ways, lengths, lanes, classes, one-way."""
  starts, ways, lengths, lanes, kinds, singles = counts
  steps = np.hypot(*np.diff(piece, axis=0).T)
  along = np.concatenate(([0.0], np.cumsum(steps)))
  low, high = piece.min(axis=0) - COUNT_WITHIN, piece.max(axis=0) + COUNT_WITHIN
  ends = starts + ways * lengths[:, None]
  near = (np.minimum(starts, ends) < high).all(axis=1) & (np.maximum(starts, ends) > low).all(axis=1) & (singles == one_way)
  if kind == SERVICE or not near.any():
    return piece, np.zeros(len(piece), int)
  count = max(int(round(along[-1] / COUNT_EVERY)), 1)
  places = (np.arange(count) + 0.5) * along[-1] / count
  points = np.stack((np.interp(places, along, piece[:, 0]), np.interp(places, along, piece[:, 1])), axis=1)
  way = np.diff(piece, axis=0)[np.clip(np.searchsorted(along, places, "right") - 1, 0, len(steps) - 1)]
  way = way / np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-6)[:, None]
  apart, _ = _near(points, starts[near], ways[near], lengths[near])
  same = way @ ways[near].T
  fits = (apart < COUNT_WITHIN) & ((same if one_way else abs(same)) > COUNT_AGREES)
  # Beside a highway runs its ramp: the class says which of the two it is.
  cost = np.where(fits, apart + 8.0 * (kinds[near] != kind) + 6.0 * ((kinds[near] >= FIRST_LINK) != (kind >= FIRST_LINK)), np.inf)
  best = cost.argmin(axis=1)
  found = np.where(np.isfinite(cost[np.arange(count), best]), lanes[near][best], 0)
  # A few meters of another count are the crossing road or a bad match.
  edges = np.concatenate(([0], np.flatnonzero(np.diff(found)) + 1, [count]))
  for first, last in zip(edges[:-1], edges[1:], strict=True):
    if (last - first) * along[-1] / count < COUNT_KEEPS and count > last - first:
      found[first:last] = found[first - 1] if first > 0 else found[min(last, count - 1)]
  changes = np.flatnonzero(np.diff(found))
  if not len(changes):
    return piece, np.full(len(piece), found[0])
  middles = (places[changes] + places[changes + 1]) / 2
  added = np.sort(np.concatenate((middles - WIDENS / 2, middles + WIDENS / 2)))
  added = added[(added > 0.1) & (added < along[-1] - 0.1)]
  every = np.unique(np.concatenate((along, added)))
  every = every[np.concatenate(([True], np.diff(every) > 0.05))]
  every[-1] = along[-1]
  line = np.stack((np.interp(every, along, piece[:, 0]), np.interp(every, along, piece[:, 1])), axis=1)
  return line, found[np.append(changes, count - 1)[np.searchsorted(middles, every)]]


class Roads:
  """The map within REACH of ``around``, as chains with what of their paint is to be seen. ``counts`` gives the lanes that
  OpenStreetMap knows of, see ``navigation/state_roads.py``."""

  def __init__(self, tiles: dict[TileKey, Detail], anchor: tuple[float, float], around: np.ndarray, number: int = 0, counts=None):
    self.number, self.around = number, np.array(around, float)
    self.scale = meters_per_tile(anchor[0]) / EXTENT
    self._anchor = world_xy(*anchor)
    lines, self.walks, signals = self._read(tiles)
    lines = self._count(lines, counts)
    self.chains = self._join(lines)
    self.signals = np.array(signals).reshape(-1, 2)
    self._index()

  def _local(self, key: TileKey, points: np.ndarray) -> np.ndarray:
    x0, y0 = (key.x - self._anchor[0]) * EXTENT, (key.y - self._anchor[1]) * EXTENT
    return np.stack(((points[:, 0] + x0) * self.scale, -(points[:, 1] + y0) * self.scale), axis=1)

  def _read(self, tiles):
    lines, walks, signals = [], [], []
    for key, detail in tiles.items():
      for points, kind, flags, level, name in detail.lines():
        # Mapbox does not give every bridge a level of its own.
        level = max(level, 1) if flags & BRIDGE else min(level, -1) if flags & TUNNEL else level
        around = self._local(key, points.astype(float)) - self.around
        if around.min(axis=0).max() > REACH or around.max(axis=0).min() < -REACH:
          continue
        for part in _clip(points.astype(float), 0.0, float(EXTENT)):
          for piece in _clip(self._local(key, part) - self.around, -REACH, REACH):
            piece = piece + self.around
            keep = np.concatenate(([True], np.hypot(*np.diff(piece, axis=0).T) > 0.05))
            piece = piece[keep]
            if len(piece) < 2:
              continue
            if kind == CROSSWALK:
              walks.append(np.stack((piece[0], piece[-1])))
            else:
              lines.append((piece, kind, flags, level, name))
      for kind, x, y in detail.spots.tolist():
        if kind == SIGNALS and 0 <= x < EXTENT and 0 <= y < EXTENT:
          place = self._local(key, np.array([[x, y]], float))[0]
          if abs(place - self.around).max() < REACH:
            signals.append(place)
    return lines, walks, signals

  def _count(self, lines, counts):
    if counts is not None:
      first, last, lanes, kinds, one_way = counts
      first, last = ((np.asarray(world) - self._anchor) * (self.scale * EXTENT, -self.scale * EXTENT) for world in (first, last))
      steps = last - first
      lengths = np.hypot(steps[:, 0], steps[:, 1])
      real = lengths > 0.05
      counts = first[real], steps[real] / lengths[real, None], lengths[real], lanes[real], kinds[real], one_way[real]
    found = []
    for piece, kind, flags, level, name in lines:
      piece, lanes = _counted(piece, kind, bool(flags & ONE_WAY), counts) if counts is not None else (piece, np.zeros(len(piece), int))
      found.append((piece, kind, flags, level, name, lanes))
    return found

  @staticmethod
  def _join(lines) -> list[Chain]:
    """Pieces of one road end to end. Where several meet, the two that go straight on into each other are one, and the rest end there."""
    count = len(lines)
    if not count:
      return []
    ends = np.array([(piece[0], piece[-1]) for piece, *_ in lines]).reshape(-1, 2)  # start and end of each
    out = np.array([(piece[0] - piece[1], piece[-1] - piece[-2]) for piece, *_ in lines]).reshape(-1, 2)  # pointing out of the line
    out /= np.maximum(np.hypot(out[:, 0], out[:, 1]), 1e-6)[:, None]
    apart = np.hypot(ends[:, None, 0] - ends[None, :, 0], ends[:, None, 1] - ends[None, :, 1])
    options = []
    for a, b in np.argwhere(apart < JOINS).tolist():
      if a >= b or a // 2 == b // 2:
        continue
      (_, kind, flags, _, name, _), (_, other_kind, other_flags, _, other_name, _) = lines[a // 2], lines[b // 2]
      bend = math.degrees(math.acos(min(max(-float(out[a] @ out[b]), -1.0), 1.0)))
      one_way, other = bool(flags & ONE_WAY), bool(other_flags & ONE_WAY)
      if bend > 38 or one_way != other or one_way and a % 2 == b % 2 or (kind in LINKS) != (other_kind in LINKS):
        continue
      options.append((bend + 12.0 * (name != other_name) + 6.0 * (kind != other_kind), a, b))
    partner: dict[int, int] = {}
    for _, a, b in sorted(options):
      if a not in partner and b not in partner:
        partner[a], partner[b] = b, a
    chains, used = [], set()
    for number in range(count):
      if number in used:
        continue
      # Walk back to the first piece, then forward.
      end, seen = number * 2, {number}
      while (before := partner.get(end)) is not None and before // 2 not in seen:
        seen.add(before // 2)
        end = before ^ 1
      points, half, levels, counted, sizes, tunnel = [], [], [], [], {}, False
      flow, name = 0, ""
      while True:
        used.add(end // 2)
        piece, kind, flags, level, called, lanes = lines[end // 2]
        backward = end % 2 == 1
        shape = piece[::-1] if backward else piece
        one_way = bool(flags & ONE_WAY)
        flow = (-1 if backward else 1) if one_way else 0
        points.append(shape[1:] if points else shape)
        counted.append((lanes[::-1] if backward else lanes)[len(shape) - len(points[-1]):])
        half.append(np.array([_half(kind, one_way, count) for count in counted[-1].tolist()]))
        levels.append(np.full(len(shape) - 1, level))
        length = float(np.hypot(*np.diff(piece, axis=0).T).sum())
        sizes[kind] = sizes.get(kind, 0.0) + length
        tunnel = tunnel or bool(flags & TUNNEL and not flags & BRIDGE)
        name = name or called
        after = partner.get(end ^ 1)
        if after is None or after // 2 in used:
          break
        end = after
      shape, wide, level, lanes = np.concatenate(points), np.concatenate(half), np.concatenate(levels), np.concatenate(counted)
      if flow < 0:  # one-way roads run the way their traffic goes
        shape, wide, level, lanes = shape[::-1], wide[::-1], level[::-1], lanes[::-1]
      chains.append(Chain(shape, wide, np.append(level, level[-1]), max(sizes, key=lambda kind: sizes[kind]), flow != 0, name, tunnel=tunnel, lanes=lanes))
    return chains

  def _index(self) -> None:
    empty = np.zeros((0, 2))
    self.starts = np.concatenate([chain.points[:-1] for chain in self.chains]) if self.chains else empty
    self.ways = np.concatenate([chain.ways for chain in self.chains]) if self.chains else empty
    self.lengths = np.concatenate([chain.lengths for chain in self.chains]) if self.chains else empty[:, 0]
    self.owner = np.repeat(np.arange(len(self.chains)), [len(chain.lengths) for chain in self.chains]).astype(int)
    self.first = np.concatenate([chain.along[:-1] for chain in self.chains]) if self.chains else empty[:, 0]
    self.halves = np.concatenate([chain.half[:-1] for chain in self.chains]) if self.chains else empty[:, 0]
    self.levels = np.concatenate([chain.levels[:-1] for chain in self.chains]) if self.chains else empty[:, 0]
    self.one_way = np.array([chain.one_way for chain in self.chains], bool)[self.owner]
    self.kinds = np.array([chain.kind for chain in self.chains], int)[self.owner]

  def around_point(self, point: np.ndarray):
    """Distance to each piece of road, and how far along its chain the nearest place is."""
    apart, along = _near(point[None], self.starts, self.ways, self.lengths)
    return apart[0], self.first + along[0]

  def ahead(self, chain: int, start: float, way: int, places: np.ndarray) -> np.ndarray:
    """Points of a chain ``places`` meters on from ``start``, following ``way``; NaN past its end."""
    line = self.chains[chain]
    at = start + way * places
    x, y = np.interp(at, line.along, line.points[:, 0]), np.interp(at, line.along, line.points[:, 1])
    out = (at < -1e-6) | (at > line.along[-1] + 1e-6)
    x[out] = y[out] = np.nan
    return np.stack((x, y), axis=1)

  # What of it is drawn

  def drawing(self, own: int, start: float, way: int, half: float | None, lanes: int) -> dict:
    """The roads as the screen needs them; see ``mapped.py``. ``half`` and ``lanes`` are what the cameras see of our own side."""
    self._measure(own, start, way, half)
    order = sorted(range(len(self.chains)), key=lambda number: self._rank(number, own))
    roads = []
    for number in order:
      if len(roads) >= MOST_ROADS:
        break
      chain = self.chains[number]
      if chain.tunnel and number != own:
        continue
      count = max(int(math.ceil(chain.along[-1] / SPACING)), 1) + 1
      at = np.linspace(0, chain.along[-1], count)
      points = np.stack((np.interp(at, chain.along, chain.points[:, 0]), np.interp(at, chain.along, chain.points[:, 1])), axis=1)
      wide, high = np.interp(at, chain.along, chain.half), chain.levels_at(at)
      there = self._belongs(points, wide, high, chain, own) if number != own else np.ones(count, bool)
      if not there.any():
        continue
      paint = self._paint(number, points, wide, chain)
      mask = [int(a) << 3 | int(b) << 2 | int(c) << 1 | int(d) for a, b, c, d in zip(there, *paint, strict=True)]
      first, last = np.flatnonzero(there)[[0, -1]]
      keep = slice(max(first - 1, 0), last + 2)
      ramp = chain.kind in LINKS
      small, lane = chain.kind >= SERVICE and not ramp, STREETS < chain.kind < SERVICE
      counted = self._lanes(chain, at, number == own, start, lanes)
      flags = int(number == own) | chain.opposite << 1 | chain.one_way << 2 | ramp << 3 | small << 4 | lane << 5
      roads.append({"f": flags, "n": counted[keep].tolist(),
                    "p": np.rint(points[keep] * 10).astype(int).ravel().tolist(), "w": np.rint(wide[keep] * 10).astype(int).tolist(),
                    "m": "".join(f"{value:x}" for value in mask[keep])})
    return {"id": self.number, "roads": roads, "lights": self._lights(own, start, way), "walks": self._walks(own)}

  @staticmethod
  def _lanes(chain: Chain, at: np.ndarray, own: bool, start: float, seen: int) -> np.ndarray:
    """Lanes at places along a road. ``seen`` is what the cameras count on our side: they are right about our road here, and
    the map says how that changes farther on."""
    lanes = chain.lanes_at(at)
    if chain.one_way:
      if own and seen:
        return np.where((lanes == 0) | (lanes == chain.lanes_at(np.array([start]))[0]), seen, lanes)
      return np.where(lanes == 0, seen, lanes) if chain.opposite else lanes
    if own and seen and (here := int(chain.lanes_at(np.array([start]))[0])) and here > 1 and here // 2 != seen:
      return np.where(lanes == here, 2 * seen + here % 2, lanes)
    return lanes

  def _rank(self, number: int, own: int) -> float:
    if number == own:
      return -1e9
    chain = self.chains[number]
    apart, _ = _near(self.around[None], chain.points[:-1], chain.ways, chain.lengths)
    return float(apart.min()) + (60.0 if chain.kind == SERVICE else 0.0) - (40.0 if chain.opposite else 0.0)

  def _measure(self, own: int, start: float, way: int, half: float | None) -> None:
    """Which chain is the other side of our road, and widths: as seen for our road and its other side, and never into each other."""
    ours = self.chains[own]
    here, heading = self.ahead(own, start, way, np.zeros(1))[0], self.heading(own, start) * way
    for number, chain in enumerate(self.chains):
      chain.opposite = False
      if number == own or not ours.one_way or not chain.one_way:
        continue
      apart, _ = _near(here[None], chain.points[:-1], chain.ways, chain.lengths)
      nearest = int(apart[0].argmin())
      same = chain.name == ours.name and bool(ours.name) or chain.kind == ours.kind
      chain.opposite = bool(same and apart[0, nearest] < 70 and float(chain.ways[nearest] @ heading) < -0.85)
    if half is not None:
      here = int(ours.lanes_at(np.array([start]))[0])
      for number, chain in enumerate(self.chains):
        if number == own and here:
          # As wide as it is seen here, and as many lanes wider or narrower as the map says farther on.
          chain.half = np.clip(half + np.where(chain.lanes > 0, chain.lanes - here, 0) * LANE / 2, 2.8, 22.0)
        elif number != own and (chain.lanes > 0).all():
          continue
        elif number == own or chain.opposite or chain.name == ours.name and ours.name and chain.one_way == ours.one_way:
          chain.half = np.clip(np.full(len(chain.half), half), 2.8, 11.0)
    # Two sides of one road, drawn nearer to each other than they are wide, share what there is.
    for number, chain in enumerate(self.chains):
      others = self.one_way & (self.owner != number)
      if not chain.one_way or not others.any():
        continue
      apart, _ = _near(chain.points, self.starts[others], self.ways[others], self.lengths[others])
      ways = np.concatenate((chain.ways, chain.ways[-1:]))
      facing = ways @ self.ways[others].T < -0.8
      nearest = np.where(facing, apart, np.inf).min(axis=1)
      chain.half = np.minimum(chain.half, np.maximum(nearest / 2 - 0.35, 1.6))
    self._index()

  def heading(self, chain: int, start: float) -> np.ndarray:
    line = self.chains[chain]
    return line.ways[int(np.clip(np.searchsorted(line.along, start, "right") - 1, 0, len(line.ways) - 1))]

  def _belongs(self, points: np.ndarray, wide: np.ndarray, levels: np.ndarray, chain: Chain, own: int) -> np.ndarray:
    """Which points of another road are drawn. Only what a driver sees as part of the road ahead: the other side of it, what
    joins or crosses it for some way, and what runs right along it. Streets behind the houses would seem to lie across the
    view, and so would a bridge over us, as everything is drawn on one plane."""
    if chain.opposite:
      return np.ones(len(points), bool)
    there = np.zeros(len(points), bool)
    far = SIDE_STREET if chain.kind != SERVICE else SIDE_AISLE if self.chains[own].kind == SERVICE else SIDE_DRIVEWAY
    for road in (self.chains[own], *(other for other in self.chains if other.opposite)):
      apart, along = _near(points, road.points[:-1], road.ways, road.lengths)
      nearest = apart.argmin(axis=1)
      rows = np.arange(len(points))
      edge = apart[rows, nearest] - road.half[nearest]  # from this road's line to the other's edge
      if edge.min() > 60:
        continue
      same = abs(levels - road.levels[nearest]) < 0.5
      if chain.kind != SERVICE:
        ways = np.gradient(points, axis=0)
        ways /= np.maximum(np.hypot(ways[:, 0], ways[:, 1]), 1e-6)[:, None]
        # Along ours, not only for a moment where it bends.
        beside = same & (edge - wide < BESIDE) & (abs((ways * road.ways[nearest]).sum(axis=1)) > 0.94)
        there |= beside & (np.convolve(beside, np.ones(7), "same") >= 6)
      # The road's points are some meters apart; between them it may cross without a point on our road.
      crosses = self._meets(points, road, along[rows, nearest], nearest, edge)
      places = np.arange(len(points)) * float(chain.along[-1]) / max(len(points) - 1, 1)
      passes = places[crosses & ~same]  # over or under us; a short bridge ends right beside our road, and joins it there no more than above it
      for place in np.flatnonzero(crosses & same).tolist():
        if len(passes) and abs(passes - places[place]).min() < BRIDGE_ENDS:
          continue
        there |= (abs(places - places[place]) - max(edge[place], 0.0) < far + road.half[nearest[place]] * 2) & (edge < far)
      there &= same | (edge > 25)
    return there

  @staticmethod
  def _meets(points: np.ndarray, road: Chain, along: np.ndarray, nearest: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """The points at which a road joins or crosses another: its surface reaches the other's, or its line changes sides."""
    meets = edge < TOUCHES  # streets end at the middle of what they join
    foot = road.points[nearest] + road.ways[nearest] * along[:, None]
    off = points - foot
    side = np.sign(road.ways[nearest][:, 0] * off[:, 1] - road.ways[nearest][:, 1] * off[:, 0])
    changes = (side[1:] * side[:-1] < 0) & (np.minimum(edge[1:], edge[:-1]) < SPACING)
    return meets | np.append(changes, False)

  def _paint(self, number: int, points: np.ndarray, wide: np.ndarray, chain: Chain):
    """Where its left edge, middle line and right edge are to be seen: not across other roads. (3 x n)"""
    steps = np.gradient(points, axis=0)
    steps /= np.maximum(np.hypot(steps[:, 0], steps[:, 1]), 1e-6)[:, None]
    side = np.stack((-steps[:, 1], steps[:, 0]), axis=1) * wide[:, None]
    others = (self.owner != number) & (self.levels[:] == np.median(chain.levels))
    if chain.kind != SERVICE:
      others &= self.kinds != SERVICE  # a driveway does not interrupt a street's lines, except that its curb is lowered
    if not others.any():
      return np.ones((3, len(points)), bool)
    spots = np.concatenate((points + side, points, points - side))
    apart, _ = _near(spots, self.starts[others], self.ways[others], self.lengths[others])
    covered = (apart < self.halves[others] + 0.4).any(axis=1).reshape(3, -1)
    if not chain.one_way:
      covered[1] |= covered[0] & covered[2]
    return ~covered

  def _lights(self, own: int, start: float, way: int) -> list[list[float]]:
    """Traffic lights our road comes to: one for each junction, at its right side, with the direction we come from."""
    ours = self.chains[own]
    if not len(self.signals):
      return []
    apart, along = _near(self.signals, ours.points[:-1], ours.ways, ours.lengths)
    nearest = apart.argmin(axis=1)
    rows = np.arange(len(self.signals))
    places = (ours.along[:-1][nearest] + along[rows, nearest] - start) * way
    close = apart[rows, nearest] < np.interp(ours.along[:-1][nearest], ours.along, ours.half) + (12.0 if ours.one_way else 4.0)
    found, last = [], -1e9
    for place in np.sort(places[close]).tolist():
      if place - last > 28:
        at = start + way * place
        x, y = np.interp(at, ours.along, ours.points[:, 0]), np.interp(at, ours.along, ours.points[:, 1])
        ahead = self.heading(own, at) * way
        half = float(np.interp(at, ours.along, ours.half)) + 0.8
        found.append([round(float(x + ahead[1] * half), 1), round(float(y - ahead[0] * half), 1), round(math.atan2(ahead[1], ahead[0]), 2)])
      last = place
    return found

  def _walks(self, own: int) -> list[list[float]]:
    """Crosswalks over our road and at its junctions."""
    ours = self.chains[own]
    near = [walk for walk in self.walks if 3.0 < np.hypot(*(walk[1] - walk[0])) < 40 and np.hypot(*(walk.mean(axis=0) - self.around)) < 130 and
            _near(walk.mean(axis=0)[None], ours.points[:-1], ours.ways, ours.lengths)[0].min() < float(ours.half.max()) + 12.0]
    return [[round(float(value), 1) for value in walk.ravel()] for walk in near[:16]]


@dataclass
class View:
  """What the cameras see of our road, all to the left of the car: where its middle should be, how it runs ahead, how wide it is."""
  yellow: float | None = None  # the line that divides us from oncoming traffic
  edges: tuple[float | None, float | None] = (None, None)
  heading: float = 0.0  # its direction beside the car
  path_x: np.ndarray = field(default_factory=lambda: np.zeros(0))  # where it goes
  path_y: np.ndarray = field(default_factory=lambda: np.zeros(0))
  road: bool = False  # there is one to be seen
  lanes: int = 0  # of our side
  turning: bool = False  # the car is about to leave it


@dataclass
class Match:
  chain: int
  start: float  # m along it
  way: int  # 1 when the car goes the way it runs
  aside: float  # m the road's line is left of the car
  heading: float  # the road's direction from the car's
  cost: float


class RoadMap:
  """Where the car is on the map, and whether the map can be believed. ``load(key)`` gives a stored tile or None, and
  ``missing()`` a reason why there may be none."""

  def __init__(self, load: Callable[[TileKey], Detail | None], missing: Callable[[], str] | None = None, counted=None):
    self._counted = counted or (lambda latitude, longitude, reach: None)  # see StateRoads.counted
    self._load, self._missing = load, missing or (lambda: "no map downloaded here")
    self._asked, self._answer = -1e9, ""
    self._tiles: dict[TileKey, Detail | None] = {}
    self._retry: dict[TileKey, float] = {}
    self.anchor: tuple[float, float] | None = None
    self.place = np.zeros(2)
    self.heading = 0.0
    self.speed = 0.0
    self._heading_known = False
    self._fix_age = 1e9
    self.doubt = 1e3  # m the place may be off
    self._odd: tuple[float, np.ndarray] | None = None  # since when fixes say another place, and where they put us then
    self._driven = np.zeros(3)  # x, y and heading by speed and turning alone, from wherever this began
    self._began: tuple[np.ndarray, np.ndarray] | None = None  # that, and the place the GPS gave, a while ago
    self._stamp = 0
    self.bias = np.zeros(2)  # what has to be added to the GPS place to fit the map to the cameras
    self.twist = 0.0
    self.clock = 0.0
    self.roads: Roads | None = None
    self.match: Match | None = None
    self.score = 0.0
    self.state, self.why = OFF, "no position yet"
    self._judged, self._reason = 0.0, ""
    self.picture: dict | None = None  # the newest drawing
    self._half: float | None = None
    self._lanes = 0
    self._made_for: tuple = ()
    self._number = 0
    self._loaded: frozenset = frozenset()
    self._sent = -1
    self._sent_at = -1e9
    self._seen_road = 0.0
    self._need = 0.0  # m the map would have to move sideways to fit

  # Where the car is

  @property
  def placed(self) -> bool:
    """Whether it is known where the car is and which way it points."""
    return self._heading_known and self._fix_age < GPS_KEEPS and self.doubt < SURE_ENOUGH

  def move(self, speed: float, turn: float, dt: float) -> None:
    self.clock += dt
    self.speed = speed
    self._fix_age += dt
    self.doubt = min(self.doubt + DRIFTS[0] * dt + DRIFTS[1] * abs(speed) * dt, 1e3)
    middle = self.heading + turn * dt / 2
    self.place += np.array((math.cos(middle), math.sin(middle))) * speed * dt
    middle = self._driven[2] + turn * dt / 2
    self._driven += (math.cos(middle) * speed * dt, math.sin(middle) * speed * dt, turn * dt)
    self.heading = turned(self.heading + turn * dt)

  def fix(self, stamp: int, latitude: float, longitude: float, bearing: float | None, age: float = 0.0, accuracy: float = GOOD_FIX) -> None:
    """A GPS fix, ``age`` seconds old and good to ``accuracy`` meters. ``bearing`` is in degrees from north, clockwise."""
    if stamp == self._stamp or not all(map(math.isfinite, (latitude, longitude))) or abs(latitude) > 84:
      return
    self._stamp = stamp
    if self.anchor is None or self._far(latitude, longitude):
      self._drop((latitude, longitude))
    scale = meters_per_tile(self.anchor[0])
    x, y = world_xy(latitude, longitude)
    ax, ay = world_xy(*self.anchor)
    seen = np.array(((x - ax) * scale, (ay - y) * scale))
    if bearing is not None and math.isfinite(bearing) and self.speed > FIRST_BEARING:
      way = turned(math.radians(90 - bearing))
      if not self._heading_known:
        self.heading, self._heading_known = way, True
      else:
        self.heading = turned(self.heading + turned(way - self.heading) * (1 - math.exp(-0.1 / BEARING_SETTLES)) * min(GOOD_FIX / max(accuracy, 0.1), 1.0))
    elif not self._heading_known:
      self._first_way(seen, accuracy)
    seen += np.array((math.cos(self.heading), math.sin(self.heading))) * self.speed * min(max(age, -LATEST), LATEST)
    error = max(accuracy, GOOD_FIX) if math.isfinite(accuracy) else 25.0
    if error > ROUGH * self.doubt:
      return  # speed and turning know better for now
    off = seen - self.place
    if float(np.hypot(*off)) > OUTLIER * (error + min(self.doubt, 60.0)):
      # The GPS says that we are somewhere else at once: most often it is wrong, and when it is not, the next ones say the same.
      since, where = self._odd or (self.clock, off)
      if np.hypot(*(off - where)) > 2 * OUTLIER * error:
        since, where = self.clock, off
      self._odd = since, where
      if self.clock - since < INSISTS:
        return
      self.place, self.doubt, self.score, self._odd = seen, error, 0.0, None
      self.bias[:] = 0.0
    elif self.doubt > 4 * error:
      self.place, self.doubt, self._odd = seen, error, None
    else:
      # Standing still the GPS wanders, and the car does not.
      self._odd = None
      settles = (GPS_SETTLES if self.speed > 1 else 8.0) * max(error / max(GOOD_FIX, self.doubt), 1.0) ** 2
      part = 1 - math.exp(-min(self._fix_age, 1.0) / settles)
      self.place = self.place + off * part
      self.doubt += (max(error, 1.0) - self.doubt) * part if error < self.doubt else 0.0
    self._fix_age = 0.0

  def _first_way(self, seen: np.ndarray, accuracy: float) -> None:
    """The direction from where the car has come to, for as long as it is too slow for the GPS to tell."""
    if self._began is None or accuracy > 2 * GOOD_FIX:
      self._began = (self._driven.copy(), seen.copy()) if accuracy <= 2 * GOOD_FIX else self._began
      return
    before, place = self._began
    way, went = seen - place, self._driven - before
    far, driven = float(np.hypot(*way)), float(np.hypot(*went[:2]))
    if far > FIRST_WAY and 0.7 < far / max(driven, 1.0) < 1.4:
      # The same way, once as the wheels and once as the GPS saw it.
      self.heading, self._heading_known = turned(math.atan2(way[1], way[0]) - math.atan2(went[1], went[0]) + self._driven[2]), True
    elif driven > 3 * FIRST_WAY:
      self._began = None  # one of the two places was wrong

  def _far(self, latitude: float, longitude: float) -> bool:
    x, y = world_xy(latitude, longitude)
    ax, ay = world_xy(*self.anchor)
    return math.hypot(x - ax, y - ay) > 6  # tiles, some 12 km: numbers stay small

  def _drop(self, anchor: tuple[float, float]) -> None:
    if self.anchor is not None:
      # The same place, counted from a new anchor.
      scale = meters_per_tile(anchor[0])
      (x, y), (ax, ay) = world_xy(*anchor), world_xy(*self.anchor)
      moved = np.array(((x - ax) * scale, (ay - y) * scale))
      self.place = self.place - moved
      self._began = None
    self.anchor, self.roads, self.match, self.picture = anchor, None, None, None
    self._made_for = ()

  # The map around it

  def _tile(self, key: TileKey) -> Detail | None:
    held = self._tiles.get(key)
    if (held is None or held.day == 0) and self.clock >= self._retry.get(key, -1.0):  # day 0: made from a state map, until Mapbox's is here
      self._tiles[key] = self._load(key) or held
      self._retry[key] = self.clock + (5.0 if self._tiles[key] is None else 20.0)
    return self._tiles.get(key)

  def _around(self) -> None:
    """Make a new piece of map when the car has come far enough on the last one, or more tiles have arrived."""
    scale = meters_per_tile(self.anchor[0])
    ax, ay = world_xy(*self.anchor)
    n = float(1 << DATA_ZOOM)
    x, y = ax + self.place[0] / scale, ay - self.place[1] / scale
    latitude = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    keys = tiles_in_radius(latitude, x / n * 360 - 180, REACH * 1.45)
    found = {key: tile for key in keys if (tile := self._tile(key)) is not None}
    loaded = frozenset((key, tile.day) for key, tile in found.items())
    if len(self._tiles) > 24:
      self._tiles = {key: tile for key, tile in self._tiles.items() if key in found}
      self._retry = {key: when for key, when in self._retry.items() if key in keys}
    if self.roads is not None and loaded == self._loaded and np.hypot(*(self.place - self.roads.around)) < AGAIN:
      return
    held = self._held_points()
    self._loaded = loaded
    self._number += 1
    counts = self._counted(latitude, x / n * 360 - 180, REACH * 1.5) if found else None
    self.roads = Roads(found, self.anchor, self.place.copy(), self._number, counts) if found else None
    self._made_for = ()
    self.match = self._again(held)

  def _held_points(self):
    if self.roads is None or self.match is None:
      return None
    chain = self.roads.chains[self.match.chain]
    return self.roads.ahead(self.match.chain, self.match.start, self.match.way, np.zeros(1))[0], self.roads.heading(self.match.chain, self.match.start) * \
           self.match.way, chain.one_way

  def _again(self, held) -> Match | None:
    """The road the car was on, in a new piece of map."""
    if held is None or self.roads is None or not len(self.roads.starts):
      return None
    point, way, one_way = held
    apart, along = self.roads.around_point(point)
    cost = apart + 20 * (1 - abs(self.roads.ways @ way)) + 5.0 * (self.roads.one_way != one_way)
    best = int(cost.argmin())
    if cost[best] > 3:
      return None
    return Match(int(self.roads.owner[best]), float(along[best]), 1 if self.roads.ways[best] @ way >= 0 else -1, 0.0, 0.0, 0.0)

  # Whether they agree

  def update(self, view: View, dt: float) -> None:
    """Compare with what the cameras see now."""
    if self.anchor is None or self._fix_age > GPS_KEEPS:
      return self._off("no GPS")
    if self.doubt > SURE_ENOUGH:
      return self._off("GPS too inexact")
    if not self._heading_known:
      return self._off("waiting for a direction")
    self._around()
    if self.roads is None:
      if self.clock - self._asked > 5:
        self._asked, self._answer = self.clock, self._missing()
      return self._off(self._answer)
    self._seen_road += (float(view.road) - self._seen_road) * (1 - math.exp(-dt / 1.0))
    self.bias *= math.exp(-dt / 90)
    # What the cameras say is only how far to the side the road is. Along it the GPS is better than what was learned on another road.
    way = np.array((math.cos(self.heading), math.sin(self.heading)))
    self.bias -= way * float(way @ self.bias) * (1 - math.exp(-dt / ALONG_FORGETS))
    match = self._find(view)
    if match is None:
      if self._seen_road < 0.5:
        return self._off("no mapped road here")  # such as on a parking lot
      self.match = None
      return self._judge(-1.0, "a road is seen that is not on the map", dt)
    self.match = match
    if view.turning:
      return self._judge(0.0, self._reason, dt)
    self._fit(view, dt)
    good, why = self._compare(view)
    self._learn(view, dt)
    return self._judge(good, why, dt)

  def _off(self, why: str) -> None:
    self.state, self.why, self.score = OFF, why, 0.0
    self._judged, self._reason = 0.0, ""
    self.match = None

  def _judge(self, good: float, why: str, dt: float) -> None:
    self.score = min(max(self.score + good * dt * (0.8 if good > 0 else 1.1), 0.0), 1.0)
    self._judged += dt
    if good < 0:
      self._reason = why
    if self.score >= AGREE_AT:
      self.state = AGREES
    elif self.score <= DISAGREE_AT and (self.state != OFF or self._judged > DECIDES):
      self.state = CONFLICT
      if self.score <= 0:  # start over from the GPS place alone
        self.bias *= math.exp(-dt / 2.0)
        self.twist *= math.exp(-dt / 2.0)
    self.why = {AGREES: "", CONFLICT: self._reason or why, OFF: "comparing"}[self.state]

  def _find(self, view: View) -> Match | None:
    """The road the car is on: near, in its direction, and preferably still the same one."""
    roads = self.roads
    if not len(roads.starts):
      return None
    place = self.place + self.bias
    apart, along = roads.around_point(place)
    heading = np.array((math.cos(self.heading), math.sin(self.heading)))
    forward, across = roads.ways @ heading, roads.ways @ np.array((-heading[1], heading[0]))
    # The road's direction from the car's, the way the car goes. One-way roads are only driven one way.
    way = np.where(forward >= 0, 1, -1)
    off = np.arctan2(across * way, abs(forward)) - view.heading
    usable = (apart < SEARCH) & (abs(off) < WITHIN) & ~(roads.one_way & (forward < 0))
    if not usable.any():
      return None
    cost = (np.maximum(apart - roads.halves, 0.0) / 4.0) ** 2 + (apart / 9.0) ** 2 + (off / math.radians(10)) ** 2
    cost += np.where((roads.kinds == SERVICE) & (self.speed > 14), 6.0, 0.0) + np.where((roads.kinds > STREETS) & (self.speed > 24), 3.0, 0.0)
    if self.match is not None:
      cost = np.where(roads.owner == self.match.chain, cost - 2.5 - (6.0 if self._fix_age > STAYS_ON or self.doubt > 2 * GOOD_FIX else 0.0), cost)
    cost = np.where(usable, cost, np.inf)
    best = int(cost.argmin())
    if apart[best] > LOST + roads.halves[best]:
      return None
    chain, start = int(roads.owner[best]), float(along[best])
    point = roads.ahead(chain, start, 1, np.zeros(1))[0] - place
    aside = float(-heading[1] * point[0] + heading[0] * point[1])
    return Match(chain, start, int(way[best]), aside, float(np.arctan2(across[best] * way[best], abs(forward[best]))), float(cost[best]))

  def _middle(self, view: View) -> tuple[float, float] | None:
    """Where the cameras put the road's own line, to the left of the car, and how much that is worth."""
    chain = self.roads.chains[self.match.chain]
    left, right = view.edges
    if chain.one_way:
      if left is not None and right is not None and 4.0 < left - right < 26:
        return (left + right) / 2, 1.0
      return None
    if view.yellow is not None:
      return view.yellow, 1.0
    if left is not None and right is not None and 5.0 < left - right < 26:
      return (left + right) / 2, 0.6
    return None

  def _fit(self, view: View, dt: float) -> None:
    """Move and turn the map to where the cameras see the road."""
    match, chain = self.match, self.roads.chains[self.match.chain]
    middle = self._middle(view)
    if middle is not None:
      need, worth = middle[0] - match.aside, middle[1]
    else:
      # At least the car is on the road, and on its own side of it.
      half = float(np.interp(match.start, chain.along, chain.half))
      low, high = (-half + 1.2, half - 1.2) if chain.one_way else (0.9, max(half - 1.0, 1.4))
      need, worth = min(max(match.aside, low), high) - match.aside, 0.5
    self._need = need
    if abs(need) < BIAS_MOST:
      step = need * worth * (1 - math.exp(-dt / 0.8))
      # Left of the car on the map is where the road has to go; so the car has to go the other way.
      side = np.array((-math.sin(self.heading), math.cos(self.heading)))
      self.bias = self.bias - side * step
      match.aside += step
      size = float(np.hypot(*self.bias))
      if size > BIAS_MOST:
        self.bias *= BIAS_MOST / size
    off = view.heading - match.heading
    self.twist += (min(max(off, -TWIST_MOST), TWIST_MOST) - self.twist) * (1 - math.exp(-dt / 1.5))

  def pose(self) -> tuple[float, float, float]:
    """The car on the map as it is drawn."""
    x, y = self.place + self.bias
    return float(x), float(y), turned(self.heading - self.twist)

  def to_car(self, points: np.ndarray) -> np.ndarray:
    x, y, heading = self.pose()
    c, s = math.cos(heading), math.sin(heading)
    dx, dy = points[..., 0] - x, points[..., 1] - y
    return np.stack((c * dx + s * dy, c * dy - s * dx), axis=-1)

  def _compare(self, view: View) -> tuple[float, str]:
    match = self.match
    if abs(self._need) > BIAS_MOST:
      return -1.0, f"road {abs(self._need):.0f} m beside where it is seen"
    if abs(view.heading - match.heading) > math.radians(14):
      return -1.0, "road runs another way than seen"
    if len(view.path_x) < 2 or not view.road:
      # Behind a truck at a light there is little to see, and nothing has changed.
      return 0.3 if self._seen_road > 0.2 else 0.0 if self.speed < 4 else -0.15, "no road seen"
    last = float(min(view.path_x[-1], 95.0))
    places = np.arange(8.0, max(last, 9.0), 8.0)
    line = self.to_car(self.roads.ahead(match.chain, match.start, match.way, np.arange(0.0, last + 25.0, 5.0)))
    line = line[np.isfinite(line[:, 0])]
    if len(line) < 2 or (np.diff(line[:, 0]) <= 0).any():
      line = line[:int(np.argmax(np.diff(line[:, 0], append=-1.0) <= 0)) + 1]
    if len(line) < 2:
      return 0.0, "road ends here"
    places = places[places < line[-1, 0]]
    if not len(places):
      return 0.3, ""
    mapped = np.interp(places, line[:, 0], line[:, 1]) - np.interp(0.0, line[:, 0], line[:, 1])
    seen = np.interp(places, view.path_x, view.path_y) - np.interp(0.0, view.path_x, view.path_y)
    worst = float((abs(mapped - seen) / (1.0 + 0.03 * places + 0.0004 * places ** 2)).max())
    if worst > 1.35:
      return -1.0, "road bends differently than seen"
    return 1.0 if worst < 1.0 else 0.0, ""

  def _learn(self, view: View, dt: float) -> None:
    """How wide our road is and how many lanes our side has, for what is out of sight."""
    left, right = view.edges
    if left is not None and right is not None and 5.0 < left - right < 24:
      half = (left - right) / 2
      self._half = half if self._half is None or abs(half - self._half) > 3 else self._half + (half - self._half) * (1 - math.exp(-dt / 4))
    if view.lanes:
      self._lanes = view.lanes

  # What others want to know

  def drawing(self) -> dict | None:
    """The piece of map to draw, made anew when it changed."""
    if self.state != AGREES or self.match is None:
      return None
    half = None if self._half is None else round(self._half * 2) / 2
    made_for = self.roads.number, self.match.chain, half, self._lanes
    if made_for != self._made_for:
      first = self._made_for[:2] != made_for[:2]
      if first or self.picture is None or self.clock - self._sent_at > 4:
        self._made_for = made_for
        self.picture = self.roads.drawing(self.match.chain, self.match.start, self.match.way, half, self._lanes)
        self._number += 1
        self.picture["id"] = self._number
    return self.picture

  def again(self) -> None:
    """The last report did not get through."""
    self._sent = -1

  def report(self) -> dict:
    """For the screen: the state, where the car is, and the roads once for each piece of map and again every few seconds."""
    result = {"state": self.state, "why": self.why}
    picture = self.drawing()
    if picture is not None:
      x, y, heading = self.pose()
      result["at"] = [round(x, 2), round(y, 2), round(heading, 4)]
      result["id"] = picture["id"]
      if picture["id"] != self._sent or self.clock - self._sent_at > 5:
        self._sent, self._sent_at = picture["id"], self.clock
        result["map"] = picture
    return result

  def way(self, x: float, y: float) -> tuple[float, int] | None:
    """The direction of the mapped road at a place given from the car, and which way its traffic goes; None beside every road."""
    if self.state != AGREES or self.roads is None:
      return None
    px, py, heading = self.pose()
    c, s = math.cos(heading), math.sin(heading)
    apart, _ = self.roads.around_point(np.array((px + c * x - s * y, py + s * x + c * y)))
    inside = apart - self.roads.halves
    best = int(inside.argmin())
    if inside[best] > 1.5:
      return None
    way = self.roads.ways[best]
    off = turned(math.atan2(way[1], way[0]) - heading)
    ours = 1 if abs(off) <= math.pi / 2 else -1
    if ours < 0:
      off = turned(off + math.pi)
    if self.roads.one_way[best]:
      return off, ours
    # Two-way: traffic keeps to the right of the road's line.
    start = self.roads.starts[best]
    across = way[0] * (py + s * x + c * y - start[1]) - way[1] * (px + c * x - s * y - start[0])  # left of the line, the way it runs
    if abs(across) < 0.8:
      return off, 0
    return off, -1 if across * ours > 0 else 1
