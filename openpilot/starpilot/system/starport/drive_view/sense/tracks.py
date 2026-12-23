"""Follows what the detector finds from picture to picture: where it is, how fast, what kind and which way it faces.

A box in a picture gives a direction exactly and a distance roughly: from where it touches the road, and
from how large it looks. Both are combined and smoothed on a map fixed to the road, so a parked car comes
to rest at one place while the comma drives past it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np

from openpilot.starpilot.system.starport.drive_view.boxes import overlap
from openpilot.starpilot.system.starport.drive_view.sense.fit import BODIES, BRICK, SIZES, outlines

LIGHT_HOUSING = 1.05  # m, a three-lamp traffic light
VEHICLES = ("car", "pickup", "van", "truck", "bus")
NEAR, FAR = 1.5, 95.0  # m from the camera within which anything is placed
WOBBLE = 0.0045  # radians the camera nods over bumps
FOUND_TWICE = 2
ACROSS = 0.15  # how surely it must look turned before it is drawn across the road
SURE_AFTER = 0.7  # s before a vehicle that does not seem to move is reported
SHAKE = 4.0  # m/s^2, how hard other traffic is expected to brake or speed up
MOVES = 2.0, 0.16  # m/s and share of our own speed something must seem to move with: a wrong distance makes parked cars drift too
WANDERS = 0.45  # how much of a distance's doubt changes from look to look; the rest is a lasting error that no waiting averages out
SIDEWAYS = 0.5  # m/s, how fast a vehicle may slip sideways
SPARE = 0.1  # m that two outlines may touch, all around
CLEAR = 62.0  # m
BEHIND = -45.0  # m, what was passed this long ago is forgotten
ALIKE = 0.22  # overlap of an expected and a found box that makes them one thing
SMALL = ("person", "bicycle", "motorcycle")
FORGET_SEEN, FORGET_UNSEEN = 0.65, 1.2  # s without a sighting where it should be visible, and for a moving one out of view
SAME = 8.5  # largest accepted mismatch between a sighting and a track


def turned(angle: float) -> float:
  return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Sighting:
  """One box, placed on the road relative to the car."""
  kind: str
  sure: float
  x: float
  y: float
  z: float
  along: float  # m, how unsure the distance is
  aside: float  # m, how unsure the position across the line of sight is
  across: float  # above 0 it looks as if it stands across the road, below 0 along it; 1 is certain
  other: tuple[float, float, float, float] | None = None  # x, y, along and aside if it is turned the other way
  box: tuple[float, float, float, float] | None = None  # in the picture
  scale: float = 1.0
  red: float = 0.0  # above 0 tail lights, below 0 headlights
  lamp: str = ""


@dataclass
class Track:
  id: int
  state: np.ndarray  # x, y and speed along both, on the fixed map
  cover: np.ndarray  # its covariance
  kinds: dict[str, float] = field(default_factory=dict)
  hits: int = 0
  born: float = 0.0
  seen: float = 0.0
  gone: float = 0.0  # s it should have been visible and was not
  sideways: float = 0.0  # above 0 it stands across the road
  facing: float = 0.0  # above 0 it faces the way we go
  moving: bool = False
  yaw: float = 0.0  # on the map
  z: float = 0.0
  lamp: str = ""
  lamp_votes: dict[str, float] = field(default_factory=dict)
  scale: float = 1.0  # its size against the usual one
  proof: float = 0.0  # how surely it was found, summed over sightings

  @property
  def kind(self) -> str:
    return max(self.kinds, key=lambda name: self.kinds[name])


@dataclass(frozen=True)
class Window:
  """The part of the picture that was looked at."""
  camera: object
  top: float
  bottom: float
  shift: float  # picture points the horizon is lower than the calibration says


class Tracker:
  def __init__(self):
    self.tracks: list[Track] = []
    self.place = np.zeros(2)
    self.heading = 0.0
    self.clock = 0.0
    self.speed = 0.0
    self._next = 1

  # Our own motion

  def move(self, speed: float, turn: float, dt: float) -> None:
    self.speed = speed
    middle = self.heading + turn * dt / 2
    self.place += np.array((math.cos(middle), math.sin(middle))) * speed * dt
    self.heading += turn * dt
    self.clock += dt
    for track in self.tracks:
      self._predict(track, dt)

  @staticmethod
  def _predict(track: Track, dt: float) -> None:
    state, cover = track.state, track.cover
    state[:2] += state[2:] * dt
    step = np.eye(4)
    step[0, 2] = step[1, 3] = dt
    noise = np.zeros((4, 4))
    shake = 0.05 if track.lamp or "light" in track.kinds else SHAKE
    for axis in (0, 1):
      noise[axis, axis], noise[axis + 2, axis + 2] = 0.25 * dt ** 4 + 0.02 * dt, dt * dt * shake * shake
      noise[axis, axis + 2] = noise[axis + 2, axis] = 0.5 * dt ** 3 * shake * shake
    noise[0, 0] += 0.0
    track.cover = step @ cover @ step.T + noise

  def _to_map(self, x: float, y: float) -> np.ndarray:
    c, s = math.cos(self.heading), math.sin(self.heading)
    return np.array((c * x - s * y, s * x + c * y)) + self.place

  def _to_car(self, point: np.ndarray) -> tuple[float, float]:
    dx, dy = point - self.place
    c, s = math.cos(self.heading), math.sin(self.heading)
    return float(c * dx + s * dy), float(-s * dx + c * dy)

  # Sightings

  def _outline(self, track: Track, window: Window) -> np.ndarray | None:
    """Where a track should be in this picture, cut off at its edges."""
    x, y = self._to_car(track.state[:2])
    length, _, _ = size = SIZES[track.kind]
    if x + length / 2 < 2.5:
      return None
    one = np.ones(1)
    box = outlines(window.camera, x * one, y * one, track.scale * one, (track.yaw - self.heading) * one, np.array([size]),
                   BODIES.get(track.kind, BRICK)[None], window.shift)[0]
    box = np.array((max(box[0], 0.0), max(box[1], window.top), min(box[2], window.camera.width), min(box[3], window.bottom)))
    return box if box[2] - box[0] > 3 and box[3] - box[1] > 3 else None

  @staticmethod
  def _alike(seen, expected) -> float:
    """How well two boxes in the picture agree: 1 the same, 0 different things. Small ones may be off by their own size."""
    wide, tall = seen[2] - seen[0], seen[3] - seen[1]
    if not 0.55 < tall / (expected[3] - expected[1]) < 1.8:
      return 0.0
    spare = max(14.0 - 0.2 * tall, 0.0)
    across = min(seen[2], expected[2]) - max(seen[0], expected[0]) + spare
    down = min(seen[3], expected[3]) - max(seen[1], expected[1]) + spare
    if across <= 0 or down <= 0:
      return 0.0
    both = min(across, wide + spare) * min(down, tall + spare)
    return both / ((wide + spare) * (tall + spare) + (expected[2] - expected[0] + spare) * (expected[3] - expected[1] + spare) - both)

  def update(self, sightings: list[Sighting], in_view, road_heading, center=None, dt: float = 0.2, window: Window | None = None) -> None:
    """``in_view(x, y)`` tells whether this picture shows a place, ``road_heading(x)`` the road's direction there, and
    ``center(x)`` how far left the yellow line is, beyond which traffic comes toward us."""
    pairs = []
    expected = {track.id: self._outline(track, window) for track in self.tracks if "light" not in track.kinds} if window is not None else {}
    for number, seen in enumerate(sightings):
      point, spread = self._measured(seen)
      for track in self.tracks:
        if seen.box is not None and track.id in expected:
          # Where it is in the picture is known far better than where it is on the road.
          if (box := expected[track.id]) is not None and (seen.kind in SMALL) == any(kind in SMALL for kind in track.kinds):
            alike = self._alike(seen.box, box)
            if alike > ALIKE:
              pairs.append((1 - alike, number, track))
          continue
        if ("light" in track.kinds) != (seen.kind == "light") or (seen.kind == "person") != ("person" in track.kinds):
          continue
        error = point - track.state[:2]
        cover = track.cover[:2, :2] + spread
        distance = float(error @ np.linalg.solve(cover, error)) + math.log(max(np.linalg.det(cover), 1e-6)) * 0.15
        # Far away the distance is so rough that two cars could swap: the direction decides.
        x, y = self._to_car(track.state[:2])
        apart = abs(math.atan2(seen.y, seen.x) - math.atan2(y, x)) * math.hypot(x, y)
        if distance < SAME and apart < 2.2 + 0.03 * math.hypot(x, y):
          pairs.append((distance, number, track))
    pairs.sort(key=lambda pair: pair[0])
    used, matched = set(), set()
    for _, number, track in pairs:
      if number not in used and track.id not in matched:
        used.add(number)
        matched.add(track.id)
        self._correct(track, sightings[number], road_heading, center)
    for number, seen in enumerate(sightings):
      if number not in used and seen.sure > {"bus": 0.45, "truck": 0.45, "person": 0.50}.get(seen.kind, 0.35):
        self._start(seen, road_heading, center)
    kept = []
    for track in self.tracks:
      x, y = self._to_car(track.state[:2])
      # A vehicle half out of the picture still shows its nose.
      if track.seen < self.clock and (in_view(x, y) or bool(track.kinds.keys() & set(VEHICLES)) and in_view(x + 2.0, y)):
        track.gone += dt
      hidden = self.clock - track.seen
      if (track.gone > (FORGET_SEEN if track.hits > 3 else 0.45) or not BEHIND < x < 125 or abs(y) > 45 or
          track.moving and hidden > FORGET_UNSEEN or track.hits < FOUND_TWICE and hidden > 0.6):
        continue
      kept.append(track)
    self.tracks = kept
    self._part()

  def _measured(self, seen: Sighting) -> tuple[np.ndarray, np.ndarray]:
    angle = math.atan2(seen.y, seen.x) + self.heading
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array(((c, -s), (s, c)))
    return self._to_map(seen.x, seen.y), axes @ np.diag((seen.along ** 2, seen.aside ** 2)) @ axes.T

  def _start(self, seen: Sighting, road_heading, center) -> None:
    point, spread = self._measured(seen)
    cover = np.zeros((4, 4))
    cover[:2, :2] = spread
    cover[2, 2] = cover[3, 3] = 0.01 if seen.kind == "light" else 200.0 if seen.kind in VEHICLES or seen.kind == "motorcycle" else 9.0
    track = Track(self._next, np.concatenate((point, np.zeros(2))), cover, born=self.clock, z=seen.z)
    self._next += 1
    self.tracks.append(track)
    self._describe(track, seen, road_heading, center)

  def _correct(self, track: Track, seen: Sighting, road_heading, center) -> None:
    if seen.other is not None and track.hits >= FOUND_TWICE and (track.sideways > ACROSS) != (seen.across > 0):
      # Where it stands depends on how it is turned, and the track knows that better than one picture.
      seen = replace(seen, x=seen.other[0], y=seen.other[1], along=seen.other[2], aside=seen.other[3])
    point, spread = self._measured(replace(seen, along=max(seen.along * WANDERS, 0.25)) if track.hits >= FOUND_TWICE else seen)
    gain = track.cover[:, :2] @ np.linalg.inv(track.cover[:2, :2] + spread)
    track.state = track.state + gain @ (point - track.state[:2])
    track.cover = track.cover - gain @ track.cover[:2]
    self._describe(track, seen, road_heading, center)

  def _describe(self, track: Track, seen: Sighting, road_heading, center) -> None:
    track.hits += 1
    track.proof += seen.sure
    track.seen, track.gone = self.clock, 0.0
    track.kinds = {kind: votes * 0.9 for kind, votes in track.kinds.items()}
    track.kinds[seen.kind] = track.kinds.get(seen.kind, 0.0) + seen.sure
    x, y = self._to_car(track.state[:2])
    track.z += (seen.z - track.z) * 0.2
    track.scale += (min(max(seen.scale, 0.88), 1.12) - track.scale) * (0.4 if track.hits < 4 else 0.1)
    if seen.kind == "light":
      if seen.lamp:
        track.lamp_votes = {lamp: votes * 0.55 for lamp, votes in track.lamp_votes.items()}
        track.lamp_votes[seen.lamp] = track.lamp_votes.get(seen.lamp, 0.0) + 1.0
        track.lamp = max(track.lamp_votes, key=lambda lamp: track.lamp_votes[lamp])
      return
    speed = float(np.hypot(*track.state[2:]))
    unsure = math.sqrt(max(track.cover[2, 2], track.cover[3, 3], 0.0))
    least = max(MOVES[0], MOVES[1] * abs(self.speed))
    if track.moving:
      track.moving = speed > 0.5 * least
    else:
      track.moving = track.hits >= 3 and speed > max(least, 2.0 * unsure)
    if not track.moving and self.clock - track.born > 0.8 and speed < 1.3 * least:
      # It does not seem to move: hold it still, so that the picture's small errors do not make it creep.
      gain = track.cover[:, 2:] @ np.linalg.inv(track.cover[2:, 2:] + np.eye(2) * 0.6)
      track.state = track.state - gain @ track.state[2:]
      track.cover = track.cover - gain @ track.cover[2:]
    road = road_heading(x)
    if track.moving and seen.kind != "person":
      # Wheels roll along the road or, for crossing traffic, straight across it; only a turning vehicle does neither.
      way = math.atan2(track.state[3], track.state[2]) - self.heading - road
      off = (way + math.pi / 4) % (math.pi / 2) - math.pi / 4
      if abs(off) < 0.5 or speed < 3.0:
        straight = self.heading + road + way - off
        aside = np.array((-math.sin(straight), math.cos(straight)))
        gain = track.cover[:, 2:] @ aside / (aside @ track.cover[2:, 2:] @ aside + SIDEWAYS ** 2)
        track.state = track.state - gain * (aside @ track.state[2:])
        track.cover = track.cover - np.outer(gain, aside @ track.cover[2:])
    if seen.kind in VEHICLES:
      track.sideways += (seen.across - track.sideways) * (0.5 if track.hits < 4 else 0.2)
    line = center(x) if center is not None else None
    beyond = line is not None and y > line + 0.6
    hint = 1.2 * seen.red + (-0.8 if beyond else 0.35)
    track.facing += (max(-1.0, min(1.0, hint)) - track.facing) * 0.25
    if track.moving:
      goal = math.atan2(track.state[3], track.state[2])
      for way in (road, road + math.pi):
        if abs(turned(goal - self.heading - way)) < 0.45:
          goal = way + self.heading
    elif track.sideways > ACROSS:
      goal = road + self.heading + (math.pi / 2 if y < 0 else -math.pi / 2)
    else:
      goal = road + self.heading + (0.0 if track.facing >= 0 else math.pi)
    change = turned(goal - track.yaw)
    track.yaw = goal if track.hits <= 3 or abs(change) > 2.2 else turned(track.yaw + 0.35 * change)

  def _part(self) -> None:
    """Two tracks of one vehicle, or two vehicles drawn into each other: keep the better known one."""
    order = sorted(self.tracks, key=lambda track: -track.hits)
    kept: list[Track] = []
    for track in order:
      if not any(self._same_place(track, other) for other in kept):
        kept.append(track)
    self.tracks = kept
    self._make_room()

  def _box(self, track: Track) -> tuple[float, float, float, float, float]:
    length, width, _ = SIZES[track.kind]
    return float(track.state[0]), float(track.state[1]), track.yaw, length * track.scale, width * track.scale

  def _make_room(self) -> None:
    """Vehicles cannot stand inside each other. Their directions are well known and their distances are not, so the one
    known worse slides along the line of sight, nearer or farther, until there is room."""
    vehicles = [track for track in self.tracks if track.kinds.keys() & set(VEHICLES)]
    vehicles.sort(key=lambda track: float(np.trace(track.cover[:2, :2])))
    for number, track in enumerate(vehicles):
      for other in vehicles[:number]:
        if not overlap(self._box(track), self._box(other), SPARE):
          continue
        ray = track.state[:2] - self.place
        reach = float(np.hypot(*ray))
        ray = ray / max(reach, 1.0)
        away = 1.0 if reach >= math.hypot(*(other.state[:2] - self.place)) else -1.0
        for _ in range(16):
          track.state[:2] += ray * away * 0.4
          if not overlap(self._box(track), self._box(other), SPARE):
            break

  def _same_place(self, one: Track, other: Track) -> bool:
    small = [any(kind in track.kinds for kind in ("person", "light", "bicycle", "motorcycle")) for track in (one, other)]
    if small[0] != small[1] or ("light" in one.kinds) != ("light" in other.kinds):
      return False
    (ax, ay), (bx, by) = self._to_car(one.state[:2]), self._to_car(other.state[:2])
    if small[0]:
      return math.hypot(ax - bx, ay - by) < 0.8
    # Distance is the rough part: two boxes in one direction, one just behind the other, are one vehicle.
    reach = math.hypot(ax, ay)
    aside = abs(turned(math.atan2(ay, ax) - math.atan2(by, bx))) * reach
    return aside < 1.1 and abs(reach - math.hypot(bx, by)) < 3.4 + 0.03 * reach

  def result(self, path=None) -> list[dict]:
    """What is known well enough to draw, relative to the car now. ``path(x)`` is where the driving model means to
    drive, or None past its end: nothing can stand there, so a "parked car" there is paint or a shadow."""
    shown = []
    c, s = math.cos(self.heading), math.sin(self.heading)
    for track in self.tracks:
      if track.proof < 1.0 or track.hits < FOUND_TWICE or "light" in track.kinds and (track.hits < 3 or not track.lamp):
        continue
      if track.kinds.keys() & set(VEHICLES) and not track.moving and self.clock - track.born < SURE_AFTER:
        continue  # which way it faces shows from how it moves
      x, y = self._to_car(track.state[:2])
      if "light" not in track.kinds and math.hypot(x, y) > CLEAR and abs(y) > 12:
        continue  # a parking lot far away: too small in the picture to be placed well
      if x < BEHIND or (track.moving or "light" in track.kinds) and self.clock - track.seen > FORGET_UNSEEN + 0.3:
        continue  # also while the detector rests and nothing is cleared away
      if path is not None and not track.moving and "light" not in track.kinds and x > 2 and (through := path(x + 6.0)) is not None and abs(y - through) < 1.2:
        continue
      vx, vy = track.state[2:]
      if not track.moving and (track.hits < 4 or math.hypot(vx, vy) < 0.6 * max(MOVES[0], MOVES[1] * abs(self.speed))):
        vx = vy = 0.0
      shown.append({"id": track.id, "kind": track.kind, "x": round(x, 2), "y": round(y, 2), "z": round(track.z, 2),
                    "yaw": round(turned(track.yaw - self.heading), 3), "vx": round(float(c * vx + s * vy), 2),
                    "vy": round(float(-s * vx + c * vy), 2), "moving": track.moving,
                    "lamp": track.lamp, "scale": round(track.scale, 3), "sure": round(min(track.hits / 4, 1.0), 2)})
    return shown
