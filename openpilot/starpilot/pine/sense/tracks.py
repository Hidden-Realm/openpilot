"""Follows what the detector finds from picture to picture: where it is, how fast, what kind and which way it faces.

A box in a picture gives a direction exactly and a distance roughly: from where it touches the road, and
from how large it looks. Both are combined and smoothed on a map fixed to the road, so a parked car comes
to rest at one place while the comma drives past it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np

from openpilot.starpilot.pine.boxes import NOSE, overlap
from openpilot.starpilot.pine.sense.fit import BODIES, BRICK, EIGHTH, SIZES, outlines

LIGHT_HOUSING = 1.05  # m, a three-lamp traffic light
VEHICLES = ("car", "pickup", "van", "truck", "bus")
NEAR, FAR = 1.5, 95.0  # m from the camera within which anything is placed
WOBBLE = 0.0045  # radians the camera nods over bumps
FOUND_TWICE = 2
AT_ONCE = 0.75  # how sure a first look must be for a vehicle to be drawn without a second one
SURE_AFTER = 0.35  # s before a vehicle that does not seem to move is reported, unless it is clear which way it faces
# How a vehicle is turned is one of eight directions, counted to the left from the road's own: 0 the road's way, 2 across it, 4 against it.
USUAL = np.array((0.0, -3.0, -1.4, -3.6, -0.6, -3.6, -1.4, -3.0))  # how likely each is before looking, as logarithms
AGAINST, WITH = np.array((-3.0, -0.6, 0.0, 0.6, 0.6, 0.6, 0.0, -0.6)), np.array((0.4, 0.2, 0.0, -1.0, -2.2, -1.0, 0.0, 0.2))  # known one-way traffic
RARELY_SLANTED = np.array((0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0))  # the more so the faster the traffic is, going by our own speed
HOLD = 0.8  # how much of what earlier pictures said counts in the next one
STAY = 0.8  # how much likelier another direction must be to turn a vehicle around
CLEARLY = 1.5
SHAKE = 4.0  # m/s^2, how hard other traffic is expected to brake or speed up
MOVES = 2.0, 0.16  # m/s and share of our own speed something must seem to move with: a wrong distance makes parked cars drift too
WANDERS = 0.85  # how much of a distance's doubt changes from look to look; the rest is a lasting error that no waiting averages out
SIDEWAYS = 0.5  # m/s, how fast a vehicle may slip sideways
SPARE = 0.1  # m that two outlines may touch, all around
CLEAR = 62.0  # m
BEHIND = -45.0  # m, what was passed this long ago is forgotten
FAR_BEHIND = -120.0  # m, the same while a rear camera sees it
REAR_LATE = 1.0  # s after which a rear camera's last word counts for nothing
REAR_MISSES = 0.7  # s without a word about a moving vehicle where the rear camera would see it, after which it is gone
REAR_EDGE = math.radians(7), 2.0  # inside the edge of its picture, and m behind it, from where it surely would
SAME_BEHIND = 4.0, 1.2, 2.0  # m along the road, and more per second out of sight, and m to the side: the one that was there before
ROUGH_BEHIND = 0.5, 0.02, 0.3  # m, and per meter away, how unsure a rear camera's distance is, and m to the side
ALIKE = 0.26  # overlap of an expected and a found box that makes them one thing
SMALL = ("person", "bicycle", "motorcycle")
FORGET_SEEN, FORGET_UNSEEN = 0.45, 1.2  # s without a sighting where it should be visible, and for a moving one out of view
FOLLOWED = 0.15  # of a sighting: what moves through the picture as a vehicle would is no reflection
CARRIED = 1.6  # times as unsure as when it was found
DOUBTS = 4  # looks in a row that miss something followed in the picture, after which it was never a vehicle
MISSES = 2  # looks that must have missed it, and one more for something well known
ALONGSIDE, BESIDE = 9.0, (-14.0, 9.0, 9.0)  # s a vehicle next to us is carried on while no camera sees it; from, to and how far aside, m
NEXT_TO_US = 3.5, 7.0  # m, a vehicle whose back is nearer than this and that is no farther aside is mostly out of the picture: what the detector
# does not know there, such as a door and a wheel, may be a vehicle all the same
PACES = 4.0  # m/s by which traffic in the next lane usually differs from us
THROUGH_WINDOW = -9.0, 7.0, 1.2, 6.5  # from and to how far ahead, and how far aside, m, a vehicle is that the cabin camera shows
WINDOW_DOUBT = 2.0  # m
CRAWLS = 4.5, 0.4  # m/s, and share of our own speed: something slower than this when it was last seen is taken to stand
CLEAR_BESIDE = 3.0  # s after which the car's own blind-spot monitor, saying nothing is there, is believed
READABLE = 11.0  # points of the detector's picture something must be tall to be found reliably
CLOSE = 22.0  # m, a vehicle first seen nearer than this in moving traffic came from behind or beside us, so it moves along
SUDDEN = 12.0  # m, the same where nothing else tells which way traffic goes: what stands is seen long before it is this near
SLOW = 12.0  # m/s, faster than this nobody around us turns
OWN = (NOSE - 2.35, 0.0, 0.0, 4.7, 1.83)  # our own car
FAST = 11.0  # m/s, our own speed from which what comes toward us on the other side is taken to drive
DOUBTED, TRUSTED = 0.3, 0.55  # s after which a vehicle that can no longer be followed is not drawn: missed by the detector, or only out of sight
CLOSE_BY = 8.0  # m, nearer than this it is most likely beside us, where no camera looks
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
  turns: tuple = ()  # x, y, along and aside for each way of standing: (0 along the road .. 3, where)
  looks: np.ndarray | None = None  # how well each of the eight directions fits what is seen, as logarithms
  way: tuple[float, int] | None = None  # the road's direction there, and whether traffic there drives our way (1), against us (-1) or unknown (0)
  box: tuple[float, float, float, float] | None = None  # in the picture
  scale: float = 1.0
  lamp: str = ""
  track: int = 0  # the number of the track it was followed as, when the detector did not look
  late: float = 0.0  # s ago that it was there, seen from where we were then


@dataclass
class Track:
  id: int
  state: np.ndarray  # x, y and speed along both, on the fixed map
  cover: np.ndarray  # its covariance
  kinds: dict[str, float] = field(default_factory=dict)
  hits: int = 0
  born: float = 0.0
  seen: float = 0.0
  own: float = -1e9  # when it was last seen by a camera of the comma
  beside: float = -1e9  # when it was last seen through a side window
  rear: float = -1e9  # when a rear camera last saw it
  steadied: bool = False  # its speed was brought closer to ours, for want of a sight of it
  gone: float = 0.0  # s it should have been visible and was not
  missed: int = 0  # looks that should have shown it and did not
  turns: np.ndarray = field(default_factory=lambda: np.zeros(8))  # what all pictures said about each of the eight directions
  turn: int = 0  # the likeliest
  clear: bool = False  # and no other comes close
  way: tuple[float, int] = (0.0, 0)  # the road under it: direction on the map, and which way traffic goes
  moving: bool = False
  yaw: float = 0.0  # on the map
  z: float = 0.0
  lamp: str = ""
  lamp_votes: dict[str, float] = field(default_factory=dict)
  scale: float = 1.0  # its size against the usual one
  proof: float = 0.0  # how surely it was found, summed over sightings
  follows: int = 0  # times it was followed in the picture
  doubt: int = 0  # looks of the detector that missed it while it could be followed in the picture

  @property
  def looks(self) -> int:
    """How often it was measured. Following is no second opinion on what it is, but shows as well as another look how it moves."""
    return self.hits + self.follows // 2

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
  grain: float = 1.0  # picture points in one of the detector's
  dip: object = None  # how many more the road is lower at some distances ahead
  strip: tuple[float, float, float, float, float] | None = None  # left, top, right and bottom of a part seen larger, and its grain

  def reads(self, box, whole) -> bool:
    """Whether something this large there is found nearly always. ``whole`` is the box before the picture's edges cut it off."""
    tall, wide = box[3] - box[1], box[2] - box[0]
    if tall * wide < 0.6 * (whole[3] - whole[1]) * (whole[2] - whole[0]):
      return False
    grain = self.grain
    if self.strip is not None and self.strip[0] < box[0] and self.strip[1] < box[1] and box[2] < self.strip[2] and box[3] < self.strip[3]:
      grain = self.strip[4]
    return min(tall, wide) > READABLE * grain


class Tracker:
  curves = BESIDE  # where traffic is taken through the curves: from, to and how far aside, m
  unseen = 0.25  # s out of sight, from when it is

  def __init__(self):
    self.tracks: list[Track] = []
    self.place = np.zeros(2)
    self.heading = 0.0
    self._then = np.zeros(2), 0.0
    self.clock = 0.0
    self.speed = 0.0
    self._next = 1
    self._monitored = False  # the car has a blind-spot monitor
    self._clear_for = [0.0, 0.0]  # s it has said that nothing is there, left and right
    self._behind: dict[int, int] = {}  # which track each of the rear camera's numbers is
    self._rear_sees: tuple[float, float, float] | None = None  # where that camera is, and how far to each side it sees
    self._rear_at = -1e9
    self.lane: tuple[float, float, float] | None = None  # where our lane leads, seen from the car: direction, bend (1/m), and when that was

  # Our own motion

  def move(self, speed: float, turn: float, dt: float, beside: tuple[bool, bool] = (False, False)) -> None:
    """``beside`` is what the car's own blind-spot monitor says about its left and right."""
    self.speed = speed
    self._monitored = self._monitored or any(beside)
    self._clear_for = [0.0 if there else held + dt for there, held in zip(beside, self._clear_for, strict=True)]
    middle = self.heading + turn * dt / 2
    self.place += np.array((math.cos(middle), math.sin(middle))) * speed * dt
    self.heading += turn * dt
    self.clock += dt
    bend = self.lane[1] if self.lane is not None and self.clock - self.lane[2] < 1.0 else turn / speed if abs(speed) > 1 else 0.0
    for track in self.tracks:
      if track.moving and abs(speed) > FAST and self.clock - track.seen > self.unseen:
        self._with_the_road(track, bend, dt)
      self._predict(track, dt)

  def _with_the_road(self, track: Track, bend: float, dt: float) -> None:
    """Traffic beside us that no camera sees takes the curves that the road takes, and stays in its lane while we change ours, instead of
    going straight on into us or off the road."""
    x, y = self._to_car(track.state[:2])
    along = math.cos(self.heading) * track.state[2] + math.sin(self.heading) * track.state[3]
    first, last, aside = self.curves
    if not (first < x < last and abs(y) < aside and abs(along) > FAST):
      return
    angle = bend * along * dt
    if self.unseen > 0 and self.lane is not None and self.clock - self.lane[2] < 1.0:
      off = turned(math.atan2(track.state[3], track.state[2]) - self.heading - self.lane[0] - bend * x - (math.pi if along < 0 else 0.0))
      if abs(off) < 0.15:
        angle -= off * min(dt / 0.5, 1.0)
    c, s = math.cos(angle), math.sin(angle)
    track.state[2:] = np.array(((c, -s), (s, c))) @ track.state[2:]
    track.yaw = turned(track.yaw + angle)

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

  def through_windows(self, sides: list | None) -> None:
    """How far ahead of us the cabin camera sees a vehicle on our left and right, or None: the one that no other camera shows any more."""
    first, last, near, far = THROUGH_WINDOW
    for sign, seen in zip((1.0, -1.0), sides or (), strict=False):
      if seen is None:
        continue
      there = [(abs(x - seen[0]), track, y) for track in self.tracks if track.kinds.keys() & set(VEHICLES)
               for x, y in (self._to_car(track.state[:2]),) if first < x < last and near < y * sign < far]
      if not there:
        continue
      _, track, y = min(there, key=lambda one: one[0])
      track.beside, track.gone, track.missed = self.clock, 0.0, 0
      if self.clock - track.seen > 0.3:
        c, s = math.cos(self.heading), math.sin(self.heading)
        axes = np.array(((c, -s), (s, c)))
        spread = axes @ np.diag((WINDOW_DOUBT ** 2, 9.0)) @ axes.T
        gain = track.cover[:, :2] @ np.linalg.inv(track.cover[:2, :2] + spread)
        track.state = track.state + gain @ (self._to_map(seen[0], y) - track.state[:2])
        track.cover = track.cover - gain @ track.cover[:2]

  # The rear camera

  def from_behind(self, cars: list, sees, old: float, turn: float) -> None:
    """What the rear camera's computer follows (rear/protocol.py), as it was ``old`` seconds ago. Behind us it knows better than anything here;
    who it was before it got into that camera's sight, and who it is once it has come past us, is known here."""
    self._rear_sees, self._rear_at = (tuple(sees) if sees else None), self.clock
    c, s = math.cos(-turn * old), math.sin(-turn * old)
    told = {}
    for number, kind, x, y, yaw, vx, vy, moving, scale in cars:
      x, y = x + (vx - self.speed) * old, y + vy * old
      told[number] = kind, x * c - y * s, x * s + y * c, yaw - turn * old, vx * c - vy * s, vx * s + vy * c, moving, scale
    known = {track.id: track for track in self.tracks}
    self._behind = {number: held for number, held in self._behind.items() if number in told and held in known}
    for number, (kind, x, y, yaw, vx, vy, moving, scale) in sorted(told.items(), key=lambda one: abs(one[1][1])):
      track = known.get(self._behind.get(number, 0))
      if track is not None and abs(self._to_car(track.state[:2])[0] - x) > 12:
        track = None
      track = track or self._there_before(kind, x, y)
      if track is None:
        if x > 2.0:
          continue  # ahead of us a rear camera sees nothing
        point = self._to_map(x, y)
        track = Track(self._next, np.concatenate((point, np.zeros(2))), np.eye(4), born=self.clock, yaw=self.heading + yaw)
        self._next += 1
        self.tracks.append(track)
        self._tell(track, kind, x, y, yaw, vx, vy, moving, scale, at_once=True)
      elif self.clock - track.own > 0.3 or x < -4.0:
        self._tell(track, kind, x, y, yaw, vx, vy, moving, scale)
      else:
        track.rear = self.clock
      self._behind[number] = track.id
    self.tracks = [track for track in self.tracks if not self._over(track, *self._to_car(track.state[:2]))]
    self._part()

  def _there_before(self, kind: str, x: float, y: float) -> Track | None:
    """The track of something that came into the rear camera's sight."""
    best, least, taken = None, 1.0, set(self._behind.values())
    for track in self.tracks:
      if track.id in taken or "light" in track.kinds or (kind in VEHICLES) != bool(track.kinds.keys() & set(VEHICLES)):
        continue
      at_x, at_y = self._to_car(track.state[:2])
      along, more, aside = SAME_BEHIND
      apart = max(abs(at_x - x) / (along + more * min(self.clock - track.seen, 4.0)), abs(at_y - y) / aside)
      if apart < least:
        best, least = track, apart
    return best

  def _tell(self, track: Track, kind: str, x: float, y: float, yaw: float, vx: float, vy: float, moving: bool, scale: float,
            at_once: bool = False) -> None:
    c, s = math.cos(self.heading), math.sin(self.heading)
    now = np.concatenate((self._to_map(x, y), (c * vx - s * vy, s * vx + c * vy)))
    # It comes smoothed already: only a step to it from what was known here is eased.
    far = math.hypot(*(now[:2] - track.state[:2])) > 6.0
    track.state = now if at_once or far else track.state + (now - track.state) * np.array((0.7, 0.7, 0.6, 0.6))
    along = ROUGH_BEHIND[0] + ROUGH_BEHIND[1] * math.hypot(x, y)
    spread = np.diag((along ** 2, ROUGH_BEHIND[2] ** 2))
    axes = np.array(((c, -s), (s, c)))
    track.cover = np.zeros((4, 4))
    track.cover[:2, :2], track.cover[2:, 2:] = axes @ spread @ axes.T, np.eye(2)
    track.seen = track.rear = self.clock
    track.gone, track.missed, track.doubt, track.steadied = 0.0, 0, 0, False
    track.kinds = {name: votes * 0.95 for name, votes in track.kinds.items()}
    track.kinds[kind] = track.kinds.get(kind, 0.0) + 0.3
    track.hits, track.proof = max(track.hits, 6), max(track.proof, 2.0)
    track.scale += (min(max(scale, 0.88), 1.12) - track.scale) * (1.0 if at_once else 0.1)
    track.moving, track.clear = moving, True
    track.yaw = turned(track.yaw + turned(self.heading + yaw - track.yaw) * (1.0 if at_once else 0.5))
    ours = math.cos(yaw) > 0
    track.way, track.turn = (self.heading, 1 if ours else -1), 0 if ours else 4

  def _missed_behind(self, track: Track, x: float, y: float) -> bool:
    """Whether the rear camera would show a moving vehicle where it should be by now, and does not."""
    if self._rear_sees is None or self.clock - self._rear_at > REAR_LATE or self.clock - max(track.rear, track.own) < REAR_MISSES:
      return False
    at_x, at_y, half = self._rear_sees
    back = at_x - x - SIZES[track.kind][0] / 2
    return x > FAR_BEHIND / 2 and back > REAR_EDGE[1] and math.atan2(abs(y - at_y), back) < half - REAR_EDGE[0]

  def places(self) -> list[tuple[float, float]]:
    """Where vehicles are now, from the car."""
    return [self._to_car(track.state[:2]) for track in self.tracks if track.kinds.keys() & set(VEHICLES)]

  def remember(self) -> None:
    """The detector begins to look: what it finds is told from here."""
    self._then = self.place.copy(), self.heading

  def _to_map(self, x: float, y: float) -> np.ndarray:
    c, s = math.cos(self.heading), math.sin(self.heading)
    return np.array((c * x - s * y, s * x + c * y)) + self.place

  def where(self, track: Track) -> tuple[float, float]:
    """A track's place from the car."""
    return self._to_car(track.state[:2])

  def _to_car(self, point: np.ndarray) -> tuple[float, float]:
    dx, dy = point - self.place
    c, s = math.cos(self.heading), math.sin(self.heading)
    return float(c * dx + s * dy), float(-s * dx + c * dy)

  # Sightings

  def _outlines(self, window: Window) -> dict[int, tuple[list[float], list[float]] | None]:
    """Where each track should be in this picture, cut off at its edges, and the same as if it had none; None out of its sight."""
    found: dict[int, tuple[list[float], list[float]] | None] = {track.id: None for track in self.tracks if "light" not in track.kinds}
    ahead, there = [], []
    for track in self.tracks:
      x, y = self._to_car(track.state[:2])
      if track.id in found and x + SIZES[track.kind][0] / 2 >= (0.4 if window.camera.round else 2.5):
        ahead.append(track)
        there.append((x, y, track.scale, track.yaw - self.heading))
    if ahead:
      x, y, scale, yaw = np.array(there).T
      kinds = [track.kind for track in ahead]
      every = outlines(window.camera, x, y, scale, yaw, np.array([SIZES[kind] for kind in kinds]), np.stack([BODIES.get(kind, BRICK) for kind in kinds]),
                       window.shift + (window.dip(x) if window.dip is not None else 0.0)).tolist()
      for track, whole in zip(ahead, every, strict=True):
        box = [max(whole[0], 0.0), max(whole[1], window.top), min(whole[2], window.camera.width), min(whole[3], window.bottom)]
        if box[2] - box[0] > 3 and box[3] - box[1] > 3:
          found[track.id] = box, whole
    return found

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

  def follow(self, sightings: list[Sighting]) -> None:
    """What the picture itself shows of known things between two looks of the detector (flow.py)."""
    known = {track.id: track for track in self.tracks}
    for seen in sightings:
      if (track := known.get(seen.track)) is None:
        continue
      # The box is as wrong as it was when it was found, however often it is followed: only its motion is news.
      self._correct(track, replace(seen, along=seen.along * CARRIED, aside=seen.aside * CARRIED), found=False)
    self.tracks = [track for track in self.tracks if not self._over(track, *self._to_car(track.state[:2]))]
    self._part()

  def update(self, sightings: list[Sighting], in_view, dt: float = 0.2, window: Window | None = None, followed: dict | None = None) -> dict[int, tuple]:
    """``in_view(x, y)`` tells whether this picture shows a place well enough to find something of a person's size there, and ``followed``
    has the boxes of the tracks that could be followed into it. Returns the box of each track that was found."""
    pairs = []
    expected = self._outlines(window) if window is not None else {}
    for number, box in (followed or {}).items():
      if number in expected and window is not None:
        wide, tall = window.camera.width, window.camera.height
        expected[number] = [min(max(box[0], 0.0), wide), min(max(box[1], 0.0), tall), min(max(box[2], 0.0), wide), min(max(box[3], 0.0), tall)], list(box)
    boxes: dict[int, tuple] = {}
    for number, seen in enumerate(sightings):
      point, spread = self._measured(seen)
      for track in self.tracks:
        if seen.box is not None and track.id in expected:
          # Where it is in the picture is known far better than where it is on the road.
          if (outline := expected[track.id]) is not None and (seen.kind in SMALL) == any(kind in SMALL for kind in track.kinds):
            alike = self._alike(seen.box, outline[0])
            if alike > ALIKE:
              pairs.append((1 - alike, number, track))
          continue
        if ("light" in track.kinds) != (seen.kind == "light") or (seen.kind == "person") != ("person" in track.kinds):
          continue
        error = point + track.state[2:] * seen.late - track.state[:2]
        cover = track.cover[:2, :2] + spread
        distance = float(error @ np.linalg.solve(cover, error)) + math.log(max(np.linalg.det(cover), 1e-6)) * 0.15
        # Far away the distance is so rough that two cars could swap: the direction decides.
        x, y = self._to_car(track.state[:2])
        there = math.atan2(seen.y, seen.x) if not seen.late else math.atan2(*self._to_car(point + track.state[2:] * seen.late)[::-1])
        apart = abs(there - math.atan2(y, x)) * math.hypot(x, y)
        if distance < SAME and apart < 2.2 + 0.03 * math.hypot(x, y):
          pairs.append((distance, number, track))
    pairs.sort(key=lambda pair: pair[0])
    used, matched = set(), set()
    for _, number, track in pairs:
      if number not in used and track.id not in matched:
        used.add(number)
        matched.add(track.id)
        self._correct(track, sightings[number])
        if sightings[number].box is not None:
          boxes[track.id] = sightings[number].box
    for number, seen in enumerate(sightings):
      if number not in used and seen.sure > {"bus": 0.45, "truck": 0.45, "person": 0.50}.get(seen.kind, 0.35):
        track = self._start(seen, matched)
        if seen.box is not None:
          boxes[track.id] = seen.box
    kept = []
    for track in self.tracks:
      x, y = self._to_car(track.state[:2])
      if track.id not in matched and self._shown(track, x, y, in_view, window, expected, sightings):
        track.doubt += 1
        if track.id not in (followed or {}) or track.doubt >= DOUBTS:
          track.gone += dt
          track.missed += 1
      if not self._over(track, x, y):
        kept.append(track)
    self.tracks = kept
    self._part()
    return {track.id: boxes[track.id] for track in self.tracks if track.id in boxes}

  @staticmethod
  def _shown(track: Track, x: float, y: float, in_view, window: Window | None, expected: dict, sightings: list[Sighting]) -> bool:
    """Whether this picture would show the track if it were still there."""
    if window is None or track.id not in expected:
      return in_view(x, y)
    if (outline := expected[track.id]) is None or not window.reads(*outline):
      return False
    half = SIZES[track.kind][0] / 2
    if x + half < abs(y) or x - half < NEXT_TO_US[0] and abs(y) < NEXT_TO_US[1] and track.hits >= FOUND_TWICE:
      return False  # so far to the side the car's own frame may hide it, or most of it is out of the picture
    box, _ = outline
    # Behind something nearer it cannot be seen.
    for seen in sightings:
      if seen.box is not None and seen.box[3] > box[3]:
        wide = min(seen.box[2], box[2]) - max(seen.box[0], box[0])
        tall = min(seen.box[3], box[3]) - max(seen.box[1], box[1])
        if wide > 0 and tall > 0 and wide * tall > 0.45 * (box[2] - box[0]) * (box[3] - box[1]):
          return False
    return True

  def _over(self, track: Track, x: float, y: float) -> bool:
    """Whether a track is to be forgotten."""
    hidden = self.clock - track.seen
    far = FAR_BEHIND if self.clock - track.rear < REAR_LATE else BEHIND
    if not far < x < 125 or abs(y) > 45 or track.hits < FOUND_TWICE and hidden > 0.6 + 0.4 * (track.missed == 0):
      return True
    if track.moving and self._missed_behind(track, x, y):
      return True
    known = track.hits > 3
    if track.gone > (FORGET_SEEN if known else 0.45) and track.missed >= MISSES + (track.hits > 7) or \
       track.missed and hidden > 1.5 and track.moving and not self._alongside(track, x, y, hidden):
      return True
    if track.moving and hidden > 0.5 and float(np.hypot(*track.state[2:])) < max(CRAWLS[0], CRAWLS[1] * abs(self.speed)):
      # Its little speed was most likely a wrong distance: it stays where it is, instead of rolling along with us.
      track.moving, track.state[2:] = False, 0.0
    if track.moving and hidden > 0.4 and not track.steadied:
      track.steadied = True
      self._steady(track)
    if not track.moving or hidden < FORGET_UNSEEN:
      return False
    return not self._alongside(track, x, y, hidden)

  def _steady(self, track: Track) -> None:
    """Out of sight next to us only its speed says where it is, and a wrong one carries it away. The less sure it is, the more it is taken to
    drive as traffic beside us does: about as fast as we."""
    x, y = self._to_car(track.state[:2])
    if not (BESIDE[0] < x < BESIDE[1] and abs(y) < NEXT_TO_US[1]) or track.way[1] < 0:
      return
    ahead = np.array((math.cos(self.heading), math.sin(self.heading)))
    other = float(ahead @ track.state[2:]) - self.speed
    if other < -0.6 * max(self.speed, 3.0):
      return  # it stands or comes toward us
    doubt = float(ahead @ track.cover[2:, 2:] @ ahead)
    track.state[2:] -= ahead * other * doubt / (doubt + PACES ** 2)

  def _alongside(self, track: Track, x: float, y: float, hidden: float) -> bool:
    """A vehicle next to us is out of every camera's sight, but still there: it needs seconds to pass or fall behind."""
    first, last, aside = BESIDE
    hidden = min(hidden, self.clock - track.beside)
    if hidden > ALONGSIDE or not (first < x < last and abs(y) < aside) or track.hits < FOUND_TWICE:
      return False
    left = y > 0
    return not (self._monitored and -7.0 < x < -1.0 and 1.5 < abs(y) < 5.0 and self._clear_for[0 if left else 1] > CLEAR_BESIDE)

  def _measured(self, seen: Sighting) -> tuple[np.ndarray, np.ndarray]:
    place, heading = self._then if seen.late else (self.place, self.heading)
    angle = math.atan2(seen.y, seen.x) + heading
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array(((c, -s), (s, c)))
    reach = math.hypot(seen.x, seen.y)
    return np.array((c, s)) * reach + place, axes @ np.diag((seen.along ** 2, seen.aside ** 2)) @ axes.T

  def _start(self, seen: Sighting, matched: set[int]) -> Track:
    point, spread = self._measured(seen)
    if seen.kind in VEHICLES and (track := self._back(seen, matched)) is not None:
      # The one that was next to us and is visible again: only where exactly it is had to be guessed.
      track.state[:2] = point
      track.cover[:2, :2] = track.cover[:2, :2] * 0.0 + spread
      track.cover[:2, 2:] = track.cover[2:, :2] = 0.0
      matched.add(track.id)
      self._describe(track, seen)
      return track
    cover = np.zeros((4, 4))
    cover[:2, :2] = spread
    cover[2, 2] = cover[3, 3] = 0.01 if seen.kind == "light" else 200.0 if seen.kind in VEHICLES or seen.kind == "motorcycle" else 9.0
    state = np.concatenate((point, np.zeros(2)))
    pace, doubt = self._usual_pace(seen)
    if pace:
      # Oncoming traffic is in sight for a second or two: begin with the speed it usually has instead of waiting to measure it.
      road = seen.way[0] + self.heading
      state[2:] = pace * math.cos(road), pace * math.sin(road)
      state[:2] += state[2:] * seen.late
      cover[2, 2] = cover[3, 3] = doubt
    track = Track(self._next, state, cover, born=self.clock, z=seen.z, moving=bool(pace))
    self._next += 1
    self.tracks.append(track)
    matched.add(track.id)
    self._describe(track, seen)
    return track

  def _usual_pace(self, seen: Sighting) -> tuple[float, float]:
    """The speed along the road, and how unsure it is, of something seen for the first time that surely drives; or zero."""
    if seen.kind not in VEHICLES and seen.kind != "motorcycle" or seen.way is None or self.speed < FAST:
      return 0.0, 0.0
    flow = seen.way[1]
    says = 0.0 if seen.looks is None else float(seen.looks[4] - seen.looks[0])
    if flow < 0 and says > -1.0 or flow == 0 and says > 2.5 and seen.y > 2.5:
      return -self.speed, 80.0
    if flow > 0 and seen.x < CLOSE or flow == 0 and seen.x < SUDDEN and says < 0.5:
      return self.speed, 36.0
    return 0.0, 0.0

  def _back(self, seen: Sighting, matched: set[int]) -> Track | None:
    """The track of a vehicle that was carried on out of sight, for one that now appears about there."""
    best, least = None, 1.0
    for track in self.tracks:
      hidden = self.clock - track.seen
      if track.id in matched or hidden < 0.5 or not track.moving or not track.kinds.keys() & set(VEHICLES):
        continue
      x, y = self._to_car(track.state[:2])
      if not (BESIDE[0] < x < BESIDE[1] + 6 and abs(y) < BESIDE[2]):
        continue
      apart = max(abs(x - seen.x) / (4.0 + 1.2 * hidden), abs(y - seen.y) / 2.0)
      if apart < least:
        best, least = track, apart
    return best

  def _correct(self, track: Track, seen: Sighting, found: bool = True) -> None:
    if track.hits >= FOUND_TWICE and (place := dict(seen.turns).get(track.turn % 4)) is not None:
      # Where it stands depends on how it is turned, and the track knows that better than one picture.
      seen = replace(seen, x=place[0], y=place[1], along=place[2], aside=place[3])
    point, spread = self._measured(replace(seen, along=max(seen.along * WANDERS, 0.25)) if track.hits >= FOUND_TWICE else seen)
    gain = track.cover[:, :2] @ np.linalg.inv(track.cover[:2, :2] + spread)
    track.state = track.state + gain @ (point + track.state[2:] * seen.late - track.state[:2])
    track.cover = track.cover - gain @ track.cover[:2]
    self._describe(track, seen, found)

  def _describe(self, track: Track, seen: Sighting, found: bool = True) -> None:
    track.seen = track.own = self.clock
    track.steadied = False
    if not found:
      track.follows += 1
      track.proof += FOLLOWED
      self._run(track, seen)
      return
    track.hits += 1
    track.gone, track.missed, track.doubt = 0.0, 0, 0
    track.proof += seen.sure
    track.kinds = {kind: votes * 0.9 for kind, votes in track.kinds.items()}
    track.kinds[seen.kind] = track.kinds.get(seen.kind, 0.0) + seen.sure
    track.z += (seen.z - track.z) * 0.2
    track.scale += (min(max(seen.scale, 0.88), 1.12) - track.scale) * (0.4 if track.hits < 4 else 0.1)
    if seen.kind == "light":
      if seen.lamp:
        track.lamp_votes = {lamp: votes * 0.55 for lamp, votes in track.lamp_votes.items()}
        track.lamp_votes[seen.lamp] = track.lamp_votes.get(seen.lamp, 0.0) + 1.0
        track.lamp = max(track.lamp_votes, key=lambda lamp: track.lamp_votes[lamp])
      return
    self._run(track, seen)

  def _run(self, track: Track, seen: Sighting) -> None:
    """How it moves and where it points."""
    road, flow = seen.way or (0.0, 0)
    road += self.heading
    track.way = road, flow
    speed = float(np.hypot(*track.state[2:]))
    self._settle(track, speed, road)
    if track.moving and seen.kind != "person":
      # Wheels roll along the road or, for crossing traffic, straight across it; only a turning vehicle does neither.
      way = math.atan2(track.state[3], track.state[2]) - road
      off = (way + math.pi / 4) % (math.pi / 2) - math.pi / 4
      if abs(off) < 0.5 or speed < 3.0:
        straight = road + way - off
        aside = np.array((-math.sin(straight), math.cos(straight)))
        gain = track.cover[:, 2:] @ aside / (aside @ track.cover[2:, 2:] @ aside + SIDEWAYS ** 2)
        track.state = track.state - gain * (aside @ track.state[2:])
        track.cover = track.cover - np.outer(gain, aside @ track.cover[2:])
    self._face(track, seen, road, flow, speed)

  def _settle(self, track: Track, speed: float, road: float) -> None:
    """Whether it moves, and if not, that it stands still."""
    unsure = math.sqrt(max(track.cover[2, 2], track.cover[3, 3], 0.0))
    least = max(MOVES[0], MOVES[1] * abs(self.speed))
    if track.moving:
      track.moving = speed > 0.5 * least
    else:
      track.moving = track.looks >= 3 and speed > max(least, 2.0 * unsure)
    if not track.moving and self.clock - track.born > 0.8 and speed < 1.3 * least:
      # It does not seem to move: hold it still, so that the picture's small errors do not make it creep.
      gain = track.cover[:, 2:] @ np.linalg.inv(track.cover[2:, 2:] + np.eye(2) * 0.6)
      track.state = track.state - gain @ track.state[2:]
      track.cover = track.cover - gain @ track.cover[2:]

  def _face(self, track: Track, seen: Sighting, road: float, flow: int, speed: float) -> None:
    """Which way it points: what the pictures say, what is usual there, and where it drives."""
    if seen.looks is not None:
      track.turns = track.turns * HOLD + np.clip(seen.looks, -5.0, 0.0)
    likely = track.turns + USUAL + RARELY_SLANTED * min(max(abs(self.speed) - 7.0, 0.0) / 2.0, 4.0) + (AGAINST if flow < 0 else WITH if flow > 0 else 0.0)
    if track.moving:
      # Nothing drives sideways, and hardly anything backward.
      heading = math.atan2(track.state[3], track.state[2]) - road
      likely = likely + min(speed / 3.0, 3.0) * 1.5 * (np.cos(heading - np.arange(8) * EIGHTH) - 1.0)
    held = likely.copy()
    if track.hits > 2:
      held[track.turn] += STAY
    track.turn = int(held.argmax())
    rest = [likely[k] for k in range(8) if (k - track.turn) % 8 not in (0, 1, 7)]
    track.clear = bool(likely[track.turn] - max(rest) > CLEARLY)
    goal = road + track.turn * EIGHTH
    if track.moving:
      way = math.atan2(track.state[3], track.state[2])
      # Between two of the eight, such as in a turn, it points where it goes.
      sure = track.hits > 4 and math.sqrt(max(track.cover[2, 2], track.cover[3, 3])) < 0.3 * speed
      if speed > 3.0 and sure and abs(self.speed) < SLOW and 0.35 < abs(turned(way - goal)) < 0.9:
        goal = way
    elif track.turn % 2:
      # Seen halfway between two directions: as far toward the likelier neighbor as that one is likely.
      left, right = math.exp(min(likely[(track.turn + 1) % 8] - likely[track.turn], 0)), math.exp(min(likely[track.turn - 1] - likely[track.turn], 0))
      goal += EIGHTH * 0.5 * (left - right)
    change = turned(goal - track.yaw)
    track.yaw = goal if track.hits <= 3 or abs(change) > 2.2 else turned(track.yaw + 0.35 * change)

  def _part(self) -> None:
    """Two tracks of one vehicle, or two vehicles drawn into each other: keep the better known one."""
    kept: list[tuple[Track, tuple]] = []
    for track in sorted(self.tracks, key=lambda track: -track.hits):
      x, y = self._to_car(track.state[:2])
      sort = 2 if "light" in track.kinds else 1 if track.kinds.keys() & set(SMALL) or "person" in track.kinds else 0
      what = sort, x, y, math.hypot(x, y), math.atan2(y, x)
      if not any(self._same_place(what, other) for _, other in kept):
        kept.append((track, what))
    self.tracks = [track for track, _ in kept]
    self._make_room()

  def _box(self, track: Track) -> tuple[float, float, float, float, float]:
    length, width, _ = SIZES[track.kind]
    return float(track.state[0]), float(track.state[1]), track.yaw, length * track.scale, width * track.scale

  def _make_room(self) -> None:
    """Vehicles cannot stand inside each other. Their directions are well known and their distances are not, so the one
    known worse slides along the line of sight, nearer or farther, until there is room."""
    vehicles = [track for track in self.tracks if track.kinds.keys() & set(VEHICLES)]
    vehicles.sort(key=lambda track: float(np.trace(track.cover[:2, :2])))
    for track in vehicles:
      self._beside_us(track)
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

  def _beside_us(self, track: Track) -> None:
    """Right next to us only a part of a vehicle is in the picture, and its place is rough. But it is not where we are."""
    x, y = self._to_car(track.state[:2])
    length, width, _ = SIZES[track.kind]
    if abs(x) > 9 or not overlap((x, y, turned(track.yaw - self.heading), length * track.scale, width * track.scale), OWN, 2 * SPARE):
      return
    side = math.copysign(1.0, y)
    if x > 3.0 and abs(y) < 1.0:
      return  # ahead of us, and only nearer than it can be
    for _ in range(12):
      y += side * 0.25
      if not overlap((x, y, turned(track.yaw - self.heading), length * track.scale, width * track.scale), OWN, 2 * SPARE):
        break
    track.state[:2] = self._to_map(x, y)

  @staticmethod
  def _same_place(one: tuple, other: tuple) -> bool:
    """Of each the sort of thing it is, x, y, its distance and its direction."""
    if one[0] != other[0]:
      return False
    (sort, ax, ay, reach, way), (_, bx, by, farther, there) = one, other
    if sort:
      return math.hypot(ax - bx, ay - by) < 0.8
    # Distance is the rough part: two boxes in one direction, one just behind the other, are one vehicle.
    return abs(reach - farther) < 3.4 + 0.03 * reach and abs(turned(way - there)) * reach < 1.1

  def result(self, path=None) -> list[dict]:
    """What is known well enough to draw, relative to the car now. ``path(x)`` is where the driving model means to
    drive, or None past its end: nothing can stand there, so a "parked car" there is paint or a shadow."""
    shown = []
    c, s = math.cos(self.heading), math.sin(self.heading)
    for track in self.tracks:
      if track.proof < (0.9 if track.hits >= FOUND_TWICE else AT_ONCE) or "light" in track.kinds and (track.hits < 3 or not track.lamp):
        continue
      if track.kinds.keys() & set(VEHICLES) and not track.moving and not track.clear and self.clock - track.born < SURE_AFTER:
        continue  # which way it faces shows from how it moves
      x, y = self._to_car(track.state[:2])
      if "light" not in track.kinds and math.hypot(x, y) > CLEAR and abs(y) > 12:
        continue  # a parking lot far away: too small in the picture to be placed well
      hidden = self.clock - track.seen
      if not track.moving and track.hits < 4 and hidden > 0.3:
        continue  # not in the latest picture and hardly known
      if "light" not in track.kinds and x > CLOSE_BY and hidden > (DOUBTED if track.missed or track.doubt else TRUSTED):
        continue  # where something is by now that was not found for so long is wrong as often as right
      if track.doubt >= min(track.hits, 3) and x > CLOSE_BY:
        continue  # it can be followed, but the detector missed it as often as it found it
      passes = track.moving or "light" in track.kinds
      if x < BEHIND and self.clock - track.rear > REAR_LATE or passes and hidden > FORGET_UNSEEN + 0.3 and not self._alongside(track, x, y, hidden):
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
