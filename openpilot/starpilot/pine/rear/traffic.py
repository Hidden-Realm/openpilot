"""What the cars behind mean for a lane change: whether one is next to us or will be in a moment.

The computer says where they are. Which lane that is shows from the way we came: a car a hundred meters behind on a curve is far to
the side of us and still in our lane. Only numbers and no library, as this runs all the time.

Like everything in PINE this can only hold back a lane change that would begin by itself.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

LANE = 3.6  # m
NEXT = 1.9, 5.3  # m to the side of our own way: in the next lane
STEP, STEPS = 2.0, 75  # m between remembered places of our own way, and how many
FRONT, BACK = 1.8, -2.95  # m, our own bumpers from the comma
HALF = {"truck": 4.2, "bus": 5.7, "van": 2.9, "pickup": 2.9, "motorcycle": 1.1, "bicycle": 0.9, "person": 0.3}
ROOM = 7.0  # m behind our bumper that a lane change needs free of anything that is not falling back
SOON = 4.0  # s until something faster has closed up to that
FALLS_BACK = -2.5  # m/s, slower than this against us it is soon out of the way
CLEAR = 2.0  # m behind our bumper at which that is so
ALONG = 0.35  # of our own speed that something at least drives, to be traffic of our direction
TWICE = 0.12  # s it must be there for
COASTS = 3.5  # s a car that came up beside us stays there, once the camera no longer sees it
LOST = 0.6  # s without news of a car
HOLDS = 0.5  # s a hold lasts at least


@dataclass
class Car:
  kind: str
  x: float
  y: float
  vx: float
  vy: float
  since: float = 0.0  # s it has been in the way
  told: float = 0.0  # s since the computer last said where it is


class Traffic:
  def __init__(self):
    self.cars: dict[int, Car] = {}
    self.speed = 0.0
    self._way: deque[tuple[float, float]] = deque(maxlen=STEPS)  # where we came from, from where we are, the newest first
    self._since = 0.0  # m since the last of them
    self._held = [0.0, 0.0]  # s the holds still last
    self.sees: list[float] | None = None

  def move(self, speed: float, turn: float, dt: float) -> None:
    """Our own motion, and that of what was seen."""
    self.speed = speed
    c, s = math.cos(-turn * dt), math.sin(-turn * dt)
    gone = speed * dt

    def moved(x: float, y: float) -> tuple[float, float]:
      x -= gone
      return x * c - y * s, x * s + y * c
    self._way = deque((moved(x, y) for x, y in self._way), STEPS)
    self._since += abs(gone)
    if self._since >= STEP or not self._way:
      self._since = 0.0
      self._way.appendleft((0.0, 0.0))
    for number, car in list(self.cars.items()):
      car.x, car.y = moved(car.x + car.vx * dt, car.y + car.vy * dt)
      car.vx, car.vy = car.vx * c - car.vy * s, car.vx * s + car.vy * c
      car.told += dt
      if car.told > (COASTS if self._beside(car) and not self._in_sight(car) else LOST):
        del self.cars[number]
    self._held = [max(left - dt, 0.0) for left in self._held]

  def report(self, seen: dict, turn: float) -> None:
    """What the computer saw, ``old`` seconds ago (protocol.clean)."""
    old, known = seen["old"], self.cars
    self.sees = seen["sees"]
    here = {}
    c, s = math.cos(-turn * old), math.sin(-turn * old)
    for number, kind, x, y, _, vx, vy, _, _ in seen["cars"]:
      if kind == "person":
        continue
      x, y = x + (vx - self.speed) * old, y + vy * old
      held = known.get(number)
      here[number] = Car(kind, x * c - y * s, x * s + y * c, vx, vy, held.since if held is not None else 0.0)
    known.update(here)

  def _in_sight(self, car: Car) -> bool:
    """Whether the camera would show it there, so that it is gone when it does not."""
    if self.sees is None:
      return False
    x, y, half = self.sees
    return x - car.x > 2.0 and math.atan2(abs(car.y - y), x - car.x) < half - 0.1

  def beside_our_way(self, x: float, y: float) -> float:
    """How far to the left of the way we came something is, in meters, by the nearest piece of it; ahead of us, of straight on."""
    if x >= 0 or len(self._way) < 2:
      return y
    before = (0.0, 0.0)
    for point in self._way:
      if point[0] <= x:
        wide = before[0] - point[0]
        part = (before[0] - x) / wide if wide > 1e-6 else 0.0
        way = before[1] + (point[1] - before[1]) * part
        slope = math.atan2(before[1] - point[1], max(wide, 1e-6))
        return (y - way) * math.cos(slope)
      before = point
    # Farther back than we remember: on as it began
    first, last = self._way[-2], self._way[-1]
    slope = (first[1] - last[1]) / max(first[0] - last[0], 0.5)
    return (y - last[1] - slope * (x - last[0])) * math.cos(math.atan(slope))

  def _beside(self, car: Car) -> bool:
    half = HALF.get(car.kind, 2.3)
    return car.x + half > BACK - ROOM and car.x - half < FRONT + 1.0

  def _in_the_way(self, car: Car) -> bool:
    closing = car.vx - self.speed
    if self.speed > 5.0 and car.vx < ALONG * self.speed:
      return False  # parked, or on its way in the other direction
    gap = BACK - (car.x + HALF.get(car.kind, 2.3))
    if self._beside(car):
      return closing > FALLS_BACK or gap < CLEAR
    return gap > 0 and closing > 0.5 and (gap - ROOM) / closing < SOON

  def hold(self, dt: float) -> tuple[bool, bool]:
    """Left and right: whether a car is in the way of a lane change there."""
    there = [False, False]
    for car in self.cars.values():
      aside = self.beside_our_way(car.x, car.y)
      # One that is changing over into the next lane counts from when it begins to.
      if NEXT[0] < abs(aside) < NEXT[1] and self._in_the_way(car):
        car.since += dt
        if car.since > TWICE:
          there[0 if aside > 0 else 1] = True
      else:
        car.since = 0.0
    self._held = [HOLDS if now else left for now, left in zip(there, self._held, strict=True)]
    return self._held[0] > 0, self._held[1] > 0
