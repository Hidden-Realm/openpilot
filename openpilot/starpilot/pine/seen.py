"""What the camera reader reports, as the 3D view draws it: moved between its reports, faded in and out.

The reader looks a few times a second and its pictures are already old when a report arrives, so
everything is carried forward by its own speed and the car's until the next one.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from openpilot.starpilot.pine.boxes import Box, overlap
from openpilot.starpilot.pine.scene import Thing

MODELS = {"car": "vehicle", "light": "traffic_light"}  # the others are called what they are
# Half length and half width of each shadow.
SHADOWS = {"car": (2.75, 1.36), "pickup": (3.35, 1.45), "van": (3.35, 1.45), "truck": (4.95, 1.75), "bus": (6.7, 1.8),
           "motorcycle": (1.35, 0.62), "bicycle": (1.15, 0.48), "person": (0.48, 0.48)}
LENGTHS = {"car": 4.62, "pickup": 5.75, "van": 5.70, "truck": 8.3, "bus": 11.4}
WIDTHS = {"car": 1.85, "pickup": 2.0, "van": 2.0, "truck": 2.45, "bus": 2.52}
KEEP = 1.5  # s without any report before what it showed fades
MOST = 24  # things drawn at once, the nearest
PASSED = 2.5  # how much farther away something behind us counts
APPEARS, LEAVES = 0.12, 0.18  # s
LIGHT_HEIGHT = (3.0, 5.6)  # m, kept in the picture
SPARE = 0.12  # m that two drawn vehicles may touch, all around
NEARBY = 400.0  # square meters: no two that are farther apart can touch
SLIP, SPIN = (0.9, 2.2), 0.6  # m/s sideways at which a vehicle that drives is corrected, the more it is off, and radians/s
ASIDE = 0.06  # m
MOST_BEND = 0.5  # radians/s a vehicle turns with the road
SETTLE = 0.28  # s over which a new report corrects a place
# What stands does not slide. Its place is only corrected while we drive past, where that cannot be told from passing it.
LOOSE = 0.4, 0.035  # m a place may be off without being corrected at all, and more per meter away
CREEPS = 0.09  # of our own speed, at most
WRONG = 2.0, 0.09  # m, and per meter away, by which it is elsewhere: it goes, and comes back there
SURE = 0.45  # s of that
STILL_SPIN = 0.12, 0.35  # radians it may be turned wrongly, and radians/s at which it is turned back while we drive


def turned(angle: float) -> float:
  return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Seen:
  kind: str
  x: float  # its middle
  y: float
  yaw: float
  z: float = 0.0
  vx: float = 0.0
  vy: float = 0.0
  lamp: str = ""
  scale: float = 1.0
  moving: bool = False
  # What is still to be corrected of x, y and yaw since the last report.
  off: tuple[float, float, float] = (0.0, 0.0, 0.0)
  fade: float = 0.0
  present: bool = True
  hidden: bool = False  # in the way of something surer
  instead: float = 0.0  # how much of it is drawn as something else, the car being followed
  looks: int = 0
  lane: float | None = None  # the middle of the lane it is in, m to the left of us
  shift: float = 0.0  # m to the left of here that it was seen, before it was put in its lane
  wrong: float = 0.0  # s that it has been seen somewhere else
  bend: float = 0.0  # 1 / m, how the road turns where it drives

  @property
  def box(self) -> Box:
    return self.x, self.y, self.yaw, LENGTHS[self.kind] * self.scale, WIDTHS[self.kind] * self.scale

  def move(self, speed: float, turn: float, dt: float) -> None:
    vx, vy = self.vx, self.vy
    if self.kind in LENGTHS:  # wheels roll the way the vehicle points
      c, s = math.cos(self.yaw), math.sin(self.yaw)
      vx, vy = c * (vx * c + vy * s), s * (vx * c + vy * s)
    x, y = self.x + (vx - speed) * dt, self.y + vy * dt
    angle = -turn * dt
    c, s = math.cos(angle), math.sin(angle)
    self.x, self.y = x * c - y * s, x * s + y * c
    if self.bend and self.moving:  # and it follows the road's bend, however far behind or ahead of us
      angle += min(max(math.hypot(vx, vy) * self.bend, -MOST_BEND), MOST_BEND) * dt
      c, s = math.cos(angle), math.sin(angle)
    self.vx, self.vy = self.vx * c - self.vy * s, self.vx * s + self.vy * c
    self.yaw += angle
    x, y, yaw = self.off
    size, far = math.hypot(x, y), math.hypot(self.x, self.y)
    if self.kind not in LENGTHS:
      part = 1 - math.exp(-dt / SETTLE)
      dx, dy, turned_by = x * part, y * part, yaw * part
    elif self.moving:
      # A correction may not look like something no vehicle can do: it rolls forward or back, and hardly moves sideways or turns.
      c, s = math.cos(self.yaw), math.sin(self.yaw)
      along, aside = x * c + y * s, y * c - x * s
      along *= 1 - math.exp(-dt / SETTLE)
      pace = min(max(SLIP[0], abs(aside)), SLIP[1]) * dt
      aside = min(max(aside * (1 - math.exp(-dt / SETTLE)), -pace), pace)
      dx, dy = along * c - aside * s, along * s + aside * c
      turned_by = min(max(yaw * (1 - math.exp(-dt / SETTLE)), -SPIN * dt), SPIN * dt)
    else:
      loose = LOOSE[0] + LOOSE[1] * far
      part = min(max((size - loose) / 0.8, 0.0), CREEPS * abs(speed)) * dt / max(size, 1e-6)
      spin = STILL_SPIN[1] * min(abs(speed) / 5.0, 1.0) * dt if abs(yaw) > STILL_SPIN[0] else 0.0
      dx, dy, turned_by = x * part, y * part, min(max(yaw, -spin), spin)
      self.wrong = self.wrong + dt if size > WRONG[0] + WRONG[1] * far or abs(yaw) > 0.9 else 0.0
    self.x, self.y, self.yaw = self.x + dx, self.y + dy, self.yaw + turned_by
    self.off = x - dx, y - dy, yaw - turned_by

  def put(self) -> None:
    """Where it was seen last, at once."""
    x, y, yaw = self.off
    self.x, self.y, self.yaw, self.off, self.wrong = self.x + x, self.y + y, self.yaw + yaw, (0.0, 0.0, 0.0), 0.0


class SeenThings:
  def __init__(self):
    self.known: dict[int, Seen] = {}
    self.age = 1e3  # s since the last report

  @property
  def alive(self) -> bool:
    return self.age < KEEP

  def report(self, things: list[dict], old: float, speed: float, turn: float, fit=None) -> None:
    """``old`` is how many seconds ago the picture was taken, and ``fit(x, y, yaw, moving, half, lane)`` where on the road a
    vehicle belongs that was seen there (snap.py)."""
    self.age = 0.0
    for seen in self.known.values():
      seen.present = False
    for thing in things:
      if not all(math.isfinite(thing[key]) and abs(thing[key]) < 1e4 for key in ("x", "y", "yaw", "z", "vx", "vy")):
        continue
      new = Seen(thing["kind"], thing["x"], thing["y"], thing["yaw"], thing["z"], thing["vx"], thing["vy"],
                 thing["lamp"], thing.get("scale", 1.0), thing["moving"] or math.hypot(thing["vx"], thing["vy"]) > 0)
      new.move(speed, turn, old)
      held = self.known.get(thing["id"])
      if fit is not None and new.kind in LENGTHS and (place := fit(new.x, new.y, new.yaw, new.moving, WIDTHS[new.kind] / 2, held.lane if held else None)):
        new.shift = new.y - place.y
        new.x, new.y, new.yaw, new.lane, new.bend = place.x, place.y, place.yaw, place.lane, place.bend
        pace = math.hypot(new.vx, new.vy)
        new.vx, new.vy = pace * math.cos(new.yaw), pace * math.sin(new.yaw)
      if held is None or abs(new.x - held.x) > 14 or abs(new.y - held.y) > 5:
        self.known[thing["id"]] = new
        continue
      held.looks += 1
      way = turned(new.yaw - held.yaw)
      held.off = new.x - held.x, new.y - held.y, way if abs(way) < 2.0 or not new.moving else 0.0
      if abs(way) >= 2.0 and new.moving:
        held.yaw = new.yaw
      held.kind, held.z, held.vx, held.vy = new.kind, new.z, new.vx, new.vy
      held.lamp, held.moving, held.present, held.lane, held.shift = new.lamp, new.moving, True, new.lane, new.shift
      held.bend += (new.bend - held.bend) * 0.3
      held.scale += (new.scale - held.scale) * 0.2

  def advance(self, speed: float, turn: float, dt: float) -> None:
    self.age += dt
    for number, seen in list(self.known.items()):
      seen.move(speed, turn, dt)
      there = seen.present and self.alive and not seen.hidden and seen.wrong < SURE
      seen.fade += ((1.0 if there else 0.0) - seen.fade) * (1 - math.exp(-dt / (0.07 if seen.hidden or seen.wrong >= SURE else APPEARS if there else LEAVES)))
      if seen.wrong >= SURE and seen.fade < 0.05:
        seen.put()
      if (not seen.present or not self.alive) and seen.fade < 0.02:
        del self.known[number]

  def make_room(self, taken: list[Box]) -> None:
    """Nothing is drawn inside something else: of two vehicles in one place, the one seen longer stays."""
    taken = list(taken)
    vehicles = [seen for seen in self.known.values() if seen.kind in LENGTHS and not seen.hidden and not seen.instead]
    own = taken[0]
    for seen in sorted(vehicles, key=lambda seen: (not seen.present, -seen.looks)):
      # Beside us it is hardly in any picture, but surely not in our own place: it gives way a little with every frame.
      beside = abs(seen.y - own[1]) > 0.9
      box = seen.box
      if beside and overlap(box, own, SPARE):
        seen.y += math.copysign(ASIDE, seen.y - own[1])
        box = seen.box
      x, y = box[:2]
      for other in taken[1:] if beside else taken:
        if (other[0] - x) ** 2 + (other[1] - y) ** 2 < NEARBY and overlap(box, other, SPARE):
          seen.hidden = True
          break
      else:
        taken.append(box)

  def near(self, x: float, y: float, along: float, aside: float) -> Seen | None:
    """The nearest vehicle around a place, by where it is drawn or where it was seen."""
    if not self.alive:
      return None

    def apart(seen: Seen) -> float:
      return min(abs(seen.y - y), abs(seen.y + seen.shift - y))
    found = [seen for seen in self.known.values() if seen.present and seen.kind in LENGTHS and abs(seen.x - x) < along and apart(seen) < aside]
    return min(found, key=lambda seen: math.hypot(seen.x - x, apart(seen)), default=None)

  def lights(self) -> bool:
    return any(seen.kind == "light" and seen.fade > 0.3 and seen.x > 3 for seen in self.known.values())

  def things(self, over) -> list[Thing]:
    """``over(x, y)`` tells whether a place is above the road."""
    shown = [seen for seen in self.known.values() if seen.fade * (1 - seen.instead) > 0.02]
    shown = sorted(shown, key=lambda seen: math.hypot(seen.x if seen.x > 0 else PASSED * seen.x, seen.y))[:MOST]
    result = []
    for seen in shown:
      if seen.kind == "light":
        glow = float(seen.lamp == "red"), float(seen.lamp == "yellow"), 0.0, float(seen.lamp == "green")
        # Over the lanes it hangs from a wire or an arm; at the side it stands on a pole.
        result.append(Thing("hanging_light" if over(seen.x, seen.y) else "traffic_light", seen.x, seen.y,
                            z=min(max(seen.z, LIGHT_HEIGHT[0]), LIGHT_HEIGHT[1]), yaw=seen.yaw, fade=seen.fade,
                            scale=1.25, glow=glow))
        continue
      lit = (0.14, 0.0, 0.0, 0.55) if seen.moving else (0.0, 0.0, 0.0, 0.0)
      result.append(Thing(MODELS.get(seen.kind, seen.kind), seen.x, seen.y, yaw=seen.yaw, fade=seen.fade * (1 - seen.instead),
                           scale=seen.scale, glow=lit, shadow=SHADOWS.get(seen.kind)))
    return result
