"""Turns the messages the comma already publishes into a ``Scene``.

Nothing is detected here. Sources, and what each one can and cannot say:

* ``modelV2``: the driving model's four lane lines, two road edges and planned path.
* ``radarState``: the car being followed. That is the only vehicle ahead openpilot reports.
* On radarless Hondas and Acuras, the factory camera's own list of vehicles in all lanes (``nearby``).
* ``carState`` blind-spot flags or StarPilot's V-ASM: a car beside, side only, so it is drawn in
  the usual blind-spot position rather than at a measured one.
* ``slcVisionObservation``: stop signs with their box in the image, so with a real position, and
  speed-limit signs, which are read without a position and drawn at the right road edge.
* A planned stop in ``modelV2``: drawn as a white stop line where the car means to stop, which is
  not a measurement of the painted line. With no car and no stop sign to stop for, a red traffic
  light stands behind it. No traffic-light detector runs on the comma, so the light is inferred, as
  it is for StarPilot's own stop-light mode; it turns green when the model pulls away again.

What the car has passed is not measured again: it stays where it was last seen and moves with the
car's own motion until it is lost in the fog.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from openpilot.starpilot.system.starport.drive_view.nearby import real_side
from openpilot.starpilot.system.starport.drive_view.orbit import Orbit
from openpilot.starpilot.system.starport.drive_view.scene import (ACTIVE, COLUMNS, DASHED, DISTANCE, EDGE, IDLE, ROAD, ROW_EDGES, ROW_EDGES_BEHIND,
                                                                  ROW_LANES, ROW_LANES_BEHIND, ROW_PATH, ROW_ROAD, ROW_ROAD_BEHIND, ROW_STOPS,
                                                                  SOLID, STOP, Scene, Thing, band, ribbon)

MODEL_X = 192.0 * (np.arange(33) / 32.0) ** 2
CAMERA_TO_BUMPER = 1.52  # m, the windshield camera to the front bumper; radar distances start at the bumper
OWN_LENGTH, VEHICLE_LENGTH = 4.70, 4.62
OWN_X = CAMERA_TO_BUMPER - OWN_LENGTH / 2
OWN_SHADOW, VEHICLE_SHADOW = (2.75, 1.32), (2.75, 1.36)
TRUCK_SCALE = 1.3
LANE_WIDTH = 3.6
LINE_HALF, EDGE_HALF, STOP_LINE_DEPTH = 0.075, 0.09, 0.42  # m, half of each marking's width
LINE_SEEN = 0.25  # lane-line probability that counts as seen
EDGE_TRUST = 1.6  # m, a road edge less certain than this is not drawn
MODEL_STALE = 0.6  # s without a new model frame before the road fades
DASH_PERIOD = 12.0  # m, must match the shader

STOP_SPEED = 1.0  # m/s, a planned speed below this is a planned stop
STOP_RANGE = (9.0, 85.0)  # m, where a newly planned stop may appear
STOP_CONFIRM, STOP_RELEASE = 0.6, 0.8  # s a planned stop must last to appear, and be gone to disappear
STOP_LEAD_MARGIN = 15.0  # m, a car this close past the stop is what the model stops for
SIGN_SCALE = 1.35
LIGHT_HEIGHT, LIGHT_SCALE = 3.1, 1.5
PLANTED = 12.0  # m, closer than this a stop line and its light no longer move on the road
LIGHT_BEYOND = 13.0  # m from the stop line to the traffic light across the junction
GREEN_SECONDS = 4.0
SIGN_CONFIDENCE = 0.7
SIGN_AHEAD = 26.0  # m, where a speed-limit sign appears once it has been read
BLINK_SECONDS = 0.72
OUT_OF_SIGHT = 124.0  # m, past the end of the fog
TRAIL_STEP = 3.0  # m between remembered points of the road behind
JOIN = 15.0  # m behind the car over which the remembered road blends into what is seen now
LINE_JUMP = 1.3  # m sideways between two looks at a line: it is a different line
HIGHWAY = 31.0  # m/s at which the view has fully pulled back
MOVING = 1.5  # m/s
BRAKING = -0.6  # m/s^2, a followed car slowing more than this shows brake lights


def ease(current: float, target: float, dt: float, seconds: float) -> float:
  return target + (current - target) * math.exp(-dt / seconds)


def finite(*values) -> bool:
  return all(math.isfinite(value) for value in values)


@dataclass
class Follow:
  """The car ahead, smoothed and faded in and out."""
  x: float = 0.0
  y: float = 0.0
  speed: float = 0.0
  accel: float = 0.0
  fade: float = 0.0
  brake: float = 0.0

  def update(self, lead, ego_speed: float, dt: float) -> None:
    present = lead is not None
    if present:
      distance, side, speed, accel = lead
      jump = self.fade <= 0.02 or abs(distance - self.x) > 12
      if jump:
        self.x, self.y, self.speed, self.brake = distance, side, speed, 0.0
        self.fade = min(self.fade, 0.02)
      self.x += (speed - ego_speed) * dt
      self.x, self.y = ease(self.x, distance, dt, 0.18), ease(self.y, side, dt, 0.30)
      self.speed, self.accel = speed, accel
    self.fade = ease(self.fade, 1.0 if present else 0.0, dt, 0.22)
    self.brake = ease(self.brake, 1.0 if present and (self.accel < BRAKING or self.speed < 0.4) else 0.0, dt, 0.12)


@dataclass
class Fixed:
  """Something standing on the road, moved past the car by its own motion."""
  kind: str
  x: float
  y: float
  age: float = 0.0
  yaw: float = 0.0
  fade: float = 0.0
  number: str = ""
  lamp: str = ""  # traffic light: "green" for its first seconds here, then dark
  reach: tuple[float, float] = (1.8, 1.8)  # stop line: how far it runs to the left and right

  def move(self, speed: float, turn: float, dt: float) -> None:
    # ``turn`` is the car's yaw rate, positive to the left; the world turns the other way around it.
    angle = -turn * dt
    x, y = self.x - speed * dt, self.y
    self.x, self.y = x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle)
    self.yaw += angle
    self.age += dt
    self.fade = ease(self.fade, 1.0, dt, 0.25)


@dataclass
class Other:
  """A vehicle from the factory camera's list."""
  x: float
  y: float
  yaw: float | None = None
  truck: bool = False
  fade: float = 0.0
  present: bool = True


class PlannedStop:
  """Where the model means to stop, averaged over many plans and kept in place on the road."""

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.x: float | None = None
    self.fade = self.sureness = 0.0
    self.for_sign = self.halted = self.leaving = False
    self._planned = self._clear = self._spread = self._age = 0.0

  def update(self, planned: float | None, lead_x: float | None, speed: float, sign_near: bool, dt: float) -> str:
    """Returns "went" once the car may go again after halting, "passed" when it drove over the line, else ""."""
    behind_lead = planned is not None and lead_x is not None and lead_x < planned + STOP_LEAD_MARGIN
    stopping = planned is not None and not behind_lead
    self._planned = self._planned + dt if stopping else 0.0
    self._clear = 0.0 if stopping else self._clear + dt
    if self.x is None:
      if stopping and planned is not None and self._planned >= STOP_CONFIRM and STOP_RANGE[0] < planned < STOP_RANGE[1]:
        self.x, self.for_sign, self._spread = planned, sign_near, 4.0
      return ""
    self.x -= speed * dt
    self._age += dt
    self.for_sign = self.for_sign or sign_near
    self.halted = self.halted or speed < 0.3 and self.x < 12
    if stopping and planned is not None and speed > 1.0:
      # Each plan differs a little. The longer the line has been there, the less one plan moves it,
      # and the more the plans disagree, the fainter it is.
      error = planned - self.x
      self._spread = ease(self._spread, abs(error), dt, 0.8)
      self.x += min(max(error, -6.0), 6.0) * (1 - math.exp(-dt / min(0.4 + 0.3 * self._age, 1.5)))
    self.sureness = min(max(1.15 - self._spread / 6.0, 0.35), 1.0)
    if self.x < -3.0:
      return "passed"
    if self._clear >= STOP_RELEASE:
      if self.halted and not behind_lead:
        return "went"
      self.leaving = True
    elif stopping:
      self.leaving = False
    self.fade = ease(self.fade, 0.0 if self.leaving else self.sureness, dt, 0.25)
    if self.leaving and self.fade < 0.02:
      self.reset()
    return ""


class Trail:
  """The road already driven: its sides, edges and lane lines every TRAIL_STEP meters, fixed to the ground."""
  LINES = 8  # the road's left and right side, two edges, four lane lines

  def __init__(self):
    self.position = np.zeros(2)
    self.heading = 0.0
    self.travel = 0.0
    self._last = 0.0
    self._points = np.zeros((COLUMNS - 1, self.LINES, 2))  # newest first
    self._alpha = np.zeros((COLUMNS - 1, self.LINES))
    self._kind = np.full((COLUMNS - 1, self.LINES), SOLID, np.float64)
    self._along = np.zeros(COLUMNS - 1)
    self.filled = 0

  def move(self, speed: float, turn: float, dt: float) -> None:
    middle = self.heading + turn * dt / 2
    self.position += np.array((math.cos(middle), math.sin(middle))) * speed * dt
    self.heading += turn * dt
    self.travel += speed * dt

  def _ground(self, points: np.ndarray) -> np.ndarray:
    c, s = math.cos(self.heading), math.sin(self.heading)
    return points @ np.array(((c, s), (-s, c))) + self.position

  def _car(self, points: np.ndarray) -> np.ndarray:
    c, s = math.cos(self.heading), math.sin(self.heading)
    return (points - self.position) @ np.array(((c, -s), (s, c)))

  def _push(self, points: np.ndarray, alpha: np.ndarray, kind: np.ndarray, along: float) -> None:
    for held, value in ((self._points, points), (self._alpha, alpha), (self._kind, kind), (self._along, along)):
      held[1:] = held[:-1].copy()
      held[0] = value
    self.filled = min(self.filled + 1, COLUMNS - 1)

  @staticmethod
  def _jumped(before: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Lines that are now a different line. The road surface may widen at once, but never has a hole."""
    jumped = abs(before - sides) > LINE_JUMP
    jumped[:2] = False
    return jumped

  def record(self, sides: np.ndarray, slopes: np.ndarray, alpha: np.ndarray, kind: np.ndarray) -> None:
    """``sides`` is where each line is beside the car now, in meters to the left."""
    if self.filled == 0:
      for back in (15.0, 12.0, 9.0, 6.0, 3.0):  # the picture starts just ahead of the car; continue it a little
        self._push(self._ground(np.column_stack((np.full(self.LINES, -back), sides - slopes * back))), alpha, kind, self.travel - back)
      self._last = self.travel
    elif self.travel - self._last >= TRAIL_STEP:
      self._last = self.travel
      jumped = self._jumped(self._car(self._points[0])[:, 1], sides)
      self._alpha[0][jumped] = 0.0
      self._push(self._ground(np.column_stack((np.zeros(self.LINES), sides))), np.where(jumped, 0.0, alpha), kind, self.travel)

  def behind(self, sides: np.ndarray, slopes: np.ndarray, bend: float, alpha: np.ndarray, kind: np.ndarray):
    """x, y, alpha and kind of every line (LINES, COLUMNS) and the dash position (COLUMNS), from the car backward.

    Two looks at the same line never agree exactly, so near the car the remembered line is eased into
    the direction the model sees it in now. ``bend`` is the car's own curvature, to the left."""
    points = self._car(self._points)
    back = np.minimum(points[..., 0], 0.0)
    now = sides + slopes * back + 0.5 * bend * back * back
    near = np.clip(1 + back / JOIN, 0, 1) ** 2 * (abs(points[..., 1] - now) < LINE_JUMP)
    points[..., 1] += (now - points[..., 1]) * near
    points[self.filled:] = points[max(self.filled - 1, 0)]
    shown = self._alpha.copy()
    shown[self.filled:] = 0.0
    jumped = self._jumped(points[0, :, 1], sides)
    first = np.stack((np.zeros(self.LINES), sides), axis=1)
    every = np.concatenate((first[None], points))
    along = np.concatenate(((self.travel,), self._along))
    return (every[..., 0].T, every[..., 1].T, np.vstack((np.where(jumped, 0.0, alpha), shown)).T, np.vstack((kind, self._kind)).T, along)


class World:
  def __init__(self):
    self.scene = Scene()
    self.orbit = Orbit()
    self.trail = Trail()
    self.clock = 0.0
    self.speed = self.turn = 0.0
    self.lead = Follow()
    self._doubt, self._doubt_gone = False, 0.0
    self.stop = PlannedStop()
    self.stop_line: Fixed | None = None
    self.signal: Fixed | None = None
    self.fixed: list[Fixed] = []
    self.beside = [0.0, 0.0]
    self.others: dict[int, Other] = {}
    self.road_fade = 0.0
    self._model_age = 1e3
    self._lanes = np.tile(np.array([[1.5], [0.5], [-0.5], [-1.5]]) * LANE_WIDTH, (1, len(DISTANCE)))
    self._edges = np.tile(np.array([[2.2], [-2.2]]) * LANE_WIDTH, (1, len(DISTANCE)))
    self._path = np.zeros(len(DISTANCE))
    self._track = np.zeros((2, 33))  # the planned path itself, point by point
    self._cut, self._end = 0.0, 0.0
    self._lane_seen, self._edge_seen = np.zeros(4), np.zeros(2)
    self._path_end = 60.0
    self._planned: float | None = None
    self._active = 0.0
    self._reach = 60.0
    self._sign_box: tuple | None = None
    self._sign_sample = 0
    self._limit: tuple | None = None
    self._braking = 0.0

  # Reading messages

  @staticmethod
  def _along(xs, ys):
    """A line from the model, sampled at DISTANCE; y becomes left-positive."""
    xs, ys = np.array(xs, np.float64), -np.array(ys, np.float64)
    if len(xs) < 5 or len(xs) != len(ys) or not (np.isfinite(xs).all() and np.isfinite(ys).all()):
      return None
    y = np.interp(DISTANCE, xs, ys)
    # Round off the corners between the model's sparse points.
    for _ in range(2):
      y[1:-1] = 0.25 * y[:-2] + 0.5 * y[1:-1] + 0.25 * y[2:]
    return y

  @staticmethod
  def _blend(held: np.ndarray, row: int, value: np.ndarray, amount: float) -> None:
    # A lane change renumbers the lines: jump to the new line instead of sliding across the lane.
    held[row] = value if abs(value[4] - held[row][4]) > 1.3 else held[row] + (value - held[row]) * amount

  def read_model(self, model, dt: float) -> None:
    amount = 1 - math.exp(-max(dt, 0.02) / 0.09)
    track = np.array((list(model.position.x), list(model.position.y)), np.float64)
    if track.shape == (2, 33) and np.isfinite(track).all():
      track[1] = -track[1]
      self._track = track if abs(track - self._track).max() > 25 else self._track + (track - self._track) * amount
      # The same path as a sideways offset per distance, for placing things; a tight turn stops moving ahead.
      ahead = np.maximum.accumulate(self._track[0]) + np.arange(33) * 1e-6
      if ahead[-1] > 4:
        self._path = self._along(ahead, -self._track[1])
    self._path_end = float(model.position.x[len(model.position.x) - 1]) if len(model.position.x) else 0.0
    for index, (line, probability) in enumerate(zip(model.laneLines, model.laneLineProbs, strict=False)):
      value = self._along(line.x, line.y)
      if index < 4 and value is not None:
        self._blend(self._lanes, index, value, amount)
        self._lane_seen[index] = probability if math.isfinite(probability) else 0.0
    for index, (edge, spread) in enumerate(zip(model.roadEdges, model.roadEdgeStds, strict=False)):
      value = self._along(edge.x, edge.y)
      if index < 2 and value is not None:
        self._blend(self._edges, index, value, amount)
        self._edge_seen[index] = float(np.clip((EDGE_TRUST - spread) / 0.8, 0, 1)) if math.isfinite(spread) else 0.0
    self._planned = self.planned_stop(model)
    rates = model.orientationRate.z
    # The model's frame has z down, so its positive yaw is to the right.
    self.turn = -float(rates[0]) if len(rates) and math.isfinite(rates[0]) else 0.0

  @staticmethod
  def planned_stop(model) -> float | None:
    """How far ahead the model plans to be standing still, or None while it plans to keep moving."""
    speeds, distances = model.velocity.x, model.position.x
    if len(speeds) != len(distances):
      return None
    for index, speed in enumerate(speeds):
      if speed < STOP_SPEED:
        distance = float(distances[index])
        return max(distance, 0.0) if math.isfinite(distance) else None
    return None

  @staticmethod
  def read_lead(radar):
    lead = radar.leadOne
    if not lead.present:
      return None
    values = float(lead.dRel) + CAMERA_TO_BUMPER, float(lead.yRel), float(lead.vLead), float(lead.aLeadK)
    return values if finite(*values) and 1.0 < values[0] < 180 else None

  def believe(self, lead, parked: bool, dt: float):
    """The car ahead, unless it was first there while parked: the driving model calls a garage door or a wall a stopped car.

    It stays hidden after setting off, until it moves by itself or is out of sight.
    """
    if lead is None:
      self._doubt_gone += dt
      if self._doubt_gone > 1.0:
        self._doubt = False
      return None
    self._doubt_gone = 0.0
    self._doubt = parked or self._doubt and lead[2] < MOVING
    return None if self._doubt else lead

  def read_stop_sign(self, sample, speed: float) -> None:
    """``sample`` is a fresh ``StopEvidence``; two boxes in a row make a sign, placed where the image puts it."""
    from openpilot.starpilot.speed_limits.vision.stop_observation import ROAD_FOCAL_PX, STOP_SIGN_HEIGHT_M
    if sample is None or sample.observed_ns == self._sign_sample:
      return
    self._sign_sample = sample.observed_ns
    boxes = [box for box in sample.boxes if box.confidence >= SIGN_CONFIDENCE]
    focal = ROAD_FOCAL_PX.get((sample.width, sample.height)) if sample.stream == "road" else None
    if not boxes or not focal:
      self._sign_box = None
      return
    x1, y1, x2, y2 = max(boxes, key=lambda box: box.confidence).bbox
    ahead = focal * STOP_SIGN_HEIGHT_M / max(y2 - y1, 1)
    # The picture is about a quarter second old by the time its result arrives.
    placed = ahead - speed * 0.25, -((x1 + x2) / 2 - sample.width / 2) / focal * ahead
    seen, self._sign_box = self._sign_box, placed
    if seen is None or not 4 < placed[0] < 120 or abs(placed[1]) > 25:
      return
    known = next((item for item in self.fixed if item.kind == "stop_sign" and item.x > -4 and abs(item.x - placed[0]) < 18), None)
    if known is None:
      self.fixed.append(Fixed("stop_sign", *placed, yaw=self._heading(placed[0])))
    else:
      known.x, known.y = known.x + 0.5 * (placed[0] - known.x), known.y + 0.5 * (placed[1] - known.y)

  def read_speed_sign(self, limit_mps: float | None, episode, metric: bool) -> None:
    """A newly read limit sign; the first one after starting is only remembered, since its sign may be long gone."""
    if limit_mps is None or not math.isfinite(limit_mps) or not 1 < limit_mps < 60:
      return
    key = episode, round(limit_mps, 2)
    previous, self._limit = self._limit, key
    if previous is None or previous == key or previous[1] == key[1] and previous[0] == key[0] or self.speed < 2:
      return
    if any(item.kind == "speed_sign" and item.age < 2 for item in self.fixed):
      return
    number = str(round(limit_mps * (3.6 if metric else 2.236936)))
    self.fixed.append(Fixed("speed_sign", SIGN_AHEAD, float(np.interp(SIGN_AHEAD, DISTANCE, self._right_side())) - 1.1,
                            yaw=self._heading(SIGN_AHEAD), number=number))

  # Building the scene

  def _right_side(self):
    if self._edge_seen[1] > 0.2:
      return self._edges[1]
    row = 3 if self._lane_seen[3] > LINE_SEEN else 2
    return self._lanes[row] - 0.8

  def _left_side(self):
    if self._edge_seen[0] > 0.2:
      return self._edges[0]
    row = 0 if self._lane_seen[0] > LINE_SEEN else 1
    return self._lanes[row] + 0.8

  def track_others(self, vehicles, speed: float, dt: float) -> None:
    """Follow each listed vehicle by its number; the followed car already comes from openpilot."""
    for other in self.others.values():
      other.present = False
    for vehicle in vehicles:
      x = vehicle.distance + CAMERA_TO_BUMPER
      y = real_side(vehicle.side, float(np.interp(x, DISTANCE, self._path)))
      if not finite(x, y) or not -12 < x < 120 or abs(y) > 20:
        continue
      if self.lead.fade > 0.3 and (vehicle.lead or abs(x - self.lead.x) < 7 and abs(y - self.lead.y) < 1.8):
        continue
      other = self.others.get(vehicle.id)
      if other is None or abs(other.x - x) > 15 or abs(other.y - y) > 5:
        other = self.others[vehicle.id] = Other(x, y)
      other.x, other.y = ease(other.x, x, dt, 0.25), ease(other.y, y, dt, 0.35)
      other.yaw, other.truck, other.present = vehicle.heading, vehicle.truck, True
    for number, other in list(self.others.items()):
      other.fade = ease(other.fade, 1.0 if other.present else 0.0, dt, 0.25)
      if not other.present and other.fade < 0.02:
        del self.others[number]

  def update(self, dt: float, *, speed: float, model=None, lead=None, others=(), beside=(False, False), blinkers=(False, False), braking: bool = False,
             active: bool = False, parked: bool = False) -> Scene:
    """Advance by ``dt`` seconds. ``model`` is only passed when it is new; the rest is the current state."""
    dt = min(max(dt, 0.0), 0.25)
    self.clock += dt
    self.speed = speed = max(0.0, speed) if math.isfinite(speed) else 0.0
    self.trail.move(speed, self.turn, dt)
    self._model_age = 0.0 if model is not None else self._model_age + dt
    if model is not None:
      self.read_model(model, dt)
    live = self._model_age < MODEL_STALE
    self.road_fade = ease(self.road_fade, 1.0 if live else 0.0, dt, 0.35)
    self._active = ease(self._active, 1.0 if active else 0.0, dt, 0.15)
    self.lead.update(self.believe(lead if live else None, parked, dt), speed, dt)
    self.track_others(others if live else (), speed, dt)
    for item in self.fixed:
      item.move(speed, self.turn, dt)
    self.fixed = [item for item in self.fixed if math.hypot(item.x, item.y) < OUT_OF_SIGHT]
    sign_near = any(item.kind == "stop_sign" and -4 < item.x < 60 for item in self.fixed)
    if ended := self.stop.update(self._planned if live else None, self.lead.x if self.lead.fade > 0.3 else None, speed, sign_near, dt):
      self._leave_stop(ended)
    self._place_stop(speed, dt)
    self.beside = [ease(value, 1.0 if there else 0.0, dt, 0.20) for value, there in zip(self.beside, beside, strict=True)]
    self._braking = ease(self._braking, 1.0 if braking else 0.0, dt, 0.08)

    scene = self.scene
    self._road(scene)
    scene.things = self._things(blinkers)
    scene.eye, scene.look = self.orbit.update(dt, min(speed / HIGHWAY, 1.0))
    return scene

  def _light_place(self, x: float) -> tuple[float, float]:
    """On its pole at the right roadside, clear of the speed readout, however wide the road is."""
    x += LIGHT_BEYOND
    path = float(np.interp(x, DISTANCE, self._path))
    return x, float(np.clip(np.interp(x, DISTANCE, self._right_side()) - 0.9, path - 7.5, path - 3.2))

  def _line_place(self, x: float) -> tuple[float, tuple[float, float]]:
    """The middle of a stop line, and its reach to the lane's own lines."""
    at = max(x, 0.0)
    middle = float(np.interp(at, DISTANCE, self._path))
    reach = [1.8, 1.8]
    for index, (row, sign) in enumerate(((1, 1.0), (2, -1.0))):
      if self._lane_seen[row] > LINE_SEEN:
        reach[index] = float(np.clip((np.interp(at, DISTANCE, self._lanes[row]) - middle) * sign, 0.9, 3.2))
    return middle, (reach[0], reach[1])

  def _leave_stop(self, ended: str) -> None:
    """The stop is over: its line and light stay behind as part of the road."""
    for item in (self.stop_line, None if self.stop.for_sign else self.signal):
      if item is not None and item.fade > 0.05:
        item.age, item.lamp = 0.0, "green" if ended == "went" else ""
        self.fixed.append(item)
    self.stop.reset()

  def _place_stop(self, speed: float, dt: float) -> None:
    """Plant the stop's line and light: adjusted from afar, and left where they stand once the car is close."""
    stop = self.stop
    if stop.x is None:
      self.stop_line = self.signal = None
      return
    middle, reach = self._line_place(stop.x)
    x, y = self._light_place(stop.x)
    line = self.stop_line = self.stop_line or Fixed("stop_line", stop.x, middle, yaw=self._heading(stop.x))
    signal = self.signal = self.signal or Fixed("traffic_light", x, y, yaw=self._heading(x))
    shown = signal.fade
    for item in (line, signal):
      item.move(speed, self.turn, dt)
    if stop.x > PLANTED:
      line.x, signal.x = stop.x, x
      line.y, line.yaw = ease(line.y, middle, dt, 0.3), ease(line.yaw, self._heading(stop.x), dt, 0.3)
      signal.y, signal.yaw = ease(signal.y, y, dt, 0.5), ease(signal.yaw, self._heading(x), dt, 0.5)
      line.reach = ease(line.reach[0], reach[0], dt, 0.3), ease(line.reach[1], reach[1], dt, 0.3)
    line.fade = stop.fade
    signal.fade = ease(shown, 0.0 if stop.leaving else 1.0, dt, 0.25)

  @staticmethod
  def _bar(strips, row: int, x: float, y: float, yaw: float, reach, alpha: float) -> None:
    """A line straight across the lane."""
    offset = np.linspace(reach[0], -reach[1], COLUMNS)
    c, s = math.cos(yaw), math.sin(yaw)
    ribbon(strips, row, x - s * offset, y + c * offset, STOP_LINE_DEPTH, STOP, alpha, 0.0)

  def _road(self, scene: Scene) -> None:
    strips, seen = scene.strips, self._lane_seen
    # The model's lines are only good about as far as its plan, so like the camera view, do not draw them far beyond it.
    self._reach = ease(self._reach, float(np.clip(self._path_end, 40, 110)), 0.05, 0.5)
    fade = self.road_fade * np.clip((self._reach + 30.0 - DISTANCE) / 30.0, 0, 1)
    # Nothing is known about the road past a stop, which may be a crossing: let it end just beyond the line or the sign.
    ends = [item.x for item in self.fixed if item.kind == "stop_sign" and item.fade > 0.3 and item.x > -4]
    if self.stop.x is not None and self.stop.fade > 0.2:
      ends.append(self.stop.x)
    self._cut = ease(self._cut, 1.0 if ends else 0.0, 0.05, 0.3)
    if ends:
      self._end = max(min(ends), 2.0)
    if self._cut > 0.01:
      fade = fade * (1 - self._cut * (1 - np.clip((self._end + 7.0 - DISTANCE) / 6.0, 0, 1)))

    # A line with another line beyond it divides two lanes, so it is dashed; the outermost ones are solid.
    # How sure the model is of a line or an edge decides how clearly it is drawn.
    lines = np.vstack((self._left_side(), self._right_side(), self._edges, self._lanes))
    kinds = np.array((ROAD, ROAD, EDGE, EDGE, SOLID, DASHED if seen[0] > 0.5 else SOLID, DASHED if seen[3] > 0.5 else SOLID, SOLID), np.float64)
    shown = np.concatenate(((1.0, 1.0), self._edge_seen, np.clip((seen - 0.10) / 0.35, 0, 1)))
    base = DASH_PERIOD * math.floor(self.trail.travel / DASH_PERIOD)
    along = DISTANCE + (self.trail.travel - base)
    x = np.broadcast_to(DISTANCE, (4, COLUMNS))
    band(strips, ROW_ROAD, (DISTANCE, lines[0]), (DISTANCE, lines[1]), ROAD, fade, along)
    ribbon(strips, ROW_EDGES, x[:2], lines[2:4], EDGE_HALF, kinds[2:4, None], shown[2:4, None] * fade, along)
    ribbon(strips, ROW_LANES, x, lines[4:], LINE_HALF, kinds[4:, None], shown[4:, None] * fade, along)

    now = shown * self.road_fade
    slopes = (lines[:, 8] - lines[:, 0]) / DISTANCE[8]
    if self.road_fade > 0.05:
      self.trail.record(lines[:, 0], slopes, now, kinds)
    bend = float(np.clip(self.turn / max(self.speed, 2.0), -0.15, 0.15))
    past_x, past_y, alpha, kind, along = self.trail.behind(lines[:, 0], slopes, bend, now, kinds)
    along = along - base
    band(strips, ROW_ROAD_BEHIND, (past_x[0], past_y[0]), (past_x[1], past_y[1]), ROAD, np.minimum(alpha[0], alpha[1]), along)
    ribbon(strips, ROW_EDGES_BEHIND, past_x[2:4], past_y[2:4], EDGE_HALF, kind[2:4], alpha[2:4], along)
    ribbon(strips, ROW_LANES_BEHIND, past_x[4:], past_y[4:], LINE_HALF, kind[4:], alpha[4:], along)

    # The planned path, from the bumper to the car ahead, the stop line or its own end.
    end = 100.0
    if self.lead.fade > 0.2:
      end = min(end, self.lead.x - 1.0)
    if self.stop.x is not None:
      end = min(end, self.stop.x)
    track = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(self._track, axis=1))))) + np.arange(33) * 1e-6
    ahead = np.maximum.accumulate(self._track[0]) + np.arange(33) * 1e-6
    first, last = (float(np.interp(value, ahead, track)) for value in (CAMERA_TO_BUMPER + 0.4, end))
    length = min(last, 100.0) - first
    place = first + max(length, 0.01) * np.linspace(0, 1, COLUMNS) ** 1.4
    alpha = np.clip(1.15 - ((place - first) / max(length, 25.0)) ** 1.6, 0, 1) * np.clip((length - 1.5) / 4.0, 0, 1) * self.road_fade
    active = self._active > 0.5
    ribbon(strips, ROW_PATH, np.interp(place, track, self._track[0]), np.interp(place, track, self._track[1]), 0.76 if active else 0.60,
           ACTIVE if active else IDLE, alpha * abs(self._active - 0.5) * 2, 0.0)

    stops = strips[ROW_STOPS]
    stops[...] = 0.0
    passed = sorted((item for item in self.fixed if item.kind == "stop_line"), key=lambda item: abs(item.x))[:len(stops) - 1]
    for row, item in enumerate(passed, 1):
      self._bar(stops, row, item.x, item.y, item.yaw, item.reach, item.fade)
    if (line := self.stop_line) is not None:
      self._bar(stops, 0, line.x, line.y, line.yaw, line.reach, line.fade * self.road_fade)

  def _heading(self, x: float) -> float:
    ahead, here = np.interp((x + 3.0, x - 3.0), DISTANCE, self._path)
    return math.atan2(float(ahead - here), 6.0)

  def _things(self, blinkers) -> list[Thing]:
    lit = self.clock % BLINK_SECONDS < BLINK_SECONDS * 0.55
    things = [Thing("own", OWN_X, 0.0, shadow=OWN_SHADOW,
                    glow=(0.16 + 0.84 * self._braking, float(blinkers[0] and lit), float(blinkers[1] and lit), 0.7))]
    if self.lead.fade > 0.02:
      x = self.lead.x + VEHICLE_LENGTH / 2
      things.append(Thing("vehicle", x, self.lead.y, yaw=self._heading(x), fade=self.lead.fade, shadow=VEHICLE_SHADOW,
                          glow=(0.12 + 0.88 * self.lead.brake, 0.0, 0.0, 0.4)))
    for side, (shown, sign) in enumerate(zip(self.beside, (1.0, -1.0), strict=True)):
      if shown > 0.02 and not any(other.fade > 0.3 and -9 < other.x < 4 and 1.5 < other.y * sign < 6 for other in self.others.values()):
        outer, inner = (0, 1) if side == 0 else (3, 2)
        width = abs(float(self._lanes[outer][4] - self._lanes[inner][4])) if self._lane_seen[outer] > LINE_SEEN else LANE_WIDTH
        edge = float(self._lanes[inner][4]) if self._lane_seen[inner] > LINE_SEEN else sign * LANE_WIDTH / 2
        y = edge + sign * min(max(width, 3.0), 4.2) / 2
        things.append(Thing("vehicle", OWN_X - 2.4, y, fade=shown, shadow=VEHICLE_SHADOW, glow=(0.12, 0.0, 0.0, 0.4)))
    for other in self.others.values():
      scale = TRUCK_SCALE if other.truck else 1.0
      x = other.x + VEHICLE_LENGTH * scale / 2
      things.append(Thing("vehicle", x, other.y, yaw=self._heading(x) if other.yaw is None else other.yaw, fade=other.fade, scale=scale,
                          shadow=(VEHICLE_SHADOW[0] * scale, VEHICLE_SHADOW[1] * scale), glow=(0.12, 0.0, 0.0, 0.4)))
    for item in self.fixed:
      if item.kind == "stop_line":
        continue
      light = item.kind == "traffic_light"
      green = float(item.lamp == "green") * min(max(GREEN_SECONDS - item.age, 0.0), 1.0)
      things.append(Thing(item.kind, item.x, item.y, z=LIGHT_HEIGHT if light else 0.0, yaw=item.yaw, fade=item.fade,
                          scale=LIGHT_SCALE if light else SIGN_SCALE, number=item.number, glow=(0.0, 0.0, 0.0, green)))
    if (signal := self.signal) is not None and not self.stop.for_sign:
      things.append(Thing("traffic_light", signal.x, signal.y, z=LIGHT_HEIGHT, yaw=signal.yaw, fade=signal.fade * self.road_fade, scale=LIGHT_SCALE,
                          glow=(1.0, 0.0, 0.0, 0.0)))
    return things
