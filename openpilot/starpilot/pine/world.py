"""Turns the messages the comma already publishes into a ``Scene``.

Sources, and what each one can and cannot say:

* ``modelV2``: the driving model's four lane lines, two road edges and planned path.
* ``radarState``: the car being followed. That is the only vehicle ahead openpilot reports.
* ``sense``, a small reader of the comma's own cameras that only runs while this view is open: how each lane
  line is painted, further lanes, vehicles of all kinds standing, passing and oncoming, people, traffic lights.
* ``sense["map"]``, the mapped roads around the car once they agree with the cameras (``mapped``): cross streets,
  junctions, the other side of a divided road, and our own road beyond what the cameras see of it.
* On radarless Hondas and Acuras, the factory camera's own list of vehicles in all lanes (``nearby``).
* ``carState`` blind-spot flags or StarPilot's V-ASM: a car beside, side only, so it is drawn in
  the usual blind-spot position rather than at a measured one.
* ``slcVisionObservation``: stop signs with their box in the image, so with a real position, and
  speed-limit signs, which are read without a position and drawn at the right road edge.
* ``sense["walls"]``, what stands around us in a parking garage or a yard (``walls``): the road ends there.
* A planned stop in ``modelV2``: drawn as a white stop line where the car means to stop, which is
  not a measurement of the painted line. With no car and no stop sign to stop for, and no traffic light
  seen by the camera reader, a red light is inferred behind it, as it is for StarPilot's own stop-light
  mode; it turns green when the model pulls away again.

What the car has passed is not measured again: it stays where it was last seen and moves with the
car's own motion until it is lost in the fog.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from openpilot.starpilot.pine.boxes import NOSE
from openpilot.starpilot.pine.lines import Markings
from openpilot.starpilot.pine.mapped import MapLayer
from openpilot.starpilot.pine.memory import Memory
from openpilot.starpilot.pine.nearby import real_side
from openpilot.starpilot.pine.orbit import Orbit
from openpilot.starpilot.pine.route import RouteLayer
from openpilot.starpilot.pine.scene import (ACTIVE, COLUMNS, DISTANCE, DOUBLE, EDGE, IDLE, LANES, PAINT, ROAD, ROW_EDGES,
                                                                  ROW_EDGES_BEHIND, ROW_LANES, ROW_LANES_BEHIND, ROW_MEDIAN, ROW_MEDIAN_BEHIND,
                                                                  ROW_PATH, ROW_ROAD, ROW_ROAD_BEHIND, ROW_STOPS, SOLID, STOP, TURN, YELLOW, Remembered, Scene,
                                                                  Thing, band, fresh, ribbon)
from openpilot.starpilot.pine.snap import Behind, Road, on_road
from openpilot.starpilot.pine.seen import LENGTHS, MODELS, SHADOWS, WIDTHS, SeenThings
from openpilot.starpilot.pine.walls import Walls

MODEL_X = 192.0 * (np.arange(33) / 32.0) ** 2
CAMERA_TO_RADAR = 1.52  # m, what openpilot takes off the distances its driving model sees, to have them as a radar would
OWN_LENGTH, VEHICLE_LENGTH = 4.70, 4.62
OWN_X = NOSE - OWN_LENGTH / 2
OWN_SHADOW, VEHICLE_SHADOW = (2.75, 1.32), SHADOWS["car"]
TRUCK_SCALE = 1.3
LANE_WIDTH = 3.6
LINE_HALF, DOUBLE_HALF, EDGE_HALF, STOP_LINE_DEPTH = 0.075, 0.20, 0.09, 0.42  # m, half of each marking's width
PAINT_SEEN = 0.75  # how clearly a line is drawn whose paint was read
LINE_SEEN = 0.25  # lane-line probability that counts as seen
EDGE_TRUST = 1.6  # m, a road edge less certain than this is not drawn
MODEL_STALE = 0.6  # s without a new model frame before the road fades
NO_LINE, SURE_LINE = 0.28, 0.45  # probability of our own lane's better line: none, and certainly one
NO_EDGE, SURE_EDGE = 1.9, 1.5  # m of doubt about the better road edge: none, and certainly one
SLOW_PLACE, SLOW_PLACE_SEEN = 8.0, 14.0  # m/s below which, without lane lines, no more of a road is drawn ahead than is planned, or so many m
WALL_RANGE = 9.0  # m ahead, where something solid that is no vehicle is shown while parked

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
SCREEN_LATE = 0.15  # s from here to the car's screen: drawing, video compression, the cable and the car's own display
WINDOW_KEEPS = 1.5  # s without a report before what was seen through the side windows is gone
OUT_OF_SIGHT = 124.0  # m, past the end of the fog
TRAIL_STEP = 3.0  # m between remembered points of the road behind
JOIN = 18.0  # m behind the car over which the remembered road blends into what is seen now
IN_OUR_LANE = 1.2  # m from our path that the middle of a vehicle in our way is at most
NEVER_BLIND = 8.0  # m/s from which the driving model surely follows whatever is in front of us
SAME_LINE, NEAR_BY = 1.5, 8  # m apart at most, at this column about ten meters ahead
LINE_JUMP = 0.8  # m sideways between two looks at a line: it is a different line
HIGHWAY = 31.0  # m/s at which the view has fully pulled back
MOVING = 1.5  # m/s
BRAKING = -0.6  # m/s^2, a followed car slowing more than this shows brake lights
BEHIND_FROM = -4.0  # m, farther back than this something is behind us
BEHIND_RANGE = (13.0, 30.0), (24.0, 60.0)  # m behind us at which the view shows all of it, and begins to; and the same where we signal to
BEFORE_EYE = 4.5, 7.5  # m from the eye: hidden, and seen clearly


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
  """The road already driven: its sides, edges, lane lines and what lies between two yellow ones, every TRAIL_STEP meters, fixed to the ground."""
  BEFORE = 5  # points put behind us when the view opens
  LINES = 4 + LANES + 2  # the road's left and right side, two edges, the lane lines, both sides of a turn lane or median

  def __init__(self):
    self.position = np.zeros(2)
    self.heading = 0.0
    self.travel = 0.0
    self._last = 0.0
    self._x, self._y = np.zeros((COLUMNS - 1, self.LINES)), np.zeros((COLUMNS - 1, self.LINES))  # newest first
    self._alpha = np.zeros((COLUMNS - 1, self.LINES))
    self._kind = np.full((COLUMNS - 1, self.LINES), SOLID, np.float64)
    self._along = np.zeros((COLUMNS - 1, self.LINES))
    self.filled = 0

  def move(self, speed: float, turn: float, dt: float) -> None:
    middle = self.heading + turn * dt / 2
    self.position[0] += math.cos(middle) * speed * dt
    self.position[1] += math.sin(middle) * speed * dt
    self.heading += turn * dt
    self.travel += speed * dt

  # Plain sums: a product of stacked matrices takes several milliseconds on the comma's slow cores.

  def _ground(self, x, y):
    c, s = math.cos(self.heading), math.sin(self.heading)
    return x * c - y * s + self.position[0], x * s + y * c + self.position[1]

  def _car(self, x, y):
    c, s = math.cos(self.heading), math.sin(self.heading)
    x, y = x - self.position[0], y - self.position[1]
    return x * c + y * s, y * c - x * s

  def _push(self, x: np.ndarray, y: np.ndarray, alpha: np.ndarray, kind: np.ndarray, along: np.ndarray) -> None:
    for held, value in ((self._x, x), (self._y, y), (self._alpha, alpha), (self._kind, kind), (self._along, along)):
      held[1:] = held[:-1].copy()
      held[0] = value
    self.filled = min(self.filled + 1, COLUMNS - 1)

  @staticmethod
  def _jumped(before: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Lines that are now a different line. The road surface may widen at once, but never has a hole."""
    jumped = abs(before - sides) > LINE_JUMP
    jumped[:2] = False
    return jumped

  def record(self, sides: np.ndarray, slopes: np.ndarray, alpha: np.ndarray, kind: np.ndarray, along: np.ndarray) -> None:
    """``sides`` is where each line is beside the car now, in meters to the left; ``along`` where its dashes are."""
    if self.filled == 0 or self.filled == self.BEFORE and self.travel - self._last < 0.05:
      self.filled = 0  # not moved yet: what is seen gets clearer all the time
      for back in (15.0, 12.0, 9.0, 6.0, 3.0):  # the picture starts just ahead of the car; continue it a little
        self._push(*self._ground(np.full(self.LINES, -back), sides - slopes * back), alpha, kind, along - back)
      self._last = self.travel
    elif self.travel - self._last >= TRAIL_STEP:
      self._last = self.travel
      jumped = self._jumped(self._car(self._x[0], self._y[0])[1], sides)
      self._alpha[0][jumped] = 0.0
      self._push(*self._ground(np.zeros(self.LINES), sides), np.where(jumped, 0.0, alpha), kind, along)

  def behind(self, sides: np.ndarray, slopes: np.ndarray, bend: float, alpha: np.ndarray, kind: np.ndarray, along: np.ndarray):
    """x, y, alpha, kind and dash position of every line (LINES, COLUMNS), from the car backward.

    Two looks at the same line never agree exactly, so near the car the remembered line is eased into
    the direction the model sees it in now. ``bend`` is the car's own curvature, to the left."""
    x, y = self._car(self._x, self._y)
    # Only the newest few points are near enough to be eased.
    recent = int(JOIN / TRAIL_STEP) + 2
    back = np.minimum(x[:recent], 0.0)
    now = sides + slopes * back + 0.5 * bend * back * back
    near = np.clip(1 + back / JOIN, 0, 1)
    near = near * near * (3 - 2 * near) * (abs(y[:recent] - now) < LINE_JUMP)  # starts and ends without a bend in the line
    y[:recent] += (now - y[:recent]) * near
    jumped = self._jumped(y[0], sides)
    result = np.empty((5, COLUMNS, self.LINES))
    for index, (first, rest) in enumerate(((0.0, x), (sides, y), (np.where(jumped, 0.0, alpha), self._alpha), (kind, self._kind), (along, self._along))):
      result[index, 0], result[index, 1:] = first, rest
    if self.filled < COLUMNS - 1:
      result[:2, self.filled + 1:] = result[:2, self.filled:self.filled + 1]
      result[2, self.filled + 1:] = 0.0
    return result.transpose(0, 2, 1)


class World:
  def __init__(self):
    self.scene = Scene()
    self.every = 1  # of so many pictures the road is worked out for one
    self._waited, self._since, self._moved = 0, 0.0, (0.0, 0.0, 0.0)  # since then
    self._model = None  # the newest one, until then
    self._own_road: Road | None = None  # for snapping vehicles to it
    self._yellow_row: int | None = None  # which line is the one between us and oncoming traffic
    self._coming = 0.0  # how much of the view what comes up behind us needs, 0 to 1
    self._streets = None
    self.mapped = MapLayer()
    self.route = RouteLayer()
    self.scene.mapped, self.scene.route = self.mapped.scene, self.route.scene
    self.orbit = Orbit()
    self.trail = Trail()
    self.memory = Memory()
    self.walls = Walls()
    self._least = 40.0  # m, how far the road is drawn at least
    self._renumbered = False
    self.clock = 0.0
    self.speed = self.turn = 0.0
    self.lead = Follow()
    self._doubt, self._doubt_gone = False, 0.0
    self.stop = PlannedStop()
    self.stop_line: Fixed | None = None
    self.signal: Fixed | None = None
    self.fixed: list[Fixed] = []
    self.beside = [0.0, 0.0]
    self._window_there, self._window_x, self._window_truck = [False, False], [OWN_X - 2.4, OWN_X - 2.4], [False, False]
    self._window_age = 1e3
    self.others: dict[int, Other] = {}
    self.seen = SeenThings()
    self.markings = Markings()
    self.lead_kind = "car"
    self._lead_votes = 0.0
    self._wall = 0.0  # how clearly the wall ahead is drawn
    self._wall_at = (0.0, 0.0)
    self.road_fade = 0.0
    self.road_there = 1.0  # 0 on a driveway or a parking lot, where the model sees no lane and no road edge
    self._road_sure = 1.0
    self._model_age = 1e3
    self._lanes = np.tile(np.array([[1.5], [0.5], [-0.5], [-1.5]]) * LANE_WIDTH, (1, len(DISTANCE)))
    self._edges = np.tile(np.array([[2.2], [-2.2]]) * LANE_WIDTH, (1, len(DISTANCE)))
    self._sides = self._edges.copy()
    self._sides_away = np.zeros((2, len(DISTANCE)))  # how far each is from the middle of our lane, outward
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
    lines = [self._along(line.x, line.y) for line in model.laneLines]
    if len(lines) == 4 and all(line is not None for line in lines):
      self._renumber(lines)
    for index, (value, probability) in enumerate(zip(lines, model.laneLineProbs, strict=False)):
      if index < 4 and value is not None:
        self._blend(self._lanes, index, value, amount)
        self._lane_seen[index] = probability if math.isfinite(probability) else 0.0
    for index, (edge, spread) in enumerate(zip(model.roadEdges, model.roadEdgeStds, strict=False)):
      value = self._along(edge.x, edge.y)
      if index < 2 and value is not None:
        self._blend(self._edges, index, value, amount)
        self._edge_seen[index] = float(np.clip((EDGE_TRUST - spread) / 0.8, 0, 1)) if math.isfinite(spread) else 0.0
    inner, spreads = [float(value) for value in model.laneLineProbs][1:3], [float(value) for value in model.roadEdgeStds]
    if finite(*inner, *spreads):
      self._road_sure = float(max(np.clip((max(inner, default=0.0) - NO_LINE) / (SURE_LINE - NO_LINE), 0, 1),
                                  np.clip((NO_EDGE - min(spreads, default=9.0)) / (NO_EDGE - SURE_EDGE), 0, 1)))
    self._planned = self.planned_stop(model)
    rates = model.orientationRate.z
    # The model's frame has z down, so its positive yaw is to the right.
    self.turn = -float(rates[0]) if len(rates) and math.isfinite(rates[0]) else 0.0

  def _renumber(self, lines) -> None:
    """After a lane change the model's line 2 is what was line 1 or 3: what is known of its paint moves with it."""
    held = self._lanes[:, 0]
    for shift, new, old in ((1, 2, 1), (-1, 1, 2)):
      if abs(lines[new][0] - held[old]) < 0.7 and abs(lines[1][0] - held[1]) > 1.6:
        self.markings.renumber(shift)
        self._renumbered = True
        return

  def read_sense(self, sense: dict, age: float) -> None:
    """A report of the camera reader about a picture taken ``age`` seconds ago."""
    # What stands is drawn where it will be when the picture has reached the screen; at 30 m/s it comes 4 m closer until then.
    age = min(max(age, 0.0), 1.0) + SCREEN_LATE
    if "things" in sense:
      self._streets = self.mapped.streets()
      self.seen.report(sense["things"], age, self.speed, self.turn, self._belongs)
      self.markings.report(sense["lines"], self.speed * age)
    if "walls" in sense:
      self.walls.report(sense["walls"], age, self.speed, self.turn)
    if "beside" in sense:
      self._read_beside(sense["beside"])
    if "map" in sense:
      self.mapped.report(sense["map"], age, self.speed, self.turn)
    if "route" in sense:
      self.route.report(sense["route"], age, self.speed, self.turn)

  def _read_beside(self, sides) -> None:
    """Vehicles the cabin camera sees through the side windows."""
    self._window_age = 0.0
    for side, seen in enumerate(sides):
      self._window_there[side] = seen is not None
      if seen is not None:
        x, truck = seen
        shown = self.beside[side] > 0.05
        self._window_x[side] = self._window_x[side] + (x - self._window_x[side]) * 0.35 if shown else x
        self._window_truck[side] = bool(truck) if not shown or truck else self._window_truck[side]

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
    values = float(lead.dRel) + CAMERA_TO_RADAR, float(lead.yRel), float(lead.vLead), float(lead.aLeadK)
    return values if finite(*values) and 1.0 < values[0] < 180 else None

  def believe(self, lead, parked: bool, dt: float):
    """The car ahead, unless it was first there while parked: the driving model calls a garage door or a wall a stopped car.

    It stays hidden after setting off, until it moves by itself or is out of sight. When the camera reader
    looks too, it says which of the two it is: a vehicle is drawn as one, anything else close ahead as a wall.
    """
    wall = False
    if lead is not None and self._doubt and self.seen.alive:
      vehicle = self.seen.near(lead[0] + VEHICLE_LENGTH / 2, lead[1], 5.0, 1.8)
      wall = vehicle is None and lead[0] < WALL_RANGE and lead[2] < MOVING
      if wall:
        self._wall_at = lead[:2] if self._wall < 0.05 else (ease(self._wall_at[0], lead[0], dt, 0.4), ease(self._wall_at[1], lead[1], dt, 0.6))
    self._wall = ease(self._wall, float(wall), dt, 0.4)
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

  def _widen(self, index: int, side: np.ndarray, further: np.ndarray, rows: tuple[int, int], sign: float, dt: float) -> np.ndarray:
    """The road's left or right side, moved out past further lane lines and moving traffic, and gliding.

    A side that is out of sight behind traffic stays about where it was: the road rarely ends there."""
    for row in rows:
      if self.markings.fade[row] > 0.02:
        side = side + sign * self.markings.fade[row] * np.maximum((further[row - 4] + sign * 0.8 - side) * sign, 0.0)
    # Measured from the middle of the lane: the planned path may leave the road at a crossing.
    middle = (self._lanes[1] + self._lanes[2]) / 2
    away = (side - middle) * sign
    edge_seen = self._edge_seen[index] > 0.2
    if not edge_seen:
      for seen in self.seen.known.values():
        if seen.moving and seen.fade > 0.5 and 2 < seen.x < 50 and abs(seen.yaw - self._heading(seen.x)) % math.pi < 0.3:
          beside = (seen.y - float(np.interp(seen.x, DISTANCE, middle))) * sign
          if 0 < beside < 12:
            away = np.maximum(away, beside + 1.6)
    held = self._sides_away[index]
    if self.road_fade < 0.1:
      held[:] = away
    else:
      inward = 0.7 if edge_seen else 5.0
      held += (away - held) * np.where(away > held, 1 - math.exp(-dt / 0.7), 1 - math.exp(-dt / inward))
    self._sides[index] = middle + sign * held
    return self._sides[index]

  def _match(self, dt: float) -> None:
    """One vehicle, one drawing: the followed car comes from openpilot, which places it best, in the shape the camera reader saw."""
    for seen in self.seen.known.values():
      seen.hidden, seen.instead = False, 0.0
    taken = [(OWN_X, 0.0, 0.0, OWN_LENGTH, 1.83)]
    if self.lead.fade > 0.02:
      self._match_lead(dt)
      self._nothing_before_lead()
    if self.lead.fade > 0.3:
      x = self.lead.x + LENGTHS[self.lead_kind] / 2
      taken.append((x, self.lead.y, self._heading(x), LENGTHS[self.lead_kind], WIDTHS[self.lead_kind]))
    else:
      self._lead_votes = 0.0
    self.seen.make_room(taken)
    self.walls.without(taken[1:] + [seen.box for seen in self.seen.known.values() if seen.kind in LENGTHS and seen.fade > 0.3])

  def _nothing_before_lead(self) -> None:
    """The driving model watches our own lane far better than the camera reader does. When it follows a car well ahead,
    a vehicle the reader puts in our lane before that one is something else, at a wrong distance."""
    if self.lead.fade < 0.9 or self.speed < NEVER_BLIND:
      return
    for seen in self.seen.known.values():
      if 0 < seen.x < 0.7 * self.lead.x and seen.kind in LENGTHS and not seen.instead and \
         abs(seen.y - float(np.interp(seen.x, DISTANCE, self._path))) < IN_OUR_LANE:
        seen.hidden = True

  def _belongs(self, x: float, y: float, yaw: float, moving: bool, half: float, lane: float | None):
    """Where on the road something is that was seen there; None when no road is known there."""
    return (self._own_road and on_road(self._own_road, x, y, yaw, moving, half, lane)) or (self._streets and self._streets.fit(x, y, yaw, moving, half))

  def _own_road_now(self, lines: np.ndarray, shown: np.ndarray) -> Road | None:
    """What is seen of our road, for ``_belongs``. ``lines`` and ``shown`` are those of the picture."""
    if self.road_there * self.road_fade < 0.4:
      return None
    marks, seen = self.markings, [row for row in range(4, 12) if shown[row] > 0.35]
    yellow = [row for row in seen if (marks.style[row - 4] or 0) & YELLOW and lines[row, NEAR_BY] > 0.5]
    self._yellow_row = min(yellow, key=lambda row: lines[row, NEAR_BY]) if yellow else None
    line, shared = lines[self._yellow_row] if yellow else None, None
    if marks.between is not None and marks.between_fade > 0.5 and marks.between[2] == TURN:
      shared = lines[4 + marks.between[0]], lines[4 + marks.between[1]]
      line = (shared[0] + shared[1]) / 2 if line is not None else None
    return Road([lines[row] for row in seen], line, lines[0], lines[1], (self._edge_seen[0] > 0.4, self._edge_seen[1] > 0.4), self._heading, DISTANCE,
                self._reach + 15.0 if self._cut < 0.5 else min(self._reach, self._end + 5.0), shared)

  def _match_lead(self, dt: float) -> None:
    match = self.seen.near(self.lead.x + LENGTHS[self.lead_kind] / 2, self.lead.y, 5.0 + 0.12 * self.lead.x, 1.9)
    if match is None:
      return
    match.instead = self.lead.fade  # shown again as the followed car fades, not after it
    same = match.kind == self.lead_kind
    self._lead_votes = 0.0 if same else self._lead_votes + dt
    if self._lead_votes > 0.8 or self.lead.fade < 0.5 and not same:
      self.lead_kind, self._lead_votes = match.kind, 0.0

  def track_others(self, vehicles, speed: float, dt: float) -> None:
    """Follow each listed vehicle by its number; the followed car already comes from openpilot."""
    for other in self.others.values():
      other.present = False
    for vehicle in vehicles:
      x = vehicle.distance + CAMERA_TO_RADAR
      y = real_side(vehicle.side, float(np.interp(x, DISTANCE, self._path)))
      if not finite(x, y) or not -12 < x < 120 or abs(y) > 20:
        continue
      if self.seen.near(x + VEHICLE_LENGTH / 2, y, 6.0 + 0.1 * abs(x), 2.0) is not None:
        continue
      if self.lead.fade > 0.3 and (vehicle.lead or abs(x - self.lead.x) < 7 and abs(y - self.lead.y) < 1.8):
        continue
      place = self._own_road and on_road(self._own_road, x + VEHICLE_LENGTH / 2, y, self._heading(x) if vehicle.heading is None else vehicle.heading, True,
                                         0.95, None)
      y = place.y if place else y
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
             active: bool = False, parked: bool = False, sense: dict | None = None, sense_age: float = 0.0) -> Scene:
    """Advance by ``dt`` seconds. ``model`` and ``sense`` are only passed when they are new; the rest is the current state."""
    dt = min(max(dt, 0.0), 1.0)  # as long as it was: a slow frame must not leave the picture behind the car
    self.clock += dt
    self.speed = speed = max(0.0, speed) if math.isfinite(speed) else 0.0
    self.trail.move(speed, self.turn, dt)
    self._glide(speed, dt)
    self._model_age = 0.0 if model is not None else self._model_age + dt
    self._model = self._model if model is None else model
    build = self._waited >= self.every
    if build and self._model is not None:
      self.read_model(self._model, self._since)
      self._model = None
    live = self._model_age < MODEL_STALE
    self.markings.move(speed * dt, dt)
    self.walls.move(speed, self.turn, dt)
    self.seen.advance(speed, self.turn, dt)
    self.mapped.advance(speed, self.turn, dt)
    self.route.advance(speed, self.turn, dt)
    if sense is not None:
      self.read_sense(sense, sense_age)
    self.road_fade = ease(self.road_fade, 1.0 if live else 0.0, dt, 0.35)
    self.road_there = ease(self.road_there, self._road_sure, dt, 0.5 if self._road_sure > self.road_there else 1.2)
    self._active = ease(self._active, 1.0 if active else 0.0, dt, 0.15)
    self.lead.update(self.believe(lead if live else None, parked, dt), speed, dt)
    self._match(dt)
    self.track_others(others if live else (), speed, dt)
    for item in self.fixed:
      item.move(speed, self.turn, dt)
    self.fixed = [item for item in self.fixed if math.hypot(item.x, item.y) < OUT_OF_SIGHT]
    sign_near = any(item.kind == "stop_sign" and -4 < item.x < 60 for item in self.fixed)
    if ended := self.stop.update(self._planned if live else None, self.lead.x if self.lead.fade > 0.3 else None, speed, sign_near, dt):
      self._leave_stop(ended)
    self._place_stop(speed, dt)
    self._window_age += dt
    if self._window_age > WINDOW_KEEPS:
      self._window_there = [False, False]
    for side, there in enumerate(beside):
      if there and not self._window_there[side] and self.beside[side] < 0.05:
        self._window_x[side], self._window_truck[side] = OWN_X - 2.4, False  # known only to be somewhere there
    self.beside = [ease(value, 1.0 if there or seen else 0.0, dt, 0.20)
                   for value, there, seen in zip(self.beside, beside, self._window_there, strict=True)]
    self._braking = ease(self._braking, 1.0 if braking else 0.0, dt, 0.08)

    scene = self.scene
    if build:
      self._road(scene, self._since)
      seen = min(self._reach, max(self._path_end, 25.0)) if self.road_there * self.road_fade > 0.4 else 0.0
      self.route.lay(DISTANCE, self._path, seen, self.mapped.fade > 0.5)
      scene.version, scene.place = fresh(), (1.0, 0.0, 0.0, 0.0)
      self._waited, self._since, self._moved = 0, 0.0, (0.0, 0.0, 0.0)
    else:
      self.memory.glide((float(self.trail.position[0]), float(self.trail.position[1]), self.trail.heading))
    self._coming = ease(self._coming, self._behind_us(blinkers), dt, 0.9)
    scene.eye, scene.look = self.orbit.update(dt, min(speed / HIGHWAY, 1.0), self._coming)
    scene.zoom = self.orbit.zoom
    scene.things = self._things(blinkers)
    self._clear_view(scene)
    return scene

  def _glide(self, speed: float, dt: float) -> None:
    """Working out the road takes longest and changes least: between two times it stays where it lies while the car moves on."""
    self._waited += 1
    self._since += dt
    x, y, way = self._moved
    middle = way + self.turn * dt / 2
    x, y, way = self._moved = x + math.cos(middle) * speed * dt, y + math.sin(middle) * speed * dt, way + self.turn * dt
    c, s = math.cos(way), math.sin(way)
    self.scene.place = c, -s, -(c * x + s * y), s * x - c * y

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
    for item in (self.stop_line, None if self.stop.for_sign or self.seen.lights() else self.signal):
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

  def _road(self, scene: Scene, dt: float) -> None:
    strips, seen = scene.strips, self._lane_seen
    # The model's lines are only good about as far as its plan, so like the camera view, do not draw them far beyond it.
    # Slowly driving where no lane is painted, such as in a parking garage, there may be nothing beyond the plan at all.
    vague = self.speed < SLOW_PLACE and self._lane_seen[1:3].max() < 0.5
    self._least = ease(self._least, SLOW_PLACE_SEEN if vague else 40.0, dt, 0.8)
    self._reach = ease(self._reach, float(np.clip(self._path_end, self._least, 110)), dt, 0.5)
    tail = 10.0 + 20.0 * (self._least - SLOW_PLACE_SEEN) / (40.0 - SLOW_PLACE_SEEN)
    fade = self.road_fade * np.clip((self._reach + tail - DISTANCE) / tail, 0, 1)
    # Nothing is known about the road past a stop, which may be a crossing: let it end just beyond the line or the sign.
    ends = [item.x for item in self.fixed if item.kind == "stop_sign" and item.fade > 0.3 and item.x > -4]
    if self.stop.x is not None and self.stop.fade > 0.2:
      ends.append(self.stop.x)
    self._cut = ease(self._cut, 1.0 if ends else 0.0, dt, 0.3)
    if ends:
      self._end = max(min(ends), 2.0)
    if self._cut > 0.01:
      fade = fade * (1 - self._cut * (1 - np.clip((self._end + 7.0 - DISTANCE) / 6.0, 0, 1)))
    wall, closed = self.walls.close(DISTANCE, (self._lanes[1] + self._lanes[2]) / 2, dt)
    if closed > 0.01:
      fade = fade * (1 - closed * (1 - np.clip((wall + 0.8 - DISTANCE) / 1.6, 0, 1)))
    # Where that ends the mapped road goes on; with no road to be seen at all, all of it is the map's.
    first = self._reach + (self._end - self._reach) * self._cut if self._cut > 0.01 else self._reach
    seen_road = self.road_fade * self.road_there
    self.mapped.begin(*((1e3, 1.1e3) if closed > 0.5 else (first - 2.0, first + 14.0) if seen_road > 0.5 else (-140.0, -120.0)))

    # How sure the model is of a line or an edge decides how clearly it is drawn.
    marks, there = self.markings, self.road_there
    further = marks.places(self._lanes)
    lines = np.empty((Trail.LINES, COLUMNS))
    lines[0], lines[1] = self._widen(0, self._left_side(), further, (4, 5), 1.0, dt), self._widen(1, self._right_side(), further, (6, 7), -1.0, dt)
    lines[2:4], lines[4:8], lines[8:12] = self._edges, self._lanes, further
    shown = np.empty(Trail.LINES)
    shown[:2], shown[2:4], shown[4:8], shown[8:12] = 1.0, self._edge_seen, np.clip((seen - 0.10) / 0.35, 0, 1), marks.fade[4:]
    # Where the model only suspects a line and the reader has seen its paint, there is one.
    shown[4:8] = np.maximum(shown[4:8], [PAINT_SEEN * (style is not None and sure > 0.15) for style, sure in zip(marks.style[:4], seen, strict=True)])
    for outer, beyond in ((4, slice(8, 10)), (7, slice(10, 12))):
      # The driving model and the paint reader see the same line, a little apart: the one seen better is drawn.
      for row in range(beyond.start, beyond.stop):
        if abs(lines[row, NEAR_BY] - lines[outer, NEAR_BY]) < SAME_LINE:
          weak, strong = sorted((row, outer), key=lambda row: shown[row])
          shown[weak] *= max(1.0 - 2.0 * shown[strong], 0.0)
    marks.find_between(lines[4:12, 0], shown[4:12], dt, [seen.y for seen in self.seen.known.values() if seen.moving and -8 < seen.x < 30 and seen.fade > 0.5])
    kinds = np.empty(Trail.LINES)
    kinds[:2], kinds[2:4], kinds[4:12] = ROAD, EDGE, marks.kinds(seen)
    left, right, between = marks.between or (0, 0, TURN)
    lines[12], lines[13], shown[12:], kinds[12:] = lines[4 + left], lines[4 + right], marks.between_fade, between
    halves = np.where((kinds >= PAINT) & (kinds.astype(int) & DOUBLE > 0), DOUBLE_HALF, LINE_HALF)[4:12, None]
    # Dash positions; whole periods are left out so that they stay small numbers.
    clocks, scales = np.zeros(Trail.LINES), np.ones(Trail.LINES)
    clocks[4:12], scales[4:12] = marks.clock, marks.scale
    clocks[12:] = self.trail.travel
    whole = 12.0 * np.floor(clocks / 12.0)
    if between != TURN:
      whole[12:] = 3.6 * math.floor(self.trail.travel / 3.6)
    along = (clocks - whole)[:, None] + DISTANCE * scales[:, None]
    fade = fade * there
    clear = self._openings(lines, shown)
    x = np.broadcast_to(DISTANCE, (LANES, COLUMNS))
    band(strips, ROW_ROAD, (DISTANCE, lines[0]), (DISTANCE, lines[1]), ROAD, fade, 0.0)
    band(strips, ROW_MEDIAN, (DISTANCE, lines[12]), (DISTANCE, lines[13]), between, shown[12] * fade, along[12])
    ribbon(strips, ROW_EDGES, x[:2], lines[2:4], EDGE_HALF, EDGE, shown[2:4, None] * fade * clear[2:4], 0.0)
    ribbon(strips, ROW_LANES, x, lines[4:12], halves, kinds[4:12, None], shown[4:12, None] * fade * clear[4:12], along[4:12])

    self._own_road = self._own_road_now(lines, shown)
    now = shown * (self.road_fade * there) * clear[:, 0]
    slopes = (lines[:, 8] - lines[:, 0]) / DISTANCE[8]
    if self.road_fade > 0.05:
      self.trail.record(lines[:, 0], slopes, now, kinds, clocks)
    bend = float(np.clip(self.turn / max(self.speed, 2.0), -0.15, 0.15))
    past_x, past_y, alpha, kind, along = self.trail.behind(lines[:, 0], slopes, bend, now, kinds, clocks)
    along = along - whole[:, None]
    if self._own_road is not None:
      rows = [row for row in range(4, 12) if shown[row] > 0.35]
      yellow = self._yellow_row if self._own_road.yellow is not None else None
      self._own_road.behind = Behind(np.minimum(past_x, 0.0), past_y, alpha, rows, yellow)
    driven = past_x[0][alpha[0] > 0.3]
    self.mapped.end(float(-driven.min()) - 8.0 if len(driven) else 4.0)
    band(strips, ROW_ROAD_BEHIND, (past_x[0], past_y[0]), (past_x[1], past_y[1]), ROAD, np.minimum(alpha[0], alpha[1]), 0.0)
    band(strips, ROW_MEDIAN_BEHIND, (past_x[12], past_y[12]), (past_x[13], past_y[13]), kind[12], np.minimum(alpha[12], alpha[13]), along[12])
    ribbon(strips, ROW_EDGES_BEHIND, past_x[2:4], past_y[2:4], EDGE_HALF, EDGE, alpha[2:4], 0.0)
    double = (kind[4:12] >= PAINT) & (kind[4:12].astype(int) & DOUBLE > 0)
    ribbon(strips, ROW_LANES_BEHIND, past_x[4:12], past_y[4:12], np.where(double, DOUBLE_HALF, LINE_HALF), kind[4:12], alpha[4:12], along[4:12])

    self._remember(scene, shown, seen_road, dt)

    # The planned path, from the bumper to the car ahead, the stop line or its own end.
    end = 100.0
    if self.lead.fade > 0.2:
      end = min(end, self.lead.x - 1.0)
    if self.stop.x is not None:
      end = min(end, self.stop.x)
    track = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(self._track, axis=1))))) + np.arange(33) * 1e-6
    ahead = np.maximum.accumulate(self._track[0]) + np.arange(33) * 1e-6
    first, last = (float(np.interp(value, ahead, track)) for value in (NOSE + 0.4, end))
    length = min(last, 100.0) - first
    place = first + max(length, 0.01) * np.linspace(0, 1, COLUMNS) ** 1.4
    alpha = np.clip(1.15 - ((place - first) / max(length, 25.0)) ** 1.6, 0, 1) * np.clip((length - 1.5) / 4.0, 0, 1) * self.road_fade
    active = self._active > 0.5
    ribbon(strips, ROW_PATH, np.interp(place, track, self._track[0]), np.interp(place, track, self._track[1]), 0.76 if active else 0.60,
           ACTIVE if active else IDLE, alpha * abs(self._active - 0.5) * 2, 0.0)

    stops = strips[ROW_STOPS]
    stops[..., 6] = 0.0
    passed = sorted((item for item in self.fixed if item.kind == "stop_line"), key=lambda item: abs(item.x))[:len(stops) - 1]
    for row, item in enumerate(passed, 1):
      self._bar(stops, row, item.x, item.y, item.yaw, item.reach, item.fade)
    if (line := self.stop_line) is not None:
      self._bar(stops, 0, line.x, line.y, line.yaw, line.reach, line.fade * self.road_fade)

  def _remember(self, scene: Scene, shown: np.ndarray, seen_road: float, dt: float) -> None:
    """Keep the road where it was drawn while less of it is seen, such as in a turn or a lane change."""
    worth = seen_road * float(0.4 + shown[5] + shown[6] + 0.5 * (shown[4] + shown[7]) + 0.6 * (shown[2] + shown[3]))
    trail = self.trail
    self.memory.update(scene.strips, worth, (float(trail.position[0]), float(trail.position[1]), trail.heading), dt, self._renumbered, self.walls.across)
    self._renumbered = False
    scene.kept = [Remembered(item.scene, float(item.paint), item.shown) for item in self.memory.kept]

  def _openings(self, lines: np.ndarray, shown: np.ndarray) -> np.ndarray:
    """Where the map says that another road joins, our own has no edge there, and a crossing has no lane lines. (LINES, COLUMNS)"""
    clear = np.ones((Trail.LINES, COLUMNS))
    if (openings := self.mapped.openings(DISTANCE)) is None:
      return clear
    clear[2], clear[3] = openings[:2]
    clear[4:12] = openings[2]
    for side in (0, 1):
      # The outermost line is painted along the edge and ends with it.
      sign = 1 - 2 * side
      beside = [row for row in range(4, 12) if shown[row] > 0.3 and abs(lines[row, 0] - lines[side, 0]) < 1.5]
      if beside:
        clear[max(beside, key=lambda row: lines[row, 0] * sign)] = np.minimum(openings[side], openings[2])
    return clear

  def _over_road(self, x: float, y: float) -> bool:
    left, right = (float(np.interp(min(x, 60.0), DISTANCE, side)) for side in self._sides)
    return right - 0.3 < y < left + 0.3

  def _heading(self, x: float) -> float:
    ahead, here = np.interp((x + 3.0, x - 3.0), DISTANCE, self._path)
    return math.atan2(float(ahead - here), 6.0)

  def _behind_us(self, blinkers) -> float:
    """How much there is to see behind us: a vehicle that drives there, the nearer the more, and with the blinker on farther back on that side."""
    most = 0.0
    for seen in self.seen.known.values():
      if seen.present and seen.moving and seen.kind in LENGTHS and seen.x < BEHIND_FROM and abs(seen.y) < 7.0:
        signaled = blinkers[0] and seen.y > 1.5 or blinkers[1] and seen.y < -1.5
        nearest, farthest = BEHIND_RANGE[signaled]
        most = max(most, min((farthest + seen.x) / (farthest - nearest), 1.0))
    return most

  @staticmethod
  def _clear_view(scene: Scene) -> None:
    """What is right before the eye hides everything else: it is only hinted at."""
    x, y, z = scene.eye
    for thing in scene.things:
      if thing.model != "own" and thing.x < 0:
        reach = math.sqrt((thing.x - x) ** 2 + (thing.y - y) ** 2 + (z - 0.8) ** 2)
        if reach < BEFORE_EYE[1]:
          thing.fade *= max((reach - BEFORE_EYE[0]) / (BEFORE_EYE[1] - BEFORE_EYE[0]), 0.0)

  def _things(self, blinkers) -> list[Thing]:
    lit = self.clock % BLINK_SECONDS < BLINK_SECONDS * 0.55
    things = [Thing("own", OWN_X, 0.0, shadow=OWN_SHADOW,
                    glow=(0.16 + 0.84 * self._braking, float(blinkers[0] and lit), float(blinkers[1] and lit), 0.7))]
    if self.lead.fade > 0.02:
      kind = self.lead_kind
      x = self.lead.x + LENGTHS[kind] / 2
      things.append(Thing(MODELS.get(kind, kind), x, self.lead.y, yaw=self._heading(x), fade=self.lead.fade, shadow=SHADOWS[kind],
                          glow=(0.12 + 0.88 * self.lead.brake, 0.0, 0.0, 0.4)))
    if self._wall > 0.02:
      things.append(Thing("wall", *self._wall_at, fade=self._wall))
    things += self.walls.things()
    things += self.seen.things(self._over_road)
    for side, (shown, sign) in enumerate(zip(self.beside, (1.0, -1.0), strict=True)):
      if shown > 0.02 and not any(other.fade > 0.3 and -9 < other.x < 4 and 1.5 < other.y * sign < 6 for other in self.others.values()) and \
         self.seen.near(OWN_X - 1.5, sign * LANE_WIDTH, 7.0, 2.2) is None:
        outer, inner = (0, 1) if side == 0 else (3, 2)
        width = abs(float(self._lanes[outer][4] - self._lanes[inner][4])) if self._lane_seen[outer] > LINE_SEEN else LANE_WIDTH
        edge = float(self._lanes[inner][4]) if self._lane_seen[inner] > LINE_SEEN else sign * LANE_WIDTH / 2
        y = edge + sign * min(max(width, 3.0), 4.2) / 2
        kind = "truck" if self._window_truck[side] else "car"
        things.append(Thing(MODELS.get(kind, kind), self._window_x[side], y, fade=shown, shadow=SHADOWS[kind], glow=(0.12, 0.0, 0.0, 0.4)))
    for other in self.others.values():
      scale = TRUCK_SCALE if other.truck else 1.0
      x = other.x + VEHICLE_LENGTH * scale / 2
      things.append(Thing("vehicle", x, other.y, yaw=self._heading(x) if other.yaw is None else other.yaw, fade=other.fade, scale=scale,
                          shadow=(VEHICLE_SHADOW[0] * scale, VEHICLE_SHADOW[1] * scale), glow=(0.12, 0.0, 0.0, 0.4)))
    for item in self.fixed:
      if item.kind == "stop_line" or item.kind == "traffic_light" and self.seen.lights():
        continue
      light = item.kind == "traffic_light"
      green = float(item.lamp == "green") * min(max(GREEN_SECONDS - item.age, 0.0), 1.0)
      things.append(Thing(item.kind, item.x, item.y, z=LIGHT_HEIGHT if light else 0.0, yaw=item.yaw, fade=item.fade,
                          scale=LIGHT_SCALE if light else SIGN_SCALE, number=item.number, glow=(0.0, 0.0, 0.0, green)))
    if (signal := self.signal) is not None and not self.stop.for_sign and not self.seen.lights():
      things.append(Thing("traffic_light", signal.x, signal.y, z=LIGHT_HEIGHT, yaw=signal.yaw, fade=signal.fade * self.road_fade, scale=LIGHT_SCALE,
                          glow=(1.0, 0.0, 0.0, 0.0)))
    # Of a mapped light only the place is known: one that is seen, or that we stop for, is drawn instead.
    near = [thing.x for thing in things if thing.model in ("traffic_light", "hanging_light")]
    things += [light for light in self.mapped.lights() if not any(abs(light.x - x) < 45 for x in near)]
    return things
