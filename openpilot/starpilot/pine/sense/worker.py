"""The 3D view's eyes: reads the road cameras in a process of its own and reports lines and things on the road,
and which of the mapped roads around the car agree with them.

It starts and stops with the 3D view and only ever reads. All its work runs with the idle policy, which
any other program interrupts at once, on the processor core that is otherwise kept for the two driving
models and is mostly unused. It also watches those models and the temperature, and rests when either
suffers. Of what it sees only that a vehicle is beside us reaches the lane changes, which then do not begin by themselves (``beside.py``).

Struct on the wire: one JSON document per message (see ``client``).
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
import socket
import sys
import threading
import time

import numpy as np

from openpilot.starpilot.system import first_to_go

CORE = 7
MODEL_X = 192.0 * (np.arange(33) / 32.0) ** 2
PAINT_EVERY = 0.2  # s
SHARE = 0.7  # of the core's time the detector may use, all of it time that nothing else wants
WARM, HOT = 84.0, 90.0  # degrees C at which the detector slows down, and stops; the comma itself warns at 96
SLOWER = 1.12  # the driving model taking this much longer than usual means it is being disturbed
REST = 20.0  # s
SLOWER_REMOTE = 1.25  # the same with a Chestnut or Jetlink, whose cable and own load add some variation
RESTS = 3  # after this many that helped the detector stays off until the view is opened again
BIG_SETTLED = 10.0  # s a chestnut or Jetlink must have been driving before the graphics chip is used
OPEN_ROAD = 8.0  # m/s from which what is far away matters more than what hangs high above a junction
WIDE_SLOW, WIDE_FAST = 2, 3  # every how manieth look is through the wide camera: cars beside us, and what is close at a junction
STEEP = 2.5  # m above or below us, the most the road is taken to rise or fall within what is read
NARROW = 0.6  # focal length in picture widths from which a camera sees far
LONGEST = 5.0  # s between two pictures, after which the camera was off rather than this process slow
CABIN_EVERY, CABIN_RESTING = 0.2, 0.5  # s between looks through the side windows
GPS_LATE = 0.12  # s after which a fix of the comma's own GPS arrives, measured against the wheel speeds
FOLLOW_EVERY = 0.1  # s, one camera after the other
FOLLOW_REST = 5.0  # times as long as it took, the least until the next
CLOSELY = 14.0  # m, nearer than this its outline is compared again whenever it is followed
SOLID_EVERY, SOLID_REST = 0.12, 2.0  # s between looks for walls while driving slowly, and times as long as the last one took
INNER = 6.0  # points from the edge of a picture that something in it still ends before
MAX_AGE = 0.35  # s, the oldest picture worth reading


class Throttle:
  """Decides whether the detector may run now."""

  def __init__(self):
    self.usual = self.recent = 0.0
    self._samples = 0
    self._remote = False
    self._slow = 0.0  # how slow the driving model was when the current rest began
    self._until = 0.0
    self.rests = 0
    self.reason = ""

  def model(self, milliseconds: float, dropped: float, now: float, disturbing: bool, remote: bool = False) -> None:
    if not math.isfinite(milliseconds) or milliseconds <= 0:
      return
    if remote != self._remote:  # another processor drives now: learn its usual time first
      self._remote, self._samples, self.usual, self.recent, self._slow = remote, 0, 0.0, 0.0, 0.0
    self._samples += 1
    self.recent = milliseconds if self.recent == 0 else self.recent + (milliseconds - self.recent) * 0.05
    if self._slow and now >= self._until:
      if self.recent > self._slow * 0.95:  # no faster without us: it was not our doing
        self.rests -= 1
      self._slow = 0.0
    slower = self.usual * (SLOWER_REMOTE if remote else SLOWER) + 0.5
    if self._samples < 60 or not disturbing:
      self.usual = self.recent if self.usual == 0 else self.usual + (self.recent - self.usual) * 0.02
    elif now >= self._until and (self.recent > slower or dropped > 2.0):
      self._until, self.rests, self._slow = now + REST, self.rests + 1, self.recent if self.recent > slower else math.inf
      self.reason = f"driving model at {self.recent:.0f} ms instead of {self.usual:.0f}"
      self.recent = self.usual

  def pause(self, now: float, temperature: float) -> float | None:
    """How many times its own run time the detector must wait, or None when it may not run at all."""
    if now < self._until or self.rests >= RESTS or temperature > HOT:
      return None
    return (1 / SHARE - 1) * (2.5 if temperature > WARM else 1.0)


class Looking:
  """One look of the detector, in a thread of its own: meanwhile what is known is followed in the newer pictures."""

  def __init__(self, detector, job, which: str):
    self.detector, self.which = detector, which
    self.done, self.took = False, 0.0
    self.answer: tuple = ([], None)
    self.error: Exception | None = None
    threading.Thread(target=self._run, args=(job,), daemon=True).start()

  def _run(self, job) -> None:
    began = time.monotonic()
    try:
      self.answer = self.detector.answer(job)
    except Exception as error:
      self.error = error
    self.took = time.monotonic() - began
    self.done = True


class Eyes:
  """Everything but the messages and cameras, so that recorded drives can be replayed through it."""

  def __init__(self, detector, faces=None, roads=None, windows=None):
    from openpilot.starpilot.pine.sense.flow import Flow
    from openpilot.starpilot.pine.sense.paint import PaintReader
    from openpilot.starpilot.pine.sense.place import Level
    from openpilot.starpilot.pine.sense.solid import Solid
    from openpilot.starpilot.pine.sense.tracks import Tracker
    self.detector, self.faces, self.roads, self.windows = detector, faces, roads, windows
    self.route = None
    if roads is not None:
      from openpilot.starpilot.pine.sense.route import RouteAhead
      self.route = RouteAhead()
    self.map_on = True  # the driver's choice; where the car is on the map is followed anyway
    self.paint, self.tracker, self.solid = PaintReader(), Tracker(), Solid()
    self.boxes: list[tuple[float, float, float, float]] = []
    self._boxes_at = -1e9
    self.clock = 0.0
    self.flows = {"narrow": Flow(), "wide": Flow()}
    self._cameras: dict = {"narrow": None, "wide": None}
    self._began: tuple | None = None  # which camera the detector is looking through, and since when
    self._found_at = 0.0
    self._level = Level()
    self._model = None
    self._depth = None  # how far below the camera the road is at MODEL_X
    self._speed = self._turn = 0.0

  def move(self, speed: float, turn: float, dt: float, beside: tuple[bool, bool] = (False, False)) -> None:
    self.clock += dt
    self.paint.move(speed * dt)
    self.tracker.move(speed, turn, dt, beside)
    self.solid.move(speed, turn, dt)
    self._speed, self._turn = speed, turn
    if self.roads is not None:
      self.roads.move(speed, turn, dt)

  def model(self, lines, sure, edges, spread, path_x, path_y, heights=None) -> None:
    """The driving model's newest view: ``lines`` (4, 33) and ``edges`` (2, 33) to the left at MODEL_X, its planned path, and
    ``heights`` (4, 33), how far below the camera those lines are."""
    from openpilot.starpilot.pine.sense.paint import AHEAD
    values = [np.asarray(value, np.float64) for value in (lines, sure, edges, spread, path_x, path_y)]
    if not all(np.isfinite(value).all() for value in values):
      return
    lines, sure, edges, spread, path_x, path_y = values
    path_x = np.maximum.accumulate(path_x) + np.arange(len(path_x)) * 1e-5
    self._model = (lines, sure, edges, spread, path_x, path_y)
    if heights is not None and np.isfinite(heights := np.asarray(heights, np.float64)).all() and max(sure[1:3]) > 0.3:
      depth = (heights[1:3] * (sure[1:3, None] + 1e-3)).sum(axis=0) / (sure[1:3].sum() + 2e-3)
      self._depth = depth if self._depth is None else self._depth + (depth - self._depth) * 0.5
    elif self._depth is not None:
      self._depth = None if abs(self._depth - self._depth[0]).max() < 0.02 else self._depth + (self._depth[0] - self._depth) * 0.1
    self._near = (np.stack([np.interp(AHEAD, MODEL_X, line) for line in lines]), np.stack([np.interp(AHEAD, MODEL_X, edge) for edge in edges]))

  def read_paint(self, picture, dt: float) -> None:
    if self._model is not None:
      hidden = self.boxes if self.clock - self._boxes_at < 0.5 else ()
      from openpilot.starpilot.pine.sense.paint import AHEAD
      rise = None if self._depth is None else np.clip(picture.camera.up - np.interp(AHEAD, MODEL_X, self._depth), -STEEP, STEEP)
      self.paint.update(picture, self._near[0], self._model[1], self._near[1], self._model[3], hidden, dt, rise)

  def compare(self, dt: float) -> None:
    """Hold the map against what the cameras see now."""
    if self.roads is not None and self.map_on and (view := self._our_road()) is not None:
      self.roads.update(view, dt)

  def _our_road(self):
    from openpilot.starpilot.pine.sense.roadmap import View
    if self._model is None:
      return None
    lines, sure, edges, spread, path_x, path_y = self._model
    there = MODEL_X <= max(min(float(path_x[-1]), 95.0), 12.0)
    trust = np.clip(sure[1:3] - 0.15, 0.0, 1.0)
    if trust.max() > 0.3:
      # Our lane's lines run as the road does, also while the car changes lanes.
      ahead_x, ahead_y = MODEL_X[there], (lines[1:3, there] * trust[:, None]).sum(axis=0) / trust.sum()
    else:
      ahead_x, ahead_y = path_x, path_y
    near = min(15.0, float(ahead_x[-1]))
    heading = math.atan2(float(np.interp(near, ahead_x, ahead_y) - np.interp(1.0, ahead_x, ahead_y)), max(near - 1.0, 1.0))
    # A planned path that swings away is a turn onto another road.
    leaves = path_x[-1] < 6 and self._speed > 3 or abs(float(path_y[-1]) - float(np.interp(path_x[-1], ahead_x, ahead_y))) > 6 + 0.1 * path_x[-1]
    seen = [float(edges[side, 0]) if spread[side] < 1.4 else None for side in (0, 1)]
    further = sum(number >= 4 for number, *_ in self.paint.result())
    count = int((sure > 0.4).sum()) + further
    return View(self._yellow(0.0), (seen[0], seen[1]), heading, ahead_x, ahead_y, bool(trust.max() > 0.3 or min(spread) < 1.0),
                min(count - 1, 6) if count > 1 else 0, bool(leaves or abs(self._turn) > 0.12 and self._speed < 10))

  def _road_heading(self, x: float) -> float:
    if self._model is None:
      return 0.0
    _, sure, edges, spread, path_x, path_y = self._model
    # The planned path is the best guess of the road, unless we are about to stop or turn off it.
    a, b = max(x - 4.0, 0.0), max(x + 4.0, 8.0)
    if path_x[-1] < 15:
      return 0.0
    b = min(b, path_x[-1])
    a = min(a, b - 6.0)
    from_y, to_y = np.interp((a, b), path_x, path_y).tolist()
    return math.atan2(to_y - from_y, b - a)

  def _yellow(self, x: float) -> float | None:
    """How far left the yellow line is that divides us from oncoming traffic, or None when there is none."""
    from openpilot.starpilot.pine.sense.paint import YELLOW
    if self._model is None:
      return None
    lines = self._model[0]
    found = [float(np.interp(max(x, 0.0), MODEL_X, lines[number])) + offset for number, offset, style, _, _ in self.paint.result()
             if style is not None and style & YELLOW and number <= 1]
    return min((value for value in found), default=None)

  def _way(self, x: float, y: float) -> tuple[float, int]:
    """The road's direction at a place, and which way traffic goes there: ours 1, toward us -1, unknown 0."""
    heading = self._road_heading(x)
    if self._model is None:
      return heading, 0
    lines, sure = self._model[0], self._model[1]
    if x < 60 and max(sure[1], sure[2]) > 0.4:
      left, right = (float(np.interp(max(x, 0.0), MODEL_X, lines[number])) for number in (1, 2))
      if right - 0.3 < y < left + 0.3:
        return heading, 1
    if self.roads is not None and self.map_on and (mapped := self.roads.way(x, y)) is not None:
      return mapped
    line = self._yellow(x)
    if line is not None and y > line + 0.6:
      return heading, -1
    return heading, int(line is not None and float(np.interp(max(x, 0.0), MODEL_X, lines[2])) - 6.0 < y < line)

  def _lane(self, x: float, y: float) -> float | None:
    """The middle of the lane something is in: ours, or the one next to it if there is one. Beyond those one look does not tell."""
    if self._model is None or x > 60:
      return None
    lines, sure, edges, spread = self._model[:4]
    left, right = (float(np.interp(max(x, 0.0), MODEL_X, lines[number])) for number in (1, 2))
    if max(sure[1], sure[2]) < 0.4 or not 2.4 < left - right < 5.0:
      return None
    if right < y < left:
      return (left + right) / 2
    side, line, sign, outer = (0, left, 1.0, 0) if y > left else (1, right, -1.0, 3)
    wide = min(max(left - right, 3.0), 3.9)
    if sure[outer] > 0.4:
      wide = min(max((float(np.interp(max(x, 0.0), MODEL_X, lines[outer])) - line) * sign, 2.6), 4.4)
    elif spread[side] < 1.2 and (float(np.interp(max(x, 0.0), MODEL_X, edges[side])) - line) * sign < 2.6:
      return None  # the road ends there
    beyond = (y - line) * sign
    return line + sign * wide / 2 if beyond < wide + 0.6 else None

  def beside(self) -> list | None:
    """What the cabin camera sees next to us, where there is a lane for it: beyond the road's edge it is parked, and beyond a yellow
    line it is oncoming traffic."""
    if self.windows is None:
      return None
    found = self.windows.report()
    if self._model is None:
      return found
    lines = self._model[0]
    yellow = self._yellow(0.0)
    if self._lane(0.0, float(lines[1][0]) + 1.5) is None or yellow is not None and abs(yellow - float(lines[1][0])) < 1.0:
      found[0] = None
    if self._lane(0.0, float(lines[2][0]) - 1.5) is None:
      found[1] = None
    return found

  def near_us(self) -> bool:
    """Whether a vehicle is where only the wide camera sees it."""
    return any(-4.0 < x < 16.0 and abs(y) < 7.0 for x, y in self.tracker.places())

  def _path(self, x: float) -> float | None:
    if self._model is None or x > self._model[4][-1]:
      return None
    return float(np.interp(x, self._model[4], self._model[5]))

  def _road_below(self, x: float) -> float:
    return float(np.interp(x, MODEL_X, self._depth))

  def begin(self, picture, which: str = "narrow"):
    """The detector's work with a picture, for ``answer`` of its own."""
    camera = picture.camera
    down = camera.focal * camera.up * self._level.off
    far, horizon, _ = camera.project(1e5, 0.0)
    self.flows[which].begin(picture.y, self.clock)
    self.tracker.remember()
    self._began = which, down, picture.uv.copy(), self.clock
    twice = camera.focal > NARROW * camera.width and self._speed > OPEN_ROAD
    return self.detector.prepare(picture.y, picture.uv, (float(far), float(horizon) + down), twice=twice)

  def give_up(self) -> None:
    self._began = None

  def finish(self, found, looked, picture, lead) -> None:
    """What the detector found in the picture of ``begin``, once the same camera's newest one is there."""
    from openpilot.starpilot.pine.sense.flow import Carried
    from openpilot.starpilot.pine.sense.place import place
    from openpilot.starpilot.pine.sense.tracks import READABLE, Window
    if self._began is None:
      return
    (which, down, colors, since), self._began = self._began, None
    flow, camera, rows, late = self.flows[which], picture.camera, looked.rows, self.clock - since
    seen_then = flow.held()
    flow.see(picture.y, self.clock)
    found, lost = flow.bring(found)
    self._boxes_seen(which, [(box.left, box.top, box.right, box.bottom) for box in found if box.kind != "light"])
    depth = None if self._depth is None else self._road_below
    seen = place(found, camera, picture.y, picture.uv, rows, self._way, lead, self._level, self.faces, self._lane, depth)
    if lost:
      # Too small, too dark or gone too fast to be followed: told as it was, seen from where we were.
      seen += [replace(one, late=max(late, 1e-3), box=None) for one in
               place(lost, camera, seen_then, colors, rows, self._way, lead, self._level, self.faces, self._lane, depth)]

    def in_view(x: float, y: float) -> bool:
      if x < 4 or 1.05 * camera.focal / math.hypot(x, y) < READABLE * looked.grain:
        return False
      u, v, _ = camera.project(x, y)
      return bool(0.03 * camera.width < u < 0.97 * camera.width and v < rows[1] - 0.03 * camera.height)

    def dip(x: np.ndarray) -> np.ndarray:
      return camera.focal * (np.clip(np.interp(x, MODEL_X, self._depth), 0.3 * camera.up, 2.5 * camera.up) - camera.up) / np.maximum(x, 4.0)
    window = Window(camera, rows[0], rows[1], down, looked.grain, dip if depth is not None else None, looked.strip)
    followed = {number: one.box for number, one in flow.boxes.items()}
    boxes = self.tracker.update(seen, in_view, min(max(self.clock - self._found_at, 0.05), 1.0), window, followed)
    self._found_at = self.clock
    known = {track.id: track for track in self.tracker.tracks if "light" not in track.kinds}
    for number, box in boxes.items():
      if (track := known.get(number)) is None:
        continue
      x, y = self.tracker.where(track)
      tall, middle = box[3] - box[1], camera.direction((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
      pace = flow.boxes[number].pace if number in flow.boxes else (0.0, 0.0)
      flow.boxes[number] = Carried(box, track.kind, self.clock, pace, (math.hypot(x, y), math.atan2(y, x) - math.atan2(middle[1], middle[0]), tall))
    self._cameras[which] = camera
    self._sort_out(set(known))

  def _sort_out(self, known: set[int]) -> None:
    """Each thing is followed in one camera: the far one while that shows all of it, and then the wide one."""
    narrow, wide = self.flows["narrow"], self.flows["wide"]
    for flow in (narrow, wide):
      flow.boxes = {number: one for number, one in flow.boxes.items() if number in known}
    camera, other = self._cameras["narrow"], self._cameras["wide"]
    if camera is None or other is None or not wide.seeing:
      return
    for number, one in list(narrow.boxes.items()):
      left, top, right, bottom = one.box
      if left > INNER and top > INNER and right < camera.width - INNER and bottom < camera.height - INNER:
        wide.boxes.pop(number, None)
      elif number in wide.boxes:
        del narrow.boxes[number]
      else:
        late = max(wide.at - narrow.at, -0.3)
        moved = tuple(value + one.pace[side % 2] * late for side, value in enumerate(one.box))
        box, share = other.shown(camera, moved), other.focal / camera.focal
        reach, beside, _ = one.known or (0.0, 0.0, 0.0)
        # From here on its size counts from what it is now.
        now = replace(one, box=box, pace=(one.pace[0] * share, one.pace[1] * share),
                      known=(reach * one.known[2] / max(bottom - top, 1.0), beside, box[3] - box[1]) if one.known else None)
        wide.boxes[number] = now
        del narrow.boxes[number]

  def follow(self, picture, which: str, lead) -> None:
    """Between the detector's looks: what it found before, in this picture."""
    from openpilot.starpilot.pine.sense.detector import Found
    from openpilot.starpilot.pine.sense.place import place
    from openpilot.starpilot.pine.sense.tracks import Sighting
    flow, camera = self.flows[which], picture.camera
    self._cameras[which] = camera
    flow.see(picture.y, self.clock)
    self._sort_out({track.id for track in self.tracker.tracks})
    near, seen = [], []
    for number, one in flow.boxes.items():
      left, top, right, bottom = one.box
      cut = left < INNER or right > camera.width - INNER or bottom > camera.height - INNER
      reach = one.known[0] * one.known[2] / max(bottom - top, 1.0) if one.known is not None else 0.0
      if reach < CLOSELY or cut or one.known is None:
        near.append(Found("truck" if one.kind in ("van", "pickup") else one.kind, 0.3, *one.box, track=number))
        continue
      # Far enough away it is as much nearer as it has grown.
      ray = camera.direction((left + right) / 2, (top + bottom) / 2)
      bearing = math.atan2(ray[1], ray[0]) + one.known[1]
      x, y = reach * math.cos(bearing), reach * math.sin(bearing)
      seen.append(Sighting(one.kind, 0.3, x, y, 0.0, 0.3 + 0.03 * reach, 0.12 + 0.005 * reach, way=self._way(x, y), track=number))
    if near:
      depth = None if self._depth is None else self._road_below
      seen += place(near, camera, picture.y, picture.uv, (0, camera.height), self._way, lead, self._level, None, self._lane, depth)
    if seen:
      self.tracker.follow(seen)
    self._boxes_seen(which, [one.box for one in flow.boxes.values()])

  def slow(self) -> bool:
    """Whether the car drives as one does where a way may end at a wall. Standing still nothing moves in the pictures, but nothing changes either."""
    from openpilot.starpilot.pine.sense.solid import SLOW
    return abs(self._speed) < SLOW

  def look_for_walls(self, picture, which: str) -> None:
    """What stands around us, always in the pictures of the same camera; the vehicles that are known may drive and are left out."""
    camera = picture.camera
    boxes = [one.box for one in self.flows[which].boxes.values()]
    for name, flow in self.flows.items():
      if name != which and (other := self._cameras[name]) is not None:
        boxes += [camera.shown(other, one.box) for one in flow.boxes.values()]
    self.solid.look(picture.y, camera, [box for box in boxes if all(math.isfinite(value) for value in box)])

  def _boxes_seen(self, which: str, boxes: list) -> None:
    """Where the road's paint is hidden, in the pictures it is read from."""
    if which == "narrow":
      self.boxes, self._boxes_at = boxes, self.clock

  def look(self, picture, lead, dt: float, which: str = "narrow") -> None:
    """Both at once, for recorded drives and tests."""
    del dt
    found, looked = self.detector.answer(self.begin(picture, which))
    self.finish(found, looked, picture, lead)

  def report(self) -> dict:
    report = {"lines": [[number, round(offset, 2), style, round(period, 1), round(phase, 2)] for number, offset, style, period, phase in self.paint.result()],
              "things": self.tracker.result(self._path), "walls": self.solid.report()}
    if (beside := self.beside()) is not None:
      report["beside"] = beside
    if self.roads is not None:
      report["map"] = self.roads.report() if self.map_on else {"state": "gray", "why": ""}
      if (route := self.route.report(self.roads, time.monotonic_ns(), self.clock)) is not None:
        report["route"] = route
    return report


def _settle_in() -> None:
  """The idle policy: everything else on the comma goes first."""
  try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
  except (AttributeError, OSError):
    os.nice(19)
  try:
    os.sched_setaffinity(0, {CORE})
  except (AttributeError, OSError):
    pass


def _picture(client, camera):
  from openpilot.starpilot.pine.sense.paint import Picture
  buffer = client.recv(100)
  if buffer is None or camera is None:
    return None
  height, width, stride = client.height, client.width, client.stride
  data = np.asarray(buffer.data, np.uint8)
  y = data[:stride * height].reshape(height, stride)[:, :width]
  offset = client.uv_offset
  uv = data[offset:offset + stride * (height // 2)].reshape(height // 2, stride // 2, 2)[:, :width // 2]
  return Picture(y, uv, camera)


def stored_roads():
  """The map matcher, reading the tiles that navtilesd keeps on the comma."""
  from openpilot.starpilot.navigation.offline_roads import OfflineState, TileStore
  from openpilot.starpilot.navigation.road_detail import decode
  from openpilot.starpilot.navigation.road_tiles import TileFormatError
  from openpilot.starpilot.pine.sense.roadmap import RoadMap
  from openpilot.starpilot.navigation.state_roads import StateRoads
  store = TileStore()
  states = StateRoads(store.root)

  def load(key):
    raw = store.read_detail(key)
    try:
      if raw is not None:
        return decode(raw)
    except TileFormatError:
      pass
    return states.tile(key)  # roads without driveways, crosswalks and lights are better than none

  def missing() -> str:
    status = OfflineState(store.root).status() or {}
    if not status.get("hasKey", True):
      return "no Mapbox key"
    return {"key": "Mapbox key refused", "budget": "free map data used up", "server": "Mapbox does not answer",
            "network": "no internet"}.get(
      status.get("failure"), "no map here and offline" if status.get("network") == "offline" else "no map downloaded here")
  return RoadMap(load, missing, states.counted)


def run(sock: socket.socket, *, cameras_on: bool = True, boost: bool = False, roads_on: bool = True) -> None:
  import openpilot.cereal.messaging as messaging
  from msgq.visionipc import VisionIpcClient
  from openpilot.cereal.visionipc import VisionStreamType
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  from openpilot.starpilot.pine.beside import tell
  from openpilot.starpilot.pine.sense.detector import YoloCpu
  from openpilot.starpilot.pine.sense.view_from import FISHEYE_FOCAL, Camera
  from openpilot.starpilot.system.memory import give_back, used_here

  sock.setblocking(False)
  parent = os.getppid()
  small, faces, windows, gps, trouble = None, None, None, (), ""
  if cameras_on:
    try:
      from openpilot.starpilot.pine.sense.faces import Faces
      small, faces = YoloCpu(), Faces()
    except Exception as error:  # the map does not need it
      if not roads_on:
        raise
      small, cameras_on, trouble = None, False, f"detector off, map only: {type(error).__name__}: {error}"
  if cameras_on:
    try:
      from openpilot.starpilot.pine.sense.cabin import Windows
      windows = Windows()
    except Exception as error:
      trouble = f"no look through the side windows: {type(error).__name__}: {error}"
  if roads_on:
    from openpilot.starpilot.gps.source import GPS_SERVICES, bearing, select_location
    gps = GPS_SERVICES
  eyes, throttle = Eyes(small, faces, stored_roads() if roads_on else None, windows), Throttle()
  large = None
  boost_failed = not (boost and cameras_on)
  sm = messaging.SubMaster(["modelV2", "carState", "extrinsicsCalibration", "deviceState", "narrowRoadCameraState", *gps])
  narrow = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
  cabin = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_CABIN, True)
  cameras: dict[str, Camera | None] = {"narrow": None, "wide": None}
  turn, big_since, seen_beside = 0.0, None, (False, False)
  last_eof, last_speed = 0, 0.0
  next_paint = next_look = last_look = last_paint = next_cabin = last_cabin = 0.0
  next_follow = next_solid = 0.0
  walls_in = ""  # the camera they are looked for in
  looks = follows = 0
  looking: Looking | None = None
  spent: dict[str, list[float]] = {"paint": [], "look": [], "place": [], "follow": [], "walls": [], "windows": []}
  told = time.monotonic()

  def say(**message) -> bool:
    try:
      sock.send(json.dumps(message, separators=(",", ":")).encode())
      return True
    except BlockingIOError:
      return False  # the view is busy; the next message says the same, but newer

  def listen() -> None:
    """What the view wants."""
    try:
      while True:
        wants = json.loads(sock.recv(1 << 12))
        eyes.map_on = bool(wants.get("map", eyes.map_on))
    except (BlockingIOError, ValueError):
      pass

  if trouble:
    say(note=trouble)
  while os.getppid() == parent:
    listen()
    if not narrow.is_connected() and not narrow.connect(False):
      time.sleep(0.2)
      continue
    if not wide.is_connected():
      wide.connect(False)
    picture = _picture(narrow, cameras["narrow"])
    sm.update(0)
    now = time.monotonic()
    if sm.updated["extrinsicsCalibration"] or cameras["narrow"] is None:
      cameras = _mount(sm, DEVICE_CAMERAS, Camera, narrow, wide)
      device = DEVICE_CAMERAS.get((str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor)))
      cabin_focal = device.cabin.focal_length * FISHEYE_FOCAL if device is not None else 0.0
    rests = throttle.rests
    if sm.updated["modelV2"]:
      model = sm["modelV2"]
      throttle.model(model.modelExecutionTime * 1000, model.frameDropPerc, now, disturbing=now - last_look < 1.0, remote=bool(model.big))
      rates = model.orientationRate.z
      turn = -float(rates[0]) if len(rates) and math.isfinite(rates[0]) else 0.0
      if len(model.laneLines) == 4 and len(model.roadEdges) == 2 and len(model.laneLineProbs) == 4 and len(model.position.x) == 33:
        eyes.model([-np.array(line.y) for line in model.laneLines], list(model.laneLineProbs), [-np.array(edge.y) for edge in model.roadEdges],
                   list(model.roadEdgeStds), np.array(model.position.x), -np.array(model.position.y), [np.array(line.z) for line in model.laneLines])
      big_since = (big_since or now) if model.big else None
    eof = int(narrow.timestamp_eof)
    if picture is None or not eof or not sm.seen["modelV2"] or not sm.seen["carState"]:
      continue
    speed = max(float(sm["carState"].vEgo), 0.0)
    if sm["carState"].gearShifter == "reverse":
      speed = -speed
    if last_eof and eof > last_eof:
      # However long the last look took, the car went on driving: no time may be left out, or everything here falls behind it.
      monitor = bool(sm["carState"].leftBlindspot) or seen_beside[0], bool(sm["carState"].rightBlindspot) or seen_beside[1]
      eyes.move((speed + last_speed) / 2, turn, min((eof - last_eof) / 1e9, LONGEST), monitor)
    last_eof, last_speed = eof, speed
    if gps and any(sm.updated[service] for service in gps) and (fix := select_location(sm, time.monotonic_ns())) is not None:
      stamp, place = fix
      # How far the car has come from there when the picture was taken, which is the time everything here is kept at.
      taken = eof - (time.clock_gettime_ns(time.CLOCK_BOOTTIME) - time.monotonic_ns())
      eyes.roads.fix(stamp, place.latitude, place.longitude, bearing(place), (taken - stamp) / 1e9 + GPS_LATE, float(place.horizontalAccuracy))
    if gps and sm.updated["starpilotNavigation"]:
      eyes.route.read(sm["starpilotNavigation"], sm.logMonoTime["starpilotNavigation"], sm.valid["starpilotNavigation"])
    age = time.clock_gettime(time.CLOCK_BOOTTIME) - eof / 1e9
    if not 0 <= age < MAX_AGE:
      continue

    # The larger detector, while something else does the driving model's work.
    if big_since is None and large is not None:
      large.close()
      large, eyes.detector = None, small
    if big_since is not None and not boost_failed and now - big_since > BIG_SETTLED:
      from openpilot.starpilot.pine.sense.gpu import YoloGpu
      try:
        large = large or YoloGpu()
        eyes.detector = large if large.poll() else small
      except (OSError, RuntimeError, TimeoutError, EOFError) as error:
        boost_failed = True
        if large is not None:
          large.close()
        large, eyes.detector = None, small
        say(note=f"larger detector off: {error}")

    fresh = False
    if now >= next_paint:
      began = time.monotonic()
      if cameras_on:
        eyes.read_paint(picture, min(now - last_paint, 1.0))
        spent["paint"].append(time.monotonic() - began)
      eyes.compare(min(now - last_paint, 1.0))
      next_paint, last_paint, fresh = began + PAINT_EVERY, now, True
    wait = throttle.pause(now, float(sm["deviceState"].maxTempC) if sm.seen["deviceState"] else 0.0)
    if throttle.rests > rests:
      say(note=f"detector resting: {throttle.reason}")
    leads = sm["modelV2"].leadsV3
    lead = (float(leads[0].x[0]), -float(leads[0].y[0]), float(leads[0].prob)) if len(leads) and len(leads[0].x) else None
    try:
      if looking is not None and looking.detector is not eyes.detector:
        looking = None  # its detector is gone, and its answer with it
        eyes.give_up()
      if looking is not None and looking.done:
        view, over = _picture(wide, cameras["wide"]) if looking.which == "wide" else picture, looking
        looking, last_look = None, now
        spent["look"].append(over.took)
        next_look = time.monotonic() + max(over.took * (wait or 0.0), 0.4 if speed < 0.3 else 0.0)
        if over.error is not None:
          raise over.error
        if view is None:
          eyes.give_up()
        else:
          began = time.thread_time()
          eyes.finish(*over.answer, view, lead)
          spent["place"].append(time.thread_time() - began)
          fresh = True
      elif cameras_on and now >= next_follow:
        # The one camera and then the other. However slow the comma is, this leaves most of the core to the detector.
        other = "wide" if follows % 2 and wide.is_connected() else "narrow"
        view = _picture(wide, cameras["wide"]) if other == "wide" else picture
        follows += 1
        if view is not None:
          began = time.thread_time()
          eyes.follow(view, other, lead)
          took = time.thread_time() - began
          spent["follow"].append(took)
          next_follow = now + max(FOLLOW_EVERY, took * FOLLOW_REST)
      if cameras_on and not eyes.slow():
        eyes.solid.rest()
      elif cameras_on and now >= next_solid:
        # The wide camera, which also shows what we turn toward; the other one only where there is no wide one.
        which = "wide" if wide.is_connected() and cameras["wide"] is not None else "narrow"
        view = _picture(wide, cameras["wide"]) if which == "wide" else picture
        if view is not None:
          began = time.thread_time()
          if which != walls_in:
            eyes.solid.rest()
          try:
            eyes.look_for_walls(view, which)
          except Exception as error:  # everything else goes on without it
            eyes.solid, next_solid = type(eyes.solid)(), math.inf
            say(note=f"no look for walls: {type(error).__name__}: {error}")
            continue
          walls_in, took = which, time.thread_time() - began
          spent["walls"].append(took)
          next_solid = now + max(SOLID_EVERY, took * SOLID_REST)
      if cameras_on and looking is None and wait is not None and now >= next_look:
        looks += 1
        view, which = picture, "narrow"
        if looks % (WIDE_FAST if speed > OPEN_ROAD and not eyes.near_us() else WIDE_SLOW) == 0 and wide.is_connected():
          if (seen := _picture(wide, cameras["wide"])) is not None:
            view, which = seen, "wide"
        looking, last_look = Looking(eyes.detector, eyes.begin(view, which), which), now
    except Exception as error:
      looking = None
      eyes.give_up()
      if eyes.detector is small:
        if not roads_on:
          raise
        cameras_on, boost_failed = False, True  # the map goes on without it
        say(note=f"detector off, map only: {type(error).__name__}: {error}")
        continue
      boost_failed = True
      large.close()
      large, eyes.detector = None, small
      say(note=f"larger detector off: {error}")
    if windows is not None and cameras_on and now >= next_cabin:
      # Not much work, but the only thing that sees who is beside us: also while the detector rests for the driving model, only less often.
      began = time.monotonic()
      if not cabin.is_connected():
        cabin.connect(False)
      seen = _picture(cabin, cameras["narrow"]) if cabin.is_connected() else None
      past = min(now - last_cabin, 1.0)
      if seen is not None:
        device_tilt = float(sm["extrinsicsCalibration"].rpyCalib[1]) if len(sm["extrinsicsCalibration"].rpyCalib) == 3 else 0.0
        try:
          windows.look(seen.y, seen.uv, cabin_focal, device_tilt, past)
          eyes.tracker.through_windows(windows.report())
          spent["windows"].append(time.monotonic() - began)
        except Exception as error:
          eyes.windows = windows = None
          seen_beside = False, False
          say(note=f"no look through the side windows: {type(error).__name__}: {error}")
          continue
      else:
        windows.rest(past)
      last_cabin, fresh, seen_beside = now, True, windows.beside
      tell(*seen_beside)
      next_cabin = began + max(CABIN_EVERY if wait is not None else CABIN_RESTING, 6.0 * (time.monotonic() - began))
    if fresh:
      age = time.clock_gettime(time.CLOCK_BOOTTIME) - eof / 1e9
      report = eyes.report()
      if not say(age=round(age, 3), **(report if cameras_on else {key: report[key] for key in ("map", "route") if key in report})) and roads_on:
        eyes.roads.again()  # what is sent only once is sent again
        eyes.route.again()
    if now - told > 60.0:
      give_back()
      texts = [f"{name} {len(times) / (now - told):.1f}/s at {1000 * float(np.median(times)):.0f} ms" for name, times in spent.items() if times]
      rests = f", rested {throttle.rests}x: {throttle.reason}" if throttle.rests else ""
      mapped = f"; map {eyes.roads.state} {eyes.roads.why}".rstrip() if eyes.roads is not None else ""
      say(note=f"camera reading: {', '.join(texts) or 'resting'}; {eyes.detector.name if cameras_on else 'cameras off'}{mapped}, " +
               f"driving model {throttle.recent:.1f} ms (usually {throttle.usual:.1f}){rests}, " +
               f"memory {used_here():.0f} MB, comma {sm['deviceState'].memoryUsagePercent}% full")
      told, spent = now, {name: [] for name in spent}
  if large is not None:
    large.close()


def _mount(sm, known, camera, narrow, wide) -> dict:
  """Both cameras where the calibration says they point; straight ahead until there is one."""
  if not sm.seen["deviceState"] or not sm.seen["narrowRoadCameraState"]:
    return {"narrow": None, "wide": None}
  device = known.get((str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor)))
  if device is None:
    return {"narrow": None, "wide": None}
  live = sm["extrinsicsCalibration"]
  good = sm.seen["extrinsicsCalibration"] and len(live.rpyCalib) == 3 and all(math.isfinite(value) for value in live.rpyCalib)
  rpy = tuple(live.rpyCalib) if good else (0.0, 0.0, 0.0)
  up = float(live.height[0]) if good and len(live.height) and 0.8 < live.height[0] < 2.2 else 1.22
  tilt = tuple(live.wideFromDeviceEuler) if good and len(live.wideFromDeviceEuler) == 3 else (0.0, 0.0, 0.0)
  mounted = {"narrow": camera.mounted(device.narrow_road.width, device.narrow_road.height, device.narrow_road.focal_length, rpy, up), "wide": None}
  if device.wide_road.width:
    mounted["wide"] = camera.mounted(device.wide_road.width, device.wide_road.height, device.wide_road.focal_length, rpy, up, tilt, fisheye=True)
  return mounted


def main() -> None:
  first_to_go.offer(first_to_go.PINE)
  _settle_in()
  sock = socket.socket(fileno=int(sys.argv[1]))
  try:
    run(sock, cameras_on="--no-cameras" not in sys.argv, boost="--larger" in sys.argv, roads_on="--no-map" not in sys.argv)
  except (BrokenPipeError, ConnectionResetError, ConnectionRefusedError):
    pass  # the view closed


if __name__ == "__main__":
  main()
