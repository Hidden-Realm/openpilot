"""What one or two cameras see of the road, put together picture by picture.

Everything but the messages and the cameras themselves, so that recorded drives can be replayed through it, and so that another camera on
another computer can use it too (tools/pine_rear).
"""

from __future__ import annotations

from dataclasses import replace
import math
import threading
import time

import numpy as np

MODEL_X = 192.0 * (np.arange(33) / 32.0) ** 2
OPEN_ROAD = 8.0  # m/s from which what is far away matters more than what hangs high above a junction
STEEP = 2.5  # m above or below us, the most the road is taken to rise or fall within what is read
NARROW = 0.6  # focal length in picture widths from which a camera sees far
CLOSELY = 14.0  # m, nearer than this its outline is compared again whenever it is followed
INNER = 6.0  # points from the edge of a picture that something in it still ends before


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
    self._lines_behind: list = []  # the rear camera's word on the paint of our lines, and when it came
    self._lines_at = -1e9

  def behind(self, report: dict, old: float) -> None:
    """What a rear camera on a computer sees (rear/protocol.py), ``old`` seconds before now."""
    self.tracker.from_behind(report["cars"], report["sees"], min(max(old, -0.2), 1.0), self._turn)
    self._lines_behind, self._lines_at = report["lines"], self.clock

  def _lines(self) -> list:
    """The paint of every line. Where the cameras here cannot tell, the rear camera can: behind us the same lines go on."""
    lines = [[number, round(offset, 2), style, round(period, 1), round(phase, 2)] for number, offset, style, period, phase in self.paint.result()]
    if self.clock - self._lines_at > 1.5:
      return lines
    further = [any(number == base and offset for number, offset, *_ in lines) for base in range(4)]
    for number, offset, style, period, phase in self._lines_behind:
      if style is None or offset and further[number]:
        continue
      held = next((line for line in lines if line[0] == number and not line[1] and not offset), None)
      if held is None:
        lines.append([number, round(offset, 2), style, round(period, 1), round(phase, 2)])
      elif held[2] is None:
        held[2:] = [style, round(period, 1), round(phase, 2)]
    return lines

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
    if max(sure[1:3]) > 0.4:
      near = MODEL_X < 25.0
      middle = (lines[1:3] * sure[1:3, None]).sum(axis=0)[near] / sure[1:3].sum()
      bent, straight, _ = np.polyfit(MODEL_X[near], middle, 2)
      self.tracker.lane = math.atan(straight), 2 * float(bent), self.clock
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
    report = {"lines": self._lines(), "things": self.tracker.result(self._path), "walls": self.solid.report()}
    if (beside := self.beside()) is not None:
      report["beside"] = beside
    if self.roads is not None:
      report["map"] = self.roads.report() if self.map_on else {"state": "gray", "why": ""}
      if (route := self.route.report(self.roads, time.monotonic_ns(), self.clock)) is not None:
        report["route"] = route
    return report
