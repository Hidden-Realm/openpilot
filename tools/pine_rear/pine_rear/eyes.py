"""Finds and follows cars and lane lines behind the car, with the programs that do the same for the comma's own cameras.

They know a camera that looks ahead while the car drives ahead. This one looks back: to those programs the car is driven backward, traffic of
our own direction comes toward the camera, and left is right. What they say is turned around at the end, into the comma's own
view: meters ahead of the comma and to its left.
"""

from __future__ import annotations

import math

import numpy as np

from openpilot.starpilot.pine.rear import protocol
from openpilot.starpilot.pine.rear.road_behind import MODEL_X, RoadBehind
from openpilot.starpilot.pine.sense.paint import DOUBLE, LEFT_DASHED, RIGHT_DASHED, YELLOW, PaintReader, Picture
from openpilot.starpilot.pine.sense.tracks import FAST, REAR_EDGE, SIZES, VEHICLES, Tracker
from openpilot.starpilot.pine.sense.eyes import Eyes

OWN_LENGTH = 4.72
OURS_WIDE = 1.83
STEADY = 36.0  # (m/s)^2, how unsure it is that traffic of our direction drives about as fast as we do, when it is first seen
ONCOMING = 80.0
LEFT_PICTURE = 0.25  # s


def turned(angle: float) -> float:
  return (angle + math.pi) % (2 * math.pi) - math.pi


class RearPaint(PaintReader):
  judged = (0.0, 62.0)  # m: behind the camera there is nothing to be seen, and what was seen goes away from it
  rarely_yellow = "left"


class RearTracker(Tracker):
  """Who leaves this camera's picture is next to the car, and no longer its business: the comma goes on with it."""

  curves, unseen = (0.0, 45.0, 12.0), -1.0

  def __init__(self, back: float):
    super().__init__()
    self.sideways = 0.0  # m/s the camera itself is swung to its left by a turn, because it is far from where the car turns
    self.own = back - OWN_LENGTH / 2 - 0.3, 0.0, 0.0, OWN_LENGTH, OURS_WIDE

  def move(self, speed: float, turn: float, dt: float, beside=(False, False)) -> None:
    middle = self.heading + turn * dt / 2
    self.place = self.place + np.array((-math.sin(middle), math.cos(middle))) * self.sideways * dt
    super().move(speed, turn, dt, beside)

  def _usual_pace(self, seen) -> tuple[float, float]:
    if seen.kind not in VEHICLES and seen.kind != "motorcycle" or seen.way is None or abs(self.speed) < FAST:
      return 0.0, 0.0
    flow = seen.way[1]
    says = 0.0 if seen.looks is None else float(seen.looks[4] - seen.looks[0])  # above 0: its front is seen
    if flow < 0 and says > -1.5 or flow == 0 and says > 1.0:
      return self.speed, STEADY
    if flow > 0 and says < 0.5:
      return -self.speed, ONCOMING
    return 0.0, 0.0

  def _alongside(self, track, x: float, y: float, hidden: float) -> bool:
    return False

  def _steady(self, track) -> None:
    pass

  def _beside_us(self, track) -> None:
    """Nothing is where we are."""
    x, y = self._to_car(track.state[:2])
    half = 2.35
    if abs(y) < OURS_WIDE and x < half + 0.2:
      track.state[:2] = self._to_map(half + 0.2, y)


class RearEyes(Eyes):
  """``seen`` turns what is known into what the comma is told."""

  def __init__(self, detector, back: float, left: float = 0.0, faces=None):
    super().__init__(detector, faces)
    self.back, self.left = back, left
    self.paint, self.tracker = RearPaint(), RearTracker(back)
    self.road = RoadBehind()
    self._told_lanes = -1e9

  def set_out(self, back: float, left: float) -> None:
    self.back, self.left = back, left

  def drive(self, speed: float, turn: float, dt: float) -> None:
    """How the car moved since the last picture: forward and to its left, as it sees it itself."""
    self.road.move(speed, turn, dt)
    self.tracker.sideways = turn * self.back
    self.move(-(speed - turn * self.left), turn, dt)

  def told(self, lanes, edges) -> None:
    """The driving model's lines and edges, as the comma sends them."""
    self.road.add(lanes, edges)
    self._told_lanes = self.clock

  def look_at_road(self, picture: Picture, dt: float) -> None:
    """Lane lines: where the comma saw them, and the paint that this camera sees there."""
    known = self.road.seen_backward((-self.back, self.left)) if self.clock - self._told_lanes < 3.0 else None
    if known is None:
      self._model = None
      return
    self.model(*known)
    self.read_paint(picture, dt)

  def begin(self, picture, which: str = "narrow"):
    camera = picture.camera
    down = camera.focal * camera.up * self._level.off
    far, horizon, _ = camera.project(1e5, 0.0)
    self.flows[which].begin(picture.y, self.clock)
    self.tracker.remember()
    self._began = which, down, picture.uv.copy(), self.clock
    # Far back it always looks twice as closely: that is where whoever comes up fast is first seen.
    return self.detector.prepare(picture.y, picture.uv, (float(far), float(horizon) + down), twice=True)

  def finish(self, found, looked, picture, lead=None) -> None:
    super().finish([one for one in found if one.kind != "light"], looked, picture, lead)

  # Which way traffic goes: on our side it comes toward this camera.

  def _way(self, x: float, y: float) -> tuple[float, int]:
    heading = self._road_heading(x)
    if self._model is None:
      return heading, 0
    lines, sure = self._model[0], self._model[1]
    left, right = (float(np.interp(max(x, 0.0), MODEL_X, lines[number])) for number in (1, 2))
    if x < 70 and max(sure[1], sure[2]) > 0.4 and right - 0.3 < y < left + 0.3:
      return heading, -1
    line = self._yellow(x)
    if line is not None and y < line - 0.6:
      return heading, 1
    # Beyond our own lane, and on our side of any yellow line that was seen: most likely traffic of our direction.
    return heading, -1 if line is not None and line < y < left + 8.0 else 0

  def _yellow(self, x: float) -> float | None:
    """The yellow line between us and oncoming traffic is to this camera's right."""
    if self._model is None:
      return None
    lines = self._model[0]
    found = [float(np.interp(max(x, 0.0), MODEL_X, lines[number])) + offset for number, offset, style, _, _ in self.paint.result()
             if style is not None and style & YELLOW and number >= 2]
    return max(found, default=None)

  # For the comma

  def seen(self, half: float) -> dict:
    """A report as ``protocol.clean`` wants it; ``half`` is how far to each side the camera sees, in radians."""
    cars = []
    seen = {track.id: self.clock - track.seen for track in self.tracker.tracks}
    for one in self.tracker.result():
      if one["kind"] not in protocol.KINDS:
        continue
      back = one["x"] - SIZES[one["kind"]][0] / 2
      if seen.get(one["id"], 0.0) > LEFT_PICTURE and math.atan2(abs(one["y"]), max(back, 0.1)) > half - REAR_EDGE[0]:
        continue  # it is beside the car by now, and the comma carries it on
      cars.append([one["id"], one["kind"], round(-self.back - one["x"], 2), round(self.left - one["y"], 2), round(turned(one["yaw"] + math.pi), 3),
                   -one["vx"], -one["vy"], bool(one["moving"]), one["scale"]])
    lines = []
    for number, offset, style, period, phase in self.paint.result():
      if style is not None and not style & DOUBLE:
        pass
      elif style is not None:  # left and right of two lines side by side change places
        style = style & ~(LEFT_DASHED | RIGHT_DASHED) | (RIGHT_DASHED if style & LEFT_DASHED else 0) | (LEFT_DASHED if style & RIGHT_DASHED else 0)
      lines.append([3 - number, round(-offset, 2), style, round(period, 1), round((-self.back - phase) % max(period, 1.0), 2)])
    cars.sort(key=lambda car: math.hypot(car[2], car[3]))
    return {"cars": cars[:protocol.MOST_CARS], "lines": lines[:protocol.MOST_LINES], "sees": [-self.back, self.left, round(half, 3)]}
