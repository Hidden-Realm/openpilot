"""Where the 3D view is seen from: a point circling the driver's own car.

``turn`` is the direction the viewer looks along, in radians to the left of straight ahead, and
``tilt`` how far down it looks. The button steps through fixed views; a finger goes anywhere between.
"""

from __future__ import annotations

import math

from openpilot.starpilot.pine.boxes import NOSE

# turn, tilt, distance in meters. The first is the normal view from behind: through a long lens (renderer.FIELD_OF_VIEW) from
# farther back, because a wide one from close by pushes a junction 30 m ahead up to the horizon.
VIEWS = ((0.0, math.radians(14.5), 19.6), (0.0, math.radians(72), 43.3), (math.radians(-62), math.radians(17), 18.5),
         (math.radians(62), math.radians(17), 18.5), (math.pi, math.radians(15), 19.1))
LOWEST, HIGHEST = math.radians(5), math.radians(84)
DRAG_TURN, DRAG_TILT = math.radians(270), math.radians(110)  # for a drag across the whole screen
CENTER_X, CENTER_Z = NOSE - 2.35, 0.5  # the middle of the own car
LOOK_AHEAD = 9.7  # m the normal view looks past the car
PACE_BACK, PACE_UP, PACE_AHEAD = 2.2, math.radians(1.7), 3.5  # added to the normal view at highway speed
COMING_BACK, COMING_UP, COMING_AHEAD = 12.0, math.radians(9.5), -9.5  # and when something comes up behind us
COMING_WIDE = 0.375  # by how much shorter a lens that is then seen, so that the road ahead stays in the picture too


def around(angle: float) -> float:
  return (angle + math.pi) % (2 * math.pi) - math.pi


class Orbit:
  def __init__(self):
    self.view = 0
    self.turn, self.tilt, self.distance = VIEWS[0]
    self._goal = list(VIEWS[0])
    self._finger: tuple[float, float] | None = None
    self.moved = False  # dragged away from the fixed views
    self.pace = 0.0
    self.zoom = 1.0  # of the normal lens

  def next_view(self) -> None:
    """The button: the next fixed view, or straight back behind the car after a drag."""
    self.view = 0 if self.moved else (self.view + 1) % len(VIEWS)
    self.moved = False
    self._goal = list(VIEWS[self.view])

  def drag(self, kind: str, x: float, y: float, size: tuple[float, float]) -> bool:
    """One pointer event; True while a finger holds the view. The scene follows the finger."""
    if kind == "down":
      self._finger = x, y
      return True
    if self._finger is None:
      return False
    if kind == "move":
      dx, dy = (x - self._finger[0]) / size[0], (y - self._finger[1]) / size[1]
      if not self.moved and math.hypot(x - self._finger[0], y - self._finger[1]) < 15:
        return True  # a tap or a trembling finger
      self._finger = x, y
      if not self.moved:
        self.moved = True
        self._goal[:2] = self.turn, self.tilt
        return True
      self._goal[0] = around(self._goal[0] - dx * DRAG_TURN)
      self._goal[1] = min(max(self._goal[1] + dy * DRAG_TILT, LOWEST), HIGHEST)
      # From high above, stand farther back so the road still fits.
      self._goal[2] = VIEWS[0][2] + 23.7 * max(0.0, math.sin(self._goal[1]) - 0.35) / 0.65
      return True
    self._finger = None
    return True

  def release(self) -> None:
    self._finger = None

  def update(self, dt: float, pace: float, coming: float = 0.0) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(eye, look) after easing toward the goal; ``pace`` is 0 standing to 1 at highway speed, and ``coming`` how much of what is behind us
    the normal view has to show too."""
    self.pace += (pace - self.pace) * (1 - math.exp(-dt / 1.2))
    amount = 1 - math.exp(-dt / (0.07 if self._finger is not None else 0.28))
    self.turn = around(self.turn + around(self._goal[0] - self.turn) * amount)
    self.tilt += (self._goal[1] - self.tilt) * amount
    self.distance += (self._goal[2] - self.distance) * amount
    # Low views from behind look past the car at the road ahead; others look at the car itself.
    low = min(max((math.radians(45) - self.tilt) / math.radians(30), 0.0), 1.0)
    behind = low * max(0.0, math.cos(self.turn)) ** 2
    fast, coming = self.pace * behind, coming * behind * (0.0 if self.moved else 1.0)
    self.zoom = 1.0 - COMING_WIDE * coming
    tilt, distance = self.tilt + PACE_UP * fast + COMING_UP * coming, self.distance + PACE_BACK * fast + COMING_BACK * coming
    ahead = 0.8 + (LOOK_AHEAD - 0.8 + PACE_AHEAD * self.pace) * behind + COMING_AHEAD * coming if behind > 0 else 0.8
    c, s = math.cos(self.turn), math.sin(self.turn)
    flat = distance * math.cos(tilt)
    eye = CENTER_X - flat * c, -flat * s, CENTER_Z + distance * math.sin(tilt)
    # Seen from high above, the car sits low in the picture so more of the road ahead shows.
    ahead += 4.5 * min(max((tilt - math.radians(50)) / math.radians(20), 0.0), 1.0)
    return eye, (CENTER_X + ahead * c, ahead * s, 0.0 if behind > 0 else 0.3)
