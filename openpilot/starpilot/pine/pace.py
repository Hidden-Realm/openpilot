"""How often the drive view is drawn, so that it always fits into what the comma has to spare.

The comma's driving comes first and the rest of the car screen second. The view used to switch itself off when it
took too long; now it is drawn less often instead: every camera picture, every second, third or fourth, whatever
keeps it within its share of the time. The screen around it goes on at full speed, and what is on the road goes on moving
by the time that has really passed.
"""

from __future__ import annotations

SHARE = 0.36  # of the time between two pictures the view may take
MOST = 4  # pictures of the camera for one of the view: then it still changes five times a second
ROOM = 0.75  # it is drawn more often again when that would only take this much of its share
JUDGES = 0.8  # s
SETTLES = 0.35  # s over which the time it takes is averaged


class Pace:
  def __init__(self):
    self.every = 1
    self.work = 0.0  # s for one picture of the view
    self.interval = 0.05  # s between two pictures of the camera
    self._waited = 0
    self._judged = 0.0
    self._last: float | None = None

  def due(self, now: float) -> bool:
    """Whether the view is drawn with this picture. Called once for each."""
    if self._last is not None:
      passed = now - self._last
      if 0 < passed < 1:
        self.interval += (passed - self.interval) * min(passed / 1.0, 1.0)
    self._last = now
    self._waited += 1
    if self._waited < self.every:
      return False
    self._waited = 0
    return True

  def took(self, seconds: float, now: float) -> None:
    self.work += (seconds - self.work) * (min(self.every * self.interval / SETTLES, 1.0) if self.work else 1.0)
    if now - self._judged < JUDGES:
      return
    self._judged = now
    allowed = SHARE * max(self.interval, 0.03)
    if self.work > allowed * self.every and self.every < MOST:
      self.every += 1
    elif self.every > 1 and self.work < allowed * (self.every - 1) * ROOM:
      self.every -= 1

  @property
  def road_every(self) -> int:
    """Of so many pictures of the view the road itself is worked out for one: about ten times a second."""
    return 2 if self.every == 1 else 1
