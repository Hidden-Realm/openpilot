"""Decides when the detector may run: the driving model comes first, and its own times tell whether something disturbs it."""

from __future__ import annotations

import math

SHARE = 0.7  # of the core's time the detector may use, all of it time that nothing else wants
WARM, HOT = 84.0, 90.0  # degrees C at which the detector slows down, and stops; the comma itself warns at 96
SLOWER = 1.12  # the driving model taking this much longer than usual means it is being disturbed
REST = 20.0  # s
SLOWER_REMOTE = 1.25  # the same with a Chestnut or Jetlink, whose cable and own load add some variation
RESTS = 3  # after this many that helped the detector stays off until the view is opened again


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
