"""Warnings that a tap on the screen puts away until they have been gone for a while. Each screen has its own."""
from __future__ import annotations

from collections.abc import Callable
import time

ALERTS = ("lowMemory/permanent",)  # that openpilot disengages, or cannot engage, is always said
GONE = 60.0  # s without it, after which it may show again


class PutAway:
  def __init__(self, clock: Callable[[], float] = time.monotonic):
    self._clock = clock
    self._seen: float | None = None
    self._away = False

  def hides(self, alert_type: str) -> bool:
    """Whether this alert, which is due now, was put away."""
    if alert_type not in ALERTS:
      return False
    now = self._clock()
    if self._seen is None or now - self._seen > GONE:
      self._away = False
    self._seen = now
    return self._away

  def tap(self) -> None:
    """The screen was touched. Puts away what shows; the touch still does what it does."""
    if self._seen is not None and self._clock() - self._seen < 1.0:
      self._away = True


screen = PutAway()  # of this process
