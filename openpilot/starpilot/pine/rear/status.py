"""One line for the car's screen about the rear camera: whether its computer is there and sends what it sees."""

from __future__ import annotations

import json

from openpilot.starpilot.pine.rear.receiver import STATUS

EVERY = 1.0  # s between two looks at the file
OLD = 5.0  # s after which nobody writes it any more


def words(status: dict | None, now: float) -> tuple[str, bool]:
  """What to say, and whether something is amiss."""
  try:
    if status is None or now - float(status["at"]) > OLD:
      return "starting", False
    if not status["connected"]:
      return "waiting for the computer", True
    return (f"on, over {'the cable' if status['over'] == 'cable' else status['over']}", False) if status["sees"] else ("no pictures", True)
  except (KeyError, TypeError, ValueError):
    return "starting", False


class StatusFeed:
  def __init__(self, path: str = STATUS):
    self._path, self._at, self._words = path, -1e9, ("starting", False)

  def read(self, now: float) -> tuple[str, bool]:
    if now - self._at >= EVERY:
      self._at = now
      try:
        with open(self._path) as file:
          status = json.load(file)
      except (OSError, ValueError):
        status = None
      self._words = words(status if isinstance(status, dict) else None, now)
    return self._words
