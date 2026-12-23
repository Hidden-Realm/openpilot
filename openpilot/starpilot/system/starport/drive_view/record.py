"""Keeps what the 3D view's camera reader reported during a drive, so the view can be shown again next to the real video.

The openpilot log holds everything else the view is drawn from. One line per report: when it arrived, in
nanoseconds since boot as in the log, which way the view was turned, and the report itself.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import time

LARGEST = 300 << 20  # bytes for one drive


def _boot_ns() -> int:
  return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def current_route() -> str:
  from openpilot.common.params import Params
  route = Params().get("CurrentRoute") or ""
  return (route.decode() if isinstance(route, bytes) else str(route)).split("|")[-1]


class Recorder:
  def __init__(self, *, route: Callable[[], str] = current_route, clock: Callable[[], int] = _boot_ns):
    self._clock = clock
    self._file = None
    try:
      from openpilot.starpilot.drive_server import places
      name = route()
      if places.ROUTE.match(name):
        path = places.live(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "ab")
    except (OSError, ValueError):
      pass

  def keep(self, report: dict, view: int, turn: float) -> None:
    if self._file is None:
      return
    try:
      line = {"t": self._clock(), "view": view, "turn": round(turn, 2), "report": report}
      self._file.write(json.dumps(line, separators=(",", ":")).encode() + b"\n")
      if self._file.tell() > LARGEST:
        self.close()
    except (OSError, ValueError, TypeError):
      self.close()

  def close(self) -> None:
    file, self._file = self._file, None
    if file is not None:
      try:
        file.close()
      except OSError:
        pass
