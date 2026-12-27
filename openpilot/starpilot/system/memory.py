"""The comma's memory: when it is so full that the driver has to know, and giving back what a process no longer uses."""
from __future__ import annotations

from collections import deque
import ctypes
import gc
import sys

FULL = 95.0  # %: some 190 MB are left, which programs that drive need for themselves
RISING, RISE, WITHIN = 93.0, 5.0, 60.0  # % already used, and % more within so many seconds: it will be full soon
CLEAR = 91.0
LASTS = 3.0  # s, so that a short peak says nothing
SAMPLE = 0.5  # s


class LowMemory:
  """Whether openpilot must not go on because of memory. A comma that is well used but steady is fine."""

  def __init__(self):
    self.on = False
    self._since: float | None = None
    self._past: deque[tuple[float, float]] = deque()

  def update(self, percent: float, now: float) -> bool:
    if not self._past or now - self._past[-1][0] >= SAMPLE:
      self._past.append((now, percent))
      while now - self._past[0][0] > WITHIN:
        self._past.popleft()
    if self.on:
      self.on = percent >= CLEAR
      self._since = None
      return self.on
    lowest = min(used for _, used in self._past)
    if percent >= FULL or percent >= RISING and lowest > 0 and percent - lowest >= RISE:
      self._since = now if self._since is None else self._since
      self.on = now - self._since >= LASTS
    else:
      self._since = None
    return self.on


def used_here() -> float:
  """What this process has for itself, in MB."""
  try:
    with open("/proc/self/status") as status:
      return next(int(line.split()[1]) / 1024 for line in status if line.startswith("RssAnon:"))
  except (OSError, StopIteration, ValueError):
    return 0.0


def give_back() -> None:
  """Return what this process has freed to the system, which the C library otherwise keeps for later. Takes some milliseconds."""
  gc.collect()
  if sys.platform.startswith("linux") and (trim := getattr(ctypes.CDLL(None), "malloc_trim", None)) is not None:
    trim.argtypes, trim.restype = (ctypes.c_size_t,), ctypes.c_int
    trim(0)
