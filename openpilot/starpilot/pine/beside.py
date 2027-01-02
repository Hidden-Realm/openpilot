"""One word from the 3D view's camera reader, and one from the rear camera's receiver, to the lane changes: whether a vehicle was
just seen beside us, or is about to be there.

Neither is a part of what drives the car, so this can only ever hold back a lane change that would begin by itself, never
begin one. It is a small file in memory, written only while something is there: an old one or none means that nothing is known.
"""

from __future__ import annotations

import os
import time

PATH = "/dev/shm/pine_beside"
BEHIND = "/dev/shm/pine_rear_beside"  # from the rear camera (rear/receiver.py)
FRESH = 1.2  # s


def tell(left: bool, right: bool, path: str = PATH) -> None:
  if not (left or right):
    return
  try:
    with open(path + ".new", "w") as file:
      file.write(f"{time.monotonic():.3f} {int(left)} {int(right)}")
    os.replace(path + ".new", path)
  except OSError:
    pass


def seen_beside(*paths: str) -> tuple[bool, bool]:
  """Left and right, by either."""
  both = [_read(path) for path in paths or (PATH, BEHIND)]
  return any(left for left, _ in both), any(right for _, right in both)


def _read(path: str) -> tuple[bool, bool]:
  try:
    with open(path) as file:
      at, left, right = file.read(64).split()
    return (left == "1", right == "1") if -0.01 < time.monotonic() - float(at) < FRESH else (False, False)
  except (OSError, ValueError):
    return False, False
