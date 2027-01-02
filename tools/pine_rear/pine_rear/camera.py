"""Pictures from the rear camera, always the newest one, and from recordings as if they came from it."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

from pine_rear.lens import HEIGHT, WIDTH

LATE = 0.06  # s from when a picture is taken until it is here: the sensor, its compression, and USB
RATE = 30
LIKELY = ("innomaker", "u20cam", "ps5268")
SILENT = 3.0  # s without a picture after which the camera is opened anew
AGAIN = 2.0  # s


@dataclass(frozen=True)
class Known:
  name: str
  number: int
  way: int  # which of Windows' two ways to cameras


def cameras() -> list[Known]:
  """The cameras that are connected."""
  way = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2
  try:
    from cv2_enumerate_cameras import enumerate_cameras
    return [Known(one.name or f"Camera {one.index}", one.index, way) for one in enumerate_cameras(way)]
  except Exception:
    return []


def likely(found: list[Known], name: str = "") -> Known | None:
  """The one that was used last, or one that looks like a rear camera; a laptop's own camera comes first in the list, so else the last."""
  for one in found:
    if name and one.name == name:
      return one
  for one in found:
    if any(part in one.name.lower() for part in LIKELY):
      return one
  return found[-1] if found else None


class Live:
  """A camera. ``newest`` waits for a picture that was not seen yet, and ``state`` is for people."""

  def __init__(self, known: Known):
    self.known, self.name = known, known.name
    self.state = "opening"
    self.rate = 0.0
    self._lock = threading.Condition()
    self._picture: np.ndarray | None = None
    self._time, self._given = 0.0, 0.0
    self._over = False
    self._thread = threading.Thread(target=self._run, daemon=True, name="camera")
    self._thread.start()

  def _open(self):
    camera = cv2.VideoCapture(self.known.number, self.known.way)
    if not camera.isOpened():
      return None
    # Uncompressed pictures of this size do not fit through USB 2
    for what, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, WIDTH), (cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT),
                        (cv2.CAP_PROP_FPS, RATE), (cv2.CAP_PROP_BUFFERSIZE, 1)):
      camera.set(what, value)
    return camera

  def _run(self) -> None:
    while not self._over:
      camera = self._open()
      last = time.monotonic()
      while camera is not None and not self._over:
        ok, picture = camera.read()
        now = time.monotonic()
        if ok and picture is not None:
          self.rate += ((1 / max(now - last, 1e-3)) - self.rate) * 0.05 if self.rate else 1 / max(now - last, 1e-3)
          last = now
          with self._lock:
            self._picture, self._time = picture, now - LATE
            self.state = "running" if picture.shape[0] >= 720 else "small"
            self._lock.notify_all()
        elif now - last > SILENT:
          break
        else:
          time.sleep(0.01)
      if camera is not None:
        camera.release()
      self.state = "gone"
      until = time.monotonic() + AGAIN
      while not self._over and time.monotonic() < until:
        time.sleep(0.1)

  def newest(self, wait: float = 0.5) -> tuple[np.ndarray, float] | None:
    with self._lock:
      if not self._lock.wait_for(lambda: self._time > self._given or self._over, wait) or self._picture is None or self._over:
        return None
      self._given = self._time
      return self._picture, self._time

  def close(self) -> None:
    self._over = True
    with self._lock:
      self._lock.notify_all()
    self._thread.join(3.0)


class Recording:
  """A video that this program recorded, or any other one. What the comma said then is beside it (``record.py``): ``said`` has it up to now."""

  def __init__(self, path: Path, *, hurry: bool = False, clock=time.monotonic):
    self.path, self.name, self.state, self._hurry, self._clock = path, path.name, "running", hurry, clock
    self._video = cv2.VideoCapture(str(path))
    self.rate = self._video.get(cv2.CAP_PROP_FPS) or RATE
    self._times: list[float] = []
    self._said: list[tuple[float, dict]] = []
    self._number = 0
    self._began: float | None = None
    self.done = False
    try:
      for line in path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if "picture" in entry:
          self._times.append(float(entry["picture"]))
        elif "car" in entry:
          self._said.append((float(entry["at"]), entry["car"]))
    except (OSError, ValueError):
      pass

  def newest(self, wait: float = 0.5) -> tuple[np.ndarray, float] | None:
    ok, picture = self._video.read()
    if not ok:
      self.done, self.state = True, "ended"
      time.sleep(0 if self._hurry else min(wait, 0.1))
      return None
    at = self._times[self._number] if self._number < len(self._times) else self._number / self.rate
    self._number += 1
    first = self._times[0] if self._times else 0.0
    if self._began is None:
      self._began = self._clock() - LATE
      self._said = [(time_ - first + self._began, car) for time_, car in self._said]
    due = at - first + self._began
    if not self._hurry and (left := due + LATE - self._clock()) > 0:
      time.sleep(min(left, 1.0))
    return picture, due

  def said(self, until: float) -> list[tuple[float, dict]]:
    """What the comma said up to then, once."""
    told = [one for one in self._said if one[0] <= until]
    self._said = self._said[len(told):]
    return told

  def close(self) -> None:
    self._video.release()
