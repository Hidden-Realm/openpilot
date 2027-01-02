"""A short text file about how the program did, for when something does not work: what was connected when, and what went wrong.

It is kept next to the settings and sent nowhere. There is nothing in it about where the car was, how fast it went, or who was around it.
"""

from __future__ import annotations

from pathlib import Path
import platform
import threading
import time

from pine_rear import VERSION
from pine_rear.engine import Engine

LARGEST = 1 << 20  # bytes, then it begins anew and the last one is kept once
LOOK = 1.0  # s
SUM_UP = 60.0


class Journal:
  def __init__(self, engine: Engine, path: Path):
    self.engine, self.path = engine, path
    self._over = threading.Event()
    self._last: tuple = ()
    self._summed = time.monotonic()
    self.write(f"PINE Rear Camera {VERSION} on {platform.platform()}")
    self._thread = threading.Thread(target=self._run, daemon=True, name="journal")
    self._thread.start()

  def write(self, line: str) -> None:
    try:
      if self.path.exists() and self.path.stat().st_size > LARGEST:
        self.path.replace(self.path.with_suffix(".old.txt"))
      with open(self.path, "a", encoding="utf-8") as handle:
        handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n")
    except OSError:
      pass

  def _run(self) -> None:
    while not self._over.wait(LOOK):
      status, view = self.engine.status, self.engine.view
      link, saved = status.link, self.engine.saved
      now = (status.camera, status.camera_name, status.detector, status.resting, link.what, link.over, link.why, saved.aimed, status.trouble)
      if now != self._last:
        self._last = now
        parts = [f"camera {status.camera} ({status.camera_name})", f"detector {status.detector}{', slowed down' if status.resting else ''}",
                 f"comma {link.what} {link.over} {link.why}", f"aim {'found' if saved.aimed else f'{status.aimed * 100:.0f} %'}"]
        self.write("; ".join([*parts, *([f"trouble: {status.trouble}"] if status.trouble else [])]))
      if time.monotonic() - self._summed > SUM_UP:
        self._summed, mount = time.monotonic(), saved.mount
        sent = self.engine.link.sent if self.engine.link is not None else 0
        angles = f"{degrees(mount.pitch)} down, {degrees(mount.yaw)} to its left, {degrees(mount.roll)} leaning"
        self.write(f"{view.rate:.0f} pictures/s, a look takes {status.took * 1000:.0f} ms, {sent} reports sent, camera {mount.up:.2f} m up, {angles}")

  def close(self) -> None:
    self._over.set()
    self._thread.join(2.0)
    self.write("closed")


def degrees(angle: float) -> str:
  return f"{angle * 57.29578:.1f}°"
