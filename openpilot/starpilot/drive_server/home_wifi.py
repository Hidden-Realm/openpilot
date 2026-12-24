"""Which Wi-Fi network is the driver's home, found out by the comma itself.

Home is the network the comma spends its parked hours on. A network that comes along on a drive is somebody's hotspot and
never home. Only a fingerprint of the name is kept, in one small file that no log and no download includes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from openpilot.starpilot.drive_server import places

ENOUGH = 3600.0  # s parked on a network before it can be home
TRIPS = 2  # times it was still there at speed, after which it is a hotspot
SAVE_EVERY = 600.0  # s of new knowledge between two writes
MOST = 40  # networks


def fingerprint(name: str) -> str:
  return hashlib.sha256(b"pine home " + name.encode()).hexdigest()[:20]


class HomeWifi:
  def __init__(self, path: Path | None = None):
    self.path = path or places.home() / "home_wifi.json"
    self._parked: dict[str, float] = {}
    self._along: dict[str, int] = {}
    self._unsaved = 0.0
    try:
      saved = json.loads(self.path.read_bytes()[:16384])
      self._parked = {str(key): float(value) for key, value in saved["parked"].items()}
      self._along = {str(key): int(value) for key, value in saved["along"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
      pass

  def is_home(self, name: str) -> bool:
    if not name:
      return False
    key = fingerprint(name)
    here = {other: time for other, time in self._parked.items() if self._along.get(other, 0) < TRIPS}
    return here.get(key, 0.0) >= ENOUGH and here[key] >= max(here.values()) / 2  # home and a second home, but not a café

  def parked_on(self, name: str, seconds: float) -> None:
    if name:
      key = fingerprint(name)
      self._parked[key] = self._parked.get(key, 0.0) + seconds
      self._unsaved += seconds
      if self._unsaved >= SAVE_EVERY:
        self.save()

  def came_along(self, name: str) -> None:
    if name and self._along.get(key := fingerprint(name), 0) < TRIPS:
      self._along[key] = self._along.get(key, 0) + 1
      self.save()

  def save(self) -> None:
    self._unsaved = 0.0
    self._parked = dict(sorted(self._parked.items(), key=lambda item: -item[1])[:MOST])
    self._along = dict(list(self._along.items())[-MOST:])
    part = self.path.with_suffix(".part")
    try:
      self.path.parent.mkdir(parents=True, exist_ok=True)
      part.write_text(json.dumps({"parked": self._parked, "along": self._along}))
      os.replace(part, self.path)
    except OSError:
      pass
