"""PINE's saved switches: one small file of its own, so no openpilot setting is added or changed.

``enabled`` is the device setting. Off, the car screen never loads any of the 3D code, and its
button is not drawn. ``shown`` remembers whether the last drive used the 3D view. ``cameras`` lets the
view look for lane markings and traffic in the comma's own cameras. ``map`` adds the roads of the downloaded
Mapbox data, and ``roads`` whether they are used now: the map sign on the car screen switches that. ``larger`` lets it use a larger
detector while a Chestnut or Jetlink runs the driving model and the comma's own GPU has room. ``rear`` lets a computer in the car
tell what a camera on the trunk sees (rear/). ``drives`` opens the page with recorded drives (drive_server) to everybody on the
Wi-Fi the comma has joined; whose comma it is has to want that.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from openpilot.starpilot.system.starport.identity import DATA_DIR

KEY = "starport:drive_view"
# The device settings: key, saved choice.
SWITCHES = {KEY: "enabled", KEY + "_cameras": "cameras", KEY + "_map": "map", KEY + "_larger": "larger", KEY + "_rear": "rear",
            KEY + "_drives": "drives"}
PATH = DATA_DIR / "drive_view.json"
DEFAULT = {"enabled": True, "shown": False, "cameras": True, "larger": True, "map": True, "roads": True, "rear": False, "drives": False}
MAX_BYTES = 1024


def read(path: Path | None = None) -> dict:
  """The saved choices; anything missing or unreadable is its default."""
  choices = dict(DEFAULT)
  try:
    with open(path or PATH, "rb") as handle:
      saved = json.loads(handle.read(MAX_BYTES))
  except (OSError, ValueError, UnicodeDecodeError):
    return choices
  if isinstance(saved, dict):
    choices["drives"] = type(saved.get("shown")) is bool  # saved before there was a choice, when the page was open: leave it so
    choices.update({key: value for key, value in saved.items() if key in DEFAULT and type(value) is bool})
  return choices


def write(path: Path | None = None, **changes: bool) -> bool:
  """Save ``changes`` over the current choices; False when they could not be saved."""
  if any(key not in DEFAULT or type(value) is not bool for key, value in changes.items()):
    raise ValueError("Unknown drive view choice")
  path = Path(path or PATH)
  temporary = None
  try:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".drive-view-")
    with os.fdopen(fd, "w") as handle:
      json.dump({**read(path), **changes}, handle)
    os.replace(temporary, path)
    temporary = None
  except OSError:
    return False
  finally:
    if temporary is not None:
      try:
        os.unlink(temporary)
      except OSError:
        pass
  return True


class Watcher:
  """Notices a changed switch with one ``stat`` a second."""

  def __init__(self, path: Path | None = None, interval: float = 1.0):
    self.path, self.interval = Path(path or PATH), interval
    self._next, self._stamp = 0.0, None
    self.choices = read(self.path)

  def refresh(self) -> None:
    """After a change made here."""
    self.choices = read(self.path)

  def poll(self, now: float) -> dict:
    if now >= self._next:
      self._next = now + self.interval
      try:
        status = os.stat(self.path)
        stamp = status.st_mtime_ns, status.st_ino
      except OSError:
        stamp = None
      if stamp != self._stamp:
        self._stamp = stamp
        self.choices = read(self.path)
    return self.choices
