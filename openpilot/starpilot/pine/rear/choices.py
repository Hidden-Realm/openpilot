"""The rear camera's switch, and the code a computer on Wi-Fi has to know. Light: Jetlink's owner and the manager read it too."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import time

from openpilot.starpilot.pine import settings
from openpilot.starpilot.pine.rear.protocol import new_code, plain

CHOICE = "rear"
CODE = "rear_code"


def cable_wanted(path: Path | None = None, clock: Callable[[], float] = time.monotonic) -> Callable[[], bool]:
  """Whether Jetlink's cable should carry a network too: while the rear camera is switched on."""
  watcher = settings.Watcher(path)
  return lambda: watcher.poll(clock())[CHOICE]


def code(path: Path | None = None) -> str:
  """The code a computer on Wi-Fi needs, made when it is first asked for; empty when it cannot be kept."""
  place = (path or settings.PATH).with_name(CODE)
  try:
    held = plain(place.read_text())
    if held:
      return held
  except (OSError, UnicodeDecodeError):
    pass
  made = new_code()
  try:
    place.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(place, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
      file.write(made)
  except OSError:
    return ""
  return made


def forget_code(path: Path | None = None) -> None:
  """Switched off: the next time there is another code."""
  (path or settings.PATH).with_name(CODE).unlink(missing_ok=True)
