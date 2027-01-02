"""What this program remembers on this computer: the camera, its lens, its mount, and the code for Wi-Fi."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import sys
import tempfile

from pine_rear.lens import HEIGHT, WIDTH, Lens, Mount


YES = ("aimed", "height_known", "upside_down", "mirrored", "in_tray")


def folder() -> Path:
  if sys.platform == "win32":
    return Path(os.environ.get("APPDATA") or Path.home()) / "PINE Rear Camera"
  return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "pine-rear-camera"


def recordings() -> Path:
  return Path.home() / "Videos" / "PINE Rear Camera"


@dataclass
class Saved:
  camera: str = ""  # its name, as Windows has it
  code: str = ""
  address: str = ""  # of the comma on the Wi-Fi, when it cannot be found by asking around
  lens: Lens = field(default_factory=Lens)
  mount: Mount = field(default_factory=Mount)
  aimed: bool = False  # found while driving
  height_known: bool = False  # measured by somebody
  upside_down: bool = False
  mirrored: bool = False  # as some cameras that are made to look back show it
  in_tray: bool = False  # begins without its window
  place: Path | None = None

  @classmethod
  def read(cls, place: Path | None = None) -> Saved:
    place = place or folder() / "settings.json"
    try:
      held = json.loads(place.read_text(encoding="utf-8"))
      if not isinstance(held, dict):
        raise ValueError("no settings")
    except (OSError, ValueError):
      return cls(place=place)
    return cls(str(held.get("camera", ""))[:200], str(held.get("code", ""))[:20], str(held.get("address", ""))[:100], Lens.read(held.get("lens")),
               Mount.read(held.get("mount")), *(held.get(name) is True for name in YES), place)

  def write(self) -> bool:
    assert self.place is not None
    held = {"camera": self.camera, "code": self.code, "address": self.address, "lens": self.lens.save(), "mount": self.mount.save(),
            **{name: getattr(self, name) for name in YES}}
    try:
      self.place.parent.mkdir(parents=True, exist_ok=True)
      file, name = tempfile.mkstemp(dir=self.place.parent, prefix=".settings-")
      with os.fdopen(file, "w", encoding="utf-8") as handle:
        json.dump(held, handle, indent=1)
      os.replace(name, self.place)
      return True
    except OSError:
      return False

  def turn_over(self, upside_down: bool, mirrored: bool) -> None:
    """Which way the picture is turned before anything looks at it. The lens was checked in the picture as it was: its middle moves along."""
    across, down = (self.upside_down != self.mirrored) != (upside_down != mirrored), self.upside_down != upside_down
    if across or down:
      u, v = self.lens.middle
      self.lens = replace(self.lens, middle=(WIDTH - 1 - u if across else u, HEIGHT - 1 - v if down else v))
      self.mount, self.aimed = self.mount.turned(0.0, 0.0, 0.0), False
    self.upside_down, self.mirrored = upside_down, mirrored

  @property
  def flip(self) -> int | None:
    """For ``cv2.flip``: both ways, left and right, top and bottom, or not at all."""
    return {(True, True): -1, (True, False): 1, (False, True): 0}.get((self.upside_down != self.mirrored, self.upside_down))
