"""Where the drive server keeps what it makes: beside the recordings, on the large partition."""

from __future__ import annotations

import os
from pathlib import Path
import re

from openpilot.common.hardware.hw import Paths

ROUTE = re.compile(r"[a-f0-9]{8}--[a-f0-9]{10}\Z")
SEGMENT = re.compile(r"(?P<route>[a-f0-9]{8}--[a-f0-9]{10})--(?P<number>[0-9]{1,5})\Z")


def recordings() -> Path:
  return Path(Paths.log_root())


def home() -> Path:
  """``live`` holds what the 3D view's camera reader reported during each drive, ``made`` the finished videos,
  ``small`` the small logs."""
  return Path(os.environ.get("DRIVE_SERVER_DIR") or recordings().parent / "drive_server")


def live(route: str) -> Path:
  return home() / "live" / f"{route}.jsonl"


def made(route: str) -> Path:
  return home() / "made" / route


def small(route: str) -> Path:
  """The small log and what it is made from, apart from the videos: those go when the disk is full."""
  return home() / "small" / route
