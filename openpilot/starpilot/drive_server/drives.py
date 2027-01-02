"""What is recorded: every drive with its files, and the comma's own logs from that time."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time

from openpilot.starpilot.drive_server import places
from openpilot.starpilot.drive_server.compare import RESULT, STATUS

VIDEOS = {"road": "fcamera.hevc", "wide": "ecamera.hevc", "cabin": "dcamera.hevc"}
STILL_WRITTEN = 180.0  # s without a change after which a drive is over, though a power cut left its lock
MARGIN = 900.0  # s before and after a drive whose system logs belong to it


@dataclass
class Drive:
  route: str
  segments: dict[int, Path] = field(default_factory=dict)
  recording: bool = False

  @property
  def folders(self) -> list[Path]:
    return [self.segments[number] for number in sorted(self.segments)]

  def files(self) -> list[tuple[Path, int, float]]:
    """(path, bytes, changed) of everything recorded."""
    found = []
    for folder in self.folders:
      try:
        for entry in os.scandir(folder):
          if entry.is_file(follow_symlinks=False) and not entry.name.endswith(".lock"):
            info = entry.stat(follow_symlinks=False)
            found.append((Path(entry.path), info.st_size, info.st_mtime))
      except OSError:
        continue
    return sorted(found)

  def videos(self, kind: str) -> list[Path]:
    return [folder / VIDEOS[kind] for folder in self.folders if (folder / VIDEOS[kind]).is_file()]


def drives() -> list[Drive]:
  """Newest first."""
  found: dict[str, Drive] = {}
  try:
    entries = list(os.scandir(places.recordings()))
  except OSError:
    return []
  for entry in entries:
    match = places.SEGMENT.match(entry.name)
    if match is None or not entry.is_dir(follow_symlinks=False):
      continue
    drive = found.setdefault(match["route"], Drive(match["route"]))
    drive.segments[int(match["number"])] = Path(entry.path)
  for drive in found.values():
    try:
      last = list(os.scandir(drive.folders[-1]))
      drive.recording = any(entry.name.endswith(".lock") for entry in last) and \
        time.time() - max(entry.stat().st_mtime for entry in last) < STILL_WRITTEN  # noqa: TID251
    except OSError:
      pass
  # The first part of a name counts drives; its order is the order of driving even when the clock was wrong.
  return sorted(found.values(), key=lambda drive: drive.route, reverse=True)


def find(route: str) -> Drive | None:
  return next((drive for drive in drives() if drive.route == route), None) if places.ROUTE.match(route) else None


def video_state(route: str) -> dict:
  folder = places.made(route)
  result = folder / RESULT
  try:
    state = json.loads((folder / STATUS).read_text())
  except (OSError, ValueError):
    state = {}
  if result.is_file():
    return {"state": "done", "bytes": result.stat().st_size, "source": state.get("source", ""), "problems": state.get("problems", [])}
  return {key: state[key] for key in ("state", "done", "of", "why") if key in state and state["state"] != "done"} or {"state": "none"}


def describe(drive: Drive) -> dict:
  files = drive.files()
  times = [changed for _, _, changed in files]
  sizes = {"logs": 0, "all": 0, **dict.fromkeys(VIDEOS, 0)}
  for path, size, _ in files:
    sizes["all"] += size
    if "log" in path.name:
      sizes["logs"] += size
    for kind, name in VIDEOS.items():
      if path.name == name:
        sizes[kind] += size
  numbers = sorted(drive.segments)
  minutes = [{"number": number, "files": [{"name": path.name, "bytes": size} for path, size, _ in files if path.parent == drive.segments[number]]}
             for number in numbers]
  return {"route": drive.route, "recording": drive.recording, "started": min(times) - 60.0 if times else None, "minutes": len(numbers),
          "missing": numbers[-1] + 1 - len(numbers) if numbers else 0, "bytes": sizes, "video": video_state(drive.route), "parts": minutes}


def system_logs(drive: Drive) -> list[tuple[str, Path]]:
  """(name in the archive, file) of the comma's own logs from around the drive, and the 3D view's reports."""
  from openpilot.common.hardware.hw import Paths
  from openpilot.starpilot.system.starport.identity import LOG_DIR
  times = [changed for _, _, changed in drive.files()]
  begin, end = (min(times) - 60.0 - MARGIN, max(times) + MARGIN) if times else (0.0, time.time())  # noqa: TID251
  found = []
  for name, folder, everything in (("system", Path(Paths.swaglog_root()), False), ("android_auto", Path(LOG_DIR), True),
                                   ("crashes", Path("/data/community/crashes"), False), ("crashes", Path("/data/crashes"), False)):
    try:
      entries = sorted(os.scandir(folder), key=lambda entry: entry.name)
    except OSError:
      continue
    for entry in entries:
      try:
        if entry.is_file(follow_symlinks=False) and (everything or begin <= entry.stat().st_mtime <= end):
          found.append((f"{name}/{entry.name}", Path(entry.path)))
      except OSError:
        continue
  for name in ("jetlink-owner.log", "jetlink-owner.log.1"):  # one log for all drives: always of interest
    path = Path("/data/log") / name
    if path.is_file():
      found = [entry for entry in found if entry[1] != path]
      found.append((f"jetlink/{name}", path))
  if places.live(drive.route).is_file():
    found.append(("3d_view/camera_reports.jsonl", places.live(drive.route)))
  return found
