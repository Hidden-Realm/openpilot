"""The logs that belong to a drive but are not in its folders, held still while they are downloaded, and a small
file with the most telling of all logs, for asking somebody for help. That one is cleaned (cleaned.py): it may be posted in public.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import zipfile

from openpilot.starpilot import trouble
from openpilot.starpilot.drive_server import cleaned, drives, places
from openpilot.starpilot.drive_server.packed import Item

HELD = 1800.0  # s the copies stay the same, so that a download can be continued
QUICK_MOST = 24_000_000  # bytes, small enough to attach to a message
MOST_OF_ONE = 60_000_000  # bytes read of a single text log
STILL = 120.0  # s without a change after which a log is finished
QUICK = "logs_small.zip"
JETLINK_RECORDS = ("/dev/shm/jetlink/status.json", "/dev/shm/jetlink/modeld.json", "/dev/shm/jetlink/server.json", "/dev/shm/jetlink/starts.json",
                   "/dev/shm/jetlink-gadget", "/dev/shm/jetlink-net", "/dev/shm/jetlink-lender", "/dev/shm/jetlink-link")
TOLD = ("GitCommit", "GitBranch", "JetlinkMode", "JetlinkSpec", "JetlinkModel", "JetlinkProgress", "JetlinkChargePhone", "AdbEnabled", "AlwaysOnLateral",
        "IsOffroad", "UpdaterFastState", "LastUpdateException")
_making = threading.Lock()


def _age(path: Path) -> float:
  try:
    return time.time() - path.stat().st_mtime  # noqa: TID251
  except OSError:
    return float("inf")


def system(drive: drives.Drive) -> list[Item]:
  """The comma's own logs from around the drive, as they were at the first download within half an hour."""
  folder = places.made(drive.route) / "system"
  stamp = folder / ".held"
  with _making:
    if not 0 <= _age(stamp) < HELD:
      shutil.rmtree(folder, ignore_errors=True)
      folder.mkdir(parents=True)
      for name, path in drives.system_logs(drive):
        copy = folder / name
        try:
          copy.parent.mkdir(parents=True, exist_ok=True)
          if _age(path) > STILL:
            try:
              os.link(path, copy)
              continue
            except OSError:
              pass  # another disk
          shutil.copy2(path, copy)
        except OSError:
          continue
      stamp.touch()
  found = [Item.of(path.relative_to(folder).as_posix(), path) for path in sorted(folder.rglob("*")) if path.is_file() and path != stamp]
  return [item for item in found if item is not None]


def _port() -> str:
  """What the USB-C port and Jetlink's gadget say of themselves."""
  try:
    from jetlink.comma import root
    if not root.AGNOS:
      return ""
    asked = subprocess.run(["sudo", "-n", "bash", str(root.SCRIPT), "check"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8)
    return (asked.stdout + asked.stderr)[:8000]
  except Exception as error:
    return f"{type(error).__name__}: {error}"


def about(drive: drives.Drive) -> dict:
  told: dict = {"drive": drive.route, "minutes": len(drive.segments), "made": time.strftime("%Y-%m-%d %H:%M:%S")}
  try:
    from openpilot.common.params import Params
    params = Params()
    told["settings"] = {}
    for key in TOLD:
      try:
        value = params.get(key)
      except Exception:
        continue
      told["settings"][key] = value.decode(errors="replace") if isinstance(value, bytes) else value
  except Exception as error:
    told["settings"] = str(error)
  told["jetlink"] = {}
  for name in JETLINK_RECORDS:
    try:
      told["jetlink"][Path(name).name] = Path(name).read_text()[:8000]
    except OSError:
      continue
  told["jetlink"]["port"] = _port()
  try:
    from openpilot.starpilot.models.jetlink_status import read_status
    told["jetlink"]["says"] = read_status().text
  except Exception as error:
    told["jetlink"]["says"] = str(error)
  try:
    from openpilot.starpilot.navigation.offline_roads import OfflineState, TileStore
    told["map"] = {key: value for key, value in (OfflineState(TileStore().root).status() or {}).items() if key not in ("areas", "states", "position")}
  except Exception as error:
    told["map"] = str(error)
  return told


def trouble_report() -> str:
  """What went wrong lately, newest first: lane keep that was refused, the comma's screen, and the errors of programs."""
  from openpilot.common.hardware.hw import Paths

  found = [json.dumps(entry, default=str) for entry in reversed(trouble.lines(400))]
  reports = sorted((path for path in (Path(Paths.log_root()) / "crash").glob("*.log") if not path.is_symlink()), reverse=True)[:12]
  for path in reports:
    try:
      found.append(f"{path.stem}\n{path.read_text(errors='replace')[-6000:]}")
    except OSError:
      continue
  try:
    from openpilot.common.version import get_build_metadata
    build = get_build_metadata().openpilot.git_commit
  except Exception as error:
    build = str(error)
  return cleaned.text(f"Made {time.strftime('%Y-%m-%d %H:%M:%S')}, version {build}\n\n" + ("\n\n".join(found) or "Nothing went wrong.") + "\n")


def _wanted(drive: drives.Drive) -> list[tuple[str, Path]]:
  """The most telling first."""
  logs = drives.system_logs(drive)
  order = ("jetlink/", "android_auto/", "crashes/", "3d_view/", "system/")
  logs.sort(key=lambda log: next((place for place, start in enumerate(order) if log[0].startswith(start)), len(order)))
  small = []
  for folder in reversed(drive.folders):
    small += [(f"{folder.name}/{name}", folder / name) for name in ("qlog.zst", "qlog.bz2", "qlog") if (folder / name).is_file()]
  return logs + small


def quick(drive: drives.Drive) -> Path:
  """Everything but the videos and the full logs, squeezed; what does not fit any more is named in it."""
  result = places.made(drive.route) / QUICK
  with _making:
    if 0 <= _age(result) < HELD and not drive.recording:
      return result
    result.parent.mkdir(parents=True, exist_ok=True)
    part, left_out = result.with_suffix(".part"), []
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
      for name, path in _wanted(drive):
        try:
          size = path.stat().st_size
          packed = path.suffix in (".zst", ".bz2")
          if archive.fp.tell() + (size if packed else size // 6) > QUICK_MOST or size > MOST_OF_ONE:
            left_out.append(name)
            continue
          archive.writestr(f"{drive.route}/{name}", cleaned.file(path), zipfile.ZIP_STORED if packed else None)
        except (OSError, ValueError, MemoryError):
          left_out.append(name)
      archive.writestr(f"{drive.route}/trouble_report.txt", trouble_report())
      archive.writestr(f"{drive.route}/about.json", cleaned.text(json.dumps({**about(drive), "left_out": left_out}, indent=1, default=str)))
    os.replace(part, result)
  return result
