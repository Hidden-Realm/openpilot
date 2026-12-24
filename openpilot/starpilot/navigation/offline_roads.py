"""Road-line tiles on disk: the cache, saved drives, offline areas, and shared state.

Three tile directories, read in this order:
  saved/    tiles inside an offline area; kept until the area is deleted
  driven/   tiles near the car while "save as you drive" is on; trimmed at their own cap
  cache/    everything else the map has needed; trimmed least recently used first

A tile is ``<y>.rt``, the lines the map overlay draws, and beside it ``<y>.rd``, what the 3D view needs to know
about the same roads (``road_detail``). Both come from one download and are kept, moved and deleted together.

State files beside them:
  areas/<id>.json   Galaxy writes definitions; navtilesd updates refresh times under the shared lock
  settings.json     save-as-you-drive (Galaxy writes)
  states.json       states whose roads are kept (the map operation owner and Galaxy write, navtilesd dates them)
  osm/              OpenStreetMap's roads with lane counts, see state_roads.py
  status.json       download progress, sizes, network and usage (navtilesd writes)
  driven-days.json  on how many days each tile was driven through (navtilesd writes)
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from openpilot.starpilot.navigation.road_detail import HEADER_BYTES, SUFFIX, downloaded
from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, TileKey, meters_per_tile, tiles_in_radius

KINDS = ("saved", "driven", "cache")
CACHE_MAX_BYTES = 150 * 1024 * 1024
DRIVEN_MAX_BYTES = 600 * 1024 * 1024
SAVED_MAX_BYTES = 3 * 1024 ** 3
MIN_FREE_BYTES = 1024 ** 3                 # never fill /data for a map
AVERAGE_DOWNLOAD_BYTES = 38_000            # a z14 Mapbox Streets tile, all layers
AVERAGE_STORED_BYTES = 12_000              # the same tile reduced to road lines, and the details for the 3D view
AREA_MIN_RADIUS_KM, AREA_MAX_RADIUS_KM, AREA_DEFAULT_RADIUS_KM = 2.0, 200.0, 25.0
MAX_AREAS = 24
AREA_REFRESH_SECONDS = 120 * 24 * 3600
DAY = 24 * 3600
UNUSED_DAYS = 60                           # a tile nobody drove through for this long is deleted
UNUSED_DAYS_PER_VISIT, UNUSED_DAYS_MOST = 30, 720  # and this much later for every day it was driven through
STATUS_STALE_SECONDS = 20.0
FREE_TILES_PER_MONTH = 200_000             # Mapbox Vector Tiles API free tier
MAX_AREA_TILES = int(FREE_TILES_PER_MONTH * 0.99)  # bound planning memory as well as a month's downloads
MAX_STATES = 60
_ID = re.compile(r"[0-9a-f]{32}\Z")
_TOKEN = re.compile(r"[a-z_]{2,16}\.[A-Za-z0-9_-]{1,64}\Z")


def roads_root() -> Path:
  if os.path.isdir("/data/media/0"):
    from openpilot.starpilot.maps.storage import STORAGE_ANCHOR, offline_root
    return offline_root(STORAGE_ANCHOR).parent / "roads"
  from openpilot.starpilot.storage import starpilot_storage_root
  return starpilot_storage_root() / "maps/roads"


def _wall() -> float:
  return time.time()  # noqa: TID251 - persisted timestamps must survive reboots


def write_json(path: Path, value: Any) -> None:
  _mkdir_durable(path.parent)
  fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
  try:
    with os.fdopen(fd, "w") as handle:
      json.dump(value, handle, separators=(",", ":"), allow_nan=False)
      handle.flush()
      os.fsync(handle.fileno())
    os.replace(temp, path)
    _sync_directory(path.parent)
  except BaseException:
    Path(temp).unlink(missing_ok=True)
    raise


def _mkdir_durable(path: Path) -> None:
  missing = []
  ancestor = path
  while not ancestor.exists():
    missing.append(ancestor)
    ancestor = ancestor.parent
  path.mkdir(parents=True, exist_ok=True)
  for created in reversed(missing):
    _sync_directory(created.parent)


def _sync_directory(path: Path) -> None:
  fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
  try:
    os.fsync(fd)
  finally:
    os.close(fd)


def read_json(path: Path, limit: int = 1 << 20) -> Any:
  try:
    with path.open("rb") as handle:
      raw = handle.read(limit + 1)
    return None if len(raw) > limit else json.loads(raw)
  except (OSError, ValueError):
    return None


# ---------------------------------------------------------------- tiles

def _existing_ancestor(path: Path) -> Path:
  while not path.exists() and path != path.parent:
    path = path.parent
  return path


class TileStore:
  def __init__(self, root: Path | None = None, min_free_bytes: int = MIN_FREE_BYTES):
    self.root = Path(root) if root is not None else roads_root()
    self.min_free_bytes = min_free_bytes
    self._pending_sync: dict[Path, tuple[Path, ...]] = {}

  def path(self, kind: str, key: TileKey) -> Path:
    assert kind in KINDS
    return self.root / kind / key.path()

  def _complete_sync(self, path: Path) -> bool:
    pending = self._pending_sync.get(path)
    if pending is None:
      return True
    try:
      for directory in pending:
        _sync_directory(directory)
    except OSError:
      return False
    self._pending_sync.pop(path, None)
    return True

  def find(self, key: TileKey) -> Path | None:
    for kind in KINDS:
      path = self.path(kind, key)
      try:
        if path.is_file() and path.stat().st_size > 0 and self._complete_sync(path):
          return path
      except OSError:
        continue
    return None

  def read(self, key: TileKey) -> bytes | None:
    path = self.find(key)
    if path is None:
      return None
    try:
      return path.read_bytes()
    except OSError:
      return None

  # Details, beside the lines

  def read_detail(self, key: TileKey) -> bytes | None:
    for kind in KINDS:
      try:
        return self.path(kind, key).with_suffix(SUFFIX).read_bytes()
      except OSError:
        continue
    return None

  def detail_day(self, key: TileKey) -> int | None:
    """The day a tile was downloaded with its details, or None when it has none."""
    for kind in KINDS:
      try:
        with self.path(kind, key).with_suffix(SUFFIX).open("rb") as handle:
          return downloaded(handle.read(HEADER_BYTES))
      except OSError:
        continue
    return None

  def write_detail(self, kind: str, key: TileKey, data: bytes) -> bool:
    """Written before the tile itself, which decides whether there is one. Losing this in a power cut only costs a download."""
    path = self.path(kind, key).with_suffix(SUFFIX)
    try:
      if not data or not self.has_space(len(data)):
        return False
      _mkdir_durable(path.parent)
      fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".tile-")
      with os.fdopen(fd, "wb") as handle:
        handle.write(data)
      os.replace(temp, path)
    except OSError:
      return False
    return True

  def _follow(self, source: Path, target: Path | None) -> None:
    """A tile was moved or deleted: its details go along."""
    try:
      if target is None:
        source.with_suffix(SUFFIX).unlink(missing_ok=True)
      elif source.with_suffix(SUFFIX).exists():
        os.replace(source.with_suffix(SUFFIX), target.with_suffix(SUFFIX))
    except OSError:
      pass

  def has(self, kind: str, key: TileKey) -> bool:
    path = self.path(kind, key)
    try:
      return path.is_file() and path.stat().st_size > 0 and self._complete_sync(path)
    except OSError:
      return False

  def age(self, kind: str, key: TileKey) -> float | None:
    try:
      path = self.path(kind, key)
      if not self._complete_sync(path):
        return None
      info = path.stat()
      return max(0.0, _wall() - info.st_mtime) if info.st_size > 0 else None
    except OSError:
      return None

  def write(self, kind: str, key: TileKey, data: bytes) -> bool:
    path = self.path(kind, key)
    temp = None
    try:
      if not data or not self.has_space(len(data)):
        return False
      _mkdir_durable(path.parent)
      fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".tile-")
      with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
      os.replace(temp, path)
      self._pending_sync[path] = (path.parent,)
      if not self._complete_sync(path):
        return False
    except OSError:
      if temp is not None:
        try:
          Path(temp).unlink(missing_ok=True)
        except OSError:
          pass
      return False
    if kind != "cache":
      self.path("cache", key).unlink(missing_ok=True)
      self._follow(self.path("cache", key), None)
    return True

  def has_space(self, size: int = 0) -> bool:
    return shutil.disk_usage(_existing_ancestor(self.root)).free >= self.min_free_bytes + size

  def promote(self, kind: str, key: TileKey) -> bool:
    """Move a tile already on disk into a longer-lived directory without downloading it."""
    target = self.path(kind, key)
    if self.has(kind, key):
      return True
    for source_kind in KINDS[KINDS.index(kind) + 1:]:
      source = self.path(source_kind, key)
      if self.has(source_kind, key):
        try:
          _mkdir_durable(target.parent)
          os.replace(source, target)
          self._follow(source, target)
          self._pending_sync[target] = (target.parent, source.parent)
          return self._complete_sync(target)
        except OSError:
          return False
    return False

  def touch(self, key: TileKey) -> None:
    path = self.find(key)
    if path is not None and path.parent.parent.parent.name in ("cache", "driven"):
      for one in (path, path.with_suffix(SUFFIX)):
        try:
          os.utime(one, None)
        except OSError:
          pass

  def size(self, kind: str) -> int:
    total = 0
    for directory, _, names in os.walk(self.root / kind):
      for name in names:
        try:
          total += os.stat(os.path.join(directory, name)).st_size
        except OSError:
          pass
    return total

  def trim(self, kind: str, max_bytes: int, days: dict[TileKey, int] | None = None) -> int:
    """Delete tiles nobody has driven through for a long time, then the least useful until the directory is
    90% of its cap; returns its size. ``days`` says on how many days each was driven through: roads driven often
    are kept much longer than ones driven once."""
    days, now = days or {}, _wall()
    entries: dict[Path, list] = {}  # last used, visits, bytes, files
    for directory, _, names in os.walk(self.root / kind):
      for name in names:
        full = Path(directory) / name
        try:
          info = full.stat()
        except OSError:
          continue
        entry = entries.setdefault(full.with_suffix(""), [0.0, 0, 0, []])
        entry[0], entry[2] = max(entry[0], info.st_mtime), entry[2] + info.st_size
        entry[3].append(full)
    total = 0
    order = []
    for path, entry in entries.items():
      total += entry[2]
      if days:
        try:
          entry[1] = days.get(TileKey(int(path.parts[-3]), int(path.parts[-2]), int(path.name)), 0)
        except (ValueError, IndexError):
          pass
      worth = min(UNUSED_DAYS + UNUSED_DAYS_PER_VISIT * entry[1], UNUSED_DAYS_MOST) * DAY
      order.append((entry[0] + worth, entry[2], entry[3]))
    full = total > max_bytes
    for until, size, files in sorted(order, key=lambda row: row[0]):
      if until > now and not (full and total > max_bytes * 0.9):
        break
      try:
        for path in files:
          path.unlink()
        total -= size
      except OSError:
        pass
    return total

  def clear(self, kind: str) -> None:
    shutil.rmtree(self.root / kind, ignore_errors=True)

  def demote_saved(self, keys: set[TileKey]) -> None:
    """An area was deleted: its tiles become ordinary cache, trimmed like any other."""
    for key in keys:
      source = self.path("saved", key)
      if source.is_file():
        target = self.path("cache", key)
        try:
          _mkdir_durable(target.parent)
          os.replace(source, target)
          self._follow(source, target)
        except OSError:
          source.unlink(missing_ok=True)
          self._follow(source, None)


class DrivenDays:
  """On how many days each tile was driven through. A road used every day stays; one from a trip long ago goes."""
  MOST = 20_000

  def __init__(self, root: Path, clock=_wall):
    self.path, self.clock = Path(root) / "driven-days.json", clock
    self._days: dict[TileKey, list[int]] = {}  # days, and the last of them
    self._dirty = False
    value = read_json(self.path, 1 << 22)
    for name, row in (value.items() if isinstance(value, dict) else ()):
      try:
        z, x, y = (int(part) for part in name.split("/"))
        self._days[TileKey(z, x, y)] = [int(row[0]), int(row[1])]
      except (ValueError, TypeError, IndexError, KeyError):
        continue

  def visit(self, key: TileKey) -> bool:
    """Count today for a tile; True the first time today."""
    today = int(self.clock() // DAY)
    row = self._days.setdefault(key, [0, 0])
    if row[1] == today:
      return False
    row[0], row[1] = row[0] + 1, today
    self._dirty = True
    return True

  def counts(self) -> dict[TileKey, int]:
    return {key: row[0] for key, row in self._days.items()}

  def flush(self) -> None:
    if not self._dirty:
      return
    if len(self._days) > self.MOST:
      self._days = dict(sorted(self._days.items(), key=lambda item: item[1][1])[-self.MOST:])
    try:
      write_json(self.path, {f"{key.z}/{key.x}/{key.y}": row for key, row in self._days.items()})
      self._dirty = False
    except OSError:
      pass


# ---------------------------------------------------------------- areas and settings

def validate_area(value: Any) -> dict:
  if not isinstance(value, dict):
    raise ValueError("Invalid offline area")
  try:
    latitude, longitude = float(value["latitude"]), float(value["longitude"])
    radius = float(value["radiusKm"])
  except (KeyError, TypeError, ValueError):
    raise ValueError("Invalid offline area") from None
  name = value.get("name", "")
  if (not math.isfinite(latitude) or not -84 <= latitude <= 84 or not math.isfinite(longitude) or
      not -180 <= longitude <= 180 or not math.isfinite(radius) or
      not AREA_MIN_RADIUS_KM <= radius <= AREA_MAX_RADIUS_KM or not isinstance(name, str) or len(name) > 80):
    raise ValueError("Choose a place and a radius between 2 and 200 km")
  if estimate(latitude, longitude, radius)["tiles"] > MAX_AREA_TILES:
    raise ValueError("Choose a smaller offline area")
  area = {"latitude": round(latitude, 6), "longitude": round(longitude, 6), "radiusKm": round(radius, 1),
          "name": " ".join(name.split()) or f"{latitude:.3f}, {longitude:.3f}"}
  for key in ("id", "created", "refreshed"):
    if key in value:
      area[key] = value[key]
  return area


def area_tiles(area: dict) -> list[TileKey]:
  return tiles_in_radius(area["latitude"], area["longitude"], area["radiusKm"] * 1000.0, DATA_ZOOM)


def estimate(latitude: float, longitude: float, radius_km: float) -> dict:
  """Tile count and sizes without listing the tiles (the area is a circle of tiles)."""
  side_km = meters_per_tile(latitude) / 1000.0
  tiles = max(1, round(math.pi * (radius_km / side_km + 0.5) ** 2))
  return {"tiles": tiles, "downloadBytes": tiles * AVERAGE_DOWNLOAD_BYTES, "storedBytes": tiles * AVERAGE_STORED_BYTES}


class OfflineState:
  def __init__(self, root: Path | None = None):
    self.root = Path(root) if root is not None else roads_root()

  @contextmanager
  def _exclusive(self):
    _mkdir_durable(self.root)
    with (self.root / ".areas.lock").open("a") as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      yield

  @property
  def areas_dir(self) -> Path:
    return self.root / "areas"

  def areas(self) -> list[dict]:
    result = []
    try:
      names = sorted(os.listdir(self.areas_dir))
    except OSError:
      return result
    for name in names[:MAX_AREAS * 2]:
      if not name.endswith(".json") or not _ID.fullmatch(name[:-5]):
        continue
      try:
        area = validate_area(read_json(self.areas_dir / name, 4096))
      except ValueError:
        continue
      area["id"] = name[:-5]
      result.append(area)
    return sorted(result, key=lambda area: area.get("created", 0))

  def add_area(self, value: Any) -> dict:
    area = validate_area(value)
    with self._exclusive():
      areas = self.areas()
      if len(areas) >= MAX_AREAS:
        raise ValueError(f"Up to {MAX_AREAS} offline areas can be saved")
      if sum(estimate(row["latitude"], row["longitude"], row["radiusKm"])["tiles"] for row in [*areas, area]) > MAX_AREA_TILES:
        raise ValueError("Choose a smaller area or delete an existing area")
      area.update(id=uuid.uuid4().hex, created=_wall(), refreshed=0)
      write_json(self.areas_dir / f"{area['id']}.json", area)
    return area

  def delete_area(self, area_id: str) -> None:
    if not isinstance(area_id, str) or not _ID.fullmatch(area_id):
      raise ValueError("Unknown offline area")
    with self._exclusive():
      (self.areas_dir / f"{area_id}.json").unlink(missing_ok=True)

  def mark_refreshed(self, area: dict, when: float | None = None) -> None:
    path = self.areas_dir / f"{area['id']}.json"
    with self._exclusive():
      if path.is_file():
        write_json(path, {**{k: v for k, v in area.items() if k != "id"}, "refreshed": _wall() if when is None else when})

  # States chosen for the speed limit maps: their Mapbox roads are downloaded with them

  def states(self) -> list[dict]:
    value = read_json(self.root / "states.json", 1 << 16)
    found = []
    for row in value if isinstance(value, list) else ():
      try:
        token, bounds = row["token"], [float(edge) for edge in row["bounds"]]
        if (isinstance(token, str) and _TOKEN.fullmatch(token) and len(bounds) == 4 and all(map(math.isfinite, bounds)) and
            -84 <= bounds[0] < bounds[2] <= 84 and -180 <= bounds[1] < bounds[3] <= 180):
          refreshed = row.get("refreshed", 0)
          found.append({"token": token, "name": str(row.get("name") or token)[:80], "bounds": bounds,
                        "refreshed": refreshed if type(refreshed) in (int, float) and math.isfinite(refreshed) else 0})
      except (KeyError, TypeError, ValueError):
        continue
    return found[:MAX_STATES]

  def add_state(self, token: str, name: str, bounds: list[float]) -> None:
    with self._exclusive():
      states = [row for row in self.states() if row["token"] != token]
      if len(states) < MAX_STATES and _TOKEN.fullmatch(token):
        write_json(self.root / "states.json", [*states, {"token": token, "name": name, "bounds": bounds, "refreshed": 0}])

  def delete_state(self, token: Any) -> None:
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
      raise ValueError("Unknown state")
    with self._exclusive():
      write_json(self.root / "states.json", [row for row in self.states() if row["token"] != token])

  def mark_state(self, token: str, when: float) -> None:
    with self._exclusive():
      write_json(self.root / "states.json", [{**row, "refreshed": when} if row["token"] == token else row for row in self.states()])

  def settings(self) -> dict:
    value = read_json(self.root / "settings.json", 4096)
    save_driven = value.get("saveDriven") if isinstance(value, dict) else None
    return {"saveDriven": save_driven if type(save_driven) is bool else True}

  def set_settings(self, patch: Any) -> dict:
    if not isinstance(patch, dict) or not patch or set(patch) - {"saveDriven"} or type(patch.get("saveDriven")) is not bool:
      raise ValueError("Invalid offline map setting")
    value = {**self.settings(), **patch}
    write_json(self.root / "settings.json", value)
    return value

  def status(self) -> dict | None:
    value = read_json(self.root / "status.json", 1 << 18)
    return value if isinstance(value, dict) else None

  def write_status(self, value: dict) -> None:
    write_json(self.root / "status.json", value)


# ---------------------------------------------------------------- Mapbox usage

class Usage:
  """Tile requests made this calendar month, persisted so restarts don't reset the count."""

  def __init__(self, root: Path, clock=_wall):
    self.path = Path(root) / "usage.json"
    self.clock = clock
    value = read_json(self.path, 4096)
    self.month = value.get("month") if isinstance(value, dict) else None
    self.tiles = value.get("tiles", 0) if isinstance(value, dict) and type(value.get("tiles")) is int else 0
    self._dirty = 0

  def _current(self) -> str:
    return time.strftime("%Y-%m", time.gmtime(self.clock()))

  def add(self, count: int = 1) -> None:
    month = self._current()
    if month != self.month:
      self.month, self.tiles = month, 0
    self.tiles += count
    self._dirty += count
    if self._dirty >= 25:
      self.flush()

  def snapshot(self) -> dict:
    if self._current() != self.month:
      return {"month": self._current(), "tiles": 0, "freeTiles": FREE_TILES_PER_MONTH}
    return {"month": self.month, "tiles": self.tiles, "freeTiles": FREE_TILES_PER_MONTH}

  def flush(self) -> None:
    if self._dirty:
      try:
        write_json(self.path, {"month": self.month, "tiles": self.tiles})
        self._dirty = 0
      except OSError:
        pass
