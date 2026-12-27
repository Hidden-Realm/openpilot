"""OpenStreetMap's roads with their lane counts, for the 3D view.

Mapbox does not say how many lanes a road has. OpenStreetMap does, and the state maps that the app downloads for
speed limits (``maps/operation_owner``) are made from it: every road's shape, class, direction and lanes. Two uses:

  * the lane count of a road drawn from Mapbox, looked up by place and direction;
  * the roads themselves where there is no Mapbox tile, so a downloaded state has roads everywhere.

The files come in cells of a quarter degree, 64 to an archive of two by two degrees. Where no downloaded state covers
the car, navtilesd gets the one archive around it from the same server, over LTE too. A cell is made ready, small and
quick to read, when the car comes near it; the reader's process only reads ready ones.

Under ``maps/roads``:
  osm/<lat>/<lon>/<cell>     archives fetched here, unpacked; a downloaded state stays where it is and is read there
  osm/ready/<y>_<x>.ln       cells made ready
  states.json                the states chosen in the app, whose Mapbox roads navtilesd gets too
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tarfile
import tempfile
import threading
import time
import zlib

import numpy as np

from openpilot.starpilot.navigation.road_detail import CLASSES, FIRST_LINK, ONE_WAY, Detail
from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, EXTENT, TileFormatError, TileKey, lat_lon, meters_per_tile

CELLS = 4  # to a degree
GROUP = 2  # degrees
ARCHIVE_URL = "https://map-data.pfeifer.dev/offline/{lat}/{lon}.tar.gz"
MOST_ARCHIVE = 200 * 1024 * 1024
MOST_ARCHIVE_CELLULAR = 80 * 1024 * 1024
MOST_CELL = 73 << 20  # what mapd accepts
FETCHED_MOST = 600 * 1024 * 1024  # of archives fetched here
READY_MOST = 120 * 1024 * 1024
MIN_FREE = 1024 ** 3
KEPT = 4  # cells in memory
DAY = 24 * 3600
OLD = 120 * DAY
AGAIN, AGAIN_NONE = 600.0, 7 * DAY  # s until a failed archive is asked for again; until one that does not exist is
AHEAD = 9000.0  # m around the car for which cells are kept ready
MAGIC, VERSION = b"SPLN", 1
_HEADER = struct.Struct("<4sBII")
_COUNTS = struct.Struct("<III")  # roads, points, bytes of names
_PLACES = 1e7
_NAME = re.compile(r"offline/(-?\d{1,3})/(-?\d{1,3})/(-?\d+\.\d{6})_(-?\d+\.\d{6})_(-?\d+\.\d{6})_(-?\d+\.\d{6})\Z")
# mapd's classes as ours; the order is that of HighwayClass in mapd_repo/cereal/offline/offline.capnp.
KINDS = tuple(CLASSES.index(name) for name in (
  "street", "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
  "tertiary", "tertiary_link", "street", "street", "street"))
_schema = None


class Names:
  """The roads' names, kept as they are stored: as texts they would take several times the memory of the roads."""

  def __init__(self, names: Iterable[str] | bytes):
    self.raw = names if isinstance(names, bytes) else "\n".join(name.replace("\n", " ") for name in names).encode()
    self._ends = np.concatenate((np.flatnonzero(np.frombuffer(self.raw, np.uint8) == 10), [len(self.raw)])).astype(np.int32)

  def __len__(self) -> int:
    return len(self._ends)

  def __getitem__(self, number: int) -> str:
    if not 0 <= number < len(self._ends):
      raise IndexError(number)
    return self.raw[self._ends[number - 1] + 1 if number else 0:self._ends[number]].decode("utf-8", "replace")


@dataclass
class Cell:
  """One quarter degree of roads. ``spots`` (n, 2) is latitude and longitude in steps of 1e-7 degrees; ``ends`` splits it into
  roads. A city's cell has half a million points, so only what is asked for is made into anything larger."""
  spots: np.ndarray
  ends: np.ndarray
  ids: np.ndarray
  lanes: np.ndarray  # of the whole road, both directions; 0 when nobody has counted them
  kinds: np.ndarray
  flags: np.ndarray
  names: Names

  def __post_init__(self):
    self.starts = np.concatenate(([0], self.ends[:-1])).astype(np.int32) if len(self.ends) else np.zeros(0, np.int32)
    empty = np.zeros((0, 2), np.int32)
    self._low = np.minimum.reduceat(self.spots, self.starts) if len(self.ends) else empty
    self._high = np.maximum.reduceat(self.spots, self.starts) if len(self.ends) else empty

  @property
  def places(self) -> np.ndarray:
    return self.spots / _PLACES

  def near(self, low: tuple[float, float], high: tuple[float, float]) -> np.ndarray:
    """The roads that may touch a piece of the world, given by its corners' latitude and longitude."""
    first, last = np.floor(np.array(low) * _PLACES), np.ceil(np.array(high) * _PLACES)
    return np.flatnonzero((self._low <= last).all(axis=1) & (self._high >= first).all(axis=1))

  def world(self, roads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of these roads in tiles of DATA_ZOOM, and which of ``roads`` each belongs to."""
    counts = self.ends[roads] - self.starts[roads]
    owner = np.repeat(np.arange(len(roads)), counts)
    first = np.concatenate(([0], np.cumsum(counts)[:-1])) if len(roads) else np.zeros(0, int)
    places = self.spots[np.arange(len(owner)) - first[owner] + self.starts[roads][owner]] / _PLACES
    n = float(1 << DATA_ZOOM)
    sine = np.sin(np.radians(places[:, 0]))
    return np.stack(((places[:, 1] + 180) / 360 * n, (0.5 - np.log((1 + sine) / (1 - sine)) / (4 * math.pi)) * n), axis=1), owner


def cell_of(latitude: float, longitude: float) -> tuple[int, int]:
  return math.floor(latitude * CELLS), math.floor(longitude * CELLS)


def group_of(cell: tuple[int, int]) -> tuple[int, int]:
  size = GROUP * CELLS
  return cell[0] // size * GROUP, cell[1] // size * GROUP


def cell_path(cell: tuple[int, int]) -> str:
  lat, lon = group_of(cell)
  y, x = cell
  return f"{lat}/{lon}/{y / CELLS:.6f}_{x / CELLS:.6f}_{(y + 1) / CELLS:.6f}_{(x + 1) / CELLS:.6f}"


def cells_near(latitude: float, longitude: float, reach: float) -> list[tuple[int, int]]:
  """Cells within ``reach`` meters, the one of the place itself first."""
  high = reach / 111_320.0
  wide = high / max(math.cos(math.radians(latitude)), 0.05)
  (y0, x0), (y1, x1) = cell_of(latitude - high, longitude - wide), cell_of(latitude + high, longitude + wide)
  here = cell_of(latitude, longitude)
  return sorted(((y, x) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)), key=lambda cell: (cell != here, cell))


# ---------------------------------------------------------------- mapd's files and ours

def read_mapd(data: bytes) -> Cell:
  """A cell as mapd's generator writes it."""
  global _schema
  import capnp
  if _schema is None:
    capnp.remove_import_hook()
    _schema = capnp.load(str(Path(__file__).with_name("state_roads.capnp")))
  # Plain arrays: as lists of tuples a city's points would take a hundred megabytes for a moment.
  places, ends, ids, lanes, kinds, flags, names = array("d"), [], [], [], [], [], []
  try:
    for way in _schema.Offline.from_bytes_packed(data, traversal_limit_in_words=1 << 27).ways:
      nodes = way.nodes
      if len(nodes) < 2 or way.highwayClass >= len(KINDS):
        continue
      for node in nodes:
        places.append(node.latitude)
        places.append(node.longitude)
      ends.append(len(places) // 2)
      ids.append(way.id)
      lanes.append(min(way.lanes, 16))
      kinds.append(KINDS[way.highwayClass])
      flags.append(ONE_WAY * way.oneWay)
      names.append((way.ref or way.name)[:80])
  except Exception as error:  # pycapnp raises its own kinds
    raise TileFormatError("not a state map cell") from error
  where = np.frombuffer(places, float).reshape(-1, 2) if places else np.zeros((0, 2))
  if not np.isfinite(where).all() or len(where) and (abs(where[:, 0]).max() > 85 or abs(where[:, 1]).max() > 181):
    raise TileFormatError("a road outside the world")
  spots = np.rint(where * _PLACES).astype(np.int32)
  return Cell(spots, np.array(ends, np.int32), np.array(ids, np.int64), np.array(lanes, np.uint8), np.array(kinds, np.uint8),
              np.array(flags, np.uint8), Names(names))


def encode(cell: Cell) -> bytes:
  steps = np.diff(cell.spots, axis=0, prepend=np.zeros((1, 2), np.int32))
  names = cell.names.raw
  body = b"".join((_COUNTS.pack(len(cell.ends), len(steps), len(names)), cell.ends.astype("<i4").tobytes(), cell.ids.astype("<i8").tobytes(),
                   cell.lanes.tobytes(), cell.kinds.tobytes(), cell.flags.tobytes(), steps.T.astype("<i4").tobytes(), names))
  return _HEADER.pack(MAGIC, VERSION, len(body), zlib.crc32(body)) + zlib.compress(body, 3)


def decode(raw: bytes) -> Cell:
  if len(raw) < _HEADER.size:
    raise TileFormatError("not a road cell")
  magic, version, size, checksum = _HEADER.unpack_from(raw)
  if magic != MAGIC or version != VERSION:
    raise TileFormatError("not a road cell")
  try:
    body = zlib.decompressobj().decompress(raw[_HEADER.size:], 256 << 20)
  except zlib.error as error:
    raise TileFormatError("corrupt road cell") from error
  if len(body) != size or zlib.crc32(body) != checksum:
    raise TileFormatError("damaged road cell")
  count, points, letters = _COUNTS.unpack_from(body)
  if _COUNTS.size + count * 15 + points * 8 + letters != size:
    raise TileFormatError("bad road cell")
  at = _COUNTS.size

  def take(kind, number):
    nonlocal at
    found = np.frombuffer(body, kind, number, at)
    at += found.nbytes
    return found
  ends, ids, lanes, kinds, flags = take("<i4", count), take("<i8", count), take("u1", count), take("u1", count), take("u1", count)
  steps = take("<i4", points * 2).reshape(2, -1).T
  names = Names(body[at:])
  if count and (len(names) != count or ends[-1] != points):
    raise TileFormatError("bad road cell")
  # Copies, so that the unpacked file itself is let go of.
  return Cell(np.cumsum(steps, axis=0, dtype=np.int32), ends.copy(), ids.copy(), lanes.copy(), kinds.copy(), flags.copy(), names)


# ---------------------------------------------------------------- the reader's side

def tile_detail(cells: list[Cell], key: TileKey) -> Detail:
  """The roads of one map tile, as if it had come from Mapbox. It has no driveways, crosswalks or traffic lights."""
  low, lines, seen = np.array((key.x, key.y), float), [], set()
  for cell in cells:
    if not len(cell.ends):
      continue
    (north, west), (south, east) = lat_lon(key.x, key.y), lat_lon(key.x + 1, key.y + 1)
    near = cell.near((south, west), (north, east))
    world, owner = cell.world(near)
    for number, line in zip(near.tolist(), np.split(world - low, np.flatnonzero(np.diff(owner)) + 1), strict=False):
      if int(cell.ids[number]) in seen or line.min(axis=0).max() >= 1 or line.max(axis=0).min() <= 0:
        continue  # a road over the edge of a cell is in both
      seen.add(int(cell.ids[number]))
      lines.append((line * EXTENT, int(cell.kinds[number]), int(cell.flags[number]), cell.names[number]))
  if not lines:
    return Detail()
  return Detail(np.rint(np.concatenate([line[0] for line in lines])).astype(np.int32), np.cumsum([len(line[0]) for line in lines]).astype(np.int32),
                np.array([line[1] for line in lines], np.uint8), np.array([line[2] for line in lines], np.uint8), _levels(lines),
                [line[3] for line in lines])


def _levels(lines) -> np.ndarray:
  """Which roads are bridges. The files do not say, but two roads that cross and share no point there do not meet.
  The one on the bridge is the shorter piece: a road is cut into pieces where a bridge begins and ends."""
  levels = np.zeros(len(lines), np.int8)
  starts = np.concatenate([line[0][:-1] for line in lines])
  steps = np.concatenate([np.diff(line[0], axis=0) for line in lines])
  owner = np.repeat(np.arange(len(lines)), [len(line[0]) - 1 for line in lines])
  long = np.array([np.hypot(*np.diff(line[0], axis=0).T).sum() for line in lines])
  kinds = np.array([line[1] for line in lines])
  major = np.flatnonzero(((kinds <= CLASSES.index("tertiary")) | (kinds >= FIRST_LINK))[owner])
  low, high = np.minimum(starts, starts + steps), np.maximum(starts, starts + steps)
  for part in np.array_split(major, max(len(major) // 256, 1)):
    near = (low[part, None] <= high[None]).all(axis=2) & (high[part, None] >= low[None]).all(axis=2) & (owner[part, None] != owner[None])
    a, b = np.nonzero(near)
    a = part[a]
    across = steps[a, 0] * steps[b, 1] - steps[a, 1] * steps[b, 0]
    apart = starts[b] - starts[a]
    with np.errstate(divide="ignore", invalid="ignore"):
      s = (apart[:, 0] * steps[b, 1] - apart[:, 1] * steps[b, 0]) / across
      t = (apart[:, 0] * steps[a, 1] - apart[:, 1] * steps[a, 0]) / across
    crossing = (abs(across) > 1e-6) & (s > 1e-3) & (s < 1 - 1e-3) & (t > 1e-3) & (t < 1 - 1e-3)
    for one, two in {(int(owner[i]), int(owner[j])) for i, j in zip(a[crossing], b[crossing], strict=True)}:
      levels[one if long[one] < long[two] else two] = 1
  return levels


class StateRoads:
  """Reads ready cells. Those the car is near are kept in memory, never more than the four that meet in a corner."""

  def __init__(self, root: Path, clock=time.monotonic):
    self.ready, self.clock = Path(root) / "osm/ready", clock
    self._cells: dict[tuple[int, int], tuple[float, Cell | None]] = {}

  def _cell(self, cell: tuple[int, int]) -> Cell | None:
    until, found = self._cells.pop(cell, (-math.inf, None))
    if found is not None:
      self._cells[cell] = until, found  # the newest
    if found is not None or self.clock() < until:
      return found
    try:
      found = decode((self.ready / f"{cell[0]}_{cell[1]}.ln").read_bytes())
    except (OSError, TileFormatError):
      found = None
    while len(self._cells) >= KEPT:
      del self._cells[next(iter(self._cells))]
    self._cells[cell] = self.clock() + 5.0, found
    return found

  def tile(self, key: TileKey) -> Detail | None:
    """A tile of roads, or None while a cell that it lies in is not ready."""
    corners = {cell_of(*lat_lon(key.x + dx, key.y + dy)) for dx in (0.0, 1.0) for dy in (0.0, 1.0)}
    cells = [self._cell(cell) for cell in corners]
    return tile_detail(cells, key) if all(cell is not None for cell in cells) else None

  def counted(self, latitude: float, longitude: float, reach: float):
    """Pieces of road whose lanes somebody has counted: start and end in tiles, lanes, class, one-way. None without any."""
    parts, seen = [], set()
    x, y = _world(latitude, longitude)
    size = reach / meters_per_tile(latitude)
    for where in cells_near(latitude, longitude, reach):
      cell = self._cell(where)
      if cell is None or not len(cell.ends):
        continue
      lat_reach, lon_reach = reach * 1.2 / 111_320, reach * 1.2 / 111_320 / max(math.cos(math.radians(latitude)), 0.05)
      near = cell.near((latitude - lat_reach, longitude - lon_reach), (latitude + lat_reach, longitude + lon_reach))
      near = near[(cell.lanes[near] > 0) & ~np.isin(cell.ids[near], list(seen))]
      if not len(near):
        continue
      world, owner = cell.world(near)
      inside = (abs(world - (x, y)) < size * 1.2).all(axis=1)
      # A long straight piece may pass through with both its ends outside.
      low, high = np.minimum(world[:-1], world[1:]), np.maximum(world[:-1], world[1:])
      take = (inside[:-1] | inside[1:] | ((low < (x + size, y + size)) & (high > (x - size, y - size))).all(axis=1)) & (owner[:-1] == owner[1:])
      if not take.any():
        continue
      road = near[owner[:-1][take]]
      seen.update(cell.ids[np.unique(road)].tolist())
      parts.append((world[:-1][take], world[1:][take], cell.lanes[road].astype(int), cell.kinds[road].astype(int), cell.flags[road] & ONE_WAY > 0))
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True)) if parts else None


def _world(latitude: float, longitude: float) -> tuple[float, float]:
  from openpilot.starpilot.navigation.road_tiles import world_xy
  return world_xy(latitude, longitude)


# ---------------------------------------------------------------- navtilesd's side

class StateRoadsKeeper:
  """Keeps the cells around the car ready, one small step at a time, and gets the archive when no download covers them."""

  def __init__(self, root: Path, offline: Path | None = None, session=None, clock=time.monotonic, wall=time.time):  # noqa: TID251 - file ages
    self.root, self.offline, self.clock, self.wall = Path(root) / "osm", offline, clock, wall
    self.session = session
    self.ready = self.root / "ready"
    self._thread: threading.Thread | None = None
    self._retry: dict[tuple[int, int], float] = {}
    self._bad: dict[Path, float] = {}
    self._trimmed = -math.inf
    self.fetching: tuple[int, int] | None = None
    self.received = 0
    self.failure: str | None = None

  # Where a cell comes from

  def downloaded(self) -> Path | None:
    """The state maps chosen in the app."""
    if self.offline is None:
      return None
    try:
      generation = json.loads((self.offline / "current.json").read_text())["generation"]
    except (OSError, ValueError, KeyError, TypeError):
      return None
    return self.offline / "generations" / generation if isinstance(generation, str) and re.fullmatch(r"[0-9a-f]{64}", generation) else None

  def source(self, cell: tuple[int, int]) -> Path | None:
    for base in (self.downloaded(), self.root):
      if base is not None and (path := base / cell_path(cell)).is_file():
        return path
    return None

  def _is_ready(self, cell: tuple[int, int], source: Path | None) -> bool:
    try:
      made = (self.ready / f"{cell[0]}_{cell[1]}.ln").stat().st_mtime
      return source is None or made >= source.stat().st_mtime
    except OSError:
      return False

  def step(self, position: tuple[float, float] | None, network: str, *, wanted: bool, onroad: bool = False) -> bool:
    """Make one cell ready, or start one download. True when there may be more to do at once."""
    if position is None or not wanted or not (abs(position[0]) < 84 and abs(position[1]) <= 180):
      return False
    now = self.clock()
    for cell in cells_near(*position, AHEAD if onroad else AHEAD * 3):
      source = self.source(cell)
      if self._is_ready(cell, source):
        if network == "wifi" and not onroad and source is not None and self.root in source.parents and self._old(group_of(cell)):
          self._fetch(group_of(cell), network)
        continue
      if source is None:
        self._fetch(group_of(cell), network)
        continue
      if now < self._bad.get(source, -math.inf):
        continue
      if not self._convert(cell, source):
        self._bad[source] = now + AGAIN
      return True
    if now - self._trimmed > 3600:
      self._trimmed = now
      self._trim(position)
    return False

  def _convert(self, cell: tuple[int, int], source: Path) -> bool:
    try:
      if source.stat().st_size > MOST_CELL or shutil.disk_usage(_existing(self.root)).free < MIN_FREE:
        return False
      _write(self.ready / f"{cell[0]}_{cell[1]}.ln", encode(read_mapd(source.read_bytes())))
      return True
    except (OSError, TileFormatError, ValueError):
      return False

  # Archives

  def _marker(self, group: tuple[int, int]) -> Path:
    return self.root / f"{group[0]}/{group[1]}/.complete"

  def _old(self, group: tuple[int, int]) -> bool:
    try:
      return self.wall() - self._marker(group).stat().st_mtime > OLD
    except OSError:
      return False

  def _fetch(self, group: tuple[int, int], network: str) -> None:
    now = self.clock()
    if network == "offline" or now < self._retry.get(group, -math.inf) or self._thread is not None and self._thread.is_alive():
      return
    if self._marker(group).exists() and not self._old(group):
      return  # the archive has no roads there: water
    self._retry[group] = now + AGAIN
    try:
      if shutil.disk_usage(_existing(self.root)).free < MIN_FREE + MOST_ARCHIVE:
        return
    except OSError:
      return
    self.fetching, self.received = group, 0
    self._thread = threading.Thread(target=self._work, args=(group, MOST_ARCHIVE_CELLULAR if network == "cellular" else MOST_ARCHIVE), daemon=True)
    self._thread.start()

  def _work(self, group: tuple[int, int], most: int) -> None:
    try:
      self.failure = self._get(group, most)
    except Exception as error:  # a broken archive or connection; asked for again later
      self.failure = type(error).__name__
    finally:
      self.fetching = None

  def _get(self, group: tuple[int, int], most: int) -> str | None:
    if self.session is None:
      import requests
      self.session = requests.Session()
    self.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=self.root, prefix=".fetch-") as folder:
      packed = Path(folder) / "archive"
      with self.session.get(ARCHIVE_URL.format(lat=group[0], lon=group[1]), stream=True, timeout=(6.0, 30.0), allow_redirects=False) as response:
        if response.status_code == 404:
          self._retry[group] = self.clock() + AGAIN_NONE
          return "none"
        if response.status_code != 200:
          return f"server {response.status_code}"
        if int(response.headers.get("Content-Length") or 0) > most:
          self._retry[group] = self.clock() + 6 * AGAIN
          return "too large"
        with packed.open("wb") as handle:
          for chunk in response.iter_content(1 << 16):
            self.received += len(chunk)
            if self.received > most:
              return "too large"
            handle.write(chunk)
      self._unpack(packed, group)
    return None

  def _unpack(self, packed: Path, group: tuple[int, int]) -> None:
    """Only files that belong into this archive, under names made here."""
    total = 0
    with tarfile.open(packed, "r|gz") as archive:
      for member in archive:
        match = _NAME.fullmatch(member.name.removeprefix("./"))
        if match is None or not member.isreg():
          continue
        cell = cell_of(float(match[3]) + 1e-6, float(match[4]) + 1e-6)
        if group_of(cell) != group or not 0 < member.size <= MOST_CELL:
          continue
        total += member.size
        if total > 4 * MOST_ARCHIVE:
          raise TileFormatError("archive too large")
        source = archive.extractfile(member)
        if source is not None:
          _write(self.root / cell_path(cell), source.read(MOST_CELL + 1))
    if not total:
      raise TileFormatError("empty archive")
    _write(self._marker(group), b"1")

  def _trim(self, position: tuple[float, float]) -> None:
    """Fetched archives and ready cells the car has been away from longest go first."""
    here = set(cells_near(*position, AHEAD * 3))
    groups = {}
    for marker in self.root.glob("*/*/.complete"):
      files = list(marker.parent.iterdir())
      size = sum(file.stat().st_size for file in files)
      used = max((ready.stat().st_mtime for ready in self.ready.glob("*.ln") if self._group_name(ready) == marker.parent.parts[-2:]), default=0.0)
      groups[marker.parent] = max(marker.stat().st_mtime, used), size
    total = sum(size for _, size in groups.values())
    for folder, (_, size) in sorted(groups.items(), key=lambda item: item[1][0]):
      if total <= FETCHED_MOST:
        break
      if folder.parts[-2:] not in {tuple(map(str, group_of(cell))) for cell in here}:
        shutil.rmtree(folder, ignore_errors=True)
        total -= size
    ready = sorted(((file.stat().st_mtime, file.stat().st_size, file) for file in self.ready.glob("*.ln")), key=lambda row: row[0])
    total = sum(size for _, size, _ in ready)
    names = {f"{y}_{x}.ln" for y, x in here}
    for _, size, file in ready:
      if total <= READY_MOST:
        break
      if file.name not in names:
        file.unlink(missing_ok=True)
        total -= size

  @staticmethod
  def _group_name(ready: Path) -> tuple[str, str]:
    y, x = ready.stem.split("_")
    lat, lon = group_of((int(y), int(x)))
    return str(lat), str(lon)

  def status(self) -> dict:
    return {"fetching": list(self.fetching) if self.fetching else None, "received": self.received, "failure": self.failure}


def _existing(path: Path) -> Path:
  while not path.exists() and path != path.parent:
    path = path.parent
  return path


def _write(path: Path, data: bytes) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
  try:
    with os.fdopen(fd, "wb") as handle:
      handle.write(data)
    os.replace(temp, path)
  except BaseException:
    Path(temp).unlink(missing_ok=True)
    raise


# ---------------------------------------------------------------- states chosen in the app

_FILES = {"us_state": "us_states_bounding_boxes.json", "nation": "nation_bounding_boxes.json"}


def state_bounds(token: str, repo: Path) -> tuple[str, list[float]] | None:
  """A region's name and its own bounds (south, west, north, east); the archives cover far more."""
  group, _, key = token.partition(".")
  if group not in _FILES:
    return None
  for folder in (repo / "mapd_repo/settings", repo / "mapd_repo"):
    try:
      row = json.loads((folder / _FILES[group]).read_text())[key]
      box = row["bounding_box"]
      return str(row["full_name"]), [float(box[name]) for name in ("min_lat", "min_lon", "max_lat", "max_lon")]
    except (OSError, ValueError, KeyError, TypeError):
      continue
  return None


def tiles_across(bounds: list[float]) -> tuple[int, int, int, int]:
  """First and last x, first and last y of the tiles in these bounds."""
  (x0, y0), (x1, y1) = _world(bounds[2], bounds[1]), _world(bounds[0], bounds[3])
  return int(x0), int(x1), int(y0), int(y1)


def tile_count(bounds: list[float]) -> int:
  x0, x1, y0, y1 = tiles_across(bounds)
  return (x1 - x0 + 1) * (y1 - y0 + 1)
