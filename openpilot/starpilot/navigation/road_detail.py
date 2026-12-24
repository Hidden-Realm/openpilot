"""What the 3D view needs to know about mapped roads beyond their lines: names, one-way traffic, bridges, lights.

The map overlay draws lines and keeps only those (``road_tiles``). The same Mapbox tile also says which way
traffic goes, which road passes over which, and where traffic lights and crosswalks are. That is kept here, in
a second small file next to the first, so nothing is downloaded twice and the overlay's files stay as they are.

Pure functions only: no network and no process state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import struct
import zlib

import numpy as np

from openpilot.starpilot.navigation.road_tiles import (_CLASS_OF, _fields, _lines, _packed, EXTENT, MAX_DOWNLOAD_BYTES, MAX_STORED_BYTES,
                                                       TileFormatError)

# Road classes, the more important first. A link is a ramp.
CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary", "street", "street_limited", "service", "track",
           "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "crosswalk")
CROSSWALK = CLASSES.index("crosswalk")
FIRST_LINK = CLASSES.index("motorway_link")
LINKS = range(FIRST_LINK, CROSSWALK)
SPOTS = ("traffic_signals", "level_crossing", "roundabout", "mini_roundabout", "turning_circle", "turning_loop")
SIGNALS = SPOTS.index("traffic_signals")
ONE_WAY, BRIDGE, TUNNEL = 1, 2, 4
MAGIC = b"SPRD"
VERSION = 1
SUFFIX = ".rd"
_HEADER = struct.Struct("<4sBIII")  # magic, version, day it was downloaded, bytes unpacked, checksum
_COUNTS = struct.Struct("<IIII")  # lines, points, spots, bytes of names
_NAME_BYTES = 80


@dataclass
class Detail:
  """One tile. ``ends`` splits ``points`` (n, 2), in tile units, into lines; each line has a class, flags, a level and a name."""
  points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
  ends: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
  kinds: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
  flags: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
  levels: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
  names: list[str] = field(default_factory=list)
  spots: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int32))  # kind, x, y
  day: int = 0  # days since 1970 it was downloaded

  def lines(self):
    """(points, class, flags, level, name) of each line."""
    first = 0
    for number, last in enumerate(self.ends.tolist()):
      yield self.points[first:last], int(self.kinds[number]), int(self.flags[number]), int(self.levels[number]), self.names[number]
      first = last


def unpacked(data: bytes) -> bytes:
  if data[:2] != b"\x1f\x8b":
    return data
  inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
  try:
    data = inflater.decompress(data, 4 * MAX_DOWNLOAD_BYTES)
  except zlib.error as error:
    raise TileFormatError("corrupt gzip tile") from error
  if inflater.unconsumed_tail:
    raise TileFormatError("vector tile too large")
  return data


def _value(raw: bytes):
  """A tag's value: text, number or truth."""
  for number, wire, item in _fields(raw):
    if number == 1 and wire == 2:
      return bytes(item).decode("utf-8", "replace")
    if wire == 0:
      return bool(item) if number == 7 else (item >> 1) ^ -(item & 1) if number == 6 else item if item < 1 << 63 else item - (1 << 64)
    if number == 2 and wire == 5:
      return struct.unpack("<f", bytes(item))[0]
    if number == 3 and wire == 1:
      return struct.unpack("<d", bytes(item))[0]
  return None


def _points(geometry: list[int]) -> list[tuple[int, int]]:
  """Every point of a point feature."""
  found, x, y, i = [], 0, 0, 0
  while i < len(geometry):
    command, count = geometry[i] & 7, geometry[i] >> 3
    i += 1
    if command != 1 or i + 2 * count > len(geometry):
      raise TileFormatError("bad point geometry")
    for _ in range(count):
      x += (geometry[i] >> 1) ^ -(geometry[i] & 1)
      y += (geometry[i + 1] >> 1) ^ -(geometry[i + 1] & 1)
      i += 2
      found.append((x, y))
  return found


def _road_class(tags: dict) -> int | None:
  name = tags.get("class")
  if name in CLASSES[:CROSSWALK]:
    return CLASSES.index(name)
  return CROSSWALK if name in ("path", "pedestrian") and tags.get("type") in ("crossing", "crosswalk") else None


def read_tile(data: bytes) -> tuple[dict[int, list[np.ndarray]], Detail]:
  """A Mapbox Streets vector tile as the overlay's lines by class, just as ``decode_mvt_roads`` gives them, and the details."""
  drawn: dict[int, list[np.ndarray]] = {}
  points, ends, kinds, flags, levels, names, spots, total = [], [], [], [], [], [], [], 0
  for number, wire, layer in _fields(unpacked(data)):
    if number != 3 or wire != 2:
      continue
    name, keys, values, features, extent = "", [], [], [], EXTENT
    for lf, lw, value in _fields(bytes(layer)):
      if lf == 1 and lw == 2:
        name = bytes(value).decode("utf-8", "replace")
        if name != "road":
          break
      elif lf == 2 and lw == 2:
        features.append(value)
      elif lf == 3 and lw == 2:
        keys.append(bytes(value).decode("utf-8", "replace"))
      elif lf == 4 and lw == 2:
        values.append(_value(bytes(value)))
      elif lf == 5 and lw == 0:
        extent = value
    if name != "road" or extent <= 0:
      continue
    scale = EXTENT / extent
    for feature in features:
      packed, kind, geometry = [], 0, b""
      for ff, fw, value in _fields(bytes(feature)):
        if ff == 2 and fw == 2:
          packed = _packed(value)
        elif ff == 3 and fw == 0:
          kind = value
        elif ff == 4 and fw == 2:
          geometry = value
      tags = {keys[k]: values[v] for k, v in zip(packed[::2], packed[1::2], strict=False) if k < len(keys) and v < len(values)}
      if kind == 1:
        if tags.get("class") in SPOTS:
          spots += [(SPOTS.index(tags["class"]), round(x * scale), round(y * scale)) for x, y in _points(_packed(geometry))]
        continue
      if kind != 2:
        continue
      road, line_class = _CLASS_OF.get(tags.get("class")), _road_class(tags)
      if road is None and line_class is None:
        continue
      structure = tags.get("structure")
      for line in _lines(_packed(geometry)):
        shape = np.asarray(line, dtype=np.float64) * scale
        if road is not None:
          drawn.setdefault(road, []).append(shape)
        if line_class is not None:
          total += len(shape)
          points.append(shape)
          ends.append(total)
          kinds.append(line_class)
          flags.append(ONE_WAY * (tags.get("oneway") in ("true", True)) | BRIDGE * (structure == "bridge") | TUNNEL * (structure == "tunnel"))
          level = tags.get("layer")
          levels.append(int(np.clip(level, -9, 9)) if isinstance(level, (int, float)) else 0)
          names.append(str(tags.get("ref") or tags.get("name") or "")[:_NAME_BYTES])
  detail = Detail()
  if points:
    detail = Detail(np.rint(np.concatenate(points)).astype(np.int32), np.array(ends, np.int32), np.array(kinds, np.uint8),
                    np.array(flags, np.uint8), np.array(levels, np.int8), names)
  detail.spots = np.array(spots, np.int32).reshape(-1, 3)
  return drawn, detail


def encode(detail: Detail, day: int) -> bytes:
  steps = detail.points.copy()
  steps[1:] -= detail.points[:-1]
  names = "\n".join(name.replace("\n", " ") for name in detail.names).encode()
  body = b"".join((_COUNTS.pack(len(detail.ends), len(detail.points), len(detail.spots), len(names)), detail.ends.astype("<i4").tobytes(),
                   detail.kinds.tobytes(), detail.flags.tobytes(), detail.levels.tobytes(), steps.astype("<i4").tobytes(),
                   detail.spots.astype("<i4").tobytes(), names))
  return _HEADER.pack(MAGIC, VERSION, max(day, 0), len(body), zlib.crc32(body)) + zlib.compress(body, 6)


def downloaded(raw: bytes) -> int | None:
  """The day a stored tile was downloaded, or None when it is not one. Needs only its first bytes."""
  if len(raw) < _HEADER.size:
    return None
  magic, version, day, _, _ = _HEADER.unpack_from(raw)
  return day if magic == MAGIC and version == VERSION else None


HEADER_BYTES = _HEADER.size


def decode(raw: bytes) -> Detail:
  if (day := downloaded(raw)) is None or len(raw) > MAX_STORED_BYTES:
    raise TileFormatError("not a detail tile")
  _, _, _, size, checksum = _HEADER.unpack_from(raw)
  try:
    body = zlib.decompressobj().decompress(raw[_HEADER.size:], 32 * MAX_STORED_BYTES)
  except zlib.error as error:
    raise TileFormatError("corrupt detail tile") from error
  if len(body) != size or zlib.crc32(body) != checksum or size < _COUNTS.size:
    raise TileFormatError("damaged detail tile")
  lines, points, spots, names = _COUNTS.unpack_from(body)
  if _COUNTS.size + lines * 7 + points * 8 + spots * 12 + names != size:
    raise TileFormatError("bad detail tile")
  at = _COUNTS.size

  def take(kind: str, count: int) -> np.ndarray:
    nonlocal at
    found = np.frombuffer(body, kind, count, at)
    at += found.nbytes
    return found
  ends, kinds, flags, levels = take("<i4", lines), take("u1", lines), take("u1", lines), take("i1", lines)
  steps, marks = take("<i4", points * 2).reshape(-1, 2), take("<i4", spots * 3).reshape(-1, 3)
  texts = body[at:].decode("utf-8", "replace").split("\n") if lines else []
  if len(texts) != lines or lines and (ends[-1] != points or (np.diff(ends, prepend=0) < 2).any() or kinds.max() >= len(CLASSES)):
    raise TileFormatError("bad detail tile")
  return Detail(np.cumsum(steps, axis=0, dtype=np.int32), ends, kinds, flags, levels, texts, marks, day)
