"""Archives and joined videos that are made while they are sent, and still have a size and can be continued.

A phone gives up on a long download the moment its Wi-Fi hiccups, and starts from zero unless the server knows
the size beforehand and can begin anywhere. Everything here is only packed, never compressed again, so both are
simple: a zip whose layout is worked out from the files' sizes, and a video that comes out the same every time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
import threading
import time
import zlib

CHUNK = 1 << 20
BIG = 0xFFFFFFFF
OLDEST = 315619200  # zip knows no time before 1980
_UTF8 = 0x800
_kept: dict[tuple[str, int, int], int] = {}
_keeping = threading.Lock()


@dataclass(frozen=True)
class Item:
  name: str  # in the archive
  path: Path
  size: int
  changed: float

  @classmethod
  def of(cls, name: str, path: Path) -> Item | None:
    try:
      info = path.stat()
    except OSError:
      return None  # deleted meanwhile to make room
    return cls(name, path, info.st_size, info.st_mtime)


def _read(item: Item, begin: int = 0) -> Iterator[bytes]:
  """``size`` bytes whatever happens to the file: one that is gone or shorter now is filled up, so the rest stays right."""
  left = item.size - begin
  try:
    with open(item.path, "rb") as handle:
      handle.seek(begin)
      while left > 0 and (data := handle.read(min(CHUNK, left))):
        left -= len(data)
        yield data
  except OSError:
    pass
  while left > 0:
    data = bytes(min(CHUNK, left))
    left -= len(data)
    yield data


def checksum(item: Item) -> int:
  key = (str(item.path), item.size, int(item.changed * 1e6))
  with _keeping:
    if key in _kept:
      return _kept[key]
  value = 0
  for data in _read(item):
    value = zlib.crc32(data, value)
  with _keeping:
    if len(_kept) > 20_000:
      _kept.clear()
    _kept[key] = value
  return value


class Archive:
  """A zip of files as they are."""

  def __init__(self, items: list[Item]):
    self.items = items
    self._names = [item.name.encode() for item in items]
    self._starts, at = [], 0
    for item, name in zip(items, self._names, strict=True):
      self._starts.append(at)
      at += 30 + len(name) + item.size
    self._directory_at = at
    self._directory_size = sum(46 + len(name) + (12 if start >= BIG else 0) for name, start in zip(self._names, self._starts, strict=True))
    self._wide = at >= BIG or self._directory_size >= BIG or len(items) >= 0xFFFF
    self.size = at + self._directory_size + (76 if self._wide else 0) + 22
    if any(item.size >= BIG for item in items):
      raise ValueError("a single file of 4 GB cannot be packed")
    self.tag = hashlib.sha256(repr([(item.name, item.size, int(item.changed * 1e6)) for item in items]).encode()).hexdigest()[:32]

  @staticmethod
  def _when(changed: float) -> tuple[int, int]:
    day = time.localtime(max(changed, OLDEST))
    return day.tm_hour << 11 | day.tm_min << 5 | day.tm_sec // 2, (day.tm_year - 1980) << 9 | day.tm_mon << 5 | day.tm_mday

  def _head(self, number: int) -> bytes:
    item, name = self.items[number], self._names[number]
    return struct.pack("<4s5H3L2H", b"PK\x03\x04", 20, _UTF8, 0, *self._when(item.changed), checksum(item), item.size, item.size, len(name), 0) + name

  def _directory(self) -> bytes:
    parts = []
    for item, name, start in zip(self.items, self._names, self._starts, strict=True):
      far = start >= BIG
      extra = struct.pack("<2HQ", 1, 8, start) if far else b""
      parts.append(struct.pack("<4s6H3L5H2L", b"PK\x01\x02", 45 if far else 20, 45 if far else 20, _UTF8, 0, *self._when(item.changed), checksum(item),
                               item.size, item.size, len(name), len(extra), 0, 0, 0, 0, BIG if far else start) + name + extra)
    count = len(self.items)
    if self._wide:
      parts.append(struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, count, count, self._directory_size, self._directory_at))
      parts.append(struct.pack("<4sLQL", b"PK\x06\x07", 0, self._directory_at + self._directory_size, 1))
    parts.append(struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, min(count, 0xFFFF), min(count, 0xFFFF), min(self._directory_size, BIG),
                             min(self._directory_at, BIG), 0))
    return b"".join(parts)

  def read(self, begin: int = 0) -> Iterator[bytes]:
    """The archive from ``begin`` to its end."""
    for number, (item, start) in enumerate(zip(self.items, self._starts, strict=True)):
      body = start + 30 + len(self._names[number])
      if begin >= body + item.size:
        continue
      if begin < body:
        yield self._head(number)[max(begin - start, 0):]
      yield from _read(item, max(begin - body, 0))
    yield self._directory()[max(begin - self._directory_at, 0):]


class Same:
  """Something that a program writes, the same bytes every time: its size is found by running it once, and a later part
  by running it again and passing over what the phone already has."""

  def __init__(self, tag: str, run: Callable[[], Iterator[bytes]]):
    self.tag, self._run = tag, run
    self.size = 0

  def measure(self) -> int:
    self.size = sum(len(data) for data in self._run())
    return self.size

  def read(self, begin: int = 0) -> Iterator[bytes]:
    left, over = self.size - begin, begin
    for data in self._run():
      if over >= len(data):
        over -= len(data)
        continue
      piece = data[over:][:left]
      over, left = 0, left - len(piece)
      yield piece
      if left <= 0:
        return
    if left > 0:
      raise OSError("it came out shorter this time")
