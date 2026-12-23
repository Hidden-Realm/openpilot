"""Plays a recorded drive's messages back in order, as the car screen would have received them."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

LOGS = ("rlog.zst", "rlog.bz2", "rlog")
USED = {"modelV2", "carState", "radarState", "deviceState", "extrinsicsCalibration", "narrowRoadCameraState", "slcVisionObservation", "carParams",
        "selfdriveState", "can", "narrowRoadEncodeIdx"}
QUIET = 1_500_000_000  # ns without a message after which a service counts as gone


def events(folder: Path) -> Iterator:
  """Every readable message of one segment, oldest first. A log cut short by losing power ends where it is damaged."""
  from openpilot.cereal import log
  path = next((folder / name for name in LOGS if (folder / name).is_file()), None)
  if path is None:
    raise FileNotFoundError(f"{folder.name} has no full log")
  raw = path.read_bytes()
  if path.suffix == ".zst":
    import zstandard
    raw = zstandard.ZstdDecompressor().decompressobj().decompress(raw)
  elif path.suffix == ".bz2":
    import bz2
    raw = bz2.decompress(raw)
  found = []
  try:
    for event in log.Event.read_multiple_bytes(raw, traversal_limit_in_words=2 ** 62):
      try:
        kind = event.which()
      except Exception:  # a message this version does not know
        continue
      if kind in USED:
        found.append((event.logMonoTime, kind, event))
  except Exception as error:
    if not found:
      raise ValueError(f"{path.name} cannot be read: {error}") from error
  found.sort(key=lambda item: item[0])
  yield from found


class _Known(dict):
  def __missing__(self, key):
    return False


class _Ages(dict):
  def __missing__(self, key):
    return 0


class Messages:
  """As much of a SubMaster as the 3D view uses."""

  def __init__(self):
    self.logMonoTime, self.recv_frame, self.recv_time = _Ages(), _Ages(), _Ages()
    self.seen, self.valid, self.updated = _Known(), _Known(), _Known()
    self.data: dict = {}
    self.now = 0

  @property
  def alive(self):
    return _Alive(self)

  def take(self, time_ns: int, kind: str, event) -> None:
    self.data[kind], self.logMonoTime[kind] = getattr(event, kind), time_ns
    self.recv_time[kind] = time_ns / 1e9
    self.recv_frame[kind] += 1
    self.seen[kind] = self.updated[kind] = True
    self.valid[kind] = bool(event.valid)

  def __getitem__(self, kind: str):
    return self.data[kind]


class _Alive:
  def __init__(self, messages: Messages):
    self._messages = messages

  def __getitem__(self, kind: str) -> bool:
    return self._messages.seen[kind] and self._messages.now - self._messages.logMonoTime[kind] < QUIET
