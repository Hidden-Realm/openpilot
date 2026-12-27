"""The 3D view's end of the camera reader: starts it, takes its newest report without waiting, stops it."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import socket
import subprocess
import sys

STALE = 1.5  # s
OLDEST = 5.0  # s
STARTS = 3  # in a row that did not last
START_AGAIN = 10.0  # s
LASTED = 60.0  # s after which a start was a good one
MESSAGE_BYTES = 1 << 17


def keep_roads(earlier: dict, later: dict) -> None:
  """A piece of the map is sent once: it may not get lost with a report that is passed over for a newer one."""
  before, after = earlier.get("map"), later.get("map")
  if before and after and "map" in before and "map" not in after and before.get("id") == after.get("id"):
    after["map"] = before["map"]
  before, after = earlier.get("route"), later.get("route")
  if before and after and "p" in before and "p" not in after and before.get("id") == after.get("id"):
    after["p"] = before["p"]


class CameraReader:
  def __init__(self, *, cameras: bool = True, larger: bool = False, roads: bool = True, report: Callable[[str], None] = print, start: Callable | None = None):
    self._options = ["--no-cameras"] * (not cameras) + ["--larger"] * larger + ["--no-map"] * (not roads)
    self._report = report
    self._start = start or self._launch
    self._socket: socket.socket | None = None
    self._process = None
    self._starts = 0
    self._began = 0.0
    self._again = -1e9
    self._latest: dict | None = None
    self._map = True  # what the reader was told last
    self._at = -1e9

  def _launch(self, theirs: socket.socket):
    command = [sys.executable, "-m", "openpilot.starpilot.pine.sense.worker", str(theirs.fileno())]
    # Two of the C library's heaps instead of one for each thread: what one frees another can use.
    return subprocess.Popen(command + self._options, pass_fds=(theirs.fileno(),), stdin=subprocess.DEVNULL, env={**os.environ, "MALLOC_ARENA_MAX": "2"})

  def read(self, now: float) -> dict | None:
    """A report that has not been read before, or None. ``at`` in it is when its picture was taken."""
    if self._process is None or self._process.poll() is not None:
      if self._process is not None:
        self._report(f"pine: camera reader stopped ({self._process.returncode})")
        self._starts = 0 if now - self._began > LASTED else self._starts
        self._stop()
        self._again = now + START_AGAIN
      if self._starts >= STARTS or now < self._again:
        return None
      self._starts += 1
      self._began, self._map = now, True
      try:
        self._socket, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        with theirs:
          self._process = self._start(theirs)
      except OSError as error:
        self._report(f"pine: no camera reader: {error}")
        self._stop()
        self._again = now + START_AGAIN
      return None
    newest = None
    for _ in range(16):
      try:
        raw = self._socket.recv(MESSAGE_BYTES)
      except (BlockingIOError, ConnectionResetError):
        break
      try:
        message = json.loads(raw)
      except ValueError:
        continue
      if "note" in message:
        self._report(f"pine: {message['note']}")
      else:
        if newest is not None:
          keep_roads(newest, message)
        newest = message
    if newest is not None:
      newest["at"] = now - min(max(float(newest.get("age", 0.0)), 0.0), OLDEST)
      self._latest, self._at = newest, now
    return newest

  def use_map(self, on: bool) -> None:
    """The driver's choice. The map is held ready either way, so that it is back at once."""
    if on == self._map or self._socket is None:
      return
    try:
      self._socket.send(json.dumps({"map": on}).encode())
      self._map = on
    except (BlockingIOError, ConnectionResetError, BrokenPipeError):
      pass  # said again with the next picture

  def alive(self, now: float) -> bool:
    return now - self._at < STALE

  def _stop(self) -> None:
    process, self._process = self._process, None
    if process is not None and process.poll() is None:
      process.kill()
      process.wait()
    if self._socket is not None:
      self._socket.close()
      self._socket = None

  close = _stop
