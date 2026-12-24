"""A larger detector on the comma's own graphics chip, for when a chestnut or Jetlink runs the driving model instead.

Neither of those can take a second model: a chestnut belongs to the driving process, and Jetlink's link
carries only the driving model. But then the chip that normally drives has two thirds of its time free.
This is off unless the driver switches it on, runs in a process of its own at the lowest graphics
priority, and is killed the moment the driving model needs the chip back.

Run as a module it is that process: pictures in on a socket, boxes out.
"""

from __future__ import annotations

import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import time

import numpy as np

SHAPE = (320, 800)
WANTED = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14)  # box, objectness and the scores of detector.KINDS
READY = b"READY"
START_SECONDS = 240.0  # building it for the chip takes a minute or so the first time
ANSWER_SECONDS = 1.0
LEAST_PRIORITY = "15"


def _take(sock: socket.socket, size: int, seconds: float | None = None) -> bytes:
  held = bytearray()
  deadline = None if seconds is None else time.monotonic() + seconds
  while len(held) < size:
    if deadline is not None and not select.select([sock], [], [], max(deadline - time.monotonic(), 0))[0]:
      raise TimeoutError("The graphics chip did not answer in time")
    part = sock.recv(min(size - len(held), 1 << 20))
    if not part:
      raise EOFError("The graphics detector stopped")
    held += part
  return bytes(held)


class YoloGpu:
  """Starts the process and talks to it. ``ready`` turns true once it can be used."""
  LEAST = 0.30
  SHAPE = SHAPE
  name = "graphics chip"

  def __init__(self, path: Path | None = None, command: list[str] | None = None):
    from openpilot.starpilot.system.starport.drive_view.sense.detector import ASSETS, anchors
    ours, theirs = socket.socketpair()
    self._socket = ours
    self._process = subprocess.Popen(command or [sys.executable, "-m", __name__, str(theirs.fileno()), str(path or ASSETS / "yolox_s.onnx")],
                                     pass_fds=(theirs.fileno(),), stdin=subprocess.DEVNULL)
    theirs.close()
    self._started = time.monotonic()
    self._grid = anchors(SHAPE)
    self._full = np.zeros((len(self._grid[0]), 85), np.float32)
    self.ready = False

  def poll(self) -> bool:
    """Whether it can be used now. Raises when it never will."""
    if not self.ready:
      if self._process.poll() is not None:
        raise RuntimeError("The graphics detector could not start")
      if select.select([self._socket], [], [], 0)[0]:
        self.ready = _take(self._socket, len(READY), 1.0) == READY
      elif time.monotonic() - self._started > START_SECONDS:
        raise TimeoutError("The graphics detector took too long to start")
    return self.ready

  def look(self, y: np.ndarray, uv: np.ndarray, far: tuple[float, float], twice: bool = False):
    from openpilot.starpilot.system.starport.drive_view.sense.detector import layout, looked, read_boxes, shrink
    height, width = y.shape
    parts = layout(width, height, far, SHAPE, twice)
    self._socket.sendall(shrink(y, uv, parts, SHAPE).tobytes())
    count = len(self._grid[0])
    output = np.frombuffer(_take(self._socket, count * len(WANTED) * 4, ANSWER_SECONDS), np.float32).reshape(count, len(WANTED))
    self._full[:, WANTED] = output
    return read_boxes(self._full, self._grid, parts, self.LEAST), looked(parts)

  def close(self) -> None:
    self._process.kill()  # at once: the driving model may be waiting for the chip
    self._process.wait()
    self._socket.close()


def serve(sock: socket.socket, path: str) -> None:
  from openpilot.common.hardware import AGNOS
  if AGNOS:
    # The same toolkit and options StarPilot builds its driving models with, but behind everything else on the chip.
    os.environ.update(DEV="QCOM", IMAGE="1", FLOAT16="1", NOLOCALS="1", JIT_BATCH_SIZE="0", OPENPILOT_HACKS="1", QCOM_PRIORITY=LEAST_PRIORITY)
    from openpilot.starpilot.models.runtime_bridge.runtime import prepare_compiler
    prepare_compiler()
  from tinygrad import Tensor, TinyJit
  from tinygrad.nn.onnx import OnnxRunner
  network = OnnxRunner(path)
  entry = next(iter(network.graph_inputs))

  @TinyJit
  def run(picture):
    output = next(iter(network({entry: picture.permute(2, 0, 1).unsqueeze(0).float()}).values()))
    return output[0][:, list(WANTED)].float().realize()

  blank = np.full((*SHAPE, 3), 114, np.uint8)
  for _ in range(3):
    if not np.isfinite(run(Tensor(blank)).numpy()).all():
      raise RuntimeError("The graphics detector gives no numbers")
  sock.sendall(READY)
  while True:
    picture = np.frombuffer(_take(sock, blank.nbytes), np.uint8).reshape(blank.shape)
    sock.sendall(run(Tensor(picture)).numpy().astype(np.float32).tobytes())


if __name__ == "__main__":
  try:
    serve(socket.socket(fileno=int(sys.argv[1])), sys.argv[2])
  except (EOFError, BrokenPipeError, ConnectionResetError):
    pass
