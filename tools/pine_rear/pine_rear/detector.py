"""Finds vehicles in the rear camera's pictures with PINE's larger network, on whatever graphics card there is.

It is the network that the comma's own graphics chip runs, and its weights are those in ``pine/sense/assets``. Here it sees more of the picture at
once, as much as the card has time for: on the card that also runs Jetlink's driving model, that model comes first. So this program asks
Windows to serve it after everything else, the sizes are tried out at the start, and ``Patience`` lets it rest when the comma says that the
driving model has become slower.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from openpilot.starpilot.pine.sense.detector import ASSETS, Found, Looked, anchors, layout, looked, read_boxes, shrink
from openpilot.starpilot.pine.sense.throttle import Throttle
from pine_rear.graphics import Card, cards

SHAPES = ((640, 1280), (480, 960), (320, 800))  # rows and columns the network looks at, the best first
SPARE = 0.013  # s one look may take on the card that Jetlink uses too: two thirds of a picture's time are left for everything else
ALONE_SPARE = 0.030  # s on a card of its own
SLOW_SPARE = 0.2  # s the smallest may take, on a processor without a graphics card
MODEL = Path(__file__).with_name("detector.onnx")
LEAST, VEHICLE = 0.30, 0.40
TRIES = 12
BELOW_NORMAL = 1  # D3DKMT_SCHEDULINGPRIORITYCLASS_BELOW_NORMAL


def any_size(source: Path = ASSETS / "yolox_s.onnx", target: Path = MODEL) -> Path:
  """The same network for pictures of any size. Its weights never cared; only the file says one. Made when the program is built."""
  import onnx
  model = onnx.load(str(source))
  for value, names in ((model.graph.input[0], {2: "rows", 3: "columns"}), (model.graph.output[0], {1: "cells"})):
    for place, name in names.items():
      value.type.tensor_type.shape.dim[place].Clear()
      value.type.tensor_type.shape.dim[place].dim_param = name
  del model.graph.value_info[:]
  onnx.save(model, str(target))
  return target


def last_in_line() -> None:
  """Asks Windows to let every other program's work on the graphics card go first."""
  if sys.platform != "win32":
    return
  import ctypes
  try:
    ask = ctypes.WinDLL("gdi32").D3DKMTSetProcessSchedulingPriorityClass
    ask.argtypes = (ctypes.c_void_p, ctypes.c_int)
    ask(ctypes.c_void_p(-1), BELOW_NORMAL)
  except (AttributeError, OSError):
    pass


@dataclass(frozen=True)
class Place:
  """Something the network can run on, and how long a look may take there."""
  provider: str
  name: str
  spare: float
  options: dict


def places(has: list[str], known: list[Card] | None) -> list[Place]:
  """Where to try, in this order. Jetlink's driving model is on the strongest card. A second one, in the processor of most laptops, has nothing to do:
  when that is fast enough, neither is in the other's way."""
  found = []
  if "DmlExecutionProvider" in has:
    for card in sorted(known or (), key=lambda card: card.memory):
      found.append(Place("DmlExecutionProvider", card.name, ALONE_SPARE, {"device_id": card.number}))
    if found:
      found[-1] = replace(found[-1], spare=SPARE)
    elif known is None:
      found.append(Place("DmlExecutionProvider", "graphics card", SPARE, {}))
  if "CUDAExecutionProvider" in has:
    found.append(Place("CUDAExecutionProvider", "graphics card", SPARE, {}))
  return [*found, Place("CPUExecutionProvider", "processor", SLOW_SPARE, {})]


class Yolo:
  """One look at a time: ``prepare`` in the thread that has the picture, ``answer`` in any."""

  def __init__(self, path: Path | None = None, shapes=SHAPES, runtime=None, known: tuple | None = None):
    if runtime is None:
      import onnxruntime as runtime
      runtime.set_default_logger_severity(3)
    self.path = path or (MODEL if MODEL.exists() else any_size())
    self.trouble = ""
    best = None
    for place in places(runtime.get_available_providers(), cards() if known is None else list(known)):
      on_processor = place.provider == "CPUExecutionProvider"
      if on_processor and best is not None and best[1] <= SLOW_SPARE:
        break
      try:
        for shape in shapes[-1:] if on_processor else shapes:
          session, took = self._try(runtime, place, shape)
          # The sizes get smaller, and the cards stronger: what was tried last is the fastest so far
          if best is None or took < best[1]:
            best = session, took, shape, place
          if took <= place.spare:
            break
      except Exception as error:  # a card that is too old, or full
        self.trouble = f"{place.name} is not used: {type(error).__name__}: {error}"[:300]
        continue
      if best is not None and best[1] <= best[3].spare:
        break
    if best is None:
      raise RuntimeError(self.trouble)
    self._session, self.took, self.shape, place = best
    self._entry = self._session.get_inputs()[0].name
    self._grid = anchors(self.shape)
    self.name = f"{place.name}, {self.shape[1]} x {self.shape[0]}"

  def _try(self, runtime, place: Place, shape: tuple[int, int]):
    options = runtime.SessionOptions()
    options.add_free_dimension_override_by_name("rows", shape[0])
    options.add_free_dimension_override_by_name("columns", shape[1])
    if place.provider == "DmlExecutionProvider":
      options.enable_mem_pattern = False
      options.execution_mode = runtime.ExecutionMode.ORT_SEQUENTIAL
    else:
      options.intra_op_num_threads = 4
    session = runtime.InferenceSession(str(self.path), options, providers=[(place.provider, place.options)])
    if session.get_providers()[0] != place.provider:
      raise RuntimeError("it is not to be had")
    blank = np.full((1, 3, *shape), 114, np.float32)
    entry = session.get_inputs()[0].name
    times = []
    for _ in range(TRIES if place.provider != "CPUExecutionProvider" else 3):
      began = time.perf_counter()
      answer = session.run(None, {entry: blank})[0]
      times.append(time.perf_counter() - began)
    if not np.isfinite(answer).all():
      raise RuntimeError("the network gives no numbers")
    return session, statistics.median(times[len(times) // 3:])

  def prepare(self, y: np.ndarray, uv: np.ndarray, far: tuple[float, float], twice: bool = False):
    parts = layout(y.shape[1], y.shape[0], far, self.shape, twice)
    return shrink(y, uv, parts, self.shape), parts

  def answer(self, job) -> tuple[list[Found], Looked]:
    picture, parts = job
    output = self._session.run(None, {self._entry: picture.transpose(2, 0, 1)[None].astype(np.float32)})[0]
    return read_boxes(output, self._grid, parts, LEAST, VEHICLE), looked(parts)


class Patience:
  """How long the detector waits between two looks, by how the driving model does on the same graphics card."""

  def __init__(self, clock=time.monotonic):
    self._clock = clock
    self._throttle = Throttle()
    self._looked = -1e9
    self._took: deque[float] = deque(maxlen=20)
    self.resting = False

  def look(self, took: float) -> None:
    self._looked = self._clock()
    self._took.append(took)

  def model(self, message: dict) -> None:
    """What the comma says about the driving model; only when it runs on this computer does it matter here."""
    now = self._clock()
    if message.get("big"):
      self._throttle.model(float(message.get("ms", 0.0)), float(message.get("drop", 0.0)), now, disturbing=now - self._looked < 0.5, remote=True)

  def wait(self) -> float | None:
    """Seconds until the next look, or None while it had better not look at all."""
    now = self._clock()
    self.resting = self._throttle.pause(now, 0.0) is None
    if not self.resting:
      return 0.0
    # Even then it looks a little: three times a second is enough to know who is there.
    return max(0.33 - (now - self._looked), 0.0)
