"""Finds vehicles, people and traffic lights in one camera picture with YOLOX (Apache 2.0, see assets/README.md).

Oncoming cars are a few points wide until a second before they pass, so the narrow camera's picture goes in
twice: all of it, and below that a strip around the horizon at twice the size. Both cost one run of the network.

``YoloCpu`` is the small model on one processor core through OpenCV, as StarPilot's sign reader runs its
own. ``gpu.py`` runs a larger one on the comma's graphics chip, only while a chestnut or Jetlink drives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).with_name("assets")
KINDS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "light"}
COLUMNS = np.array(tuple(KINDS))
NAMES = tuple(KINDS.values())
IS_VEHICLE = np.array([name in ("car", "bus", "truck") for name in NAMES])
STRIDES = (8, 16, 32)
OVERLAP = 0.5


@dataclass(frozen=True)
class Found:
  kind: str
  sure: float
  left: float
  top: float
  right: float
  bottom: float
  track: int = 0  # what it was followed as, when it was not found but carried on (flow.py)


@dataclass(frozen=True)
class Looked:
  """Which part of the picture was looked at, and how closely."""
  rows: tuple[int, int]
  grain: float  # picture points in one of the detector's
  strip: tuple[float, float, float, float, float] | None = None  # left, top, right and bottom of the part seen larger, and its grain


@dataclass(frozen=True)
class Part:
  """A piece of the picture and where it goes in the network's: left, top, width and height of both."""
  source: tuple[int, int, int, int]
  target: tuple[int, int, int, int]

  @property
  def grain(self) -> float:
    return self.source[2] / self.target[2]


def layout(width: int, height: int, far: tuple[float, float], shape: tuple[int, int], twice: bool) -> list[Part]:
  """What to look at: around the horizon, without the sky and the hood. ``far`` is where the road vanishes; even numbers, as video wants."""
  strip = shape[0] // 4 if twice else 0
  tall = min(int(round(width * (shape[0] - strip) / shape[1])) // 2 * 2, height)
  top = int(np.clip(far[1] - (0.42 if twice else 0.47) * tall, 0, height - tall)) // 2 * 2
  parts = [Part((0, top, width, tall), (0, 0, shape[1], shape[0] - strip))]
  if twice:
    wide = width // 4 * 2
    low = int(round(wide * strip / shape[1])) // 2 * 2
    left, over = int(np.clip(far[0] - wide / 2, 0, width - wide)) // 2 * 2, int(np.clip(far[1] - 0.45 * low, 0, height - low)) // 2 * 2
    parts.append(Part((left, over, wide, low), (0, shape[0] - strip, shape[1], strip)))
  return parts


def _smaller(picture: np.ndarray, columns: int, rows: int) -> np.ndarray:
  """By a whole number first, which is several times faster than by any other, and then the little that is left."""
  tall, wide = picture.shape[:2]
  times = min(wide // columns, tall // rows)
  if times > 1:
    picture = cv2.resize(picture[:tall // times * times, :wide // times * times], (wide // times, tall // times), interpolation=cv2.INTER_AREA)
  left = picture.shape[1] / columns
  return cv2.resize(picture, (columns, rows), interpolation=cv2.INTER_AREA if left > 1.2 else cv2.INTER_LINEAR)


def shrink(y: np.ndarray, uv: np.ndarray, parts: list[Part], shape: tuple[int, int]) -> np.ndarray:
  """Those parts of a video frame as one small BGR picture. Shrinking before converting is several times cheaper."""
  small_y, small_uv = np.empty(shape, np.uint8), np.empty((shape[0] // 2, shape[1] // 2, 2), np.uint8)
  for part in parts:
    (x, top, wide, tall), (_, at, columns, rows) = part.source, part.target
    small_y[at:at + rows] = _smaller(y[top:top + tall, x:x + wide], columns, rows)
    small_uv[at // 2:(at + rows) // 2] = _smaller(uv[top // 2:(top + tall) // 2, x // 2:(x + wide) // 2], columns // 2, rows // 2)
  return cv2.cvtColorTwoPlane(small_y, small_uv, cv2.COLOR_YUV2BGR_NV12)


def looked(parts: list[Part]) -> Looked:
  (_, top, _, tall) = parts[0].source
  strip = None
  if len(parts) > 1:
    x, over, wide, low = parts[1].source
    strip = float(x), float(over), float(x + wide), float(over + low), parts[1].grain
  return Looked((top, top + tall), parts[0].grain, strip)


def anchors(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
  cells, scales = [], []
  for stride in STRIDES:
    rows, columns = np.mgrid[:shape[0] // stride, :shape[1] // stride]
    cells.append(np.stack((columns, rows), axis=-1).reshape(-1, 2))
    scales.append(np.full((len(cells[-1]), 1), stride))
  return np.concatenate(cells).astype(np.float32), np.concatenate(scales).astype(np.float32)


def read_boxes(output: np.ndarray, grid, parts: list[Part], least: float, vehicle: float = 0.0) -> list[Found]:
  """The network's raw numbers as boxes in the full picture, the best of each overlapping group. ``least`` is how sure it must be,
  and ``vehicle`` how sure of a vehicle: there are many, and a wrong one is worse than one that is found a moment later."""
  cells, scales = grid
  output = np.asarray(output, np.float32).reshape(len(cells), -1)
  kinds = output[:, 5:] if output.shape[1] == 5 + len(NAMES) else output[:, 5 + COLUMNS]  # trained for these kinds alone, or all of COCO's
  score = kinds * output[:, 4:5]
  kind = score.argmax(axis=1)
  best = score[np.arange(len(score)), kind]
  keep = np.flatnonzero(best > least)
  if not len(keep) or not np.isfinite(output[keep]).all():
    return []
  center = (output[keep, :2] + cells[keep]) * scales[keep]
  size = np.exp(np.minimum(output[keep, 2:4], 8.0)) * scales[keep]
  first, last, kind, best = center - size / 2, center + size / 2, kind[keep], best[keep]
  if len(parts) > 1:
    first, last, kind, best = _join(first, last, kind, best, center[:, 1], parts)
  else:
    first, last = _full(first, parts[0]), _full(last, parts[0])
  sure = np.flatnonzero(~IS_VEHICLE[kind] | (best > vehicle))
  first, last, kind, best = first[sure], last[sure], kind[sure], best[sure]
  # A pickup is found as a car and as a truck: one box per place, whatever it is called. Lights and people stay apart.
  group = np.array([{"light": 1, "person": 2, "bicycle": 2}.get(NAMES[k], 0) for k in kind], np.int64)
  found = []
  for number in np.unique(group):
    index = np.flatnonzero(group == number)
    boxes = np.concatenate((first[index], last[index] - first[index]), axis=1)
    for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), best[index].tolist(), least * 0.5, OVERLAP), np.int64).ravel():
      x, y, w, h = (float(value) for value in boxes[i])
      found.append(Found(NAMES[kind[index[i]]], float(best[index[i]]), x, y, x + w, y + h))
  return found


def _full(point: np.ndarray, part: Part) -> np.ndarray:
  """Points of the network's picture in the full one."""
  (x, top, wide, tall), (left, at, columns, rows) = part.source, part.target
  return (point - np.array((left, at), np.float32)) * np.array((wide / columns, tall / rows), np.float32) + np.array((x, top), np.float32)


def _join(first, last, kind, best, middle, parts: list[Part]):
  """Boxes of both parts in one list. What the strip shows whole is better known from it; what it cuts off, from the other part."""
  _, start, columns, tall = parts[1].target
  strip = middle >= start
  whole = (first[:, 0] > 1) & (last[:, 0] < columns - 1) & (first[:, 1] > start + 1) & (last[:, 1] < start + tall - 1)
  upper, lower = np.flatnonzero(~strip), np.flatnonzero(strip & whole)
  first = np.concatenate((_full(first[upper], parts[0]), _full(first[lower], parts[1])))
  last = np.concatenate((_full(last[upper], parts[0]), _full(last[lower], parts[1])))
  kind, best = np.concatenate((kind[upper], kind[lower])), np.concatenate((best[upper], best[lower]))
  if len(upper) and len(lower):
    a, b = slice(0, len(upper)), slice(len(upper), None)
    both = (np.minimum(last[a, None], last[None, b]) - np.maximum(first[a, None], first[None, b])).clip(0).prod(axis=2)
    area = (last - first).prod(axis=1)
    twice = both / (area[a, None] + area[None, b] - both) > 0.35
    small = (last[a, 1] - first[a, 1]) < 16 * parts[0].grain
    best = best.copy()
    best[a] *= np.where(small & twice.any(axis=1), 0.6, 1.0)
  return first, last, kind, best


class YoloCpu:
  SHAPE = (256, 640)
  LEAST, VEHICLE = 0.30, 0.46
  name = "comma"

  def __init__(self, path: Path = ASSETS / "yolox_nano.onnx"):
    cv2.setNumThreads(1)
    self._net = cv2.dnn.readNetFromONNX(str(path))
    self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    self._grid = anchors(self.SHAPE)

  def prepare(self, y: np.ndarray, uv: np.ndarray, far: tuple[float, float], twice: bool = False):
    """What ``answer`` needs of a picture. After this the camera may write the next one over it. ``twice`` adds the strip around the horizon."""
    parts = layout(y.shape[1], y.shape[0], far, self.SHAPE, twice)
    return shrink(y, uv, parts, self.SHAPE), parts

  def answer(self, job) -> tuple[list[Found], Looked]:
    """What is in the picture, and what of it was looked at. Slow, but it can be done in a thread: OpenCV lets the others go on."""
    picture, parts = job
    self._net.setInput(picture.transpose(2, 0, 1)[None].astype(np.float32))
    return read_boxes(self._net.forward(), self._grid, parts, self.LEAST, self.VEHICLE), looked(parts)

  def close(self) -> None:
    self._net = None
