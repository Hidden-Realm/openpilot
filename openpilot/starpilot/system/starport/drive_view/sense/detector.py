"""Finds vehicles, people and traffic lights in one camera picture with YOLOX (Apache 2.0, see assets/README.md).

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


def window(width: int, height: int, horizon: float, shape: tuple[int, int]) -> tuple[int, int]:
  """The rows of the picture worth looking at: around the horizon, without the sky and the hood."""
  tall = min(int(round(width * shape[0] / shape[1])) // 2 * 2, height)
  top = int(np.clip(horizon - 0.47 * tall, 0, height - tall)) // 2 * 2
  return top, top + tall


def shrink(y: np.ndarray, uv: np.ndarray, rows: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
  """That part of a video frame as a small BGR picture. Shrinking before converting is several times cheaper."""
  height, width = shape
  small_y = cv2.resize(y[rows[0]:rows[1]], (width, height), interpolation=cv2.INTER_AREA)
  small_uv = cv2.resize(uv[rows[0] // 2:rows[1] // 2], (width // 2, height // 2), interpolation=cv2.INTER_AREA)
  return cv2.cvtColorTwoPlane(small_y, small_uv, cv2.COLOR_YUV2BGR_NV12)


def anchors(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
  cells, scales = [], []
  for stride in STRIDES:
    rows, columns = np.mgrid[:shape[0] // stride, :shape[1] // stride]
    cells.append(np.stack((columns, rows), axis=-1).reshape(-1, 2))
    scales.append(np.full((len(cells[-1]), 1), stride))
  return np.concatenate(cells).astype(np.float32), np.concatenate(scales).astype(np.float32)


def read_boxes(output: np.ndarray, grid, rows: tuple[int, int], width: int, shape: tuple[int, int], least: float) -> list[Found]:
  """The network's raw numbers as boxes in the full picture, the best of each overlapping group."""
  cells, scales = grid
  output = np.asarray(output, np.float32).reshape(-1, 85)
  score = output[:, 5 + COLUMNS] * output[:, 4:5]
  kind = score.argmax(axis=1)
  best = score[np.arange(len(score)), kind]
  keep = np.flatnonzero(best > least)
  if not len(keep) or not np.isfinite(output[keep]).all():
    return []
  center = (output[keep, :2] + cells[keep]) * scales[keep]
  size = np.exp(np.minimum(output[keep, 2:4], 8.0)) * scales[keep]
  ratio = np.array((width / shape[1], (rows[1] - rows[0]) / shape[0]), np.float32)
  corner, size = (center - size / 2) * ratio + np.array((0, rows[0])), size * ratio
  # A pickup is found as a car and as a truck: one box per place, whatever it is called. Lights and people stay apart.
  group = np.array([{"light": 1, "person": 2, "bicycle": 2}.get(NAMES[k], 0) for k in kind[keep]])
  found = []
  for number in np.unique(group):
    index = np.flatnonzero(group == number)
    boxes = np.concatenate((corner[index], size[index]), axis=1)
    for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), best[keep[index]].tolist(), least, OVERLAP), np.int64).ravel():
      x, y, w, h = (float(value) for value in boxes[i])
      found.append(Found(NAMES[kind[keep[index[i]]]], float(best[keep[index[i]]]), x, y, x + w, y + h))
  return found


class YoloCpu:
  SHAPE = (256, 640)
  LEAST = 0.30
  name = "comma"

  def __init__(self, path: Path = ASSETS / "yolox_nano.onnx"):
    cv2.setNumThreads(1)
    self._net = cv2.dnn.readNetFromONNX(str(path))
    self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    self._grid = anchors(self.SHAPE)

  def look(self, y: np.ndarray, uv: np.ndarray, horizon: float) -> tuple[list[Found], tuple[int, int]]:
    """What is in the picture, and which of its rows were looked at."""
    height, width = y.shape
    rows = window(width, height, horizon, self.SHAPE)
    self._net.setInput(shrink(y, uv, rows, self.SHAPE).transpose(2, 0, 1)[None].astype(np.float32))
    return read_boxes(self._net.forward(), self._grid, rows, width, self.SHAPE, self.LEAST), rows

  def close(self) -> None:
    self._net = None
