"""Tells from which side a vehicle is seen, and what kind it is, with a small network trained for this view (see assets/README.md).

A box around a car says little about where its front is, and a car coming toward us is in sight for a second
or two only. The network looks at the picture inside the box; it takes about a millisecond for each.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).with_name("assets")
SIZE = 64
MARGIN = 1.2  # how much more than the box is looked at
LEAST = 13.0  # points a box must be wide and tall
MOST = 12  # in one picture, the largest
SIDES = 8  # 0 its back, 2 its left side with the front to the left, 4 its front, 6 the front to the right
# What the network calls them: car, SUV, pickup, van, truck, bus. The view draws the first two alike.
KINDS = ("car", "car", "pickup", "van", "truck", "bus")
DOUBT = 1.4  # its answers are taken as this much less sure than it says


def _log_shares(values: np.ndarray) -> np.ndarray:
  values = values - values.max()
  return values - np.log(np.exp(values).sum())


def cut(y: np.ndarray, uv: np.ndarray, box) -> np.ndarray:
  """The box with a margin as a small square BGR picture."""
  left, top, right, bottom = (float(value) for value in box)
  half = max(right - left, bottom - top) * MARGIN / 4  # in points of the color planes, which are half as large
  x, row = (left + right) / 4, (top + bottom) / 4
  x0, x1, y0, y1 = round(x - half), max(round(x + half), round(x - half) + 2), round(row - half), max(round(row + half), round(row - half) + 2)
  a, b, c, d = max(x0, 0), min(x1, uv.shape[1]), max(y0, 0), min(y1, uv.shape[0])
  light = np.full((2 * (y1 - y0), 2 * (x1 - x0)), 114, np.uint8)
  color = np.full((y1 - y0, x1 - x0, 2), 128, np.uint8)
  if a < b and c < d:
    light[2 * (c - y0):2 * (d - y0), 2 * (a - x0):2 * (b - x0)] = y[2 * c:2 * d, 2 * a:2 * b]
    color[c - y0:d - y0, a - x0:b - x0] = uv[c:d, a:b]
  way = cv2.INTER_AREA if light.shape[0] > SIZE else cv2.INTER_LINEAR
  return cv2.cvtColorTwoPlane(cv2.resize(light, (SIZE, SIZE), interpolation=way),
                              cv2.resize(color, (SIZE // 2, SIZE // 2), interpolation=way), cv2.COLOR_YUV2BGR_NV12)


class Faces:
  def __init__(self, path: Path = ASSETS / "faces.onnx"):
    self._net = cv2.dnn.readNetFromONNX(str(path))
    self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

  def __call__(self, y: np.ndarray, uv: np.ndarray, boxes: np.ndarray) -> list[tuple[np.ndarray, dict[str, float]] | None]:
    """For each box how likely each side is, and each kind, as logarithms; None where it is too small to tell."""
    found: list[tuple[np.ndarray, dict[str, float]] | None] = [None] * len(boxes)
    sizes = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    for number in np.argsort(-sizes)[:MOST].tolist():
      if sizes[number] < LEAST:
        break
      picture = cut(y, uv, boxes[number]).astype(np.float32)
      picture = (picture - picture.mean()) / (picture.std() + 12)
      self._net.setInput(picture.transpose(2, 0, 1)[None])
      answer = np.asarray(self._net.forward(), np.float64).ravel() / DOUBT
      if not np.isfinite(answer).all():
        continue
      kinds = np.exp(_log_shares(answer[SIDES:]))
      shares: dict[str, float] = {}
      for name, share in zip(KINDS, kinds.tolist(), strict=True):
        shares[name] = shares.get(name, 0.0) + share
      found[number] = _log_shares(answer[:SIDES]), {name: float(np.log(share + 1e-3)) for name, share in shares.items()}
    return found
