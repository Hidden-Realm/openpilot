"""Carries what the detector found from picture to picture, by how the picture itself moves there.

The detector takes about half a second on the comma. Between two of its looks an oncoming car comes 25 m nearer, and one next to us
turns its back or its front out of the picture, after which the detector does not know it any more. The points on it can
be followed all the same, for a hundredth of the work: from the picture the detector saw to the newest one, and from there
on until the next look, also when only a door and a wheel are left to be seen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from openpilot.starpilot.pine.sense.detector import Found

COLUMNS, ROWS = 6, 5  # points on each box
INSIDE = 0.10, 0.14  # of the box at each edge, where the road behind it shows
TALL = 16.0  # points down to which a box is shrunk before it is compared, so that near ones cost no more than far ones
AROUND = 0.55, 10.0  # of its size, and points more, in which it is looked for
LEAST_BOX = 14.0  # points, wide and tall
EDGE = 2.0
ALIKE = 0.3  # share of the points that must be found again
ENOUGH = 6  # of them, at least
DIFFERENT = 14.0  # shades by which a point's surroundings may differ
MOST_GROWN = 1.45  # from one picture to the next
LEFT = 0.16  # of a box that must still be in the picture
KEPT = 6  # pictures while the detector works
APART = 0.14  # s between two of them
LONGEST = 2.6  # s since the detector saw it
OPTIONS = {"winSize": (11, 11), "maxLevel": 3, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03)}

Box = tuple[float, float, float, float]


GRID = np.stack(np.meshgrid(np.linspace(0.0, 1.0, COLUMNS), np.linspace(0.0, 1.0, ROWS)), axis=-1).reshape(-1, 2)


@dataclass
class Carried:
  box: Box  # the whole of it in the full picture, also where that ends before
  kind: str
  at: float  # when the detector last saw it
  pace: tuple[float, float] = (0.0, 0.0)  # points per second
  known: tuple[float, float, float] | None = None  # when it was found: its distance, how far its middle is beside the box's, and how tall the box was


def moved(before: np.ndarray, after: np.ndarray, box: Box, guess: tuple[float, float] = (0.0, 0.0)) -> Box | None:
  """Where something in one picture is in the next, or None where that cannot be told. ``guess`` is how far it may have moved."""
  tall, wide = before.shape
  left, top, right, bottom = box
  width, height = right - left, bottom - top
  if min(width, height) < LEAST_BOX:
    return None
  # What there is to see of it, and a little more around
  l, r = max(left + width * INSIDE[0], 0.0), min(right - width * INSIDE[0], wide - 1.0)
  t, b = max(top + height * INSIDE[1], 0.0), min(bottom - height * INSIDE[1], tall - 1.0)
  if (r - l) * (b - t) < LEFT * width * height or min(r - l, b - t) < 4:
    return None
  pad = AROUND[0] * min(width, 1.5 * height) + AROUND[1]
  x0, x1, y0, y1 = int(max(l - pad, 0)), int(min(r + pad, wide)), int(max(t - pad, 0)), int(min(b + pad, tall))
  # The same piece of the next picture, moved along, as far as the picture goes
  dx, dy = int(np.clip(round(guess[0]), -x0, wide - x1)), int(np.clip(round(guess[1]), -y0, tall - y1))
  one, two = before[y0:y1, x0:x1], after[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
  # Shrinking by a whole number is several times faster than by any other.
  k = max(int(max((b - t) / TALL, (r - l) / (2.0 * TALL))), 1)
  if k > 1:
    size = (x1 - x0) // k, (y1 - y0) // k
    one, two = (cv2.resize(part[:size[1] * k, :size[0] * k], size, interpolation=cv2.INTER_AREA) for part in (one, two))
  else:
    size = x1 - x0, y1 - y0
  points = ((np.array((l, t)) + GRID * np.array((r - l, b - t)) - np.array((x0, y0))) / k).astype(np.float32)
  points = np.clip(points, EDGE, np.array(size, np.float32) - 1 - EDGE)
  there, found, error = cv2.calcOpticalFlowPyrLK(one, two, points[:, None], None, **OPTIONS)
  there = there[:, 0]
  good = (found[:, 0] == 1) & (error[:, 0] < DIFFERENT) & (there > 0).all(axis=1) & (there < np.array(size) - 1).all(axis=1)
  p, q = points[good].astype(np.float64), there[good].astype(np.float64)
  if len(p) < max(ENOUGH, ALIKE * len(points)):
    return None
  # What most of the points agree on, and then what those say together
  step = q - p
  middle = np.sort(step, axis=0)[len(step) // 2]
  grown, shift = 1.0, middle
  for part in (4.0, 1.6):
    near = np.hypot(*(q - p * grown - shift).T) < part + 0.03 * TALL
    if near.sum() < max(ENOUGH, 0.6 * len(p)):
      return None
    a, b = p[near], q[near]
    am, bm = a.sum(axis=0) / len(a), b.sum(axis=0) / len(b)
    grown = float(((a - am) * (b - bm)).sum() / max(((a - am) ** 2).sum(), 1e-6))
    if not 1 / MOST_GROWN < grown < MOST_GROWN:
      return None
    shift = bm - am * grown
  if (np.hypot(*(q - p * grown - shift).T) < 0.7 + 0.03 * TALL).sum() < max(ENOUGH, 0.5 * len(p)):
    return None
  # Back into the full picture
  corners = (np.array(((left, top), (right, bottom))) - np.array((x0, y0))) / k * grown + shift
  corners = corners * k + np.array((x0 + dx, y0 + dy))
  return float(corners[0, 0]), float(corners[0, 1]), float(corners[1, 0]), float(corners[1, 1])


class Flow:
  """The followed boxes of one camera, by the number of the track they belong to."""

  def __init__(self):
    self.boxes: dict[int, Carried] = {}
    self._last: np.ndarray | None = None
    self.at = 0.0  # when the last picture was taken
    self._held: list[tuple[float, np.ndarray]] | None = None  # the pictures since the detector began to look

  def _inside(self, box: Box) -> bool:
    assert self._last is not None
    tall, wide = self._last.shape
    left, top, right, bottom = box
    return max(min(right, wide) - max(left, 0.0), 0.0) * max(min(bottom, tall) - max(top, 0.0), 0.0) > LEFT * (right - left) * (bottom - top)

  def see(self, y: np.ndarray, now: float) -> None:
    """The next picture. What cannot be followed into it is let go."""
    last, past = self._last, max(now - self.at, 1e-3)
    self._last, self.at = y.copy(), now  # the camera writes the next pictures into the same places
    if last is None or last.shape != y.shape or past > 1.0:
      self.boxes.clear()
    else:
      for number, one in list(self.boxes.items()):
        box = moved(last, self._last, one.box, (one.pace[0] * past, one.pace[1] * past)) if now - one.at < LONGEST else None
        if box is None or not self._inside(box):
          del self.boxes[number]
          continue
        one.pace = tuple((box[side] + box[side + 2] - one.box[side] - one.box[side + 2]) / 2 / past for side in (0, 1))  # type: ignore[assignment]
        one.box = box
    if self._held is not None and len(self._held) < KEPT and now - self._held[-1][0] > APART:
      self._held.append((now, self._last))

  def begin(self, y: np.ndarray, now: float) -> None:
    """The detector looks at this picture; its answer comes later."""
    self.see(y, now)
    assert self._last is not None
    self._held = [(now, self._last)]

  def bring(self, found: list[Found]) -> tuple[list[Found], list[Found]]:
    """What was found in the picture of ``begin``, in the newest one, and as it was what cannot be followed that far."""
    held, self._held = self._held, None
    if held is None or self._last is None:
      return [], found
    if held[-1][1] is not self._last:
      held.append((self.at, self._last))
    result, lost = [], []
    for one in found:
      box: Box | None = (one.left, one.top, one.right, one.bottom)
      pace = 0.0, 0.0
      for (before, old), (after, new) in zip(held, held[1:], strict=False):
        past = max(after - before, 1e-3)
        there = moved(old, new, box, (pace[0] * past, pace[1] * past))
        if there is None or not self._inside(there):
          box = None
          break
        pace = (there[0] + there[2] - box[0] - box[2]) / 2 / past, (there[1] + there[3] - box[1] - box[3]) / 2 / past
        box = there
      if box is None:
        lost.append(one)
      else:
        result.append(replace(one, left=box[0], top=box[1], right=box[2], bottom=box[3]))
    return result, lost

  @property
  def seeing(self) -> bool:
    return self._last is not None

  def held(self) -> np.ndarray | None:
    """The picture that the detector is looking at."""
    return self._held[0][1] if self._held else None

  def forget(self) -> None:
    self.boxes.clear()
    self._last = self._held = None
