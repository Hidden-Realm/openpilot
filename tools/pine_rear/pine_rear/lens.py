"""The rear camera's lens and how it is mounted.

Lenses of this kind show a hundred degrees and more, and each bends the picture in its own way. So every picture is first redrawn as the
comma's own wide camera would have taken it: that is the camera PINE's programs know (``sense/view_from.py``). What the
lens really does is measured once with a printed or displayed chessboard (``Check``); until then a usual one is assumed.

How the camera points is found while driving (``calibrate.py``). Where it is on the car has to be told: how high, how far behind the
comma, and how far to the side.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math

import cv2
import numpy as np

from openpilot.starpilot.pine.sense.view_from import FISHEYE_FOCAL, LAST, Camera, _bent

WIDTH, HEIGHT = 1920, 1080
# InnoMaker's U20CAM-PS5268 is sold with 121 degrees from corner to corner. Most such lenses show equal angles as equal distances.
DIAGONAL = math.radians(121)
BOARD = (9, 6)  # corners inside the chessboard, across and down
VIEWS = 12  # different pictures of it that are enough
WRONG = 1.2  # points by which the corners may be off for a check to count


@dataclass(frozen=True)
class Lens:
  """``focal`` in points per radian at the middle, ``bends`` as OpenCV's fisheye model has them, for a picture of WIDTH by HEIGHT."""
  focal: float = math.hypot(WIDTH, HEIGHT) / DIAGONAL
  middle: tuple[float, float] = (WIDTH / 2, HEIGHT / 2)
  bends: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
  checked: bool = False
  error: float = 0.0  # points the corners were off in the check

  @classmethod
  def read(cls, saved) -> Lens:
    """From the settings file; the usual lens for anything that does not look like one."""
    try:
      lens = cls(float(saved["focal"]), tuple(float(value) for value in saved["middle"]), tuple(float(value) for value in saved["bends"]),
                 bool(saved["checked"]), float(saved["error"]))
      good = 300 < lens.focal < 4000 and len(lens.middle) == 2 and len(lens.bends) == 4 and all(math.isfinite(v) for v in (*lens.middle, *lens.bends))
      return lens if good else cls()
    except (KeyError, TypeError, ValueError):
      return cls()

  def save(self) -> dict:
    return asdict(self)

  @property
  def sides(self) -> float:
    """Radians from the middle to where the picture ends at the left and right."""
    angles = np.linspace(0.0, 1.5, 751)
    seen = self.focal * self._far(angles)
    return float(np.interp(min(self.middle[0], WIDTH - self.middle[0]), np.maximum.accumulate(seen), angles))

  def _far(self, angle: np.ndarray) -> np.ndarray:
    square, (a, b, c, d) = angle * angle, self.bends
    return angle * (1 + square * (a + square * (b + square * (c + square * d))))

  def seen_at(self, rays: np.ndarray) -> np.ndarray:
    """Where directions (..., 3), right, down and forward, are in the camera's own picture."""
    out = np.maximum(np.hypot(rays[..., 0], rays[..., 1]), 1e-9)
    size = self.focal * self._far(np.arctan2(out, rays[..., 2])) / out
    return np.stack((rays[..., 0] * size + self.middle[0], rays[..., 1] * size + self.middle[1]), axis=-1)


@dataclass(frozen=True)
class Mount:
  """Where the camera is, in meters, and where it points against straight back, in radians."""
  up: float = 1.05
  back: float = 2.7  # behind the comma
  left: float = 0.0  # of the middle of the car, seen in driving direction
  pitch: float = 0.0  # below the horizon
  yaw: float = 0.0  # to its own left
  roll: float = 0.0  # its right side lower

  @classmethod
  def read(cls, saved) -> Mount:
    try:
      mount = cls(*(float(saved[name]) for name in cls.__dataclass_fields__))
      good = 0.2 < mount.up < 4 and -1 < mount.back < 12 and abs(mount.left) < 2 and max(abs(mount.pitch), abs(mount.yaw), abs(mount.roll)) < 1
      return mount if good else cls()
    except (KeyError, TypeError, ValueError):
      return cls()

  def save(self) -> dict:
    return asdict(self)

  def turned(self, pitch: float, yaw: float, roll: float) -> Mount:
    return replace(self, pitch=pitch, yaw=yaw, roll=roll)


def camera(lens: Lens, mount: Mount) -> Camera:
  """The camera whose pictures ``Redraw`` makes, looking back: ahead of it is behind the car, and to its left is the car's right."""
  known = Camera.mounted(WIDTH, HEIGHT, lens.focal / FISHEYE_FOCAL, (mount.roll, mount.pitch, mount.yaw), mount.up, fisheye=True)
  return replace(known, clear=True)


class Redraw:
  """The camera's picture as the known camera would have taken it."""

  def __init__(self, lens: Lens):
    self.lens = lens
    self._full = self._map(lens, 1)
    self._half = self._map(lens, 2)

  @staticmethod
  def _map(lens: Lens, share: int):
    columns, rows = np.meshgrid(np.arange(WIDTH // share), np.arange(HEIGHT // share))
    # The middle of each point, in points of the full picture
    right, down = ((values + 0.5) * share - 0.5 - size / 2 for values, size in ((columns, WIDTH), (rows, HEIGHT)))
    out = np.maximum(np.hypot(right, down), 1e-9)
    angles = np.linspace(0.0, LAST, 1500)
    angle = np.interp(out / lens.focal, _bent(angles), angles)
    rays = np.stack((right / out * np.sin(angle), down / out * np.sin(angle), np.cos(angle)), axis=-1)
    there = (lens.seen_at(rays) + 0.5) / share - 0.5
    return cv2.convertMaps(there[..., 0].astype(np.float32), there[..., 1].astype(np.float32), cv2.CV_16SC2)

  def __call__(self, picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brightness, and both colors at half the size, of a BGR picture, as a video frame stores them."""
    if picture.shape[:2] != (HEIGHT, WIDTH):
      picture = cv2.resize(picture, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA if picture.shape[1] > WIDTH else cv2.INTER_LINEAR)
    planes = cv2.cvtColor(picture, cv2.COLOR_BGR2YUV_I420)
    y = cv2.remap(planes[:HEIGHT], *self._full, cv2.INTER_LINEAR, borderValue=0)
    quarter = WIDTH // 2 * (HEIGHT // 2)
    colors = planes[HEIGHT:].reshape(-1)
    uv = cv2.merge((colors[:quarter].reshape(HEIGHT // 2, WIDTH // 2), colors[quarter:].reshape(HEIGHT // 2, WIDTH // 2)))
    return y, cv2.remap(uv, *self._half, cv2.INTER_LINEAR, borderValue=(128, 128))


@dataclass
class Check:
  """Measures the lens from pictures of a chessboard held before it at different places and angles."""
  points: list = field(default_factory=list)
  poses: list = field(default_factory=list)
  seen: np.ndarray | None = None  # the corners in the last picture, for the screen

  def look(self, picture: np.ndarray) -> bool:
    """One picture; True when it showed the board somewhere new."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) if picture.ndim == 3 else picture
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(small, BOARD, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    self.seen = None
    if not found:
      return False
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    corners = cv2.cornerSubPix(gray, (corners * 2 + 0.5).astype(np.float32), (7, 7), (-1, -1), stop).reshape(-1, 2)
    self.seen = corners
    a, b, c = (corners[index] for index in (0, BOARD[0] - 1, -BOARD[0]))
    middle = corners.mean(axis=0)
    wide, tall = float(np.hypot(*(b - a))), float(np.hypot(*(c - a)))
    pose = np.array((middle[0] / WIDTH * 6, middle[1] / HEIGHT * 4, math.log(max(wide * tall, 1.0)) * 1.5, math.log(wide / max(tall, 1.0)) * 4))
    if any(np.hypot(*(pose - other).reshape(2, 2)).max() < 0.75 for other in self.poses):
      return False
    self.poses.append(pose)
    self.points.append(corners.reshape(1, -1, 2).astype(np.float64))
    return True

  @property
  def part(self) -> float:
    return min(len(self.points) / VIEWS, 1.0)

  @property
  def reaches(self) -> float:
    """How near to the edge of the picture the board has been, 0 to 1: a lens bends most there."""
    if not self.points:
      return 0.0
    every = np.concatenate([points[0] for points in self.points])
    return float(min(np.hypot(every[:, 0] - WIDTH / 2, every[:, 1] - HEIGHT / 2).max() / (WIDTH / 2), 1.0))

  def measure(self) -> Lens:
    """Raises ValueError when the pictures do not fit together."""
    if len(self.points) < 6:
      raise ValueError("The board was not seen often enough")
    board = np.zeros((1, BOARD[0] * BOARD[1], 3))
    board[0, :, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2)
    points = list(self.points)
    flags = cv2.CALIB_RECOMPUTE_EXTRINSIC | cv2.CALIB_FIX_SKEW | cv2.CALIB_USE_INTRINSIC_GUESS  # as OpenCV 5 has them
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7)
    for _ in range(4):
      matrix = np.array(((Lens().focal, 0, WIDTH / 2), (0, Lens().focal, HEIGHT / 2), (0, 0, 1.0)))
      try:
        error, matrix, bends, turns, moves = cv2.fisheye.calibrate([board] * len(points), points, (WIDTH, HEIGHT), matrix, np.zeros((4, 1)), None, None,
                                                                   flags, stop)
      except cv2.error as problem:
        raise ValueError("The pictures of the board do not fit together") from problem
      off = []
      for shown, turn, move in zip(points, turns, moves, strict=True):
        again, _ = cv2.fisheye.projectPoints(board, turn, move, matrix, bends)
        off.append(float(np.sqrt(((again - shown) ** 2).sum(axis=-1).mean())))
      worst = int(np.argmax(off))
      if off[worst] < max(2.5 * float(np.median(off)), 0.6) or len(points) <= 6:
        break
      points.pop(worst)  # blurred, or bent paper
    lens = Lens(float(matrix[0, 0] + matrix[1, 1]) / 2, (float(matrix[0, 2]), float(matrix[1, 2])), tuple(float(value) for value in bends.ravel()), True,
                float(error))
    if error > WRONG or abs(matrix[0, 0] / matrix[1, 1] - 1) > 0.03 or not 400 < lens.focal < 3000:
      raise ValueError(f"The pictures of the board do not fit together ({error:.1f} points off)")
    return lens


def board_picture(width: int, height: int) -> np.ndarray:
  """The chessboard as large as it fits with a white margin."""
  size = min(width // (BOARD[0] + 3), height // (BOARD[1] + 3))
  rows, columns = np.indices(((BOARD[1] + 1) * size, (BOARD[0] + 1) * size)) // size
  board = np.where((rows + columns) % 2, 255, 0).astype(np.uint8)
  picture = np.full((height, width), 255, np.uint8)
  top, left = (height - board.shape[0]) // 2, (width - board.shape[1]) // 2
  picture[top:top + board.shape[0], left:left + board.shape[1]] = board
  return picture
