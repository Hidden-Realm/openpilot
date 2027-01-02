"""Where a point on the road is in a camera picture, and back.

Road coordinates are the drive view's: meters from the windshield camera, x forward along the road,
y left, z up from the ground. Only numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

# The wide camera's lens is a fisheye: toward its edges the picture shows far more than a flat one of that focal length, 77 degrees to
# the side where that would have 55. Read as a flat picture, a car beside us is drawn half its length too far ahead. Measured on
# pictures that both cameras took at the same moment and on poles and walls that are straight in reality: the distance from the
# middle in focal lengths is a sum of the angle's odd powers, and the focal length itself is larger than openpilot takes it to be.
FISHEYE = (1.0, 0.1, -0.1922, 0.1063, -0.0199)
FISHEYE_FOCAL = 612.0 / 567.0  # of openpilot's number
_ANGLES = np.linspace(0.0, 1.75, 351)


def _powers(angle):
  square = angle * angle
  return angle * (FISHEYE[0] + square * (FISHEYE[1] + square * (FISHEYE[2] + square * (FISHEYE[3] + square * FISHEYE[4]))))


def _bent(angle):
  """How far from the middle of a fisheye's picture something is seen at an angle, in focal lengths; growing evenly from where it was measured."""
  return np.where(angle < LAST, _powers(np.minimum(angle, LAST)), _EDGE + (angle - LAST) * _GROWS)


def _bends(angle):
  """The same, by how much per radian."""
  square = np.minimum(angle, LAST) ** 2
  inner = 1.0 + square * (3 * FISHEYE[1] + square * (5 * FISHEYE[2] + square * (7 * FISHEYE[3] + square * 9 * FISHEYE[4])))
  return np.where(angle < LAST, inner, _GROWS)


LAST = 1.45  # radians, about where the picture ends
_EDGE = float(_powers(LAST))
_GROWS = float((_powers(LAST) - _powers(LAST - 1e-4)) / 1e-4)
_RADII = _bent(_ANGLES)


def turn(roll: float, pitch: float, yaw: float) -> np.ndarray:
  """openpilot's rot_from_euler: device axes (forward, right, down) from calibrated ones."""
  (cr, sr), (cp, sp), (cy, sy) = ((np.cos(a), np.sin(a)) for a in (roll, pitch, yaw))
  return np.array(((cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy),
                   (cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy),
                   (-sp, sr * cp, cr * cp)))


@dataclass(frozen=True)
class Camera:
  width: int
  height: int
  focal: float
  # From road axes (forward, left, up, seen from the camera) to picture axes (right, down, forward).
  rotation: np.ndarray
  up: float  # m, height above the road
  round: bool = False  # a fisheye
  clear: bool = False  # nothing of our own car is before it, as there is before the ones behind the windshield

  @classmethod
  def mounted(cls, width: int, height: int, focal: float, rpy, up: float, wide_from_device=(0.0, 0.0, 0.0), fisheye: bool = False) -> Camera:
    device_from_road = turn(*rpy) @ np.diag((1.0, -1.0, -1.0))
    axes = np.array(((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)))
    return cls(width, height, focal * (FISHEYE_FOCAL if fisheye else 1.0), axes @ turn(*wide_from_device) @ device_from_road, float(up), fisheye)

  def flatten(self, points: np.ndarray, slopes: bool = False):
    """Where points (..., 3) along the picture's axes, right, down and forward, are seen from its middle; with ``slopes`` also how
    that moves with each of the three (..., 2, 3)."""
    across, ahead = points[..., :2], points[..., 2]
    if not self.round:
      near = np.maximum(ahead, 0.7)
      at = across * (self.focal / near)[..., None]
      if not slopes:
        return at
      moves = np.zeros((*ahead.shape, 2, 3))
      moves[..., 0, 0] = moves[..., 1, 1] = self.focal / near
      moves[..., 2] = np.where(ahead > 0.7, -1 / near, 0.0)[..., None] * at
      return at, moves
    out = np.maximum(np.hypot(across[..., 0], across[..., 1]), 1e-6)
    angle = np.arctan2(out, ahead)
    size = self.focal * _bent(angle) / out
    at = across * size[..., None]
    if not slopes:
      return at
    far, grows = out * out + ahead * ahead, self.focal * _bends(angle)
    way = across / out[..., None]
    moves = (way[..., None] * way[..., None, :]) * (grows * ahead / far - size)[..., None, None]
    moves[..., 0, 0] += size
    moves[..., 1, 1] += size
    return at, np.concatenate((moves, (-grows * out / far)[..., None, None] * way[..., None]), axis=-1)
  def project(self, x, y, z=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Picture column, row and depth. Points behind the camera have a depth below zero."""
    x, y, z = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64) - self.up)
    r = self.rotation
    right, down, ahead = (r[i, 0] * x + r[i, 1] * y + r[i, 2] * z for i in range(3))
    if self.round:
      at = self.flatten(np.stack((right, down, ahead), axis=-1))
      return at[..., 0] + self.width / 2, at[..., 1] + self.height / 2, ahead
    safe = np.where(ahead > 0.1, ahead, np.nan)
    return self.focal * right / safe + self.width / 2, self.focal * down / safe + self.height / 2, ahead

  def direction(self, u, v) -> np.ndarray:
    """Unit direction in road axes of a picture point."""
    right, down, ahead = (u - self.width / 2) / self.focal, (v - self.height / 2) / self.focal, 1.0
    if self.round:
      out = max(math.hypot(right, down), 1e-9)
      angle = float(np.interp(out, _RADII, _ANGLES))
      right, down, ahead = right / out * math.sin(angle), down / out * math.sin(angle), math.cos(angle)
    ray = np.array((right, down, ahead)) @ self.rotation
    return ray / np.linalg.norm(ray)

  def tall(self, u: float) -> float:
    """Picture points for each radian something is tall that stands on the horizon at that column."""
    out = abs(u - self.width / 2) / self.focal
    if not self.round:
      return self.focal * math.hypot(1.0, out)
    angle = float(np.interp(out, _RADII, _ANGLES))
    return self.focal * (out / math.sin(angle) if angle > 1e-3 else 1.0)

  def shown(self, other: Camera, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Where a box in the picture of another camera next to this one is in this one's."""
    left, top, right, bottom = box
    middle, level = (left + right) / 2, (top + bottom) / 2
    rays = np.array([other.direction(u, v) for u, v in ((left, level), (middle, top), (right, level), (middle, bottom))]) * 1e4
    u, v, _ = self.project(rays[:, 0], rays[:, 1], rays[:, 2] + self.up)
    return float(u[0]), float(v[1]), float(u[2]), float(v[3])

  def on_ground(self, u, v) -> tuple[float, float] | None:
    """Where the road is at a picture point, or None at or above the horizon."""
    ray = self.direction(u, v)
    if ray[2] > -1e-3:
      return None
    reach = self.up / -ray[2]
    return float(ray[0] * reach), float(ray[1] * reach)
