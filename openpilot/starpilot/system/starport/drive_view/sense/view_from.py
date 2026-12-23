"""Where a point on the road is in a camera picture, and back.

Road coordinates are the drive view's: meters from the windshield camera, x forward along the road,
y left, z up from the ground. Only numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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

  @classmethod
  def mounted(cls, width: int, height: int, focal: float, rpy, up: float, wide_from_device=(0.0, 0.0, 0.0)) -> Camera:
    device_from_road = turn(*rpy) @ np.diag((1.0, -1.0, -1.0))
    axes = np.array(((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)))
    return cls(width, height, focal, axes @ turn(*wide_from_device) @ device_from_road, float(up))

  def project(self, x, y, z=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Picture column, row and depth. Points behind the camera have a depth below zero."""
    x, y, z = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64) - self.up)
    r = self.rotation
    right, down, ahead = (r[i, 0] * x + r[i, 1] * y + r[i, 2] * z for i in range(3))
    safe = np.where(ahead > 0.1, ahead, np.nan)
    return self.focal * right / safe + self.width / 2, self.focal * down / safe + self.height / 2, ahead

  def direction(self, u, v) -> np.ndarray:
    """Unit direction in road axes of a picture point."""
    ray = np.array(((u - self.width / 2) / self.focal, (v - self.height / 2) / self.focal, 1.0)) @ self.rotation
    return ray / np.linalg.norm(ray)

  def on_ground(self, u, v) -> tuple[float, float] | None:
    """Where the road is at a picture point, or None at or above the horizon."""
    ray = self.direction(u, v)
    if ray[2] > -1e-3:
      return None
    reach = self.up / -ray[2]
    return float(ray[0] * reach), float(ray[1] * reach)
