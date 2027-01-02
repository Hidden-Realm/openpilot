"""Vehicles take up room: whether two of them, seen from above, would stand inside each other."""

from __future__ import annotations

import math

# m, from the comma's cameras behind the windshield to our own front bumper. (openpilot's 1.52 is to where a radar would be, behind the grille.)
NOSE = 1.8
Box = tuple[float, float, float, float, float]  # middle x and y, direction, length, width


def overlap(a: Box, b: Box, spare: float = 0.0) -> bool:
  """Whether two boxes touch when each is ``spare`` meters smaller all around."""
  apart_x, apart_y = b[0] - a[0], b[1] - a[1]
  if math.hypot(apart_x, apart_y) > (a[3] + a[4] + b[3] + b[4]) / 2:
    return False
  turned = b[2] - a[2]
  c, s = abs(math.cos(turned)), abs(math.sin(turned))
  half = [max(size / 2 - spare, 0.05) for size in (a[3], a[4], b[3], b[4])]
  for direction, own, other in ((a[2], half[:2], half[2:]), (b[2], half[2:], half[:2])):
    along, aside = math.cos(direction), math.sin(direction)
    if abs(apart_x * along + apart_y * aside) > own[0] + other[0] * c + other[1] * s:
      return False
    if abs(apart_y * along - apart_x * aside) > own[1] + other[0] * s + other[1] * c:
      return False
  return True
