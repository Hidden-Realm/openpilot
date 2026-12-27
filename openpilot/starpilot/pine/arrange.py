"""Where things stand on the car screen while the 3D view is shown.

The driver's own layout stays as it is saved. Only while the 3D view is on, a copy of it is drawn in which the arc that
shows how much of the steering's strength is used hangs from the top edge, upside down, so that nothing covers the car, and
the bottom is free for the music pill. The speed moves aside for the arc at its widest, which it reaches near the limit.
"""

from __future__ import annotations

import copy
import math

from openpilot.starpilot.ui.large_speed_geometry import cruise_scale, speed_display_rect
from openpilot.starpilot.ui.onroad_customization import ANCHOR_SHIFT, widget_size
from openpilot.starpilot.ui.onroad_torque_geometry import MAX_HEIGHT, MAX_OFFSET, MIN_OFFSET, RADIUS, TORQUE_ANGLE_SPAN, arc_scale

Box = tuple[float, float, float, float]  # x, y, width, height

BORDER = 30
GAP = 14
ARC_WIDTH = 0.37, 710.0  # of the screen, and at most
PILL = (860, 118)  # the music pill: width and height
SPEED_LEFT = 100  # where the speed's group begins: three digits reach a little farther left
SPEED_INK = (-70, 40, 510, 195)  # of the group: what is drawn of it at most, from its corner
CARD_TOP, CARD_ABOVE = 355, 186  # where the turn card is unless the driver moved it, and how far above the bottom it goes: over the map sign
UNDER = ("pip_left", "pip_right", "nav_map", "torque_bar", "now_playing", "rear_fog")  # drawn beneath, or not drawn


def meets(one: Box, other: Box) -> bool:
  return one[0] < other[0] + other[2] and other[0] < one[0] + one[2] and one[1] < other[1] + other[3] and other[1] < one[1] + one[3]


def shift(key: str, width: float) -> float:
  """What the screen adds to the saved x of a widget."""
  return ANCHOR_SHIFT.get(key, 0) * (width - 1860)


def boxes(document: dict, viewport: tuple[float, float]) -> dict[str, Box]:
  """Every enabled widget as it lies on the screen."""
  found = {}
  for key, placed in document["layouts"]["large"].items():
    if not isinstance(placed, dict) or placed.get("enabled") is not True:
      continue
    try:
      width, height = (placed["width"], placed["height"]) if "width" in placed else widget_size(document, "large", key)
      down = viewport[1] - 1080 if key == "driver_monitor" else 0
      found[key] = float(placed["x"] + shift(key, viewport[0])), float(placed["y"] + down), float(width), float(height)
    except (KeyError, TypeError, ValueError):
      continue
  return found


def arc_place(viewport: tuple[float, float]) -> tuple[float, float, float, Box]:
  """The arc from the top: the middle of the screen, the height its own bottom edge is put at, its size against the usual one,
  and the box it fills when it is widest."""
  width, height = viewport
  scale = arc_scale(width - 2 * BORDER, height - 2 * BORDER, width)
  half = math.radians(TORQUE_ANGLE_SPAN / 2)
  reach = (RADIUS + MAX_HEIGHT) * scale * math.sin(half) + 2
  size = min(ARC_WIDTH[0] * width, ARC_WIDTH[1]) / 2 / reach
  sag = RADIUS * scale * (1 - math.cos(half)) * size
  top = BORDER + GAP - MIN_OFFSET * scale * size + sag
  return width / 2, top, size, (width / 2 - reach * size, BORDER, 2 * reach * size, top + (MAX_OFFSET + MAX_HEIGHT) * scale * size - BORDER)


def pill_place(viewport: tuple[float, float]) -> Box:
  width, height = viewport
  return (width - PILL[0]) / 2, height - BORDER - 12 - PILL[1], *PILL


def cleared(document: dict) -> dict:
  """A layout with nothing in it, for the player."""
  layout = {key: {**placed, "enabled": False} if isinstance(placed, dict) else placed for key, placed in document["layouts"]["large"].items()}
  return {**document, "layouts": {**document["layouts"], "large": layout}}


def arranged(document: dict, viewport: tuple[float, float]) -> dict:
  """The layout for the 3D view. ``document`` is not changed."""
  layout = document["layouts"]["large"]
  moved = {key: copy.copy(placed) if isinstance(placed, dict) else placed for key, placed in layout.items()}
  result = {**document, "layouts": {**document["layouts"], "large": moved}}
  width, _ = viewport
  x, y, size, arc = arc_place(viewport)
  if "torque_bar" in moved:
    moved["torque_bar"]["hang"] = (x, y, size)
  if "now_playing" in moved:
    moved["now_playing"]["enabled"] = False  # the pill shows it
  there = boxes(result, viewport)
  if "torque_bar" not in there:
    return result
  taken = [arc]

  def move(key: str, x: float, y: float) -> None:
    moved[key]["x"], moved[key]["y"] = x - shift(key, width), y

  if "current_speed" in there:
    left, top, _, _ = speed_display_rect(document, projection=True)
    scale = cruise_scale(moved["current_speed"])
    at = there["current_speed"][0] - left * scale, there["current_speed"][1] - top * scale

    def ink(at: tuple[float, float]) -> Box:
      return at[0] + SPEED_INK[0] * scale, at[1] + SPEED_INK[1] * scale, SPEED_INK[2] * scale, SPEED_INK[3] * scale
    if meets(ink(at), arc):
      at = SPEED_LEFT * scale, at[1]
      if meets(ink(at), arc):  # one that was made larger goes below it
        at = at[0], arc[1] + arc[3] + GAP - SPEED_INK[1] * scale
      move("current_speed", at[0] + left * scale, at[1] + top * scale)
    taken.append(ink(at))
  if "nav_card" in there and there["nav_card"][1] == CARD_TOP and "nav_map" not in there:
    # Where it usually is it would cover the street that a right turn goes into.
    x, _, _, height = there["nav_card"]
    move("nav_card", x, viewport[1] - CARD_ABOVE - height)
    there["nav_card"] = boxes(result, viewport)["nav_card"]
  # What is in the way of either now goes below it.
  for key in sorted(there, key=lambda key: there[key][1]):
    if key == "current_speed" or key in UNDER:
      continue
    x, y, *rest = there[key]
    for other in sorted(taken, key=lambda box: box[1] + box[3]):
      if meets((x, y, *rest), other):
        y = other[1] + other[3] + GAP / 2
    if y != there[key][1] and y + rest[1] < viewport[1] - BORDER:
      move(key, x, y)
      taken.append((x, y, *rest))
  return result
