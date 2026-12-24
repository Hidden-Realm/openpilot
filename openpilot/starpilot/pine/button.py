"""The 3D view's own buttons: camera or 3D, and which side of the car to look from.

They sit beside the exit button and copy its look, so they follow that button wherever the
driver has placed it, and they step around any other widget that is in the way.
"""

from __future__ import annotations

SIZE = (96, 96)
GAP = 18
MARGIN = 30
SLOP = 15


def overlaps(x: float, y: float, other: tuple[float, float, float, float]) -> bool:
  ox, oy, width, height = other
  return x < ox + width and ox < x + SIZE[0] and y < oy + height and oy < y + SIZE[1]


def position(exit_at: tuple[float, float] | None, viewport: tuple[float, float], occupied=()) -> tuple[float, float]:
  """Beside the exit button: the first free spot to its right, left, above or below."""
  width, height = viewport
  x, y = exit_at if exit_at is not None else (MARGIN, height - MARGIN - SIZE[1])
  step_x, step_y = SIZE[0] + GAP, SIZE[1] + GAP
  spots = ((x + step_x, y), (x - step_x, y), (x, y - step_y), (x, y + step_y),
           (x + step_x, y - step_y), (x - step_x, y - step_y), (x + 2 * step_x, y), (x, y - 2 * step_y))
  inside = [spot for spot in spots if MARGIN <= spot[0] <= width - MARGIN - SIZE[0] and MARGIN <= spot[1] <= height - MARGIN - SIZE[1]]
  return next((spot for spot in inside if not any(overlaps(*spot, other) for other in occupied)), inside[0])


class ViewButton:
  def __init__(self, rl, activate, icon: str = "view"):
    self.rl, self.activate, self.icon = rl, activate, icon
    self._press: tuple[float, float] | None = None

  @staticmethod
  def _inside(at, x: float, y: float) -> bool:
    return at[0] <= x < at[0] + SIZE[0] and at[1] <= y < at[1] + SIZE[1]

  def touch(self, kind: str, x: float, y: float, at) -> bool:
    """Handle one pointer event; True while the button owns the gesture."""
    if kind == "cancel":
      claimed, self._press = self._press is not None, None
      return claimed
    if kind == "down":
      self._press = (x, y) if at is not None and self._inside(at, x, y) else None
      return self._press is not None
    if self._press is None:
      return False
    px, py = self._press
    if at is None or abs(x - px) > SLOP or abs(y - py) > SLOP or not self._inside(at, x, y):
      self._press = None
      return True
    if kind == "up":
      self._press = None
      self.activate()
    return True

  def cancel(self) -> None:
    self._press = None

  def draw(self, at, on: bool, opacity: float = 0.75) -> None:
    rl = self.rl
    x, y = at
    tint = (96, 158, 255) if on else (199, 174, 247)
    rect = rl.Rectangle(x, y, *SIZE)
    rl.draw_rectangle_rounded(rect, .3, 8, rl.Color(15, 13, 23, round(166 * opacity)))
    rl.draw_rectangle_rounded_lines_ex(rect, .3, 8, 3, rl.Color(*tint, round(200 * opacity)))
    icon = rl.Color(*tint, round(240 * opacity))
    if self.icon == "orbit":
      self._orbit(x + SIZE[0] / 2, y + SIZE[1] / 2, icon)
      return
    # A car seen from behind on a road running to the horizon.
    for x1, y1, x2, y2 in ((22, 80, 42, 18), (74, 80, 54, 18)):
      rl.draw_line_ex(rl.Vector2(x + x1, y + y1), rl.Vector2(x + x2, y + y2), 4, icon)
    rl.draw_rectangle_rounded(rl.Rectangle(x + 34, y + 58, 28, 15), .45, 6, icon)
    rl.draw_rectangle_rounded(rl.Rectangle(x + 38, y + 48, 20, 14), .5, 6, icon)
    rl.draw_line_ex(rl.Vector2(x + 48, y + 22), rl.Vector2(x + 48, y + 38), 3, icon)

  def _orbit(self, x: float, y: float, icon) -> None:
    """A car with an arrow going around it."""
    rl = self.rl
    rl.draw_ring(rl.Vector2(x, y), 29, 33, -60, 210, 30, icon)
    tip_x, tip_y = x + 31 * 0.5, y - 31 * 0.866
    for to_x, to_y in ((13, -1), (5, 13)):
      rl.draw_line_ex(rl.Vector2(tip_x, tip_y), rl.Vector2(tip_x + to_x, tip_y + to_y), 4, icon)
    rl.draw_rectangle_rounded(rl.Rectangle(x - 15, y - 3, 30, 14), .45, 6, icon)
    rl.draw_rectangle_rounded(rl.Rectangle(x - 10, y - 13, 20, 13), .5, 6, icon)
