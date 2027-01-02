"""The sign in the lower right corner that says whether the 3D view uses the map.

Red: only what the cameras see, there is no map to use. Yellow: the map does not fit what they see,
so it is not used. Green: both agree and the roads are drawn from both. Beside it stands the reason, or, while
the map is on the screen, whose data it is, as Mapbox and OpenStreetMap ask for. A line above that says what
Jetlink does while it is switched on, and why, when its model is not the one driving, and one above that how the rear camera's computer does.

A tap switches the map off: the sign turns gray and only what the cameras see is drawn, until the next tap.
"""

from __future__ import annotations

SIZE = 72
MARGIN = 44
WORDMARK = 58  # the name in this corner
COLORS = {"red": (255, 92, 92), "yellow": (255, 204, 66), "green": (74, 222, 128), "gray": (150, 152, 162)}
OFF_TEXT = "Map off: cameras only"
CREDIT = "\u00a9 Mapbox \u00a9 OpenStreetMap"
TEXT_SIZE = 21


def place(viewport, occupied=()) -> tuple[float, float]:
  """The first free spot upward from the corner."""
  width, height = viewport
  x = width - MARGIN - SIZE
  spots = [height - MARGIN - WORDMARK - SIZE - step * (SIZE + 14) for step in range(5)]
  for y in spots:
    if y > MARGIN and not any(x < ox + w and ox < x + SIZE and y < oy + h and oy < y + SIZE for ox, oy, w, h in occupied):
      return x, y
  return x, spots[0]


class MapBadge:
  def __init__(self, rl, fonts=None, roles=None):
    self.rl, self.fonts, self.roles = rl, fonts, roles
    self._sizes: dict[str, object] = {}

  def draw(self, viewport, state: str, occupied=(), why: str = "") -> tuple[float, float]:
    """And where it is, for the finger."""
    rl = self.rl
    x, y = place(viewport, occupied)
    color = COLORS.get(state, COLORS["red"])
    box = rl.Rectangle(x, y, SIZE, SIZE)
    rl.draw_rectangle_rounded(box, .3, 8, rl.Color(15, 13, 23, 150))
    rl.draw_rectangle_rounded_lines_ex(box, .3, 8, 3, rl.Color(*color, 190))
    ink = rl.Color(*color, 235)

    def line(x1, y1, x2, y2, width=3):
      rl.draw_line_ex(rl.Vector2(x + x1, y + y1), rl.Vector2(x + x2, y + y2), width, ink)
    # A folded map with a pin in it.
    for x1, y1, x2, y2 in ((13, 26, 28, 20), (28, 20, 44, 26), (44, 26, 59, 20), (13, 58, 28, 52), (28, 52, 44, 58), (44, 58, 59, 52),
                           (13, 26, 13, 58), (59, 20, 59, 52), (28, 20, 28, 52), (44, 44, 44, 58)):
      line(x1, y1, x2, y2)
    rl.draw_circle(round(x + 44), round(y + 24), 10, rl.Color(15, 13, 23, 255))
    rl.draw_ring(rl.Vector2(x + 44, y + 24), 5, 10, 0, 360, 24, ink)
    line(37, 30, 44, 43)
    line(51, 30, 44, 43)
    if state == "gray":
      line(14, 62, 60, 12, 4)
    text = CREDIT if state == "green" else OFF_TEXT if state == "gray" else why[:1].upper() + why[1:]
    if text and self.fonts is not None:
      self._write(text, x - 12, y + SIZE - 6)
    return x, y

  def draw_jetlink(self, viewport, text: str, problem: bool, occupied=()) -> None:
    self._note(viewport, f"Jetlink: {text}" if text else "", problem, occupied, 40)

  def draw_rear(self, viewport, text: str, problem: bool, occupied=()) -> None:
    self._note(viewport, f"Rear camera: {text}", problem, occupied, 74)

  def _note(self, viewport, text: str, problem: bool, occupied, above: int) -> None:
    if text and self.fonts is not None:
      x, y = place(viewport, occupied)
      self._write(text, x - 12, y + SIZE - above, (255, 176, 92, 235) if problem else (214, 218, 228, 215))

  def _write(self, text: str, right: float, bottom: float, color=(214, 218, 228, 215)) -> None:
    if text not in self._sizes:
      if len(self._sizes) > 20:
        self._sizes.clear()
      self._sizes[text] = self.fonts.measure(text, self.roles.NORMAL, TEXT_SIZE)
    size = self._sizes[text]
    self.fonts.draw(text, self.roles.NORMAL, TEXT_SIZE, right - size.width, bottom - size.height, self.rl.Color(*color))
