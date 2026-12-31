"""Keeps the comma's screen on when something that it should draw cannot be drawn.

One error anywhere in a picture used to end the whole display: white for a moment, then black until it had started again,
and black for minutes when the reason was still there. Now the last picture stays, then a plain one with the speed and
the alert, and only what does not end by itself starts the display anew.
"""
from __future__ import annotations

from collections.abc import Callable
import time
import traceback

from openpilot.common.swaglog import cloudlog
from openpilot.starpilot import trouble
from openpilot.starpilot.ui.raylib import rl

HOLD = 0.4  # s for which the last picture may stand
GIVE_UP = 12.0  # s without one good picture
SOLID = 1.0  # s without an error after which the next one is a new one
PLACES = 8  # different errors told in full
LOST = ("Failed to page flip", "Failed to rotate the frame", "Failed to set CRTC")  # the display did not take the picture
LOST_FOR = 3.0  # s


_depth = [0]


def count_matrices() -> None:
  """There is no asking how many are open, and the software renderer does not survive closing one too many."""
  if getattr(rl, "_carry_on_counts", False):
    return
  push, pop = rl.rl_push_matrix, rl.rl_pop_matrix

  def counted_push() -> None:
    _depth[0] += 1
    push()

  def counted_pop() -> None:
    _depth[0] -= 1
    pop()
  vars(rl).update(rl_push_matrix=counted_push, rl_pop_matrix=counted_pop, _carry_on_counts=True)


def tidy() -> None:
  """What was left open by drawing that broke off."""
  rl.end_scissor_mode()
  rl.end_shader_mode()
  rl.end_blend_mode()
  rl.end_texture_mode()
  while _depth[0] > 0:
    rl.rl_pop_matrix()


class CarryOn:
  def __init__(self, clock: Callable[[], float] = time.monotonic):
    self._clock = clock
    self._since: float | None = None  # when it began to fail
    self._failed = 0.0  # when it did last
    self._last: float | None = None  # good picture
    self._told: set[str] = set()
    self._lost: float | None = None
    self._lost_now = False

  def heard(self, text: str) -> None:
    """A warning of the drawing library."""
    self._lost_now |= any(known in text for known in LOST)

  def presented(self) -> None:
    """After each picture. The display may refuse them without an end, and only a new start sets it up again."""
    lost, self._lost_now = self._lost_now, False
    now = self._clock()
    if not lost:
      self._lost = None
      return
    self._lost = now if self._lost is None else self._lost
    if now - self._lost >= LOST_FOR:
      trouble.write(trouble.entry("Screen: the display took no picture", seconds=LOST_FOR))
      raise RuntimeError("The display took no picture")

  def good(self) -> None:
    self._last = self._clock()
    if self._since is not None and self._last - self._failed >= SOLID:
      trouble.note("Screen: drawing again", after=round(self._failed - self._since, 1))
      self._since = None

  def failed(self, error: Exception) -> bool:
    """Returns whether the plain picture is due. Raises when it is time to start anew."""
    now = self._failed = self._clock()
    if self._since is None:
      self._since = now
    if self._last is None:
      self._last = now
    text = "".join(traceback.format_exception(error))
    last = traceback.extract_tb(error.__traceback__)
    where = f"{last[-1].filename.rsplit('openpilot/', 1)[-1]}:{last[-1].lineno}" if last else ""
    if where not in self._told and len(self._told) < PLACES:
      self._told.add(where)
      cloudlog.error(f"screen: {text}")
      trouble.note("Screen: could not draw", error=f"{type(error).__name__}: {error}"[:300], where=where,
                   path=[f"{step.filename.rsplit('openpilot/', 1)[-1]}:{step.lineno}" for step in last[-6:]])
    if now - self._last >= GIVE_UP:
      raise error
    return now - self._last >= HOLD


def plain(width: float, height: float, font: rl.Font | None = None) -> None:
  """The least a driver needs, from as little as possible."""
  from openpilot.cereal import log
  from opendbc.car.common.conversions import Conversions as CV
  from openpilot.selfdrive.ui.ui_state import ui_state

  rl.clear_background(rl.BLACK)
  if not ui_state.started:
    return
  sm, font = ui_state.sm, font or rl.get_font_default()
  lines: list[tuple[str, float]] = []
  color = rl.WHITE
  if sm.alive["selfdriveState"]:
    state = sm["selfdriveState"]
    if state.alertStatus == log.SelfdriveState.AlertStatus.critical:
      color = rl.RED
    lines = [(state.alertText1, height * .17), (state.alertText2, height * .12)]
  speed = sm["carState"].vEgo if sm.alive["carState"] else 0.0
  if 0.0 <= speed < 150.0:
    lines.append((f"{speed * (CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH):.0f}", height * .32))
  lines = [(text, size) for text, size in lines if text]
  top = (height - sum(size * 1.2 for _, size in lines)) / 2
  for text, size in lines:
    wide = rl.measure_text_ex(font, text, size, 2).x
    size_now = size * min(1.0, width * .94 / max(wide, 1.0))
    wide = rl.measure_text_ex(font, text, size_now, 2).x
    rl.draw_text_ex(font, text, rl.Vector2((width - wide) / 2, top), size_now, 2, color)
    top += size * 1.2
