"""Music on the 3D view: a pill at the bottom, and the player that a tap on it opens over the whole screen.

The pill has the song with its cover and progress, and skips, pauses and goes back. The player adds what comes next, what
was played before, the driver's playlists and liked songs, and a pill in the same place that leads back to the 3D view and
meanwhile shows the speed. An alert that needs the driver closes it.
"""

from __future__ import annotations

from collections.abc import Callable
import time

import numpy as np

from openpilot.starpilot.pine.arrange import BORDER, Box, pill_place
from openpilot.starpilot.soloist.now_playing import ELSEWHERE, elapsed_ms
from openpilot.starpilot.ui import clip
from openpilot.starpilot.ui.navigation_icons import icon_name
from openpilot.starpilot.ui.navigation_state import distance_text
from openpilot.starpilot.ui.onroad_now_playing import (ACCENT, BUTTON_R, DIM, MUTED, PLAY_R, REPEAT_NEXT, TEXT, TIMES, _note, _play, _play_pause, _repeat,
                                                       _shuffle, _skip, _speaker, clock_text, nfc, pill_rows)
from openpilot.starpilot.ui.presentation import FontRole
from openpilot.starpilot.ui.raylib import rl

GLASS = rl.Color(18, 19, 25, 236)
EDGE = rl.Color(255, 255, 255, 30)
ROAD = (96, 158, 255)  # the 3D view's own color
SLOT = 100  # each of the pill's buttons
IDLE_WIDTH = 590
SLOP = 18  # how far a finger may move and still tap
ROW, THUMB = 104, 76
TABS = (("queue", "Up Next"), ("recent", "Recent"), ("playlists", "Playlists"), ("liked", "Liked Songs"))
NOTHING = {"queue": "Nothing comes next yet", "recent": "What you play here shows up here", "playlists": "No playlists yet",
           "liked": "No liked songs yet", "items": "This list is empty"}
SKIPS = 6  # songs ahead that are reached by skipping
FRICTION = 3.0  # per second, for a list that was let go in motion
BACKDROP = (30, 32, 44)


def inside(box: Box | None, x: float, y: float) -> bool:
  return box is not None and box[0] <= x < box[0] + box[2] and box[1] <= y < box[1] + box[3]


def cut(measure: Callable[[str], float], text: str, width: float) -> str:
  """As much of a line as fits."""
  if measure(text) <= width:
    return text
  low, high = 0, len(text)
  while low < high:
    middle = (low + high + 1) // 2
    low, high = (middle, high) if measure(text[:middle].rstrip() + "...") <= width else (low, middle - 1)
  return text[:low].rstrip() + "..."


def color_of(picture: tuple[int, int, bytes] | None) -> tuple[int, int, int]:
  """What a cover looks like from afar, dark enough to write on."""
  if picture is None:
    return BACKDROP
  width, height, pixels = picture
  seen = np.frombuffer(pixels, np.uint8).reshape(height, width, 4)[::16, ::16, :3].reshape(-1, 3).astype(np.float32)
  weight = seen.max(axis=1) - seen.min(axis=1) + 12.0  # its colorful parts
  mean = (seen * weight[:, None]).sum(axis=0) / weight.sum()
  mean *= min(1.0, 92.0 / max(float(mean.max()), 1.0))
  return int(mean[0]), int(mean[1]), int(mean[2])


class ListText:
  """The names in a list. One font for all of a list's letters is made when the plain one lacks some of them."""

  def __init__(self, text):
    self.text, self._letters, self._cut = text, "", {}

  def set(self, items) -> None:
    letters = "".join(sorted({letter for item in items for letter in nfc(item["name"] + item["by"])}))[:900]
    if letters != self._letters:
      self._letters, self._cut = letters, {}

  def draw(self, text: str, role, size: float, x: float, middle: float, width: float, color) -> None:
    key = text, role, size, round(width)
    held = self._cut.get(key)
    if held is None:
      if len(self._cut) > 400:
        self._cut.clear()
      short = cut(lambda line: self._measure(line, role, size).width, nfc(text), width)
      held = self._cut[key] = short, self._measure(short, role, size).height
    font = self._font(role)
    if font is None:
      self.text.fonts.draw(held[0], role, size, x, middle - held[1] / 2, color)
    else:
      draw = getattr(rl, "_orig_draw_text_ex", rl.draw_text_ex)
      draw(font, held[0], rl.Vector2(x, middle - held[1] / 2), size * self.text.fonts.profile.font_scale, 0, color)

  def _font(self, role):
    return self.text._font(self._letters + "...", role, "list") if self._letters else None

  def _measure(self, text: str, role, size: float):
    font = self._font(role)
    if font is None:
      return self.text.fonts.measure(text, role, size)
    measured = rl.measure_text_ex(font, text, size * self.text.fonts.profile.font_scale, 0)  # noqa: TID251
    return rl.Rectangle(0, 0, measured.x, measured.y)


class Music:
  """``card`` is the now-playing card, which holds the song, its cover and the text drawing, and need not be placed itself."""

  def __init__(self, card, feed, control: Callable[[str, dict], None], viewport, clock: Callable[[], float] = time.monotonic,
               now_ms: Callable[[], float] = lambda: time.time() * 1000):  # noqa: TID251 song positions count from the epoch
    self.card, self.feed, self.control, self.viewport, self.clock, self.now_ms = card, feed, control, viewport, clock, now_ms
    self.fonts = card.fonts
    self.navigation = None  # the turn card, for its pictures
    self.open = False
    self.tab, self.inside_list = "queue", None  # and the playlist that was opened from it
    self.pages = 1
    self.offset = self._speed = 0.0
    self._names = ListText(card.text)
    self._thumbs: dict[str, object] = {}
    self._press: tuple[str, float, float] | None = None
    self._last_y = self._last_at = self._drawn_at = 0.0
    self._dragging = False
    self._seek: float | None = None
    self._color: tuple[str, tuple[int, int, int]] = ("", BACKDROP)
    self._boxes: dict[str, Box] = {}
    self._playing = ""  # what was tapped last

  # What it knows

  @property
  def available(self) -> bool:
    return self.card.showing() is not None or self.feed.player().on

  def pill(self) -> Box | None:
    """Where the pill is, if there is one."""
    if not self.available:
      return None
    x, y, width, height = pill_place(self.viewport)
    track = self.card.showing()
    if track is None or track["status"] == ELSEWHERE:
      return x + (width - IDLE_WIDTH) / 2, y, IDLE_WIDTH, height
    return x, y, width, height

  def close_player(self) -> None:
    self.open, self.inside_list, self.pages, self.offset, self._speed = False, None, 1, 0.0, 0.0
    self.feed.browse()
    self._forget_thumbs()

  def _progress(self, track) -> tuple[float, float]:
    duration = track.get("durationMs") or 0
    elapsed = elapsed_ms(track, self.now_ms()) if track.get("position") else 0
    return min(elapsed, duration), duration

  # The pill

  def draw_pill(self) -> None:
    box = self.pill()
    if box is None:
      return
    x, y, width, height = box
    self._glass(box)
    track = self.card.showing()
    pressed = self._press[0] if self._press is not None else ""
    if pressed == "pill":
      rl.draw_rectangle_rounded(rl.Rectangle(*box), 1.0, 20, rl.Color(255, 255, 255, 16))
    middle = y + height / 2
    if track is None or track["status"] == ELSEWHERE:
      _note(rl.Vector2(x + 58, middle), 1.6, ACCENT)
      title, below = ("Music", "Tap to choose something") if track is None else ("Playing on another device", "Tap to choose, or to play it here")
      if track is None and self.feed.player().pairing:
        title, below = self._pairing()
      self._line(title, FontRole.SEMI_BOLD, 30, x + 100, middle - 17, width - 150, TEXT, "pill title")
      self._line(below, FontRole.NORMAL, 22, x + 100, middle + 21, width - 150, MUTED, "pill artist")
      return
    side = height - 24
    self._cover(x + 22, y + 12, side, 16)
    left, buttons = x + 22 + side + 22, self._pill_buttons(box)
    room = buttons["previous"][0] - left - 12
    self._line(nfc(track["title"]), FontRole.SEMI_BOLD, 30, left, middle - 24, room, TEXT, "pill title")
    self._line(nfc(track.get("artist") or track.get("album") or ""), FontRole.NORMAL, 22, left, middle + 10, room, MUTED, "pill artist")
    elapsed, duration = self._progress(track)
    bar = y + height - 22
    self._bar(left, bar, room, 6, elapsed / duration if duration else 0.0)
    now = self.card.ticks()
    for name, spot in buttons.items():
      center = rl.Vector2(spot[0] + spot[2] / 2, middle)
      self.card._press_disc(center, BUTTON_R, name, now)
      if name == "play_pause":
        _play_pause(center, PLAY_R, track["status"] == "playing", now if self.card._busy(track, now) else None)
      else:
        _skip(center, name == "next")

  @staticmethod
  def _pill_buttons(box: Box) -> dict[str, Box]:
    x, y, width, height = box
    left = x + width - 3 * SLOT - 14
    return {name: (left + index * SLOT, y, SLOT, height) for index, name in enumerate(("previous", "play_pause", "next"))}

  # The player

  def _places(self) -> dict[str, Box]:
    width, _ = self.viewport
    pill = pill_place(self.viewport)
    top, bottom = BORDER + 30, pill[1] - 22
    left, column = BORDER + 44, min(0.38 * width, 780.0)
    side = min(column, bottom - top - 330)
    list_x = left + column + 56
    list_width = width - BORDER - 36 - list_x
    under = top + side
    slot = min(column / 5, 132)
    row = left + column / 2 - 2.5 * slot
    places = {"cover": (left + (column - side) / 2, top, side, side), "song": (left, under, column, 120), "seek": (left, under + 122, column, 60),
              "back": pill, "list": (list_x, top + 92, list_width, bottom - top - 92)}
    for index, name in enumerate(("shuffle", "previous", "play_pause", "next", "repeat")):
      places[name] = row + index * slot, bottom - 104, slot, 104
    for index, (name, _) in enumerate(TABS):
      places[f"tab {name}"] = list_x + index * list_width / len(TABS), top, list_width / len(TABS), 74
    places["up"], places["all"] = (list_x, top, list_width - 190, 74), (list_x + list_width - 180, top, 180, 74)
    return places

  def draw_player(self, state) -> None:
    alert = getattr(state, "alert", None)
    if alert is not None and (alert.critical or alert.user_prompt or alert.size == "full"):
      self.close_player()
      return
    width, height = self.viewport
    now = self.clock()
    dt, self._drawn_at = min(max(now - self._drawn_at, 0.0), 0.2), now
    url, picture = self.card.artwork
    track = self.card.showing()
    if track is None or track.get("source") != "spotify":
      url, picture = "", None
    if self._color[0] != url:
      self._color = url, color_of(picture)
    red, green, blue = self._color[1]
    rl.draw_rectangle_gradient_v(0, 0, int(width), int(height), rl.Color(red, green, blue, 255), rl.Color(red // 5 + 6, green // 5 + 6, blue // 5 + 8, 255))
    self._boxes = places = self._places()
    self._song(places, track)
    self._list(places, dt)
    self._way_back(places["back"], state)

  def _pairing(self) -> tuple[str, str]:
    """What to do before anything can play."""
    player = self.feed.player()
    if player.pairing == "refused":
      return "Spotify refused the sign-in", "Check the API key in Galaxy"
    return "Connect Spotify", f"Pick {player.name or 'StarPilot'} in Spotify on your phone"

  def _song(self, places, track) -> None:
    x, y, side, _ = places["cover"]
    player = self.feed.player()
    here = track is not None and track["status"] != ELSEWHERE
    if here:
      self._cover(x, y, side, 26)
    else:
      rl.draw_rectangle_rounded(rl.Rectangle(x, y, side, side), .1, 12, rl.Color(255, 255, 255, 16))
      _note(rl.Vector2(x + side / 2, y + side / 2), side / 90, rl.Color(255, 255, 255, 60))
    x, y, width, _ = places["song"]
    if not here:
      name = player.name or "this device"
      title = "Playing on another device" if track is not None else player.message or \
        ("Nothing is playing" if player.ready or player.phone else "Not connected yet")
      below = f"Tap to play on {name}" if track is not None else "Start music on your phone" if player.phone else "Choose something" if player.ready else \
        f"Pick {name} in Spotify on your phone"
      if track is None and player.pairing:
        title, below = self._pairing()
        self._middle("Your phone and the comma must share a Wi-Fi network", FontRole.NORMAL, 23, x, y + 134, width, MUTED, "song hint")
      self._middle(title, FontRole.SEMI_BOLD, 38, x, y + 44, width, TEXT, "song title")
      self._middle(below, FontRole.NORMAL, 27, x, y + 90, width, MUTED, "song artist")
      if track is not None:
        self._boxes["play_here"] = x, y, width, places["shuffle"][1] - y + 104
        _speaker(rl.Vector2(x + width / 2, places["play_pause"][1] + 52), 2, TEXT)
      return
    self._middle(nfc(track["title"]), FontRole.SEMI_BOLD, 40, x, y + 44, width, TEXT, "song title")
    self._middle(nfc(track.get("artist") or track.get("album") or ""), FontRole.NORMAL, 28, x, y + 90, width, MUTED, "song artist")
    x, y, width, _ = places["seek"]
    elapsed, duration = self._progress(track)
    share = self._seek if self._seek is not None else elapsed / duration if duration else 0.0
    self._bar(x, y + 14, width, 10, share)
    if track.get("source") == "spotify" and duration:
      rl.draw_circle_v(rl.Vector2(x + width * share, y + 19), 15 if self._seek is not None else 11, TEXT)
    if duration:
      total = clock_text(duration)
      self.fonts.draw(clock_text(share * duration), FontRole.NORMAL, 21, x, y + 36, TIMES)
      self.fonts.draw(total, FontRole.NORMAL, 21, x + width - self.fonts.measure(total, FontRole.NORMAL, 21).width, y + 36, TIMES)
    now = self.card.ticks()
    for name in ("shuffle", "previous", "play_pause", "next", "repeat"):
      box = places[name]
      center = rl.Vector2(box[0] + box[2] / 2, box[1] + box[3] / 2)
      self.card._press_disc(center, BUTTON_R + 6, name, now)
      if name == "play_pause":
        _play_pause(center, 46, track["status"] == "playing", now if self.card._busy(track, now) else None)
      elif name == "shuffle":
        _shuffle(center, track.get("shuffle"))
      elif name == "repeat":
        _repeat(center, track.get("repeat"))
      else:
        _skip(center, name == "next")

  def _list(self, places, dt: float) -> None:
    if self.feed.player().phone:
      x, y, width, height = places["list"]
      self._middle("Choose songs on your phone", FontRole.SEMI_BOLD, 32, x, y + height / 2 - 60, width, MUTED, "list note")
      return
    section, uri = ("items", self.inside_list["uri"]) if self.inside_list else (self.tab, "")
    shown = self.feed.browse(section, uri, self.pages)
    pressed = self._press[0] if self._press is not None and not self._dragging else ""
    if self.inside_list:
      x, y, width, height = places["up"]
      if pressed == "up":
        rl.draw_rectangle_rounded(rl.Rectangle(x, y, width, height), .4, 10, rl.Color(255, 255, 255, 18))
      for step in (-1, 1):
        rl.draw_line_ex(rl.Vector2(x + 22, y + height / 2), rl.Vector2(x + 38, y + height / 2 + 16 * step), 5, TEXT)
      self._line(nfc(self.inside_list["name"]), FontRole.SEMI_BOLD, 32, x + 62, y + height / 2, width - 80, TEXT, "list title")
      x, y, width, height = places["all"]
      rl.draw_rectangle_rounded(rl.Rectangle(x, y + 5, width, height - 10), 1.0, 16, TEXT if pressed != "all" else MUTED)
      ink = rl.Color(18, 19, 25, 255)
      _play(rl.Vector2(x + 48, y + height / 2), 1, ink)
      self.fonts.draw("Play", FontRole.SEMI_BOLD, 28, x + 78, y + height / 2 - 17, ink)
    else:
      for name, label in TABS:
        x, y, width, height = places[f"tab {name}"]
        on = name == self.tab
        if on or pressed == f"tab {name}":
          rl.draw_rectangle_rounded(rl.Rectangle(x + 4, y + 5, width - 8, height - 10), 1.0, 16, rl.Color(255, 255, 255, 38 if on else 18))
        size = self.fonts.measure(label, FontRole.SEMI_BOLD, 26)
        self.fonts.draw(label, FontRole.SEMI_BOLD, 26, x + (width - size.width) / 2, y + (height - size.height) / 2, TEXT if on else MUTED)
    x, y, width, height = places["list"]
    items = shown.items
    if not items:
      line = {"loading": "Loading..."}.get(shown.state) or shown.message or NOTHING[section]
      self._middle(line, FontRole.SEMI_BOLD, 30, x, y + height / 2 - 60, width, MUTED, "list note")
      if shown.state == "signin":
        self._middle("Galaxy > Spotify > Playlists on the Car Screen", FontRole.NORMAL, 25, x, y + height / 2 - 14, width, MUTED, "list note 2")
      return
    self._names.set(items)
    most = max(len(items) * ROW - height, 0.0)
    if not self._dragging:
      self.offset += self._speed * dt
      self._speed *= max(1 - FRICTION * dt, 0.0)
      if abs(self._speed) < 12:
        self._speed = 0.0
    self.offset = min(max(self.offset, 0.0), most)
    if shown.more and shown.state == "ready" and self.offset > most - 4 * ROW:
      self.pages = min(len(items) // 50 + 1, 10)
    first = int(self.offset // ROW)
    clip.begin_scissor_mode(x, y, width, height)
    try:
      for index in range(first, min(first + int(height // ROW) + 2, len(items))):
        self._row(items[index], x, y + index * ROW - self.offset, width, pressed == f"row {index}", section)
    finally:
      clip.end_scissor_mode()
    if most > 0:
      size = max(height * height / (len(items) * ROW), 50.0)
      rl.draw_rectangle_rounded(rl.Rectangle(x + width + 10, y + (height - size) * self.offset / most, 5, size), 1.0, 6, rl.Color(255, 255, 255, 60))

  def _row(self, item, x: float, y: float, width: float, pressed: bool, section: str) -> None:
    playing = item["uri"] == self.feed.player().within or item["uri"] == self._playing
    if pressed or playing:
      rl.draw_rectangle_rounded(rl.Rectangle(x, y + 4, width, ROW - 8), .2, 8, rl.Color(255, 255, 255, 30 if pressed else 14))
    left, middle = x + 14, y + ROW / 2
    # A song in its own list has no cover to tell it apart.
    if section != "items" or item["art"]:
      self._thumb(item["art"], left, middle - THUMB / 2)
      left += THUMB + 22
    room = x + width - left - (110 if self._opens(item) else 24)
    if item["by"]:
      self._names.draw(item["name"], FontRole.SEMI_BOLD, 29, left, middle - 17, room, ACCENT if playing else TEXT)
      self._names.draw(item["by"], FontRole.NORMAL, 23, left, middle + 20, room, MUTED)
    else:
      self._names.draw(item["name"], FontRole.SEMI_BOLD, 29, left, middle, room, ACCENT if playing else TEXT)
    if self._opens(item):
      center = rl.Vector2(x + width - 56, middle)
      rl.draw_circle_v(center, 30, rl.Color(255, 255, 255, 30))
      _play(center, .9, TEXT)

  def _opens(self, item) -> bool:
    """Whether the songs of a row can be looked at; else a tap plays it."""
    return item["kind"] in ("playlist", "album") and self.feed.browse(*self._looking()).signed_in

  def _looking(self) -> tuple[str, str, int]:
    return ("items", self.inside_list["uri"], self.pages) if self.inside_list else (self.tab, "", self.pages)

  def _way_back(self, box: Box, state) -> None:
    x, y, width, height = box
    self._glass(box)
    if self._press is not None and self._press[0] == "back":
      rl.draw_rectangle_rounded(rl.Rectangle(*box), 1.0, 20, rl.Color(255, 255, 255, 20))
    # The road to the horizon with a car on it, as on the 3D view's own button.
    middle, tint = y + height / 2, rl.Color(*ROAD, 255)
    for x1, y1, x2, y2 in ((34, 34, 56, -32), (92, 34, 70, -32)):
      rl.draw_line_ex(rl.Vector2(x + 14 + x1, middle + y1), rl.Vector2(x + 14 + x2, middle + y2), 5, tint)
    rl.draw_rectangle_rounded(rl.Rectangle(x + 61, middle + 8, 32, 17), .45, 6, tint)
    rl.draw_rectangle_rounded(rl.Rectangle(x + 66, middle - 4, 22, 15), .5, 6, tint)
    self.fonts.draw("Back to PINE", FontRole.SEMI_BOLD, 36, x + 134, middle - 22, TEXT)
    speed = getattr(state, "display_speed_mps", None)
    if speed is None:
      return
    metric = bool(state.metric)
    if (nav := getattr(state, "navigation", None)) is not None and self.navigation is not None and not nav.arrived:
      icon = self.navigation._icon(icon_name(nav.maneuver_type, nav.modifier))
      rl.draw_texture_pro(icon, rl.Rectangle(0, 0, icon.width, icon.height), rl.Rectangle(x + 402, middle - 31, 62, 62), rl.Vector2(0, 0), 0, rl.WHITE)
      away = distance_text(nav.distance_m, metric)
      self.fonts.draw(away, FontRole.BOLD, 36, x + 476, middle - self.fonts.measure(away, FontRole.BOLD, 36).height / 2, TEXT)
    number, unit = str(round(speed * (3.6 if metric else 2.2369362921))), "km/h" if metric else "mph"
    small, size = self.fonts.measure(unit, FontRole.SEMI_BOLD, 24), self.fonts.measure(number, FontRole.BOLD, 66)
    right = x + width - 44
    self.fonts.draw(unit, FontRole.SEMI_BOLD, 24, right - small.width, middle + 2, MUTED)
    self.fonts.draw(number, FontRole.BOLD, 66, right - small.width - 12 - size.width, middle - size.height / 2, TEXT)

  # Pieces

  @staticmethod
  def _glass(box: Box) -> None:
    rect = rl.Rectangle(*box)
    rl.draw_rectangle_rounded(rect, 1.0, 20, GLASS)
    rl.draw_rectangle_rounded_lines_ex(rect, 1.0, 20, 2, EDGE)

  @staticmethod
  def _bar(x: float, y: float, width: float, height: float, share: float) -> None:
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, width, height), 1.0, 6, rl.Color(255, 255, 255, 50))
    if share > 0:
      rl.draw_rectangle_rounded(rl.Rectangle(x, y, max(width * min(share, 1.0), height), height), 1.0, 6, TEXT)

  def _line(self, text, role, size, x, middle, width, color, slot) -> None:
    if text:
      self.card._line(text, role, size, x, middle, width, color, slot)

  def _middle(self, text, role, size, x, middle, width, color, slot) -> None:
    if text:
      self._line(text, role, size, x + max(width - self.card.text.measure(text, role, size, slot).width, 0) / 2, middle, width, color, slot)

  @staticmethod
  def _picture(texture, x: float, y: float, side: float, radius: float) -> None:
    scale = texture.width / side
    for down, height, inset in pill_rows(side, radius):
      rl.draw_texture_pro(texture, rl.Rectangle(inset * scale, down * scale, (side - 2 * inset) * scale, height * scale),
                          rl.Rectangle(x + inset, y + down, side - 2 * inset, height), rl.Vector2(0, 0), 0, rl.WHITE)

  def _cover(self, x: float, y: float, side: float, radius: float) -> None:
    track = self.card.showing()
    texture = self.card._cover_texture() if track is not None and track.get("source") == "spotify" else None
    if texture is not None:
      self._picture(texture, x, y, side, radius)
      return
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, side, side), 2 * radius / side, 10, rl.Color(56, 44, 92, 255))
    _note(rl.Vector2(x + side / 2, y + side / 2), side / 60, ACCENT)

  def _thumb(self, url: str, x: float, y: float) -> None:
    held = self._thumbs.get(url)
    if held is None and (picture := self.feed.cover(url)) is not None:
      width, height, pixels = picture
      texture = rl.load_texture_from_image(rl.Image(None, width, height, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8))
      if texture.id:
        rl.update_texture(texture, pixels)
        rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        if len(self._thumbs) > 60:
          self._forget_thumbs()
        held = self._thumbs[url] = texture
    if held is not None:
      self._picture(held, x, y, THUMB, 10)
      return
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, THUMB, THUMB), .26, 8, rl.Color(255, 255, 255, 18))
    _note(rl.Vector2(x + THUMB / 2, y + THUMB / 2), 1.1, DIM)

  def _forget_thumbs(self) -> None:
    if self._thumbs and rl.is_window_ready():
      rl.rl_draw_render_batch_active()
      for texture in self._thumbs.values():
        rl.unload_texture(texture)
    self._thumbs = {}

  # The finger

  def _at(self, x: float, y: float) -> str:
    """What is under it."""
    if not self.open:
      box = self.pill()
      if not inside(box, x, y):
        return ""
      track = self.card.showing()
      if track is not None and track["status"] != ELSEWHERE:
        return next((name for name, spot in self._pill_buttons(box).items() if inside(spot, x, y)), "pill")
      return "pill"
    boxes = self._boxes
    if inside(boxes.get("back"), x, y):
      return "back"
    if "play_here" in boxes and inside(boxes["play_here"], x, y):
      return "play_here"
    names = ["shuffle", "previous", "play_pause", "next", "repeat", "seek"] if self.card.showing() is not None and "play_here" not in boxes else []
    names += ["up", "all"] if self.inside_list else [f"tab {name}" for name, _ in TABS]
    if (found := next((name for name in names if inside(boxes.get(name), x, y)), None)) is not None:
      return found
    if inside(boxes.get("list"), x, y):
      index = int((y - boxes["list"][1] + self.offset) // ROW)
      return f"row {index}" if 0 <= index < len(self.feed.browse(*self._looking()).items) else "list"
    return "nothing"

  def touch(self, kind: str, x: float, y: float) -> bool:
    """True while the pill or the player owns the gesture; the player owns all of them."""
    if kind == "cancel":
      claimed = self._press is not None
      self.cancel()
      return claimed
    now = self.clock()
    if kind == "down":
      name = self._at(x, y)
      self._press = (name, x, y) if name else None
      self._dragging, self._speed, self._last_y, self._last_at = False, 0.0, y, now
      if name in ("previous", "play_pause", "next", "shuffle", "repeat"):
        self.card.press(name)
      elif name == "seek":
        self._move_seek(x)
      return bool(name)
    if self._press is None:
      return self.open
    name, down_x, down_y = self._press
    if kind == "move":
      if name == "seek":
        self._move_seek(x)
      elif name.startswith("row") or name == "list":
        if not self._dragging and abs(y - down_y) > SLOP:
          self._dragging, self._last_y = True, y
        if self._dragging:
          passed = max(now - self._last_at, 1e-3)
          self.offset -= y - self._last_y
          self._speed = 0.6 * self._speed + 0.4 * min(max((self._last_y - y) / passed, -6000.0), 6000.0)
          self._last_y = y
      self._last_at = now
      return True
    dragged, self._press = self._dragging, None
    if dragged and now - self._last_at > 0.12:
      self._speed = 0.0  # it was held still before it was let go
    self._dragging = False
    self.card.release(None)
    if name == "seek":
      self._move_seek(x)
      share, self._seek = self._seek, None
      track = self.card.showing()
      if share is not None and track is not None and track.get("durationMs") and track.get("source") == "spotify":
        self.control("seek", {"positionMs": int(share * track["durationMs"])})
    elif not dragged and self._at(x, y) == name and (abs(x - down_x) < 4 * SLOP):
      self._tap(name, x)
    return True

  def _move_seek(self, x: float) -> None:
    left, _, width, _ = self._boxes["seek"]
    self._seek = min(max((x - left) / width, 0.0), 1.0)

  def cancel(self) -> None:
    self._press, self._dragging, self._seek = None, False, None
    self.card.release(None)

  def _look(self, tab: str | None = None, into: dict | None = None) -> None:
    self.tab, self.inside_list, self.pages, self.offset, self._speed = tab or self.tab, into, 1, 0.0, 0.0

  def _tap(self, name: str, x: float) -> None:
    track = self.card.showing() or {}
    if name == "pill":
      self.open, self._drawn_at = True, self.clock()
      self._look("queue" if track and track["status"] != ELSEWHERE else "recent")
    elif name == "back":
      self.close_player()
    elif name in ("previous", "play_pause", "next"):
      self.card.press(name)
      self.card.release(name)
      self.control(name, {})
    elif name == "shuffle" and track.get("shuffle") is not None:
      self.control("shuffle", {"enabled": not track["shuffle"]})
    elif name == "repeat" and track.get("repeat") in REPEAT_NEXT:
      self.control("repeat", {"mode": REPEAT_NEXT[track["repeat"]]})
    elif name == "play_here":
      self.control("activate", {})
    elif name.startswith("tab "):
      self._look(name[4:])
    elif name == "up":
      self._look()
    elif name == "all":
      self._start(self.inside_list)
    elif name.startswith("row "):
      self._choose(int(name[4:]), x)

  def _choose(self, index: int, x: float) -> None:
    items = self.feed.browse(*self._looking()).items
    if index >= len(items):
      return
    item, box = items[index], self._boxes["list"]
    if self._opens(item) and x < box[0] + box[2] - 112:
      self._look(into=item)
    elif self.tab == "queue" and not self.inside_list and index < SKIPS:
      self._playing = item["uri"]
      for _ in range(index + 1):
        self.feed.order("control", action="next", args={})
    elif self.inside_list:
      self._start(item, self.inside_list["uri"])
    else:
      self._start(item, "liked" if self.tab == "liked" else self.feed.player().within if self.tab == "queue" else "")

  def _start(self, item: dict, within: str = "") -> None:
    if self.feed.player().pairing:
      return  # nothing can play yet; what to do is written beside the list
    self._playing = item["uri"]
    self.card.press("next")
    self.card.release("next")  # it is busy until another song shows
    self.feed.order("open", uri=item["uri"], within=within)

  def close(self) -> None:
    self._forget_thumbs()
    self.feed.close()
