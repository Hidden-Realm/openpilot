"""The music pill and the player: what a tap does, and that neither waits for anything."""
from types import SimpleNamespace as NS
import json

import pytest

from openpilot.starpilot.pine.arrange import pill_place
from openpilot.starpilot.pine.music import ROW, Music, color_of, cut
from openpilot.starpilot.soloist.paths import Layout
from openpilot.starpilot.system.starport.projection_music import MusicFeed, Shown

VIEWPORT = 1920, 1080
TRACK = {"source": "spotify", "status": "playing", "title": "First", "artist": "A", "durationMs": 200_000, "position": {"ms": 50_000, "at": 0, "speed": 0.0},
         "shuffle": False, "repeat": "off"}


def rows(kind="track", count=40):
  return [{"uri": f"spotify:{kind}:{number:022d}", "name": f"Song {number}", "by": "", "art": "", "kind": kind} for number in range(count)]


class Card:
  fonts = text = None

  def __init__(self, track):
    self.track, self.busy, self.artwork = track, [], ("", None)

  def showing(self):
    return self.track

  def press(self, name):
    pass

  def release(self, name):
    if name:
      self.busy.append(name)


class Service:
  """The music service at the other end of its socket."""

  def __init__(self):
    self.asked, self.signed_in, self.kind, self.state = [], True, "track", "ready"

  def __call__(self, command, **payload):
    self.asked.append((command, payload))
    if command != "library":
      return {"ok": True}
    return {"state": self.state, "message": "", "items": rows(self.kind) if self.state == "ready" else [], "more": True, "signedIn": self.signed_in}


@pytest.fixture
def rig(tmp_path):
  layout, service, now, sent = Layout(tmp_path), Service(), [0.0], []
  layout.runtime.mkdir(parents=True)

  def status(**player):
    layout.status.write_text(json.dumps({"state": "playing", "message": "", "player": {"connected": True, "loggedIn": True, "deviceName": "StarPilot",
                                                                                       "context": {"uri": rows("playlist")[3]["uri"]}} | player}))
  status()
  feed = MusicFeed(layout, call=service, fetch=lambda url: (1, 1, b"abcd"), clock=lambda: now[0], threads=False)
  feed.set_enabled(True)
  music = Music(Card(dict(TRACK)), feed, lambda action, args: sent.append((action, args)), VIEWPORT, clock=lambda: now[0], now_ms=lambda: 0.0)
  feed.step()

  def tap(name, at=0.5):
    box = music._boxes[name] if music.open else {"pill": music.pill(), **music._pill_buttons(music.pill())}[name]
    drag((box[0] + at * box[2], box[1] + box[3] / 2))

  def drag(*path):
    assert music.touch("down", *path[0]) or not music.open
    for spot in path[1:]:
      now[0] += 0.02
      music.touch("move", *spot)
    music.touch("up", *path[-1])
    music._boxes = music._places()
    music.feed.browse(*music._looking()) if music.open else None
    now[0] += 5.0
    feed.step()
  return NS(music=music, feed=feed, service=service, sent=sent, tap=tap, drag=drag, now=now, status=status)


def test_the_pill_controls_the_song_and_opens_the_player(rig):
  for name in ("previous", "play_pause", "next"):
    rig.tap(name)
  assert [action for action, _ in rig.sent] == ["previous", "play_pause", "next"] and not rig.music.open
  assert not rig.music.touch("down", 100, 500)  # the road beside it still turns
  rig.tap("pill", 0.2)
  assert rig.music.open and rig.music.tab == "queue"
  assert rig.music.touch("down", 5, 5) and rig.music.touch("up", 5, 5)  # nothing falls through the player
  rig.tap("back")
  assert not rig.music.open and rig.feed.browse().section == "" and rig.music._places()["back"] == pill_place(VIEWPORT)


def test_without_music_there_is_no_pill(rig):
  rig.music.card.track = None
  assert rig.music.pill()[2] < 600  # a small one that offers to choose
  rig.feed.layout.status.unlink()
  rig.feed.step()
  assert rig.music.pill() is None and not rig.music.touch("down", 960, 980)


def test_before_it_is_paired_it_says_what_to_do(rig):
  state = json.loads(rig.feed.layout.status.read_text())
  state["player"]["loggedIn"] = False
  for refused, words in ((False, "Pick StarPilot"), (True, "API key")):
    rig.feed.layout.status.write_text(json.dumps(state | {"state": "pairing", "refused": refused, "message": "long"}))
    rig.feed.step()
    assert not rig.feed.player().ready and words in rig.music._pairing()[1]
  rig.status()
  rig.feed.step()
  assert rig.feed.player().pairing == ""


def test_seeking_is_sent_once_when_the_finger_lifts(rig):
  rig.tap("pill", 0.2)
  left, top, width, height = rig.music._boxes["seek"]
  rig.drag((left + 10, top + 20), (left + 0.3 * width, top + 90), (left + 0.75 * width, top + 200))
  assert rig.sent == [("seek", {"positionMs": 150_000})]
  rig.tap("repeat")
  rig.tap("shuffle")
  assert rig.sent[1:] == [("repeat", {"mode": "context"}), ("shuffle", {"enabled": True})]


def row(rig, index, at=0.4):
  left, top, width, _ = rig.music._boxes["list"]
  rig.drag((left + at * width, top + (index + 0.5) * ROW - rig.music.offset))


def orders(rig):
  return [(command, payload) for command, payload in rig.service.asked if command != "library"]


def test_what_a_tap_in_each_list_plays(rig):
  rig.tap("pill", 0.2)
  row(rig, 1)
  assert orders(rig) == [("control", {"action": "next", "args": {}})] * 2  # the second to come
  rig.service.asked.clear()
  rig.tap("tab liked")
  row(rig, 2)
  assert orders(rig) == [("open", {"uri": rows()[2]["uri"], "within": "liked"})] and rig.music.card.busy[-1] == "next"
  rig.service.asked.clear()
  rig.service.kind = "playlist"
  rig.tap("tab playlists")
  row(rig, 1, 0.97)  # its play button
  lists = rows("playlist")
  assert orders(rig) == [("open", {"uri": lists[1]["uri"], "within": ""})]
  rig.service.kind = "track"
  row(rig, 1)
  assert rig.music.inside_list == lists[1] and rig.feed.browse(*rig.music._looking()).uri == lists[1]["uri"]
  rig.service.asked.clear()
  row(rig, 4)
  rig.tap("all")
  assert orders(rig) == [("open", {"uri": rows()[4]["uri"], "within": lists[1]["uri"]}), ("open", {"uri": lists[1]["uri"], "within": ""})]
  rig.tap("up")
  assert rig.music.inside_list is None and rig.music.tab == "playlists"


def test_without_the_sign_in_a_list_is_played_as_a_whole(rig):
  rig.service.signed_in, rig.service.kind = False, "playlist"
  rig.tap("pill", 0.2)
  rig.tap("tab recent")
  row(rig, 0)
  assert orders(rig) == [("open", {"uri": rows("playlist")[0]["uri"], "within": ""})] and rig.music.inside_list is None


def test_a_finger_that_moves_scrolls_and_plays_nothing(rig):
  rig.tap("pill", 0.2)
  rig.tap("tab liked")
  rig.service.asked.clear()
  left, top, _, _ = rig.music._boxes["list"]
  rig.drag(*((left + 90, top + 600 - 40 * step) for step in range(10)))
  assert 250 < rig.music.offset <= 360 and rig.music._speed > 500 and not orders(rig)
  rig.music.touch("down", left + 90, top + 100)
  assert rig.music._speed == 0
  assert rig.music.touch("cancel", 0, 0) and not orders(rig)


def test_an_alert_that_needs_the_driver_closes_it(rig):
  rig.tap("pill", 0.2)
  rig.music.draw_player(NS(alert=NS(critical=False, user_prompt=True, size="mid")))
  assert not rig.music.open


def test_the_feed_asks_only_while_somebody_looks(rig):
  feed, service, now = rig.feed, rig.service, rig.now
  service.asked.clear()
  for _ in range(5):
    now[0] += 10.0
    feed.step()
  assert not service.asked
  service.state = "loading"
  assert feed.browse("liked") == Shown("liked") and feed.step() < 1.0
  service.state = "ready"
  now[0] += 1.0
  feed.step()
  assert len(feed.browse("liked").items) == 40 and feed.browse("liked").more
  service.asked.clear()
  feed.browse("liked", "", 3)
  assert len(feed.browse("liked", "", 3).items) == 40  # still there while more of it comes
  feed.step()
  assert [payload["page"] for _, payload in service.asked] == [0, 1, 2]

  def broken(*args, **kwargs):
    raise RuntimeError("Spotify isn't running")
  feed._call = broken
  feed.browse("recent")
  feed.step()
  assert feed.browse("recent").state == "failed" and "running" in feed.browse("recent").message
  feed.set_enabled(False)
  assert feed.step() == 1.0


def test_covers_come_from_the_music_service_only_and_on_their_own_time(rig):
  asked = []
  rig.feed._fetch = lambda url: asked.append(url) or (1, 1, b"abcd")
  assert rig.feed.cover("https://i.scdn.co/image/a") is None and not asked
  rig.feed.paint(rig.feed._missing.get_nowait())
  assert rig.feed.cover("https://i.scdn.co/image/a") == (1, 1, b"abcd") and rig.feed.cover("") is None
  from openpilot.starpilot.system.starport.projection_music import fetch_cover
  assert fetch_cover("https://example.com/a.jpg") is None


def test_lines_are_cut_and_colors_are_dark():
  assert cut(len, "short", 10) == "short" and cut(len, "a long line of words", 10) == "a long..."
  red, green, blue = color_of((32, 32, bytes((250, 40, 40, 255)) * 1024))
  assert red > 3 * green and red <= 92 and color_of(None)[0] < 60
