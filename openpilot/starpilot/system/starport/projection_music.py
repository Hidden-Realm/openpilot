"""What the car screen's music player shows beside the song itself: lists to choose from and their covers.

Everything that waits, for the music service or the network, happens on this feed's own threads. The drawing thread takes
finished lists and small finished pictures, and only while somebody looks at them.
"""
import io
import queue
import threading
import time
from typing import NamedTuple

from openpilot.starpilot.soloist import now_playing
from openpilot.starpilot.soloist.paths import Layout
from openpilot.starpilot.system.starport.projection_now_playing import ARTWORK_TIMEOUT, MAX_ARTWORK_BYTES, image_type

IDLE = 1.0  # s between looks at the player's state
WAITS, STAYS = 0.4, 3.0  # s until a list is asked for again: while it is fetched, and once it is there
PAGES = 10  # of a list, at most
COVER = 96  # pixels of a small cover
COVERS = 80  # kept


class Shown(NamedTuple):
  """A list. ``state`` is loading, ready, signin or failed."""
  section: str = ''
  uri: str = ''
  state: str = 'loading'
  message: str = ''
  items: tuple = ()
  more: bool = False
  signed_in: bool = False


class Player(NamedTuple):
  on: bool = False  # Spotify, or a phone's music, is set up and running
  phone: bool = False
  ready: bool = False  # signed in, so that it plays what it is told
  name: str = ''  # of this player among the owner's devices
  message: str = ''
  pairing: str = ''  # what is missing before it can play: 'pick' this device in Spotify, or a key that is not 'refused'
  within: str = ''  # the list that is playing


def read_player(layout: Layout) -> Player:
  status = now_playing._published(layout.status, None)
  if status is None:
    return Player()
  player = status.get('player') if isinstance(status.get('player'), dict) else {}
  phone = str(status.get('state', '')).startswith(('phone', 'waiting_phone')) or (status.get('nowPlaying') or {}).get('source') == 'phone'
  pairing = ('refused' if status.get('refused') else 'pick') if status.get('state') == 'pairing' else ''
  return Player(True, phone, bool(player.get('connected') and player.get('loggedIn')), str(player.get('deviceName') or '')[:40],
                str(status.get('message') or '')[:120], pairing, str((player.get('context') or {}).get('uri') or ''))


def small_cover(data: bytes) -> tuple[int, int, bytes]:
  from PIL import Image
  with Image.open(io.BytesIO(data)) as image:
    image.draft('RGB', (2 * COVER, 2 * COVER))
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.convert('RGBA').resize((COVER, COVER), Image.Resampling.BILINEAR, (left, top, left + side, top + side))
    return COVER, COVER, image.tobytes()


def fetch_cover(url: str) -> tuple[int, int, bytes] | None:
  import urllib.request
  if not now_playing.artwork_url(url):
    return None
  with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'starpilot-car-screen'}), timeout=ARTWORK_TIMEOUT) as response:
    if not now_playing.artwork_url(response.geturl()):
      return None
    data = response.read(MAX_ARTWORK_BYTES + 1)
  return small_cover(data) if len(data) <= MAX_ARTWORK_BYTES and image_type(data) else None


def call(command: str, **payload) -> dict:
  from openpilot.starpilot.galaxy.spotify_setup import SpotifyClient
  return SpotifyClient().call(command, **payload)


class MusicFeed:
  def __init__(self, layout: Layout | None = None, *, call=call, fetch=fetch_cover, clock=time.monotonic, threads: bool = True):
    self.layout = layout or Layout.default()
    self._call, self._fetch, self._clock, self._threads = call, fetch, clock, threads
    self._lock = threading.Lock()
    self._wake = threading.Event()
    self._stop = threading.Event()
    self._enabled = False
    self._player = Player()
    self._wanted: tuple[str, str, int] | None = None
    self._shown = Shown()
    self._asked = -1e9
    self._orders: queue.SimpleQueue = queue.SimpleQueue()
    self._covers: dict[str, tuple[int, int, bytes] | None] = {}
    self._missing: queue.LifoQueue = queue.LifoQueue()  # what is looked at now comes first
    self._thread = self._painter = None

  # The drawing thread

  def set_enabled(self, enabled: bool) -> None:
    self._enabled = enabled
    if enabled and self._thread is None and self._threads:
      self._thread = threading.Thread(target=self._run, name='aa-music', daemon=True)
      self._thread.start()

  def player(self) -> Player:
    return self._player

  def browse(self, section: str = '', uri: str = '', pages: int = 1) -> Shown:
    """Look at a list, or at none."""
    wanted = (section, uri, min(pages, PAGES)) if section else None
    if wanted != self._wanted:
      with self._lock:
        if wanted is None or self._wanted is None or wanted[:2] != self._wanted[:2]:
          self._shown = Shown(section, uri)
        self._wanted, self._asked = wanted, -1e9
      self._wake.set()
    return self._shown

  def order(self, command: str, **payload) -> None:
    """Something to do, once: in order, and without waiting for it here."""
    self._orders.put((command, payload))
    self._wake.set()

  def cover(self, url: str) -> tuple[int, int, bytes] | None:
    if not url:
      return None
    if url not in self._covers:
      if len(self._covers) >= COVERS:
        self._covers.clear()
      self._covers[url] = None
      self._missing.put(url)
      if self._painter is None and self._threads:
        self._painter = threading.Thread(target=self._paint, name='aa-music-covers', daemon=True)
        self._painter.start()
    return self._covers.get(url)

  # Its own

  def step(self) -> float:
    """One round; how long to wait for the next."""
    if not self._enabled and self._orders.empty():
      return IDLE
    while True:
      try:
        command, payload = self._orders.get_nowait()
      except queue.Empty:
        break
      try:
        self._call(command, **payload)
      except Exception:
        pass  # the song on the screen simply does not change
      self._asked = -1e9
    self._player = read_player(self.layout)
    with self._lock:
      wanted, asked = self._wanted, self._asked
    if wanted is None:
      return IDLE
    now = self._clock()
    wait = WAITS if self._shown.state == 'loading' else STAYS
    if now - asked < wait:
      return min(wait - (now - asked), IDLE)
    self._ask(wanted)
    with self._lock:
      if self._wanted == wanted:
        self._asked = self._clock()
    return WAITS if self._shown.state == 'loading' else IDLE

  def _ask(self, wanted: tuple[str, str, int]) -> None:
    section, uri, pages = wanted
    items, state, message, more, signed_in = [], 'ready', '', False, False
    try:
      for page in range(pages):
        found = self._call('library', section=section, uri=uri, page=page)
        items += found['items']
        state, message, more, signed_in = found['state'], found['message'], found['more'], found['signedIn']
        if state != 'ready' or not more:
          break
    except Exception as error:
      state, message = 'failed', str(error)[:120] or 'Spotify did not answer'
    if state == 'loading' and items:
      state = 'ready' if len(items) >= len(self._shown.items) and pages > 1 else state
    with self._lock:
      if self._wanted == wanted:
        self._shown = Shown(section, uri, state, message, tuple(items), more, signed_in)

  def _run(self) -> None:
    while not self._stop.is_set():
      wait = self.step()
      self._wake.wait(wait)
      self._wake.clear()

  def _paint(self) -> None:
    while not self._stop.is_set():
      try:
        self.paint(self._missing.get(timeout=1.0))
      except queue.Empty:
        continue

  def paint(self, url: str) -> None:
    if url not in self._covers:
      return
    try:
      picture = self._fetch(url)
    except Exception:
      picture = None
    if url in self._covers:
      self._covers[url] = picture

  def close(self) -> None:
    self._stop.set()
    self._wake.set()
    for thread in (self._thread, self._painter):
      if thread is not None:
        thread.join(timeout=2)
