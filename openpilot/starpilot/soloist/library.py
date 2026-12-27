"""What there is to choose from on the car screen: what comes next, what was played here, and the owner's playlists.

Soloist's own interface plays a playlist, an album or a song when told its address, and says what comes next, but cannot
list anybody's playlists. Two things fill that gap. What was started from a phone is remembered here, on the comma only.
And whoever wants all playlists and liked songs signs in to Spotify's Web API once, through Galaxy, with an app of their own
from the same developer page that the Soloist key comes from. That sign-in is kept in one private file, is never shown
again or logged, and goes away with the rest of Spotify.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from openpilot.starpilot.soloist.client import PLAYABLE, artwork_url
from openpilot.starpilot.soloist.paths import Layout, private_dir

RECENT = 30
PAGE = 50
KEEP = 300.0  # s a list is shown again without asking
RETRY = 20.0  # s after a failure
SONGS_AT_ONCE = 100  # of the liked ones, which have no address of their own to play
MAX_ANSWER = 4 * 1024 * 1024
MAX_TEXT = 120
CLIENT_ID = re.compile(r'[0-9a-f]{32}')
REDIRECT = 'http://127.0.0.1:8321/callback'
AUTHORIZE, TOKEN, API = 'https://accounts.spotify.com/authorize', 'https://accounts.spotify.com/api/token', 'https://api.spotify.com/v1'
SCOPES = 'playlist-read-private playlist-read-collaborative user-library-read user-read-playback-state user-modify-playback-state'
SECTIONS = ('queue', 'recent', 'playlists', 'liked', 'items')
SIGN_IN = 'Sign in to Spotify in Galaxy to see this'


def text(value: object) -> str:
  return ''.join(ch for ch in value if ch.isprintable())[:MAX_TEXT].strip() if isinstance(value, str) else ''


def entry(uri: object, name: object, by: object = '', art: object = '', kind: str = '') -> dict | None:
  if not isinstance(uri, str) or not (found := PLAYABLE.fullmatch(uri)) or not text(name):
    return None
  return {'uri': uri, 'name': text(name), 'by': text(by), 'art': artwork_url(art), 'kind': kind or found[1]}


def _write(path: Path, value: object) -> None:
  private_dir(path.parent)
  temporary = path.with_name(f'.{path.name}.tmp')
  temporary.unlink(missing_ok=True)
  with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as out:
    json.dump(value, out)
  os.replace(temporary, path)


def _read(path: Path):
  try:
    return json.loads(path.read_text())
  except (OSError, ValueError):
    return None


class Recent:
  """The playlists, albums and songs that were started on this comma, the newest first."""

  def __init__(self, path: Path):
    self.path = path
    found = _read(path)
    self.items = [kept for item in (found if isinstance(found, list) else [])[:RECENT] if isinstance(item, dict) and
                  (kept := entry(item.get('uri'), item.get('name'), item.get('by'), item.get('art')))]

  def note(self, player: dict) -> None:
    """From a snapshot of the player."""
    if not player.get('active') or player.get('status') != 'playing':
      return
    context, track = player.get('context') or {}, player.get('track') or {}
    item = entry(context.get('uri'), context.get('name'), context.get('by'), context.get('art') or track.get('artwork')) or \
      (entry(track.get('uri'), track.get('title'), track.get('artists'), track.get('artwork')) if not context.get('uri') else None)
    if item is None or self.items and self.items[0]['uri'] == item['uri'] and (self.items[0] == item or not context.get('art')):
      return
    self.items = [item, *(other for other in self.items if other['uri'] != item['uri'])][:RECENT]
    try:
      _write(self.path, self.items)
    except OSError:
      pass

  def forget(self) -> None:
    self.items = []
    self.path.unlink(missing_ok=True)


class Refused(RuntimeError):
  """With words for the driver."""


def _fetch(request: urllib.request.Request) -> tuple[int, bytes]:
  try:
    with urllib.request.urlopen(request, timeout=10) as response:
      return response.status, response.read(MAX_ANSWER)
  except urllib.error.HTTPError as error:
    with error:
      return error.code, error.read(64 * 1024)


class Account:
  """The sign-in to Spotify's Web API, by its flow for apps that cannot keep a secret (PKCE)."""

  def __init__(self, path: Path, *, fetch: Callable = _fetch, clock: Callable[[], float] = time.monotonic):
    self.path, self.fetch, self.clock = path, fetch, clock
    saved = _read(path)
    self.saved = saved if isinstance(saved, dict) and isinstance(saved.get('refresh'), str) and \
      CLIENT_ID.fullmatch(str(saved.get('clientId'))) else None
    self._access, self._until = '', 0.0
    self._asked: tuple[str, str, str] | None = None  # client id, state and verifier of a sign-in under way
    self._lock = threading.Lock()

  @property
  def signed_in(self) -> bool:
    return self.saved is not None

  def public(self) -> dict:
    return {'signedIn': self.signed_in, 'redirect': REDIRECT}

  def begin(self, client_id: object) -> str:
    """The page on which Spotify asks the owner."""
    client_id = client_id.strip().lower() if isinstance(client_id, str) else ''
    if not CLIENT_ID.fullmatch(client_id):
      raise Refused('Paste the Client ID of your Spotify app: 32 letters and digits')
    state, verifier = secrets.token_urlsafe(16), secrets.token_urlsafe(64)
    self._asked = client_id, state, verifier
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()
    return f'{AUTHORIZE}?' + urllib.parse.urlencode({'client_id': client_id, 'response_type': 'code', 'redirect_uri': REDIRECT, 'state': state,
                                                     'scope': SCOPES, 'code_challenge_method': 'S256', 'code_challenge': challenge})

  def finish(self, address: object) -> None:
    """``address`` is where Spotify sent the owner's browser, which nothing answers at: the code is in it."""
    if self._asked is None:
      raise Refused('Start the sign-in again')
    client_id, state, verifier = self._asked
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(address.strip()).query) if isinstance(address, str) and len(address) < 4096 else {}
    if query.get('error'):
      raise Refused('Spotify says the sign-in was not allowed')
    if not query.get('code') or query.get('state') != [state]:
      raise Refused('Copy the whole address of the page that did not load, starting with http://127.0.0.1')
    answer = self._token({'grant_type': 'authorization_code', 'code': query['code'][0], 'redirect_uri': REDIRECT, 'client_id': client_id,
                          'code_verifier': verifier})
    if not isinstance(answer.get('refresh_token'), str):
      raise Refused('Spotify did not finish the sign-in. Try again')
    self._asked = None
    self._keep(client_id, answer)

  def forget(self) -> None:
    self.saved, self._access, self._asked = None, '', None
    self.path.unlink(missing_ok=True)

  def _keep(self, client_id: str, answer: dict) -> None:
    refresh = answer.get('refresh_token') or (self.saved or {}).get('refresh')
    if self.saved is None or self.saved['refresh'] != refresh:
      self.saved = {'clientId': client_id, 'refresh': refresh}
      _write(self.path, self.saved)
    self._access = str(answer.get('access_token') or '')
    self._until = self.clock() + float(answer.get('expires_in') or 3600) - 60

  def _token(self, form: dict) -> dict:
    status, body = self.fetch(urllib.request.Request(TOKEN, urllib.parse.urlencode(form).encode(),
                                                     {'Content-Type': 'application/x-www-form-urlencoded'}))
    try:
      answer = json.loads(body) if body else {}
    except ValueError:
      answer = {}
    if status == 400 and form['grant_type'] == 'refresh_token' and answer.get('error') == 'invalid_grant':
      self.forget()
      raise Refused(SIGN_IN)
    if status != 200 or not isinstance(answer, dict):
      raise Refused(f'Spotify refused the sign-in ({status})')
    return answer

  def call(self, path: str, *, method: str = 'GET', body: dict | None = None, **query) -> dict:
    with self._lock:
      if self.saved is None:
        raise Refused(SIGN_IN)
      for again in (False, True):
        if again or not self._access or self.clock() > self._until:
          self._keep(self.saved['clientId'], self._token({'grant_type': 'refresh_token', 'refresh_token': self.saved['refresh'],
                                                         'client_id': self.saved['clientId']}))
        address = f'{API}{path}' + (f'?{urllib.parse.urlencode(query)}' if query else '')
        status, answer = self.fetch(urllib.request.Request(address, json.dumps(body).encode() if body is not None else None, {
          'Authorization': f'Bearer {self._access}', 'Content-Type': 'application/json'}, method=method))
        if status != 401:
          break
    if status == 429:
      raise Refused('Spotify asks to wait a moment')
    if status not in (200, 202, 204):
      raise Refused('Spotify does not show this list' if status in (403, 404) else f'Spotify answered with an error ({status})')
    try:
      found = json.loads(answer) if answer else {}
    except ValueError:
      found = {}
    return found if isinstance(found, dict) else {}


def _art(entity: dict) -> str:
  """The smallest cover that is not tiny."""
  images = [image for image in entity.get('images') or [] if isinstance(image, dict)]
  images.sort(key=lambda image: (image.get('width') or 640) if (image.get('width') or 640) >= 150 else 10_000)
  return images[0].get('url', '') if images else ''


def _song(track: object) -> dict | None:
  if not isinstance(track, dict):
    return None
  by = ', '.join(artist['name'] for artist in track.get('artists') or [] if isinstance(artist, dict) and isinstance(artist.get('name'), str))
  return entry(track.get('uri'), track.get('name'), by, _art(track.get('album') or track))


class Library:
  def __init__(self, layout: Layout, *, account: Account | None = None, clock: Callable[[], float] = time.monotonic,
               run: Callable[[Callable[[], None]], None] | None = None):
    self.recent = Recent(layout.recent)
    self.account = account or Account(layout.account)
    self.clock = clock
    self._run = run or (lambda work: threading.Thread(target=work, name='spotify_library', daemon=True).start())
    self._lists: dict[tuple, dict] = {}  # by section, address and page
    self._lock = threading.Lock()

  # What the car screen asks

  def show(self, section: object, uri: object = '', page: object = 0) -> dict:
    """At once: what is known of a list. What is not is being fetched, and there when asked again."""
    if section not in SECTIONS or type(page) is not int or not 0 <= page < 200 or not isinstance(uri, str) or \
       (section == 'items') != bool(PLAYABLE.fullmatch(uri)):
      raise ValueError('Unknown list')
    signed_in = self.account.signed_in
    if section == 'recent':
      return {'state': 'ready', 'message': '', 'items': list(self.recent.items), 'more': False, 'signedIn': signed_in}
    if not signed_in:
      return {'state': 'signin', 'message': SIGN_IN, 'items': [], 'more': False, 'signedIn': False}
    key, now, wanted = (section, uri, page), self.clock(), False
    with self._lock:
      held = self._lists.get(key)
      if held is None or held['state'] != 'loading' and now - held['at'] > (KEEP if held['state'] == 'ready' else RETRY):
        wanted, old = True, held['items'] if held is not None else []
        held = self._lists[key] = {'state': 'loading', 'message': '', 'items': old, 'more': False, 'at': now}
        if len(self._lists) > 40:
          del self._lists[min(self._lists, key=lambda other: self._lists[other]['at'])]
    if wanted:
      self._run(lambda: self._load(key))
    with self._lock:
      held = self._lists.get(key, held)
      return {name: held[name] for name in ('state', 'message', 'items', 'more')} | {'signedIn': True}

  def _load(self, key: tuple) -> None:
    try:
      items, more = self._ask(*key)
      found = {'state': 'ready', 'message': '', 'items': items, 'more': more}
    except Refused as error:
      found = {'state': 'failed', 'message': str(error), 'items': [], 'more': False}
    except Exception:  # no network, or an answer in another shape
      found = {'state': 'failed', 'message': 'Spotify could not be reached', 'items': [], 'more': False}
    with self._lock:
      self._lists[key] = found | {'at': self.clock()}

  def _ask(self, section: str, uri: str, page: int) -> tuple[list[dict], bool]:
    call, at = self.account.call, {'limit': PAGE, 'offset': page * PAGE}
    if section == 'playlists':
      answer = call('/me/playlists', **at)
      items = [entry(item.get('uri'), item.get('name'), (item.get('owner') or {}).get('display_name'), _art(item))
               for item in answer.get('items') or [] if isinstance(item, dict)]
    elif section == 'liked':
      answer = call('/me/tracks', **at)
      items = [_song(item.get('track') or item.get('item')) for item in answer.get('items') or [] if isinstance(item, dict)]
    else:
      _, kind, number = uri.split(':')
      if kind not in ('playlist', 'album'):
        return [], False
      answer = call(f'/playlists/{number}/items' if kind == 'playlist' else f'/albums/{number}/tracks', **at)
      rows = [item for item in answer.get('items') or [] if isinstance(item, dict)]
      items = [_song(item.get('item') or item.get('track')) for item in rows] if kind == 'playlist' else [_song(item) for item in rows]
    return [item for item in items if item is not None], bool(answer.get('next'))

  # What it plays

  def play(self, uri: str, within: str, device: str) -> bool:
    """A song and then what follows it in its list, which only the Web API can. False leaves it to Soloist, which plays that song."""
    if not self.account.signed_in or not PLAYABLE.fullmatch(uri) or within != 'liked' and not PLAYABLE.fullmatch(within):
      return False
    if within == 'liked':
      with self._lock:
        songs = [item['uri'] for key in sorted(key for key in self._lists if key[0] == 'liked') for item in self._lists[key]['items']]
      at = songs.index(uri) if uri in songs else -1
      body = {'uris': songs[at:at + SONGS_AT_ONCE]} if at >= 0 else {'uris': [uri]}
    else:
      body = {'context_uri': within, 'offset': {'uri': uri}}
    try:
      devices = self.account.call('/me/player/devices').get('devices') or []
      number = next((item.get('id') for item in devices if isinstance(item, dict) and item.get('name') == device), None)
      if not number:
        return False
      self.account.call('/me/player/play', method='PUT', body=body, device_id=number)
    except (Refused, OSError, ValueError):
      return False
    return True

  def forget(self) -> None:
    """Another account."""
    self.recent.forget()
    self.sign_out()

  def sign_out(self) -> None:
    self.account.forget()
    with self._lock:
      self._lists.clear()
