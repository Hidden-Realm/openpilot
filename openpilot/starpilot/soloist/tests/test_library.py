"""The lists on the car screen: what was played here, and the owner's playlists after a sign-in."""
import json
import stat
import urllib.parse

import pytest

from openpilot.starpilot.soloist import client
from openpilot.starpilot.soloist.library import REDIRECT, Account, Library, Recent, Refused, entry
from openpilot.starpilot.soloist.paths import Layout

SONG, SONG2 = 'spotify:track:' + 'a1' * 11, 'spotify:track:' + 'b2' * 11
LIST = 'spotify:playlist:' + 'c3' * 11
COVER = 'https://i.scdn.co/image/abc'
CLIENT = '0123456789abcdef' * 2


class Spotify:
  """Answers like accounts.spotify.com and api.spotify.com."""

  def __init__(self):
    self.asked, self.valid, self.status = [], 'one', 200
    self.answers = {
      '/v1/me/playlists': {'items': [{'uri': LIST, 'name': 'Night\x00 Drive', 'owner': {'display_name': 'Someone'}, 'images': [
        {'url': COVER + 'large', 'width': 640}, {'url': COVER, 'width': 300}, {'url': COVER + 'tiny', 'width': 60}]}, None, {'uri': 'x'}], 'next': 'more'},
      f'/v1/playlists/{LIST[17:]}/items': {'items': [{'item': {'uri': SONG, 'name': 'First', 'artists': [{'name': 'A'}, {'name': 'B'}]}},
                                                     {'track': {'uri': SONG2, 'name': 'Second', 'album': {'images': [{'url': 'http://evil/x'}]}}}]},
      '/v1/me/tracks': {'items': [{'track': {'uri': SONG, 'name': 'First'}}, {'track': {'uri': SONG2, 'name': 'Second'}}]},
      '/v1/me/player/devices': {'devices': [{'id': 'd0', 'name': 'Phone'}, {'id': 'd1', 'name': 'StarPilot'}]},
      '/v1/me/player/play': {}}

  def __call__(self, request):
    parts = urllib.parse.urlsplit(request.full_url)
    self.asked.append((request.get_method(), parts.path, dict(urllib.parse.parse_qsl(parts.query)), request.data))
    if parts.path == '/api/token':
      form = dict(urllib.parse.parse_qsl(request.data.decode()))
      if form['grant_type'] == 'refresh_token' and form['refresh_token'] != 'refresh-' + self.valid:
        return 400, b'{"error": "invalid_grant"}'
      return 200, json.dumps({'access_token': 'access-' + self.valid, 'refresh_token': 'refresh-' + self.valid, 'expires_in': 3600}).encode()
    if request.get_header('Authorization') != 'Bearer access-' + self.valid:
      return 401, b''
    return self.status, json.dumps(self.answers[parts.path]).encode()


@pytest.fixture
def home(tmp_path):
  return Layout(tmp_path / 'soloist')


def signed_in(home, spotify):
  account = Account(home.account, fetch=spotify)
  asked = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(account.begin(f' {CLIENT.upper()} ')).query))
  assert asked['code_challenge_method'] == 'S256' and asked['redirect_uri'] == REDIRECT
  account.finish(f'{REDIRECT}?code=abc&state={asked["state"]}')
  return account


def test_the_sign_in_is_kept_privately_and_only_the_right_answer_finishes_it(home):
  spotify = Spotify()
  account = Account(home.account, fetch=spotify)
  with pytest.raises(Refused):
    account.begin('no such thing')
  with pytest.raises(Refused):
    account.finish(f'{REDIRECT}?code=abc&state=x')
  account.begin(CLIENT)
  for address in ('', None, f'{REDIRECT}?code=abc&state=other', f'{REDIRECT}?error=access_denied', 'https://['):
    with pytest.raises((Refused, ValueError)):
      account.finish(address)
  assert not spotify.asked and not account.signed_in
  account = signed_in(home, spotify)
  assert account.signed_in and stat.S_IMODE(home.account.stat().st_mode) == 0o600
  assert 'refresh' not in json.dumps(account.public())
  assert Account(home.account, fetch=spotify).signed_in
  account.forget()
  assert not home.account.exists() and not Account(home.account).signed_in


def test_lists_are_fetched_aside_and_shown_when_asked_again(home):
  spotify, waiting, now = Spotify(), [], [0.0]
  library = Library(home, account=signed_in(home, spotify), run=waiting.append, clock=lambda: now[0])
  assert library.show('playlists')['state'] == 'loading' and library.show('playlists')['state'] == 'loading' and len(waiting) == 1
  waiting.pop()()
  found = library.show('playlists')
  assert found['state'] == 'ready' and found['more'] and not waiting
  assert found['items'] == [{'uri': LIST, 'name': 'Night Drive', 'by': 'Someone', 'art': COVER, 'kind': 'playlist'}]
  library.show('items', LIST)
  waiting.pop()()
  assert [(song['name'], song['by'], song['art']) for song in library.show('items', LIST)['items']] == [('First', 'A, B', ''), ('Second', '', '')]
  spotify.status, now[0] = 429, 1000.0
  assert library.show('playlists')['items'] == found['items']  # the old one while it is fetched again
  waiting.pop()()
  assert library.show('playlists')['state'] == 'failed' and 'wait' in library.show('playlists')['message']
  for wrong in (('nothing',), ('items', 'spotify:user:x'), ('items',), ('playlists', '', -1), ('playlists', LIST)):
    with pytest.raises(ValueError):
      library.show(*wrong)


def test_a_new_access_is_fetched_when_the_old_one_ends_and_a_withdrawn_one_signs_out(home):
  spotify = Spotify()
  account = signed_in(home, spotify)
  account._access = 'old'
  assert account.call('/me/playlists')['items']
  spotify.valid = 'two'
  with pytest.raises(Refused):
    account.call('/me/playlists')
  assert not account.signed_in and not home.account.exists()


def test_a_song_goes_on_with_its_list_only_on_this_device(home):
  spotify = Spotify()
  library = Library(home, account=signed_in(home, spotify), run=lambda work: work())
  assert library.play(SONG2, LIST, 'StarPilot')
  method, path, query, body = spotify.asked[-1]
  assert (method, path, query) == ('PUT', '/v1/me/player/play', {'device_id': 'd1'})
  assert json.loads(body) == {'context_uri': LIST, 'offset': {'uri': SONG2}}
  library.show('liked')
  assert library.play(SONG2, 'liked', 'StarPilot') and json.loads(spotify.asked[-1][3]) == {'uris': [SONG2]}
  assert not library.play(SONG, LIST, 'Elsewhere') and not library.play(SONG, 'spotify:user:x', 'StarPilot')
  assert not Library(home, account=Account(home.root / 'none')).play(SONG, LIST, 'StarPilot')


def test_what_was_played_here_is_remembered_once_and_the_newest_first(home):
  recent = Recent(home.recent)
  player = {'active': True, 'status': 'playing', 'context': {'uri': LIST, 'name': 'Night Drive', 'by': '', 'art': ''},
            'track': {'uri': SONG, 'title': 'First', 'artists': 'A', 'artwork': COVER}}
  recent.note(player)
  recent.note(player | {'track': player['track'] | {'artwork': COVER + 'next'}})  # the next song of the same list
  assert recent.items == [entry(LIST, 'Night Drive', '', COVER)]
  recent.note(player | {'context': None})
  recent.note(player | {'context': {'uri': 'spotify:user:x:collection', 'name': 'Liked'}})
  recent.note(player | {'status': 'paused', 'context': None, 'track': {'uri': SONG2, 'title': 'Second'}})
  recent.note({})
  assert [item['uri'] for item in Recent(home.recent).items] == [SONG, LIST]
  library = Library(home)
  assert len(library.show('recent')['items']) == 2 and library.show('playlists')['state'] == 'signin'
  library.forget()
  assert not home.recent.exists() and Recent(home.recent).items == []


def test_the_player_says_what_plays_and_what_comes_next():
  def song(uri, name):
    return {'uri': uri, 'entity_type': 'track', 'decorations': {'identity': {'name': name}}}
  state = client.PlayerState()
  state.apply({'type': 'playback_state', 'status': 'playing', 'item': song(SONG, 'First'), 'is_active': True,
               'context': {'uri': LIST, 'entity_type': 'playlist', 'decorations': {'identity': {'name': 'Night Drive'}}}})
  assert state.value['context'] == {'uri': LIST, 'name': 'Night Drive', 'by': '', 'art': ''} and state.value['track']['uri'] == SONG
  state.apply({'type': 'queue_changed', 'upcoming': [{'uid': '1', 'source': 'context', 'item': song(SONG2, 'Second')}, None, {'item': None}]})
  assert [track['title'] for track in state.queue] == ['Second'] and 'queue' not in state.value
  state.apply({'type': 'queue_changed', 'upcoming': 'x'})
  assert state.queue == []
  assert client.commands('open', {'uri': LIST}) == [{'type': 'command', 'command': 'play', 'uri': LIST}]
  assert client.commands('queue', {})[0]['command'] == 'get_queue'
  for wrong in ('spotify:artist:' + 'a1' * 11, 'file:///etc/passwd', 3):
    with pytest.raises(ValueError):
      client.commands('open', {'uri': wrong})
  with pytest.raises(ValueError):
    client.commands('enqueue', {'uri': LIST})
