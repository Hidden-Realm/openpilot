import subprocess
import sys

from openpilot.starpilot.galaxy.mdns import AvahiError
from openpilot.starpilot.soloist.announce import Announcer, describe, listening

PLAYER = """
import http.server, json, socket
inside = socket.create_server(('127.0.0.1', 0))
class Handler(http.server.BaseHTTPRequestHandler):
  def do_GET(self):
    self.send_response(200)
    self.end_headers()
    self.wfile.write(json.dumps({'deviceID': 'a device'} if self.path == '/zc?action=getInfo' else {}).encode())
  def log_message(self, *_): pass
server = http.server.HTTPServer(('0.0.0.0', 0), Handler)
print(server.server_port, flush=True)
server.serve_forever()
"""


class FakeAvahi:
  def __init__(self, taken=()):
    self.taken, self.groups, self.services, self.status, self.down = taken, 0, {}, 2, False

  def first(self, _path, _interface, _member, _kind):
    if self.down:
      raise OSError('no avahi')
    self.groups += 1
    self.services[f'/{self.groups}'] = []
    return f'/{self.groups}'

  def call(self, path, _interface, member, _signature=None, body=()):
    if member == 'AddService':
      if body[3] in self.taken:
        raise AvahiError('org.freedesktop.Avahi.CollisionError')
      self.services[path].append(body)
    elif member == 'Reset':
      self.services[path].clear()

  def state(self, _group): return self.status
  def free(self, group): self.services.pop(group, None)
  def close(self): pass

  @property
  def seen(self): return [(body[0], body[3], body[7]) for group in self.services.values() for body in group]


def make(avahi, addresses):
  return Announcer(avahi=avahi, addresses=lambda: addresses, index={'wlan0': 3, 'galaxy0': 7}.__getitem__, ports=lambda pid: [pid + 1, pid + 2],
                   ask=lambda port, _host: {'deviceID': 'x'} if port % 2 == 0 else None)


def test_the_players_port_is_found_among_its_sockets():
  with subprocess.Popen([sys.executable, '-c', PLAYER], stdout=subprocess.PIPE) as player:
    try:
      port = int(player.stdout.readline())
      assert listening(player.pid) == [port]
      assert describe(port) == {'deviceID': 'a device'}
    finally:
      player.kill()
  assert describe(port) is None and listening(player.pid) == []


def test_it_is_announced_on_every_local_network_and_follows_them_and_the_player():
  avahi, addresses = FakeAvahi(), {'wlan0': '192.168.1.5', 'galaxy0': '172.31.254.1', 'ppp0': '100.70.1.2'}
  announcer = make(avahi, addresses)
  announcer.step()
  assert avahi.seen == []
  announcer.follow(9, 'comma')
  announcer.step()
  assert avahi.seen == [(7, 'comma', 10), (3, 'comma', 10)]
  announcer.step()
  assert avahi.groups == 1  # nothing changed, nothing done
  del addresses['galaxy0']
  announcer.follow(11, 'comma')
  announcer.step()
  assert avahi.seen == [(3, 'comma', 12)]
  addresses.clear()
  announcer.step()
  assert avahi.seen == [] and announcer.problem == 'network'
  addresses['wlan0'] = '10.0.0.4'
  announcer.step()
  assert avahi.seen and announcer.problem == ''
  announcer.follow(None)
  announcer.step()
  assert avahi.seen == []


def test_a_name_in_use_gets_a_number_and_a_restarted_avahi_is_told_again():
  avahi = FakeAvahi(taken=('comma',))
  announcer = make(avahi, {'wlan0': '192.168.1.5'})
  announcer.follow(9, 'comma')
  announcer.step()
  assert avahi.seen == [(3, 'comma 2', 10)]
  avahi.status = 3  # another device answered later
  announcer.step()
  assert avahi.seen == [(3, 'comma 3', 10)]
  avahi.status, avahi.down = 4, True
  announcer.step()
  assert announcer.problem == 'avahi'
  avahi.status, avahi.down = 2, False
  announcer.step()
  assert len(avahi.seen) == 1 and announcer.problem == ''
