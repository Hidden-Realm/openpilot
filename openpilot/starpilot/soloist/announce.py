"""Makes the comma show up in the Spotify app's device list.

Soloist answers the search for Connect devices itself, but only when it can have UDP port 5353 for its own. On the comma
avahi holds that port, and then Soloist announces nothing and does not say so (github.com/spotify/soloist/issues/1). Its web
server, which the phone hands the account to, runs all the same. So avahi announces that one, on every local network the
comma is on: Wi-Fi, a phone's hotspot and the comma's own.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import threading
from collections.abc import Callable
from pathlib import Path

from openpilot.starpilot.galaxy import mdns
from openpilot.starpilot.galaxy.local_hostnames import lan_address

SERVICE = '_spotify-connect._tcp'
PATH = '/zc'
TEXT = (b'CPath=' + PATH.encode(), b'VERSION=1.0', b'Stack=SP')
EVERY = 3.0  # s between two looks at the networks and the player
REGISTERING, COLLISION = 1, 3  # states of avahi's entries: asking whether the name is free, and it is not
LISTEN = '0A'
LOOPBACK = ('0100007F', '00000000000000000000000001000000', '0000000000000000FFFF00000100007F')


def listening(pid: int, proc: Path = Path('/proc')) -> list[int]:
  """The TCP ports a process waits on for others, not those for the comma alone."""
  held = set()
  try:
    for entry in (proc / str(pid) / 'fd').iterdir():
      try:
        target = os.readlink(entry)
      except OSError:
        continue
      if target.startswith('socket:['):
        held.add(target[8:-1])
  except OSError:
    return []
  ports = set()
  for name in ('tcp', 'tcp6'):
    try:
      lines = (proc / str(pid) / 'net' / name).read_text().splitlines()[1:]
    except OSError:
      continue
    for line in lines:
      fields = line.split()
      if len(fields) > 9 and fields[3] == LISTEN and fields[9] in held:
        address, port = fields[1].rsplit(':', 1)
        if address not in LOOPBACK:
          ports.add(int(port, 16))
  return sorted(ports)


def describe(port: int, host: str = '127.0.0.1', timeout: float = 2.0) -> dict | None:
  """What Soloist's web server says about itself, or None when this is another port."""
  connection = http.client.HTTPConnection(host, port, timeout=timeout)
  try:
    connection.request('GET', f'{PATH}?action=getInfo')
    answer = json.loads(connection.getresponse().read(1 << 16))
    return answer if isinstance(answer, dict) and answer.get('deviceID') else None
  except (OSError, ValueError, http.client.HTTPException):
    return None
  finally:
    connection.close()


class Announcer:
  """Keeps avahi's entry the same as what runs. ``follow`` says which player that is; the work happens on a thread of its own."""

  def __init__(self, *, avahi: mdns.Avahi | None = None, addresses: Callable[[], dict[str, str]] = mdns.interface_addresses,
               index: Callable[[str], int] = socket.if_nametoindex, ports: Callable[[int], list[int]] = listening,
               ask: Callable[[int, str], dict | None] = describe, log: Callable[[str], None] = lambda line: None):
    self._avahi = avahi or mdns.Avahi()
    self._addresses, self._index, self._ports, self._ask, self._log = addresses, index, ports, ask, log
    self._wanted: tuple[int, str] | None = None
    self._found: tuple[int, int, str] | None = None  # the player's pid, its port, its device
    self._group: str | None = None
    self._entry: tuple | None = None
    self.problem = ''  # why it is not announced: network, player or avahi
    self._trouble = ''
    self._number = 1  # counted up when another device on the network has the name
    self._wake, self._stop = threading.Event(), threading.Event()
    self._thread: threading.Thread | None = None

  def follow(self, pid: int | None, name: str = '') -> None:
    wanted = (pid, name) if pid else None
    if wanted != self._wanted:
      self._wanted = wanted
      self._wake.set()

  def start(self) -> Announcer:
    self._thread = threading.Thread(target=self._run, name='spotify_announce', daemon=True)
    self._thread.start()
    return self

  def close(self) -> None:
    self._stop.set()
    self._wake.set()
    if self._thread is not None:
      self._thread.join(timeout=5)

  def _run(self) -> None:
    while not self._stop.is_set():
      self.step()
      self._wake.wait(EVERY)
      self._wake.clear()
    self._withdraw()
    self._avahi.close()

  def step(self) -> None:
    try:
      entry = self._current()
      state = self._avahi.state(self._group) if self._group is not None else mdns.ESTABLISHED
      lost = state not in (REGISTERING, mdns.ESTABLISHED)
      if entry is None or self._entry is None or entry[0] != self._entry[0]:
        self._number = 1
      elif state == COLLISION:
        self._number += 1
      if entry == self._entry and not lost:
        return
      self._withdraw()
      if entry is not None:
        self._publish(entry)
      self._trouble = ''
      if entry is not None:
        self.problem = ''
    except (OSError, mdns.AvahiError) as error:
      self._withdraw()
      self.problem = 'avahi'
      if str(error) != self._trouble:
        self._trouble = str(error)
        self._log(f'discovery: could not announce the comma: {error}')

  def _current(self) -> tuple | None:
    if self._wanted is None:
      self._found = None
      return None
    pid, name = self._wanted
    addresses = {link: address for link, address in sorted(self._addresses().items()) if lan_address(address)}
    if self._found is None or self._found[0] != pid:
      self._found = next(((pid, port, str(info['deviceID'])) for port in self._ports(pid) for host in ('127.0.0.1', *addresses.values())
                          if (info := self._ask(port, host)) is not None), None)
    if self._found is None:
      self.problem = 'player'
      return None
    networks = []
    for link, address in addresses.items():
      try:
        networks.append((link, self._index(link), address))
      except OSError:
        continue
    if not networks:
      self.problem = 'network'
      return None
    return name, self._found[1], self._found[2], tuple(networks)

  def _publish(self, entry: tuple) -> None:
    name, port, device, networks = entry
    name = name.encode()[:60].decode('utf-8', 'ignore')  # with a number a name may be 63 bytes
    # A name of its own with the address of each network, so the phone gets the one it can reach.
    host = f'starpilot-music-{hashlib.sha256(device.encode()).hexdigest()[:8]}.local'
    call, group = self._avahi.call, self._avahi.first('/', mdns.SERVER, 'EntryGroupNew', str)
    self._group = group
    while True:
      label = name if self._number == 1 else f'{name} {self._number}'
      try:
        for _, number, address in networks:
          call(group, mdns.ENTRY_GROUP, 'AddAddress', 'iiuss', (number, mdns.PROTO_INET, mdns.PUBLISH_NO_REVERSE, host, address))
          call(group, mdns.ENTRY_GROUP, 'AddService', 'iiussssqaay',
               (number, mdns.PROTO_INET, 0, label, SERVICE, 'local', host, port, list(TEXT)))
        call(group, mdns.ENTRY_GROUP, 'Commit')
        break
      except mdns.AvahiError as error:
        if not error.collision or self._number >= 9:
          raise
        self._number += 1
        call(group, mdns.ENTRY_GROUP, 'Reset')
    self._entry = entry
    self._log(f'discovery: announced on {", ".join(link for link, _, _ in networks)}')

  def _withdraw(self) -> None:
    group, self._group, self._entry = self._group, None, None
    if group is not None:
      self._avahi.free(group)
