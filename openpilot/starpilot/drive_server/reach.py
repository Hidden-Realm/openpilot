"""Where the drive page may be opened: the networks the comma is on together with the driver's phone.

* home Wi-Fi, or the phone's own hotspot, once the comma has joined it;
* the comma's Galaxy hotspot, and its plain tethering;
* the USB cable to an iPad or iPhone that runs Jetlink, by far the fastest.

Never the car's Android Auto network, mobile data or the internet. The driver can also turn off the first (pine/settings.py).
"""

from __future__ import annotations

import fcntl
from ipaddress import IPv4Address, ip_network
import socket
import struct

from openpilot.starpilot.pine import settings

PRIVATE = tuple(ip_network(value) for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
WIFI = ("wlan0", "eth0")
HOTSPOTS = {"172.31.254.1": "Comma hotspot", "192.168.43.1": "Comma tethering", "192.168.60.1": "Jetlink cable"}
# The name Galaxy answers to on every one of those networks (galaxy/mdns.py), with a number when a house has several.
NAMES = ("galaxy.local", *(f"galaxy-{number}.local" for number in range(2, 10)))
_SIOCGIFADDR = 0x8915


def private(address: str) -> bool:
  try:
    return any(IPv4Address(address) in network for network in PRIVATE)
  except ValueError:
    return False


def _address(interface: str) -> str:
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    return socket.inet_ntoa(fcntl.ioctl(sock.fileno(), _SIOCGIFADDR, struct.pack("256s", interface.encode()))[20:24])


def on_wifi() -> tuple[str, ...]:
  """The comma's own address on Wi-Fi or Ethernet, asked again every time: it changes with the network."""
  found = []
  for interface in WIFI:
    try:
      address = _address(interface)
    except OSError:
      continue  # not there, or no address yet
    if private(address):
      found.append(address)
  return tuple(found)


def allowed(here: str, host: str, port: int) -> bool:
  """Was this page opened on a shared network, under the comma's address or name? A page of any other name could be a
  website that has itself pointed at the comma, to read the drives with the phone's help."""
  name, _, asked = host.rpartition(":")
  if not name:
    name, asked = host, "80"
  if asked != str(port) or name.lower().rstrip(".") not in (here, *NAMES):
    return False
  return here in HOTSPOTS or here in on_wifi() and settings.read()["drives"]
