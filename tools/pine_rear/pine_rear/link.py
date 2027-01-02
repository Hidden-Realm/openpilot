"""Finds the comma, tells it what the rear camera sees, and hears from it how the car moves.

It looks at Jetlink's USB cable first and then on the Wi-Fi, and goes on looking whenever the comma is gone. Everything here runs on
threads of its own: whoever has something to tell leaves it with ``tell`` and never waits, and only the newest is sent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import socket
import threading
import time

from openpilot.starpilot.pine.rear import protocol
from pine_rear import VERSION

GREET = 3.0  # s for the comma to answer
QUIET = 3.0  # s without a word after which it is looked for again
AGAIN = 1.0  # s between two looks
ALIVE = 0.5  # s without anything to tell after which it says so
WAIT = 0.2  # s
ASKED_FOR = 0.6  # s the Wi-Fi is listened to for an answer


@dataclass(frozen=True)
class State:
  """For people. ``what`` is one of looking, connected, code, busy, version and lost."""
  what: str = "looking"
  over: str = ""
  why: str = ""


class WifiLine:
  over = "Wi-Fi"

  def __init__(self, address: str, port: int = protocol.PORT):
    self._sock = socket.create_connection((address, port), timeout=GREET)
    self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    self._sock.settimeout(WAIT)

  def read(self) -> bytes:
    try:
      data = self._sock.recv(1 << 16)
    except TimeoutError:
      return b""
    if not data:
      raise OSError("the comma hung up")
    return data

  def write(self, message: dict) -> bool:
    self._sock.sendall(protocol.pack(message))
    return True

  def close(self) -> None:
    self._sock.close()


def ask_around(port: int = protocol.PORT, seconds: float = ASKED_FOR, everybody: str = "255.255.255.255") -> str | None:
  """The address of a comma on the same Wi-Fi that listens for a rear camera."""
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as line:
    line.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    line.settimeout(seconds)
    try:
      line.sendto(protocol.ASK, (everybody, port))
      while True:
        answer, (address, _) = line.recvfrom(256)
        if answer.startswith(protocol.ANSWER):
          return address
    except OSError:
      return None


class Link:
  def __init__(self, heard: Callable[[dict, float], None], *, code: str = "", address: str = "", cable: Callable | None = None,
               wifi: bool = True, clock: Callable[[], float] = time.monotonic):
    self._heard, self._clock = heard, clock
    self.code, self.address, self.wifi = code, address, wifi
    self._cable = cable or open_cable
    self.state = State()
    self._lock = threading.Condition()
    self._newest: dict | None = None
    self._line = None
    self._over = False
    self.sent = 0
    self._threads = [threading.Thread(target=work, daemon=True, name=name) for work, name in ((self._run, "link"), (self._write, "link out"))]
    for thread in self._threads:
      thread.start()

  def tell(self, seen: dict) -> None:
    """A report (protocol.clean); the last one that was not sent yet is forgotten for it. ``taken`` in it is when its picture was taken."""
    with self._lock:
      self._newest = seen
      self._lock.notify_all()

  def _open(self):
    try:
      line = self._cable()
    except PermissionError as error:
      self.state = State("busy", "cable", str(error))
      return None
    except OSError as error:
      self.state = State("lost", "cable", str(error))
      return None
    if line is not None or not self.wifi:
      return line
    address = self.address or ask_around()
    if address:
      try:
        return WifiLine(address)
      except OSError as error:
        self.state = State("lost", "Wi-Fi", str(error))
    return None

  def _run(self) -> None:
    while not self._over:
      line = self._open()
      if line is None:
        if self.state.what == "connected":
          self.state = State()
        self._pause(AGAIN)
        continue
      why = ""
      try:
        reader = self._greet(line)
        if reader is not None:
          with self._lock:
            self._line = line
          self.state = State("connected", line.over)
          self._listen(line, reader)
      except (OSError, ValueError) as error:
        why = str(error)
      finally:
        with self._lock:
          self._line = None
        line.close()
      if self.state.what == "connected":
        self.state = State("lost", line.over, why)
      self._pause(AGAIN)

  def _pause(self, seconds: float) -> None:
    until = self._clock() + seconds
    while not self._over and (left := until - self._clock()) > 0:
      time.sleep(min(left, 0.1))

  def _greet(self, line):
    """A reader for what the comma says, once it knows us; None when it does not want to."""
    reader = protocol.Reader(strict=False)
    line.write({})  # ends whatever the last program left unfinished on the cable
    line.write({"hello": protocol.VERSION, "app": f"rear camera {VERSION}"})
    until = self._clock() + GREET
    while self._clock() < until and not self._over:
      for message in reader.feed(line.read()):
        if message.get("yes"):
          return reader
        if message.get("no") == "version":
          self.state = State("version", line.over)
          return None
        if message.get("no") == "code":
          self.state = State("code", line.over, "wrong")
          self._pause(GREET)
          return None
        if "nonce" in message:
          if not protocol.plain(self.code):
            self.state = State("code", line.over, "missing")
            return None
          line.write({"proof": protocol.proof(self.code, str(message["nonce"]))})
    raise OSError("the comma does not answer")

  def _listen(self, line, reader) -> None:
    last = self._clock()
    while not self._over:
      messages = reader.feed(line.read())
      now = self._clock()
      if messages:
        last = now
      elif now - last > QUIET:
        raise OSError("the comma went quiet")
      for message in messages:
        if "v" in message:
          self._heard(message, now)

  def _write(self) -> None:
    while not self._over:
      with self._lock:
        self._lock.wait_for(lambda: self._newest is not None and self._line is not None or self._over, ALIVE)
        newest, self._newest, line = self._newest, None, self._line
      if line is None:
        if newest is not None:
          time.sleep(0.02)
        continue
      try:
        if newest is None:
          line.write({"here": 1})
        else:
          taken = newest.pop("taken", None)
          old = max(self._clock() - taken, 0.0) if taken is not None else 0.0
          self.sent += line.write({"seen": {**newest, "old": round(old, 4)}})
      except OSError:
        time.sleep(0.05)  # the other thread finds out why

  def close(self) -> None:
    self._over = True
    with self._lock:
      self._lock.notify_all()
    for thread in self._threads:
      thread.join(2.0)


def open_cable():
  """The cable, when the comma is on it; PermissionError when another copy of this program has it."""
  from pine_rear import usb_link
  path = usb_link.find()
  return usb_link.UsbLine(path) if path else None
