"""The two ways to the rear camera's computer, as the comma uses them: a TCP connection, and the USB cable."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import os
import queue
import socket
import threading
import time

from openpilot.starpilot.pine.rear import protocol

SENDS = 1 << 18  # bytes the computer may be behind
AGAIN = 2.0  # s between two looks for the cable's interface, which is there once Jetlink has set it up
BUFFER = 16384  # bytes the kernel takes at a time


class SocketLine:
  """A computer on Wi-Fi."""
  strict = True
  over = "Wi-Fi"

  def __init__(self, sock: socket.socket):
    self.sock = sock
    self._out = b""
    sock.setblocking(False)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

  def fileno(self) -> int:
    return self.sock.fileno()

  def hear(self) -> bytes:
    """Raises OSError once the other end has hung up."""
    try:
      data = self.sock.recv(1 << 16)
    except (BlockingIOError, InterruptedError):
      return b""
    if not data:
      raise OSError("it hung up")
    return data

  def say(self, message: dict, droppable: bool = False) -> None:
    """Raises OSError when it does not listen any more. What is ``droppable`` is left out while it is still busy with the last one."""
    if droppable and self._out:
      return
    self._out += protocol.pack(message)
    if len(self._out) > SENDS:
      raise OSError("it does not listen")
    self.push()

  def push(self) -> None:
    try:
      if self._out:
        self._out = self._out[self.sock.send(self._out):]
    except (BlockingIOError, InterruptedError):
      pass

  def close(self) -> None:
    self.sock.close()


class CableLine:
  """The interface on Jetlink's cable: a kernel device that only knows how to wait, so two threads do that.

  The device is the kernel's MTP function (jetlink-root.sh). A read waits for the cable and then for the computer. A write waits
  once eight were not taken, which is when no program on the computer reads them. Both end with an error when the cable is
  pulled, and the same device goes on when it is back."""
  strict = False
  over = "cable"

  def __init__(self, path: str = protocol.DEVICE, opener: Callable[[str], int] | None = None):
    self._path, self._open = path, opener or (lambda path: os.open(path, os.O_RDWR))
    self._device: int | None = None
    self._heard: deque[bytes] = deque()
    self._next: queue.Queue[bytes] = queue.Queue(2)
    self._awake, self._wake = socket.socketpair()
    self._awake.setblocking(False)
    self._wake.setblocking(False)
    self._over = False
    for work in (self._read, self._write):
      threading.Thread(target=work, daemon=True).start()

  def fileno(self) -> int:
    return self._awake.fileno()

  def _read(self) -> None:
    while not self._over:
      if self._device is None:
        try:
          self._device = self._open(self._path)
        except OSError:
          time.sleep(AGAIN)
          continue
      try:
        data = os.read(self._device, BUFFER)
      except OSError:  # the cable was pulled, or Jetlink sets its end up anew
        time.sleep(0.1)
        continue
      if not data:
        time.sleep(0.1)
      elif len(self._heard) < 64:
        self._heard.append(data)
        try:
          self._wake.send(b"!")
        except OSError:
          pass  # full: it is awake already

  def _write(self) -> None:
    while not self._over:
      data = self._next.get()
      if self._device is not None and data:
        try:
          os.write(self._device, data)
        except OSError:
          time.sleep(0.05)

  def hear(self) -> bytes:
    try:
      self._awake.recv(4096)
    except BlockingIOError:
      pass
    data = b""
    while self._heard:
      data += self._heard.popleft()
    return data

  def say(self, message: dict, droppable: bool = False) -> None:
    while True:
      try:
        return self._next.put_nowait(protocol.packet(message))
      except queue.Full:
        if droppable:
          return
      try:
        self._next.get_nowait()  # what was still waiting was meant for a program that is gone
      except queue.Empty:
        pass

  def push(self) -> None:
    pass

  def close(self) -> None:
    """Only with the program: the computer may call again on the same cable."""

  def end(self) -> None:
    self._over = True
