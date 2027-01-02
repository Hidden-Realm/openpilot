"""A comma whose USB cable carries two things at once, on a USB/IP server, for a Windows PC without one.

Interface 0 is the rear camera's: what ``jetlink-root.sh gadget --rear`` makes of the comma's MTP function, with the descriptors of its
kernel (Linux 4.9, f_mtp.c) and the answers of its configfs. Interface 1 is Jetlink's, from Jetlink's own emulated comma
(``windows/emulated_comma.py`` of its repository). Behind the rear camera's are the two calls that the comma's program uses,
``read`` and ``write``, so that the program itself can run on it (``lines.CableLine``).
"""
from __future__ import annotations

from collections import deque
import os
import struct

from emulated_comma import EPIPE, IN, OUT, STRINGS, EmulatedComma, _endpoint, _exactly, _text, ms_os, trace

REAR_IN, REAR_OUT, REAR_EVENTS = 2, 2, 3
REAR_GUID = "{B7C54A0E-61D2-4E0B-9F3A-2D9C6E1F8A47}"
SERIAL, NAME = 3, 5
WRITES = 8  # that the kernel holds before a further one waits


def _property(name: str, value: str) -> bytes:
  """An extended property as composite.c fills it in."""
  name_data, value_data = ((text + "\0").encode("utf-16-le") for text in (name, value))
  data = (struct.pack("<IIH", 14 + len(name_data) + len(value_data), 1, len(name_data)) + name_data + struct.pack("<I", len(value_data)) + value_data)
  return struct.pack("<IHHH", 10 + len(data), 0x0100, 5, 1) + data


def _rear_descriptors() -> bytes:
  def end(address: int, kind: int, packet: int, interval: int = 0, burst: int = 0, each: int = 0) -> bytes:
    return struct.pack("<BBBBHB", 7, 5, address, kind, packet, interval) + struct.pack("<BBBBH", 6, 0x30, burst, 0, each)
  return (struct.pack("<BBBBBBBBB", 9, 4, 0, 0, 3, 0xFF, 0xFF, 0, NAME) + end(0x80 | REAR_IN, 2, 1024, 0, 15) + end(REAR_OUT, 2, 1024, 0, 15)
          + end(0x80 | REAR_EVENTS, 3, 28, 6, 0, 28))


class Cable(EmulatedComma):
  def __init__(self, port: int = 3240, serial: str = "emulated", rear: bool = True):
    self.serial, self.rear = serial, rear
    self.written: deque[bytes] = deque()
    self.rear_reads: deque[tuple[int, int]] = deque()
    self.events: deque[tuple[int, int]] = deque()
    self.rear_heard: deque[bytes] = deque()
    super().__init__(port)

  # What the comma's program does with /dev/mtp_usb

  def read(self, size: int) -> bytes:
    with self.lock:
      self.lock.wait_for(lambda: self.configured)
      self.lock.wait_for(lambda: self.rear_heard or not self.configured)
      if not self.configured:
        raise OSError(5, "the cable is out")
      data = self.rear_heard.popleft()
      if len(data) > size:
        self.rear_heard.appendleft(data[size:])
      return data[:size]

  def write(self, data: bytes) -> int:
    with self.lock:
      if not self.configured:
        raise OSError(19, "the cable is out")
      self.lock.wait_for(lambda: len(self.written) < WRITES or not self.configured)
      if not self.configured:
        raise OSError(5, "the cable is out")
      self.written.append(data)
      if len(data) % 1024 == 0:
        self.written.append(b"")
      self._deliver()
      return len(data)

  # The USB side

  def _number(self) -> int:
    return 0x0114 if self.rear else 0x0102

  def _device(self) -> bytes:
    return (b"/sys/devices/emulated/usb1/1-1".ljust(256, b"\0") + b"1-1".ljust(32, b"\0")
            + struct.pack(">IIIHHHBBBBBB", 1, 2, 5, 0x1209, 0x0001, self._number(), 0, 0, 0, 0, 1, 1 + self.rear))

  def _forget(self) -> None:
    super()._forget()
    for line in (self.written, self.rear_reads, self.events, self.rear_heard):
      line.clear()

  def _descriptors(self) -> dict[int, bytes]:
    device = struct.pack("<BBHBBBBHHHBBBB", 18, 1, 0x0320, 0, 0, 0, 9, 0x1209, 0x0001, self._number(), 1, 2, SERIAL, 1)
    link = struct.pack("<BBBBBBBBB", 9, 4, int(self.rear), 0, 2, 0xFF, 0xFF, 0xFF, 0) + _endpoint(OUT) + _endpoint(IN)
    body = _rear_descriptors() + link if self.rear else link
    config = struct.pack("<BBHBBBBB", 9, 2, 9 + len(body), 1 + self.rear, 1, 4, 0xC0, 1) + body
    caps = struct.pack("<BBBI", 7, 16, 2, 2) + struct.pack("<BBBBHBBH", 10, 16, 3, 0, 0xE, 1, 1, 0x1F4)
    return {1: device, 2: config, 15: struct.pack("<BBHB", 5, 15, 5 + len(caps), 2) + caps}

  def _control(self, setup: bytes, data: bytes) -> bytes | None:
    kind, request, value, index, _ = struct.unpack("<BBHHH", setup)
    if kind & 0x60 == 0x40 and kind & 0x80 and self.rear:
      if index == 4:
        names = b"".join(struct.pack("<BB8s8s6x", number, 1, b"WINUSB", b"") for number in (0, 1))
        return struct.pack("<IHHB7x", 16 + len(names), 0x0100, 4, 2) + names
      return ms_os(index) if value & 0xFF else _property("DeviceInterfaceGUID", REAR_GUID)
    if request == 6 and kind & 0x60 == 0 and value >> 8 != 3:
      return self._descriptors().get(value >> 8)
    if request == 6 and value == 0x300 | SERIAL:
      return _text(self.serial)
    if request == 6 and value == 0x300 | NAME:
      return _text("MTP")
    answer = super()._control(setup, data)
    if request == 9:
      self._deliver()
    return answer

  def _command(self, conn) -> None:
    head = _exactly(conn, 48)
    command, seq, _, inward, ep = struct.unpack(">IIIII", head[:20])
    if command == 2:
      victim, = struct.unpack(">I", head[20:24])
      with self.lock:
        found = False
        for line in (self.reads, self.rear_reads, self.events):
          for read in [read for read in line if read[0] == victim]:
            line.remove(read)
            found = True
        conn.sendall(struct.pack(">IIIIIi24x", 4, seq, 0, 0, 0, -104 if found else 0))
      return
    length, = struct.unpack(">i", head[24:28])
    data = _exactly(conn, length) if not inward and length else b""
    with self.lock:
      if ep == 0:
        answer = self._control(head[40:48], data)
        trace("control", head[40:48].hex(), length, "->", "stall" if answer is None else answer[:length].hex())
        self._reply(conn, seq, 0 if answer is not None else EPIPE, (answer or b"")[:length] if inward else b"", len(data))
      elif inward and ep == REAR_IN and self.rear:
        self.rear_reads.append((seq, length))
        self._deliver()
      elif inward and ep == REAR_EVENTS and self.rear:
        self.events.append((seq, length))
      elif inward:
        self.reads.append((seq, length))
        self._give()
      else:
        if ep == REAR_OUT and self.rear:
          self.rear_heard.append(data)
        else:
          self.heard += data
        self._reply(conn, seq, 0, b"", len(data))
        self.lock.notify_all()

  def _deliver(self) -> None:
    while self.written and self.rear_reads and self.conn is not None:
      seq, _ = self.rear_reads.popleft()
      self._reply(self.conn, seq, 0, self.written.popleft(), 0)
      self.lock.notify_all()


class Device:
  """``os.open``, ``os.read`` and ``os.write`` of /dev/mtp_usb, for a program that only knows files."""
  NUMBER = 1 << 20

  def __init__(self, cable: Cable):
    self.cable = cable
    self._read, self._write = os.read, os.write

  def read(self, file: int, size: int) -> bytes:
    return self.cable.read(size) if file == self.NUMBER else self._read(file, size)

  def write(self, file: int, data: bytes) -> int:
    return self.cable.write(data) if file == self.NUMBER else self._write(file, data)


assert STRINGS[1] == "zoompilot"
