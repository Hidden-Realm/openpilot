"""The comma at the other end of Jetlink's USB cable, through Windows' own WinUSB driver.

The comma's gadget has an interface for this program beside Jetlink's, and tells Windows which driver it wants, so nothing is installed.
Windows lets one program at a time open an interface: this one never touches Jetlink's. Only ctypes.
"""

from __future__ import annotations

import ctypes
import sys
import threading

from openpilot.starpilot.pine.rear import protocol

READ = 1 << 16  # bytes; at most what eight of the comma's messages have
WAIT = 200  # ms a read waits before it looks whether it should stop
WRITE_WAIT = 500  # ms
ERROR_SEM_TIMEOUT = 121
TAKEN = (5, 32)  # access denied, sharing violation: another copy of this program has it
GENERIC_READ_WRITE, SHARE_READ_WRITE, OPEN_EXISTING = 0xC0000000, 3, 3
FILE_FLAG_OVERLAPPED = 0x40000000
PRESENT = 0  # CM_GET_DEVICE_INTERFACE_LIST_PRESENT
TIMEOUT_POLICY, AUTO_SUSPEND = 3, 0x81
BULK = 2


class GUID(ctypes.Structure):
  _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

  @classmethod
  def read(cls, text: str) -> GUID:
    a, b, c, d, e = text.strip("{}").split("-")
    return cls(int(a, 16), int(b, 16), int(c, 16), (ctypes.c_ubyte * 8)(*bytes.fromhex(d + e)))


class Interface(ctypes.Structure):
  _fields_ = [(name, ctypes.c_ubyte) for name in ("bLength", "bDescriptorType", "bInterfaceNumber", "bAlternateSetting", "bNumEndpoints",
                                                  "bInterfaceClass", "bInterfaceSubClass", "bInterfaceProtocol", "iInterface")]


class Pipe(ctypes.Structure):
  _fields_ = [("kind", ctypes.c_int), ("id", ctypes.c_ubyte), ("packet", ctypes.c_ushort), ("interval", ctypes.c_ubyte)]


def _windows():
  kernel, config, usb = (ctypes.WinDLL(name, use_last_error=True) for name in ("kernel32", "cfgmgr32", "winusb"))
  kernel.CreateFileW.restype = ctypes.c_void_p
  kernel.CreateFileW.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)
  kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
  handle, byte, number, pointer = ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_uint32, ctypes.c_void_p
  usb.WinUsb_Initialize.argtypes = (handle, pointer)
  usb.WinUsb_Free.argtypes = (handle,)
  usb.WinUsb_QueryInterfaceSettings.argtypes = (handle, byte, pointer)
  usb.WinUsb_QueryPipe.argtypes = (handle, byte, byte, pointer)
  usb.WinUsb_SetPipePolicy.argtypes = (handle, byte, number, number, pointer)
  usb.WinUsb_SetPowerPolicy.argtypes = (handle, number, number, pointer)
  usb.WinUsb_ReadPipe.argtypes = usb.WinUsb_WritePipe.argtypes = (handle, byte, pointer, number, pointer, pointer)
  return kernel, config, usb


def find() -> str | None:
  """Where the comma's interface is, when it is plugged in and its rear camera is switched on."""
  if sys.platform != "win32":
    return None
  _, config, _ = _windows()
  guid, path = GUID.read(protocol.GUID), ctypes.create_unicode_buffer(1024)
  if config.CM_Get_Device_Interface_ListW(ctypes.byref(guid), None, path, len(path), PRESENT) != 0:
    return None
  return path.value or None


class UsbLine:
  """One open interface. ``read`` and ``write`` may be used from two threads."""
  over = "cable"

  def __init__(self, path: str):
    self._kernel, _, self._usb = _windows()
    self._handle = ctypes.c_void_p()
    self._lock = threading.Lock()
    self._file = self._kernel.CreateFileW(path, GENERIC_READ_WRITE, SHARE_READ_WRITE, None, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, None)
    if self._file in (None, ctypes.c_void_p(-1).value):
      self._file = None
      error = self._error("opening the cable")
      raise PermissionError(str(error)) if ctypes.get_last_error() in TAKEN else error
    try:
      self._check(self._usb.WinUsb_Initialize(self._file, ctypes.byref(self._handle)), "opening the cable")
      face, pipe = Interface(), Pipe()
      self._check(self._usb.WinUsb_QueryInterfaceSettings(self._handle, 0, ctypes.byref(face)), "looking at the cable")
      self._in = self._out = 0
      for number in range(face.bNumEndpoints):
        self._check(self._usb.WinUsb_QueryPipe(self._handle, 0, number, ctypes.byref(pipe)), "looking at the cable")
        if pipe.kind == BULK and pipe.id & 0x80:
          self._in = pipe.id
        elif pipe.kind == BULK:
          self._out = pipe.id
      if not self._in or not self._out:
        raise OSError("the comma's interface has no way in and out")
      for end, wait in ((self._in, WAIT), (self._out, WRITE_WAIT)):
        value = ctypes.c_uint32(wait)
        self._check(self._usb.WinUsb_SetPipePolicy(self._handle, end, TIMEOUT_POLICY, 4, ctypes.byref(value)), "setting up the cable")
      off = ctypes.c_ubyte(0)
      self._usb.WinUsb_SetPowerPolicy(self._handle, AUTO_SUSPEND, 1, ctypes.byref(off))
    except OSError:
      self.close()
      raise
    self._buffer = ctypes.create_string_buffer(READ)

  @staticmethod
  def _error(what: str) -> OSError:
    code = ctypes.get_last_error()
    return OSError(f"{what}: {ctypes.FormatError(code).strip()} ({code})")

  def _check(self, good: int, what: str) -> None:
    if not good:
      raise self._error(what)

  def read(self) -> bytes:
    """What has come, or nothing after a moment. Raises OSError once the cable is out."""
    done = ctypes.c_uint32()
    if self._usb.WinUsb_ReadPipe(self._handle, self._in, self._buffer, READ, ctypes.byref(done), None):
      return self._buffer.raw[:done.value]
    if ctypes.get_last_error() == ERROR_SEM_TIMEOUT:
      return b""
    raise self._error("reading from the comma")

  def write(self, message: dict) -> bool:
    """Whether the comma took it. Raises OSError once the cable is out."""
    data = protocol.packet(message)
    done = ctypes.c_uint32()
    if self._usb.WinUsb_WritePipe(self._handle, self._out, data, len(data), ctypes.byref(done), None):
      return True
    if ctypes.get_last_error() == ERROR_SEM_TIMEOUT:
      return False  # nobody reads on the comma now
    raise self._error("telling the comma")

  def close(self) -> None:
    with self._lock:
      if self._handle:
        self._usb.WinUsb_Free(self._handle)
        self._handle = ctypes.c_void_p()
      if self._file is not None:
        self._kernel.CloseHandle(self._file)
        self._file = None
