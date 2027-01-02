"""Which graphics cards this computer has, by their numbers in Windows (DXGI), which DirectML uses too."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys

SOFTWARE = 2  # DXGI_ADAPTER_FLAG_SOFTWARE
BASIC = 0x1414, 0x8C  # Microsoft's stand-in for a card, which does not always say that it is one
MOST = 8


@dataclass(frozen=True)
class Card:
  number: int
  name: str
  memory: int  # bytes of its own: little or none for one that is part of the processor


class _Guid(ctypes.Structure):
  _fields_ = (("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8))


class _Description(ctypes.Structure):
  """DXGI_ADAPTER_DESC1"""
  _fields_ = (("name", ctypes.c_wchar * 128), ("vendor", ctypes.c_uint32), ("device", ctypes.c_uint32), ("sub_system", ctypes.c_uint32),
              ("revision", ctypes.c_uint32), ("video_memory", ctypes.c_size_t), ("system_memory", ctypes.c_size_t), ("shared_memory", ctypes.c_size_t),
              ("luid", ctypes.c_uint32 * 2), ("flags", ctypes.c_uint32))


FACTORY = _Guid(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))  # IDXGIFactory1
RELEASE, GET_DESCRIPTION, ENUM_ADAPTERS = 2, 10, 12  # where they stand in the tables of IUnknown, IDXGIAdapter1 and IDXGIFactory1


def _call(thing: ctypes.c_void_p, place: int, *kinds):
  table = ctypes.cast(thing, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
  method = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *kinds)(table[place])
  return lambda *values: method(thing, *values)


def cards() -> list[Card] | None:
  """Real ones, in Windows' order; None when that cannot be told."""
  if sys.platform != "win32":
    return None
  found = []
  try:
    factory = ctypes.c_void_p()
    if ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(FACTORY), ctypes.byref(factory)) < 0:
      return None
    for number in range(MOST):
      adapter = ctypes.c_void_p()
      if _call(factory, ENUM_ADAPTERS, ctypes.c_uint32, ctypes.c_void_p)(number, ctypes.byref(adapter)) < 0:
        break
      about = _Description()
      if _call(adapter, GET_DESCRIPTION, ctypes.c_void_p)(ctypes.byref(about)) >= 0 and not about.flags & SOFTWARE and (about.vendor, about.device) != BASIC:
        found.append(Card(number, about.name.strip(), int(about.video_memory)))
      _call(adapter, RELEASE)()
    _call(factory, RELEASE)()
  except (AttributeError, OSError):
    return None
  return found
