"""Starting with Windows, staying awake while the comma listens, and being open only once."""

from __future__ import annotations

from pathlib import Path
import sys

NAME = "PINE Rear Camera"
RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"
CONTINUOUS, SYSTEM = 0x80000000, 0x1  # ES_CONTINUOUS, ES_SYSTEM_REQUIRED


def possible() -> bool:
  return sys.platform == "win32" and getattr(sys, "frozen", False)


def on() -> bool:
  if not possible():
    return False
  import winreg
  try:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN) as key:
      return str(winreg.QueryValueEx(key, NAME)[0]).startswith(f'"{Path(sys.executable)}"')
  except OSError:
    return False


def put(start: bool) -> None:
  import winreg
  with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN) as key:
    if start:
      winreg.SetValueEx(key, NAME, 0, winreg.REG_SZ, f'"{Path(sys.executable)}" --tray')
    else:
      try:
        winreg.DeleteValue(key, NAME)
      except FileNotFoundError:
        pass


def stay_awake(yes: bool) -> None:
  """Windows would otherwise put a laptop to sleep that nobody touches for a while."""
  if sys.platform == "win32":
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(CONTINUOUS | (SYSTEM if yes else 0))
