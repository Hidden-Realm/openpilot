"""How the manager sees that the comma's screen is alive, and gets it back when it is not.

The manager makes these numbers before it starts the display, which then shares them.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from multiprocessing.sharedctypes import RawValue
import os
import signal
import time

from openpilot.common.swaglog import cloudlog
from openpilot.starpilot import trouble

STARTING = 60.0  # s that the display may take until its first picture
STUCK = 20.0  # s without a sign of life
DYING = 1.0  # s to write down where it hangs
FORGOTTEN = 600.0  # s of a display that runs, after which its earlier ends no longer count
OFTEN = 3  # ends, after which the plain display of openpilot takes over from StarPilot's

_beat = RawValue('d', 0.0)
_ends = RawValue('i', 0)


# In the display

def beat() -> None:
  _beat.value = time.monotonic()


def often() -> bool:
  return _ends.value >= OFTEN


def stack_path():
  return trouble.path().with_name("screen_stack.txt")


def tell_where_it_hangs() -> None:
  """On a sign of the manager, write down what the display is doing. This works while it is stuck in the display's driver."""
  import faulthandler
  try:
    stack_path().parent.mkdir(parents=True, exist_ok=True)
    faulthandler.register(signal.SIGUSR1, file=open(stack_path(), "w"), all_threads=True, chain=False)
  except (OSError, RuntimeError, ValueError):
    cloudlog.exception("screen: no stack when it hangs")


# In the manager

class ScreenWatch:
  def __init__(self, clock: Callable[[], float] = time.monotonic, kill: Callable[[int, int], None] = os.kill, sleep: Callable[[float], None] = time.sleep):
    self._clock, self._kill, self._sleep = clock, kill, sleep
    self._ended = 0  # the pid whose end was seen
    self._hung = 0

  @staticmethod
  def _note(what: str, **facts) -> None:
    """Written here and now: a thread of the manager could hold a lock when the manager starts the next program."""
    cloudlog.event("trouble", what=what, **facts)
    trouble.write(trouble.entry(what, **facts))

  def update(self, process, started: bool) -> None:
    child = process.proc
    if child is None or child.pid is None or process.shutting_down:
      return
    now, age = self._clock(), self._clock() - process.started_at
    if child.exitcode is not None:
      if child.pid != self._ended:
        self._ended = child.pid
        _ends.value += 1
        # -9 without a hang before it is the kernel, out of memory
        self._note("Screen went off", code=child.exitcode, after=round(age), driving=started, times=_ends.value,
                   hung=child.pid == self._hung, memory=memory())
      return
    if age > FORGOTTEN:
      _ends.value = 0
    if age < STARTING or now - max(_beat.value, process.started_at) < STUCK or child.pid == self._hung:
      return
    self._hung = child.pid
    with suppress(ProcessLookupError):
      self._kill(child.pid, signal.SIGUSR1)
      self._sleep(DYING)
      self._kill(child.pid, signal.SIGKILL)
    stack = ""
    with suppress(OSError):
      stack = stack_path().read_text(errors="replace")[-3000:]
    self._note("Screen hung", silent=round(now - _beat.value), driving=started, stack=stack.splitlines(), memory=memory())


def memory() -> dict:
  """MB: what is free for programs, and the largest of them."""
  found: dict = {}
  with suppress(OSError, ValueError, IndexError):
    with open("/proc/meminfo") as info:
      found["free"] = next(int(line.split()[1]) // 1024 for line in info if line.startswith("MemAvailable:"))
  sizes = []
  with suppress(OSError):
    page = os.sysconf("SC_PAGE_SIZE")
    for entry in os.scandir("/proc"):
      if entry.name.isdigit():
        with suppress(OSError, ValueError, IndexError):
          with open(f"/proc/{entry.name}/statm") as statm, open(f"/proc/{entry.name}/cmdline") as command:
            size = int(statm.read().split()[1]) * page >> 20
            if size >= 60:
              sizes.append((size, command.read().replace("\0", " ").strip()[:60]))
  found["largest"] = [f"{size} {name}" for size, name in sorted(sizes, reverse=True)[:12]]
  return found
