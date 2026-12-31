"""What went wrong lately, kept on the comma so that its driver can look at it and pass it on.

A drive's log holds more, but only who knows the minute can find something in it, and the display's end is not in there at
all. Here are only the rare events, each with the state that explains it: no place, no name, no number of the car or comma.
"""
from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
import queue
import threading
import time

from openpilot.common.realtime import drop_realtime
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.storage import starpilot_storage_root

LARGEST = 200_000  # bytes, of which there are at most two files
WAITING = 32

_queue: queue.Queue[dict] = queue.Queue(WAITING)
_writer: threading.Thread | None = None
_writer_pid: int | None = None


def path() -> Path:
  return starpilot_storage_root() / "trouble.jsonl"


def _older() -> Path:
  return path().with_suffix(".old.jsonl")


def write(entry: dict) -> None:
  """One line more. The older half goes when the file is full."""
  try:
    where = path()
    where.parent.mkdir(parents=True, exist_ok=True)
    if where.exists() and where.stat().st_size > LARGEST:
      os.replace(where, _older())
    with open(where, "a", encoding="utf-8") as output:
      output.write(json.dumps(entry, separators=(",", ":"), default=str) + "\n")
  except OSError as error:
    cloudlog.warning(f"trouble: not kept: {error}")


def entry(what: str, **facts) -> dict:
  return {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "up": round(time.monotonic()), "what": what, **facts}


def _run() -> None:
  with suppress(OSError):
    drop_realtime()
  while True:
    write(_queue.get())


def note(what: str, **facts) -> None:
  """From anywhere, also from a loop that drives: the disk is another thread's business."""
  global _queue, _writer, _writer_pid
  cloudlog.event("trouble", what=what, **facts)
  if _writer is None or not _writer.is_alive() or _writer_pid != os.getpid():
    _queue = queue.Queue(WAITING)
    _writer, _writer_pid = threading.Thread(target=_run, name="trouble", daemon=True), os.getpid()
    _writer.start()
  with suppress(queue.Full):
    _queue.put_nowait(entry(what, **facts))


def lines(count: int = 2000) -> list[dict]:
  found = []
  for where in (_older(), path()):
    with suppress(OSError):
      for line in where.read_text(encoding="utf-8", errors="replace").splitlines():
        with suppress(ValueError):
          if isinstance(value := json.loads(line), dict):
            found.append(value)
  return found[-count:]
