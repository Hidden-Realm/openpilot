"""The small log: the most telling of a whole drive in one file that fits a message, cleaned (cleaned.py) so that it may be posted in public.

Cleaning hours of logs takes minutes, longer than a phone waits for an answer. So a process of its own does it, minute by
minute, and says how far it is; what is finished is kept, and it goes on there when it was stopped.

A long drive does not fit as it is. Its first minutes are then not left out: every minute is there at least once a second,
and as much as fits in more detail, first of all around what went wrong.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
import zipfile

from openpilot.starpilot import trouble
from openpilot.starpilot.drive_server import bundle, cleaned, drives, places

MOST = 24_000_000  # bytes, small enough to attach to a message
TEXTS = 7_000_000  # of them, at most for what is not a drive's own log
NAME, STATUS, MINUTES, WORDS = "logs_small_2.zip", "status.json", "minutes", "words"
FRESH = 300.0  # s that the log of a drive that goes on is given again
TEXT_MOST = 20_000_000  # bytes read of one text log: of a larger one its end, and of the camera's reports every so many
TEXT_ALL = 12_000_000  # bytes of the comma's own logs up to which also what is no warning is kept
AROUND = 90.0  # s around trouble in which all of them is kept
LEVELS = ("full", "thin", "bare")
# Messages a minute, in less detail. What is not named here is kept as it is: it only comes when something happens.
THIN = {"starpilotCarState": 60, "starpilotLateralState": 60, "narrowRoadEncodeIdx": 0, "wideRoadEncodeIdx": 0, "managerState": 12, "pandaStates": 120,
        "narrowRoadCameraState": 60, "wideRoadCameraState": 60, "procLog": 1}
BARE = {**THIN, "starpilotCarState": 12, "starpilotLateralState": 20, "pandaStates": 60, "controlsState": 60, "selfdriveState": 120, "carState": 120,
        "radarState": 60, "extrinsicsCalibration": 4, "carControl": 60, "carOutput": 60, "longitudinalPlan": 30, "driverAssistance": 30,
        "vehicleParameters": 20, "lateralTorqueParameters": 4, "lateralDelay": 4, "modelV2": 20, "drivingModelData": 60, "managerState": 4,
        "chestnutState": 12, "chestnutGpuState": 12, "starpilotLongitudinalPlan": 30, "slcVisionObservation": 12, "starpilotSteeringTracking": 60,
        "starpilotRadarState": 30, "starpilotSelfdriveState": 60, "spotMonitorState": 30, "aolAxisState": 120, "deviceState": 12, "peripheralState": 4,
        "narrowRoadCameraState": 0, "wideRoadCameraState": 0}
_level = re.compile(rb'"levelnum": ?(\d+)')


def result(route: str) -> Path:
  return places.small(route) / NAME


def _write(path: Path, data: bytes) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  part = path.with_name(f"{path.name}.{os.getpid()}.part")
  part.write_bytes(data)
  os.replace(part, path)


def _read(path: Path) -> dict:
  try:
    found = json.loads(path.read_text())
    return found if isinstance(found, dict) else {}
  except (OSError, ValueError):
    return {}


def say(route: str, **facts) -> None:
  _write(places.small(route) / STATUS, json.dumps(facts).encode())


def ready(drive: drives.Drive) -> bool:
  """Whether the finished one still holds everything."""
  try:
    made = result(drive.route).stat().st_mtime
  except OSError:
    return False
  if drive.recording:
    return 0 <= time.time() - made < FRESH  # noqa: TID251
  return made >= max((changed for _, _, changed in drive.files()), default=0.0)


# One minute

def _less(messages: list[tuple[str, int, bytes]], most: dict[str, int]) -> bytes:
  kept, last = [], {}
  for kind, at, piece in messages:
    if (count := most.get(kind)) is not None:
      if count == 0 or kind in last and 0 <= at - last[kind] < 57e9 / count:
        continue
      last[kind] = at
    kept.append(piece)
  return b"".join(kept)


def _telling(messages: list[tuple[str, int, bytes]]) -> float:
  """How much went wrong, or was marked by the driver."""
  from openpilot.cereal import log as schema
  seen = set()
  for kind, _, piece in messages:
    if kind in ("userBookmark", "bookmarkButton"):
      seen.add(("marked", 5.0))
    elif kind == "errorLogMessage":
      seen.add(("error", 0.5))
    elif kind in ("selfdriveState", "carState"):
      with schema.Event.from_bytes(piece) as event:
        if kind == "carState":
          if event.carState.steerFaultTemporary or event.carState.steerFaultPermanent or event.carState.accFaulted:
            seen.add(("fault", 1.0))
        elif (status := str(event.selfdriveState.alertStatus)) != "normal":
          seen.add((status, 3.0 if status == "critical" else 1.5))
  return sum(worth for _, worth in seen)


def minute(work: tuple[str, str]) -> None:
  """Cleans one, in every detail it may be wanted in."""
  import zstandard
  source, folder = Path(work[0]), Path(work[1])
  facts: dict = {}
  try:
    messages = list(cleaned.messages(cleaned.unpacked(source)))
    if not messages:
      raise ValueError("Nothing in it")
    squeeze = zstandard.ZstdCompressor(level=6)
    for level, most in zip(LEVELS, ({}, THIN, BARE), strict=True):
      data = squeeze.compress(_less(messages, most))
      _write(folder / f"{level}.zst", data)
      facts[level] = len(data)
    facts["worth"] = _telling(messages)
  except (OSError, ValueError, MemoryError) as error:
    facts = {"why": f"{type(error).__name__}: {error}"[:200]}
  _write(folder / "facts.json", json.dumps(facts).encode())


# Texts

def _lines(path: Path, everything: bool) -> bytes:
  size = path.stat().st_size
  with open(path, "rb") as handle:
    if path.suffix == ".jsonl":
      step = -(-size // TEXT_MOST)
      return b"".join(line for number, line in enumerate(handle) if number % step == 0) if step > 1 else handle.read()
    if size > TEXT_MOST:
      handle.seek(size - TEXT_MOST)
      handle.readline()
    if everything:
      return handle.read()
    return b"".join(line for line in handle if (level := _level.search(line)) is None or int(level[1]) >= 30)


def words(work: tuple[str, str, str, bool]) -> None:
  name, source, target, everything = work
  try:
    data = cleaned.words(name, _lines(Path(source), everything))
  except (OSError, ValueError, MemoryError):
    return
  _write(Path(target), data)


# All of it

def _troubles() -> list[float]:
  """When something was noted for the trouble report."""
  found = []
  for entry in trouble.lines(400):
    try:
      found.append(time.mktime(time.strptime(entry["when"], "%Y-%m-%d %H:%M:%S")))
    except (KeyError, TypeError, ValueError, OverflowError):
      continue
  return found


def _never_alone() -> None:
  if sys.platform == "linux":
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: never outlive who started it


def _each(work, todo: list, jobs: int) -> Iterable[None]:
  if jobs <= 1 or len(todo) < 2:
    yield from map(work, todo)
    return
  # Forked with everything loaded: three of them take hardly more memory than one. When one is ended from outside this raises.
  with ProcessPoolExecutor(min(jobs, len(todo)), mp_context=multiprocessing.get_context("fork"), initializer=_never_alone) as pool:
    for finished in as_completed([pool.submit(work, one) for one in todo]):
      yield finished.result()


def choose(minutes: dict[int, dict], room: int) -> tuple[dict[int, str], list[int]]:
  """In which detail each minute goes along, and which not at all."""
  order = sorted(minutes, key=lambda number: (minutes[number]["worth"], number), reverse=True)
  chosen: dict[int, str] = {}
  for number in order:
    if minutes[number]["bare"] <= room:
      chosen[number] = "bare"
      room -= minutes[number]["bare"]
  # The worst in full, then as many as possible better than that, and what room is left for full ones.
  worst, telling = ([number for number in order if minutes[number]["worth"] >= least] for least in (4.0, 1.0))
  for level, numbers in (("full", worst), ("thin", telling), ("full", telling), ("thin", order), ("full", order)):
    for number in numbers:
      if number in chosen and LEVELS.index(level) < LEVELS.index(chosen[number]):
        more = minutes[number][level] - minutes[number][chosen[number]]
        if more <= room:
          chosen[number] = level
          room -= more
  return chosen, [number for number in order if number not in chosen]


def make(drive: drives.Drive, jobs: int = 1) -> Path:
  place = places.small(drive.route)
  logs: dict[int, Path] = {}
  for number, folder in drive.segments.items():
    if drive.recording and folder == drive.folders[-1]:
      continue  # still written
    source = next((folder / name for name in ("qlog.zst", "qlog.bz2", "qlog") if (folder / name).is_file()), None)
    if source is not None:
      logs[number] = source
  texts = drives.system_logs(drive)
  done, of = 0, len(logs) + max(len(texts) // 8, 1) + 1
  say(drive.route, state="working", done=0, of=of)
  cleaned.own_values()  # before the others are started

  def kept(number: int) -> Path:
    return place / MINUTES / str(number)
  missing = [number for number in logs if not (kept(number) / "facts.json").is_file()]
  done = len(logs) - len(missing)
  for _ in _each(minute, [(str(logs[number]), str(kept(number))) for number in sorted(missing, reverse=True)], jobs):
    done += 1
    say(drive.route, state="working", done=done, of=of)
  facts = {number: _read(kept(number) / "facts.json") for number in logs}
  left_out = {f"{logs[number].parent.name}/{logs[number].name}": fact.get("why", "Could not be read") for number, fact in facts.items() if "bare" not in fact}
  facts = {number: fact for number, fact in facts.items() if "bare" in fact}

  ends = {number: logs[number].stat().st_mtime for number in facts if logs[number].is_file()}
  troubles = _troubles()
  for number, end in ends.items():
    if any(end - 65 <= at <= end + 5 for at in troubles):
      facts[number]["worth"] += 4.0
  noted = [*troubles, *(end - 30 for number, end in ends.items() if facts[number]["worth"] >= 1.0)]

  shutil.rmtree(place / WORDS, ignore_errors=True)  # those go on growing
  order = ("jetlink/", "android_auto/", "crashes/", "3d_view/", "system/")
  todo, whole = [], sum(path.stat().st_size for name, path in texts if name.startswith("system/") and path.is_file()) <= TEXT_ALL
  for number, (name, path) in enumerate(texts):
    if path.is_file():
      changed = path.stat().st_mtime
      todo.append((name, str(path), str(place / WORDS / str(number)),
                   whole or not name.startswith("system/") or any(abs(changed - at) < AROUND for at in noted)))
  for count, _ in enumerate(_each(words, todo, jobs)):
    if count % 8 == 7:
      done += 1
      say(drive.route, state="working", done=min(done, of - 1), of=of)

  target = result(drive.route)
  part = target.with_suffix(".part")
  with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    def near(entry) -> tuple:
      kind = next((place for place, start in enumerate(order) if entry[0].startswith(start)), len(order))
      changed = Path(entry[1]).stat().st_mtime if os.path.exists(entry[1]) else 0.0
      return kind, min((abs(changed - at) for at in noted), default=0.0) // AROUND, -changed
    archive.writestr(f"{drive.route}/trouble_report.txt", bundle.trouble_report())
    for entry in sorted(todo, key=near):
      name, copy = entry[0], Path(entry[2])
      if not copy.is_file():
        left_out[name] = "Could not be cleaned"
      elif archive.fp.tell() + copy.stat().st_size // 5 > TEXTS * MOST // 24_000_000:
        left_out[name] = "Too large"
      else:
        archive.write(copy, f"{drive.route}/{name}")
    chosen, lost = choose(facts, MOST - archive.fp.tell() - 300 * len(facts) - 60_000)
    left_out |= {f"{logs[number].parent.name}/{logs[number].name}": "Too large" for number in lost}
    for number in sorted(chosen):
      archive.write(kept(number) / f"{chosen[number]}.zst", f"{drive.route}/{logs[number].parent.name}/qlog.zst", zipfile.ZIP_STORED)
    told = {**bundle.about(drive), "left_out": left_out, "detail": {level: sorted(n for n, chose in chosen.items() if chose == level) for level in LEVELS},
            "telling": sorted(number for number, fact in facts.items() if fact["worth"] >= 1.0), "only_warnings": not whole}
    archive.writestr(f"{drive.route}/about.json", cleaned.text(json.dumps(told, indent=1, default=str)))
  os.replace(part, target)
  shutil.rmtree(place / WORDS, ignore_errors=True)
  if not drive.recording:
    shutil.rmtree(place / MINUTES, ignore_errors=True)
  say(drive.route, state="done")
  return target


def main(route: str, jobs: int) -> None:
  _never_alone()
  if jobs <= 1:  # driving: only what nothing else wants
    try:
      os.nice(19)
      os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except (AttributeError, OSError):
      pass
  try:
    if (drive := drives.find(route)) is None:
      raise ValueError("The drive is gone")
    make(drive, jobs)
  except Exception as error:
    say(route, state="failed", why=f"{type(error).__name__}: {error}"[:200])
    raise


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]))
