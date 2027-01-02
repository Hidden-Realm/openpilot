"""The drive server: a page with every drive's video and logs to watch or download.

It answers on the networks the comma shares with the driver's phone: home Wi-Fi, the phone's hotspot, the comma's own
hotspot and Jetlink's cable (see reach.py), never on the car's network, mobile data or the internet. The openpilot
logger already saves each drive from start to finish; this lists those files, joins them, and while the car is parked
makes a video of each drive with the 3D view next to the real road (see compare.py).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

from openpilot.starpilot.drive_server import bundle, drives, places, reach, small
from openpilot.starpilot.drive_server.compare import FPS, RESULT, tool
from openpilot.starpilot.drive_server.packed import Archive, Item, Same
from openpilot.starpilot.drive_server.parked import Parked

PORT = 8090
PAGE = Path(__file__).with_name("page.html")
NEWEST = 3  # drives whose video is made without asking
ROOM = 0.15  # of the disk kept free: below it, no new video, and the oldest ones go
LOOK_EVERY = 3.0  # s
GIVE_UP = 60.0  # s of not being parked after which a paused video is stopped and continued another time
CHUNK = 1 << 20
DOWNLOADS = 6
TOGETHER = 3  # minutes of a small log cleaned at the same time while parked
PATIENCE = 600  # s a phone may stop taking bytes before the connection is dropped; it can continue later
ELSEWHERE = ("Open this page with the phone on the comma's own hotspot. To open it on your home Wi-Fi, turn on 'PINE: Drive Downloads On Wi-Fi', " +
             "on the comma under Settings, Device, System, Display")
FILE = re.compile(r"[A-Za-z0-9_.]{1,40}\Z")


class Maker(threading.Thread):
  """Makes the side-by-side videos, one at a time, only while parked."""

  def __init__(self, parked, *, start=None, clock=time.monotonic, sleep=time.sleep):
    super().__init__(daemon=True)
    self.parked, self._clock, self._sleep = parked, clock, sleep
    self._start = start or self._launch
    self._wanted: list[str] = []
    self._lock = threading.Lock()
    self._failed: set[str] = set()
    self._told: str | None = None  # the drive whose small log was made ready
    self.prepare: Callable[[str], None] = lambda _route: None
    self.working: str | None = None
    self.is_parked = self.may_download = False
    self.why = ""
    self.busy: Callable[[], bool] = lambda: False  # is somebody downloading: that goes first

  def ask(self, route: str) -> None:
    with self._lock:
      self._failed.discard(route)
      if route not in self._wanted and route != self.working:
        self._wanted.append(route)

  def waiting(self) -> list[str]:
    with self._lock:
      return list(self._wanted)

  @staticmethod
  def _launch(route: str):
    folder = places.made(route)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "work.txt", "wb") as output:
      return subprocess.Popen([sys.executable, "-m", "openpilot.starpilot.drive_server.compare", route], stdin=subprocess.DEVNULL, stdout=output,
                              stderr=subprocess.STDOUT, start_new_session=True)

  def _look(self) -> bool:
    self.is_parked, self.why = self.parked(), self.parked.why
    self.may_download = self.is_parked or getattr(self.parked, "standing", False)
    return self.is_parked

  def _next(self) -> str | None:
    """A drive that was asked for, else one of the newest without a video."""
    known = [drive for drive in drives.drives() if not drive.recording and drive.videos("road")]
    names = {drive.route for drive in known}
    with self._lock:
      self._wanted = [route for route in self._wanted if route in names]
      if self._wanted:
        return self._wanted.pop(0)
    for drive in known[:NEWEST]:
      if drive.route not in self._failed and drives.video_state(drive.route)["state"] in ("none", "working"):
        return drive.route
    return None

  @staticmethod
  def make_room() -> bool:
    """Old videos go before new ones are made; recordings are never touched."""
    root = places.home()
    root.mkdir(parents=True, exist_ok=True)
    names = {drive.route for drive in drives.drives()}
    with suppress(OSError):
      for path in (root / "live").glob("*.jsonl"):
        if path.stem not in names:
          path.unlink()
    for path in (root / "small").glob("*"):
      if path.name not in names:
        shutil.rmtree(path, ignore_errors=True)
    kept = sorted((path for path in (root / "made").glob("*") if path.is_dir()), key=lambda path: path.name)
    while True:
      usage = shutil.disk_usage(root)
      if usage.free > ROOM * usage.total:
        return True
      if len(kept) <= 1:
        return False
      shutil.rmtree(kept.pop(0), ignore_errors=True)

  def run(self) -> None:
    while True:
      try:
        self.step()
      except Exception as error:  # never the reason the page is gone
        print(f"drive server: {type(error).__name__}: {error}", flush=True)
      self._sleep(LOOK_EVERY)

  def _make_ready(self) -> None:
    """The newest drive's small log: cleaning an hour's logs takes a while, and it is what is asked for first."""
    newest = next((drive for drive in drives.drives() if not drive.recording), None)
    if newest is not None and newest.route != self._told:
      self._told = newest.route
      self.prepare(newest.route)

  def step(self) -> None:
    if not self._look():
      return
    self._make_ready()
    if self.busy() or not self.make_room():
      return
    if (route := self._next()) is None:
      return
    self.working = route
    process, left, held = self._start(route), None, False
    try:
      while process.poll() is None:
        self._sleep(1.0)
        parked, hold = self._look(), False
        if not parked:
          left = self._clock() if left is None else left
          if self._clock() - left > GIVE_UP:
            return  # driving again: the minutes already finished are kept
          hold = True
        else:
          left = None
          hold = self.busy()
        if hold != held:
          self._signal(process, signal.SIGSTOP if hold else signal.SIGCONT)
          held = hold
      if process.returncode != 0:
        self._failed.add(route)
    finally:
      if process.poll() is None:
        self._signal(process, signal.SIGKILL)
        process.wait()
      self.working = None

  @staticmethod
  def _signal(process, number: int) -> None:
    with suppress(ProcessLookupError, PermissionError):
      os.killpg(process.pid, number)


class Preparer(threading.Thread):
  """Makes the small logs, one at a time, parked or not: first those that somebody waits for."""

  def __init__(self, is_parked: Callable[[], bool], *, start=None, sleep=time.sleep):
    super().__init__(daemon=True)
    self._is_parked, self._sleep, self._start = is_parked, sleep, start or self._launch
    self._wanted: list[str] = []
    self._lock = threading.Lock()
    self.working: str | None = None

  def ask(self, route: str, *, first: bool = True) -> None:
    with self._lock:
      if route == self.working or route in self._wanted and not first:
        return
      self._wanted = [other for other in self._wanted if other != route]
      self._wanted.insert(0 if first else len(self._wanted), route)

  def state(self, drive: drives.Drive) -> dict:
    """"done" with its size, "working" and how far, "failed" and why, or "none"."""
    with self._lock:
      waiting = drive.route in self._wanted
    if waiting or drive.route == self.working:
      told = small._read(places.small(drive.route) / small.STATUS)
      far = {key: told[key] for key in ("done", "of") if key in told} if told.get("state") == "working" else {}
      return {"state": "working", **far}
    if small.ready(drive):
      with suppress(OSError):
        return {"state": "done", "bytes": small.result(drive.route).stat().st_size}
    told = small._read(places.small(drive.route) / small.STATUS)
    return {"state": "failed", "why": told.get("why", "")} if told.get("state") == "failed" else {"state": "none"}

  @staticmethod
  def _launch(route: str, jobs: int):
    return subprocess.Popen([sys.executable, "-m", "openpilot.starpilot.drive_server.small", route, str(jobs)], stdin=subprocess.DEVNULL,
                            start_new_session=True)

  def step(self) -> None:
    with self._lock:
      if not self._wanted:
        return
      route = self.working = self._wanted.pop(0)
    process = None
    try:
      parked, again = self._is_parked(), 0
      process = self._start(route, TOGETHER if parked else 1)
      while True:
        if process.poll() is None:
          self._sleep(0.5)
          if process.poll() is None and self._is_parked() != parked:
            # Driving off, or parked now: it goes on where it was, out of the way or faster.
            self._end(process)
            parked = not parked
            process = self._start(route, TOGETHER if parked else 1)
        elif process.returncode == 0 or again:
          break
        else:  # once more, one by one: several at a time take more memory
          again = 1
          process = self._start(route, 1)
      if process.returncode < 0:
        small.say(route, state="failed", why="It was ended, probably because memory ran out")
    finally:
      if process is not None:
        self._end(process)
      self.working = None

  @staticmethod
  def _end(process) -> None:
    if process.poll() is None:
      with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
      process.wait()

  def run(self) -> None:
    while True:
      try:
        self.step()
      except Exception as error:
        print(f"drive server: {type(error).__name__}: {error}", flush=True)
      self._sleep(0.5)


class Handler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"
  server_version, sys_version = "DriveServer", ""
  server: Server

  def log_message(self, *_args) -> None:
    pass

  # Who may ask

  def _allowed(self) -> bool:
    """Only on a network shared with the phone, and only a page opened from here: other sites cannot use the phone to read drives."""
    return self.server.allowed(self.connection.getsockname()[0], self.headers.get("Host") or "", self.server.server_port)

  def _refuse(self, status: HTTPStatus, text: str) -> None:
    body = json.dumps({"error": text}).encode()
    self._head(status, "application/json", len(body))
    self._body(body)

  def _head(self, status: HTTPStatus, kind: str, length: int | None, *, name: str = "", **more: str) -> None:
    self.send_response(status)
    self.send_header("Content-Type", kind)
    if length is None:  # its size is not known before it is finished
      self.send_header("Connection", "close")
      self.close_connection = True
    else:
      self.send_header("Content-Length", str(length))
    if name:
      self.send_header("Content-Disposition", f'attachment; filename="{name}"')
    # A download that breaks off is only continued when the browser may remember what it was.
    self.send_header("Cache-Control", "private, no-cache" if name else "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    self.send_header("Referrer-Policy", "no-referrer")
    for key, value in more.items():
      self.send_header(key.replace("_", "-"), value)
    self.end_headers()

  def do_POST(self) -> None:
    with suppress(ConnectionError, TimeoutError):
      self.close_connection = True
      if not self._allowed() or self.headers.get("X-Drive-Server") != "1":
        return self._refuse(HTTPStatus.FORBIDDEN, ELSEWHERE)
      parts = urllib.parse.urlsplit(self.path).path.strip("/").split("/")
      if len(parts) == 2 and parts[0] == "make" and drives.find(parts[1]) is not None:
        self.server.maker.ask(parts[1])
        return self._refuse(HTTPStatus.ACCEPTED, "")
      if len(parts) == 2 and parts[0] == "prepare" and (drive := drives.find(parts[1])) is not None:
        if not small.ready(drive):
          self.server.preparer.ask(drive.route)
        return self._refuse(HTTPStatus.ACCEPTED, "")
      self._refuse(HTTPStatus.NOT_FOUND, "No such drive")

  def do_HEAD(self) -> None:
    """A phone's download manager asks for the size first."""
    self.do_GET()

  def do_GET(self) -> None:
    with suppress(ConnectionError, TimeoutError):
      if not self._allowed():
        self.close_connection = True
        return self._refuse(HTTPStatus.FORBIDDEN, ELSEWHERE)
      parts = urllib.parse.urlsplit(self.path).path.strip("/").split("/")
      if parts == [""]:
        body = PAGE.read_bytes()
        self._head(HTTPStatus.OK, "text/html; charset=utf-8", len(body),
                   Content_Security_Policy="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; " +
                                           "media-src 'self'; img-src data:; form-action 'none'; frame-ancestors 'none'; base-uri 'none'")
        self._body(body)
        return None
      if parts == ["drives"]:
        return self._list()
      if parts == ["trouble"]:
        body = bundle.trouble_report().encode()
        self._head(HTTPStatus.OK, "text/plain; charset=utf-8", len(body), name="trouble_report.txt")
        self._body(body)
        return None
      drive = drives.find(parts[1]) if len(parts) >= 2 else None
      if drive is None:
        return self._refuse(HTTPStatus.NOT_FOUND, "No such drive")
      if parts[0] in ("watch", "side_by_side"):
        return self._file(places.made(drive.route) / RESULT, "video/mp4", f"{drive.route}_side_by_side.mp4" if parts[0] == "side_by_side" else "")
      if parts[0] == "small":
        return self._small(drive)
      if not self.server.maker.may_download:
        # Reading gigabytes would slow the recording of the drive that is going on.
        return self._refuse(HTTPStatus.CONFLICT, "Full recordings can be downloaded once the car stands still")
      if not self.server.downloads.acquire(blocking=False):
        return self._refuse(HTTPStatus.SERVICE_UNAVAILABLE, "Several downloads are already running")
      with self.server.counted():
        return self._recording(parts[0], drive, parts[2:])

  def _body(self, data: bytes) -> None:
    if self.command != "HEAD":
      self.wfile.write(data)

  def _list(self) -> None:
    maker = self.server.maker
    body = json.dumps({"parked": maker.is_parked, "open": maker.may_download, "why": maker.why, "working": maker.working, "waiting": maker.waiting(),
                       "addresses": [f"http://{name}:{self.server.server_port}" for name in (reach.NAMES[0], *reach.on_wifi())] if reach.on_wifi() else [],
                       "jetlink": self.server.jetlink(),
                       "drives": [{**drives.describe(drive), "small": self.server.preparer.state(drive)} for drive in drives.drives()[:200]]},
                      separators=(",", ":")).encode()
    self._head(HTTPStatus.OK, "application/json", len(body))
    self._body(body)

  def _small(self, drive: drives.Drive) -> None:
    """The finished one at once. Otherwise a page that says how far it is and becomes the download: a phone waits a minute at most."""
    if small.ready(drive) or self.headers.get("Range") and small.result(drive.route).is_file():
      return self._file(small.result(drive.route), "application/zip", f"{drive.route}_small_log.zip")
    state = self.server.preparer.state(drive)
    if state["state"] == "none":
      self.server.preparer.ask(drive.route)
    far = f"{state['done']} of {state['of']} parts are finished." if "of" in state else "It begins in a moment."
    text, again = (f"The small log is being prepared. {far} The download starts by itself.", '<meta http-equiv="refresh" content="4">') \
      if state["state"] != "failed" else ("The small log could not be made. Go back to try it again.", "")
    body = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' +
            f'{again}<title>PINE Drives</title><body style="background:#0d1116;color:#e8edf3;font:17px/1.5 system-ui;padding:24px">{text}').encode()
    self._head(HTTPStatus.ACCEPTED, "text/html; charset=utf-8", len(body))
    self._body(body)
    return None

  def _recording(self, kind: str, drive: drives.Drive, more: list[str]) -> None:
    if kind == "file" and len(more) == 2 and more[0].isdigit() and FILE.match(more[1]):
      folder = drive.segments.get(int(more[0]))
      path = folder / more[1] if folder is not None else None
      if path is not None and path.is_file() and not path.is_symlink():
        return self._file(path, "application/octet-stream", f"{drive.route}--{more[0]}--{more[1]}")
    elif kind in drives.VIDEOS and (videos := drive.videos(kind)):
      return self._joined(videos, f"{drive.route}_{kind}.mp4")
    elif kind == "logs":
      return self._zip(drive, f"{drive.route}_logs.zip", lambda name: "log" in name)
    elif kind == "all":
      return self._zip(drive, f"{drive.route}_everything.zip", lambda name: True)
    return self._refuse(HTTPStatus.NOT_FOUND, "That was not recorded")

  def _part(self, size: int, tag: str, kind: str, name: str) -> tuple[int, int] | None:
    """Sends the head for all of something, or for the part of it that was asked for, and says which. Phones ask for videos in
    pieces and continue a download that broke off; the tag tells them, and us, that it is still the same thing."""
    begin, end, status = 0, size - 1, HTTPStatus.OK
    wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
    same = self.headers.get("If-Range") in (None, f'"{tag}"')
    if wanted and (wanted[1] or wanted[2]) and same:
      begin = int(wanted[1]) if wanted[1] else max(size - int(wanted[2]), 0)
      end = min(int(wanted[2]), size - 1) if wanted[1] and wanted[2] else size - 1
      if begin > end:
        self._head(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, kind, 0, Content_Range=f"bytes */{size}")
        return None
      status = HTTPStatus.PARTIAL_CONTENT
    extra = {"Content_Range": f"bytes {begin}-{end}/{size}"} if status == HTTPStatus.PARTIAL_CONTENT else {}
    self._head(status, kind, end - begin + 1, name=name, Accept_Ranges="bytes", ETag=f'"{tag}"', **extra)
    return None if self.command == "HEAD" else (begin, end)

  def _pour(self, pieces: Iterator[bytes], count: int) -> None:
    try:
      for data in pieces:
        self.wfile.write(data[:count])
        count -= len(data)
        if count <= 0:
          break
      else:
        self.close_connection = count > 0  # never claim to be complete
    finally:
      if (close := getattr(pieces, "close", None)) is not None:
        close()

  def _file(self, path: Path, kind: str, name: str) -> None:
    """One finished file."""
    try:
      handle = open(path, "rb")
    except OSError:
      return self._refuse(HTTPStatus.NOT_FOUND, "Not made yet")
    with handle:
      info = os.fstat(handle.fileno())
      if (part := self._part(info.st_size, f"{info.st_ino:x}-{info.st_mtime_ns:x}-{info.st_size:x}", kind, name)) is not None:
        self.connection.sendfile(handle, part[0], part[1] - part[0] + 1)
    return None

  def _joined(self, videos: list[Path], name: str) -> None:
    """All minutes of one camera as a single video, in its original quality: only wrapped anew, not encoded again."""
    parts = [item for path in videos if (item := Item.of(str(path), path)) is not None]
    tag = hashlib.sha256(repr(parts).encode()).hexdigest()[:32]

    def run() -> Iterator[bytes]:
      with tempfile.NamedTemporaryFile("w", suffix=".txt") as listed:
        listed.write("ffconcat version 1.0\n" + "".join(f"file 'file:{item.path}'\noption framerate {FPS}\n" for item in parts))
        listed.flush()
        process = subprocess.Popen([tool(), "-v", "error", "-nostdin", "-f", "concat", "-safe", "0", "-protocol_whitelist", "file,pipe", "-i", listed.name,
                                    "-map", "0:v:0", "-c", "copy", "-tag:v", "hvc1", "-fflags", "+bitexact",
                                    "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert process.stdout is not None
        try:
          while data := process.stdout.read(CHUNK):
            yield data
        finally:
          process.kill()
          process.wait()
          process.stdout.close()

    video = Same(tag, run)
    video.size = self.server.sizes.get(tag) or video.measure()
    if not video.size:
      return self._refuse(HTTPStatus.INTERNAL_SERVER_ERROR, "This video could not be joined; download its minutes one by one")
    self.server.sizes[tag] = video.size
    if (part := self._part(video.size, tag, "video/mp4", name)) is not None:
      self._pour(video.read(part[0]), part[1] - part[0] + 1)
    return None

  def _zip(self, drive: drives.Drive, name: str, wanted) -> None:
    """Everything is compressed already, so it is only packed."""
    result = places.made(drive.route) / RESULT
    items = [Item(f"{path.parent.name}/{path.name}", path, size, changed) for path, size, changed in drive.files() if wanted(path.name)]
    items += bundle.system(drive)
    if name.endswith("_everything.zip") and (video := Item.of(RESULT, result)) is not None:
      items.append(video)
    archive = Archive([Item(f"{drive.route}/{item.name}", item.path, item.size, item.changed) for item in items])
    if (part := self._part(archive.size, archive.tag, "application/zip", name)) is not None:
      self._pour(archive.read(part[0]), part[1] - part[0] + 1)


def _jetlink_says() -> str:
  try:
    from openpilot.starpilot.models.jetlink_status import read_status
    return read_status().text
  except Exception:
    return ""


class Server(ThreadingHTTPServer):
  daemon_threads = True
  allow_reuse_address = True

  def __init__(self, maker: Maker, port: int = PORT, allowed: Callable[[str, str, int], bool] = reach.allowed, bind: str = "0.0.0.0",
               preparer: Preparer | None = None):
    self.maker, self.allowed = maker, allowed
    self.preparer = preparer or Preparer(lambda: maker.is_parked)
    maker.prepare = lambda route: self.preparer.ask(route, first=False) if (drive := drives.find(route)) and not small.ready(drive) else None
    self.downloads, self.downloading = threading.BoundedSemaphore(DOWNLOADS), 0
    self._counting = threading.Lock()
    self._jetlink = -1e9, ""
    self.sizes: dict[str, int] = {}  # of joined videos, which take a while to find out
    maker.busy = lambda: self.downloading > 0 or self.preparer.working is not None
    super().__init__((bind, port), Handler)

  def jetlink(self) -> str:
    """What Jetlink does, or what stands in its way."""
    now = time.monotonic()
    if now - self._jetlink[0] > 4.0:
      self._jetlink = now, _jetlink_says()
    return self._jetlink[1]

  @contextmanager
  def counted(self):
    """One download, with a place among them already taken; the videos wait for it."""
    with self._counting:
      self.downloading += 1
    try:
      yield
    finally:
      with self._counting:
        self.downloading -= 1
      self.downloads.release()

  def finish_request(self, request, client_address) -> None:
    request.settimeout(PATIENCE)
    super().finish_request(request, client_address)

  def handle_error(self, request, client_address) -> None:
    error = sys.exc_info()[1]
    if not isinstance(error, (ConnectionError, TimeoutError)):
      print(f"drive server: {type(error).__name__}: {error}", flush=True)


def main() -> None:
  with suppress(AttributeError, OSError):
    os.nice(10)  # after everything that drives; the videos are made with the idle policy, after this
  maker = Maker(Parked())
  server = Server(maker)
  maker.start()
  server.preparer.start()
  server.serve_forever()


if __name__ == "__main__":
  main()
