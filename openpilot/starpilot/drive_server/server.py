"""The drive server: a page on the comma's own hotspot with every drive's video and logs to watch or download.

It answers only on the hotspot's addresses, never on the home network or the internet. The openpilot logger
already saves each drive from start to finish; this lists those files, joins them, and while the car is
parked makes a video of each drive with the 3D view next to the real road (see compare.py).
"""

from __future__ import annotations

from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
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
import zipfile

from openpilot.starpilot.drive_server import drives, places
from openpilot.starpilot.drive_server.compare import FPS, RESULT, tool
from openpilot.starpilot.drive_server.parked import Parked

PORT = 8090
ADDRESSES = ("172.31.254.1", "192.168.43.1")  # Galaxy's hotspot, and the comma's own tethering
PAGE = Path(__file__).with_name("page.html")
NEWEST = 3  # drives whose video is made without asking
ROOM = 0.15  # of the disk kept free: below it, no new video, and the oldest ones go
LOOK_EVERY = 3.0  # s
GIVE_UP = 60.0  # s of not being parked after which a paused video is stopped and continued another time
CHUNK = 1 << 20
DOWNLOADS = 3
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
    self.working: str | None = None
    self.is_parked = False
    self.why = ""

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

  def step(self) -> None:
    if not self._look() or not self.make_room() or (route := self._next()) is None:
      return
    self.working = route
    process, left = self._start(route), None
    try:
      while process.poll() is None:
        self._sleep(1.0)
        if self._look():
          if left is not None:
            self._signal(process, signal.SIGCONT)
            left = None
        elif left is None:
          self._signal(process, signal.SIGSTOP)
          left = self._clock()
        elif self._clock() - left > GIVE_UP:
          return  # driving again: the minutes already finished are kept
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


class _Stream(io.RawIOBase):
  """A download as a file that can only be written, for zipfile."""

  def __init__(self, handler):
    super().__init__()
    self._handler, self._at = handler, 0

  def writable(self) -> bool:
    return True

  def write(self, data) -> int:
    self._handler.wfile.write(data)
    self._at += len(data)
    return len(data)

  def tell(self) -> int:
    return self._at

  def seekable(self) -> bool:
    return False


class Handler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"
  server_version, sys_version = "DriveServer", ""
  server: Server

  def log_message(self, *_args) -> None:
    pass

  # Who may ask

  def _allowed(self) -> bool:
    """Only through a hotspot, and only a page opened from this address: other sites cannot use the phone to read drives."""
    here = self.connection.getsockname()[0]
    host = (self.headers.get("Host") or "").rpartition(":")
    return here in self.server.addresses and host[0] == here and host[2] == str(self.server.server_port)

  def _refuse(self, status: HTTPStatus, text: str) -> None:
    body = json.dumps({"error": text}).encode()
    self._head(status, "application/json", len(body))
    self.wfile.write(body)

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
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    self.send_header("Referrer-Policy", "no-referrer")
    for key, value in more.items():
      self.send_header(key.replace("_", "-"), value)
    self.end_headers()

  def do_POST(self) -> None:
    with suppress(ConnectionError, TimeoutError):
      self.close_connection = True
      if not self._allowed() or self.headers.get("X-Drive-Server") != "1":
        return self._refuse(HTTPStatus.FORBIDDEN, "Open this page through the comma's hotspot")
      parts = urllib.parse.urlsplit(self.path).path.strip("/").split("/")
      if len(parts) == 2 and parts[0] == "make" and drives.find(parts[1]) is not None:
        self.server.maker.ask(parts[1])
        return self._refuse(HTTPStatus.ACCEPTED, "")
      self._refuse(HTTPStatus.NOT_FOUND, "No such drive")

  def do_GET(self) -> None:
    with suppress(ConnectionError, TimeoutError):
      if not self._allowed():
        self.close_connection = True
        return self._refuse(HTTPStatus.FORBIDDEN, "Open this page through the comma's hotspot")
      parts = urllib.parse.urlsplit(self.path).path.strip("/").split("/")
      if parts == [""]:
        body = PAGE.read_bytes()
        self._head(HTTPStatus.OK, "text/html; charset=utf-8", len(body),
                   Content_Security_Policy="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; " +
                                           "media-src 'self'; img-src data:; form-action 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.wfile.write(body)
        return None
      if parts == ["drives"]:
        return self._list()
      drive = drives.find(parts[1]) if len(parts) >= 2 else None
      if drive is None:
        return self._refuse(HTTPStatus.NOT_FOUND, "No such drive")
      if parts[0] in ("watch", "side_by_side"):
        return self._file(places.made(drive.route) / RESULT, "video/mp4", f"{drive.route}_side_by_side.mp4" if parts[0] == "side_by_side" else "")
      if not self.server.maker.is_parked:
        # Reading gigabytes would slow the recording of the drive that is going on.
        return self._refuse(HTTPStatus.CONFLICT, "Full recordings can be downloaded once the car is parked")
      if not self.server.downloads.acquire(blocking=False):
        return self._refuse(HTTPStatus.SERVICE_UNAVAILABLE, "Three downloads are already running")
      try:
        return self._recording(parts[0], drive, parts[2:])
      finally:
        self.server.downloads.release()

  def _list(self) -> None:
    maker = self.server.maker
    body = json.dumps({"parked": maker.is_parked, "why": maker.why, "working": maker.working, "waiting": maker.waiting(),
                       "drives": [drives.describe(drive) for drive in drives.drives()[:200]]}, separators=(",", ":")).encode()
    self._head(HTTPStatus.OK, "application/json", len(body))
    self.wfile.write(body)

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

  def _file(self, path: Path, kind: str, name: str) -> None:
    """One finished file. Phones ask for videos in pieces."""
    try:
      handle = open(path, "rb")
    except OSError:
      return self._refuse(HTTPStatus.NOT_FOUND, "Not made yet")
    with handle:
      size = os.fstat(handle.fileno()).st_size
      begin, end, status = 0, size - 1, HTTPStatus.OK
      wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
      if wanted and (wanted[1] or wanted[2]):
        begin = int(wanted[1]) if wanted[1] else max(size - int(wanted[2]), 0)
        end = min(int(wanted[2]), size - 1) if wanted[1] and wanted[2] else size - 1
        if begin > end:
          self._head(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, kind, 0, Content_Range=f"bytes */{size}")
          return None
        status = HTTPStatus.PARTIAL_CONTENT
      extra = {"Content_Range": f"bytes {begin}-{end}/{size}"} if status == HTTPStatus.PARTIAL_CONTENT else {}
      self._head(status, kind, end - begin + 1, name=name, Accept_Ranges="bytes", **extra)
      handle.seek(begin)
      left = end - begin + 1
      while left > 0 and (data := handle.read(min(CHUNK, left))):
        self.wfile.write(data)
        left -= len(data)
    return None

  def _joined(self, videos: list[Path], name: str) -> None:
    """All minutes of one camera as a single video, in its original quality: only wrapped anew, not encoded again."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as listed:
      listed.write("ffconcat version 1.0\n" + "".join(f"file 'file:{path}'\noption framerate {FPS}\n" for path in videos))
      listed.flush()
      process = subprocess.Popen([tool(), "-v", "error", "-nostdin", "-f", "concat", "-safe", "0", "-protocol_whitelist", "file,pipe", "-i", listed.name,
                                  "-map", "0:v:0", "-c", "copy", "-tag:v", "hvc1", "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                                  "-f", "mp4", "pipe:1"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
      assert process.stdout is not None
      try:
        first = process.stdout.read(CHUNK)
        if not first:
          return self._refuse(HTTPStatus.INTERNAL_SERVER_ERROR, "This video could not be joined; download its minutes one by one")
        self._head(HTTPStatus.OK, "video/mp4", None, name=name)
        self.wfile.write(first)
        while data := process.stdout.read(CHUNK):
          self.wfile.write(data)
      finally:
        process.kill()
        process.wait()
    return None

  def _zip(self, drive: drives.Drive, name: str, wanted) -> None:
    """Everything is compressed already, so it is only packed."""
    self._head(HTTPStatus.OK, "application/zip", None, name=name)
    files = [(f"{path.parent.name}/{path.name}", path) for path, _, _ in drive.files() if wanted(path.name)] + drives.system_logs(drive)
    result = places.made(drive.route) / RESULT
    if name.endswith("_everything.zip") and result.is_file():
      files.append((RESULT, result))
    with zipfile.ZipFile(_Stream(self), "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
      for inside, path in files:
        try:
          handle = open(path, "rb")
        except OSError:
          continue  # deleted meanwhile to make room
        with handle:
          entry = zipfile.ZipInfo(f"{drive.route}/{inside}", time.localtime(max(os.fstat(handle.fileno()).st_mtime, 315619200))[:6])
          with archive.open(entry, "w", force_zip64=True) as inner:
            shutil.copyfileobj(handle, inner, CHUNK)


class Server(ThreadingHTTPServer):
  daemon_threads = True
  allow_reuse_address = True

  def __init__(self, maker: Maker, port: int = PORT, addresses: tuple[str, ...] = ADDRESSES, bind: str = "0.0.0.0"):
    self.maker, self.addresses = maker, addresses
    self.downloads = threading.BoundedSemaphore(DOWNLOADS)
    super().__init__((bind, port), Handler)

  def finish_request(self, request, client_address) -> None:
    request.settimeout(60)
    super().finish_request(request, client_address)

  def handle_error(self, request, client_address) -> None:
    error = sys.exc_info()[1]
    if not isinstance(error, (ConnectionError, TimeoutError)):
      print(f"drive server: {type(error).__name__}: {error}", flush=True)


def main() -> None:
  with suppress(AttributeError, OSError):
    os.nice(19)
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
  maker = Maker(Parked())
  server = Server(maker)
  maker.start()
  server.serve_forever()


if __name__ == "__main__":
  main()
