"""Makes one video of a drive: the real road on the left, the 3D view of the same moment on the right.

The 3D view is not filmed while driving, which would cost the comma time it needs. It is drawn again
afterwards, by the same code, from the same messages, and from what its camera reader reported during the
drive. When the 3D view was not open, the camera reader is run on the recorded video instead.

Run as its own process, so the server can pause or stop it at once when the car is no longer parked.
Each minute is a finished file of its own; a stopped video continues with the next one.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

from openpilot.starpilot.drive_server import places
from openpilot.starpilot.drive_server.logs import Messages, events

WIDTH, HEIGHT = 960, 540  # of each half
FPS = 20
CAMERA = "fcamera.hevc"
SHOWN_AFTER = 70_000_000  # ns from the end of a camera frame until the car screen could show it
ENOUGH_LIVE = 0.5  # share of the drive with live reports, below which the camera reader is run again
RESULT = "side_by_side.mp4"
STATUS = "status.json"


def tool(name: str = "ffmpeg") -> str:
  try:
    import ffmpeg
    path = Path(ffmpeg.__file__).resolve().parent / "install/bin" / name
    if path.is_file():
      return str(path)
  except ImportError:
    pass
  return name


def write_status(folder: Path, **values) -> None:
  temporary = folder / f".{STATUS}"
  temporary.write_text(json.dumps(values))
  os.replace(temporary, folder / STATUS)


def segments(route: str) -> list[tuple[int, Path]]:
  found = []
  for entry in places.recordings().iterdir():
    match = places.SEGMENT.match(entry.name)
    if match and match["route"] == route and (entry / CAMERA).is_file() and entry.is_dir():
      found.append((int(match["number"]), entry))
  return sorted(found)


class LiveReports:
  """What the camera reader reported during the drive."""

  def __init__(self, path: Path):
    self._reports = []
    try:
      with open(path, "rb") as handle:
        for line in handle:
          try:
            item = json.loads(line)
            self._reports.append((int(item["t"]), int(item["view"]), item["report"]))
          except (ValueError, KeyError, TypeError):
            continue  # the last line, when the power went out
    except OSError:
      pass
    self._next = 0
    self.view = 0

  def covers(self, begin: int, end: int) -> float:
    seconds = {t // 1_000_000_000 for t, _, _ in self._reports if begin <= t <= end}
    return len(seconds) / max((end - begin) / 1e9, 1.0)

  def read(self, now: float) -> dict | None:
    from openpilot.starpilot.system.starport.drive_view.sense.client import keep_roads
    newest = None
    while self._next < len(self._reports) and self._reports[self._next][0] <= now * 1e9:
      following = self._reports[self._next]
      if newest is not None:
        keep_roads(newest[2], following[2])
      newest = following
      self._next += 1
    if newest is None or now * 1e9 - newest[0] > 1e9:
      return None
    self.view = newest[1]
    return {**newest[2], "at": newest[0] / 1e9 - min(max(float(newest[2].get("age", 0.0)), 0.0), 1.0)}

  def close(self) -> None:
    pass


class ReadAgain:
  """The camera reader, run on the recorded video."""
  view = 0

  def __init__(self):
    from openpilot.starpilot.system.starport.drive_view.sense.detector import YoloCpu
    from openpilot.starpilot.system.starport.drive_view.sense.faces import Faces
    from openpilot.starpilot.system.starport.drive_view.sense.worker import Eyes, stored_roads
    self._eyes = Eyes(YoloCpu(), Faces(), stored_roads())
    self._camera = None
    self._frame, self._last, self._model = 0, None, 0
    self._report: dict | None = None

  def feed(self, sm: Messages, y: np.ndarray, uv: np.ndarray, taken: float) -> None:
    from openpilot.common.transformations.camera import DEVICE_CAMERAS
    from openpilot.starpilot.gps.source import bearing
    from openpilot.starpilot.system.starport.drive_view.sense.paint import Picture
    from openpilot.starpilot.system.starport.drive_view.sense.view_from import Camera
    from openpilot.starpilot.system.starport.drive_view.sense.worker import _mount
    if not sm.seen["modelV2"] or not sm.seen["carState"]:
      return
    if self._camera is None or self._frame % 40 == 0:
      self._camera = _mount(sm, DEVICE_CAMERAS, Camera, None, None)["narrow"]
    if self._camera is None or (self._camera.height, self._camera.width) != y.shape:
      return
    model, eyes = sm["modelV2"], self._eyes
    rates = model.orientationRate.z
    turn = -float(rates[0]) if len(rates) and math.isfinite(rates[0]) else 0.0
    if self._last is not None and taken > self._last:
      eyes.move(max(float(sm["carState"].vEgo), 0.0), turn, min(taken - self._last, 0.5))
    self._last = taken
    if sm.seen["gpsLocationExternal"] and (fix := sm["gpsLocationExternal"]).hasFix and fix.horizontalAccuracy < 25:
      stamp = sm.logMonoTime["gpsLocationExternal"]
      eyes.roads.fix(stamp, fix.latitude, fix.longitude, bearing(fix), max(taken - stamp / 1e9, 0.0))
    if sm.logMonoTime["modelV2"] != self._model and len(model.laneLines) == 4 and len(model.roadEdges) == 2 and len(model.position.x) == 33:
      self._model = sm.logMonoTime["modelV2"]
      eyes.model([-np.array(line.y) for line in model.laneLines], list(model.laneLineProbs), [-np.array(edge.y) for edge in model.roadEdges],
                 list(model.roadEdgeStds), np.array(model.position.x), -np.array(model.position.y))
    picture, new = Picture(y, uv, self._camera), False
    if self._frame % 4 == 0:
      eyes.read_paint(picture, 0.2)
      eyes.compare(0.2)
      new = True
    if self._frame % 5 == 0:
      leads = model.leadsV3
      lead = (float(leads[0].x[0]), -float(leads[0].y[0]), float(leads[0].prob)) if len(leads) and len(leads[0].x) else None
      eyes.look(picture, lead, 0.25)
      new = True
    self._frame += 1
    if new:
      self._report = {**eyes.report(), "at": taken}

  def read(self, now: float) -> dict | None:
    report, self._report = self._report, None
    return report

  def close(self) -> None:
    pass


class _CanMessage:
  """One recorded batch of CAN frames, for the reader of the factory camera's list."""
  def __init__(self, event):
    self.can = event.can

  def find(self, _needle) -> int:
    return 0


class Screen:
  """The car screen's own 3D view, without the car screen."""

  def __init__(self, reports, scratch: Path):
    from openpilot.starpilot.system.starport.drive_view import settings
    from openpilot.starpilot.system.starport.drive_view.nearby import NearbyVehicles
    from openpilot.starpilot.system.starport.drive_view.view import DriveView
    from openpilot.starpilot.ui.runtime_snapshot import display_message
    self._context = self._open()
    self.now, self.sm = 0, Messages()
    self._can: list[_CanMessage] = []
    self.reports = reports
    path = scratch / "view.json"
    settings.write(path, enabled=True, shown=True, cameras=True)
    self._ui = SimpleNamespace(started=True, started_frame=0, is_metric=False, CP=None, params=None, sm=self.sm)
    from openpilot.starpilot.ui.raylib import rl
    native = SimpleNamespace(rl=rl, ui_state=self._ui, display_message=display_message, clock_pair_ns=lambda: (self.now, self.now))
    self.view = DriveView(native, (WIDTH, HEIGHT), path=path, clock=lambda: self.now / 1e9, now_ns=lambda: self.now, read_cameras=lambda *wanted: reports,
                          record=lambda: SimpleNamespace(keep=lambda *args: None, close=lambda: None))

    def drain(_socket):
      waiting, self._can = self._can, []
      return waiting
    self.view._find_nearby = lambda ui: (NearbyVehicles(subscribe=lambda: None, drain=drain, parse=lambda raw: raw)
                                         if NearbyVehicles.supported(ui.CP) else None)

  @staticmethod
  def _open():
    try:
      from openpilot.starpilot.system.starport.headless_egl import HeadlessContext
      return HeadlessContext(WIDTH, HEIGHT)
    except (OSError, RuntimeError):
      from openpilot.starpilot.ui.raylib import rl  # a desktop computer
      rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
      rl.init_window(WIDTH, HEIGHT, "")
      return None

  def take(self, time_ns: int, kind: str, event) -> None:
    if kind == "can":
      self._can.append(_CanMessage(event))
      del self._can[:-200]
      return
    self.sm.take(time_ns, kind, event)
    if kind == "carParams" and self._ui.CP is None:
      self._ui.CP = event.carParams

  def picture(self, now: int) -> np.ndarray | None:
    """The 3D view at that moment as RGBA, or None when it could not be drawn."""
    from openpilot.starpilot.system.starport.drive_view import gl as api
    self.now = self.sm.now = now
    for _ in range(5):
      if self.view.orbit.view == self.reports.view:
        break
      self.view.orbit.next_view()
    engaged = self.sm.seen["selfdriveState"] and bool(self.sm["selfdriveState"].enabled)
    self.view.prepare(SimpleNamespace(engaged=engaged, lateral_active=engaged, brake_lights=False))
    renderer = self.view._renderer
    if renderer is None:
      raise RuntimeError(self.view.notice[2] if self.view.notice else "The 3D view did not start")
    gl, pixels = renderer.gl, np.empty((HEIGHT, WIDTH, 4), np.uint8)
    gl.BindFramebuffer(api.FRAMEBUFFER, renderer.target.resolved)
    gl.ReadPixels(0, 0, WIDTH, HEIGHT, api.RGBA, api.UNSIGNED_BYTE, pixels.ctypes.data)
    gl.BindFramebuffer(api.FRAMEBUFFER, 0)
    return pixels[::-1]

  def close(self) -> None:
    self.view.close()
    if self._context is not None:
      self._context.close()


def _size(path: Path) -> tuple[int, int]:
  found = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, timeout=30, check=True).stdout.strip().strip(",").split(",")
  return int(found[0]), int(found[1])


def _words(plane: np.ndarray, text: str, x: int) -> None:
  (wide, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
  plane[HEIGHT - 38:HEIGHT - 6, x + 6:x + 22 + wide] //= 3
  cv2.putText(plane, text, (x + 14, HEIGHT - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 235, 1, cv2.LINE_AA)


def _segment(folder: Path, screen: Screen, output: Path, label: str, started: list[int]) -> int:
  """One minute of the drive. Returns how many frames it has."""
  log = list(events(folder))
  times = {int(event.narrowRoadEncodeIdx.segmentId): int(event.narrowRoadEncodeIdx.timestampEof) for _, kind, event in log if kind == "narrowRoadEncodeIdx"}
  if not times:
    raise ValueError("The log does not say when its pictures were taken")
  width, height = _size(folder / CAMERA)
  quiet = {"stdin": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
  decode = subprocess.Popen([tool(), "-v", "error", "-nostdin", "-f", "hevc", "-i", str(folder / CAMERA), "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"],
                            stdout=subprocess.PIPE, **quiet)
  encode = subprocess.Popen([tool(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{2 * WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-g", str(2 * FPS), "-pix_fmt", "yuv420p", "-f", "mp4", str(output)],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  whole, count, position = width * height * 3 // 2, 0, 0
  y_out, uv_out = np.empty((HEIGHT, 2 * WIDTH), np.uint8), np.empty((HEIGHT // 2, WIDTH * 2 // 2, 2), np.uint8)
  # The camera's picture keeps its shape: cut to 16:9, a little more from the sky than from the hood.
  tall = min(int(width * HEIGHT / WIDTH) // 4 * 4, height)
  top = int((height - tall) * 0.55) // 4 * 4
  try:
    while len(raw := decode.stdout.read(whole)) == whole:
      taken = times.get(count, times[max(times)] + (count - max(times)) * 50_000_000)
      now = taken + SHOWN_AFTER
      while position < len(log) and log[position][0] <= now:
        screen.take(*log[position])
        position += 1
      started[0] = started[0] or now
      data = np.frombuffer(raw, np.uint8)
      y, uv = data[:width * height].reshape(height, width), data[width * height:].reshape(height // 2, width // 2, 2)
      if isinstance(screen.reports, ReadAgain):
        screen.sm.now = now
        screen.reports.feed(screen.sm, y, uv, taken / 1e9)
      picture = screen.picture(now)
      cv2.resize(y[top:top + tall], (WIDTH, HEIGHT), dst=y_out[:, :WIDTH], interpolation=cv2.INTER_AREA)
      uv_out[:, :WIDTH // 2] = cv2.resize(uv[top // 2:(top + tall) // 2], (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA)
      planes = cv2.cvtColor(picture, cv2.COLOR_RGBA2YUV_I420)
      y_out[:, WIDTH:] = planes[:HEIGHT]
      chroma = planes[HEIGHT:].reshape(2, HEIGHT // 2, WIDTH // 2)
      uv_out[:, WIDTH // 2:, 0], uv_out[:, WIDTH // 2:, 1] = chroma[0], chroma[1]
      since = (now - started[0]) // 1_000_000_000
      speed = float(screen.sm["carState"].vEgo) * 2.236936 if screen.sm.seen["carState"] else 0.0
      _words(y_out, f"Road camera  {since // 60}:{since % 60:02d}", 0)
      _words(y_out, f"3D view {label}  {speed:.0f} mph", WIDTH)
      encode.stdin.write(y_out.tobytes())
      encode.stdin.write(uv_out.tobytes())
      count += 1
    while position < len(log):
      screen.take(*log[position])
      position += 1
    encode.stdin.close()
    if encode.wait(120) != 0 or not count:
      raise RuntimeError("The video could not be written")
    return count
  finally:
    for process in (decode, encode):
      if process.poll() is None:
        process.kill()
        process.wait()


def join(parts: list[Path], output: Path) -> None:
  listed = output.with_suffix(".txt")
  listed.write_text("".join(f"file '{part.name}'\n" for part in parts))
  temporary = output.with_name(".joined.mp4")
  try:
    subprocess.run([tool(), "-v", "error", "-y", "-nostdin", "-f", "concat", "-safe", "0", "-i", str(listed), "-c", "copy", "-movflags", "+faststart",
                    str(temporary)], check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
    os.replace(temporary, output)
  finally:
    listed.unlink(missing_ok=True)
    temporary.unlink(missing_ok=True)


def make(route: str) -> Path:
  folder = places.made(route)
  folder.mkdir(parents=True, exist_ok=True)
  minutes = segments(route)
  if not minutes:
    raise ValueError("This drive has no road video")
  begin, end = _span(minutes)
  live = LiveReports(places.live(route))
  reports = live if live.covers(begin, end) >= ENOUGH_LIVE else ReadAgain()
  label = "as it ran" if reports is live else "from the recording"
  scratch = tempfile.TemporaryDirectory(prefix="drive-server-")
  screen, started, parts, problems = Screen(reports, Path(scratch.name)), [begin + SHOWN_AFTER], [], []
  try:
    for done, (number, source) in enumerate(minutes):
      part = folder / f"minute-{number:05d}.mp4"
      if not part.is_file():
        write_status(folder, state="working", done=done, of=len(minutes))
        working = folder / f".minute-{number:05d}.mp4"
        clock = time.monotonic()
        try:
          frames = _segment(source, screen, working, label, started)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
          working.unlink(missing_ok=True)
          problems.append(f"minute {number}: {error}")
          print(problems[-1], flush=True)
          continue
        os.replace(working, part)
        print(f"minute {number}: {frames} frames, {frames / (time.monotonic() - clock):.1f} a second", flush=True)
      parts.append(part)
    if not parts:
      raise RuntimeError(problems[0] if problems else "Nothing could be drawn")
    join(parts, folder / RESULT)
    for part in parts:
      part.unlink()
    write_status(folder, state="done", source="live" if reports is live else "recording", problems=problems[:20])
    return folder / RESULT
  finally:
    screen.close()
    scratch.cleanup()


def _span(minutes: list[tuple[int, Path]]) -> tuple[int, int]:
  """When the drive began and ended, from its first and last logs."""
  moments = []
  for _, folder in (minutes[0], minutes[-1]):
    try:
      times = [int(event.narrowRoadEncodeIdx.timestampEof) for _, kind, event in events(folder) if kind == "narrowRoadEncodeIdx"]
      moments += [times[0], times[-1]] if times else []
    except (OSError, ValueError):
      continue
  if not moments:
    raise ValueError("The logs of this drive cannot be read")
  return min(moments), max(moments)


def main() -> int:
  route = sys.argv[1]
  if not places.ROUTE.match(route):
    raise SystemExit("Not a drive")
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
  if sys.platform == "linux":
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: never outlive the server
  try:
    os.nice(19)
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
  except (AttributeError, OSError):
    pass
  try:
    make(route)
  except Exception as error:
    write_status(places.made(route), state="failed", why=str(error)[:200])
    print(f"{type(error).__name__}: {error}", flush=True)
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
