"""The 3D view's eyes: reads the road cameras in a process of its own and reports lines and things on the road.

It starts and stops with the 3D view and only ever reads. All its work runs with the idle policy, which
any other program interrupts at once, on the processor core that is otherwise kept for the two driving
models and is mostly unused. It also watches those models and the temperature, and rests when either
suffers. Nothing here reaches the car's controls.

Struct on the wire: one JSON document per message (see ``client``).
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time

import numpy as np

CORE = 7
MODEL_X = 192.0 * (np.arange(33) / 32.0) ** 2
PAINT_EVERY = 0.2  # s
SHARE = 0.45  # of the core's time the detector may use
WARM, HOT = 84.0, 90.0  # degrees C at which the detector slows down, and stops; the comma itself warns at 96
SLOWER = 1.12  # the driving model taking this much longer than usual means it is being disturbed
REST = 20.0  # s
SLOWER_REMOTE = 1.25  # the same with a Chestnut or Jetlink, whose cable and own load add some variation
RESTS = 3  # after this many that helped the detector stays off until the view is opened again
BIG_SETTLED = 10.0  # s a chestnut or Jetlink must have been driving before the graphics chip is used
MAX_AGE = 0.35  # s, the oldest picture worth reading


class Throttle:
  """Decides whether the detector may run now."""

  def __init__(self):
    self.usual = self.recent = 0.0
    self._samples = 0
    self._remote = False
    self._slow = 0.0  # how slow the driving model was when the current rest began
    self._until = 0.0
    self.rests = 0
    self.reason = ""

  def model(self, milliseconds: float, dropped: float, now: float, disturbing: bool, remote: bool = False) -> None:
    if not math.isfinite(milliseconds) or milliseconds <= 0:
      return
    if remote != self._remote:  # another processor drives now: learn its usual time first
      self._remote, self._samples, self.usual, self.recent, self._slow = remote, 0, 0.0, 0.0, 0.0
    self._samples += 1
    self.recent = milliseconds if self.recent == 0 else self.recent + (milliseconds - self.recent) * 0.05
    if self._slow and now >= self._until:
      if self.recent > self._slow * 0.95:  # no faster without us: it was not our doing
        self.rests -= 1
      self._slow = 0.0
    slower = self.usual * (SLOWER_REMOTE if remote else SLOWER) + 0.5
    if self._samples < 60 or not disturbing:
      self.usual = self.recent if self.usual == 0 else self.usual + (self.recent - self.usual) * 0.02
    elif now >= self._until and (self.recent > slower or dropped > 2.0):
      self._until, self.rests, self._slow = now + REST, self.rests + 1, self.recent if self.recent > slower else math.inf
      self.reason = f"driving model at {self.recent:.0f} ms instead of {self.usual:.0f}"
      self.recent = self.usual

  def pause(self, now: float, temperature: float) -> float | None:
    """How many times its own run time the detector must wait, or None when it may not run at all."""
    if now < self._until or self.rests >= RESTS or temperature > HOT:
      return None
    return (1 / SHARE - 1) * (2.5 if temperature > WARM else 1.0)


class Eyes:
  """Everything but the messages and cameras, so that recorded drives can be replayed through it."""

  def __init__(self, detector):
    from openpilot.starpilot.system.starport.drive_view.sense.paint import PaintReader
    from openpilot.starpilot.system.starport.drive_view.sense.place import Level
    from openpilot.starpilot.system.starport.drive_view.sense.tracks import Tracker
    self.detector = detector
    self.paint, self.tracker = PaintReader(), Tracker()
    self.boxes: list[tuple[float, float, float, float]] = []
    self._boxes_at = -1e9
    self.clock = 0.0
    self._level = Level()
    self._model = None

  def move(self, speed: float, turn: float, dt: float) -> None:
    self.clock += dt
    self.paint.move(speed * dt)
    self.tracker.move(speed, turn, dt)

  def model(self, lines, sure, edges, spread, path_x, path_y) -> None:
    """The driving model's newest view: ``lines`` (4, 33) and ``edges`` (2, 33) to the left at MODEL_X, and its planned path."""
    from openpilot.starpilot.system.starport.drive_view.sense.paint import AHEAD
    values = [np.asarray(value, np.float64) for value in (lines, sure, edges, spread, path_x, path_y)]
    if not all(np.isfinite(value).all() for value in values):
      return
    lines, sure, edges, spread, path_x, path_y = values
    path_x = np.maximum.accumulate(path_x) + np.arange(len(path_x)) * 1e-5
    self._model = (lines, sure, edges, spread, path_x, path_y)
    self._near = (np.stack([np.interp(AHEAD, MODEL_X, line) for line in lines]), np.stack([np.interp(AHEAD, MODEL_X, edge) for edge in edges]))

  def read_paint(self, picture, dt: float) -> None:
    if self._model is not None:
      hidden = self.boxes if self.clock - self._boxes_at < 0.5 else ()
      self.paint.update(picture, self._near[0], self._model[1], self._near[1], self._model[3], hidden, dt)

  def _road_heading(self, x: float) -> float:
    if self._model is None:
      return 0.0
    _, sure, edges, spread, path_x, path_y = self._model
    # The planned path is the best guess of the road, unless we are about to stop or turn off it.
    a, b = max(x - 4.0, 0.0), max(x + 4.0, 8.0)
    if path_x[-1] < 15:
      return 0.0
    b = min(b, path_x[-1])
    a = min(a, b - 6.0)
    return math.atan2(float(np.interp(b, path_x, path_y) - np.interp(a, path_x, path_y)), b - a)

  def _yellow(self, x: float) -> float | None:
    """How far left the yellow line is that divides us from oncoming traffic, or None when there is none."""
    from openpilot.starpilot.system.starport.drive_view.sense.paint import YELLOW
    if self._model is None:
      return None
    lines = self._model[0]
    found = [float(np.interp(max(x, 0.0), MODEL_X, lines[number])) + offset for number, offset, style, _, _ in self.paint.result()
             if style is not None and style & YELLOW and number <= 1]
    return min((value for value in found), default=None)

  def _path(self, x: float) -> float | None:
    if self._model is None or x > self._model[4][-1]:
      return None
    return float(np.interp(x, self._model[4], self._model[5]))

  def look(self, picture, lead, dt: float) -> None:
    from openpilot.starpilot.system.starport.drive_view.sense.place import place
    from openpilot.starpilot.system.starport.drive_view.sense.tracks import Window
    camera = picture.camera
    _, horizon, _ = camera.project(1e5, 0.0)
    found, rows = self.detector.look(picture.y, picture.uv, float(horizon))
    self.boxes = [(box.left, box.top, box.right, box.bottom) for box in found if box.kind != "light"]
    self._boxes_at = self.clock
    seen = place(found, camera, picture.y, picture.uv, rows, self._road_heading, lead, self._level)

    def in_view(x: float, y: float) -> bool:
      if x < 4 or math.hypot(x, y) > 60:
        return False
      u, v, _ = camera.project(x, y)
      return bool(0.03 * camera.width < u < 0.97 * camera.width and v < rows[1] - 0.03 * camera.height)
    self.tracker.update(seen, in_view, self._road_heading, self._yellow, dt,
                        Window(camera, rows[0], rows[1], camera.focal * camera.up * self._level.off))

  def report(self) -> dict:
    return {"lines": [[number, round(offset, 2), style, round(period, 1), round(phase, 2)] for number, offset, style, period, phase in self.paint.result()],
            "things": self.tracker.result(self._path)}


def _settle_in() -> None:
  """The idle policy: everything else on the comma goes first."""
  try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
  except (AttributeError, OSError):
    os.nice(19)
  try:
    os.sched_setaffinity(0, {CORE})
  except (AttributeError, OSError):
    pass


def _picture(client, camera):
  from openpilot.starpilot.system.starport.drive_view.sense.paint import Picture
  buffer = client.recv(100)
  if buffer is None or camera is None:
    return None
  height, width, stride = client.height, client.width, client.stride
  data = np.asarray(buffer.data, np.uint8)
  y = data[:stride * height].reshape(height, stride)[:, :width]
  offset = client.uv_offset
  uv = data[offset:offset + stride * (height // 2)].reshape(height // 2, stride // 2, 2)[:, :width // 2]
  return Picture(y, uv, camera)


def run(sock: socket.socket, boost: bool) -> None:
  import openpilot.cereal.messaging as messaging
  from msgq.visionipc import VisionIpcClient
  from openpilot.cereal.visionipc import VisionStreamType
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  from openpilot.starpilot.system.starport.drive_view.sense.detector import YoloCpu
  from openpilot.starpilot.system.starport.drive_view.sense.view_from import Camera

  sock.setblocking(False)
  parent = os.getppid()
  small = YoloCpu()
  eyes, throttle = Eyes(small), Throttle()
  large = None
  boost_failed = not boost
  sm = messaging.SubMaster(["modelV2", "carState", "extrinsicsCalibration", "deviceState", "narrowRoadCameraState"])
  narrow = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
  cameras: dict[str, Camera | None] = {"narrow": None, "wide": None}
  turn, big_since = 0.0, None
  last_eof = 0
  next_paint = next_look = last_look = last_paint = 0.0
  use_wide = False
  spent: dict[str, list[float]] = {"paint": [], "look": []}
  told = time.monotonic()

  def say(**message) -> None:
    try:
      sock.send(json.dumps(message, separators=(",", ":")).encode())
    except BlockingIOError:
      pass  # the view is busy; the next message says the same, but newer

  while os.getppid() == parent:
    if not narrow.is_connected() and not narrow.connect(False):
      time.sleep(0.2)
      continue
    if not wide.is_connected():
      wide.connect(False)
    picture = _picture(narrow, cameras["narrow"])
    sm.update(0)
    now = time.monotonic()
    if sm.updated["extrinsicsCalibration"] or cameras["narrow"] is None:
      cameras = _mount(sm, DEVICE_CAMERAS, Camera, narrow, wide)
    rests = throttle.rests
    if sm.updated["modelV2"]:
      model = sm["modelV2"]
      throttle.model(model.modelExecutionTime * 1000, model.frameDropPerc, now, disturbing=now - last_look < 1.0, remote=bool(model.big))
      rates = model.orientationRate.z
      turn = -float(rates[0]) if len(rates) and math.isfinite(rates[0]) else 0.0
      if len(model.laneLines) == 4 and len(model.roadEdges) == 2 and len(model.laneLineProbs) == 4 and len(model.position.x) == 33:
        eyes.model([-np.array(line.y) for line in model.laneLines], list(model.laneLineProbs), [-np.array(edge.y) for edge in model.roadEdges],
                   list(model.roadEdgeStds), np.array(model.position.x), -np.array(model.position.y))
      big_since = (big_since or now) if model.big else None
    eof = int(narrow.timestamp_eof)
    if picture is None or not eof or not sm.seen["modelV2"] or not sm.seen["carState"]:
      continue
    speed = max(float(sm["carState"].vEgo), 0.0)
    if sm["carState"].gearShifter == "reverse":
      speed = -speed
    if last_eof and eof > last_eof:
      eyes.move(speed, turn, min((eof - last_eof) / 1e9, 0.5))
    last_eof = eof
    age = time.clock_gettime(time.CLOCK_BOOTTIME) - eof / 1e9
    if not 0 <= age < MAX_AGE:
      continue

    # The larger detector, while something else does the driving model's work.
    if big_since is None and large is not None:
      large.close()
      large, eyes.detector = None, small
    if big_since is not None and not boost_failed and now - big_since > BIG_SETTLED:
      from openpilot.starpilot.system.starport.drive_view.sense.gpu import YoloGpu
      try:
        large = large or YoloGpu()
        eyes.detector = large if large.poll() else small
      except (OSError, RuntimeError, TimeoutError, EOFError) as error:
        boost_failed = True
        if large is not None:
          large.close()
        large, eyes.detector = None, small
        say(note=f"larger detector off: {error}")

    fresh = False
    if now >= next_paint:
      began = time.monotonic()
      eyes.read_paint(picture, min(now - last_paint, 1.0))
      spent["paint"].append(time.monotonic() - began)
      next_paint, last_paint, fresh = began + PAINT_EVERY, now, True
    wait = throttle.pause(now, float(sm["deviceState"].maxTempC) if sm.seen["deviceState"] else 0.0)
    if throttle.rests > rests:
      say(note=f"detector resting: {throttle.reason}")
    if wait is not None and now >= next_look:
      view = picture
      if use_wide and wide.is_connected():
        view = _picture(wide, cameras["wide"]) or picture
      use_wide = not use_wide
      leads = sm["modelV2"].leadsV3
      lead = (float(leads[0].x[0]), -float(leads[0].y[0]), float(leads[0].prob)) if len(leads) and len(leads[0].x) else None
      began = time.monotonic()
      try:
        eyes.look(view, lead, min(now - last_look, 1.0))
      except (OSError, RuntimeError, TimeoutError, EOFError) as error:
        if eyes.detector is small:
          raise
        boost_failed = True
        large.close()
        large, eyes.detector = None, small
        say(note=f"larger detector off: {error}")
      took = time.monotonic() - began
      spent["look"].append(took)
      last_look, fresh = now, True
      next_look = time.monotonic() + max(took * wait, 0.4 if speed < 0.3 else 0.0)
    if fresh:
      age = time.clock_gettime(time.CLOCK_BOOTTIME) - eof / 1e9
      say(age=round(age, 3), **eyes.report())
    if now - told > 60.0:
      texts = [f"{name} {len(times) / (now - told):.1f}/s at {1000 * float(np.median(times)):.0f} ms" for name, times in spent.items() if times]
      rests = f", rested {throttle.rests}x: {throttle.reason}" if throttle.rests else ""
      say(note=f"camera reading: {', '.join(texts) or 'resting'}; {eyes.detector.name}, " +
               f"driving model {throttle.recent:.1f} ms (usually {throttle.usual:.1f}){rests}")
      told, spent = now, {"paint": [], "look": []}
  if large is not None:
    large.close()


def _mount(sm, known, camera, narrow, wide) -> dict:
  """Both cameras where the calibration says they point; straight ahead until there is one."""
  if not sm.seen["deviceState"] or not sm.seen["narrowRoadCameraState"]:
    return {"narrow": None, "wide": None}
  device = known.get((str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor)))
  if device is None:
    return {"narrow": None, "wide": None}
  live = sm["extrinsicsCalibration"]
  good = sm.seen["extrinsicsCalibration"] and len(live.rpyCalib) == 3 and all(math.isfinite(value) for value in live.rpyCalib)
  rpy = tuple(live.rpyCalib) if good else (0.0, 0.0, 0.0)
  up = float(live.height[0]) if good and len(live.height) and 0.8 < live.height[0] < 2.2 else 1.22
  tilt = tuple(live.wideFromDeviceEuler) if good and len(live.wideFromDeviceEuler) == 3 else (0.0, 0.0, 0.0)
  mounted = {"narrow": camera.mounted(device.narrow_road.width, device.narrow_road.height, device.narrow_road.focal_length, rpy, up), "wide": None}
  if device.wide_road.width:
    mounted["wide"] = camera.mounted(device.wide_road.width, device.wide_road.height, device.wide_road.focal_length, rpy, up, tilt)
  return mounted


def main() -> None:
  _settle_in()
  sock = socket.socket(fileno=int(sys.argv[1]))
  try:
    run(sock, boost="--larger" in sys.argv)
  except (BrokenPipeError, ConnectionResetError, ConnectionRefusedError):
    pass  # the view closed


if __name__ == "__main__":
  main()
