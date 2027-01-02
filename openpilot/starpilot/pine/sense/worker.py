"""The 3D view's eyes: reads the road cameras in a process of its own and reports lines and things on the road,
and which of the mapped roads around the car agree with them.

It starts and stops with the 3D view and only ever reads. All its work runs with the idle policy, which
any other program interrupts at once, on the processor core that is otherwise kept for the two driving
models and is mostly unused. It also watches those models and the temperature, and rests when either
suffers. Of what it sees only that a vehicle is beside us reaches the lane changes, which then do not begin by themselves (``beside.py``).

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

from openpilot.starpilot.pine.sense.eyes import OPEN_ROAD, Eyes, Looking
from openpilot.starpilot.pine.sense.throttle import Throttle
from openpilot.starpilot.system import first_to_go

CORE = 7
PAINT_EVERY = 0.2  # s
BIG_SETTLED = 10.0  # s a chestnut or Jetlink must have been driving before the graphics chip is used
WIDE_SLOW, WIDE_FAST = 2, 3  # every how manieth look is through the wide camera: cars beside us, and what is close at a junction
LONGEST = 5.0  # s between two pictures, after which the camera was off rather than this process slow
CABIN_EVERY, CABIN_RESTING = 0.2, 0.5  # s between looks through the side windows
GPS_LATE = 0.12  # s after which a fix of the comma's own GPS arrives, measured against the wheel speeds
FOLLOW_EVERY = 0.1  # s, one camera after the other
FOLLOW_REST = 5.0  # times as long as it took, the least until the next
SOLID_EVERY, SOLID_REST = 0.12, 2.0  # s between looks for walls while driving slowly, and times as long as the last one took
MAX_AGE = 0.35  # s, the oldest picture worth reading
REAR_EVERY = 0.09  # s between two reports for the rear camera's sake alone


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
  from openpilot.starpilot.pine.sense.paint import Picture
  buffer = client.recv(100)
  if buffer is None or camera is None:
    return None
  height, width, stride = client.height, client.width, client.stride
  data = np.asarray(buffer.data, np.uint8)
  y = data[:stride * height].reshape(height, stride)[:, :width]
  offset = client.uv_offset
  uv = data[offset:offset + stride * (height // 2)].reshape(height // 2, stride // 2, 2)[:, :width // 2]
  return Picture(y, uv, camera)


def stored_roads():
  """The map matcher, reading the tiles that navtilesd keeps on the comma."""
  from openpilot.starpilot.navigation.offline_roads import OfflineState, TileStore
  from openpilot.starpilot.navigation.road_detail import decode
  from openpilot.starpilot.navigation.road_tiles import TileFormatError
  from openpilot.starpilot.pine.sense.roadmap import RoadMap
  from openpilot.starpilot.navigation.state_roads import StateRoads
  store = TileStore()
  states = StateRoads(store.root)

  def load(key):
    raw = store.read_detail(key)
    try:
      if raw is not None:
        return decode(raw)
    except TileFormatError:
      pass
    return states.tile(key)  # roads without driveways, crosswalks and lights are better than none

  def missing() -> str:
    status = OfflineState(store.root).status() or {}
    if not status.get("hasKey", True):
      return "no Mapbox key"
    return {"key": "Mapbox key refused", "budget": "free map data used up", "server": "Mapbox does not answer",
            "network": "no internet"}.get(
      status.get("failure"), "no map here and offline" if status.get("network") == "offline" else "no map downloaded here")
  return RoadMap(load, missing, states.counted)


def run(sock: socket.socket, *, cameras_on: bool = True, boost: bool = False, roads_on: bool = True) -> None:
  import openpilot.cereal.messaging as messaging
  from msgq.visionipc import VisionIpcClient
  from openpilot.cereal.visionipc import VisionStreamType
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  from openpilot.starpilot.pine.beside import tell
  from openpilot.starpilot.pine.rear.receiver import behind
  from openpilot.starpilot.pine.sense.detector import YoloCpu
  from openpilot.starpilot.pine.sense.view_from import FISHEYE_FOCAL, Camera
  from openpilot.starpilot.system.memory import give_back, used_here

  sock.setblocking(False)
  parent = os.getppid()
  small, faces, windows, gps, trouble = None, None, None, (), ""
  if cameras_on:
    try:
      from openpilot.starpilot.pine.sense.faces import Faces
      small, faces = YoloCpu(), Faces()
    except Exception as error:  # the map does not need it
      if not roads_on:
        raise
      small, cameras_on, trouble = None, False, f"detector off, map only: {type(error).__name__}: {error}"
  if cameras_on:
    try:
      from openpilot.starpilot.pine.sense.cabin import Windows
      windows = Windows()
    except Exception as error:
      trouble = f"no look through the side windows: {type(error).__name__}: {error}"
  if roads_on:
    from openpilot.starpilot.gps.source import GPS_SERVICES, bearing, select_location
    gps = GPS_SERVICES
  eyes, throttle = Eyes(small, faces, stored_roads() if roads_on else None, windows), Throttle()
  large = None
  boost_failed = not (boost and cameras_on)
  sm = messaging.SubMaster(["modelV2", "carState", "extrinsicsCalibration", "deviceState", "narrowRoadCameraState", *gps])
  narrow = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
  cabin = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_CABIN, True)
  cameras: dict[str, Camera | None] = {"narrow": None, "wide": None}
  turn, big_since, seen_beside = 0.0, None, (False, False)
  last_eof, last_speed, told_behind = 0, 0.0, 0.0
  next_paint = next_look = last_look = last_paint = next_cabin = last_cabin = 0.0
  next_follow = next_solid = last_behind = 0.0
  walls_in = ""  # the camera they are looked for in
  looks = follows = 0
  looking: Looking | None = None
  spent: dict[str, list[float]] = {"paint": [], "look": [], "place": [], "follow": [], "walls": [], "windows": []}
  told = time.monotonic()

  def say(**message) -> bool:
    try:
      sock.send(json.dumps(message, separators=(",", ":")).encode())
      return True
    except BlockingIOError:
      return False  # the view is busy; the next message says the same, but newer

  def listen() -> None:
    """What the view wants."""
    try:
      while True:
        wants = json.loads(sock.recv(1 << 12))
        eyes.map_on = bool(wants.get("map", eyes.map_on))
    except (BlockingIOError, ValueError):
      pass

  if trouble:
    say(note=trouble)
  while os.getppid() == parent:
    listen()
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
      device = DEVICE_CAMERAS.get((str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor)))
      cabin_focal = device.cabin.focal_length * FISHEYE_FOCAL if device is not None else 0.0
    rests = throttle.rests
    if sm.updated["modelV2"]:
      model = sm["modelV2"]
      throttle.model(model.modelExecutionTime * 1000, model.frameDropPerc, now, disturbing=now - last_look < 1.0, remote=bool(model.big))
      rates = model.orientationRate.z
      turn = -float(rates[0]) if len(rates) and math.isfinite(rates[0]) else 0.0
      if len(model.laneLines) == 4 and len(model.roadEdges) == 2 and len(model.laneLineProbs) == 4 and len(model.position.x) == 33:
        eyes.model([-np.array(line.y) for line in model.laneLines], list(model.laneLineProbs), [-np.array(edge.y) for edge in model.roadEdges],
                   list(model.roadEdgeStds), np.array(model.position.x), -np.array(model.position.y), [np.array(line.z) for line in model.laneLines])
      big_since = (big_since or now) if model.big else None
    eof = int(narrow.timestamp_eof)
    if picture is None or not eof or not sm.seen["modelV2"] or not sm.seen["carState"]:
      continue
    speed = max(float(sm["carState"].vEgo), 0.0)
    if sm["carState"].gearShifter == "reverse":
      speed = -speed
    if last_eof and eof > last_eof:
      # However long the last look took, the car went on driving: no time may be left out, or everything here falls behind it.
      monitor = bool(sm["carState"].leftBlindspot) or seen_beside[0], bool(sm["carState"].rightBlindspot) or seen_beside[1]
      eyes.move((speed + last_speed) / 2, turn, min((eof - last_eof) / 1e9, LONGEST), monitor)
    last_eof, last_speed = eof, speed
    if gps and any(sm.updated[service] for service in gps) and (fix := select_location(sm, time.monotonic_ns())) is not None:
      stamp, place = fix
      # How far the car has come from there when the picture was taken, which is the time everything here is kept at.
      taken = eof - (time.clock_gettime_ns(time.CLOCK_BOOTTIME) - time.monotonic_ns())
      eyes.roads.fix(stamp, place.latitude, place.longitude, bearing(place), (taken - stamp) / 1e9 + GPS_LATE, float(place.horizontalAccuracy))
    if gps and sm.updated["starpilotNavigation"]:
      eyes.route.read(sm["starpilotNavigation"], sm.logMonoTime["starpilotNavigation"], sm.valid["starpilotNavigation"])
    age = time.clock_gettime(time.CLOCK_BOOTTIME) - eof / 1e9
    if not 0 <= age < MAX_AGE:
      continue

    # The larger detector, while something else does the driving model's work.
    if big_since is None and large is not None:
      large.close()
      large, eyes.detector = None, small
    if big_since is not None and not boost_failed and now - big_since > BIG_SETTLED:
      from openpilot.starpilot.pine.sense.gpu import YoloGpu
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
    if (report := behind(now, told_behind)) is not None:
      # Everything here is where it was when the newest picture was taken.
      eyes.behind(report, now - age - report["at"])
      told_behind, fresh = report["told"], now - last_behind > REAR_EVERY or fresh
      last_behind = now if fresh else last_behind
    if now >= next_paint:
      began = time.monotonic()
      if cameras_on:
        eyes.read_paint(picture, min(now - last_paint, 1.0))
        spent["paint"].append(time.monotonic() - began)
      eyes.compare(min(now - last_paint, 1.0))
      next_paint, last_paint, fresh = began + PAINT_EVERY, now, True
    wait = throttle.pause(now, float(sm["deviceState"].maxTempC) if sm.seen["deviceState"] else 0.0)
    if throttle.rests > rests:
      say(note=f"detector resting: {throttle.reason}")
    leads = sm["modelV2"].leadsV3
    lead = (float(leads[0].x[0]), -float(leads[0].y[0]), float(leads[0].prob)) if len(leads) and len(leads[0].x) else None
    try:
      if looking is not None and looking.detector is not eyes.detector:
        looking = None  # its detector is gone, and its answer with it
        eyes.give_up()
      if looking is not None and looking.done:
        view, over = _picture(wide, cameras["wide"]) if looking.which == "wide" else picture, looking
        looking, last_look = None, now
        spent["look"].append(over.took)
        next_look = time.monotonic() + max(over.took * (wait or 0.0), 0.4 if speed < 0.3 else 0.0)
        if over.error is not None:
          raise over.error
        if view is None:
          eyes.give_up()
        else:
          began = time.thread_time()
          eyes.finish(*over.answer, view, lead)
          spent["place"].append(time.thread_time() - began)
          fresh = True
      elif cameras_on and now >= next_follow:
        # The one camera and then the other. However slow the comma is, this leaves most of the core to the detector.
        other = "wide" if follows % 2 and wide.is_connected() else "narrow"
        view = _picture(wide, cameras["wide"]) if other == "wide" else picture
        follows += 1
        if view is not None:
          began = time.thread_time()
          eyes.follow(view, other, lead)
          took = time.thread_time() - began
          spent["follow"].append(took)
          next_follow = now + max(FOLLOW_EVERY, took * FOLLOW_REST)
      if cameras_on and not eyes.slow():
        eyes.solid.rest()
      elif cameras_on and now >= next_solid:
        # The wide camera, which also shows what we turn toward; the other one only where there is no wide one.
        which = "wide" if wide.is_connected() and cameras["wide"] is not None else "narrow"
        view = _picture(wide, cameras["wide"]) if which == "wide" else picture
        if view is not None:
          began = time.thread_time()
          if which != walls_in:
            eyes.solid.rest()
          try:
            eyes.look_for_walls(view, which)
          except Exception as error:  # everything else goes on without it
            eyes.solid, next_solid = type(eyes.solid)(), math.inf
            say(note=f"no look for walls: {type(error).__name__}: {error}")
            continue
          walls_in, took = which, time.thread_time() - began
          spent["walls"].append(took)
          next_solid = now + max(SOLID_EVERY, took * SOLID_REST)
      if cameras_on and looking is None and wait is not None and now >= next_look:
        looks += 1
        view, which = picture, "narrow"
        if looks % (WIDE_FAST if speed > OPEN_ROAD and not eyes.near_us() else WIDE_SLOW) == 0 and wide.is_connected():
          if (seen := _picture(wide, cameras["wide"])) is not None:
            view, which = seen, "wide"
        looking, last_look = Looking(eyes.detector, eyes.begin(view, which), which), now
    except Exception as error:
      looking = None
      eyes.give_up()
      if eyes.detector is small:
        if not roads_on:
          raise
        cameras_on, boost_failed = False, True  # the map goes on without it
        say(note=f"detector off, map only: {type(error).__name__}: {error}")
        continue
      boost_failed = True
      large.close()
      large, eyes.detector = None, small
      say(note=f"larger detector off: {error}")
    if windows is not None and cameras_on and now >= next_cabin:
      # Not much work, but the only thing that sees who is beside us: also while the detector rests for the driving model, only less often.
      began = time.monotonic()
      if not cabin.is_connected():
        cabin.connect(False)
      seen = _picture(cabin, cameras["narrow"]) if cabin.is_connected() else None
      past = min(now - last_cabin, 1.0)
      if seen is not None:
        device_tilt = float(sm["extrinsicsCalibration"].rpyCalib[1]) if len(sm["extrinsicsCalibration"].rpyCalib) == 3 else 0.0
        try:
          windows.look(seen.y, seen.uv, cabin_focal, device_tilt, past)
          eyes.tracker.through_windows(windows.report())
          spent["windows"].append(time.monotonic() - began)
        except Exception as error:
          eyes.windows = windows = None
          seen_beside = False, False
          say(note=f"no look through the side windows: {type(error).__name__}: {error}")
          continue
      else:
        windows.rest(past)
      last_cabin, fresh, seen_beside = now, True, windows.beside
      tell(*seen_beside)
      next_cabin = began + max(CABIN_EVERY if wait is not None else CABIN_RESTING, 6.0 * (time.monotonic() - began))
    if fresh:
      age = time.clock_gettime(time.CLOCK_BOOTTIME) - eof / 1e9
      report = eyes.report()
      if not say(age=round(age, 3), **(report if cameras_on else {key: report[key] for key in ("map", "route") if key in report})) and roads_on:
        eyes.roads.again()  # what is sent only once is sent again
        eyes.route.again()
    if now - told > 60.0:
      give_back()
      texts = [f"{name} {len(times) / (now - told):.1f}/s at {1000 * float(np.median(times)):.0f} ms" for name, times in spent.items() if times]
      rests = f", rested {throttle.rests}x: {throttle.reason}" if throttle.rests else ""
      mapped = f"; map {eyes.roads.state} {eyes.roads.why}".rstrip() if eyes.roads is not None else ""
      say(note=f"camera reading: {', '.join(texts) or 'resting'}; {eyes.detector.name if cameras_on else 'cameras off'}{mapped}, " +
               f"driving model {throttle.recent:.1f} ms (usually {throttle.usual:.1f}){rests}, " +
               f"memory {used_here():.0f} MB, comma {sm['deviceState'].memoryUsagePercent}% full")
      told, spent = now, {name: [] for name in spent}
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
    mounted["wide"] = camera.mounted(device.wide_road.width, device.wide_road.height, device.wide_road.focal_length, rpy, up, tilt, fisheye=True)
  return mounted


def main() -> None:
  first_to_go.offer(first_to_go.PINE)
  _settle_in()
  sock = socket.socket(fileno=int(sys.argv[1]))
  try:
    run(sock, cameras_on="--no-cameras" not in sys.argv, boost="--larger" in sys.argv, roads_on="--no-map" not in sys.argv)
  except (BrokenPipeError, ConnectionResetError, ConnectionRefusedError):
    pass  # the view closed


if __name__ == "__main__":
  main()
