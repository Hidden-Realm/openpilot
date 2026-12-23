"""The 3D view's camera reader: geometry, paint, things on the road, when it rests, and how its reports are drawn."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from openpilot.starpilot.system.starport.drive_view.lines import Markings
from openpilot.starpilot.system.starport.drive_view.scene import (DASHED, DISTANCE, DOUBLE, LEFT_DASHED, MEDIAN, PAINT, RIGHT_DASHED, ROW_LANES,
                                                                  ROW_LANES_BEHIND, ROW_MEDIAN, ROW_ROAD, TURN, YELLOW)
from openpilot.starpilot.system.starport.drive_view.sense import client as client_module, paint
from openpilot.starpilot.system.starport.drive_view.sense.client import CameraReader
from openpilot.starpilot.system.starport.drive_view.sense.detector import ASSETS, Found, YoloCpu
from openpilot.starpilot.system.starport.drive_view.sense.paint import AHEAD, PaintReader, Picture
from openpilot.starpilot.system.starport.drive_view.sense.fit import SIZES
from openpilot.starpilot.system.starport.drive_view.sense.place import Level, lit, place
from openpilot.starpilot.system.starport.drive_view.sense.tracks import Sighting, Tracker, Window
from openpilot.starpilot.system.starport.drive_view.sense.view_from import Camera
from openpilot.starpilot.system.starport.drive_view.sense.worker import HOT, REST, RESTS, Throttle
from openpilot.starpilot.system.starport.drive_view.world import World
from openpilot.starpilot.system.starport.tests.test_drive_view import Rig, drive, model, named

WIDTH, HEIGHT = 1344, 760
CAMERA = Camera.mounted(WIDTH, HEIGHT, 1141.5, (0.0, 0.02, -0.01), 1.22)
BOTH = LEFT_DASHED | RIGHT_DASHED


# Geometry

def test_a_place_on_the_road_and_back():
  for x, y in ((8.0, 2.0), (30.0, -4.0), (70.0, 0.0)):
    u, v, ahead = CAMERA.project(x, y)
    assert CAMERA.on_ground(float(u), float(v)) == pytest.approx((x, y), rel=1e-6) and ahead > 0
  left, right = CAMERA.project(20.0, 2.0)[0], CAMERA.project(20.0, -2.0)[0]
  assert left < right and CAMERA.on_ground(WIDTH / 2, 0) is None


# Paint

_v, _u = np.mgrid[:HEIGHT, :WIDTH]
_rays = np.stack(((_u - WIDTH / 2) / CAMERA.focal, (_v - HEIGHT / 2) / CAMERA.focal, np.ones(_u.shape)), axis=-1) @ CAMERA.rotation
_down = _rays[..., 2] < -0.012
_reach = np.where(_down, CAMERA.up / np.where(_down, -_rays[..., 2], 1.0), 0.0)
GROUND_X, GROUND_Y = _rays[..., 0] * _reach, _rays[..., 1] * _reach
NOISE = np.random.default_rng(3).normal(0, 2.5, _u.shape)


def road(travel, lines):
  """A picture of gray road with ``lines``: (meters left, yellow, dashes or None) where dashes is (spacing, length, first)."""
  y, u, v = np.where(_down, 95.0, 180.0) + NOISE, np.full(_u.shape, 128.0), np.full(_u.shape, 128.0)
  for left, yellow, dashes in lines:
    on = _down & (abs(GROUND_Y - left) < 0.06)
    if dashes is not None:
      spacing, length, first = dashes
      on &= (GROUND_X + travel - first) % spacing < length
    y[on], u[on], v[on] = (165, 85, 145) if yellow else (200, 128, 128)
  uv = np.stack((u, v), axis=-1).reshape(HEIGHT // 2, 2, WIDTH // 2, 2, 2).mean(axis=(1, 3))
  return Picture(np.clip(y, 0, 255).astype(np.uint8), uv.astype(np.uint8), CAMERA)


def read(lines, sure=(0.9, 0.95, 0.95, 0.9), edges=(9.0, -9.0), meters=50.0, step=2.5):
  reader = PaintReader()
  places = np.repeat(np.array([[5.4], [1.8], [-1.8], [-5.4]]), len(AHEAD), axis=1)
  sides = np.repeat(np.array(edges)[:, None], len(AHEAD), axis=1)
  for travel in np.arange(0.0, meters, step):
    reader.update(road(travel, lines), places, sure, sides, (0.3, 0.3), dt=0.2)
    reader.move(step)
  return {(number, round(offset, 1)): (style, period, phase) for number, offset, style, period, phase in reader.result()}


def test_dashed_solid_and_yellow_lines_are_told_apart():
  seen = read([(5.4, True, None), (1.8, False, (12.2, 3.0, 4.0)), (-1.8, False, (7.5, 2.5, 0.0)), (-5.4, False, None)])
  styles = {number: style for (number, offset), (style, _, _) in seen.items() if offset == 0}
  assert styles == {0: YELLOW, 1: BOTH, 2: BOTH, 3: 0}
  _, period, phase = seen[1, 0.0]
  assert period == pytest.approx(12.2, abs=0.35)
  # A dash's middle is where one was painted: 4 m from the start plus half its length, seen from the car 50 m on.
  assert abs((phase + 50.0 - 5.5 + 6.1) % 12.2 - 6.1) < 1.3
  assert seen[2, 0.0][1] == pytest.approx(7.5, abs=0.35)


def test_a_double_yellow_line_is_two_lines():
  seen = read([(1.90, True, None), (1.70, True, None), (-1.8, False, None)], sure=(0.05, 0.95, 0.95, 0.05), edges=(6.0, -3.5))
  assert seen[1, 0.0][0] == YELLOW | DOUBLE and seen[2, 0.0][0] == 0


def test_lanes_beyond_the_models_lines_are_found_only_where_there_is_paint():
  seen = read([(5.4, True, None), (1.8, False, (12.2, 3.0, 4.0)), (-1.8, False, (12.2, 3.0, 4.0)), (-5.4, False, (12.2, 3.0, 4.0)), (-9.0, False, None)],
              edges=(6.5, -12.0))
  further = [(number, offset, style) for (number, offset), (style, _, _) in seen.items() if offset]
  assert further == [(3, pytest.approx(-3.6, abs=0.2), 0)]
  assert not [key for key in read([(1.8, True, None), (-1.8, False, None)], sure=(0.05, 0.95, 0.95, 0.05), edges=(9.0, -9.0)) if key[1]]


def test_an_unpainted_road_has_no_line_styles():
  assert all(style is None for style, _, _ in read([]).values())


# Things on the road

def box(kind, x, y, turned=0.0, camera=CAMERA):
  """What a perfect detector returns for something standing at ``x``, ``y``: the outline of its real shape."""
  from openpilot.starpilot.system.starport.drive_view.sense.fit import BODIES, BRICK, outlines
  one = np.ones(1)
  left, top, right, bottom = outlines(camera, x * one, y * one, one, turned * one, np.array([SIZES[kind]]), BODIES.get(kind, BRICK)[None], 0.0)[0]
  return Found({"pickup": "truck", "van": "bus"}.get(kind, kind), 0.8, max(left, 0.0), max(top, 0.0), min(right, WIDTH), min(bottom, HEIGHT))


GRAY = np.full((HEIGHT, WIDTH), 90, np.uint8), np.full((HEIGHT // 2, WIDTH // 2, 2), 128, np.uint8)


def follow(things, seconds=3.0, speed=10.0, **values):
  """``things``: (kind, x, y, own speed, turned) followed for a while at five looks a second."""
  tracker, dt = Tracker(), 0.2
  view = Window(CAMERA, 0, HEIGHT, 0.0)
  for step in range(round(seconds / dt)):
    now = [(kind, x + (own - speed) * step * dt, y, turned) for kind, x, y, own, turned in things]
    seen = place([box(kind, x, y, turned) for kind, x, y, turned in now if x > 7], CAMERA, *GRAY, (0, HEIGHT), lambda x: 0.0)
    if step:
      tracker.move(speed, 0.0, dt)
    tracker.update(seen, lambda x, y: x > 5, lambda x: 0.0, values.get("center"), dt, view)
  return tracker, now


def test_parked_and_driving_cars_are_placed_and_told_apart():
  tracker, now = follow([("car", 60.0, -7.0, 0.0, 0.0), ("car", 25.0, 3.6, 12.0, 0.0), ("truck", 45.0, -3.6, 10.0, 0.0)])
  known = sorted(tracker.result(), key=lambda thing: thing["y"])
  assert [thing["kind"] for thing in known] == ["car", "truck", "car"]
  parked, truck, passing = known
  assert not parked["moving"] and passing["moving"]
  assert passing["vx"] == pytest.approx(12, abs=3) and abs(passing["yaw"]) < 0.3
  for thing, (_, x, y, _) in zip(known, (now[0], now[2], now[1]), strict=True):
    assert thing["x"] == pytest.approx(x, rel=0.15, abs=1.5) and thing["y"] == pytest.approx(y, abs=0.8)


@pytest.mark.parametrize("kind", ["car", "pickup", "van", "truck", "bus"])
@pytest.mark.parametrize("turned", [0.0, math.pi / 2])
def test_one_picture_tells_where_a_vehicle_stands_what_it_is_and_which_way(kind, turned):
  for x, y in ((18.0, 4.0), (30.0, -6.0), (45.0, 4.0)):
    if x == 18 and turned and kind in ("truck", "bus"):
      continue  # longer than the picture is wide there
    seen, = place([box(kind, x, y, turned)], CAMERA, *GRAY, (0, HEIGHT), lambda x: 0.0)
    assert (seen.x, seen.y) == pytest.approx((x, y), abs=0.02 * x + 0.3)
    assert seen.kind == kind and (seen.across > 0) == (turned > 0)


def test_a_row_of_parked_cars_never_overlaps_and_hidden_sides_do_not_mislead():
  from openpilot.starpilot.system.starport.drive_view.boxes import overlap
  row = [("car", 22.0 + 5.4 * number, -5.0, 0.0, 0.0) for number in range(5)]
  tracker, now = follow(row, seconds=2.0, speed=6.0)
  known = tracker.result()
  boxes = [(item["x"], item["y"], item["yaw"], 4.7, 1.85) for item in known]
  assert len(known) >= 4 and not any(overlap(boxes[a], boxes[b], 0.15) for a in range(len(boxes)) for b in range(a))
  for item in known:
    assert min(abs(item["x"] - x) for _, x, _, _ in now) < 1.5


def test_a_wrong_horizon_is_learned_from_the_cars_themselves():
  tilted = Camera.mounted(WIDTH, HEIGHT, 1141.5, (0.0, 0.032, -0.01), 1.22)
  level = Level()
  for look in range(60):
    x = 40.0 - 0.3 * look
    seen, = place([box("car", x, 3.5, camera=tilted)], CAMERA, *GRAY, (0, HEIGHT), lambda x: 0.0, None, level)
  assert seen.x == pytest.approx(x, rel=0.06)


def test_oncoming_traffic_faces_us():
  tracker, _ = follow([("car", 90.0, 3.6, -10.0, 0.0)], seconds=2.4)
  car, = tracker.result()
  assert car["moving"] and car["vx"] < -5 and abs(car["yaw"]) > 2.8


def test_a_parked_car_stays_where_it_is_after_it_leaves_the_picture():
  tracker, _ = follow([("car", 30.0, -4.0, 0.0, 0.0)], seconds=3.0)
  before = tracker.result()[0]
  for _ in range(10):
    tracker.move(10.0, 0.0, 0.2)
  after, = tracker.result()
  assert after["x"] == pytest.approx(before["x"] - 20, abs=0.5) and after["id"] == before["id"]
  for _ in range(20):
    tracker.move(10.0, 0.0, 0.2)
  assert not tracker.result()  # far behind


def test_moving_things_are_not_carried_on_while_the_detector_rests():
  tracker, _ = follow([("car", 25.0, 3.6, 12.0, 0.0)])
  assert tracker.result()
  for _ in range(10):
    tracker.move(10.0, 0.0, 0.2)
  assert not tracker.result()


def test_something_standing_on_the_planned_path_is_not_a_parked_car():
  tracker, _ = follow([("car", 60.0, 0.0, 0.0, 0.0)])
  assert tracker.result() and not tracker.result(lambda x: 0.0)


def test_one_look_is_not_enough():
  tracker = Tracker()
  tracker.update([Sighting("car", 0.9, 20.0, 3.0, 0.0, 1.0, 0.3, -1.0)], lambda x, y: True, lambda x: 0.0)
  assert not tracker.result()


@pytest.mark.parametrize(("lamp", "row", "u", "v"), [("red", 0.2, 100, 210), ("yellow", 0.5, 70, 165), ("green", 0.8, 115, 85)])
def test_the_lit_lamp_of_a_traffic_light(lamp, row, u, v):
  y, uv = np.full((200, 200), 40, np.uint8), np.full((100, 100, 2), 128, np.uint8)
  found = Found("light", 0.8, 80, 40, 120, 160)
  middle = int(40 + row * 120)
  y[middle - 10:middle + 10, 90:110] = 210
  uv[(middle - 10) // 2:(middle + 10) // 2, 45:55] = u, v
  assert lit(y, uv, found) == lamp
  assert lit(np.full_like(y, 40), np.full_like(uv, 128), found) == ""
  painted = np.full_like(uv, 128)
  painted[...] = 60, 165  # a yellow housing in the sun, nothing lit
  assert lit(np.full_like(y, 170), painted, found) == ""


def test_both_detectors_come_with_their_licence_and_the_small_one_runs():
  assert (ASSETS / "yolox_nano.onnx").stat().st_size < 5_000_000 and (ASSETS / "yolox_s.onnx").stat().st_size < 20_000_000
  assert "Apache" in (ASSETS / "README.md").read_text() and "Apache License" in (ASSETS / "LICENSE").read_text()
  found, rows = YoloCpu().look(*GRAY, HEIGHT / 2)
  assert found == [] and 0 <= rows[0] < rows[1] <= HEIGHT


# When it rests

def run_model(throttle, seconds, milliseconds, now=0.0, disturbing=True, remote=False):
  for _ in range(round(seconds * 20)):
    now += 0.05
    busy = disturbing and throttle.pause(now, 60.0) is not None
    throttle.model(milliseconds(busy) if callable(milliseconds) else milliseconds, 0.0, now, busy, remote)
  return now


def test_it_rests_when_the_driving_model_slows_down_because_of_it_and_finally_stays_off():
  throttle = Throttle()
  now = run_model(throttle, 5, 30.0)
  assert throttle.pause(now, 60.0) is not None
  now = run_model(throttle, 3 * REST + 30, lambda busy: 36.0 if busy else 30.0, now)
  assert throttle.rests == RESTS and throttle.pause(now + 1000, 60.0) is None


def test_a_driving_model_that_is_slower_by_itself_does_not_switch_it_off():
  throttle = Throttle()
  now = run_model(throttle, 5, 30.0)
  now = run_model(throttle, 200, 40.0, now)
  assert throttle.rests < RESTS and throttle.pause(now, 60.0) is not None


def test_a_jetlink_taking_over_or_dropping_out_is_not_a_slowdown():
  throttle = Throttle()
  now = run_model(throttle, 10, 25.0)
  now = run_model(throttle, 10, 38.0, now, remote=True)
  run_model(throttle, 10, 30.0, now)
  assert throttle.rests == 0


def test_a_hot_comma_stops_it():
  assert Throttle().pause(0.0, HOT + 1) is None and Throttle().pause(0.0, HOT - 1) > Throttle().pause(0.0, 60.0)


# The view's end of it

class Process:
  returncode = 1

  def __init__(self, sock):
    self.sock, self.running = os.dup(sock.fileno()), True

  def poll(self):
    return None if self.running else 1

  def kill(self):
    self.running = False
    os.close(self.sock)

  def wait(self):
    return 1


def test_the_newest_report_is_taken_and_a_reader_that_keeps_dying_is_left_alone():
  started, notes = [], []

  def start(sock):
    started.append(Process(sock))
    return started[-1]
  reader = CameraReader(report=notes.append, start=start)
  assert reader.read(0.0) is None
  for age in (0.3, 0.1):
    os.write(started[0].sock, json.dumps({"age": age, "lines": [], "things": []}).encode())
  os.write(started[0].sock, json.dumps({"note": "resting"}).encode())
  report = reader.read(10.0)
  assert report["at"] == pytest.approx(9.9) and reader.read(10.1) is None
  assert notes == ["drive view: resting"]
  now = 20.0
  for _ in range(40):
    if started[-1].running:
      started[-1].kill()
    now += client_module.START_AGAIN + 1
    reader.read(now)
  assert len(started) == client_module.STARTS
  reader.close()


def test_the_real_reader_starts_and_ends_with_the_view():
  notes = []
  reader = CameraReader(report=notes.append)
  reader.read(0.0)
  process = reader._process
  with pytest.raises(subprocess.TimeoutExpired):
    process.wait(3.0)  # it waits for cameras that are not there
  reader.close()
  assert process.poll() is not None and not notes


def test_the_view_starts_the_reader_a_little_later_and_stops_it(tmp_path):
  rig, made = Rig(tmp_path, shown=True, cameras=True, larger=True), []

  class Reader:
    def __init__(self, larger):
      self.larger, self.closed, self.reads = larger, False, 0
      made.append(self)

    def read(self, now):
      self.reads += 1
      return {"at": now - 0.1, "lines": [], "things": [thing(1, "van", 20.0, 3.6)]} if self.reads % 4 == 1 else None

    def close(self):
      self.closed = True
  rig.view._read_cameras = Reader
  rig.frame()
  assert not made
  for _ in range(60):
    assert rig.frame()
  assert made[0].larger and named(rig.view._world.scene, "van")
  from openpilot.starpilot.system.starport.drive_view import settings
  settings.write(rig.path, larger=False)
  rig.frame(1.1)
  assert made[0].closed and not made[1].larger
  rig.view.toggle()
  assert made[1].closed and len(made) == 2


# How it is drawn

def thing(number, kind, x, y, yaw=0.0, vx=0.0, lamp="", z=0.0, moving=False):
  return {"id": number, "kind": kind, "x": x, "y": y, "z": z, "yaw": yaw, "vx": vx, "vy": 0.0, "moving": moving, "lamp": lamp, "sure": 1.0}


def sense(lines=(), things=()):
  return {"lines": [list(line) for line in lines], "things": list(things)}


def test_seen_things_are_drawn_as_what_they_are():
  world = World()
  scene = drive(world, 2.0, speed=0.0, sense=sense(things=[
    thing(1, "pickup", 30.0, 3.6), thing(2, "bus", 40.0, -7.0, yaw=3.1), thing(3, "person", 12.0, -6.0), thing(4, "bicycle", 15.0, -5.0),
    thing(5, "light", 35.0, 0.5, lamp="red", z=5.0), thing(6, "light", 35.0, -9.0, lamp="green", z=4.0)]))
  for name in ("pickup", "bus", "person", "bicycle"):
    assert len(named(scene, name)) == 1
  over, = named(scene, "hanging_light")
  beside, = named(scene, "traffic_light")
  assert over.glow == (1.0, 0.0, 0.0, 0.0) and beside.glow == (0.0, 0.0, 0.0, 1.0)
  assert not [item for item in drive(world, 3.0, speed=0.0, sense=None).things if item.model != "own"]


def test_nothing_is_drawn_inside_something_else():
  from openpilot.starpilot.system.starport.drive_view.boxes import overlap
  assert overlap((0, 0, 0, 4, 2), (3.5, 0, 0, 4, 2)) and not overlap((0, 0, 0, 4, 2), (4.5, 0, 0, 4, 2))
  assert not overlap((0, 0, 0, 4, 2), (3.2, 0, math.pi / 2, 4, 2)) and overlap((0, 0, 0, 4, 2), (2.8, 0, math.pi / 2, 4, 2))
  things = [thing(1, "car", 20.0, 3.6), thing(2, "van", 22.0, 4.2), thing(3, "car", 0.0, 0.5), thing(4, "car", 33.0, 0.6)]
  scene = drive(World(), 2.0, speed=0.0, lead=(31.0, 0.0, 0.0, 0.0), sense=sense(things=things))
  assert len([item for item in scene.things if item.model in ("vehicle", "van") and item.fade > 0.1]) == 2


def test_a_correction_never_slides_or_spins_a_vehicle():
  world = World()
  drive(world, 1.0, speed=0.0, sense=sense(things=[thing(1, "car", 20.0, 3.6)]))
  before, = named(world.scene, "vehicle")
  after, = named(drive(world, 0.1, speed=0.0, sense=sense(things=[thing(1, "car", 22.0, 4.8, yaw=1.0)])), "vehicle")
  assert abs(after.y - before.y) < 0.05 and abs(after.yaw - before.yaw) < 0.04 and after.x > before.x


def test_things_move_on_between_reports():
  world = World()
  drive(world, 1.0, speed=10.0, sense=lambda step: sense(things=[thing(1, "car", 40.0 - 0.5 * step + 1.0, -7.0)]) if step % 5 == 0 else None, sense_age=0.1)
  car, = named(drive(world, 0.5, speed=10.0), "vehicle")
  assert car.x == pytest.approx(40 - 10 * 1.5 + 0.5, abs=0.8)


def test_the_followed_car_is_drawn_once_in_the_shape_that_was_seen():
  world = World()
  scene = drive(world, 2.5, lead=(30.0, 0.0, 13.0, 0.0), sense=sense(things=[thing(1, "truck", 34.5, 0.2, vx=13.0, moving=True)]))
  truck, = named(scene, "truck")
  assert truck.x == pytest.approx(30 + 8.3 / 2, abs=1.0) and not named(scene, "vehicle")


def test_a_seen_traffic_light_replaces_the_inferred_one():
  world = World()
  lights = sense(things=[thing(1, "light", 50.0, 0.0, lamp="red", z=5.0)])
  scene = drive(world, 2.0, speed=0.5, model=model(stop=40), sense=lights)
  assert world.signal is not None and not named(scene, "traffic_light") and len(named(scene, "hanging_light")) == 1


def test_parked_in_front_of_a_wall_or_a_car():
  door = (3.8, 0.0, 0.03, 0.0)
  scene = drive(World(), 3.0, lead=door, speed=0.0, parked=True, sense=sense())
  wall, = named(scene, "wall")
  assert wall.x == pytest.approx(3.8, abs=0.2) and not named(scene, "vehicle")
  scene = drive(World(), 3.0, lead=door, speed=0.0, parked=True, sense=sense(things=[thing(1, "car", 6.2, 0.1)]))
  assert len(named(scene, "vehicle")) == 1 and not named(scene, "wall")


def test_no_road_where_the_model_sees_none():
  yard = model(seen=(0.02, 0.1, 0.1, 0.02))
  yard.roadEdgeStds = [2.4, 2.2]
  scene = drive(World(), 6.0, model=yard, speed=0.5)
  assert scene.strips[ROW_ROAD, ..., 6].max() < 0.05 and scene.strips[ROW_LANES][..., 6].max() < 0.05
  assert drive(World(), 6.0, speed=0.5).strips[ROW_ROAD, ..., 6].max() > 0.9


def test_lines_are_drawn_as_painted_with_dashes_where_they_are():
  double = YELLOW | DOUBLE
  world = World()
  lines = lambda step: [(1, 0.0, double, 12.0, 0.0), (2, 0.0, BOTH, 9.0, 4.0 - 0.65 * step), (2, -3.6, 0, 12.0, 0.0)]  # noqa: E731
  scene = drive(world, 4.0, model=model(seen=(0.02, 0.95, 0.95, 0.1)), sense=lambda step: sense(lines(step)))
  strips = scene.strips[ROW_LANES]
  assert strips[1, 0, 0, 5] == PAINT + double and strips[2, 0, 0, 5] == PAINT + BOTH and strips[6, 0, 0, 5] == PAINT
  assert np.ptp(strips[1, 0, :, 1]) > 2 * np.ptp(strips[2, 0, :, 1])  # two lines need more room
  assert strips[6, 0, :, 1].mean() == pytest.approx(-5.4, abs=0.1) and strips[6, 0, 0, 6] > 0.9
  # The shader puts the middle of a dash at 2.25 in every 12.
  middle = 4.0 - 0.65 * 79
  along = np.interp(middle % 9.0, DISTANCE, strips[2, :, 0, 4])
  assert abs((along - 2.25 + 6) % 12 - 6) < 0.8
  behind = scene.strips[ROW_LANES_BEHIND]
  assert behind[2, 0, 0, 4] == pytest.approx(strips[2, 0, 0, 4], abs=0.01) and behind[1, 8, 0, 5] == PAINT + double
  # The road reaches past the further line, and paint that is no longer reported is unknown again.
  assert scene.strips[ROW_ROAD, 0, 1, 1] < -5.4
  assert drive(world, 6.0).strips[ROW_LANES][2, 0, 0, 5] < PAINT


@pytest.mark.parametrize(("left", "right", "kind"), [(YELLOW | DOUBLE | RIGHT_DASHED, YELLOW | DOUBLE | LEFT_DASHED, TURN),
                                                     (YELLOW | DOUBLE, YELLOW | DOUBLE, MEDIAN)])
def test_a_turn_lane_and_a_painted_median(left, right, kind):
  lines = [(0, 0.0, left, 12.0, 0.0), (1, 0.0, right, 12.0, 0.0), (2, 0.0, BOTH, 12.0, 0.0)]
  scene = drive(World(), 3.0, model=model(seen=(0.9, 0.95, 0.95, 0.9)), sense=sense(lines))
  row = scene.strips[ROW_MEDIAN]
  assert row[0, 0, 5] == kind and row[0, 0, 6] > 0.9 and row[0, 0, 1] == pytest.approx(5.4, abs=0.1) and row[0, 1, 1] == pytest.approx(1.8, abs=0.1)
  white = drive(World(), 3.0, sense=sense([(0, 0.0, 0, 12.0, 0.0), (1, 0.0, BOTH, 12.0, 0.0)]))
  assert white.strips[ROW_MEDIAN][..., 6].max() == 0


def test_a_lane_change_takes_the_paint_along():
  marks = Markings()
  marks.report([(1, 0.0, BOTH, 12.0, 0.0), (2, 0.0, 0, 12.0, 0.0)], 0.0)
  marks.renumber(1)
  assert marks.style[:4] == [None, None, BOTH, 0]


def test_unknown_paint_is_guessed_from_the_lines_beyond_it():
  assert Markings().kinds(np.array((0.9, 0.9, 0.9, 0.1)))[1] == DASHED


def test_the_reader_alone_never_loads_the_screen():
  code = """
import sys
import openpilot.starpilot.system.starport.drive_view.sense.worker
assert not any(name.endswith(("pyray", ".renderer", ".world")) or name.startswith("tinygrad") for name in sys.modules)
"""
  subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_constants_shared_with_the_reader():
  assert (paint.LEFT_DASHED, paint.RIGHT_DASHED, paint.DOUBLE, paint.YELLOW) == (LEFT_DASHED, RIGHT_DASHED, DOUBLE, YELLOW)
