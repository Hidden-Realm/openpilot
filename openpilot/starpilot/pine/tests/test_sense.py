"""The 3D view's camera reader: geometry, paint, things on the road, when it rests, and how its reports are drawn."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from openpilot.starpilot.pine import snap
from openpilot.starpilot.pine.lines import Markings
from openpilot.starpilot.pine.scene import (DASHED, DISTANCE, DOUBLE, LEFT_DASHED, MEDIAN, PAINT, RIGHT_DASHED, ROW_LANES,
                                                                  ROW_LANES_BEHIND, ROW_MEDIAN, ROW_ROAD, TURN, YELLOW)
from openpilot.starpilot.pine.seen import SeenThings
from openpilot.starpilot.pine.sense import client as client_module, paint
from openpilot.starpilot.pine.sense.client import CameraReader
from openpilot.starpilot.pine.sense.detector import ASSETS, Found, YoloCpu, layout, read_boxes, shrink
from openpilot.starpilot.pine.sense.paint import AHEAD, PaintReader, Picture
from openpilot.starpilot.pine.sense.faces import Faces, cut
from openpilot.starpilot.pine.sense.fit import BODIES, BRICK, SIZES, Outlines
from openpilot.starpilot.pine.sense.place import Level, _on_road, lit, place
from openpilot.starpilot.pine.sense.tracks import Sighting, Tracker, Window
from openpilot.starpilot.pine.sense.view_from import Camera
from openpilot.starpilot.pine.sense.throttle import HOT, REST, RESTS, Throttle
from openpilot.starpilot.pine.world import SCREEN_LATE, World
from openpilot.starpilot.pine.tests.test_view import Rig, drive, model, named

WIDTH, HEIGHT = 1344, 760
CAMERA = Camera.mounted(WIDTH, HEIGHT, 1141.5, (0.0, 0.02, -0.01), 1.22)
FISHEYE = Camera.mounted(WIDTH, HEIGHT, 425.25, (0.0, 0.02, -0.01), 1.22, fisheye=True)
BOTH = LEFT_DASHED | RIGHT_DASHED


# Geometry

def test_a_place_on_the_road_and_back():
  for x, y in ((8.0, 2.0), (30.0, -4.0), (70.0, 0.0)):
    u, v, ahead = CAMERA.project(x, y)
    assert CAMERA.on_ground(float(u), float(v)) == pytest.approx((x, y), rel=1e-6) and ahead > 0
  left, right = CAMERA.project(20.0, 2.0)[0], CAMERA.project(20.0, -2.0)[0]
  assert left < right and CAMERA.on_ground(WIDTH / 2, 0) is None


def test_the_wide_camera_is_a_fisheye():
  for x, y in ((3.0, 2.7), (0.6, -3.0), (25.0, 4.0)):
    u, v, _ = FISHEYE.project(x, y)
    assert FISHEYE.on_ground(float(u), float(v)) == pytest.approx((x, y), rel=1e-2, abs=0.02)
  # Its picture's edge looks nearly straight to the side.
  edge = FISHEYE.direction(WIDTH, HEIGHT / 2)
  assert 70 < abs(math.degrees(math.atan2(edge[1], edge[0]))) < 90


@pytest.mark.parametrize("x", [1.6, 3.95, 6.5, 12.0])
@pytest.mark.parametrize("side", [1, -1])
def test_a_car_next_to_us_is_placed_next_to_us(x, side):
  """3.95 is a car whose rear bumper is level with our front one. The windshield's frame and our hood hide a part of it."""
  seen = box("car", x, 3.6 * side, camera=FISHEYE)
  limit = float(FISHEYE.project(math.cos(math.radians(62)), side * math.sin(math.radians(62)), FISHEYE.up)[0])
  hood = float(FISHEYE.project(5.0, 0.0)[1])
  left, right = (max(seen.left, limit), seen.right) if side > 0 else (seen.left, min(seen.right, limit))
  found = Found("car", 0.8, left, seen.top, right, min(seen.bottom, hood))
  placed, = place([found], FISHEYE, *GRAY, (40, HEIGHT - 40), ahead, lane=lambda x, y: 3.6 * round(y / 3.6))
  assert (placed.x, placed.y) == pytest.approx((x, 3.6 * side), abs=0.45)


def test_a_road_that_falls_or_rises_does_not_move_the_cars():
  drop = lambda x: 1.22 + 0.0006 * x * x  # noqa: E731 - 1 m lower at 40 m
  low = box("car", 40.0, 3.5)
  down = 1141.5 * (drop(40.0) - 1.22) / 40.0
  low = Found("car", 0.8, low.left, low.top + down, low.right, low.bottom + down)
  assert place([low], CAMERA, *GRAY, (0, HEIGHT), ahead, depth=drop)[0].x == pytest.approx(40, abs=1.5)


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


@pytest.mark.parametrize("light", [(0.0, 0.0, 1.0), (7.0, -5.0, 0.42), (-9.0, 6.0, 0.42)])  # day, dusk, street lamps
def test_colors_are_told_in_any_light(light, monkeypatch):
  blue, red, bright = light

  def lit_road(travel, lines, plain=road):
    picture = plain(travel, lines)
    y = 16 + (picture.y.astype(float) - 16) * bright
    share = (y[::2, ::2, None] - 16) / 79.0
    uv = 128 + (picture.uv.astype(float) - 128) * bright + np.array((blue, red)) * share
    return Picture(y.astype(np.uint8), np.clip(np.round(uv), 0, 255).astype(np.uint8), CAMERA)
  monkeypatch.setitem(globals(), "road", lit_road)
  seen = read([(1.8, True, None), (-1.8, False, None), (-5.4, False, (12.2, 3.0, 4.0))])
  styles = {number: style for (number, offset), (style, _, _) in seen.items() if offset == 0}
  assert styles[1] == YELLOW and styles[2] == 0 and styles[3] == BOTH


def test_a_crosswalk_is_no_lane_line():
  bars = [(1.8, True, None), (-1.8, False, None)]

  def crossing(travel, lines, plain=road):
    picture = plain(travel, lines)
    on = _down & ((GROUND_X + travel) % 30 < 4) & (GROUND_Y % 1.2 < 0.62)
    y = picture.y.copy()
    y[on] = 205
    return Picture(y, picture.uv, CAMERA)
  reader = PaintReader()
  places = np.repeat(np.array([[5.4], [1.8], [-1.8], [-5.4]]), len(AHEAD), axis=1)
  for travel in np.arange(0.0, 50.0, 2.5):
    reader.update(crossing(travel, bars), places, (0.05, 0.95, 0.95, 0.05), np.repeat([[9.0], [-9.0]], len(AHEAD), axis=1), (0.3, 0.3), dt=0.2)
    reader.move(2.5)
  assert {number: style for number, offset, style, _, _ in reader.result() if not offset} == {1: YELLOW, 2: 0}


def test_lines_are_read_where_the_road_is_not_flat():
  """On a crest the lines two lanes away are meters from where they would be on flat ground."""
  camera, bend = CAMERA, 0.0007
  heights = -bend * AHEAD ** 2
  flat = road(0.0, [])
  y = flat.y.copy()
  far = np.arange(5.0, 47.0, 0.05)
  for left in (5.4, 1.8, -1.8):
    for across in np.arange(-0.06, 0.061, 0.01):
      u, v, _ = camera.project(far, left + across, -bend * far ** 2)
      inside = (u > 0) & (u < WIDTH) & (v > 0) & (v < HEIGHT)
      y[v[inside].astype(int), u[inside].astype(int)] = 200
  places = np.repeat(np.array([[5.4], [1.8], [-1.8], [-5.4]]), len(AHEAD), axis=1)

  def styles(rise):
    reader = PaintReader()
    for _ in range(20):
      reader.update(Picture(y, flat.uv, camera), places, (0.9, 0.9, 0.9, 0.05), np.repeat([[9.0], [-9.0]], len(AHEAD), axis=1), (0.3, 0.3), dt=0.2, rise=rise)
      reader.move(2.5)
    return {number: style for number, offset, style, _, _ in reader.result() if not offset}
  assert styles(heights) == {0: 0, 1: 0, 2: 0} and styles(None) != styles(heights)


def test_an_unpainted_road_has_no_line_styles():
  assert all(style is None for style, _, _ in read([]).values())


# Things on the road

def box(kind, x, y, turned=0.0, camera=CAMERA):
  """What a perfect detector returns for something standing at ``x``, ``y``: the outline of its real shape."""
  from openpilot.starpilot.pine.sense.fit import BODIES, BRICK, outlines
  one = np.ones(1)
  left, top, right, bottom = outlines(camera, x * one, y * one, one, turned * one, np.array([SIZES[kind]]), BODIES.get(kind, BRICK)[None], 0.0)[0]
  return Found({"pickup": "truck", "van": "bus"}.get(kind, kind), 0.8, max(left, 0.0), max(top, 0.0), min(right, WIDTH), min(bottom, HEIGHT))


GRAY = np.full((HEIGHT, WIDTH), 90, np.uint8), np.full((HEIGHT // 2, WIDTH // 2, 2), 128, np.uint8)


def ahead(x, y):
  """A straight road; which way its traffic goes is not known."""
  return 0.0, 0


def divided(x, y):
  return 0.0, -1 if y > 2 else 1


def looks_like(*turns):
  """What the network that reads directions says when it is sure: one direction, counted from the line of sight, for every vehicle."""
  def faces(y, uv, boxes):
    kinds = dict.fromkeys(("car", "pickup", "van", "truck", "bus"), -3.0) | {"car": -0.1}
    return [(np.array([-0.05 if k in turns else -4.0 for k in range(8)]), kinds) for _ in boxes]
  return faces


def follow(things, seconds=3.0, speed=10.0, way=ahead, faces=None):
  """``things``: (kind, x, y, own speed, turned) followed for a while at five looks a second."""
  tracker, dt = Tracker(), 0.2
  view = Window(CAMERA, 0, HEIGHT, 0.0)
  for step in range(round(seconds / dt)):
    now = [(kind, x + (own - speed) * step * dt, y, turned) for kind, x, y, own, turned in things]
    seen = place([box(kind, x, y, turned) for kind, x, y, turned in now if x > 7], CAMERA, *GRAY, (0, HEIGHT), way, faces=faces)
    tracker.move(speed, 0.0, dt if step else 0.0)
    tracker.update(seen, lambda x, y: x > 5, dt, view)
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
    seen, = place([box(kind, x, y, turned)], CAMERA, *GRAY, (0, HEIGHT), ahead)
    assert (seen.x, seen.y) == pytest.approx((x, y), abs=0.02 * x + 0.3)
    assert seen.kind == kind and seen.looks.argmax() % 4 == (2 if turned else 0)


def test_a_row_of_parked_cars_never_overlaps_and_hidden_sides_do_not_mislead():
  from openpilot.starpilot.pine.boxes import overlap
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
    seen, = place([box("car", x, 3.5, camera=tilted)], CAMERA, *GRAY, (0, HEIGHT), ahead, None, level)
  assert seen.x == pytest.approx(x, rel=0.06)


@pytest.mark.parametrize("camera", [CAMERA, FISHEYE])
def test_an_outlines_slopes_are_how_it_really_moves(camera):
  kinds, yaw = ["car", "truck", "bus"], np.array([0.1, math.pi / 2, -0.7])
  shape = Outlines(camera, yaw, np.array([SIZES[kind] for kind in kinds]), np.stack([BODIES.get(kind, BRICK) for kind in kinds]), 3.0)
  at = np.array([12.0, 30.0, 45.0]), np.array([3.0, -6.0, 1.0]), np.array([1.0, 1.05, 0.9])
  here, slopes = shape.slopes(*at)
  np.testing.assert_allclose(here, shape(*at))
  for number in range(3):
    moved = [value + 1e-5 * (index == number) for index, value in enumerate(at)]
    np.testing.assert_allclose((shape(*moved) - here) / 1e-5, slopes[..., number], rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("width, height", [(1344, 760), (1928, 1208), (1164, 874)])
def test_a_picture_is_the_same_shrunk_in_two_steps(width, height):
  rows, columns = np.mgrid[:height, :width]
  y = (128 + 60 * np.sin(columns / 40) * np.cos(rows / 30)).astype(np.uint8)
  uv = np.stack((y[::2, ::2], 255 - y[::2, ::2]), axis=-1)
  shape = (256, 640)
  parts = layout(width, height, (width / 2, height / 2), shape, True)
  small = shrink(y, uv, parts, shape).astype(float).mean(axis=2)
  for part in parts:
    (left, top, wide, tall), (_, at, across, down) = part.source, part.target
    wanted = 128 + 60 * np.sin((left + (np.arange(across) + 0.5) * wide / across) / 40) * np.cos((top + (np.arange(down)[:, None] + 0.5) * tall / down) / 30)
    gray = small[at:at + down]
    assert np.corrcoef(gray.ravel(), wanted.ravel())[0, 1] > 0.97


def test_a_very_sure_first_look_is_enough_and_a_lost_vehicle_is_let_go_before_its_place_is_a_guess():
  tracker = Tracker()

  def look(sure, dt=0.2):
    tracker.move(10.0, 0.0, dt)
    seen = [Sighting("car", sure, 30.0, 3.6, 0.0, 1.0, 0.3, looks=np.array([0.0] + [-4.0] * 7), way=(0.0, 1))] if sure else []
    tracker.update(seen, lambda x, y: True, dt)
    return tracker.result()
  assert not look(0.5)
  tracker = Tracker()
  assert look(0.9)
  for _ in range(6):
    assert look(0.9)
  shown = [bool(look(0.0)) for _ in range(6)]
  assert shown[0] and not any(shown[3:])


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
  tracker.update([Sighting("car", 0.9, 20.0, 3.0, 0.0, 1.0, 0.3)], lambda x, y: True)
  assert not tracker.result()


def test_oncoming_traffic_on_a_highway_is_shown_at_the_second_look():
  # Both at 30 m/s: from 90 m away it is beside us in a second and a half.
  tracker, now = follow([("car", 90.0, 9.0, -30.0, 0.0)], seconds=0.4, speed=30.0, way=divided)
  car, = tracker.result()
  assert car["moving"] and abs(car["yaw"]) > 3.0 and car["vx"] < -15 and car["x"] == pytest.approx(now[0][1], rel=0.12)
  # Where nothing tells the side, seeing its front does.
  tracker, _ = follow([("car", 90.0, 9.0, -30.0, 0.0)], seconds=0.4, speed=30.0, faces=looks_like(4))
  assert abs(tracker.result()[0]["yaw"]) > 3.0
  # The same place and our way: nothing is made up about its speed.
  tracker, _ = follow([("car", 60.0, 9.0, 30.0, 0.0)], seconds=0.4, speed=30.0, faces=looks_like(0))
  assert all(abs(car["yaw"]) < 0.1 for car in tracker.result())


@pytest.mark.parametrize(("side", "yaw"), [(0, 0.0), (2, math.pi / 2), (4, math.pi), (6, -math.pi / 2), (1, math.pi / 4), (5, -3 * math.pi / 4)])
def test_a_standing_car_faces_the_way_it_looks(side, yaw):
  tracker, _ = follow([("car", 40.0, 0.5, 0.0, yaw)], seconds=1.2, speed=4.0, faces=looks_like(side))
  car, = tracker.result()
  assert abs((car["yaw"] - yaw + math.pi) % (2 * math.pi) - math.pi) < 0.3


def carry(tracker, seconds, speed, monitor=(False, False)):
  for _ in range(round(seconds / 0.2)):
    tracker.move(speed, 0.0, 0.2, monitor)
    tracker.update([], lambda x, y: x > 5, 0.2, Window(CAMERA, 0, HEIGHT, 0.0))


def test_a_car_beside_us_stays_while_no_camera_sees_it_and_is_the_same_when_it_is_back():
  tracker, now = follow([("car", 9.5, 3.6, 19.0, 0.0)], speed=20.0)  # we overtake it slowly
  before, = tracker.result()
  carry(tracker, 4.0, 20.0)
  beside, = tracker.result()
  assert beside["id"] == before["id"] and -6 < beside["x"] < 8 and beside["moving"]
  # We slow down and it comes back into view, a little elsewhere than expected.
  for step in range(3):
    tracker.move(18.0, 0.0, 0.2)
    seen = place([box("car", 10.0 + 0.4 * step, 3.6)], CAMERA, *GRAY, (0, HEIGHT), ahead)
    tracker.update(seen, lambda x, y: x > 5, 0.2, Window(CAMERA, 0, HEIGHT, 0.0))
  back, = tracker.result()
  assert back["id"] == before["id"] and back["x"] == pytest.approx(10.8, abs=1.0)


def test_a_car_first_seen_beside_us_moves_with_the_traffic():
  tracker, _ = follow([("car", 12.0, 3.6, 21.0, 0.0)], seconds=0.4, speed=20.0, way=lambda x, y: (0.0, 1))
  car, = tracker.result()
  assert car["moving"] and car["vx"] == pytest.approx(20, abs=4)


def test_the_cars_own_blind_spot_monitor_is_believed():
  def beside(monitor):
    tracker, _ = follow([("car", 9.5, 3.6, 18.4, 0.0)], speed=20.0)
    tracker.move(20.0, 0.0, 0.01, (False, True))  # it has one: something was on the right once
    carry(tracker, 6.0, 20.0, monitor)
    return tracker.result()
  assert beside((True, False)) and not beside((False, False))


def test_a_car_too_small_for_one_camera_is_not_forgotten_because_of_it():
  wide = Camera.mounted(WIDTH, HEIGHT, 425.0, (0.0, 0.02, -0.01), 1.22)
  tracker = Tracker()
  for look in range(14):
    x = 55.0 - look * 0.4
    if look:
      tracker.move(10.0, 0.0, 0.25)
    if look % 2:
      tracker.update([], lambda x, y: x > 5, 0.25, Window(wide, 0, HEIGHT, 0.0, grain=2.1))
    else:
      tracker.update(place([box("car", x, -3.0)], CAMERA, *GRAY, (0, HEIGHT), ahead), lambda x, y: x > 5, 0.25, Window(CAMERA, 0, HEIGHT, 0.0, grain=2.1))
  assert len({track.id for track in tracker.tracks}) == 1 and tracker.tracks[0].hits == 7
  # Where it is large enough and still not found, it is gone.
  for _ in range(5):
    tracker.move(10.0, 0.0, 0.25)
    tracker.update([], lambda x, y: x > 5, 0.25, Window(CAMERA, 0, HEIGHT, 0.0, grain=2.1))
  assert not tracker.tracks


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
  detector = YoloCpu()
  found, looked = detector.answer(detector.prepare(*GRAY, (WIDTH / 2, HEIGHT / 2), twice=True))
  assert found == [] and 0 <= looked.rows[0] < looked.rows[1] <= HEIGHT and looked.strip[4] == pytest.approx(looked.grain / 2)


def test_the_network_for_directions_runs_and_leaves_out_what_is_too_small():
  boxes = np.array([(600.0, 300.0, 700.0, 380.0), (10.0, 300.0, 20.0, 380.0), (-40.0, 500.0, 300.0, 790.0)])  # the last one is half outside
  found = Faces()(*GRAY, boxes)
  assert found[1] is None
  for sides, kinds in (found[0], found[2]):
    assert sides.shape == (8,) and np.exp(sides).sum() == pytest.approx(1) and set(kinds) == {"car", "pickup", "van", "truck", "bus"}
    assert all(share <= 0.01 for share in kinds.values())
  assert (ASSETS / "faces.onnx").stat().st_size < 1_000_000
  y = np.arange(100, dtype=np.uint8).reshape(1, 100).repeat(100, axis=0)
  picture = cut(y, np.full((50, 50, 2), 128, np.uint8), (40.0, 40.0, 60.0, 60.0))
  light = picture[32, [2, 61], 1] / 1.164 + 16  # video black is 16
  assert picture.shape == (64, 64, 3) and light == pytest.approx([39, 61], abs=1.5)  # what was there, and not mirrored


def test_a_side_that_is_seen_is_a_direction_on_the_road():
  seen = np.full(8, -4.0)
  seen[0] = 0.0  # its back
  assert _on_road(seen, 0.0).argmax() == 0  # straight ahead of us it drives our way
  assert _on_road(seen, math.pi).argmax() == 4  # the road comes toward us there, so against it
  seen[:] = -4.0
  seen[7] = 0.0  # its back and its right side: usual for a car beside us on the left, 45 degrees off the line of sight
  assert _on_road(seen, -math.pi / 4).argmax() == 0


def test_the_strip_around_the_horizon_says_the_same_as_the_whole_picture_but_better():
  parts = layout(WIDTH, HEIGHT, (WIDTH / 2, HEIGHT / 2), (256, 640), True)
  cells = np.zeros((4, 2), np.float32), np.ones((4, 1), np.float32)

  def answer(rows):
    output = np.zeros((4, 85), np.float32)
    for row, (left, top, right, bottom, part, sure) in zip(output, rows, strict=False):
      (x, y, wide, tall), (_, at, columns, lines) = part.source, part.target
      a, b = np.array(((left - x) * columns / wide, (top - y) * lines / tall + at)), np.array(((right - x) * columns / wide, (bottom - y) * lines / tall + at))
      row[:2], row[2:4], row[4], row[5 + 2] = (a + b) / 2, np.log(b - a), 1.0, sure
    return read_boxes(output, cells, parts, 0.3)
  whole, strip = parts
  far = 700.0, 375.0, 722.0, 392.0
  one, = answer([(*far, strip, 0.7), (far[0] - 3, far[1] - 2, far[2] + 1, far[3] + 3, whole, 0.8)])
  assert (one.left, one.top, one.right, one.bottom) == pytest.approx(far, abs=0.01)
  # Something larger than the strip is cut off by it: only the whole picture counts.
  near = 640.0, 330.0, 760.0, 440.0
  one, = answer([(*near, whole, 0.6), (640.0, strip.source[1], 760.0, strip.source[1] + strip.source[3], strip, 0.9)])
  assert (one.top, one.bottom) == pytest.approx((330, 440), abs=0.01)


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
  assert notes == ["pine: resting"]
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
  rig, made = Rig(tmp_path, shown=True, cameras=True, larger=True, map=False), []

  class Reader:
    def __init__(self, cameras, larger, roads):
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
  from openpilot.starpilot.pine import settings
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
  from openpilot.starpilot.pine.boxes import overlap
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
  assert abs(after.y - before.y) < 0.05 and abs(after.yaw - before.yaw) < 0.04 and after.x == pytest.approx(before.x)


def test_things_move_on_between_reports():
  world = World()
  drive(world, 1.0, speed=10.0, sense=lambda step: sense(things=[thing(1, "car", 40.0 - 0.5 * step + 1.0, -7.0)]) if step % 5 == 0 else None, sense_age=0.1)
  car, = named(drive(world, 0.5, speed=10.0), "vehicle")
  assert car.x == pytest.approx(40 - 10 * (1.5 + SCREEN_LATE) + 0.5, abs=0.8)  # where it is once the picture is on the screen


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
  along = np.interp((middle - 13.0 * SCREEN_LATE) % 9.0, DISTANCE, strips[2, :, 0, 4])
  assert abs((along - 2.25 + 6) % 12 - 6) < 0.8
  behind = scene.strips[ROW_LANES_BEHIND]
  assert behind[2, 0, 0, 4] == pytest.approx(strips[2, 0, 0, 4], abs=0.01) and behind[1, 8, 0, 5] == PAINT + double
  # The road reaches past the further line, and paint that is no longer reported is unknown again.
  assert scene.strips[ROW_ROAD, 0, 1, 1] < -5.4
  assert drive(world, 6.0).strips[ROW_LANES][2, 0, 0, 5] < PAINT


def test_a_lane_is_never_a_median():
  world = World()
  # Our own lane, and one that somebody drives in; and two single yellow lines say nothing.
  wrong = [(1, 0.0, YELLOW | DOUBLE, 12.0, 0.0), (2, 0.0, YELLOW | DOUBLE, 12.0, 0.0)]
  assert drive(world, 3.0, model=model(seen=(0.1, 0.95, 0.95, 0.1)), sense=sense(wrong)).strips[ROW_MEDIAN][..., 6].max() < 0.05
  single = [(0, 0.0, YELLOW, 12.0, 0.0), (1, 0.0, YELLOW, 12.0, 0.0)]
  assert drive(World(), 3.0, model=model(seen=(0.9, 0.95, 0.95, 0.9)), sense=sense(single)).strips[ROW_MEDIAN][..., 6].max() < 0.05
  busy = [(0, 0.0, YELLOW | DOUBLE, 12.0, 0.0), (1, 0.0, YELLOW | DOUBLE, 12.0, 0.0)]
  car = thing(1, "car", 12.0, 3.6, vx=13.0, moving=True)
  assert drive(World(), 3.0, model=model(seen=(0.9, 0.95, 0.95, 0.9)), sense=sense(busy, [car])).strips[ROW_MEDIAN][..., 6].max() < 0.05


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
import openpilot.starpilot.pine.sense.worker
assert not any(name.endswith(("pyray", ".renderer", ".world")) or name.startswith("tinygrad") for name in sys.modules)
"""
  subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_constants_shared_with_the_reader():
  assert (paint.LEFT_DASHED, paint.RIGHT_DASHED, paint.DOUBLE, paint.YELLOW) == (LEFT_DASHED, RIGHT_DASHED, DOUBLE, YELLOW)


@pytest.mark.parametrize("yellow, stays", [(0.8, True), (-0.8, False)])
def test_two_yellow_lines_stay_two_where_the_gap_between_them_is_not_seen(yellow, stays):
  across = paint.ACROSS
  two = np.tile(60 + 80.0 * ((abs(across - 0.12) < 0.06) | (abs(across + 0.12) < 0.06)), (8, 1))
  one = np.tile(60 + 80.0 * (abs(across) < 0.18), (8, 1))
  line = paint.Line(yellow=yellow, style=0)
  for _ in range(40):
    paint.PaintReader._pair(line, two, 0.0)
  assert paint.PaintReader._is_double(line)
  line.style |= paint.DOUBLE
  for _ in range(30):  # six seconds
    paint.PaintReader._pair(line, one, 0.0)
  assert paint.PaintReader._is_double(line) == stays
  line = paint.Line(yellow=0.8, style=paint.YELLOW)
  for _ in range(200):
    paint.PaintReader._pair(line, one, 0.0)
  assert line.double == 0.0


def our_road(lines=(5.4, 1.8, -1.8), yellow=1.8, edges=(5.8, -2.2)):
  def straight(value):
    return np.full(len(DISTANCE), value, np.float64)
  return snap.Road([straight(line) for line in lines], None if yellow is None else straight(yellow), straight(edges[0]), straight(edges[1]), (True, True),
                   lambda x: 0.0, DISTANCE, 100.0)


def test_traffic_is_drawn_in_its_lane_and_on_its_side_unless_it_is_surely_elsewhere():
  def fit(y, yaw=math.pi, x=30.0, moving=True, was=None, **road):
    return snap.on_road(our_road(**road), x, y, yaw, moving, 0.93, was)
  for y in (2.1, 3.0, 3.6, 4.4):  # anywhere about the lane beyond the yellow line, on that line too
    place = fit(y, yaw=math.pi - 0.2)
    assert abs(place.y - 3.6) <= 0.3 and abs(place.yaw) == pytest.approx(math.pi) and place.lane == pytest.approx(3.6)
  assert fit(0.5).y == 0.5 and fit(1.4, x=8.0).y == 1.4  # in our way: drawn where it is
  assert abs(fit(1.2, yaw=0.1).y) <= 0.3 and fit(1.2, yaw=0.1).yaw == 0.0  # one that goes our way is on our side
  assert fit(3.0, yaw=math.pi / 2) is None and fit(12.0) is None  # crossing, and beside the road
  middle = {"yellow": None, "yaw": 0.0}
  assert fit(1.9, was=0.0, **middle).lane == 0.0 and fit(1.9, was=3.6, **middle).lane == 3.6 and fit(3.0, was=0.0, **middle).lane == 3.6


def test_a_parked_car_stands_along_its_road_and_out_of_our_lane():
  road = our_road(lines=(1.8, -1.8), yellow=None, edges=(4.3, -4.3))
  place = snap.on_road(road, 15.0, -2.2, 0.25, False, 0.93, None)
  assert place.yaw == 0.0 and place.y == pytest.approx(-1.8 - 0.93 - snap.CLEAR)
  assert snap.on_road(road, 15.0, -3.2, 0.0, False, 0.93, None).y == -3.2


def test_a_car_on_a_side_street_or_a_driveway_stands_the_way_it_runs():
  way = np.array(((0.0, 1.0), (math.cos(0.5), -math.sin(0.5))))  # a street to the left of us and a driveway to the right
  streets = snap.Streets(np.array(((40.0, 6.0), (20.0, -8.0))), way, np.array((60.0, 15.0)), np.array((3.6, 1.6)), np.array((False, False)))
  coming = streets.fit(38.9, 25.0, -math.pi / 2 + 0.3, True, 0.93)  # toward our road: in its right-hand lane, which is ours to the left
  assert coming.yaw == pytest.approx(-math.pi / 2) and coming.x == pytest.approx(38.2) and coming.y == 25.0
  going = streets.fit(40.4, 25.0, math.pi / 2, True, 0.93)
  assert going.x == pytest.approx(41.8) and going.yaw == pytest.approx(math.pi / 2)
  x, y = 20 + 8 * math.cos(0.5), -8 - 8 * math.sin(0.5)
  parked = streets.fit(x + 0.5, y, -0.2, False, 0.93)
  assert parked.yaw == pytest.approx(-0.5) and math.hypot(parked.x - x, parked.y - y) < 0.5
  assert streets.fit(60.0, -20.0, 0.0, False, 0.93) is None


def test_a_standing_car_does_not_slide_and_comes_back_elsewhere_when_it_was_wrong():
  seen, car = SeenThings(), {"id": 1, "kind": "car", "x": 30.0, "y": 8.0, "yaw": 0.0, "z": 0.0, "vx": 0.0, "vy": 0.0, "lamp": "", "moving": False}
  for step in range(40):  # each picture places it a little differently, and we stand as well
    seen.report([car | {"x": 30.0 + (-1) ** step, "y": 8.0 + 0.5 * (-1) ** step, "yaw": 0.1 * (-1) ** step}], 0.0, 0.0, 0.0)
    seen.advance(0.0, 0.0, 0.05)
  there = seen.known[1]
  assert there.fade > 0.95 and abs(there.x - 31.0) < 1e-6 and abs(there.y - 8.5) < 1e-6
  shown = []
  for _ in range(40):
    seen.report([car | {"x": 38.0}], 0.0, 0.0, 0.0)
    seen.advance(0.0, 0.0, 0.05)
    shown.append((there.x, there.fade))
  assert shown[-1][0] == pytest.approx(38.0) and shown[-1][1] > 0.95
  assert all(fade < 0.06 for (x, _), (after, fade) in zip(shown, shown[1:], strict=False) if abs(after - x) > 0.1)


def test_a_doubtful_vehicle_is_left_out_but_not_a_doubtful_person():
  from openpilot.starpilot.pine.sense.detector import anchors
  shape = (256, 640)
  parts, grid = layout(1928, 1208, (964, 604), shape, False), anchors(shape)
  output = np.zeros((len(grid[0]), 12), np.float32)
  for cell, column, sure in ((500, 0, 0.35), (900, 2, 0.35), (1300, 2, 0.6), (1700, 6, 0.35)):
    output[cell, 2:5], output[cell, 5 + column] = (1.0, 1.0, 1.0), sure
  assert sorted(found.kind for found in read_boxes(output, grid, parts, 0.30, 0.42)) == ["car", "light", "person"]
  assert len(read_boxes(output, grid, parts, 0.30)) == 4


def test_a_report_with_a_broken_number_loses_that_thing_only():
  good = {"id": 1, "kind": "car", "x": 20.0, "y": 3.0, "yaw": 0.0, "z": 0.0, "vx": 5.0, "vy": 0.0, "lamp": "", "moving": True}
  things = [good] + [good | {"id": 2 + index, key: value} for index, (key, value) in enumerate(
    (key, value) for key in ("x", "y", "yaw", "z", "vx", "vy") for value in (math.nan, math.inf, -1e9))]
  seen = SeenThings()
  seen.report(things, 0.1, 10.0, 0.0)
  assert list(seen.known) == [1]


def test_a_yellow_line_beyond_white_ones_is_solid():
  for own, dashed in ((BOTH, False), (BOTH | YELLOW, True)):
    marks = Markings()
    marks.report([(1, 0.0, own, 12.2, 0.0), (1, 3.6, BOTH | YELLOW, 12.2, 0.0)], 0.0)
    assert bool(marks.style[4] & BOTH) == dashed and marks.style[4] & YELLOW


def test_dashes_that_run_into_each_other_are_still_dashes():
  places = np.arange(128) * paint.STEP
  smeared = np.where(places % 15.0 < 11.0, 1.0, 0.15)  # three quarters painted, as seen at speed
  seen = np.ones(128, np.float32)
  assert paint.pattern(smeared, seen)[0] == "dashed"
  noise = np.random.default_rng(3)
  for _ in range(50):  # worn, but without any rhythm
    worn = np.repeat(noise.random(32) < 0.76, 4).astype(float)
    if worn.mean() > 0.70:
      assert paint.pattern(worn, seen)[0] == "solid"


def test_a_line_does_not_change_its_style_for_a_moment():
  reader, line = PaintReader(), paint.Line()
  def drive_on(meters, dashed):
    for _ in range(round(meters / 2)):
      reader.move(2.0)
      line.tape.move_to(int(np.floor((reader.travel - 50.0) / paint.STEP)))
      line.tape.seen[:] = 1.0
      line.tape.paint[:] = ((line.tape.start + np.arange(paint.TAPE)) * paint.STEP % 12.0 < 4.0 if dashed else np.ones(paint.TAPE, bool))[:, None]
      reader._judge(line)
  drive_on(10, True)
  assert line.style == BOTH
  drive_on(paint.LASTS - 2, False)
  assert line.style == BOTH
  drive_on(6, True)
  drive_on(paint.LASTS - 2, False)
  assert line.style == BOTH
  drive_on(6, False)
  assert line.style == 0


@pytest.mark.parametrize("x, y, speed, followed, shown", [(25.0, 0.8, 25.0, 80.0, False), (25.0, 3.4, 25.0, 80.0, True), (70.0, 0.8, 25.0, 80.0, True),
                                                          (25.0, 0.8, 4.0, 80.0, True), (25.0, 0.8, 25.0, None, True)])
def test_nothing_stands_between_us_and_the_car_the_driving_model_follows(x, y, speed, followed, shown):
  world = World()
  car = {"id": 7, "kind": "car", "x": x, "y": y, "yaw": 0.0, "z": 0.0, "vx": speed, "vy": 0.0, "lamp": "", "moving": True}
  for _ in range(40):
    world.update(0.05, speed=speed, model=model(), lead=None if followed is None else (followed, 0.0, speed, 0.0),
                 sense={"lines": [], "things": [car]}, sense_age=0.1)
  assert (world.seen.known[7].fade > 0.5) == shown
