"""Where a way ends: walls measured from the moving picture, and a road that does not go through them."""
import math

import cv2
import numpy as np
import pytest

from openpilot.starpilot.pine.scene import DISTANCE, ROW_LANES, ROW_ROAD
from openpilot.starpilot.pine.sense.solid import AXLE, Solid, rays, straight
from openpilot.starpilot.pine.sense.view_from import Camera
from openpilot.starpilot.pine.tests.test_sense import sense, thing
from openpilot.starpilot.pine.tests.test_view import drive, model, named
from openpilot.starpilot.pine.world import World

WIDE, TALL, UP = 672, 380, 1.22
CAMERA = Camera.mounted(WIDE, TALL, 283.5, (0.0, 0.0, 0.0), UP, fisheye=True)
TOWARD = rays(CAMERA, np.stack([axis.ravel() for axis in np.meshgrid(np.arange(WIDE), np.arange(TALL))], axis=1).astype(float))


def concrete(seed):
  rng, found = np.random.default_rng(seed), np.zeros((512, 512))
  for size, strong in ((8, 12), (32, 8), (128, 8), (512, 5)):
    found += strong * cv2.resize(rng.normal(size=(size, size)), (512, 512), interpolation=cv2.INTER_CUBIC)
  return found


CONCRETE = [concrete(seed) for seed in range(3)]


def garage(x, y, heading, walls, rng):
  """What the wide camera sees at a place between ``walls``, each from and to, 2.4 m high."""
  c, s = math.cos(heading), math.sin(heading)
  ahead, left, up = c * TOWARD[:, 0] - s * TOWARD[:, 1], s * TOWARD[:, 0] + c * TOWARD[:, 1], TOWARD[:, 2]
  reach, shade = np.full(len(up), 70.0), np.full(len(up), 90.0)
  floor = up < -UP / 70
  reach[floor] = -UP / up[floor]
  at = (((x + reach * ahead) * 70).astype(int) % 512, ((y + reach * left) * 70).astype(int) % 512)
  shade[floor] = (95 + CONCRETE[0][at])[floor]
  for number, (x0, y0, x1, y1) in enumerate(walls):
    way_x, way_y = x1 - x0, y1 - y0
    across = ahead * way_y - left * way_x
    across = np.where(abs(across) < 1e-9, 1e-9, across)
    far, along = ((x0 - x) * way_y - (y0 - y) * way_x) / across, ((x0 - x) * left - (y0 - y) * ahead) / across
    high = UP + far * up
    hit = (far > 0) & (far < reach) & (along >= 0) & (along <= 1) & (high > 0) & (high < 2.4)
    reach[hit] = far[hit]
    shade[hit] = 110 + CONCRETE[1 + number % 2][(along[hit] * math.hypot(way_x, way_y) * 70).astype(int) % 512, (high[hit] * 70).astype(int) % 512]
  return np.clip(shade + rng.normal(0, 2.5, len(shade)), 0, 255).reshape(TALL, WIDE).astype(np.uint8)


def corner(walls, straight_on=14.0, radius=7.0, speed=3.0):
  """Along x, then a turn to the left; the wheel speeds and the turn are measured a little wrong, and the camera nods."""
  rng, solid = np.random.default_rng(4), Solid()
  x = y = heading = 0.0
  for step in range(int((straight_on + radius * math.pi / 2) / speed * 10)):
    turn = speed / radius if step * speed * 0.1 > straight_on else 0.0
    solid.move(speed * 1.01, turn + rng.normal(0, 0.004), 0.1)
    for _ in range(10):
      x, y, heading = x + math.cos(heading) * speed * 0.01, y + math.sin(heading) * speed * 0.01, heading + turn * 0.01
    solid.look(garage(x + AXLE * math.cos(heading), y + AXLE * math.sin(heading), heading, walls, rng), CAMERA)
    c, s = math.cos(heading), math.sin(heading)
    here = x + AXLE * c, y + AXLE * s
    yield here, [(here[0] + c * a - s * b, here[1] + s * a + c * b, here[0] + c * p - s * q, here[1] + s * p + c * q) for a, b, p, q in solid.report()]


def test_walls_of_a_garage_are_found_where_they_are_before_the_corner():
  walls = [(-10, -5.0, 26, -5.0), (26, -5.0, 26, 30), (-10, 5.0, 14, 5.0)]
  before = after = None
  for here, found in corner(walls):
    before = found if here[0] < 14 else before
    after = found
  for found in (before, after):
    # The one across our way, though the car still drives straight at it.
    ahead = [piece for piece in found if abs(piece[0] - 26) < 1.2 and abs(piece[2] - 26) < 1.2 and abs(piece[1] - piece[3]) > 4]
    assert ahead, found
    # And nothing in the room between them.
    for x0, y0, x1, y1 in found:
      middle = (x0 + x1) / 2, (y0 + y1) / 2
      assert abs(middle[0] - 26) < 1.5 or abs(abs(middle[1]) - 5.0) < 1.2, found


def test_an_empty_yard_has_no_walls():
  assert not any(found for _, found in corner([(60, -40, 60, 40)], straight_on=6.0))


def test_a_known_vehicle_is_no_wall_and_a_rest_forgets_only_the_points():
  rng, solid = np.random.default_rng(1), Solid()
  block = [(12, -1.5, 12, 1.5)]
  for step in range(14):
    solid.move(3.0, 0.0, 0.1)
    left, top, _ = CAMERA.project(12 - 0.3 * (step + 1), 1.8, 2.7)
    right, bottom, _ = CAMERA.project(12 - 0.3 * (step + 1), -1.8, -0.2)
    solid.look(garage(0.3 * (step + 1), 0.0, 0.0, block, rng), CAMERA, [(float(left), float(top), float(right), float(bottom))])
  assert not solid.report()
  solid.cells = {}
  solid.cells[3, 3] = [5.0, solid.clock, 1.7, 1.7]
  solid.rest()
  assert solid.cells
  solid.move(0.0, 0.0, 60.0)
  solid.rest()
  assert not solid.cells


def test_straight_pieces_run_as_the_building_does():
  rng = np.random.default_rng(2)
  one = np.column_stack((np.arange(0, 12, 0.5), rng.normal(0, 0.12, 24), np.full(24, 4.0)))
  other = np.column_stack((12 + rng.normal(0, 0.12, 14), np.arange(0.5, 7.5, 0.5), np.full(14, 3.0)))
  pieces = straight(np.concatenate((one, other)))
  assert len(pieces) == 2
  (a, b), (c, d) = pieces
  assert abs(np.dot(b - a, d - c)) < 0.12 * np.linalg.norm(b - a) * np.linalg.norm(d - c)
  assert straight(np.column_stack((rng.uniform(0, 1, (12, 2)), np.ones(12)))) == []  # a heap is none


def walled(*pieces):
  return sense() | {"walls": [list(piece) for piece in pieces]}


def garage_model(seen=0.8):
  return model(speed=3.0, seen=(0.05, seen, seen, 0.05))


def test_the_road_ends_at_a_wall_across_it():
  for seen in (0.8, 0.2):
    scene = drive(World(), 2.0, speed=0.0, model=garage_model(seen), sense=walled((15.0, 6.0, 15.0, -6.0)))
    road, lanes = scene.strips[ROW_ROAD, :, 0, 6], scene.strips[ROW_LANES][..., 6]
    assert road[DISTANCE < 11].min() > 0.9 and road[DISTANCE > 17].max() < 0.05 and lanes[:, DISTANCE > 17].max() < 0.05
    panels = named(scene, "panel")
    assert len(panels) == 12 and all(panel.x == pytest.approx(15.0, abs=0.1) for panel in panels)


def test_walls_along_the_road_leave_it_open():
  scene = drive(World(), 2.0, speed=0.0, model=garage_model(), sense=walled((0.0, 5.0, 25.0, 5.0), (3.0, -5.0, 25.0, -5.0)))
  assert scene.strips[ROW_ROAD, DISTANCE < 38, 0, 6].min() > 0.9 and len(named(scene, "panel")) > 30


def test_a_road_that_was_drawn_through_a_wall_is_not_remembered():
  world = World()
  drive(world, 3.0, speed=3.0, model=garage_model())
  drive(world, 1.0, speed=3.0, model=garage_model(0.02))
  assert world.scene.kept
  scene = drive(world, 1.5, speed=0.0, model=garage_model(0.02), sense=walled((14.0, 6.0, 14.0, -6.0)))
  assert not scene.kept


def test_walls_stand_still_on_the_ground_and_go_without_reports():
  world = World()
  drive(world, 1.0, speed=0.0, model=garage_model(), sense=walled((20.0, 6.0, 20.0, -6.0)))
  scene = drive(world, 1.0, speed=3.0, model=garage_model())
  assert np.mean([panel.x for panel in named(scene, "panel")]) == pytest.approx(17.0 - 3.0 * 0.15, abs=0.5)
  # A little elsewhere in the next report they glide there: none comes and none goes.
  scene = drive(world, 0.1, speed=0.0, model=garage_model(), sense=walled((17.3, 6.2, 17.1, -5.8)))
  assert len(named(scene, "panel")) == 12
  assert not named(drive(world, 5.0, speed=0.0, model=garage_model()), "panel")


def test_a_vehicle_is_not_drawn_as_a_wall_too():
  car = thing(1, "car", 12.0, 0.0, yaw=math.pi / 2)
  scene = drive(World(), 2.0, speed=0.0, model=garage_model(), sense=walled((11.0, 2.0, 11.0, -2.0)) | {"things": [car]})
  assert named(scene, "vehicle") and not named(scene, "panel")


def test_slowly_and_without_lanes_no_more_road_is_drawn_than_is_planned():
  slow = drive(World(), 5.0, speed=1.0, model=model(speed=1.0, seen=(0.02, 0.1, 0.1, 0.02)))
  assert slow.strips[ROW_ROAD, DISTANCE > 27, 0, 6].max() < 0.05 and slow.strips[ROW_ROAD, DISTANCE < 12, 0, 6].min() > 0.9
  # Waiting at a light the lanes are painted, and the street goes on.
  assert drive(World(), 5.0, speed=0.0, model=model(stop=0.5)).strips[ROW_ROAD, DISTANCE < 35, 0, 6].min() > 0.8


def test_broken_reports_do_no_harm():
  scene = drive(World(), 1.0, speed=0.0, model=garage_model(), sense=walled((math.nan, 1.0, 5.0, 1.0), (5.0, 5.0, 5.0, 5.0), (400.0, 0.0, 900.0, 0.0)))
  assert np.isfinite(scene.ground).all() and all(math.isfinite(item.x) for item in scene.things)
