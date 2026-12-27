"""The route on the road: which stretch the reader sends, and where the ribbon lies."""
import math

import numpy as np
import pytest

from openpilot.cereal import messaging
from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, meters_per_tile, world_xy
from openpilot.starpilot.navigation.route_engine import PREVIEW_POINTS, NavigationRoute
from openpilot.starpilot.pine.route import RouteLayer
from openpilot.starpilot.pine.scene import DISTANCE, ROAD, ROUTE
from openpilot.starpilot.pine.sense.client import keep_roads
from openpilot.starpilot.pine.sense.roadmap import RoadMap
from openpilot.starpilot.pine.sense.route import RouteAhead, on_ground
from openpilot.starpilot.pine.tests.test_view import drive, model
from openpilot.starpilot.pine.world import World

HERE = 40.0, -100.0
SECOND = 1_000_000_000


def degrees(points):
  """Latitude and longitude of places in meters east and north of HERE."""
  scale, n = meters_per_tile(HERE[0]), float(1 << DATA_ZOOM)
  x, y = world_xy(*HERE)
  return [(math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y - north / scale) / n)))), (x + east / scale) / n * 360 - 180) for east, north in points]


def message(points, status="guiding", at=SECOND, away=80.0):
  envelope = messaging.new_message("starpilotNavigation").starpilotNavigation
  state = envelope.navigation
  state.version, state.enabled, state.status, state.frameMonoTime, state.instruction.distanceMeters = 2, True, status, at, away
  state.route = [{"latitude": latitude, "longitude": longitude} for latitude, longitude in degrees(points)]
  return envelope


def road_map(east=0.0, north=0.0, bearing=90.0):
  roads = RoadMap(lambda key: None)
  roads.move(10.0, 0.0, 0.05)
  roads.fix(1, *HERE, bearing)
  roads.place = np.array((east, north))
  return roads


def test_meters_and_degrees_agree_with_the_map():
  points = [(120.0, -40.0), (-900.0, 2300.0)]
  assert on_ground(np.array(degrees(points)), HERE) == pytest.approx(np.array(points), abs=0.01)


def test_the_reader_sends_the_stretch_around_the_car_once_and_where_it_is():
  route, roads = RouteAhead(), road_map(east=500.0, north=-2.0)
  assert route.report(roads, SECOND, 0.0) is None
  route.read(message([(0.0, 0.0), (700.0, 0.0), (700.0, -5000.0)]), 1, True)
  first = route.report(roads, SECOND, 0.0)
  line = np.array(first["p"]).reshape(-1, 2) / 10
  assert first["at"] == [500.0, -2.0, 0.0] and first["next"] == 80 and not first["map"] and "end" not in first
  assert line[0] == pytest.approx((460.0, 0.0), abs=0.2) and line[-1] == pytest.approx((700.0, -220.0), abs=0.2)
  second = route.report(roads, SECOND, 1.0)
  assert "p" not in second and second["id"] == first["id"]
  assert "p" in route.report(roads, SECOND, 9.0)  # now and then again, should it have been lost
  roads.place = np.array((690.0, -2.0))
  assert route.report(roads, SECOND, 10.0)["id"] != first["id"]
  roads.place = np.array((400.0, 300.0))
  assert route.report(roads, SECOND, 11.0) == {"id": 0}  # not on it
  roads.place = np.array((500.0, 0.0))
  assert route.report(roads, 9 * SECOND, 12.0) == {"id": 0}  # nothing has been heard of it for long
  route.read(message([(0.0, 0.0), (700.0, 0.0)], status="arrived", at=9 * SECOND), 2, True)
  assert route.report(roads, 9 * SECOND, 12.0) == {"id": 0}


def test_after_a_wrong_turn_the_old_line_goes_and_the_new_one_comes_at_once():
  route, roads, layer = RouteAhead(), road_map(east=300.0, north=-2.0), RouteLayer()

  def show(seconds, now):
    for step in range(round(seconds / 0.05)):
      if step % 4 == 0 and (found := route.report(roads, SECOND, now + step * 0.05)) is not None:
        layer.report(found, 0.1, 0.0, 0.0)
      layer.advance(0.0, 0.0, 0.05)
      layer.lay(np.arange(0.0, 100.0, 5.0), np.zeros(20), 80.0, True)
  route.read(message([(0.0, 0.0), (320.0, 0.0), (320.0, 900.0)]), 1, True)
  show(2.0, 0.0)
  assert layer.fade > 0.9 and 5 < layer.turn_at < 25
  route.read(message([], status="routing"), 2, True)
  show(0.8, 2.0)
  assert layer.fade < 0.15
  route.read(message([(280.0, 0.0), (900.0, 0.0)]), 3, True)
  route.report(roads, SECOND, 2.8)
  route.again()  # the view was busy
  show(1.0, 2.8)
  assert layer.fade > 0.85 and layer.turn_at is None


def test_a_road_that_is_driven_twice_is_told_apart_by_its_direction():
  route, roads = RouteAhead(), road_map(east=300.0, north=3.0, bearing=270.0)
  route.read(message([(0.0, 0.0), (900.0, 0.0), (900.0, 6.0), (-900.0, 6.0)]), 1, True)
  line = np.array(route.report(roads, SECOND, 0.0)["p"]).reshape(-1, 2) / 10
  assert line[-1, 0] < 0 and line[-1, 1] == pytest.approx(6.0, abs=0.1)


def test_a_stretch_is_not_lost_with_a_report_that_is_passed_over():
  later = {"route": {"id": 4, "at": [0, 0, 0]}}
  keep_roads({"route": {"id": 4, "at": [0, 0, 0], "p": [1, 2]}}, later)
  assert later["route"]["p"] == [1, 2]


def followed(turn_after=60.0, side=-1, line_at=1.8, map_shown=False, seconds=2.0, **values):
  """A route along a road whose middle is ``line_at`` meters left of us, then off to a side."""
  world = World()
  points = [(-60.0, line_at), (turn_after, line_at), (turn_after, line_at + side * 300.0)]
  route = {"id": 1, "at": [0.0, 0.0, 0.0], "map": map_shown, "p": [round(10 * value) for point in points for value in point]}
  sense = {"things": [], "lines": [], "route": route}
  for step in range(round(seconds / 0.05)):
    drive(world, 0.05, speed=0.0, model=model(**values), sense=sense if step % 4 == 0 else None)
  return world


def ribbon_of(world, kind=ROUTE):
  layer = world.scene.route
  c, s, x, y = layer.place
  vertices = layer.triangles.vertices[layer.triangles.vertices[:, 5] == kind]
  middle = (vertices[::2] + vertices[1::2]) / 2
  return np.stack((c * middle[:, 0] - s * middle[:, 1] + x, s * middle[:, 0] + c * middle[:, 1] + y), axis=1), middle[:, 6]


@pytest.mark.parametrize("line_at", [1.8, -4.0, 7.0])
def test_the_ribbon_lies_in_our_lane_and_leaves_it_at_the_turn(line_at):
  world = followed(line_at=line_at)
  points, clear = ribbon_of(world)
  before = points[(points[:, 0] > 5) & (points[:, 0] < 45) & (abs(points[:, 1]) < 5)]
  assert len(before) > 10 and abs(before[:, 1] - np.interp(before[:, 0], DISTANCE, world._path)).max() < 0.15
  after = points[points[:, 1] < -30]
  assert after[:, 0] == pytest.approx(np.full(len(after), 60.0 - 1.8), abs=0.3)  # in the right lane of the next road, which runs to our right
  assert world.route.turn_at == pytest.approx(55.0, abs=8.0) and world.scene.route.alpha > 0.9
  assert clear[points[:, 0] < 1.0].max(initial=0.0) < 0.05
  street, there = ribbon_of(world, ROAD)
  assert there[street[:, 1] < -20].max() > 0.7 and there[street[:, 0] < 40].max() < 0.05  # some road to turn into, as no map is there


def test_a_route_elsewhere_is_not_bent_onto_our_path():
  world = World()
  points = [(-60.0, 0.0), (0.0, 0.0), (90.0, 60.0)]  # turns off right here
  sense = {"route": {"id": 1, "at": [0.0, 0.0, 0.0], "map": False, "p": [round(10 * value) for point in points for value in point]}}
  for _ in range(20):
    drive(world, 0.05, speed=0.0, model=model(), sense=sense)
  line, _ = ribbon_of(world)
  far = line[np.hypot(*line.T) > 60]
  assert abs(np.arctan2(far[:, 1], far[:, 0]) - math.atan2(60, 90)).max() < 0.08


def test_it_stays_on_the_ground_and_goes_when_nothing_is_heard():
  world = followed()
  number = world.scene.route.number
  before, _ = ribbon_of(world)
  drive(world, 0.05, speed=10.0, model=model())
  if world.scene.route.number == number:
    after, _ = ribbon_of(world)
    assert after[:, 0] == pytest.approx(before[:, 0] - 0.5, abs=0.02)
  drive(world, 7.0, speed=0.0, model=model())
  assert world.scene.route.alpha == 0 and world.scene.route.triangles is None and world.route.turn_at is None


def test_a_long_route_is_detailed_around_the_car_only():
  along = [40.0 * number for number in range(5000)]
  points = [(value, 25.0 * math.sin(value / 90.0)) for value in along]
  line = [[longitude, latitude] for latitude, longitude in degrees(points)]
  step = {"distance": 200_000.0, "duration": 9000.0, "maneuver": {"type": "arrive", "instruction": "x"}}
  route = NavigationRoute({"geometry": {"coordinates": line}, "legs": [{"steps": [step]}], "distance": 200_000.0, "duration": 9000.0})
  progress = route.progress(line[2500], 20.0)
  shown = route.preview(progress.along)
  assert len(shown) <= PREVIEW_POINTS and shown is route.preview(progress.along + 100.0)
  near = [row for row in shown if abs(row["longitude"] - line[2500][0]) < 0.008]  # some 700 m to both sides
  usual = [row for row in route.preview() if abs(row["longitude"] - line[2500][0]) < 0.008]
  assert len(near) > 3 * max(len(usual), 1)
  assert shown[0]["longitude"] == line[0][0] and shown[-1]["longitude"] == line[-1][0]
