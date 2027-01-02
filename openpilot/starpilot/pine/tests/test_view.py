"""PINE on the car screen: its switch, its fallbacks, and what it shows for a given set of messages."""
import ctypes
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.starpilot.pine import settings
from openpilot.starpilot.pine.button import SIZE, ViewButton, overlaps, position
from openpilot.starpilot.pine.nearby import ADDRESS, NearbyVehicles, Vehicle, decode, real_side
from openpilot.starpilot.pine.orbit import HIGHEST, LOWEST, VIEWS, Orbit
from openpilot.starpilot.pine.scene import (ACTIVE, DASHED, DISTANCE, IDLE, ROW_LANES, ROW_LANES_BEHIND, ROW_PATH,
                                                                  ROW_STOPS)
from openpilot.starpilot.pine.view import FAILED, LOG_BYTES, LOG_NAME, TRIES, PineView, keep
from openpilot.starpilot.pine.world import MODEL_X, Fixed, World

VIEWPORT = (1920, 1080)
MODELS = Path(settings.__file__).with_name("assets") / "models.npz"
TIMES = 10 * (np.arange(33) / 32) ** 2


def model(speed=13.0, stop=None, curve=0.0, seen=(0.1, 0.95, 0.95, 0.9)):
  """A driving-model message; ``curve`` bends right when positive, as in the model's own frame."""
  x = speed * TIMES + 1e-3 * TIMES
  if stop is not None:
    x = np.minimum(x, stop)
  speeds = np.where(x >= stop - 0.01, 0.0, speed) if stop is not None else np.full(33, speed)

  def line(offset):
    return SimpleNamespace(x=MODEL_X.tolist(), y=(offset + curve * MODEL_X ** 2).tolist())
  return SimpleNamespace(position=SimpleNamespace(x=x.tolist(), y=(curve * x ** 2).tolist()), velocity=SimpleNamespace(x=speeds.tolist()),
                         laneLines=[line(o) for o in (-5.4, -1.8, 1.8, 5.4)], laneLineProbs=list(seen), roadEdges=[line(-3.4), line(7.2)],
                         roadEdgeStds=[0.3, 0.3], orientationRate=SimpleNamespace(z=[2 * curve * speed]))


def drive(world, seconds, **values):
  scene = None
  for step in range(round(seconds * 20)):
    now = {key: value(step) if callable(value) else value for key, value in values.items()}
    scene = world.update(0.05, **{"speed": 13.0, "model": model(), "active": True, **now})
  return scene


def named(scene, name):
  return [thing for thing in scene.things if thing.model == name and thing.fade > 0.1]


# What is shown

def test_road_follows_the_model_and_left_stays_left():
  scene = drive(World(), 1.0, model=model(curve=0.001))
  lanes = scene.strips[ROW_LANES]
  middle = lanes[..., 1].mean(axis=2)
  near, far = int(np.argmin(abs(DISTANCE - 5))), int(np.argmin(abs(DISTANCE - 60)))
  np.testing.assert_allclose(middle[:4, near], [5.4, 1.8, -1.8, -5.4], atol=0.1)
  assert middle[1, far] < middle[1, near] - 2.5  # a right-hand bend goes to the right, which is negative here
  assert scene.strips[ROW_PATH, 0, 0, 5] == ACTIVE
  assert drive(World(), 1.0, active=False).strips[ROW_PATH, 0, 0, 5] == IDLE


def test_only_the_followed_car_is_ahead_and_the_path_stops_behind_it():
  world = World()
  scene = drive(world, 2.0, lead=(30.0, 0.4, 13.0, 0.0))
  car, = named(scene, "vehicle")
  assert car.x == pytest.approx(30 + 2.3, abs=0.6) and car.y == pytest.approx(0.4, abs=0.1) and car.glow[0] < 0.3
  assert scene.strips[ROW_PATH, :, :, 0].max() < 30
  assert named(drive(world, 1.0, lead=(29.0, 0.4, 12.0, -2.0)), "vehicle")[0].glow[0] > 0.9
  assert not named(drive(world, 1.5, lead=None), "vehicle")


def test_a_planned_stop_is_a_red_light_that_turns_green_when_the_model_goes():
  world = World()
  approach = [max(60 - 13 * 0.05 * step, 0.5) for step in range(400)]
  scene = drive(world, 2.0, model=lambda step: model(stop=approach[step]))
  light, = named(scene, "traffic_light")
  assert light.glow[0] == 1 and light.glow[3] == 0
  assert world.stop.x == pytest.approx(approach[39], abs=2.0)
  line = scene.strips[ROW_STOPS][0]
  assert line[..., 6].min() > 0.8 and line[..., 0].mean() == pytest.approx(world.stop.x, abs=0.1)
  assert np.ptp(line[..., 1]) == pytest.approx(3.6, abs=0.1)  # right across the lane
  # Nothing is drawn far past the line: the road there is unknown.
  past = DISTANCE > world.stop.x + 8
  assert scene.strips[ROW_LANES][:, past, :, 6].max() < 0.05
  drive(world, 2.4, model=lambda step: model(stop=approach[40 + step]))
  assert -1 < world.stop.x < 4
  drive(world, 2.0, model=model(stop=0.5), speed=0.0)
  scene = drive(world, 1.5, model=model(), speed=0.0)
  light, = named(scene, "traffic_light")
  assert light.glow[0] == 0 and light.glow[3] == 1
  # Driven past, it stays where it was, unlit, until the fog hides it.
  scene = drive(world, 5.0)
  light, = named(scene, "traffic_light")
  assert light.x < -20 and max(light.glow) == 0
  assert scene.strips[ROW_STOPS][1, :, :, 0].mean() == pytest.approx(light.x - 13, abs=1.5)
  scene = drive(world, 8.0)
  assert not named(scene, "traffic_light") and scene.strips[ROW_STOPS][..., 6].max() == 0


def test_a_stop_line_is_steadier_than_the_plans_it_comes_from_and_fainter_when_they_disagree():
  rng = np.random.default_rng(1)
  noise = rng.normal(0, 2.5, 400)

  def approach(wobble):
    world, places = World(), []
    for step in range(60):
      ahead = 70 - 0.4 * step
      drive(world, 0.05, speed=8.0, model=model(speed=8.0, stop=ahead + wobble * noise[step]))
      if step > 35:
        places.append(world.stop.x - ahead)
    return np.array(places), world.stop.sureness
  steady, sure = approach(0.0)
  shaky, unsure = approach(1.0)
  assert abs(steady).max() < 0.5 and shaky.std() < noise[36:60].std() / 2
  assert unsure < sure == 1.0


def test_the_road_behind_is_where_it_was_driven():
  world = World()
  drive(world, 3.0, model=model(seen=(0.9, 0.95, 0.95, 0.9)))
  scene = drive(world, 2.0, model=model(seen=(0.1, 0.95, 0.95, 0.9)))
  behind = scene.strips[ROW_LANES_BEHIND]
  middle, x = behind[..., 1].mean(axis=2), behind[1, :, 0, 0]
  shown = behind[1, :, 0, 6] > 0.5
  assert x[shown].min() < -60 and x[0] == 0 and np.diff(x[shown]).max() < 0
  np.testing.assert_allclose(middle[1][shown], 1.8, atol=0.1)
  # The dashes continue from ahead to behind without a step, and what was dashed then still is.
  assert behind[1, 0, 0, 4] == pytest.approx(scene.strips[ROW_LANES][1, 0, 0, 4], abs=0.01)
  assert behind[1, 20, 0, 5] == DASHED and behind[1, 0, 0, 5] != DASHED
  # After a right turn the road behind points off to the right-hand side's opposite: back along the old heading.
  world = World()
  drive(world, 4.0)
  scene = drive(world, 2.0, speed=5.0, model=model(speed=5.0, curve=math.pi / 2 / 2 / 5 / 2))
  old = scene.strips[ROW_LANES_BEHIND][1]
  far = np.flatnonzero(old[:, 0, 6] > 0.5)[-1]
  assert old[far, 0, 1] > 40 or old[far, 0, 1] < -40
  assert abs(old[far, 0, 0]) < 15


def test_a_lane_change_does_not_draw_a_line_across_the_lane_behind():
  world = World()
  drive(world, 3.0)
  moved = model()
  for line in moved.laneLines:
    line.y = (np.array(line.y) - 3.6).tolist()
  strip = drive(world, 1.0, model=moved).strips[ROW_LANES_BEHIND][1]
  y, alpha = strip[..., 1].mean(axis=1), strip[:, 0, 6]
  across = np.flatnonzero(abs(np.diff(y)) > 1.0)
  assert len(across) == 1 and alpha[across[0]] == alpha[across[0] + 1] == 0


# Looking around

def settle(orbit, seconds=3.0, pace=0.0):
  for _ in range(round(seconds * 20)):
    place = orbit.update(0.05, pace)
  return place


def test_views_go_around_the_car_and_come_back():
  orbit = Orbit()
  (x, y, z), (look_x, _, _) = settle(orbit)
  assert x < -14 and y == pytest.approx(0) and 3 < z < 6 and look_x > 7
  (x, _, z), _ = settle(orbit, pace=1.0)
  assert x < -16 and z > 5  # farther back and higher at speed
  orbit.next_view()
  assert settle(orbit)[0][2] > 30  # from above
  orbit.next_view()
  assert settle(orbit)[0][1] > 10  # from the left
  orbit.next_view()
  assert settle(orbit)[0][1] < -10  # from the right
  orbit.next_view()
  assert settle(orbit)[0][0] > 10  # from the front
  orbit.next_view()
  assert orbit.view == 0 and settle(orbit)[0][0] < -14 and len(VIEWS) == 5


def test_a_finger_turns_and_tilts_the_view_within_limits():
  orbit = Orbit()
  settle(orbit)
  assert orbit.drag("down", 900, 500, VIEWPORT) and orbit.drag("move", 905, 503, VIEWPORT) and not orbit.moved
  orbit.drag("move", 930, 500, VIEWPORT)
  for x in range(930, 1330, 40):
    orbit.drag("move", x, 500, VIEWPORT)
  assert orbit.drag("up", 1290, 500, VIEWPORT) and not orbit.drag("move", 1400, 500, VIEWPORT)
  (_, y, _), _ = settle(orbit)
  assert orbit.moved and y > 8  # the scene followed the finger to the right, so the viewer went left
  for y in (5000, -5000):
    orbit.drag("down", 900, 0, VIEWPORT)
    orbit.drag("move", 900, y, VIEWPORT)
    settle(orbit)
    assert LOWEST - 1e-6 <= orbit.tilt <= HIGHEST + 1e-6
  orbit.next_view()
  assert orbit.view == 0 and not orbit.moved  # one press returns behind the car


def test_no_light_for_a_car_ahead_a_brief_plan_or_a_plan_that_goes_away():
  assert not named(drive(World(), 3.0, model=model(stop=40), lead=(44.0, 0.0, 0.0, 0.0), speed=0.5), "traffic_light")
  assert not named(drive(World(), 0.5, model=model(stop=40), speed=1.0), "traffic_light")
  world = World()
  drive(world, 1.5, model=model(stop=60), speed=1.0)
  assert not named(drive(world, 3.0), "traffic_light")  # gone while still moving: not a green light


def evidence(box, number, confidence=0.9):
  return SimpleNamespace(observed_ns=number, width=1344, height=760, stream="road", boxes=(SimpleNamespace(confidence=confidence, bbox=box),))


def test_a_stop_sign_stands_where_the_picture_puts_it_and_replaces_the_light():
  world = World()
  for number in (1, 2):
    world.read_stop_sign(evidence((812, 287, 846, 322), number), 4.5)
  sign, = world.fixed
  assert sign.x == pytest.approx(1141.5 * 0.762 / 35 - 4.5 * 0.25, rel=0.02)
  assert sign.y < 0  # right of the middle of the picture
  scene = drive(world, 1.5, speed=2.0, model=model(stop=22))
  assert named(scene, "stop_sign") and not named(scene, "traffic_light") and world.stop.x is not None


def test_one_uncertain_picture_is_not_a_stop_sign():
  world = World()
  world.read_stop_sign(evidence((812, 287, 846, 322), 1), 4.5)
  world.read_stop_sign(evidence((812, 287, 846, 322), 2, confidence=0.61), 4.5)
  world.read_stop_sign(evidence((812, 287, 846, 322), 3), 4.5)
  world.read_stop_sign(None, 4.5)
  assert not world.fixed


def test_a_speed_sign_appears_once_per_new_reading_with_its_number():
  world = World()
  drive(world, 0.2)
  world.read_speed_sign(22.352, 1, False)
  assert not world.fixed  # already in force when the view started
  world.read_speed_sign(22.352, 1, False)
  world.read_speed_sign(20.1168, 2, False)
  world.read_speed_sign(20.1168, 2, False)
  sign, = world.fixed
  assert sign.number == "45" and sign.y < -7
  behind, = named(drive(world, 5.0), "speed_sign")
  assert behind.x < -30 and behind.number == "45"  # driven past, still standing
  assert not named(drive(world, 8.0), "speed_sign")  # out of sight


def test_standing_things_turn_with_the_road():
  world = World()
  from openpilot.starpilot.pine.world import Fixed
  world.fixed.append(Fixed("stop_sign", 40.0, 0.0))
  drive(world, 0.05, speed=0.1)
  # Turning right, something straight ahead moves toward the left.
  drive(world, 1.0, speed=0.1, model=model(speed=10.0, curve=0.01))
  assert world.fixed[0].y > 3 and world.fixed[0].yaw == pytest.approx(world.fixed[0].y / 40, rel=0.1)


def test_cars_beside_come_from_the_blind_spot_side():
  scene = drive(World(), 1.5, beside=(True, False))
  car, = named(scene, "vehicle")
  assert car.y == pytest.approx(3.6, abs=0.4) and car.x < 0


def test_factory_camera_vehicles_fill_the_other_lanes_without_repeating_the_followed_car():
  cars = [Vehicle(3, 28.4, 0.1, None, False, True), Vehicle(5, 20.0, 2.9, 0.0, False, False), Vehicle(9, 45.0, -3.0, 0.1, True, False)]
  world = World()
  scene = drive(world, 2.0, lead=(30.0, 0.0, 13.0, 0.0), others=cars)
  assert len(named(scene, "vehicle")) == 3
  truck = max(named(scene, "vehicle"), key=lambda thing: thing.x)
  assert truck.scale > 1 and truck.y == pytest.approx(-3.6, abs=0.1) and truck.yaw == 0.1
  assert len(named(drive(world, 2.0, lead=(30.0, 0.0, 13.0, 0.0), others=[]), "vehicle")) == 1


def test_a_garage_door_is_not_a_car():
  # Recorded in a driveway: certain, 2.2 m ahead, standing still.
  door, world = (3.8, 0.0, 0.03, 0.0), World()
  assert not named(drive(world, 2.0, lead=door, speed=0.0, parked=True), "vehicle")
  assert not named(drive(world, 1.0, lead=door, speed=1.5), "vehicle")  # brake off, driving away
  drive(world, 1.5, lead=None)
  assert len(named(drive(world, 1.5, lead=(30.0, 0.0, 0.0, 0.0)), "vehicle")) == 1  # a stopped car met on the road


def test_a_real_car_ahead_appears_once_it_moves_after_parking():
  world = World()
  drive(world, 1.0, lead=(6.0, 0.0, 0.0, 0.0), speed=0.0, parked=True)
  assert len(named(drive(world, 1.5, lead=(8.0, 0.0, 3.0, 0.5), speed=1.0), "vehicle")) == 1


def test_a_lost_model_fades_the_road_and_bad_numbers_are_ignored():
  world = World()
  drive(world, 1.0, lead=(30.0, 0.0, 13.0, 0.0))
  scene = drive(world, 3.0, model=None, lead=(30.0, 0.0, 13.0, 0.0))
  assert scene.strips[ROW_LANES][..., 6].max() < 0.02 and scene.strips[ROW_PATH][..., 6].max() < 0.02
  assert len(named(scene, "own")) == 1 and not named(scene, "vehicle")
  broken = model()
  broken.laneLines[1].y[3] = float("nan")
  broken.position.y[2] = float("inf")
  broken.laneLineProbs[2] = float("nan")
  broken.orientationRate.z = [float("nan")]
  assert np.isfinite(drive(World(), 1.0, model=broken, speed=float("nan")).strips).all()


def test_a_lane_change_jumps_to_the_new_lines():
  world = World()
  drive(world, 1.0)
  moved = model()
  for line in moved.laneLines:
    line.y = (np.array(line.y) - 3.6).tolist()
  middle = drive(world, 0.05, model=moved).strips[ROW_LANES][..., 1].mean(axis=2)
  assert middle[1, 6] == pytest.approx(1.8 + 3.6, abs=0.05)


# The factory camera's vehicle list

def pack(**values):
  from opendbc.can import CANPacker
  from opendbc.car.honda.hud_objects import create_hud_object
  return create_hud_object(CANPacker("honda_bosch_radarless_generated"), 2, values.pop("mux"), values or None)


def test_vehicle_list_matches_the_documented_message():
  frame = pack(mux=18, d_rel=42.0, y_rel=-1.2, object_id=7, is_lead_car=1, car_type=-7, rotation=-2)
  assert frame[0] == ADDRESS
  slot, vehicle = decode(bytes(frame[1]))
  assert slot == 1 and vehicle.id == 7 and vehicle.lead and vehicle.truck
  assert vehicle.distance == pytest.approx(42.0, abs=0.15) and vehicle.side == pytest.approx(-1.2, abs=0.06)
  assert vehicle.heading == pytest.approx(math.radians(10))
  assert decode(bytes(pack(mux=3)[1])) == (2, None)
  assert decode(bytes.fromhex("cc00f080ffc7ff2d")) == (2, None)  # an empty slot recorded on an Integra
  assert decode(b"") is None


@pytest.mark.parametrize('sent,road,real', [
  (-3.15, 0.0, -3.6), (-2.6, 0.63, -2.96), (-2.51, 1.19, -2.44),  # right-lane cars near, further out, and round a bend
  (1.60, 3.62, 3.7), (0.2, 0.19, 0.2)])  # the followed car, far round a bend and straight ahead
def test_sideways_positions_recorded_on_an_integra(sent, road, real):
  assert real_side(sent, road) == pytest.approx(real, abs=0.45)


def test_can_traffic_without_the_list_is_never_decoded():
  frame = pack(mux=1, d_rel=42.0, y_rel=0.0, object_id=7, is_lead_car=0, car_type=7, rotation=0)
  message = SimpleNamespace(address=ADDRESS, src=2, dat=bytes(frame[1]))
  parsed = []

  def parse(raw):
    parsed.append(raw)
    return SimpleNamespace(can=[message, SimpleNamespace(address=ADDRESS, src=0, dat=bytes(8)), SimpleNamespace(address=1, src=2, dat=b"")])
  queue = [b"other traffic", b".." + ADDRESS.to_bytes(4, "little")]

  def drain(_):
    items, queue[:] = list(queue), []
    return items
  nearby = NearbyVehicles(subscribe=object, drain=drain, parse=parse)
  assert [vehicle.id for vehicle in nearby.read(10.0)] == [7] and len(parsed) == 1
  assert len(nearby.read(10.5)) == 1 and nearby.read(11.5) == []


# The switch and its fallbacks

class FakeRaylib:
  WHITE = "white"
  Texture = Rectangle = Vector2 = Color = staticmethod(lambda *args: args)

  def __init__(self):
    self.drawn = []

  def __getattr__(self, name):
    if name.startswith("draw_"):
      return lambda *args: self.drawn.append(name)
    raise AttributeError(name)


class FakeRenderer:
  def __init__(self, error=None):
    self.error, self.closed = error, False

  def draw(self, scene):
    if self.error is not None:
      raise self.error
    return 7

  def close(self):
    self.closed = True


class Rig:
  def __init__(self, tmp_path, error=None, load_error=None, **saved):
    self.path, self.now, self.renderer, self.loads, self.reports = tmp_path / "drive_view.json", 100.0, FakeRenderer(error), 0, []
    settings.write(self.path, **{"cameras": False, "map": False, **saved})  # no camera reader process, unless the test brings its own
    ui = SimpleNamespace(started=True, started_frame=0, is_metric=False, CP=None, params=None, sm=SimpleNamespace(logMonoTime={}))
    native = SimpleNamespace(rl=FakeRaylib(), ui_state=ui, display_message=lambda *args, **kwargs: None, clock_pair_ns=lambda: None,
                             widget_size=lambda document, profile, key: (100, 100))

    def load(width, height):
      self.loads += 1
      if load_error is not None:
        raise load_error
      return self.renderer, World()
    self.view = PineView(native, VIEWPORT, render_size=(1280, 720), path=self.path, report=self.reports.append, load=load, clock=lambda: self.now)
    self.state = SimpleNamespace(engaged=True, lateral_active=True, customization={"layouts": {"large": {
      "car_exit": {"x": 30, "y": 954, "enabled": True, "opacity": 75}}}})

  def frame(self, step=0.05):
    self.now += step
    self.view.prepare(self.state)
    drew = self.view.draw()
    self.view.draw_button(self.state)
    return drew

  def tap(self):
    x, y = self.view.at[0] + 40, self.view.at[1] + 40
    assert self.view.touch("down", x, y)
    assert self.view.touch("up", x, y)


def test_button_switches_the_view_on_and_off_and_is_remembered(tmp_path):
  rig = Rig(tmp_path)
  assert not rig.frame() and rig.loads == 0
  rig.tap()
  assert rig.frame() and rig.loads == 1
  assert Rig(tmp_path).view.active  # the next connection starts where this one left off
  rig.tap()
  assert rig.renderer.closed and not rig.frame() and not settings.read(rig.path)["shown"]


def test_the_angle_button_and_dragging_exist_only_in_the_3d_view(tmp_path):
  rig = Rig(tmp_path)
  rig.frame()
  assert rig.view.angle_at is None and not rig.view.drag("down", 900, 500)
  rig.tap()
  rig.frame()
  at = rig.view.angle_at
  assert not overlaps(*at, (*rig.view.at, *SIZE)) and not overlaps(*at, (30, 954, *SIZE))
  assert rig.view.touch("down", at[0] + 40, at[1] + 40) and rig.view.touch("up", at[0] + 40, at[1] + 40)
  assert rig.view.orbit.view == 1
  assert rig.view.drag("down", 900, 500) and rig.view.drag("move", 1000, 500) and rig.view.drag("up", 1000, 500)
  assert rig.view.orbit.moved
  rig.view.drag("down", 900, 500)
  rig.view.cancel_touch()
  assert not rig.view.drag("move", 950, 500)


def test_other_cars_are_found_even_when_the_view_opens_before_the_car_is_known(tmp_path):
  asked = []
  rig = Rig(tmp_path, shown=True)
  reads = []
  source = SimpleNamespace(read=lambda now: reads.append(now) or [], close=lambda: asked.append("closed"))
  rig.view._find_nearby = lambda ui: asked.append(ui.CP) or source
  assert rig.frame() and not asked
  rig.view.native.ui_state.CP = "integra"
  for _ in range(20):
    assert rig.frame()
  assert asked == ["integra"] and len(reads) == 20
  rig.view.toggle()
  assert asked == ["integra", "closed"]


def test_setting_off_hides_the_button_and_frees_everything(tmp_path):
  rig = Rig(tmp_path, shown=True)
  assert rig.frame()
  settings.write(rig.path, enabled=False)
  assert not rig.frame(1.1) and rig.view.at is None and rig.view.angle_at is None and rig.renderer.closed
  assert not rig.view.touch("down", 150, 960)
  rig.view.toggle()
  assert not rig.view.active
  settings.write(rig.path, enabled=True)
  assert rig.frame(1.1)


def test_off_never_imports_the_3d_code(tmp_path):
  settings.write(tmp_path / "off.json", enabled=False, shown=True)
  code = f"""
import sys
from types import SimpleNamespace
from openpilot.starpilot.pine.view import PineView
native = SimpleNamespace(rl=None, ui_state=SimpleNamespace(started=True))
view = PineView(native, (1920, 1080), path={str(tmp_path / 'off.json')!r})
view.prepare(None)
assert not view.draw()
loaded = [name for name in sys.modules if "starpilot.pine." in name]
assert not any(name.endswith((".renderer", ".world", ".scene", ".gl", ".nearby", ".client", ".worker")) for name in loaded), loaded
"""
  subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


@pytest.mark.parametrize("where", ["load", "draw"])
def test_any_error_returns_to_the_camera_and_says_so(tmp_path, where):
  error = RuntimeError("no GPU")
  rig = Rig(tmp_path, shown=True, **({"load_error": error} if where == "load" else {"error": error}))
  assert not rig.frame()
  assert "no GPU" in rig.reports[0] and rig.view.notice is None
  assert not rig.frame() and rig.loads == 1  # not tried again on every frame
  for _ in range(400):
    assert not rig.frame()
  assert rig.loads == TRIES and rig.view.notice[0] == FAILED and "no GPU" in rig.view.notice[2]
  assert settings.read(rig.path)["shown"]  # it is not the driver who switched it off
  rig.tap()
  rig.frame()
  assert rig.loads == TRIES + 1  # the button may try again
  rig.view.native.ui_state.started = False
  for _ in range(400):
    rig.frame()
  rig.view.native.ui_state.started = True
  assert not rig.frame() and rig.loads == TRIES + 2  # and so may the next drive


def test_a_tap_on_the_map_sign_leaves_only_what_the_cameras_see(tmp_path):
  rig = Rig(tmp_path, shown=True, map=True)
  told, signs = [], []
  rig.view._read_cameras = lambda *wanted: SimpleNamespace(read=lambda now: None, close=lambda: None, use_map=told.append)
  rig.view._record = lambda: SimpleNamespace(keep=lambda *args: None, close=lambda: None)
  real = rig.view.badge.draw
  rig.view.badge.draw = lambda viewport, state, *rest: signs.append(state) or real(viewport, state, *rest)
  rig.frame()
  rig.frame(3.0)
  mapped = rig.view._world.mapped
  mapped.scene.triangles, mapped._placed, mapped.fade = object(), True, 1.0
  mapped._state, mapped._age = "green", 0.0
  rig.frame()
  assert signs[-1] == "green" and told[-1] is True
  x, y = rig.view.map_at[0] + 30, rig.view.map_at[1] + 30
  assert rig.view.touch("down", x, y) and rig.view.touch("up", x, y)
  for _ in range(40):
    rig.frame()
  assert signs[-1] == "gray" and told[-1] is False and mapped.scene.alpha == 0.0 and rig.loads == 1
  assert settings.read(rig.path)["roads"] is False and settings.read(rig.path)["map"] is True
  assert rig.view.touch("down", x, y) and rig.view.touch("up", x, y)
  rig.frame()
  assert signs[-1] != "gray" and told[-1] is True


def test_one_error_is_only_a_short_look_at_the_camera(tmp_path):
  rig = Rig(tmp_path, shown=True)
  assert rig.frame()
  rig.renderer.error = RuntimeError("lost")
  assert not rig.frame()
  rig.renderer.error = None
  assert not rig.frame() and rig.frame(2.5) and rig.view.active and rig.loads == 2


def test_a_busy_comma_draws_it_less_often_and_never_switches_it_off(tmp_path):
  rig = Rig(tmp_path, shown=True)
  drawn, took = [], [0.008]

  def draw(scene):
    drawn.append(rig.now)
    rig.now += took[0]
    return 7
  rig.renderer.draw = draw

  def frames(seconds):
    drawn.clear()
    end = rig.now + seconds
    while rig.now < end:
      before = rig.now
      assert rig.frame() and rig.view.active  # every frame shows the last picture
      rig.now = max(before + 0.05, rig.now)
    return len(drawn) / seconds
  assert frames(10) == pytest.approx(17.2, abs=1.0)  # with every one
  took[0] = 0.045
  frames(10)
  assert 5 < frames(10) < 11
  took[0] = 0.300
  frames(10)
  assert frames(10) > 1.5
  took[0] = 0.008
  frames(10)
  assert frames(10) == pytest.approx(17.2, abs=1.0) and rig.view.notice is None


def test_a_slow_view_keeps_up_with_the_car():
  """Whatever is on the road has come as much nearer as the car has driven, however seldom it is drawn."""
  def ahead_after(step, every):
    world = World()
    world.every = every
    world.fixed.append(Fixed("stop_sign", 90.0, -4.0, fade=1.0))
    for _ in range(round(4.8 / step)):
      world.update(step, speed=15.0, model=model())
    return world.fixed[0].x
  assert ahead_after(0.05, 1) == pytest.approx(18.0, abs=0.1)
  assert ahead_after(0.05, 2) == ahead_after(0.05, 1) == pytest.approx(ahead_after(0.6, 1), abs=0.1)


def test_the_road_moves_with_the_ground_while_it_waits_to_be_worked_out_again():
  whole, waits = World(), World()
  waits.every = 3
  for step in range(300):
    for world in (whole, waits):
      world.update(0.05, speed=20.0, model=model())
    if step < 100:
      continue
    seen = []
    for world in (whole, waits):
      c, s, x, y = world.scene.place
      strip = world.scene.strips[9]  # one of our own lane's lines
      points = strip[:, :, :2].mean(axis=1)
      at = c * points[:, 0] - s * points[:, 1] + x
      phase = np.interp(20.0, at, strip[:, 0, 4])  # where its dashes are, twenty meters ahead of the car
      seen.append(phase % 12.0)
    assert min(abs(seen[0] - seen[1]), 12 - abs(seen[0] - seen[1])) < 0.3


def test_parking_hides_the_button_and_unloads(tmp_path):
  rig = Rig(tmp_path, shown=True)
  rig.frame()
  rig.view.hide()
  assert rig.view.at is None and rig.renderer.closed
  rig.frame()
  rig.view.native.ui_state.started = False
  rig.view.prepare(None)
  assert not rig.view.draw()


def test_button_stays_beside_exit_and_clear_of_other_widgets():
  assert position((30, 954), VIEWPORT) == (144, 954)
  assert position((1794, 954), VIEWPORT) == (1680, 954)
  blocked = (150, 900, 300, 150)
  at = position((30, 954), VIEWPORT, (blocked,))
  assert not overlaps(*at, blocked) and 30 <= at[0] <= 1920 - 30 - SIZE[0]
  assert position((30, 954), VIEWPORT, ((0, 0, 1920, 1080),)) == (144, 954)  # nowhere free: still on screen


def test_a_drag_or_a_cancel_is_not_a_tap():
  taps = []
  button, at = ViewButton(None, lambda: taps.append(1)), (100, 100)
  assert button.touch("down", 120, 120, at) and button.touch("move", 180, 120, at) and not button.touch("up", 180, 120, at)
  assert button.touch("down", 120, 120, at) and button.touch("cancel", 0, 0, at) and not button.touch("up", 120, 120, at)
  assert not button.touch("down", 20, 20, at) and not taps


def test_saved_choices_survive_damage(tmp_path):
  path = tmp_path / "deeper" / "drive_view.json"
  rest = {"cameras": True, "larger": True, "map": True, "roads": True, "drives": False, "rear": False}
  assert settings.read(path) == {"enabled": True, "shown": False, **rest}
  assert settings.write(path, enabled=False) and settings.read(path) == {"enabled": False, "shown": False, **rest}
  assert settings.write(path, shown=True) and settings.read(path) == {"enabled": False, "shown": True, **rest}
  assert [item.name for item in path.parent.iterdir()] == ["drive_view.json"]
  for damaged in ("", "[]", '{"enabled": 0, "other": 1}', "\xff"):
    path.write_text(damaged)
    assert settings.read(path)["enabled"] is True
    assert settings.read(path)["drives"] is False
  with pytest.raises(ValueError):
    settings.write(path, other=True)


def test_drives_are_only_shared_on_wifi_by_who_wants_that(tmp_path):
  path = tmp_path / "drive_view.json"
  settings.write(path, shown=True)
  assert settings.read(path)["drives"] is False  # a new comma: closed until it is turned on
  settings.write(path, drives=True)
  settings.write(path, shown=False)
  assert settings.read(path)["drives"] is True
  path.write_text('{"enabled": true, "shown": true, "cameras": true}')  # from before there was a choice
  assert settings.read(path)["drives"] is True and settings.write(path, shown=False) and settings.read(path)["drives"] is True


def test_device_setting_controls_it_only_while_parked(tmp_path):
  from openpilot.common.params import Params
  from openpilot.starpilot.ui.display_owner import DisplayOwner
  from openpilot.starpilot.ui.feature_settings_state import row_change
  from openpilot.starpilot.ui.presentation import Profile
  parked = True
  owner = DisplayOwner(Params(), lambda: parked, gpu_capable=False, pine_path=tmp_path / "drive_view.json")

  def row():
    return next(item for item in owner.snapshot(Profile.COMPACT).rows if item.key == settings.KEY)
  assert row().value == "On" and row().available
  for key, choice in settings.SWITCHES.items():
    if key != settings.KEY:
      other = next(item for item in owner.snapshot(Profile.COMPACT).rows if item.key == key)
      before = settings.DEFAULT[choice]
      assert other.value == ("On" if before else "Off") and owner.apply(row_change(other, 1))
      assert settings.read(tmp_path / "drive_view.json")[choice] is not before
  assert owner.apply(row_change(row(), 1)) and row().value == "Off"
  assert json.loads((tmp_path / "drive_view.json").read_text())["enabled"] is False
  request = row_change(row(), 1)
  parked = False
  assert not owner.apply(request) and row().value == "Off" and not row().available


# The models and the renderer

def test_models_are_complete():
  with np.load(MODELS) as arrays:
    names = {name[:-2] for name in arrays.files}
    assert names == {"own", "vehicle", "van", "pickup", "vehicle_far", "van_far", "pickup_far", "truck", "bus", "motorcycle", "bicycle", "person", "wall",
                     "panel", "stop_sign", "speed_sign", "traffic_light", "hanging_light", *(f"digit_{n}" for n in range(10))}
    for name in names:
      vertices, indices = arrays[name + "_v"], arrays[name + "_i"]
      assert vertices.dtype == np.uint8 and vertices.size % 20 == 0 and indices.dtype == np.uint16
      assert indices.max() < vertices.size // 20 and indices.size % 3 == 0
  assert MODELS.stat().st_size < 1_800_000


@pytest.fixture
def gles():
  """A real OpenGL ES 3 context with no window, like the car screen's own."""
  try:
    egl = ctypes.CDLL("libEGL.so.1")
    pointer = ctypes.c_void_p
    egl.eglGetPlatformDisplay.restype, egl.eglGetPlatformDisplay.argtypes = pointer, [ctypes.c_uint, pointer, pointer]
    egl.eglCreateContext.restype = pointer
    for name, count in (("eglCreateContext", 4), ("eglMakeCurrent", 4), ("eglDestroyContext", 2)):
      getattr(egl, name).argtypes = [pointer] * count
    display = pointer(egl.eglGetPlatformDisplay(0x31DD, None, None))
    major, count, config = ctypes.c_int(), ctypes.c_int(), pointer()
    if not egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(count)) or not egl.eglBindAPI(0x30A0):
      pytest.skip("No EGL display")
    wanted = (ctypes.c_int * 3)(0x3040, 0x40, 0x3038)
    egl.eglChooseConfig(display, wanted, ctypes.byref(config), 1, ctypes.byref(count))
    context = egl.eglCreateContext(display, config, None, ctypes.cast((ctypes.c_int * 3)(0x3098, 3, 0x3038), pointer))
    if not context or not egl.eglMakeCurrent(display, None, None, context):
      pytest.skip("No OpenGL ES 3 context")
    from openpilot.starpilot.pine import gl
    library = gl.load()
  except (OSError, AttributeError, RuntimeError):
    pytest.skip("No OpenGL ES here")
  yield library
  egl.eglMakeCurrent(display, None, None, None)
  egl.eglDestroyContext(display, context)


def test_the_reason_is_kept_where_the_logs_download_finds_it(tmp_path):
  from openpilot.starpilot.system.starport.compat_report import EXTRA_LOGS
  assert LOG_NAME in EXTRA_LOGS
  path = tmp_path / LOG_NAME
  keep("pine: first", path)
  keep("pine: second", path)
  assert [line.split(" ", 2)[2] for line in path.read_text().splitlines()] == ["pine: first", "pine: second"]
  path.write_text("x" * LOG_BYTES)
  keep("pine: third", path)
  assert path.read_text().endswith("pine: third\n") and path.stat().st_size < 100
  keep("no folder is fine", tmp_path / "missing" / LOG_NAME)


def test_an_error_left_by_something_else_does_not_stop_the_view(gles):
  # What kept it from starting on the car: one check read an error the rest of the screen had left behind.
  from openpilot.starpilot.pine.renderer import Renderer
  reports = []
  gles.Enable(0x1234)
  renderer = Renderer(320, 180, report=reports.append)
  try:
    assert renderer.draw(drive(World(), 0.5)) and reports == ["pine: earlier graphics errors ignored: 0x500"]
  finally:
    renderer.close()


def test_without_smooth_edges_it_still_draws(gles, monkeypatch):
  from openpilot.starpilot.pine import gl, renderer as module
  target, reports = gl.Target, []

  def refuse(library, width, height, samples):
    if samples:
      raise RuntimeError("Drive view render target unavailable")
    return target(library, width, height, samples)
  monkeypatch.setattr(gl, "Target", refuse)
  renderer = module.Renderer(320, 180, report=reports.append)
  try:
    assert renderer.target.samples == 0 and renderer.draw(drive(World(), 0.5)) and "no smooth edges" in reports[0]
  finally:
    renderer.close()


def test_a_blank_first_picture_is_an_error(gles, monkeypatch):
  from openpilot.starpilot.pine.renderer import Renderer
  renderer = Renderer(320, 180, report=lambda text: None)
  monkeypatch.setattr(renderer.target, "resolve", lambda: None)
  try:
    with pytest.raises(RuntimeError, match="Nothing was drawn"):
      renderer.draw(drive(World(), 0.5))
  finally:
    renderer.close()


def test_renderer_draws_the_scene_and_leaves_raylibs_state(gles):
  from openpilot.starpilot.pine.renderer import Renderer
  renderer = Renderer(320, 180)
  try:
    assert renderer.draw(drive(World(), 1.0, lead=(20.0, 0.0, 13.0, 0.0))) == renderer.texture
    pixels = np.zeros((180, 320, 4), np.uint8)
    read = ctypes.CDLL("libGLESv2.so.2").glReadPixels
    read.argtypes = [ctypes.c_int] * 4 + [ctypes.c_uint] * 2 + [ctypes.c_void_p]
    gles.BindFramebuffer(0x8D40, renderer.target.resolved)
    read(0, 0, 320, 180, 0x1908, 0x1401, pixels.ctypes.data)
    gles.BindFramebuffer(0x8D40, 0)
    image = pixels[::-1, :, :3].astype(int)
    assert image[103:106, 150:170].mean() > 90  # the own car's roof, low in the middle
    blue = (image[..., 2] > 150) & (image[..., 0] < 90)
    assert blue[60:105, 140:180].sum() > 40  # the path ahead of it
    value = ctypes.c_int()
    for state, expected in ((0x8CA6, 0), (0x8B8D, 0), (0x85B5, 0), (0x8894, 0)):  # framebuffer, program, vertex array, array buffer
      gles.GetIntegerv(state, ctypes.byref(value))
      assert value.value == expected
    enabled = ctypes.CDLL("libGLESv2.so.2").glIsEnabled
    assert [bool(enabled(state)) for state in (0x0B71, 0x0B44, 0x0BE2)] == [False, True, True]  # depth, culling, blending
    assert gles.GetError() == 0
  finally:
    renderer.close()
  assert gles.GetError() == 0
