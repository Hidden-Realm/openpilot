"""Vehicles seen through the side windows: where they are, when they are believed, and that lane changes wait for them."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib import desire_helper
from openpilot.starpilot.lateral.lane_change_preferences import LaneChangePolicy
from openpilot.starpilot.pine import beside
from openpilot.starpilot.pine.sense.cabin import ABOVE, AROUND, SHAPE, Side, Windows, glimpse, window
from openpilot.starpilot.pine.sense.worker import Eyes
from openpilot.starpilot.pine.tests.test_view import drive, named
from openpilot.starpilot.pine.world import OWN_X, World


def marked(first, last, top=0.10):
  """A window in which a vehicle is seen between two directions, in degrees from straight behind, up to ``top`` radians above the horizon."""
  return ((AROUND > math.radians(first)) & (AROUND < math.radians(last)) & (ABOVE < top) & (ABOVE > -0.35)).astype(float)


def test_where_it_is_follows_from_where_it_is_seen():
  behind, level, passing = (glimpse(marked(*ends)) for ends in ((25, 48), (32, 86), (66, 88)))
  assert -8 < behind.x < -3.5 and -2.8 < level.x < -0.3 and passing.x > 0.0
  assert not behind.tall and not level.tall and glimpse(marked(38, 84, top=0.6)).tall
  assert glimpse(np.zeros(AROUND.shape)) is None and glimpse(marked(50, 56)) is None  # far away, or a person


def test_one_look_is_not_believed_and_a_missed_one_changes_nothing():
  side, seen = Side(), glimpse(marked(32, 86))
  side.update(seen, 0.2)
  assert not side.shown
  for _ in range(4):
    side.update(seen, 0.2)
  assert side.shown
  side.update(None, 0.2)
  assert side.shown
  for _ in range(5):
    side.update(None, 0.2)
  assert not side.shown


@pytest.mark.parametrize(("width", "height", "focal"), [(1344, 760, 459.0), (1928, 1208, 612.0)])
def test_both_windows_are_cut_out_alike(width, height, focal):
  y, uv = np.zeros((height, width), np.uint8), np.full((height // 2, width // 2, 2), 128, np.uint8)
  y[:, width // 2 + round(0.9 * focal):] = 200  # our left is on the right of a picture that looks backward
  left, right = window(y, uv, focal, True), window(y, uv, focal, False)
  assert left.shape == right.shape == (*SHAPE, 3) and left[:, -20:].mean() > 150 and left[:, :20].mean() < 20 and right.mean() < 20
  np.testing.assert_allclose(window(y[:, ::-1], uv[:, ::-1], focal, False), left, atol=2)


def test_the_network_runs_and_sees_nothing_in_an_empty_picture():
  windows = Windows()
  for _ in range(5):
    windows.look(np.full((760, 1344), 60, np.uint8), np.full((380, 672, 2), 128, np.uint8), 459.0, 0.05, 0.2)
  assert windows.beside == (False, False) and windows.report() == [None, None]


def test_only_a_lane_has_vehicles_in_it():
  windows = SimpleNamespace(report=lambda: [[-1.0, False], [-1.0, False]])
  eyes = Eyes(None, windows=windows)
  x = 192.0 * (np.arange(33) / 32.0) ** 2
  lines, path = np.repeat(np.array([[5.4], [1.8], [-1.8], [-5.4]]), 33, axis=1), (x, np.zeros(33))
  eyes.model(lines, (0.9, 0.95, 0.95, 0.9), np.repeat([[6.5], [-6.5]], 33, axis=1), (0.3, 0.3), *path)
  assert eyes.beside() == [[-1.0, False], [-1.0, False]]
  eyes.model(lines, (0.9, 0.95, 0.95, 0.1), np.repeat([[6.5], [-3.0]], 33, axis=1), (0.3, 0.3), *path)
  assert eyes.beside() == [[-1.0, False], None]  # the road ends there: it is parked


def test_it_is_drawn_in_the_next_lane_and_as_a_truck_only_when_it_is_one():
  world = World()
  scene = drive(world, 1.5, sense={"beside": [[-3.0, False], None]})
  car, = named(scene, "vehicle")
  assert car.x == pytest.approx(-3.0, abs=0.1) and car.y == pytest.approx(3.6, abs=0.3)
  scene = drive(world, 1.5, sense={"beside": [None, [-1.0, True]]})
  truck, = named(scene, "truck")
  assert truck.x == pytest.approx(-1.0, abs=0.1) and truck.y == pytest.approx(-3.6, abs=0.3) and not named(scene, "vehicle")
  assert not named(drive(world, 4.0), "truck")  # no reports any more
  car, = named(drive(World(), 1.0, beside=(True, False)), "vehicle")
  assert car.x == pytest.approx(OWN_X - 2.4)  # the car's own monitor only says that something is there


def test_an_old_word_counts_for_nothing(tmp_path, monkeypatch):
  path = str(tmp_path / "beside")
  assert beside.seen_beside(path) == (False, False)
  beside.tell(True, False, path)
  assert beside.seen_beside(path) == (True, False)
  now = beside.time.monotonic()
  monkeypatch.setattr(beside.time, "monotonic", lambda: now + beside.FRESH + 0.1)
  assert beside.seen_beside(path) == (False, False)
  (tmp_path / "beside").write_text("nonsense")
  assert beside.seen_beside(path) == (False, False)


def test_a_lane_change_does_not_begin_by_itself_next_to_a_vehicle(monkeypatch):
  seen = [(True, False)]
  monkeypatch.setattr(desire_helper, "seen_beside", lambda: seen[0])

  def signal(nudge=0.0, seconds=6.0, left=True):
    helper = desire_helper.DesireHelper(LaneChangePolicy(auto_lane_change=True))
    car = SimpleNamespace(vEgo=30.0, leftBlinker=False, rightBlinker=False, leftBlindspot=False, rightBlindspot=False,
                          steeringPressed=bool(nudge), steeringTorque=nudge)
    helper.update(car, True, 1.0, auto_evidence=True, engaged=True)
    car.leftBlinker, car.rightBlinker = left, not left
    for _ in range(round(seconds / desire_helper.DT_MDL)):
      helper.update(car, True, 1.0, auto_evidence=True, engaged=True)
      if helper.desire != log.Desire.none:
        return "changes"
    return helper.auto_status
  assert signal() == "blindspotBlocked"
  assert signal(left=False) == "changes"  # nobody on that side
  assert signal(nudge=2.0) == "changes"  # the driver has looked
  seen[0] = (False, False)
  assert signal() == "changes"
