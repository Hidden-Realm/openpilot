"""The 3D view keeps the road it has drawn while the driving model looks for the next one."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.starpilot.pine.memory import FAR, Memory
from openpilot.starpilot.pine.scene import MAPPED, ROW_LANES, ROW_ROAD, SURFACE_ROWS
from openpilot.starpilot.pine.world import World
from openpilot.starpilot.pine.tests.test_view import MODEL_X, TIMES, drive, model, named


def road(offsets, heading, sure, speed, turn, spread=0.4):
  """What the driving model says of straight lines ``offsets`` meters to the left, seen from a car turned ``heading`` against them."""
  def line(offset):
    return SimpleNamespace(x=MODEL_X.tolist(), y=(-(offset - math.tan(heading) * MODEL_X)).tolist())
  x = speed * TIMES + 1e-3 * TIMES
  return SimpleNamespace(position=SimpleNamespace(x=x.tolist(), y=[0.0] * 33), velocity=SimpleNamespace(x=[speed] * 33),
                         laneLines=[line(offset) for offset in offsets], laneLineProbs=list(sure), roadEdges=[line(offsets[0] + 1), line(offsets[-1] - 1)],
                         roadEdgeStds=[spread, spread], orientationRate=SimpleNamespace(z=[-turn] * 33))


def painted(world, x=12.0):
  """Where lines are drawn ``x`` meters ahead and how clearly: those seen now, and those remembered."""
  found = []
  for row in world.scene.strips[ROW_LANES]:
    middle = row.mean(axis=1)
    if (alpha := np.interp(x, middle[:, 0], middle[:, 6])) > 0.05:
      found.append((float(np.interp(x, middle[:, 0], middle[:, 1])), float(alpha)))
  for old in world.scene.kept:
    kept, paint = old.scene, old.paint
    c, s, dx, dy = kept.place
    for row, left_of_it in zip(kept.triangles.vertices.reshape(-1, 40, 2, 7)[1:], old.lines[:, 0 if x > 0 else 1], strict=True):
      middle = row.mean(axis=1)
      ahead, left = c * middle[:, 0] - s * middle[:, 1] + dx, s * middle[:, 0] + c * middle[:, 1] + dy
      if (np.diff(ahead) > 0).all() and (alpha := np.interp(x, ahead, middle[:, 6]) * kept.alpha * paint * left_of_it) > 0.05:
        found.append((float(np.interp(x, ahead, left)), float(alpha)))
  return found


def test_lines_stay_where_they_are_through_a_lane_change():
  world, speed, seconds = World(), 28.0, 4.0
  aside, heading = 0.0, 0.0
  for step in range(round((3 + seconds + 3) * 20)):
    part = min(max((step / 20 - 3) / seconds, 0.0), 1.0)
    now = 3.6 * part * part * (3 - 2 * part)
    way = math.atan2((now - aside) / 0.05, speed)
    turn, aside, heading = (way - heading) / 0.05, now, way
    lost = math.exp(-((part - 0.5) / 0.22) ** 2) if 0 < part < 1 else 0.0
    lane = 3.6 * round(aside / 3.6)
    lines = [lane + offset - aside for offset in (5.4, 1.8, -1.8, -5.4)]
    drive(world, 0.05, speed=speed, model=road(lines, heading, [0.9 - 0.85 * lost] * 4, speed, turn, 0.4 + 1.7 * lost))
    if step < 20:
      continue
    found = painted(world)
    for true in (5.4, 1.8, -1.8):  # the lines both lanes have, as the road has them
      expected = true - aside - math.tan(heading) * 12
      assert sum(alpha for y, alpha in found if abs(y - expected) < 0.35) > 0.35, (step, true, found)
  assert not world.scene.kept


def test_the_old_road_swings_away_in_a_turn_and_is_forgotten_once_left():
  world, speed = World(), 6.0
  lines = (5.4, 1.8, -1.8, -5.4)
  for _ in range(40):
    drive(world, 0.05, speed=speed, model=road(lines, 0.0, [0.9] * 4, speed, 0.0))
  turn = math.radians(90) / 4.0
  for step in range(80):  # to the left, and the model sees nothing any more
    drive(world, 0.05, speed=speed, model=road(lines, 0.0, [0.02] * 4, speed, turn, 3.0))
    if step > 6:
      assert len(world.scene.kept) == 1 and world.scene.kept[0].scene.alpha > 0.7
  kept, paint = world.scene.kept[0].scene, world.scene.kept[0].paint
  assert paint > 0.9 and world.scene.strips[ROW_ROAD, :10, :, 6].max() < 0.6
  c, s, *_ = kept.place
  assert math.degrees(math.atan2(s, c)) == pytest.approx(-90, abs=4)  # it runs to the right now
  for _ in range(40):  # another road, just as good: the old one still lies behind
    drive(world, 0.05, speed=speed, model=road(lines, 0.0, [0.9] * 4, speed, 0.0))
  assert kept.alpha > 0.9 and world.scene.kept[0].paint < 0.2
  for _ in range(round((FAR + 60) / speed * 20)):
    drive(world, 0.05, speed=speed, model=road(lines, 0.0, [0.9] * 4, speed, 0.0))
  assert not world.scene.kept


def test_a_line_is_never_drawn_twice():
  world, sideways = World(), 0.7
  for step in range(100):
    # Half of the lines are lost, and the others are now seen a little beside where they were.
    good = step < 40
    lines = [offset + (0.0 if good else sideways) for offset in (5.4, 1.8, -1.8, -5.4)]
    drive(world, 0.05, speed=15.0, model=road(lines, 0.0, [0.9] * 4 if good else [0.05, 0.75, 0.05, 0.05], 15.0, 0.0, 0.4 if good else 3.0))
    if step > 55:
      assert world.scene.kept
      near = [alpha for y, alpha in painted(world) if abs(y - 2.2) < 1.2]
      assert max(near) > 0.5 and sorted(near)[:-1] == []
      assert any(abs(y + 1.8) < 0.3 for y, _ in painted(world))  # the one that is lost is still there


def test_nothing_is_kept_of_a_road_that_was_hardly_seen():
  world = World()
  for sure in (0.1, 0.02):
    for _ in range(40):
      drive(world, 0.05, speed=5.0, model=road((5.4, 1.8, -1.8, -5.4), 0.0, [sure] * 4, 5.0, 0.0, 2.5))
  assert not world.scene.kept
  memory = Memory()
  memory.update(np.zeros((28, 40, 2, 7), np.float32), 0.2, (0.0, 0.0, 0.0), 0.05, jumped=True)
  assert not memory.kept


def test_what_is_kept_is_made_of_road_first_and_then_paint():
  world = World()
  for sure in (0.9, 0.02):
    for _ in range(30):
      drive(world, 0.05, speed=20.0, model=road((5.4, 1.8, -1.8, -5.4), 0.0, [sure] * 4, 20.0, 0.0, 0.4 if sure > 0.5 else 3.0))
  kept = world.scene.kept[0].scene
  assert len(world.scene.kept) == 1 and world.scene.kept[0].lines.min() > 0.95
  kinds = kept.triangles.vertices[kept.triangles.indices, 5].astype(int)
  assert set(kinds[:kept.triangles.over]) == {0} and 0 not in kinds[kept.triangles.over:] and not (kinds & MAPPED).any()
  assert SURFACE_ROWS == 2 and ROW_ROAD < SURFACE_ROWS


def test_a_car_that_is_no_longer_followed_does_not_blink():
  world = World()
  thing = {"id": 1, "kind": "car", "x": 32.3, "y": 0.0, "z": 0.0, "yaw": 0.0, "vx": 13.0, "vy": 0.0, "moving": True, "lamp": "", "sure": 1.0}
  for step in range(100):
    lead = (30.0, 0.0, 13.0, 0.0) if step < 60 else None  # the next lane has another one to follow
    drive(world, 0.05, model=model(), lead=lead, sense={"lines": [], "things": [thing]} if step % 4 == 0 else None)
    if step > 30:
      assert sum(car.fade for car in world.scene.things if car.model == "vehicle") == pytest.approx(1.0, abs=0.12)
  assert len(named(world.scene, "vehicle")) == 1


def test_waiting_at_a_stop_no_faint_second_line_stands_beside_the_one_that_is_seen():
  world = World()
  for step in range(160):
    # The model's lines end at the car ahead, and lie a little beside where they were from farther away.
    near = step >= 60
    lines = [offset + 0.4 * near for offset in (5.4, 1.8, -1.8, -5.4)]
    speed = 0.0 if near else 12.0
    drive(world, 0.05, speed=speed, model=road(lines, 0.0, [0.3, 0.9, 0.9, 0.3] if near else [0.9] * 4, 12.0, 0.0, 3.0 if near else 0.4))
    if step > 100:
      assert len([y for y, _ in painted(world) if abs(y - 2.2) < 1.0]) == 1
  behind = [old.lines[:, 1].max() * old.paint * old.scene.alpha for old in world.scene.kept]
  assert max(behind, default=0.0) < 0.1  # the road we came on is drawn there


def test_a_further_line_is_not_drawn_beside_the_same_one_seen_by_the_driving_model():
  world, sure = World(), 0.05
  for step in range(120):
    if step == 60:
      sure = 0.9  # the model now sees the outer line itself, a little to the side of where the paint reader has it
    lines = [[1, 0.0, 3, 12.2, 0.0], [1, 3.4, 0, 12.2, 0.0]]
    seen = road((5.6, 1.8, -1.8, -5.4), 0.0, [sure, 0.9, 0.9, 0.05], 15.0, 0.0)
    world.update(0.05, speed=15.0, model=seen, sense={"lines": lines, "things": []}, sense_age=0.1)
    if step in (55, 115):
      assert len([y for y, alpha in painted(world) if 4.5 < y < 6.5]) == 1


def test_a_road_that_was_drawn_wrongly_does_not_branch_off_the_one_that_is_seen():
  """Lines are lost for a moment, and when they are back the road goes on straight where it seemed to bend away."""
  world = World()

  def bent(sure, bend):
    seen = road((5.4, 1.8, -1.8, -5.4), 0.0, [sure] * 4, 15.0, 0.0, 0.4 if sure > 0.5 else 3.0)
    for line in (*seen.laneLines, *seen.roadEdges):
      line.y = (np.array(line.y) + bend * MODEL_X ** 2).tolist()
    return seen
  for step in range(90):
    drive(world, 0.05, speed=15.0, model=bent(0.9 if step < 40 or step > 52 else 0.05, 0.004 if step < 40 else 0.0))
    if 42 < step < 52:
      assert world.scene.kept
  assert not world.scene.kept
